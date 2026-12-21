//! Core tensor computation, GEMM, elementwise, and autograd operations for `CudaDevice`.

use std::ffi::c_void;

use grim_tensor::backend::ComputeHandle;
use grim_tensor::dtype::{ArithType, DType, KQuantScheme, Storage as DTypeStorage};
use grim_tensor::error::{Error, Result};
use grim_tensor::{
    AutogradOps, BackendStorage, CoreTensorOps, ElementwiseOps, FusionOps, MemoryOps,
    OptimizerOps, QuantOps, SamplingOps, Shape,
};

use crate::autotune::GemmOp;
use crate::device::cuda_device::CudaDevice;
use crate::device::handles::{
    CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_STATUS_SUCCESS, CUfunction, CudaHandle, cuLaunchKernel,
    cuModuleGetFunction, cublasSetStream, cublasSgemm_v2, cudaStreamSynchronize,
    cudaMemcpy, cudaMemcpyHostToDevice, cudaSetDevice, cudaSuccess,
};
use crate::device::jit_cache::compile_and_load_kernel;
use crate::kernels::registry::KernelId;
use crate::memory::storage::CudaStorage;

impl CudaDevice {
    pub fn matmul_op(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
        op: Option<GemmOp>,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let a_storage = a
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("matmul a is not CudaStorage".into()))?;
        let b_storage = b
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("matmul b is not CudaStorage".into()))?;

        let a_dims = a.shape().dims();
        let b_dims = b.shape().dims();

        if a_dims.len() != 2 || b_dims.len() != 2 {
            return Err(Error::Shape("matmul expects 2-D inputs".into()));
        }
        let (m, k) = (a_dims[0], a_dims[1]);
        // SPEED-ROC-16: `b` is the natural weight (N, K); matmul computes C = A @ B^T.
        let (n, k2) = (b_dims[0], b_dims[1]);
        if k != k2 {
            return Err(Error::ShapeMismatch {
                expected: a_dims.to_vec(),
                got: b_dims.to_vec(),
            });
        }
        if out_shape.dims() != &[m, n] {
            return Err(Error::Shape(format!(
                "expected out [{m},{n}], got {out_shape:?}"
            )));
        }

        let dtype_out = DType {
            arith: ArithType::F32,
            storage: DTypeStorage::Native,
        };
        if a_storage.dtype != DType::F32 || b_storage.dtype != DType::F32 {
            return Err(Error::DTypeMismatch(format!(
                "matmul: CUDA backend only supports F32 inputs (a={:?}, b={:?})",
                a_storage.dtype, b_storage.dtype
            )));
        }
        let out_storage = CudaStorage::alloc_gpu(out_shape, dtype_out, self.ordinal)?;

        unsafe {
            let _ = cudaSetDevice(self.ordinal as i32);
        }

        let handle_guard = self.cublas_handle.lock().unwrap_or_else(|e| e.into_inner());
        let handle = handle_guard
            .as_ref()
            .ok_or_else(|| Error::Backend("cuBLAS handle not initialized".into()))?
            .0;

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;

        // Issue the GEMM on the device-owned stream rather than the legacy
        // default stream; the handle lock is held across the call.
        unsafe {
            let set_status = cublasSetStream(handle, self.stream());
            if set_status != CUBLAS_STATUS_SUCCESS {
                return Err(Error::Backend(format!(
                    "cublasSetStream failed with status {set_status}"
                )));
            }
        }

        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("matmul: A storage has no valid device pointer".into()))?
            as *const c_void;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("matmul: B storage has no valid device pointer".into()))?
            as *const c_void;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("matmul: out storage has no valid device pointer".into())
        })? as *mut c_void;

        unsafe {
            // SPEED-ROC-16: C = A @ B^T, B stored (N, K). transB=T transposes B's
            // (N, K) layout to (K, N) for the multiply; lda=K, ldb=K, ldc=M.
            // cuBLAS is column-major: this computes C^T = B * A^T, i.e. the
            // row-major C = A @ B^T for b stored as (N, K).
            let status = cublasSgemm_v2(
                handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n as i32,
                m as i32,
                k as i32,
                &alpha,
                b_ptr as *const f32,
                k as i32,
                a_ptr as *const f32,
                k as i32,
                &beta,
                out_ptr as *mut f32,
                n as i32,
            );
            if status != CUBLAS_STATUS_SUCCESS {
                return Err(Error::Backend(format!(
                    "cublasSgemm_v2 failed with status {}",
                    status
                )));
            }
        }

        let compute_handle = Box::new(CudaHandle::new(self.stream(), self.ordinal));

        let effective_op = op.unwrap_or(GemmOp::Other);
        let tile_cfg = self.gemm_tile_config(m, n, k, effective_op);
        if !tile_cfg.is_valid(&self.caps) {
            tracing::warn!(
                target: "grim_cuda",
                m = m,
                n = n,
                k = k,
                tile = ?tile_cfg,
                op = ?op,
                "CUDA matmul: tile config exceeds device resource limits"
            );
        }
        tracing::debug!(
            target: "grim_cuda",
            m = m,
            n = n,
            k = k,
            tile = ?tile_cfg,
            op = ?op,
            "CUDA matmul: tile config logged"
        );

        Ok((Box::new(out_storage), compute_handle))
    }

    /// `ShapeClass::TLOLog` (op-identity) regardless of M, so the wide-N tile is selected
    /// instead of relying on the n>=16384 dimension heuristic in the trait `matmul`.
    pub fn matmul_lm_head(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.matmul_op(a, b, out_shape, Some(GemmOp::LmHead))
    }

    /// Fused Add + RMSNorm: `y_out = x + residual`, `norm_out = rms_norm(y_out, w, eps)`.
    /// Returns `(y_out, res_out, compute_handle)`.
    pub fn fused_add_rms_norm(
        &self,
        x: &dyn BackendStorage,
        residual: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        eps: f32,
        out_shape: &Shape,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        let x_storage = x
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("fused_add_rms_norm x is not CudaStorage".into()))?;
        let res_storage = residual
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("fused_add_rms_norm residual is not CudaStorage".into())
            })?;
        let w_storage = weight
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("fused_add_rms_norm weight is not CudaStorage".into()))?;
        Self::ensure_f32_input("fused_add_rms_norm x", x_storage)?;
        Self::ensure_f32_input("fused_add_rms_norm residual", res_storage)?;
        Self::ensure_f32_input("fused_add_rms_norm weight", w_storage)?;

        let dtype_out = DType::F32;
        let y_storage = CudaStorage::alloc_gpu(out_shape, dtype_out.clone(), self.ordinal)?;
        let norm_storage = CudaStorage::alloc_gpu(out_shape, dtype_out, self.ordinal)?;

        let total = out_shape.elem_count();
        let row_len = out_shape.dims()[out_shape.dims().len() - 1];
        if row_len == 0 || total % row_len != 0 {
            return Err(Error::Shape(format!(
                "fused_add_rms_norm: {total} elements is not a whole number of rows of {row_len}"
            )));
        }
        if x_storage.shape.elem_count() != total || res_storage.shape.elem_count() != total {
            return Err(Error::Shape(format!(
                "fused_add_rms_norm: x/residual hold {} / {} elements, expected {total}",
                x_storage.shape.elem_count(),
                res_storage.shape.elem_count()
            )));
        }
        if w_storage.shape.elem_count() < row_len {
            return Err(Error::Shape(format!(
                "fused_add_rms_norm: weight holds {} elements, need {row_len}",
                w_storage.shape.elem_count()
            )));
        }
        let rows = total / row_len;

        let mut x_ptr = Self::dev_ptr_or_err("fused_add_rms_norm x", x_storage)?;
        let mut res_ptr = Self::dev_ptr_or_err("fused_add_rms_norm residual", res_storage)?;
        let mut w_ptr = Self::dev_ptr_or_err("fused_add_rms_norm weight", w_storage)?;
        let mut y_ptr = Self::dev_ptr_or_err("fused_add_rms_norm y_out", &y_storage)?;
        let mut norm_ptr = Self::dev_ptr_or_err("fused_add_rms_norm norm_out", &norm_storage)?;
        let mut row_len_i = row_len as i32;
        let mut eps_val = eps;
        let mut total_i = total as i32;
        let mut args = [
            &mut x_ptr as *mut *mut c_void as *mut c_void,
            &mut res_ptr as *mut *mut c_void as *mut c_void,
            &mut w_ptr as *mut *mut c_void as *mut c_void,
            &mut y_ptr as *mut *mut c_void as *mut c_void,
            &mut norm_ptr as *mut *mut c_void as *mut c_void,
            &mut row_len_i as *mut i32 as *mut c_void,
            &mut eps_val as *mut f32 as *mut c_void,
            &mut total_i as *mut i32 as *mut c_void,
        ];
        let handle = self.launch_rank1_kernel(KernelId::ADD_RMS_NORM, &mut args, rows * 32)?;
        Ok((Box::new(y_storage), Box::new(norm_storage), handle))
    }
}

impl CoreTensorOps for CudaDevice {
    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<Box<dyn BackendStorage>> {
        if dtype != DType::F32 {
            return Err(Error::DTypeMismatch(format!(
                "zeros: CUDA backend only supports F32 (got {dtype:?})"
            )));
        }
        let storage = CudaStorage::alloc_gpu(shape, dtype, self.ordinal)?;
        let dev_ptr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("zeros: device_ptr was null after alloc_gpu".into()))?
            as *mut c_void;

        let zeros_host = vec![0.0f32; shape.elem_count()];
        let res = unsafe {
            cudaMemcpy(
                dev_ptr,
                zeros_host.as_ptr() as *const c_void,
                storage.bytes,
                cudaMemcpyHostToDevice,
            )
        };
        if res != cudaSuccess {
            return Err(Error::Backend(format!(
                "cudaMemcpy failed to initialize zeros with error {}",
                res
            )));
        }

        Ok(Box::new(storage))
    }

    fn matmul(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.matmul_op(a, b, out_shape, None)
    }

    /// CUDA counterpart of the rocBLAS solution-index entry point. cuBLAS has
    /// no caller-selectable solution index - its heuristics choose the kernel -
    /// so this is an alias of [`Self::matmul`] and the hint is ignored.
    fn matmul_with_solution(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
        solution_index: i32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _ = solution_index;
        self.matmul_op(a, b, out_shape, None)
    }

    /// Device-side 2-D transpose `[rows, cols] -> [cols, rows]` via a tiled
    /// shared-memory kernel, so the tensor never round-trips through the host.
    fn transpose_2d(
        &self,
        x: &dyn BackendStorage,
        rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_storage = x
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("transpose_2d x is not CudaStorage".into()))?;
        Self::ensure_f32_input("transpose_2d x", x_storage)?;
        let expected = rows.checked_mul(cols).ok_or_else(|| {
            Error::Shape("transpose_2d: rows*cols overflows usize".into())
        })?;
        if x_storage.shape.elem_count() != expected {
            return Err(Error::Shape(format!(
                "transpose_2d: storage holds {} elements, expected {rows}x{cols}",
                x_storage.shape.elem_count()
            )));
        }
        if out_shape.elem_count() != expected {
            return Err(Error::Shape(format!(
                "transpose_2d: out shape {:?} holds {} elements, expected {rows}x{cols}",
                out_shape.dims(),
                out_shape.elem_count()
            )));
        }

        let out_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        if expected == 0 {
            return Ok((
                Box::new(out_storage),
                Box::new(CudaHandle::ready(self.ordinal)),
            ));
        }

        let mut in_ptr = Self::dev_ptr_or_err("transpose_2d x", x_storage)?;
        let mut out_ptr = Self::dev_ptr_or_err("transpose_2d out", &out_storage)?;
        let mut rows_i = rows as i32;
        let mut cols_i = cols as i32;
        let mut args = [
            &mut in_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut rows_i as *mut i32 as *mut c_void,
            &mut cols_i as *mut i32 as *mut c_void,
        ];
        const TILE: usize = 32;
        let handle = self.launch_kernel_config(
            KernelId::TRANSPOSE_2D,
            (cols.div_ceil(TILE) as u32, rows.div_ceil(TILE) as u32, 1),
            (TILE as u32, 8, 1),
            0,
            &mut args,
        )?;
        Ok((Box::new(out_storage), handle))
    }

    fn add(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let a_storage = a
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("add a is not CudaStorage".into()))?;
        let b_storage = b
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("add b is not CudaStorage".into()))?;
        Self::ensure_f32_input("add a", a_storage)?;
        Self::ensure_f32_input("add b", b_storage)?;

        let out_storage = CudaStorage::alloc_gpu(out, DType::F32, self.ordinal)?;
        let n = out.elem_count();

        let mut a_ptr = Self::dev_ptr_or_err("add a", a_storage)?;
        let mut b_ptr = Self::dev_ptr_or_err("add b", b_storage)?;
        let mut out_ptr = Self::dev_ptr_or_err("add out", &out_storage)?;
        let mut n_i = n as i32;
        let mut args = [
            &mut a_ptr as *mut *mut c_void as *mut c_void,
            &mut b_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // CM-1: one float4 group per thread, so ceil(n/4) threads suffice; the
        // kernel guards n and sweeps the n % 4 tail, and is also correct when
        // launched over n threads (e.g. graph capture).
        let handle = self.launch_rank1_kernel(KernelId::ADD, &mut args, n.div_ceil(4))?;
        Ok((Box::new(out_storage), handle))
    }

    fn mul(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let a_storage = a
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("mul a is not CudaStorage".into()))?;
        let b_storage = b
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("mul b is not CudaStorage".into()))?;
        Self::ensure_f32_input("mul a", a_storage)?;
        Self::ensure_f32_input("mul b", b_storage)?;

        let out_storage = CudaStorage::alloc_gpu(out, DType::F32, self.ordinal)?;
        let n = out.elem_count();

        let mut a_ptr = Self::dev_ptr_or_err("mul a", a_storage)?;
        let mut b_ptr = Self::dev_ptr_or_err("mul b", b_storage)?;
        let mut out_ptr = Self::dev_ptr_or_err("mul out", &out_storage)?;
        let mut n_i = n as i32;
        let mut args = [
            &mut a_ptr as *mut *mut c_void as *mut c_void,
            &mut b_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // CM-1: one float4 group per thread.
        let handle = self.launch_rank1_kernel(KernelId::MUL, &mut args, n.div_ceil(4))?;
        Ok((Box::new(out_storage), handle))
    }

    fn silu_mul(
        &self,
        gate: &dyn BackendStorage,
        up: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let gate_storage = gate
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("silu_mul gate is not CudaStorage".into()))?;
        let up_storage = up
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("silu_mul up is not CudaStorage".into()))?;
        Self::ensure_f32_input("silu_mul gate", gate_storage)?;
        Self::ensure_f32_input("silu_mul up", up_storage)?;

        let out_storage = CudaStorage::alloc_gpu(out, DType::F32, self.ordinal)?;
        let n = out.elem_count();

        let mut gate_ptr = Self::dev_ptr_or_err("silu_mul gate", gate_storage)?;
        let mut up_ptr = Self::dev_ptr_or_err("silu_mul up", up_storage)?;
        let mut out_ptr = Self::dev_ptr_or_err("silu_mul out", &out_storage)?;
        let mut n_i = n as i32;
        let mut args = [
            &mut gate_ptr as *mut *mut c_void as *mut c_void,
            &mut up_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // CM-1: one float4 group per thread.
        let handle = self.launch_rank1_kernel(KernelId::SILU_MUL, &mut args, n.div_ceil(4))?;
        Ok((Box::new(out_storage), handle))
    }

    fn rms_norm(
        &self,
        x: &dyn BackendStorage,
        w: &dyn BackendStorage,
        eps: f32,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_storage = x
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("rms_norm x is not CudaStorage".into()))?;
        let w_storage = w
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("rms_norm w is not CudaStorage".into()))?;
        Self::ensure_f32_input("rms_norm x", x_storage)?;
        Self::ensure_f32_input("rms_norm w", w_storage)?;

        let out_storage = CudaStorage::alloc_gpu(out, DType::F32, self.ordinal)?;
        let total = out.elem_count();
        let row_len = out.dims()[out.dims().len() - 1];
        if row_len == 0 || total % row_len != 0 {
            return Err(Error::Shape(format!(
                "rms_norm: {total} elements is not a whole number of rows of {row_len}"
            )));
        }
        if x_storage.shape.elem_count() != total {
            return Err(Error::Shape(format!(
                "rms_norm: x holds {} elements, expected {total}",
                x_storage.shape.elem_count()
            )));
        }
        if w_storage.shape.elem_count() < row_len {
            return Err(Error::Shape(format!(
                "rms_norm: weight holds {} elements, need {row_len}",
                w_storage.shape.elem_count()
            )));
        }
        let rows = total / row_len;

        let mut x_ptr = Self::dev_ptr_or_err("rms_norm x", x_storage)?;
        let mut w_ptr = Self::dev_ptr_or_err("rms_norm w", w_storage)?;
        let mut out_ptr = Self::dev_ptr_or_err("rms_norm out", &out_storage)?;
        let mut row_len_i = row_len as i32;
        let mut eps_val = eps;
        let mut total_i = total as i32;
        let mut args = [
            &mut x_ptr as *mut *mut c_void as *mut c_void,
            &mut w_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut row_len_i as *mut i32 as *mut c_void,
            &mut eps_val as *mut f32 as *mut c_void,
            &mut total_i as *mut i32 as *mut c_void,
        ];
        let handle = self.launch_rank1_kernel(KernelId::RMS_NORM, &mut args, rows * 32)?;
        Ok((Box::new(out_storage), handle))
    }

    /// In-place RMSNorm: one 256-thread block per row reduces the sum of
    /// squares in shared memory, then scales the row back over itself. No
    /// output allocation is made - the caller reads the result from `x`.
    fn rms_norm_inplace(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        eps: f32,
        out: &Shape,
    ) -> Result<Box<dyn ComputeHandle>> {
        let x_storage = x
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("rms_norm_inplace x is not CudaStorage".into()))?;
        let w_storage = weight
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("rms_norm_inplace w is not CudaStorage".into()))?;
        Self::ensure_f32_input("rms_norm_inplace x", x_storage)?;
        Self::ensure_f32_input("rms_norm_inplace w", w_storage)?;

        let total = out.elem_count();
        if x_storage.shape.elem_count() != total {
            return Err(Error::Shape(format!(
                "rms_norm_inplace: x holds {} elements, expected {total}",
                x_storage.shape.elem_count()
            )));
        }
        if total == 0 {
            return Ok(Box::new(CudaHandle::ready(self.ordinal)));
        }
        let row_len = out.dims()[out.dims().len() - 1];
        if row_len == 0 {
            return Err(Error::Shape("rms_norm_inplace: last dim is zero".into()));
        }
        let rows = total / row_len;

        let mut x_ptr = Self::dev_ptr_or_err("rms_norm_inplace x", x_storage)?;
        let mut w_ptr = Self::dev_ptr_or_err("rms_norm_inplace w", w_storage)?;
        let mut row_len_i = row_len as i32;
        let mut eps_val = eps;
        let mut args = [
            &mut x_ptr as *mut *mut c_void as *mut c_void,
            &mut w_ptr as *mut *mut c_void as *mut c_void,
            &mut row_len_i as *mut i32 as *mut c_void,
            &mut eps_val as *mut f32 as *mut c_void,
        ];
        self.launch_kernel_config(
            KernelId::RMS_NORM_INPLACE,
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            &mut args,
        )
    }

    fn softmax(
        &self,
        x: &dyn BackendStorage,
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_storage = x
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("softmax x is not CudaStorage".into()))?;
        Self::ensure_f32_input("softmax x", x_storage)?;

        let out_storage = CudaStorage::alloc_gpu(out, DType::F32, self.ordinal)?;
        let total = out.elem_count();
        let last_dim = out.dims()[out.dims().len() - 1];
        if last_dim == 0 || total % last_dim != 0 {
            return Err(Error::Shape(format!(
                "softmax: {total} elements is not a whole number of rows of {last_dim}"
            )));
        }
        if x_storage.shape.elem_count() != total {
            return Err(Error::Shape(format!(
                "softmax: x holds {} elements, expected {total}",
                x_storage.shape.elem_count()
            )));
        }
        let rows = total / last_dim;

        let mut x_ptr = Self::dev_ptr_or_err("softmax x", x_storage)?;
        let mut out_ptr = Self::dev_ptr_or_err("softmax out", &out_storage)?;
        let mut last_dim_i = last_dim as i32;
        let mut total_i = total as i32;
        let mut args = [
            &mut x_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut last_dim_i as *mut i32 as *mut c_void,
            &mut total_i as *mut i32 as *mut c_void,
        ];
        let handle = self.launch_rank1_kernel(KernelId::SOFTMAX, &mut args, rows * 32)?;
        Ok((Box::new(out_storage), handle))
    }

    fn embedding(
        &self,
        weight: &dyn BackendStorage,
        indices: &[u32],
        out: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let weight_storage = weight
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("embedding weight is not CudaStorage".into()))?;
        Self::ensure_f32_input("embedding weight", weight_storage)?;
        self.ensure_not_capturing("embedding")?;

        // Mirror the CPU backend's contract (grim-backend-cpu/src/device.rs):
        // the weight is [vocab, dim], the output holds one row per index, and
        // every token id is inside the table. The kernel indexes the weight
        // unchecked, so an out-of-range id is an OOB device read and a short
        // out_shape is an OOB device write.
        let w_dims = weight_storage.shape.dims();
        if w_dims.len() != 2 {
            return Err(Error::Shape("embedding: weight must be 2-D".into()));
        }
        let (vocab, embedding_dim) = (w_dims[0], w_dims[1]);
        if indices.len() * embedding_dim != out.elem_count() {
            return Err(Error::Shape(format!(
                "embedding: {} indices x {embedding_dim} dim != out {:?}",
                indices.len(),
                out.dims()
            )));
        }
        if let Some(&bad) = indices.iter().find(|&&t| t as usize >= vocab) {
            return Err(Error::IndexOutOfBounds(format!(
                "embedding: token {bad} is out of range for a {vocab}-row table"
            )));
        }

        let out_storage = CudaStorage::alloc_gpu(out, DType::F32, self.ordinal)?;
        let num_indices = indices.len();
        if num_indices == 0 {
            return Ok((
                Box::new(out_storage),
                Box::new(CudaHandle::ready(self.ordinal)),
            ));
        }

        // Upload the indices through an RAII staging buffer: freed on every
        // path (including errors) and only after the sync below.
        let mut index_bytes = Vec::with_capacity(num_indices * 4);
        for id in indices {
            index_bytes.extend_from_slice(&id.to_le_bytes());
        }
        let indices_storage = CudaStorage::copy_from_host_raw_bytes(
            &index_bytes,
            &Shape::new(vec![num_indices]),
            DType {
                arith: ArithType::U32,
                storage: DTypeStorage::Native,
            },
            self.ordinal,
        )?;

        // Embedding takes the indices pointer and uses num_indices * embedding_dim threads,
        // so it can't use launch_rank1_kernel directly.
        let module = compile_and_load_kernel(KernelId::EMBEDDING.source(), self.ordinal)?;
        let mut func: CUfunction = std::ptr::null_mut();
        unsafe {
            let func_name = std::ffi::CString::new(KernelId::EMBEDDING.name())
                .map_err(|e| Error::Backend(format!("invalid kernel name: {e}")))?;
            let res = cuModuleGetFunction(&mut func, module, func_name.as_ptr());
            if res != 0 {
                return Err(Error::Backend(format!("cuModuleGetFunction failed: {res}")));
            }

            let mut w_ptr = Self::dev_ptr_or_err("embedding weight", weight_storage)?;
            let mut indices_ptr = Self::dev_ptr_or_err("embedding indices", &indices_storage)?;
            let mut out_ptr = Self::dev_ptr_or_err("embedding out", &out_storage)?;
            let mut emb_dim_i = embedding_dim as i32;
            let mut num_idx_i = num_indices as i32;

            let mut args = [
                &mut w_ptr as *mut *mut c_void as *mut c_void,
                &mut indices_ptr as *mut *mut c_void as *mut c_void,
                &mut out_ptr as *mut *mut c_void as *mut c_void,
                &mut emb_dim_i as *mut i32 as *mut c_void,
                &mut num_idx_i as *mut i32 as *mut c_void,
            ];

            let block_size: usize = 256;
            let total_threads = num_indices * embedding_dim;
            let grid_size = (total_threads + block_size - 1) / block_size;

            let launch_res = cuLaunchKernel(
                func,
                grid_size as u32,
                1,
                1,
                block_size as u32,
                1,
                1,
                0,
                self.stream(),
                args.as_mut_ptr() as *mut *mut c_void,
                std::ptr::null_mut(),
            );
            if launch_res != 0 {
                return Err(Error::Backend(format!(
                    "cuLaunchKernel failed: {launch_res}"
                )));
            }
        }

        // Sync this device's stream so the staging buffer can be dropped, then
        // surface a sync failure: on failure the kernel may still be reading it,
        // so leak the staging rather than free it under a failed synchronize.
        // Stream-scoped rather than device-wide: a device-wide sync is illegal
        // while another thread captures, and this op only needs its own stream.
        unsafe {
            let sync_res = cudaStreamSynchronize(self.stream());
            if sync_res != cudaSuccess {
                std::mem::forget(indices_storage);
                return Err(Error::Backend(format!(
                    "embedding: cudaStreamSynchronize failed with error code {sync_res}"
                )));
            }
        }
        let compute_handle = Box::new(CudaHandle::ready(self.ordinal));
        Ok((Box::new(out_storage), compute_handle))
    }

    /// Packed embedding gather: the table stays packed in VRAM and rows are
    /// dequantized on read. A format-agnostic byte-gather compacts the selected
    /// packed rows, then the storage's own scheme decodes them with the same
    /// dequant kernel the dense path uses - so every scheme the device can
    /// dequantize is supported here.
    fn embedding_packed(
        &self,
        weight: &dyn BackendStorage,
        indices: &[u32],
        out: &Shape,
        dim: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let weight_storage = weight
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("embedding_packed weight is not CudaStorage".into()))?;
        let scheme = match &weight_storage.dtype.storage {
            DTypeStorage::KQuant(s) => *s,
            other => {
                return Err(Error::Backend(format!(
                    "embedding_packed: weight storage is {other:?}, expected a K-quant scheme"
                )));
            }
        };
        self.ensure_not_capturing("embedding_packed")?;
        // (elements per super-block, bytes per super-block, dequant kernel)
        let (qk_block, qk_block_bytes, kernel) = Self::k_quant_block_layout(scheme)
            .ok_or_else(|| {
                Error::Unimplemented(format!(
                    "embedding_packed: no on-device gather for {scheme:?}"
                ))
            })?;

        let out_dims = out.dims();
        if out_dims.len() != 2 {
            return Err(Error::Shape("embedding_packed: out must be [n, dim]".into()));
        }
        if out_dims[1] != dim {
            return Err(Error::Shape(format!(
                "embedding_packed: out width {} != dim {dim}",
                out_dims[1]
            )));
        }
        if out_dims[0] != indices.len() {
            return Err(Error::Shape(format!(
                "embedding_packed: indices len {} != out leading dim {}",
                indices.len(),
                out_dims[0]
            )));
        }
        // Every row must be a whole number of super-blocks so the row byte
        // stride is exact; reject rather than read misaligned bytes.
        if dim == 0 || dim % qk_block != 0 {
            return Err(Error::Shape(format!(
                "embedding_packed: dim {dim} must be a non-zero multiple of the \
                 super-block size {qk_block} for {scheme:?}"
            )));
        }

        // Packed byte length; the table may be shaped [vocab, dim] or [bytes].
        let packed_bytes = if weight_storage.shape.dims().len() == 1 {
            weight_storage.shape.dims()[0]
        } else {
            (weight_storage.shape.elem_count() / qk_block) * qk_block_bytes
        };
        let row_bytes = (dim / qk_block) * qk_block_bytes;
        if packed_bytes == 0 || packed_bytes % row_bytes != 0 {
            return Err(Error::Shape(format!(
                "embedding_packed: packed table of {packed_bytes} B is not a whole \
                 number of {row_bytes}-B rows"
            )));
        }
        if packed_bytes > weight_storage.bytes {
            return Err(Error::Shape(format!(
                "embedding_packed: shape describes {packed_bytes} packed bytes but \
                 the storage holds only {}",
                weight_storage.bytes
            )));
        }
        let rows = packed_bytes / row_bytes;
        if let Some(bad) = indices.iter().find(|&&t| t as usize >= rows) {
            return Err(Error::Backend(format!(
                "embedding_packed: token id {bad} is out of range for a {rows}-row table"
            )));
        }

        let out_storage = CudaStorage::alloc_gpu(out, DType::F32, self.ordinal)?;
        if indices.is_empty() {
            return Ok((
                Box::new(out_storage),
                Box::new(CudaHandle::ready(self.ordinal)),
            ));
        }

        let n = indices.len();
        let row_blocks = dim / qk_block;
        let n_blocks = n * row_blocks;
        let gathered_bytes = n * row_bytes;
        let gathered = CudaStorage::alloc_gpu_bytes(
            &Shape::new(vec![n * dim]),
            weight_storage.dtype.clone(),
            gathered_bytes,
            self.ordinal,
        )?;

        // Upload indices through an RAII staging buffer: freed on every path
        // and only after the sync below.
        let mut index_bytes = Vec::with_capacity(n * 4);
        for id in indices {
            index_bytes.extend_from_slice(&id.to_le_bytes());
        }
        let indices_storage = CudaStorage::copy_from_host_raw_bytes(
            &index_bytes,
            &Shape::new(vec![n]),
            DType {
                arith: ArithType::U32,
                storage: DTypeStorage::Native,
            },
            self.ordinal,
        )?;

        let launched = (|| -> Result<Box<dyn ComputeHandle>> {
            let mut packed_ptr = Self::dev_ptr_or_err("embedding_packed weight", weight_storage)?;
            let mut indices_ptr = Self::dev_ptr_or_err("embedding_packed indices", &indices_storage)?;
            let mut gathered_ptr = Self::dev_ptr_or_err("embedding_packed gathered", &gathered)?;
            let mut row_bytes_i = row_bytes as i32;
            let mut gathered_bytes_i = gathered_bytes as i32;
            let mut gather_args = [
                &mut packed_ptr as *mut *mut c_void as *mut c_void,
                &mut indices_ptr as *mut *mut c_void as *mut c_void,
                &mut gathered_ptr as *mut *mut c_void as *mut c_void,
                &mut row_bytes_i as *mut i32 as *mut c_void,
                &mut gathered_bytes_i as *mut i32 as *mut c_void,
            ];
            self.launch_rank1_kernel(
                KernelId::GATHER_ROWS_BYTES,
                &mut gather_args,
                gathered_bytes,
            )?;

            let out_ptr = Self::dev_ptr_or_err("embedding_packed out", &out_storage)?;
            self.launch_dequant_generic(
                kernel,
                gathered_ptr as *const c_void,
                out_ptr,
                n_blocks,
                qk_block,
            )
        })();

        // Both staging buffers are read by the kernels, so wait before dropping.
        // A failed wait must not be reported as a successful gather: the
        // kernels may still reference the staging memory, so leak it instead.
        // Stream-scoped: the op only needs its own stream ordered.
        let sync_res = unsafe { cudaStreamSynchronize(self.stream()) };
        let handle = launched?;
        if sync_res != cudaSuccess {
            std::mem::forget(indices_storage);
            std::mem::forget(gathered);
            return Err(Error::Backend(format!(
                "embedding_packed: cudaDeviceSynchronize failed with error code {sync_res}"
            )));
        }
        Ok((Box::new(out_storage), handle))
    }

    fn from_cpu(
        &self,
        data: &[f32],
        shape: &Shape,
        dtype: DType,
    ) -> Result<Box<dyn BackendStorage>> {
        let storage = CudaStorage::copy_from_host(data, shape, dtype, self.ordinal)?;
        Ok(Box::new(storage))
    }

    fn advise(
        &self,
        _storage: &dyn BackendStorage,
        _advice: grim_tensor::backend::MemAdvice,
    ) -> Result<()> {
        Ok(())
    }
}

impl ElementwiseOps for CudaDevice {
    fn row_scale(
        &self,
        x: &dyn BackendStorage,
        scale: &dyn BackendStorage,
        rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_storage = x
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("row_scale x is not CudaStorage".into()))?;
        let s_storage = scale
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("row_scale scale is not CudaStorage".into()))?;
        Self::ensure_f32_input("row_scale x", x_storage)?;
        Self::ensure_f32_input("row_scale scale", s_storage)?;
        if x_storage.shape.elem_count() != rows * cols {
            return Err(Error::Shape(format!(
                "row_scale: x holds {} elements, expected {rows}x{cols}",
                x_storage.shape.elem_count()
            )));
        }
        if s_storage.shape.elem_count() < rows {
            return Err(Error::Shape(format!(
                "row_scale: scale holds {} elements, expected {rows}",
                s_storage.shape.elem_count()
            )));
        }

        let out_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let total = rows * cols;

        let mut x_ptr = Self::dev_ptr_or_err("row_scale x", x_storage)?;
        let mut s_ptr = Self::dev_ptr_or_err("row_scale scale", s_storage)?;
        let mut out_ptr = Self::dev_ptr_or_err("row_scale out", &out_storage)?;
        let mut rows_i = rows as i32;
        let mut cols_i = cols as i32;
        let mut args = [
            &mut x_ptr as *mut *mut c_void as *mut c_void,
            &mut s_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut rows_i as *mut i32 as *mut c_void,
            &mut cols_i as *mut i32 as *mut c_void,
        ];
        let handle = self.launch_rank1_kernel(KernelId::ROW_SCALE, &mut args, total)?;
        Ok((Box::new(out_storage), handle))
    }

    fn mul_scalar(
        &self,
        x: &dyn BackendStorage,
        scalar: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_storage = x
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("mul_scalar x is not CudaStorage".into()))?;
        let out_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let n = out_shape.elem_count();

        let mut x_ptr = Self::dev_ptr_or_err("mul_scalar x", x_storage)?;
        let mut out_ptr = Self::dev_ptr_or_err("mul_scalar out", &out_storage)?;
        let mut s_val = scalar;
        let mut n_i = n as i32;
        let mut args = [
            &mut x_ptr as *mut *mut c_void as *mut c_void,
            &mut s_val as *mut f32 as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // CM-1: one float4 group per thread.
        let handle = self.launch_rank1_kernel(KernelId::MUL_SCALAR, &mut args, n.div_ceil(4))?;
        Ok((Box::new(out_storage), handle))
    }

    fn add_scalar(
        &self,
        x: &dyn BackendStorage,
        scalar: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_storage = x
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("add_scalar x is not CudaStorage".into()))?;
        Self::ensure_f32_input("add_scalar x", x_storage)?;
        let out_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let n = out_shape.elem_count();

        let mut x_ptr = Self::dev_ptr_or_err("add_scalar x", x_storage)?;
        let mut out_ptr = Self::dev_ptr_or_err("add_scalar out", &out_storage)?;
        let mut s_val = scalar;
        let mut n_i = n as i32;
        let mut args = [
            &mut x_ptr as *mut *mut c_void as *mut c_void,
            &mut s_val as *mut f32 as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // CM-1: one float4 group per thread.
        let handle = self.launch_rank1_kernel(KernelId::ADD_SCALAR, &mut args, n.div_ceil(4))?;
        Ok((Box::new(out_storage), handle))
    }

    fn sub_scalar(
        &self,
        x: &dyn BackendStorage,
        scalar: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.add_scalar(x, -scalar, out_shape)
    }

    fn sqrt(
        &self,
        x: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_storage = x
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("sqrt x is not CudaStorage".into()))?;
        let out_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let n = out_shape.elem_count();

        let mut x_ptr = Self::dev_ptr_or_err("sqrt x", x_storage)?;
        let mut out_ptr = Self::dev_ptr_or_err("sqrt out", &out_storage)?;
        let mut n_i = n as i32;
        let mut args = [
            &mut x_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // CM-1: one float4 group per thread.
        let handle = self.launch_rank1_kernel(KernelId::SQRT, &mut args, n.div_ceil(4))?;
        Ok((Box::new(out_storage), handle))
    }

    fn recip(
        &self,
        x: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_storage = x
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("recip x is not CudaStorage".into()))?;
        let out_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let n = out_shape.elem_count();

        let mut x_ptr = Self::dev_ptr_or_err("recip x", x_storage)?;
        let mut out_ptr = Self::dev_ptr_or_err("recip out", &out_storage)?;
        let mut n_i = n as i32;
        let mut args = [
            &mut x_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // CM-1: one float4 group per thread.
        let handle = self.launch_rank1_kernel(KernelId::RECIP, &mut args, n.div_ceil(4))?;
        Ok((Box::new(out_storage), handle))
    }

    fn sub(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let a_storage = a
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("sub a is not CudaStorage".into()))?;
        let b_storage = b
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("sub b is not CudaStorage".into()))?;
        let out_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let n = out_shape.elem_count();

        let mut a_ptr = Self::dev_ptr_or_err("sub a", a_storage)?;
        let mut b_ptr = Self::dev_ptr_or_err("sub b", b_storage)?;
        let mut out_ptr = Self::dev_ptr_or_err("sub out", &out_storage)?;
        let mut n_i = n as i32;
        let mut args = [
            &mut a_ptr as *mut *mut c_void as *mut c_void,
            &mut b_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        // CM-1: one float4 group per thread.
        let handle = self.launch_rank1_kernel(KernelId::SUB, &mut args, n.div_ceil(4))?;
        Ok((Box::new(out_storage), handle))
    }

    fn reduce_sum(&self, x: &dyn BackendStorage) -> Result<f32> {
        let v = x.to_cpu_vec_f32()?;
        if v.is_empty() {
            return Err(Error::Backend("reduce_sum: empty tensor".into()));
        }
        Ok(v.iter().sum())
    }

    fn reduce_max(&self, x: &dyn BackendStorage) -> Result<f32> {
        let v = x.to_cpu_vec_f32()?;
        v.iter()
            .copied()
            .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .ok_or_else(|| Error::Backend("reduce_max: empty tensor".into()))
    }

    fn argmax(&self, x: &dyn BackendStorage) -> Result<u32> {
        let v = x.to_cpu_vec_f32()?;
        v.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(idx, _)| idx as u32)
            .ok_or_else(|| Error::Backend("argmax: empty tensor".into()))
    }

    fn narrow_rows(
        &self,
        x: &dyn BackendStorage,
        start_row: usize,
        rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let out = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        for r in 0..rows {
            self.copy_slice_range(&out, r * cols, x, (start_row + r) * cols, cols)?;
        }
        Ok((
            Box::new(out),
            Box::new(CudaHandle::new(self.stream(), self.ordinal)),
        ))
    }

    fn narrow_cols(
        &self,
        x: &dyn BackendStorage,
        total_cols: usize,
        start_col: usize,
        rows: usize,
        cols: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let out = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        for r in 0..rows {
            self.copy_slice_range(&out, r * cols, x, r * total_cols + start_col, cols)?;
        }
        Ok((
            Box::new(out),
            Box::new(CudaHandle::new(self.stream(), self.ordinal)),
        ))
    }

    fn write_cols(
        &self,
        dst: &mut dyn BackendStorage,
        total_cols: usize,
        start_col: usize,
        src: &dyn BackendStorage,
        rows: usize,
        cols: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        for r in 0..rows {
            self.copy_slice_range(dst, r * total_cols + start_col, src, r * cols, cols)?;
        }
        Ok(Box::new(CudaHandle::new(self.stream(), self.ordinal)))
    }

    fn write_rows(
        &self,
        dst: &mut dyn BackendStorage,
        start_row: usize,
        src: &dyn BackendStorage,
        rows: usize,
        cols: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        for r in 0..rows {
            self.copy_slice_range(dst, (start_row + r) * cols, src, r * cols, cols)?;
        }
        Ok(Box::new(CudaHandle::new(self.stream(), self.ordinal)))
    }
}

/// Clamps the caller's `top_k` into the kernel's int argument: 0 disables the
/// filter (the kernel also disables it when `top_k >= vocab`).
fn sampler_top_k(top_k: u32, vocab: usize) -> i32 {
    if top_k > 0 && (top_k as usize) < vocab {
        top_k as i32
    } else {
        0
    }
}

/// Downcasts a trait-object storage argument to the CUDA storage, naming the
/// argument in the error so a cross-backend mix-up is diagnosable.
fn cuda_storage_arg<'a>(label: &str, s: &'a dyn BackendStorage) -> Result<&'a CudaStorage> {
    s.as_any()
        .downcast_ref::<CudaStorage>()
        .ok_or_else(|| Error::Backend(format!("{label} is not CudaStorage")))
}

impl SamplingOps for CudaDevice {
    fn sample_on_device(
        &self,
        logits: &dyn BackendStorage,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        seed: u64,
    ) -> Result<u32> {
        let logits_s = cuda_storage_arg("sample_on_device: logits", logits)?;
        Self::ensure_f32_input("sample_on_device logits", logits_s)?;
        let vocab = logits_s.shape.dims().last().copied().unwrap_or(0);
        if vocab == 0 {
            return Err(Error::Backend("sample_on_device: empty logits".into()));
        }
        // Trait semantics: greedy when temperature collapses the softmax, or
        // when top_k leaves one candidate and top_p has no mass to cut.
        if temperature <= 0.0 || (top_k == 1 && (top_p >= 1.0 || top_p <= 0.0)) {
            return self.argmax(logits);
        }
        self.launch_sample_logits_stochastic(
            logits_s,
            vocab,
            temperature,
            sampler_top_k(top_k, vocab),
            top_p,
            seed as u32,
            (seed >> 32) as i32,
        )
    }

    /// Penalty pre-pass (`grim_repeat_penalty_apply`) followed by the sampler.
    /// The pre-pass mutates the logits tail in place, exactly like the CPU
    /// `apply_repeat_penalty`; an error never silently samples unpenalized.
    fn sample_on_device_with_penalty(
        &self,
        logits: &dyn BackendStorage,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        seed: u64,
        repeat_penalty: f32,
        history: &[u32],
    ) -> Result<u32> {
        let logits_s = cuda_storage_arg("sample_on_device_with_penalty: logits", logits)?;
        Self::ensure_f32_input("sample_on_device_with_penalty logits", logits_s)?;
        let vocab = logits_s.shape.dims().last().copied().unwrap_or(0);
        if vocab == 0 {
            return Err(Error::Backend(
                "sample_on_device_with_penalty: empty logits".into(),
            ));
        }
        if repeat_penalty > 1.0 && !history.is_empty() {
            // Host dedup mirrors the CPU HashSet: the kernel contract is
            // UNIQUE ids so each logit has one writer.
            let mut seen = std::collections::HashSet::with_capacity(history.len().min(1024));
            let mut uniq = Vec::with_capacity(history.len().min(1024));
            for &t in history {
                if seen.insert(t) {
                    uniq.push(t);
                }
            }
            if !uniq.is_empty() {
                self.launch_repeat_penalty_apply(logits_s, vocab, &uniq, repeat_penalty)?;
            }
        }
        // Greedy over the penalty-modified logits, same rule the CPU path
        // applies after its own penalty pass.
        if temperature <= 0.0 || (top_k == 1 && (top_p >= 1.0 || top_p <= 0.0)) {
            return self.argmax(logits);
        }
        self.launch_sample_logits_stochastic(
            logits_s,
            vocab,
            temperature,
            sampler_top_k(top_k, vocab),
            top_p,
            seed as u32,
            (seed >> 32) as i32,
        )
    }

    fn speculative_rejection_sample(
        &self,
        target_probs: &dyn BackendStorage,
        draft_probs: &dyn BackendStorage,
        draft_tokens: &dyn BackendStorage,
        uniform_rands: &dyn BackendStorage,
        accepted_tokens: &dyn BackendStorage,
        accepted_lens: &dyn BackendStorage,
        batch_size: usize,
        num_draft_tokens: usize,
        vocab_size: usize,
    ) -> Result<()> {
        fn as_cuda<'a>(label: &str, s: &'a dyn BackendStorage) -> Result<&'a CudaStorage> {
            s.as_any().downcast_ref::<CudaStorage>().ok_or_else(|| {
                Error::Backend(format!(
                    "speculative_rejection_sample: {label} is not CudaStorage"
                ))
            })
        }
        self.launch_speculative_rejection_sample(
            as_cuda("target_probs", target_probs)?,
            as_cuda("draft_probs", draft_probs)?,
            as_cuda("draft_tokens", draft_tokens)?,
            as_cuda("uniform_rands", uniform_rands)?,
            as_cuda("accepted_tokens", accepted_tokens)?,
            as_cuda("accepted_lens", accepted_lens)?,
            batch_size,
            num_draft_tokens,
            vocab_size,
        )
    }

    fn speculative_tree_verify(
        &self,
        candidate_paths: &dyn BackendStorage,
        target_logits: &dyn BackendStorage,
        path_lens: &dyn BackendStorage,
        best_path_idx: &dyn BackendStorage,
        best_accepted_len: &dyn BackendStorage,
        num_paths: usize,
        max_path_len: usize,
        vocab_size: usize,
    ) -> Result<()> {
        let target_logits_s = cuda_storage_arg("speculative_tree_verify: target_logits", target_logits)?;
        Self::ensure_f32_input("speculative_tree_verify target_logits", target_logits_s)?;
        self.launch_speculative_tree_verify(
            cuda_storage_arg("speculative_tree_verify: candidate_paths", candidate_paths)?,
            target_logits_s,
            cuda_storage_arg("speculative_tree_verify: path_lens", path_lens)?,
            cuda_storage_arg("speculative_tree_verify: best_path_idx", best_path_idx)?,
            cuda_storage_arg("speculative_tree_verify: best_accepted_len", best_accepted_len)?,
            num_paths,
            max_path_len,
            vocab_size,
        )
    }
}

impl FusionOps for CudaDevice {
    /// Override the trait default with the real fused `grim_add_rms_norm` PTX kernel.
    fn fused_add_rms_norm(
        &self,
        x: &dyn BackendStorage,
        residual: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        eps: f32,
        out_shape: &Shape,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        CudaDevice::fused_add_rms_norm(self, x, residual, weight, eps, out_shape)
    }

    /// Native SwiGLU + quantization.
    ///
    /// Q8_0 runs the fused `grim_silu_mul_quant_q8_0` warp kernel: one warp
    /// per 32-weight block computes `silu(gate) * up`, reduces the block
    /// absmax, and emits the same 34-byte `[f16 scale][32 int8]` block that
    /// `silu_mul` followed by `quantize(Q8_0)` produces, with no intermediate
    /// f32 tensor. Other formats keep that unfused composition.
    fn silu_mul_quantize(
        &self,
        gate: &dyn BackendStorage,
        up: &dyn BackendStorage,
        format: grim_tensor::QuantFormat,
        out_shape: &Shape,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        if format != grim_tensor::QuantFormat::Q8_0 {
            let (y, handle) = self.silu_mul(gate, up, out_shape)?;
            handle.synchronize()?;
            let q_bytes = self.quantize(y.as_ref(), format)?;
            let scales = self.zeros(&Shape::from_slice(&[1]), DType::F32)?;
            return Ok((q_bytes, scales, handle));
        }

        let gate_s = gate
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("silu_mul_quantize: gate is not CudaStorage".into()))?;
        let up_s = up
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("silu_mul_quantize: up is not CudaStorage".into()))?;
        Self::ensure_f32_input("silu_mul_quantize gate", gate_s)?;
        Self::ensure_f32_input("silu_mul_quantize up", up_s)?;

        let n = out_shape.elem_count();
        if n == 0 || n % 32 != 0 {
            return Err(Error::Shape(format!(
                "silu_mul_quantize(Q8_0): element count ({n}) must be a non-zero multiple of 32"
            )));
        }
        let n_blocks = n / 32;
        let out_bytes = n_blocks * 34;
        let q_out = CudaStorage::alloc_gpu_bytes(
            &Shape::new(vec![out_bytes]),
            DType {
                arith: ArithType::U8,
                storage: DTypeStorage::KQuant(KQuantScheme::Q80),
            },
            out_bytes,
            self.ordinal,
        )?;

        let mut gate_ptr = Self::dev_ptr_or_err("silu_mul_quantize gate", gate_s)?;
        let mut up_ptr = Self::dev_ptr_or_err("silu_mul_quantize up", up_s)?;
        let mut out_ptr = Self::dev_ptr_or_err("silu_mul_quantize out", &q_out)?;
        let mut n_blocks_i = n_blocks as i32;
        let mut args = [
            &mut gate_ptr as *mut *mut c_void as *mut c_void,
            &mut up_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut n_blocks_i as *mut i32 as *mut c_void,
        ];
        // One warp per Q8_0 block.
        let handle = self.launch_kernel_config(
            KernelId::SILU_MUL_QUANT_Q8_0,
            (n_blocks as u32, 1, 1),
            (32, 1, 1),
            0,
            &mut args,
        )?;
        let scales = self.zeros(&Shape::from_slice(&[1]), DType::F32)?;
        Ok((Box::new(q_out), scales, handle))
    }

    fn broadcast_bias(
        &self,
        bias: &dyn BackendStorage,
        batch: usize,
        out_dim: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let b_storage = bias
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("broadcast_bias bias is not CudaStorage".into()))?;
        Self::ensure_f32_input("broadcast_bias bias", b_storage)?;
        if b_storage.shape.elem_count() < out_dim {
            return Err(Error::Shape(format!(
                "broadcast_bias: bias holds {} elements, expected {out_dim}",
                b_storage.shape.elem_count()
            )));
        }

        let out_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let total = batch * out_dim;

        let mut b_ptr = Self::dev_ptr_or_err("broadcast_bias bias", b_storage)?;
        let mut out_ptr = Self::dev_ptr_or_err("broadcast_bias out", &out_storage)?;
        let mut batch_i = batch as i32;
        let mut out_dim_i = out_dim as i32;
        let mut args = [
            &mut b_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut batch_i as *mut i32 as *mut c_void,
            &mut out_dim_i as *mut i32 as *mut c_void,
        ];
        let handle = self.launch_rank1_kernel(KernelId::BROADCAST_BIAS, &mut args, total)?;
        Ok((Box::new(out_storage), handle))
    }

    fn scale_bias_epilogue(
        &self,
        out: &dyn BackendStorage,
        a_scale: Option<&dyn BackendStorage>,
        b_scale: Option<&dyn BackendStorage>,
        bias: Option<&dyn BackendStorage>,
        batch: usize,
        out_dim: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        let o_storage = out
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("scale_bias_epilogue out is not CudaStorage".into()))?;
        Self::ensure_f32_input("scale_bias_epilogue out", o_storage)?;
        if o_storage.shape.elem_count() < batch * out_dim {
            return Err(Error::Shape(format!(
                "scale_bias_epilogue: out holds {} elements, expected {}",
                o_storage.shape.elem_count(),
                batch * out_dim
            )));
        }

        // Optional operands become NULL kernel arguments, which the kernel
        // skips; the borrows live until after the launch.
        let optional_ptr = |label: &str,
                                s: Option<&dyn BackendStorage>|
         -> Result<*mut c_void> {
            match s {
                Some(s) => {
                    let storage = s.as_any().downcast_ref::<CudaStorage>().ok_or_else(|| {
                        Error::Backend(format!("scale_bias_epilogue {label} is not CudaStorage"))
                    })?;
                    Self::ensure_f32_input(&format!("scale_bias_epilogue {label}"), storage)?;
                    Self::dev_ptr_or_err(&format!("scale_bias_epilogue {label}"), storage)
                }
                None => Ok(std::ptr::null_mut()),
            }
        };
        let mut a_p = optional_ptr("a_scale", a_scale)?;
        let mut b_p = optional_ptr("b_scale", b_scale)?;
        let mut bias_p = optional_ptr("bias", bias)?;
        let mut out_ptr = Self::dev_ptr_or_err("scale_bias_epilogue out", o_storage)?;
        let mut batch_i = batch as i32;
        let mut out_dim_i = out_dim as i32;
        let mut args = [
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut a_p as *mut *mut c_void as *mut c_void,
            &mut b_p as *mut *mut c_void as *mut c_void,
            &mut bias_p as *mut *mut c_void as *mut c_void,
            &mut batch_i as *mut i32 as *mut c_void,
            &mut out_dim_i as *mut i32 as *mut c_void,
        ];
        self.launch_rank1_kernel(KernelId::SCALE_BIAS_EPILOGUE, &mut args, batch * out_dim)
    }

    /// Fused LFM2-style QKV projection: MXFP4 GEMM (`x @ W_qkv`) followed by
    /// per-head QK-Norm + RoPE, scattering Q/K/V into their destinations.
    ///
    /// Two registered kernels run back-to-back on the device stream:
    /// `grim_mxfp4_gemm` stages the raw QKV projection into `out_all` (or a
    /// transient scratch buffer), then `grim_qk_norm_rope` normalizes and
    /// rotates each head in place. Optional storages passed as `None` become
    /// null kernel arguments, which disable that output side.
    fn fused_mxfp4_gemm_qk_norm_rope_kv(
        &self,
        x: &dyn BackendStorage,
        gamma_q: &dyn BackendStorage,
        gamma_k: &dyn BackendStorage,
        w_codes: &dyn BackendStorage,
        w_exps: &dyn BackendStorage,
        q_out: Option<&dyn BackendStorage>,
        k_cache: Option<&dyn BackendStorage>,
        v_cache: Option<&dyn BackendStorage>,
        out_all: Option<&dyn BackendStorage>,
        positions: Option<&dyn BackendStorage>,
        m: usize,
        k: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_theta: f32,
        inv_freq: Option<&dyn BackendStorage>,
        mscale: f32,
        eps: f32,
        max_seq_len: usize,
        rope_interleaved: bool,
    ) -> Result<Box<dyn ComputeHandle>> {
        const LABEL: &str = "fused_mxfp4_gemm_qk_norm_rope_kv";
        fn as_cuda<'a>(label: &str, s: &'a dyn BackendStorage) -> Result<&'a CudaStorage> {
            s.as_any().downcast_ref::<CudaStorage>().ok_or_else(|| {
                Error::Backend(format!(
                    "fused_mxfp4_gemm_qk_norm_rope_kv: {label} is not CudaStorage"
                ))
            })
        }

        let x_s = as_cuda("x", x)?;
        Self::ensure_f32_input(&format!("{LABEL} x"), x_s)?;
        let x_dims = x.shape().dims();
        if x_dims.len() != 2 || x_dims[0] != m || x_dims[1] != k {
            return Err(Error::Shape(format!(
                "{LABEL}: x must be [{m}, {k}], got {x_dims:?}"
            )));
        }
        if m == 0 || k == 0 || k % 32 != 0 {
            return Err(Error::Shape(format!(
                "{LABEL}: k ({k}) must be a non-zero multiple of 32"
            )));
        }
        if head_dim == 0 || rotary_dim > head_dim || rotary_dim % 2 != 0 {
            return Err(Error::Shape(format!(
                "{LABEL}: head_dim {head_dim} / rotary_dim {rotary_dim} invalid"
            )));
        }

        let gamma_q_s = as_cuda("gamma_q", gamma_q)?;
        let gamma_k_s = as_cuda("gamma_k", gamma_k)?;
        for (label, g) in [("gamma_q", gamma_q_s), ("gamma_k", gamma_k_s)] {
            Self::ensure_f32_input(&format!("{LABEL} {label}"), g)?;
            if g.shape.elem_count() < head_dim {
                return Err(Error::Shape(format!(
                    "{LABEL}: {label} holds {} elements, expected head_dim {head_dim}",
                    g.shape.elem_count()
                )));
            }
        }
        let w_codes_s = as_cuda("w_codes", w_codes)?;
        let w_exps_s = as_cuda("w_exps", w_exps)?;

        let n_q = num_q_heads * head_dim;
        let n_k = num_kv_heads * head_dim;
        let n_total = n_q + 2 * n_k;
        if w_codes_s.bytes() < n_total * (k / 2) {
            return Err(Error::Shape(format!(
                "{LABEL}: w_codes holds {} bytes, expected at least {}",
                w_codes_s.bytes(),
                n_total * (k / 2)
            )));
        }
        if w_exps_s.bytes() < n_total * (k / 32) {
            return Err(Error::Shape(format!(
                "{LABEL}: w_exps holds {} bytes, expected at least {}",
                w_exps_s.bytes(),
                n_total * (k / 32)
            )));
        }

        // Optional output storages: null when absent, validated when present.
        let optional_ptr = |label: &str,
                                s: Option<&dyn BackendStorage>,
                                min_elems: usize|
         -> Result<*mut c_void> {
            match s {
                Some(s) => {
                    let st = as_cuda(label, s)?;
                    Self::ensure_f32_input(&format!("{LABEL} {label}"), st)?;
                    if st.shape.elem_count() < min_elems {
                        return Err(Error::Shape(format!(
                            "{LABEL}: {label} holds {} elements, expected at least {min_elems}",
                            st.shape.elem_count()
                        )));
                    }
                    Self::dev_ptr_or_err(&format!("{LABEL} {label}"), st)
                }
                None => Ok(std::ptr::null_mut()),
            }
        };
        let mut q_ptr = optional_ptr("q_out", q_out, m * n_q)?;
        let mut k_ptr = optional_ptr("k_cache", k_cache, max_seq_len * n_k)?;
        let mut v_ptr = optional_ptr("v_cache", v_cache, max_seq_len * n_k)?;

        // Raw position / frequency tables, read by the rope kernel as typed arrays.
        let mut pos_ptr = match positions {
            Some(p) => {
                let st = as_cuda("positions", p)?;
                if st.shape.elem_count() < m {
                    return Err(Error::Shape(format!(
                        "{LABEL}: positions holds {} entries, expected {m}",
                        st.shape.elem_count()
                    )));
                }
                Self::dev_ptr_or_err(&format!("{LABEL} positions"), st)?
            }
            None => std::ptr::null_mut(),
        };
        let mut inv_freq_ptr = match inv_freq {
            Some(f) => {
                let st = as_cuda("inv_freq", f)?;
                Self::ensure_f32_input(&format!("{LABEL} inv_freq"), st)?;
                if st.shape.elem_count() < rotary_dim / 2 {
                    return Err(Error::Shape(format!(
                        "{LABEL}: inv_freq holds {} elements, expected {}",
                        st.shape.elem_count(),
                        rotary_dim / 2
                    )));
                }
                Self::dev_ptr_or_err(&format!("{LABEL} inv_freq"), st)?
            }
            None => std::ptr::null_mut(),
        };

        // Stage the raw QKV GEMM output in `out_all` when given, else scratch.
        let scratch = if out_all.is_none() {
            Some(CudaStorage::alloc_gpu(
                &Shape::new(vec![m, n_total]),
                DType::F32,
                self.ordinal,
            )?)
        } else {
            None
        };
        let gemm_s = match out_all {
            Some(o) => {
                let st = as_cuda("out_all", o)?;
                Self::ensure_f32_input(&format!("{LABEL} out_all"), st)?;
                if st.shape.elem_count() < m * n_total {
                    return Err(Error::Shape(format!(
                        "{LABEL}: out_all holds {} elements, expected at least {}",
                        st.shape.elem_count(),
                        m * n_total
                    )));
                }
                st
            }
            None => scratch
                .as_ref()
                .ok_or_else(|| Error::Backend(format!("{LABEL}: scratch allocation missing")))?,
        };

        // Phase 1: MXFP4 GEMM -> gemm_out (C = x @ W_qkv).
        let mut x_ptr = Self::dev_ptr_or_err(&format!("{LABEL} x"), x_s)?;
        let mut codes_ptr = Self::dev_ptr_or_err(&format!("{LABEL} w_codes"), w_codes_s)?;
        let mut exps_ptr = Self::dev_ptr_or_err(&format!("{LABEL} w_exps"), w_exps_s)?;
        let mut gemm_ptr = Self::dev_ptr_or_err(&format!("{LABEL} gemm out"), gemm_s)?;
        let mut m_i = m as i32;
        let mut n_i = n_total as i32;
        let mut k_i = k as i32;
        let mut gemm_args = [
            &mut x_ptr as *mut *mut c_void as *mut c_void,
            &mut codes_ptr as *mut *mut c_void as *mut c_void,
            &mut exps_ptr as *mut *mut c_void as *mut c_void,
            &mut gemm_ptr as *mut *mut c_void as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
            &mut k_i as *mut i32 as *mut c_void,
        ];
        self.launch_rank1_kernel(KernelId::MXFP4_GEMM, &mut gemm_args, m * n_total)?;

        // Phase 2: per-head QK-Norm + RoPE -> q_out / k_cache / v_cache.
        let mut gq_ptr = Self::dev_ptr_or_err(&format!("{LABEL} gamma_q"), gamma_q_s)?;
        let mut gk_ptr = Self::dev_ptr_or_err(&format!("{LABEL} gamma_k"), gamma_k_s)?;
        let mut nq_i = num_q_heads as i32;
        let mut nkv_i = num_kv_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut rd_i = rotary_dim as i32;
        let mut theta_f = rope_theta;
        let mut mscale_f = mscale;
        let mut eps_f = eps;
        let mut max_seq_i = max_seq_len as i32;
        let mut rope_ilv_i = rope_interleaved as i32;
        let mut rope_args = [
            &mut gemm_ptr as *mut *mut c_void as *mut c_void,
            &mut gq_ptr as *mut *mut c_void as *mut c_void,
            &mut gk_ptr as *mut *mut c_void as *mut c_void,
            &mut pos_ptr as *mut *mut c_void as *mut c_void,
            &mut q_ptr as *mut *mut c_void as *mut c_void,
            &mut k_ptr as *mut *mut c_void as *mut c_void,
            &mut v_ptr as *mut *mut c_void as *mut c_void,
            &mut m_i as *mut i32 as *mut c_void,
            &mut nq_i as *mut i32 as *mut c_void,
            &mut nkv_i as *mut i32 as *mut c_void,
            &mut hd_i as *mut i32 as *mut c_void,
            &mut rd_i as *mut i32 as *mut c_void,
            &mut theta_f as *mut f32 as *mut c_void,
            &mut inv_freq_ptr as *mut *mut c_void as *mut c_void,
            &mut mscale_f as *mut f32 as *mut c_void,
            &mut eps_f as *mut f32 as *mut c_void,
            &mut max_seq_i as *mut i32 as *mut c_void,
            &mut rope_ilv_i as *mut i32 as *mut c_void,
        ];
        let total = m * (num_q_heads + 2 * num_kv_heads);
        let handle = self.launch_rank1_kernel(KernelId::QK_NORM_ROPE, &mut rope_args, total)?;

        // `scratch` (if any) returns to the device pool at scope exit; the
        // block is only reused by later stream-ordered work.
        drop(scratch);
        Ok(handle)
    }
}

impl AutogradOps for CudaDevice {
    /// Fused (non-fused first cut) dequantized matmul backward on CUDA.
    /// Computes `dX[M, K] = dY[M, N] @ B_dequant^T` where `B` is a quantized, CUDA-resident weight.
    fn silu_mul_backward(
        &self,
        gate: &dyn BackendStorage,
        up: &dyn BackendStorage,
        dw: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        let gate_s = gate
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("silu_mul_backward: gate is not CudaStorage".into()))?;
        let up_s = up
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("silu_mul_backward: up is not CudaStorage".into()))?;
        let dw_s = dw
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("silu_mul_backward: dw is not CudaStorage".into()))?;

        Self::ensure_f32_input("silu_mul_backward gate", gate_s)?;
        Self::ensure_f32_input("silu_mul_backward up", up_s)?;
        Self::ensure_f32_input("silu_mul_backward dw", dw_s)?;

        if out_shape.dims() != gate_s.shape().dims() {
            return Err(Error::Shape(format!(
                "silu_mul_backward: out_shape must match gate shape, got {:?} vs {:?}",
                out_shape.dims(),
                gate_s.shape().dims()
            )));
        }

        let n = out_shape.elem_count();
        let mut gate_ptr = Self::dev_ptr_or_err("silu_mul_backward gate", gate_s)?;
        let mut up_ptr = Self::dev_ptr_or_err("silu_mul_backward up", up_s)?;
        let mut dw_ptr = Self::dev_ptr_or_err("silu_mul_backward dw", dw_s)?;

        let df_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let de_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let mut df_ptr = Self::dev_ptr_or_err("silu_mul_backward df", &df_storage)?;
        let mut de_ptr = Self::dev_ptr_or_err("silu_mul_backward de", &de_storage)?;

        let module = compile_and_load_kernel(KernelId::SILU_MUL_BACKWARD.source(), self.ordinal)?;
        let mut f: CUfunction = std::ptr::null_mut();
        let func_name = std::ffi::CString::new(KernelId::SILU_MUL_BACKWARD.name())
            .map_err(|e| Error::Backend(format!("invalid kernel name: {e}")))?;
        let res = unsafe {
            cuModuleGetFunction(
                &mut f as *mut *mut c_void as *mut CUfunction,
                module,
                func_name.as_ptr(),
            )
        };
        if res != 0 || f.is_null() {
            return Err(Error::Backend(format!(
                "cuModuleGetFunction({}) failed: {res}",
                KernelId::SILU_MUL_BACKWARD.name()
            )));
        }

        let mut n_i = n as i32;
        let mut args = [
            &mut gate_ptr as *mut *mut c_void as *mut c_void,
            &mut up_ptr as *mut *mut c_void as *mut c_void,
            &mut dw_ptr as *mut *mut c_void as *mut c_void,
            &mut df_ptr as *mut *mut c_void as *mut c_void,
            &mut de_ptr as *mut *mut c_void as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];

        let handle = self.launch_rank1_kernel(KernelId::SILU_MUL_BACKWARD, &mut args, n)?;
        Ok((Box::new(df_storage), Box::new(de_storage), handle))
    }

    /// RMSNorm backward, one warp per row. Returns `(dx, dw)` where
    /// `dw[i] = sum_rows g[row,i] * x[row,i] / rms_row`; the warp-per-row
    /// kernel atomically accumulates `dw`, so it is zero-filled on the same
    /// stream first.
    fn rmsnorm_backward(
        &self,
        x: &dyn BackendStorage,
        weight: &dyn BackendStorage,
        out_grad: &dyn BackendStorage,
        eps: f32,
        x_shape: &Shape,
        w_shape: &Shape,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        let x_s = x
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("rmsnorm_backward: x is not CudaStorage".into()))?;
        let w_s = weight
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("rmsnorm_backward: weight is not CudaStorage".into()))?;
        let g_s = out_grad
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("rmsnorm_backward: out_grad is not CudaStorage".into())
            })?;
        Self::ensure_f32_input("rmsnorm_backward x", x_s)?;
        Self::ensure_f32_input("rmsnorm_backward weight", w_s)?;
        Self::ensure_f32_input("rmsnorm_backward out_grad", g_s)?;

        let row_len = *w_shape.dims().last().unwrap_or(&1);
        let total = x_shape.elem_count();
        if row_len == 0 || total % row_len != 0 {
            return Err(Error::Shape(format!(
                "rmsnorm_backward: x holds {total} elements, not a whole number of rows of {row_len}"
            )));
        }
        if x_shape.dims().last().copied().unwrap_or(1) != row_len {
            return Err(Error::Shape(format!(
                "rmsnorm_backward: x trailing dim {:?} != weight row length {row_len}",
                x_shape.dims().last()
            )));
        }
        if w_shape.elem_count() != row_len {
            return Err(Error::Shape(format!(
                "rmsnorm_backward: weight holds {} elements, expected row length {row_len}",
                w_shape.elem_count()
            )));
        }
        let rows = total / row_len;

        let dx_storage = CudaStorage::alloc_gpu(x_shape, DType::F32, self.ordinal)?;
        let dw_storage = CudaStorage::alloc_gpu(w_shape, DType::F32, self.ordinal)?;

        let mut x_ptr = Self::dev_ptr_or_err("rmsnorm_backward x", x_s)?;
        let mut w_ptr = Self::dev_ptr_or_err("rmsnorm_backward weight", w_s)?;
        let mut g_ptr = Self::dev_ptr_or_err("rmsnorm_backward out_grad", g_s)?;
        let mut dx_ptr = Self::dev_ptr_or_err("rmsnorm_backward dx", &dx_storage)?;
        let mut dw_ptr = Self::dev_ptr_or_err("rmsnorm_backward dw", &dw_storage)?;

        // `dw` is an atomic accumulator: zero it on the same stream before the
        // accumulation kernel. `dx` needs no pre-fill (every element is
        // written exactly once by the warp that owns its row).
        let mut w_total_i = w_shape.elem_count() as i32;
        let mut zero_args = [
            &mut dw_ptr as *mut *mut c_void as *mut c_void,
            &mut w_total_i as *mut i32 as *mut c_void,
        ];
        self.launch_rank1_kernel(KernelId::ZERO_F32, &mut zero_args, w_shape.elem_count())?;

        let mut row_len_i = row_len as i32;
        let mut eps_f = eps;
        let mut total_i = total as i32;
        let mut args = [
            &mut x_ptr as *mut *mut c_void as *mut c_void,
            &mut w_ptr as *mut *mut c_void as *mut c_void,
            &mut g_ptr as *mut *mut c_void as *mut c_void,
            &mut dx_ptr as *mut *mut c_void as *mut c_void,
            &mut dw_ptr as *mut *mut c_void as *mut c_void,
            &mut row_len_i as *mut i32 as *mut c_void,
            &mut eps_f as *mut f32 as *mut c_void,
            &mut total_i as *mut i32 as *mut c_void,
        ];
        // One warp (32 threads) per row.
        let handle = self.launch_rank1_kernel(KernelId::RMSNORM_BACKWARD, &mut args, rows * 32)?;
        Ok((Box::new(dx_storage), Box::new(dw_storage), handle))
    }

    /// RoPE backward (half-split pairing): `dx = R(-theta) g`, with the
    /// per-pair cos/sin tables shared by every token and head.
    fn rope_backward(
        &self,
        out_grad: &dyn BackendStorage,
        cos: &dyn BackendStorage,
        sin: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let g_s = out_grad
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("rope_backward: out_grad is not CudaStorage".into()))?;
        let c_s = cos
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("rope_backward: cos is not CudaStorage".into()))?;
        let s_s = sin
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("rope_backward: sin is not CudaStorage".into()))?;
        Self::ensure_f32_input("rope_backward out_grad", g_s)?;
        Self::ensure_f32_input("rope_backward cos", c_s)?;
        Self::ensure_f32_input("rope_backward sin", s_s)?;

        let half_dim = c_s.shape().elem_count();
        if s_s.shape().elem_count() != half_dim {
            return Err(Error::Shape(format!(
                "rope_backward: cos holds {half_dim} elements but sin holds {}",
                s_s.shape().elem_count()
            )));
        }
        let head_dim = half_dim * 2;
        let total = out_shape.elem_count();
        if head_dim == 0 || total % head_dim != 0 {
            return Err(Error::Shape(format!(
                "rope_backward: out holds {total} elements, not a whole number of tokens of head_dim {head_dim}"
            )));
        }
        let total_tokens = total / head_dim;

        let dx_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let mut g_ptr = Self::dev_ptr_or_err("rope_backward out_grad", g_s)?;
        let mut c_ptr = Self::dev_ptr_or_err("rope_backward cos", c_s)?;
        let mut s_ptr = Self::dev_ptr_or_err("rope_backward sin", s_s)?;
        let mut dx_ptr = Self::dev_ptr_or_err("rope_backward dx", &dx_storage)?;
        let mut half_dim_i = half_dim as i32;
        let mut total_tokens_i = total_tokens as i32;
        let mut args = [
            &mut g_ptr as *mut *mut c_void as *mut c_void,
            &mut c_ptr as *mut *mut c_void as *mut c_void,
            &mut s_ptr as *mut *mut c_void as *mut c_void,
            &mut dx_ptr as *mut *mut c_void as *mut c_void,
            &mut half_dim_i as *mut i32 as *mut c_void,
            &mut total_tokens_i as *mut i32 as *mut c_void,
        ];
        let total_pairs = total / 2;
        let handle = self.launch_rank1_kernel(KernelId::ROPE_BACKWARD, &mut args, total_pairs)?;
        Ok((Box::new(dx_storage), handle))
    }

    /// Softmax backward, one warp per row: `dx_i = s_i * (g_i - sum_j g_j s_j)`.
    fn softmax_backward(
        &self,
        out_grad: &dyn BackendStorage,
        softmax_out: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let g_s = out_grad
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("softmax_backward: out_grad is not CudaStorage".into())
            })?;
        let s_s = softmax_out
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("softmax_backward: softmax_out is not CudaStorage".into())
            })?;
        Self::ensure_f32_input("softmax_backward out_grad", g_s)?;
        Self::ensure_f32_input("softmax_backward softmax_out", s_s)?;

        let row_len = *out_shape.dims().last().unwrap_or(&1);
        let total = out_shape.elem_count();
        if row_len == 0 || total % row_len != 0 {
            return Err(Error::Shape(format!(
                "softmax_backward: out holds {total} elements, not a whole number of rows of {row_len}"
            )));
        }
        let rows = total / row_len;

        let dx_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let mut g_ptr = Self::dev_ptr_or_err("softmax_backward out_grad", g_s)?;
        let mut s_ptr = Self::dev_ptr_or_err("softmax_backward softmax_out", s_s)?;
        let mut dx_ptr = Self::dev_ptr_or_err("softmax_backward dx", &dx_storage)?;
        let mut row_len_i = row_len as i32;
        let mut total_i = total as i32;
        let mut args = [
            &mut g_ptr as *mut *mut c_void as *mut c_void,
            &mut s_ptr as *mut *mut c_void as *mut c_void,
            &mut dx_ptr as *mut *mut c_void as *mut c_void,
            &mut row_len_i as *mut i32 as *mut c_void,
            &mut total_i as *mut i32 as *mut c_void,
        ];
        // One warp (32 threads) per row.
        let handle = self.launch_rank1_kernel(KernelId::SOFTMAX_BACKWARD, &mut args, rows * 32)?;
        Ok((Box::new(dx_storage), handle))
    }

    /// Embedding backward: `dweight[token_ids[t], :] += out_grad[t, :]`, with
    /// token ids uploaded as a small U32 buffer and `dweight` zero-filled on
    /// the device stream before the atomic scatter.
    fn embedding_backward(
        &self,
        out_grad: &dyn BackendStorage,
        token_ids: &[u32],
        vocab_size: usize,
        hidden_dim: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let g_s = out_grad
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("embedding_backward: out_grad is not CudaStorage".into())
            })?;
        Self::ensure_f32_input("embedding_backward out_grad", g_s)?;

        let num_tokens = token_ids.len();
        if num_tokens == 0 || hidden_dim == 0 || vocab_size == 0 {
            return Err(Error::Shape(
                "embedding_backward: empty vocab/hidden/tokens".into(),
            ));
        }
        if g_s.shape().elem_count() != num_tokens * hidden_dim {
            return Err(Error::Shape(format!(
                "embedding_backward: out_grad holds {} elements, expected {num_tokens}x{hidden_dim}",
                g_s.shape().elem_count()
            )));
        }

        let dw_shape = Shape::new(vec![vocab_size, hidden_dim]);
        let dw_storage = CudaStorage::alloc_gpu(&dw_shape, DType::F32, self.ordinal)?;

        let ids_shape = Shape::new(vec![num_tokens]);
        let ids_bytes: Vec<u8> = token_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        let ids_storage = CudaStorage::copy_from_host_raw_bytes(
            &ids_bytes,
            &ids_shape,
            DType::U32,
            self.ordinal,
        )?;

        let mut g_ptr = Self::dev_ptr_or_err("embedding_backward out_grad", g_s)?;
        let mut ids_ptr = Self::dev_ptr_or_err("embedding_backward token_ids", &ids_storage)?;
        let mut dw_ptr = Self::dev_ptr_or_err("embedding_backward dweight", &dw_storage)?;

        let dw_total = vocab_size * hidden_dim;
        let mut dw_total_i = dw_total as i32;
        let mut zero_args = [
            &mut dw_ptr as *mut *mut c_void as *mut c_void,
            &mut dw_total_i as *mut i32 as *mut c_void,
        ];
        self.launch_rank1_kernel(KernelId::ZERO_F32, &mut zero_args, dw_total)?;

        let mut num_tokens_i = num_tokens as i32;
        let mut hidden_dim_i = hidden_dim as i32;
        let mut vocab_size_i = vocab_size as i32;
        let mut args = [
            &mut g_ptr as *mut *mut c_void as *mut c_void,
            &mut ids_ptr as *mut *mut c_void as *mut c_void,
            &mut dw_ptr as *mut *mut c_void as *mut c_void,
            &mut num_tokens_i as *mut i32 as *mut c_void,
            &mut hidden_dim_i as *mut i32 as *mut c_void,
            &mut vocab_size_i as *mut i32 as *mut c_void,
        ];
        let handle = self.launch_rank1_kernel(
            KernelId::EMBEDDING_BACKWARD,
            &mut args,
            num_tokens * hidden_dim,
        )?;
        Ok((Box::new(dw_storage), handle))
    }

    /// Fused log-softmax VJP: one 256-thread block per sequence row.
    fn log_softmax_vjp(
        &self,
        logits: &dyn BackendStorage,
        targets: &dyn BackendStorage,
        d_loss_d_logp: f32,
        ignore_index: u32,
        vocab_size: usize,
        seq_len: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let logits_s = logits
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("log_softmax_vjp: logits is not CudaStorage".into()))?;
        let targets_s = targets
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("log_softmax_vjp: targets is not CudaStorage".into()))?;
        Self::ensure_f32_input("log_softmax_vjp logits", logits_s)?;
        if targets_s.dtype != DType::U32 {
            return Err(Error::DTypeMismatch(format!(
                "log_softmax_vjp targets: expected U32 token ids (got {:?})",
                targets_s.dtype
            )));
        }

        if vocab_size == 0 || seq_len == 0 {
            return Err(Error::Shape("log_softmax_vjp: empty vocab/sequence".into()));
        }
        if logits_s.shape().elem_count() != seq_len * vocab_size {
            return Err(Error::Shape(format!(
                "log_softmax_vjp: logits holds {} elements, expected {seq_len}x{vocab_size}",
                logits_s.shape().elem_count()
            )));
        }
        if targets_s.shape().elem_count() != seq_len {
            return Err(Error::Shape(format!(
                "log_softmax_vjp: targets holds {} elements, expected {seq_len}",
                targets_s.shape().elem_count()
            )));
        }

        let grad_shape = Shape::new(vec![seq_len, vocab_size]);
        let grad_out = CudaStorage::alloc_gpu(&grad_shape, DType::F32, self.ordinal)?;

        let mut l_ptr = Self::dev_ptr_or_err("log_softmax_vjp logits", logits_s)?;
        let mut t_ptr = Self::dev_ptr_or_err("log_softmax_vjp targets", targets_s)?;
        let mut grad_ptr = Self::dev_ptr_or_err("log_softmax_vjp grad_out", &grad_out)?;
        let mut loss_factor = d_loss_d_logp;
        let mut ign_idx = ignore_index;
        let mut vs = vocab_size as i32;
        let mut sl = seq_len as i32;
        let mut args = [
            &mut l_ptr as *mut *mut c_void as *mut c_void,
            &mut t_ptr as *mut *mut c_void as *mut c_void,
            &mut grad_ptr as *mut *mut c_void as *mut c_void,
            &mut loss_factor as *mut f32 as *mut c_void,
            &mut ign_idx as *mut u32 as *mut c_void,
            &mut vs as *mut i32 as *mut c_void,
            &mut sl as *mut i32 as *mut c_void,
        ];
        let handle = self.launch_kernel_config(
            KernelId::LOG_SOFTMAX_VJP,
            (seq_len as u32, 1, 1),
            (256, 1, 1),
            0,
            &mut args,
        )?;
        Ok((Box::new(grad_out), handle))
    }

    /// Native LoRA accumulator: `out = base + scale * (x @ A^T) @ B^T`.
    /// The low-rank activation `h = x @ A^T` is a cuBLAS matmul; the second
    /// projection and the scaled add are fused into one kernel, so no delta
    /// buffer is materialized.
    fn lora_accumulate(
        &self,
        base: &dyn BackendStorage,
        x: &dyn BackendStorage,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        scale: f32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_dims = x.shape().dims();
        let (batch, in_features) = match x_dims.len() {
            1 => (1, x_dims[0]),
            2 => (x_dims[0], x_dims[1]),
            _ => (
                x_dims[..x_dims.len() - 1].iter().product(),
                x_dims[x_dims.len() - 1],
            ),
        };
        let (rank, in_features_a) = (a.shape().dims()[0], a.shape().dims()[1]);
        let (out_features, rank_b) = (b.shape().dims()[0], b.shape().dims()[1]);
        if rank != rank_b {
            return Err(Error::Shape(format!(
                "lora_accumulate: A rank {rank} != B rank {rank_b}"
            )));
        }
        if in_features != in_features_a {
            return Err(Error::Shape(format!(
                "lora_accumulate: x in_features {in_features} != A in_features {in_features_a}"
            )));
        }

        // x as [batch, in_features] (relabel is unimplemented on CudaStorage,
        // so non-2-D inputs take the upload path, exactly like the default).
        let target_x_shape = Shape::new(vec![batch, in_features]);
        let owned_x_2d;
        let x_2d: &dyn BackendStorage = if x_dims.len() == 2 {
            x
        } else if let Ok(relabeled) = x.relabel_storage(&target_x_shape) {
            owned_x_2d = relabeled;
            owned_x_2d.as_ref()
        } else {
            let vec_x = x.to_cpu_vec_f32()?;
            owned_x_2d = self.from_cpu(&vec_x, &target_x_shape, DType::F32)?;
            owned_x_2d.as_ref()
        };

        let h_shape = Shape::new(vec![batch, rank]);
        let (h_storage, h_handle) = self.matmul(x_2d, a, &h_shape)?;
        // Same stream as the fused epilogue below: no host wait is needed.
        drop(h_handle);

        let delta_shape = Shape::new(vec![batch, out_features]);
        let owned_base_2d;
        let base_2d: &dyn BackendStorage = if base.shape().dims().len() == 2 {
            base
        } else if let Ok(relabeled) = base.relabel_storage(&delta_shape) {
            owned_base_2d = relabeled;
            owned_base_2d.as_ref()
        } else {
            let vec_base = base.to_cpu_vec_f32()?;
            owned_base_2d = self.from_cpu(&vec_base, &delta_shape, DType::F32)?;
            owned_base_2d.as_ref()
        };

        let b_s = b
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("lora_accumulate: b is not CudaStorage".into()))?;
        let h_s = h_storage
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("lora_accumulate: h is not CudaStorage".into()))?;
        let base_s = base_2d
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("lora_accumulate: base is not CudaStorage".into()))?;
        Self::ensure_f32_input("lora_accumulate b", b_s)?;
        Self::ensure_f32_input("lora_accumulate h", h_s)?;
        Self::ensure_f32_input("lora_accumulate base", base_s)?;
        if base_s.shape().elem_count() != batch * out_features {
            return Err(Error::Shape(format!(
                "lora_accumulate: base holds {} elements, expected {}",
                base_s.shape().elem_count(),
                batch * out_features
            )));
        }

        let out_storage = CudaStorage::alloc_gpu(&delta_shape, DType::F32, self.ordinal)?;
        let mut h_ptr = Self::dev_ptr_or_err("lora_accumulate h", h_s)?;
        let mut b_ptr = Self::dev_ptr_or_err("lora_accumulate b", b_s)?;
        let mut base_ptr = Self::dev_ptr_or_err("lora_accumulate base", base_s)?;
        let mut out_ptr = Self::dev_ptr_or_err("lora_accumulate out", &out_storage)?;
        let mut rank_i = rank as i32;
        let mut out_features_i = out_features as i32;
        let mut scale_f = scale;
        let mut total_i = (batch * out_features) as i32;
        let mut args = [
            &mut h_ptr as *mut *mut c_void as *mut c_void,
            &mut b_ptr as *mut *mut c_void as *mut c_void,
            &mut base_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut rank_i as *mut i32 as *mut c_void,
            &mut out_features_i as *mut i32 as *mut c_void,
            &mut scale_f as *mut f32 as *mut c_void,
            &mut total_i as *mut i32 as *mut c_void,
        ];
        let handle =
            self.launch_rank1_kernel(KernelId::LORA_ACCUMULATE, &mut args, batch * out_features)?;

        let out_storage: Box<dyn BackendStorage> = Box::new(out_storage);
        if out_storage.shape().dims() == out_shape.dims() {
            Ok((out_storage, handle))
        } else if let Ok(relabeled) = out_storage.relabel_storage(out_shape) {
            Ok((relabeled, handle))
        } else {
            let vec_out = out_storage.to_cpu_vec_f32()?;
            Ok((self.from_cpu(&vec_out, out_shape, DType::F32)?, handle))
        }
    }
}

impl OptimizerOps for CudaDevice {
    fn fused_adamw_step(
        &self,
        p: &dyn BackendStorage,
        g: &dyn BackendStorage,
        m: &dyn BackendStorage,
        v: &dyn BackendStorage,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        bc1: f32,
        bc2: f32,
        total: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        let p_storage = as_f32_cuda("fused_adamw_step p", p)?;
        let g_storage = as_f32_cuda("fused_adamw_step g", g)?;
        let m_storage = as_f32_cuda("fused_adamw_step m", m)?;
        let v_storage = as_f32_cuda("fused_adamw_step v", v)?;
        for (label, st) in [
            ("p", p_storage),
            ("g", g_storage),
            ("m", m_storage),
            ("v", v_storage),
        ] {
            check_optimizer_len(label, st, total)?;
        }

        let mut p_ptr = Self::dev_ptr_or_err("fused_adamw_step p", p_storage)?;
        let mut g_ptr = Self::dev_ptr_or_err("fused_adamw_step g", g_storage)?;
        let mut m_ptr = Self::dev_ptr_or_err("fused_adamw_step m", m_storage)?;
        let mut v_ptr = Self::dev_ptr_or_err("fused_adamw_step v", v_storage)?;
        let mut lr_val = lr;
        let mut beta1_val = beta1;
        let mut beta2_val = beta2;
        let mut eps_val = eps;
        let mut wd_val = weight_decay;
        let mut bc1_val = bc1;
        let mut bc2_val = bc2;
        let mut n_i = total as i32;
        let mut args = [
            &mut p_ptr as *mut *mut c_void as *mut c_void,
            &mut g_ptr as *mut *mut c_void as *mut c_void,
            &mut m_ptr as *mut *mut c_void as *mut c_void,
            &mut v_ptr as *mut *mut c_void as *mut c_void,
            &mut lr_val as *mut f32 as *mut c_void,
            &mut beta1_val as *mut f32 as *mut c_void,
            &mut beta2_val as *mut f32 as *mut c_void,
            &mut eps_val as *mut f32 as *mut c_void,
            &mut wd_val as *mut f32 as *mut c_void,
            &mut bc1_val as *mut f32 as *mut c_void,
            &mut bc2_val as *mut f32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        self.launch_rank1_kernel(KernelId::FUSED_ADAMW_STEP, &mut args, total)
    }

    fn fused_lion_step(
        &self,
        p: &dyn BackendStorage,
        g: &dyn BackendStorage,
        exp_avg: &dyn BackendStorage,
        lr: f32,
        beta1: f32,
        beta2: f32,
        weight_decay: f32,
        total: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        let p_storage = as_f32_cuda("fused_lion_step p", p)?;
        let g_storage = as_f32_cuda("fused_lion_step g", g)?;
        let exp_storage = as_f32_cuda("fused_lion_step exp_avg", exp_avg)?;
        for (label, st) in [
            ("p", p_storage),
            ("g", g_storage),
            ("exp_avg", exp_storage),
        ] {
            check_optimizer_len(label, st, total)?;
        }

        let mut p_ptr = Self::dev_ptr_or_err("fused_lion_step p", p_storage)?;
        let mut g_ptr = Self::dev_ptr_or_err("fused_lion_step g", g_storage)?;
        let mut exp_ptr = Self::dev_ptr_or_err("fused_lion_step exp_avg", exp_storage)?;
        let mut lr_val = lr;
        let mut beta1_val = beta1;
        let mut beta2_val = beta2;
        let mut wd_val = weight_decay;
        let mut n_i = total as i32;
        let mut args = [
            &mut p_ptr as *mut *mut c_void as *mut c_void,
            &mut g_ptr as *mut *mut c_void as *mut c_void,
            &mut exp_ptr as *mut *mut c_void as *mut c_void,
            &mut lr_val as *mut f32 as *mut c_void,
            &mut beta1_val as *mut f32 as *mut c_void,
            &mut beta2_val as *mut f32 as *mut c_void,
            &mut wd_val as *mut f32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        self.launch_rank1_kernel(KernelId::FUSED_LION_STEP, &mut args, total)
    }

    fn fused_madam_step(
        &self,
        p: &dyn BackendStorage,
        g: &dyn BackendStorage,
        m: &dyn BackendStorage,
        v: &dyn BackendStorage,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        gamma: f32,
        weight_decay: f32,
        bc1: f32,
        bc2: f32,
        total: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        let p_storage = as_f32_cuda("fused_madam_step p", p)?;
        let g_storage = as_f32_cuda("fused_madam_step g", g)?;
        let m_storage = as_f32_cuda("fused_madam_step m", m)?;
        let v_storage = as_f32_cuda("fused_madam_step v", v)?;
        for (label, st) in [
            ("p", p_storage),
            ("g", g_storage),
            ("m", m_storage),
            ("v", v_storage),
        ] {
            check_optimizer_len(label, st, total)?;
        }

        let mut p_ptr = Self::dev_ptr_or_err("fused_madam_step p", p_storage)?;
        let mut g_ptr = Self::dev_ptr_or_err("fused_madam_step g", g_storage)?;
        let mut m_ptr = Self::dev_ptr_or_err("fused_madam_step m", m_storage)?;
        let mut v_ptr = Self::dev_ptr_or_err("fused_madam_step v", v_storage)?;
        let mut lr_val = lr;
        let mut beta1_val = beta1;
        let mut beta2_val = beta2;
        let mut eps_val = eps;
        let mut gamma_val = gamma;
        let mut wd_val = weight_decay;
        let mut bc1_val = bc1;
        let mut bc2_val = bc2;
        let mut n_i = total as i32;
        let mut args = [
            &mut p_ptr as *mut *mut c_void as *mut c_void,
            &mut g_ptr as *mut *mut c_void as *mut c_void,
            &mut m_ptr as *mut *mut c_void as *mut c_void,
            &mut v_ptr as *mut *mut c_void as *mut c_void,
            &mut lr_val as *mut f32 as *mut c_void,
            &mut beta1_val as *mut f32 as *mut c_void,
            &mut beta2_val as *mut f32 as *mut c_void,
            &mut eps_val as *mut f32 as *mut c_void,
            &mut gamma_val as *mut f32 as *mut c_void,
            &mut wd_val as *mut f32 as *mut c_void,
            &mut bc1_val as *mut f32 as *mut c_void,
            &mut bc2_val as *mut f32 as *mut c_void,
            &mut n_i as *mut i32 as *mut c_void,
        ];
        self.launch_rank1_kernel(KernelId::FUSED_MADAM_STEP, &mut args, total)
    }
}

/// Downcasts a backend storage to CUDA and rejects non-F32 early.
fn as_f32_cuda<'a>(label: &str, s: &'a dyn BackendStorage) -> Result<&'a CudaStorage> {
    let storage = s
        .as_any()
        .downcast_ref::<CudaStorage>()
        .ok_or_else(|| Error::Backend(format!("{label} is not CudaStorage")))?;
    CudaDevice::ensure_f32_input(label, storage)?;
    Ok(storage)
}

/// Rejects an optimizer operand that is shorter than the caller's element
/// count, and a count that does not fit the kernel's `int n` argument.
fn check_optimizer_len(label: &str, s: &CudaStorage, total: usize) -> Result<()> {
    if total > i32::MAX as usize {
        return Err(Error::Shape(format!(
            "optimizer {label}: total {total} exceeds i32::MAX"
        )));
    }
    let elems = s.shape.elem_count();
    if elems < total {
        return Err(Error::Shape(format!(
            "optimizer {label}: holds {elems} elements, need {total}"
        )));
    }
    Ok(())
}
