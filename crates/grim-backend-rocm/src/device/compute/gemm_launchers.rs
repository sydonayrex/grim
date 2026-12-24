//! Core tensor computation, GEMM, elementwise, autograd, and optimizer operations for `RocmDevice`.
//! GEMM launchers: rocBLAS/decode paths, WMMA (incl. fused dequant-GEMM), FP8 RDNA4, matmul ops.

use std::collections::HashMap;
use std::ffi::c_void;

use std::sync::OnceLock;
use std::sync::atomic::Ordering;

use grim_tensor::backend::ComputeHandle;
use grim_tensor::dtype::{ArithType, DType, Storage as DTypeStorage};
use grim_tensor::error::{Error, Result};
use grim_tensor::{BackendStorage, Shape};
use std::sync::Arc;

use crate::device::gemm_tuning::{
    GemmTileConfig, lookup_gemm_config_for_shape, lookup_solution_index,
};
use crate::device::hardware_spec::HardwareSpec;
use crate::device::roc_device::RocmDevice;
use crate::kernels::tile_picker::{ShapeDims, pick_tiles_for_quant, streamk_split_for};
use crate::memory::storage::RocmStorage;
use crate::{
    HipDim3, HipMemcpyKind, ROCBLAS_GEMM_FLAGS_NONE, RocblasInt, RocblasOperation, RocmHandle, arg,
    arith_to_compute_dtype, arith_to_rocblas_dtype, check_hip, hipMemGetInfo, rocblas_gemm_ex,
    rocblas_gemm_strided_batched_ex, rocblas_set_stream, rocblas_sgemm, rocblas_status_success,
    select_gemm_algo,
};

impl RocmDevice {
    /// WI 2.4.4-2c — dispatch `grim_decode_gemm_f16` and return the [see: `launch_compute_kernel`, `DecodeGemmConfig::enabled`]
    pub(crate) fn launch_decode_gemm_f16(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("decode_gemm: a has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("decode_gemm: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("decode_gemm: out has no device ptr".into()))?;

        const BLOCK_SIZE: usize = 256;
        let total_elems = m * n;
        let grid_x = (total_elems.div_ceil(BLOCK_SIZE)) as u32;
        let grid_dim = HipDim3::new(grid_x, 1, 1);
        let block_dim = HipDim3::new(BLOCK_SIZE as u32, 1, 1);

        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        // Row-major strides in fp16 elements (not bytes).
        let stride_a = k; // A[M, K]
        let stride_b = k; // B[N, K] natural weight (SPEED-ROC-16 contract)
        let stride_c = n; // C[M, N]
        let mut sa = stride_a as i32;
        let mut sb = stride_b as i32;
        let mut sc = stride_c as i32;

        let solution_index = lookup_solution_index(m, n, k, &self.gpu_target, ArithType::F16);
        self.launch_compute_kernel_with_solution(
            "grim_decode_gemm_f16",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
                arg(&mut sa),
                arg(&mut sb),
                arg(&mut sc),
            ],
            Some(solution_index),
            0,
        )
    }

    /// Launch rocBLAS F16 GEMM directly on active stream (used for decode dispatch and graph capture).
    pub(crate) fn launch_rocblas_gemm_f16(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        use crate::device::rocblas::*;
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let handle = self.get_rocblas_handle()?;
        let stream = self.active_stream();
        unsafe {
            let _ = rocblas_set_stream(handle, stream);
        }
        let alpha: f32 = 1.0f32;
        let beta: f32 = 0.0f32;
        let a_ptr_void = a_storage.device_ptr_checked()? as *const c_void;
        let b_ptr_void = b_storage.device_ptr_checked()? as *const c_void;
        let out_ptr_void = out_storage.device_ptr_checked()? as *mut c_void;
        let alpha_ptr = &alpha as *const f32 as *const c_void;
        let beta_ptr = &beta as *const f32 as *const c_void;
        let solution_index = lookup_solution_index(m, n, k, &self.gpu_target, ArithType::F16);
        unsafe {
            // SPEED-ROC-16: C = A @ B^T, B stored (N, K). transA=Trans, transB=NoTrans;
            // m=N, n=M, k=K, A=b_ptr (lda=K), B=a_ptr (ldb=K), C=D=out (ldc/ldd=N).
            let mut status = rocblas_gemm_ex(
                handle,
                RocblasOperation::Transpose,
                RocblasOperation::None,
                n as RocblasInt,
                m as RocblasInt,
                k as RocblasInt,
                alpha_ptr,
                b_ptr_void,
                rocblas_datatype::f16_r,
                k as RocblasInt,
                a_ptr_void,
                rocblas_datatype::f16_r,
                k as RocblasInt,
                beta_ptr,
                out_ptr_void,
                rocblas_datatype::f16_r,
                n as RocblasInt,
                out_ptr_void,
                rocblas_datatype::f16_r,
                n as RocblasInt,
                rocblas_datatype::f32_r,
                select_gemm_algo(solution_index),
                solution_index as RocblasInt,
                ROCBLAS_GEMM_FLAGS_NONE,
            );
            if status != rocblas_status_success && solution_index != 0 {
                // Tuned solution_index may not exist on this arch or kernel configuration (status 11: invalid value);
                // fall back to default standard rocBLAS algorithm.
                status = rocblas_gemm_ex(
                    handle,
                    RocblasOperation::Transpose,
                    RocblasOperation::None,
                    n as RocblasInt,
                    m as RocblasInt,
                    k as RocblasInt,
                    alpha_ptr,
                    b_ptr_void,
                    rocblas_datatype::f16_r,
                    k as RocblasInt,
                    a_ptr_void,
                    rocblas_datatype::f16_r,
                    k as RocblasInt,
                    beta_ptr,
                    out_ptr_void,
                    rocblas_datatype::f16_r,
                    n as RocblasInt,
                    out_ptr_void,
                    rocblas_datatype::f16_r,
                    n as RocblasInt,
                    rocblas_datatype::f32_r,
                    rocblas_gemm_algo::standard,
                    0 as RocblasInt,
                    ROCBLAS_GEMM_FLAGS_NONE,
                );
            }
            if status != rocblas_status_success {
                return Err(Error::Backend(format!(
                    "rocblas_gemm_ex failed with code {status}"
                )));
            }
        }
        Ok(stream)
    }

    /// Launch rocBLAS F16 x F16 -> F32 GEMM directly on active stream.
    /// Used for accelerated prefill dequant GEMM (A: f16, B: f16, C/D: f32, compute: f32).
    pub(crate) fn launch_rocblas_gemm_f16_f32(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        use crate::device::rocblas::*;
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let handle = self.get_rocblas_handle()?;
        let stream = self.active_stream();
        unsafe {
            let _ = rocblas_set_stream(handle, stream);
        }
        let alpha: f32 = 1.0f32;
        let beta: f32 = 0.0f32;
        let a_ptr_void = a_storage.device_ptr_checked()? as *const c_void;
        let b_ptr_void = b_storage.device_ptr_checked()? as *const c_void;
        let out_ptr_void = out_storage.device_ptr_checked()? as *mut c_void;
        let alpha_ptr = &alpha as *const f32 as *const c_void;
        let beta_ptr = &beta as *const f32 as *const c_void;
        unsafe {
            // C = A @ B^T, B stored (N, K). transA=Trans, transB=NoTrans;
            // m=N, n=M, k=K, A=b_ptr (lda=K), B=a_ptr (ldb=K), C=D=out (ldc/ldd=N).
            let status = rocblas_gemm_ex(
                handle,
                RocblasOperation::Transpose,
                RocblasOperation::None,
                n as RocblasInt,
                m as RocblasInt,
                k as RocblasInt,
                alpha_ptr,
                b_ptr_void,
                rocblas_datatype::f16_r,
                k as RocblasInt,
                a_ptr_void,
                rocblas_datatype::f16_r,
                k as RocblasInt,
                beta_ptr,
                out_ptr_void,
                rocblas_datatype::f32_r,
                n as RocblasInt,
                out_ptr_void,
                rocblas_datatype::f32_r,
                n as RocblasInt,
                rocblas_datatype::f32_r,
                rocblas_gemm_algo::standard,
                0 as RocblasInt,
                ROCBLAS_GEMM_FLAGS_NONE,
            );
            if status != rocblas_status_success {
                return Err(Error::Backend(format!(
                    "rocblas_gemm_ex (f16,f16->f32) failed with code {status}"
                )));
            }
        }
        Ok(stream)
    }

    /// SPEED-ROC-PREFILL: Accelerated prefill GEMM for IQ-family weights (IQ4_NL, IQ4_XS, IQ3_S)
    /// Dequantizes the packed weight once directly to F16 into transient prefill scratch,
    /// converts activation A from F32 to F16 (or reuses F16 A), then executes rocBLAS gemm_ex
    /// with mixed precision (A: F16, B: F16 -> C/D: F32).
    pub(crate) fn launch_iq_prefill_dequant_rocblas_f16(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        format_tag: &str,
    ) -> Result<()> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let n_elements = n * k;
        let weight_bytes = n_elements * 2; // F16 = 2 bytes per weight

        // 1. Ensure transient weight F16 scratch buffer
        let mut w_guard = self
            .prefill_iq_weight_f16_buf
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let need_w_alloc = match w_guard.as_ref() {
            Some(s) => s.bytes < weight_bytes,
            None => true,
        };
        if need_w_alloc {
            let shape = Shape::new(vec![n_elements]);
            *w_guard = Some(RocmStorage::alloc_gpu(
                &shape,
                DType {
                    arith: ArithType::F16,
                    storage: DTypeStorage::Native,
                },
                &self.allocator,
                self.ordinal,
            )?);
        }
        let w_f16 = w_guard
            .as_ref()
            .ok_or_else(|| Error::Backend("gemm_launchers: w_guard is None".into()))?;

        // 2. Dequantize packed weight directly to F16
        match format_tag {
            "iq4nl" => {
                let n_blocks = n_elements / 32;
                self.launch_dequant_iq4nl_f16(b_storage, w_f16, n_blocks)?;
            }
            "iq4xs" => {
                let n_blocks = n_elements / 256;
                self.launch_dequant_iq4xs_f16(b_storage, w_f16, n_blocks)?;
            }
            "iq3s" => {
                let n_blocks = n_elements / 256;
                self.launch_dequant_iq3s_f16(b_storage, w_f16, n_blocks)?;
            }
            "iq2xs" => {
                let n_blocks = n_elements / 256;
                self.launch_dequant_iq2xs_f16(b_storage, w_f16, n_blocks)?;
            }
            "iq2xxs" => {
                let n_blocks = n_elements / 256;
                self.launch_dequant_iq2xxs_f16(b_storage, w_f16, n_blocks)?;
            }
            "iq2s" => {
                let n_blocks = n_elements / 256;
                self.launch_dequant_iq2s_f16(b_storage, w_f16, n_blocks)?;
            }
            "iq3xxs" => {
                let n_blocks = n_elements / 256;
                self.launch_dequant_iq3xxs_f16(b_storage, w_f16, n_blocks)?;
            }
            "q4k" | "q5k" | "q3k" => {
                let n_blocks = n_elements / 256;
                let kname = match format_tag {
                    "q4k" => "grim_dequant_q4k_f16",
                    "q5k" => "grim_dequant_q5k_f16",
                    _ => "grim_dequant_q3k_f16",
                };
                let mut src_ptr = b_storage.device_ptr_checked()?;
                let mut dst_ptr = w_f16.device_ptr_checked()?;
                let mut nb_i = n_blocks as i32;
                let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
                self.launch_compute_kernel(
                    kname,
                    HipDim3::new(n_blocks as u32, 1, 1),
                    HipDim3::new(256, 1, 1),
                    &mut [arg(&mut src_ptr), arg(&mut dst_ptr), arg(&mut nb_i)],
                )?;
            }
            other => {
                return Err(Error::Backend(format!(
                    "launch_iq_prefill_dequant_rocblas_f16 unsupported format {other}"
                )));
            }
        }

        // Prefill A conversion must always run before the WMMA kernel: only
        // `grim_wmma_f16_tn_128x128x32` exists. There is no f32-A WMMA variant
        // (the launcher used to name `grim_wmma_f32_tn_128x128x32`, which is
        // defined nowhere), so the "round on the LDS store" fusion was never
        // available and the launch failed with hipModuleGetFunction 500.
        // Converting first applies the same RNE rounding the fused store
        // would have, so the result is unchanged, just one extra pass.
        // `GRIM_PREFILL_CVT_FUSION` no longer has an effect on this path.
        let use_wmma =
            matches!(self.gpu_target.as_str(), "gfx1200" | "gfx1201") && k % 16 == 0 && n % 16 == 0;
        let cvt_fused = false;

        // 3. Prepare activation A in F16 (skipped when the WMMA kernel reads f32 A)
        let a_f16_storage = if Self::is_fp16_activation(a_storage) || cvt_fused {
            None
        } else {
            let a_elems = m * k;
            let a_bytes = a_elems * 2;
            let mut a_guard = self
                .prefill_act_f16_buf
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let need_a_alloc = match a_guard.as_ref() {
                Some(s) => s.bytes < a_bytes,
                None => true,
            };
            if need_a_alloc {
                let shape = Shape::new(vec![a_elems]);
                *a_guard = Some(RocmStorage::alloc_gpu(
                    &shape,
                    DType {
                        arith: ArithType::F16,
                        storage: DTypeStorage::Native,
                    },
                    &self.allocator,
                    self.ordinal,
                )?);
            }
            let a_f16 = a_guard
                .as_ref()
                .ok_or_else(|| Error::Backend("gemm_launchers: a_guard is None".into()))?;
            let mut sptr = a_storage
                .device_ptr
                .ok_or_else(|| Error::Backend("cvt A: src ptr".into()))?;
            let mut dptr = a_f16
                .device_ptr
                .ok_or_else(|| Error::Backend("cvt A: dst ptr".into()))?;
            let mut n_i = a_elems as i32;
            let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
            // The WMMA path needs real f16 A: only the f16-A kernel exists.
            self.launch_compute_kernel(
                "grim_cvt_f32_f16",
                HipDim3::new(1024, 1, 1),
                HipDim3::new(256, 1, 1),
                &mut [arg(&mut sptr), arg(&mut dptr), arg(&mut n_i)],
            )?;
            Some(a_guard)
        };

        let a_act = match &a_f16_storage {
            Some(g) => g.as_ref().ok_or_else(|| {
                Error::Backend("gemm_launchers: a_f16_storage guard is None".into())
            })?,
            None => a_storage,
        };

        // 4. Dispatch mixed-precision GEMM (A: F16 or F32, B: F16 -> C/D: F32).
        // On RDNA4 (gfx1200/gfx1201), ROCm 10.1 rocBLAS/hipBLASLt with atomics_not_allowed
        // falls back to scalar MT64x32x8 FMA (~4.5 TFLOP/s); use our tiled RDNA4 WMMA kernel.
        if use_wmma {
            self.launch_wmma_f16_tn_128x128x32(a_act, w_f16, out_storage, m, n, k)?;
        } else {
            self.launch_rocblas_gemm_f16_f32(a_act, w_f16, out_storage, m, n, k)?;
        }
        Ok(())
    }

    /// Thin A/B wrapper around [`Self::launch_iq_prefill_dequant_rocblas_f16`]
    /// so an integration test can time the prefill dequant + F16 GEMM route for
    /// a format against the LDS-tiled fused kernel. No behaviour of its own.
    pub fn launch_iq_prefill_dequant_f16_gemm_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        format_tag: &str,
    ) -> Result<()> {
        self.launch_iq_prefill_dequant_rocblas_f16(
            a_storage,
            b_storage,
            out_storage,
            m,
            n,
            k,
            format_tag,
        )
    }

    /// Launch the Q8_1 activation quantizer with an optional f16 mirror.
    ///
    /// The mirror is written from the activation value the quantizer already
    /// holds in a register, so a caller that needs both the q8_1 payload and
    /// the same tensor as f16 pays one pass instead of a quantize plus a
    /// standalone `grim_cvt_f32_f16`.
    ///
    /// `dst_f16 = None` passes a null mirror pointer: the kernel must then be
    /// byte-identical to [`Self::launch_quantize_q8_1`]. The 4-argument entry
    /// stays in place for every existing caller (its only launch site lives in
    /// `device/compute/dot_gemv.rs`), which is why this is a second kernel
    /// entry rather than a changed ABI.
    pub fn launch_quantize_q8_1_f16(
        &self,
        src: &RocmStorage,
        dst_q8: &RocmStorage,
        dst_f16: Option<&RocmStorage>,
        m: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let src_ptr = src
            .device_ptr
            .ok_or_else(|| Error::Backend("quantize_q8_1_f16: src has no device ptr".into()))?;
        let dst_ptr = dst_q8
            .device_ptr
            .ok_or_else(|| Error::Backend("quantize_q8_1_f16: dst has no device ptr".into()))?;
        let mut f16_ptr: u64 = match dst_f16 {
            Some(t) => t.device_ptr.ok_or_else(|| {
                Error::Backend("quantize_q8_1_f16: dst_f16 has no device ptr".into())
            })?,
            None => 0,
        };
        let n_q_blocks = k / 32;
        let total_blocks = (n_q_blocks * m) as u32;
        let grid_dim = HipDim3::new(total_blocks, 1, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let mut sptr = src_ptr;
        let mut dptr = dst_ptr;
        let mut kk = k as i32;
        let mut mm = m as i32;
        self.launch_compute_kernel(
            "grim_quantize_q8_1_f16",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut sptr),
                arg(&mut dptr),
                arg(&mut kk),
                arg(&mut mm),
                arg(&mut f16_ptr),
            ],
        )
    }

    pub(crate) fn launch_wmma_f16_tn_128x128x32(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let mut aptr = a_storage.device_ptr_checked()?;
        let mut bptr = b_storage.device_ptr_checked()?;
        let mut optr = out_storage.device_ptr_checked()?;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        let grid_dim = HipDim3::new(n.div_ceil(128) as u32, m.div_ceil(128) as u32, 1);
        let block_dim = HipDim3::new(256, 1, 1);
        // A f32 activation is rounded to f16 on the LDS store by the f32-A
        // variant (same rounding, same WMMA order), so a caller holding f32 A
        // needs no separate grim_cvt_f32_f16 pass.
        // Only the f16-A kernel exists: a f32 A must be converted by the
        // caller (see launch_iq_prefill_dequant_rocblas_f16).
        let kname = if Self::is_fp16_activation(a_storage) {
            "grim_wmma_f16_tn_128x128x32"
        } else {
            return Err(Error::Backend(
                "launch_wmma_f16_tn_128x128x32: f32 A unsupported (no grim_wmma_f32_tn kernel); convert A to f16 first"
                    .into(),
            ));
        };
        self.launch_compute_kernel(
            kname,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Enqueues the JIT-compiled WMMA matrix-core GEMM kernel (WI-G).
    pub(crate) fn launch_wmma_gemm(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_gemm: a has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_gemm: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_gemm: out has no device ptr".into()))?;

        let is_native_wmma = matches!(
            crate::quantization::gcn_arch(&self.gpu_target),
            crate::quantization::GcnArch::RDNA3
                | crate::quantization::GcnArch::RDNA4
                | crate::quantization::GcnArch::UDNA
        );

        let (grid_dim, block_dim) = if is_native_wmma {
            // Native rocWMMA path: 16x16 tile per block, 1 wavefront (32 threads for W32).
            let grid_x = n.div_ceil(16) as u32;
            let grid_y = m.div_ceil(16) as u32;
            (HipDim3::new(grid_x, grid_y, 1), HipDim3::new(32, 1, 1))
        } else {
            // Scalar fallback path: 1D grid of 256 threads.
            const BLOCK_SIZE: usize = 256;
            let total_elems = m * n;
            let grid_x = (total_elems.div_ceil(BLOCK_SIZE)) as u32;
            (
                HipDim3::new(grid_x, 1, 1),
                HipDim3::new(BLOCK_SIZE as u32, 1, 1),
            )
        };

        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        let stride_a = k; // A[M, K]
        let stride_b = n; // B[K, N]
        let stride_c = n; // C[M, N]
        let mut sa = stride_a as i32;
        let mut sb = stride_b as i32;
        let mut sc = stride_c as i32;

        let solution_index = lookup_solution_index(m, n, k, &self.gpu_target, ArithType::F16);
        self.launch_compute_kernel_with_solution(
            "grim_wmma_gemm",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
                arg(&mut sa),
                arg(&mut sb),
                arg(&mut sc),
            ],
            Some(solution_index),
            0,
        )
    }

    /// Enqueues the pre-transposed / column-major B WMMA kernel (fastest path).
    pub fn launch_wmma_gemm_b_transposed(
        &self,
        a_storage: &RocmStorage,
        b_col_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_gemm_b_transposed: a has no device ptr".into()))?;
        let b_ptr = b_col_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_gemm_b_transposed: b has no device ptr".into()))?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("wmma_gemm_b_transposed: out has no device ptr".into())
        })?;

        let is_rdna4 = matches!(
            crate::quantization::gcn_arch(&self.gpu_target),
            crate::quantization::GcnArch::RDNA4 | crate::quantization::GcnArch::UDNA
        );

        // Architectural policy: Multi-wave workgroup (RDNA4) pays off when M >= 16 (reusing larger
        // activation matrices in LDS). For decode shapes (M < 16), single-wave R3 avoids barrier stalls.
        if is_rdna4 && m >= 16 {
            return self.launch_wmma_gemm_b_transposed_rdna4(
                a_storage,
                b_col_storage,
                out_storage,
                m,
                n,
                k,
            );
        }

        let is_native_wmma = matches!(
            crate::quantization::gcn_arch(&self.gpu_target),
            crate::quantization::GcnArch::RDNA3
                | crate::quantization::GcnArch::RDNA4
                | crate::quantization::GcnArch::UDNA
        );

        let (grid_dim, block_dim) = if is_native_wmma {
            let grid_x = n.div_ceil(32) as u32;
            let grid_y = m.div_ceil(16) as u32;
            (HipDim3::new(grid_x, grid_y, 1), HipDim3::new(32, 1, 1))
        } else {
            const BLOCK_SIZE: usize = 256;
            let total_elems = m * n;
            let grid_x = (total_elems.div_ceil(BLOCK_SIZE)) as u32;
            (
                HipDim3::new(grid_x, 1, 1),
                HipDim3::new(BLOCK_SIZE as u32, 1, 1),
            )
        };

        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        let stride_a = k; // A[M, K]
        let stride_b_col = k; // B_col[N, K], leading dimension is K
        let stride_c = n; // C[M, N]
        let mut sa = stride_a as i32;
        let mut sb = stride_b_col as i32;
        let mut sc = stride_c as i32;

        let solution_index = lookup_solution_index(m, n, k, &self.gpu_target, ArithType::F16);
        self.launch_compute_kernel_with_solution(
            "grim_wmma_gemm_b_transposed",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
                arg(&mut sa),
                arg(&mut sb),
                arg(&mut sc),
            ],
            Some(solution_index),
            0,
        )
    }

    /// Enqueues the RDNA4-specific multi-wave (16x64 tile per block) WMMA kernel.
    pub(crate) fn launch_wmma_gemm_b_transposed_rdna4(
        &self,
        a_storage: &RocmStorage,
        b_col_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage.device_ptr.ok_or_else(|| {
            Error::Backend("wmma_gemm_b_transposed_rdna4: a has no device ptr".into())
        })?;
        let b_ptr = b_col_storage.device_ptr.ok_or_else(|| {
            Error::Backend("wmma_gemm_b_transposed_rdna4: b has no device ptr".into())
        })?;
        let out_ptr = out_storage.device_ptr.ok_or_else(|| {
            Error::Backend("wmma_gemm_b_transposed_rdna4: out has no device ptr".into())
        })?;

        // 4 tiles of 16 along N = 64 elements of N per workgroup (2 waves: 64 threads).
        let grid_x = n.div_ceil(64) as u32;
        let grid_y = m.div_ceil(16) as u32;
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(64, 1, 1);

        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        let stride_a = k;
        let stride_b_col = k;
        let stride_c = n;
        let mut sa = stride_a as i32;
        let mut sb = stride_b_col as i32;
        let mut sc = stride_c as i32;

        let solution_index = lookup_solution_index(m, n, k, &self.gpu_target, ArithType::F16);
        self.launch_compute_kernel_with_solution(
            "grim_wmma_gemm_b_transposed_rdna4",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
                arg(&mut sa),
                arg(&mut sb),
                arg(&mut sc),
            ],
            Some(solution_index),
            0,
        )
    }

    /// SPEED-ROC: WMMA fused-dequant Q8_0 GEMM launcher (RDNA3/4).
    /// Computes C[M,N] = A[M,K] @ B^T where B is Q8_0 packed.
    /// Uses rocWMMA 16×16×16 tensor-core tiles with inline Q8_0 dequantization.
    pub(crate) fn launch_wmma_fused_dequant_q8_0(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_q80_gemm: a has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_q80_gemm: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_q80_gemm: out has no device ptr".into()))?;

        // 16×16 output tile per block, 1 wavefront (32 threads, wave32).
        let grid_x = n.div_ceil(64) as u32;
        let grid_y = m.div_ceil(16) as u32;
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(128, 1, 1);

        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;

        self.launch_compute_kernel(
            "grim_wmma_fused_dequant_q8_0",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// SPEED-ROC: FP16-input Q8_0 WMMA launcher — reads activations as
    /// `_Float16` directly (no per-element cast), halving A-read bandwidth.
    /// Kernel: `grim_wmma_fused_dequant_q8_0_fp16`.
    pub(crate) fn launch_wmma_fused_dequant_q8_0_fp16(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_q80_gemm_fp16: a has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_q80_gemm_fp16: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_q80_gemm_fp16: out has no device ptr".into()))?;
        let grid_x = n.div_ceil(64) as u32;
        let grid_y = m.div_ceil(16) as u32;
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_wmma_fused_dequant_q8_0_fp16",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// SPEED-ROC: WMMA fused-dequant Q4_K GEMM launcher (RDNA3/4).
    pub(crate) fn launch_wmma_fused_dequant_q4k(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_q4k_gemm: a has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_q4k_gemm: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_q4k_gemm: out has no device ptr".into()))?;

        let grid_x = n.div_ceil(64) as u32;
        let grid_y = m.div_ceil(16) as u32;
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(128, 1, 1);

        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;

        self.launch_compute_kernel(
            "grim_wmma_fused_dequant_q4k",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Returns `true` when `GRIM_WMMA_W4A8=1` is set (default OFF).
    pub fn wmma_w4a8_iu8_enabled() -> bool {
        crate::device::util::knobs::GRIM_WMMA_W4A8.get().ok() == Some("1")
    }

    /// Launch RDNA4 `iu8` WMMA 16x16x16 (`grim_wmma_w4a8_iu8_gfx12`) for `M >= 16`.
    pub fn launch_wmma_w4a8_iu8_gfx12(
        &self,
        a_frag: &RocmStorage,
        b_u4: &RocmStorage,
        out_i32: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let a_ptr = a_frag
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_w4a8: a_frag has no device ptr".into()))?;
        let b_ptr = b_u4
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_w4a8: b_u4 has no device ptr".into()))?;
        let out_ptr = out_i32
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_w4a8: out_i32 has no device ptr".into()))?;

        let grid_dim = HipDim3::new((n.div_ceil(16)) as u32, (m.div_ceil(16)) as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);

        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;

        self.launch_compute_kernel(
            "grim_wmma_w4a8_iu8_gfx12",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )?;
        Ok(())
    }

    /// Phase 1C: Launch RDNA4 INT8 WMMA Double-K (`MMA_K=32`) GEMM for `Q8_1`
    /// activations × `Q8_0` weights (`grim_wmma_i8_q80_q81_doublek_gfx12`).
    pub fn launch_wmma_i8_q80_q81_doublek_gfx12(
        &self,
        a_q81: &RocmStorage,
        b_q80: &RocmStorage,
        out_f32: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let grid_dim = HipDim3::new(n.div_ceil(64) as u32, m.div_ceil(64) as u32, 1);
        let block_dim = HipDim3::new(128, 1, 1);

        let mut aptr = crate::dev_ptr(a_q81)?;
        let mut bptr = crate::dev_ptr(b_q80)?;
        let mut optr = crate::dev_ptr(out_f32)?;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;

        self.launch_compute_kernel(
            "grim_wmma_i8_q80_q81_doublek_gfx12",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )?;
        Ok(())
    }

    /// res12 Step 2 + HipKittens 8-wave ping-pong: Exact W4A8 (`Q4_K` weights x `Q8_1` activations)
    /// via RDNA4 native `wmma_i32_16x16x16_iu8_w32_gfx12` (128x64 CTA, 8 waves, 15 KB double-buffered LDS).
    pub fn launch_wmma_w4a8_q4k_q81_pingpong_gfx12(
        &self,
        a_q81: &RocmStorage,
        b_q4k: &RocmStorage,
        out_f32: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let grid_dim = HipDim3::new(n.div_ceil(64) as u32, m.div_ceil(128) as u32, 1);
        let block_dim = HipDim3::new(256, 1, 1);

        let mut aptr = crate::dev_ptr(a_q81)?;
        let mut bptr = crate::dev_ptr(b_q4k)?;
        let mut optr = crate::dev_ptr(out_f32)?;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;

        self.launch_compute_kernel(
            "grim_wmma_w4a8_q4k_q81_pingpong_gfx12",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )?;
        Ok(())
    }

    /// Public A/B wrapper around [`Self::launch_wmma_fused_dequant_q4k`].
    ///
    /// The kernel is a 16-row x 64-column tile with 128 threads per block
    /// (`grid = (n/64, m/16)`, `block = 128`), and its cost does not match any
    /// bound that can be computed from the outside: at M=251 on the 9B it is 38x
    /// off its ALU bound, 369x off the DRAM floor, and ~20x off f16-WMMA peak,
    /// with healthy occupancy (vgpr=88, LDS=6656 B). `rocprofv3 --pmc` cannot
    /// localise it (counter replay + interdependent kernels = queue-sync
    /// timeout), so the stall has to be bracketed by timing the kernel at
    /// controlled shapes from a test.
    ///
    /// Thin on purpose, exactly like [`Self::launch_fused_dequant_gemm_q4k_for_ab`]:
    /// no behaviour of its own, so an A/B measurement cannot drift from the
    /// production dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_wmma_fused_dequant_q4k_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_fused_dequant_q4k(a_storage, b_storage, out_storage, m, n, k)
    }

    /// 64x64x32 fused-dequant WMMA GEMM for Q4_K — large-M prefill.
    /// Tile structure and measured rationale: see kernels/wmma_big_gemm.rs.
    pub(crate) fn launch_wmma_big_q4k(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_big_q4k: a has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_big_q4k: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_big_q4k: out has no device ptr".into()))?;
        let grid_x = n.div_ceil(64) as u32;
        let grid_y = m.div_ceil(64) as u32;
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(128, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_wmma_big_q4k",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Public A/B wrapper (bench + parity harness entry).
    pub fn launch_wmma_big_q4k_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_big_q4k(a_storage, b_storage, out_storage, m, n, k)
    }

    /// 128x64-tile twin of [`Self::launch_wmma_big_q4k`]: one weight pass per
    /// 128 rows. BN stays 64 to hold the C quadrant staging inside the
    /// 64 KB LDS/workgroup budget (see kernels/wmma_big_gemm.rs).
    pub(crate) fn launch_wmma_big128_q4k(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_big128_q4k: a has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_big128_q4k: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_big128_q4k: out has no device ptr".into()))?;
        let grid_x = n.div_ceil(64) as u32;
        let grid_y = m.div_ceil(128) as u32;
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(256, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        self.launch_compute_kernel(
            "grim_wmma_big128_q4k",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Format-generic body for the big-tile family. `bm` picks the tile
    /// geometry (64 -> grid/block 128 threads, 128 -> grid 256 threads).
    fn launch_wmma_big_fmt(
        &self,
        kernel: &str,
        bm: usize,
        bn: usize,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel}: a has no device ptr")))?;
        self.launch_wmma_big_fmt_a16(kernel, bm, bn, a_ptr, b_storage, out_storage, m, n, k, 0)
    }

    /// a_f16 = 0 -> A is f32 (converted in the fill, the historic behaviour);
    /// 1 -> A is already f16 halves (the pre-converted activation path). The
    /// arg list MUST always carry a_f16: every big-tile kernel takes it.
    fn launch_wmma_big_fmt_a16(
        &self,
        kernel: &str,
        bm: usize,
        bn: usize,
        mut a_ptr: u64,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        a_f16: i32,
    ) -> Result<*mut c_void> {
        let mut bptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel}: b has no device ptr")))?;
        let mut optr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{kernel}: out has no device ptr")))?;
        let grid_x = n.div_ceil(bn) as u32;
        let grid_y = m.div_ceil(bm) as u32;
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(if bm == 128 || bn == 128 { 256 } else { 128 }, 1, 1);
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        let mut af = a_f16;
        self.launch_compute_kernel(
            kernel,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut a_ptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
                arg(&mut af),
            ],
        )
    }

    /// PRODUCTION: 64x128 tile for Q4_K/Q5_K/Q6_K large-M prefill (m >= 64,
    /// n % 128 == 0). 8 waves, 2 blocks/CU.
    ///
    /// The A-side dominates the fill (f32 loads + converts, once per column
    /// block), so f32 activations are pre-converted to f16 ONCE per tensor
    /// (memoized on the device allocation) and the fill loads halves. The
    /// fill already rounded A to f16 in LDS, so the result is bit-identical.
    pub(crate) fn launch_wmma_big64x128_fmt(
        &self,
        kernel: &str,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a16_ptr = self.f32_activation_as_f16_ptr(a_storage, m * k)?;
        self.launch_wmma_big_fmt_a16(kernel, 64, 128, a16_ptr, b_storage, out_storage, m, n, k, 1)
    }

    /// Scratch f16 copy of a f32 A operand, for the 64x128 big tile's
    /// `a_f16 = 1` mode.
    ///
    /// The fill re-reads A once per column block, so handing it halves instead
    /// of floats halves that traffic; the copy is therefore redone on EVERY
    /// call and only the BUFFER is reused.
    ///
    /// It used to be memoized on `(device_ptr, bytes, elems, ordinal)` and skip
    /// the copy on a hit. That key names an allocation, not its contents, and
    /// the pooled allocator hands one address to one activation after another
    /// of the same shape — which is the normal case, since a layer's input
    /// activation is freed as the next layer's is allocated. So the second
    /// GEMM launch of a forward read the FIRST activation's halves. Measured
    /// by `tests/big64x128_activation_reuse.rs`: the second launch came back
    /// 3311.1 from the oracle for the rewritten A and 0.13 from the result for
    /// the old one. Every 9B prefill with m >= 64 was computed on stale
    /// activations, which is the whole of the "prefill collapse at 64 tokens".
    fn f32_activation_as_f16_ptr(&self, a: &RocmStorage, elems: usize) -> Result<u64> {
        static F16_A: OnceLock<
            std::sync::Mutex<std::collections::HashMap<usize, Arc<RocmStorage>>>,
        > = OnceLock::new();
        if a.dtype.arith != ArithType::F32 {
            return Err(Error::Backend("f32_activation_as_f16: A is not f32".into()));
        }
        let map = F16_A.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        // Grown, never reused for its contents: an activation can be longer
        // than the one that sized the buffer (the same device runs several
        // shapes), and the ordinal keys the scratch to the card that owns it.
        // One scratch per ordinal assumes one forward at a time per device,
        // which is how this backend is driven (a device owns one compute
        // stream); concurrent forward passes would need a scratch per stream.
        let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
        let need_alloc = match guard.get(&self.ordinal) {
            Some(s) => s.bytes < elems * 2,
            None => true,
        };
        if need_alloc {
            let shape = Shape::new(vec![elems]);
            guard.insert(
                self.ordinal,
                Arc::new(RocmStorage::alloc_gpu(
                    &shape,
                    DType {
                        arith: ArithType::F32,
                        storage: DTypeStorage::Native,
                    },
                    &self.allocator,
                    self.ordinal,
                )?),
            );
        }
        let dst = guard.get(&self.ordinal).ok_or_else(|| {
            Error::Backend(format!(
                "cvt buffer for ordinal {} missing immediately after insert",
                self.ordinal
            ))
        })?;
        let mut sptr = a
            .device_ptr
            .ok_or_else(|| Error::Backend("cvt: src ptr".into()))?;
        let mut dptr = dst
            .device_ptr
            .ok_or_else(|| Error::Backend("cvt: dst ptr".into()))?;
        let mut n_i = elems as i32;
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        self.launch_compute_kernel(
            "grim_cvt_f32_f16",
            HipDim3::new(1024, 1, 1),
            HipDim3::new(256, 1, 1),
            &mut [arg(&mut sptr), arg(&mut dptr), arg(&mut n_i)],
        )?;
        Ok(dst.device_ptr.unwrap_or(0))
    }

    pub(crate) fn launch_wmma_big64x128_q4k(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_big64x128_fmt("grim_wmma_big64x128_q4k", a, b, out, m, n, k)
    }
    pub(crate) fn launch_wmma_big64x128_q5k(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_big64x128_fmt("grim_wmma_big64x128_q5k", a, b, out, m, n, k)
    }
    pub(crate) fn launch_wmma_big64x128_q6k(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_big64x128_fmt("grim_wmma_big64x128_q6k", a, b, out, m, n, k)
    }

    /// TEST ENTRY: the PRODUCTION 64x128 path, `a_f16 = 1` — the memoized
    /// f32->f16 activation conversion. The `_for_ab` entry below passes six
    /// arguments to a seven-parameter kernel and leaves `a_f16` undefined, so
    /// it exercises the fill-converts-A path; a gate that has to see the memo
    /// must come through here. See `tests/big64x128_activation_reuse.rs`.
    pub fn launch_wmma_big64x128_q4k_a16_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_big64x128_fmt(
            "grim_wmma_big64x128_q4k",
            a_storage,
            b_storage,
            out_storage,
            m,
            n,
            k,
        )
    }

    /// A/B EXPERIMENT: 64x128 tile, 256 threads (8 waves: 2 row x 4 col quadrants).
    ///
    /// `a_f16 = 0`: the fill converts A from f32 itself. This entry used to
    /// pass SIX arguments to a seven-parameter kernel, leaving `a_f16`
    /// undefined — it happened to arrive as 0, so the tests built on it stayed
    /// green while exercising a call production never makes. The parameter is
    /// now passed explicitly; `..._q4k_a16_for_ab` is the production shape.
    pub fn launch_wmma_big64x128_q4k_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_big64x128_q4k: a has no device ptr".into()))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_big64x128_q4k: b has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_big64x128_q4k: out has no device ptr".into()))?;
        let grid_dim = HipDim3::new(n.div_ceil(128) as u32, m.div_ceil(64) as u32, 1);
        let block_dim = HipDim3::new(256, 1, 1);
        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        let mut af = 0i32;
        self.launch_compute_kernel(
            "grim_wmma_big64x128_q4k",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
                arg(&mut af),
            ],
        )
    }

    pub(crate) fn launch_wmma_big_q5k(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_big_fmt("grim_wmma_big_q5k", 64, 64, a, b, out, m, n, k)
    }
    pub(crate) fn launch_wmma_big_q6k(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_big_fmt("grim_wmma_big_q6k", 64, 64, a, b, out, m, n, k)
    }
    pub(crate) fn launch_wmma_big128_q5k(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_big_fmt("grim_wmma_big128_q5k", 128, 64, a, b, out, m, n, k)
    }
    pub(crate) fn launch_wmma_big128_q6k(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_big_fmt("grim_wmma_big128_q6k", 128, 64, a, b, out, m, n, k)
    }

    /// Public A/B wrapper (bench + parity harness entry).
    pub fn launch_wmma_big128_q4k_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_big128_q4k(a_storage, b_storage, out_storage, m, n, k)
    }

    pub fn launch_wmma_big_q5k_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_big_q5k(a_storage, b_storage, out_storage, m, n, k)
    }
    pub fn launch_wmma_big_q6k_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_big_q6k(a_storage, b_storage, out_storage, m, n, k)
    }
    pub fn launch_wmma_big128_q5k_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_big128_q5k(a_storage, b_storage, out_storage, m, n, k)
    }
    pub fn launch_wmma_big128_q6k_for_ab(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_big128_q6k(a_storage, b_storage, out_storage, m, n, k)
    }

    /// SPEED-ROC: WMMA fused-dequant Q5_K GEMM launcher (RDNA3/4).
    pub(crate) fn launch_wmma_fused_dequant_q5k(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_fused_dequant_quant("grim_wmma_fused_dequant_q5k", a, b, out, m, n, k, 64)
    }

    /// SPEED-ROC: WMMA fused-dequant Q2_K GEMM launcher (RDNA3/4).
    pub(crate) fn launch_wmma_fused_dequant_q2k(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_fused_dequant_quant("grim_wmma_fused_dequant_q2k", a, b, out, m, n, k, 64)
    }

    /// SPEED-ROC: WMMA fused-dequant Q3_K GEMM launcher (RDNA3/4).
    pub(crate) fn launch_wmma_fused_dequant_q3k(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_fused_dequant_quant("grim_wmma_fused_dequant_q3k", a, b, out, m, n, k, 64)
    }

    /// SPEED-ROC: WMMA fused-dequant Q6_K GEMM launcher (RDNA3/4).
    pub(crate) fn launch_wmma_fused_dequant_q6k(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_fused_dequant_quant("grim_wmma_fused_dequant_q6k", a, b, out, m, n, k, 64)
    }

    /// SPEED-ROC: WMMA fused-dequant IQ-family GEMM launchers (RDNA3/4).
    pub(crate) fn launch_wmma_fused_dequant_iq2xxs(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_fused_dequant_quant(
            "grim_wmma_fused_dequant_iq2xxs",
            a,
            b,
            out,
            m,
            n,
            k,
            16,
        )
    }

    pub(crate) fn launch_wmma_fused_dequant_iq2xs(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_fused_dequant_quant(
            "grim_wmma_fused_dequant_iq2xs",
            a,
            b,
            out,
            m,
            n,
            k,
            16,
        )
    }

    pub(crate) fn launch_wmma_fused_dequant_iq2s(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_fused_dequant_quant("grim_wmma_fused_dequant_iq2s", a, b, out, m, n, k, 16)
    }

    pub(crate) fn launch_wmma_fused_dequant_iq3xxs(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_fused_dequant_quant(
            "grim_wmma_fused_dequant_iq3xxs",
            a,
            b,
            out,
            m,
            n,
            k,
            16,
        )
    }

    pub(crate) fn launch_wmma_fused_dequant_iq3s(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_fused_dequant_quant("grim_wmma_fused_dequant_iq3s", a, b, out, m, n, k, 16)
    }

    pub(crate) fn launch_wmma_fused_dequant_iq4nl(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if crate::device::util::knobs::GRIM_WMMA_IQ_FAST.get().ok() == Some("1") {
            let mut aptr = a
                .device_ptr
                .ok_or_else(|| Error::Backend("iq4nl_fast: a has no device ptr".into()))?;
            let mut bptr = b
                .device_ptr
                .ok_or_else(|| Error::Backend("iq4nl_fast: b has no device ptr".into()))?;
            let mut cptr = out
                .device_ptr
                .ok_or_else(|| Error::Backend("iq4nl_fast: out has no device ptr".into()))?;
            let mut mm = m as i32;
            let mut nn = n as i32;
            let mut kk = k as i32;
            return self.launch_compute_kernel(
                "grim_wmma_iq4nl_fast",
                HipDim3::new(n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1),
                HipDim3::new(32, 1, 1),
                &mut [
                    arg(&mut aptr),
                    arg(&mut bptr),
                    arg(&mut cptr),
                    arg(&mut mm),
                    arg(&mut nn),
                    arg(&mut kk),
                ],
            );
        }
        self.launch_wmma_fused_dequant_quant(
            "grim_wmma_fused_dequant_iq4nl",
            a,
            b,
            out,
            m,
            n,
            k,
            16,
        )
    }

    pub(crate) fn launch_wmma_fused_dequant_iq4xs(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        if crate::device::util::knobs::GRIM_WMMA_IQ_FAST.get().ok() == Some("1") {
            let mut aptr = a
                .device_ptr
                .ok_or_else(|| Error::Backend("iq4xs_fast: a has no device ptr".into()))?;
            let mut bptr = b
                .device_ptr
                .ok_or_else(|| Error::Backend("iq4xs_fast: b has no device ptr".into()))?;
            let mut cptr = out
                .device_ptr
                .ok_or_else(|| Error::Backend("iq4xs_fast: out has no device ptr".into()))?;
            let mut mm = m as i32;
            let mut nn = n as i32;
            let mut kk = k as i32;
            return self.launch_compute_kernel(
                "grim_wmma_iq4xs_fast",
                HipDim3::new(n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1),
                HipDim3::new(32, 1, 1),
                &mut [
                    arg(&mut aptr),
                    arg(&mut bptr),
                    arg(&mut cptr),
                    arg(&mut mm),
                    arg(&mut nn),
                    arg(&mut kk),
                ],
            );
        }
        self.launch_wmma_fused_dequant_quant(
            "grim_wmma_fused_dequant_iq4xs",
            a,
            b,
            out,
            m,
            n,
            k,
            16,
        )
    }

    /// SPEED-ROC: FP8 E4M3 WMMA GEMM launcher (RDNA4 only, 383 TFLOPS).
    ///
    /// Deliberately NOT routed through `launch_wmma_fused_dequant_quant`. That
    /// shared body launches the fused-dequant kernels, which use a 64-wide N
    /// tile; `grim_wmma_gemm_fp8_e4m3` packs **two 16-wide** N tiles per block
    /// (`tile_col_base = blockIdx.x * 2`, `col_base = tile_col_base * 16`, i.e.
    /// `blockIdx.x * 32`). Launching it with `ceil(N/64)` covers only half the
    /// output columns and silently leaves the rest unwritten.
    ///
    /// Block is 32, not 128: `mma_sync` and `store_matrix_sync` are per-wave
    /// in rocwmma, so extra waves recompute the same tile and race on the same
    /// shared `c_out`. The `256` in the kernel's store loop is the size of the
    /// 16x16 output tile, not the block width.
    /// GreyRaven (WS-E E6) layout probe: one 16x16x32 sparse FP8 SWMMAC with
    /// every operand forwarded verbatim from device buffers.
    ///
    /// Deliberately does no fragment packing. The A/B lane-to-element mapping
    /// and the sparsity-index correspondence are exactly what E6 has to
    /// discover, so any layout helper applied here would encode a guess into the
    /// kernel -- and a wrong guess still returns finite, plausible numbers. With
    /// the packing left to the host, a wrong hypothesis is a test failure rather
    /// than a plausible-looking kernel.
    ///
    /// Compiles as a **standalone module** rather than through the aggregate
    /// JIT source. The probe shares no code with the rest of the tree, so
    /// making it depend on a ~30k-line aggregate means a compile error in any
    /// unrelated kernel blocks it -- which is exactly what happened while this
    /// was being written. A module holding only the probe is also easier to
    /// reason about when the result is surprising: nothing else is in the binary
    /// that could be responsible.
    pub fn launch_grey_raven_probe(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        sidx: u32,
        c_out: &RocmStorage,
    ) -> Result<*mut c_void> {
        let ap = a
            .device_ptr
            .ok_or_else(|| Error::Backend("grey_raven_probe: a has no device ptr".into()))?;
        let bp = b
            .device_ptr
            .ok_or_else(|| Error::Backend("grey_raven_probe: b has no device ptr".into()))?;
        let cp = c_out
            .device_ptr
            .ok_or_else(|| Error::Backend("grey_raven_probe: c has no device ptr".into()))?;
        let mut aptr = ap;
        let mut bptr = bp;
        let mut cptr = cp;
        let mut s = sidx;
        self.launch_from_source(
            crate::kernels::grey_raven::PROBE_SOURCE,
            "grim_grey_raven_probe",
            HipDim3::new(1, 1, 1),
            HipDim3::new(32, 1, 1),
            &mut [arg(&mut aptr), arg(&mut bptr), arg(&mut s), arg(&mut cptr)],
        )
    }

    /// GreyRaven B-prologue: quantize X into fragment-ordered FP8 once per
    /// (M-tile, K-window), so the main kernel loads plain 16 B per lane with
    /// no gather, no encode, and no bounds checks in its hot loop.
    ///
    /// Without this, every N-tile re-gathers and re-encodes the same B
    /// window (256x redundant on square shapes) -- measured as the entire
    /// performance gap to dense. With it, the prologue runs once per
    /// (M-tile, window) into cached scratch, stream-ordered before the GEMM
    /// on the same stream (the WhiteRaven act-prologue discipline).
    pub fn launch_grey_raven_b_prologue(
        &self,
        x: &RocmStorage,
        b_frag: &RocmStorage,
        m: usize,
        k: usize,
        m_tiles: usize,
        n_windows: usize,
    ) -> Result<*mut c_void> {
        static V2_PROLOGUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v2 = *V2_PROLOGUE.get_or_init(|| {
            !matches!(
                crate::device::util::knobs::GRIM_GREY_RAVEN_PROLOGUE_V2.get(),
                Ok("0" | "false" | "off")
            )
        });
        if v2 {
            return self.launch_grey_raven_b_prologue_v2(x, b_frag, m, k, m_tiles, n_windows);
        }
        let want_bytes = m_tiles
            .checked_mul(n_windows)
            .and_then(|t| t.checked_mul(512))
            .ok_or_else(|| Error::Backend("grey_b_prologue: frag geometry overflows".into()))?;
        // Scratch comes from a grow-only cache: it may be LARGER than asked
        // (reuse), never smaller. Validate the floor; the kernel addresses
        // the first want_bytes and ignores the rest.
        if b_frag.bytes < want_bytes {
            return Err(Error::Backend(format!(
                "grey_b_prologue: scratch is {} bytes, need at least {} ({} M-tiles x {} windows x 512)",
                b_frag.bytes, want_bytes, m_tiles, n_windows
            )));
        }
        let xptr = x
            .device_ptr
            .ok_or_else(|| Error::Backend("grey_b_prologue: x has no device ptr".into()))?;
        let bptr = b_frag
            .device_ptr
            .ok_or_else(|| Error::Backend("grey_b_prologue: out has no device ptr".into()))?;
        let total = want_bytes as u64;
        let grid_dim = HipDim3::new(total.div_ceil(256) as u32, 1, 1);
        let block_dim = HipDim3::new(256, 1, 1);
        let mut xx = xptr;
        let mut bb = bptr;
        let mut mm = m as i32;
        let mut kk = k as i32;
        let mut mt = m_tiles as i32;
        let mut nw = n_windows as i32;
        self.launch_compute_kernel(
            "grim_grey_raven_b_prologue",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut xx),
                arg(&mut bb),
                arg(&mut mm),
                arg(&mut kk),
                arg(&mut mt),
                arg(&mut nw),
            ],
        )
    }

    /// GreyRaven production GEMM over HW-order tiled weights.
    ///
    /// Unlike the probe above this runs from the JIT aggregate (it needs
    /// `float_to_fp8_e4m3_hip` from quant_standalone for the in-register B
    /// gather), so the entry is `grim_grey_raven_gemm` via
    /// `launch_compute_kernel`, which also records the route counter the
    /// journey tests assert on.
    ///
    /// Contract (refused, not clamped): `blob.bytes == n_tiles*n_windows*260`
    /// with `n_tiles = ceil(n/16)`, `n_windows = ceil(k/32)`. A short blob
    /// would fault the frag loads; an over-long one means the caller paired
    /// the wrong geometry with the payload. Both name exact sizes.
    pub fn launch_grey_raven_gemm(
        &self,
        w_blob: &RocmStorage,
        b_frag: &RocmStorage,
        y_out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        n_tiles: usize,
        n_windows: usize,
    ) -> Result<*mut c_void> {
        static V3_PREFETCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v3 = *V3_PREFETCH.get_or_init(|| {
            !matches!(
                crate::device::util::knobs::GRIM_GREY_RAVEN_V3.get(),
                Ok("0" | "false" | "off")
            )
        });
        if v3 {
            return self.launch_grey_raven_gemm_v3_prefetch_for_ab(
                w_blob, b_frag, y_out, m, n, k, n_tiles, n_windows,
            );
        }
        static V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v2 = *V2.get_or_init(|| {
            !matches!(
                crate::device::util::knobs::GRIM_GREY_RAVEN_V2.get(),
                Ok("0" | "false" | "off")
            )
        });
        if v2 {
            self.launch_grey_raven_gemm_v2_for_ab(
                w_blob, b_frag, y_out, m, n, k, n_tiles, n_windows,
            )
        } else {
            self.launch_grey_raven_gemm_v1_for_ab(
                w_blob, b_frag, y_out, m, n, k, n_tiles, n_windows,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_grey_raven_gemm_v1_for_ab(
        &self,
        w_blob: &RocmStorage,
        b_frag: &RocmStorage,
        y_out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        n_tiles: usize,
        n_windows: usize,
    ) -> Result<*mut c_void> {
        let want_bytes = n_tiles
            .checked_mul(n_windows)
            .and_then(|t| t.checked_mul(260))
            .ok_or_else(|| Error::Backend("grey_raven_gemm: tile geometry overflows".into()))?;
        if w_blob.bytes != want_bytes {
            return Err(Error::Backend(format!(
                "grey_raven_gemm: HW blob is {} bytes, need {} ({} N-tiles x {} K-windows x 260) -- truncated upload or wrong tensor",
                w_blob.bytes, want_bytes, n_tiles, n_windows
            )));
        }
        let wptr = w_blob
            .device_ptr
            .ok_or_else(|| Error::Backend("grey_raven_gemm: w has no device ptr".into()))?;
        let bptr = b_frag.device_ptr.ok_or_else(|| {
            Error::Backend(
                "grey_raven_gemm: b_frag has no device ptr (run the prologue first)".into(),
            )
        })?;
        let yptr = y_out
            .device_ptr
            .ok_or_else(|| Error::Backend("grey_raven_gemm: y has no device ptr".into()))?;
        let grid_dim = HipDim3::new(n_tiles as u32, m.div_ceil(16) as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let m_tiles = m.div_ceil(16);
        let mut w = wptr;
        let mut bb = bptr;
        let mut yy = yptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        let mut nt = n_tiles as i32;
        let mut nw = n_windows as i32;
        let mut mt = m_tiles as i32;
        self.launch_compute_kernel(
            "grim_grey_raven_gemm",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut w),
                arg(&mut bb),
                arg(&mut yy),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
                arg(&mut nt),
                arg(&mut nw),
                arg(&mut mt),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_grey_raven_gemm_v2_for_ab(
        &self,
        w_blob: &RocmStorage,
        b_frag: &RocmStorage,
        y_out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        n_tiles: usize,
        n_windows: usize,
    ) -> Result<*mut c_void> {
        let want_bytes = n_tiles
            .checked_mul(n_windows)
            .and_then(|t| t.checked_mul(260))
            .ok_or_else(|| Error::Backend("grey_raven_gemm: tile geometry overflows".into()))?;
        if w_blob.bytes != want_bytes {
            return Err(Error::Backend(format!(
                "grey_raven_gemm: HW blob is {} bytes, need {} ({} N-tiles x {} K-windows x 260) -- truncated upload or wrong tensor",
                w_blob.bytes, want_bytes, n_tiles, n_windows
            )));
        }
        let wptr = w_blob
            .device_ptr
            .ok_or_else(|| Error::Backend("grey_raven_gemm: w has no device ptr".into()))?;
        let bptr = b_frag.device_ptr.ok_or_else(|| {
            Error::Backend(
                "grey_raven_gemm: b_frag has no device ptr (run the prologue first)".into(),
            )
        })?;
        let yptr = y_out
            .device_ptr
            .ok_or_else(|| Error::Backend("grey_raven_gemm: y has no device ptr".into()))?;
        let grid_dim = HipDim3::new(n_tiles.div_ceil(2) as u32, m.div_ceil(16) as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let m_tiles = m.div_ceil(16);
        let mut w = wptr;
        let mut bb = bptr;
        let mut yy = yptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        let mut nt = n_tiles as i32;
        let mut nw = n_windows as i32;
        let mut mt = m_tiles as i32;
        crate::device::compute::kernel_infra::record_kernel_route("grim_grey_raven_gemm");
        self.launch_compute_kernel(
            "grim_grey_raven_gemm_v2",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut w),
                arg(&mut bb),
                arg(&mut yy),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
                arg(&mut nt),
                arg(&mut nw),
                arg(&mut mt),
            ],
        )
    }

    /// Launch B-prologue v2 (Hardware accelerated vector E4M3 quantization).
    pub fn launch_grey_raven_b_prologue_v2(
        &self,
        x: &RocmStorage,
        b_frag: &RocmStorage,
        m: usize,
        k: usize,
        m_tiles: usize,
        n_windows: usize,
    ) -> Result<*mut c_void> {
        let want_bytes = m_tiles
            .checked_mul(n_windows)
            .and_then(|t| t.checked_mul(512))
            .ok_or_else(|| Error::Backend("grey_b_prologue: frag geometry overflows".into()))?;
        if b_frag.bytes < want_bytes {
            return Err(Error::Backend(format!(
                "grey_b_prologue_v2: scratch is {} bytes, need at least {} ({} M-tiles x {} windows x 512)",
                b_frag.bytes, want_bytes, m_tiles, n_windows
            )));
        }
        let xptr = x
            .device_ptr
            .ok_or_else(|| Error::Backend("grey_b_prologue_v2: x has no device ptr".into()))?;
        let bptr = b_frag
            .device_ptr
            .ok_or_else(|| Error::Backend("grey_b_prologue_v2: out has no device ptr".into()))?;
        let total_quads = (m_tiles * n_windows * 128) as u64;
        let grid_dim = HipDim3::new(total_quads.div_ceil(256) as u32, 1, 1);
        let block_dim = HipDim3::new(256, 1, 1);
        let mut xx = xptr;
        let mut bb = bptr;
        let mut mm = m as i32;
        let mut kk = k as i32;
        let mut mt = m_tiles as i32;
        let mut nw = n_windows as i32;
        self.launch_compute_kernel(
            "grim_grey_raven_b_prologue_v2",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut xx),
                arg(&mut bb),
                arg(&mut mm),
                arg(&mut kk),
                arg(&mut mt),
                arg(&mut nw),
            ],
        )
    }

    /// GreyRaven v3 GEMM with double-buffered software pipelining (prefetch).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_grey_raven_gemm_v3_prefetch_for_ab(
        &self,
        w_blob: &RocmStorage,
        b_frag: &RocmStorage,
        y_out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        n_tiles: usize,
        n_windows: usize,
    ) -> Result<*mut c_void> {
        let want_bytes = n_tiles
            .checked_mul(n_windows)
            .and_then(|t| t.checked_mul(260))
            .ok_or_else(|| Error::Backend("grey_raven_gemm: tile geometry overflows".into()))?;
        if w_blob.bytes != want_bytes {
            return Err(Error::Backend(format!(
                "grey_raven_gemm: HW blob is {} bytes, need {} ({} N-tiles x {} K-windows x 260) -- truncated upload or wrong tensor",
                w_blob.bytes, want_bytes, n_tiles, n_windows
            )));
        }
        let wptr = w_blob
            .device_ptr
            .ok_or_else(|| Error::Backend("grey_raven_gemm: w has no device ptr".into()))?;
        let bptr = b_frag.device_ptr.ok_or_else(|| {
            Error::Backend(
                "grey_raven_gemm: b_frag has no device ptr (run the prologue first)".into(),
            )
        })?;
        let yptr = y_out
            .device_ptr
            .ok_or_else(|| Error::Backend("grey_raven_gemm: y has no device ptr".into()))?;
        let grid_dim = HipDim3::new(n_tiles.div_ceil(2) as u32, m.div_ceil(16) as u32, 1);
        let block_dim = HipDim3::new(32, 1, 1);
        let m_tiles = m.div_ceil(16);
        let mut w = wptr;
        let mut bb = bptr;
        let mut yy = yptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;
        let mut nt = n_tiles as i32;
        let mut nw = n_windows as i32;
        let mut mt = m_tiles as i32;
        crate::device::compute::kernel_infra::record_kernel_route("grim_grey_raven_gemm");
        self.launch_compute_kernel(
            "grim_grey_raven_gemm_v3_prefetch",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut w),
                arg(&mut bb),
                arg(&mut yy),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
                arg(&mut nt),
                arg(&mut nw),
                arg(&mut mt),
            ],
        )
    }

    /// res0-T1-3 probe launcher: INT8 x UINT8 -> INT32 WMMA (RDNA4).
    /// A [M,K] int8 row-major, B [N,K] uint8 row-major, D [M,N] int32.
    /// Both A and B padded to whole 16-row tiles (same OOB contract as the
    /// fp8 kernel: load_matrix_sync is unmasked, only the store is).
    pub fn launch_wmma_gemm_iu8_for_ab(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        const TILE_M: usize = 16;
        const TILE_N: usize = 16;
        const N_TILES_PER_BLOCK: usize = 2;
        let n_per_block = TILE_N * N_TILES_PER_BLOCK;

        let a_ptr = a
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_iu8: a has no device ptr".into()))?;
        let b_ptr = b
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_iu8: b has no device ptr".into()))?;
        let out_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_iu8: out has no device ptr".into()))?;

        if k % 16 != 0 {
            return Err(Error::Backend(format!(
                "wmma_iu8: K={k} must be divisible by 16"
            )));
        }
        let tile = 16usize;
        if a.bytes() % (tile * k) != 0 || a.bytes() == 0 {
            return Err(Error::Backend(format!(
                "wmma_iu8: A must be padded to whole {tile}-row tiles (got {} bytes, k={k})",
                a.bytes()
            )));
        }
        if b.bytes() % (tile * k) != 0 || b.bytes() == 0 {
            return Err(Error::Backend(format!(
                "wmma_iu8: B must be padded to whole {tile}-row tiles (got {} bytes, k={k})",
                b.bytes()
            )));
        }

        let grid_dim = HipDim3::new(
            (n as u32).div_ceil(n_per_block as u32),
            (m as u32).div_ceil(TILE_M as u32),
            1,
        );
        let block_dim = HipDim3::new(32, 1, 1);

        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;

        self.launch_compute_kernel(
            "grim_wmma_gemm_iu8",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// res0-T1-3 probe launcher: the 4-M-tile variant (B reused across 4
    /// row tiles per block). Same OOB contract as launch_wmma_gemm_iu8_for_ab.
    pub fn launch_wmma_gemm_iu8_mtile_for_ab(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        const TILE_M: usize = 64; // 4 x 16
        const TILE_N: usize = 16;
        const N_TILES_PER_BLOCK: usize = 2;
        let n_per_block = TILE_N * N_TILES_PER_BLOCK;

        let a_ptr = a
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_iu8_mtile: a has no device ptr".into()))?;
        let b_ptr = b
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_iu8_mtile: b has no device ptr".into()))?;
        let out_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_iu8_mtile: out has no device ptr".into()))?;

        if k % 16 != 0 {
            return Err(Error::Backend(format!(
                "wmma_iu8_mtile: K={k} must be divisible by 16"
            )));
        }
        let tile = 16usize;
        if a.bytes() % (tile * k) != 0 || a.bytes() == 0 {
            return Err(Error::Backend(format!(
                "wmma_iu8_mtile: A must be padded to whole {tile}-row tiles (got {} bytes, k={k})",
                a.bytes()
            )));
        }
        if b.bytes() % (tile * k) != 0 || b.bytes() == 0 {
            return Err(Error::Backend(format!(
                "wmma_iu8_mtile: B must be padded to whole {tile}-row tiles (got {} bytes, k={k})",
                b.bytes()
            )));
        }

        let grid_dim = HipDim3::new(
            (n as u32).div_ceil(n_per_block as u32),
            (m as u32).div_ceil(TILE_M as u32),
            1,
        );
        let block_dim = HipDim3::new(32, 1, 1);

        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;

        self.launch_compute_kernel(
            "grim_wmma_gemm_iu8_mtile",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    pub fn launch_wmma_gemm_fp8_e4m3_for_ab(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        const TILE_M: usize = 16;
        const TILE_N: usize = 16;
        /// N tiles handled per block; must match `blockIdx.x * 2` in the kernel.
        const N_TILES_PER_BLOCK: usize = 2;
        let n_per_block = TILE_N * N_TILES_PER_BLOCK;

        let a_ptr = a
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_fp8_e4m3: a has no device ptr".into()))?;
        let b_ptr = b
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_fp8_e4m3: b has no device ptr".into()))?;
        let out_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_fp8_e4m3: out has no device ptr".into()))?;

        // rocwmma walks K in 16-element steps with no tail handling.
        if k % 16 != 0 {
            return Err(Error::Backend(format!(
                "wmma_fp8_e4m3: K={k} must be divisible by 16"
            )));
        }

        // A and B must be padded up to whole 16-row tiles. The kernel's
        // `load_matrix_sync` calls fetch a full 16x16 fragment and are not masked
        // against M/N -- only the epilogue store is. So an operand with
        // m % 16 != 0 (or n % 16 != 0) makes the kernel read up to 15*k bytes
        // past the end of the allocation. Those bytes are discarded by the
        // masked store, so the result is still correct, but the read itself is
        // out of bounds: it silently returns neighbouring memory when the
        // allocation abuts other live buffers, and faults with "Page not
        // present" when it abuts an unmapped page. Reject the unpadded case here
        // rather than leaving a landmine that depends on heap layout.
        let tile = 16usize;
        if a.bytes() % (tile * k) != 0 || a.bytes() == 0 {
            return Err(Error::Backend(format!(
                "wmma_fp8_e4m3: A must be padded to whole {tile}-row tiles (got {} bytes, k={k})",
                a.bytes()
            )));
        }
        if b.bytes() % (tile * k) != 0 || b.bytes() == 0 {
            return Err(Error::Backend(format!(
                "wmma_fp8_e4m3: B must be padded to whole {tile}-row tiles (got {} bytes, k={k})",
                b.bytes()
            )));
        }

        let grid_dim = HipDim3::new(
            (n as u32).div_ceil(n_per_block as u32),
            (m as u32).div_ceil(TILE_M as u32),
            1,
        );
        let block_dim = HipDim3::new(32, 1, 1);

        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;

        self.launch_compute_kernel(
            "grim_wmma_gemm_fp8_e4m3",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Cached per-device activation scratch for the WhiteRaven blocked leg.
    ///
    /// Sized on first use and reused thereafter, so the eager dispatch pays no
    /// allocation per call -- measured at ~200us/call when it allocated a fresh
    /// buffer and did a D2H readback, which was more than the kernel saved.
    /// Keyed by byte size and grown (never shrunk) when a wider activation
    /// shows up, so a decode-then-prefill sequence settles to one allocation.
    ///
    /// Reuse is stream-ordered: the prologue and the GEMM that reads the result
    /// are enqueued back to back on this device's stream, so no second kernel
    /// can observe a half-written scratch.
    pub fn white_raven_act_scratch(&self, bytes: usize) -> Result<Arc<RocmStorage>> {
        static SCRATCH: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashMap<usize, Arc<RocmStorage>>>,
        > = std::sync::OnceLock::new();
        let cache = SCRATCH.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = guard.get(&bytes) {
            return Ok(s.clone());
        }
        // Grow-only: reuse the largest entry that already fits rather than
        // allocating a second buffer for a smaller shape.
        if let Some((&sz, s)) = guard
            .iter()
            .filter(|(_, s)| s.bytes() >= bytes)
            .max_by_key(|(_, s)| s.bytes())
        {
            let _ = sz;
            return Ok(s.clone());
        }
        let st = RocmStorage::alloc_gpu_with_bytes(
            &Shape::new(vec![bytes]),
            DType {
                arith: ArithType::U8,
                storage: DTypeStorage::Native,
            },
            bytes,
            &self.allocator,
            self.ordinal,
        )?;
        let st = Arc::new(st);
        guard.insert(bytes, st.clone());
        Ok(st)
    }

    /// Stage already-fp8 activation codes into the padded scratch: copy the
    /// `m` real rows and zero the tail rows the fragment load will still read.
    /// Stage already-fp8 activation codes into the padded scratch.
    ///
    /// A thin alias for [`Self::launch_quant_fp8_pad16`] with the dtype decided
    /// by the caller: the kernel zeroes the pad rows in the same launch, which
    /// is not optional -- a stale tail row is accumulated into the output as a
    /// phantom activation, and at decode (m=1) that is 15 rows of whatever the
    /// previous call left behind.
    pub fn launch_fp8_pad_rows_into(
        &self,
        act_u8: &RocmStorage,
        scratch: &RocmStorage,
        m: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_quant_fp8_pad16(act_u8, scratch, m, k)
    }

    /// Act prologue for [`Self::launch_wmma_gemm_fp8_e4m3_blocked`]: quantize an
    /// F32 activation `[m, k]` to FP8 E4M3 codes into `act_fp8_pad`
    /// (`16*ceil(m/16) * k` bytes, pad rows +0.0).
    ///
    /// Exists so graph capture has a capture-safe path: the eager dispatch's
    /// host conversion does a D2H readback (sync) and an allocation, both of
    /// which poison or stall a captured graph. This writes into caller-owned
    /// scratch, so replay re-quantizes fresh activations on device.
    pub fn launch_quant_fp8_pad16(
        &self,
        act: &RocmStorage,
        act_fp8_pad: &RocmStorage,
        m: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        let x_ptr = act
            .device_ptr
            .ok_or_else(|| Error::Backend("quant_fp8_pad16: act has no device ptr".into()))?;
        let o_ptr = act_fp8_pad
            .device_ptr
            .ok_or_else(|| Error::Backend("quant_fp8_pad16: out has no device ptr".into()))?;

        // An already-fp8 act skips the conversion but still needs its pad rows,
        // which is why this is a flag on one entry point rather than two
        // kernels: the pad rows are zeroed by the same launch either way.
        let src_is_fp8 = match act.dtype().arith {
            ArithType::F32 => 0,
            ArithType::U8 => 1,
            other => {
                return Err(Error::Backend(format!(
                    "quant_fp8_pad16: act must be f32 or u8 codes, got {other:?}"
                )));
            }
        };
        if src_is_fp8 == 1 && act.bytes() < m * k {
            return Err(Error::Backend(format!(
                "quant_fp8_pad16: u8 act has {} bytes, need {m}*{k}",
                act.bytes()
            )));
        }

        let a_rows = m.div_ceil(16) * 16;
        if act_fp8_pad.bytes < a_rows * k {
            return Err(Error::Backend(format!(
                "quant_fp8_pad16: scratch {}B < {needed}B (16*ceil({m}/16)*{k})",
                act_fp8_pad.bytes,
                needed = a_rows * k
            )));
        }

        // Grid covers the PADDED element count, not m*k. The kernel zeroes the
        // tail rows itself; sizing the grid to m*k would leave 15 of 16 rows
        // holding whatever the previous call wrote.
        let (grid, block) = crate::device::util::linear_launch(a_rows * k);
        let mut x_ptr = x_ptr;
        let mut o_ptr = o_ptr;
        let mut mm = m as i32;
        let mut kk = k as i32;
        let mut is_fp8 = src_is_fp8;
        self.launch_compute_kernel(
            "grim_quant_fp8_pad16",
            grid,
            block,
            &mut [
                arg(&mut x_ptr),
                arg(&mut o_ptr),
                arg(&mut mm),
                arg(&mut kk),
                arg(&mut is_fp8),
            ],
        )
    }

    /// Capture-safe WhiteRaven blocked decode leg: `launch_quant_fp8_pad16`
    /// into caller-owned scratch, then the blocked WMMA GEMM. Both launches
    /// read pre-allocated pointers, so this is safe inside `hipStreamBeginCapture`.
    pub fn linear_decode_blocked_into(
        &self,
        a: &RocmStorage,
        w: &RocmStorage,
        out: &RocmStorage,
        act_fp8_pad: &RocmStorage,
    ) -> Result<*mut c_void> {
        let k = a.shape().dims().last().copied().unwrap_or(0);
        let m = a.shape().elem_count().checked_div(k.max(1)).unwrap_or(0);
        if m == 0 || k == 0 {
            return Err(Error::Unimplemented(
                "linear_decode_blocked_into: empty activation".into(),
            ));
        }
        let n = if m == 1 {
            out.shape().elem_count()
        } else {
            out.shape().elem_count() / m
        };
        if w.shape().elem_count() % k.max(1) != 0 || w.shape().elem_count() / k.max(1) != n {
            return Err(Error::ShapeMismatch {
                expected: vec![1, n],
                got: w.shape().dims().to_vec(),
            });
        }
        if k % 16 != 0 || n % 16 != 0 {
            return Err(Error::Backend(format!(
                "WhiteRaven blocked requires k % 16 == 0 and n % 16 == 0; got k={k} n={n}"
            )));
        }
        if a.dtype().arith != ArithType::F32 {
            return Err(Error::DTypeMismatch(format!(
                "linear_decode_blocked_into: act must be F32 (the prologue quantizes it); got {:?}",
                a.dtype().arith
            )));
        }
        self.launch_quant_fp8_pad16(a, act_fp8_pad, m, k)?;
        self.launch_wmma_gemm_fp8_e4m3_blocked(act_fp8_pad, w, out, m, n, k)
    }

    /// Blocked-B twin of [`Self::launch_wmma_gemm_fp8_e4m3_for_ab`]: B arrives
    /// in 16x16-blocked order (`grim_quant::block_fp8_16x16`,
    /// [`grim_quant::FP8_BLOCK16_ENCODER_VERSION`]) so the kernel's B fragment
    /// loads are contiguous 256B tiles instead of K-strided gathers. Same grid,
    /// same A contract (padded to whole 16-row tiles), same masked epilogue.
    /// `b` must hold exactly `n * k` blocked bytes with `n % 16 == 0`.
    pub fn launch_wmma_gemm_fp8_e4m3_blocked(
        &self,
        a: &RocmStorage,
        b_blocked: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_gemm_fp8_e4m3_blocked_v2_for_ab(a, b_blocked, out, m, n, k)
    }

    pub fn launch_wmma_gemm_fp8_e4m3_blocked_v2_for_ab(
        &self,
        a: &RocmStorage,
        b_blocked: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        self.launch_wmma_gemm_fp8_e4m3_blocked_named(
            "grim_wmma_gemm_fp8_e4m3_blocked_v2",
            a,
            b_blocked,
            out,
            m,
            n,
            k,
        )
    }

    /// WhiteRaven blocked v3 (quad-tile output: 4 fragments / 64 cols per block).
    pub fn launch_wmma_gemm_fp8_e4m3_blocked_v3_quad_for_ab(
        &self,
        a: &RocmStorage,
        b_blocked: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        const TILE_M: usize = 16;
        const N_TILES_PER_BLOCK: usize = 4;
        let n_per_block = TILE_M * N_TILES_PER_BLOCK;

        let a_ptr = a.device_ptr.ok_or_else(|| {
            Error::Backend("wmma_fp8_e4m3_blocked_v3: a has no device ptr".into())
        })?;
        let b_ptr = b_blocked.device_ptr.ok_or_else(|| {
            Error::Backend("wmma_fp8_e4m3_blocked_v3: b has no device ptr".into())
        })?;
        let out_ptr = out.device_ptr.ok_or_else(|| {
            Error::Backend("wmma_fp8_e4m3_blocked_v3: out has no device ptr".into())
        })?;

        let grid_dim = HipDim3::new(
            (n as u32).div_ceil(n_per_block as u32),
            (m as u32).div_ceil(TILE_M as u32),
            1,
        );
        let block_dim = HipDim3::new(32, 1, 1);

        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;

        self.launch_compute_kernel(
            "grim_wmma_gemm_fp8_e4m3_blocked_v3_quad",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// WhiteRaven grouped MoE dispatch (`grim_moe_fused_dispatch_whiteraven`):
    /// one block per (token, expert) pair over expert-strided blocked-FP8
    /// expert banks, `nwaves` waves per block. Writes UNWEIGHTED per-pair rows
    /// into `pair_out` (`[num_pairs, hidden]`); the caller applies the routing
    /// weight in its fixed-order reduce, exactly like the grouped dot4 path.
    ///
    /// Requires the gfx12 FP8 WMMA instruction (the kernel is compiled only
    /// for gfx1200/gfx1201) and `hidden % 16 == 0`, `inter % 16 == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_fused_dispatch_whiteraven_into(
        &self,
        activations: &RocmStorage,
        gate_blob: &RocmStorage,
        up_blob: &RocmStorage,
        down_blob: &RocmStorage,
        routing_tokens: &RocmStorage,
        routing_experts: &RocmStorage,
        routing_weights: &RocmStorage,
        num_pairs: usize,
        pair_out: &RocmStorage,
        hidden: usize,
        inter: usize,
        gate_stride: u64,
        down_stride: u64,
    ) -> Result<*mut c_void> {
        use crate::quantization::{GcnArch, gcn_arch};
        if !matches!(gcn_arch(self.gcn_arch()), GcnArch::RDNA4) {
            return Err(Error::Backend(format!(
                "whiteraven moe: FP8 WMMA needs gfx1200/gfx1201, got {}",
                self.gcn_arch()
            )));
        }
        if hidden % 16 != 0 || inter % 16 != 0 {
            return Err(Error::Backend(format!(
                "whiteraven moe: hidden={hidden} inter={inter} must be multiples of 16"
            )));
        }
        if num_pairs == 0 {
            return Ok(self.active_stream());
        }
        const NWAVES: usize = 4;
        let smem = NWAVES * 256          // per-wave A tiles (16x16 fp8)
            + NWAVES * 256 * 4          // per-wave C tiles (16x16 f32)
            + hidden                    // x codes
            + inter * 4                 // act f32
            + inter; // act fp8
        let mut a = activations.device_ptr_checked()? as *mut c_void;
        let mut gw = gate_blob.device_ptr_checked()? as *mut c_void;
        let mut uw = up_blob.device_ptr_checked()? as *mut c_void;
        let mut dw = down_blob.device_ptr_checked()? as *mut c_void;
        let mut tok_ptr = routing_tokens.device_ptr_checked()? as *mut c_void;
        let mut exp_ptr = routing_experts.device_ptr_checked()? as *mut c_void;
        let mut w_ptr = routing_weights.device_ptr_checked()? as *mut c_void;
        let mut optr = pair_out.device_ptr_checked()? as *mut c_void;
        let mut hidden_i = hidden as i32;
        let mut inter_i = inter as i32;
        let mut num_pairs_i = num_pairs as i32;
        let mut gs = gate_stride;
        let mut ds = down_stride;
        self.launch_compute_kernel_with_solution(
            "grim_moe_fused_dispatch_whiteraven",
            HipDim3::new(num_pairs as u32, 1, 1),
            HipDim3::new((NWAVES * 32) as u32, 1, 1),
            &mut [
                arg(&mut a),
                arg(&mut gw),
                arg(&mut uw),
                arg(&mut dw),
                arg(&mut tok_ptr),
                arg(&mut exp_ptr),
                arg(&mut w_ptr),
                arg(&mut optr),
                arg(&mut hidden_i),
                arg(&mut inter_i),
                arg(&mut num_pairs_i),
                arg(&mut gs),
                arg(&mut ds),
            ],
            None,
            smem,
        )
    }

    fn launch_wmma_gemm_fp8_e4m3_blocked_named(
        &self,
        kernel: &str,
        a: &RocmStorage,
        b_blocked: &RocmStorage,
        out: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<*mut c_void> {
        const TILE_M: usize = 16;
        const N_TILES_PER_BLOCK: usize = 2;
        let n_per_block = TILE_M * N_TILES_PER_BLOCK;

        let a_ptr = a
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_fp8_e4m3_blocked: a has no device ptr".into()))?;
        let b_ptr = b_blocked
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_fp8_e4m3_blocked: b has no device ptr".into()))?;
        let out_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("wmma_fp8_e4m3_blocked: out has no device ptr".into()))?;

        if k % 16 != 0 {
            return Err(Error::Backend(format!(
                "wmma_fp8_e4m3_blocked: K={k} must be divisible by 16"
            )));
        }
        if n % 16 != 0 {
            return Err(Error::Backend(format!(
                "wmma_fp8_e4m3_blocked: N={n} must be divisible by 16 for 16x16 blocks"
            )));
        }
        // Same A-pad contract as the row-major entry: unmasked fragment loads
        // read whole 16-row tiles.
        let tile = 16usize;
        if a.bytes() % (tile * k) != 0 || a.bytes() == 0 {
            return Err(Error::Backend(format!(
                "wmma_fp8_e4m3_blocked: A must be padded to whole {tile}-row tiles (got {} bytes, k={k})",
                a.bytes()
            )));
        }
        // Blocked B is a permutation, not a compression: exactly n*k bytes.
        if b_blocked.bytes() != n * k {
            return Err(Error::Backend(format!(
                "wmma_fp8_e4m3_blocked: blocked B must hold exactly n*k={} bytes, got {}",
                n * k,
                b_blocked.bytes()
            )));
        }

        let grid_dim = HipDim3::new(
            (n as u32).div_ceil(n_per_block as u32),
            (m as u32).div_ceil(TILE_M as u32),
            1,
        );
        let block_dim = HipDim3::new(32, 1, 1);

        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;

        if kernel == "grim_wmma_gemm_fp8_e4m3_blocked_v2" {
            crate::device::compute::kernel_infra::record_kernel_route(
                "grim_wmma_gemm_fp8_e4m3_blocked",
            );
        }
        self.launch_compute_kernel(
            kernel,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Shared launcher body for all WMMA fused-dequant quant GEMM kernels.
    fn launch_wmma_fused_dequant_quant(
        &self,
        name: &str,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
        n_tile: u32,
    ) -> Result<*mut c_void> {
        let a_ptr = a_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{name}: a has no device ptr")))?;
        let b_ptr = b_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{name}: b has no device ptr")))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("{name}: out has no device ptr")))?;

        // Grid stride follows the KERNEL's N tile, not a hardcoded 64:
        // the macro-stamped K-quant kernels tile 64-wide while the explicit
        // IQ kernels (wmma_iq_gemm.rs) tile 16-wide. A 64-wide grid on a
        // 16-wide kernel leaves cols >= 16*ceil(N/64) unwritten (measured:
        // IQ4_NL ffn_down [5120,17408] at M=1 computed only cols 0..1280).
        let grid_x = n.div_ceil(n_tile as usize) as u32;
        let grid_y = m.div_ceil(16) as u32;
        let grid_dim = HipDim3::new(grid_x, grid_y, 1);
        let block_dim = HipDim3::new(128, 1, 1);

        let mut aptr = a_ptr;
        let mut bptr = b_ptr;
        let mut optr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut kk = k as i32;

        self.launch_compute_kernel(
            name,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut kk),
            ],
        )
    }

    /// Op-tagged GEMM. `op` drives the `ShapeClass` via `ShapeClass::from_op`: `LmHead` selects the TLOLog tile arm (wide block_n
    /// for the vocab-dominated output column); everything else bins by M as before (from_op(Other, m) == from_m(m)).
    pub(crate) fn matmul_op(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
        op: crate::autotune::GemmOp,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        // For matmul on GPU, both inputs must be RocmStorage (or we need to copy them to the device first)
        let a_storage = match a.as_any().downcast_ref::<RocmStorage>() {
            Some(s) => s,
            None => return Err(Error::Backend("matmul: input a is not RocmStorage".into())),
        };
        // Allocate output GPU storage with the actual input precision, then run
        // the shared _into core (zero duplicated dispatch logic).
        let dtype_out = DType {
            arith: a_storage.dtype.arith,
            storage: DTypeStorage::Native,
        };
        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_out, &self.allocator, self.ordinal)?;
        let handle = self.matmul_op_into(a, b, &out_storage, op)?;
        Ok((Box::new(out_storage), handle))
    }

    /// Launch the opt-in native-F32 BLASLt prefill candidate.
    ///
    /// Model tensors use `A:[M,K]` and `B:[N,K]` row-major storage and the
    /// dispatcher contract is `C = A @ B^T`. The physical layout is handled
    /// without a host round trip: transposing `A` into a device-owned `[K,M]`
    /// row-major buffer makes its bytes canonical column-major `[M,K]`, while
    /// the existing `[N,K]` row-major bytes are already canonical column-major
    /// `[K,N]` for `B`. The result is staged in a device-owned canonical
    /// buffer and converted back into the caller's row-major output.
    fn launch_blaslt_prefill_into(
        &self,
        a_storage: &RocmStorage,
        b_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        let stream = self.active_stream();
        if stream.is_null() {
            return Err(Error::Backend(
                "BLASLt prefill requires a non-null active stream".into(),
            ));
        }
        let mut scratch_guard = self
            .blaslt_scratch
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(scratch) = scratch_guard.as_ref() {
            if scratch.in_flight && scratch.stream != stream {
                check_hip("hipStreamWaitEvent(BLASLt scratch)", unsafe {
                    crate::hipStreamWaitEvent(stream, scratch.completion, 0)
                })?;
            }
        }
        let needs_new = scratch_guard
            .as_ref()
            .map(|scratch| !scratch.fits(m, n, k))
            .unwrap_or(true);
        if needs_new {
            *scratch_guard = Some(crate::device::roc_device::BlasLtScratch::new(
                self, m, n, k,
            )?);
        }

        let launch_result = (|| {
            let scratch = scratch_guard
                .as_ref()
                .ok_or_else(|| Error::Backend("BLASLt scratch disappeared".into()))?;
            self.transpose_f32_2d_into(a_storage, &scratch.a_col, m, k)?;
            let a_ptr = scratch.a_col.device_ptr_checked()? as *const c_void;
            let b_ptr = b_storage.device_ptr_checked()? as *const c_void;
            let d_ptr = scratch.d_col.device_ptr_checked()? as *mut c_void;
            crate::device::blaslt::matmul_col_major_f32(stream, a_ptr, b_ptr, d_ptr, m, n, k)
                .map_err(Error::Backend)?;
            crate::device::blaslt::launch_col_major_to_row_major(
                self,
                &scratch.d_col,
                out_storage,
                m,
                n,
                m,
            )
            .map_err(Error::Backend)?;
            Ok::<(), Error>(())
        })();

        if let Err(error) = launch_result {
            // A failed BLASLt call may still have queued work. Drain before
            // allowing the persistent scratch to be reused or dropped.
            self.synchronize();
            if let Some(scratch) = scratch_guard.as_mut() {
                scratch.in_flight = false;
            }
            return Err(error);
        }

        let scratch = scratch_guard
            .as_mut()
            .ok_or_else(|| Error::Backend("BLASLt scratch disappeared after launch".into()))?;
        if let Err(error) = check_hip("hipEventRecord(BLASLt scratch)", unsafe {
            crate::hipEventRecord(scratch.completion, stream)
        }) {
            self.synchronize();
            scratch.in_flight = false;
            return Err(error);
        }
        scratch.in_flight = true;
        scratch.stream = stream;
        drop(scratch_guard);
        // The two staging/conversion kernels increment the generic counter;
        // account for the external BLASLt GEMM itself as one GEMM launch.
        self.launch_counter.fetch_add(1, Ordering::Relaxed);
        // BLASLt is a vendor library, so there is no HIP entry-point name to
        // record. It gets a stable synthetic route instead, because *where a
        // dispatch went* is the question the counter exists to answer: a T2
        // journey test asserting `route(grim_wmma_gemm_fp8_e4m3) > 0` can also
        // assert `route(BLASLT_ROUTE) == 0` and thereby prove the kernel under
        // test ran rather than silently falling back to cuBLASLt.
        crate::device::compute::kernel_infra::record_kernel_route(BLASLT_ROUTE);
        Ok(Box::new(RocmHandle::new(Some(stream))))
    }

    /// `C = A @ B^T` writing into CALLER-PROVIDED `out` — no allocation inside.
    /// Required for HIP graph capture (stable pointers across replays); same
    /// dispatch as [`Self::matmul_op`] (scythe route, split-K, dot paths,
    /// WMMA, rocBLAS). `out` must hold `m*n` F32 elems for `a:[M,K]`,
    /// `b:[N,K]`.
    pub fn matmul_op_into(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out: &RocmStorage,
        op: crate::autotune::GemmOp,
    ) -> Result<Box<dyn ComputeHandle>> {
        #[cfg(feature = "rocm-profile")]
        println!("[rocprofiler-sdk] Begin marker span: matmul");

        // For matmul on GPU, both inputs must be RocmStorage (or we need to copy them to the device first)
        let a_storage = match a.as_any().downcast_ref::<RocmStorage>() {
            Some(s) => s,
            None => return Err(Error::Backend("matmul: input a is not RocmStorage".into())),
        };

        let b_storage = match b.as_any().downcast_ref::<RocmStorage>() {
            Some(s) => s,
            None => return Err(Error::Backend("matmul: input b is not RocmStorage".into())),
        };

        if !a_storage.device_ptr_is_valid() || !b_storage.device_ptr_is_valid() {
            return Err(Error::Backend(
                "matmul: inputs must have valid GPU device pointers".into(),
            ));
        }
        // Residency: A/B/out must live on the dispatching device.
        if crate::device::util::residency_check_enabled() {
            for (label, st) in [("a", a_storage), ("b", b_storage)] {
                let ord = st.device_ordinal() as usize;
                if ord != self.ordinal {
                    return Err(Error::Backend(format!(
                        "residency: matmul {label}: storage ord {ord} != dispatch ord {}",
                        self.ordinal
                    )));
                }
            }
        }

        let a_dims = a.shape().dims();
        let b_dims = b.shape().dims();

        if a_dims.len() < 2 || b_dims.len() < 2 {
            return Err(Error::Shape("matmul expects inputs with rank >= 2".into()));
        }

        // SPEED-ROC-16: a is [M, K], b is the natural weight [N, K]; matmul computes
        // C = A @ B^T, so the shared dim is the trailing K of both operands.
        let k = a_dims[a_dims.len() - 1];
        let m = a.shape().elem_count() / k;

        let k2 = b_dims[b_dims.len() - 1];
        let n = b.shape().elem_count() / k2;

        if k != k2 {
            return Err(Error::ShapeMismatch {
                expected: a_dims.to_vec(),
                got: b_dims.to_vec(),
            });
        }

        if out.shape().elem_count() != m * n {
            return Err(Error::Shape(format!(
                "matmul_op_into: out holds {} elems, need {}x{}={}",
                out.shape().elem_count(),
                m,
                n,
                m * n
            )));
        }

        // P1-3 context discipline: rocBLAS executes against the CALLING THREAD's current HIP device, not the handle's construction device.
        // `try_new` is context-neutral (restores the caller's device on return), so on a multi-GPU box the.
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);

        // Output precision follows the actual input precision.
        let dtype_out = DType {
            arith: a_storage.dtype.arith,
            storage: DTypeStorage::Native,
        };
        if !out.device_ptr_is_valid() {
            return Err(Error::Backend(
                "matmul_op_into: out lacks a valid GPU device pointer".into(),
            ));
        }
        let out_storage: &RocmStorage = out;

        // Opt-in native-F32 prefill experiment. The gate is deliberately
        // outside the default path: Q8/Q4 model weights and all decode shapes
        // continue through their measured dot4/rocBLAS dispatchers.
        let native_f32 = |storage: &RocmStorage| {
            storage.dtype.arith == ArithType::F32
                && matches!(storage.dtype.storage, DTypeStorage::Native)
                && storage.device_ptr_is_valid()
        };
        if crate::device::blaslt::blaslt_prefill_enabled()
            && self.active_capture_stream().is_none()
            && native_f32(a_storage)
            && native_f32(b_storage)
            && native_f32(out_storage)
            && dtype_out.arith == ArithType::F32
        {
            static PROBE: OnceLock<crate::device::blaslt::BlasLtProbe> = OnceLock::new();
            let probe = PROBE.get_or_init(crate::device::blaslt::probe_blaslt);
            if matches!(
                crate::device::blaslt::select_blaslt_candidate(&probe, m, n, k, true),
                crate::device::blaslt::BlasLtSelection::Eligible
            ) {
                return self.launch_blaslt_prefill_into(a_storage, b_storage, out_storage, m, n, k);
            }
            eprintln!(
                "[blaslt-prefill] candidate not eligible for {m}x{n}x{k}: {}",
                probe.describe()
            );
        }

        // WI-SB6 production routing: GRIM_SCYTHE_RING=1 rides F32 GEMMs (the dense-layer op of every decode step) through the ScytheRing persistent dispatch wave instead of the rocBLAS direct path.
        // Benchmark-gated, never default - see device::scythe_route.
        if dtype_out.arith == ArithType::F32 && crate::device::scythe_route::ring_routing_enabled()
        {
            let stream = crate::device::scythe_route::route_gemm(
                self,
                self.active_stream(),
                a_storage,
                b_storage,
                out_storage,
                m,
                n,
                k,
            )?;
            self.launch_counter.fetch_add(1, Ordering::Relaxed);
            // BLASLt has no HIP entry name; recorded synthetically so a
            // fallback to it is detectable rather than invisible. See the
            // sibling site and BLASLT_ROUTE.
            crate::device::compute::kernel_infra::record_kernel_route(BLASLT_ROUTE);
            let compute_handle = Box::new(RocmHandle::new(Some(stream)));
            return Ok(compute_handle);
        }

        // Shape-indexed GEMM dispatch lookup (Tensile-inspired layout resolution).
        // Op-identity classifier: LmHead -> TLOLog tile arm; everything else bins by m.
        let shape_class = crate::autotune::ShapeClass::from_op(op, m);
        // SPEED-ROC-3: prefer the offline-tuned split_k when the exact
        // (entry, arch, M, N, K) was tuned via examples/tune_gemm.rs; the
        // static heuristic table remains the fallback.
        let entry: &'static str = match shape_class {
            crate::autotune::ShapeClass::TLOLog => "grim_lm_head",
            crate::autotune::ShapeClass::Prefill => "grim_prefill_gemm",
            crate::autotune::ShapeClass::Decode => "grim_decode_gemm",
        };
        let tuned_split_k = self.lookup_tuned_gemm_split_k(entry, m, n, k);
        // K-quant weights store their scales once per 256-weight super-block, so
        // a K tile that straddles a super-block re-derives scales and reruns the
        // boundary path on every tile. For those weights take the geometry from
        // `pick_tiles_for_quant`, which rounds `block_k` up to the super-block.
        // Non-K-quant weights (and shapes with an offline-tuned split) keep the
        // static table exactly as before.
        let tile_config = match tuned_split_k {
            Some(split_k) => {
                let mut cfg =
                    lookup_gemm_config_for_shape(m, n, k, self.props.wavefront_size, shape_class);
                cfg.split_k = split_k;
                cfg
            }
            None => match kquant_superblock_tag(&b_storage.dtype.storage) {
                Some(type_tag) => {
                    let spec = self.cached_hardware_spec();
                    let tiles = pick_tiles_for_quant(
                        &spec,
                        shape_class,
                        ShapeDims::new(m as u32, n as u32, k as u32),
                        type_tag,
                    );
                    GemmTileConfig {
                        block_m: tiles.block_m,
                        block_n: tiles.block_n,
                        block_k: tiles.block_k,
                        split_k: tiles.split_k,
                    }
                }
                None => {
                    lookup_gemm_config_for_shape(m, n, k, self.props.wavefront_size, shape_class)
                }
            },
        };
        // Offline-tuned solution_index per (M,N,K) for FP32. Falls back to 0 for [see: `examples/tune_gemm.rs`]
        let solution_index = lookup_solution_index(m, n, k, &self.gpu_target, dtype_out.arith);
        // WI 2.4.3 — split_k clamp gate.
        let split_k_enabled = self
            .split_k_config
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .enabled;
        // Stream-K: when the tiled grid underfills the device, the schedule's
        // segment count replaces the capped split-K factor. Opt-in
        // (`GRIM_STREAMK=1`); `GRIM_STREAMK_SPLITS` pins the count for parity
        // and measurement. F32 only: the fixup reduces F32 partials.
        let streamk_split: Option<u32> = if split_k_enabled
            && streamk_enabled()
            && dtype_out.arith == ArithType::F32
            && self.active_capture_stream().is_none()
            && (m > 1 || k > 8192)
        {
            let spec = self.cached_hardware_spec();
            let pinned = std::env::var("GRIM_STREAMK_SPLITS")
                .ok()
                .and_then(|v| v.parse::<u32>().ok());
            pinned
                .or_else(|| {
                    streamk_split_for(
                        &spec,
                        ShapeDims::new(m as u32, n as u32, k as u32),
                        tile_config.block_m,
                        tile_config.block_n,
                        tile_config.block_k,
                    )
                })
                .filter(|s| *s > 1 && *s <= spec.cu_count && k % *s as usize == 0)
        } else {
            None
        };
        let split_k_effective: u32 = match streamk_split {
            Some(split_k) => split_k,
            None => {
                if split_k_enabled
                    && tile_config.split_k > 1
                    && (k % tile_config.split_k as usize == 0)
                    && (m > 1 || k > 8192)
                {
                    tile_config.split_k
                } else {
                    1
                }
            }
        };

        // ─── WI 2.4.4-2 — decode GEMM dispatch (opt-in, F16-only, m ≤ 8) ───── [see: `ck_gemm.cpp`, `grim_decode_gemm_f16`]
        {
            // Lock-free read via AtomicBool shadow — avoids Mutex acquisition on every matmul.
            // [see: `decode_gemm_enabled`, `set_decode_gemm_enabled`]
            if self.decode_gemm_enabled.load(Ordering::Relaxed)
                && dtype_out.arith == ArithType::F16
                && m <= 8
            {
                // SPEED-ROC-4: opt-in (GRIM_CAPTURE_GRAPH) capture/replay of the
                // decode GEMM. Replay is pointer-bound via DecodeGraphKey, so a
                // recycled buffer re-captures instead of replaying stale memory;
                // any capture failure falls back to the direct launch.
                if self.graph_capture_enabled() {
                    let key = crate::graph_capture::DecodeGraphKey {
                        batch: m as u32,
                        seq_len: 1,
                        kv_seq_len: 1,
                        head_dim: k as u32,
                        num_heads: 1,
                        num_kv_heads: 1,
                        fused_dequant: false,
                        a_ptr: 0,
                        b_ptr: 0,
                        out_ptr: 0,
                    };
                    match self.decode_graph_capture_and_replay(
                        key,
                        a_storage,
                        b_storage,
                        out_storage,
                        m,
                        n,
                        k,
                    ) {
                        Ok(_) => {
                            self.launch_counter.fetch_add(1, Ordering::Relaxed);
                            crate::device::compute::kernel_infra::record_kernel_route(entry);
                            let compute_handle =
                                Box::new(RocmHandle::new(Some(self.active_stream())));
                            return Ok(compute_handle);
                        }
                        Err(_) => {
                            // fall through to the direct launch below
                        }
                    }
                }
                // SPEED-ROC-16: B is now [N, K] row-major — exactly what R3 expects.
                // WMMA-T R3 wins the bake-off at 453µs vs 805µs rocBLAS for decode shapes.
                // The R3 single-wave tile mis-computes on RDNA4 wave32 when N or K is
                // not 16-aligned (observed as parity failures at e.g. 8x64x8); irregular
                // decode shapes take the scalar `grim_decode_gemm_f16` kernel instead.
                if n % 16 == 0 && k % 16 == 0 {
                    let stream = self.launch_wmma_gemm_b_transposed(
                        a_storage,
                        b_storage,
                        out_storage,
                        m,
                        n,
                        k,
                    )?;
                    let compute_handle = Box::new(RocmHandle::new(Some(stream)));
                    return Ok(compute_handle);
                }
                let stream =
                    self.launch_decode_gemm_f16(a_storage, b_storage, out_storage, m, n, k)?;
                let compute_handle = Box::new(RocmHandle::new(Some(stream)));
                return Ok(compute_handle);
            }
        }

        if split_k_effective > 1 {
            let k_part = k / split_k_effective as usize;
            let partials_shape = Shape::from_slice(&[split_k_effective as usize, m, n]);
            let partials_storage = RocmStorage::alloc_gpu(
                &partials_shape,
                dtype_out.clone(),
                &self.allocator,
                self.ordinal,
            )?;

            let handle = self.get_rocblas_handle()?;
            // Bind the rocBLAS handle to the active stream so GEMM executes on the correct stream and the returned ComputeHandle synchronizes correctly.
            // [P0-17 fix: previously missing - caused sync-lie and split-K race.]
            let _ = unsafe { rocblas_set_stream(handle, self.active_stream()) };
            let alpha: f32 = 1.0f32;
            let beta: f32 = 0.0f32;

            let a_ptr_void = a_storage.device_ptr_checked()? as *const c_void;
            let b_ptr_void = b_storage.device_ptr_checked()? as *const c_void;
            let partials_ptr_void = partials_storage.device_ptr_checked()? as *mut c_void;

            let status = unsafe {
                let a_type = arith_to_rocblas_dtype(a_storage.dtype.arith);
                let b_type = arith_to_rocblas_dtype(b_storage.dtype.arith);
                let out_type = arith_to_rocblas_dtype(dtype_out.arith);
                let compute_type = arith_to_compute_dtype(dtype_out.arith);
                let alpha_ptr = &alpha as *const f32 as *const c_void;
                let beta_ptr = &beta as *const f32 as *const c_void;

                // SPEED-ROC-16: C = A @ B^T, B=[N,K], A=[M,K], split along K.
                // Mirror non-split-K rocBLAS layout: pass b_ptr as rocBLAS A with Transpose,
                // a_ptr as rocBLAS B with None. m=N, n=M, k=k_part.
                // lda=k (B full row stride), stride_a=k_part (advance k_part cols per batch).
                // ldb=k (A full row stride), stride_b=k_part (advance k_part cols per batch).
                rocblas_gemm_strided_batched_ex(
                    handle,
                    RocblasOperation::Transpose,
                    RocblasOperation::None,
                    n as RocblasInt,
                    m as RocblasInt,
                    k_part as RocblasInt,
                    alpha_ptr,
                    b_ptr_void,
                    b_type,
                    k as RocblasInt,
                    k_part as i64,
                    a_ptr_void,
                    a_type,
                    k as RocblasInt,
                    k_part as i64,
                    beta_ptr,
                    partials_ptr_void,
                    out_type,
                    n as RocblasInt,
                    (m * n) as i64,
                    partials_ptr_void,
                    out_type,
                    n as RocblasInt,
                    (m * n) as i64,
                    split_k_effective as RocblasInt,
                    compute_type,
                    select_gemm_algo(solution_index),
                    solution_index,
                    ROCBLAS_GEMM_FLAGS_NONE,
                )
            };

            if status != rocblas_status_success {
                return Err(Error::Backend(format!(
                    "rocblas_gemm_strided_batched_ex failed with status {status}"
                )));
            }
            self.launch_counter.fetch_add(1, Ordering::Relaxed);
            crate::device::compute::kernel_infra::record_kernel_route(entry);

            // Sum up the partials along the batch dimension. Stream-K uses the
            // deterministic fixup (ascending segment order, no atomics); the
            // existing path keeps the split-K reduction kernel.
            let stream = match streamk_split {
                Some(_) => self.launch_streamk_fixup(
                    &partials_storage,
                    out_storage,
                    m * n,
                    split_k_effective,
                )?,
                None => self.launch_split_k_reduction(
                    &partials_storage,
                    out_storage,
                    m,
                    n,
                    split_k_effective,
                )?,
            };
            let compute_handle = Box::new(RocmHandle::new(Some(stream)));
            return Ok(compute_handle);
        }
        #[cfg(feature = "rocm-profile")]
        println!(
            "[RocmDevice] GEMM Dispatch: Shape ({}, {}, {}) resolved to autotune tile config {:?} on Wavefront {:?}, solution_index={}",
            m, n, k, tile_config, self.props.wavefront_size, solution_index
        );

        // ─── Phase 4.5d: BF16 decode GEMV via V_DOT2_F32_BF16 (RDNA3/4 dot12-insts, m <= 4)
        {
            let is_rdna3_or_newer = matches!(
                crate::quantization::gcn_arch(&self.gpu_target),
                crate::quantization::GcnArch::RDNA3
                    | crate::quantization::GcnArch::RDNA4
                    | crate::quantization::GcnArch::UDNA
            );
            let dot_disabled = matches!(
                std::env::var("GRIM_DOT_GEMV").as_deref(),
                Ok("0" | "false" | "off")
            );
            if is_rdna3_or_newer
                && !dot_disabled
                && dtype_out.arith == ArithType::BF16
                && m <= 4
                && k % 32 == 0
            {
                let stream =
                    self.launch_dot2_bf16_gemv(a_storage, b_storage, out_storage, m, n, k)?;
                self.launch_counter.fetch_add(1, Ordering::Relaxed);
                crate::device::compute::kernel_infra::record_kernel_route(entry);
                let compute_handle = Box::new(RocmHandle::new(Some(stream)));
                return Ok(compute_handle);
            }
        }

        // ─── RDNA3/4 + F16: route all M through b_transposed launcher ─────
        // launch_wmma_gemm_b_transposed internally dispatches:
        //   RDNA4/UDNA + m >= 16 → R4 multi-wave (16x64 tile, 2 waves)
        //   everything else      → R3 single-wave (16x32 tile, 1 wave)
        // RDNA3 always stays on R3 (the internal is_rdna4 guard blocks R4).
        // Decode shapes (m <= 8) already returned above; prefill lands here.
        {
            let is_rdna3_or_newer = matches!(
                crate::quantization::gcn_arch(&self.gpu_target),
                crate::quantization::GcnArch::RDNA3
                    | crate::quantization::GcnArch::RDNA4
                    | crate::quantization::GcnArch::UDNA
            );
            // R3 single-wave tile requires N/K 16-aligned: its boundary-B
            // staging mis-computes on RDNA4 wave32 when N % 16 != 0 (observed
            // as seed-dependent parity failures at e.g. 8x64x8). Non-aligned
            // shapes fall through to rocBLAS, which is exact.
            let tile_safe = n % 16 == 0 && k % 16 == 0;
            if is_rdna3_or_newer && tile_safe && dtype_out.arith == ArithType::F16 {
                let stream =
                    self.launch_wmma_gemm_b_transposed(a_storage, b_storage, out_storage, m, n, k)?;
                let compute_handle = Box::new(RocmHandle::new(Some(stream)));
                return Ok(compute_handle);
            }
        }

        // ─── WI-G — WMMA GEMM dispatch (opt-in, F16-only) ─────
        // SPEED-ROC-16 widened the trait contract to B = [N, K]; the
        // `grim_wmma_gemm` kernel still assumes the pre-widening B = [K, N]
        // layout, so it is layout-incompatible with this trait's matmul on
        // RDNA3/4 (where the [N, K]-aware b_transposed path above owns F16).
        // Only reachable there when the b_transposed path declined the shape.
        {
            let rdna34_f16_owned = matches!(
                crate::quantization::gcn_arch(&self.gpu_target),
                crate::quantization::GcnArch::RDNA3
                    | crate::quantization::GcnArch::RDNA4
                    | crate::quantization::GcnArch::UDNA
            ) && dtype_out.arith == ArithType::F16;
            if self.should_use_wmma_path(None, dtype_out.arith) && !rdna34_f16_owned {
                let stream = self.launch_wmma_gemm(a_storage, b_storage, out_storage, m, n, k)?;
                let compute_handle = Box::new(RocmHandle::new(Some(stream)));
                return Ok(compute_handle);
            }
        }

        // Get rocBLAS handle and execute sgemm. If handle is null (due to memory error fallback),
        // execute using WMMA HIP GEMM kernel directly.
        let handle = match self.get_rocblas_handle() {
            Ok(h) if !h.0.is_null() => h,
            _ => {
                let stream = self.launch_wmma_gemm(a_storage, b_storage, out_storage, m, n, k)?;
                let compute_handle = Box::new(RocmHandle::new(Some(stream)));
                return Ok(compute_handle);
            }
        };
        let _ = unsafe { rocblas_set_stream(handle, self.active_stream()) };

        let alpha: f32 = 1.0f32;
        let beta: f32 = 0.0f32;

        let a_ptr_void = a_storage.device_ptr_checked()? as *const c_void;
        let b_ptr_void = b_storage.device_ptr_checked()? as *const c_void;
        let out_ptr_void = out_storage.device_ptr_checked()? as *mut c_void;

        // In ROCm/rocBLAS (column-major), row-major C[M,N] = A[M,K] @ B[K,N] is

        let use_gemm_ex = cfg!(feature = "rocm-aiter")
            || self.gpu_target == "gfx90a"
            || self.gpu_target == "gfx942";

        if self.gpu_target == "gfx1200"
            && m > 32
            && a_storage.dtype.arith == ArithType::F16
            && b_storage.dtype.arith == ArithType::F16
            && dtype_out.arith == ArithType::F32
            && k % 16 == 0
            && n % 16 == 0
        {
            self.launch_wmma_f16_tn_128x128x32(a_storage, b_storage, out_storage, m, n, k)?;
            return Ok(Box::new(RocmHandle::new(Some(self.active_stream()))));
        }

        if self.is_rdna34
            && m <= 32
            && a_storage.dtype.arith == ArithType::F16
            && b_storage.dtype.arith == ArithType::F16
            && dtype_out.arith == ArithType::F32
            && k % 16 == 0
            && n % 16 == 0
        {
            self.launch_wmma_gemm_b_transposed(a_storage, b_storage, out_storage, m, n, k)?;
            return Ok(Box::new(RocmHandle::new(Some(self.active_stream()))));
        }

        if self.is_rdna34
            && m <= 32
            && a_storage.dtype.arith == ArithType::F32
            && b_storage.dtype.arith == ArithType::F32
            && dtype_out.arith == ArithType::F32
            && k % 4 == 0
        {
            // m<=8 routes through launch_fp32_gemv so its bitwise MTP-window
            // policy applies (m=1..8 on the same per-row kernel by default;
            // GRIM_MTP_WINDOW_MULTI=1 restores the multi-row arms). Leaving
            // m=2..7 on mm_tile here bypassed that policy entirely.
            if m <= 8 || (m >= 8 && self.gpu_target.starts_with("gfx12") && k % 16 == 0) {
                self.launch_fp32_gemv(a_storage, b_storage, out_storage, m, n, k)?;
            } else {
                self.launch_fp32_mm_tile_for_ab(a_storage, b_storage, out_storage, m, n, k)?;
            }
            return Ok(Box::new(RocmHandle::new(Some(self.active_stream()))));
        }

        unsafe {
            let status = if use_gemm_ex
                || dtype_out.arith == ArithType::F16
                || dtype_out.arith == ArithType::BF16
            {
                let a_type = arith_to_rocblas_dtype(a_storage.dtype.arith);
                let b_type = arith_to_rocblas_dtype(b_storage.dtype.arith);
                let out_type = arith_to_rocblas_dtype(dtype_out.arith);
                let compute_type = arith_to_compute_dtype(dtype_out.arith);
                let alpha_ptr = &alpha as *const f32 as *const c_void;
                let beta_ptr = &beta as *const f32 as *const c_void;
                // SPEED-ROC-16: C = A @ B^T, B stored (N, K). Row-major data is read by
                // rocBLAS as its transpose; to get C_colmajor[N,M] = B @ A^T we pass
                // b_ptr with transA=Trans (→ op(A)=[N,K]) and a_ptr with transB=NoTrans
                // (→ op(B)=[K,M]=A^T): m=N, n=M, k=K, lda=K, ldb=K, ldc=N.
                rocblas_gemm_ex(
                    handle,
                    RocblasOperation::Transpose,
                    RocblasOperation::None,
                    n as RocblasInt,
                    m as RocblasInt,
                    k as RocblasInt,
                    alpha_ptr,
                    b_ptr_void,
                    b_type,
                    k as RocblasInt,
                    a_ptr_void,
                    a_type,
                    k as RocblasInt,
                    beta_ptr,
                    out_ptr_void,
                    out_type,
                    n as RocblasInt,
                    out_ptr_void,
                    out_type,
                    n as RocblasInt,
                    compute_type,
                    select_gemm_algo(solution_index),
                    solution_index as RocblasInt,
                    ROCBLAS_GEMM_FLAGS_NONE,
                )
            } else {
                rocblas_sgemm(
                    handle,
                    RocblasOperation::Transpose,
                    RocblasOperation::None,
                    n as RocblasInt,
                    m as RocblasInt,
                    k as RocblasInt,
                    &alpha,
                    b_ptr_void as *const f32,
                    k as RocblasInt,
                    a_ptr_void as *const f32,
                    k as RocblasInt,
                    &beta,
                    out_ptr_void as *mut f32,
                    n as RocblasInt,
                )
            };

            if status != rocblas_status_success {
                // If rocBLAS matmul returns an error (e.g. status 1 = invalid handle),
                // fall back seamlessly to WMMA HIP GEMM kernel.
                let stream = self.launch_wmma_gemm(a_storage, b_storage, out_storage, m, n, k)?;
                let compute_handle = Box::new(RocmHandle::new(Some(stream)));
                return Ok(compute_handle);
            }
            self.launch_counter.fetch_add(1, Ordering::Relaxed);
            crate::device::compute::kernel_infra::record_kernel_route(entry);
        };

        let compute_handle = Box::new(RocmHandle::new(Some(self.active_stream())));
        Ok(compute_handle)
    }

    /// `C = A @ B^T` (SPEED-ROC-16 contract) writing into CALLER-PROVIDED
    /// `out` — no allocation inside. Mirrors the [`CoreTensorOps::matmul`]
    /// dispatch (FP32-GEMV fast path, then [`Self::matmul_op_into`]).
    /// Required for HIP graph capture: `out` is a stable pool address.
    pub fn matmul_into(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out: &RocmStorage,
    ) -> Result<Box<dyn ComputeHandle>> {
        let out_dims = out.shape().dims();
        let m = out_dims[..out_dims.len().saturating_sub(1)]
            .iter()
            .product::<usize>()
            .max(1);
        let n = out_dims.last().copied().unwrap_or(0);
        let k = a.shape().dims().last().copied().unwrap_or(0);
        if m >= 1 && m <= 32 && n > 0 {
            if let (Some(a_s), Some(b_s)) = (
                a.as_any().downcast_ref::<RocmStorage>(),
                b.as_any().downcast_ref::<RocmStorage>(),
            ) {
                let a_is_f32 = a_s.dtype().arith == ArithType::F32
                    && matches!(a_s.dtype().storage, crate::DTypeStorage::Native);
                let b_is_f32 = b_s.dtype().arith == ArithType::F32
                    && matches!(b_s.dtype().storage, crate::DTypeStorage::Native);
                if a_is_f32 && b_is_f32 && a_s.device_ptr_is_valid() && b_s.device_ptr_is_valid() {
                    // Route every small-m f32 GEMM through launch_fp32_gemv so the
                    // kernel choice is M-invariant: for m=1..8 it defaults to the
                    // m=1 kernel with grid.y=m (each row an independent CTA of
                    // identical code -> an M=2 row is bitwise equal to a
                    // standalone M=1 call). Calling launch_fp32_mm_tile_for_ab
                    // directly at m>1 skipped that and rounded differently
                    // (measured ~1e-6 seed, amplified by the looped stack).
                    let stream = self.launch_fp32_gemv(a_s, b_s, out, m, n, k)?;
                    return Ok(Box::new(RocmHandle::new(Some(stream))));
                }
            }
        }
        self.matmul_op_into(a, b, out, crate::autotune::GemmOp::Other)
    }

    /// Decode-only linear `y = a @ w^T` (m==1) writing into CALLER-PROVIDED
    /// `out` ([1, N] pool slot) plus caller `act_q81` scratch — no allocation
    /// inside. Mirrors the eager decode dispatch exactly so graph parity
    /// holds (same kernels eager would pick):
    /// - F32 weights -> [`Self::matmul_into`] (rocBLAS / FP32-GEMV fast path).
    /// - Q80 weights -> quantize + sudot4 `dot4_q80_q81` (dot4 arch,
    ///   `k_aligned>=32`), else WMMA fused-dequant.
    /// - Q4K/Q5K/Q6K/Q2K/Q3K weights -> quantize + matching sudot4 dot
    ///   (dot4 arch, `k%256==0`), else WMMA fused-dequant.
    /// - Anything else (IQ schemes, F16/BF16 acts, legacy/env-gated paths that
    ///   need their own scratch) -> `Unimplemented`, caller falls back eager.
    /// - `GRIM_DOT_GEMV=0` honored (forces WMMA legs).
    /// Query which activation quantization a weight will perform inside `linear_decode_into`:
    /// returns `(uses_q81, uses_u4)`.
    pub fn linear_decode_quant_kind(
        &self,
        w: &RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> (bool, bool) {
        use grim_tensor::KQuantScheme;
        let dot_disabled = matches!(
            std::env::var("GRIM_DOT_GEMV").as_deref(),
            Ok("0" | "false" | "off")
        );
        match &w.dtype().storage {
            DTypeStorage::KQuant(KQuantScheme::IQ4NL) => {
                let iq4nl_disabled = dot_disabled
                    || matches!(
                        crate::device::util::knobs::GRIM_IQ4NL_DOT4.get(),
                        Ok("0" | "false" | "off")
                    );
                (self.is_dot4_arch && !iq4nl_disabled && k % 32 == 0, false)
            }
            DTypeStorage::KQuant(
                scheme @ (KQuantScheme::Q4K
                | KQuantScheme::Q5K
                | KQuantScheme::Q6K
                | KQuantScheme::Q2K
                | KQuantScheme::Q3K
                | KQuantScheme::IQ3S
                | KQuantScheme::IQ4XS
                | KQuantScheme::IQ2S
                | KQuantScheme::IQ2XS
                | KQuantScheme::IQ2XXS
                | KQuantScheme::IQ3XXS
                | KQuantScheme::IQ1S
                | KQuantScheme::IQ1M),
            ) => {
                if !(self.is_dot4_arch && !dot_disabled && k % 256 == 0) {
                    return (true, false);
                }
                // Primary default route: native dot4 / 4row_u4 (Q8_1 activations, lossless vs
                // checkpoint quantization, 529–593 GB/s cold DRAM on gfx12).
                // W4A4 u4-lane decode is NOT the default kernel; it is only used when explicitly
                // opted in via `GRIM_DECODE_W4A4=1` (and bypassed on gfx12 M<=8 where 4row_u4 wins).
                if crate::device::quant::decode_w4a4_enabled()
                    && matches!(scheme, KQuantScheme::Q4K)
                {
                    let bypass_w4a4_m1 =
                        m <= 8 && self.gpu_target.starts_with("gfx12") && k % 256 == 0;
                    if !bypass_w4a4_m1
                        && m >= 1
                        && m <= 4
                        && k % 128 == 0
                        && crate::quantization::w4a4_ostquant_supported(
                            crate::quantization::gcn_arch(&self.gpu_target),
                            k,
                        )
                        .is_ok()
                        && Self::u4_lane_weights_budgeted(self, w, n, k, *scheme, true)
                            .ok()
                            .flatten()
                            .is_some()
                    {
                        return (false, true);
                    }
                }
                if crate::device::quant::exact_decode_gemv() && matches!(scheme, KQuantScheme::Q4K)
                {
                    return (false, false);
                }
                let needs_q81 = match scheme {
                    KQuantScheme::IQ1S | KQuantScheme::IQ1M => false,
                    KQuantScheme::IQ3S => {
                        let dot_disabled = matches!(
                            std::env::var("GRIM_DOT_GEMV").as_deref(),
                            Ok("0" | "false" | "off")
                        ) || matches!(
                            crate::device::util::knobs::GRIM_IQ3S_DOT4.get(),
                            Ok("0" | "false" | "off")
                        );
                        self.is_dot4_arch && !dot_disabled && k % 256 == 0
                    }
                    KQuantScheme::IQ2S => {
                        let dot_disabled = matches!(
                            std::env::var("GRIM_DOT_GEMV").as_deref(),
                            Ok("0" | "false" | "off")
                        ) || matches!(
                            crate::device::util::knobs::GRIM_IQ2S_DOT4.get(),
                            Ok("0" | "false" | "off")
                        );
                        self.is_dot4_arch && !dot_disabled && k % 256 == 0
                    }
                    KQuantScheme::IQ2XS => {
                        let dot_disabled = matches!(
                            std::env::var("GRIM_DOT_GEMV").as_deref(),
                            Ok("0" | "false" | "off")
                        ) || matches!(
                            crate::device::util::knobs::GRIM_IQ2XS_DOT4.get(),
                            Ok("0" | "false" | "off")
                        );
                        self.is_dot4_arch && !dot_disabled && k % 256 == 0
                    }
                    KQuantScheme::IQ2XXS => {
                        let dot_disabled = matches!(
                            std::env::var("GRIM_DOT_GEMV").as_deref(),
                            Ok("0" | "false" | "off")
                        ) || matches!(
                            crate::device::util::knobs::GRIM_IQ2XXS_DOT4.get(),
                            Ok("0" | "false" | "off")
                        );
                        self.is_dot4_arch && !dot_disabled && k % 256 == 0
                    }
                    KQuantScheme::IQ3XXS => {
                        let dot_disabled = matches!(
                            std::env::var("GRIM_DOT_GEMV").as_deref(),
                            Ok("0" | "false" | "off")
                        ) || matches!(
                            crate::device::util::knobs::GRIM_IQ3XXS_DOT4.get(),
                            Ok("0" | "false" | "off")
                        );
                        self.is_dot4_arch && !dot_disabled && k % 256 == 0
                    }
                    KQuantScheme::Q6K => {
                        let head_q81 = matches!(
                            crate::device::util::knobs::GRIM_Q6K_HEAD_Q81.get(),
                            Ok("1" | "true" | "on")
                        );
                        (!matches!(
                            crate::device::util::knobs::GRIM_Q6K_DOT4.get(),
                            Ok("0" | "false" | "off")
                        ) && crate::device::quant::kquant_dot4_ok_for(n))
                            || (head_q81 && m == 1 && k % 256 == 0)
                    }
                    KQuantScheme::IQ4XS => {
                        let xs_disabled = dot_disabled
                            || matches!(
                                crate::device::util::knobs::GRIM_IQ4XS_DOT4.get(),
                                Ok("0" | "false" | "off")
                            );
                        self.is_dot4_arch && !xs_disabled && k % 256 == 0
                    }
                    _ => true,
                };
                (needs_q81, false)
            }
            _ => (false, false),
        }
    }

    /// Quantize `a_storage` to Q8_0 in the DEDICATED per-device scratch
    /// (`act_q80_buf`, the same buffer eager's Q2_0/PQ2_0 arms use) and run
    /// `f` on it.
    ///
    /// The shared `act_q81` scratch is Q8_1 (36 B per 32 weights) and every
    /// sibling consumer trusts its contents whenever `q81_ready` is set, so
    /// Q8_0 bytes (34 B per 32) must never be written there. The write guard
    /// is held across `f`, so the buffer cannot be replaced mid-launch.
    fn with_q80_scratch<R>(
        &self,
        a_storage: &RocmStorage,
        m: usize,
        k: usize,
        f: impl FnOnce(&RocmStorage) -> Result<R>,
    ) -> Result<R> {
        let q80_bytes = m * (k / 32) * 34;
        let mut buf_guard = self.act_q80_buf.write().unwrap_or_else(|e| e.into_inner());
        let need_alloc = match buf_guard.as_ref() {
            Some(s) => s.bytes < q80_bytes,
            None => true,
        };
        if need_alloc {
            *buf_guard = Some(RocmStorage::alloc_gpu(
                &Shape::new(vec![q80_bytes]),
                DType {
                    arith: ArithType::U8,
                    storage: DTypeStorage::Native,
                },
                &self.allocator,
                self.ordinal,
            )?);
        }
        let act_q80 = buf_guard
            .as_ref()
            .ok_or_else(|| Error::Backend("linear_decode_into: q8_0 scratch unallocated".into()))?;
        self.launch_quant_q8_0(a_storage, act_q80, m * k)?;
        f(act_q80)
    }

    /// Quantize `a` into `act_q81` unless the same (src uid, m, k, dest) was
    /// already quantized there. Same cache policy as the eager Q4K/Q5K/MMQ
    /// path (`GRIM_EAGER_Q81_CACHE`, off while capturing), extended with the
    /// destination pointer so caller-owned scratch buffers are covered too.
    fn maybe_quantize_q81_cached(
        &self,
        a: &RocmStorage,
        act_q81: &RocmStorage,
        m: usize,
        k: usize,
    ) -> Result<()> {
        let cache_on = !self.is_capturing() && crate::device::quant::eager_q81_cache_enabled();
        if !cache_on {
            // Capture records without executing, so do not publish a tag for
            // work that has not run.
            self.launch_quantize_q8_1(a, act_q81, m, k)?;
            return Ok(());
        }
        let mut tag = self.act_q81_tag.lock().unwrap_or_else(|e| e.into_inner());
        let want = (a.uid, m, k, act_q81.device_ptr.unwrap_or(0) as u64);
        if *tag != want {
            self.launch_quantize_q8_1(a, act_q81, m, k)?;
            *tag = want;
        }
        Ok(())
    }

    pub fn linear_decode_into(
        &self,
        a: &dyn BackendStorage,
        w: &RocmStorage,
        out: &RocmStorage,
        act_q81: &RocmStorage,
    ) -> Result<Box<dyn ComputeHandle>> {
        self.linear_decode_into_prequant(a, w, out, act_q81, false, false)
    }

    /// Decode GEMV with optional pre-quantized activation flags (`q81_ready`, `u4_ready`).
    /// When `q81_ready` is true, `act_q81` already holds the `grim_quantize_q8_1(a)` output.
    /// When `u4_ready` is true, `self.act_u4_{codes,scales,sums}_buf` already hold the
    /// `grim_quantize_u4_group128(a)` output.
    pub fn linear_decode_into_prequant(
        &self,
        a: &dyn BackendStorage,
        w: &RocmStorage,
        out: &RocmStorage,
        act_q81: &RocmStorage,
        q81_ready: bool,
        u4_ready: bool,
    ) -> Result<Box<dyn ComputeHandle>> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        use grim_tensor::KQuantScheme;
        let a_dims = a.shape().dims();
        let k = a_dims.last().copied().unwrap_or(0);
        let m = a.shape().elem_count().checked_div(k.max(1)).unwrap_or(0);
        if m == 0 {
            return Err(Error::Unimplemented(
                "linear_decode_into: empty activation".into(),
            ));
        }
        // P3: batch>1 decode rides the same kernels (fp32/dot4 GEMVs index
        // rows via grid.y); all weight/output shapes are per-slot.
        let out_total = out.shape().elem_count();
        if m > 1 && out_total % m != 0 {
            return Err(Error::ShapeMismatch {
                expected: vec![m, out_total / m.max(1)],
                got: out.shape().dims().to_vec(),
            });
        }
        let n = if m == 1 { out_total } else { out_total / m };
        if w.shape().elem_count() % k.max(1) != 0 {
            return Err(Error::Shape(format!(
                "linear_decode_into: weight elems {} not a multiple of k={k}",
                w.shape().elem_count()
            )));
        }
        let w_n = w.shape().elem_count() / k.max(1);
        if w_n != n {
            return Err(Error::ShapeMismatch {
                expected: vec![1, w_n],
                got: vec![1, n],
            });
        }
        // res0-T1-2 SPARSITY OPPORTUNITY PROBE. Env-gated (GRIM_SPARSE_PROBE=1,
        // capped by GRIM_SPARSE_PROBE_MAX_CALLS, default 2000): copy the f32
        // activation to host and report what fraction of 32-wide k-groups are
        // DEAD — max|a| in group below tau x the call's global max — for tau in
        // {0.02, 0.05, 0.1}. A dead k-group means SpQt-style skip saves that
        // group's weight bytes for ALL n outputs, so the dead-group fraction
        // IS the byte-savings fraction. One JSONL line per call: post-process
        // outside. This is a probe; the D2H sync makes it slow by design.
        if crate::device::util::knobs::GRIM_SPARSE_PROBE.get() == Ok("1") {
            static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let max_calls: usize = crate::device::util::knobs::GRIM_SPARSE_PROBE_MAX_CALLS
                .get()
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2000);
            let c = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if c < max_calls {
                if let Some(a_rocm) = a.as_any().downcast_ref::<RocmStorage>() {
                    if a_rocm.dtype().arith == grim_tensor::ArithType::F32 {
                        if let Ok(host) = a_rocm.copy_to_host() {
                            let vals: Vec<f32> = host
                                .chunks_exact(4)
                                .map(|ch| f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
                                .collect();
                            let gmax = vals.iter().fold(0f32, |m, v| m.max(v.abs()));
                            let mut dead = [0usize; 3];
                            let taus = [0.02f32, 0.05, 0.1];
                            let mut total_groups = 0usize;
                            for row in 0..m {
                                for g0 in (0..k).step_by(32) {
                                    let gend = (g0 + 32).min(k);
                                    let g = vals[row * k + g0..row * k + gend]
                                        .iter()
                                        .fold(0f32, |mx, v| mx.max(v.abs()));
                                    total_groups += 1;
                                    for (ti, tau) in taus.iter().enumerate() {
                                        if g < tau * gmax {
                                            dead[ti] += 1;
                                        }
                                    }
                                }
                            }
                            eprintln!(
                                "[sparse-probe] {{\"call\":{c},\"m\":{m},\"n\":{n},\"k\":{k},\"groups\":{total_groups},\"dead02\":{},\"dead05\":{},\"dead10\":{},\"gmax\":{gmax:.4}}}",
                                dead[0], dead[1], dead[2]
                            );
                        }
                    }
                }
            }
        }
        let need_q81 = m * (k / 32) * 36;
        let dot_disabled = matches!(
            std::env::var("GRIM_DOT_GEMV").as_deref(),
            Ok("0" | "false" | "off")
        );
        match &w.dtype().storage {
            DTypeStorage::Native => {
                // Same dispatch eager's Linear uses (fp32-GEMV fast path for
                // n>=2048, rocBLAS below) so both decode paths share one
                // primitive per weight — hc_fn is [24, 14336] and takes
                // rocBLAS on BOTH paths through this route. (GRIM_F32_GEMV=0
                // used to force this leg; it is now the only leg.)
                self.matmul_into(a, w, out)?;
                Ok(Box::new(RocmHandle::new(Some(self.active_stream()))))
            }
            DTypeStorage::KQuant(KQuantScheme::Q80) => {
                if act_q81.bytes < need_q81 {
                    return Err(Error::Backend(format!(
                        "linear_decode_into: act scratch {}B < {need_q81}B",
                        act_q81.bytes
                    )));
                }
                let k_aligned = k - (k % 32);
                // `grim_sdot4` now sign-extends both packed operands, so the
                // dot4 leg is exact for signed Q8_0 codes on every arch.
                //
                // M7.4: the path is the DEVICE'S CONTRACT
                // (`q8_0_path_contract`), not a re-derivation here. The
                // contract is resolved once — the same resolution the IR
                // carries — so the launcher and the ring cannot disagree
                // about which path a Q8_0 projection takes.
                let path = self.q8_0_path_contract(k);
                if path == crate::task_graph::q8_0_path::DOT4_F32ACT && k_aligned >= 32 && m < 8 {
                    let a_rocm = a.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
                        Error::Backend("linear_decode_into: a not RocmStorage".into())
                    })?;
                    self.launch_dot4_q80_f32act_gemv(a_rocm, w, out, m, n, k_aligned)?;
                    Ok(Box::new(RocmHandle::new(Some(self.active_stream()))))
                } else {
                    self.launch_wmma_fused_dequant_q8_0(
                        a.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
                            Error::Backend("linear_decode_into: a not RocmStorage".into())
                        })?,
                        w,
                        out,
                        m,
                        n,
                        k,
                    )?;
                    Ok(Box::new(RocmHandle::new(Some(self.active_stream()))))
                }
            }
            DTypeStorage::KQuant(KQuantScheme::GsqRco3p5) => {
                // CityCrow decode, deliberately a DEDICATE arm rather than a
                // member of the K-quant or-pattern below.
                //
                // That or-pattern ends in `match scheme { ... _ =>
                // launch_dot4_q3k_q81_gemv }`. A 2-bit block format dropped into
                // it would decode GSQRCO bytes with the **Q3_K** kernel -- the
                // same trap the IQ3_S comment further down describes, except
                // worse, because Q3_K's super-blocks are a different size so the
                // result is garbage rather than an error. GSQRCO also has no
                // WMMA leg and no dot4 leg, so its ONLY correct route is u4
                // lanes; keeping it separate makes that structural.
                //
                // No `act_q81` scratch is needed: `launch_w4a4_ostquant_gemv`
                // quantizes activations into its own u4 scratch buffers.
                //
                // Sharing `GRIM_DECODE_W4A4` with the WhiteCrow leg below is
                // deliberate, per the same one-switch discipline the Q6_K leg
                // follows: a capture run and an eager run must not be able to
                // disagree about which GEMV a weight takes. The conversion D2Hs
                // and allocates, so it is not capture-safe and stays opt-in.
                let arch = crate::quantization::gcn_arch(&self.gpu_target);
                crate::quantization::w4a4_ostquant_supported(arch, k).map_err(Error::Backend)?;
                static W4A4_DECODE: OnceLock<bool> = OnceLock::new();
                let w4a4_decode = *W4A4_DECODE.get_or_init(|| {
                    matches!(
                        std::env::var("GRIM_DECODE_W4A4").as_deref(),
                        Ok("1" | "true")
                    )
                });
                if !w4a4_decode {
                    return Err(Error::Backend(
                        "linear_decode_into: GsqRco3p5 has only the CityCrow \
                         u4-lane route, and it is env-gated because the \
                         conversion D2Hs the packed weight (not capture-safe). \
                         Set GRIM_DECODE_W4A4=1, or use the eager path."
                            .into(),
                    ));
                }
                let a_rocm = a.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
                    Error::Backend("linear_decode_into: a not RocmStorage".into())
                })?;
                // Capture-safe as of the rms_norm_into Int8PerChannel fix
                // (layer_elementwise.rs): the replay NaN was the F32 rms
                // kernel reading the packed norm blob, not this route.
                let lanes = self.u4_lane_weights(w, n, k, KQuantScheme::GsqRco3p5)?;
                // Diagnostic (GRIM_DEBUG_TOPLOGITS): when the capture gate is
                // DOWN this call is either an eager step or follows a
                // replay+sync, so a blocking peek at the graph's input and
                // output buffers shows what the replay actually fed and
                // produced. During capture (gate up) the D2H is skipped — a
                // sync mid-capture would invalidate the graph.
                let peek_io =
                    !self.is_capturing() && crate::device::util::knobs::GRIM_DEBUG_TOPLOGITS.is_set();
                if peek_io {
                    let peek = |s: &RocmStorage, tag: &str| {
                        let mut v = [0f32; 4];
                        let p = s.device_ptr.unwrap_or(0) as *mut c_void;
                        let _ = crate::check_hip("gsq-peek", unsafe {
                            crate::hipMemcpy(
                                v.as_mut_ptr() as *mut c_void,
                                p,
                                16,
                                crate::HipMemcpyKind::DeviceToHost,
                            )
                        });
                        eprintln!("[gsq-peek] {tag} ptr={p:p} head={v:?}");
                    };
                    peek(a_rocm, "input");
                }
                self.launch_w4a4_ostquant_gemv(
                    a_rocm,
                    lanes.qweight_rocm()?,
                    lanes.scales_rocm()?,
                    lanes.zeros_rocm()?,
                    out,
                    m,
                    n,
                    k,
                )?;
                if peek_io {
                    let peek = |s: &RocmStorage, tag: &str| {
                        let mut v = [0f32; 4];
                        let p = s.device_ptr.unwrap_or(0) as *mut c_void;
                        let _ = crate::check_hip("gsq-peek", unsafe {
                            crate::hipMemcpy(
                                v.as_mut_ptr() as *mut c_void,
                                p,
                                16,
                                crate::HipMemcpyKind::DeviceToHost,
                            )
                        });
                        eprintln!("[gsq-peek] {tag} ptr={p:p} head={v:?}");
                    };
                    peek(out, "out");
                }
                return Ok(Box::new(RocmHandle::new(Some(self.active_stream()))));
            }
            DTypeStorage::KQuant(KQuantScheme::IQ4NL) => {
                let a_rocm = a.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
                    Error::Backend("linear_decode_into: a not RocmStorage".into())
                })?;
                let dot_disabled = matches!(
                    std::env::var("GRIM_DOT_GEMV").as_deref(),
                    Ok("0" | "false" | "off")
                ) || matches!(
                    crate::device::util::knobs::GRIM_IQ4NL_DOT4.get(),
                    Ok("0" | "false" | "off")
                );
                // IQ4_NL fast dot4 decode: Q8_1 activation dot4 GEMV.
                // Replaces 5.6 ms (dev0) and 11.8 ms (dev1) scalar fused GEMV with ~0.2 ms dot4 GEMV.
                if self.is_dot4_arch && !dot_disabled && k % 32 == 0 {
                    if act_q81.bytes < need_q81 {
                        return Err(Error::Backend(format!(
                            "linear_decode_into: act scratch {}B < {need_q81}B",
                            act_q81.bytes
                        )));
                    }
                    if !q81_ready {
                        self.maybe_quantize_q81_cached(a_rocm, act_q81, m, k)?;
                    }
                    self.launch_dot4_iq4nl_q81_gemv(act_q81, w, out, m, n, k)?;
                } else {
                    self.launch_fused_dequant_gemm_iq4nl(a_rocm, w, out, m, n, k)?;
                }
                Ok(Box::new(RocmHandle::new(Some(self.active_stream()))))
            }
            DTypeStorage::KQuant(
                scheme @ (KQuantScheme::Q4K
                | KQuantScheme::Q5K
                | KQuantScheme::Q6K
                | KQuantScheme::Q2K
                | KQuantScheme::Q3K
                | KQuantScheme::IQ3S
                | KQuantScheme::IQ4XS
                | KQuantScheme::IQ2S
                | KQuantScheme::IQ2XS
                | KQuantScheme::IQ2XXS
                | KQuantScheme::IQ3XXS
                // Swift-1.5 27B GSQ-RCO banks: IQ1_S/IQ1_M ride the same
                // fused-dequant legs (the f32-act inner arms below); without
                // them here the graph path refused mid-capture and every step
                // fell back to eager.
                | KQuantScheme::IQ1S
                | KQuantScheme::IQ1M),
            ) => {
                if act_q81.bytes < need_q81 {
                    return Err(Error::Backend(format!(
                        "linear_decode_into: act scratch {}B < {need_q81}B",
                        act_q81.bytes
                    )));
                }
                let a_s = a.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
                    Error::Backend("linear_decode_into: a not RocmStorage".into())
                })?;
                // EAGER-PARITY (exact mode): eager's `quantized_matmul` skips
                // the Q8_1-activation dot4 leg for these five schemes when
                // `exact_decode_gemv()` is on and takes the WMMA/scalar
                // fused-dequant path instead (mod.rs arms: Q4K blk 256, the
                // rest blk 16). The graph MUST take the same path — a Q8_1
                // activation here is a ~1e-2 relative perturbation that
                // compounds over 64 layers and flips greedy tokens (the Q6_K
                // LM head is the worst case: its output IS the token). This
                // runs BEFORE the u4-lane attempt so exact mode never picks
                // the lossy requant route eager would not take.
                if crate::device::quant::exact_decode_gemv()
                    && matches!(
                        scheme,
                        KQuantScheme::Q4K
                            | KQuantScheme::Q5K
                            | KQuantScheme::Q6K
                            | KQuantScheme::Q2K
                            | KQuantScheme::Q3K
                    )
                {
                    let wave32 = matches!(
                        self.props.wavefront_size,
                        crate::device::handles::WavefrontSize::W32
                    );
                    // Same predicate as eager's `wmma_quant_path_ok`
                    // (`wmma_quant_tile_ok`): inlined so this file does not
                    // need the helper's visibility widened.
                    let wmma_ok = |blk: usize| {
                        m > 0 && wave32 && n % 64 == 0 && k % blk == 0 && self.is_rdna34
                    };
                    let launched = match scheme {
                        KQuantScheme::Q4K => {
                            if crate::device::util::knobs::GRIM_DEBUG_TOPLOGITS.is_set() {
                                eprintln!(
                                    "[q4k-gemv] A={:p} W={:p} C={:p} m={m} n={n} k={k} capturing={}",
                                    a_s.device_ptr.unwrap_or(0) as *mut c_void,
                                    w.device_ptr.unwrap_or(0) as *mut c_void,
                                    out.device_ptr.unwrap_or(0) as *mut c_void,
                                    self.is_capturing(),
                                );
                            }
                            if wmma_ok(256) {
                                self.launch_wmma_fused_dequant_q4k(a_s, w, out, m, n, k)?;
                            } else {
                                self.launch_fused_dequant_gemm_q4k(a_s, w, out, m, n, k)?;
                            }
                            true
                        }
                        KQuantScheme::Q5K => {
                            if wmma_ok(16) {
                                self.launch_wmma_fused_dequant_q5k(a_s, w, out, m, n, k)?;
                            } else {
                                self.launch_fused_dequant_gemm_q5k(a_s, w, out, m, n, k)?;
                            }
                            true
                        }
                        KQuantScheme::Q6K => {
                            if wmma_ok(16) {
                                self.launch_wmma_fused_dequant_q6k(a_s, w, out, m, n, k)?;
                            } else {
                                self.launch_fused_dequant_gemm_q6k(a_s, w, out, m, n, k)?;
                            }
                            true
                        }
                        KQuantScheme::Q2K => {
                            if wmma_ok(16) {
                                self.launch_wmma_fused_dequant_q2k(a_s, w, out, m, n, k)?;
                            } else {
                                self.launch_fused_dequant_gemm_q2k(a_s, w, out, m, n, k)?;
                            }
                            true
                        }
                        KQuantScheme::Q3K => {
                            if wmma_ok(16) {
                                self.launch_wmma_fused_dequant_q3k(a_s, w, out, m, n, k)?;
                            } else {
                                self.launch_fused_dequant_gemm_q3k(a_s, w, out, m, n, k)?;
                            }
                            true
                        }
                        _ => false,
                    };
                    if launched {
                        return Ok(Box::new(RocmHandle::new(Some(self.active_stream()))));
                    }
                }
                if !(self.is_dot4_arch && !dot_disabled && k % 256 == 0) {
                    // No dot4 GEMV on this arch (or k not 256-aligned): the
                    // WMMA fused-dequant leg is the capture-safe fallback.
                    // These kernels read `A` as `const float*`, so pass `a_s`
                    // directly (never `act_q81`, which is packed Q8_1 bytes).
                    match scheme {
                        KQuantScheme::Q4K => {
                            self.launch_wmma_fused_dequant_q4k(a_s, w, out, m, n, k)?;
                        }
                        KQuantScheme::Q5K => {
                            self.launch_wmma_fused_dequant_q5k(a_s, w, out, m, n, k)?;
                        }
                        KQuantScheme::Q6K => {
                            self.launch_wmma_fused_dequant_q6k(a_s, w, out, m, n, k)?;
                        }
                        KQuantScheme::Q3K => {
                            self.launch_wmma_fused_dequant_q3k(a_s, w, out, m, n, k)?;
                        }
                        KQuantScheme::Q2K => {
                            self.launch_wmma_fused_dequant_q2k(a_s, w, out, m, n, k)?;
                        }
                        KQuantScheme::IQ3S => {
                            self.launch_wmma_fused_dequant_iq3s(a_s, w, out, m, n, k)?;
                        }
                        KQuantScheme::IQ4NL => {
                            self.launch_wmma_fused_dequant_iq4nl(a_s, w, out, m, n, k)?;
                        }
                        KQuantScheme::IQ4XS => {
                            self.launch_wmma_fused_dequant_iq4xs(a_s, w, out, m, n, k)?;
                        }
                        KQuantScheme::IQ2S => {
                            self.launch_wmma_fused_dequant_iq2s(a_s, w, out, m, n, k)?;
                        }
                        KQuantScheme::IQ2XS => {
                            self.launch_wmma_fused_dequant_iq2xs(a_s, w, out, m, n, k)?;
                        }
                        KQuantScheme::IQ2XXS => {
                            self.launch_wmma_fused_dequant_iq2xxs(a_s, w, out, m, n, k)?;
                        }
                        KQuantScheme::IQ3XXS => {
                            self.launch_wmma_fused_dequant_iq3xxs(a_s, w, out, m, n, k)?;
                        }
                        other => {
                            return Err(Error::Backend(format!(
                                "linear_decode_into: no WMMA leg for K-quant {other:?}"
                            )));
                        }
                    }
                    return Ok(Box::new(RocmHandle::new(Some(self.active_stream()))));
                }
                // DECODE FAST PATH: a Q4_K/Q5_K/Q6_K weight is requantized
                // once, per tensor, to the WhiteCrow u4 group-128 layout and
                // decode rides the native v_dot8 GEMV. Probe-measured 435 GB/s
                // vs 23 GB/s for the q4k dot4 kernel (tests/dot4_gemv_floor_probe.rs).
                //
                // W4A4 u4-lane decode is NOT the default kernel (opt-in only via GRIM_DECODE_W4A4=1).
                // Native dot4 / 4row_u4 (Q8_1 activations) is promoted as the primary default route
                // below: faster on cold DRAM (529–593 GB/s on gfx12), higher precision, and saves
                // ~2.5 GiB of VRAM by skipping u4_lane_weights prewarm.
                if crate::device::quant::decode_w4a4_enabled()
                    && matches!(
                        scheme,
                        KQuantScheme::Q4K | KQuantScheme::Q5K | KQuantScheme::Q6K
                    )
                {
                    if let Some(stream) =
                        self.try_u4_lane_decode_prequant(a_s, w, out, m, n, k, *scheme, u4_ready)?
                    {
                        return Ok(Box::new(RocmHandle::new(Some(stream))));
                    }
                }
                // Exact leg: dequantize the weight inline and keep the
                // activation in F32. Shares its switch with eager's
                // `quantized_matmul` so the two decode paths cannot pick
                // different GEMVs - see `exact_decode_gemv`.
                if crate::device::quant::exact_decode_gemv() {
                    match scheme {
                        KQuantScheme::Q4K => {
                            if crate::device::util::knobs::GRIM_DEBUG_TOPLOGITS.is_set() {
                                eprintln!(
                                    "[q4k-gemv] A={:p} W={:p} C={:p} m={m} n={n} k={k} capturing={}",
                                    a_s.device_ptr.unwrap_or(0) as *mut c_void,
                                    w.device_ptr.unwrap_or(0) as *mut c_void,
                                    out.device_ptr.unwrap_or(0) as *mut c_void,
                                    self.is_capturing(),
                                );
                                if self.is_capturing() && n > 65536 {
                                    // Register the CAPTURED A of the vocab-scale
                                    // GEMV (the LM head) for the post-replay scan.
                                    *CAPTURED_HEAD_GEMV_A
                                        .get_or_init(|| std::sync::Mutex::new(None))
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner()) =
                                        Some(a_s.device_ptr.unwrap_or(0) as usize);
                                }
                            }
                            self.launch_fused_dequant_gemm_q4k(a_s, w, out, m, n, k)?;
                            return Ok(Box::new(RocmHandle::new(Some(self.active_stream()))));
                        }
                        _ => {}
                    }
                }
                let needs_q81 = match scheme {
                    KQuantScheme::IQ1S
                    | KQuantScheme::IQ1M => false,
                    KQuantScheme::IQ2S => {
                        let dot_disabled = matches!(
                            std::env::var("GRIM_DOT_GEMV").as_deref(),
                            Ok("0" | "false" | "off")
                        ) || matches!(
                            crate::device::util::knobs::GRIM_IQ2S_DOT4.get(),
                            Ok("0" | "false" | "off")
                        );
                        self.is_dot4_arch && !dot_disabled && k % 256 == 0
                    }
                    KQuantScheme::IQ2XS => {
                        let dot_disabled = matches!(
                            std::env::var("GRIM_DOT_GEMV").as_deref(),
                            Ok("0" | "false" | "off")
                        ) || matches!(
                            crate::device::util::knobs::GRIM_IQ2XS_DOT4.get(),
                            Ok("0" | "false" | "off")
                        );
                        self.is_dot4_arch && !dot_disabled && k % 256 == 0
                    }
                    KQuantScheme::IQ2XXS => {
                        let dot_disabled = matches!(
                            std::env::var("GRIM_DOT_GEMV").as_deref(),
                            Ok("0" | "false" | "off")
                        ) || matches!(
                            crate::device::util::knobs::GRIM_IQ2XXS_DOT4.get(),
                            Ok("0" | "false" | "off")
                        );
                        self.is_dot4_arch && !dot_disabled && k % 256 == 0
                    }
                    KQuantScheme::IQ3XXS => {
                        let dot_disabled = matches!(
                            std::env::var("GRIM_DOT_GEMV").as_deref(),
                            Ok("0" | "false" | "off")
                        ) || matches!(
                            crate::device::util::knobs::GRIM_IQ3XXS_DOT4.get(),
                            Ok("0" | "false" | "off")
                        );
                        self.is_dot4_arch && !dot_disabled && k % 256 == 0
                    }
                    KQuantScheme::IQ3S => {
                        let dot_disabled = matches!(
                            std::env::var("GRIM_DOT_GEMV").as_deref(),
                            Ok("0" | "false" | "off")
                        ) || matches!(
                            crate::device::util::knobs::GRIM_IQ3S_DOT4.get(),
                            Ok("0" | "false" | "off")
                        );
                        self.is_dot4_arch && !dot_disabled && k % 256 == 0
                    }
                    KQuantScheme::Q6K => {
                        let head_q81 = matches!(
                            crate::device::util::knobs::GRIM_Q6K_HEAD_Q81.get(),
                            Ok("1" | "true" | "on")
                        );
                        (!matches!(
                            crate::device::util::knobs::GRIM_Q6K_DOT4.get(),
                            Ok("0" | "false" | "off")
                        ) && crate::device::quant::kquant_dot4_ok_for(n))
                            || (head_q81 && m == 1 && k % 256 == 0)
                    }
                    KQuantScheme::IQ4XS => {
                        let dot_disabled = matches!(
                            std::env::var("GRIM_DOT_GEMV").as_deref(),
                            Ok("0" | "false" | "off")
                        ) || matches!(
                            crate::device::util::knobs::GRIM_IQ4XS_DOT4.get(),
                            Ok("0" | "false" | "off")
                        );
                        self.is_dot4_arch && !dot_disabled && k % 256 == 0
                    }
                    _ => true,
                };
                if needs_q81 && !q81_ready {
                    self.maybe_quantize_q81_cached(a_s, act_q81, m, k)?;
                }
                match scheme {
                    KQuantScheme::Q4K => self.launch_dot4_q4k_q81_gemv(act_q81, w, out, m, n, k)?,
                    KQuantScheme::Q5K => self.launch_dot4_q5k_q81_gemv(act_q81, w, out, m, n, k)?,
                    // M7.2e: the Q6_K dot4 leg is ON by default — the
                    // "not bit-exact at production shapes" reason it was off
                    // is refuted by measurement on the REAL 27B tensors (see
                    // the sibling dispatch in device/quant/mod.rs for the
                    // numbers: the Q6_K dot4 kernel's own error is 9.6e-8
                    // rms-rel against the host dequant with the same q8_1
                    // codes, i.e. it is the only numerically exact K-quant
                    // dot4 kernel, and the 3.2e-3 that was cited is the
                    // Q8_1 activation quantization that the Q4_K and Q5_K
                    // legs already carry by default).
                    //
                    // Two sites, one switch (GRIM_Q6K_DOT4=0 opts out), so a
                    // capture run and an eager run cannot disagree about
                    // which Q6_K path is trusted.
                    KQuantScheme::Q6K => {
                        if !matches!(
                            crate::device::util::knobs::GRIM_Q6K_DOT4.get(),
                            Ok("0" | "false" | "off")
                        ) {
                            if crate::device::quant::kquant_dot4_ok_for(n) {
                                self.launch_dot4_q6k_q81_gemv(act_q81, w, out, m, n, k)?
                            } else {
                                // LM head: A/B the existing WMMA fused-dequant
                                // kernel against the scalar-float f32act GEMV
                                // (2026-12-08). Same switch at both head sites
                                // (here and device/quant/mod.rs) so capture and
                                // eager cannot disagree.
                                let head_wmma = matches!(
                                    crate::device::util::knobs::GRIM_Q6K_HEAD_WMMA.get(),
                                    Ok("1" | "true" | "on")
                                );
                                let head_q81 = matches!(
                                    crate::device::util::knobs::GRIM_Q6K_HEAD_Q81.get(),
                                    Ok("1" | "true" | "on")
                                );
                                if head_q81 && m == 1 && k % 256 == 0 {
                                    self.launch_dot4_q6k_q81_gemv(act_q81, w, out, m, n, k)?
                                } else if head_wmma && m == 1 && n % 64 == 0 && k % 64 == 0 {
                                    self.launch_wmma_fused_dequant_q6k(a_s, w, out, m, n, k)?
                                } else {
                                    self.launch_dot4_q6k_f32act_gemv_for_ab(a_s, w, out, m, n, k)?
                                }
                            }
                        } else {
                            self.launch_fused_dequant_gemm_q6k(a_s, w, out, m, n, k)?
                        }
                    }
                    KQuantScheme::Q2K => self.launch_dot4_q2k_q81_gemv(act_q81, w, out, m, n, k)?,
                    // IQ3_S dot4 GEMV decode:
                    KQuantScheme::IQ3S => {
                        let dot_disabled = matches!(
                            std::env::var("GRIM_DOT_GEMV").as_deref(),
                            Ok("0" | "false" | "off")
                        ) || matches!(
                            crate::device::util::knobs::GRIM_IQ3S_DOT4.get(),
                            Ok("0" | "false" | "off")
                        );
                        if self.is_dot4_arch && !dot_disabled && k % 256 == 0 {
                            self.launch_dot4_iq3s_q81_gemv(act_q81, w, out, m, n, k)?
                        } else {
                            self.launch_fused_dequant_gemm_iq3s(a_s, w, out, m, n, k)?
                        }
                    }
                    // IQ1_S/IQ1_M/IQ2 family: the scalar fused-dequant GEMMs
                    // (ported from llama.cpp dequantize_row_iq1_s/iq1_m,
                    // ggml-quants.c:2650/2675; IQ1S/M must NEVER ride the
                    // Q3_K/Q2S catch-all — the aliased layouts read past the
                    // allocation). Same f32-act leg as IQ3_S: no act_q81, no
                    // allocation, capture-safe. The Swift-1.5 27B's GSQ-RCO
                    // banks decode through these on the graph path.
                    KQuantScheme::IQ1S => {
                        self.launch_fused_dequant_gemm_iq1s(a_s, w, out, m, n, k)?
                    }
                    KQuantScheme::IQ1M => {
                        self.launch_fused_dequant_gemm_iq1m(a_s, w, out, m, n, k)?
                    }
                    KQuantScheme::IQ2S => {
                        let dot_disabled = matches!(
                            std::env::var("GRIM_DOT_GEMV").as_deref(),
                            Ok("0" | "false" | "off")
                        ) || matches!(
                            crate::device::util::knobs::GRIM_IQ2S_DOT4.get(),
                            Ok("0" | "false" | "off")
                        );
                        if self.is_dot4_arch && !dot_disabled && k % 256 == 0 {
                            self.launch_dot4_iq2s_q81_gemv(act_q81, w, out, m, n, k)?
                        } else {
                            self.launch_fused_dequant_gemm_iq2s(a_s, w, out, m, n, k)?
                        }
                    }
                    KQuantScheme::IQ2XS => {
                        let dot_disabled = matches!(
                            std::env::var("GRIM_DOT_GEMV").as_deref(),
                            Ok("0" | "false" | "off")
                        ) || matches!(
                            crate::device::util::knobs::GRIM_IQ2XS_DOT4.get(),
                            Ok("0" | "false" | "off")
                        );
                        if self.is_dot4_arch && !dot_disabled && k % 256 == 0 {
                            self.launch_dot4_iq2xs_q81_gemv(act_q81, w, out, m, n, k)?
                        } else {
                            self.launch_fused_dequant_gemm_iq2xs(a_s, w, out, m, n, k)?
                        }
                    }
                    KQuantScheme::IQ2XXS => {
                        let dot_disabled = matches!(
                            std::env::var("GRIM_DOT_GEMV").as_deref(),
                            Ok("0" | "false" | "off")
                        ) || matches!(
                            crate::device::util::knobs::GRIM_IQ2XXS_DOT4.get(),
                            Ok("0" | "false" | "off")
                        );
                        if self.is_dot4_arch && !dot_disabled && k % 256 == 0 {
                            self.launch_dot4_iq2xxs_q81_gemv(act_q81, w, out, m, n, k)?
                        } else {
                            self.launch_fused_dequant_gemm_iq2xxs(a_s, w, out, m, n, k)?
                        }
                    }
                    KQuantScheme::IQ3XXS => {
                        let dot_disabled = matches!(
                            std::env::var("GRIM_DOT_GEMV").as_deref(),
                            Ok("0" | "false" | "off")
                        ) || matches!(
                            crate::device::util::knobs::GRIM_IQ3XXS_DOT4.get(),
                            Ok("0" | "false" | "off")
                        );
                        if self.is_dot4_arch && !dot_disabled && k % 256 == 0 {
                            self.launch_dot4_iq3xxs_q81_gemv(act_q81, w, out, m, n, k)?
                        } else {
                            self.launch_fused_dequant_gemm_iq3xxs(a_s, w, out, m, n, k)?
                        }
                    }
                    // IQ4_XS fast dot4 decode: sub-block-per-lane v2 kernel with 4-column
                    // load batching and pure VALU byte permute LUT.
                    KQuantScheme::IQ4XS => {
                        let dot_disabled = matches!(
                            std::env::var("GRIM_DOT_GEMV").as_deref(),
                            Ok("0" | "false" | "off")
                        ) || matches!(
                            crate::device::util::knobs::GRIM_IQ4XS_DOT4.get(),
                            Ok("0" | "false" | "off")
                        );
                        if self.is_dot4_arch && !dot_disabled && k % 256 == 0 {
                            self.launch_dot4_iq4xs_q81_gemv(act_q81, w, out, m, n, k)?
                        } else {
                            self.launch_fused_dequant_gemm_iq4xs(a_s, w, out, m, n, k)?
                        }
                    }
                    _ => self.launch_dot4_q3k_q81_gemv(act_q81, w, out, m, n, k)?,
                };
                Ok(Box::new(RocmHandle::new(Some(self.active_stream()))))
            }
            // WhiteRaven blocked FP8 (16x16-blocked E4M3 B). The EAGER leg
            // only: it quantizes A through the host (D2H readback plus an
            // allocation), which is correct but not fast and is exactly what a
            // HIP graph capture cannot contain. Graph decode must call
            // `linear_decode_blocked_into` instead, which quantizes A on device
            // into caller-owned scratch. Refusing under capture rather than
            // silently doing it keeps the failure at the call site instead of
            // as a poisoned graph.
            DTypeStorage::FloatPack(grim_tensor::FloatPackScheme::Fp8Blocked16) => {
                if crate::decode_graph_buffers::capture_fp8_pad_scratch().is_some() {
                    return Err(Error::Backend(
                        "linear_decode_into: WhiteRaven blocked weight reached the eager leg \
                         during graph capture; use linear_decode_blocked_into (host act \
                         quantization allocates and syncs, which poisons capture)"
                            .into(),
                    ));
                }
                let a_s = a.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
                    Error::Backend("linear_decode_into: a not RocmStorage".into())
                })?;
                if k % 16 != 0 || n % 16 != 0 {
                    return Err(Error::Backend(format!(
                        "WhiteRaven blocked requires k % 16 == 0 and n % 16 == 0; got k={k} n={n}"
                    )));
                }
                // Either f32 acts (quantize here) or u8 codes (pad rows only).
                let a_rows = m.div_ceil(16) * 16;
                let mut padded = vec![0u8; a_rows * k];
                if a.dtype().arith == ArithType::U8 {
                    let raw = a_s
                        .copy_to_host()
                        .map_err(|e| Error::Backend(format!("WhiteRaven act readback: {e}")))?;
                    if raw.len() < m * k {
                        return Err(Error::Backend(format!(
                            "WhiteRaven u8 act needs {0} codes, got {1}",
                            m * k,
                            raw.len()
                        )));
                    }
                    for r in 0..m {
                        padded[r * k..(r + 1) * k].copy_from_slice(&raw[r * k..(r + 1) * k]);
                    }
                } else {
                    let raw = a
                        .to_cpu_vec_f32()
                        .map_err(|e| Error::Backend(format!("WhiteRaven act readback: {e}")))?;
                    if raw.len() < m * k {
                        return Err(Error::Backend(format!(
                            "WhiteRaven act needs {0} values, got {1}",
                            m * k,
                            raw.len()
                        )));
                    }
                    for (i, v) in raw.iter().take(m * k).enumerate() {
                        padded[i] = grim_quant::f32_to_fp8_e4m3(*v);
                    }
                }
                let converted = RocmStorage::copy_from_host_raw_bytes(
                    &padded,
                    &Shape::new(vec![a_rows, k]),
                    DType {
                        arith: ArithType::U8,
                        storage: DTypeStorage::Native,
                    },
                    &self.allocator,
                    self.ordinal,
                )?;
                self.launch_wmma_gemm_fp8_e4m3_blocked(&converted, w, out, m, n, k)?;
                Ok(Box::new(RocmHandle::new(Some(self.active_stream()))))
            }
            // Marlin-style W4A4OstQuant resident blob (convert-on-load):
            // quantize the activation to u4 group-128 scratch and run the
            // blob GEMV. Capture-safe: the scratch buffers are device fields
            // grown during the EAGER warmup walks that precede capture —
            // with them sized, need_alloc is false inside the bracket and
            // nothing allocates. First-ever use must be eager (the warmup
            // walks guarantee it); a cold capture would fail loud on the
            // alloc, not silently.
            //
            // The blob is LENGTH-PREFIXED (`[u64 qw_len][qweight][u64 sc_len]
            // [scales][u64 zr_len][zeros]`), so the kernel must be fed the
            // segment pointers, not the blob base: `launch_w4a4_ostquant_gemv_blob`
            // owns that offset math (`ostquant_segment_offsets`) and the full
            // 10-argument v5 signature. The previous hand-rolled launch here
            // passed 8 arguments (B_scales/B_zeros missing) and the blob base
            // as B_qweight, which is the GSQ-RCO-3.5 M=1 SIGSEGV.
            DTypeStorage::W4A4OstQuant(cfg) => {
                // Arch first, then K: on an unsupported card the GPU is the
                // problem, and a "K must be divisible by 128" message would
                // mislead. Same gate the eager quantized_matmul arm uses.
                crate::quantization::w4a4_ostquant_supported(
                    crate::quantization::gcn_arch(&self.gpu_target),
                    k,
                )
                .map_err(Error::Backend)?;
                // `grim_dot8_w4a4_gemv_v5` hardcodes the activation group
                // width at 128 (`n_groups = K / 128`, kernels/dot_gemv.rs),
                // while the scratch and blob offsets are laid out per
                // `cfg.group_size`. Only 128 makes the two agree.
                if cfg.group_size != 128 {
                    return Err(Error::Backend(format!(
                        "linear_decode_into: w4a4 ostquant requires group_size 128, got {}",
                        cfg.group_size
                    )));
                }
                let a_rocm = a
                    .as_any()
                    .downcast_ref::<RocmStorage>()
                    .ok_or_else(|| Error::Backend("linear_decode_into: act not RocmStorage".into()))?;
                self.launch_w4a4_ostquant_gemv_blob(
                    a_rocm,
                    w,
                    out,
                    m,
                    n,
                    k,
                    cfg.group_size,
                )?;
                Ok(Box::new(RocmHandle::new(Some(self.active_stream()))))
            }
            DTypeStorage::KQuant(KQuantScheme::Q2_0) => {
                // Upstream GGUF Q2_0 (tag 42) x Q8_0 GEMV - the same kernel
                // eager's quantized_matmul arm serves (device/quant/mod.rs).
                // wave32 is required, not an optimisation: the kernel lives in
                // dot_gemv.rs's RDNA arch guard and is never compiled on CDNA
                // (wave64), where the launch would die at module lookup.
                // ONE Q2_0 block (64 weights) pairs with TWO Q8_0 blocks, so
                // K must be 64-aligned.
                let wave32 = matches!(
                    self.props.wavefront_size,
                    crate::device::handles::WavefrontSize::W32
                );
                let a_rocm = a
                    .as_any()
                    .downcast_ref::<RocmStorage>()
                    .ok_or_else(|| Error::Backend("linear_decode_into: a not RocmStorage".into()))?;
                if !wave32 || k % 64 != 0 || Self::is_fp16_activation(a_rocm) {
                    return Err(Error::Unimplemented(format!(
                        "linear_decode_into: q2_0 requires wave32 + 64-aligned K + non-fp16 activation (wave32={wave32}, k={k})"
                    )));
                }
                // Dedicated Q8_0 scratch, NEVER the shared Q8_1 `act_q81`
                // (see `with_q80_scratch`): the Q2_0 kernel reads Q8_0 blocks.
                self.with_q80_scratch(a_rocm, m, k, |act_q80| {
                    self.launch_dot4_q2_0_q80_gemv(act_q80, w, out, m, n, k)
                })?;
                Ok(Box::new(RocmHandle::new(Some(self.active_stream()))))
            }
            DTypeStorage::Block(grim_tensor::dtype::BlockDtype::Pq2_0) => {
                // Prism PQ2_0 (tag 142): quantize activation to q8_0 on device,
                // then the dedicated wave32 GEMV. Mirrors the quantized_matmul
                // Block(Pq2_0) arm.
                let wave32 = matches!(
                    self.props.wavefront_size,
                    crate::device::handles::WavefrontSize::W32
                );
                if !wave32 || k % 128 != 0 {
                    return Err(Error::Unimplemented(format!(
                        "linear_decode_into: pq2_0 requires wave32 + 128-aligned K (wave32={wave32}, k={k})"
                    )));
                }
                let a_rocm = a
                    .as_any()
                    .downcast_ref::<RocmStorage>()
                    .ok_or_else(|| Error::Backend("linear_decode_into: a not RocmStorage".into()))?;
                // Parity mode (GRIM_PQ2_F32ACT=1): skip the q8_0 activation
                // quantize and run the f32-act GEMV twin. The act quantize is
                // the last per-GEMV numeric error on this path (~1e-3 rel);
                // it compounds across layers x steps until near-tie logits
                // reorder (Gate D t18 flip). Slower by design: 4x activation
                // bytes through the dot4 kernel.
                if matches!(
                    crate::device::util::knobs::GRIM_PQ2_F32ACT.get(),
                    Ok("1" | "true" | "on")
                ) {
                    if a_rocm.dtype().arith != grim_tensor::ArithType::F32 {
                        return Err(Error::Backend(
                            "linear_decode_into: GRIM_PQ2_F32ACT requires f32 activation".into(),
                        ));
                    }
                    self.launch_dot4_pq2_0_f32act_gemv(a_rocm, w, out, m, n, k)?;
                    return Ok(Box::new(RocmHandle::new(Some(self.active_stream()))));
                }
                // Dedicated Q8_0 scratch, NEVER the shared Q8_1 `act_q81`
                // (see `with_q80_scratch`). The previous code wrote Q8_0
                // bytes into act_q81 while `linear_decode_quant_kind`
                // reported `(false, false)`, so a sibling that still saw
                // `q81_ready = true` consumed Q8_0 bytes as Q8_1.
                self.with_q80_scratch(a_rocm, m, k, |act_q80| {
                    self.launch_dot4_pq2_0_q80_gemv(act_q80, w, out, m, n, k)
                })?;
                Ok(Box::new(RocmHandle::new(Some(self.active_stream()))))
            }
            _ => Err(Error::Unimplemented(format!(
                "linear_decode_into: unsupported weight dtype for graph decode: {:?}",
                w.dtype()
            ))),
        }
    }

    /// Public hook for the engine layer to tag the lm_head / logit-projection GEMM, so the dispatch layer classifies it as `ShapeClass::TLOLog` (op-identity) and selects the distinct wide-N tile regardless of M.
    /// This is the jit-mgpu.md §4.2 dispatch-layer tag.
    pub fn matmul_lm_head(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.matmul_op(a, b, out_shape, crate::autotune::GemmOp::LmHead)
    }

    /// Per-ordinal [`HardwareSpec`] cache. `hardware_spec()` probes HIP
    /// (wavefront, LDS, CU count, P2P), so the tile picker must not pay that
    /// cost on every quantized GEMM dispatch.
    fn cached_hardware_spec(&self) -> HardwareSpec {
        static SPECS: OnceLock<std::sync::Mutex<HashMap<usize, HardwareSpec>>> = OnceLock::new();
        let specs = SPECS.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
        let mut guard = specs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(spec) = guard.get(&self.ordinal) {
            return spec.clone();
        }
        let spec = self.hardware_spec();
        guard.insert(self.ordinal, spec.clone());
        spec
    }
}

/// Type tag for the K-quant schemes whose scales live on 256-weight
/// super-blocks. Other schemes keep the pre-existing tile geometry.
fn kquant_superblock_tag(storage: &DTypeStorage) -> Option<&'static str> {
    match storage {
        DTypeStorage::KQuant(grim_tensor::KQuantScheme::Q2K) => Some("q2_k"),
        DTypeStorage::KQuant(grim_tensor::KQuantScheme::Q3K) => Some("q3_k"),
        DTypeStorage::KQuant(grim_tensor::KQuantScheme::Q4K) => Some("q4_k"),
        DTypeStorage::KQuant(grim_tensor::KQuantScheme::Q5K) => Some("q5_k"),
        DTypeStorage::KQuant(grim_tensor::KQuantScheme::Q6K) => Some("q6_k"),
        _ => None,
    }
}

/// Stream-K is opt-in: the schedule adds a fixup launch that only pays when
/// the tile grid underfills the device, and the measured short-prompt arms do
/// not beat split-K (see the Task 10 measurement in the plan).
fn streamk_enabled() -> bool {
    matches!(
        std::env::var("GRIM_STREAMK").as_deref(),
        Ok("1" | "true" | "on")
    )
}

/// Synthetic route name for a GEMM dispatched to the vendor BLASLt library
/// rather than to a named HIP compute kernel.
///
/// Recorded so a journey test can assert the kernel under test actually ran.
/// Without it a silent fallback to cuBLASLt would be invisible: the per-device
/// total launch counter would still have moved, so "my kernel ran" could not be
/// distinguished from "something ran".
pub const BLASLT_ROUTE: &str = "blaslt_external";

/// One q4k weight tensor requantized to the WhiteCrow u4 group-128 layout.
/// The three storages must outlive every decode launch that reads them, so
/// they live in the per-device conversion cache for the process lifetime.
pub struct WhiteCrowDecodedWeights {
    pub qweight: Box<dyn grim_tensor::backend::BackendStorage>,
    pub scales: Box<dyn grim_tensor::backend::BackendStorage>,
    pub zeros: Box<dyn grim_tensor::backend::BackendStorage>,
}

/// Which u4-lane converter produced a cached triple.
///
/// Two converters emit **different bytes for the same input weight**: the
/// WhiteCrow requant is a 16-level affine `[min, max]` encode with a per-group
/// derived zero, while CityCrow is a 4-level symmetric `absmax` encode whose
/// `zeros` is the offset-binary codebook bias. So a cache entry from one must
/// never be served to the other — a stale or aliased entry does not error, it
/// returns a finite, plausible, wrong model.
///
/// Two independent guards, because either alone is a single point of failure:
/// a distinct `magic` verified on read (and written into the header), and a
/// distinct file extension so a `.wc` file is never even opened by a `.cc`
/// lookup. The encoder version rides in the key hash as well, so bumping a
/// converter retires its own entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct U4LaneConverter {
    pub(crate) magic: u32,
    pub(crate) ext: &'static str,
    pub(crate) encoder_version: u32,
}

impl U4LaneConverter {
    /// `dequant -> quant_ostquant_w4_group128`, for the 4/6/8-bit K-quants.
    const WHITECROW: Self = Self {
        magic: 0x57_43_00_01,
        ext: "wc",
        encoder_version: grim_quant::OSTQUANT_ENCODER_VERSION,
    };

    /// `citycrow::repack_to_u4_lanes`, for GSQ-RCO's own 2-bit codebook.
    const CITYCROW: Self = Self {
        magic: 0x43_43_00_01,
        ext: "cc",
        encoder_version: grim_quant::citycrow::CITYCROW_ENCODER_VERSION,
    };

    /// `f32_to_fp8_e4m3` + `block_fp8_16x16`, the WhiteRaven MoE arm's requant.
    const WHITERAVEN: Self = Self {
        magic: 0x57_52_00_01,
        ext: "wrv",
        encoder_version: grim_quant::FP8_BLOCK16_ENCODER_VERSION,
    };

    /// `quant_forest_per_channel`, the ForestRaven MoE arm's requant.
    const FORESTRAVEN: Self = Self {
        magic: 0x46_52_00_01,
        ext: "frv",
        encoder_version: 1,
    };
}

/// Fixed-size header ahead of the three segments: magic, encoder version, n, k,
/// then the three segment lengths. Seven u32 = 28 bytes.
pub(crate) const U4_LANE_CACHE_HEADER: usize = 28;

/// Cache directory for converted u4-lane triples (`GRIM_OSTQUANT_CACHE_DIR`,
/// else `$XDG_CACHE_HOME`/`$HOME`/`.cache`/grim/ostquant). `None` when no home
/// is discoverable, which disables the on-disk cache rather than guessing.
fn u4_lane_cache_dir() -> Option<std::path::PathBuf> {
    crate::device::util::knobs::GRIM_OSTQUANT_CACHE_DIR
        .get()
        .ok()
        .map(std::path::PathBuf::from)
        .or_else(|| {
            let base = std::env::var("XDG_CACHE_HOME")
                .ok()
                .map(std::path::PathBuf::from)
                .or_else(|| {
                    std::env::var("HOME")
                        .ok()
                        .map(|h| std::path::PathBuf::from(h).join(".cache"))
                })?;
            Some(base.join("grim").join("ostquant"))
        })
}

/// Whether the on-disk conversion cache is enabled. `GRIM_OSTQUANT_CACHE` in
/// {0, false, off} turns it off; anything else (including unset) leaves it on.
pub(crate) fn u4_lane_cache_enabled_for(raw: Option<&str>) -> bool {
    !matches!(raw, Some("0" | "false" | "off"))
}

/// Read [`u4_lane_cache_enabled_for`] from the environment.
///
/// The policy is split out above so it can be tested as a pure function of the
/// raw value. Testing it through the environment would mean mutating
/// process-global state from a test, which races every other test in the binary
/// that reads the same variable.
fn u4_lane_cache_enabled() -> bool {
    u4_lane_cache_enabled_for(crate::device::util::knobs::GRIM_OSTQUANT_CACHE.get().ok())
}

/// Key mixing the source bytes, the geometry, the scheme, and the converter's
/// own identity.
///
/// The pack of `(n, k)` and the scheme are mixed in because the same bytes read
/// at a different geometry produce a different triple, and because two schemes
/// can share a block size while meaning different things.
///
/// Pure: it reads no environment, so the caller decides whether to ask for a key
/// at all and tests need no global state.
pub(crate) fn u4_lane_cache_key(
    packed: &[u8],
    n: usize,
    k: usize,
    scheme: grim_tensor::KQuantScheme,
    converter: U4LaneConverter,
) -> u64 {
    u4_lane_cache_key_from_hash(seahash::hash(packed), n, k, scheme, converter)
}

/// The mixing half of [`u4_lane_cache_key`], taking the source-bytes hash as
/// an input.
///
/// Split out so a weight whose bytes were hashed at UPLOAD time (when they are
/// already on the host, for free) can be keyed without a device-to-host copy.
/// The mixing is identical, so the on-disk entries stay valid.
pub(crate) fn u4_lane_cache_key_from_hash(
    mut h: u64,
    n: usize,
    k: usize,
    scheme: grim_tensor::KQuantScheme,
    converter: U4LaneConverter,
) -> u64 {
    h ^= (n as u64) << 1;
    h ^= (k as u64) << 17;
    h ^= (scheme as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (converter.encoder_version as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    // The magic rides in the hash too, not only in the header. Both encoders
    // are at version 1, so the version term alone cannot separate them and a
    // future extension-unification would then be caught by nothing but the
    // header check. Folding it in makes this the third independent guard.
    //
    // Cost: the existing `.wc` cache entries were written without this term, so
    // the first run after this change misses them and reconverts once. A
    // load-time cost, no correctness impact.
    h ^ (converter.magic as u64).wrapping_mul(0xA076_1D64_78BD_642F)
}

/// Hash of a packed weight's SOURCE bytes, registered when the bytes are still
/// on the host (during upload).
///
/// The lane cache is keyed by a hash of the packed bytes, and the conversion
/// runs on the DECODE path where those bytes are only on the device — so the
/// key used to cost a full device-to-host copy of every weight (measured
/// 0.98 s) plus hashing them (1.5 s) on the first decode step. Uploading is
/// the one moment the bytes are already in host memory, so the hash is taken
/// there and remembered against the device allocation.
///
/// Keyed by `(device pointer, byte length)`: two live allocations cannot share
/// both, and the entry is only ever consulted for a weight this process
/// uploaded.
/// The registry itself. ONE map for both functions: declaring the `OnceLock`
/// inside each of them gave register and lookup separate maps, so every lookup
/// missed while the counters said the entries were there.
static WEIGHT_SOURCE_HASHES: OnceLock<
    std::sync::Mutex<std::collections::HashMap<(u64, usize), u64>>,
> = OnceLock::new();

fn weight_source_hashes() -> &'static std::sync::Mutex<std::collections::HashMap<(u64, usize), u64>>
{
    WEIGHT_SOURCE_HASHES.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

pub(crate) fn register_weight_source_hash(device_ptr: u64, bytes: usize, hash: u64) {
    weight_source_hashes()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert((device_ptr, bytes), hash);
}

/// The hash registered by [`register_weight_source_hash`], if this process
/// uploaded these bytes.
pub(crate) fn weight_source_hash(device_ptr: Option<u64>, bytes: usize) -> Option<u64> {
    let ptr = device_ptr?;
    weight_source_hashes()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(ptr, bytes))
        .copied()
}

/// Read a cached triple, or `None` on any miss or inconsistency.
///
/// A header that does not verify is treated as a miss rather than an error: a
/// half-written or foreign file must cost the conversion, not the run. The
/// length triple is checked against the actual file size before any slice is
/// taken, so a truncated file cannot panic the reader.
pub(crate) fn u4_lane_cache_read(
    dir: &std::path::Path,
    key: u64,
    converter: U4LaneConverter,
    n: usize,
    k: usize,
) -> Option<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let blob = std::fs::read(dir.join(format!("{key:016x}.{}", converter.ext))).ok()?;
    if blob.len() < U4_LANE_CACHE_HEADER {
        return None;
    }
    let rd =
        |o: usize| u32::from_le_bytes([blob[o], blob[o + 1], blob[o + 2], blob[o + 3]]) as usize;
    if rd(0) != converter.magic as usize
        || rd(4) != converter.encoder_version as usize
        || rd(8) != n
        || rd(12) != k
    {
        return None;
    }
    let (lq, ls, lz) = (rd(16), rd(20), rd(24));
    if blob.len() != U4_LANE_CACHE_HEADER + lq + ls + lz {
        return None;
    }
    let body = &blob[U4_LANE_CACHE_HEADER..];
    Some((
        body[..lq].to_vec(),
        body[lq..lq + ls].to_vec(),
        body[lq + ls..lq + ls + lz].to_vec(),
    ))
}

/// Persist a triple for the next run. Best-effort: a failed write costs the
/// conversion next time and nothing else, so every error is swallowed here
/// rather than propagated into the inference path.
pub(crate) fn u4_lane_cache_write(
    dir: &std::path::Path,
    key: u64,
    converter: U4LaneConverter,
    n: usize,
    k: usize,
    qw: &[u8],
    sc: &[u8],
    zr: &[u8],
) {
    let mut blob = Vec::with_capacity(U4_LANE_CACHE_HEADER + qw.len() + sc.len() + zr.len());
    for v in [
        converter.magic as usize,
        converter.encoder_version as usize,
        n,
        k,
        qw.len(),
        sc.len(),
        zr.len(),
    ] {
        blob.extend_from_slice(&(v as u32).to_le_bytes());
    }
    blob.extend_from_slice(qw);
    blob.extend_from_slice(sc);
    blob.extend_from_slice(zr);
    let final_path = dir.join(format!("{key:016x}.{}", converter.ext));
    // Write-then-rename: a reader must never observe a partial file, and a
    // crash mid-write leaves the `.tmp` to be swept rather than a valid-looking
    // short entry that the length check would (correctly) reject every time.
    let tmp = dir.join(format!("{key:016x}.{}.tmp", converter.ext));
    if std::fs::create_dir_all(dir).is_ok() && std::fs::write(&tmp, &blob).is_ok() {
        let _ = std::fs::rename(&tmp, final_path);
    }
}

/// Which encoder a scheme is served by, and therefore which cache identity its
/// converted bytes belong to.
///
/// This is the single place the scheme -> encoder decision is made.
/// `encode_u4_lanes` splits on the same boundary (`GsqRco3p5` vs everything
/// else), so the two cannot drift: a scheme can only be cached under the
/// converter that actually produced it.
///
/// # Errors
///
/// Refuses a scheme no u4-lane encoder serves, rather than falling back to the
/// affine encoder — Q2_0 shares GSQRCO's 18-byte-per-64 geometry but not its
/// codebook, and the affine encoder would produce a plausible, wrong model.
pub(crate) fn u4_lane_converter_for(scheme: grim_tensor::KQuantScheme) -> Result<U4LaneConverter> {
    use grim_tensor::KQuantScheme;
    match scheme {
        KQuantScheme::GsqRco3p5 => Ok(U4LaneConverter::CITYCROW),
        KQuantScheme::Q4K
        | KQuantScheme::Q5K
        | KQuantScheme::Q6K
        | KQuantScheme::Q3K
        | KQuantScheme::IQ3S
        | KQuantScheme::Q2K
        | KQuantScheme::IQ4XS
        | KQuantScheme::IQ3XXS
        | KQuantScheme::IQ2XS
        | KQuantScheme::IQ2S
        | KQuantScheme::IQ2XXS
        | KQuantScheme::IQ1M
        | KQuantScheme::IQ4NL => Ok(U4LaneConverter::WHITECROW),
        other => Err(Error::Backend(format!(
            "u4_lane_converter_for: no u4-lane encoder serves {other:?}"
        ))),
    }
}

/// Host dequant for one scheme's packed bytes.
///
/// The two callers (parallel per-row-chunk and serial whole-tensor) previously
/// carried byte-identical 7-arm matches; a scheme added to one but not the other
/// would error in one path and quietly diverge in the other.
fn dequant_kquant_slice(
    scheme: grim_tensor::KQuantScheme,
    packed: &[u8],
    num_weights: usize,
) -> Result<Vec<f32>> {
    use grim_tensor::KQuantScheme;
    match scheme {
        KQuantScheme::Q4K => grim_quant::dequant_q4k(packed, num_weights),
        KQuantScheme::Q5K => grim_quant::dequant_q5k(packed, num_weights),
        KQuantScheme::Q6K => grim_quant::dequant_q6k(packed, num_weights),
        KQuantScheme::Q3K => grim_quant::dequant_q3k(packed, num_weights),
        KQuantScheme::IQ3S => grim_quant::dequant_iq3s(packed, num_weights),
        KQuantScheme::Q2K => grim_quant::dequant_q2k(packed, num_weights),
        KQuantScheme::IQ4XS => grim_quant::dequant_iq4xs(packed, num_weights),
        KQuantScheme::IQ3XXS => grim_quant::dequant_iq3xxs(packed, num_weights),
        KQuantScheme::IQ2XS => grim_quant::dequant_iq2xs(packed, num_weights),
        KQuantScheme::IQ2S => grim_quant::dequant_iq2s(packed, num_weights),
        KQuantScheme::IQ2XXS => grim_quant::dequant_iq2xxs(packed, num_weights),
        KQuantScheme::IQ1M => grim_quant::dequant_iq1_m(packed, num_weights),
        KQuantScheme::IQ4NL => grim_quant::dequant_iq4nl(packed, num_weights),
        other => Err(Error::Backend(format!(
            "dequant_kquant_slice: no dequant for {other:?}"
        ))),
    }
}

/// Undo the IQ2_XXS upload repack: ROCm storage pads every 66-byte GGUF block
/// to 80 bytes (`d@0, pad[14]@2, qs[64]@16`, `memory/storage.rs`), while the
/// host decoders read the native `d@0, qs[64]@2`. Returns `None` when `bytes`
/// is already the native 66-byte layout (or the block count does not divide).
fn unrepack_iq2xxs_80_to_66(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.len() % 80 != 0 {
        return None;
    }
    let n_blocks = bytes.len() / 80;
    let mut out = Vec::with_capacity(n_blocks * 66);
    for b in 0..n_blocks {
        let s = &bytes[b * 80..(b + 1) * 80];
        out.extend_from_slice(&s[0..2]);
        out.extend_from_slice(&s[16..80]);
    }
    Some(out)
}

impl WhiteCrowDecodedWeights {
    pub fn qweight_rocm(&self) -> Result<&RocmStorage> {
        self.qweight
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("requant: qweight not RocmStorage".into()))
    }
    pub fn scales_rocm(&self) -> Result<&RocmStorage> {
        self.scales
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("requant: scales not RocmStorage".into()))
    }
    pub fn zeros_rocm(&self) -> Result<&RocmStorage> {
        self.zeros
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("requant: zeros not RocmStorage".into()))
    }
}

impl RocmDevice {
    /// Flatten a CityCrow repack into the little-endian byte triple that the u4
    /// lane kernel and its on-disk cache both speak.
    ///
    /// Byte-identical in *shape* to what `quant_ostquant_w4_group128` emits --
    /// `qweight` as u32 words, `scales` as u16 bf16, `zeros` as u8 -- which is
    /// the whole point of reusing the kernel: `grim_dot8_w4a4_gemv` cannot tell
    /// the two encoders apart, because both feed the same
    /// `iacc - z_b * sum_qa` correction. Only the `zeros` semantics differ.
    fn citycrow_lane_bytes(
        w: &grim_quant::citycrow::CityCrowWeights,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut qw = Vec::with_capacity(w.qweight.len() * 4);
        for word in &w.qweight {
            qw.extend_from_slice(&word.to_le_bytes());
        }
        let mut sc = Vec::with_capacity(w.scales.len() * 2);
        for s in &w.scales {
            sc.extend_from_slice(&s.to_le_bytes());
        }
        (qw, sc, w.zeros.clone())
    }

    /// Dequantize a packed K-quant weight tensor on the host and re-encode it as
    /// unsigned-4-bit group-128 lanes for `grim_dot8_w4a4_gemv`. One-time cost
    /// per tensor (~a few ms for a 9B FFN matrix).
    ///
    /// Two encoders live here because they share the output layout but not the
    /// algorithm, so conflating them would be a correctness bug rather than a
    /// duplication:
    ///
    /// - **WhiteCrow** (`Q4K`, `Q5K`, `Q6K`, `Q3K`, `IQ3S`, `Q2K`, `IQ4NL`):
    ///   dequantize to f32, then `quant_ostquant_w4_group128` -- a 16-level
    ///   affine `[min, max]` encode with a per-group derived zero.
    /// - **CityCrow** (`GsqRco3p5`): `citycrow::repack_to_u4_lanes` straight off
    ///   the packed bytes -- a 4-level symmetric `absmax` encode whose `zeros` is
    ///   the offset-binary codebook bias, probed from the decoder at runtime
    ///   rather than hardcoded, because a wrong bias yields finite, plausible,
    ///   wrong weights with no fault and no NaN.
    ///
    /// CityCrow never inflates the 2.25 bpw source to f32 on the host, which is
    /// what keeps a GSQRCO load affordable: decode -> 4-bit codes -> upload, and
    /// the packed stream stays packed throughout.
    ///
    /// See `GRIM_DECODE_W4A4` in `linear_decode_into` for the decode-graph
    /// switch; the eager `quantized_matmul` path calls this unconditionally.
    pub fn requant_kquant_to_whitecrow(
        &self,
        w: &RocmStorage,
        n: usize,
        k: usize,
        scheme: grim_tensor::KQuantScheme,
    ) -> Result<WhiteCrowDecodedWeights> {
        let u4_split = crate::device::util::knobs::GRIM_U4_TRACE.is_set();
        // Storage/dtype coherence: the decode path derives `scheme` from the
        // weight's dtype, so a Q5_K tag over a Q3_K/IQ3_S-sized allocation
        // (38,297,600 B for [17408,5120]) means the loader sized the tensor
        // with one scheme and tagged it with another. Name both here rather
        // than failing later inside the row-slicing loop.
        if let grim_tensor::dtype::Storage::KQuant(_) = &w.dtype.storage {
            let expected = w.dtype.expected_bytes(w.shape.elem_count()) as u64;
            // IQ2_XXS is repacked 66 -> 80 B/block at ROCm upload, so the
            // device allocation is larger than the dtype's native size.
            let iq2xxs_repacked = matches!(scheme, grim_tensor::KQuantScheme::IQ2XXS)
                && w.shape.elem_count() % 256 == 0
                && w.bytes as u64 == (w.shape.elem_count() / 256 * 80) as u64;
            if expected != w.bytes as u64 && !iq2xxs_repacked {
                return Err(Error::Backend(format!(
                    "requant_kquant_to_whitecrow: storage/dtype mismatch: shape={:?} \
                     dtype={:?} scheme={scheme:?} bytes={} expected_bytes={}",
                    w.shape.dims(),
                    w.dtype,
                    w.bytes,
                    expected
                )));
            }
        }
        // Shape/stride guard at the entry that owns `w`, so the diagnostic can
        // name the weight's own shape/dtype/bytes rather than just the slice.
        let blk_per_256: usize = match scheme {
            grim_tensor::KQuantScheme::Q4K => 144,
            grim_tensor::KQuantScheme::Q5K => 176,
            grim_tensor::KQuantScheme::Q6K => 210,
            grim_tensor::KQuantScheme::Q3K | grim_tensor::KQuantScheme::IQ3S => 110,
            grim_tensor::KQuantScheme::Q2K => 84,
            grim_tensor::KQuantScheme::IQ4NL => 144,
            grim_tensor::KQuantScheme::IQ4XS => 136,
            grim_tensor::KQuantScheme::IQ3XXS => 98,
            grim_tensor::KQuantScheme::IQ2XS => 74,
            // IQ2_S / IQ2_XXS / IQ1_M: native GGUF block sizes (IQ2_XXS is
            // un-repacked from its 80-byte device form before decoding).
            grim_tensor::KQuantScheme::IQ2S => 82,
            grim_tensor::KQuantScheme::IQ2XXS => 66,
            grim_tensor::KQuantScheme::IQ1M => 56,
            _ => 0,
        };
        if blk_per_256 > 0 && k % 256 == 0 {
            let row_bytes = (k / 256) * blk_per_256;
            if row_bytes > 0 && n > w.bytes / row_bytes {
                return Err(Error::Backend(format!(
                    "requant_kquant_to_whitecrow: storage/dtype mismatch: w.shape={:?} \
                     w.dtype={:?} scheme={scheme:?} w.bytes={} n={n} k={k} row_bytes={row_bytes}",
                    w.shape.dims(),
                    w.dtype,
                    w.bytes
                )));
            }
        }
        let converter = u4_lane_converter_for(scheme)?;
        // The key needs a hash of the packed bytes. If this process uploaded
        // them, the hash was taken then and the D2H (and the hashing) is
        // skipped entirely; otherwise fall back to reading them back.
        let known_hash = weight_source_hash(w.device_ptr, w.bytes);
        let sp0 = std::time::Instant::now();
        let packed = if known_hash.is_none() {
            Some(w.copy_to_host()?)
        } else {
            None
        };
        let sp1 = std::time::Instant::now();
        let cache_key = u4_lane_cache_enabled().then(|| match known_hash {
            Some(h) => u4_lane_cache_key_from_hash(h, n, k, scheme, converter),
            None => u4_lane_cache_key(packed.as_deref().unwrap_or(&[]), n, k, scheme, converter),
        });

        if crate::device::util::knobs::GRIM_U4_TRACE.is_set() {
            eprintln!(
                "[u4-trace] key={:?} dir={:?} enabled={}",
                cache_key.map(|k| format!("{k:016x}")),
                u4_lane_cache_dir(),
                u4_lane_cache_enabled()
            );
        }
        if let (Some(key), Some(dir)) = (cache_key, u4_lane_cache_dir()) {
            let sp2 = std::time::Instant::now();
            if let Some((qw, sc, zr)) = u4_lane_cache_read(&dir, key, converter, n, k) {
                if u4_split {
                    eprintln!(
                        "[u4-split] [{n},{k}] d2h={:?} disk={:?}",
                        sp1.duration_since(sp0),
                        sp2.elapsed()
                    );
                }
                return self.whitecrow_from_host_bytes(qw, sc, zr, n, k);
            }
        }

        let packed_owned;
        let packed_ref: &[u8] = match packed.as_deref() {
            Some(p) => p,
            None => {
                packed_owned = w.copy_to_host()?;
                &packed_owned
            }
        };
        let (qw, sc, zr) = self.encode_u4_lanes(packed_ref, n, k, scheme)?;
        if let (Some(key), Some(dir)) = (cache_key, u4_lane_cache_dir()) {
            u4_lane_cache_write(&dir, key, converter, n, k, &qw, &sc, &zr);
        }
        self.whitecrow_from_host_bytes(qw, sc, zr, n, k)
    }

    /// Host-side packed-bytes -> u4 lane geometry for one scheme.
    ///
    /// Split out of [`Self::requant_kquant_to_whitecrow`] so cache read, encode,
    /// and cache write are three separable steps, and so the encode is reachable
    /// without a device allocation.
    pub(crate) fn encode_u4_lanes(
        &self,
        packed: &[u8],
        n: usize,
        k: usize,
        scheme: grim_tensor::KQuantScheme,
    ) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        if matches!(scheme, grim_tensor::KQuantScheme::GsqRco3p5) {
            let repacked = grim_quant::citycrow::repack_to_u4_lanes(packed, n, k, scheme)?;
            return Ok(Self::citycrow_lane_bytes(&repacked));
        }

        // IQ2_XXS reaches a ROCm device repacked to 80 B/block (d | pad[14] | qs),
        // while the host decoder reads GGUF-native 66 B blocks (d | qs). Strip
        // the padding when that is what we were handed.
        let unrepacked;
        let packed: &[u8] = if matches!(scheme, grim_tensor::KQuantScheme::IQ2XXS)
            && n * k / 256 * 80 == packed.len()
        {
            unrepacked = unrepack_iq2xxs_80_to_66(packed)
                .ok_or_else(|| Error::Backend("requant: IQ2_XXS un-repack failed".into()))?;
            &unrepacked
        } else {
            packed
        };

        // Convert row-block-parallel: both stages are row-separable (a Q4_K
        // super-block and an OSTQuant group-128 never cross a row, and
        // linear_decode_into already requires k % 128 == 0, k % 256 == 0), and
        // every output buffer is row-major, so chunking rows and concatenating
        // in order is byte-identical to the serial path.
        //
        // CityCrow is deliberately serial above. `repack_to_u4_lanes` is also
        // row-separable and could be chunked the same way, but parallelizing it
        // is a measured optimization, not a correctness requirement, and shipping
        // the simple version first keeps any later speedup attributable.
        let (block_bytes, per_256): (usize, usize) = match scheme {
            grim_tensor::KQuantScheme::Q4K => (144, 256),
            grim_tensor::KQuantScheme::Q5K => (176, 256),
            grim_tensor::KQuantScheme::Q6K => (210, 256),
            grim_tensor::KQuantScheme::Q3K => (110, 256),
            // IQ3_S: same 256/110 super-block geometry as Q3_K.
            grim_tensor::KQuantScheme::IQ3S => (110, 256),
            grim_tensor::KQuantScheme::Q2K => (84, 256),
            // IQ4_NL: 18 B per 32 weights => 8 blocks x 18 B per 256.
            grim_tensor::KQuantScheme::IQ4NL => (144, 256),
            // IQ4_XS: 256-weight super-block of 136 B.
            grim_tensor::KQuantScheme::IQ4XS => (136, 256),
            // IQ3_XXS: 98 B / 256; IQ2_XS: 74 B / 256.
            grim_tensor::KQuantScheme::IQ3XXS => (98, 256),
            grim_tensor::KQuantScheme::IQ2XS => (74, 256),
            // IQ2_S: 82 B / 256; IQ2_XXS: 66 B / 256 (after un-repack);
            // IQ1_M: 56 B / 256.
            grim_tensor::KQuantScheme::IQ2S => (82, 256),
            grim_tensor::KQuantScheme::IQ2XXS => (66, 256),
            grim_tensor::KQuantScheme::IQ1M => (56, 256),
            _ => {
                return Err(Error::Backend(format!(
                    "requant_kquant_to_whitecrow: unsupported scheme {scheme:?}"
                )));
            }
        };
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(8)
            .max(1);
        let row_bytes = (k / per_256) * block_bytes;
        // Shape/stride guard: `n` and `k` come from the caller and, for a
        // transposed view (LM head `[vocab, hidden]` over a `[hidden, vocab]`
        // packed layout), can disagree with the resident bytes. Slicing on the
        // disagreement panicked a worker thread with a bare "range out of
        // range"; name the tensor and the two geometries instead.
        if row_bytes > 0 && k % per_256 == 0 {
            let rows_avail = packed.len() / row_bytes;
            if n > rows_avail {
                return Err(Error::Backend(format!(
                    "requant_kquant_to_whitecrow: shape/stride mismatch: n={n} k={k} \
                     scheme={scheme:?} packed_bytes={} row_bytes={row_bytes} \
                     rows_available={rows_avail}",
                    packed.len()
                )));
            }
        }
        if threads > 1 && n >= 2 && k % per_256 == 0 {
            let rows_per = n.div_ceil(threads);
            let chunks: Vec<(usize, usize)> = (0..n)
                .step_by(rows_per)
                .map(|r0| (r0, (r0 + rows_per).min(n)))
                .collect();
            let parts: Vec<Result<(Vec<u8>, Vec<u8>, Vec<u8>)>> = std::thread::scope(|scope| {
                let handles: Vec<_> = chunks
                    .iter()
                    .map(|&(r0, r1)| {
                        let packed = &packed;
                        let scheme = scheme;
                        scope.spawn(move || {
                            let slice = &packed[r0 * row_bytes..r1 * row_bytes];
                            let rows = r1 - r0;
                            let dq = dequant_kquant_slice(scheme, slice, rows * k)?;
                            grim_quant::quant_ostquant_w4_group128(&dq, rows, k)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(Error::Backend("requant worker panicked".into()))
                        })
                    })
                    .collect()
            });
            let mut qw_all = Vec::new();
            let mut sc_all = Vec::new();
            let mut zr_all = Vec::new();
            for part in parts {
                let (a, b, c) = part?;
                qw_all.extend_from_slice(&a);
                sc_all.extend_from_slice(&b);
                zr_all.extend_from_slice(&c);
            }
            return Ok((qw_all, sc_all, zr_all));
        }

        let dequantized = dequant_kquant_slice(scheme, packed, n * k)?;
        grim_quant::quant_ostquant_w4_group128(&dequantized, n, k)
    }

    /// Get `w` in u4 group-128 lane form, converting at most once per
    /// `(device pointer, byte length, shape, ordinal, scheme)` for the process
    /// lifetime.
    ///
    /// Both the eager `quantized_matmul` arm and the `linear_decode_into`
    /// WhiteCrow leg call this, so a model that is exercised through both paths
    /// pays one conversion rather than one per path.
    ///
    /// The key carries the device ordinal and the scheme (two GPUs never share
    /// an allocation, and two schemes over the same bytes mean different
    /// things), and every entry is verified against the content hash taken at
    /// upload time (see `u4_lane_weights_budgeted`): a recycled device pointer
    /// serving a different tensor is detected as a hash mismatch and
    /// reconverts instead of serving stale lanes.
    ///
    /// Weights are static for the process lifetime, so entries never evict.
    pub fn u4_lane_weights(
        &self,
        w: &RocmStorage,
        n: usize,
        k: usize,
        scheme: grim_tensor::KQuantScheme,
    ) -> Result<Arc<WhiteCrowDecodedWeights>> {
        Self::u4_lane_weights_budgeted(self, w, n, k, scheme, false)?.ok_or_else(|| {
            Error::Backend(
                "u4-lane conversion declined by the VRAM budget, but this \
                 caller has no fallback route (GsqRco3p5 decodes ONLY via \
                 u4 lanes). Free VRAM or drop GRIM_DECODE_W4A4."
                    .into(),
            )
        })
    }

    /// Budget-aware [`Self::u4_lane_weights`]: when `budget` is set, a
    /// conversion that would push free VRAM below the reserve headroom
    /// returns `Ok(None)` instead of allocating. Unbounded, the lane cache
    /// filled the 17.1 GB Xing4.0 card to 0 bytes free and the next lazy
    /// hipModuleLoad died (209 = hipErrorOutOfMemory). Declines are memoized
    /// like conversions so the decision is STICKY per weight: a tensor that
    /// kept its dot4/WMMA route during eager prefill must not flip to a
    /// D2H conversion later under graph capture.
    pub fn u4_lane_weights_budgeted(
        &self,
        w: &RocmStorage,
        n: usize,
        k: usize,
        scheme: grim_tensor::KQuantScheme,
        budget: bool,
    ) -> Result<Option<Arc<WhiteCrowDecodedWeights>>> {
        // The key deliberately excludes the weight BYTES (a D2H per lookup
        // would defeat the cache); instead each entry carries the content hash
        // taken at upload time, verified on every hit. The caching allocator
        // recycles device pointers, so a freed weight's pointer can be handed
        // to a different tensor: without the hash check that tensor would be
        // served the first one's converted lanes — silent wrong weights, not
        // a crash. A hash mismatch (or a first sighting under a recycled
        // pointer) is treated as a miss and reconverts.
        type LaneCache = std::sync::Mutex<
            std::collections::HashMap<
                (u64, [usize; 2], usize, grim_tensor::KQuantScheme),
                Option<Arc<WhiteCrowDecodedWeights>>,
            >,
        >;
        static CONVERTED: OnceLock<LaneCache> = OnceLock::new();
        let cache = CONVERTED.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
        let key = (w.uid, [n, k], self.ordinal, scheme);
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = guard.get(&key) {
            return Ok(hit.clone());
        }
        // If source VRAM was already released, we cannot reconvert.
        if w.is_released() {
            return Ok(None);
        }
        // Reserve: lazy kernel-module loads and activation scratch still
        // need headroom after the last lane copy lands. 1024 MiB leaves enough
        // working room for hsaco module loading and scratch buffers.
        // GRIM_U4_RESERVE_MB overrides.
        let vram_reserve_bytes: usize = crate::device::util::knobs::GRIM_U4_RESERVE_MB
            .get()
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|mb| mb * 1024 * 1024)
            .unwrap_or(2048 * 1024 * 1024);
        if budget {
            let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
            let lane_bytes = n * (k / 2) // qweight u4
                + n * (k / 128) * 2 // scales bf16
                + n * (k / 128) // zeros u8
                + 1024 * 1024; // upload slack
            let (mut free_mem, mut total_mem) = (0usize, 0usize);
            let ok = unsafe { hipMemGetInfo(&mut free_mem, &mut total_mem) };
            let fits = ok == 0 && free_mem > lane_bytes + vram_reserve_bytes;
            if !fits {
                static DECLINED_ONCE: OnceLock<()> = OnceLock::new();
                if DECLINED_ONCE.set(()).is_ok() {
                    eprintln!(
                        "[u4-lane] budget decline: {scheme:?} [{n},{k}] needs ~{lane_bytes} B, \
                         free={free_mem}/{total_mem} B (reserve {vram_reserve_bytes} B) — \
                         weight keeps its dot4/WMMA route for this process"
                    );
                }
                guard.insert(key, None);
                return Ok(None);
            }
        }
        let u4_trace = crate::device::util::knobs::GRIM_U4_TRACE.is_set();
        let u4_t0 = std::time::Instant::now();
        let converted = Arc::new(self.requant_kquant_to_whitecrow(w, n, k, scheme)?);
        if u4_trace {
            eprintln!(
                "[u4-trace] requant [{n},{k}] {:?} ({} MiB packed)",
                u4_t0.elapsed(),
                w.bytes / (1024 * 1024)
            );
        }
        guard.insert(key, Some(converted.clone()));
        // Workstream B1 (Basalt in-place repack): when GRIM_U4_REPLACE_SOURCE=1,
        // release the redundant packed Q4K GPU buffer once the u4 lane copy is
        // safely cached by monotonic `w.uid`, reclaiming ~3-4 GB on dev0.
        if matches!(scheme, grim_tensor::KQuantScheme::Q4K)
            && matches!(
                crate::device::util::knobs::GRIM_U4_REPLACE_SOURCE.get(),
                Ok("1" | "true" | "on")
            )
        {
            w.release_source_vram();
        }
        Ok(Some(converted))
    }

    /// Upload already-converted u4 lane bytes (qweight as u32 words,
    /// group-128 bf16 scales, u8 zeros).
    fn whitecrow_from_host_bytes(
        &self,
        qw: Vec<u8>,
        sc: Vec<u8>,
        zr: Vec<u8>,
        n: usize,
        k: usize,
    ) -> Result<WhiteCrowDecodedWeights> {
        use grim_tensor::{BackendDevice, MemoryOps};
        let bf16_dtype = DType {
            arith: ArithType::BF16,
            storage: DTypeStorage::Native,
        };
        // qweight is u32 WORDS ([N, K/8] words, 4 B each) — the W4A4 kernel
        // indexes it as `const unsigned int*`. Uploading as U8 truncated the
        // buffer to a quarter and the kernel read garbage.
        let wc_t0 = std::time::Instant::now();
        let qweight = MemoryOps::from_cpu_bytes(
            self as &dyn BackendDevice,
            &qw,
            &Shape::new(vec![n, k / 8]),
            DType {
                arith: ArithType::U32,
                storage: DTypeStorage::Native,
            },
        )?;
        let scales = MemoryOps::from_cpu_bytes(
            self as &dyn BackendDevice,
            &sc,
            &Shape::new(vec![n, k / 128]),
            bf16_dtype,
        )?;
        let zeros = MemoryOps::from_cpu_bytes(
            self as &dyn BackendDevice,
            &zr,
            &Shape::new(vec![n, k / 128]),
            DType {
                arith: ArithType::U8,
                storage: DTypeStorage::Native,
            },
        )?;
        if crate::device::util::knobs::GRIM_U4_TRACE.is_set() {
            eprintln!("[u4-trace] upload [{}x{}] {:?}", n, k, wc_t0.elapsed());
        }
        Ok(WhiteCrowDecodedWeights {
            qweight,
            scales,
            zeros,
        })
    }

    /// Host encode of one packed K-quant weight as WhiteRaven blocked FP8 E4M3.
    ///
    /// The exact bytes `--format whiteraven` writes (`convert.rs`: per-element
    /// `f32_to_fp8_e4m3`, then `block_fp8_16x16`) and the exact layout the dense
    /// [`Self::launch_wmma_gemm_fp8_e4m3_blocked`] consumes: tile `(nt, kb)` of
    /// 16x16 codes at `(nt * k/16 + kb) * 256`. Pure (no device), so a resident
    /// stack and a converted GGUF hold the same bytes for the same weights.
    ///
    /// Requires `n % 16 == 0` and `k % 16 == 0` (the blocked geometry). IQ2_XXS
    /// device storage is 80-byte repacked and is un-repacked first, exactly as
    /// in [`Self::encode_u4_lanes`].
    pub fn encode_whiteraven_blocked(
        packed: &[u8],
        n: usize,
        k: usize,
        scheme: grim_tensor::KQuantScheme,
    ) -> Result<Vec<u8>> {
        if n % 16 != 0 || k % 16 != 0 {
            return Err(Error::Backend(format!(
                "encode_whiteraven_blocked: need n % 16 == 0 and k % 16 == 0, got n={n} k={k}"
            )));
        }
        let unrepacked;
        let packed: &[u8] = if matches!(scheme, grim_tensor::KQuantScheme::IQ2XXS)
            && n * k / 256 * 80 == packed.len()
        {
            unrepacked = unrepack_iq2xxs_80_to_66(packed)
                .ok_or_else(|| Error::Backend("requant: IQ2_XXS un-repack failed".into()))?;
            &unrepacked
        } else {
            packed
        };
        let f = dequant_kquant_slice(scheme, packed, n * k)?;
        let codes: Vec<u8> = f.iter().map(|&v| grim_quant::f32_to_fp8_e4m3(v)).collect();
        grim_quant::block_fp8_16x16(&codes, n, k)
    }

    /// Host encode of one packed K-quant weight as ForestRaven int8 with
    /// per-output-row f32 absmax scales (`grim_quant::quant_forest_per_channel`,
    /// the same encoder `--format forestraven` uses). Returns `(codes, scales)`.
    /// Pure (no device). IQ2_XXS is un-repacked first, as above.
    pub fn encode_forest_raven(
        packed: &[u8],
        n: usize,
        k: usize,
        scheme: grim_tensor::KQuantScheme,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let unrepacked;
        let packed: &[u8] = if matches!(scheme, grim_tensor::KQuantScheme::IQ2XXS)
            && n * k / 256 * 80 == packed.len()
        {
            unrepacked = unrepack_iq2xxs_80_to_66(packed)
                .ok_or_else(|| Error::Backend("requant: IQ2_XXS un-repack failed".into()))?;
            &unrepacked
        } else {
            packed
        };
        let f = dequant_kquant_slice(scheme, packed, n * k)?;
        grim_quant::quant_forest_per_channel(&f, n, k)
    }

    /// Cached host requant of one packed K-quant weight for a corvid converter.
    /// The on-disk cache is the same `u4_lane_cache_*` store the dense paths
    /// use, keyed by the source bytes, geometry, scheme and converter identity,
    /// so a WhiteRaven entry can never be served to a ForestRaven lookup.
    fn requant_kquant_corvid_cached(
        &self,
        w: &RocmStorage,
        n: usize,
        k: usize,
        scheme: grim_tensor::KQuantScheme,
        converter: U4LaneConverter,
    ) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        let packed = w.copy_to_host()?;
        let cache_key =
            u4_lane_cache_enabled().then(|| u4_lane_cache_key(&packed, n, k, scheme, converter));
        if let (Some(key), Some(dir)) = (cache_key, u4_lane_cache_dir()) {
            if let Some(t) = u4_lane_cache_read(&dir, key, converter, n, k) {
                return Ok(t);
            }
        }
        let (seg0, seg1): (Vec<u8>, Vec<u8>) = match converter {
            U4LaneConverter::WHITERAVEN => (
                Self::encode_whiteraven_blocked(&packed, n, k, scheme)?,
                Vec::new(),
            ),
            U4LaneConverter::FORESTRAVEN => {
                let (c, s) = Self::encode_forest_raven(&packed, n, k, scheme)?;
                (c, s)
            }
            _ => {
                return Err(Error::Backend(format!(
                    "requant_kquant_corvid_cached: converter {converter:?} is not a corvid MoE arm"
                )));
            }
        };
        let seg2 = Vec::new();
        if let (Some(key), Some(dir)) = (cache_key, u4_lane_cache_dir()) {
            u4_lane_cache_write(&dir, key, converter, n, k, &seg0, &seg1, &seg2);
        }
        Ok((seg0, seg1, seg2))
    }

    /// Requantize one Qwen4 expert weight to the WhiteRaven blocked FP8 layout.
    pub fn requant_kquant_to_whiteraven(
        &self,
        w: &RocmStorage,
        n: usize,
        k: usize,
        scheme: grim_tensor::KQuantScheme,
    ) -> Result<Vec<u8>> {
        self.requant_kquant_corvid_cached(w, n, k, scheme, U4LaneConverter::WHITERAVEN)
            .map(|(blocked, _, _)| blocked)
    }

    /// Requantize one Qwen4 expert weight to ForestRaven int8 + per-row f32
    /// scales. Returns `(codes, scales)`.
    pub fn requant_kquant_to_forest_raven(
        &self,
        w: &RocmStorage,
        n: usize,
        k: usize,
        scheme: grim_tensor::KQuantScheme,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        self.requant_kquant_corvid_cached(w, n, k, scheme, U4LaneConverter::FORESTRAVEN)
            .map(|(codes, scales, _)| (codes, scales))
    }
    /// As [`Self::launch_grey_raven_probe`], but with a **per-lane** sparsity index
    /// buffer of 32 u32s, which is the form the ISA actually defines.
    pub fn launch_grey_raven_probe_lane_idx(
        &self,
        a: &RocmStorage,
        b: &RocmStorage,
        sidx: &RocmStorage,
        c_out: &RocmStorage,
    ) -> Result<*mut c_void> {
        let ap = a
            .device_ptr
            .ok_or_else(|| Error::Backend("grey_raven_probe: a has no device ptr".into()))?;
        let bp = b
            .device_ptr
            .ok_or_else(|| Error::Backend("grey_raven_probe: b has no device ptr".into()))?;
        let sp = sidx
            .device_ptr
            .ok_or_else(|| Error::Backend("grey_raven_probe: sidx has no device ptr".into()))?;
        let cp = c_out
            .device_ptr
            .ok_or_else(|| Error::Backend("grey_raven_probe: c has no device ptr".into()))?;
        let (mut aptr, mut bptr, mut sptr, mut cptr) = (ap, bp, sp, cp);
        self.launch_from_source(
            crate::kernels::grey_raven::PROBE_LANE_IDX_SOURCE,
            "grim_grey_raven_probe_lane_idx",
            HipDim3::new(1, 1, 1),
            HipDim3::new(32, 1, 1),
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut sptr),
                arg(&mut cptr),
            ],
        )
    }

    /// Deterministic Stream-K fixup reduction: `out[i] = sum_s partials[s][i]`
    /// in ascending segment order (no atomics). `partials` is `[splits][total]`
    /// F32; the returned storage is `[total]` F32.
    ///
    /// Public for the parity gate: the fixup must be bitwise equal to the
    /// split-K reduction kernel on the same partials.
    pub fn streamk_fixup(
        &self,
        partials: &dyn BackendStorage,
        total: usize,
        splits: u32,
    ) -> Result<Box<dyn BackendStorage>> {
        let partials = partials
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("streamk_fixup: partials is not RocmStorage".into()))?;
        if total == 0 || splits == 0 {
            return Err(Error::Backend("streamk_fixup: empty reduction".into()));
        }
        let need = total * splits as usize * 4;
        if partials.bytes < need {
            return Err(Error::Backend(format!(
                "streamk_fixup: partials {}B < {need}B",
                partials.bytes
            )));
        }
        let dtype = DType {
            arith: ArithType::F32,
            storage: DTypeStorage::Native,
        };
        let out = RocmStorage::alloc_gpu(
            &Shape::from_slice(&[total]),
            dtype,
            &self.allocator,
            self.ordinal,
        )?;
        self.launch_streamk_fixup(partials, &out, total, splits)?;
        Ok(Box::new(out))
    }

    /// Launch [`crate::kernels::streamk_fixup::STREAMK_FIXUP_KERNEL_SOURCE`] as
    /// a standalone module (it shares no code with the aggregate source).
    fn launch_streamk_fixup(
        &self,
        partials: &RocmStorage,
        out: &RocmStorage,
        total: usize,
        splits: u32,
    ) -> Result<*mut c_void> {
        let mut p = partials.device_ptr_checked()? as *mut c_void;
        let mut o = out.device_ptr_checked()? as *mut c_void;
        let mut total_i = total as i32;
        let mut splits_i = splits as i32;
        const BLOCK: usize = 256;
        self.launch_from_source(
            crate::kernels::streamk_fixup::STREAMK_FIXUP_KERNEL_SOURCE,
            "grim_streamk_fixup_f32",
            HipDim3::new(total.div_ceil(BLOCK) as u32, 1, 1),
            HipDim3::new(BLOCK as u32, 1, 1),
            &mut [
                arg(&mut p),
                arg(&mut o),
                arg(&mut total_i),
                arg(&mut splits_i),
            ],
        )?;
        // `launch_from_source` returns the hipFunction, not a stream. The
        // caller wraps this in a `RocmHandle` and synchronizes it, so hand
        // back the stream the kernel was actually enqueued on.
        Ok(self.active_stream())
    }
}

/// Capture-safe staging primitives: a byte memset and a device-to-device copy
/// issued on the device's active stream.
///
/// Both are needed by paths that stage into a caller-owned scratch (the FP8
/// padded-activation pad rows, for one) and both must be stream-ordered and
/// allocation-free, which rules out the host round-trip they replace.
impl RocmDevice {
    /// Zero (or fill) `bytes` at `buf` on the active stream.
    pub fn launch_memset_u8(
        &self,
        buf: &RocmStorage,
        value: u8,
        bytes: usize,
    ) -> Result<*mut std::ffi::c_void> {
        let ptr = buf.device_ptr.ok_or_else(|| {
            crate::Error::Backend("launch_memset_u8: buffer has no device ptr".into())
        })? as *mut std::ffi::c_void;
        if bytes == 0 {
            return Ok(ptr);
        }
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.active_stream();
        crate::check_hip("hipMemsetAsync", unsafe {
            crate::device::handles::hipMemsetAsync(ptr, value as i32, bytes, stream)
        })?;
        Ok(ptr)
    }

    /// Copy `bytes` from `src` to `dst + offset_bytes` on the active stream.
    pub fn launch_memcpy_d2d(
        &self,
        dst: &RocmStorage,
        src: &RocmStorage,
        offset_bytes: usize,
        bytes: usize,
    ) -> Result<*mut std::ffi::c_void> {
        let d = dst.device_ptr.ok_or_else(|| {
            crate::Error::Backend("launch_memcpy_d2d: dst has no device ptr".into())
        })? as *mut std::ffi::c_void;
        let s = src.device_ptr.ok_or_else(|| {
            crate::Error::Backend("launch_memcpy_d2d: src has no device ptr".into())
        })? as *const std::ffi::c_void;
        if bytes == 0 {
            return Ok(d);
        }
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.active_stream();
        crate::check_hip("hipMemcpyDtoDAsync", unsafe {
            crate::device::handles::hipMemcpyDtoDAsync(
                (d as usize + offset_bytes) as *mut std::ffi::c_void,
                s,
                bytes,
                stream,
            )
        })?;
        Ok(d)
    }
}

static CAPTURED_HEAD_GEMV_A: std::sync::OnceLock<std::sync::Mutex<Option<usize>>> =
    std::sync::OnceLock::new();

/// Diagnostic: the A pointer the LM-head Q4_K GEMV bound at capture time
/// (registered when GRIM_DEBUG_TOPLOGITS is set). The post-replay scan reads
/// it to peek the buffer the graph actually consumes.
pub fn last_captured_head_gemv_a() -> Option<usize> {
    *CAPTURED_HEAD_GEMV_A
        .get_or_init(|| std::sync::Mutex::new(None))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod cvt_fusion_tests {
    use super::*;
    use grim_tensor::CoreTensorOps;
    /// f32 A has no WMMA kernel (`grim_wmma_f32_tn_128x128x32` is defined
    /// nowhere), so the launcher must refuse it loudly instead of naming a
    /// nonexistent entry point and dying at hipModuleGetFunction. The
    /// supported path is convert A to f16 (same RNE rounding), then the
    /// existing f16-A kernel.
    ///
    /// Non-vacuity: a perturbed A must change the output, so "both outputs
    /// are zero" cannot pass this gate.
    #[test]
    fn tn_f32_a_is_refused_and_f16_a_runs() {
        if !crate::gpu_test_enabled() {
            return;
        }
        let _lock = crate::device::util::gpu_test_lock();
        let Ok(dev) = crate::RocmDevice::try_new(0) else {
            eprintln!("[SKIP] device 0 unavailable");
            return;
        };
        let f16ty = DType {
            arith: ArithType::F16,
            storage: DTypeStorage::Native,
        };
        // (m, n, k): multiples of the tile, ragged m/n tails, K a multiple of
        // BK, and K % BK != 0 (the scalar tail path).
        for (m, n, k) in [
            (64usize, 128usize, 256usize),
            (130, 136, 288),
            (257, 128, 512),
            (65, 128, 272),
        ] {
            let a_host: Vec<f32> = (0..m * k)
                .map(|i| ((i as f32) * 0.0173).sin() * 3.5 + ((i % 13) as f32) * 0.05)
                .collect();
            let b_host: Vec<f32> = (0..n * k)
                .map(|i| ((i as f32) * 0.0071).cos() * 2.0)
                .collect();
            let a2_host: Vec<f32> = a_host.iter().map(|v| v * 1.5 + 0.25).collect();

            let a_box = dev
                .from_cpu(&a_host, &Shape::new(vec![m, k]), DType::F32)
                .expect("a f32");
            let a = a_box
                .as_any()
                .downcast_ref::<RocmStorage>()
                .expect("RocmStorage");
            let a2_box = dev
                .from_cpu(&a2_host, &Shape::new(vec![m, k]), DType::F32)
                .expect("a2 f32");
            let a2 = a2_box
                .as_any()
                .downcast_ref::<RocmStorage>()
                .expect("RocmStorage");
            let b_box = dev
                .from_cpu(&b_host, &Shape::new(vec![n, k]), f16ty.clone())
                .expect("b f16");
            let b = b_box
                .as_any()
                .downcast_ref::<RocmStorage>()
                .expect("RocmStorage");
            let a16 = RocmStorage::alloc_gpu(
                &Shape::new(vec![m * k]),
                f16ty.clone(),
                &dev.allocator,
                dev.ordinal,
            )
            .expect("a16 alloc");
            let out_f32_box = dev
                .zeros(&Shape::new(vec![m * n]), DType::F32)
                .expect("out f32");
            let out_f32 = out_f32_box
                .as_any()
                .downcast_ref::<RocmStorage>()
                .expect("RocmStorage");
            let out_cvt_box = dev
                .zeros(&Shape::new(vec![m * n]), DType::F32)
                .expect("out cvt");
            let out_cvt = out_cvt_box
                .as_any()
                .downcast_ref::<RocmStorage>()
                .expect("RocmStorage");
            let out_mut_box = dev
                .zeros(&Shape::new(vec![m * n]), DType::F32)
                .expect("out mut");
            let out_mut = out_mut_box
                .as_any()
                .downcast_ref::<RocmStorage>()
                .expect("RocmStorage");

            // The exact pre-conversion the production path used to run.
            let mut sptr = a.device_ptr.expect("a ptr");
            let mut dptr = a16.device_ptr.expect("a16 ptr");
            let mut n_i = (m * k) as i32;
            dev.launch_compute_kernel(
                "grim_cvt_f32_f16",
                HipDim3::new(1024, 1, 1),
                HipDim3::new(256, 1, 1),
                &mut [arg(&mut sptr), arg(&mut dptr), arg(&mut n_i)],
            )
            .expect("cvt launch");

            // f32 A: loud refusal, no kernel launch.
            let err = dev
                .launch_wmma_f16_tn_128x128x32(a, b, out_f32, m, n, k)
                .expect_err("f32 A must be refused");
            assert!(
                format!("{err}").contains("f32 A"),
                "unexpected error: {err}"
            );
            dev.launch_wmma_f16_tn_128x128x32(&a16, b, out_cvt, m, n, k)
                .expect("pre-converted f16-A launch");
            dev.synchronize();

            let g_cvt = out_cvt.to_cpu_vec_f32().expect("cvt readback");
            assert!(
                g_cvt.iter().any(|&x| x != 0.0),
                "m={m} n={n} k={k}: output is all zeros"
            );
            // Perturbed A, converted the same way, must change the output.
            let mut sptr2 = a2.device_ptr.expect("a2 ptr");
            let mut dptr2 = a16.device_ptr.expect("a16 ptr");
            let mut n2 = (m * k) as i32;
            dev.launch_compute_kernel(
                "grim_cvt_f32_f16",
                HipDim3::new(1024, 1, 1),
                HipDim3::new(256, 1, 1),
                &mut [arg(&mut sptr2), arg(&mut dptr2), arg(&mut n2)],
            )
            .expect("cvt a2 launch");
            dev.launch_wmma_f16_tn_128x128x32(&a16, b, out_mut, m, n, k)
                .expect("perturbed launch");
            dev.synchronize();
            let g_mut = out_mut.to_cpu_vec_f32().expect("perturbed readback");
            assert!(
                (0..m * n).any(|i| g_mut[i].to_bits() != g_cvt[i].to_bits()),
                "m={m} n={n} k={k}: perturbed A produced an identical output"
            );
        }
    }
}

// ── WS2a T2.7 contract: grouped fp32 GEMV for the small projections ─────────

/// One small fp32 GEMV in a grouped launch: `y[n] = w[n x k] * x[k]`.
///
/// The kernel reads ONE packed buffer per operand, so the task storages must
/// be contiguous slices of those packed buffers, in task order: task `i`'s `w`
/// starts at element offset `sum(n*k)` of the tasks before it, its `x` at
/// `sum(k)` and its `y` at `sum(n)`. [`plan_fp32_gemv_grouped`] validates that
/// and refuses anything else instead of computing on the wrong memory.
pub struct F32GemvTask<'a> {
    pub w: &'a RocmStorage,
    pub x: &'a RocmStorage,
    pub y: &'a RocmStorage,
    pub n: usize,
    pub k: usize,
}

/// Validated launch plan for one grouped fp32 GEMV.
#[derive(Debug)]
struct F32GemvGroupedPlan {
    grid: HipDim3,
    block: HipDim3,
    w: *mut c_void,
    x: *mut c_void,
    y: *mut c_void,
    tasks: usize,
    /// SoA descriptors, `[task_n][task_k][task_wo][task_xo][task_yo]`.
    descs: Vec<i32>,
}

/// Validate the tasks and build the launch plan (pure; no device calls).
///
/// `Ok(None)` for an empty task list (a no-op). Every other refusal is an
/// explicit error: zero n/k, a storage too small for its declared shape, an
/// offset that overflows `i32`, or storages that are not the contiguous
/// packed slices the kernel indexes.
fn plan_fp32_gemv_grouped(
    tasks: &[F32GemvTask<'_>],
    block: usize,
) -> Result<Option<F32GemvGroupedPlan>> {
    let count = tasks.len();
    if count == 0 {
        return Ok(None);
    }
    let first = &tasks[0];
    let base = |s: &RocmStorage, what: &str| -> Result<u64> {
        s.device_ptr_u64().ok_or_else(|| {
            Error::Backend(format!(
                "fp32 gemv grouped: task 0 {what} has no device pointer"
            ))
        })
    };
    let (w_base, x_base, y_base) = (
        base(first.w, "w")?,
        base(first.x, "x")?,
        base(first.y, "y")?,
    );

    let mut descs = vec![0i32; 5 * count];
    let (mut wo, mut xo, mut yo) = (0usize, 0usize, 0usize);
    let mut max_n = 0usize;
    for (i, t) in tasks.iter().enumerate() {
        if t.n == 0 || t.k == 0 {
            return Err(Error::Shape(format!(
                "fp32 gemv grouped: task {i} has n={} k={} (both must be non-zero)",
                t.n, t.k
            )));
        }
        let w_elems = t
            .n
            .checked_mul(t.k)
            .ok_or_else(|| Error::Shape(format!("fp32 gemv grouped: task {i} n*k overflows")))?;
        for (what, bytes, need) in [
            ("w", t.w.bytes(), w_elems.checked_mul(4)),
            ("x", t.x.bytes(), t.k.checked_mul(4)),
            ("y", t.y.bytes(), t.n.checked_mul(4)),
        ] {
            let need = need.ok_or_else(|| {
                Error::Shape(format!(
                    "fp32 gemv grouped: task {i} {what} geometry overflows"
                ))
            })?;
            if bytes < need {
                return Err(Error::Shape(format!(
                    "fp32 gemv grouped: task {i} {what} has {bytes} B < {need} B (n={} k={})",
                    t.n, t.k
                )));
            }
        }
        // The kernel reads one packed buffer per operand: each task must be the
        // slice at its accumulated offset, not an unrelated allocation.
        let ptr = t.w.device_ptr_u64().ok_or_else(|| {
            Error::Backend(format!(
                "fp32 gemv grouped: task {i} w has no device pointer"
            ))
        })?;
        if ptr != w_base + (wo as u64) * 4 {
            return Err(Error::Backend(format!(
                "fp32 gemv grouped: task {i} w at {ptr:#x} is not the contiguous packed slice at {:#x} (offset {wo} elems)",
                w_base + (wo as u64) * 4
            )));
        }
        let ptr = t.x.device_ptr_u64().ok_or_else(|| {
            Error::Backend(format!(
                "fp32 gemv grouped: task {i} x has no device pointer"
            ))
        })?;
        if ptr != x_base + (xo as u64) * 4 {
            return Err(Error::Backend(format!(
                "fp32 gemv grouped: task {i} x at {ptr:#x} is not the contiguous packed slice at {:#x} (offset {xo} elems)",
                x_base + (xo as u64) * 4
            )));
        }
        let ptr = t.y.device_ptr_u64().ok_or_else(|| {
            Error::Backend(format!(
                "fp32 gemv grouped: task {i} y has no device pointer"
            ))
        })?;
        if ptr != y_base + (yo as u64) * 4 {
            return Err(Error::Backend(format!(
                "fp32 gemv grouped: task {i} y at {ptr:#x} is not the contiguous packed slice at {:#x} (offset {yo} elems)",
                y_base + (yo as u64) * 4
            )));
        }
        let to_i32 = |v: usize, what: &str| {
            i32::try_from(v)
                .map_err(|_| Error::Shape(format!("fp32 gemv grouped: {what} {v} exceeds i32")))
        };
        descs[i] = to_i32(t.n, "n")?;
        descs[count + i] = to_i32(t.k, "k")?;
        descs[2 * count + i] = to_i32(wo, "w offset")?;
        descs[3 * count + i] = to_i32(xo, "x offset")?;
        descs[4 * count + i] = to_i32(yo, "y offset")?;
        wo += w_elems;
        xo += t.k;
        yo += t.n;
        max_n = max_n.max(t.n);
    }
    let ((gx, gy, gz), (bx, by, bz)) =
        crate::kernels::moe_grouped_run::grouped_gemv_launch(count, max_n, block);
    let dim = |v: usize, what: &str| {
        u32::try_from(v)
            .map_err(|_| Error::Shape(format!("fp32 gemv grouped: {what} {v} exceeds u32")))
    };
    Ok(Some(F32GemvGroupedPlan {
        grid: HipDim3::new(dim(gx, "grid.x")?, dim(gy, "grid.y")?, dim(gz, "grid.z")?),
        block: HipDim3::new(
            dim(bx, "block.x")?,
            dim(by, "block.y")?,
            dim(bz, "block.z")?,
        ),
        w: w_base as *mut c_void,
        x: x_base as *mut c_void,
        y: y_base as *mut c_void,
        tasks: count,
        descs,
    }))
}

impl RocmDevice {
    /// Run the per-layer small fp32 projections (router / gate / alpha / beta /
    /// hc) as ONE grouped GEMV launch (WS2a T2.7).
    ///
    /// An empty task list is a no-op. A task whose declared `n`/`k` does not
    /// fit its storage, or whose storages are not contiguous packed slices,
    /// is an explicit error - see [`F32GemvTask`].
    pub fn launch_fp32_gemv_grouped(&self, tasks: &[F32GemvTask<'_>]) -> Result<()> {
        let Some(plan) = plan_fp32_gemv_grouped(tasks, 256)? else {
            return Ok(());
        };
        let desc_bytes = plan.descs.len() * std::mem::size_of::<i32>();
        // The descriptor buffer is retained and grow-only: the kernel reads it
        // asynchronously, so it must outlive this call, and reusing ONE buffer
        // is what makes the next launch's copy ordered after this kernel by
        // the launch stream. The lock serialises the copy+launch pair across
        // threads sharing this device.
        let mut desc_lock = self
            .grouped_gemv_desc
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let too_small = desc_lock
            .as_ref()
            .map(|s| s.bytes() < desc_bytes)
            .unwrap_or(true);
        if too_small {
            *desc_lock = Some(RocmStorage::alloc_gpu(
                &Shape::new(vec![desc_bytes]),
                DType {
                    arith: ArithType::U8,
                    storage: DTypeStorage::Native,
                },
                &self.allocator,
                self.ordinal,
            )?);
        }
        let desc_ptr = desc_lock
            .as_ref()
            .and_then(|s| s.device_ptr)
            .ok_or_else(|| {
                Error::Backend("fp32 gemv grouped: descriptor buffer has no device pointer".into())
            })?;

        let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.default_stream;
        // Host -> pinned ring -> device. The ring's event chain orders this
        // copy against the previous staged copy, and the stream orders it
        // against the previous kernel that read the descriptor buffer.
        let desc_bytes_host =
            unsafe { std::slice::from_raw_parts(plan.descs.as_ptr() as *const u8, desc_bytes) };
        let (src, pinned) = crate::memory::pinned::stage_h2d_pinned(self.ordinal, desc_bytes_host);
        if !pinned {
            // Pageable async H2D is unsafe (the source can die before the copy
            // reads it) and the oversized fallback would silently take it.
            return Err(Error::Backend(format!(
                "fp32 gemv grouped: {desc_bytes} B of task descriptors exceed the pinned stage ring; split the launch"
            )));
        }
        let _ev = crate::memory::pinned::h2d_stage_order_event(self.ordinal, stream)?;
        crate::memory::storage::count_h2d();
        check_hip("fp32 gemv grouped desc H2D", unsafe {
            crate::hipMemcpyAsync(
                desc_ptr as *mut c_void,
                src as *const c_void,
                desc_bytes,
                HipMemcpyKind::HostToDevice,
                stream,
            )
        })?;
        crate::memory::pinned::h2d_stage_record(self.ordinal, stream)?;

        let count = plan.tasks;
        let mut w = plan.w;
        let mut x = plan.x;
        let mut y = plan.y;
        let mut p_n = desc_ptr as *mut u8 as *mut c_void;
        let mut p_k = unsafe { (desc_ptr as *mut u8).add(count * 4) } as *mut c_void;
        let mut p_wo = unsafe { (desc_ptr as *mut u8).add(2 * count * 4) } as *mut c_void;
        let mut p_xo = unsafe { (desc_ptr as *mut u8).add(3 * count * 4) } as *mut c_void;
        let mut p_yo = unsafe { (desc_ptr as *mut u8).add(4 * count * 4) } as *mut c_void;
        let mut tasks_i = i32::try_from(count).map_err(|_| {
            Error::Shape(format!("fp32 gemv grouped: task count {count} exceeds i32"))
        })?;
        self.launch_from_source(
            crate::kernels::moe_grouped_run::KERNEL_SOURCE,
            "grim_fp32_gemv_grouped",
            plan.grid,
            plan.block,
            &mut [
                arg(&mut w),
                arg(&mut x),
                arg(&mut y),
                arg(&mut p_n),
                arg(&mut p_k),
                arg(&mut p_wo),
                arg(&mut p_xo),
                arg(&mut p_yo),
                arg(&mut tasks_i),
            ],
        )?;
        drop(desc_lock);
        Ok(())
    }
}

#[cfg(test)]
mod grouped_gemv_plan_tests {
    use super::*;

    /// A storage handle with a fake device pointer: the plan only reads
    /// metadata, it never touches the memory.
    fn fake(ptr: u64, bytes: usize) -> RocmStorage {
        RocmStorage {
            uid: 0,
            device_ptr: Some(ptr),
            bytes,
            shape: Shape::new(vec![bytes / 4]),
            dtype: crate::dtype_f32(),
            provenance: crate::QuantProvenance::GrimNative,
            ordinal: 0,
            allocator: std::sync::Arc::new(crate::RocmCachingAllocator::new(0, 0)),
            managed: false,
            alias: true,
            released: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Three contiguous tasks: w at 0x1000 (sizes n*k), x at 0x8000 (k), y at
    /// 0x9000 (n).
    #[test]
    fn empty_task_list_is_a_no_op() {
        assert!(plan_fp32_gemv_grouped(&[], 256).unwrap().is_none());
    }

    /// A declared n/k that does not fit its storage is refused by name.
    #[test]
    fn mismatched_n_k_is_an_explicit_error() {
        // w too small for the declared n*k.
        let w_small = fake(0x1000, 8 * 4 * 4);
        let x = fake(0x8000, 32);
        let y = fake(0x9000, 32);
        let task = F32GemvTask {
            w: &w_small,
            x: &x,
            y: &y,
            n: 8,
            k: 8,
        };
        let err = plan_fp32_gemv_grouped(&[task], 256)
            .unwrap_err()
            .to_string();
        assert!(err.contains("task 0 w"), "{err}");
        let w = fake(0x2000, 4096);
        // x too small for the declared k.
        let task = F32GemvTask {
            w: &w,
            x: &x,
            y: &y,
            n: 8,
            k: 9,
        };
        let err = plan_fp32_gemv_grouped(&[task], 256)
            .unwrap_err()
            .to_string();
        assert!(err.contains("task 0 x"), "{err}");
        // y too small for the declared n.
        let task = F32GemvTask {
            w: &w,
            x: &x,
            y: &y,
            n: 9,
            k: 8,
        };
        let err = plan_fp32_gemv_grouped(&[task], 256)
            .unwrap_err()
            .to_string();
        assert!(err.contains("task 0 y"), "{err}");
        // zero dimensions are refused too.
        let task = F32GemvTask {
            w: &w,
            x: &x,
            y: &y,
            n: 0,
            k: 4,
        };
        assert!(plan_fp32_gemv_grouped(&[task], 256).is_err());
    }

    /// Non-contiguous task storages are refused: the kernel indexes one
    /// packed buffer per operand.
    #[test]
    fn non_contiguous_tasks_are_refused() {
        let (w0, x0, y0) = (
            fake(0x1000, 4 * 4 * 4),
            fake(0x8000, 4 * 4),
            fake(0x9000, 4 * 4),
        );
        // Second task's w is not at w0 + 16 elements.
        let w1 = fake(0x5000, 4 * 4 * 4);
        let x1 = fake(0x8010, 4 * 4);
        let y1 = fake(0x9010, 4 * 4);
        let tasks = [
            F32GemvTask {
                w: &w0,
                x: &x0,
                y: &y0,
                n: 4,
                k: 4,
            },
            F32GemvTask {
                w: &w1,
                x: &x1,
                y: &y1,
                n: 4,
                k: 4,
            },
        ];
        let err = plan_fp32_gemv_grouped(&tasks, 256).unwrap_err().to_string();
        assert!(err.contains("not the contiguous packed slice"), "{err}");
    }

    /// A valid multi-task plan: one block-row per task, one wave per column
    /// tile, and offsets that accumulate in task order.
    #[test]
    fn valid_tasks_accumulate_offsets() {
        let (w0, x0, y0) = (
            fake(0x1000, 8 * 4 * 4),
            fake(0x8000, 4 * 4),
            fake(0x9000, 8 * 4),
        );
        let w1 = fake(0x1000 + 8 * 4 * 4, 16 * 4 * 4);
        let x1 = fake(0x8000 + 4 * 4, 4 * 4);
        let y1 = fake(0x9000 + 8 * 4, 16 * 4);
        let tasks = [
            F32GemvTask {
                w: &w0,
                x: &x0,
                y: &y0,
                n: 8,
                k: 4,
            },
            F32GemvTask {
                w: &w1,
                x: &x1,
                y: &y1,
                n: 16,
                k: 4,
            },
        ];
        let plan = plan_fp32_gemv_grouped(&tasks, 256).unwrap().expect("plan");
        assert_eq!(plan.tasks, 2);
        assert_eq!(
            (plan.grid.x, plan.grid.y),
            (1, 2),
            "one block-row per task, one column tile"
        );
        assert_eq!(plan.block.x, 256);
        assert_eq!(&plan.descs[0..2], &[8, 16], "task_n");
        assert_eq!(&plan.descs[2..4], &[4, 4], "task_k");
        assert_eq!(&plan.descs[4..6], &[0, 32], "task_wo (elements)");
        assert_eq!(&plan.descs[6..8], &[0, 4], "task_xo");
        assert_eq!(&plan.descs[8..10], &[0, 8], "task_yo");
    }
}

#[cfg(test)]
mod env_latch_tests {
    // Counted bypass: knobs toggled at runtime by existing parity tests
    // (GRIM_DOT_GEMV, GRIM_IQ_MMQ_PREFILL, GRIM_DECODE_W4A4, GRIM_STREAMK,
    // GRIM_STREAMK_SPLITS) deliberately stay unlatched here. A latch freezes
    // the first value, and those tests set both values in one process; a
    // reset hook would have to live in test files this lane does not own.
    use crate::device::util::{env_read_count, env_read_count_lock, knobs, reset_env_read_counts};

    /// T1.6b: a repeated per-projection probe reads `GRIM_WMMA_W4A8` once.
    #[test]
    fn wmma_w4a8_probe_reads_env_once() {
        let _count_lock = env_read_count_lock();
        reset_env_read_counts();
        for _ in 0..64 {
            let _ = crate::RocmDevice::wmma_w4a8_iu8_enabled();
        }
        assert!(knobs::GRIM_WMMA_W4A8.is_initialized());
        assert!(
            env_read_count("GRIM_WMMA_W4A8") <= 1,
            "GRIM_WMMA_W4A8 read {} times",
            env_read_count("GRIM_WMMA_W4A8")
        );
        let once = env_read_count("GRIM_WMMA_W4A8");
        for _ in 0..64 {
            let _ = crate::RocmDevice::wmma_w4a8_iu8_enabled();
        }
        assert_eq!(
            env_read_count("GRIM_WMMA_W4A8"),
            once,
            "repeated dispatch must not re-read the environment"
        );
    }
}
