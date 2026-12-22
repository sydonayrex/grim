//! Attention operations for `CudaDevice`.

use std::ffi::c_void;

use grim_tensor::backend::ComputeHandle;
use grim_tensor::dtype::{ArithType, DType};
use grim_tensor::dtype::Storage as DTypeStorage;
use grim_tensor::error::{Error, Result};
use grim_tensor::{AttentionOps, BackendStorage, Shape};

use crate::device::cuda_device::CudaDevice;
use crate::device::handles::{
    CUfunction, CudaHandle, cuLaunchKernel, cuModuleGetFunction, cudaStreamSynchronize,
    cudaSuccess,
};
use crate::device::jit_cache::compile_and_load_kernel;
use crate::kernels::registry::KernelId;
use crate::memory::storage::CudaStorage;

impl CudaDevice {
    /// Fused QKV attention (Phase-1, mirrors `RocmDevice::qkv_attention`).
    /// Parameters (q: [S, H, D], k/v: [kv_S, kv_H, D], f32).
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out: &Shape,
        out_max: Option<&dyn BackendStorage>,
        out_sum: Option<&dyn BackendStorage>,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        // The kernel applies the window per query row (max(0, abs_i - w + 1)),
        // so pass the window size itself, not a precomputed lower bound.
        let window_i: i32 = window.map(|w| w as i32).unwrap_or(0);

        let out_dims = out.dims();
        let (seq_len, num_heads, head_dim) = if out_dims.len() == 3 {
            (out_dims[0], out_dims[1], out_dims[2])
        } else if out_dims.len() == 2 {
            let seq_len = out_dims[0];
            let hidden_dim = out_dims[1];
            let q_dims = q.shape().dims();
            let head_dim = if q_dims.len() == 3 {
                q_dims[2]
            } else if q_dims.len() == 2 && num_kv_heads > 0 {
                q_dims[1] / num_kv_heads
            } else {
                hidden_dim / num_kv_heads.max(1)
            };
            if head_dim == 0 {
                return Err(Error::Shape(
                    "qkv_attention head_dim resolved to zero; malformed model dimension".into(),
                ));
            }
            let num_heads = hidden_dim / head_dim;
            (seq_len, num_heads, head_dim)
        } else {
            return Err(Error::Shape(
                "qkv_attention expects 2-D [seq_len, hidden_dim] or 3-D [seq_len, num_heads, head_dim] output shape".into(),
            ));
        };
        if num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err(Error::Shape(
                "qkv_attention: zero-sized num_heads / num_kv_heads / head_dim".into(),
            ));
        }
        if num_heads % num_kv_heads != 0 {
            return Err(Error::Shape(format!(
                "qkv_attention: num_heads ({num_heads}) must be a multiple of num_kv_heads ({num_kv_heads})"
            )));
        }
        if head_dim > 256 {
            return Err(Error::Shape(format!(
                "qkv_attention: head_dim <= 256 supported (got {head_dim})"
            )));
        }

        let q_s = q
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("qkv_attention q is not CudaStorage".into()))?;
        let k_s = k
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("qkv_attention k is not CudaStorage".into()))?;
        let v_s = v
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("qkv_attention v is not CudaStorage".into()))?;
        Self::ensure_f32_input("qkv_attention q", q_s)?;
        Self::ensure_f32_input("qkv_attention k", k_s)?;
        Self::ensure_f32_input("qkv_attention v", v_s)?;

        // The kernel does not produce attention statistics; silently ignoring
        // the request would hand back unfilled buffers, so refuse it.
        if out_max.is_some() || out_sum.is_some() {
            return Err(Error::Unimplemented(
                "qkv_attention: out_max/out_sum are not produced by the CUDA kernel".into(),
            ));
        }

        let out_storage = CudaStorage::alloc_gpu(out, DType::F32, self.ordinal)?;
        let inv_sqrt_d: f32 = 1.0 / (head_dim as f32).sqrt();

        let mut q_ptr = Self::dev_ptr_or_err("qkv_attention q", q_s)?;
        let mut k_ptr = Self::dev_ptr_or_err("qkv_attention k", k_s)?;
        let mut v_ptr = Self::dev_ptr_or_err("qkv_attention v", v_s)?;
        let mut out_ptr = Self::dev_ptr_or_err("qkv_attention out", &out_storage)?;
        let mut max_ptr: u64 = 0;
        let mut sum_ptr: u64 = 0;
        let mut num_heads_i = num_heads as i32;
        let mut num_kv_heads_i = num_kv_heads as i32;
        let mut head_dim_i = head_dim as i32;
        let mut seq_len_i = seq_len as i32;
        let mut kv_seq_len_i = kv_seq_len as i32;
        let mut cache_offset_i = cache_offset as i32;
        let mut inv_sqrt_d_val = inv_sqrt_d;
        let mut window_lo_val = window_i;
        let mut softcap_val: f32 = 0.0f32;
        let mut alibi_slopes_ptr: *mut c_void = std::ptr::null_mut();
        let mut has_alibi_val: i32 = 0;

        let mut args: [*mut c_void; 17] = [
            &mut q_ptr as *mut *mut c_void as *mut c_void,
            &mut k_ptr as *mut *mut c_void as *mut c_void,
            &mut v_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut max_ptr as *mut u64 as *mut c_void,
            &mut sum_ptr as *mut u64 as *mut c_void,
            &mut num_heads_i as *mut i32 as *mut c_void,
            &mut num_kv_heads_i as *mut i32 as *mut c_void,
            &mut head_dim_i as *mut i32 as *mut c_void,
            &mut seq_len_i as *mut i32 as *mut c_void,
            &mut kv_seq_len_i as *mut i32 as *mut c_void,
            &mut cache_offset_i as *mut i32 as *mut c_void,
            &mut inv_sqrt_d_val as *mut f32 as *mut c_void,
            &mut window_lo_val as *mut i32 as *mut c_void,
            &mut softcap_val as *mut f32 as *mut c_void,
            &mut alibi_slopes_ptr as *mut *mut c_void as *mut c_void,
            &mut has_alibi_val as *mut i32 as *mut c_void,
        ];

        let module = compile_and_load_kernel(KernelId::QKV_ATTENTION.source(), self.ordinal)?;

        // FP16 tensor-core path for plain causal/window dense attention:
        // sm_80+, head_dim a 32-multiple within the kernel's register budget,
        // and at least one full 16-row MMA tile. softcap and ALiBi never reach
        // this entry, so the scalar kernel stays their only path.
        // `GRIM_CUDA_ATTN_MMA=0/1` forces the choice (timing tests).
        let mma_eligible = self.caps().compute_major >= 8
            && head_dim <= 128
            && head_dim % 32 == 0;
        let use_mma = mma_eligible
            && match std::env::var("GRIM_CUDA_ATTN_MMA").as_deref() {
                Ok("0") => false,
                Ok("1") => true,
                _ => seq_len >= 16,
            };

        if use_mma {
            // One block per (128 query rows, head): 8 warps of one m16 row tile.
            let hd_pad = head_dim + 8;
            let smem_bytes = 3 * 32 * hd_pad * 2; // K, V and the V residual, 32 rows each
            let mut args_mma: [*mut c_void; 12] = [
                &mut q_ptr as *mut *mut c_void as *mut c_void,
                &mut k_ptr as *mut *mut c_void as *mut c_void,
                &mut v_ptr as *mut *mut c_void as *mut c_void,
                &mut out_ptr as *mut *mut c_void as *mut c_void,
                &mut num_heads_i as *mut i32 as *mut c_void,
                &mut num_kv_heads_i as *mut i32 as *mut c_void,
                &mut head_dim_i as *mut i32 as *mut c_void,
                &mut seq_len_i as *mut i32 as *mut c_void,
                &mut kv_seq_len_i as *mut i32 as *mut c_void,
                &mut cache_offset_i as *mut i32 as *mut c_void,
                &mut inv_sqrt_d_val as *mut f32 as *mut c_void,
                &mut window_lo_val as *mut i32 as *mut c_void,
            ];
            let mut func: CUfunction = std::ptr::null_mut();
            unsafe {
                // MMA kernel is a dense-path helper in the same source unit;
                // its symbol is derived from the registered kernel's name.
                let mma_symbol = format!("{}_mma", KernelId::QKV_ATTENTION.name());
                let func_name = std::ffi::CString::new(mma_symbol.as_str())
                    .map_err(|e| Error::Backend(format!("invalid kernel name: {e}")))?;
                let res = cuModuleGetFunction(&mut func, module, func_name.as_ptr());
                if res != 0 {
                    return Err(Error::Backend(format!(
                        "cuModuleGetFunction({mma_symbol}) failed: {res}"
                    )));
                }
                let launch_res = cuLaunchKernel(
                    func,
                    seq_len.div_ceil(128) as u32,
                    num_heads as u32,
                    1,
                    256,
                    1,
                    1,
                    smem_bytes as u32,
                    self.stream(),
                    args_mma.as_mut_ptr() as *mut *mut c_void,
                    std::ptr::null_mut(),
                );
                if launch_res != 0 {
                    return Err(Error::Backend(format!(
                        "cuLaunchKernel({mma_symbol}) failed: {launch_res}"
                    )));
                }
            }
            let compute_handle = Box::new(CudaHandle::new(self.stream(), self.ordinal));
            return Ok((Box::new(out_storage), compute_handle));
        }

        let mut func: CUfunction = std::ptr::null_mut();
        unsafe {
            let func_name = std::ffi::CString::new(KernelId::QKV_ATTENTION.name())
                .map_err(|e| Error::Backend(format!("invalid kernel name: {e}")))?;
            let res = cuModuleGetFunction(&mut func, module, func_name.as_ptr());
            if res != 0 {
                return Err(Error::Backend(format!(
                    "cuModuleGetFunction({}) failed: {res}",
                    KernelId::QKV_ATTENTION.name()
                )));
            }
            let launch_res = cuLaunchKernel(
                func,
                seq_len as u32,
                num_heads as u32,
                1,
                256,
                1,
                1,
                0,
                self.stream(),
                args.as_mut_ptr() as *mut *mut c_void,
                std::ptr::null_mut(),
            );
            if launch_res != 0 {
                return Err(Error::Backend(format!(
                    "cuLaunchKernel({}) failed: {launch_res}",
                    KernelId::QKV_ATTENTION.name()
                )));
            }
        }
        let compute_handle = Box::new(CudaHandle::new(self.stream(), self.ordinal));
        Ok((Box::new(out_storage), compute_handle))
    }

    /// Shared geometry for the dense-arena quantized-KV attention variants:
    /// resolves `[seq_len, num_heads, head_dim]` from the two accepted
    /// out_shape spellings and validates the GQA / head-dim contract.
    fn quantized_attention_geometry(
        label: &str,
        k_codes_shape: &Shape,
        num_kv_heads: usize,
        out_shape: &Shape,
    ) -> Result<(usize, usize, usize)> {
        let dims = out_shape.dims();
        let (seq_len, num_heads, head_dim) = if dims.len() == 3 {
            (dims[0], dims[1], dims[2])
        } else if dims.len() == 2 {
            // The flat spelling recovers head_dim from the K arena (its last
            // axis is head_dim in 3-D, or num_kv_heads*head_dim in 2-D) -
            // never from the query width, which under GQA is wider.
            let k_dims = k_codes_shape.dims();
            let head_dim = match k_dims.len() {
                3 => k_dims[2],
                2 if num_kv_heads > 0 => k_dims[1] / num_kv_heads,
                _ => {
                    return Err(Error::Shape(format!(
                        "{label}: cannot derive head_dim from the K codes arena"
                    )));
                }
            };
            if head_dim == 0 || dims[1] % head_dim != 0 {
                return Err(Error::Shape(format!(
                    "{label}: out width {} is not a whole number of head_dim {head_dim}",
                    dims[1]
                )));
            }
            (dims[0], dims[1] / head_dim, head_dim)
        } else {
            return Err(Error::Shape(format!(
                "{label}: out_shape must be [seq, heads, dim] or [seq, heads*dim], got {dims:?}"
            )));
        };
        if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(Error::Shape(format!(
                "{label}: num_heads ({num_heads}) must be a positive multiple of num_kv_heads ({num_kv_heads})"
            )));
        }
        if head_dim == 0 || head_dim > 256 {
            return Err(Error::Shape(format!(
                "{label}: head_dim {head_dim} not in 1..=256"
            )));
        }
        Ok((seq_len, num_heads, head_dim))
    }

    /// Downcasts a U8 arena argument and returns its device pointer.
    fn u8_dev_ptr(name: &str, storage: &dyn BackendStorage) -> Result<*mut c_void> {
        let st = storage
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend(format!("{name} is not CudaStorage")))?;
        if st.dtype.arith != ArithType::U8 {
            return Err(Error::DTypeMismatch(format!(
                "{name}: expected U8 arena, got {:?}",
                st.dtype
            )));
        }
        Self::dev_ptr_or_err(name, st)
    }

    /// Downcasts an f32 argument, checks its dtype and returns its device pointer.
    fn f32_dev_ptr(name: &str, storage: &dyn BackendStorage) -> Result<*mut c_void> {
        let st = storage
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend(format!("{name} is not CudaStorage")))?;
        Self::ensure_f32_input(name, st)?;
        Self::dev_ptr_or_err(name, st)
    }

    /// Launches one of the packed-width dense KV readers (i8 / i4 / i2v4).
    /// Returns the flat `[seq_len, num_heads*head_dim]` f32 output.
    #[allow(clippy::too_many_arguments)]
    fn launch_packed_kv_attention(
        &self,
        label: &str,
        kid: KernelId,
        q: &dyn BackendStorage,
        k_codes: &dyn BackendStorage,
        k_scales: &dyn BackendStorage,
        v_codes: &dyn BackendStorage,
        v_scales: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
        k_bits: i32,
        v_bits: i32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let (seq_len, num_heads, head_dim) =
            Self::quantized_attention_geometry(label, k_codes.shape(), num_kv_heads, out_shape)?;

        for (side, bits) in [("k", k_bits), ("v", v_bits)] {
            let elems_per_byte = (8 / bits) as usize;
            if (num_kv_heads * head_dim) % elems_per_byte != 0 {
                return Err(Error::Shape(format!(
                    "{label}: {side} arena row width {} is not a whole number of \
                     {elems_per_byte}-element packed bytes",
                    num_kv_heads * head_dim
                )));
            }
        }

        let mut q_ptr = Self::f32_dev_ptr(&format!("{label} q"), q)?;
        let mut k_ptr = Self::u8_dev_ptr(&format!("{label} k_codes"), k_codes)?;
        let mut ks_ptr = Self::f32_dev_ptr(&format!("{label} k_scales"), k_scales)?;
        let mut v_ptr = Self::u8_dev_ptr(&format!("{label} v_codes"), v_codes)?;
        let mut vs_ptr = Self::f32_dev_ptr(&format!("{label} v_scales"), v_scales)?;

        let out_storage = CudaStorage::alloc_gpu(
            &Shape::new(vec![seq_len, num_heads * head_dim]),
            DType::F32,
            self.ordinal,
        )?;
        let mut out_ptr = Self::dev_ptr_or_err(&format!("{label} out"), &out_storage)?;

        let mut nh = num_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sl = seq_len as i32;
        let mut ksl = kv_seq_len as i32;
        let mut co = cache_offset as i32;
        let mut isd = 1.0f32 / (head_dim as f32).sqrt();
        let mut wlo = match window {
            None => 0i32,
            Some(w) => (cache_offset as usize).saturating_sub(w.saturating_sub(1)) as i32,
        };
        let mut kb = k_bits;
        let mut vb = v_bits;

        let mut args: [*mut c_void; 16] = [
            &mut q_ptr as *mut *mut c_void as *mut c_void,
            &mut k_ptr as *mut *mut c_void as *mut c_void,
            &mut ks_ptr as *mut *mut c_void as *mut c_void,
            &mut v_ptr as *mut *mut c_void as *mut c_void,
            &mut vs_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut nkv as *mut i32 as *mut c_void,
            &mut hd as *mut i32 as *mut c_void,
            &mut sl as *mut i32 as *mut c_void,
            &mut ksl as *mut i32 as *mut c_void,
            &mut co as *mut i32 as *mut c_void,
            &mut isd as *mut f32 as *mut c_void,
            &mut wlo as *mut i32 as *mut c_void,
            &mut kb as *mut i32 as *mut c_void,
            &mut vb as *mut i32 as *mut c_void,
        ];

        let handle = self.launch_kernel_config(
            kid,
            (seq_len as u32, num_heads as u32, 1),
            (256, 1, 1),
            0,
            &mut args,
        )?;
        Ok((Box::new(out_storage), handle))
    }
}

impl AttentionOps for CudaDevice {
    fn qkv_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
        out_max: Option<&dyn BackendStorage>,
        out_sum: Option<&dyn BackendStorage>,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        CudaDevice::qkv_attention(
            self,
            q,
            k,
            v,
            num_kv_heads,
            kv_seq_len,
            cache_offset,
            window,
            out_shape,
            out_max,
            out_sum,
        )
    }

    fn qkv_attention_paged(
        &self,
        q: &dyn BackendStorage,
        block_tables: &dyn BackendStorage,
        k_pages: &dyn BackendStorage,
        v_pages: &dyn BackendStorage,
        num_kv_heads: usize,
        max_blocks: usize,
        page_size: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let q_s = q
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("qkv_attention_paged: q is not CudaStorage".into()))?;
        let bt_s = block_tables
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("qkv_attention_paged: block_tables is not CudaStorage".into())
            })?;
        let k_s = k_pages
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("qkv_attention_paged: k_pages is not CudaStorage".into())
            })?;
        let v_s = v_pages
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("qkv_attention_paged: v_pages is not CudaStorage".into())
            })?;

        if q_s.device_ptr.is_none()
            || bt_s.device_ptr.is_none()
            || k_s.device_ptr.is_none()
            || v_s.device_ptr.is_none()
        {
            return Err(Error::Backend(
                "qkv_attention_paged: inputs lack a valid device pointer".into(),
            ));
        }
        Self::ensure_f32_input("qkv_attention_paged q", q_s)?;
        Self::ensure_f32_input("qkv_attention_paged k_pages", k_s)?;
        Self::ensure_f32_input("qkv_attention_paged v_pages", v_s)?;
        if page_size == 0 || max_blocks == 0 {
            return Err(Error::Shape(
                "qkv_attention_paged: page_size and max_blocks must be non-zero".into(),
            ));
        }
        // The kernel walks `block_tables[.., j / page_size]` for j < kv_seq_len;
        // a longer sequence would read past the table.
        if kv_seq_len > max_blocks.saturating_mul(page_size) {
            return Err(Error::Shape(format!(
                "qkv_attention_paged: kv_seq_len {kv_seq_len} exceeds the block table capacity {}",
                max_blocks.saturating_mul(page_size)
            )));
        }

        let out_dims = out_shape.dims();
        let (batch, num_heads, head_dim) = if out_dims.len() == 3 {
            (out_dims[0], out_dims[1], out_dims[2])
        } else if out_dims.len() == 2 {
            (1, out_dims[0], out_dims[1])
        } else {
            return Err(Error::Shape(format!(
                "qkv_attention_paged: unsupported out_shape {out_dims:?}"
            )));
        };
        if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(Error::Shape(format!(
                "qkv_attention_paged: num_heads ({num_heads}) must be a positive multiple of num_kv_heads ({num_kv_heads})"
            )));
        }
        if head_dim == 0 || head_dim > 256 {
            return Err(Error::Shape(format!(
                "qkv_attention_paged: head_dim {head_dim} not in 1..=256"
            )));
        }

        let window_lo_i: i32 = match window {
            None => 0,
            Some(w) => (cache_offset as usize).saturating_sub(w.saturating_sub(1)) as i32,
        };

        let out_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();

        // Split-K geometry: 512 KV rows per split keeps each block's serial
        // walk bounded while the grid grows with context, capped at 64 splits
        // (the Basalt `kDecSplits` bound) to bound the partial buffer and the
        // merge cost. `kv_seq_len <= 512` keeps `splits == 1`, which
        // reproduces the historical single-block arithmetic bit-for-bit.
        let splits = kv_seq_len.div_ceil(512).clamp(1, 64);
        let partial_elems = splits * batch * num_heads * (head_dim + 2);
        let partial_storage = CudaStorage::alloc_gpu(
            &Shape::new(vec![partial_elems]),
            DType::F32,
            self.ordinal,
        )?;

        let mut q_ptr = Self::dev_ptr_or_err("qkv_attention_paged q", q_s)?;
        let mut bt_ptr = Self::dev_ptr_or_err("qkv_attention_paged bt", bt_s)?;
        let mut k_ptr = Self::dev_ptr_or_err("qkv_attention_paged k", k_s)?;
        let mut v_ptr = Self::dev_ptr_or_err("qkv_attention_paged v", v_s)?;
        let mut out_ptr = Self::dev_ptr_or_err("qkv_attention_paged out", &out_storage)?;
        let mut partial_ptr =
            Self::dev_ptr_or_err("qkv_attention_paged partial", &partial_storage)?;

        let mut num_heads_i = num_heads as i32;
        let mut num_kv_heads_i = num_kv_heads as i32;
        let mut head_dim_i = head_dim as i32;
        let mut max_blocks_i = max_blocks as i32;
        let mut page_size_i = page_size as i32;
        let mut kv_seq_len_i = kv_seq_len as i32;
        let mut cache_offset_i = cache_offset as i32;
        let mut inv_sqrt_d_val = inv_sqrt_d;
        let mut window_lo_val = window_lo_i;
        let mut splits_i = splits as i32;

        let mut args: [*mut c_void; 16] = [
            &mut q_ptr as *mut *mut c_void as *mut c_void,
            &mut bt_ptr as *mut *mut c_void as *mut c_void,
            &mut k_ptr as *mut *mut c_void as *mut c_void,
            &mut v_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut partial_ptr as *mut *mut c_void as *mut c_void,
            &mut num_heads_i as *mut i32 as *mut c_void,
            &mut num_kv_heads_i as *mut i32 as *mut c_void,
            &mut head_dim_i as *mut i32 as *mut c_void,
            &mut max_blocks_i as *mut i32 as *mut c_void,
            &mut page_size_i as *mut i32 as *mut c_void,
            &mut kv_seq_len_i as *mut i32 as *mut c_void,
            &mut cache_offset_i as *mut i32 as *mut c_void,
            &mut inv_sqrt_d_val as *mut f32 as *mut c_void,
            &mut window_lo_val as *mut i32 as *mut c_void,
            &mut splits_i as *mut i32 as *mut c_void,
        ];

        let module = compile_and_load_kernel(KernelId::QKV_ATTENTION_PAGED.source(), self.ordinal)?;
        let mut func: CUfunction = std::ptr::null_mut();
        let mut merge_func: CUfunction = std::ptr::null_mut();
        unsafe {
            let func_name = std::ffi::CString::new(KernelId::QKV_ATTENTION_PAGED.name())
                .map_err(|e| Error::Backend(format!("invalid kernel name: {e}")))?;
            let res = cuModuleGetFunction(&mut func, module, func_name.as_ptr());
            if res != 0 {
                return Err(Error::Backend(format!(
                    "cuModuleGetFunction({}) failed: {res}",
                    KernelId::QKV_ATTENTION_PAGED.name()
                )));
            }
            // The merge kernel is a paged-only helper living in the same
            // source unit; it has no KernelId of its own (the registry is
            // integrator-owned), so its symbol is derived from the registered
            // main kernel's name instead of a raw literal.
            let merge_symbol = format!("{}_merge", KernelId::QKV_ATTENTION_PAGED.name());
            let merge_name = std::ffi::CString::new(merge_symbol.as_str())
                .map_err(|e| Error::Backend(format!("invalid merge kernel name: {e}")))?;
            let res = cuModuleGetFunction(&mut merge_func, module, merge_name.as_ptr());
            if res != 0 {
                return Err(Error::Backend(format!(
                    "cuModuleGetFunction({merge_symbol}) failed: {res}"
                )));
            }
            let launch_res = cuLaunchKernel(
                func,
                batch as u32,
                num_heads as u32,
                splits as u32,
                256,
                1,
                1,
                0,
                self.stream(),
                args.as_mut_ptr() as *mut *mut c_void,
                std::ptr::null_mut(),
            );
            if launch_res != 0 {
                return Err(Error::Backend(format!(
                    "cuLaunchKernel({}) failed: {launch_res}",
                    KernelId::QKV_ATTENTION_PAGED.name()
                )));
            }

            let mut batch_i = batch as i32;
            let mut merge_args: [*mut c_void; 6] = [
                &mut partial_ptr as *mut *mut c_void as *mut c_void,
                &mut out_ptr as *mut *mut c_void as *mut c_void,
                &mut num_heads_i as *mut i32 as *mut c_void,
                &mut head_dim_i as *mut i32 as *mut c_void,
                &mut batch_i as *mut i32 as *mut c_void,
                &mut splits_i as *mut i32 as *mut c_void,
            ];
            let merge_res = cuLaunchKernel(
                merge_func,
                batch as u32,
                num_heads as u32,
                1,
                256,
                1,
                1,
                0,
                self.stream(),
                merge_args.as_mut_ptr() as *mut *mut c_void,
                std::ptr::null_mut(),
            );
            if merge_res != 0 {
                return Err(Error::Backend(format!(
                    "cuLaunchKernel(grim_qkv_attention_paged_merge) failed: {merge_res}"
                )));
            }
        }

        // The partial buffer returns to the device pool at scope exit; the
        // block is only reused by later stream-ordered work.
        drop(partial_storage);

        Ok((
            Box::new(out_storage),
            Box::new(CudaHandle::new(self.stream(), self.ordinal)),
        ))
    }

    fn qkv_attention_i8(
        &self,
        q: &dyn BackendStorage,
        k_codes: &dyn BackendStorage,
        k_scales: &dyn BackendStorage,
        v_codes: &dyn BackendStorage,
        v_scales: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.launch_packed_kv_attention(
            "qkv_attention_i8",
            KernelId::QKV_ATTENTION_I8,
            q,
            k_codes,
            k_scales,
            v_codes,
            v_scales,
            num_kv_heads,
            kv_seq_len,
            cache_offset,
            window,
            out_shape,
            8,
            8,
        )
    }

    fn qkv_attention_i4(
        &self,
        q: &dyn BackendStorage,
        k_codes: &dyn BackendStorage,
        k_scales: &dyn BackendStorage,
        v_codes: &dyn BackendStorage,
        v_scales: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.launch_packed_kv_attention(
            "qkv_attention_i4",
            KernelId::QKV_ATTENTION_I4,
            q,
            k_codes,
            k_scales,
            v_codes,
            v_scales,
            num_kv_heads,
            kv_seq_len,
            cache_offset,
            window,
            out_shape,
            4,
            4,
        )
    }

    fn qkv_attention_i2v4(
        &self,
        q: &dyn BackendStorage,
        k_codes: &dyn BackendStorage,
        k_scales: &dyn BackendStorage,
        v_codes: &dyn BackendStorage,
        v_scales: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.launch_packed_kv_attention(
            "qkv_attention_i2v4",
            KernelId::QKV_ATTENTION_I2V4,
            q,
            k_codes,
            k_scales,
            v_codes,
            v_scales,
            num_kv_heads,
            kv_seq_len,
            cache_offset,
            window,
            out_shape,
            2,
            4,
        )
    }

    fn qkv_attention_whitecrow(
        &self,
        q: &dyn BackendStorage,
        k_arena: &dyn BackendStorage,
        v_arena: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        if out_shape.dims().len() != 3 {
            return Err(Error::Shape(format!(
                "qkv_attention_whitecrow: out_shape must be [seq, heads, dim] (the WhiteCrow \
                 byte axis cannot yield head_dim), got {:?}",
                out_shape.dims()
            )));
        }
        let (seq_len, num_heads, head_dim) = Self::quantized_attention_geometry(
            "qkv_attention_whitecrow",
            k_arena.shape(),
            num_kv_heads,
            out_shape,
        )?;
        if head_dim % 128 != 0 {
            return Err(Error::Shape(format!(
                "qkv_attention_whitecrow: head_dim {head_dim} must be a multiple of 128 \
                 (WhiteCrow groups are 128 values)"
            )));
        }

        let mut q_ptr = Self::f32_dev_ptr("qkv_attention_whitecrow q", q)?;
        let mut k_ptr = Self::u8_dev_ptr("qkv_attention_whitecrow k_arena", k_arena)?;
        let mut v_ptr = Self::u8_dev_ptr("qkv_attention_whitecrow v_arena", v_arena)?;
        let out_storage = CudaStorage::alloc_gpu(
            &Shape::new(vec![seq_len, num_heads * head_dim]),
            DType::F32,
            self.ordinal,
        )?;
        let mut out_ptr = Self::dev_ptr_or_err("qkv_attention_whitecrow out", &out_storage)?;

        let mut nh = num_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sl = seq_len as i32;
        let mut ksl = kv_seq_len as i32;
        let mut co = cache_offset as i32;
        let mut isd = 1.0f32 / (head_dim as f32).sqrt();
        let mut wlo = match window {
            None => 0i32,
            Some(w) => (cache_offset as usize).saturating_sub(w.saturating_sub(1)) as i32,
        };

        let mut args: [*mut c_void; 12] = [
            &mut q_ptr as *mut *mut c_void as *mut c_void,
            &mut k_ptr as *mut *mut c_void as *mut c_void,
            &mut v_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut nkv as *mut i32 as *mut c_void,
            &mut hd as *mut i32 as *mut c_void,
            &mut sl as *mut i32 as *mut c_void,
            &mut ksl as *mut i32 as *mut c_void,
            &mut co as *mut i32 as *mut c_void,
            &mut isd as *mut f32 as *mut c_void,
            &mut wlo as *mut i32 as *mut c_void,
        ];

        let handle = self.launch_kernel_config(
            KernelId::QKV_ATTENTION_WHITECROW,
            (seq_len as u32, num_heads as u32, 1),
            (256, 1, 1),
            0,
            &mut args,
        )?;
        Ok((Box::new(out_storage), handle))
    }

    fn qkv_attention_paged_quant(
        &self,
        q: &dyn BackendStorage,
        block_tables: &dyn BackendStorage,
        k_pages: &dyn BackendStorage,
        v_pages: &dyn BackendStorage,
        num_kv_heads: usize,
        max_blocks: usize,
        page_size: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        out_shape: &Shape,
        quant_format: grim_tensor::PagedKvQuantFormat,
        k_scale: f32,
        v_scale: f32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let out_dims = out_shape.dims();
        if out_dims.len() != 3 {
            return Err(Error::Shape(format!(
                "qkv_attention_paged_quant: out_shape must be [batch, heads, head_dim], got \
                 {out_dims:?}"
            )));
        }
        let (batch, num_heads, head_dim) = (out_dims[0], out_dims[1], out_dims[2]);
        if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(Error::Shape(format!(
                "qkv_attention_paged_quant: num_heads ({num_heads}) must be a positive multiple \
                 of num_kv_heads ({num_kv_heads})"
            )));
        }
        if head_dim == 0 || head_dim > 256 {
            return Err(Error::Shape(format!(
                "qkv_attention_paged_quant: head_dim {head_dim} not in 1..=256"
            )));
        }
        if page_size == 0 || max_blocks == 0 {
            return Err(Error::Shape(
                "qkv_attention_paged_quant: page_size and max_blocks must be non-zero".into(),
            ));
        }

        let mut q_ptr = Self::f32_dev_ptr("qkv_attention_paged_quant q", q)?;
        let bt_s = block_tables
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("qkv_attention_paged_quant: block_tables is not CudaStorage".into())
            })?;
        let mut bt_ptr = Self::dev_ptr_or_err("qkv_attention_paged_quant block_tables", bt_s)?;
        let mut k_ptr = Self::u8_dev_ptr("qkv_attention_paged_quant k_pages", k_pages)?;
        let mut v_ptr = Self::u8_dev_ptr("qkv_attention_paged_quant v_pages", v_pages)?;
        let out_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let mut out_ptr = Self::dev_ptr_or_err("qkv_attention_paged_quant out", &out_storage)?;

        let mut nh = num_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut mb = max_blocks as i32;
        let mut ps = page_size as i32;
        let mut ksl = kv_seq_len as i32;
        let mut co = cache_offset as i32;
        let mut isd = 1.0f32 / (head_dim as f32).sqrt();
        let mut wlo = 0i32;
        let mut fmt = quant_format as i32;
        let mut ks = k_scale;
        let mut vs = v_scale;

        let mut args: [*mut c_void; 17] = [
            &mut q_ptr as *mut *mut c_void as *mut c_void,
            &mut bt_ptr as *mut *mut c_void as *mut c_void,
            &mut k_ptr as *mut *mut c_void as *mut c_void,
            &mut v_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut nkv as *mut i32 as *mut c_void,
            &mut hd as *mut i32 as *mut c_void,
            &mut mb as *mut i32 as *mut c_void,
            &mut ps as *mut i32 as *mut c_void,
            &mut ksl as *mut i32 as *mut c_void,
            &mut co as *mut i32 as *mut c_void,
            &mut isd as *mut f32 as *mut c_void,
            &mut wlo as *mut i32 as *mut c_void,
            &mut fmt as *mut i32 as *mut c_void,
            &mut ks as *mut f32 as *mut c_void,
            &mut vs as *mut f32 as *mut c_void,
        ];

        let handle = self.launch_kernel_config(
            KernelId::QKV_ATTENTION_PAGED_QUANT,
            (batch as u32, num_heads as u32, 1),
            (256, 1, 1),
            0,
            &mut args,
        )?;
        Ok((Box::new(out_storage), handle))
    }

    fn tree_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        tree_parents: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let q_s = q
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("tree_attention: q is not CudaStorage".into()))?;
        let k_s = k
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("tree_attention: k is not CudaStorage".into()))?;
        let v_s = v
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("tree_attention: v is not CudaStorage".into()))?;
        let tp_s = tree_parents
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("tree_attention: tree_parents is not CudaStorage".into())
            })?;

        Self::ensure_f32_input("tree_attention q", q_s)?;
        Self::ensure_f32_input("tree_attention k", k_s)?;
        Self::ensure_f32_input("tree_attention v", v_s)?;
        if tp_s.dtype.arith != ArithType::U32 {
            return Err(Error::DTypeMismatch(format!(
                "tree_attention: tree_parents must be U32 (got {:?})",
                tp_s.dtype
            )));
        }

        let dims = out_shape.dims();
        if dims.len() != 4 {
            return Err(Error::Shape(format!(
                "tree_attention: out_shape must be [batch, 1+gamma, num_heads, head_dim], got {dims:?}"
            )));
        }
        let (batch, tree_len, num_heads, head_dim) = (dims[0], dims[1], dims[2], dims[3]);
        if tree_len == 0 || num_heads == 0 {
            return Err(Error::Shape(
                "tree_attention: empty tree block or zero heads".into(),
            ));
        }
        if num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(Error::Shape(format!(
                "tree_attention: num_heads ({num_heads}) must be a positive multiple of num_kv_heads ({num_kv_heads})"
            )));
        }
        if head_dim == 0 || head_dim > 256 {
            return Err(Error::Shape(format!(
                "tree_attention: head_dim must be in 1..=256 (got {head_dim})"
            )));
        }
        if cache_offset as usize > kv_seq_len {
            return Err(Error::Shape(format!(
                "tree_attention: cache_offset {cache_offset} exceeds kv_seq_len {kv_seq_len}"
            )));
        }
        let gamma = tree_len - 1;
        if q_s.shape().elem_count() < batch * tree_len * num_heads * head_dim {
            return Err(Error::Shape(
                "tree_attention: q has fewer elements than [batch, 1+gamma, num_heads, head_dim]"
                    .into(),
            ));
        }
        let kv_elems = batch * kv_seq_len * num_kv_heads * head_dim;
        if k_s.shape().elem_count() < kv_elems || v_s.shape().elem_count() < kv_elems {
            return Err(Error::Shape(
                "tree_attention: k/v have fewer elements than [batch, kv_seq_len, num_kv_heads, head_dim]".into(),
            ));
        }
        if tp_s.shape().elem_count() < tree_len {
            return Err(Error::Shape(format!(
                "tree_attention: tree_parents holds {} entries, need {tree_len}",
                tp_s.shape().elem_count()
            )));
        }

        let out_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();

        let mut q_ptr = Self::dev_ptr_or_err("tree_attention q", q_s)?;
        let mut k_ptr = Self::dev_ptr_or_err("tree_attention k", k_s)?;
        let mut v_ptr = Self::dev_ptr_or_err("tree_attention v", v_s)?;
        let mut p_ptr = Self::dev_ptr_or_err("tree_attention tree_parents", tp_s)?;
        let mut out_ptr = Self::dev_ptr_or_err("tree_attention out", &out_storage)?;

        let mut nh = num_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut gm = gamma as i32;
        let mut ksl = kv_seq_len as i32;
        let mut co = cache_offset as i32;
        let mut isd = inv_sqrt_d;

        let mut args: [*mut c_void; 12] = [
            &mut q_ptr as *mut *mut c_void as *mut c_void,
            &mut k_ptr as *mut *mut c_void as *mut c_void,
            &mut v_ptr as *mut *mut c_void as *mut c_void,
            &mut p_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut nkv as *mut i32 as *mut c_void,
            &mut hd as *mut i32 as *mut c_void,
            &mut gm as *mut i32 as *mut c_void,
            &mut ksl as *mut i32 as *mut c_void,
            &mut co as *mut i32 as *mut c_void,
            &mut isd as *mut f32 as *mut c_void,
        ];

        let func = self.resolve_kernel(KernelId::TREE_ATTENTION)?;
        // SAFETY: `func` was resolved from the loaded monolith, `args` holds
        // one pointer per kernel parameter in declaration order, and the grid
        // covers every (tree node, head, batch) triple.
        unsafe {
            let launch_res = cuLaunchKernel(
                func,
                tree_len as u32,
                num_heads as u32,
                batch as u32,
                256,
                1,
                1,
                0,
                self.stream(),
                args.as_mut_ptr() as *mut *mut c_void,
                std::ptr::null_mut(),
            );
            if launch_res != 0 {
                return Err(Error::Backend(format!(
                    "cuLaunchKernel({}) failed: {launch_res}",
                    KernelId::TREE_ATTENTION.name()
                )));
            }
        }

        Ok((
            Box::new(out_storage),
            Box::new(CudaHandle::new(self.stream(), self.ordinal)),
        ))
    }

    fn rope(
        &self,
        x: &dyn BackendStorage,
        positions: &[u32],
        cfg: &grim_tensor::RopeConfig,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let dim = cfg.dim;
        let base = cfg.base;
        let x_storage = x
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("rope x is not CudaStorage".into()))?;
        self.ensure_not_capturing("rope")?;
        let out_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;

        if !cfg.is_plain() {
            let dims = out_shape.dims();
            if dims.len() != 3 || dims[2] != cfg.dim {
                return Err(Error::Shape(format!(
                    "rope (yarn): expected [B,S,D={}] out_shape, got {:?}",
                    cfg.dim, dims
                )));
            }
            let (b, s, d) = (dims[0], dims[1], dims[2]);
            let rotary_dim = cfg.rotary_dim.min(d);
            let rotary_half = rotary_dim / 2;
            let yarn = cfg.yarn;
            if positions.len() != s {
                return Err(Error::Shape(
                    "rope (yarn): positions length must match seq_len".into(),
                ));
            }

            let inv_freq: Vec<f32> = (0..rotary_half)
                .map(|i| {
                    let freq = 1.0_f32 / base.powf((2 * i) as f32 / d as f32);
                    match yarn {
                        None => freq,
                        Some(y) => {
                            let wavelength = 2.0 * std::f32::consts::PI / freq;
                            let low = y.original_max_pos as f32 / y.beta_slow;
                            let high = y.original_max_pos as f32 / y.beta_fast;
                            if wavelength < high {
                                freq
                            } else if wavelength > low {
                                freq / y.factor
                            } else {
                                let ramp = (y.original_max_pos as f32 / wavelength - y.beta_slow)
                                    / (y.beta_fast - y.beta_slow);
                                (1.0 - ramp) * (freq / y.factor) + ramp * freq
                            }
                        }
                    }
                })
                .collect();
            let mscale = yarn.map(|y| y.attention_factor).unwrap_or(1.0_f32);

            let mut pos_bytes = Vec::with_capacity(positions.len() * 4);
            for p in positions {
                pos_bytes.extend_from_slice(&p.to_le_bytes());
            }
            let pos_storage = CudaStorage::copy_from_host_raw_bytes(
                &pos_bytes,
                &Shape::new(vec![positions.len()]),
                DType {
                    arith: ArithType::U32,
                    storage: DTypeStorage::Native,
                },
                self.ordinal,
            )?;
            let freq_storage = CudaStorage::copy_from_host(
                &inv_freq,
                &Shape::new(vec![inv_freq.len()]),
                DType::F32,
                self.ordinal,
            )?;

            let mut x_ptr = Self::dev_ptr_or_err("rope yarn x", x_storage)?;
            let mut out_ptr = Self::dev_ptr_or_err("rope yarn out", &out_storage)?;
            let mut pos_ptr = Self::dev_ptr_or_err("rope yarn pos", &pos_storage)?;
            let mut freq_ptr = Self::dev_ptr_or_err("rope yarn inv_freq", &freq_storage)?;
            let mut b_i = b as i32;
            let mut s_i = s as i32;
            let mut d_i = d as i32;
            let mut rh_i = rotary_half as i32;
            let mut ms_f = mscale;

            let mut args = [
                &mut x_ptr as *mut *mut c_void as *mut c_void,
                &mut pos_ptr as *mut *mut c_void as *mut c_void,
                &mut freq_ptr as *mut *mut c_void as *mut c_void,
                &mut out_ptr as *mut *mut c_void as *mut c_void,
                &mut b_i as *mut i32 as *mut c_void,
                &mut s_i as *mut i32 as *mut c_void,
                &mut d_i as *mut i32 as *mut c_void,
                &mut rh_i as *mut i32 as *mut c_void,
                &mut ms_f as *mut f32 as *mut c_void,
            ];

            let copy_len = d - 2 * rotary_half;
            let total = b
                * s
                * rotary_half
                    .max(if copy_len > 0 { copy_len } else { 0 })
                    .max(1);
            let handle = self.launch_rank1_kernel(KernelId::ROPE_YARN, &mut args, total)?;

            // The tables are kernel inputs: wait before dropping, and surface a
            // failed wait instead of reporting success. On failure the kernel
            // may still read them, so leak rather than free. Stream-scoped: the
            // op only needs its own stream ordered.
            let sync_res = unsafe { cudaStreamSynchronize(self.stream()) };
            if sync_res != cudaSuccess {
                std::mem::forget(pos_storage);
                std::mem::forget(freq_storage);
                return Err(Error::Backend(format!(
                    "rope (yarn): cudaDeviceSynchronize failed: {sync_res}"
                )));
            }

            return Ok((Box::new(out_storage), handle));
        }

        // Plain full-rotary RoPE (cfg.is_plain()).
        let num_tokens = positions.len();
        let num_heads = out_shape.elem_count() / (num_tokens * dim);
        let head_dim = dim;

        let pos_i32: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        let mut pos_bytes = Vec::with_capacity(pos_i32.len() * 4);
        for p in &pos_i32 {
            pos_bytes.extend_from_slice(&p.to_le_bytes());
        }
        let pos_storage = CudaStorage::copy_from_host_raw_bytes(
            &pos_bytes,
            &Shape::new(vec![pos_i32.len()]),
            DType {
                arith: ArithType::U32,
                storage: DTypeStorage::Native,
            },
            self.ordinal,
        )?;
        let mut pos_ptr = Self::dev_ptr_or_err("rope pos", &pos_storage)?;

        let mut x_ptr = Self::dev_ptr_or_err("rope x", x_storage)?;
        let mut out_ptr = Self::dev_ptr_or_err("rope out", &out_storage)?;
        let mut num_t_i = num_tokens as i32;
        let mut num_h_i = num_heads as i32;
        let mut h_dim_i = head_dim as i32;
        let mut base_f = base;
        // The kernel's 8th parameter selects interleaved (GPT-J) vs half-split
        // (NeoX) pairing. It MUST be passed: an omitted trailing parameter is
        // read from stale kernel-argument memory, which silently flipped the
        // pairing on the decode call (prefill happened to see 0).
        let mut inter_i = if cfg.interleaved { 1i32 } else { 0i32 };

        let mut args = [
            &mut x_ptr as *mut *mut c_void as *mut c_void,
            &mut pos_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut num_t_i as *mut i32 as *mut c_void,
            &mut num_h_i as *mut i32 as *mut c_void,
            &mut h_dim_i as *mut i32 as *mut c_void,
            &mut base_f as *mut f32 as *mut c_void,
            &mut inter_i as *mut i32 as *mut c_void,
        ];

        let total_pairs = num_tokens * num_heads * (head_dim / 2);
        let handle = self.launch_rank1_kernel(KernelId::ROPE, &mut args, total_pairs)?;

        // The position table is a kernel input: wait before dropping, and leak
        // it rather than free it if the wait fails. Stream-scoped: the op only
        // needs its own stream ordered.
        let sync_res = unsafe { cudaStreamSynchronize(self.stream()) };
        if sync_res != cudaSuccess {
            std::mem::forget(pos_storage);
            return Err(Error::Backend(format!(
                "rope: cudaDeviceSynchronize failed: {sync_res}"
            )));
        }

        Ok((Box::new(out_storage), handle))
    }

    fn rerope(
        &self,
        k: &dyn BackendStorage,
        old_positions: &[u32],
        new_positions: &[u32],
        cfg: &grim_tensor::RopeConfig,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let dim = cfg.dim;
        let base = cfg.base;
        let k_s = k
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("rerope: k is not CudaStorage".into()))?;
        Self::ensure_f32_input("rerope k", k_s)?;
        self.ensure_not_capturing("rerope")?;

        let dims = out_shape.dims();
        if dims.len() != 3 || dims[2] != dim {
            return Err(Error::Shape(format!(
                "rerope: expected [B, S, D={dim}] out_shape, got {dims:?}"
            )));
        }
        let (b, s, d) = (dims[0], dims[1], dims[2]);
        if d % 2 != 0 {
            return Err(Error::Shape(format!(
                "rerope: head dim must be even (got {d})"
            )));
        }
        let half = d / 2;
        if old_positions.len() != s || new_positions.len() != s {
            return Err(Error::Shape(
                "rerope: old/new positions length must match seq_len".into(),
            ));
        }
        if k_s.shape().elem_count() < b * s * d {
            return Err(Error::Shape(format!(
                "rerope: k holds {} elements, need {}",
                k_s.shape().elem_count(),
                b * s * d
            )));
        }

        let out_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;

        // Stage the old/new position tables on device for the kernel.
        let mut old_bytes = Vec::with_capacity(s * 4);
        let mut new_bytes = Vec::with_capacity(s * 4);
        for p in old_positions {
            old_bytes.extend_from_slice(&p.to_le_bytes());
        }
        for p in new_positions {
            new_bytes.extend_from_slice(&p.to_le_bytes());
        }
        let pos_dtype = DType {
            arith: ArithType::U32,
            storage: DTypeStorage::Native,
        };
        let old_storage = CudaStorage::copy_from_host_raw_bytes(
            &old_bytes,
            &Shape::new(vec![s]),
            pos_dtype.clone(),
            self.ordinal,
        )?;
        let new_storage =
            CudaStorage::copy_from_host_raw_bytes(&new_bytes, &Shape::new(vec![s]), pos_dtype, self.ordinal)?;

        let mut k_ptr = Self::dev_ptr_or_err("rerope k", k_s)?;
        let mut out_ptr = Self::dev_ptr_or_err("rerope out", &out_storage)?;
        let mut old_ptr = Self::dev_ptr_or_err("rerope old_positions", &old_storage)?;
        let mut new_ptr = Self::dev_ptr_or_err("rerope new_positions", &new_storage)?;
        let mut b_i = b as i32;
        let mut s_i = s as i32;
        let mut d_i = d as i32;
        let mut half_i = half as i32;
        let mut base_f = base;
        let mut inter_i = if cfg.interleaved { 1i32 } else { 0i32 };

        let mut args = [
            &mut k_ptr as *mut *mut c_void as *mut c_void,
            &mut old_ptr as *mut *mut c_void as *mut c_void,
            &mut new_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut b_i as *mut i32 as *mut c_void,
            &mut s_i as *mut i32 as *mut c_void,
            &mut d_i as *mut i32 as *mut c_void,
            &mut half_i as *mut i32 as *mut c_void,
            &mut base_f as *mut f32 as *mut c_void,
            &mut inter_i as *mut i32 as *mut c_void,
        ];

        let handle = self.launch_rank1_kernel(KernelId::REROPE, &mut args, b * s * half)?;

        // The position tables are kernel inputs: wait for this stream before
        // dropping them. A failed wait must not be reported as success: the
        // kernel might still be reading them, so leak instead of free.
        let sync_res = unsafe { cudaStreamSynchronize(self.stream()) };
        if sync_res != cudaSuccess {
            std::mem::forget(old_storage);
            std::mem::forget(new_storage);
            return Err(Error::Backend(format!(
                "rerope: cudaStreamSynchronize failed: {sync_res}"
            )));
        }

        Ok((Box::new(out_storage), handle))
    }

    fn flash_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        _causal: bool,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let (out_storage, handle) = self.qkv_attention(
            q,
            k,
            v,
            num_kv_heads,
            seq_len,
            0,
            None,
            out_shape,
            None,
            None,
        )?;
        let _ = num_heads;
        let _ = head_dim;
        tracing::debug!(
            target: "grim_cuda",
            seq_len = seq_len,
            num_heads = num_heads,
            "CUDA flash_attention → qkv_attention (op=Attention)"
        );
        Ok((out_storage, handle))
    }

    fn cross_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
        kv_seq_len: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        // Cross-attention is non-causal: every query must see the whole KV
        // range (the kernel has no causal flag). The kernel masks keys at
        // `cache_offset + i + 1`, so parking the offset on the last KV position
        // makes that bound the full length for every query row.
        let cache_offset = kv_seq_len.saturating_sub(1) as u32;
        let (out_storage, handle) = self.qkv_attention(
            q, k, v, num_heads, kv_seq_len, cache_offset, None, out_shape, None, None,
        )?;
        tracing::debug!(
            target: "grim_cuda",
            seq_len = seq_len,
            kv_seq_len = kv_seq_len,
            num_heads = num_heads,
            "CUDA cross_attention → qkv_attention (op=Attention)"
        );
        let _ = head_dim;
        let _ = seq_len;
        Ok((out_storage, handle))
    }

    fn sage_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let q_s = q
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("sage_attention: q is not CudaStorage".into()))?;
        let k_s = k
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("sage_attention: k is not CudaStorage".into()))?;
        let v_s = v
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("sage_attention: v is not CudaStorage".into()))?;

        let out_dims = out_shape.dims();
        let (seq_len, num_heads, head_dim) = if out_dims.len() == 3 {
            (out_dims[0], out_dims[1], out_dims[2])
        } else if out_dims.len() == 2 {
            let seq_len = out_dims[0];
            let hidden_dim = out_dims[1];
            let head_dim = hidden_dim / num_kv_heads.max(1);
            let num_heads = hidden_dim / head_dim.max(1);
            (seq_len, num_heads, head_dim)
        } else {
            return Err(Error::Shape(format!(
                "sage_attention: unsupported out_shape {out_dims:?}"
            )));
        };

        let out_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let sm_scale = 1.0f32 / (head_dim as f32).sqrt();

        let mut q_ptr = Self::dev_ptr_or_err("sage_attention q", q_s)?;
        let mut k_ptr = Self::dev_ptr_or_err("sage_attention k", k_s)?;
        let mut v_ptr = Self::dev_ptr_or_err("sage_attention v", v_s)?;
        let mut out_ptr = Self::dev_ptr_or_err("sage_attention out", &out_storage)?;

        let mut num_heads_i = num_heads as i32;
        let mut num_kv_heads_i = num_kv_heads as i32;
        let mut head_dim_i = head_dim as i32;
        let mut seq_len_i = seq_len as i32;
        let mut kv_seq_len_i = kv_seq_len as i32;
        let mut sm_scale_val = sm_scale;

        let mut args: [*mut c_void; 10] = [
            &mut q_ptr as *mut *mut c_void as *mut c_void,
            &mut k_ptr as *mut *mut c_void as *mut c_void,
            &mut v_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut num_heads_i as *mut i32 as *mut c_void,
            &mut num_kv_heads_i as *mut i32 as *mut c_void,
            &mut head_dim_i as *mut i32 as *mut c_void,
            &mut seq_len_i as *mut i32 as *mut c_void,
            &mut kv_seq_len_i as *mut i32 as *mut c_void,
            &mut sm_scale_val as *mut f32 as *mut c_void,
        ];

        let module = compile_and_load_kernel(KernelId::SAGE_ATTENTION.source(), self.ordinal)?;
        let mut func: CUfunction = std::ptr::null_mut();
        unsafe {
            let func_name = std::ffi::CString::new(KernelId::SAGE_ATTENTION.name())
                .map_err(|e| Error::Backend(format!("invalid kernel name: {e}")))?;
            let res = cuModuleGetFunction(&mut func, module, func_name.as_ptr());
            if res != 0 {
                return Err(Error::Backend(format!(
                    "cuModuleGetFunction({}) failed: {res}",
                    KernelId::SAGE_ATTENTION.name()
                )));
            }
            let block_size = 256u32;
            let grid_y = ((seq_len as u32) + block_size - 1) / block_size;
            let launch_res = cuLaunchKernel(
                func,
                num_heads as u32,
                grid_y.max(1),
                1,
                block_size,
                1,
                1,
                0,
                self.stream(),
                args.as_mut_ptr() as *mut *mut c_void,
                std::ptr::null_mut(),
            );
            if launch_res != 0 {
                return Err(Error::Backend(format!(
                    "cuLaunchKernel({}) failed: {launch_res}",
                    KernelId::SAGE_ATTENTION.name()
                )));
            }
        }

        Ok((
            Box::new(out_storage),
            Box::new(CudaHandle::new(self.stream(), self.ordinal)),
        ))
    }

    fn qkv_attention_alibi(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        alibi_slopes: &dyn BackendStorage,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let q_s = q
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("qkv_attention_alibi: q is not CudaStorage".into()))?;
        let k_s = k
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("qkv_attention_alibi: k is not CudaStorage".into()))?;
        let v_s = v
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("qkv_attention_alibi: v is not CudaStorage".into()))?;
        let slopes_s = alibi_slopes
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("qkv_attention_alibi: alibi_slopes is not CudaStorage".into())
            })?;

        let out_dims = out_shape.dims();
        if out_dims.len() != 3 {
            return Err(Error::Shape(
                "qkv_attention_alibi: out_shape must be [seq, heads, head_dim]".into(),
            ));
        }
        let (seq_len, num_heads, head_dim) = (out_dims[0], out_dims[1], out_dims[2]);

        // The kernel applies the window per query row, so pass the size itself.
        let window_i: i32 = window.map(|w| w as i32).unwrap_or(0);

        let out_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();

        let mut q_ptr = Self::dev_ptr_or_err("qkv_attention_alibi q", q_s)?;
        let mut k_ptr = Self::dev_ptr_or_err("qkv_attention_alibi k", k_s)?;
        let mut v_ptr = Self::dev_ptr_or_err("qkv_attention_alibi v", v_s)?;
        let mut slopes_ptr = Self::dev_ptr_or_err("qkv_attention_alibi slopes", slopes_s)?;
        let mut out_ptr = Self::dev_ptr_or_err("qkv_attention_alibi out", &out_storage)?;
        let mut max_ptr: u64 = 0;
        let mut sum_ptr: u64 = 0;

        let mut num_heads_i = num_heads as i32;
        let mut num_kv_heads_i = num_kv_heads as i32;
        let mut head_dim_i = head_dim as i32;
        let mut seq_len_i = seq_len as i32;
        let mut kv_seq_len_i = kv_seq_len as i32;
        let mut cache_offset_i = cache_offset as i32;
        let mut inv_sqrt_d_val = inv_sqrt_d;
        let mut window_lo_val = window_i;
        let mut softcap_val: f32 = 0.0f32;
        let mut has_alibi_val: i32 = 1;

        let mut args: [*mut c_void; 17] = [
            &mut q_ptr as *mut *mut c_void as *mut c_void,
            &mut k_ptr as *mut *mut c_void as *mut c_void,
            &mut v_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut max_ptr as *mut u64 as *mut c_void,
            &mut sum_ptr as *mut u64 as *mut c_void,
            &mut num_heads_i as *mut i32 as *mut c_void,
            &mut num_kv_heads_i as *mut i32 as *mut c_void,
            &mut head_dim_i as *mut i32 as *mut c_void,
            &mut seq_len_i as *mut i32 as *mut c_void,
            &mut kv_seq_len_i as *mut i32 as *mut c_void,
            &mut cache_offset_i as *mut i32 as *mut c_void,
            &mut inv_sqrt_d_val as *mut f32 as *mut c_void,
            &mut window_lo_val as *mut i32 as *mut c_void,
            &mut softcap_val as *mut f32 as *mut c_void,
            &mut slopes_ptr as *mut *mut c_void as *mut c_void,
            &mut has_alibi_val as *mut i32 as *mut c_void,
        ];

        let module = compile_and_load_kernel(KernelId::QKV_ATTENTION.source(), self.ordinal)?;
        let mut func: CUfunction = std::ptr::null_mut();
        unsafe {
            let func_name = std::ffi::CString::new(KernelId::QKV_ATTENTION.name())
                .map_err(|e| Error::Backend(format!("invalid kernel name: {e}")))?;
            let res = cuModuleGetFunction(&mut func, module, func_name.as_ptr());
            if res != 0 {
                return Err(Error::Backend(format!(
                    "cuModuleGetFunction({}) failed: {res}",
                    KernelId::QKV_ATTENTION.name()
                )));
            }
            let launch_res = cuLaunchKernel(
                func,
                seq_len as u32,
                num_heads as u32,
                1,
                256,
                1,
                1,
                0,
                self.stream(),
                args.as_mut_ptr() as *mut *mut c_void,
                std::ptr::null_mut(),
            );
            if launch_res != 0 {
                return Err(Error::Backend(format!(
                    "cuLaunchKernel({}) failed: {launch_res}",
                    KernelId::QKV_ATTENTION.name()
                )));
            }
        }

        Ok((
            Box::new(out_storage),
            Box::new(CudaHandle::new(self.stream(), self.ordinal)),
        ))
    }

    fn kv_dequant_attention(
        &self,
        q: &dyn BackendStorage,
        k_tensor: &dyn BackendStorage,
        k_scales: &dyn BackendStorage,
        v_tensor: &dyn BackendStorage,
        v_scales: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        quant_bits: u32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let q_s = q
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("kv_dequant_attention: q is not CudaStorage".into()))?;
        let k_s = k_tensor
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("kv_dequant_attention: k_tensor is not CudaStorage".into())
            })?;
        let ks_s = k_scales
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("kv_dequant_attention: k_scales is not CudaStorage".into())
            })?;
        let v_s = v_tensor
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("kv_dequant_attention: v_tensor is not CudaStorage".into())
            })?;
        let vs_s = v_scales
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("kv_dequant_attention: v_scales is not CudaStorage".into())
            })?;

        let out_dims = out_shape.dims();
        let (seq_len, num_heads, head_dim) = if out_dims.len() == 3 {
            (out_dims[0], out_dims[1], out_dims[2])
        } else {
            return Err(Error::Shape(
                "kv_dequant_attention: out_shape must be 3-D".into(),
            ));
        };

        let out_storage = CudaStorage::alloc_gpu(out_shape, DType::F32, self.ordinal)?;
        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();

        let mut q_ptr = Self::dev_ptr_or_err("kv_dequant_attention q", q_s)?;
        let mut k_ptr = Self::dev_ptr_or_err("kv_dequant_attention k", k_s)?;
        let mut ks_ptr = Self::dev_ptr_or_err("kv_dequant_attention ks", ks_s)?;
        let mut v_ptr = Self::dev_ptr_or_err("kv_dequant_attention v", v_s)?;
        let mut vs_ptr = Self::dev_ptr_or_err("kv_dequant_attention vs", vs_s)?;
        let mut out_ptr = Self::dev_ptr_or_err("kv_dequant_attention out", &out_storage)?;

        let mut num_heads_i = num_heads as i32;
        let mut num_kv_heads_i = num_kv_heads as i32;
        let mut head_dim_i = head_dim as i32;
        let mut seq_len_i = seq_len as i32;
        let mut kv_seq_len_i = kv_seq_len as i32;
        let mut cache_offset_i = cache_offset as i32;
        let mut inv_sqrt_d_val = inv_sqrt_d;
        let mut quant_bits_i = quant_bits as i32;
        let mut quant_format_i = if quant_bits == 8 { 1i32 } else { 2i32 };

        let mut args: [*mut c_void; 15] = [
            &mut q_ptr as *mut *mut c_void as *mut c_void,
            &mut k_ptr as *mut *mut c_void as *mut c_void,
            &mut ks_ptr as *mut *mut c_void as *mut c_void,
            &mut v_ptr as *mut *mut c_void as *mut c_void,
            &mut vs_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut num_heads_i as *mut i32 as *mut c_void,
            &mut num_kv_heads_i as *mut i32 as *mut c_void,
            &mut head_dim_i as *mut i32 as *mut c_void,
            &mut seq_len_i as *mut i32 as *mut c_void,
            &mut kv_seq_len_i as *mut i32 as *mut c_void,
            &mut cache_offset_i as *mut i32 as *mut c_void,
            &mut inv_sqrt_d_val as *mut f32 as *mut c_void,
            &mut quant_bits_i as *mut i32 as *mut c_void,
            &mut quant_format_i as *mut i32 as *mut c_void,
        ];

        let module = compile_and_load_kernel(KernelId::KV_DEQUANT_ATTENTION.source(), self.ordinal)?;
        let mut func: CUfunction = std::ptr::null_mut();
        unsafe {
            let func_name = std::ffi::CString::new(KernelId::KV_DEQUANT_ATTENTION.name())
                .map_err(|e| Error::Backend(format!("invalid kernel name: {e}")))?;
            let res = cuModuleGetFunction(&mut func, module, func_name.as_ptr());
            if res != 0 {
                return Err(Error::Backend(format!(
                    "cuModuleGetFunction({}) failed: {res}",
                    KernelId::KV_DEQUANT_ATTENTION.name()
                )));
            }
            let total_queries = (seq_len * num_heads) as u32;
            let launch_res = cuLaunchKernel(
                func,
                total_queries,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream(),
                args.as_mut_ptr() as *mut *mut c_void,
                std::ptr::null_mut(),
            );
            if launch_res != 0 {
                return Err(Error::Backend(format!(
                    "cuLaunchKernel({}) failed: {launch_res}",
                    KernelId::KV_DEQUANT_ATTENTION.name()
                )));
            }
        }

        Ok((
            Box::new(out_storage),
            Box::new(CudaHandle::new(self.stream(), self.ordinal)),
        ))
    }

    fn mla_absorbed_decode(
        &self,
        q_absorbed: &dyn BackendStorage,
        q_rope: &dyn BackendStorage,
        kv_cache: &dyn BackendStorage,
        w_uv: Option<&dyn BackendStorage>,
        out: &dyn BackendStorage,
        num_heads: usize,
        kv_lora_rank: usize,
        qk_rope_dim: usize,
        v_head_dim: usize,
        seq_len: usize,
        w_uv_offset_words: usize,
        w_uv_head_stride_words: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        // Kernel default: 1/sqrt(rank + rope width).
        let inv_sqrt_d = 1.0f32 / ((kv_lora_rank + qk_rope_dim) as f32).sqrt();
        self.mla_absorbed_decode_scaled(
            q_absorbed,
            q_rope,
            kv_cache,
            w_uv,
            out,
            num_heads,
            kv_lora_rank,
            qk_rope_dim,
            v_head_dim,
            seq_len,
            w_uv_offset_words,
            w_uv_head_stride_words,
            inv_sqrt_d,
        )
    }

    fn mla_absorbed_decode_scaled(
        &self,
        q_absorbed: &dyn BackendStorage,
        q_rope: &dyn BackendStorage,
        kv_cache: &dyn BackendStorage,
        w_uv: Option<&dyn BackendStorage>,
        out: &dyn BackendStorage,
        num_heads: usize,
        kv_lora_rank: usize,
        qk_rope_dim: usize,
        v_head_dim: usize,
        seq_len: usize,
        w_uv_offset_words: usize,
        w_uv_head_stride_words: usize,
        inv_sqrt_d: f32,
    ) -> Result<Box<dyn ComputeHandle>> {
        if num_heads == 0 {
            return Err(Error::Shape(
                "mla_absorbed_decode: num_heads is zero".into(),
            ));
        }
        let q_abs = q_absorbed
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_absorbed_decode: q_absorbed is not CudaStorage".into())
            })?;
        let q_r = q_rope
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_absorbed_decode: q_rope is not CudaStorage".into())
            })?;
        let kv = kv_cache
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_absorbed_decode: kv_cache is not CudaStorage".into())
            })?;
        let o = out
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("mla_absorbed_decode: out is not CudaStorage".into()))?;
        Self::ensure_f32_input("mla_absorbed_decode q_absorbed", q_abs)?;
        Self::ensure_f32_input("mla_absorbed_decode q_rope", q_r)?;
        Self::ensure_f32_input("mla_absorbed_decode kv_cache", kv)?;
        Self::ensure_f32_input("mla_absorbed_decode out", o)?;

        let total_kv_dim = kv_lora_rank + qk_rope_dim;
        if q_abs.shape().elem_count() < num_heads * kv_lora_rank {
            return Err(Error::Shape(format!(
                "mla_absorbed_decode: q_absorbed holds {} elements, need {}",
                q_abs.shape().elem_count(),
                num_heads * kv_lora_rank
            )));
        }
        if q_r.shape().elem_count() < num_heads * qk_rope_dim {
            return Err(Error::Shape(format!(
                "mla_absorbed_decode: q_rope holds {} elements, need {}",
                q_r.shape().elem_count(),
                num_heads * qk_rope_dim
            )));
        }
        if kv.shape().elem_count() < seq_len * total_kv_dim {
            return Err(Error::Shape(format!(
                "mla_absorbed_decode: kv_cache holds {} elements, need {}",
                kv.shape().elem_count(),
                seq_len * total_kv_dim
            )));
        }
        let want_out = if w_uv.is_some() {
            num_heads * v_head_dim
        } else {
            num_heads * kv_lora_rank
        };
        if o.shape().elem_count() < want_out {
            return Err(Error::Shape(format!(
                "mla_absorbed_decode: out holds {} elements, need {want_out}",
                o.shape().elem_count()
            )));
        }
        // The W_UV path stages the normalized latent in a fixed 512-float
        // shared buffer; a wider rank would silently drop columns.
        if w_uv.is_some() && kv_lora_rank > 512 {
            return Err(Error::Shape(format!(
                "mla_absorbed_decode: kv_lora_rank {kv_lora_rank} exceeds the W_UV path's 512-float staging buffer"
            )));
        }

        // acc_local holds at most 8 entries and the block size is 256.
        if kv_lora_rank > 8 * 256 {
            return Err(Error::Shape(format!(
                "mla_absorbed_decode: kv_lora_rank {kv_lora_rank} exceeds 8 items per thread at block 256"
            )));
        }

        let mut qabs_ptr = Self::dev_ptr_or_err("mla_absorbed_decode q_abs", q_abs)?;
        let mut qrope_ptr = Self::dev_ptr_or_err("mla_absorbed_decode q_rope", q_r)?;
        let mut kv_ptr = Self::dev_ptr_or_err("mla_absorbed_decode kv", kv)?;
        let mut out_ptr = Self::dev_ptr_or_err("mla_absorbed_decode out", o)?;

        let (mut wuv_ptr, has_w_uv_val) = match w_uv {
            Some(w) => {
                let ws = w.as_any().downcast_ref::<CudaStorage>().ok_or_else(|| {
                    Error::Backend("mla_absorbed_decode: w_uv is not CudaStorage".into())
                })?;
                // Highest word the kernel touches: offset + head stride +
                // v_head_dim rows of kv_lora_rank.
                let need = w_uv_offset_words
                    .checked_add(
                        num_heads
                            .saturating_sub(1)
                            .checked_mul(w_uv_head_stride_words)
                            .ok_or_else(|| {
                                Error::Shape("mla_absorbed_decode: w_uv stride overflow".into())
                            })?,
                    )
                    .and_then(|x| x.checked_add(v_head_dim.checked_mul(kv_lora_rank)?))
                    .ok_or_else(|| {
                        Error::Shape("mla_absorbed_decode: w_uv offset overflow".into())
                    })?;
                if need > ws.shape.elem_count() {
                    return Err(Error::Shape(format!(
                        "mla_absorbed_decode: w_uv window needs {need} elements, storage holds {}",
                        ws.shape.elem_count()
                    )));
                }
                (Self::dev_ptr_or_err("mla_absorbed_decode w_uv", ws)?, 1i32)
            }
            None => (std::ptr::null_mut(), 0i32),
        };

        let mut nh = num_heads as i32;
        let mut lora_r = kv_lora_rank as i32;
        let mut rope_d = qk_rope_dim as i32;
        let mut v_dim = v_head_dim as i32;
        let mut slen = seq_len as i32;
        let mut inv_sqrt = inv_sqrt_d;
        let mut has_w = has_w_uv_val;
        let mut w_off = w_uv_offset_words as i32;
        let mut w_stride = w_uv_head_stride_words as i32;

        let mut args: [*mut c_void; 14] = [
            &mut qabs_ptr as *mut *mut c_void as *mut c_void,
            &mut qrope_ptr as *mut *mut c_void as *mut c_void,
            &mut kv_ptr as *mut *mut c_void as *mut c_void,
            &mut wuv_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut nh as *mut i32 as *mut c_void,
            &mut lora_r as *mut i32 as *mut c_void,
            &mut rope_d as *mut i32 as *mut c_void,
            &mut v_dim as *mut i32 as *mut c_void,
            &mut slen as *mut i32 as *mut c_void,
            &mut inv_sqrt as *mut f32 as *mut c_void,
            &mut has_w as *mut i32 as *mut c_void,
            &mut w_off as *mut i32 as *mut c_void,
            &mut w_stride as *mut i32 as *mut c_void,
        ];

        let module = compile_and_load_kernel(KernelId::MLA_ABSORBED_DECODE.source(), self.ordinal)?;
        let mut func: CUfunction = std::ptr::null_mut();
        unsafe {
            let func_name = std::ffi::CString::new(KernelId::MLA_ABSORBED_DECODE.name())
                .map_err(|e| Error::Backend(format!("invalid kernel name: {e}")))?;
            let res = cuModuleGetFunction(&mut func, module, func_name.as_ptr());
            if res != 0 {
                return Err(Error::Backend(format!(
                    "cuModuleGetFunction({}) failed: {res}",
                    KernelId::MLA_ABSORBED_DECODE.name()
                )));
            }
            let shared_bytes = (256 * std::mem::size_of::<f32>()) as u32;
            let launch_res = cuLaunchKernel(
                func,
                num_heads as u32,
                1,
                1,
                256,
                1,
                1,
                shared_bytes,
                self.stream(),
                args.as_mut_ptr() as *mut *mut c_void,
                std::ptr::null_mut(),
            );
            if launch_res != 0 {
                return Err(Error::Backend(format!(
                    "cuLaunchKernel({}) failed: {launch_res}",
                    KernelId::MLA_ABSORBED_DECODE.name()
                )));
            }
        }

        Ok(Box::new(CudaHandle::new(self.stream(), self.ordinal)))
    }

    #[allow(clippy::too_many_arguments)]
    fn mla_absorbed_prefill(
        &self,
        q_absorbed: &dyn BackendStorage,
        q_rope: &dyn BackendStorage,
        kv_cache: &dyn BackendStorage,
        out: &dyn BackendStorage,
        q_len: usize,
        num_heads: usize,
        kv_lora_rank: usize,
        qk_rope_dim: usize,
        q_abs_offset: usize,
        kv_len: usize,
        inv_sqrt_d: f32,
    ) -> Result<Box<dyn ComputeHandle>> {
        if q_len == 0 || num_heads == 0 {
            return Ok(Box::new(CudaHandle::ready(self.ordinal)));
        }
        let q_abs = q_absorbed
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_absorbed_prefill: q_absorbed is not CudaStorage".into())
            })?;
        let q_r = q_rope
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_absorbed_prefill: q_rope is not CudaStorage".into())
            })?;
        let kv = kv_cache
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_absorbed_prefill: kv_cache is not CudaStorage".into())
            })?;
        let o = out
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("mla_absorbed_prefill: out is not CudaStorage".into()))?;
        Self::ensure_f32_input("mla_absorbed_prefill q_absorbed", q_abs)?;
        Self::ensure_f32_input("mla_absorbed_prefill q_rope", q_r)?;
        Self::ensure_f32_input("mla_absorbed_prefill kv_cache", kv)?;
        Self::ensure_f32_input("mla_absorbed_prefill out", o)?;

        // The per-thread accumulator is a fixed 8 registers deep.
        const BLOCK: usize = 256;
        if kv_lora_rank > 8 * BLOCK {
            return Err(Error::Shape(format!(
                "mla_absorbed_prefill: kv_lora_rank {kv_lora_rank} exceeds the kernel's \
                 8 x block_size accumulator capacity"
            )));
        }
        let q_abs_elems = q_len * num_heads * kv_lora_rank;
        if q_abs.shape().elem_count() != q_abs_elems {
            return Err(Error::Shape(format!(
                "mla_absorbed_prefill: q_absorbed holds {} elements, expected {q_abs_elems}",
                q_abs.shape().elem_count()
            )));
        }
        if q_r.shape().elem_count() != q_len * num_heads * qk_rope_dim {
            return Err(Error::Shape(
                "mla_absorbed_prefill: q_rope element count mismatch".into(),
            ));
        }
        if kv.shape().elem_count() != kv_len * (kv_lora_rank + qk_rope_dim) {
            return Err(Error::Shape(
                "mla_absorbed_prefill: kv_cache element count mismatch".into(),
            ));
        }
        if o.shape().elem_count() != q_abs_elems {
            return Err(Error::Shape(
                "mla_absorbed_prefill: out element count mismatch".into(),
            ));
        }
        if q_abs_offset + q_len > kv_len {
            return Err(Error::Shape(format!(
                "mla_absorbed_prefill: query block ends at {} but kv_len is {kv_len}",
                q_abs_offset + q_len
            )));
        }

        let mut q_abs_ptr = Self::dev_ptr_or_err("mla_absorbed_prefill q_abs", q_abs)?;
        let mut q_rope_ptr = Self::dev_ptr_or_err("mla_absorbed_prefill q_rope", q_r)?;
        let mut kv_ptr = Self::dev_ptr_or_err("mla_absorbed_prefill kv", kv)?;
        let mut out_ptr = Self::dev_ptr_or_err("mla_absorbed_prefill out", o)?;
        let mut a_q = q_len as i32;
        let mut a_h = num_heads as i32;
        let mut a_rank = kv_lora_rank as i32;
        let mut a_rope = qk_rope_dim as i32;
        let mut a_off = q_abs_offset as i32;
        let mut a_kv = kv_len as i32;
        let mut a_scale = inv_sqrt_d;

        let mut args: [*mut c_void; 11] = [
            &mut q_abs_ptr as *mut *mut c_void as *mut c_void,
            &mut q_rope_ptr as *mut *mut c_void as *mut c_void,
            &mut kv_ptr as *mut *mut c_void as *mut c_void,
            &mut out_ptr as *mut *mut c_void as *mut c_void,
            &mut a_q as *mut i32 as *mut c_void,
            &mut a_h as *mut i32 as *mut c_void,
            &mut a_rank as *mut i32 as *mut c_void,
            &mut a_rope as *mut i32 as *mut c_void,
            &mut a_off as *mut i32 as *mut c_void,
            &mut a_kv as *mut i32 as *mut c_void,
            &mut a_scale as *mut f32 as *mut c_void,
        ];

        let func = self.resolve_kernel(KernelId::MLA_ABSORBED_PREFILL)?;
        let shared_bytes = (BLOCK * std::mem::size_of::<f32>()) as u32;
        // SAFETY: `func` was resolved from the loaded MLA module, `args` holds
        // one pointer per kernel parameter in declaration order, and the grid
        // covers every (query, head) pair.
        unsafe {
            let launch_res = cuLaunchKernel(
                func,
                (q_len * num_heads) as u32,
                1,
                1,
                BLOCK as u32,
                1,
                1,
                shared_bytes,
                self.stream(),
                args.as_mut_ptr() as *mut *mut c_void,
                std::ptr::null_mut(),
            );
            if launch_res != 0 {
                return Err(Error::Backend(format!(
                    "cuLaunchKernel({}) failed: {launch_res}",
                    KernelId::MLA_ABSORBED_PREFILL.name()
                )));
            }
        }

        Ok(Box::new(CudaHandle::new(self.stream(), self.ordinal)))
    }

    fn mla_q_kv_norm_split(
        &self,
        q_raw: &dyn BackendStorage,
        kv_raw: &dyn BackendStorage,
        q_norm_w: &dyn BackendStorage,
        kv_norm_w: &dyn BackendStorage,
        qk_nope_dim: usize,
        qk_rope_dim: usize,
        v_dim: usize,
        eps: f32,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        let q_s = q_raw
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_q_kv_norm_split: q_raw is not CudaStorage".into())
            })?;
        let kv_s = kv_raw
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_q_kv_norm_split: kv_raw is not CudaStorage".into())
            })?;
        let qw_s = q_norm_w
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_q_kv_norm_split: q_norm_w is not CudaStorage".into())
            })?;
        let kvw_s = kv_norm_w
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_q_kv_norm_split: kv_norm_w is not CudaStorage".into())
            })?;

        // The kernel reads q_raw/kv_raw as [nope | rope] and the norm weights
        // as [nope]; reject short buffers instead of reading past them.
        let needed = qk_nope_dim
            .checked_add(qk_rope_dim)
            .ok_or_else(|| Error::Shape("mla_q_kv_norm_split: dim overflow".into()))?;
        for (label, st) in [("q_raw", q_s), ("kv_raw", kv_s)] {
            if st.shape.elem_count() < needed {
                return Err(Error::Shape(format!(
                    "mla_q_kv_norm_split: {label} holds {} elements, need {needed}",
                    st.shape.elem_count()
                )));
            }
        }
        for (label, st) in [("q_norm_w", qw_s), ("kv_norm_w", kvw_s)] {
            if st.shape.elem_count() < qk_nope_dim {
                return Err(Error::Shape(format!(
                    "mla_q_kv_norm_split: {label} holds {} elements, need {qk_nope_dim}",
                    st.shape.elem_count()
                )));
            }
        }

        let q_nope_st =
            CudaStorage::alloc_gpu(&Shape::new(vec![qk_nope_dim]), DType::F32, self.ordinal)?;
        let q_rope_st =
            CudaStorage::alloc_gpu(&Shape::new(vec![qk_rope_dim]), DType::F32, self.ordinal)?;
        let kv_nope_st =
            CudaStorage::alloc_gpu(&Shape::new(vec![qk_nope_dim]), DType::F32, self.ordinal)?;
        let kv_rope_st =
            CudaStorage::alloc_gpu(&Shape::new(vec![qk_rope_dim]), DType::F32, self.ordinal)?;

        let mut q_ptr = Self::dev_ptr_or_err("mla_q_kv_norm_split q_raw", q_s)?;
        let mut kv_ptr = Self::dev_ptr_or_err("mla_q_kv_norm_split kv_raw", kv_s)?;
        let mut qw_ptr = Self::dev_ptr_or_err("mla_q_kv_norm_split q_norm_w", qw_s)?;
        let mut kvw_ptr = Self::dev_ptr_or_err("mla_q_kv_norm_split kv_norm_w", kvw_s)?;
        let mut q_nope_ptr = Self::dev_ptr_or_err("mla_q_kv_norm_split q_nope", &q_nope_st)?;
        let mut q_rope_ptr = Self::dev_ptr_or_err("mla_q_kv_norm_split q_rope", &q_rope_st)?;
        let mut kv_nope_ptr = Self::dev_ptr_or_err("mla_q_kv_norm_split kv_nope", &kv_nope_st)?;
        let mut kv_rope_ptr = Self::dev_ptr_or_err("mla_q_kv_norm_split kv_rope", &kv_rope_st)?;

        let mut nope_i = qk_nope_dim as i32;
        let mut rope_i = qk_rope_dim as i32;
        let mut v_i = v_dim as i32;
        let mut eps_f = eps;

        let mut args: [*mut c_void; 12] = [
            &mut q_ptr as *mut *mut c_void as *mut c_void,
            &mut kv_ptr as *mut *mut c_void as *mut c_void,
            &mut qw_ptr as *mut *mut c_void as *mut c_void,
            &mut kvw_ptr as *mut *mut c_void as *mut c_void,
            &mut q_nope_ptr as *mut *mut c_void as *mut c_void,
            &mut q_rope_ptr as *mut *mut c_void as *mut c_void,
            &mut kv_nope_ptr as *mut *mut c_void as *mut c_void,
            &mut kv_rope_ptr as *mut *mut c_void as *mut c_void,
            &mut nope_i as *mut i32 as *mut c_void,
            &mut rope_i as *mut i32 as *mut c_void,
            &mut v_i as *mut i32 as *mut c_void,
            &mut eps_f as *mut f32 as *mut c_void,
        ];

        let total = (qk_nope_dim + qk_rope_dim) as u32;
        let block_size = 256u32;
        let grid_size = (total + block_size - 1) / block_size;

        let module = compile_and_load_kernel(KernelId::MLA_Q_KV_NORM_SPLIT.source(), self.ordinal)?;
        let mut func: CUfunction = std::ptr::null_mut();
        unsafe {
            let func_name = std::ffi::CString::new(KernelId::MLA_Q_KV_NORM_SPLIT.name())
                .map_err(|e| Error::Backend(format!("invalid kernel name: {e}")))?;
            let res = cuModuleGetFunction(&mut func, module, func_name.as_ptr());
            if res != 0 {
                return Err(Error::Backend(format!(
                    "cuModuleGetFunction({}) failed: {res}",
                    KernelId::MLA_Q_KV_NORM_SPLIT.name()
                )));
            }
            let launch_res = cuLaunchKernel(
                func,
                grid_size.max(1),
                1,
                1,
                block_size,
                1,
                1,
                0,
                self.stream(),
                args.as_mut_ptr() as *mut *mut c_void,
                std::ptr::null_mut(),
            );
            if launch_res != 0 {
                return Err(Error::Backend(format!(
                    "cuLaunchKernel({}) failed: {launch_res}",
                    KernelId::MLA_Q_KV_NORM_SPLIT.name()
                )));
            }
        }

        Ok((
            Box::new(q_nope_st),
            Box::new(q_rope_st),
            Box::new(kv_nope_st),
            Box::new(kv_rope_st),
            Box::new(CudaHandle::new(self.stream(), self.ordinal)),
        ))
    }
}
