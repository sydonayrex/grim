//! The `impl AttentionOps for RocmDevice` trait-required block, kept whole.

use grim_tensor::backend::ComputeHandle;
use grim_tensor::dtype::{ArithType, DType, Storage};
use grim_tensor::error::{Error, Result};
use grim_tensor::{AttentionOps, BackendStorage, Shape};
use std::collections::HashMap;

use crate::device::roc_device::RocmDevice;
use crate::device::routing::moe_arm;
use crate::memory::storage::RocmStorage;
use crate::{
    HipDim3, QkvAttentionFusionConfig, QuantMode, RocmHandle, arg, as_rocm, dev_ptr, dtype_f32,
    hipFreeAsync, linear_launch, upload_device_buffer,
};

/// Device descriptor for `grim_inkling2_sconv_restore_batch` (must match HIP layout).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SconvRestoreDesc {
    pub ring: u64,
    pub snap: u64,
    pub rec: u64,
    pub dim: i32,
    pub hist: i32,
    pub old_len: i32,
    pub rec_seq: i32,
    pub _pad: i32,
}

impl AttentionOps for RocmDevice {
    /// SageAttention dispatch. The GPU entry existed without trait wiring, so callers always hit the
    /// Unimplemented default and fell back to the F32 qkv path; this makes the kernel reachable.
    fn sage_attention(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.sage_attention_gpu(q, k, v, num_kv_heads, kv_seq_len, out_shape)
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
        let quant_format = match std::env::var("GRIM_KV_QUANT_FORMAT").as_deref() {
            Ok("q4khalf") | Ok("q4k_half") | Ok("3") => crate::fusion::KvQuantFormat::Q4KHalf,
            Ok("q4k") | Ok("2") => crate::fusion::KvQuantFormat::Q4K,
            Ok("q8_0") | Ok("q8") | Ok("1") => crate::fusion::KvQuantFormat::Q8_0,
            Ok("legacy") => {
                crate::fusion::KvQuantFormat::from_legacy_quant_bits(quant_bits as u8, true)
            }
            _ => match quant_bits {
                3 => crate::fusion::KvQuantFormat::Q4KHalf,
                _ => crate::fusion::KvQuantFormat::from_legacy_quant_bits(quant_bits as u8, true),
            },
        };
        self.kv_dequant_attention_impl(
            q,
            k_tensor,
            k_scales,
            v_tensor,
            v_scales,
            num_kv_heads,
            kv_seq_len,
            cache_offset,
            quant_format,
            quant_bits,
            out_shape,
        )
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
        let q_s = as_rocm(q_raw)?;
        let kv_s = as_rocm(kv_raw)?;
        let qw_s = as_rocm(q_norm_w)?;
        let kvw_s = as_rocm(kv_norm_w)?;

        let q_nope_st = RocmStorage::alloc_gpu(
            &Shape::new(vec![qk_nope_dim]),
            dtype_f32(),
            &self.allocator,
            self.ordinal,
        )?;
        let q_rope_st = RocmStorage::alloc_gpu(
            &Shape::new(vec![qk_rope_dim]),
            dtype_f32(),
            &self.allocator,
            self.ordinal,
        )?;
        let kv_nope_st = RocmStorage::alloc_gpu(
            &Shape::new(vec![qk_nope_dim]),
            dtype_f32(),
            &self.allocator,
            self.ordinal,
        )?;
        let kv_rope_st = RocmStorage::alloc_gpu(
            &Shape::new(vec![qk_rope_dim]),
            dtype_f32(),
            &self.allocator,
            self.ordinal,
        )?;

        let mut q_ptr = dev_ptr(q_s)?;
        let mut kv_ptr = dev_ptr(kv_s)?;
        let mut qw_ptr = dev_ptr(qw_s)?;
        let mut kvw_ptr = dev_ptr(kvw_s)?;
        let mut q_nope_ptr = dev_ptr(&q_nope_st)?;
        let mut q_rope_ptr = dev_ptr(&q_rope_st)?;
        let mut kv_nope_ptr = dev_ptr(&kv_nope_st)?;
        let mut kv_rope_ptr = dev_ptr(&kv_rope_st)?;
        let mut nope_i = qk_nope_dim as i32;
        let mut rope_i = qk_rope_dim as i32;
        let mut v_i = v_dim as i32;
        let mut eps_f = eps;

        let total = qk_nope_dim + qk_rope_dim;
        let (grid, block) = linear_launch(total);
        self.launch_compute_kernel(
            "grim_mla_q_kv_norm_split",
            grid,
            block,
            &mut [
                arg(&mut q_ptr),
                arg(&mut kv_ptr),
                arg(&mut qw_ptr),
                arg(&mut kvw_ptr),
                arg(&mut q_nope_ptr),
                arg(&mut q_rope_ptr),
                arg(&mut kv_nope_ptr),
                arg(&mut kv_rope_ptr),
                arg(&mut nope_i),
                arg(&mut rope_i),
                arg(&mut v_i),
                arg(&mut eps_f),
            ],
        )?;

        Ok((
            Box::new(q_nope_st),
            Box::new(q_rope_st),
            Box::new(kv_nope_st),
            Box::new(kv_rope_st),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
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
        let q_abs = q_absorbed
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_absorbed_decode: q_absorbed is not RocmStorage".into())
            })?;
        let q_r = q_rope
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_absorbed_decode: q_rope is not RocmStorage".into())
            })?;
        let kv = kv_cache
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_absorbed_decode: kv_cache is not RocmStorage".into())
            })?;
        let o = out
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("mla_absorbed_decode: out is not RocmStorage".into()))?;
        let w = w_uv
            .map(|s| {
                s.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
                    Error::Backend("mla_absorbed_decode: w_uv is not RocmStorage".into())
                })
            })
            .transpose()?;
        self.launch_mla_absorbed_decode(
            q_abs,
            q_r,
            kv,
            w,
            o,
            num_heads,
            kv_lora_rank,
            qk_rope_dim,
            v_head_dim,
            seq_len,
            w_uv_offset_words,
            w_uv_head_stride_words,
            None,
        )?;
        Ok(Box::new(crate::device::handles::RocmHandle::new(Some(
            self.active_stream(),
        ))))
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
        let q_abs = q_absorbed
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_absorbed_decode_scaled: q_absorbed is not RocmStorage".into())
            })?;
        let q_r = q_rope
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_absorbed_decode_scaled: q_rope is not RocmStorage".into())
            })?;
        let kv = kv_cache
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_absorbed_decode_scaled: kv_cache is not RocmStorage".into())
            })?;
        let o = out.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
            Error::Backend("mla_absorbed_decode_scaled: out is not RocmStorage".into())
        })?;
        let w = w_uv
            .map(|s| {
                s.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
                    Error::Backend("mla_absorbed_decode_scaled: w_uv is not RocmStorage".into())
                })
            })
            .transpose()?;
        self.launch_mla_absorbed_decode_scaled(
            q_abs,
            q_r,
            kv,
            w,
            o,
            num_heads,
            kv_lora_rank,
            qk_rope_dim,
            v_head_dim,
            seq_len,
            w_uv_offset_words,
            w_uv_head_stride_words,
            None,
            inv_sqrt_d,
        )?;
        Ok(Box::new(crate::device::handles::RocmHandle::new(Some(
            self.active_stream(),
        ))))
    }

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
        let q_abs = q_absorbed
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_absorbed_prefill: q_absorbed is not RocmStorage".into())
            })?;
        let q_r = q_rope
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_absorbed_prefill: q_rope is not RocmStorage".into())
            })?;
        let kv = kv_cache
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| {
                Error::Backend("mla_absorbed_prefill: kv_cache is not RocmStorage".into())
            })?;
        let o = out
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("mla_absorbed_prefill: out is not RocmStorage".into()))?;

        if q_len == 0 || num_heads == 0 {
            return Ok(Box::new(crate::device::handles::RocmHandle::new(Some(
                self.active_stream(),
            ))));
        }
        // The kernel's per-thread accumulator is a fixed 8 registers deep.
        if kv_lora_rank > 8 * crate::device::util::ROCM_COMPUTE_BLOCK as usize {
            return Err(Error::Backend(format!(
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
        if q_rope.shape().elem_count() != q_len * num_heads * qk_rope_dim {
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

        let mut q_abs_ptr = q_abs.device_ptr.ok_or_else(|| {
            Error::Backend("mla_absorbed_prefill: q_absorbed has no device ptr".into())
        })?;
        let mut q_rope_ptr = q_r.device_ptr.ok_or_else(|| {
            Error::Backend("mla_absorbed_prefill: q_rope has no device ptr".into())
        })?;
        let mut kv_ptr = kv.device_ptr.ok_or_else(|| {
            Error::Backend("mla_absorbed_prefill: kv_cache has no device ptr".into())
        })?;
        let mut out_ptr = o
            .device_ptr
            .ok_or_else(|| Error::Backend("mla_absorbed_prefill: out has no device ptr".into()))?;
        let mut a_q = q_len as i32;
        let mut a_h = num_heads as i32;
        let mut a_rank = kv_lora_rank as i32;
        let mut a_rope = qk_rope_dim as i32;
        let mut a_off = q_abs_offset as i32;
        let mut a_kv = kv_len as i32;
        let mut a_scale = inv_sqrt_d;

        // One block per (query, head); `s_dot` needs block_size floats.
        let block = 256usize;
        self.launch_compute_kernel_with_solution(
            "grim_mla_absorbed_prefill",
            crate::HipDim3::new((q_len * num_heads) as u32, 1, 1),
            crate::HipDim3::new(block as u32, 1, 1),
            &mut [
                arg(&mut q_abs_ptr),
                arg(&mut q_rope_ptr),
                arg(&mut kv_ptr),
                arg(&mut out_ptr),
                arg(&mut a_q),
                arg(&mut a_h),
                arg(&mut a_rank),
                arg(&mut a_rope),
                arg(&mut a_off),
                arg(&mut a_kv),
                arg(&mut a_scale),
            ],
            None,
            block * std::mem::size_of::<f32>(),
        )?;
        Ok(Box::new(crate::device::handles::RocmHandle::new(Some(
            self.active_stream(),
        ))))
    }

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
        // Compute host-side window_lo per-query position: For full causal attention (window == None), window_lo = 0 for all queries.
        // For sliding-window (window == Some(w)), window_lo = max(0, abs_i - w + 1) is constant.
        let window_lo_i: i32 = match window {
            None => 0,
            Some(w) => {
                let abs_first = cache_offset as usize;
                let win_lo = abs_first.saturating_sub(w.saturating_sub(1));
                i32::try_from(win_lo)
                    .map_err(|_| Error::Backend("window_lo exceeds i32::MAX".into()))?
            }
        };
        let config = {
            let out_dims = out_shape.dims();
            let (seq_len, num_heads, head_dim) = if out_dims.len() == 3 {
                (out_dims[0], out_dims[1], out_dims[2])
            } else if out_dims.len() == 2 {
                // A flat out shape carries no head_dim, so it has to be recovered.
                // It must come from K, whose last axis IS head_dim (3-D) or
                // num_kv_heads*head_dim (2-D). Recovering it from the QUERY width
                // and dividing by num_kv_heads was wrong for GQA: the query is
                // num_heads*head_dim wide, so that yields
                // head_dim*num_heads/num_kv_heads, and num_heads then comes back
                // as num_kv_heads. It accidentally worked only when
                // num_heads == num_kv_heads, and for Qwen3.8 (24/4) it asked the
                // kernel for 4 heads of 1536 - a geometry that runs and returns
                // nonsense rather than failing.
                let seq_len = out_dims[0];
                let hidden_dim = out_dims[1];
                let k_dims = k.shape().dims();
                let q_dims = q.shape().dims();
                let head_dim = match (q_dims.len(), k_dims.len()) {
                    (_, 3) => k_dims[2],
                    (_, 2) if num_kv_heads > 0 => k_dims[1] / num_kv_heads,
                    (3, _) => q_dims[2],
                    _ => hidden_dim / num_kv_heads.max(1),
                };
                if head_dim == 0 {
                    return Err(Error::Shape(
                        "qkv_attention head_dim resolved to zero; malformed model dimension".into(),
                    ));
                }
                if hidden_dim % head_dim != 0 {
                    return Err(Error::Shape(format!(
                        "qkv_attention: out width {hidden_dim} is not a whole number of \
                         head_dim {head_dim} rows"
                    )));
                }
                let num_heads = hidden_dim / head_dim;
                (seq_len, num_heads, head_dim)
            } else {
                return Err(Error::Shape(
                    "qkv_attention expects 2-D [seq_len, hidden_dim] or 3-D [seq_len, num_heads, head_dim] output shape".into(),
                ));
            };
            QkvAttentionFusionConfig {
                enabled: true,
                num_heads,
                num_kv_heads,
                head_dim,
                max_seq_len: seq_len,
                wavefront_size: self.props.wavefront_size as u32,
                quant_mode: QuantMode::Fp32,
            }
        };
        if !config.enabled {
            return Err(Error::Backend(
                "qkv_attention: kernel is gated (QkvAttentionFusionConfig.enabled=false)".into(),
            ));
        }

        // ─── structural validation ──────────────────────────────────────
        if config.num_heads == 0 || config.num_kv_heads == 0 || config.head_dim == 0 {
            return Err(Error::Shape(
                "qkv_attention: zero-sized num_heads / num_kv_heads / head_dim".into(),
            ));
        }
        if config.num_heads % config.num_kv_heads != 0 {
            return Err(Error::Shape(format!(
                "qkv_attention: num_heads ({}) must be a multiple of num_kv_heads ({})",
                config.num_heads, config.num_kv_heads
            )));
        }
        if config.head_dim > 256 {
            return Err(Error::Shape(format!(
                "qkv_attention Phase 2 supports head_dim <= 256 (got {})",
                config.head_dim
            )));
        }

        let q_s = as_rocm(q)?;
        let k_s = as_rocm(k)?;
        let v_s = as_rocm(v)?;
        if !q_s.device_ptr_is_valid() || !k_s.device_ptr_is_valid() || !v_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "qkv_attention: inputs lack a valid device pointer".into(),
            ));
        }
        // KV representation gate: the scalar/flash kernels read K/V as f32,
        // the tiled and f16kv kernels as fp16. Mixed dtypes fail loud (host
        // fallback) rather than reinterpreting — same discipline as the
        // arena M3 checks.
        let kv_is_f16 = k_s.dtype.arith == ArithType::F16 && v_s.dtype.arith == ArithType::F16;
        let kv_is_f32 = k_s.dtype.arith == ArithType::F32 && v_s.dtype.arith == ArithType::F32;
        if !kv_is_f16 && !kv_is_f32 {
            return Err(Error::Unimplemented(
                "qkv_attention: K/V arenas must share one dtype (f32 or f16)".into(),
            ));
        }
        let out_dims = out_shape.dims();
        let seq_len = out_dims[0];

        // ─── allocate output + launch ────────────────────────────────────
        let launch = config.hip_launch_params();
        let mut storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let out_ptr = dev_ptr(&storage)?;
        let q_ptr = dev_ptr(q_s)?;
        let k_ptr = dev_ptr(k_s)?;
        let v_ptr = dev_ptr(v_s)?;

        let mut max_ptr: u64 = 0;
        if let Some(m) = out_max {
            let m_s = as_rocm(m)?;
            max_ptr = dev_ptr(m_s)?;
        }
        let mut sum_ptr: u64 = 0;
        if let Some(s) = out_sum {
            let s_s = as_rocm(s)?;
            sum_ptr = dev_ptr(s_s)?;
        }

        let num_heads_i = config.num_heads as i32;
        let num_kv_heads_i = config.num_kv_heads as i32;
        let head_dim_i = config.head_dim as i32;
        let seq_len_i = seq_len as i32;
        let kv_seq_len_i = kv_seq_len as i32;
        let cache_offset_i = cache_offset as i32;
        let inv_sqrt_d: f32 = 1.0 / (config.head_dim as f32).sqrt();

        let mut qptr = q_ptr;
        let mut kptr = k_ptr;
        let mut vptr = v_ptr;
        let mut optr = out_ptr;
        let mut nh = num_heads_i;
        let mut nkv = num_kv_heads_i;
        let mut hd = head_dim_i;
        let mut sl = seq_len_i;
        let mut ksl = kv_seq_len_i;
        let mut co = cache_offset_i;
        let mut isd = inv_sqrt_d;
        let mut wlo = window_lo_i;
        let mut softcap: f32 = self.attn_logit_softcap();
        let mut oproj_ptr: u64 = 0;
        let mut odim: i32 = 0;
        let mut fuseo: i32 = 0;
        let mut alibi_ptr: u64 = 0;
        let mut has_alibi: i32 = 0;
        // Triangle attention (B1): when enabled, route prefill through the
        // scalar kernel (the only variant that carries the per-position mask)
        // and pass the mask a
        // geometry to it.
        let (tri_sink_i, tri_window_i) = crate::kernels::qkv_attention::triangle_mask_params();
        let triangle_active = tri_sink_i > 0 || tri_window_i > 0;

        // Prior RoPE / cache ops were enqueued on the same stream, so stream ordering already guarantees they complete
        // before this kernel reads q/k/v - no host sync needed (each removed sync stalls the whole per-token pipeline).

        if crate::device::util::is_debug_enabled() {
            eprintln!(
                "[GRIM_DEBUG attention] dev={} seq_len={} num_heads={} num_kv_heads={} head_dim={} kv_seq_len={} flash_decode={}",
                self.ordinal,
                seq_len,
                config.num_heads,
                config.num_kv_heads,
                config.head_dim,
                kv_seq_len,
                seq_len == 1
                    && kv_seq_len >= self.flash_decode_min_kv()
                    && window.is_none()
                    && out_max.is_none()
                    && out_sum.is_none()
                    && softcap <= 0.0
            );
        }

        // Split-KV FlashDecoding acceleration for long-context single-token decode.
        // f32 KV only: the split kernel has no fp16 views (like the scalar
        // kernel below, which dispatches to the f16kv variant instead).
        //
        // For the 2-3 row MTP window each row is served through this SAME
        // single-row launch at its own KV bound, with q/out rows staged through
        // contiguous copies exactly like the M=1 call. Combined with the exact
        // projection path this makes a row bitwise equal to standalone M=1.
        if seq_len <= 3
            && kv_is_f32
            && kv_seq_len >= self.flash_decode_min_kv()
            && kv_seq_len >= seq_len
            && window.is_none()
            && out_max.is_none()
            && out_sum.is_none()
            && softcap <= 0.0
            && !triangle_active
        {
            if seq_len > 1 {
                use grim_tensor::backend::MemoryOps as _;
                let (nh_r, nkv_r, hd_r) = (config.num_heads, config.num_kv_heads, config.head_dim);
                let row_len = nh_r * hd_r;
                let row_shape = Shape::new(vec![1, row_len]);
                let q_tmp =
                    RocmStorage::alloc_gpu(&row_shape, dtype_f32(), &self.allocator, self.ordinal)?;
                let o_tmp =
                    RocmStorage::alloc_gpu(&row_shape, dtype_f32(), &self.allocator, self.ordinal)?;
                let mut last_stream = std::ptr::null_mut();
                let mut handles: Vec<Box<dyn grim_tensor::backend::ComputeHandle>> = Vec::new();
                for r in 0..seq_len {
                    let kv_r = kv_seq_len - seq_len + 1 + r;
                    self.copy_slice_range(&q_tmp, 0, q_s, r * row_len, row_len)?;
                    if kv_r >= self.flash_decode_min_kv() {
                        let num_splits = self.flash_decode_split_count(
                            &q_tmp, k_s, v_s, &o_tmp, nh_r, nkv_r, hd_r, kv_r,
                        );
                        last_stream = self.launch_flash_decode(
                            &q_tmp, k_s, v_s, &o_tmp, nh_r, nkv_r, hd_r, kv_r, num_splits,
                        )?;
                        self.copy_slice_range(&storage, r * row_len, &o_tmp, 0, row_len)?;
                    } else {
                        // Below the flash-decode minimum the M=1 path runs the
                        // scalar kernel; re-enter with one row so this row is
                        // served by exactly the same launch. Keep the full
                        // `kv_seq_len` (part of the autotune block-dim key) and
                        // advance `cache_offset` by `r`: both must match a
                        // standalone M=1 call with `(kv_seq_len, cache_offset+r)`
                        // for bitwise row parity, not just the same causal bound.
                        let (row_out, h_out) = self.qkv_attention(
                            &q_tmp,
                            k_s,
                            v_s,
                            nkv_r,
                            kv_seq_len,
                            cache_offset + r as u32,
                            window,
                            &row_shape,
                            out_max,
                            out_sum,
                        )?;
                        self.copy_slice_range(&storage, r * row_len, row_out.as_ref(), 0, row_len)?;
                        handles.push(h_out);
                        last_stream = self.active_stream();
                    }
                }
                drop(handles);
                return Ok((
                    Box::new(storage),
                    Box::new(RocmHandle::new(Some(last_stream))),
                ));
            }
            let num_splits = self.flash_decode_split_count(
                q_s,
                k_s,
                v_s,
                &storage,
                config.num_heads,
                config.num_kv_heads,
                config.head_dim,
                kv_seq_len,
            );
            if crate::device::util::is_debug_enabled() {
                eprintln!(
                    "[GRIM_DEBUG flash_decode] dev={} num_splits={} kv_seq_len={}",
                    self.ordinal, num_splits, kv_seq_len
                );
            }
            let stream = self.launch_flash_decode(
                q_s,
                k_s,
                v_s,
                &storage,
                config.num_heads,
                config.num_kv_heads,
                config.head_dim,
                kv_seq_len,
                num_splits,
            )?;
            return Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))));
        }

        // ─── Query-tiled prefill attention ──────────────────────────────
        //
        // The scalar kernel below launches one block per (query, head) and each
        // block reads its whole causal KV range from DRAM: at 3928 tokens that
        // is 126.4 GB of traffic per layer, and the measured 287 ms is exactly
        // that at ~440 GB/s — i.e. the kernel sits ON this card's GDDR6
        // roofline, so the only lever is reading K/V less often. The tiled
        // kernel puts QT consecutive queries in one block and reuses each K/V
        // row from registers, cutting traffic by ~QT.
        //
        // whole number of query heads per KV head.
        //
        // The tiled kernel reads K/V unconditionally as fp16
        // (`k16`/`v16` views + `fp16_bits_to_float_device`); on f32 arenas
        // it reinterprets bytes and the scores go NaN (measured: 113-token
        // 9B prefill, NaN logprobs; GRIM_ATTN_QT=1 scalar path finite). Gate
        // on f16 K/V so the branch only fires where it is exact — which is
        // also what makes it available again once f16 arenas land.
        let tiled_qt: usize = std::env::var("GRIM_ATTN_QT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        let kv_are_f16 = kv_is_f16;
        let wmma_f16_enabled = !matches!(
            std::env::var("GRIM_ATTN_WMMA_F16").as_deref(),
            Ok("0" | "false" | "off")
        );
        if wmma_f16_enabled
            && !triangle_active
            && matches!(self.gpu_target.as_str(), "gfx1200" | "gfx1201")
            && kv_are_f16
            && seq_len >= 64
            && window.is_none()
            && out_max.is_none()
            && out_sum.is_none()
            && softcap <= 0.0
            && config.head_dim > 0
            && config.head_dim <= 256
            && config.head_dim % 16 == 0
            && config.num_kv_heads > 0
            && config.num_heads % config.num_kv_heads == 0
        {
            use crate::device::attention::fa_config::fa_config;
            let q_per_kv = config.num_heads / config.num_kv_heads;
            // RDNA FA dispatch: the v3/v4 kernels map one 32-lane wave to one
            // query head and derive their own block from the ratio
            // (qkv_attention.rs:7189), so their block stays `q_per_kv * 32`.
            // The v2/v1 fallback tiles 32 KV columns and takes its block from
            // `fa_config`. `fa_ncols2` is tested but has no consumer here: the
            // v3 grid is `(seq/16, num_kv_heads)` with no tile-width argument.
            let use_v3 = !matches!(
                std::env::var("GRIM_PREFILL_WMMA_V3").as_deref(),
                Ok("0" | "false" | "off")
            ) && !matches!(
                std::env::var("GRIM_PREFILL_WMMA_V2").as_deref(),
                Ok("0" | "false" | "off")
            ) && (2..=8).contains(&q_per_kv);
            let use_v4_bc64 = !matches!(
                std::env::var("GRIM_PREFILL_WMMA_V4").as_deref(),
                Ok("0" | "false" | "off")
            );
            let fallback_cfg = fa_config(&self.gpu_target, 32);
            let (kname, wmma_grid, wmma_block) = if use_v3 {
                (
                    if use_v4_bc64 {
                        "grim_qkv_attention_wmma_f16_v4_bc64"
                    } else {
                        "grim_qkv_attention_wmma_f16_v3"
                    },
                    crate::HipDim3::new(seq_len.div_ceil(16) as u32, config.num_kv_heads as u32, 1),
                    crate::HipDim3::new((q_per_kv * 32) as u32, 1, 1),
                )
            } else if matches!(
                std::env::var("GRIM_PREFILL_WMMA_V2").as_deref(),
                Ok("0" | "false" | "off")
            ) {
                (
                    "grim_qkv_attention_wmma_f16",
                    crate::HipDim3::new(seq_len.div_ceil(64) as u32, config.num_heads as u32, 1),
                    crate::HipDim3::new(fallback_cfg.nthreads, 1, 1),
                )
            } else {
                (
                    "grim_qkv_attention_wmma_f16_v2",
                    crate::HipDim3::new(seq_len.div_ceil(64) as u32, config.num_heads as u32, 1),
                    crate::HipDim3::new(fallback_cfg.nthreads, 1, 1),
                )
            };
            let stream = self.launch_compute_kernel(
                kname,
                wmma_grid,
                wmma_block,
                &mut [
                    arg(&mut qptr),
                    arg(&mut kptr),
                    arg(&mut vptr),
                    arg(&mut optr),
                    arg(&mut nh),
                    arg(&mut nkv),
                    arg(&mut hd),
                    arg(&mut sl),
                    arg(&mut ksl),
                    arg(&mut co),
                    arg(&mut isd),
                ],
            )?;
            return Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))));
        }
        if tiled_qt > 1
            && !triangle_active
            && kv_are_f16
            && seq_len >= 64
            && window.is_none()
            && out_max.is_none()
            && out_sum.is_none()
            && softcap <= 0.0
            && config.head_dim <= 256
            && config.num_kv_heads > 0
            && config.num_heads % config.num_kv_heads == 0
        {
            let qt: usize = tiled_qt.min(4);
            let mut qt_i = qt as i32;
            let tiled_grid =
                crate::HipDim3::new(seq_len.div_ceil(qt) as u32, config.num_heads as u32, 1);
            let tiled_block = crate::HipDim3::new(128, 1, 1);
            let stream = self.launch_compute_kernel(
                "grim_qkv_attention_tiled",
                tiled_grid,
                tiled_block,
                &mut [
                    arg(&mut qptr),
                    arg(&mut kptr),
                    arg(&mut vptr),
                    arg(&mut optr),
                    arg(&mut nh),
                    arg(&mut nkv),
                    arg(&mut hd),
                    arg(&mut sl),
                    arg(&mut ksl),
                    arg(&mut co),
                    arg(&mut isd),
                    arg(&mut qt_i),
                ],
            )?;
            return Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))));
        }

        if !triangle_active
            && kv_is_f16
            && seq_len >= 1
            // The splitk kernel holds MAX_Q_PER_WAVE=3 slots per wave (12 rows
            // per CTA) and grid.z tiles the query rows (ceil(n_q/12) CTAs), so
            // seq_len up to 4 (n_q=24) is covered across at most two CTAs.
            && seq_len <= 8
            && kv_seq_len >= 64
            && crate::device::compute::small_m_policy::attn_splitk(
                crate::device::compute::small_m_policy::SplitkArm::F16,
            )
        {
            let stream = crate::kernels::qkv_attention::launch_qkv_attention_eager_f16_splitk(
                self,
                q_ptr,
                k_ptr,
                v_ptr,
                out_ptr,
                max_ptr,
                sum_ptr,
                num_heads_i,
                num_kv_heads_i,
                head_dim_i,
                seq_len_i,
                kv_seq_len_i,
                inv_sqrt_d,
                window_lo_i,
                softcap,
                alibi_ptr,
                has_alibi,
            )?;
            return Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))));
        }

        // f32 KV arenas: the query-tiled 16-row WMMA kernel exists in f32 form
        // (`grim_qkv_attention_wmma`, 64-thread launch) with a complete launch
        // helper, but had NO launch site - so f32 K/V always fell to the scalar
        // kernel below, which re-reads the whole causal KV range per query
        // (O(seq^2) traffic; measured 47 ms at M=256, 187 ms at M=512).
        // It supports window/max/sum in its own signature but not softcap or
        // alibi, so this arm is limited to the plain causal case.
        if !kv_is_f16
            && !triangle_active
            && seq_len >= 16
            && window.is_none()
            && out_max.is_none()
            && out_sum.is_none()
            && softcap <= 0.0
            && has_alibi == 0
            && config.head_dim > 0
            && config.head_dim <= 256
            && config.head_dim % 16 == 0
            && config.num_kv_heads > 0
            && config.num_heads % config.num_kv_heads == 0
            && !matches!(
                std::env::var("GRIM_ATTN_WMMA_F32").as_deref(),
                Ok("0" | "false" | "off")
            )
        {
            crate::kernels::qkv_attention::launch_qkv_attention_wmma(
                self,
                q,
                k,
                v,
                &mut storage,
                None,
                None,
                config.num_heads as u32,
                config.num_kv_heads as u32,
                config.head_dim as u32,
                seq_len as u32,
                kv_seq_len as u32,
                cache_offset,
                window_lo_i,
            )?;
            return Ok((Box::new(storage), Box::new(RocmHandle::new(None))));
        }

        // f16 KV arenas (GRIM_F16_KV) take the f16kv scalar variant: identical
        // math and signature, K/V rows read as fp16. f32 keeps the original.
        // (Tiled above already split on the same condition; flash_decode is
        // f32-gated at its own site.)
        let scalar_kernel = if kv_is_f16 {
            "grim_qkv_attention_f16kv"
        } else {
            "grim_qkv_attention"
        };
        let mut launch_block_dim = launch.block_dim;
        let arch_leak: &'static str = self.intern_str(&self.gpu_target);
        let key = crate::autotune::KernelKey {
            kernel: "grim_qkv_attention",
            gpu_arch: arch_leak,
            m: config.num_heads,
            n: config.head_dim,
            k: crate::device::attention::flash_decode::bucket_kv_len(kv_seq_len),
        };
        let mut tuned_block_dim: Option<u32> = None;
        if let Ok(tuner) = self.autotuner.read() {
            if let Some(cfg) = tuner.lookup(key) {
                if cfg.block_dim > 0 {
                    launch_block_dim.x = cfg.block_dim;
                    tuned_block_dim = Some(cfg.block_dim);
                }
            }
        }
        if tuned_block_dim.is_none() {
            // WI-X5: record side - on a cache miss (and under the GRIM_ATTENTION_AUTOTUNE gates inside the helper), sweep candidate block dims with real launches and record the winner.
            // The sweep writes the same attention output into `storage`; the real launch below then runs.
            let sweep_winner = self.autotune_attention_block_dim(
                key,
                launch.block_dim.x,
                kv_seq_len,
                512,
                |block_x| {
                    // Fresh arg copies per launch; the outer locals stay
                    // untouched for the real launch below.
                    let mut qptr = q_ptr;
                    let mut kptr = k_ptr;
                    let mut vptr = v_ptr;
                    let mut optr = out_ptr;
                    let mut max_ptr = max_ptr;
                    let mut sum_ptr = sum_ptr;
                    let mut nh = num_heads_i;
                    let mut nkv = num_kv_heads_i;
                    let mut hd = head_dim_i;
                    let mut sl = seq_len_i;
                    let mut ksl = kv_seq_len_i;
                    let mut co = cache_offset_i;
                    let mut isd = inv_sqrt_d;
                    let mut wlo = window_lo_i;
                    let mut softcap = softcap;
                    let mut oproj_ptr: u64 = 0;
                    let mut odim: i32 = 0;
                    let mut fuseo: i32 = 0;
                    let mut alibi_ptr: u64 = 0;
                    let mut has_alibi: i32 = 0;
                    let mut tri_sink = tri_sink_i;
                    let mut tri_window = tri_window_i;
                    self.launch_compute_kernel(
                        scalar_kernel,
                        launch.grid_dim,
                        HipDim3::new(block_x, 1, 1),
                        &mut [
                            arg(&mut qptr),
                            arg(&mut kptr),
                            arg(&mut vptr),
                            arg(&mut optr),
                            arg(&mut max_ptr),
                            arg(&mut sum_ptr),
                            arg(&mut nh),
                            arg(&mut nkv),
                            arg(&mut hd),
                            arg(&mut sl),
                            arg(&mut ksl),
                            arg(&mut co),
                            arg(&mut isd),
                            arg(&mut wlo),
                            arg(&mut softcap),
                            arg(&mut oproj_ptr),
                            arg(&mut odim),
                            arg(&mut fuseo),
                            arg(&mut alibi_ptr),
                            arg(&mut has_alibi),
                            arg(&mut tri_sink),
                            arg(&mut tri_window),
                        ],
                    )
                    .map(|_| ())
                },
            );
            if let Some(winner) = sweep_winner {
                launch_block_dim.x = winner;
            }
        }

        // Force single-wave (blockDim=32) for decode attention to eliminate
        // cross-wave online-softmax merge reassociation, matching CPU reference
        // accumulation order bit-for-bit. Env-gated for testing; default keeps
        // the autotuned block dim for performance.
        if seq_len == 1 && std::env::var("GRIM_ATTN_DECODE_SINGLE_WAVE").as_deref() == Ok("1") {
            launch_block_dim.x = 32;
        }

        let mut tri_sink = tri_sink_i;
        let mut tri_window = tri_window_i;
        let stream = self.launch_compute_kernel(
            scalar_kernel,
            launch.grid_dim,
            launch_block_dim,
            &mut [
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut optr),
                arg(&mut max_ptr),
                arg(&mut sum_ptr),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut hd),
                arg(&mut sl),
                arg(&mut ksl),
                arg(&mut co),
                arg(&mut isd),
                arg(&mut wlo),
                arg(&mut softcap),
                arg(&mut oproj_ptr),
                arg(&mut odim),
                arg(&mut fuseo),
                arg(&mut alibi_ptr),
                arg(&mut has_alibi),
                arg(&mut tri_sink),
                arg(&mut tri_window),
            ],
        )?;

        let _ = (
            qptr, kptr, vptr, optr, max_ptr, sum_ptr, nh, nkv, hd, sl, ksl, co, isd, wlo, softcap,
            oproj_ptr, odim, fuseo, alibi_ptr, has_alibi,
        );

        // No post-launch sync: the output storage is returned to the caller and any readback (or same-stream reuse of pooled scratch) is ordered by the single active stream.
        // A sync here would serialize the CPU against every attention of every layer of every.

        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Phase-2 int8-KV attend (scalar-style): K/V are biased-u8 codes with
    /// f32 per-(row, kv_head) scales. Same contract as `qkv_attention` minus
    /// max/sum side outputs, alibi, and fused-O (all rejected loudly); window
    /// and softcap honored. Graph-capture safe (no allocation inside the
    /// launch itself beyond the caller-visible output).
    #[allow(clippy::too_many_arguments)]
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
        use grim_tensor::dtype::ArithType as AT;
        // Same softcap source as the scalar path (device config, not a param).
        let softcap: f32 = self.attn_logit_softcap();
        let check = |s: &dyn BackendStorage, want: AT, what: &str| -> Result<()> {
            let a = as_rocm(s)?;
            if a.dtype.arith != want {
                return Err(Error::Backend(format!(
                    "launch_qkv_attention_i8: {what} must be {want:?}, got {:?}",
                    a.dtype.arith
                )));
            }
            if !a.device_ptr_is_valid() {
                return Err(Error::Backend(format!(
                    "launch_qkv_attention_i8: {what} lacks a valid device pointer"
                )));
            }
            Ok(())
        };
        check(q, AT::F32, "q")?;
        check(k_codes, AT::U8, "k_codes")?;
        check(k_scales, AT::F32, "k_scales")?;
        check(v_codes, AT::U8, "v_codes")?;
        check(v_scales, AT::F32, "v_scales")?;
        // Accept the same two out_shape spellings as `qkv_attention`: the 3-D
        // `[seq, heads, dim]` form, and the flat `[seq, heads*dim]` form whose
        // head_dim is recovered from the row width. The flat form is what the
        // shared arena entry points build.
        // Same two out_shape spellings as `qkv_attention`. For the flat form
        // head_dim comes from the K codes arena (its last axis IS head_dim in
        // 3-D, or num_kv_heads*head_dim in 2-D) — NEVER from the query width,
        // which under GQA yields head_dim*num_heads/num_kv_heads.
        let dims = out_shape.dims();
        let (seq_len, num_heads, head_dim) = if dims.len() == 3 {
            (dims[0], dims[1], dims[2])
        } else if dims.len() == 2 {
            let k_dims = k_codes.shape().dims();
            let head_dim = match k_dims.len() {
                3 => k_dims[2],
                2 if num_kv_heads > 0 => k_dims[1] / num_kv_heads,
                _ => {
                    return Err(Error::Shape(
                        "qkv_attention_i8: cannot derive head_dim from the K codes arena".into(),
                    ));
                }
            };
            if head_dim == 0 || dims[1] % head_dim != 0 {
                return Err(Error::Shape(format!(
                    "qkv_attention_i8: out width {} is not a whole number of head_dim {head_dim}",
                    dims[1]
                )));
            }
            (dims[0], dims[1] / head_dim, head_dim)
        } else {
            return Err(Error::Shape(format!(
                "qkv_attention_i8: out_shape must be [seq, heads, dim] or [seq, heads*dim], \
                 got {dims:?}"
            )));
        };
        if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(Error::Backend(
                "qkv_attention_i8: num_heads must be a positive multiple of num_kv_heads".into(),
            ));
        }
        if head_dim == 0 || head_dim > 256 {
            return Err(Error::Backend(format!(
                "launch_qkv_attention_i8: head_dim {head_dim} not in 1..=256"
            )));
        }
        let window_lo_i: i32 = match window {
            None => 0,
            Some(w) => {
                let abs_first = cache_offset as usize;
                let win_lo = abs_first.saturating_sub(w.saturating_sub(1));
                i32::try_from(win_lo)
                    .map_err(|_| Error::Backend("window_lo exceeds i32::MAX".into()))?
            }
        };
        let storage = RocmStorage::alloc_gpu(
            &Shape::new(vec![seq_len, num_heads * head_dim]),
            dtype_f32(),
            &self.allocator,
            self.ordinal,
        )?;
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let mut qptr = dev_ptr(as_rocm(q)?)?;
        let mut kptr = dev_ptr(as_rocm(k_codes)?)?;
        let mut vptr = dev_ptr(as_rocm(v_codes)?)?;
        let mut ksptr = dev_ptr(as_rocm(k_scales)?)?;
        let mut vsptr = dev_ptr(as_rocm(v_scales)?)?;
        let mut optr = dev_ptr(&storage)?;
        let mut max_ptr: u64 = 0;
        let mut sum_ptr: u64 = 0;
        let mut nh = num_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sl = seq_len as i32;
        let mut ksl = kv_seq_len as i32;
        let mut co = cache_offset as i32;
        let mut isd = 1.0 / (head_dim as f32).sqrt();
        let mut wlo = window_lo_i;
        let mut sc = softcap;
        let mut oproj_ptr: u64 = 0;
        let mut odim: i32 = 0;
        let mut fuseo: i32 = 0;
        let mut alibi_ptr: u64 = 0;
        let mut has_alibi: i32 = 0;
        // Same grid contract as the scalar kernel: one block per (query, head).
        let grid = crate::HipDim3::new(seq_len as u32, num_heads as u32, 1);
        let block_dim_x = if matches!(
            self.props.wavefront_size,
            crate::device::handles::WavefrontSize::W32
        ) {
            128
        } else {
            256
        };
        let block = crate::HipDim3::new(block_dim_x, 1, 1);
        let stream = self.launch_compute_kernel(
            "grim_qkv_attention_i8kv",
            grid,
            block,
            &mut [
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut ksptr),
                arg(&mut vsptr),
                arg(&mut optr),
                arg(&mut max_ptr),
                arg(&mut sum_ptr),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut hd),
                arg(&mut sl),
                arg(&mut ksl),
                arg(&mut co),
                arg(&mut isd),
                arg(&mut wlo),
                arg(&mut sc),
                arg(&mut oproj_ptr),
                arg(&mut odim),
                arg(&mut fuseo),
                arg(&mut alibi_ptr),
                arg(&mut has_alibi),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    #[allow(clippy::too_many_arguments)]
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
        use grim_tensor::dtype::ArithType as AT;
        let softcap: f32 = self.attn_logit_softcap();
        let check = |s: &dyn BackendStorage, want: AT, what: &str| -> Result<()> {
            let a = as_rocm(s)?;
            if a.dtype.arith != want {
                return Err(Error::Backend(format!(
                    "launch_qkv_attention_i4: {what} must be {want:?}, got {:?}",
                    a.dtype.arith
                )));
            }
            if !a.device_ptr_is_valid() {
                return Err(Error::Backend(format!(
                    "launch_qkv_attention_i4: {what} lacks a valid device pointer"
                )));
            }
            Ok(())
        };
        check(q, AT::F32, "q")?;
        check(k_codes, AT::U8, "k_codes")?;
        check(k_scales, AT::F32, "k_scales")?;
        check(v_codes, AT::U8, "v_codes")?;
        check(v_scales, AT::F32, "v_scales")?;

        let dims = out_shape.dims();
        let (seq_len, num_heads, head_dim) = if dims.len() == 3 {
            (dims[0], dims[1], dims[2])
        } else if dims.len() == 2 {
            let k_dims = k_codes.shape().dims();
            let head_dim = match k_dims.len() {
                3 => k_dims[2],
                2 if num_kv_heads > 0 => k_dims[1] / num_kv_heads,
                _ => {
                    return Err(Error::Shape(
                        "qkv_attention_i4: cannot derive head_dim from the K codes arena".into(),
                    ));
                }
            };
            if head_dim == 0 || dims[1] % head_dim != 0 {
                return Err(Error::Shape(format!(
                    "qkv_attention_i4: out width {} is not a whole number of head_dim {head_dim}",
                    dims[1]
                )));
            }
            (dims[0], dims[1] / head_dim, head_dim)
        } else {
            return Err(Error::Shape(format!(
                "qkv_attention_i4: out_shape must be [seq, heads, dim] or [seq, heads*dim], \
                 got {dims:?}"
            )));
        };
        if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(Error::Backend(
                "qkv_attention_i4: num_heads must be a positive multiple of num_kv_heads".into(),
            ));
        }
        if head_dim == 0 || head_dim > 256 || head_dim % 2 != 0 {
            return Err(Error::Backend(format!(
                "launch_qkv_attention_i4: head_dim {head_dim} must be even and in 1..=256"
            )));
        }
        let window_lo_i: i32 = match window {
            None => 0,
            Some(w) => {
                let abs_first = cache_offset as usize;
                let win_lo = abs_first.saturating_sub(w.saturating_sub(1));
                i32::try_from(win_lo)
                    .map_err(|_| Error::Backend("window_lo exceeds i32::MAX".into()))?
            }
        };
        let storage = RocmStorage::alloc_gpu(
            &Shape::new(vec![seq_len, num_heads * head_dim]),
            dtype_f32(),
            &self.allocator,
            self.ordinal,
        )?;
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let mut qptr = dev_ptr(as_rocm(q)?)?;
        let mut kptr = dev_ptr(as_rocm(k_codes)?)?;
        let mut vptr = dev_ptr(as_rocm(v_codes)?)?;
        let mut ksptr = dev_ptr(as_rocm(k_scales)?)?;
        let mut vsptr = dev_ptr(as_rocm(v_scales)?)?;
        let mut optr = dev_ptr(&storage)?;
        let mut max_ptr: u64 = 0;
        let mut sum_ptr: u64 = 0;
        let mut nh = num_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sl = seq_len as i32;
        let mut ksl = kv_seq_len as i32;
        let mut co = cache_offset as i32;
        let mut isd = 1.0 / (head_dim as f32).sqrt();
        let mut wlo = window_lo_i;
        let mut sc = softcap;
        let mut oproj_ptr: u64 = 0;
        let mut odim: i32 = 0;
        let mut fuseo: i32 = 0;
        let mut alibi_ptr: u64 = 0;
        let mut has_alibi: i32 = 0;

        let grid = crate::HipDim3::new(seq_len as u32, num_heads as u32, 1);
        let block_dim_x = if matches!(
            self.props.wavefront_size,
            crate::device::handles::WavefrontSize::W32
        ) {
            128
        } else {
            256
        };
        let block = crate::HipDim3::new(block_dim_x, 1, 1);
        let stream = self.launch_compute_kernel(
            "grim_qkv_attention_i4kv",
            grid,
            block,
            &mut [
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut ksptr),
                arg(&mut vsptr),
                arg(&mut optr),
                arg(&mut max_ptr),
                arg(&mut sum_ptr),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut hd),
                arg(&mut sl),
                arg(&mut ksl),
                arg(&mut co),
                arg(&mut isd),
                arg(&mut wlo),
                arg(&mut sc),
                arg(&mut oproj_ptr),
                arg(&mut odim),
                arg(&mut fuseo),
                arg(&mut alibi_ptr),
                arg(&mut has_alibi),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// WhiteCrow (u4 group-128) dense-arena attention: launches
    /// `grim_qkv_attention_whitecrow`, which decodes the interleaved 67-byte
    /// blocks inline (scale inside each block, no sidecar buffers). Contract
    /// mirrors `qkv_attention_i4` minus the two scale arguments; head_dim is
    /// further constrained to a multiple of 128 so WhiteCrow groups align to
    /// head vectors (production Qwen: head_dim = 128, one 67 B block/head).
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
        use grim_tensor::dtype::ArithType as AT;
        let softcap: f32 = self.attn_logit_softcap();
        let check = |s: &dyn BackendStorage, want: AT, what: &str| -> Result<()> {
            let a = as_rocm(s)?;
            if a.dtype.arith != want {
                return Err(Error::Backend(format!(
                    "qkv_attention_whitecrow: {what} must be {want:?}, got {:?}",
                    a.dtype.arith
                )));
            }
            if !a.device_ptr_is_valid() {
                return Err(Error::Backend(format!(
                    "qkv_attention_whitecrow: {what} lacks a valid device pointer"
                )));
            }
            Ok(())
        };
        check(q, AT::F32, "q")?;
        check(k_arena, AT::U8, "k_arena")?;
        check(v_arena, AT::U8, "v_arena")?;

        let dims = out_shape.dims();
        let (seq_len, num_heads, head_dim) = if dims.len() == 3 {
            (dims[0], dims[1], dims[2])
        } else {
            // The WhiteCrow arena's last axis is a head's BYTE count —
            // (head_dim/128)*67 — not head_dim, so head_dim cannot be
            // recovered from the arena shape (the 2-D fallback the i4 path
            // uses would divide bytes by num_kv_heads and misread it).
            return Err(Error::Shape(format!(
                "qkv_attention_whitecrow: out_shape must be [seq, heads, dim] (the WhiteCrow \
                 arena's byte-axis shape cannot yield head_dim), got {dims:?}"
            )));
        };
        if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(Error::Backend(
                "qkv_attention_whitecrow: num_heads must be a positive multiple of num_kv_heads"
                    .into(),
            ));
        }
        if head_dim == 0 || head_dim > 256 || head_dim % 128 != 0 {
            return Err(Error::Backend(format!(
                "qkv_attention_whitecrow: head_dim {head_dim} must be a multiple of 128 in \
                 1..=256 (WhiteCrow groups are 128 values)"
            )));
        }
        let window_lo_i: i32 = match window {
            None => 0,
            Some(w) => {
                let abs_first = cache_offset as usize;
                let win_lo = abs_first.saturating_sub(w.saturating_sub(1));
                i32::try_from(win_lo)
                    .map_err(|_| Error::Backend("window_lo exceeds i32::MAX".into()))?
            }
        };
        let storage = RocmStorage::alloc_gpu(
            &Shape::new(vec![seq_len, num_heads * head_dim]),
            dtype_f32(),
            &self.allocator,
            self.ordinal,
        )?;
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let mut qptr = dev_ptr(as_rocm(q)?)?;
        let mut kptr = dev_ptr(as_rocm(k_arena)?)?;
        let mut vptr = dev_ptr(as_rocm(v_arena)?)?;
        let mut optr = dev_ptr(&storage)?;
        let mut max_ptr: u64 = 0;
        let mut sum_ptr: u64 = 0;
        let mut nh = num_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sl = seq_len as i32;
        let mut ksl = kv_seq_len as i32;
        let mut co = cache_offset as i32;
        let mut isd = 1.0 / (head_dim as f32).sqrt();
        let mut wlo = window_lo_i;
        let mut sc = softcap;
        let mut oproj_ptr: u64 = 0;
        let mut odim: i32 = 0;
        let mut fuseo: i32 = 0;
        let mut alibi_ptr: u64 = 0;
        let mut has_alibi: i32 = 0;

        let grid = crate::HipDim3::new(seq_len as u32, num_heads as u32, 1);
        let block_dim_x = if matches!(
            self.props.wavefront_size,
            crate::device::handles::WavefrontSize::W32
        ) {
            128
        } else {
            256
        };
        let block = crate::HipDim3::new(block_dim_x, 1, 1);
        let stream = self.launch_compute_kernel(
            "grim_qkv_attention_whitecrow",
            grid,
            block,
            &mut [
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut optr),
                arg(&mut max_ptr),
                arg(&mut sum_ptr),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut hd),
                arg(&mut sl),
                arg(&mut ksl),
                arg(&mut co),
                arg(&mut isd),
                arg(&mut wlo),
                arg(&mut sc),
                arg(&mut oproj_ptr),
                arg(&mut odim),
                arg(&mut fuseo),
                arg(&mut alibi_ptr),
                arg(&mut has_alibi),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// WS-3A K2V4: mixed-width (2-bit K / 4-bit V) dense-arena attention.
    /// Same shape/window handling as `qkv_attention_i4`; the K side is packed
    /// four codes per byte, so `head_dim` must be a multiple of 4.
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
        use grim_tensor::dtype::ArithType as AT;
        let softcap: f32 = self.attn_logit_softcap();
        let check = |s: &dyn BackendStorage, want: AT, what: &str| -> Result<()> {
            let a = as_rocm(s)?;
            if a.dtype.arith != want {
                return Err(Error::Backend(format!(
                    "launch_qkv_attention_i2v4: {what} must be {want:?}, got {:?}",
                    a.dtype.arith
                )));
            }
            if !a.device_ptr_is_valid() {
                return Err(Error::Backend(format!(
                    "launch_qkv_attention_i2v4: {what} lacks a valid device pointer"
                )));
            }
            Ok(())
        };
        check(q, AT::F32, "q")?;
        check(k_codes, AT::U8, "k_codes")?;
        check(k_scales, AT::F32, "k_scales")?;
        check(v_codes, AT::U8, "v_codes")?;
        check(v_scales, AT::F32, "v_scales")?;

        let dims = out_shape.dims();
        let (seq_len, num_heads, head_dim) = if dims.len() == 3 {
            (dims[0], dims[1], dims[2])
        } else if dims.len() == 2 {
            let k_dims = k_codes.shape().dims();
            let head_dim = match k_dims.len() {
                3 => k_dims[2],
                2 if num_kv_heads > 0 => k_dims[1] / num_kv_heads,
                _ => {
                    return Err(Error::Shape(
                        "qkv_attention_i2v4: cannot derive head_dim from the K codes arena".into(),
                    ));
                }
            };
            if head_dim == 0 || dims[1] % head_dim != 0 {
                return Err(Error::Shape(format!(
                    "qkv_attention_i2v4: out width {} is not a whole number of head_dim {head_dim}",
                    dims[1]
                )));
            }
            (dims[0], dims[1] / head_dim, head_dim)
        } else {
            return Err(Error::Shape(format!(
                "qkv_attention_i2v4: out_shape must be [seq, heads, dim] or [seq, heads*dim], \
                 got {dims:?}"
            )));
        };
        if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(Error::Backend(
                "qkv_attention_i2v4: num_heads must be a positive multiple of num_kv_heads".into(),
            ));
        }
        if head_dim == 0 || head_dim > 256 || head_dim % 4 != 0 {
            return Err(Error::Backend(format!(
                "launch_qkv_attention_i2v4: head_dim {head_dim} must be a multiple of 4 and in 1..=256"
            )));
        }
        let window_lo_i: i32 = match window {
            None => 0,
            Some(w) => {
                let abs_first = cache_offset as usize;
                let win_lo = abs_first.saturating_sub(w.saturating_sub(1));
                i32::try_from(win_lo)
                    .map_err(|_| Error::Backend("window_lo exceeds i32::MAX".into()))?
            }
        };
        let storage = RocmStorage::alloc_gpu(
            &Shape::new(vec![seq_len, num_heads * head_dim]),
            dtype_f32(),
            &self.allocator,
            self.ordinal,
        )?;
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let mut qptr = dev_ptr(as_rocm(q)?)?;
        let mut kptr = dev_ptr(as_rocm(k_codes)?)?;
        let mut vptr = dev_ptr(as_rocm(v_codes)?)?;
        let mut ksptr = dev_ptr(as_rocm(k_scales)?)?;
        let mut vsptr = dev_ptr(as_rocm(v_scales)?)?;
        let mut optr = dev_ptr(&storage)?;
        let mut max_ptr: u64 = 0;
        let mut sum_ptr: u64 = 0;
        let mut nh = num_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sl = seq_len as i32;
        let mut ksl = kv_seq_len as i32;
        let mut co = cache_offset as i32;
        let mut isd = 1.0 / (head_dim as f32).sqrt();
        let mut wlo = window_lo_i;
        let mut sc = softcap;
        let mut oproj_ptr: u64 = 0;
        let mut odim: i32 = 0;
        let mut fuseo: i32 = 0;
        let mut alibi_ptr: u64 = 0;
        let mut has_alibi: i32 = 0;
        // WS-3A: 2-bit keys, 4-bit values. Uniform across the launch, so the
        // kernel's width branches are not divergent.
        let mut k_bits: i32 = 2;
        let mut v_bits: i32 = 4;

        let grid = crate::HipDim3::new(seq_len as u32, num_heads as u32, 1);
        let block_dim_x = if matches!(
            self.props.wavefront_size,
            crate::device::handles::WavefrontSize::W32
        ) {
            128
        } else {
            256
        };
        let block = crate::HipDim3::new(block_dim_x, 1, 1);
        let stream = self.launch_compute_kernel(
            "grim_qkv_attention_ixkv",
            grid,
            block,
            &mut [
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut ksptr),
                arg(&mut vsptr),
                arg(&mut optr),
                arg(&mut max_ptr),
                arg(&mut sum_ptr),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut hd),
                arg(&mut sl),
                arg(&mut ksl),
                arg(&mut co),
                arg(&mut isd),
                arg(&mut wlo),
                arg(&mut sc),
                arg(&mut oproj_ptr),
                arg(&mut odim),
                arg(&mut fuseo),
                arg(&mut alibi_ptr),
                arg(&mut has_alibi),
                arg(&mut k_bits),
                arg(&mut v_bits),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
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
        let q_s = as_rocm(q)?;
        let k_s = as_rocm(k)?;
        let v_s = as_rocm(v)?;
        let slopes_s = as_rocm(alibi_slopes)?;
        if !q_s.device_ptr_is_valid()
            || !k_s.device_ptr_is_valid()
            || !v_s.device_ptr_is_valid()
            || !slopes_s.device_ptr_is_valid()
        {
            return Err(Error::Backend(
                "qkv_attention_alibi: inputs lack a valid device pointer".into(),
            ));
        }
        let out_dims = out_shape.dims();
        if out_dims.len() != 3 {
            return Err(Error::Shape(
                "qkv_attention_alibi: out_shape must be [seq, heads, head_dim]".into(),
            ));
        }
        let (seq_len, num_heads, head_dim) = (out_dims[0], out_dims[1], out_dims[2]);
        if slopes_s.shape().elem_count() < num_heads {
            return Err(Error::Shape(
                "qkv_attention_alibi: alibi_slopes must hold num_heads entries".into(),
            ));
        }

        let window_lo_i: i32 = match window {
            None => 0,
            Some(w) => (cache_offset as usize).saturating_sub(w.saturating_sub(1)) as i32,
        };
        let config = QkvAttentionFusionConfig {
            enabled: true,
            num_heads,
            num_kv_heads,
            head_dim,
            max_seq_len: seq_len,
            wavefront_size: self.props.wavefront_size as u32,
            quant_mode: QuantMode::Fp32,
        };
        let launch = config.hip_launch_params();
        let storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let out_ptr = dev_ptr(&storage)?;

        let mut qptr = dev_ptr(q_s)?;
        let mut kptr = dev_ptr(k_s)?;
        let mut vptr = dev_ptr(v_s)?;
        let mut optr = out_ptr;
        let mut max_ptr: u64 = 0;
        let mut sum_ptr: u64 = 0;
        let mut nh = num_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sl = seq_len as i32;
        let mut ksl = kv_seq_len as i32;
        let mut co = cache_offset as i32;
        let mut isd: f32 = 1.0 / (head_dim as f32).sqrt();
        let mut wlo = window_lo_i;
        let mut softcap: f32 = self.attn_logit_softcap();
        let mut oproj_ptr: u64 = 0;
        let mut odim: i32 = 0;
        let mut fuseo: i32 = 0;
        let mut alibi_ptr = dev_ptr(slopes_s)?;
        let mut has_alibi: i32 = 1;
        let (mut tri_sink, mut tri_window) = crate::kernels::qkv_attention::triangle_mask_params();

        let stream = self.launch_compute_kernel(
            "grim_qkv_attention",
            launch.grid_dim,
            launch.block_dim,
            &mut [
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut optr),
                arg(&mut max_ptr),
                arg(&mut sum_ptr),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut hd),
                arg(&mut sl),
                arg(&mut ksl),
                arg(&mut co),
                arg(&mut isd),
                arg(&mut wlo),
                arg(&mut softcap),
                arg(&mut oproj_ptr),
                arg(&mut odim),
                arg(&mut fuseo),
                arg(&mut alibi_ptr),
                arg(&mut has_alibi),
                arg(&mut tri_sink),
                arg(&mut tri_window),
            ],
        )?;
        let _ = (
            qptr, kptr, vptr, optr, max_ptr, sum_ptr, nh, nkv, hd, sl, ksl, co, isd, wlo, softcap,
            oproj_ptr, odim, fuseo, alibi_ptr, has_alibi,
        );
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    fn rope(
        &self,
        x: &dyn BackendStorage,
        positions: &[u32],
        cfg: &grim_tensor::RopeConfig,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        // P1-3: raw HIP ops below bind to the calling thread's current
        // device — pin to the owning ordinal (see matmul_op fix, 2026-08-23e).
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let dim = cfg.dim;
        let base = cfg.base;
        let x_s = as_rocm(x)?;
        if !x_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "rope: input lacks a valid device pointer".into(),
            ));
        }

        // Partial-rotary / YaRN path: dispatch to grim_rope_yarn which accepts a pre-uploaded inv_freq[]
        // buffer and handles both partial rotary_dim and YaRN magnitude correction entirely on-GPU.
        if !cfg.is_plain() {
            return self.rope_launch_yarn(x_s, positions, cfg, out_shape);
        }
        let out_dims = out_shape.dims();
        if out_dims.len() != 3 || out_dims[2] != dim {
            return Err(Error::Shape(format!(
                "RoPE expects (B,S,D={}), got {:?}",
                dim, out_dims
            )));
        }
        let b = out_dims[0] as i32;
        let s = out_dims[1] as i32;
        let d = dim as i32;
        let half = d / 2;
        if positions.len() != s as usize {
            return Err(Error::Shape(
                "rope: positions length must match seq_len".into(),
            ));
        }

        let storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let mut out_ptr = dev_ptr(&storage)?;
        let mut x_ptr = dev_ptr(x_s)?;
        let mut pos_ptr = upload_device_buffer(self.ordinal, positions)?;
        let mut b_i = b;
        let mut s_i = s;
        let mut d_i = d;
        let mut half_i = half;
        let mut base_f = base;
        let mut inter_i = if cfg.interleaved { 1 } else { 0 };

        let total = (b * s * half) as usize;
        let (grid, block) = linear_launch(total);

        let stream = self.launch_compute_kernel(
            "grim_rope",
            grid,
            block,
            &mut [
                arg(&mut x_ptr),
                arg(&mut pos_ptr),
                arg(&mut out_ptr),
                arg(&mut b_i),
                arg(&mut s_i),
                arg(&mut d_i),
                arg(&mut half_i),
                arg(&mut base_f),
                arg(&mut inter_i),
            ],
        )?;

        // pos_ptr is kernel input; release it stream-ordered after the launch
        // (graph-capturable, no host stall).
        unsafe {
            let _ = hipFreeAsync(pos_ptr, stream);
        }

        Ok((
            Box::new(storage),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
        ))
    }

    fn rerope(
        &self,
        k: &dyn BackendStorage,
        old_positions: &[u32],
        new_positions: &[u32],
        cfg: &grim_tensor::RopeConfig,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let dim = cfg.dim;
        let base = cfg.base;
        let k_s = as_rocm(k)?;
        if !k_s.device_ptr_is_valid() {
            return Err(Error::Backend(
                "rerope: input lacks a valid device pointer".into(),
            ));
        }

        let out_dims = out_shape.dims();
        if out_dims.len() != 3 || out_dims[2] != dim {
            return Err(Error::Shape(format!(
                "Re-RoPE expects (B,S,D={}), got {:?}",
                dim, out_dims
            )));
        }
        let b = out_dims[0] as i32;
        let s = out_dims[1] as i32;
        let d = dim as i32;
        let half = d / 2;
        if old_positions.len() != s as usize || new_positions.len() != s as usize {
            return Err(Error::Shape(
                "rerope: positions length must match seq_len".into(),
            ));
        }

        let storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        let mut out_ptr = dev_ptr(&storage)?;
        let mut k_ptr = dev_ptr(k_s)?;
        let mut old_pos_ptr = upload_device_buffer(self.ordinal, old_positions)?;
        let mut new_pos_ptr = upload_device_buffer(self.ordinal, new_positions)?;
        let mut b_i = b;
        let mut s_i = s;
        let mut d_i = d;
        let mut half_i = half;
        let mut base_f = base;
        let mut inter_i = if cfg.interleaved { 1 } else { 0 };

        let total = (b * s * half) as usize;
        let (grid, block) = linear_launch(total);

        let stream = self.launch_compute_kernel(
            "grim_rerope",
            grid,
            block,
            &mut [
                arg(&mut k_ptr),
                arg(&mut old_pos_ptr),
                arg(&mut new_pos_ptr),
                arg(&mut out_ptr),
                arg(&mut b_i),
                arg(&mut s_i),
                arg(&mut d_i),
                arg(&mut half_i),
                arg(&mut base_f),
                arg(&mut inter_i),
            ],
        )?;

        unsafe {
            let _ = hipFreeAsync(old_pos_ptr, stream);
            let _ = hipFreeAsync(new_pos_ptr, stream);
        }

        Ok((
            Box::new(storage),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
        ))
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
        let q_s = as_rocm(q)?;
        let k_s = as_rocm(k)?;
        let v_s = as_rocm(v)?;
        let out_storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;
        self.launch_cross_attention(
            q_s,
            k_s,
            v_s,
            &out_storage,
            num_heads,
            head_dim,
            seq_len,
            kv_seq_len,
        )?;
        Ok((
            Box::new(out_storage),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
        ))
    }

    /// SCYTHE-2 WI-5: Paged attention override. [see: `crate::launch_paged_attention`, `grim_qkv_attention_paged`]
    /// Paged attention over a quantized KV cache.
    ///
    /// Delegates to `RocmDevice::qkv_attention_paged_quant`, which routes to the
    /// `grim_qkv_attention_paged_quant` kernel: its inlined `dequant_kv_element`
    /// is what makes a packed page readable, so the unquantized
    /// `qkv_attention_paged` kernel must not be used here.
    #[allow(clippy::too_many_arguments)]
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
    ) -> grim_tensor::error::Result<(
        Box<dyn BackendStorage>,
        Box<dyn grim_tensor::backend::ComputeHandle>,
    )> {
        // Map the neutral enum onto the ROCm-side one; the discriminants are
        // identical, so this is a cast rather than a translation.
        let fmt: crate::kernels::qkv_attention::KvCacheQuantFormat = quant_format.into();
        self.qkv_attention_paged_quant(
            q,
            block_tables,
            k_pages,
            v_pages,
            out_shape,
            num_kv_heads,
            max_blocks,
            page_size,
            kv_seq_len,
            cache_offset,
            fmt,
            k_scale,
            v_scale,
        )
        .map_err(|e| match e {
            crate::Error::Shape(m) => grim_tensor::error::Error::Shape(m),
            crate::Error::Backend(m) => grim_tensor::error::Error::Backend(m),
            other => grim_tensor::error::Error::Backend(other.to_string()),
        })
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
        // Sliding-window lower bound: None    -> 0 (full causal) Some(w)  -> max(0, cache_offset - (w - 1)).
        // For decode (seq_len==1) this is exact; for prefill it is the per-block conservative lower bound.
        let window_lo_i: i32 = match window {
            None => 0,
            Some(w) => {
                let abs_first = cache_offset as usize;
                abs_first.saturating_sub(w.saturating_sub(1)) as i32
            }
        };

        let q_s = as_rocm(q)?;
        let bt_s = as_rocm(block_tables)?;
        let k_s = as_rocm(k_pages)?;
        let v_s = as_rocm(v_pages)?;

        if !q_s.device_ptr_is_valid()
            || !bt_s.device_ptr_is_valid()
            || !k_s.device_ptr_is_valid()
            || !v_s.device_ptr_is_valid()
        {
            return Err(Error::Backend(
                "qkv_attention_paged: inputs lack a valid device pointer".into(),
            ));
        }

        let out_dims = out_shape.dims();
        let batch = out_dims[0];
        let num_heads = out_dims[1];
        let head_dim = out_dims[2];

        let mut storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;

        // WI-X5: autotuner lookup + record side for the paged launch.
        // Hot path unchanged on a cache hit; the sweep below only runs under the GRIM_ATTENTION_AUTOTUNE.
        let arch_leak: &'static str = self.intern_str(&self.gpu_target);
        let paged_key = crate::autotune::KernelKey::paged_attention(
            arch_leak,
            num_heads,
            head_dim,
            kv_seq_len.clamp(1, 1 << 16),
        );
        let mut block_override: Option<u32> = None;
        if let Ok(tuner) = self.autotuner.read() {
            if let Some(cfg) = tuner.lookup(paged_key) {
                if cfg.block_dim > 0 {
                    block_override = Some(cfg.block_dim);
                }
            }
        }
        if block_override.is_none() {
            block_override = self.autotune_attention_block_dim(
                paged_key,
                self.wavefront_size() as u32 * 4,
                kv_seq_len,
                512,
                |block_x| {
                    crate::launch_paged_attention(
                        self,
                        q_s,
                        bt_s,
                        k_s,
                        v_s,
                        &mut storage,
                        batch as u32,
                        num_heads as u32,
                        num_kv_heads as u32,
                        head_dim as u32,
                        max_blocks as u32,
                        page_size as u32,
                        kv_seq_len as u32,
                        cache_offset,
                        window_lo_i,
                        Some(block_x),
                    )
                },
            );
        }

        crate::launch_paged_attention(
            self,
            q_s,
            bt_s,
            k_s,
            v_s,
            &mut storage,
            batch as u32,
            num_heads as u32,
            num_kv_heads as u32,
            head_dim as u32,
            max_blocks as u32,
            page_size as u32,
            kv_seq_len as u32,
            cache_offset,
            window_lo_i,
            block_override,
        )?;

        Ok((
            Box::new(storage),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
        ))
    }

    /// SCYTHE-2 WI-5: Tree attention override. [see: `crate::launch_tree_attention`, `grim_tree_attention`]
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
        let q_s = as_rocm(q)?;
        let k_s = as_rocm(k)?;
        let v_s = as_rocm(v)?;
        let tp_s = as_rocm(tree_parents)?;

        if !q_s.device_ptr_is_valid()
            || !k_s.device_ptr_is_valid()
            || !v_s.device_ptr_is_valid()
            || !tp_s.device_ptr_is_valid()
        {
            return Err(Error::Backend(
                "tree_attention: an input lacks a valid device pointer".into(),
            ));
        }
        // The tree kernel reads q/k/v as raw float pointers; accepting an
        // int8/FP8/WhiteCrow arena would silently reinterpret packed bytes.
        if q_s.dtype.arith != ArithType::F32
            || k_s.dtype.arith != ArithType::F32
            || v_s.dtype.arith != ArithType::F32
        {
            return Err(Error::Unimplemented(
                "tree_attention: q/k/v must be F32 (use GRIM_KV_ARENA=f32)".into(),
            ));
        }

        let out_dims = out_shape.dims();
        let batch = out_dims[0];
        let one_plus_gamma = out_dims[1];
        let num_heads = out_dims[2];
        let head_dim = out_dims[3];

        let mut storage =
            RocmStorage::alloc_gpu(out_shape, dtype_f32(), &self.allocator, self.ordinal)?;

        crate::launch_tree_attention(
            self,
            q_s,
            k_s,
            v_s,
            tp_s,
            &mut storage,
            batch as u32,
            num_heads as u32,
            num_kv_heads as u32,
            head_dim as u32,
            (one_plus_gamma.saturating_sub(1)) as u32,
            kv_seq_len as u32,
            cache_offset,
        )?;

        Ok((
            Box::new(storage),
            Box::new(RocmHandle::new(Some(self.active_stream()))),
        ))
    }
}

/// `as_rocm` + residency check against the dispatching device ordinal.
/// Site-tagged so a wrong-device tensor is named, not a page fault.
macro_rules! asr {
    ($self:ident, $s:expr) => {{
        let st: &crate::RocmStorage = as_rocm($s)?;
        crate::device::util::residency_check(concat!(file!(), ":", line!()), st, $self.ordinal)?;
        Ok::<&crate::RocmStorage, crate::Error>(st)
    }};
}

impl RocmDevice {
    /// SPEED-DOT4: Q8_1 KV Dot4 Attention launcher.
    /// Runs Variant 1 (Lane 0 sequential dot4) or Variant 2 (Cooperative warp-distributed dot4).
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_attention_q81(
        &self,
        q: &dyn BackendStorage,
        k_q81: &dyn BackendStorage,
        v_q81: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        out_shape: &Shape,
        cooperative: bool,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        use grim_tensor::dtype::ArithType as AT;
        let check = |s: &dyn BackendStorage, want: AT, what: &str| -> Result<()> {
            let a = as_rocm(s)?;
            if a.dtype.arith != want {
                return Err(Error::Backend(format!(
                    "launch_qkv_attention_q81: {what} must be {want:?}, got {:?}",
                    a.dtype.arith
                )));
            }
            if !a.device_ptr_is_valid() {
                return Err(Error::Backend(format!(
                    "launch_qkv_attention_q81: {what} lacks a valid device pointer"
                )));
            }
            Ok(())
        };
        check(q, AT::F32, "q")?;
        check(k_q81, AT::U8, "k_q81")?;
        check(v_q81, AT::U8, "v_q81")?;

        let dims = out_shape.dims();
        let (seq_len, num_heads, head_dim) = if dims.len() == 3 {
            (dims[0], dims[1], dims[2])
        } else if dims.len() == 2 {
            let hd = 128;
            (dims[0], dims[1] / hd, hd)
        } else {
            return Err(Error::Shape(format!(
                "qkv_attention_q81: out_shape must be [seq, heads, dim], got {dims:?}"
            )));
        };

        let window_lo_i: i32 = match window {
            None => 0,
            Some(w) => {
                let abs_first = cache_offset as usize;
                let win_lo = abs_first.saturating_sub(w.saturating_sub(1));
                i32::try_from(win_lo)
                    .map_err(|_| Error::Backend("window_lo exceeds i32::MAX".into()))?
            }
        };

        let storage = RocmStorage::alloc_gpu(
            &Shape::new(vec![seq_len, num_heads * head_dim]),
            dtype_f32(),
            &self.allocator,
            self.ordinal,
        )?;
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let mut qptr = dev_ptr(as_rocm(q)?)?;
        let mut kptr = dev_ptr(as_rocm(k_q81)?)?;
        let mut vptr = dev_ptr(as_rocm(v_q81)?)?;
        let mut optr = dev_ptr(&storage)?;
        let mut max_ptr: u64 = 0;
        let mut sum_ptr: u64 = 0;
        let mut nh = num_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sl = seq_len as i32;
        let mut ksl = kv_seq_len as i32;
        let mut co = cache_offset as i32;
        let mut isd = 1.0 / (head_dim as f32).sqrt();
        let mut wlo = window_lo_i;

        let q81_wmma_enabled = !matches!(
            std::env::var("GRIM_Q81_PREFILL_WMMA").as_deref(),
            Ok("0" | "false" | "off")
        );
        if q81_wmma_enabled
            && matches!(self.gpu_target.as_str(), "gfx1200" | "gfx1201")
            && seq_len >= 64
            && window.is_none()
            && head_dim > 0
            && head_dim <= 256
            && head_dim % 32 == 0
            && num_kv_heads > 0
            && num_heads % num_kv_heads == 0
        {
            let q_per_kv = num_heads / num_kv_heads;
            let use_q81_v2 = !matches!(
                std::env::var("GRIM_PREFILL_WMMA_Q81_V2").as_deref(),
                Ok("0" | "false" | "off")
            ) && (2..=8).contains(&q_per_kv);
            let sparse_pct: Option<usize> = std::env::var("GRIM_SPARSE_PREFILL_PCT")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&p| p > 0 && p < 100);
            if use_q81_v2 && kv_seq_len >= 1024 {
                if let Some(pct) = sparse_pct {
                    let n_blocks = kv_seq_len.div_ceil(32);
                    let n_q_tiles = seq_len.div_ceil(16);
                    // +64 = the pinned 2048-token recent tail is EXTRA budget
                    // (not traded against scored top-k slots — see the
                    // grim_q81_topk_blocks_bc32 halo/tail contract).
                    let k_keep =
                        ((((n_blocks * pct) / 100).max(20).min(n_blocks)) + 64).min(n_blocks);
                    let k_min = RocmStorage::alloc_gpu(
                        &Shape::new(vec![n_blocks, num_kv_heads, head_dim]),
                        grim_tensor::DType::F32,
                        &self.allocator,
                        self.ordinal,
                    )?;
                    let k_max = RocmStorage::alloc_gpu(
                        &Shape::new(vec![n_blocks, num_kv_heads, head_dim]),
                        grim_tensor::DType::F32,
                        &self.allocator,
                        self.ordinal,
                    )?;
                    let mut kp_arg = kptr;
                    let mut kmin_p = k_min.device_ptr.ok_or_else(|| {
                        Error::Backend("attention_ops: k_min has no device ptr".into())
                    })?;
                    let mut kmax_p = k_max.device_ptr.ok_or_else(|| {
                        Error::Backend("attention_ops: k_max has no device ptr".into())
                    })?;
                    let mut kv_i = kv_seq_len as i32;
                    let mut nkv_i = num_kv_heads as i32;
                    let mut hd_i = head_dim as i32;
                    self.launch_compute_kernel(
                        "grim_q81_k_block_minmax_bc32",
                        crate::HipDim3::new(n_blocks as u32, num_kv_heads as u32, 1),
                        crate::HipDim3::new(head_dim as u32, 1, 1),
                        &mut [
                            arg(&mut kp_arg),
                            arg(&mut kmin_p),
                            arg(&mut kmax_p),
                            arg(&mut kv_i),
                            arg(&mut nkv_i),
                            arg(&mut hd_i),
                        ],
                    )?;
                    let scores_dev = RocmStorage::alloc_gpu(
                        &Shape::new(vec![n_q_tiles, num_kv_heads, n_blocks]),
                        grim_tensor::DType::F32,
                        &self.allocator,
                        self.ordinal,
                    )?;
                    let mut qp_arg = qptr;
                    let mut sc_p = scores_dev.device_ptr.ok_or_else(|| {
                        Error::Backend("attention_ops: scores_dev has no device ptr".into())
                    })?;
                    let mut seq_i = seq_len as i32;
                    let mut nh_i = num_heads as i32;
                    let mut nb_i = n_blocks as i32;
                    self.launch_compute_kernel(
                        "grim_q81_score_qtile_minmax_bc32",
                        crate::HipDim3::new(n_blocks as u32, n_q_tiles as u32, num_kv_heads as u32),
                        crate::HipDim3::new(head_dim as u32, 1, 1),
                        &mut [
                            arg(&mut qp_arg),
                            arg(&mut kmin_p),
                            arg(&mut kmax_p),
                            arg(&mut sc_p),
                            arg(&mut seq_i),
                            arg(&mut nh_i),
                            arg(&mut nkv_i),
                            arg(&mut hd_i),
                            arg(&mut nb_i),
                        ],
                    )?;
                    let blk_dev = RocmStorage::alloc_gpu(
                        &Shape::new(vec![n_q_tiles * num_kv_heads * k_keep * 4]),
                        grim_tensor::DType::U8,
                        &self.allocator,
                        self.ordinal,
                    )?;
                    let mut bp_arg = blk_dev.device_ptr.ok_or_else(|| {
                        Error::Backend("attention_ops: blk_dev has no device ptr".into())
                    })?;
                    let mut off_i = cache_offset as i32;
                    let mut kk_i = k_keep as i32;
                    self.launch_compute_kernel(
                        "grim_q81_topk_blocks_bc32",
                        crate::HipDim3::new(n_q_tiles as u32, num_kv_heads as u32, 1),
                        crate::HipDim3::new(256, 1, 1),
                        &mut [
                            arg(&mut sc_p),
                            arg(&mut bp_arg),
                            arg(&mut nkv_i),
                            arg(&mut nb_i),
                            arg(&mut kv_i),
                            arg(&mut off_i),
                            arg(&mut kk_i),
                        ],
                    )?;
                    let mut vp_arg = vptr;
                    let mut op_arg = optr;
                    let mut inv_f = isd;
                    let stream = self.launch_compute_kernel(
                        "grim_qkv_attention_wmma_q81_v2_sparse",
                        crate::HipDim3::new(n_q_tiles as u32, num_kv_heads as u32, 1),
                        crate::HipDim3::new((q_per_kv * 32) as u32, 1, 1),
                        &mut [
                            arg(&mut qp_arg),
                            arg(&mut kp_arg),
                            arg(&mut vp_arg),
                            arg(&mut bp_arg),
                            arg(&mut op_arg),
                            arg(&mut nh_i),
                            arg(&mut nkv_i),
                            arg(&mut hd_i),
                            arg(&mut seq_i),
                            arg(&mut kv_i),
                            arg(&mut off_i),
                            arg(&mut inv_f),
                            arg(&mut kk_i),
                        ],
                    )?;
                    return Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))));
                }
            }
            let (kname, wmma_grid, wmma_block) = if use_q81_v2 {
                (
                    "grim_qkv_attention_wmma_q81_v2",
                    crate::HipDim3::new(seq_len.div_ceil(16) as u32, num_kv_heads as u32, 1),
                    crate::HipDim3::new((q_per_kv * 32) as u32, 1, 1),
                )
            } else {
                (
                    "grim_qkv_attention_wmma_q81",
                    crate::HipDim3::new(seq_len.div_ceil(64) as u32, num_heads as u32, 1),
                    crate::HipDim3::new(128, 1, 1),
                )
            };
            let stream = self.launch_compute_kernel(
                kname,
                wmma_grid,
                wmma_block,
                &mut [
                    arg(&mut qptr),
                    arg(&mut kptr),
                    arg(&mut vptr),
                    arg(&mut optr),
                    arg(&mut nh),
                    arg(&mut nkv),
                    arg(&mut hd),
                    arg(&mut sl),
                    arg(&mut ksl),
                    arg(&mut co),
                    arg(&mut isd),
                ],
            )?;
            return Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))));
        }

        let q81_gqa_splitk_ok = seq_len >= 1
            // grid.z tiles the query rows in 24-row CTAs (MAX_Q_PER_WAVE=3 slots
            // x 8 waves, blockDim 256 on wave32) and the split-K scratch is
            // pooled per (device, stream) and grown to seq_len * num_heads, so
            // every verify width up to 8 is covered; the graph path already
            // allows 8.
            && seq_len <= 8
            && kv_seq_len >= 64
            && head_dim == 256
            && num_kv_heads > 0
            && num_heads % num_kv_heads == 0
            && (num_heads / num_kv_heads) <= 6
            && window.is_none()
            // The corrected multi-slot path pools its scratch per (device,
            // stream) and cannot allocate during capture: a captured verify
            // window keeps the per-row leg (correct, just not row-sharing).
            && (seq_len == 1 || !self.is_capturing())
            && crate::device::compute::small_m_policy::attn_splitk(
                crate::device::compute::small_m_policy::SplitkArm::Gqa,
            )
            && crate::device::compute::small_m_policy::attn_splitk(
                crate::device::compute::small_m_policy::SplitkArm::Q81,
            );
        if q81_gqa_splitk_ok {
            // m == 1 keeps the established eager kernel; m in 2..=8 uses the
            // corrected multi-slot kernel (CTA-wide j-range union, per-slot
            // causal masking, tile fence) whose every row is bitwise equal to
            // a one-row launch at that row's own KV length.
            let stream = if seq_len == 1 {
                crate::kernels::qkv_attention::launch_qkv_attention_eager_q81_gqa_splitk(
                    self, qptr, kptr, vptr, optr, nh, nkv, hd, sl, ksl, isd,
                )?
            } else {
                self.launch_qkv_attention_q81_gqa_splitk_mrows(
                    qptr, kptr, vptr, optr, nh, nkv, hd, sl, ksl, isd,
                )?
            };
            return Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))));
        }

        let grid = crate::HipDim3::new(seq_len as u32, num_heads as u32, 1);
        let block_dim_x = if matches!(
            self.props.wavefront_size,
            crate::device::handles::WavefrontSize::W32
        ) {
            128
        } else {
            256
        };
        let block = crate::HipDim3::new(block_dim_x, 1, 1);

        let kernel_name = if cooperative {
            "grim_qkv_attention_q81kv_v2_coop"
        } else {
            "grim_qkv_attention_q81kv"
        };

        let stream = self.launch_compute_kernel(
            kernel_name,
            grid,
            block,
            &mut [
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut optr),
                arg(&mut max_ptr),
                arg(&mut sum_ptr),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut hd),
                arg(&mut sl),
                arg(&mut ksl),
                arg(&mut co),
                arg(&mut isd),
                arg(&mut wlo),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// K8V4 attention (Q8_1 K 36 B/32 elems + Q4_1 V 20 B/32 elems).
    /// Supports both dense and `GRIM_SPARSE_PREFILL_PCT` GPU top-k prefill,
    /// plus eager decode (`seq_len <= 2`).
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_attention_k8v4(
        &self,
        q: &dyn BackendStorage,
        k_q81: &dyn BackendStorage,
        v_q41: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.qkv_attention_k8v4_with_v_sink0(
            q,
            k_q81,
            v_q41,
            num_kv_heads,
            kv_seq_len,
            cache_offset,
            out_shape,
            None,
        )
    }

    pub fn qkv_attention_k8v4_with_v_sink0(
        &self,
        q: &dyn BackendStorage,
        k_q81: &dyn BackendStorage,
        v_q41: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        out_shape: &Shape,
        v_sink0: Option<&dyn BackendStorage>,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let mut vsink0_p: u64 = match v_sink0 {
            Some(s) => as_rocm(s)?.device_ptr.unwrap_or(0),
            None => 0,
        };
        let q_s = as_rocm(q)?;
        let k_s = as_rocm(k_q81)?;
        let v_s = as_rocm(v_q41)?;
        let mut qptr = q_s
            .device_ptr
            .ok_or_else(|| Error::Backend("k8v4: q ptr".into()))?;
        let mut kptr = k_s
            .device_ptr
            .ok_or_else(|| Error::Backend("k8v4: k ptr".into()))?;
        let mut vptr = v_s
            .device_ptr
            .ok_or_else(|| Error::Backend("k8v4: v ptr".into()))?;
        let dims = out_shape.dims();
        let (seq_len, num_heads, head_dim) = (dims[0], dims[1], dims[2]);
        let storage = RocmStorage::alloc_gpu(
            &Shape::new(vec![seq_len, num_heads * head_dim]),
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("k8v4: out ptr".into()))?;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let mut nh = num_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sl = seq_len as i32;
        let mut ksl = kv_seq_len as i32;
        let mut co = cache_offset as i32;
        let mut isd = 1.0f32 / (head_dim as f32).sqrt();

        if seq_len >= 16 && matches!(self.gpu_target.as_str(), "gfx1200" | "gfx1201") {
            let q_per_kv = num_heads / num_kv_heads;
            let n_q_tiles = seq_len.div_ceil(16);
            let sparse_pct: Option<usize> = std::env::var("GRIM_SPARSE_PREFILL_PCT")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&p| p > 0 && p < 100);
            let (_keep_alive, mut bp_arg, mut kk_i) = if let (true, Some(pct)) =
                (kv_seq_len >= 1024, sparse_pct)
            {
                let n_blocks = kv_seq_len.div_ceil(32);
                // +64 = pinned recent tail is EXTRA budget (see topk kernel contract).
                let k_keep = ((((n_blocks * pct) / 100).max(20).min(n_blocks)) + 64).min(n_blocks);
                // Fixed-capacity pool sizing across prefill chunks prevents monotonic
                // size-bucket fragmentation (~1.7 GiB saved at 262k).
                let cap_kv = std::env::var("GRIM_KV_CACHE_LEN")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(kv_seq_len)
                    .max(kv_seq_len);
                let cap_blocks = cap_kv.div_ceil(32);
                let cap_keep =
                    ((((cap_blocks * pct) / 100).max(20).min(cap_blocks)) + 64).min(cap_blocks);
                let k_min = RocmStorage::alloc_gpu(
                    &Shape::new(vec![cap_blocks, num_kv_heads, head_dim]),
                    grim_tensor::DType::F32,
                    &self.allocator,
                    self.ordinal,
                )?;
                let k_max = RocmStorage::alloc_gpu(
                    &Shape::new(vec![cap_blocks, num_kv_heads, head_dim]),
                    grim_tensor::DType::F32,
                    &self.allocator,
                    self.ordinal,
                )?;
                let mut kmin_p = k_min.device_ptr.ok_or_else(|| {
                    Error::Backend("attention_ops: k_min has no device ptr".into())
                })?;
                let mut kmax_p = k_max.device_ptr.ok_or_else(|| {
                    Error::Backend("attention_ops: k_max has no device ptr".into())
                })?;
                self.launch_compute_kernel(
                    "grim_q81_k_block_minmax_bc32",
                    crate::HipDim3::new(n_blocks as u32, num_kv_heads as u32, 1),
                    crate::HipDim3::new(head_dim as u32, 1, 1),
                    &mut [
                        arg(&mut kptr),
                        arg(&mut kmin_p),
                        arg(&mut kmax_p),
                        arg(&mut ksl),
                        arg(&mut nkv),
                        arg(&mut hd),
                    ],
                )?;
                let scores_dev = RocmStorage::alloc_gpu(
                    &Shape::new(vec![n_q_tiles, num_kv_heads, cap_blocks]),
                    grim_tensor::DType::F32,
                    &self.allocator,
                    self.ordinal,
                )?;
                let mut sc_p = scores_dev.device_ptr.ok_or_else(|| {
                    Error::Backend("attention_ops: scores_dev has no device ptr".into())
                })?;
                let mut nb_i = n_blocks as i32;
                self.launch_compute_kernel(
                    "grim_q81_score_qtile_minmax_bc32",
                    crate::HipDim3::new(n_blocks as u32, n_q_tiles as u32, num_kv_heads as u32),
                    crate::HipDim3::new(head_dim as u32, 1, 1),
                    &mut [
                        arg(&mut qptr),
                        arg(&mut kmin_p),
                        arg(&mut kmax_p),
                        arg(&mut sc_p),
                        arg(&mut sl),
                        arg(&mut nh),
                        arg(&mut nkv),
                        arg(&mut hd),
                        arg(&mut nb_i),
                    ],
                )?;
                let blk_dev = RocmStorage::alloc_gpu(
                    &Shape::new(vec![n_q_tiles * num_kv_heads * cap_keep * 4]),
                    grim_tensor::DType::U8,
                    &self.allocator,
                    self.ordinal,
                )?;
                let mut bp = blk_dev.device_ptr.ok_or_else(|| {
                    Error::Backend("attention_ops: blk_dev has no device ptr".into())
                })?;
                let mut kk = k_keep as i32;
                self.launch_compute_kernel(
                    "grim_q81_topk_blocks_bc32",
                    crate::HipDim3::new(n_q_tiles as u32, num_kv_heads as u32, 1),
                    crate::HipDim3::new(256, 1, 1),
                    &mut [
                        arg(&mut sc_p),
                        arg(&mut bp),
                        arg(&mut nkv),
                        arg(&mut nb_i),
                        arg(&mut ksl),
                        arg(&mut co),
                        arg(&mut kk),
                    ],
                )?;
                (Some((k_min, k_max, scores_dev, blk_dev)), bp, kk)
            } else {
                (None, 0u64, 0i32)
            };
            let stream = self.launch_compute_kernel(
                "grim_qkv_attention_wmma_k8v4_v2",
                crate::HipDim3::new(n_q_tiles as u32, num_kv_heads as u32, 1),
                crate::HipDim3::new((q_per_kv * 32) as u32, 1, 1),
                &mut [
                    arg(&mut qptr),
                    arg(&mut kptr),
                    arg(&mut vptr),
                    arg(&mut bp_arg),
                    arg(&mut optr),
                    arg(&mut nh),
                    arg(&mut nkv),
                    arg(&mut hd),
                    arg(&mut sl),
                    arg(&mut ksl),
                    arg(&mut co),
                    arg(&mut isd),
                    arg(&mut kk_i),
                    arg(&mut vsink0_p),
                ],
            )?;
            if _keep_alive.is_some() {
                self.synchronize();
            }
            return Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))));
        }

        // Opt-in: run the SAME split-K kernel the decode graph runs, so an
        // eager-vs-graph M-row diff compares one implementation (they differed:
        // decode_v2 here vs gqa_splitk in the graph). The earlier attempt faulted
        // on the peer GPU because it launched under the block's device while the
        // session KV arenas can live on another ordinal - so every arena's
        // ordinal is pinned here first, and ONE guard covers the whole launch
        // group (the launcher's scratch cache is keyed by the device it is given).
        // The split-K scratch is sized for at most 8 query rows
        // (`alloc_h = 8 * num_heads`), so the path is capped there: at a
        // 14-token prefill the partial-slot index ran past the allocation and
        // the kernel faulted on the next agent's VA.
        // The split-K scratch is sized by GRIM_SPLITK_MAX_Q_ROWS (default 8);
        // never launch more rows than it can hold.
        let default_splitk_max: usize = if matches!(
            std::env::var("GRIM_WIDE_SUFFIX_VERIFY").as_deref(),
            Ok("1" | "true" | "on" | "TRUE" | "ON")
        ) {
            if std::env::var("GRIM_TEST_FORCE_SUFFIX_WIDTH").as_deref() == Ok("64") {
                64
            } else {
                32
            }
        } else {
            8
        };
        let splitk_max_rows: usize = std::env::var("GRIM_SPLITK_MAX_Q_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default_splitk_max)
            .max(default_splitk_max);
        if seq_len <= splitk_max_rows
            && matches!(
                std::env::var("GRIM_K8V4_SPLITK_EAGER").as_deref(),
                Ok("1" | "true" | "on")
            )
        {
            let ord = k_s.device_ordinal();
            if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                eprintln!(
                    "[k8v4-eager] ordinals: self={} q={} k={} v={} | ptrs q={:#x} k={:#x} v={:#x} out={:#x} seq_len={seq_len} kv={kv_seq_len} co={cache_offset}",
                    self.ordinal,
                    q_s.device_ordinal(),
                    ord,
                    v_s.device_ordinal(),
                    q_s.device_ptr.unwrap_or(0),
                    k_s.device_ptr.unwrap_or(0),
                    v_s.device_ptr.unwrap_or(0),
                    storage.device_ptr.unwrap_or(0),
                );
            }
            if q_s.device_ordinal() != ord || v_s.device_ordinal() != ord {
                return Err(Error::Backend(format!(
                    "k8v4 eager splitk: arenas disagree on device (q={} k={} v={})",
                    q_s.device_ordinal(),
                    ord,
                    v_s.device_ordinal()
                )));
            }
            let _splitk_guard = crate::device::util::DeviceGuard::set(ord as i32);
            let owner = crate::RocmDevice::shared(ord);
            let out_max = RocmStorage::alloc_gpu(
                &Shape::new(vec![seq_len, num_heads]),
                grim_tensor::DType::F32,
                &owner.allocator,
                ord,
            )?;
            let out_sum = RocmStorage::alloc_gpu(
                &Shape::new(vec![seq_len, num_heads]),
                grim_tensor::DType::F32,
                &owner.allocator,
                ord,
            )?;
            // total_dev is an int* the kernel reads: upload the integer in f32
            // bits into a PERSISTENT per-device scalar cell (D2D-first contract,
            // 2026-12-23). The old spelling paid a per-call `alloc_gpu` plus a
            // blocking 4-byte `hipMemcpy` from a stack local on every eager
            // k8v4 attention call; the cell is allocated once per device and
            // refreshed through the pinned H2D staging path, same semantics.
            let cells = k8v4_total_cell(&owner, ord)?;
            let total_dev = cells
                .get(&ord)
                .ok_or_else(|| Error::Backend("k8v4: total cell missing".into()))?;
            let bits = f32::from_bits(cache_offset);
            total_dev
                .write_host_f32(&[bits])
                .map_err(|e| Error::Backend(format!("k8v4: total upload failed: {e}")))?;
            let stream = crate::kernels::qkv_attention::launch_qkv_attention_dev_batch_k8v4(
                &owner,
                q,
                k_q81,
                v_q41,
                &storage,
                &out_max,
                &out_sum,
                total_dev,
                num_heads as u32,
                num_kv_heads as u32,
                head_dim as u32,
                seq_len as u32,
                seq_len as u32,
                isd,
            )?;
            return Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))));
        }

        let stream = self.launch_compute_kernel(
            "grim_qkv_attention_k8v4_decode_v2",
            crate::HipDim3::new(num_heads as u32, seq_len as u32, 1),
            crate::HipDim3::new(head_dim as u32, 1, 1),
            &mut [
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut optr),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut hd),
                arg(&mut sl),
                arg(&mut ksl),
                arg(&mut co),
                arg(&mut isd),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// K6V4 attention (6-bit K, 28 B/32, + Q4_1 V, 20 B/32). Eager decode only
    /// for now - the graph split-K pair is a later stage, so
    /// `KvArenaFormat::graph_kernel_pair()` stays false for it.
    pub fn qkv_attention_k6v4(
        &self,
        q: &dyn BackendStorage,
        k_arena: &dyn BackendStorage,
        v_arena: &dyn BackendStorage,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let q_s = as_rocm(q)?;
        let k_s = as_rocm(k_arena)?;
        let v_s = as_rocm(v_arena)?;
        let mut qptr = q_s
            .device_ptr
            .ok_or_else(|| Error::Backend("k6v4: q ptr".into()))?;
        let mut kptr = k_s
            .device_ptr
            .ok_or_else(|| Error::Backend("k6v4: k ptr".into()))?;
        let mut vptr = v_s
            .device_ptr
            .ok_or_else(|| Error::Backend("k6v4: v ptr".into()))?;
        let dims = out_shape.dims();
        let (seq_len, num_heads, head_dim) = (dims[0], dims[1], dims[2]);
        let storage = RocmStorage::alloc_gpu(
            &Shape::new(vec![seq_len, num_heads * head_dim]),
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("k6v4: out ptr".into()))?;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let mut nh = num_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sl = seq_len as i32;
        let mut ksl = kv_seq_len as i32;
        let mut co = cache_offset as i32;
        let mut isd = 1.0f32 / (head_dim as f32).sqrt();
        let stream = self.launch_compute_kernel(
            "grim_qkv_attention_k6v4_decode_v2",
            crate::HipDim3::new(num_heads as u32, seq_len as u32, 1),
            crate::HipDim3::new(head_dim as u32, 1, 1),
            &mut [
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut optr),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut hd),
                arg(&mut sl),
                arg(&mut ksl),
                arg(&mut co),
                arg(&mut isd),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Copy `n_rows` f32 `[n_rows, kv_stride]` into an f16 (`U8` byte-backed or `F16`) device KV arena at `dst_row_off`.
    pub fn kv_copy_f32_to_f16_rows(
        &self,
        src: &dyn BackendStorage,
        dst: &dyn BackendStorage,
        dst_row_off: usize,
        n_rows: usize,
        kv_stride: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        let src_s = as_rocm(src)?;
        let dst_s = as_rocm(dst)?;
        let mut sptr = src_s
            .device_ptr
            .ok_or_else(|| Error::Backend("kv_f16_copy: src ptr".into()))?;
        let mut dptr = dst_s
            .device_ptr
            .ok_or_else(|| Error::Backend("kv_f16_copy: dst ptr".into()))?;
        let mut doff = dst_row_off as i64;
        let mut nr = n_rows as i32;
        let mut st = kv_stride as i32;
        let total = n_rows * kv_stride;
        let (grid, block) = linear_launch(total);
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_kv_copy_f32_to_f16_rows",
            grid,
            block,
            &mut [
                arg(&mut sptr),
                arg(&mut dptr),
                arg(&mut doff),
                arg(&mut nr),
                arg(&mut st),
            ],
        )?;
        Ok(Box::new(RocmHandle::new(Some(stream))))
    }

    /// Inkling-2-Mini fused ROCm attention over F16 KV arena (sliding or full)
    /// with optional per-token/head `rel_logits` `[seq, nq, rel_extent]` and `sinks` `[seq, nq]`.
    /// Uses WMMA (`v_wmma_f32_16x16x16_f16_w32_gfx12`) for `seq >= 16` on RDNA4 and
    /// Wave32-shuffled decode for `seq < 16`.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_attention_inkling2_f16(
        &self,
        q: &dyn BackendStorage,
        k_f16: &dyn BackendStorage,
        v_f16: &dyn BackendStorage,
        rel_q: Option<&dyn BackendStorage>,
        rel_proj_t: Option<&dyn BackendStorage>,
        sinks: Option<&dyn BackendStorage>,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        d_rel: usize,
        rel_extent: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let q_s = asr!(self, q)?;
        let k_s = asr!(self, k_f16)?;
        let v_s = asr!(self, v_f16)?;
        let mut qptr = q_s
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_f16: q ptr".into()))?;
        let mut kptr = k_s
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_f16: k ptr".into()))?;
        let mut vptr = v_s
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_f16: v ptr".into()))?;
        let mut rqptr: u64 = match rel_q {
            Some(r) => asr!(self, r)?
                .device_ptr
                .ok_or_else(|| Error::Backend("inkling2_f16: rel_q ptr".into()))?,
            None => 0,
        };
        let mut rpptr: u64 = match rel_proj_t {
            Some(r) => asr!(self, r)?
                .device_ptr
                .ok_or_else(|| Error::Backend("inkling2_f16: rel_proj_t ptr".into()))?,
            None => 0,
        };
        let mut sptr: u64 = match sinks {
            Some(s) => asr!(self, s)?
                .device_ptr
                .ok_or_else(|| Error::Backend("inkling2_f16: sink ptr".into()))?,
            None => 0,
        };
        let dims = out_shape.dims();
        let (seq_len, num_heads, head_dim) = (dims[0], dims[1], dims[2]);
        let storage = RocmStorage::alloc_gpu(
            &Shape::new(vec![seq_len, num_heads * head_dim]),
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_f16: out ptr".into()))?;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let mut nh = num_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sl = seq_len as i32;
        let mut ksl = kv_seq_len as i32;
        let mut co = cache_offset as i32;
        let mut win = window.unwrap_or(0) as i32;
        let mut drel_i = d_rel as i32;
        let mut rext = rel_extent as i32;
        let mut isd = 1.0f32 / (head_dim as f32).sqrt();

        let q_per_kv = num_heads / num_kv_heads;
        if seq_len >= 16
            && matches!(self.gpu_target.as_str(), "gfx1200" | "gfx1201")
            && head_dim % 16 == 0
            && (2..=8).contains(&q_per_kv)
        {
            let stream = self.launch_compute_kernel(
                "grim_qkv_attention_wmma_inkling2_f16",
                crate::HipDim3::new(seq_len.div_ceil(16) as u32, num_kv_heads as u32, 1),
                crate::HipDim3::new((q_per_kv * 32) as u32, 1, 1),
                &mut [
                    arg(&mut qptr),
                    arg(&mut kptr),
                    arg(&mut vptr),
                    arg(&mut rqptr),
                    arg(&mut rpptr),
                    arg(&mut sptr),
                    arg(&mut optr),
                    arg(&mut nh),
                    arg(&mut nkv),
                    arg(&mut hd),
                    arg(&mut sl),
                    arg(&mut ksl),
                    arg(&mut co),
                    arg(&mut win),
                    arg(&mut drel_i),
                    arg(&mut rext),
                    arg(&mut isd),
                ],
            )?;
            return Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))));
        }

        let stream = self.launch_compute_kernel(
            "grim_qkv_attention_inkling2_decode_f16",
            crate::HipDim3::new(num_heads as u32, seq_len as u32, 1),
            crate::HipDim3::new(head_dim as u32, 1, 1),
            &mut [
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut rqptr),
                arg(&mut rpptr),
                arg(&mut sptr),
                arg(&mut optr),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut hd),
                arg(&mut sl),
                arg(&mut ksl),
                arg(&mut co),
                arg(&mut win),
                arg(&mut drel_i),
                arg(&mut rext),
                arg(&mut isd),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Inkling-2-Mini f32 SIMT attention (full-precision KV + f32 math) over a
    /// dense f32 KV arena. Precision path for near-tie pooling models.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_attention_inkling2_f32(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        rel_q: Option<&dyn BackendStorage>,
        rel_proj_t: Option<&dyn BackendStorage>,
        sinks: Option<&dyn BackendStorage>,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        window: Option<usize>,
        d_rel: usize,
        rel_extent: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let q_s = asr!(self, q)?;
        let k_s = asr!(self, k)?;
        let v_s = asr!(self, v)?;
        let mut qptr = q_s
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_f32: q ptr".into()))?;
        let mut kptr = k_s
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_f32: k ptr".into()))?;
        let mut vptr = v_s
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_f32: v ptr".into()))?;
        let mut rqptr: u64 = match rel_q {
            Some(r) => asr!(self, r)?
                .device_ptr
                .ok_or_else(|| Error::Backend("inkling2_f32: rel_q ptr".into()))?,
            None => 0,
        };
        let mut rpptr: u64 = match rel_proj_t {
            Some(r) => asr!(self, r)?
                .device_ptr
                .ok_or_else(|| Error::Backend("inkling2_f32: rel_proj ptr".into()))?,
            None => 0,
        };
        let mut sptr: u64 = match sinks {
            Some(s) => asr!(self, s)?
                .device_ptr
                .ok_or_else(|| Error::Backend("inkling2_f32: sink ptr".into()))?,
            None => 0,
        };
        let dims = out_shape.dims();
        let (seq_len, num_heads, head_dim) = (dims[0], dims[1], dims[2]);
        let storage = RocmStorage::alloc_gpu(
            &Shape::new(vec![seq_len, num_heads * head_dim]),
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_f32: out ptr".into()))?;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let mut nh = num_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sl = seq_len as i32;
        let mut ksl = kv_seq_len as i32;
        let mut co = cache_offset as i32;
        let mut win = window.unwrap_or(0) as i32;
        let mut drel_i = d_rel as i32;
        let mut rext = rel_extent as i32;
        let mut isd = 1.0f32 / (head_dim as f32).sqrt();
        let shared_mem_bytes = kv_seq_len * std::mem::size_of::<f32>();
        let stream = self.launch_compute_kernel_with_solution(
            "grim_inkling2_attn_f32",
            crate::HipDim3::new(seq_len as u32, num_heads as u32, 1),
            crate::HipDim3::new(head_dim as u32, 1, 1),
            &mut [
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut rqptr),
                arg(&mut rpptr),
                arg(&mut sptr),
                arg(&mut optr),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut hd),
                arg(&mut sl),
                arg(&mut ksl),
                arg(&mut co),
                arg(&mut win),
                arg(&mut drel_i),
                arg(&mut rext),
                arg(&mut isd),
            ],
            None,
            shared_mem_bytes,
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Device-length variant of [`Self::qkv_attention_inkling2_f32`] for
    /// decode-graph replay: `kv_seq_len`/`cache_offset` are read from a device
    /// int buffer (`scalars_dev`: [0]=kv_len, [1]=cache_offset) written by an
    /// async H2D outside the capture bracket, so the captured graph needs no
    /// per-step node-param patching. `out_buf` is caller-provided (pool buffer).
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_attention_inkling2_f32_devlen(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        rel_q: Option<&dyn BackendStorage>,
        rel_proj_t: Option<&dyn BackendStorage>,
        sinks: Option<&dyn BackendStorage>,
        scalars_ptr: u64,
        out_buf: &mut dyn BackendStorage,
        num_kv_heads: usize,
        max_kv_len: usize,
        window: Option<usize>,
        d_rel: usize,
        rel_extent: usize,
        out_shape: &Shape,
    ) -> Result<Box<dyn ComputeHandle>> {
        let mut qptr = asr!(self, q)?
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_f32dl: q ptr".into()))?;
        let mut kptr = asr!(self, k)?
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_f32dl: k ptr".into()))?;
        let mut vptr = asr!(self, v)?
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_f32dl: v ptr".into()))?;
        let mut rqptr: u64 = match rel_q {
            Some(r) => asr!(self, r)?
                .device_ptr
                .ok_or_else(|| Error::Backend("inkling2_f32dl: rel_q ptr".into()))?,
            None => 0,
        };
        let mut rpptr: u64 = match rel_proj_t {
            Some(r) => asr!(self, r)?
                .device_ptr
                .ok_or_else(|| Error::Backend("inkling2_f32dl: rel_proj ptr".into()))?,
            None => 0,
        };
        let mut sptr: u64 = match sinks {
            Some(s) => asr!(self, s)?
                .device_ptr
                .ok_or_else(|| Error::Backend("inkling2_f32dl: sink ptr".into()))?,
            None => 0,
        };
        let mut scptr = scalars_ptr;
        let mut optr = asr!(self, out_buf)?
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_f32dl: out ptr".into()))?;
        let dims = out_shape.dims();
        let (seq_len, num_heads, head_dim) = (dims[0], dims[1], dims[2]);
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        // Truth-oracle residency: storages are checked via their recorded
        // ordinal (`asr!`), but `scalars_ptr` carries no storage — HIP's page
        // tables are the only authority. Check every raw arg so a stray
        // cross-device pointer is a named error instead of an async fault.
        for (name, p) in [
            ("q", qptr),
            ("k", kptr),
            ("v", vptr),
            ("rel_q", rqptr),
            ("rel_proj_t", rpptr),
            ("sinks", sptr),
            ("scalars", scptr),
            ("out", optr),
        ] {
            crate::device::util::residency_check_raw_ptr(name, p, self.ordinal as usize)?;
        }
        let mut nh = num_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sl = seq_len as i32;
        let mut win = window.unwrap_or(0) as i32;
        let mut drel_i = d_rel as i32;
        let mut rext = rel_extent as i32;
        let mut isd = 1.0f32 / (head_dim as f32).sqrt();
        let use_wave =
            head_dim == 128 && std::env::var("GRIM_INKLING2_ATTN_WAVE").as_deref() != Ok("0");
        let (sym, shared_mem_bytes) = if use_wave {
            ("grim_inkling2_attn_f32_devlen_wave", 0usize)
        } else {
            (
                "grim_inkling2_attn_f32_devlen",
                max_kv_len * std::mem::size_of::<f32>(),
            )
        };
        let stream = self.launch_compute_kernel_with_solution(
            sym,
            crate::HipDim3::new(seq_len as u32, num_heads as u32, 1),
            crate::HipDim3::new(head_dim as u32, 1, 1),
            &mut [
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut rqptr),
                arg(&mut rpptr),
                arg(&mut sptr),
                arg(&mut scptr),
                arg(&mut optr),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut hd),
                arg(&mut sl),
                arg(&mut win),
                arg(&mut drel_i),
                arg(&mut rext),
                arg(&mut isd),
            ],
            None,
            shared_mem_bytes,
        )?;
        Ok(Box::new(RocmHandle::new(Some(stream))))
    }

    /// Inkling-2-Mini fused ROCm attention over K8V4 (`Q8_1` K + `Q4_1` V) full-attention KV arena
    /// with optional `rel_logits` `[seq, nq, rel_extent]` and `sinks` `[seq, nq]`.
    /// Uses WMMA (`v_wmma_f32_16x16x16_f16_w32_gfx12`, plus optional Quest MinMax sparse prefill)
    /// for `seq >= 16` and Split-KV FlashDecode for `seq < 16`.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_attention_inkling2_k8v4(
        &self,
        q: &dyn BackendStorage,
        k_q81: &dyn BackendStorage,
        v_q41: &dyn BackendStorage,
        rel_q: Option<&dyn BackendStorage>,
        rel_proj_t: Option<&dyn BackendStorage>,
        sinks: Option<&dyn BackendStorage>,
        num_kv_heads: usize,
        kv_seq_len: usize,
        cache_offset: u32,
        d_rel: usize,
        rel_extent: usize,
        out_shape: &Shape,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let q_s = asr!(self, q)?;
        let k_s = asr!(self, k_q81)?;
        let v_s = asr!(self, v_q41)?;
        let mut qptr = q_s
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_k8v4: q ptr".into()))?;
        let mut kptr = k_s
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_k8v4: k ptr".into()))?;
        let mut vptr = v_s
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_k8v4: v ptr".into()))?;
        let mut rqptr: u64 = match rel_q {
            Some(r) => asr!(self, r)?
                .device_ptr
                .ok_or_else(|| Error::Backend("inkling2_k8v4: rel_q ptr".into()))?,
            None => 0,
        };
        let mut rpptr: u64 = match rel_proj_t {
            Some(r) => asr!(self, r)?
                .device_ptr
                .ok_or_else(|| Error::Backend("inkling2_k8v4: rel_proj_t ptr".into()))?,
            None => 0,
        };
        let mut sptr: u64 = match sinks {
            Some(s) => asr!(self, s)?
                .device_ptr
                .ok_or_else(|| Error::Backend("inkling2_k8v4: sink ptr".into()))?,
            None => 0,
        };
        let dims = out_shape.dims();
        let (seq_len, num_heads, head_dim) = (dims[0], dims[1], dims[2]);
        let storage = RocmStorage::alloc_gpu(
            &Shape::new(vec![seq_len, num_heads * head_dim]),
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_k8v4: out ptr".into()))?;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let mut nh = num_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sl = seq_len as i32;
        let mut ksl = kv_seq_len as i32;
        let mut co = cache_offset as i32;
        let mut drel_i = d_rel as i32;
        let mut rext = rel_extent as i32;
        let mut isd = 1.0f32 / (head_dim as f32).sqrt();

        let q_per_kv = num_heads / num_kv_heads;
        if seq_len >= 16
            && matches!(self.gpu_target.as_str(), "gfx1200" | "gfx1201")
            && head_dim % 32 == 0
            && (2..=8).contains(&q_per_kv)
        {
            let n_q_tiles = seq_len.div_ceil(16);
            let sparse_pct: Option<usize> = std::env::var("GRIM_SPARSE_PREFILL_PCT")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&p| p > 0 && p < 100);
            let (_keep_alive, mut bp_arg, mut kk_i) = if let (true, Some(pct)) =
                (kv_seq_len >= 1024, sparse_pct)
            {
                let n_blocks = kv_seq_len.div_ceil(32);
                let k_keep = ((((n_blocks * pct) / 100).max(20).min(n_blocks)) + 64).min(n_blocks);
                let k_min = RocmStorage::alloc_gpu(
                    &Shape::new(vec![n_blocks, num_kv_heads, head_dim]),
                    grim_tensor::DType::F32,
                    &self.allocator,
                    self.ordinal,
                )?;
                let k_max = RocmStorage::alloc_gpu(
                    &Shape::new(vec![n_blocks, num_kv_heads, head_dim]),
                    grim_tensor::DType::F32,
                    &self.allocator,
                    self.ordinal,
                )?;
                let mut kmin_p = k_min.device_ptr.ok_or_else(|| {
                    Error::Backend("attention_ops: k_min has no device ptr".into())
                })?;
                let mut kmax_p = k_max.device_ptr.ok_or_else(|| {
                    Error::Backend("attention_ops: k_max has no device ptr".into())
                })?;
                self.launch_compute_kernel(
                    "grim_q81_k_block_minmax_bc32",
                    crate::HipDim3::new(n_blocks as u32, num_kv_heads as u32, 1),
                    crate::HipDim3::new(head_dim as u32, 1, 1),
                    &mut [
                        arg(&mut kptr),
                        arg(&mut kmin_p),
                        arg(&mut kmax_p),
                        arg(&mut ksl),
                        arg(&mut nkv),
                        arg(&mut hd),
                    ],
                )?;
                let scores_dev = RocmStorage::alloc_gpu(
                    &Shape::new(vec![n_q_tiles, num_kv_heads, n_blocks]),
                    grim_tensor::DType::F32,
                    &self.allocator,
                    self.ordinal,
                )?;
                let mut sc_p = scores_dev.device_ptr.ok_or_else(|| {
                    Error::Backend("attention_ops: scores_dev has no device ptr".into())
                })?;
                let mut nb_i = n_blocks as i32;
                self.launch_compute_kernel(
                    "grim_q81_score_qtile_minmax_bc32",
                    crate::HipDim3::new(n_blocks as u32, n_q_tiles as u32, num_kv_heads as u32),
                    crate::HipDim3::new(head_dim as u32, 1, 1),
                    &mut [
                        arg(&mut qptr),
                        arg(&mut kmin_p),
                        arg(&mut kmax_p),
                        arg(&mut sc_p),
                        arg(&mut sl),
                        arg(&mut nh),
                        arg(&mut nkv),
                        arg(&mut hd),
                        arg(&mut nb_i),
                    ],
                )?;
                let blk_dev = RocmStorage::alloc_gpu(
                    &Shape::new(vec![n_q_tiles * num_kv_heads * k_keep * 4]),
                    grim_tensor::DType::U8,
                    &self.allocator,
                    self.ordinal,
                )?;
                let mut bp = blk_dev.device_ptr.ok_or_else(|| {
                    Error::Backend("attention_ops: blk_dev has no device ptr".into())
                })?;
                let mut kk = k_keep as i32;
                self.launch_compute_kernel(
                    "grim_q81_topk_blocks_bc32",
                    crate::HipDim3::new(n_q_tiles as u32, num_kv_heads as u32, 1),
                    crate::HipDim3::new(256, 1, 1),
                    &mut [
                        arg(&mut sc_p),
                        arg(&mut bp),
                        arg(&mut nkv),
                        arg(&mut nb_i),
                        arg(&mut ksl),
                        arg(&mut co),
                        arg(&mut kk),
                    ],
                )?;
                // Sync and drop k_min/k_max/scores_dev before launching WMMA attention so
                // transient sparse-scoring VRAM is freed immediately at 512k/1M.
                self.synchronize();
                drop(scores_dev);
                drop(k_max);
                drop(k_min);
                (Some(blk_dev), bp, kk)
            } else {
                (None, 0u64, 0i32)
            };
            let stream = self.launch_compute_kernel(
                "grim_qkv_attention_wmma_inkling2_k8v4",
                crate::HipDim3::new(n_q_tiles as u32, num_kv_heads as u32, 1),
                crate::HipDim3::new((q_per_kv * 32) as u32, 1, 1),
                &mut [
                    arg(&mut qptr),
                    arg(&mut kptr),
                    arg(&mut vptr),
                    arg(&mut bp_arg),
                    arg(&mut rqptr),
                    arg(&mut rpptr),
                    arg(&mut sptr),
                    arg(&mut optr),
                    arg(&mut nh),
                    arg(&mut nkv),
                    arg(&mut hd),
                    arg(&mut sl),
                    arg(&mut ksl),
                    arg(&mut co),
                    arg(&mut drel_i),
                    arg(&mut rext),
                    arg(&mut isd),
                    arg(&mut kk_i),
                ],
            )?;
            if _keep_alive.is_some() {
                self.synchronize();
            }
            return Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))));
        }

        // Split-KV FlashDecode for seq_len < 16
        let num_splits: usize = if kv_seq_len >= 4096 {
            16
        } else if kv_seq_len >= 1024 {
            8
        } else if kv_seq_len >= 256 {
            4
        } else {
            1
        };
        let mut ns_i = num_splits as i32;
        // Opt-in packed-int8 Q*K (v_dot4_i32_iu8) variant of the split-K decode
        // kernel. Same contract and output layout; A/B against the scalar arm.
        let dot4 = matches!(
            std::env::var("GRIM_INKLING2_K8V4_DOT4").as_deref(),
            Ok("1" | "true" | "on")
        );
        let sk_kernel = if dot4 {
            "grim_qkv_attention_inkling2_splitk_k8v4_dot4"
        } else {
            "grim_qkv_attention_inkling2_splitk_k8v4"
        };
        // The dot4 kernel runs (head_dim/128) waves of 32 lanes (4 elems/lane);
        // the scalar kernel runs head_dim threads (1 elem/thread).
        let sk_block = if dot4 {
            (head_dim.div_ceil(128) * 32) as u32
        } else {
            head_dim as u32
        };
        if num_splits == 1 {
            let mut partial_ptr: u64 = 0;
            let mut sc_arg: u64 = 0; // eager: host kv_len/cache_offset baked in
            let stream = self.launch_compute_kernel(
                sk_kernel,
                crate::HipDim3::new(num_heads as u32, 1, seq_len as u32),
                crate::HipDim3::new(sk_block, 1, 1),
                &mut [
                    arg(&mut qptr),
                    arg(&mut kptr),
                    arg(&mut vptr),
                    arg(&mut rqptr),
                    arg(&mut rpptr),
                    arg(&mut sptr),
                    arg(&mut optr),
                    arg(&mut partial_ptr),
                    arg(&mut nh),
                    arg(&mut nkv),
                    arg(&mut hd),
                    arg(&mut sl),
                    arg(&mut ksl),
                    arg(&mut co),
                    arg(&mut drel_i),
                    arg(&mut rext),
                    arg(&mut isd),
                    arg(&mut ns_i),
                    arg(&mut sc_arg),
                ],
            )?;
            return Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))));
        }

        let partial = RocmStorage::alloc_gpu(
            &Shape::new(vec![seq_len, num_heads, num_splits, head_dim + 2]),
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut partial_ptr = partial
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_k8v4: partial ptr".into()))?;
        let mut sc_arg: u64 = 0; // eager: host kv_len/cache_offset baked in
        self.launch_compute_kernel(
            sk_kernel,
            crate::HipDim3::new(num_heads as u32, num_splits as u32, seq_len as u32),
            crate::HipDim3::new(sk_block, 1, 1),
            &mut [
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut rqptr),
                arg(&mut rpptr),
                arg(&mut sptr),
                arg(&mut optr),
                arg(&mut partial_ptr),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut hd),
                arg(&mut sl),
                arg(&mut ksl),
                arg(&mut co),
                arg(&mut drel_i),
                arg(&mut rext),
                arg(&mut isd),
                arg(&mut ns_i),
                arg(&mut sc_arg),
            ],
        )?;
        let stream = self.launch_compute_kernel(
            "grim_qkv_attention_inkling2_splitk_reduce",
            crate::HipDim3::new(num_heads as u32, seq_len as u32, 1),
            crate::HipDim3::new(head_dim as u32, 1, 1),
            &mut [
                arg(&mut partial_ptr),
                arg(&mut sptr),
                arg(&mut optr),
                arg(&mut nh),
                arg(&mut hd),
                arg(&mut sl),
                arg(&mut ns_i),
            ],
        )?;
        self.synchronize();
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Device-length variant of the K8V4 split-K decode attention for graph
    /// replay: `kv_len`/`cache_offset` come from a device int buffer
    /// (`scalars[0]`/`scalars[1]`) instead of host args, so the captured graph
    /// needs no per-step node-param patching. Runs the SAME split-K kernel as
    /// the eager path, so capture and eager are bitwise by construction.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_attention_inkling2_k8v4_devlen(
        &self,
        q: &dyn BackendStorage,
        k: &dyn BackendStorage,
        v: &dyn BackendStorage,
        rel_q: Option<&dyn BackendStorage>,
        rel_proj_t: Option<&dyn BackendStorage>,
        sinks: Option<&dyn BackendStorage>,
        scalars_ptr: u64,
        out_buf: &mut dyn BackendStorage,
        num_kv_heads: usize,
        max_kv_len: usize,
        d_rel: usize,
        rel_extent: usize,
        out_shape: &Shape,
    ) -> Result<Box<dyn ComputeHandle>> {
        let q_s = as_rocm(q)?;
        let k_s = as_rocm(k)?;
        let v_s = as_rocm(v)?;
        let mut qptr = q_s
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_k8v4dl: q ptr".into()))?;
        let mut kptr = k_s
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_k8v4dl: k ptr".into()))?;
        let mut vptr = v_s
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_k8v4dl: v ptr".into()))?;
        let mut rqptr: u64 = match rel_q {
            Some(r) => as_rocm(r)?
                .device_ptr
                .ok_or_else(|| Error::Backend("inkling2_k8v4dl: rel_q ptr".into()))?,
            None => 0,
        };
        let mut rpptr: u64 = match rel_proj_t {
            Some(r) => as_rocm(r)?
                .device_ptr
                .ok_or_else(|| Error::Backend("inkling2_k8v4dl: rel_proj ptr".into()))?,
            None => 0,
        };
        let mut sptr: u64 = match sinks {
            Some(s) => as_rocm(s)?
                .device_ptr
                .ok_or_else(|| Error::Backend("inkling2_k8v4dl: sink ptr".into()))?,
            None => 0,
        };
        let mut scptr = scalars_ptr;
        let mut optr = as_rocm(out_buf)?
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_k8v4dl: out ptr".into()))?;
        let dims = out_shape.dims();
        let (seq_len, num_heads, head_dim) = (dims[0], dims[1], dims[2]);
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let mut nh = num_heads as i32;
        let mut nkv = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sl = seq_len as i32;
        let mut drel_i = d_rel as i32;
        let mut rext = rel_extent as i32;
        let mut isd = 1.0f32 / (head_dim as f32).sqrt();
        // Split count from the arena cap (kv-independent partial buffer size).
        let num_splits: usize = if let Some(v) = std::env::var("GRIM_INKLING2_K8V4_SPLITS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1 && n <= 256)
        {
            v
        } else if max_kv_len >= 4096 {
            64
        } else if max_kv_len >= 1024 {
            16
        } else if max_kv_len >= 256 {
            4
        } else {
            1
        };
        let mut ns_i = num_splits as i32;
        let mut ksl_zero = 0i32;
        let mut co_zero = 0i32;

        if num_splits == 1 {
            let mut partial_ptr: u64 = 0;
            self.launch_compute_kernel(
                "grim_qkv_attention_inkling2_splitk_k8v4",
                crate::HipDim3::new(num_heads as u32, 1, seq_len as u32),
                crate::HipDim3::new(head_dim as u32, 1, 1),
                &mut [
                    arg(&mut qptr),
                    arg(&mut kptr),
                    arg(&mut vptr),
                    arg(&mut rqptr),
                    arg(&mut rpptr),
                    arg(&mut sptr),
                    arg(&mut optr),
                    arg(&mut partial_ptr),
                    arg(&mut nh),
                    arg(&mut nkv),
                    arg(&mut hd),
                    arg(&mut sl),
                    arg(&mut ksl_zero),
                    arg(&mut co_zero),
                    arg(&mut drel_i),
                    arg(&mut rext),
                    arg(&mut isd),
                    arg(&mut ns_i),
                    arg(&mut scptr),
                ],
            )?;
            return Ok(Box::new(RocmHandle::new(None)));
        }

        let partial = RocmStorage::alloc_gpu(
            &Shape::new(vec![seq_len, num_heads, num_splits, head_dim + 2]),
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut partial_ptr = partial
            .device_ptr
            .ok_or_else(|| Error::Backend("inkling2_k8v4dl: partial ptr".into()))?;
        self.launch_compute_kernel(
            "grim_qkv_attention_inkling2_splitk_k8v4",
            crate::HipDim3::new(num_heads as u32, num_splits as u32, seq_len as u32),
            crate::HipDim3::new(head_dim as u32, 1, 1),
            &mut [
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut rqptr),
                arg(&mut rpptr),
                arg(&mut sptr),
                arg(&mut optr),
                arg(&mut partial_ptr),
                arg(&mut nh),
                arg(&mut nkv),
                arg(&mut hd),
                arg(&mut sl),
                arg(&mut ksl_zero),
                arg(&mut co_zero),
                arg(&mut drel_i),
                arg(&mut rext),
                arg(&mut isd),
                arg(&mut ns_i),
                arg(&mut scptr),
            ],
        )?;
        self.launch_compute_kernel(
            "grim_qkv_attention_inkling2_splitk_reduce",
            crate::HipDim3::new(num_heads as u32, seq_len as u32, 1),
            crate::HipDim3::new(head_dim as u32, 1, 1),
            &mut [
                arg(&mut partial_ptr),
                arg(&mut sptr),
                arg(&mut optr),
                arg(&mut nh),
                arg(&mut hd),
                arg(&mut sl),
                arg(&mut ns_i),
            ],
        )?;
        Ok(Box::new(RocmHandle::new(None)))
    }

    /// In-place per-(token, head) scaled + optional log-pos-scaled L2 clip on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_l2_clip_inplace(
        &self,
        data: &dyn BackendStorage,
        scale: Option<&dyn BackendStorage>,
        pos_scale: Option<&dyn BackendStorage>,
        threshold: f32,
        seq_len: usize,
        num_heads: usize,
        dim: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        let d_s = asr!(self, data)?;
        let mut dptr = d_s
            .device_ptr
            .ok_or_else(|| Error::Backend("l2_clip: data ptr".into()))?;
        let mut scptr: u64 = match scale {
            Some(s) => asr!(self, s)?
                .device_ptr
                .ok_or_else(|| Error::Backend("l2_clip: scale ptr".into()))?,
            None => 0,
        };
        let mut psptr: u64 = match pos_scale {
            Some(p) => asr!(self, p)?
                .device_ptr
                .ok_or_else(|| Error::Backend("l2_clip: pos_scale ptr".into()))?,
            None => 0,
        };
        crate::device::compute::kernel_infra::trace_capture_state(
            "l2_clip: after arg resolution",
            self.active_stream(),
        );
        let mut thr = threshold;
        let mut sl = seq_len as i32;
        let mut nh = num_heads as i32;
        let mut dm = dim as i32;
        let block_x = dim.next_power_of_two().min(128).max(32) as u32;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        crate::device::compute::kernel_infra::trace_capture_state(
            "l2_clip: before launch",
            self.active_stream(),
        );
        let stream = self.launch_compute_kernel(
            "grim_inkling2_l2_clip",
            crate::HipDim3::new((seq_len * num_heads) as u32, 1, 1),
            crate::HipDim3::new(block_x, 1, 1),
            &mut [
                arg(&mut dptr),
                arg(&mut scptr),
                arg(&mut psptr),
                arg(&mut thr),
                arg(&mut sl),
                arg(&mut nh),
                arg(&mut dm),
            ],
        )?;
        Ok(Box::new(RocmHandle::new(Some(stream))))
    }

    /// Compute Inkling-2 log-position scaling vector `[seq_len]` on device from
    /// the graph scalars buffer (`scalars[1] == cache_offset`) so captured
    /// decode-graph replays match eager `pos_scale` bit-for-bit.
    pub fn inkling2_pos_scale_from_scalars(
        &self,
        scalars_ptr: u64,
        seq_len: usize,
        alpha: f32,
        n_floor: f32,
    ) -> Result<Box<dyn BackendStorage>> {
        use grim_tensor::CoreTensorOps;
        let out_buf = self.zeros(&Shape::new(vec![seq_len]), DType::F32)?;
        let out_s = asr!(self, out_buf.as_ref())?;
        let mut sptr = scalars_ptr;
        let mut optr = out_s
            .device_ptr
            .ok_or_else(|| Error::Backend("pos_scale: out ptr".into()))?;
        let mut sl = seq_len as i32;
        let mut a = alpha;
        let mut nf = n_floor;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let _stream = self.launch_compute_kernel(
            "grim_inkling2_pos_scale",
            crate::HipDim3::new(seq_len.div_ceil(32) as u32, 1, 1),
            crate::HipDim3::new(32, 1, 1),
            &mut [
                arg(&mut sptr),
                arg(&mut optr),
                arg(&mut sl),
                arg(&mut a),
                arg(&mut nf),
            ],
        )?;
        Ok(out_buf)
    }

    /// Derive a 2-int `[kv_len, cache_offset]` device scalars buffer for row
    /// `row_off` inside a row-exact `seq > 1` capture loop:
    /// `out = [base[1] + row_off + 1, base[1] + row_off]`.
    pub fn inkling2_offset_scalars(
        &self,
        base_scalars_ptr: u64,
        row_off: usize,
    ) -> Result<(Box<dyn BackendStorage>, u64)> {
        use grim_tensor::CoreTensorOps;
        let out_buf = self.zeros(&Shape::new(vec![3]), DType::F32)?;
        let out_s = asr!(self, out_buf.as_ref())?;
        let mut bptr = base_scalars_ptr;
        let mut optr = out_s
            .device_ptr
            .ok_or_else(|| Error::Backend("offset_scalars: out ptr".into()))?;
        let mut ro = row_off as i32;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let _stream = self.launch_compute_kernel(
            "grim_inkling2_offset_scalars",
            crate::HipDim3::new(1, 1, 1),
            crate::HipDim3::new(1, 1, 1),
            &mut [arg(&mut bptr), arg(&mut optr), arg(&mut ro)],
        )?;
        Ok((out_buf, optr))
    }

    /// In-place `attn[i] *= sigmoid(gate[i])` on GPU.
    pub fn inkling2_gated_sigmoid_mul_inplace(
        &self,
        attn: &dyn BackendStorage,
        gate: &dyn BackendStorage,
        n_elems: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        let a_s = asr!(self, attn)?;
        let g_s = asr!(self, gate)?;
        let mut aptr = a_s
            .device_ptr
            .ok_or_else(|| Error::Backend("gated_mul: attn ptr".into()))?;
        let mut gptr = g_s
            .device_ptr
            .ok_or_else(|| Error::Backend("gated_mul: gate ptr".into()))?;
        let mut ne = n_elems as i64;
        let (grid, block) = linear_launch(n_elems);
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_inkling2_gated_sigmoid_mul",
            grid,
            block,
            &mut [arg(&mut aptr), arg(&mut gptr), arg(&mut ne)],
        )?;
        Ok(Box::new(RocmHandle::new(Some(stream))))
    }

    /// Softcapped SwiGLU on GPU: `gu [m, 2*inter]` -> `out_h [m, inter]`.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_moe_swiglu_softcap(
        &self,
        gu: &dyn BackendStorage,
        m: usize,
        inter: usize,
        s13: f32,
        gate_cap: f32,
        up_cap: f32,
        interleaved: bool,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let gu_s = asr!(self, gu)?;
        let mut guptr = gu_s
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_swiglu: gu ptr".into()))?;
        let out_shape = Shape::new(vec![m, inter]);
        let storage = RocmStorage::alloc_gpu(
            &out_shape,
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_swiglu: out ptr".into()))?;
        let mut mm = m as i32;
        let mut ii = inter as i32;
        let mut s13_f = s13;
        let mut gc = gate_cap;
        let mut uc = up_cap;
        let mut il = if interleaved { 1i32 } else { 0i32 };
        let (grid, block) = linear_launch(m * inter);
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        moe_arm::note_arm(
            moe_arm::Launcher::Inkling2MoeSwigluSoftcap,
            moe_arm::Arm::Inkling2MoeHelper,
            moe_arm::fmt::F32,
            m,
        );
        let stream = self.launch_compute_kernel(
            "grim_inkling2_moe_swiglu_softcap",
            grid,
            block,
            &mut [
                arg(&mut guptr),
                arg(&mut optr),
                arg(&mut mm),
                arg(&mut ii),
                arg(&mut s13_f),
                arg(&mut gc),
                arg(&mut uc),
                arg(&mut il),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Slice `[seq, full_vocab]` -> `[seq, unpadded_vocab]` and apply logit softcap on GPU.
    pub fn inkling2_logit_softcap(
        &self,
        logits: &dyn BackendStorage,
        seq: usize,
        full_vocab: usize,
        unpadded_vocab: usize,
        cap: f32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let l_s = asr!(self, logits)?;
        let mut lptr = l_s
            .device_ptr
            .ok_or_else(|| Error::Backend("logit_softcap: logits ptr".into()))?;
        let out_shape = Shape::new(vec![seq, unpadded_vocab]);
        let storage = RocmStorage::alloc_gpu(
            &out_shape,
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("logit_softcap: out ptr".into()))?;
        let mut sl = seq as i32;
        let mut fv = full_vocab as i32;
        let mut uv = unpadded_vocab as i32;
        let mut c = cap;
        let (grid, block) = linear_launch(seq * unpadded_vocab);
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_inkling2_logit_softcap",
            grid,
            block,
            &mut [
                arg(&mut lptr),
                arg(&mut optr),
                arg(&mut sl),
                arg(&mut fv),
                arg(&mut uv),
                arg(&mut c),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Project `rel [rows, d_rel]` × `proj [d_rel, rel_extent]` -> `[rows, rel_extent]` on GPU.
    pub fn inkling2_rel_proj(
        &self,
        rel: &dyn BackendStorage,
        proj: &dyn BackendStorage,
        rows: usize,
        d_rel: usize,
        rel_extent: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let r_s = asr!(self, rel)?;
        let p_s = asr!(self, proj)?;
        let mut rptr = r_s
            .device_ptr
            .ok_or_else(|| Error::Backend("rel_proj: rel ptr".into()))?;
        let mut pptr = p_s
            .device_ptr
            .ok_or_else(|| Error::Backend("rel_proj: proj ptr".into()))?;
        let out_shape = Shape::new(vec![rows, rel_extent]);
        let storage = RocmStorage::alloc_gpu(
            &out_shape,
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("rel_proj: out ptr".into()))?;
        let mut rr = rows as i32;
        let mut dr = d_rel as i32;
        let mut re = rel_extent as i32;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = if d_rel >= 64 {
            self.launch_compute_kernel(
                "grim_inkling2_rel_proj_reduce",
                crate::HipDim3::new(rel_extent as u32, rows as u32, 1),
                crate::HipDim3::new(128, 1, 1),
                &mut [
                    arg(&mut rptr),
                    arg(&mut pptr),
                    arg(&mut optr),
                    arg(&mut rr),
                    arg(&mut dr),
                    arg(&mut re),
                ],
            )?
        } else {
            let (grid, block) = linear_launch(rows * rel_extent);
            self.launch_compute_kernel(
                "grim_inkling2_rel_proj",
                grid,
                block,
                &mut [
                    arg(&mut rptr),
                    arg(&mut pptr),
                    arg(&mut optr),
                    arg(&mut rr),
                    arg(&mut dr),
                    arg(&mut re),
                ],
            )?
        };
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Gather `x_all [seq, hidden]` -> `x_out [m, hidden]` on GPU using `tok_ids[offset..offset+m]`.
    pub fn inkling2_moe_gather(
        &self,
        x_all: &dyn BackendStorage,
        tok_ids: &dyn BackendStorage,
        offset: usize,
        m: usize,
        hidden: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_s = asr!(self, x_all)?;
        let t_s = asr!(self, tok_ids)?;
        let mut xptr = x_s
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_gather: x_all ptr".into()))?;
        let mut tptr = t_s
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_gather: tok_ids ptr".into()))?;
        let out_shape = Shape::new(vec![m, hidden]);
        let storage = RocmStorage::alloc_gpu(
            &out_shape,
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_gather: out ptr".into()))?;
        let mut off_i = offset as i32;
        let mut m_i = m as i32;
        let mut h_i = hidden as i32;
        let (grid, block) = linear_launch(m * hidden);
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        moe_arm::note_arm(
            moe_arm::Launcher::Inkling2MoeGather,
            moe_arm::Arm::Inkling2MoeHelper,
            moe_arm::fmt::F32,
            m,
        );
        let stream = self.launch_compute_kernel(
            "grim_inkling2_moe_gather",
            grid,
            block,
            &mut [
                arg(&mut xptr),
                arg(&mut tptr),
                arg(&mut optr),
                arg(&mut off_i),
                arg(&mut m_i),
                arg(&mut h_i),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Weighted scatter-add `y_in [m, hidden]` -> `out_acc [seq, hidden]` on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_moe_scatter_add_inplace(
        &self,
        y_in: &dyn BackendStorage,
        tok_ids: &dyn BackendStorage,
        weights: &dyn BackendStorage,
        out_acc: &dyn BackendStorage,
        offset: usize,
        m: usize,
        hidden: usize,
        s2: f32,
    ) -> Result<Box<dyn ComputeHandle>> {
        let y_s = asr!(self, y_in)?;
        let t_s = asr!(self, tok_ids)?;
        let w_s = asr!(self, weights)?;
        let o_s = asr!(self, out_acc)?;
        let mut yptr = y_s
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_scatter: y ptr".into()))?;
        let mut tptr = t_s
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_scatter: tok_ids ptr".into()))?;
        let mut wptr = w_s
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_scatter: weights ptr".into()))?;
        let mut optr = o_s
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_scatter: out ptr".into()))?;
        let mut off_i = offset as i32;
        let mut m_i = m as i32;
        let mut h_i = hidden as i32;
        let mut s2_f = s2;
        let (grid, block) = linear_launch(m * hidden);
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        moe_arm::note_arm(
            moe_arm::Launcher::Inkling2MoeScatterAdd,
            moe_arm::Arm::Inkling2MoeHelper,
            moe_arm::fmt::F32,
            m,
        );
        let stream = self.launch_compute_kernel(
            "grim_inkling2_moe_scatter_add",
            grid,
            block,
            &mut [
                arg(&mut yptr),
                arg(&mut tptr),
                arg(&mut wptr),
                arg(&mut optr),
                arg(&mut off_i),
                arg(&mut m_i),
                arg(&mut h_i),
                arg(&mut s2_f),
            ],
        )?;
        Ok(Box::new(RocmHandle::new(Some(stream))))
    }

    /// Sigmoid top-k router on GPU: `logits [seq, n_exp]` (+ optional `bias [n_exp]`) ->
    /// `(out_ids [seq, k_top] U32, out_weights [seq, k_top] F32)`.
    pub fn inkling2_sigmoid_topk_router(
        &self,
        logits: &dyn BackendStorage,
        bias: Option<&dyn BackendStorage>,
        seq: usize,
        n_exp: usize,
        k_top: usize,
        route_scale: f32,
    ) -> Result<(
        Box<dyn BackendStorage>,
        Box<dyn BackendStorage>,
        Box<dyn ComputeHandle>,
    )> {
        let l_s = asr!(self, logits)?;
        let mut lptr = l_s
            .device_ptr
            .ok_or_else(|| Error::Backend("router: logits ptr".into()))?;
        let mut bptr: u64 = match bias {
            Some(b) => asr!(self, b)?
                .device_ptr
                .ok_or_else(|| Error::Backend("router: bias ptr".into()))?,
            None => 0,
        };
        let ids_st = RocmStorage::alloc_gpu(
            &Shape::new(vec![seq, k_top]),
            grim_tensor::DType::U32,
            &self.allocator,
            self.ordinal,
        )?;
        let wts_st = RocmStorage::alloc_gpu(
            &Shape::new(vec![seq, k_top]),
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut iptr = ids_st
            .device_ptr
            .ok_or_else(|| Error::Backend("router: ids ptr".into()))?;
        let mut wptr = wts_st
            .device_ptr
            .ok_or_else(|| Error::Backend("router: wts ptr".into()))?;
        let mut seq_i = seq as i32;
        let mut ne_i = n_exp as i32;
        let mut kt_i = k_top as i32;
        let mut rs_f = route_scale;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_inkling2_sigmoid_topk_router",
            crate::HipDim3::new(seq as u32, 1, 1),
            crate::HipDim3::new(32, 1, 1),
            &mut [
                arg(&mut lptr),
                arg(&mut bptr),
                arg(&mut iptr),
                arg(&mut wptr),
                arg(&mut seq_i),
                arg(&mut ne_i),
                arg(&mut kt_i),
                arg(&mut rs_f),
            ],
        )?;
        Ok((
            Box::new(ids_st),
            Box::new(wts_st),
            Box::new(RocmHandle::new(Some(stream))),
        ))
    }

    /// Grouped MoE `IQ4_NL x Q8_1` GEMV for single-token decode (`seq == 1`, zero host sync).
    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_dot4_iq4nl_q81_moe_grouped(
        &self,
        a_q81: &dyn BackendStorage,
        b_bank: &dyn BackendStorage,
        expert_ids: &dyn BackendStorage,
        expert_weights: &dyn BackendStorage,
        expert_map: &dyn BackendStorage,
        out_buf: &dyn BackendStorage,
        k_top: usize,
        n: usize,
        k: usize,
        input_per_expert: bool,
        scatter_add: bool,
        s2: f32,
    ) -> Result<Box<dyn ComputeHandle>> {
        let mut aptr = asr!(self, a_q81)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_iq4nl: a ptr".into()))?;
        let mut bptr = asr!(self, b_bank)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_iq4nl: b ptr".into()))?;
        let mut iptr = asr!(self, expert_ids)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_iq4nl: ids ptr".into()))?;
        let mut wptr = asr!(self, expert_weights)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_iq4nl: wts ptr".into()))?;
        let mut mptr = asr!(self, expert_map)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_iq4nl: map ptr".into()))?;
        let mut optr = asr!(self, out_buf)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_iq4nl: out ptr".into()))?;
        let mut kt_i = k_top as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut ipe_i = if input_per_expert { 1i32 } else { 0i32 };
        let mut sa_i = if scatter_add { 1i32 } else { 0i32 };
        let mut s2_f = s2;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_dot4_iq4nl_q81_moe_grouped",
            crate::HipDim3::new(n.div_ceil(4) as u32, k_top as u32, 1),
            crate::HipDim3::new(32, 1, 1),
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut iptr),
                arg(&mut wptr),
                arg(&mut mptr),
                arg(&mut optr),
                arg(&mut kt_i),
                arg(&mut n_i),
                arg(&mut k_i),
                arg(&mut ipe_i),
                arg(&mut sa_i),
                arg(&mut s2_f),
            ],
        )?;
        Ok(Box::new(RocmHandle::new(Some(stream))))
    }

    /// Fused SwiGLU+softcap -> Q8_1 quantization (`grim_inkling2_moe_swiglu_softcap_q8_1`).
    pub fn inkling2_moe_swiglu_softcap_q8_1(
        &self,
        gu: &dyn BackendStorage,
        m: usize,
        inter: usize,
        s13: f32,
        gate_cap: f32,
        up_cap: f32,
        interleaved: bool,
    ) -> Result<Box<dyn BackendStorage>> {
        let mut gptr = asr!(self, gu)?
            .device_ptr
            .ok_or_else(|| Error::Backend("swiglu_q81: gu ptr".into()))?;
        let n_blks = inter / 32;
        let q81_bytes = m * n_blks * 36;
        let out_st = RocmStorage::alloc_gpu(
            &Shape::new(vec![q81_bytes]),
            grim_tensor::dtype::DType::U8,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = out_st
            .device_ptr
            .ok_or_else(|| Error::Backend("swiglu_q81: out ptr".into()))?;
        let mut m_i = m as i32;
        let mut inter_i = inter as i32;
        let mut s13_f = s13;
        let mut gc_f = gate_cap;
        let mut uc_f = up_cap;
        let mut il_i = if interleaved { 1i32 } else { 0i32 };
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        moe_arm::note_arm(
            moe_arm::Launcher::Inkling2MoeSwigluSoftcapQ81,
            moe_arm::Arm::Inkling2MoeHelper,
            moe_arm::fmt::F32,
            m,
        );
        let swiglu_sym = if crate::kernels::ghost_crow::moe_ghost_crow_enabled() {
            "grim_ghost_crow_moe_swiglu_softcap_q8_1"
        } else {
            "grim_inkling2_moe_swiglu_softcap_q8_1"
        };
        self.launch_compute_kernel(
            swiglu_sym,
            crate::HipDim3::new(n_blks as u32, m as u32, 1),
            crate::HipDim3::new(32, 1, 1),
            &mut [
                arg(&mut gptr),
                arg(&mut optr),
                arg(&mut m_i),
                arg(&mut inter_i),
                arg(&mut s13_f),
                arg(&mut gc_f),
                arg(&mut uc_f),
                arg(&mut il_i),
            ],
        )?;
        Ok(Box::new(out_st))
    }

    /// Unified grouped MoE GEMV launcher for any dot4 quant kernel
    /// (`grim_dot4_{iq4nl,q80,q3k,q4k,q5k,q6k}_q81_moe_grouped`).
    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_dot4_quant_q81_moe_grouped(
        &self,
        kernel_name: &str,
        a_q81: &dyn BackendStorage,
        b_bank: &dyn BackendStorage,
        expert_ids: &dyn BackendStorage,
        expert_weights: &dyn BackendStorage,
        expert_map: &dyn BackendStorage,
        out_buf: &dyn BackendStorage,
        k_top: usize,
        n: usize,
        k: usize,
        input_per_expert: bool,
        scatter_add: bool,
        s2: f32,
    ) -> Result<Box<dyn ComputeHandle>> {
        self.inkling2_dot4_quant_q81_moe_grouped_mode(
            kernel_name,
            a_q81,
            b_bank,
            expert_ids,
            expert_weights,
            expert_map,
            out_buf,
            k_top,
            n,
            k,
            if input_per_expert { 1 } else { 0 },
            scatter_add,
            s2,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_dot4_quant_q81_moe_grouped_mode(
        &self,
        kernel_name: &str,
        a_q81: &dyn BackendStorage,
        b_bank: &dyn BackendStorage,
        expert_ids: &dyn BackendStorage,
        expert_weights: &dyn BackendStorage,
        expert_map: &dyn BackendStorage,
        out_buf: &dyn BackendStorage,
        k_top: usize,
        n: usize,
        k: usize,
        input_mode: i32,
        scatter_add: bool,
        s2: f32,
    ) -> Result<Box<dyn ComputeHandle>> {
        let mut aptr = asr!(self, a_q81)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_quant: a ptr".into()))?;
        let mut bptr = asr!(self, b_bank)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_quant: b ptr".into()))?;
        let mut iptr = asr!(self, expert_ids)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_quant: ids ptr".into()))?;
        let mut wptr = asr!(self, expert_weights)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_quant: wts ptr".into()))?;
        let mut mptr = asr!(self, expert_map)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_quant: map ptr".into()))?;
        let mut optr = asr!(self, out_buf)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_quant: out ptr".into()))?;
        let mut kt_i = k_top as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut ipe_i = input_mode;
        let mut sa_i = if scatter_add { 1i32 } else { 0i32 };
        let mut s2_f = s2;
        // I1 (debug-gated): measure the per-slot weight-read duplication of the
        // grouped MoE GEMV. Every (column tile, k_top slot) block reads its
        // expert's whole column block, so the weight bytes read per token are
        // proportional to k_top while the distinct expert bytes are
        // proportional to the number of distinct experts routed (resident in
        // this bank). The trace reads the router ids + bank map back to the
        // host; it is off unless GRIM_MOE_DUP_TRACE is set and never runs
        // during graph capture.
        if moe_dup_trace_enabled() && !self.is_capturing() {
            self.synchronize();
            trace_moe_dup(
                self.ordinal,
                expert_ids,
                expert_map,
                k_top,
                n,
                k,
                input_mode != 0,
            );
        }
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        // 4 columns per wave, 4 waves per block.
        let stream = self.launch_compute_kernel(
            kernel_name,
            crate::HipDim3::new(n.div_ceil(16) as u32, k_top as u32, 1),
            crate::HipDim3::new(128, 1, 1),
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut iptr),
                arg(&mut wptr),
                arg(&mut mptr),
                arg(&mut optr),
                arg(&mut kt_i),
                arg(&mut n_i),
                arg(&mut k_i),
                arg(&mut ipe_i),
                arg(&mut sa_i),
                arg(&mut s2_f),
            ],
        )?;
        Ok(Box::new(RocmHandle::new(Some(stream))))
    }

    /// Grouped Q8_0-weight MoE GEMV (`grim_dot4_q80_q81_moe_grouped`) for the
    /// MXFP8-repacked banks: A is the shared q8_1 activation, B is GGML Q8_0.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_dot4_q80_q81_moe_grouped(
        &self,
        a_q81: &dyn BackendStorage,
        b_bank: &dyn BackendStorage,
        expert_ids: &dyn BackendStorage,
        expert_weights: &dyn BackendStorage,
        expert_map: &dyn BackendStorage,
        out_buf: &dyn BackendStorage,
        k_top: usize,
        n: usize,
        k: usize,
        input_per_expert: bool,
        scatter_add: bool,
        s2: f32,
    ) -> Result<Box<dyn ComputeHandle>> {
        let mut aptr = asr!(self, a_q81)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_q80: a ptr".into()))?;
        let mut bptr = asr!(self, b_bank)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_q80: b ptr".into()))?;
        let mut iptr = asr!(self, expert_ids)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_q80: ids ptr".into()))?;
        let mut wptr = asr!(self, expert_weights)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_q80: wts ptr".into()))?;
        let mut mptr = asr!(self, expert_map)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_q80: map ptr".into()))?;
        let mut optr = asr!(self, out_buf)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_q80: out ptr".into()))?;
        let mut kt_i = k_top as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut ipe_i = if input_per_expert { 1i32 } else { 0i32 };
        let mut sa_i = if scatter_add { 1i32 } else { 0i32 };
        let mut s2_f = s2;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_dot4_q80_q81_moe_grouped",
            crate::HipDim3::new(n.div_ceil(4) as u32, k_top as u32, 1),
            crate::HipDim3::new(32, 1, 1),
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut iptr),
                arg(&mut wptr),
                arg(&mut mptr),
                arg(&mut optr),
                arg(&mut kt_i),
                arg(&mut n_i),
                arg(&mut k_i),
                arg(&mut ipe_i),
                arg(&mut sa_i),
                arg(&mut s2_f),
            ],
        )?;
        Ok(Box::new(RocmHandle::new(Some(stream))))
    }

    /// Quantize `src [m, k]` F32 on GPU into `Q8_1` (`m * (k / 32) * 36` bytes).
    pub fn inkling2_quantize_q8_1(
        &self,
        src: &dyn BackendStorage,
        m: usize,
        k: usize,
    ) -> Result<Box<dyn BackendStorage>> {
        let src_s = asr!(self, src)?;
        let nbytes = m * (k / 32) * 36;
        let dst_s = RocmStorage::alloc_gpu(
            &Shape::new(vec![nbytes]),
            grim_tensor::DType::U8,
            &self.allocator,
            self.ordinal,
        )?;
        self.launch_quantize_q8_1(src_s, &dst_s, m, k)?;
        Ok(Box::new(dst_s))
    }

    /// Per-row RMSNorm on GPU (`w` nullable for unweighted RMSNorm).
    pub fn inkling2_rmsnorm(
        &self,
        x: &dyn BackendStorage,
        w: Option<&dyn BackendStorage>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        if x.device_ordinal() as usize != self.ordinal {
            return Err(Error::Backend(format!(
                "rmsnorm: x on device {}, expected {}",
                x.device_ordinal(),
                self.ordinal
            )));
        }
        let mut xptr = x
            .device_ptr()
            .ok_or_else(|| Error::Backend("rmsnorm: x ptr".into()))?;
        let mut wptr: u64 = match w {
            Some(ws) => {
                if ws.device_ordinal() as usize != self.ordinal {
                    return Err(Error::Backend(format!(
                        "rmsnorm: w on device {}, expected {}",
                        ws.device_ordinal(),
                        self.ordinal
                    )));
                }
                ws.device_ptr()
                    .ok_or_else(|| Error::Backend("rmsnorm: w ptr".into()))?
            }
            None => 0,
        };
        let out_shape = Shape::new(vec![rows, dim]);
        let storage = RocmStorage::alloc_gpu(
            &out_shape,
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("rmsnorm: out ptr".into()))?;
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut eps_f = eps;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_inkling2_rmsnorm",
            crate::HipDim3::new(rows as u32, 1, 1),
            crate::HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut xptr),
                arg(&mut wptr),
                arg(&mut optr),
                arg(&mut r_i),
                arg(&mut d_i),
                arg(&mut eps_f),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Fused per-row RMSNorm + Q8_1 activation quantization in one pass into
    /// caller-owned fixed-address output buffers (safe during HIP graph capture).
    /// `out_f32` must hold `rows * dim` bytes of F32 and `out_q81` must hold
    /// `rows * (dim / 32) * 36` bytes. Bitwise equal to `inkling2_rmsnorm`
    /// followed by `inkling2_quantize_q8_1`.
    pub fn ghost_raven_rmsnorm_quant_q8_1_into(
        &self,
        x: &dyn BackendStorage,
        w: Option<&dyn BackendStorage>,
        out_f32: &RocmStorage,
        out_q81: &RocmStorage,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let q81_bytes = rows * (dim / 32) * 36;
        let f32_bytes = rows * dim * std::mem::size_of::<f32>();
        if out_f32.bytes < f32_bytes || out_q81.bytes < q81_bytes {
            return Err(Error::Backend(format!(
                "rmsnorm_q81_into: scratch too small (f32 {} < {f32_bytes}, q81 {} < {q81_bytes})",
                out_f32.bytes, out_q81.bytes
            )));
        }
        let x_s = asr!(self, x)?;
        let mut xptr = x_s
            .device_ptr
            .ok_or_else(|| Error::Backend("rmsnorm_q81: x ptr".into()))?;
        let mut wptr: u64 = match w {
            Some(ws) => asr!(self, ws)?
                .device_ptr
                .ok_or_else(|| Error::Backend("rmsnorm_q81: w ptr".into()))?,
            None => 0,
        };
        let mut fptr = out_f32
            .device_ptr
            .ok_or_else(|| Error::Backend("rmsnorm_q81: f32 out ptr".into()))?;
        let mut qptr = out_q81
            .device_ptr
            .ok_or_else(|| Error::Backend("rmsnorm_q81: q81 out ptr".into()))?;
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut eps_f = eps;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        self.launch_compute_kernel(
            "grim_ghost_raven_rmsnorm_q8_1",
            crate::HipDim3::new(rows as u32, 1, 1),
            crate::HipDim3::new(1024, 1, 1),
            &mut [
                arg(&mut xptr),
                arg(&mut wptr),
                arg(&mut fptr),
                arg(&mut qptr),
                arg(&mut r_i),
                arg(&mut d_i),
                arg(&mut eps_f),
            ],
        )?;
        Ok(())
    }

    /// Fused per-row RMSNorm + Q8_1 activation quantization in one pass.
    /// Emits both `out_f32 [rows, dim]` (for the router) and
    /// `out_q81 [rows, dim / 32 * 36]` (for dot4 MoE banks), eliminating the
    /// intermediate F32 HBM round-trip and one kernel launch per layer pass.
    /// Bitwise equal to `inkling2_rmsnorm` followed by `inkling2_quantize_q8_1`.
    pub fn inkling2_rmsnorm_quant_q8_1(
        &self,
        x: &dyn BackendStorage,
        w: Option<&dyn BackendStorage>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn BackendStorage>)> {
        let f32_out = RocmStorage::alloc_gpu(
            &Shape::new(vec![rows, dim]),
            dtype_f32(),
            &self.allocator,
            self.ordinal,
        )?;
        let q81_out = RocmStorage::alloc_gpu(
            &Shape::new(vec![rows * (dim / 32) * 36]),
            grim_tensor::DType::U8,
            &self.allocator,
            self.ordinal,
        )?;
        self.ghost_raven_rmsnorm_quant_q8_1_into(x, w, &f32_out, &q81_out, rows, dim, eps)?;
        Ok((Box::new(f32_out), Box::new(q81_out)))
    }

    /// Neutral alias for [`RocmDevice::inkling2_rmsnorm_quant_q8_1`], backed by
    /// `grim_ghost_raven_rmsnorm_q8_1`. Used by the Qwen4 fused support ops.
    pub fn ghost_raven_rmsnorm_quant_q8_1(
        &self,
        x: &dyn BackendStorage,
        w: Option<&dyn BackendStorage>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn BackendStorage>)> {
        self.inkling2_rmsnorm_quant_q8_1(x, w, rows, dim, eps)
    }

    /// Grouped NVFP4 MoE GEMV (`grim_nvfp4_moe_grouped`): per-k_top-slot expert
    /// GEMV over a contiguous per-GPU bank with on-device expert dispatch.
    /// `a_f32` is F32 activations [k_top or 1, k]; `slot_scale[s]` folds the
    /// per-expert second-level NVFP4 scale (amax/2688).
    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_nvfp4_moe_grouped(
        &self,
        a_f32: &dyn BackendStorage,
        b_bank: &dyn BackendStorage,
        expert_ids: &dyn BackendStorage,
        expert_weights: &dyn BackendStorage,
        expert_map: &dyn BackendStorage,
        slot_scale: &dyn BackendStorage,
        out_buf: &dyn BackendStorage,
        k_top: usize,
        n: usize,
        k: usize,
        input_per_expert: bool,
        scatter_add: bool,
        s2: f32,
    ) -> Result<Box<dyn ComputeHandle>> {
        let mut aptr = asr!(self, a_f32)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_nvfp4: a ptr".into()))?;
        let mut bptr = asr!(self, b_bank)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_nvfp4: b ptr".into()))?;
        let mut iptr = asr!(self, expert_ids)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_nvfp4: ids ptr".into()))?;
        let mut wptr = asr!(self, expert_weights)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_nvfp4: wts ptr".into()))?;
        let mut mptr = asr!(self, expert_map)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_nvfp4: map ptr".into()))?;
        let mut sptr = asr!(self, slot_scale)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_nvfp4: scale ptr".into()))?;
        let mut optr = asr!(self, out_buf)?
            .device_ptr
            .ok_or_else(|| Error::Backend("moe_nvfp4: out ptr".into()))?;
        let mut kt_i = k_top as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut ipe_i = if input_per_expert { 1i32 } else { 0i32 };
        let mut sa_i = if scatter_add { 1i32 } else { 0i32 };
        let mut s2_f = s2;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_nvfp4_moe_grouped",
            crate::HipDim3::new((n as u32).div_ceil(4), k_top as u32, 1),
            crate::HipDim3::new(128, 1, 1),
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut iptr),
                arg(&mut wptr),
                arg(&mut mptr),
                arg(&mut sptr),
                arg(&mut optr),
                arg(&mut kt_i),
                arg(&mut n_i),
                arg(&mut k_i),
                arg(&mut ipe_i),
                arg(&mut sa_i),
                arg(&mut s2_f),
            ],
        )?;
        Ok(Box::new(RocmHandle::new(Some(stream))))
    }

    /// Static short-conv on GPU, updating `state [k-1, dim]` in-place.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_sconv_static(
        &self,
        x: &dyn BackendStorage,
        w_static: &dyn BackendStorage,
        state: &dyn BackendStorage,
        seq: usize,
        dim: usize,
        k: usize,
        prev_len: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.inkling2_sconv_static_devseq(x, w_static, state, seq, dim, k, prev_len, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_sconv_static_devseq(
        &self,
        x: &dyn BackendStorage,
        w_static: &dyn BackendStorage,
        state: &dyn BackendStorage,
        seq: usize,
        dim: usize,
        k: usize,
        prev_len: usize,
        scalars_ptr: u64,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.inkling2_sconv_static_devseq_snap(
            x,
            w_static,
            state,
            seq,
            dim,
            k,
            prev_len,
            scalars_ptr,
            0,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_sconv_static_devseq_snap(
        &self,
        x: &dyn BackendStorage,
        w_static: &dyn BackendStorage,
        state: &dyn BackendStorage,
        seq: usize,
        dim: usize,
        k: usize,
        prev_len: usize,
        scalars_ptr: u64,
        snap_dst_ptr: u64,
        rec_dst_ptr: u64,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_s = asr!(self, x)?;
        let w_s = asr!(self, w_static)?;
        let st_s = asr!(self, state)?;
        let mut xptr = x_s
            .device_ptr
            .ok_or_else(|| Error::Backend("sconv_static: x ptr".into()))?;
        let mut wptr = w_s
            .device_ptr
            .ok_or_else(|| Error::Backend("sconv_static: w ptr".into()))?;
        let mut sptr = st_s
            .device_ptr
            .ok_or_else(|| Error::Backend("sconv_static: state ptr".into()))?;
        let out_shape = Shape::new(vec![seq, dim]);
        let storage = RocmStorage::alloc_gpu(
            &out_shape,
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("sconv_static: out ptr".into()))?;
        let mut sl = seq as i32;
        let mut dm = dim as i32;
        let mut kk = k as i32;
        let mut pl = prev_len as i32;
        let mut scptr = scalars_ptr;
        let mut snptr = snap_dst_ptr;
        let mut rcptr = rec_dst_ptr;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_inkling2_sconv_static",
            crate::HipDim3::new(dim.div_ceil(256) as u32, 1, 1),
            crate::HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut xptr),
                arg(&mut wptr),
                arg(&mut sptr),
                arg(&mut optr),
                arg(&mut sl),
                arg(&mut dm),
                arg(&mut kk),
                arg(&mut pl),
                arg(&mut scptr),
                arg(&mut snptr),
                arg(&mut rcptr),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Fused `rmsnorm(h)` + `rmsnorm(m)` + `concat_2d` -> `[seq, 2*dim]` on GPU.
    pub fn inkling2_rmsnorm_pair_concat(
        &self,
        h: &dyn BackendStorage,
        m: &dyn BackendStorage,
        seq: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        if h.device_ordinal() as usize != self.ordinal
            || m.device_ordinal() as usize != self.ordinal
        {
            return Err(Error::Backend(format!(
                "rmsnorm_pair_concat: device mismatch (h={}, m={}, expected={})",
                h.device_ordinal(),
                m.device_ordinal(),
                self.ordinal
            )));
        }
        let mut hptr = h
            .device_ptr()
            .ok_or_else(|| Error::Backend("rmsnorm_pair_concat: h ptr".into()))?;
        let mut mptr = m
            .device_ptr()
            .ok_or_else(|| Error::Backend("rmsnorm_pair_concat: m ptr".into()))?;
        let out_shape = Shape::new(vec![seq, 2 * dim]);
        let storage = RocmStorage::alloc_gpu(
            &out_shape,
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("rmsnorm_pair_concat: out ptr".into()))?;
        let mut s_i = seq as i32;
        let mut d_i = dim as i32;
        let mut eps_f = eps;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_inkling2_rmsnorm_pair_concat",
            crate::HipDim3::new((seq * 2) as u32, 1, 1),
            crate::HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut hptr),
                arg(&mut mptr),
                arg(&mut optr),
                arg(&mut s_i),
                arg(&mut d_i),
                arg(&mut eps_f),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Fused `add_inplace(a, b)` + `rmsnorm(a, w)` -> `out` on GPU.
    pub fn inkling2_add_rmsnorm(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        w: Option<&dyn BackendStorage>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let a_s = asr!(self, a)?;
        let b_s = asr!(self, b)?;
        let mut aptr = a_s
            .device_ptr
            .ok_or_else(|| Error::Backend("add_rmsnorm: a ptr".into()))?;
        let mut bptr = b_s
            .device_ptr
            .ok_or_else(|| Error::Backend("add_rmsnorm: b ptr".into()))?;
        let mut wptr: u64 = match w {
            Some(ws) => asr!(self, ws)?
                .device_ptr
                .ok_or_else(|| Error::Backend("add_rmsnorm: w ptr".into()))?,
            None => 0,
        };
        let out_shape = Shape::new(vec![rows, dim]);
        let storage = RocmStorage::alloc_gpu(
            &out_shape,
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("add_rmsnorm: out ptr".into()))?;
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut eps_f = eps;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_inkling2_add_rmsnorm",
            crate::HipDim3::new(rows as u32, 1, 1),
            crate::HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut wptr),
                arg(&mut optr),
                arg(&mut r_i),
                arg(&mut d_i),
                arg(&mut eps_f),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Fused static short-conv + per-(token, head) unweighted L2 clip on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_sconv_static_l2_clip_devseq(
        &self,
        x: &dyn BackendStorage,
        w_static: &dyn BackendStorage,
        state: &dyn BackendStorage,
        seq: usize,
        num_heads: usize,
        head_dim: usize,
        k: usize,
        prev_len: usize,
        threshold: f32,
        scalars_ptr: u64,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.inkling2_sconv_static_l2_clip_devseq_snap(
            x,
            w_static,
            state,
            seq,
            num_heads,
            head_dim,
            k,
            prev_len,
            threshold,
            scalars_ptr,
            0,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_sconv_static_l2_clip_devseq_snap(
        &self,
        x: &dyn BackendStorage,
        w_static: &dyn BackendStorage,
        state: &dyn BackendStorage,
        seq: usize,
        num_heads: usize,
        head_dim: usize,
        k: usize,
        prev_len: usize,
        threshold: f32,
        scalars_ptr: u64,
        snap_dst_ptr: u64,
        rec_dst_ptr: u64,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_s = asr!(self, x)?;
        let w_s = asr!(self, w_static)?;
        let st_s = asr!(self, state)?;
        let mut xptr = x_s
            .device_ptr
            .ok_or_else(|| Error::Backend("sconv_l2_clip: x ptr".into()))?;
        let mut wptr = w_s
            .device_ptr
            .ok_or_else(|| Error::Backend("sconv_l2_clip: w ptr".into()))?;
        let mut sptr = st_s
            .device_ptr
            .ok_or_else(|| Error::Backend("sconv_l2_clip: state ptr".into()))?;
        let dim = num_heads * head_dim;
        let out_shape = Shape::new(vec![seq, dim]);
        let storage = RocmStorage::alloc_gpu(
            &out_shape,
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("sconv_l2_clip: out ptr".into()))?;
        let mut sl = seq as i32;
        let mut nh = num_heads as i32;
        let mut hd = head_dim as i32;
        let mut kk = k as i32;
        let mut pl = prev_len as i32;
        let mut thr = threshold;
        let mut scptr = scalars_ptr;
        let mut snptr = snap_dst_ptr;
        let mut rcptr = rec_dst_ptr;
        let block_x = (head_dim as u32).clamp(1, 128).next_power_of_two().min(128);
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_inkling2_sconv_static_l2_clip",
            crate::HipDim3::new(num_heads as u32, 1, 1),
            crate::HipDim3::new(block_x, 1, 1),
            &mut [
                arg(&mut xptr),
                arg(&mut wptr),
                arg(&mut sptr),
                arg(&mut optr),
                arg(&mut sl),
                arg(&mut nh),
                arg(&mut hd),
                arg(&mut kk),
                arg(&mut pl),
                arg(&mut thr),
                arg(&mut scptr),
                arg(&mut snptr),
                arg(&mut rcptr),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Dynamic short-conv on GPU with precomputed `taps [seq, heads * k]`.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_sconv_dynamic(
        &self,
        x: &dyn BackendStorage,
        taps: &dyn BackendStorage,
        w_static: &dyn BackendStorage,
        state: &dyn BackendStorage,
        seq: usize,
        heads: usize,
        head_dim: usize,
        k: usize,
        prev_len: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.inkling2_sconv_dynamic_devseq(
            x, taps, w_static, state, seq, heads, head_dim, k, prev_len, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_sconv_dynamic_devseq(
        &self,
        x: &dyn BackendStorage,
        taps: &dyn BackendStorage,
        w_static: &dyn BackendStorage,
        state: &dyn BackendStorage,
        seq: usize,
        heads: usize,
        head_dim: usize,
        k: usize,
        prev_len: usize,
        scalars_ptr: u64,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        self.inkling2_sconv_dynamic_devseq_snap(
            x,
            taps,
            w_static,
            state,
            seq,
            heads,
            head_dim,
            k,
            prev_len,
            scalars_ptr,
            0,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_sconv_dynamic_devseq_snap(
        &self,
        x: &dyn BackendStorage,
        taps: &dyn BackendStorage,
        w_static: &dyn BackendStorage,
        state: &dyn BackendStorage,
        seq: usize,
        heads: usize,
        head_dim: usize,
        k: usize,
        prev_len: usize,
        scalars_ptr: u64,
        snap_dst_ptr: u64,
        rec_dst_ptr: u64,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let x_s = asr!(self, x)?;
        let t_s = asr!(self, taps)?;
        let w_s = asr!(self, w_static)?;
        let st_s = asr!(self, state)?;
        let mut xptr = x_s
            .device_ptr
            .ok_or_else(|| Error::Backend("sconv_dyn: x ptr".into()))?;
        let mut tptr = t_s
            .device_ptr
            .ok_or_else(|| Error::Backend("sconv_dyn: taps ptr".into()))?;
        let mut wptr = w_s
            .device_ptr
            .ok_or_else(|| Error::Backend("sconv_dyn: w ptr".into()))?;
        let mut sptr = st_s
            .device_ptr
            .ok_or_else(|| Error::Backend("sconv_dyn: state ptr".into()))?;
        let dim = heads * head_dim;
        let out_shape = Shape::new(vec![seq, dim]);
        let storage = RocmStorage::alloc_gpu(
            &out_shape,
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("sconv_dyn: out ptr".into()))?;
        let mut sl = seq as i32;
        let mut nh = heads as i32;
        let mut hd = head_dim as i32;
        let mut kk = k as i32;
        let mut pl = prev_len as i32;
        let mut scptr = scalars_ptr;
        let mut snptr = snap_dst_ptr;
        let mut rcptr = rec_dst_ptr;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_inkling2_sconv_dynamic",
            crate::HipDim3::new(dim.div_ceil(256) as u32, 1, 1),
            crate::HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut xptr),
                arg(&mut tptr),
                arg(&mut wptr),
                arg(&mut sptr),
                arg(&mut optr),
                arg(&mut sl),
                arg(&mut nh),
                arg(&mut hd),
                arg(&mut kk),
                arg(&mut pl),
                arg(&mut scptr),
                arg(&mut snptr),
                arg(&mut rcptr),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Batched short-conv ring rollback: 1 kernel launch restores all rings described by `descs`.
    pub fn inkling2_sconv_restore_batch(
        &self,
        descs: &[SconvRestoreDesc],
        keep: usize,
    ) -> Result<()> {
        if descs.is_empty() {
            return Ok(());
        }
        let raw_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(descs.as_ptr() as *const u8, std::mem::size_of_val(descs))
        };
        let dt = grim_tensor::dtype::DType {
            arith: grim_tensor::dtype::ArithType::U8,
            storage: grim_tensor::dtype::Storage::Native,
        };
        let desc_dev = RocmStorage::copy_from_host_raw_bytes(
            raw_bytes,
            &Shape::new(vec![raw_bytes.len()]),
            dt,
            &self.allocator,
            self.ordinal,
        )?;
        let mut dptr = desc_dev
            .device_ptr
            .ok_or_else(|| Error::Backend("sconv_restore_batch: desc ptr".into()))?;
        let mut n = descs.len() as i32;
        let mut k = keep as i32;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let _ = self.launch_compute_kernel(
            "grim_inkling2_sconv_restore_batch",
            crate::HipDim3::new(descs.len() as u32, 1, 1),
            crate::HipDim3::new(256, 1, 1),
            &mut [arg(&mut dptr), arg(&mut n), arg(&mut k)],
        )?;
        Ok(())
    }

    /// Elementwise in-place residual add `dst += src` on GPU.
    pub fn inkling2_add_inplace(
        &self,
        dst: &dyn BackendStorage,
        src: &dyn BackendStorage,
        n_elems: usize,
    ) -> Result<Box<dyn ComputeHandle>> {
        let d_s = asr!(self, dst)?;
        let s_s = asr!(self, src)?;
        let mut dptr = d_s
            .device_ptr
            .ok_or_else(|| Error::Backend("add_inplace: dst ptr".into()))?;
        let mut sptr = s_s
            .device_ptr
            .ok_or_else(|| Error::Backend("add_inplace: src ptr".into()))?;
        let mut ne = n_elems as i64;
        let (grid, block) = linear_launch(n_elems);
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_inkling2_add_inplace",
            grid,
            block,
            &mut [arg(&mut dptr), arg(&mut sptr), arg(&mut ne)],
        )?;
        Ok(Box::new(RocmHandle::new(Some(stream))))
    }

    /// Concatenate `a [seq, dim]` and `b [seq, dim]` -> `out [seq, 2*dim]` on GPU.
    pub fn inkling2_concat_2d(
        &self,
        a: &dyn BackendStorage,
        b: &dyn BackendStorage,
        seq: usize,
        dim: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let a_s = asr!(self, a)?;
        let b_s = asr!(self, b)?;
        let mut aptr = a_s
            .device_ptr
            .ok_or_else(|| Error::Backend("concat_2d: a ptr".into()))?;
        let mut bptr = b_s
            .device_ptr
            .ok_or_else(|| Error::Backend("concat_2d: b ptr".into()))?;
        let out_shape = Shape::new(vec![seq, 2 * dim]);
        let storage = RocmStorage::alloc_gpu(
            &out_shape,
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("concat_2d: out ptr".into()))?;
        let mut sl = seq as i32;
        let mut dm = dim as i32;
        let (grid, block) = linear_launch(seq * 2 * dim);
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_inkling2_concat_2d",
            grid,
            block,
            &mut [
                arg(&mut aptr),
                arg(&mut bptr),
                arg(&mut optr),
                arg(&mut sl),
                arg(&mut dm),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Message-gate combine `(1 - tanh(f)) * h + tanh(a) * m` on GPU.
    pub fn inkling2_msg_gate_combine(
        &self,
        h: &dyn BackendStorage,
        m: &dyn BackendStorage,
        f: &dyn BackendStorage,
        a: &dyn BackendStorage,
        n_elems: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        if h.device_ordinal() as usize != self.ordinal
            || m.device_ordinal() as usize != self.ordinal
            || f.device_ordinal() as usize != self.ordinal
            || a.device_ordinal() as usize != self.ordinal
        {
            return Err(Error::Backend(format!(
                "msg_gate: device mismatch (h={}, m={}, f={}, a={}, expected={})",
                h.device_ordinal(),
                m.device_ordinal(),
                f.device_ordinal(),
                a.device_ordinal(),
                self.ordinal
            )));
        }
        let mut hptr = h
            .device_ptr()
            .ok_or_else(|| Error::Backend("msg_gate: h ptr".into()))?;
        let mut mptr = m
            .device_ptr()
            .ok_or_else(|| Error::Backend("msg_gate: m ptr".into()))?;
        let mut fptr = f
            .device_ptr()
            .ok_or_else(|| Error::Backend("msg_gate: f ptr".into()))?;
        let mut aptr = a
            .device_ptr()
            .ok_or_else(|| Error::Backend("msg_gate: a ptr".into()))?;
        let storage = RocmStorage::alloc_gpu(
            h.shape(),
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("msg_gate: out ptr".into()))?;
        let mut ne = n_elems as i64;
        let (grid, block) = linear_launch(n_elems);
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_inkling2_msg_gate_combine",
            grid,
            block,
            &mut [
                arg(&mut hptr),
                arg(&mut mptr),
                arg(&mut fptr),
                arg(&mut aptr),
                arg(&mut optr),
                arg(&mut ne),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Block-attention residual pooling on GPU: `states [n_blocks, seq, dim]` + `cur [seq, dim]`
    /// with `queries [nq, dim]` -> `out [nq, seq, dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_block_attn(
        &self,
        states: Option<&dyn BackendStorage>,
        cur: &dyn BackendStorage,
        queries: &dyn BackendStorage,
        n_blocks: usize,
        nq: usize,
        seq: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let cur_s = asr!(self, cur)?;
        let q_s = asr!(self, queries)?;
        let mut stptr: u64 = match states {
            Some(s) => asr!(self, s)?
                .device_ptr
                .ok_or_else(|| Error::Backend("block_attn: states ptr".into()))?,
            None => 0,
        };
        let mut cptr = cur_s
            .device_ptr
            .ok_or_else(|| Error::Backend("block_attn: cur ptr".into()))?;
        let mut qptr = q_s
            .device_ptr
            .ok_or_else(|| Error::Backend("block_attn: queries ptr".into()))?;
        let out_shape = Shape::new(vec![nq, seq, dim]);
        let storage = RocmStorage::alloc_gpu(
            &out_shape,
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("block_attn: out ptr".into()))?;
        let mut nb = n_blocks as i32;
        let mut nq_i = nq as i32;
        let mut sl = seq as i32;
        let mut dm = dim as i32;
        let mut eps_f = eps;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_inkling2_block_attn",
            crate::HipDim3::new(seq as u32, nq as u32, 1),
            crate::HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut stptr),
                arg(&mut cptr),
                arg(&mut qptr),
                arg(&mut optr),
                arg(&mut nb),
                arg(&mut nq_i),
                arg(&mut sl),
                arg(&mut dm),
                arg(&mut eps_f),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }

    /// Lever R (`GRIM_BLOCK_ATTN_RMSNORM=1`): fused `block_attn` (nq=1) + `rmsnorm`.
    #[allow(clippy::too_many_arguments)]
    pub fn inkling2_block_attn_rmsnorm(
        &self,
        states: Option<&dyn BackendStorage>,
        cur: &dyn BackendStorage,
        queries: &dyn BackendStorage,
        norm_w: Option<&dyn BackendStorage>,
        n_blocks: usize,
        seq: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let cur_s = asr!(self, cur)?;
        let q_s = asr!(self, queries)?;
        let mut stptr: u64 = match states {
            Some(s) => asr!(self, s)?
                .device_ptr
                .ok_or_else(|| Error::Backend("block_attn_rmsnorm: states ptr".into()))?,
            None => 0,
        };
        let mut nwptr: u64 = match norm_w {
            Some(w) => asr!(self, w)?
                .device_ptr
                .ok_or_else(|| Error::Backend("block_attn_rmsnorm: norm_w ptr".into()))?,
            None => 0,
        };
        let mut cptr = cur_s
            .device_ptr
            .ok_or_else(|| Error::Backend("block_attn_rmsnorm: cur ptr".into()))?;
        let mut qptr = q_s
            .device_ptr
            .ok_or_else(|| Error::Backend("block_attn_rmsnorm: queries ptr".into()))?;
        let out_shape = Shape::new(vec![seq, dim]);
        let storage = RocmStorage::alloc_gpu(
            &out_shape,
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut optr = storage
            .device_ptr
            .ok_or_else(|| Error::Backend("block_attn_rmsnorm: out ptr".into()))?;
        let mut rptr: u64 = 0;
        let mut nb = n_blocks as i32;
        let mut sl = seq as i32;
        let mut dm = dim as i32;
        let mut eps_f = eps;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let stream = self.launch_compute_kernel(
            "grim_inkling2_block_attn_rmsnorm",
            crate::HipDim3::new(seq as u32, 1, 1),
            crate::HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut stptr),
                arg(&mut cptr),
                arg(&mut qptr),
                arg(&mut nwptr),
                arg(&mut optr),
                arg(&mut rptr),
                arg(&mut nb),
                arg(&mut sl),
                arg(&mut dm),
                arg(&mut eps_f),
            ],
        )?;
        Ok((Box::new(storage), Box::new(RocmHandle::new(Some(stream)))))
    }
    /// `out[(t * hc + c) * h + i] = e[t * h + i] + hn[(t * hc + c) * h + i]`.
    pub fn qwen4_mtp_broadcast_add(
        &self,
        e: &dyn BackendStorage,
        hn: &dyn BackendStorage,
        rows: usize,
        hc: usize,
        h: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let e_r = e
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("qwen4_mtp_broadcast_add: e not ROCm".into()))?;
        let hn_r = hn
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("qwen4_mtp_broadcast_add: hn not ROCm".into()))?;
        let total = rows * hc * h;
        let out_shape = Shape::new(vec![rows, hc * h]);
        let out_storage = RocmStorage::alloc_gpu(
            &out_shape,
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("qwen4_mtp_broadcast_add: null out ptr".into()))?;
        let mut e_ptr = e_r
            .device_ptr
            .ok_or_else(|| Error::Backend("qwen4_mtp_broadcast_add: null e ptr".into()))?;
        let mut hn_ptr = hn_r
            .device_ptr
            .ok_or_else(|| Error::Backend("qwen4_mtp_broadcast_add: null hn ptr".into()))?;
        let mut o_ptr = out_ptr;
        let mut rows_i = rows as i32;
        let mut hc_i = hc as i32;
        let mut h_i = h as i32;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let threads = 256u32;
        let blocks = ((total as u32).saturating_add(threads - 1) / threads).max(1);
        let stream = self.launch_compute_kernel(
            "grim_qwen4_mtp_broadcast_add_f32",
            crate::HipDim3::new(blocks, 1, 1),
            crate::HipDim3::new(threads, 1, 1),
            &mut [
                arg(&mut e_ptr),
                arg(&mut hn_ptr),
                arg(&mut o_ptr),
                arg(&mut rows_i),
                arg(&mut hc_i),
                arg(&mut h_i),
            ],
        )?;
        Ok((
            Box::new(out_storage),
            Box::new(RocmHandle::new(Some(stream))),
        ))
    }

    /// Copy a contiguous slice of `num_rows` rows (each of `row_elems` f32s) starting at `start_row`
    /// on the device without any host round-trip.
    pub fn slice_rows_f32(
        &self,
        src: &dyn BackendStorage,
        start_row: usize,
        num_rows: usize,
        row_elems: usize,
    ) -> Result<(Box<dyn BackendStorage>, Box<dyn ComputeHandle>)> {
        let src_r = src
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("slice_rows_f32: src not ROCm".into()))?;
        let count = num_rows * row_elems;
        let out_shape = Shape::new(vec![num_rows, row_elems]);
        let out_storage = RocmStorage::alloc_gpu(
            &out_shape,
            grim_tensor::DType::F32,
            &self.allocator,
            self.ordinal,
        )?;
        let mut s_ptr = src_r
            .device_ptr
            .ok_or_else(|| Error::Backend("slice_rows_f32: null src ptr".into()))?;
        let mut d_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("slice_rows_f32: null dst ptr".into()))?;
        let mut start_elem = (start_row * row_elems) as i64;
        let mut count_i64 = count as i64;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let threads = 256u32;
        let blocks = ((count as u32).saturating_add(threads - 1) / threads).max(1);
        let stream = self.launch_compute_kernel(
            "grim_slice_rows_f32",
            crate::HipDim3::new(blocks, 1, 1),
            crate::HipDim3::new(threads, 1, 1),
            &mut [
                arg(&mut s_ptr),
                arg(&mut d_ptr),
                arg(&mut start_elem),
                arg(&mut count_i64),
            ],
        )?;
        Ok((
            Box::new(out_storage),
            Box::new(RocmHandle::new(Some(stream))),
        ))
    }

    /// Compute `(argmax_id, top1_softmax_prob)` for a single 1-D `f32` logit row of length `vocab`
    /// on the GPU and copy only 8 bytes back to the host. Uses per-ordinal persistent scratch
    /// buffers to avoid 4× `alloc_gpu` calls on every draft step.
    pub fn argmax_top1_prob_f32(
        &self,
        logits: &dyn BackendStorage,
        vocab: usize,
    ) -> Result<(u32, f32)> {
        if vocab == 0 {
            return Ok((0, 0.0));
        }
        let l_r = logits
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or_else(|| Error::Backend("argmax_top1_prob_f32: logits not ROCm".into()))?;
        let mut l_ptr = l_r
            .device_ptr
            .ok_or_else(|| Error::Backend("argmax_top1_prob_f32: null logits ptr".into()))?;
        const N_PARTS: usize = 256;
        struct ArgmaxTop1Scratch {
            part_max: RocmStorage,
            part_sum: RocmStorage,
            part_idx: RocmStorage,
            out_pair: RocmStorage,
        }
        static SCRATCH: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashMap<usize, ArgmaxTop1Scratch>>,
        > = std::sync::OnceLock::new();
        let mut map = SCRATCH
            .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let sc = match map.entry(self.ordinal) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert(ArgmaxTop1Scratch {
                part_max: RocmStorage::alloc_gpu(
                    &Shape::new(vec![N_PARTS]),
                    grim_tensor::DType::F32,
                    &self.allocator,
                    self.ordinal,
                )?,
                part_sum: RocmStorage::alloc_gpu(
                    &Shape::new(vec![N_PARTS]),
                    grim_tensor::DType::F32,
                    &self.allocator,
                    self.ordinal,
                )?,
                part_idx: RocmStorage::alloc_gpu(
                    &Shape::new(vec![N_PARTS]),
                    grim_tensor::DType::U32,
                    &self.allocator,
                    self.ordinal,
                )?,
                out_pair: RocmStorage::alloc_gpu(
                    &Shape::new(vec![2]),
                    grim_tensor::DType::U32,
                    &self.allocator,
                    self.ordinal,
                )?,
            }),
        };
        let mut pm_ptr = sc
            .part_max
            .device_ptr
            .ok_or_else(|| Error::Backend("attention_ops: part_max has no device ptr".into()))?;
        let mut ps_ptr = sc
            .part_sum
            .device_ptr
            .ok_or_else(|| Error::Backend("attention_ops: part_sum has no device ptr".into()))?;
        let mut pi_ptr = sc
            .part_idx
            .device_ptr
            .ok_or_else(|| Error::Backend("attention_ops: part_idx has no device ptr".into()))?;
        let mut op_ptr = sc
            .out_pair
            .device_ptr
            .ok_or_else(|| Error::Backend("attention_ops: out_pair has no device ptr".into()))?;
        let mut vocab_i = vocab as i32;
        let mut n_parts_i = N_PARTS as i32;
        let _dg = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let _s1 = self.launch_compute_kernel(
            "grim_logits_argmax_top1_stage1_f32",
            crate::HipDim3::new(N_PARTS as u32, 1, 1),
            crate::HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut l_ptr),
                arg(&mut pm_ptr),
                arg(&mut ps_ptr),
                arg(&mut pi_ptr),
                arg(&mut vocab_i),
            ],
        )?;
        let stream = self.launch_compute_kernel(
            "grim_logits_argmax_top1_stage2_f32",
            crate::HipDim3::new(1, 1, 1),
            crate::HipDim3::new(256, 1, 1),
            &mut [
                arg(&mut pm_ptr),
                arg(&mut ps_ptr),
                arg(&mut pi_ptr),
                arg(&mut op_ptr),
                arg(&mut n_parts_i),
            ],
        )?;
        let mut host_pair = [0u32; 2];
        crate::check_hip("argmax_top1_prob_f32 hipMemcpyAsync", unsafe {
            crate::hipMemcpyAsync(
                host_pair.as_mut_ptr() as *mut std::ffi::c_void,
                op_ptr as *const std::ffi::c_void,
                8,
                crate::HipMemcpyKind::DeviceToHost,
                stream,
            )
        })?;
        crate::check_hip("argmax_top1_prob_f32 hipStreamSynchronize", unsafe {
            crate::hipStreamSynchronize(stream)
        })?;
        Ok((host_pair[0], f32::from_bits(host_pair[1])))
    }
}

// ── I1: grouped-MoE weight-read duplication trace (debug only) ─────────────
//
// `GRIM_MOE_DUP_TRACE=1` makes the grouped MoE GEMV launchers read the router ids
// and the bank expert map back to the host once per launch and accumulate:
//   slots            - routed slots served by this bank launch (k_top)
//   distinct         - distinct experts among those slots
//   res_slots        - slots whose expert is resident in this bank (slot >= 0)
//   res_distinct     - distinct resident experts
// The kernel reads one expert weight block per resident slot and column tile,
// so bytes_read / bytes_distinct = res_slots / res_distinct. The readback is a
// blocking D2H outside the hot path; it is refused during graph capture.

fn moe_dup_trace_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("GRIM_MOE_DUP_TRACE")
            .map(|v| v != "0" && !v.is_empty())
            .unwrap_or(false)
    })
}

/// (launches, slots, distinct, res_slots, res_distinct, w13_launches, w2_launches)
static MOE_DUP_TOTALS: std::sync::Mutex<(u64, u64, u64, u64, u64, u64, u64)> =
    std::sync::Mutex::new((0, 0, 0, 0, 0, 0, 0));

/// The dup trace decodes raw 4-byte bit patterns: expert ids as u32 and the
/// bank expert map as i32 (uploaded as F32 bits in the model path, U32 in the
/// kernel tests). Any other dtype would be silently reinterpreted, so refuse
/// it instead of reporting a bogus duplication factor.
fn moe_dup_trace_dtypes_ok(ids: DType, map: DType) -> bool {
    let native = |d: &DType| d.storage == Storage::Native;
    native(&ids)
        && ids.arith == ArithType::U32
        && native(&map)
        && matches!(map.arith, ArithType::F32 | ArithType::U32)
}

fn trace_moe_dup(
    ordinal: usize,
    ids: &dyn BackendStorage,
    map: &dyn BackendStorage,
    k_top: usize,
    n: usize,
    k: usize,
    input_per_expert: bool,
) {
    if !moe_dup_trace_dtypes_ok(ids.dtype(), map.dtype()) {
        static WARNED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        if WARNED.set(()).is_ok() {
            eprintln!(
                "[moe-dup] skipped: expert_ids must be native U32 and expert_map native F32|U32, \
                 got {:?} and {:?}",
                ids.dtype(),
                map.dtype()
            );
        }
        return;
    }
    let (Ok(ids_s), Ok(map_s)) = (as_rocm(ids), as_rocm(map)) else {
        return;
    };
    let (Ok(ids_raw), Ok(map_raw)) = (ids_s.copy_to_host(), map_s.copy_to_host()) else {
        return;
    };
    let ids_u: Vec<u32> = ids_raw
        .chunks_exact(4)
        .take(k_top)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // expert_map: [n_exp] i32 stored as F32 bits.
    let map_i: Vec<i32> = map_raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i32)
        .collect();
    if ids_u.len() < k_top {
        return;
    }
    let mut sorted = ids_u.clone();
    sorted.sort_unstable();
    sorted.dedup();
    let distinct = sorted.len() as u64;
    let resident: Vec<u32> = ids_u
        .iter()
        .copied()
        .filter(|&e| map_i.get(e as usize).copied().unwrap_or(-1) >= 0)
        .collect();
    let mut res_sorted = resident.clone();
    res_sorted.sort_unstable();
    res_sorted.dedup();
    let res_slots = resident.len() as u64;
    let res_distinct = res_sorted.len() as u64;

    let mut t = MOE_DUP_TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    t.0 += 1;
    t.1 += k_top as u64;
    t.2 += distinct;
    t.3 += res_slots;
    t.4 += res_distinct;
    if input_per_expert {
        t.6 += 1;
    } else {
        t.5 += 1;
    }
    eprintln!(
        "[moe-dup] ord={ordinal} n={n} k={k} ipe={} k_top={k_top} distinct={distinct} \
         res_slots={res_slots} res_distinct={res_distinct} | cum launches={} w13={} w2={} \
         slots={} distinct={} res_slots={} res_distinct={}",
        input_per_expert as u8, t.0, t.5, t.6, t.1, t.2, t.3, t.4
    );
}

// ── WS2a T2.2 contract: device-side QSA top-k select ────────────────────────

/// Whether the device-side QSA select is enabled (`GRIM_QSA_DEVICE_SELECT`).
///
/// Default on: set `GRIM_QSA_DEVICE_SELECT=0` (or `false` / `off` / `no`) to
/// keep the host path in the model layer in charge and make
/// [`launch_qsa_topk_select`] a no-op.
fn qsa_device_select_enabled() -> bool {
    qsa_device_select_enabled_for(
        crate::device::util::knobs::GRIM_QSA_DEVICE_SELECT
            .get()
            .ok(),
    )
}

/// Default-on policy: an explicit falsy value opts out to the host path.
fn qsa_device_select_enabled_for(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Host-side geometry/dispatch decision for [`launch_qsa_topk_select`].
///
/// `scores` is `[rows, n]` f32, `out_idx` is `[rows, width]` u32 and
/// `out_count` is `[rows]` i32 - the kernel's buffers, which the attention
/// mask builder consumes. Returns the launch dims, or `None` for zero rows
/// (nothing to select; launching would write `out_count[0]` out of bounds).
///
/// Zero `n`, zero `width`, an undersized buffer or an overflowing geometry is
/// an explicit error: there is no silent fallback to the host path from here.
fn qsa_topk_select_geometry(
    rows: usize,
    n: usize,
    width: usize,
    scores_bytes: usize,
    idx_bytes: usize,
    count_bytes: usize,
) -> Result<Option<((u32, u32, u32), (u32, u32, u32))>> {
    if n == 0 {
        return Err(Error::Shape(
            "qsa top-k select: n == 0 (no cells to select from)".into(),
        ));
    }
    if width == 0 {
        return Err(Error::Shape(
            "qsa top-k select: width == 0 (no selection slots)".into(),
        ));
    }
    let need_scores = rows
        .checked_mul(n)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| Error::Shape(format!("qsa top-k select: scores {rows}x{n} overflows")))?;
    let need_idx = rows
        .checked_mul(width)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| {
            Error::Shape(format!(
                "qsa top-k select: out_idx {rows}x{width} overflows"
            ))
        })?;
    let need_count = rows
        .checked_mul(4)
        .ok_or_else(|| Error::Shape(format!("qsa top-k select: out_count {rows} overflows")))?;
    if scores_bytes < need_scores {
        return Err(Error::Shape(format!(
            "qsa top-k select: scores has {scores_bytes} B < {need_scores} B for {rows}x{n} f32"
        )));
    }
    if idx_bytes < need_idx {
        return Err(Error::Shape(format!(
            "qsa top-k select: out_idx has {idx_bytes} B < {need_idx} B for {rows}x{width} u32"
        )));
    }
    if count_bytes < need_count {
        return Err(Error::Shape(format!(
            "qsa top-k select: out_count has {count_bytes} B < {need_count} B for {rows} i32"
        )));
    }
    if rows == 0 {
        return Ok(None);
    }
    let ((gx, gy, gz), (bx, by, bz)) = crate::kernels::qsa_select::qsa_topk_select_launch(rows);
    let dim = |v: usize, what: &str| {
        u32::try_from(v)
            .map_err(|_| Error::Shape(format!("qsa top-k select: {what} {v} exceeds u32")))
    };
    Ok(Some((
        (dim(gx, "grid.x")?, dim(gy, "grid.y")?, dim(gz, "grid.z")?),
        (
            dim(bx, "block.x")?,
            dim(by, "block.y")?,
            dim(bz, "block.z")?,
        ),
    )))
}

/// Launch `grim_qsa_topk_select` on `rocm` (WS2a T2.2), writing top-k cell ids
/// into `out_idx` (ascending) and per-row counts into `out_count` - the device
/// buffers the attention mask builder consumes.
///
/// Gated by `GRIM_QSA_DEVICE_SELECT` (default on): with `=0` (or `false` /
/// `off` / `no`) this is a no-op and the host path is unchanged. When enabled,
/// a bad geometry is an error, never a fallback.
pub fn launch_qsa_topk_select(
    rocm: &RocmDevice,
    scores: &RocmStorage,
    out_idx: &RocmStorage,
    out_count: &RocmStorage,
    rows: usize,
    n: usize,
    width: usize,
) -> Result<()> {
    if !qsa_device_select_enabled() {
        return Ok(());
    }
    let Some((grid, block)) = qsa_topk_select_geometry(
        rows,
        n,
        width,
        scores.bytes(),
        out_idx.bytes(),
        out_count.bytes(),
    )?
    else {
        return Ok(());
    };
    let mut s = dev_ptr(scores)? as *mut std::ffi::c_void;
    let mut oi = dev_ptr(out_idx)? as *mut std::ffi::c_void;
    let mut oc = dev_ptr(out_count)? as *mut std::ffi::c_void;
    let mut n_i = i32::try_from(n)
        .map_err(|_| Error::Shape(format!("qsa top-k select: n {n} exceeds i32")))?;
    let mut w_i = i32::try_from(width)
        .map_err(|_| Error::Shape(format!("qsa top-k select: width {width} exceeds i32")))?;
    // Explicit active-stream launch: `launch_from_source` always used
    // `default_stream`, so a call inside a capture bracket was not recorded in
    // the capture graph. `qsa_select::KERNEL_SOURCE` is appended to the
    // aggregate TU, so an eager launch pre-resolves the hipFunction for
    // `launch_compute_kernel_on_stream` (see `launch_ghost_raven_on_stream`).
    launch_ghost_raven_on_stream(
        rocm,
        "grim_qsa_topk_select",
        HipDim3::new(grid.0, grid.1, grid.2),
        HipDim3::new(block.0, block.1, block.2),
        &mut [
            arg(&mut s),
            arg(&mut oi),
            arg(&mut oc),
            arg(&mut n_i),
            arg(&mut w_i),
        ],
    )?;
    Ok(())
}

#[cfg(test)]
mod qsa_select_geometry_tests {
    use super::*;

    fn geom(
        rows: usize,
        n: usize,
        width: usize,
    ) -> Result<Option<((u32, u32, u32), (u32, u32, u32))>> {
        qsa_topk_select_geometry(rows, n, width, rows * n * 4, rows * width * 4, rows * 4)
    }

    /// Zero width or zero n is refused, not silently skipped.
    #[test]
    fn zero_n_or_width_is_an_explicit_error() {
        let err = geom(4, 0, 8).unwrap_err().to_string();
        assert!(err.contains("n == 0"), "{err}");
        let err = geom(4, 128, 0).unwrap_err().to_string();
        assert!(err.contains("width == 0"), "{err}");
    }

    /// One 256-thread block per query row.
    #[test]
    fn geometry_is_one_block_per_row_of_256_threads() {
        assert_eq!(geom(7, 1000, 16).unwrap(), Some(((7, 1, 1), (256, 1, 1))));
    }

    /// Zero rows is the identity: a launch would write `out_count[0]` for a
    /// row that does not exist.
    #[test]
    fn zero_rows_is_a_no_op_not_a_launch() {
        assert_eq!(geom(0, 128, 8).unwrap(), None);
    }

    /// Each buffer must cover its declared geometry.
    #[test]
    fn undersized_buffers_are_refused() {
        let err = qsa_topk_select_geometry(4, 128, 8, 4 * 128 * 4 - 1, 4 * 8 * 4, 4 * 4)
            .unwrap_err()
            .to_string();
        assert!(err.contains("scores"), "{err}");
        let err = qsa_topk_select_geometry(4, 128, 8, 4 * 128 * 4, 4 * 8 * 4 - 1, 4 * 4)
            .unwrap_err()
            .to_string();
        assert!(err.contains("out_idx"), "{err}");
        let err = qsa_topk_select_geometry(4, 128, 8, 4 * 128 * 4, 4 * 8 * 4, 4 * 4 - 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("out_count"), "{err}");
    }

    #[test]
    fn overflowing_geometry_is_refused() {
        assert!(
            qsa_topk_select_geometry(usize::MAX, 2, 2, usize::MAX, usize::MAX, usize::MAX).is_err()
        );
    }

    #[test]
    fn device_select_defaults_on_with_explicit_opt_out() {
        assert!(qsa_device_select_enabled_for(None));
        assert!(!qsa_device_select_enabled_for(Some("0")));
        assert!(!qsa_device_select_enabled_for(Some("false")));
        assert!(!qsa_device_select_enabled_for(Some("off")));
        assert!(!qsa_device_select_enabled_for(Some("no")));
        assert!(!qsa_device_select_enabled_for(Some(" OFF ")));
        assert!(qsa_device_select_enabled_for(Some("1")));
        assert!(qsa_device_select_enabled_for(Some("true")));
        assert!(qsa_device_select_enabled_for(Some("on")));
    }
}

// ── GhostRaven QSA device-select gather-attend ───────────────────────────────

/// Host-side geometry/dispatch decision for
/// [`RocmDevice::launch_ghost_raven_qsa_gather_attend_k8v4_devidx`].
///
/// A bad geometry is an explicit error, never a silent fallback. Returns
/// `None` only for zero query rows.
fn qsa_gather_devidx_geometry(
    out_shape: &Shape,
    n_idx: usize,
    id_stride: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    q_bytes: usize,
    k8_bytes: usize,
    v4_bytes: usize,
    idx_bytes: usize,
) -> Result<Option<((u32, u32, u32), (u32, u32, u32))>> {
    if out_shape.dims().len() != 2 {
        return Err(Error::Shape(
            "qsa gather devidx: out_shape must be [seq_len, num_heads*head_dim]".into(),
        ));
    }
    let (rows, out_dim) = (out_shape.dims()[0], out_shape.dims()[1]);
    let _q_per_kv = num_heads
        .checked_div(num_kv_heads)
        .filter(|&q| num_heads % num_kv_heads == 0 && q > 0 && q <= 32)
        .ok_or_else(|| {
            Error::Shape(format!(
                "qsa gather devidx: needs 1..=32 query heads per KV head, got {num_heads}/{num_kv_heads}"
            ))
        })?;
    if head_dim == 0 || head_dim > 256 || head_dim % 32 != 0 {
        return Err(Error::Shape(format!(
            "qsa gather devidx: head_dim must be a multiple of 32 in 32..=256, got {head_dim}"
        )));
    }
    let q_dim = num_heads
        .checked_mul(head_dim)
        .ok_or_else(|| Error::Shape("qsa gather devidx: q_dim overflows".into()))?;
    if out_dim != q_dim {
        return Err(Error::Shape(format!(
            "qsa gather devidx: out_shape dim {out_dim} != {q_dim}"
        )));
    }
    if rows == 0 {
        return Ok(None);
    }
    if rows > QSA_DEVICE_SELECT_MAX_SEQ_LEN {
        return Err(Error::Shape(format!(
            "qsa gather devidx: rows {rows} exceeds capture-safe cap {QSA_DEVICE_SELECT_MAX_SEQ_LEN}"
        )));
    }
    let need_q = rows
        .checked_mul(q_dim)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| Error::Shape("qsa gather devidx: q bytes overflow".into()))?;
    let need_out = need_q;
    if id_stride < n_idx {
        return Err(Error::Shape(format!(
            "qsa gather devidx: id_stride {id_stride} < n_idx {n_idx}"
        )));
    }
    // Kernel holds the scores and cell ids in fixed 4096-entry shared arrays.
    if n_idx > 4096 {
        return Err(Error::Shape(format!(
            "qsa gather devidx: n_idx {n_idx} exceeds kernel cap 4096"
        )));
    }
    let need_idx = rows
        .checked_mul(id_stride)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| Error::Shape("qsa gather devidx: idx bytes overflow".into()))?;
    if q_bytes < need_q {
        return Err(Error::Shape(format!(
            "qsa gather devidx: q has {q_bytes} B < {need_q} B"
        )));
    }
    if idx_bytes < need_idx {
        return Err(Error::Shape(format!(
            "qsa gather devidx: idx has {idx_bytes} B < {need_idx} B for {rows}x{id_stride} ids"
        )));
    }
    let nblk = head_dim / 32;
    let min_k8 = nblk * 36;
    let min_v4 = nblk * 20;
    if k8_bytes < min_k8 || v4_bytes < min_v4 {
        return Err(Error::Shape(format!(
            "qsa gather devidx: K8V4 arena too small for one KV head (k8={k8_bytes} B < {min_k8} B, v4={v4_bytes} B < {min_v4} B)"
        )));
    }
    let u32d = |v: usize, what: &str| {
        u32::try_from(v)
            .map_err(|_| Error::Shape(format!("qsa gather devidx: {what} {v} exceeds u32")))
    };
    let i32d = |v: usize, what: &str| {
        i32::try_from(v)
            .map_err(|_| Error::Shape(format!("qsa gather devidx: {what} {v} exceeds i32")))
    };
    let _ = (need_out, i32d(n_idx, "n_idx")?);
    Ok(Some((
        (u32d(rows, "grid.x")?, u32d(num_heads, "grid.y")?, 1),
        (256, 1, 1),
    )))
}

/// Maximum `seq_len` of the capture-safe device-QSA decode chain. Persistent
/// capture scratch/output buffers are sized for this on the first eager call so
/// capture/replay never allocates (MTP uses `seq_len = 2`).
pub const QSA_DEVICE_SELECT_MAX_SEQ_LEN: usize = 8;

/// Persistent per-device output cell for the device-select gather-attend
/// launcher. The returned device pointer stays valid for the process life,
/// which is required for HIP graph capture/replay. Allocations are fail-closed
/// inside capture.
fn qsa_gather_devidx_out_cell(owner: &RocmDevice, elems: usize) -> Result<RocmStorage> {
    // Keep every allocated cell alive: a captured graph may still reference an
    // earlier pointer, so growth appends a new cell instead of replacing one.
    static CELLS: std::sync::OnceLock<std::sync::Mutex<HashMap<usize, Vec<RocmStorage>>>> =
        std::sync::OnceLock::new();
    let map = CELLS.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    let need_bytes = elems
        .checked_mul(4)
        .ok_or_else(|| Error::Shape("qsa gather devidx: out bytes overflow".into()))?;
    let cells = guard.entry(owner.ordinal).or_default();
    if !cells.iter().any(|s| s.bytes >= need_bytes) {
        if owner.is_capturing() {
            return Err(Error::Backend(
                "qsa gather devidx: output cell not preallocated before graph capture".into(),
            ));
        }
        cells.push(RocmStorage::alloc_gpu(
            &Shape::new(vec![elems]),
            DType::F32,
            &owner.allocator,
            owner.ordinal,
        )?);
    }
    let cell = cells
        .iter()
        .find(|s| s.bytes >= need_bytes)
        .expect("just ensured");
    Ok(cell.non_owning_alias())
}

impl RocmDevice {
    /// Persistent output storage backing
    /// [`Self::launch_ghost_raven_qsa_gather_attend_k8v4_devidx`]. Returned as a
    /// non-owning alias so callers can wrap it in a `Tensor` without risking a
    /// double-free (the owner lives for the process duration). Pre-sized for
    /// `QSA_DEVICE_SELECT_MAX_SEQ_LEN` rows on first eager allocation.
    pub fn qsa_gather_devidx_out_storage(&self, out_shape: &Shape) -> Result<RocmStorage> {
        let rows = out_shape.dims()[0];
        if rows > QSA_DEVICE_SELECT_MAX_SEQ_LEN {
            return Err(Error::Shape(format!(
                "qsa gather devidx: out_shape rows {rows} exceeds {QSA_DEVICE_SELECT_MAX_SEQ_LEN}"
            )));
        }
        let elems = rows
            .checked_mul(out_shape.dims()[1])
            .ok_or_else(|| Error::Shape("qsa gather devidx: out_shape overflow".into()))?
            .max(QSA_DEVICE_SELECT_MAX_SEQ_LEN.saturating_mul(out_shape.dims()[1]));
        qsa_gather_devidx_out_cell(self, elems)
    }

    /// Launch `grim_ghost_raven_qsa_gather_attend_k8v4_devidx` on this device's
    /// active (explicit) stream, consuming `idx_dev` (sorted cell ids from
    /// `grim_qsa_topk_select`, `-1` padded beyond the selected count) and
    /// returning the persistent output buffer's device pointer `[seq_len,
    /// num_heads * head_dim]` f32.
    ///
    /// `arena_k` / `arena_v` are the packed K8V4 byte arenas. No host gather
    /// and no silent fallback: invalid geometry is an error.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_ghost_raven_qsa_gather_attend_k8v4_devidx(
        &self,
        q: &dyn BackendStorage,
        arena_k: &dyn BackendStorage,
        arena_v: &dyn BackendStorage,
        idx_dev: &dyn BackendStorage,
        n_idx: usize,
        id_stride: usize,
        out_shape: &Shape,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<*mut std::ffi::c_void> {
        let q_s = as_rocm(q)?;
        let k_s = as_rocm(arena_k)?;
        let v_s = as_rocm(arena_v)?;
        let idx_s = as_rocm(idx_dev)?;
        let Some((grid, block)) = qsa_gather_devidx_geometry(
            out_shape,
            n_idx,
            id_stride,
            num_heads,
            num_kv_heads,
            head_dim,
            q_s.bytes,
            k_s.bytes,
            v_s.bytes,
            idx_s.bytes,
        )?
        else {
            return Ok(std::ptr::null_mut());
        };
        let out = self.qsa_gather_devidx_out_storage(out_shape)?;
        let mut qp = q_s
            .device_ptr
            .ok_or_else(|| Error::Backend("qsa gather devidx: q has no device ptr".into()))?;
        let mut kp = k_s
            .device_ptr
            .ok_or_else(|| Error::Backend("qsa gather devidx: arena_k has no device ptr".into()))?;
        let mut vp = v_s
            .device_ptr
            .ok_or_else(|| Error::Backend("qsa gather devidx: arena_v has no device ptr".into()))?;
        let mut ip = idx_s
            .device_ptr
            .ok_or_else(|| Error::Backend("qsa gather devidx: idx_dev has no device ptr".into()))?;
        let mut op = out
            .device_ptr
            .ok_or_else(|| Error::Backend("qsa gather devidx: out has no device ptr".into()))?;
        let mut ni = i32::try_from(n_idx)
            .map_err(|_| Error::Shape(format!("qsa gather devidx: n_idx {n_idx} exceeds i32")))?;
        let mut nh = i32::try_from(num_heads).map_err(|_| {
            Error::Shape(format!(
                "qsa gather devidx: num_heads {num_heads} exceeds i32"
            ))
        })?;
        let mut nkv = i32::try_from(num_kv_heads).map_err(|_| {
            Error::Shape(format!(
                "qsa gather devidx: num_kv_heads {num_kv_heads} exceeds i32"
            ))
        })?;
        let mut hd = i32::try_from(head_dim).map_err(|_| {
            Error::Shape(format!(
                "qsa gather devidx: head_dim {head_dim} exceeds i32"
            ))
        })?;
        let mut scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut ids = i32::try_from(id_stride).map_err(|_| {
            Error::Shape(format!(
                "qsa gather devidx: id_stride {id_stride} exceeds i32"
            ))
        })?;
        let mut params = [
            arg(&mut qp),
            arg(&mut kp),
            arg(&mut vp),
            arg(&mut ip),
            arg(&mut ni),
            arg(&mut op),
            arg(&mut nh),
            arg(&mut nkv),
            arg(&mut hd),
            arg(&mut scale),
            arg(&mut ids),
        ];
        let kernel = "grim_ghost_raven_qsa_gather_attend_k8v4_devidx";
        launch_ghost_raven_on_stream(
            self,
            kernel,
            HipDim3::new(grid.0, grid.1, grid.2),
            HipDim3::new(block.0, block.1, block.2),
            &mut params,
        )?;
        Ok(op as *mut std::ffi::c_void)
    }
}

/// Explicit-stream launcher for GhostRaven QSA kernels: the fast path resolves
/// the pre-warmed function on `active_stream()` (capture stream when capturing);
/// the first eager launch compiles from the aggregate source and populates the
/// cache. Never JIT-compiles inside a capture bracket.
fn launch_ghost_raven_on_stream(
    rocm: &RocmDevice,
    kernel: &str,
    grid: HipDim3,
    block: HipDim3,
    params: &mut [*mut std::ffi::c_void],
) -> Result<*mut std::ffi::c_void> {
    let stream = rocm.active_stream();
    match rocm.launch_compute_kernel_on_stream(kernel, grid, block, params, stream, 0) {
        Ok(p) => Ok(p),
        Err(e) if format!("{e}").contains("not pre-resolved") => {
            if rocm.is_capturing() {
                return Err(e);
            }
            rocm.launch_compute_kernel(kernel, grid, block, params)
        }
        Err(e) => Err(e),
    }
}

/// Capture-safe QSA indexer append+pool using the device length cell for `pos`.
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_qsa_append_pool_devlen(
    rocm: &RocmDevice,
    k_new: &dyn BackendStorage,
    k_tail: &dyn BackendStorage,
    k_pooled: &dyn BackendStorage,
    norm_w: Option<&dyn BackendStorage>,
    len_dev: &dyn BackendStorage,
    seq_len: usize,
    r: usize,
    idx_dim: usize,
    rotary_dim: usize,
    eps: f32,
    theta: f32,
) -> Result<*mut std::ffi::c_void> {
    if seq_len == 0 || r == 0 || idx_dim == 0 || idx_dim > 256 {
        return Err(Error::Shape(format!(
            "qsa append pool devlen: bad seq_len={seq_len} r={r} idx_dim={idx_dim}"
        )));
    }
    if rotary_dim == 0 || rotary_dim > idx_dim || rotary_dim % 2 != 0 {
        return Err(Error::Shape(format!(
            "qsa append pool devlen: rotary_dim {rotary_dim} must be even and <= idx_dim {idx_dim}"
        )));
    }
    let ptr = |t: &dyn BackendStorage, what: &str| -> Result<u64> {
        as_rocm(t)?
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("qsa append pool devlen: {what} ptr")))
    };
    let mut kp = ptr(k_new, "k_new")?;
    let mut tp = ptr(k_tail, "k_tail")?;
    let mut pp = ptr(k_pooled, "k_pooled")?;
    let mut wp = match norm_w {
        Some(w) => ptr(w, "norm_w")?,
        None => 0,
    };
    let mut lp = ptr(len_dev, "len_dev")?;
    let mut sl =
        i32::try_from(seq_len).map_err(|_| Error::Shape("qsa append pool: seq_len".into()))?;
    let mut ri = i32::try_from(r).map_err(|_| Error::Shape("qsa append pool: r".into()))?;
    let mut di =
        i32::try_from(idx_dim).map_err(|_| Error::Shape("qsa append pool: idx_dim".into()))?;
    let mut rot = i32::try_from(rotary_dim)
        .map_err(|_| Error::Shape("qsa append pool: rotary_dim".into()))?;
    let mut e = eps;
    let mut th = theta;
    launch_ghost_raven_on_stream(
        rocm,
        "grim_ghost_raven_qsa_append_pool_devlen",
        HipDim3::new(1, 1, 1),
        HipDim3::new(256, 1, 1),
        &mut [
            arg(&mut kp),
            arg(&mut tp),
            arg(&mut pp),
            arg(&mut wp),
            arg(&mut lp),
            arg(&mut sl),
            arg(&mut ri),
            arg(&mut di),
            arg(&mut rot),
            arg(&mut e),
            arg(&mut th),
        ],
    )
}

/// Capture-safe QSA indexer query RMSNorm + partial NeoX RoPE on device.
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_qsa_norm_rope_q(
    rocm: &RocmDevice,
    q_idx: &dyn BackendStorage,
    norm_w: Option<&dyn BackendStorage>,
    len_dev: &dyn BackendStorage,
    q_normed: &dyn BackendStorage,
    rows: usize,
    n_idx_h: usize,
    idx_dim: usize,
    rotary_dim: usize,
    eps: f32,
    theta: f32,
) -> Result<*mut std::ffi::c_void> {
    if rows == 0 || n_idx_h == 0 || idx_dim == 0 || idx_dim > 256 {
        return Err(Error::Shape(format!(
            "qsa norm rope q: bad rows={rows} n_idx_h={n_idx_h} idx_dim={idx_dim}"
        )));
    }
    if rotary_dim == 0 || rotary_dim > idx_dim || rotary_dim % 2 != 0 {
        return Err(Error::Shape(format!(
            "qsa norm rope q: rotary_dim {rotary_dim} must be even and <= idx_dim {idx_dim}"
        )));
    }
    let ptr = |t: &dyn BackendStorage, what: &str| -> Result<u64> {
        as_rocm(t)?
            .device_ptr
            .ok_or_else(|| Error::Backend(format!("qsa norm rope q: {what} ptr")))
    };
    let mut qp = ptr(q_idx, "q_idx")?;
    let mut wp = match norm_w {
        Some(w) => ptr(w, "norm_w")?,
        None => 0,
    };
    let mut lp = ptr(len_dev, "len_dev")?;
    let mut op = ptr(q_normed, "q_normed")?;
    let mut sr = i32::try_from(rows).map_err(|_| Error::Shape("qsa norm rope q: rows".into()))?;
    let mut nh =
        i32::try_from(n_idx_h).map_err(|_| Error::Shape("qsa norm rope q: n_idx_h".into()))?;
    let mut di =
        i32::try_from(idx_dim).map_err(|_| Error::Shape("qsa norm rope q: idx_dim".into()))?;
    let mut rot = i32::try_from(rotary_dim)
        .map_err(|_| Error::Shape("qsa norm rope q: rotary_dim".into()))?;
    let mut e = eps;
    let mut th = theta;
    launch_ghost_raven_on_stream(
        rocm,
        "grim_ghost_raven_qsa_norm_rope_q",
        HipDim3::new(rows as u32, n_idx_h as u32, 1),
        HipDim3::new(256, 1, 1),
        &mut [
            arg(&mut qp),
            arg(&mut wp),
            arg(&mut lp),
            arg(&mut op),
            arg(&mut sr),
            arg(&mut nh),
            arg(&mut di),
            arg(&mut rot),
            arg(&mut e),
            arg(&mut th),
        ],
    )
}

/// Launch `grim_ghost_raven_qsa_index_score_devlen` on the active explicit
/// stream. `max_blocks` / `score_stride` are capacity-derived fixed scalars,
/// while the per-row complete-block count comes from `len_dev` so a captured
/// graph stays correct as the context grows on replay.
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_qsa_index_score_devlen(
    rocm: &RocmDevice,
    keys: &dyn BackendStorage,
    q_rows: &dyn BackendStorage,
    scores: &dyn BackendStorage,
    len_dev: &dyn BackendStorage,
    seq_len: usize,
    max_blocks: usize,
    score_stride: usize,
    r: usize,
    idx_dim: usize,
    n_idx_h: usize,
) -> Result<*mut std::ffi::c_void> {
    if seq_len == 0
        || max_blocks == 0
        || score_stride < max_blocks
        || r == 0
        || idx_dim == 0
        || idx_dim > 256
        || n_idx_h == 0
    {
        return Err(Error::Shape(format!(
            "qsa index score devlen: bad geometry seq_len={seq_len} max_blocks={max_blocks} \
             score_stride={score_stride} r={r} idx_dim={idx_dim} n_idx_h={n_idx_h}"
        )));
    }
    let need_keys = max_blocks
        .checked_mul(idx_dim)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| Error::Shape("qsa index score devlen: keys overflow".into()))?;
    let need_q = seq_len
        .checked_mul(n_idx_h)
        .and_then(|v| v.checked_mul(idx_dim))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| Error::Shape("qsa index score devlen: q_rows overflow".into()))?;
    let need_scores = seq_len
        .checked_mul(score_stride)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| Error::Shape("qsa index score devlen: scores overflow".into()))?;
    let ptr = |t: &dyn BackendStorage, what: &str, need: usize| -> Result<u64> {
        let rs = as_rocm(t)?;
        if rs.bytes < need {
            return Err(Error::Shape(format!(
                "qsa index score devlen: {what} {} B < {need} B",
                rs.bytes
            )));
        }
        rs.device_ptr
            .ok_or_else(|| Error::Backend(format!("qsa index score devlen: {what} ptr")))
    };
    let mut kp = ptr(keys, "keys", need_keys)?;
    let mut qp = ptr(q_rows, "q_rows", need_q)?;
    let mut sp = ptr(scores, "scores", need_scores)?;
    let mut lp = ptr(len_dev, "len_dev", 4)?;
    let mut sl = i32::try_from(seq_len)
        .map_err(|_| Error::Shape("qsa index score devlen: seq_len exceeds i32".into()))?;
    let mut ss = i32::try_from(score_stride)
        .map_err(|_| Error::Shape("qsa index score devlen: score_stride exceeds i32".into()))?;
    let mut ri = i32::try_from(r)
        .map_err(|_| Error::Shape("qsa index score devlen: r exceeds i32".into()))?;
    let mut di = i32::try_from(idx_dim)
        .map_err(|_| Error::Shape("qsa index score devlen: idx_dim exceeds i32".into()))?;
    let mut nh = i32::try_from(n_idx_h)
        .map_err(|_| Error::Shape("qsa index score devlen: n_idx_h exceeds i32".into()))?;
    let grid_x = u32::try_from(max_blocks)
        .map_err(|_| Error::Shape("qsa index score devlen: grid.x exceeds u32".into()))?;
    let grid_y = u32::try_from(seq_len)
        .map_err(|_| Error::Shape("qsa index score devlen: grid.y exceeds u32".into()))?;
    launch_ghost_raven_on_stream(
        rocm,
        "grim_ghost_raven_qsa_index_score_devlen",
        HipDim3::new(grid_x, grid_y, 1),
        HipDim3::new(32, 1, 1),
        &mut [
            arg(&mut kp),
            arg(&mut qp),
            arg(&mut sp),
            arg(&mut lp),
            arg(&mut sl),
            arg(&mut ss),
            arg(&mut ri),
            arg(&mut di),
            arg(&mut nh),
        ],
    )
}

/// Kernel caps of `grim_ghost_raven_qsa_block_topk_devlen`: at most 512 picked
/// blocks (`s_sel_blocks[512]`) and at most 16384 scanned complete blocks
/// (`picked[512]` u32 bits). `score_stride` is the launch-time upper bound on
/// `complete = n_kv / r`, which is read from `len_dev` at replay time.
fn qsa_block_topk_caps_ok(score_stride: usize, top_k: usize, r: usize) -> bool {
    r > 0 && top_k / r <= 512 && score_stride <= 16384
}

/// Launch `grim_ghost_raven_qsa_block_topk_devlen` on the active explicit
/// stream: exact `select_compression_indices` block-level top-k + tail, reading
/// `q_pos` from `len_dev` and `-1`-padding the `[seq_len, width]` output slots.
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_qsa_block_topk_devlen(
    rocm: &RocmDevice,
    scores: &dyn BackendStorage,
    len_dev: &dyn BackendStorage,
    out_idx: &dyn BackendStorage,
    out_count: &dyn BackendStorage,
    seq_len: usize,
    score_stride: usize,
    width: usize,
    top_k: usize,
    r: usize,
) -> Result<*mut std::ffi::c_void> {
    if seq_len == 0 || score_stride == 0 || width == 0 || top_k == 0 || r == 0 {
        return Err(Error::Shape(format!(
            "qsa block topk devlen: bad geometry seq_len={seq_len} score_stride={score_stride} \
             width={width} top_k={top_k} r={r}"
        )));
    }
    if !qsa_block_topk_caps_ok(score_stride, top_k, r) {
        return Err(Error::Shape(format!(
            "qsa block topk devlen: top_k/r={} > 512 or complete bound score_stride={score_stride} > 16384 \
             (silent truncation is not permitted)",
            top_k / r.max(1)
        )));
    }
    let need_scores = seq_len
        .checked_mul(score_stride)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| Error::Shape("qsa block topk devlen: scores overflow".into()))?;
    let need_idx = seq_len
        .checked_mul(width)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| Error::Shape("qsa block topk devlen: out_idx overflow".into()))?;
    let need_count = seq_len
        .checked_mul(4)
        .ok_or_else(|| Error::Shape("qsa block topk devlen: out_count overflow".into()))?;
    let ptr = |t: &dyn BackendStorage, what: &str, need: usize| -> Result<u64> {
        let rs = as_rocm(t)?;
        if rs.bytes < need {
            return Err(Error::Shape(format!(
                "qsa block topk devlen: {what} {} B < {need} B",
                rs.bytes
            )));
        }
        rs.device_ptr
            .ok_or_else(|| Error::Backend(format!("qsa block topk devlen: {what} ptr")))
    };
    let mut sp = ptr(scores, "scores", need_scores)?;
    let mut lp = ptr(len_dev, "len_dev", 4)?;
    let mut ip = ptr(out_idx, "out_idx", need_idx)?;
    let mut cp = ptr(out_count, "out_count", need_count)?;
    let mut sl = i32::try_from(seq_len)
        .map_err(|_| Error::Shape("qsa block topk devlen: seq_len exceeds i32".into()))?;
    let mut ss = i32::try_from(score_stride)
        .map_err(|_| Error::Shape("qsa block topk devlen: score_stride exceeds i32".into()))?;
    let mut w = i32::try_from(width)
        .map_err(|_| Error::Shape("qsa block topk devlen: width exceeds i32".into()))?;
    let mut tk = i32::try_from(top_k)
        .map_err(|_| Error::Shape("qsa block topk devlen: top_k exceeds i32".into()))?;
    let mut ri = i32::try_from(r)
        .map_err(|_| Error::Shape("qsa block topk devlen: r exceeds i32".into()))?;
    let grid_y = u32::try_from(seq_len)
        .map_err(|_| Error::Shape("qsa block topk devlen: grid.y exceeds u32".into()))?;
    launch_ghost_raven_on_stream(
        rocm,
        "grim_ghost_raven_qsa_block_topk_devlen",
        HipDim3::new(1, grid_y, 1),
        HipDim3::new(256, 1, 1),
        &mut [
            arg(&mut sp),
            arg(&mut lp),
            arg(&mut ip),
            arg(&mut cp),
            arg(&mut sl),
            arg(&mut ss),
            arg(&mut w),
            arg(&mut tk),
            arg(&mut ri),
        ],
    )
}

#[cfg(test)]
mod qsa_gather_devidx_geometry_tests {
    use super::*;

    fn geom(
        rows: usize,
        n_idx: usize,
        heads: usize,
        kv_heads: usize,
        hd: usize,
    ) -> Result<Option<((u32, u32, u32), (u32, u32, u32))>> {
        let q = rows * heads * hd * 4;
        let k8 = kv_heads * (hd / 32) * 36;
        let v4 = kv_heads * (hd / 32) * 20;
        qsa_gather_devidx_geometry(
            &Shape::new(vec![rows, heads * hd]),
            n_idx,
            n_idx,
            heads,
            kv_heads,
            hd,
            q,
            k8,
            v4,
            rows * n_idx * 4,
        )
    }

    #[test]
    fn qwen4_decode_geometry_is_one_block_per_query_head() {
        // One 256-thread block per (row, head): sequential dot/softmax aligned
        // with the host oracle, one output channel per thread.
        assert_eq!(
            geom(1, 2051, 24, 2, 256).unwrap(),
            Some(((1, 24, 1), (256, 1, 1)))
        );
        assert_eq!(
            geom(2, 2051, 16, 2, 256).unwrap(),
            Some(((2, 16, 1), (256, 1, 1)))
        );
    }

    #[test]
    fn zero_rows_is_an_identity() {
        assert_eq!(geom(0, 64, 16, 2, 256).unwrap(), None);
    }

    #[test]
    fn bad_geometry_is_an_explicit_error() {
        assert!(geom(1, 64, 24, 0, 256).is_err());
        assert!(geom(1, 64, 17, 2, 256).is_err());
        assert!(geom(1, 64, 24, 2, 512).is_err());
        assert!(geom(1, 4097, 16, 2, 256).is_err());
        assert!(geom(9, 64, 16, 2, 256).is_err());
        assert!(geom(1, 64, 24, 2, 17).is_err());
        let err = qsa_gather_devidx_geometry(
            &Shape::new(vec![2, 16 * 256]),
            64,
            32,
            16,
            2,
            256,
            2 * 16 * 256 * 4,
            2 * 8 * 36,
            2 * 8 * 20,
            2 * 32 * 4,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("id_stride"), "{err}");
    }

    #[test]
    fn block_topk_caps_reject_silent_truncation() {
        // Qwen4 block_budget = 2048/4 = 512, score_stride <= 16384.
        assert!(qsa_block_topk_caps_ok(16384, 2048, 4));
        assert!(!qsa_block_topk_caps_ok(16384, 2052, 4)); // 513 blocks
        assert!(!qsa_block_topk_caps_ok(16385, 2048, 4)); // > 16384 complete
        assert!(!qsa_block_topk_caps_ok(1024, 2048, 0));
    }
}

#[cfg(test)]
mod dup_trace_dtype_tests {
    use super::moe_dup_trace_dtypes_ok;
    use grim_tensor::dtype::{ArithType, DType, Storage};

    #[test]
    fn dup_trace_accepts_only_four_byte_native_bit_patterns() {
        let ids = DType {
            arith: ArithType::U32,
            storage: Storage::Native,
        };
        // The model path uploads the map as F32 bits; the kernel tests as U32.
        assert!(moe_dup_trace_dtypes_ok(ids.clone(), DType::F32));
        assert!(moe_dup_trace_dtypes_ok(ids.clone(), DType::U32));
        // Expert ids are decoded as u32 only.
        assert!(!moe_dup_trace_dtypes_ok(DType::F32, DType::F32));
        assert!(!moe_dup_trace_dtypes_ok(DType::U8, DType::F32));
        // The map must be a 4-byte bit pattern.
        assert!(!moe_dup_trace_dtypes_ok(ids.clone(), DType::U8));
        assert!(!moe_dup_trace_dtypes_ok(ids.clone(), DType::F16));
        // Non-native storage is not a plain bit pattern even at U32/F32.
        let packed = DType {
            arith: ArithType::U32,
            storage: Storage::WNA16,
        };
        assert!(!moe_dup_trace_dtypes_ok(packed.clone(), DType::F32));
        assert!(!moe_dup_trace_dtypes_ok(ids, packed));
    }
}

/// Persistent per-device scalar cell for the eager k8v4 split-K attention's
/// `total` argument. Allocated once per ordinal, refreshed per call through
/// `write_host_f32` (pinned H2D staging) — replaces the per-call alloc +
/// blocking 4-byte `hipMemcpy` the call site used to pay (D2D-first
/// contract, 2026-12-23 audit). The cell only grows the process by 4 bytes
/// per device ever seen.
fn k8v4_total_cell(
    owner: &RocmDevice,
    ord: usize,
) -> Result<std::sync::MutexGuard<'static, HashMap<usize, RocmStorage>>> {
    static CELLS: std::sync::OnceLock<std::sync::Mutex<HashMap<usize, RocmStorage>>> =
        std::sync::OnceLock::new();
    let map = CELLS.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    if !guard.contains_key(&ord) {
        let cell = RocmStorage::alloc_gpu(
            &Shape::new(vec![1]),
            grim_tensor::DType::F32,
            &owner.allocator,
            ord,
        )?;
        // Entries are never removed: the returned handle stays valid for the
        // life of the guard (and the process).
        guard.insert(ord, cell);
    }
    Ok(guard)
}
