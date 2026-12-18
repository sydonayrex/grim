//! FlashDecoding launchers, split-count heuristic and block-dim autotune.

use std::ffi::c_void;
use std::sync::Mutex;

/// Bucket a KV length to the next power of two (max 65536) for autotune keys.
/// Keys built from the raw length miss on every decode token, so the tuner
/// re-sweeps and rewrites its cache on each step.
pub(crate) fn bucket_kv_len(kv: usize) -> usize {
    kv.clamp(1, 1 << 16).next_power_of_two().min(1 << 16)
}

/// Pure core of [`attn_deterministic`]: `GRIM_ATTN_DETERMINISTIC=1` (or
/// `true`) pins the split count, and so does an enabled MTP mode
/// (`GRIM_MTP` set to anything but `off`, matching `qwen35_mtp_mode`).
pub(crate) fn attn_deterministic_from(explicit: Option<&str>, mtp: Option<&str>) -> bool {
    let explicit_on = explicit
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let mtp_on = mtp
        .map(|v| !v.eq_ignore_ascii_case("off"))
        .unwrap_or(false);
    explicit_on || mtp_on
}

/// Policy-aware core: a `Some(det_under_mtp)` comes from the installed
/// small-M family policy, `None` falls back to the historical env rule.
pub(crate) fn attn_deterministic_with(
    policy: Option<bool>,
    explicit: Option<&str>,
    mtp: Option<&str>,
) -> bool {
    let explicit_on = explicit
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let mtp_on = mtp
        .map(|v| !v.eq_ignore_ascii_case("off"))
        .unwrap_or(false);
    match policy {
        Some(det_under_mtp) => explicit_on || (det_under_mtp && mtp_on),
        None => attn_deterministic_from(explicit, mtp),
    }
}

/// Whether FlashDecoding must use the static split heuristic.
///
/// The autotune cache is keyed by a KV bucket, not the exact KV length, so a
/// split recorded at one length can be served at another. Inside an MTP
/// verify window the same row must be bit-equal to plain M=1 decode at the
/// same position, which requires the split count (and therefore the merge
/// reduction order) to be a pure function of the KV length.
///
/// Small-M policy (T2): resettable, no `OnceLock`; the family policy decides
/// whether determinism applies under MTP, and an explicit env still forces it.
fn attn_deterministic() -> bool {
    attn_deterministic_with(
        grim_core::small_m::current_family_params().map(|f| f.attn_deterministic_under_mtp),
        std::env::var("GRIM_ATTN_DETERMINISTIC").ok().as_deref(),
        std::env::var("GRIM_MTP").ok().as_deref(),
    )
}

#[cfg(test)]
mod small_m_attn_tests {
    use super::attn_deterministic_with;

    #[test]
    fn policy_decides_determinism_under_mtp() {
        // Policy on + MTP on -> deterministic; policy on + no MTP -> not.
        assert!(attn_deterministic_with(Some(true), None, Some("on")));
        assert!(!attn_deterministic_with(Some(true), None, None));
        // Policy off disables it even under MTP.
        assert!(!attn_deterministic_with(Some(false), None, Some("on")));
        // An explicit env still forces it.
        assert!(attn_deterministic_with(Some(false), Some("1"), None));
        // No policy -> historical env rule.
        assert!(attn_deterministic_with(None, None, Some("2")));
        assert!(!attn_deterministic_with(None, None, Some("off")));
        assert!(attn_deterministic_with(None, Some("true"), None));
    }
}

use grim_tensor::Shape;
use grim_tensor::error::{Error, Result};

use crate::device::roc_device::RocmDevice;
use crate::memory::storage::RocmStorage;
use crate::{HipDim3, arg, dev_ptr, dtype_f32, hipStreamSynchronize, hipSuccess};

impl RocmDevice {
    /// Launch FlashDecoding (Split-KV Parallel Attention) across sequence chunks + merge reduction.
    pub fn launch_flash_decode(
        &self,
        q_storage: &RocmStorage,
        k_storage: &RocmStorage,
        v_storage: &RocmStorage,
        out_storage: &RocmStorage,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        kv_seq_len: usize,
        num_splits: usize,
    ) -> Result<*mut c_void> {
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let q_ptr = q_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("flash_decode: q has no device ptr".into()))?;
        let k_ptr = k_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("flash_decode: k has no device ptr".into()))?;
        let v_ptr = v_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("flash_decode: v has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("flash_decode: out has no device ptr".into()))?;

        let num_splits = num_splits.max(1);
        let mid_out_storage = RocmStorage::alloc_gpu(
            &Shape::new(vec![num_splits, num_heads, head_dim]),
            dtype_f32(),
            &self.allocator,
            self.ordinal,
        )?;
        let mid_max_storage = RocmStorage::alloc_gpu(
            &Shape::new(vec![num_splits, num_heads]),
            dtype_f32(),
            &self.allocator,
            self.ordinal,
        )?;
        let mid_sum_storage = RocmStorage::alloc_gpu(
            &Shape::new(vec![num_splits, num_heads]),
            dtype_f32(),
            &self.allocator,
            self.ordinal,
        )?;

        let mut mid_out_ptr = dev_ptr(&mid_out_storage)?;
        let mut mid_max_ptr = dev_ptr(&mid_max_storage)?;
        let mut mid_sum_ptr = dev_ptr(&mid_sum_storage)?;

        let block_dim = HipDim3::new(head_dim.max(32).next_power_of_two() as u32, 1, 1);
        let grid_stage1 = HipDim3::new(num_heads as u32, num_splits as u32, 1);

        let mut qptr = q_ptr;
        let mut kptr = k_ptr;
        let mut vptr = v_ptr;
        let mut nh = num_heads as i32;
        let mut nkvh = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut slen = kv_seq_len as i32;
        let mut nsplits = num_splits as i32;
        let mut inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();

        // Stage 1
        let lds_stage1_bytes = (head_dim + block_dim.x as usize) * std::mem::size_of::<f32>();
        self.launch_compute_kernel_with_solution(
            "grim_flash_decode_stage1",
            grid_stage1,
            block_dim,
            &mut [
                arg(&mut qptr),
                arg(&mut kptr),
                arg(&mut vptr),
                arg(&mut mid_out_ptr),
                arg(&mut mid_max_ptr),
                arg(&mut mid_sum_ptr),
                arg(&mut nh),
                arg(&mut nkvh),
                arg(&mut hd),
                arg(&mut slen),
                arg(&mut nsplits),
                arg(&mut inv_sqrt_d),
            ],
            None,
            lds_stage1_bytes,
        )?;

        // Stage 2
        let grid_stage2 = HipDim3::new(num_heads as u32, 1, 1);
        let mut optr = out_ptr;
        self.launch_compute_kernel(
            "grim_flash_decode_stage2",
            grid_stage2,
            block_dim,
            &mut [
                arg(&mut mid_out_ptr),
                arg(&mut mid_max_ptr),
                arg(&mut mid_sum_ptr),
                arg(&mut optr),
                arg(&mut nh),
                arg(&mut hd),
                arg(&mut nsplits),
            ],
        )
    }

    /// Launch DeepSeek Multi-Head Latent Attention (MLA) Matrix-Absorbed Decode.
    pub fn launch_mla_absorbed_decode(
        &self,
        q_absorbed: &RocmStorage,
        q_rope: &RocmStorage,
        kv_cache: &RocmStorage,
        w_uv: Option<&RocmStorage>,
        out: &RocmStorage,
        num_heads: usize,
        kv_lora_rank: usize,
        qk_rope_dim: usize,
        v_head_dim: usize,
        seq_len: usize,
        w_uv_offset_words: usize,
        w_uv_head_stride_words: usize,
        live_len: Option<&RocmStorage>,
    ) -> Result<*mut c_void> {
        let inv_sqrt_d = 1.0f32 / ((kv_lora_rank + qk_rope_dim) as f32).sqrt();
        self.launch_mla_absorbed_decode_scaled(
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
            live_len,
            inv_sqrt_d,
        )
    }

    /// [`Self::launch_mla_absorbed_decode`] with a caller-supplied softmax
    /// denominator.
    ///
    /// The default derives it from the latent width as `1/sqrt(rank + rope_d)`,
    /// which is right only when the query's post-RoPE scale matches the latent
    /// width. A model whose attention scale is set elsewhere — Xing4.0 folds a
    /// YaRN `attention_factor^2` against the *nope+rope* width — needs its own
    /// value. Doing that with a separate `mul_scalar` pass over q needs a
    /// kernel that is issued for the first time inside the capture bracket,
    /// which deadlocks the capture; scaling inside the kernel needs nothing new.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mla_absorbed_decode_scaled(
        &self,
        q_absorbed: &RocmStorage,
        q_rope: &RocmStorage,
        kv_cache: &RocmStorage,
        w_uv: Option<&RocmStorage>,
        out: &RocmStorage,
        num_heads: usize,
        kv_lora_rank: usize,
        qk_rope_dim: usize,
        v_head_dim: usize,
        seq_len: usize,
        w_uv_offset_words: usize,
        w_uv_head_stride_words: usize,
        live_len: Option<&RocmStorage>,
        inv_sqrt_d: f32,
    ) -> Result<*mut c_void> {
        let q_abs_ptr = q_absorbed.device_ptr.ok_or_else(|| {
            Error::Backend("mla_absorbed_decode: q_absorbed has no device ptr".into())
        })?;
        let q_rope_ptr = q_rope.device_ptr.ok_or_else(|| {
            Error::Backend("mla_absorbed_decode: q_rope has no device ptr".into())
        })?;
        let kv_ptr = kv_cache.device_ptr.ok_or_else(|| {
            Error::Backend("mla_absorbed_decode: kv_cache has no device ptr".into())
        })?;
        let out_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("mla_absorbed_decode: out has no device ptr".into()))?;
        let w_uv_ptr = w_uv.and_then(|s| s.device_ptr).unwrap_or(0);
        let has_w_uv = if w_uv.is_some() { 1i32 } else { 0i32 };

        let block_dim = HipDim3::new(256, 1, 1);
        let grid_dim = HipDim3::new(num_heads as u32, 1, 1);

        let mut qabsptr = q_abs_ptr;
        let mut qropeptr = q_rope_ptr;
        let mut kvptr = kv_ptr;
        let mut wuvptr = w_uv_ptr;
        let mut optr = out_ptr;
        let mut nh = num_heads as i32;
        let mut lora_r = kv_lora_rank as i32;
        let mut rope_d = qk_rope_dim as i32;
        let mut v_dim = v_head_dim as i32;
        let mut slen = seq_len as i32;
        let mut inv_sqrt = inv_sqrt_d;
        let mut has_w = has_w_uv;
        let mut w_off = w_uv_offset_words as i32;
        let mut w_stride = w_uv_head_stride_words as i32;
        let mut live_ptr: *mut c_void = match live_len {
            Some(st) => st.device_ptr.ok_or_else(|| {
                Error::Backend("mla_absorbed_decode: live_len has no device ptr".into())
            })? as *mut c_void,
            None => std::ptr::null_mut(),
        };

        let lds_bytes = 256 * std::mem::size_of::<f32>();
        self.launch_compute_kernel_with_solution(
            "grim_mla_absorbed_decode",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut qabsptr),
                arg(&mut qropeptr),
                arg(&mut kvptr),
                arg(&mut wuvptr),
                arg(&mut optr),
                arg(&mut nh),
                arg(&mut lora_r),
                arg(&mut rope_d),
                arg(&mut v_dim),
                arg(&mut slen),
                arg(&mut inv_sqrt),
                arg(&mut has_w),
                arg(&mut w_off),
                arg(&mut w_stride),
                arg(&mut live_ptr),
            ],
            None,
            lds_bytes,
        )
    }

    /// Launch DeepSeek V3.2 / V4.1 Flash sparse indexer scoring kernel.
    pub fn launch_sparse_index_score(
        &self,
        q_idx: &RocmStorage,
        w_idx: &RocmStorage,
        k_idx: &RocmStorage,
        scores: &RocmStorage,
        seq_len: usize,
        h_idx: usize,
        d_idx: usize,
    ) -> Result<*mut c_void> {
        let q_ptr = q_idx
            .device_ptr
            .ok_or_else(|| Error::Backend("sparse_index_score: q_idx has no device ptr".into()))?;
        let w_ptr = w_idx
            .device_ptr
            .ok_or_else(|| Error::Backend("sparse_index_score: w_idx has no device ptr".into()))?;
        let k_ptr = k_idx
            .device_ptr
            .ok_or_else(|| Error::Backend("sparse_index_score: k_idx has no device ptr".into()))?;
        let s_ptr = scores
            .device_ptr
            .ok_or_else(|| Error::Backend("sparse_index_score: scores has no device ptr".into()))?;

        let block_threads = 256u32;
        let grid_blocks = ((seq_len as u32) + block_threads - 1) / block_threads;
        let block_dim = HipDim3::new(block_threads, 1, 1);
        let grid_dim = HipDim3::new(grid_blocks.max(1), 1, 1);

        let mut qptr = q_ptr;
        let mut wptr = w_ptr;
        let mut kptr = k_ptr;
        let mut sptr = s_ptr;
        let mut slen = seq_len as i32;
        let mut h = h_idx as i32;
        let mut d = d_idx as i32;

        self.launch_compute_kernel_with_solution(
            "grim_sparse_index_score",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut qptr),
                arg(&mut wptr),
                arg(&mut kptr),
                arg(&mut sptr),
                arg(&mut slen),
                arg(&mut h),
                arg(&mut d),
            ],
            None,
            0,
        )
    }

    /// Launch DeepSeek MLA Matrix-Absorbed Indexed Decode kernel.
    pub fn launch_mla_absorbed_indexed_decode(
        &self,
        q_absorbed: &RocmStorage,
        q_rope: &RocmStorage,
        kv_cache: &RocmStorage,
        indices: &RocmStorage,
        out: &RocmStorage,
        num_heads: usize,
        kv_lora_rank: usize,
        qk_rope_dim: usize,
        top_k: usize,
    ) -> Result<*mut c_void> {
        let q_abs_ptr = q_absorbed.device_ptr.ok_or_else(|| {
            Error::Backend("mla_absorbed_indexed_decode: q_absorbed has no device ptr".into())
        })?;
        let q_rope_ptr = q_rope.device_ptr.ok_or_else(|| {
            Error::Backend("mla_absorbed_indexed_decode: q_rope has no device ptr".into())
        })?;
        let kv_ptr = kv_cache.device_ptr.ok_or_else(|| {
            Error::Backend("mla_absorbed_indexed_decode: kv_cache has no device ptr".into())
        })?;
        let idx_ptr = indices.device_ptr.ok_or_else(|| {
            Error::Backend("mla_absorbed_indexed_decode: indices has no device ptr".into())
        })?;
        let out_ptr = out.device_ptr.ok_or_else(|| {
            Error::Backend("mla_absorbed_indexed_decode: out has no device ptr".into())
        })?;

        let block_dim = HipDim3::new(256, 1, 1);
        let grid_dim = HipDim3::new(num_heads as u32, 1, 1);

        let mut qabsptr = q_abs_ptr;
        let mut qropeptr = q_rope_ptr;
        let mut kvptr = kv_ptr;
        let mut idxptr = idx_ptr;
        let mut optr = out_ptr;
        let mut nh = num_heads as i32;
        let mut lora_r = kv_lora_rank as i32;
        let mut rope_d = qk_rope_dim as i32;
        let mut k = top_k as i32;
        let mut inv_sqrt = 1.0f32 / ((kv_lora_rank + qk_rope_dim) as f32).sqrt();

        let lds_bytes = 256 * std::mem::size_of::<f32>();
        self.launch_compute_kernel_with_solution(
            "grim_mla_absorbed_indexed_decode",
            grid_dim,
            block_dim,
            &mut [
                arg(&mut qabsptr),
                arg(&mut qropeptr),
                arg(&mut kvptr),
                arg(&mut idxptr),
                arg(&mut optr),
                arg(&mut nh),
                arg(&mut lora_r),
                arg(&mut rope_d),
                arg(&mut k),
                arg(&mut inv_sqrt),
            ],
            None,
            lds_bytes,
        )
    }

    /// Minimum KV sequence length to trigger Split-KV FlashDecoding.
    /// Can be overridden via `GRIM_FLASH_DECODE_MIN_KV`.
    /// Defaults to 256 for RDNA3/4 (gfx11/gfx12) and 512 for other architectures.
    pub(crate) fn flash_decode_min_kv(&self) -> usize {
        if let Ok(v) = std::env::var("GRIM_FLASH_DECODE_MIN_KV") {
            if let Ok(parsed) = v.parse::<usize>() {
                return parsed;
            }
        }
        if self.is_rdna34 { 256 } else { 512 }
    }

    /// Split-KV count for FlashDecoding: consult the autotuner (persisted in `.autotune_cache/{gpu_target}.json`) keyed by `(num_heads, head_dim, kv_len)`; on miss return the static heuristic.
    /// With `GRIM_ATTENTION_AUTOTUNE=1` (and outside stream capture), a miss instead benchmarks candidate split counts with real.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flash_decode_split_count(
        &self,
        q_s: &RocmStorage,
        k_s: &RocmStorage,
        v_s: &RocmStorage,
        out: &RocmStorage,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        kv_seq_len: usize,
    ) -> usize {
        let heuristic = (kv_seq_len / 256).clamp(2, 64);
        // Deterministic under MTP: no autotune lookup, no autotune record -
        // the split count must depend on the KV length alone (see
        // `attn_deterministic`).
        if attn_deterministic() {
            return heuristic;
        }
        let arch_leak: &'static str = self.intern_str(&self.gpu_target);
        let key = crate::autotune::KernelKey {
            kernel: "grim_flash_decode",
            gpu_arch: arch_leak,
            m: num_heads,
            n: head_dim,
            k: bucket_kv_len(kv_seq_len),
        };
        // Lookup under the lock only: the benchmark below must not hold it,
        // or every other attention call on this device blocks for the whole
        // sweep (it used to keep the guard until the record at the end).
        let cached = match self.autotuner.lock() {
            Ok(tuner) => tuner.lookup(key).map(|cfg| cfg.tile_kv.max(1) as usize),
            Err(_) => return heuristic,
        };
        if let Some(v) = cached {
            return v;
        }
        let tune_enabled = std::env::var("GRIM_ATTENTION_AUTOTUNE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        if !tune_enabled || self.active_capture_stream().is_some() {
            return heuristic;
        }

        // Bench candidate splits: real launches on the active stream, timed wall-clock (launch + synchronize).
        // Each candidate runs 3 iterations after 1 warmup; the minimum wins.
        let mut candidates: Vec<usize> = [2usize, 4, 8, 16, 32, 64]
            .into_iter()
            .filter(|&s| s <= kv_seq_len.max(2))
            .collect();
        if !candidates.contains(&heuristic) {
            candidates.push(heuristic);
        }
        let mut best = (heuristic, f64::INFINITY);
        for &splits in &candidates {
            let mut best_ms = f64::INFINITY;
            for iter in 0..4 {
                // ONE launch per iteration: the old body launched twice (an
                // untimed launch before the timer), doubling tuning cost.
                let t = std::time::Instant::now();
                if let Err(e) = self.launch_flash_decode(
                    q_s,
                    k_s,
                    v_s,
                    out,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    kv_seq_len,
                    splits,
                ) {
                    // A failing candidate (e.g. LDS overflow at high split
                    // counts) is simply not viable; skip it.
                    let _ = e;
                    best_ms = f64::INFINITY;
                    break;
                }
                let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
                let stream = self.active_stream();
                if unsafe { hipStreamSynchronize(stream) } != hipSuccess {
                    best_ms = f64::INFINITY;
                    break;
                }
                let ms = t.elapsed().as_secs_f64() * 1e3;
                if iter == 0 {
                    continue; // warmup
                }
                best_ms = best_ms.min(ms);
            }
            if best_ms < best.1 {
                best = (splits, best_ms);
            }
        }
        if best.1.is_finite() {
            let cfg = crate::autotune::AutotuneConfig {
                block_dim: 256,
                tile_kv: best.0 as u32,
                grid_stride: 1,
                cycles_per_invocation: (best.1 * 1e6) as u64,
                spec_gamma: 4,
                spec_acceptance_threshold: 0.6,
                spec_alpha: 0.0,
                split_k: 0,
                arm: 0,
            };
            // Record under a short-lived lock, then persist outside it.
            if let Ok(mut tuner) = self.autotuner.lock() {
                let _ = tuner.record(key, cfg);
            }
            let _ = self.save_autotune_cache(std::path::Path::new(&format!(
                ".autotune_cache/{}.json",
                self.gpu_target
            )));
            best.0
        } else {
            heuristic
        }
    }

    /// WI-X5: RECORD side of the attention block-dim autotuner, shared by the dense `grim_qkv_attention` lookup (`qkv_attention`) and the paged `grim_qkv_attention_paged` launch sites.
    /// Callers consult `tuner.lookup(key)` FIRST; this helper runs only on a cache miss so the hot.
    pub(crate) fn autotune_attention_block_dim(
        &self,
        key: crate::autotune::KernelKey,
        fallback_block_dim: u32,
        kv_seq_len: usize,
        min_kv_len: usize,
        mut launch_one: impl FnMut(u32) -> Result<()>,
    ) -> Option<u32> {
        let tune_enabled = std::env::var("GRIM_ATTENTION_AUTOTUNE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        if !tune_enabled || self.active_capture_stream().is_some() || kv_seq_len < min_kv_len {
            return None;
        }
        // Double-check under the tuner lock: another thread may have recorded
        // this key between the caller's lookup miss and this sweep.
        if let Ok(tuner) = self.autotuner.lock() {
            if tuner.lookup(key).is_some() {
                return None;
            }
        }
        // At most one sweep attempt per key per process. A failed sweep also
        // lands here — retrying every call would stall the decode loop.
        static SWEPT_KEYS: std::sync::OnceLock<Mutex<std::collections::HashSet<u64>>> =
            std::sync::OnceLock::new();
        let swept = SWEPT_KEYS.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
        let key_hash = seahash::hash(
            format!(
                "{}|{}|{}|{}|{}",
                key.kernel, key.gpu_arch, key.m, key.n, key.k
            )
            .as_bytes(),
        );
        match swept.lock() {
            Ok(mut set) => {
                if !set.insert(key_hash) {
                    return None;
                }
            }
            Err(_) => return None,
        }

        let wf = self.wavefront_size() as u32;
        let candidates: Vec<u32> = [64u32, 128, 256]
            .into_iter()
            .filter(|&d| d % wf == 0 && d / wf <= 8 && d != fallback_block_dim)
            .collect();
        if candidates.is_empty() {
            return None;
        }

        let mut best = (fallback_block_dim, f64::INFINITY);
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        for cand in std::iter::once(fallback_block_dim).chain(candidates) {
            let mut best_ms = f64::INFINITY;
            for rep in 0..3 {
                if launch_one(cand).is_err() {
                    // Non-viable candidate (launch/arg error): disqualify.
                    best_ms = f64::INFINITY;
                    break;
                }
                if rep == 0 {
                    // Warmup: drain it so timed reps measure only themselves.
                    let _ = unsafe { hipStreamSynchronize(self.active_stream()) };
                    continue;
                }
                let t0 = std::time::Instant::now();
                if unsafe { hipStreamSynchronize(self.active_stream()) } != hipSuccess {
                    best_ms = f64::INFINITY;
                    break;
                }
                best_ms = best_ms.min(t0.elapsed().as_secs_f64() * 1e3);
            }

            if best_ms < best.1 {
                best = (cand, best_ms);
            }
        }
        if !best.1.is_finite() {
            return None;
        }
        let cfg = crate::autotune::AutotuneConfig {
            block_dim: best.0,
            tile_kv: 64,
            grid_stride: 1,
            cycles_per_invocation: (best.1 * 1e6) as u64,
            spec_gamma: 4,
            spec_acceptance_threshold: 0.6,
            spec_alpha: 0.0,
            split_k: 0,
            arm: 0,
        };
        if let Ok(mut tuner) = self.autotuner.lock() {
            let _ = tuner.record(key, cfg);
        }
        let _ = self.save_autotune_cache(std::path::Path::new(&format!(
            ".autotune_cache/{}.json",
            self.gpu_target
        )));
        Some(best.0)
    }
}
