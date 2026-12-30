//! Device Gated DeltaNet (GDN) decode step for Qwen3.8-Flash-Next (Q3).
//!
//! Reuses existing ROCm kernels (`short_conv1d_causal_step_into`,
//! `grim_kda_gated_delta_rule_batched`, `grim_mul`, `sigmoid_on_device`) with
//! zero new HIP kernel source.

use std::sync::Arc;

use grim_backend_cpu::cpu_tensor;
use grim_core::error::{Error, Result};
use grim_tensor::backend::CoreTensorOps;
use grim_tensor::{DType, Device, QuantProvenance, Shape, Tensor};

use crate::qwen4exp_gdn::Qwen38GdnCache;

/// Device GDN is always-on for GPU tensors unless `GRIM_GDN_DEBUG=force_host` is set
/// for troubleshooting parity against the CPU reference.
#[inline]
pub fn gdn_device_enabled() -> bool {
    !grim_backend_rocm::device::device_recurrent::GdnDebugFlags::get().force_host
}

/// Rows at which GDN switches from the per-step KDA loop to the chunked scan.
///
/// The small-M family policy wins when installed; otherwise the measured
/// default is 4 (a `0` policy value - a family without GDN - clamps to 1).
pub(crate) fn gdn_chunk_min_m() -> usize {
    grim_core::small_m::current_family_params()
        .map(|f| usize::from(f.gdn_chunk_min_m).max(1))
        .unwrap_or(4)
}

#[cfg(test)]
mod gdn_chunk_min_tests {
    use super::gdn_chunk_min_m;
    use grim_core::small_m::{
        with_small_m_policy, ModelFlavor, SmallMPolicy, SmallMPolicyCell,
    };

    #[test]
    fn chunk_min_follows_policy_with_default_4() {
        assert_eq!(gdn_chunk_min_m(), 4);
        for (flavor, want) in [
            (ModelFlavor::Qwen35Dense, 3usize),
            (ModelFlavor::Qwen4, 4),
            (ModelFlavor::Qwen35Moe, 1), // 0 clamps to 1
        ] {
            let handle = std::sync::Arc::new(SmallMPolicyCell::new(SmallMPolicy::seed(flavor)));
            assert_eq!(with_small_m_policy(&handle, gdn_chunk_min_m), want, "{flavor}");
        }
    }
}

/// Per-layer device-resident GDN recurrent state and scratch buffers.
#[derive(Debug, Clone)]
pub struct Qwen38GdnDeviceCache {
    pub conv_state: Tensor,
    pub ssm_state: Tensor,
    pub(crate) conv_out_buf: Tensor,
    pub(crate) acc_buf: Tensor,
    /// `[conv, ssm]` copy of the recurrent state right after the BASE (row 0)
    /// step of a 2-row MTP verify window. Row 0 is always committed, so a
    /// rejected window restores this instead of replaying the row
    /// (`Qwen38GdnSession::commit_window_base_row`).
    pub base_row: Option<(Tensor, Tensor)>,
    /// Additional per-row `[conv, ssm]` copies for rows `1..seq_len-1` of a
    /// multi-row MTP verify window (`extra_rows[row - 1]`), lazily allocated.
    pub extra_rows: Vec<(Tensor, Tensor)>,
    /// Leading window rows the HOST `save_window_row` has written this window
    /// (`row < rows_saved` is available). Allocation is not a save: under graph
    /// replay the host save does not run, so `extra_rows` may hold stale rows
    /// from an older window and must not satisfy a commit. Row 0 starts a new
    /// window and resets the mark. A `Cell` because `save_window_row` holds an
    /// immutable borrow of the cache's state buffers at the call site.
    pub(crate) rows_saved: std::cell::Cell<usize>,
}

impl Qwen38GdnDeviceCache {
    /// Ensures `extra_rows` has slots for rows `1..seq_len-1` before taking
    /// immutable references into `cache.{conv,ssm}_state`.
    pub(crate) fn ensure_window_rows(cache: &mut Qwen38GdnDeviceCache, seq_len: usize) -> Result<()> {
        if seq_len <= 2 {
            return Ok(());
        }
        let need = seq_len - 2;
        if cache.extra_rows.len() >= need {
            return Ok(());
        }
        let Some(ord) = cache.conv_state.device().ordinal() else {
            return Ok(());
        };
        let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) else {
            return Ok(());
        };
        while cache.extra_rows.len() < need {
            let conv_buf = Tensor::new(
                Arc::new(rocm.alloc_f32_uninit(cache.conv_state.shape())?),
                cache.conv_state.shape().clone(),
                DType::F32,
                QuantProvenance::default(),
                cache.conv_state.device().clone(),
            );
            let ssm_buf = Tensor::new(
                Arc::new(rocm.alloc_f32_uninit(cache.ssm_state.shape())?),
                cache.ssm_state.shape().clone(),
                DType::F32,
                QuantProvenance::default(),
                cache.ssm_state.device().clone(),
            );
            cache.extra_rows.push((conv_buf, ssm_buf));
        }
        Ok(())
    }

    /// Copies `cache.{conv,ssm}_state` into slot `row` (`0` -> `base_row`,
    /// `row >= 1` -> `extra_rows[row - 1]`). Stream-ordered. On success the
    /// host-save mark advances, which is what `has_window_row` reports.
    pub(crate) fn save_window_row(cache: &Qwen38GdnDeviceCache, row: usize) -> Result<()> {
        if row == 0 {
            if Self::save_base_row(cache)? {
                mark_window_row_saved(&cache.rows_saved, row);
            }
            return Ok(());
        }
        let Some((conv_r, ssm_r)) = cache.extra_rows.get(row - 1) else {
            return Ok(());
        };
        let Some(ord) = cache.conv_state.device().ordinal() else {
            return Ok(());
        };
        let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) else {
            return Ok(());
        };
        rocm.launch_memcpy_d2d(
            as_rocm_storage(conv_r, "window_row conv")?,
            as_rocm_storage(&cache.conv_state, "conv_state")?,
            0,
            cache.conv_state.shape().elem_count() * 4,
        )?;
        rocm.launch_memcpy_d2d(
            as_rocm_storage(ssm_r, "window_row ssm")?,
            as_rocm_storage(&cache.ssm_state, "ssm_state")?,
            0,
            cache.ssm_state.shape().elem_count() * 4,
        )?;
        mark_window_row_saved(&cache.rows_saved, row);
        Ok(())
    }

    /// True when slot `row` was WRITTEN by this window's host save and is
    /// available for `restore_window_row`. Allocation alone is not enough.
    pub(crate) fn has_window_row(cache: &Qwen38GdnDeviceCache, row: usize) -> bool {
        row < cache.rows_saved.get()
    }

    /// Restores `cache.{conv,ssm}_state` from slot `row`.
    pub(crate) fn restore_window_row(cache: &mut Qwen38GdnDeviceCache, row: usize) -> Result<()> {
        if row == 0 {
            return Self::restore_base_row(cache);
        }
        let Some((conv_r, ssm_r)) = cache.extra_rows.get(row - 1) else {
            return Err(Error::Backend(format!("restore_window_row: missing slot {row}")));
        };
        let Some(ord) = cache.conv_state.device().ordinal() else {
            return Err(Error::Backend("restore_window_row: no device ordinal".into()));
        };
        let rocm = grim_backend_rocm::RocmDevice::shared_if_alive(ord)
            .ok_or_else(|| Error::Backend(format!("restore_window_row: no live ROCm device {ord}")))?;
        rocm.launch_memcpy_d2d(
            as_rocm_storage(&cache.conv_state, "conv_state")?,
            as_rocm_storage(conv_r, "window_row conv")?,
            0,
            cache.conv_state.shape().elem_count() * 4,
        )?;
        rocm.launch_memcpy_d2d(
            as_rocm_storage(&cache.ssm_state, "ssm_state")?,
            as_rocm_storage(ssm_r, "window_row ssm")?,
            0,
            cache.ssm_state.shape().elem_count() * 4,
        )?;
        Ok(())
    }

    /// Copies `cache.{conv,ssm}_state` into `cache.base_row` (stream-ordered).
    /// Returns false when the cache has no base-row slot or no live device, so
    /// the caller knows no copy was issued and must not mark the row saved.
    pub(crate) fn save_base_row(cache: &Qwen38GdnDeviceCache) -> Result<bool> {
        let Some((conv0, ssm0)) = cache.base_row.as_ref() else {
            return Ok(false);
        };
        let Some(ord) = cache.conv_state.device().ordinal() else {
            return Ok(false);
        };
        let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) else {
            return Ok(false);
        };
        rocm.launch_memcpy_d2d(
            as_rocm_storage(conv0, "base_row conv")?,
            as_rocm_storage(&cache.conv_state, "conv_state")?,
            0,
            cache.conv_state.shape().elem_count() * 4,
        )?;
        rocm.launch_memcpy_d2d(
            as_rocm_storage(ssm0, "base_row ssm")?,
            as_rocm_storage(&cache.ssm_state, "ssm_state")?,
            0,
            cache.ssm_state.shape().elem_count() * 4,
        )?;
        Ok(true)
    }

    /// Inverse of [`Self::save_base_row`]: makes the base-row copy the live state.
    pub(crate) fn restore_base_row(cache: &mut Qwen38GdnDeviceCache) -> Result<()> {
        let Some((conv0, ssm0)) = cache.base_row.as_ref() else {
            return Ok(());
        };
        let Some(ord) = cache.conv_state.device().ordinal() else {
            return Err(Error::Backend("restore_base_row: no device ordinal".into()));
        };
        let rocm = grim_backend_rocm::RocmDevice::shared_if_alive(ord)
            .ok_or_else(|| Error::Backend(format!("restore_base_row: no live ROCm device {ord}")))?;
        rocm.launch_memcpy_d2d(
            as_rocm_storage(&cache.conv_state, "conv_state")?,
            as_rocm_storage(conv0, "base_row conv")?,
            0,
            cache.conv_state.shape().elem_count() * 4,
        )?;
        rocm.launch_memcpy_d2d(
            as_rocm_storage(&cache.ssm_state, "ssm_state")?,
            as_rocm_storage(ssm0, "base_row ssm")?,
            0,
            cache.ssm_state.shape().elem_count() * 4,
        )?;
        Ok(())
    }
}

impl Qwen38GdnDeviceCache {
    /// Allocates zero-initialized device state for one GDN layer.
    pub fn new(
        device: &Device,
        conv_dim: usize,
        taps: usize,
        n_v_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let state_taps = taps.saturating_sub(1).max(1);
        let val_dim = n_v_heads * head_dim;
        let conv_state = grim_nn::modules::move_to_device(
            &cpu_tensor(
                vec![0.0f32; conv_dim * state_taps],
                Shape::new(vec![conv_dim, state_taps]),
            ),
            device,
        )?;
        let ssm_state = grim_nn::modules::move_to_device(
            &cpu_tensor(
                vec![0.0f32; n_v_heads * head_dim * head_dim],
                Shape::new(vec![n_v_heads, head_dim, head_dim]),
            ),
            device,
        )?;
        let conv_out_buf = grim_nn::modules::move_to_device(
            &cpu_tensor(vec![0.0f32; conv_dim], Shape::new(vec![1, conv_dim])),
            device,
        )?;
        let acc_buf = grim_nn::modules::move_to_device(
            &cpu_tensor(vec![0.0f32; val_dim], Shape::new(vec![1, val_dim])),
            device,
        )?;
        Self::with_buffers(conv_state, ssm_state, conv_out_buf, acc_buf, device)

    }

    /// Uploads an existing host `Qwen38GdnCache` to device once (e.g., after prefill).
    pub fn from_host_cache(
        device: &Device,
        host: &Qwen38GdnCache,
        conv_dim: usize,
        taps: usize,
        n_v_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let state_taps = taps.saturating_sub(1).max(1);
        let need_conv = conv_dim * state_taps;
        let mut conv_vec = host.conv_state.clone();
        conv_vec.resize(need_conv, 0.0);
        let need_ssm = n_v_heads * head_dim * head_dim;
        let mut ssm_vec = host.ssm_state.clone();
        ssm_vec.resize(need_ssm, 0.0);
        let val_dim = n_v_heads * head_dim;

        let conv_state = grim_nn::modules::move_to_device(
            &cpu_tensor(conv_vec, Shape::new(vec![conv_dim, state_taps])),
            device,
        )?;
        let ssm_state = grim_nn::modules::move_to_device(
            &cpu_tensor(ssm_vec, Shape::new(vec![n_v_heads, head_dim, head_dim])),
            device,
        )?;
        let conv_out_buf = grim_nn::modules::move_to_device(
            &cpu_tensor(vec![0.0f32; conv_dim], Shape::new(vec![1, conv_dim])),
            device,
        )?;
        let acc_buf = grim_nn::modules::move_to_device(
            &cpu_tensor(vec![0.0f32; val_dim], Shape::new(vec![1, val_dim])),
            device,
        )?;
        Self::with_buffers(conv_state, ssm_state, conv_out_buf, acc_buf, device)

    }
}

impl Qwen38GdnDeviceCache {
    fn with_buffers(
        conv_state: Tensor,
        ssm_state: Tensor,
        conv_out_buf: Tensor,
        acc_buf: Tensor,
        device: &Device,
    ) -> Result<Self> {
        let base_row = Some((
            grim_nn::modules::move_to_device(
                &cpu_tensor(vec![0.0f32; conv_state.shape().elem_count()], conv_state.shape().clone()),
                device,
            )?,
            grim_nn::modules::move_to_device(
                &cpu_tensor(vec![0.0f32; ssm_state.shape().elem_count()], ssm_state.shape().clone()),
                device,
            )?,
        ));
        Ok(Self {
            conv_state,
            ssm_state,
            conv_out_buf,
            acc_buf,
            base_row,
            extra_rows: Vec::new(),
            rows_saved: std::cell::Cell::new(0),
        })
    }
}

/// Record that the host `save_window_row` wrote `row`. Rows are saved in
/// window order, so the mark is a leading count: an out-of-order save never
/// claims the rows before it. Row 0 starts a new window and resets the mark.
fn mark_window_row_saved(rows_saved: &std::cell::Cell<usize>, row: usize) {
    if row == 0 {
        rows_saved.set(0);
    }
    if row <= rows_saved.get() {
        rows_saved.set(row + 1);
    }
}

fn as_rocm_storage<'a>(t: &'a Tensor, name: &str) -> Result<&'a grim_backend_rocm::RocmStorage> {
    t.storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| Error::Backend(format!("gdn_decode_step_on_device: {name} is not RocmStorage")))
}

/// Runs one Flash-Next GDN decode step (`seq_len == 1`, `KdaHeadPairing::Interleaved`)
/// entirely on ROCm:
/// 1. `short_conv1d_causal_step_into` (updates `cache.conv_state` in place)
/// 2. `launch_kda_delta_rule_raw_into` (internal SiLU, L2 norm with `eps * head_dim`,
///    delta update of `cache.ssm_state`, `rsqrt(head_dim)` read-out into `cache.acc_buf`)
/// 3. `acc * ssm_norm_weight * sigmoid(gate)` via device `mul` + `sigmoid_on_device`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_decode_step_on_device(
    qkv: &Tensor,
    conv_w: &Tensor,
    alpha: &Tensor,
    beta: &Tensor,
    dt_bias: &Tensor,
    ssm_a: &Tensor,
    ssm_norm_w: &Tensor,
    gate: &Tensor,
    eps: f32,
    n_v_heads: usize,
    n_k_heads: usize,
    head_dim: usize,
    cache: &mut Qwen38GdnDeviceCache,
) -> Result<Tensor> {
    let ordinal = qkv
        .device()
        .ordinal()
        .ok_or_else(|| Error::Backend("gdn_decode_step_on_device: non-GPU tensor".into()))?;
    let dev = grim_backend_rocm::RocmDevice::shared_if_alive(ordinal).ok_or_else(|| {
        Error::Backend(format!(
            "gdn_decode_step_on_device: no live ROCm device {ordinal}"
        ))
    })?;

    let qkv_r = as_rocm_storage(qkv, "qkv")?;
    let conv_w_r = as_rocm_storage(conv_w, "conv_w")?;
    let conv_state_r = as_rocm_storage(&cache.conv_state, "conv_state")?;
    let conv_out_r = as_rocm_storage(&cache.conv_out_buf, "conv_out_buf")?;
    dev.short_conv1d_causal_step_into(qkv_r, conv_w_r, None, conv_state_r, conv_out_r)?;

    let alpha_r = as_rocm_storage(alpha, "alpha")?;
    let beta_r = as_rocm_storage(beta, "beta")?;
    let dt_r = as_rocm_storage(dt_bias, "dt_bias")?;
    let a_r = as_rocm_storage(ssm_a, "ssm_a")?;
    let ssm_state_r = as_rocm_storage(&cache.ssm_state, "ssm_state")?;
    let acc_r = as_rocm_storage(&cache.acc_buf, "acc_buf")?;

    dev.launch_kda_delta_rule_raw_into(
        conv_out_r,
        alpha_r,
        beta_r,
        dt_r,
        a_r,
        ssm_state_r,
        acc_r,
        n_v_heads,
        n_k_heads,
        head_dim,
        eps * head_dim as f32,
    )?;

    let val_dim = n_v_heads * head_dim;
    let out_shape = Shape::new(vec![1, val_dim]);
    // HF `RMSNormGated`: per-head RMS over the value channels, then gamma,
    // then the sigmoid output gate.
    let acc2d = Tensor::new(
        cache.acc_buf.storage().clone(),
        Shape::new(vec![n_v_heads, head_dim]),
        DType::F32,
        QuantProvenance::default(),
        qkv.device().clone(),
    );
    let norm = grim_nn::RmsNorm {
        weight: ssm_norm_w.clone(),
        eps,
    };
    let normed = norm.forward(&acc2d)?;
    let normed_flat = Tensor::new(
        normed.storage().clone(),
        out_shape.clone(),
        DType::F32,
        QuantProvenance::default(),
        qkv.device().clone(),
    );

    let gate_sig = grim_nn::modules::sigmoid_on_device(gate)?;
    let (gated_st, _) = dev.mul(
        normed_flat.storage().as_ref(),
        gate_sig.storage().as_ref(),
        &out_shape,
    )?;

    Ok(Tensor::new(
        Arc::from(gated_st),
        out_shape,
        DType::F32,
        QuantProvenance::default(),
        qkv.device().clone(),
    ))
}

/// Runs a Flash-Next GDN sequence (`seq_len >= 1`, `KdaHeadPairing::Interleaved`)
/// entirely on ROCm with zero D2H/H2D roundtrips, updating `cache` in place.
/// Used for both prefill (`seq_len > 1`, eliminating host GDN TTFT) and `M = 2` MTP verify.
#[allow(clippy::too_many_arguments)]
pub fn gdn_sequence_on_device(
    qkv: &Tensor,
    conv_w: &Tensor,
    alpha: &Tensor,
    beta: &Tensor,
    dt_bias: &Tensor,
    ssm_a: &Tensor,
    ssm_norm_w: &Tensor,
    gate: &Tensor,
    eps: f32,
    n_v_heads: usize,
    n_k_heads: usize,
    head_dim: usize,
    seq_len: usize,
    cache: &mut Qwen38GdnDeviceCache,
) -> Result<Tensor> {
    if seq_len <= 1 {
        return gdn_decode_step_on_device(
            qkv,
            conv_w,
            alpha,
            beta,
            dt_bias,
            ssm_a,
            ssm_norm_w,
            gate,
            eps,
            n_v_heads,
            n_k_heads,
            head_dim,
            cache,
        );
    }
    let ordinal = qkv
        .device()
        .ordinal()
        .ok_or_else(|| Error::Backend("gdn_sequence_on_device: non-GPU tensor".into()))?;
    let dev = grim_backend_rocm::RocmDevice::shared_if_alive(ordinal).ok_or_else(|| {
        Error::Backend(format!(
            "gdn_sequence_on_device: no live ROCm device {ordinal}"
        ))
    })?;

    if (2..=8).contains(&seq_len) {
        Qwen38GdnDeviceCache::ensure_window_rows(cache, seq_len)?;
    }

    let qkv_r = as_rocm_storage(qkv, "qkv")?;
    let conv_w_r = as_rocm_storage(conv_w, "conv_w")?;
    let alpha_r = as_rocm_storage(alpha, "alpha")?;
    let beta_r = as_rocm_storage(beta, "beta")?;
    let dt_r = as_rocm_storage(dt_bias, "dt_bias")?;
    let a_r = as_rocm_storage(ssm_a, "ssm_a")?;
    let conv_state_r = as_rocm_storage(&cache.conv_state, "conv_state")?;
    let conv_out_r = as_rocm_storage(&cache.conv_out_buf, "conv_out_buf")?;
    let ssm_state_r = as_rocm_storage(&cache.ssm_state, "ssm_state")?;
    let acc_r = as_rocm_storage(&cache.acc_buf, "acc_buf")?;

    let conv_dim = qkv.shape().elem_count() / seq_len;
    let val_dim = n_v_heads * head_dim;
    let qkv_row_bytes = conv_dim * std::mem::size_of::<f32>();

    if seq_len >= gdn_chunk_min_m() {
        // Prefill path: run causal conv1d to produce [seq_len, conv_dim], then 1 chunked
        // `kda_gated_delta_rule_scan` (`grim_gdn_chunk64_fwd_wmma12` on RDNA4) instead of
        // `seq_len` per-step KDA launches.
        // One batched causal conv over all rows: the scan kernel runs the
        // step kernel's exact per-token arithmetic in order (outputs AND ring
        // state bitwise, tests/mtp_window_kernel_parity.rs
        // conv1d_batch_scan_bitwise_matches_single_steps), replacing the
        // per-token loop of 3 launches (conv + 2 row copies).
        let all_conv_st = dev.alloc_f32_uninit(&Shape::new(vec![seq_len, conv_dim]))?;
        dev.short_conv1d_causal_step_into(qkv_r, conv_w_r, None, conv_state_r, &all_conv_st)?;
        let out_shape = Shape::new(vec![seq_len, val_dim]);
        let (normed_st, _h) = grim_tensor::backend::RecurrentOps::kda_gated_delta_rule_scan(
            dev.as_ref(),
            &all_conv_st,
            alpha_r,
            beta_r,
            dt_r,
            a_r,
            as_rocm_storage(ssm_norm_w, "ssm_norm_w")?,
            None,
            ssm_state_r,
            seq_len,
            n_v_heads,
            n_k_heads,
            head_dim,
            eps,
            &out_shape,
        )?;
        let gate_sig = grim_nn::modules::sigmoid_on_device(gate)?;
        let (gated_st, _) = dev.mul(
            normed_st.as_ref(),
            gate_sig.storage().as_ref(),
            &out_shape,
        )?;
        return Ok(Tensor::new(
            Arc::from(gated_st),
            out_shape,
            DType::F32,
            QuantProvenance::default(),
            qkv.device().clone(),
        ));
    }

    // Static scratch buffers for M=2..3 so captured M=2 HIP graphs hold permanent pointers.
    struct GdnSeqScratch {
        row_qkv: grim_backend_rocm::RocmStorage,
        row_alpha: grim_backend_rocm::RocmStorage,
        row_beta: grim_backend_rocm::RocmStorage,
    }
    static GDN_SEQ_SCRATCH: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<(usize, usize, usize), GdnSeqScratch>>,
    > = std::sync::OnceLock::new();
    let mut gmap = GDN_SEQ_SCRATCH
        .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let gsc = match gmap.entry((ordinal, conv_dim, n_v_heads)) {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::hash_map::Entry::Vacant(e) => e.insert(GdnSeqScratch {
            row_qkv: dev.alloc_f32_uninit(&Shape::new(vec![1, conv_dim]))?,
            row_alpha: dev.alloc_f32_uninit(&Shape::new(vec![1, n_v_heads]))?,
            row_beta: dev.alloc_f32_uninit(&Shape::new(vec![1, n_v_heads]))?,
        }),
    };
    let all_acc_st = dev.alloc_f32_uninit(&Shape::new(vec![seq_len, val_dim]))?;

    let ab_row_bytes = n_v_heads * std::mem::size_of::<f32>();
    let acc_row_bytes = val_dim * std::mem::size_of::<f32>();

    let gdn_zerocopy = !matches!(
        std::env::var("GRIM_QWEN4_GDN_ZEROCOPY").as_deref(),
        Ok("0" | "false" | "off")
    );
    for t in 0..seq_len {
        if gdn_zerocopy {
            dev.short_conv1d_causal_step_into_offset(
                qkv_r,
                t * qkv_row_bytes,
                conv_w_r,
                None,
                conv_state_r,
                conv_out_r,
            )?;
            dev.launch_kda_delta_rule_raw_into_offsets(
                conv_out_r,
                alpha_r,
                t * ab_row_bytes,
                beta_r,
                t * ab_row_bytes,
                dt_r,
                a_r,
                ssm_state_r,
                &all_acc_st,
                t * acc_row_bytes,
                n_v_heads,
                n_k_heads,
                head_dim,
                eps * head_dim as f32,
            )?;
        } else {
            dev.launch_memcpy_d2d_offset(&gsc.row_qkv, 0, qkv_r, t * qkv_row_bytes, qkv_row_bytes)?;
            dev.launch_memcpy_d2d_offset(&gsc.row_alpha, 0, alpha_r, t * ab_row_bytes, ab_row_bytes)?;
            dev.launch_memcpy_d2d_offset(&gsc.row_beta, 0, beta_r, t * ab_row_bytes, ab_row_bytes)?;
            dev.short_conv1d_causal_step_into(&gsc.row_qkv, conv_w_r, None, conv_state_r, conv_out_r)?;
            dev.launch_kda_delta_rule_raw_into(
                conv_out_r,
                &gsc.row_alpha,
                &gsc.row_beta,
                dt_r,
                a_r,
                ssm_state_r,
                acc_r,
                n_v_heads,
                n_k_heads,
                head_dim,
                eps * head_dim as f32,
            )?;
            dev.launch_memcpy_d2d(&all_acc_st, acc_r, t * acc_row_bytes, acc_row_bytes)?;
        }
        if (2..=8).contains(&seq_len) && t + 1 < seq_len {
            // MTP verify window: save recurrent state after each row `0..seq_len-1`
            // so partial accepts commit in ~1 ms without rebuilding the trunk.
            Qwen38GdnDeviceCache::save_window_row(cache, t)?;
        }
    }

    let out_shape = Shape::new(vec![seq_len, val_dim]);
    let acc2d = Tensor::new(
        Arc::new(all_acc_st),
        Shape::new(vec![seq_len * n_v_heads, head_dim]),
        DType::F32,
        QuantProvenance::default(),
        qkv.device().clone(),
    );
    let norm = grim_nn::RmsNorm {
        weight: ssm_norm_w.clone(),
        eps,
    };
    let normed = norm.forward(&acc2d)?;
    let normed_flat = Tensor::new(
        normed.storage().clone(),
        out_shape.clone(),
        DType::F32,
        QuantProvenance::default(),
        qkv.device().clone(),
    );
    let gate_sig = grim_nn::modules::sigmoid_on_device(gate)?;
    let (gated_st, _) = dev.mul(
        normed_flat.storage().as_ref(),
        gate_sig.storage().as_ref(),
        &out_shape,
    )?;
    Ok(Tensor::new(
        Arc::from(gated_st),
        out_shape,
        DType::F32,
        QuantProvenance::default(),
        qkv.device().clone(),
    ))
}

#[cfg(test)]
mod window_row_tests {
    use super::*;

    fn cpu_cache() -> Qwen38GdnDeviceCache {
        Qwen38GdnDeviceCache::new(&Device::Cpu, 4, 2, 1, 2).expect("cpu cache")
    }

    /// WS2b contract: an allocated slot is not a saved row. Under graph replay
    /// the host `save_window_row` does not run, so `extra_rows` can hold rows
    /// from an older window; `has_window_row` must report what this window's
    /// host saves wrote, not what happens to be allocated.
    #[test]
    fn allocated_extra_row_is_not_a_saved_row() {
        let mut cache = cpu_cache();
        cache.extra_rows.push((
            cpu_tensor(vec![0.0; 4], Shape::new(vec![4, 1])),
            cpu_tensor(vec![0.0; 4], Shape::new(vec![1, 2, 2])),
        ));
        assert!(
            !Qwen38GdnDeviceCache::has_window_row(&cache, 1),
            "an allocated slot with no host save must decline the commit"
        );
    }

    /// The save mark is a leading count: in-order saves are visible, an
    /// out-of-order save never claims the rows before it, and row 0 starts a
    /// new window.
    #[test]
    fn saved_rows_are_a_leading_count_reset_by_row_zero() {
        let cache = cpu_cache();
        assert!(!Qwen38GdnDeviceCache::has_window_row(&cache, 0));
        mark_window_row_saved(&cache.rows_saved, 0);
        assert_eq!(cache.rows_saved.get(), 1);
        assert!(Qwen38GdnDeviceCache::has_window_row(&cache, 0));
        assert!(!Qwen38GdnDeviceCache::has_window_row(&cache, 1));
        mark_window_row_saved(&cache.rows_saved, 1);
        assert!(Qwen38GdnDeviceCache::has_window_row(&cache, 1));
        // Out of order: row 3 must not claim rows 2.
        mark_window_row_saved(&cache.rows_saved, 3);
        assert_eq!(cache.rows_saved.get(), 2);
        assert!(!Qwen38GdnDeviceCache::has_window_row(&cache, 2));
        // A new window saves row 0 first and resets the mark.
        mark_window_row_saved(&cache.rows_saved, 0);
        assert_eq!(cache.rows_saved.get(), 1);
        assert!(!Qwen38GdnDeviceCache::has_window_row(&cache, 1));
    }
}
