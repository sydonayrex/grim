//! Shared attention entry point for transformer loaders.
//! One canonical function replaces the ~25 per-model scalar CPU attention loops (lfm2.rs-style).

use grim_core::error::Result;
use grim_nn::modules::pick_device_for_storage_device;
use grim_tensor::backend::BackendStorage;
use grim_tensor::{CoreTensorOps, DType, Device, MemoryOps, Shape, Tensor};
use std::sync::Arc;

/// Check if fused QKV kernels are enabled. Canonical gate: `GRIM_FUSED_QKV=0`
/// disables (dats-demm §4: the duplicate `GRIM_QKV_FUSED` spelling was removed).
pub fn fused_qkv_enabled() -> bool {
    std::env::var("GRIM_FUSED_QKV").as_deref() != Ok("0")
}

/// Single-token decode dot4 GEMV over fused Q8_0 weights [n_q + 2*n_kv, hidden].
/// Produces (q, k, v) device tensors.
pub fn fused_qkv_dot4_decode(
    norm_x: &Tensor,
    fused: &grim_backend_rocm::FusedQkvWeights,
) -> Result<(Tensor, Tensor, Tensor)> {
    let dev = grim_backend_rocm::RocmDevice::shared(match norm_x.device() {
        Device::Rocm(o) => *o,
        _ => 0,
    });
    let hidden = norm_x.shape().dims().last().copied().unwrap_or(0);
    let m = 1usize;
    let n_blocks = hidden / 32;
    let q81_bytes = n_blocks * 36 * m;
    let act_q81 = Tensor::new(
        Arc::from(dev.zeros(
            &Shape::new(vec![q81_bytes]),
            DType {
                arith: grim_tensor::ArithType::U8,
                storage: grim_tensor::Storage::Native,
            },
        )?),
        Shape::new(vec![q81_bytes]),
        DType {
            arith: grim_tensor::ArithType::U8,
            storage: grim_tensor::Storage::Native,
        },
        grim_tensor::QuantProvenance::GrimNative,
        norm_x.device().clone(),
    );
    let x_rocm = norm_x
        .storage()
        .as_ref()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| {
            grim_core::error::Error::Backend("norm_x is RocmStorage on fused path".into())
        })?;
    let act_rocm = act_q81
        .storage()
        .as_ref()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("act_q81 is RocmStorage".into()))?;
    dev.launch_quantize_q8_1(x_rocm, act_rocm, m, hidden)?;

    let out = dev.launch_fused_qkv_dot4(act_rocm, &fused.storage, fused.n_q, fused.n_k, hidden)?;
    let out_arc: Arc<dyn grim_tensor::BackendStorage> = Arc::from(out);
    let q_bytes = fused.n_q * 4;
    let k_bytes = fused.n_k * 4;
    let v_bytes = fused.n_v * 4;
    let q_view = grim_backend_rocm::RocmStorageView::from_offset(
        out_arc.clone(),
        0,
        q_bytes,
        Shape::new(vec![1, fused.n_q]),
    )?;
    let k_view = grim_backend_rocm::RocmStorageView::from_offset(
        out_arc.clone(),
        q_bytes,
        k_bytes,
        Shape::new(vec![1, fused.n_k]),
    )?;
    let v_view = grim_backend_rocm::RocmStorageView::from_offset(
        out_arc,
        q_bytes + k_bytes,
        v_bytes,
        Shape::new(vec![1, fused.n_v]),
    )?;
    let dev_obj = norm_x.device().clone();
    let q = Tensor::new(
        Arc::new(q_view),
        Shape::new(vec![1, fused.n_q]),
        DType::F32,
        grim_tensor::QuantProvenance::GrimNative,
        dev_obj.clone(),
    );
    let k = Tensor::new(
        Arc::new(k_view),
        Shape::new(vec![1, fused.n_k]),
        DType::F32,
        grim_tensor::QuantProvenance::GrimNative,
        dev_obj.clone(),
    );
    let v = Tensor::new(
        Arc::new(v_view),
        Shape::new(vec![1, fused.n_v]),
        DType::F32,
        grim_tensor::QuantProvenance::GrimNative,
        dev_obj,
    );
    Ok((q, k, v))
}

/// High-level helper taking normalized input + fused QKV blob + rope -> (q_rot, k_rot, v).
/// Falls back or projects directly on device without host roundtrips.
pub fn fused_qkv_project(
    norm_x: &Tensor,
    fused: &grim_backend_rocm::FusedQkvWeights,
    rope: &grim_nn::Rope,
    num_heads: usize,
    num_kv_heads: usize,
    positions: &[u32],
) -> Result<(Tensor, Tensor, Tensor)> {
    let (q, k, v) = fused_qkv_project_raw(norm_x, fused)?;
    let q_rot = rope_2d_on_device(rope, &q, num_heads, positions)?;
    let k_rot = rope_2d_on_device(rope, &k, num_kv_heads, positions)?;
    Ok((q_rot, k_rot, v))
}

/// Fused Q8_0 QKV projection returning PRE-ROPE q, k, v. Use this when the model
/// applies per-head Q/K RMS-norm between projection and RoPE (chameleon, commandr).
pub fn fused_qkv_project_raw(
    norm_x: &Tensor,
    fused: &grim_backend_rocm::FusedQkvWeights,
) -> Result<(Tensor, Tensor, Tensor)> {
    fused_qkv_dot4_decode(norm_x, fused)
}

/// Helper to build FusedQkvWeights if Q, K, V are all Q8_0 on ROCm.
pub fn build_fused_qkv_q80(
    wq: &grim_nn::Linear,
    wk: &grim_nn::Linear,
    wv: &grim_nn::Linear,
) -> Option<grim_backend_rocm::FusedQkvWeights> {
    build_fused_qkv_q80_opt(Some(wq), Some(wk), Some(wv))
}

/// Helper to build FusedQkvWeights when Q, K, V projections are `Option<&Linear>`.
/// Returns `None` if any projection is absent, not on ROCm, or not Q8_0.
pub fn build_fused_qkv_q80_opt(
    wq: Option<&grim_nn::Linear>,
    wk: Option<&grim_nn::Linear>,
    wv: Option<&grim_nn::Linear>,
) -> Option<grim_backend_rocm::FusedQkvWeights> {
    let (wq, wk, wv) = (wq?, wk?, wv?);
    let device = wq.weight.device().clone();
    if !matches!(&device, Device::Rocm(_)) || !fused_qkv_enabled() {
        return None;
    }
    let is_q80 = |s: &grim_tensor::Tensor| {
        matches!(
            s.dtype().storage,
            grim_tensor::Storage::KQuant(grim_tensor::dtype::KQuantScheme::Q80)
        )
    };
    if is_q80(&wq.weight) && is_q80(&wk.weight) && is_q80(&wv.weight) {
        let ordinal = match &device {
            Device::Rocm(o) => *o,
            _ => 0,
        };
        match grim_backend_rocm::RocmDevice::try_new(ordinal) {
            Ok(rocm_dev) => rocm_dev
                .build_fused_qkv_q80(
                    wq.weight.storage().as_ref(),
                    wk.weight.storage().as_ref(),
                    wv.weight.storage().as_ref(),
                )
                .ok(),
            Err(_) => None,
        }
    } else {
        None
    }
}

/// Inputs are flat host buffers with the layouts the scalar loops already use: - `q`: `[steps, num_heads, head_dim]` (post-RoPE) - `k_history` / `v_history`: `[kv_len, num_kv_heads, head_dim]`, already extended with the current step's keys/values (so `kv_len >= steps` and `cache_offset = kv_len - steps`).
/// Returns a `[steps, num_heads * head_dim]` tensor on `device`.
#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention(
    q: &[f32],
    k_history: &[f32],
    v_history: &[f32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    window: Option<usize>,
    device: &Device,
) -> Result<Tensor> {
    let kv_stride = num_kv_heads * head_dim;
    let kv_len = k_history.len() / kv_stride;
    debug_assert_eq!(k_history.len(), kv_len * kv_stride);
    debug_assert_eq!(v_history.len(), kv_len * kv_stride);
    let cache_offset = kv_len.saturating_sub(steps);

    // fused_qkv_enabled() gate: forces the scalar reference path on GPU backends when disabled.
    if !fused_qkv_enabled() {
        return scalar_attention(
            q,
            k_history,
            v_history,
            num_heads,
            num_kv_heads,
            head_dim,
            steps,
            kv_len,
            cache_offset,
            window,
            1.0 / (head_dim as f32).sqrt(),
            None,
            &pick_device_for_storage_device(device),
            device,
        );
    }

    let q_shape = Shape::new(vec![steps, num_heads, head_dim]);
    // Allocate the kernel output directly with the FLAT [steps, heads*dim] shape consumers expect.
    // Relabeling a [steps, heads, dim] storage under a flat shape corrupts downstream matmuls that consult.
    let out_shape = Shape::new(vec![steps, num_heads * head_dim]);
    let dev = pick_device_for_storage_device(device);

    let q_st = dev.from_cpu(q, &q_shape, DType::F32)?;
    let kv_shape = Shape::new(vec![kv_len, num_kv_heads, head_dim]);
    let k_st = dev.from_cpu(k_history, &kv_shape, DType::F32)?;
    let v_st = dev.from_cpu(v_history, &kv_shape, DType::F32)?;

    match dev.qkv_attention(
        q_st.as_ref(),
        k_st.as_ref(),
        v_st.as_ref(),
        num_kv_heads,
        kv_len,
        cache_offset as u32,
        window,
        &out_shape,
        None,
        None,
    ) {
        Ok((storage, _handle)) => {
            // Output storage was allocated with the flat consumer shape —
            // no relabeling, storage dims and tensor dims agree.
            Ok(Tensor::new(
                Arc::from(storage),
                out_shape.clone(),
                DType::F32,
                grim_tensor::QuantProvenance::default(),
                device.clone(),
            ))
        }
        Err(_) => scalar_attention(
            q,
            k_history,
            v_history,
            num_heads,
            num_kv_heads,
            head_dim,
            steps,
            kv_len,
            cache_offset,
            window,
            1.0 / (head_dim as f32).sqrt(),
            None,
            &dev,
            device,
        ),
    }
}

/// WI-X2: attention over a caller-maintained device KV arena with device-resident Q.
/// Zero H2D copies for Q/K/V.
#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention_arena_device(
    q_st: &dyn grim_tensor::BackendStorage,
    k_arena: &dyn grim_tensor::BackendStorage,
    v_arena: &dyn grim_tensor::BackendStorage,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    window: Option<usize>,
    device: &Device,
) -> Result<Tensor> {
    let out_shape = Shape::new(vec![steps, num_heads * head_dim]);
    let dev = pick_device_for_storage_device(device);
    let cache_offset = kv_len.saturating_sub(steps);
    if let Ok((storage, _handle)) = dev.qkv_attention(
        q_st,
        k_arena,
        v_arena,
        num_kv_heads,
        kv_len,
        cache_offset as u32,
        window,
        &out_shape,
        None,
        None,
    ) {
        return Ok(Tensor::new(
            Arc::from(storage),
            out_shape.clone(),
            DType::F32,
            grim_tensor::QuantProvenance::default(),
            device.clone(),
        ));
    }
    let q_vec = q_st.to_cpu_vec_f32()?;
    fused_or_scalar_attention_arena(
        &q_vec,
        k_arena,
        v_arena,
        kv_len,
        num_heads,
        num_kv_heads,
        head_dim,
        steps,
        window,
        device,
    )
}

/// PLAN-reduce-d2h-h2d A2: sticky device-kernel failure record + telemetry.
///
/// Once `qkv_attention` fails for a given `(num_heads, num_kv_heads,
/// head_dim)` triple, re-attempting the device dispatch every token costs a
/// failed launch per token with no chance of success. The sticky set skips
/// the doomed dispatch and goes straight to the host fallback. Process
/// lifetime only — never persisted — so a fixed kernel in a new binary gets
/// a fresh attempt.
static QKV_STICKY_FAILURES: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashSet<(usize, usize, usize, String)>>,
> = std::sync::OnceLock::new();
/// Device `qkv_attention` attempts (arena path).
static QKV_DEVICE_ATTEMPTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Times the arena path fell back to full-arena D2H + host attention.
static QKV_ARENA_FALLBACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn qkv_sticky_failed(key: &(usize, usize, usize, String)) -> bool {
    QKV_STICKY_FAILURES
        .get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
        .lock()
        .map(|s| s.contains(key))
        .unwrap_or(false)
}

fn qkv_record_sticky_failure(key: (usize, usize, usize, String), reason: &str) {
    if let Ok(mut s) = QKV_STICKY_FAILURES
        .get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
        .lock()
    {
        if s.insert(key.clone()) {
            eprintln!(
                "[grim] qkv_attention: device kernel failed for config (heads={}, kv_heads={}, head_dim={}, backend={}); sticking to host fallback for this config (process lifetime only): {reason}",
                key.0, key.1, key.2, key.3
            );
            grim_core::emit_fallback(
                "grim-models-transformer/shared_attention",
                grim_core::FallbackReason::QkvStickyConfig,
                format!(
                    "heads={} kv_heads={} head_dim={} backend={}",
                    key.0, key.1, key.2, key.3
                ),
            );
        }
    }
}

/// Runtime telemetry for the arena attention path: `(device_attempts,
/// arena_fallbacks, sticky_failed_configs)`. Backs PCIe-traffic estimates
/// with measured counts instead of static analysis. Exposed via
/// `/api/stats` (`qkv_attention`).
pub fn qkv_arena_fallback_stats() -> (u64, u64, usize) {
    use std::sync::atomic::Ordering;
    let sticky = QKV_STICKY_FAILURES
        .get()
        .and_then(|m| m.lock().ok())
        .map(|s| s.len())
        .unwrap_or(0);
    (
        QKV_DEVICE_ATTEMPTS.load(Ordering::Relaxed),
        QKV_ARENA_FALLBACKS.load(Ordering::Relaxed),
        sticky,
    )
}

/// WI-X2: attention over a caller-maintained device KV arena (see `block.rs::cache_append_kv`).
/// Only the per-step K/V rows cross H2D; the history stays resident, so decode cost is.
#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention_arena(
    q: &[f32],
    k_arena: &dyn grim_tensor::BackendStorage,
    v_arena: &dyn grim_tensor::BackendStorage,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    window: Option<usize>,
    device: &Device,
) -> Result<Tensor> {
    let q_shape = Shape::new(vec![steps, num_heads, head_dim]);
    // Flat output allocation — see fused_or_scalar_attention for why the
    // storage shape must already match the consumer-facing logical shape.
    let out_shape = Shape::new(vec![steps, num_heads * head_dim]);
    let dev = pick_device_for_storage_device(device);
    let q_st = dev.from_cpu(q, &q_shape, DType::F32)?;
    let cache_offset = kv_len.saturating_sub(steps);
    // The key includes the backend: a failure on one device (or a transient
    // error) must not poison the same geometry on another.
    let cfg_key = (num_heads, num_kv_heads, head_dim, format!("{device:?}"));
    // A2: skip the doomed device dispatch for configs that already failed
    // this process lifetime; count every fallback for telemetry.
    let attempt_device = !qkv_sticky_failed(&cfg_key);
    if attempt_device {
        use std::sync::atomic::Ordering;
        QKV_DEVICE_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
        match dev.qkv_attention(
            q_st.as_ref(),
            k_arena,
            v_arena,
            num_kv_heads,
            kv_len,
            cache_offset as u32,
            window,
            &out_shape,
            None,
            None,
        ) {
            Ok((storage, _handle)) => {
                return Ok(Tensor::new(
                    Arc::from(storage),
                    out_shape.clone(),
                    DType::F32,
                    grim_tensor::QuantProvenance::default(),
                    device.clone(),
                ));
            }
            Err(e) => qkv_record_sticky_failure(cfg_key, &format!("{e}")),
        }
    }
    // Fallback: materialize exactly `kv_len` rows (the arena may be larger than
    // the live history - capacity grows geometrically) and take the host-history path.
    // A2: counted so PCIe-traffic estimates are measured, not derived.
    {
        use std::sync::atomic::Ordering;
        QKV_ARENA_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        grim_core::emit_fallback(
            "grim-models-transformer/shared_attention",
            grim_core::FallbackReason::QkvArenaDevice,
            format!("kv_len={kv_len} heads={num_heads}"),
        );
    }
    let kv_stride = num_kv_heads * head_dim;
    let live = kv_len * kv_stride;
    // Borrow a host-resident arena instead of copying it; a device arena pays
    // one full copy (a ranged D2H would need a device staging round trip that
    // costs more than it saves). Only the live rows are ever used.
    let (k_hist, v_hist): (std::borrow::Cow<'_, [f32]>, std::borrow::Cow<'_, [f32]>) = match (
        k_arena.as_any().downcast_ref::<grim_backend_cpu::CpuStorage>(),
        v_arena.as_any().downcast_ref::<grim_backend_cpu::CpuStorage>(),
    ) {
        (Some(k), Some(v)) if k.data().len() >= live && v.data().len() >= live => (
            std::borrow::Cow::Borrowed(&k.data()[..live]),
            std::borrow::Cow::Borrowed(&v.data()[..live]),
        ),
        _ => (
            std::borrow::Cow::Owned(k_arena.to_cpu_vec_f32()?),
            std::borrow::Cow::Owned(v_arena.to_cpu_vec_f32()?),
        ),
    };
    fused_or_scalar_attention(
        q,
        k_hist.as_ref(),
        v_hist.as_ref(),
        num_heads,
        num_kv_heads,
        head_dim,
        steps,
        window,
        device,
    )
}

/// Phase-2 int8 dense-arena attention: [`fused_or_scalar_attention_arena_device`]
/// for u8 code arenas with f32 per-(row, kv_head) scales.
///
/// Device-only by construction. The host reference reads arena rows as f32 and
/// has no int8 dequant path, so a declined launch is an `Err` — never a silent
/// reinterpret of the codes (which is the failure this whole phase exists to
/// avoid). Callers must own the sidecars before entering here.
#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention_i8_arena_device(
    q_st: &dyn BackendStorage,
    k_codes: &dyn BackendStorage,
    k_scales: &dyn BackendStorage,
    v_codes: &dyn BackendStorage,
    v_scales: &dyn BackendStorage,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    window: Option<usize>,
    device: &Device,
) -> Result<Tensor> {
    // 3-D on purpose: the packed K codes' last axis is a head's BYTE count
    // (`head_dim` for int8, `head_dim/2` for int4 and int2v4), so a reader that
    // takes head_dim from the arena halves it on the 4-bit formats and
    // misaligns every K/V read. Passing the geometry here is what makes the
    // arena's shape free to describe the packed bytes. `qkv_attention_*`
    // flattens the returned storage back to [steps, heads*dim].
    let out_shape = Shape::new(vec![steps, num_heads, head_dim]);
    let dev = pick_device_for_storage_device(device);
    let cache_offset = kv_len.saturating_sub(steps);
    let (storage, _handle) = dev.qkv_attention_i8(
        q_st,
        k_codes,
        k_scales,
        v_codes,
        v_scales,
        num_kv_heads,
        kv_len,
        cache_offset as u32,
        window,
        &out_shape,
    )?;
    Ok(Tensor::new(
        Arc::from(storage),
        out_shape,
        DType::F32,
        grim_tensor::QuantProvenance::default(),
        device.clone(),
    ))
}

/// Phase-2 int8 dense-arena attention with a host-resident query:
/// [`fused_or_scalar_attention_i8_arena_device`] after uploading `q`. The
/// upload is the only D2H/H2D here; K/V history never leaves the device.
#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention_i8_arena(
    q: &[f32],
    k_codes: &dyn BackendStorage,
    k_scales: &dyn BackendStorage,
    v_codes: &dyn BackendStorage,
    v_scales: &dyn BackendStorage,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    window: Option<usize>,
    device: &Device,
) -> Result<Tensor> {
    let q_shape = Shape::new(vec![steps, num_heads, head_dim]);
    let dev = pick_device_for_storage_device(device);
    let q_st = dev.from_cpu(q, &q_shape, DType::F32)?;
    fused_or_scalar_attention_i8_arena_device(
        q_st.as_ref(),
        k_codes,
        k_scales,
        v_codes,
        v_scales,
        kv_len,
        num_heads,
        num_kv_heads,
        head_dim,
        steps,
        window,
        device,
    )
}

/// Phase-3 int4 dense-arena attention for device-resident query.
#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention_i4_arena_device(
    q_st: &dyn BackendStorage,
    k_codes: &dyn BackendStorage,
    k_scales: &dyn BackendStorage,
    v_codes: &dyn BackendStorage,
    v_scales: &dyn BackendStorage,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    window: Option<usize>,
    device: &Device,
) -> Result<Tensor> {
    let out_shape = Shape::new(vec![steps, num_heads, head_dim]);
    let dev = pick_device_for_storage_device(device);
    let cache_offset = kv_len.saturating_sub(steps);
    let (storage, _handle) = dev.qkv_attention_i4(
        q_st,
        k_codes,
        k_scales,
        v_codes,
        v_scales,
        num_kv_heads,
        kv_len,
        cache_offset as u32,
        window,
        &out_shape,
    )?;
    Ok(Tensor::new(
        Arc::from(storage),
        out_shape,
        DType::F32,
        grim_tensor::QuantProvenance::default(),
        device.clone(),
    ))
}

/// Phase-3 int4 dense-arena attention with a host-resident query.
#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention_i4_arena(
    q: &[f32],
    k_codes: &dyn BackendStorage,
    k_scales: &dyn BackendStorage,
    v_codes: &dyn BackendStorage,
    v_scales: &dyn BackendStorage,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    window: Option<usize>,
    device: &Device,
) -> Result<Tensor> {
    let q_shape = Shape::new(vec![steps, num_heads, head_dim]);
    let dev = pick_device_for_storage_device(device);
    let q_st = dev.from_cpu(q, &q_shape, DType::F32)?;
    fused_or_scalar_attention_i4_arena_device(
        q_st.as_ref(),
        k_codes,
        k_scales,
        v_codes,
        v_scales,
        kv_len,
        num_heads,
        num_kv_heads,
        head_dim,
        steps,
        window,
        device,
    )
}

/// WS-3A K2V4: mixed-width (2-bit K / 4-bit V) dense-arena attention for
/// device-resident query. The K side packs four codes per byte, so `head_dim`
/// must be a multiple of 4 (enforced by the launcher).
#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention_i2v4_arena_device(
    q_st: &dyn BackendStorage,
    k_codes: &dyn BackendStorage,
    k_scales: &dyn BackendStorage,
    v_codes: &dyn BackendStorage,
    v_scales: &dyn BackendStorage,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    window: Option<usize>,
    device: &Device,
) -> Result<Tensor> {
    let out_shape = Shape::new(vec![steps, num_heads, head_dim]);
    let dev = pick_device_for_storage_device(device);
    let cache_offset = kv_len.saturating_sub(steps);
    let (storage, _handle) = dev.qkv_attention_i2v4(
        q_st,
        k_codes,
        k_scales,
        v_codes,
        v_scales,
        num_kv_heads,
        kv_len,
        cache_offset as u32,
        window,
        &out_shape,
    )?;
    Ok(Tensor::new(
        Arc::from(storage),
        out_shape,
        DType::F32,
        grim_tensor::QuantProvenance::default(),
        device.clone(),
    ))
}

/// WS-3A K2V4: mixed-width dense-arena attention with a host-resident query.
#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention_i2v4_arena(
    q: &[f32],
    k_codes: &dyn BackendStorage,
    k_scales: &dyn BackendStorage,
    v_codes: &dyn BackendStorage,
    v_scales: &dyn BackendStorage,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    window: Option<usize>,
    device: &Device,
) -> Result<Tensor> {
    let q_shape = Shape::new(vec![steps, num_heads, head_dim]);
    let dev = pick_device_for_storage_device(device);
    let q_st = dev.from_cpu(q, &q_shape, DType::F32)?;
    fused_or_scalar_attention_i2v4_arena_device(
        q_st.as_ref(),
        k_codes,
        k_scales,
        v_codes,
        v_scales,
        kv_len,
        num_heads,
        num_kv_heads,
        head_dim,
        steps,
        window,
        device,
    )
}

/// SPEED-DOT4: Q8_1 Dot4 attention for device-resident KV arena.
#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention_q81_arena_device(
    q_st: &dyn BackendStorage,
    k_arena: &dyn BackendStorage,
    v_arena: &dyn BackendStorage,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    window: Option<usize>,
    device: &Device,
) -> Result<Tensor> {
    let out_shape = Shape::new(vec![steps, num_heads, head_dim]);
    let ordinal = match device {
        Device::Rocm(ord) => *ord as usize,
        _ => 0,
    };
    let rocm = grim_backend_rocm::RocmDevice::shared(ordinal);
    let cache_offset = kv_len.saturating_sub(steps);
    let (storage, _handle) = rocm.qkv_attention_q81(
        q_st,
        k_arena,
        v_arena,
        num_kv_heads,
        kv_len,
        cache_offset as u32,
        window,
        &out_shape,
        true,
    )?;
    Ok(Tensor::new(
        Arc::from(storage),
        out_shape,
        DType::F32,
        grim_tensor::QuantProvenance::default(),
        device.clone(),
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention_k8v4_arena_device(
    q_st: &dyn grim_tensor::BackendStorage,
    k_arena: &dyn grim_tensor::BackendStorage,
    v_arena: &dyn grim_tensor::BackendStorage,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    device: &Device,
) -> Result<Tensor> {
    fused_or_scalar_attention_k8v4_arena_device_with_sink0(
        q_st,
        k_arena,
        v_arena,
        kv_len,
        num_heads,
        num_kv_heads,
        head_dim,
        steps,
        device,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention_k8v4_arena_device_with_sink0(
    q_st: &dyn grim_tensor::BackendStorage,
    k_arena: &dyn grim_tensor::BackendStorage,
    v_arena: &dyn grim_tensor::BackendStorage,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    device: &Device,
    v_sink0: Option<&dyn grim_tensor::BackendStorage>,
) -> Result<Tensor> {
    let out_shape = Shape::new(vec![steps, num_heads, head_dim]);
    let ordinal = match device {
        Device::Rocm(ord) => *ord as usize,
        _ => 0,
    };
    let rocm = grim_backend_rocm::RocmDevice::shared(ordinal);
    let cache_offset = kv_len.saturating_sub(steps);
    let (storage, _handle) = rocm.qkv_attention_k8v4_with_v_sink0(
        q_st,
        k_arena,
        v_arena,
        num_kv_heads,
        kv_len,
        cache_offset as u32,
        &out_shape,
        v_sink0,
    )?;
    Ok(Tensor::new(
        Arc::from(storage),
        out_shape,
        DType::F32,
        grim_tensor::QuantProvenance::default(),
        device.clone(),
    ))
}

/// K6V4 arena attention (6-bit K + Q4_1 V), eager decode path.
#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention_k6v4_arena_device(
    q_st: &dyn grim_tensor::BackendStorage,
    k_arena: &dyn grim_tensor::BackendStorage,
    v_arena: &dyn grim_tensor::BackendStorage,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    device: &Device,
) -> Result<Tensor> {
    let out_shape = Shape::new(vec![steps, num_heads, head_dim]);
    let ordinal = match device {
        Device::Rocm(ord) => *ord as usize,
        _ => 0,
    };
    let rocm = grim_backend_rocm::RocmDevice::shared(ordinal);
    let cache_offset = kv_len.saturating_sub(steps);
    let (storage, _handle) = rocm.qkv_attention_k6v4(
        q_st,
        k_arena,
        v_arena,
        num_kv_heads,
        kv_len,
        cache_offset as u32,
        &out_shape,
    )?;
    Ok(Tensor::new(
        Arc::from(storage),
        out_shape,
        DType::F32,
        grim_tensor::QuantProvenance::default(),
        device.clone(),
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention_q81_arena(
    q: &[f32],
    k_arena: &dyn BackendStorage,
    v_arena: &dyn BackendStorage,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    window: Option<usize>,
    device: &Device,
) -> Result<Tensor> {
    let q_shape = Shape::new(vec![steps, num_heads, head_dim]);
    let dev = pick_device_for_storage_device(device);
    let q_st = dev.from_cpu(q, &q_shape, DType::F32)?;
    fused_or_scalar_attention_q81_arena_device(
        q_st.as_ref(),
        k_arena,
        v_arena,
        kv_len,
        num_heads,
        num_kv_heads,
        head_dim,
        steps,
        window,
        device,
    )
}

/// WhiteCrow (u4 group-128) dense-arena attention for a device-resident
/// query. `k_arena`/`v_arena` hold interleaved 67-byte blocks with the scale
/// inline, so unlike the i8/i4/i2v4 wrappers there are no scale arguments.
/// The arena's byte geometry is fixed by `head_dim` (must be a multiple of
/// 128), which the backend re-validates.
#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention_whitecrow_arena_device(
    q_st: &dyn BackendStorage,
    k_arena: &dyn BackendStorage,
    v_arena: &dyn BackendStorage,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    window: Option<usize>,
    device: &Device,
) -> Result<Tensor> {
    // 3-D on purpose, same as the i8 wrapper: the packed arena's last axis
    // is a head's BYTE count ((head_dim/128)*67), so the geometry must come
    // from here — deriving head_dim from the arena shape would misread bytes
    // as elements. `qkv_attention_whitecrow` flattens the returned storage.
    let out_shape = Shape::new(vec![steps, num_heads, head_dim]);
    let dev = pick_device_for_storage_device(device);
    let cache_offset = kv_len.saturating_sub(steps);
    let (storage, _handle) = dev.qkv_attention_whitecrow(
        q_st,
        k_arena,
        v_arena,
        num_kv_heads,
        kv_len,
        cache_offset as u32,
        window,
        &out_shape,
    )?;
    Ok(Tensor::new(
        Arc::from(storage),
        out_shape,
        DType::F32,
        grim_tensor::QuantProvenance::default(),
        device.clone(),
    ))
}

/// WhiteCrow (u4 group-128) dense-arena attention with a host-resident
/// query: [`fused_or_scalar_attention_whitecrow_arena_device`] after
/// uploading `q`. The upload is the only H2D here; K/V history (the
/// interleaved 67-byte blocks) never leaves the device.
#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention_whitecrow_arena(
    q: &[f32],
    k_arena: &dyn BackendStorage,
    v_arena: &dyn BackendStorage,
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    window: Option<usize>,
    device: &Device,
) -> Result<Tensor> {
    let q_shape = Shape::new(vec![steps, num_heads, head_dim]);
    let dev = pick_device_for_storage_device(device);
    let q_st = dev.from_cpu(q, &q_shape, DType::F32)?;
    fused_or_scalar_attention_whitecrow_arena_device(
        q_st.as_ref(),
        k_arena,
        v_arena,
        kv_len,
        num_heads,
        num_kv_heads,
        head_dim,
        steps,
        window,
        device,
    )
}

/// Paged attention entry point (WI-X2): operates on device-resident KV pages via block tables,
/// avoiding full-history CPU-to-GPU re-uploading on decode steps.
#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention_paged(
    q: &[f32],
    block_tables: &dyn grim_tensor::BackendStorage,
    k_pages: &dyn grim_tensor::BackendStorage,
    v_pages: &dyn grim_tensor::BackendStorage,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    max_blocks: usize,
    page_size: usize,
    kv_seq_len: usize,
    cache_offset: u32,
    window: Option<usize>,
    device: &Device,
) -> Result<Tensor> {
    let out_shape = Shape::new(vec![1, num_heads, head_dim]);
    let dev = pick_device_for_storage_device(device);
    let q_st = dev.from_cpu(q, &out_shape, DType::F32)?;

    match dev.qkv_attention_paged(
        q_st.as_ref(),
        block_tables,
        k_pages,
        v_pages,
        num_kv_heads,
        max_blocks,
        page_size,
        kv_seq_len,
        cache_offset,
        window,
        &out_shape,
    ) {
        Ok((storage, _handle)) => {
            let flat_shape = Shape::new(vec![1, num_heads * head_dim]);
            Ok(Tensor::new(
                Arc::from(storage),
                flat_shape,
                DType::F32,
                grim_tensor::QuantProvenance::default(),
                device.clone(),
            ))
        }
        Err(_) => {
            // Fallback to scalar attention when the paged device kernel is unavailable.
            // Audit fix (grim-models): the pre-fix fallback IGNORED the block table (treating the page arena as.
            let bt_host = block_tables.to_cpu_vec_f32()?;
            let block_table: Vec<usize> = bt_host.iter().map(|&b| b as usize).collect();
            let kv_stride = num_kv_heads * head_dim;
            let k_flat = k_pages.to_cpu_vec_f32()?;
            let v_flat = v_pages.to_cpu_vec_f32()?;
            let k_hist =
                gather_paged_history(&k_flat, &block_table, page_size, kv_stride, kv_seq_len)?;
            let v_hist =
                gather_paged_history(&v_flat, &block_table, page_size, kv_stride, kv_seq_len)?;
            scalar_attention(
                q,
                &k_hist,
                &v_hist,
                num_heads,
                num_kv_heads,
                head_dim,
                1,
                kv_seq_len,
                cache_offset as usize,
                window,
                1.0 / (head_dim as f32).sqrt(),
                None,
                &dev,
                device,
            )
        }
    }
}

/// CM-8 phase 1: is a per-head Hadamard rotation available for this KV format?
///
/// Only the symmetric per-tensor INT8 packer benefits: its single scale is set
/// by the block amax, which one outlier monopolizes. Formats with per-group
/// scales already contain outliers locally. The rotation is the normalized
/// fast Walsh-Hadamard transform, so it needs a power-of-two head width.
fn kv_hadamard_supported(fmt: grim_tensor::PagedKvQuantFormat, head_dim: usize) -> bool {
    fmt == grim_tensor::PagedKvQuantFormat::Int8 && head_dim >= 2 && head_dim.is_power_of_two()
}

/// Opt-in gate for the CM-8 rotation (`GRIM_KV_HADAMARD`). Unset keeps the
/// pre-CM-8 KV path byte-identical.
fn kv_hadamard_requested() -> bool {
    kv_hadamard_requested_from(std::env::var("GRIM_KV_HADAMARD").ok().as_deref())
}

fn kv_hadamard_requested_from(value: Option<&str>) -> bool {
    matches!(
        value.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "true" | "on" | "yes" | "hadamard")
    )
}

/// Apply the normalized Hadamard transform to every `head_dim`-wide head
/// segment of a `[rows, heads * head_dim]` block, in place.
///
/// The transform is orthonormal and its own inverse, so this one function is
/// BOTH ends of the round trip:
/// - pack: rotate K/V rows before `quantize_kv_block` - outliers spread, the
///   INT8 amax drops, and the quantization error drops at the same bit width;
/// - unpack: rotate Q by the same transform, and rotate the attention output
///   back. The block-diagonal H commutes with the per-head softmax·V product
///   (`sum_j p_j H v_j == H sum_j p_j v_j`), so rotating the output is exactly
///   the inverse of the rotated accumulation - no in-kernel inverse needed.
fn hadamard_head_segments(data: &mut [f32], heads: usize, head_dim: usize) {
    debug_assert!(head_dim.is_power_of_two() && head_dim >= 2);
    debug_assert!(heads > 0 && data.len() % (heads * head_dim) == 0);
    for row in data.chunks_mut(heads * head_dim) {
        for seg in row.chunks_mut(head_dim) {
            grim_quant::hadamard::fwht_f32(seg);
        }
    }
}

/// Paged attention over a QUANTIZED KV cache, for a single decode step.
///
/// Mirrors the dense `fused_or_scalar_attention_arena` entry point but stores K/V
/// packed: each append is quantized on the host, written into paged buffers, and
/// read back by `qkv_attention_paged_quant`, whose inlined `dequant_kv_element`
/// handles int8 / FP8 / Nutcracker / NVFP4 / MXFP4 / MXFP8.
///
/// Page size is one token per page entry: the block table is the identity
/// mapping, which keeps append arithmetic simple (position `p` is always at
/// physical page `p`) at the cost of some locality. The win is memory — a
/// Nutcracker KV arena is ~4.5 bits/element against f32's 32, which is what
/// makes a long context fit on a memory-bound pair.
/// Upload `bytes` into a packed page buffer at byte offset `byte_offset`.
///
/// Uses a staging device buffer plus a byte-counted D2D copy, because
/// `copy_slice_range` is element-indexed and packed formats have a
/// sub-byte element width.
fn upload_packed_rows(
    dev: &Arc<dyn grim_tensor::backend::BackendDevice>,
    dst: &dyn BackendStorage,
    byte_offset: usize,
    bytes: &[u8],
) -> grim_tensor::error::Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    let staging = dev.from_cpu_bytes(
        bytes,
        &Shape::new(vec![bytes.len()]),
        DType {
            arith: grim_tensor::ArithType::U8,
            storage: grim_tensor::Storage::Native,
        },
    )?;
    // Byte-counted: `copy_slice_range` would derive a 4-byte element width from
    // the storage dtype and copy 4x the payload, overrunning the page.
    // The page buffer's owning ordinal, for diagnosing ownership mismatches.
    let dst_ord = dst.device_ordinal();
    dev.copy_bytes_into(dst, byte_offset, staging.as_ref(), 0, bytes.len())
        .map_err(|e| grim_tensor::Error::Backend(format!("{e} (dst_ordinal={dst_ord})")))
}

pub fn fused_or_scalar_attention_paged_quant(
    q: &[f32],
    k_new: &dyn BackendStorage,
    v_new: &dyn BackendStorage,
    cache: &mut crate::qwen35::Qwen35LayerCache,
    fmt: grim_tensor::PagedKvQuantFormat,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    device: &Device,
) -> Result<Tensor> {
    use grim_nn::modules::pick_device_for_storage_device;
    use grim_tensor::MemoryOps;

    let dev = pick_device_for_storage_device(device);
    let kv_dim = num_kv_heads * head_dim;

    // Bring the new rows to the host for quantization. This is a per-step
    // D2H of only the current token's K/V, not the history — history stays
    // packed on device.
    let mut k_host = k_new.to_cpu_vec_f32()?;
    let mut v_host = v_new.to_cpu_vec_f32()?;

    // CM-8 phase 1: decide once per cache whether the packed rows are
    // Hadamard-rotated before INT8 quantization. The flag lives on the cache
    // metadata so every later append and attention step uses the same
    // transform as the rows already packed; a cache without it keeps the
    // existing dequant path.
    let rotate = if cache.k_pages.is_none() {
        let rotate = kv_hadamard_supported(fmt, head_dim) && kv_hadamard_requested();
        cache.kv_hadamard = rotate;
        rotate
    } else {
        cache.kv_hadamard
    };
    if rotate {
        // PACK END: rotate K/V per head before the INT8 amax is taken. The
        // matching unpack is in the query loop (Q rotated, output rotated
        // back), which is exact because H is orthonormal and self-inverse.
        hadamard_head_segments(&mut k_host, num_kv_heads, head_dim);
        hadamard_head_segments(&mut v_host, num_kv_heads, head_dim);
    }

    let start = cache.current_pos;
    let (k_packed, k_scale) = crate::qwen35::quantize_kv_block(&k_host, fmt)?;
    let (v_packed, v_scale) = crate::qwen35::quantize_kv_block(&v_host, fmt)?;

    // Grow the paged buffers geometrically, copying existing packed bytes D2D.
    let n_after = start + steps;
    let needed = crate::qwen35::packed_kv_bytes(n_after * kv_dim, fmt);
    let have = cache
        .k_pages
        .as_ref()
        .map(|s| s.shape().dims()[0])
        .unwrap_or(0);
    if have < needed {
        let new_cap = (needed * 2).max(needed + 64);
        // U8-typed: the page holds raw packed bytes, and byte-offset arithmetic
        // in `copy_slice_range` is only correct when one element is one byte.
        let shape = Shape::new(vec![new_cap]);
        let byte_dt = DType {
            arith: grim_tensor::ArithType::U8,
            storage: grim_tensor::Storage::Native,
        };
        let k_new_buf = dev.alloc_storage(&shape, byte_dt.clone())?;
        let v_new_buf = dev.alloc_storage(&shape, byte_dt)?;
        let k_prev = cache.k_pages.take();
        let v_prev = cache.v_pages.take();
        if let Some(old) = k_prev.as_ref() {
            dev.copy_bytes_into(
                k_new_buf.as_ref(),
                0,
                old.as_ref(),
                0,
                crate::qwen35::packed_kv_bytes(start * kv_dim, fmt),
            )?;
        }
        if let Some(old) = v_prev.as_ref() {
            dev.copy_bytes_into(
                v_new_buf.as_ref(),
                0,
                old.as_ref(),
                0,
                crate::qwen35::packed_kv_bytes(start * kv_dim, fmt),
            )?;
        }
        cache.k_pages = Some(k_new_buf);
        cache.v_pages = Some(v_new_buf);
    }

    // Append the freshly packed rows.
    let dst_off = crate::qwen35::packed_kv_bytes(start * kv_dim, fmt);
    // The packed pages are byte buffers, so the append must move BYTES, not
    // elements: a 4-bit format's element width is half a byte and an
    // element-indexed copy would land at the wrong offset entirely.
    upload_packed_rows(
        &dev,
        cache.k_pages.as_ref().unwrap().as_ref(),
        dst_off,
        &k_packed,
    )
    .map_err(|e| {
        grim_core::error::Error::Backend(format!("k page append: {e} [device={:?}]", device))
    })?;
    upload_packed_rows(
        &dev,
        cache.v_pages.as_ref().unwrap().as_ref(),
        dst_off,
        &v_packed,
    )
    .map_err(|e| grim_core::error::Error::Backend(format!("v page append: {e}")))?;

    // Identity block table (block_id, page_size) pairs are built PER QUERY in
    // the causal loop below: token t sees history rows [0, start + t]. The
    // kernel reads this as `BlockTableEntry*`, NOT as f32: each entry is two
    // u32 words (block_id, page_size), so the table needs an 8-byte stride per
    // page. Uploading `[0.0, 1.0, 2.0, ...]` as f32 makes page 1 read f32[2]
    // and decode 1.0f32's bit pattern (1065353216) as a block_id, which then
    // computes an astronomical `elem_offset` and faults the GPU.

    cache.current_pos = n_after;

    // The paged kernel is decode-shaped (ONE query, out [1, heads, hd]) but
    // this fn returns [steps, heads*hd] — a multi-token prefill must attend
    // CAUSALLY per position: token t (absolute `start + t`) sees history
    // rows [0, start + t]. Append all KV once (above), then loop queries.
    // steps == 1 is the decode case and takes the same single-iteration path.
    let q_dim = num_heads * head_dim;
    let mut outs: Vec<f32> = Vec::with_capacity(steps * q_dim);
    for t in 0..steps {
        let kv_len = start + t + 1;
        let mut block_table_words: Vec<u32> = Vec::with_capacity(kv_len * 2);
        for i in 0..kv_len {
            block_table_words.push(i as u32); // block_id: identity mapping
            block_table_words.push(1); // page_size: one token per page
        }
        let table_f32: &[f32] = unsafe {
            std::slice::from_raw_parts(
                block_table_words.as_ptr() as *const f32,
                block_table_words.len(),
            )
        };
        let table = dev
            .from_cpu(table_f32, &Shape::new(vec![1, kv_len, 2]), DType::F32)
            .map_err(|e| grim_core::error::Error::Backend(format!("block table upload: {e}")))?;

        let out_shape = Shape::new(vec![1, num_heads, head_dim]);
        // UNPACK END (K): the packed keys were rotated by H, so rotate Q by
        // the same H before the dot product. (Hq)·(Hk) == q·k because H is
        // orthonormal.
        let mut q_row = q[t * q_dim..(t + 1) * q_dim].to_vec();
        if rotate {
            hadamard_head_segments(&mut q_row, num_heads, head_dim);
        }
        let q_dev = dev
            .from_cpu(&q_row, &out_shape, DType::F32)
            .map_err(|e| grim_core::error::Error::Backend(format!("q upload: {e}")))?;
        let (storage, _handle) = dev
            .qkv_attention_paged_quant(
                q_dev.as_ref(),
                table.as_ref(),
                cache.k_pages.as_ref().unwrap().as_ref(),
                cache.v_pages.as_ref().unwrap().as_ref(),
                num_kv_heads,
                kv_len,  // max_blocks
                1,       // page_size: one token per page
                kv_len,  // kv_seq_len: causal — token t sees rows [0, start+t]
                0,       // cache_offset
                &out_shape,
                fmt,
                k_scale,
                v_scale,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("paged quant attention: {e}")))?;
        // UNPACK END (V): the accumulation is sum_j p_j (H v_j) == H·out, so
        // rotating the output back returns the unrotated attention result.
        let mut out_row = storage.to_cpu_vec_f32().map_err(|e| {
            grim_core::error::Error::Backend(format!("paged quant attention readback: {e}"))
        })?;
        if rotate {
            hadamard_head_segments(&mut out_row, num_heads, head_dim);
        }
        outs.extend_from_slice(&out_row);
    }

    Ok(Tensor::new(
        Arc::from(dev.from_cpu(
            &outs,
            &Shape::new(vec![steps, num_heads * head_dim]),
            DType::F32,
        )?),
        Shape::new(vec![steps, num_heads * head_dim]),
        DType::F32,
        grim_tensor::QuantProvenance::default(),
        device.clone(),
    ))
}

/// Gather `kv_seq_len` logical history rows out of a paged KV arena using the per-sequence block table:
/// logical position `p` lives at physical row `block_table[p / page_size] * page_size + (p % page_size)`.
pub fn gather_paged_history(
    pages: &[f32],
    block_table: &[usize],
    page_size: usize,
    row_elems: usize,
    kv_seq_len: usize,
) -> grim_core::error::Result<Vec<f32>> {
    use grim_core::error::Error;
    if page_size == 0 || row_elems == 0 {
        return Err(Error::Shape(
            "gather_paged_history: page_size and row_elems must be > 0".into(),
        ));
    }
    let total_rows = pages.len() / row_elems;
    let mut hist = Vec::with_capacity(kv_seq_len * row_elems);
    for pos in 0..kv_seq_len {
        let block = *block_table.get(pos / page_size).ok_or_else(|| {
            Error::Shape(format!(
                "gather_paged_history: block table has {} entries, need {} for kv_seq_len {}",
                block_table.len(),
                pos / page_size + 1,
                kv_seq_len
            ))
        })?;
        let row = block * page_size + (pos % page_size);
        if row >= total_rows {
            return Err(Error::Shape(format!(
                "gather_paged_history: physical row {row} out of range ({total_rows} rows)"
            )));
        }
        hist.extend_from_slice(&pages[row * row_elems..(row + 1) * row_elems]);
    }
    Ok(hist)
}

/// Like [`fused_or_scalar_attention`] but with an explicit softmax scale override (e.g.
/// `qk_scale_factor / sqrt(head_dim)`).
#[allow(clippy::too_many_arguments)]
pub fn fused_or_scalar_attention_scaled(
    q: &[f32],
    k_history: &[f32],
    v_history: &[f32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    window: Option<usize>,
    scale: f32,
    device: &Device,
) -> Result<Tensor> {
    let kv_stride = num_kv_heads * head_dim;
    let kv_len = k_history.len() / kv_stride;
    let cache_offset = kv_len.saturating_sub(steps);
    let dev = pick_device_for_storage_device(device);
    scalar_attention(
        q,
        k_history,
        v_history,
        num_heads,
        num_kv_heads,
        head_dim,
        steps,
        kv_len,
        cache_offset,
        window,
        scale,
        None,
        &dev,
        device,
    )
}

/// Tensor-level fused attention (GPU-first): q/k/v stay on their device and only the fused `qkv_attention` kernel runs - no host roundtrip on GPU backends.
/// `k`/`v` carry the full history (`kv_len` rows, layout `[kv_len, num_kv_heads * head_dim]`); the kernel applies.
#[allow(clippy::too_many_arguments)]
pub fn fused_attention_tensors(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    kv_len: usize,
    window: Option<usize>,
) -> Result<Tensor> {
    fused_attention_tensors_softcapped(
        q,
        k,
        v,
        num_heads,
        num_kv_heads,
        head_dim,
        steps,
        kv_len,
        window,
        None,
    )
}

/// Fused attention with optional logit softcapping (e.g. Gemma-2).
#[allow(clippy::too_many_arguments)]
pub fn fused_attention_tensors_softcapped(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    kv_len: usize,
    window: Option<usize>,
    softcap: Option<f32>,
) -> Result<Tensor> {
    let device = q.device().clone();
    grim_nn::modules::set_device_attn_logit_softcap(&device, softcap);
    let dev = pick_device_for_storage_device(&device);
    let cache_offset = kv_len.saturating_sub(steps);
    let q3 = crate::block::reshaped_view(q, &Shape::new(vec![steps, num_heads, head_dim]))?;
    let k3 = crate::block::reshaped_view(k, &Shape::new(vec![kv_len, num_kv_heads, head_dim]))?;
    let v3 = crate::block::reshaped_view(v, &Shape::new(vec![kv_len, num_kv_heads, head_dim]))?;
    let out_shape = Shape::new(vec![steps, num_heads * head_dim]);
    let q3s = q3.storage().as_ref();
    let k3s = k3.storage().as_ref();
    let v3s = v3.storage().as_ref();
    // Kernel contracts differ per backend: ROCm/CUDA allocate the flat `[steps, heads*dim]` output directly; the CPU kernel requires a 3-D `[steps, heads, dim]` out_shape.
    // Try flat, retry 3-D, relabel the storage to the flat consumer shape (zero-copy) when needed.
    let fused = |out: &Shape| {
        dev.qkv_attention(
            q3s,
            k3s,
            v3s,
            num_kv_heads,
            kv_len,
            cache_offset as u32,
            window,
            out,
            None,
            None,
        )
    };
    let dim3 = Shape::new(vec![steps, num_heads, head_dim]);
    let storage = match fused(&out_shape) {
        Ok((s, _handle)) => s,
        Err(flat_err) => match fused(&dim3) {
            Ok((s, _handle)) => {
                let t = Tensor::new(
                    Arc::from(s),
                    dim3,
                    DType::F32,
                    grim_tensor::QuantProvenance::default(),
                    device.clone(),
                );
                return crate::block::reshaped_view(&t, &out_shape);
            }
            Err(e) if grim_nn::is_kernel_unimplemented(&e) => {
                let scale = 1.0 / (head_dim as f32).sqrt();
                return scalar_attention(
                    &q.to_vec_f32()?,
                    &k.to_vec_f32()?,
                    &v.to_vec_f32()?,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    steps,
                    kv_len,
                    cache_offset,
                    window,
                    scale,
                    softcap,
                    &dev,
                    &device,
                );
            }
            Err(_) => return Err(grim_core::error::Error::from(flat_err)),
        },
    };
    Ok(Tensor::new(
        Arc::from(storage),
        out_shape,
        DType::F32,
        grim_tensor::QuantProvenance::default(),
        device.clone(),
    ))
}

/// Concatenate two `[rows_a, width]` / `[rows_b, width]` tensors along rows (GPU-first).
/// Device path: fresh arena + two D2D copies (the `block.rs::cache_append_kv` primitive pair); host fallback only.
pub fn concat_rows_on_device(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let rows = a.shape().dims()[0] + b.shape().dims()[0];
    let width = *a.shape().dims().last().ok_or_else(|| {
        grim_core::error::Error::Backend("non-empty tensor required for concat".into())
    })?;
    let out_shape = Shape::new(vec![rows, width]);
    let dev = pick_device_for_storage_device(a.device());
    if let Ok(fresh) = dev.alloc_storage(&out_shape, DType::F32) {
        let a_ok = dev.copy_slice_into(
            fresh.as_ref(),
            a.storage().as_ref(),
            0,
            a.shape().elem_count(),
        );
        let b_ok = a_ok.and_then(|_| {
            dev.copy_slice_into(
                fresh.as_ref(),
                b.storage().as_ref(),
                a.shape().elem_count(),
                b.shape().elem_count(),
            )
        });
        if b_ok.is_ok() {
            return Ok(Tensor::new(
                Arc::from(fresh),
                out_shape,
                DType::F32,
                a.provenance().clone(),
                a.device().clone(),
            ));
        }
    }
    // Host fallback.
    let mut data = a.to_vec_f32()?;
    data.extend_from_slice(&b.to_vec_f32()?);
    let storage = dev.from_cpu(&data, &out_shape, DType::F32)?;
    Ok(Tensor::new(
        Arc::from(storage),
        out_shape,
        DType::F32,
        a.provenance().clone(),
        a.device().clone(),
    ))
}

/// NeoX RoPE for `[steps, num_heads * head_dim]` tensors (GPU-first).
/// Relabels to one head_dim-wide row per head (`(1, steps * num_heads, D)`, positions repeated per.
pub fn rope_2d_on_device(
    rope: &grim_nn::Rope,
    x: &Tensor,
    num_heads: usize,
    positions: &[u32],
) -> Result<Tensor> {
    let dims = x.shape().dims();
    let (steps, width) = (dims[0], dims[1]);
    debug_assert_eq!(width, num_heads * rope.config.dim);
    let head_dim = rope.config.dim;

    let mut ext_positions = Vec::with_capacity(steps * num_heads);
    for si in 0..steps {
        let pos = positions.get(si).copied().unwrap_or(si as u32);
        for _ in 0..num_heads {
            ext_positions.push(pos);
        }
    }

    let rows3 = crate::block::reshaped_view(x, &Shape::new(vec![1, steps * num_heads, head_dim]))?;
    let roped3 = rope.forward(&rows3, &ext_positions)?;
    crate::block::reshaped_view(&roped3, &Shape::new(vec![steps, width]))
}

/// Reference scalar attention with causal + sliding-window masking.
/// Direct port of `block.rs::cpu_attention_fallback`, taking explicit dims so loaders without a `BlockConfig` can use it.
#[allow(clippy::too_many_arguments)]
fn scalar_attention(
    q: &[f32],
    k_history: &[f32],
    v_history: &[f32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    steps: usize,
    kv_len: usize,
    cache_offset: usize,
    window: Option<usize>,
    scale: f32,
    softcap: Option<f32>,
    dev: &std::sync::Arc<dyn grim_tensor::backend::BackendDevice>,
    device: &Device,
) -> Result<Tensor> {
    let num_head_dims = num_heads * head_dim;
    let kv_stride = num_kv_heads * head_dim;
    let mut out = vec![0.0f32; steps * num_head_dims];

    for h in 0..num_heads {
        let kvh = (h * num_kv_heads) / num_heads;
        for t in 0..steps {
            let causal_limit = cache_offset + t;
            let window_start = match window {
                Some(w) => (causal_limit + 1).saturating_sub(w),
                None => 0,
            };
            let mut scores = vec![0.0f32; kv_len];
            for t2 in 0..kv_len {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[t * num_head_dims + h * head_dim + d]
                        * k_history[t2 * kv_stride + kvh * head_dim + d];
                }
                let mut s = dot * scale;
                if let Some(cap) = softcap {
                    if cap > 0.0 {
                        s = cap * (s / cap).tanh();
                    }
                }
                scores[t2] = s;
            }
            for (t2, s) in scores.iter_mut().enumerate() {
                if t2 > causal_limit || t2 < window_start {
                    *s = f32::NEG_INFINITY;
                }
            }

            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - mx).exp();
                sum += *s;
            }
            for s in &mut scores {
                *s /= sum;
            }
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for t2 in window_start..=causal_limit {
                    acc += scores[t2] * v_history[t2 * kv_stride + kvh * head_dim + d];
                }
                out[t * num_head_dims + h * head_dim + d] = acc;
            }
        }
    }

    let flat = Shape::new(vec![steps, num_head_dims]);
    let storage = dev.from_cpu(&out, &flat, DType::F32)?;
    Ok(Tensor::new(
        Arc::from(storage),
        flat,
        DType::F32,
        grim_tensor::QuantProvenance::default(),
        device.clone(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// PLAN-reduce-d2h-h2d A2: sticky failure records once per config and the
    /// stats accessor reports it. Uses a sentinel key no real model uses.
    #[test]
    fn qkv_sticky_failure_records_once() {
        let key = (
            usize::MAX,
            usize::MAX - 1,
            usize::MAX - 2,
            "Cpu".to_string(),
        );
        assert!(!qkv_sticky_failed(&key));
        // Parallel lib tests may insert OTHER keys concurrently, so only
        // monotonicity + idempotence of THIS key can be asserted.
        let (_, _, sticky_before) = qkv_arena_fallback_stats();
        qkv_record_sticky_failure(key.clone(), "test");
        assert!(qkv_sticky_failed(&key));
        // Recording twice does not duplicate the entry.
        qkv_record_sticky_failure(key.clone(), "test");
        // The same geometry on another backend is a different key.
        let mut other = key.clone();
        other.3 = "Rocm(0)".to_string();
        assert!(!qkv_sticky_failed(&other));
        let (_, _, sticky_after) = qkv_arena_fallback_stats();
        assert!(
            sticky_after > sticky_before,
            "sticky count must grow at least once for a new key"
        );
    }

    /// P2: native arena attention must not silently fall back during decode.
    /// GPU CI runs ignored tests with `GRIM_RUN_GPU_TESTS=1`.
    #[test]
    #[ignore = "GPU-only P2 fallback budget; run with GRIM_RUN_GPU_TESTS=1 cargo test -p grim-models-transformer --lib -- --ignored qkv_arena_fallback_rate_stays_within_budget"]
    fn qkv_arena_fallback_rate_stays_within_budget() {
        const DECODE_STEPS: u64 = 1_000;
        const MAX_FALLBACKS_PER_1K: u64 = 0;
        assert!(
            grim_backend_rocm::gpu_test_enabled(),
            "P2 fallback budget requires GRIM_RUN_GPU_TESTS=1"
        );
        let _gpu_guard = grim_backend_rocm::device::util::gpu_test_lock();
        let dev = grim_backend_rocm::RocmDevice::try_new(0)
            .expect("P2 fallback budget requires a usable ROCm device");
        let device = Device::Rocm(0);
        let num_heads = 2;
        let num_kv_heads = 1;
        let head_dim = 8;
        let kv_len = 4;
        let kv_stride = num_kv_heads * head_dim;
        let shape = Shape::new(vec![kv_len, kv_stride]);
        let k = vec![0.125; kv_len * kv_stride];
        let v = vec![0.25; kv_len * kv_stride];
        let k_arena = dev.from_cpu(&k, &shape, DType::F32).expect("k arena");
        let v_arena = dev.from_cpu(&v, &shape, DType::F32).expect("v arena");
        let q = vec![0.5; num_heads * head_dim];
        let (attempts_before, fallbacks_before, _) = qkv_arena_fallback_stats();

        for _ in 0..DECODE_STEPS {
            fused_or_scalar_attention_arena(
                &q,
                k_arena.as_ref(),
                v_arena.as_ref(),
                kv_len,
                num_heads,
                num_kv_heads,
                head_dim,
                1,
                None,
                &device,
            )
            .expect("native arena attention");
        }

        let (attempts_after, fallbacks_after, _) = qkv_arena_fallback_stats();
        assert_eq!(
            attempts_after - attempts_before,
            DECODE_STEPS,
            "every decode step must attempt native arena attention"
        );
        assert!(
            fallbacks_after - fallbacks_before <= MAX_FALLBACKS_PER_1K,
            "arena attention fell back {} times per {DECODE_STEPS} decode steps",
            fallbacks_after - fallbacks_before,
        );
    }

    /// Audit gate: the paged fallback's gather must follow the BLOCK TABLE, not assume the arena is linear history.
    /// Pages are filled with position-encoded values in permuted physical order; the gather must reconstruct linear.
    #[test]
    fn gather_paged_history_follows_block_table() {
        let page_size = 4usize;
        let row_elems = 2usize;
        let kv_seq_len = 10usize; // 2.5 pages → 3-page block table
        // Physical arena where row r holds value r as [r.0, r.25].
        let n_pages = 5usize;
        let mut arena = vec![0.0f32; n_pages * page_size * row_elems];
        for r in 0..n_pages * page_size {
            arena[r * row_elems] = r as f32;
            arena[r * row_elems + 1] = r as f32 + 0.25;
        }
        // Logical pages 0..3 map to PHYSICAL pages 4, 0, 3 (permuted).
        let block_table = vec![4usize, 0, 3];

        let got = gather_paged_history(&arena, &block_table, page_size, row_elems, kv_seq_len)
            .expect("gather");

        assert_eq!(got.len(), kv_seq_len * row_elems);
        for pos in 0..kv_seq_len {
            let expect_row = (block_table[pos / page_size] * page_size + pos % page_size) as f32;
            assert_eq!(got[pos * row_elems], expect_row, "logical pos {pos}");
            assert_eq!(
                got[pos * row_elems + 1],
                expect_row + 0.25,
                "logical pos {pos}"
            );
        }

        // Short block table must error, never fabricate.
        let short = gather_paged_history(&arena, &[0], page_size, row_elems, kv_seq_len);
        assert!(short.is_err(), "short block table must error");
    }

    /// The scalar fallback must match a straightforward textbook reference
    /// with causal + sliding-window masking, including at nonzero offsets.
    #[test]
    fn scalar_attention_matches_reference_with_window() {
        let num_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 8;
        let kv_len = 24usize;
        let steps = 3usize;
        const TEST_WINDOW: usize = 10;
        let window = Some(TEST_WINDOW);

        let mut q = vec![0.0f32; steps * num_heads * head_dim];
        let mut k = vec![0.0f32; kv_len * num_kv_heads * head_dim];
        let mut v = vec![0.0f32; kv_len * num_kv_heads * head_dim];
        let mut seed = 0x1234_5678u64;
        let mut rand = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        for x in &mut q {
            *x = rand();
        }
        for x in &mut k {
            *x = rand();
        }
        for x in &mut v {
            *x = rand();
        }

        let dev: std::sync::Arc<dyn grim_tensor::backend::BackendDevice> =
            pick_device_for_storage_device(&Device::Cpu);
        let got = scalar_attention(
            &q,
            &k,
            &v,
            num_heads,
            num_kv_heads,
            head_dim,
            steps,
            kv_len,
            kv_len - steps,
            window,
            1.0 / (head_dim as f32).sqrt(),
            None,
            &dev,
            &Device::Cpu,
        )
        .unwrap();
        let got = got.to_vec_f32().unwrap();

        // Independent reference.
        let scale = 1.0 / (head_dim as f32).sqrt();
        let kv_stride = num_kv_heads * head_dim;
        let cache_offset = kv_len - steps;
        for t in 0..steps {
            for h in 0..num_heads {
                let kvh = (h * num_kv_heads) / num_heads;
                let causal_limit = cache_offset + t;
                let window_start = (causal_limit + 1).saturating_sub(TEST_WINDOW);
                let mut scores = Vec::with_capacity(causal_limit - window_start + 1);
                for t2 in window_start..=causal_limit {
                    let mut dot = 0.0;
                    for d in 0..head_dim {
                        dot += q[t * num_heads * head_dim + h * head_dim + d]
                            * k[t2 * kv_stride + kvh * head_dim + d];
                    }
                    scores.push(dot * scale);
                }
                let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let sum: f32 = scores.iter().map(|s| (s - mx).exp()).sum();
                for d in 0..head_dim {
                    let mut acc = 0.0;
                    for (i, s) in scores.iter().enumerate() {
                        let t2 = window_start + i;
                        acc += ((s - mx).exp() / sum) * v[t2 * kv_stride + kvh * head_dim + d];
                    }
                    let expect = acc;
                    let idx = t * num_heads * head_dim + h * head_dim + d;
                    assert!(
                        (got[idx] - expect).abs() < 1e-5,
                        "t={t} h={h} d={d}: got {} expect {}",
                        got[idx],
                        expect
                    );
                }
            }
        }
    }

    /// WI-X2: the arena entry must produce byte-identical results to the host-history entry when the device has
    /// no fused kernel (CPU) - the arena path degrades to a materialize-and-fallback, never to wrong math.
    #[test]
    fn arena_attention_matches_host_history_path() {
        let num_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 8;
        let kv_len = 24usize;
        let steps = 3usize;
        const TEST_WINDOW: usize = 10;
        let window = Some(TEST_WINDOW);
        let kv_stride = num_kv_heads * head_dim;

        let mut seed = 0xfeed_beefu64;
        let mut rand = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let q: Vec<f32> = (0..steps * num_heads * head_dim).map(|_| rand()).collect();
        let k: Vec<f32> = (0..kv_len * kv_stride).map(|_| rand()).collect();
        let v: Vec<f32> = (0..kv_len * kv_stride).map(|_| rand()).collect();

        let device = Device::Cpu;
        let host = fused_or_scalar_attention(
            &q,
            &k,
            &v,
            num_heads,
            num_kv_heads,
            head_dim,
            steps,
            window,
            &device,
        )
        .expect("host-history attention");

        // Arena holding exactly kv_len rows, laid out [kv_len, kv_stride].
        let shape = Shape::new(vec![kv_len, kv_stride]);
        let cpu_dev = grim_nn::modules::pick_device_for_storage_device(&device);
        let k_arena = cpu_dev.from_cpu(&k, &shape, DType::F32).expect("k arena");
        let v_arena = cpu_dev.from_cpu(&v, &shape, DType::F32).expect("v arena");

        let arena = fused_or_scalar_attention_arena(
            &q,
            k_arena.as_ref(),
            v_arena.as_ref(),
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            steps,
            window,
            &device,
        )
        .expect("arena attention");

        let a = host.to_vec_f32().expect("host vec");
        let b = arena.to_vec_f32().expect("arena vec");
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() < 1e-6,
                "arena/host divergence at [{i}]: {x} vs {y}"
            );
        }
    }

    // ── CM-8 phase 1: Hadamard-rotated INT8 KV ─────────────────────────────

    /// Deterministic LCG in [-1, 1) so the fixtures are reproducible.
    fn cm8_rand(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    fn cm8_matvec(h: &[f32], x: &[f32], n: usize) -> Vec<f32> {
        (0..n)
            .map(|r| (0..n).map(|c| h[r * n + c] * x[c]).sum())
            .collect()
    }

    /// The per-head rotation must be the normalized Hadamard from the CPU
    /// oracle: it matches the matrix product, is an involution (H·H = I), and
    /// preserves dot products (orthonormal). That last property is what lets
    /// the pack side rotate K/V and the unpack side fold the inverse into Q
    /// and the V output without changing the attention result.
    #[test]
    fn hadamard_head_segments_matches_oracle_and_preserves_dots() {
        use grim_quant::hadamard::build_hadamard_matrix;

        let (heads, dim, rows) = (2usize, 64usize, 3usize);
        let stride = heads * dim;
        let mut seed = 0xC0FFEEu64;
        let mut data: Vec<f32> = (0..rows * stride).map(|_| cm8_rand(&mut seed)).collect();
        let orig = data.clone();

        hadamard_head_segments(&mut data, heads, dim);

        let h = build_hadamard_matrix(dim as u32);
        for row in 0..rows {
            for head in 0..heads {
                let base = row * stride + head * dim;
                let want = cm8_matvec(&h, &orig[base..base + dim], dim);
                for (d, w) in want.iter().enumerate() {
                    assert!(
                        (data[base + d] - w).abs() <= 1e-5,
                        "row {row} head {head} dim {d}: {} != {w}",
                        data[base + d]
                    );
                }
            }
        }

        // Involution: rotating again restores the input exactly (up to f32).
        hadamard_head_segments(&mut data, heads, dim);
        for (a, b) in data.iter().zip(&orig) {
            assert!((a - b).abs() <= 1e-5, "round trip drifted: {a} vs {b}");
        }

        // Dot products are preserved: dot(Hx, Hy) == dot(x, y) within 1e-5.
        let mut x: Vec<f32> = (0..dim).map(|_| cm8_rand(&mut seed)).collect();
        let mut y: Vec<f32> = (0..dim).map(|_| cm8_rand(&mut seed)).collect();
        let dot_before: f32 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
        hadamard_head_segments(&mut x, 1, dim);
        hadamard_head_segments(&mut y, 1, dim);
        let dot_after: f32 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
        assert!(
            (dot_before - dot_after).abs() <= 1e-5,
            "dot product changed under rotation: {dot_before} -> {dot_after}"
        );
    }

    /// INT8 KV is symmetric per-tensor (scale = amax / 127), so one outlier
    /// sets the scale for every element. Rotating first spreads the outlier
    /// over the head, lowering amax and therefore the reconstruction error at
    /// the same bit width - the whole reason CM-8 rotates before packing.
    #[test]
    fn hadamard_rotated_int8_kv_error_not_worse() {
        let (heads, dim, rows) = (2usize, 64usize, 2usize);
        let stride = heads * dim;
        // Outlier-heavy fixture: small values plus a dominant spike per head.
        let mut seed = 0xBADD_1CEu64;
        let mut data: Vec<f32> = (0..rows * stride)
            .map(|_| cm8_rand(&mut seed) * 0.5)
            .collect();
        for row in 0..rows {
            for head in 0..heads {
                let base = row * stride + head * dim;
                data[base + 3] = 42.0;
                data[base + 17] = -31.0;
            }
        }

        // The Int8 arm of `quantize_kv_block`: symmetric per-tensor round trip.
        let int8_roundtrip = |block: &[f32]| -> Vec<f32> {
            let amax = block.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            block
                .iter()
                .map(|x| (x / scale).round().clamp(-127.0, 127.0) * scale)
                .collect()
        };
        let mse = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>() / a.len() as f32
        };

        let plain_err = mse(&data, &int8_roundtrip(&data));

        let mut rotated = data.clone();
        hadamard_head_segments(&mut rotated, heads, dim);
        let mut back = int8_roundtrip(&rotated);
        hadamard_head_segments(&mut back, heads, dim);
        let rot_err = mse(&data, &back);

        assert!(
            rot_err <= plain_err,
            "rotated INT8 KV error {rot_err} must not exceed unrotated {plain_err}"
        );
        assert!(
            rot_err < plain_err * 0.5,
            "rotation should meaningfully spread the outlier: {rot_err} vs {plain_err}"
        );
    }

    /// Only the INT8 paged format gets a rotation, and only when a per-head
    /// Hadamard exists (power-of-two head_dim). Every other format keeps the
    /// pre-CM-8 dequant path byte-identical.
    #[test]
    fn kv_hadamard_supported_only_for_int8_pow2_head_dim() {
        use grim_tensor::PagedKvQuantFormat as F;
        assert!(kv_hadamard_supported(F::Int8, 128));
        assert!(kv_hadamard_supported(F::Int8, 2));
        assert!(!kv_hadamard_supported(F::Int8, 1));
        assert!(
            !kv_hadamard_supported(F::Int8, 96),
            "96 is not a power of two"
        );
        assert!(!kv_hadamard_supported(F::WhiteCrow, 128));
        assert!(!kv_hadamard_supported(F::NutFp4, 64));
    }

    /// The rotation is opt-in: only explicit on-spellings enable it, so an
    /// unset environment keeps the existing KV path.
    #[test]
    fn kv_hadamard_request_is_opt_in() {
        for on in ["1", "true", "on", "yes", "hadamard", " ON "] {
            assert!(kv_hadamard_requested_from(Some(on)), "{on:?} must enable");
        }
        for off in [None, Some("0"), Some("off"), Some("false"), Some("")] {
            assert!(!kv_hadamard_requested_from(off), "{off:?} must not enable");
        }
    }
}

// Env-gate regression (dats-demm §4 dedup): the canonical kill switch is
// `GRIM_FUSED_QKV=0`; the retired `GRIM_QKV_FUSED` spelling must no longer
// have any effect.
#[cfg(test)]
mod env_gate_tests {
    use super::fused_qkv_enabled;

    #[test]
    fn fused_qkv_gate_canonical_spelling_only() {
        // SAFETY: the static lock serializes env mutation within this test
        // binary; no other test reads these vars concurrently.
        static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            std::env::remove_var("GRIM_FUSED_QKV");
            std::env::remove_var("GRIM_QKV_FUSED");
            assert!(fused_qkv_enabled(), "default must be enabled");

            std::env::set_var("GRIM_FUSED_QKV", "0");
            assert!(!fused_qkv_enabled(), "canonical spelling must disable");

            std::env::remove_var("GRIM_FUSED_QKV");
            std::env::set_var("GRIM_QKV_FUSED", "0");
            assert!(
                fused_qkv_enabled(),
                "retired GRIM_QKV_FUSED spelling must be ignored"
            );

            std::env::remove_var("GRIM_QKV_FUSED");
        }
    }
}

#[cfg(test)]
mod telemetry_gpu_tests {
    use super::{fused_or_scalar_attention_arena, qkv_arena_fallback_stats};

    /// C5 split + telemetry budget: on ROCm the arena path must count exactly
    /// one device attempt per call alongside correct numerics. A numeric-only
    /// assertion cannot tell "device served" from "silently fell back every
    /// token" — the counters can. Distinctive dims (3,1,16) avoid sticky
    /// collisions with other tests sharing this process.
    #[test]
    #[ignore]
    fn arena_device_attempt_counted_with_correct_numerics_on_gpu() {
        if !grim_backend_rocm::device::util::gpu_test_enabled() {
            eprintln!("Skipping GPU test (set GRIM_RUN_GPU_TESTS=1)");
            return;
        }
        let dev = match grim_backend_rocm::RocmDevice::try_new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("ROCm device 0 not available: {e}");
                return;
            }
        };
        let _guard = grim_backend_rocm::device::util::gpu_test_lock();
        use grim_tensor::CoreTensorOps;
        let (nh, nkv, hd, kv_len, steps) = (3usize, 1usize, 16usize, 4usize, 2usize);
        let q: Vec<f32> = (0..steps * nh * hd)
            .map(|i| ((i % 13) as f32 * 0.07) - 0.4)
            .collect();
        let k: Vec<f32> = (0..kv_len * nkv * hd)
            .map(|i| ((i % 11) as f32 * 0.05) - 0.2)
            .collect();
        let v: Vec<f32> = (0..kv_len * nkv * hd)
            .map(|i| ((i % 7) as f32 * 0.09) - 0.3)
            .collect();
        let k_shape = grim_tensor::Shape::new(vec![kv_len, nkv * hd]);
        let k_arena = dev.from_cpu(&k, &k_shape, grim_tensor::DType::F32).unwrap();
        let v_arena = dev.from_cpu(&v, &k_shape, grim_tensor::DType::F32).unwrap();
        let device = grim_tensor::Device::Rocm(0);

        let (a0, f0, _) = qkv_arena_fallback_stats();
        let out = fused_or_scalar_attention_arena(
            &q,
            k_arena.as_ref(),
            v_arena.as_ref(),
            kv_len,
            nh,
            nkv,
            hd,
            steps,
            None,
            &device,
        )
        .expect("arena attention must stay Ok on GPU");
        let (a1, f1, _) = qkv_arena_fallback_stats();
        assert_eq!(a1, a0 + 1, "exactly one device attempt per call");
        assert!(
            f1 == f0 || f1 == f0 + 1,
            "at most one fallback per call (device served or sticky-recorded once)"
        );
        let out_v = out.to_vec_f32().unwrap();
        assert_eq!(out_v.len(), steps * nh * hd);
        assert!(out_v.iter().all(|x| x.is_finite()), "outputs finite");
        // Reference: the file's own scalar oracle over the same rows (exact
        // kernel semantics — scale, causal limits, GQA grouping — by
        // construction, instead of a hand-rolled copy that can drift).
        let dev_host = super::pick_device_for_storage_device(&device);
        let expected = super::scalar_attention(
            &q,
            &k,
            &v,
            nh,
            nkv,
            hd,
            steps,
            kv_len,
            kv_len - steps,
            None,
            1.0 / (hd as f32).sqrt(),
            None,
            &dev_host,
            &device,
        )
        .expect("scalar oracle")
        .to_vec_f32()
        .unwrap();
        for (i, (g, r)) in out_v.iter().zip(&expected).enumerate() {
            assert!(
                (g - r).abs() < 1e-3,
                "idx {i}: device {g} vs host reference {r}"
            );
        }
    }
}

#[cfg(test)]
mod telemetry_budget_tests {
    use super::{fused_or_scalar_attention_arena, qkv_arena_fallback_stats};

    /// Telemetry budget: a supported config must serve every call on-device —
    /// zero fallbacks across repeated calls. A fallback burns a full-arena
    /// D2H per token; the budget pins that this config never pays it. Uses
    /// the same known-served dims as the C5 test.
    #[test]
    #[ignore]
    fn supported_config_has_zero_fallbacks_across_calls() {
        if !grim_backend_rocm::device::util::gpu_test_enabled() {
            eprintln!("Skipping GPU test (set GRIM_RUN_GPU_TESTS=1)");
            return;
        }
        let dev = match grim_backend_rocm::RocmDevice::try_new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("ROCm device 0 not available: {e}");
                return;
            }
        };
        let _guard = grim_backend_rocm::device::util::gpu_test_lock();
        use grim_tensor::CoreTensorOps;
        let (nh, nkv, hd, kv_len, steps) = (3usize, 1usize, 16usize, 4usize, 2usize);
        let q: Vec<f32> = (0..steps * nh * hd)
            .map(|i| ((i % 13) as f32 * 0.07) - 0.4)
            .collect();
        let k: Vec<f32> = (0..kv_len * nkv * hd)
            .map(|i| ((i % 11) as f32 * 0.05) - 0.2)
            .collect();
        let v: Vec<f32> = (0..kv_len * nkv * hd)
            .map(|i| ((i % 7) as f32 * 0.09) - 0.3)
            .collect();
        let k_shape = grim_tensor::Shape::new(vec![kv_len, nkv * hd]);
        let k_arena = dev.from_cpu(&k, &k_shape, grim_tensor::DType::F32).unwrap();
        let v_arena = dev.from_cpu(&v, &k_shape, grim_tensor::DType::F32).unwrap();
        let device = grim_tensor::Device::Rocm(0);

        const CALLS: u64 = 8;
        let (a0, f0, _) = qkv_arena_fallback_stats();
        for _ in 0..CALLS {
            fused_or_scalar_attention_arena(
                &q,
                k_arena.as_ref(),
                v_arena.as_ref(),
                kv_len,
                nh,
                nkv,
                hd,
                steps,
                None,
                &device,
            )
            .expect("arena attention must stay Ok");
        }
        let (a1, f1, _) = qkv_arena_fallback_stats();
        assert_eq!(a1 - a0, CALLS, "every call must attempt device");
        assert_eq!(
            f1, f0,
            "supported config must never fall back (budget: 0 fallbacks)"
        );
    }
}
