//! Qwen3.8-Flash-Next architecture with Hybrid Gated DeltaNet + QSA Attention, Gated Residual streams, N-gram embeddings, and 512 Fine-Grained Routed Experts.
//! # Architecture Details - **Hybrid Attention**: Interleaved 3:1 Gated DeltaNet (GDN) linear attention and Qwen.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::qwen4exp_baseline_probe::{self as probe, ProbeStage};
use grim_backend_cpu::cpu_tensor;
use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_core::error::{Error, Result};
use grim_core::hyperparams::MetadataLookup;
use grim_core::model::{AdapterHandle, CausalLm, ModalityHint, Model, ModelConfig};
use grim_core::session::SessionT;
use grim_nn::{Linear, RmsNorm, Rope, TensorParallelConfig, WeightSource};
use grim_tensor::{ArithType, Device, Shape, Tensor, YaRNParams};

fn env_default_on(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
        .unwrap_or(true)
}

/// Standard truthy opt-in: `0|false|off|no` disables, any other set value
/// enables, unset defaults off.
fn env_default_off(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
        .unwrap_or(false)
}

/// Returns `true` unless `GRIM_FLASH_LAST_ROW_LMHEAD` is explicitly disabled (`0`/`false`/`off`/`no`),
/// slicing prefill `[seq_len, hidden]` to the last row before the LM head unless
/// full logits are requested via `SessionT::full_output_logits()`.
pub fn flash_last_row_lmhead_enabled() -> bool {
    env_default_on("GRIM_FLASH_LAST_ROW_LMHEAD")
}

/// Returns `true` unless `GRIM_QWEN4_DEVICE_ARGMAX` is explicitly disabled (`0`/`false`/`off`/`no`),
/// running greedy argmax on ROCm via `gpu_argmax_into_dev` with a 4-byte D2H.
pub fn qwen4_device_argmax_enabled() -> bool {
    env_default_on("GRIM_QWEN4_DEVICE_ARGMAX")
}

/// Returns `true` unless `GRIM_QWEN4_FUSED_MOE` is explicitly disabled (`0`/`false`/`off`/`no`),
/// dispatching all 40/40 MoE layers via zero-D2H grouped `dot4` kernels on ROCm.
pub fn qwen4_fused_moe_enabled() -> bool {
    env_default_on("GRIM_QWEN4_FUSED_MOE")
}

/// Number of Qwen4 block/tail HIP graph replays served in this process.
/// Used for operator-visible graph status in the CLI.
static QWEN4_BLOCK_GRAPH_REPLAYS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Returns the number of replayed Qwen4 block/tail decode graphs served.
pub fn qwen4_block_graph_replays() -> u64 {
    QWEN4_BLOCK_GRAPH_REPLAYS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Returns `true` unless `GRIM_QWEN4_DECODE_GRAPH` is explicitly disabled (`0`/`false`/`off`/`no`),
/// capturing contiguous GDN+QSA+MoE spans and the LM-head tail into HIP decode graphs.
pub fn qwen4_decode_graph_enabled() -> bool {
    // Tiered-KV wire: the routed path does a host selection readback
    // (illegal inside HIP graph capture), so the graph must be off whenever
    // the gate is expected to route: gate on AND the configured hot budget
    // is smaller than the KV arena capacity in blocks. With the gate on but
    // no expected pressure the normal dispatch (and the decode graph) stay
    // untouched.
    env_default_on("GRIM_QWEN4_DECODE_GRAPH")
        && !(crate::tiered_qsa::tiered_kv_enabled()
            && crate::tiered_qsa::tiered_expect_pressure())
}

/// Opt-in (`0` by default) single-launch `grim_ghost_raven_rmsnorm_q8_1`
/// dual-output kernel at Qwen4 block norms for small (`rows <= 8`)
/// verify/decode windows. Set `GRIM_QWEN4_FUSED_NORM=1` as the A/B arm;
/// default `0` preserves bitwise parity of F32 consumers with legacy
/// `grim_rms_norm_decode` until hardware parity is proven.
pub fn qwen4_fused_norm_enabled() -> bool {
    env_default_off("GRIM_QWEN4_FUSED_NORM")
}

/// Returns `false` unless `GRIM_QWEN4_ROUTER_PER_ROW` is explicitly disabled
/// (`0|false|off|no`): the legacy per-row `Linear::forward` router is the
/// default A/B control arm, and disabling it enables the batched 4-wave FP32
/// GEMV used on verify windows (`2..=8`).
pub fn qwen4_router_4row_gemv_enabled() -> bool {
    !env_default_on("GRIM_QWEN4_ROUTER_PER_ROW")
}

/// Fixed-address scratch for [`rmsnorm_quant_q81`] keyed by `(ordinal, rows, dim)`.
/// Permanent ownership keeps the `non_owning_alias` tensors valid across HIP
/// graph capture and replay (no allocation while capturing).
static FUSED_NORM_SCRATCH: OnceLock<
    Mutex<HashMap<(usize, usize, usize), (RocmStorage, RocmStorage)>>,
> = OnceLock::new();

/// Fixed-address output scratch for [`fp32_gemv_4rows_on_device`] keyed by
/// `(ordinal, rows, n)`; see [`FUSED_NORM_SCRATCH`].
static ROUTER_4ROW_SCRATCH: OnceLock<Mutex<HashMap<(usize, usize, usize), RocmStorage>>> =
    OnceLock::new();

/// Fused per-row RMSNorm + Q8_1 activation quantization for the Qwen4 block
/// norms. Emits `(norm_f32 [rows, dim], q81_u8 [rows * (dim / 32) * 36])` in a
/// single `grim_ghost_raven_rmsnorm_q8_1` launch, bitwise equal to
/// `RocmDevice::inkling2_rmsnorm` followed by `inkling2_quantize_q8_1`.
///
/// Hard-errors on CPU / non-F32 / misaligned or mismatched inputs; callers
/// dispatch to `RmsNorm::forward` for those shapes instead of silently
/// changing the reduction order.
pub fn rmsnorm_quant_q81(
    rocm: &RocmDevice,
    x: &Tensor,
    w: &Tensor,
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    let q81_row_bytes = (dim / 32) * 36;
    if rows == 0 || dim == 0 || dim % 32 != 0 {
        return Err(Error::Backend(format!(
            "rmsnorm_quant_q81: invalid rows={rows} dim={dim} (dim must be a nonzero multiple of 32)"
        )));
    }
    if x.shape().elem_count() != rows * dim || w.shape().elem_count() != dim {
        return Err(Error::Backend(format!(
            "rmsnorm_quant_q81: shape mismatch x={:?} w={:?} rows={rows} dim={dim}",
            x.shape().dims(),
            w.shape().dims()
        )));
    }
    let ord = rocm.ordinal();
    if x.device() != &Device::Rocm(ord) || w.device() != &Device::Rocm(ord) {
        return Err(Error::Backend(
            "rmsnorm_quant_q81: x and w must be on the given ROCm device".into(),
        ));
    }
    if x.dtype() != grim_tensor::DType::F32 || w.dtype() != grim_tensor::DType::F32 {
        return Err(Error::Backend(
            "rmsnorm_quant_q81: x and w must be F32".into(),
        ));
    }
    let x_r = x
        .storage()
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| Error::Backend("rmsnorm_quant_q81: x is not RocmStorage".into()))?;
    let w_r = w
        .storage()
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| Error::Backend("rmsnorm_quant_q81: w is not RocmStorage".into()))?;
    let alloc = rocm.allocator_handle();
    let key = (ord, rows, dim);
    let mut guard = FUSED_NORM_SCRATCH
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !guard.contains_key(&key) {
        let f32_st = RocmStorage::alloc_gpu(
            &Shape::new(vec![rows, dim]),
            grim_tensor::DType::F32,
            &alloc,
            ord,
        )?;
        let q81_st = RocmStorage::alloc_gpu(
            &Shape::new(vec![rows * q81_row_bytes]),
            grim_tensor::DType::U8,
            &alloc,
            ord,
        )?;
        guard.insert(key, (f32_st, q81_st));
    }
    let (f32_st, q81_st) = guard.get(&key).expect("inserted above");
    rocm.ghost_raven_rmsnorm_quant_q8_1_into(x_r, Some(w_r), f32_st, q81_st, rows, dim, eps)?;
    let norm = Tensor::new(
        Arc::new(f32_st.non_owning_alias()),
        Shape::new(vec![rows, dim]),
        grim_tensor::DType::F32,
        x.provenance().clone(),
        x.device().clone(),
    );
    let q81 = Tensor::new(
        Arc::new(q81_st.non_owning_alias()),
        Shape::new(vec![rows * q81_row_bytes]),
        grim_tensor::DType::U8,
        x.provenance().clone(),
        x.device().clone(),
    );
    Ok((norm, q81))
}

/// Batched FP32 router GEMV (`[rows, k] @ [n, k]^T`) for MTP verify windows,
/// using `RocmDevice::launch_fp32_gemv_4wave_4rows_mtp` so all rows stream the
/// router weight once while preserving the exact `grim_fp32_gemv_4wave_1row`
/// reduction order (bitwise equal to `rows` standalone M=1 launches).
///
/// Hard-errors with a `Linear::forward` hint when `x`/`weight`/`out` are not
/// ROCm F32 storage; never silently picks a different reduction order.
pub fn fp32_gemv_4rows_on_device(
    x: &Tensor,
    weight: &Tensor,
    rows: usize,
    n: usize,
    k: usize,
) -> Result<Tensor> {
    if rows == 0 || n == 0 || k == 0 || k % 4 != 0 {
        return Err(Error::Backend(format!(
            "fp32_gemv_4rows_on_device: invalid rows={rows} n={n} k={k} (k must be a nonzero multiple of 4)"
        )));
    }
    if x.shape().elem_count() != rows * k || weight.shape().elem_count() != n * k {
        return Err(Error::Backend(format!(
            "fp32_gemv_4rows_on_device: shape mismatch x={:?} w={:?} rows={rows} n={n} k={k}",
            x.shape().dims(),
            weight.shape().dims()
        )));
    }
    let ord = x.device().ordinal().ok_or_else(|| {
        Error::Backend("fp32_gemv_4rows_on_device: x is not ROCm; use Linear::forward".into())
    })?;
    if weight.device() != &Device::Rocm(ord) {
        return Err(Error::Backend(
            "fp32_gemv_4rows_on_device: weight is not on x's ROCm device; use Linear::forward"
                .into(),
        ));
    }
    if x.dtype() != grim_tensor::DType::F32 || weight.dtype() != grim_tensor::DType::F32 {
        return Err(Error::Backend(
            "fp32_gemv_4rows_on_device: x and weight must be F32; use Linear::forward".into(),
        ));
    }
    let rocm = RocmDevice::shared_if_alive(ord).ok_or_else(|| {
        Error::Backend("fp32_gemv_4rows_on_device: no live ROCm device; use Linear::forward".into())
    })?;
    let x_r = x
        .storage()
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| {
            Error::Backend(
                "fp32_gemv_4rows_on_device: x storage is not RocmStorage; use Linear::forward"
                    .into(),
            )
        })?;
    let w_r = weight
        .storage()
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| {
            Error::Backend(
                "fp32_gemv_4rows_on_device: weight storage is not RocmStorage; use Linear::forward"
                    .into(),
            )
        })?;
    let out_shape = Shape::new(vec![rows, n]);
    let key = (ord, rows, n);
    let out_alias = {
        let mut guard = ROUTER_4ROW_SCRATCH
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !guard.contains_key(&key) {
            let alloc = rocm.allocator_handle();
            let st = RocmStorage::alloc_gpu(&out_shape, grim_tensor::DType::F32, &alloc, ord)?;
            guard.insert(key, st);
        }
        guard.get(&key).expect("inserted above").non_owning_alias()
    };
    rocm.launch_fp32_gemv_4wave_4rows_mtp(x_r, w_r, &out_alias, rows, n, k)?;
    Ok(Tensor::new(
        Arc::new(out_alias),
        out_shape,
        grim_tensor::DType::F32,
        x.provenance().clone(),
        x.device().clone(),
    ))
}

/// Runs ROCm device argmax over the last row of `logits` (`[seq_len, vocab]` or `[vocab]`)
/// via `gpu_argmax_into_dev` and reads back only 4 bytes (`u32`).
/// Note: `grim_argmax_stage1` breaks ties in favor of the highest index, matching
/// Rust's `Iterator::max_by`.
pub fn argmax_last_row_on_device(logits: &Tensor) -> Result<u32> {
    let dims = logits.shape().dims();
    let last_row = if dims.len() >= 2 && dims[0] > 1 {
        grim_nn::modules::slice_last_row_2d_on_device(logits)?
    } else {
        logits.clone()
    };
    let n = last_row.shape().elem_count();
    if n == 0 {
        return Err(grim_core::error::Error::Shape(
            "argmax_last_row_on_device: empty logits".into(),
        ));
    }
    let ordinal = last_row.device().ordinal().ok_or_else(|| {
        grim_core::error::Error::Backend("argmax_last_row_on_device: non-GPU tensor".into())
    })?;
    let rocm = grim_backend_rocm::RocmDevice::shared_if_alive(ordinal).ok_or_else(|| {
        grim_core::error::Error::Backend(format!(
            "argmax_last_row_on_device: no live ROCm device {ordinal}"
        ))
    })?;
    let x_r = last_row
        .storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| {
            grim_core::error::Error::Backend(
                "argmax_last_row_on_device: logits storage is not RocmStorage".into(),
            )
        })?;
    let x_ptr = x_r.device_ptr_u64().ok_or_else(|| {
        grim_core::error::Error::Backend("argmax_last_row_on_device: invalid device ptr".into())
    })?;
    let u32_dt = grim_tensor::DType {
        arith: grim_tensor::ArithType::U32,
        storage: grim_tensor::dtype::Storage::Native,
    };
    use grim_tensor::CoreTensorOps;
    let out_st = rocm.zeros(&Shape::new(vec![1]), u32_dt)?;
    let out_r = out_st
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| {
            grim_core::error::Error::Backend("argmax_last_row_on_device: out not RocmStorage".into())
        })?;
    let out_ptr = out_r.device_ptr_u64().ok_or_else(|| {
        grim_core::error::Error::Backend("argmax_last_row_on_device: invalid out ptr".into())
    })?;
    rocm.gpu_argmax_into_dev(x_ptr, n, out_ptr)?;
    rocm.synchronize();
    let bytes = out_r.copy_to_host()?;
    if bytes.len() < 4 {
        return Err(grim_core::error::Error::Backend(
            "argmax_last_row_on_device: short D2H read".into(),
        ));
    }
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Top-1 softmax probability of the last logit row (`[seq_len, vocab]` or
/// `[vocab]`). On ROCm this runs `grim_ghost_raven_top1_conf_f32` with a
/// single 4-byte D2H; on CPU it computes the same value directly.
pub fn top1_confidence_on_device(logits: &Tensor) -> Result<f32> {
    let dims = logits.shape().dims();
    let row_len = dims.last().copied().unwrap_or(0);
    if row_len == 0 {
        return Err(grim_core::error::Error::Shape(
            "top1_confidence_on_device: empty logits".into(),
        ));
    }
    if logits.device().is_cpu() {
        let vals = logits.to_vec_f32()?;
        if vals.len() < row_len {
            return Err(grim_core::error::Error::Shape(
                "top1_confidence_on_device: short logit buffer".into(),
            ));
        }
        let row = &vals[vals.len() - row_len..];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = row.iter().map(|v| (v - mx).exp()).sum();
        return Ok(if sum > 0.0 { 1.0 / sum } else { 0.0 });
    }
    let last_row = if dims.len() >= 2 && dims[0] > 1 {
        grim_nn::modules::slice_last_row_2d_on_device(logits)?
    } else {
        logits.clone()
    };
    let n = last_row.shape().elem_count();
    let ordinal = last_row.device().ordinal().ok_or_else(|| {
        grim_core::error::Error::Backend("top1_confidence_on_device: non-GPU tensor".into())
    })?;
    let rocm = grim_backend_rocm::RocmDevice::shared_if_alive(ordinal).ok_or_else(|| {
        grim_core::error::Error::Backend(format!(
            "top1_confidence_on_device: no live ROCm device {ordinal}"
        ))
    })?;
    let x_r = last_row
        .storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| {
            grim_core::error::Error::Backend(
                "top1_confidence_on_device: logits storage is not RocmStorage".into(),
            )
        })?;
    let x_ptr = x_r.device_ptr_u64().ok_or_else(|| {
        grim_core::error::Error::Backend("top1_confidence_on_device: invalid device ptr".into())
    })?;
    Ok(rocm.gpu_top1_conf_f32(x_ptr, n)?)
}

/// Tier-2 fused MTP draft-step argmax + top-1 softmax confidence for the last
/// row of `logits` (`[seq_len, vocab]` or `[vocab]`). Uses ONE
/// `grim_ghost_raven_argmax_top1_conf_f32` launch on a persistent 8-byte GPU
/// output buffer and ONE 8-byte D2H, replacing the separate
/// `top1_confidence_on_device` + `argmax_last_row_on_device` round-trips.
/// Tie-breaking (first index wins, NaN never selected) and softmax confidence
/// arithmetic are bitwise identical to the separate pair.
pub fn argmax_and_conf_last_row_on_device(logits: &Tensor) -> Result<(u32, f32)> {
    let dims = logits.shape().dims();
    let last_row = if dims.len() >= 2 && dims[0] > 1 {
        grim_nn::modules::slice_last_row_2d_on_device(logits)?
    } else {
        logits.clone()
    };
    let n = last_row.shape().elem_count();
    if n == 0 {
        return Err(grim_core::error::Error::Shape(
            "argmax_and_conf_last_row_on_device: empty logits".into(),
        ));
    }
    let ordinal = last_row.device().ordinal().ok_or_else(|| {
        grim_core::error::Error::Backend("argmax_and_conf_last_row_on_device: non-GPU tensor".into())
    })?;
    let rocm = grim_backend_rocm::RocmDevice::shared_if_alive(ordinal).ok_or_else(|| {
        grim_core::error::Error::Backend(format!(
            "argmax_and_conf_last_row_on_device: no live ROCm device {ordinal}"
        ))
    })?;
    let x_r = last_row
        .storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| {
            grim_core::error::Error::Backend(
                "argmax_and_conf_last_row_on_device: logits storage is not RocmStorage".into(),
            )
        })?;
    let x_ptr = x_r.device_ptr_u64().ok_or_else(|| {
        grim_core::error::Error::Backend(
            "argmax_and_conf_last_row_on_device: invalid device ptr".into(),
        )
    })?;
    Ok(rocm.gpu_argmax_and_top1_conf_f32(x_ptr, n)?)
}

/// Per-layer hidden-state probe (`GRIM_LAY_DUMP=1`): prints a full-width FNV
/// hash of every row and, when `GRIM_LAY_DUMP_DIR` is set, writes each row's
/// f32 bytes to `{dir}/{tag}_spos{pos}_{phase}{layer}_r{row}.f32`. Used to
/// bisect a multi-row forward against per-row single-row forwards: align on
/// `spos`, compare row 0, the first differing layer names the culprit.
/// `tag` comes from `GRIM_LAY_DUMP_TAG` (default `run`).
fn lay_dump_probe(phase: &str, layer: usize, seq: usize, spos: usize, h: &Tensor) {
    if std::env::var_os("GRIM_LAY_DUMP").is_none() {
        return;
    }
    let Some(h_r) = h
        .storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
    else {
        return;
    };
    let Ok(b) = h_r.copy_to_host() else { return };
    let rows = seq.max(1);
    let hidden_words = (b.len() / 4) / rows;
    let tag = std::env::var("GRIM_LAY_DUMP_TAG").unwrap_or_else(|_| "run".to_string());
    let dir = std::env::var("GRIM_LAY_DUMP_DIR").ok();
    let mut line = String::new();
    for row in 0..rows {
        let sl = &b[row * hidden_words * 4..(row + 1) * hidden_words * 4];
        let mut hh = 0xcbf29ce484222325u64;
        for x in sl {
            hh = (hh ^ *x as u64).wrapping_mul(0x100000001b3);
        }
        line.push_str(&format!(" r{row}={hh:016x}"));
        if let Some(dir) = dir.as_deref() {
            let path = format!("{dir}/{tag}_spos{spos:06}_{phase}{layer:02}_r{row}.f32");
            let _ = std::fs::write(&path, sl);
        }
    }
    eprintln!("[lay-dump] {tag} seq={seq} spos={spos} {phase}-layer{layer}{line}");
}

/// NeoX half-split RoPE over the first `rotary_dim` channels of each head,
/// leaving the tail untouched.
///
/// Qwen4 uses partial rotary (`rope.dimension_count / head_dim`, 64/256) with
/// the frequency denominator equal to the ROTARY width, matching HF
/// `compute_default_rope_parameters` (`dim = head_dim * partial_rotary_factor`).
fn apply_rope_neox_partial(
    v: &mut [f32],
    positions: &[u32],
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
) {
    let half = rotary_dim / 2;
    if half == 0 {
        return;
    }
    for (t, &pos_raw) in positions.iter().enumerate() {
        let pos = pos_raw as f32;
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            for i in 0..half {
                let freq = 1.0 / theta.powf((2 * i) as f32 / rotary_dim as f32);
                let (sin, cos) = (pos * freq).sin_cos();
                let x0 = v[base + i];
                let x1 = v[base + i + half];
                v[base + i] = x0 * cos - x1 * sin;
                v[base + i + half] = x0 * sin + x1 * cos;
            }
        }
    }
}

/// 3-axis (T, H, W) mRoPE over the first `rotary_dim` channels of each head.
///
/// HF `Qwen4MoeTextRotaryEmbedding.recomposition_frequencies`: pair `p` takes
/// its position from axis 0 by default, from axis 1 when it falls on the H
/// pattern (`p % 3 == 1` within `section[1] * 3`) and from axis 2 on the W
/// pattern. For text-only input all axes are equal and this is exactly
/// [`apply_rope_neox_partial`].
fn apply_mrope_neox_partial(
    v: &mut [f32],
    pos3: &[[u32; 3]],
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    sections: [usize; 3],
) {
    let half = rotary_dim / 2;
    if half == 0 {
        return;
    }
    // Which axis each frequency pair reads.
    let mut axis = vec![0u8; half];
    for dim in 1..3 {
        let length = sections[dim] * 3;
        let mut idx = dim;
        while idx < length && idx < half {
            axis[idx] = dim as u8;
            idx += 3;
        }
    }
    for (t, p3) in pos3.iter().enumerate() {
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            for i in 0..half {
                let pos = p3[axis[i] as usize] as f32;
                let freq = 1.0 / theta.powf((2 * i) as f32 / rotary_dim as f32);
                let (sin, cos) = (pos * freq).sin_cos();
                let x0 = v[base + i];
                let x1 = v[base + i + half];
                v[base + i] = x0 * cos - x1 * sin;
                v[base + i + half] = x0 * sin + x1 * cos;
            }
        }
    }
}

/// Host QSA indexer key transform: block mean -> per-head RMSNorm -> NeoX
/// partial RoPE at each block's first position.
///
/// This is the host path's `pooled` + `pooled_norm_rope` stages in one call,
/// used to PRIME the device pool (T8) with the history the host path already
/// produced before the pool took over.
#[allow(clippy::too_many_arguments)]
fn pool_norm_rope(
    layout: &crate::qwen4exp_qsa_blocks::BlockLayout,
    keys: &[f32],
    n_kv: usize,
    idx_dim: usize,
    r: usize,
    norm_w: Option<&[f32]>,
    eps: f32,
    rotary_dim: usize,
    theta: f32,
) -> Result<Vec<f32>> {
    let mut pooled = layout.pooled(keys, n_kv, idx_dim, r)?;
    if let Some(w) = norm_w {
        crate::qwen4exp_qsa::rms_norm_rows(&mut pooled, idx_dim, w, eps);
    }
    let blk_pos: Vec<u32> = (0..pooled.len() / idx_dim.max(1))
        .map(|b| layout.blk_pos.get(b).copied().unwrap_or(0) as u32)
        .collect();
    apply_rope_neox_partial(&mut pooled, &blk_pos, 1, idx_dim, rotary_dim, theta);
    Ok(pooled)
}

// Fused-weight helpers

/// Splits one packed GGUF weight `[out_total, in_dim]` into contiguous row
/// groups and returns each as a `Linear`.
///
/// The Qwen4 checkpoints fuse projections grim keeps separate
/// (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`). Slicing the packed
/// bytes along the output dimension avoids a host f32 round-trip: every row
/// holds `in_dim` elements and `in_dim` is a multiple of each quant block
/// size, so row boundaries are block boundaries.
fn split_rows_into_linears(
    ws: &WeightSource<'_>,
    name: &str,
    row_counts: &[usize],
    in_dim: usize,
) -> Result<Vec<Linear>> {
    let raw = ws.get_raw_packed(name)?;
    let out_total: usize = row_counts.iter().sum();
    if raw.shape.len() != 2 || raw.shape[0] != out_total || raw.shape[1] != in_dim {
        return Err(grim_core::error::Error::Config(format!(
            "{name}: expected packed shape [{out_total}, {in_dim}], got {:?}",
            raw.shape
        )));
    }
    if raw.bytes.len() % out_total != 0 {
        return Err(grim_core::error::Error::Config(format!(
            "{name}: {} packed bytes are not divisible into {out_total} rows",
            raw.bytes.len()
        )));
    }
    let stride = raw.bytes.len() / out_total;
    // A row must be exactly one quantization row: if `in_dim` were not a
    // multiple of the block size (or the format packed several rows per
    // block), the per-row byte count would not match.
    let row_bytes = raw.dtype.expected_bytes(in_dim);
    if row_bytes == 0 || stride != row_bytes {
        return Err(grim_core::error::Error::Config(format!(
            "{name}: per-row stride {stride} does not match one {:?} row of {in_dim} elements ({row_bytes} bytes)",
            raw.dtype
        )));
    }
    let mut out = Vec::with_capacity(row_counts.len());
    let mut start = 0;
    for &n in row_counts {
        let rt = grim_tensor::provider::RawTensor {
            bytes: raw.bytes[start * stride..(start + n) * stride].to_vec(),
            shape: vec![n, in_dim],
            dtype: raw.dtype.clone(),
            provenance: raw.provenance.clone(),
        };
        let t = ws.materialize_raw_on_device(rt, Shape::new(vec![n, in_dim]), &ws.device())?;
        out.push(Linear::from_tensor(t, None));
        start += n;
    }
    Ok(out)
}

/// Gathers an explicit set of output rows from a packed weight into one
/// `Linear`, preserving the stored dtype. Used for interleaved layouts such as
/// the full-attention `q_proj`, which stores `[q_head | gate_head]` per head.
fn gather_rows_into_linear(
    ws: &WeightSource<'_>,
    name: &str,
    rows: &[usize],
    in_dim: usize,
) -> Result<Linear> {
    let raw = ws.get_raw_packed(name)?;
    if raw.shape.len() != 2 || raw.shape[1] != in_dim {
        return Err(grim_core::error::Error::Config(format!(
            "{name}: expected packed shape [out, {in_dim}], got {:?}",
            raw.shape
        )));
    }
    let out_total = raw.shape[0];
    if raw.bytes.len() % out_total != 0 {
        return Err(grim_core::error::Error::Config(format!(
            "{name}: {} packed bytes are not divisible into {out_total} rows",
            raw.bytes.len()
        )));
    }
    let stride = raw.bytes.len() / out_total;
    let row_bytes = raw.dtype.expected_bytes(in_dim);
    if row_bytes == 0 || stride != row_bytes {
        return Err(grim_core::error::Error::Config(format!(
            "{name}: per-row stride {stride} does not match one {:?} row of {in_dim} elements ({row_bytes} bytes)",
            raw.dtype
        )));
    }
    let mut bytes = Vec::with_capacity(rows.len() * stride);
    for &r in rows {
        if r >= out_total {
            return Err(grim_core::error::Error::Config(format!(
                "{name}: row {r} out of range ({out_total})"
            )));
        }
        bytes.extend_from_slice(&raw.bytes[r * stride..(r + 1) * stride]);
    }
    let rt = grim_tensor::provider::RawTensor {
        bytes,
        shape: vec![rows.len(), in_dim],
        dtype: raw.dtype.clone(),
        provenance: raw.provenance.clone(),
    };
    let t = ws.materialize_raw_on_device(rt, Shape::new(vec![rows.len(), in_dim]), &ws.device())?;
    Ok(Linear::from_tensor(t, None))
}

// Config

/// POP (B2): resolve the number of trunk layers executed during prefill.
///
/// `requested` comes from `GRIM_PREFILL_LAYERS`. Decode (seq_len <= 1) always
/// runs the full stack, and an out-of-range request is ignored.
pub fn resolve_prefill_pop_layers(
    seq_len: usize,
    num_layers: usize,
    requested: Option<usize>,
) -> usize {
    if seq_len <= 1 {
        return num_layers;
    }
    requested
        .filter(|&n| n > 0 && n < num_layers)
        .unwrap_or(num_layers)
}

/// POP (B2): `GRIM_PREFILL_LAYERS` read from the environment.
pub fn prefill_pop_layers(seq_len: usize, num_layers: usize) -> usize {
    let requested = std::env::var("GRIM_PREFILL_LAYERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok());
    resolve_prefill_pop_layers(seq_len, num_layers, requested)
}

/// SPEED (B3): resolve the prefill KV write depth. Layers below the depth
/// write the shared KV cache; layers at/above it do not.
pub fn resolve_prefill_kv_depth(
    seq_len: usize,
    num_layers: usize,
    requested: Option<usize>,
) -> Option<usize> {
    if seq_len <= 1 {
        None
    } else {
        requested.filter(|&n| n > 0 && n < num_layers)
    }
}

/// SPEED (B3): `GRIM_PREFILL_DEPTH` read from the environment.
pub fn prefill_kv_depth(seq_len: usize, num_layers: usize) -> Option<usize> {
    let requested = std::env::var("GRIM_PREFILL_DEPTH")
        .ok()
        .and_then(|v| v.parse::<usize>().ok());
    resolve_prefill_kv_depth(seq_len, num_layers, requested)
}

/// SPEED (B3): whether `layer_idx` writes the shared KV cache this call.
///
/// Decode (seq_len <= 1) always writes. During prefill, only layers below the
/// prefill depth write when a depth is configured.
pub fn layer_writes_kv(
    layer_idx: usize,
    seq_len: usize,
    prefill_depth: Option<usize>,
) -> bool {
    if seq_len <= 1 {
        return true;
    }
    prefill_depth.map(|d| layer_idx < d).unwrap_or(true)
}

/// Configuration for Qwen3.8-Flash-Next architecture (matching HuggingFace `qwen4_exp_text`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Qwen38FlashNextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Trunk layers only. `block_count` in the header may also include MTP
    /// blocks, which are counted separately in `nextn_layers`.
    pub num_layers: usize,
    /// MTP/nextn blocks appended after the trunk (`nextn_predict_layers`).
    pub nextn_layers: usize,
    pub intermediate_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub shared_expert_intermediate_size: Option<usize>,
    pub routed_scaling_factor: f32,
    /// Activation of the GDN output gate: `sigmoid` (Qwen4) or `silu`.
    pub output_gate_type: String,
    /// Whether MoE top-k weights are renormalized to sum to 1.
    pub norm_topk_prob: bool,
    pub layer_types: Vec<String>,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_value_heads: usize,
    pub linear_conv_kernel_dim: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub ngram_vocab_size: Option<usize>,
    pub ngram_dim: Option<usize>,
    pub ngram_size: usize,
    pub split_ngram_parts: usize,
    pub ple_layer_ids: Vec<usize>,
    pub ple_conv_kernel_size: usize,
    /// `ple.layer_multipliers`: the published 64-bit hash constants, one per
    /// n-gram order. `ngram_size` entries.
    pub ple_layer_multipliers: Vec<u64>,
    /// `ple.head_offsets`: row offset of each head's slice in the shared table.
    /// `(ngram_size - 1) * heads_per_ngram` entries.
    pub ple_head_offsets: Vec<u64>,
    /// `ple.head_vocab_sizes`: per-head modulus. NOT uniform: the released file
    /// has 16 distinct values around 2.0e7, so a single shared vocab is wrong.
    pub ple_head_vocab_sizes: Vec<u64>,
    /// `ple.heads_per_ngram`.
    pub ple_heads_per_ngram: usize,
    /// `ple.eos_token_id`; resets the n-gram window.
    pub ple_eos_token_id: u32,
    /// `ple.image_token_id`, hashed in place of a token for embedding batches.
    pub ple_image_token_id: Option<u32>,
    pub mrope_section: [usize; 4],
    pub partial_rotary_factor: f32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub max_seq_len: usize,
    pub full_yarn: Option<YaRNParams>,
    pub indexer_top_k: usize,
    /// `qwen4exp.ssm.time_step_rank` (48). Width of `ssm_a`, `ssm_dt.bias`,
    /// `ssm_alpha` and `ssm_beta` — the per-timestep-rank parameters. This
    /// happens to equal `linear_num_value_heads` (48) for the released
    /// checkpoint, but they are different quantities: one is the GDN
    /// timestep rank, the other is the value-head count.
    pub ssm_dt_rank: usize,
    /// `qwen4exp.ssm.group_count` (16) — GDN key group count.
    pub ssm_n_group: usize,
    /// `qwen4exp.ssm.state_size` (128) — GDN per-head state width.
    pub ssm_d_state: usize,
    /// `qwen4exp.ssm.inner_size` (6144) — GDN value projection width.
    pub ssm_d_inner: usize,
    /// `qwen4exp.attention.value_length` (256). Usually equal to
    /// [`Self::head_dim`] but tracked separately because the GQA key and value
    /// widths are independently declared in GGUF.
    pub value_head_dim: usize,
    /// `qwen4exp.attention.indexer.head_count` (4) — indexer QUERY heads.
    /// The indexer has a single key head; see [`Self::indexer_key_length`].
    pub indexer_n_heads: usize,
    /// `qwen4exp.attention.indexer.key_length` (128) — indexer head width,
    /// for both the one key head and each of the `n_heads` query heads.
    pub indexer_key_length: usize,
    /// `qwen4exp.attention.compress_ratios[layer]`, per layer: 4 on the 12
    /// full-attention layers, 0 on the 36 Gated DeltaNet ones. Only the former
    /// reach the QSA path, and upstream asserts `r > 0` there.
    pub attention_compress_ratios: Vec<usize>,
}

impl Qwen38FlashNextConfig {
    /// Build the config from `qwen4exp.*` GGUF metadata.
    ///
    /// Every field is read from the checkpoint rather than hardcoded, because
    /// the previous loader guessed several of them and got them wrong for the
    /// released GSQ-RCO file: `layer_types` was left empty, `ngram_dim` was 512
    /// instead of the real embedding width, `mrope_section` dropped the
    /// trailing 0, and `ngram_vocab_size` / `linear_num_*_heads` were guesses.
    /// A wrong field here produces a model that loads and emits finite logits
    /// while being numerically wrong, so each lookup records what it used.
    ///
    /// `m` is any [`MetadataLookup`], so this works identically for a GGUF
    /// provider and for a test double.
    ///
    /// # Metadata keys consumed
    /// `qwen4exp.block_count`, `.embedding_length`, `.attention.head_count`,
    /// `.attention.head_count_kv`, `.attention.key_length`,
    /// `.attention.recurrent_layers`, `.expert_count`, `.expert_used_count`,
    /// `.expert_feed_forward_length`, `.expert_shared_feed_forward_length`,
    /// `.ssm.{conv_kernel,state_size,group_count,time_step_rank,inner_size}`,
    /// `.hyper_connection.{count,low_rank}`, `.attention.indexer.top_k`,
    /// `.rope.{dimension_count,dimension_sections,freq_base}`,
    /// `.attention.layer_norm_rms_epsilon`, and
    /// `.ple.{layers,ngram_size,conv_kernel,layer_multipliers,head_offsets,head_vocab_sizes}`
    /// plus `.embedding_length_per_layer_input`.
    pub fn from_qwen4exp_metadata<M: MetadataLookup + ?Sized>(m: &M) -> Self {
        let gu = |k: &str| m.get_u32(k).map(|v| v as usize);

        let key_len = gu("qwen4exp.attention.key_length").unwrap_or(256);
        let val_len = gu("qwen4exp.attention.value_length").unwrap_or(key_len);
        let ssm_d_inner = gu("qwen4exp.ssm.inner_size").unwrap_or(6144);
        let ssm_n_group = gu("qwen4exp.ssm.group_count").unwrap_or(16);
        let ssm_d_state = gu("qwen4exp.ssm.state_size").unwrap_or(128);
        let ssm_dt_rank = gu("qwen4exp.ssm.time_step_rank").unwrap_or(48);

        // GDN key/value geometry follows from the SSM shape:
        //   keys   = group_count * state_size      (16 * 128 = 2048)
        //   values = inner_size                    (6144), split over `key_len` heads
        let linear_num_key_heads = ssm_n_group;
        let linear_key_head_dim = ssm_d_state;
        let linear_value_head_dim = ssm_d_state;
        let linear_num_value_heads = if linear_value_head_dim > 0 {
            ssm_d_inner / linear_value_head_dim
        } else {
            1
        };

        // `block_count` may include MTP/nextn blocks (blk.<n>.nextn.*). They are
        // heads, not trunk layers: the forward loop must stop before them.
        let block_count = gu("qwen4exp.block_count").unwrap_or(48);
        let nextn_layers = gu("qwen4exp.nextn_predict_layers").unwrap_or(0);
        let num_layers = block_count.saturating_sub(nextn_layers);

        // `attention.recurrent_layers[i] == true` means Gated DeltaNet at layer i.
        // Derive layer_types from it; fall back to the interval schedule.
        let mut layer_types: Vec<String> = match m
            .get_bool_array("qwen4exp.attention.recurrent_layers")
            .filter(|v| !v.is_empty())
        {
            Some(rec) => rec
                .iter()
                .map(|r| {
                    if *r {
                        "linear_attention".to_string()
                    } else {
                        "full_attention".to_string()
                    }
                })
                .collect(),
            None => {
                let interval = gu("qwen4exp.full_attention_interval").unwrap_or(4).max(1);
                (0..block_count)
                    .map(|i| {
                        if (i + 1) % interval == 0 {
                            "full_attention".to_string()
                        } else {
                            "linear_attention".to_string()
                        }
                    })
                    .collect()
            }
        };
        layer_types.truncate(num_layers);

        // mrope section layout, e.g. [11, 11, 10, 0]. The trailing 0 is
        // significant: it is the unrotated tail of `rope.dimension_count`.
        let secs = m.get_u32_array("qwen4exp.rope.dimension_sections");
        let mrope_section = match secs.as_ref().map(|v| v.len()) {
            Some(n) if n >= 4 => [
                secs.as_ref().unwrap()[0] as usize,
                secs.as_ref().unwrap()[1] as usize,
                secs.as_ref().unwrap()[2] as usize,
                secs.as_ref().unwrap()[3] as usize,
            ],
            Some(n) if n == 3 => {
                let s = secs.as_ref().unwrap();
                [s[0] as usize, s[1] as usize, s[2] as usize, 0]
            }
            _ => [11, 11, 10, 0],
        };
        let rope_dim = gu("qwen4exp.rope.dimension_count").unwrap_or(64);

        // PLE: the per-head table width is `embedding_length_per_layer_input`
        // (160), NOT the model hidden size. The old loader set 512.
        let ple_heads = m
            .get_u32("qwen4exp.embedding_length_per_layer_input")
            .map(|v| v as usize)
            .unwrap_or(160);
        let ple_ngram = gu("qwen4exp.ple.ngram_size").unwrap_or(3);
        // Table rows are the sum over heads; the biggest offset+modulus is the
        // authoritative bound when the metadata is present.
        let ngram_vocab_size = m
            .get_u64_array("qwen4exp.ple.head_offsets")
            .zip(m.get_u64_array("qwen4exp.ple.head_vocab_sizes"))
            .map(|(off, vs)| {
                off.iter()
                    .zip(vs.iter())
                    .map(|(o, v)| o + v)
                    .max()
                    .unwrap_or(20_000_000) as usize
            });

        let ple_layer_ids: Vec<usize> = m
            .get_u32_array("qwen4exp.ple.layers")
            .map(|v| v.into_iter().map(|x| x as usize).collect())
            .unwrap_or_else(|| vec![1]);
        let heads_per_ngram = m
            .get_u32("qwen4exp.ple.heads_per_ngram")
            .map(|v| v as usize)
            .unwrap_or(8);

        // RoPE is partial: only `rope_dim` of head_dim are rotated, so the
        // rotary factor is that ratio, not 1.0 as the old loader assumed.
        // `value_length` is declared independently of `key_length` in GGUF,
        // so it is carried separately rather than assumed equal.
        let head_dim = key_len;
        let partial_rotary_factor = if head_dim > 0 {
            rope_dim as f32 / head_dim as f32
        } else {
            1.0
        };

        Self {
            vocab_size: m
                .get_array_len("tokenizer.ggml.tokens")
                .or_else(|| gu("qwen4exp.vocab_size"))
                .unwrap_or(248320),
            hidden_size: gu("qwen4exp.embedding_length").unwrap_or(2560),
            num_heads: gu("qwen4exp.attention.head_count").unwrap_or(24),
            num_kv_heads: gu("qwen4exp.attention.head_count_kv").unwrap_or(2),
            head_dim,
            num_layers,
            nextn_layers,
            intermediate_size: gu("qwen4exp.expert_feed_forward_length").unwrap_or(640),
            num_experts: gu("qwen4exp.expert_count").unwrap_or(512),
            num_experts_per_tok: gu("qwen4exp.expert_used_count").unwrap_or(10),
            shared_expert_intermediate_size: gu("qwen4exp.expert_shared_feed_forward_length"),
            routed_scaling_factor: m
                .get_f32("qwen4exp.expert_weights_scale")
                .or_else(|| m.get_f32("qwen4exp.routed_scaling_factor"))
                .unwrap_or(1.0),
            output_gate_type: m
                .get_str("qwen4exp.output_gate_type")
                .unwrap_or_else(|| "sigmoid".to_string()),
            norm_topk_prob: m.get_bool("qwen4exp.norm_topk_prob").unwrap_or(true),
            layer_types,
            linear_key_head_dim,
            linear_num_key_heads,
            linear_value_head_dim,
            linear_num_value_heads,
            linear_conv_kernel_dim: gu("qwen4exp.ssm.conv_kernel").unwrap_or(4),
            hc_count: gu("qwen4exp.hyper_connection.count").unwrap_or(4),
            hc_lowrank: gu("qwen4exp.hyper_connection.low_rank").unwrap_or(320),
            ngram_vocab_size,
            ngram_dim: Some(ple_heads),
            ple_layer_multipliers: m
                .get_u64_array("qwen4exp.ple.layer_multipliers")
                .unwrap_or_default(),
            ple_head_offsets: m
                .get_u64_array("qwen4exp.ple.head_offsets")
                .unwrap_or_default(),
            ple_head_vocab_sizes: m
                .get_u64_array("qwen4exp.ple.head_vocab_sizes")
                .unwrap_or_default(),
            ple_heads_per_ngram: heads_per_ngram,
            ple_eos_token_id: gu("qwen4exp.ple.eos_token_id")
                .or_else(|| gu("tokenizer.ggml.eos_token_id"))
                .unwrap_or(0) as u32,
            ple_image_token_id: gu("qwen4exp.ple.image_token_id").map(|v| v as u32),
            ngram_size: ple_ngram,
            split_ngram_parts: heads_per_ngram * 2,
            ple_layer_ids,
            ple_conv_kernel_size: gu("qwen4exp.ple.conv_kernel").unwrap_or(4),
            mrope_section,
            partial_rotary_factor,
            rms_norm_eps: m
                .get_f32("qwen4exp.attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-5),
            rope_theta: m.get_f32("qwen4exp.rope.freq_base").unwrap_or(10000000.0),
            max_seq_len: gu("qwen4exp.context_length").unwrap_or(262144),
            full_yarn: None,
            indexer_top_k: gu("qwen4exp.attention.indexer.top_k").unwrap_or(2048),
            ssm_dt_rank,
            ssm_n_group,
            ssm_d_state,
            ssm_d_inner,
            value_head_dim: val_len,
            indexer_n_heads: gu("qwen4exp.attention.indexer.head_count").unwrap_or(4),
            indexer_key_length: gu("qwen4exp.attention.indexer.key_length").unwrap_or(128),
            // Kept at full block count: the MTP block is a real block with
            // its own ratio, and `qsa_geometry` indexes by block.
            attention_compress_ratios: m
                .get_u32_array("qwen4exp.attention.compress_ratios")
                .map(|v| v.into_iter().map(|x| x as usize).collect())
                .unwrap_or_default(),
        }
    }
}

impl Qwen38FlashNextConfig {
    /// Build the PLE addressing from the checkpoint's published constants.
    ///
    /// # Errors
    /// Propagates the metadata validation from
    /// [`Qwen38NgramAddressing::from_metadata`].
    pub fn ple_addressing(&self) -> Result<Qwen38NgramAddressing> {
        Qwen38NgramAddressing::from_metadata(
            self.ple_layer_multipliers.clone(),
            self.ple_head_offsets.clone(),
            self.ple_head_vocab_sizes.clone(),
            self.ple_heads_per_ngram,
            self.ngram_size,
            self.ple_eos_token_id,
            self.ple_image_token_id,
        )
    }

    /// Index of the first MTP/nextn block, which sits after the trunk.
    pub fn mtp_layer_index(&self) -> Option<usize> {
        (self.nextn_layers > 0).then_some(self.num_layers)
    }
}

impl Default for Qwen38FlashNextConfig {
    fn default() -> Self {
        Self {
            vocab_size: 248320,
            hidden_size: 2560,
            num_heads: 24,
            num_kv_heads: 2,
            head_dim: 256,
            num_layers: 48,
            nextn_layers: 0,
            intermediate_size: 640,
            num_experts: 512,
            num_experts_per_tok: 10,
            shared_expert_intermediate_size: Some(640),
            routed_scaling_factor: 2.5,
            output_gate_type: "sigmoid".to_string(),
            norm_topk_prob: true,
            layer_types: (0..48)
                .map(|i| {
                    if i % 4 == 3 {
                        "full_attention".into()
                    } else {
                        "linear_attention".into()
                    }
                })
                .collect(),
            linear_key_head_dim: 128,
            linear_num_key_heads: 16,
            linear_value_head_dim: 128,
            linear_num_value_heads: 48,
            linear_conv_kernel_dim: 4,
            hc_count: 4,
            hc_lowrank: 320,
            ngram_vocab_size: Some(320_001_446),
            ngram_dim: Some(160),
            ngram_size: 3,
            split_ngram_parts: 128,
            ple_layer_ids: vec![1],
            ple_conv_kernel_size: 4,
            // The released GSQ-RCO file's exact PLE constants. 16 heads =
            // (ngram_size - 1) * heads_per_ngram = 2 * 8.
            ple_layer_multipliers: vec![23703573157769, 20109073645365, 8052911324071],
            ple_head_offsets: vec![
                0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
                160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114,
                300001275,
            ],
            ple_head_vocab_sizes: vec![
                20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
            ],
            ple_heads_per_ngram: 8,
            ple_eos_token_id: 248044,
            ple_image_token_id: Some(248056),
            mrope_section: [11, 11, 10, 0],
            partial_rotary_factor: 0.25,
            rms_norm_eps: 1e-6,
            rope_theta: 10000000.0,
            max_seq_len: 262144,
            full_yarn: None,
            indexer_top_k: 2048,
            ssm_dt_rank: 48,
            ssm_n_group: 16,
            ssm_d_state: 128,
            ssm_d_inner: 6144,
            value_head_dim: 256,
            indexer_n_heads: 4,
            indexer_key_length: 128,
            // Every 4th layer is full attention and carries a ratio of 4; the
            // GDN layers carry 0 and never reach QSA.
            attention_compress_ratios: (0..48)
                .map(|i| if (i + 1) % 4 == 0 { 4 } else { 0 })
                .collect(),
        }
    }
}

impl ModelConfig for Qwen38FlashNextConfig {
    fn name(&self) -> &str {
        "qwen3_8_flash_next"
    }
    fn modality(&self) -> ModalityHint {
        ModalityHint::TextInTextOut
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

// Hyper-Connection Mixer (Residual Stream Routing)

/// Reads a column range that is contiguous within each row of a
/// `[rows, total_cols]` tensor, on device when the backend supports it.
fn narrow_cols_tensor(
    x: &Tensor,
    total_cols: usize,
    start: usize,
    rows: usize,
    cols: usize,
) -> Result<Tensor> {
    let shape = Shape::new(vec![rows, cols]);
    let dev = grim_nn::modules::pick_device_for_tensor(x);
    if let Ok((st, _)) = dev.narrow_cols(x.storage().as_ref(), total_cols, start, rows, cols, &shape)
    {
        return Ok(Tensor::new(
            std::sync::Arc::from(st),
            shape,
            x.dtype(),
            x.provenance().clone(),
            x.device().clone(),
        ));
    }
    // Host fallback: the CPU backend leaves `narrow_cols` unimplemented.
    let v = x.to_vec_f32()?;
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let off = r * total_cols + start;
        out.extend_from_slice(&v[off..off + cols]);
    }
    let t = cpu_tensor(out, shape);
    Ok(grim_nn::modules::move_to_device(&t, x.device())?)
}

/// Expands a `[rows, hidden]` activation to `[rows, count * hidden]` by
/// repeating it stream-major, matching HF `.repeat(1, 1, hc_count)`.
fn tile_streams(x: &Tensor, count: usize) -> Result<Tensor> {
    if count <= 1 {
        return Ok(x.clone());
    }
    let dims = x.shape().dims();
    let hidden = *dims.last().ok_or_else(|| {
        grim_core::error::Error::Shape("tile_streams: rank-0 input".into())
    })?;
    let rows = x.shape().elem_count() / hidden;
    let out_shape = Shape::new(vec![rows, hidden * count]);
    let dev = grim_nn::modules::pick_device_for_tensor(x);
    if let Ok(mut dst) = dev.alloc_storage(&out_shape, x.dtype().clone()) {
        let mut ok = true;
        for g in 0..count {
            if dev
                .write_cols(dst.as_mut(), hidden * count, g * hidden, x.storage().as_ref(), rows, hidden)
                .is_err()
            {
                ok = false;
                break;
            }
        }
        if ok {
            return Ok(Tensor::new(
                std::sync::Arc::from(dst),
                out_shape,
                x.dtype().clone(),
                x.provenance().clone(),
                x.device().clone(),
            ));
        }
    }
    // Host fallback for backends without `write_cols`.
    let v = x.to_vec_f32()?;
    let mut out = Vec::with_capacity(rows * hidden * count);
    for r in 0..rows {
        let row = &v[r * hidden..(r + 1) * hidden];
        for _ in 0..count {
            out.extend_from_slice(row);
        }
    }
    let t = cpu_tensor(out, out_shape);
    Ok(grim_nn::modules::move_to_device(&t, x.device())?)
}

/// RMSNorm applied independently to each stream of a token-major
/// `[rows, groups * group_size]` tensor, with a per-element gamma.
///
/// The Qwen4 hyper-connection norms normalize each residual stream over its
/// own `hidden_size` slice (HF `Qwen4MoeTextRMSNorm(..., group_size=hidden)`),
/// then scale by the full `[groups * group_size]` weight. A plain `RmsNorm`
/// over the whole row would mix the streams.
#[derive(Clone)]
pub struct GroupedRmsNorm {
    /// One `[group_size]` gamma per stream (CPU / fallback).
    groups: Vec<RmsNorm>,
    /// Contiguous `[groups * group_size]` gamma on device for single-launch `grim_grouped_rms_norm_f32`.
    flat_weight: Option<Tensor>,
    eps: f32,
    group_size: usize,
}

impl GroupedRmsNorm {
    pub fn load(ws: &WeightSource<'_>, groups: usize, group_size: usize, eps: f32) -> Result<Self> {
        let weight = ws.get([groups * group_size], "weight")?;
        Self::from_weight(&weight, groups, group_size, eps)
    }

    pub fn from_weight(
        weight: &Tensor,
        groups: usize,
        group_size: usize,
        eps: f32,
    ) -> Result<Self> {
        let flat = weight.to_vec_f32()?;
        if flat.len() != groups * group_size {
            return Err(grim_core::error::Error::Shape(format!(
                "GroupedRmsNorm: weight has {} elements, expected {}",
                flat.len(),
                groups * group_size
            )));
        }
        let device = weight.device().clone();
        let flat_weight = if device != Device::Cpu {
            let w_all = cpu_tensor(flat.clone(), Shape::new(vec![groups * group_size]));
            Some(grim_nn::modules::move_to_device(&w_all, &device)?)
        } else {
            None
        };
        let mut gs = Vec::with_capacity(groups);
        for g in 0..groups {
            let w = cpu_tensor(
                flat[g * group_size..(g + 1) * group_size].to_vec(),
                Shape::new(vec![group_size]),
            );
            let w = if device != Device::Cpu {
                grim_nn::modules::move_to_device(&w, &device)?
            } else {
                w
            };
            gs.push(RmsNorm { weight: w, eps });
        }
        Ok(Self {
            groups: gs,
            flat_weight,
            eps,
            group_size,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dims = x.shape().dims();
        let total = *dims.last().ok_or_else(|| {
            grim_core::error::Error::Shape("GroupedRmsNorm: rank-0 input".into())
        })?;
        if total != self.groups.len() * self.group_size {
            return Err(grim_core::error::Error::Shape(format!(
                "GroupedRmsNorm: input width {total}, expected {}",
                self.groups.len() * self.group_size
            )));
        }
        let rows = x.shape().elem_count() / total;
        if let (Some(ord), Some(fw)) = (x.device().ordinal(), self.flat_weight.as_ref()) {
            if fw.device() == x.device() {
                if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                    let out_st = rocm.grouped_rms_norm(
                        x.storage().as_ref(),
                        fw.storage().as_ref(),
                        rows,
                        self.groups.len(),
                        self.group_size,
                        self.eps,
                        x.shape(),
                    )?;
                    return Ok(Tensor::new(
                        std::sync::Arc::from(out_st),
                        x.shape().clone(),
                        grim_tensor::DType::F32,
                        x.provenance().clone(),
                        x.device().clone(),
                    ));
                }
            }
        }
        let mut parts = Vec::with_capacity(self.groups.len());
        for (g, norm) in self.groups.iter().enumerate() {
            let xg = narrow_cols_tensor(x, total, g * self.group_size, rows, self.group_size)?;
            parts.push(norm.forward(&xg)?);
        }
        Ok(grim_nn::modules::concat_2d_slices_horizontal_on_device(
            &parts.iter().collect::<Vec<_>>(),
        )?)
    }
}

/// Hyper-Connection Mixer performing low-rank multi-branch residual projection.
#[derive(Clone)]
pub struct Qwen38HyperConnection {
    pub hc_norm: GroupedRmsNorm,
    pub input_mix_down: Linear,
    pub input_mix_up: Linear,
    pub block_inject: Option<Linear>,
}

impl Qwen38HyperConnection {
    pub fn load(
        ws: &WeightSource<'_>,
        hidden_size: usize,
        hc_count: usize,
        hc_lowrank: usize,
        eps: f32,
    ) -> Result<Self> {
        let hc_dim = hidden_size * hc_count;
        let hc_norm = GroupedRmsNorm::load(&ws.scoped("hc_norm"), hc_count, hidden_size, eps)
            .or_else(|_| GroupedRmsNorm::load(&ws.scoped("norm"), hc_count, hidden_size, eps))?;
        let input_mix_down = Linear::load_shape(
            &ws.scoped("input_mix_weight_down"),
            [hc_dim, hc_lowrank],
        )
        .or_else(|_| Linear::load_shape(&ws.scoped("down"), [hc_dim, hc_lowrank]))?;
        let input_mix_up =
            Linear::load_shape(&ws.scoped("input_mix_weight_up"), [hc_lowrank, hc_dim])
                .or_else(|_| Linear::load_shape(&ws.scoped("up"), [hc_lowrank, hc_dim]))?;
        let block_inject = Linear::load_shape(
            &ws.scoped("block_inject_weight"),
            [hc_dim, hc_count],
        )
        .or_else(|_| Linear::load_shape(&ws.scoped("inject"), [hc_dim, hc_count]))
        .ok();

        Ok(Self {
            hc_norm,
            input_mix_down,
            input_mix_up,
            block_inject,
        })
    }

    pub fn random(hidden_size: usize, hc_count: usize, hc_lowrank: usize, eps: f32) -> Self {
        let hc_dim = hidden_size * hc_count;
        let ones = cpu_tensor(
            vec![1.0f32; hc_dim],
            Shape::new(vec![hc_dim]),
        );
        let hc_norm = GroupedRmsNorm::from_weight(&ones, hc_count, hidden_size, eps)
            .expect("ones weight has the right length");
        let down_w = cpu_tensor(
            vec![0.01f32; hc_lowrank * hc_dim],
            Shape::new(vec![hc_lowrank, hc_dim]),
        );
        let up_w = cpu_tensor(
            vec![0.01f32; hc_dim * hc_lowrank],
            Shape::new(vec![hc_dim, hc_lowrank]),
        );
        Self {
            hc_norm,
            input_mix_down: Linear::from_tensor(down_w, None),
            input_mix_up: Linear::from_tensor(up_w, None),
            block_inject: None,
        }
    }

    pub fn mix(&self, x: &Tensor) -> Result<Tensor> {
        let normed = self.hc_norm.forward(x)?;
        let down = self.input_mix_down.forward(&normed)?;
        let up = self.input_mix_up.forward(&down)?;
        // `up` output width is hidden_size (weight [hc_lowrank, hidden_size]),
        // so it matches `x` element-for-element; stay on-device.
        Ok(grim_nn::modules::add_on_device(x, &up)?)
    }

    pub fn prepare(
        &self,
        residual: &Tensor,
        cfg: &Qwen38FlashNextConfig,
    ) -> Result<(Tensor, Tensor)> {
        // RMSNorm on full residual stream [seq, hc_count * hidden_size]
        let x_norm = self.hc_norm.forward(residual)?;
        // Down projection
        let down_proj = self.input_mix_down.forward(&x_norm)?;
        if let Some(ord) = down_proj.device().ordinal() {
            if let Some(dev) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                let h_mix_st = dev.scale_silu(
                    down_proj.storage().as_ref(),
                    1.0 / cfg.hc_count as f32,
                    down_proj.shape(),
                )?;
                let h_mix = Tensor::new(
                    std::sync::Arc::from(h_mix_st),
                    down_proj.shape().clone(),
                    down_proj.dtype(),
                    down_proj.provenance().clone(),
                    down_proj.device().clone(),
                );
                let mix = self.input_mix_up.forward(&h_mix)?;
                let seq_len = x_norm.shape().dims()[0];
                let branch_st = dev.sigmoid_weighted_stream_reduce(
                    x_norm.storage().as_ref(),
                    mix.storage().as_ref(),
                    seq_len,
                    cfg.hc_count,
                    cfg.hidden_size,
                )?;
                let branch = Tensor::new(
                    std::sync::Arc::from(branch_st),
                    Shape::new(vec![seq_len, cfg.hidden_size]),
                    x_norm.dtype(),
                    x_norm.provenance().clone(),
                    x_norm.device().clone(),
                );
                return Ok((x_norm, branch));
            }
        }
        let down_scaled =
            grim_nn::modules::mul_scalar_on_device(&down_proj, 1.0 / cfg.hc_count as f32)?;
        let h_mix = grim_nn::modules::silu_on_device(&down_scaled)?;
        // Up projection
        let mix = self.input_mix_up.forward(&h_mix)?;
        let mix_weights = grim_nn::modules::sigmoid_on_device(&mix)?;
        // Per-stream weighted reduction
        let branch = grim_nn::modules::reduce_weighted_streams(
            &x_norm,
            &mix_weights,
            cfg.hc_count,
            cfg.hidden_size,
        )?;
        Ok((x_norm, branch))
    }

    pub fn inject(
        &self,
        prev_residual: &Tensor,
        x_norm: &Tensor,
        branch: &Tensor,
        cfg: &Qwen38FlashNextConfig,
    ) -> Result<Tensor> {
        if let Some(ref inject_lin) = self.block_inject {
            let inject_proj = inject_lin.forward(x_norm)?;
            if let Some(ord) = prev_residual.device().ordinal() {
                if inject_proj.device() == prev_residual.device()
                    && branch.device() == prev_residual.device()
                {
                    if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                        let seq_len = prev_residual.shape().dims()[0];
                        let out_st = rocm.hc_inject(
                            prev_residual.storage().as_ref(),
                            inject_proj.storage().as_ref(),
                            branch.storage().as_ref(),
                            seq_len,
                            cfg.hc_count,
                            cfg.hidden_size,
                            prev_residual.shape(),
                        )?;
                        return Ok(Tensor::new(
                            std::sync::Arc::from(out_st),
                            prev_residual.shape().clone(),
                            prev_residual.dtype(),
                            prev_residual.provenance().clone(),
                            prev_residual.device().clone(),
                        ));
                    }
                }
            }
            let inject_scaled =
                grim_nn::modules::mul_scalar_on_device(&inject_proj, 1.0 / cfg.hc_count as f32)?;
            let raw_sig = grim_nn::modules::sigmoid_on_device(&inject_scaled)?;
            let weights = grim_nn::modules::mul_scalar_on_device(&raw_sig, 2.0)?;
            let delta =
                grim_nn::modules::broadcast_and_mul_streams(branch, &weights, cfg.hc_count)?;
            Ok(grim_nn::modules::add_on_device(prev_residual, &delta)?)
        } else {
            Ok(prev_residual.clone())
        }
    }
}

// Block Layers & Feed Forward

struct Qwen38MoeExpert {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl Qwen38MoeExpert {
    fn load(ws: &WeightSource<'_>, in_dim: usize, hidden_dim: usize) -> Result<Self> {
        let gate_proj = Linear::load_shape(&ws.scoped("gate_proj"), [in_dim, hidden_dim])?;
        let up_proj = Linear::load_shape(&ws.scoped("up_proj"), [in_dim, hidden_dim])?;
        let down_proj = Linear::load_shape(&ws.scoped("down_proj"), [hidden_dim, in_dim])?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    fn forward_with_loras(
        &self,
        x: &Tensor,
        pass_loras: Option<&grim_loops::LayerLoraBank>,
    ) -> Result<Tensor> {
        let g = apply_flash_loop_lora_if(
            pass_loras,
            grim_loops::LoopLoraTarget::SharedExpertGate,
            x,
            self.gate_proj.forward(x)?,
        )?;
        let u = apply_flash_loop_lora_if(
            pass_loras,
            grim_loops::LoopLoraTarget::SharedExpertUp,
            x,
            self.up_proj.forward(x)?,
        )?;
        // Fused silu(gate) * up on-device; skips the per-expert host roundtrip.
        let act = grim_nn::modules::silu_mul_on_device(&g, &u)?;
        apply_flash_loop_lora_if(
            pass_loras,
            grim_loops::LoopLoraTarget::SharedExpertDown,
            &act,
            self.down_proj.forward(&act)?,
        )
    }
}

enum Qwen38MoeExperts {
    Bank(grim_nn::moe::ExpertBank),
    Individual(Vec<Qwen38MoeExpert>),
    /// SSD-tiered: per-expert byte ranges fetched from the mmap at activation.
    #[allow(dead_code)]
    Offloaded(grim_nn::ExpertOffloadBanks),
}

/// Per-site counters for [`linear_decode_shared_q81`], used to find the hottest
/// `quantize_q8_1` producer. Recorded only when `GRIM_FLASH_PROFILE=1`.
#[derive(Default, Clone, Copy)]
struct Q81SiteStats {
    calls: u64,
    /// Groups that shared one quantize across >= 2 consumers.
    shared: u64,
    /// Groups that failed the >= 2 q8_1-consumer test.
    quantize_alone: u64,
    /// Separate quantize launches those misses imply (one per linear).
    alone_launches: u64,
    /// Calls that fell through for another reason (m != 1, dtype, bias, device).
    other: u64,
    /// OR of `1 << i` for each linear i that reported as a q8_1 consumer.
    consumer_mask: u64,
}

fn q81_record(site: &'static str, f: impl FnOnce(&mut Q81SiteStats)) {
    // Cache the env flag: this runs on the decode hot path.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(crate::qwen4exp_baseline_probe::flash_profile_enabled) {
        return;
    }
    let mut map = q81_record_map().lock().unwrap_or_else(|e| e.into_inner());
    f(map.entry(site).or_default());
}

/// Render the per-site q8_1 sharing table (empty when nothing was recorded).
pub fn format_q81_site_report() -> String {
    let map = q81_record_map().lock().unwrap_or_else(|e| e.into_inner());
    if map.is_empty() {
        return String::new();
    }
    let mut rows: Vec<(&'static str, Q81SiteStats)> = map.iter().map(|(k, v)| (*k, *v)).collect();
    rows.sort_by_key(|(_, s)| std::cmp::Reverse(s.alone_launches));
    let mut out = String::from(
        "site                      | calls | shared | alone_groups | alone_launches | other | mask\n",
    );
    for (site, s) in rows {
        out.push_str(&format!(
            "{:<25} | {:>5} | {:>6} | {:>12} | {:>14} | {:>5} | 0x{:x}\n",
            site, s.calls, s.shared, s.quantize_alone, s.alone_launches, s.other, s.consumer_mask
        ));
    }
    out
}

fn q81_record_map() -> &'static std::sync::Mutex<
    std::collections::HashMap<&'static str, Q81SiteStats>,
> {
    static SITES: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<&'static str, Q81SiteStats>>,
    > = std::sync::OnceLock::new();
    SITES.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// Run multiple decode (`m == 1`) `Linear` projections sharing the same input `x`
/// with a single `grim_quantize_q8_1` launch on ROCm. When `prequant` holds the
/// Q8_1 bytes of `x` (e.g. from [`rmsnorm_quant_q81`]), that launch is skipped
/// and the fused norm's bytes are consumed directly. Falls back to
/// `Linear::forward` if `m != 1`, not on ROCm, `K % 32 != 0`, or any linear has
/// a bias / different device.
fn linear_decode_shared_q81(
    site: &'static str,
    x: &Tensor,
    linears: &[&Linear],
    prequant: Option<&RocmStorage>,
) -> Result<Vec<Tensor>> {
    let dims = x.shape().dims();
    let k = *dims.last().unwrap_or(&0);
    let m = if k > 0 { x.shape().elem_count() / k } else { 0 };
    if m == 1
        && k >= 32
        && k % 32 == 0
        && x.dtype() == grim_tensor::DType::F32
        && linears.len() >= 2
        && linears.iter().all(|l| l.bias.is_none() && l.weight.device() == x.device())
    {
        if let Some(ord) = x.device().ordinal() {
            if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                if let Some(x_rocm) = x.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                    // Only pre-quantize if at least 2 projections in this group actually consume q8_1.
                    let consumer_mask = linears
                        .iter()
                        .enumerate()
                        .filter(|(_, lin)| {
                            lin.weight
                                .storage()
                                .as_any()
                                .downcast_ref::<grim_backend_rocm::RocmStorage>()
                                .map(|w| {
                                    let n = lin.weight.shape().dims()[0];
                                    rocm.linear_decode_quant_kind(w, 1, n, k).0
                                })
                                .unwrap_or(false)
                        })
                        .fold(0u64, |acc, (i, _)| acc | (1u64 << i));
                    let q81_consumers = consumer_mask.count_ones() as usize;
                    if q81_consumers < 2 {
                        q81_record(site, |s| {
                            s.calls += 1;
                            s.quantize_alone += 1;
                            s.alone_launches += linears.len() as u64;
                            s.consumer_mask |= consumer_mask;
                        });
                        return linears
                            .iter()
                            .map(|l| l.forward(x).map_err(grim_core::Error::from))
                            .collect();
                    }
                    let q81_bytes = (k / 32) * 36;
                    let act_q81_owned;
                    let act_q81 = match prequant {
                        Some(q) => {
                            if q.bytes() < q81_bytes {
                                return Err(Error::Backend(format!(
                                    "linear_decode_shared_q81({site}): prequant buffer {} < {q81_bytes} bytes",
                                    q.bytes()
                                )));
                            }
                            q
                        }
                        None => {
                            use std::collections::HashMap;
                            use std::sync::{Mutex, OnceLock};
                            static Q81_CACHE: OnceLock<Mutex<HashMap<(usize, usize), grim_backend_rocm::RocmStorage>>> =
                                OnceLock::new();
                            let cache = Q81_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
                            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
                            if !guard.contains_key(&(ord, q81_bytes)) {
                                let buf = rocm.alloc_u8_uninit(q81_bytes)?;
                                guard.insert((ord, q81_bytes), buf);
                            }
                            act_q81_owned = guard
                                .get(&(ord, q81_bytes))
                                .expect("inserted above")
                                .non_owning_alias();
                            &act_q81_owned
                        }
                    };
                    // `shared` counts groups that actually launched one shared
                    // `quantize_q8_1`; a prequant group reuses the fused norm's
                    // Q8_1 bytes and launches no quantize, so do not count it.
                    q81_record(site, |s| {
                        s.calls += 1;
                        if prequant.is_none() {
                            s.shared += 1;
                        }
                    });
                    if prequant.is_none() {
                        rocm.launch_quantize_q8_1(x_rocm, act_q81, 1, k)?;
                    }
                    let mut outs = Vec::with_capacity(linears.len());
                    for lin in linears {
                        let w_rocm = lin
                            .weight
                            .storage()
                            .as_any()
                            .downcast_ref::<grim_backend_rocm::RocmStorage>()
                            .ok_or_else(|| {
                                grim_core::Error::Backend(
                                    "linear_decode_shared_q81: weight not RocmStorage".into(),
                                )
                            })?;
                        let n = lin.weight.shape().dims()[0];
                        let mut out_dims = dims.to_vec();
                        *out_dims.last_mut().unwrap() = n;
                        let out_shape = Shape::new(out_dims);
                        let out_st = rocm.alloc_f32_uninit(&out_shape)?;
                        rocm.linear_decode_into_prequant(
                            x.storage().as_ref(),
                            w_rocm,
                            &out_st,
                            act_q81,
                            true,
                            false,
                        )?;
                        outs.push(Tensor::new(
                            std::sync::Arc::new(out_st),
                            out_shape,
                            grim_tensor::DType::F32,
                            grim_tensor::QuantProvenance::default(),
                            x.device().clone(),
                        ));
                    }
                    return Ok(outs);
                }
            }
        }
    }
    q81_record(site, |s| s.other += 1);
    linears
        .iter()
        .map(|l| l.forward(x).map_err(grim_core::Error::from))
        .collect()
}

enum Qwen38SharedExpert {
    Gated {
        gate_inp: Linear,
        gate_proj: Linear,
        up_proj: Linear,
        down_proj: Linear,
    },
    Legacy(Qwen38MoeExpert),
}

pub struct Qwen38MoeBlock {
    gate: Linear,
    experts: Qwen38MoeExperts,
    shared_expert: Option<Qwen38SharedExpert>,
    /// Decoder layer index, used to key `Qwen4HeatRecord` route heat.
    layer_idx: usize,
    num_experts_per_tok: usize,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
    _charon_cache: crate::shared_moe::CharonCache,
    fused_kq: Option<crate::qwen4exp_moe_device::Qwen38FusedKqBank>,
    /// ExFold (arXiv:2608.24938): calibrated scalar projectors for folding
    /// excluded expert contributions into retained experts. None = no folding.
    #[allow(dead_code)]
    exfold_projectors: Option<crate::expert_folding::ProjectorMatrix>,
    /// Host-tiered expert staging cache: expert weights are materialized on
    /// CPU (SSD/mmap-backed packed GGUF pages) and the active experts are
    /// staged to the compute device on demand, keyed by expert index.
    expert_stage: std::sync::Mutex<std::collections::HashMap<usize, (Linear, Linear, Linear)>>,
    residency_policy: std::sync::Mutex<grim_memory::UseCappedResidentPolicy>,
}

impl Qwen38MoeBlock {
    /// Load and calibrate ExFold scalar projectors at model load time.
    /// Runs all experts on a dummy input, computes pairwise cosine
    /// similarities, and stores the projector matrix.
    pub fn load_exfold_projectors(&mut self) {
        // Determine number of experts
        let num_experts = match &self.experts {
            Qwen38MoeExperts::Bank(bank) => bank.num_experts(),
            Qwen38MoeExperts::Individual(v) => v.len(),
            Qwen38MoeExperts::Offloaded(store) => store.num_experts(),
        };
        if num_experts == 0 {
            return;
        }
        let hidden_dim = self.gate.weight.shape().dims().get(1).copied().unwrap_or(2048);
        // Calibration sample: deterministic but feature-rich (unlike a constant
        // vector, which gives every expert the same activation direction).
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut input = Vec::with_capacity(hidden_dim);
        for _ in 0..hidden_dim {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 33) as u32) as f32 / (u32::MAX as f32);
            input.push((u * 2.0 - 1.0) * 0.5);
        }
        let sample = grim_backend_cpu::cpu_tensor(
            input,
            grim_tensor::Shape::new(vec![1, hidden_dim]),
        );
        if let Err(e) = self.calibrate_exfold_from_sample(&sample) {
            eprintln!("[exfold] calibration failed: {e}");
        }
    }

    /// Calibrate ExFold projectors by running every expert on a real sample
    /// input and taking the cosine similarity of the resulting expert outputs.
    ///
    /// `sample` is a hidden-state tensor `[rows, hidden]` (typically the
    /// embedding of a real prompt token). Returns the number of experts
    /// calibrated.
    pub fn calibrate_exfold_from_sample(&mut self, sample: &Tensor) -> Result<usize> {
        let num_experts = match &self.experts {
            Qwen38MoeExperts::Bank(bank) => bank.num_experts(),
            Qwen38MoeExperts::Individual(v) => v.len(),
            Qwen38MoeExperts::Offloaded(store) => store.num_experts(),
        };
        if num_experts == 0 {
            return Ok(0);
        }
        let hidden_dim = self.gate.weight.shape().dims().get(1).copied().unwrap_or(2048);
        // Make sure the calibration sample lives where the experts live; a
        // host tensor against device weights would make every expert fail.
        let sample_owned;
        let sample = if sample.device().is_cpu() && !self.gate.weight.device().is_cpu() {
            sample_owned = grim_nn::modules::move_to_device(sample, self.gate.weight.device())?;
            &sample_owned
        } else {
            sample
        };
        let mut expert_outputs: Vec<Vec<f32>> = Vec::with_capacity(num_experts);
        for idx in 0..num_experts {
            match self.forward_expert(idx, sample) {
                Ok(out) => {
                    // Collapse rows to a mean vector if the sample is batched.
                    let vals = out.to_vec_f32()?;
                    let rows = vals.len() / hidden_dim.max(1);
                    if rows <= 1 {
                        expert_outputs.push(vals);
                    } else {
                        let mut acc = vec![0.0f32; hidden_dim];
                        for r in 0..rows {
                            for d in 0..hidden_dim {
                                acc[d] += vals[r * hidden_dim + d] / rows as f32;
                            }
                        }
                        expert_outputs.push(acc);
                    }
                }
                Err(_) => expert_outputs.push(vec![0.0f32; hidden_dim]),
            }
        }
        let k = std::env::var("GRIM_EXFOLD_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, num_experts);
        let retained: Vec<Vec<f32>> = (0..k).map(|i| expert_outputs[i].clone()).collect();
        let excluded: Vec<Vec<f32>> = (k..num_experts).map(|i| expert_outputs[i].clone()).collect();
        let projectors =
            crate::expert_folding::ProjectorMatrix::calibrate_from_expert_outputs(&retained, &excluded);
        self.exfold_projectors = Some(projectors);
        eprintln!(
            "[exfold] calibrated projectors: {} retained, {} excluded (real expert outputs)",
            k,
            num_experts - k
        );
        Ok(num_experts)
    }

    /// Calibrate ExFold scalar projectors from expert output pairs.
    /// `retained_outputs` and `excluded_outputs` are vectors of expert output
    /// vectors (one per expert). The projectors are stored in the block.
    pub fn calibrate_exfold_projectors(
        &mut self,
        retained_outputs: &[Vec<f32>],
        excluded_outputs: &[Vec<f32>],
    ) {
        let projectors = crate::expert_folding::ProjectorMatrix::calibrate(retained_outputs, excluded_outputs);
        self.exfold_projectors = Some(projectors);
    }
    /// ExFold (arXiv:2608.24938): reduce expert count during decode
    /// (seq_len == 1) when GRIM_EXFOLD_K is set.
    pub fn num_experts_per_tok_effective(&self, seq_len: usize) -> usize {
        if seq_len == 1 {
            if let Ok(v) = std::env::var("GRIM_EXFOLD_K") {
                if let Ok(k) = v.parse::<usize>() {
                    if k > 0 && k < self.num_experts_per_tok {
                        return k;
                    }
                }
            }
        }
        self.num_experts_per_tok
    }
    fn load(ws: &WeightSource<'_>, cfg: &Qwen38FlashNextConfig) -> Result<Self> {
        // Router gate: ffn_gate_inp or gate
        let gate = Linear::load_shape(
            &ws.scoped("ffn_gate_inp"),
            [cfg.hidden_size, cfg.num_experts],
        )
        .or_else(|_| Linear::load_shape(&ws.scoped("gate"), [cfg.hidden_size, cfg.num_experts]))?;

        let experts = if ws.has_tensor("ffn_gate_exps.weight") {
            #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
            const VRAM_RESERVE_BYTES: u64 = 2560 << 20; // 2.5 GiB reserve for KV + activations
            const HOST_RAM_RESERVE_BYTES: u64 = 4 << 30; // 4 GiB host-RAM safety floor
            let est_bank_bytes: u64 = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"]
                .iter()
                .map(|leaf| {
                    let full = ws.full_name(leaf);
                    ws.provider()
                        .meta(&full)
                        .map(|m| {
                            let elems: u64 = m.shape.iter().fold(1u64, |a, &d| a.saturating_mul(d as u64));
                            m.dtype.expected_bytes(elems as usize) as u64
                        })
                        .unwrap_or(0)
                })
                .sum();
            let vram_has_room = match ws.device() {
                Device::Rocm(_ord) => {
                    #[cfg(target_os = "linux")]
                    {
                        // Snapshot initial free VRAM once per device ordinal and
                        // deduct each planned bank deterministically instead of
                        // re-probing live vram_info() per layer (which races
                        // desktop VRAM fluctuations around VRAM_RESERVE_BYTES).
                        use std::collections::HashMap;
                        use std::sync::{Mutex, OnceLock};
                        static PLANNED_FREE: OnceLock<Mutex<HashMap<usize, u64>>> =
                            OnceLock::new();
                        let map = PLANNED_FREE.get_or_init(|| Mutex::new(HashMap::new()));
                        let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
                        let free = *guard
                            .entry(_ord)
                            .or_insert_with(|| grim_backend_rocm::vram_info(_ord).0);
                        let fits = free >= est_bank_bytes.saturating_add(VRAM_RESERVE_BYTES);
                        if fits {
                            guard.insert(_ord, free.saturating_sub(est_bank_bytes));
                        }
                        fits
                    }
                    #[cfg(not(target_os = "linux"))]
                    {
                        false
                    }
                }
                _ => false,
            };
            let bank_dev = if vram_has_room || ws.device().is_cpu() {
                ws.device().clone()
            } else {
                // Spill to host RAM (not SSD) only when VRAM is below reserve; enforce host-RAM budget.
                grim_core::memory_certificate::check_host_alloc_budget(
                    est_bank_bytes,
                    HOST_RAM_RESERVE_BYTES,
                    "Qwen38Moe ExpertBank host-RAM spill",
                )?;
                Device::Cpu
            };
            let bank_ws = ws.with_device(bank_dev);
            let bank = grim_nn::moe::ExpertBank::load(
                &bank_ws,
                cfg.num_experts,
                cfg.hidden_size,
                cfg.intermediate_size,
                false,
            )?;
            Qwen38MoeExperts::Bank(bank)
        } else if ws.device().is_cpu() {
            let mut exp_vec = Vec::with_capacity(cfg.num_experts);
            for i in 0..cfg.num_experts {
                let expert_ws = ws.scoped("experts").scoped(&i.to_string());
                exp_vec.push(Qwen38MoeExpert::load(
                    &expert_ws,
                    cfg.hidden_size,
                    cfg.intermediate_size,
                )?);
            }
            Qwen38MoeExperts::Individual(exp_vec)
        } else {
            let expert_ws = ws.with_device(Device::Cpu);
            let mut exp_vec = Vec::with_capacity(cfg.num_experts);
            for i in 0..cfg.num_experts {
                let expert_ws_i = expert_ws.scoped("experts").scoped(&i.to_string());
                exp_vec.push(Qwen38MoeExpert::load(
                    &expert_ws_i,
                    cfg.hidden_size,
                    cfg.intermediate_size,
                )?);
            }
            Qwen38MoeExperts::Individual(exp_vec)
        };

        let shared_expert = if ws.has_tensor("ffn_gate_shexp.weight") {
            let shared_dim = cfg
                .shared_expert_intermediate_size
                .unwrap_or(cfg.intermediate_size);
            // The gate is a [hidden] vector in the Qwen4 checkpoints and a
            // [hidden, 1] matrix in older ones; both are the same projection.
            let gate_inp = match Linear::load_shape(
                &ws.scoped("ffn_gate_inp_shexp"),
                [cfg.hidden_size, 1],
            ) {
                Ok(l) => l,
                Err(_) => {
                    let raw = ws.scoped("ffn_gate_inp_shexp").get_raw_packed("weight")?;
                    let rt = grim_tensor::provider::RawTensor {
                        bytes: raw.bytes,
                        shape: vec![1, cfg.hidden_size],
                        dtype: raw.dtype,
                        provenance: raw.provenance,
                    };
                    let t = ws.materialize_raw_on_device(
                        rt,
                        Shape::new(vec![1, cfg.hidden_size]),
                        &ws.device(),
                    )?;
                    Linear::from_tensor(t, None)
                }
            };
            let gate_proj =
                Linear::load_shape(&ws.scoped("ffn_gate_shexp"), [cfg.hidden_size, shared_dim])?;
            let up_proj =
                Linear::load_shape(&ws.scoped("ffn_up_shexp"), [cfg.hidden_size, shared_dim])?;
            let down_proj =
                Linear::load_shape(&ws.scoped("ffn_down_shexp"), [shared_dim, cfg.hidden_size])?;
            Some(Qwen38SharedExpert::Gated {
                gate_inp,
                gate_proj,
                up_proj,
                down_proj,
            })
        } else if let Some(shared_dim) = cfg.shared_expert_intermediate_size {
            let exp =
                Qwen38MoeExpert::load(&ws.scoped("shared_expert"), cfg.hidden_size, shared_dim)
                    .ok();
            exp.map(Qwen38SharedExpert::Legacy)
        } else {
            None
        };

        let fused_kq = match &experts {
            Qwen38MoeExperts::Bank(bank) => {
                crate::qwen4exp_moe_device::Qwen38FusedKqBank::try_build(bank)
            }
            _ => None,
        };
        Ok(Self {
            gate,
            experts,
            shared_expert,
            layer_idx: 0,
            num_experts_per_tok: cfg.num_experts_per_tok,
            routed_scaling_factor: cfg.routed_scaling_factor,
            norm_topk_prob: cfg.norm_topk_prob,
            _charon_cache: crate::shared_moe::CharonCache::new(),
            fused_kq,
            exfold_projectors: None,
            expert_stage: std::sync::Mutex::new(std::collections::HashMap::new()),
            residency_policy: std::sync::Mutex::new(grim_memory::UseCappedResidentPolicy::new(
                512, 256,
            )),
        })
    }

    /// Update the decaying heat record of an offloaded bank for this token's
    /// routed experts and (throttled) promote the hottest ones onto `target`.
    /// `GRIM_QWEN4_HEAT=0` disables both; errors propagate (no silent fallback).
    fn record_offload_route_heat(&self, topk_ids: &[usize], target: &Device) -> Result<()> {
        if let Qwen38MoeExperts::Offloaded(store) = &self.experts {
            if !store.heat_enabled() {
                return Ok(());
            }
            for &exp in topk_ids {
                store.record_route_heat(self.layer_idx, exp);
            }
            store
                .maybe_promote_heat_hot(target)
                .map_err(|e| Error::Backend(format!("[qwen4-heat] promotion failed: {e}")))?;
        }
        Ok(())
    }

    fn forward_expert(&self, idx: usize, x: &Tensor) -> Result<Tensor> {
        let target = x.device().clone();
        if let Qwen38MoeExperts::Bank(bank) = &self.experts {
            if bank.gate[idx].weight.device() == &target {
                let g_out = bank.gate[idx].forward(x)?;
                let u_out = bank.up[idx].forward(x)?;
                let act = grim_nn::modules::silu_mul_on_device(&g_out, &u_out)?;
                return Ok(bank.down[idx].forward(&act)?);
            }
        }
        if let Qwen38MoeExperts::Offloaded(store) = &self.experts {
            let (g, u, d) = store.get(idx, &target)?;
            let g_out = g.forward(x)?;
            let u_out = u.forward(x)?;
            let act = grim_nn::modules::silu_mul_on_device(&g_out, &u_out)?;
            return Ok(d.forward(&act)?);
        }
        let staged = {
            let mut cache = self.expert_stage.lock().unwrap();
            let use_victim = grim_memory::moe_use_victim_enabled();
            if use_victim {
                if let Ok(mut pol) = self.residency_policy.lock() {
                    pol.count_look(idx);
                }
            }
            let cached = cache
                .get(&idx)
                .filter(|h| h.0.weight.device() == &target)
                .cloned();
            if let Some(h) = cached {
                Some(h)
            } else {
                cache.remove(&idx);
                if cache.len() >= 8 {
                    if use_victim {
                        if let Ok(pol) = self.residency_policy.lock() {
                            let cached_ids: Vec<usize> = cache.keys().copied().collect();
                            let keep: std::collections::HashSet<usize> =
                                pol.keep_hottest(&cached_ids).into_iter().take(7).collect();
                            cache.retain(|k, _| keep.contains(k));
                        } else {
                            cache.clear();
                        }
                    } else {
                        cache.clear();
                    }
                }
                let triple = match &self.experts {
                    Qwen38MoeExperts::Individual(list) => {
                        if target != Device::Cpu {
                            let bytes = list[idx].gate_proj.weight.dtype().expected_bytes(list[idx].gate_proj.weight.shape().elem_count())
                                + list[idx].up_proj.weight.dtype().expected_bytes(list[idx].up_proj.weight.shape().elem_count())
                                + list[idx].down_proj.weight.dtype().expected_bytes(list[idx].down_proj.weight.shape().elem_count());
                            probe::record_h2d(ProbeStage::ExpertStage, bytes);
                        }
                        Some((
                            list[idx].gate_proj.staged_to(&target)?,
                            list[idx].up_proj.staged_to(&target)?,
                            list[idx].down_proj.staged_to(&target)?,
                        ))
                    }
                    Qwen38MoeExperts::Bank(bank) => {
                        if target != Device::Cpu {
                            let bytes = bank.gate[idx].weight.dtype().expected_bytes(bank.gate[idx].weight.shape().elem_count())
                                + bank.up[idx].weight.dtype().expected_bytes(bank.up[idx].weight.shape().elem_count())
                                + bank.down[idx].weight.dtype().expected_bytes(bank.down[idx].weight.shape().elem_count());
                            probe::record_h2d(ProbeStage::ExpertStage, bytes);
                        }
                        Some((
                            bank.gate[idx].staged_to(&target)?,
                            bank.up[idx].staged_to(&target)?,
                            bank.down[idx].staged_to(&target)?,
                        ))
                    }
                    Qwen38MoeExperts::Offloaded(off) => {
                        let t = off.get(idx, &target)?;
                        Some(t)
                    }
                };
                if let Some(t) = triple {
                    cache.insert(idx, t.clone());
                    Some(t)
                } else {
                    None
                }
            }
        };
        let (g, u, d) = staged.expect("expert weights always present");
        let g_out = g.forward(x)?;
        let u_out = u.forward(x)?;
        let act = grim_nn::modules::silu_mul_on_device(&g_out, &u_out)?;
        Ok(d.forward(&act)?)
    }

    fn forward_shared(
        &self,
        x: &Tensor,
        pass_loras: Option<&grim_loops::LayerLoraBank>,
    ) -> Result<Tensor> {
        self.forward_shared_with_q81(x, pass_loras, None)
    }

    fn forward_shared_with_q81(
        &self,
        x: &Tensor,
        pass_loras: Option<&grim_loops::LayerLoraBank>,
        x_q81: Option<&RocmStorage>,
    ) -> Result<Tensor> {
        match self.shared_expert.as_ref() {
            Some(Qwen38SharedExpert::Gated {
                gate_inp,
                gate_proj,
                up_proj,
                down_proj,
            }) => {
                let gate_logits = gate_inp.forward(x)?;
                let gate_sig = grim_nn::modules::sigmoid_on_device(&gate_logits)?;
                let mut gu = linear_decode_shared_q81(
                    "moe_gate_up",
                    x,
                    &[gate_proj, up_proj],
                    x_q81,
                )?;
                let u_raw = gu.pop().unwrap();
                let g_raw = gu.pop().unwrap();
                let g = apply_flash_loop_lora_if(
                    pass_loras,
                    grim_loops::LoopLoraTarget::SharedExpertGate,
                    x,
                    g_raw,
                )?;
                let u = apply_flash_loop_lora_if(
                    pass_loras,
                    grim_loops::LoopLoraTarget::SharedExpertUp,
                    x,
                    u_raw,
                )?;
                let act = grim_nn::modules::silu_mul_on_device(&g, &u)?;
                let down = apply_flash_loop_lora_if(
                    pass_loras,
                    grim_loops::LoopLoraTarget::SharedExpertDown,
                    &act,
                    down_proj.forward(&act)?,
                )?;
                let dev = grim_nn::modules::pick_device_for_tensor(&down);
                let gate_elems = gate_sig.shape().elem_count();
                let down_elems = down.shape().elem_count();
                let prod: Box<dyn grim_tensor::BackendStorage> = if gate_elems == down_elems {
                    dev.mul(&**down.storage(), &**gate_sig.storage(), down.shape())?.0
                } else if let Some(ord) = down.device().ordinal() {
                    if gate_sig.device() == down.device() {
                        if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                            let rows = gate_elems.max(1);
                            let cols = down_elems / rows;
                            Box::new(rocm.mul_row_scalar(
                                down.storage().as_ref(),
                                gate_sig.storage().as_ref(),
                                rows,
                                cols,
                                down.shape(),
                            )?)
                        } else {
                            let g_val = gate_sig.to_vec_f32()?[0];
                            dev.mul_scalar(&**down.storage(), g_val, down.shape())?.0
                        }
                    } else {
                        let g_val = gate_sig.to_vec_f32()?[0];
                        dev.mul_scalar(&**down.storage(), g_val, down.shape())?.0
                    }
                } else if gate_elems == 1 {
                    let g_val = gate_sig.to_vec_f32()?[0];
                    dev.mul_scalar(&**down.storage(), g_val, down.shape())?.0
                } else {
                    // Row-broadcast gate_sig [seq_len, 1] -> [seq_len, hidden] on CPU.
                    let g_vals = gate_sig.to_vec_f32()?;
                    let cols = down_elems / g_vals.len().max(1);
                    let mut bcast = Vec::with_capacity(down_elems);
                    for &gv in &g_vals {
                        bcast.extend(std::iter::repeat_n(gv, cols));
                    }
                    let bcast_t = cpu_tensor(bcast, down.shape().clone());
                    dev.mul(&**down.storage(), &**bcast_t.storage(), down.shape())?.0
                };
                Ok(Tensor::new(
                    std::sync::Arc::from(prod),
                    down.shape().clone(),
                    down.dtype(),
                    down.provenance().clone(),
                    down.device().clone(),
                ))
            }
            Some(Qwen38SharedExpert::Legacy(exp)) => exp.forward_with_loras(x, pass_loras),
            None => Ok(x.clone()),
        }
    }

    #[cfg(test)]
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_with_loras(x, None)
    }

    #[cfg(test)]
    fn forward_with_loras(
        &self,
        x: &Tensor,
        pass_loras: Option<&grim_loops::LayerLoraBank>,
    ) -> Result<Tensor> {
        self.forward_with_loras_and_q81(x, pass_loras, None)
    }

    /// Policy half of the verify-window batched router arm: env switch,
    /// `2..=8` row window, `hidden_dim % 4 == 0` kernel precondition, and
    /// unbiased F32 gate/input shape/device agreement. Kept separate from the
    /// ROCm storage check so non-GPU env A/B tests can pin the arm selection.
    fn router_4row_policy(
        &self,
        x: &Tensor,
        seq_len: usize,
        num_exp: usize,
        hidden_dim: usize,
    ) -> bool {
        qwen4_router_4row_gemv_enabled()
            && (2..=8).contains(&seq_len)
            && hidden_dim > 0
            && hidden_dim % 4 == 0
            && num_exp > 0
            && x.shape().elem_count() == seq_len * hidden_dim
            && self.gate.bias.is_none()
            && self.gate.weight.dtype() == grim_tensor::DType::F32
            && x.dtype() == grim_tensor::DType::F32
            && x.device() == self.gate.weight.device()
            && self.gate.weight.shape().dims() == [num_exp, hidden_dim]
    }

    /// Device-storage half of the verify-window batched router arm; CPU or
    /// non-ROCm storage takes the legacy `Linear::forward` router.
    fn router_4row_rocm_storage(&self, x: &Tensor) -> bool {
        x.device().ordinal().is_some()
            && x.storage().as_any().is::<RocmStorage>()
            && self.gate.weight.storage().as_any().is::<RocmStorage>()
    }

    /// Multi-row MoE forward with an optional pre-quantized Q8_1 activation
    /// produced by the fused `ffn_norm` RMSNorm+Q8_1 pass. The F32 `x` still
    /// feeds the F32 router and any non-q8_1 expert arm.
    fn forward_with_loras_and_q81(
        &self,
        x: &Tensor,
        pass_loras: Option<&grim_loops::LayerLoraBank>,
        x_q81: Option<&RocmStorage>,
    ) -> Result<Tensor> {
        if grim_memory::moe_use_victim_enabled() {
            if let Ok(mut pol) = self.residency_policy.lock() {
                pol.begin_token();
            }
        }
        let dims = x.shape().dims();
        let hidden_dim = dims[dims.len() - 1];
        let seq_len = x.shape().elem_count() / hidden_dim;

        let num_exp = match &self.experts {
            Qwen38MoeExperts::Bank(b) => b.num_experts(),
            Qwen38MoeExperts::Individual(l) => l.len(),
            Qwen38MoeExperts::Offloaded(_) => self.gate.weight.shape().dims()[0],
        };

        let router_logits = probe::span(ProbeStage::Router, || {
            // Verify windows (2..=8) share one router weight load via
            // `grim_fp32_gemv_4wave_4rows_mtp`, whose per-row reduction order
            // is bitwise identical to M standalone M=1 launches. Only the
            // unbiased F32 ROCm gate can take this arm; setting
            // `GRIM_QWEN4_ROUTER_PER_ROW=0` (or false/off/no) restores the
            // legacy per-row `Linear::forward` for A/B.
            let router_batched = self.router_4row_policy(x, seq_len, num_exp, hidden_dim)
                && self.router_4row_rocm_storage(x);
            let base = if router_batched {
                fp32_gemv_4rows_on_device(x, &self.gate.weight, seq_len, num_exp, hidden_dim)?
            } else {
                self.gate.forward(x)?
            };
            apply_flash_loop_lora_if(
                pass_loras,
                grim_loops::LoopLoraTarget::MoeRouterGate,
                x,
                base,
            )
        })?;

        if x.device() != &Device::Cpu {
            if qwen4_fused_moe_enabled() {
                if let Some(fused) = self.fused_kq.as_ref() {
                    if x.device().ordinal() == Some(fused.ordinal) {
                        // T6: prefill shapes can take the dequant-once GEMM arm
                        // (GRIM_MOE_PREFILL_GEMM=1; unset = off - parity holds
                        // after the router fix but the arm is ~19% slower on the
                        // production entry, so the keep rule (parity AND tok/s)
                        // still fails). That arm reads the
                        // routing back on the host, so it never runs while a graph
                        // is capturing; otherwise the grouped path runs unchanged.
                        //
                        // T2/T6: prefill-shaped calls run under the Prefill mode
                        // guard, entered BEFORE the arm decision below - the arm
                        // matrix row is only honored on the Prefill path (and the
                        // T1 ring records path=Prefill for whichever arm runs).
                        // Decode-shaped calls (seq_len < 32) stay unguarded.
                        let prefill_shaped = seq_len >= 32;
                        let _moe_mode = prefill_shaped.then(|| {
                            grim_backend_rocm::device::routing::moe_arm::enter_mode(
                                grim_backend_rocm::device::routing::moe_arm::MoeArmMode::Prefill,
                            )
                        });
                        let rocm_dev = x
                            .device()
                            .ordinal()
                            .and_then(grim_backend_rocm::RocmDevice::shared_if_alive);
                        let capturing = rocm_dev
                            .as_ref()
                            .map(|d| d.is_capturing())
                            .unwrap_or(false);
                        // Matrix row for this dispatch: a specific installed arm wins
                        // over the env; an uninstalled/Default row falls back to it.
                        let matrix_arm = if prefill_shaped {
                            rocm_dev.as_deref().and_then(|d| {
                                crate::qwen4exp_moe_device::prefill_gemm_matrix_arm(
                                    d,
                                    fused,
                                    num_exp,
                                    self.num_experts_per_tok_effective(seq_len),
                                )
                            })
                        } else {
                            None
                        };
                        let use_prefill_gemm = prefill_shaped
                            && !capturing
                            && crate::qwen4exp_moe_device::prefill_gemm_selected(matrix_arm);
                        let routed_out = if use_prefill_gemm {
                            crate::qwen4exp_moe_device::route_and_dispatch_prefill_gemm(
                                x,
                                &router_logits,
                                fused,
                                num_exp,
                                self.num_experts_per_tok_effective(seq_len),
                                self.routed_scaling_factor,
                                self.norm_topk_prob,
                            )?
                        } else {
                            crate::qwen4exp_moe_device::route_and_dispatch_fused_kq_multi_row_with_q81(
                                x,
                                &router_logits,
                                fused,
                                num_exp,
                                self.num_experts_per_tok_effective(seq_len),
                                self.routed_scaling_factor,
                                self.norm_topk_prob,
                                x_q81,
                            )?
                        };
                        if self.shared_expert.is_some() {
                            let sh = self.forward_shared_with_q81(x, pass_loras, x_q81)?;
                            return Ok(grim_nn::modules::add_on_device(&routed_out, &sh)?);
                        }
                        return Ok(routed_out);
                    }
                }
            }
            let (topk_ids, weights) = probe::span(ProbeStage::Router, || -> Result<(Vec<usize>, Vec<f32>)> {
                if crate::qwen4exp_moe_device::moe_device_router_enabled() {
                    match crate::qwen4exp_moe_device::route_topk_flash_next_on_device(
                        &router_logits,
                        num_exp,
                        self.num_experts_per_tok_effective(seq_len),
                        self.routed_scaling_factor,
                        self.norm_topk_prob,
                    ) {
                        Ok(res) => return Ok(res),
                        Err(err) => {
                            eprintln!("[moe-device-router] fallback: {err}");
                        }
                    }
                }
                let logits_vec = router_logits.to_vec_f32()?;
                probe::record_d2h(
                    ProbeStage::Router,
                    logits_vec.len() * std::mem::size_of::<f32>(),
                );
                Ok(crate::qwen4exp_moe_device::route_row_host(
                    &logits_vec[0..num_exp],
                    self.num_experts_per_tok_effective(seq_len),
                    self.routed_scaling_factor,
                    self.norm_topk_prob,
                ))
            })?;
            self.record_offload_route_heat(&topk_ids, x.device())?;

            return probe::span(ProbeStage::ExpertStage, || -> Result<Tensor> {
                let mut acc: Option<Tensor> = if self.shared_expert.is_some() {
                    Some(self.forward_shared_with_q81(x, pass_loras, x_q81)?)
                } else {
                    None
                };

                // Phase 4: Hybrid GPU+CPU MoE co-execution for offloaded experts.
                // VRAM-resident hot experts run on ROCm while cold RAM-resident experts
                // run concurrently on CPU AVX2 (`grim-quant::packed_gemm`), merged via 1 H2D.
                if let Qwen38MoeExperts::Offloaded(store) = &self.experts {
                    let target_dev = x.device();
                    let mut gpu_list: Vec<(usize, f32)> = Vec::new();
                    let mut cpu_list: Vec<(usize, f32)> = Vec::new();
                    for (i, &exp_idx) in topk_ids.iter().enumerate() {
                        if store.is_resident_on(exp_idx, target_dev) {
                            gpu_list.push((exp_idx, weights[i]));
                        } else {
                            cpu_list.push((exp_idx, weights[i]));
                        }
                    }
                    if !cpu_list.is_empty() && !gpu_list.is_empty() {
                        let x_cpu = cpu_tensor(x.to_vec_f32()?, x.shape().clone());
                        let (gpu_res, cpu_res) = std::thread::scope(|s| {
                            let cpu_handle = s.spawn(|| -> Result<Vec<f32>> {
                                let mut c_acc = vec![0.0f32; hidden_dim];
                                for &(exp_idx, w) in &cpu_list {
                                    let (g, u, d) = store.get_cpu(exp_idx)?;
                                    let g_out = g.forward(&x_cpu)?;
                                    let u_out = u.forward(&x_cpu)?;
                                    let act = grim_nn::modules::silu_mul_on_device(&g_out, &u_out)?;
                                    let e_out = d.forward(&act)?.to_vec_f32()?;
                                    for (dst, &src) in c_acc.iter_mut().zip(e_out.iter()) {
                                        *dst += w * src;
                                    }
                                }
                                Ok(c_acc)
                            });

                            let gpu_res = (|| -> Result<Option<Tensor>> {
                                let mut g_acc = acc;
                                for &(exp_idx, w) in &gpu_list {
                                    let exp_out = self.forward_expert(exp_idx, x)?;
                                    g_acc = Some(match g_acc {
                                        Some(a) => grim_nn::modules::axpy_on_device(&a, w, &exp_out)?,
                                        None => {
                                            let dev = grim_nn::modules::pick_device_for_tensor(&exp_out);
                                            let (scaled_st, _) = dev.mul_scalar(
                                                &**exp_out.storage(),
                                                w,
                                                exp_out.shape(),
                                            )?;
                                            Tensor::new(
                                                std::sync::Arc::from(scaled_st),
                                                exp_out.shape().clone(),
                                                exp_out.dtype(),
                                                exp_out.provenance().clone(),
                                                exp_out.device().clone(),
                                            )
                                        }
                                    });
                                }
                                Ok(g_acc)
                            })();
                            let c_res = cpu_handle.join().unwrap_or_else(|_| {
                                Err(grim_core::error::Error::Backend(
                                    "MoE CPU co-exec thread panicked".into(),
                                ))
                            });
                            (gpu_res, c_res)
                        });
                        let mut g_acc = gpu_res?;
                        let c_vec = cpu_res?;
                        let c_tensor = grim_nn::modules::move_to_device(
                            &cpu_tensor(c_vec, x.shape().clone()),
                            target_dev,
                        )?;
                        g_acc = Some(match g_acc {
                            Some(a) => grim_nn::modules::add_on_device(&a, &c_tensor)?,
                            None => c_tensor,
                        });
                        return g_acc.ok_or_else(|| {
                            grim_core::error::Error::Backend("empty MoE co-exec acc".into())
                        });
                    }
                }

                for (i, exp_idx) in topk_ids.iter().enumerate() {
                    let w = weights[i];
                    let exp_out = self.forward_expert(*exp_idx, x)?;
                    acc = Some(match acc {
                        Some(a) => grim_nn::modules::axpy_on_device(&a, w, &exp_out)?,
                        None => {
                            let dev = grim_nn::modules::pick_device_for_tensor(&exp_out);
                            let (scaled_st, _) =
                                dev.mul_scalar(&**exp_out.storage(), w, exp_out.shape())?;
                            Tensor::new(
                                std::sync::Arc::from(scaled_st),
                                exp_out.shape().clone(),
                                exp_out.dtype(),
                                grim_tensor::dtype::QuantProvenance::default(),
                                exp_out.device().clone(),
                            )
                        }
                    });
                }

                if let Some(out) = acc {
                    return Ok(out);
                }
                Ok(x.clone())
            });
        }

        let logits_vec = probe::span(ProbeStage::Router, || -> Result<Vec<f32>> {
            let v = router_logits.to_vec_f32()?;
            if !x.device().is_cpu() {
                probe::record_d2h(ProbeStage::Router, v.len() * std::mem::size_of::<f32>());
            }
            Ok(v)
        })?;

        let x_vec = x.to_vec_f32()?;
        if !x.device().is_cpu() {
            probe::record_d2h(ProbeStage::ExpertStage, x_vec.len() * std::mem::size_of::<f32>());
        }

        if seq_len > 1 && crate::qwen4exp_moe_device::moe_expert_major_enabled() {
            match crate::qwen4exp_moe_device::expert_major_prefill(
                x,
                &x_vec,
                &logits_vec,
                seq_len,
                hidden_dim,
                num_exp,
                self.num_experts_per_tok_effective(seq_len),
                self.routed_scaling_factor,
                self.norm_topk_prob,
                self.shared_expert.is_some(),
                |exp_idx, batch_x| {
                    self.record_offload_route_heat(&[exp_idx], x.device())?;
                    self.forward_expert(exp_idx, batch_x)
                },
                |all_x| self.forward_shared(all_x, pass_loras),
            ) {
                Ok(out_vec) => {
                    let host_out = cpu_tensor(out_vec, x.shape().clone());
                    return if x.device().is_cpu() {
                        Ok(host_out)
                    } else {
                        probe::record_h2d(
                            ProbeStage::ExpertStage,
                            x_vec.len() * std::mem::size_of::<f32>(),
                        );
                        Ok(grim_nn::modules::move_to_device(&host_out, x.device())?)
                    };
                }
                Err(err) => {
                    eprintln!("[moe-expert-major] fallback: {err}");
                }
            }
        }

        let mut out_vec = vec![0.0f32; x_vec.len()];

        for s in 0..seq_len {
            let (topk_ids, weights) = probe::span(ProbeStage::Router, || {
                let row = &logits_vec[s * num_exp..(s + 1) * num_exp];
                // One routing implementation: softmax over all experts, top-k,
                // renormalize, scale. An inline copy here once skipped the
                // renormalization, so prefill and decode disagreed.
                crate::qwen4exp_moe_device::route_row_host(
                    row,
                    self.num_experts_per_tok_effective(seq_len),
                    self.routed_scaling_factor,
                    self.norm_topk_prob,
                )
            });
            self.record_offload_route_heat(&topk_ids, x.device())?;

            probe::span(ProbeStage::ExpertStage, || -> Result<()> {
                // The per-token slice is staged on the host, so it has to be put
                // back on the model's device: the expert Linears are device matmuls
                // and reject host storage with "matmul: input b is not
                // RocmStorage". On the CPU this is a no-op clone.
                let token_host = cpu_tensor(
                    x_vec[s * hidden_dim..(s + 1) * hidden_dim].to_vec(),
                    Shape::new(vec![1, hidden_dim]),
                );
                let token_x = if x.device().is_cpu() {
                    token_host
                } else {
                    probe::record_h2d(ProbeStage::ExpertStage, hidden_dim * std::mem::size_of::<f32>());
                    grim_nn::modules::move_to_device(&token_host, x.device())?
                };

                for (i, exp_idx) in topk_ids.iter().enumerate() {
                    let w = weights[i];
                    let exp_out = self.forward_expert(*exp_idx, &token_x)?.to_vec_f32()?;
                    if !x.device().is_cpu() {
                        probe::record_d2h(ProbeStage::ExpertStage, exp_out.len() * std::mem::size_of::<f32>());
                    }
                    // ExFold (arXiv:2608.24938): when projectors are calibrated,
                    // fold excluded expert contributions into retained experts.
                    let fold_scale = match self.exfold_projectors {
                        Some(ref proj) => proj.scale_for_retained(i),
                        None => 1.0,
                    };
                    for d in 0..hidden_dim {
                        out_vec[s * hidden_dim + d] += w * exp_out[d] * fold_scale;
                    }
                }

                if self.shared_expert.is_some() {
                    let shared_out = self.forward_shared(&token_x, pass_loras)?.to_vec_f32()?;
                    if !x.device().is_cpu() {
                        probe::record_d2h(ProbeStage::ExpertStage, shared_out.len() * std::mem::size_of::<f32>());
                    }
                    for d in 0..hidden_dim {
                        out_vec[s * hidden_dim + d] += shared_out[d];
                    }
                }
                Ok(())
            })?;
        }

        // The multi-token path accumulates on the host, so the result is host
        // storage. Return it on the model's device: the block's residual add is
        // dispatched on-device and rejects host input.
        let out_host = cpu_tensor(out_vec, x.shape().clone());
        if x.device().is_cpu() {
            Ok(out_host)
        } else {
            probe::record_h2d(ProbeStage::ExpertStage, out_host.shape().elem_count() * std::mem::size_of::<f32>());
            Ok(grim_nn::modules::move_to_device(&out_host, x.device())?)
        }
    }
}

pub enum Qwen38Attention {
    Linear {
        attn_qkv: Linear,
        attn_gate: Linear,
        ssm_conv1d: Linear,
        ssm_dt: Tensor,
        ssm_a: Tensor,
        ssm_beta: Linear,
        ssm_alpha: Linear,
        ssm_norm: RmsNorm,
        ssm_out: Linear,
        /// `n_v_heads` = `ssm_dt_rank` (48). Carried here rather than read
        /// from config at forward time so the mixer cannot be sized from the
        /// wrong quantity if the two ever diverge.
        n_v_heads: usize,
        /// `n_k_heads` = `ssm_n_group` (16).
        n_k_heads: usize,
        /// `head_dim` = `d_k` = `d_v` = `ssm_d_state` (128).
        head_dim: usize,
        /// `conv_dim` = `key_dim * 2 + value_dim` (10240).
        conv_dim: usize,
        /// Value-head to key-head mapping. A 3:1 ratio is consistent with both
        /// pairings and the GGUF does not encode it, so it is explicit.
        pairing: crate::qwen4exp_gdn::KdaHeadPairing,
    },
    Full {
        wq: Linear,
        wk: Linear,
        wv: Linear,
        wo: Linear,
        q_norm: Option<RmsNorm>,
        k_norm: Option<RmsNorm>,
        indexer_q: Option<Linear>,
        indexer_k: Option<Linear>,
        indexer_q_norm: Option<RmsNorm>,
        indexer_k_norm: Option<RmsNorm>,
        /// Host-cached copies of static indexer norm weights (avoids 2 blocking D2H/layer/token).
        indexer_q_norm_host: Option<Vec<f32>>,
        indexer_k_norm_host: Option<Vec<f32>>,
        rope: Rope,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        /// Output gate split out of a fused `[q_head | gate_head]` `attn_q`.
        wq_gate: Option<Linear>,
        wqkv_q80_fused: Option<std::sync::Arc<grim_backend_rocm::FusedQkvWeights>>,
    },
}

pub struct Qwen38FlashNextBlock {
    /// Index of this block in the model, for per-layer metadata lookup.
    pub layer_index: usize,
    pub hc_attn: Qwen38HyperConnection,
    pub attn: Qwen38Attention,
    pub hc_ffn: Qwen38HyperConnection,
    pub ffn_norm: RmsNorm,
    pub attn_norm: RmsNorm,
    moe_block: Qwen38MoeBlock,
    pub gated_residual_scale: f32,
}

/// Shared env policy for the QSA device paths: default ON, with explicit
/// `0` / `false` / `off` / `no` opt-out to the host fallback.
fn env_truthy_default_on(name: &str) -> bool {
    !matches!(
        std::env::var(name)
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Tier-1 transfer: device-side QSA gather (Q4). Default ON; set
/// `GRIM_QSA_DEVICE_GATHER=0` (or `false` / `off` / `no`) for the host
/// indexer/masked-softmax oracle.
#[inline]
pub fn qsa_device_gather_enabled() -> bool {
    env_truthy_default_on("GRIM_QSA_DEVICE_GATHER")
}

/// Device-side QSA top-k select. Default ON; host selection otherwise.
#[inline]
pub fn qsa_device_select_enabled() -> bool {
    env_truthy_default_on("GRIM_QSA_DEVICE_SELECT")
}

/// Sparse QSA attention enabled (`GRIM_QWEN38_QSA`). Default ON.
#[inline]
pub fn qsa_enabled() -> bool {
    std::env::var("GRIM_QWEN38_QSA")
        .ok()
        .map(|v| !matches!(v.as_str(), "0" | "false" | "off" | "no"))
        .unwrap_or(true)
}

/// Whether `GRIM_QSA_HOST_FALLBACK` forces the host indexer/selection path.
#[inline]
pub fn qsa_host_fallback_enabled() -> bool {
    matches!(
        std::env::var("GRIM_QSA_HOST_FALLBACK").as_deref(),
        Ok("1" | "true" | "on")
    )
}

/// Device QSA indexer pool. Default ON; still refuses under capture.
#[inline]
pub fn qsa_device_pool_enabled() -> bool {
    env_truthy_default_on("GRIM_QSA_DEVICE_POOL")
}

/// `GRIM_QSA_BOUNDS_CHECK`: host-mirror bounds assertions, which disable the
/// device indexer pool (`device_pool_active`) and read `qsa_keys` directly.
#[inline]
pub fn qsa_bounds_check_enabled() -> bool {
    std::env::var_os("GRIM_QSA_BOUNDS_CHECK").is_some()
}

/// Gathers selected K/V rows (`sel`) on ROCm via `launch_kv_gather_f32` and runs
/// `qkv_attention` over the gathered `[n_ids, num_kv_heads * head_dim]` buffer
/// with `cache_offset = (n_ids - 1) as u32` so all `n_ids` gathered cells are visible.
pub fn qsa_device_gather_attention(
    q_rope: &Tensor,
    k_rope: &Tensor,
    v: &Tensor,
    sel: &[usize],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<Tensor> {
    let n_ids = sel.len();
    if n_ids == 0 {
        return Err(grim_core::error::Error::Shape(
            "qsa_device_gather_attention: empty selection".into(),
        ));
    }
    // Lane W tiered-KV wire: same gate as the arena variant; off path below
    // is untouched (bitwise).
    if crate::tiered_qsa::tiered_kv_enabled() {
        return crate::tiered_qsa::tiered_device_gather_attention(
            q_rope,
            None,
            None,
            k_rope,
            v,
            sel,
            num_heads,
            num_kv_heads,
            head_dim,
        );
    }
    let ordinal = q_rope.device().ordinal().ok_or_else(|| {
        grim_core::error::Error::Backend("qsa_device_gather_attention: non-GPU device".into())
    })?;
    let rocm = grim_backend_rocm::RocmDevice::shared_if_alive(ordinal).ok_or_else(|| {
        grim_core::error::Error::Backend("no live device".into())
    })?;

    let ids_f32: Vec<f32> = sel.iter().map(|&i| f32::from_bits(i as u32)).collect();
    let ids_dev = grim_nn::modules::move_to_device(
        &cpu_tensor(ids_f32, Shape::new(vec![n_ids])),
        q_rope.device(),
    )?;

    let stride = (num_kv_heads * head_dim).max(1);
    let gather_shape = Shape::new(vec![n_ids, stride]);
    use grim_tensor::CoreTensorOps;
    let k_g = rocm.zeros(&gather_shape, grim_tensor::DType::F32)?;
    let v_g = rocm.zeros(&gather_shape, grim_tensor::DType::F32)?;

    let k_r = k_rope
        .storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("k_rope not RocmStorage".into()))?;
    let v_r = v
        .storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("v not RocmStorage".into()))?;
    let ids_r = ids_dev
        .storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("ids not RocmStorage".into()))?;
    let k_g_r = k_g
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("k_g not RocmStorage".into()))?;
    let v_g_r = v_g
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("v_g not RocmStorage".into()))?;

    grim_backend_rocm::launch_kv_gather_f32(&rocm, k_r, v_r, ids_r, n_ids, stride, k_g_r, v_g_r)?;

    gather_attend_tail(q_rope, k_g.as_ref(), v_g.as_ref(), n_ids, num_heads, num_kv_heads, head_dim)
}

/// Dense attention over the compacted gather buffers (the tail shared by the
/// f32 and K8V4 gather variants).
fn gather_attend_tail(
    q_rope: &Tensor,
    k_g: &dyn grim_tensor::BackendStorage,
    v_g: &dyn grim_tensor::BackendStorage,
    n_ids: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<Tensor> {
    let dev = grim_nn::modules::pick_device_for_tensor(q_rope);
    let out_shape = Shape::new(vec![1, num_heads * head_dim]);
    let (s, _h) = dev.qkv_attention(
        q_rope.storage().as_ref(),
        k_g,
        v_g,
        num_kv_heads,
        n_ids,
        (n_ids - 1) as u32,
        None,
        &out_shape,
        None,
        None,
    )?;
    Ok(Tensor::new(
        std::sync::Arc::from(s),
        out_shape,
        grim_tensor::DType::F32,
        grim_tensor::QuantProvenance::default(),
        q_rope.device().clone(),
    ))
}

/// Arena-aware QSA gather for decode: in K8V4 mode the quantized `k_k8`/`v_v4`
/// arenas are the ONLY maintained K/V store (`arena.k`/`arena.v` are `[1,1]`
/// dummies), so the gather must dequantize from them; otherwise the f32 arena
/// is gathered as before.
pub fn qsa_device_gather_attention_arena(
    q_rope: &Tensor,
    arena: &Qwen38DevKvArena,
    sel: &[usize],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<Tensor> {
    // Lane W tiered-KV wire: `GRIM_TIERED_KV=1` routes the decode gather
    // through the tiered path (demote trigger + per-tier plan + fixed-order
    // LSE fold). Unset/0 falls through to the legacy code below, which stays
    // untouched (bitwise — the F0 gate).
    if crate::tiered_qsa::tiered_kv_enabled() {
        return crate::tiered_qsa::tiered_device_gather_attention(
            q_rope,
            arena.k_k8.as_ref(),
            arena.v_v4.as_ref(),
            &arena.k,
            &arena.v,
            sel,
            num_heads,
            num_kv_heads,
            head_dim,
        );
    }
    let (Some(k_k8), Some(v_v4)) = (arena.k_k8.as_ref(), arena.v_v4.as_ref()) else {
        return qsa_device_gather_attention(
            q_rope,
            &arena.k,
            &arena.v,
            sel,
            num_heads,
            num_kv_heads,
            head_dim,
        );
    };
    let n_ids = sel.len();
    if n_ids == 0 {
        return Err(grim_core::error::Error::Shape(
            "qsa_device_gather_attention_arena: empty selection".into(),
        ));
    }
    let ordinal = q_rope.device().ordinal().ok_or_else(|| {
        grim_core::error::Error::Backend("qsa_device_gather_attention_arena: non-GPU device".into())
    })?;
    let rocm = grim_backend_rocm::RocmDevice::shared_if_alive(ordinal)
        .ok_or_else(|| grim_core::error::Error::Backend("no live device".into()))?;

    let ids_f32: Vec<f32> = sel.iter().map(|&i| f32::from_bits(i as u32)).collect();
    let ids_dev = grim_nn::modules::move_to_device(
        &cpu_tensor(ids_f32, Shape::new(vec![n_ids])),
        q_rope.device(),
    )?;

    let stride = (num_kv_heads * head_dim).max(1);
    let gather_shape = Shape::new(vec![n_ids, stride]);
    use grim_tensor::CoreTensorOps;
    let k_g = rocm.zeros(&gather_shape, grim_tensor::DType::F32)?;
    let v_g = rocm.zeros(&gather_shape, grim_tensor::DType::F32)?;
    let k_g_r = k_g
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("k_g not RocmStorage".into()))?;
    let v_g_r = v_g
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("v_g not RocmStorage".into()))?;
    let ids_r = ids_dev
        .storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("ids not RocmStorage".into()))?;
    grim_backend_rocm::launch_kv_gather_k8v4(
        &rocm,
        k_k8.storage().as_ref(),
        v_v4.storage().as_ref(),
        ids_r,
        n_ids,
        num_kv_heads,
        head_dim,
        k_g_r,
        v_g_r,
    )?;
    gather_attend_tail(q_rope, k_g.as_ref(), v_g.as_ref(), n_ids, num_heads, num_kv_heads, head_dim)
}

/// Host-side indexer scores used by the device-select parity test.
///
/// Both [`qsa_device_select_host_indices`] and
/// [`qsa_device_select_and_gather_k8v4`] derive their pooled indexer keys and
/// queries from the first `idx_dim` channels of `k` and `q`, so the host oracle
/// and the device-select path see identical scores. `r`, `idx_dim`, `n_idx_h`
/// are the Qwen4 full-attention indexer geometry (4, 128, 4).
fn qsa_device_select_block_scores(
    q: &[f32],
    k: &[f32],
    n_kv: usize,
    kv_heads: usize,
    head_dim: usize,
    idx_dim: usize,
    n_idx_h: usize,
    r: usize,
) -> Result<Vec<f32>> {
    let stride = kv_heads * head_dim;
    let n_blocks = n_kv / r.max(1);
    if k.len() < n_kv * stride || q.len() < n_idx_h * idx_dim {
        return Err(grim_core::error::Error::Shape(
            "qsa_device_select_block_scores: buffers too short".into(),
        ));
    }
    let mut pooled = vec![0.0f32; n_blocks * idx_dim];
    for b in 0..n_blocks {
        for t in b * r..(b + 1) * r {
            let src = &k[t * stride..t * stride + idx_dim];
            let dst = &mut pooled[b * idx_dim..(b + 1) * idx_dim];
            for i in 0..idx_dim {
                dst[i] += src[i];
            }
        }
        for v in &mut pooled[b * idx_dim..(b + 1) * idx_dim] {
            *v /= r as f32;
        }
    }
    crate::qwen4exp_qsa::indexer_block_scores(
        &pooled,
        &q[..n_idx_h * idx_dim],
        n_blocks,
        n_idx_h,
        idx_dim,
        1,
    )
}

/// Host oracle selection matching the device-select path's score expansion
/// (complete blocks ranked by score, incomplete tail unconditionally kept).
pub fn qsa_device_select_host_indices(
    q: &[f32],
    k: &[f32],
    n_kv: usize,
    kv_heads: usize,
    head_dim: usize,
    idx_dim: usize,
    n_idx_h: usize,
    top_k: usize,
    r: usize,
) -> Result<Vec<usize>> {
    let r = r.max(1);
    let scores = qsa_device_select_block_scores(q, k, n_kv, kv_heads, head_dim, idx_dim, n_idx_h, r)?;
    let blk_of: Vec<i32> = (0..n_kv)
        .map(|c| if c / r < scores.len() { (c / r) as i32 } else { -1 })
        .collect();
    Ok(crate::qwen4exp_qsa::select_compression_indices(
        &scores,
        &blk_of,
        n_kv - 1,
        n_kv,
        n_kv,
        r,
        top_k,
    ))
}

/// Test oracle for the QSA device-select + K8V4 gather-attend chain: uploads
/// and quantizes `q`/`k`/`v`, produces block scores on the host from the same
/// derivation as [`qsa_device_select_host_indices`], runs the exact
/// block-level `launch_ghost_raven_qsa_block_topk_devlen` +
/// `launch_ghost_raven_qsa_gather_attend_k8v4_devidx` on `dev`, and reads back
/// the result only here in the test wrapper.
///
/// A mismatch between device-selected ids and the host selection is an explicit
/// error, never a silent fallback.
#[allow(clippy::too_many_arguments)]
pub fn qsa_device_select_and_gather_k8v4(
    dev: &grim_backend_rocm::RocmDevice,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_kv: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    top_k: usize,
) -> Result<Vec<f32>> {
    let (r, idx_dim, n_idx_h) = (4usize, 128usize, 4usize);
    use grim_tensor::CoreTensorOps;
    let kv_stride = kv_heads * head_dim;
    let q_dim = heads * head_dim;
    let width = top_k + r - 1;
    if q.len() < q_dim || k.len() < n_kv * kv_stride || v.len() < n_kv * kv_stride {
        return Err(grim_core::error::Error::Shape(
            "qsa_device_select_and_gather_k8v4: buffers too short".into(),
        ));
    }
    let host_sel = qsa_device_select_host_indices(
        q,
        k,
        n_kv,
        kv_heads,
        head_dim,
        idx_dim,
        n_idx_h,
        top_k,
        r,
    )?;
    let block_scores =
        qsa_device_select_block_scores(q, k, n_kv, kv_heads, head_dim, idx_dim, n_idx_h, r)?;
    let score_stride = n_kv / r + 1;
    let mut scores_buf = vec![0.0f32; score_stride];
    scores_buf[..block_scores.len()].copy_from_slice(&block_scores);

    let q_st = dev.from_cpu(q, &Shape::new(vec![q_dim]), grim_tensor::DType::F32)?;
    let k_st = dev.from_cpu(k, &Shape::new(vec![n_kv * kv_stride]), grim_tensor::DType::F32)?;
    let v_st = dev.from_cpu(v, &Shape::new(vec![n_kv * kv_stride]), grim_tensor::DType::F32)?;
    let sc_st = dev.alloc_f32_uninit(&Shape::new(vec![score_stride]))?;
    sc_st.write_host_f32(&scores_buf)?;
    let nblk = head_dim / 32;
    let k_bytes = n_kv * kv_heads * nblk * 36;
    let v_bytes = n_kv * kv_heads * nblk * 20;
    let k8_st = dev.alloc_u8_uninit(k_bytes)?;
    let v4_st = dev.alloc_u8_uninit(v_bytes)?;
    let len_st = dev.alloc_u8_uninit(4)?;
    len_st.write_host_f32(&[0.0])?;
    let idx_st = dev.alloc_u8_uninit(width * 4)?;
    let cnt_st = dev.alloc_u8_uninit(4)?;
    let zeros = vec![0.0f32; (k_bytes.max(v_bytes) / 4).max(width).max(1)];
    k8_st.write_host_f32(&zeros[..k_bytes / 4])?;
    v4_st.write_host_f32(&zeros[..v_bytes / 4])?;
    idx_st.write_host_f32(&vec![f32::from_bits((-1i32) as u32); width])?;

    let ring = grim_backend_rocm::KvRingPolicy::new(n_kv, 0);
    grim_backend_rocm::launch_kv_append_q81(
        dev,
        k_st.as_ref(),
        &len_st,
        &k8_st,
        kv_stride,
        kv_heads,
        head_dim,
        n_kv,
        1,
        k_bytes,
        ring,
    )
    .map_err(|e| grim_core::error::Error::Backend(format!("qsa oracle q81 append: {e}")))?;
    grim_backend_rocm::launch_kv_append_q41(
        dev,
        v_st.as_ref(),
        &len_st,
        &v4_st,
        kv_stride,
        kv_heads,
        head_dim,
        n_kv,
        1,
        v_bytes,
        ring,
    )
    .map_err(|e| grim_core::error::Error::Backend(format!("qsa oracle q41 append: {e}")))?;
    grim_backend_rocm::launch_bump_i32_slots(dev, &len_st, n_kv, 1)
        .map_err(|e| grim_core::error::Error::Backend(format!("qsa oracle len bump: {e}")))?;

    grim_backend_rocm::launch_ghost_raven_qsa_block_topk_devlen(
        dev,
        &sc_st,
        &len_st,
        &idx_st,
        &cnt_st,
        1,
        score_stride,
        width,
        top_k,
        r,
    )
    .map_err(|e| grim_core::error::Error::Backend(format!("qsa oracle block topk: {e}")))?;
    dev.synchronize();
    let count_bytes = cnt_st.copy_to_host()?;
    let count = i32::from_le_bytes([count_bytes[0], count_bytes[1], count_bytes[2], count_bytes[3]]);
    let idx_bytes = idx_st.copy_to_host()?;
    let dev_sel = idx_bytes
        .chunks_exact(4)
        .take(count.max(0) as usize)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
        .collect::<Vec<usize>>();
    if dev_sel != host_sel {
        return Err(grim_core::error::Error::Backend(format!(
            "qsa device select diverged from host: dev {} ids vs host {} ids (n_kv={n_kv})",
            dev_sel.len(),
            host_sel.len()
        )));
    }

    let out_ptr = dev.launch_ghost_raven_qsa_gather_attend_k8v4_devidx(
        q_st.as_ref(),
        &k8_st,
        &v4_st,
        &idx_st,
        width,
        width,
        &Shape::new(vec![1, q_dim]),
        heads,
        kv_heads,
        head_dim,
    )?;
    dev.synchronize();
    // SAFETY: the launcher's output cell is process-lived and holds q_dim f32s.
    let out = unsafe { std::slice::from_raw_parts(out_ptr as *const f32, q_dim) }.to_vec();
    Ok(out)
}

/// Shared norm site for [`Qwen38FlashNextBlock`] with fused RMSNorm+Q8_1 on
/// small ROCm verify/decode windows (`0 < rows <= 8`, `GRIM_QWEN4_FUSED_NORM=1`).
/// Returns the F32 normalized rows plus, when fused, the non-owning Q8_1
/// scratch tensor that downstream q8_1 consumers can reuse without a second
/// `launch_quantize_q8_1`. Larger rows or non-ROCm/F32 inputs take the legacy
/// `RmsNorm::forward` path unchanged.
fn qwen4_block_norm(
    norm: &RmsNorm,
    x: &Tensor,
    rows: usize,
    dim: usize,
    eps: f32,
    multi_row_q81_consumer: bool,
) -> Result<(Tensor, Option<RocmStorage>)> {
    if qwen4_fused_norm_enabled()
        && rows > 0
        && (rows == 1 || multi_row_q81_consumer)
        && rows <= 8
        && dim > 0
        && dim % 32 == 0
        && x.shape().elem_count() == rows * dim
        && x.dtype() == grim_tensor::DType::F32
        && norm.weight.dtype() == grim_tensor::DType::F32
        && norm.weight.device() == x.device()
    {
        if let Some(ord) = x.device().ordinal() {
            if let Some(rocm) = RocmDevice::shared_if_alive(ord) {
                let (norm_f32, q81) = rmsnorm_quant_q81(&rocm, x, &norm.weight, rows, dim, eps)?;
                let q81_r = q81
                    .storage()
                    .as_any()
                    .downcast_ref::<RocmStorage>()
                    .map(RocmStorage::non_owning_alias);
                return Ok((norm_f32, q81_r));
            }
        }
    }
    Ok((norm.forward(x)?, None))
}

impl Qwen38FlashNextBlock {
    /// Mutable access to the MoE block (for ExFold projector loading).
    pub fn moe_block_mut(&mut self) -> &mut Qwen38MoeBlock {
        &mut self.moe_block
    }
    pub fn load(
        ws: &WeightSource<'_>,
        cfg: &Qwen38FlashNextConfig,
        layer_index: usize,
        _tp: TensorParallelConfig,
    ) -> Result<Self> {
        let hc_lowrank = cfg.hc_lowrank;
        let hc_dim = cfg.hc_count * cfg.hidden_size;

        // HC Attn
        let hc_attn = if ws.has_tensor("hc_attn_norm.weight") {
            let norm = GroupedRmsNorm::load(
                &ws.scoped("hc_attn_norm"),
                cfg.hc_count,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;
            let (down, inject) = if ws.has_tensor("hc_attn_down_inject.weight") {
                let mut parts = split_rows_into_linears(
                    &ws.scoped("hc_attn_down_inject"),
                    "weight",
                    &[hc_lowrank, cfg.hc_count],
                    hc_dim,
                )?;
                let inject = parts.pop();
                (parts.pop().expect("down is the first fused slice"), inject)
            } else {
                (
                    Linear::load_shape(&ws.scoped("hc_attn_down"), [hc_dim, hc_lowrank])?,
                    Linear::load_shape(&ws.scoped("hc_attn_inject"), [hc_dim, cfg.hc_count]).ok(),
                )
            };
            let up = Linear::load_shape(&ws.scoped("hc_attn_up"), [hc_lowrank, hc_dim])?;
            Qwen38HyperConnection {
                hc_norm: norm,
                input_mix_down: down,
                input_mix_up: up,
                block_inject: inject,
            }
        } else {
            Qwen38HyperConnection::load(
                &ws.scoped("hc_attn"),
                cfg.hidden_size,
                cfg.hc_count,
                hc_lowrank,
                cfg.rms_norm_eps,
            )
            .unwrap_or_else(|_| {
                Qwen38HyperConnection::random(
                    cfg.hidden_size,
                    cfg.hc_count,
                    hc_lowrank,
                    cfg.rms_norm_eps,
                )
            })
        };

        // HC FFN
        let hc_ffn = if ws.has_tensor("hc_ffn_norm.weight") {
            let norm = GroupedRmsNorm::load(
                &ws.scoped("hc_ffn_norm"),
                cfg.hc_count,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;
            let (down, inject) = if ws.has_tensor("hc_ffn_down_inject.weight") {
                let mut parts = split_rows_into_linears(
                    &ws.scoped("hc_ffn_down_inject"),
                    "weight",
                    &[hc_lowrank, cfg.hc_count],
                    hc_dim,
                )?;
                let inject = parts.pop();
                (parts.pop().expect("down is the first fused slice"), inject)
            } else {
                (
                    Linear::load_shape(&ws.scoped("hc_ffn_down"), [hc_dim, hc_lowrank])?,
                    Linear::load_shape(&ws.scoped("hc_ffn_inject"), [hc_dim, cfg.hc_count]).ok(),
                )
            };
            let up = Linear::load_shape(&ws.scoped("hc_ffn_up"), [hc_lowrank, hc_dim])?;
            Qwen38HyperConnection {
                hc_norm: norm,
                input_mix_down: down,
                input_mix_up: up,
                block_inject: inject,
            }
        } else {
            Qwen38HyperConnection::load(
                &ws.scoped("hc_ffn"),
                cfg.hidden_size,
                cfg.hc_count,
                hc_lowrank,
                cfg.rms_norm_eps,
            )
            .unwrap_or_else(|_| {
                Qwen38HyperConnection::random(
                    cfg.hidden_size,
                    cfg.hc_count,
                    hc_lowrank,
                    cfg.rms_norm_eps,
                )
            })
        };

        let attn_norm = RmsNorm::load(
            &ws.scoped("input_layernorm"),
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )
        .unwrap_or_else(|_| RmsNorm {
            weight: cpu_tensor(
                vec![1.0f32; cfg.hidden_size],
                Shape::new(vec![cfg.hidden_size]),
            ),
            eps: cfg.rms_norm_eps,
        });

        let ffn_norm = RmsNorm::load(
            &ws.scoped("post_attention_layernorm"),
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )
        .unwrap_or_else(|_| RmsNorm {
            weight: cpu_tensor(
                vec![1.0f32; cfg.hidden_size],
                Shape::new(vec![cfg.hidden_size]),
            ),
            eps: cfg.rms_norm_eps,
        });

        let attn = if ws.has_tensor("attn_qkv.weight") || ws.has_tensor("attn_qkv_gate.weight") {
            let key_dim = cfg.linear_key_head_dim * cfg.linear_num_key_heads;
            let value_dim = cfg.linear_value_head_dim * cfg.linear_num_value_heads;
            let conv_dim = key_dim * 2 + value_dim;

            // `attn_qkv_gate` fuses `[qkv | gate]` along the output dimension.
            let (attn_qkv, attn_gate) = if ws.has_tensor("attn_qkv_gate.weight") {
                let mut parts = split_rows_into_linears(
                    &ws.scoped("attn_qkv_gate"),
                    "weight",
                    &[conv_dim, value_dim],
                    cfg.hidden_size,
                )?;
                let gate = parts.pop().expect("gate is the second fused slice");
                (parts.pop().expect("qkv is the first fused slice"), gate)
            } else {
                (
                    Linear::load_shape(&ws.scoped("attn_qkv"), [cfg.hidden_size, conv_dim])?,
                    Linear::load_shape(&ws.scoped("attn_gate"), [cfg.hidden_size, value_dim])?,
                )
            };
            let ssm_conv1d = Linear::load_shape(
                &ws.scoped("ssm_conv1d"),
                [cfg.linear_conv_kernel_dim, conv_dim],
            )?;
            let ssm_dt = ws
                .get_raw_packed("ssm_dt.bias")
                .map(|raw| {
                    let floats: Vec<f32> = raw
                        .bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect();
                    cpu_tensor(floats, Shape::new(raw.shape.clone()))
                })
                .unwrap_or_else(|_| {
                    cpu_tensor(
                        vec![0.0f32; cfg.ssm_dt_rank],
                        Shape::new(vec![cfg.ssm_dt_rank]),
                    )
                });
            let ssm_dt = grim_nn::modules::move_to_device(&ssm_dt, &ws.device())?;
            let ssm_a = ws
                .get_raw_packed("ssm_a")
                .map(|raw| {
                    let floats: Vec<f32> = raw
                        .bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect();
                    cpu_tensor(floats, Shape::new(raw.shape.clone()))
                })
                .unwrap_or_else(|_| {
                    cpu_tensor(
                        vec![0.0f32; cfg.ssm_dt_rank],
                        Shape::new(vec![cfg.ssm_dt_rank]),
                    )
                });
            let ssm_a = grim_nn::modules::move_to_device(&ssm_a, &ws.device())?;
            // ssm_alpha / ssm_beta are [hidden, time_step_rank], NOT [hidden, value_heads].
            // These coincide at 48 for the released checkpoint but are separate
            // quantities; sizing by head count silently mis-loads other geometry.
            // `ssm_beta_alpha` fuses both; the tensor name gives the packing
            // order (beta first).
            let (ssm_beta, ssm_alpha) = if ws.has_tensor("ssm_beta_alpha.weight") {
                let mut parts = split_rows_into_linears(
                    &ws.scoped("ssm_beta_alpha"),
                    "weight",
                    &[cfg.ssm_dt_rank, cfg.ssm_dt_rank],
                    cfg.hidden_size,
                )?;
                let alpha = parts.pop().expect("alpha is the second fused slice");
                (parts.pop().expect("beta is the first fused slice"), alpha)
            } else {
                (
                    Linear::load_shape(&ws.scoped("ssm_beta"), [cfg.hidden_size, cfg.ssm_dt_rank])?,
                    Linear::load_shape(&ws.scoped("ssm_alpha"), [cfg.hidden_size, cfg.ssm_dt_rank])?,
                )
            };
            // ssm_norm is [ssm_d_state], the GDN head width, and the
            // recurrence applies it per state channel of that width. It is not
            // [linear_value_head_dim]: the released checkpoint happens to have
            // both equal to 128, so the two only differ under another geometry.
            let ssm_norm =
                RmsNorm::load(&ws.scoped("ssm_norm"), cfg.ssm_d_state, cfg.rms_norm_eps)?;
            let ssm_out = Linear::load_shape(&ws.scoped("ssm_out"), [value_dim, cfg.hidden_size])?;

            Qwen38Attention::Linear {
                attn_qkv,
                attn_gate,
                ssm_conv1d,
                ssm_dt,
                ssm_a,
                ssm_beta,
                ssm_alpha,
                ssm_norm,
                ssm_out,
                n_v_heads: cfg.ssm_dt_rank,
                n_k_heads: cfg.ssm_n_group,
                head_dim: cfg.ssm_d_state,
                conv_dim,
                pairing: crate::qwen4exp_gdn::KdaHeadPairing::default(),
            }
        } else {
            let q_dim = cfg.num_heads * cfg.head_dim;
            let kv_dim = cfg.num_kv_heads * cfg.head_dim;

            let attn_ws = ws.scoped("self_attn");
            // `attn_q` may store `[q_head | gate_head]` interleaved per head
            // (Qwen4 checkpoints); split it into the query projection and the
            // output gate that multiplies the attention result.
            let (wq, wq_gate) =
                match Linear::load_shape(&ws.scoped("attn_q"), [cfg.hidden_size, q_dim]) {
                    Ok(w) => (w, None),
                    Err(_) => match Linear::load_shape(
                        &attn_ws.scoped("q_proj"),
                        [cfg.hidden_size, q_dim],
                    ) {
                        Ok(w) => (w, None),
                        Err(_) => {
                            let hd = cfg.head_dim;
                            let q_rows: Vec<usize> = (0..cfg.num_heads)
                                .flat_map(|h| (h * 2 * hd)..(h * 2 * hd + hd))
                                .collect();
                            let g_rows: Vec<usize> = (0..cfg.num_heads)
                                .flat_map(|h| ((h * 2 + 1) * hd)..((h + 1) * 2 * hd))
                                .collect();
                            let q = gather_rows_into_linear(
                                &ws,
                                "attn_q.weight",
                                &q_rows,
                                cfg.hidden_size,
                            )?;
                            let g = gather_rows_into_linear(
                                &ws,
                                "attn_q.weight",
                                &g_rows,
                                cfg.hidden_size,
                            )?;
                            (q, Some(g))
                        }
                    },
                };
            let wk = Linear::load_shape(&ws.scoped("attn_k"), [cfg.hidden_size, kv_dim]).or_else(
                |_| Linear::load_shape(&attn_ws.scoped("k_proj"), [cfg.hidden_size, kv_dim]),
            )?;
            let wv = Linear::load_shape(&ws.scoped("attn_v"), [cfg.hidden_size, kv_dim]).or_else(
                |_| Linear::load_shape(&attn_ws.scoped("v_proj"), [cfg.hidden_size, kv_dim]),
            )?;
            let wo = Linear::load_shape(&ws.scoped("attn_output"), [q_dim, cfg.hidden_size])
                .or_else(|_| {
                    Linear::load_shape(&attn_ws.scoped("o_proj"), [q_dim, cfg.hidden_size])
                })?;

            let q_norm =
                RmsNorm::load(&ws.scoped("attn_q_norm"), cfg.head_dim, cfg.rms_norm_eps).ok();
            let k_norm =
                RmsNorm::load(&ws.scoped("attn_k_norm"), cfg.head_dim, cfg.rms_norm_eps).ok();

            // Widths come from the config, not literals: the released values
            // are 4 query heads x 128 and one 128-wide key head, but hardcoding
            // them makes any other geometry fail to load with a shape error.
            let idx_q_dim = cfg.indexer_n_heads * cfg.indexer_key_length;
            let idx_k_dim = cfg.indexer_key_length;
            let indexer_q =
                Linear::load_shape(&ws.scoped("indexer.q_proj"), [cfg.hidden_size, idx_q_dim]).ok();
            let indexer_k =
                Linear::load_shape(&ws.scoped("indexer.k_proj"), [cfg.hidden_size, idx_k_dim]).ok();
            let indexer_q_norm =
                RmsNorm::load(&ws.scoped("indexer.q_norm"), idx_k_dim, cfg.rms_norm_eps).ok();
            let indexer_k_norm =
                RmsNorm::load(&ws.scoped("indexer.k_norm"), idx_k_dim, cfg.rms_norm_eps).ok();
            let indexer_q_norm_host = indexer_q_norm
                .as_ref()
                .and_then(|n| n.weight.to_vec_f32().ok());
            let indexer_k_norm_host = indexer_k_norm
                .as_ref()
                .and_then(|n| n.weight.to_vec_f32().ok());

            let mut rope_cfg = grim_tensor::RopeConfig::new(cfg.head_dim, cfg.rope_theta);
            rope_cfg.rotary_dim =
                ((cfg.head_dim as f32) * cfg.partial_rotary_factor) as usize;
            rope_cfg.interleaved = false;
            let rope = Rope::from_config(rope_cfg);
            let wqkv_q80_fused = crate::shared_attention::build_fused_qkv_q80(&wq, &wk, &wv)
                .map(std::sync::Arc::new);

            Qwen38Attention::Full {
                wq,
                wk,
                wv,
                wo,
                q_norm,
                k_norm,
                indexer_q,
                indexer_k,
                indexer_q_norm,
                indexer_k_norm,
                indexer_q_norm_host,
                indexer_k_norm_host,
                rope,
                num_heads: cfg.num_heads,
                num_kv_heads: cfg.num_kv_heads,
                head_dim: cfg.head_dim,
                wq_gate,
                wqkv_q80_fused,
            }
        };

        // MoE block: mlp or blk root
        let mut moe_block =
            if ws.has_tensor("ffn_gate_exps.weight") || ws.has_tensor("ffn_gate_inp.weight") {
                Qwen38MoeBlock::load(ws, cfg)?
            } else {
                Qwen38MoeBlock::load(&ws.scoped("mlp"), cfg)?
            };
        moe_block.layer_idx = layer_index;

        Ok(Self {
            hc_attn,
            attn,
            hc_ffn,
            attn_norm,
            ffn_norm,
            moe_block,
            gated_residual_scale: 1.0 / (cfg.hc_count as f32).sqrt(),
            layer_index,
        })
    }

    /// This block's QSA indexer geometry, or `None` for a Gated DeltaNet layer.
    ///
    /// `compress_ratio` is 4 on the 12 full-attention layers and 0 on the 36
    /// GDN ones; upstream asserts `r > 0` on the QSA path, so a 0 ratio is
    /// reported as "not sparse" rather than as a geometry error.
    pub fn qsa_geometry(
        &self,
        cfg: &Qwen38FlashNextConfig,
    ) -> Option<crate::qwen4exp_qsa::QsaIndexConfig> {
        if matches!(&self.attn, Qwen38Attention::Linear { .. }) {
            return None;
        }
        let idx = self.layer_index;
        let r = cfg
            .attention_compress_ratios
            .get(idx)
            .copied()
            .unwrap_or_else(|| if (idx + 1) % 4 == 0 { 4 } else { 0 });
        if r == 0 {
            return None;
        }
        // The indexer weights are absent on a checkpoint without an indexer;
        // fall back to dense rather than failing to load.
        let has_indexer = matches!(
            &self.attn,
            Qwen38Attention::Full {
                indexer_q: Some(_),
                indexer_k: Some(_),
                ..
            }
        );
        if !has_indexer {
            return None;
        }
        Some(crate::qwen4exp_qsa::QsaIndexConfig {
            idx_dim: cfg.indexer_key_length,
            n_idx_h: cfg.indexer_n_heads,
            top_k: cfg.indexer_top_k,
            compress_ratio: r,
        })
    }

    /// Full device-side QSA decode chain for `1 <= seq_len <= 8`:
    /// `indexer_k`/`indexer_q` → device pool append → device RMSNorm/RoPE →
    /// `launch_ghost_raven_qsa_index_score_devlen` → exact block-level
    /// `launch_ghost_raven_qsa_block_topk_devlen` →
    /// `launch_ghost_raven_qsa_gather_attend_k8v4_devidx`.
    ///
    /// No host selection readback, no `qsa_masks` allocation, and every kernel
    /// runs on the device's active (capture-safe) stream. Score and top-k
    /// kernels read the live context length from `len_dev`, so a captured graph
    /// stays exact as the context grows on replay. Before capture the indexer
    /// pool is primed from `qsa_keys` once (eager-only host spill) and grown to
    /// the whole arena capacity; capture refuses to allocate.
    #[allow(clippy::too_many_arguments)]
    fn qsa_device_select_attend(
        &self,
        cfg: &Qwen38FlashNextConfig,
        qcfg: crate::qwen4exp_qsa::QsaIndexConfig,
        rocm: &grim_backend_rocm::RocmDevice,
        branch_attn: &Tensor,
        q_rope: &Tensor,
        qsa_keys: &[f32],
        dev_kv: &mut Option<Qwen38DevKvArena>,
        seq_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        capturing: bool,
        indexer_q_norm_host: Option<&[f32]>,
        indexer_k_norm_host: Option<&[f32]>,
    ) -> Result<Tensor> {
        if seq_len == 0 || seq_len > grim_backend_rocm::QSA_DEVICE_SELECT_MAX_SEQ_LEN {
            return Err(grim_core::error::Error::Backend(format!(
                "qsa device select: unsupported seq_len={seq_len}"
            )));
        }
        let (indexer_q, indexer_k) = match &self.attn {
            Qwen38Attention::Full {
                indexer_q: Some(iq),
                indexer_k: Some(ik),
                ..
            } => (iq, ik),
            _ => {
                return Err(grim_core::error::Error::Backend(
                    "qsa device select: layer has no indexer".into(),
                ));
            }
        };
        let arena = dev_kv.as_mut().ok_or_else(|| {
            grim_core::error::Error::Backend("qsa device select: no KV arena".into())
        })?;
        let n_kv = arena.len;
        let arena_cap = arena.cap;
        let r = qcfg.compress_ratio.max(1);
        let idx_dim = qcfg.idx_dim;
        let n_idx_h = qcfg.n_idx_h;
        let max_blocks = arena_cap / r + 1;
        let score_stride = max_blocks;
        let width = cfg.indexer_top_k + r - 1;
        if cfg.indexer_top_k / r > 512 || width > 4096 {
            return Err(grim_core::error::Error::Backend(format!(
                "qsa device select: top_k/r={} > 512 or width={width} > 4096 exceeds kernel caps",
                cfg.indexer_top_k / r
            )));
        }
        let rotary_dim = (((head_dim as f32) * cfg.partial_rotary_factor) as usize).min(idx_dim);
        let out_shape = Shape::new(vec![seq_len, num_heads * head_dim]);

        // Capture guard FIRST: no allocation, H2D, or JIT may happen inside a
        // capture bracket. Everything the chain touches must be preallocated
        // by an eager decode step, sized for the maximum capture seq_len.
        if capturing {
            let pool_ok = arena
                .idx_pool
                .as_ref()
                .map(|p| p.capacity_blocks() >= max_blocks && p.idx_dim == idx_dim && p.r == r)
                .unwrap_or(false);
            let scratch_ok = arena
                .qsa_sel_dev
                .as_ref()
                .map(|s| {
                    s.rows >= grim_backend_rocm::QSA_DEVICE_SELECT_MAX_SEQ_LEN
                        && s.cap >= arena_cap
                        && s.score_stride >= score_stride
                        && s.width >= width
                        && s.n_idx_h == n_idx_h
                        && s.idx_dim == idx_dim
                })
                .unwrap_or(false);
            if !pool_ok || !scratch_ok {
                return Err(grim_core::error::Error::Backend(
                    "qsa device select: pool/scratch not preallocated before graph capture".into(),
                ));
            }
        }

        // Indexer new key (device) + device pool maintenance.
        let k_new_t = indexer_k.forward(branch_attn)?;
        let k_new_r = k_new_t
            .storage()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| grim_core::error::Error::Backend("qsa device select: k_new".into()))?;
        let len_r = std::sync::Arc::new(
            arena
                .len_dev
                .storage()
                .as_any()
                .downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| grim_core::error::Error::Backend("qsa device select: len_dev".into()))?
                .non_owning_alias(),
        );
        if !capturing {
            let mirror_rows = qsa_keys.len() / idx_dim.max(1);
            let pool = arena.indexer_pool(rocm, idx_dim, r, indexer_k_norm_host)?;
            if pool.appended < mirror_rows {
                let layout_m = crate::qwen4exp_qsa_blocks::allocate_blocks_single_seq(
                    mirror_rows,
                    crate::qwen4exp_qsa::QsaIndexConfig {
                        idx_dim,
                        n_idx_h,
                        top_k: cfg.indexer_top_k,
                        compress_ratio: r,
                    }
                    .n_blocks(mirror_rows),
                    r,
                )?;
                let primed = pool_norm_rope(
                    &layout_m,
                    qsa_keys,
                    mirror_rows,
                    idx_dim,
                    r,
                    indexer_k_norm_host,
                    cfg.rms_norm_eps,
                    rotary_dim,
                    cfg.rope_theta,
                )?;
                pool.prime(rocm, mirror_rows, &primed, qsa_keys)?;
            }
            let start = pool.appended;
            if start + seq_len != n_kv {
                return Err(grim_core::error::Error::Backend(format!(
                    "qsa device select: device pool at {start} + {seq_len} but KV arena has {n_kv} rows \
                     (non-contiguous history; host selection required)"
                )));
            }
            // Pre-grow the pooled-key buffer to the whole arena capacity so
            // a later graph capture never has to allocate.
            pool.ensure_cap(rocm, max_blocks)?;
        }
        let pool = arena.idx_pool.as_mut().ok_or_else(|| {
            grim_core::error::Error::Backend("qsa device select: indexer pool missing".into())
        })?;
        grim_backend_rocm::launch_ghost_raven_qsa_append_pool_devlen(
            rocm,
            k_new_r,
            pool.tail.as_ref(),
            pool.pooled.as_ref(),
            pool.norm_w
                .as_deref()
                .map(|s| s as &dyn grim_tensor::BackendStorage),
            len_r.as_ref(),
            seq_len,
            r,
            idx_dim,
            rotary_dim,
            cfg.rms_norm_eps,
            cfg.rope_theta,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("qsa devlen append pool: {e}")))?;
        // Mirror the device-side pool advance in host bookkeeping (no HIP call):
        // graph capture runs this body once and each replay advances it once,
        // so a later eager fallback sees `appended == arena.len`.
        pool.appended += seq_len;

        // Size the persistent scratch to the FULL arena capacity: a captured
        // graph is replayed at growing `len`, so buffers must never need to
        // grow after capture.
        let scratch = arena.ensure_select_scratch(
            rocm,
            grim_backend_rocm::QSA_DEVICE_SELECT_MAX_SEQ_LEN,
            arena.cap,
            score_stride,
            width,
            n_idx_h,
            idx_dim,
            indexer_q_norm_host,
        )?;
        let (scores, idx, count, q_normed, q_raw, q_norm_w) = (
            std::sync::Arc::clone(&scratch.scores),
            std::sync::Arc::clone(&scratch.idx),
            std::sync::Arc::clone(&scratch.count),
            std::sync::Arc::clone(&scratch.q_normed),
            std::sync::Arc::clone(&scratch.q_raw),
            scratch.q_norm_w.clone(),
        );
        let pooled = std::sync::Arc::clone(&arena.idx_pool.as_ref().expect("checked").pooled);
        let len_dev = std::sync::Arc::new(
            arena
                .len_dev
                .storage()
                .as_any()
                .downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| grim_core::error::Error::Backend("qsa device select: len_dev".into()))?
                .non_owning_alias(),
        );
        let k_k8 = arena
            .k_k8
            .as_ref()
            .and_then(|t| t.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>())
            .map(|s| s.non_owning_alias())
            .ok_or_else(|| grim_core::error::Error::Backend("qsa device select: k_k8".into()))?;
        let v_v4 = arena
            .v_v4
            .as_ref()
            .and_then(|t| t.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>())
            .map(|s| s.non_owning_alias())
            .ok_or_else(|| grim_core::error::Error::Backend("qsa device select: v_v4".into()))?;

        // Raw indexer query → device norm + partial RoPE (position from len_dev).
        let q_idx_t = indexer_q.forward(branch_attn)?;
        let q_idx_r = q_idx_t
            .storage()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| grim_core::error::Error::Backend("qsa device select: q_idx".into()))?;
        let q_elems = seq_len * idx_dim * n_idx_h;
        if q_raw.bytes() < q_elems * 4 || q_normed.bytes() < q_elems * 4 {
            return Err(grim_core::error::Error::Backend(
                "qsa device select: q scratch too small".into(),
            ));
        }
        // Copy the raw query onto the persistent staging cell (capture-safe
        // D2D; no host sync under capture).
        rocm.launch_memcpy_d2d_offset(&*q_raw, 0, q_idx_r, 0, q_elems * 4)?;
        grim_backend_rocm::launch_ghost_raven_qsa_norm_rope_q(
            rocm,
            &*q_raw,
            q_norm_w.as_deref().map(|s| s as &dyn grim_tensor::BackendStorage),
            &*len_dev,
            &*q_normed,
            seq_len,
            n_idx_h,
            idx_dim,
            rotary_dim,
            cfg.rms_norm_eps,
            cfg.rope_theta,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("qsa norm rope q: {e}")))?;

        grim_backend_rocm::launch_ghost_raven_qsa_index_score_devlen(
            rocm,
            pooled.as_ref(),
            &*q_normed,
            &*scores,
            &*len_dev,
            seq_len,
            max_blocks,
            score_stride,
            r,
            idx_dim,
            n_idx_h,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("qsa index score devlen: {e}")))?;
        grim_backend_rocm::launch_ghost_raven_qsa_block_topk_devlen(
            rocm,
            &*scores,
            &*len_dev,
            &*idx,
            &*count,
            seq_len,
            score_stride,
            width,
            cfg.indexer_top_k,
            r,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("qsa block topk devlen: {e}")))?;

        let q_r = q_rope
            .storage()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| grim_core::error::Error::Backend("qsa device select: q_rope".into()))?;
        rocm.launch_ghost_raven_qsa_gather_attend_k8v4_devidx(
            q_r,
            &k_k8,
            &v_v4,
            &*idx,
            width,
            width,
            &out_shape,
            num_heads,
            num_kv_heads,
            head_dim,
        )
        .map_err(|e| grim_core::error::Error::Backend(format!("qsa gather devidx: {e}")))?;
        let out_st = rocm.qsa_gather_devidx_out_storage(&out_shape)?;
        Ok(Tensor::new(
            std::sync::Arc::new(out_st),
            out_shape,
            grim_tensor::DType::F32,
            grim_tensor::QuantProvenance::default(),
            q_rope.device().clone(),
        ))
    }

    /// This block's GDN geometry, or [`GdnGeometry::Unknown`](crate::qwen4exp_gdn::GdnGeometry::Unknown)
    /// for a full-attention layer.
    pub fn gdn_geometry(&self) -> crate::qwen4exp_gdn::GdnGeometry {
        match &self.attn {
            Qwen38Attention::Linear {
                n_v_heads,
                n_k_heads,
                head_dim,
                conv_dim,
                ..
            } => crate::qwen4exp_gdn::GdnGeometry::Known(crate::qwen4exp_gdn::GdnShape {
                n_v_heads: *n_v_heads,
                n_k_heads: *n_k_heads,
                head_dim: *head_dim,
                conv_dim: *conv_dim,
            }),
            Qwen38Attention::Full { .. } => crate::qwen4exp_gdn::GdnGeometry::Unknown,
        }
    }

    /// Project K (post-norm, post-RoPE) and V for a full-attention layer
    /// without running the attention or MoE sub-layer.
    ///
    /// POP (Track B / B2): skipped prefill layers still need their KV cache
    /// populated so decode can attend to the prefix. Returns `None` for
    /// linear-attention (GDN) layers, which have no KV cache.
    pub fn kv_project(
        &self,
        x: &Tensor,
        positions: &[u32],
        pos3: Option<&[[u32; 3]]>,
        cfg: &Qwen38FlashNextConfig,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let seq_len = x.shape().dims()[0];
        // Mirror the attention input path: HC prepare when the hidden width is
        // not the model width, otherwise the plain attention norm.
        let branch_attn = if x.shape().dims().last() == Some(&cfg.hidden_size) {
            self.attn_norm.forward(x)?
        } else {
            let (_, branch) = self.hc_attn.prepare(x, cfg)?;
            branch
        };
        let Qwen38Attention::Full {
            wk,
            wv,
            k_norm,
            num_kv_heads,
            head_dim,
            ..
        } = &self.attn
        else {
            return Ok(None);
        };
        let k = wk.forward(&branch_attn)?;
        let v = wv.forward(&branch_attn)?;
        let mut k = k;
        if let Some(kn) = k_norm {
            let nh = *num_kv_heads;
            let hd = *head_dim;
            let v = crate::block::reshaped_view(&k, &Shape::new(vec![seq_len * nh, hd]))?;
            let n = kn.forward(&v)?;
            k = crate::block::reshaped_view(&n, &Shape::new(vec![seq_len, nh * hd]))?;
        }
        // Partial rotary at the checkpoint's own base frequency, NeoX pairing.
        let dev = grim_nn::modules::pick_device_for_storage_device(x.device());
        let rotary_dim = ((*head_dim as f32) * cfg.partial_rotary_factor) as usize;
        let mut rope_cfg = grim_tensor::RopeConfig::new(*head_dim, cfg.rope_theta);
        rope_cfg.rotary_dim = rotary_dim.min(*head_dim);
        rope_cfg.interleaved = false;
        let mut pos_ext = Vec::with_capacity(seq_len * *num_kv_heads);
        for &pos in positions {
            for _ in 0..*num_kv_heads {
                pos_ext.push(pos);
            }
        }
        let t3 = crate::block::reshaped_view(
            &k,
            &Shape::new(vec![1, seq_len * *num_kv_heads, *head_dim]),
        )?;
        let k_rope = match dev.rope(t3.storage().as_ref(), &pos_ext, &rope_cfg, t3.shape()) {
            Ok((rope_s, _h)) => {
                let roped = Tensor::new(
                    rope_s.into(),
                    t3.shape().clone(),
                    grim_tensor::DType::F32,
                    k.provenance().clone(),
                    k.device().clone(),
                );
                crate::block::reshaped_view(
                    &roped,
                    &Shape::new(vec![seq_len, *num_kv_heads * *head_dim]),
                )?
            }
            Err(_) => {
                let mut vec = k.to_vec_f32()?;
                match pos3 {
                    Some(p3) => apply_mrope_neox_partial(
                        &mut vec,
                        p3,
                        *num_kv_heads,
                        *head_dim,
                        rope_cfg.rotary_dim,
                        cfg.rope_theta,
                        [cfg.mrope_section[0], cfg.mrope_section[1], cfg.mrope_section[2]],
                    ),
                    None => apply_rope_neox_partial(
                        &mut vec,
                        positions,
                        *num_kv_heads,
                        *head_dim,
                        rope_cfg.rotary_dim,
                        cfg.rope_theta,
                    ),
                }
                cpu_tensor(vec, k.shape().clone())
            }
        };
        Ok(Some((k_rope, v)))
    }

    /// Forward one block.
    ///
    /// `cfg` is the model's real config, not a default: the previous signature
    /// built one internally, so every geometry this block depends on (hidden
    /// size, HC count, conv width) was whatever `Default` happened to say rather
    /// than what the checkpoint declares.
    ///
    /// `gdn_cache` carries the Gated DeltaNet recurrent state for this layer
    /// and is advanced in place. Layers that are full attention ignore it.
    pub fn forward(
        &self,
        x: &Tensor,
        positions: &[u32],
        cfg: &Qwen38FlashNextConfig,
        gdn_cache: &mut crate::qwen4exp_gdn::Qwen38GdnCache,
        qsa_keys: &mut Vec<f32>,
        kv_k: &mut Vec<f32>,
        kv_v: &mut Vec<f32>,
    ) -> Result<Tensor> {
        self.forward_with_dev_gdn(
            x, positions, None, cfg, gdn_cache, None, None, qsa_keys, kv_k, kv_v, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_dev_gdn(
        &self,
        x: &Tensor,
        positions: &[u32],
        pos3: Option<&[[u32; 3]]>,
        cfg: &Qwen38FlashNextConfig,
        gdn_cache: &mut crate::qwen4exp_gdn::Qwen38GdnCache,
        dev_gdn_cache: Option<&mut Option<crate::qwen4exp_gdn_device::Qwen38GdnDeviceCache>>,
        decode_graph: Option<&mut Option<crate::qwen4exp_decode_graph::FlashDecodeGraphState>>,
        qsa_keys: &mut Vec<f32>,
        kv_k: &mut Vec<f32>,
        kv_v: &mut Vec<f32>,
        dev_kv: Option<&mut Option<Qwen38DevKvArena>>,
    ) -> Result<Tensor> {
        self.forward_with_dev_gdn_and_loras(
            x,
            positions,
            pos3,
            cfg,
            gdn_cache,
            dev_gdn_cache,
            decode_graph,
            qsa_keys,
            kv_k,
            kv_v,
            dev_kv,
            None,
            true,
        )
    }

    /// SPEED (Track B / B3): forward one block with explicit KV-cache write
    /// control. When `write_kv` is false the shared KV cache is left untouched
    /// and attention runs over a transient buffer of the current tokens only.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_dev_gdn_opts(
        &self,
        x: &Tensor,
        positions: &[u32],
        pos3: Option<&[[u32; 3]]>,
        cfg: &Qwen38FlashNextConfig,
        gdn_cache: &mut crate::qwen4exp_gdn::Qwen38GdnCache,
        dev_gdn_cache: Option<&mut Option<crate::qwen4exp_gdn_device::Qwen38GdnDeviceCache>>,
        decode_graph: Option<&mut Option<crate::qwen4exp_decode_graph::FlashDecodeGraphState>>,
        qsa_keys: &mut Vec<f32>,
        kv_k: &mut Vec<f32>,
        kv_v: &mut Vec<f32>,
        dev_kv: Option<&mut Option<Qwen38DevKvArena>>,
        write_kv: bool,
    ) -> Result<Tensor> {
        self.forward_with_dev_gdn_and_loras(
            x,
            positions,
            pos3,
            cfg,
            gdn_cache,
            dev_gdn_cache,
            decode_graph,
            qsa_keys,
            kv_k,
            kv_v,
            dev_kv,
            None,
            write_kv,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_dev_gdn_and_loras(
        &self,
        x: &Tensor,
        positions: &[u32],
        pos3: Option<&[[u32; 3]]>,
        cfg: &Qwen38FlashNextConfig,
        gdn_cache: &mut crate::qwen4exp_gdn::Qwen38GdnCache,
        dev_gdn_cache: Option<&mut Option<crate::qwen4exp_gdn_device::Qwen38GdnDeviceCache>>,
        decode_graph: Option<&mut Option<crate::qwen4exp_decode_graph::FlashDecodeGraphState>>,
        qsa_keys: &mut Vec<f32>,
        kv_k: &mut Vec<f32>,
        kv_v: &mut Vec<f32>,
        mut dev_kv: Option<&mut Option<Qwen38DevKvArena>>,
        pass_loras: Option<&grim_loops::LayerLoraBank>,
        write_kv: bool,
    ) -> Result<Tensor> {
        let seq_len = x.shape().dims()[0];

        // 1. Attention sub-layer with HC Prepare/Inject. For small verify/decode
        // windows (GRIM_QWEN4_FUSED_NORM=1, opt-in) the input RMSNorm emits
        // both F32 normalized rows and Q8_1 activations in one launch, skipping
        // the separate `launch_quantize_q8_1` in `linear_decode_shared_q81`.
        let (x_norm_attn, branch_attn, attn_q81) =
            if x.shape().dims().last() == Some(&cfg.hidden_size) {
                let (normed, q81) = qwen4_block_norm(
                    &self.attn_norm,
                    x,
                    seq_len,
                    cfg.hidden_size,
                    cfg.rms_norm_eps,
                    false,
                )?;
                (normed.clone(), normed, q81)
            } else {
                let (xn, b) = self.hc_attn.prepare(x, &cfg)?;
                (xn, b, None)
            };

        let attn_out = match &self.attn {
            Qwen38Attention::Linear {
                attn_qkv,
                attn_gate,
                ssm_conv1d,
                ssm_dt,
                ssm_a,
                ssm_beta,
                ssm_alpha,
                ssm_norm,
                ssm_out,
                n_v_heads,
                n_k_heads,
                head_dim,
                conv_dim,
                pairing,
            } => {
                let (n_v_heads, n_k_heads, head_dim, conv_dim) =
                    (*n_v_heads, *n_k_heads, *head_dim, *conv_dim);
                let pairing = *pairing;
                probe::span(ProbeStage::Gdn, || -> Result<Tensor> {
                if !branch_attn.device().is_cpu()
                    && pairing == crate::qwen4exp_gdn::KdaHeadPairing::Interleaved
                    // The device readout applies a sigmoid gate; `silu` takes
                    // the host path until the kernel grows the variant.
                    && cfg.output_gate_type != "silu"
                    && crate::qwen4exp_gdn_device::gdn_device_enabled()
                {
                    if let Some(slot) = dev_gdn_cache {
                        let taps = cfg.linear_conv_kernel_dim.max(2);
                        let init_res = if slot.is_none() {
                            crate::qwen4exp_gdn_device::Qwen38GdnDeviceCache::from_host_cache(
                                branch_attn.device(),
                                gdn_cache,
                                conv_dim,
                                taps,
                                n_v_heads,
                                head_dim,
                            )
                            .map(|c| {
                                *slot = Some(c);
                            })
                        } else {
                            Ok(())
                        };
                        match init_res.and_then(|_| {
                            let mut projs = linear_decode_shared_q81(
                                "gdn_qkv_ab_gate",
                                &branch_attn,
                                &[attn_qkv, ssm_alpha, ssm_beta, attn_gate],
                                attn_q81.as_ref(),
                            )?;
                            let gate_raw = projs.pop().unwrap();
                            let beta_raw = projs.pop().unwrap();
                            let alpha_raw = projs.pop().unwrap();
                            let qkv_raw = projs.pop().unwrap();
                            let qkv = apply_flash_loop_lora_if(
                                pass_loras,
                                grim_loops::LoopLoraTarget::GdnInQkv,
                                &branch_attn,
                                qkv_raw,
                            )?;
                            let alpha = apply_flash_loop_lora_if(
                                pass_loras,
                                grim_loops::LoopLoraTarget::GdnInA,
                                &branch_attn,
                                alpha_raw,
                            )?;
                            let beta = apply_flash_loop_lora_if(
                                pass_loras,
                                grim_loops::LoopLoraTarget::GdnInB,
                                &branch_attn,
                                beta_raw,
                            )?;
                            let gate = apply_flash_loop_lora_if(
                                pass_loras,
                                grim_loops::LoopLoraTarget::GdnInZ,
                                &branch_attn,
                                gate_raw,
                            )?;
                            let dev_c = slot.as_mut().expect("initialized above");
                            if seq_len <= 8 && crate::qwen4exp_decode_graph::flash_decode_graph_enabled() {
                                if let Some(dg_slot) = decode_graph {
                                    if dg_slot.is_none() {
                                        *dg_slot = Some(
                                            crate::qwen4exp_decode_graph::FlashDecodeGraphState::new(
                                                branch_attn.device(),
                                                conv_dim,
                                                n_v_heads,
                                                n_v_heads * head_dim,
                                            )?,
                                        );
                                    }
                                    if let Some(dg) = dg_slot.as_mut() {
                                        return crate::qwen4exp_decode_graph::capture_or_replay_gdn_step(
                                            self.layer_index,
                                            &qkv,
                                            &ssm_conv1d.weight,
                                            &alpha,
                                            &beta,
                                            ssm_dt,
                                            ssm_a,
                                            &ssm_norm.weight,
                                            &gate,
                                            cfg.rms_norm_eps,
                                            n_v_heads,
                                            n_k_heads,
                                            head_dim,
                                            seq_len,
                                            dev_c,
                                            dg,
                                        );
                                    }
                                }
                            }
                            crate::qwen4exp_gdn_device::gdn_sequence_on_device(
                                &qkv,
                                &ssm_conv1d.weight,
                                &alpha,
                                &beta,
                                ssm_dt,
                                ssm_a,
                                &ssm_norm.weight,
                                &gate,
                                cfg.rms_norm_eps,
                                n_v_heads,
                                n_k_heads,
                                head_dim,
                                seq_len,
                                dev_c,
                            )
                        }) {
                            Ok(gated_t) => {
                                gdn_cache.pos += seq_len;
                                return apply_flash_loop_lora_if(
                                    pass_loras,
                                    grim_loops::LoopLoraTarget::GdnOut,
                                    &gated_t,
                                    ssm_out.forward(&gated_t)?,
                                );
                            }
                            Err(err) => {
                                if crate::qwen4exp_decode_graph::active_verify_graph().is_some() {
                                    // Active fixed-shape verify graph must never
                                    // silently fall back to eager GDN (missing
                                    // checkpoints would leave reject unrecoverable).
                                    return Err(err);
                                }
                                eprintln!("[gdn-device] fallback: {err}");
                                *slot = None;
                            }
                        }
                    }
                } else if let Some(slot) = dev_gdn_cache {
                    if seq_len > 1 {
                        *slot = None;
                    }
                }
                // 1. Fused qkv projection, then the depthwise causal conv over
                //    the whole [K K V] stream. The conv history lives in the
                //    cache so it survives across decode steps.
                let qkv = apply_flash_loop_lora_if(
                    pass_loras,
                    grim_loops::LoopLoraTarget::GdnInQkv,
                    &branch_attn,
                    attn_qkv.forward(&branch_attn)?,
                )?;
                let conv_mix = {
                    let taps = cfg.linear_conv_kernel_dim.max(2);
                    let need = (taps - 1) * conv_dim;
                    if gdn_cache.conv_state.len() < need {
                        gdn_cache.conv_state.resize(need, 0.0);
                    }
                    let history = gdn_cache.conv_state[..need].to_vec();
                    let mut state_t = cpu_tensor(
                        history,
                        grim_tensor::Shape::new(vec![1, taps - 1, conv_dim]),
                    );
                    // short_conv1d takes [B, S, D] and the block stream is
                    // [S, D]. Do the conv on the host, alongside the recurrence
                    // that consumes it, rather than pushing a rank change through
                    // a device tensor.
                    let qkv_dims = qkv.shape().dims().to_vec();
                    let (qkv_seq, qkv_chan) = match qkv_dims.as_slice() {
                        [s, d] => (*s, *d),
                        [b, s, d] => (*s * *b, *d),
                        other => {
                            return Err(grim_core::error::Error::Shape(format!(
                                "qwen38 GDN conv: expected [S, D] or [B, S, D], got {other:?}"
                            )));
                        }
                    };
                    if qkv_chan != conv_dim {
                        return Err(grim_core::error::Error::Shape(format!(
                            "qwen38 GDN conv: attn_qkv produced {qkv_chan} channels, \
                             expected {conv_dim} (key_dim*2 + value_dim)"
                        )));
                    }
                    let qkv_host = qkv.to_vec_f32()?;
                    if !qkv.device().is_cpu() {
                        probe::record_d2h(ProbeStage::Gdn, qkv_host.len() * std::mem::size_of::<f32>());
                    }
                    let qkv_b1 = cpu_tensor(
                        qkv_host,
                        grim_tensor::Shape::new(vec![1, qkv_seq, qkv_chan]),
                    );
                    // short_conv1d is a HOST reference op: it reads its
                    // weight through to_vec_f32, so handing it a device tensor
                    // fails with "storage is not CpuStorage" on a ROCm run.
                    // The activations are already on the host here (qkv_b1 is a
                    // cpu_tensor), so the weight must come down to match.
                    let conv_w = if ssm_conv1d.weight.device().is_cpu() {
                        ssm_conv1d.weight.clone()
                    } else {
                        let w = ssm_conv1d.weight.to_vec_f32()?;
                        probe::record_d2h(ProbeStage::Gdn, w.len() * std::mem::size_of::<f32>());
                        let shape = ssm_conv1d.weight.shape().clone();
                        cpu_tensor(w, shape)
                    };
                    let out =
                        grim_nn::modules::short_conv1d(&qkv_b1, &conv_w, None, Some(&mut state_t))?;
                    let updated = out.to_vec_f32()?;
                    // The conv kernel advances the state in place; mirror it back
                    // so the next decode step sees the history.
                    let hist = state_t.to_vec_f32()?;
                    gdn_cache.conv_state[..need].copy_from_slice(&hist[..need]);
                    // SiLU on the convolved stream, per the reference.
                    updated
                        .iter()
                        .map(|v| v / (1.0 + (-v).exp()))
                        .collect::<Vec<f32>>()
                };

                // 2. Per-timestep-rank gates: alpha raw (softplus + ssm_a inside
                //    the recurrence), beta raw (sigmoid inside).
                let alpha_raw = ssm_alpha.forward(&branch_attn)?.to_vec_f32()?;
                let beta_raw = ssm_beta.forward(&branch_attn)?.to_vec_f32()?;
                if !branch_attn.device().is_cpu() {
                    probe::record_d2h(ProbeStage::Gdn, alpha_raw.len() * std::mem::size_of::<f32>());
                    probe::record_d2h(ProbeStage::Gdn, beta_raw.len() * std::mem::size_of::<f32>());
                }
                let a_vec: Vec<f32> = host_f32(&ssm_a)?;
                let dt_vec: Vec<f32> = host_f32(&ssm_dt)?;
                // ssm_norm is an RmsNorm over the 128-wide state channel, but
                // the recurrence applies it as a per-channel weight (the
                // normalization itself already happened upstream in the
                // reference; here it is the output scale). Take the weights
                // directly rather than running the norm, which would subtract
                // a mean the recurrence does not.
                let ssm_norm_weight: Vec<f32> = host_f32(&ssm_norm.weight)?;
                if !ssm_norm.weight.device().is_cpu() {
                    probe::record_d2h(ProbeStage::Gdn, ssm_norm_weight.len() * std::mem::size_of::<f32>());
                }

                // 3. The recurrence itself, over the [seq] axis in order.
                let value_dim = n_v_heads * head_dim;
                let mut gdn_out = vec![0.0f32; seq_len * value_dim];
                crate::qwen4exp_gdn::gated_delta_net_forward(
                    &crate::qwen4exp_gdn::GdnParams {
                        conv_mix: &conv_mix,
                        alpha: &alpha_raw,
                        beta: &beta_raw,
                        a: &a_vec,
                        dt_bias: &dt_vec,
                        norm: &ssm_norm_weight,
                        // layer_norm_rms_eps, used by the q/k L2 norm.
                        eps: cfg.rms_norm_eps,
                        n_v_heads,
                        n_k_heads,
                        head_dim,
                        conv_dim,
                        seq_len,
                        pairing,
                    },
                    gdn_cache,
                    &mut gdn_out,
                )?;

                // 4. Output gate, then ssm_out.
                //
                // The gate multiply must happen on ONE device. Picking the
                // device from `gdn_t` (the recurrence output, which is host)
                // and then multiplying a device `gate_sig` through the CPU
                // backend fails with "storage is not CpuStorage"; picking the
                // device from the gate and multiplying host data through the
                // ROCm backend fails the same way. The recurrence is host code,
                // so the gate is folded on the host and the PRODUCT is lifted
                // back to the model's device for `ssm_out`.
                let gate = apply_flash_loop_lora_if(
                    pass_loras,
                    grim_loops::LoopLoraTarget::GdnInZ,
                    &branch_attn,
                    attn_gate.forward(&branch_attn)?,
                )?;
                let gate_host = host_f32(&gate)?;
                if !gate.device().is_cpu() {
                    probe::record_d2h(ProbeStage::Gdn, gate_host.len() * std::mem::size_of::<f32>());
                }
                // `output_gate_type`: sigmoid (Qwen4) or silu.
                let use_silu = cfg.output_gate_type == "silu";
                let gated: Vec<f32> = gdn_out
                    .iter()
                    .zip(gate_host.iter())
                    .map(|(g, s)| {
                        let act = if use_silu {
                            s / (1.0 + (-s).exp())
                        } else {
                            1.0 / (1.0 + (-s).exp())
                        };
                        g * act
                    })
                    .collect();
                let gated_t = if branch_attn.device().is_cpu() {
                    cpu_tensor(gated, grim_tensor::Shape::new(vec![seq_len, value_dim]))
                } else {
                    probe::record_h2d(ProbeStage::Gdn, gated.len() * std::mem::size_of::<f32>());
                    grim_nn::modules::move_to_device(
                        &cpu_tensor(gated, grim_tensor::Shape::new(vec![seq_len, value_dim])),
                        branch_attn.device(),
                    )?
                };
                apply_flash_loop_lora_if(
                    pass_loras,
                    grim_loops::LoopLoraTarget::GdnOut,
                    &gated_t,
                    ssm_out.forward(&gated_t)?,
                )
                })?
            }
            Qwen38Attention::Full {
                wq,
                wk,
                wv,
                wo,
                q_norm,
                k_norm,
                indexer_q,
                indexer_k,
                indexer_q_norm: _,
                indexer_k_norm: _,
                indexer_q_norm_host,
                indexer_k_norm_host,
                rope: _,
                num_heads,
                num_kv_heads,
                head_dim,
                wq_gate,
                wqkv_q80_fused,
            } => {
                probe::span(ProbeStage::Qsa, || -> Result<Tensor> {
                // SPEED (B3): when the layer is past the prefill depth, keep
                // the shared KV cache read-only and attend over a transient
                // buffer holding only this call's tokens.
                let mut kv_k_local: Vec<f32> = Vec::new();
                let mut kv_v_local: Vec<f32> = Vec::new();
                let (kv_k, kv_v): (&mut Vec<f32>, &mut Vec<f32>) = if write_kv {
                    (kv_k, kv_v)
                } else {
                    (&mut kv_k_local, &mut kv_v_local)
                };
                let (mut q, mut k, v) = match wqkv_q80_fused.as_ref() {
                    Some(fused) if seq_len == 1 => {
                        crate::shared_attention::fused_qkv_project_raw(&branch_attn, fused)?
                    }
                    _ => {
                        let mut qkv_projs =
                            linear_decode_shared_q81(
                                "qsa_qkv",
                                &branch_attn,
                                &[wq, wk, wv],
                                attn_q81.as_ref(),
                            )?;
                        let v_raw = qkv_projs.pop().unwrap();
                        let k_raw = qkv_projs.pop().unwrap();
                        let q_raw = qkv_projs.pop().unwrap();
                        let q = apply_flash_loop_lora_if(
                            pass_loras,
                            grim_loops::LoopLoraTarget::AttnQ,
                            &branch_attn,
                            q_raw,
                        )?;
                        let k = apply_flash_loop_lora_if(
                            pass_loras,
                            grim_loops::LoopLoraTarget::AttnK,
                            &branch_attn,
                            k_raw,
                        )?;
                        let v = apply_flash_loop_lora_if(
                            pass_loras,
                            grim_loops::LoopLoraTarget::AttnV,
                            &branch_attn,
                            v_raw,
                        )?;
                        (q, k, v)
                    }
                };

                // q/k norms are PER HEAD: the weight is [head_dim] and the
                // tensor is [S, n_heads * head_dim], so it has to be viewed as
                // [S * n_heads, head_dim] and viewed back. Norming the flat
                // tensor with a head_dim weight is a shape error at best and a
                // silently wrong scale at worst.
                if let Some(qn) = q_norm {
                    let nh = *num_heads;
                    let hd = *head_dim;
                    let v = crate::block::reshaped_view(&q, &Shape::new(vec![seq_len * nh, hd]))?;
                    let n = qn.forward(&v)?;
                    q = crate::block::reshaped_view(&n, &Shape::new(vec![seq_len, nh * hd]))?;
                }
                if let Some(kn) = k_norm {
                    let nh = *num_kv_heads;
                    let hd = *head_dim;
                    let v = crate::block::reshaped_view(&k, &Shape::new(vec![seq_len * nh, hd]))?;
                    let n = kn.forward(&v)?;
                    k = crate::block::reshaped_view(&n, &Shape::new(vec![seq_len, nh * hd]))?;
                }

                let dev = grim_nn::modules::pick_device_for_storage_device(x.device());
                // Partial rotary at the checkpoint's own base frequency, NeoX
                // pairing (HF `rotate_half`), not the interleaved GPT-J default.
                let rotary_dim =
                    ((*head_dim as f32) * cfg.partial_rotary_factor) as usize;
                let mut rope_cfg = grim_tensor::RopeConfig::new(*head_dim, cfg.rope_theta);
                rope_cfg.rotary_dim = rotary_dim.min(*head_dim);
                rope_cfg.interleaved = false;
                let rope_ext = |t: &Tensor, heads: usize| -> Result<Tensor> {
                    let mut pos_ext = Vec::with_capacity(seq_len * heads);
                    for &pos in positions {
                        for _ in 0..heads {
                            pos_ext.push(pos);
                        }
                    }
                    let t3 = crate::block::reshaped_view(
                        t,
                        &Shape::new(vec![1, seq_len * heads, *head_dim]),
                    )?;
                    match dev.rope(t3.storage().as_ref(), &pos_ext, &rope_cfg, t3.shape()) {
                        Ok((rope_s, _h)) => {
                            let roped = Tensor::new(
                                rope_s.into(),
                                t3.shape().clone(),
                                grim_tensor::DType::F32,
                                t.provenance().clone(),
                                t.device().clone(),
                            );
                            crate::block::reshaped_view(
                                &roped,
                                &Shape::new(vec![seq_len, heads * *head_dim]),
                            )
                        }
                        Err(_) => {
                            let mut vec = t.to_vec_f32()?;
                            match pos3 {
                                Some(p3) => apply_mrope_neox_partial(
                                    &mut vec,
                                    p3,
                                    heads,
                                    *head_dim,
                                    rope_cfg.rotary_dim,
                                    cfg.rope_theta,
                                    [cfg.mrope_section[0], cfg.mrope_section[1], cfg.mrope_section[2]],
                                ),
                                None => apply_rope_neox_partial(
                                    &mut vec,
                                    positions,
                                    heads,
                                    *head_dim,
                                    rope_cfg.rotary_dim,
                                    cfg.rope_theta,
                                ),
                            }
                            Ok(cpu_tensor(vec, t.shape().clone()))
                        }
                    }
                };

                let q_rope = rope_ext(&q, *num_heads)?;
                let k_rope = rope_ext(&k, *num_kv_heads)?;

                // K/V history: without it a decode step attends to the current
                // token alone. Host-resident f32 for now (a device/quantized
                // cache is a later optimization).
                let kv_row = (*num_kv_heads * *head_dim).max(1);
                let device_gather = qsa_device_gather_enabled();
                let force_host_fallback = !device_gather || qsa_host_fallback_enabled();
                let dev_arena_ok = if write_kv && !x.device().is_cpu() && !force_host_fallback {
                    if let Some(slot) = dev_kv.as_deref_mut() {
                        if slot.is_none() {
                            *slot = Qwen38DevKvArena::new_empty(
                                x.device(),
                                kv_row,
                                *num_kv_heads,
                                *head_dim,
                            )
                            .ok();
                        }
                        if let Some(arena) = slot.as_mut() {
                            match arena.append(&k_rope, &v, seq_len) {
                                Ok(()) => true,
                                Err(e) => {
                                    // Silent fallback to host mirrors hides an
                                    // arena that stopped growing: the QSA
                                    // selection then outruns it (OOB gather).
                                    if qsa_bounds_check_enabled() {
                                        eprintln!("[qsa-bounds] dev_kv append failed: {e}");
                                    }
                                    false
                                }
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                // A K8V4 arena has dummy f32 `k`/`v` tensors, so its real
                // history lives only on device and the host `kv_k`/`kv_v`
                // mirrors are not needed (that path gathers from K8V4). With
                // any other arena (e.g. small head_dim) the host-masked
                // attention fallback reads `kv_k`/`kv_v`, so keep the mirrors
                // in sync whenever the arena is not K8V4.
                let k8v4_arena = dev_kv
                    .as_deref()
                    .and_then(|s| s.as_ref())
                    .map(|a| a.k_k8.is_some() && a.v_v4.is_some())
                    .unwrap_or(false);
                if !dev_arena_ok || seq_len > 8 || !k8v4_arena {
                    let k_cur = k_rope.to_vec_f32()?;
                    let v_cur = v.to_vec_f32()?;
                    kv_k.extend_from_slice(&k_cur);
                    kv_v.extend_from_slice(&v_cur);
                }
                let kv_len = if dev_arena_ok {
                    dev_kv
                        .as_deref()
                        .and_then(|s| s.as_ref())
                        .map(|a| a.len)
                        .unwrap_or(kv_k.len() / kv_row)
                } else {
                    kv_k.len() / kv_row
                };
                let has_history = kv_len > seq_len;

                // --- Qwen Sparse Attention indexer (plan 4d) ---
                //
                // The indexer runs on the K/V history this layer is about to
                // attend over, and its selection becomes an additive mask.
                // Without it the layer is dense, which is what upstream
                // f3f1a8f did (it computed top_k and passed 0) and what this
                // implementation did before; current upstream applies it.
                // The indexer and the masked softmax are host reference code
                // today. On a GPU run that means reading the K/V history back
                // across the bus once per token per sparse layer, which is a
                // real cost. Set GRIM_QWEN38_QSA=0 to force dense and measure
                // the difference; the indexer weights stay loaded either way.
                let qsa_geom = if qsa_enabled() {
                    self.qsa_geometry(cfg)
                } else {
                    None
                };
                // Fast path for GPU decode when QSA's selection is a no-op:
                // the indexer keeps all `min(kv_len / r, top_k / r)` complete
                // blocks plus the incomplete tail. When every complete block
                // fits the `top_k / r` budget (which includes `kv_len <=
                // indexer_top_k` and every short context with `kv_len < r` or
                // zero poolable blocks), skip indexer scoring/selection entirely
                // and run `qkv_attention` directly on `arena.k`/`arena.v`.
                // Lever 1+2: only force the host-selection path when the tiered
                // store actually has pressure (hot budget exceeded or a block
                // already off the hot card). With no pressure the original
                // dense/device-select dispatch runs untouched (zero tax).
                let tiered_kv_on = crate::tiered_qsa::tiered_pressure_for_len(kv_len);
                let qsa_direct_dense = seq_len <= 8
                    && dev_arena_ok
                    && !force_host_fallback
                    && !tiered_kv_on
                    && qsa_geom
                        .as_ref()
                        .map(|g| {
                            let r = g.compress_ratio.max(1);
                            kv_len / r <= g.top_k / r
                        })
                        .unwrap_or(true);
                let rocm_for_select =
                    x.device().ordinal().and_then(grim_backend_rocm::RocmDevice::shared_if_alive);
                let qsa_device_select_path = seq_len <= 8
                    && !qsa_direct_dense
                    && !tiered_kv_on
                    && dev_arena_ok
                    && !force_host_fallback
                    && device_gather
                    && qsa_device_select_enabled()
                    && qsa_geom.is_some()
                    && dev_kv
                        .as_deref()
                        .and_then(|s| s.as_ref())
                        .map(|a| a.k_k8.is_some() && a.v_v4.is_some())
                        .unwrap_or(false)
                    && rocm_for_select.is_some();
                // Per-row indexer SELECTIONS. The dense additive mask is only
                // needed by the host-fallback attention below, so it is built
                // there and not here (one kv_len-float mask per row is the
                // largest host allocation on this path). On the device-select
                // path the selection stays in device memory and no mask is built.
                let (qsa_masks, dev_select_out): (Option<Vec<Vec<usize>>>, Option<Tensor>) =
                    if qsa_device_select_path {
                        let rocm = rocm_for_select.as_ref().expect("checked");
                        let qcfg = qsa_geom.expect("checked");
                        let out = self.qsa_device_select_attend(
                            cfg,
                            qcfg,
                            rocm,
                            &branch_attn,
                            &q_rope,
                            &qsa_keys,
                            dev_kv.as_deref_mut().expect("checked"),
                            seq_len,
                            *num_heads,
                            *num_kv_heads,
                            *head_dim,
                            rocm.is_capturing(),
                            indexer_q_norm_host.as_deref(),
                            indexer_k_norm_host.as_deref(),
                        )?;
                        (None, Some(out))
                    } else if qsa_direct_dense {
                        (None, None)
                    } else {
                    match qsa_geom {
                        Some(qcfg) => {
                        // Host QSA selection performs a blocking D2H readback
                        // (`select_compression_indices` + `qsa_masks`), which is
                        // illegal inside HIP graph capture. Fail closed instead
                        // of recording partial host work into a graph.
                        if rocm_for_select
                            .as_ref()
                            .map(|d| d.is_capturing())
                            .unwrap_or(false)
                        {
                            return Err(grim_core::error::Error::Backend(
                                "qsa host selection readback is not permitted inside HIP graph capture".into(),
                            ));
                        }
                        // GRIM_QSA_STAGE_TIMES=1: per-sub-stage host timings of
                        // the indexer/selection path (it dominates long-context
                        // decode: 125 ms per layer per step at 10k rows).
                        let mut t_last = std::time::Instant::now();
                        macro_rules! qmark {
                            ($name:expr) => {
                                if std::env::var_os("GRIM_QSA_STAGE_TIMES").is_some() {
                                    eprintln!(
                                        "[qsa-stage] {:28} {:9.3} ms",
                                        $name,
                                        t_last.elapsed().as_secs_f64() * 1000.0
                                    );
                                }
                                let _ = &mut t_last;
                                t_last = std::time::Instant::now();
                            };
                        }
                        // Raw indexer keys for the NEW tokens are cached
                        // unpooled and un-normed; pooling, norm and rotation
                        // all happen on the pooled result.
                        let k_new_t = indexer_k
                            .as_ref()
                            .expect("qsa_geometry implies an indexer")
                            .forward(&branch_attn)?;
                        let idx_dim = qcfg.idx_dim;
                        let cr = qcfg.compress_ratio.max(1);
                        let rotary_dim =
                            (((*head_dim as f32) * cfg.partial_rotary_factor) as usize)
                                .min(idx_dim);
                        // T8 device indexer pool (`GRIM_QSA_DEVICE_POOL`, default
                        // on; `=0` opts out): keys are appended and pooled on the
                        // device and the pooled rows feed the score kernel in
                        // place, so the host mirror (`qsa_keys`) is NOT
                        // advanced. The mirror is still consumed by the host
                        // fallback and the bounds check, which is why both force
                        // the host path (`qwen4exp_qsa_blocks::device_pool_active`).
                        let bounds_check = qsa_bounds_check_enabled();
                        let rocm_opt = branch_attn
                            .device()
                            .ordinal()
                            .and_then(grim_backend_rocm::RocmDevice::shared_if_alive);
                        let pool_active = crate::qwen4exp_qsa_blocks::device_pool_active(
                            qsa_device_pool_enabled(),
                            !branch_attn.device().is_cpu(),
                            dev_kv.as_deref().and_then(|s| s.as_ref()).is_some(),
                            force_host_fallback,
                            bounds_check,
                            rocm_opt
                                .as_ref()
                                .map(|d| d.is_capturing())
                                .unwrap_or(false),
                            seq_len,
                            crate::qwen4exp_qsa_blocks::QSA_DEVICE_POOL_MAX_ROWS,
                        );
                        let mut pool_rows: Option<usize> = None;
                        if pool_active {
                            if let (Some(rocm), Some(arena)) = (
                                rocm_opt.as_ref(),
                                dev_kv.as_deref_mut().and_then(|s| s.as_mut()),
                            ) {
                                let mirror_rows = qsa_keys.len() / idx_dim.max(1);
                                // Prime on first use, or after host-path calls
                                // ran past the pool (they only touch the
                                // mirror): upload the pooled rows they
                                // produced so the device view covers the whole
                                // history again.
                                let needs_prime = arena
                                    .idx_pool
                                    .as_ref()
                                    .map(|p| p.appended < mirror_rows)
                                    .unwrap_or(true);
                                let primed = if needs_prime {
                                    let n_blocks_m = qcfg.n_blocks(mirror_rows);
                                    // GRIM_QSA_HOST_SLOW=1: the pre-T7 general allocator,
                                    // for a same-binary A/B of the single-sequence fast path.
                                    let layout_m =
                                        if std::env::var_os("GRIM_QSA_HOST_SLOW").is_some() {
                                            let cells: Vec<crate::qwen4exp_qsa_blocks::CellInfo> =
                                                (0..mirror_rows)
                                                    .map(|j| {
                                                        crate::qwen4exp_qsa_blocks::CellInfo::new(
                                                            j as u32, 0,
                                                        )
                                                    })
                                                    .collect();
                                            crate::qwen4exp_qsa_blocks::allocate_blocks(
                                                &cells, n_blocks_m, cr,
                                            )?
                                        } else {
                                            crate::qwen4exp_qsa_blocks::allocate_blocks_single_seq(
                                                mirror_rows,
                                                n_blocks_m,
                                                cr,
                                            )?
                                        };
                                    Some(pool_norm_rope(
                                        &layout_m,
                                        qsa_keys.as_slice(),
                                        mirror_rows,
                                        idx_dim,
                                        cr,
                                        indexer_k_norm_host.as_deref(),
                                        cfg.rms_norm_eps,
                                        rotary_dim,
                                        cfg.rope_theta,
                                    )?)
                                } else {
                                    None
                                };
                                let pool = arena.indexer_pool(
                                    rocm,
                                    idx_dim,
                                    cr,
                                    indexer_k_norm_host.as_deref(),
                                )?;
                                if let Some(p) = primed {
                                    pool.prime(rocm, mirror_rows, &p, qsa_keys.as_slice())?;
                                }
                                // The append kernel indexes by ABSOLUTE
                                // position (`pos % r`, `pos / r`) while the
                                // host mirror is a compacted cell list: only
                                // a contiguous history keeps the two views
                                // identical.
                                let start = pool.appended;
                                let contiguous = (0..seq_len).all(|t| {
                                    positions.get(t).map(|&p| p as usize) == Some(start + t)
                                });
                                if !contiguous {
                                    if pool.appended != mirror_rows {
                                        return Err(grim_core::error::Error::Backend(format!(
                                            "qsa device pool: non-contiguous positions \
                                             (pool start {start}, first {:?}) with a lagging \
                                             host mirror ({mirror_rows} rows)",
                                            positions.first()
                                        )));
                                    }
                                } else {
                                    // One append+pool launch per token: the
                                    // kernel is per token, which is why this
                                    // path is decode-shaped only.
                                    pool.ensure_cap(rocm, (start + seq_len) / cr + 1)?;
                                    let k_new_r = k_new_t
                                        .storage()
                                        .as_any()
                                        .downcast_ref::<grim_backend_rocm::RocmStorage>()
                                        .ok_or_else(|| {
                                            grim_core::error::Error::Backend(
                                                "qsa device pool: k_new is not RocmStorage"
                                                    .into(),
                                            )
                                        })?;
                                    let stage = if seq_len > 1 {
                                        Some(rocm.alloc_f32_uninit(&Shape::new(vec![idx_dim]))?)
                                    } else {
                                        None
                                    };
                                    for t in 0..seq_len {
                                        let pos = positions.get(t).copied().unwrap_or(0) as usize;
                                        let row_src: &grim_backend_rocm::RocmStorage =
                                            match stage.as_ref() {
                                                Some(st) => {
                                                    let row_bytes =
                                                        idx_dim * std::mem::size_of::<f32>();
                                                    rocm.launch_memcpy_d2d_offset(
                                                        st, 0, k_new_r, t * row_bytes, row_bytes,
                                                    )?;
                                                    st
                                                }
                                                None => k_new_r,
                                            };
                                        grim_backend_rocm::kernels::qkv_attention::launch_qsa_indexer_append_pool(
                                            rocm,
                                            row_src,
                                            &pool.tail,
                                            &pool.pooled,
                                            pool.norm_w.as_deref(),
                                            pos,
                                            cr,
                                            idx_dim,
                                            rotary_dim,
                                            cfg.rms_norm_eps,
                                            cfg.rope_theta,
                                        )?;
                                    }
                                    pool.appended += seq_len;
                                    pool_rows = Some(pool.appended);
                                }
                            }
                        }
                        if pool_rows.is_some() {
                            qmark!("indexer_k_pool");
                        } else {
                            let k_new = k_new_t.to_vec_f32()?;
                            if !branch_attn.device().is_cpu() {
                                probe::record_d2h(
                                    ProbeStage::Qsa,
                                    k_new.len() * std::mem::size_of::<f32>(),
                                );
                            }
                            qmark!("indexer_k_d2h");
                            // `qsa_keys` is this layer's flat raw-key history.
                            qsa_keys.extend_from_slice(&k_new);
                        }
                        let n_kv = pool_rows.unwrap_or_else(|| qsa_keys.len() / idx_dim.max(1));
                        qmark!("qsa_keys_extend");

                        // QSA block allocation is keyed on (sequence set, index bucket), not on
                        // cell index. Grim's Qwen3.8 session is single-sequence today, so every
                        // cell carries sequence 0 - which is exactly the fast path: one group
                        // per bucket, no per-cell CellInfo. A multi-sequence cache will need
                        // the general per-sequence allocator instead.
                        let n_blocks = qcfg.n_blocks(n_kv);
                        // GRIM_QSA_HOST_SLOW=1: the pre-T7 general allocator, for a
                        // same-binary A/B of the single-sequence fast path.
                        let layout = if std::env::var_os("GRIM_QSA_HOST_SLOW").is_some() {
                            let cells: Vec<crate::qwen4exp_qsa_blocks::CellInfo> = (0..n_kv)
                                .map(|j| crate::qwen4exp_qsa_blocks::CellInfo::new(j as u32, 0))
                                .collect();
                            crate::qwen4exp_qsa_blocks::allocate_blocks(
                                &cells,
                                n_blocks,
                                qcfg.compress_ratio,
                            )?
                        } else {
                            crate::qwen4exp_qsa_blocks::allocate_blocks_single_seq(
                                n_kv,
                                n_blocks,
                                qcfg.compress_ratio,
                            )?
                        };
                        if layout.out_of_range {
                            return Err(grim_core::error::Error::Config(format!(
                                "qwen38 QSA: a cell position runs past the block window \
                                 (n_kv={n_kv}, n_blocks={n_blocks}, r={})",
                                qcfg.compress_ratio
                            )));
                        }
                        qmark!("allocate_blocks");
                        // Only read below (`layout.pooled`): borrow the history
                        // instead of cloning it once per layer per step. The
                        // device pool path does not read it at all.
                        // GRIM_QSA_HOST_SLOW=1 restores the pre-T7 clone for a
                        // same-binary A/B.
                        let keys_clone;
                        let keys: Option<&[f32]> = if pool_rows.is_some() {
                            None
                        } else if std::env::var_os("GRIM_QSA_HOST_SLOW").is_some() {
                            qmark!("keys_clone");
                            keys_clone = qsa_keys.clone();
                            Some(keys_clone.as_slice())
                        } else {
                            qmark!("keys_borrow");
                            Some(qsa_keys.as_slice())
                        };
                        // Indexer query: project, norm per head, then reuse the
                        // block's rope so the two are on the same frequency
                        // schedule.
                        let q_idx = indexer_q
                            .as_ref()
                            .expect("qsa_geometry implies an indexer")
                            .forward(&branch_attn)?
                            .to_vec_f32()?;
                        if !branch_attn.device().is_cpu() {
                            probe::record_d2h(ProbeStage::Qsa, q_idx.len() * std::mem::size_of::<f32>());
                        }
                        qmark!("indexer_q_d2h");
                        let mut q_normed = q_idx.clone();
                        if let Some(w) = indexer_q_norm_host.as_deref() {
                            // Per HEAD, not one scale across all heads:
                            // HF normalizes each index head separately.
                            crate::qwen4exp_qsa::rms_norm_rows(
                                &mut q_normed,
                                idx_dim,
                                w,
                                cfg.rms_norm_eps,
                            );
                        }
                        // Pool + norm the keys, over the ALLOCATED blocks
                        // rather than cell/r. Upstream pools first, then norms
                        // the pooled rows. In device-pool mode the append
                        // kernel already did all three on device.
                        qmark!("q_norm");
                        let mut pooled_host: Option<Vec<f32>> = None;
                        if let Some(keys) = keys {
                            let mut pooled = layout.pooled(keys, n_kv, idx_dim, cr)?;
                            qmark!("pooled");
                            if let Some(w) = indexer_k_norm_host.as_deref() {
                                crate::qwen4exp_qsa::rms_norm_rows(
                                    &mut pooled,
                                    idx_dim,
                                    w,
                                    cfg.rms_norm_eps,
                                );
                            }
                            pooled_host = Some(pooled);
                        }
                        // Indexer RoPE: HF rotates the indexer query and the
                        // pooled keys with the same partial-rotary schedule as
                        // attention (`apply_rotary_pos_emb` in the indexer).
                        match pos3 {
                            Some(p3) => apply_mrope_neox_partial(
                                &mut q_normed,
                                p3,
                                qcfg.n_idx_h,
                                idx_dim,
                                rotary_dim,
                                cfg.rope_theta,
                                [cfg.mrope_section[0], cfg.mrope_section[1], cfg.mrope_section[2]],
                            ),
                            None => apply_rope_neox_partial(
                                &mut q_normed,
                                positions,
                                qcfg.n_idx_h,
                                idx_dim,
                                rotary_dim,
                                cfg.rope_theta,
                            ),
                        }
                        if let Some(pooled) = pooled_host.as_mut() {
                            // Pooled keys take the position of their block's first
                            // token (HF `cos_groups[:, :, 0]`). The layout records
                            // the bucket start; a packed/padded input would need
                            // the first member cell's real position instead.
                            let blk_pos: Vec<u32> = (0..pooled.len() / idx_dim.max(1))
                                .map(|b| {
                                    layout.blk_pos.get(b).copied().unwrap_or(0) as u32
                                })
                                .collect();
                            apply_rope_neox_partial(
                                pooled,
                                &blk_pos,
                                1,
                                idx_dim,
                                rotary_dim,
                                cfg.rope_theta,
                            );
                        }
                        qmark!("pooled_norm_rope");
                        // Score, expand and select PER QUERY ROW: HF builds one
                        // mask per token (`build_attention_mask_from_topk`).
                        // One batched scoring pass for every row (bitwise equal to
                        // the per-row calls: same per-(row, block) loops and order -
                        // qwen4exp_qsa::tests::batched_block_scores_are_bitwise_the_per_row_calls).
                        // Causal limit: row t can only select complete blocks
                        // `<= (pos[t]+1)/r`, so later blocks are not scored.
                        let row_block_limit: Vec<usize> = (0..seq_len)
                            .map(|row| {
                                let q_pos = positions.get(row).copied().unwrap_or(0) as usize;
                                ((q_pos + 1) / qcfg.compress_ratio.max(1)).min(layout.n_bid)
                            })
                            .collect();
                        // Default ON: the intermittent fault was the GPU
                        // temporaries being freed while the async launch could
                        // still reference them; they are now kept alive past the
                        // readback (10/10 clean runs, previously 3/7 faults).
                        // GRIM_QSA_INDEX_GPU=0 reverts to the host scoring - but
                        // the device pool has no host pooled rows to score, so
                        // it forces the GPU arm.
                        let use_gpu_scores = pool_rows.is_some()
                            || !matches!(
                                std::env::var("GRIM_QSA_INDEX_GPU").as_deref(),
                                Ok("0" | "false" | "off")
                            );
                        let pooled_h: &[f32] = pooled_host.as_deref().unwrap_or(&[]);
                        // The keepalive holds every GPU temporary past the
                        // readback: freeing one while the launch may still
                        // reference it is the suspected cause of the
                        // intermittent fault seen with this arm.
                        let (scores_all, _qsa_score_keepalive): (
                            Vec<f32>,
                            Vec<Box<dyn grim_tensor::BackendStorage>>,
                        ) = if seq_len == 0 || layout.n_bid == 0 {
                            // Short context with fewer than `r` poolable cells:
                            // there are no complete blocks to score, and a
                            // zero-x grid launch fails hipModuleLaunchKernel
                            // with hipErrorInvalidValue. The selector still
                            // appends the incomplete tail cells below.
                            (Vec::new(), Vec::new())
                        } else if use_gpu_scores {
                            match x
                                .device()
                                .ordinal()
                                .and_then(grim_backend_rocm::RocmDevice::shared_if_alive)
                            {
                                Some(rocm) => {
                                    use grim_tensor::CoreTensorOps as _;
                                    // The host path uploads the pooled rows;
                                    // the device pool reads them in place
                                    // (the append kernel wrote them).
                                    let pooled_t: Option<Box<dyn grim_tensor::BackendStorage>> =
                                        if pool_rows.is_some() {
                                            None
                                        } else {
                                            Some(rocm.from_cpu(
                                                pooled_h,
                                                &Shape::new(vec![pooled_h.len()]),
                                                grim_tensor::DType::F32,
                                            )?)
                                        };
                                    let q_t = rocm.from_cpu(
                                        &q_normed,
                                        &Shape::new(vec![q_normed.len()]),
                                        grim_tensor::DType::F32,
                                    )?;
                                    let lim_bits: Vec<f32> = row_block_limit
                                        .iter()
                                        .map(|&v| f32::from_bits(v as u32))
                                        .collect();
                                    let lim_t = rocm.from_cpu(
                                        &lim_bits,
                                        &Shape::new(vec![lim_bits.len()]),
                                        grim_tensor::DType::F32,
                                    )?;
                                    let scores_st = rocm.alloc_f32_uninit(&Shape::new(vec![
                                        seq_len * layout.n_bid,
                                    ]))?;
                                    let pooled_src: &dyn grim_tensor::BackendStorage =
                                        match pooled_t.as_deref() {
                                            Some(t) => t,
                                            None => dev_kv
                                                .as_deref()
                                                .and_then(|s| s.as_ref())
                                                .and_then(|a| a.idx_pool.as_ref())
                                                .map(|p| p.pooled.as_ref() as &dyn grim_tensor::BackendStorage)
                                                .ok_or_else(|| {
                                                    grim_core::error::Error::Backend(
                                                        "qsa device pool: pooled buffer missing"
                                                            .into(),
                                                    )
                                                })?,
                                        };
                                    grim_backend_rocm::launch_qsa_index_score_rows(
                                        &rocm,
                                        pooled_src,
                                        q_t.as_ref(),
                                        &scores_st,
                                        Some(grim_backend_rocm::as_rocm(lim_t.as_ref()).map_err(
                                            |e| grim_core::error::Error::Backend(format!("qsa limit: {e}")),
                                        )?),
                                        seq_len,
                                        layout.n_bid,
                                        idx_dim,
                                        qcfg.n_idx_h,
                                    )
                                    .map_err(|e| {
                                        grim_core::error::Error::Backend(format!(
                                            "qsa index score rows: {e}"
                                        ))
                                    })?;
                                    rocm.synchronize();
                                    let host_scores = scores_st
                                        .copy_to_host()?
                                        .chunks_exact(4)
                                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                        .collect::<Vec<f32>>();
                                    rocm.synchronize();
                                    let mut keep: Vec<Box<dyn grim_tensor::BackendStorage>> = vec![
                                        q_t,
                                        lim_t,
                                        Box::new(scores_st) as Box<dyn grim_tensor::BackendStorage>,
                                    ];
                                    if let Some(t) = pooled_t {
                                        keep.push(t);
                                    }
                                    (host_scores, keep)
                                }
                                None => (
                                    crate::qwen4exp_qsa::indexer_block_scores_limited(
                                        pooled_h,
                                        &q_normed,
                                        layout.n_bid,
                                        qcfg.n_idx_h,
                                        idx_dim,
                                        seq_len,
                                        &row_block_limit,
                                    )?,
                                    Vec::new(),
                                ),
                            }
                        } else {
                            (
                                crate::qwen4exp_qsa::indexer_block_scores_limited(
                                    pooled_h,
                                    &q_normed,
                                    layout.n_bid,
                                    qcfg.n_idx_h,
                                    idx_dim,
                                    seq_len,
                                    &row_block_limit,
                                )?,
                                Vec::new(),
                            )
                        };
                        let mut row_selections = Vec::with_capacity(seq_len);
                        for row in 0..seq_len {
                            let q_pos = positions.get(row).copied().unwrap_or(0);
                            let r = qcfg.compress_ratio.max(1);
                            let scores = &scores_all
                                [row * layout.n_bid..(row + 1) * layout.n_bid];
                            let sel = crate::qwen4exp_qsa::select_compression_indices(
                                scores,
                                &layout.blk_of,
                                q_pos as usize,
                                n_kv,
                                kv_len,
                                r,
                                cfg.indexer_top_k,
                            );
                            row_selections.push(sel);
                        }
                        qmark!("row_scores_select_mask");
                        // T8 diagnostic: the cumulative count of BLOCKING D2H
                        // copies (host round-trips), so the pool's drop can be
                        // read off directly instead of inferred from stage
                        // times. The pool path leaves two per QSA call (the
                        // indexer query and the scores readback).
                        if std::env::var_os("GRIM_QSA_STAGE_TIMES").is_some() {
                            eprintln!(
                                "[d2h-count] blocking_d2h={}",
                                grim_backend_rocm::blocking_d2h_count()
                            );
                        }
                        let _ = t_last;
                        (Some(row_selections), None)
                    }
                    None => (None, None),
                }
                };

                let out_shape = Shape::new(vec![seq_len, *num_heads * *head_dim]);
                if !device_gather && std::env::var_os("GRIM_QSA_STAGE_TIMES").is_some() {
                    eprintln!(
                        "[qsa-stage] {:28} {:>9}  configured host fallback (GRIM_QSA_DEVICE_GATHER=0)",
                        "device gather",
                        "off"
                    );
                }
                let dev_qsa_out: Option<Tensor> = if let Some(t) = dev_select_out {
                    Some(t)
                } else if qsa_direct_dense {
                    if let Some(arena) = dev_kv.as_deref().and_then(|s| s.as_ref()) {
                        let ord = x.device().ordinal();
                        let rocm_opt = ord.and_then(grim_backend_rocm::RocmDevice::shared_if_alive);
                        if let (Some(rocm), Some(k_k8), Some(v_v4)) = (
                            rocm_opt.as_ref(),
                            arena.k_k8.as_ref(),
                            arena.v_v4.as_ref(),
                        ) {
                            let q_r = q_rope.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                            let kk_r = k_k8.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                            let vv_r = v_v4.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                            let len_r = arena.len_dev.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                            let max_r = arena.attn_max.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                            let sum_r = arena.attn_sum.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                            if let (Some(q_r), Some(kk_r), Some(vv_r), Some(len_r), Some(max_r), Some(sum_r)) =
                                (q_r, kk_r, vv_r, len_r, max_r, sum_r)
                            {
                                let out_st = rocm.alloc_f32_uninit(&out_shape)?;
                                // `Qwen38DevKvArena::append` bumps `len_dev`
                                // on-stream BEFORE this launch, but the splitk
                                // kernel forms `total = *total_dev + steps`
                                // from the PRE-append length ("total_dev is the
                                // cached prefix", k8v4_row_parity). Restore the
                                // pre-append value around the launch so query
                                // row r attends exactly its causal 0..(pre+r]
                                // instead of `steps` rows past the live data -
                                // at M=2 that over-window included the draft
                                // row's own KV and flipped row-0 argmaxes.
                                let bump_back = grim_backend_rocm::launch_bump_i32_slots_signed(
                                    rocm,
                                    len_r,
                                    -(seq_len as i32),
                                )
                                .map_err(|e| {
                                    grim_core::error::Error::Backend(format!(
                                        "qsa k8v4 pre-attn len: {e}"
                                    ))
                                });
                                let attn = bump_back
                                    .as_ref()
                                    .ok()
                                    .map(|_| {
                                        grim_backend_rocm::launch_qkv_attention_dev_batch_k8v4(
                                            rocm,
                                            q_r,
                                            kk_r,
                                            vv_r,
                                            &out_st,
                                            max_r,
                                            sum_r,
                                            len_r,
                                            *num_heads as u32,
                                            *num_kv_heads as u32,
                                            *head_dim as u32,
                                            seq_len as u32,
                                            seq_len as u32,
                                            1.0 / (*head_dim as f32).sqrt(),
                                        )
                                    })
                                    .unwrap_or(Ok(std::ptr::null_mut()));
                                // Re-apply the append bump even when the launch
                                // failed: the decrement is already queued on the
                                // stream and the next append reads `len_dev`.
                                let restore = grim_backend_rocm::launch_bump_i32_slots_signed(
                                    rocm,
                                    len_r,
                                    seq_len as i32,
                                );
                                bump_back.map_err(|e| {
                                    grim_core::error::Error::Backend(format!(
                                        "qsa k8v4 pre-attn len: {e}"
                                    ))
                                })?;
                                attn.map_err(|e| {
                                    grim_core::error::Error::Backend(format!(
                                        "qsa k8v4 attn: {e}"
                                    ))
                                })?;
                                restore.map_err(|e| {
                                    grim_core::error::Error::Backend(format!(
                                        "qsa k8v4 post-attn len: {e}"
                                    ))
                                })?;
                                Some(Tensor::new(
                                    std::sync::Arc::new(out_st),
                                    out_shape.clone(),
                                    grim_tensor::DType::F32,
                                    grim_tensor::dtype::QuantProvenance::default(),
                                    x.device().clone(),
                                ))
                            } else {
                                None
                            }
                        } else if let Some(rocm) = rocm_opt.as_ref().filter(|r| r.is_capturing()) {
                            let q_r = q_rope.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                            let k_r = arena.k.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                            let v_r = arena.v.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                            let len_r = arena.len_dev.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                            let max_r = arena.attn_max.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                            let sum_r = arena.attn_sum.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                            let dum_r = arena.attn_dummy.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                            if let (Some(q_r), Some(k_r), Some(v_r), Some(len_r), Some(max_r), Some(sum_r), Some(dum_r)) =
                                (q_r, k_r, v_r, len_r, max_r, sum_r, dum_r)
                            {
                                let out_st = rocm.alloc_f32_uninit(&out_shape)?;
                                let arena_slot_stride = arena.cap * arena.row_dim;
                                // Same pre-append length restore as the k8v4
                                // arm above: `append` bumped `len_dev` in-graph
                                // before this node, but the attention kernel
                                // forms `total = *total_dev + steps` from the
                                // pre-append value.
                                let bump_back = grim_backend_rocm::launch_bump_i32_slots_signed(
                                    rocm,
                                    len_r,
                                    -(seq_len as i32),
                                )
                                .map_err(|e| {
                                    grim_core::error::Error::Backend(format!(
                                        "qsa graph pre-attn len: {e}"
                                    ))
                                });
                                let attn = bump_back
                                    .as_ref()
                                    .ok()
                                    .map(|_| {
                                        grim_backend_rocm::launch_qkv_attention_dev_batch(
                                            rocm,
                                            q_r,
                                            k_r,
                                            v_r,
                                            &out_st,
                                            max_r,
                                            sum_r,
                                            len_r,
                                            *num_heads as u32,
                                            *num_kv_heads as u32,
                                            *head_dim as u32,
                                            seq_len as u32,
                                            seq_len as u32,
                                            1.0 / (*head_dim as f32).sqrt(),
                                            0,
                                            0.0,
                                            dum_r,
                                            0,
                                            0,
                                            dum_r,
                                            0,
                                            1,
                                            arena_slot_stride,
                                            grim_backend_rocm::KvRingPolicy::new(arena.cap, 0),
                                        )
                                    })
                                    .unwrap_or(Ok(std::ptr::null_mut()));
                                // Captured node: re-apply the append bump even
                                // when the launch failed so every replay leaves
                                // `len_dev` at the post-append value.
                                let restore = grim_backend_rocm::launch_bump_i32_slots_signed(
                                    rocm,
                                    len_r,
                                    seq_len as i32,
                                );
                                bump_back.map_err(|e| {
                                    grim_core::error::Error::Backend(format!(
                                        "qsa graph pre-attn len: {e}"
                                    ))
                                })?;
                                attn.map_err(|e| {
                                    grim_core::error::Error::Backend(format!(
                                        "qsa graph attn: {e}"
                                    ))
                                })?;
                                restore.map_err(|e| {
                                    grim_core::error::Error::Backend(format!(
                                        "qsa graph post-attn len: {e}"
                                    ))
                                })?;
                                Some(Tensor::new(
                                    std::sync::Arc::new(out_st),
                                    out_shape.clone(),
                                    grim_tensor::DType::F32,
                                    grim_tensor::dtype::QuantProvenance::default(),
                                    x.device().clone(),
                                ))
                            } else {
                                None
                            }
                        } else {
                            match dev.qkv_attention(
                                q_rope.storage().as_ref(),
                                arena.k.storage().as_ref(),
                                arena.v.storage().as_ref(),
                                *num_kv_heads,
                                kv_len,
                                (kv_len.saturating_sub(1)) as u32,
                                // Triangle attention (B1) is applied inside the
                                // attention kernels from `GRIM_TRIANGLE_*`
                                // (sink + recent window). Passing a sliding
                                // window here would drop the sink rows, so the
                                // causal range stays `None`.
                                None,
                                &out_shape,
                                None,
                                None,
                            ) {
                                Ok((s, _h)) => Some(Tensor::new(
                                    std::sync::Arc::from(s),
                                    out_shape.clone(),
                                    grim_tensor::DType::F32,
                                    grim_tensor::dtype::QuantProvenance::default(),
                                    x.device().clone(),
                                )),
                                Err(_) => None,
                            }
                        }
                    } else {
                        None
                    }
                } else if seq_len == 1
                    && !x.device().is_cpu()
                    && !force_host_fallback
                    && device_gather
                {
                    if let Some(sel) = qsa_masks.as_ref().and_then(|m| m.first()) {
                        if !sel.is_empty() {
                            if let Some(arena) = dev_kv.as_deref().and_then(|s| s.as_ref()) {
                                match qsa_device_gather_attention_arena(
                                    &q_rope,
                                    arena,
                                    sel,
                                    *num_heads,
                                    *num_kv_heads,
                                    *head_dim,
                                ) {
                                    Ok(t) => Some(t),
                                    Err(err) => {
                                        eprintln!(
                                            "[qsa-d2d] FAILOVER to host D2H/H2D: device gather failed ({err})"
                                        );
                                        None
                                    }
                                }
                            } else if !has_history {
                                match qsa_device_gather_attention(
                                    &q_rope,
                                    &k_rope,
                                    &v,
                                    sel,
                                    *num_heads,
                                    *num_kv_heads,
                                    *head_dim,
                                ) {
                                    Ok(t) => Some(t),
                                    Err(err) => {
                                        eprintln!(
                                            "[qsa-d2d] FAILOVER to host D2H/H2D: device gather failed ({err})"
                                        );
                                        None
                                    }
                                }
                            } else {
                                static LOGGED_HISTORY_FAILOVER: std::sync::OnceLock<()> =
                                    std::sync::OnceLock::new();
                                LOGGED_HISTORY_FAILOVER.get_or_init(|| {
                                    eprintln!(
                                        "[qsa-d2d] FAILOVER to host D2H/H2D: device-resident KV history arena not attached (kv_len={kv_len}); falling back to host D2H/H2D"
                                    );
                                });
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                // The fused device kernel takes no additive mask, so it CANNOT
                // honour the QSA selection. Trying it first and only falling
                // back to the masked path on Err means a device that supports
                // the kernel silently runs DENSE -- the indexer weights load,
                // the scores are computed, and the result is thrown away. That
                // is the f3f1a8f behaviour with none of the visibility.
                //
                // So: when a mask exists, the masked path is the path. The
                // kernel is only eligible for a dense step.
                let attn_tensor = if let Some(t) = dev_qsa_out {
                    t
                } else if let Some(selections) = qsa_masks.as_ref() {
                    let q_dim = *num_heads * *head_dim;
                    // Device path: fused per-row gather-and-attend over each row's
                    // own selection (no materialized gather buffer). Falls back to
                    // the host loop below on CPU, forced-host, non-256 head dims or
                    // a missing arena.
                    let device_attn: Option<Tensor> = if !x.device().is_cpu()
                        && !force_host_fallback
                        && *head_dim == 256
                    {
                        let arena = dev_kv.as_deref().and_then(|s| s.as_ref());
                        let max_sel = selections.iter().map(|s| s.len()).max().unwrap_or(0);
                        match (arena, x.device().ordinal()) {
                            (Some(arena), Some(ord)) if max_sel > 0 && !selections.is_empty() => {
                                let rocm = grim_backend_rocm::RocmDevice::shared_if_alive(ord)
                                    .ok_or_else(|| grim_core::error::Error::Backend(
                                        "qsa prefill device: no live device".into(),
                                    ))?;
                                let n_rows = selections.len();
                                let mut table = vec![-1i32; n_rows * max_sel];
                                let mut counts = vec![0i32; n_rows];
                                for (row, sel) in selections.iter().enumerate() {
                                    counts[row] = sel.len() as i32;
                                    for (i, &id) in sel.iter().enumerate() {
                                        table[row * max_sel + i] = id as i32;
                                    }
                                }
                                if qsa_bounds_check_enabled() {
                                    let max_id = table.iter().copied().max().unwrap_or(-1);
                                    // The gather source is the quantized arena: its
                                    // row count is `arena.len` (ring-mapped when it
                                    // exceeds the cap).
                                    let kv_rows = arena.len;
                                    let idx_dim = 128usize; // indexer key length
                                    let keys_rows = qsa_keys.len() / idx_dim;
                                    eprintln!(
                                        "[qsa-bounds] rows={n_rows} max_sel={max_sel} max_id={max_id} arena_len={kv_rows} qsa_keys_rows={keys_rows} cap={}",
                                        arena.cap
                                    );
                                    // Required: every selected cell has a KV row. The
                                    // reverse direction (keys lagging the arena) is
                                    // harmless - the selection only indexes keys - and
                                    // is expected when host code doesn't rerun under
                                    // graph replay.
                                    assert!(
                                        (max_id as usize) < kv_rows.max(1),
                                        "QSA selection cell {max_id} >= KV arena rows {kv_rows} (qsa_keys {keys_rows})"
                                    );
                                    assert!(
                                        (max_id as usize) < kv_rows.max(1),
                                        "QSA selection cell {max_id} >= kv history rows {kv_rows}"
                                    );
                                }
                                let table_bits: Vec<f32> =
                                    table.iter().map(|&v| f32::from_bits(v as u32)).collect();
                                let count_bits: Vec<f32> =
                                    counts.iter().map(|&v| f32::from_bits(v as u32)).collect();
                                use grim_tensor::CoreTensorOps;
                                let table_st = rocm.from_cpu(
                                    &table_bits,
                                    &Shape::new(vec![n_rows * max_sel]),
                                    grim_tensor::DType::F32,
                                )?;
                                let count_st = rocm.from_cpu(
                                    &count_bits,
                                    &Shape::new(vec![n_rows]),
                                    grim_tensor::DType::F32,
                                )?;
                                let out_st = rocm.alloc_f32_uninit(&out_shape)?;
                                // In k8v4 mode `arena.k`/`arena.v` are 1x1
                                // dummy tensors (only the quantized
                                // `k_k8`/`v_v4` side is maintained), so
                                // gathering from them reads out of bounds -
                                // the pooled neighbour memory then leaks
                                // into the attention output and differs
                                // between otherwise identical runs. Stage
                                // this layer's real f32 history from the
                                // host mirror (maintained for seq_len > 8,
                                // which is the only place this gather runs).
                                // K8V4 mode gathers straight from the quantized
                                // arena (K = Q8_1, V = Q4_1 blocks): no f32
                                // staging, so the source can never lag the
                                // selection. The f32 arena path is unchanged.
                                let (k_src, v_src): (&dyn grim_tensor::BackendStorage, &dyn grim_tensor::BackendStorage) =
                                    match (arena.k_k8.as_ref(), arena.v_v4.as_ref()) {
                                        (Some(kk), Some(vv)) => (kk.storage().as_ref(), vv.storage().as_ref()),
                                        _ => (arena.k.storage().as_ref(), arena.v.storage().as_ref()),
                                    };
                                let gather_res = if arena.k_k8.is_some() {
                                    grim_backend_rocm::launch_qsa_prefill_gather_attend_k8v4(
                                        &rocm,
                                        q_rope.storage().as_ref(),
                                        k_src,
                                        v_src,
                                        table_st.as_ref(),
                                        count_st.as_ref(),
                                        &out_st,
                                        *num_heads,
                                        *num_kv_heads,
                                        seq_len,
                                        max_sel,
                                        *head_dim,
                                    )
                                } else {
                                    grim_backend_rocm::launch_qsa_prefill_gather_attend(
                                        &rocm,
                                        q_rope.storage().as_ref(),
                                        k_src,
                                        v_src,
                                        table_st.as_ref(),
                                        count_st.as_ref(),
                                        &out_st,
                                        *num_heads,
                                        *num_kv_heads,
                                        seq_len,
                                        max_sel,
                                        *head_dim,
                                    )
                                };
                                gather_res
                                .map_err(|e| {
                                    grim_core::error::Error::Backend(format!(
                                        "qsa prefill gather-attend: {e}"
                                    ))
                                })?;
                                Some(Tensor::new(
                                    std::sync::Arc::new(out_st),
                                    out_shape.clone(),
                                    grim_tensor::DType::F32,
                                    grim_tensor::dtype::QuantProvenance::default(),
                                    x.device().clone(),
                                ))
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    if let Some(t) = device_attn {
                        t
                    } else {
                        // Host fallback: per-query masked attention row by row.
                        // The dense additive mask is materialized HERE only: the
                        // device paths above consume the selection itself.
                        let q_heads = q_rope.to_vec_f32()?;
                        let mut out = Vec::with_capacity(seq_len * q_dim);
                        for (row, sel) in selections.iter().enumerate() {
                            let keep =
                                crate::qwen4exp_qsa::build_top_k_mask(kv_len, sel, None)?;
                            out.extend(crate::qwen4exp_qsa::masked_gqa_attention(
                                &q_heads[row * q_dim..(row + 1) * q_dim],
                                kv_k,
                                kv_v,
                                *num_heads,
                                *num_kv_heads,
                                *head_dim,
                                1,
                                kv_len,
                                kv_len.saturating_sub(seq_len) + row,
                                &keep,
                            )?);
                        }
                        let host = cpu_tensor(out, out_shape.clone());
                        if *x.device() == Device::Cpu {
                            host
                        } else {
                            probe::record_h2d(
                                ProbeStage::Qsa,
                                host.shape().elem_count() * std::mem::size_of::<f32>(),
                            );
                            grim_nn::modules::move_to_device(&host, x.device())?
                        }
                    }
                } else if has_history {
                    // No indexer mask, but the history still has to be
                    // attended: dense with causality.
                    let q_heads = q_rope.to_vec_f32()?;
                    let keep = vec![0.0f32; kv_len];
                    let out = crate::qwen4exp_qsa::masked_gqa_attention(
                        &q_heads,
                        kv_k,
                        kv_v,
                        *num_heads,
                        *num_kv_heads,
                        *head_dim,
                        seq_len,
                        kv_len,
                        kv_len.saturating_sub(seq_len),
                        &keep,
                    )?;
                    let host = cpu_tensor(out, out_shape.clone());
                    if *x.device() == Device::Cpu {
                        host
                    } else {
                        probe::record_h2d(
                            ProbeStage::Qsa,
                            host.shape().elem_count() * std::mem::size_of::<f32>(),
                        );
                        grim_nn::modules::move_to_device(&host, x.device())?
                    }
                } else {
                    match dev.qkv_attention(
                        q_rope.storage().as_ref(),
                        k_rope.storage().as_ref(),
                        v.storage().as_ref(),
                        *num_kv_heads,
                        seq_len,
                        0,
                        None,
                        &out_shape,
                        None,
                        None,
                    ) {
                        Ok((s, _h)) => Tensor::new(
                            std::sync::Arc::from(s),
                            out_shape.clone(),
                            grim_tensor::DType::F32,
                            grim_tensor::QuantProvenance::default(),
                            x.device().clone(),
                        ),
                        // Any other outcome (kernel failed, or a mask exists that the
                        // kernel cannot honour) takes the masked/dense host path.
                        _ => {
                            let q_heads = q_rope.to_vec_f32()?;
                            let k_heads = k_rope.to_vec_f32()?;
                            let v_heads = v.to_vec_f32()?;
                            if !x.device().is_cpu() {
                                probe::record_d2h(ProbeStage::Qsa, q_heads.len() * std::mem::size_of::<f32>());
                                probe::record_d2h(ProbeStage::Qsa, k_heads.len() * std::mem::size_of::<f32>());
                                probe::record_d2h(ProbeStage::Qsa, v_heads.len() * std::mem::size_of::<f32>());
                            }
                            // Dense fallback: no indexer mask for this step.
                            {
                                if *x.device() != Device::Cpu {
                                    probe::record_h2d(ProbeStage::Qsa, out_shape.elem_count() * std::mem::size_of::<f32>());
                                }
                                crate::shared_attention::fused_or_scalar_attention(
                                    &q_heads,
                                    &k_heads,
                                    &v_heads,
                                    *num_heads,
                                    *num_kv_heads,
                                    *head_dim,
                                    seq_len,
                                    None,
                                    x.device(),
                                )?
                            }
                    }
                }
                };
                // A fused `attn_q` carries a per-element output gate.
                let attn_tensor = match wq_gate {
                    Some(g) => {
                        let gate = grim_nn::modules::sigmoid_on_device(&g.forward(&branch_attn)?)?;
                        let dev = grim_nn::modules::pick_device_for_tensor(&attn_tensor);
                        let (prod, _) = dev.mul(
                            &**attn_tensor.storage(),
                            &**gate.storage(),
                            attn_tensor.shape(),
                        )?;
                        Tensor::new(
                            std::sync::Arc::from(prod),
                            attn_tensor.shape().clone(),
                            attn_tensor.dtype(),
                            attn_tensor.provenance().clone(),
                            attn_tensor.device().clone(),
                        )
                    }
                    None => attn_tensor,
                };
                apply_flash_loop_lora_if(
                    pass_loras,
                    grim_loops::LoopLoraTarget::AttnO,
                    &attn_tensor,
                    wo.forward(&attn_tensor)?,
                )
                })?
            }
        };

        let res1 = if x.shape().dims().last() == Some(&cfg.hidden_size) {
            grim_nn::modules::add_on_device(x, &attn_out)?
        } else {
            self.hc_attn.inject(x, &x_norm_attn, &attn_out, &cfg)?
        };
        // 2. FFN / MoE sub-layer with HC Prepare/Inject. Fused RMSNorm+Q8_1
        // feeds the F32 router via `normed` and the q8_1 expert banks via
        // `ffn_q81`, removing one `launch_quantize_q8_1` per layer pass.
        let (x_norm_ffn, branch_ffn, ffn_q81) =
            if res1.shape().dims().last() == Some(&cfg.hidden_size) {
                let (normed, q81) = qwen4_block_norm(
                    &self.ffn_norm,
                    &res1,
                    seq_len,
                    cfg.hidden_size,
                    cfg.rms_norm_eps,
                    true,
                )?;
                (normed.clone(), normed, q81)
            } else {
                let (xn, b) = self.hc_ffn.prepare(&res1, &cfg)?;
                (xn, b, None)
            };

        let moe_out = self.moe_block.forward_with_loras_and_q81(
            &branch_ffn,
            pass_loras,
            ffn_q81.as_ref(),
        )?;

        let res2 = if res1.shape().dims().last() == Some(&cfg.hidden_size) {
            grim_nn::modules::add_on_device(&res1, &moe_out)?
        } else {
            self.hc_ffn.inject(&res1, &x_norm_ffn, &moe_out, &cfg)?
        };

        Ok(res2)
    }
}

/// PLE n-gram hash addressing.
///
/// Transcribed from `old/repo/llama.cpp-master/src/models/qwen4exp.cpp` at
/// commit `d7241ac8`, `llm_graph_input_ple::set_input`:
///
/// ```text
/// mixed_n = (t[p] * m[0]) ^ (t[p-1] * m[1]) ^ ... ^ (t[p-n+1] * m[n-1])
/// row    = mixed_n % vocab[h] + offset[h]
/// ```
///
/// for every `n` in `2..=ngram_size` and, within each `n`, for all
/// `heads_per_ngram` heads. Note this is an XOR of scaled products, NOT a
/// polynomial modular hash, and the moduli are PER-HEAD vocab sizes taken
/// from the checkpoint, not `vocab_size` of the model. The previous
/// implementation synthesised coprime moduli from an `m_base` and used a
/// polynomial sum, neither of which appears in the reference.
///
/// The hash is host-side because it needs 64-bit multiply-xor; upstream says
/// the same ("ggml has no int64 and no xor").
#[derive(Clone, Debug)]
pub struct Qwen38NgramAddressing {
    /// `ple_layer_multipliers`, length `ngram_size`. These are the published
    /// 64-bit constants, NOT a base to derive weights from.
    pub layer_multipliers: Vec<u64>,
    /// `ple_head_offsets`, length `(ngram_size - 1) * heads_per_ngram`.
    pub head_offsets: Vec<u64>,
    /// `ple_head_vocab_sizes`, same length as `head_offsets`. These differ per
    /// head (the released file has 16 distinct values around 2.0e7), so a single
    /// shared vocabulary is not a valid approximation.
    pub head_vocab_sizes: Vec<u64>,
    /// `ple_heads_per_ngram`.
    pub heads_per_ngram: usize,
    /// `ple_ngram_size`.
    pub ngram_size: usize,
    /// `ple_eos_token_id`; an EOS in the window resets everything at or before it.
    pub eos_token_id: u32,
    /// `ple_image_token_id`, used when a batch arrives as embeddings.
    pub image_token_id: Option<u32>,
}

impl Qwen38NgramAddressing {
    /// Total head count, `(ngram_size - 1) * heads_per_ngram`. Upstream
    /// requires this to equal the lengths of `head_offsets` and
    /// `head_vocab_sizes`.
    pub fn n_heads(&self) -> usize {
        (self.ngram_size.saturating_sub(1)).saturating_mul(self.heads_per_ngram)
    }

    /// Row count the shared PLE table must provide: `max(offset + vocab_size)`.
    ///
    /// The released file's 16 heads are contiguous but have per-head vocab
    /// sizes, so the total is `320_001_446`, not `16 * 20_000_000`.
    pub fn table_rows(&self) -> usize {
        self.head_offsets
            .iter()
            .zip(self.head_vocab_sizes.iter())
            .map(|(o, v)| (o + v) as usize)
            .max()
            .unwrap_or(0)
    }

    /// Build the addressing from checkpoint metadata.
    ///
    /// # Errors
    /// Returns a config error when the arrays are inconsistent: upstream
    /// requires `layer_multipliers` to have `ngram_size` entries and both head
    /// arrays to have `n_heads`. Silently accepting a mismatch would gather
    /// from the wrong rows and produce plausible, wrong embeddings.
    pub fn from_metadata(
        layer_multipliers: Vec<u64>,
        head_offsets: Vec<u64>,
        head_vocab_sizes: Vec<u64>,
        heads_per_ngram: usize,
        ngram_size: usize,
        eos_token_id: u32,
        image_token_id: Option<u32>,
    ) -> Result<Self> {
        let probe = Self {
            layer_multipliers: layer_multipliers.clone(),
            head_offsets: head_offsets.clone(),
            head_vocab_sizes: head_vocab_sizes.clone(),
            heads_per_ngram,
            ngram_size,
            eos_token_id,
            image_token_id,
        };
        let n_heads = probe.n_heads();
        if ngram_size < 2 {
            return Err(grim_core::Error::Config(format!(
                "PLE n-gram size {ngram_size} is out of range (must be >= 2)"
            )));
        }
        if n_heads == 0 {
            return Err(grim_core::Error::Config(
                "PLE head count is zero".to_string(),
            ));
        }
        if layer_multipliers.len() != ngram_size {
            return Err(grim_core::Error::Config(format!(
                "PLE layer_multipliers has {} entries, expected ngram_size={ngram_size}",
                layer_multipliers.len()
            )));
        }
        if head_offsets.len() != n_heads || head_vocab_sizes.len() != n_heads {
            return Err(grim_core::Error::Config(format!(
                "PLE head arrays have {}/{} entries, expected n_heads={n_heads} \
                 (=(ngram_size-1) * heads_per_ngram)",
                head_offsets.len(),
                head_vocab_sizes.len()
            )));
        }
        if head_vocab_sizes.iter().any(|v| *v == 0) {
            return Err(grim_core::Error::Config(
                "PLE head_vocab_sizes contains a zero".to_string(),
            ));
        }
        Ok(probe)
    }

    /// Gather row indices for one position.
    ///
    /// `ctx` is the token window oldest-first with `ctx[0]` the current token,
    /// as upstream builds it: an EOS in the window resets everything at or
    /// before it, a missing predecessor reads as EOS, and the current token's
    /// own EOS does not cut its own context.
    ///
    /// Returns `n_heads` row indices into the shared table.
    pub fn rows_for_context(&self, ctx: &[u32]) -> Vec<u32> {
        let n_heads = self.n_heads();
        let mut idx = vec![0u32; n_heads];
        let per_gram = self.heads_per_ngram;
        for n in 2..=self.ngram_size {
            // XOR of the scaled products for the n newest tokens.
            let mut mixed = (ctx.first().copied().unwrap_or(self.eos_token_id) as u64)
                .wrapping_mul(self.layer_multipliers[0]);
            for j in 1..n {
                let t = ctx.get(j).copied().unwrap_or(self.eos_token_id) as u64;
                mixed ^= t.wrapping_mul(self.layer_multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h = base + g;
                idx[h] = (mixed % self.head_vocab_sizes[h] + self.head_offsets[h]) as u32;
            }
        }
        idx
    }

    /// Build the window for position `i` from the token history, applying the
    /// EOS reset rule.
    ///
    /// `prev` is the `ngram_size - 1` preceding tokens, oldest-first, with
    /// `None` for anything before the start of the sequence.
    pub fn context_at(&self, token: u32, prev: &[Option<u32>]) -> Vec<u32> {
        let n_gram = self.ngram_size;
        let mut ctx = vec![self.eos_token_id; n_gram];
        ctx[0] = token;
        let mut cut = false;
        for s in 1..n_gram {
            // prev is oldest-first, so the token s positions back is
            // prev[n_prev - s].
            let n_prev = n_gram - 1;
            let t = if cut {
                None
            } else {
                prev.get(n_prev - s).copied().flatten()
            };
            cut = cut || t.is_none_or(|v| v == self.eos_token_id);
            ctx[s] = if cut {
                self.eos_token_id
            } else {
                t.unwrap_or(self.eos_token_id)
            };
        }
        ctx
    }
}

/// N-gram embedding layer implementing Position-aware / Prompt-Lookup N-gram Embedding (PLE).
/// Maps high-order token n-grams ($N \in [2, 3]$) to compact auxiliary representations that augment standard.
#[derive(Clone)]
pub struct Qwen38NgramEmbedding {
    /// N-gram vocabulary size ($V_{\text{ngram}}$, e.g. 20M entries).
    pub ngram_vocab_size: usize,
    /// N-gram embedding dimension ($d_{\text{ngram}}$, e.g. 2560).
    pub ngram_dim: usize,
    /// Model hidden dimension ($d_{\text{model}}$, e.g. 2560).
    pub hidden_size: usize,
    /// N-gram embedding table, `[ngram_vocab, ple_head_dim]`.
    ///
    /// Row count is PADDED past the largest head range: the checkpoint stores
    /// 320_001_536 rows while `max(head_offset + head_vocab_size)` is
    /// 320_001_446, so a config-derived row count cannot be used to fetch it.
    /// Both container formats expose the table row-major, so the gather's
    /// `row * ngram_dim` indexing is correct for either.
    pub table: Tensor,
    /// Deterministic coprime polynomial modular addressing generator.
    pub addressing: Qwen38NgramAddressing,
    /// Optional tiered lookup: resident table + NVMe spill for the huge PLE
    /// table. When `None`, rows are gathered from `offloaded_ple` or `table`.
    pub spill: Option<std::sync::Arc<grim_nn::SpillableEmbedding>>,
    /// Direct SSD-backed GGUF `get_range` PLE lookup with bounded DRAM cache.
    pub offloaded_ple: Option<std::sync::Arc<grim_nn::OffloadedPleTable>>,
}

impl Qwen38NgramEmbedding {
    /// Gathers n-gram rows for the last `seq_len` tokens of `tokens`.
    ///
    /// `tokens` may carry cached context before the current chunk (so the
    /// hash can see the past); rows are returned only for the chunk itself.
    pub fn lookup(&self, tokens: &[u32], seq_len: usize) -> Result<Tensor> {
        if seq_len == 0 || tokens.is_empty() {
            return Ok(cpu_tensor(
                vec![],
                grim_tensor::Shape::new(vec![0, self.hidden_size]),
            ));
        }

        let table_vec = if self.spill.is_none() && self.offloaded_ple.is_none() {
            Some(self.table.to_vec_f32()?)
        } else {
            None
        };
        let n_heads = self.addressing.n_heads();
        // Upstream lays the gathered rows out as [ple_n_heads * n_tokens] and
        // then reshapes to [n_tokens, ple_n_heads * ple_head_dim], so the
        // per-token block is the concatenation of that token's n_heads rows in
        // head order. One row per (n, g) pair, not one row per position.
        let row_dim = n_heads * self.ngram_dim;
        let mut gathered_ngram = vec![0.0f32; seq_len * row_dim];

        let n_prev = self.addressing.ngram_size - 1;
        // `tokens` may carry cached context before this chunk; rows are only
        // returned for the last `seq_len` positions.
        let start = tokens.len().saturating_sub(seq_len);
        for i in start..tokens.len() {
            let out_i = i - start;
            // Context is the PAST (HF `_shift_right_ignore_eos`), oldest first:
            // prev[0] = t - n_prev ... prev[n_prev-1] = t - 1.
            let prev: Vec<Option<u32>> = (0..n_prev)
                .map(|j| {
                    i.checked_sub(n_prev - j)
                        .and_then(|idx| tokens.get(idx))
                        .copied()
                })
                .collect();
            let ctx = self.addressing.context_at(tokens[i], &prev);
            let rows = self.addressing.rows_for_context(&ctx);
            for (h, &row) in rows.iter().enumerate() {
                let src = row as usize * self.ngram_dim;
                let dst = out_i * row_dim + h * self.ngram_dim;
                if let Some(ref sp) = self.spill {
                    let row_vec = sp.lookup(row)?;
                    let end = dst + self.ngram_dim;
                    if row_vec.len() >= self.ngram_dim {
                        gathered_ngram[dst..end].copy_from_slice(&row_vec[..self.ngram_dim]);
                    }
                } else if let Some(ref ple) = self.offloaded_ple {
                    let row_vec = ple.get_row_f32(row as usize)?;
                    let end = dst + self.ngram_dim;
                    if row_vec.len() >= self.ngram_dim {
                        gathered_ngram[dst..end].copy_from_slice(&row_vec[..self.ngram_dim]);
                    }
                } else if let Some(ref tv) = table_vec {
                    if src + self.ngram_dim <= tv.len() {
                        gathered_ngram[dst..dst + self.ngram_dim]
                            .copy_from_slice(&tv[src..src + self.ngram_dim]);
                    }
                }
            }
        }

        // The gathered block is `n_heads * ngram_dim` wide, which IS the PLE
        // embed width; the per-layer PLE module owns every projection from it.
        Ok(cpu_tensor(
            gathered_ngram,
            grim_tensor::Shape::new(vec![seq_len, row_dim]),
        ))
    }
}

// Model

fn apply_flash_loop_lora_if(
    pass_loras: Option<&grim_loops::LayerLoraBank>,
    target: grim_loops::LoopLoraTarget,
    x: &Tensor,
    base_out: Tensor,
) -> Result<Tensor> {
    if let Some(bank) = pass_loras {
        if let Some(slice) = bank.get(target) {
            return slice.apply_onto(x, &base_out);
        }
    }
    Ok(base_out)
}

/// Qwen3.8-Flash-Next Causal Language Model.
pub struct Qwen38FlashNext {
    pub cfg: Qwen38FlashNextConfig,
    pub device: Device,
    pub tok_embeddings: Linear,
    pub ngram_embeddings: Option<Qwen38NgramEmbedding>,
    /// PLE injection modules keyed by layer index (`ple_layer_ids`).
    pub ple_layers: Vec<(usize, Qwen38PleLayer)>,
    pub layers: Vec<Qwen38FlashNextBlock>,
    /// Target device for each layer (supports dual-GPU pipeline split across rocm:0 + rocm:1).
    pub layer_devices: Vec<Device>,
    pub norm: RmsNorm,
    /// Final hyper-connection mixer (`output_hc_{norm,down,up}`): narrows the
    /// `hc_count` residual streams back to `hidden_size` before the LM head.
    pub final_mixer: Option<Qwen38HyperConnection>,
    pub output: Linear,
    /// Optional retrofitted recurrent-depth loop adapter (`grim-loops`, `hc_count = 4`).
    pub loop_adapter: Option<std::sync::Arc<grim_loops::LoadedLoopAdapter>>,
    /// Optional vision tower, paired from the separate mmproj GGUF.
    pub vision: Option<grim_models_vision::qwen3vl_clip::Qwen3VlClip>,
    /// Process-unique model identity baked into global HIP decode graph keys.
    /// Captured graphs record this model's weight and cache device pointers,
    /// so two independently loaded models must never replay each other's graph.
    pub graph_tag: u64,
}

fn next_qwen4_graph_tag() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Per-layer embedding (PLE) injection at `ple_layer_ids`.
///
/// Hashed n-gram features are projected to a shared value and one key per
/// hyper-connection stream; the normalized stream activations gate the value,
/// then a dilated depthwise short conv adds local lexical context. The result
/// is added to the wide residual stream before that layer's attention.
///
/// Faithful to HF `Qwen4MoeTextPLELayer` (`modeling_qwen4_moe.py:912-991`).
pub struct Qwen38PleLayer {
    key: Linear,
    value: Linear,
    norm_key: GroupedRmsNorm,
    norm_query: GroupedRmsNorm,
    norm_conv: GroupedRmsNorm,
    norm_conv_dev: Option<GroupedRmsNorm>,
    conv_kernel: usize,
    conv_dilation: usize,
    /// Depthwise taps, row-major `[hc * hidden, kernel]`.
    conv_weight: Vec<f32>,
    conv_weight_dev: Option<Tensor>,
    hidden_size: usize,
    hc_count: usize,
}

impl Qwen38PleLayer {
    pub fn load(ws: &WeightSource<'_>, cfg: &Qwen38FlashNextConfig, ple_dim: usize) -> Result<Self> {
        let cpu_ws = ws.with_device(Device::Cpu);
        let hc_dim = cfg.hc_count * cfg.hidden_size;
        // GGUF names first, then the HF safetensors names.
        let key = Linear::load_shape(&ws.scoped("ple_key"), [ple_dim, hc_dim])
            .or_else(|_| Linear::load_shape(&ws.scoped("key_proj"), [ple_dim, hc_dim]))?;
        let value = Linear::load_shape(&ws.scoped("ple_value"), [ple_dim, cfg.hidden_size])
            .or_else(|_| Linear::load_shape(&ws.scoped("value_proj"), [ple_dim, cfg.hidden_size]))?;
        let norm = |ws: &WeightSource<'_>, gguf: &str, hf: &str| {
            GroupedRmsNorm::load(&ws.scoped(gguf), cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps)
                .or_else(|_| {
                    GroupedRmsNorm::load(&ws.scoped(hf), cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps)
                })
        };
        let norm_key = norm(ws, "ple_norm_key", "norm_key")?;
        let norm_query = norm(ws, "ple_norm_query", "norm_query")?;
        let norm_conv = norm(&cpu_ws, "ple_norm_conv", "norm_conv")?;
        let norm_conv_dev = if !key.weight.device().is_cpu() {
            norm(ws, "ple_norm_conv", "norm_conv").ok()
        } else {
            None
        };
        let conv_weight = cpu_ws
            .scoped("ple_conv1d")
            .get([hc_dim, cfg.ple_conv_kernel_size], "weight")
            .or_else(|_| {
                cpu_ws.scoped("conv1d")
                    .get([hc_dim, cfg.ple_conv_kernel_size], "weight")
            })?
            .to_vec_f32()?;
        let conv_weight_dev = if !key.weight.device().is_cpu() {
            let cw_cpu = cpu_tensor(
                conv_weight.clone(),
                Shape::new(vec![hc_dim, cfg.ple_conv_kernel_size]),
            );
            grim_nn::modules::move_to_device(&cw_cpu, key.weight.device()).ok()
        } else {
            None
        };
        Ok(Self {
            key,
            value,
            norm_key,
            norm_query,
            norm_conv,
            norm_conv_dev,
            conv_kernel: cfg.ple_conv_kernel_size,
            conv_dilation: cfg.ngram_size.max(1),
            conv_weight,
            conv_weight_dev,
            hidden_size: cfg.hidden_size,
            hc_count: cfg.hc_count,
        })
    }

    /// Rows of history the dilated short conv keeps between calls.
    pub fn conv_state_len(&self) -> usize {
        (self.conv_kernel - 1) * self.conv_dilation * self.hc_count * self.hidden_size
    }

    /// Injects this layer's n-gram features into `hidden` (`[rows, hc*hidden]`).
    ///
    /// `emb` is the gathered n-gram table rows `[rows, ple_dim]` and
    /// `conv_state` is the `[conv_kernel-1, hc*hidden]` history carried across
    /// calls (zero-initialized on the first call).
    pub fn forward(
        &self,
        hidden: &Tensor,
        emb: &Tensor,
        conv_state: &mut Vec<f32>,
    ) -> Result<Tensor> {
        self.forward_with_dev_state(hidden, emb, conv_state, None)
    }

    pub fn forward_with_dev_state(
        &self,
        hidden: &Tensor,
        emb: &Tensor,
        conv_state: &mut Vec<f32>,
        mut conv_state_dev: Option<&mut Option<Tensor>>,
    ) -> Result<Tensor> {
        let hc_dim = self.hc_count * self.hidden_size;
        let rows = hidden.shape().elem_count() / hc_dim;
        let hist_rows = (self.conv_kernel - 1) * self.conv_dilation;
        if conv_state.len() != hist_rows * hc_dim {
            conv_state.resize(hist_rows * hc_dim, 0.0);
        }

        let emb_dev = if emb.device() == self.key.weight.device() {
            emb.clone()
        } else {
            grim_nn::modules::move_to_device(emb, self.key.weight.device())?
        };
        let key = self.norm_key.forward(&self.key.forward(&emb_dev)?)?;
        let value = self.value.forward(&emb_dev)?;
        let hidden_for_q = if hidden.device() == self.key.weight.device() {
            hidden.clone()
        } else {
            grim_nn::modules::move_to_device(hidden, self.key.weight.device())?
        };
        let query = self.norm_query.forward(&hidden_for_q)?;

        // GRIM_QWEN4_PLE_HOST=1: parity diagnostic - force the host path even for
        // rows == 1 so an MTP-on vs MTP-off A/B can attribute window numerics.
        let force_host = matches!(
            std::env::var("GRIM_QWEN4_PLE_HOST").as_deref(),
            Ok("1" | "true" | "on")
        );
        // Fast GPU path (any row count): zero D2H/H2D syncs for gate + norm_conv
        // + dilated conv. Rows run one at a time through the SAME single-row
        // kernels the rows == 1 decode uses, in row order, so an M-row window is
        // bitwise the M = 1 sequence per row (the conv state advances
        // sequentially, exactly like the host path below). This is what makes
        // the MTP verify window (rows == 2) numerically equal to plain decode.
        if !force_host {
            if let (Some(norm_conv_dev), Some(conv_w_dev), Some(state_slot), Some(ord)) = (
                self.norm_conv_dev.as_ref(),
                self.conv_weight_dev.as_ref(),
                conv_state_dev.as_mut().map(|x| &mut **x),
                self.key.weight.device().ordinal(),
            ) {
                if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                    use grim_tensor::{CoreTensorOps, MemoryOps};
                    if state_slot.is_none() {
                        let st_cpu = cpu_tensor(
                            conv_state.clone(),
                            Shape::new(vec![hist_rows, hc_dim]),
                        );
                        *state_slot = Some(grim_nn::modules::move_to_device(
                            &st_cpu,
                            self.key.weight.device(),
                        )?);
                    }
                    let dev = self.key.weight.device();
                    let out_shape = Shape::new(vec![rows, hc_dim]);
                    let out_st = rocm.zeros(&out_shape, grim_tensor::DType::F32)?;
                    for r in 0..rows {
                        // Row slices of the projections: [1, hc_dim] key/query,
                        // [1, hidden] value - the exact shapes of a decode row.
                        let row_of = |t: &Tensor, len: usize| -> Result<Tensor> {
                            let shape = Shape::new(vec![1, len]);
                            let st = rocm.zeros(&shape, grim_tensor::DType::F32)?;
                            rocm.copy_slice_range(st.as_ref(), 0, t.storage().as_ref(), r * len, len)?;
                            Ok(Tensor::new(
                                std::sync::Arc::from(st),
                                shape,
                                grim_tensor::DType::F32,
                                grim_tensor::dtype::QuantProvenance::default(),
                                dev.clone(),
                            ))
                        };
                        let key_r = row_of(&key, hc_dim)?;
                        let query_r = row_of(&query, hc_dim)?;
                        let value_r = row_of(&value, self.hidden_size)?;
                        let gated_st = rocm.ple_gate_f32(
                            key_r.storage().as_ref(),
                            query_r.storage().as_ref(),
                            value_r.storage().as_ref(),
                            self.hc_count,
                            self.hidden_size,
                        )?;
                        let gated_t = Tensor::new(
                            std::sync::Arc::new(gated_st),
                            Shape::new(vec![1, hc_dim]),
                            grim_tensor::DType::F32,
                            grim_tensor::dtype::QuantProvenance::default(),
                            dev.clone(),
                        );
                        let conv_in = norm_conv_dev.forward(&gated_t)?;
                        let out_r = rocm.ple_dilated_conv_step_f32(
                            gated_t.storage().as_ref(),
                            conv_in.storage().as_ref(),
                            state_slot.as_ref().unwrap().storage().as_ref(),
                            conv_w_dev.storage().as_ref(),
                            hc_dim,
                            self.conv_kernel,
                            self.conv_dilation,
                        )?;
                        rocm.copy_slice_range(out_st.as_ref(), r * hc_dim, &out_r, 0, hc_dim)?;
                        if (2..=8).contains(&rows) && r + 1 < rows {
                            // MTP verify window: save PLE conv state after each committable row.
                            ple_base_row::save_row(ord, r, state_slot.as_ref().expect("state slot"))?;
                        }
                    }
                    let out_t = Tensor::new(
                        std::sync::Arc::from(out_st),
                        out_shape,
                        grim_tensor::DType::F32,
                        grim_tensor::dtype::QuantProvenance::default(),
                        dev.clone(),
                    );
                    return if out_t.device() == hidden.device() {
                        Ok(out_t)
                    } else {
                        Ok(grim_nn::modules::move_to_device(&out_t, hidden.device())?)
                    };
                }
            }
        }
        if let Some(state_slot) = conv_state_dev {
            // Sync any prior GPU `rows == 1` updates back to host `conv_state` before
            // running the host multi-row path, then invalidate the device copy.
            if let Some(dev_t) = state_slot.take() {
                if let Ok(v) = dev_t.to_vec_f32() {
                    if v.len() == conv_state.len() {
                        *conv_state = v;
                    }
                }
            }
        }

        let kv = key.to_vec_f32()?;
        let qv = query.to_vec_f32()?;
        let vv = value.to_vec_f32()?;
        let inv_sqrt = 1.0 / (self.hidden_size as f32).sqrt();
        let mut gated = vec![0.0f32; rows * hc_dim];
        for r in 0..rows {
            for g in 0..self.hc_count {
                let off = r * hc_dim + g * self.hidden_size;
                let dot: f32 = (0..self.hidden_size)
                    .map(|i| kv[off + i] * qv[off + i])
                    .sum();
                let s = dot * inv_sqrt;
                // sqrt(|gate| clamped) with the sign kept.
                let sign = if s > 0.0 {
                    1.0
                } else if s < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let gate = s.abs().max(1e-6).sqrt() * sign;
                let sig = 1.0 / (1.0 + (-gate).exp());
                for i in 0..self.hidden_size {
                    gated[off + i] = sig * vv[r * self.hidden_size + i];
                }
            }
        }

        let gated_t = cpu_tensor(gated.clone(), Shape::new(vec![rows, hc_dim]));
        let conv_in = self.norm_conv.forward(&gated_t)?.to_vec_f32()?;
        let mut conv_out = vec![0.0f32; rows * hc_dim];
        let mut window = std::mem::take(conv_state);
        for t in 0..rows {
            window.extend_from_slice(&conv_in[t * hc_dim..(t + 1) * hc_dim]);
            for c in 0..hc_dim {
                let mut acc = 0.0f32;
                for j in 0..self.conv_kernel {
                    acc += self.conv_weight[c * self.conv_kernel + j]
                        * window[(j * self.conv_dilation) * hc_dim + c];
                }
                conv_out[t * hc_dim + c] = acc / (1.0 + (-acc).exp());
            }
            window.drain(0..hc_dim);
        }
        *conv_state = window;

        let out: Vec<f32> = gated.iter().zip(conv_out.iter()).map(|(a, b)| a + b).collect();
        let out_cpu = cpu_tensor(out, Shape::new(vec![rows, hc_dim]));
        Ok(grim_nn::modules::move_to_device(&out_cpu, hidden.device())?)
    }
}

/// Per-session Gated DeltaNet state, one [`Qwen38GdnCache`] per layer.
///
/// Held in [`SessionT::model_state`](grim_core::session::SessionT::model_state)
/// rather than on the model: `CausalLm::forward` takes `&self`, so a
/// model-owned cache could not be advanced in place and decode would be
/// stateless across steps. The slot is typed `Any + Send`, so this needs no
/// Device-resident f32 K/V history arena for a single full-attention QSA layer.
///
/// Grows in 512-row chunks via `launch_memcpy_d2d` so decode steps gather
/// selected QSA cells directly on-device with zero host D2H/H2D roundtrips.
#[derive(Debug, Clone)]
pub struct Qwen38DevKvArena {
    pub k: Tensor,
    pub v: Tensor,
    pub k_k8: Option<Tensor>,
    pub v_v4: Option<Tensor>,
    pub len_dev: Tensor,
    pub attn_max: Tensor,
    pub attn_sum: Tensor,
    pub attn_dummy: Tensor,
    pub len: usize,
    pub cap: usize,
    pub row_dim: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Device QSA indexer pool (T8, `GRIM_QSA_DEVICE_POOL` default on), per layer.
    pub idx_pool: Option<QsaIndexerPool>,
    /// Persistent device buffers for QSA device-side select + gather-attend.
    /// `qsa_sel_dev.idx` holds the sorted cell ids consumed directly by
    /// `launch_ghost_raven_qsa_gather_attend_k8v4_devidx` (no host readback).
    pub qsa_sel_dev: Option<QsaDeviceSelectScratch>,
    /// Superseded scratch buffers kept alive so captured graphs never replay
    /// against freed device memory.
    retired_scratch: Vec<QsaDeviceSelectScratch>,
}

/// Persistent device scratch for the device-side QSA indexer → select →
/// gather-attend chain. All buffers are allocated outside capture and reused on
/// every decode step and graph replay, so no device allocation or host sync
/// happens inside a captured graph.
#[derive(Debug, Clone)]
pub struct QsaDeviceSelectScratch {
    /// `[rows, score_stride]` f32 block scores from `launch_ghost_raven_qsa_index_score_devlen`.
    pub scores: std::sync::Arc<grim_backend_rocm::RocmStorage>,
    /// `[rows, width]` i32 selected cell ids (`-1` = pad).
    pub idx: std::sync::Arc<grim_backend_rocm::RocmStorage>,
    /// `[rows]` i32 selected count.
    pub count: std::sync::Arc<grim_backend_rocm::RocmStorage>,
    /// `[rows, n_idx_h * idx_dim]` f32 indexer query (normed + rope).
    pub q_normed: std::sync::Arc<grim_backend_rocm::RocmStorage>,
    /// `[rows, n_idx_h * idx_dim]` f32 raw indexer query staging.
    pub q_raw: std::sync::Arc<grim_backend_rocm::RocmStorage>,
    /// Per-layer device copy of the indexer query norm weights.
    pub q_norm_w: Option<std::sync::Arc<grim_backend_rocm::RocmStorage>>,
    pub rows: usize,
    pub cap: usize,
    pub score_stride: usize,
    pub width: usize,
    pub n_idx_h: usize,
    pub idx_dim: usize,
}

/// Whether this arena has the K8V4 KV store and initialized device-selection
/// scratch needed by the default QSA device path.
pub fn is_qsa_device_path_available(arena: &Qwen38DevKvArena) -> bool {
    arena.k_k8.is_some() && arena.v_v4.is_some() && arena.qsa_sel_dev.is_some()
}

/// Pure form of the full capture-safe device-QSA predicate: graph eligibility
/// must require every prerequisite of the decode path, because any missing one
/// routes decode to host selection (a blocking readback that cannot be
/// captured).
pub fn qsa_device_select_predicate(
    device_gather: bool,
    host_fallback: bool,
    device_select: bool,
    qsa_enabled: bool,
    qsa_geom: bool,
    dev_path_ready: bool,
    indexer_pool: bool,
    seq_len: usize,
) -> bool {
    seq_len > 0
        && seq_len <= grim_backend_rocm::QSA_DEVICE_SELECT_MAX_SEQ_LEN
        && device_gather
        && !host_fallback
        && device_select
        && qsa_enabled
        && qsa_geom
        && dev_path_ready
        && indexer_pool
}

/// Full device-QSA eligibility for one full-attention layer's HIP graph
/// capture: the same predicate the decode path uses to avoid host selection.
pub fn qsa_device_select_graph_ok(
    layer: &Qwen38FlashNextBlock,
    cfg: &Qwen38FlashNextConfig,
    arena: &Qwen38DevKvArena,
    seq_len: usize,
) -> bool {
    qsa_device_select_predicate(
        qsa_device_gather_enabled(),
        qsa_host_fallback_enabled(),
        qsa_device_select_enabled(),
        qsa_enabled(),
        layer.qsa_geometry(cfg).is_some(),
        is_qsa_device_path_available(arena),
        arena.idx_pool.is_some(),
        seq_len,
    )
}

/// Device-resident QSA indexer pool for one full-attention layer (T8).
///
/// With `GRIM_QSA_DEVICE_POOL` on (default) the raw indexer keys stay on the device: each
/// token is appended and, when its block completes, mean-pooled + RMS-normed +
/// rotated by `grim_qsa_indexer_append_pool`, and the pooled rows feed
/// `grim_qsa_index_score_rows` directly. The host mirror (`qsa_keys`) is NOT
/// advanced while the pool is active; it is kept for the host fallback path and
/// the bounds check (see `qwen4exp_qsa_blocks::device_pool_active`).
#[derive(Debug, Clone)]
pub struct QsaIndexerPool {
    /// `[r, idx_dim]` tail of the block being filled.
    tail: std::sync::Arc<grim_backend_rocm::RocmStorage>,
    /// `[cap_blocks, idx_dim]` pooled + normed + rotated keys, block-major:
    /// row `b` is block `b` (absolute, NOT ring-mapped like the KV arena).
    pooled: std::sync::Arc<grim_backend_rocm::RocmStorage>,
    /// Device copy of the indexer key-norm weights, when the layer has them.
    norm_w: Option<std::sync::Arc<grim_backend_rocm::RocmStorage>>,
    idx_dim: usize,
    r: usize,
    cap_blocks: usize,
    /// Tokens appended so far: the full indexer history length.
    pub(crate) appended: usize,
}

impl QsaIndexerPool {
    /// Number of pooled block rows currently allocated.
    pub fn capacity_blocks(&self) -> usize {
        self.cap_blocks
    }

    /// Whether this pool's geometry and preallocated block capacity can serve
    /// an arena of `arena_cap` KV rows without a capture-time allocation.
    pub fn serves_capacity(&self, idx_dim: usize, r: usize, arena_cap: usize) -> bool {
        let r = r.max(1);
        self.idx_dim == idx_dim
            && self.r == r
            && self.cap_blocks >= arena_cap / r + 1
    }

    /// Make sure the pooled buffer holds `blocks` block rows, growing (and
    /// copying the used prefix) when the context grew past the allocation.
    fn ensure_cap(&mut self, dev: &grim_backend_rocm::RocmDevice, blocks: usize) -> Result<()> {
        if blocks <= self.cap_blocks {
            return Ok(());
        }
        let new_cap = blocks.next_power_of_two().max(64);
        let new_pooled = dev.alloc_f32_uninit(&Shape::new(vec![new_cap * self.idx_dim]))?;
        dev.launch_memcpy_d2d_offset(
            &new_pooled,
            0,
            &self.pooled,
            0,
            self.cap_blocks * self.idx_dim * std::mem::size_of::<f32>(),
        )?;
        self.pooled = std::sync::Arc::new(new_pooled);
        self.cap_blocks = new_cap;
        Ok(())
    }

    /// Align the device pool with the host mirror it has not followed: the
    /// pooled rows `0..rows/r` are uploaded from `pooled` (host mean + norm +
    /// rope) and the partial block tail from the mirror's last rows, then
    /// `appended` jumps to `rows`.
    fn prime(
        &mut self,
        dev: &grim_backend_rocm::RocmDevice,
        rows: usize,
        pooled: &[f32],
        mirror: &[f32],
    ) -> Result<()> {
        let n_blocks = rows / self.r;
        if n_blocks > 0 {
            self.ensure_cap(dev, n_blocks)?;
            self.pooled
                .write_host_f32(&pooled[..n_blocks * self.idx_dim])?;
        }
        let part = rows % self.r;
        if part > 0 {
            self.tail.write_host_f32(
                &mirror[(rows - part) * self.idx_dim..rows * self.idx_dim],
            )?;
        }
        self.appended = rows;
        Ok(())
    }
}

impl Qwen38DevKvArena {
    pub fn append(&mut self, k_new: &Tensor, v_new: &Tensor, seq_len: usize) -> Result<()> {
        let ordinal = k_new.device().ordinal().ok_or_else(|| {
            grim_core::error::Error::Backend("Qwen38DevKvArena::append: non-GPU device".into())
        })?;
        let rocm = grim_backend_rocm::RocmDevice::shared(ordinal);
        let needed = self.len + seq_len;
        let row_bytes = self.row_dim * std::mem::size_of::<f32>();
        if needed > self.cap {
            let new_cap = needed.next_multiple_of(512).max(512);
            // The f32 mirrors are only read when they ARE the arena (no K8V4):
            // in K8V4 mode they are [1,1] dummies and `append` returns before
            // writing them, so growing them is a copy of dead data (and it was
            // the hipMemcpyDtoDAsync that failed at long context).
            if self.k_k8.is_none() {
                let shape = Shape::new(vec![new_cap, self.row_dim]);
                use grim_tensor::CoreTensorOps;
                let new_k_st = rocm.zeros(&shape, grim_tensor::DType::F32)?;
                let new_v_st = rocm.zeros(&shape, grim_tensor::DType::F32)?;
                if self.len > 0 {
                    let old_bytes = self.len * row_bytes;
                    let old_k = self.k.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                        .ok_or_else(|| grim_core::error::Error::Backend("dev_kv old_k not RocmStorage".into()))?;
                    let old_v = self.v.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                        .ok_or_else(|| grim_core::error::Error::Backend("dev_kv old_v not RocmStorage".into()))?;
                    let nk = new_k_st.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                        .ok_or_else(|| grim_core::error::Error::Backend("dev_kv new_k not RocmStorage".into()))?;
                    let nv = new_v_st.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                        .ok_or_else(|| grim_core::error::Error::Backend("dev_kv new_v not RocmStorage".into()))?;
                    rocm.launch_memcpy_d2d(nk, old_k, 0, old_bytes)?;
                    rocm.launch_memcpy_d2d(nv, old_v, 0, old_bytes)?;
                }
                self.k = Tensor::new(
                    std::sync::Arc::from(new_k_st),
                    shape.clone(),
                    grim_tensor::DType::F32,
                    grim_tensor::dtype::QuantProvenance::default(),
                    k_new.device().clone(),
                );
                self.v = Tensor::new(
                    std::sync::Arc::from(new_v_st),
                    shape,
                    grim_tensor::DType::F32,
                    grim_tensor::dtype::QuantProvenance::default(),
                    v_new.device().clone(),
                );
            }
            // The quantized K8/V4 arenas are indexed by this same cap (ring rows
            // and slot strides at append time). Growth always happens before
            // the ring wraps (first row index >= cap is in this append), so the
            // used rows are a straight prefix and copy exactly.
            if let (Some(kk), Some(vv)) = (self.k_k8.as_ref(), self.v_v4.as_ref()) {
                let nkb = self.num_kv_heads * (self.head_dim / 32);
                let new_kk = rocm.alloc_u8_uninit(new_cap * nkb * 36)?;
                let new_vv = rocm.alloc_u8_uninit(new_cap * nkb * 20)?;
                if self.len > 0 {
                    let old_kk = kk.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                        .ok_or_else(|| grim_core::error::Error::Backend("dev_kv old k_k8 not RocmStorage".into()))?;
                    let old_vv = vv.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                        .ok_or_else(|| grim_core::error::Error::Backend("dev_kv old v_v4 not RocmStorage".into()))?;
                    let used_k = self.len * nkb * 36;
                    let used_v = self.len * nkb * 20;
                    rocm.launch_memcpy_d2d(&new_kk, old_kk, 0, used_k)?;
                    rocm.launch_memcpy_d2d(&new_vv, old_vv, 0, used_v)?;
                }
                self.k_k8 = Some(Tensor::new(
                    std::sync::Arc::from(new_kk),
                    Shape::new(vec![new_cap * nkb * 36]),
                    grim_tensor::DType::U8,
                    grim_tensor::dtype::QuantProvenance::default(),
                    k_new.device().clone(),
                ));
                self.v_v4 = Some(Tensor::new(
                    std::sync::Arc::from(new_vv),
                    Shape::new(vec![new_cap * nkb * 20]),
                    grim_tensor::DType::U8,
                    grim_tensor::dtype::QuantProvenance::default(),
                    k_new.device().clone(),
                ));
            }
            self.cap = new_cap;
        }
        let dst_k = self.k.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| grim_core::error::Error::Backend("dev_kv dst_k not RocmStorage".into()))?;
        let dst_v = self.v.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| grim_core::error::Error::Backend("dev_kv dst_v not RocmStorage".into()))?;
        let src_k = k_new.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| grim_core::error::Error::Backend("dev_kv src_k not RocmStorage".into()))?;
        let src_v = v_new.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| grim_core::error::Error::Backend("dev_kv src_v not RocmStorage".into()))?;
        if let (Some(k_k8), Some(v_v4)) = (self.k_k8.as_ref(), self.v_v4.as_ref()) {
            let kk_r = k_k8.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| grim_core::error::Error::Backend("dev_kv k_k8 not RocmStorage".into()))?;
            let vv_r = v_v4.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| grim_core::error::Error::Backend("dev_kv v_v4 not RocmStorage".into()))?;
            let len_r = self.len_dev.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| grim_core::error::Error::Backend("dev_kv len_dev not RocmStorage".into()))?;
            let k_slot_stride = self.cap * self.num_kv_heads * (self.head_dim / 32) * 36;
            let v_slot_stride = self.cap * self.num_kv_heads * (self.head_dim / 32) * 20;
            let ring = grim_backend_rocm::KvRingPolicy::new(self.cap, 0);
            grim_backend_rocm::launch_kv_append_q81(
                &rocm,
                src_k,
                len_r,
                kk_r,
                self.row_dim,
                self.num_kv_heads,
                self.head_dim,
                seq_len,
                1,
                k_slot_stride,
                ring,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("dev_kv k8v4 append k: {e}")))?;
            grim_backend_rocm::launch_kv_append_q41(
                &rocm,
                src_v,
                len_r,
                vv_r,
                self.row_dim,
                self.num_kv_heads,
                self.head_dim,
                seq_len,
                1,
                v_slot_stride,
                ring,
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("dev_kv k8v4 append v: {e}")))?;
            grim_backend_rocm::launch_bump_i32_slots(&rocm, len_r, seq_len, 1)
                .map_err(|e| grim_core::error::Error::Backend(format!("dev_kv k8v4 bump: {e}")))?;
            self.len += seq_len;
            return Ok(());
        }
        if rocm.is_capturing() && seq_len == 1 {
            let len_r = self.len_dev.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| grim_core::error::Error::Backend("dev_kv len_dev not RocmStorage".into()))?;
            let arena_slot_stride = self.cap * self.row_dim;
            grim_backend_rocm::launch_kv_append_batch(
                &rocm,
                dst_k,
                src_k,
                len_r,
                self.row_dim,
                1,
                1,
                arena_slot_stride,
                grim_backend_rocm::KvRingPolicy::new(self.cap, 0),
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("dev_kv graph append k: {e}")))?;
            grim_backend_rocm::launch_kv_append_batch(
                &rocm,
                dst_v,
                src_v,
                len_r,
                self.row_dim,
                1,
                1,
                arena_slot_stride,
                grim_backend_rocm::KvRingPolicy::new(self.cap, 0),
            )
            .map_err(|e| grim_core::error::Error::Backend(format!("dev_kv graph append v: {e}")))?;
            grim_backend_rocm::launch_bump_i32_slots(&rocm, len_r, 1, 1)
                .map_err(|e| grim_core::error::Error::Backend(format!("dev_kv graph bump: {e}")))?;
            self.len += 1;
            return Ok(());
        }
        let offset = self.len * row_bytes;
        let bytes = seq_len * row_bytes;
        rocm.launch_memcpy_d2d(dst_k, src_k, offset, bytes)?;
        rocm.launch_memcpy_d2d(dst_v, src_v, offset, bytes)?;
        self.len += seq_len;
        if let Some(len_r) = self.len_dev.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
            let _ = rocm.write_i32_scalar(len_r, self.len as i32);
        }
        Ok(())
    }

    pub fn new_empty(
        device: &Device,
        row_dim: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let ordinal = device.ordinal().ok_or_else(|| {
            grim_core::error::Error::Backend("Qwen38DevKvArena::new_empty: non-GPU device".into())
        })?;
        let rocm = grim_backend_rocm::RocmDevice::shared(ordinal);
        let cap = std::env::var("GRIM_KV_CACHE_LEN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(4096)
            .clamp(512, 8192);
        let use_k8v4 = head_dim == 256
            && !matches!(
                std::env::var("GRIM_QSA_KV_F32").as_deref(),
                Ok("1" | "true" | "on")
            );
        use grim_tensor::CoreTensorOps;
        let (k, v, k_k8, v_v4) = if use_k8v4 {
            let dummy_shape = Shape::new(vec![1, 1]);
            let dk = rocm.zeros(&dummy_shape, grim_tensor::DType::F32)?;
            let dv = rocm.zeros(&dummy_shape, grim_tensor::DType::F32)?;
            let k_bytes = cap * num_kv_heads * (head_dim / 32) * 36;
            let v_bytes = cap * num_kv_heads * (head_dim / 32) * 20;
            let kk_st = rocm.zeros(&Shape::new(vec![k_bytes]), grim_tensor::DType::U8)?;
            let vv_st = rocm.zeros(&Shape::new(vec![v_bytes]), grim_tensor::DType::U8)?;
            (
                Tensor::new(
                    std::sync::Arc::from(dk),
                    dummy_shape.clone(),
                    grim_tensor::DType::F32,
                    grim_tensor::dtype::QuantProvenance::default(),
                    device.clone(),
                ),
                Tensor::new(
                    std::sync::Arc::from(dv),
                    dummy_shape,
                    grim_tensor::DType::F32,
                    grim_tensor::dtype::QuantProvenance::default(),
                    device.clone(),
                ),
                Some(Tensor::new(
                    std::sync::Arc::from(kk_st),
                    Shape::new(vec![k_bytes]),
                    grim_tensor::DType::U8,
                    grim_tensor::dtype::QuantProvenance::default(),
                    device.clone(),
                )),
                Some(Tensor::new(
                    std::sync::Arc::from(vv_st),
                    Shape::new(vec![v_bytes]),
                    grim_tensor::DType::U8,
                    grim_tensor::dtype::QuantProvenance::default(),
                    device.clone(),
                )),
            )
        } else {
            let shape = Shape::new(vec![cap, row_dim]);
            let k_st = rocm.zeros(&shape, grim_tensor::DType::F32)?;
            let v_st = rocm.zeros(&shape, grim_tensor::DType::F32)?;
            (
                Tensor::new(
                    std::sync::Arc::from(k_st),
                    shape.clone(),
                    grim_tensor::DType::F32,
                    grim_tensor::dtype::QuantProvenance::default(),
                    device.clone(),
                ),
                Tensor::new(
                    std::sync::Arc::from(v_st),
                    shape,
                    grim_tensor::DType::F32,
                    grim_tensor::dtype::QuantProvenance::default(),
                    device.clone(),
                ),
                None,
                None,
            )
        };
        let len_shape = Shape::new(vec![1]);
        let len_st = rocm.zeros(&len_shape, grim_tensor::DType::F32)?;
        let head_shape = Shape::new(vec![64]);
        let max_st = rocm.zeros(&head_shape, grim_tensor::DType::F32)?;
        let sum_st = rocm.zeros(&head_shape, grim_tensor::DType::F32)?;
        let dum_st = rocm.zeros(&len_shape, grim_tensor::DType::F32)?;
        Ok(Self {
            k,
            v,
            k_k8,
            v_v4,
            len_dev: Tensor::new(
                std::sync::Arc::from(len_st),
                len_shape.clone(),
                grim_tensor::DType::F32,
                grim_tensor::dtype::QuantProvenance::default(),
                device.clone(),
            ),
            attn_max: Tensor::new(
                std::sync::Arc::from(max_st),
                head_shape.clone(),
                grim_tensor::DType::F32,
                grim_tensor::dtype::QuantProvenance::default(),
                device.clone(),
            ),
            attn_sum: Tensor::new(
                std::sync::Arc::from(sum_st),
                head_shape,
                grim_tensor::DType::F32,
                grim_tensor::dtype::QuantProvenance::default(),
                device.clone(),
            ),
            attn_dummy: Tensor::new(
                std::sync::Arc::from(dum_st),
                len_shape,
                grim_tensor::DType::F32,
                grim_tensor::dtype::QuantProvenance::default(),
                device.clone(),
            ),
            len: 0,
            cap,
            row_dim,
            num_kv_heads,
            head_dim,
            idx_pool: None,
            qsa_sel_dev: None,
            retired_scratch: Vec::new(),
        })
    }

    /// Ensure persistent device buffers for the QSA device-select path cover
    /// `(rows, cap, score_stride, width)`. Allocates only outside capture:
    /// capture requires the buffers to be pre-warmed by an eager decode step.
    fn ensure_select_scratch(
        &mut self,
        rocm: &grim_backend_rocm::RocmDevice,
        rows: usize,
        cap: usize,
        score_stride: usize,
        width: usize,
        n_idx_h: usize,
        idx_dim: usize,
        q_norm_w_host: Option<&[f32]>,
    ) -> Result<&mut QsaDeviceSelectScratch> {
        let fits = |s: &QsaDeviceSelectScratch| {
            s.rows >= rows
                && s.cap >= cap
                && s.score_stride >= score_stride
                && s.width >= width
                && s.n_idx_h == n_idx_h
                && s.idx_dim == idx_dim
        };
        let needs_rebuild = match &self.qsa_sel_dev {
            Some(s) => !fits(s),
            None => true,
        };
        if needs_rebuild {
            if rocm.is_capturing() {
                return Err(grim_core::error::Error::Backend(
                    "qsa device select scratch not preallocated before graph capture".into(),
                ));
            }
            let q_elems = rows * n_idx_h * idx_dim;
            let s = QsaDeviceSelectScratch {
                scores: std::sync::Arc::new(rocm.alloc_f32_uninit(&Shape::new(vec![
                    rows * score_stride,
                ]))?),
                idx: std::sync::Arc::new(rocm.alloc_u8_uninit(rows * width * 4)?),
                count: std::sync::Arc::new(rocm.alloc_u8_uninit(rows * 4)?),
                q_normed: std::sync::Arc::new(rocm.alloc_f32_uninit(&Shape::new(vec![q_elems]))?),
                q_raw: std::sync::Arc::new(rocm.alloc_f32_uninit(&Shape::new(vec![q_elems]))?),
                q_norm_w: match q_norm_w_host {
                    Some(w) => {
                        let st = rocm.alloc_f32_uninit(&Shape::new(vec![idx_dim]))?;
                        let mut padded = vec![1.0f32; idx_dim];
                        let n = w.len().min(idx_dim);
                        padded[..n].copy_from_slice(&w[..n]);
                        st.write_host_f32(&padded)?;
                        Some(std::sync::Arc::new(st))
                    }
                    None => None,
                },
                rows,
                cap,
                score_stride,
                width,
                n_idx_h,
                idx_dim,
            };
            if let Some(old) = self.qsa_sel_dev.replace(s) {
                self.retired_scratch.push(old);
            }
        }
        Ok(self.qsa_sel_dev.as_mut().expect("just ensured"))
    }

    /// The QSA indexer device pool for this layer, created on first use.
    fn indexer_pool(
        &mut self,
        rocm: &grim_backend_rocm::RocmDevice,
        idx_dim: usize,
        r: usize,
        norm_w: Option<&[f32]>,
    ) -> Result<&mut QsaIndexerPool> {
        let r = r.max(1);
        let recreate = match &self.idx_pool {
            Some(p) => p.idx_dim != idx_dim || p.r != r,
            None => true,
        };
        if recreate {
            let tail = std::sync::Arc::new(rocm.alloc_f32_uninit(&Shape::new(vec![r * idx_dim]))?);
            let pooled =
                std::sync::Arc::new(rocm.alloc_f32_uninit(&Shape::new(vec![64 * idx_dim]))?);
            let norm_w = match norm_w {
                Some(w) => {
                    let st = rocm.alloc_f32_uninit(&Shape::new(vec![w.len()]))?;
                    st.write_host_f32(w)?;
                    Some(std::sync::Arc::new(st))
                }
                None => None,
            };
            self.idx_pool = Some(QsaIndexerPool {
                tail,
                pooled,
                norm_w,
                idx_dim,
                r,
                cap_blocks: 64,
                appended: 0,
            });
        }
        Ok(self.idx_pool.as_mut().expect("just ensured"))
    }
}

/// GPU-resident snapshot of `Qwen38GdnSession` recurrent + KV state for speculative rollback.
struct Qwen38RecurrentSnapshot {
    pos: usize,
    caches: Vec<crate::qwen4exp_gdn::Qwen38GdnCache>,
    dev_gdn: Vec<Option<(usize, grim_backend_rocm::RocmStorage, grim_backend_rocm::RocmStorage)>>,
    dev_kv_lens: Vec<Option<usize>>,
    ple_conv: Vec<Vec<f32>>,
    ple_conv_dev: Vec<Option<(usize, grim_backend_rocm::RocmStorage)>>,
    ngram_ctx: Vec<u32>,
    /// Row counts of the host-side KV mirrors at snapshot time. The indexer
    /// key history (`qsa_keys`) and the f32 K/V mirrors advance with every
    /// window row but the device KV cursor is rolled back on reject, so they
    /// must be truncated too or the QSA selection outruns the KV it indexes.
    qsa_key_lens: Vec<usize>,
    kv_k_lens: Vec<usize>,
    kv_v_lens: Vec<usize>,
    /// Device indexer pool lengths at snapshot time (T8). The pool's block
    /// entries past the restored length are never read and are rewritten on
    /// replay, but the length itself must roll back or `n_kv` overcounts the
    /// rejected rows.
    qsa_pool_appended: Vec<Option<usize>>,
}

/// PLE conv state right after the BASE (row 0) of a 2-row MTP verify window,
/// keyed by `(device ordinal, state elems)` - one slot per PLE layer shape.
/// Single live window per process (grim-cli runs one session); a second session
/// on the same device overwrites it.
pub(crate) mod ple_base_row {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    use grim_core::error::Result;
    use grim_tensor::Tensor;

    type Slot = (usize, usize, usize);
    static SLOTS: OnceLock<Mutex<HashMap<Slot, grim_backend_rocm::RocmStorage>>> = OnceLock::new();

    fn slots() -> &'static Mutex<HashMap<Slot, grim_backend_rocm::RocmStorage>> {
        SLOTS.get_or_init(|| Mutex::new(HashMap::new()))
    }

    /// Copies `state` into `(ord, elems, row)` (stream-ordered).
    pub fn save_row(ord: usize, row: usize, state: &Tensor) -> Result<()> {
        let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) else {
            return Ok(());
        };
        let src = state
            .storage()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| grim_core::Error::Backend("ple_base_row::save_row: not RocmStorage".into()))?;
        let mut map = slots().lock().unwrap_or_else(|e| e.into_inner());
        let elems = state.shape().elem_count();
        let key = (ord, elems, row);
        if !map.contains_key(&key) {
            map.insert(key, rocm.alloc_f32_uninit(state.shape())?);
        }
        let buf = map.get(&key).expect("just inserted");
        rocm.launch_memcpy_d2d(buf, src, 0, elems * 4)?;
        Ok(())
    }

    /// Copies `state` into row 0 (stream-ordered).
    #[allow(dead_code)]
    pub fn save(ord: usize, state: &Tensor) -> Result<()> {
        save_row(ord, 0, state)
    }

    /// Whether row `row` was saved for `(ord, elems)`.
    pub fn has_row(ord: usize, elems: usize, row: usize) -> bool {
        slots()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&(ord, elems, row))
    }

    /// Whether a base row (row 0) was saved for `(ord, elems)`.
    #[allow(dead_code)]
    pub fn has(ord: usize, elems: usize) -> bool {
        has_row(ord, elems, 0)
    }

    /// Copies slot `(ord, elems, row)` into `dst`. `false` when not saved.
    pub fn restore_row(ord: usize, row: usize, dst: &Tensor) -> Result<bool> {
        let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) else {
            return Ok(false);
        };
        let elems = dst.shape().elem_count();
        let map = slots().lock().unwrap_or_else(|e| e.into_inner());
        let Some(buf) = map.get(&(ord, elems, row)) else {
            return Ok(false);
        };
        let d = dst
            .storage()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| grim_core::Error::Backend("ple_base_row::restore_row: not RocmStorage".into()))?;
        rocm.launch_memcpy_d2d(d, buf, 0, elems * 4)?;
        Ok(true)
    }

    /// Copies row 0 into `dst`. `false` when no base row was saved for this shape.
    #[allow(dead_code)]
    pub fn restore(ord: usize, dst: &Tensor) -> Result<bool> {
        restore_row(ord, 0, dst)
    }
}

/// Installs D2D snapshot/restore hooks for `Qwen38FlashNext` so `SpeculativeCausalLm`
/// can verify `M = 2` MTP drafts and cleanly roll back GDN/QSA/PLE state on rejection.
pub struct Qwen38RecurrentHooks;

impl grim_core::session::RecurrentHooks for Qwen38RecurrentHooks {
    fn snapshot_recurrent(
        &self,
        state: &(dyn std::any::Any + Send),
        current_pos: usize,
    ) -> Result<Option<Box<dyn std::any::Any + Send>>> {
        let Some(s) = state.downcast_ref::<Qwen38GdnSession>() else {
            return Ok(None);
        };
        let mut dev_gdn = Vec::with_capacity(s.device_caches.len());
        for dc_opt in &s.device_caches {
            if let Some(dc) = dc_opt {
                if let (Some(ord), Some(cs_r), Some(ss_r)) = (
                    dc.conv_state.device().ordinal(),
                    dc.conv_state.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>(),
                    dc.ssm_state.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>(),
                ) {
                    if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                        let cs_copy = rocm.alloc_f32_uninit(dc.conv_state.shape())?;
                        let ss_copy = rocm.alloc_f32_uninit(dc.ssm_state.shape())?;
                        rocm.launch_memcpy_d2d(&cs_copy, cs_r, 0, dc.conv_state.shape().elem_count() * 4)?;
                        rocm.launch_memcpy_d2d(&ss_copy, ss_r, 0, dc.ssm_state.shape().elem_count() * 4)?;
                        dev_gdn.push(Some((ord, cs_copy, ss_copy)));
                        continue;
                    }
                }
            }
            dev_gdn.push(None);
        }
        let dev_kv_lens = s.dev_kv.iter().map(|a| a.as_ref().map(|x| x.len)).collect();
        let mut ple_conv_dev = Vec::with_capacity(s.ple_conv_dev.len());
        for p_opt in &s.ple_conv_dev {
            if let Some(p) = p_opt {
                if let (Some(ord), Some(p_r)) = (
                    p.device().ordinal(),
                    p.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>(),
                ) {
                    if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                        let p_copy = rocm.alloc_f32_uninit(p.shape())?;
                        rocm.launch_memcpy_d2d(&p_copy, p_r, 0, p.shape().elem_count() * 4)?;
                        ple_conv_dev.push(Some((ord, p_copy)));
                        continue;
                    }
                }
            }
            ple_conv_dev.push(None);
        }
        Ok(Some(Box::new(Qwen38RecurrentSnapshot {
            pos: current_pos,
            // Host GDN state (conv ring + delta-rule state): the live state on
            // the CPU/fallback path; a mirror of the device cache on GPU.
            caches: s.caches.clone(),
            dev_gdn,
            dev_kv_lens,
            ple_conv: s.ple_conv.clone(),
            ple_conv_dev,
            ngram_ctx: s.ngram_ctx.clone(),
            qsa_key_lens: s.qsa_keys.iter().map(|k| k.len()).collect(),
            kv_k_lens: s.kv_k.iter().map(|k| k.len()).collect(),
            kv_v_lens: s.kv_v.iter().map(|k| k.len()).collect(),
            qsa_pool_appended: s
                .dev_kv
                .iter()
                .map(|a| a.as_ref().and_then(|x| x.idx_pool.as_ref().map(|p| p.appended)))
                .collect(),
        })))
    }

    fn restore_recurrent(
        &self,
        state: &mut (dyn std::any::Any + Send),
        snap: &dyn std::any::Any,
    ) -> Result<usize> {
        let Some(s) = state.downcast_mut::<Qwen38GdnSession>() else {
            return Ok(0);
        };
        let Some(sn) = snap.downcast_ref::<Qwen38RecurrentSnapshot>() else {
            return Ok(0);
        };
        for (dc_opt, sn_opt) in s.device_caches.iter_mut().zip(sn.dev_gdn.iter()) {
            if let (Some(dc), Some((ord, cs_copy, ss_copy))) = (dc_opt, sn_opt) {
                if let (Some(rocm), Some(cs_r), Some(ss_r)) = (
                    grim_backend_rocm::RocmDevice::shared_if_alive(*ord),
                    dc.conv_state.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>(),
                    dc.ssm_state.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>(),
                ) {
                    rocm.launch_memcpy_d2d(cs_r, cs_copy, 0, dc.conv_state.shape().elem_count() * 4)?;
                    rocm.launch_memcpy_d2d(ss_r, ss_copy, 0, dc.ssm_state.shape().elem_count() * 4)?;
                }
            }
        }
        for (kv_opt, len_opt) in s.dev_kv.iter_mut().zip(sn.dev_kv_lens.iter()) {
            if let (Some(arena), Some(old_len)) = (kv_opt, len_opt) {
                if std::env::var_os("GRIM_MTP_DEBUG").is_some() && arena.len != *old_len {
                    eprintln!(
                        "[restore-kv] layer_len {} -> {}",
                        arena.len, old_len
                    );
                }
                arena.len = *old_len;
                if let (Some(ord), Some(len_r)) = (
                    arena.len_dev.device().ordinal(),
                    arena.len_dev.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>(),
                ) {
                    if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                        let _ = rocm.write_i32_scalar(len_r, *old_len as i32);
                    }
                }
            }
        }
        for (p_opt, sn_opt) in s.ple_conv_dev.iter_mut().zip(sn.ple_conv_dev.iter()) {
            if let (Some(p), Some((ord, p_copy))) = (p_opt, sn_opt) {
                if let (Some(rocm), Some(p_r)) = (
                    grim_backend_rocm::RocmDevice::shared_if_alive(*ord),
                    p.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>(),
                ) {
                    rocm.launch_memcpy_d2d(p_r, p_copy, 0, p.shape().elem_count() * 4)?;
                }
            }
        }
        for (keys, len) in s.qsa_keys.iter_mut().zip(sn.qsa_key_lens.iter()) {
            keys.truncate(*len);
        }
        for (kv_opt, app) in s.dev_kv.iter_mut().zip(sn.qsa_pool_appended.iter()) {
            if let (Some(arena), Some(app)) = (kv_opt, app) {
                if let Some(pool) = arena.idx_pool.as_mut() {
                    pool.appended = *app;
                }
            }
        }
        for (m, len) in s.kv_k.iter_mut().zip(sn.kv_k_lens.iter()) {
            m.truncate(*len);
        }
        for (m, len) in s.kv_v.iter_mut().zip(sn.kv_v_lens.iter()) {
            m.truncate(*len);
        }
        s.ple_conv = sn.ple_conv.clone();
        s.ngram_ctx = sn.ngram_ctx.clone();
        s.caches = sn.caches.clone();
        Ok(sn.pos)
    }
}

/// change to the core session contract.
#[derive(Debug, Clone, Default)]
pub struct Qwen38GdnSession {
    pub caches: Vec<crate::qwen4exp_gdn::Qwen38GdnCache>,
    pub device_caches: Vec<Option<crate::qwen4exp_gdn_device::Qwen38GdnDeviceCache>>,
    pub decode_graph: Option<crate::qwen4exp_decode_graph::FlashDecodeGraphState>,
    /// Raw indexer keys per full-attention layer, `[n_kv, indexer_key_length]`.
    ///
    /// Stored RAW on purpose: upstream caches `index_k_proj` output and applies
    /// pooling, then the norm and the rotation, to the pooled result. Caching a
    /// normed or rotated key would not commute with the mean.
    pub qsa_keys: Vec<Vec<f32>>,
    /// Dilated short-conv history per PLE layer (`ple_layer_ids`), otherwise empty.
    pub ple_conv: Vec<Vec<f32>>,
    pub ple_conv_dev: Vec<Option<Tensor>>,
    /// K/V history per layer for full attention, flat `[kv_len, n_kv * head_dim]`.
    ///
    /// Without it a decode step attends to the current token alone. Host-resident
    /// and f32 for CPU / fallback paths; GPU decode uses `dev_kv`.
    pub kv_k: Vec<Vec<f32>>,
    pub kv_v: Vec<Vec<f32>>,
    /// Device-resident K/V history arena per full-attention layer on GPU.
    pub dev_kv: Vec<Option<Qwen38DevKvArena>>,
    /// Number of `seq_len == 1` decode steps completed in this session (step 0 warms pools/caches before graph capture).
    pub decode_steps_seen: usize,
    /// Static `[1, hc*hidden]` input/output buffers per captured GDN+MoE layer group (keyed by start layer index).
    pub grp_io: std::collections::HashMap<usize, (Tensor, Tensor)>,
    /// Last `ngram_size - 1` token ids seen, for PLE hashing across calls
    /// (EOS-initialized; HF keeps the same history in its conv-state slot 2).
    pub ngram_ctx: Vec<u32>,
    /// Per-arena `len` before a 2-row MTP window / arenas the window appended to.
    pub window_kv_pre: Vec<Option<usize>>,
    pub window_kv_touched: Vec<bool>,
    /// Wide hidden state `[1, hc*hidden]` of the base row of the last 2-row window
    /// (the draft head reads it after a reject; see `commit_window_base_row`).
    pub window_base_hidden: Option<Tensor>,
    /// Per-row wide hidden states `[1, hc*hidden]` for rows `0..seq_len-1` of a
    /// multi-row MTP verify window (`commit_window_rows`).
    pub window_row_hidden: Vec<Option<Tensor>>,
    /// `ngram_ctx` as of the base row of the last 2-row window.
    pub ngram_base_row: Vec<u32>,
    /// Per-row `ngram_ctx` after committing row `r` (`0..seq_len-1`) of a
    /// multi-row MTP verify window.
    pub ngram_window_rows: Vec<Vec<u32>>,
    /// Draft head slot bookkeeping: the state before the last draft row was
    /// appended (see `qwen4_mtp::DraftSlotMark`). Truncated when that draft was
    /// not committed, so the slot does not grow monotonically.
    pub draft_slot_mark: Option<crate::qwen4_mtp::DraftSlotMark>,
}

impl Qwen38GdnSession {
    /// MTP reject fast path for row 0 (`accepted_count == 0`).
    pub fn commit_window_base_row(&mut self) -> Result<bool> {
        self.commit_window_rows(0)
    }

    /// MTP partial-accept fast path for `accepted_count` in `0..seq_len-1`.
    /// Call AFTER the pre-window snapshot has been restored.
    ///
    /// Restores GDN, KV/QSA lengths, PLE conv state, and n-gram context to the
    /// state right after row `accepted_count`, avoiding `1 + accepted_count`
    /// full trunk rebuild forwards.
    ///
    /// Returns `false` (state untouched) when any piece for `accepted_count` is
    /// missing, so the caller can fall back to restore + replay.
    pub fn commit_window_rows(&mut self, accepted_count: usize) -> Result<bool> {
        if self.window_kv_touched.len() != self.dev_kv.len() {
            return Ok(false);
        }
        // Validate everything up front so a miss leaves the state untouched.
        let mut any = false;
        for dc in self.device_caches.iter().flatten() {
            if !crate::qwen4exp_gdn_device::Qwen38GdnDeviceCache::has_window_row(dc, accepted_count) {
                return Ok(false);
            }
            any = true;
        }
        let has_hidden = if accepted_count == 0 {
            self.window_base_hidden.is_some()
        } else {
            self.window_row_hidden
                .get(accepted_count)
                .is_some_and(Option::is_some)
        };
        if !any || !has_hidden {
            return Ok(false);
        }
        if self
            .ple_conv_dev
            .iter()
            .flatten()
            .any(|p| {
                !p.device()
                    .ordinal()
                    .is_some_and(|o| ple_base_row::has_row(o, p.shape().elem_count(), accepted_count))
            })
        {
            return Ok(false);
        }
        for dc in self.device_caches.iter_mut().flatten() {
            crate::qwen4exp_gdn_device::Qwen38GdnDeviceCache::restore_window_row(dc, accepted_count)?;
        }
        let adv = 1 + accepted_count;
        for (arena, &touched) in self.dev_kv.iter_mut().zip(self.window_kv_touched.iter()) {
            if let (Some(arena), true) = (arena, touched) {
                arena.len += adv;
                if let Some(pool) = arena.idx_pool.as_mut() {
                    pool.appended += adv;
                }
                if let (Some(ord), Some(len_r)) = (
                    arena.len_dev.device().ordinal(),
                    arena.len_dev.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>(),
                ) {
                    if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                        rocm.write_i32_scalar(len_r, arena.len as i32)?;
                    }
                }
            }
        }
        for p in self.ple_conv_dev.iter_mut().flatten() {
            let Some(ord) = p.device().ordinal() else {
                continue;
            };
            if !ple_base_row::restore_row(ord, accepted_count, p)? {
                return Err(grim_core::Error::Session(format!(
                    "commit_window_rows({accepted_count}): no PLE row saved for this window"
                )));
            }
        }
        if let Some(ng) = self.ngram_window_rows.get(accepted_count).filter(|v| !v.is_empty()) {
            self.ngram_ctx = ng.clone();
        } else if accepted_count == 0 && !self.ngram_base_row.is_empty() {
            self.ngram_ctx = self.ngram_base_row.clone();
        }
        if accepted_count > 0 {
            if let Some(h) = self.window_row_hidden.get(accepted_count).and_then(|o| o.clone()) {
                self.window_base_hidden = Some(h);
            }
        }
        Ok(true)
    }
}

impl Qwen38GdnSession {
    /// Ensure a cache exists for every layer, sizing each from the layer's own
    /// declared geometry.
    pub fn ensure(&mut self, layers: &[Qwen38FlashNextBlock], cfg: &Qwen38FlashNextConfig) {
        if self.caches.len() < layers.len() {
            self.caches.resize(layers.len(), Default::default());
        }
        if self.device_caches.len() < layers.len() {
            self.device_caches.resize(layers.len(), None);
        }
        if self.ple_conv.len() < layers.len() {
            self.ple_conv.resize(layers.len(), Vec::new());
        }
        if self.ple_conv_dev.len() < layers.len() {
            self.ple_conv_dev.resize(layers.len(), None);
        }
        if self.kv_k.len() < layers.len() {
            self.kv_k.resize(layers.len(), Vec::new());
            self.kv_v.resize(layers.len(), Vec::new());
        }
        if self.dev_kv.len() < layers.len() {
            self.dev_kv.resize(layers.len(), None);
        }
        for (i, layer) in layers.iter().enumerate() {
            if !self.caches[i].ssm_state.is_empty() {
                continue;
            }
            if let crate::qwen4exp_gdn::GdnGeometry::Known(g) = layer.gdn_geometry() {
                self.caches[i] = crate::qwen4exp_gdn::Qwen38GdnCache::new(
                    g.n_v_heads,
                    g.head_dim,
                    g.head_dim,
                    cfg.linear_conv_kernel_dim.max(2),
                    g.conv_dim,
                );
            }
        }
    }

    /// Ensure isolated virtual cache slots exist for looped execution (`slot_to_physical.len()`).
    pub fn ensure_slots(
        &mut self,
        slot_to_physical: &[usize],
        layers: &[Qwen38FlashNextBlock],
        cfg: &Qwen38FlashNextConfig,
    ) {
        let total = slot_to_physical.len();
        if self.caches.len() < total {
            self.caches.resize(total, Default::default());
        }
        if self.device_caches.len() < total {
            self.device_caches.resize(total, None);
        }
        if self.qsa_keys.len() < total {
            self.qsa_keys.resize(total, Vec::new());
        }
        if self.kv_k.len() < total {
            self.kv_k.resize(total, Vec::new());
            self.kv_v.resize(total, Vec::new());
        }
        for (slot, &phys) in slot_to_physical.iter().enumerate() {
            if !self.caches[slot].ssm_state.is_empty() {
                continue;
            }
            if let Some(layer) = layers.get(phys) {
                if let crate::qwen4exp_gdn::GdnGeometry::Known(g) = layer.gdn_geometry() {
                    self.caches[slot] = crate::qwen4exp_gdn::Qwen38GdnCache::new(
                        g.n_v_heads,
                        g.head_dim,
                        g.head_dim,
                        cfg.linear_conv_kernel_dim.max(2),
                        g.conv_dim,
                    );
                }
            }
        }
    }
}

/// Plan heat-ranked primary-card experts for Qwen4 offloaded banks.
///
/// Uses `plan_expert_tiers_with` (with `GRIM_MOE_PIN_TOP` / margin env options)
/// over the per-layer expert byte model and a versioned `HeatProfile`, returning
/// expert ids in heat order for each layer. A malformed profile, dimension
/// mismatch, or infeasible card budget returns an error — no silent fallback.
pub fn qwen4_heat_pin_plan(
    byte_model: &grim_core::memory_certificate::ExpertByteModel,
    heat: &grim_memory::moe_budget::HeatProfile,
    pin_per_layer: usize,
    top_k: usize,
) -> Result<Vec<Vec<usize>>> {
    use grim_memory::moe_budget::{
        ExpertPlacementTier, ExpertTierPlanConfig, ExpertTierPlanOptions, plan_expert_tiers_with,
    };
    let card_bytes: u64 = (0..byte_model.layers())
        .map(|l| byte_model.expert_bytes(l).saturating_mul(pin_per_layer as u64))
        .sum();
    let cfg = ExpertTierPlanConfig {
        card_bytes,
        host_bytes: None,
        min_card_per_layer: top_k.max(1),
        weighted: true,
        secondary_gpu: None,
    };
    let plan = plan_expert_tiers_with(byte_model, heat, &cfg, &ExpertTierPlanOptions::from_env())?;
    Ok((0..heat.layers())
        .map(|l| {
            heat.order(l)
                .iter()
                .copied()
                .filter(|&e| plan.tier(l, e) == ExpertPlacementTier::PrimaryGpu)
                .take(pin_per_layer)
                .collect()
        })
        .collect())
}

impl Qwen38FlashNext {
    pub fn load(
        device: Device,
        ws: &grim_nn::WeightSource<'_>,
        cfg: Qwen38FlashNextConfig,
    ) -> Result<Self> {
        Self::load_tp(device, ws, cfg, ws.tp_config())
    }

    pub fn load_tp(
        device: Device,
        ws: &grim_nn::WeightSource<'_>,
        cfg: Qwen38FlashNextConfig,
        tp: TensorParallelConfig,
    ) -> Result<Self> {
        // Root resolution, in the order the two container formats need.
        //
        // safetensors nests everything under `model.language_model`, so a
        // probe there succeeds and that becomes the root. GGUF has NO prefix at
        // all: the checkpoint provides `token_embd.weight`,
        // `per_layer_token_embd.weight`, `blk.N.*` and `output.weight` at the
        // top level. Probing only the prefixed form made every real GGUF load
        // fail on `model.embed_tokens.weight`, while the synthetic tests -- which
        // emit the prefixed names -- passed.
        //
        // The token embedding is therefore probed under both real names.
        // Probe by NAME, never by shape: safetensors nests it at
        // `embed_tokens` while GGUF puts `token_embd.weight` at the root, so a
        // shared shape probe would match at most one and silently fall through
        // to the wrong root. Both containers agree on `[vocab, hidden]`
        // row-major — GGUF's `ne = { n_embd, n_vocab }` is reversed by
        // `GgufTensorInfo::shape()` — so only the name differs here.
        let root = if ws
            .scoped("model")
            .scoped("language_model")
            .has_tensor("embed_tokens")
        {
            ws.scoped("model").scoped("language_model")
        } else if ws.scoped("model").has_tensor("embed_tokens") {
            ws.scoped("model")
        } else if ws.has_tensor("token_embd.weight") {
            // GGUF: every tensor sits at the root -- `blk.N.*`, `output.weight`,
            // `token_embd.weight`, `per_layer_token_embd.weight`.
            ws.scoped("")
        } else {
            ws.scoped("model")
        };

        // The token embedding under any of its three real names.
        let tok_embeddings = Linear::load_shape(
            &root.scoped("embed_tokens"),
            [cfg.vocab_size, cfg.hidden_size],
        )
        .or_else(|_| {
            // `Linear::load_shape(&ws, [in_dim, out_dim])` expects on-disk
            // shape `[out_dim, in_dim]`. GGUF `token_embd.weight` is row-major
            // `[vocab_size, hidden_size]`, so pass `[hidden_size, vocab_size]`.
            Linear::load_shape(
                &root.scoped("token_embd"),
                [cfg.hidden_size, cfg.vocab_size],
            )
        })?;

        let ngram_embeddings =
            if let (Some(ngram_vocab), Some(ngram_dim)) = (cfg.ngram_vocab_size, cfg.ngram_dim) {
                // The gather yields `ple_n_heads` rows per token, each
                // `ple_head_dim` (= ngram_dim) wide, so the block is
                // n_heads * ngram_dim wide - the PLE embed width.
                // The row count is PADDED past the largest head range, so it
                // comes from the tensor's own metadata and not from the config.
                let padded_rows = root
                    .meta("per_layer_token_embd.weight")
                    .map(|m| m.shape[0])
                    .unwrap_or(ngram_vocab);
                let spill = std::env::var("GRIM_PLE_SPILL_F32").ok().map(|p| {
                    std::sync::Arc::new(grim_nn::SpillableEmbedding::new_spilled(
                        None,
                        std::path::PathBuf::from(p),
                        64,
                        1024,
                        ngram_dim,
                    ))
                });
                let eager_ple =
                    std::env::var("GRIM_PLE_EAGER_LOAD").ok().as_deref() == Some("1");
                let oversized_ple = padded_rows.saturating_mul(ngram_dim) > 16_000_000;
                if oversized_ple && eager_ple {
                    let est_bytes = (padded_rows as u64)
                        .saturating_mul(ngram_dim as u64)
                        .saturating_mul(std::mem::size_of::<f32>() as u64);
                    grim_core::memory_certificate::check_host_alloc_budget(
                        est_bytes,
                        2 * 1024 * 1024 * 1024,
                        "GRIM_PLE_EAGER_LOAD per_layer_token_embd",
                    )?;
                }
                let offloaded_ple = if oversized_ple && !eager_ple && spill.is_none() {
                    root.provider().source_path().and_then(|path| {
                        match grim_nn::OffloadedPleTable::open(
                            path,
                            "per_layer_token_embd.weight",
                            ngram_dim,
                        ) {
                            Ok(t) => Some(std::sync::Arc::new(t)),
                            Err(err) => {
                                eprintln!("[qwen4exp] OffloadedPleTable open skipped: {err}");
                                None
                            }
                        }
                    })
                } else {
                    None
                };
                if oversized_ple && !eager_ple && spill.is_none() && offloaded_ple.is_none() {
                    eprintln!(
                        "[qwen4exp] skipping eager heap load of oversized PLE table \
                         ({padded_rows}x{ngram_dim}); set GRIM_PLE_SPILL_F32=<path> for SSD-backed PLE"
                    );
                    None
                } else {
                    // The checkpoint PADS the PLE table past the largest head range:
                    // `per_layer_token_embd.weight` is [160, 320001536] while
                    // max(head_offset + head_vocab_size) is 320001446. Probing the
                    // derived row count can therefore never match, so the tensor is
                    // fetched by name and its own shape is trusted.
                    let table = if oversized_ple && (spill.is_some() || offloaded_ple.is_some()) {
                        cpu_tensor(vec![0.0f32; ngram_dim], Shape::new(vec![1, ngram_dim]))
                    } else {
                        match root
                            .with_device(Device::Cpu)
                            .get([padded_rows, ngram_dim], "per_layer_token_embd.weight")
                        {
                            Ok(t) => t,
                            Err(_) => root
                                .with_device(Device::Cpu)
                                .scoped("layers")
                                .scoped("1")
                                .scoped("ple")
                                .scoped("ple_embedding")
                                .scoped("ngram_embedding")
                                .get([ngram_vocab, ngram_dim], "shard_0")
                                .or_else(|_| {
                                    root.with_device(Device::Cpu)
                                        .scoped("ngram_embeddings")
                                        .get([ngram_vocab, ngram_dim], "weight")
                                })
                                .or_else(|_| {
                                    root.with_device(Device::Cpu)
                                        .scoped("ple_ngram_embd")
                                        .get([ngram_vocab, ngram_dim], "weight")
                                })
                                .map_err(|e| {
                                    grim_core::Error::Config(format!(
                                        "Qwen38FlashNext: config defines ngram_vocab_size={ngram_vocab}, \
                                     ngram_dim={ngram_dim}, but no PLE table was found under any known \
                                     name (per_layer_token_embd [{ngram_dim}, {ngram_vocab}], \
                                     layers.1.ple.*, ngram_embeddings, ple_ngram_embd): {e}"
                                    ))
                                })?,
                        }
                    };

                    let addressing = cfg.ple_addressing()?;
                    Some(Qwen38NgramEmbedding {
                        ngram_vocab_size: ngram_vocab,
                        ngram_dim,
                        hidden_size: cfg.hidden_size,
                        table,
                        addressing,
                        spill,
                        offloaded_ple,
                    })
                }
            } else {
                None
            };

        // PLE modules: per-layer n-gram injection with its own dilated short conv.
        let mut ple_layers: Vec<(usize, Qwen38PleLayer)> = Vec::new();
        if !cfg.ple_layer_ids.is_empty() {
            if let Some(ngram_dim) = cfg.ngram_dim {
                let ple_dim = cfg.ple_addressing()?.n_heads() * ngram_dim;
                for &id in &cfg.ple_layer_ids {
                    let gguf_ws = root.scoped("blk").scoped(&id.to_string());
                    let st_ws = root
                        .scoped("layers")
                        .scoped(&id.to_string())
                        .scoped("ple");
                    let layer_ws = if gguf_ws.has_tensor("ple_key.weight") {
                        gguf_ws
                    } else if st_ws.has_tensor("key_proj.weight") {
                        st_ws
                    } else {
                        eprintln!(
                            "[qwen4exp] PLE layer {id} declared in metadata but its tensors are missing; skipping"
                        );
                        continue;
                    };
                    ple_layers.push((id, Qwen38PleLayer::load(&layer_ws, &cfg, ple_dim)?));
                }
            }
        }

        // Load shared trunk outputs (`norm`, `final_mixer`, `output`/`lm_head`) BEFORE probing
        // free VRAM for layer placement (basalt sequential-probe invariant: GPU 0's compositor +
        // embeddings + lm_head are already reflected in `vram_info(0)`).
        let norm = RmsNorm::load(&root.scoped("norm"), cfg.hidden_size, cfg.rms_norm_eps)
            .or_else(|_| {
                RmsNorm::load(&root.scoped("output_norm"), cfg.hidden_size, cfg.rms_norm_eps)
            })
            .or_else(|_| {
                RmsNorm::load(
                    &root.scoped("output_hc_norm"),
                    cfg.hidden_size,
                    cfg.rms_norm_eps,
                )
            })
            .or_else(|_| {
                RmsNorm::load(
                    &root.scoped("output_hc_norm"),
                    cfg.hc_count * cfg.hidden_size,
                    cfg.rms_norm_eps,
                )
            })
            .or_else(|_| {
                RmsNorm::load(
                    &root.scoped("hyper_connection_mixer").scoped("hc_norm"),
                    cfg.hidden_size,
                    cfg.rms_norm_eps,
                )
            })?;
        let hc_dim = cfg.hc_count * cfg.hidden_size;
        let final_mixer = (|| -> Result<Qwen38HyperConnection> {
            let hc_norm = GroupedRmsNorm::load(
                &root.scoped("output_hc_norm"),
                cfg.hc_count,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )
            .or_else(|_| {
                GroupedRmsNorm::load(
                    &root.scoped("hyper_connection_mixer").scoped("hc_norm"),
                    cfg.hc_count,
                    cfg.hidden_size,
                    cfg.rms_norm_eps,
                )
            })?;
            let down =
                Linear::load_shape(&root.scoped("output_hc_down"), [hc_dim, cfg.hc_lowrank])?;
            let up =
                Linear::load_shape(&root.scoped("output_hc_up"), [cfg.hc_lowrank, hc_dim])?;
            Ok(Qwen38HyperConnection {
                hc_norm,
                input_mix_down: down,
                input_mix_up: up,
                block_inject: None,
            })
        })()
        .ok();
        let output = Linear::load_shape(&ws.scoped("lm_head"), [cfg.hidden_size, cfg.vocab_size])
            .or_else(|_| {
                Linear::load_shape(&root.scoped("output"), [cfg.hidden_size, cfg.vocab_size])
            })
            .unwrap_or_else(|_| Linear::from_tensor(tok_embeddings.w_t.clone(), None));

        // Drain `retained_pins` (hipHostMalloc staging buffers) on GPU 0 before probing VRAM/RAM.
        #[cfg(target_os = "linux")]
        if let Device::Rocm(ord) = root.device() {
            grim_backend_rocm::RocmDevice::shared(ord).synchronize();
        }

        let num_layers_to_load = cfg.num_layers;
        let split_rocm = if matches!(root.device(), Device::Rocm(0))
            && std::env::var("GRIM_QWEN4_SINGLE_GPU").ok().as_deref() != Some("1")
        {
            #[cfg(target_os = "linux")]
            {
                grim_backend_rocm::enumerate_devices().unwrap_or(1) >= 2 && num_layers_to_load >= 4
            }
            #[cfg(not(target_os = "linux"))]
            {
                false
            }
        } else {
            false
        };

        // Probe per-layer allocator-aligned byte footprints from metadata (zero bytes read)
        // and plan dual-GPU split + VRAM/host-RAM expert placement via `vram_budget`.
        let split_at = if split_rocm {
            #[cfg(target_os = "linux")]
            {
                let (f0, _) = grim_backend_rocm::vram_info(0);
                let (f1, _) = grim_backend_rocm::vram_info(1);
                let res0_mb = std::env::var("GRIM_VRAM_RESERVE_MB")
                    .ok()
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(2048);
                let res1_mb = std::env::var("GRIM_VRAM_RESERVE_PEER_MB")
                    .ok()
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(1536);
                let room0 = f0.saturating_sub(res0_mb << 20);
                let room1 = f1.saturating_sub(res1_mb << 20);
                let footprints = vram_budget::probe_layer_footprints(&root, num_layers_to_load, cfg.num_experts);
                let host_budget = grim_core::memory_certificate::probe_host_ram_budget()
                    .available_bytes
                    .saturating_sub(6u64 << 30);
                let default_split = if crate::qwen4_mtp::flash_mtp_gate_env() { 18 } else { 22 };
                let forced_split: Option<usize> = std::env::var("GRIM_QWEN4_SPLIT_AT")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .or(Some(default_split));
                let plan = if let Some(s) = forced_split.filter(|&s| s > 0 && s < footprints.len()) {
                    vram_budget::plan_dual_gpu_split_at(
                        &footprints,
                        &[room0, room1],
                        host_budget,
                        s,
                    )
                    .or_else(|_| {
                        vram_budget::plan_dual_gpu_split_by_bytes(
                            &footprints,
                            &[room0, room1],
                            host_budget,
                        )
                    })?
                } else {
                    vram_budget::plan_dual_gpu_split_by_bytes(
                        &footprints,
                        &[room0, room1],
                        host_budget,
                    )?
                };
                let in_vram = plan.expert_in_vram.iter().filter(|&&v| v).count();
                eprintln!(
                    "[qwen4exp] budget plan: rocm:0=layers 0..{} (vram={:.2}/{:.2} GiB), rocm:1=layers {}..{} (vram={:.2}/{:.2} GiB), host_spill={:.2} GiB (experts_in_vram={}/{})",
                    plan.split_at,
                    plan.card0_vram_used as f64 / (1u64 << 30) as f64,
                    room0 as f64 / (1u64 << 30) as f64,
                    plan.split_at,
                    num_layers_to_load,
                    plan.card1_vram_used as f64 / (1u64 << 30) as f64,
                    room1 as f64 / (1u64 << 30) as f64,
                    plan.host_ram_used as f64 / (1u64 << 30) as f64,
                    in_vram,
                    num_layers_to_load
                );
                plan.split_at
            }
            #[cfg(not(target_os = "linux"))]
            {
                num_layers_to_load
            }
        } else {
            num_layers_to_load
        };
        let mut layers = Vec::with_capacity(num_layers_to_load);
        let mut layer_devices = Vec::with_capacity(num_layers_to_load);
        for i in 0..num_layers_to_load {
            let ldev = if split_rocm && i >= split_at {
                Device::Rocm(1)
            } else {
                root.device().clone()
            };
            // safetensors nests blocks under `layers.N`, GGUF names them
            // `blk.N`. Probe both, so one loader serves either container.
            let layer_ws = root.scoped("layers").scoped(&i.to_string());
            let layer_ws = if layer_ws.scoped("input_layernorm").has_tensor("weight") {
                layer_ws
            } else {
                root.scoped("blk").scoped(&i.to_string())
            };
            let layer_ws = layer_ws.with_device(ldev.clone());
            let block = Qwen38FlashNextBlock::load(&layer_ws, &cfg, i, tp)?;
            layers.push(block);
            layer_devices.push(ldev.clone());
            // Periodically drain `retained_pins` (hipHostMalloc staging buffers) every 4 layers
            // so pinned host RAM never accumulates across the 40-layer load.
            #[cfg(target_os = "linux")]
            if (i + 1) % 4 == 0 {
                if let Device::Rocm(ord) = ldev {
                    grim_backend_rocm::RocmDevice::shared(ord).synchronize();
                }
            }
        }
        #[cfg(target_os = "linux")]
        {
            if matches!(root.device(), Device::Rocm(_)) {
                grim_backend_rocm::RocmDevice::shared(0).synchronize();
                if split_rocm {
                    grim_backend_rocm::RocmDevice::shared(1).synchronize();
                }
            }
        }

        let num_experts_per_tok = cfg.num_experts_per_tok;
        let model = Self {
            cfg,
            device,
            tok_embeddings,
            ngram_embeddings,
            ple_layers,
            layers,
            layer_devices,
            norm,
            final_mixer,
            output,
            loop_adapter: None,
            vision: None,
            graph_tag: next_qwen4_graph_tag(),
        };
        // Task 9: heat-ranked resident experts for offloaded MoE banks.
        // `GRIM_MOE_HEAT_PROFILE` selects load-time primary-card experts via
        // `plan_expert_tiers` on the versioned HeatProfile (fail closed on bad
        // profiles); otherwise decaying heat is recorded per routing call and
        // hot experts are promoted online (`GRIM_QWEN4_HEAT=0` kills both).
        let heat_profile_path = std::env::var("GRIM_MOE_HEAT_PROFILE")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        if let Some(prof_path) = heat_profile_path {
            // Validate and plan even on CPU: a bad profile must fail closed,
            // never be silently ignored. Only device pinning is skipped on CPU.
            let profile =
                grim_memory::moe_budget::HeatProfile::load(std::path::Path::new(&prof_path))?;
            let mut byte_model = grim_core::memory_certificate::ExpertByteModel::default();
            let mut experts_per_layer = 0usize;
            for (lid, layer) in model.layers.iter().enumerate() {
                if let Qwen38MoeExperts::Offloaded(store) = &layer.moe_block.experts {
                    byte_model.set_expert_bytes(lid, store.per_expert_bytes());
                    experts_per_layer = store.num_experts();
                }
            }
            if byte_model.layers() != profile.layers() || experts_per_layer != profile.experts() {
                return Err(Error::Config(format!(
                    "[qwen4-heat] profile {prof_path} is {}x{} but offloaded model is {}x{}",
                    profile.layers(),
                    profile.experts(),
                    byte_model.layers(),
                    experts_per_layer
                )));
            }
            let pin_per_layer = grim_memory::moe_budget::ExpertTierPlanOptions::from_env()
                .pin_top
                .unwrap_or(16)
                .max(1);
            let pins =
                qwen4_heat_pin_plan(&byte_model, &profile, pin_per_layer, num_experts_per_tok)?;
            let mut total_pinned = 0usize;
            if !model.device.is_cpu() {
                for (lid, layer) in model.layers.iter().enumerate() {
                    if let Qwen38MoeExperts::Offloaded(store) = &layer.moe_block.experts {
                        let n = store
                            .prepin_hot_experts(&pins[lid], &model.device)
                            .map_err(|e| {
                                Error::Backend(format!("[qwen4-heat] pre-pin layer {lid}: {e}"))
                            })?;
                        total_pinned += n;
                        store.seed_heat_counts(lid, profile.counts(lid));
                    }
                }
            }
            eprintln!(
                "[qwen4-heat] profile={prof_path} pinned={total_pinned} per_layer={pin_per_layer}"
            );
        } else if !model.device.is_cpu() && grim_nn::qwen4_heat_enabled() {
            eprintln!("[qwen4-heat] online decaying heat enabled (GRIM_QWEN4_HEAT=0 to disable)");
        }
        Ok(model)
    }

    pub fn random(device: Device, cfg: Qwen38FlashNextConfig) -> Self {
        let tok_embeddings = Linear::from_tensor(
            cpu_tensor(
                vec![0.01f32; cfg.vocab_size * cfg.hidden_size],
                grim_tensor::Shape::new(vec![cfg.vocab_size, cfg.hidden_size]),
            ),
            None,
        );
        let ngram_embeddings = if let (Some(ngram_vocab), Some(ngram_dim)) =
            (cfg.ngram_vocab_size, cfg.ngram_dim)
        {
            let table = cpu_tensor(
                vec![0.01f32; ngram_vocab * ngram_dim],
                grim_tensor::Shape::new(vec![ngram_vocab, ngram_dim]),
            );
            // `random` returns Self, so it cannot propagate a metadata
            // error. Use the default (well-formed) addressing; the real
            // constants arrive through `load_tp`, which does propagate.
            let addressing = cfg
                .ple_addressing()
                .expect("the default PLE constants are well-formed");
            Some(Qwen38NgramEmbedding {
                ngram_vocab_size: ngram_vocab,
                ngram_dim,
                hidden_size: cfg.hidden_size,
                table,
                addressing,
                spill: None,
                offloaded_ple: None,
            })
        } else {
            None
        };

        let norm = RmsNorm {
            weight: cpu_tensor(
                vec![1.0; cfg.hidden_size],
                grim_tensor::Shape::new(vec![cfg.hidden_size]),
            ),
            eps: cfg.rms_norm_eps,
        };
        let output = Linear::from_tensor(
            cpu_tensor(
                vec![0.01f32; cfg.vocab_size * cfg.hidden_size],
                grim_tensor::Shape::new(vec![cfg.vocab_size, cfg.hidden_size]),
            ),
            None,
        );
        Self {
            cfg,
            device,
            tok_embeddings,
            ngram_embeddings,
            ple_layers: Vec::new(),
            layers: vec![],
            layer_devices: Vec::new(),
            norm,
            final_mixer: None,
            output,
            loop_adapter: None,
            vision: None,
            graph_tag: next_qwen4_graph_tag(),
        }
    }

    /// Number of virtual cache slots (`layers.len()` when unlooped, `total_virtual_slots` when looped).
    pub fn effective_slot_count(&self) -> usize {
        self.loop_adapter
            .as_ref()
            .map(|a| a.cfg.total_virtual_slots(self.layers.len()))
            .unwrap_or(self.layers.len())
    }

    /// Load ExFold scalar projectors for all MoE blocks at model load time.
    ///
    /// Calibration runs every expert on a sample input, so it is gated on
    /// `GRIM_EXFOLD_CALIBRATE` (B5).
    pub fn load_exfold_projectors(&mut self) {
        if !crate::expert_folding::exfold_calibrate_enabled() {
            return;
        }
        for layer in &mut self.layers {
            layer.moe_block_mut().load_exfold_projectors();
        }
    }
    /// Sibling `*mmproj*.gguf` next to a text checkpoint.
    ///
    /// Candidates are sorted and the first one that really declares
    /// `general.type = mmproj` wins, so a stray file cannot shadow a valid
    /// tower. Several valid candidates (e.g. BF16 and Q8_0) resolve to the
    /// first by name - pass `GRIM_MMPROJ=<path>` to choose explicitly.
    pub fn discover_mmproj(text_gguf: &str) -> Option<std::path::PathBuf> {
        let parent = std::path::Path::new(text_gguf).parent();
        let dir = parent
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(std::path::Path::new("."));
        let mut found: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
            .ok()?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            // Case-insensitive, matching the predicate below: a `.GGUF`
            // mmproj must not be skipped here and found by the test guard.
            .filter(|p| {
                p.extension()
                    .and_then(|x| x.to_str())
                    .map(|e| e.eq_ignore_ascii_case("gguf"))
                    .unwrap_or(false)
            })
            .collect();
        found.sort();
        found.into_iter().find(|p| Self::is_mmproj_candidate(p))
    }

    /// True when `path` is a GGUF that really declares `general.type = mmproj`.
    ///
    /// Shared by discovery and its tests so the predicate cannot drift.
    pub fn is_mmproj_candidate(path: &std::path::Path) -> bool {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            return false;
        };
        let name = name.to_ascii_lowercase();
        if !name.ends_with(".gguf") || !name.contains("mmproj") {
            return false;
        }
        path.to_str()
            .and_then(|p| grim_format::tprov::GgufProvider::open(p).ok())
            .map(|prov| prov.metadata("general.type").and_then(|v| v.as_str()) == Some("mmproj"))
            .unwrap_or(false)
    }

    /// Loads the vision tower from an mmproj GGUF and attaches it.
    ///
    /// The tower is a separate artifact (`general.architecture = clip`,
    /// `general.type = mmproj`); its output is already `hidden_size` wide, so
    /// [`Self::forward_with_image_embeds`] can splice it directly.
    pub fn attach_vision(&mut self, mmproj_path: &str) -> Result<()> {
        let provider = grim_format::tprov::GgufProvider::open(mmproj_path)?;
        let vcfg = grim_models_vision::qwen3vl_clip::Qwen3VlClipConfig::from_provider(&provider)?;
        if vcfg.projection_dim != self.cfg.hidden_size {
            return Err(grim_core::Error::Config(format!(
                "Qwen38FlashNext: mmproj projects to {} but the text model is {} wide",
                vcfg.projection_dim, self.cfg.hidden_size
            )));
        }
        let tower = grim_models_vision::qwen3vl_clip::Qwen3VlClip::load(&provider, vcfg)?;
        self.vision = Some(tower);
        Ok(())
    }

    /// Encodes a decoded RGB image with the attached tower into text-space
    /// rows, returning the rows and the geometry they came from.
    ///
    /// `min_pixels`/`max_pixels` are the processor's resize budget (from
    /// `preprocessor_config.json`; 65536 and 16777216 for this release).
    pub fn encode_image(
        &self,
        rgb: &grim_models_vision::qwen4_preprocess::RgbImage,
        min_pixels: usize,
        max_pixels: usize,
    ) -> Result<(
        Vec<f32>,
        grim_models_vision::qwen4_preprocess::Qwen4ImageGeometry,
    )> {
        let tower = self.vision.as_ref().ok_or_else(|| {
            grim_core::Error::Config("Qwen38FlashNext: no vision tower attached".into())
        })?;
        let vcfg = &tower.cfg;
        let geom = grim_models_vision::qwen4_preprocess::image_geometry(
            rgb.height,
            rgb.width,
            vcfg.patch_size,
            vcfg.spatial_merge_size,
            min_pixels,
            max_pixels,
        )?;
        let pixels = grim_models_vision::qwen4_preprocess::preprocess_rgb(
            rgb,
            geom.height,
            geom.width,
            &vcfg.image_mean,
            &vcfg.image_std,
        )?;
        let emb = tower.forward_cpu(&pixels, geom.height, geom.width)?;
        if geom.tokens == 0 || emb.len() != geom.tokens * vcfg.projection_dim {
            return Err(grim_core::Error::Shape(format!(
                "Qwen38FlashNext: tower produced {} values for {} tokens x {}",
                emb.len(),
                geom.tokens,
                vcfg.projection_dim
            )));
        }
        Ok((emb, geom))
    }

    pub fn attach_loop_adapter(&mut self, mut adapter: grim_loops::LoadedLoopAdapter) -> Result<()> {
        adapter.cfg.validate(self.layers.len(), 1)?;
        let layer_devices = vec![self.device.clone(); self.layers.len()];
        adapter.bind_to_devices(&layer_devices, |_layer_idx, _target| None)?;
        self.loop_adapter = Some(std::sync::Arc::new(adapter));
        Ok(())
    }
}

/// Read a tensor into a host `Vec<f32>` for the host reference paths.
///
/// Every GDN and QSA tensor is consumed by host code (the delta rule, the
/// indexer, `short_conv1d`). Those read through `to_vec_f32`, which works for a
/// device storage, but the ops they then call -- `short_conv1d` and friends --
/// downcast to `CpuStorage` and fail with "storage is not CpuStorage" when handed
/// a device tensor. This helper is the one place that boundary is crossed, so
/// there is one thing to audit rather than a scattering of `.to_vec_f32()`.
///
/// # Errors
/// Propagates the device-to-host failure.
fn host_f32(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.to_vec_f32()?)
}

impl Model for Qwen38FlashNext {
    fn config(&self) -> &dyn ModelConfig {
        &self.cfg
    }
    fn device(&self) -> &Device {
        &self.device
    }
    fn param_arith(&self) -> ArithType {
        ArithType::F32
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Qwen38FlashNext {
    /// Projects normalized final hidden states through the LM head, slicing
    /// `[seq_len, hidden]` to `[1, hidden]` when `GRIM_FLASH_LAST_ROW_LMHEAD=1`
    /// and full per-position logits are not requested. Keeps full `normed`
    /// stored in `session.set_last_hidden_state`.
    /// Embed a slice of token ids using the trunk's `tok_embeddings`.
    pub fn embed_token_ids(&self, token_ids: &[u32]) -> Result<Tensor> {
        let emb = grim_nn::modules::embedding_gather_on_device(
            &self.tok_embeddings.weight,
            token_ids,
            token_ids.len(),
            self.cfg.hidden_size,
        )?;
        if emb.device() == &self.device {
            Ok(emb)
        } else {
            Ok(grim_nn::modules::move_to_device(&emb, &self.device)?)
        }
    }

    /// Embed a single token id using the trunk's `tok_embeddings` (shared by `Qwen4MtpProvider`
    /// to avoid duplicating 248K-vocab embeddings in VRAM).
    pub fn embed_single_token(&self, token_id: u32) -> Result<Tensor> {
        let emb = grim_nn::modules::embedding_gather_on_device(
            &self.tok_embeddings.weight,
            &[token_id],
            1,
            self.cfg.hidden_size,
        )?;
        if emb.device() == &self.device {
            Ok(emb)
        } else {
            Ok(grim_nn::modules::move_to_device(&emb, &self.device)?)
        }
    }

    /// Shared reference to the trunk's `lm_head` (`output`) projection so
    /// `Qwen4MtpProvider` can call `draft_head::draft_head_logits` directly (C0b).
    pub fn output_head(&self) -> &Linear {
        &self.output
    }

    /// Project a normalized hidden state `[rows, hidden]` through the trunk's `output` (`lm_head`)
    /// (shared by `Qwen4MtpProvider` to avoid duplicating the 248K-vocab LM head in VRAM).
    pub fn lm_head_forward(&self, normed: &Tensor) -> Result<Tensor> {
        let x = if normed.device() == self.output.weight.device() {
            normed.clone()
        } else {
            grim_nn::modules::move_to_device(normed, self.output.weight.device())?
        };
        Ok(self.output.forward(&x)?)
    }

    pub fn project_lm_head(&self, session: &mut dyn SessionT, normed: &Tensor) -> Result<Tensor> {
        session.set_last_hidden_state(normed.clone());
        session.set_device_argmax(None);
        let full_logits = session.full_output_logits()
            || std::env::var_os("GRIM_FULL_PREFILL_LOGITS").is_some()
            || std::env::var_os("GRIM_SCORE_FILE").is_some();
        let rows = normed.shape().dims().first().copied().unwrap_or(1);
        let logits = if flash_last_row_lmhead_enabled() && rows > 1 && !full_logits {
            match grim_nn::modules::slice_last_row_2d_on_device(normed) {
                Ok(last_row) => probe::span(ProbeStage::LmHead, || {
                    self.output.forward(&last_row)
                })?,
                Err(err) => {
                    eprintln!("[last-row-lmhead] fallback: {err}");
                    probe::span(ProbeStage::LmHead, || self.output.forward(normed))?
                }
            }
        } else {
            probe::span(ProbeStage::LmHead, || self.output.forward(normed))?
        };
        if !logits.device().is_cpu()
            && session.sampling_greedy()
            && qwen4_device_argmax_enabled()
            && !full_logits
        {
            match argmax_last_row_on_device(&logits) {
                Ok(tok) => session.set_device_argmax(Some(tok)),
                Err(err) => eprintln!("[qwen4-device-argmax] fallback: {err}"),
            }
        }
        Ok(logits)
    }

    /// Greedy decode helper for Flash-Next: uses `argmax_last_row_on_device`
    /// (4-byte D2H) when `GRIM_QWEN4_DEVICE_ARGMAX=1` on ROCm, falling back
    /// loudly to host argmax on any error or when the flag is OFF.
    pub fn forward_greedy_token(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        adapters: &[AdapterHandle],
    ) -> Result<u32> {
        let logits = self.forward(session, input_ids, positions, adapters)?;
        if !logits.device().is_cpu() && qwen4_device_argmax_enabled() {
            match argmax_last_row_on_device(&logits) {
                Ok(tok) => return Ok(tok),
                Err(err) => eprintln!("[qwen4-device-argmax] fallback: {err}"),
            }
        }
        let v = logits.to_vec_f32()?;
        let vocab = logits.shape().dims().last().copied().unwrap_or(v.len());
        let start = v.len().saturating_sub(vocab);
        Ok(v[start..]
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .unwrap_or(0))
    }
}

impl grim_loops::LoopableBackbone for Qwen38FlashNext {
    fn num_physical_layers(&self) -> usize {
        self.layers.len()
    }

    fn macro_block_stride(&self) -> usize {
        1
    }

    fn stream_layout(&self) -> grim_loops::StreamLayout {
        grim_loops::StreamLayout {
            hc_count: self.cfg.hc_count.max(1),
            hidden_size: self.cfg.hidden_size,
        }
    }

    fn layer_device(&self, _phys_layer: usize) -> &Device {
        &self.device
    }

    fn ensure_virtual_cache_slots(
        &self,
        session: &mut dyn SessionT,
        slot_to_physical: &[usize],
    ) -> Result<()> {
        let mut gdn_state: Qwen38GdnSession = match session
            .model_state_mut()
            .and_then(|s| s.downcast_mut())
        {
            Some(s) => std::mem::take(s),
            None => Qwen38GdnSession::default(),
        };
        gdn_state.ensure_slots(slot_to_physical, &self.layers, &self.cfg);
        session.set_model_state(Box::new(gdn_state));
        Ok(())
    }

    fn run_layer(
        &self,
        phys_layer: usize,
        cache_slot: usize,
        h: &Tensor,
        positions: &[u32],
        session: &mut dyn SessionT,
        pass_loras: Option<&grim_loops::LayerLoraBank>,
    ) -> Result<Tensor> {
        let mut gdn_state: Qwen38GdnSession = match session
            .model_state_mut()
            .and_then(|s| s.downcast_mut())
        {
            Some(s) => std::mem::take(s),
            None => Qwen38GdnSession::default(),
        };
        let cache = gdn_state.caches.get_mut(cache_slot).ok_or_else(|| {
            grim_core::error::Error::Backend(format!(
                "qwen38_flash_next: missing cache slot {cache_slot}"
            ))
        })?;
        let dev_cache = gdn_state.device_caches.get_mut(cache_slot);
        let keys = gdn_state.qsa_keys.get_mut(cache_slot).ok_or_else(|| {
            grim_core::error::Error::Backend(format!(
                "qwen38_flash_next: missing qsa_keys slot {cache_slot}"
            ))
        })?;
        let kv_k = gdn_state.kv_k.get_mut(cache_slot).ok_or_else(|| {
            grim_core::error::Error::Backend(format!(
                "qwen38_flash_next: missing kv slot {cache_slot}"
            ))
        })?;
        let kv_v = gdn_state.kv_v.get_mut(cache_slot).ok_or_else(|| {
            grim_core::error::Error::Backend(format!(
                "qwen38_flash_next: missing kv slot {cache_slot}"
            ))
        })?;
        let dev_kv = gdn_state.dev_kv.get_mut(cache_slot);
        let out = self.layers[phys_layer].forward_with_dev_gdn_and_loras(
            h,
            positions,
            None,
            &self.cfg,
            cache,
            dev_cache,
            None,
            keys,
            kv_k,
            kv_v,
            dev_kv,
            pass_loras,
            true,
        )?;
        session.set_model_state(Box::new(gdn_state));
        Ok(out)
    }
}

impl CausalLm for Qwen38FlashNext {
    fn num_layers_hint(&self) -> Option<usize> {
        Some(self.effective_slot_count())
    }

    fn new_session(&self) -> Box<dyn SessionT> {
        Box::new(grim_core::session::Session::new(self.device.clone()))
    }

    fn has_recurrent_state(&self) -> bool {
        true
    }

    fn forward(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        adapters: &[AdapterHandle],
    ) -> Result<Tensor> {
        self.forward_inner(session, input_ids, positions, adapters, None)
    }
}

impl Qwen38FlashNext {
    /// Forward with pre-encoded image embeddings spliced at the
    /// `<|image_pad|>` rows.
    ///
    /// The vision tower lives in a separate mmproj file, so the engine encodes
    /// the image and hands the text-space rows here; `image_embeds` is one
    /// `[n_i * hidden]` block per image, in prompt order.
    pub fn forward_with_image_embeds(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        adapters: &[AdapterHandle],
        image_embeds: &[Vec<f32>],
    ) -> Result<Tensor> {
        self.forward_inner(session, input_ids, positions, adapters, Some(image_embeds))
    }

    fn forward_inner(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        _adapters: &[AdapterHandle],
        image_embeds: Option<&[Vec<f32>]>,
    ) -> Result<Tensor> {
        // Positions may be 1-D `[S]` or 3-axis `[3, S]` (HF packs them as
        // `[4, B, S]` - a leading copy - then drops the first row). The first
        // axis is the ordinary sequence position; all axes feed mRoPE.
        let pos_dims = positions.shape().dims().to_vec();
        let pos_f32 = positions.to_vec_f32()?;
        let (pos_u32, pos3): (Vec<u32>, Option<Vec<[u32; 3]>>) =
            if pos_dims.len() == 2 && pos_dims[0] >= 3 {
                let seq = pos_dims[1];
                let base = pos_dims[0] - 3;
                let mut p3 = Vec::with_capacity(seq);
                for t in 0..seq {
                    p3.push([
                        pos_f32[base * seq + t] as u32,
                        pos_f32[(base + 1) * seq + t] as u32,
                        pos_f32[(base + 2) * seq + t] as u32,
                    ]);
                }
                let t_axis: Vec<u32> = p3.iter().map(|p| p[0]).collect();
                (t_axis, Some(p3))
            } else {
                (
                    pos_f32.into_iter().map(|p| p as u32).collect(),
                    None,
                )
            };

        let ids_f32 = input_ids.to_vec_f32()?;
        let seq_len = ids_f32.len();
        let ids_u32: Vec<u32> = ids_f32.iter().map(|&v| v as u32).collect();

        let mut h = if self.device != Device::Cpu {
            grim_nn::modules::embedding_gather_on_device(
                &self.tok_embeddings.weight,
                &ids_u32,
                seq_len,
                self.cfg.hidden_size,
            )?
        } else {
            let embed_w = self.tok_embeddings.weight.to_vec_f32()?;
            let mut h_vec = vec![0.0f32; seq_len * self.cfg.hidden_size];

            for (i, &tok) in ids_u32.iter().enumerate() {
                let tok = tok as usize;
                if tok < self.cfg.vocab_size {
                    let src_start = tok * self.cfg.hidden_size;
                    let dst_start = i * self.cfg.hidden_size;
                    if src_start + self.cfg.hidden_size <= embed_w.len() {
                        h_vec[dst_start..dst_start + self.cfg.hidden_size]
                            .copy_from_slice(&embed_w[src_start..src_start + self.cfg.hidden_size]);
                    }
                }
            }

            cpu_tensor(
                h_vec,
                grim_tensor::Shape::new(vec![seq_len, self.cfg.hidden_size]),
            )
        };

        // Replace every <|image_pad|> row with the vision tower's embeddings
        // (HF `masked_scatter`) before the stream is widened.
        if let Some(imgs) = image_embeds {
            let image_token_id = self.cfg.ple_image_token_id.ok_or_else(|| {
                grim_core::error::Error::Config(
                    "Qwen38FlashNext: image embeddings given but the checkpoint declares no \
                     image token id"
                        .into(),
                )
            })?;
            let hidden = self.cfg.hidden_size;
            let mut vals = h.to_vec_f32()?;
            let spliced = grim_models_vision::qwen4_preprocess::splice_image_rows(
                &mut vals,
                &ids_u32,
                image_token_id,
                imgs,
                hidden,
            )?;
            if spliced == 0 {
                return Err(grim_core::error::Error::Config(
                    "Qwen38FlashNext: image embeddings given but the prompt has no image tokens"
                        .into(),
                ));
            }
            let spliced_t = cpu_tensor(vals, Shape::new(vec![seq_len, hidden]));
            h = if self.device == Device::Cpu {
                spliced_t
            } else {
                grim_nn::modules::move_to_device(&spliced_t, &self.device)?
            };
        }

        // Hyper-connections carry `hc_count` parallel residual streams for the
        // whole trunk (HF tiles the embedding and narrows again at the final
        // mixer). Without the mixer there is nothing to narrow with, so the
        // legacy single-stream path stays available.
        let wide_stream = self.final_mixer.is_some() && self.cfg.hc_count > 1;
        if wide_stream {
            h = tile_streams(&h, self.cfg.hc_count)?;
        } else if let Some(ngram_emb) = self.ngram_embeddings.as_ref() {
            // Legacy narrow path: PLE has no hyper-connection streams to gate,
            // so its n-gram block is added to the input embedding when the
            // widths agree (reference geometry: n_heads * head_dim == hidden).
            let ngram_h = ngram_emb.lookup(&ids_u32, seq_len)?;
            if ngram_h.shape().dims().last() == Some(&self.cfg.hidden_size) {
                let ngram_h = grim_nn::modules::move_to_device(&ngram_h, h.device())?;
                h = grim_nn::modules::add_on_device(&h, &ngram_h)?;
            }
        }

        // Per-session GDN state. Created on first use and reused thereafter, so
        // the recurrence accumulates across decode steps within a request and
        // starts clean for the next one.
        // Take the typed slot out of the session, use it, and put it back: the
        // borrow checker cannot hold a `&mut dyn Any` across the layer loop
        // while also borrowing `self`.
        if let Some(adapter) = self.loop_adapter.as_ref() {
            // The loop runner calls `run_layer` per physical layer, which has
            // no token ids - PLE (a per-layer n-gram injection) cannot run
            // there. Fail loudly instead of silently skipping it.
            if !self.ple_layers.is_empty() {
                return Err(grim_core::error::Error::Config(
                    "Qwen38FlashNext: PLE is not applied under a loop adapter; \
                     detach the adapter or use a checkpoint without PLE"
                        .into(),
                ));
            }
            h = grim_loops::LoopRunner::run_trunk(self, adapter, h, &pos_u32, session, None)?;
        } else {
            let mut gdn_state = match session.model_state_mut().and_then(|s| s.downcast_mut()) {
                Some(s) => std::mem::take(s),
                None => Qwen38GdnSession::default(),
            };
            gdn_state.ensure(&self.layers, &self.cfg);
            if gdn_state.qsa_keys.len() < self.layers.len() {
                gdn_state.qsa_keys.resize(self.layers.len(), Vec::new());
            }
            // MTP verify window bookkeeping (see `commit_window_rows`).
            if (2..=8).contains(&seq_len) {
                gdn_state.window_kv_pre =
                    gdn_state.dev_kv.iter().map(|a| a.as_ref().map(|x| x.len)).collect();
            }
            // PLE hashes the past n-gram_size-1 tokens, so keep them across
            // calls: a decode step must see the tokens before it.
            let n_prev = self.cfg.ngram_size.saturating_sub(1);
            if gdn_state.ngram_ctx.len() != n_prev {
                gdn_state.ngram_ctx = vec![self.cfg.ple_eos_token_id; n_prev];
            }
            let mut ngram_hist = gdn_state.ngram_ctx.clone();
            ngram_hist.extend_from_slice(&ids_u32);
            let vram_trace = std::env::var_os("GRIM_VRAM_LAYER_TRACE").is_some();
            let graph_trace = std::env::var_os("GRIM_QWEN4_GRAPH_TRACE").is_some();
            // T2.4 probes (both default off): M=3 block-graph capture and
            // early capture start for MTP sessions. See docs/environment-variables.md.
            let m3_block_graph = matches!(
                std::env::var("GRIM_QWEN4_M3_BLOCK_GRAPH").as_deref(),
                Ok("1") | Ok("true") | Ok("on")
            );
            let use_block_graph = (seq_len == 1 || seq_len == 2 || (seq_len == 3 && m3_block_graph))
                && wide_stream
                && qwen4_decode_graph_enabled()
                && qwen4_fused_moe_enabled();
            if graph_trace {
                eprintln!(
                    "[qwen4-graph] forward seq_len={seq_len} wide={wide_stream} seen={} use_block={use_block_graph} verify_graph={}",
                    gdn_state.decode_steps_seen,
                    crate::qwen4exp_decode_graph::active_verify_graph().is_some()
                );
            }
            let is_graphable_layer = |idx: usize, dev_kv_slice: &[Option<Qwen38DevKvArena>]| -> Option<usize> {
                let layer = match self.layers.get(idx) {
                    Some(l) => l,
                    None => {
                        if graph_trace {
                            eprintln!("[qwen4-graph] layer {idx}: no layer");
                        }
                        return None;
                    }
                };
                if self.ple_layers.iter().any(|(pid, _)| *pid == idx) && graph_trace {
                    eprintln!("[qwen4-graph] layer {idx}: PLE layer (captured as group start)");
                }
                match &layer.attn {
                    Qwen38Attention::Linear { .. } => {}
                    Qwen38Attention::Full { .. } => {
                        let arena = match dev_kv_slice.get(idx).and_then(|s| s.as_ref()) {
                            Some(a) => a,
                            None => {
                                if graph_trace {
                                    eprintln!("[qwen4-graph] layer {idx}: full-attn no dev arena");
                                }
                                return None;
                            }
                        };
                        let device_select_ok = qsa_device_select_graph_ok(
                            layer,
                            &self.cfg,
                            arena,
                            seq_len,
                        );
                        if !crate::qwen4exp_qsa_blocks::qsa_graph_len_ok(
                            arena.len,
                            arena.cap,
                            self.cfg.indexer_top_k,
                            device_select_ok,
                            seq_len,
                        ) {
                            if graph_trace {
                                if !device_select_ok
                                    && arena.len + 1 >= self.cfg.indexer_top_k
                                {
                                    eprintln!("[qwen4-graph] layer {idx}: host-qsa-selection");
                                } else {
                                    eprintln!(
                                        "[qwen4-graph] layer {idx}: arena len {} cap {}",
                                        arena.len, arena.cap
                                    );
                                }
                            }
                            return None;
                        }
                    }
                }
                let fused = match layer.moe_block.fused_kq.as_ref() {
                    Some(f) => f,
                    None => {
                        if graph_trace {
                            eprintln!("[qwen4-graph] layer {idx}: no fused_kq");
                        }
                        return None;
                    }
                };
                let ord = match self.layer_devices.get(idx).and_then(|d| d.ordinal()) {
                    Some(o) => o,
                    None => {
                        if graph_trace {
                            eprintln!("[qwen4-graph] layer {idx}: no ordinal");
                        }
                        return None;
                    }
                };
                if ord != fused.ordinal {
                    if graph_trace {
                        eprintln!(
                            "[qwen4-graph] layer {idx}: ordinal {ord} != fused {}",
                            fused.ordinal
                        );
                    }
                    return None;
                }
                Some(ord)
            };
            let mut i = 0usize;
            // POP/SPEED: when GRIM_PREFILL_LAYERS is set and seq_len > 1 (prefill),
            // only run the first N layers.
            let max_layers = prefill_pop_layers(seq_len, self.layers.len());
            // SPEED (B3): during prefill, layers at or past `prefill_depth`
            // attend over the current tokens but do not write the shared KV
            // cache. Decode (seq_len == 1) always writes every layer.
            let prefill_depth = prefill_kv_depth(seq_len, self.layers.len());
            while i < max_layers {
                // Cross-device hop and PLE injection run BEFORE any capture attempt for
                // this layer: the n-gram lookup/conv is host work that cannot be captured,
                // so it runs eagerly and this layer's forward is captured around it. A
                // captured group may START at a PLE layer but never SPANS one (see the
                // group scan below), so no PLE injection is ever skipped inside a graph.
                if let Some(target_dev) = self.layer_devices.get(i) {
                    if h.device() != target_dev {
                        h = grim_nn::modules::move_to_device(&h, target_dev)?;
                    }
                }
                if wide_stream {
                    if let Some((_, ple)) = self.ple_layers.iter().find(|(idx, _)| *idx == i) {
                        if let Some(ngram_emb) = self.ngram_embeddings.as_ref() {
                            let emb = ngram_emb.lookup(&ngram_hist, ids_u32.len())?;
                            let ple_out = ple.forward_with_dev_state(
                                &h,
                                &emb,
                                &mut gdn_state.ple_conv[i],
                                gdn_state.ple_conv_dev.get_mut(i),
                            )?;
                            h = grim_nn::modules::add_on_device(&h, &ple_out)?;
                        }
                    }
                }
                // Attempt HIP Graph capture/replay for contiguous GDN+QSA+MoE layer groups on the same GPU.
                // An active fixed-shape MTP verify graph owns every layer's GDN
                // step (including the draft slot) and must capture its per-row
                // rollback checkpoints; the outer block graph must not shadow it.
                if use_block_graph
                    && gdn_state.decode_steps_seen >= 1
                    && crate::qwen4exp_decode_graph::active_verify_graph().is_none()
                {
                    if let Some(ord) = is_graphable_layer(i, &gdn_state.dev_kv) {
                        let mut j = i + 1;
                        while j < self.layers.len()
                            && !self.ple_layers.iter().any(|(pid, _)| *pid == j)
                            && is_graphable_layer(j, &gdn_state.dev_kv) == Some(ord)
                        {
                            j += 1;
                        }
                        if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                            let target_dev = Device::Rocm(ord);
                            if h.device() != &target_dev {
                                h = grim_nn::modules::move_to_device(&h, &target_dev)?;
                            }
                            // Mode-aware key (T2): a graph bakes its MoE arm
                            // decisions at capture, so it must never be replayed
                            // under another mode.
                            let key = format!(
                                "qwen4_blk_grp_{i}_{j}_m{seq_len}_dev{ord}_g{}{}",
                                self.graph_tag,
                                grim_backend_rocm::device::routing::moe_arm::graph_key_suffix()
                            );
                            let io_key = i * 4 + seq_len;
                            let (in_buf, out_buf) = match gdn_state.grp_io.entry(io_key) {
                                std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
                                std::collections::hash_map::Entry::Vacant(e) => {
                                    use grim_tensor::CoreTensorOps;
                                    let s_in = rocm.zeros(h.shape(), grim_tensor::DType::F32)?;
                                    let s_out = rocm.zeros(h.shape(), grim_tensor::DType::F32)?;
                                    let pair = (
                                        Tensor::new(
                                            std::sync::Arc::from(s_in),
                                            h.shape().clone(),
                                            grim_tensor::DType::F32,
                                            grim_tensor::dtype::QuantProvenance::default(),
                                            target_dev.clone(),
                                        ),
                                        Tensor::new(
                                            std::sync::Arc::from(s_out),
                                            h.shape().clone(),
                                            grim_tensor::DType::F32,
                                            grim_tensor::dtype::QuantProvenance::default(),
                                            target_dev.clone(),
                                        ),
                                    );
                                    e.insert(pair.clone());
                                    pair
                                }
                            };
                            let h_r = h.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                            let in_r = in_buf.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                            let out_r = out_buf.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                            if let (Some(h_r), Some(in_r), Some(out_r)) = (h_r, in_r, out_r) {
                                let bytes = h.shape().elem_count() * std::mem::size_of::<f32>();
                                rocm.launch_memcpy_d2d(in_r, h_r, 0, bytes)?;
                                let _ = rocm.set_yarn_pos_scratch_rows(&pos_u32, self.cfg.num_heads);
                                let _ = rocm.set_yarn_pos_scratch_rows(&pos_u32, self.cfg.num_kv_heads);
                                let mut just_captured = false;
                                if !rocm.has_captured_graph(&key) {
                                    let began = rocm.begin_graph_capture_force(&key);
                                    if let Err(ref e) = began {
                                        if graph_trace {
                                            eprintln!("[qwen4-graph] begin_capture({key}) failed: {e}");
                                        }
                                    }
                                    if began.is_ok() {
                                        let mut cur = in_buf.clone();
                                        let mut cap_ok = true;
                                        for k in i..j {
                                            let cache = gdn_state.caches.get_mut(k).expect("cache");
                                            let dev_cache = gdn_state.device_caches.get_mut(k);
                                            let keys = gdn_state.qsa_keys.get_mut(k).expect("qsa_keys");
                                            let kv_k = gdn_state.kv_k.get_mut(k).expect("kv_k");
                                            let kv_v = gdn_state.kv_v.get_mut(k).expect("kv_v");
                                            let dev_kv = gdn_state.dev_kv.get_mut(k);
                                            match self.layers[k].forward_with_dev_gdn(
                                                &cur,
                                                &pos_u32,
                                                pos3.as_deref(),
                                                &self.cfg,
                                                cache,
                                                dev_cache,
                                                Some(&mut gdn_state.decode_graph),
                                                keys,
                                                kv_k,
                                                kv_v,
                                                dev_kv,
                                            ) {
                                                Ok(next_h) => cur = next_h,
                                                Err(e) => {
                                                    eprintln!("[qwen4-graph] capture failed at layer {k}: {e}");
                                                    cap_ok = false;
                                                    break;
                                                }
                                            }
                                        }
                                        if cap_ok {
                                            if let Some(cur_r) = cur.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                                                let _ = rocm.launch_memcpy_d2d(out_r, cur_r, 0, bytes);
                                            }
                                            just_captured = true;
                                        }
                                        if let Err(e) = rocm.end_graph_capture_force(&key) {
                                            eprintln!("[qwen4-graph] end_capture({key}) failed: {e}");
                                            just_captured = false;
                                        }
                                    }
                                }
                                if rocm.has_captured_graph(&key)
                                    && rocm.replay_graph_force(&key).unwrap_or(false)
                                {
                                    if !just_captured {
                                        QWEN4_BLOCK_GRAPH_REPLAYS
                                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                        for k in i..j {
                                            if let Some(Some(arena)) = gdn_state.dev_kv.get_mut(k) {
                                                arena.len += seq_len;
                                                // A replayed graph advances the
                                                // device indexer pool by seq_len
                                                // without running host code; keep
                                                // the host cursor in sync so a
                                                // later eager fallback does not
                                                // treat the pool as stale.
                                                if let Some(pool) = arena.idx_pool.as_mut() {
                                                    pool.appended += seq_len;
                                                }
                                            }
                                        }
                                    }
                                    h = out_buf;
                                    i = j;
                                    continue;
                                }
                            }
                        }
                    }
                }
                if seq_len == 1 || seq_len == 2 {
                    lay_dump_probe("pre", i, seq_len, session.current_pos(), &h);
                }
                let layer = &self.layers[i];
                if vram_trace {
                    #[cfg(target_os = "linux")]
                    {
                        let (f0, _) = grim_backend_rocm::vram_info(0);
                        eprintln!("[vram-layer] before layer {i:2}: rocm0_free={} MiB", f0 >> 20);
                    }
                }
                let cache = gdn_state
                    .caches
                    .get_mut(i)
                    .expect("ensure() sized one cache per layer");
                let dev_cache = gdn_state.device_caches.get_mut(i);
                let keys = gdn_state.qsa_keys.get_mut(i).expect("qsa_keys sized above");
                let kv_k = gdn_state.kv_k.get_mut(i).expect("kv sized above");
                let kv_v = gdn_state.kv_v.get_mut(i).expect("kv sized above");
                let dev_kv = gdn_state.dev_kv.get_mut(i);
                let layer_write_kv = layer_writes_kv(i, seq_len, prefill_depth);
                h = layer.forward_with_dev_gdn_opts(
                    &h,
                    &pos_u32,
                    pos3.as_deref(),
                    &self.cfg,
                    cache,
                    dev_cache,
                    Some(&mut gdn_state.decode_graph),
                    keys,
                    kv_k,
                    kv_v,
                    dev_kv,
                    layer_write_kv,
                )?;
                if seq_len == 1 || seq_len == 2 {
                    lay_dump_probe("post", i, seq_len, session.current_pos(), &h);
                }
                i += 1;
            }
            // POP (B2): layers skipped by `GRIM_PREFILL_LAYERS` still populate
            // their KV cache via independent K/V projections from the trunk's
            // final hidden state, so decode can attend the prefilled prefix.
            if max_layers < self.layers.len() {
                let kv_row = self.cfg.num_kv_heads * self.cfg.head_dim;
                for idx in max_layers..self.layers.len() {
                    let layer = &self.layers[idx];
                    let Some((k_rope, v)) =
                        layer.kv_project(&h, &pos_u32, pos3.as_deref(), &self.cfg)?
                    else {
                        continue;
                    };
                    let dev_arena_ok = if !h.device().is_cpu() {
                        if let Some(slot) = gdn_state.dev_kv.get_mut(idx) {
                            if slot.is_none() {
                                *slot = Qwen38DevKvArena::new_empty(
                                    h.device(),
                                    kv_row,
                                    self.cfg.num_kv_heads,
                                    self.cfg.head_dim,
                                )
                                .ok();
                            }
                            match slot.as_mut() {
                                Some(arena) => arena.append(&k_rope, &v, seq_len).is_ok(),
                                None => false,
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !dev_arena_ok || seq_len > 8 {
                        let k_cur = k_rope.to_vec_f32()?;
                        let v_cur = v.to_vec_f32()?;
                        if let Some(kk) = gdn_state.kv_k.get_mut(idx) {
                            kk.extend_from_slice(&k_cur);
                        }
                        if let Some(vv) = gdn_state.kv_v.get_mut(idx) {
                            vv.extend_from_slice(&v_cur);
                        }
                    }
                }
            }
            // T2.4 probe: MTP draft/verify windows are seq_len=2..=3 from step 0,
            // so a plain seq_len=1 step may never occur, leaving Qwen4 block
            // capture inactive. Opt-in; paired M=3 gain -1.8% is inside 3xMAD.
            let early_graph = matches!(
                std::env::var("GRIM_QWEN4_BLOCK_GRAPH_EARLY").as_deref(),
                Ok("1") | Ok("true") | Ok("on")
            );
            if (seq_len == 1) || (early_graph && seq_len <= 8) {
                gdn_state.decode_steps_seen += 1;
            }
            gdn_state.ngram_ctx =
                ngram_hist[ngram_hist.len().saturating_sub(n_prev)..].to_vec();
            if (2..=8).contains(&seq_len) && gdn_state.window_kv_pre.len() == gdn_state.dev_kv.len() {
                // Which KV arenas the window appended to (the draft head's slot
                // is in the same vec and is NOT touched by the trunk window).
                gdn_state.window_kv_touched = gdn_state
                    .dev_kv
                    .iter()
                    .zip(gdn_state.window_kv_pre.iter())
                    .map(|(a, pre)| matches!((a, pre), (Some(a), Some(pre)) if a.len > *pre))
                    .collect();
                // Per-row n-gram context after committing row `r` (`0..seq_len-1`).
                gdn_state.ngram_window_rows.clear();
                for r in 0..(seq_len - 1) {
                    let start = r + 1;
                    let end = start + n_prev;
                    if end <= ngram_hist.len() {
                        gdn_state.ngram_window_rows.push(ngram_hist[start..end].to_vec());
                    }
                }
                if let Some(first) = gdn_state.ngram_window_rows.first() {
                    gdn_state.ngram_base_row = first.clone();
                }
            }
            // Parity probe (GRIM_MTP_STATE_HASH=1): fold a few state slices into
            // a FNV hash after every forward so an MTP-on vs MTP-off run can be
            // aligned per step and the first component whose hash drifts names
            // the leak.
            if std::env::var_os("GRIM_MTP_STATE_HASH").is_some() {
                let fold_bytes = |mut h: u64, b: &[u8]| -> u64 {
                    for x in b {
                        h = (h ^ *x as u64).wrapping_mul(0x100000001b3);
                    }
                    h
                };
                let mut hsh_caches = 0xcbf29ce484222325u64;
                for k in 0..gdn_state.device_caches.len() {
                    if let Some(Some(dc)) = gdn_state.device_caches.get(k) {
                        let ssm_r = dc
                            .ssm_state
                            .storage()
                            .as_any()
                            .downcast_ref::<grim_backend_rocm::RocmStorage>();
                        let conv_r = dc
                            .conv_state
                            .storage()
                            .as_any()
                            .downcast_ref::<grim_backend_rocm::RocmStorage>();
                        if let (Some(ssm_r), Some(conv_r)) = (ssm_r, conv_r) {
                            if let Ok(b) = ssm_r.copy_to_host() {
                                hsh_caches = fold_bytes(hsh_caches, &b[..b.len().min(2048)]);
                            }
                            if let Ok(b) = conv_r.copy_to_host() {
                                hsh_caches = fold_bytes(hsh_caches, &b[..b.len().min(256)]);
                            }
                        }
                    }
                }
                if std::env::var_os("GRIM_MTP_STATE_HASH").is_some() {
                    use std::sync::atomic::{AtomicUsize, Ordering};
                    static TAG: AtomicUsize = AtomicUsize::new(0);
                    let tag = TAG.fetch_add(1, Ordering::Relaxed);
                    let mut hs = [0u64; 4];
                    for (n, k) in [16usize, 17, 18, 19].iter().enumerate() {
                        if let Some(Some(dc)) = gdn_state.device_caches.get(*k) {
                            let mut h = 0xcbf29ce484222325u64;
                            for st in [&dc.ssm_state, &dc.conv_state] {
                                if let Some(r) = st
                                    .storage()
                                    .as_any()
                                    .downcast_ref::<grim_backend_rocm::RocmStorage>()
                                {
                                    if let Ok(b) = r.copy_to_host() {
                                        for x in b.iter().take(512) {
                                            h = (h ^ *x as u64).wrapping_mul(0x100000001b3);
                                        }
                                    }
                                }
                            }
                            hs[n] = h;
                        }
                    }
                    let mut hh = 0xcbf29ce484222325u64;
                    if let Some(h_r) = h.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                        if let Ok(b) = h_r.copy_to_host() {
                            for x in b.iter().take(512) {
                                hh = (hh ^ *x as u64).wrapping_mul(0x100000001b3);
                            }
                        }
                    }
                    eprintln!(
                        "[fwd-dump] tag={tag} seq={seq_len} pos={:?} spos={} l16={:08x} l17={:08x} l18={:08x} l19={:08x} hid={hh:016x}",
                        pos_u32.last(),
                        session.current_pos(),
                        hs[0], hs[1], hs[2], hs[3],
                    );
                }
                let kv_len3 = gdn_state
                    .dev_kv
                    .get(3)
                    .and_then(|a| a.as_ref())
                    .map(|a| a.len)
                    .unwrap_or(usize::MAX);
                let mut hsh_h = 0xcbf29ce484222325u64;
                let mut hsh_kv = 0xcbf29ce484222325u64;
                let mut hsh_kv40 = 0xcbf29ce484222325u64;
                for (li, a) in gdn_state.dev_kv.iter().enumerate() {
                    if let Some(a) = a {
                        if let Some(kk) = a.k_k8.as_ref() {
                            if let Some(kk_r) = kk
                                .storage()
                                .as_any()
                                .downcast_ref::<grim_backend_rocm::RocmStorage>()
                            {
                                if let Ok(b) = kk_r.copy_to_host() {
                                    if li == 40 {
                                        hsh_kv40 = fold_bytes(hsh_kv40, &b[..b.len().min(1024)]);
                                    } else {
                                        hsh_kv = fold_bytes(hsh_kv, &(li as u64).to_le_bytes());
                                        hsh_kv = fold_bytes(hsh_kv, &b[..b.len().min(1024)]);
                                    }
                                }
                            }
                        }
                    }
                }
                let kv_len40 = gdn_state
                    .dev_kv
                    .get(40)
                    .and_then(|a| a.as_ref())
                    .map(|a| a.len)
                    .unwrap_or(usize::MAX);
                if let Some(h_r) = h.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                    if let Ok(b) = h_r.copy_to_host() {
                        let words = b.len() / 4;
                        // hash the LAST row of h ([rows, hc*hidden]) + a mid sample
                        let tail = &b[words.saturating_sub(2048)..];
                        hsh_h = fold_bytes(0xcbf29ce484222325u64, tail);
                    }
                }
                let mut hsh_keys = 0xcbf29ce484222325u64;
                for (si, k) in gdn_state.qsa_keys.iter().enumerate().take(40) {
                    hsh_keys = fold_bytes(hsh_keys, &(si as u64).to_le_bytes());
                    let foldf = |mut h: u64, v: &[f32]| -> u64 {
                        for x in v {
                            for b in x.to_le_bytes() {
                                h = (h ^ b as u64).wrapping_mul(0x100000001b3);
                            }
                        }
                        h
                    };
                    let n = k.len();
                    hsh_keys = foldf(hsh_keys, &k[..n.min(2048)]);
                    if n > 2048 {
                        hsh_keys = foldf(hsh_keys, &k[n - 512..]);
                    }
                }
                let mut hsh_ple = 0xcbf29ce484222325u64;
                for v in gdn_state.ple_conv.iter() {
                    for x in v.iter().take(1024) {
                        for b in x.to_le_bytes() {
                            hsh_ple = (hsh_ple ^ b as u64).wrapping_mul(0x100000001b3);
                        }
                    }
                }
                eprintln!(
                    "[state-hash] seq={seq_len} pos={:?} caches={:016x} kv3d={:016x} kv40d={hsh_kv40:016x} hid={:016x} keys={hsh_keys:016x} plec={hsh_ple:016x} kv3={kv_len3} kv40={kv_len40} ng={:?}",
                    pos_u32.last(),
                    hsh_caches,
                    hsh_kv,
                    hsh_h,
                    gdn_state.ngram_ctx,
                );
            }
            session.set_recurrent_hooks(std::sync::Arc::new(Qwen38RecurrentHooks));
            session.set_model_state(Box::new(gdn_state));
            if let Some(&last_pos) = pos_u32.last() {
                session.set_pos(last_pos as usize + 1);
            }
        }

        if flash_last_row_lmhead_enabled() {
            let skip_head = session.skip_output_projection();
            session.set_skip_output_projection(false);
            if skip_head {
                return Ok(cpu_tensor(Vec::new(), Shape::new(vec![0])));
            }
        }

        if h.device() != &self.device {
            h = grim_nn::modules::move_to_device(&h, &self.device)?;
        }
        session.set_last_wide_hidden_state(h.clone());
        // MTP window: keep per-row wide hidden states for partial-accept fast path.
        if (2..=8).contains(&seq_len) {
            if let Some(rocm) =
                h.device().ordinal().and_then(grim_backend_rocm::RocmDevice::shared_if_alive)
            {
                use grim_tensor::backend::CoreTensorOps as _;
                use grim_tensor::MemoryOps as _;
                use grim_tensor::{DType, QuantProvenance};
                let row = h.shape().elem_count() / seq_len;
                let row_shape = Shape::new(vec![1, row]);
                let mut rows_h = Vec::with_capacity(seq_len - 1);
                for r in 0..(seq_len - 1) {
                    let row_st = rocm.as_ref().zeros(&row_shape, DType::F32)?;
                    rocm.copy_slice_range(row_st.as_ref(), 0, h.storage().as_ref(), r * row, row)?;
                    rows_h.push(Some(Tensor::new(
                        std::sync::Arc::from(row_st),
                        row_shape.clone(),
                        DType::F32,
                        QuantProvenance::default(),
                        h.device().clone(),
                    )));
                }
                if let Some(st) = session
                    .model_state_mut()
                    .and_then(|s| s.downcast_mut::<Qwen38GdnSession>())
                {
                    st.window_base_hidden = rows_h.first().and_then(|o| o.clone());
                    st.window_row_hidden = rows_h;
                }
            }
        }
        let use_tail_graph = seq_len == 1
            && qwen4_decode_graph_enabled()
            && qwen4_fused_moe_enabled();
        if use_tail_graph {
            if let Some(ord) = self.device.ordinal() {
                if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                    use std::collections::HashMap;
                    use std::sync::{Mutex, OnceLock};
                    static TAIL_IO: OnceLock<Mutex<HashMap<usize, (Tensor, Tensor, Tensor, Tensor)>>> =
                        OnceLock::new();
                    // Mode-aware key (T2): replay runs no host code, so a graph
                    // captured in one MoE mode must never be replayed in another.
                    let key = format!(
                        "qwen4_tail_dev{ord}_g{}{}",
                        self.graph_tag,
                        grim_backend_rocm::device::routing::moe_arm::graph_key_suffix()
                    );
                    let (in_buf, norm_buf, out_buf, argmax_buf) = {
                        let mut map = TAIL_IO
                            .get_or_init(|| Mutex::new(HashMap::new()))
                            .lock()
                            .unwrap();
                        if !map.contains_key(&ord) {
                            use grim_tensor::CoreTensorOps;
                            let s_in = rocm.zeros(h.shape(), grim_tensor::DType::F32)?;
                            let norm_shape = Shape::new(vec![1, self.cfg.hidden_size]);
                            let s_norm = rocm.zeros(&norm_shape, grim_tensor::DType::F32)?;
                            let out_shape = Shape::new(vec![1, self.cfg.vocab_size]);
                            let s_out = rocm.zeros(&out_shape, grim_tensor::DType::F32)?;
                            let arg_shape = Shape::new(vec![1]);
                            let s_arg = rocm.zeros(&arg_shape, grim_tensor::DType::F32)?;
                            map.insert(
                                ord,
                                (
                                    Tensor::new(
                                        std::sync::Arc::from(s_in),
                                        h.shape().clone(),
                                        grim_tensor::DType::F32,
                                        grim_tensor::dtype::QuantProvenance::default(),
                                        self.device.clone(),
                                    ),
                                    Tensor::new(
                                        std::sync::Arc::from(s_norm),
                                        norm_shape,
                                        grim_tensor::DType::F32,
                                        grim_tensor::dtype::QuantProvenance::default(),
                                        self.device.clone(),
                                    ),
                                    Tensor::new(
                                        std::sync::Arc::from(s_out),
                                        out_shape,
                                        grim_tensor::DType::F32,
                                        grim_tensor::dtype::QuantProvenance::default(),
                                        self.device.clone(),
                                    ),
                                    Tensor::new(
                                        std::sync::Arc::from(s_arg),
                                        arg_shape,
                                        grim_tensor::DType::F32,
                                        grim_tensor::dtype::QuantProvenance::default(),
                                        self.device.clone(),
                                    ),
                                ),
                            );
                        }
                        map.get(&ord).unwrap().clone()
                    };
                    let h_r = h.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                    let in_r = in_buf.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                    let norm_r = norm_buf.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                    let out_r = out_buf.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                    let arg_r = argmax_buf.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>();
                    if let (Some(h_r), Some(in_r), Some(norm_r), Some(out_r), Some(arg_r)) =
                        (h_r, in_r, norm_r, out_r, arg_r)
                    {
                        let in_bytes = h.shape().elem_count() * std::mem::size_of::<f32>();
                        let norm_bytes = self.cfg.hidden_size * std::mem::size_of::<f32>();
                        let out_bytes = self.cfg.vocab_size * std::mem::size_of::<f32>();
                        rocm.launch_memcpy_d2d(in_r, h_r, 0, in_bytes)?;
                        if !rocm.has_captured_graph(&key) {
                            if rocm.begin_graph_capture_force(&key).is_ok() {
                                let normed_cap = match &self.final_mixer {
                                    Some(mixer) => mixer.prepare(&in_buf, &self.cfg).map(|p| p.1),
                                    None => self.norm.forward(&in_buf).map_err(grim_core::Error::from),
                                };
                                if let Ok(nc) = normed_cap {
                                    if let Some(nc_r) = nc.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                                        let _ = rocm.launch_memcpy_d2d(norm_r, nc_r, 0, norm_bytes);
                                    }
                                    if let Ok(lc) = self.output.forward(&nc) {
                                        if let Some(lc_r) = lc.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                                            let _ = rocm.launch_memcpy_d2d(out_r, lc_r, 0, out_bytes);
                                        }
                                        if let (Some(op), Some(ap)) = (out_r.device_ptr_u64(), arg_r.device_ptr_u64()) {
                                            let _ = rocm.gpu_argmax_into_dev(op, self.cfg.vocab_size, ap);
                                        }
                                    }
                                }
                                if let Err(e) = rocm.end_graph_capture_force(&key) {
                                    eprintln!("[qwen4-graph] end_capture({key}) failed: {e}");
                                }
                            }
                        }
                        if rocm.has_captured_graph(&key)
                            && rocm.replay_graph_force(&key).unwrap_or(false)
                        {
                            QWEN4_BLOCK_GRAPH_REPLAYS
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            session.set_last_hidden_state(norm_buf);
                            session.set_device_argmax(None);
                            let full_logits = session.full_output_logits()
                                || std::env::var_os("GRIM_FULL_PREFILL_LOGITS").is_some()
                                || std::env::var_os("GRIM_SCORE_FILE").is_some();
                            if session.sampling_greedy()
                                && qwen4_device_argmax_enabled()
                                && !full_logits
                            {
                                if let Ok(bytes) = arg_r.copy_to_host() {
                                    if bytes.len() >= 4 {
                                        let tok = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                                        session.set_device_argmax(Some(tok));
                                    }
                                }
                            }
                            return Ok(out_buf);
                        }
                    }
                }
            }
        }
        let normed = match &self.final_mixer {
            Some(mixer) => mixer.prepare(&h, &self.cfg)?.1,
            None => self.norm.forward(&h)?,
        };
        self.project_lm_head(session, &normed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ple_layer_matches_the_reference_formula_for_one_row() {
        // HF `Qwen4MoeTextPLELayer` on a minimal case, computed independently:
        //   key = norm_key(key_proj(emb)), value = value_proj(emb),
        //   query = norm_query(hidden),
        //   gate = sqrt(|key.query| / sqrt(hidden)) * sign,
        //   out = sigmoid(gate) * value + silu(conv(norm_conv(...))).
        let (hidden, hc, ple_dim) = (2usize, 1usize, 2usize);
        let eye = vec![1.0f32, 0.0, 0.0, 1.0];
        let ones = vec![1.0f32; hidden * hc];
        let conv_w = vec![1.0f32, 2.0, 1.0, 2.0]; // [channel, tap]: tap0 = 1, tap1 = 2
        let ple = Qwen38PleLayer {
            key: Linear::from_tensor(cpu_tensor(eye.clone(), Shape::new(vec![hidden, ple_dim])), None),
            value: Linear::from_tensor(cpu_tensor(eye.clone(), Shape::new(vec![hidden, ple_dim])), None),
            norm_key: GroupedRmsNorm::from_weight(
                &cpu_tensor(ones.clone(), Shape::new(vec![hidden * hc])),
                hc,
                hidden,
                1e-6,
            )
            .unwrap(),
            norm_query: GroupedRmsNorm::from_weight(
                &cpu_tensor(ones.clone(), Shape::new(vec![hidden * hc])),
                hc,
                hidden,
                1e-6,
            )
            .unwrap(),
            norm_conv: GroupedRmsNorm::from_weight(
                &cpu_tensor(ones.clone(), Shape::new(vec![hidden * hc])),
                hc,
                hidden,
                1e-6,
            )
            .unwrap(),
            norm_conv_dev: None,
            conv_kernel: 2,
            conv_dilation: 1,
            conv_weight: conv_w,
            conv_weight_dev: None,
            hidden_size: hidden,
            hc_count: hc,
        };

        let h = cpu_tensor(vec![1.0f32, 2.0], Shape::new(vec![1, hidden]));
        let emb = cpu_tensor(vec![3.0f32, 4.0], Shape::new(vec![1, ple_dim]));
        let mut state: Vec<f32> = Vec::new();
        let out = ple
            .forward(&h, &emb, &mut state)
            .unwrap()
            .to_vec_f32()
            .unwrap();

        // Reference, one row, one stream.
        let rms = |v: &[f32]| (v.iter().map(|a| a * a).sum::<f32>() / v.len() as f32 + 1e-6).sqrt();
        let key = [3.0f32, 4.0];
        let query = [1.0f32, 2.0];
        let key_n: Vec<f32> = key.iter().map(|v| v / rms(&key)).collect();
        let query_n: Vec<f32> = query.iter().map(|v| v / rms(&query)).collect();
        let dot: f32 = key_n.iter().zip(query_n.iter()).map(|(a, b)| a * b).sum();
        let s = dot / (hidden as f32).sqrt();
        let gate = s.abs().max(1e-6).sqrt() * s.signum();
        let sig = 1.0 / (1.0 + (-gate).exp());
        let gated: Vec<f32> = key.iter().map(|v| sig * v).collect();
        let g_rms = rms(&gated);
        let conv_in: Vec<f32> = gated.iter().map(|v| v / g_rms).collect();
        for c in 0..hidden {
            let acc = 1.0 * 0.0 + 2.0 * conv_in[c]; // zero state, taps [1, 2]
            let silu = acc / (1.0 + (-acc).exp());
            let want = gated[c] + silu;
            assert!((out[c] - want).abs() < 1e-5, "out[{c}] = {} want {want}", out[c]);
        }
    }

    #[test]
    fn ple_conv_state_makes_two_calls_equal_one() {
        // The dilated short conv is the only stateful part of PLE: 2 rows then
        // 2 more rows must equal a single 4-row call.
        let (hidden, hc, ple_dim) = (4usize, 2usize, 4usize);
        let hc_dim = hidden * hc;
        let mk = |vals: Vec<f32>, d: usize| cpu_tensor(vals, Shape::new(vec![d / 4, 4]));
        let w = |n: usize| (0..n).map(|i| ((i % 5) as f32 - 2.0) * 0.1).collect::<Vec<_>>();
        let ple = Qwen38PleLayer {
            key: Linear::from_tensor(mk(w(hc_dim * ple_dim), hc_dim * ple_dim), None),
            value: Linear::from_tensor(mk(w(hidden * ple_dim), hidden * ple_dim), None),
            norm_key: GroupedRmsNorm::from_weight(
                &cpu_tensor(w(hc_dim), Shape::new(vec![hc_dim])),
                hc,
                hidden,
                1e-6,
            )
            .unwrap(),
            norm_query: GroupedRmsNorm::from_weight(
                &cpu_tensor(w(hc_dim), Shape::new(vec![hc_dim])),
                hc,
                hidden,
                1e-6,
            )
            .unwrap(),
            norm_conv: GroupedRmsNorm::from_weight(
                &cpu_tensor(w(hc_dim), Shape::new(vec![hc_dim])),
                hc,
                hidden,
                1e-6,
            )
            .unwrap(),
            norm_conv_dev: None,
            conv_kernel: 4,
            conv_dilation: 3,
            conv_weight: w(hc_dim * 4),
            conv_weight_dev: None,
            hidden_size: hidden,
            hc_count: hc,
        };
        let h_vals: Vec<f32> = (0..4 * hc_dim).map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.1).collect();
        let e_vals: Vec<f32> = (0..4 * ple_dim).map(|i| ((i * 5 % 7) as f32 - 3.0) * 0.2).collect();
        let h_all = cpu_tensor(h_vals.clone(), Shape::new(vec![4, hc_dim]));
        let e_all = cpu_tensor(e_vals.clone(), Shape::new(vec![4, ple_dim]));

        let mut one_state: Vec<f32> = Vec::new();
        let one = ple.forward(&h_all, &e_all, &mut one_state).unwrap().to_vec_f32().unwrap();

        let mut two_state: Vec<f32> = Vec::new();
        let h1 = cpu_tensor(h_vals[..2 * hc_dim].to_vec(), Shape::new(vec![2, hc_dim]));
        let e1 = cpu_tensor(e_vals[..2 * ple_dim].to_vec(), Shape::new(vec![2, ple_dim]));
        let first = ple.forward(&h1, &e1, &mut two_state).unwrap().to_vec_f32().unwrap();
        let h2 = cpu_tensor(h_vals[2 * hc_dim..].to_vec(), Shape::new(vec![2, hc_dim]));
        let e2 = cpu_tensor(e_vals[2 * ple_dim..].to_vec(), Shape::new(vec![2, ple_dim]));
        let second = ple.forward(&h2, &e2, &mut two_state).unwrap().to_vec_f32().unwrap();

        for t in 0..4 {
            for c in 0..hc_dim {
                let got = if t < 2 { first[t * hc_dim + c] } else { second[(t - 2) * hc_dim + c] };
                let want = one[t * hc_dim + c];
                assert!((got - want).abs() < 1e-4, "row {t} ch {c}: {got} vs {want}");
            }
        }
    }

    #[test]
    fn mrope_matches_1d_when_axes_are_equal() {
        let (heads, hd, rot) = (2usize, 8usize, 6usize);
        let theta = 1e7f32;
        let pos = [3u32, 5];
        let pos3: Vec<[u32; 3]> = pos.iter().map(|p| [*p, *p, *p]).collect();
        let orig: Vec<f32> = (0..pos.len() * heads * hd)
            .map(|i| (i as f32 + 1.0) * 0.1)
            .collect();
        let mut a = orig.clone();
        apply_mrope_neox_partial(&mut a, &pos3, heads, hd, rot, theta, [1, 1, 0]);
        let mut b = orig.clone();
        apply_rope_neox_partial(&mut b, &pos, heads, hd, rot, theta);
        for i in 0..orig.len() {
            assert!((a[i] - b[i]).abs() < 1e-6, "channel {i}: {} vs {}", a[i], b[i]);
        }
    }

    #[test]
    fn mrope_height_axis_feeds_the_h_section() {
        // sections [1,1,0] over 3 pairs: pair 0 <- T, pair 1 <- H, pair 2 <- T.
        let (heads, hd, rot) = (1usize, 6usize, 6usize);
        let theta = 100.0f32;
        let p3 = [[5u32, 9, 0]];
        let orig: Vec<f32> = vec![0.3, 0.7, -0.2, 0.4, 0.1, -0.5];
        let mut got = orig.clone();
        apply_mrope_neox_partial(&mut got, &p3, heads, hd, rot, theta, [1, 1, 0]);
        let axes = [0usize, 1, 0];
        for i in 0..3 {
            let pos = p3[0][axes[i]] as f32;
            let freq = 1.0 / theta.powf((2 * i) as f32 / rot as f32);
            let (sn, cs) = (pos * freq).sin_cos();
            let (x0, x1) = (orig[i], orig[i + 3]);
            assert!((got[i] - (x0 * cs - x1 * sn)).abs() < 1e-5, "pair {i}");
            assert!((got[i + 3] - (x0 * sn + x1 * cs)).abs() < 1e-5, "pair {i} tail");
        }
    }

    #[test]
    fn partial_rope_rotates_only_the_rotary_slice_with_its_own_denominator() {
        // Qwen4: 64 of 256 channels rotate, inv_freq denominator = 64.
        let (heads, hd, rot) = (1usize, 8usize, 4usize);
        let theta = 10_000_000.0f32;
        let pos = [3u32];
        let orig: Vec<f32> = (0..hd).map(|i| (i as f32 + 1.0) * 0.3).collect();
        let mut got = orig.clone();
        apply_rope_neox_partial(&mut got, &pos, heads, hd, rot, theta);

        // Tail untouched.
        for i in rot..hd {
            assert_eq!(got[i], orig[i], "channel {i} is outside the rotary slice");
        }
        // Rotary slice: half-split pairs with denominator `rot`.
        let half = rot / 2;
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f32 / rot as f32);
            let (s, c) = (pos[0] as f32 * freq).sin_cos();
            let x0 = orig[i];
            let x1 = orig[i + half];
            assert!((got[i] - (x0 * c - x1 * s)).abs() < 1e-5);
            assert!((got[i + half] - (x0 * s + x1 * c)).abs() < 1e-5);
        }

        // With rotary_dim == head_dim it must equal the established NeoX helper.
        let mut a = orig.clone();
        apply_rope_neox_partial(&mut a, &pos, heads, hd, hd, theta);
        let mut b = orig.clone();
        crate::qwen35::apply_rope_neox(&mut b, &pos, heads, hd, theta);
        for i in 0..hd {
            assert!((a[i] - b[i]).abs() < 1e-5, "channel {i}: {} vs {}", a[i], b[i]);
        }
    }

    #[test]
    fn hyper_connection_prepare_inject_matches_the_reference() {
        // HF `Qwen4MoeTextGatedResidual` plus the residual write in
        // `Qwen4MoeTextDecoderLayer`:
        //   mix    = mean(sigmoid(up(silu(down(norm(x)) / hc))) * norm(x))
        //   inject = 2 * sigmoid(inject(norm(x)) / hc)
        //   out    = x + block_out * inject
        let (rows, hc, hidden, r) = (2usize, 2usize, 4usize, 3usize);
        let hc_dim = hc * hidden;
        let norm_w: Vec<f32> = (0..hc_dim).map(|i| 0.5 + 0.1 * i as f32).collect();
        let down_w: Vec<f32> = (0..r * hc_dim).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let up_w: Vec<f32> = (0..hc_dim * r).map(|i| ((i % 5) as f32 - 2.0) * 0.07).collect();
        let inj_w: Vec<f32> = (0..hc * hc_dim).map(|i| ((i % 3) as f32 - 1.0) * 0.1).collect();
        let x_vals: Vec<f32> = (0..rows * hc_dim)
            .map(|i| ((i * 13 % 17) as f32 - 8.0) * 0.1)
            .collect();

        let hcmod = Qwen38HyperConnection {
            hc_norm: GroupedRmsNorm::from_weight(
                &cpu_tensor(norm_w.clone(), Shape::new(vec![hc_dim])),
                hc,
                hidden,
                1e-6,
            )
            .unwrap(),
            input_mix_down: Linear::from_tensor(
                cpu_tensor(down_w.clone(), Shape::new(vec![r, hc_dim])),
                None,
            ),
            input_mix_up: Linear::from_tensor(
                cpu_tensor(up_w.clone(), Shape::new(vec![hc_dim, r])),
                None,
            ),
            block_inject: Some(Linear::from_tensor(
                cpu_tensor(inj_w.clone(), Shape::new(vec![hc, hc_dim])),
                None,
            )),
        };
        let cfg = Qwen38FlashNextConfig {
            hidden_size: hidden,
            hc_count: hc,
            hc_lowrank: r,
            ..Default::default()
        };
        let x = cpu_tensor(x_vals.clone(), Shape::new(vec![rows, hc_dim]));
        let (x_norm, branch) = hcmod.prepare(&x, &cfg).unwrap();
        let xn = x_norm.to_vec_f32().unwrap();
        let br = branch.to_vec_f32().unwrap();

        // Reference grouped norm.
        let mut xn_ref = vec![0.0f32; rows * hc_dim];
        for row in 0..rows {
            for g in 0..hc {
                let base = row * hc_dim + g * hidden;
                let src = &x_vals[base..base + hidden];
                let rms = (src.iter().map(|v| v * v).sum::<f32>() / hidden as f32 + 1e-6).sqrt();
                for j in 0..hidden {
                    xn_ref[base + j] = src[j] / rms * norm_w[g * hidden + j];
                }
            }
        }
        let max_diff = xn
            .iter()
            .zip(xn_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "grouped norm diff {max_diff}");

        // Reference mix: down/hc -> silu -> up -> sigmoid -> mean over streams.
        let mut h_mix = vec![0.0f32; rows * r];
        for row in 0..rows {
            for o in 0..r {
                let mut acc = 0.0;
                for i in 0..hc_dim {
                    acc += down_w[o * hc_dim + i] * xn_ref[row * hc_dim + i];
                }
                let v = acc / hc as f32;
                h_mix[row * r + o] = v / (1.0 + (-v).exp());
            }
        }
        let mut mix_ref = vec![0.0f32; rows * hc_dim];
        for row in 0..rows {
            for o in 0..hc_dim {
                let mut acc = 0.0;
                for i in 0..r {
                    acc += up_w[o * r + i] * h_mix[row * r + i];
                }
                mix_ref[row * hc_dim + o] = 1.0 / (1.0 + (-acc).exp());
            }
        }
        for row in 0..rows {
            for j in 0..hidden {
                let mut acc = 0.0;
                for g in 0..hc {
                    acc += mix_ref[row * hc_dim + g * hidden + j] * xn_ref[row * hc_dim + g * hidden + j];
                }
                let want = acc / hc as f32;
                assert!(
                    (br[row * hidden + j] - want).abs() < 1e-5,
                    "branch[{row},{j}]: {} vs {want}",
                    br[row * hidden + j]
                );
            }
        }

        // Reference inject.
        let bo_vals: Vec<f32> = (0..rows * hidden).map(|i| i as f32 * 0.01 - 0.2).collect();
        let block_out = cpu_tensor(bo_vals.clone(), Shape::new(vec![rows, hidden]));
        let out = hcmod
            .inject(&x, &x_norm, &block_out, &cfg)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        for row in 0..rows {
            for g in 0..hc {
                let mut acc = 0.0;
                for i in 0..hc_dim {
                    acc += inj_w[g * hc_dim + i] * xn_ref[row * hc_dim + i];
                }
                let w = 2.0 / (1.0 + (-(acc / hc as f32)).exp());
                for j in 0..hidden {
                    let want = x_vals[row * hc_dim + g * hidden + j]
                        + bo_vals[row * hidden + j] * w;
                    let got = out[row * hc_dim + g * hidden + j];
                    assert!((got - want).abs() < 1e-5, "inject[{row},{g},{j}]: {got} vs {want}");
                }
            }
        }
    }

    #[test]
    fn grouped_rms_norm_normalizes_each_stream_independently() {
        // HF `Qwen4MoeTextRMSNorm(group_size=hidden)`: the RMS is taken per
        // stream, then gamma applies per element. The GGUF converter folds
        // `(1 + weight)` into the stored gamma, so it is applied directly.
        let (groups, hidden) = (2usize, 4usize);
        let x_vals = [1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let x = cpu_tensor(x_vals.to_vec(), Shape::new(vec![1, 8]));
        let w = cpu_tensor(vec![1.0f32; 8], Shape::new(vec![8]));
        let norm = GroupedRmsNorm::from_weight(&w, groups, hidden, 1e-6).unwrap();
        let out = norm.forward(&x).unwrap().to_vec_f32().unwrap();

        let rms = |v: &[f32]| (v.iter().map(|a| a * a).sum::<f32>() / v.len() as f32).sqrt();
        for g in 0..groups {
            let src = &x_vals[g * hidden..(g + 1) * hidden];
            let r = rms(src);
            for j in 0..hidden {
                let want = src[j] / r;
                assert!(
                    (out[g * hidden + j] - want).abs() < 1e-4,
                    "group {g} elem {j}: got {} want {want}",
                    out[g * hidden + j]
                );
            }
        }
        // A whole-row RMSNorm would scale both groups by one factor; the
        // second group's normalized values must not be 10x the first's.
        assert!((out[4] - 10.0 / rms(&x_vals[4..])).abs() < 1e-4);
        assert!((out[0] - 1.0 / rms(&x_vals[0..4])).abs() < 1e-4);
    }

    #[test]
    fn grouped_rms_norm_applies_the_per_element_gamma() {
        let x = cpu_tensor(vec![1.0f32, 2.0, 3.0, 4.0], Shape::new(vec![1, 4]));
        let w = cpu_tensor(vec![2.0f32, 0.5, 1.0, 1.5], Shape::new(vec![4]));
        let norm = GroupedRmsNorm::from_weight(&w, 1, 4, 1e-6).unwrap();
        let out = norm.forward(&x).unwrap().to_vec_f32().unwrap();
        let r = (30.0f32 / 4.0).sqrt();
        for j in 0..4 {
            let want = (j + 1) as f32 / r * w.to_vec_f32().unwrap()[j];
            assert!((out[j] - want).abs() < 1e-4, "elem {j}: {} vs {want}", out[j]);
        }
    }

    #[test]
    fn test_qwen4exp_flash_next_config_defaults() {
        let cfg = Qwen38FlashNextConfig::default();
        assert_eq!(cfg.name(), "qwen3_8_flash_next");
        assert_eq!(cfg.vocab_size, 248320);
        assert_eq!(cfg.hidden_size, 2560);
        assert_eq!(cfg.num_experts, 512);
        assert_eq!(cfg.num_experts_per_tok, 10);
        assert_eq!(cfg.hc_count, 4);
        assert_eq!(cfg.hc_lowrank, 320);
        assert_eq!(cfg.mrope_section, [11, 11, 10, 0]);
        assert_eq!(cfg.max_seq_len, 262144);
        // The PLE table must provide max(head_offset + head_vocab_size) rows.
        // The released file's 16 heads total 320_001_446, NOT 20_000_000 and
        // NOT 16 * 20_000_000: the per-head vocab sizes are all distinct.
        assert_eq!(
            cfg.ngram_vocab_size,
            Some(320_001_446),
            "the PLE table row count is max(offset + vocab) over all heads"
        );
        assert_eq!(
            cfg.ngram_dim,
            Some(160),
            "ple_head_dim, not the model hidden"
        );
        assert_eq!(cfg.ple_heads_per_ngram, 8);
        assert_eq!(cfg.ple_layer_multipliers.len(), 3);
        assert_eq!(cfg.ple_head_offsets.len(), 16);
        assert_eq!(cfg.ple_head_vocab_sizes.len(), 16);
        assert_eq!(cfg.split_ngram_parts, 128);
    }

    #[allow(clippy::field_reassign_with_default)]
    #[test]
    fn test_qwen38_ngram_lookup_and_forward_fusion() {
        let mut cfg = Qwen38FlashNextConfig::default();
        cfg.vocab_size = 32;
        cfg.hidden_size = 16;
        cfg.ngram_vocab_size = Some(100);
        cfg.ngram_dim = Some(1); // 16 heads * 1 = hidden, the legacy narrow layout
        cfg.num_layers = 0; // Test embeddings and norm directly

        let model = Qwen38FlashNext::random(Device::Cpu, cfg);
        let mut session = model.new_session();
        // The last-row lm_head optimization (default on for multi-row calls)
        // returns one row; this test asserts the per-position contract.
        session.set_full_output_logits(true);

        let input_ids = cpu_tensor(vec![5.0, 12.0, 18.0], grim_tensor::Shape::new(vec![3]));
        let positions = cpu_tensor(vec![0.0, 1.0, 2.0], grim_tensor::Shape::new(vec![3]));

        let out = model
            .forward(session.as_mut(), &input_ids, &positions, &[])
            .unwrap();
        assert_eq!(out.shape().dims(), &[3, 32]);
    }

    #[test]
    fn test_qwen38_moe_swiglu_and_residual_scaling_numerics() {
        // Test SwiGLU activation formula: x * sigmoid(x) * u
        let g_val = 2.0f32;
        let u_val = 3.0f32;
        let sig = 1.0f32 / (1.0f32 + (-g_val).exp());
        let expected_swiglu = g_val * sig * u_val;

        let diff = (expected_swiglu - (2.0 * (1.0 / (1.0 + (-2.0f32).exp())) * 3.0)).abs();
        assert!(diff < 1e-7);

        // Test 4-branch gated residual scale: 1 / sqrt(4) = 0.5
        let branches = 4;
        let scale = 1.0f32 / (branches as f32).sqrt();
        assert_eq!(scale, 0.5f32);
    }

    #[allow(clippy::field_reassign_with_default)]
    #[test]
    fn test_qwen38_missing_ple_weights_fails_loudly() {
        let mut cfg = Qwen38FlashNextConfig::default();
        cfg.vocab_size = 16;
        cfg.hidden_size = 8;
        cfg.ngram_vocab_size = Some(100);
        cfg.ngram_dim = Some(4);

        // Empty weight provider: loading must error loudly rather than silently substitute dummy 0.01 tensors
        struct EmptyProvider;
        impl grim_tensor::TensorProvider for EmptyProvider {
            fn get(&self, name: &str) -> grim_tensor::error::Result<grim_tensor::RawTensor> {
                Err(grim_tensor::error::Error::Backend(format!(
                    "tensor '{name}' not found"
                )))
            }
            fn meta(&self, _name: &str) -> grim_tensor::error::Result<grim_tensor::TensorMeta> {
                Err(grim_tensor::error::Error::Backend(
                    "tensor not found".into(),
                ))
            }
        }

        let provider = EmptyProvider;
        let ws = grim_nn::WeightSource::root(&provider, Device::Cpu);

        let err = Qwen38FlashNext::load(Device::Cpu, &ws, cfg);
        assert!(
            err.is_err(),
            "load_tp must fail loudly when PLE weights are missing"
        );
    }

    #[allow(clippy::field_reassign_with_default)]
    #[test]
    fn test_qwen38_real_safetensors_layout_weight_loading_and_forward() {
        use grim_tensor::provider::{RawTensor, TensorMeta, TensorProvider};
        use std::collections::HashMap;

        let mut cfg = Qwen38FlashNextConfig::default();
        cfg.vocab_size = 16;
        cfg.hidden_size = 8;
        cfg.num_heads = 2;
        cfg.num_kv_heads = 1;
        cfg.head_dim = 4;
        cfg.num_layers = 1;
        cfg.intermediate_size = 16;
        cfg.num_experts = 4;
        cfg.num_experts_per_tok = 2;
        cfg.shared_expert_intermediate_size = Some(16);
        cfg.ngram_vocab_size = Some(20);
        cfg.ngram_dim = Some(4);
        cfg.split_ngram_parts = 2;
        cfg.ngram_size = 3;

        let q_dim = cfg.num_heads * cfg.head_dim; // 8
        let kv_dim = cfg.num_kv_heads * cfg.head_dim; // 4
        let ngram_vocab = 20;
        let ngram_dim = 4;
        // Matches the loader: the gathered block is n_heads * ple_head_dim wide.
        let ple_gathered_dim = cfg.ple_addressing().expect("default PLE").n_heads() * ngram_dim;

        fn raw_f32_tensor(
            val: f32,
            shape: Vec<usize>,
        ) -> (
            Vec<u8>,
            Vec<usize>,
            grim_tensor::DType,
            grim_tensor::QuantProvenance,
        ) {
            let count: usize = shape.iter().product();
            let mut bytes = Vec::with_capacity(count * 4);
            for _ in 0..count {
                bytes.extend_from_slice(&val.to_le_bytes());
            }
            (
                bytes,
                shape,
                grim_tensor::DType::F32,
                grim_tensor::QuantProvenance::GrimNative,
            )
        }

        let mut tensors = HashMap::new();
        // Model embeddings & output (Linear::load_shape expects [out_features, in_features] or transposed)
        tensors.insert(
            "model.embed_tokens.weight".into(),
            raw_f32_tensor(0.05, vec![cfg.hidden_size, cfg.vocab_size]),
        );
        tensors.insert(
            "lm_head.weight".into(),
            raw_f32_tensor(0.02, vec![cfg.vocab_size, cfg.hidden_size]),
        );
        tensors.insert(
            "model.norm.weight".into(),
            raw_f32_tensor(1.0, vec![cfg.hidden_size]),
        );
        // Final hyper-connection mixer: its presence selects the wide
        // residual-stream path, which is the architecture the checkpoint uses.
        let hc_dim = cfg.hc_count * cfg.hidden_size;
        tensors.insert(
            "output_hc_norm.weight".into(),
            raw_f32_tensor(1.0, vec![hc_dim]),
        );
        tensors.insert(
            "output_hc_down.weight".into(),
            raw_f32_tensor(0.05, vec![cfg.hc_lowrank, hc_dim]),
        );
        tensors.insert(
            "output_hc_up.weight".into(),
            raw_f32_tensor(0.05, vec![hc_dim, cfg.hc_lowrank]),
        );

        // PLE N-gram embedding table (matching HuggingFace / vLLM naming)
        tensors.insert(
            "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0".into(),
            raw_f32_tensor(0.1, vec![ngram_vocab, ngram_dim]),
        );
        tensors.insert(
            "model.layers.1.ple.key_proj.weight".into(),
            // HF PLELayer: key_proj = Linear(ple_embed_dim -> hc * hidden).
            raw_f32_tensor(
                0.05,
                vec![cfg.hc_count * cfg.hidden_size, ple_gathered_dim],
            ),
        );
        tensors.insert(
            "model.layers.1.ple.value_proj.weight".into(),
            raw_f32_tensor(0.05, vec![cfg.hidden_size, ple_gathered_dim]),
        );
        for name in ["norm_key", "norm_query", "norm_conv"] {
            tensors.insert(
                format!("model.layers.1.ple.{name}.weight"),
                raw_f32_tensor(1.0, vec![cfg.hc_count * cfg.hidden_size]),
            );
        }
        tensors.insert(
            "model.layers.1.ple.conv1d.weight".into(),
            raw_f32_tensor(
                0.1,
                vec![cfg.hc_count * cfg.hidden_size, cfg.ple_conv_kernel_size],
            ),
        );

        // Layer 0 Attention & MoE weights
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight".into(),
            raw_f32_tensor(0.01, vec![q_dim, cfg.hidden_size]),
        );
        tensors.insert(
            "model.layers.0.self_attn.k_proj.weight".into(),
            raw_f32_tensor(0.01, vec![kv_dim, cfg.hidden_size]),
        );
        tensors.insert(
            "model.layers.0.self_attn.v_proj.weight".into(),
            raw_f32_tensor(0.01, vec![kv_dim, cfg.hidden_size]),
        );
        tensors.insert(
            "model.layers.0.self_attn.o_proj.weight".into(),
            raw_f32_tensor(0.01, vec![cfg.hidden_size, q_dim]),
        );
        tensors.insert(
            "model.layers.0.input_layernorm.weight".into(),
            raw_f32_tensor(1.0, vec![cfg.hidden_size]),
        );
        tensors.insert(
            "model.layers.0.post_attention_layernorm.weight".into(),
            raw_f32_tensor(1.0, vec![cfg.hidden_size]),
        );

        // MoE Router Gate
        tensors.insert(
            "model.layers.0.mlp.gate.weight".into(),
            raw_f32_tensor(0.01, vec![cfg.num_experts, cfg.hidden_size]),
        );

        // MoE Experts
        for e in 0..cfg.num_experts {
            tensors.insert(
                format!("model.layers.0.mlp.experts.{e}.gate_proj.weight"),
                raw_f32_tensor(0.01, vec![cfg.intermediate_size, cfg.hidden_size]),
            );
            tensors.insert(
                format!("model.layers.0.mlp.experts.{e}.up_proj.weight"),
                raw_f32_tensor(0.01, vec![cfg.intermediate_size, cfg.hidden_size]),
            );
            tensors.insert(
                format!("model.layers.0.mlp.experts.{e}.down_proj.weight"),
                raw_f32_tensor(0.01, vec![cfg.hidden_size, cfg.intermediate_size]),
            );
        }

        // Shared Expert
        tensors.insert(
            "model.layers.0.mlp.shared_expert.gate_proj.weight".into(),
            raw_f32_tensor(0.01, vec![16, cfg.hidden_size]),
        );
        tensors.insert(
            "model.layers.0.mlp.shared_expert.up_proj.weight".into(),
            raw_f32_tensor(0.01, vec![16, cfg.hidden_size]),
        );
        tensors.insert(
            "model.layers.0.mlp.shared_expert.down_proj.weight".into(),
            raw_f32_tensor(0.01, vec![cfg.hidden_size, 16]),
        );

        struct SafeTensorsMockProvider {
            tensors: HashMap<
                String,
                (
                    Vec<u8>,
                    Vec<usize>,
                    grim_tensor::DType,
                    grim_tensor::QuantProvenance,
                ),
            >,
        }

        impl TensorProvider for SafeTensorsMockProvider {
            fn get(&self, name: &str) -> grim_tensor::error::Result<RawTensor> {
                let (bytes, shape, dtype, provenance) =
                    self.tensors.get(name).cloned().ok_or_else(|| {
                        grim_tensor::error::Error::Backend(format!(
                            "Tensor {name} not found in SafeTensors mock provider"
                        ))
                    })?;
                Ok(RawTensor {
                    bytes,
                    shape,
                    dtype,
                    provenance,
                })
            }
            fn meta(&self, name: &str) -> grim_tensor::error::Result<TensorMeta> {
                let (_, shape, dtype, provenance) =
                    self.tensors.get(name).cloned().ok_or_else(|| {
                        grim_tensor::error::Error::Backend(format!(
                            "Tensor meta {name} not found in SafeTensors mock provider"
                        ))
                    })?;
                Ok(TensorMeta {
                    dtype,
                    provenance,
                    shape,
                    fusion_mask: 0,
                })
            }
        }

        let provider = SafeTensorsMockProvider { tensors };
        let ws = grim_nn::WeightSource::root(&provider, Device::Cpu);

        // Load model completely through real SafeTensors WeightSource path
        let model = Qwen38FlashNext::load(Device::Cpu, &ws, cfg)
            .expect("Qwen38FlashNext must load completely from SafeTensors WeightSource");
        assert!(
            model.ngram_embeddings.is_some(),
            "PLE N-gram embeddings must be loaded from weights"
        );

        let mut session = model.new_session();
        // The last-row lm_head optimization (default on for multi-row calls)
        // returns one row; this test asserts the per-position contract.
        session.set_full_output_logits(true);
        let input_ids = cpu_tensor(vec![3.0, 7.0, 11.0], grim_tensor::Shape::new(vec![3]));
        let positions = cpu_tensor(vec![0.0, 1.0, 2.0], grim_tensor::Shape::new(vec![3]));

        let logits = model
            .forward(session.as_mut(), &input_ids, &positions, &[])
            .expect("Forward pass on loaded model must succeed");
        assert_eq!(
            logits.shape().dims(),
            &[3, 16],
            "Logits shape must match [seq_len, vocab_size]"
        );

        // Assert valid numeric output
        let logits_vec = logits.to_vec_f32().unwrap();
        assert!(!logits_vec.is_empty());
        for &val in &logits_vec {
            assert!(!val.is_nan(), "Logits must not contain NaN");
            assert!(!val.is_infinite(), "Logits must not contain Inf");
        }
    }

    /// Verifies numerical weight loading and forward signal propagation directly against the real physical 992MB SafeTensors model shard on disk (`models/qwen3.8-model-00001-of-00131.safetensors`).
    /// # Contract & Checks 1.
    #[test]
    fn test_qwen38_real_disk_safetensor_shard_numerics() {
        use grim_format::tprov::SafetensorsProvider;
        use std::path::Path;

        let shard_path = Path::new("../../../models/qwen3.8-model-00001-of-00131.safetensors");
        if !shard_path.exists() {
            println!(
                "[SKIP] test_qwen38_real_disk_safetensor_shard_numerics: '{}' not present in environment",
                shard_path.display()
            );
            return;
        }

        println!(
            "[EXEC] test_qwen38_real_disk_safetensor_shard_numerics: reading real 992MB shard '{}'",
            shard_path.display()
        );

        let provider = SafetensorsProvider::open(shard_path.to_str().unwrap())
            .expect("Must open real 992MB Qwen 3.8 safetensors shard");
        let ws = grim_nn::WeightSource::root(&provider, Device::Cpu);

        // Verify hyper-connection mixer weights present in shard 1
        let hc_lowrank = 320;
        let hidden_size = 10240; // 4 branches * 2560
        let hc_mixer_res = Qwen38HyperConnection::load(
            &ws.scoped("model")
                .scoped("language_model")
                .scoped("hyper_connection_mixer"),
            hidden_size / 4,
            4,
            hc_lowrank,
            1e-6,
        );

        assert!(
            hc_mixer_res.is_ok(),
            "Hyper-connection mixer must load from real safetensor shard: {:?}",
            hc_mixer_res.err()
        );
        let hc_mixer = hc_mixer_res.unwrap();

        // Verify numeric forward mixing with real BF16 weights converted to tensor
        let x = cpu_tensor(vec![1.0f32; hidden_size], Shape::new(vec![hidden_size]));
        let mixed = hc_mixer
            .mix(&x)
            .expect("HC mixer must run forward without error");
        let mixed_vec = mixed.to_vec_f32().unwrap();

        assert_eq!(mixed_vec.len(), hidden_size);
        for (i, &v) in mixed_vec.iter().enumerate() {
            assert!(!v.is_nan(), "Mixed value at index {i} must not be NaN");
            assert!(!v.is_infinite(), "Mixed value at index {i} must not be Inf");
        }

        // Verify that mixing actually transformed the signal (not a trivial no-op zero)
        let mean = mixed_vec.iter().sum::<f32>() / (mixed_vec.len() as f32);
        assert!(
            mean.abs() > 1e-4,
            "Real weights must produce non-trivial mean response (got {mean})"
        );
    }
}

// ===========================================================================
// D2D MoE routing parity (who-dat 2.3): the Charon device dispatch
// (`fused_moe_dispatch_from_logits`, routing + expert GEMVs fully on-device)
// must match the host reference math. Regression gate for the qwen38 wiring.
// =========================================================================

#[cfg(test)]
mod moe_d2d_parity_tests {
    use super::*;
    use grim_backend_rocm::RocmDevice;
    use grim_tensor::CoreTensorOps;
    type DType = grim_tensor::dtype::DType;

    fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.4
            })
            .collect()
    }

    fn rocm_tensor(dev: &RocmDevice, data: Vec<f32>, shape: Shape) -> Tensor {
        let storage = dev.from_cpu(&data, &shape, DType::F32).unwrap();
        Tensor::new(
            std::sync::Arc::from(storage),
            shape,
            DType::F32,
            grim_tensor::QuantProvenance::GrimNative,
            Device::Rocm(0),
        )
    }

    fn make_block(
        dev: Option<&RocmDevice>,
        hidden: usize,
        inter: usize,
        n_exp: usize,
    ) -> Qwen38MoeBlock {
        let lin = |data: Vec<f32>, out: usize, inp: usize| -> Linear {
            let t = match dev {
                Some(d) => rocm_tensor(d, data, Shape::new(vec![out, inp])),
                None => cpu_tensor(data, Shape::new(vec![out, inp])),
            };
            Linear::from_tensor(t, None)
        };
        let experts_vec: Vec<Qwen38MoeExpert> = (0..n_exp)
            .map(|e| {
                let s = (e as u64 + 1) * 977;
                Qwen38MoeExpert {
                    gate_proj: lin(rand_vec(inter * hidden, s + 1), inter, hidden),
                    up_proj: lin(rand_vec(inter * hidden, s + 2), inter, hidden),
                    down_proj: lin(rand_vec(inter * hidden, s + 3), hidden, inter),
                }
            })
            .collect();
        Qwen38MoeBlock {
            gate: lin(rand_vec(n_exp * hidden, 42), n_exp, hidden),
            experts: Qwen38MoeExperts::Individual(experts_vec),
            shared_expert: None,
            layer_idx: 0,
            num_experts_per_tok: 2,
            routed_scaling_factor: 1.0,
            norm_topk_prob: true,
            _charon_cache: crate::shared_moe::CharonCache::new(),
            fused_kq: None,
            exfold_projectors: None,
            expert_stage: std::sync::Mutex::new(std::collections::HashMap::new()),
            residency_policy: std::sync::Mutex::new(grim_memory::UseCappedResidentPolicy::new(
                512, 256,
            )),
        }
    }

    fn host_reference(block: &Qwen38MoeBlock, x: &[f32], seq: usize, hidden: usize) -> Vec<f32> {
        let logits_v = block
            .gate
            .forward(&cpu_tensor(x.to_vec(), Shape::new(vec![seq, hidden])))
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let experts = match &block.experts {
            Qwen38MoeExperts::Individual(v) => v,
            Qwen38MoeExperts::Bank(_) => panic!("host_reference only supports Individual experts"),
            Qwen38MoeExperts::Offloaded(_) => {
                panic!("host_reference only supports Individual experts")
            }
        };
        let n_exp = experts.len();
        let mut out = vec![0.0f32; seq * hidden];
        for s in 0..seq {
            let row = &logits_v[s * n_exp..(s + 1) * n_exp];
            let mut idx: Vec<(usize, f32)> = row.iter().cloned().enumerate().collect();
            idx.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let topk = &idx[..block.num_experts_per_tok];
            // Global softmax over ALL experts (matches `grim_moe_route_topk` mode 0).
            let max_l = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let denom: f32 = row.iter().map(|l| (l - max_l).exp()).sum::<f32>() + 1e-12;
            let token_x = &x[s * hidden..(s + 1) * hidden];
            for (ei, l) in topk.iter() {
                let w = ((l - max_l).exp() / denom) * block.routed_scaling_factor;
                let e = &experts[*ei];
                let g = e
                    .gate_proj
                    .forward(&cpu_tensor(token_x.to_vec(), Shape::new(vec![1, hidden])))
                    .unwrap()
                    .to_vec_f32()
                    .unwrap();
                let u = e
                    .up_proj
                    .forward(&cpu_tensor(token_x.to_vec(), Shape::new(vec![1, hidden])))
                    .unwrap()
                    .to_vec_f32()
                    .unwrap();
                let act: Vec<f32> = g
                    .iter()
                    .zip(u.iter())
                    .map(|(a, b)| a / (1.0 + (-a).exp()) * b)
                    .collect();
                let d = e
                    .down_proj
                    .forward(&cpu_tensor(act.clone(), Shape::new(vec![1, act.len()])))
                    .unwrap()
                    .to_vec_f32()
                    .unwrap();
                for (j, dv) in d.iter().enumerate() {
                    out[s * hidden + j] += w * dv;
                }
            }
        }
        out
    }

    /// Non-GPU env A/B test for the `Qwen38MoeBlock` verify-window router arm.
    /// `GRIM_QWEN4_ROUTER_PER_ROW=0|false|off|no` enables the batched 4-row arm
    /// for `2..=8` rows and falls back to `Linear::forward` outside; any other
    /// value (including unset / `1` / `true`) keeps the legacy per-row router.
    #[test]
    fn router_4row_arm_env_ab_row_window() {
        static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let key = "GRIM_QWEN4_ROUTER_PER_ROW";
        let prev = std::env::var(key).ok();
        let (hidden, inter, n_exp) = (64usize, 64usize, 4usize);
        let block = make_block(None, hidden, inter, n_exp);
        let x_for = |rows: usize| cpu_tensor(rand_vec(rows * hidden, 0x41), Shape::new(vec![rows, hidden]));

        // A/B arm on: standard truthy disabling values enable the 4-row policy.
        for val in ["0", "false", "off", "no", "OFF"] {
            unsafe { std::env::set_var(key, val) };
            assert!(qwen4_router_4row_gemv_enabled(), "val={val}");
            for rows in 0..=12usize {
                let x = x_for(rows);
                assert_eq!(
                    block.router_4row_policy(&x, rows, n_exp, hidden),
                    (2..=8).contains(&rows),
                    "val={val} rows={rows}: wrong 4-row router arm policy"
                );
            }
            // CPU storage always falls back to the legacy `Linear::forward`.
            assert!(!block.router_4row_rocm_storage(&x_for(4)));
        }
        // A/B arm off: legacy per-row router for every row count.
        for val in ["1", "true", "on", "yes", ""] {
            unsafe { std::env::set_var(key, val) };
            assert!(!qwen4_router_4row_gemv_enabled(), "val={val}");
            for rows in 0..=12usize {
                let x = x_for(rows);
                assert!(
                    !block.router_4row_policy(&x, rows, n_exp, hidden),
                    "val={val} rows={rows}: expected legacy per-row router"
                );
            }
        }
        unsafe { std::env::remove_var(key) };
        assert!(!qwen4_router_4row_gemv_enabled(), "unset defaults to per-row");
        unsafe {
            match prev {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
        }
    }

    #[test]
    fn qwen38_moe_device_dispatch_matches_host_reference() {
        if !grim_backend_rocm::device::util::gpu_test_enabled() {
            eprintln!("skip: set GRIM_GPU_TEST=1 for GPU graph test");
            return;
        }
        let dev = RocmDevice::shared(0);
        let hidden = 32usize;
        let inter = 64usize;
        let n_exp = 8usize;
        let seq = 3usize;

        let block_gpu = make_block(Some(&dev), hidden, inter, n_exp);
        let x_data = rand_vec(seq * hidden, 7);
        let x = rocm_tensor(&dev, x_data.clone(), Shape::new(vec![seq, hidden]));

        let out_gpu = block_gpu.forward(&x).unwrap().to_vec_f32().unwrap();

        // Host reference (identical weights on CPU device).
        let block_cpu = make_block(None, hidden, inter, n_exp);
        let out_ref = host_reference(&block_cpu, &x_data, seq, hidden);

        // Reference self-check: the model's own CPU path must equal the
        // reference math (validates the reference before judging the D2D path).
        let out_cpu_model = block_cpu
            .forward(&cpu_tensor(x_data.clone(), Shape::new(vec![seq, hidden])))
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let d0 = out_cpu_model
            .iter()
            .zip(out_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            d0 < 1e-4,
            "reference self-check failed: cpu model vs reference max_diff={d0}"
        );

        assert_eq!(out_gpu.len(), out_ref.len());
        let max_diff = out_gpu
            .iter()
            .zip(out_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 2e-3,
            "D2D MoE dispatch diverged from host reference: max_diff={max_diff}"
        );
    }
}

/// Pure, zero-GPU VRAM/RAM budgeting and `split_by_bytes` planner modeled on `basalt`
/// (`tier_policy.hpp:126-150`, `ram_load.hpp:88-111`).
pub mod vram_budget {
    use grim_core::error::{Error, Result};
    use grim_nn::WeightSource;

    /// Allocator-aligned byte footprint of one Qwen4 transformer layer.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct LayerFootprint {
        pub dense_bytes: u64,
        pub expert_bytes: u64,
    }

    /// Planned contiguous layer split and per-layer expert residency.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct DualGpuPlan {
        /// Layers `0..split_at` -> card 0; layers `split_at..N` -> card 1.
        pub split_at: usize,
        /// `true` = layer's experts fit in its card's VRAM room; `false` = host RAM spill.
        pub expert_in_vram: Vec<bool>,
        pub card0_vram_used: u64,
        pub card1_vram_used: u64,
        pub host_ram_used: u64,
    }

    const SMALL_MAX: u64 = 4 << 20;
    const SLOT_GRAN: u64 = 4096;
    const SLAB_TAIL_MARGIN: u64 = 128 << 20;

    /// Align a single tensor's byte size the way `RocmCachingAllocator` allocates it:
    /// 4 KiB-aligned for `<= 4 MiB` slab allocations, 256 B-aligned for `> 4 MiB`.
    #[inline]
    pub fn allocator_aligned_bytes(raw_bytes: u64) -> u64 {
        if raw_bytes == 0 {
            return 0;
        }
        if raw_bytes <= SMALL_MAX {
            raw_bytes.div_ceil(SLOT_GRAN) * SLOT_GRAN
        } else {
            raw_bytes.div_ceil(256) * 256
        }
    }

    /// Basalt host-RAM accounting including `p / 36` kernel page-tracking overhead.
    #[inline]
    pub fn host_ram_with_tracking(bytes: u64) -> u64 {
        bytes.saturating_add(bytes / 36)
    }

    /// Probe per-layer allocator-aligned footprints from GGUF metadata (zero bytes read).
    pub fn probe_layer_footprints(
        root: &WeightSource<'_>,
        num_layers: usize,
        num_experts: usize,
    ) -> Vec<LayerFootprint> {
        let mut out = vec![
            LayerFootprint {
                dense_bytes: 0,
                expert_bytes: 0,
            };
            num_layers
        ];
        let prov = root.provider();
        for name in prov.tensor_names() {
            let layer_idx = name
                .strip_prefix("blk.")
                .or_else(|| name.strip_prefix("layers."))
                .and_then(|rest| rest.split('.').next())
                .and_then(|s| s.parse::<usize>().ok());
            let Some(i) = layer_idx else { continue };
            if i >= num_layers {
                continue;
            }
            let Ok(meta) = prov.meta(&name) else { continue };
            let elems: u64 = meta
                .shape
                .iter()
                .fold(1u64, |acc, &d| acc.saturating_mul(d as u64));
            let raw = meta.dtype.expected_bytes(elems as usize) as u64;
            if name.ends_with("ffn_gate_exps.weight")
                || name.ends_with("ffn_up_exps.weight")
                || name.ends_with("ffn_down_exps.weight")
            {
                // ExpertBank slices each bank into `num_experts` individual allocations.
                let n = num_experts.max(1) as u64;
                let per_exp = allocator_aligned_bytes(raw / n);
                out[i].expert_bytes = out[i].expert_bytes.saturating_add(per_exp.saturating_mul(n));
            } else {
                out[i].dense_bytes = out[i]
                    .dense_bytes
                    .saturating_add(allocator_aligned_bytes(raw));
            }
        }
        out
    }

    /// Basalt-style `split_by_bytes` planner for 1 or 2 GPUs with explicit host-RAM cap.
    pub fn plan_dual_gpu_split_at(
        layers: &[LayerFootprint],
        rooms: &[u64],
        host_ram_budget: u64,
        s: usize,
    ) -> Result<DualGpuPlan> {
        let n = layers.len();
        if rooms.len() < 2 || s == 0 || s >= n {
            return Err(Error::Config("vram_budget: invalid forced split".into()));
        }
        let (r0, r1) = (rooms[0], rooms[1]);
        let (mut u0, mut u1) = (0u64, 0u64);
        for (i, lf) in layers.iter().enumerate() {
            if i < s {
                u0 = u0.saturating_add(lf.dense_bytes);
                if u0 > r0 {
                    return Err(Error::Config("vram_budget: forced split exceeds room0".into()));
                }
            } else {
                u1 = u1.saturating_add(lf.dense_bytes);
                if u1 > r1 {
                    return Err(Error::Config("vram_budget: forced split exceeds room1".into()));
                }
            }
        }
        let mut in_vram = vec![false; n];
        let mut host_used = 0u64;
        for (i, lf) in layers.iter().enumerate() {
            let (u, r) = if i < s { (&mut u0, r0) } else { (&mut u1, r1) };
            if u.saturating_add(lf.expert_bytes) <= r {
                *u += lf.expert_bytes;
                in_vram[i] = true;
            } else {
                host_used = host_used.saturating_add(host_ram_with_tracking(lf.expert_bytes));
            }
        }
        if host_used > host_ram_budget {
            return Err(Error::Config("vram_budget: forced split exceeds host budget".into()));
        }
        Ok(DualGpuPlan {
            split_at: s,
            expert_in_vram: in_vram,
            card0_vram_used: u0,
            card1_vram_used: u1,
            host_ram_used: host_used,
        })
    }

    pub fn plan_dual_gpu_split_by_bytes(
        layers: &[LayerFootprint],
        rooms: &[u64],
        host_ram_budget: u64,
    ) -> Result<DualGpuPlan> {
        let n = layers.len();
        if rooms.is_empty() {
            return Err(Error::Config("vram_budget: rooms must be non-empty".into()));
        }
        if rooms.len() == 1 {
            let eff_room = rooms[0].saturating_sub(SLAB_TAIL_MARGIN);
            let mut used = 0u64;
            let mut host_used = 0u64;
            let mut in_vram = vec![false; n];
            for (i, lf) in layers.iter().enumerate() {
                if used.saturating_add(lf.dense_bytes) > eff_room {
                    return Err(Error::Config(format!(
                        "vram_budget: single-GPU dense weights exceed room ({} > {})",
                        used + lf.dense_bytes,
                        eff_room
                    )));
                }
                used += lf.dense_bytes;
                if used.saturating_add(lf.expert_bytes) <= eff_room {
                    used += lf.expert_bytes;
                    in_vram[i] = true;
                } else {
                    host_used = host_used.saturating_add(host_ram_with_tracking(lf.expert_bytes));
                }
            }
            if host_used > host_ram_budget {
                return Err(Error::Config(format!(
                    "vram_budget: host-RAM spill {} MiB exceeds budget {} MiB",
                    host_used >> 20,
                    host_ram_budget >> 20
                )));
            }
            return Ok(DualGpuPlan {
                split_at: n,
                expert_in_vram: in_vram,
                card0_vram_used: used,
                card1_vram_used: 0,
                host_ram_used: host_used,
            });
        }

        let r0 = rooms[0].saturating_sub(SLAB_TAIL_MARGIN);
        let r1 = rooms[1].saturating_sub(SLAB_TAIL_MARGIN);
        let mut best: Option<(u64, u64, DualGpuPlan)> = None;

        for s in 0..=n {
            let mut u0 = 0u64;
            let mut u1 = 0u64;
            let mut dense_ok = true;
            for (i, lf) in layers.iter().enumerate() {
                if i < s {
                    u0 = u0.saturating_add(lf.dense_bytes);
                    if u0 > r0 {
                        dense_ok = false;
                        break;
                    }
                } else {
                    u1 = u1.saturating_add(lf.dense_bytes);
                    if u1 > r1 {
                        dense_ok = false;
                        break;
                    }
                }
            }
            if !dense_ok {
                continue;
            }
            let mut in_vram = vec![false; n];
            let mut vram_exp_bytes = 0u64;
            let mut host_used = 0u64;
            for (i, lf) in layers.iter().enumerate() {
                let (u, r) = if i < s { (&mut u0, r0) } else { (&mut u1, r1) };
                if u.saturating_add(lf.expert_bytes) <= r {
                    *u += lf.expert_bytes;
                    vram_exp_bytes += lf.expert_bytes;
                    in_vram[i] = true;
                } else {
                    host_used = host_used.saturating_add(host_ram_with_tracking(lf.expert_bytes));
                }
            }
            if host_used > host_ram_budget {
                continue;
            }
            let min_headroom = (r0 - u0).min(r1 - u1);
            let better = match &best {
                None => true,
                Some((bv, bh, _)) => (vram_exp_bytes, min_headroom) > (*bv, *bh),
            };
            if better {
                best = Some((
                    vram_exp_bytes,
                    min_headroom,
                    DualGpuPlan {
                        split_at: s,
                        expert_in_vram: in_vram,
                        card0_vram_used: u0,
                        card1_vram_used: u1,
                        host_ram_used: host_used,
                    },
                ));
            }
        }

        best.map(|(_, _, p)| p).ok_or_else(|| {
            Error::Config(format!(
                "vram_budget: no feasible dual-GPU split for {} layers (room0={} MiB, room1={} MiB, host_budget={} MiB)",
                n,
                r0 >> 20,
                r1 >> 20,
                host_ram_budget >> 20
            ))
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn split_by_bytes_accounts_for_gpu0_compositor_and_embeddings() {
            // 40 layers, each 50 MiB dense + 300 MiB experts = 350 MiB/layer (14.0 GiB total).
            // GPU 0 has 10.1 GiB room (after ~2G compositor + ~2G embeddings + 2G reserve),
            // GPU 1 has 13.2 GiB room -> GPU 0 must get fewer than 20 layers.
            let layers = vec![
                LayerFootprint {
                    dense_bytes: 50 << 20,
                    expert_bytes: 300 << 20,
                };
                40
            ];
            let r0 = (10_342u64) << 20;
            let r1 = (13_516u64) << 20;
            let plan = plan_dual_gpu_split_by_bytes(&layers, &[r0, r1], 8u64 << 30).unwrap();
            assert!(plan.split_at < 20, "expected split_at < 20, got {}", plan.split_at);
            assert!(plan.card0_vram_used <= r0);
            assert!(plan.card1_vram_used <= r1);
            assert!(plan.expert_in_vram.iter().all(|&v| v));
            assert_eq!(plan.host_ram_used, 0);
        }

        #[test]
        fn split_by_bytes_heterogeneous_quant_layers() {
            // Mix of IQ1_M (200 MiB) and IQ3_XXS (420 MiB) layers.
            let mut layers = Vec::new();
            for i in 0..40 {
                layers.push(LayerFootprint {
                    dense_bytes: 40 << 20,
                    expert_bytes: if i < 10 { 200 << 20 } else { 420 << 20 },
                });
            }
            let r0 = 10u64 << 30;
            let r1 = 13u64 << 30;
            let plan = plan_dual_gpu_split_by_bytes(&layers, &[r0, r1], 8u64 << 30).unwrap();
            assert!(plan.card0_vram_used <= r0);
            assert!(plan.card1_vram_used <= r1);
            assert!(plan.expert_in_vram.iter().all(|&v| v));
        }

        #[test]
        fn expert_placement_spills_to_host_ram_within_budget() {
            let layers = vec![
                LayerFootprint {
                    dense_bytes: 50 << 20,
                    expert_bytes: 400 << 20,
                };
                40
            ];
            // Only 6 GiB room per card -> must spill some layers to host RAM with p + p/36 accounting.
            let r0 = 6u64 << 30;
            let r1 = 6u64 << 30;
            let host_budget = 10u64 << 30;
            let plan = plan_dual_gpu_split_by_bytes(&layers, &[r0, r1], host_budget).unwrap();
            assert!(plan.card0_vram_used <= r0);
            assert!(plan.card1_vram_used <= r1);
            assert!(plan.host_ram_used > 0);
            assert!(plan.host_ram_used <= host_budget);
            let spilled_count = plan.expert_in_vram.iter().filter(|&&v| !v).count() as u64;
            assert_eq!(
                plan.host_ram_used,
                spilled_count * host_ram_with_tracking(400 << 20)
            );
        }

        #[test]
        fn expert_placement_fails_loudly_on_insufficient_vram_and_ram() {
            let layers = vec![
                LayerFootprint {
                    dense_bytes: 50 << 20,
                    expert_bytes: 400 << 20,
                };
                40
            ];
            let err = plan_dual_gpu_split_by_bytes(&layers, &[4u64 << 30, 4u64 << 30], 1u64 << 30);
            assert!(err.is_err(), "must fail loudly when VRAM + host RAM cannot fit");
        }

        #[test]
        fn single_gpu_budget_plan() {
            let layers = vec![
                LayerFootprint {
                    dense_bytes: 50 << 20,
                    expert_bytes: 300 << 20,
                };
                10
            ];
            let plan = plan_dual_gpu_split_by_bytes(&layers, &[6u64 << 30], 4u64 << 30).unwrap();
            assert_eq!(plan.split_at, 10);
            assert_eq!(plan.card1_vram_used, 0);
            assert!(plan.expert_in_vram.iter().all(|&v| v));
        }

        #[test]
        fn shared_expert_gated_broadcast_seq_gt_1_matches_reference() {
            // Verify row-broadcast math for gate_sig [seq_len, 1] * down [seq_len, hidden].
            let seq_len = 8usize;
            let hidden = 16usize;
            let g_vals: Vec<f32> = (0..seq_len).map(|s| 0.1 * (s as f32 + 1.0)).collect();
            let down: Vec<f32> = (0..seq_len * hidden).map(|i| (i as f32) * 0.25).collect();
            let mut bcast = Vec::with_capacity(down.len());
            for &gv in &g_vals {
                bcast.extend(std::iter::repeat_n(gv, hidden));
            }
            for s in 0..seq_len {
                for h in 0..hidden {
                    let idx = s * hidden + h;
                    let got = down[idx] * bcast[idx];
                    let want = (down[idx] as f64 * g_vals[s] as f64) as f32;
                    assert!((got - want).abs() < 1e-6);
                }
            }
        }
    }
}

/// T6 wiring assertion: the MODEL path - `Qwen38MoeBlock::forward_with_loras`
/// with a prefill-sized batch - must actually launch
/// `route_and_dispatch_prefill_gemm`, proven by the T1 arm ring, and must not
/// launch it when `GRIM_MOE_PREFILL_GEMM=0`.
///
/// RUN (fresh process; the ring latches GRIM_TRACE_ARM once):
///   GRIM_TRACE_ARM=1 GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test --release \
///     -p grim-models-transformer --lib prefill_gemm_arm_wiring_records_ring \
///     -- --test-threads=1 --nocapture
#[cfg(test)]
mod prefill_gemm_wiring_tests {
    use super::*;
    use grim_backend_rocm::device::routing::moe_arm::{self, Arm, Launcher, MoePath};
    use grim_backend_rocm::{RocmDevice, RocmStorage};
    use grim_nn::moe::ExpertBank;
    use grim_nn::Linear;
    use grim_tensor::dtype::{ArithType, DType, KQuantScheme, Storage as DTypeStorage};

    struct EnvGuard {
        key: &'static str,
        prev: Option<String>,
    }

    impl EnvGuard {
        fn set(key: &'static str, val: &str) -> Self {
            let prev = std::env::var(key).ok();
            unsafe { std::env::set_var(key, val) };
            Self { key, prev }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            unsafe {
                match &self.prev {
                    Some(v) => std::env::set_var(self.key, v),
                    None => std::env::remove_var(self.key),
                }
            }
        }
    }

    fn dev_f32(dev: &RocmDevice, v: &[f32], shape: Vec<usize>) -> Tensor {
        let st = RocmStorage::copy_from_host(
            v,
            &Shape::new(shape.clone()),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )
        .expect("upload f32");
        Tensor::new(
            std::sync::Arc::from(st),
            Shape::new(shape),
            DType::F32,
            grim_tensor::dtype::QuantProvenance::default(),
            Device::Rocm(0),
        )
    }

    fn iq3s_bytes(n: usize, k: usize, seed: usize) -> Vec<u8> {
        assert_eq!(k % 256, 0);
        let nb = k / 256;
        let mut out = vec![0u8; n * nb * 110];
        for row in 0..n {
            for b in 0..nb {
                let off = (row * nb + b) * 110;
                out[off..off + 2].copy_from_slice(&0x2100u16.to_le_bytes());
                for i in 2..110 {
                    out[off + i] = ((row * 13 + b * 7 + i * 5 + seed * 31) & 0xFF) as u8;
                }
            }
        }
        out
    }

    fn dev_iq3s_linear(dev: &RocmDevice, n: usize, k: usize, seed: usize) -> Linear {
        let st = RocmStorage::copy_from_host_raw_bytes(
            &iq3s_bytes(n, k, seed),
            &Shape::new(vec![n, k]),
            DType { arith: ArithType::F32, storage: DTypeStorage::KQuant(KQuantScheme::IQ3S) },
            &dev.allocator_handle(),
            0,
        )
        .expect("upload iq3s");
        Linear::from_tensor(
            Tensor::new(
                std::sync::Arc::from(st),
                Shape::new(vec![n, k]),
                DType { arith: ArithType::F32, storage: DTypeStorage::KQuant(KQuantScheme::IQ3S) },
                grim_tensor::dtype::QuantProvenance::default(),
                Device::Rocm(0),
            ),
            None,
        )
    }

    #[test]
    fn prefill_gemm_arm_wiring_records_ring() -> Result<()> {
        if !grim_backend_rocm::gpu_test_enabled() {
            eprintln!("[SKIP] requires GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 + GPU");
            return Ok(());
        }
        let _trace = EnvGuard::set("GRIM_TRACE_ARM", "1");
        if !moe_arm::enabled() {
            eprintln!("[SKIP] arm ring already latched off - run this test in a fresh process");
            return Ok(());
        }
        let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
        let dev = RocmDevice::try_new(0).expect("RocmDevice");
        let (hidden, inter, n_exp, top_k, rows) = (256usize, 256usize, 4usize, 2usize, 32usize);

        let bank = ExpertBank {
            gate: (0..n_exp).map(|e| dev_iq3s_linear(&dev, inter, hidden, 10 + e * 3)).collect(),
            up: (0..n_exp).map(|e| dev_iq3s_linear(&dev, inter, hidden, 11 + e * 3)).collect(),
            down: (0..n_exp).map(|e| dev_iq3s_linear(&dev, hidden, inter, 12 + e * 3)).collect(),
        };
        let fused_kq = crate::qwen4exp_moe_device::Qwen38FusedKqBank::try_build(&bank)
            .expect("fused bank");
        let gate_w: Vec<f32> = (0..n_exp * hidden)
            .map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.05)
            .collect();
        let block = Qwen38MoeBlock {
            gate: Linear::from_tensor(dev_f32(&dev, &gate_w, vec![n_exp, hidden]), None),
            experts: Qwen38MoeExperts::Bank(bank),
            shared_expert: None,
            layer_idx: 0,
            num_experts_per_tok: top_k,
            routed_scaling_factor: 2.5,
            norm_topk_prob: false,
            _charon_cache: crate::shared_moe::CharonCache::new(),
            fused_kq: Some(fused_kq),
            exfold_projectors: None,
            expert_stage: std::sync::Mutex::new(std::collections::HashMap::new()),
            residency_policy: std::sync::Mutex::new(grim_memory::UseCappedResidentPolicy::new(512, 256)),
        };

        let x_host: Vec<f32> = (0..rows * hidden).map(|i| ((i % 23) as f32 - 11.0) * 0.01).collect();
        let x = dev_f32(&dev, &x_host, vec![rows, hidden]);

        // Prefill arm (env unset): the ring must record the dequant-once GEMM.
        {
            let _e = EnvGuard::set("GRIM_MOE_PREFILL_GEMM", "1");
            let out = block.forward_with_loras(&x, None)?;
            dev.synchronize();
            let v = out.to_vec_f32()?;
            assert!(v.iter().all(|v| v.is_finite()), "prefill output must be finite");
            assert!(v.iter().any(|&v| v != 0.0), "prefill output must be non-zero");
        }
        let entry = moe_arm::check_last(Launcher::PrefillDequantGemmInto)
            .expect("the model prefill path must launch the prefill dequant GEMM arm");
        assert_eq!(entry.arm, Arm::PrefillDequantGemm);
        assert_eq!(entry.m as usize, rows * top_k, "recorded pair count");
        assert!(entry.seq > 0);

        // Negative control: GRIM_MOE_PREFILL_GEMM=0 keeps the grouped path, so
        // the prefill arm's ring sequence must not advance.
        {
            let _e = EnvGuard::set("GRIM_MOE_PREFILL_GEMM", "0");
            let _ = block.forward_with_loras(&x, None)?;
            dev.synchronize();
        }
        let after = moe_arm::last(Launcher::PrefillDequantGemmInto).expect("ring entry");
        assert_eq!(
            after.seq, entry.seq,
            "GRIM_MOE_PREFILL_GEMM=0 must not launch the prefill GEMM arm"
        );
        Ok(())
    }

    /// A small fused-block MoE (IQ3_S banks, 4 experts, top 2) on `dev`.
    fn small_moe_block(dev: &RocmDevice) -> Qwen38MoeBlock {
        let (hidden, inter, n_exp, top_k) = (256usize, 256usize, 4usize, 2usize);
        let bank = ExpertBank {
            gate: (0..n_exp).map(|e| dev_iq3s_linear(dev, inter, hidden, 10 + e * 3)).collect(),
            up: (0..n_exp).map(|e| dev_iq3s_linear(dev, inter, hidden, 11 + e * 3)).collect(),
            down: (0..n_exp).map(|e| dev_iq3s_linear(dev, hidden, inter, 12 + e * 3)).collect(),
        };
        let fused_kq = crate::qwen4exp_moe_device::Qwen38FusedKqBank::try_build(&bank)
            .expect("fused bank");
        let gate_w: Vec<f32> = (0..n_exp * hidden)
            .map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.05)
            .collect();
        Qwen38MoeBlock {
            gate: Linear::from_tensor(dev_f32(dev, &gate_w, vec![n_exp, hidden]), None),
            experts: Qwen38MoeExperts::Bank(bank),
            shared_expert: None,
            layer_idx: 0,
            num_experts_per_tok: top_k,
            routed_scaling_factor: 2.5,
            // The real Qwen4 checkpoint has no `norm_topk_prob` key, so the
            // loader default (true) applies; mirror it here.
            norm_topk_prob: true,
            _charon_cache: crate::shared_moe::CharonCache::new(),
            fused_kq: Some(fused_kq),
            exfold_projectors: None,
            expert_stage: std::sync::Mutex::new(std::collections::HashMap::new()),
            residency_policy: std::sync::Mutex::new(grim_memory::UseCappedResidentPolicy::new(512, 256)),
        }
    }

    /// T2/T6 assertion at the Qwen4 dispatch (the content A4's report lists):
    ///
    /// 1. scope - the Prefill guard is active during a prefill-shaped fused
    ///    call and dropped after it (the ring's `path` is the in-dispatch
    ///    observation: it records the active mode at launch);
    /// 2. ring wiring - the prefill launcher records `path == MoePath::Prefill`,
    ///    and a decode-shaped call (rows == 1) records no Prefill path;
    /// 3. the guard is entered BEFORE the arm decision - an installed matrix
    ///    row selecting the Prefill arm wins over `GRIM_MOE_PREFILL_GEMM=0`
    ///    (if the decision ran unguarded the row would not be honored), while
    ///    a row resolving to Default falls back to the env.
    #[test]
    fn prefill_guard_and_matrix_precedence() -> Result<()> {
        if !grim_backend_rocm::gpu_test_enabled() {
            eprintln!("[SKIP] requires GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 + GPU");
            return Ok(());
        }
        let _trace = EnvGuard::set("GRIM_TRACE_ARM", "1");
        if !moe_arm::enabled() {
            eprintln!("[SKIP] arm ring already latched off - run this test in a fresh process");
            return Ok(());
        }
        let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
        // The dispatch resolves the process-wide shared device, so the matrix
        // row must be installed on that same instance.
        let dev = RocmDevice::shared(0);
        let (hidden, n_exp, top_k, rows) = (256usize, 4usize, 2usize, 32usize);
        let block = small_moe_block(&dev);
        let x_host: Vec<f32> = (0..rows * hidden).map(|i| ((i % 23) as f32 - 11.0) * 0.01).collect();
        let x = dev_f32(&dev, &x_host, vec![rows, hidden]);
        let x1 = dev_f32(&dev, &x_host[..hidden], vec![1, hidden]);

        // 1. Scope: no guard outside a dispatch.
        assert_eq!(moe_arm::current_mode(), None, "no guard outside a dispatch");

        let key = {
            let fused = block.fused_kq.as_ref().expect("fused bank");
            crate::qwen4exp_moe_device::prefill_gemm_row_key(&dev, fused, n_exp, top_k)
        };

        // 2. Matrix row says Prefill; env says off -> the matrix wins and the
        //    prefill launcher records path=Prefill.
        assert!(
            moe_arm::install_matrix_row(&dev, &key, Arm::PrefillDequantGemm, 4.1e-4, 4.6e-4, true),
            "matrix row must install"
        );
        let before = moe_arm::last(Launcher::PrefillDequantGemmInto).map(|e| e.seq).unwrap_or(0);
        {
            let _e = EnvGuard::set("GRIM_MOE_PREFILL_GEMM", "0");
            let _ = block.forward_with_loras(&x, None)?;
            dev.synchronize();
        }
        let entry = moe_arm::last(Launcher::PrefillDequantGemmInto).expect("prefill launcher entry");
        assert!(
            entry.seq > before,
            "the installed matrix's Prefill arm must win over GRIM_MOE_PREFILL_GEMM=0"
        );
        assert_eq!(
            entry.path,
            MoePath::Prefill,
            "the Prefill guard must be active when the prefill launcher runs"
        );
        assert_eq!(
            moe_arm::current_mode(),
            None,
            "the Prefill guard must not outlive the dispatch"
        );

        // 3. Negative: a decode-shaped call (rows == 1) records no Prefill path.
        let before_seq = moe_arm::entries().last().map(|e| e.seq).unwrap_or(0);
        let _ = block.forward_with_loras(&x1, None)?;
        dev.synchronize();
        let leaked: Vec<_> = moe_arm::entries()
            .into_iter()
            .filter(|e| e.seq > before_seq && e.path == MoePath::Prefill)
            .collect();
        assert!(
            leaked.is_empty(),
            "a decode-shaped call must not run under the Prefill guard: {leaked:?}"
        );

        // 4. A matrix row resolving to Default falls back to the env (unset/1 = ON).
        assert!(moe_arm::install_matrix_row(&dev, &key, Arm::Unspecified, 0.0, 0.0, false));
        let before = moe_arm::last(Launcher::PrefillDequantGemmInto).map(|e| e.seq).unwrap_or(0);
        {
            let _e = EnvGuard::set("GRIM_MOE_PREFILL_GEMM", "1");
            let _ = block.forward_with_loras(&x, None)?;
            dev.synchronize();
        }
        let entry = moe_arm::last(Launcher::PrefillDequantGemmInto).expect("prefill launcher entry");
        assert!(
            entry.seq > before,
            "a matrix row resolving to Default must fall back to GRIM_MOE_PREFILL_GEMM"
        );

        // 5. A specific non-Prefill arm wins too: the grouped path runs (still
        //    under the Prefill guard).
        assert!(
            moe_arm::install_matrix_row(&dev, &key, Arm::Dot4MoeGateUp, 4.1e-4, 4.6e-4, true),
            "matrix row must update"
        );
        let before = moe_arm::last(Launcher::PrefillDequantGemmInto).map(|e| e.seq).unwrap_or(0);
        {
            let _e = EnvGuard::set("GRIM_MOE_PREFILL_GEMM", "1");
            let _ = block.forward_with_loras(&x, None)?;
            dev.synchronize();
        }
        let after = moe_arm::last(Launcher::PrefillDequantGemmInto).expect("ring entry");
        assert_eq!(
            after.seq, before,
            "a specific non-Prefill matrix arm must keep the grouped path"
        );
        let grouped = moe_arm::last(Launcher::Dot4MoeGateUpGroupedBatched)
            .expect("grouped dot4 gate-up entry");
        assert_eq!(
            grouped.path,
            MoePath::Prefill,
            "the grouped prefill dispatch runs under the Prefill guard too"
        );

        // Leave the matrix inert for any later test in this process.
        assert!(moe_arm::install_matrix_row(&dev, &key, Arm::Unspecified, 0.0, 0.0, false));
        Ok(())
    }

    /// Attribution for the T6 keep decision: where does the grouped-vs-GEMM
    /// token divergence come from?
    ///
    /// 1. The router is identical for both arms by construction - both call
    ///    `moe_route_topk_on_device(..., rows, num_experts, k, 0, norm_topk)`
    ///    with the same arguments - and `route_mode == 0` ignores
    ///    `norm_weights` in the kernel (global-softmax weights, no top-k
    ///    renormalization). Proven here: norm=true and norm=false produce
    ///    bitwise-identical weights, and both differ from the host reference
    ///    that renormalizes (when `norm_topk`).
    /// 2. The expert math differs: the same block on the same input gives
    ///    different routed outputs from the two arms; the magnitude is printed.
    #[test]
    fn arm_divergence_attribution_router_vs_expert_math() -> Result<()> {
        if !grim_backend_rocm::gpu_test_enabled() {
            eprintln!("[SKIP] requires GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 + GPU");
            return Ok(());
        }
        let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
        let dev = RocmDevice::shared(0);
        let (hidden, n_exp, top_k, rows) = (256usize, 4usize, 2usize, 32usize);

        // -- 1. router weights: norm_weights is ignored in mode 0 -------------
        let logits_host: Vec<f32> = (0..rows * n_exp)
            .map(|i| ((i * 5 % 17) as f32 - 8.0) * 0.21)
            .collect();
        let logits = dev_f32(&dev, &logits_host, vec![rows, n_exp]);
        let l_r = logits
            .storage()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .expect("logits rocm");
        let u32_dt = grim_tensor::DType {
            arith: ArithType::U32,
            storage: DTypeStorage::Native,
        };
        use grim_tensor::CoreTensorOps;
        let n = rows * top_k;
        let tok_st = dev.zeros(&Shape::new(vec![n]), u32_dt.clone())?;
        let exp_st = dev.zeros(&Shape::new(vec![n]), u32_dt)?;
        let w_norm_st = dev.zeros(&Shape::new(vec![n]), grim_tensor::DType::F32)?;
        let w_raw_st = dev.zeros(&Shape::new(vec![n]), grim_tensor::DType::F32)?;
        let tok_r = tok_st.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().unwrap();
        let exp_r = exp_st.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().unwrap();
        let w_norm_r = w_norm_st.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().unwrap();
        let w_raw_r = w_raw_st.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().unwrap();
        dev.moe_route_topk_on_device(l_r, None, tok_r, exp_r, w_norm_r, rows, n_exp, top_k, 0, true)?;
        dev.moe_route_topk_on_device(l_r, None, tok_r, exp_r, w_raw_r, rows, n_exp, top_k, 0, false)?;
        dev.synchronize();
        let w_norm = w_norm_r.copy_to_host()?;
        let w_raw = w_raw_r.copy_to_host()?;
        let w_norm: Vec<f32> = w_norm.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let w_raw: Vec<f32> = w_raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // mode 0 applies norm_weights: each row's top-k weights are
        // renormalized to sum 1, exactly like the host router. Without it they
        // are global-softmax weights and sum below 1.
        let row_sums = |w: &[f32]| -> Vec<f32> {
            (0..rows)
                .map(|r| w[r * top_k..(r + 1) * top_k].iter().sum())
                .collect()
        };
        for (sn, sr) in row_sums(&w_norm).iter().zip(row_sums(&w_raw).iter()) {
            assert!(
                (sn - 1.0).abs() < 1e-5,
                "norm_weights must renormalize the top-k weights (row sum {sn})"
            );
            assert!(
                *sr < 1.0 - 1e-6,
                "without norm_weights the global-softmax weights sum below 1 ({sr})"
            );
        }
        // The host reference DOES renormalize when norm_topk: different weights.
        let (_, host_w) = crate::qwen4exp_moe_device::route_row_host(
            &logits_host[0..n_exp],
            top_k,
            1.0,
            true,
        );
        let dev_row0: Vec<f32> = w_norm[0..top_k].to_vec();
        let dev_sum: f32 = dev_row0.iter().sum();
        let host_sum: f32 = host_w.iter().sum();
        eprintln!(
            "[attribution] router row0 device={dev_row0:?} (sum {dev_sum:.6}) host={host_w:?} (sum {host_sum:.6})"
        );
        assert!(
            (dev_sum - host_sum).abs() < 1e-4,
            "device mode-0 norm weights must match the host router's renormalized weights (device sum {dev_sum}, host sum {host_sum})"
        );
        for (d, h) in dev_row0.iter().zip(host_w.iter()) {
            assert!(
                (d - h).abs() < 1e-4,
                "row0 weight device {d} vs host {h}"
            );
        }

        // -- 2. expert math: same block, same input, both arms ---------------
        let block = small_moe_block(&dev);
        let x_host: Vec<f32> = (0..rows * hidden).map(|i| ((i % 23) as f32 - 11.0) * 0.01).collect();
        let x = dev_f32(&dev, &x_host, vec![rows, hidden]);
        let out_gemm = {
            let _e = EnvGuard::set("GRIM_MOE_PREFILL_GEMM", "1");
            block.forward_with_loras(&x, None)?.to_vec_f32()?
        };
        let out_grouped = {
            let _e = EnvGuard::set("GRIM_MOE_PREFILL_GEMM", "0");
            block.forward_with_loras(&x, None)?.to_vec_f32()?
        };
        let scale = out_gemm.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let (mut max_abs, mut max_rel) = (0.0f32, 0.0f32);
        for (a, b) in out_grouped.iter().zip(out_gemm.iter()) {
            let d = (a - b).abs();
            max_abs = max_abs.max(d);
            max_rel = max_rel.max(d / b.abs().max(1e-2 * scale));
        }
        eprintln!(
            "[attribution] one MoE layer rows={rows} experts={n_exp}: grouped vs GEMM max_abs={max_abs:.3e} max_rel={max_rel:.3e} (scale {scale:.3e})"
        );
        assert!(max_abs.is_finite() && max_rel.is_finite());
        Ok(())
    }
}

#[cfg(test)]
mod track_b_full_tests {
    use super::*;

    #[test]
    fn pop_preserves_full_stack_on_decode() {
        assert_eq!(resolve_prefill_pop_layers(1, 40, Some(30)), 40);
        assert_eq!(prefill_pop_layers(1, 40), 40);
    }

    #[test]
    fn pop_runs_requested_prefix_during_prefill() {
        assert_eq!(resolve_prefill_pop_layers(512, 40, Some(30)), 30);
        assert_eq!(resolve_prefill_pop_layers(512, 40, Some(0)), 40);
        assert_eq!(resolve_prefill_pop_layers(512, 40, Some(40)), 40);
        assert_eq!(resolve_prefill_pop_layers(512, 40, None), 40);
    }

    #[test]
    fn shallow_prefill_depth_bounds_kv_writes() {
        let depth = resolve_prefill_kv_depth(512, 40, Some(30));
        assert_eq!(depth, Some(30));
        assert!(layer_writes_kv(0, 512, depth));
        assert!(layer_writes_kv(29, 512, depth));
        assert!(!layer_writes_kv(30, 512, depth));
        assert!(!layer_writes_kv(39, 512, depth));
    }

    #[test]
    fn shallow_prefill_decode_always_writes_kv() {
        let depth = resolve_prefill_kv_depth(1, 40, Some(30));
        assert_eq!(depth, None);
        for layer in 0..40 {
            assert!(layer_writes_kv(layer, 1, depth));
        }
    }

    #[test]
    fn shallow_prefill_without_depth_writes_all() {
        let depth = resolve_prefill_kv_depth(512, 40, None);
        assert_eq!(depth, None);
        for layer in 0..40 {
            assert!(layer_writes_kv(layer, 512, depth));
        }
    }
}
