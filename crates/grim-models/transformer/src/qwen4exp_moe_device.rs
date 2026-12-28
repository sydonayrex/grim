//! Device-oriented and expert-major MoE helpers for Qwen3.8-Flash-Next (Q1b, Q2).

use std::collections::BTreeMap;

use crate::qwen4exp_baseline_probe::{self as probe, ProbeStage};
use grim_backend_cpu::cpu_tensor;
use grim_core::error::Result;
use grim_tensor::{Shape, Tensor};

/// Expert-major MoE prefill grouping is compile-time enabled (no env var required).
#[inline(always)]
pub const fn moe_expert_major_enabled() -> bool {
    true
}

/// Host routing matching `Qwen38MoeBlock::forward` and HF `TopKRouter`:
/// global max-subtracted softmax over all experts, top-k, optional
/// renormalization of the selected weights (`norm_topk_prob`), then scaled by
/// `routed_scaling_factor`. Ties resolve to the lower expert index.
pub fn route_row_host(
    row: &[f32],
    top_k: usize,
    routed_scaling_factor: f32,
    norm_topk: bool,
) -> (Vec<usize>, Vec<f32>) {
    let mut indexed: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let k = top_k.min(row.len());
    let topk = &indexed[..k];

    let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let denom: f32 = row.iter().map(|l| (l - max_l).exp()).sum::<f32>() + 1e-12;
    // `norm_topk_prob`: renormalize the selected probabilities before scaling.
    let mut weights: Vec<f32> = topk.iter().map(|(_, l)| (l - max_l).exp() / denom).collect();
    let sum: f32 = weights.iter().sum();
    let scale = if !norm_topk {
        routed_scaling_factor
    } else if sum > 0.0 {
        routed_scaling_factor / sum
    } else {
        0.0
    };
    for w in &mut weights {
        *w *= scale;
    }
    let ids: Vec<usize> = topk.iter().map(|(id, _)| *id).collect();
    (ids, weights)
}

/// Expert-major MoE prefill grouping:
/// - Groups `(token_idx, slot_idx)` assignments by `expert_id` so each distinct
///   active expert is staged and executed once per chunk.
/// - Stores per-`(token, slot)` outputs and reduces each token in its ORIGINAL
///   `0..k` top-k slot order so CPU output is bitwise identical to the
///   token-major loop.
/// - Batches the shared expert once over the full `[seq_len, hidden_dim]` input.
#[allow(clippy::too_many_arguments)]
pub fn expert_major_prefill<F, G>(
    x: &Tensor,
    x_vec: &[f32],
    logits_vec: &[f32],
    seq_len: usize,
    hidden_dim: usize,
    num_exp: usize,
    top_k: usize,
    routed_scaling_factor: f32,
    norm_topk: bool,
    has_shared: bool,
    mut run_expert: F,
    mut run_shared: G,
) -> Result<Vec<f32>>
where
    F: FnMut(usize, &Tensor) -> Result<Tensor>,
    G: FnMut(&Tensor) -> Result<Tensor>,
{
    let k = top_k.min(num_exp);
    let mut token_weights: Vec<Vec<f32>> = Vec::with_capacity(seq_len);
    let mut groups: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();

    for s in 0..seq_len {
        let (ids, weights) = probe::span(ProbeStage::Router, || {
            route_row_host(
                &logits_vec[s * num_exp..(s + 1) * num_exp],
                k,
                routed_scaling_factor,
                norm_topk,
            )
        });
        for (slot, &exp_id) in ids.iter().enumerate() {
            groups.entry(exp_id).or_default().push((s, slot));
        }
        token_weights.push(weights);
    }

    let mut slot_outputs: Vec<Vec<f32>> = vec![Vec::new(); seq_len * k];

    probe::span(ProbeStage::ExpertStage, || -> Result<()> {
        for (exp_id, assignments) in &groups {
            let n_tok = assignments.len();
            let mut batch_host_vec = Vec::with_capacity(n_tok * hidden_dim);
            for &(s, _) in assignments {
                batch_host_vec.extend_from_slice(&x_vec[s * hidden_dim..(s + 1) * hidden_dim]);
            }
            let batch_host = cpu_tensor(batch_host_vec, Shape::new(vec![n_tok, hidden_dim]));
            let batch_x = if x.device().is_cpu() {
                batch_host
            } else {
                probe::record_h2d(
                    ProbeStage::ExpertStage,
                    n_tok * hidden_dim * std::mem::size_of::<f32>(),
                );
                grim_nn::modules::move_to_device(&batch_host, x.device())?
            };
            let exp_out = run_expert(*exp_id, &batch_x)?.to_vec_f32()?;
            if !x.device().is_cpu() {
                probe::record_d2h(
                    ProbeStage::ExpertStage,
                    exp_out.len() * std::mem::size_of::<f32>(),
                );
            }
            for (r, &(s, slot)) in assignments.iter().enumerate() {
                slot_outputs[s * k + slot] =
                    exp_out[r * hidden_dim..(r + 1) * hidden_dim].to_vec();
            }
        }
        Ok(())
    })?;

    let mut out_vec = vec![0.0f32; seq_len * hidden_dim];
    for s in 0..seq_len {
        let weights = &token_weights[s];
        for (slot, &w) in weights.iter().enumerate() {
            let eo = &slot_outputs[s * k + slot];
            for d in 0..hidden_dim {
                out_vec[s * hidden_dim + d] += w * eo[d];
            }
        }
    }

    if has_shared {
        let shared_out = probe::span(ProbeStage::ExpertStage, || -> Result<Vec<f32>> {
            let v = run_shared(x)?.to_vec_f32()?;
            if !x.device().is_cpu() {
                probe::record_d2h(ProbeStage::ExpertStage, v.len() * std::mem::size_of::<f32>());
            }
            Ok(v)
        })?;
        for s in 0..seq_len {
            for d in 0..hidden_dim {
                out_vec[s * hidden_dim + d] += shared_out[s * hidden_dim + d];
            }
        }
    }

    Ok(out_vec)
}

/// Device top-k MoE router is compile-time enabled on GPU (no env var required).
#[inline(always)]
pub const fn moe_device_router_enabled() -> bool {
    true
}

/// Default rows per window for [`route_and_dispatch_prefill_gemm`].
///
/// From the T6 sweep (production shape, rows 4096, one layer): 256/1024/2048/4096
/// rows = 1300/353/226/161 ms and 171/459/843/1611 MiB of scratch. The
/// production chunk is clamped to 2048 rows (`min_free_vram`), where 2048
/// already runs as a single window at 843 MiB - so 2048 is the default and
/// 4096 only pays off for 4096-row chunks at about twice the scratch.
const DEFAULT_PREFILL_GEMM_WINDOW_ROWS: usize = 2048;

/// Rows per window of the Qwen4 prefill GEMM arm (`GRIM_MOE_PREFILL_GEMM_WINDOW`).
pub fn moe_prefill_gemm_window_rows() -> usize {
    std::env::var("GRIM_MOE_PREFILL_GEMM_WINDOW")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_PREFILL_GEMM_WINDOW_ROWS)
}

/// Whether the Qwen4 prefill MoE GEMM arm is selected by the env fallback.
///
/// `GRIM_MOE_PREFILL_GEMM=1` picks the dequant-once GEMM arm; unset or "0"
/// keeps the grouped path.
///
/// History: the W4 keep decision left it OFF on a parity failure; the owner
/// turned it ON on 2026-12-17 and the eval that followed found the real cause
/// (the device router ignored `norm_weights` in mode 0, which only this arm
/// trusted). After the router fix the arms agree in quality (PPL 6.1438 vs
/// 6.1478, token parity holds) but the GEMM arm is ~19% SLOWER on the
/// production entry (TTFT 35.72 s mean vs 29.01 s grouped, 3 pairs), so the
/// plan's keep rule (parity AND tok/s) still fails and it is OFF by default.
/// A matrix row with a specific arm still overrides this fallback (see
/// [`prefill_gemm_selected`]).
pub fn moe_prefill_gemm_arm_enabled() -> bool {
    std::env::var("GRIM_MOE_PREFILL_GEMM")
        .map(|v| v != "0")
        .unwrap_or(false)
}

/// Arm-matrix row identity of this dispatch (T6 W4).
///
/// A Prefill row keyed by the model geometry, the packed `(gate, down)` expert
/// bank formats and the Prefill M band (see [`moe_arm::qwen4_moe_row_key`]).
pub fn prefill_gemm_row_key(
    dev: &grim_backend_rocm::RocmDevice,
    fused: &Qwen38FusedKqBank,
    num_experts: usize,
    top_k: usize,
) -> grim_backend_rocm::autotune::MoeKernelKey {
    use grim_backend_rocm::device::routing::moe_arm;
    let fmt = moe_arm::fmt::kq(
        u8::try_from(fused.gate_fmt()).unwrap_or(moe_arm::fmt::KQ_UNKNOWN),
        u8::try_from(fused.down_fmt()).unwrap_or(moe_arm::fmt::KQ_UNKNOWN),
    );
    moe_arm::qwen4_moe_row_key(
        dev.gpu_target_str(),
        fused.hidden,
        fused.inter,
        num_experts,
        top_k,
        fmt,
    )
}

/// The specific arm an installed matrix resolves for this dispatch's row.
///
/// `None` when the matrix is uninstalled for the row or resolves to Default
/// (`Arm::Unspecified`). Read under the Prefill guard at the call site.
pub fn prefill_gemm_matrix_arm(
    dev: &grim_backend_rocm::RocmDevice,
    fused: &Qwen38FusedKqBank,
    num_experts: usize,
    top_k: usize,
) -> Option<grim_backend_rocm::device::routing::moe_arm::Arm> {
    let key = prefill_gemm_row_key(dev, fused, num_experts, top_k);
    grim_backend_rocm::device::routing::moe_arm::matrix_arm(dev, &key)
}

/// Arm precedence for the Qwen4 prefill MoE (T6): matrix first, env fallback.
///
/// - A specific matrix arm wins ONLY on the Prefill path (the row is a Prefill
///   row; the guard must already be active when this runs - that is what makes
///   the guard's position before the arm decision observable). The Prefill GEMM
///   arm is selected only when that arm is [`moe_arm::Arm::PrefillDequantGemm`];
///   any other specific arm keeps the grouped path, the only other arm
///   implemented at this site.
/// - With no matrix row, or a row resolving to Default, the env decides:
///   `GRIM_MOE_PREFILL_GEMM=1` is ON, unset or "0" is the grouped path (the W4
///   keep decision; `shared_moe.rs:1185` keeps its own unset-means-ON
///   convention for the shared arm).
pub fn prefill_gemm_selected(
    matrix_arm: Option<grim_backend_rocm::device::routing::moe_arm::Arm>,
) -> bool {
    use grim_backend_rocm::device::routing::moe_arm::{self, Arm, MoeArmMode};
    match matrix_arm {
        Some(arm) if moe_arm::current_mode() == Some(MoeArmMode::Prefill) => {
            arm == Arm::PrefillDequantGemm
        }
        _ => moe_prefill_gemm_arm_enabled(),
    }
}

/// Prefill dequant-once MoE GEMM over whole token-row windows.
///
/// Routes top-k on device into `[rows * k]` routing buffers, then runs
/// `moe_dequant_gemm_prefill_range_into` once per window of
/// [`moe_prefill_gemm_window_rows`] rows: each window dequantizes an expert's
/// three banks once and runs bucketed f32 GEMMs, with the token reduce writing
/// only that window's rows. ROUTED-ONLY: the caller adds the shared expert.
/// Not capture-safe (the arm reads the routing back on the host).
///
/// The combine weight is `routing_weight * routed_scaling_factor` (the same
/// convention as the `shared_moe.rs` prefill arm).
#[allow(clippy::too_many_arguments)]
pub fn route_and_dispatch_prefill_gemm(
    x: &Tensor,
    router_logits: &Tensor,
    fused: &Qwen38FusedKqBank,
    num_experts: usize,
    top_k: usize,
    routed_scaling_factor: f32,
    norm_topk: bool,
) -> Result<Tensor> {
    let ordinal = fused.ordinal;
    let dev = grim_backend_rocm::RocmDevice::shared(ordinal);
    if dev.is_capturing() {
        return Err(grim_core::error::Error::Backend(
            "route_and_dispatch_prefill_gemm: not capture-safe (host routing readback)".into(),
        ));
    }
    // The dequant-once GEMM arm's expert-bank decoder has no IQ4_XS case
    // (`grim_kq_fmt_block_bytes(7)` is 0, so the kernel writes nothing and the
    // zeros look like a valid result); nor does it decode Qwen4's IQ4_NL (8) or
    // Q3_K (9). Refuse loudly; the grouped GhostRaven/dot4 arm is the supported
    // path for those formats.
    if matches!(
        fused.gate_fmt(),
        7 | QWEN4_KQ_FMT_IQ4NL | QWEN4_KQ_FMT_Q3K
    ) || matches!(
        fused.down_fmt(),
        7 | QWEN4_KQ_FMT_IQ4NL | QWEN4_KQ_FMT_Q3K
    ) {
        return Err(grim_core::error::Error::Backend(
            "route_and_dispatch_prefill_gemm: no IQ4_XS/IQ4_NL/Q3_K decode in the dequant-once GEMM arm; use the grouped arm".into(),
        ));
    }
    let rows = x.shape().elem_count() / fused.hidden.max(1);
    let k = top_k.min(num_experts);
    let out_shape = Shape::new(vec![rows, fused.hidden]);
    use grim_tensor::CoreTensorOps;
    let out_st = dev.zeros(&out_shape, grim_tensor::DType::F32)?;
    let finish = |out_st: Box<dyn grim_tensor::BackendStorage>| -> Tensor {
        Tensor::new(
            std::sync::Arc::from(out_st),
            out_shape.clone(),
            grim_tensor::DType::F32,
            grim_tensor::dtype::QuantProvenance::default(),
            x.device().clone(),
        )
    };
    if rows == 0 || k == 0 {
        return Ok(finish(out_st));
    }
    let x_r = x
        .storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("prefill_gemm: x not RocmStorage".into()))?;
    let rl_r = router_logits
        .storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| {
            grim_core::error::Error::Backend("prefill_gemm: router_logits not RocmStorage".into())
        })?;
    let g_ptrs = fused
        .gate_ptrs
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("prefill_gemm: gate_ptrs not RocmStorage".into()))?;
    let u_ptrs = fused
        .up_ptrs
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("prefill_gemm: up_ptrs not RocmStorage".into()))?;
    let d_ptrs = fused
        .down_ptrs
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("prefill_gemm: down_ptrs not RocmStorage".into()))?;
    let out_r = out_st
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("prefill_gemm: out not RocmStorage".into()))?;

    // Device routing - the same kernel the grouped arm uses. Its weights are the
    // raw softmax probabilities; the combine scale is applied by the GEMM.
    let mut pool = prefill_route_pool().lock().unwrap_or_else(|e| e.into_inner());
    let sc = match pool.entry((ordinal, rows, k)) {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::hash_map::Entry::Vacant(e) => {
            let u32_dt = grim_tensor::DType {
                arith: grim_tensor::ArithType::U32,
                storage: grim_tensor::dtype::Storage::Native,
            };
            let n = rows * k;
            e.insert(PrefillRouteScratch {
                tokens: dev.zeros(&Shape::new(vec![n]), u32_dt.clone())?,
                experts: dev.zeros(&Shape::new(vec![n]), u32_dt)?,
                weights: dev.zeros(&Shape::new(vec![n]), grim_tensor::DType::F32)?,
            })
        }
    };
    let tok_r = sc.tokens.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().unwrap();
    let exp_r = sc.experts.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().unwrap();
    let w_r = sc.weights.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().unwrap();
    dev.moe_route_topk_on_device(
        rl_r,
        None,
        tok_r,
        exp_r,
        w_r,
        rows,
        num_experts,
        k,
        0,
        norm_topk,
    )?;

    let window_rows = moe_prefill_gemm_window_rows().min(rows);
    let pair_capacity = window_rows * k;
    if std::env::var_os("GRIM_MOE_PREFILL_GEMM_TRACE").is_some() {
        eprintln!(
            "[qwen4-prefill-gemm] rows={rows} k={k} window={window_rows} windows={} pairs={} capacity={pair_capacity}",
            rows.div_ceil(window_rows),
            rows * k
        );
    }
    let mut a = 0usize;
    while a < rows {
        let b = (a + window_rows).min(rows);
        dev.moe_dequant_gemm_prefill_range_into(
            x_r,
            g_ptrs,
            u_ptrs,
            d_ptrs,
            tok_r,
            exp_r,
            w_r,
            a * k,
            (b - a) * k,
            pair_capacity,
            out_r,
            rows,
            fused.hidden,
            fused.inter,
            routed_scaling_factor,
            fused.gate_row_bytes,
            fused.down_row_bytes,
            fused.gate_fmt(),
            fused.down_fmt(),
            true,
            true,
        )?;
        a = b;
    }
    Ok(finish(out_st))
}

/// Routing buffers of the prefill GEMM arm, keyed by `(ordinal, rows, k)` so
/// every layer of a chunk reuses one allocation.
struct PrefillRouteScratch {
    tokens: Box<dyn grim_tensor::BackendStorage>,
    experts: Box<dyn grim_tensor::BackendStorage>,
    weights: Box<dyn grim_tensor::BackendStorage>,
}

fn prefill_route_pool() -> &'static std::sync::Mutex<
    std::collections::HashMap<(usize, usize, usize), PrefillRouteScratch>,
> {
    static POOL: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<(usize, usize, usize), PrefillRouteScratch>>,
    > = std::sync::OnceLock::new();
    POOL.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

struct RouterScratch {
    tok_st: Box<dyn grim_tensor::BackendStorage>,
    exp_st: Box<dyn grim_tensor::BackendStorage>,
    w_st: Box<dyn grim_tensor::BackendStorage>,
    packed_st: Box<dyn grim_tensor::BackendStorage>,
}

fn router_scratch_pool() -> &'static std::sync::Mutex<std::collections::HashMap<(usize, usize), RouterScratch>> {
    static POOL: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<(usize, usize), RouterScratch>>,
    > = std::sync::OnceLock::new();
    POOL.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// Device top-k router for Flash-Next (`seq_len == 1`) using `moe_route_topk_on_device`
/// with `route_mode = 0` (global softmax, lower-index tie break) and `norm_weights = false`.
/// Reads back only `k` expert IDs (`u32`) and `k` weights (`f32`) instead of all `num_experts`
/// logits, then applies `routed_scaling_factor`.
pub fn route_topk_flash_next_on_device(
    router_logits: &Tensor,
    num_experts: usize,
    top_k: usize,
    routed_scaling_factor: f32,
    norm_topk: bool,
) -> Result<(Vec<usize>, Vec<f32>)> {
    let ordinal = router_logits.device().ordinal().ok_or_else(|| {
        grim_core::error::Error::Backend("route_topk_flash_next_on_device: non-GPU tensor".into())
    })?;
    let dev = grim_backend_rocm::RocmDevice::shared_if_alive(ordinal).ok_or_else(|| {
        grim_core::error::Error::Backend(format!(
            "route_topk_flash_next_on_device: no live ROCm device {ordinal}"
        ))
    })?;
    let l_rocm = router_logits
        .storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| {
            grim_core::error::Error::Backend(
                "route_topk_flash_next_on_device: logits storage is not RocmStorage".into(),
            )
        })?;

    let k = top_k.min(num_experts);
    let mut pool = router_scratch_pool()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let scratch = match pool.entry((ordinal, k)) {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::hash_map::Entry::Vacant(e) => {
            let u32_dt = grim_tensor::DType {
                arith: grim_tensor::ArithType::U32,
                storage: grim_tensor::dtype::Storage::Native,
            };
            let shape_k = Shape::new(vec![k]);
            let shape_2k = Shape::new(vec![2 * k]);
            use grim_tensor::CoreTensorOps;
            let tok_st = dev.zeros(&shape_k, u32_dt.clone())?;
            let exp_st = dev.zeros(&shape_k, u32_dt.clone())?;
            let w_st = dev.zeros(&shape_k, grim_tensor::DType::F32)?;
            let packed_st = dev.zeros(&shape_2k, u32_dt)?;
            e.insert(RouterScratch {
                tok_st,
                exp_st,
                w_st,
                packed_st,
            })
        }
    };

    let tok_rocm = scratch
        .tok_st
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("tok_st not RocmStorage".into()))?;
    let exp_rocm = scratch
        .exp_st
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("exp_st not RocmStorage".into()))?;
    let w_rocm = scratch
        .w_st
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("w_st not RocmStorage".into()))?;

    let packed_rocm = scratch
        .packed_st
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("packed_st not RocmStorage".into()))?;

    dev.moe_route_topk_on_device(
        l_rocm,
        None,
        tok_rocm,
        exp_rocm,
        w_rocm,
        1,
        num_experts,
        k,
        0,
        false,
    )?;
    dev.pack_router_topk_into(exp_rocm, w_rocm, packed_rocm, k, routed_scaling_factor)?;
    dev.synchronize();

    // Single packed D2H copy of `[exp_ids[k] | scaled_weights[k]]`.
    let packed_bytes = packed_rocm.copy_to_host()?;
    probe::record_d2h(ProbeStage::Router, packed_bytes.len());

    let (exp_bytes, w_bytes) = packed_bytes.split_at(k * 4);
    let ids: Vec<usize> = exp_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
        .collect();
    let weights: Vec<f32> = w_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // The kernel applies the scaling factor; renormalize the top-k weights
    // (`norm_topk_prob`) while keeping the scaled total, matching the host path.
    let sum: f32 = weights.iter().sum();
    let weights = if norm_topk && sum > 0.0 {
        let scale = routed_scaling_factor / sum;
        weights.iter().map(|w| w * scale).collect()
    } else {
        weights
    };
    Ok((ids, weights))
}

/// `kq_native_fmt_id` of Qwen4 GhostRaven-supported `IQ4_NL` experts.
/// IDs 8/9 extend the existing 0..7 K-quant ids without colliding with
/// `IQ2_S` (3) or `IQ4_XS` (7).
pub const QWEN4_KQ_FMT_IQ4NL: i32 = 8;
/// `kq_native_fmt_id` of Qwen4 GhostRaven-supported `Q3_K` experts.
pub const QWEN4_KQ_FMT_Q3K: i32 = 9;
/// `launch_ghost_raven_qwen4_moe_grouped` format id for `IQ4_NL`.
pub const QWEN4_GHOST_FMT_IQ4NL: i32 = 7;
/// `launch_ghost_raven_qwen4_moe_grouped` format id for `Q3_K`.
pub const QWEN4_GHOST_FMT_Q3K: i32 = 3;

/// `GRIM_QWEN4_GHOST_RAVEN` default ON; explicit `0|false|off` falls back to
/// the dot4 mirror arm of `launch_dot4_moe_grouped_batched`.
pub fn qwen4_ghost_raven_enabled() -> bool {
    !matches!(
        std::env::var("GRIM_QWEN4_GHOST_RAVEN").ok().as_deref(),
        Some("0") | Some("false") | Some("FALSE") | Some("off") | Some("OFF")
    )
}

/// `GRIM_QWEN4_PAIR=1` enables the GhostCrow fused `gate+up` arm.
pub fn qwen4_ghost_crow_pair_enabled() -> bool {
    std::env::var("GRIM_QWEN4_PAIR").as_deref() == Ok("1")
}

/// GhostRaven format id (`7 = IQ4_NL`, `3 = Q3_K`) when gate and down banks
/// share a Qwen4 GhostRaven-supported format; otherwise `None` so the caller
/// stays on the pre-existing K-quant dot4 arms.
pub fn qwen4_ghost_raven_fmt(fused: &Qwen38FusedKqBank) -> Option<i32> {
    if fused.gate_fmt() != fused.down_fmt() {
        return None;
    }
    match fused.gate_fmt() {
        QWEN4_KQ_FMT_IQ4NL => Some(QWEN4_GHOST_FMT_IQ4NL),
        QWEN4_KQ_FMT_Q3K => Some(QWEN4_GHOST_FMT_Q3K),
        _ => None,
    }
}

/// Maps `KQuantScheme` to `launch_dot4_moe_grouped`'s format id
/// (0 = IQ3_S, 1 = Q4_K, 2 = IQ3_XXS, 3 = IQ2_S, 4 = IQ2_XS, 5 = IQ2_XXS,
/// 6 = IQ1_M, 7 = IQ4_XS, 8 = IQ4_NL, 9 = Q3_K).
pub fn kq_native_fmt_id(dt: &grim_tensor::DType) -> Option<i32> {
    use grim_tensor::dtype::{KQuantScheme, Storage};
    match dt.storage {
        Storage::KQuant(KQuantScheme::IQ3S) => Some(0),
        Storage::KQuant(KQuantScheme::Q4K) => Some(1),
        Storage::KQuant(KQuantScheme::IQ3XXS) => Some(2),
        Storage::KQuant(KQuantScheme::IQ2S) => Some(3),
        Storage::KQuant(KQuantScheme::IQ2XS) => Some(4),
        Storage::KQuant(KQuantScheme::IQ2XXS) => Some(5),
        Storage::KQuant(KQuantScheme::IQ1M) => Some(6),
        Storage::KQuant(KQuantScheme::IQ4XS) => Some(7),
        Storage::KQuant(KQuantScheme::IQ4NL) => Some(QWEN4_KQ_FMT_IQ4NL),
        Storage::KQuant(KQuantScheme::Q3K) => Some(QWEN4_KQ_FMT_Q3K),
        _ => None,
    }
}

/// Pre-uploaded device pointer tables for single-launch `grim_moe_fused_dispatch_kq_native`.
pub struct Qwen38FusedKqBank {
    pub gate_ptrs: Box<dyn grim_tensor::BackendStorage>,
    pub up_ptrs: Box<dyn grim_tensor::BackendStorage>,
    pub down_ptrs: Box<dyn grim_tensor::BackendStorage>,
    pub gate_row_bytes: u64,
    pub down_row_bytes: u64,
    pub fmt_packed: i32,
    pub hidden: usize,
    pub inter: usize,
    pub ordinal: usize,
    /// `(gate, up, down)` weight handles per expert (cheap Arc clones of the
    /// resident bank) kept only so the lazy WhiteCrow requant can reach them
    /// after load. Empty unless the WhiteCrow arm is enabled.
    whitecrow_sources: Vec<(
        grim_tensor::Tensor,
        grim_tensor::Tensor,
        grim_tensor::Tensor,
    )>,
    /// Lazy WhiteCrow u4-group128 expert stacks (`GRIM_MOE_WHITECROW_QWEN4=1`).
    whitecrow: std::sync::Mutex<Option<Qwen38WhiteCrowStacks>>,
    /// Latched so a failed/refused stack build prints once, not per step.
    whitecrow_build_failed: std::sync::atomic::AtomicBool,
    /// The same handles for the corvid arms (WhiteRaven / ForestRaven). Empty
    /// unless one of `GRIM_MOE_WHITERAVEN_QWEN4` / `GRIM_MOE_FORESTRAVEN_QWEN4`
    /// is enabled at build time.
    corvid_sources: Vec<(
        grim_tensor::Tensor,
        grim_tensor::Tensor,
        grim_tensor::Tensor,
    )>,
    /// Lazy WhiteRaven blocked-FP8 expert stacks (`GRIM_MOE_WHITERAVEN_QWEN4=1`).
    whiteraven: std::sync::Mutex<Option<Qwen38WhiteRavenStacks>>,
    whiteraven_build_failed: std::sync::atomic::AtomicBool,
    /// Lazy ForestRaven int8-per-row expert stacks (`GRIM_MOE_FORESTRAVEN_QWEN4=1`).
    forest_raven: std::sync::Mutex<Option<Qwen38ForestRavenStacks>>,
    forest_raven_build_failed: std::sync::atomic::AtomicBool,
    /// The same handles for the GreyRook arm. Empty unless
    /// `GRIM_MOE_GREYROOK_QWEN4=1` at build time.
    grey_rook_sources: Vec<(
        grim_tensor::Tensor,
        grim_tensor::Tensor,
        grim_tensor::Tensor,
    )>,
    /// Lazy GreyRook IQ3_XXS/IQ3_S expert stacks (`GRIM_MOE_GREYROOK_QWEN4=1`).
    grey_rook: std::sync::Mutex<Option<Qwen38GreyRookStacks>>,
    grey_rook_build_failed: std::sync::atomic::AtomicBool,
}

impl Qwen38FusedKqBank {
    /// Gate/up format id (`kq_native_fmt_id`): the HIGH half of `fmt_packed`.
    /// The prefill dequant arm passes this straight to
    /// `grim_dequant_expert_banks_f32` as `gate_fmt`.
    #[inline]
    pub fn gate_fmt(&self) -> i32 {
        (self.fmt_packed >> 16) & 0xFFFF
    }

    /// Down format id (`kq_native_fmt_id`): the LOW half of `fmt_packed`.
    #[inline]
    pub fn down_fmt(&self) -> i32 {
        self.fmt_packed & 0xFFFF
    }

    pub fn try_build(bank: &grim_nn::moe::ExpertBank) -> Option<Self> {
        let n = bank.num_experts();
        if n == 0 {
            return None;
        }
        let ordinal = bank.gate[0].weight.device().ordinal()?;
        let g_fmt = kq_native_fmt_id(&bank.gate[0].weight.dtype())?;
        let u_fmt = kq_native_fmt_id(&bank.up[0].weight.dtype())?;
        let d_fmt = kq_native_fmt_id(&bank.down[0].weight.dtype())?;
        if g_fmt != u_fmt {
            return None;
        }
        let g_shape = bank.gate[0].weight.shape().dims();
        let d_shape = bank.down[0].weight.shape().dims();
        if g_shape.len() != 2 || d_shape.len() != 2 {
            return None;
        }
        let inter = g_shape[0];
        let hidden = g_shape[1];
        // IQ4_XS's grouped kernel walks 256-weight super-blocks (8 groups of 32
        // weights, one group per lane); a K that is not a multiple of 256 has no
        // correct walk. Refuse the fused path for BOTH projections (the bank is
        // shared) so the generic per-expert arm runs instead.
        if (g_fmt == 7 || d_fmt == 7) && (hidden % 256 != 0 || inter % 256 != 0) {
            return None;
        }
        // Qwen4 GhostRaven pointer-table kernels walk 32-weight IQ4_NL blocks
        // (18 B) and 256-weight Q3_K super-blocks (110 B). Refuse the fused
        // path for misaligned K on either projection rather than reading past
        // the weight row.
        if (g_fmt == QWEN4_KQ_FMT_IQ4NL || d_fmt == QWEN4_KQ_FMT_IQ4NL)
            && (hidden % 32 != 0 || inter % 32 != 0)
        {
            return None;
        }
        if (g_fmt == QWEN4_KQ_FMT_Q3K || d_fmt == QWEN4_KQ_FMT_Q3K)
            && (hidden % 256 != 0 || inter % 256 != 0)
        {
            return None;
        }
        let mut g_u32 = Vec::with_capacity(n * 2);
        let mut u_u32 = Vec::with_capacity(n * 2);
        let mut d_u32 = Vec::with_capacity(n * 2);
        let mut gate_row_bytes = 0u64;
        let mut down_row_bytes = 0u64;
        for i in 0..n {
            let gs = bank.gate[i].weight.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()?;
            let us = bank.up[i].weight.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()?;
            let ds = bank.down[i].weight.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()?;
            let gp = gs.device_ptr_checked().ok()?;
            let up = us.device_ptr_checked().ok()?;
            let dp = ds.device_ptr_checked().ok()?;
            if i == 0 {
                gate_row_bytes = (gs.bytes() / inter.max(1)) as u64;
                down_row_bytes = (ds.bytes() / hidden.max(1)) as u64;
            }
            g_u32.push(gp as u32);
            g_u32.push((gp >> 32) as u32);
            u_u32.push(up as u32);
            u_u32.push((up >> 32) as u32);
            d_u32.push(dp as u32);
            d_u32.push((dp >> 32) as u32);
        }
        let dev = grim_backend_rocm::RocmDevice::shared(ordinal);
        let u32_dt = grim_tensor::DType {
            arith: grim_tensor::ArithType::U32,
            storage: grim_tensor::dtype::Storage::Native,
        };
        let upload_u32 = |v: &[u32]| -> Option<Box<dyn grim_tensor::BackendStorage>> {
            use grim_tensor::CoreTensorOps;
            let f_view: Vec<f32> = v.iter().map(|&x| f32::from_bits(x)).collect();
            dev.from_cpu(&f_view, &Shape::new(vec![v.len()]), u32_dt.clone()).ok()
        };
        let whitecrow_sources = if qwen4_whitecrow_enabled() {
            (0..n)
                .map(|i| {
                    (
                        bank.gate[i].weight.clone(),
                        bank.up[i].weight.clone(),
                        bank.down[i].weight.clone(),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        let corvid_sources = if qwen4_whiteraven_enabled() || qwen4_forest_raven_enabled() {
            (0..n)
                .map(|i| {
                    (
                        bank.gate[i].weight.clone(),
                        bank.up[i].weight.clone(),
                        bank.down[i].weight.clone(),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        let grey_rook_sources = if qwen4_grey_rook_enabled() {
            (0..n)
                .map(|i| {
                    (
                        bank.gate[i].weight.clone(),
                        bank.up[i].weight.clone(),
                        bank.down[i].weight.clone(),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        Some(Self {
            gate_ptrs: upload_u32(&g_u32)?,
            up_ptrs: upload_u32(&u_u32)?,
            down_ptrs: upload_u32(&d_u32)?,
            gate_row_bytes,
            down_row_bytes,
            fmt_packed: (d_fmt & 0xFFFF) | ((g_fmt & 0xFFFF) << 16),
            hidden,
            inter,
            ordinal,
            whitecrow_sources,
            whitecrow: std::sync::Mutex::new(None),
            whitecrow_build_failed: std::sync::atomic::AtomicBool::new(false),
            corvid_sources,
            whiteraven: std::sync::Mutex::new(None),
            whiteraven_build_failed: std::sync::atomic::AtomicBool::new(false),
            forest_raven: std::sync::Mutex::new(None),
            forest_raven_build_failed: std::sync::atomic::AtomicBool::new(false),
            grey_rook_sources,
            grey_rook: std::sync::Mutex::new(None),
            grey_rook_build_failed: std::sync::atomic::AtomicBool::new(false),
        })
    }
}

// ─── WhiteCrow u4-group128 arm (GRIM_MOE_WHITECROW_QWEN4=1) ──────────────────
//
// The per-pair `grim_moe_fused_dispatch_whitecrow` arm over the Qwen4 expert
// banks requantized to grim's own u4-group128 format (0.5 B/weight for the
// codes + bf16 scale and u8 zero per 128-weight group). The stacks are PER
// LAYER - all experts of one projection in one expert-strided blob - so they
// compete for VRAM with the model itself and are built lazily on the first
// dispatch. `GRIM_MOE_WHITECROW_BUDGET_MB` is the process-wide cap (default 0
// = the arm stays off) and a layer also needs its per-layer bytes to fit the
// device's free VRAM beside `GRIM_MOE_WHITECROW_RESERVE_MB` (default 1024).
// A layer that does not fit keeps the grouped K-quant path and the trace says
// so: mixed arms are a MEASUREMENT configuration, not a production one.

/// Stacked WhiteCrow u4-group128 expert blobs for one Qwen4 MoE layer.
///
/// One blob per projection, expert `e` at `e * stride`, each blob
/// `[u64][qweight u32][u64][scales bf16][u64][zeros u8]` - the layout
/// `grim_moe_fused_dispatch_whitecrow` decodes in-register.
pub struct Qwen38WhiteCrowStacks {
    pub gate: Box<dyn grim_tensor::BackendStorage>,
    pub up: Box<dyn grim_tensor::BackendStorage>,
    pub down: Box<dyn grim_tensor::BackendStorage>,
    pub gate_stride: u64,
    pub down_stride: u64,
}

/// VRAM committed by the Qwen4 WhiteCrow stacks, charged against
/// `GRIM_MOE_WHITECROW_BUDGET_MB`.
static WC_QWEN4_COMMITTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// VRAM committed so far by the Qwen4 WhiteCrow stacks (diagnostic/test
/// observable: it only grows when the arm actually built a layer's stacks).
pub fn qwen4_whitecrow_committed_bytes() -> u64 {
    WC_QWEN4_COMMITTED.load(std::sync::atomic::Ordering::Relaxed)
}

/// `GRIM_MOE_WHITECROW_QWEN4=1` selects the WhiteCrow per-pair arm for the
/// Qwen4 fused dispatch (default off).
pub fn qwen4_whitecrow_enabled() -> bool {
    matches!(
        std::env::var("GRIM_MOE_WHITECROW_QWEN4").as_deref(),
        Ok("1" | "true" | "on")
    )
}

/// `GRIM_MOE_GREYROOK_QWEN4=1` selects the GreyRook arm (IQ3_XXS / IQ3_S
/// weights decoded to E4M3 for the FP8 WMMA) for the Qwen4 fused dispatch
/// (default off). Its per-expert stacks are the checkpoint's own IQ bytes, so
/// no requant is needed - unlike the WhiteCrow arm.
pub fn qwen4_grey_rook_enabled() -> bool {
    matches!(
        std::env::var("GRIM_MOE_GREYROOK_QWEN4").as_deref(),
        Ok("1" | "true" | "on")
    )
}

fn qwen4_whitecrow_budget_bytes() -> u64 {
    std::env::var("GRIM_MOE_WHITECROW_BUDGET_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|m| m.saturating_mul(1024 * 1024))
        .unwrap_or(0)
}

fn qwen4_whitecrow_reserve_bytes() -> u64 {
    std::env::var("GRIM_MOE_WHITECROW_RESERVE_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(1024)
        .saturating_mul(1024 * 1024)
}

fn trace_whitecrow_once(msg: &str) {
    static ONCE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    if ONCE.set(()).is_ok() {
        eprintln!("[qwen4-whitecrow] {msg}");
    }
}

/// Requantize one packed K-quant expert weight into the WhiteCrow blob
/// segment `[u64][qw][u64][sc][u64][zr]`.
fn whitecrow_blob_from_weight(
    rocm: &grim_backend_rocm::RocmDevice,
    w: &grim_tensor::Tensor,
    n: usize,
    k: usize,
) -> Result<Vec<u8>> {
    use grim_tensor::dtype::Storage;
    let scheme = match &w.dtype().storage {
        Storage::KQuant(s) => *s,
        other => {
            return Err(grim_core::error::Error::Backend(format!(
                "qwen4 whitecrow: unsupported expert weight storage {other:?}"
            )))
        }
    };
    let rs = w
        .storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| {
            grim_core::error::Error::Backend("qwen4 whitecrow: weight not RocmStorage".into())
        })?;
    let conv = rocm.requant_kquant_to_whitecrow(rs, n, k, scheme)?;
    let qw = conv.qweight_rocm()?.copy_to_host()?;
    let sc = conv.scales_rocm()?.copy_to_host()?;
    let zr = conv.zeros_rocm()?.copy_to_host()?;
    let mut blob = Vec::with_capacity(qw.len() + sc.len() + zr.len() + 24);
    blob.extend_from_slice(&(qw.len() as u64).to_le_bytes());
    blob.extend_from_slice(&qw);
    blob.extend_from_slice(&(sc.len() as u64).to_le_bytes());
    blob.extend_from_slice(&sc);
    blob.extend_from_slice(&(zr.len() as u64).to_le_bytes());
    blob.extend_from_slice(&zr);
    Ok(blob)
}

/// One expert-strided blob from all experts of one projection.
fn whitecrow_stack(
    rocm: &grim_backend_rocm::RocmDevice,
    sources: &[grim_tensor::Tensor],
    n: usize,
    k: usize,
) -> Result<(Box<dyn grim_tensor::BackendStorage>, u64)> {
    use grim_tensor::MemoryOps;
    let mut blob: Vec<u8> = Vec::new();
    for w in sources {
        blob.extend_from_slice(&whitecrow_blob_from_weight(rocm, w, n, k)?);
    }
    let stride = (blob.len() / sources.len().max(1)) as u64;
    let shape = Shape::new(vec![blob.len()]);
    let st = rocm.from_cpu_bytes(
        &blob,
        &shape,
        grim_tensor::DType {
            arith: grim_tensor::ArithType::U8,
            storage: grim_tensor::dtype::Storage::Native,
        },
    )?;
    Ok((st, stride))
}

/// Build one layer's WhiteCrow stacks under the budget and free-VRAM checks.
/// `Ok(None)` = refused (traced); the caller stays on the grouped path.
fn build_qwen4_whitecrow_stacks(
    sources: &[(
        grim_tensor::Tensor,
        grim_tensor::Tensor,
        grim_tensor::Tensor,
    )],
    ordinal: usize,
    hidden: usize,
    inter: usize,
) -> Result<Option<Qwen38WhiteCrowStacks>> {
    use std::sync::atomic::Ordering;
    let n = sources.len();
    if n == 0 || hidden % 128 != 0 || inter % 128 != 0 || hidden == 0 || inter == 0 {
        trace_whitecrow_once("stacks refused: degenerate geometry");
        return Ok(None);
    }
    // Per-expert blob bytes: 3 u64 headers + qw (u4) + bf16 scales + u8 zeros
    // per 128-weight group. gate/up are [inter, hidden], down [hidden, inter].
    let per_expert = (inter * hidden / 2 + inter * (hidden / 128) * 3 + 24) * 2
        + (hidden * inter / 2 + hidden * (inter / 128) * 3 + 24);
    let per_layer = (per_expert * n) as u64;
    let budget = qwen4_whitecrow_budget_bytes();
    let committed = WC_QWEN4_COMMITTED.load(Ordering::Relaxed);
    if budget == 0 || committed.saturating_add(per_layer) > budget {
        trace_whitecrow_once(&format!(
            "stacks refused: layer needs {:.1} MiB, committed {:.1} / budget {:.1} MiB \
             (GRIM_MOE_WHITECROW_BUDGET_MB) - remaining layers keep the grouped path",
            per_layer as f64 / 1048576.0,
            committed as f64 / 1048576.0,
            budget as f64 / 1048576.0,
        ));
        return Ok(None);
    }
    let (free, _total) = grim_backend_rocm::vram_info(ordinal);
    let reserve = qwen4_whitecrow_reserve_bytes();
    if free < per_layer + reserve {
        trace_whitecrow_once(&format!(
            "stacks refused: rocm:{ordinal} free {:.1} MiB < layer {:.1} + reserve {:.1} MiB",
            free as f64 / 1048576.0,
            per_layer as f64 / 1048576.0,
            reserve as f64 / 1048576.0,
        ));
        return Ok(None);
    }
    let rocm = grim_backend_rocm::RocmDevice::shared(ordinal);
    let gate_src: Vec<_> = sources.iter().map(|t| t.0.clone()).collect();
    let up_src: Vec<_> = sources.iter().map(|t| t.1.clone()).collect();
    let down_src: Vec<_> = sources.iter().map(|t| t.2.clone()).collect();
    let (gate, gate_stride) = whitecrow_stack(&rocm, &gate_src, inter, hidden)?;
    let (up, up_stride) = whitecrow_stack(&rocm, &up_src, inter, hidden)?;
    if up_stride != gate_stride {
        return Err(grim_core::error::Error::Backend(
            "qwen4 whitecrow: gate/up stride mismatch".into(),
        ));
    }
    let (down, down_stride) = whitecrow_stack(&rocm, &down_src, hidden, inter)?;
    WC_QWEN4_COMMITTED.fetch_add(per_layer, Ordering::Relaxed);
    eprintln!(
        "[qwen4-whitecrow] rocm:{ordinal} stacks: {n} experts, gate/up {:.1} MiB, down {:.1} MiB \
         (committed {:.1} / budget {:.1} MiB)",
        (gate_stride * n as u64) as f64 / 1048576.0,
        (down_stride * n as u64) as f64 / 1048576.0,
        (committed + per_layer) as f64 / 1048576.0,
        budget as f64 / 1048576.0,
    );
    Ok(Some(Qwen38WhiteCrowStacks {
        gate,
        up,
        down,
        gate_stride,
        down_stride,
    }))
}

/// Dispatch one routed batch through the WhiteCrow per-pair kernel when the
/// arm is on and this layer's stacks fit. Returns `false` (caller continues
/// with the grouped path) when the arm is off, refused, or capturing.
#[allow(clippy::too_many_arguments)]
fn try_qwen4_whitecrow(
    dev: &grim_backend_rocm::RocmDevice,
    fused: &Qwen38FusedKqBank,
    x_r: &grim_backend_rocm::RocmStorage,
    tok_r: &grim_backend_rocm::RocmStorage,
    exp_r: &grim_backend_rocm::RocmStorage,
    w_r: &grim_backend_rocm::RocmStorage,
    num_pairs: usize,
    out_r: &grim_backend_rocm::RocmStorage,
    routed_scaling_factor: f32,
) -> Result<bool> {
    use std::sync::atomic::Ordering;
    if num_pairs == 0 || !qwen4_whitecrow_enabled() {
        return Ok(false);
    }
    // The lazy build does host work (D2H of the bank) - never inside a
    // capture bracket. Once built the kernel itself is capture-safe.
    let mut guard = fused.whitecrow.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        if dev.is_capturing() {
            return Ok(false);
        }
        match build_qwen4_whitecrow_stacks(
            &fused.whitecrow_sources,
            fused.ordinal,
            fused.hidden,
            fused.inter,
        ) {
            Ok(Some(w)) => *guard = Some(w),
            Ok(None) => {}
            Err(e) => {
                if !fused.whitecrow_build_failed.swap(true, Ordering::Relaxed) {
                    eprintln!("[qwen4-whitecrow] stacks unavailable, grouped path stays: {e}");
                }
            }
        }
    }
    let wc = match guard.as_ref() {
        Some(wc) => wc,
        None => return Ok(false),
    };
    let gate_r = wc
        .gate
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("whitecrow gate blob not RocmStorage".into()))?;
    let up_r = wc
        .up
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("whitecrow up blob not RocmStorage".into()))?;
    let down_r = wc
        .down
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("whitecrow down blob not RocmStorage".into()))?;
    dev.moe_fused_dispatch_whitecrow_grouped_into(
        x_r,
        gate_r,
        up_r,
        down_r,
        tok_r,
        exp_r,
        w_r,
        num_pairs,
        out_r,
        fused.hidden,
        fused.inter,
        routed_scaling_factor,
        wc.gate_stride,
        wc.down_stride,
    )?;
    Ok(true)
}

// ─── GreyRook arm (GRIM_MOE_GREYROOK_QWEN4=1) ────────────────────────────────
//
// `grim_ice_raven_moe_dispatch` over the checkpoint's own IQ3_XXS / IQ3_S
// expert banks: the weights keep their 3.06 / 3.44 bpw size (no requant and no
// 8-bit resident copy) and the kernel decodes them to E4M3 for the FP8 WMMA.
// It writes UNWEIGHTED per-pair rows into `part`, exactly like the WhiteRaven /
// ForestRaven arms, so the caller's fixed-order reduce finishes it.
// Stacks are PER LAYER and built lazily on the first dispatch;
// `GRIM_MOE_GREYROOK_BUDGET_MB` caps them process-wide (default 0 = off) and
// `GRIM_MOE_GREYROOK_RESERVE_MB` (default 1024) must stay free on the device.

/// Stacked IQ3_XXS / IQ3_S expert blobs for one Qwen4 MoE layer. Expert `e` at
/// `e * stride`; each segment is the checkpoint's packed IQ bytes verbatim.
pub struct Qwen38GreyRookStacks {
    pub gate: Box<dyn grim_tensor::BackendStorage>,
    pub up: Box<dyn grim_tensor::BackendStorage>,
    pub down: Box<dyn grim_tensor::BackendStorage>,
    pub gate_stride: u64,
    pub down_stride: u64,
    pub fmt: u32,
}

/// VRAM committed by the Qwen4 GreyRook stacks, charged against
/// `GRIM_MOE_GREYROOK_BUDGET_MB`.
static GR_QWEN4_COMMITTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// VRAM committed so far by the Qwen4 GreyRook stacks (diagnostic/test
/// observable: it only grows when the arm actually built a layer's stacks).
pub fn qwen4_grey_rook_committed_bytes() -> u64 {
    GR_QWEN4_COMMITTED.load(std::sync::atomic::Ordering::Relaxed)
}

fn qwen4_grey_rook_budget_bytes() -> u64 {
    std::env::var("GRIM_MOE_GREYROOK_BUDGET_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|m| m.saturating_mul(1024 * 1024))
        .unwrap_or(0)
}

fn qwen4_grey_rook_reserve_bytes() -> u64 {
    std::env::var("GRIM_MOE_GREYROOK_RESERVE_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(1024)
        .saturating_mul(1024 * 1024)
}

fn trace_grey_rook_once(msg: &str) {
    static ONCE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    if ONCE.set(()).is_ok() {
        eprintln!("[qwen4-greyrook] {msg}");
    }
}

/// GreyRook format id of one expert weight, when the kernel serves it.
fn grey_rook_weight_format(w: &grim_tensor::Tensor) -> Option<u32> {
    match &w.dtype().storage {
        grim_tensor::dtype::Storage::KQuant(s) => {
            grim_backend_rocm::kernels::grey_rook::grey_rook_format(*s)
        }
        _ => None,
    }
}

/// One expert-strided blob from all experts of one projection: the packed IQ
/// bytes verbatim (GreyRook decodes in-kernel, so nothing is requantized).
fn grey_rook_stack(
    rocm: &grim_backend_rocm::RocmDevice,
    sources: &[grim_tensor::Tensor],
) -> Result<(Box<dyn grim_tensor::BackendStorage>, u64)> {
    use grim_tensor::MemoryOps;
    let mut blob: Vec<u8> = Vec::new();
    for w in sources {
        let rs = w
            .storage()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| {
                grim_core::error::Error::Backend("qwen4 greyrook: weight not RocmStorage".into())
            })?;
        blob.extend_from_slice(&rs.copy_to_host()?);
    }
    let stride = (blob.len() / sources.len().max(1)) as u64;
    let shape = Shape::new(vec![blob.len()]);
    let st = rocm.from_cpu_bytes(
        &blob,
        &shape,
        grim_tensor::DType {
            arith: grim_tensor::ArithType::U8,
            storage: grim_tensor::dtype::Storage::Native,
        },
    )?;
    Ok((st, stride))
}

/// Build one layer's GreyRook stacks under the budget and free-VRAM checks.
/// `Ok(None)` = refused (traced); the caller stays on the grouped path.
fn build_qwen4_grey_rook_stacks(
    sources: &[(
        grim_tensor::Tensor,
        grim_tensor::Tensor,
        grim_tensor::Tensor,
    )],
    ordinal: usize,
    hidden: usize,
    inter: usize,
) -> Result<Option<Qwen38GreyRookStacks>> {
    use std::sync::atomic::Ordering;
    let n = sources.len();
    if n == 0 || hidden % 256 != 0 || inter % 256 != 0 || hidden == 0 || inter == 0 {
        trace_grey_rook_once("stacks refused: degenerate geometry");
        return Ok(None);
    }
    // The kernel takes one format id, so all three projections must agree.
    let fmt = match grey_rook_weight_format(&sources[0].0) {
        Some(f) => f,
        None => {
            trace_grey_rook_once("stacks refused: gate weight is not IQ3_XXS/IQ3_S");
            return Ok(None);
        }
    };
    if grey_rook_weight_format(&sources[0].1) != Some(fmt)
        || grey_rook_weight_format(&sources[0].2) != Some(fmt)
    {
        trace_grey_rook_once("stacks refused: gate/up/down formats differ");
        return Ok(None);
    }
    let bb: u64 = if fmt == 1 { 110 } else { 98 };
    let per_expert = (inter as u64 * (hidden as u64 / 256) * bb) * 2
        + (hidden as u64 * (inter as u64 / 256) * bb);
    let per_layer = per_expert * n as u64;
    let budget = qwen4_grey_rook_budget_bytes();
    let committed = GR_QWEN4_COMMITTED.load(Ordering::Relaxed);
    if budget == 0 || committed.saturating_add(per_layer) > budget {
        trace_grey_rook_once(&format!(
            "stacks refused: layer needs {:.1} MiB, committed {:.1} / budget {:.1} MiB \
             (GRIM_MOE_GREYROOK_BUDGET_MB) - remaining layers keep the grouped path",
            per_layer as f64 / 1048576.0,
            committed as f64 / 1048576.0,
            budget as f64 / 1048576.0,
        ));
        return Ok(None);
    }
    let (free, _total) = grim_backend_rocm::vram_info(ordinal);
    let reserve = qwen4_grey_rook_reserve_bytes();
    if free < per_layer + reserve {
        trace_grey_rook_once(&format!(
            "stacks refused: rocm:{ordinal} free {:.1} MiB < layer {:.1} + reserve {:.1} MiB",
            free as f64 / 1048576.0,
            per_layer as f64 / 1048576.0,
            reserve as f64 / 1048576.0,
        ));
        return Ok(None);
    }
    let rocm = grim_backend_rocm::RocmDevice::shared(ordinal);
    let gate_src: Vec<_> = sources.iter().map(|t| t.0.clone()).collect();
    let up_src: Vec<_> = sources.iter().map(|t| t.1.clone()).collect();
    let down_src: Vec<_> = sources.iter().map(|t| t.2.clone()).collect();
    let (gate, gate_stride) = grey_rook_stack(&rocm, &gate_src)?;
    let (up, up_stride) = grey_rook_stack(&rocm, &up_src)?;
    if up_stride != gate_stride {
        return Err(grim_core::error::Error::Backend(
            "qwen4 greyrook: gate/up stride mismatch".into(),
        ));
    }
    let (down, down_stride) = grey_rook_stack(&rocm, &down_src)?;
    GR_QWEN4_COMMITTED.fetch_add(per_layer, Ordering::Relaxed);
    eprintln!(
        "[qwen4-greyrook] rocm:{ordinal} stacks: {n} experts, gate/up {:.1} MiB, down {:.1} MiB \
         (committed {:.1} / budget {:.1} MiB)",
        (gate_stride * n as u64) as f64 / 1048576.0,
        (down_stride * n as u64) as f64 / 1048576.0,
        (committed + per_layer) as f64 / 1048576.0,
        budget as f64 / 1048576.0,
    );
    Ok(Some(Qwen38GreyRookStacks {
        gate,
        up,
        down,
        gate_stride,
        down_stride,
        fmt,
    }))
}

/// Dispatch one routed batch through GreyRook when the arm is on and this
/// layer's stacks fit. Returns `false` (caller continues with the grouped
/// path) when the arm is off, refused, or capturing.
#[allow(clippy::too_many_arguments)]
fn try_qwen4_grey_rook(
    dev: &grim_backend_rocm::RocmDevice,
    fused: &Qwen38FusedKqBank,
    x_r: &grim_backend_rocm::RocmStorage,
    tok_r: &grim_backend_rocm::RocmStorage,
    exp_r: &grim_backend_rocm::RocmStorage,
    w_r: &grim_backend_rocm::RocmStorage,
    num_pairs: usize,
    out_r: &grim_backend_rocm::RocmStorage,
) -> Result<bool> {
    use std::sync::atomic::Ordering;
    if num_pairs == 0 || !qwen4_grey_rook_enabled() {
        return Ok(false);
    }
    // The lazy build does host work (D2H of the bank) - never inside a
    // capture bracket. Once built the kernel itself is capture-safe.
    let mut guard = fused.grey_rook.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        if dev.is_capturing() {
            return Ok(false);
        }
        match build_qwen4_grey_rook_stacks(
            &fused.grey_rook_sources,
            fused.ordinal,
            fused.hidden,
            fused.inter,
        ) {
            Ok(Some(g)) => *guard = Some(g),
            Ok(None) => {}
            Err(e) => {
                if !fused.grey_rook_build_failed.swap(true, Ordering::Relaxed) {
                    eprintln!("[qwen4-greyrook] stacks unavailable, grouped path stays: {e}");
                }
            }
        }
    }
    let gr = match guard.as_ref() {
        Some(gr) => gr,
        None => return Ok(false),
    };
    let gate_r = gr
        .gate
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("greyrook gate blob not RocmStorage".into()))?;
    let up_r = gr
        .up
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("greyrook up blob not RocmStorage".into()))?;
    let down_r = gr
        .down
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("greyrook down blob not RocmStorage".into()))?;
    dev.launch_grey_rook_moe_dispatch(
        x_r,
        gate_r,
        up_r,
        down_r,
        tok_r,
        exp_r,
        w_r,
        num_pairs,
        out_r,
        fused.hidden,
        fused.inter,
        gr.gate_stride,
        gr.down_stride,
        gr.fmt,
    )?;
    Ok(true)
}

// ─── corvid arms: WhiteRaven FP8 WMMA + ForestRaven int8 dot4 ───────────────
//
// Both arms requantize the Qwen4 expert banks into a resident per-layer stack
// (one expert-strided blob per projection), charged against a budget env, and
// write UNWEIGHTED per-pair rows into the grouped path's `part` buffer; the
// caller's existing fixed-order reduce applies the routing weight, so the arms
// differ from the grouped dot4 path only in the expert math.
//
// They are decode-shaped grouped forms: one block per (token, expert) pair.
// A mixed arm (some layers converted, the rest grouped) is a MEASUREMENT
// configuration, not a production one - the budget env decides how many layers
// fit beside the model.

/// Stacked WhiteRaven blocked-FP8 expert blobs for one Qwen4 MoE layer.
/// Expert `e` at `e * stride`; each blob is `block_fp8_16x16` codes of
/// `[inter, hidden]` (gate/up) or `[hidden, inter]` (down).
pub struct Qwen38WhiteRavenStacks {
    pub gate: Box<dyn grim_tensor::BackendStorage>,
    pub up: Box<dyn grim_tensor::BackendStorage>,
    pub down: Box<dyn grim_tensor::BackendStorage>,
    pub gate_stride: u64,
    pub down_stride: u64,
}

/// Stacked ForestRaven int8-per-row expert blobs for one Qwen4 MoE layer.
/// Expert `e` at `e * stride`; each blob is the framed
/// `[u64 codes_len][i8 codes][u64 scales_len][f32 row scales]` layout.
pub struct Qwen38ForestRavenStacks {
    pub gate: Box<dyn grim_tensor::BackendStorage>,
    pub up: Box<dyn grim_tensor::BackendStorage>,
    pub down: Box<dyn grim_tensor::BackendStorage>,
    pub gate_stride: u64,
    pub down_stride: u64,
}

static WR_QWEN4_COMMITTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FR_QWEN4_COMMITTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// VRAM committed so far by the Qwen4 WhiteRaven stacks (test observable: it
/// only grows when the arm actually built a layer's stacks).
pub fn qwen4_whiteraven_committed_bytes() -> u64 {
    WR_QWEN4_COMMITTED.load(std::sync::atomic::Ordering::Relaxed)
}

/// VRAM committed so far by the Qwen4 ForestRaven stacks.
pub fn qwen4_forest_raven_committed_bytes() -> u64 {
    FR_QWEN4_COMMITTED.load(std::sync::atomic::Ordering::Relaxed)
}

/// `GRIM_MOE_WHITERAVEN_QWEN4=1` selects the WhiteRaven FP8 WMMA arm (default off).
pub fn qwen4_whiteraven_enabled() -> bool {
    matches!(
        std::env::var("GRIM_MOE_WHITERAVEN_QWEN4").as_deref(),
        Ok("1" | "true" | "on")
    )
}

/// `GRIM_MOE_FORESTRAVEN_QWEN4=1` selects the ForestRaven int8 dot4 arm
/// (default off). When both are set WhiteRaven wins (it is the narrower format).
pub fn qwen4_forest_raven_enabled() -> bool {
    matches!(
        std::env::var("GRIM_MOE_FORESTRAVEN_QWEN4").as_deref(),
        Ok("1" | "true" | "on")
    )
}

fn qwen4_arm_budget_bytes(key: &str) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|m| m.saturating_mul(1024 * 1024))
        .unwrap_or(0)
}

fn qwen4_arm_reserve_bytes(key: &str) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(1024)
        .saturating_mul(1024 * 1024)
}

fn trace_corvid_once(tag: &str, msg: &str) {
    use std::sync::OnceLock;
    static WR_ONCE: OnceLock<()> = OnceLock::new();
    static FR_ONCE: OnceLock<()> = OnceLock::new();
    let once = if tag == "whiteraven" { &WR_ONCE } else { &FR_ONCE };
    if once.set(()).is_ok() {
        eprintln!("[qwen4-{tag}] {msg}");
    }
}

/// The K-quant scheme behind one expert weight, or a named error.
fn corvid_weight_scheme(w: &grim_tensor::Tensor) -> Result<grim_tensor::KQuantScheme> {
    match &w.dtype().storage {
        grim_tensor::Storage::KQuant(s) => Ok(*s),
        other => Err(grim_core::error::Error::Backend(format!(
            "qwen4 corvid: unsupported expert weight storage {other:?}"
        ))),
    }
}

/// One expert-strided blob from per-expert segments (already framed).
fn corvid_stack(
    rocm: &grim_backend_rocm::RocmDevice,
    blob: Vec<u8>,
    n: usize,
) -> Result<(Box<dyn grim_tensor::BackendStorage>, u64)> {
    use grim_tensor::MemoryOps;
    if n == 0 || blob.is_empty() || blob.len() % n != 0 {
        return Err(grim_core::error::Error::Backend(format!(
            "qwen4 corvid: stack of {} bytes does not divide into {n} experts",
            blob.len()
        )));
    }
    let stride = (blob.len() / n) as u64;
    let st = rocm.from_cpu_bytes(
        &blob,
        &Shape::new(vec![blob.len()]),
        grim_tensor::DType {
            arith: grim_tensor::ArithType::U8,
            storage: grim_tensor::dtype::Storage::Native,
        },
    )?;
    Ok((st, stride))
}

/// Requantize one Qwen4 layer's expert banks into WhiteRaven stacks under the
/// budget and free-VRAM checks. `Ok(None)` = refused (traced); the caller keeps
/// the grouped path for this layer.
fn build_qwen4_whiteraven_stacks(
    sources: &[(
        grim_tensor::Tensor,
        grim_tensor::Tensor,
        grim_tensor::Tensor,
    )],
    ordinal: usize,
    hidden: usize,
    inter: usize,
) -> Result<Option<Qwen38WhiteRavenStacks>> {
    use std::sync::atomic::Ordering;
    let n = sources.len();
    if n == 0 || hidden == 0 || inter == 0 || hidden % 16 != 0 || inter % 16 != 0 {
        trace_corvid_once("whiteraven", "stacks refused: degenerate geometry");
        return Ok(None);
    }
    // FP8 is 1 B/weight: gate+up+down = 3 * hidden * inter bytes per expert.
    let per_layer = (3 * hidden * inter * n) as u64;
    let budget = qwen4_arm_budget_bytes("GRIM_MOE_WHITERAVEN_BUDGET_MB");
    let committed = WR_QWEN4_COMMITTED.load(Ordering::Relaxed);
    if budget == 0 || committed.saturating_add(per_layer) > budget {
        trace_corvid_once(
            "whiteraven",
            &format!(
                "stacks refused: layer needs {:.1} MiB, committed {:.1} / budget {:.1} MiB \
                 (GRIM_MOE_WHITERAVEN_BUDGET_MB) - remaining layers keep the grouped path",
                per_layer as f64 / 1048576.0,
                committed as f64 / 1048576.0,
                budget as f64 / 1048576.0,
            ),
        );
        return Ok(None);
    }
    let (free, _total) = grim_backend_rocm::vram_info(ordinal);
    let reserve = qwen4_arm_reserve_bytes("GRIM_MOE_WHITERAVEN_RESERVE_MB");
    if free < per_layer + reserve {
        trace_corvid_once(
            "whiteraven",
            &format!(
                "stacks refused: rocm:{ordinal} free {:.1} MiB < layer {:.1} + reserve {:.1} MiB",
                free as f64 / 1048576.0,
                per_layer as f64 / 1048576.0,
                reserve as f64 / 1048576.0,
            ),
        );
        return Ok(None);
    }
    let rocm = grim_backend_rocm::RocmDevice::shared(ordinal);
    let mut g_blob: Vec<u8> = Vec::new();
    let mut u_blob: Vec<u8> = Vec::new();
    let mut d_blob: Vec<u8> = Vec::new();
    for (g, u, d) in sources {
        let g_rs = g
            .storage()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| {
                grim_core::error::Error::Backend("qwen4 whiteraven: gate not RocmStorage".into())
            })?;
        let u_rs = u
            .storage()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| {
                grim_core::error::Error::Backend("qwen4 whiteraven: up not RocmStorage".into())
            })?;
        let d_rs = d
            .storage()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| {
                grim_core::error::Error::Backend("qwen4 whiteraven: down not RocmStorage".into())
            })?;
        g_blob.extend_from_slice(&rocm.requant_kquant_to_whiteraven(
            g_rs,
            inter,
            hidden,
            corvid_weight_scheme(g)?,
        )?);
        u_blob.extend_from_slice(&rocm.requant_kquant_to_whiteraven(
            u_rs,
            inter,
            hidden,
            corvid_weight_scheme(u)?,
        )?);
        d_blob.extend_from_slice(&rocm.requant_kquant_to_whiteraven(
            d_rs,
            hidden,
            inter,
            corvid_weight_scheme(d)?,
        )?);
    }
    let (gate, gate_stride) = corvid_stack(&rocm, g_blob, n)?;
    let (up, up_stride) = corvid_stack(&rocm, u_blob, n)?;
    if up_stride != gate_stride {
        return Err(grim_core::error::Error::Backend(
            "qwen4 whiteraven: gate/up stride mismatch".into(),
        ));
    }
    let (down, down_stride) = corvid_stack(&rocm, d_blob, n)?;
    WR_QWEN4_COMMITTED.fetch_add(per_layer, Ordering::Relaxed);
    eprintln!(
        "[qwen4-whiteraven] rocm:{ordinal} stacks: {n} experts, gate/up {:.1} MiB, down {:.1} MiB \
         (committed {:.1} / budget {:.1} MiB)",
        (gate_stride * n as u64) as f64 / 1048576.0,
        (down_stride * n as u64) as f64 / 1048576.0,
        (committed + per_layer) as f64 / 1048576.0,
        budget as f64 / 1048576.0,
    );
    Ok(Some(Qwen38WhiteRavenStacks {
        gate,
        up,
        down,
        gate_stride,
        down_stride,
    }))
}

/// Requantize one Qwen4 layer's expert banks into ForestRaven stacks under the
/// budget and free-VRAM checks. `Ok(None)` = refused (traced).
fn build_qwen4_forest_raven_stacks(
    sources: &[(
        grim_tensor::Tensor,
        grim_tensor::Tensor,
        grim_tensor::Tensor,
    )],
    ordinal: usize,
    hidden: usize,
    inter: usize,
) -> Result<Option<Qwen38ForestRavenStacks>> {
    use std::sync::atomic::Ordering;
    let n = sources.len();
    if n == 0 || hidden == 0 || inter == 0 || hidden % 32 != 0 || inter % 32 != 0 {
        trace_corvid_once("forest-raven", "stacks refused: degenerate geometry");
        return Ok(None);
    }
    // int8 codes + one f32 per output row, framed with two u64 lengths.
    let per_expert = 2 * (16 + inter * hidden + 4 * inter) + (16 + hidden * inter + 4 * hidden);
    let per_layer = (per_expert * n) as u64;
    let budget = qwen4_arm_budget_bytes("GRIM_MOE_FORESTRAVEN_BUDGET_MB");
    let committed = FR_QWEN4_COMMITTED.load(Ordering::Relaxed);
    if budget == 0 || committed.saturating_add(per_layer) > budget {
        trace_corvid_once(
            "forest-raven",
            &format!(
                "stacks refused: layer needs {:.1} MiB, committed {:.1} / budget {:.1} MiB \
                 (GRIM_MOE_FORESTRAVEN_BUDGET_MB) - remaining layers keep the grouped path",
                per_layer as f64 / 1048576.0,
                committed as f64 / 1048576.0,
                budget as f64 / 1048576.0,
            ),
        );
        return Ok(None);
    }
    let (free, _total) = grim_backend_rocm::vram_info(ordinal);
    let reserve = qwen4_arm_reserve_bytes("GRIM_MOE_FORESTRAVEN_RESERVE_MB");
    if free < per_layer + reserve {
        trace_corvid_once(
            "forest-raven",
            &format!(
                "stacks refused: rocm:{ordinal} free {:.1} MiB < layer {:.1} + reserve {:.1} MiB",
                free as f64 / 1048576.0,
                per_layer as f64 / 1048576.0,
                reserve as f64 / 1048576.0,
            ),
        );
        return Ok(None);
    }
    let rocm = grim_backend_rocm::RocmDevice::shared(ordinal);
    let mut g_blob: Vec<u8> = Vec::new();
    let mut u_blob: Vec<u8> = Vec::new();
    let mut d_blob: Vec<u8> = Vec::new();
    for (g, u, d) in sources {
        let g_rs = g
            .storage()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| {
                grim_core::error::Error::Backend("qwen4 forest: gate not RocmStorage".into())
            })?;
        let u_rs = u
            .storage()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| {
                grim_core::error::Error::Backend("qwen4 forest: up not RocmStorage".into())
            })?;
        let d_rs = d
            .storage()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .ok_or_else(|| {
                grim_core::error::Error::Backend("qwen4 forest: down not RocmStorage".into())
            })?;
        let frame = |dst: &mut Vec<u8>, codes: Vec<u8>, scales: Vec<u8>| {
            dst.reserve(16 + codes.len() + scales.len());
            dst.extend_from_slice(&(codes.len() as u64).to_le_bytes());
            dst.extend_from_slice(&codes);
            dst.extend_from_slice(&(scales.len() as u64).to_le_bytes());
            dst.extend_from_slice(&scales);
        };
        let (gc, gs) = rocm.requant_kquant_to_forest_raven(
            g_rs,
            inter,
            hidden,
            corvid_weight_scheme(g)?,
        )?;
        frame(&mut g_blob, gc, gs);
        let (uc, us) = rocm.requant_kquant_to_forest_raven(
            u_rs,
            inter,
            hidden,
            corvid_weight_scheme(u)?,
        )?;
        frame(&mut u_blob, uc, us);
        let (dc, ds) = rocm.requant_kquant_to_forest_raven(
            d_rs,
            hidden,
            inter,
            corvid_weight_scheme(d)?,
        )?;
        frame(&mut d_blob, dc, ds);
    }
    let (gate, gate_stride) = corvid_stack(&rocm, g_blob, n)?;
    let (up, up_stride) = corvid_stack(&rocm, u_blob, n)?;
    if up_stride != gate_stride {
        return Err(grim_core::error::Error::Backend(
            "qwen4 forest: gate/up stride mismatch".into(),
        ));
    }
    let (down, down_stride) = corvid_stack(&rocm, d_blob, n)?;
    FR_QWEN4_COMMITTED.fetch_add(per_layer, Ordering::Relaxed);
    eprintln!(
        "[qwen4-forest-raven] rocm:{ordinal} stacks: {n} experts, gate/up {:.1} MiB, down {:.1} MiB \
         (committed {:.1} / budget {:.1} MiB)",
        (gate_stride * n as u64) as f64 / 1048576.0,
        (down_stride * n as u64) as f64 / 1048576.0,
        (committed + per_layer) as f64 / 1048576.0,
        budget as f64 / 1048576.0,
    );
    Ok(Some(Qwen38ForestRavenStacks {
        gate,
        up,
        down,
        gate_stride,
        down_stride,
    }))
}

/// Dispatch one routed batch through the WhiteRaven FP8 WMMA kernel when the
/// arm is on, this layer's stacks fit, and the GPU is gfx12. Returns `false`
/// (caller continues with the grouped path) otherwise.
#[allow(clippy::too_many_arguments)]
fn try_qwen4_whiteraven(
    dev: &grim_backend_rocm::RocmDevice,
    fused: &Qwen38FusedKqBank,
    x_r: &grim_backend_rocm::RocmStorage,
    tok_r: &grim_backend_rocm::RocmStorage,
    exp_r: &grim_backend_rocm::RocmStorage,
    w_r: &grim_backend_rocm::RocmStorage,
    num_pairs: usize,
    pair_out: &grim_backend_rocm::RocmStorage,
) -> Result<bool> {
    use std::sync::atomic::Ordering;
    if num_pairs == 0 || !qwen4_whiteraven_enabled() {
        return Ok(false);
    }
    // FP8 WMMA is gfx1200/gfx1201 only - a non-RDNA4 device keeps grouped.
    if !matches!(
        grim_backend_rocm::quantization::gcn_arch(dev.gcn_arch()),
        grim_backend_rocm::quantization::GcnArch::RDNA4
    ) {
        trace_corvid_once("whiteraven", "arm skipped: FP8 WMMA needs gfx1200/gfx1201");
        return Ok(false);
    }
    let mut guard = fused.whiteraven.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        if dev.is_capturing() {
            return Ok(false);
        }
        match build_qwen4_whiteraven_stacks(
            &fused.corvid_sources,
            fused.ordinal,
            fused.hidden,
            fused.inter,
        ) {
            Ok(Some(s)) => *guard = Some(s),
            Ok(None) => {}
            Err(e) => {
                if !fused.whiteraven_build_failed.swap(true, Ordering::Relaxed) {
                    eprintln!("[qwen4-whiteraven] stacks unavailable, grouped path stays: {e}");
                }
            }
        }
    }
    let Some(st) = guard.as_ref() else {
        return Ok(false);
    };
    let gate_r = st.gate.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().ok_or_else(
        || grim_core::error::Error::Backend("whiteraven gate blob not RocmStorage".into()),
    )?;
    let up_r = st.up.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().ok_or_else(
        || grim_core::error::Error::Backend("whiteraven up blob not RocmStorage".into()),
    )?;
    let down_r = st.down.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().ok_or_else(
        || grim_core::error::Error::Backend("whiteraven down blob not RocmStorage".into()),
    )?;
    // Owner decision 2026-12-19: the production MoE path is whichever kernel is
    // fastest overall. For this arm's blocked-FP8 stacks that is IceRaven - the
    // persistent, pair-count-adaptive, pipelined form of the WhiteRaven math
    // (bitwise-equal `pair_out`, 2-8.7x faster than the per-pair base kernel,
    // and 1.34x/3.53x/1.77x the grouped K-quant path at rows=1/2/2048 pairs).
    dev.launch_ice_raven_moe_dispatch(
        x_r,
        gate_r,
        up_r,
        down_r,
        tok_r,
        exp_r,
        w_r,
        num_pairs,
        pair_out,
        fused.hidden,
        fused.inter,
        st.gate_stride,
        st.down_stride,
    )?;
    Ok(true)
}

/// Dispatch one routed batch through the ForestRaven int8 dot4 kernel when the
/// arm is on and this layer's stacks fit. Returns `false` otherwise.
#[allow(clippy::too_many_arguments)]
fn try_qwen4_forest_raven(
    dev: &grim_backend_rocm::RocmDevice,
    fused: &Qwen38FusedKqBank,
    x_r: &grim_backend_rocm::RocmStorage,
    tok_r: &grim_backend_rocm::RocmStorage,
    exp_r: &grim_backend_rocm::RocmStorage,
    w_r: &grim_backend_rocm::RocmStorage,
    num_pairs: usize,
    pair_out: &grim_backend_rocm::RocmStorage,
) -> Result<bool> {
    use std::sync::atomic::Ordering;
    // WhiteRaven is tried first (narrower format); ForestRaven only runs when
    // the WhiteRaven arm declined this dispatch.
    if num_pairs == 0 || !qwen4_forest_raven_enabled() {
        return Ok(false);
    }
    if !grim_backend_rocm::kernels::charon::dot4_supported(dev.gcn_arch()) {
        trace_corvid_once("forest-raven", "arm skipped: no dot4 on this GPU");
        return Ok(false);
    }
    let mut guard = fused.forest_raven.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        if dev.is_capturing() {
            return Ok(false);
        }
        match build_qwen4_forest_raven_stacks(
            &fused.corvid_sources,
            fused.ordinal,
            fused.hidden,
            fused.inter,
        ) {
            Ok(Some(s)) => *guard = Some(s),
            Ok(None) => {}
            Err(e) => {
                if !fused.forest_raven_build_failed.swap(true, Ordering::Relaxed) {
                    eprintln!("[qwen4-forest-raven] stacks unavailable, grouped path stays: {e}");
                }
            }
        }
    }
    let Some(st) = guard.as_ref() else {
        return Ok(false);
    };
    let gate_r = st.gate.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().ok_or_else(
        || grim_core::error::Error::Backend("forest-raven gate blob not RocmStorage".into()),
    )?;
    let up_r = st.up.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().ok_or_else(
        || grim_core::error::Error::Backend("forest-raven up blob not RocmStorage".into()),
    )?;
    let down_r = st.down.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().ok_or_else(
        || grim_core::error::Error::Backend("forest-raven down blob not RocmStorage".into()),
    )?;
    dev.launch_moe_forest_raven_into(
        x_r,
        gate_r,
        up_r,
        down_r,
        tok_r,
        exp_r,
        w_r,
        num_pairs,
        pair_out,
        fused.hidden,
        fused.inter,
        st.gate_stride,
        st.down_stride,
    )?;
    Ok(true)
}

/// `GRIM_MOE_EXPERT_RUN=1` selects the row-shared GhostRaven expert-run kernels
/// for verify windows (`rows` 2..=4) in the backend MoE GEMV launchers used by this
/// module (`launch_qwen4_grouped_projection` and
/// `launch_dot4_moe_gate_up_grouped_batched`). Default off; an unsupported
/// format is a hard backend error, never a silent fallback.
pub fn qwen4_moe_expert_run_enabled() -> bool {
    matches!(
        std::env::var("GRIM_MOE_EXPERT_RUN").as_deref(),
        Ok("1" | "true" | "on")
    )
}

/// One GhostRaven/dot4 grouped projection over `Qwen38FusedKqBank`'s per-expert
/// pointer table. `GRIM_QWEN4_GHOST_RAVEN` (default ON) selects the GhostRaven
/// kernel; explicit `0` selects the bitwise-equal dot4 mirror. Any other fmt
/// is rejected by the backend launcher, never silently reinterpreted.
/// `GRIM_MOE_EXPERT_RUN=1` overrides the per-slot grouped decode for `rows > 1`
/// with an expert-run kernel that streams each expert's weight panel once per
/// up-to-4-row run chunk (bitwise parity gate: `moe_expert_run_parity.rs`).
#[allow(clippy::too_many_arguments)]
fn launch_qwen4_grouped_projection(
    dev: &grim_backend_rocm::RocmDevice,
    kq_fmt: i32,
    ghost_fmt: Option<i32>,
    act_q81: &grim_backend_rocm::RocmStorage,
    b_ptrs: &grim_backend_rocm::RocmStorage,
    router_experts: &grim_backend_rocm::RocmStorage,
    out: &grim_backend_rocm::RocmStorage,
    rows: usize,
    top_k: usize,
    n: usize,
    k: usize,
    shared_a: bool,
) -> Result<()> {
    if let Some(gfmt) = ghost_fmt.filter(|_| qwen4_ghost_raven_enabled()) {
        dev.launch_ghost_raven_qwen4_moe_grouped(
            gfmt,
            act_q81,
            b_ptrs,
            router_experts,
            out,
            rows,
            top_k,
            n,
            k,
            shared_a,
        )?;
    } else {
        dev.launch_dot4_moe_grouped_batched(
            kq_fmt,
            act_q81,
            b_ptrs,
            router_experts,
            out,
            rows,
            top_k,
            n,
            k,
            shared_a,
        )?;
    }
    Ok(())
}

/// Gate+up projections for the Qwen4 fused dispatch. When `GRIM_QWEN4_PAIR=1`
/// the GhostCrow paired kernel replaces the two separate launches; unsupported
/// formats fail loudly rather than silently falling back.
#[allow(clippy::too_many_arguments)]
fn launch_qwen4_gate_up(
    dev: &grim_backend_rocm::RocmDevice,
    kq_fmt: i32,
    ghost_fmt: Option<i32>,
    act_q81: &grim_backend_rocm::RocmStorage,
    g_ptrs: &grim_backend_rocm::RocmStorage,
    u_ptrs: &grim_backend_rocm::RocmStorage,
    router_experts: &grim_backend_rocm::RocmStorage,
    gate_r: &grim_backend_rocm::RocmStorage,
    up_r: &grim_backend_rocm::RocmStorage,
    rows: usize,
    top_k: usize,
    inter: usize,
    hidden: usize,
    shared_a: bool,
) -> Result<()> {
    if qwen4_ghost_crow_pair_enabled() {
        if ghost_fmt != Some(QWEN4_GHOST_FMT_IQ4NL) {
            return Err(grim_core::error::Error::Backend(format!(
                "qwen4 GhostCrow paired gate/up requires IQ4_NL (kq fmt {QWEN4_KQ_FMT_IQ4NL}), got kq fmt {kq_fmt}"
            )));
        }
        dev.launch_ghost_crow_qwen4_gate_up_pair(
            QWEN4_GHOST_FMT_IQ4NL,
            act_q81,
            g_ptrs,
            u_ptrs,
            router_experts,
            gate_r,
            up_r,
            rows,
            top_k,
            inter,
            hidden,
            shared_a,
        )?;
        return Ok(());
    }
    launch_qwen4_grouped_projection(
        dev, kq_fmt, ghost_fmt, act_q81, g_ptrs, router_experts, gate_r,
        rows, top_k, inter, hidden, shared_a,
    )?;
    launch_qwen4_grouped_projection(
        dev, kq_fmt, ghost_fmt, act_q81, u_ptrs, router_experts, up_r,
        rows, top_k, inter, hidden, shared_a,
    )
}

/// Fully D2D single-launch MoE (`grim_moe_route_topk` + `grim_moe_fused_dispatch_kq_native`)
/// with zero `dev.synchronize()` and zero host readback.
#[allow(clippy::too_many_arguments)]
pub fn route_and_dispatch_fused_kq_native(
    x: &Tensor,
    router_logits: &Tensor,
    fused: &Qwen38FusedKqBank,
    num_experts: usize,
    top_k: usize,
    routed_scaling_factor: f32,
    norm_topk: bool,
) -> Result<Tensor> {
    route_and_dispatch_fused_kq_native_with_q81(
        x,
        router_logits,
        fused,
        num_experts,
        top_k,
        routed_scaling_factor,
        norm_topk,
        None,
    )
}

/// Variant of [`route_and_dispatch_fused_kq_native`] accepting the Q8_1 bytes
/// of `x` produced by the fused RMSNorm+Q8_1 pass, which skips
/// `launch_quantize_q8_1` on the normed activation.
#[allow(clippy::too_many_arguments)]
pub fn route_and_dispatch_fused_kq_native_with_q81(
    x: &Tensor,
    router_logits: &Tensor,
    fused: &Qwen38FusedKqBank,
    num_experts: usize,
    top_k: usize,
    routed_scaling_factor: f32,
    norm_topk: bool,
    x_q81_in: Option<&grim_backend_rocm::RocmStorage>,
) -> Result<Tensor> {
    let ordinal = x.device().ordinal().ok_or_else(|| {
        grim_core::error::Error::Backend("fused_kq_native: non-GPU tensor".into())
    })?;
    let dev = grim_backend_rocm::RocmDevice::shared(ordinal);
    let x_rocm = x.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("fused_kq_native: x not RocmStorage".into()))?;
    let l_rocm = router_logits.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("fused_kq_native: logits not RocmStorage".into()))?;
    let k = top_k.min(num_experts);
    let mut pool = router_scratch_pool().lock().unwrap_or_else(|e| e.into_inner());
    let scratch = match pool.entry((ordinal, k)) {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::hash_map::Entry::Vacant(e) => {
            let u32_dt = grim_tensor::DType {
                arith: grim_tensor::ArithType::U32,
                storage: grim_tensor::dtype::Storage::Native,
            };
            use grim_tensor::CoreTensorOps;
            e.insert(RouterScratch {
                tok_st: dev.zeros(&Shape::new(vec![k]), u32_dt.clone())?,
                exp_st: dev.zeros(&Shape::new(vec![k]), u32_dt.clone())?,
                w_st: dev.zeros(&Shape::new(vec![k]), grim_tensor::DType::F32)?,
                packed_st: dev.zeros(&Shape::new(vec![2 * k]), u32_dt)?,
            })
        }
    };
    let tok_rocm = scratch.tok_st.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().unwrap();
    let exp_rocm = scratch.exp_st.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().unwrap();
    let w_rocm = scratch.w_st.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().unwrap();

    dev.moe_route_topk_on_device(
        l_rocm,
        None,
        tok_rocm,
        exp_rocm,
        w_rocm,
        1,
        num_experts,
        k,
        0,
        norm_topk,
    )?;

    let g_fmt = fused.gate_fmt();
    let d_fmt = fused.down_fmt();

    struct Dot4MoeScratch {
        x_q81: Box<dyn grim_tensor::BackendStorage>,
        gate_out: Box<dyn grim_tensor::BackendStorage>,
        up_out: Box<dyn grim_tensor::BackendStorage>,
        act_q81: Box<dyn grim_tensor::BackendStorage>,
        part_out: Box<dyn grim_tensor::BackendStorage>,
        out_buf: std::sync::Arc<dyn grim_tensor::BackendStorage>,
    }
    static DOT4_MOE_SCRATCH: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<(usize, usize, usize, usize), Dot4MoeScratch>>,
    > = std::sync::OnceLock::new();

    let mut smap = DOT4_MOE_SCRATCH
        .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let ms = match smap.entry((ordinal, k, fused.hidden, fused.inter)) {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::hash_map::Entry::Vacant(e) => {
            use grim_tensor::CoreTensorOps;
            let u8_dt = grim_tensor::DType {
                arith: grim_tensor::ArithType::U8,
                storage: grim_tensor::dtype::Storage::Native,
            };
            let x_q81_bytes = (fused.hidden / 32) * 36;
            let act_q81_bytes = k * (fused.inter / 32) * 36;
            e.insert(Dot4MoeScratch {
                x_q81: dev.zeros(&Shape::new(vec![x_q81_bytes]), u8_dt.clone())?,
                gate_out: dev.zeros(&Shape::new(vec![k, fused.inter]), grim_tensor::DType::F32)?,
                up_out: dev.zeros(&Shape::new(vec![k, fused.inter]), grim_tensor::DType::F32)?,
                act_q81: dev.zeros(&Shape::new(vec![act_q81_bytes]), u8_dt)?,
                part_out: dev.zeros(&Shape::new(vec![k, fused.hidden]), grim_tensor::DType::F32)?,
                out_buf: std::sync::Arc::from(
                    dev.zeros(&Shape::new(vec![1, fused.hidden]), grim_tensor::DType::F32)?,
                ),
            })
        }
    };

    let x_q81_row_bytes = (fused.hidden / 32) * 36;
    if let Some(q) = x_q81_in {
        if q.bytes() < x_q81_row_bytes {
            return Err(grim_core::error::Error::Backend(format!(
                "fused_kq_native: fused q81 buffer {} < {x_q81_row_bytes} bytes",
                q.bytes()
            )));
        }
    }
    let x_q81_r = x_q81_in.unwrap_or_else(|| {
        ms.x_q81.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().unwrap()
    });
    let gate_r = ms.gate_out.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().unwrap();
    let up_r = ms.up_out.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().unwrap();
    let act_q81_r = ms.act_q81.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().unwrap();
    let part_r = ms.part_out.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().unwrap();

    let g_ptrs = fused.gate_ptrs.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("fused_kq_native: gate_ptrs not RocmStorage".into()))?;
    let u_ptrs = fused.up_ptrs.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("fused_kq_native: up_ptrs not RocmStorage".into()))?;
    let d_ptrs = fused.down_ptrs.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("fused_kq_native: down_ptrs not RocmStorage".into()))?;

    let out_shape = Shape::new(vec![1, fused.hidden]);
    let out_rocm = ms.out_buf.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("fused_kq_native: out not RocmStorage".into()))?;

    // WhiteCrow per-pair arm (GRIM_MOE_WHITECROW_QWEN4=1): the same device
    // routing, u4-group128 expert blobs decoded in-register. Falls through to
    // the grouped dot4 path when the arm is off or refused.
    if try_qwen4_whitecrow(
        &dev,
        fused,
        x_rocm,
        tok_rocm,
        exp_rocm,
        w_rocm,
        k,
        out_rocm,
        routed_scaling_factor,
    )? {
        return Ok(Tensor::new(
            std::sync::Arc::clone(&ms.out_buf),
            out_shape,
            grim_tensor::DType::F32,
            grim_tensor::dtype::QuantProvenance::default(),
            x.device().clone(),
        ));
    }

    // Corvid arms (WhiteRaven / ForestRaven): decode-shaped grouped forms that
    // write UNWEIGHTED pair rows into `part_r`; the fixed-order reduce below
    // finishes them exactly like the grouped dot4 path.
    let corvid_ran = try_qwen4_whiteraven(
        &dev,
        fused,
        x_rocm,
        tok_rocm,
        exp_rocm,
        w_rocm,
        k,
        part_r,
    )? || try_qwen4_forest_raven(
        &dev,
        fused,
        x_rocm,
        tok_rocm,
        exp_rocm,
        w_rocm,
        k,
        part_r,
    )? || try_qwen4_grey_rook(
        &dev,
        fused,
        x_rocm,
        tok_rocm,
        exp_rocm,
        w_rocm,
        k,
        part_r,
    )?;
    if !corvid_ran {
        if x_q81_in.is_none() {
            dev.launch_quantize_q8_1(x_rocm, x_q81_r, 1, fused.hidden)?;
        }
        let ghost_fmt = qwen4_ghost_raven_fmt(fused);
        if ghost_fmt.is_some() || qwen4_ghost_crow_pair_enabled() {
            launch_qwen4_gate_up(
                &dev,
                g_fmt,
                ghost_fmt,
                x_q81_r,
                g_ptrs,
                u_ptrs,
                exp_rocm,
                gate_r,
                up_r,
                1,
                k,
                fused.inter,
                fused.hidden,
                true,
            )?;
        } else if g_fmt == 0 {
            dev.launch_dot4_moe_gate_up_grouped(g_fmt, x_q81_r, g_ptrs, u_ptrs, exp_rocm, gate_r, up_r, k, fused.inter, fused.hidden)?;
        } else {
            dev.launch_dot4_moe_grouped(g_fmt, x_q81_r, g_ptrs, exp_rocm, gate_r, k, fused.inter, fused.hidden, true)?;
            dev.launch_dot4_moe_grouped(g_fmt, x_q81_r, u_ptrs, exp_rocm, up_r, k, fused.inter, fused.hidden, true)?;
        }

        let use_fused_silu_q81 = !matches!(
            std::env::var("GRIM_QWEN4_FUSED_GATE_UP").as_deref(),
            Ok("0" | "false" | "off")
        );
        if use_fused_silu_q81 {
            dev.launch_silu_mul_quantize_q8_1(gate_r, up_r, act_q81_r, k, fused.inter)?;
        } else {
            let act_shape = Shape::new(vec![k, fused.inter]);
            let (act_st, _h) = grim_tensor::CoreTensorOps::silu_mul(dev.as_ref(), gate_r, up_r, &act_shape)?;
            let act_r = act_st.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| grim_core::error::Error::Backend("fused_kq_native: act not RocmStorage".into()))?;
            dev.launch_quantize_q8_1(act_r, act_q81_r, k, fused.inter)?;
        }
        launch_qwen4_grouped_projection(
            &dev,
            d_fmt,
            ghost_fmt,
            act_q81_r,
            d_ptrs,
            exp_rocm,
            part_r,
            1,
            k,
            fused.hidden,
            fused.inter,
            false,
        )?;
    }

    let reduce_scale = if norm_topk { routed_scaling_factor } else { -routed_scaling_factor };
    dev.launch_dot4_moe_rows_reduce_w(part_r, w_rocm, out_rocm, fused.hidden, k, reduce_scale)?;
    Ok(Tensor::new(
        std::sync::Arc::clone(&ms.out_buf),
        out_shape,
        grim_tensor::DType::F32,
        grim_tensor::dtype::QuantProvenance::default(),
        x.device().clone(),
    ))
}

/// Multi-row (`rows >= 1`) zero-D2H grouped `dot4` MoE dispatch on ROCm (prefill + `M >= 2` MTP verify).
/// For `rows == 1`, delegates directly to `route_and_dispatch_fused_kq_native`.
#[allow(clippy::too_many_arguments)]
pub fn route_and_dispatch_fused_kq_multi_row(
    x: &Tensor,
    router_logits: &Tensor,
    fused: &Qwen38FusedKqBank,
    num_experts: usize,
    k: usize,
    routed_scaling_factor: f32,
    norm_topk: bool,
) -> Result<Tensor> {
    route_and_dispatch_fused_kq_multi_row_with_q81(
        x,
        router_logits,
        fused,
        num_experts,
        k,
        routed_scaling_factor,
        norm_topk,
        None,
    )
}

/// Variant of [`route_and_dispatch_fused_kq_multi_row`] accepting pre-quantized
/// Q8_1 bytes of `x` from the fused RMSNorm+Q8_1 pass, skipping
/// `launch_quantize_q8_1` on the normed activation.
#[allow(clippy::too_many_arguments)]
pub fn route_and_dispatch_fused_kq_multi_row_with_q81(
    x: &Tensor,
    router_logits: &Tensor,
    fused: &Qwen38FusedKqBank,
    num_experts: usize,
    k: usize,
    routed_scaling_factor: f32,
    norm_topk: bool,
    x_q81_in: Option<&grim_backend_rocm::RocmStorage>,
) -> Result<Tensor> {
    let rows = x.shape().elem_count() / fused.hidden.max(1);
    if rows <= 1 {
        return route_and_dispatch_fused_kq_native_with_q81(
            x,
            router_logits,
            fused,
            num_experts,
            k,
            routed_scaling_factor,
            norm_topk,
            x_q81_in,
        );
    }
    let ordinal = fused.ordinal;
    let dev = grim_backend_rocm::RocmDevice::shared(ordinal);
    let x_r = x.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("fused_kq_multi_row: x not RocmStorage".into()))?;
    let rl_r = router_logits.storage().as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("fused_kq_multi_row: router_logits not RocmStorage".into()))?;
    let out_shape = Shape::new(vec![rows, fused.hidden]);
    let out_st = dev.alloc_f32_uninit(&out_shape)?;
    let g_fmt = fused.gate_fmt();
    let d_fmt = fused.down_fmt();
    let g_ptrs = fused.gate_ptrs.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("fused_kq_multi_row: gate_ptrs not RocmStorage".into()))?;
    let u_ptrs = fused.up_ptrs.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("fused_kq_multi_row: up_ptrs not RocmStorage".into()))?;
    let d_ptrs = fused.down_ptrs.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("fused_kq_multi_row: down_ptrs not RocmStorage".into()))?;

    // Static scratch buffers keyed by (ordinal, rows, k, hidden, inter) for rows <= 8
    // so M=2..8 HIP graph capture holds permanent device pointers. Prefill (rows > 8)
    // allocates transient buffers so large prefill scratch is freed immediately.
    struct MultiRowMoeScratch {
        all_tok: grim_backend_rocm::RocmStorage,
        all_exp: grim_backend_rocm::RocmStorage,
        all_w: grim_backend_rocm::RocmStorage,
        all_x_q81: grim_backend_rocm::RocmStorage,
        gate_r: grim_backend_rocm::RocmStorage,
        up_r: grim_backend_rocm::RocmStorage,
        act_q81_r: grim_backend_rocm::RocmStorage,
        part_r: grim_backend_rocm::RocmStorage,
    }
    let total_slots = rows * k;
    let x_q81_row_bytes = (fused.hidden / 32) * 36;
    let alloc_scratch = || -> Result<MultiRowMoeScratch> {
        Ok(MultiRowMoeScratch {
            all_tok: dev.alloc_f32_uninit(&Shape::new(vec![total_slots]))?,
            all_exp: dev.alloc_f32_uninit(&Shape::new(vec![total_slots]))?,
            all_w: dev.alloc_f32_uninit(&Shape::new(vec![total_slots]))?,
            all_x_q81: if x_q81_in.is_none() {
                dev.alloc_u8_uninit(rows * x_q81_row_bytes)?
            } else {
                // The caller supplies fused Q8_1 input bytes; keep a 1-byte placeholder
                // so the scratch struct still owns a valid device handle.
                dev.alloc_u8_uninit(1)?
            },
            gate_r: dev.alloc_f32_uninit(&Shape::new(vec![total_slots, fused.inter]))?,
            up_r: dev.alloc_f32_uninit(&Shape::new(vec![total_slots, fused.inter]))?,
            act_q81_r: dev.alloc_u8_uninit(total_slots * (fused.inter / 32) * 36)?,
            part_r: dev.alloc_f32_uninit(&Shape::new(vec![total_slots, fused.hidden]))?,
        })
    };
    if let Some(q) = x_q81_in {
        if q.bytes() < rows * x_q81_row_bytes {
            return Err(grim_core::error::Error::Backend(format!(
                "fused_kq_multi_row: fused q81 buffer {} < {} bytes",
                q.bytes(),
                rows * x_q81_row_bytes
            )));
        }
    }
    let reduce_scale = if norm_topk { routed_scaling_factor } else { -routed_scaling_factor };
    let run_batched = |sc: &MultiRowMoeScratch| -> Result<()> {
        let x_q81_r = x_q81_in.unwrap_or(&sc.all_x_q81);
        dev.moe_route_topk_on_device(
            rl_r,
            None,
            &sc.all_tok,
            &sc.all_exp,
            &sc.all_w,
            rows,
            num_experts,
            k,
            0,
            norm_topk,
        )?;
        // WhiteCrow per-pair arm (GRIM_MOE_WHITECROW_QWEN4=1): same device
        // routing, u4-group128 expert blobs decoded in-register. Falls
        // through to the grouped dot4 path when the arm is off or refused.
        if try_qwen4_whitecrow(
            &dev,
            fused,
            x_r,
            &sc.all_tok,
            &sc.all_exp,
            &sc.all_w,
            total_slots,
            &out_st,
            routed_scaling_factor,
        )? {
            return Ok(());
        }
        // Corvid arms (WhiteRaven / ForestRaven): UNWEIGHTED pair rows into
        // `sc.part_r`; the fixed-order batched reduce below finishes them.
        let corvid_ran = try_qwen4_whiteraven(
            &dev,
            fused,
            x_r,
            &sc.all_tok,
            &sc.all_exp,
            &sc.all_w,
            total_slots,
            &sc.part_r,
        )? || try_qwen4_forest_raven(
            &dev,
            fused,
            x_r,
            &sc.all_tok,
            &sc.all_exp,
            &sc.all_w,
            total_slots,
            &sc.part_r,
        )? || try_qwen4_grey_rook(
            &dev,
            fused,
            x_r,
            &sc.all_tok,
            &sc.all_exp,
            &sc.all_w,
            total_slots,
            &sc.part_r,
        )?;
        if !corvid_ran {
            if x_q81_in.is_none() {
                dev.launch_quantize_q8_1(x_r, &sc.all_x_q81, rows, fused.hidden)?;
            }
            let ghost_fmt = qwen4_ghost_raven_fmt(fused);
            if ghost_fmt.is_some() || qwen4_ghost_crow_pair_enabled() {
                launch_qwen4_gate_up(
                    &dev,
                    g_fmt,
                    ghost_fmt,
                    x_q81_r,
                    g_ptrs,
                    u_ptrs,
                    &sc.all_exp,
                    &sc.gate_r,
                    &sc.up_r,
                    rows,
                    k,
                    fused.inter,
                    fused.hidden,
                    true,
                )?;
            } else if g_fmt == 0 {
                dev.launch_dot4_moe_gate_up_grouped_batched(
                    g_fmt,
                    x_q81_r,
                    g_ptrs,
                    u_ptrs,
                    &sc.all_exp,
                    &sc.gate_r,
                    &sc.up_r,
                    rows,
                    k,
                    fused.inter,
                    fused.hidden,
                )?;
            } else {
                dev.launch_dot4_moe_grouped_batched(
                    g_fmt,
                    x_q81_r,
                    g_ptrs,
                    &sc.all_exp,
                    &sc.gate_r,
                    rows,
                    k,
                    fused.inter,
                    fused.hidden,
                    true,
                )?;
                dev.launch_dot4_moe_grouped_batched(
                    g_fmt,
                    x_q81_r,
                    u_ptrs,
                    &sc.all_exp,
                    &sc.up_r,
                    rows,
                    k,
                    fused.inter,
                    fused.hidden,
                    true,
                )?;
            }
            dev.launch_silu_mul_quantize_q8_1(&sc.gate_r, &sc.up_r, &sc.act_q81_r, total_slots, fused.inter)?;
            launch_qwen4_grouped_projection(
                &dev,
                d_fmt,
                ghost_fmt,
                &sc.act_q81_r,
                d_ptrs,
                &sc.all_exp,
                &sc.part_r,
                rows,
                k,
                fused.hidden,
                fused.inter,
                false,
            )?;
        }
        dev.launch_dot4_moe_rows_reduce_w_batched(
            &sc.part_r,
            &sc.all_w,
            &out_st,
            rows,
            fused.hidden,
            k,
            reduce_scale,
        )?;
        Ok(())
    };

    if rows <= 8 {
        static MULTI_MOE_SCRATCH: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashMap<(usize, usize, usize, usize, usize), MultiRowMoeScratch>>,
        > = std::sync::OnceLock::new();
        let mut smap = MULTI_MOE_SCRATCH
            .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let sc = match smap.entry((ordinal, rows, k, fused.hidden, fused.inter)) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert(alloc_scratch()?),
        };
        run_batched(sc)?;
    } else {
        let sc = alloc_scratch()?;
        run_batched(&sc)?;
    }
    Ok(Tensor::new(
        std::sync::Arc::new(out_st),
        out_shape,
        grim_tensor::DType::F32,
        grim_tensor::dtype::QuantProvenance::default(),
        x.device().clone(),
    ))
}
