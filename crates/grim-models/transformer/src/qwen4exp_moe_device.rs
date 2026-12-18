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

/// Maps `KQuantScheme` to `launch_dot4_moe_grouped`'s format id (0 = IQ3_S, 2 = IQ3_XXS).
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
        })
    }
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

    let x_q81_r = ms.x_q81.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().unwrap();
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

    dev.launch_quantize_q8_1(x_rocm, x_q81_r, 1, fused.hidden)?;
    if g_fmt == 0 {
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
    dev.launch_dot4_moe_grouped(d_fmt, act_q81_r, d_ptrs, exp_rocm, part_r, k, fused.hidden, fused.inter, false)?;

    let out_shape = Shape::new(vec![1, fused.hidden]);
    let out_rocm = ms.out_buf.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("fused_kq_native: out not RocmStorage".into()))?;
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
pub fn route_and_dispatch_fused_kq_multi_row(
    x: &Tensor,
    router_logits: &Tensor,
    fused: &Qwen38FusedKqBank,
    num_experts: usize,
    k: usize,
    routed_scaling_factor: f32,
    norm_topk: bool,
) -> Result<Tensor> {
    let rows = x.shape().elem_count() / fused.hidden.max(1);
    if rows <= 1 {
        return route_and_dispatch_fused_kq_native(
            x,
            router_logits,
            fused,
            num_experts,
            k,
            routed_scaling_factor,
            norm_topk,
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
            all_x_q81: dev.alloc_u8_uninit(rows * x_q81_row_bytes)?,
            gate_r: dev.alloc_f32_uninit(&Shape::new(vec![total_slots, fused.inter]))?,
            up_r: dev.alloc_f32_uninit(&Shape::new(vec![total_slots, fused.inter]))?,
            act_q81_r: dev.alloc_u8_uninit(total_slots * (fused.inter / 32) * 36)?,
            part_r: dev.alloc_f32_uninit(&Shape::new(vec![total_slots, fused.hidden]))?,
        })
    };
    let reduce_scale = if norm_topk { routed_scaling_factor } else { -routed_scaling_factor };
    let run_batched = |sc: &MultiRowMoeScratch| -> Result<()> {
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
        dev.launch_quantize_q8_1(x_r, &sc.all_x_q81, rows, fused.hidden)?;
        if g_fmt == 0 {
            dev.launch_dot4_moe_gate_up_grouped_batched(
                g_fmt,
                &sc.all_x_q81,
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
                &sc.all_x_q81,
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
                &sc.all_x_q81,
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
        dev.launch_dot4_moe_grouped_batched(
            d_fmt,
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
