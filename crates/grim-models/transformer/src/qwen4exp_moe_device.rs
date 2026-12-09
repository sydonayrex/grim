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
