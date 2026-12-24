//! Pure-function dual-GPU asymmetric layer split planner (Card S2).
//!
//! Optimizes single-stream decode step time first, prefill time second, for
//! mixed RDNA4 pairs (e.g. gfx1201 64 CU + gfx1200 32 CU, 16 GB each):
//! - Sequential decode step time = `stage_time(gpu0) + stage_time(gpu1) + transfer_ms`.
//! - Places as many layers as fit on the faster card (`gpu0`) first (within its
//!   free VRAM after reserving fixed workspace, per-layer KV, prefill scratch,
//!   and safety headroom); remainder go to `gpu1`.
//! - Output head (`lm_head`), draft head, and MTP block are always co-located on
//!   the card holding the last layers so restricted-vocab draft head stays on
//!   one device with zero silent cross-device fallback.
//! - Shared prefill chunk and wide-verify row caps take the `min` of both cards.

/// Measured profile and memory capacity for one GPU.
#[derive(Debug, Clone, PartialEq)]
pub struct CardProfile {
    pub ordinal: usize,
    pub arch: String,
    pub cu_count: u32,
    pub dram_bw_gbps: f64,
    pub prefill_tflops: f64,
    /// Total usable VRAM minus desktop/driver reserve (bytes).
    pub usable_vram_bytes: u64,
    /// Fixed workspace unrelated to layer count (bytes).
    pub fixed_workspace_bytes: u64,
    /// Safety headroom retained free (bytes).
    pub headroom_bytes: u64,
    /// Card-derived prefill chunk cap (tokens).
    pub chunk_cap_tokens: usize,
    /// Card-derived wide-verify row cap.
    pub verify_row_cap: usize,
}

/// Model memory & compute parameters for placement planning.
#[derive(Debug, Clone, PartialEq)]
pub struct SplitModelSpec {
    pub total_layers: usize,
    pub per_layer_weight_bytes: u64,
    pub per_layer_kv_bytes: u64,
    pub prefill_scratch_bytes: u64,
    /// Output head (`lm_head`) + draft head + MTP block + MTP KV bytes.
    pub tail_head_and_mtp_bytes: u64,
    /// Active bytes per layer read per decode token (weights + KV slice).
    pub per_layer_decode_bytes: u64,
    /// Estimated FLOPs per layer per prefill token.
    pub per_layer_prefill_flops: f64,
    /// Single hidden-state transfer time between cards (ms).
    pub hop_transfer_ms: f64,
}

/// Resulting two-card placement plan.
#[derive(Debug, Clone, PartialEq)]
pub struct DualGpuSplitPlan {
    pub gpu0_layers: usize,
    pub gpu1_layers: usize,
    pub head_and_mtp_ordinal: usize,
    pub gpu0_used_bytes: u64,
    pub gpu1_used_bytes: u64,
    pub gpu0_free_bytes: u64,
    pub gpu1_free_bytes: u64,
    pub chunk_cap_tokens: usize,
    pub verify_row_cap: usize,
    pub est_decode_ms: f64,
    pub est_prefill_ms_per_tok: f64,
    /// True when the full model + head/MTP fits on `gpu0` alone (0 hops).
    pub single_card_fit: bool,
}

/// Compute the maximum number of layers that fit in `available` bytes.
fn max_layers_in_bytes(available: u64, per_layer_bytes: u64) -> usize {
    if per_layer_bytes == 0 {
        return 0;
    }
    (available / per_layer_bytes) as usize
}

/// Estimate single-stream decode latency (ms) and prefill latency (ms/tok) for
/// a `(n0, n1)` split where `head_on_gpu0 = (n1 == 0)`.
fn estimate_cost(
    gpu0: &CardProfile,
    gpu1: &CardProfile,
    spec: &SplitModelSpec,
    n0: usize,
    n1: usize,
) -> (f64, f64) {
    let bw0 = (gpu0.dram_bw_gbps.max(1.0)) * 1e9;
    let bw1 = (gpu1.dram_bw_gbps.max(1.0)) * 1e9;
    let t0_dec_ms = (n0 as f64 * spec.per_layer_decode_bytes as f64 / bw0) * 1e3;
    let t1_dec_ms = (n1 as f64 * spec.per_layer_decode_bytes as f64 / bw1) * 1e3;
    let hop = if n1 > 0 && n0 > 0 {
        spec.hop_transfer_ms
    } else {
        0.0
    };
    let dec_ms = t0_dec_ms + t1_dec_ms + hop;

    let tf0 = (gpu0.prefill_tflops.max(0.1)) * 1e12;
    let tf1 = (gpu1.prefill_tflops.max(0.1)) * 1e12;
    let t0_pf_ms = (n0 as f64 * spec.per_layer_prefill_flops / tf0) * 1e3;
    let t1_pf_ms = (n1 as f64 * spec.per_layer_prefill_flops / tf1) * 1e3;
    let pf_ms = t0_pf_ms + t1_pf_ms + hop;
    (dec_ms, pf_ms)
}

/// Plan a contiguous dual-GPU split, putting as many layers as fit on the
/// faster card (`gpu0` by measured decode bandwidth; tie-break by CU count),
/// optimizing single-stream decode time first and prefill second.
///
/// Returns `Err` if the model cannot fit even with both cards combined.
pub fn plan_dual_gpu_split(
    a: &CardProfile,
    b: &CardProfile,
    spec: &SplitModelSpec,
) -> Result<DualGpuSplitPlan, String> {
    if spec.total_layers == 0 {
        return Err("total_layers must be > 0".into());
    }
    let per_layer = spec
        .per_layer_weight_bytes
        .saturating_add(spec.per_layer_kv_bytes);
    if per_layer == 0 {
        return Err("per_layer bytes (weights + kv) must be > 0".into());
    }

    // Order so `fast` is the faster decode card.
    let (fast, slow) = if (a.dram_bw_gbps, a.cu_count) >= (b.dram_bw_gbps, b.cu_count) {
        (a, b)
    } else {
        (b, a)
    };

    let base_fast = fast
        .fixed_workspace_bytes
        .saturating_add(fast.headroom_bytes)
        .saturating_add(spec.prefill_scratch_bytes);
    let base_slow = slow
        .fixed_workspace_bytes
        .saturating_add(slow.headroom_bytes)
        .saturating_add(spec.prefill_scratch_bytes);

    let avail_fast = fast.usable_vram_bytes.saturating_sub(base_fast);
    let avail_slow = slow.usable_vram_bytes.saturating_sub(base_slow);

    // 1. Check single-card fit on `fast` (keeps head + MTP + all layers on one card, 0 hops).
    let single_need = (spec.total_layers as u64)
        .saturating_mul(per_layer)
        .saturating_add(spec.tail_head_and_mtp_bytes);
    if single_need <= avail_fast {
        let used0 = base_fast.saturating_add(single_need);
        let free0 = fast.usable_vram_bytes.saturating_sub(used0);
        let used1 = base_slow;
        let free1 = slow.usable_vram_bytes.saturating_sub(used1);
        let (est_decode_ms, est_prefill_ms_per_tok) =
            estimate_cost(fast, slow, spec, spec.total_layers, 0);
        return Ok(DualGpuSplitPlan {
            gpu0_layers: spec.total_layers,
            gpu1_layers: 0,
            head_and_mtp_ordinal: fast.ordinal,
            gpu0_used_bytes: used0,
            gpu1_used_bytes: used1,
            gpu0_free_bytes: free0,
            gpu1_free_bytes: free1,
            chunk_cap_tokens: fast.chunk_cap_tokens,
            verify_row_cap: fast.verify_row_cap,
            est_decode_ms,
            est_prefill_ms_per_tok,
            single_card_fit: true,
        });
    }

    // 2. Dual-GPU split: `tail_head_and_mtp_bytes` lives on `slow` (holds last layers).
    if spec.tail_head_and_mtp_bytes > avail_slow {
        return Err(format!(
            "tail head + MTP ({} B) exceeds slow card {} available VRAM ({} B)",
            spec.tail_head_and_mtp_bytes, slow.ordinal, avail_slow
        ));
    }
    let max_fast = max_layers_in_bytes(avail_fast, per_layer).min(spec.total_layers);
    let max_slow = max_layers_in_bytes(
        avail_slow.saturating_sub(spec.tail_head_and_mtp_bytes),
        per_layer,
    )
    .min(spec.total_layers);

    if max_fast + max_slow < spec.total_layers {
        return Err(format!(
            "model needs {} layers but pair fits at most {} ({} fast + {} slow)",
            spec.total_layers,
            max_fast + max_slow,
            max_fast,
            max_slow
        ));
    }

    // Enumerate feasible splits, pick minimum decode ms, tie-break minimum prefill ms.
    let min_fast = spec.total_layers.saturating_sub(max_slow);
    let mut best: Option<(f64, f64, usize)> = None;
    for n0 in min_fast..=max_fast {
        let n1 = spec.total_layers - n0;
        let (dec_ms, pf_ms) = estimate_cost(fast, slow, spec, n0, n1);
        let better = match best {
            None => true,
            Some((b_dec, b_pf, b_n0)) => {
                dec_ms < b_dec - 1e-9
                    || ((dec_ms - b_dec).abs() <= 1e-9 && pf_ms < b_pf - 1e-9)
                    || ((dec_ms - b_dec).abs() <= 1e-9
                        && (pf_ms - b_pf).abs() <= 1e-9
                        && n0 > b_n0)
            }
        };
        if better {
            best = Some((dec_ms, pf_ms, n0));
        }
    }

    let (est_decode_ms, est_prefill_ms_per_tok, n0) = best.ok_or("no feasible split")?;
    let n1 = spec.total_layers - n0;
    let used0 = base_fast.saturating_add((n0 as u64).saturating_mul(per_layer));
    let used1 = base_slow
        .saturating_add((n1 as u64).saturating_mul(per_layer))
        .saturating_add(spec.tail_head_and_mtp_bytes);

    Ok(DualGpuSplitPlan {
        gpu0_layers: n0,
        gpu1_layers: n1,
        head_and_mtp_ordinal: if n1 > 0 { slow.ordinal } else { fast.ordinal },
        gpu0_used_bytes: used0,
        gpu1_used_bytes: used1,
        gpu0_free_bytes: fast.usable_vram_bytes.saturating_sub(used0),
        gpu1_free_bytes: slow.usable_vram_bytes.saturating_sub(used1),
        chunk_cap_tokens: fast.chunk_cap_tokens.min(slow.chunk_cap_tokens),
        verify_row_cap: fast.verify_row_cap.min(slow.verify_row_cap),
        est_decode_ms,
        est_prefill_ms_per_tok,
        single_card_fit: n1 == 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rx9070xt() -> CardProfile {
        CardProfile {
            ordinal: 0,
            arch: "gfx1201".into(),
            cu_count: 64,
            dram_bw_gbps: 624.0,
            prefill_tflops: 122.0,
            usable_vram_bytes: 15 * (1 << 30),
            fixed_workspace_bytes: 512 * (1 << 20),
            headroom_bytes: 512 * (1 << 20),
            chunk_cap_tokens: 2048,
            verify_row_cap: 32,
        }
    }

    fn rx9060xt() -> CardProfile {
        CardProfile {
            ordinal: 1,
            arch: "gfx1200".into(),
            cu_count: 32,
            dram_bw_gbps: 314.0,
            prefill_tflops: 58.0,
            usable_vram_bytes: 16 * (1 << 30),
            fixed_workspace_bytes: 512 * (1 << 20),
            headroom_bytes: 512 * (1 << 20),
            chunk_cap_tokens: 1024,
            verify_row_cap: 16,
        }
    }

    fn gib(n: u64) -> u64 {
        n * (1 << 30)
    }

    #[test]
    fn single_card_fit_stays_on_faster_gpu_with_zero_hops() {
        let spec = SplitModelSpec {
            total_layers: 32,
            per_layer_weight_bytes: 256 * (1 << 20),
            per_layer_kv_bytes: 32 * (1 << 20),
            prefill_scratch_bytes: gib(1),
            tail_head_and_mtp_bytes: gib(1),
            per_layer_decode_bytes: 288 * (1 << 20),
            per_layer_prefill_flops: 1e10,
            hop_transfer_ms: 0.25,
        };
        let plan = plan_dual_gpu_split(&rx9060xt(), &rx9070xt(), &spec).unwrap();
        assert!(plan.single_card_fit);
        assert_eq!(plan.gpu0_layers, 32);
        assert_eq!(plan.gpu1_layers, 0);
        assert_eq!(plan.head_and_mtp_ordinal, 0);
    }

    #[test]
    fn dual_gpu_packs_faster_card_first_and_colocates_head_on_last_card() {
        let spec = SplitModelSpec {
            total_layers: 64,
            per_layer_weight_bytes: 256 * (1 << 20),
            per_layer_kv_bytes: 32 * (1 << 20),
            prefill_scratch_bytes: gib(1),
            tail_head_and_mtp_bytes: gib(1),
            per_layer_decode_bytes: 288 * (1 << 20),
            per_layer_prefill_flops: 1e10,
            hop_transfer_ms: 0.25,
        };
        let plan = plan_dual_gpu_split(&rx9070xt(), &rx9060xt(), &spec).unwrap();
        assert!(!plan.single_card_fit);
        assert_eq!(plan.gpu0_layers + plan.gpu1_layers, 64);
        assert!(
            plan.gpu0_layers > plan.gpu1_layers,
            "faster card must take more layers: {:?}",
            plan
        );
        // Output head + MTP co-located on card holding last layers (gpu1 = ordinal 1).
        assert_eq!(plan.head_and_mtp_ordinal, 1);
        // Caps take min across the pair.
        assert_eq!(plan.chunk_cap_tokens, 1024);
        assert_eq!(plan.verify_row_cap, 16);
    }

    #[test]
    fn refuses_model_larger_than_pair() {
        let spec = SplitModelSpec {
            total_layers: 120,
            per_layer_weight_bytes: 512 * (1 << 20),
            per_layer_kv_bytes: 0,
            prefill_scratch_bytes: gib(1),
            tail_head_and_mtp_bytes: gib(1),
            per_layer_decode_bytes: 512 * (1 << 20),
            per_layer_prefill_flops: 1e10,
            hop_transfer_ms: 0.25,
        };
        assert!(plan_dual_gpu_split(&rx9070xt(), &rx9060xt(), &spec).is_err());
    }
}
