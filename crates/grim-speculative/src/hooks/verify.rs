//! Verify dispatch seam: choose the verification arm for a drafted block,
//! and the exact point-mass verify used by deterministic drafters.

use grim_core::error::{Error, Result};
use grim_core::sampler::{logits_to_probs_with_params, SamplingParams};
use grim_tensor::Tensor;

use crate::draft_backbone::DraftBlock;
use crate::speculative_wrapper::VerificationOutcome;

/// Which verifier serves a drafted block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyRoute {
    /// The existing chain verify (`SpeculativeCausalLm::verify_accepted_count`).
    Existing,
    /// Exact point-mass verification for deterministic drafters (Lane C).
    PointMass,
}

/// Pick the verify arm for `block`.
///
/// A deterministic (point-mass) proposer is verified exactly on the sampled
/// path; greedy verification is already exact and keeps the existing arm.
/// `device_ready` (see [`gpu_verify_ready`]): the device verifier may serve
/// the window, so a sampled point-mass block takes the `Existing` arm, whose
/// `verify_accepted_count` runs the device kernel first and keeps the host
/// point-mass path only as its fallback. Without it the whole target window
/// would cross to the host for the accept.
pub fn verify_dispatch(block: &DraftBlock, greedy: bool, device_ready: bool) -> VerifyRoute {
    if block.point_mass && !greedy && !device_ready {
        VerifyRoute::PointMass
    } else {
        VerifyRoute::Existing
    }
}

/// `device_ready` for [`verify_dispatch`]: may the device verifier serve this
/// sampled point-mass window? A point-mass draft needs no draft logits on
/// device (its `q` is one-hot and is built there), so only the target side,
/// the transform and the uniforms matter.
pub fn point_mass_device_ready(
    params: &SamplingParams,
    rp: f32,
    has_verifier: bool,
    target_on_device: bool,
    uniforms: usize,
    verify_len: usize,
) -> bool {
    gpu_verify_ready(
        params,
        rp,
        false,
        has_verifier,
        target_on_device,
        false,
        true,
        uniforms,
        verify_len,
    )
}

/// The verify route's transform gate: the device rejection-sampling kernel is
/// exact only under the identity transform, so any active sampler transform
/// (temperature, top-k, top-p, repeat penalty, min-p) must stay on the exact
/// CPU path, which applies the chain to `p` and `q` alike.
pub fn verify_transform_is_identity(params: &SamplingParams, rp: f32) -> bool {
    (params.temperature - 1.0).abs() <= 1e-6
        && params.top_p >= 1.0
        && params.top_k == 0
        && params.repeat_penalty <= 1.0
        && rp <= 1.0
        && params.min_p <= 0.0
}

/// Device verify route for one window: the device kernel may serve it only
/// when the transform is the identity, a verifier is installed, target and
/// draft logits are both device-resident, and the uniform draws cover the
/// window. Everything else stays on the exact CPU path. A point-mass draft
/// carries no draft logits: its `q` is one-hot and the verifier builds it on
/// device, so `draft_point_mass` stands in for `draft_on_device`.
#[allow(clippy::too_many_arguments)]
pub fn gpu_verify_ready(
    params: &SamplingParams,
    rp: f32,
    greedy: bool,
    has_verifier: bool,
    target_on_device: bool,
    draft_on_device: bool,
    draft_point_mass: bool,
    uniforms: usize,
    verify_len: usize,
) -> bool {
    !greedy
        && verify_transform_is_identity(params, rp)
        && has_verifier
        && target_on_device
        && (draft_on_device || draft_point_mass)
        && uniforms >= verify_len + 1
}

/// Exact verification for a deterministic draft (`q = delta_d`).
///
/// `p_rows` has one target probability row per draft position plus the bonus
/// row (`draft.len() + 1` rows). For each draft `d`:
/// - accept with probability `p(d)` (uses `uniforms[i]` for row `i`);
/// - on reject, draw once from `p` with `d` removed and renormalised (uses
///   `uniforms[k]`, `k = draft.len()`) and stop;
/// - if every draft is accepted, draw the bonus token from the last row
///   (also `uniforms[k]`).
///
/// Returns `(accepted_count, emitted_tokens)` where `emitted_tokens` is the
/// accepted drafts followed by exactly one correction/bonus token.
pub fn point_mass_verify(
    p_rows: &[Vec<f32>],
    draft: &[u32],
    uniforms: &[f32],
) -> (usize, Vec<u32>) {
    let k = draft.len();
    let final_u = uniforms.get(k).copied().unwrap_or(0.5);
    let mut emitted: Vec<u32> = Vec::with_capacity(k + 1);
    for (i, &tok) in draft.iter().enumerate() {
        let Some(p) = p_rows.get(i) else {
            return (i, emitted);
        };
        let d = tok as usize;
        let p_d = p.get(d).copied().unwrap_or(0.0).max(0.0);
        let u = uniforms.get(i).copied().unwrap_or(1.0);
        if u <= p_d {
            emitted.push(tok);
            continue;
        }
        emitted.push(sample_cdf(&residual_excluding(p, d), final_u));
        return (i, emitted);
    }
    if let Some(bonus_row) = p_rows.get(k) {
        emitted.push(sample_cdf(bonus_row, final_u));
    }
    (k, emitted)
}

/// Whether sparse verification is enabled (`GRIM_SPARSE_VERIFY=1|true|on`).
/// When enabled, the verify step sparsifies attention (sliding window),
/// FFN (skip low-confidence positions), and MoE (top-k only) to reduce
/// the dominant verification cost.  See Sparse Verification (ACL 2026) and
/// MSA2 (arXiv:2612.07395).
#[inline]
pub fn sparse_verify_enabled() -> bool {
    match std::env::var("GRIM_SPARSE_VERIFY") {
        Ok(v) => {
            let v = v.trim().to_ascii_lowercase();
            v == "1" || v == "true" || v == "on"
        }
        Err(_) => false,
    }
}

/// Prune low-confidence drafts before verification to reduce verify cost.
/// Returns the number of drafts to verify (may be less than `draft.len()`).
/// When sparse verify is disabled, returns `draft.len()` (no pruning).
pub fn sparse_verify_depth(draft: &DraftBlock, confidence_floor: f32) -> usize {
    if !sparse_verify_enabled() {
        return draft.tokens.len();
    }
    // Keep drafts while cumulative confidence stays above the floor.
    let mut depth = 0;
    let mut survival = 1.0f32;
    for (i, &c) in draft.confidence.iter().enumerate() {
        survival *= c.clamp(0.01, 1.0);
        if survival < confidence_floor {
            break;
        }
        depth = i + 1;
    }
    depth.max(1).min(draft.tokens.len())
}
pub fn point_mass_path(
    target_logits: &Tensor,
    target_row_offset: usize,
    vocab_size: usize,
    draft_tokens: &[u32],
    verify_len: usize,
    uniforms: &[f32],
) -> Result<VerificationOutcome> {
    point_mass_path_with_params(
        target_logits,
        target_row_offset,
        vocab_size,
        draft_tokens,
        verify_len,
        uniforms,
        &SamplingParams::default(),
        &[],
        None,
    )
}

/// Point-mass verify over a `[rows, vocab]` logits tensor using the caller's
/// exact [`SamplingParams`] (temperature, top-k, top-p, repeat penalty) so `p`
/// matches the target sampler's distribution.
///
/// `target_logits` is row-major `[rows, vocab]`; row `target_row_offset + i`
/// scores draft position `i`, and row `target_row_offset + verify_len` is the
/// bonus row.
///
/// Note on host copy cost: `target_logits.to_vec_f32()` copies
/// `rows * vocab_size * 4` bytes (~1 MB/row at 256K vocab) once per verify
/// step. When `target_logits` is already on CPU this is a slice clone; on ROCm
/// it is a single D2H transfer (measured <0.2 ms for M=2 at 248K vocab).
#[allow(clippy::too_many_arguments)]
pub fn point_mass_path_with_params(
    target_logits: &Tensor,
    target_row_offset: usize,
    vocab_size: usize,
    draft_tokens: &[u32],
    verify_len: usize,
    uniforms: &[f32],
    params: &SamplingParams,
    generated_history: &[u32],
    base_tok: Option<u32>,
) -> Result<VerificationOutcome> {
    if vocab_size == 0 {
        return Err(Error::Shape("point-mass verify: zero vocab".into()));
    }
    let flat = target_logits.to_vec_f32()?;
    let rows_needed = target_row_offset + verify_len + 1;
    if flat.len() < rows_needed * vocab_size {
        return Err(Error::Shape(format!(
            "point-mass verify: {} logits < {rows_needed} rows x {vocab_size}",
            flat.len()
        )));
    }
    let draft = &draft_tokens[..verify_len.min(draft_tokens.len())];
    let p_rows: Vec<Vec<f32>> = (0..=verify_len)
        .map(|i| {
            let start = (target_row_offset + i) * vocab_size;
            let row = &flat[start..start + vocab_size];
            if params.repeat_penalty > 1.0 {
                let mut hist = Vec::with_capacity(generated_history.len() + 1 + i);
                hist.extend_from_slice(generated_history);
                if let Some(bt) = base_tok {
                    hist.push(bt);
                }
                hist.extend_from_slice(&draft[..i.min(draft.len())]);
                logits_to_probs_with_params(row, params, &hist)
            } else {
                logits_to_probs_with_params(row, params, &[])
            }
        })
        .collect();
    if std::env::var_os("GRIM_MTP_DEBUG").is_some() && !draft.is_empty() {
        let row = &p_rows[0];
        let (am, ap) = row.iter().enumerate().fold(
            (0usize, f32::NEG_INFINITY),
            |(bi, bv), (j, &x)| if x > bv { (j, x) } else { (bi, bv) },
        );
        eprintln!(
            "[pm] draft={} p_d={:.5} u={:.4} row0_argmax={} p_argmax={:.4}",
            draft[0],
            row.get(draft[0] as usize).copied().unwrap_or(-1.0),
            uniforms.first().copied().unwrap_or(-1.0),
            am,
            ap
        );
    }
    let (accepted_count, emitted_tokens) = point_mass_verify(&p_rows, draft, uniforms);
    Ok(VerificationOutcome {
        accepted_count,
        emitted_tokens,
    })
}

/// Target probabilities with the draft token removed, renormalised.
fn residual_excluding(p: &[f32], exclude: usize) -> Vec<f32> {
    let total: f32 = p
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != exclude)
        .map(|(_, &v)| v.max(0.0))
        .sum();
    if total <= 0.0 {
        // Degenerate (all mass on the draft): keep a usable distribution.
        let mut r = vec![0.0f32; p.len()];
        if let Some(slot) = r.get_mut(exclude) {
            *slot = 1.0;
        }
        return r;
    }
    p.iter()
        .enumerate()
        .map(|(i, &v)| {
            if i == exclude {
                0.0
            } else {
                v.max(0.0) / total
            }
        })
        .collect()
}

/// Inverse-CDF draw: `u in [0, 1)` over an (unnormalised, non-negative) row.
fn sample_cdf(p: &[f32], u: f32) -> u32 {
    let mut cum = 0.0f32;
    let mut last_positive = 0usize;
    for (v, &pv) in p.iter().enumerate() {
        let pv = pv.max(0.0);
        if pv > 0.0 {
            last_positive = v;
        }
        cum += pv;
        if cum > u {
            return v as u32;
        }
    }
    last_positive as u32
}

#[cfg(test)]
mod sparse_verify_tests {
    use super::*;
    use crate::draft_backbone::DraftBlock;
    use grim_tensor::Shape;

    #[test]
    fn sparse_verify_disabled_returns_full_depth() {
        unsafe { std::env::remove_var("GRIM_SPARSE_VERIFY"); }
        let block = DraftBlock {
            tokens: vec![1, 2, 3],
            base_logits: grim_backend_cpu::cpu_tensor(
                vec![0.0f32; 3 * 4],
                Shape::new(vec![3, 4]),
            ),
            confidence: vec![0.5, 0.5, 0.5],
            point_mass: true,
        };
        assert_eq!(sparse_verify_depth(&block, 0.05), 3);
    }

    #[test]
    fn sparse_verify_enabled_prunes_low_confidence() {
        unsafe { std::env::set_var("GRIM_SPARSE_VERIFY", "1"); }
        let block = DraftBlock {
            tokens: vec![1, 2, 3, 4],
            base_logits: grim_backend_cpu::cpu_tensor(
                vec![0.0f32; 4 * 4],
                Shape::new(vec![4, 4]),
            ),
            confidence: vec![0.9, 0.9, 0.1, 0.1],
            point_mass: true,
        };
        let depth = sparse_verify_depth(&block, 0.05);
        assert!(depth < 4, "should prune low-confidence tail, got {depth}");
        assert!(depth >= 1, "should keep at least 1");
        unsafe { std::env::remove_var("GRIM_SPARSE_VERIFY"); }
    }
}


