//! Verify dispatch seam: choose the verification arm for a drafted block.

use grim_core::error::{Error, Result};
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
/// Task 0: always `Existing` (pre-seam behavior). Lane C routes deterministic
/// (point-mass) drafters on the non-greedy path to `PointMass`.
pub fn verify_dispatch(block: &DraftBlock, greedy: bool) -> VerifyRoute {
    let _ = (block, greedy);
    VerifyRoute::Existing
}

/// Point-mass verify body (Lane C fills in).
///
/// `target_logits` is row-major `[rows, vocab]`; row `target_row_offset + i`
/// scores draft position `i`, and row `target_row_offset + verify_len` is the
/// bonus row. Task 0 body refuses: the route never selects it yet.
pub fn point_mass_path(
    target_logits: &Tensor,
    target_row_offset: usize,
    vocab_size: usize,
    draft_tokens: &[u32],
    verify_len: usize,
    uniforms: &[f32],
) -> Result<VerificationOutcome> {
    let _ = (
        target_logits,
        target_row_offset,
        vocab_size,
        draft_tokens,
        verify_len,
        uniforms,
    );
    Err(Error::Unimplemented(
        "point-mass verification not implemented yet (Lane C)".into(),
    ))
}
