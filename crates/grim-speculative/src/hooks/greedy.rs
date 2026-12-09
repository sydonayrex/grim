//! Device-resident greedy accept seam (Lane E).

use grim_core::error::Result;
use grim_tensor::Tensor;

use crate::speculative_wrapper::VerificationOutcome;

/// Backend-agnostic device greedy verifier.
///
/// `None` on the wrapper keeps the existing host accept path; Lane E provides
/// the ROCm kernel-backed implementation and wires it in the engine.
pub trait GreedyVerifier: Send + Sync {
    fn verify(
        &self,
        target_logits: &Tensor,
        target_row_offset: usize,
        vocab: usize,
        draft: &[u32],
    ) -> Result<VerificationOutcome>;
}
