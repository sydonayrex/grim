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

/// `GRIM_SPEC_GREEDY_DEVICE` opt-in. Default OFF: unset (or `0`/`false`/`off`)
/// keeps the wrapper's host accept loop, one-line rollback.
pub fn device_greedy_enabled() -> bool {
    matches!(
        std::env::var("GRIM_SPEC_GREEDY_DEVICE").as_deref(),
        Ok("1") | Ok("true") | Ok("on")
    )
}
