//! `MtpDraftBackbone` - adapter bridging `NativeMtp` to `DraftBackbone`.
//!
//! The MTP head (`blk.<num_layers>`) implements `NativeMtp` (model-native
//! multi-token prediction), but the DSpark speculative path consumes
//! `DraftBackbone` (parallel drafter).  This adapter connects the two so the
//! real MTP head can be used as a DSpark drafter instead of `TinyDraftBackbone`.
//!
//! §5.3.1 / §5.3.2: the MTP head is a one-layer Qwen4 backbone (full
//! attention + MoE + LM head) that predicts `mtp_depth()` extra tokens per
//! forward.  Wrapping it as a `DraftBackbone` lets DSpark's markov/confidence/
//! width/scheduler stack operate on real MTP drafts.

use std::sync::Arc;

use grim_core::error::Result;
use grim_core::session::SessionT;
use grim_tensor::{Shape, Tensor};

use crate::draft_backbone::{DraftBackbone, DraftBlock};
use crate::native_mtp::NativeMtp;

/// Adapter exposing any `NativeMtp` provider as a `DraftBackbone`.
pub struct MtpDraftBackbone {
    inner: Arc<dyn NativeMtp>,
}

impl MtpDraftBackbone {
    /// Wrap a `NativeMtp` provider as a `DraftBackbone`.
    pub fn new(inner: Arc<dyn NativeMtp>) -> Self {
        Self { inner }
    }

    /// Access the underlying `NativeMtp` provider.
    pub fn inner(&self) -> &Arc<dyn NativeMtp> {
        &self.inner
    }
}

impl DraftBackbone for MtpDraftBackbone {
    fn draft_block(
        &self,
        session: &mut dyn SessionT,
        context: &Tensor,
        block_len: usize,
    ) -> Result<DraftBlock> {
        // Build positions from the context length.
        let n_tokens = context.shape().dims().first().copied().unwrap_or(1);
        let pos_vec: Vec<f32> = (0..n_tokens).map(|i| i as f32).collect();
        let positions = grim_backend_cpu::cpu_tensor(pos_vec, Shape::new(vec![n_tokens]));

        // Run the MTP head's predict_multi, which returns a DraftBlock with
        // tokens, base_logits, confidence, and point_mass.
        let block = self.inner.predict_multi(session, context, &positions)?;

        // Clamp to requested block_len (MTP may produce more or fewer).
        if block.tokens.len() > block_len {
            let mut trimmed = block;
            trimmed.tokens.truncate(block_len);
            trimmed.confidence.truncate(block_len);
            // base_logits may have more rows; leave as-is (DSpark handles it).
            return Ok(trimmed);
        }
        Ok(block)
    }

    fn estimated_footprint_bytes(&self) -> usize {
        // The MTP head is a one-layer Qwen4 backbone (full attention + MoE).
        // Estimate: hidden_size * hidden_size * 4 (weights) + vocab * hidden * 4 (lm_head).
        // Conservative: 0 (the model is already loaded; no additional footprint).
        0
    }

    fn update_weights(
        &self,
        _target_hidden_states: &[f32],
        _draft_tokens: &[u32],
        _accepted_mask: &[bool],
    ) -> Result<()> {
        // MTP head weights are part of the target model; no separate update.
        Ok(())
    }
}

impl From<Arc<dyn NativeMtp>> for MtpDraftBackbone {
    fn from(m: Arc<dyn NativeMtp>) -> Self {
        Self::new(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<MtpDraftBackbone>();
    }
}