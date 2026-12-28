//! Generic `NativeMtp` adapter for any model implementing `CausalLm + MtpDepthProvider`.

use std::sync::Arc;

use grim_core::error::Result;
use grim_core::model::CausalLm;
use grim_core::session::SessionT;
use grim_models_transformer::MtpDepthProvider;
use grim_tensor::{DType, Device, QuantProvenance, Shape, Tensor};

use crate::draft_backbone::DraftBlock;
use crate::m2_graph_provider::M2GraphProvider;
use crate::native_mtp::NativeMtp;

/// Model-agnostic adapter exposing any `CausalLm + MtpDepthProvider`
/// (e.g. `Qwen38FlashNextMtp`, `LlamaMtp`, or future HC-MTP models) through `NativeMtp`.
pub struct MtpProviderAdapter<M: CausalLm + MtpDepthProvider + 'static> {
    inner: Arc<M>,
}

impl<M: CausalLm + MtpDepthProvider + 'static> MtpProviderAdapter<M> {
    pub fn new(inner: Arc<M>) -> Self {
        Self { inner }
    }

    pub fn inner(&self) -> &Arc<M> {
        &self.inner
    }

    /// Qwen4 MTP providers implement the fixed-shape M=2/M=3 verify graph;
    /// every other model keeps the default eager verify path.
    fn qwen4_provider(
        &self,
    ) -> Option<&grim_models_transformer::qwen4_mtp::Qwen4MtpProvider> {
        self.inner
            .as_any()
            .downcast_ref::<grim_models_transformer::qwen4_mtp::Qwen4MtpProvider>()
    }
}

impl<M: CausalLm + MtpDepthProvider + 'static> grim_core::Model for MtpProviderAdapter<M> {
    fn config(&self) -> &dyn grim_core::ModelConfig {
        self.inner.config()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn device(&self) -> &Device {
        self.inner.device()
    }
    fn param_arith(&self) -> grim_tensor::ArithType {
        self.inner.param_arith()
    }
}

impl<M: CausalLm + MtpDepthProvider + 'static> CausalLm for MtpProviderAdapter<M> {
    fn new_session(&self) -> Box<dyn SessionT> {
        self.inner.new_session()
    }
    fn has_recurrent_state(&self) -> bool {
        self.inner.has_recurrent_state()
    }
    fn forward(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        adapters: &[grim_core::model::AdapterHandle],
    ) -> Result<Tensor> {
        self.inner.forward(session, input_ids, positions, adapters)
    }
}

impl<M: CausalLm + MtpDepthProvider + 'static> NativeMtp for MtpProviderAdapter<M> {
    fn as_causal_lm(&self) -> &dyn CausalLm {
        self.inner.as_ref()
    }

    /// Qwen4 fixed-shape M=2/M=3 verify graph (opt-in via
    /// `GRIM_MTP_VERIFY_GRAPH=1|true|on`). Capability is false for every other
    /// model, which keeps their eager verify path unchanged.
    fn supports_m2_graph(&self) -> bool {
        self.qwen4_provider().is_some_and(|_| {
            grim_models_transformer::qwen4_mtp::qwen4_mtp_verify_graph_enabled()
        })
    }

    /// Pads real verify windows to the fixed captured shape (M=2 for m<=2,
    /// M=3 for m=3), replays the per-`(ordinal, layer, captured_m)` graph and
    /// slices logits back to `tokens.len()`. Returns `Ok(None)` only when the
    /// window is outside the supported 2..=3 range (never on a graph error).
    fn forward_m2_graph(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        session: &mut dyn SessionT,
        tokens: &[u32],
        pos: u32,
    ) -> Result<Option<Tensor>> {
        let Some(q4) = self.qwen4_provider() else {
            return Ok(None);
        };
        if !(2..=3).contains(&tokens.len()) {
            return Ok(None);
        }
        let captured =
            grim_models_transformer::qwen4_mtp::qwen4_verify_captured_m(tokens.len())?;
        q4.forward_verify_graph(graph_slot, session, tokens, pos, captured)
    }

    /// Called by `SpeculativeCausalLm` with `session` immediately before
    /// `rollback_m2_graph_to_accepted`: restores the captured per-row GDN
    /// checkpoint and QSA/draft-slot state for `row`.
    fn publish_m2_graph_hidden_row(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        session: &mut dyn SessionT,
        row: usize,
    ) -> Result<()> {
        if let Some(q4) = self.qwen4_provider() {
            q4.restore_verify_graph_row(graph_slot, session, row)?;
        }
        Ok(())
    }

    /// Reports whether `publish_m2_graph_hidden_row` already restored this
    /// window's captured checkpoint (no second rollback).
    fn rollback_m2_graph_to_accepted(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _base_pos: u32,
        _accepted_tokens: usize,
    ) -> Result<bool> {
        if self.qwen4_provider().is_none() {
            return Ok(false);
        }
        Ok(graph_slot
            .as_mut()
            .and_then(|b| {
                b.downcast_mut::<grim_models_transformer::qwen4_mtp::Qwen4MtpVerifyGraph>()
            })
            .map(|g| g.rollback_consumed)
            .unwrap_or(false))
    }

    fn commit_m2_graph_spec_state(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        if let Some(q4) = self.qwen4_provider() {
            q4.commit_verify_graph(graph_slot)?;
        }
        Ok(())
    }

    /// Clear per-request rollback state while keeping the fixed-shape captures.
    fn reset_for_new_session(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        if let Some(g) = graph_slot.as_mut().and_then(|b| {
            b.downcast_mut::<grim_models_transformer::qwen4_mtp::Qwen4MtpVerifyGraph>()
        }) {
            g.pre_snapshot = None;
            g.rollback_consumed = true;
        }
        Ok(())
    }

    /// Repeat-penalty realign seam: forward to the Inkling2 drafter when the
    /// wrapped model is one (default no-op for every other model - the Qwen4
    /// nextn drafters implement their own through their adapters).
    fn realign_after_emission(&self, emitted: u32) -> Result<()> {
        if let Some(ink) = self
            .inner
            .as_any()
            .downcast_ref::<grim_models_transformer::Inkling2Loop>()
        {
            ink.inkling2_set_emitted_override(emitted);
        }
        Ok(())
    }

    fn mtp_depth(&self) -> usize {
        self.inner.mtp_depth()
    }

    fn predict_multi(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
    ) -> Result<DraftBlock> {
        let base_logits = self.inner.forward(session, input_ids, positions, &[])?;
        self.predict_multi_after_forward(session, input_ids, positions, &base_logits)
    }

    fn predict_multi_after_forward(
        &self,
        session: &mut dyn SessionT,
        _input_ids: &Tensor,
        _positions: &Tensor,
        base_logits: &Tensor,
    ) -> Result<DraftBlock> {
        // MtpDepthProvider produces deterministic argmax token IDs (point mass
        // `q = delta_d`), independent of whether the session is greedy or
        // sampled. Marking `point_mass: true` routes sampled verification to
        // the exact point-mass rule without needing full draft logits.
        let tokens = self
            .inner
            .predict_mtp_tokens_after_forward(session, base_logits)?;
        if tokens.is_empty() {
            return Ok(DraftBlock {
                point_mass: false,
                tokens: Vec::new(),
                base_logits: empty_logits(),
                confidence: Vec::new(),
            });
        }
        let n = tokens.len();
        // Real per-token confidence when the provider exposes it (top-1
        // softmax probability of the draft row); fall back to the entropy
        // confidence head over the base logits when lengths mismatch.
        let conf = self.inner.last_draft_confidence();
        let confidence = if conf.len() == n {
            conf
        } else {
            let head = crate::entropy_confidence_head::EntropyConfidenceHead;
            use crate::confidence_head::ConfidenceHead;
            let db = DraftBlock {
                point_mass: true,
                tokens: tokens.clone(),
                base_logits: base_logits.clone(),
                confidence: Vec::new(),
            };
            let scores = head.score(&db);
            if scores.len() == n {
                scores
            } else {
                vec![1.0; n]
            }
        };
        Ok(DraftBlock {
            point_mass: true,
            tokens,
            base_logits: empty_logits(),
            confidence,
        })
    }
}

impl<M: CausalLm + MtpDepthProvider + 'static> M2GraphProvider for MtpProviderAdapter<M> {
    /// Repeat-penalty realign seam: forward to the Inkling2 drafter when the
    /// wrapped model is one (default no-op for every other model - the Qwen4
    /// nextn drafters implement their own through their adapters).
    fn realign_after_emission(&self, emitted: u32) -> Result<()> {
        if let Some(ink) = self
            .inner
            .as_any()
            .downcast_ref::<grim_models_transformer::Inkling2Loop>()
        {
            ink.inkling2_set_emitted_override(emitted);
        }
        Ok(())
    }
}


fn empty_logits() -> Tensor {
    let storage = Arc::new(grim_backend_cpu::CpuStorage::new(
        vec![0.0f32],
        Shape::new(vec![1, 1]),
        DType::F32,
    )) as Arc<dyn grim_tensor::BackendStorage>;
    Tensor::new(
        storage,
        Shape::new(vec![1, 1]),
        DType::F32,
        QuantProvenance::GrimNative,
        Device::Cpu,
    )
}
