//! Adapter that exposes [`grim_models_transformer::LlamaMtp`] (a Mamba/SSM model with native multi-token prediction head) through the [`NativeMtp`] speculative-decoding trait.
//! §5.3.1: One model class registered to the speculative wrapper.

use std::sync::Arc;

use grim_core::error::Result;
use grim_core::model::CausalLm;
use grim_core::session::SessionT;
use grim_models_transformer::{LlamaMtp, MtpDepthProvider};
use grim_tensor::Tensor;

use crate::draft_backbone::DraftBlock;
use crate::m2_graph_provider::M2GraphProvider;
use crate::native_mtp::NativeMtp;

/// Adapter wrapper that exposes `LlamaMtp` as a `NativeMtp`.
pub struct LlamaMtpAdapter {
    inner: Arc<LlamaMtp>,
}

impl LlamaMtpAdapter {
    pub fn new(inner: Arc<LlamaMtp>) -> Self {
        Self { inner }
    }
}

impl grim_core::Model for LlamaMtpAdapter {
    fn config(&self) -> &dyn grim_core::ModelConfig {
        self.inner.config()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn device(&self) -> &grim_tensor::Device {
        self.inner.device()
    }
    fn param_arith(&self) -> grim_tensor::ArithType {
        self.inner.param_arith()
    }
}

impl CausalLm for LlamaMtpAdapter {
    fn new_session(&self) -> Box<dyn SessionT> {
        self.inner.new_session()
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

impl NativeMtp for LlamaMtpAdapter {
    fn as_causal_lm(&self) -> &dyn CausalLm {
        self.inner.as_ref()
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

    /// M3: draft from an already-run base forward. Must not re-run the base input.
    fn predict_multi_after_forward(
        &self,
        session: &mut dyn SessionT,
        _input_ids: &Tensor,
        _positions: &Tensor,
        base_logits: &Tensor,
    ) -> Result<DraftBlock> {
        // The Llama MTP layers expose token ids but not per-step draft-head
        // distributions. Without real q there is no lossless rejection sampler,
        // so decline to draft in stochastic mode (the wrapper then runs the
        // plain target forward). Greedy verification does not need q.
        if !session.sampling_greedy() {
            return Ok(draft_for_session(false, Vec::new()));
        }
        // The Llama MTP layers expose draft token ids but not per-step draft-head
        // distributions. There is no honest q to hand a ratio sampler - a zero
        // logits tensor IS a uniform q and rejecting against it is lossy under
        // sampling - so a sampled session is declined above and the block below
        // carries the empty sentinel, never a fabricated distribution.
        let tokens = self.inner.predict_mtp_tokens_after_forward(session, base_logits)?;
        Ok(draft_for_session(true, tokens))
    }
}

impl M2GraphProvider for LlamaMtpAdapter {}

/// Draft block assembled from rows that have no per-step q.
///
/// Greedy-only by construction: greedy verification compares argmax rows and
/// reads no q, while the ratio sampler would read `base_logits` as the draft
/// distribution. A sampled session therefore gets no rows at all, which is
/// the only safe block this head can produce.
fn draft_for_session(greedy: bool, tokens: Vec<u32>) -> DraftBlock {
    if !greedy {
        return DraftBlock {
            point_mass: false,
            tokens: Vec::new(),
            base_logits: empty_logits(),
            confidence: Vec::new(),
        };
    }
    DraftBlock {
        point_mass: false,
        confidence: vec![1.0; tokens.len()],
        tokens,
        base_logits: empty_logits(),
    }
}

fn empty_logits() -> Tensor {
    use grim_tensor::{DType, Device, QuantProvenance, Shape};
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_llama_mtp_adapter_exists() {
        // Verify the adapter type is sized and non-zero
        assert!(std::mem::size_of::<LlamaMtpAdapter>() > 0);

        // Verify empty_logits() produces the correct shape and values
        let logits = empty_logits();
        assert_eq!(logits.shape().dims(), &[1, 1]);
        let data = logits.to_vec_f32().unwrap();
        assert_eq!(data, vec![0.0f32]);
    }

    #[test]
    fn test_llama_mtp_adapter_implements_traits() {
        // Verify the adapter implements all required traits by constructing
        // trait objects. This catches mutations that remove trait impls.
        fn _assert_native_mtp<T: NativeMtp + CausalLm + grim_core::Model>() {}
        _assert_native_mtp::<LlamaMtpAdapter>();
    }

    #[test]
    fn sampled_dispatch_cannot_route_to_the_ratio_arm() {
        use crate::hooks::verify::{verify_dispatch, VerifyRoute};

        // Sampled session: the head has no q, so it proposes no rows. The
        // dispatch may still be `Existing`, but with zero rows there is
        // nothing for the ratio arm to verify.
        let sampled = draft_for_session(false, vec![3, 4, 5]);
        assert!(
            sampled.tokens.is_empty(),
            "sampled sessions must get no draft rows without a real q"
        );
        assert_eq!(verify_dispatch(&sampled, false, false), VerifyRoute::Existing);

        // Greedy session: rows are kept, but still no fabricated q and the
        // confidence array is sized by the rows actually proposed.
        let greedy = draft_for_session(true, vec![3, 4, 5]);
        assert_eq!(greedy.tokens.len(), 3);
        assert_eq!(greedy.confidence.len(), greedy.tokens.len());
        assert_eq!(greedy.base_logits.shape().dims(), &[1, 1]);
        assert!(!greedy.point_mass, "no q means no point-mass claim");
    }
}
