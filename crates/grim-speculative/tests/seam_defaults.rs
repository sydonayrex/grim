//! Task 0 seam gate: after the hook refactor every hook must reproduce the
//! pre-seam behavior exactly (pure-refactor contract, no behavior change).
//!
//! These tests deliberately pin the CURRENT behavior, including known bugs:
//! - `tree_uniforms` clones the request RNG per draw, so every uniform is the
//!   same value. Lane C fixes that on purpose and updates the golden with it.
//! - `commit_tree` commits `emitted-1` without a BFS-prefix check. Lane C adds
//!   the refusal there.
//! Do not "fix" a seam golden without the owning lane's change.

use grim_core::error::Result;
use grim_core::model::{AdapterHandle, CausalLm, Model, ModelConfig};
use grim_core::rng::SimpleRng;
use grim_core::session::{Inner, SessionT};
use grim_speculative::draft_backbone::DraftBlock;
use grim_speculative::draft_policy::{DraftSource, VerifyCost};
use grim_speculative::hooks;
use grim_speculative::SpeculativeCausalLm;
use grim_tensor::{ArithType, Device, Tensor};

/// A minimal `CausalLm` with no speculative support: it must inherit the
/// `spec_stats` default (None) rather than implement it.
struct DummyCausalLm {
    cfg: grim_models_transformer::LlamaConfig,
    device: Device,
}

impl Model for DummyCausalLm {
    fn config(&self) -> &dyn ModelConfig {
        &self.cfg
    }
    fn device(&self) -> &Device {
        &self.device
    }
    fn param_arith(&self) -> ArithType {
        ArithType::F32
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl CausalLm for DummyCausalLm {
    fn new_session(&self) -> Box<dyn SessionT> {
        Box::new(Inner::new(Device::Cpu))
    }
    fn forward(
        &self,
        _session: &mut dyn SessionT,
        _input_ids: &Tensor,
        _positions: &Tensor,
        _adapters: &[AdapterHandle],
    ) -> Result<Tensor> {
        unimplemented!("seam test never forwards")
    }
}

fn dummy() -> DummyCausalLm {
    DummyCausalLm {
        cfg: grim_models_transformer::LlamaConfig {
            vocab_size: 8,
            hidden_size: 16,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 32,
            num_layers: 1,
            rope_theta: 10000.0,
            max_seq_len: 64,
            rms_norm_eps: 1e-5,
            partial_rotary_factor: 1.0,
            yarn: None,
            ..Default::default()
        },
        device: Device::Cpu,
    }
}

fn test_block() -> DraftBlock {
    DraftBlock {
        tokens: vec![1, 2],
        base_logits: grim_backend_cpu::cpu_tensor(vec![0.0; 6], grim_tensor::Shape::new(vec![2, 3])),
        confidence: vec![],
        point_mass: false,
    }
}

#[test]
fn spec_stats_default_none_for_plain_model() {
    let m = dummy();
    assert!(m.spec_stats().is_none(), "default trait method must be None");
    // The wrapper does implement it: Some(empty stats) at construction.
    let w = SpeculativeCausalLm::plain(Box::new(dummy()));
    let s = w.spec_stats().expect("wrapper reports stats");
    assert_eq!(s.steps, 0);
    assert_eq!(s.drafted, 0);
}

#[test]
fn rate_at_is_zero_without_drafts() {
    use grim_core::spec_stats::SpecStats;
    let empty = SpecStats::default();
    assert_eq!(empty.rate_at(0), 0.0);
    assert_eq!(empty.rate_at(9), 0.0, "out-of-range is 0, not a panic");

    let s = SpecStats {
        steps: 10,
        drafted: 10,
        accepted: 7,
        emitted: 17,
        drafted_at: [10, 0, 0, 0, 0, 0, 0, 0],
        accepted_at: [7, 0, 0, 0, 0, 0, 0, 0],
    };
    assert!((s.rate_at(0) - 0.7).abs() < 1e-9);
    assert_eq!(s.rate_at(1), 0.0, "no drafts at pos 1 -> 0, not NaN");
}

#[test]
fn verify_dispatch_defaults_to_existing() {
    let b = test_block();
    assert_eq!(
        hooks::verify::verify_dispatch(&b, true, false),
        hooks::verify::VerifyRoute::Existing
    );
    assert_eq!(
        hooks::verify::verify_dispatch(&b, false, false),
        hooks::verify::VerifyRoute::Existing,
        "even a non-greedy block stays on the existing path until Lane C fills it"
    );
}

#[test]
fn tree_uniforms_matches_legacy_sequence() {
    let mut session = Inner::new(Device::Cpu);
    session.request_rng = Some(SimpleRng::new(123456789));
    let got = hooks::tree::tree_uniforms(&mut session, 8);

    // Lane C fixed the clone-per-draw bug: one advancing RNG. The golden is
    // the xorshift64 sequence from seed 123456789 (the first value equals the
    // old repeated value; the rest advance instead of repeating).
    let golden: [u32; 8] = [
        0x3bea_a800, 0x3f4a_377b, 0x3e2f_3634, 0x3dd4_8f40, 0x3f59_5a48, 0x3ee8_06ee,
        0x3ec0_16c2, 0x3ea8_1568,
    ];
    assert_eq!(golden[0], 0x3bea_a800, "first draw is the legacy value");
    let got_bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
    assert_eq!(got_bits, golden);
    // The session RNG advances: the next draw continues, it does not repeat.
    let next = hooks::tree::tree_uniforms(&mut session, 1);
    assert_ne!(next[0].to_bits(), got_bits[0]);

    // A session without a request RNG uses one advancing fixed-seed RNG.
    let mut bare = Inner::new(Device::Cpu);
    let fallback = hooks::tree::tree_uniforms(&mut bare, 2);
    assert_eq!(fallback.len(), 2);
    assert_ne!(fallback[0], fallback[1]);
}

#[test]
fn source_pick_matches_legacy_gate() {
    let c = VerifyCost::default();
    // Legacy gate: `pending_draft.is_none() && session.sampling_greedy()`.
    assert_eq!(hooks::source::pick(false, true, &c), DraftSource::Suffix);
    assert_eq!(hooks::source::pick(true, true, &c), DraftSource::Mtp);
    assert_eq!(hooks::source::pick(false, false, &c), DraftSource::Mtp);
    assert_eq!(hooks::source::pick(true, false, &c), DraftSource::Mtp);
}
