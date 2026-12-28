//! Task 9: Qwen4 heated expert residency parity (CPU-only, no GPU required).
//!
//! Verifies that the decaying heat record used by `ExpertOffloadBanks` ranks
//! observed hot experts identically to `grim_memory::DecayingHeat`, that the
//! versioned `HeatProfile` artifact drives `plan_expert_tiers` to place those
//! experts on the primary card, and that load-time validation fails closed on
//! malformed or dimension-mismatched profiles.

use grim_core::memory_certificate::ExpertByteModel;
use grim_memory::moe_budget::{
    DecayingHeat, ExpertPlacementTier, ExpertTierPlanConfig, HeatProfile, HEAT_DECAY_PER_TOKEN,
    HEAT_PRIOR_SHARE, plan_expert_tiers,
};
use grim_nn::Qwen4HeatRecord;

/// Lightweight synthetic offload geometry: `layers` banks, `experts` per layer,
/// `inter` x `hidden` F32 weights per projection (gate + up + down).
struct SyntheticOffloadStore {
    layers: usize,
    experts: usize,
    byte_model: ExpertByteModel,
    heat: Qwen4HeatRecord,
}

fn synthetic_offload_store(
    layers: usize,
    experts: usize,
    inter: usize,
    hidden: usize,
) -> SyntheticOffloadStore {
    let bytes_per_expert = (3 * inter * hidden * std::mem::size_of::<f32>()) as u64;
    let mut byte_model = ExpertByteModel::default();
    for l in 0..layers {
        byte_model.set_expert_bytes(l, bytes_per_expert);
    }
    SyntheticOffloadStore {
        layers,
        experts,
        byte_model,
        heat: Qwen4HeatRecord::new(layers, experts),
    }
}

impl SyntheticOffloadStore {
    fn record_route(&mut self, layer: usize, expert: usize) {
        self.heat.record_route(layer, expert);
    }

    fn heat_profile(&self) -> Qwen4HeatRecord {
        self.heat.clone()
    }

    fn plan_cfg(&self, primary_per_layer: usize) -> ExpertTierPlanConfig {
        let card_bytes = self
            .byte_model
            .expert_bytes(0)
            .saturating_mul(primary_per_layer as u64)
            .saturating_mul(self.layers as u64);
        let mut cfg = ExpertTierPlanConfig::new(card_bytes, 8);
        cfg.min_card_per_layer = primary_per_layer;
        cfg
    }
}

#[test]
fn heat_ranked_qwen4_offload_prefers_observed_hot_experts() {
    let mut store = synthetic_offload_store(2, 256, 512, 2048);
    assert_eq!(store.experts, 256);
    for _ in 0..16 {
        store.record_route(0, 7);
        store.record_route(0, 3);
    }
    for _ in 0..4 {
        store.record_route(0, 200);
    }
    let heat = store.heat_profile();
    // 7 and 3 each saw 16 hits; decaying heat favors the most recent hit (3),
    // so `top` returns [3, 7] (both outrank the 4-hit expert 200).
    assert_eq!(heat.top(0, 2), vec![3, 7]);
    let plan = plan_expert_tiers(
        &store.byte_model,
        &HeatProfile::from_usage_matrix(
            heat.counts_matrix(store.layers),
            "qwen4-synthetic",
            8,
            "synthetic_route_trace",
        ),
        &store.plan_cfg(2),
    )
    .expect("tier plan");
    assert_eq!(plan.tier(0, 7), ExpertPlacementTier::PrimaryGpu);
    assert_eq!(plan.tier(0, 3), ExpertPlacementTier::PrimaryGpu);
    assert_ne!(plan.tier(0, 200), ExpertPlacementTier::PrimaryGpu);
}

#[test]
fn qwen4_heat_record_matches_decaying_heat_profile() {
    let (layers, experts) = (2, 16);
    let mut live = Qwen4HeatRecord::new(layers, experts);
    let mut dec = DecayingHeat::new(layers, experts);
    let routes = [
        (0, 7),
        (0, 3),
        (1, 2),
        (0, 7),
        (1, 9),
        (0, 3),
        (0, 7),
        (1, 2),
    ];
    for &(l, e) in &routes {
        live.record_route(l, e);
        dec.record_hit(l, e, 1);
    }
    let expected = dec.profile("qwen4", 8);
    assert_eq!(live.counts_matrix(layers), expected.counts_matrix());
    assert_eq!(live.top(0, 3), expected.order(0)[..3].to_vec());
    assert_eq!(live.top(1, 3), expected.order(1)[..3].to_vec());
    assert_eq!(live.decay(), HEAT_DECAY_PER_TOKEN);
    assert_eq!(live.prior_share(), HEAT_PRIOR_SHARE);
}

#[test]
fn seeded_heat_record_matches_decaying_heat_with_prior() {
    let (layers, experts) = (2, 8);
    let mut prior_counts = vec![vec![0u64; experts]; layers];
    prior_counts[0][4] = 20;
    prior_counts[1][6] = 11;
    let profile = HeatProfile::from_usage_matrix(
        prior_counts,
        "qwen4-prior",
        8,
        "qwen4_heat_record",
    );
    let mut live = Qwen4HeatRecord::new(layers, experts);
    let mut dec = DecayingHeat::with_prior(&profile);
    for &(l, e) in &[(0, 4), (0, 1), (1, 6), (1, 2), (0, 4)] {
        live.seed_counts(l, profile.counts(l));
        dec.record_hit(l, e, 1);
        live.record_route(l, e);
    }
    assert_eq!(live.counts_matrix(layers), dec.profile("qwen4", 8).counts_matrix());
    assert_eq!(live.top(0, 2), dec.profile("qwen4", 8).order(0)[..2].to_vec());
}

#[test]
fn heat_profile_artifact_roundtrip_drives_tier_plan() {
    let mut store = synthetic_offload_store(2, 32, 64, 256);
    for _ in 0..12 {
        store.record_route(0, 7);
        store.record_route(1, 19);
    }
    let profile = HeatProfile::from_usage_matrix(
        store.heat_profile().counts_matrix(store.layers),
        "qwen4-artifact",
        8,
        "qwen4_heat_record",
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("heat.json");
    profile.save(&path).expect("save heat profile");
    let loaded = HeatProfile::load(&path).expect("load heat profile");
    assert_eq!(loaded, profile);
    assert_eq!(loaded.order(0)[0], 7);
    assert_eq!(loaded.order(1)[0], 19);
    let plan = plan_expert_tiers(&store.byte_model, &loaded, &store.plan_cfg(2))
        .expect("tier plan from artifact");
    assert_eq!(plan.tier(0, 7), ExpertPlacementTier::PrimaryGpu);
    assert_eq!(plan.tier(1, 19), ExpertPlacementTier::PrimaryGpu);
}

#[test]
fn heat_profile_artifact_validation_fails_closed() {
    let bad = r#"{"version":99,"provenance":{"source":"x","model_id":"m","top_k":8,"layers":1,"experts":2,"total_picks":0},"counts":[[0,0]],"order":[[0,1]]}"#;
    assert!(HeatProfile::from_json(bad).is_err(), "unknown version must be refused");
    let mismatched = HeatProfile::from_usage_matrix(
        vec![vec![1, 2, 3]],
        "qwen4",
        8,
        "test",
    );
    let store = synthetic_offload_store(2, 32, 64, 256);
    assert!(
        plan_expert_tiers(&store.byte_model, &mismatched, &store.plan_cfg(2)).is_err(),
        "layer-count mismatch must not silently fall back"
    );
    assert_eq!(HEAT_PRIOR_SHARE, 0.5);
}

#[test]
fn qwen4_heat_pin_plan_selects_heat_ranked_primary_experts() {
    use grim_models_transformer::qwen4exp_flash_next::qwen4_heat_pin_plan;

    let mut store = synthetic_offload_store(2, 32, 64, 256);
    for _ in 0..10 {
        store.record_route(0, 7);
        store.record_route(0, 3);
        store.record_route(1, 19);
    }
    let profile = HeatProfile::from_usage_matrix(
        store.heat_profile().counts_matrix(store.layers),
        "qwen4-pin",
        2,
        "qwen4_heat_record",
    );
    let pins = qwen4_heat_pin_plan(&store.byte_model, &profile, 2, 2).expect("pin plan");
    assert_eq!(pins.len(), 2);
    assert_eq!(pins[0], profile.order(0)[..2].to_vec());
    assert_eq!(pins[1], profile.order(1)[..2].to_vec());
    assert!(pins[0].contains(&7) && pins[0].contains(&3));
    assert!(pins[1].contains(&19));
    // A dimension-mismatched profile is refused rather than silently ignored.
    let short = HeatProfile::from_usage_matrix(vec![vec![1; 32]], "qwen4-pin", 2, "bad");
    assert!(qwen4_heat_pin_plan(&store.byte_model, &short, 2, 2).is_err());
}
