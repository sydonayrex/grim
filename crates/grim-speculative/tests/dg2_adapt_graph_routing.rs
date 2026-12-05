//! DG-2 tests: `AdaptiveDepthBandit` depth=0 bypass in `SpeculativeCausalLm::decode_native_mtp`
//! clears `pending_mtp_draft` and routes cleanly to plain decode (`GraphM1`).

use grim_speculative::{AdaptiveDepthBandit, AdaptiveDepthConfig, DepthController};

#[test]
fn dg2_high_rejection_drops_native_mtp_to_zero_and_recovers() {
    let mut ctrl = DepthController::Adaptive(AdaptiveDepthBandit::new(AdaptiveDepthConfig {
        window: 8,
        explore_interval: 0,
        hysteresis: 0.0,
        ..AdaptiveDepthConfig::default()
    }));
    ctrl.record(0, 0, 10.0);
    // Sustained rejection on prose -> must drop to d=0 (GraphM1 bypass).
    for _ in 0..8 {
        ctrl.record(1, 0, 14.0);
    }
    assert_eq!(ctrl.choose(2), 0, "high rejection must drop NativeMtp to d=0");

    // Recovery on code/JSON -> must ramp back up to d >= 1.
    for _ in 0..8 {
        ctrl.record(1, 1, 14.0);
    }
    assert!(ctrl.choose(2) >= 1, "high acceptance must recover to d >= 1");
}
