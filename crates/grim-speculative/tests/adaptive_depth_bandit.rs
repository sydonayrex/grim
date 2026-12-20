//! TDD tests for WS-1: Online Adaptive Speculative Depth (`AdaptiveDepthBandit`)
//! and unified `DepthController` authority.

use grim_speculative::{
    AdaptiveDepthBandit, AdaptiveDepthConfig, DepthController, SpeculativeDepthPidConfig,
    SpeculativeDepthPidController,
};

#[test]
fn high_entropy_converges_to_zero() {
    let mut bandit = AdaptiveDepthBandit::new(AdaptiveDepthConfig {
        explore_interval: 0, // deterministic convergence without probe noise
        ..AdaptiveDepthConfig::default()
    });
    // High-entropy prose: 0 of 4 drafts accepted, drafting takes 18ms vs 10ms plain.
    bandit.record(0, 0, 10.0);
    for _ in 0..32 {
        bandit.record(4, 0, 18.0);
    }
    let chosen = bandit.choose(4);
    assert_eq!(chosen, 0, "high-entropy stream must drop to d=0 plain decode");
}

#[test]
fn high_acceptance_converges_to_dmax() {
    let mut bandit = AdaptiveDepthBandit::new(AdaptiveDepthConfig {
        explore_interval: 0,
        ..AdaptiveDepthConfig::default()
    });
    // Deterministic code/JSON: all 4 drafts accepted, verify takes 15ms vs 10ms plain.
    bandit.record(0, 0, 10.0);
    for _ in 0..24 {
        bandit.record(4, 4, 15.0);
    }
    let chosen = bandit.choose(4);
    assert_eq!(chosen, 4, "high-acceptance stream must ramp to d_max");
}

#[test]
fn rising_step_latency_shrinks_depth() {
    let mut bandit = AdaptiveDepthBandit::new(AdaptiveDepthConfig {
        explore_interval: 0,
        ..AdaptiveDepthConfig::default()
    });
    // Moderate acceptance (~0.6 per pos), plain = 10ms, d=1 = 11ms, d=4 = 45ms.
    bandit.record(0, 0, 10.0);
    for _ in 0..16 {
        bandit.record(1, 1, 11.0);
        bandit.record(4, 2, 45.0);
    }
    let chosen = bandit.choose(4);
    assert!(
        chosen < 4,
        "expensive d=4 verify latency must shrink chosen depth below 4, got {chosen}"
    );
}

#[test]
fn hysteresis_prevents_oscillation_on_marginal_gain() {
    let mut bandit = AdaptiveDepthBandit::new(AdaptiveDepthConfig {
        explore_interval: 0,
        hysteresis: 0.10, // require +10% gain to move deeper
        ..AdaptiveDepthConfig::default()
    });
    // Plain: 1.0 tok / 10ms = 0.100 tok/ms.
    // d=1: ~1.05 tok / 10.4ms ~= 0.101 tok/ms (< 10% gain over d=0).
    bandit.record(0, 0, 10.0);
    for _ in 0..48 {
        bandit.record(1, 0, 10.4);
    }
    let chosen = bandit.choose(1);
    assert_eq!(chosen, 0, "marginal gain below hysteresis must stay at shallower depth");
}

#[test]
fn periodic_neighbor_probe_fires() {
    let mut bandit = AdaptiveDepthBandit::new(AdaptiveDepthConfig {
        explore_interval: 16,
        // Pure periodicity arm: the marginal-cost cap has its own gate in
        // depth_tuner's unit tests.
        explore_max_marginal_cost: f64::INFINITY,
        ..AdaptiveDepthConfig::default()
    });
    bandit.record(0, 0, 10.0);
    for _ in 0..24 {
        bandit.record(4, 0, 20.0);
    }
    // Best is 0; at step % 16 == 8, neighbor probe should try best + 1 = 1.
    let mut saw_probe_up = false;
    for _ in 0..16 {
        if bandit.choose(4) == 1 {
            saw_probe_up = true;
        }
    }
    assert!(saw_probe_up, "periodic exploration must probe neighbor depth");
}

#[test]
fn edge_cases_never_produce_nan_or_out_of_bounds() {
    let mut bandit = AdaptiveDepthBandit::with_default_config();
    assert_eq!(bandit.choose(0), 0);
    bandit.record(0, 0, 0.0);
    bandit.record(4, 99, f64::NAN);
    bandit.record(4, 2, f64::INFINITY);
    bandit.record(4, 2, -5.0);
    let chosen = bandit.choose(4);
    assert!(chosen <= 4);
}

#[test]
fn seeded_property_invariants_over_1000_steps() {
    let mut bandit = AdaptiveDepthBandit::with_default_config();
    let mut state: u64 = 0x5EED_ADAF_7100_0001;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    for _ in 0..1_200 {
        let d_max = (next_u64() % 12) as usize;
        let chosen = bandit.choose(d_max);
        assert!(
            chosen <= d_max,
            "property violation: chosen={chosen} > d_max={d_max}"
        );
        let drafted = (next_u64() % 10) as usize;
        let accepted = (next_u64() % 12) as usize; // intentionally allows > drafted
        let ms = ((next_u64() % 500) as f64) * 0.1; // includes 0.0
        bandit.record(drafted, accepted, ms);
        for d in 0..=8 {
            let est = bandit.step_time_ms(d);
            assert!(est.is_finite() && est >= 0.0, "non-finite step_time_ms({d})={est}");
        }
    }
}

#[test]
fn depth_controller_pid_rollback_matches_legacy_pid_identically() {
    let mut legacy = SpeculativeDepthPidController::new(SpeculativeDepthPidConfig::default());
    let mut ctrl = DepthController::pid(SpeculativeDepthPidConfig::default());

    let trace = [(4, 4), (4, 3), (4, 1), (4, 0), (4, 4), (4, 4), (4, 2)];
    for (drafted, accepted) in trace {
        let d_legacy = legacy.current_depth();
        let d_ctrl = ctrl.choose(5);
        assert_eq!(d_ctrl, d_legacy, "PID rollback must match legacy PID depth exactly");
        legacy.update(accepted, drafted);
        ctrl.record(drafted, accepted, 12.0);
    }
    assert_eq!(ctrl.current_depth(), legacy.current_depth());
}
