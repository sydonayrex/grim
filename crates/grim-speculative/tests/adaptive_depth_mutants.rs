//! Mutation-killing numerical tests for `AdaptiveDepthBandit` (WS-1).
//! Kills operator swaps (+ vs -, * vs /), boundary flips (< vs <=), and formula drift
//! in Beta(1.2, 2.0) chain acceptance, EMA wall-time, kappa interpolation, and hysteresis.

use grim_speculative::{AdaptiveDepthBandit, AdaptiveDepthConfig};

#[test]
fn mutation_kill_ema_formula_exact_value() {
    let mut b = AdaptiveDepthBandit::new(AdaptiveDepthConfig {
        time_ema_alpha: 0.2,
        ..AdaptiveDepthConfig::default()
    });
    b.record(2, 1, 10.0);
    assert!((b.step_time_ms(2) - 10.0).abs() < 1e-12);
    // Second sample: (1 - 0.2) * 10.0 + 0.2 * 20.0 = 12.0.
    // Kills alpha swap (0.2*10 + 0.8*20 = 18.0) and sign flip.
    b.record(2, 1, 20.0);
    assert!(
        (b.step_time_ms(2) - 12.0).abs() < 1e-12,
        "expected exact EMA 12.0, got {}",
        b.step_time_ms(2)
    );
}

#[test]
fn mutation_kill_kappa_interpolation_and_beta_prior() {
    // With zero history: q[0] = 1.2/2.0 = 0.6, E[L(0)]=1.0, E[L(1)]=1.6.
    // T[0] = 1.0, T[1] = 1.0 + kappa.
    // V[1] / V[0] = 1.6 / (1 + kappa).
    // At kappa = 0.59, V[1]/V[0] = 1.6/1.59 = 1.00629 > 1.0 (with hyst=0.0 -> chooses 1).
    // At kappa = 0.61, V[1]/V[0] = 1.6/1.61 = 0.99379 < 1.0 (chooses 0).
    let mut b_pick_1 = AdaptiveDepthBandit::new(AdaptiveDepthConfig {
        kappa: 0.59,
        hysteresis: 0.0,
        explore_interval: 0,
        ..AdaptiveDepthConfig::default()
    });
    assert_eq!(b_pick_1.choose(1), 1);

    let mut b_pick_0 = AdaptiveDepthBandit::new(AdaptiveDepthConfig {
        kappa: 0.61,
        hysteresis: 0.0,
        explore_interval: 0,
        ..AdaptiveDepthConfig::default()
    });
    assert_eq!(b_pick_0.choose(1), 0);
}

#[test]
fn mutation_kill_hysteresis_exact_boundary() {
    // Zero history: V[0] = 1.0, V[1] = 1.6 / (1 + 0.5) = 1.066666... (+6.67%).
    // hyst = 0.06 -> 1.0667 > 1.06 -> picks 1.
    // hyst = 0.07 -> 1.0667 < 1.07 -> stays at 0.
    let mut b_below = AdaptiveDepthBandit::new(AdaptiveDepthConfig {
        kappa: 0.5,
        hysteresis: 0.06,
        explore_interval: 0,
        ..AdaptiveDepthConfig::default()
    });
    assert_eq!(b_below.choose(1), 1);

    let mut b_above = AdaptiveDepthBandit::new(AdaptiveDepthConfig {
        kappa: 0.5,
        hysteresis: 0.07,
        explore_interval: 0,
        ..AdaptiveDepthConfig::default()
    });
    assert_eq!(b_above.choose(1), 0);
}

#[test]
fn mutation_kill_window_eviction_drops_old_outcomes() {
    let mut b = AdaptiveDepthBandit::new(AdaptiveDepthConfig {
        window: 4,
        hysteresis: 0.0,
        explore_interval: 0,
        ..AdaptiveDepthConfig::default()
    });
    b.record(0, 0, 10.0);
    // Initially all rejected -> q0 = 1.2/6 = 0.2 -> V[1] = 1.2/13 = 0.092 < V[0] = 0.10 -> picks 0.
    for _ in 0..4 {
        b.record(1, 0, 13.0);
    }
    assert_eq!(b.choose(1), 0);
    // Overwrite entire window=4 with accepted -> q0 = 5.2/6 = 0.867 -> V[1] = 1.867/13 = 0.144 > 0.10 -> picks 1.
    for _ in 0..4 {
        b.record(1, 1, 13.0);
    }
    assert_eq!(b.choose(1), 1);
}
