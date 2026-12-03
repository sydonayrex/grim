//! Mutation-killing numerical tests for WS-4 (`Top2Logprob`, `classify_divergence`,
//! and `paired_bootstrap_median_ci`).

use grim_backend_tests::logprob_diag::{DivergenceVerdict, Top2Logprob, classify_divergence};
use grim_backend_tests::witness::paired_bootstrap_median_ci;

#[test]
fn mutation_kill_log_softmax_shift_invariance_and_exact_margin() {
    let raw = [2.0f32, 3.5, 1.0];
    let shifted = [1002.0f32, 1003.5, 1001.0];
    let a = Top2Logprob::from_logits(&raw);
    let b = Top2Logprob::from_logits(&shifted);

    assert_eq!(a.top1_id, 1);
    assert_eq!(a.top2_id, 0);
    // Exact margin is 3.5 - 2.0 = 1.5 nats (independent of log-sum-exp constant).
    assert!((a.margin_nats() - 1.5).abs() < 1e-5);
    assert!((b.margin_nats() - 1.5).abs() < 1e-5);
    assert!((a.top1_logprob - b.top1_logprob).abs() < 1e-4);
    assert!((a.top2_logprob - b.top2_logprob).abs() < 1e-4);
}

#[test]
fn mutation_kill_divergence_threshold_boundaries() {
    // 0.049 < 0.05 -> BenignNearTie
    let a1 = [Top2Logprob::from_logits(&[0.0, 0.049])];
    let b1 = [Top2Logprob::from_logits(&[0.049, 0.0])];
    assert!(matches!(
        classify_divergence(&a1, &b1),
        DivergenceVerdict::BenignNearTie { pos: 0, .. }
    ));

    // 0.051 in [0.05, 0.10) -> Borderline
    let a2 = [Top2Logprob::from_logits(&[0.0, 0.051])];
    let b2 = [Top2Logprob::from_logits(&[0.051, 0.0])];
    assert!(matches!(
        classify_divergence(&a2, &b2),
        DivergenceVerdict::Borderline { pos: 0, .. }
    ));

    // 0.099 in [0.05, 0.10) -> Borderline
    let a3 = [Top2Logprob::from_logits(&[0.0, 0.099])];
    let b3 = [Top2Logprob::from_logits(&[0.099, 0.0])];
    assert!(matches!(
        classify_divergence(&a3, &b3),
        DivergenceVerdict::Borderline { pos: 0, .. }
    ));

    // 0.101 >= 0.10 -> HardDivergence
    let a4 = [Top2Logprob::from_logits(&[0.0, 0.101])];
    let b4 = [Top2Logprob::from_logits(&[0.101, 0.0])];
    assert!(matches!(
        classify_divergence(&a4, &b4),
        DivergenceVerdict::HardDivergence { pos: 0, .. }
    ));
}

#[test]
fn mutation_kill_even_and_odd_median_exact() {
    // Even count: median([1, 2, 3, 4]) = 2.5 (kills n/2 off-by-one).
    let (med_even, _, _) = paired_bootstrap_median_ci(&[4.0, 1.0, 3.0, 2.0], 0, 1);
    assert!((med_even - 2.5).abs() < 1e-12);

    // Odd count: median([1, 2, 10]) = 2.0.
    let (med_odd, _, _) = paired_bootstrap_median_ci(&[10.0, 1.0, 2.0], 0, 1);
    assert!((med_odd - 2.0).abs() < 1e-12);
}
