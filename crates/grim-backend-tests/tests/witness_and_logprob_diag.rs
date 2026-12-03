//! TDD tests for WS-4: 3-Class Evidence Witness (`WitnessReport`) + Top-2 Logprob
//! Near-Tie Parity Diagnostic (`logprob_diag`).

use grim_backend_tests::logprob_diag::{DivergenceVerdict, Top2Logprob, classify_divergence};
use grim_backend_tests::witness::{
    CompilerEvidence, NumericalEvidence, PhysicalEvidence, WitnessReport,
    paired_bootstrap_median_ci,
};

#[test]
fn identical_streams_return_identical_verdict() {
    let a = vec![Top2Logprob::from_logits(&[1.0, 5.0, 0.5])];
    let b = vec![Top2Logprob::from_logits(&[1.0, 5.0, 0.5])];
    assert_eq!(classify_divergence(&a, &b), DivergenceVerdict::Identical);
}

#[test]
fn near_tie_below_0_05_nats_classified_benign() {
    let a = vec![Top2Logprob::from_logits(&[4.00, 4.02, 0.0])]; // top1=1, margin=0.02
    let b = vec![Top2Logprob::from_logits(&[4.02, 4.00, 0.0])]; // top1=0, margin=0.02
    match classify_divergence(&a, &b) {
        DivergenceVerdict::BenignNearTie { pos, margin_nats } => {
            assert_eq!(pos, 0);
            assert!(margin_nats < 0.05);
        }
        other => panic!("expected BenignNearTie, got {other:?}"),
    }
}

#[test]
fn wide_margin_classified_hard_divergence() {
    let a = vec![Top2Logprob::from_logits(&[1.0, 5.0, 0.0])]; // top1=1, margin=4.0
    let b = vec![Top2Logprob::from_logits(&[5.0, 1.0, 0.0])]; // top1=0, margin=4.0
    match classify_divergence(&a, &b) {
        DivergenceVerdict::HardDivergence { pos, margin_nats } => {
            assert_eq!(pos, 0);
            assert!(margin_nats >= 0.10);
        }
        other => panic!("expected HardDivergence, got {other:?}"),
    }
}

#[test]
fn bootstrap_median_ci_is_deterministic_and_ordered() {
    let ratios = vec![1.10, 1.25, 1.30, 1.18, 1.40, 1.22, 1.28, 1.35];
    let (m1, lo1, hi1) = paired_bootstrap_median_ci(&ratios, 500, 0x5EED_4001);
    let (m2, lo2, hi2) = paired_bootstrap_median_ci(&ratios, 500, 0x5EED_4001);
    assert_eq!((m1, lo1, hi1), (m2, lo2, hi2));
    assert!(lo1 <= m1 && m1 <= hi1);
}

#[test]
fn witness_report_serializes_all_three_evidence_classes() {
    let report = WitnessReport {
        witness_id: "ws4-test-001".to_string(),
        numerical: NumericalEvidence {
            verdict: DivergenceVerdict::Identical,
            tokens_compared: 64,
        },
        compiler: CompilerEvidence {
            backend: "cpu".to_string(),
            isa_or_arch: "x86_64".to_string(),
            flags: vec!["strict".to_string()],
        },
        physical: PhysicalEvidence {
            median_ratio: 1.25,
            ci95_lo: 1.15,
            ci95_hi: 1.35,
            samples: 24,
        },
    };
    let json = serde_json::to_string(&report).expect("serialize WitnessReport");
    assert!(json.contains("\"numerical\""));
    assert!(json.contains("\"compiler\""));
    assert!(json.contains("\"physical\""));
}

#[test]
fn seeded_property_bootstrap_and_margin_invariants_over_1000_trials() {
    let mut state: u64 = 0x5EED_4000_0000_0004;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..1_000 {
        let logits = [
            ((next_u64() % 1000) as f32) * 0.01 - 5.0,
            ((next_u64() % 1000) as f32) * 0.01 - 5.0,
            ((next_u64() % 1000) as f32) * 0.01 - 5.0,
        ];
        let t2 = Top2Logprob::from_logits(&logits);
        assert!(t2.margin_nats() >= 0.0 && t2.margin_nats().is_finite());

        let r = vec![
            0.5 + ((next_u64() % 100) as f64) * 0.01,
            0.5 + ((next_u64() % 100) as f64) * 0.01,
            0.5 + ((next_u64() % 100) as f64) * 0.01,
        ];
        let (med, lo, hi) = paired_bootstrap_median_ci(&r, 32, next_u64());
        assert!(lo <= med + 1e-12 && med <= hi + 1e-12);
    }
}
