//! Task 7: decode step ledger - per-stage math, the opt-in env gate, the
//! recorder ring and the go/no-go aggregation.
//!
//! The wrapper call sites that fill a `StepLedger` per step need the frozen
//! `speculative_wrapper.rs`; the request is in `docs/mtp_interface_requests.md`.
//! This file covers everything that can be tested without it.

use grim_speculative::hooks::ledger::{self, LedgerSummary, Recorder, Stage, StepLedger};

fn sample() -> StepLedger {
    StepLedger {
        base_ms: 0.0,
        draft_ms: 3.0,
        verify_ms: 24.0,
        accept_ms: 1.5,
        commit_ms: 1.0,
        sync_ms: 0.5,
        wall_ms: 30.5,
    }
}

#[test]
fn covered_frac_and_percentages() {
    let l = sample();
    assert!((l.covered_frac() - 30.0 / 30.5).abs() < 1e-9);
    assert!((l.pct(Stage::Accept) - 100.0 * 1.5 / 30.5).abs() < 1e-9);
    assert_eq!(l.stage_ms(Stage::Verify), 24.0);
}

#[test]
fn covered_frac_is_zero_for_zero_wall() {
    let l = StepLedger::default();
    assert_eq!(l.covered_frac(), 0.0);
    assert_eq!(l.pct(Stage::Draft), 0.0);
}

#[test]
fn env_gate_is_opt_in_only() {
    assert!(!ledger::enabled_from(None));
    assert!(!ledger::enabled_from(Some("")));
    assert!(!ledger::enabled_from(Some("0")));
    assert!(!ledger::enabled_from(Some("true")));
    assert!(ledger::enabled_from(Some("1")));
}

#[test]
fn recorder_keeps_steps_until_drained() {
    let mut rec = Recorder::default();
    assert!(rec.drain().is_empty());
    rec.record(sample());
    rec.record(StepLedger {
        verify_ms: 1.0,
        wall_ms: 2.0,
        ..Default::default()
    });
    let got = rec.drain();
    assert_eq!(got.len(), 2);
    assert_eq!(got[0], sample());
    assert!(rec.drain().is_empty());
}

#[test]
fn summary_aggregates_stage_percentages() {
    let samples = vec![
        sample(),
        StepLedger {
            base_ms: 0.0,
            draft_ms: 1.0,
            verify_ms: 10.0,
            accept_ms: 1.0,
            commit_ms: 1.0,
            sync_ms: 1.0,
            wall_ms: 14.0,
        },
    ];
    let s = LedgerSummary::from_samples(&samples).unwrap();
    assert_eq!(s.steps, 2);
    assert!((s.wall_ms_mean - 22.25).abs() < 1e-9);
    assert!((s.verify_ms_mean - 17.0).abs() < 1e-9);
    assert!((s.verify_pct - 100.0 * 34.0 / 44.5).abs() < 1e-9);
    assert!((s.draft_pct - 100.0 * 4.0 / 44.5).abs() < 1e-9);
    assert!((s.accept_pct - 100.0 * 2.5 / 44.5).abs() < 1e-9);
    assert!((s.commit_pct - 100.0 * 2.0 / 44.5).abs() < 1e-9);
    assert!((s.sync_pct - 100.0 * 1.5 / 44.5).abs() < 1e-9);
    // Nearest-rank p50 over [30/30.5, 1.0].
    assert!((s.covered_frac_p50 - 30.0 / 30.5).abs() < 1e-9);
    // Task 8 go/no-go ratio: verify time over a plain M=1 step.
    assert!((s.verify_over_plain(8.0) - 17.0 / 8.0).abs() < 1e-9);
    assert_eq!(s.verify_over_plain(0.0), 0.0);
    assert!(LedgerSummary::from_samples(&[]).is_none());
}

#[test]
fn sync_ms_is_zero_on_cpu() {
    // No device sync is ever issued for a CPU target, flag or not.
    assert_eq!(ledger::sync_ms(&grim_tensor::Device::Cpu), 0.0);
}
