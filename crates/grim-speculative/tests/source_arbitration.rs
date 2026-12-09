//! CPU-only tests for Task 10 suffix-vs-MTP source arbitration.
//!
//! `choose_source` is the pure E[tokens]/ms decision core; `hooks::source::pick`
//! is the frozen seam adapter the wrapper calls. `DraftSource::Suffix` stays a
//! unit variant on purpose: `speculative_wrapper.rs` matches it as
//! `DraftSource::Suffix` and is frozen, so the suffix window length `k` is an
//! input to the arbitration, not carried in the returned source.
use grim_speculative::draft_policy::{DraftSource, VerifyCost, choose_source};
use grim_speculative::hooks;

#[test]
fn long_match_beats_mtp_and_short_match_does_not() {
    let c = VerifyCost {
        base_ms: 30.0,
        per_row_ms: 1.5,
    };
    assert_eq!(choose_source(0.7, 8, &c), DraftSource::Suffix);
    assert_eq!(choose_source(0.7, 1, &c), DraftSource::Mtp);
}

#[test]
fn margin_keeps_plain_when_gain_is_small() {
    let c = VerifyCost {
        base_ms: 30.0,
        per_row_ms: 30.0,
    };
    assert_eq!(choose_source(0.05, 0, &c), DraftSource::None);
}

#[test]
fn no_suffix_below_the_drafter_min_match() {
    let c = VerifyCost {
        base_ms: 10.0,
        per_row_ms: 0.5,
    };
    for k in 0..3 {
        assert_ne!(
            choose_source(0.9, k, &c),
            DraftSource::Suffix,
            "suffix needs a >=3 token match, got k={k}"
        );
    }
}

#[test]
fn zero_acceptance_never_pays_for_suffix_rows() {
    let c = VerifyCost {
        base_ms: 30.0,
        per_row_ms: 1.5,
    };
    // With p=0 a draft chain adds no expected tokens but costs rows.
    assert_ne!(choose_source(0.0, 8, &c), DraftSource::Suffix);
}

#[test]
fn expensive_rows_prefer_the_shorter_mtp_window() {
    // MTP still beats plain (1.9/50 > 1.05/30) but 8 suffix rows do not.
    let c = VerifyCost {
        base_ms: 30.0,
        per_row_ms: 20.0,
    };
    assert_eq!(choose_source(0.9, 8, &c), DraftSource::Mtp);
}

#[test]
fn degenerate_cost_model_falls_back_to_availability() {
    // The wrapper passes `VerifyCost::default()` today; no cost model means the
    // arbitration must reproduce the legacy availability gate.
    let c = VerifyCost::default();
    assert_eq!(choose_source(0.5, 4, &c), DraftSource::Suffix);
    assert_eq!(choose_source(0.5, 0, &c), DraftSource::Mtp);
}

/// One sequential test owns all env mutation in this binary (tests run in
/// parallel threads; no other test here reads these variables).
#[test]
fn pick_legacy_when_off_and_arbitrated_when_on() {
    // SAFETY: single-threaded env mutation within this test; see doc comment.
    unsafe {
        std::env::remove_var("GRIM_SPEC_ARBITRATE");
    }
    let c = VerifyCost::default();
    // Legacy gate: suffix only when no MTP draft is pending and the step is greedy.
    assert_eq!(hooks::source::pick(false, true, &c), DraftSource::Suffix);
    assert_eq!(hooks::source::pick(true, true, &c), DraftSource::Mtp);
    assert_eq!(hooks::source::pick(false, false, &c), DraftSource::Mtp);
    assert_eq!(hooks::source::pick(true, false, &c), DraftSource::Mtp);

    // SAFETY: as above.
    unsafe {
        std::env::set_var("GRIM_SPEC_ARBITRATE", "1");
    }
    // Expensive verify rows: neither MTP nor suffix beats plain decode.
    let expensive = VerifyCost {
        base_ms: 30.0,
        per_row_ms: 30.0,
    };
    assert_eq!(
        hooks::source::pick(false, true, &expensive),
        DraftSource::None
    );
    // Cheap rows: the suffix candidate is still worth drafting.
    let cheap = VerifyCost {
        base_ms: 30.0,
        per_row_ms: 1.5,
    };
    assert_eq!(
        hooks::source::pick(false, true, &cheap),
        DraftSource::Suffix
    );
    // A pending MTP draft is never suppressed at this seam (the wrapper keeps it).
    assert_eq!(
        hooks::source::pick(true, true, &expensive),
        DraftSource::Mtp
    );

    // SAFETY: as above.
    unsafe {
        std::env::remove_var("GRIM_SPEC_ARBITRATE");
    }
}
