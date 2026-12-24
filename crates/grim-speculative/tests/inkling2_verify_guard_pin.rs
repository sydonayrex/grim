//! T11 (plans/MTP-audit-im.md): the decode graph's multi-row refusal and the
//! MTP adapter's per-row verify guard must read the SAME predicate, so the two
//! cannot drift apart. The predicate lives in the model crate; the guard rule
//! is a pure fn here. Pinned by mutation (drop `n_tokens > 1` -> RED).
//!
//! Contract since the 2026-12-23 default flip: multi-row verify is ALLOWED by
//! default (parity gate green, rel 0.000e0); `GRIM_INKLING2_PAD_REPLAY=0` opts
//! out to per-row verify, and only then does the guard serve rows itself.

use grim_models_transformer::decode_graph::inkling2_multi_row_verify_refused_for;
use grim_speculative::inkling2_verify_guard_serves_per_row;

#[test]
fn per_row_guard_follows_the_graph_refusal_predicate() {
    let default = inkling2_multi_row_verify_refused_for(None);
    assert!(!default, "default: multi-row verify is allowed");
    // With verify allowed the guard stands down for any window.
    assert!(!inkling2_verify_guard_serves_per_row(4, default));
    assert!(!inkling2_verify_guard_serves_per_row(1, default));
    assert!(!inkling2_verify_guard_serves_per_row(0, default));
    // Opted out: the guard serves the multi-row window one row at a time.
    let refused = inkling2_multi_row_verify_refused_for(Some("0"));
    assert!(refused, "GRIM_INKLING2_PAD_REPLAY=0 refuses multi-row verify");
    assert!(inkling2_verify_guard_serves_per_row(4, refused));
    // A 1-row window is never the guard's to serve, even when refused.
    assert!(!inkling2_verify_guard_serves_per_row(1, refused));
}
