//! T11 (plans/MTP-audit-im.md): the decode graph's multi-row refusal and the
//! MTP adapter's per-row verify guard must read the SAME predicate, so the two
//! cannot drift apart. The predicate lives in the model crate; the guard rule
//! is a pure fn here. Pinned by mutation (drop `n_tokens > 1` -> RED).

use grim_models_transformer::decode_graph::inkling2_multi_row_verify_refused_for;
use grim_speculative::inkling2_verify_guard_serves_per_row;

#[test]
fn per_row_guard_follows_the_graph_refusal_predicate() {
    let refused = inkling2_multi_row_verify_refused_for(None);
    assert!(refused, "default: multi-row verify is refused");
    assert!(inkling2_verify_guard_serves_per_row(4, refused));
    // A 1-row window is never the guard's to serve.
    assert!(!inkling2_verify_guard_serves_per_row(1, refused));
    assert!(!inkling2_verify_guard_serves_per_row(0, refused));
    // Opted back in: the guard stands down and the window is not split.
    let allowed = inkling2_multi_row_verify_refused_for(Some("1"));
    assert!(!inkling2_verify_guard_serves_per_row(4, allowed));
}
