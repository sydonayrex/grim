//! D5 (plans/MTP-audit-im.md): `inkling2_rollback_mn` rewinds slot lengths
//! host-side with a monotone clamp and ignores its `keep` argument. The rule
//! lives in a pure fn so it is testable without a device or a graph.

use grim_models_transformer::inkling2_loop::Inkling2Loop;

#[test]
fn rollback_len_only_ever_shrinks() {
    // Above the target: rewind to it.
    assert_eq!(Inkling2Loop::inkling2_rollback_len(12, 5), 5);
    // At the target: unchanged.
    assert_eq!(Inkling2Loop::inkling2_rollback_len(5, 5), 5);
    // Below the target (never grows back a discarded row).
    assert_eq!(Inkling2Loop::inkling2_rollback_len(3, 5), 3);
    // Edges.
    assert_eq!(Inkling2Loop::inkling2_rollback_len(0, 0), 0);
    assert_eq!(Inkling2Loop::inkling2_rollback_len(9, 0), 0);
}
