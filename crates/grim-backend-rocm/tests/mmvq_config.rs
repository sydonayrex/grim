use grim_backend_rocm::device::mmvq_config::{mmvq_max_batch, mmvq_nwarps};

#[test]
fn rdna4_uses_eight_warps_for_simple_vecdot_types() {
    for t in [
        "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q2_k", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq4_xs",
    ] {
        assert_eq!(mmvq_nwarps("gfx1201", t), 8, "{t}");
    }
}

#[test]
fn rdna4_keeps_one_warp_for_complex_types() {
    for t in ["q3_k", "iq2_xs", "iq2_s", "iq3_xs", "iq3_s"] {
        assert_eq!(mmvq_nwarps("gfx1201", t), 1, "{t}");
    }
}

#[test]
fn unknown_type_or_arch_is_conservative() {
    assert_eq!(mmvq_nwarps("gfx1201", "q9_k"), 1);
    assert_eq!(mmvq_nwarps("gfx0000", "q4_k"), 1);
    assert_eq!(mmvq_nwarps("", "q4_k"), 1);
}

#[test]
fn moe_batch_caps_match_upstream() {
    assert_eq!(mmvq_max_batch("gfx1201", "iq1_s"), 7);
    assert_eq!(mmvq_max_batch("gfx1201", "q4_0"), 7);
    assert_eq!(mmvq_max_batch("gfx1201", "q5_k"), 5);
    assert_eq!(mmvq_max_batch("gfx1201", "q6_k"), 5);
    assert_eq!(mmvq_max_batch("gfx1201", "iq4_xs"), 5);
    assert_eq!(mmvq_max_batch("gfx1201", "q4_k"), 4);
    // Non-MoE / unknown -> no cap.
    assert_eq!(mmvq_max_batch("gfx1201", "q8_0"), 0);
}

/// M-MMVQ-01: collapsing the RDNA4 eight-warp whitelist to one warp makes
/// this fail.
#[test]
fn mutation_mmvq_01_eight_warp_whitelist_is_detected() {
    assert_eq!(mmvq_nwarps("gfx1201", "q4_k"), 8);
    assert_ne!(mmvq_nwarps("gfx1201", "q4_k"), 1);
}
