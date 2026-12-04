use grim_backend_rocm::kernels::tile_geometry::{
    KQUANT_SUPERBLOCK, align_k_to_superblock, swizzle_tile,
};
use std::collections::HashSet;

#[test]
fn swizzle_is_a_bijection_over_the_grid() {
    for (gm, gn) in [(1, 1), (3, 5), (8, 8), (17, 13)] {
        let mut seen = HashSet::new();
        for pid in 0..gm * gn {
            let (m, n) = swizzle_tile(pid, gm, gn, 8);
            assert!(m < gm && n < gn, "out of range: {m},{n}");
            assert!(seen.insert((m, n)), "duplicate tile: {m},{n}");
        }
        assert_eq!(seen.len() as u32, gm * gn);
    }
}

#[test]
fn swizzle_groups_consecutive_ctas_on_the_same_weight_column() {
    // With group_m = 8, the first 8 CTAs sweep one group of M rows, so they
    // share a single N (weight) column tile - the L2 reuse the swizzle exists
    // for. Within the group the M rows are distinct.
    let ns: Vec<u32> = (0..8).map(|pid| swizzle_tile(pid, 64, 64, 8).1).collect();
    assert_eq!(
        ns.iter().collect::<HashSet<_>>().len(),
        1,
        "n values: {ns:?}"
    );
    let ms: Vec<u32> = (0..8).map(|pid| swizzle_tile(pid, 64, 64, 8).0).collect();
    assert_eq!(ms, (0..8).collect::<Vec<_>>(), "m values: {ms:?}");
}

#[test]
fn swizzle_is_identity_when_group_is_one() {
    for pid in 0..64 {
        let (m, n) = swizzle_tile(pid, 8, 8, 1);
        assert_eq!((m, n), (pid / 8, pid % 8));
    }
}

#[test]
fn kquant_block_k_is_superblock_aligned() {
    for tag in ["q4_k", "q5_k", "q6_k", "q2_k", "q3_k"] {
        for bk in [32, 64, 128, 160, 256, 512] {
            let a = align_k_to_superblock(bk, tag);
            assert_eq!(a % KQUANT_SUPERBLOCK, 0, "{tag} bk={bk} -> {a}");
            assert!(a >= bk, "{tag} bk={bk} -> {a}");
        }
    }
}

#[test]
fn non_kquant_and_unknown_tags_are_unchanged() {
    for tag in ["q8_0", "f16", "iq4_xs", "unknown"] {
        for bk in [32, 64, 160] {
            assert_eq!(align_k_to_superblock(bk, tag), bk, "{tag} bk={bk}");
        }
    }
}

#[test]
fn alignment_is_idempotent() {
    for tag in ["q4_k", "q6_k"] {
        let once = align_k_to_superblock(160, tag);
        assert_eq!(align_k_to_superblock(once, tag), once);
    }
}

/// M-SWZ-01: dropping the group offset makes this fail.
#[test]
fn mutation_swz_01_group_locality_is_detected() {
    // Group g starts at M row g * group_m. Without the `first_m +` offset every
    // group collapses onto rows 0..group_m, so group 1 would read 0 instead of 8.
    let group_size = 8 * 64;
    for g in 0..4u32 {
        let (m, _) = swizzle_tile(g * group_size, 64, 64, 8);
        assert_eq!(m, g * 8, "group {g} must start at its own M row");
    }
}

/// M-ALIGN-01: returning block_k unchanged makes this fail.
#[test]
fn mutation_align_01_superblock_rounding_is_detected() {
    assert_eq!(align_k_to_superblock(160, "q4_k"), 256);
    assert_ne!(align_k_to_superblock(160, "q4_k"), 160);
}
