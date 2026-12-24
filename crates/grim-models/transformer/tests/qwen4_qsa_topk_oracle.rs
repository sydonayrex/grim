//! B3 CPU oracle for the QSA device top-k selection.
//!
//! Pins the pure helpers the device path uses (`qsa_topk_block_ids`,
//! `qsa_expand_blocks_to_cells`) against a naive sort oracle and against the
//! host `select_compression_indices` keep set. The device kernel
//! (`grim_qsa_topk_select`) implements the same rule as
//! `top_k_cells_device_reference`; these tests make the equivalence falsifiable
//! without a GPU. GPU parity of the kernel itself stays with the
//! `#[ignore]`d backend tests.

use grim_models_transformer::qwen4exp_flash_next::{qsa_expand_blocks_to_cells, qsa_topk_block_ids};
use grim_models_transformer::qwen4exp_qsa::select_compression_indices;

/// Naive oracle: filter finite scores, sort by (score desc, id asc), truncate.
/// `top_k_cells_device_reference` (the kernel's host mirror) must produce the
/// same SET (both ascending).
fn naive_topk(scores: &[f32], width: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len())
        .filter(|&i| scores[i].is_finite())
        .collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
    order.truncate(width);
    order
}

#[test]
fn ties_go_to_the_lower_block_id() {
    let scores = vec![5.0f32, 9.0, 9.0, 1.0];
    assert_eq!(qsa_topk_block_ids(&scores, 4, 2), vec![1, 2]);
}

#[test]
fn neg_inf_blocks_are_never_selected() {
    let scores = vec![f32::NEG_INFINITY, 3.0, f32::NEG_INFINITY, 1.0];
    assert_eq!(qsa_topk_block_ids(&scores, 4, 3), vec![1, 3]);
    assert_eq!(qsa_topk_block_ids(&scores, 4, 10), vec![1, 3], "width clamps to what is finite");
}

#[test]
fn complete_prefix_only() {
    // Blocks beyond `complete` are outside the causal limit: invisible.
    let scores = vec![1.0f32, 9.0, 8.0, 7.0];
    assert_eq!(qsa_topk_block_ids(&scores, 2, 4), vec![1, 0]);
    assert_eq!(qsa_topk_block_ids(&scores, 0, 4), Vec::<usize>::new());
}

#[test]
fn matches_the_naive_oracle_on_random_inputs() {
    let mut seed = 0xB3C0DEu64;
    let mut rnd = |n: usize| -> usize {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 33) as usize % n
    };
    for case in 0..64 {
        let n = 1 + rnd(64);
        let width = rnd(n + 2);
        let scores: Vec<f32> = (0..n)
            .map(|_| match rnd(6) {
                0 => f32::NEG_INFINITY,
                // Plenty of ties: the tie rule is the interesting part.
                _ => (rnd(8) as f32) * 0.125,
            })
            .collect();
        let complete = rnd(n + 1);
        let got = qsa_topk_block_ids(&scores, complete, width);
        let want = naive_topk(&scores[..complete], width);
        assert_eq!(got, want, "case {case}: scores={scores:?} complete={complete} width={width}");
        // Invariants: unique, within the scored prefix. (The device rule emits
        // per tie group in ascending id order but groups in score order, so the
        // id list is NOT globally ascending; the final CELL selections are
        // sorted by `qsa_expand_blocks_to_cells`.)
        for w in got.windows(2) {
            assert!(w[0] != w[1], "selection must be unique");
        }
        assert!(got.iter().all(|&i| i < complete.max(1)));
    }
}

#[test]
fn expansion_equals_select_compression_indices() {
    let mut seed = 0x51EEDu64;
    let mut rnd = |n: usize| -> usize {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 33) as usize % n
    };
    for case in 0..40 {
        let n_kv = 200 + rnd(300);
        let r = 1 + rnd(4);
        let q_pos = rnd(n_kv);
        let kv_len = n_kv.min(q_pos + 1 + rnd(2));
        let n_blocks = n_kv.div_ceil(r) + 1;
        let blk_of: Vec<i32> = (0..n_kv)
            .map(|c| if rnd(7) == 0 { -1 } else { (c / r) as i32 })
            .collect();
        let scores: Vec<f32> = (0..n_blocks)
            .map(|_| match rnd(5) {
                0 => f32::NEG_INFINITY,
                _ => (rnd(100) as f32) * 0.01,
            })
            .collect();
        let top_k = 4 * (1 + rnd(6));
        let complete = ((q_pos + 1) / r).min(scores.len());
        let host = select_compression_indices(&scores, &blk_of, q_pos, n_kv, kv_len, r, top_k);
        let blocks = qsa_topk_block_ids(&scores, complete, top_k / r.max(1));
        let dev = qsa_expand_blocks_to_cells(&blocks, &blk_of, q_pos, n_kv, kv_len, r, complete);
        assert_eq!(
            dev, host,
            "case {case}: n_kv={n_kv} r={r} q_pos={q_pos} kv_len={kv_len} top_k={top_k}"
        );
    }
}

#[test]
fn zero_block_budget_selects_only_the_tail() {
    let r = 4usize;
    let blk_of: Vec<i32> = (0..10).map(|c| (c / r) as i32).collect();
    let sel = qsa_expand_blocks_to_cells(&[], &blk_of, 9, 10, 10, r, 2);
    assert_eq!(sel, vec![8, 9], "top_k < r: only the incomplete tail");
}

// Mutation-proof harness note: flipping the tie rule (`a.cmp(b)` ->
// `b.cmp(a)`) in the underlying reference or the tail range (`complete*r` ->
// `complete*r - 1`) must turn `ties_go_to_the_lower_block_id` /
// `zero_block_budget_selects_only_the_tail` / the random-oracle sweep red.
