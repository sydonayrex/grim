//! Lane C Task 5: tree verify exactness.
//!
//! - `tree_uniforms` must draw from ONE advancing RNG (the request RNG)
//!   instead of cloning it per draw, which made every uniform identical.
//! - `commit_tree` must refuse a non-BFS-prefix accepted path: it commits the
//!   first `emitted-1` BFS rows, which is only correct when the accepted path
//!   rows are exactly that prefix.

use grim_core::error::Error;
use grim_core::kv_cache::MockKvCache;
use grim_core::rng::SimpleRng;
use grim_core::session::{Inner, SessionT};
use grim_speculative::draft_tree::{path_is_bfs_prefix, DraftTree, DraftTreeNode, TreeVerification};
use grim_speculative::hooks;
use grim_tensor::Device;

/// BFS rows: 0 = child A (depth 0), 1 = child B (depth 0), 2 = A's child.
fn tree_with_two_children_at_depth1() -> DraftTree {
    DraftTree {
        nodes: vec![
            DraftTreeNode { token: 10, parent: None, depth: 0, log_mass: 0.0 },
            DraftTreeNode { token: 11, parent: None, depth: 0, log_mass: 0.0 },
            DraftTreeNode { token: 12, parent: Some(0), depth: 1, log_mass: 0.0 },
        ],
    }
}

#[test]
fn tree_uniforms_are_distinct() {
    let mut session = Inner::new(Device::Cpu);
    session.request_rng = Some(SimpleRng::new(7));
    let u = hooks::tree::tree_uniforms(&mut session, 8);
    assert_eq!(u.len(), 8);
    let mut s = u.clone();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s.dedup();
    assert_eq!(s.len(), 8, "clone-per-draw uniforms are all identical: {u:?}");
    assert!(u.iter().all(|x| (0.0..1.0).contains(x)));
}

#[test]
fn non_prefix_accepted_path_is_flagged() {
    let t = tree_with_two_children_at_depth1();
    assert!(path_is_bfs_prefix(&t, Some(0)));
    assert!(path_is_bfs_prefix(&t, None), "empty accepted path is a prefix");
    assert!(!path_is_bfs_prefix(&t, Some(1))); // accepted row 1 but row 0 not on path
    assert!(!path_is_bfs_prefix(&t, Some(2))); // path [0, 2] != prefix [0, 1]
}

#[test]
fn non_prefix_commit_is_refused_and_rolled_back() {
    let mut session = Inner::with_kv(Device::Cpu, Box::new(MockKvCache::new(1, 1)));
    for _ in 0..2 {
        session.kv_mut().unwrap().append_slot().unwrap();
    }
    let t = tree_with_two_children_at_depth1();

    // Accepted path [1] (one row): committing the first BFS row would keep the
    // wrong KV entry, so the commit must refuse and leave the cache untouched.
    let v = TreeVerification { best_node: Some(1), emitted_tokens: vec![11, 99] };
    let err = hooks::tree::commit_tree(&mut session, &t, &v).unwrap_err();
    match err {
        Error::Unimplemented(m) => assert!(m.contains("GRIM_SPEC_TREE"), "msg: {m}"),
        other => panic!("expected Unimplemented, got {other:?}"),
    }
    assert_eq!(
        session.kv_mut().unwrap().len(),
        2,
        "rollback must restore the pre-window length"
    );

    // Accepted path [0] is the BFS prefix: it commits normally.
    let ok = TreeVerification { best_node: Some(0), emitted_tokens: vec![10, 99] };
    hooks::tree::commit_tree(&mut session, &t, &ok).unwrap();
    assert_eq!(session.kv_mut().unwrap().len(), 3);
}

#[test]
fn a1b_tree_point_mass_marginal_exact_200k() {
    use grim_speculative::draft_tree::verify_tree_stochastic_point_mass;

    let tree = DraftTree {
        nodes: vec![DraftTreeNode {
            token: 1,
            parent: None,
            depth: 0,
            log_mass: 0.0,
        }],
    };
    let target_logits = vec![1.2f32, 0.7, -0.3, -1.1];
    let vocab = target_logits.len();
    let max_l = target_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = target_logits.iter().map(|&x| ((x - max_l) as f64).exp()).collect();
    let sum: f64 = exps.iter().sum();
    let p_true: Vec<f64> = exps.iter().map(|&e| e / sum).collect();

    let n_draws = 200_000usize;
    let mut counts = vec![0usize; vocab];
    let mut rng = SimpleRng::new(20261213);
    for _ in 0..n_draws {
        let u0 = rng.next_f32();
        let u1 = rng.next_f32();
        let v = verify_tree_stochastic_point_mass(&tree, &target_logits, &target_logits, vocab, &[u0, u1]);
        counts[v.emitted_tokens[0] as usize] += 1;
    }

    for (tok, &pt) in p_true.iter().enumerate() {
        let emp = counts[tok] as f64 / n_draws as f64;
        let se = (pt * (1.0 - pt) / n_draws as f64).sqrt();
        assert!(
            (emp - pt).abs() <= 5.0 * se,
            "tree point_mass marginal mismatch for tok {tok}: emp={emp:.5} true={pt:.5} se={se:.5}"
        );
    }
}
