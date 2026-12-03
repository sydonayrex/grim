//! Mutation-killing numerical tests for WS-3a FlashState Bayesian prior ordering
//! and `DivergenceSignatureRing` exact boundary conditions.

use grim_memory::{CheckpointKind, ConversationCheckpointCache, DivergenceSignatureRing};

#[test]
fn mutation_kill_flashstate_prior_ordering_at_equal_length() {
    // At equal key length (100), Signature (prior 0.9) > MsgStart (0.5) > EndUbatch (0.3) > Other (0.2).
    let mut cache = ConversationCheckpointCache::new(1);
    cache.save_with_kind((0..100).collect(), vec![1], vec![], CheckpointKind::Other);
    cache.save_with_kind((100..200).collect(), vec![2], vec![], CheckpointKind::EndUbatch);
    // EndUbatch must beat Other.
    assert!(cache.restore_if_prefix_matches(&(100..210).collect::<Vec<_>>()).is_some());

    cache.save_with_kind((200..300).collect(), vec![3], vec![], CheckpointKind::Signature);
    // Signature must beat EndUbatch.
    assert!(cache.restore_if_prefix_matches(&(200..310).collect::<Vec<_>>()).is_some());
}

#[test]
fn mutation_kill_divergence_ring_exact_boundary_len() {
    let mut ring = DivergenceSignatureRing::new(4, 4);
    // common = 2, prev.len() = 6 -> common + sig_len == 6 == prev.len() (must still learn!).
    // Kills `common + sig_len < prev.len()` mutation.
    let prev = [1, 2, 10, 11, 12, 13];
    let curr = [1, 2, 99, 10, 11, 12, 13];
    ring.observe_prompt_pair(&prev, &curr);
    assert_eq!(ring.find_split_points(&curr), vec![3]);
}
