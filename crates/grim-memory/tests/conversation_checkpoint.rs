//! CPU-only tests for astrum P10 conversation checkpoint cache.
use grim_memory::conversation_checkpoint::{
    budget_derived_cadence, CheckpointKind, ConversationCheckpointCache,
};

#[test]
fn save_restore_prefix_and_byte_equal() {
    let mut c = ConversationCheckpointCache::new(4);
    let key = vec![1u32, 2, 3, 4];
    let state = vec![0xAAu8, 0xBB, 0xCC, 0xDD];
    c.save(key.clone(), state.clone(), vec![10, 11]);

    // mutate tokens beyond boundary (extend) -> prefix still matches
    let mut tokens = key.clone();
    tokens.extend_from_slice(&[5, 6, 7]);
    let r = c.restore_if_prefix_matches(&tokens).expect("prefix hit");
    assert_eq!(r.key, key);
    assert_eq!(r.state_bytes, state, "recurrent state must be byte-equal");
    assert_eq!(r.kv_block_ids, vec![10, 11]);
}

#[test]
fn prefix_mismatch_returns_none() {
    let mut c = ConversationCheckpointCache::new(4);
    c.save(vec![1, 2, 3], vec![9, 9], vec![]);
    assert!(c.restore_if_prefix_matches(&[1, 2, 4, 5]).is_none());
    assert!(c.restore_if_prefix_matches(&[9, 9, 9]).is_none());
}

#[test]
fn cap_evicts_oldest_lru() {
    let mut c = ConversationCheckpointCache::new(4);
    for i in 0u32..5 {
        c.save(vec![i, 100], vec![i as u8], vec![i as usize]);
    }
    assert_eq!(c.len(), 4);
    // oldest (i=0) evicted
    assert!(c.restore_if_prefix_matches(&[0, 100, 9]).is_none());
    // newest still present
    assert!(c.restore_if_prefix_matches(&[4, 100, 9]).is_some());
}

#[test]
fn restore_marks_mru_and_longest_prefix_wins() {
    let mut c = ConversationCheckpointCache::new(4);
    c.save(vec![1, 2], vec![1], vec![]);
    c.save(vec![1, 2, 3, 4], vec![2], vec![]);
    // tokens match both prefixes; longest wins
    let r = c.restore_if_prefix_matches(&[1, 2, 3, 4, 9]).unwrap();
    assert_eq!(r.key, vec![1, 2, 3, 4]);
    assert_eq!(r.state_bytes, vec![2]);
}

#[test]
fn exact_key_resave_refreshes_without_growing() {
    let mut c = ConversationCheckpointCache::new(4);
    c.save(vec![7, 8], vec![1], vec![]);
    c.save(vec![7, 8], vec![2], vec![42]);
    assert_eq!(c.len(), 1);
    let r = c.restore_if_prefix_matches(&[7, 8]).unwrap();
    assert_eq!(r.state_bytes, vec![2]);
    assert_eq!(r.kv_block_ids, vec![42]);
}
// ===========================================================================
// T2.3: byte budgets for host checkpoint pools + budget-derived cadence
// ===========================================================================

#[test]
fn byte_budget_bounds_resident_checkpoints_across_sessions() {
    let mut c = ConversationCheckpointCache::with_byte_budget(64, 1000);
    for i in 0..500u32 {
        // Each entry is ~176 bytes; 500 would be ~88 KB unbounded.
        c.save(vec![i; 20], vec![0u8; 64], vec![i as usize; 4]);
        assert!(
            c.resident_bytes() <= 1000,
            "byte budget exceeded after {i} saves: {} > 1000",
            c.resident_bytes()
        );
    }
    assert!(!c.is_empty(), "budget must not evict everything");
    assert!(c.len() <= 64);
}

#[test]
fn byte_budget_keeps_high_value_checkpoint_over_recent_small_ones() {
    let mut c = ConversationCheckpointCache::with_byte_budget(4, 600);
    c.save_with_kind((0..100).collect(), vec![1u8; 64], vec![], CheckpointKind::Signature);
    for i in 0..20u32 {
        c.save_with_kind(vec![1000 + i; 4], vec![2u8; 64], vec![], CheckpointKind::Other);
    }
    assert!(c.resident_bytes() <= 600);
    let restored = c
        .restore_if_prefix_matches(&(0..110).collect::<Vec<u32>>())
        .expect("long Signature checkpoint must survive a burst of small Others");
    assert_eq!(restored.key.len(), 100);
}

#[test]
fn cadence_is_derived_from_the_byte_budget() {
    // 100 MB budget, 10 MB per checkpoint -> 10 fit over 32k -> 3277 -> 4096.
    assert_eq!(budget_derived_cadence(100 << 20, 10 << 20, 32768, 2048), 4096);
    // A tiny budget degrades to one checkpoint per window, never to zero/panic.
    assert_eq!(budget_derived_cadence(1, 1 << 20, 32768, 2048), 32768);
    // A huge budget bottoms out at the granularity.
    assert_eq!(budget_derived_cadence(usize::MAX / 2, 1, 32768, 128), 128);
    // Zero window -> granularity.
    assert_eq!(budget_derived_cadence(100, 10, 0, 128), 128);
    // Zero budget -> whole window.
    assert_eq!(budget_derived_cadence(0, 10, 8192, 2048), 8192);
}

#[test]
fn cadence_never_overflows_on_extreme_inputs() {
    // raw = usize::MAX with granularity 2: the rounding multiply would wrap.
    assert_eq!(budget_derived_cadence(1, 1, usize::MAX, 2), usize::MAX);
}
