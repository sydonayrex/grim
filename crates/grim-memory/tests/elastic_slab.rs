//! TDD tests for WS-5b: `ElasticSlabPool` idle weight deactivation + Conflict #2 guard.

use grim_memory::elastic_slab::{ElasticSlabPool, ReclaimOutcome, SlabKind};
use std::time::{Duration, Instant};

#[test]
fn idle_weight_reclaimed_while_kv_state_slab_preserved() {
    let mut pool = ElasticSlabPool::new(Duration::from_secs(10), Duration::from_secs(5));
    let w = pool.register("m1", SlabKind::Weight, 1024 * 1024 * 1024, true);
    let s = pool.register("m1", SlabKind::State, 64 * 1024 * 1024, false);

    let later = Instant::now() + Duration::from_secs(20);
    assert_eq!(
        pool.try_reclaim_one(w, later),
        ReclaimOutcome::Reclaimed {
            bytes: 1024 * 1024 * 1024
        }
    );
    assert_eq!(
        pool.try_reclaim_one(s, later),
        ReclaimOutcome::SkippedStatePreserved
    );
    assert_eq!(pool.resident_bytes(SlabKind::Weight), 0);
    assert_eq!(pool.resident_bytes(SlabKind::State), 64 * 1024 * 1024);
}

#[test]
fn conflict2_guard_blocks_detach_when_pinned_or_live_graph() {
    let mut pool = ElasticSlabPool::new(Duration::from_secs(1), Duration::from_secs(1));
    let w = pool.register("m1", SlabKind::Weight, 512, false);
    let later = Instant::now() + Duration::from_secs(5);

    // Pinned -> must refuse.
    pool.pin(w);
    assert_eq!(pool.try_reclaim_one(w, later), ReclaimOutcome::SkippedPinned);

    // Unpinned, no stable VA, graph not invalidated -> must refuse.
    pool.unpin(w);
    assert_eq!(
        pool.try_reclaim_one(w, later),
        ReclaimOutcome::SkippedLiveGraph
    );

    // After graph invalidation -> safe to reclaim.
    pool.mark_graph_invalidated(w);
    assert_eq!(
        pool.try_reclaim_one(w, later),
        ReclaimOutcome::Reclaimed { bytes: 512 }
    );
}
