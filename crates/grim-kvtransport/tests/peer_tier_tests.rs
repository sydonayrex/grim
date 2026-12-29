//! Lane P / B1 host-mocked tests for the peer-GPU KV tier (`CacheTier::PeerGpu`).
//! No live GPU here — the host-mock arena implements the full event-chained
//! copy protocol so ordering and slot-state semantics are asserted without a
//! device. Live D2D validation is the ablation ladder's F2 rung.

use grim_kvtransport::{
    CacheTier, HostMockPeerArena, LocalSpillManager, PeerCopyPhase, PeerKvArena, SharedSpillManager,
};
use std::sync::Arc;

const BLOCK_ELEMS: usize = 64; // per-tensor element count (k and v each BLOCK_ELEMS)
const BLOCK_BYTES: usize = BLOCK_ELEMS * 4;

fn mock_arena(capacity_blocks: usize) -> Arc<HostMockPeerArena> {
    Arc::new(HostMockPeerArena::new(1, capacity_blocks * 2 * BLOCK_BYTES))
}

fn make_manager() -> LocalSpillManager {
    let dir = std::env::temp_dir().join(format!(
        "grim_peer_tier_test_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    LocalSpillManager::new(dir, BLOCK_ELEMS).unwrap()
}

fn sample_block(seed: u32) -> (Vec<f32>, Vec<f32>) {
    let k: Vec<f32> = (0..BLOCK_ELEMS).map(|i| (i as f32) + seed as f32).collect();
    let v: Vec<f32> = (0..BLOCK_ELEMS).map(|i| (i as f32) - seed as f32).collect();
    (k, v)
}

#[test]
fn demote_to_peer_sets_tier_and_round_trips() {
    let mut mgr = make_manager();
    mgr.set_peer_arena(mock_arena(4));
    let (k, v) = sample_block(7);
    mgr.demote_to_peer(42, &k, &v).unwrap();
    assert_eq!(mgr.get_tier(42), Some(CacheTier::PeerGpu));
    let (rk, rv) = mgr.retrieve_from_peer(42).unwrap().unwrap();
    assert_eq!(rk, k, "K must round-trip bit-exact through the peer arena");
    assert_eq!(rv, v, "V must round-trip bit-exact through the peer arena");
    // Non-destructive: still in the peer tier after retrieval.
    assert_eq!(mgr.get_tier(42), Some(CacheTier::PeerGpu));
}

#[test]
fn demote_to_peer_without_arena_errors() {
    let mut mgr = make_manager();
    let (k, v) = sample_block(1);
    let err = mgr.demote_to_peer(1, &k, &v).unwrap_err();
    assert!(format!("{err}").contains("no peer arena attached"));
}

#[test]
fn demote_to_peer_validates_block_elems() {
    let mut mgr = make_manager();
    mgr.set_peer_arena(mock_arena(4));
    let err = mgr
        .demote_to_peer(1, &vec![0.0; BLOCK_ELEMS - 1], &vec![0.0; BLOCK_ELEMS])
        .unwrap_err();
    assert!(format!("{err}").contains("length mismatch"));
}

#[test]
fn peer_arena_enforces_capacity() {
    let mut mgr = make_manager();
    mgr.set_peer_arena(mock_arena(1)); // one block fits
    let (k, v) = sample_block(2);
    mgr.demote_to_peer(1, &k, &v).unwrap();
    let err = mgr.demote_to_peer(2, &k, &v).unwrap_err();
    assert!(format!("{err}").contains("over capacity"));
    assert_eq!(
        mgr.get_tier(2),
        None,
        "failed demote must not commit a tier"
    );
}

#[test]
fn peer_arena_accounting_and_release() {
    let arena = mock_arena(2);
    let mut mgr = make_manager();
    mgr.set_peer_arena(arena.clone());
    let (k, v) = sample_block(3);
    mgr.demote_to_peer(1, &k, &v).unwrap();
    assert_eq!(mgr.peer_used_bytes(), 2 * BLOCK_BYTES);
    assert_eq!(arena.free_bytes(), 2 * BLOCK_BYTES);
    // Slot handle reports peer ordinal and byte size.
    let handle = arena.slot_handle(1).unwrap();
    assert_eq!(handle.device_ordinal(), 1);
    assert_eq!(handle.byte_size(), 2 * BLOCK_BYTES);
    mgr.evict(1);
    assert_eq!(mgr.peer_used_bytes(), 0);
    assert!(arena.slot_handle(1).is_none());
}

#[test]
fn demote_to_peer_is_exclusive_per_block() {
    let mut mgr = make_manager();
    mgr.set_peer_arena(mock_arena(4));
    // A block in HostRam moves to PeerGpu; host copy is dropped.
    let (k, v) = sample_block(4);
    mgr.demote_to_host(5, k.clone(), v.clone()).unwrap();
    mgr.demote_to_peer(5, &k, &v).unwrap();
    assert_eq!(mgr.get_tier(5), Some(CacheTier::PeerGpu));
    // Generic retrieve dispatches to the peer tier automatically.
    let (rk, rv) = mgr.retrieve(5).unwrap().unwrap();
    assert_eq!(rk, k);
    assert_eq!(rv, v);
    assert_eq!(mgr.get_tier(5), Some(CacheTier::PeerGpu));
}

#[test]
fn event_chained_copy_phase_order() {
    let arena = mock_arena(1);
    let mut mgr = make_manager();
    mgr.set_peer_arena(arena.clone());
    let (k, v) = sample_block(9);
    mgr.demote_to_peer(10, &k, &v).unwrap();
    let mut out = vec![0u8; 2 * BLOCK_BYTES];
    arena.retrieve(10, &mut out).unwrap();
    let phases = arena.phases();
    // demote (5 phases) + retrieve (5 phases), in the documented order:
    // pin metadata -> record producer event -> async copy -> consumer wait -> commit.
    let expected: Vec<PeerCopyPhase> = [
        PeerCopyPhase::PinControlMetadata,
        PeerCopyPhase::RecordProducerEvent,
        PeerCopyPhase::AsyncPeerCopy,
        PeerCopyPhase::ConsumerWaitEvent,
        PeerCopyPhase::CommitSlotState,
    ]
    .into_iter()
    .cycle()
    .take(10)
    .collect();
    assert_eq!(phases, expected);
}

#[test]
fn producer_events_are_unique_and_receipt_committed() {
    let arena = mock_arena(2);
    let mut mgr = make_manager();
    mgr.set_peer_arena(arena.clone());
    let (k, v) = sample_block(11);
    mgr.demote_to_peer(1, &k, &v).unwrap();
    mgr.demote_to_peer(2, &k, &v).unwrap();
    let mut out = vec![0u8; 2 * BLOCK_BYTES];
    let r1 = arena.retrieve(1, &mut out).unwrap();
    let r2 = arena.retrieve(2, &mut out).unwrap();
    assert!(r1.committed && r2.committed);
    assert_ne!(
        r1.producer_event, r2.producer_event,
        "each copy gets its own side-stream producer event"
    );
}

#[test]
fn shared_manager_peer_tier_end_to_end() {
    let dir = std::env::temp_dir().join(format!(
        "grim_peer_tier_shared_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let shared = SharedSpillManager::new(dir, BLOCK_ELEMS).unwrap();
    shared.set_peer_arena(mock_arena(4));
    let (k, v) = sample_block(13);
    shared.demote_to_peer(77, &k, &v).unwrap();
    assert_eq!(shared.get_tier(77), Some(CacheTier::PeerGpu));
    let (rk, rv) = shared.retrieve_from_peer(77).unwrap().unwrap();
    assert_eq!(rk, k);
    assert_eq!(rv, v);
    // Generic retrieve dispatches to the peer arm too.
    let (rk2, rv2) = shared.retrieve(77).unwrap().unwrap();
    assert_eq!(rk2, k);
    assert_eq!(rv2, v);
    assert_eq!(shared.get_tier(77), Some(CacheTier::PeerGpu));
    shared.evict(77);
    assert_eq!(shared.get_tier(77), None);
    assert_eq!(shared.peer_used_bytes(), 0);
}

#[test]
fn peer_arena_replaces_older_slot_in_place() {
    let arena = mock_arena(1);
    let mut mgr = make_manager();
    mgr.set_peer_arena(arena);
    let (k, v) = sample_block(15);
    mgr.demote_to_peer(1, &k, &v).unwrap();
    let k2: Vec<f32> = k.iter().map(|x| x + 100.0).collect();
    let v2: Vec<f32> = v.iter().map(|x| x + 100.0).collect();
    // Re-demoting the same block overwrites its slot without doubling usage.
    mgr.demote_to_peer(1, &k2, &v2).unwrap();
    assert_eq!(mgr.peer_used_bytes(), 2 * BLOCK_BYTES);
    let (rk, rv) = mgr.retrieve_from_peer(1).unwrap().unwrap();
    assert_eq!(rk, k2);
    assert_eq!(rv, v2);
}

#[test]
fn retrieve_from_peer_returns_none_for_other_tiers() {
    let mut mgr = make_manager();
    mgr.set_peer_arena(mock_arena(4));
    let (k, v) = sample_block(17);
    mgr.demote_to_host(3, k.clone(), v.clone()).unwrap();
    assert!(mgr.retrieve_from_peer(3).unwrap().is_none());
    assert!(mgr.retrieve_from_peer(99).unwrap().is_none());
}

#[test]
fn nvme_demote_then_peer_demote_transitions() {
    let mut mgr = make_manager();
    mgr.set_peer_arena(mock_arena(4));
    let (k, v) = sample_block(19);
    mgr.demote_to_host(8, k.clone(), v.clone()).unwrap();
    mgr.demote_to_nvme(8).unwrap();
    assert_eq!(mgr.get_tier(8), Some(CacheTier::NvMe));
    mgr.demote_to_peer(8, &k, &v).unwrap();
    assert_eq!(mgr.get_tier(8), Some(CacheTier::PeerGpu));
    assert!(
        mgr.retrieve_from_peer(8).unwrap().is_some(),
        "peer tier wins once committed"
    );
}

// ── Fix-lane regression tests (cross-review Lane P) ──────────────────────────

/// P0: demote_to_peer → demote_to_host must release the arena slot. On the
/// old code peer_used_bytes never dropped (permanent slot leak).
#[test]
fn demote_to_peer_then_host_releases_peer_slot() {
    let mut mgr = make_manager();
    mgr.set_peer_arena(mock_arena(4));
    let (k, v) = sample_block(21);
    mgr.demote_to_peer(1, &k, &v).unwrap();
    assert_eq!(mgr.peer_used_bytes(), 2 * BLOCK_BYTES);
    mgr.demote_to_host(1, k.clone(), v.clone()).unwrap();
    assert_eq!(
        mgr.peer_used_bytes(),
        0,
        "leaving the peer tier must release the arena slot"
    );
    assert_eq!(mgr.get_tier(1), Some(CacheTier::HostRam));
}

/// P0: the promote_from_peer seam — tier returns to Gpu, the peer slot is
/// released, and the data round-trips so the caller can write it to hot.
#[test]
fn promote_from_peer_releases_slot_and_returns_data() {
    let mut mgr = make_manager();
    mgr.set_peer_arena(mock_arena(4));
    let (k, v) = sample_block(23);
    mgr.demote_to_peer(2, &k, &v).unwrap();
    let (rk, rv) = mgr.promote_from_peer(2).unwrap().expect("promoted data");
    assert_eq!(rk, k);
    assert_eq!(rv, v);
    assert_eq!(mgr.get_tier(2), Some(CacheTier::Gpu));
    assert_eq!(mgr.peer_used_bytes(), 0);
    // Non-peer ids promote to Ok(None), not an error.
    assert!(mgr.promote_from_peer(999).unwrap().is_none());
}

/// P0: demote_to_peer → evict releases the slot (any tier, not just
/// evict-while-PeerGpu via the tier map).
#[test]
fn evict_after_peer_demote_releases_slot() {
    let mut mgr = make_manager();
    mgr.set_peer_arena(mock_arena(4));
    let (k, v) = sample_block(25);
    mgr.demote_to_peer(3, &k, &v).unwrap();
    mgr.evict(3);
    assert_eq!(mgr.peer_used_bytes(), 0);
}

/// P0: a full demote → promote → re-demote cycle must succeed with correct
/// accounting (the slot released by the promote must be reusable).
#[test]
fn re_demote_after_promote_succeeds() {
    let mut mgr = make_manager();
    mgr.set_peer_arena(mock_arena(1)); // single-slot arena
    let (k, v) = sample_block(27);
    mgr.demote_to_peer(4, &k, &v).unwrap();
    mgr.promote_from_peer(4).unwrap().unwrap();
    assert_eq!(mgr.peer_used_bytes(), 0);
    mgr.demote_to_peer(4, &k, &v).unwrap();
    assert_eq!(mgr.get_tier(4), Some(CacheTier::PeerGpu));
    assert_eq!(mgr.peer_used_bytes(), 2 * BLOCK_BYTES);
}

/// P0 fix 3: an uncommitted receipt must be a hard error in every build —
/// no tier change, no phase pollution past the commit point.
#[test]
fn uncommitted_receipt_fails_demote_without_tier_change() {
    use grim_core::error::Result;
    use grim_kvtransport::{PeerBufferHandle, PeerCopyPhase, PeerCopyReceipt};

    /// Mock backend that copies like the host mock but always reports an
    /// UNCOMMITTED receipt (a broken commit-phase implementation).
    struct UncommittedArena(HostMockPeerArena);
    impl PeerKvArena for UncommittedArena {
        fn ordinal(&self) -> i32 {
            self.0.ordinal()
        }
        fn capacity_bytes(&self) -> usize {
            self.0.capacity_bytes()
        }
        fn used_bytes(&self) -> usize {
            self.0.used_bytes()
        }
        fn slot_handle(&self, id: usize) -> Option<Arc<dyn PeerBufferHandle>> {
            self.0.slot_handle(id)
        }
        fn demote(&self, id: usize, src: &[u8]) -> Result<PeerCopyReceipt> {
            let mut r = self.0.demote(id, src)?;
            r.committed = false;
            Ok(r)
        }
        fn retrieve(&self, id: usize, dst: &mut [u8]) -> Result<PeerCopyReceipt> {
            self.0.retrieve(id, dst)
        }
        fn release(&self, id: usize) -> Result<bool> {
            self.0.release(id)
        }
        fn phases(&self) -> Vec<PeerCopyPhase> {
            self.0.phases()
        }
    }

    let arena = std::sync::Arc::new(UncommittedArena(HostMockPeerArena::new(
        1,
        4 * 2 * BLOCK_BYTES,
    )));
    let mut mgr = make_manager();
    mgr.set_peer_arena(arena);
    let (k, v) = sample_block(29);
    let err = mgr.demote_to_peer(5, &k, &v).expect_err("must fail loud");
    assert!(
        format!("{err}").contains("uncommitted"),
        "error must name the uncommitted receipt: {err}"
    );
    assert_eq!(
        mgr.get_tier(5),
        None,
        "uncommitted demote must not book a PeerGpu tier"
    );
    assert_eq!(
        mgr.peer_used_bytes(),
        2 * BLOCK_BYTES,
        "slot bytes reserved"
    );
}

/// P2 fix 7 (PROBE6): replacing the arena releases the old arena's slots for
/// PeerGpu-tier blocks.
#[test]
fn set_peer_arena_replacement_releases_old_arena_slots() {
    let old = mock_arena(4);
    let mut mgr = make_manager();
    mgr.set_peer_arena(old.clone());
    let (k, v) = sample_block(31);
    mgr.demote_to_peer(6, &k, &v).unwrap();
    mgr.set_peer_arena(mock_arena(4));
    assert_eq!(
        old.used_bytes(),
        0,
        "replaced arena must not keep booked slots"
    );
    assert_eq!(
        mgr.peer_used_bytes(),
        0,
        "new arena starts empty; peer residency is invalidated"
    );
    assert_eq!(
        mgr.get_tier(6),
        None,
        "tier reset: the bytes lived in the replaced arena"
    );
}

/// P2 fix 6: demote_to_peer clears stale NVMe entries and files (no tier
/// desync, no orphan spill files).
#[test]
fn demote_to_peer_clears_stale_nvme_entries_and_files() {
    let dir = std::env::temp_dir().join(format!(
        "grim_peer_tier_nvme_clear_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut mgr = LocalSpillManager::new(dir.clone(), BLOCK_ELEMS).unwrap();
    mgr.set_peer_arena(mock_arena(4));
    let (k, v) = sample_block(33);
    mgr.demote_to_host(7, k.clone(), v.clone()).unwrap();
    mgr.demote_to_nvme(7).unwrap();
    let nvme_path = dir.join("kv_block_7.bin");
    assert!(nvme_path.exists());
    mgr.demote_to_peer(7, &k, &v).unwrap();
    assert_eq!(mgr.get_tier(7), Some(CacheTier::PeerGpu));
    assert!(
        !nvme_path.exists(),
        "stale NVMe spill file must be deleted, not orphaned"
    );
    assert!(
        mgr.retrieve_from_peer(7).unwrap().is_some(),
        "peer tier remains the live copy"
    );
}

/// P2 fix 5: re-demoting the same id with a SMALLER payload must keep
/// used_bytes correct (the old `delta - old_len` arithmetic underflowed the
/// capacity check and could corrupt used_bytes).
#[test]
fn mock_arena_re_demote_with_smaller_payload_keeps_accounting() {
    let arena = HostMockPeerArena::new(1, 1024);
    arena.demote(1, &[0u8; 512]).unwrap();
    assert_eq!(arena.used_bytes(), 512);
    arena.demote(1, &[0u8; 128]).unwrap();
    assert_eq!(
        arena.used_bytes(),
        128,
        "re-demote with a smaller payload replaces, not accumulates"
    );
    arena.demote(1, &[0u8; 900]).unwrap();
    assert_eq!(arena.used_bytes(), 900);
}
