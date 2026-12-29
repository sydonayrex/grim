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
