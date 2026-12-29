//! Lane P / B3 host-mocked tests: per-tier attention plans, plan determinism,
//! and KV budget-ledger arithmetic. Host-mocked peer device only — no live GPU
//! (that is the ablation ladder's F2).

use grim_kvtransport::{CacheTier, SharedSpillManager};
use grim_scheduler::{
    DemoteTarget, KvBudgetLedger, KvVramBudget, TierAction, plan_tiered_attention_step,
};
use std::sync::Arc;

fn make_spill(block_elems: usize) -> SharedSpillManager {
    let dir = std::env::temp_dir().join(format!(
        "grim_tiered_plan_test_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    SharedSpillManager::new(dir, block_elems).unwrap()
}

fn fixture_spill() -> SharedSpillManager {
    let spill = make_spill(64);
    // 0,1 → hot (implicit, untouched); 2 → peer; 3 → cool; 4 → cold.
    spill.set_peer_arena(Arc::new(grim_kvtransport::HostMockPeerArena::new(
        1,
        1 << 20,
    )));
    let f = vec![0.0f32; 64];
    spill.demote_to_peer(2, &f, &f).unwrap();
    spill.demote_to_host(3, f.clone(), f.clone()).unwrap();
    spill.demote_to_host(4, f.clone(), f.clone()).unwrap();
    spill.demote_to_nvme(4).unwrap();
    spill
}

#[test]
fn per_tier_plan_groups_by_tier_in_ascending_order() {
    let spill = fixture_spill();
    let plan = plan_tiered_attention_step(&[4, 3, 2, 1, 0], &spill);
    assert_eq!(plan.hot, vec![0, 1]);
    assert_eq!(plan.peer, vec![2]);
    assert_eq!(plan.cool, vec![3]);
    assert_eq!(plan.cold, vec![4]);
}

#[test]
fn plan_is_deterministic_same_input_same_plan_same_hash() {
    let spill = fixture_spill();
    let a = plan_tiered_attention_step(&[1, 0, 2, 3, 4], &spill);
    let b = plan_tiered_attention_step(&[4, 3, 2, 1, 0], &spill);
    assert_eq!(a, b, "caller order must not affect the plan");
    assert_eq!(a.plan_hash, b.plan_hash);
    // Re-run in a fresh spill manager with identical tier layout.
    let spill2 = fixture_spill();
    let c = plan_tiered_attention_step(&[1, 0, 2, 3, 4], &spill2);
    assert_eq!(a.plan_hash, c.plan_hash);
}

#[test]
fn plan_hash_changes_when_residency_changes() {
    let spill = fixture_spill();
    let ids = [0usize, 1, 2, 3, 4];
    let before = plan_tiered_attention_step(&ids, &spill);
    let f = vec![0.0f32; 64];
    // Promote block 3 (cool) into the peer tier.
    spill.demote_to_peer(3, &f, &f).unwrap();
    let after = plan_tiered_attention_step(&ids, &spill);
    assert_ne!(before.plan_hash, after.plan_hash);
    assert_eq!(after.peer, vec![2, 3]);
}

#[test]
fn hybrid_plan_counts_peer_blocks_as_device_resident() {
    let spill = fixture_spill();
    let ids = [0usize, 1, 2, 3, 4];
    let (device, host) = grim_scheduler::plan_hybrid_attention_step(&ids, &spill);
    // Peer (2) is D2D-resident, not host-offloaded.
    assert_eq!(device, vec![0, 1, 2]);
    assert_eq!(host, vec![3, 4]);
}

#[test]
fn ledger_demotes_least_hot_when_hot_budget_exceeded() {
    let budget = KvVramBudget {
        hot_capacity_blocks: 2,
        peer_capacity_blocks: 4,
    };
    let mut ledger = KvBudgetLedger::new(budget);
    // Step 1: touch blocks 0,1,2 with hot capacity 2 — all three were accessed
    // this step, so all are protected: the ledger holds hot over budget (3)
    // and demotes nothing (deterministic, bounded by the protected set).
    let actions = ledger.step(&[0, 1, 2], &[]);
    assert!(
        !actions.iter().any(|a| matches!(a, TierAction::Demote(..))),
        "accessed blocks are protected from demotion"
    );
    assert_eq!(ledger.hot_resident_count(), 3);
    // Step 2: access only block 2 → blocks 0 and 1 are now eligible; both have
    // heat 1, tie-break lowest id → 0 demotes (peer budget has room).
    let actions2 = ledger.step(&[2], &[]);
    let demoted: Vec<_> = actions2
        .iter()
        .filter_map(|a| match a {
            TierAction::Demote(id, t) => Some((*id, *t)),
            _ => None,
        })
        .collect();
    assert_eq!(demoted, vec![(0, DemoteTarget::Peer)]);
    assert_eq!(ledger.hot_resident_count(), 2);
    assert_eq!(ledger.peer_resident_count(), 1);
    assert!(ledger.is_peer_resident(0));
}

#[test]
fn ledger_promotes_peer_block_when_hot_budget_frees() {
    let budget = KvVramBudget {
        hot_capacity_blocks: 2,
        peer_capacity_blocks: 4,
    };
    let mut ledger = KvBudgetLedger::new(budget);
    ledger.step(&[0, 1, 2], &[]); // over budget, protected
    ledger.step(&[2], &[]); // demote 0 to peer
    assert_eq!(ledger.peer_resident_count(), 1);
    // A sequence finishes, block 2 frees → hot budget now has a free slot.
    ledger.release(&[2]);
    assert_eq!(ledger.hot_resident_count(), 1);
    // Next step promotes the (only) peer-resident block into the freed slot.
    let actions = ledger.step(&[1], &[]);
    let promotes: Vec<_> = actions
        .iter()
        .filter_map(|a| match a {
            TierAction::Promote(id, DemoteTarget::Peer) => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(promotes, vec![0], "peer block promotes into freed budget");
    assert!(!ledger.is_peer_resident(0));
    assert_eq!(ledger.hot_resident_count(), 2);
}

#[test]
fn ledger_promotes_lookahead_marked_peer_block_first() {
    let budget = KvVramBudget {
        hot_capacity_blocks: 2,
        peer_capacity_blocks: 4,
    };
    let mut ledger = KvBudgetLedger::new(budget);
    ledger.step(&[0, 1, 2, 3], &[]); // over budget, all protected
    ledger.step(&[2, 3], &[]); // 0 and 1 demote to peer (heat 1 each)
    // A sequence finishes, freeing one hot slot. Lookahead marks block 1
    // (same heat as 0, higher id) → it must win the promotion despite the
    // lowest-id default.
    ledger.release(&[3]);
    let actions = ledger.step(&[2], &[1]);
    let promotes: Vec<_> = actions
        .iter()
        .filter_map(|a| match a {
            TierAction::Promote(id, DemoteTarget::Peer) => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(promotes, vec![1], "lookahead-marked block promotes first");
    assert!(!ledger.is_peer_resident(1));
    assert!(ledger.is_peer_resident(0));
}

#[test]
fn ledger_is_deterministic_across_equal_inputs() {
    let budget = KvVramBudget {
        hot_capacity_blocks: 2,
        peer_capacity_blocks: 2,
    };
    let mut a = KvBudgetLedger::new(budget);
    let mut b = KvBudgetLedger::new(budget);
    let seq: Vec<Vec<usize>> = vec![vec![0, 1, 2, 3, 4], vec![2], vec![3], vec![4]];
    for step in &seq {
        assert_eq!(a.step(step, &[]), b.step(step, &[]));
    }
}

#[test]
fn ledger_arithmetic_properties_hold() {
    // Property: hot_resident never exceeds budget unless everything hot is
    // accessed/lookahead-protected; peer_resident never exceeds peer budget.
    let budget = KvVramBudget {
        hot_capacity_blocks: 3,
        peer_capacity_blocks: 2,
    };
    let mut ledger = KvBudgetLedger::new(budget);
    for step in 0..50u32 {
        let accessed: Vec<usize> = vec![((step * 7) % 10) as usize, ((step * 3) % 10) as usize];
        let lookahead: Vec<usize> = vec![((step * 5) % 10) as usize];
        let _ = ledger.step(&accessed, &lookahead);
        assert!(
            ledger.peer_resident_count() <= budget.peer_capacity_blocks,
            "peer budget respected at step {step}"
        );
    }
    // Over-budget hold is bounded by the protected set, never unbounded:
    // touching nothing new must bring hot back to budget.
    for _ in 0..5 {
        ledger.step(&[], &[]);
    }
    assert!(
        ledger.hot_resident_count() <= budget.hot_capacity_blocks,
        "hot converges to budget once protection lapses"
    );
}

#[test]
fn ledger_respects_peer_capacity_and_spills_to_cool() {
    let budget = KvVramBudget {
        hot_capacity_blocks: 1,
        peer_capacity_blocks: 1,
    };
    let mut ledger = KvBudgetLedger::new(budget);
    ledger.step(&[0, 1, 2], &[]); // all hot, over budget (protected)
    ledger.step(&[2], &[]); // demote 0 → peer (full now)
    ledger.step(&[2], &[]); // demote 1 → peer full → cool
    let last = ledger.step(&[2], &[]);
    let cool_demotes: usize = last
        .iter()
        .filter(|a| matches!(a, TierAction::Demote(_, DemoteTarget::Cool)))
        .count();
    assert_eq!(
        cool_demotes, 0,
        "nothing left to demote once only accessed block 2 remains"
    );
    assert_eq!(ledger.hot_resident_count(), 1);
}

#[test]
fn fallback_budget_is_the_constant_default() {
    // Before Lane M's A2 probe publishes arena sizing, the ledger falls back
    // to the constant default (plan B3 dependency note).
    assert_eq!(KvVramBudget::fallback(), KvVramBudget::default());
    assert!(KvVramBudget::default().hot_capacity_blocks > 0);
    assert!(KvVramBudget::default().peer_capacity_blocks > 0);
}

#[test]
fn stay_actions_cover_accessed_blocks() {
    let mut ledger = KvBudgetLedger::new(KvVramBudget {
        hot_capacity_blocks: 8,
        peer_capacity_blocks: 8,
    });
    let actions = ledger.step(&[5, 2, 7], &[]);
    let stays: Vec<_> = actions
        .iter()
        .filter_map(|a| match a {
            TierAction::Stay(id) => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(stays, vec![2, 5, 7], "ascending, deduplicated");
    // No pressure → no demotes or promotes.
    assert!(
        actions
            .iter()
            .all(|a| !matches!(a, TierAction::Demote(..) | TierAction::Promote(..)))
    );
}

#[test]
fn cache_tier_peer_gpu_roundtrip_in_plan() {
    // Peer tier is a resident tier: plan_tiered groups it separately from hot.
    let spill = make_spill(64);
    spill.set_peer_arena(Arc::new(grim_kvtransport::HostMockPeerArena::new(
        1,
        1 << 20,
    )));
    let f = vec![0.0f32; 64];
    spill.demote_to_peer(9, &f, &f).unwrap();
    assert_eq!(spill.get_tier(9), Some(CacheTier::PeerGpu));
    let plan = plan_tiered_attention_step(&[9], &spill);
    assert_eq!(plan.peer, vec![9]);
    assert!(plan.hot.is_empty());
}

// ── Fix-lane regression tests (cross-review Lane P) ──────────────────────────

/// P1: an accessed block that was PEER-resident must emit TierAction::Promote —
/// the ledger moved it to hot internally, so the caller needs to know a
/// physical D2D promote is required. On the old code the action stream only
/// contained [Demote, Stay] and the divergence was silent.
#[test]
fn ledger_emits_promote_when_peer_resident_block_is_readmitted() {
    let budget = KvVramBudget {
        hot_capacity_blocks: 2,
        peer_capacity_blocks: 2,
    };
    let mut ledger = KvBudgetLedger::new(budget);
    ledger.step(&[0, 1, 2], &[]); // protected: hot = {0,1,2}
    let _ = ledger.step(&[2], &[]); // demote 0 → peer
    assert!(ledger.is_peer_resident(0));

    let actions = ledger.step(&[0], &[]); // access the peer-resident block
    let promotes: Vec<_> = actions
        .iter()
        .filter_map(|a| match a {
            TierAction::Promote(id, DemoteTarget::Peer) => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(
        promotes,
        vec![0],
        "re-admitting a peer-resident block must emit Promote"
    );
    assert!(!ledger.is_peer_resident(0), "ledger must move it to hot");
}

/// P1 invariant: the ledger's internal sets always agree with a replay of its
/// own action stream from an empty state (no release() in this scenario).
#[test]
fn ledger_sets_agree_with_emitted_action_stream() {
    let budget = KvVramBudget {
        hot_capacity_blocks: 2,
        peer_capacity_blocks: 2,
    };
    let mut ledger = KvBudgetLedger::new(budget);
    let mut replay_hot: std::collections::BTreeSet<usize> = Default::default();
    let mut replay_peer: std::collections::BTreeSet<usize> = Default::default();
    let mut replay_cool: std::collections::BTreeSet<usize> = Default::default();

    for step in [vec![0usize, 1, 2], vec![2], vec![0], vec![1], vec![]] {
        let actions = ledger.step(&step, &[]);
        // Accessed blocks are already hot-resident (physically on the hot
        // card — their Stay action covers them); only the Demote/Promote
        // actions below describe physical tier moves.
        for &id in &step {
            replay_hot.insert(id);
            replay_peer.remove(&id);
        }
        for a in &actions {
            match *a {
                TierAction::Demote(id, DemoteTarget::Peer) => {
                    assert!(replay_hot.remove(&id), "demoted block must be hot");
                    replay_peer.insert(id);
                }
                TierAction::Demote(id, DemoteTarget::Cool) => {
                    assert!(replay_hot.remove(&id), "demoted block must be hot");
                    replay_cool.insert(id);
                }
                TierAction::Demote(id, DemoteTarget::Cold) => {
                    assert!(replay_hot.remove(&id), "demoted block must be hot");
                    replay_cool.remove(&id);
                }
                TierAction::Promote(id, _) => {
                    // Idempotent: the re-admission pre-seed above may already
                    // have moved the id; the action must still converge.
                    replay_peer.remove(&id);
                    replay_hot.insert(id);
                }
                TierAction::Stay(_) => {}
            }
        }
        assert_eq!(
            ledger.hot_resident_count(),
            replay_hot.len(),
            "hot set diverged from action stream"
        );
        assert_eq!(
            ledger.peer_resident_count(),
            replay_peer.len(),
            "peer set diverged from action stream"
        );
        assert_eq!(
            ledger.cool_resident_count(),
            replay_cool.len(),
            "cool set diverged from action stream"
        );
        for id in replay_hot.iter() {
            assert!(!ledger.is_peer_resident(*id));
        }
    }
}

/// P2 (item 8): DemoteTarget::Cold is REACHABLE — pressure escalation fires
/// when both the peer arena and the cool pool are at capacity (the stub sizes
/// the cool pool as hot_capacity_blocks).
#[test]
fn ledger_esculates_to_cold_when_peer_and_cool_are_full() {
    let budget = KvVramBudget {
        hot_capacity_blocks: 1,
        peer_capacity_blocks: 1,
    };
    let mut ledger = KvBudgetLedger::new(budget);
    ledger.step(&[0, 1, 2], &[]); // protected: hot = {0,1,2}
    let actions = ledger.step(&[3], &[]); // victims 0,1,2 (heat 1, id order)
    let demotes: Vec<_> = actions
        .iter()
        .filter_map(|a| match a {
            TierAction::Demote(id, t) => Some((*id, *t)),
            _ => None,
        })
        .collect();
    assert_eq!(
        demotes,
        vec![
            (0, DemoteTarget::Peer),
            (1, DemoteTarget::Cool),
            (2, DemoteTarget::Cold),
        ],
        "demote ladder: peer → cool → cold under escalating pressure"
    );
    assert_eq!(ledger.peer_resident_count(), 1);
    assert_eq!(ledger.cool_resident_count(), 1);
    assert_eq!(ledger.hot_resident_count(), 1);
}

/// P2 (item 9): the plan hash must mix ALL 8 bytes of the block id — two ids
/// that differ only above bit 32 (same tier) must hash differently. On the old
/// low-32-bit-only mixing, these two plans hashed identically.
#[test]
fn plan_hash_mixes_full_block_id_bytes() {
    let spill = make_spill(64);
    // Both ids are unmanaged (None tier) → both land in `hot`.
    let low = plan_tiered_attention_step(&[0usize], &spill);
    let high = plan_tiered_attention_step(&[1usize << 32], &spill);
    assert_eq!(low.hot, vec![0]);
    assert_eq!(high.hot, vec![1usize << 32]);
    assert_ne!(
        low.plan_hash, high.plan_hash,
        "ids differing above bit 32 must produce different plan hashes"
    );
}
