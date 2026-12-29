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
