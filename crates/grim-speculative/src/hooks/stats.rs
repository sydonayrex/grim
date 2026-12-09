//! Per-step speculative counters (`SpecStats`).

use grim_core::spec_stats::SpecStats;

/// Record one completed speculative step: `drafted` draft tokens proposed,
/// `accepted` of them accepted, `emitted` tokens emitted (accepted + bonus).
pub fn on_step(stats: &mut SpecStats, drafted: usize, accepted: usize, emitted: usize) {
    stats.steps += 1;
    stats.drafted += drafted as u64;
    stats.accepted += accepted as u64;
    stats.emitted += emitted as u64;
    let accepted = accepted.min(drafted);
    for pos in 0..drafted.min(stats.drafted_at.len()) {
        stats.drafted_at[pos] += 1;
        if pos < accepted {
            stats.accepted_at[pos] += 1;
        }
    }
}
