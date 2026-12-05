//! Wave cost model for choosing how many KV partitions a decode attention
//! launch should use.
//!
//! Decode attention is latency-bound: too few partitions leave the GPU
//! underfilled, too many pay the per-split prologue and the merge pass. The
//! model minimizes
//!
//! ```text
//! waves * (keys_per_split + PROLOGUE_KEYS) + MERGE_KEYS_PER_SPLIT * splits
//! ```
//!
//! where `waves = ceil(heads * batch * splits / (cu_count * blocks_per_cu))`.
//! The two constants are expressed in key-equivalents and are CALIBRATED by
//! the sweep in the attention harness, not guessed: a split's fixed cost is
//! real work (prologue, partial max/sum, partial write) independent of how
//! many keys it sees.
//!
//! This planner is a hypothesis generator: it is wired opt-in and adopted
//! only where an interleaved A/B beats the current heuristic.

/// Upper bound on partitions; the merge pass and the scratch buffers are
/// sized for this.
pub const MAX_SPLITS: usize = 64;

/// Key-equivalents of the fixed cost of one split (prologue, partial
/// max/sum, partial store). CALIBRATED - see the module docs.
pub const PROLOGUE_KEYS: f64 = 64.0;

/// Key-equivalents of the merge pass per split.
///
/// CALIBRATED with the sweep in `flash_decode` tests (nh=32, nkv=8, hd=128,
/// kv 1024 and 4096 on gfx1201): with 8 the model ties splits 8 and 16 at
/// kv=1024 while measurement shows 16 is 1.6x faster, so the merge is cheap.
pub const MERGE_KEYS_PER_SPLIT: f64 = 2.0;

/// Opt-in switch for using the planner instead of a fixed heuristic
/// (`GRIM_ATTN_PLANNER=1`). Adopted only where an interleaved A/B beats the
/// heuristic.
pub fn planner_enabled() -> bool {
    matches!(
        std::env::var("GRIM_ATTN_PLANNER").as_deref(),
        Ok("1") | Ok("true") | Ok("on")
    )
}

/// Inputs the planner needs. `kv_len` may be a capture-time bound (the graph
/// path keeps the live length on the device).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitPlanInputs {
    pub kv_len: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub batch: usize,
    pub cu_count: u32,
    /// Resident workgroups per CU for the attention kernel (from the
    /// residency model, or 1 when unknown).
    pub blocks_per_cu: u32,
}

/// Modeled cost of `splits` partitions.
fn split_cost(inp: &SplitPlanInputs, splits: usize) -> f64 {
    let ctas = (inp.heads.max(1) * inp.batch.max(1) * splits) as f64;
    let capacity = (inp.cu_count.max(1) * inp.blocks_per_cu.max(1)) as f64;
    let waves = (ctas / capacity).ceil().max(1.0);
    let keys = (inp.kv_len.max(1) as f64 / splits as f64).ceil();
    waves * (keys + PROLOGUE_KEYS) + MERGE_KEYS_PER_SPLIT * splits as f64
}

/// Choose a partition count: a power of two in `1..=min(MAX_SPLITS, kv_len)`
/// minimizing the modeled cost; ties go to the smaller split.
pub fn plan_kv_splits(inp: &SplitPlanInputs) -> usize {
    let max = MAX_SPLITS.min(inp.kv_len.max(1)).max(1);
    let mut best = 1usize;
    let mut best_cost = f64::INFINITY;
    let mut splits = 1usize;
    while splits <= max {
        let cost = split_cost(inp, splits);
        if cost < best_cost {
            best = splits;
            best_cost = cost;
        }
        splits *= 2;
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs(kv_len: usize, heads: usize, cu: u32) -> SplitPlanInputs {
        SplitPlanInputs {
            kv_len,
            heads,
            kv_heads: heads / 4,
            head_dim: 128,
            batch: 1,
            cu_count: cu,
            blocks_per_cu: 1,
        }
    }

    #[test]
    fn result_is_always_a_bounded_power_of_two() {
        for kv_len in [0usize, 1, 31, 32, 33, 255, 256, 4096, 100_000] {
            for heads in [1usize, 8, 32, 128] {
                for cu in [1u32, 32, 64, 192] {
                    let s = plan_kv_splits(&inputs(kv_len, heads, cu));
                    assert!(s.is_power_of_two(), "kv={kv_len} h={heads} cu={cu}: {s}");
                    assert!(s >= 1 && s <= MAX_SPLITS);
                    // Never more splits than there are keys to hand out.
                    assert!(s <= kv_len.max(1), "kv={kv_len} h={heads} cu={cu}: {s}");
                }
            }
        }
    }

    #[test]
    fn single_key_needs_a_single_split() {
        assert_eq!(plan_kv_splits(&inputs(1, 32, 64)), 1);
    }

    #[test]
    fn more_context_never_reduces_splits() {
        // With the parallelism fixed, a longer KV can only make splitting
        // more attractive.
        let mut prev = 0;
        for kv_len in (64..=65536).step_by(64) {
            let s = plan_kv_splits(&inputs(kv_len, 32, 64));
            assert!(
                s >= prev,
                "kv={kv_len}: splits went down ({prev} -> {s})"
            );
            prev = s;
        }
    }

    #[test]
    fn more_parallelism_never_reduces_splits() {
        // Splitting exists to fill the machine: with more CUs (fewer heads),
        // more partitions are needed, never fewer.
        let mut prev = 0;
        for cu in [8u32, 16, 32, 64, 128, 256] {
            let s = plan_kv_splits(&inputs(8192, 2, cu));
            assert!(s >= prev, "cu={cu}: splits went down ({prev} -> {s})");
            prev = s;
        }
        // ...and in this regime splitting is actually active.
        assert!(prev > 1, "expected multiple splits at high parallelism, got {prev}");
    }
}
