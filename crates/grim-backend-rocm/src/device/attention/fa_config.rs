//! Per-arch FlashAttention launch config. RDNA has no cp.async, so it relies on
//! occupancy and Q-in-registers instead of software pipelining.

use crate::device::arch::is_rdna4;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct FaConfig {
    /// Block size for the v2/v1 fallback kernels only. They tile 64 query rows
    /// with 4 waves, so they need 128 threads on RDNA4. This is not a universal
    /// block size: the v3/v4 kernels derive `n_threads = q_per_kv * 32` from
    /// the GQA ratio themselves (`qkv_attention.rs:7189`).
    pub nthreads: u32,
    pub occupancy: u32,
    pub nstages: u32,
    pub q_in_reg: bool,
}

/// Largest power of two dividing `gqa_ratio`, capped at 16.
/// Minimises wasted compute on wide GQA rather than maximising mask reuse.
pub fn fa_ncols2(gcn_arch: &str, gqa_ratio: usize) -> usize {
    if !is_rdna4(gcn_arch) || gqa_ratio == 0 {
        return 1;
    }
    let mut n = 1;
    while n * 2 <= 16 && gqa_ratio % (n * 2) == 0 {
        n *= 2;
    }
    n
}

/// Launch config for a FlashAttention tile `ncols` columns wide. `nthreads` is
/// the v2/v1 fallback block size; see [`FaConfig::nthreads`].
pub fn fa_config(gcn_arch: &str, ncols: usize) -> FaConfig {
    if !is_rdna4(gcn_arch) {
        return FaConfig {
            nthreads: 64,
            occupancy: 1,
            nstages: 1,
            q_in_reg: false,
        };
    }
    // 64 threads for narrow tiles, 128 once the column block is wide.
    let nthreads = if ncols <= 16 { 64 } else { 128 };
    FaConfig {
        nthreads,
        occupancy: 2,
        nstages: 1,
        q_in_reg: true,
    }
}
