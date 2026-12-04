//! Launch geometry helpers. No arithmetic changes: tile order and K tile width only.

/// K-quant super-block size. Scales are stored once per 256 weights.
pub const KQUANT_SUPERBLOCK: u32 = 256;

/// Grouped CTA ordering. Consecutive pids sweep `group_m` rows of the M axis
/// before advancing N, so a run of CTAs reuses the same weight rows in L2.
pub fn swizzle_tile(pid: u32, grid_m: u32, grid_n: u32, group_m: u32) -> (u32, u32) {
    if group_m <= 1 || grid_m == 0 || grid_n == 0 {
        let n = if grid_n == 0 { 0 } else { pid % grid_n };
        let m = if grid_n == 0 { 0 } else { pid / grid_n };
        return (m, n);
    }
    let tiles_per_group = group_m * grid_n;
    let group = pid / tiles_per_group;
    let first_m = group * group_m;
    let group_rows = (grid_m - first_m).min(group_m);
    let idx = pid % tiles_per_group;
    let m = first_m + idx % group_rows;
    let n = idx / group_rows;
    (m, n)
}

/// Round `block_k` up to a super-block multiple for K-quant types only.
pub fn align_k_to_superblock(block_k: u32, type_tag: &str) -> u32 {
    let is_kquant = matches!(type_tag, "q2_k" | "q3_k" | "q4_k" | "q5_k" | "q6_k");
    if !is_kquant || block_k == 0 {
        return block_k;
    }
    block_k.div_ceil(KQUANT_SUPERBLOCK) * KQUANT_SUPERBLOCK
}
