//! Device-side QSA top-k selection (`grim_qsa_topk_select`, WS2a T2.2).
//!
//! Replaces the host round-trip in `Qwen38FlashNext`'s full-attention layers:
//! the indexer scores are already on the device, and today they are copied to
//! the host, sorted, truncated and uploaded again - two synchronizes per layer
//! and ungraphable. This kernel selects on the device and writes the selected
//! cell ids straight into the buffer the attention mask consumes.
//!
//! Selection is EXACT against the host reference
//! (`crate::qwen4exp_qsa::top_k_cells`): rank by score descending, ties by
//! lower cell id, and `-inf` cells (no complete block, unobserved block, or the
//! future) are never selected. The kernel finds the k-th largest score by
//! binary search on the order-preserving float key, then emits every cell above
//! the threshold plus the first of the equal group in ascending cell order.
//! The CPU oracle test lives beside the host reference in `qwen4exp_qsa.rs`.
//!
//! Registration: `src/kernels/mod.rs` (`pub mod qsa_select;`) and the launcher
//! in `device/attention/attention_ops.rs` belong to WS1, so this lane filed a
//! contract request instead of editing them. Until then this module is not
//! compiled; Phase 4 (GPU sweep) runs the parity check at 4K/32K.

/// HIP-C source for `grim_qsa_topk_select`.
///
/// One block per query row. `scores` is `[rows, n]` f32 (cell scores, `-inf`
/// for non-candidates); `out_idx` is `[rows, width]` u32 and `out_count` is
/// `[rows]` i32. Selected ids are written ascending. `blockDim.x` must be a
/// power of two `<= 256` (shared-memory reduction width).
pub const KERNEL_SOURCE: &str = r#"
#define GRIM_QSA_MAX_THREADS 256

// Order-preserving float -> u32 key for every non-NaN value (including -inf).
__device__ __forceinline__ unsigned int grim_qsa_key(float f) {
    unsigned int b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Block-wide sum; `red` must hold blockDim.x entries.
__device__ __forceinline__ unsigned int grim_qsa_block_sum(unsigned int v, unsigned int* red) {
    red[threadIdx.x] = v;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
        __syncthreads();
    }
    unsigned int total = red[0];
    __syncthreads();
    return total;
}

// Exclusive prefix sum of `v` over the block (Hillis-Steele, in place in `red`).
__device__ __forceinline__ unsigned int grim_qsa_block_exscan(unsigned int v, unsigned int* red) {
    red[threadIdx.x] = v;
    __syncthreads();
    for (int off = 1; off < (int)blockDim.x; off <<= 1) {
        unsigned int prev = (threadIdx.x >= off) ? red[threadIdx.x - off] : 0u;
        __syncthreads();
        red[threadIdx.x] += prev;
        __syncthreads();
    }
    unsigned int incl = red[threadIdx.x];
    __syncthreads();
    return incl - v;
}

extern "C" __global__ void grim_qsa_topk_select(
    const float* __restrict__ scores,
    unsigned int* __restrict__ out_idx,
    int* __restrict__ out_count,
    int n, int width)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const float* __restrict__ s = scores + (long)row * n;
    unsigned int* __restrict__ o = out_idx + (long)row * width;

    __shared__ unsigned int s_red[GRIM_QSA_MAX_THREADS];

    if (width <= 0 || n <= 0) {
        if (tid == 0) out_count[row] = 0;
        return;
    }
    const int w = width < n ? width : n;
    // -inf bit pattern, no <math.h> macro dependency in device code.
    const unsigned int k_neg_inf = grim_qsa_key(__uint_as_float(0xFF800000u));

    // Largest threshold `thr` in (k_neg_inf, UINT_MAX] with count(key >= thr) >= w.
    // count is non-increasing in thr. If even the lowest selectable key has
    // count < w, the search settles on k_neg_inf + 1 and the emit pass caps at w.
    unsigned int a = k_neg_inf + 1u;
    unsigned int b = 0xFFFFFFFFu;
    for (int iter = 0; iter < 32 && a < b; ++iter) {
        unsigned int mid = a + (b - a + 1u) / 2u;
        unsigned int c = 0;
        for (int i = tid; i < n; i += nt) {
            c += (grim_qsa_key(s[i]) >= mid) ? 1u : 0u;
        }
        if (grim_qsa_block_sum(c, s_red) >= (unsigned int)w) a = mid; else b = mid - 1u;
    }
    const unsigned int thr = a;

    // Count the strictly-above group (always selected) and the equal group.
    unsigned int above = 0, eq = 0;
    for (int i = tid; i < n; i += nt) {
        unsigned int k = grim_qsa_key(s[i]);
        above += (k > thr) ? 1u : 0u;
        eq += (k == thr) ? 1u : 0u;
    }
    const unsigned int total_above = grim_qsa_block_sum(above, s_red);
    const unsigned int total_eq = grim_qsa_block_sum(eq, s_red);
    const unsigned int eq_quota = (total_above >= (unsigned int)w) ? 0u : (unsigned int)w - total_above;

    // Deterministic ascending emit: each thread owns a contiguous chunk, and
    // the prefix sums give every selected cell its final slot in order.
    const int chunk = (n + nt - 1) / nt;
    const int start = tid * chunk;
    const int end = (start + chunk) < n ? (start + chunk) : n;
    unsigned int my_above = 0, my_eq = 0;
    for (int i = start; i < end; ++i) {
        unsigned int k = grim_qsa_key(s[i]);
        my_above += (k > thr) ? 1u : 0u;
        my_eq += (k == thr) ? 1u : 0u;
    }
    const unsigned int base_above = grim_qsa_block_exscan(my_above, s_red);
    const unsigned int base_eq = grim_qsa_block_exscan(my_eq, s_red);
    unsigned int pos_above = base_above;
    unsigned int pos_eq = base_eq;
    for (int i = start; i < end; ++i) {
        unsigned int k = grim_qsa_key(s[i]);
        if (k > thr) {
            o[pos_above++] = (unsigned int)i;
        } else if (k == thr && pos_eq < eq_quota) {
            o[total_above + pos_eq] = (unsigned int)i;
            pos_eq++;
        }
    }
    if (tid == 0) {
        unsigned int count = total_above + (total_eq < eq_quota ? total_eq : eq_quota);
        out_count[row] = (int)(count < (unsigned int)w ? count : (unsigned int)w);
    }
}
"#;

/// Launch geometry for [`KERNEL_SOURCE`]: one block per query row, 256
/// threads (the shared reduction width).
pub fn qsa_topk_select_launch(rows: usize) -> ((usize, usize, usize), (usize, usize, usize)) {
    ((rows.max(1), 1, 1), (256, 1, 1))
}
