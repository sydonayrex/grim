//! WS-A2: Device-only QSA (Query-Sparse Attention) block scorer & deterministic top-k.
//!
//! Deterministic tie-breaking contract (matches host `argpartition` / total-order sort):
//! - Block score: `score[b] = sum_{h=0..n_idx_h-1} relu(dot(pooled_k[b], q[h])) + bias[b]`,
//!   with `+1e9f` finite bias added to the incomplete tail block when `n_kv % compress_ratio != 0`.
//! - Cell scores: `cell_scores[c] = block_scores[c / compress_ratio]` for `0 <= c < n_kv`.
//! - Deterministic top-k (`k <= 2048`): strict total order `(score DESC, cell_idx ASC)`.
//!   On exact score ties, the smaller `cell_idx` always wins, eliminating non-deterministic
//!   cell flips between CPU and GPU.

pub const QSA_DEVICE_SCORE_SOURCE: &str = r#"
#include <hip/hip_runtime.h>

// 1. Block-pooled QSA scorer: 1 Wave32 thread per block `b` (`0..n_blocks`),
//    expands block score to `compress_ratio` cells in `cell_scores[0..n_kv]`.
extern "C" __global__ __launch_bounds__(256) void grim_qsa_block_score_f32(
    const float* __restrict__ pooled_k,
    const float* __restrict__ q_idx,
    const float* __restrict__ block_bias,
    const int*   __restrict__ step_n_kv,
    float*       __restrict__ cell_scores,
    int idx_dim, int n_idx_h, int compress_ratio, int max_cells)
{
    const int n_kv = step_n_kv[0];
    if (n_kv <= 0 || n_kv > max_cells) return;
    const int n_blocks = (n_kv + compress_ratio - 1) / compress_ratio;
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;

    const float* kb = pooled_k + (long long)b * idx_dim;
    float total = 0.0f;
    for (int h = 0; h < n_idx_h; ++h) {
        const float* qh = q_idx + (long long)h * idx_dim;
        float dot = 0.0f;
        for (int d = 0; d < idx_dim; ++d) {
            dot += kb[d] * qh[d];
        }
        if (dot > 0.0f) total += dot;
    }
    if (block_bias != nullptr) {
        total += block_bias[b];
    }
    // Incomplete tail block receives +1e9f finite bias so live tail cells are always kept.
    if (b == n_blocks - 1 && (n_kv % compress_ratio) != 0) {
        total += 1e9f;
    }

    const int c_start = b * compress_ratio;
    for (int r = 0; r < compress_ratio; ++r) {
        const int c = c_start + r;
        if (c < n_kv) {
            cell_scores[c] = total;
        }
    }
}

// Strict total order: higher score wins; exact ties break by smaller cell index.
__device__ __forceinline__ bool qsa_better(float sa, int ia, float sb, int ib) {
    return (sa > sb) || (sa == sb && ia < ib);
}

// 2. Deterministic single-block top-k selection (`k <= 2048`, 1 thread per output rank
//    or small-k bitonic/insertion pass; here 1 Wave32 block with exact total-order
//    selection over `cell_scores[0..n_kv]`, writing `top_indices[0..k_out]`).
extern "C" __global__ __launch_bounds__(256) void grim_qsa_topk_deterministic(
    const float* __restrict__ cell_scores,
    const int*   __restrict__ step_n_kv,
    int*         __restrict__ top_indices,
    int top_k)
{
    const int n_kv = step_n_kv[0];
    if (n_kv <= 0) return;
    const int k_out = (n_kv < top_k) ? n_kv : top_k;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    // Each thread maintains a local best candidate per round; thread 0 merges across
    // 256 threads in deterministic thread order using `qsa_better` (score DESC, idx ASC).
    __shared__ float s_best_val[256];
    __shared__ int   s_best_idx[256];
    __shared__ float s_prev_val;
    __shared__ int   s_prev_idx;

    if (tid == 0) {
        s_prev_val = 3.402823466e+38f; // +FLT_MAX sentinel
        s_prev_idx = -1;
    }
    __syncthreads();

    for (int rank = 0; rank < k_out; ++rank) {
        const float pv = s_prev_val;
        const int   pi = s_prev_idx;

        float best_v = -3.402823466e+38f;
        int   best_i = 0x7fffffff;

        for (int c = tid; c < n_kv; c += stride) {
            const float v = cell_scores[c];
            // Strictly worse than previous selected (pv, pi) in total order.
            const bool below_prev = (rank == 0) || qsa_better(pv, pi, v, c);
            if (below_prev && qsa_better(v, c, best_v, best_i)) {
                best_v = v;
                best_i = c;
            }
        }
        s_best_val[tid] = best_v;
        s_best_idx[tid] = best_i;
        __syncthreads();

        if (tid == 0) {
            float gv = s_best_val[0];
            int   gi = s_best_idx[0];
            for (int t = 1; t < 256; ++t) {
                if (qsa_better(s_best_val[t], s_best_idx[t], gv, gi)) {
                    gv = s_best_val[t];
                    gi = s_best_idx[t];
                }
            }
            top_indices[rank] = gi;
            s_prev_val = gv;
            s_prev_idx = gi;
        }
        __syncthreads();
    }
}
"#;
