//! WS-A1: Fused `RMSNorm(K) + RoPE(K) + Selective Prefix KV Append` for Grim's KV arena.
//!
//! Selective `counts[b]` / `lanes[b]` contract:
//! - `k_in`, `v_in`: `[batch, width, num_kv_heads, head_dim]` (F32).
//! - `k_norm_w`: `[head_dim]` (F32, optional `nullptr` -> skip RMSNorm).
//! - `positions`: `[batch, width]` (device I32).
//! - `counts`: `[batch]` (device I32, `0..=width`): rows with `w >= counts[b]` do NOT
//!   write any bytes into `k_cache` or `v_cache`.
//! - `lanes`: `[batch]` (device I32): arena lane index (`lanes[b] < 0` suppresses writes).
//! - `k_cache`, `v_cache`: `[num_lanes, max_seq_len, num_kv_heads, head_dim]` (F32),
//!   indexed at `slot = pos % max_seq_len` (cyclic ring) or linear when `pos < max_seq_len`.
//! - NeoX half-split RoPE over `[0, rotary_dim)` with freq denominator `rotary_dim`.

pub const FUSED_NORM_ROPE_KV_SOURCE: &str = r#"
#include <hip/hip_runtime.h>

// Grid: (num_kv_heads, width, batch), Block: (head_dim, 1, 1), head_dim <= 256.
// Single-buffered LDS: 256 * 4 B = 1 KiB.
extern "C" __global__ __launch_bounds__(256) void grim_fused_norm_rope_kv_append(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm_w,
    const int*   __restrict__ positions,
    const int*   __restrict__ counts,
    const int*   __restrict__ lanes,
    float*       __restrict__ k_cache,
    float*       __restrict__ v_cache,
    int batch, int width, int num_kv_heads, int head_dim,
    int rotary_dim, int max_seq_len, float eps, float rope_theta)
{
    const int h = blockIdx.x;
    const int w = blockIdx.y;
    const int b = blockIdx.z;
    const int d = threadIdx.x;
    if (b >= batch || w >= width || h >= num_kv_heads || d >= head_dim) return;

    // Selective prefix guard: rejected speculative rows never touch cache bytes.
    const int count = counts[b];
    const int lane  = lanes[b];
    if (w >= count || lane < 0) return;

    const int pos = positions[(long long)b * width + w];
    if (pos < 0) return;
    const int slot = pos % max_seq_len;

    const long long in_base = (((long long)b * width + w) * num_kv_heads + h) * head_dim;
    const long long dst_base = (((long long)lane * max_seq_len + slot) * num_kv_heads + h) * head_dim;

    __shared__ float s_k[256];
    __shared__ float s_inv_rms;

    const float kval = k_in[in_base + d];
    s_k[d] = kval;
    __syncthreads();

    // 1. Optional per-head RMSNorm on K.
    if (k_norm_w != nullptr) {
        if (d == 0) {
            float ss = 0.0f;
            for (int i = 0; i < head_dim; ++i) {
                ss += s_k[i] * s_k[i];
            }
            s_inv_rms = 1.0f / sqrtf(ss / (float)head_dim + eps);
        }
        __syncthreads();
        s_k[d] = kval * s_inv_rms * k_norm_w[d];
        __syncthreads();
    }

    // 2. NeoX half-split RoPE over [0, rotary_dim), freq denominator = rotary_dim.
    float k_rot = s_k[d];
    const int half_rot = rotary_dim >> 1;
    if (d < rotary_dim) {
        const int pair = (d < half_rot) ? d : (d - half_rot);
        const float freq = powf(rope_theta, -2.0f * (float)pair / (float)rotary_dim);
        const float angle = (float)pos * freq;
        const float cs = cosf(angle);
        const float sn = sinf(angle);
        const float x0 = s_k[pair];
        const float x1 = s_k[pair + half_rot];
        k_rot = (d < half_rot) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }

    // 3. Scatter rotated K and exact V into the selected arena slot.
    k_cache[dst_base + d] = k_rot;
    v_cache[dst_base + d] = v_in[in_base + d];
}
"#;
