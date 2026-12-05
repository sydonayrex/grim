//! WS-B (Option 1 — Bit-Identical Serial Per-Row): Fused GDN step + head RMSNorm + SiLU(z) gate.
//!
//! Operates directly on Grim's existing `ssm_state` layout `[num_v, head_dim, head_dim]`
//! (`compute_kernels.rs:2532`):
//! - 1 workgroup (`head_dim` threads, up to 256) per value head `h`.
//! - Stages normalized `k` and `q` once in LDS (`<= 2 KiB`), eliminating redundant
//!   5x `expf` recomputation per element across all `head_dim` threads in the head.
//! - Preserves exact serial `i = 0..head_dim` summation order per row `j` (matching
//!   `grim_kda_gated_delta_rule_batched` bit-for-bit on `pred` and `a`).
//! - Fuses `grim_kda_head_norm_gate` (`RMSNorm(acc) * norm_weight * silu(z)`) directly
//!   in LDS, eliminating 1 kernel launch per token per GDN layer.

pub const GDN_COALESCED_FUSED_SOURCE: &str = r#"
#include <hip/hip_runtime.h>

__device__ __forceinline__ float gdn_silu(float x) {
    return x / (1.0f + expf(-x));
}

// One block per value head `h` (`grid = (num_v, 1, 1)`, `block = (head_dim, 1, 1)`).
// `head_dim <= 256`. Single-buffered LDS = 3 * 256 * 4 B = 3 KiB.
extern "C" __global__ __launch_bounds__(256) void grim_gdn_step_norm_fused(
    const float* __restrict__ conv_out,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ norm_weight,
    const float* __restrict__ z,
    const float* __restrict__ S_in,
    float* __restrict__ S_out,
    float* __restrict__ out,
    int num_v, int num_k, int head_dim, float eps, int has_z)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    if (h >= num_v || j >= head_dim) return;

    const int k_head  = (num_k > 0) ? (h % num_k) : 0;
    const int key_dim = num_k * head_dim;

    const float* q_raw = conv_out + (long long)k_head * head_dim;
    const float* k_raw = conv_out + (long long)key_dim + (long long)k_head * head_dim;
    const float* v_raw = conv_out + (long long)(2 * key_dim) + (long long)h * head_dim;

    __shared__ float s_k[256];
    __shared__ float s_q[256];
    __shared__ float s_acc[256];
    __shared__ float s_kden;
    __shared__ float s_qden;
    __shared__ float s_inv_rms;

    // 1. Compute silu(k) and silu(q) once per head in LDS (zero redundant expf).
    s_k[j] = gdn_silu(k_raw[j]);
    s_q[j] = gdn_silu(q_raw[j]);
    __syncthreads();

    // Serial L2 norm on thread 0 to preserve exact accumulation order.
    if (j == 0) {
        float kss = 0.0f, qss = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            kss += s_k[i] * s_k[i];
            qss += s_q[i] * s_q[i];
        }
        s_kden = sqrtf(kss + eps);
        s_qden = sqrtf(qss + eps);
    }
    __syncthreads();

    const float kden = s_kden;
    const float qden = s_qden;
    const float nk_j = (kden > 0.0f) ? (s_k[j] / kden) : s_k[j];
    const float nq_j = (qden > 0.0f) ? (s_q[j] / qden) : s_q[j];
    __syncthreads();
    s_k[j] = nk_j;
    s_q[j] = nq_j;
    __syncthreads();

    const float a_in = alpha[h] + dt_bias[h];
    const float sp = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
    const float decay = expf(ssm_a[h] * sp);
    const float beta_val = 1.0f / (1.0f + expf(-beta[h]));

    const float* s_row = S_in + ((long long)h * head_dim + j) * head_dim;
    float* s_row_out   = (S_out ? S_out : const_cast<float*>(S_in))
                         + ((long long)h * head_dim + j) * head_dim;

    // 2. Serial per-row dot product (preserves exact summation order).
    float pred = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
        pred += s_k[i] * (decay * s_row[i]);
    }
    const float delta = beta_val * (gdn_silu(v_raw[j]) - pred);

    float a = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
        const float s = decay * s_row[i] + s_k[i] * delta;
        s_row_out[i] = s;
        a += s_q[i] * s;
    }
    const float acc_j = a * rsqrtf((float)head_dim);
    s_acc[j] = acc_j;
    __syncthreads();

    // 3. Fused per-head RMSNorm + norm_weight + silu(z) gate (replaces grim_kda_head_norm_gate).
    if (j == 0) {
        float ss = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            ss += s_acc[i] * s_acc[i];
        }
        s_inv_rms = 1.0f / sqrtf(ss / (float)head_dim + eps);
    }
    __syncthreads();

    const float g = has_z ? gdn_silu(z[(long long)h * head_dim + j]) : 1.0f;
    out[(long long)h * head_dim + j] = acc_j * s_inv_rms * norm_weight[j] * g;
}
"#;
