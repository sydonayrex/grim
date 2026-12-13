//! Microscaling FP4 / FP8 and K-quant fused GEMM kernels for CUDA.

pub const MXFP_GEMM_SOURCE: &str = r#"
#include <cuda_fp16.h>
#include <math.h>

extern "C" {

__device__ __constant__ float MXFP4_E2M1_LUT[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float mxfp4_block_scale(unsigned char shared_exp) {
    return exp2f((float)(int)shared_exp - 127.0f);
}

__global__ void grim_mxfp4_gemm(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_codes,
    const unsigned char* __restrict__ B_exps,
    float* __restrict__ C,
    int M, int N, int K)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)M * N;
    if (idx >= total) return;

    int row = (int)(idx / N);
    int col = (int)(idx % N);

    int num_blocks = K / 32;
    int codes_per_row = K / 2;
    const unsigned char* row_codes = B_codes + col * codes_per_row;
    const unsigned char* row_exps = B_exps + col * num_blocks;

    float acc = 0.0f;
    for (int blk = 0; blk < num_blocks; ++blk) {
        float scale = mxfp4_block_scale(row_exps[blk]);
        const unsigned char* blk_codes = row_codes + blk * 16;
        for (int i = 0; i < 16; ++i) {
            unsigned char b = blk_codes[i];
            float w0 = MXFP4_E2M1_LUT[b & 0x0F] * scale;
            float w1 = MXFP4_E2M1_LUT[(b >> 4) & 0x0F] * scale;
            int k0 = blk * 32 + i * 2;
            acc += A[row * K + k0] * w0 + A[row * K + k0 + 1] * w1;
        }
    }
    C[row * N + col] = acc;
}

// LFM2-style per-head QK-Norm + RoPE, consuming a raw QKV GEMM output.
// Fuses the post-projection normalization used by QK-norm models (e.g. LFM2):
// 1. RMS-norm each Q/K head over `head_dim` with its own gamma.
// 2. Rotate the first `rotary_dim` channels with RoPE (interleaved or half-split).
// 3. Scatter Q to `q_out`, K/V to the KV cache rows selected by `positions`.
// Optional `inv_freq` carries a YaRN-corrected frequency ramp; `mscale` scales
// sin/cos exactly like grim_rope_yarn. A null pointer output disables that side.
__global__ void grim_qk_norm_rope(
    const float* __restrict__ gemm_out,   // [M, N_total] raw QKV (N_total = N_q + 2*N_k)
    const float* __restrict__ gamma_q,    // [head_dim] Q-norm weight
    const float* __restrict__ gamma_k,    // [head_dim] K-norm weight
    const unsigned int* __restrict__ positions, // [M] (null -> row index)
    float* __restrict__ q_out,            // [M, num_q_heads, head_dim] (optional)
    float* __restrict__ k_cache,          // [max_seq, num_kv_heads, head_dim] (optional)
    float* __restrict__ v_cache,          // [max_seq, num_kv_heads, head_dim] (optional)
    int M, int num_q_heads, int num_kv_heads, int head_dim,
    int rotary_dim, float rope_theta,
    const float* __restrict__ inv_freq,   // optional YaRN inv_freq[rotary_half]
    float mscale, float eps, int max_seq_len, int rope_interleaved
) {
    int N_k = num_kv_heads * head_dim;
    int N_q = num_q_heads * head_dim;
    int N_total = N_q + 2 * N_k;
    int H_total = num_q_heads + 2 * num_kv_heads;

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= M * H_total) return;

    int row = tid / H_total;
    int local = tid % H_total;
    unsigned int pos = (positions != nullptr) ? positions[row] : (unsigned int)row;

    if (local < num_q_heads) {
        int h = local;
        int base = row * N_total + h * head_dim;
        float ss = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            float v = gemm_out[base + d];
            ss += v * v;
        }
        float rms = rsqrtf(ss / (float)head_dim + eps);
        for (int i = 0; i < (rotary_dim / 2); ++i) {
            int d0 = rope_interleaved ? 2 * i : i;
            int d1 = rope_interleaved ? 2 * i + 1 : i + (rotary_dim / 2);
            float v0 = gemm_out[base + d0] * rms * gamma_q[d0];
            float v1 = gemm_out[base + d1] * rms * gamma_q[d1];
            float freq = (inv_freq != nullptr)
                ? inv_freq[i]
                : 1.0f / powf(rope_theta, (float)(2 * i) / (float)rotary_dim);
            float angle = (float)pos * freq;
            float c, s;
            sincosf(angle, &s, &c);
            c *= mscale;
            s *= mscale;
            if (q_out != nullptr) {
                int o = row * N_q + h * head_dim;
                q_out[o + d0] = v0 * c - v1 * s;
                q_out[o + d1] = v0 * s + v1 * c;
            }
        }
        for (int d = rotary_dim; d < head_dim; ++d) {
            float v = gemm_out[base + d] * rms * gamma_q[d];
            if (q_out != nullptr) q_out[row * N_q + h * head_dim + d] = v;
        }
    } else if (local < num_q_heads + num_kv_heads) {
        int h = local - num_q_heads;
        int base = row * N_total + N_q + h * head_dim;
        float ss = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            float v = gemm_out[base + d];
            ss += v * v;
        }
        float rms = rsqrtf(ss / (float)head_dim + eps);
        for (int i = 0; i < (rotary_dim / 2); ++i) {
            int d0 = rope_interleaved ? 2 * i : i;
            int d1 = rope_interleaved ? 2 * i + 1 : i + (rotary_dim / 2);
            float v0 = gemm_out[base + d0] * rms * gamma_k[d0];
            float v1 = gemm_out[base + d1] * rms * gamma_k[d1];
            float freq = (inv_freq != nullptr)
                ? inv_freq[i]
                : 1.0f / powf(rope_theta, (float)(2 * i) / (float)rotary_dim);
            float angle = (float)pos * freq;
            float c, s;
            sincosf(angle, &s, &c);
            c *= mscale;
            s *= mscale;
            if (k_cache != nullptr && (int)pos < max_seq_len) {
                int o = (int)pos * N_k + h * head_dim;
                k_cache[o + d0] = v0 * c - v1 * s;
                k_cache[o + d1] = v0 * s + v1 * c;
            }
        }
        for (int d = rotary_dim; d < head_dim; ++d) {
            float v = gemm_out[base + d] * rms * gamma_k[d];
            if (k_cache != nullptr && (int)pos < max_seq_len)
                k_cache[(int)pos * N_k + h * head_dim + d] = v;
        }
    } else {
        int h = local - num_q_heads - num_kv_heads;
        int base = row * N_total + N_q + N_k + h * head_dim;
        if (v_cache != nullptr && (int)pos < max_seq_len) {
            int o = (int)pos * N_k + h * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                v_cache[o + d] = gemm_out[base + d];
            }
        }
    }
}
}
"#;
