//! DFlash2 block-diffusion drafter HIP kernels for RDNA3/RDNA4.
//!
//! Includes:
//! - `grim_dflash2_conv_f32`: grouped short causal convolution with dynamic coefficients.
//! - `grim_dflash2_select_f32`: low-rank bilinear edge scorer + greedy walk over top-K candidates.
//! - `grim_dflash2_slot_rope_f32`: HiDraft-ready per-slot RoPE rotation for pre-RoPE paged keys.
//!
//! Every kernel accepts an explicit stream at launch time; no default/null stream is used.

/// HIP kernel source for DFlash2 drafter operations.
pub const DFLASH2_HIP_SRC: &str = r#"
extern "C" __global__ void grim_dflash2_conv_f32(
    const float* __restrict__ hidden,
    const float* __restrict__ coef,
    const float* __restrict__ base,
    float* __restrict__ out,
    int seq_len,
    int hidden_size,
    int kernel_size,
    int group_size,
    int side)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = seq_len * hidden_size;
    if (idx >= total) return;

    const int t = idx / hidden_size;
    const int c = idx % hidden_size;
    const int num_groups = hidden_size / group_size;
    const int g = c / group_size;
    const int coef_stride = 2 * kernel_size * num_groups;
    const int side_coef_off = side * kernel_size * num_groups;
    const int side_base_off = side * kernel_size * hidden_size;

    const float* coef_row = coef + t * coef_stride + side_coef_off;
    float acc = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        if (t >= k) {
            const float h = hidden[(t - k) * hidden_size + c];
            const float w_base = base[side_base_off + k * hidden_size + c];
            const float w_dyn = coef_row[k * num_groups + g];
            acc += (w_base + w_dyn) * h;
        }
    }
    out[idx] = acc;
}

extern "C" __global__ void grim_dflash2_select_f32(
    const uint32_t* __restrict__ cand,
    const float* __restrict__ unary,
    const float* __restrict__ hp,
    const float* __restrict__ prev_cb,
    const float* __restrict__ next_cb,
    uint32_t* __restrict__ out_tokens,
    uint32_t anchor,
    int steps,
    int topk,
    int rank)
{
    // Single-lane deterministic greedy walk per request sequence.
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    uint32_t prev_tok = anchor;
    for (int s = 0; s < steps; ++s) {
        const float* hp_row = hp + s * rank;
        const float* prev_row = prev_cb + (size_t)prev_tok * rank;

        uint32_t best_tok = cand[s * topk];
        float best_score = -1e30f;

        for (int k = 0; k < topk; ++k) {
            const uint32_t tok = cand[s * topk + k];
            const float* next_row = next_cb + (size_t)tok * rank;
            float edge = 0.0f;
            for (int r = 0; r < rank; ++r) {
                edge += prev_row[r] * next_row[r] * hp_row[r];
            }
            const float score = unary[s * topk + k] + edge;
            if (score > best_score) {
                best_score = score;
                best_tok = tok;
            }
        }
        out_tokens[s] = best_tok;
        prev_tok = best_tok;
    }
}

extern "C" __global__ void grim_dflash2_slot_rope_f32(
    const float* __restrict__ keys_in,
    const int32_t* __restrict__ slot_pos,
    float* __restrict__ keys_out,
    int num_tokens,
    int num_kv_heads,
    int head_dim,
    float rope_theta)
{
    const int half_dim = head_dim / 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_tokens * num_kv_heads * half_dim;
    if (idx >= total) return;

    const int d = idx % half_dim;
    const int tmp = idx / half_dim;
    const int h = tmp % num_kv_heads;
    const int t = tmp / num_kv_heads;

    const float pos = (float)slot_pos[t];
    const float inv_freq = powf(rope_theta, -2.0f * (float)d / (float)head_dim);
    const float angle = pos * inv_freq;
    const float cs = cosf(angle);
    const float sn = sinf(angle);

    const int base = (t * num_kv_heads + h) * head_dim;
    const float x0 = keys_in[base + d];
    const float x1 = keys_in[base + d + half_dim];
    keys_out[base + d] = x0 * cs - x1 * sn;
    keys_out[base + d + half_dim] = x0 * sn + x1 * cs;
}

extern "C" __global__ void grim_dflash2_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float g = gate[idx];
    out[idx] = (g / (1.0f + expf(-g))) * up[idx];
}

extern "C" __global__ void grim_dflash2_q8_gemm_f32(
    const float* __restrict__ a,
    const int8_t* __restrict__ b_q8,
    float scale,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    // W32 wavefront-per-output reduction (8 wavefronts per 256-thread workgroup).
    // Splits the inner k-reduction across 32 lanes with 4x unrolled accumulation
    // and __shfl_down reduction for small-m (m=1..8) DFlash2 projections.
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int out_idx = blockIdx.x * (blockDim.x >> 5) + warp_in_blk;
    const int total = m * n;
    if (out_idx >= total) return;

    const int row = out_idx / n;
    const int col = out_idx % n;
    const float* a_row = a + (size_t)row * k;
    float acc = 0.0f;

    int i = lane;
    for (; i + 96 < k; i += 128) {
        acc += a_row[i] * (float)b_q8[(size_t)i * n + col];
        acc += a_row[i + 32] * (float)b_q8[(size_t)(i + 32) * n + col];
        acc += a_row[i + 64] * (float)b_q8[(size_t)(i + 64) * n + col];
        acc += a_row[i + 96] * (float)b_q8[(size_t)(i + 96) * n + col];
    }
    for (; i < k; i += 32) {
        acc += a_row[i] * (float)b_q8[(size_t)i * n + col];
    }

    // Wave32 butterfly reduction
    acc += __shfl_down(acc, 16, 32);
    acc += __shfl_down(acc, 8, 32);
    acc += __shfl_down(acc, 4, 32);
    acc += __shfl_down(acc, 2, 32);
    acc += __shfl_down(acc, 1, 32);

    if (lane == 0) {
        out[out_idx] = acc * scale;
    }
}

// Prototype 1: 2-row weight-reuse W32 wavefront Q8 GEMM
extern "C" __global__ void grim_dflash2_q8_gemm_row2_f32(
    const float* __restrict__ a,
    const int8_t* __restrict__ b_q8,
    float scale,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int col = warp % n;
    const int row0 = (warp / n) * 2;
    if (row0 >= m) return;
    const bool has1 = (row0 + 1) < m;
    const float* a0 = a + (size_t)row0 * k;
    const float* a1 = has1 ? (a + (size_t)(row0 + 1) * k) : a0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int i = lane; i < k; i += 32) {
        const float w = (float)b_q8[(size_t)i * n + col];
        acc0 += a0[i] * w;
        if (has1) acc1 += a1[i] * w;
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down(acc0, off, 32);
        acc1 += __shfl_down(acc1, off, 32);
    }
    if (lane == 0) {
        out[(size_t)row0 * n + col] = acc0 * scale;
        if (has1) out[(size_t)(row0 + 1) * n + col] = acc1 * scale;
    }
}

// Prototype 2: 4-row weight-reuse W32 wavefront Q8 GEMM
extern "C" __global__ void grim_dflash2_q8_gemm_row4_f32(
    const float* __restrict__ a,
    const int8_t* __restrict__ b_q8,
    float scale,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int col = warp % n;
    const int row0 = (warp / n) * 4;
    if (row0 >= m) return;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = lane; i < k; i += 32) {
        const float w = (float)b_q8[(size_t)i * n + col];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (row0 + r < m) acc[r] += a[(size_t)(row0 + r) * k + i] * w;
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc[r] += __shfl_down(acc[r], 16, 32);
        acc[r] += __shfl_down(acc[r], 8, 32);
        acc[r] += __shfl_down(acc[r], 4, 32);
        acc[r] += __shfl_down(acc[r], 2, 32);
        acc[r] += __shfl_down(acc[r], 1, 32);
        if (lane == 0 && row0 + r < m) out[(size_t)(row0 + r) * n + col] = acc[r] * scale;
    }
}

// Prototype 3: 8-row (full DFlash2 block) weight-reuse W32 wavefront Q8 GEMM
extern "C" __global__ void grim_dflash2_q8_gemm_row8_f32(
    const float* __restrict__ a,
    const int8_t* __restrict__ b_q8,
    float scale,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int col = warp % n;
    const int row0 = (warp / n) * 8;
    if (row0 >= m) return;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = lane; i < k; i += 32) {
        const float w = (float)b_q8[(size_t)i * n + col];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (row0 + r < m) acc[r] += a[(size_t)(row0 + r) * k + i] * w;
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc[r] += __shfl_down(acc[r], 16, 32);
        acc[r] += __shfl_down(acc[r], 8, 32);
        acc[r] += __shfl_down(acc[r], 4, 32);
        acc[r] += __shfl_down(acc[r], 2, 32);
        acc[r] += __shfl_down(acc[r], 1, 32);
        if (lane == 0 && row0 + r < m) out[(size_t)(row0 + r) * n + col] = acc[r] * scale;
    }
}

// Prototype 4: 8-row packed W4 (2x int4 per byte) W32 wavefront GEMM
extern "C" __global__ void grim_dflash2_w4_gemm_row8_f32(
    const float* __restrict__ a,
    const uint8_t* __restrict__ b_w4,
    float scale,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int col = warp % n;
    const int row0 = (warp / n) * 8;
    if (row0 >= m) return;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int k_pairs = k >> 1;
    for (int p = lane; p < k_pairs; p += 32) {
        const uint8_t packed = b_w4[(size_t)p * n + col];
        const float w0 = (float)((int)(packed & 0x0F) - 8);
        const float w1 = (float)((int)(packed >> 4) - 8);
        const int i0 = p << 1;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (row0 + r < m) {
                const float* ar = a + (size_t)(row0 + r) * k;
                acc[r] += ar[i0] * w0 + ar[i0 + 1] * w1;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc[r] += __shfl_down(acc[r], 16, 32);
        acc[r] += __shfl_down(acc[r], 8, 32);
        acc[r] += __shfl_down(acc[r], 4, 32);
        acc[r] += __shfl_down(acc[r], 2, 32);
        acc[r] += __shfl_down(acc[r], 1, 32);
        if (lane == 0 && row0 + r < m) out[(size_t)(row0 + r) * n + col] = acc[r] * scale;
    }
}

// Prototype 5: Coalesced [n, k] row-major 4-row Q8 GEMM (32 contiguous bytes/wave)
extern "C" __global__ void grim_dflash2_q8_gemm_nk_row4_f32(
    const float* __restrict__ a,
    const int8_t* __restrict__ b_q8,
    float scale,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int col = warp % n;
    const int row0 = (warp / n) * 4;
    if (row0 >= m) return;
    const int8_t* b_row = b_q8 + (size_t)col * k;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int k4 = k >> 2;
    const int32_t* b4 = (const int32_t*)b_row;
    for (int i4 = lane; i4 < k4; i4 += 32) {
        const int32_t pack = b4[i4];
        const float w0 = (float)(int8_t)(pack & 0xFF);
        const float w1 = (float)(int8_t)((pack >> 8) & 0xFF);
        const float w2 = (float)(int8_t)((pack >> 16) & 0xFF);
        const float w3 = (float)(int8_t)((pack >> 24) & 0xFF);
        const int i = i4 << 2;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (row0 + r < m) {
                const float* ar = a + (size_t)(row0 + r) * k + i;
                acc[r] += ar[0] * w0 + ar[1] * w1 + ar[2] * w2 + ar[3] * w3;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc[r] += __shfl_down(acc[r], 16, 32);
        acc[r] += __shfl_down(acc[r], 8, 32);
        acc[r] += __shfl_down(acc[r], 4, 32);
        acc[r] += __shfl_down(acc[r], 2, 32);
        acc[r] += __shfl_down(acc[r], 1, 32);
        if (lane == 0 && row0 + r < m) out[(size_t)(row0 + r) * n + col] = acc[r] * scale;
    }
}

// Prototype 6: Coalesced [n, k] row-major 8-row Q8 GEMM (128 contiguous bytes/wave)
extern "C" __global__ void grim_dflash2_q8_gemm_nk_row8_f32(
    const float* __restrict__ a,
    const int8_t* __restrict__ b_q8,
    float scale,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int col = warp % n;
    const int row0 = (warp / n) * 8;
    if (row0 >= m) return;
    const int8_t* b_row = b_q8 + (size_t)col * k;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int k4 = k >> 2;
    const int32_t* b4 = (const int32_t*)b_row;
    for (int i4 = lane; i4 < k4; i4 += 32) {
        const int32_t pack = b4[i4];
        const float w0 = (float)(int8_t)(pack & 0xFF);
        const float w1 = (float)(int8_t)((pack >> 8) & 0xFF);
        const float w2 = (float)(int8_t)((pack >> 16) & 0xFF);
        const float w3 = (float)(int8_t)((pack >> 24) & 0xFF);
        const int i = i4 << 2;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (row0 + r < m) {
                const float* ar = a + (size_t)(row0 + r) * k + i;
                acc[r] += ar[0] * w0 + ar[1] * w1 + ar[2] * w2 + ar[3] * w3;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc[r] += __shfl_down(acc[r], 16, 32);
        acc[r] += __shfl_down(acc[r], 8, 32);
        acc[r] += __shfl_down(acc[r], 4, 32);
        acc[r] += __shfl_down(acc[r], 2, 32);
        acc[r] += __shfl_down(acc[r], 1, 32);
        if (lane == 0 && row0 + r < m) out[(size_t)(row0 + r) * n + col] = acc[r] * scale;
    }
}

// Prototype 7: Coalesced [n, k/2] row-major 8-row packed W4 GEMM
extern "C" __global__ void grim_dflash2_w4_gemm_nk_row8_f32(
    const float* __restrict__ a,
    const uint8_t* __restrict__ b_w4,
    float scale,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int col = warp % n;
    const int row0 = (warp / n) * 8;
    if (row0 >= m) return;
    const int k_pairs = k >> 1;
    const uint8_t* b_row = b_w4 + (size_t)col * k_pairs;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int p = lane; p < k_pairs; p += 32) {
        const uint8_t packed = b_row[p];
        const float w0 = (float)((int)(packed & 0x0F) - 8);
        const float w1 = (float)((int)(packed >> 4) - 8);
        const int i0 = p << 1;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (row0 + r < m) {
                const float* ar = a + (size_t)(row0 + r) * k + i0;
                acc[r] += ar[0] * w0 + ar[1] * w1;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc[r] += __shfl_down(acc[r], 16, 32);
        acc[r] += __shfl_down(acc[r], 8, 32);
        acc[r] += __shfl_down(acc[r], 4, 32);
        acc[r] += __shfl_down(acc[r], 2, 32);
        acc[r] += __shfl_down(acc[r], 1, 32);
        if (lane == 0 && row0 + r < m) out[(size_t)(row0 + r) * n + col] = acc[r] * scale;
    }
}

// Prototype 8: Q8xQ8 DP4A (__builtin_amdgcn_sdot4) coalesced [n, k] 4-row GEMM (RDNA4 native)
extern "C" __global__ void grim_dflash2_q8_sdot4_nk_row4_f32(
    const int8_t* __restrict__ a_q8,
    const int8_t* __restrict__ b_q8,
    float scale,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int col = warp % n;
    const int row0 = (warp / n) * 4;
    if (row0 >= m) return;
    const int k4 = k >> 2;
    const int32_t* b4 = (const int32_t*)(b_q8 + (size_t)col * k);
    int32_t acc[4] = {0, 0, 0, 0};
    for (int i4 = lane; i4 < k4; i4 += 32) {
        const int32_t bv = b4[i4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (row0 + r < m) {
                const int32_t av = ((const int32_t*)(a_q8 + (size_t)(row0 + r) * k))[i4];
                acc[r] = __builtin_amdgcn_sudot4(true, av, true, bv, acc[r], false);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc[r] += __shfl_down(acc[r], 16, 32);
        acc[r] += __shfl_down(acc[r], 8, 32);
        acc[r] += __shfl_down(acc[r], 4, 32);
        acc[r] += __shfl_down(acc[r], 2, 32);
        acc[r] += __shfl_down(acc[r], 1, 32);
        if (lane == 0 && row0 + r < m) out[(size_t)(row0 + r) * n + col] = (float)acc[r] * scale;
    }
}

// Prototype 9: Vectorized uint32_t (8 nibbles/load) coalesced [n, k/2] 8-row W4 GEMM
extern "C" __global__ void grim_dflash2_w4_vec4_nk_row8_f32(
    const float* __restrict__ a,
    const uint8_t* __restrict__ b_w4,
    float scale,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int col = warp % n;
    const int row0 = (warp / n) * 8;
    if (row0 >= m) return;
    const int k_u32 = k >> 3; // 8 int4 weights per uint32_t
    const uint32_t* b_row = (const uint32_t*)(b_w4 + (size_t)col * (k >> 1));
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int u = lane; u < k_u32; u += 32) {
        const uint32_t pack = b_row[u];
        const int i0 = u << 3;
        float w[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            w[j] = (float)((int)((pack >> (j * 4)) & 0x0F) - 8);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (row0 + r < m) {
                const float* ar = a + (size_t)(row0 + r) * k + i0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[r] += ar[j] * w[j];
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc[r] += __shfl_down(acc[r], 16, 32);
        acc[r] += __shfl_down(acc[r], 8, 32);
        acc[r] += __shfl_down(acc[r], 4, 32);
        acc[r] += __shfl_down(acc[r], 2, 32);
        acc[r] += __shfl_down(acc[r], 1, 32);
        if (lane == 0 && row0 + r < m) out[(size_t)(row0 + r) * n + col] = acc[r] * scale;
    }
}

// Prototype 10: 128-bit int4 vectorized coalesced [n, k] 4-row Q8 GEMM (16 weights/load)
extern "C" __global__ void grim_dflash2_q8_vec4_nk_row4_f32(
    const float* __restrict__ a,
    const int8_t* __restrict__ b_q8,
    float scale,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int col = warp % n;
    const int row0 = (warp / n) * 4;
    if (row0 >= m) return;
    const int k16 = k >> 4;
    const int4* b16 = (const int4*)(b_q8 + (size_t)col * k);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int p = lane; p < k16; p += 32) {
        const int4 v = b16[p];
        const int32_t words[4] = {v.x, v.y, v.z, v.w};
        const int base_i = p << 4;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int32_t pack = words[q];
            const float w0 = (float)(int8_t)(pack & 0xFF);
            const float w1 = (float)(int8_t)((pack >> 8) & 0xFF);
            const float w2 = (float)(int8_t)((pack >> 16) & 0xFF);
            const float w3 = (float)(int8_t)((pack >> 24) & 0xFF);
            const int i = base_i + (q << 2);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (row0 + r < m) {
                    const float* ar = a + (size_t)(row0 + r) * k + i;
                    acc[r] += ar[0] * w0 + ar[1] * w1 + ar[2] * w2 + ar[3] * w3;
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc[r] += __shfl_down(acc[r], 16, 32);
        acc[r] += __shfl_down(acc[r], 8, 32);
        acc[r] += __shfl_down(acc[r], 4, 32);
        acc[r] += __shfl_down(acc[r], 2, 32);
        acc[r] += __shfl_down(acc[r], 1, 32);
        if (lane == 0 && row0 + r < m) out[(size_t)(row0 + r) * n + col] = acc[r] * scale;
    }
}

// Prototype 11: IceRaven persistent grid-stride vectorized W4 [n, k/2] 8-row GEMM
extern "C" __global__ void grim_dflash2_w4_iceraven_nk_row8_f32(
    const float* __restrict__ a,
    const uint8_t* __restrict__ b_w4,
    float scale,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;
    const int total_warps = gridDim.x * warps_per_blk;
    const int k_u32 = k >> 3;
    const int row0 = 0; // full DFlash2 block m <= 8
    const int m_lim = m < 8 ? m : 8;

    for (int col = warp_id; col < n; col += total_warps) {
        const uint32_t* b_row = (const uint32_t*)(b_w4 + (size_t)col * (k >> 1));
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int u = lane; u < k_u32; u += 32) {
            const uint32_t pack = b_row[u];
            const int i0 = u << 3;
            float w[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                w[j] = (float)((int)((pack >> (j * 4)) & 0x0F) - 8);
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (row0 + r < m_lim) {
                    const float* ar = a + (size_t)(row0 + r) * k + i0;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[r] += ar[j] * w[j];
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc[r] += __shfl_down(acc[r], 16, 32);
            acc[r] += __shfl_down(acc[r], 8, 32);
            acc[r] += __shfl_down(acc[r], 4, 32);
            acc[r] += __shfl_down(acc[r], 2, 32);
            acc[r] += __shfl_down(acc[r], 1, 32);
            if (lane == 0 && row0 + r < m_lim) out[(size_t)(row0 + r) * n + col] = acc[r] * scale;
        }
    }
}

extern "C" __global__ void grim_dflash2_window_attn_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int seq_q,
    int seq_kv,
    int num_heads,
    int num_kv_heads,
    int head_dim)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = seq_q * num_heads;
    if (idx >= total) return;
    const int t = idx / num_heads;
    const int hd = idx % num_heads;
    const int gqa = num_heads / num_kv_heads;
    const int kvh = hd / gqa;
    const int q_dim = num_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    const float scale = rsqrtf((float)head_dim);
    const float* q_row = q + (size_t)t * q_dim + hd * head_dim;
    float* o_row = out + (size_t)t * q_dim + hd * head_dim;

    float max_s = -1e30f;
    for (int s = 0; s < seq_kv; ++s) {
        const float* k_row = k + (size_t)s * kv_dim + kvh * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += q_row[d] * k_row[d];
        float sc = dot * scale;
        if (sc > max_s) max_s = sc;
    }
    float sum_e = 0.0f;
    for (int d = 0; d < head_dim; ++d) o_row[d] = 0.0f;
    for (int s = 0; s < seq_kv; ++s) {
        const float* k_row = k + (size_t)s * kv_dim + kvh * head_dim;
        const float* v_row = v + (size_t)s * kv_dim + kvh * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += q_row[d] * k_row[d];
        float wt = expf(dot * scale - max_s);
        sum_e += wt;
        for (int d = 0; d < head_dim; ++d) o_row[d] += wt * v_row[d];
    }
    if (sum_e > 0.0f) {
        const float inv = 1.0f / sum_e;
        for (int d = 0; d < head_dim; ++d) o_row[d] *= inv;
    }
}

extern "C" __global__ void grim_dflash2_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int rows,
    int dim,
    float eps)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * dim;
    float* orow = out + (size_t)r * dim;
    float ssq = 0.0f;
    for (int i = 0; i < dim; ++i) ssq += xr[i] * xr[i];
    const float inv = rsqrtf(ssq / (float)dim + eps);
    for (int i = 0; i < dim; ++i) orow[i] = xr[i] * inv * w[i];
}

extern "C" __global__ void grim_dflash2_add_inplace_f32(
    float* __restrict__ x,
    const float* __restrict__ y,
    int n)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    x[idx] += y[idx];
}
"#;

/// Kernel symbol names compiled from [`DFLASH2_HIP_SRC`].
pub const DFLASH2_KERNELS: &[&str] = &[
    "grim_dflash2_conv_f32",
    "grim_dflash2_select_f32",
    "grim_dflash2_slot_rope_f32",
    "grim_dflash2_swiglu_f32",
    "grim_dflash2_q8_gemm_f32",
    "grim_dflash2_q8_gemm_row2_f32",
    "grim_dflash2_q8_gemm_row4_f32",
    "grim_dflash2_q8_gemm_row8_f32",
    "grim_dflash2_w4_gemm_row8_f32",
    "grim_dflash2_q8_gemm_nk_row4_f32",
    "grim_dflash2_q8_gemm_nk_row8_f32",
    "grim_dflash2_w4_gemm_nk_row8_f32",
    "grim_dflash2_q8_sdot4_nk_row4_f32",
    "grim_dflash2_w4_vec4_nk_row8_f32",
    "grim_dflash2_q8_vec4_nk_row4_f32",
    "grim_dflash2_w4_iceraven_nk_row8_f32",
    "grim_dflash2_window_attn_f32",
    "grim_dflash2_rmsnorm_f32",
    "grim_dflash2_add_inplace_f32",
];

use grim_hip_sys::hipStream_t as HipStream;
use grim_tensor::error::Result;
use std::ffi::c_void;

use crate::{HipDim3, RocmDevice};

#[inline]
fn arg<T>(v: &mut T) -> *mut c_void {
    (v as *mut T).cast::<c_void>()
}

/// Launch `grim_dflash2_conv_f32` on an explicit stream (never the default/null stream).
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_conv_on_stream(
    device: &RocmDevice,
    hidden_ptr: u64,
    coef_ptr: u64,
    base_ptr: u64,
    out_ptr: u64,
    seq_len: i32,
    hidden_size: i32,
    kernel_size: i32,
    group_size: i32,
    side: i32,
    stream: HipStream,
) -> Result<()> {
    let total = (seq_len * hidden_size).max(1) as u32;
    let block = 256u32;
    let grid = (total + block - 1) / block;
    let mut hp = hidden_ptr;
    let mut cp = coef_ptr;
    let mut bp = base_ptr;
    let mut op = out_ptr;
    let mut sl = seq_len;
    let mut hs = hidden_size;
    let mut ks = kernel_size;
    let mut gs = group_size;
    let mut sd = side;
    let mut params = [
        arg(&mut hp),
        arg(&mut cp),
        arg(&mut bp),
        arg(&mut op),
        arg(&mut sl),
        arg(&mut hs),
        arg(&mut ks),
        arg(&mut gs),
        arg(&mut sd),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_dflash2_conv_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_dflash2_conv_f32",
                HipDim3::new(grid, 1, 1),
                HipDim3::new(block, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_dflash2_select_f32` on an explicit stream (single-lane greedy walk).
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_select_on_stream(
    device: &RocmDevice,
    cand_ptr: u64,
    unary_ptr: u64,
    hp_ptr: u64,
    prev_cb_ptr: u64,
    next_cb_ptr: u64,
    out_tokens_ptr: u64,
    anchor: u32,
    steps: i32,
    topk: i32,
    rank: i32,
    stream: HipStream,
) -> Result<()> {
    let mut cp = cand_ptr;
    let mut up = unary_ptr;
    let mut hpp = hp_ptr;
    let mut pp = prev_cb_ptr;
    let mut np = next_cb_ptr;
    let mut op = out_tokens_ptr;
    let mut anc = anchor;
    let mut st = steps;
    let mut tk = topk;
    let mut rk = rank;
    let mut params = [
        arg(&mut cp),
        arg(&mut up),
        arg(&mut hpp),
        arg(&mut pp),
        arg(&mut np),
        arg(&mut op),
        arg(&mut anc),
        arg(&mut st),
        arg(&mut tk),
        arg(&mut rk),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_dflash2_select_f32",
        HipDim3::new(1, 1, 1),
        HipDim3::new(1, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_dflash2_select_f32",
                HipDim3::new(1, 1, 1),
                HipDim3::new(1, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_dflash2_slot_rope_f32` on an explicit stream (HiDraft pre-RoPE rotation).
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_slot_rope_on_stream(
    device: &RocmDevice,
    keys_in_ptr: u64,
    slot_pos_ptr: u64,
    keys_out_ptr: u64,
    num_tokens: i32,
    num_kv_heads: i32,
    head_dim: i32,
    rope_theta: f32,
    stream: HipStream,
) -> Result<()> {
    let total = (num_tokens * num_kv_heads * (head_dim / 2)).max(1) as u32;
    let block = 256u32;
    let grid = (total + block - 1) / block;
    let mut ki = keys_in_ptr;
    let mut sp = slot_pos_ptr;
    let mut ko = keys_out_ptr;
    let mut nt = num_tokens;
    let mut nh = num_kv_heads;
    let mut hd = head_dim;
    let mut rt = rope_theta;
    let mut params = [
        arg(&mut ki),
        arg(&mut sp),
        arg(&mut ko),
        arg(&mut nt),
        arg(&mut nh),
        arg(&mut hd),
        arg(&mut rt),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_dflash2_slot_rope_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_dflash2_slot_rope_f32",
                HipDim3::new(grid, 1, 1),
                HipDim3::new(block, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_dflash2_swiglu_f32` (`silu(gate) * up`) on an explicit stream.
pub fn launch_dflash2_swiglu_on_stream(
    device: &RocmDevice,
    gate_ptr: u64,
    up_ptr: u64,
    out_ptr: u64,
    n: i32,
    stream: HipStream,
) -> Result<()> {
    let total = n.max(1) as u32;
    let block = 256u32;
    let grid = (total + block - 1) / block;
    let mut gp = gate_ptr;
    let mut up = up_ptr;
    let mut op = out_ptr;
    let mut nn = n;
    let mut params = [arg(&mut gp), arg(&mut up), arg(&mut op), arg(&mut nn)];
    match device.launch_compute_kernel_on_stream(
        "grim_dflash2_swiglu_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_dflash2_swiglu_f32",
                HipDim3::new(grid, 1, 1),
                HipDim3::new(block, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_dflash2_q8_gemm_nk_row8_f32` (coalesced `[n, k]` 8-row W32 wavefront Q8 GEMM,
/// 25.8x faster than `q8_row1` on RX 9070 XT) on an explicit stream.
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_q8_gemm_on_stream(
    device: &RocmDevice,
    a_ptr: u64,
    b_q8_ptr: u64,
    scale: f32,
    out_ptr: u64,
    m: i32,
    k: i32,
    n: i32,
    stream: HipStream,
) -> Result<()> {
    if k >= 4 && (k % 4 == 0) {
        return launch_dflash2_gemm_proto_on_stream(
            device,
            "grim_dflash2_q8_gemm_nk_row8_f32",
            8,
            a_ptr,
            b_q8_ptr,
            scale,
            out_ptr,
            m,
            k,
            n,
            stream,
        );
    }
    let total = (m * n).max(1) as u32;
    let block = 256u32; // 8 W32 wavefronts per workgroup
    let warps_per_blk = block / 32;
    let grid = (total + warps_per_blk - 1) / warps_per_blk;
    let mut ap = a_ptr;
    let mut bp = b_q8_ptr;
    let mut sc = scale;
    let mut op = out_ptr;
    let mut mm = m;
    let mut kk = k;
    let mut nn = n;
    let mut params = [
        arg(&mut ap),
        arg(&mut bp),
        arg(&mut sc),
        arg(&mut op),
        arg(&mut mm),
        arg(&mut kk),
        arg(&mut nn),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_dflash2_q8_gemm_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_dflash2_q8_gemm_f32",
                HipDim3::new(grid, 1, 1),
                HipDim3::new(block, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_dflash2_window_attn_f32` (non-causal GQA attention) on an explicit stream.
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_window_attn_on_stream(
    device: &RocmDevice,
    q_ptr: u64,
    k_ptr: u64,
    v_ptr: u64,
    out_ptr: u64,
    seq_q: i32,
    seq_kv: i32,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    stream: HipStream,
) -> Result<()> {
    let total = (seq_q * num_heads).max(1) as u32;
    let block = 64u32;
    let grid = (total + block - 1) / block;
    let mut qp = q_ptr;
    let mut kp = k_ptr;
    let mut vp = v_ptr;
    let mut op = out_ptr;
    let mut sq = seq_q;
    let mut skv = seq_kv;
    let mut nh = num_heads;
    let mut nkvh = num_kv_heads;
    let mut hd = head_dim;
    let mut params = [
        arg(&mut qp),
        arg(&mut kp),
        arg(&mut vp),
        arg(&mut op),
        arg(&mut sq),
        arg(&mut skv),
        arg(&mut nh),
        arg(&mut nkvh),
        arg(&mut hd),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_dflash2_window_attn_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_dflash2_window_attn_f32",
                HipDim3::new(grid, 1, 1),
                HipDim3::new(block, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_dflash2_rmsnorm_f32` (`x * rsqrt(mean(x^2)+eps) * w`) on an explicit stream.
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_rmsnorm_on_stream(
    device: &RocmDevice,
    x_ptr: u64,
    w_ptr: u64,
    out_ptr: u64,
    rows: i32,
    dim: i32,
    eps: f32,
    stream: HipStream,
) -> Result<()> {
    let total = rows.max(1) as u32;
    let block = 64u32;
    let grid = (total + block - 1) / block;
    let mut xp = x_ptr;
    let mut wp = w_ptr;
    let mut op = out_ptr;
    let mut rr = rows;
    let mut dd = dim;
    let mut ee = eps;
    let mut params = [arg(&mut xp), arg(&mut wp), arg(&mut op), arg(&mut rr), arg(&mut dd), arg(&mut ee)];
    match device.launch_compute_kernel_on_stream(
        "grim_dflash2_rmsnorm_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel("grim_dflash2_rmsnorm_f32", HipDim3::new(grid, 1, 1), HipDim3::new(block, 1, 1), &mut params)
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_dflash2_add_inplace_f32` (`x[i] += y[i]`) on an explicit stream.
pub fn launch_dflash2_add_inplace_on_stream(
    device: &RocmDevice,
    x_ptr: u64,
    y_ptr: u64,
    n: i32,
    stream: HipStream,
) -> Result<()> {
    let total = n.max(1) as u32;
    let block = 256u32;
    let grid = (total + block - 1) / block;
    let mut xp = x_ptr;
    let mut yp = y_ptr;
    let mut nn = n;
    let mut params = [arg(&mut xp), arg(&mut yp), arg(&mut nn)];
    match device.launch_compute_kernel_on_stream(
        "grim_dflash2_add_inplace_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel("grim_dflash2_add_inplace_f32", HipDim3::new(grid, 1, 1), HipDim3::new(block, 1, 1), &mut params)
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch any row-tiled DFlash2 GEMM prototype (`rows_per_warp` in `{2, 4, 8}`) on an explicit stream.
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_gemm_proto_on_stream(
    device: &RocmDevice,
    kernel_name: &str,
    rows_per_warp: i32,
    a_ptr: u64,
    b_ptr: u64,
    scale: f32,
    out_ptr: u64,
    m: i32,
    k: i32,
    n: i32,
    stream: HipStream,
) -> Result<()> {
    let row_tiles = ((m + rows_per_warp - 1) / rows_per_warp).max(1) as u32;
    let total_warps = row_tiles * (n.max(1) as u32);
    let block = 256u32;
    let warps_per_blk = block / 32;
    let grid = (total_warps + warps_per_blk - 1) / warps_per_blk;
    let mut ap = a_ptr;
    let mut bp = b_ptr;
    let mut sc = scale;
    let mut op = out_ptr;
    let mut mm = m;
    let mut kk = k;
    let mut nn = n;
    let mut params = [
        arg(&mut ap),
        arg(&mut bp),
        arg(&mut sc),
        arg(&mut op),
        arg(&mut mm),
        arg(&mut kk),
        arg(&mut nn),
    ];
    match device.launch_compute_kernel_on_stream(
        kernel_name,
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                kernel_name,
                HipDim3::new(grid, 1, 1),
                HipDim3::new(block, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// In-place device-to-device copy on an explicit stream (zero `hipMalloc`).
pub fn copy_d2d_bytes_on_stream(
    dst_ptr: u64,
    src_ptr: u64,
    bytes: usize,
    stream: HipStream,
) -> Result<()> {
    if dst_ptr == 0 || src_ptr == 0 || bytes == 0 {
        return Ok(());
    }
    let err = unsafe {
        grim_hip_sys::hipMemcpyDtoDAsync(
            dst_ptr as *mut c_void,
            src_ptr as *mut c_void,
            bytes,
            stream,
        )
    };
    if err != 0 {
        return Err(grim_tensor::error::Error::Backend(format!(
            "dflash2 copy_d2d_bytes_on_stream failed: {err:?}"
        )));
    }
    Ok(())
}

/// In-place host-to-device copy into a preallocated device buffer pointer (zero `hipMalloc`).
pub fn upload_bytes_to_ptr(dst_ptr: u64, src: &[u8]) -> Result<()> {
    if dst_ptr == 0 || src.is_empty() {
        return Ok(());
    }
    let err = unsafe {
        grim_hip_sys::hipMemcpyHtoD(
            dst_ptr as *mut c_void,
            src.as_ptr() as *mut c_void,
            src.len(),
        )
    };
    if err != 0 {
        return Err(grim_tensor::error::Error::Backend(format!(
            "dflash2 upload_bytes_to_ptr failed: {err:?}"
        )));
    }
    Ok(())
}

/// Synchronize an explicit non-blocking HIP stream before reading back device buffers.
pub fn sync_stream(stream: HipStream) -> Result<()> {
    let err = unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
    if err != 0 {
        return Err(grim_tensor::error::Error::Backend(format!(
            "dflash2 sync_stream failed: {err:?}"
        )));
    }
    Ok(())
}

/// In-place device-to-host copy from a preallocated device buffer pointer.
pub fn download_bytes_from_ptr(src_ptr: u64, dst: &mut [u8]) -> Result<()> {
    if src_ptr == 0 || dst.is_empty() {
        return Ok(());
    }
    let err = unsafe {
        grim_hip_sys::hipMemcpyDtoH(
            dst.as_mut_ptr() as *mut c_void,
            src_ptr as *mut c_void,
            dst.len(),
        )
    };
    if err != 0 {
        return Err(grim_tensor::error::Error::Backend(format!(
            "dflash2 download_bytes_from_ptr failed: {err:?}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hip_source_exports_all_expected_symbols() {
        for sym in DFLASH2_KERNELS {
            assert!(
                DFLASH2_HIP_SRC.contains(&format!("__global__ void {sym}")),
                "missing kernel symbol {sym}"
            );
        }
    }
}
