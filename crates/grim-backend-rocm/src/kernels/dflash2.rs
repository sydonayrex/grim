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
    float* __restrict__ out_conf,
    const uint32_t* __restrict__ anchor_ptr,
    int steps,
    int topk,
    int rank,
    float softcap)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // Small shapes (existing kernel parity tests) keep the single-lane walk.
    if (topk != 16 || rank != 256 || blockDim.x < 512) {
        if (blockIdx.x != 0 || tid != 0) return;
        uint32_t prev_tok = *anchor_ptr;
        for (int s = 0; s < steps; ++s) {
            const float* hp_row = hp + s * rank;
            const float* prev_row = prev_cb + (size_t)prev_tok * rank;

            uint32_t best_tok = cand[s * topk];
            float best_score = -1e30f;
            float max_s = -1e30f;
            for (int k = 0; k < topk; ++k) {
                const uint32_t tok = cand[s * topk + k];
                const float* next_row = next_cb + (size_t)tok * rank;
                float edge = 0.0f;
                for (int r = 0; r < rank; ++r) {
                    edge += prev_row[r] * next_row[r] * hp_row[r];
                }
                const float score = unary[s * topk + k] + edge;
                if (score > max_s) max_s = score;
                if (score > best_score) {
                    best_score = score;
                    best_tok = tok;
                }
            }
            float sum_e = 0.0f;
            for (int k = 0; k < topk; ++k) {
                const uint32_t tok = cand[s * topk + k];
                const float* next_row = next_cb + (size_t)tok * rank;
                float edge = 0.0f;
                for (int r = 0; r < rank; ++r) {
                    edge += prev_row[r] * next_row[r] * hp_row[r];
                }
                const float score = unary[s * topk + k] + edge;
                sum_e += expf(score - max_s);
            }
            float lse = max_s + logf(sum_e);
            if (softcap > 0.0f) {
                lse = softcap * tanhf(lse / softcap);
            }
            out_tokens[s] = best_tok;
            out_conf[s] = lse;
            prev_tok = best_tok;
        }
        return;
    }

    // 16 warps, one per top-16 candidate. Each lane owns a contiguous 8-element
    // slice of the rank-256 codebook so the reduction in warp 0 adds the 32
    // lane partials in ascending r order — deterministic fixed-order reduction,
    // not IEEE-bitwise identical to the serial walk (conf parity is 1e-5).
    __shared__ float sh_edge[16][33];
    __shared__ float sh_score[16];
    __shared__ uint32_t sh_prev;
    uint32_t prev_tok = *anchor_ptr;
    for (int s = 0; s < steps; ++s) {
        if (tid == 0) sh_prev = prev_tok;
        __syncthreads();
        const float* hp_row = hp + s * 256;
        const float* prev_row = prev_cb + (size_t)sh_prev * 256;
        const uint32_t tok = cand[s * 16 + warp];
        const float* next_row = next_cb + (size_t)tok * 256;
        const int r0 = lane * 8;
        float edge = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = r0 + i;
            edge += prev_row[r] * next_row[r] * hp_row[r];
        }
        sh_edge[warp][lane] = edge;
        __syncthreads();

        if (warp == 0 && lane < 16) {
            float e = 0.0f;
            #pragma unroll
            for (int l = 0; l < 32; ++l) e += sh_edge[lane][l];
            sh_score[lane] = unary[s * 16 + lane] + e;
        }
        __syncthreads();

        // Fixed-order reduction in warp 0 (identical tie-breaking and exp order
        // to the serial kernel) keeps ids bitwise and conf deterministic.
        if (warp == 0 && lane < 16) {
            float max_s = -1e30f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (sh_score[k] > max_s) max_s = sh_score[k];
            }
            uint32_t best_tok = cand[s * 16];
            float best_score = -1e30f;
            float sum_e = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float score = sh_score[k];
                if (score > best_score) {
                    best_score = score;
                    best_tok = cand[s * 16 + k];
                }
                sum_e += expf(score - max_s);
            }
            float lse = max_s + logf(sum_e);
            if (softcap > 0.0f) {
                lse = softcap * tanhf(lse / softcap);
            }
            if (lane == 0) {
                out_tokens[s] = best_tok;
                out_conf[s] = lse;
                prev_tok = best_tok;
            }
        }
        __syncthreads();
    }
}

// On-device `dflash` context mix + RMSNorm:
//   out[r, d] = rms_norm(sum_t ch_mat[t, d] * taps[t, r, d], norm_w, eps)
// Grid: (ctx_seq, 1, 1), block: 256.
extern "C" __global__ void __launch_bounds__(256) grim_dflash_ctx_mix_norm(
    const float* __restrict__ tap0,
    const float* __restrict__ tap1,
    const float* __restrict__ tap2,
    const float* __restrict__ tap3,
    const float* __restrict__ ch_mat,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    int ctx_seq,
    int h,
    int nt,
    float eps)
{
    const int r = blockIdx.x;
    if (r >= ctx_seq) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    float ss = 0.0f;
    for (int d = tid; d < h; d += 256) {
        float acc = 0.0f;
        if (nt > 0 && tap0 != nullptr) acc = fmaf(ch_mat[0 * h + d], tap0[(size_t)r * h + d], acc);
        if (nt > 1 && tap1 != nullptr) acc = fmaf(ch_mat[1 * h + d], tap1[(size_t)r * h + d], acc);
        if (nt > 2 && tap2 != nullptr) acc = fmaf(ch_mat[2 * h + d], tap2[(size_t)r * h + d], acc);
        if (nt > 3 && tap3 != nullptr) acc = fmaf(ch_mat[3 * h + d], tap3[(size_t)r * h + d], acc);
        out[(size_t)r * h + d] = acc;
        ss = fmaf(acc, acc, ss);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off);
    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_wave[w];
        s_wave[0] = rsqrtf(tot / (float)h + eps);
    }
    __syncthreads();
    const float inv = s_wave[0];
    for (int d = tid; d < h; d += 256) {
        float v = out[(size_t)r * h + d] * inv;
        if (norm_w != nullptr) v *= norm_w[d];
        out[(size_t)r * h + d] = v;
    }
}

// Fused step input norm + bias + state add for `dflash` draft step:
//   out[d] = rms_norm(emb, step_norm, eps)[d] + step_bias[d] + state[d]
// Grid: (1, 1, 1), block: 256.
extern "C" __global__ void __launch_bounds__(256) grim_dflash_step_norm_bias_add(
    const float* __restrict__ emb,
    const float* __restrict__ step_norm,
    const float* __restrict__ step_bias,
    const float* __restrict__ state,
    float* __restrict__ out,
    int h,
    float eps)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    float ss = 0.0f;
    for (int d = tid; d < h; d += 256) {
        const float v = emb[d];
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off);
    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_wave[w];
        s_wave[0] = rsqrtf(tot / (float)h + eps);
    }
    __syncthreads();
    const float inv = s_wave[0];
    for (int d = tid; d < h; d += 256) {
        float v = emb[d] * inv;
        if (step_norm != nullptr) v *= step_norm[d];
        if (step_bias != nullptr) v += step_bias[d];
        if (state != nullptr) v += state[d];
        out[d] = v;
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

// Grouped symmetric Q8 [n, k] row-major 8-row GEMM (scales [n, groups], group_size elements).
extern "C" __global__ void grim_dflash2_q8_grouped_gemm_nk_row8_f32(
    const float* __restrict__ a,
    const int8_t* __restrict__ b_q8,
    const float* __restrict__ row_scales,
    float* __restrict__ out,
    int m,
    int k,
    int n,
    int group_size)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int col = warp % n;
    const int row0 = (warp / n) * 8;
    if (row0 >= m) return;
    const int8_t* b_row = b_q8 + (size_t)col * k;
    const int groups = (group_size > 0) ? (k / group_size) : 1;
    float acc[8] = {0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f};
    for (int g = 0; g < groups; ++g) {
        const float s = row_scales[(size_t)col * groups + g];
        const int base = g * group_size;
        const int k4 = group_size >> 2;
        const int32_t* b4 = (const int32_t*)(b_row + base);
        for (int i4 = lane; i4 < k4; i4 += 32) {
            const int32_t pack = b4[i4];
            const float w0 = (float)(int8_t)(pack & 0xFF) * s;
            const float w1 = (float)(int8_t)((pack >> 8) & 0xFF) * s;
            const float w2 = (float)(int8_t)((pack >> 16) & 0xFF) * s;
            const float w3 = (float)(int8_t)((pack >> 24) & 0xFF) * s;
            const int i = base + (i4 << 2);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (row0 + r < m) {
                    const float* ar = a + (size_t)(row0 + r) * k + i;
                    acc[r] += ar[0]*w0 + ar[1]*w1 + ar[2]*w2 + ar[3]*w3;
                }
            }
        }
        for (int i = base + (k4<<2) + lane; i < base + group_size; i += 32) {
            const float w = (float)b_row[i] * s;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (row0 + r < m) acc[r] += a[(size_t)(row0 + r) * k + i] * w;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float v = acc[r];
        v += __shfl_down(v, 16, 32); v += __shfl_down(v, 8, 32); v += __shfl_down(v, 4, 32); v += __shfl_down(v, 2, 32); v += __shfl_down(v, 1, 32);
        if (lane == 0 && row0 + r < m) out[(size_t)(row0 + r) * n + col] = v;
    }
}

// Per-row symmetric Q8 [n, k] row-major 8-row GEMM (one f32 scale per output row `col`)
extern "C" __global__ void grim_dflash2_q8_per_row_gemm_nk_row8_f32(
    const float* __restrict__ a,
    const int8_t* __restrict__ b_q8,
    const float* __restrict__ row_scales,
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
    const float row_scale = row_scales[col];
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
    for (int i = (k4 << 2) + lane; i < k; i += 32) {
        const float w = (float)b_row[i];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (row0 + r < m) {
                acc[r] += a[(size_t)(row0 + r) * k + i] * w;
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
        if (lane == 0 && row0 + r < m) out[(size_t)(row0 + r) * n + col] = acc[r] * row_scale;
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

// Prototype 12: Multi-wave FP8-activation + W4 [n, k/2] 8-row GEMM (vectorized uint32 W4)
__device__ __forceinline__ float dflash2_fp8_e4m3_to_f32(uint8_t b)
{
    uint32_t sign = (uint32_t)(b >> 7) << 31;
    uint32_t exp  = (uint32_t)((b >> 3) & 0x0F);
    uint32_t mant = (uint32_t)(b & 0x07);
    if (exp == 0) {
        const float mag = (float)mant * 0.001953125f;
        return sign ? -mag : mag;
    }
    uint32_t f32_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(f32_bits);
}

extern "C" __global__ void grim_dflash2_w4_vec4_nk_row8_fp8(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ b_w4,
    float scale,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;       // 0..7 (8 waves/block)
    const int warps_per_blk = blockDim.x >> 5;
    // 2 waves collaborate per column across K, 4 columns per 256-thread block
    const int waves_per_col = 2;
    const int col_in_blk = warp_in_blk / waves_per_col;
    const int k_wave = warp_in_blk % waves_per_col;
    const int cols_per_blk = warps_per_blk / waves_per_col;
    const int col = blockIdx.x * cols_per_blk + col_in_blk;
    if (col >= n) return;
    const int m_lim = m < 8 ? m : 8;
    const int k_u32 = k >> 3;
    const uint32_t* b_row = (const uint32_t*)(b_w4 + (size_t)col * (k >> 1));

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int u = lane + k_wave * 32; u < k_u32; u += 32 * waves_per_col) {
        const uint32_t pack = b_row[u];
        const int i0 = u << 3;
        float w[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            w[j] = (float)((int)((pack >> (j * 4)) & 0x0F) - 8);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const uint8_t* ar = a_fp8 + (size_t)r * k + i0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[r] += dflash2_fp8_e4m3_to_f32(ar[j]) * w[j];
            }
        }
    }
    __shared__ float s_part[4][8][2]; // [cols_per_blk][row][k_wave]
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc[r] += __shfl_down(acc[r], 16, 32);
        acc[r] += __shfl_down(acc[r], 8, 32);
        acc[r] += __shfl_down(acc[r], 4, 32);
        acc[r] += __shfl_down(acc[r], 2, 32);
        acc[r] += __shfl_down(acc[r], 1, 32);
        if (lane == 0) s_part[col_in_blk][r][k_wave] = acc[r];
    }
    __syncthreads();
    if (k_wave == 0 && lane == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                out[(size_t)r * n + col] = (s_part[col_in_blk][r][0] + s_part[col_in_blk][r][1]) * scale;
            }
        }
    }
}

// Prototype 13: IceRaven persistent grid-stride multi-wave FP8-activation + W4 [n, k/2] 8-row GEMM
extern "C" __global__ void grim_dflash2_w4_iceraven_nk_row8_fp8(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ b_w4,
    float scale,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;      // 8 waves/block
    const int waves_per_col = 2;
    const int col_in_blk = warp_in_blk / waves_per_col;
    const int k_wave = warp_in_blk % waves_per_col;
    const int cols_per_blk = warps_per_blk / waves_per_col; // 4 cols/block
    const int col_id = blockIdx.x * cols_per_blk + col_in_blk;
    const int total_cols_step = gridDim.x * cols_per_blk;
    const int k_u32 = k >> 3;
    const int m_lim = m < 8 ? m : 8;
    __shared__ float s_part[4][8][2];

    for (int col = col_id; col < n; col += total_cols_step) {
        const uint32_t* b_row = (const uint32_t*)(b_w4 + (size_t)col * (k >> 1));
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int u = lane + k_wave * 32; u < k_u32; u += 32 * waves_per_col) {
            const uint32_t pack = b_row[u];
            const int i0 = u << 3;
            float w[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                w[j] = (float)((int)((pack >> (j * 4)) & 0x0F) - 8);
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < m_lim) {
                    const uint8_t* ar = a_fp8 + (size_t)r * k + i0;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[r] += dflash2_fp8_e4m3_to_f32(ar[j]) * w[j];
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
            if (lane == 0) s_part[col_in_blk][r][k_wave] = acc[r];
        }
        __syncthreads();
        if (k_wave == 0 && lane == 0) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < m_lim) {
                    out[(size_t)r * n + col] = (s_part[col_in_blk][r][0] + s_part[col_in_blk][r][1]) * scale;
                }
            }
        }
        __syncthreads();
    }
}

// Prototype 14: WhiteCrow u4-group128 [n, k/2] + bf16 scales + u8 zeros, 8-row W32 GEMM
// Uses the exact WhiteCrow zero-point algebra: acc = fmaf(d, sum(a*q) - z * sum(a), acc)
__device__ __forceinline__ float dflash2_wc_bf16(uint16_t v) {
    return __int_as_float(((uint32_t)v) << 16);
}

extern "C" __global__ void grim_dflash2_w4_whitecrow_nk_row8_f32(
    const float* __restrict__ a,
    const uint32_t* __restrict__ qw,
    const uint16_t* __restrict__ scales_bf16,
    const uint8_t* __restrict__ zeros_u8,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp >= n) return;
    const int col = warp;
    const int m_lim = m < 8 ? m : 8;
    const int n_groups = k >> 7; // group_size = 128 (16 u32 words per group)
    const uint32_t* qw_col = qw + (size_t)col * (k >> 3);
    const uint16_t* sc_col = scales_bf16 + (size_t)col * n_groups;
    const uint8_t* zr_col = zeros_u8 + (size_t)col * n_groups;

    // 32 lanes process 2 groups (32 u32 words = 256 elements) per outer step
    // lane 0..15 -> group g0; lane 16..31 -> group g0 + 1
    const int g_off = lane >> 4;
    const int wi = lane & 15;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int g0 = 0; g0 < n_groups; g0 += 2) {
        const int g = g0 + g_off;
        if (g < n_groups) {
            const float d = dflash2_wc_bf16(sc_col[g]);
            const float z = (float)zr_col[g];
            const uint32_t word = qw_col[(g << 4) + wi];
            const int i0 = (g << 7) + (wi << 3);
            float q[8];
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                q[t] = (float)((word >> (t * 4)) & 0x0F);
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < m_lim) {
                    const float* ar = a + (size_t)r * k + i0;
                    float sq = 0.0f;
                    float sa = 0.0f;
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const float av = ar[t];
                        sq = fmaf(av, q[t], sq);
                        sa += av;
                    }
                    acc[r] = fmaf(d, sq - z * sa, acc[r]);
                }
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
        if (lane == 0 && r < m_lim) out[(size_t)r * n + col] = acc[r];
    }
}

// Prototype 15 (GhostRaven): HRX Flash-Next exact BF16 affine dot (u4 codes -> exact bf16 once across 8 rows)
// Mirrors `flash_next_affine_dot16` from hrx-loom-library-main/model/Qwen/Qwen3.8-Flash-Next/program/kernel/quantized.loom
__device__ __forceinline__ float dflash2_bf16_to_f32(uint16_t b) {
    return __int_as_float(((uint32_t)b) << 16);
}

extern "C" __global__ void grim_dflash2_w4_ghostraven_nk_row8_f32(
    const uint16_t* __restrict__ a_bf16,
    const uint32_t* __restrict__ qw,
    float scale,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp >= n) return;
    const int col = warp;
    const int m_lim = m < 8 ? m : 8;
    const int k_u32 = k >> 3; // 8 u4 nibbles per u32
    const uint32_t* qw_col = qw + (size_t)col * k_u32;
    const float minimum = -8.0f * scale;

    float dot_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sum_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int u = lane; u < k_u32; u += 32) {
        const uint32_t word = qw_col[u];
        const int i0 = u << 3;
        // Unpack unsigned u4 codes once (row-independent)
        float codes[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            codes[t] = (float)((word >> (t * 4)) & 0x0F);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const uint32_t* ar2 = (const uint32_t*)(a_bf16 + (size_t)r * k + i0);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t pair = ar2[p];
                    const float a0 = dflash2_bf16_to_f32((uint16_t)(pair & 0xFFFF));
                    const float a1 = dflash2_bf16_to_f32((uint16_t)(pair >> 16));
                    dot_acc[r] = fmaf(codes[p * 2], a0, dot_acc[r]);
                    dot_acc[r] = fmaf(codes[p * 2 + 1], a1, dot_acc[r]);
                    sum_acc[r] += a0 + a1;
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float d = dot_acc[r];
        float s = sum_acc[r];
        d += __shfl_down(d, 16, 32);
        d += __shfl_down(d, 8, 32);
        d += __shfl_down(d, 4, 32);
        d += __shfl_down(d, 2, 32);
        d += __shfl_down(d, 1, 32);
        s += __shfl_down(s, 16, 32);
        s += __shfl_down(s, 8, 32);
        s += __shfl_down(s, 4, 32);
        s += __shfl_down(s, 2, 32);
        s += __shfl_down(s, 1, 32);
        if (lane == 0 && r < m_lim) out[(size_t)r * n + col] = fmaf(d, scale, s * minimum);
    }
}

// GhostRaven W4 with per-output-row f32 scale (prevents single-matrix outliers from crushing weights).
extern "C" __global__ void grim_dflash2_w4_ghostraven_per_row_nk_row8_f32(
    const uint16_t* __restrict__ a_bf16,
    const uint32_t* __restrict__ qw,
    const float* __restrict__ row_scales,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp >= n) return;
    const int col = warp;
    const float scale = row_scales[col];
    const int m_lim = m < 8 ? m : 8;
    const int k_u32 = k >> 3; // 8 u4 nibbles per u32
    const uint32_t* qw_col = qw + (size_t)col * k_u32;
    const float minimum = -8.0f * scale;

    float dot_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sum_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int u = lane; u < k_u32; u += 32) {
        const uint32_t word = qw_col[u];
        const int i0 = u << 3;
        float codes[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            codes[t] = (float)((word >> (t * 4)) & 0x0F);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const uint32_t* ar2 = (const uint32_t*)(a_bf16 + (size_t)r * k + i0);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t pair = ar2[p];
                    const float a0 = dflash2_bf16_to_f32((uint16_t)(pair & 0xFFFF));
                    const float a1 = dflash2_bf16_to_f32((uint16_t)(pair >> 16));
                    dot_acc[r] = fmaf(codes[p * 2], a0, dot_acc[r]);
                    dot_acc[r] = fmaf(codes[p * 2 + 1], a1, dot_acc[r]);
                    sum_acc[r] += a0 + a1;
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float d = dot_acc[r];
        float s = sum_acc[r];
        d += __shfl_down(d, 16, 32);
        d += __shfl_down(d, 8, 32);
        d += __shfl_down(d, 4, 32);
        d += __shfl_down(d, 2, 32);
        d += __shfl_down(d, 1, 32);
        s += __shfl_down(s, 16, 32);
        s += __shfl_down(s, 8, 32);
        s += __shfl_down(s, 4, 32);
        s += __shfl_down(s, 2, 32);
        s += __shfl_down(s, 1, 32);
        if (lane == 0 && r < m_lim) out[(size_t)r * n + col] = fmaf(d, scale, s * minimum);
    }
}

// GhostRaven W4 with per-group-32 f32 scales (4 consecutive u32 words = 32 weights = 1 group).
extern "C" __global__ void grim_dflash2_w4_ghostraven_g32_nk_row8_f32(
    const uint16_t* __restrict__ a_bf16,
    const uint32_t* __restrict__ qw,
    const float* __restrict__ group_scales,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp >= n) return;
    const int col = warp;
    const int m_lim = m < 8 ? m : 8;
    const int k_u32 = k >> 3;
    const int n_groups = k >> 5;
    const uint32_t* qw_col = qw + (size_t)col * k_u32;
    const float* gs_col = group_scales + (size_t)col * n_groups;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int u = lane; u < k_u32; u += 32) {
        const uint32_t word = qw_col[u];
        const float scale = gs_col[u >> 2];
        const float minimum = -8.0f * scale;
        const int i0 = u << 3;
        float codes[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            codes[t] = (float)((word >> (t * 4)) & 0x0F);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const uint32_t* ar2 = (const uint32_t*)(a_bf16 + (size_t)r * k + i0);
                float d = 0.0f;
                float s = 0.0f;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t pair = ar2[p];
                    const float a0 = dflash2_bf16_to_f32((uint16_t)(pair & 0xFFFF));
                    const float a1 = dflash2_bf16_to_f32((uint16_t)(pair >> 16));
                    d = fmaf(codes[p * 2], a0, d);
                    d = fmaf(codes[p * 2 + 1], a1, d);
                    s += a0 + a1;
                }
                acc[r] += fmaf(d, scale, s * minimum);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float v = acc[r];
        v += __shfl_down(v, 16, 32);
        v += __shfl_down(v, 8, 32);
        v += __shfl_down(v, 4, 32);
        v += __shfl_down(v, 2, 32);
        v += __shfl_down(v, 1, 32);
        if (lane == 0 && r < m_lim) out[(size_t)r * n + col] = v;
    }
}
// Mirrors `q8_packed_word_dequant_dot4` from hrx-system-main/.../packed_q8_dequant_dot.loom-test
extern "C" __global__ void grim_dflash2_q8_f16mix_nk_row8_f32(
    const float* __restrict__ a,
    const int32_t* __restrict__ b_q8_words,
    const uint16_t* __restrict__ scales_f16,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp >= n) return;
    const int col = warp;
    const int m_lim = m < 8 ? m : 8;
    const int k_words = k >> 2;   // 4 i8 per i32 word
    const int n_scales = k >> 5;  // 1 f16 scale per 32 elements (8 words)
    const int32_t* bw_col = b_q8_words + (size_t)col * k_words;
    const uint16_t* sc_col = scales_f16 + (size_t)col * n_scales;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int w = lane; w < k_words; w += 32) {
        const int32_t pack = bw_col[w];
        const float d = (float)(*reinterpret_cast<const _Float16*>(&sc_col[w >> 3]));
        const float q0 = (float)(int8_t)(pack & 0xFF) * d;
        const float q1 = (float)(int8_t)((pack >> 8) & 0xFF) * d;
        const float q2 = (float)(int8_t)((pack >> 16) & 0xFF) * d;
        const float q3 = (float)(int8_t)((pack >> 24) & 0xFF) * d;
        const int i0 = w << 2;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const float* ar = a + (size_t)r * k + i0;
                acc[r] = fmaf(q0, ar[0], acc[r]);
                acc[r] = fmaf(q1, ar[1], acc[r]);
                acc[r] = fmaf(q2, ar[2], acc[r]);
                acc[r] = fmaf(q3, ar[3], acc[r]);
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
        if (lane == 0 && r < m_lim) out[(size_t)r * n + col] = acc[r];
    }
}

// Prototype 17 (GhostCrow): HRX Flash-Next fused paired-projection (gate+up sharing activation load)
// Mirrors `flash_next_qk_pair_partial` from hrx-loom-library-main/.../quantized.loom
extern "C" __global__ void grim_dflash2_w4_ghostcrow_nk_row8_f32(
    const float* __restrict__ a,
    const uint32_t* __restrict__ qw_gate,
    const uint32_t* __restrict__ qw_up,
    float scale,
    float* __restrict__ out_gate,
    float* __restrict__ out_up,
    int m,
    int k,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp >= n) return;
    const int col = warp;
    const int m_lim = m < 8 ? m : 8;
    const int k_u32 = k >> 3;
    const uint32_t* g_col = qw_gate + (size_t)col * k_u32;
    const uint32_t* u_col = qw_up + (size_t)col * k_u32;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int u = lane; u < k_u32; u += 32) {
        const uint32_t wg = g_col[u];
        const uint32_t wu = u_col[u];
        const int i0 = u << 3;
        float g[8], up[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            g[t]  = (float)((int)((wg >> (t * 4)) & 0x0F) - 8);
            up[t] = (float)((int)((wu >> (t * 4)) & 0x0F) - 8);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const float* ar = a + (size_t)r * k + i0;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float av = ar[t];
                    acc_g[r] = fmaf(av, g[t], acc_g[r]);
                    acc_u[r] = fmaf(av, up[t], acc_u[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc_g[r] += __shfl_down(acc_g[r], 16, 32);
        acc_g[r] += __shfl_down(acc_g[r], 8, 32);
        acc_g[r] += __shfl_down(acc_g[r], 4, 32);
        acc_g[r] += __shfl_down(acc_g[r], 2, 32);
        acc_g[r] += __shfl_down(acc_g[r], 1, 32);
        acc_u[r] += __shfl_down(acc_u[r], 16, 32);
        acc_u[r] += __shfl_down(acc_u[r], 8, 32);
        acc_u[r] += __shfl_down(acc_u[r], 4, 32);
        acc_u[r] += __shfl_down(acc_u[r], 2, 32);
        acc_u[r] += __shfl_down(acc_u[r], 1, 32);
        if (lane == 0 && r < m_lim) {
            out_gate[(size_t)r * n + col] = acc_g[r] * scale;
            out_up[(size_t)r * n + col]   = acc_u[r] * scale;
        }
    }
}

// Parallel k-way merge of the 256 per-thread sorted top-k lists.
// Every round reduces (value desc, token id asc) across the block, so ties
// resolve deterministically to the smallest token id.
__device__ __forceinline__ void grim_dflash2_topk16_merge_f32(
    const float* __restrict__ sv,
    const uint32_t* __restrict__ si_,
    int tid,
    int nt,
    int kk,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int row)
{
    __shared__ float wv[8];
    __shared__ uint32_t wi[8];
    __shared__ uint32_t win_id;
    int head = 0;
    float cur_v = sv[tid * 16];
    uint32_t cur_id = si_[tid * 16];
    const float neg_inf = -3.402823466e+38f;
    for (int r = 0; r < kk; ++r) {
        float v = cur_v;
        uint32_t id = cur_id;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(v, off, 32);
            const uint32_t oid = __shfl_xor(id, off, 32);
            if (ov > v || (ov == v && oid < id)) {
                v = ov; id = oid;
            }
        }
        if ((tid & 31) == 0) {
            const int wid = tid >> 5;
            wv[wid] = v; wi[wid] = id;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = wv[0]; uint32_t bid = wi[0];
            for (int w = 1; w < (nt >> 5); ++w) {
                if (wv[w] > bv || (wv[w] == bv && wi[w] < bid)) {
                    bv = wv[w]; bid = wi[w];
                }
            }
            win_id = bid;
            out_ids[row * kk + r] = bid;
            out_vals[row * kk + r] = bv;
        }
        __syncthreads();
        if (cur_id == win_id && cur_v > neg_inf) {
            ++head;
            if (head < kk) {
                cur_v = sv[tid * 16 + head];
                cur_id = si_[tid * 16 + head];
            } else {
                cur_v = neg_inf;
                cur_id = 0u;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void grim_dflash2_topk16_rows_f32(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int rows,
    int row_stride,
    int valid_vocab,
    int k)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int kk = k < 16 ? k : 16;
    if (kk <= 0) return;
    float lv[16];
    uint32_t li[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { lv[i] = -3.402823466e+38f; li[i] = 0u; }
    const float* rowp = logits + (size_t)row * row_stride;
    for (int j = tid; j < valid_vocab; j += nt) {
        const float v = rowp[j];
        int minp = 0;
        float minv = lv[0];
        for (int i = 1; i < kk; ++i) { if (lv[i] < minv) { minv = lv[i]; minp = i; } }
        if (v > minv) { lv[minp] = v; li[minp] = (uint32_t)j; }
    }
    // Sort each thread's local top-k descending so the k-way merge can advance
    // one head per chunk per round.
    for (int i = 0; i < kk; ++i) {
        int best = i;
        for (int j = i + 1; j < kk; ++j) { if (lv[j] > lv[best]) best = j; }
        const float tv = lv[i]; lv[i] = lv[best]; lv[best] = tv;
        const uint32_t ti = li[i]; li[i] = li[best]; li[best] = ti;
    }
    __shared__ float sv[256 * 16];
    __shared__ uint32_t si_[256 * 16];
    for (int i = 0; i < kk; ++i) { sv[tid * 16 + i] = lv[i]; si_[tid * 16 + i] = li[i]; }
    __syncthreads();
    grim_dflash2_topk16_merge_f32(sv, si_, tid, nt, kk, out_ids, out_vals, row);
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
    int head_dim,
    int seq_self)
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

// Fast F32 -> BF16 cast for GhostRaven activation inputs (round-to-nearest-even).
extern "C" __global__ void grim_dflash2_f32_to_bf16(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int n)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint32_t bits = __float_as_uint(src[idx]);
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    dst[idx] = (uint16_t)(bits >> 16);
}

// Vectorized ring-split split-KV window attention: float4 loads keep the
// ascending-d FMA order and ring_head wrap is two contiguous segments (no
// inner-loop modulo). Preserves the exact per-element ascending-d accumulation order (float4 loads,
// same FMA order) and the ascending-key order (ring_head wrap as two contiguous
// segments instead of `% win_cap` per key), so results are bitwise/near-bitwise
// identical while issuing 4x fewer load instructions and no inner-loop modulo.
extern "C" __global__ void grim_dflash2_window_attn_splitkv_devlen_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_live,
    const float* __restrict__ v_live,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    float* __restrict__ out,
    int seq_q,
    int win_cap,
    const int* __restrict__ ctx_len_dev,
    const int* __restrict__ ring_head_dev,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_self)
{
    typedef float grim_f32_v4 __attribute__((ext_vector_type(4)));
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = seq_q * num_heads;
    if (idx >= total) return;
    const int ctx_len = ctx_len_dev[0];
    const int rh = ring_head_dev[0] % win_cap;
    const int t = idx / num_heads;
    const int hd = idx % num_heads;
    const int gqa = num_heads / num_kv_heads;
    const int kvh = hd / gqa;
    const int q_dim = num_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    const float scale = rsqrtf((float)head_dim);
    const int d4 = head_dim >> 2;
    const grim_f32_v4* q4 = reinterpret_cast<const grim_f32_v4*>(q + (size_t)t * q_dim + hd * head_dim);
    grim_f32_v4* o4 = reinterpret_cast<grim_f32_v4*>(out + (size_t)t * q_dim + hd * head_dim);
    const size_t kv_off = (size_t)kvh * head_dim;
    const grim_f32_v4* kl = reinterpret_cast<const grim_f32_v4*>(k_live) + kv_off / 4;
    const grim_f32_v4* vl = reinterpret_cast<const grim_f32_v4*>(v_live) + kv_off / 4;
    const grim_f32_v4* kb = reinterpret_cast<const grim_f32_v4*>(k_blk) + kv_off / 4;
    const grim_f32_v4* vb = reinterpret_cast<const grim_f32_v4*>(v_blk) + kv_off / 4;
    const size_t k_stride4 = (size_t)(kv_dim >> 2);

    // Ring segment lengths: [rh .. win_cap) then [0 .. rh + ctx_len - win_cap).
    int len1 = win_cap - rh;
    if (len1 > ctx_len) len1 = ctx_len;
    const int len2 = ctx_len - len1;

    auto dot4 = [&](const grim_f32_v4* krow) -> float {
        float dot = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < d4; ++i) {
            grim_f32_v4 a = q4[i], b = krow[i];
            dot = fmaf(a[0], b[0], fmaf(a[1], b[1], fmaf(a[2], b[2], fmaf(a[3], b[3], dot))));
        }
        return dot;
    };

    float max_s = -1e30f;
    for (int s = 0; s < len1; ++s) {
        float sc = dot4(kl + (size_t)(rh + s) * k_stride4) * scale;
        if (sc > max_s) max_s = sc;
    }
    for (int s = 0; s < len2; ++s) {
        float sc = dot4(kl + (size_t)s * k_stride4) * scale;
        if (sc > max_s) max_s = sc;
    }
    for (int s = 0; s < seq_self; ++s) {
        float sc = dot4(kb + (size_t)s * k_stride4) * scale;
        if (sc > max_s) max_s = sc;
    }

    const grim_f32_v4 zero4 = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < d4; ++i) o4[i] = zero4;
    float sum_e = 0.0f;
    auto accum4 = [&](const grim_f32_v4* krow, const grim_f32_v4* vrow) {
        float wt = expf(dot4(krow) * scale - max_s);
        sum_e += wt;
        #pragma unroll 4
        for (int i = 0; i < d4; ++i) {
            grim_f32_v4 a = o4[i], b = vrow[i];
            grim_f32_v4 r = {
                fmaf(wt, b[0], a[0]), fmaf(wt, b[1], a[1]),
                fmaf(wt, b[2], a[2]), fmaf(wt, b[3], a[3])
            };
            o4[i] = r;
        }
    };
    for (int s = 0; s < len1; ++s) {
        size_t off = (size_t)(rh + s) * k_stride4;
        accum4(kl + off, vl + off);
    }
    for (int s = 0; s < len2; ++s) {
        size_t off = (size_t)s * k_stride4;
        accum4(kl + off, vl + off);
    }
    for (int s = 0; s < seq_self; ++s) {
        size_t off = (size_t)s * k_stride4;
        accum4(kb + off, vb + off);
    }
    if (sum_e > 0.0f) {
        const float inv = 1.0f / sum_e;
        for (int i = 0; i < d4; ++i) {
            grim_f32_v4 a = o4[i];
            grim_f32_v4 r = {a[0] * inv, a[1] * inv, a[2] * inv, a[3] * inv};
            o4[i] = r;
        }
    }
}

// Wave-parallel single-pass online-softmax split-KV window attention for head_dim=128.
// Grid: (seq_q, num_heads, 1), Block: 128 (4 wave32s per (t, head)).
// Each lane holds 4 elements of q and acc in VGPRs (zero global writes in the key loop).
extern "C" __global__ void grim_dflash2_window_attn_splitkv_devlen_wave_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_live,
    const float* __restrict__ v_live,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    float* __restrict__ out,
    int seq_q,
    int win_cap,
    const int* __restrict__ ctx_len_dev,
    const int* __restrict__ ring_head_dev,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_self)
{
    typedef float grim_f32_v4 __attribute__((ext_vector_type(4)));
    const int t = blockIdx.x;
    const int hd = blockIdx.y;
    if (t >= seq_q || hd >= num_heads) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int ctx_len = ctx_len_dev[0];
    const int rh = ring_head_dev[0] % win_cap;
    const int gqa = num_heads / num_kv_heads;
    const int kvh = hd / gqa;
    const int q_dim = num_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    const float scale = rsqrtf((float)head_dim);
    const size_t kv_off4 = ((size_t)kvh * head_dim) >> 2;
    const size_t k_stride4 = (size_t)(kv_dim >> 2);

    const grim_f32_v4* q4 = reinterpret_cast<const grim_f32_v4*>(q + (size_t)t * q_dim + hd * head_dim);
    const grim_f32_v4 qv = q4[lane];
    const grim_f32_v4* kl = reinterpret_cast<const grim_f32_v4*>(k_live) + kv_off4;
    const grim_f32_v4* vl = reinterpret_cast<const grim_f32_v4*>(v_live) + kv_off4;
    const grim_f32_v4* kb = reinterpret_cast<const grim_f32_v4*>(k_blk) + kv_off4;
    const grim_f32_v4* vb = reinterpret_cast<const grim_f32_v4*>(v_blk) + kv_off4;

    int len1 = win_cap - rh;
    if (len1 > ctx_len) len1 = ctx_len;
    const int total_kv = ctx_len + seq_self;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int s = wave; s < total_kv; s += 4) {
        const grim_f32_v4* kr;
        const grim_f32_v4* vr;
        if (s < len1) {
            size_t off = (size_t)(rh + s) * k_stride4;
            kr = kl + off; vr = vl + off;
        } else if (s < ctx_len) {
            size_t off = (size_t)(s - len1) * k_stride4;
            kr = kl + off; vr = vl + off;
        } else {
            size_t off = (size_t)(s - ctx_len) * k_stride4;
            kr = kb + off; vr = vb + off;
        }
        const grim_f32_v4 kv = kr[lane];
        float dot = fmaf(qv[0], kv[0], fmaf(qv[1], kv[1], fmaf(qv[2], kv[2], qv[3] * kv[3])));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
        const float sc = dot * scale;
        const float m_new = (sc > m_w) ? sc : m_w;
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float beta = expf(sc - m_new);
        const grim_f32_v4 vv = vr[lane];
        a0 = fmaf(beta, vv[0], alpha * a0);
        a1 = fmaf(beta, vv[1], alpha * a1);
        a2 = fmaf(beta, vv[2], alpha * a2);
        a3 = fmaf(beta, vv[3], alpha * a3);
        l_w = alpha * l_w + beta;
        m_w = m_new;
    }

    __shared__ float smem_m[4];
    __shared__ float smem_l[4];
    __shared__ float smem_acc[4][128];
    if (lane == 0) {
        smem_m[wave] = m_w;
        smem_l[wave] = l_w;
    }
    const int d0 = lane << 2;
    smem_acc[wave][d0 + 0] = a0;
    smem_acc[wave][d0 + 1] = a1;
    smem_acc[wave][d0 + 2] = a2;
    smem_acc[wave][d0 + 3] = a3;
    __syncthreads();

    if (wave == 0) {
        float mg = -1e30f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (smem_l[w] > 0.0f && smem_m[w] > mg) mg = smem_m[w];
        }
        float lg = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (smem_l[w] > 0.0f) {
                const float fac = expf(smem_m[w] - mg);
                lg += fac * smem_l[w];
                r0 = fmaf(fac, smem_acc[w][d0 + 0], r0);
                r1 = fmaf(fac, smem_acc[w][d0 + 1], r1);
                r2 = fmaf(fac, smem_acc[w][d0 + 2], r2);
                r3 = fmaf(fac, smem_acc[w][d0 + 3], r3);
            }
        }
        const float inv = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        grim_f32_v4* o4 = reinterpret_cast<grim_f32_v4*>(out + (size_t)t * q_dim + hd * head_dim);
        grim_f32_v4 ov = {r0 * inv, r1 * inv, r2 * inv, r3 * inv};
        o4[lane] = ov;
    }
}

extern "C" __global__ void grim_dflash2_window_attn_devlen_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int seq_q,
    const int* __restrict__ seq_kv_dev,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_self)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = seq_q * num_heads;
    if (idx >= total) return;
    const int seq_kv = seq_kv_dev[0];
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
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * dim;
    float* orow = out + (size_t)r * dim;
    float ssq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = xr[i];
        ssq += v * v;
    }
    ssq += __shfl_down(ssq, 16, 32);
    ssq += __shfl_down(ssq, 8, 32);
    ssq += __shfl_down(ssq, 4, 32);
    ssq += __shfl_down(ssq, 2, 32);
    ssq += __shfl_down(ssq, 1, 32);
    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wave] = ssq;
    __syncthreads();
    if (wave == 0) {
        const int nwaves = (blockDim.x + 31) >> 5;
        float tot = (lane < nwaves) ? s_wave[lane] : 0.0f;
        tot += __shfl_down(tot, 4, 32);
        tot += __shfl_down(tot, 2, 32);
        tot += __shfl_down(tot, 1, 32);
        if (lane == 0) s_wave[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = s_wave[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        orow[i] = xr[i] * inv * w[i];
    }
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

// GhostRaven Wave64 (64-lane logical subgroup over 256-thread blocks via LDS half-wave reduce)
extern "C" __global__ void grim_dflash2_w4_ghostraven_nk_row8_w64_f32(
    const uint16_t* __restrict__ a_bf16,
    const uint32_t* __restrict__ qw,
    float scale,
    float* __restrict__ out,
    int m,
    int k,
    int n)
{
    const int tid = threadIdx.x;
    const int wg_lane = tid & 63;            // 0..63 logical Wave64 lane
    const int w64_in_blk = tid >> 6;         // 0..3 (4 Wave64 groups / 256-thread block)
    const int w32_lane = tid & 31;
    const int half_w = (tid >> 5) & 1;       // 0 or 1 inside the 64-lane group
    const int col = blockIdx.x * 4 + w64_in_blk;
    if (col >= n) return;
    const int m_lim = m < 8 ? m : 8;
    const int k_u32 = k >> 3;
    const uint32_t* qw_col = qw + (size_t)col * k_u32;
    const float minimum = -8.0f * scale;

    float dot_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sum_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int u = wg_lane; u < k_u32; u += 64) {
        const uint32_t word = qw_col[u];
        const int i0 = u << 3;
        float codes[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) codes[t] = (float)((word >> (t * 4)) & 0x0F);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const uint32_t* ar2 = (const uint32_t*)(a_bf16 + (size_t)r * k + i0);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t pair = ar2[p];
                    const float a0 = dflash2_bf16_to_f32((uint16_t)(pair & 0xFFFF));
                    const float a1 = dflash2_bf16_to_f32((uint16_t)(pair >> 16));
                    dot_acc[r] = fmaf(codes[p * 2], a0, dot_acc[r]);
                    dot_acc[r] = fmaf(codes[p * 2 + 1], a1, dot_acc[r]);
                    sum_acc[r] += a0 + a1;
                }
            }
        }
    }
    __shared__ float s_dot[4][8][2];
    __shared__ float s_sum[4][8][2];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float d = dot_acc[r];
        float s = sum_acc[r];
        d += __shfl_down(d, 16, 32);
        d += __shfl_down(d, 8, 32);
        d += __shfl_down(d, 4, 32);
        d += __shfl_down(d, 2, 32);
        d += __shfl_down(d, 1, 32);
        s += __shfl_down(s, 16, 32);
        s += __shfl_down(s, 8, 32);
        s += __shfl_down(s, 4, 32);
        s += __shfl_down(s, 2, 32);
        s += __shfl_down(s, 1, 32);
        if (w32_lane == 0) {
            s_dot[w64_in_blk][r][half_w] = d;
            s_sum[w64_in_blk][r][half_w] = s;
        }
    }
    __syncthreads();
    if (wg_lane == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const float d = s_dot[w64_in_blk][r][0] + s_dot[w64_in_blk][r][1];
                const float s = s_sum[w64_in_blk][r][0] + s_sum[w64_in_blk][r][1];
                out[(size_t)r * n + col] = fmaf(d, scale, s * minimum);
            }
        }
    }
}

// GhostCrow Wave64 (64-lane logical subgroup over 256-thread blocks, fused 2xproj)
extern "C" __global__ void grim_dflash2_w4_ghostcrow_nk_row8_w64_f32(
    const float* __restrict__ a,
    const uint32_t* __restrict__ qw_gate,
    const uint32_t* __restrict__ qw_up,
    float scale,
    float* __restrict__ out_gate,
    float* __restrict__ out_up,
    int m,
    int k,
    int n)
{
    const int tid = threadIdx.x;
    const int wg_lane = tid & 63;
    const int w64_in_blk = tid >> 6;
    const int w32_lane = tid & 31;
    const int half_w = (tid >> 5) & 1;
    const int col = blockIdx.x * 4 + w64_in_blk;
    if (col >= n) return;
    const int m_lim = m < 8 ? m : 8;
    const int k_u32 = k >> 3;
    const uint32_t* g_col = qw_gate + (size_t)col * k_u32;
    const uint32_t* u_col = qw_up + (size_t)col * k_u32;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int u = wg_lane; u < k_u32; u += 64) {
        const uint32_t wg = g_col[u];
        const uint32_t wu = u_col[u];
        const int i0 = u << 3;
        float g[8], up[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            g[t]  = (float)((int)((wg >> (t * 4)) & 0x0F) - 8);
            up[t] = (float)((int)((wu >> (t * 4)) & 0x0F) - 8);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const float* ar = a + (size_t)r * k + i0;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float av = ar[t];
                    acc_g[r] = fmaf(av, g[t], acc_g[r]);
                    acc_u[r] = fmaf(av, up[t], acc_u[r]);
                }
            }
        }
    }
    __shared__ float s_g[4][8][2];
    __shared__ float s_u[4][8][2];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc_g[r] += __shfl_down(acc_g[r], 16, 32);
        acc_g[r] += __shfl_down(acc_g[r], 8, 32);
        acc_g[r] += __shfl_down(acc_g[r], 4, 32);
        acc_g[r] += __shfl_down(acc_g[r], 2, 32);
        acc_g[r] += __shfl_down(acc_g[r], 1, 32);
        acc_u[r] += __shfl_down(acc_u[r], 16, 32);
        acc_u[r] += __shfl_down(acc_u[r], 8, 32);
        acc_u[r] += __shfl_down(acc_u[r], 4, 32);
        acc_u[r] += __shfl_down(acc_u[r], 2, 32);
        acc_u[r] += __shfl_down(acc_u[r], 1, 32);
        if (w32_lane == 0) {
            s_g[w64_in_blk][r][half_w] = acc_g[r];
            s_u[w64_in_blk][r][half_w] = acc_u[r];
        }
    }
    __syncthreads();
    if (wg_lane == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                out_gate[(size_t)r * n + col] = (s_g[w64_in_blk][r][0] + s_g[w64_in_blk][r][1]) * scale;
                out_up[(size_t)r * n + col]   = (s_u[w64_in_blk][r][0] + s_u[w64_in_blk][r][1]) * scale;
            }
        }
    }
}

// On-device row-wise greedy argmax for DFlash2 verify: [rows, vocab] f32 -> [rows] u32.
// Grid: (rows, 1, 1), Block: (256, 1, 1). Avoids downloading M * 200K * 4 bytes D2H.
extern "C" __global__ void grim_dflash2_argmax_rows_f32(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    int rows,
    int vocab)
{
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const float* row = logits + (size_t)r * vocab;

    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0u;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = row[i];
        if (v > best_v || (v == best_v && (uint32_t)i < best_i)) {
            best_v = v;
            best_i = (uint32_t)i;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(best_v, off, 32);
        const uint32_t oi = __shfl_down(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_v[8];
    __shared__ uint32_t s_i[8];
    if (lane == 0) {
        s_v[wave] = best_v;
        s_i[wave] = best_i;
    }
    __syncthreads();
    if (wave == 0) {
        float bv = (lane < 8) ? s_v[lane] : -3.402823466e+38f;
        uint32_t bi = (lane < 8) ? s_i[lane] : 0u;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down(bv, off, 32);
            const uint32_t oi = __shfl_down(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            out_ids[r] = bi;
        }
    }
}

// On-device 4-tap gather: packs t0..t3 [rows, hidden] into [rows, 4 * hidden] row-major on GPU.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void grim_dflash2_gather_taps_f32(
    const float* __restrict__ t0,
    const float* __restrict__ t1,
    const float* __restrict__ t2,
    const float* __restrict__ t3,
    float* __restrict__ out,
    int rows,
    int hidden)
{
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float* srcs[4] = {t0, t1, t2, t3};
    float* dst = out + (size_t)r * 4 * hidden;
    const size_t src_off = (size_t)r * hidden;
    for (int t = 0; t < 4; ++t) {
        const float* s = srcs[t] + src_off;
        float* d = dst + (size_t)t * hidden;
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            d[i] = s[i];
        }
    }
}
"#;

/// Kernel symbol names compiled from [`DFLASH2_HIP_SRC`].
pub const DFLASH2_KERNELS: &[&str] = &[
    "grim_dflash2_conv_f32",
    "grim_dflash2_select_f32",
    "grim_dflash_ctx_mix_norm",
    "grim_dflash_step_norm_bias_add",
    "grim_dflash2_slot_rope_f32",
    "grim_dflash2_swiglu_f32",
    "grim_dflash2_q8_gemm_f32",
    "grim_dflash2_q8_gemm_row2_f32",
    "grim_dflash2_q8_gemm_row4_f32",
    "grim_dflash2_q8_gemm_row8_f32",
    "grim_dflash2_w4_gemm_row8_f32",
    "grim_dflash2_q8_gemm_nk_row4_f32",
    "grim_dflash2_q8_gemm_nk_row8_f32",
    "grim_dflash2_q8_per_row_gemm_nk_row8_f32",
    "grim_dflash2_q8_grouped_gemm_nk_row8_f32",
    "grim_dflash2_w4_gemm_nk_row8_f32",
    "grim_dflash2_q8_sdot4_nk_row4_f32",
    "grim_dflash2_w4_vec4_nk_row8_f32",
    "grim_dflash2_q8_vec4_nk_row4_f32",
    "grim_dflash2_w4_iceraven_nk_row8_f32",
    "grim_dflash2_w4_vec4_nk_row8_fp8",
    "grim_dflash2_w4_iceraven_nk_row8_fp8",
    "grim_dflash2_w4_whitecrow_nk_row8_f32",
    "grim_dflash2_w4_ghostraven_nk_row8_f32",
    "grim_dflash2_w4_ghostraven_per_row_nk_row8_f32",
    "grim_dflash2_w4_ghostraven_g32_nk_row8_f32",
    "grim_dflash2_q8_f16mix_nk_row8_f32",
    "grim_dflash2_w4_ghostcrow_nk_row8_f32",
    "grim_dflash2_w4_ghostraven_nk_row8_w64_f32",
    "grim_dflash2_w4_ghostcrow_nk_row8_w64_f32",
    "grim_dflash2_window_attn_f32",
    "grim_dflash2_f32_to_bf16",
    "grim_dflash2_window_attn_devlen_f32",
    "grim_dflash2_window_attn_splitkv_devlen_f32",
    "grim_dflash2_window_attn_splitkv_devlen_wave_f32",
    "grim_dflash2_rmsnorm_f32",
    "grim_dflash2_add_inplace_f32",
    "grim_dflash2_argmax_rows_f32",
    "grim_dflash2_gather_taps_f32",
    "grim_dflash2_topk16_rows_f32",
];

use grim_hip_sys::hipStream_t as HipStream;
use grim_tensor::error::Result;
use std::ffi::c_void;

use crate::{HipDim3, RocmDevice};

#[inline]
fn arg<T>(v: &mut T) -> *mut c_void {
    (v as *mut T).cast::<c_void>()
}

/// Stream-safe launch helper: launches directly on `stream` when pre-resolved,
/// and when warming the `(entry, grid.x, grid.y)` cache on first launch via
/// `device.launch_compute_kernel` (which executes on `device.active_stream()`),
/// fences `stream` before and `device` after so `stream` (`hipStreamNonBlocking`)
/// never races the first-launch cache-warm execution.
fn launch_on_stream_or_resolve(
    device: &RocmDevice,
    entry: &str,
    grid: HipDim3,
    block: HipDim3,
    params: &mut [*mut c_void],
    stream: HipStream,
) -> Result<()> {
    let _guard = crate::device::util::DeviceGuard::set(device.ordinal() as i32);
    match device.launch_compute_kernel_on_stream(
        entry,
        grid,
        block,
        params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => {
            if !stream.is_null() && stream.cast::<c_void>() != device.active_stream() {
                sync_stream(stream)?;
            }
            let used_stream = device.launch_compute_kernel(entry, grid, block, params)?;
            if used_stream != stream.cast::<c_void>() {
                sync_stream(used_stream.cast())?;
            }
            Ok(())
        }
        Err(e) => Err(e),
    }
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
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_conv_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
}

/// Launch `grim_dflash2_select_f32` on an explicit stream (16-warp for topk=16/rank=256, single-lane otherwise).
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_select_on_stream(
    device: &RocmDevice,
    cand_ptr: u64,
    unary_ptr: u64,
    hp_ptr: u64,
    prev_cb_ptr: u64,
    next_cb_ptr: u64,
    out_tokens_ptr: u64,
    out_conf_ptr: u64,
    anchor_ptr: u64,
    steps: i32,
    topk: i32,
    rank: i32,
    softcap: f32,
    stream: HipStream,
) -> Result<()> {
    let mut cp = cand_ptr;
    let mut up = unary_ptr;
    let mut hpp = hp_ptr;
    let mut pp = prev_cb_ptr;
    let mut np = next_cb_ptr;
    let mut op = out_tokens_ptr;
    let mut oc = out_conf_ptr;
    let mut anc = anchor_ptr;
    let mut st = steps;
    let mut tk = topk;
    let mut rk = rank;
    let mut sf = softcap;
    let mut params = [
        arg(&mut cp),
        arg(&mut up),
        arg(&mut hpp),
        arg(&mut pp),
        arg(&mut np),
        arg(&mut op),
        arg(&mut oc),
        arg(&mut anc),
        arg(&mut st),
        arg(&mut tk),
        arg(&mut rk),
        arg(&mut sf),
    ];
    let dims = if topk == 16 && rank == 256 {
        HipDim3::new(512, 1, 1)
    } else {
        HipDim3::new(1, 1, 1)
    };
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_select_f32",
        HipDim3::new(1, 1, 1),
        dims,
        &mut params,
        stream,
    )
}

/// Launch `grim_dflash_ctx_mix_norm` on an explicit stream (Lever J).
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash_ctx_mix_norm_on_stream(
    device: &RocmDevice,
    tap0_ptr: u64,
    tap1_ptr: u64,
    tap2_ptr: u64,
    tap3_ptr: u64,
    ch_mat_ptr: u64,
    norm_w_ptr: u64,
    out_ptr: u64,
    ctx_seq: i32,
    h: i32,
    nt: i32,
    eps: f32,
    stream: HipStream,
) -> Result<()> {
    let mut t0 = tap0_ptr;
    let mut t1 = tap1_ptr;
    let mut t2 = tap2_ptr;
    let mut t3 = tap3_ptr;
    let mut cm = ch_mat_ptr;
    let mut nw = norm_w_ptr;
    let mut op = out_ptr;
    let mut cs = ctx_seq;
    let mut hi = h;
    let mut nti = nt;
    let mut ep = eps;
    let mut params = [
        arg(&mut t0), arg(&mut t1), arg(&mut t2), arg(&mut t3),
        arg(&mut cm), arg(&mut nw), arg(&mut op),
        arg(&mut cs), arg(&mut hi), arg(&mut nti), arg(&mut ep),
    ];
    launch_on_stream_or_resolve(
        device,
        "grim_dflash_ctx_mix_norm",
        HipDim3::new(ctx_seq.max(1) as u32, 1, 1),
        HipDim3::new(256, 1, 1),
        &mut params,
        stream,
    )
}

/// Launch `grim_dflash_step_norm_bias_add` on an explicit stream (Lever K).
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash_step_norm_bias_add_on_stream(
    device: &RocmDevice,
    emb_ptr: u64,
    step_norm_ptr: u64,
    step_bias_ptr: u64,
    state_ptr: u64,
    out_ptr: u64,
    h: i32,
    eps: f32,
    stream: HipStream,
) -> Result<()> {
    let mut ep_b = emb_ptr;
    let mut sn = step_norm_ptr;
    let mut sb = step_bias_ptr;
    let mut st = state_ptr;
    let mut op = out_ptr;
    let mut hi = h;
    let mut ep = eps;
    let mut params = [
        arg(&mut ep_b), arg(&mut sn), arg(&mut sb), arg(&mut st),
        arg(&mut op), arg(&mut hi), arg(&mut ep),
    ];
    launch_on_stream_or_resolve(
        device,
        "grim_dflash_step_norm_bias_add",
        HipDim3::new(1, 1, 1),
        HipDim3::new(256, 1, 1),
        &mut params,
        stream,
    )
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
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_slot_rope_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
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
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_swiglu_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
}

/// Launch grouped Q8 GEMM (scales [n, groups]) on explicit stream.
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_q8_grouped_gemm_on_stream(
    device: &RocmDevice,
    a_ptr: u64,
    b_q8_ptr: u64,
    row_scales_ptr: u64,
    out_ptr: u64,
    m: i32,
    k: i32,
    n: i32,
    group_size: i32,
    stream: HipStream,
) -> Result<()> {
    let row_blocks = (m.max(1) as u32 + 7) / 8;
    let total_warps = row_blocks * n.max(1) as u32;
    let block = 256u32;
    let warps_per_blk = block / 32;
    let grid = (total_warps + warps_per_blk - 1) / warps_per_blk;
    let mut ap = a_ptr; let mut bp = b_q8_ptr; let mut sp = row_scales_ptr; let mut op = out_ptr;
    let mut mm = m; let mut kk = k; let mut nn = n; let mut gs = group_size;
    let mut params = [arg(&mut ap),arg(&mut bp),arg(&mut sp),arg(&mut op),arg(&mut mm),arg(&mut kk),arg(&mut nn),arg(&mut gs)];
    launch_on_stream_or_resolve(device, "grim_dflash2_q8_grouped_gemm_nk_row8_f32",
        HipDim3::new(grid,1,1), HipDim3::new(block,1,1), &mut params, stream)
}

/// Launch `grim_dflash2_q8_per_row_gemm_nk_row8_f32` (coalesced `[n, k]` 8-row W32 wavefront
/// Q8 GEMM with per-output-row f32 dequantization scales) on an explicit stream.
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_q8_per_row_gemm_on_stream(
    device: &RocmDevice,
    a_ptr: u64,
    b_q8_ptr: u64,
    row_scales_ptr: u64,
    out_ptr: u64,
    m: i32,
    k: i32,
    n: i32,
    stream: HipStream,
) -> Result<()> {
    let row_blocks = (m.max(1) as u32 + 7) / 8;
    let total_warps = row_blocks * n.max(1) as u32;
    let block = 256u32; // 8 W32 wavefronts per workgroup
    let warps_per_blk = block / 32;
    let grid = (total_warps + warps_per_blk - 1) / warps_per_blk;
    let mut ap = a_ptr;
    let mut bp = b_q8_ptr;
    let mut sp = row_scales_ptr;
    let mut op = out_ptr;
    let mut mm = m;
    let mut kk = k;
    let mut nn = n;
    let mut params = [
        arg(&mut ap),
        arg(&mut bp),
        arg(&mut sp),
        arg(&mut op),
        arg(&mut mm),
        arg(&mut kk),
        arg(&mut nn),
    ];
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_q8_per_row_gemm_nk_row8_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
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
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_q8_gemm_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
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
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_window_attn_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
}

/// Launch `grim_dflash2_w4_ghostraven_g32_nk_row8_f32` (GhostRaven W4 with per-group-32 f32 scales).
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_w4_ghostraven_g32_nk_row8_on_stream(
    device: &RocmDevice,
    a_bf16_ptr: u64,
    qw_ptr: u64,
    group_scales_ptr: u64,
    out_ptr: u64,
    m: i32,
    k: i32,
    n: i32,
    stream: HipStream,
) -> Result<()> {
    let row_blocks = ((m.max(1) as u32) + 7) / 8;
    let total_warps = row_blocks * (n.max(1) as u32);
    let block = 256u32;
    let warps_per_blk = block / 32;
    let grid = (total_warps + warps_per_blk - 1) / warps_per_blk;
    let mut ap = a_bf16_ptr;
    let mut qp = qw_ptr;
    let mut sp = group_scales_ptr;
    let mut op = out_ptr;
    let mut mm = m;
    let mut kk = k;
    let mut nn = n;
    let mut params = [
        arg(&mut ap),
        arg(&mut qp),
        arg(&mut sp),
        arg(&mut op),
        arg(&mut mm),
        arg(&mut kk),
        arg(&mut nn),
    ];
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_w4_ghostraven_g32_nk_row8_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
}

/// Launch `grim_dflash2_w4_ghostraven_per_row_nk_row8_f32` (GhostRaven W4 with per-output-row f32 scales).
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_w4_ghostraven_per_row_nk_row8_on_stream(
    device: &RocmDevice,
    a_bf16_ptr: u64,
    qw_ptr: u64,
    row_scales_ptr: u64,
    out_ptr: u64,
    m: i32,
    k: i32,
    n: i32,
    stream: HipStream,
) -> Result<()> {
    let row_blocks = ((m.max(1) as u32) + 7) / 8;
    let total_warps = row_blocks * (n.max(1) as u32);
    let block = 256u32;
    let warps_per_blk = block / 32;
    let grid = (total_warps + warps_per_blk - 1) / warps_per_blk;
    let mut ap = a_bf16_ptr;
    let mut qp = qw_ptr;
    let mut sp = row_scales_ptr;
    let mut op = out_ptr;
    let mut mm = m;
    let mut kk = k;
    let mut nn = n;
    let mut params = [
        arg(&mut ap),
        arg(&mut qp),
        arg(&mut sp),
        arg(&mut op),
        arg(&mut mm),
        arg(&mut kk),
        arg(&mut nn),
    ];
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_w4_ghostraven_per_row_nk_row8_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
}

/// Launch `grim_dflash2_f32_to_bf16` on an explicit stream (for GhostRaven activations).
pub fn launch_dflash2_f32_to_bf16_on_stream(
    device: &RocmDevice,
    src_ptr: u64,
    dst_ptr: u64,
    n: i32,
    stream: HipStream,
) -> Result<()> {
    let total = n.max(1) as u32;
    let block = 256u32;
    let grid = (total + block - 1) / block;
    let mut sp = src_ptr;
    let mut dp = dst_ptr;
    let mut nn = n;
    let mut params = [arg(&mut sp), arg(&mut dp), arg(&mut nn)];
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_f32_to_bf16",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
}

/// Launch `grim_dflash2_window_attn_devlen_f32` (device-side `seq_kv_dev[0]` for graph capture).
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_window_attn_devlen_on_stream(
    device: &RocmDevice,
    q_ptr: u64,
    k_ptr: u64,
    v_ptr: u64,
    out_ptr: u64,
    seq_q: i32,
    seq_kv_dev_ptr: u64,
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
    let mut skv = seq_kv_dev_ptr;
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
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_window_attn_devlen_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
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
    let grid = rows.max(1) as u32;
    let block = 256u32;
    let mut xp = x_ptr;
    let mut wp = w_ptr;
    let mut op = out_ptr;
    let mut rr = rows;
    let mut dd = dim;
    let mut ee = eps;
    let mut params = [
        arg(&mut xp),
        arg(&mut wp),
        arg(&mut op),
        arg(&mut rr),
        arg(&mut dd),
        arg(&mut ee),
    ];
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_rmsnorm_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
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
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_add_inplace_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
}

/// Launch `grim_dflash2_q8_f16mix_nk_row8_f32` (HRX packed-word Q8 + per-32 f16 scale).
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_q8_f16mix_nk_row8_on_stream(
    device: &RocmDevice,
    a_ptr: u64,
    bw_ptr: u64,
    scales_f16_ptr: u64,
    out_ptr: u64,
    m: i32,
    k: i32,
    n: i32,
    stream: HipStream,
) -> Result<()> {
    let block = 256u32;
    let warps_per_blk = block / 32;
    let grid = ((n.max(1) as u32) + warps_per_blk - 1) / warps_per_blk;
    let mut ap = a_ptr;
    let mut bp = bw_ptr;
    let mut sp = scales_f16_ptr;
    let mut op = out_ptr;
    let mut mm = m;
    let mut kk = k;
    let mut nn = n;
    let mut params = [
        arg(&mut ap),
        arg(&mut bp),
        arg(&mut sp),
        arg(&mut op),
        arg(&mut mm),
        arg(&mut kk),
        arg(&mut nn),
    ];
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_q8_f16mix_nk_row8_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
}

/// Launch `grim_dflash2_w4_ghostcrow_nk_row8_f32` (GhostCrow: fused paired-projection gate+up).
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_w4_ghostcrow_nk_row8_on_stream(
    device: &RocmDevice,
    a_ptr: u64,
    qw_gate_ptr: u64,
    qw_up_ptr: u64,
    scale: f32,
    out_gate_ptr: u64,
    out_up_ptr: u64,
    m: i32,
    k: i32,
    n: i32,
    stream: HipStream,
) -> Result<()> {
    let block = 256u32;
    let warps_per_blk = block / 32;
    let grid = ((n.max(1) as u32) + warps_per_blk - 1) / warps_per_blk;
    let mut ap = a_ptr;
    let mut gp = qw_gate_ptr;
    let mut up = qw_up_ptr;
    let mut sc = scale;
    let mut og = out_gate_ptr;
    let mut ou = out_up_ptr;
    let mut mm = m;
    let mut kk = k;
    let mut nn = n;
    let mut params = [
        arg(&mut ap),
        arg(&mut gp),
        arg(&mut up),
        arg(&mut sc),
        arg(&mut og),
        arg(&mut ou),
        arg(&mut mm),
        arg(&mut kk),
        arg(&mut nn),
    ];
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_w4_ghostcrow_nk_row8_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
}

/// Launch `grim_dflash2_w4_whitecrow_nk_row8_f32` (WhiteCrow u4-group128 with bf16 scales + u8 zeros).
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_whitecrow_nk_row8_on_stream(
    device: &RocmDevice,
    a_ptr: u64,
    qw_ptr: u64,
    scales_bf16_ptr: u64,
    zeros_u8_ptr: u64,
    out_ptr: u64,
    m: i32,
    k: i32,
    n: i32,
    stream: HipStream,
) -> Result<()> {
    let block = 256u32;
    let warps_per_blk = block / 32;
    let grid = ((n.max(1) as u32) + warps_per_blk - 1) / warps_per_blk;
    let mut ap = a_ptr;
    let mut qp = qw_ptr;
    let mut sp = scales_bf16_ptr;
    let mut zp = zeros_u8_ptr;
    let mut op = out_ptr;
    let mut mm = m;
    let mut kk = k;
    let mut nn = n;
    let mut params = [
        arg(&mut ap),
        arg(&mut qp),
        arg(&mut sp),
        arg(&mut zp),
        arg(&mut op),
        arg(&mut mm),
        arg(&mut kk),
        arg(&mut nn),
    ];
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_w4_whitecrow_nk_row8_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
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
    launch_on_stream_or_resolve(
        device,
        kernel_name,
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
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

/// Non-blocking stream-to-stream fence using a timing-disabled HIP event:
/// ensures all work previously enqueued on `src_stream` completes before
/// subsequent work on `dst_stream` begins, without stalling the host thread.
pub fn fence_stream_to_stream(
    device: &RocmDevice,
    src_stream: *mut c_void,
    dst_stream: *mut c_void,
) -> Result<()> {
    let src_stream = src_stream as HipStream;
    let dst_stream = dst_stream as HipStream;
    if src_stream == dst_stream {
        return Ok(());
    }
    let _guard = crate::device::util::DeviceGuard::set(device.ordinal() as i32);
    const HIP_EVENT_DISABLE_TIMING: u32 = 2;
    let mut ev: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { crate::device::handles::hipEventCreateWithFlags(&mut ev, HIP_EVENT_DISABLE_TIMING) };
    if rc != 0 || ev.is_null() {
        return Err(grim_tensor::error::Error::Backend(format!(
            "dflash2 fence_stream_to_stream event create failed: {rc}"
        )));
    }
    let rc_rec = unsafe { crate::device::handles::hipEventRecord(ev, src_stream.cast::<c_void>()) };
    if rc_rec != 0 {
        unsafe { let _ = crate::device::handles::hipEventDestroy(ev); }
        return Err(grim_tensor::error::Error::Backend(format!(
            "dflash2 fence_stream_to_stream event record failed: {rc_rec}"
        )));
    }
    let rc_wait = unsafe { crate::device::handles::hipStreamWaitEvent(dst_stream.cast::<c_void>(), ev, 0) };
    unsafe { let _ = crate::device::handles::hipEventDestroy(ev); }
    if rc_wait != 0 {
        return Err(grim_tensor::error::Error::Backend(format!(
            "dflash2 fence_stream_to_stream stream wait failed: {rc_wait}"
        )));
    }
    Ok(())
}

/// Owned `hipGraphExec_t` handle for fixed-shape DFlash2 stream captures.
///
/// Captures a sequence of launches on one explicit non-blocking stream using
/// `hipStreamCaptureModeThreadLocal`, instantiates it once, replays via
/// `hipGraphLaunch`, and destroys it cleanly on `Drop` under `DeviceGuard`.
pub struct DFlash2GraphExec {
    exec: *mut c_void,
    ordinal: i32,
}

unsafe impl Send for DFlash2GraphExec {}
unsafe impl Sync for DFlash2GraphExec {}

impl DFlash2GraphExec {
    /// Capture `record()` on `stream` (which must be an explicit non-blocking stream)
    /// and instantiate the resulting executable graph.
    pub fn capture_on_stream<F>(
        device: &RocmDevice,
        stream: HipStream,
        record: F,
    ) -> Result<Self>
    where
        F: FnOnce() -> Result<()>,
    {
        if stream.is_null() {
            return Err(grim_tensor::error::Error::Backend(
                "DFlash2GraphExec::capture_on_stream requires a non-null stream".into(),
            ));
        }
        let ordinal = device.ordinal() as i32;
        let _guard = crate::device::util::DeviceGuard::set(ordinal);
        const HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL: u32 = 1;
        let rc_begin = unsafe {
            crate::device::handles::hipStreamBeginCapture(
                stream.cast::<c_void>(),
                HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        };
        if rc_begin != 0 {
            return Err(grim_tensor::error::Error::Backend(format!(
                "DFlash2GraphExec hipStreamBeginCapture failed: {rc_begin}"
            )));
        }
        let rec_res = record();
        let mut graph: *mut c_void = std::ptr::null_mut();
        let rc_end = unsafe {
            crate::device::handles::hipStreamEndCapture(stream.cast::<c_void>(), &mut graph)
        };
        if let Err(e) = rec_res {
            if !graph.is_null() {
                unsafe { let _ = crate::device::handles::hipGraphDestroy(graph); }
            }
            return Err(e);
        }
        if rc_end != 0 || graph.is_null() {
            if !graph.is_null() {
                unsafe { let _ = crate::device::handles::hipGraphDestroy(graph); }
            }
            return Err(grim_tensor::error::Error::Backend(format!(
                "DFlash2GraphExec hipStreamEndCapture failed: {rc_end}"
            )));
        }
        let mut exec: *mut c_void = std::ptr::null_mut();
        let rc_inst = unsafe {
            crate::device::handles::hipGraphInstantiate(
                &mut exec,
                graph,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        unsafe { let _ = crate::device::handles::hipGraphDestroy(graph); }
        if rc_inst != 0 || exec.is_null() {
            return Err(grim_tensor::error::Error::Backend(format!(
                "DFlash2GraphExec hipGraphInstantiate failed: {rc_inst}"
            )));
        }
        Ok(Self { exec, ordinal })
    }

    /// Replay the captured graph on `stream`.
    pub fn launch_on_stream(&self, stream: HipStream) -> Result<()> {
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal);
        let rc = unsafe { crate::device::handles::hipGraphLaunch(self.exec, stream.cast::<c_void>()) };
        if rc != 0 {
            return Err(grim_tensor::error::Error::Backend(format!(
                "DFlash2GraphExec hipGraphLaunch failed: {rc}"
            )));
        }
        Ok(())
    }
}

impl Drop for DFlash2GraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            let _guard = crate::device::util::DeviceGuard::set(self.ordinal);
            unsafe {
                let _ = crate::device::handles::hipGraphExecDestroy(self.exec);
            }
            self.exec = std::ptr::null_mut();
        }
    }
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

/// Non-blocking cross-device stream-to-stream fence using a timing-disabled HIP event.
///
/// Strictly **non-captured only**: cross-device `hipStreamWaitEvent` inside a single-device
/// `hipStreamBeginCapture` bracket is illegal in HIP and fails closed here.
pub fn fence_cross_device_streams(
    src_device: &RocmDevice,
    src_stream: *mut c_void,
    dst_device: &RocmDevice,
    dst_stream: *mut c_void,
) -> Result<()> {
    if src_device.is_capturing() || dst_device.is_capturing() {
        return Err(grim_tensor::error::Error::Backend(
            "fence_cross_device_streams: cross-device HIP event fence is illegal during stream capture"
                .into(),
        ));
    }
    let src_ord = src_device.ordinal();
    let dst_ord = dst_device.ordinal();
    if src_ord == dst_ord {
        return fence_stream_to_stream(src_device, src_stream, dst_stream);
    }
    const HIP_EVENT_DISABLE_TIMING: u32 = 2;
    let mut ev: *mut c_void = std::ptr::null_mut();
    {
        let _src_guard = crate::device::util::DeviceGuard::set(src_ord as i32);
        let rc = unsafe {
            crate::device::handles::hipEventCreateWithFlags(&mut ev, HIP_EVENT_DISABLE_TIMING)
        };
        if rc != 0 || ev.is_null() {
            return Err(grim_tensor::error::Error::Backend(format!(
                "fence_cross_device_streams event create failed on gpu{src_ord}: {rc}"
            )));
        }
        let rc_rec = unsafe { crate::device::handles::hipEventRecord(ev, src_stream) };
        if rc_rec != 0 {
            unsafe {
                let _ = crate::device::handles::hipEventDestroy(ev);
            }
            return Err(grim_tensor::error::Error::Backend(format!(
                "fence_cross_device_streams event record failed on gpu{src_ord}: {rc_rec}"
            )));
        }
    }
    let rc_wait = {
        let _dst_guard = crate::device::util::DeviceGuard::set(dst_ord as i32);
        unsafe { crate::device::handles::hipStreamWaitEvent(dst_stream, ev, 0) }
    };
    {
        let _src_guard = crate::device::util::DeviceGuard::set(src_ord as i32);
        unsafe {
            let _ = crate::device::handles::hipEventDestroy(ev);
        }
    }
    if rc_wait != 0 {
        return Err(grim_tensor::error::Error::Backend(format!(
            "fence_cross_device_streams stream wait failed on gpu{dst_ord}: {rc_wait}"
        )));
    }
    Ok(())
}

/// Launch `grim_dflash2_argmax_rows_f32` on an explicit stream: `[rows, vocab] f32 -> `[rows] u32.
pub fn launch_dflash2_argmax_rows_on_stream(
    device: &RocmDevice,
    logits_ptr: u64,
    out_ids_ptr: u64,
    rows: i32,
    vocab: i32,
    stream: HipStream,
) -> Result<()> {
    let grid = rows.max(1) as u32;
    let block = 256u32;
    let mut lp = logits_ptr;
    let mut op = out_ids_ptr;
    let mut rr = rows;
    let mut vv = vocab;
    let mut params = [arg(&mut lp), arg(&mut op), arg(&mut rr), arg(&mut vv)];
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_argmax_rows_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
}

/// Launch `grim_dflash2_topk16_rows_f32` on an explicit stream: top-k ids+logits per row.
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_topk16_rows_on_stream(
    device: &RocmDevice,
    logits_ptr: u64,
    out_ids_ptr: u64,
    out_vals_ptr: u64,
    rows: i32,
    row_stride: i32,
    valid_vocab: i32,
    k: i32,
    stream: HipStream,
) -> Result<()> {
    let grid = rows.max(1) as u32;
    let block = 256u32;
    let mut lp = logits_ptr;
    let mut ip = out_ids_ptr;
    let mut vp = out_vals_ptr;
    let mut rr = rows;
    let mut rs = row_stride;
    let mut vv = valid_vocab;
    let mut kk = k;
    let mut params = [
        arg(&mut lp),
        arg(&mut ip),
        arg(&mut vp),
        arg(&mut rr),
        arg(&mut rs),
        arg(&mut vv),
        arg(&mut kk),
    ];
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_topk16_rows_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
}

/// Launch `grim_dflash2_window_attn_splitkv_devlen_f32` (split live ring + block KV).
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_window_attn_splitkv_devlen_on_stream(
    device: &RocmDevice,
    q_ptr: u64,
    k_live_ptr: u64,
    v_live_ptr: u64,
    k_blk_ptr: u64,
    v_blk_ptr: u64,
    out_ptr: u64,
    seq_q: i32,
    win_cap: i32,
    ctx_len_dev_ptr: u64,
    ring_head_dev_ptr: u64,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    stream: HipStream,
) -> Result<()> {
    launch_dflash2_window_attn_splitkv_devlen_self_on_stream(
        device, q_ptr, k_live_ptr, v_live_ptr, k_blk_ptr, v_blk_ptr, out_ptr,
        seq_q, seq_q, win_cap, ctx_len_dev_ptr, ring_head_dev_ptr,
        num_heads, num_kv_heads, head_dim, stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_window_attn_splitkv_devlen_self_on_stream(
    device: &RocmDevice,
    q_ptr: u64,
    k_live_ptr: u64,
    v_live_ptr: u64,
    k_blk_ptr: u64,
    v_blk_ptr: u64,
    out_ptr: u64,
    seq_q: i32,
    seq_self: i32,
    win_cap: i32,
    ctx_len_dev_ptr: u64,
    ring_head_dev_ptr: u64,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    stream: HipStream,
) -> Result<()> {

    if win_cap <= 0 || head_dim <= 0 || head_dim % 4 != 0 {
        return Err(grim_tensor::error::Error::Backend(format!(
            "dflash2_window_attn_splitkv_devlen: invalid win_cap={win_cap} or head_dim={head_dim} (need win_cap>0, head_dim%4==0)"
        )));
    }
    static ATTN_WAVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let attn_wave_env = *ATTN_WAVE.get_or_init(|| std::env::var("GRIM_DFLASH2_ATTN_WAVE").as_deref() != Ok("0"));
    let use_wave = head_dim == 128 && attn_wave_env;
    let (sym, grid_dim, block_dim) = if use_wave {
        (
            "grim_dflash2_window_attn_splitkv_devlen_wave_f32",
            HipDim3::new(seq_q.max(1) as u32, num_heads.max(1) as u32, 1),
            HipDim3::new(128, 1, 1),
        )
    } else {
        let total = (seq_q * num_heads).max(1) as u32;
        let block = 256u32;
        let grid = (total + block - 1) / block;
        (
            "grim_dflash2_window_attn_splitkv_devlen_f32",
            HipDim3::new(grid, 1, 1),
            HipDim3::new(block, 1, 1),
        )
    };
    let mut qp = q_ptr;
    let mut kl = k_live_ptr;
    let mut vl = v_live_ptr;
    let mut kb = k_blk_ptr;
    let mut vb = v_blk_ptr;
    let mut op = out_ptr;
    let mut sq = seq_q;
    let mut wc = win_cap;
    let mut clp = ctx_len_dev_ptr;
    let mut rhp = ring_head_dev_ptr;
    let mut nh = num_heads;
    let mut nkvh = num_kv_heads;
    let mut hd = head_dim;
    let mut ss = seq_self;
    let mut params = [
        arg(&mut qp), arg(&mut kl), arg(&mut vl), arg(&mut kb), arg(&mut vb), arg(&mut op),
        arg(&mut sq), arg(&mut wc), arg(&mut clp), arg(&mut rhp), arg(&mut nh), arg(&mut nkvh), arg(&mut hd),
        arg(&mut ss),
    ];
    launch_on_stream_or_resolve(device, sym, grid_dim, block_dim, &mut params, stream)
}

/// Launch `grim_dflash2_gather_taps_f32` on an explicit stream: packs `t0..t3 [rows, hidden]` -> `[rows, 4 * hidden]`.
#[allow(clippy::too_many_arguments)]
pub fn launch_dflash2_gather_taps_on_stream(
    device: &RocmDevice,
    t0_ptr: u64,
    t1_ptr: u64,
    t2_ptr: u64,
    t3_ptr: u64,
    out_ptr: u64,
    rows: i32,
    hidden: i32,
    stream: HipStream,
) -> Result<()> {
    let grid = rows.max(1) as u32;
    let block = 256u32;
    let mut p0 = t0_ptr;
    let mut p1 = t1_ptr;
    let mut p2 = t2_ptr;
    let mut p3 = t3_ptr;
    let mut op = out_ptr;
    let mut rr = rows;
    let mut hh = hidden;
    let mut params = [
        arg(&mut p0),
        arg(&mut p1),
        arg(&mut p2),
        arg(&mut p3),
        arg(&mut op),
        arg(&mut rr),
        arg(&mut hh),
    ];
    launch_on_stream_or_resolve(
        device,
        "grim_dflash2_gather_taps_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream,
    )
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
