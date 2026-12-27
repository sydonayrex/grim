//! GhostRaven — exact BF16 affine dot W4 kernel (`u4` codes → exact `bf16` once across 8 rows).
//!
//! Ported from the DFlash2 prototype (`grim_dflash2_w4_ghostraven_nk_row8_f32`),
//! mirroring `flash_next_affine_dot16` from `hrx-loom-library-main`.
//! RX 9070 XT (`gfx1201`) benchmark (`m=8, k=2304, v=201024`):
//! **2,903.8 us** | 82.0 GB/s | **2,552.1 GFLOP/s** (#1 single-projection W4 unembed).

use std::ffi::c_void;

use grim_hip_sys::hipStream_t as HipStream;
use grim_tensor::error::Result;

use crate::{HipDim3, RocmDevice};

/// Supported quantization block formats for GhostRaven / GhostCrow kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GhostQuantFormat {
    /// Packed W4 (`u4` nibbles, 8 per `u32`, `[n, k/2]`) with a single global scalar `scale`.
    W4Global,
    /// GGML-style Q8_0 (`i8` weights `[n, k]`, per-32 `f16` scale `[n, k/32]`).
    Q8_0,
    /// WhiteCrow `u4-group128` (`u4` nibbles `[n, k/2]`, per-128 `bf16` scale + `u8` zero-point).
    WhiteCrowU4G128,
    /// GGML Q4_0 (32 elems/block: `f16 d` + 16 B nibbles, 18 B/block).
    Q4_0,
    /// GGML Q4_1 (32 elems/block: `f16 d` + `f16 m` + 16 B nibbles, 20 B/block).
    Q4_1,
    /// GGML Q5_0 (32 elems/block: `f16 d` + `u32 qh` + 16 B nibbles, 22 B/block).
    Q5_0,
    /// GGML Q5_1 (32 elems/block: `f16 d` + `f16 m` + `u32 qh` + 16 B nibbles, 24 B/block).
    Q5_1,
    /// GGML Q4_K (256 elems/super-block, 144 B/super-block).
    Q4K,
    /// GGML Q5_K (256 elems/super-block, 176 B/super-block).
    Q5K,
    /// GGML Q6_K (256 elems/super-block, 210 B/super-block).
    Q6K,
    /// GGML Q3_K (256 elems/super-block, 110 B/super-block).
    Q3K,
    /// GGML IQ4_NL (32 elems/block: `f16 d` + 16 B nonlinear nibbles, 18 B/block).
    Iq4Nl,
}

/// HIP source for the GhostRaven kernel family.
pub const GHOST_RAVEN_HIP_SRC: &str = r#"
__device__ __forceinline__ float grim_ghost_raven_bf16_to_f32(uint16_t b) {
    return __int_as_float(((uint32_t)b) << 16);
}

extern "C" __global__ void grim_ghost_raven_w4_bf16dot_nk_row8_f32(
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
                    const float a0 = grim_ghost_raven_bf16_to_f32((uint16_t)(pair & 0xFFFF));
                    const float a1 = grim_ghost_raven_bf16_to_f32((uint16_t)(pair >> 16));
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

// Per-format block decoder: Q8_0 (per-32 f16 scale) with BF16 activations
extern "C" __global__ void grim_ghost_raven_q8_0_bf16dot_nk_row8_f32(
    const uint16_t* __restrict__ a_bf16,
    const int8_t* __restrict__ q8,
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
    const int k_words = k >> 2;
    const int n_scales = k >> 5;
    const int32_t* qw_col = (const int32_t*)(q8 + (size_t)col * k);
    const uint16_t* sc_col = scales_f16 + (size_t)col * n_scales;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int w = lane; w < k_words; w += 32) {
        const int32_t pack = qw_col[w];
        const float d = (float)(*reinterpret_cast<const _Float16*>(&sc_col[w >> 3]));
        const float w0 = (float)(int8_t)(pack & 0xFF) * d;
        const float w1 = (float)(int8_t)((pack >> 8) & 0xFF) * d;
        const float w2 = (float)(int8_t)((pack >> 16) & 0xFF) * d;
        const float w3 = (float)(int8_t)((pack >> 24) & 0xFF) * d;
        const int i0 = w << 2;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const uint16_t* ar = a_bf16 + (size_t)r * k + i0;
                acc[r] = fmaf(w0, grim_ghost_raven_bf16_to_f32(ar[0]), acc[r]);
                acc[r] = fmaf(w1, grim_ghost_raven_bf16_to_f32(ar[1]), acc[r]);
                acc[r] = fmaf(w2, grim_ghost_raven_bf16_to_f32(ar[2]), acc[r]);
                acc[r] = fmaf(w3, grim_ghost_raven_bf16_to_f32(ar[3]), acc[r]);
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

// Per-format block decoder: WhiteCrow u4-group128 (bf16 scale + u8 zero) with BF16 activations
extern "C" __global__ void grim_ghost_raven_wc128_bf16dot_nk_row8_f32(
    const uint16_t* __restrict__ a_bf16,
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
    const int n_groups = k >> 7;
    const uint32_t* qw_col = qw + (size_t)col * (k >> 3);
    const uint16_t* sc_col = scales_bf16 + (size_t)col * n_groups;
    const uint8_t* zr_col = zeros_u8 + (size_t)col * n_groups;

    const int g_off = lane >> 4;
    const int wi = lane & 15;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int g0 = 0; g0 < n_groups; g0 += 2) {
        const int g = g0 + g_off;
        if (g < n_groups) {
            const float d = grim_ghost_raven_bf16_to_f32(sc_col[g]);
            const float z = (float)zr_col[g];
            const uint32_t word = qw_col[(g << 4) + wi];
            const int i0 = (g << 7) + (wi << 3);
            float q[8];
            #pragma unroll
            for (int t = 0; t < 8; ++t) q[t] = (float)((word >> (t * 4)) & 0x0F);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < m_lim) {
                    const uint16_t* ar = a_bf16 + (size_t)r * k + i0;
                    float sq = 0.0f;
                    float sa = 0.0f;
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const float av = grim_ghost_raven_bf16_to_f32(ar[t]);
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

// Per-format block decoder: GGML Q4_0 (18 B / 32 elems: f16 d + 16 B nibbles)
extern "C" __global__ void grim_ghost_raven_q4_0_bf16dot_nk_row8_f32(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ blocks,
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
    const int nb = k >> 5;
    const uint8_t* row = blocks + (size_t)col * nb * 18;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = row + b * 18;
        const float d = (float)(*reinterpret_cast<const _Float16*>(blk));
        const uint8_t* qs = blk + 2;
        const int i0 = b << 5;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const uint16_t* ar = a_bf16 + (size_t)r * k + i0;
                float sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = qs[j];
                    const float q0 = (float)((int)(byte & 0x0F) - 8);
                    const float q1 = (float)((int)(byte >> 4) - 8);
                    sum = fmaf(q0, grim_ghost_raven_bf16_to_f32(ar[j]), sum);
                    sum = fmaf(q1, grim_ghost_raven_bf16_to_f32(ar[j + 16]), sum);
                }
                acc[r] = fmaf(d, sum, acc[r]);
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

// Per-format block decoder: GGML Q4_1 (20 B / 32 elems: f16 d + f16 m + 16 B nibbles)
extern "C" __global__ void grim_ghost_raven_q4_1_bf16dot_nk_row8_f32(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ blocks,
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
    const int nb = k >> 5;
    const uint8_t* row = blocks + (size_t)col * nb * 20;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = row + b * 20;
        const float d = (float)(*reinterpret_cast<const _Float16*>(blk));
        const float mn = (float)(*reinterpret_cast<const _Float16*>(blk + 2));
        const uint8_t* qs = blk + 4;
        const int i0 = b << 5;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const uint16_t* ar = a_bf16 + (size_t)r * k + i0;
                float sq = 0.0f, sa = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = qs[j];
                    const float a0 = grim_ghost_raven_bf16_to_f32(ar[j]);
                    const float a1 = grim_ghost_raven_bf16_to_f32(ar[j + 16]);
                    sq = fmaf((float)(byte & 0x0F), a0, sq);
                    sq = fmaf((float)(byte >> 4), a1, sq);
                    sa += a0 + a1;
                }
                acc[r] = fmaf(d, sq, fmaf(mn, sa, acc[r]));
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

// Per-format block decoder: GGML Q5_0 (22 B / 32 elems: f16 d + u32 qh + 16 B nibbles)
extern "C" __global__ void grim_ghost_raven_q5_0_bf16dot_nk_row8_f32(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ blocks,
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
    const int nb = k >> 5;
    const uint8_t* row = blocks + (size_t)col * nb * 22;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = row + b * 22;
        const float d = (float)(*reinterpret_cast<const _Float16*>(blk));
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(blk + 2);
        const uint8_t* qs = blk + 6;
        const int i0 = b << 5;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const uint16_t* ar = a_bf16 + (size_t)r * k + i0;
                float sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = qs[j];
                    const int xh0 = ((qh >> j) & 1) << 4;
                    const int xh1 = ((qh >> (j + 16)) & 1) << 4;
                    const float q0 = (float)((int)((byte & 0x0F) | xh0) - 16);
                    const float q1 = (float)((int)((byte >> 4) | xh1) - 16);
                    sum = fmaf(q0, grim_ghost_raven_bf16_to_f32(ar[j]), sum);
                    sum = fmaf(q1, grim_ghost_raven_bf16_to_f32(ar[j + 16]), sum);
                }
                acc[r] = fmaf(d, sum, acc[r]);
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

// Per-format block decoder: GGML Q5_1 (24 B / 32 elems: f16 d + f16 m + u32 qh + 16 B nibbles)
extern "C" __global__ void grim_ghost_raven_q5_1_bf16dot_nk_row8_f32(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ blocks,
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
    const int nb = k >> 5;
    const uint8_t* row = blocks + (size_t)col * nb * 24;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = row + b * 24;
        const float d = (float)(*reinterpret_cast<const _Float16*>(blk));
        const float mn = (float)(*reinterpret_cast<const _Float16*>(blk + 2));
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(blk + 4);
        const uint8_t* qs = blk + 8;
        const int i0 = b << 5;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const uint16_t* ar = a_bf16 + (size_t)r * k + i0;
                float sq = 0.0f, sa = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = qs[j];
                    const int xh0 = ((qh >> j) & 1) << 4;
                    const int xh1 = ((qh >> (j + 16)) & 1) << 4;
                    const float a0 = grim_ghost_raven_bf16_to_f32(ar[j]);
                    const float a1 = grim_ghost_raven_bf16_to_f32(ar[j + 16]);
                    sq = fmaf((float)((byte & 0x0F) | xh0), a0, sq);
                    sq = fmaf((float)((byte >> 4) | xh1), a1, sq);
                    sa += a0 + a1;
                }
                acc[r] = fmaf(d, sq, fmaf(mn, sa, acc[r]));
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

// Helper: decode 6-bit scale & min from Q4_K/Q5_K 12-byte scales array
__device__ __forceinline__ void grim_gr_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

// Per-format super-block decoder: GGML Q4_K (144 B / 256 elems), 8 lanes per super-block
extern "C" __global__ void grim_ghost_raven_q4_k_bf16dot_nk_row8_f32(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ blocks,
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
    const int nsb = k >> 8;
    const int sub = lane & 7;      // 0..7 sub-blocks of 32 elements
    const uint8_t* row = blocks + (size_t)col * nsb * 144;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb = lane >> 3; sb < nsb; sb += 4) {
        const uint8_t* blk = row + sb * 144;
        const float d = (float)(*reinterpret_cast<const _Float16*>(blk));
        const float dmin = (float)(*reinterpret_cast<const _Float16*>(blk + 2));
        uint8_t sc, mn;
        grim_gr_get_scale_min_k4(sub, blk + 4, sc, mn);
        const float ds = d * (float)sc;
        const float dm = dmin * (float)mn;
        const uint8_t* qs = blk + 16 + (sub >> 1) * 32;
        const int shift = (sub & 1) ? 4 : 0;
        const int i0 = (sb << 8) + (sub << 5);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const uint16_t* ar = a_bf16 + (size_t)r * k + i0;
                float sq = 0.0f, sa = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const float av = grim_ghost_raven_bf16_to_f32(ar[j]);
                    const float q = (float)((qs[j] >> shift) & 0x0F);
                    sq = fmaf(q, av, sq);
                    sa += av;
                }
                acc[r] = fmaf(ds, sq, fmaf(-dm, sa, acc[r]));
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

// Per-format super-block decoder: GGML Q5_K (176 B / 256 elems), 8 lanes per super-block
extern "C" __global__ void grim_ghost_raven_q5_k_bf16dot_nk_row8_f32(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ blocks,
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
    const int nsb = k >> 8;
    const int sub = lane & 7;
    const uint8_t* row = blocks + (size_t)col * nsb * 176;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb = lane >> 3; sb < nsb; sb += 4) {
        const uint8_t* blk = row + sb * 176;
        const float d = (float)(*reinterpret_cast<const _Float16*>(blk));
        const float dmin = (float)(*reinterpret_cast<const _Float16*>(blk + 2));
        uint8_t sc, mn;
        grim_gr_get_scale_min_k4(sub, blk + 4, sc, mn);
        const float ds = d * (float)sc;
        const float dm = dmin * (float)mn;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48 + (sub >> 1) * 32;
        const int shift = (sub & 1) ? 4 : 0;
        const uint8_t ubit = (uint8_t)(1u << sub);
        const int i0 = (sb << 8) + (sub << 5);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const uint16_t* ar = a_bf16 + (size_t)r * k + i0;
                float sq = 0.0f, sa = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const float av = grim_ghost_raven_bf16_to_f32(ar[j]);
                    const float q = (float)(((qs[j] >> shift) & 0x0F) | ((qh[j] & ubit) ? 16 : 0));
                    sq = fmaf(q, av, sq);
                    sa += av;
                }
                acc[r] = fmaf(ds, sq, fmaf(-dm, sa, acc[r]));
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

// Per-format super-block decoder: GGML Q6_K (210 B / 256 elems), 8 lanes per super-block
extern "C" __global__ void grim_ghost_raven_q6_k_bf16dot_nk_row8_f32(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ blocks,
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
    const int nsb = k >> 8;
    const int sub = lane & 7;      // 0..7 chunks of 32
    const uint8_t* row = blocks + (size_t)col * nsb * 210;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb = lane >> 3; sb < nsb; sb += 4) {
        const uint8_t* blk = row + sb * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* scales = (const int8_t*)(blk + 192);
        const float d = (float)(*reinterpret_cast<const _Float16*>(blk + 208));
        const int half = sub >> 2;         // 0 or 1 (128-elem half)
        const int qgrp = sub & 3;          // 0..3 (32-elem group inside half)
        const uint8_t* ql_h = ql + half * 64 + (qgrp & 1) * 32;
        const uint8_t* qh_h = qh + half * 32;
        const int ql_shift = (qgrp >= 2) ? 4 : 0;
        const int qh_shift = qgrp * 2;
        const int i0 = (sb << 8) + (sub << 5);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const uint16_t* ar = a_bf16 + (size_t)r * k + i0;
                float sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const float av = grim_ghost_raven_bf16_to_f32(ar[j]);
                    const int q = (int)(((ql_h[j] >> ql_shift) & 0x0F) | (((qh_h[j] >> qh_shift) & 3) << 4)) - 32;
                    const float sc = (float)scales[sub * 2 + (j >> 4)];
                    sum = fmaf(sc * (float)q, av, sum);
                }
                acc[r] = fmaf(d, sum, acc[r]);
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

// Per-format super-block decoder: GGML Q3_K (110 B / 256 elems), 8 lanes per super-block
extern "C" __global__ void grim_ghost_raven_q3_k_bf16dot_nk_row8_f32(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ blocks,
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
    const int nsb = k >> 8;
    const int sub = lane & 7;      // 0..7 sub-blocks of 32 elements
    const uint8_t* row = blocks + (size_t)col * nsb * 110;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb = lane >> 3; sb < nsb; sb += 4) {
        const uint8_t* blk = row + sb * 110;
        const uint8_t* hmask = blk;            // 32 B
        const uint8_t* qs = blk + 32;          // 64 B
        const uint8_t* scales_raw = blk + 96;  // 12 B
        const float d_all = (float)(*reinterpret_cast<const _Float16*>(blk + 108));
        const int half = sub >> 2;
        const int grp = sub & 3;
        const int shift = grp * 2;
        const uint8_t hm_bit = (uint8_t)(1u << sub);
        const uint8_t* qs_s = qs + half * 32;
        const int i0 = (sb << 8) + (sub << 5);
        // Decode 6-bit signed scale for sub-block pair (low 16 / high 16)
        const int idx0 = sub * 2;
        const int idx1 = sub * 2 + 1;
        auto get_sc = [&](int idx) -> float {
            const uint32_t low = (idx < 8) ? (scales_raw[idx] & 0x0F) : (scales_raw[idx - 8] >> 4);
            const uint32_t hi  = (scales_raw[8 + (idx & 3)] >> ((idx >> 2) * 2)) & 0x03;
            return d_all * (float)((int)(low | (hi << 4)) - 32);
        };
        const float ds0 = get_sc(idx0);
        const float ds1 = get_sc(idx1);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const uint16_t* ar = a_bf16 + (size_t)r * k + i0;
                float s0 = 0.0f, s1 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int q0 = (int)((qs_s[j] >> shift) & 3) - ((hmask[j] & hm_bit) ? 0 : 4);
                    const int q1 = (int)((qs_s[j + 16] >> shift) & 3) - ((hmask[j + 16] & hm_bit) ? 0 : 4);
                    s0 = fmaf((float)q0, grim_ghost_raven_bf16_to_f32(ar[j]), s0);
                    s1 = fmaf((float)q1, grim_ghost_raven_bf16_to_f32(ar[j + 16]), s1);
                }
                acc[r] = fmaf(ds0, s0, fmaf(ds1, s1, acc[r]));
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

// Per-format block decoder: GGML IQ4_NL (18 B / 32 elems: f16 d + 16 B nonlinear nibbles)
__device__ __constant__ int8_t GRIM_GR_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

extern "C" __global__ void grim_ghost_raven_iq4_nl_bf16dot_nk_row8_f32(
    const uint16_t* __restrict__ a_bf16,
    const uint8_t* __restrict__ blocks,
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
    const int nb = k >> 5;
    const uint8_t* row = blocks + (size_t)col * nb * 18;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = row + b * 18;
        const float d = (float)(*reinterpret_cast<const _Float16*>(blk));
        const uint8_t* qs = blk + 2;
        const int i0 = b << 5;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const uint16_t* ar = a_bf16 + (size_t)r * k + i0;
                float sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = qs[j];
                    const float q0 = (float)GRIM_GR_KVALUES_IQ4NL[byte & 0x0F];
                    const float q1 = (float)GRIM_GR_KVALUES_IQ4NL[byte >> 4];
                    sum = fmaf(q0, grim_ghost_raven_bf16_to_f32(ar[j]), sum);
                    sum = fmaf(q1, grim_ghost_raven_bf16_to_f32(ar[j + 16]), sum);
                }
                acc[r] = fmaf(d, sum, acc[r]);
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

// Step 2 (validated fusion plan): Dual-output RMSNorm -> (f32_normed for router, q8_1 for w13_bank).
// Eliminates the redundant VRAM readback of mlp_normed by grim_ghost_raven_quantize_q8_1.
extern "C" __global__ void grim_ghost_raven_rmsnorm_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    unsigned char* __restrict__ out_q81,
    int rows,
    int dim,
    float eps)
{
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const float* xr = x + (size_t)r * dim;
    float* orow = out_f32 + (size_t)r * dim;

    // 1. Parallel sum-of-squares across row. Use the exact 8-wave / 256-thread
    // reduction topology of grim_inkling2_rmsnorm so inv_rms is bitwise equal
    // to the two-pass path; the remaining 24 warps only help emit Q8_1.
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = bdim >> 5;
    float ssq = 0.0f;
    if (tid < 256) {
        for (int i = tid; i < dim; i += 256) {
            const float v = xr[i];
            ssq += v * v;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ssq += __shfl_xor(ssq, off, 32);
    }
    __shared__ float s_red[8];
    if (tid < 256 && lane == 0) s_red[wid] = ssq;
    __syncthreads();
    // Same sequential wave-sum order as grim_inkling2_rmsnorm.
    if (tid == 0) {
        float tot = 0.0f;
        for (int j = 0; j < 8; ++j) tot += s_red[j];
        s_red[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    // 2. Normalize -> emit BOTH f32 (for MoE router) and q8_1 (for w13_bank) in one pass
    const int n_q_blks = dim >> 5;
    unsigned char* qrow = out_q81 + (size_t)r * n_q_blks * 36;
    for (int blk = wid; blk < n_q_blks; blk += nwarps) {
        const int idx = (blk << 5) + lane;
        const float normed = xr[idx] * inv_rms * (w ? w[idx] : 1.0f);
        orow[idx] = normed;

        float amax = fabsf(normed);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        const float d = (amax > 1e-9f) ? (amax / 127.0f) : 0.0f;
        float qf = (d > 0.0f) ? __builtin_roundf(normed / d) : 0.0f;
        if (qf > 127.0f) qf = 127.0f;
        if (qf < -127.0f) qf = -127.0f;
        const signed char qi = (signed char)qf;

        float fsum = qf;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) fsum += __shfl_xor(fsum, off, 32);

        unsigned char* dst = qrow + blk * 36;
        if (lane == 0) {
            const float d_fin = (d > 65504.0f) ? 65504.0f : d;
            const float sv = fsum * d;
            const float s_fin = (sv > 65504.0f) ? 65504.0f : ((sv < -65504.0f) ? -65504.0f : sv);
            _Float16 hd = (_Float16)d_fin;
            _Float16 hs = (_Float16)s_fin;
            unsigned short wd, ws;
            __builtin_memcpy(&wd, &hd, 2);
            __builtin_memcpy(&ws, &hs, 2);
            dst[0] = (unsigned char)(wd & 0xFF);
            dst[1] = (unsigned char)(wd >> 8);
            dst[2] = (unsigned char)(ws & 0xFF);
            dst[3] = (unsigned char)(ws >> 8);
        }
        ((signed char*)(dst + 4))[lane] = qi;
    }
}

// Top-1 softmax confidence of a single logit row: writes 1/sum(exp(x-max)).
// One block reduction over the row, one 4-byte D2H (no full-row readback).
extern "C" __global__ void grim_ghost_raven_top1_conf_f32(
    const float* __restrict__ logits,
    float* __restrict__ out_conf,
    int n)
{
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    float m = -3.402823466e+38f;
    for (int i = tid; i < n; i += bdim) {
        const float x = logits[i];
        if (x > m) m = x;
    }
    __shared__ float s_buf[1024];
    s_buf[tid] = m;
    __syncthreads();
    for (int off = bdim >> 1; off > 0; off >>= 1) {
        if (tid < off) s_buf[tid] = fmaxf(s_buf[tid], s_buf[tid + off]);
        __syncthreads();
    }
    const float mx = s_buf[0];
    float s = 0.0f;
    for (int i = tid; i < n; i += bdim) {
        s += expf(logits[i] - mx);
    }
    s_buf[tid] = s;
    __syncthreads();
    for (int off = bdim >> 1; off > 0; off >>= 1) {
        if (tid < off) s_buf[tid] += s_buf[tid + off];
        __syncthreads();
    }
    if (tid == 0) {
        out_conf[0] = (s_buf[0] > 0.0f) ? (1.0f / s_buf[0]) : 0.0f;
    }
}
"#;

/// Kernel symbol names exported by [`GHOST_RAVEN_HIP_SRC`].
pub const GHOST_RAVEN_KERNELS: &[&str] = &[
    "grim_ghost_raven_w4_bf16dot_nk_row8_f32",
    "grim_ghost_raven_q8_0_bf16dot_nk_row8_f32",
    "grim_ghost_raven_wc128_bf16dot_nk_row8_f32",
    "grim_ghost_raven_q4_0_bf16dot_nk_row8_f32",
    "grim_ghost_raven_q4_1_bf16dot_nk_row8_f32",
    "grim_ghost_raven_q5_0_bf16dot_nk_row8_f32",
    "grim_ghost_raven_q5_1_bf16dot_nk_row8_f32",
    "grim_ghost_raven_q4_k_bf16dot_nk_row8_f32",
    "grim_ghost_raven_q5_k_bf16dot_nk_row8_f32",
    "grim_ghost_raven_q6_k_bf16dot_nk_row8_f32",
    "grim_ghost_raven_q3_k_bf16dot_nk_row8_f32",
    "grim_ghost_raven_iq4_nl_bf16dot_nk_row8_f32",
    "grim_ghost_raven_rmsnorm_q8_1",
    "grim_ghost_raven_top1_conf_f32",
];

/// Runtime gate for the GhostRaven W4 BF16-dot arm (default ON; `GRIM_GHOST_RAVEN=0|false|off` disables).
pub fn ghost_raven_enabled() -> bool {
    !matches!(
        std::env::var("GRIM_GHOST_RAVEN").ok().as_deref(),
        Some("0") | Some("false") | Some("FALSE") | Some("off") | Some("OFF")
    )
}

/// Runtime gate for using GhostRaven in MoE projections (default ON; `GRIM_MOE_GHOST_RAVEN=0|false|off` disables).
pub fn moe_ghost_raven_enabled() -> bool {
    !matches!(
        std::env::var("GRIM_MOE_GHOST_RAVEN").ok().as_deref(),
        Some("0") | Some("false") | Some("FALSE") | Some("off") | Some("OFF")
    )
}

/// Returns `true` when GhostRaven is the ideal default kernel for `(m, k, fmt)`.
pub fn ghost_raven_ideal_for(m: usize, k: usize, fmt: GhostQuantFormat) -> bool {
    if !ghost_raven_enabled() || m == 0 || m > 8 || k == 0 {
        return false;
    }
    match fmt {
        GhostQuantFormat::W4Global => k % 8 == 0,
        GhostQuantFormat::Q8_0
        | GhostQuantFormat::Q4_0
        | GhostQuantFormat::Q4_1
        | GhostQuantFormat::Q5_0
        | GhostQuantFormat::Q5_1
        | GhostQuantFormat::Iq4Nl => k % 32 == 0,
        GhostQuantFormat::WhiteCrowU4G128 => k % 128 == 0,
        GhostQuantFormat::Q4K
        | GhostQuantFormat::Q5K
        | GhostQuantFormat::Q6K
        | GhostQuantFormat::Q3K => k % 256 == 0,
    }
}

/// MoE expert `down_proj` wrapper dispatching to `grim_ghost_raven_w4_bf16dot_nk_row8_f32`.
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_moe_down_on_stream(
    device: &RocmDevice,
    a_bf16_ptr: u64,
    down_qw_ptr: u64,
    scale: f32,
    out_ptr: u64,
    tokens: i32,
    inter: i32,
    hidden: i32,
    stream: HipStream,
) -> Result<()> {
    launch_ghost_raven_w4_bf16dot_nk_row8_on_stream(
        device,
        a_bf16_ptr,
        down_qw_ptr,
        scale,
        out_ptr,
        tokens,
        inter,
        hidden,
        stream,
    )
}

#[inline]
fn arg<T>(v: &mut T) -> *mut c_void {
    (v as *mut T).cast::<c_void>()
}

/// Launch dual-output `grim_ghost_raven_rmsnorm_q8_1` (`f32` normed + `q8_1` quantized in one pass).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_rmsnorm_q8_1_on_stream(
    device: &RocmDevice,
    x_ptr: u64,
    w_ptr: u64,
    out_f32_ptr: u64,
    out_q81_ptr: u64,
    rows: i32,
    dim: i32,
    eps: f32,
    stream: HipStream,
) -> Result<()> {
    let grid = rows.max(1) as u32;
    let block = 1024u32; // 32 W32 wavefronts per row
    let mut xp = x_ptr;
    let mut wp = w_ptr;
    let mut ofp = out_f32_ptr;
    let mut oqp = out_q81_ptr;
    let mut rr = rows;
    let mut dd = dim;
    let mut ee = eps;
    let mut params = [
        arg(&mut xp),
        arg(&mut wp),
        arg(&mut ofp),
        arg(&mut oqp),
        arg(&mut rr),
        arg(&mut dd),
        arg(&mut ee),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_rmsnorm_q8_1",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_rmsnorm_q8_1",
                HipDim3::new(grid, 1, 1),
                HipDim3::new(block, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_raven_w4_bf16dot_nk_row8_f32` on an explicit stream.
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_w4_bf16dot_nk_row8_on_stream(
    device: &RocmDevice,
    a_bf16_ptr: u64,
    qw_ptr: u64,
    scale: f32,
    out_ptr: u64,
    m: i32,
    k: i32,
    n: i32,
    stream: HipStream,
) -> Result<()> {
    let block = 256u32;
    let warps_per_blk = block / 32;
    let grid = ((n.max(1) as u32) + warps_per_blk - 1) / warps_per_blk;
    let mut ap = a_bf16_ptr;
    let mut qp = qw_ptr;
    let mut sc = scale;
    let mut op = out_ptr;
    let mut mm = m;
    let mut kk = k;
    let mut nn = n;
    let mut params = [
        arg(&mut ap),
        arg(&mut qp),
        arg(&mut sc),
        arg(&mut op),
        arg(&mut mm),
        arg(&mut kk),
        arg(&mut nn),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_w4_bf16dot_nk_row8_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_w4_bf16dot_nk_row8_f32",
                HipDim3::new(grid, 1, 1),
                HipDim3::new(block, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}
