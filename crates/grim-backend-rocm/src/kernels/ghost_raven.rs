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

// Exact IEEE fp16 -> fp32 conversion (no <hip/hip_fp16.h> dependency in hiprtc).
__device__ __forceinline__ float grim_ghost_raven_f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    const uint32_t exp = ((uint32_t)h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x3FFu;
    if (exp == 0) {
        const float v = (float)mant * 5.9604644775390625e-8f; // 2^-24
        return __uint_as_float(sign | __float_as_uint(v));
    }
    if (exp == 0x1Fu) {
        return __uint_as_float(sign | 0x7F800000u | (mant << 13));
    }
    return __uint_as_float(sign | ((exp + 112u) << 23) | (mant << 13));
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

// Fused Tier-2 MTP draft-step argmax + top-1 softmax confidence of one logit
// row: ONE kernel launch and ONE 8-byte D2H of `[argmax_id: u32, conf: f32]`.
// `mx` uses the exact `grim_ghost_raven_top1_conf_f32` max + expf reduction
// order (bitwise-identical confidence), and argmax uses the exact
// `grim_argmax_stage1`/`stage2` rule (NaN never selected, first index wins ties).
// One 256-thread block, grid-stride loops handle any vocab width.
extern "C" __global__ void grim_ghost_raven_argmax_top1_conf_f32(
    const float* __restrict__ logits,
    unsigned int* __restrict__ out_id,
    float* __restrict__ out_conf,
    int n)
{
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    float m = -3.402823466e+38f;
    float best_val = -1e38f;
    int best_idx = -1;
    for (int i = tid; i < n; i += bdim) {
        const float x = logits[i];
        if (x > m) m = x;
        if (x == x && (best_idx == -1 || x > best_val)) {
            best_val = x;
            best_idx = i;
        }
    }
    __shared__ float s_m[1024];
    __shared__ float s_bv[1024];
    __shared__ int s_bi[1024];
    s_m[tid] = m;
    s_bv[tid] = best_val;
    s_bi[tid] = best_idx;
    __syncthreads();
    for (int off = bdim >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            s_m[tid] = fmaxf(s_m[tid], s_m[tid + off]);
            const int oi = s_bi[tid + off];
            const int ti = s_bi[tid];
            if (oi != -1) {
                if (ti == -1) {
                    s_bi[tid] = oi;
                    s_bv[tid] = s_bv[tid + off];
                } else if (s_bv[tid + off] > s_bv[tid]
                           || (s_bv[tid + off] == s_bv[tid] && oi < ti)) {
                    s_bi[tid] = oi;
                    s_bv[tid] = s_bv[tid + off];
                }
            }
        }
        __syncthreads();
    }
    const float mx = s_m[0];
    float s = 0.0f;
    for (int i = tid; i < n; i += bdim) {
        s += expf(logits[i] - mx);
    }
    s_m[tid] = s;
    __syncthreads();
    for (int off = bdim >> 1; off > 0; off >>= 1) {
        if (tid < off) s_m[tid] += s_m[tid + off];
        __syncthreads();
    }
    if (tid == 0) {
        out_id[0] = (s_bi[0] >= 0) ? (unsigned int)s_bi[0] : 0u;
        out_conf[0] = (s_m[0] > 0.0f) ? (1.0f / s_m[0]) : 0.0f;
    }
}

// QSA device-select gather-attend over the K8V4 arena, consuming cell ids
// written by `grim_ghost_raven_qsa_block_topk_devlen` directly from device
// memory (no host selection readback, no f32 K/V gather buffer).
//
// K8V4 layout (per KV head, per 32-element block):
//   K: 36 B = [fp16 d][2 B pad][32 int8 codes]
//   V: 20 B = [fp16 d][fp16 min][16 B u4 nibbles, low/high]
//
// Arithmetic order is intentionally identical to the host oracle
// `qwen4exp_qsa::masked_gqa_attention` so the bitwise `to_bits()` parity gates
// hold: sequential dot over `d = 0..head_dim`, `dot * scale + 0.0f`, ordered
// max, `expf` + sequential denominator sum, `p /= sum`, then sequential V
// accumulation over cells for each output channel. `ids` is `[seq_len,
// id_stride]` with `-1` padding beyond the selected count, so `id_stride` is a
// fixed launch-time width across graph replays. `n_ids <= 4096` (launcher
// checked). One block per (row, head), 256 threads (one output channel each).
#pragma clang fp contract(off)
extern "C" __global__ void grim_ghost_raven_qsa_gather_attend_k8v4_devidx(
    const float* __restrict__ q, const uint8_t* __restrict__ k8, const uint8_t* __restrict__ v4,
    const int32_t* __restrict__ ids, int n_ids, float* __restrict__ out,
    int num_heads, int num_kv_heads, int head_dim, float scale, int id_stride)
{
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int kvh = h / (num_heads / num_kv_heads);
    const int nblk = head_dim >> 5;
    const long long k_row_bytes = (long long)num_kv_heads * nblk * 36;
    const long long v_row_bytes = (long long)num_kv_heads * nblk * 20;
    const long long q_stride = (long long)num_heads * head_dim;
    const long long out_off = (long long)row * q_stride + (long long)h * head_dim;
    const int32_t* __restrict__ row_ids = ids + (long long)row * id_stride;
    const float* __restrict__ q_row = q + out_off;

    __shared__ float s_p[4096];
    __shared__ int s_cells[4096];
    __shared__ int s_n_valid;

    if (tid == 0) {
        int n_valid = 0;
        for (int i = 0; i < n_ids; ++i) {
            const int cell = row_ids[i];
            if (cell < 0) continue;
            float dot = 0.0f;
            const uint8_t* kb0 = k8 + (long long)cell * k_row_bytes
                                   + (long long)kvh * nblk * 36;
            for (int d = 0; d < head_dim; ++d) {
                const uint8_t* kb = kb0 + (d >> 5) * 36;
                const float kd = grim_ghost_raven_f16_to_f32(
                    *reinterpret_cast<const uint16_t*>(kb));
                const float kv = kd * (float)((signed char)kb[4 + (d & 31)]);
                dot += q_row[d] * kv;
            }
            s_p[n_valid] = dot * scale + 0.0f;
            s_cells[n_valid] = cell;
            ++n_valid;
        }
        s_n_valid = n_valid;
    }
    __syncthreads();
    if (s_n_valid == 0) {
        if (tid < head_dim) out[out_off + tid] = 0.0f;
        return;
    }
    if (tid == 0) {
        float mx = -3.402823466e+38f;
        for (int i = 0; i < s_n_valid; ++i) {
            const float s = s_p[i];
            if (s > mx) mx = s;
        }
        float sum = 0.0f;
        for (int i = 0; i < s_n_valid; ++i) {
            // `exp()` in f64 then round to f32 matches host libm `expf`
            // bit-for-bit; hiprtc's f32 `expf` differs by 1 ULP.
            const float p = (float)exp((double)(s_p[i] - mx));
            s_p[i] = p;
            sum += p;
        }
        if (sum > 0.0f) {
            for (int i = 0; i < s_n_valid; ++i) s_p[i] /= sum;
        } else {
            s_n_valid = 0;
        }
    }
    __syncthreads();
    if (s_n_valid == 0) {
        if (tid < head_dim) out[out_off + tid] = 0.0f;
        return;
    }
    for (int d = tid; d < head_dim; d += 256) {
        const int blk = d >> 5;
        const int de = d & 31;
        float acc = 0.0f;
        for (int i = 0; i < s_n_valid; ++i) {
            const uint8_t* vb = v4 + (long long)s_cells[i] * v_row_bytes
                                  + (long long)kvh * nblk * 20 + blk * 20;
            const float vd = grim_ghost_raven_f16_to_f32(
                *reinterpret_cast<const uint16_t*>(vb));
            const float vm = grim_ghost_raven_f16_to_f32(
                *reinterpret_cast<const uint16_t*>(vb + 2));
            const int nib = (de < 16)
                ? (int)(vb[4 + de] & 0xF)
                : (int)(vb[4 + (de - 16)] >> 4);
            acc += s_p[i] * (vd * (float)nib + vm);
        }
        out[out_off + d] = acc;
    }
}
#pragma clang fp contract(on)

// Capture-safe block-score kernel for the device-select chain: identical
// arithmetic to `grim_qsa_index_score_rows`, but `complete` is read from
// `len_dev` (the live KV count after append) instead of a baked host scalar.
// Grid is `[max_blocks, seq_len]`, scores are `[seq_len, score_stride]`.
extern "C" __global__ void grim_ghost_raven_qsa_index_score_devlen(
    const float* __restrict__ keys,     // [max_blocks, idx_dim]
    const float* __restrict__ q_rows,   // [seq_len, n_idx_h, idx_dim]
    float* __restrict__ scores,         // [seq_len, score_stride]
    const int* __restrict__ len_dev,    // [1] = n_kv AFTER append
    int seq_len, int score_stride, int r, int idx_dim, int n_idx_h)
{
    const int b = blockIdx.x;
    const int t = blockIdx.y;
    const int n_kv = len_dev[0] - seq_len + t + 1;
    const int complete = n_kv / r;
    if (b >= complete) return;
    const int lane = threadIdx.x % 32;
    const float* k = keys + (long long)b * idx_dim;
    const float* q = q_rows + (long long)t * n_idx_h * idx_dim;

    float acc = 0.0f;
    for (int h = 0; h < n_idx_h; ++h) {
        const float* qh = q + (long long)h * idx_dim;
        float part = 0.0f;
        for (int d = lane; d < idx_dim; d += 32) {
            part += qh[d] * k[d];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            part += __shfl_xor(part, off);
        }
        if (lane == 0) {
            acc += fmaxf(part, 0.0f);
        }
    }
    if (lane == 0) {
        scores[(long long)t * score_stride + b] = acc;
    }
}

// Capture-safe exact block-level QSA top-k matching
// `qwen4exp_qsa::select_compression_indices` and `grim_qsa_block_topk`:
//   - Only complete blocks `0..complete` compete for `block_budget = top_k / r`.
//   - Deterministic tie-breaking: higher score first, lower block_id first.
//   - Unconditional tail `[complete * r ..= q_pos]` (clamped `< n_kv`) appended.
//   - Output `[seq_len, width]` sorted ascending, `-1` padded past the count,
//     and `out_count[0..seq_len]` set. `q_pos = len_dev[0] - seq_len + t`
//     is read from the device length cell so capture replay stays exact.
extern "C" __global__ void grim_ghost_raven_qsa_block_topk_devlen(
    const float* __restrict__ scores,   // [seq_len, score_stride]
    const int* __restrict__ len_dev,    // [1] = n_kv AFTER append
    int32_t* __restrict__ out_cells,    // [seq_len, width]
    int32_t* __restrict__ out_count,    // [seq_len]
    int seq_len, int score_stride, int width, int top_k, int r)
{
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int q_pos = len_dev[0] - seq_len + t;
    const int n_kv = q_pos + 1;
    const int complete = n_kv / r;
    const int block_budget = top_k / r;
    const int n_blocks = (complete > 16384) ? 16384 : complete;
    const int k_sel = (block_budget < n_blocks) ? block_budget : n_blocks;
    const float* __restrict__ s_row = scores + (long long)t * score_stride;
    int32_t* __restrict__ o_row = out_cells + (long long)t * width;

    __shared__ unsigned int picked[512]; // 512 * 32 = 16384 block bits
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    __shared__ int s_sel_blocks[512];    // up to 512 selected blocks

    for (int i = tid; i < 512; i += 256) {
        picked[i] = 0u;
    }
    for (int i = tid; i < width; i += 256) {
        o_row[i] = -1;
    }
    if (tid == 0) out_count[t] = 0;
    __syncthreads();

    const int k_cap = (k_sel > 512) ? 512 : k_sel;
    int actual_blocks = 0;
    for (int step = 0; step < k_cap; ++step) {
        float best_v = -3.402823466e+38f;
        int best_i = 0x7fffffff;
        bool has_any = false;
        for (int b = tid; b < n_blocks; b += 256) {
            if ((picked[b >> 5] >> (b & 31)) & 1u) continue;
            float v = s_row[b];
            if (!isfinite(v)) continue;
            if (!has_any || v > best_v || (v == best_v && b < best_i)) {
                best_v = v;
                best_i = b;
                has_any = true;
            }
        }
        s_val[tid] = has_any ? best_v : -3.402823466e+38f;
        s_idx[tid] = has_any ? best_i : 0x7fffffff;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) {
                int oi = s_idx[tid + off];
                if (oi != 0x7fffffff) {
                    float ov = s_val[tid + off];
                    int ci = s_idx[tid];
                    float cv = s_val[tid];
                    if (ci == 0x7fffffff || ov > cv || (ov == cv && oi < ci)) {
                        s_val[tid] = ov;
                        s_idx[tid] = oi;
                    }
                }
            }
            __syncthreads();
        }
        int winner = s_idx[0];
        if (winner == 0x7fffffff) break;
        if (tid == 0) {
            picked[winner >> 5] |= (1u << (winner & 31));
            s_sel_blocks[actual_blocks] = winner;
        }
        actual_blocks += 1;
        __syncthreads();
    }

    // Sort selected block ids ascending (insertion sort on <= 512 ints by thread 0).
    if (tid == 0) {
        for (int i = 1; i < actual_blocks; ++i) {
            int key = s_sel_blocks[i];
            int j = i - 1;
            while (j >= 0 && s_sel_blocks[j] > key) {
                s_sel_blocks[j + 1] = s_sel_blocks[j];
                --j;
            }
            s_sel_blocks[j + 1] = key;
        }
        int n_out = 0;
        for (int i = 0; i < actual_blocks; ++i) {
            int base = s_sel_blocks[i] * r;
            for (int j = 0; j < r; ++j) {
                int c = base + j;
                if (c < n_kv && n_out < width) o_row[n_out++] = c;
            }
        }
        int tail_start = complete * r;
        int tail_end = (q_pos + 1 < n_kv) ? (q_pos + 1) : n_kv;
        for (int c = tail_start; c < tail_end && n_out < width; ++c) {
            o_row[n_out++] = c;
        }
        for (int i = n_out; i < width; ++i) o_row[i] = -1;
        out_count[t] = n_out;
    }
}

// Capture-safe QSA indexer append + pool: identical math to
// `grim_qsa_indexer_append_pool`, but `pos = len_dev[0] - seq_len + t` is read
// from the device length cell (bumped by the KV append immediately before this
// launch) instead of a baked scalar, so a captured graph stays correct as the
// context grows on replay. One 256-thread block processes `seq_len` tokens in
// causal order so the `r`-token tail reduction never races with a later token.
extern "C" __global__ void grim_ghost_raven_qsa_append_pool_devlen(
    const float* __restrict__ k_new,
    float* __restrict__ k_tail,
    float* __restrict__ k_pooled,
    const float* __restrict__ k_norm_w,
    const int* __restrict__ len_dev,
    int seq_len, int r, int idx_dim, int rotary_dim, float rms_eps, float rope_theta)
{
    const int tid = threadIdx.x;
    __shared__ float s_vec[256];
    __shared__ float s_sq[256];
    const int half = rotary_dim / 2;

    for (int t = 0; t < seq_len; ++t) {
        const int pos = len_dev[0] - seq_len + t;
        const int slot = pos % r;
        if (tid < idx_dim) {
            k_tail[(long long)slot * idx_dim + tid] = k_new[(long long)t * idx_dim + tid];
        }
        __syncthreads();
        if ((pos + 1) % r != 0) {
            __syncthreads();
            continue;
        }

        float val = 0.0f;
        if (tid < idx_dim) {
            for (int j = 0; j < r; ++j) {
                val += k_tail[(long long)j * idx_dim + tid];
            }
            val /= (float)r;
            s_vec[tid] = val;
            s_sq[tid] = val * val;
        } else {
            s_sq[tid] = 0.0f;
        }
        __syncthreads();

        if (k_norm_w != nullptr) {
            for (int off = 128; off > 0; off >>= 1) {
                if (tid < off) s_sq[tid] += s_sq[tid + off];
                __syncthreads();
            }
            float inv_rms = 1.0f / sqrtf(s_sq[0] / (float)idx_dim + rms_eps);
            if (tid < idx_dim) {
                s_vec[tid] = s_vec[tid] * inv_rms * k_norm_w[tid];
            }
            __syncthreads();
        }

        const int block_id = pos / r;
        const float blk_pos = (float)(block_id * r);
        if (tid < half) {
            // Match host libm `powf`/`sin_cos` bit-for-bit at large RoPE
            // positions (pos ~ 2048): libdevice f32 `powf` can be 1 ULP off,
            // which shifts the angle by ~1e-4 rad and breaks the 1e-4 gate.
            float freq = (float)(1.0 / pow((double)rope_theta, (double)((2.0f * (float)tid) / (float)rotary_dim)));
            float angle = blk_pos * freq;
            float c = (float)cos((double)angle);
            float s = (float)sin((double)angle);
            float x0 = s_vec[tid];
            float x1 = s_vec[tid + half];
            s_vec[tid] = x0 * c - x1 * s;
            s_vec[tid + half] = x0 * s + x1 * c;
        }
        __syncthreads();
        if (tid < idx_dim) {
            k_pooled[(long long)block_id * idx_dim + tid] = s_vec[tid];
        }
        __syncthreads();
    }
}

// Capture-safe QSA indexer query transform: per-head RMSNorm + partial NeoX
// RoPE entirely on device. `pos = len_dev[0] - seq_len + row` is read from the
// device length cell so graph replay tracks the live context. Host math order
// (`1.0 / theta.powf(2*i/rotary_dim)`) is kept verbatim.
extern "C" __global__ void grim_ghost_raven_qsa_norm_rope_q(
    const float* __restrict__ q_idx,
    const float* __restrict__ norm_w,
    const int* __restrict__ len_dev,
    float* __restrict__ q_normed,
    int seq_len, int n_idx_h, int idx_dim, int rotary_dim,
    float eps, float rope_theta)
{
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = len_dev[0] - seq_len + row;
    const long long off = ((long long)row * n_idx_h + h) * idx_dim;
    const float* src = q_idx + off;
    float* dst = q_normed + off;

    __shared__ float s_x[256];
    __shared__ float s_sq[256];
    float v = (tid < idx_dim) ? src[tid] : 0.0f;
    s_sq[tid] = (tid < idx_dim) ? (v * v) : 0.0f;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_sq[tid] += s_sq[tid + stride];
        __syncthreads();
    }
    const float inv_rms = 1.0f / sqrtf(s_sq[0] / (float)idx_dim + eps);
    if (tid < idx_dim) {
        s_x[tid] = v * inv_rms * ((norm_w != nullptr) ? norm_w[tid] : 1.0f);
    }
    __syncthreads();
    const int half = rotary_dim / 2;
    if (tid < idx_dim) {
        dst[tid] = s_x[tid];
    }
    if (half > 0 && tid < half) {
        const float freq = (float)(1.0 / pow((double)rope_theta, (double)((2.0f * (float)tid) / (float)rotary_dim)));
        const float angle = (float)pos * freq;
        const float c = (float)cos((double)angle);
        const float s = (float)sin((double)angle);
        const float x0 = s_x[tid];
        const float x1 = s_x[tid + half];
        dst[tid] = x0 * c - x1 * s;
        dst[tid + half] = x0 * s + x1 * c;
    }
}

// ── Qwen4 MoE grouped pointer-table kernels (fmt 7 = IQ4_NL, fmt 3 = Q3_K) ──
//
// `grim_ghost_raven_{iq4nl,q3k}_q81_moe_grouped` in dot_gemv.rs use the
// CONTIGUOUS-bank + expert_map ABI for Inkling2Loop. Qwen4's `Qwen38FusedKqBank`
// carries one device pointer per expert instead, so these entry points take the
// same 8-argument pointer-table ABI as `grim_dot4_iq3s_q81_moe_grouped`
// (`grid = (ceil(N/4), total_slots, 1)`, `block = (32, 1, 1)`).
//
// The decode operation order is identical to the contiguous-bank
// `grim_dot4_{iq4nl,q3k}_q81_moe_grouped` at block=32 (wave=0): same Q8_1
// block loads, same `grim_sdot4` chain, same `d_w * d_a * (float)pos` product,
// same `__shfl_xor(16..1)` reduction. GhostRaven and dot4 entry points below
// share one device helper per format so the two arm selections are bitwise
// equal by construction (no epsilon). No silent fallback: an unsupported fmt
// is rejected by the launcher, never mapped onto another decode.

__device__ __forceinline__ void grim_ghost_raven_qwen4_iq4nl_moe_grouped_body(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int total_slots, int N, int K, int shared_a)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= total_slots || col_base >= N) return;

    const int exp = (int)router_experts[row];
    const unsigned char* B_iq4nl = (const unsigned char*)B_ptrs[exp];

    const int n_blocks = K / 32;
    const long long a_row_bytes = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const long long a_idx = (shared_a > 1) ? ((long long)row / (long long)shared_a) : (shared_a ? 0LL : (long long)row);
    const unsigned char* a_row = A_q81 + a_idx * a_row_bytes;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_blocks * 18;
    const unsigned char* b0 = B_iq4nl + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int blk_base = 0; blk_base < n_blocks; blk_base += 32) {
        const int blk = blk_base + lane;
        const bool blk_valid = (blk < n_blocks);

        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (blk_valid) {
            const unsigned char* a_blk = a_row + (long long)blk * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        float d_w[4];
        grim_u128_a2 qv[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (blk_valid && j < active_cols) {
                const unsigned char* b_blk = b0 + j * col_stride + (long long)blk * 18;
                d_w[j] = fp16_to_float_device(((const unsigned short*)b_blk)[0]);
                qv[j] = *(const grim_u128_a2*)(b_blk + 2);
            } else {
                d_w[j] = 0.0f;
                qv[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned qw[4] = {qv[j].x, qv[j].y, qv[j].z, qv[j].w};
            int pos = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                pos = grim_sdot4(a4[w],     grim_kv4_iq4xs_valu_fast(qw[w]),      pos);
                pos = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_valu_fast(qw[w] >> 4), pos);
            }
            facc[j] += d_w[j] * d_a * (float)pos;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

__device__ __forceinline__ void grim_ghost_raven_qwen4_q3k_moe_grouped_body(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int total_slots, int N, int K, int shared_a)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= total_slots || col_base >= N) return;

    const int exp = (int)router_experts[row];
    const unsigned char* B_q3k = (const unsigned char*)B_ptrs[exp];

    const int sub   = lane & 7;
    const int s_id  = lane >> 3;
    const int half  = sub >> 2;
    const int j4    = sub & 3;
    const int odd   = sub & 1;
    const int shift = 2 * j4;
    const int is0   = 2 * sub;

    const int n_sb = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const long long a_row_bytes = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const long long a_idx = (shared_a > 1) ? ((long long)row / (long long)shared_a) : (shared_a ? 0LL : (long long)row);
    const unsigned char* a_row = A_q81 + a_idx * a_row_bytes;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const unsigned char* b0 = B_q3k + (long long)col_base * col_stride;

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + s_id;
        const bool sb_valid = (sb < n_sb);
        float d_a = 0.0f;
        int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (sb_valid) {
            const unsigned char* a_blk = a_row + (long long)(sb * 8 + sub) * GRIM_Q8_1_BYTES;
            d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
            __builtin_memcpy(a4, a_blk + 4, 32);
        }

        unsigned short d_v[4], sc_lo_v[4], sc_hi_v[4];
        grim_u128_a2 q_own_v[4], h_own_v[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (sb_valid && j < active_cols) {
                const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                d_v[j]     = ((const unsigned short*)b_sb)[54];
                sc_lo_v[j] = *(const unsigned short*)(b_sb + 96 + (is0 & 6));
                sc_hi_v[j] = *(const unsigned short*)(b_sb + 104 + (is0 & 2));
                h_own_v[j] = *(const grim_u128_a2*)(b_sb + odd * 16);
                q_own_v[j] = *(const grim_u128_a2*)(b_sb + 32 + half * 32 + odd * 16);
            } else {
                d_v[j] = 0u; sc_lo_v[j] = 0u; sc_hi_v[j] = 0u;
                h_own_v[j] = (grim_u128_a2){0, 0, 0, 0};
                q_own_v[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const float d = fp16_to_float_device(d_v[j]);
            const unsigned s0_lo = (unsigned)sc_lo_v[j] & 0xFFu;
            const unsigned s1_lo = (unsigned)sc_lo_v[j] >> 8;
            const unsigned s0_hi_b = (unsigned)sc_hi_v[j] & 0xFFu;
            const unsigned s1_hi_b = (unsigned)sc_hi_v[j] >> 8;
            const unsigned s0_hi = (s0_hi_b >> (4 * half + 2 * ((is0 >> 2) & 1))) & 0x03u;
            const unsigned s1_hi = (s1_hi_b >> (4 * half + 2 * (((is0 + 1) >> 2) & 1))) & 0x03u;
            const unsigned v0 = (half ? ((s0_lo >> 4) & 0x0Fu) : (s0_lo & 0x0Fu)) | (s0_hi << 4);
            const unsigned v1 = (half ? ((s1_lo >> 4) & 0x0Fu) : (s1_lo & 0x0Fu)) | (s1_hi << 4);
            const int sc0 = (int)(v0 >= 128u ? (int)v0 - 256 : (int)v0) - 32;
            const int sc1 = (int)(v1 >= 128u ? (int)v1 - 256 : (int)v1) - 32;

            const grim_u128_a2 q_own = q_own_v[j];
            const grim_u128_a2 h_own = h_own_v[j];
            grim_u128_a2 q_part, h_part;
            q_part.x = (unsigned)__shfl_xor((int)q_own.x, 1);
            q_part.y = (unsigned)__shfl_xor((int)q_own.y, 1);
            q_part.z = (unsigned)__shfl_xor((int)q_own.z, 1);
            q_part.w = (unsigned)__shfl_xor((int)q_own.w, 1);
            h_part.x = (unsigned)__shfl_xor((int)h_own.x, 1);
            h_part.y = (unsigned)__shfl_xor((int)h_own.y, 1);
            h_part.z = (unsigned)__shfl_xor((int)h_own.z, 1);
            h_part.w = (unsigned)__shfl_xor((int)h_own.w, 1);

            const unsigned qw[8] = {
                odd ? q_part.x : q_own.x, odd ? q_part.y : q_own.y,
                odd ? q_part.z : q_own.z, odd ? q_part.w : q_own.w,
                odd ? q_own.x : q_part.x, odd ? q_own.y : q_part.y,
                odd ? q_own.z : q_part.z, odd ? q_own.w : q_part.w
            };
            const unsigned hw[8] = {
                odd ? h_part.x : h_own.x, odd ? h_part.y : h_own.y,
                odd ? h_part.z : h_own.z, odd ? h_part.w : h_own.w,
                odd ? h_own.x : h_part.x, odd ? h_own.y : h_part.y,
                odd ? h_own.z : h_part.z, odd ? h_own.w : h_part.w
            };

            int pos0 = 0, pos1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                const unsigned mag = (qw[w] >> shift) & 0x03030303u;
                const unsigned hbit = (((~hw[w]) >> sub) & 0x01010101u) * 0xFCu;
                const int q4 = (int)(mag | hbit);
                if (w < 4) pos0 = grim_sdot4(a4[w], q4, pos0);
                else       pos1 = grim_sdot4(a4[w], q4, pos1);
            }
            if (sb_valid) {
                facc[j] += d * d_a * ((float)sc0 * (float)pos0 + (float)sc1 * (float)pos1);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            facc[j] += __shfl_xor(facc[j], off);
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++)
            C[(long long)row * N + col_base + j] = facc[j];
    }
}

extern "C" __global__ void __launch_bounds__(32) grim_ghost_raven_qwen4_iq4nl_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int total_slots, int N, int K, int shared_a)
{
    grim_ghost_raven_qwen4_iq4nl_moe_grouped_body(A_q81, B_ptrs, router_experts, C, total_slots, N, K, shared_a);
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_qwen4_iq4nl_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int total_slots, int N, int K, int shared_a)
{
    grim_ghost_raven_qwen4_iq4nl_moe_grouped_body(A_q81, B_ptrs, router_experts, C, total_slots, N, K, shared_a);
}

extern "C" __global__ void __launch_bounds__(32) grim_ghost_raven_qwen4_q3k_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int total_slots, int N, int K, int shared_a)
{
    grim_ghost_raven_qwen4_q3k_moe_grouped_body(A_q81, B_ptrs, router_experts, C, total_slots, N, K, shared_a);
}

extern "C" __global__ void __launch_bounds__(32) grim_dot4_qwen4_q3k_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int total_slots, int N, int K, int shared_a)
{
    grim_ghost_raven_qwen4_q3k_moe_grouped_body(A_q81, B_ptrs, router_experts, C, total_slots, N, K, shared_a);
}
// Neutrino-2 GhostRaven trellis-coded MoE GEMV (4-wave, block=128).
// Caches `trellis_codebook` (1024 x u32 = 4 KB) in LDS and decodes 32-row
// interleaved `tb_data` tiles (`18/23/27/32/36` words per tile for r=4..8).
static __device__ __forceinline__ unsigned short gr_tb_scramble(unsigned short state) {
    unsigned short m = state;
    m ^= (unsigned short)(m >> 8);
    m = (unsigned short)(m * 0x88B5u);
    m ^= (unsigned short)(m >> 7);
    m = (unsigned short)(m * 0xDB2Du);
    m ^= (unsigned short)(m >> 9);
    return m;
}

static __device__ __forceinline__ int gr_tb_words_per_tile(int rate) {
    switch (rate) {
        case 4: return 18;
        case 5: return 23;
        case 6: return 27;
        case 7: return 32;
        case 8: return 36;
        default: return 0;
    }
}

extern "C" __global__ void __launch_bounds__(128) grim_ghost_raven_tb_moe_grouped(
    const float* __restrict__ A_rot,
    const unsigned int* __restrict__ tb_data,
    const int* __restrict__ tb_index,
    const float* __restrict__ tb_scale,
    const unsigned int* __restrict__ trellis_codebook,
    const unsigned int* __restrict__ expert_ids,
    float* __restrict__ C,
    int k_top, int rows, int cols)
{
    __shared__ unsigned int lut_lds[1024];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        lut_lds[i] = trellis_codebook[i];
    }
    __syncthreads();

    const int k_idx = blockIdx.y;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (k_idx >= k_top || r >= rows) return;

    const unsigned int e = expert_ids[k_idx];
    const int word_off = tb_index[e * 2 + 0];
    const int rate     = tb_index[e * 2 + 1];
    const int wpt = gr_tb_words_per_tile(rate);
    if (wpt == 0) return;

    const int tiles_per_row = cols / 576;
    const int row_group = r >> 5;
    const int row_in_group = r & 31;
    const int group_stride = 32 * tiles_per_row * wpt;
    const int tile_group_base = word_off + row_group * group_stride;
    const int total_bits = 144 * rate;
    const int is_odd = rate & 1;
    const float sc = tb_scale[(size_t)e * rows + r];
    const float* a_row = A_rot + (size_t)k_idx * cols;

    float acc = 0.0f;
    for (int t = 0; t < tiles_per_row; ++t) {
        const unsigned int* t_base = tb_data + tile_group_base + t * wpt * 32 + row_in_group;
        const float* a_tile = a_row + t * 576;
        // Build a continuous MSB-first 32-bit sliding bit-buffer.
        // For odd rates, word 0 already repeats the tile's last 16 bits in its high half,
        // so the stream starts at bit 16; for even rates, prepend the last word.
        unsigned int w_prev = is_odd ? t_base[0] : t_base[(wpt - 1) * 32];
        int cur_w = is_odd ? 1 : 0;
        unsigned int w_cur = t_base[cur_w * 32];
        int bit_pos = is_odd ? 16 : 32; // bit offset of state MSB inside (w_prev << 32 | w_cur)
        for (int step = 0; step < 144; ++step) {
            int end_off = bit_pos + rate;
            if (end_off > 64) {
                end_off -= 32;
                w_prev = w_cur;
                cur_w = (cur_w + 1 < wpt) ? (cur_w + 1) : 0;
                w_cur = t_base[cur_w * 32];
            }
            const unsigned long long win =
                ((unsigned long long)w_prev << 32) | (unsigned long long)w_cur;
            const unsigned short state =
                (unsigned short)((win >> (64 - end_off)) & 0xFFFFu);
            bit_pos = end_off;
            if (bit_pos >= 64) {
                bit_pos -= 32;
                w_prev = w_cur;
                cur_w = (cur_w + 1 < wpt) ? (cur_w + 1) : 0;
                w_cur = t_base[cur_w * 32];
            }
            const unsigned short m = gr_tb_scramble(state);
            const unsigned int packed = lut_lds[m & 0x03FFu];
            const int rot = (m >> 14) & 3;
            const int signs = (m >> 10) & 0x0F;
            const int c0 = step * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int lane_b = (i + rot) & 3;
                const float raw = (float)((signed char)((packed >> (lane_b * 8)) & 0xFFu));
                const float wv = ((signs >> i) & 1) ? -raw : raw;
                acc = fmaf(wv, a_tile[c0 + i], acc);
            }
        }
    }
    C[(size_t)k_idx * rows + r] = acc * sc;
}

// On-device deterministic expert-slot grouper for Neutrino-2 `tb_moe_grouped_i8_dot4`.
// Groups `expert_ids[0..total_k]` into chunks of up to 8 slots sharing one `expert_id`.
// For decode/verify (`seq <= 8`), each active expert emits 1 chunk, so its trellis tile
// is decoded once across all tokens that routed to it.
extern "C" __global__ void __launch_bounds__(128) grim_ghost_raven_tb_group_slots(
    const unsigned int* __restrict__ expert_ids,
    unsigned int* __restrict__ group_expert,
    unsigned int* __restrict__ group_count,
    unsigned int* __restrict__ group_slots,
    unsigned int* __restrict__ group_n_active,
    int total_k,
    int n_experts)
{
    const int tid = threadIdx.x;
    __shared__ unsigned int s_ids[512];
    __shared__ unsigned int s_off[128];
    const int cached = (total_k <= 512) ? 1 : 0;
    if (cached) {
        for (int i = tid; i < total_k; i += 128) {
            s_ids[i] = expert_ids[i];
        }
    }
    __syncthreads();

    // Count occurrences of experts handled by thread `tid` (fast path: n_experts == 128).
    unsigned int my_chunks = 0;
    for (int e = tid; e < n_experts; e += 128) {
        unsigned int cnt = 0;
        for (int k = 0; k < total_k; ++k) {
            const unsigned int eid = cached ? s_ids[k] : expert_ids[k];
            if (eid == (unsigned int)e) ++cnt;
        }
        my_chunks += (cnt + 7u) >> 3;
    }

    // Deterministic inclusive scan over 128 threads.
    s_off[tid] = my_chunks;
    __syncthreads();
    for (int stride = 1; stride < 128; stride <<= 1) {
        unsigned int add = (tid >= stride) ? s_off[tid - stride] : 0u;
        __syncthreads();
        s_off[tid] += add;
        __syncthreads();
    }
    if (tid == 127) {
        group_n_active[0] = s_off[127];
    }

    unsigned int out_g = (tid == 0) ? 0u : s_off[tid - 1];
    for (int e = tid; e < n_experts; e += 128) {
        unsigned int chunk_cnt = 0;
        for (int k = 0; k < total_k; ++k) {
            const unsigned int eid = cached ? s_ids[k] : expert_ids[k];
            if (eid == (unsigned int)e) {
                group_slots[(size_t)out_g * 8u + chunk_cnt] = (unsigned int)k;
                ++chunk_cnt;
                if (chunk_cnt == 8u) {
                    group_expert[out_g] = (unsigned int)e;
                    group_count[out_g] = 8u;
                    ++out_g;
                    chunk_cnt = 0;
                }
            }
        }
        if (chunk_cnt > 0u) {
            group_expert[out_g] = (unsigned int)e;
            group_count[out_g] = chunk_cnt;
            ++out_g;
        }
    }
}

// On-device Neutrino-2 `R^T x` rotation + symmetric per-576-tile `int8` quantization
// for `grim_ghost_raven_tb_moe_grouped_i8_dot4`.
// Outputs `dst_i8 [n_rows, cols]` (`signed char`) and `dst_sc [n_rows, cols / 576]` (`float`).
extern "C" __global__ void __launch_bounds__(256) grim_ghost_raven_neutrino_rot_t_tb_i8(
    const float* __restrict__ src,
    const float* __restrict__ rot_sign,
    const float* __restrict__ rot_q,
    signed char* __restrict__ dst_i8,
    float* __restrict__ dst_sc,
    int cols,
    int q_dim)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int h_dim = cols / q_dim;
    __shared__ float s_buf[4096];
    const float* x_row = src + (size_t)row * cols;
    for (int i = tid; i < cols; i += 256) {
        s_buf[i] = x_row[i] * rot_sign[i];
    }
    __syncthreads();

    const float inv_sqrt_h = rsqrtf((float)h_dim);
    for (int b = 0; b < q_dim; ++b) {
        float* blk = s_buf + b * h_dim;
        for (int step = 1; step < h_dim; step <<= 1) {
            for (int p = tid; p < (h_dim >> 1); p += 256) {
                const int pair = p / step;
                const int off = p % step;
                const int i0 = pair * (step << 1) + off;
                const int i1 = i0 + step;
                const float a = blk[i0];
                const float bv = blk[i1];
                blk[i0] = a + bv;
                blk[i1] = a - bv;
            }
            __syncthreads();
        }
        for (int i = tid; i < h_dim; i += 256) {
            blk[i] *= inv_sqrt_h;
        }
        __syncthreads();
    }

    __shared__ float s_out[4096];
    for (int j = tid; j < h_dim; j += 256) {
        float v[16];
        for (int c = 0; c < q_dim; ++c) {
            v[c] = s_buf[c * h_dim + j];
        }
        for (int r = 0; r < q_dim; ++r) {
            float acc = 0.0f;
            const float* qr = rot_q + r * q_dim;
            for (int c = 0; c < q_dim; ++c) {
                acc = fmaf(qr[c], v[c], acc);
            }
            s_out[r * h_dim + j] = acc;
        }
    }
    __syncthreads();

    const int n_tiles = cols / 576;
    __shared__ float s_red[256];
    signed char* d_i8 = dst_i8 + (size_t)row * cols;
    float* d_sc = dst_sc + (size_t)row * n_tiles;

    for (int t = 0; t < n_tiles; ++t) {
        const float* tile = s_out + t * 576;
        float amax = 0.0f;
        for (int i = tid; i < 576; i += 256) {
            float av = fabsf(tile[i]);
            if (av > amax) amax = av;
        }
        s_red[tid] = amax;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride && s_red[tid + stride] > s_red[tid]) {
                s_red[tid] = s_red[tid + stride];
            }
            __syncthreads();
        }
        const float g_amax = s_red[0];
        const float sc = g_amax * (1.0f / 127.0f);
        const float inv = (g_amax > 0.0f) ? (127.0f / g_amax) : 0.0f;
        if (tid == 0) {
            d_sc[t] = sc;
        }
        signed char* dst_t = d_i8 + t * 576;
        for (int i = tid; i < 576; i += 256) {
            int q = __float2int_rn(tile[i] * inv);
            q = max(-127, min(127, q));
            dst_t[i] = (signed char)q;
        }
        __syncthreads();
    }
}

// Neutrino-2 expert-grouped trellis MoE GEMV with `int8` activations and `grim_sdot4`.
// Decodes each active expert's trellis tiles ONCE per chunk of up to 8 slots sharing `expert_id`.
// `a_per_token == 1` for `gu` (slot `k_idx` reads token row `k_idx / k_top`),
// `a_per_token == 0` for `dn` (slot `k_idx` reads row `k_idx`).
extern "C" __global__ void __launch_bounds__(128) grim_ghost_raven_tb_moe_grouped_i8_dot4(
    const signed char* __restrict__ A_i8,
    const float* __restrict__ A_sc,
    const unsigned int* __restrict__ tb_data,
    const int* __restrict__ tb_index,
    const float* __restrict__ tb_scale,
    const unsigned int* __restrict__ trellis_codebook,
    const unsigned int* __restrict__ group_expert,
    const unsigned int* __restrict__ group_count,
    const unsigned int* __restrict__ group_slots,
    const unsigned int* __restrict__ group_n_active,
    float* __restrict__ C,
    int k_top,
    int rows,
    int cols,
    int a_per_token)
{
    const int g = blockIdx.y;
    if (g >= (int)group_n_active[0]) return;

    const int tid = threadIdx.x;
    const int r = blockIdx.x * 128 + tid;
    const bool valid_r = (r < rows);

    __shared__ unsigned int lut_lds[1024];
    for (int i = tid; i < 1024; i += 128) {
        lut_lds[i] = trellis_codebook[i];
    }

    const unsigned int e = group_expert[g];
    const int count = (int)group_count[g];
    const int word_off = tb_index[e * 2 + 0];
    const int rate     = tb_index[e * 2 + 1];
    const int wpt = gr_tb_words_per_tile(rate);
    if (wpt == 0 || count <= 0) return;

    __shared__ unsigned int s_slots[8];
    __shared__ int s_a_rows[8];
    if (tid < count) {
        const unsigned int slot = group_slots[(size_t)g * 8u + tid];
        s_slots[tid] = slot;
        s_a_rows[tid] = a_per_token ? ((int)slot / k_top) : (int)slot;
    }
    __syncthreads();

    const int tiles_per_row = cols / 576;
    const int row_group = r >> 5;
    const int row_in_group = r & 31;
    const int group_stride = 32 * tiles_per_row * wpt;
    const int tile_group_base = word_off + row_group * group_stride;
    const int is_odd = rate & 1;
    const float sc = valid_r ? tb_scale[(size_t)e * rows + r] : 0.0f;

    __shared__ int s_a4[8][144];
    __shared__ float s_asc[8];

    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;

    for (int t = 0; t < tiles_per_row; ++t) {
        // Cooperatively load `count` × 576 int8 activation bytes (144 int32 words each) into LDS.
        const int total_words = count * 144;
        for (int idx = tid; idx < total_words; idx += 128) {
            const int j = idx / 144;
            const int w = idx - j * 144;
            const int* a4_row = (const int*)(A_i8 + (size_t)s_a_rows[j] * cols + t * 576);
            s_a4[j][w] = a4_row[w];
        }
        if (tid < count) {
            s_asc[tid] = A_sc[(size_t)s_a_rows[tid] * tiles_per_row + t];
        }
        __syncthreads();

        if (valid_r) {
            int sumi[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) sumi[j] = 0;

            const unsigned int* t_base = tb_data + tile_group_base + t * wpt * 32 + row_in_group;
            unsigned int w_prev = is_odd ? t_base[0] : t_base[(wpt - 1) * 32];
            int cur_w = is_odd ? 1 : 0;
            unsigned int w_cur = t_base[cur_w * 32];
            int bit_pos = is_odd ? 16 : 32;

            for (int step = 0; step < 144; ++step) {
                int end_off = bit_pos + rate;
                if (end_off > 64) {
                    end_off -= 32;
                    w_prev = w_cur;
                    cur_w = (cur_w + 1 < wpt) ? (cur_w + 1) : 0;
                    w_cur = t_base[cur_w * 32];
                }
                const unsigned long long win =
                    ((unsigned long long)w_prev << 32) | (unsigned long long)w_cur;
                const unsigned short state =
                    (unsigned short)((win >> (64 - end_off)) & 0xFFFFu);
                bit_pos = end_off;
                if (bit_pos >= 64) {
                    bit_pos -= 32;
                    w_prev = w_cur;
                    cur_w = (cur_w + 1 < wpt) ? (cur_w + 1) : 0;
                    w_cur = t_base[cur_w * 32];
                }

                const unsigned short m = gr_tb_scramble(state);
                const unsigned int packed = lut_lds[m & 0x03FFu];
                const unsigned int rot_shift = ((m >> 14) & 3u) * 8u;
                const unsigned int rpacked = rot_shift
                    ? ((packed >> rot_shift) | (packed << (32u - rot_shift)))
                    : packed;
                const int signs = (m >> 10) & 0x0F;
                int b0 = (signed char)(rpacked & 0xFFu);
                int b1 = (signed char)((rpacked >> 8) & 0xFFu);
                int b2 = (signed char)((rpacked >> 16) & 0xFFu);
                int b3 = (signed char)((rpacked >> 24) & 0xFFu);
                if (signs & 1) b0 = -b0;
                if (signs & 2) b1 = -b1;
                if (signs & 4) b2 = -b2;
                if (signs & 8) b3 = -b3;
                const int w4 = (b0 & 0xFF) | ((b1 & 0xFF) << 8)
                             | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24);

                for (int j = 0; j < count; ++j) {
                    sumi[j] = grim_sdot4(w4, s_a4[j][step], sumi[j]);
                }
            }

            for (int j = 0; j < count; ++j) {
                acc[j] = fmaf((float)sumi[j], s_asc[j], acc[j]);
            }
        }
        __syncthreads();
    }

    if (valid_r) {
        for (int j = 0; j < count; ++j) {
            C[(size_t)s_slots[j] * rows + r] = acc[j] * sc;
        }
    }
}

// Branchless trellis state -> packed int8x4 word using `trellis_codebook` in LDS.
static __device__ __forceinline__ int gr_tb_decode_w4_branchless(
    unsigned short state,
    const unsigned int* __restrict__ lut_lds)
{
    const unsigned short m = gr_tb_scramble(state);
    const unsigned int packed = lut_lds[m & 0x03FFu];
    const unsigned int rot_shift = ((m >> 14) & 3u) * 8u;
    const unsigned int rpacked = rot_shift
        ? ((packed >> rot_shift) | (packed << (32u - rot_shift)))
        : packed;
    const unsigned int signs = (m >> 10) & 0x0Fu;
    int b0 = (signed char)(rpacked & 0xFFu);
    int b1 = (signed char)((rpacked >> 8) & 0xFFu);
    int b2 = (signed char)((rpacked >> 16) & 0xFFu);
    int b3 = (signed char)((rpacked >> 24) & 0xFFu);
    const int s0 = -((int)(signs & 1u));
    const int s1 = -((int)((signs >> 1) & 1u));
    const int s2 = -((int)((signs >> 2) & 1u));
    const int s3 = -((int)((signs >> 3) & 1u));
    b0 = (b0 ^ s0) - s0;
    b1 = (b1 ^ s1) - s1;
    b2 = (b2 ^ s2) - s2;
    b3 = (b3 ^ s3) - s3;
    return (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24);
}

// Fused softcapped SwiGLU + Neutrino-2 `R^T x` rotation + per-576-tile symmetric `int8` quant
// for MoE `down_proj` input (eliminates intermediate `[total_k, inter]` HBM write/read).
extern "C" __global__ void __launch_bounds__(256) grim_ghost_raven_neutrino_swiglu_rot_t_tb_i8(
    const float* __restrict__ gu_src,
    const float* __restrict__ rot_sign,
    const float* __restrict__ rot_q,
    signed char* __restrict__ dst_i8,
    float* __restrict__ dst_sc,
    float gate_cap,
    float up_cap,
    int cols,
    int q_dim)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int h_dim = cols / q_dim;
    __shared__ float s_buf[4096];
    const float* g_row = gu_src + (size_t)row * (2 * cols);
    for (int i = tid; i < cols; i += 256) {
        const float g = g_row[i];
        const float u = g_row[cols + i];
        const float gc = tanhf(g / gate_cap) * gate_cap;
        const float uc = tanhf(u / up_cap) * up_cap;
        const float sig = 1.0f / (1.0f + expf(-g));
        s_buf[i] = (gc * sig * uc) * rot_sign[i];
    }
    __syncthreads();

    const float inv_sqrt_h = rsqrtf((float)h_dim);
    for (int b = 0; b < q_dim; ++b) {
        float* blk = s_buf + b * h_dim;
        for (int step = 1; step < h_dim; step <<= 1) {
            for (int p = tid; p < (h_dim >> 1); p += 256) {
                const int pair = p / step;
                const int off = p % step;
                const int i0 = pair * (step << 1) + off;
                const int i1 = i0 + step;
                const float a = blk[i0];
                const float bv = blk[i1];
                blk[i0] = a + bv;
                blk[i1] = a - bv;
            }
            __syncthreads();
        }
        for (int i = tid; i < h_dim; i += 256) {
            blk[i] *= inv_sqrt_h;
        }
        __syncthreads();
    }

    __shared__ float s_out[4096];
    for (int j = tid; j < h_dim; j += 256) {
        float v[16];
        for (int c = 0; c < q_dim; ++c) {
            v[c] = s_buf[c * h_dim + j];
        }
        for (int r = 0; r < q_dim; ++r) {
            float acc = 0.0f;
            const float* qr = rot_q + r * q_dim;
            for (int c = 0; c < q_dim; ++c) {
                acc = fmaf(qr[c], v[c], acc);
            }
            s_out[r * h_dim + j] = acc;
        }
    }
    __syncthreads();

    const int n_tiles = cols / 576;
    __shared__ float s_red[256];
    signed char* d_i8 = dst_i8 + (size_t)row * cols;
    float* d_sc = dst_sc + (size_t)row * n_tiles;

    for (int t = 0; t < n_tiles; ++t) {
        const float* tile = s_out + t * 576;
        float amax = 0.0f;
        for (int i = tid; i < 576; i += 256) {
            float av = fabsf(tile[i]);
            if (av > amax) amax = av;
        }
        s_red[tid] = amax;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride && s_red[tid + stride] > s_red[tid]) {
                s_red[tid] = s_red[tid + stride];
            }
            __syncthreads();
        }
        const float g_amax = s_red[0];
        const float sc = g_amax * (1.0f / 127.0f);
        const float inv = (g_amax > 0.0f) ? (127.0f / g_amax) : 0.0f;
        if (tid == 0) {
            d_sc[t] = sc;
        }
        signed char* dst_t = d_i8 + t * 576;
        for (int i = tid; i < 576; i += 256) {
            int q = __float2int_rn(tile[i] * inv);
            q = max(-127, min(127, q));
            dst_t[i] = (signed char)q;
        }
        __syncthreads();
    }
}

// Carry-free SWAR 4-lane int8 negation for trellis codebook decode.
// Exact for all signed bytes 0x00..0xFF (including 0x00 -> 0x00 and 0x80 -> 0x80).
static __device__ __forceinline__ int gr_tb_decode_w4_swar(
    unsigned short state,
    const unsigned int* __restrict__ lut_lds)
{
    const unsigned short m = gr_tb_scramble(state);
    const unsigned int packed = lut_lds[m & 0x03FFu];
    const unsigned int rot_shift = ((m >> 14) & 3u) * 8u;
    const unsigned int rpacked = rot_shift
        ? ((packed >> rot_shift) | (packed << (32u - rot_shift)))
        : packed;
    const unsigned int signs = (m >> 10) & 0x0Fu;
    const unsigned int amask = ((signs & 1u)      )
                             | ((signs & 2u) << 7 )
                             | ((signs & 4u) << 14)
                             | ((signs & 8u) << 21);
    const unsigned int smask = amask * 0xFFu;
    const unsigned int f = rpacked ^ smask;
    return (int)(((f & 0x7F7F7F7Fu) + amask) ^ (f & 0x80808080u));
}

template <int COUNT>
static __device__ __forceinline__ void gr_tb_accum_step(
    int w4,
    int step,
    const int (&s_a4)[8][144],
    int count,
    int (&sumi)[COUNT])
{
    if constexpr (COUNT == 1) {
        sumi[0] = grim_sdot4(w4, s_a4[0][step], sumi[0]);
    } else if constexpr (COUNT == 2) {
        sumi[0] = grim_sdot4(w4, s_a4[0][step], sumi[0]);
        sumi[1] = grim_sdot4(w4, s_a4[1][step], sumi[1]);
    } else if constexpr (COUNT == 3) {
        sumi[0] = grim_sdot4(w4, s_a4[0][step], sumi[0]);
        sumi[1] = grim_sdot4(w4, s_a4[1][step], sumi[1]);
        sumi[2] = grim_sdot4(w4, s_a4[2][step], sumi[2]);
    } else if constexpr (COUNT == 4) {
        sumi[0] = grim_sdot4(w4, s_a4[0][step], sumi[0]);
        sumi[1] = grim_sdot4(w4, s_a4[1][step], sumi[1]);
        sumi[2] = grim_sdot4(w4, s_a4[2][step], sumi[2]);
        sumi[3] = grim_sdot4(w4, s_a4[3][step], sumi[3]);
    } else {
        for (int j = 0; j < count; ++j) {
            sumi[j] = grim_sdot4(w4, s_a4[j][step], sumi[j]);
        }
    }
}

template <int COUNT>
static __device__ __forceinline__ void gr_tb_decode_tile_allrates(
    const unsigned int* __restrict__ t_base,
    int rate,
    int wpt,
    const unsigned int* __restrict__ lut_lds,
    const int (&s_a4)[8][144],
    int count,
    int (&sumi)[COUNT])
{
    if (rate == 4) {
        unsigned int w_prev = t_base[17 * 32];
        int step = 0;
        for (int kw = 0; kw < 18; ++kw) {
            const unsigned int w_cur = t_base[kw * 32];
            const unsigned long long win =
                ((unsigned long long)w_prev << 32) | (unsigned long long)w_cur;
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const unsigned short state =
                    (unsigned short)((win >> (28 - sub * 4)) & 0xFFFFu);
                gr_tb_accum_step<COUNT>(gr_tb_decode_w4_swar(state, lut_lds), step++, s_a4, count, sumi);
            }
            w_prev = w_cur;
        }
    } else if (rate == 8) {
        unsigned int w_prev = t_base[35 * 32];
        int step = 0;
        for (int kw = 0; kw < 36; ++kw) {
            const unsigned int w_cur = t_base[kw * 32];
            const unsigned long long win =
                ((unsigned long long)w_prev << 32) | (unsigned long long)w_cur;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const unsigned short state =
                    (unsigned short)((win >> (24 - sub * 8)) & 0xFFFFu);
                gr_tb_accum_step<COUNT>(gr_tb_decode_w4_swar(state, lut_lds), step++, s_a4, count, sumi);
            }
            w_prev = w_cur;
        }
    } else if (rate == 6) {
        unsigned int w_prev = t_base[26 * 32];
        int step = 0;
        for (int mb = 0; mb < 9; ++mb) {
            const int b = mb * 3;
            const unsigned int w1 = t_base[(b + 0) * 32];
            const unsigned int w2 = t_base[(b + 1) * 32];
            const unsigned int w3 = t_base[(b + 2) * 32];
            const unsigned long long win01 =
                ((unsigned long long)w_prev << 32) | (unsigned long long)w1;
            const unsigned long long win12 =
                ((unsigned long long)w1 << 32) | (unsigned long long)w2;
            const unsigned long long win23 =
                ((unsigned long long)w2 << 32) | (unsigned long long)w3;
            #pragma unroll
            for (int s = 0; s < 5; ++s) {
                const unsigned short state = (unsigned short)((win01 >> (26 - s * 6)) & 0xFFFFu);
                gr_tb_accum_step<COUNT>(gr_tb_decode_w4_swar(state, lut_lds), step++, s_a4, count, sumi);
            }
            #pragma unroll
            for (int s = 0; s < 5; ++s) {
                const unsigned short state = (unsigned short)((win12 >> (28 - s * 6)) & 0xFFFFu);
                gr_tb_accum_step<COUNT>(gr_tb_decode_w4_swar(state, lut_lds), step++, s_a4, count, sumi);
            }
            #pragma unroll
            for (int s = 0; s < 6; ++s) {
                const unsigned short state = (unsigned short)((win23 >> (30 - s * 6)) & 0xFFFFu);
                gr_tb_accum_step<COUNT>(gr_tb_decode_w4_swar(state, lut_lds), step++, s_a4, count, sumi);
            }
            w_prev = w3;
        }
    } else if (rate == 5) {
        unsigned int w_prev = t_base[0];
        int cur_w = 1;
        unsigned int w_cur = t_base[32];
        int bit_pos = 16;
        for (int step = 0; step < 144; ++step) {
            int end_off = bit_pos + 5;
            if (end_off > 64) {
                end_off -= 32;
                w_prev = w_cur;
                cur_w = (cur_w + 1 < 23) ? (cur_w + 1) : 0;
                w_cur = t_base[cur_w * 32];
            }
            const unsigned long long win =
                ((unsigned long long)w_prev << 32) | (unsigned long long)w_cur;
            const unsigned short state =
                (unsigned short)((win >> (64 - end_off)) & 0xFFFFu);
            bit_pos = end_off;
            if (bit_pos >= 64) {
                bit_pos -= 32;
                w_prev = w_cur;
                cur_w = (cur_w + 1 < 23) ? (cur_w + 1) : 0;
                w_cur = t_base[cur_w * 32];
            }
            gr_tb_accum_step<COUNT>(gr_tb_decode_w4_swar(state, lut_lds), step, s_a4, count, sumi);
        }
    } else {
        // rate == 7 (odd, wpt == 32)
        unsigned int w_prev = t_base[0];
        int cur_w = 1;
        unsigned int w_cur = t_base[32];
        int bit_pos = 16;
        for (int step = 0; step < 144; ++step) {
            int end_off = bit_pos + 7;
            if (end_off > 64) {
                end_off -= 32;
                w_prev = w_cur;
                cur_w = (cur_w + 1 < wpt) ? (cur_w + 1) : 0;
                w_cur = t_base[cur_w * 32];
            }
            const unsigned long long win =
                ((unsigned long long)w_prev << 32) | (unsigned long long)w_cur;
            const unsigned short state =
                (unsigned short)((win >> (64 - end_off)) & 0xFFFFu);
            bit_pos = end_off;
            if (bit_pos >= 64) {
                bit_pos -= 32;
                w_prev = w_cur;
                cur_w = (cur_w + 1 < wpt) ? (cur_w + 1) : 0;
                w_cur = t_base[cur_w * 32];
            }
            gr_tb_accum_step<COUNT>(gr_tb_decode_w4_swar(state, lut_lds), step, s_a4, count, sumi);
        }
    }
}

// S1 (GRIM_TB_MOE_LUT64K=1): Expand the 1024-entry trellis codebook into the
// full 65536 x u32 (256 KB) L2-resident table once per device/codebook.
extern "C" __global__ void __launch_bounds__(256) grim_ghost_raven_tb_expand_lut64k(
    const unsigned int* __restrict__ lut1024,
    unsigned int* __restrict__ lut64k)
{
    __shared__ unsigned int lut_lds[1024];
    const int tid = threadIdx.x;
    #pragma unroll
    for (int i = tid; i < 1024; i += 256) {
        lut_lds[i] = lut1024[i];
    }
    __syncthreads();
    const unsigned int state = blockIdx.x * 256u + (unsigned int)tid;
    lut64k[state] = gr_tb_decode_w4_swar((unsigned short)state, lut_lds);
}

template <int COUNT>
static __device__ __forceinline__ void gr_tb_decode_tile_allrates_lut64k(
    const unsigned int* __restrict__ t_base,
    int rate,
    int wpt,
    const unsigned int* __restrict__ lut64k,
    const int (&s_a4)[8][144],
    int count,
    int (&sumi)[COUNT])
{
    if (rate == 4) {
        unsigned int w_prev = t_base[17 * 32];
        int step = 0;
        for (int kw = 0; kw < 18; ++kw) {
            const unsigned int w_cur = t_base[kw * 32];
            const unsigned long long win =
                ((unsigned long long)w_prev << 32) | (unsigned long long)w_cur;
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const unsigned short state =
                    (unsigned short)((win >> (28 - sub * 4)) & 0xFFFFu);
                gr_tb_accum_step<COUNT>(lut64k[state], step++, s_a4, count, sumi);
            }
            w_prev = w_cur;
        }
    } else if (rate == 8) {
        unsigned int w_prev = t_base[35 * 32];
        int step = 0;
        for (int kw = 0; kw < 36; ++kw) {
            const unsigned int w_cur = t_base[kw * 32];
            const unsigned long long win =
                ((unsigned long long)w_prev << 32) | (unsigned long long)w_cur;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const unsigned short state =
                    (unsigned short)((win >> (24 - sub * 8)) & 0xFFFFu);
                gr_tb_accum_step<COUNT>(lut64k[state], step++, s_a4, count, sumi);
            }
            w_prev = w_cur;
        }
    } else if (rate == 6) {
        unsigned int w_prev = t_base[26 * 32];
        int step = 0;
        for (int mb = 0; mb < 9; ++mb) {
            const int b = mb * 3;
            const unsigned int w1 = t_base[(b + 0) * 32];
            const unsigned int w2 = t_base[(b + 1) * 32];
            const unsigned int w3 = t_base[(b + 2) * 32];
            const unsigned long long win01 =
                ((unsigned long long)w_prev << 32) | (unsigned long long)w1;
            const unsigned long long win12 =
                ((unsigned long long)w1 << 32) | (unsigned long long)w2;
            const unsigned long long win23 =
                ((unsigned long long)w2 << 32) | (unsigned long long)w3;
            #pragma unroll
            for (int s = 0; s < 5; ++s) {
                const unsigned short state = (unsigned short)((win01 >> (26 - s * 6)) & 0xFFFFu);
                gr_tb_accum_step<COUNT>(lut64k[state], step++, s_a4, count, sumi);
            }
            #pragma unroll
            for (int s = 0; s < 5; ++s) {
                const unsigned short state = (unsigned short)((win12 >> (28 - s * 6)) & 0xFFFFu);
                gr_tb_accum_step<COUNT>(lut64k[state], step++, s_a4, count, sumi);
            }
            #pragma unroll
            for (int s = 0; s < 6; ++s) {
                const unsigned short state = (unsigned short)((win23 >> (30 - s * 6)) & 0xFFFFu);
                gr_tb_accum_step<COUNT>(lut64k[state], step++, s_a4, count, sumi);
            }
            w_prev = w3;
        }
    } else if (rate == 5) {
        unsigned int w_prev = t_base[0];
        int cur_w = 1;
        unsigned int w_cur = t_base[32];
        int bit_pos = 16;
        for (int step = 0; step < 144; ++step) {
            int end_off = bit_pos + 5;
            if (end_off > 64) {
                end_off -= 32;
                w_prev = w_cur;
                cur_w = (cur_w + 1 < 23) ? (cur_w + 1) : 0;
                w_cur = t_base[cur_w * 32];
            }
            const unsigned long long win =
                ((unsigned long long)w_prev << 32) | (unsigned long long)w_cur;
            const unsigned short state =
                (unsigned short)((win >> (64 - end_off)) & 0xFFFFu);
            bit_pos = end_off;
            if (bit_pos >= 64) {
                bit_pos -= 32;
                w_prev = w_cur;
                cur_w = (cur_w + 1 < 23) ? (cur_w + 1) : 0;
                w_cur = t_base[cur_w * 32];
            }
            gr_tb_accum_step<COUNT>(lut64k[state], step, s_a4, count, sumi);
        }
    } else {
        // rate == 7 (odd, wpt == 32)
        unsigned int w_prev = t_base[0];
        int cur_w = 1;
        unsigned int w_cur = t_base[32];
        int bit_pos = 16;
        for (int step = 0; step < 144; ++step) {
            int end_off = bit_pos + 7;
            if (end_off > 64) {
                end_off -= 32;
                w_prev = w_cur;
                cur_w = (cur_w + 1 < wpt) ? (cur_w + 1) : 0;
                w_cur = t_base[cur_w * 32];
            }
            const unsigned long long win =
                ((unsigned long long)w_prev << 32) | (unsigned long long)w_cur;
            const unsigned short state =
                (unsigned short)((win >> (64 - end_off)) & 0xFFFFu);
            bit_pos = end_off;
            if (bit_pos >= 64) {
                bit_pos -= 32;
                w_prev = w_cur;
                cur_w = (cur_w + 1 < wpt) ? (cur_w + 1) : 0;
                w_cur = t_base[cur_w * 32];
            }
            gr_tb_accum_step<COUNT>(lut64k[state], step, s_a4, count, sumi);
        }
    }
}

// S1: 256-thread WG all-rate trellis MoE GEMV using 256 KB L2-resident lut64k.
extern "C" __global__ void __launch_bounds__(256) grim_ghost_raven_tb_moe_grouped_i8_dot4_wg256_lut64k(
    const signed char* __restrict__ A_i8,
    const float* __restrict__ A_sc,
    const unsigned int* __restrict__ tb_data,
    const int* __restrict__ tb_index,
    const float* __restrict__ tb_scale,
    const unsigned int* __restrict__ lut64k,
    const unsigned int* __restrict__ group_expert,
    const unsigned int* __restrict__ group_count,
    const unsigned int* __restrict__ group_slots,
    const unsigned int* __restrict__ group_n_active,
    float* __restrict__ C,
    int k_top,
    int rows,
    int cols,
    int a_per_token)
{
    const int g = blockIdx.y;
    if (g >= (int)group_n_active[0]) return;

    const int tid = threadIdx.x;
    const int r = blockIdx.x * 256 + tid;
    const bool valid_r = (r < rows);

    const unsigned int e = group_expert[g];
    const int count = (int)group_count[g];
    const int word_off = tb_index[e * 2 + 0];
    const int rate     = tb_index[e * 2 + 1];
    const int wpt = gr_tb_words_per_tile(rate);
    if (wpt == 0 || count <= 0) return;

    __shared__ unsigned int s_slots[8];
    __shared__ int s_a_rows[8];
    if (tid < count) {
        const unsigned int slot = group_slots[(size_t)g * 8u + tid];
        s_slots[tid] = slot;
        s_a_rows[tid] = a_per_token ? ((int)slot / k_top) : (int)slot;
    }
    __syncthreads();

    const int tiles_per_row = cols / 576;
    const int row_group = r >> 5;
    const int row_in_group = r & 31;
    const int group_stride = 32 * tiles_per_row * wpt;
    const int tile_group_base = word_off + row_group * group_stride;
    const float sc = valid_r ? tb_scale[(size_t)e * rows + r] : 0.0f;

    __shared__ int s_a4[8][144];
    __shared__ float s_asc[8];

    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;

    for (int t = 0; t < tiles_per_row; ++t) {
        const int total_words = count * 144;
        for (int idx = tid; idx < total_words; idx += 256) {
            const int j = idx / 144;
            const int w = idx - j * 144;
            const int* a4_row = (const int*)(A_i8 + (size_t)s_a_rows[j] * cols + t * 576);
            s_a4[j][w] = a4_row[w];
        }
        if (tid < count) {
            s_asc[tid] = A_sc[(size_t)s_a_rows[tid] * tiles_per_row + t];
        }
        __syncthreads();

        if (valid_r) {
            const unsigned int* t_base = tb_data + tile_group_base + t * wpt * 32 + row_in_group;
            if (count == 1) {
                int sumi[1] = {0};
                gr_tb_decode_tile_allrates_lut64k<1>(t_base, rate, wpt, lut64k, s_a4, 1, sumi);
                acc[0] = fmaf((float)sumi[0], s_asc[0], acc[0]);
            } else if (count == 2) {
                int sumi[2] = {0, 0};
                gr_tb_decode_tile_allrates_lut64k<2>(t_base, rate, wpt, lut64k, s_a4, 2, sumi);
                acc[0] = fmaf((float)sumi[0], s_asc[0], acc[0]);
                acc[1] = fmaf((float)sumi[1], s_asc[1], acc[1]);
            } else if (count == 3) {
                int sumi[3] = {0, 0, 0};
                gr_tb_decode_tile_allrates_lut64k<3>(t_base, rate, wpt, lut64k, s_a4, 3, sumi);
                acc[0] = fmaf((float)sumi[0], s_asc[0], acc[0]);
                acc[1] = fmaf((float)sumi[1], s_asc[1], acc[1]);
                acc[2] = fmaf((float)sumi[2], s_asc[2], acc[2]);
            } else if (count == 4) {
                int sumi[4] = {0, 0, 0, 0};
                gr_tb_decode_tile_allrates_lut64k<4>(t_base, rate, wpt, lut64k, s_a4, 4, sumi);
                acc[0] = fmaf((float)sumi[0], s_asc[0], acc[0]);
                acc[1] = fmaf((float)sumi[1], s_asc[1], acc[1]);
                acc[2] = fmaf((float)sumi[2], s_asc[2], acc[2]);
                acc[3] = fmaf((float)sumi[3], s_asc[3], acc[3]);
            } else {
                int sumi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                gr_tb_decode_tile_allrates_lut64k<8>(t_base, rate, wpt, lut64k, s_a4, count, sumi);
                for (int j = 0; j < count; ++j) {
                    acc[j] = fmaf((float)sumi[j], s_asc[j], acc[j]);
                }
            }
        }
        __syncthreads();
    }

    if (valid_r) {
        for (int j = 0; j < count; ++j) {
            C[(size_t)s_slots[j] * rows + r] = acc[j] * sc;
        }
    }
}

// S2 (GRIM_TB_MOE_SPLITTILE=1): deterministic split-tile 256-thread WG all-rate trellis MoE GEMV.
// grid.z = tiles_per_row (4 for gu, 2 for dn); writes to partial[t, slot, r] (no atomicAdd).
extern "C" __global__ void __launch_bounds__(256) grim_ghost_raven_tb_moe_grouped_i8_dot4_wg256_splittile(
    const signed char* __restrict__ A_i8,
    const float* __restrict__ A_sc,
    const unsigned int* __restrict__ tb_data,
    const int* __restrict__ tb_index,
    const float* __restrict__ tb_scale,
    const unsigned int* __restrict__ trellis_codebook,
    const unsigned int* __restrict__ group_expert,
    const unsigned int* __restrict__ group_count,
    const unsigned int* __restrict__ group_slots,
    const unsigned int* __restrict__ group_n_active,
    float* __restrict__ partial,
    int k_top,
    int total_k,
    int rows,
    int cols,
    int a_per_token)
{
    const int g = blockIdx.y;
    if (g >= (int)group_n_active[0]) return;

    const int tid = threadIdx.x;
    const int r = blockIdx.x * 256 + tid;
    const bool valid_r = (r < rows);
    const int t = blockIdx.z;

    __shared__ unsigned int lut_lds[1024];
    #pragma unroll
    for (int i = tid; i < 1024; i += 256) {
        lut_lds[i] = trellis_codebook[i];
    }

    const unsigned int e = group_expert[g];
    const int count = (int)group_count[g];
    const int word_off = tb_index[e * 2 + 0];
    const int rate     = tb_index[e * 2 + 1];
    const int wpt = gr_tb_words_per_tile(rate);
    if (wpt == 0 || count <= 0) return;

    __shared__ unsigned int s_slots[8];
    __shared__ int s_a_rows[8];
    if (tid < count) {
        const unsigned int slot = group_slots[(size_t)g * 8u + tid];
        s_slots[tid] = slot;
        s_a_rows[tid] = a_per_token ? ((int)slot / k_top) : (int)slot;
    }
    __syncthreads();

    const int tiles_per_row = cols / 576;
    const int row_group = r >> 5;
    const int row_in_group = r & 31;
    const int group_stride = 32 * tiles_per_row * wpt;
    const int tile_group_base = word_off + row_group * group_stride;
    const float sc = valid_r ? tb_scale[(size_t)e * rows + r] : 0.0f;

    __shared__ int s_a4[8][144];
    __shared__ float s_asc[8];

    const int total_words = count * 144;
    for (int idx = tid; idx < total_words; idx += 256) {
        const int j = idx / 144;
        const int w = idx - j * 144;
        const int* a4_row = (const int*)(A_i8 + (size_t)s_a_rows[j] * cols + t * 576);
        s_a4[j][w] = a4_row[w];
    }
    if (tid < count) {
        s_asc[tid] = A_sc[(size_t)s_a_rows[tid] * tiles_per_row + t];
    }
    __syncthreads();

    if (valid_r) {
        const size_t t_base_off = (size_t)t * (size_t)total_k;
        const size_t sc_base_off = (size_t)tiles_per_row * (size_t)total_k;
        const unsigned int* t_base = tb_data + tile_group_base + t * wpt * 32 + row_in_group;
        if (count == 1) {
            int sumi[1] = {0};
            gr_tb_decode_tile_allrates<1>(t_base, rate, wpt, lut_lds, s_a4, 1, sumi);
            partial[(t_base_off + s_slots[0]) * rows + r] = (float)sumi[0];
            if (t == 0) partial[(sc_base_off + s_slots[0]) * rows + r] = sc;
        } else if (count == 2) {
            int sumi[2] = {0, 0};
            gr_tb_decode_tile_allrates<2>(t_base, rate, wpt, lut_lds, s_a4, 2, sumi);
            partial[(t_base_off + s_slots[0]) * rows + r] = (float)sumi[0];
            partial[(t_base_off + s_slots[1]) * rows + r] = (float)sumi[1];
            if (t == 0) {
                partial[(sc_base_off + s_slots[0]) * rows + r] = sc;
                partial[(sc_base_off + s_slots[1]) * rows + r] = sc;
            }
        } else if (count == 3) {
            int sumi[3] = {0, 0, 0};
            gr_tb_decode_tile_allrates<3>(t_base, rate, wpt, lut_lds, s_a4, 3, sumi);
            partial[(t_base_off + s_slots[0]) * rows + r] = (float)sumi[0];
            partial[(t_base_off + s_slots[1]) * rows + r] = (float)sumi[1];
            partial[(t_base_off + s_slots[2]) * rows + r] = (float)sumi[2];
            if (t == 0) {
                partial[(sc_base_off + s_slots[0]) * rows + r] = sc;
                partial[(sc_base_off + s_slots[1]) * rows + r] = sc;
                partial[(sc_base_off + s_slots[2]) * rows + r] = sc;
            }
        } else if (count == 4) {
            int sumi[4] = {0, 0, 0, 0};
            gr_tb_decode_tile_allrates<4>(t_base, rate, wpt, lut_lds, s_a4, 4, sumi);
            partial[(t_base_off + s_slots[0]) * rows + r] = (float)sumi[0];
            partial[(t_base_off + s_slots[1]) * rows + r] = (float)sumi[1];
            partial[(t_base_off + s_slots[2]) * rows + r] = (float)sumi[2];
            partial[(t_base_off + s_slots[3]) * rows + r] = (float)sumi[3];
            if (t == 0) {
                partial[(sc_base_off + s_slots[0]) * rows + r] = sc;
                partial[(sc_base_off + s_slots[1]) * rows + r] = sc;
                partial[(sc_base_off + s_slots[2]) * rows + r] = sc;
                partial[(sc_base_off + s_slots[3]) * rows + r] = sc;
            }
        } else {
            int sumi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            gr_tb_decode_tile_allrates<8>(t_base, rate, wpt, lut_lds, s_a4, count, sumi);
            for (int j = 0; j < count; ++j) {
                partial[(t_base_off + s_slots[j]) * rows + r] = (float)sumi[j];
                if (t == 0) partial[(sc_base_off + s_slots[j]) * rows + r] = sc;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) grim_ghost_raven_tb_moe_splittile_reduce(
    const float* __restrict__ partial,
    const float* __restrict__ A_sc,
    float* __restrict__ C,
    int k_top,
    int total_k,
    int rows,
    int tiles_per_row,
    int a_per_token)
{
    const int r = blockIdx.x * 256 + threadIdx.x;
    const int s = blockIdx.y;
    if (r >= rows || s >= total_k) return;
    const size_t stride = (size_t)total_k * (size_t)rows;
    const size_t off = (size_t)s * (size_t)rows + (size_t)r;
    const int a_row = a_per_token ? (s / k_top) : s;
    float acc = 0.0f;
    for (int t = 0; t < tiles_per_row; ++t) {
        const float s_asc = A_sc[(size_t)a_row * tiles_per_row + t];
        acc = fmaf(partial[(size_t)t * stride + off], s_asc, acc);
    }
    C[off] = acc * partial[(size_t)tiles_per_row * stride + off];
}

// S3 (GRIM_TB_MOE_DN_FUSED=1): fused deterministic split-tile dn reduce +
// weighted k_top expert accumulation directly into [seq, rows].
extern "C" __global__ void __launch_bounds__(256) grim_ghost_raven_tb_moe_splittile_dn_reduce(
    const float* __restrict__ partial,
    const float* __restrict__ A_sc,
    const float* __restrict__ router_w,
    float* __restrict__ out,
    int seq,
    int k_top,
    int rows,
    int tiles_per_row)
{
    const int r = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    if (r >= rows || tok >= seq) return;
    const int total_k = seq * k_top;
    const size_t stride = (size_t)total_k * (size_t)rows;
    float out_acc = 0.0f;
    for (int k = 0; k < k_top; ++k) {
        const int s = tok * k_top + k;
        const size_t off = (size_t)s * (size_t)rows + (size_t)r;
        float acc = 0.0f;
        for (int t = 0; t < tiles_per_row; ++t) {
            const float s_asc = A_sc[(size_t)s * tiles_per_row + t];
            acc = fmaf(partial[(size_t)t * stride + off], s_asc, acc);
        }
        const float val = acc * partial[(size_t)tiles_per_row * stride + off];
        out_acc += val * router_w[s];
    }
    out[(size_t)tok * (size_t)rows + (size_t)r] = out_acc;
}

// 256-thread WG all-rate (r=4..8) SWAR-negated expert-grouped trellis MoE GEMV.
// Same 8.6 KB LDS as `allrates`, half the `lut_lds`/`s_a4` cooperative reloads per row.
extern "C" __global__ void __launch_bounds__(256) grim_ghost_raven_tb_moe_grouped_i8_dot4_wg256(
    const signed char* __restrict__ A_i8,
    const float* __restrict__ A_sc,
    const unsigned int* __restrict__ tb_data,
    const int* __restrict__ tb_index,
    const float* __restrict__ tb_scale,
    const unsigned int* __restrict__ trellis_codebook,
    const unsigned int* __restrict__ group_expert,
    const unsigned int* __restrict__ group_count,
    const unsigned int* __restrict__ group_slots,
    const unsigned int* __restrict__ group_n_active,
    float* __restrict__ C,
    int k_top,
    int rows,
    int cols,
    int a_per_token)
{
    const int g = blockIdx.y;
    if (g >= (int)group_n_active[0]) return;

    const int tid = threadIdx.x;
    const int r = blockIdx.x * 256 + tid;
    const bool valid_r = (r < rows);

    __shared__ unsigned int lut_lds[1024];
    #pragma unroll
    for (int i = tid; i < 1024; i += 256) {
        lut_lds[i] = trellis_codebook[i];
    }

    const unsigned int e = group_expert[g];
    const int count = (int)group_count[g];
    const int word_off = tb_index[e * 2 + 0];
    const int rate     = tb_index[e * 2 + 1];
    const int wpt = gr_tb_words_per_tile(rate);
    if (wpt == 0 || count <= 0) return;

    __shared__ unsigned int s_slots[8];
    __shared__ int s_a_rows[8];
    if (tid < count) {
        const unsigned int slot = group_slots[(size_t)g * 8u + tid];
        s_slots[tid] = slot;
        s_a_rows[tid] = a_per_token ? ((int)slot / k_top) : (int)slot;
    }
    __syncthreads();

    const int tiles_per_row = cols / 576;
    const int row_group = r >> 5;
    const int row_in_group = r & 31;
    const int group_stride = 32 * tiles_per_row * wpt;
    const int tile_group_base = word_off + row_group * group_stride;
    const float sc = valid_r ? tb_scale[(size_t)e * rows + r] : 0.0f;

    __shared__ int s_a4[8][144];
    __shared__ float s_asc[8];

    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;

    for (int t = 0; t < tiles_per_row; ++t) {
        const int total_words = count * 144;
        for (int idx = tid; idx < total_words; idx += 256) {
            const int j = idx / 144;
            const int w = idx - j * 144;
            const int* a4_row = (const int*)(A_i8 + (size_t)s_a_rows[j] * cols + t * 576);
            s_a4[j][w] = a4_row[w];
        }
        if (tid < count) {
            s_asc[tid] = A_sc[(size_t)s_a_rows[tid] * tiles_per_row + t];
        }
        __syncthreads();

        if (valid_r) {
            const unsigned int* t_base = tb_data + tile_group_base + t * wpt * 32 + row_in_group;
            if (count == 1) {
                int sumi[1] = {0};
                gr_tb_decode_tile_allrates<1>(t_base, rate, wpt, lut_lds, s_a4, 1, sumi);
                acc[0] = fmaf((float)sumi[0], s_asc[0], acc[0]);
            } else if (count == 2) {
                int sumi[2] = {0, 0};
                gr_tb_decode_tile_allrates<2>(t_base, rate, wpt, lut_lds, s_a4, 2, sumi);
                acc[0] = fmaf((float)sumi[0], s_asc[0], acc[0]);
                acc[1] = fmaf((float)sumi[1], s_asc[1], acc[1]);
            } else if (count == 3) {
                int sumi[3] = {0, 0, 0};
                gr_tb_decode_tile_allrates<3>(t_base, rate, wpt, lut_lds, s_a4, 3, sumi);
                acc[0] = fmaf((float)sumi[0], s_asc[0], acc[0]);
                acc[1] = fmaf((float)sumi[1], s_asc[1], acc[1]);
                acc[2] = fmaf((float)sumi[2], s_asc[2], acc[2]);
            } else if (count == 4) {
                int sumi[4] = {0, 0, 0, 0};
                gr_tb_decode_tile_allrates<4>(t_base, rate, wpt, lut_lds, s_a4, 4, sumi);
                acc[0] = fmaf((float)sumi[0], s_asc[0], acc[0]);
                acc[1] = fmaf((float)sumi[1], s_asc[1], acc[1]);
                acc[2] = fmaf((float)sumi[2], s_asc[2], acc[2]);
                acc[3] = fmaf((float)sumi[3], s_asc[3], acc[3]);
            } else {
                int sumi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                gr_tb_decode_tile_allrates<8>(t_base, rate, wpt, lut_lds, s_a4, count, sumi);
                for (int j = 0; j < count; ++j) {
                    acc[j] = fmaf((float)sumi[j], s_asc[j], acc[j]);
                }
            }
        }
        __syncthreads();
    }

    if (valid_r) {
        for (int j = 0; j < count; ++j) {
            C[(size_t)s_slots[j] * rows + r] = acc[j] * sc;
        }
    }
}

// All-rate (r=4..8) SWAR-negated expert-grouped trellis MoE GEMV with count=1..4 specialization.
// Same 8.6 KB LDS and 128-thread launch grid as `r4fast`.
extern "C" __global__ void __launch_bounds__(128) grim_ghost_raven_tb_moe_grouped_i8_dot4_allrates(
    const signed char* __restrict__ A_i8,
    const float* __restrict__ A_sc,
    const unsigned int* __restrict__ tb_data,
    const int* __restrict__ tb_index,
    const float* __restrict__ tb_scale,
    const unsigned int* __restrict__ trellis_codebook,
    const unsigned int* __restrict__ group_expert,
    const unsigned int* __restrict__ group_count,
    const unsigned int* __restrict__ group_slots,
    const unsigned int* __restrict__ group_n_active,
    float* __restrict__ C,
    int k_top,
    int rows,
    int cols,
    int a_per_token)
{
    const int g = blockIdx.y;
    if (g >= (int)group_n_active[0]) return;

    const int tid = threadIdx.x;
    const int r = blockIdx.x * 128 + tid;
    const bool valid_r = (r < rows);

    __shared__ unsigned int lut_lds[1024];
    for (int i = tid; i < 1024; i += 128) {
        lut_lds[i] = trellis_codebook[i];
    }

    const unsigned int e = group_expert[g];
    const int count = (int)group_count[g];
    const int word_off = tb_index[e * 2 + 0];
    const int rate     = tb_index[e * 2 + 1];
    const int wpt = gr_tb_words_per_tile(rate);
    if (wpt == 0 || count <= 0) return;

    __shared__ unsigned int s_slots[8];
    __shared__ int s_a_rows[8];
    if (tid < count) {
        const unsigned int slot = group_slots[(size_t)g * 8u + tid];
        s_slots[tid] = slot;
        s_a_rows[tid] = a_per_token ? ((int)slot / k_top) : (int)slot;
    }
    __syncthreads();

    const int tiles_per_row = cols / 576;
    const int row_group = r >> 5;
    const int row_in_group = r & 31;
    const int group_stride = 32 * tiles_per_row * wpt;
    const int tile_group_base = word_off + row_group * group_stride;
    const float sc = valid_r ? tb_scale[(size_t)e * rows + r] : 0.0f;

    __shared__ int s_a4[8][144];
    __shared__ float s_asc[8];

    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;

    for (int t = 0; t < tiles_per_row; ++t) {
        const int total_words = count * 144;
        for (int idx = tid; idx < total_words; idx += 128) {
            const int j = idx / 144;
            const int w = idx - j * 144;
            const int* a4_row = (const int*)(A_i8 + (size_t)s_a_rows[j] * cols + t * 576);
            s_a4[j][w] = a4_row[w];
        }
        if (tid < count) {
            s_asc[tid] = A_sc[(size_t)s_a_rows[tid] * tiles_per_row + t];
        }
        __syncthreads();

        if (valid_r) {
            const unsigned int* t_base = tb_data + tile_group_base + t * wpt * 32 + row_in_group;
            if (count == 1) {
                int sumi[1] = {0};
                gr_tb_decode_tile_allrates<1>(t_base, rate, wpt, lut_lds, s_a4, 1, sumi);
                acc[0] = fmaf((float)sumi[0], s_asc[0], acc[0]);
            } else if (count == 2) {
                int sumi[2] = {0, 0};
                gr_tb_decode_tile_allrates<2>(t_base, rate, wpt, lut_lds, s_a4, 2, sumi);
                acc[0] = fmaf((float)sumi[0], s_asc[0], acc[0]);
                acc[1] = fmaf((float)sumi[1], s_asc[1], acc[1]);
            } else if (count == 3) {
                int sumi[3] = {0, 0, 0};
                gr_tb_decode_tile_allrates<3>(t_base, rate, wpt, lut_lds, s_a4, 3, sumi);
                acc[0] = fmaf((float)sumi[0], s_asc[0], acc[0]);
                acc[1] = fmaf((float)sumi[1], s_asc[1], acc[1]);
                acc[2] = fmaf((float)sumi[2], s_asc[2], acc[2]);
            } else if (count == 4) {
                int sumi[4] = {0, 0, 0, 0};
                gr_tb_decode_tile_allrates<4>(t_base, rate, wpt, lut_lds, s_a4, 4, sumi);
                acc[0] = fmaf((float)sumi[0], s_asc[0], acc[0]);
                acc[1] = fmaf((float)sumi[1], s_asc[1], acc[1]);
                acc[2] = fmaf((float)sumi[2], s_asc[2], acc[2]);
                acc[3] = fmaf((float)sumi[3], s_asc[3], acc[3]);
            } else {
                int sumi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                gr_tb_decode_tile_allrates<8>(t_base, rate, wpt, lut_lds, s_a4, count, sumi);
                for (int j = 0; j < count; ++j) {
                    acc[j] = fmaf((float)sumi[j], s_asc[j], acc[j]);
                }
            }
        }
        __syncthreads();
    }

    if (valid_r) {
        for (int j = 0; j < count; ++j) {
            C[(size_t)s_slots[j] * rows + r] = acc[j] * sc;
        }
    }
}

// Parallel wave-shuffle FWHT helper: runs step=1..16 via `__shfl_xor` (0 LDS, 0 barriers),
// then runs step=32..h_dim/2 across ALL `q_dim` blocks simultaneously (2-3 barriers total).
static __device__ __forceinline__ void gr_fwht_parallel_256(
    float* __restrict__ s_buf,
    int cols,
    int q_dim,
    int h_dim,
    int tid)
{
    // Steps 1, 2, 4, 8, 16 inside each 32-lane wave (bit-identical butterfly pairs).
    for (int i = tid; i < cols; i += 256) {
        float v = s_buf[i];
        const int lane = tid & 31;
        #pragma unroll
        for (int step = 1; step < 32; step <<= 1) {
            const float partner = __shfl_xor(v, step);
            v = ((lane & step) == 0) ? (v + partner) : (partner - v);
        }
        s_buf[i] = v;
    }
    __syncthreads();

    // Remaining steps (32, 64, [128]) in parallel across all `q_dim` blocks!
    const int half_h = h_dim >> 1;
    const int total_pairs = q_dim * half_h;
    for (int step = 32; step < h_dim; step <<= 1) {
        for (int tp = tid; tp < total_pairs; tp += 256) {
            const int b = tp / half_h;
            const int p = tp - b * half_h;
            const int pair = p / step;
            const int off = p - pair * step;
            const int i0 = b * h_dim + pair * (step << 1) + off;
            const int i1 = i0 + step;
            const float a = s_buf[i0];
            const float bv = s_buf[i1];
            s_buf[i0] = a + bv;
            s_buf[i1] = a - bv;
        }
        __syncthreads();
    }

    const float inv_sqrt_h = rsqrtf((float)h_dim);
    for (int i = tid; i < cols; i += 256) {
        s_buf[i] *= inv_sqrt_h;
    }
    __syncthreads();
}

// Fast wave-shuffle FWHT + `R^T x` rotation + per-576-tile symmetric `int8` quant.
extern "C" __global__ void __launch_bounds__(256) grim_ghost_raven_neutrino_rot_t_tb_i8_fast(
    const float* __restrict__ src,
    const float* __restrict__ rot_sign,
    const float* __restrict__ rot_q,
    signed char* __restrict__ dst_i8,
    float* __restrict__ dst_sc,
    int cols,
    int q_dim)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int h_dim = cols / q_dim;
    __shared__ float s_buf[4096];
    const float* x_row = src + (size_t)row * cols;
    for (int i = tid; i < cols; i += 256) {
        s_buf[i] = x_row[i] * rot_sign[i];
    }
    __syncthreads();

    gr_fwht_parallel_256(s_buf, cols, q_dim, h_dim, tid);

    __shared__ float s_out[4096];
    for (int j = tid; j < h_dim; j += 256) {
        float v[16];
        for (int c = 0; c < q_dim; ++c) {
            v[c] = s_buf[c * h_dim + j];
        }
        for (int r = 0; r < q_dim; ++r) {
            float acc = 0.0f;
            const float* qr = rot_q + r * q_dim;
            for (int c = 0; c < q_dim; ++c) {
                acc = fmaf(qr[c], v[c], acc);
            }
            s_out[r * h_dim + j] = acc;
        }
    }
    __syncthreads();

    const int n_tiles = cols / 576;
    __shared__ float s_wave[8];
    signed char* d_i8 = dst_i8 + (size_t)row * cols;
    float* d_sc = dst_sc + (size_t)row * n_tiles;

    for (int t = 0; t < n_tiles; ++t) {
        const float* tile = s_out + t * 576;
        float amax = 0.0f;
        for (int i = tid; i < 576; i += 256) {
            float av = fabsf(tile[i]);
            if (av > amax) amax = av;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o = __shfl_xor(amax, off);
            if (o > amax) amax = o;
        }
        if ((tid & 31) == 0) s_wave[tid >> 5] = amax;
        __syncthreads();
        float g_amax = s_wave[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_wave[w] > g_amax) g_amax = s_wave[w];
        }
        const float sc = g_amax * (1.0f / 127.0f);
        const float inv = (g_amax > 0.0f) ? (127.0f / g_amax) : 0.0f;
        if (tid == 0) d_sc[t] = sc;
        signed char* dst_t = d_i8 + t * 576;
        for (int i = tid; i < 576; i += 256) {
            int q = __float2int_rn(tile[i] * inv);
            q = max(-127, min(127, q));
            dst_t[i] = (signed char)q;
        }
        __syncthreads();
    }
}

// Fast fused softcapped SwiGLU + wave-shuffle FWHT + `R^T x` + symmetric `int8` quant.
// Preserves exact `g / gate_cap` and `u / up_cap` divisions (Lever C invariant).
extern "C" __global__ void __launch_bounds__(256) grim_ghost_raven_neutrino_swiglu_rot_t_tb_i8_fast(
    const float* __restrict__ gu_src,
    const float* __restrict__ rot_sign,
    const float* __restrict__ rot_q,
    signed char* __restrict__ dst_i8,
    float* __restrict__ dst_sc,
    float gate_cap,
    float up_cap,
    int cols,
    int q_dim)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int h_dim = cols / q_dim;
    __shared__ float s_buf[4096];
    const float* g_row = gu_src + (size_t)row * (2 * cols);
    for (int i = tid; i < cols; i += 256) {
        const float g = g_row[i];
        const float u = g_row[cols + i];
        const float gc = tanhf(g / gate_cap) * gate_cap;
        const float uc = tanhf(u / up_cap) * up_cap;
        const float sig = 1.0f / (1.0f + expf(-g));
        s_buf[i] = (gc * sig * uc) * rot_sign[i];
    }
    __syncthreads();

    gr_fwht_parallel_256(s_buf, cols, q_dim, h_dim, tid);

    __shared__ float s_out[4096];
    for (int j = tid; j < h_dim; j += 256) {
        float v[16];
        for (int c = 0; c < q_dim; ++c) {
            v[c] = s_buf[c * h_dim + j];
        }
        for (int r = 0; r < q_dim; ++r) {
            float acc = 0.0f;
            const float* qr = rot_q + r * q_dim;
            for (int c = 0; c < q_dim; ++c) {
                acc = fmaf(qr[c], v[c], acc);
            }
            s_out[r * h_dim + j] = acc;
        }
    }
    __syncthreads();

    const int n_tiles = cols / 576;
    __shared__ float s_wave[8];
    signed char* d_i8 = dst_i8 + (size_t)row * cols;
    float* d_sc = dst_sc + (size_t)row * n_tiles;

    for (int t = 0; t < n_tiles; ++t) {
        const float* tile = s_out + t * 576;
        float amax = 0.0f;
        for (int i = tid; i < 576; i += 256) {
            float av = fabsf(tile[i]);
            if (av > amax) amax = av;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o = __shfl_xor(amax, off);
            if (o > amax) amax = o;
        }
        if ((tid & 31) == 0) s_wave[tid >> 5] = amax;
        __syncthreads();
        float g_amax = s_wave[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_wave[w] > g_amax) g_amax = s_wave[w];
        }
        const float sc = g_amax * (1.0f / 127.0f);
        const float inv = (g_amax > 0.0f) ? (127.0f / g_amax) : 0.0f;
        if (tid == 0) d_sc[t] = sc;
        signed char* dst_t = d_i8 + t * 576;
        for (int i = tid; i < 576; i += 256) {
            int q = __float2int_rn(tile[i] * inv);
            q = max(-127, min(127, q));
            dst_t[i] = (signed char)q;
        }
        __syncthreads();
    }
}

// Low-LDS (`8.6 KB`, same 128-thread grid as `i8_dot4`) expert-grouped trellis MoE GEMV
// with branchless decode and unrolled `rate == 4` fast path.
extern "C" __global__ void __launch_bounds__(128) grim_ghost_raven_tb_moe_grouped_i8_dot4_r4fast(
    const signed char* __restrict__ A_i8,
    const float* __restrict__ A_sc,
    const unsigned int* __restrict__ tb_data,
    const int* __restrict__ tb_index,
    const float* __restrict__ tb_scale,
    const unsigned int* __restrict__ trellis_codebook,
    const unsigned int* __restrict__ group_expert,
    const unsigned int* __restrict__ group_count,
    const unsigned int* __restrict__ group_slots,
    const unsigned int* __restrict__ group_n_active,
    float* __restrict__ C,
    int k_top,
    int rows,
    int cols,
    int a_per_token)
{
    const int g = blockIdx.y;
    if (g >= (int)group_n_active[0]) return;

    const int tid = threadIdx.x;
    const int r = blockIdx.x * 128 + tid;
    const bool valid_r = (r < rows);

    __shared__ unsigned int lut_lds[1024];
    for (int i = tid; i < 1024; i += 128) {
        lut_lds[i] = trellis_codebook[i];
    }

    const unsigned int e = group_expert[g];
    const int count = (int)group_count[g];
    const int word_off = tb_index[e * 2 + 0];
    const int rate     = tb_index[e * 2 + 1];
    const int wpt = gr_tb_words_per_tile(rate);
    if (wpt == 0 || count <= 0) return;

    __shared__ unsigned int s_slots[8];
    __shared__ int s_a_rows[8];
    if (tid < count) {
        const unsigned int slot = group_slots[(size_t)g * 8u + tid];
        s_slots[tid] = slot;
        s_a_rows[tid] = a_per_token ? ((int)slot / k_top) : (int)slot;
    }
    __syncthreads();

    const int tiles_per_row = cols / 576;
    const int row_group = r >> 5;
    const int row_in_group = r & 31;
    const int group_stride = 32 * tiles_per_row * wpt;
    const int tile_group_base = word_off + row_group * group_stride;
    const int is_odd = rate & 1;
    const float sc = valid_r ? tb_scale[(size_t)e * rows + r] : 0.0f;

    __shared__ int s_a4[8][144];
    __shared__ float s_asc[8];

    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;

    for (int t = 0; t < tiles_per_row; ++t) {
        const int total_words = count * 144;
        for (int idx = tid; idx < total_words; idx += 128) {
            const int j = idx / 144;
            const int w = idx - j * 144;
            const int* a4_row = (const int*)(A_i8 + (size_t)s_a_rows[j] * cols + t * 576);
            s_a4[j][w] = a4_row[w];
        }
        if (tid < count) {
            s_asc[tid] = A_sc[(size_t)s_a_rows[tid] * tiles_per_row + t];
        }
        __syncthreads();

        if (valid_r) {
            int sumi[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) sumi[j] = 0;

            const unsigned int* t_base = tb_data + tile_group_base + t * wpt * 32 + row_in_group;
            if (rate == 4) {
                unsigned int w_prev = t_base[17 * 32];
                int step = 0;
                for (int kw = 0; kw < 18; ++kw) {
                    const unsigned int w_cur = t_base[kw * 32];
                    const unsigned long long win =
                        ((unsigned long long)w_prev << 32) | (unsigned long long)w_cur;
                    #pragma unroll
                    for (int sub = 0; sub < 8; ++sub) {
                        const unsigned short state =
                            (unsigned short)((win >> (28 - sub * 4)) & 0xFFFFu);
                        const int w4 = gr_tb_decode_w4_branchless(state, lut_lds);
                        for (int j = 0; j < count; ++j) {
                            sumi[j] = grim_sdot4(w4, s_a4[j][step], sumi[j]);
                        }
                        ++step;
                    }
                    w_prev = w_cur;
                }
            } else {
                unsigned int w_prev = is_odd ? t_base[0] : t_base[(wpt - 1) * 32];
                int cur_w = is_odd ? 1 : 0;
                unsigned int w_cur = t_base[cur_w * 32];
                int bit_pos = is_odd ? 16 : 32;

                for (int step = 0; step < 144; ++step) {
                    int end_off = bit_pos + rate;
                    if (end_off > 64) {
                        end_off -= 32;
                        w_prev = w_cur;
                        cur_w = (cur_w + 1 < wpt) ? (cur_w + 1) : 0;
                        w_cur = t_base[cur_w * 32];
                    }
                    const unsigned long long win =
                        ((unsigned long long)w_prev << 32) | (unsigned long long)w_cur;
                    const unsigned short state =
                        (unsigned short)((win >> (64 - end_off)) & 0xFFFFu);
                    bit_pos = end_off;
                    if (bit_pos >= 64) {
                        bit_pos -= 32;
                        w_prev = w_cur;
                        cur_w = (cur_w + 1 < wpt) ? (cur_w + 1) : 0;
                        w_cur = t_base[cur_w * 32];
                    }
                    const int w4 = gr_tb_decode_w4_branchless(state, lut_lds);
                    for (int j = 0; j < count; ++j) {
                        sumi[j] = grim_sdot4(w4, s_a4[j][step], sumi[j]);
                    }
                }
            }

            for (int j = 0; j < count; ++j) {
                acc[j] = fmaf((float)sumi[j], s_asc[j], acc[j]);
            }
        }
        __syncthreads();
    }

    if (valid_r) {
        for (int j = 0; j < count; ++j) {
            C[(size_t)s_slots[j] * rows + r] = acc[j] * sc;
        }
    }
}
// GhostRaven KV4 devlen attention kernel (4-bit symmetric K + 4-bit symmetric V,
// 20 B per 32 elements: 4-byte f32 scale + 16 packed nibble bytes).
// Single-pass online softmax per (token, q_head) with 1 thread per head lane.
extern "C" __global__ void __launch_bounds__(128) grim_ghost_raven_attn_kv4_devlen(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_kv4,
    const unsigned char* __restrict__ v_kv4,
    const int* __restrict__ kv_len_dev,
    float* __restrict__ out,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float attn_scale,
    const float* __restrict__ rel_q,
    const float* __restrict__ rel_proj_t,
    const float* __restrict__ sinks,
    int window,
    int d_rel,
    int rel_extent)
{
    const int hq = blockIdx.x;
    const int t = blockIdx.y;
    if (hq >= n_q_heads) return;
    const int group = n_q_heads / n_kv_heads;
    const int hkv = hq / group;
    const int kv_len = *kv_len_dev;
    const int nblk = head_dim / 32;
    const size_t kv_row_bytes = (size_t)n_kv_heads * (size_t)nblk * 20;
    const size_t kv_head_off = (size_t)hkv * (size_t)nblk * 20;
    const float* q_ptr = q + ((size_t)t * n_q_heads + hq) * head_dim;
    float* o_ptr = out + ((size_t)t * n_q_heads + hq) * head_dim;
    const float* rel_row = (rel_q != nullptr && rel_proj_t != nullptr && d_rel > 0 && rel_extent > 0)
        ? (rel_q + ((size_t)t * n_q_heads + hq) * d_rel)
        : nullptr;

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        o_ptr[d] = 0.0f;
    }
    if (kv_len <= 0) return;

    __shared__ float s_score;
    __shared__ float s_m;
    __shared__ float s_l;
    __shared__ float s_alpha;
    if (threadIdx.x == 0) {
        s_m = -1e30f;
        s_l = 0.0f;
    }
    __syncthreads();

    const int abs_i = kv_len - (int)gridDim.y + t;
    const int max_pos = abs_i + 1;
    const int min_pos = (window > 0 && max_pos > window) ? (max_pos - window) : 0;
    for (int pos = min_pos; pos < max_pos; ++pos) {
        const unsigned char* k_head = k_kv4 + (size_t)pos * kv_row_bytes + kv_head_off;
        const unsigned char* v_head = v_kv4 + (size_t)pos * kv_row_bytes + kv_head_off;
        float dot = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            const int blk = d >> 5;
            const int in_b = d & 31;
            const unsigned char* kb = k_head + blk * 20;
            const float ks = *(const float*)kb;
            const unsigned char byte = kb[4 + (in_b >> 1)];
            const int qn = (in_b & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
            const float kv = (float)(qn - 8) * ks;
            dot = fmaf(q_ptr[d], kv, dot);
        }
        // Warp + block reduction (up to 4 warps).
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor(dot, off);
        }
        __shared__ float warp_sums[4];
        if ((threadIdx.x & 31) == 0) {
            warp_sums[threadIdx.x >> 5] = dot;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float total = 0.0f;
            const int nw = (blockDim.x + 31) >> 5;
            for (int w = 0; w < nw; ++w) total += warp_sums[w];
            float sc = total * attn_scale;
            const int dist = abs_i - pos;
            if (rel_row != nullptr && dist >= 0 && dist < rel_extent) {
                const float* p_row = rel_proj_t + (size_t)dist * d_rel;
                float rdot = 0.0f;
                for (int r = 0; r < d_rel; ++r) rdot = fmaf(rel_row[r], p_row[r], rdot);
                sc += rdot;
            }
            const float m_new = sc > s_m ? sc : s_m;
            const float alpha = (s_m > -1e20f) ? __expf(s_m - m_new) : 0.0f;
            const float p = __expf(sc - m_new);
            s_m = m_new;
            s_alpha = alpha;
            s_score = p;
            s_l = s_l * alpha + p;
        }
        __syncthreads();
        const float alpha = s_alpha;
        const float p = s_score;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            const int blk = d >> 5;
            const int in_b = d & 31;
            const unsigned char* vb = v_head + blk * 20;
            const float vs = *(const float*)vb;
            const unsigned char byte = vb[4 + (in_b >> 1)];
            const int qn = (in_b & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
            const float vv = (float)(qn - 8) * vs;
            o_ptr[d] = fmaf(p, vv, o_ptr[d] * alpha);
        }
        __syncthreads();
    }
    float scale_o = 0.0f;
    if (sinks != nullptr) {
        const float sink_l = sinks[(size_t)t * n_q_heads + hq];
        const float m_fin = s_m > sink_l ? s_m : sink_l;
        const float alpha_s = (s_m > -1e20f) ? __expf(s_m - m_fin) : 0.0f;
        const float denom = s_l * alpha_s + __expf(sink_l - m_fin);
        scale_o = (denom > 0.0f) ? (alpha_s / denom) : 0.0f;
    } else {
        scale_o = s_l > 0.0f ? (1.0f / s_l) : 0.0f;
    }
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        o_ptr[d] *= scale_o;
    }
}

// Register-accumulated 1-wave (32-lane) KV4 attention for `head_dim == 128`, `d_rel <= 32`.
// Each lane holds `q_reg[4]` and `o_acc[4]` in registers (`d = b*32 + lane`), eliminating
// per-token HBM `o_ptr` RMW and all 3 `__syncthreads()` per KV position.
extern "C" __global__ void __launch_bounds__(32) grim_ghost_raven_attn_kv4_devlen_wave(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_kv4,
    const unsigned char* __restrict__ v_kv4,
    const int* __restrict__ kv_len_dev,
    float* __restrict__ out,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float attn_scale,
    const float* __restrict__ rel_q,
    const float* __restrict__ rel_proj_t,
    const float* __restrict__ sinks,
    int window,
    int d_rel,
    int rel_extent)
{
    const int hq = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    if (hq >= n_q_heads) return;

    const int group = n_q_heads / n_kv_heads;
    const int hkv = hq / group;
    const int kv_len = *kv_len_dev;
    const size_t kv_row_bytes = (size_t)n_kv_heads * 80u;
    const size_t kv_head_off = (size_t)hkv * 80u;
    const float* q_ptr = q + ((size_t)t * n_q_heads + hq) * 128u;
    float* o_ptr = out + ((size_t)t * n_q_heads + hq) * 128u;

    if (kv_len <= 0) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) o_ptr[b * 32 + lane] = 0.0f;
        return;
    }

    float q_reg[4];
    float o_acc[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        q_reg[b] = q_ptr[b * 32 + lane];
        o_acc[b] = 0.0f;
    }

    const int has_rel = (rel_q != nullptr && rel_proj_t != nullptr && d_rel > 0 && rel_extent > 0);
    const float rel_reg = (has_rel && lane < d_rel)
        ? rel_q[((size_t)t * n_q_heads + hq) * (size_t)d_rel + lane]
        : 0.0f;

    float m = -1e30f;
    float l = 0.0f;
    const int abs_i = kv_len - (int)gridDim.y + t;
    const int max_pos = abs_i + 1;
    const int min_pos = (window > 0 && max_pos > window) ? (max_pos - window) : 0;

    for (int pos = min_pos; pos < max_pos; ++pos) {
        const unsigned char* k_head = k_kv4 + (size_t)pos * kv_row_bytes + kv_head_off;
        const unsigned char* v_head = v_kv4 + (size_t)pos * kv_row_bytes + kv_head_off;
        float dot = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const unsigned char* kb = k_head + b * 20;
            const float ks = *(const float*)kb;
            const unsigned char byte = kb[4 + (lane >> 1)];
            const int qn = (lane & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
            dot = fmaf(q_reg[b], (float)(qn - 8) * ks, dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor(dot, off);
        }
        float sc = dot * attn_scale;
        const int dist = abs_i - pos;
        if (has_rel && dist >= 0 && dist < rel_extent) {
            float rdot = (lane < d_rel)
                ? (rel_reg * rel_proj_t[(size_t)dist * (size_t)d_rel + lane])
                : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                rdot += __shfl_xor(rdot, off);
            }
            sc += rdot;
        }
        const float m_new = (sc > m) ? sc : m;
        const float alpha = (m > -1e20f) ? __expf(m - m_new) : 0.0f;
        const float p = __expf(sc - m_new);
        m = m_new;
        l = l * alpha + p;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const unsigned char* vb = v_head + b * 20;
            const float vs = *(const float*)vb;
            const unsigned char byte = vb[4 + (lane >> 1)];
            const int qn = (lane & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
            o_acc[b] = fmaf(p, (float)(qn - 8) * vs, o_acc[b] * alpha);
        }
    }

    float scale_o = 0.0f;
    if (sinks != nullptr) {
        const float sink_l = sinks[(size_t)t * n_q_heads + hq];
        const float m_fin = (m > sink_l) ? m : sink_l;
        const float alpha_s = (m > -1e20f) ? __expf(m - m_fin) : 0.0f;
        const float denom = l * alpha_s + __expf(sink_l - m_fin);
        scale_o = (denom > 0.0f) ? (alpha_s / denom) : 0.0f;
    } else {
        scale_o = (l > 0.0f) ? (1.0f / l) : 0.0f;
    }
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        o_ptr[b * 32 + lane] = o_acc[b] * scale_o;
    }
}

extern "C" __global__ void __launch_bounds__(256) grim_ghost_raven_neutrino_rot_t(
    const float* __restrict__ src,
    const float* __restrict__ rot_sign,
    const float* __restrict__ rot_q,
    float* __restrict__ dst,
    int cols,
    int q_dim,
    int repeat_k)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int h_dim = cols / q_dim;
    __shared__ float s_buf[4096];
    const float* x_row = src + (size_t)row * cols;
    for (int i = tid; i < cols; i += blockDim.x) {
        s_buf[i] = x_row[i] * rot_sign[i];
    }
    __syncthreads();

    const float inv_sqrt_h = rsqrtf((float)h_dim);
    for (int b = 0; b < q_dim; ++b) {
        float* blk = s_buf + b * h_dim;
        for (int step = 1; step < h_dim; step <<= 1) {
            for (int p = tid; p < (h_dim >> 1); p += blockDim.x) {
                const int pair = p / step;
                const int off = p % step;
                const int i0 = pair * (step << 1) + off;
                const int i1 = i0 + step;
                const float a = blk[i0];
                const float bv = blk[i1];
                blk[i0] = a + bv;
                blk[i1] = a - bv;
            }
            __syncthreads();
        }
        for (int i = tid; i < h_dim; i += blockDim.x) {
            blk[i] *= inv_sqrt_h;
        }
        __syncthreads();
    }

    for (int j = tid; j < h_dim; j += blockDim.x) {
        float v[16];
        for (int c = 0; c < q_dim; ++c) {
            v[c] = s_buf[c * h_dim + j];
        }
        for (int r = 0; r < q_dim; ++r) {
            float acc = 0.0f;
            const float* qr = rot_q + r * q_dim;
            for (int c = 0; c < q_dim; ++c) {
                acc = fmaf(qr[c], v[c], acc);
            }
            for (int rep = 0; rep < repeat_k; ++rep) {
                dst[((size_t)row * repeat_k + rep) * cols + r * h_dim + j] = acc;
            }
        }
    }
}

// GhostRaven NF3/NF4/NF5 bit-sliced GEMV (wave32-native).
//
// Each wave32 owns one 32-row block `rb`: `lane = threadIdx.x & 31` owns
// output row `rb * 32 + lane`. Zero cross-lane shuffle reduction needed.
// Block layout in `w_nf` (I32): `[16 f16-pair scale words][group_size * bits code words]`
// where codes are interleaved across the 32 rows (fully coalesced wave32 loads).
// `grid.x = ceil(n_row_blocks / 8)` (8 waves = 256 threads per CTA), `grid.y = seq`.
extern "C" __global__ void __launch_bounds__(256) grim_ghost_raven_nf_gemv_f32(
    const unsigned int* __restrict__ w_nf,
    const unsigned int* __restrict__ nf_table,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    int bits,
    int group_size)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rb = blockIdx.x * 8 + warp;
    const int out_row = rb * 32 + lane;
    const int seq_idx = blockIdx.y;

    // Decode the active NF3/NF4/NF5 codebook (8/16/32 centroids) into LDS once per CTA.
    __shared__ float s_cent[32];
    if (tid < 32) {
        int base = 0;
        int fidx = 1344;
        if (bits == 4) {
            base = 64;
            fidx = 1345;
        } else if (bits == 5) {
            base = 320;
            fidx = 1346;
        }
        const int n_codes = 1 << bits;
        if (tid < n_codes) {
            const signed char q = (signed char)(nf_table[base + tid] & 0xFFu);
            const float factor = __int_as_float((int)nf_table[fidx]);
            s_cent[tid] = (float)q * factor;
        } else {
            s_cent[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int n_groups = cols / group_size;
    const int groups_of_32 = group_size >> 5;
    const int words_per_block = 16 + group_size * bits;
    const float* x_row = x + (size_t)seq_idx * cols;
    const bool valid_row = out_row < rows;

    // Cache the active group's x slice in LDS across all 8 waves (zero repeated global reads).
    __shared__ float s_x[256];
    float acc = 0.0f;

    for (int gb = 0; gb < n_groups; ++gb) {
        const int col_base = gb * group_size;
        for (int i = tid; i < group_size; i += 256) {
            s_x[i] = x_row[col_base + i];
        }
        __syncthreads();

        if (valid_row) {
            const size_t block_idx = (size_t)rb * n_groups + gb;
            const unsigned int* blk = w_nf + block_idx * words_per_block;

            // 16 u32 words hold 32 f16 row scales (2 per word, low then high).
            const unsigned int sc_word = blk[lane >> 1];
            const unsigned short sc_h = (lane & 1)
                ? (unsigned short)(sc_word >> 16)
                : (unsigned short)(sc_word & 0xFFFFu);
            const float sc = __half2float(__ushort_as_half(sc_h));

            const unsigned int* codes = blk + 16;
            float blk_acc = 0.0f;

            if (bits == 4) {
                for (int g32 = 0; g32 < groups_of_32; ++g32) {
                    const float* xg = s_x + (g32 << 5);
                    const unsigned int* cg = codes + g32 * 128 + lane;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const unsigned int word = cg[w * 32];
                        const float* xw = xg + w * 8;
                        blk_acc = fmaf(s_cent[(word      ) & 15u], xw[0], blk_acc);
                        blk_acc = fmaf(s_cent[(word >>  4) & 15u], xw[1], blk_acc);
                        blk_acc = fmaf(s_cent[(word >>  8) & 15u], xw[2], blk_acc);
                        blk_acc = fmaf(s_cent[(word >> 12) & 15u], xw[3], blk_acc);
                        blk_acc = fmaf(s_cent[(word >> 16) & 15u], xw[4], blk_acc);
                        blk_acc = fmaf(s_cent[(word >> 20) & 15u], xw[5], blk_acc);
                        blk_acc = fmaf(s_cent[(word >> 24) & 15u], xw[6], blk_acc);
                        blk_acc = fmaf(s_cent[(word >> 28) & 15u], xw[7], blk_acc);
                    }
                }
            } else if (bits == 5) {
                for (int g32 = 0; g32 < groups_of_32; ++g32) {
                    const float* xg = s_x + (g32 << 5);
                    const unsigned int* cg = codes + g32 * 160 + lane;
                    const unsigned int w0 = cg[0];
                    const unsigned int w1 = cg[32];
                    const unsigned int w2 = cg[64];
                    const unsigned int w3 = cg[96];
                    const unsigned int w4 = cg[128];
                    // Words 0..4 hold 32 × 5-bit codes = 160 bits, zero while-loop.
                    unsigned long long b0 = (unsigned long long)w0 | ((unsigned long long)w1 << 32);
                    unsigned long long b1 = (unsigned long long)w1 | ((unsigned long long)w2 << 32);
                    unsigned long long b2 = (unsigned long long)w2 | ((unsigned long long)w3 << 32);
                    unsigned long long b3 = (unsigned long long)w3 | ((unsigned long long)w4 << 32);
                    unsigned int b4 = w4;
                    #pragma unroll
                    for (int c = 0; c < 32; ++c) {
                        const int bit_off = c * 5;
                        const unsigned int code = (bit_off < 32)
                            ? (unsigned int)((b0 >> bit_off) & 31u)
                            : (bit_off < 64)
                                ? (unsigned int)((b1 >> (bit_off - 32)) & 31u)
                                : (bit_off < 96)
                                    ? (unsigned int)((b2 >> (bit_off - 64)) & 31u)
                                    : (bit_off < 128)
                                        ? (unsigned int)((b3 >> (bit_off - 96)) & 31u)
                                        : ((b4 >> (bit_off - 128)) & 31u);
                        blk_acc = fmaf(s_cent[code], xg[c], blk_acc);
                    }
                }
            } else {
                const unsigned int mask = (1u << bits) - 1u;
                for (int g32 = 0; g32 < groups_of_32; ++g32) {
                    const float* xg = s_x + (g32 << 5);
                    unsigned long long bit_acc = 0ull;
                    int bit_cnt = 0;
                    int w_pos = 0;
                    const int c_off = g32 * bits * 32 + lane;
                    for (int c = 0; c < 32; ++c) {
                        while (bit_cnt < bits && w_pos < bits) {
                            const unsigned int w = codes[c_off + w_pos * 32];
                            bit_acc |= ((unsigned long long)w) << bit_cnt;
                            bit_cnt += 32;
                            w_pos += 1;
                        }
                        const unsigned int code = (unsigned int)(bit_acc & mask);
                        bit_acc >>= bits;
                        bit_cnt -= bits;
                        blk_acc = fmaf(s_cent[code], xg[c], blk_acc);
                    }
                }
            }
            acc = fmaf(blk_acc, sc, acc);
        }
        __syncthreads();
    }

    if (valid_row) {
        y[(size_t)seq_idx * rows + out_row] = acc;
    }
}

// On-device Neutrino-2 `R^T x` rotation + symmetric per-64 int8 quantization.
// Outputs `dst_i8 [n_rows, cols]` (signed char) and `dst_sc [n_rows, cols / 64]` (float).
extern "C" __global__ void __launch_bounds__(256) grim_ghost_raven_neutrino_rot_t_i8(
    const float* __restrict__ src,
    const float* __restrict__ rot_sign,
    const float* __restrict__ rot_q,
    signed char* __restrict__ dst_i8,
    float* __restrict__ dst_sc,
    int cols,
    int q_dim)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int h_dim = cols / q_dim;
    __shared__ float s_buf[4096];
    const float* x_row = src + (size_t)row * cols;
    for (int i = tid; i < cols; i += blockDim.x) {
        s_buf[i] = x_row[i] * rot_sign[i];
    }
    __syncthreads();

    const float inv_sqrt_h = rsqrtf((float)h_dim);
    for (int b = 0; b < q_dim; ++b) {
        float* blk = s_buf + b * h_dim;
        for (int step = 1; step < h_dim; step <<= 1) {
            for (int p = tid; p < (h_dim >> 1); p += blockDim.x) {
                const int pair = p / step;
                const int off = p % step;
                const int i0 = pair * (step << 1) + off;
                const int i1 = i0 + step;
                const float a = blk[i0];
                const float bv = blk[i1];
                blk[i0] = a + bv;
                blk[i1] = a - bv;
            }
            __syncthreads();
        }
        for (int i = tid; i < h_dim; i += blockDim.x) {
            blk[i] *= inv_sqrt_h;
        }
        __syncthreads();
    }

    // Apply Q into a second pass via s_out (reusing s_buf is unsafe while reading across q_dim).
    __shared__ float s_out[4096];
    for (int j = tid; j < h_dim; j += blockDim.x) {
        float v[16];
        for (int c = 0; c < q_dim; ++c) {
            v[c] = s_buf[c * h_dim + j];
        }
        for (int r = 0; r < q_dim; ++r) {
            float acc = 0.0f;
            const float* qr = rot_q + r * q_dim;
            for (int c = 0; c < q_dim; ++c) {
                acc = fmaf(qr[c], v[c], acc);
            }
            s_out[r * h_dim + j] = acc;
        }
    }
    __syncthreads();

    // Symmetric per-64 int8 quantization (one warp per 2 blocks or 1 thread per 64-elem block).
    const int n_blk = cols >> 6;
    signed char* d_i8 = dst_i8 + (size_t)row * cols;
    float* d_sc = dst_sc + (size_t)row * n_blk;
    for (int blk = tid; blk < n_blk; blk += blockDim.x) {
        const float* src64 = s_out + (blk << 6);
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            float av = fabsf(src64[i]);
            if (av > amax) amax = av;
        }
        const float sc = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        d_sc[blk] = sc;
        signed char* dst64 = d_i8 + (blk << 6);
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            int q = __float2int_rn(src64[i] * inv);
            q = max(-127, min(127, q));
            dst64[i] = (signed char)q;
        }
    }
}

// GhostRaven NF3/NF4/NF5 bit-sliced GEMV with int8 activations and `grim_sdot4`.
//
// Each wave32 owns one 32-row block `rb`: `lane = threadIdx.x & 31` owns output row `rb * 32 + lane`.
// `x_i8` is quantized per 64 elements with scale `x_sc [seq, cols / 64]`.
// `grid.x = ceil(n_row_blocks / 8)`, `grid.y = seq`.
extern "C" __global__ void __launch_bounds__(256) grim_ghost_raven_nf_gemv_i8_dot4(
    const unsigned int* __restrict__ w_nf,
    const unsigned int* __restrict__ nf_table,
    const signed char* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    float* __restrict__ y,
    int rows,
    int cols,
    int bits,
    int group_size)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rb = blockIdx.x * 8 + warp;
    const int out_row = rb * 32 + lane;
    const int seq_idx = blockIdx.y;

    __shared__ signed char s_cent_i8[32];
    __shared__ float s_nf_factor;
    if (tid < 32) {
        int base = 0;
        int fidx = 1344;
        if (bits == 4) {
            base = 64;
            fidx = 1345;
        } else if (bits == 5) {
            base = 320;
            fidx = 1346;
        }
        const int n_codes = 1 << bits;
        s_cent_i8[tid] = (tid < n_codes) ? (signed char)(nf_table[base + tid] & 0xFFu) : (signed char)0;
        if (tid == 0) s_nf_factor = __int_as_float((int)nf_table[fidx]);
    }
    __syncthreads();

    const int n_groups = cols / group_size;
    const int n_xblk = cols >> 6;
    const int sub64_per_group = group_size >> 6; // 1 for gs=64, 2 for gs=128
    const int words_per_block = 16 + group_size * bits;
    const int* x4_row = (const int*)(x_i8 + (size_t)seq_idx * cols);
    const float* xsc_row = x_sc + (size_t)seq_idx * n_xblk;
    const bool valid_row = out_row < rows;
    const float nf_factor = s_nf_factor;

    __shared__ int s_x4[64]; // max group_size = 256 -> 64 int32 words
    __shared__ float s_xsc[4];
    float acc = 0.0f;

    auto pack4 = [&](unsigned int c0, unsigned int c1, unsigned int c2, unsigned int c3) -> int {
        unsigned int b0 = (unsigned int)(unsigned char)s_cent_i8[c0];
        unsigned int b1 = (unsigned int)(unsigned char)s_cent_i8[c1];
        unsigned int b2 = (unsigned int)(unsigned char)s_cent_i8[c2];
        unsigned int b3 = (unsigned int)(unsigned char)s_cent_i8[c3];
        return (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    };

    for (int gb = 0; gb < n_groups; ++gb) {
        const int col4_base = (gb * group_size) >> 2;
        const int n_x4 = group_size >> 2;
        for (int i = tid; i < n_x4; i += 256) {
            s_x4[i] = x4_row[col4_base + i];
        }
        const int sc_base = gb * sub64_per_group;
        if (tid < sub64_per_group) {
            s_xsc[tid] = xsc_row[sc_base + tid];
        }
        __syncthreads();

        if (valid_row) {
            const size_t block_idx = (size_t)rb * n_groups + gb;
            const unsigned int* blk = w_nf + block_idx * words_per_block;

            const unsigned int sc_word = blk[lane >> 1];
            const unsigned short sc_h = (lane & 1)
                ? (unsigned short)(sc_word >> 16)
                : (unsigned short)(sc_word & 0xFFFFu);
            const float sc = __half2float(__ushort_as_half(sc_h)) * nf_factor;

            const unsigned int* codes = blk + 16;
            float blk_acc = 0.0f;

            for (int sb = 0; sb < sub64_per_group; ++sb) {
                int sumi = 0;
                const int* x4_sb = s_x4 + (sb << 4);
                const int g32_base = sb << 1;

                if (bits == 4) {
                    #pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const unsigned int* cg = codes + (g32_base + g) * 128 + lane;
                        const int* xg = x4_sb + (g << 3);
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const unsigned int word = cg[w * 32];
                            int w0 = pack4((word      ) & 15u, (word >>  4) & 15u, (word >>  8) & 15u, (word >> 12) & 15u);
                            int w1 = pack4((word >> 16) & 15u, (word >> 20) & 15u, (word >> 24) & 15u, (word >> 28) & 15u);
                            sumi = grim_sdot4(w0, xg[w * 2 + 0], sumi);
                            sumi = grim_sdot4(w1, xg[w * 2 + 1], sumi);
                        }
                    }
                } else if (bits == 5) {
                    #pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const unsigned int* cg = codes + (g32_base + g) * 160 + lane;
                        const int* xg = x4_sb + (g << 3);
                        const unsigned int w0 = cg[0];
                        const unsigned int w1 = cg[32];
                        const unsigned int w2 = cg[64];
                        const unsigned int w3 = cg[96];
                        const unsigned int w4 = cg[128];
                        unsigned long long b0 = (unsigned long long)w0 | ((unsigned long long)w1 << 32);
                        unsigned long long b1 = (unsigned long long)w1 | ((unsigned long long)w2 << 32);
                        unsigned long long b2 = (unsigned long long)w2 | ((unsigned long long)w3 << 32);
                        unsigned long long b3 = (unsigned long long)w3 | ((unsigned long long)w4 << 32);
                        #pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            int c_idx = q * 4;
                            unsigned int cc[4];
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                int bo = (c_idx + k) * 5;
                                cc[k] = (bo < 32) ? (unsigned int)((b0 >> bo) & 31u)
                                      : (bo < 64) ? (unsigned int)((b1 >> (bo - 32)) & 31u)
                                      : (bo < 96) ? (unsigned int)((b2 >> (bo - 64)) & 31u)
                                      : (bo < 128) ? (unsigned int)((b3 >> (bo - 96)) & 31u)
                                      : ((w4 >> (bo - 128)) & 31u);
                            }
                            sumi = grim_sdot4(pack4(cc[0], cc[1], cc[2], cc[3]), xg[q], sumi);
                        }
                    }
                } else {
                    const unsigned int mask = (1u << bits) - 1u;
                    for (int g = 0; g < 2; ++g) {
                        const int* xg = x4_sb + (g << 3);
                        unsigned long long bit_acc = 0ull;
                        int bit_cnt = 0;
                        int w_pos = 0;
                        const int c_off = (g32_base + g) * bits * 32 + lane;
                        for (int q = 0; q < 8; ++q) {
                            unsigned int cc[4];
                            for (int k = 0; k < 4; ++k) {
                                while (bit_cnt < bits && w_pos < bits) {
                                    const unsigned int w = codes[c_off + w_pos * 32];
                                    bit_acc |= ((unsigned long long)w) << bit_cnt;
                                    bit_cnt += 32;
                                    w_pos += 1;
                                }
                                cc[k] = (unsigned int)(bit_acc & mask);
                                bit_acc >>= bits;
                                bit_cnt -= bits;
                            }
                            sumi = grim_sdot4(pack4(cc[0], cc[1], cc[2], cc[3]), xg[q], sumi);
                        }
                    }
                }
                blk_acc = fmaf((float)sumi, s_xsc[sb], blk_acc);
            }
            acc = fmaf(blk_acc, sc, acc);
        }
        __syncthreads();
    }

    if (valid_row) {
        y[(size_t)seq_idx * rows + out_row] = acc;
    }
}

// GhostRaven KV4 symmetric quantize+append (20 B per 32 elements:
// 4-byte f32 scale + 16 packed nibble bytes, q in [0, 15] -> (q - 8) * scale).
extern "C" __global__ void __launch_bounds__(128) grim_ghost_raven_kv4_append_devlen(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst_kv4,
    const int* __restrict__ write_off_dev,
    int seq,
    int n_kv_heads,
    int head_dim)
{
    const int nblk = head_dim / 32;
    const int total_blks = seq * n_kv_heads * nblk;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_blks) return;

    const int write_off = *write_off_dev;
    const int t = idx / (n_kv_heads * nblk);
    const int rem = idx - t * (n_kv_heads * nblk);
    const int h = rem / nblk;
    const int blk = rem - h * nblk;

    const float* s_ptr = src + ((size_t)t * n_kv_heads + h) * head_dim + blk * 32;
    unsigned char* d_ptr = dst_kv4 + ((size_t)(write_off + t) * n_kv_heads + h) * nblk * 20 + blk * 20;

    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float av = fabsf(s_ptr[i]);
        if (av > amax) amax = av;
    }
    const float scale = amax > 0.0f ? (amax / 7.0f) : 0.0f;
    const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
    *(float*)d_ptr = scale;
    for (int p = 0; p < 16; ++p) {
        int q0 = (int)lrintf(s_ptr[p * 2] * inv) + 8;
        int q1 = (int)lrintf(s_ptr[p * 2 + 1] * inv) + 8;
        if (q0 < 0) q0 = 0; if (q0 > 15) q0 = 15;
        if (q1 < 0) q1 = 0; if (q1 > 15) q1 = 15;
        d_ptr[4 + p] = (unsigned char)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    }
}






// ── Qwen4 MoE expert-run kernels (GRIM_MOE_EXPERT_RUN=1) ──────────────────────
//
// The grouped per-slot kernels in dot_gemv.rs launch one block per routed slot,
// so a verify window with M=2..3 (16..24 slots, 8 slots per token) decodes the
// same expert weight panel once for every token that routed to it. Router logits
// of adjacent drafted tokens overlap heavily (measured 13-34% duplicate slots
// on the real Qwen4 checkpoint), so this wastes HBM bandwidth.
//
// An expert-run kernel elects the FIRST slot carrying an expert as the leader of
// its run. The leader decodes ONE weight panel per chunk of up to 2 member slots
// and applies it to every member of that chunk in slot order, using the exact
// per-slot Q8_1 activation row and writing that member's own C row. Runs longer
// than 2 members continue in subsequent chunks (the 2-row register budget,
// chosen by measurement over R=4 / LDS-staged / 4-warp variants).
//
// Every per-member arithmetic expression, operand order, lane-to-superblock
// mapping and __shfl_xor reduction tree is copied verbatim from the grouped
// kernel, so each member's dot is BITWISE equal to its grouped-kernel dot.
// No epsilon, no approximation, no silent fallback: unsupported formats are
// rejected by the launcher.

__device__ __forceinline__ bool grim_ghost_raven_run_is_leader(
    const unsigned int* __restrict__ router_experts, int row)
{
    const int exp = (int)router_experts[row];
    for (int s = 0; s < row; ++s) {
        if ((int)router_experts[s] == exp) return false;
    }
    return true;
}

__device__ __forceinline__ int grim_ghost_raven_run_next_chunk(
    const unsigned int* __restrict__ router_experts,
    int total_slots, int exp, int cursor, int members[4], int& nm)
{
    nm = 0;
    int next = total_slots;
    for (int s = cursor; s < total_slots; ++s) {
        if ((int)router_experts[s] != exp) continue;
        if (nm < 2) members[nm++] = s;
        else { next = s; break; }
    }
    return next;
}

__device__ __forceinline__ long long grim_ghost_raven_run_a_idx(int slot, int shared_a) {
    return (shared_a > 1) ? ((long long)slot / (long long)shared_a)
                          : (shared_a ? 0LL : (long long)slot);
}

// fmt 0 = IQ3_S (110 B / 256 weights), matching grim_dot4_iq3s_q81_moe_grouped.
extern "C" __global__ void __launch_bounds__(32) grim_ghost_raven_iq3s_q81_moe_expert_run(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int total_slots, int N, int K, int shared_a)
{
    __shared__ uint32_t s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 32) {
        s_grid[i] = IQ3S_GRID[i];
    }
    __syncthreads();

    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= total_slots || col_base >= N) return;

    const int exp = (int)router_experts[row];
    if (!grim_ghost_raven_run_is_leader(router_experts, row)) return;
    const unsigned char* B_iq3s = (const unsigned char*)B_ptrs[exp];

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_bytes = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const unsigned char* b0 = B_iq3s + (long long)col_base * col_stride;

    int cursor = row;
    while (cursor < total_slots) {
        int members[4];
        int nm = 0;
        cursor = grim_ghost_raven_run_next_chunk(router_experts, total_slots, exp, cursor, members, nm);
        const unsigned char* a_rows[2];
        for (int r = 0; r < nm; ++r) {
            a_rows[r] = A_q81 + grim_ghost_raven_run_a_idx(members[r], shared_a) * a_row_bytes;
        }
        float facc[2][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}
        };

        for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
            const int sb = sb_base + slot;
            const bool sb_valid = (sb < n_sb);
            float db_col[4];
            uint2 q_col[4];
            uint32_t signs_col[4];
            uint8_t qh_col[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (sb_valid && j < active_cols) {
                    const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                    const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                    const unsigned char* scales = b_sb + 106;
                    const uint8_t sc = scales[sub / 2];
                    const int sc_val = (sub & 1) ? (sc >> 4) : (sc & 0x0Fu);
                    db_col[j] = d * (1.0f + 2.0f * (float)sc_val);
                    const unsigned char* qs = b_sb + 2;
                    q_col[j] = ((const uint2*)(qs + sub * 8))[0];
                    const unsigned char* qh = b_sb + 66;
                    qh_col[j] = qh[sub];
                    const unsigned char* signs = b_sb + 74;
                    signs_col[j] = ((const uint32_t*)(signs + sub * 4))[0];
                } else {
                    db_col[j] = 0.0f;
                    q_col[j] = make_uint2(0u, 0u);
                    qh_col[j] = 0;
                    signs_col[j] = 0u;
                }
            }

            for (int r = 0; r < nm; ++r) {
                float d_a = 0.0f;
                int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (sb_valid) {
                    const unsigned char* a_blk = a_rows[r] + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                    d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                    __builtin_memcpy(a4, a_blk + 4, 32);
                }
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j >= active_cols) break;
                    const uint8_t* q_sub = (const uint8_t*)&q_col[j];
                    const uint32_t signs32 = signs_col[j];
                    const uint32_t qh = qh_col[j];
                    int sumi = 0;
                    #pragma unroll
                    for (int l = 0; l < 4; l++) {
                        const uint32_t idx0 = (uint32_t)q_sub[2 * l + 0] | (((qh >> (2 * l)) & 1u) << 8);
                        const uint32_t idx1 = (uint32_t)q_sub[2 * l + 1] | (((qh >> (2 * l + 1)) & 1u) << 8);
                        const uint32_t g0 = s_grid[idx0];
                        const uint32_t g1 = s_grid[idx1];
                        const uint32_t s = (signs32 >> (8 * l)) & 0xFFu;
                        const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                        const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                        sumi = grim_sdot4(a4[2 * l + 0], grid_l, sumi);
                        sumi = grim_sdot4(a4[2 * l + 1], grid_h, sumi);
                    }
                    facc[r][j] += db_col[j] * d_a * (float)sumi;
                }
            }
        }

        for (int r = 0; r < nm; ++r) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    facc[r][j] += __shfl_xor(facc[r][j], off);
            }
            if (lane == 0) {
                for (int j = 0; j < active_cols; j++)
                    C[(long long)members[r] * N + col_base + j] = facc[r][j];
            }
        }
    }
}

// Fused gate+up IQ3_S expert-run, matching grim_dot4_iq3s_q81_moe_gate_up.
// `top_k` is the number of top-k slots per token (A rows are slot / top_k).
extern "C" __global__ void __launch_bounds__(32) grim_ghost_raven_iq3s_q81_moe_gate_up_expert_run(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_gate_ptrs,
    const unsigned long long* __restrict__ B_up_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C_gate,
    float* __restrict__ C_up,
    int total_slots, int N, int K, int top_k)
{
    __shared__ uint32_t s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 32) {
        s_grid[i] = IQ3S_GRID[i];
    }
    __syncthreads();

    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= total_slots || col_base >= N) return;

    const int exp = (int)router_experts[row];
    if (!grim_ghost_raven_run_is_leader(router_experts, row)) return;
    const unsigned char* Bg = (const unsigned char*)B_gate_ptrs[exp];
    const unsigned char* Bu = (const unsigned char*)B_up_ptrs[exp];

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_bytes = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 110;
    const unsigned char* bg0 = Bg + (long long)col_base * col_stride;
    const unsigned char* bu0 = Bu + (long long)col_base * col_stride;

    int cursor = row;
    while (cursor < total_slots) {
        int members[4];
        int nm = 0;
        cursor = grim_ghost_raven_run_next_chunk(router_experts, total_slots, exp, cursor, members, nm);
        const unsigned char* a_rows[2];
        for (int r = 0; r < nm; ++r) {
            a_rows[r] = A_q81 + grim_ghost_raven_run_a_idx(members[r], top_k) * a_row_bytes;
        }
        float facc_g[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}
        };
        float facc_u[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}
        };

        for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
            const int sb = sb_base + slot;
            const bool sb_valid = (sb < n_sb);
            float db_g[4], db_u[4];
            uint2 qv_g[4], qv_u[4];
            uint32_t qh_g[4], qh_u[4], signs_g[4], signs_u[4];
            #pragma unroll
            for (int which = 0; which < 2; which++) {
                const unsigned char* b0 = (which == 0) ? bg0 : bu0;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (sb_valid && j < active_cols) {
                        const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 110;
                        const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                        const unsigned char* scales = b_sb + 106;
                        const uint8_t sc = scales[sub / 2];
                        const int sc_val = (sub & 1) ? (sc >> 4) : (sc & 0x0Fu);
                        const float db = d * (1.0f + 2.0f * (float)sc_val);
                        const uint2 qv = ((const uint2*)(b_sb + 2 + sub * 8))[0];
                        const uint32_t qh = b_sb[66 + sub];
                        const uint32_t signs32 = ((const uint32_t*)(b_sb + 74 + sub * 4))[0];
                        if (which == 0) {
                            db_g[j] = db; qv_g[j] = qv; qh_g[j] = qh; signs_g[j] = signs32;
                        } else {
                            db_u[j] = db; qv_u[j] = qv; qh_u[j] = qh; signs_u[j] = signs32;
                        }
                    } else {
                        if (which == 0) {
                            db_g[j] = 0.0f; qv_g[j] = make_uint2(0u, 0u); qh_g[j] = 0u; signs_g[j] = 0u;
                        } else {
                            db_u[j] = 0.0f; qv_u[j] = make_uint2(0u, 0u); qh_u[j] = 0u; signs_u[j] = 0u;
                        }
                    }
                }
            }

            for (int r = 0; r < nm; ++r) {
                float d_a = 0.0f;
                int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (sb_valid) {
                    const unsigned char* a_blk = a_rows[r] + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                    d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                    __builtin_memcpy(a4, a_blk + 4, 32);
                }
                #pragma unroll
                for (int which = 0; which < 2; which++) {
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        if (j >= active_cols) break;
                        const uint2 qv = (which == 0) ? qv_g[j] : qv_u[j];
                        const uint32_t qh = (which == 0) ? qh_g[j] : qh_u[j];
                        const uint32_t signs32 = (which == 0) ? signs_g[j] : signs_u[j];
                        const float db = (which == 0) ? db_g[j] : db_u[j];
                        const uint8_t* q_sub = (const uint8_t*)&qv;
                        int sumi = 0;
                        #pragma unroll
                        for (int l = 0; l < 4; l++) {
                            const uint32_t idx0 = (uint32_t)q_sub[2 * l + 0] | (((qh >> (2 * l)) & 1u) << 8);
                            const uint32_t idx1 = (uint32_t)q_sub[2 * l + 1] | (((qh >> (2 * l + 1)) & 1u) << 8);
                            const uint32_t g0 = s_grid[idx0];
                            const uint32_t g1 = s_grid[idx1];
                            const uint32_t s = (signs32 >> (8 * l)) & 0xFFu;
                            const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                            const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                            sumi = grim_sdot4(a4[2 * l + 0], grid_l, sumi);
                            sumi = grim_sdot4(a4[2 * l + 1], grid_h, sumi);
                        }
                        if (which == 0) facc_g[r][j] += db * d_a * (float)sumi;
                        else            facc_u[r][j] += db * d_a * (float)sumi;
                    }
                }
            }
        }

        for (int r = 0; r < nm; ++r) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    facc_g[r][j] += __shfl_xor(facc_g[r][j], off);
                    facc_u[r][j] += __shfl_xor(facc_u[r][j], off);
                }
            }
            if (lane == 0) {
                for (int j = 0; j < active_cols; j++) {
                    C_gate[(long long)members[r] * N + col_base + j] = facc_g[r][j];
                    C_up[(long long)members[r] * N + col_base + j] = facc_u[r][j];
                }
            }
        }
    }
}

// fmt 2 = IQ3_XXS (98 B / 256 weights), matching grim_dot4_iq3xxs_q81_moe_grouped.
extern "C" __global__ void __launch_bounds__(32) grim_ghost_raven_iq3xxs_q81_moe_expert_run(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int total_slots, int N, int K, int shared_a)
{
    __shared__ uint32_t s_grid[256];
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += 32) {
        s_grid[i] = IQ3XXS_GRID[i];
    }
    __syncthreads();

    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= total_slots || col_base >= N) return;

    const int exp = (int)router_experts[row];
    if (!grim_ghost_raven_run_is_leader(router_experts, row)) return;
    const unsigned char* B_iq3xxs = (const unsigned char*)B_ptrs[exp];

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_bytes = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 98;
    const unsigned char* b0 = B_iq3xxs + (long long)col_base * col_stride;

    int cursor = row;
    while (cursor < total_slots) {
        int members[4];
        int nm = 0;
        cursor = grim_ghost_raven_run_next_chunk(router_experts, total_slots, exp, cursor, members, nm);
        const unsigned char* a_rows[2];
        for (int r = 0; r < nm; ++r) {
            a_rows[r] = A_q81 + grim_ghost_raven_run_a_idx(members[r], shared_a) * a_row_bytes;
        }
        float facc[2][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}
        };

        for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
            const int sb = sb_base + slot;
            const bool sb_valid = (sb < n_sb);
            float db_col[4];
            uint2 q_col[4];
            uint32_t aux_col[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (sb_valid && j < active_cols) {
                    const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 98;
                    const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                    const unsigned char* ss = b_sb + 66;
                    const uint32_t aux = ((const uint32_t*)ss)[sub];
                    db_col[j] = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                    aux_col[j] = aux;
                    const unsigned char* qs = b_sb + 2;
                    q_col[j] = ((const uint2*)(qs + sub * 8))[0];
                } else {
                    db_col[j] = 0.0f;
                    aux_col[j] = 0u;
                    q_col[j] = make_uint2(0u, 0u);
                }
            }

            for (int r = 0; r < nm; ++r) {
                float d_a = 0.0f;
                int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (sb_valid) {
                    const unsigned char* a_blk = a_rows[r] + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                    d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                    __builtin_memcpy(a4, a_blk + 4, 32);
                }
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j >= active_cols) break;
                    const uint8_t* q_sub = (const uint8_t*)&q_col[j];
                    const uint32_t aux = aux_col[j];
                    int sumi = 0;
                    #pragma unroll
                    for (int l = 0; l < 4; l++) {
                        const uint32_t g0 = s_grid[q_sub[2 * l + 0]];
                        const uint32_t g1 = s_grid[q_sub[2 * l + 1]];
                        const uint32_t s = grim_unpack_ksigns((uint8_t)(aux >> (7 * l))) & 0xFFu;
                        const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                        const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                        sumi = grim_sdot4(a4[2 * l + 0], grid_l, sumi);
                        sumi = grim_sdot4(a4[2 * l + 1], grid_h, sumi);
                    }
                    facc[r][j] += db_col[j] * d_a * (float)sumi;
                }
            }
        }

        for (int r = 0; r < nm; ++r) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    facc[r][j] += __shfl_xor(facc[r][j], off);
            }
            if (lane == 0) {
                for (int j = 0; j < active_cols; j++)
                    C[(long long)members[r] * N + col_base + j] = facc[r][j];
            }
        }
    }
}

// fmt 3 = IQ2_S (82 B / 256 weights), matching grim_dot4_iq2s_q81_moe_grouped.
extern "C" __global__ void __launch_bounds__(32) grim_ghost_raven_iq2s_q81_moe_expert_run(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int total_slots, int N, int K, int shared_a)
{
    __shared__ unsigned long long s_grid[1024];
    const int lane = threadIdx.x;
    for (int i = lane; i < 1024; i += 32) {
        s_grid[i] = IQ2S_GRID[i];
    }
    __syncthreads();

    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= total_slots || col_base >= N) return;

    const int exp = (int)router_experts[row];
    if (!grim_ghost_raven_run_is_leader(router_experts, row)) return;
    const unsigned char* B_iq2s = (const unsigned char*)B_ptrs[exp];

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_bytes = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 82;
    const unsigned char* b0 = B_iq2s + (long long)col_base * col_stride;

    int cursor = row;
    while (cursor < total_slots) {
        int members[4];
        int nm = 0;
        cursor = grim_ghost_raven_run_next_chunk(router_experts, total_slots, exp, cursor, members, nm);
        const unsigned char* a_rows[2];
        for (int r = 0; r < nm; ++r) {
            a_rows[r] = A_q81 + grim_ghost_raven_run_a_idx(members[r], shared_a) * a_row_bytes;
        }
        float facc[2][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}
        };

        for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
            const int sb = sb_base + slot;
            const bool sb_valid = (sb < n_sb);
            float db0_col[4], db1_col[4];
            uint32_t qs_col[4];
            uint32_t signs_col[4];
            uint32_t qh_col[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (sb_valid && j < active_cols) {
                    const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 82;
                    const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                    const unsigned char* scales = b_sb + 74;
                    const uint8_t sc = scales[sub];
                    db0_col[j] = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                    db1_col[j] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                    const unsigned char* qs = b_sb + 2;
                    qs_col[j] = ((const uint32_t*)(qs + sub * 4))[0];
                    const unsigned char* signs = b_sb + 34;
                    signs_col[j] = ((const uint32_t*)(signs + sub * 4))[0];
                    const unsigned char* qh = b_sb + 66;
                    qh_col[j] = (uint32_t)qh[sub];
                } else {
                    db0_col[j] = 0.0f;
                    db1_col[j] = 0.0f;
                    qs_col[j] = 0u;
                    signs_col[j] = 0u;
                    qh_col[j] = 0u;
                }
            }

            for (int r = 0; r < nm; ++r) {
                float d_a = 0.0f;
                int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (sb_valid) {
                    const unsigned char* a_blk = a_rows[r] + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                    d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                    __builtin_memcpy(a4, a_blk + 4, 32);
                }
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j >= active_cols) break;
                    const uint8_t* qs_bytes = (const uint8_t*)&qs_col[j];
                    const uint8_t* s_bytes  = (const uint8_t*)&signs_col[j];
                    const uint32_t qh_val   = qh_col[j];
                    int sumi_lo = 0;
                    #pragma unroll
                    for (int l = 0; l < 2; l++) {
                        const int grid_idx = (int)qs_bytes[l] | (((int)(qh_val << (8 - 2 * l))) & 0x300);
                        const unsigned long long gv = s_grid[grid_idx];
                        const uint32_t g0 = (uint32_t)gv;
                        const uint32_t g1 = (uint32_t)(gv >> 32);
                        const uint32_t s = (uint32_t)s_bytes[l];
                        const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                        const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                        sumi_lo = grim_sdot4(a4[2 * l + 0], grid_l, sumi_lo);
                        sumi_lo = grim_sdot4(a4[2 * l + 1], grid_h, sumi_lo);
                    }
                    int sumi_hi = 0;
                    #pragma unroll
                    for (int l = 2; l < 4; l++) {
                        const int grid_idx = (int)qs_bytes[l] | (((int)(qh_val << (8 - 2 * l))) & 0x300);
                        const unsigned long long gv = s_grid[grid_idx];
                        const uint32_t g0 = (uint32_t)gv;
                        const uint32_t g1 = (uint32_t)(gv >> 32);
                        const uint32_t s = (uint32_t)s_bytes[l];
                        const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                        const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                        sumi_hi = grim_sdot4(a4[2 * l + 0], grid_l, sumi_hi);
                        sumi_hi = grim_sdot4(a4[2 * l + 1], grid_h, sumi_hi);
                    }
                    facc[r][j] += (db0_col[j] * (float)sumi_lo + db1_col[j] * (float)sumi_hi) * d_a;
                }
            }
        }

        for (int r = 0; r < nm; ++r) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    facc[r][j] += __shfl_xor(facc[r][j], off);
            }
            if (lane == 0) {
                for (int j = 0; j < active_cols; j++)
                    C[(long long)members[r] * N + col_base + j] = facc[r][j];
            }
        }
    }
}

// fmt 4 = IQ2_XS (74 B / 256 weights), matching grim_dot4_iq2xs_q81_moe_grouped.
extern "C" __global__ void __launch_bounds__(32) grim_ghost_raven_iq2xs_q81_moe_expert_run(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int total_slots, int N, int K, int shared_a)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= total_slots || col_base >= N) return;

    const int exp = (int)router_experts[row];
    if (!grim_ghost_raven_run_is_leader(router_experts, row)) return;
    const unsigned char* B_iq2xs = (const unsigned char*)B_ptrs[exp];

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_bytes = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 74;
    const unsigned char* b0 = B_iq2xs + (long long)col_base * col_stride;

    int cursor = row;
    while (cursor < total_slots) {
        int members[4];
        int nm = 0;
        cursor = grim_ghost_raven_run_next_chunk(router_experts, total_slots, exp, cursor, members, nm);
        const unsigned char* a_rows[2];
        for (int r = 0; r < nm; ++r) {
            a_rows[r] = A_q81 + grim_ghost_raven_run_a_idx(members[r], shared_a) * a_row_bytes;
        }
        float facc[2][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}
        };

        for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
            const int sb = sb_base + slot;
            const bool sb_valid = (sb < n_sb);
            float db0_col[4], db1_col[4];
            uint4 raw_col[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (sb_valid && j < active_cols) {
                    const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 74;
                    const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                    const unsigned char* scales = b_sb + 66;
                    const uint8_t sc = scales[sub];
                    db0_col[j] = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
                    db1_col[j] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                    const unsigned char* qs = b_sb + 2;
                    raw_col[j] = ((const uint4*)(qs + sub * 8))[0];
                } else {
                    db0_col[j] = 0.0f;
                    db1_col[j] = 0.0f;
                    raw_col[j] = make_uint4(0u, 0u, 0u, 0u);
                }
            }

            for (int r = 0; r < nm; ++r) {
                float d_a = 0.0f;
                int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (sb_valid) {
                    const unsigned char* a_blk = a_rows[r] + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                    d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                    __builtin_memcpy(a4, a_blk + 4, 32);
                }
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j >= active_cols) break;
                    const uint16_t* q16 = (const uint16_t*)&raw_col[j];
                    int sumi_lo = 0;
                    #pragma unroll
                    for (int l = 0; l < 2; l++) {
                        const uint16_t q_val = q16[l];
                        const unsigned long long gv = IQ2XS_GRID[q_val & 511u];
                        const uint32_t g0 = (uint32_t)gv;
                        const uint32_t g1 = (uint32_t)(gv >> 32);
                        const uint32_t s = grim_unpack_ksigns((uint8_t)(q_val >> 9)) & 0xFFu;
                        const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                        const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                        sumi_lo = grim_sdot4(a4[2 * l + 0], grid_l, sumi_lo);
                        sumi_lo = grim_sdot4(a4[2 * l + 1], grid_h, sumi_lo);
                    }
                    int sumi_hi = 0;
                    #pragma unroll
                    for (int l = 2; l < 4; l++) {
                        const uint16_t q_val = q16[l];
                        const unsigned long long gv = IQ2XS_GRID[q_val & 511u];
                        const uint32_t g0 = (uint32_t)gv;
                        const uint32_t g1 = (uint32_t)(gv >> 32);
                        const uint32_t s = grim_unpack_ksigns((uint8_t)(q_val >> 9)) & 0xFFu;
                        const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                        const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                        sumi_hi = grim_sdot4(a4[2 * l + 0], grid_l, sumi_hi);
                        sumi_hi = grim_sdot4(a4[2 * l + 1], grid_h, sumi_hi);
                    }
                    facc[r][j] += (db0_col[j] * (float)sumi_lo + db1_col[j] * (float)sumi_hi) * d_a;
                }
            }
        }

        for (int r = 0; r < nm; ++r) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    facc[r][j] += __shfl_xor(facc[r][j], off);
            }
            if (lane == 0) {
                for (int j = 0; j < active_cols; j++)
                    C[(long long)members[r] * N + col_base + j] = facc[r][j];
            }
        }
    }
}

// fmt 5 = IQ2_XXS (80 B repacked / 256 weights), matching grim_dot4_iq2xxs_q81_moe_grouped.
extern "C" __global__ void __launch_bounds__(32) grim_ghost_raven_iq2xxs_q81_moe_expert_run(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int total_slots, int N, int K, int shared_a)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= total_slots || col_base >= N) return;

    const int exp = (int)router_experts[row];
    if (!grim_ghost_raven_run_is_leader(router_experts, row)) return;
    const unsigned char* B_iq2xxs = (const unsigned char*)B_ptrs[exp];

    const int sub  = lane & 7;
    const int slot = lane >> 3;

    const int n_sb = K / 256;
    const long long a_row_bytes = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_sb * 80;
    const unsigned char* b0 = B_iq2xxs + (long long)col_base * col_stride;

    int cursor = row;
    while (cursor < total_slots) {
        int members[4];
        int nm = 0;
        cursor = grim_ghost_raven_run_next_chunk(router_experts, total_slots, exp, cursor, members, nm);
        const unsigned char* a_rows[2];
        for (int r = 0; r < nm; ++r) {
            a_rows[r] = A_q81 + grim_ghost_raven_run_a_idx(members[r], shared_a) * a_row_bytes;
        }
        float facc[2][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}
        };

        for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
            const int sb = sb_base + slot;
            const bool sb_valid = (sb < n_sb);
            float db_col[4];
            uint2 raw_col[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (sb_valid && j < active_cols) {
                    const unsigned char* b_sb = b0 + j * col_stride + (long long)sb * 80;
                    const float d = fp16_to_float_device(((const unsigned short*)b_sb)[0]);
                    const unsigned char* qs = b_sb + 16 + sub * 8;
                    uint2 q2;
                    __builtin_memcpy(&q2, qs, 8);
                    raw_col[j] = q2;
                    const uint32_t aux32 = q2.y;
                    db_col[j] = d * (0.5f + (float)(aux32 >> 28)) * 0.25f;
                } else {
                    db_col[j] = 0.0f;
                    raw_col[j] = make_uint2(0u, 0u);
                }
            }

            for (int r = 0; r < nm; ++r) {
                float d_a = 0.0f;
                int a4[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (sb_valid) {
                    const unsigned char* a_blk = a_rows[r] + (sb * 8 + sub) * GRIM_Q8_1_BYTES;
                    d_a = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                    __builtin_memcpy(a4, a_blk + 4, 32);
                }
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j >= active_cols) break;
                    const uint32_t aux8_u32 = raw_col[j].x;
                    const uint32_t aux32    = raw_col[j].y;
                    const uint8_t* aux8     = (const uint8_t*)&aux8_u32;
                    int sumi = 0;
                    #pragma unroll
                    for (int l = 0; l < 4; l++) {
                        const unsigned long long gv = IQ2XXS_GRID[aux8[l]];
                        const uint32_t g0 = (uint32_t)gv;
                        const uint32_t g1 = (uint32_t)(gv >> 32);
                        const uint32_t s = grim_unpack_ksigns((uint8_t)((aux32 >> (7 * l)) & 127)) & 0xFFu;
                        const int grid_l = grim_iq_negate(g0, grim_iq_sign_bytes(s));
                        const int grid_h = grim_iq_negate(g1, grim_iq_sign_bytes(s >> 4));
                        sumi = grim_sdot4(a4[2 * l + 0], grid_l, sumi);
                        sumi = grim_sdot4(a4[2 * l + 1], grid_h, sumi);
                    }
                    facc[r][j] += db_col[j] * d_a * (float)sumi;
                }
            }
        }

        for (int r = 0; r < nm; ++r) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    facc[r][j] += __shfl_xor(facc[r][j], off);
            }
            if (lane == 0) {
                for (int j = 0; j < active_cols; j++)
                    C[(long long)members[r] * N + col_base + j] = facc[r][j];
            }
        }
    }
}

// fmt 1 = Q4_K (144 B / 256 weights), matching grim_dot4_q4k_q81_moe_ptrs.
// All 32 lanes iterate super-blocks in lockstep (sb = lane, stride 32), then
// reduce with __shfl_xor(16..1); the weight panel is shared across members.
extern "C" __global__ void __launch_bounds__(32) grim_ghost_raven_q4k_q81_moe_expert_run(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int total_slots, int N, int K, int shared_a)
{
    const int col_base = blockIdx.x * 4;
    const int row      = blockIdx.y;
    const int lane     = threadIdx.x;
    if (row >= total_slots || col_base >= N) return;

    const int exp = (int)router_experts[row];
    if (!grim_ghost_raven_run_is_leader(router_experts, row)) return;
    const unsigned char* B_q4k = (const unsigned char*)B_ptrs[exp];

    const int n_q81_blocks = K / GRIM_Q8_1_BLOCK_SIZE;
    const int n_q4k_superblocks = K / GRIM_Q4K_SUPERBLOCK_SIZE;
    const long long a_row_bytes = (long long)n_q81_blocks * GRIM_Q8_1_BYTES;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const unsigned char* b_col[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        b_col[j] = (j < active_cols)
                 ? B_q4k + (long long)(col_base + j) * n_q4k_superblocks * GRIM_Q4K_BYTES
                 : nullptr;
    }

    int cursor = row;
    while (cursor < total_slots) {
        int members[4];
        int nm = 0;
        cursor = grim_ghost_raven_run_next_chunk(router_experts, total_slots, exp, cursor, members, nm);
        const unsigned char* a_rows[2];
        for (int r = 0; r < nm; ++r) {
            a_rows[r] = A_q81 + grim_ghost_raven_run_a_idx(members[r], shared_a) * a_row_bytes;
        }
        float facc[2][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}
        };
        for (int sb = lane; sb < n_q4k_superblocks; sb += 32) {
            const unsigned short* h_ptr[4];
            const unsigned char* scales[4];
            const unsigned char* qs[4];
            float d[4], dmin[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j < active_cols) {
                    const unsigned char* b_sb = b_col[j] + sb * GRIM_Q4K_BYTES;
                    h_ptr[j] = (const unsigned short*)b_sb;
                    d[j]    = fp16_to_float_device(h_ptr[j][0]);
                    dmin[j] = fp16_to_float_device(h_ptr[j][1]);
                    scales[j] = b_sb + 4;
                    qs[j]     = b_sb + 16;
                } else {
                    h_ptr[j] = nullptr;
                    d[j] = 0.0f;
                    dmin[j] = 0.0f;
                    scales[j] = nullptr;
                    qs[j] = nullptr;
                }
            }
            for (int r = 0; r < nm; ++r) {
                const unsigned char* a_sb = a_rows[r] + sb * 8 * GRIM_Q8_1_BYTES;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j >= active_cols) break;
                    #pragma unroll
                    for (int is = 0; is < 8; ++is) {
                        const unsigned char* a_blk = a_sb + is * GRIM_Q8_1_BYTES;
                        float d_a   = fp16_to_float_device(((const unsigned short*)a_blk)[0]);
                        float sum_a = fp16_to_float_device(((const unsigned short*)a_blk)[1]);
                        const signed char* a_codes = (const signed char*)(a_blk + 4);

                        unsigned char sc, m;
                        if (is < 4) {
                            sc = scales[j][is] & 63;
                            m  = scales[j][is + 4] & 63;
                        } else {
                            sc = (scales[j][is + 4] & 0x0F) | ((scales[j][is - 4] >> 6) << 4);
                            m  = (scales[j][is + 4] >> 4)  | ((scales[j][is] >> 6) << 4);
                        }

                        int group = is / 2;
                        int half  = is % 2;
                        const unsigned char* qs_sub = qs[j] + group * 32;
                        int pos_dot = 0;
                        #pragma unroll
                        for (int e = 0; e < 32; e += 4) {
                            int a4;
                            __builtin_memcpy(&a4, a_codes + e, 4);
                            unsigned qw4;
                            __builtin_memcpy(&qw4, qs_sub + e, 4);
                            int q4 = (int)(half ? ((qw4 >> 4) & 0x0F0F0F0Fu)
                                                : (qw4 & 0x0F0F0F0Fu));
                            pos_dot = grim_sdot4(a4, q4, pos_dot);
                        }
                        facc[r][j] += d[j] * (float)sc * ((float)pos_dot * d_a) - dmin[j] * (float)m * sum_a;
                    }
                }
            }
        }

        for (int r = 0; r < nm; ++r) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    facc[r][j] += __shfl_xor(facc[r][j], off);
            }
            if (lane == 0) {
                for (int j = 0; j < active_cols; j++)
                    C[(long long)members[r] * N + col_base + j] = facc[r][j];
            }
        }
    }
}

// fmt 6 = IQ1_M (56 B / 256 weights), matching grim_dot4_iq1m_q81_moe_ptrs.
// 4 columns per block, 8 lanes per column, shfl_xor(4,2,1) per column.
extern "C" __global__ void __launch_bounds__(32) grim_ghost_raven_iq1m_q81_moe_expert_run(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C,
    int total_slots, int N, int K, int shared_a)
{
    const int tid = (int)threadIdx.x;
    const int row_in_cta = tid >> 3;
    const int lane = tid & 7;
    const int col = (int)blockIdx.x * 4 + row_in_cta;
    const int row = (int)blockIdx.y;
    if (row >= total_slots || col >= N) return;

    const int exp = (int)router_experts[row];
    if (!grim_ghost_raven_run_is_leader(router_experts, row)) return;
    const unsigned char* B_iq1m = (const unsigned char*)B_ptrs[exp];
    const int blocks_per_row = K / 256;
    const unsigned char* row_b_ptr = B_iq1m + (unsigned long long)col * (blocks_per_row * 56);
    const unsigned long long a_row_bytes = (unsigned long long)(K / 32) * 36;

    int cursor = row;
    while (cursor < total_slots) {
        int members[4];
        int nm = 0;
        cursor = grim_ghost_raven_run_next_chunk(router_experts, total_slots, exp, cursor, members, nm);
        const unsigned char* a_rows[2];
        for (int r = 0; r < nm; ++r) {
            a_rows[r] = A_q81 + (unsigned long long)grim_ghost_raven_run_a_idx(members[r], shared_a) * a_row_bytes;
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int sb_idx = lane; sb_idx < blocks_per_row; sb_idx += 8) {
            const unsigned char* blk = row_b_ptr + sb_idx * 56;
            const unsigned char* qs = blk;
            const unsigned char* qh = blk + 32;
            const unsigned char* sc = blk + 48;
            const unsigned short sc0 = ((const unsigned short*)sc)[0];
            const unsigned short sc1 = ((const unsigned short*)sc)[1];
            const unsigned short sc2 = ((const unsigned short*)sc)[2];
            const unsigned short sc3 = ((const unsigned short*)sc)[3];
            const unsigned short scale_bits = (unsigned short)((sc0 >> 12) | ((sc1 >> 8) & 0x00f0)
                | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000));
            const float d = fp16_to_float_device(scale_bits);
            for (int r = 0; r < nm; ++r) {
                const unsigned char* a_row = a_rows[r];
                for (int ib = 0; ib < 8; ++ib) {
                    const unsigned char* q8_blk = a_row + (unsigned long long)(sb_idx * 8 + ib) * 36;
                    const float d_a = fp16_to_float_device(*(const unsigned short*)q8_blk);
                    const signed char* a_qs = (const signed char*)(q8_blk + 4);
                    const int half = ib % 2;
                    const unsigned short scv = ((const unsigned short*)sc)[ib / 2];
                    const float dl1 = d * d_a * (2.0f * (float)((scv >> (6 * half)) & 7) + 1.0f);
                    const float dl2 = d * d_a * (2.0f * (float)((scv >> (6 * half + 3)) & 7) + 1.0f);
                    const unsigned char qh0 = qh[ib * 2];
                    const unsigned char qh1 = qh[ib * 2 + 1];
                    const int idxs[4] = {
                        qs[ib * 4 + 0] | (((int)qh0 << 8) & 0x700),
                        qs[ib * 4 + 1] | (((int)qh0 << 4) & 0x700),
                        qs[ib * 4 + 2] | (((int)qh1 << 8) & 0x700),
                        qs[ib * 4 + 3] | (((int)qh1 << 4) & 0x700),
                    };
                    const float delta[4] = {
                        (qh0 & 0x08) ? -0.125f : 0.125f,
                        (qh0 & 0x80) ? -0.125f : 0.125f,
                        (qh1 & 0x08) ? -0.125f : 0.125f,
                        (qh1 & 0x80) ? -0.125f : 0.125f,
                    };
                    for (int l = 0; l < 4; ++l) {
                        const float dl = (l < 2) ? dl1 : dl2;
                        const unsigned long long g = IQ1S_GRID[idxs[l]];
                        int sum_ag = 0;
                        int sum_a = 0;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int av = (int)a_qs[l * 8 + j];
                            const int gv = (int)(signed char)((g >> (8 * j)) & 0xff);
                            sum_ag += av * gv;
                            sum_a += av;
                        }
                        acc[r] += dl * ((float)sum_ag + delta[l] * (float)sum_a);
                    }
                }
            }
        }
        for (int r = 0; r < nm; ++r) {
            float v = acc[r];
            v += __shfl_xor(v, 4);
            v += __shfl_xor(v, 2);
            v += __shfl_xor(v, 1);
            if (lane == 0) {
                C[(unsigned long long)members[r] * N + col] = v;
            }
        }
    }
}
// ── Qwen4 parallel vocab reductions (Inkling-2-Mini online-softmax pattern) ───
//
// `grim_ghost_raven_argmax_top1_conf_f32` uses ONE 256-thread CTA over a
// 248320-wide logits row (~0.65 ms/call, 55 of 56 CUs idle). These two stages
// mirror Inkling-2-Mini's `grim_logits_argmax_top1_stage1_f32` / `stage2_f32`
// (`qkv_attention.rs`) with 256 x 256 threads in stage1 and a 1 x 256 tree in
// stage2, producing the SAME `(argmax_id, top1_prob)` bits as Inkling's
// `argmax_top1_prob_f32` in ~0.04 ms. Buffers are persistent on the device
// side (no per-call hipMalloc, one 8-byte blocking D2H).
extern "C" __global__ void grim_ghost_raven_logits_argmax_top1_stage1_f32(
    const float* __restrict__ logits,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    unsigned int* __restrict__ part_idx,
    int vocab)
{
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x * gridDim.x;
    float t_max = -3.402823466e+38f;
    float t_sum = 0.0f;
    unsigned int t_idx = 0;
    for (int i = bid * blockDim.x + tid; i < vocab; i += stride) {
        float x = logits[i];
        if (isnan(x)) continue;
        if (x > t_max) {
            t_sum = (t_sum > 0.0f) ? (t_sum * expf(t_max - x) + 1.0f) : 1.0f;
            t_max = x;
            t_idx = (unsigned int)i;
        } else {
            t_sum += expf(x - t_max);
        }
    }
    __shared__ float s_max[256];
    __shared__ float s_sum[256];
    __shared__ unsigned int s_idx[256];
    s_max[tid] = t_max;
    s_sum[tid] = t_sum;
    s_idx[tid] = t_idx;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float m1 = s_max[tid];
            float m2 = s_max[tid + off];
            float sum1 = s_sum[tid];
            float sum2 = s_sum[tid + off];
            unsigned int i1 = s_idx[tid];
            unsigned int i2 = s_idx[tid + off];
            if (m2 > m1 || (m2 == m1 && i2 < i1)) {
                s_sum[tid] = sum2 + (sum1 > 0.0f ? sum1 * expf(m1 - m2) : 0.0f);
                s_max[tid] = m2;
                s_idx[tid] = i2;
            } else {
                s_sum[tid] = sum1 + (sum2 > 0.0f ? sum2 * expf(m2 - m1) : 0.0f);
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        part_max[bid] = s_max[0];
        part_sum[bid] = s_sum[0];
        part_idx[bid] = s_idx[0];
    }
}

extern "C" __global__ void grim_ghost_raven_logits_argmax_top1_stage2_f32(
    const float* __restrict__ part_max,
    const float* __restrict__ part_sum,
    const unsigned int* __restrict__ part_idx,
    unsigned int* __restrict__ out_pair,
    int n_parts)
{
    const int tid = threadIdx.x;
    __shared__ float s_max[256];
    __shared__ float s_sum[256];
    __shared__ unsigned int s_idx[256];
    if (tid < n_parts) {
        s_max[tid] = part_max[tid];
        s_sum[tid] = part_sum[tid];
        s_idx[tid] = part_idx[tid];
    } else {
        s_max[tid] = -3.402823466e+38f;
        s_sum[tid] = 0.0f;
        s_idx[tid] = 0;
    }
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float m1 = s_max[tid];
            float m2 = s_max[tid + off];
            float sum1 = s_sum[tid];
            float sum2 = s_sum[tid + off];
            unsigned int i1 = s_idx[tid];
            unsigned int i2 = s_idx[tid + off];
            if (m2 > m1 || (m2 == m1 && i2 < i1)) {
                s_sum[tid] = sum2 + (sum1 > 0.0f ? sum1 * expf(m1 - m2) : 0.0f);
                s_max[tid] = m2;
                s_idx[tid] = i2;
            } else {
                s_sum[tid] = sum1 + (sum2 > 0.0f ? sum2 * expf(m2 - m1) : 0.0f);
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_pair[0] = s_idx[0];
        float prob = (s_sum[0] > 0.0f) ? (1.0f / s_sum[0]) : 0.0f;
        out_pair[1] = __float_as_uint(prob);
    }
}

// Parallel repeat-penalized greedy accept for verify windows (k rows, vocab
// columns). Replaces the k x 32-thread `grim_spec_greedy_accept_penalized`
// (~2.7 ms/launch) with a k x 64-block x 256-thread reduction.
//
// Stage A (`grim_ghost_raven_spec_penalty_bitmap_u32`, grid=k, block=256):
// builds a per-row unique-history bitmap in device memory (vocab <= 262144).
// Keeping the bitmap in L2 instead of 32 KB LDS allows multiple CTAs/SM.
//
// Stage B (`grim_ghost_raven_spec_accept_penalized_par`, grid=(64, k),
// block=256): each CTA scans its vocab chunk, applies the exact
// `x < 0 ? x * penalty : x / penalty` rule (NaN never selected, first index
// wins ties), writes a local (val, idx) partial, and the last CTA across all
// k*64 blocks reduces the partials, computes the accepted prefix, and writes
// out[0]=acc, out[1]=0, out[2+i]=greedy argmax of row i (prefix overwritten
// by draft tokens). Exact integer parity with the host `greedy_accept_penalized`.
extern "C" __global__ void grim_ghost_raven_spec_penalty_bitmap_u32(
    const unsigned int* __restrict__ hist_ids,
    const int* __restrict__ hist_offsets,
    unsigned int* __restrict__ bitmap,
    int vocab)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int bm_words = (vocab + 31) >> 5;
    unsigned int* bm = bitmap + (unsigned long long)row * (unsigned long long)bm_words;
    for (int w = tid; w < bm_words; w += (int)blockDim.x) bm[w] = 0u;
    __syncthreads();
    const int h0 = hist_offsets[row], h1 = hist_offsets[row + 1];
    for (int i = h0 + tid; i < h1; i += (int)blockDim.x) {
        const unsigned int u = hist_ids[i];
        if (u < (unsigned int)vocab) {
            atomicOr(&bm[u >> 5], 1u << (u & 31));
        }
    }
}

__device__ __forceinline__ void grim_ghost_raven_spec_take_best(
    float& v, int& idx, float ov, int oi)
{
    if (oi != -1) {
        if (idx == -1 || ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
}

extern "C" __global__ void grim_ghost_raven_spec_accept_penalized_par(
    const float* __restrict__ logits,
    const unsigned int* __restrict__ draft,
    int* __restrict__ out,
    const unsigned int* __restrict__ bitmap,
    float* __restrict__ part_vals,
    unsigned int* __restrict__ part_idxs,
    float penalty,
    int k,
    int vocab,
    int parts,
    int bm_words)
{
    const int p = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const unsigned int* bm = bitmap + (unsigned long long)row * (unsigned long long)bm_words;
    const float* r = logits + (unsigned long long)row * (unsigned long long)vocab;
    const int gid = p * (int)blockDim.x + tid;
    const int stride = parts * (int)blockDim.x;

    __shared__ float s_v[8];
    __shared__ int s_i[8];
    __shared__ int s_last;

    const float neg_inf = -__builtin_huge_valf();
    float best = neg_inf;
    int best_idx = -1;
    for (int v = gid; v < vocab; v += stride) {
        float x = r[v];
        if (penalty > 1.0f && (bm[v >> 5] & (1u << (v & 31)))) {
            x = (x < 0.0f) ? x * penalty : x / penalty;
        }
        const float key = (x == x) ? x : neg_inf;
        if (best_idx == -1 || key > best) {
            best = key;
            best_idx = v;
        }
    }
    {
        float v = best;
        int idx = best_idx;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down(v, off, 32);
            const int oi = __shfl_down(idx, off, 32);
            grim_ghost_raven_spec_take_best(v, idx, ov, oi);
        }
        if ((tid & 31) == 0) {
            s_v[tid >> 5] = v;
            s_i[tid >> 5] = idx;
        }
        __syncthreads();
        if (tid < 8) {
            float v2 = s_v[tid];
            int i2 = s_i[tid];
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down(v2, off, 8);
                const int oi = __shfl_down(i2, off, 8);
                grim_ghost_raven_spec_take_best(v2, i2, ov, oi);
            }
            if (tid == 0) {
                part_vals[(unsigned long long)row * parts + p] = v2;
                part_idxs[(unsigned long long)row * parts + p] = (i2 >= 0) ? (unsigned int)i2 : 0u;
            }
        }
    }
    // Canonical last-CTA reduction: block-wide barrier, device fence, then
    // one atomic ticket. The winning CTA reduces all k*parts partials.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const int done = atomicAdd(&out[1], 1);
        s_last = (done == k * parts - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;

    // One CTA resolves all k rows from the k*parts partials (k <= 8,
    // parts <= 64 -> <= 512 partials, scanned sequentially with the exact
    // first-index-wins tie rule).
    if (tid == 0) {
        int acc = 0;
        for (int rr = 0; rr < k; ++rr) {
            float bv = neg_inf;
            int bi = -1;
            for (int pp = 0; pp < parts; ++pp) {
                const unsigned long long off = (unsigned long long)rr * parts + pp;
                grim_ghost_raven_spec_take_best(bv, bi, part_vals[off], (int)part_idxs[off]);
            }
            out[2 + rr] = (bi >= 0) ? bi : 0;
            if (rr == acc && (unsigned int)bi == draft[rr]) ++acc;
        }
        for (int rr = 0; rr < acc; ++rr) out[2 + rr] = (int)draft[rr];
        out[0] = acc;
        out[1] = 0;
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
    "grim_ghost_raven_argmax_top1_conf_f32",
    "grim_ghost_raven_logits_argmax_top1_stage1_f32",
    "grim_ghost_raven_logits_argmax_top1_stage2_f32",
    "grim_ghost_raven_spec_penalty_bitmap_u32",
    "grim_ghost_raven_spec_accept_penalized_par",
    "grim_ghost_raven_qsa_gather_attend_k8v4_devidx",
    "grim_ghost_raven_qsa_index_score_devlen",
    "grim_ghost_raven_qsa_block_topk_devlen",
    "grim_ghost_raven_qsa_append_pool_devlen",
    "grim_ghost_raven_qsa_norm_rope_q",
    "grim_ghost_raven_qwen4_iq4nl_q81_moe_grouped",
    "grim_dot4_qwen4_iq4nl_q81_moe_grouped",
    "grim_ghost_raven_qwen4_q3k_q81_moe_grouped",
    "grim_dot4_qwen4_q3k_q81_moe_grouped",
    "grim_ghost_raven_tb_moe_grouped",
    "grim_ghost_raven_tb_group_slots",
    "grim_ghost_raven_neutrino_rot_t_tb_i8",
    "grim_ghost_raven_neutrino_rot_t_tb_i8_fast",
    "grim_ghost_raven_neutrino_swiglu_rot_t_tb_i8",
    "grim_ghost_raven_neutrino_swiglu_rot_t_tb_i8_fast",
    "grim_ghost_raven_tb_moe_grouped_i8_dot4",
    "grim_ghost_raven_tb_moe_grouped_i8_dot4_r4fast",
    "grim_ghost_raven_tb_moe_grouped_i8_dot4_allrates",
    "grim_ghost_raven_tb_moe_grouped_i8_dot4_wg256",
    "grim_ghost_raven_attn_kv4_devlen",
    "grim_ghost_raven_attn_kv4_devlen_wave",
    "grim_ghost_raven_kv4_append_devlen",
    "grim_ghost_raven_neutrino_rot_t",
    "grim_ghost_raven_neutrino_rot_t_i8",
    "grim_ghost_raven_nf_gemv_f32",
    "grim_ghost_raven_nf_gemv_i8_dot4",
    // Expert-run MoE kernels (GRIM_MOE_EXPERT_RUN=1).
    "grim_ghost_raven_iq3s_q81_moe_expert_run",
    "grim_ghost_raven_iq3xxs_q81_moe_expert_run",
    "grim_ghost_raven_iq2s_q81_moe_expert_run",
    "grim_ghost_raven_iq2xs_q81_moe_expert_run",
    "grim_ghost_raven_iq2xxs_q81_moe_expert_run",
    "grim_ghost_raven_q4k_q81_moe_expert_run",
    "grim_ghost_raven_iq1m_q81_moe_expert_run",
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

/// Launch `grim_ghost_raven_neutrino_rot_t` (on-device Neutrino-2 `R^T x`
/// rotation: `diag(s)` + normalized Hadamard `H` + `Q`, with optional `repeat_k`
/// broadcast so `tb_moe` runs zero-host-sync and is HIP graph-capturable).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_neutrino_rot_t_on_stream(
    device: &RocmDevice,
    src_ptr: u64,
    rot_sign_ptr: u64,
    rot_q_ptr: u64,
    dst_ptr: u64,
    n_rows: i32,
    cols: i32,
    q_dim: i32,
    repeat_k: i32,
    stream: HipStream,
) -> Result<()> {
    let grid = HipDim3::new(n_rows.max(1) as u32, 1, 1);
    let block = HipDim3::new(256, 1, 1);
    let mut sp = src_ptr;
    let mut rsn = rot_sign_ptr;
    let mut rq = rot_q_ptr;
    let mut dp = dst_ptr;
    let mut cc = cols;
    let mut qd = q_dim;
    let mut rk = repeat_k.max(1);
    let mut params = [
        arg(&mut sp),
        arg(&mut rsn),
        arg(&mut rq),
        arg(&mut dp),
        arg(&mut cc),
        arg(&mut qd),
        arg(&mut rk),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_neutrino_rot_t",
        grid,
        block,
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_neutrino_rot_t",
                grid,
                block,
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_raven_nf_gemv_f32` (wave32-native NF3/NF4/NF5 bit-sliced GEMV).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_nf_gemv_f32_on_stream(
    device: &RocmDevice,
    w_nf_ptr: u64,
    nf_table_ptr: u64,
    x_ptr: u64,
    y_ptr: u64,
    rows: i32,
    cols: i32,
    bits: i32,
    group_size: i32,
    seq: i32,
    stream: HipStream,
) -> Result<()> {
    if group_size > 256 || group_size <= 0 {
        return Err(grim_tensor::error::Error::Backend(format!(
            "nf_gemv_i8_dot4: group_size={group_size} out of supported range 1..=256"
        )));
    }
    let n_row_blocks = ((rows + 31) / 32).max(1) as u32;
    let grid = HipDim3::new((n_row_blocks + 7) / 8, seq.max(1) as u32, 1);
    let block = HipDim3::new(256, 1, 1);
    let mut wp = w_nf_ptr;
    let mut tp = nf_table_ptr;
    let mut xp = x_ptr;
    let mut yp = y_ptr;
    let mut r = rows;
    let mut c = cols;
    let mut b = bits;
    let mut gs = group_size;
    let mut params = [
        arg(&mut wp),
        arg(&mut tp),
        arg(&mut xp),
        arg(&mut yp),
        arg(&mut r),
        arg(&mut c),
        arg(&mut b),
        arg(&mut gs),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_nf_gemv_f32",
        grid,
        block,
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_nf_gemv_f32",
                grid,
                block,
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_raven_neutrino_rot_t_i8` (rotation + per-64 symmetric int8 quant).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_neutrino_rot_t_i8_on_stream(
    device: &RocmDevice,
    src_ptr: u64,
    rot_sign_ptr: u64,
    rot_q_ptr: u64,
    dst_i8_ptr: u64,
    dst_sc_ptr: u64,
    n_rows: i32,
    cols: i32,
    q_dim: i32,
    stream: HipStream,
) -> Result<()> {
    let grid = HipDim3::new(n_rows.max(1) as u32, 1, 1);
    let block = HipDim3::new(256, 1, 1);
    let mut sp = src_ptr;
    let mut rsn = rot_sign_ptr;
    let mut rq = rot_q_ptr;
    let mut di = dst_i8_ptr;
    let mut ds = dst_sc_ptr;
    let mut cc = cols;
    let mut qd = q_dim;
    let mut params = [
        arg(&mut sp),
        arg(&mut rsn),
        arg(&mut rq),
        arg(&mut di),
        arg(&mut ds),
        arg(&mut cc),
        arg(&mut qd),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_neutrino_rot_t_i8",
        grid,
        block,
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_neutrino_rot_t_i8",
                grid,
                block,
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_raven_nf_gemv_i8_dot4` (int8 `grim_sdot4` NF3/NF4/NF5 GEMV).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_nf_gemv_i8_dot4_on_stream(
    device: &RocmDevice,
    w_nf_ptr: u64,
    nf_table_ptr: u64,
    x_i8_ptr: u64,
    x_sc_ptr: u64,
    y_ptr: u64,
    rows: i32,
    cols: i32,
    bits: i32,
    group_size: i32,
    seq: i32,
    stream: HipStream,
) -> Result<()> {
    if group_size > 256 || group_size <= 0 {
        return Err(grim_tensor::error::Error::Backend(format!(
            "nf_gemv_i8_dot4: group_size={group_size} out of supported range 1..=256"
        )));
    }
    let n_row_blocks = ((rows + 31) / 32).max(1) as u32;
    let grid = HipDim3::new((n_row_blocks + 7) / 8, seq.max(1) as u32, 1);
    let block = HipDim3::new(256, 1, 1);
    let mut wp = w_nf_ptr;
    let mut tp = nf_table_ptr;
    let mut xi = x_i8_ptr;
    let mut xs = x_sc_ptr;
    let mut yp = y_ptr;
    let mut r = rows;
    let mut c = cols;
    let mut b = bits;
    let mut gs = group_size;
    let mut params = [
        arg(&mut wp),
        arg(&mut tp),
        arg(&mut xi),
        arg(&mut xs),
        arg(&mut yp),
        arg(&mut r),
        arg(&mut c),
        arg(&mut b),
        arg(&mut gs),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_nf_gemv_i8_dot4",
        grid,
        block,
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_nf_gemv_i8_dot4",
                grid,
                block,
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_raven_kv4_append_devlen` (symmetric 4-bit K/V append,
/// 20 B per 32 elements).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_kv4_append_devlen_on_stream(
    device: &RocmDevice,
    src_ptr: u64,
    dst_kv4_ptr: u64,
    write_off_dev_ptr: u64,
    seq: i32,
    n_kv_heads: i32,
    head_dim: i32,
    stream: HipStream,
) -> Result<()> {
    let nblk = head_dim / 32;
    let total_blks = (seq * n_kv_heads * nblk).max(1) as u32;
    let block = 128u32;
    let grid = (total_blks + block - 1) / block;
    let mut sp = src_ptr;
    let mut dp = dst_kv4_ptr;
    let mut wp = write_off_dev_ptr;
    let mut sq = seq;
    let mut nkv = n_kv_heads;
    let mut hd = head_dim;
    let mut params = [
        arg(&mut sp),
        arg(&mut dp),
        arg(&mut wp),
        arg(&mut sq),
        arg(&mut nkv),
        arg(&mut hd),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_kv4_append_devlen",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_kv4_append_devlen",
                HipDim3::new(grid, 1, 1),
                HipDim3::new(block, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_raven_attn_kv4_devlen` (GhostRaven symmetric KV4 attention,
/// 20 B per 32 elements for both K and V).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_attn_kv4_devlen_on_stream(
    device: &RocmDevice,
    q_ptr: u64,
    k_kv4_ptr: u64,
    v_kv4_ptr: u64,
    kv_len_dev_ptr: u64,
    out_ptr: u64,
    seq: i32,
    n_q_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    attn_scale: f32,
    rel_q_ptr: u64,
    rel_proj_t_ptr: u64,
    sinks_ptr: u64,
    window: i32,
    d_rel: i32,
    rel_extent: i32,
    stream: HipStream,
) -> Result<()> {
    let use_wave = head_dim == 128
        && d_rel <= 32
        && !matches!(
            std::env::var("GRIM_KV4_ATTN_WAVE").ok().as_deref(),
            Some("0" | "false" | "off" | "no")
        );
    let (kname, block) = if use_wave {
        ("grim_ghost_raven_attn_kv4_devlen_wave", 32u32)
    } else {
        ("grim_ghost_raven_attn_kv4_devlen", 128u32)
    };
    let grid = HipDim3::new(n_q_heads.max(1) as u32, seq.max(1) as u32, 1);
    let mut qp = q_ptr;
    let mut kp = k_kv4_ptr;
    let mut vp = v_kv4_ptr;
    let mut lp = kv_len_dev_ptr;
    let mut op = out_ptr;
    let mut nq = n_q_heads;
    let mut nkv = n_kv_heads;
    let mut hd = head_dim;
    let mut sc = attn_scale;
    let mut rqp = rel_q_ptr;
    let mut rpp = rel_proj_t_ptr;
    let mut skp = sinks_ptr;
    let mut win = window;
    let mut dr = d_rel;
    let mut re = rel_extent;
    let mut params = [
        arg(&mut qp),
        arg(&mut kp),
        arg(&mut vp),
        arg(&mut lp),
        arg(&mut op),
        arg(&mut nq),
        arg(&mut nkv),
        arg(&mut hd),
        arg(&mut sc),
        arg(&mut rqp),
        arg(&mut rpp),
        arg(&mut skp),
        arg(&mut win),
        arg(&mut dr),
        arg(&mut re),
    ];
    match device.launch_compute_kernel_on_stream(
        kname,
        grid,
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                kname,
                grid,
                HipDim3::new(block, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_raven_tb_moe_grouped` (Neutrino-2 4-wave trellis MoE GEMV,
/// 4 KB LDS `trellis_codebook`, 32-row interleaved `tb_data`).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_tb_moe_grouped_on_stream(
    device: &RocmDevice,
    a_rot_ptr: u64,
    tb_data_ptr: u64,
    tb_index_ptr: u64,
    tb_scale_ptr: u64,
    codebook_ptr: u64,
    expert_ids_ptr: u64,
    out_ptr: u64,
    k_top: i32,
    rows: i32,
    cols: i32,
    stream: HipStream,
) -> Result<()> {
    let block = 128u32;
    let grid_x = ((rows.max(1) as u32) + block - 1) / block;
    let grid_y = k_top.max(1) as u32;
    let mut ap = a_rot_ptr;
    let mut tp = tb_data_ptr;
    let mut ip = tb_index_ptr;
    let mut sp = tb_scale_ptr;
    let mut cp = codebook_ptr;
    let mut ep = expert_ids_ptr;
    let mut op = out_ptr;
    let mut kt = k_top;
    let mut rr = rows;
    let mut cc = cols;
    let mut params = [
        arg(&mut ap),
        arg(&mut tp),
        arg(&mut ip),
        arg(&mut sp),
        arg(&mut cp),
        arg(&mut ep),
        arg(&mut op),
        arg(&mut kt),
        arg(&mut rr),
        arg(&mut cc),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_tb_moe_grouped",
        HipDim3::new(grid_x, grid_y, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_tb_moe_grouped",
                HipDim3::new(grid_x, grid_y, 1),
                HipDim3::new(block, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_raven_tb_group_slots` (on-device deterministic expert-slot grouper).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_tb_group_slots_on_stream(
    device: &RocmDevice,
    expert_ids_ptr: u64,
    group_expert_ptr: u64,
    group_count_ptr: u64,
    group_slots_ptr: u64,
    group_n_active_ptr: u64,
    total_k: i32,
    n_experts: i32,
    stream: HipStream,
) -> Result<()> {
    if n_experts > 128 || n_experts < 0 {
        return Err(grim_tensor::error::Error::Backend(format!(
            "tb_group_slots: n_experts={n_experts} exceeds shared scan limit 128"
        )));
    }
    let mut eid = expert_ids_ptr;
    let mut ge = group_expert_ptr;
    let mut gc = group_count_ptr;
    let mut gs = group_slots_ptr;
    let mut gn = group_n_active_ptr;
    let mut tk = total_k;
    let mut ne = n_experts;
    let mut params = [
        arg(&mut eid),
        arg(&mut ge),
        arg(&mut gc),
        arg(&mut gs),
        arg(&mut gn),
        arg(&mut tk),
        arg(&mut ne),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_tb_group_slots",
        HipDim3::new(1, 1, 1),
        HipDim3::new(128, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_tb_group_slots",
                HipDim3::new(1, 1, 1),
                HipDim3::new(128, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_raven_neutrino_rot_t_tb_i8` (`R^T x` + per-576-tile symmetric `int8` quant).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_neutrino_rot_t_tb_i8_on_stream(
    device: &RocmDevice,
    src_ptr: u64,
    rot_sign_ptr: u64,
    rot_q_ptr: u64,
    dst_i8_ptr: u64,
    dst_sc_ptr: u64,
    n_rows: i32,
    cols: i32,
    q_dim: i32,
    stream: HipStream,
) -> Result<()> {
    let mut sp = src_ptr;
    let mut rsn = rot_sign_ptr;
    let mut rq = rot_q_ptr;
    let mut di = dst_i8_ptr;
    let mut ds = dst_sc_ptr;
    let mut cc = cols;
    let mut qd = q_dim;
    let mut params = [
        arg(&mut sp),
        arg(&mut rsn),
        arg(&mut rq),
        arg(&mut di),
        arg(&mut ds),
        arg(&mut cc),
        arg(&mut qd),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_neutrino_rot_t_tb_i8",
        HipDim3::new(n_rows.max(1) as u32, 1, 1),
        HipDim3::new(256, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_neutrino_rot_t_tb_i8",
                HipDim3::new(n_rows.max(1) as u32, 1, 1),
                HipDim3::new(256, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_raven_tb_moe_grouped_i8_dot4` (expert-grouped `int8` `grim_sdot4` trellis MoE).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_tb_moe_grouped_i8_dot4_on_stream(
    device: &RocmDevice,
    a_i8_ptr: u64,
    a_sc_ptr: u64,
    tb_data_ptr: u64,
    tb_index_ptr: u64,
    tb_scale_ptr: u64,
    codebook_ptr: u64,
    group_expert_ptr: u64,
    group_count_ptr: u64,
    group_slots_ptr: u64,
    group_n_active_ptr: u64,
    out_ptr: u64,
    k_top: i32,
    total_k: i32,
    rows: i32,
    cols: i32,
    a_per_token: i32,
    stream: HipStream,
) -> Result<()> {
    let grid_x = ((rows + 127) / 128).max(1) as u32;
    let grid_y = total_k.max(1) as u32;
    let mut ai = a_i8_ptr;
    let mut asc = a_sc_ptr;
    let mut dp = tb_data_ptr;
    let mut ip = tb_index_ptr;
    let mut sp = tb_scale_ptr;
    let mut cp = codebook_ptr;
    let mut ge = group_expert_ptr;
    let mut gc = group_count_ptr;
    let mut gs = group_slots_ptr;
    let mut gn = group_n_active_ptr;
    let mut op = out_ptr;
    let mut kt = k_top;
    let mut rr = rows;
    let mut cc = cols;
    let mut apt = a_per_token;
    let mut params = [
        arg(&mut ai),
        arg(&mut asc),
        arg(&mut dp),
        arg(&mut ip),
        arg(&mut sp),
        arg(&mut cp),
        arg(&mut ge),
        arg(&mut gc),
        arg(&mut gs),
        arg(&mut gn),
        arg(&mut op),
        arg(&mut kt),
        arg(&mut rr),
        arg(&mut cc),
        arg(&mut apt),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_tb_moe_grouped_i8_dot4",
        HipDim3::new(grid_x, grid_y, 1),
        HipDim3::new(128, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_tb_moe_grouped_i8_dot4",
                HipDim3::new(grid_x, grid_y, 1),
                HipDim3::new(128, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_raven_neutrino_swiglu_rot_t_tb_i8` (fused SwiGLU+softcap + `R^T x` + `int8` quant).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_neutrino_swiglu_rot_t_tb_i8_on_stream(
    device: &RocmDevice,
    gu_src_ptr: u64,
    rot_sign_ptr: u64,
    rot_q_ptr: u64,
    dst_i8_ptr: u64,
    dst_sc_ptr: u64,
    n_rows: i32,
    gate_cap: f32,
    up_cap: f32,
    cols: i32,
    q_dim: i32,
    stream: HipStream,
) -> Result<()> {
    let mut gp = gu_src_ptr;
    let mut rsn = rot_sign_ptr;
    let mut rq = rot_q_ptr;
    let mut di = dst_i8_ptr;
    let mut ds = dst_sc_ptr;
    let mut gc = gate_cap;
    let mut uc = up_cap;
    let mut cc = cols;
    let mut qd = q_dim;
    let mut params = [
        arg(&mut gp),
        arg(&mut rsn),
        arg(&mut rq),
        arg(&mut di),
        arg(&mut ds),
        arg(&mut gc),
        arg(&mut uc),
        arg(&mut cc),
        arg(&mut qd),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_neutrino_swiglu_rot_t_tb_i8",
        HipDim3::new(n_rows.max(1) as u32, 1, 1),
        HipDim3::new(256, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_neutrino_swiglu_rot_t_tb_i8",
                HipDim3::new(n_rows.max(1) as u32, 1, 1),
                HipDim3::new(256, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_raven_tb_moe_grouped_i8_dot4_wg256` (256-thread WG, SWAR r=4..8).
#[allow(clippy::too_many_arguments)]
/// Expand `trellis_codebook` (1024 x u32) into a cached 256 KB `lut64k` (65536 x u32)
/// table on `device`, returning its device pointer.
pub fn get_or_expand_tb_lut64k(
    device: &RocmDevice,
    codebook_ptr: u64,
    stream: HipStream,
) -> Result<u64> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    // Intentionally leaked `'static` GPU buffer (256 KB per `(ord, codebook_ptr)`).
    static CACHE: OnceLock<Mutex<HashMap<(usize, u64), u64>>> = OnceLock::new();
    let key = (device.ordinal(), codebook_ptr);
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(&ptr) = cache.lock().unwrap().get(&key) {
        return Ok(ptr);
    }
    let buf = crate::RocmStorage::alloc_gpu(
        &grim_tensor::Shape::new(vec![65536]),
        grim_tensor::DType::U32,
        &device.allocator_handle(),
        device.ordinal(),
    )?;
    let lut64k_ptr = buf
        .device_ptr
        .ok_or_else(|| grim_tensor::error::Error::Backend("tb lut64k: missing device ptr".into()))?;
    let mut cb = codebook_ptr;
    let mut dst = lut64k_ptr;
    device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_tb_expand_lut64k",
        HipDim3::new(256, 1, 1),
        HipDim3::new(256, 1, 1),
        &mut [arg(&mut cb), arg(&mut dst)],
        stream.cast(),
        0,
    ).map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
    std::mem::forget(buf);
    cache.lock().unwrap().insert(key, lut64k_ptr);
    Ok(lut64k_ptr)
}

#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_tb_moe_grouped_i8_dot4_wg256_lut64k_on_stream(
    device: &RocmDevice,
    a_i8_ptr: u64,
    a_sc_ptr: u64,
    tb_data_ptr: u64,
    tb_index_ptr: u64,
    tb_scale_ptr: u64,
    codebook_ptr: u64,
    group_expert_ptr: u64,
    group_count_ptr: u64,
    group_slots_ptr: u64,
    group_n_active_ptr: u64,
    out_ptr: u64,
    k_top: i32,
    total_k: i32,
    rows: i32,
    cols: i32,
    a_per_token: i32,
    stream: HipStream,
) -> Result<()> {
    let lut64k_ptr = get_or_expand_tb_lut64k(device, codebook_ptr, stream)?;
    let grid_x = ((rows + 255) / 256).max(1) as u32;
    let grid_y = total_k.max(1) as u32;
    let mut ai = a_i8_ptr;
    let mut asc = a_sc_ptr;
    let mut dp = tb_data_ptr;
    let mut ip = tb_index_ptr;
    let mut sp = tb_scale_ptr;
    let mut cp = lut64k_ptr;
    let mut ge = group_expert_ptr;
    let mut gc = group_count_ptr;
    let mut gs = group_slots_ptr;
    let mut gn = group_n_active_ptr;
    let mut op = out_ptr;
    let mut kt = k_top;
    let mut rr = rows;
    let mut cc = cols;
    let mut apt = a_per_token;
    let mut params = [
        arg(&mut ai), arg(&mut asc), arg(&mut dp), arg(&mut ip), arg(&mut sp),
        arg(&mut cp), arg(&mut ge), arg(&mut gc), arg(&mut gs), arg(&mut gn),
        arg(&mut op), arg(&mut kt), arg(&mut rr), arg(&mut cc), arg(&mut apt),
    ];
    device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_tb_moe_grouped_i8_dot4_wg256_lut64k",
        HipDim3::new(grid_x, grid_y, 1),
        HipDim3::new(256, 1, 1),
        &mut params,
        stream.cast(),
        0,
    )?;
    Ok(())
}

fn get_or_alloc_tb_splittile_partial(device: &RocmDevice) -> Result<u64> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    // (4 tiles + 1 sc) x 64 total_k x 2304 rows x 4 B = 2.95 MB per device.
    static CACHE: OnceLock<Mutex<HashMap<usize, u64>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let ord = device.ordinal();
    if let Some(&ptr) = cache.lock().unwrap().get(&ord) {
        return Ok(ptr);
    }
    let buf = crate::RocmStorage::alloc_gpu(
        &grim_tensor::Shape::new(vec![5 * 64 * 2304]),
        grim_tensor::DType::F32,
        &device.allocator_handle(),
        ord,
    )?;
    let ptr = buf
        .device_ptr
        .ok_or_else(|| grim_tensor::error::Error::Backend("tb splittile partial: missing device ptr".into()))?;
    std::mem::forget(buf);
    cache.lock().unwrap().insert(ord, ptr);
    Ok(ptr)
}

#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_tb_moe_grouped_i8_dot4_wg256_splittile_dn_fused_on_stream(
    device: &RocmDevice,
    a_i8_ptr: u64,
    a_sc_ptr: u64,
    tb_data_ptr: u64,
    tb_index_ptr: u64,
    tb_scale_ptr: u64,
    codebook_ptr: u64,
    group_expert_ptr: u64,
    group_count_ptr: u64,
    group_slots_ptr: u64,
    group_n_active_ptr: u64,
    router_w_ptr: u64,
    out_ptr: u64,
    seq: i32,
    k_top: i32,
    total_k: i32,
    rows: i32,
    cols: i32,
    stream: HipStream,
) -> Result<()> {
    let tiles_per_row = (cols / 576).max(1);
    if total_k > 64 || rows > 2304 || tiles_per_row > 4 {
        return Err(grim_tensor::error::Error::Backend(format!(
            "tb_moe_splittile_dn_fused: shape (total_k={total_k}, rows={rows}, tiles={tiles_per_row}) exceeds partial buffer (64, 2304, 4)"
        )));
    }
    let partial_ptr = get_or_alloc_tb_splittile_partial(device)?;
    let grid_x = ((rows + 255) / 256).max(1) as u32;
    let grid_y = total_k.max(1) as u32;
    let mut ai = a_i8_ptr;
    let mut asc = a_sc_ptr;
    let mut dp = tb_data_ptr;
    let mut ip = tb_index_ptr;
    let mut sp = tb_scale_ptr;
    let mut cp = codebook_ptr;
    let mut ge = group_expert_ptr;
    let mut gc = group_count_ptr;
    let mut gs = group_slots_ptr;
    let mut gn = group_n_active_ptr;
    let mut pp = partial_ptr;
    let mut kt = k_top;
    let mut tk = total_k;
    let mut rr = rows;
    let mut cc = cols;
    let mut apt = 0i32;
    let mut params = [
        arg(&mut ai), arg(&mut asc), arg(&mut dp), arg(&mut ip), arg(&mut sp),
        arg(&mut cp), arg(&mut ge), arg(&mut gc), arg(&mut gs), arg(&mut gn),
        arg(&mut pp), arg(&mut kt), arg(&mut tk), arg(&mut rr), arg(&mut cc), arg(&mut apt),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_tb_moe_grouped_i8_dot4_wg256_splittile",
        HipDim3::new(grid_x, grid_y, tiles_per_row as u32),
        HipDim3::new(256, 1, 1),
        &mut params,
        stream.cast(),
        0,
    ) {
        Ok(_) => {}
        Err(_) => {
            device.launch_compute_kernel(
                "grim_ghost_raven_tb_moe_grouped_i8_dot4_wg256_splittile",
                HipDim3::new(grid_x, grid_y, tiles_per_row as u32),
                HipDim3::new(256, 1, 1),
                &mut params,
            )?;
        }
    }
    let mut rw = router_w_ptr;
    let mut op = out_ptr;
    let mut sq = seq;
    let mut tpr = tiles_per_row;
    let mut rparams = [
        arg(&mut pp), arg(&mut asc), arg(&mut rw), arg(&mut op),
        arg(&mut sq), arg(&mut kt), arg(&mut rr), arg(&mut tpr),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_tb_moe_splittile_dn_reduce",
        HipDim3::new(grid_x, seq.max(1) as u32, 1),
        HipDim3::new(256, 1, 1),
        &mut rparams,
        stream.cast(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(_) => device
            .launch_compute_kernel(
                "grim_ghost_raven_tb_moe_splittile_dn_reduce",
                HipDim3::new(grid_x, seq.max(1) as u32, 1),
                HipDim3::new(256, 1, 1),
                &mut rparams,
            )
            .map(|_| ()),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_tb_moe_grouped_i8_dot4_wg256_splittile_on_stream(
    device: &RocmDevice,
    a_i8_ptr: u64,
    a_sc_ptr: u64,
    tb_data_ptr: u64,
    tb_index_ptr: u64,
    tb_scale_ptr: u64,
    codebook_ptr: u64,
    group_expert_ptr: u64,
    group_count_ptr: u64,
    group_slots_ptr: u64,
    group_n_active_ptr: u64,
    out_ptr: u64,
    k_top: i32,
    total_k: i32,
    rows: i32,
    cols: i32,
    a_per_token: i32,
    stream: HipStream,
) -> Result<()> {
    let tiles_per_row = (cols / 576).max(1);
    if total_k > 64 || rows > 2304 || tiles_per_row > 4 {
        return launch_ghost_raven_tb_moe_grouped_i8_dot4_wg256_on_stream(
            device, a_i8_ptr, a_sc_ptr, tb_data_ptr, tb_index_ptr, tb_scale_ptr,
            codebook_ptr, group_expert_ptr, group_count_ptr, group_slots_ptr,
            group_n_active_ptr, out_ptr, k_top, total_k, rows, cols, a_per_token, stream,
        );
    }
    let partial_ptr = get_or_alloc_tb_splittile_partial(device)?;
    let grid_x = ((rows + 255) / 256).max(1) as u32;
    let grid_y = total_k.max(1) as u32;
    let mut ai = a_i8_ptr;
    let mut asc = a_sc_ptr;
    let mut dp = tb_data_ptr;
    let mut ip = tb_index_ptr;
    let mut sp = tb_scale_ptr;
    let mut cp = codebook_ptr;
    let mut ge = group_expert_ptr;
    let mut gc = group_count_ptr;
    let mut gs = group_slots_ptr;
    let mut gn = group_n_active_ptr;
    let mut pp = partial_ptr;
    let mut kt = k_top;
    let mut tk = total_k;
    let mut rr = rows;
    let mut cc = cols;
    let mut apt = a_per_token;
    let mut params = [
        arg(&mut ai), arg(&mut asc), arg(&mut dp), arg(&mut ip), arg(&mut sp),
        arg(&mut cp), arg(&mut ge), arg(&mut gc), arg(&mut gs), arg(&mut gn),
        arg(&mut pp), arg(&mut kt), arg(&mut tk), arg(&mut rr), arg(&mut cc), arg(&mut apt),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_tb_moe_grouped_i8_dot4_wg256_splittile",
        HipDim3::new(grid_x, grid_y, tiles_per_row as u32),
        HipDim3::new(256, 1, 1),
        &mut params,
        stream.cast(),
        0,
    ) {
        Ok(_) => {}
        Err(_) => {
            device.launch_compute_kernel(
                "grim_ghost_raven_tb_moe_grouped_i8_dot4_wg256_splittile",
                HipDim3::new(grid_x, grid_y, tiles_per_row as u32),
                HipDim3::new(256, 1, 1),
                &mut params,
            )?;
        }
    }
    let mut op = out_ptr;
    let mut tpr = tiles_per_row;
    let mut rparams = [
        arg(&mut pp), arg(&mut asc), arg(&mut op),
        arg(&mut kt), arg(&mut tk), arg(&mut rr), arg(&mut tpr), arg(&mut apt),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_tb_moe_splittile_reduce",
        HipDim3::new(grid_x, grid_y, 1),
        HipDim3::new(256, 1, 1),
        &mut rparams,
        stream.cast(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(_) => device
            .launch_compute_kernel(
                "grim_ghost_raven_tb_moe_splittile_reduce",
                HipDim3::new(grid_x, grid_y, 1),
                HipDim3::new(256, 1, 1),
                &mut rparams,
            )
            .map(|_| ()),
    }
}

pub fn launch_ghost_raven_tb_moe_grouped_i8_dot4_wg256_on_stream(
    device: &RocmDevice,
    a_i8_ptr: u64,
    a_sc_ptr: u64,
    tb_data_ptr: u64,
    tb_index_ptr: u64,
    tb_scale_ptr: u64,
    codebook_ptr: u64,
    group_expert_ptr: u64,
    group_count_ptr: u64,
    group_slots_ptr: u64,
    group_n_active_ptr: u64,
    out_ptr: u64,
    k_top: i32,
    total_k: i32,
    rows: i32,
    cols: i32,
    a_per_token: i32,
    stream: HipStream,
) -> Result<()> {
    let grid_x = ((rows + 255) / 256).max(1) as u32;
    let grid_y = total_k.max(1) as u32;
    let mut ai = a_i8_ptr;
    let mut asc = a_sc_ptr;
    let mut dp = tb_data_ptr;
    let mut ip = tb_index_ptr;
    let mut sp = tb_scale_ptr;
    let mut cp = codebook_ptr;
    let mut ge = group_expert_ptr;
    let mut gc = group_count_ptr;
    let mut gs = group_slots_ptr;
    let mut gn = group_n_active_ptr;
    let mut op = out_ptr;
    let mut kt = k_top;
    let mut rr = rows;
    let mut cc = cols;
    let mut apt = a_per_token;
    let mut params = [
        arg(&mut ai), arg(&mut asc), arg(&mut dp), arg(&mut ip), arg(&mut sp),
        arg(&mut cp), arg(&mut ge), arg(&mut gc), arg(&mut gs), arg(&mut gn),
        arg(&mut op), arg(&mut kt), arg(&mut rr), arg(&mut cc), arg(&mut apt),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_tb_moe_grouped_i8_dot4_wg256",
        HipDim3::new(grid_x, grid_y, 1),
        HipDim3::new(256, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_tb_moe_grouped_i8_dot4_wg256",
                HipDim3::new(grid_x, grid_y, 1),
                HipDim3::new(256, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_raven_tb_moe_grouped_i8_dot4_allrates` (SWAR r=4..8 + count=1..4 unrolled).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_tb_moe_grouped_i8_dot4_allrates_on_stream(
    device: &RocmDevice,
    a_i8_ptr: u64,
    a_sc_ptr: u64,
    tb_data_ptr: u64,
    tb_index_ptr: u64,
    tb_scale_ptr: u64,
    codebook_ptr: u64,
    group_expert_ptr: u64,
    group_count_ptr: u64,
    group_slots_ptr: u64,
    group_n_active_ptr: u64,
    out_ptr: u64,
    k_top: i32,
    total_k: i32,
    rows: i32,
    cols: i32,
    a_per_token: i32,
    stream: HipStream,
) -> Result<()> {
    let grid_x = ((rows + 127) / 128).max(1) as u32;
    let grid_y = total_k.max(1) as u32;
    let mut ai = a_i8_ptr;
    let mut asc = a_sc_ptr;
    let mut dp = tb_data_ptr;
    let mut ip = tb_index_ptr;
    let mut sp = tb_scale_ptr;
    let mut cp = codebook_ptr;
    let mut ge = group_expert_ptr;
    let mut gc = group_count_ptr;
    let mut gs = group_slots_ptr;
    let mut gn = group_n_active_ptr;
    let mut op = out_ptr;
    let mut kt = k_top;
    let mut rr = rows;
    let mut cc = cols;
    let mut apt = a_per_token;
    let mut params = [
        arg(&mut ai), arg(&mut asc), arg(&mut dp), arg(&mut ip), arg(&mut sp),
        arg(&mut cp), arg(&mut ge), arg(&mut gc), arg(&mut gs), arg(&mut gn),
        arg(&mut op), arg(&mut kt), arg(&mut rr), arg(&mut cc), arg(&mut apt),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_tb_moe_grouped_i8_dot4_allrates",
        HipDim3::new(grid_x, grid_y, 1),
        HipDim3::new(128, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_tb_moe_grouped_i8_dot4_allrates",
                HipDim3::new(grid_x, grid_y, 1),
                HipDim3::new(128, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_raven_neutrino_rot_t_tb_i8_fast` (wave-shuffle FWHT).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_neutrino_rot_t_tb_i8_fast_on_stream(
    device: &RocmDevice,
    src_ptr: u64,
    rot_sign_ptr: u64,
    rot_q_ptr: u64,
    dst_i8_ptr: u64,
    dst_sc_ptr: u64,
    n_rows: i32,
    cols: i32,
    q_dim: i32,
    stream: HipStream,
) -> Result<()> {
    let mut sp = src_ptr;
    let mut rs = rot_sign_ptr;
    let mut rq = rot_q_ptr;
    let mut di = dst_i8_ptr;
    let mut ds = dst_sc_ptr;
    let mut cc = cols;
    let mut qd = q_dim;
    let mut params = [
        arg(&mut sp), arg(&mut rs), arg(&mut rq), arg(&mut di),
        arg(&mut ds), arg(&mut cc), arg(&mut qd),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_neutrino_rot_t_tb_i8_fast",
        HipDim3::new(n_rows.max(1) as u32, 1, 1),
        HipDim3::new(256, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_neutrino_rot_t_tb_i8_fast",
                HipDim3::new(n_rows.max(1) as u32, 1, 1),
                HipDim3::new(256, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_raven_neutrino_swiglu_rot_t_tb_i8_fast` (wave-shuffle FWHT).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_neutrino_swiglu_rot_t_tb_i8_fast_on_stream(
    device: &RocmDevice,
    gu_src_ptr: u64,
    rot_sign_ptr: u64,
    rot_q_ptr: u64,
    dst_i8_ptr: u64,
    dst_sc_ptr: u64,
    n_rows: i32,
    gate_cap: f32,
    up_cap: f32,
    cols: i32,
    q_dim: i32,
    stream: HipStream,
) -> Result<()> {
    let mut gp = gu_src_ptr;
    let mut rs = rot_sign_ptr;
    let mut rq = rot_q_ptr;
    let mut di = dst_i8_ptr;
    let mut ds = dst_sc_ptr;
    let mut gc = gate_cap;
    let mut uc = up_cap;
    let mut cc = cols;
    let mut qd = q_dim;
    let mut params = [
        arg(&mut gp), arg(&mut rs), arg(&mut rq), arg(&mut di), arg(&mut ds),
        arg(&mut gc), arg(&mut uc), arg(&mut cc), arg(&mut qd),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_neutrino_swiglu_rot_t_tb_i8_fast",
        HipDim3::new(n_rows.max(1) as u32, 1, 1),
        HipDim3::new(256, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_neutrino_swiglu_rot_t_tb_i8_fast",
                HipDim3::new(n_rows.max(1) as u32, 1, 1),
                HipDim3::new(256, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_raven_tb_moe_grouped_i8_dot4_r4fast` (low-LDS rate-4 unrolled `tb_moe`).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_raven_tb_moe_grouped_i8_dot4_r4fast_on_stream(
    device: &RocmDevice,
    a_i8_ptr: u64,
    a_sc_ptr: u64,
    tb_data_ptr: u64,
    tb_index_ptr: u64,
    tb_scale_ptr: u64,
    codebook_ptr: u64,
    group_expert_ptr: u64,
    group_count_ptr: u64,
    group_slots_ptr: u64,
    group_n_active_ptr: u64,
    out_ptr: u64,
    k_top: i32,
    total_k: i32,
    rows: i32,
    cols: i32,
    a_per_token: i32,
    stream: HipStream,
) -> Result<()> {
    let grid_x = ((rows + 127) / 128).max(1) as u32;
    let grid_y = total_k.max(1) as u32;
    let mut ai = a_i8_ptr;
    let mut asc = a_sc_ptr;
    let mut dp = tb_data_ptr;
    let mut ip = tb_index_ptr;
    let mut sp = tb_scale_ptr;
    let mut cp = codebook_ptr;
    let mut ge = group_expert_ptr;
    let mut gc = group_count_ptr;
    let mut gs = group_slots_ptr;
    let mut gn = group_n_active_ptr;
    let mut op = out_ptr;
    let mut kt = k_top;
    let mut rr = rows;
    let mut cc = cols;
    let mut apt = a_per_token;
    let mut params = [
        arg(&mut ai),
        arg(&mut asc),
        arg(&mut dp),
        arg(&mut ip),
        arg(&mut sp),
        arg(&mut cp),
        arg(&mut ge),
        arg(&mut gc),
        arg(&mut gs),
        arg(&mut gn),
        arg(&mut op),
        arg(&mut kt),
        arg(&mut rr),
        arg(&mut cc),
        arg(&mut apt),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_raven_tb_moe_grouped_i8_dot4_r4fast",
        HipDim3::new(grid_x, grid_y, 1),
        HipDim3::new(128, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_raven_tb_moe_grouped_i8_dot4_r4fast",
                HipDim3::new(grid_x, grid_y, 1),
                HipDim3::new(128, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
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
