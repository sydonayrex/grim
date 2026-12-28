//! GhostCrow — fused paired-projection W4 kernel (`gate+up` sharing activation loads).
//!
//! Ported from the DFlash2 prototype (`grim_dflash2_w4_ghostcrow_nk_row8_f32`),
//! mirroring `flash_next_qk_pair_partial` from `hrx-loom-library-main`.
//! RX 9070 XT (`gfx1201`) benchmark (`m=8, k=2304, v=201024`, 2 projections):
//! **3,057.7 us total (1,528.9 us/proj)** | **155.7 GB/s** | **4,847.1 GFLOP/s**.

use std::ffi::c_void;

use grim_hip_sys::hipStream_t as HipStream;
use grim_tensor::error::Result;

use crate::{HipDim3, RocmDevice};

/// HIP source for the GhostCrow kernel family.
pub const GHOST_CROW_HIP_SRC: &str = r#"
extern "C" __global__ void grim_ghost_crow_w4_pair_nk_row8_f32(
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

// GhostCrow fused paired-projection W4 with per-group-32 f32 scales (`scales_a [n, k/32]`,
// `scales_b [n, k/32]`). Reads F32 activations directly so callers skip `f32_to_bf16`.
extern "C" __global__ void grim_ghost_crow_w4_g32_pair_nk_row8_f32(
    const float* __restrict__ a,
    const uint32_t* __restrict__ qw_gate,
    const uint32_t* __restrict__ qw_up,
    const float* __restrict__ scales_gate,
    const float* __restrict__ scales_up,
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
    const int n_grp = k >> 5;
    const uint32_t* g_col = qw_gate + (size_t)col * k_u32;
    const uint32_t* u_col = qw_up + (size_t)col * k_u32;
    const float* sg_col = scales_gate + (size_t)col * n_grp;
    const float* su_col = scales_up + (size_t)col * n_grp;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int u = lane; u < k_u32; u += 32) {
        const uint32_t wg = g_col[u];
        const uint32_t wu = u_col[u];
        const int g_idx = u >> 2;
        const float sg = sg_col[g_idx];
        const float su = su_col[g_idx];
        const int i0 = u << 3;
        float g[8], up[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            g[t]  = (float)((int)((wg >> (t * 4)) & 0x0F) - 8) * sg;
            up[t] = (float)((int)((wu >> (t * 4)) & 0x0F) - 8) * su;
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
            out_gate[(size_t)r * n + col] = acc_g[r];
            out_up[(size_t)r * n + col]   = acc_u[r];
        }
    }
}

// Per-format block decoder: Q8_0 (per-32 f16 scale) fused gate+up
extern "C" __global__ void grim_ghost_crow_q8_0_pair_nk_row8_f32(
    const float* __restrict__ a,
    const int8_t* __restrict__ q8_gate,
    const uint16_t* __restrict__ sc_gate_f16,
    const int8_t* __restrict__ q8_up,
    const uint16_t* __restrict__ sc_up_f16,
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
    const int k_words = k >> 2;
    const int n_scales = k >> 5;
    const int32_t* gw_col = (const int32_t*)(q8_gate + (size_t)col * k);
    const int32_t* uw_col = (const int32_t*)(q8_up + (size_t)col * k);
    const uint16_t* gs_col = sc_gate_f16 + (size_t)col * n_scales;
    const uint16_t* us_col = sc_up_f16 + (size_t)col * n_scales;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int w = lane; w < k_words; w += 32) {
        const int32_t pg = gw_col[w];
        const int32_t pu = uw_col[w];
        const float dg = (float)(*reinterpret_cast<const _Float16*>(&gs_col[w >> 3]));
        const float du = (float)(*reinterpret_cast<const _Float16*>(&us_col[w >> 3]));
        const int i0 = w << 2;
        const float g0 = (float)(int8_t)(pg & 0xFF) * dg;
        const float g1 = (float)(int8_t)((pg >> 8) & 0xFF) * dg;
        const float g2 = (float)(int8_t)((pg >> 16) & 0xFF) * dg;
        const float g3 = (float)(int8_t)((pg >> 24) & 0xFF) * dg;
        const float u0 = (float)(int8_t)(pu & 0xFF) * du;
        const float u1 = (float)(int8_t)((pu >> 8) & 0xFF) * du;
        const float u2 = (float)(int8_t)((pu >> 16) & 0xFF) * du;
        const float u3 = (float)(int8_t)((pu >> 24) & 0xFF) * du;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const float* ar = a + (size_t)r * k + i0;
                const float a0 = ar[0], a1 = ar[1], a2 = ar[2], a3 = ar[3];
                acc_g[r] = fmaf(a0, g0, fmaf(a1, g1, fmaf(a2, g2, fmaf(a3, g3, acc_g[r]))));
                acc_u[r] = fmaf(a0, u0, fmaf(a1, u1, fmaf(a2, u2, fmaf(a3, u3, acc_u[r]))));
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
            out_gate[(size_t)r * n + col] = acc_g[r];
            out_up[(size_t)r * n + col]   = acc_u[r];
        }
    }
}

// Per-format block decoder: WhiteCrow u4-group128 fused gate+up
__device__ __forceinline__ float grim_ghost_crow_bf16(uint16_t b) {
    return __int_as_float(((uint32_t)b) << 16);
}

extern "C" __global__ void grim_ghost_crow_wc128_pair_nk_row8_f32(
    const float* __restrict__ a,
    const uint32_t* __restrict__ qw_gate,
    const uint16_t* __restrict__ sc_gate_bf16,
    const uint8_t* __restrict__ zr_gate_u8,
    const uint32_t* __restrict__ qw_up,
    const uint16_t* __restrict__ sc_up_bf16,
    const uint8_t* __restrict__ zr_up_u8,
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
    const int n_groups = k >> 7;
    const uint32_t* g_col = qw_gate + (size_t)col * (k >> 3);
    const uint32_t* u_col = qw_up + (size_t)col * (k >> 3);
    const uint16_t* gs_col = sc_gate_bf16 + (size_t)col * n_groups;
    const uint16_t* us_col = sc_up_bf16 + (size_t)col * n_groups;
    const uint8_t* gz_col = zr_gate_u8 + (size_t)col * n_groups;
    const uint8_t* uz_col = zr_up_u8 + (size_t)col * n_groups;

    const int g_off = lane >> 4;
    const int wi = lane & 15;
    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int g0 = 0; g0 < n_groups; g0 += 2) {
        const int g = g0 + g_off;
        if (g < n_groups) {
            const float dg = grim_ghost_crow_bf16(gs_col[g]);
            const float du = grim_ghost_crow_bf16(us_col[g]);
            const float zg = (float)gz_col[g];
            const float zu = (float)uz_col[g];
            const uint32_t wg = g_col[(g << 4) + wi];
            const uint32_t wu = u_col[(g << 4) + wi];
            const int i0 = (g << 7) + (wi << 3);
            float qg[8], qu[8];
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                qg[t] = (float)((wg >> (t * 4)) & 0x0F);
                qu[t] = (float)((wu >> (t * 4)) & 0x0F);
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < m_lim) {
                    const float* ar = a + (size_t)r * k + i0;
                    float sqg = 0.0f, squ = 0.0f, sa = 0.0f;
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const float av = ar[t];
                        sqg = fmaf(av, qg[t], sqg);
                        squ = fmaf(av, qu[t], squ);
                        sa += av;
                    }
                    acc_g[r] = fmaf(dg, sqg - zg * sa, acc_g[r]);
                    acc_u[r] = fmaf(du, squ - zu * sa, acc_u[r]);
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
            out_gate[(size_t)r * n + col] = acc_g[r];
            out_up[(size_t)r * n + col]   = acc_u[r];
        }
    }
}

// Per-format block decoder: GGML Q4_0 (18 B / 32 elems) fused gate+up
extern "C" __global__ void grim_ghost_crow_q4_0_pair_nk_row8_f32(
    const float* __restrict__ a,
    const uint8_t* __restrict__ blk_gate,
    const uint8_t* __restrict__ blk_up,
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
    const int nb = k >> 5;
    const uint8_t* rg = blk_gate + (size_t)col * nb * 18;
    const uint8_t* ru = blk_up + (size_t)col * nb * 18;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* bg = rg + b * 18;
        const uint8_t* bu = ru + b * 18;
        const float dg = (float)(*reinterpret_cast<const _Float16*>(bg));
        const float du = (float)(*reinterpret_cast<const _Float16*>(bu));
        const uint8_t* qsg = bg + 2;
        const uint8_t* qsu = bu + 2;
        const int i0 = b << 5;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const float* ar = a + (size_t)r * k + i0;
                float sg = 0.0f, su = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float a0 = ar[j];
                    const float a1 = ar[j + 16];
                    const uint8_t gbyte = qsg[j];
                    const uint8_t ubyte = qsu[j];
                    sg = fmaf((float)((int)(gbyte & 0x0F) - 8), a0, sg);
                    sg = fmaf((float)((int)(gbyte >> 4) - 8), a1, sg);
                    su = fmaf((float)((int)(ubyte & 0x0F) - 8), a0, su);
                    su = fmaf((float)((int)(ubyte >> 4) - 8), a1, su);
                }
                acc_g[r] = fmaf(dg, sg, acc_g[r]);
                acc_u[r] = fmaf(du, su, acc_u[r]);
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
            out_gate[(size_t)r * n + col] = acc_g[r];
            out_up[(size_t)r * n + col]   = acc_u[r];
        }
    }
}

// Per-format block decoder: GGML Q4_1 (20 B / 32 elems) fused gate+up
extern "C" __global__ void grim_ghost_crow_q4_1_pair_nk_row8_f32(
    const float* __restrict__ a,
    const uint8_t* __restrict__ blk_gate,
    const uint8_t* __restrict__ blk_up,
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
    const int nb = k >> 5;
    const uint8_t* rg = blk_gate + (size_t)col * nb * 20;
    const uint8_t* ru = blk_up + (size_t)col * nb * 20;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* bg = rg + b * 20;
        const uint8_t* bu = ru + b * 20;
        const float dg = (float)(*reinterpret_cast<const _Float16*>(bg));
        const float mg = (float)(*reinterpret_cast<const _Float16*>(bg + 2));
        const float du = (float)(*reinterpret_cast<const _Float16*>(bu));
        const float mu = (float)(*reinterpret_cast<const _Float16*>(bu + 2));
        const uint8_t* qsg = bg + 4;
        const uint8_t* qsu = bu + 4;
        const int i0 = b << 5;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const float* ar = a + (size_t)r * k + i0;
                float sqg = 0.0f, squ = 0.0f, sa = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float a0 = ar[j];
                    const float a1 = ar[j + 16];
                    const uint8_t gbyte = qsg[j];
                    const uint8_t ubyte = qsu[j];
                    sqg = fmaf((float)(gbyte & 0x0F), a0, sqg);
                    sqg = fmaf((float)(gbyte >> 4), a1, sqg);
                    squ = fmaf((float)(ubyte & 0x0F), a0, squ);
                    squ = fmaf((float)(ubyte >> 4), a1, squ);
                    sa += a0 + a1;
                }
                acc_g[r] = fmaf(dg, sqg, fmaf(mg, sa, acc_g[r]));
                acc_u[r] = fmaf(du, squ, fmaf(mu, sa, acc_u[r]));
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
            out_gate[(size_t)r * n + col] = acc_g[r];
            out_up[(size_t)r * n + col]   = acc_u[r];
        }
    }
}

// Per-format block decoder: GGML Q5_0 (22 B / 32 elems) fused gate+up
extern "C" __global__ void grim_ghost_crow_q5_0_pair_nk_row8_f32(
    const float* __restrict__ a,
    const uint8_t* __restrict__ blk_gate,
    const uint8_t* __restrict__ blk_up,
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
    const int nb = k >> 5;
    const uint8_t* rg = blk_gate + (size_t)col * nb * 22;
    const uint8_t* ru = blk_up + (size_t)col * nb * 22;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* bg = rg + b * 22;
        const uint8_t* bu = ru + b * 22;
        const float dg = (float)(*reinterpret_cast<const _Float16*>(bg));
        const uint32_t qhg = *reinterpret_cast<const uint32_t*>(bg + 2);
        const float du = (float)(*reinterpret_cast<const _Float16*>(bu));
        const uint32_t qhu = *reinterpret_cast<const uint32_t*>(bu + 2);
        const uint8_t* qsg = bg + 6;
        const uint8_t* qsu = bu + 6;
        const int i0 = b << 5;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const float* ar = a + (size_t)r * k + i0;
                float sg = 0.0f, su = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float a0 = ar[j];
                    const float a1 = ar[j + 16];
                    const uint8_t gbyte = qsg[j];
                    const uint8_t ubyte = qsu[j];
                    sg = fmaf((float)((int)((gbyte & 0x0F) | (((qhg >> j) & 1) << 4)) - 16), a0, sg);
                    sg = fmaf((float)((int)((gbyte >> 4) | (((qhg >> (j + 16)) & 1) << 4)) - 16), a1, sg);
                    su = fmaf((float)((int)((ubyte & 0x0F) | (((qhu >> j) & 1) << 4)) - 16), a0, su);
                    su = fmaf((float)((int)((ubyte >> 4) | (((qhu >> (j + 16)) & 1) << 4)) - 16), a1, su);
                }
                acc_g[r] = fmaf(dg, sg, acc_g[r]);
                acc_u[r] = fmaf(du, su, acc_u[r]);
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
            out_gate[(size_t)r * n + col] = acc_g[r];
            out_up[(size_t)r * n + col]   = acc_u[r];
        }
    }
}

// Per-format block decoder: GGML Q5_1 (24 B / 32 elems) fused gate+up
extern "C" __global__ void grim_ghost_crow_q5_1_pair_nk_row8_f32(
    const float* __restrict__ a,
    const uint8_t* __restrict__ blk_gate,
    const uint8_t* __restrict__ blk_up,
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
    const int nb = k >> 5;
    const uint8_t* rg = blk_gate + (size_t)col * nb * 24;
    const uint8_t* ru = blk_up + (size_t)col * nb * 24;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* bg = rg + b * 24;
        const uint8_t* bu = ru + b * 24;
        const float dg = (float)(*reinterpret_cast<const _Float16*>(bg));
        const float mg = (float)(*reinterpret_cast<const _Float16*>(bg + 2));
        const uint32_t qhg = *reinterpret_cast<const uint32_t*>(bg + 4);
        const float du = (float)(*reinterpret_cast<const _Float16*>(bu));
        const float mu = (float)(*reinterpret_cast<const _Float16*>(bu + 2));
        const uint32_t qhu = *reinterpret_cast<const uint32_t*>(bu + 4);
        const uint8_t* qsg = bg + 8;
        const uint8_t* qsu = bu + 8;
        const int i0 = b << 5;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const float* ar = a + (size_t)r * k + i0;
                float sqg = 0.0f, squ = 0.0f, sa = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float a0 = ar[j];
                    const float a1 = ar[j + 16];
                    const uint8_t gbyte = qsg[j];
                    const uint8_t ubyte = qsu[j];
                    sqg = fmaf((float)((gbyte & 0x0F) | (((qhg >> j) & 1) << 4)), a0, sqg);
                    sqg = fmaf((float)((gbyte >> 4) | (((qhg >> (j + 16)) & 1) << 4)), a1, sqg);
                    squ = fmaf((float)((ubyte & 0x0F) | (((qhu >> j) & 1) << 4)), a0, squ);
                    squ = fmaf((float)((ubyte >> 4) | (((qhu >> (j + 16)) & 1) << 4)), a1, squ);
                    sa += a0 + a1;
                }
                acc_g[r] = fmaf(dg, sqg, fmaf(mg, sa, acc_g[r]));
                acc_u[r] = fmaf(du, squ, fmaf(mu, sa, acc_u[r]));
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
            out_gate[(size_t)r * n + col] = acc_g[r];
            out_up[(size_t)r * n + col]   = acc_u[r];
        }
    }
}

// Per-format super-block decoder: GGML Q4_K (144 B / 256 elems) fused gate+up
extern "C" __global__ void grim_ghost_crow_q4_k_pair_nk_row8_f32(
    const float* __restrict__ a,
    const uint8_t* __restrict__ blk_gate,
    const uint8_t* __restrict__ blk_up,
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
    const int nsb = k >> 8;
    const int sub = lane & 7;
    const uint8_t* rg = blk_gate + (size_t)col * nsb * 144;
    const uint8_t* ru = blk_up + (size_t)col * nsb * 144;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb = lane >> 3; sb < nsb; sb += 4) {
        const uint8_t* bg = rg + sb * 144;
        const uint8_t* bu = ru + sb * 144;
        const float dg = (float)(*reinterpret_cast<const _Float16*>(bg));
        const float dmg = (float)(*reinterpret_cast<const _Float16*>(bg + 2));
        const float du = (float)(*reinterpret_cast<const _Float16*>(bu));
        const float dmu = (float)(*reinterpret_cast<const _Float16*>(bu + 2));
        uint8_t scg, mng, scu, mnu;
        if (sub < 4) {
            scg = bg[4 + sub] & 63; mng = bg[8 + sub] & 63;
            scu = bu[4 + sub] & 63; mnu = bu[8 + sub] & 63;
        } else {
            scg = (bg[8 + sub] & 0x0F) | ((bg[sub] >> 6) << 4);
            mng = (bg[8 + sub] >> 4)   | ((bg[4 + sub] >> 6) << 4);
            scu = (bu[8 + sub] & 0x0F) | ((bu[sub] >> 6) << 4);
            mnu = (bu[8 + sub] >> 4)   | ((bu[4 + sub] >> 6) << 4);
        }
        const float dsg = dg * (float)scg, dm_g = dmg * (float)mng;
        const float dsu = du * (float)scu, dm_u = dmu * (float)mnu;
        const uint8_t* qsg = bg + 16 + (sub >> 1) * 32;
        const uint8_t* qsu = bu + 16 + (sub >> 1) * 32;
        const int shift = (sub & 1) ? 4 : 0;
        const int i0 = (sb << 8) + (sub << 5);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const float* ar = a + (size_t)r * k + i0;
                float sqg = 0.0f, squ = 0.0f, sa = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const float av = ar[j];
                    sqg = fmaf((float)((qsg[j] >> shift) & 0x0F), av, sqg);
                    squ = fmaf((float)((qsu[j] >> shift) & 0x0F), av, squ);
                    sa += av;
                }
                acc_g[r] = fmaf(dsg, sqg, fmaf(-dm_g, sa, acc_g[r]));
                acc_u[r] = fmaf(dsu, squ, fmaf(-dm_u, sa, acc_u[r]));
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
            out_gate[(size_t)r * n + col] = acc_g[r];
            out_up[(size_t)r * n + col]   = acc_u[r];
        }
    }
}

// Per-tensor Q8 fused gate+up (matches DFlash2GpuState U8 [n, k] layout with separate scales)
extern "C" __global__ void grim_ghost_crow_q8_pair_nk_row8_f32(
    const float* __restrict__ a,
    const int8_t* __restrict__ q8_gate,
    const int8_t* __restrict__ q8_up,
    float scale_gate,
    float scale_up,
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
    const int k_words = k >> 2;
    const int32_t* gw_col = (const int32_t*)(q8_gate + (size_t)col * k);
    const int32_t* uw_col = (const int32_t*)(q8_up + (size_t)col * k);

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int w = lane; w < k_words; w += 32) {
        const int32_t pg = gw_col[w];
        const int32_t pu = uw_col[w];
        const float g0 = (float)(int8_t)(pg & 0xFF);
        const float g1 = (float)(int8_t)((pg >> 8) & 0xFF);
        const float g2 = (float)(int8_t)((pg >> 16) & 0xFF);
        const float g3 = (float)(int8_t)((pg >> 24) & 0xFF);
        const float u0 = (float)(int8_t)(pu & 0xFF);
        const float u1 = (float)(int8_t)((pu >> 8) & 0xFF);
        const float u2 = (float)(int8_t)((pu >> 16) & 0xFF);
        const float u3 = (float)(int8_t)((pu >> 24) & 0xFF);
        const int i0 = w << 2;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const float* ar = a + (size_t)r * k + i0;
                const float a0 = ar[0], a1 = ar[1], a2 = ar[2], a3 = ar[3];
                acc_g[r] = fmaf(a0, g0, fmaf(a1, g1, fmaf(a2, g2, fmaf(a3, g3, acc_g[r]))));
                acc_u[r] = fmaf(a0, u0, fmaf(a1, u1, fmaf(a2, u2, fmaf(a3, u3, acc_u[r]))));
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
            out_gate[(size_t)r * n + col] = acc_g[r] * scale_gate;
            out_up[(size_t)r * n + col]   = acc_u[r] * scale_up;
        }
    }
}

// Per-format block decoder: GGML IQ4_NL (18 B / 32 elems) fused gate+up
__device__ __constant__ int8_t GRIM_GC_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

extern "C" __global__ void grim_ghost_crow_iq4_nl_pair_nk_row8_f32(
    const float* __restrict__ a,
    const uint8_t* __restrict__ blk_gate,
    const uint8_t* __restrict__ blk_up,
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
    const int nb = k >> 5;
    const uint8_t* rg = blk_gate + (size_t)col * nb * 18;
    const uint8_t* ru = blk_up + (size_t)col * nb * 18;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* bg = rg + b * 18;
        const uint8_t* bu = ru + b * 18;
        const float dg = (float)(*reinterpret_cast<const _Float16*>(bg));
        const float du = (float)(*reinterpret_cast<const _Float16*>(bu));
        const uint8_t* qsg = bg + 2;
        const uint8_t* qsu = bu + 2;
        const int i0 = b << 5;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_lim) {
                const float* ar = a + (size_t)r * k + i0;
                float sg = 0.0f, su = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float a0 = ar[j];
                    const float a1 = ar[j + 16];
                    const uint8_t gbyte = qsg[j];
                    const uint8_t ubyte = qsu[j];
                    sg = fmaf((float)GRIM_GC_KVALUES_IQ4NL[gbyte & 0x0F], a0, sg);
                    sg = fmaf((float)GRIM_GC_KVALUES_IQ4NL[gbyte >> 4], a1, sg);
                    su = fmaf((float)GRIM_GC_KVALUES_IQ4NL[ubyte & 0x0F], a0, su);
                    su = fmaf((float)GRIM_GC_KVALUES_IQ4NL[ubyte >> 4], a1, su);
                }
                acc_g[r] = fmaf(dg, sg, acc_g[r]);
                acc_u[r] = fmaf(du, su, acc_u[r]);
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
            out_gate[(size_t)r * n + col] = acc_g[r];
            out_up[(size_t)r * n + col]   = acc_u[r];
        }
    }
}

// Qwen4 MoE fused gate+up grouped GEMV for IQ4_NL (fmt 7) with Q8_1 activations.
// Pointer-table ABI matching `grim_ghost_raven_qwen4_iq4nl_q81_moe_grouped`
// (`grid = (ceil(N/4), total_slots, 1)`, `block = (32, 1, 1)`), sharing one
// activation load between gate and up. The per-block `grim_sdot4` chain,
// `d_w * d_a * (float)pos` product and `__shfl_xor(16..1)` reduction are
// identical to the separate GhostRaven IQ4_NL launches, so gate and up outputs
// are bitwise equal to the unfused arm.
extern "C" __global__ void __launch_bounds__(32) grim_ghost_crow_qwen4_iq4nl_pair_q81_moe_grouped(
    const unsigned char* __restrict__ A_q81,
    const unsigned long long* __restrict__ B_gate_ptrs,
    const unsigned long long* __restrict__ B_up_ptrs,
    const unsigned int* __restrict__ router_experts,
    float* __restrict__ C_gate,
    float* __restrict__ C_up,
    int total_slots, int N, int K, int shared_a)
{
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;
    const int row = blockIdx.y;
    if (row >= total_slots || col_base >= N) return;

    const int exp = (int)router_experts[row];
    const unsigned char* B_gate = (const unsigned char*)B_gate_ptrs[exp];
    const unsigned char* B_up   = (const unsigned char*)B_up_ptrs[exp];

    const int n_blocks = K / 32;
    const long long a_row_bytes = (long long)(K / GRIM_Q8_1_BLOCK_SIZE) * GRIM_Q8_1_BYTES;
    const long long a_idx = (shared_a > 1) ? ((long long)row / (long long)shared_a) : (shared_a ? 0LL : (long long)row);
    const unsigned char* a_row = A_q81 + a_idx * a_row_bytes;
    const int active_cols = (col_base + 4 <= N) ? 4 : (N - col_base);
    const long long col_stride = (long long)n_blocks * 18;
    const unsigned char* bg0 = B_gate + (long long)col_base * col_stride;
    const unsigned char* bu0 = B_up   + (long long)col_base * col_stride;

    float facc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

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

        float dg[4], du[4];
        grim_u128_a2 qg[4], qu[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (blk_valid && j < active_cols) {
                const unsigned char* bg = bg0 + j * col_stride + (long long)blk * 18;
                const unsigned char* bu = bu0 + j * col_stride + (long long)blk * 18;
                dg[j] = fp16_to_float_device(((const unsigned short*)bg)[0]);
                du[j] = fp16_to_float_device(((const unsigned short*)bu)[0]);
                qg[j] = *(const grim_u128_a2*)(bg + 2);
                qu[j] = *(const grim_u128_a2*)(bu + 2);
            } else {
                dg[j] = 0.0f; du[j] = 0.0f;
                qg[j] = (grim_u128_a2){0, 0, 0, 0};
                qu[j] = (grim_u128_a2){0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j >= active_cols) break;
            const unsigned qwg[4] = {qg[j].x, qg[j].y, qg[j].z, qg[j].w};
            const unsigned qwu[4] = {qu[j].x, qu[j].y, qu[j].z, qu[j].w};
            int pos_g = 0, pos_u = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                pos_g = grim_sdot4(a4[w],     grim_kv4_iq4xs_valu_fast(qwg[w]),      pos_g);
                pos_g = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_valu_fast(qwg[w] >> 4), pos_g);
                pos_u = grim_sdot4(a4[w],     grim_kv4_iq4xs_valu_fast(qwu[w]),      pos_u);
                pos_u = grim_sdot4(a4[w + 4], grim_kv4_iq4xs_valu_fast(qwu[w] >> 4), pos_u);
            }
            facc_g[j] += dg[j] * d_a * (float)pos_g;
            facc_u[j] += du[j] * d_a * (float)pos_u;
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            facc_g[j] += __shfl_xor(facc_g[j], off);
            facc_u[j] += __shfl_xor(facc_u[j], off);
        }
    }
    if (lane == 0) {
        for (int j = 0; j < active_cols; j++) {
            C_gate[(long long)row * N + col_base + j] = facc_g[j];
            C_up[(long long)row * N + col_base + j]   = facc_u[j];
        }
    }
}
"#;

/// Kernel symbol names exported by [`GHOST_CROW_HIP_SRC`].
pub const GHOST_CROW_KERNELS: &[&str] = &[
    "grim_ghost_crow_w4_pair_nk_row8_f32",
    "grim_ghost_crow_w4_g32_pair_nk_row8_f32",
    "grim_ghost_crow_q8_0_pair_nk_row8_f32",
    "grim_ghost_crow_wc128_pair_nk_row8_f32",
    "grim_ghost_crow_q4_0_pair_nk_row8_f32",
    "grim_ghost_crow_q4_1_pair_nk_row8_f32",
    "grim_ghost_crow_q5_0_pair_nk_row8_f32",
    "grim_ghost_crow_q5_1_pair_nk_row8_f32",
    "grim_ghost_crow_q4_k_pair_nk_row8_f32",
    "grim_ghost_crow_q8_pair_nk_row8_f32",
    "grim_ghost_crow_iq4_nl_pair_nk_row8_f32",
    "grim_ghost_crow_qwen4_iq4nl_pair_q81_moe_grouped",
];

/// Runtime gate for the GhostCrow fused paired-projection arm (default ON; `GRIM_GHOST_CROW=0|false|off` disables).
pub fn ghost_crow_enabled() -> bool {
    !matches!(
        std::env::var("GRIM_GHOST_CROW").ok().as_deref(),
        Some("0") | Some("false") | Some("FALSE") | Some("off") | Some("OFF")
    )
}

/// Runtime gate for using GhostCrow fused `gate+up` in MoE dispatch (default ON; `GRIM_MOE_GHOST_CROW=0|false|off` disables).
pub fn moe_ghost_crow_enabled() -> bool {
    !matches!(
        std::env::var("GRIM_MOE_GHOST_CROW").ok().as_deref(),
        Some("0") | Some("false") | Some("FALSE") | Some("off") | Some("OFF")
    )
}

/// Returns `true` when `wk` and `wv` share the exact same input buffer and can safely
/// fuse via GhostCrow (`!is_full && !has_msgs && k_ptr == v_ptr && k_ptr != 0`).
#[inline]
pub fn ghost_crow_can_fuse_kv(k_in_ptr: u64, v_in_ptr: u64, is_full: bool, has_msgs: bool) -> bool {
    ghost_crow_enabled() && !is_full && !has_msgs && k_in_ptr != 0 && k_in_ptr == v_in_ptr
}

/// Returns `true` when GhostCrow fused `gate+up` is the ideal default kernel for `(m, k, fmt)`.
pub fn ghost_crow_ideal_for(
    m: usize,
    k: usize,
    fmt: crate::kernels::ghost_raven::GhostQuantFormat,
) -> bool {
    use crate::kernels::ghost_raven::GhostQuantFormat;
    if !ghost_crow_enabled() || m == 0 || m > 8 || k == 0 {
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
        GhostQuantFormat::Q4K => k % 256 == 0,
        GhostQuantFormat::Q5K | GhostQuantFormat::Q6K | GhostQuantFormat::Q3K => false,
    }
}

/// MoE expert fused `gate+up` wrapper dispatching to `grim_ghost_crow_w4_pair_nk_row8_f32`.
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_crow_moe_gate_up_on_stream(
    device: &RocmDevice,
    a_ptr: u64,
    gate_qw_ptr: u64,
    up_qw_ptr: u64,
    scale: f32,
    out_gate_ptr: u64,
    out_up_ptr: u64,
    tokens: i32,
    hidden: i32,
    inter: i32,
    stream: HipStream,
) -> Result<()> {
    launch_ghost_crow_w4_pair_nk_row8_on_stream(
        device,
        a_ptr,
        gate_qw_ptr,
        up_qw_ptr,
        scale,
        out_gate_ptr,
        out_up_ptr,
        tokens,
        hidden,
        inter,
        stream,
    )
}

#[inline]
fn arg<T>(v: &mut T) -> *mut c_void {
    (v as *mut T).cast::<c_void>()
}

/// Launch `grim_ghost_crow_q8_pair_nk_row8_f32` (fused per-tensor Q8 `gate+up` for DFlash2 FFN).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_crow_q8_pair_nk_row8_on_stream(
    device: &RocmDevice,
    a_ptr: u64,
    q8_gate_ptr: u64,
    q8_up_ptr: u64,
    scale_gate: f32,
    scale_up: f32,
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
    let mut gp = q8_gate_ptr;
    let mut up = q8_up_ptr;
    let mut sg = scale_gate;
    let mut su = scale_up;
    let mut og = out_gate_ptr;
    let mut ou = out_up_ptr;
    let mut mm = m;
    let mut kk = k;
    let mut nn = n;
    let mut params = [
        arg(&mut ap),
        arg(&mut gp),
        arg(&mut up),
        arg(&mut sg),
        arg(&mut su),
        arg(&mut og),
        arg(&mut ou),
        arg(&mut mm),
        arg(&mut kk),
        arg(&mut nn),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_crow_q8_pair_nk_row8_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_crow_q8_pair_nk_row8_f32",
                HipDim3::new(grid, 1, 1),
                HipDim3::new(block, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_crow_w4_g32_pair_nk_row8_f32` (fused g32 W4 paired projection, F32 activation).
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_crow_w4_g32_pair_nk_row8_on_stream(
    device: &RocmDevice,
    a_ptr: u64,
    qw_gate_ptr: u64,
    qw_up_ptr: u64,
    scales_gate_ptr: u64,
    scales_up_ptr: u64,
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
    let mut sgp = scales_gate_ptr;
    let mut sup = scales_up_ptr;
    let mut og = out_gate_ptr;
    let mut ou = out_up_ptr;
    let mut mm = m;
    let mut kk = k;
    let mut nn = n;
    let mut params = [
        arg(&mut ap),
        arg(&mut gp),
        arg(&mut up),
        arg(&mut sgp),
        arg(&mut sup),
        arg(&mut og),
        arg(&mut ou),
        arg(&mut mm),
        arg(&mut kk),
        arg(&mut nn),
    ];
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_crow_w4_g32_pair_nk_row8_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_crow_w4_g32_pair_nk_row8_f32",
                HipDim3::new(grid, 1, 1),
                HipDim3::new(block, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}

/// Launch `grim_ghost_crow_w4_pair_nk_row8_f32` on an explicit stream.
#[allow(clippy::too_many_arguments)]
pub fn launch_ghost_crow_w4_pair_nk_row8_on_stream(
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
    match device.launch_compute_kernel_on_stream(
        "grim_ghost_crow_w4_pair_nk_row8_f32",
        HipDim3::new(grid, 1, 1),
        HipDim3::new(block, 1, 1),
        &mut params,
        stream.cast::<c_void>(),
        0,
    ) {
        Ok(_) => Ok(()),
        Err(e) if format!("{e}").contains("not pre-resolved") => device
            .launch_compute_kernel(
                "grim_ghost_crow_w4_pair_nk_row8_f32",
                HipDim3::new(grid, 1, 1),
                HipDim3::new(block, 1, 1),
                &mut params,
            )
            .map(|_| ()),
        Err(e) => Err(e),
    }
}
