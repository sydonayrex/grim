//! WMMA fused-dequant IQ-family GEMM HIP kernel (SPEED-ROC).
//!
//! Computes C[M,N] = A[M,K] @ B^T where B is IQ-family packed.
//! Uses rocWMMA 16×16×16 tensor-core tiles with inline IQ dequantization.
//! Compatible with RDNA3 (gfx11xx) and RDNA4 (gfx12xx).
//!
//! This kernel reuses the dequant_iqXX device functions from kernels::iq_gemm.
//! It must be appended to the JIT aggregate AFTER iq_gemm.

/// HIP source for all 7 IQ-family WMMA fused-dequant GEMM kernels.
/// Each kernel is written explicitly (not macro-stamped) for HIP preprocessor compatibility.
pub const KERNEL_SOURCE: &str = r#"
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__)
#include <rocwmma/rocwmma.hpp>
using namespace rocwmma;

#define QK_K 256

// --- IQ2_XXS (80 bytes zero-padded / 256 weights: d@0, qs[64]@16) ---
// Hoisted 8-weight group decode: reads d, aux32, grid64, and signs once per 8 weights
// instead of 8x scalar calls to dequant_iq2xxs.
__device__ __forceinline__ void dequant_iq_iq2xxs_group8_fp16(
    const unsigned char* blk, int k_start8, _Float16* out) {
    float d = fp16_to_float_device(((const unsigned short*)blk)[0]);
    const unsigned char* qs = blk + 16;
    int ib32 = k_start8 >> 5;            // 0..7
    int l = (k_start8 & 31) >> 3;        // 0..3
    const unsigned char* aux8 = qs + 8 * ib32;
    unsigned int aux32 = (unsigned int)aux8[4]
                       | ((unsigned int)aux8[5] << 8)
                       | ((unsigned int)aux8[6] << 16)
                       | ((unsigned int)aux8[7] << 24);
    float db = d * (0.5f + (float)(aux32 >> 28)) * 0.25f;
    unsigned long long gv = IQ2XXS_GRID[aux8[l]];
    unsigned int signs = KSIGNS_IQ2XS[(aux32 >> (7 * l)) & 127];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float g = (float)((gv >> (8 * j)) & 0xFF);
        float sign = (signs & KMASK_IQ2XS[j]) ? -1.0f : 1.0f;
        out[j] = (_Float16)(db * g * sign);
    }
}

extern "C" __global__ void grim_wmma_fused_dequant_iq2xxs(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_iq,
    float* __restrict__ C,
    int M, int N, int K) {
    const int tile_row = blockIdx.y;
    const int tile_col = blockIdx.x;
    if (tile_row * 16 >= M || tile_col * 16 >= N) return;
    fragment<matrix_a, 16, 16, 16, _Float16, row_major> frag_a;
    fragment<matrix_b, 16, 16, 16, _Float16, col_major> frag_b;
    fragment<accumulator, 16, 16, 16, float> frag_c;
    fill_fragment(frag_c, 0.0f);
    const int row_base = tile_row * 16;
    const int col_base = tile_col * 16;
    const int n_blocks_per_row = K / QK_K;
    const int lane = threadIdx.x;
    __shared__ _Float16 a_tile[16 * 16];
    __shared__ _Float16 b_tile[16 * 16];
    // Each of the 32 lanes decodes one 8-weight group (16 cols x 2 halves = 32 groups).
    const int b_col_local = lane >> 1;
    const int b_k_half = (lane & 1) << 3;
    const int b_col = col_base + b_col_local;
    const unsigned char* b_row_ptr =
        (b_col < N) ? (B_iq + (long long)b_col * n_blocks_per_row * 80) : nullptr;
    for (int k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for (int idx = lane; idx < 256; idx += 32) {
            int i = idx >> 4;
            int j = idx & 15;
            int row = row_base + i;
            int kk = k0 + j;
            a_tile[idx] = (row < M && kk < K) ? (_Float16)A[row * K + kk] : (_Float16)0;
        }
        if (b_row_ptr != nullptr) {
            int block_idx = k0 / QK_K;
            int k_in_block = (k0 % QK_K) + b_k_half;
            dequant_iq_iq2xxs_group8_fp16(
                b_row_ptr + (long long)block_idx * 80,
                k_in_block,
                &b_tile[b_col_local * 16 + b_k_half]);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) b_tile[b_col_local * 16 + b_k_half + k] = (_Float16)0;
        }
        __builtin_amdgcn_wave_barrier();
        load_matrix_sync(frag_a, a_tile, 16);
        load_matrix_sync(frag_b, b_tile, 16);
        mma_sync(frag_c, frag_a, frag_b, frag_c);
        __builtin_amdgcn_wave_barrier();
    }
    float* c_tile_ptr = C + tile_row * 16 * N + tile_col * 16;
    __shared__ float c_tile_f32[16 * 16];
    store_matrix_sync(c_tile_f32, frag_c, 16, layout_t::mem_row_major);
    __builtin_amdgcn_wave_barrier();
    for (int idx = lane; idx < 256; idx += 32) {
        int i = idx >> 4;
        int j = idx & 15;
        if (tile_row * 16 + i < M && tile_col * 16 + j < N) {
            c_tile_ptr[i * N + j] = c_tile_f32[idx];
        }
    }
}

// --- IQ2_XS (74 bytes / 256 weights) ---
__device__ __forceinline__ void dequant_iq_iq2xs_chunk_fp16(
    const unsigned char* block, int k_start, _Float16* out) {
    for (int i = 0; i < 16; ++i) {
        out[i] = (_Float16)dequant_iq2xs(block, k_start + i);
    }
}

extern "C" __global__ void grim_wmma_fused_dequant_iq2xs(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_iq,
    float* __restrict__ C,
    int M, int N, int K) {
    const int tile_row = blockIdx.y;
    const int tile_col = blockIdx.x;
    if (tile_row * 16 >= M || tile_col * 16 >= N) return;
    fragment<matrix_a, 16, 16, 16, _Float16, row_major> frag_a;
    fragment<matrix_b, 16, 16, 16, _Float16, col_major> frag_b;
    fragment<accumulator, 16, 16, 16, float> frag_c;
    fill_fragment(frag_c, 0.0f);
    const int row_base = tile_row * 16;
    const int col_base = tile_col * 16;
    const int n_blocks_per_row = K / QK_K;
    _Float16 a_tile[16 * 16];
    _Float16 b_tile[16 * 16];
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = 0; i < 16; ++i) {
            int row = row_base + i;
            for (int j = 0; j < 16; ++j) {
                int kk = k0 + j;
                a_tile[i * 16 + j] = (row < M && kk < K) ? (_Float16)A[row * K + kk] : (_Float16)0;
            }
        }
        load_matrix_sync(frag_a, a_tile, 16);
        for (int j = 0; j < 16; ++j) {
            int col = col_base + j;
            if (col < N) {
                const unsigned char* row_ptr = B_iq + (long long)col * n_blocks_per_row * 74;
                int block_idx = k0 / QK_K;
                int k_in_block = k0 % QK_K;
                dequant_iq_iq2xs_chunk_fp16(row_ptr + (long long)block_idx * 74, k_in_block, &b_tile[j * 16]);
            } else {
                for (int k = 0; k < 16; ++k) b_tile[j * 16 + k] = (_Float16)0;
            }
        }
        load_matrix_sync(frag_b, b_tile, 16);
        mma_sync(frag_c, frag_a, frag_b, frag_c);
    }
    float* c_tile_ptr = C + tile_row * 16 * N + tile_col * 16;
    __shared__ float c_tile_f32[16 * 16];
    store_matrix_sync(c_tile_f32, frag_c, 16, layout_t::mem_row_major);
    __builtin_amdgcn_wave_barrier();
    for (int idx = threadIdx.x; idx < 256; idx += 32) {
        int i = idx / 16;
        int j = idx % 16;
        if (tile_row * 16 + i < M && tile_col * 16 + j < N) {
            c_tile_ptr[i * N + j] = c_tile_f32[idx];
        }
    }
}

// --- IQ2_S (82 bytes / 256 weights) ---
__device__ __forceinline__ void dequant_iq_iq2s_chunk_fp16(
    const unsigned char* block, int k_start, _Float16* out) {
    for (int i = 0; i < 16; ++i) {
        out[i] = (_Float16)dequant_iq2s(block, k_start + i);
    }
}

extern "C" __global__ void grim_wmma_fused_dequant_iq2s(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_iq,
    float* __restrict__ C,
    int M, int N, int K) {
    const int tile_row = blockIdx.y;
    const int tile_col = blockIdx.x;
    if (tile_row * 16 >= M || tile_col * 16 >= N) return;
    fragment<matrix_a, 16, 16, 16, _Float16, row_major> frag_a;
    fragment<matrix_b, 16, 16, 16, _Float16, col_major> frag_b;
    fragment<accumulator, 16, 16, 16, float> frag_c;
    fill_fragment(frag_c, 0.0f);
    const int row_base = tile_row * 16;
    const int col_base = tile_col * 16;
    const int n_blocks_per_row = K / QK_K;
    _Float16 a_tile[16 * 16];
    _Float16 b_tile[16 * 16];
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = 0; i < 16; ++i) {
            int row = row_base + i;
            for (int j = 0; j < 16; ++j) {
                int kk = k0 + j;
                a_tile[i * 16 + j] = (row < M && kk < K) ? (_Float16)A[row * K + kk] : (_Float16)0;
            }
        }
        load_matrix_sync(frag_a, a_tile, 16);
        for (int j = 0; j < 16; ++j) {
            int col = col_base + j;
            if (col < N) {
                const unsigned char* row_ptr = B_iq + (long long)col * n_blocks_per_row * 82;
                int block_idx = k0 / QK_K;
                int k_in_block = k0 % QK_K;
                dequant_iq_iq2s_chunk_fp16(row_ptr + (long long)block_idx * 82, k_in_block, &b_tile[j * 16]);
            } else {
                for (int k = 0; k < 16; ++k) b_tile[j * 16 + k] = (_Float16)0;
            }
        }
        load_matrix_sync(frag_b, b_tile, 16);
        mma_sync(frag_c, frag_a, frag_b, frag_c);
    }
    float* c_tile_ptr = C + tile_row * 16 * N + tile_col * 16;
    __shared__ float c_tile_f32[16 * 16];
    store_matrix_sync(c_tile_f32, frag_c, 16, layout_t::mem_row_major);
    __builtin_amdgcn_wave_barrier();
    for (int idx = threadIdx.x; idx < 256; idx += 32) {
        int i = idx / 16;
        int j = idx % 16;
        if (tile_row * 16 + i < M && tile_col * 16 + j < N) {
            c_tile_ptr[i * N + j] = c_tile_f32[idx];
        }
    }
}

// --- IQ3_XXS (98 bytes / 256 weights: d f16 + qs[64] + scales/signs[32]) ---
__device__ __forceinline__ void dequant_iq_iq3xxs_chunk_fp16(
    const unsigned char* block, int k_start, _Float16* out) {
    for (int i = 0; i < 16; ++i) {
        out[i] = (_Float16)dequant_iq3xxs(block, k_start + i);
    }
}

extern "C" __global__ void grim_wmma_fused_dequant_iq3xxs(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_iq,
    float* __restrict__ C,
    int M, int N, int K) {
    const int tile_row = blockIdx.y;
    const int tile_col = blockIdx.x;
    if (tile_row * 16 >= M || tile_col * 16 >= N) return;
    fragment<matrix_a, 16, 16, 16, _Float16, row_major> frag_a;
    fragment<matrix_b, 16, 16, 16, _Float16, col_major> frag_b;
    fragment<accumulator, 16, 16, 16, float> frag_c;
    fill_fragment(frag_c, 0.0f);
    const int row_base = tile_row * 16;
    const int col_base = tile_col * 16;
    const int n_blocks_per_row = K / QK_K;
    _Float16 a_tile[16 * 16];
    _Float16 b_tile[16 * 16];
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = 0; i < 16; ++i) {
            int row = row_base + i;
            for (int j = 0; j < 16; ++j) {
                int kk = k0 + j;
                a_tile[i * 16 + j] = (row < M && kk < K) ? (_Float16)A[row * K + kk] : (_Float16)0;
            }
        }
        load_matrix_sync(frag_a, a_tile, 16);
        for (int j = 0; j < 16; ++j) {
            int col = col_base + j;
            if (col < N) {
                const unsigned char* row_ptr = B_iq + (long long)col * n_blocks_per_row * 98;
                int block_idx = k0 / QK_K;
                int k_in_block = k0 % QK_K;
                dequant_iq_iq3xxs_chunk_fp16(row_ptr + (long long)block_idx * 98, k_in_block, &b_tile[j * 16]);
            } else {
                for (int k = 0; k < 16; ++k) b_tile[j * 16 + k] = (_Float16)0;
            }
        }
        load_matrix_sync(frag_b, b_tile, 16);
        mma_sync(frag_c, frag_a, frag_b, frag_c);
    }
    float* c_tile_ptr = C + tile_row * 16 * N + tile_col * 16;
    __shared__ float c_tile_f32[16 * 16];
    store_matrix_sync(c_tile_f32, frag_c, 16, layout_t::mem_row_major);
    __builtin_amdgcn_wave_barrier();
    for (int idx = threadIdx.x; idx < 256; idx += 32) {
        int i = idx / 16;
        int j = idx % 16;
        if (tile_row * 16 + i < M && tile_col * 16 + j < N) {
            c_tile_ptr[i * N + j] = c_tile_f32[idx];
        }
    }
}

// --- IQ3_S (110 bytes / 256 weights) ---
__device__ __forceinline__ void dequant_iq_iq3s_chunk_fp16(
    const unsigned char* block, int k_start, _Float16* out) {
    for (int i = 0; i < 16; ++i) {
        out[i] = (_Float16)dequant_iq3s(block, k_start + i);
    }
}

extern "C" __global__ void grim_wmma_fused_dequant_iq3s(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_iq,
    float* __restrict__ C,
    int M, int N, int K) {
    const int tile_row = blockIdx.y;
    const int tile_col = blockIdx.x;
    if (tile_row * 16 >= M || tile_col * 16 >= N) return;
    fragment<matrix_a, 16, 16, 16, _Float16, row_major> frag_a;
    fragment<matrix_b, 16, 16, 16, _Float16, col_major> frag_b;
    fragment<accumulator, 16, 16, 16, float> frag_c;
    fill_fragment(frag_c, 0.0f);
    const int row_base = tile_row * 16;
    const int col_base = tile_col * 16;
    const int n_blocks_per_row = K / QK_K;
    _Float16 a_tile[16 * 16];
    _Float16 b_tile[16 * 16];
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = 0; i < 16; ++i) {
            int row = row_base + i;
            for (int j = 0; j < 16; ++j) {
                int kk = k0 + j;
                a_tile[i * 16 + j] = (row < M && kk < K) ? (_Float16)A[row * K + kk] : (_Float16)0;
            }
        }
        load_matrix_sync(frag_a, a_tile, 16);
        for (int j = 0; j < 16; ++j) {
            int col = col_base + j;
            if (col < N) {
                const unsigned char* row_ptr = B_iq + (long long)col * n_blocks_per_row * 110;
                int block_idx = k0 / QK_K;
                int k_in_block = k0 % QK_K;
                dequant_iq_iq3s_chunk_fp16(row_ptr + (long long)block_idx * 110, k_in_block, &b_tile[j * 16]);
            } else {
                for (int k = 0; k < 16; ++k) b_tile[j * 16 + k] = (_Float16)0;
            }
        }
        load_matrix_sync(frag_b, b_tile, 16);
        mma_sync(frag_c, frag_a, frag_b, frag_c);
    }
    float* c_tile_ptr = C + tile_row * 16 * N + tile_col * 16;
    __shared__ float c_tile_f32[16 * 16];
    store_matrix_sync(c_tile_f32, frag_c, 16, layout_t::mem_row_major);
    __builtin_amdgcn_wave_barrier();
    for (int idx = threadIdx.x; idx < 256; idx += 32) {
        int i = idx / 16;
        int j = idx % 16;
        if (tile_row * 16 + i < M && tile_col * 16 + j < N) {
            c_tile_ptr[i * N + j] = c_tile_f32[idx];
        }
    }
}

// --- IQ4_NL (18 bytes / 32 weights, QK4_NL = 32) ---
// The per-tile `dequant_iq_iq4nl_chunk_fp16` helper is gone: a 16-wide k tile
// can straddle a 32-weight block, so the kernel now decodes element by
// element and a one-block-per-tile helper would silently read the wrong block
// on every odd tile.

extern "C" __global__ void grim_wmma_fused_dequant_iq4nl(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_iq,
    float* __restrict__ C,
    int M, int N, int K) {
    const int tile_row = blockIdx.y;
    const int tile_col = blockIdx.x;
    if (tile_row * 16 >= M || tile_col * 16 >= N) return;
    fragment<matrix_a, 16, 16, 16, _Float16, row_major> frag_a;
    fragment<matrix_b, 16, 16, 16, _Float16, col_major> frag_b;
    fragment<accumulator, 16, 16, 16, float> frag_c;
    fill_fragment(frag_c, 0.0f);
    const int row_base = tile_row * 16;
    const int col_base = tile_col * 16;
    // IQ4_NL blocks hold 32 weights in 18 bytes, so a row of K weights is
    // (K/32) blocks, not K/QK_K.
    const int n_blocks_per_row = K / 32;
    _Float16 a_tile[16 * 16];
    _Float16 b_tile[16 * 16];
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = 0; i < 16; ++i) {
            int row = row_base + i;
            for (int j = 0; j < 16; ++j) {
                int kk = k0 + j;
                a_tile[i * 16 + j] = (row < M && kk < K) ? (_Float16)A[row * K + kk] : (_Float16)0;
            }
        }
        load_matrix_sync(frag_a, a_tile, 16);
        for (int j = 0; j < 16; ++j) {
            int col = col_base + j;
            if (col < N) {
                const unsigned char* row_ptr = B_iq + (long long)col * n_blocks_per_row * 18;
                // A 16-wide k tile can straddle a 32-weight block, so decode
                // per element rather than assuming one block per tile.
                for (int e = 0; e < 16; ++e) {
                    int kk = k0 + e;
                    int block_idx = kk / 32;
                    int k_in_block = kk % 32;
                    b_tile[j * 16 + e] =
                        (_Float16)dequant_iq4nl(row_ptr + (long long)block_idx * 18, k_in_block);
                }
            } else {
                for (int k = 0; k < 16; ++k) b_tile[j * 16 + k] = (_Float16)0;
            }
        }
        load_matrix_sync(frag_b, b_tile, 16);
        mma_sync(frag_c, frag_a, frag_b, frag_c);
    }
    float* c_tile_ptr = C + tile_row * 16 * N + tile_col * 16;
    __shared__ float c_tile_f32[16 * 16];
    store_matrix_sync(c_tile_f32, frag_c, 16, layout_t::mem_row_major);
    __builtin_amdgcn_wave_barrier();
    for (int idx = threadIdx.x; idx < 256; idx += 32) {
        int i = idx / 16;
        int j = idx % 16;
        if (tile_row * 16 + i < M && tile_col * 16 + j < N) {
            c_tile_ptr[i * N + j] = c_tile_f32[idx];
        }
    }
}

// --- IQ4_XS (136 bytes / 256 weights) ---
__device__ __forceinline__ void dequant_iq_iq4xs_chunk_fp16(
    const unsigned char* block, int k_start, _Float16* out) {
    for (int i = 0; i < 16; ++i) {
        out[i] = (_Float16)dequant_iq4xs(block, k_start + i);
    }
}

extern "C" __global__ void grim_wmma_fused_dequant_iq4xs(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_iq,
    float* __restrict__ C,
    int M, int N, int K) {
    const int tile_row = blockIdx.y;
    const int tile_col = blockIdx.x;
    if (tile_row * 16 >= M || tile_col * 16 >= N) return;
    fragment<matrix_a, 16, 16, 16, _Float16, row_major> frag_a;
    fragment<matrix_b, 16, 16, 16, _Float16, col_major> frag_b;
    fragment<accumulator, 16, 16, 16, float> frag_c;
    fill_fragment(frag_c, 0.0f);
    const int row_base = tile_row * 16;
    const int col_base = tile_col * 16;
    const int n_blocks_per_row = K / QK_K;
    _Float16 a_tile[16 * 16];
    _Float16 b_tile[16 * 16];
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = 0; i < 16; ++i) {
            int row = row_base + i;
            for (int j = 0; j < 16; ++j) {
                int kk = k0 + j;
                a_tile[i * 16 + j] = (row < M && kk < K) ? (_Float16)A[row * K + kk] : (_Float16)0;
            }
        }
        load_matrix_sync(frag_a, a_tile, 16);
        for (int j = 0; j < 16; ++j) {
            int col = col_base + j;
            if (col < N) {
                const unsigned char* row_ptr = B_iq + (long long)col * n_blocks_per_row * 136;
                int block_idx = k0 / QK_K;
                int k_in_block = k0 % QK_K;
                dequant_iq_iq4xs_chunk_fp16(row_ptr + (long long)block_idx * 136, k_in_block, &b_tile[j * 16]);
            } else {
                for (int k = 0; k < 16; ++k) b_tile[j * 16 + k] = (_Float16)0;
            }
        }
        load_matrix_sync(frag_b, b_tile, 16);
        mma_sync(frag_c, frag_a, frag_b, frag_c);
    }
    float* c_tile_ptr = C + tile_row * 16 * N + tile_col * 16;
    __shared__ float c_tile_f32[16 * 16];
    store_matrix_sync(c_tile_f32, frag_c, 16, layout_t::mem_row_major);
    __builtin_amdgcn_wave_barrier();
    for (int idx = threadIdx.x; idx < 256; idx += 32) {
        int i = idx / 16;
        int j = idx % 16;
        if (tile_row * 16 + i < M && tile_col * 16 + j < N) {
            c_tile_ptr[i * N + j] = c_tile_f32[idx];
        }
    }
}

__device__ __forceinline__ float grim_i32_to_f32_magic(int x) {
    return __builtin_bit_cast(float, (unsigned int)(x + 0x4B400000)) - 12582912.0f;
}

extern "C" __global__ __launch_bounds__(32) void grim_wmma_iq4nl_fast(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_iq,
    float* __restrict__ C,
    int M, int N, int K) {
    const int tile_row = blockIdx.y;
    const int tile_col = blockIdx.x;
    if (tile_row * 16 >= M || tile_col * 16 >= N) return;

    __shared__ _Float16 s_a[256];
    __shared__ _Float16 s_b[256];
    __shared__ float s_c[256];

    fragment<matrix_a, 16, 16, 16, _Float16, row_major> frag_a;
    fragment<matrix_b, 16, 16, 16, _Float16, col_major> frag_b;
    fragment<accumulator, 16, 16, 16, float> frag_c;
    fill_fragment(frag_c, 0.0f);

    const int lane = threadIdx.x & 31;
    const int row_base = tile_row * 16;
    const int col_base = tile_col * 16;
    const int n_blocks_per_row = K / 32;

    for (int k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            int idx = lane + t * 32;
            int r = idx >> 4;
            int c = idx & 15;
            int row = row_base + r;
            int kk = k0 + c;
            s_a[idx] = (row < M && kk < K) ? (_Float16)A[(long long)row * K + kk] : (_Float16)0;

            int col = col_base + r;
            if (col < N && kk < K) {
                const unsigned char* row_ptr = B_iq + (long long)col * n_blocks_per_row * 18;
                s_b[idx] = (_Float16)dequant_iq4nl(row_ptr + (long long)(kk / 32) * 18, kk & 31);
            } else {
                s_b[idx] = (_Float16)0;
            }
        }
        __builtin_amdgcn_wave_barrier();
        load_matrix_sync(frag_a, s_a, 16);
        load_matrix_sync(frag_b, s_b, 16);
        mma_sync(frag_c, frag_a, frag_b, frag_c);
        __builtin_amdgcn_wave_barrier();
    }

    store_matrix_sync(s_c, frag_c, 16, layout_t::mem_row_major);
    __builtin_amdgcn_wave_barrier();
    float* c_tile_ptr = C + (long long)row_base * N + col_base;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        int idx = lane + t * 32;
        int i = idx >> 4;
        int j = idx & 15;
        if (row_base + i < M && col_base + j < N) {
            c_tile_ptr[(long long)i * N + j] = s_c[idx];
        }
    }
}

extern "C" __global__ __launch_bounds__(32) void grim_wmma_iq4xs_fast(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_iq,
    float* __restrict__ C,
    int M, int N, int K) {
    const int tile_row = blockIdx.y;
    const int tile_col = blockIdx.x;
    if (tile_row * 16 >= M || tile_col * 16 >= N) return;

    __shared__ _Float16 s_a[256];
    __shared__ _Float16 s_b[256];
    __shared__ float s_c[256];

    fragment<matrix_a, 16, 16, 16, _Float16, row_major> frag_a;
    fragment<matrix_b, 16, 16, 16, _Float16, col_major> frag_b;
    fragment<accumulator, 16, 16, 16, float> frag_c;
    fill_fragment(frag_c, 0.0f);

    const int lane = threadIdx.x & 31;
    const int row_base = tile_row * 16;
    const int col_base = tile_col * 16;
    const int n_blocks_per_row = K / QK_K;

    for (int k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            int idx = lane + t * 32;
            int r = idx >> 4;
            int c = idx & 15;
            int row = row_base + r;
            int kk = k0 + c;
            s_a[idx] = (row < M && kk < K) ? (_Float16)A[(long long)row * K + kk] : (_Float16)0;

            int col = col_base + r;
            if (col < N && kk < K) {
                const unsigned char* row_ptr = B_iq + (long long)col * n_blocks_per_row * 136;
                s_b[idx] = (_Float16)dequant_iq4xs(row_ptr + (long long)(kk / QK_K) * 136, kk % QK_K);
            } else {
                s_b[idx] = (_Float16)0;
            }
        }
        __builtin_amdgcn_wave_barrier();
        load_matrix_sync(frag_a, s_a, 16);
        load_matrix_sync(frag_b, s_b, 16);
        mma_sync(frag_c, frag_a, frag_b, frag_c);
        __builtin_amdgcn_wave_barrier();
    }

    store_matrix_sync(s_c, frag_c, 16, layout_t::mem_row_major);
    __builtin_amdgcn_wave_barrier();
    float* c_tile_ptr = C + (long long)row_base * N + col_base;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        int idx = lane + t * 32;
        int i = idx >> 4;
        int j = idx & 15;
        if (row_base + i < M && col_base + j < N) {
            c_tile_ptr[(long long)i * N + j] = s_c[idx];
        }
    }
}

#endif // RDNA3/RDNA4
"#;

#[cfg(test)]
mod self_tests {
    use super::*;

    /// All 7 IQ-family kernel entries must be JIT-discoverable.
    #[test]
    fn source_contains_all_iq_kernel_entries() {
        for fmt in [
            "iq2xxs", "iq2xs", "iq2s", "iq3xxs", "iq3s", "iq4nl", "iq4xs",
        ] {
            assert!(
                KERNEL_SOURCE.contains(&format!("grim_wmma_fused_dequant_{fmt}")),
                "missing WMMA IQ kernel entry for {fmt}"
            );
        }
    }

    #[test]
    fn source_is_rdna3_rdna4_guarded() {
        assert!(
            KERNEL_SOURCE.contains("defined(__gfx1100__)")
                && KERNEL_SOURCE.contains("defined(__gfx1200__)"),
            "kernel must be guarded for RDNA3 and RDNA4 targets"
        );
    }
}
