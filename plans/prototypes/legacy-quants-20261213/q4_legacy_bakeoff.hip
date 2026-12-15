// Legacy Q4_0 / Q4_1 GEMV bake-off prototypes.
//
// The legacy block formats have no fused decode or prefill kernel in the ROCm
// backend (both entries reject them); only the MMQ engine serves them. This
// file prototypes four method families at three amortization widths each:
//
//   mmqv : f32 weights + f32 activations, one thread per output column,
//          R activation rows per thread; the dequantized weight is reused R times.
//   dot4 : int8 activations (per-32-block scale) x int8 weights, v_dot4/sudot4;
//          the packed weight word is loaded once and dotted against R rows.
//   dot8 : signed int4 activations x u4 weights, v_dot8/sudot8 (gfx12 native);
//          same R-row reuse.
//   wmma : f16 WMMA 16x16x16, f32 accumulate. One B (weight) tile is staged in
//          LDS once and reused across R activation tiles of 16 rows, so the
//          row axis here is 16-row tiles (M is benched at 128, not 8).
//
// For every method the r1 kernel is the non-amortized baseline and r2/r4/r8
// are the variants that reuse the weight read across rows.
//
// Build + run:
//   hipcc -O3 --offload-arch=gfx1201 q4_legacy_bakeoff.hip -o q4_legacy_bakeoff
//   ./q4_legacy_bakeoff
//
// Prototype only: no production integration, no repacked persistent layout
// for mmqv/wmma (they read the native GGUF block layout), and the driver's
// reference is the same dequantized f32 weights the kernels read.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocwmma/rocwmma.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

#define K_DIM 4096
#define N_DIM 8192
#define M_GEMV 8
#define M_WMMA 128
#define NCHECK 256
#define REP_GEMV 100
#define REP_WMMA 50

#define Q4_0_BLK 18
#define Q4_1_BLK 20

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float dh(const unsigned short h) {
    return __half2float(__ushort_as_half(h));
}

// One 32-weight legacy block, element j in 0..31.
// FMT: 0 = Q4_0 (w = (q - 8) * d), 1 = Q4_1 (w = q * d + m).
template <int FMT>
__device__ __forceinline__ float legacy_w(const unsigned char* blk, int j) {
    const float d = dh(*(const unsigned short*)blk);
    const unsigned char* qs = blk + (FMT == 0 ? 2 : 4);
    const int q = (qs[j & 15] >> ((j >> 4) * 4)) & 0xF;
    if (FMT == 0) {
        return (float)(q - 8) * d;
    }
    return (float)q * d + dh(*(const unsigned short*)(blk + 2));
}

// ---------------------------------------------------------------------------
// mmqv: f32 x f32, R rows per thread, weight dequantized once per element.
// ---------------------------------------------------------------------------

#define GEN_MMQV(NAME, FMT, BLK, R)                                            \
    extern "C" __global__ void NAME##_mmqv_r##R(                                \
        const float* __restrict__ A, const unsigned char* __restrict__ B,       \
        float* __restrict__ C, int M, int N, int K) {                           \
        const int col = blockIdx.x * blockDim.x + threadIdx.x;                  \
        if (col >= N) return;                                                   \
        const int row0 = blockIdx.y * (R);                                      \
        float acc[R];                                                          \
        _Pragma("unroll") for (int r = 0; r < (R); ++r) acc[r] = 0.0f;          \
        const unsigned char* b_col = B + (long long)col * (K / 32) * (BLK);     \
        for (int kb = 0; kb < K / 32; ++kb) {                                   \
            const unsigned char* blk = b_col + kb * (BLK);                     \
            _Pragma("unroll") for (int j = 0; j < 32; ++j) {                    \
                const float w = legacy_w<FMT>(blk, j);                          \
                const float* a = A + kb * 32 + j;                               \
                _Pragma("unroll") for (int r = 0; r < (R); ++r) {               \
                    const int row = row0 + r;                                  \
                    if (row < M) acc[r] += a[(long long)row * K] * w;           \
                }                                                              \
            }                                                                  \
        }                                                                      \
        _Pragma("unroll") for (int r = 0; r < (R); ++r) {                       \
            const int row = row0 + r;                                          \
            if (row < M) C[(long long)row * N + col] = acc[r];                  \
        }                                                                      \
    }

GEN_MMQV(proto_q4_0, 0, Q4_0_BLK, 1)
GEN_MMQV(proto_q4_0, 0, Q4_0_BLK, 2)
GEN_MMQV(proto_q4_0, 0, Q4_0_BLK, 4)
GEN_MMQV(proto_q4_0, 0, Q4_0_BLK, 8)
GEN_MMQV(proto_q4_1, 1, Q4_1_BLK, 1)
GEN_MMQV(proto_q4_1, 1, Q4_1_BLK, 2)
GEN_MMQV(proto_q4_1, 1, Q4_1_BLK, 4)
GEN_MMQV(proto_q4_1, 1, Q4_1_BLK, 8)

// ---------------------------------------------------------------------------
// dot4: signed int8 A x signed int8 W, sudot4. A carries a per-32 scale and
// the sum of its codes (for the Q4_1 additive-min term).
// ---------------------------------------------------------------------------

#define GEN_DOT4(NAME, HAS_M, R)                                                \
    extern "C" __global__ void NAME##_dot4_r##R(                                \
        const signed char* __restrict__ Aq, const float* __restrict__ As,       \
        const int* __restrict__ Asum, const int* __restrict__ Bw,               \
        const float* __restrict__ Bd, const float* __restrict__ Bm,             \
        float* __restrict__ C, int M, int N, int K) {                           \
        const int col = blockIdx.x * blockDim.x + threadIdx.x;                  \
        if (col >= N) return;                                                   \
        const int row0 = blockIdx.y * (R);                                      \
        const int nb = K / 32;                                                 \
        const int* b_col = Bw + (long long)col * (K / 4);                       \
        const float* bd_col = Bd + (long long)col * nb;                         \
        const float* bm_col = Bm + (long long)col * nb;                         \
        float acc[R];                                                          \
        _Pragma("unroll") for (int r = 0; r < (R); ++r) acc[r] = 0.0f;          \
        for (int kb = 0; kb < nb; ++kb) {                                       \
            const float d = bd_col[kb];                                         \
            const float m = (HAS_M) ? bm_col[kb] : 0.0f;                        \
            int dot[R];                                                        \
            _Pragma("unroll") for (int r = 0; r < (R); ++r) dot[r] = 0;         \
            _Pragma("unroll") for (int g = 0; g < 8; ++g) {                     \
                const int w = b_col[kb * 8 + g];                                \
                _Pragma("unroll") for (int r = 0; r < (R); ++r) {               \
                    const int row = row0 + r;                                  \
                    if (row < M) {                                             \
                        const int av = *(const int*)(Aq + (long long)row * K    \
                                                     + kb * 32 + g * 4);       \
                        dot[r] = __builtin_amdgcn_sudot4(                       \
                            true, av, true, w, dot[r], false);                  \
                    }                                                          \
                }                                                              \
            }                                                                  \
            _Pragma("unroll") for (int r = 0; r < (R); ++r) {                   \
                const int row = row0 + r;                                      \
                if (row < M) {                                                 \
                    const float da = As[(long long)row * nb + kb];              \
                    acc[r] += d * da * (float)dot[r]                           \
                        + m * da * (float)Asum[(long long)row * nb + kb];       \
                }                                                              \
            }                                                                  \
        }                                                                      \
        _Pragma("unroll") for (int r = 0; r < (R); ++r) {                       \
            const int row = row0 + r;                                          \
            if (row < M) C[(long long)row * N + col] = acc[r];                  \
        }                                                                      \
    }

GEN_DOT4(proto_q4_0, 0, 1)
GEN_DOT4(proto_q4_0, 0, 2)
GEN_DOT4(proto_q4_0, 0, 4)
GEN_DOT4(proto_q4_0, 0, 8)
GEN_DOT4(proto_q4_1, 1, 1)
GEN_DOT4(proto_q4_1, 1, 2)
GEN_DOT4(proto_q4_1, 1, 4)
GEN_DOT4(proto_q4_1, 1, 8)

// ---------------------------------------------------------------------------
// dot8: signed int4 A x u4 W, native v_dot8 on gfx12 (the W4A4 shape).
// A is packed 8 signed nibbles per word with a per-32 scale and code sum.
// ---------------------------------------------------------------------------

__device__ __forceinline__ int proto_dot8(unsigned int a, unsigned int b, int c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot8(true, a, false, b, c, false);
#else
    const unsigned int a_high = (a >> 3) & 0x11111111u;
    return c + (int)__builtin_amdgcn_udot8(a, b, 0u, false)
        - 16 * (int)__builtin_amdgcn_udot8(a_high, b, 0u, false);
#endif
}

#define GEN_DOT8(NAME, BIAS, HAS_M, R)                                          \
    extern "C" __global__ void NAME##_dot8_r##R(                                \
        const unsigned int* __restrict__ Aq, const float* __restrict__ As,      \
        const int* __restrict__ Asum, const unsigned int* __restrict__ Bw,      \
        const float* __restrict__ Bd, const float* __restrict__ Bm,             \
        float* __restrict__ C, int M, int N, int K) {                           \
        const int col = blockIdx.x * blockDim.x + threadIdx.x;                  \
        if (col >= N) return;                                                   \
        const int row0 = blockIdx.y * (R);                                      \
        const int nb = K / 32;                                                 \
        const unsigned int* b_col = Bw + (long long)col * (K / 8);              \
        const float* bd_col = Bd + (long long)col * nb;                         \
        const float* bm_col = Bm + (long long)col * nb;                         \
        float acc[R];                                                          \
        _Pragma("unroll") for (int r = 0; r < (R); ++r) acc[r] = 0.0f;          \
        for (int kb = 0; kb < nb; ++kb) {                                       \
            const float d = bd_col[kb];                                         \
            const float m = (HAS_M) ? bm_col[kb] : 0.0f;                        \
            int dot[R];                                                        \
            _Pragma("unroll") for (int r = 0; r < (R); ++r) dot[r] = 0;         \
            _Pragma("unroll") for (int g = 0; g < 4; ++g) {                     \
                const unsigned int w = b_col[kb * 4 + g];                       \
                _Pragma("unroll") for (int r = 0; r < (R); ++r) {               \
                    const int row = row0 + r;                                  \
                    if (row < M) {                                             \
                        const unsigned int av = Aq[(long long)row * (K / 8)    \
                                                   + kb * 4 + g];              \
                        dot[r] = proto_dot8(av, w, dot[r]);                     \
                    }                                                          \
                }                                                              \
            }                                                                  \
            _Pragma("unroll") for (int r = 0; r < (R); ++r) {                   \
                const int row = row0 + r;                                      \
                if (row < M) {                                                 \
                    const float da = As[(long long)row * nb + kb];              \
                    const int sa = Asum[(long long)row * nb + kb];              \
                    acc[r] += d * da * (float)(dot[r] + (BIAS) * sa)            \
                        + m * da * (float)sa;                                  \
                }                                                              \
            }                                                                  \
        }                                                                      \
        _Pragma("unroll") for (int r = 0; r < (R); ++r) {                       \
            const int row = row0 + r;                                          \
            if (row < M) C[(long long)row * N + col] = acc[r];                  \
        }                                                                      \
    }

// Q4_0 weights are read as raw unsigned q (BIAS handled with the code sum
// below in the driver reference note); Q4_1 as q with the additive min.
GEN_DOT8(proto_q4_0, -8, 0, 1)
GEN_DOT8(proto_q4_0, -8, 0, 2)
GEN_DOT8(proto_q4_0, -8, 0, 4)
GEN_DOT8(proto_q4_0, -8, 0, 8)
GEN_DOT8(proto_q4_1, 0, 1, 1)
GEN_DOT8(proto_q4_1, 0, 1, 2)
GEN_DOT8(proto_q4_1, 0, 1, 4)
GEN_DOT8(proto_q4_1, 0, 1, 8)

// ---------------------------------------------------------------------------
// wmma: f16 16x16x16, f32 accumulate. B tile staged once in LDS per 32-block
// and reused across R 16-row A tiles.
// ---------------------------------------------------------------------------

#define GEN_WMMA(NAME, FMT, BLK, R)                                             \
    extern "C" __global__ void NAME##_wmma_r##R(                                \
        const float* __restrict__ A, const unsigned char* __restrict__ B,       \
        float* __restrict__ C, int M, int N, int K) {                           \
        using namespace rocwmma;                                               \
        const int col0 = blockIdx.x * 16;                                       \
        const int row00 = blockIdx.y * (16 * (R));                              \
        __shared__ _Float16 sB[16 * 32];                                        \
        __shared__ _Float16 sA[16 * 32];                                        \
        __shared__ float sC[16 * 16];                                           \
        fragment<accumulator, 16, 16, 16, float> c[R];                          \
        _Pragma("unroll") for (int r = 0; r < (R); ++r) fill_fragment(c[r], 0.0f); \
        for (int kb = 0; kb < K / 32; ++kb) {                                   \
            for (int i = threadIdx.x; i < 16 * 32; i += blockDim.x) {           \
                const int cc = i / 32, kk = i % 32;                             \
                const unsigned char* blk = B                                  \
                    + (long long)(col0 + cc) * (K / 32) * (BLK) + kb * (BLK);   \
                sB[cc * 32 + kk] = (_Float16)legacy_w<FMT>(blk, kk);            \
            }                                                                  \
            __syncthreads();                                                   \
            _Pragma("unroll") for (int r = 0; r < (R); ++r) {                   \
                const int row0 = row00 + r * 16;                                \
                for (int i = threadIdx.x; i < 16 * 32; i += blockDim.x) {       \
                    const int rr = i / 32, kk = i % 32;                         \
                    const int row = row0 + rr;                                 \
                    sA[rr * 32 + kk] = (_Float16)(row < M                        \
                        ? A[(long long)row * K + kb * 32 + kk] : 0.0f);         \
                }                                                              \
                __syncthreads();                                               \
                fragment<matrix_a, 16, 16, 16, _Float16, row_major> ma;        \
                fragment<matrix_b, 16, 16, 16, _Float16, col_major> mb;        \
                _Pragma("unroll") for (int kh = 0; kh < 2; ++kh) {             \
                    load_matrix_sync(ma, sA + kh * 16, 32);                     \
                    load_matrix_sync(mb, sB + kh * 16, 32);                     \
                    mma_sync(c[r], ma, mb, c[r]);                               \
                }                                                              \
                __syncthreads();                                               \
            }                                                                  \
        }                                                                      \
        _Pragma("unroll") for (int r = 0; r < (R); ++r) {                       \
            const int row0 = row00 + r * 16;                                    \
            store_matrix_sync(sC, c[r], 16, mem_row_major);                     \
            __syncthreads();                                                   \
            for (int i = threadIdx.x; i < 256; i += blockDim.x) {               \
                const int rr = i / 16, cc = i % 16;                             \
                const int row = row0 + rr;                                     \
                if (row < M) C[(long long)row * N + col0 + cc] = sC[i];         \
            }                                                                  \
            __syncthreads();                                                   \
        }                                                                      \
    }

GEN_WMMA(proto_q4_0, 0, Q4_0_BLK, 1)
GEN_WMMA(proto_q4_0, 0, Q4_0_BLK, 2)
GEN_WMMA(proto_q4_0, 0, Q4_0_BLK, 4)
GEN_WMMA(proto_q4_0, 0, Q4_0_BLK, 8)
GEN_WMMA(proto_q4_1, 1, Q4_1_BLK, 1)
GEN_WMMA(proto_q4_1, 1, Q4_1_BLK, 2)
GEN_WMMA(proto_q4_1, 1, Q4_1_BLK, 4)
GEN_WMMA(proto_q4_1, 1, Q4_1_BLK, 8)

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------

static unsigned short f32_to_f16(float v) {
    unsigned x;
    std::memcpy(&x, &v, 4);
    const unsigned sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xff) - 127 + 15;
    const unsigned mant = x & 0x7fffff;
    if (exp <= 0) return (unsigned short)sign;
    if (exp >= 31) return (unsigned short)(sign | 0x7C00u);
    return (unsigned short)(sign | ((unsigned)exp << 10) | (mant >> 13));
}

static float f16_to_f32(unsigned short h) {
    const unsigned sign = (unsigned)(h & 0x8000u) << 16;
    const unsigned exp = (h >> 10) & 0x1F;
    const unsigned mant = h & 0x3FF;
    unsigned bits;
    if (exp == 0) {
        bits = sign | ((mant ? 127u - 15u : 0u) << 23) | (mant << 13);
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

struct NativeBank {
    std::vector<unsigned char> bytes;
    std::vector<float> d;  // [N][K/32]
    std::vector<float> m;  // [N][K/32]
    std::vector<int> w4;   // [N][K/4] signed int8 packed
    std::vector<unsigned int> w8;  // [N][K/8] u4 packed
};

// fmt 0 = Q4_0, 1 = Q4_1. `w` is the dense f32 reference weight [N][K].
static NativeBank pack_native(int fmt, const std::vector<float>& w, int n, int k) {
    NativeBank b;
    const int blk = fmt == 0 ? Q4_0_BLK : Q4_1_BLK;
    const int nb = k / 32;
    b.bytes.resize((size_t)n * nb * blk);
    b.d.resize((size_t)n * nb);
    b.m.assign((size_t)n * nb, 0.0f);
    b.w4.resize((size_t)n * (k / 4));
    b.w8.resize((size_t)n * (k / 8));
    for (int col = 0; col < n; ++col) {
        for (int kb = 0; kb < nb; ++kb) {
            const float* src = &w[(size_t)col * k + kb * 32];
            float amax = 0.0f, amin = 0.0f;
            for (int j = 0; j < 32; ++j) {
                amax = std::max(amax, src[j]);
                amin = std::min(amin, src[j]);
            }
            float d, m = 0.0f;
            if (fmt == 0) {
                d = std::max(-amin, amax) / 8.0f;
                if (d == 0.0f) d = 1.0f;
            } else {
                d = (amax - amin) / 15.0f;
                if (d == 0.0f) d = 1.0f;
                m = amin;
            }
            unsigned char* blk_p = &b.bytes[((size_t)col * nb + kb) * blk];
            std::memset(blk_p, 0, blk);
            const unsigned short dh16 = f32_to_f16(d);
            std::memcpy(blk_p, &dh16, 2);
            if (fmt == 1) {
                const unsigned short mh16 = f32_to_f16(m);
                std::memcpy(blk_p + 2, &mh16, 2);
            }
            b.d[(size_t)col * nb + kb] = f16_to_f32(dh16);
            b.m[(size_t)col * nb + kb] = fmt == 1 ? f16_to_f32(f32_to_f16(m)) : 0.0f;
            for (int j = 0; j < 32; ++j) {
                const int q = fmt == 0
                    ? std::clamp((int)std::lround(src[j] / d) + 8, 0, 15)
                    : std::clamp((int)std::lround((src[j] - m) / d), 0, 15);
                blk_p[(fmt == 0 ? 2 : 4) + (j & 15)] |=
                    (unsigned char)(q << ((j >> 4) * 4));
                // dot4 repack: signed int8 codes, 4 consecutive weights per int.
                const signed char c = (signed char)(fmt == 0 ? q - 8 : q);
                b.w4[(size_t)col * (k / 4) + (kb * 32 + j) / 4] |=
                    ((int)(unsigned char)c) << (8 * (j % 4));
                // dot8 repack: 8 consecutive u4 weights per word.
                b.w8[(size_t)col * (k / 8) + (kb * 32 + j) / 8] |=
                    ((unsigned)q) << (4 * (j % 8));
            }
        }
    }
    return b;
}

struct ActInt8 {
    std::vector<signed char> q;
    std::vector<float> s;
    std::vector<int> sum;
};

static ActInt8 quant_act_i8(const std::vector<float>& a, int m, int k) {
    ActInt8 r;
    const int nb = k / 32;
    r.q.resize((size_t)m * k);
    r.s.resize((size_t)m * nb);
    r.sum.resize((size_t)m * nb);
    for (int row = 0; row < m; ++row) {
        for (int kb = 0; kb < nb; ++kb) {
            const float* src = &a[(size_t)row * k + kb * 32];
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[j]));
            const float d = amax / 127.0f > 0 ? amax / 127.0f : 1.0f;
            int sum = 0;
            for (int j = 0; j < 32; ++j) {
                const int q = std::clamp((int)std::lround(src[j] / d), -127, 127);
                r.q[(size_t)row * k + kb * 32 + j] = (signed char)q;
                sum += q;
            }
            r.s[(size_t)row * nb + kb] = d;
            r.sum[(size_t)row * nb + kb] = sum;
        }
    }
    return r;
}

struct ActInt4 {
    std::vector<unsigned int> q;  // [M][K/8]
    std::vector<float> s;
    std::vector<int> sum;
};

static ActInt4 quant_act_i4(const std::vector<float>& a, int m, int k) {
    ActInt4 r;
    const int nb = k / 32;
    r.q.assign((size_t)m * (k / 8), 0u);
    r.s.resize((size_t)m * nb);
    r.sum.resize((size_t)m * nb);
    for (int row = 0; row < m; ++row) {
        for (int kb = 0; kb < nb; ++kb) {
            const float* src = &a[(size_t)row * k + kb * 32];
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[j]));
            const float d = amax / 7.0f > 0 ? amax / 7.0f : 1.0f;
            int sum = 0;
            for (int j = 0; j < 32; ++j) {
                const int q = std::clamp((int)std::lround(src[j] / d), -7, 7);
                r.q[(size_t)row * (k / 8) + kb * 4 + j / 8] |=
                    ((unsigned)q & 0xFu) << (4 * (j % 8));
                sum += q;
            }
            r.s[(size_t)row * nb + kb] = d;
            r.sum[(size_t)row * nb + kb] = sum;
        }
    }
    return r;
}

// CPU reference: first `cols` columns of A[rows][K] @ dequant(W)[N][K]^T.
static std::vector<float> cpu_ref(
    const std::vector<float>& a, const NativeBank& b, int fmt, int rows, int cols, int k) {
    std::vector<float> c((size_t)rows * cols, 0.0f);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            double acc = 0.0;
            for (int kb = 0; kb < k / 32; ++kb) {
                const unsigned char* blk =
                    &b.bytes[((size_t)col * (k / 32) + kb) * (fmt == 0 ? Q4_0_BLK : Q4_1_BLK)];
                const float d = f16_to_f32(*(const unsigned short*)blk);
                const float m =
                    fmt == 1 ? f16_to_f32(*(const unsigned short*)(blk + 2)) : 0.0f;
                const unsigned char* qs = blk + (fmt == 0 ? 2 : 4);
                for (int j = 0; j < 32; ++j) {
                    const int q = (qs[j & 15] >> ((j >> 4) * 4)) & 0xF;
                    const float w = fmt == 0 ? (float)(q - 8) * d : (float)q * d + m;
                    acc += (double)w * a[(size_t)row * k + kb * 32 + j];
                }
            }
            c[(size_t)row * cols + col] = (float)acc;
        }
    }
    return c;
}

// Exact integer reference for the dot4 kernels: same quantized activation
// codes and scales, same signed int8 weight codes, f64 accumulation.
static std::vector<float> cpu_ref_i8(
    const ActInt8& aq, const NativeBank& b, int fmt, int rows, int cols, int k) {
    const int nb = k / 32;
    std::vector<float> c((size_t)rows * cols, 0.0f);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            double acc = 0.0;
            for (int kb = 0; kb < nb; ++kb) {
                const float d = b.d[(size_t)col * nb + kb];
                const float m = b.m[(size_t)col * nb + kb];
                const float da = aq.s[(size_t)row * nb + kb];
                const int sa = aq.sum[(size_t)row * nb + kb];
                int dot = 0;
                for (int j = 0; j < 32; ++j) {
                    const int wi = (b.w4[(size_t)col * (k / 4) + (kb * 32 + j) / 4] >>
                                    (8 * (j % 4))) & 0xFF;
                    const signed char wc = (signed char)(unsigned char)wi;
                    dot += (int)wc * (int)aq.q[(size_t)row * k + kb * 32 + j];
                }
                acc += (double)d * da * dot + (double)m * da * sa;
            }
            c[(size_t)row * cols + col] = (float)acc;
        }
    }
    return c;
}

// Exact integer reference for the dot8 kernels (signed int4 A, u4 W).
static std::vector<float> cpu_ref_i4(
    const ActInt4& aq, const NativeBank& b, int fmt, int rows, int cols, int k) {
    const int nb = k / 32;
    std::vector<float> c((size_t)rows * cols, 0.0f);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            double acc = 0.0;
            for (int kb = 0; kb < nb; ++kb) {
                const float d = b.d[(size_t)col * nb + kb];
                const float m = b.m[(size_t)col * nb + kb];
                const float da = aq.s[(size_t)row * nb + kb];
                const int sa = aq.sum[(size_t)row * nb + kb];
                int dot = 0;
                for (int j = 0; j < 32; ++j) {
                    const unsigned wq =
                        (b.w8[(size_t)col * (k / 8) + (kb * 32 + j) / 8] >> (4 * (j % 8))) & 0xFu;
                    const unsigned aq4 =
                        (aq.q[(size_t)row * (k / 8) + kb * 4 + j / 8] >> (4 * (j % 8))) & 0xFu;
                    const int as = ((int)aq4 & 0x8) ? (int)aq4 - 16 : (int)aq4;
                    dot += (int)wq * as;
                }
                acc += (double)d * da * (dot + (fmt == 0 ? -8 : 0) * sa) +
                       (double)m * da * sa;
            }
            c[(size_t)row * cols + col] = (float)acc;
        }
    }
    return c;
}

static bool g_fail = false;

template <typename L>
static void check_and_time(const char* name, int rows, int n, int k, int ncheck,
                           const float* dC, const std::vector<float>& cref,
                           const std::vector<float>* cref_int, double tol,
                           int reps, L launch) {
    launch();
    const hipError_t le = hipGetLastError();
    if (le != hipSuccess) {
        std::printf("%-24s LAUNCH FAILED: %s\n", name, hipGetErrorString(le));
        g_fail = true;
        return;
    }
    hipDeviceSynchronize();
    launch();
    hipDeviceSynchronize();
    std::vector<float> h((size_t)rows * n);
    hipMemcpy(h.data(), dC, sizeof(float) * h.size(), hipMemcpyDeviceToHost);
    double maxdiff = 0.0, maxref = 1e-30;
    double maxdiff2 = 0.0, maxref2 = 1e-30;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < ncheck; ++c) {
            maxdiff = std::max(maxdiff, (double)std::fabs(h[(size_t)r * n + c] - cref[(size_t)r * ncheck + c]));
            maxref = std::max(maxref, (double)std::fabs(cref[(size_t)r * ncheck + c]));
            if (cref_int) {
                const double d2 = (double)std::fabs(
                    h[(size_t)r * n + c] - (*cref_int)[(size_t)r * ncheck + c]);
                maxdiff2 = std::max(maxdiff2, d2);
                maxref2 = std::max(maxref2,
                                   (double)std::fabs((*cref_int)[(size_t)r * ncheck + c]));
            }
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) launch();
    hipDeviceSynchronize();
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
    const double tf = 2.0 * rows * n * k / (ms * 1e-3) / 1e12;
    const double rel1 = maxdiff / maxref;
    const double rel2 = cref_int ? maxdiff2 / maxref2 : 0.0;
    const bool ok = rel1 <= tol && (!cref_int || rel2 <= 1e-4);
    if (!ok) g_fail = true;
    if (cref_int) {
        std::printf("%-24s %8.3f ms  %7.3f TF/s  vs_f32 %.2e  vs_int %.2e %s\n", name, ms,
                    tf, rel1, rel2, ok ? "ok" : "FAIL");
    } else {
        std::printf("%-24s %8.3f ms  %7.3f TF/s  maxrel %.2e %s\n", name, ms, tf, rel1,
                    ok ? "ok" : "FAIL");
    }
}

int main() {
    hipDeviceProp_t prop;
    hipGetDeviceProperties(&prop, 0);
    std::printf("device: %s (%s)\n", prop.name, prop.gcnArchName);
    const int k = K_DIM, n = N_DIM;

    // Deterministic dense weight and activation data.
    std::vector<float> w((size_t)n * k);
    unsigned st = 12345u;
    for (auto& v : w) {
        st = st * 1664525u + 1013904223u;
        v = ((float)((st >> 8) & 0xFFFF) / 32768.0f - 1.0f) * 0.05f;
    }
    const int mmax = M_WMMA;
    std::vector<float> a((size_t)mmax * k);
    for (size_t i = 0; i < a.size(); ++i) a[i] = ((float)(i % 29) - 14.0f) * 0.01f;

    float *dA = nullptr, *dC = nullptr, *dAs = nullptr, *dAs4 = nullptr,
          *dBd = nullptr, *dBm = nullptr;
    signed char* dAq = nullptr;
    unsigned int* dAq4 = nullptr;
    int *dAsum = nullptr, *dAsum4 = nullptr;
    int* dBw = nullptr;
    unsigned int* dBw8 = nullptr;
    hipMalloc(&dA, sizeof(float) * a.size());
    hipMalloc(&dC, sizeof(float) * (size_t)mmax * n);
    hipMemcpy(dA, a.data(), sizeof(float) * a.size(), hipMemcpyHostToDevice);

    NativeBank banks[2] = {pack_native(0, w, n, k), pack_native(1, w, n, k)};
    unsigned char* dB[2] = {nullptr, nullptr};
    for (int f = 0; f < 2; ++f) {
        hipMalloc(&dB[f], banks[f].bytes.size());
        hipMemcpy(dB[f], banks[f].bytes.data(), banks[f].bytes.size(), hipMemcpyHostToDevice);
    }
    // One bank at a time for the repacked/aux arrays.
    const int nb = k / 32;

    ActInt8 ai8 = quant_act_i8(a, mmax, k);
    ActInt4 ai4 = quant_act_i4(a, mmax, k);
    hipMalloc(&dAq, ai8.q.size());
    hipMemcpy(dAq, ai8.q.data(), ai8.q.size(), hipMemcpyHostToDevice);
    hipMalloc(&dAs, sizeof(float) * ai8.s.size());
    hipMemcpy(dAs, ai8.s.data(), sizeof(float) * ai8.s.size(), hipMemcpyHostToDevice);
    hipMalloc(&dAsum, sizeof(int) * ai8.sum.size());
    hipMemcpy(dAsum, ai8.sum.data(), sizeof(int) * ai8.sum.size(), hipMemcpyHostToDevice);
    hipMalloc(&dAq4, sizeof(unsigned int) * ai4.q.size());
    hipMemcpy(dAq4, ai4.q.data(), sizeof(unsigned int) * ai4.q.size(), hipMemcpyHostToDevice);
    hipMalloc(&dAs4, sizeof(float) * ai4.s.size());
    hipMemcpy(dAs4, ai4.s.data(), sizeof(float) * ai4.s.size(), hipMemcpyHostToDevice);
    hipMalloc(&dAsum4, sizeof(int) * ai4.sum.size());
    hipMemcpy(dAsum4, ai4.sum.data(), sizeof(int) * ai4.sum.size(), hipMemcpyHostToDevice);

    const dim3 block(256);
    for (int f = 0; f < 2; ++f) {
        const char* fname = f == 0 ? "q4_0" : "q4_1";
        const auto cref_w = cpu_ref(a, banks[f], f, mmax, NCHECK, k);
        const auto cref_i8 = cpu_ref_i8(ai8, banks[f], f, M_GEMV, NCHECK, k);
        const auto cref_i4 = cpu_ref_i4(ai4, banks[f], f, M_GEMV, NCHECK, k);
        // Repacked weight + aux arrays for f.
        hipMalloc(&dBw, sizeof(int) * banks[f].w4.size());
        hipMemcpy(dBw, banks[f].w4.data(), sizeof(int) * banks[f].w4.size(), hipMemcpyHostToDevice);
        hipMalloc(&dBw8, sizeof(unsigned int) * banks[f].w8.size());
        hipMemcpy(dBw8, banks[f].w8.data(), sizeof(unsigned int) * banks[f].w8.size(),
                  hipMemcpyHostToDevice);
        hipMalloc(&dBd, sizeof(float) * banks[f].d.size());
        hipMemcpy(dBd, banks[f].d.data(), sizeof(float) * banks[f].d.size(), hipMemcpyHostToDevice);
        hipMalloc(&dBm, sizeof(float) * banks[f].m.size());
        hipMemcpy(dBm, banks[f].m.data(), sizeof(float) * banks[f].m.size(), hipMemcpyHostToDevice);

        // ---------------- mmqv (M = 8) ----------------
        for (int r = 1; r <= 8; r <<= 1) {
            char name[64];
            std::snprintf(name, sizeof name, "%s_mmqv_r%d", fname, r);
            const dim3 grid((n + 255) / 256, (M_GEMV + r - 1) / r);
            check_and_time(name, M_GEMV, n, k, NCHECK, dC, cref_w, nullptr, 1e-2, REP_GEMV, [&] {
                if (f == 0) {
                    switch (r) {
                        case 1: proto_q4_0_mmqv_r1<<<grid, block>>>(dA, dB[0], dC, M_GEMV, n, k); break;
                        case 2: proto_q4_0_mmqv_r2<<<grid, block>>>(dA, dB[0], dC, M_GEMV, n, k); break;
                        case 4: proto_q4_0_mmqv_r4<<<grid, block>>>(dA, dB[0], dC, M_GEMV, n, k); break;
                        case 8: proto_q4_0_mmqv_r8<<<grid, block>>>(dA, dB[0], dC, M_GEMV, n, k); break;
                    }
                } else {
                    switch (r) {
                        case 1: proto_q4_1_mmqv_r1<<<grid, block>>>(dA, dB[1], dC, M_GEMV, n, k); break;
                        case 2: proto_q4_1_mmqv_r2<<<grid, block>>>(dA, dB[1], dC, M_GEMV, n, k); break;
                        case 4: proto_q4_1_mmqv_r4<<<grid, block>>>(dA, dB[1], dC, M_GEMV, n, k); break;
                        case 8: proto_q4_1_mmqv_r8<<<grid, block>>>(dA, dB[1], dC, M_GEMV, n, k); break;
                    }
                }
            });
        }

        // ---------------- dot4 (M = 8) ----------------
        for (int r = 1; r <= 8; r <<= 1) {
            char name[64];
            std::snprintf(name, sizeof name, "%s_dot4_r%d", fname, r);
            const dim3 grid((n + 255) / 256, (M_GEMV + r - 1) / r);
            check_and_time(name, M_GEMV, n, k, NCHECK, dC, cref_w, &cref_i8, 1e-2, REP_GEMV, [&] {
                if (f == 0) {
                    switch (r) {
                        case 1: proto_q4_0_dot4_r1<<<grid, block>>>(dAq, dAs, dAsum, dBw, dBd, dBm, dC, M_GEMV, n, k); break;
                        case 2: proto_q4_0_dot4_r2<<<grid, block>>>(dAq, dAs, dAsum, dBw, dBd, dBm, dC, M_GEMV, n, k); break;
                        case 4: proto_q4_0_dot4_r4<<<grid, block>>>(dAq, dAs, dAsum, dBw, dBd, dBm, dC, M_GEMV, n, k); break;
                        case 8: proto_q4_0_dot4_r8<<<grid, block>>>(dAq, dAs, dAsum, dBw, dBd, dBm, dC, M_GEMV, n, k); break;
                    }
                } else {
                    switch (r) {
                        case 1: proto_q4_1_dot4_r1<<<grid, block>>>(dAq, dAs, dAsum, dBw, dBd, dBm, dC, M_GEMV, n, k); break;
                        case 2: proto_q4_1_dot4_r2<<<grid, block>>>(dAq, dAs, dAsum, dBw, dBd, dBm, dC, M_GEMV, n, k); break;
                        case 4: proto_q4_1_dot4_r4<<<grid, block>>>(dAq, dAs, dAsum, dBw, dBd, dBm, dC, M_GEMV, n, k); break;
                        case 8: proto_q4_1_dot4_r8<<<grid, block>>>(dAq, dAs, dAsum, dBw, dBd, dBm, dC, M_GEMV, n, k); break;
                    }
                }
            });
        }

        // ---------------- dot8 (M = 8) ----------------
        for (int r = 1; r <= 8; r <<= 1) {
            char name[64];
            std::snprintf(name, sizeof name, "%s_dot8_r%d", fname, r);
            const dim3 grid((n + 255) / 256, (M_GEMV + r - 1) / r);
            check_and_time(name, M_GEMV, n, k, NCHECK, dC, cref_w, &cref_i4, 0.1, REP_GEMV, [&] {
                if (f == 0) {
                    switch (r) {
                        case 1: proto_q4_0_dot8_r1<<<grid, block>>>(dAq4, dAs4, dAsum4, dBw8, dBd, dBm, dC, M_GEMV, n, k); break;
                        case 2: proto_q4_0_dot8_r2<<<grid, block>>>(dAq4, dAs4, dAsum4, dBw8, dBd, dBm, dC, M_GEMV, n, k); break;
                        case 4: proto_q4_0_dot8_r4<<<grid, block>>>(dAq4, dAs4, dAsum4, dBw8, dBd, dBm, dC, M_GEMV, n, k); break;
                        case 8: proto_q4_0_dot8_r8<<<grid, block>>>(dAq4, dAs4, dAsum4, dBw8, dBd, dBm, dC, M_GEMV, n, k); break;
                    }
                } else {
                    switch (r) {
                        case 1: proto_q4_1_dot8_r1<<<grid, block>>>(dAq4, dAs4, dAsum4, dBw8, dBd, dBm, dC, M_GEMV, n, k); break;
                        case 2: proto_q4_1_dot8_r2<<<grid, block>>>(dAq4, dAs4, dAsum4, dBw8, dBd, dBm, dC, M_GEMV, n, k); break;
                        case 4: proto_q4_1_dot8_r4<<<grid, block>>>(dAq4, dAs4, dAsum4, dBw8, dBd, dBm, dC, M_GEMV, n, k); break;
                        case 8: proto_q4_1_dot8_r8<<<grid, block>>>(dAq4, dAs4, dAsum4, dBw8, dBd, dBm, dC, M_GEMV, n, k); break;
                    }
                }
            });
        }

        // ---------------- wmma (M = 128; row axis is 16-row tiles) ----------------
        for (int r = 1; r <= 8; r <<= 1) {
            char name[64];
            std::snprintf(name, sizeof name, "%s_wmma_r%d", fname, r);
            const dim3 grid(n / 16, (M_WMMA + 16 * r - 1) / (16 * r));
            const dim3 wblock(32);
            check_and_time(name, M_WMMA, n, k, NCHECK, dC, cref_w, nullptr, 1e-2, REP_WMMA, [&] {
                if (f == 0) {
                    switch (r) {
                        case 1: proto_q4_0_wmma_r1<<<grid, wblock>>>(dA, dB[0], dC, M_WMMA, n, k); break;
                        case 2: proto_q4_0_wmma_r2<<<grid, wblock>>>(dA, dB[0], dC, M_WMMA, n, k); break;
                        case 4: proto_q4_0_wmma_r4<<<grid, wblock>>>(dA, dB[0], dC, M_WMMA, n, k); break;
                        case 8: proto_q4_0_wmma_r8<<<grid, wblock>>>(dA, dB[0], dC, M_WMMA, n, k); break;
                    }
                } else {
                    switch (r) {
                        case 1: proto_q4_1_wmma_r1<<<grid, wblock>>>(dA, dB[1], dC, M_WMMA, n, k); break;
                        case 2: proto_q4_1_wmma_r2<<<grid, wblock>>>(dA, dB[1], dC, M_WMMA, n, k); break;
                        case 4: proto_q4_1_wmma_r4<<<grid, wblock>>>(dA, dB[1], dC, M_WMMA, n, k); break;
                        case 8: proto_q4_1_wmma_r8<<<grid, wblock>>>(dA, dB[1], dC, M_WMMA, n, k); break;
                    }
                }
            });
        }
    }
    std::printf("%s\n", g_fail ? "RESULT: FAIL (a prototype diverged from the f32 reference)"
                               : "RESULT: PASS (all prototypes match the f32 reference)");
    return g_fail ? 1 : 0;
}
