// MMA-operand weight-permutation bake-off (quest Q10).
//
// Question: if weights are permuted ONCE into the exact WMMA fragment register
// layout, does the GEMM hot loop gain enough to pay for the permutation, and at
// which row-reuse factor (R = A tiles sharing one B fragment)?
//
// Design:
//   - The exact layout is derived from rocWMMA itself: a permutation kernel
//     stages B in LDS, runs load_matrix_sync into a matrix_b fragment, and
//     writes the fragment's RAW registers (mb.x) to a permuted buffer indexed
//     [n_tile][k_tile][lane][word]. No hand-derived lane mapping.
//   - The consumer GEMM loads those words straight into mb.x (no LDS staging,
//     no per-tile load_matrix_sync for B) and runs mma_sync for R A-tiles.
//   - The baseline GEMM stages B through LDS per k-tile and load_matrix_sync's
//     it every time (the shape the MMQ engine's unpack-in-loop has).
//   - Both compute the same exact integer product A_int8 x B_int8^T, checked
//     against a CPU reference.
//
// Build + run:
//   hipcc -O3 --offload-arch=gfx1201 --offload-arch=gfx1200 mma_operand_permute.hip -o mma_operand_permute
//   HIP_VISIBLE_DEVICES=0 ./mma_operand_permute

#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace rocwmma;

typedef fragment<matrix_a, 16, 16, 16, int8_t, row_major> FragA;
typedef fragment<matrix_b, 16, 16, 16, int8_t, col_major> FragB;
typedef fragment<accumulator, 16, 16, 16, int32_t> FragC;

#define NW (sizeof(FragB().x) / 4)  // int32 words per lane per B fragment

// --- permutation: R k-tiles per staged LDS block ---------------------------
#define GEN_PERMUTE(R)                                                         \
extern "C" __global__ void permute_r##R(                                        \
    const int8_t* __restrict__ B, int8_t* __restrict__ P, int N, int K)          \
{                                                                              \
    __shared__ int8_t sB[16][16 * (R)];                                          \
    const int nt = blockIdx.x;                                                   \
    const int kt0 = blockIdx.y * (R);                                            \
    const int tid = threadIdx.x;                                                 \
    for (int i = tid; i < 16 * 16 * (R); i += 32) {                              \
        const int c = i / (16 * (R));                                            \
        const int kk = i % (16 * (R));                                           \
        sB[c][kk] = B[(long long)(nt * 16 + c) * K + kt0 * 16 + kk];             \
    }                                                                          \
    __syncthreads();                                                            \
    _Pragma("unroll")                                                           \
    for (int r = 0; r < (R); ++r) {                                              \
        FragB mb;                                                               \
        load_matrix_sync(mb, &sB[0][r * 16], 16 * (R));                         \
        const int lane = tid & 31;                                               \
        const int nw = (int)(sizeof(mb.x) / 4);                                  \
        for (int wd = 0; wd < nw; ++wd) {                                        \
            int word = 0;                                                       \
            for (int t = 0; t < 4; ++t)                                          \
                word |= ((int)(unsigned char)mb.x[wd * 4 + t]) << (8 * t);       \
            ((int*)P)[(((long long)nt * (K / 16) + kt0 + r) * 32 + lane) * nw + wd] = word; \
        }                                                                       \
    }                                                                          \
}
GEN_PERMUTE(1)
GEN_PERMUTE(2)
GEN_PERMUTE(4)
GEN_PERMUTE(8)

// --- consumer: permuted B fragment, R A-tiles per B fragment ---------------
#define GEN_GEMM_PERM_R(R)                                                      \
extern "C" __global__ void gemm_perm_r##R(                                      \
    const int8_t* __restrict__ A, const int* __restrict__ P,                     \
    float* __restrict__ C, int M, int N, int K)                                  \
{                                                                              \
    const int nt = blockIdx.x;                                                   \
    const int mg = blockIdx.y;                                                   \
    const int lane = threadIdx.x & 31;                                           \
    __shared__ int32_t sC[256];                                                 \
    FragC c[R];                                                                 \
    _Pragma("unroll") for (int r = 0; r < (R); ++r) fill_fragment(c[r], 0);       \
    for (int kt = 0; kt < K / 16; kt++) {                                        \
        FragB mb;                                                               \
        const int nw = (int)(sizeof(mb.x) / 4);                                  \
        for (int wd = 0; wd < nw; ++wd) {                                        \
            const int word = P[(((long long)nt * (K / 16) + kt) * 32 + lane) * nw + wd]; \
            for (int t = 0; t < 4; ++t) mb.x[wd * 4 + t] = (int8_t)((word >> (8 * t)) & 0xFF); \
        }                                                                       \
        _Pragma("unroll")                                                       \
        for (int r = 0; r < (R); ++r) {                                          \
            FragA ma;                                                           \
            const int row0 = (mg * (R) + r) * 16;                                \
            load_matrix_sync(ma, A + (long long)row0 * K + kt * 16, K);          \
            mma_sync(c[r], ma, mb, c[r]);                                        \
        }                                                                       \
    }                                                                          \
    _Pragma("unroll")                                                           \
    for (int r = 0; r < (R); ++r) {                                              \
        store_matrix_sync(sC, c[r], 16, mem_row_major);                         \
        __syncthreads();                                                        \
        for (int i = threadIdx.x; i < 256; i += 32) {                            \
            const int rr = i / 16, cc = i % 16;                                  \
            const int row = (mg * (R) + r) * 16 + rr;                            \
            const int col = nt * 16 + cc;                                        \
            if (row < M && col < N) C[(long long)row * N + col] = (float)sC[i];  \
        }                                                                       \
        __syncthreads();                                                        \
    }                                                                           \
}
GEN_GEMM_PERM_R(1)
GEN_GEMM_PERM_R(2)
GEN_GEMM_PERM_R(4)
GEN_GEMM_PERM_R(8)

// --- baseline: B staged through LDS and load_matrix_sync'd per k-tile ------
#define GEN_GEMM_BASE_R(R)                                                      \
extern "C" __global__ void gemm_base_r##R(                                      \
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,                  \
    float* __restrict__ C, int M, int N, int K)                                  \
{                                                                              \
    const int nt = blockIdx.x;                                                   \
    const int mg = blockIdx.y;                                                   \
    const int lane = threadIdx.x & 31;                                           \
    __shared__ int8_t sB[16][16];                                                \
    __shared__ int32_t sC[256];                                                 \
    FragC c[R];                                                                 \
    _Pragma("unroll") for (int r = 0; r < (R); ++r) fill_fragment(c[r], 0);       \
    for (int kt = 0; kt < K / 16; kt++) {                                        \
        for (int i = threadIdx.x; i < 256; i += 32) {                            \
            const int ccol = i & 15;                                             \
            const int kk = i >> 4;                                               \
            sB[ccol][kk] = B[(long long)(nt * 16 + ccol) * K + kt * 16 + kk];    \
        }                                                                       \
        __syncthreads();                                                        \
        FragB mb;                                                               \
        load_matrix_sync(mb, &sB[0][0], 16);                                     \
        _Pragma("unroll")                                                       \
        for (int r = 0; r < (R); ++r) {                                          \
            FragA ma;                                                           \
            const int row0 = (mg * (R) + r) * 16;                                \
            load_matrix_sync(ma, A + (long long)row0 * K + kt * 16, K);          \
            mma_sync(c[r], ma, mb, c[r]);                                        \
        }                                                                       \
        __syncthreads();                                                        \
    }                                                                          \
    _Pragma("unroll")                                                           \
    for (int r = 0; r < (R); ++r) {                                              \
        store_matrix_sync(sC, c[r], 16, mem_row_major);                         \
        __syncthreads();                                                        \
        for (int i = threadIdx.x; i < 256; i += 32) {                            \
            const int rr = i / 16, cc = i % 16;                                  \
            const int row = (mg * (R) + r) * 16 + rr;                            \
            const int col = nt * 16 + cc;                                        \
            if (row < M && col < N) C[(long long)row * N + col] = (float)sC[i];  \
        }                                                                       \
        __syncthreads();                                                        \
    }                                                                           \
}
GEN_GEMM_BASE_R(1)
GEN_GEMM_BASE_R(2)
GEN_GEMM_BASE_R(4)
GEN_GEMM_BASE_R(8)

// --- K=32 4-bit MMA feasibility probe (compile-time question) --------------
// The ISA lists V_WMMA_I32_16X16X32_IU4 (4-bit operands, K=32). rocWMMA's
// 16x16x16 int8 fragments are the supported shape here; a 16x16x32 int8
// fragment would need the ISA's IU4 operand packing exposed, which this
// rocWMMA version does not provide (the K=32 shapes it knows are f16/bf16).
// The probe below only compiles when rocWMMA accepts the shape.
#if defined(PROTO_TRY_K32)
typedef fragment<matrix_a, 16, 16, 32, int8_t, row_major> FragA32;
typedef fragment<matrix_b, 16, 16, 32, int8_t, col_major> FragB32;
typedef fragment<accumulator, 16, 16, 32, int32_t> FragC32;
extern "C" __global__ void k32_probe(const int8_t* A, const int8_t* B, int32_t* out) {
    FragA32 ma;
    FragB32 mb;
    FragC32 c;
    fill_fragment(c, 0);
    load_matrix_sync(ma, A, 32);
    load_matrix_sync(mb, B, 32);
    mma_sync(c, ma, mb, c);
    out[threadIdx.x] = c.x[0];
}
#endif

static bool g_fail = false;

static void check_region(const char* tag, const std::vector<float>& c,
                         const std::vector<int>& ref, int M, int N, int rows,
                         int cols) {
    double worst = 0.0;
    for (int r = 0; r < rows; ++r) {
        for (int cc = 0; cc < cols; ++cc) {
            worst = std::max(worst, (double)std::fabs(c[(size_t)r * N + cc] - (float)ref[(size_t)r * cols + cc]));
        }
    }
    const bool ok = worst == 0.0;
    if (!ok) g_fail = true;
    std::printf("%-14s maxabs vs int reference %.3e %s\n", tag, worst, ok ? "ok" : "FAIL");
}

int main() {
    hipDeviceProp_t prop;
    hipGetDeviceProperties(&prop, 0);
    std::printf("device: %s (%s)\n", prop.name, prop.gcnArchName);
    const int M = 128, N = 8192, K = 4096;

    std::vector<int8_t> hA((size_t)M * K), hB((size_t)N * K);
    unsigned st = 7u;
    for (auto& v : hA) {
        st = st * 1664525u + 1013904223u;
        v = (int8_t)((st >> 16) % 17) - 8;
    }
    for (auto& v : hB) {
        st = st * 1664525u + 1013904223u;
        v = (int8_t)((st >> 16) % 17) - 8;
    }

    int8_t *dA = nullptr, *dB = nullptr, *dP = nullptr;
    float* dC = nullptr;
    hipMalloc(&dA, hA.size());
    hipMalloc(&dB, hB.size());
    hipMalloc(&dP, hB.size());
    hipMalloc(&dC, sizeof(float) * (size_t)M * N);
    hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice);
    hipMemcpy(dB, hB.data(), hB.size(), hipMemcpyHostToDevice);

    // Integer reference for the checked region.
    const int CHECK_R = 16, CHECK_C = 16;
    std::vector<int> ref((size_t)CHECK_R * CHECK_C, 0);
    for (int r = 0; r < CHECK_R; ++r) {
        for (int cc = 0; cc < CHECK_C; ++cc) {
            int acc = 0;
            for (int kk = 0; kk < K; ++kk) acc += (int)hA[(size_t)r * K + kk] * (int)hB[(size_t)cc * K + kk];
            ref[(size_t)r * CHECK_C + cc] = acc;
        }
    }

    const dim3 block(32);
    // Permute once (r8 is the widest permutation), then check every consumer.
    {
        const dim3 grid(N / 16, K / (16 * 8));
        permute_r8<<<grid, block>>>(dB, dP, N, K);
        hipDeviceSynchronize();
    }
    auto read_c = [&]() {
        std::vector<float> h((size_t)M * N);
        hipMemcpy(h.data(), dC, sizeof(float) * h.size(), hipMemcpyDeviceToHost);
        return h;
    };
    for (int r : {1, 2, 4, 8}) {
        const dim3 grid(N / 16, M / (16 * r));
        char tag[64];
        switch (r) {
            case 1: gemm_base_r1<<<grid, block>>>(dA, dB, dC, M, N, K); break;
            case 2: gemm_base_r2<<<grid, block>>>(dA, dB, dC, M, N, K); break;
            case 4: gemm_base_r4<<<grid, block>>>(dA, dB, dC, M, N, K); break;
            case 8: gemm_base_r8<<<grid, block>>>(dA, dB, dC, M, N, K); break;
        }
        hipDeviceSynchronize();
        std::snprintf(tag, sizeof tag, "base_r%d", r);
        check_region(tag, read_c(), ref, M, N, CHECK_R, CHECK_C);
    }
    for (int r : {1, 2, 4, 8}) {
        const dim3 grid(N / 16, M / (16 * r));
        char tag[64];
        switch (r) {
            case 1: gemm_perm_r1<<<grid, block>>>(dA, (int*)dP, dC, M, N, K); break;
            case 2: gemm_perm_r2<<<grid, block>>>(dA, (int*)dP, dC, M, N, K); break;
            case 4: gemm_perm_r4<<<grid, block>>>(dA, (int*)dP, dC, M, N, K); break;
            case 8: gemm_perm_r8<<<grid, block>>>(dA, (int*)dP, dC, M, N, K); break;
        }
        hipDeviceSynchronize();
        std::snprintf(tag, sizeof tag, "perm_r%d", r);
        check_region(tag, read_c(), ref, M, N, CHECK_R, CHECK_C);
    }

    // Timing.
    auto time_ms = [&](int reps, auto fn) {
        fn();
        hipDeviceSynchronize();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) fn();
        hipDeviceSynchronize();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
    };
    const double flops = 2.0 * M * N * K;
    for (int r : {1, 2, 4, 8}) {
        const dim3 grid(N / 16, M / (16 * r));
        const double tb = time_ms(20, [&] {
            switch (r) {
                case 1: gemm_base_r1<<<grid, block>>>(dA, dB, dC, M, N, K); break;
                case 2: gemm_base_r2<<<grid, block>>>(dA, dB, dC, M, N, K); break;
                case 4: gemm_base_r4<<<grid, block>>>(dA, dB, dC, M, N, K); break;
                case 8: gemm_base_r8<<<grid, block>>>(dA, dB, dC, M, N, K); break;
            }
        });
        const double tp = time_ms(20, [&] {
            switch (r) {
                case 1: gemm_perm_r1<<<grid, block>>>(dA, (int*)dP, dC, M, N, K); break;
                case 2: gemm_perm_r2<<<grid, block>>>(dA, (int*)dP, dC, M, N, K); break;
                case 4: gemm_perm_r4<<<grid, block>>>(dA, (int*)dP, dC, M, N, K); break;
                case 8: gemm_perm_r8<<<grid, block>>>(dA, (int*)dP, dC, M, N, K); break;
            }
        });
        std::printf("r%d  base %8.3f ms (%6.2f TF/s)   perm %8.3f ms (%6.2f TF/s)   gain %.2fx\n",
                    r, tb, flops / (tb * 1e-3) / 1e12, tp, flops / (tp * 1e-3) / 1e12, tb / tp);
    }
    // Permutation cost itself (r1/r2/r4/r8 over the whole bank).
    for (int r : {1, 2, 4, 8}) {
        const dim3 grid(N / 16, K / (16 * r));
        const double tp = time_ms(20, [&] {
            switch (r) {
                case 1: permute_r1<<<grid, block>>>(dB, dP, N, K); break;
                case 2: permute_r2<<<grid, block>>>(dB, dP, N, K); break;
                case 4: permute_r4<<<grid, block>>>(dB, dP, N, K); break;
                case 8: permute_r8<<<grid, block>>>(dB, dP, N, K); break;
            }
        });
        std::printf("permute_r%d  %8.3f ms once for the whole bank\n", r, tp);
    }
    std::printf("%s\n", g_fail ? "RESULT: FAIL" : "RESULT: PASS (permuted and baseline GEMMs match the integer reference)");
    return g_fail ? 1 : 0;
}
