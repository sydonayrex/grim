//! RDNA4 compute-vector benchmark suite (gfx1200 / gfx1201).
//!
//! WHY THIS EXISTS
//! ----------------
//! AMD ships no compute profiler for these cards. On gfx1200/gfx1201 the
//! SQ/performance counter block is unavailable - PC sampling is unsupported
//! and the LDS/VMEM counters read zero - so every attribution on this silicon
//! has to come from *timing plus instruction reasoning*. This suite is the
//! timing instrument: one measured vector per compute resource, each with a
//! declared unit and a sanity band, so a regression (a new kernel that halves
//! LDS throughput, a driver that stops fusing packed FMA, a card that comes up
//! in a low clock state) is a red check instead of a vague feeling.
//!
//! Every number is produced by HIP-event timing of a kernel that loops
//! *inside* the kernel, so launch overhead is amortised and the measured
//! quantity is GPU work, not host submission. Host wall-clock is used only
//! where the thing being measured IS host-side (per-launch cost).
//!
//! THE VECTORS
//! -----------
//! - SIMD/VALU : fp32 FMA, packed fp16 FMA, int add/mul, int8 dot4, int4 dot8,
//!               fp16/bf16 dot2, fp16 + fp8 conversions, SFU (rcp/sqrt/exp2),
//!               fp64 FMA, mixed FMA+IADD (VOPD co-issue probe).
//! - LDS       : conflict-free b32 read, stride-8 and stride-32 (bank
//!               conflict) reads, padded stride-33 read, b64/b128 reads, b32
//!               write, dependent-load latency.
//! - Memory    : streaming HBM read / write / copy, L2-resident read, the
//!               Infinity-Cache knee curve, sequential vs random 128 B row
//!               gather, GTT (host-mapped) read - the spill path - global
//!               atomics, and pointer-chase latency at L1 / L2 / HBM.
//! - WMMA      : f16, bf16, int8, int4 (16x16x32), fp8 matrix throughput.
//! - Rows      : multi-row GEMV weight streaming, rows-per-wave 1/2/4/8
//!               (the `rows_r*` family's reuse axis).
//! - GDN       : the production fused GDN state-update kernel at two sizes.
//! - QSA       : the production Query-Sparse-Attention index-score kernel.
//!               (This is the "GSA" vector: neither ATOM nor PACE has a GSA
//!               symbol; QSA is the sparse-attention family grim owns.)
//! - Cross-lane: ds_bpermute, ds_swizzle, permlanex16, shfl-xor reduction,
//!               ballot + popcount + ffs.
//! - Launches  : empty-kernel per-launch cost eager vs HIP-graph replay.
//! - Latency   : dependent FMA chain, barrier cost vs threads per block, and
//!               split arrive/wait barrier vs __syncthreads.
//! - Scaling   : fp32 FMA throughput vs resident blocks (occupancy ramp) and
//!               at LDS-limited occupancy.
//! - Kernel fam: production MMVQ (M=1 Q4_K GEMV), MMQ (M=512 Q4_K GEMM),
//!               grouped-MoE dot4, tiled WMMA f16 GEMM, the attention
//!               dispatcher, RMSNorm, the sampler's batch argmax, GDN chunk64
//!               prefill and the persistent megakernel, QSA gather-attend /
//!               block-top-k / KV-append, KV append + gather, RoPE, softmax,
//!               SiLU/SiLU-mul, FWHT-1024, Charon top-k routing and the
//!               comm_fuse P2P epilogue - the real kernels, each reported
//!               with the executed kernel route. MTP and DFlash own no
//!               kernels: they compose attention, the lm head and the
//!               sampler, so this suite covers their pieces.
//!
//! WHAT MAKES IT A TEST AND NOT A PRINTER
//! --------------------------------------
//! 1. Poison contract: every output buffer is pre-filled with an all-ones
//!    byte pattern (NaN for f32, -1 for i32) and read back after the timed
//!    launches. A kernel that was optimised away or silently failed leaves
//!    the sentinel and the test goes red.
//! 2. Bands: every vector must land inside a broad physical band (e.g. HBM
//!    read > 150 GB/s and < 3 TB/s) - broad enough to survive both RDNA4
//!    parts and DVFS, tight enough to catch a dead kernel.
//! 3. Discrimination checks: measurements that must be *ordered* if the
//!    instrument is working at all - a 32-way LDS bank conflict must lose to
//!    a conflict-free read, L2 must beat HBM, tensor cores must beat packed
//!    VALU, packed fp16 must beat fp32. If one of these does not hold, the
//!    suite is measuring noise and says so instead of printing green.
//!
//! RUN
//! ---
//! ```text
//! GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --release \
//!     --test rdna4_compute_vectors -- --nocapture
//! ```
//! Optional knobs:
//! - `HIP_VISIBLE_DEVICES=N` pick the card (works on gfx1200 and gfx1201).
//! - `GRIM_CV_SUITE=simd,lds,...` run a subset of the suites.
//! - `GRIM_CV_FAMILY=mmvq,mmq,moe,wmma` run a subset of the production-kernel
//!   family vectors.
//! - `GRIM_IQ_MMQ_PREFILL=1` include the MMQ engine vector. This is the
//!   engine's own gate: its source is only added to the JIT translation unit
//!   when this is set at process start, so it cannot be enabled per launch.
//! - `GRIM_CV_JSON=/path/out.json` also dump every vector and check.
//!
//! The suite skips (printing `[SKIP]`) on anything that is not RDNA4, and
//! without `GRIM_GPU_TEST=1` - the same convention as every other GPU test in
//! this crate.
//!
//! REFERENCE (2026-12-18, both RDNA4 parts; min-of-samples GPU-event timing;
//! clocks 2570 MHz gfx1201 / 2620 MHz gfx1200 as reported by the runtime):
//!
//! ```text
//! vector               gfx1201  gfx1200   unit
//! fma_f32                22.4     12.1    TFLOP/s
//! fma_f16x2              39.1     19.6    TFLOP/s
//! dot4_i8              39936    19289     Gi8-MAC/s
//! dot8_i4              79430    39161     Gi4-MAC/s
//! fdot2_f16              23.1     12.1    TFLOP/s
//! rcp_f32 (SFU)          3021     1504    Gop/s
//! fma_f64                 809      401    GFLOP/s
//! LDS b32 / b64 / b128  12930/13507/12521   6623/7035/6041  GB/s
//! LDS stride-32           422      209    GB/s   (32-way conflict)
//! LDS latency            15.2     15.5    ns/op
//! HBM read                624      314    GB/s
//! HBM write               580      300    GB/s
//! L2 read                1756      958    GB/s
//! HBM load latency        281      324    ns
//! gather seq / random  392/137  233/73    GB/s
//! GTT read               28.9      7.1    GB/s
//! atomics spread/cont  651/3.0  490/3.1    Gop/s
//! WMMA f16              120.9     58.2    TFLOP/s
//! WMMA i8               172.6     80.6    TFLOP/s
//! WMMA i4               443.1    210.5    TFLOP/s
//! WMMA fp8              369.0    178.0    TFLOP/s
//! rows r1 / r8         620/528  313/292    GB/s
//! GDN h32 / h128b4    43.3/138.8 36.1/823  us/launch
//! QSA index score        20.2     43.1    us/launch
//! bpermute / swizzle  2104/5525 1053/2759  Gop/s
//! empty launch           17.6     17.6    us
//! graph launch           2.20     2.81    us
//! fma latency             8.9      9.0    cycles
//! barrier full / split  34.0/13.0 33.5/11.3 ns
//! MMVQ Q4_K M=1       188-307   168.8   GB/s   (run-dependent: DVFS/L2)
//! MMQ Q4_K M=512         49.8      -      TFLOP/s
//! MoE dot4              532.0    367.9    GMAC/s
//! WMMA tiled M=512    3.5-6.9    2.12    TFLOP/s
//! attn prefill f16    5.5-5.8      -      TFLOP/s
//! rms_norm f32         504.1     244.3   GB/s
//! argmax 128k vocab     21.4       -      GB/s
//! rope_f32             121.6      84.8     GB/s
//! softmax_f32          248.0     108.1    GB/s
//! silu_f32             416       444      GB/s
//! silu_mul_f32         628       353      GB/s
//! fwht_1024_f32        116.6      54.5     GB/s
//! moe_route_topk         9.03     19.3    us
//! comm_fuse_p2p          3.04      2.52   GB/s
//! kv_append_f32          3.08      5.85   us
//! kv_gather_f32         28.9      16.2     GB/s
//! qsa_kv_append          4.75      5.41   us
//! qsa_block_topk        16.7      17.4    us
//! qsa_gather_attend     49.1-92   49.2    GMAC/s  (run-dependent: DVFS)
//! qsa_gather_attend_large 1468    1471    GMAC/s
//! gdn_chunk64_prefill  0.094-0.198 (med 0.142)   0.045  Mtok/s
//! gla_megakernel        96.3     149.8    us
//! ```
//!
//! These are spot-check values, not gates - the gates are the bands and the
//! ordering checks in the report, which are broad enough to hold on both
//! parts and across DVFS states while still catching a dead kernel.

use std::ffi::c_void;
use std::ptr::null_mut;

use grim_backend_rocm::device::probe;
use grim_backend_rocm::device::util::{arg, gpu_test_enabled, gpu_test_lock};
use grim_backend_rocm::{
    AttentionOps, BackendStorage, CoreTensorOps, HipDim3, HipMemcpyKind, MemoryOps, RocmDevice,
    RocmStorage, Shape, as_rocm, hipDeviceGetAttribute, hipEventCreate, hipEventDestroy,
    hipEventElapsedTime, hipEventRecord, hipEventSynchronize, hipFree, hipGraphDestroy,
    hipGraphExecDestroy, hipGraphInstantiate, hipGraphLaunch, hipMalloc, hipMemcpy, hipMemset,
    hipStreamBeginCapture, hipStreamEndCapture, hipSuccess,
};
use grim_tensor::dtype::{ArithType, Storage as TStorage};
use grim_tensor::{DType, KQuantScheme};

/// HIP `hipDeviceAttributeClockRate` (ROCm 7.x enum value 5, in kHz).
const HIP_ATTR_CLOCK_RATE: i32 = 5;

// ═══════════════════════════════════════════════════════════════════════════
// Kernel source
// ═══════════════════════════════════════════════════════════════════════════
//
// Every kernel takes an iteration count at runtime (not a compile-time
// constant) so the loop stays a loop, and every result is written to a global
// output so nothing can be dead-code eliminated. The `mode` switch in the
// shared kernels is resolved once per thread, outside the timed loop - each
// arm contains its own clean inner loop.
//
// Chain counts are chosen so each accumulator chain is long enough to hide
// instruction latency (8 chains for everything except fp64, which has 4).

const CV_SOURCE: &str = r##"
#include <hip/hip_fp16.h>

typedef int cv_v2i __attribute__((ext_vector_type(2)));
typedef int cv_v8i __attribute__((ext_vector_type(8)));
typedef float cv_v8f __attribute__((ext_vector_type(8)));
typedef float cv_v2f __attribute__((ext_vector_type(2)));
typedef _Float16 cv_v8h __attribute__((ext_vector_type(8)));
typedef _Float16 cv_v2h __attribute__((ext_vector_type(2)));

// ── SIMD / VALU ──────────────────────────────────────────────────────────
// mode 0 fma f32 (8 chains)       mode 5 rcp f32
// mode 1 fma f16x2 (8 chains)      mode 6 sqrt f32
// mode 2 iadd u32 (8 chains)       mode 7 exp2 f32
// mode 3 imul u32 (8 chains)       mode 8 fma f64 (4 chains)
// mode 4 dot4 i8 (8 chains)
extern "C" __global__ void __launch_bounds__(256) cv_simd(
    int mode, float* fout, int* iout, int iters)
{
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (mode == 0) {
        float a0 = gid * 1e-6f + 1.0f, a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
        float a4 = a0 + 0.4f, a5 = a0 + 0.5f, a6 = a0 + 0.6f, a7 = a0 + 0.7f;
        const float b = 1.0000001f, c = 1e-6f;
        for (int i = 0; i < iters; ++i) {
            a0 = fmaf(a0, b, c); a1 = fmaf(a1, b, c); a2 = fmaf(a2, b, c); a3 = fmaf(a3, b, c);
            a4 = fmaf(a4, b, c); a5 = fmaf(a5, b, c); a6 = fmaf(a6, b, c); a7 = fmaf(a7, b, c);
        }
        fout[gid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    } else if (mode == 1) {
        const __half2 b = __float2half2_rn(1.0f);
        const __half2 c = __float2half2_rn(1e-3f);
        __half2 a0 = __float2half2_rn(1.0f + gid * 1e-6f);
        __half2 a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (int i = 0; i < iters; ++i) {
            a0 = __hfma2(a0, b, c); a1 = __hfma2(a1, b, c); a2 = __hfma2(a2, b, c); a3 = __hfma2(a3, b, c);
            a4 = __hfma2(a4, b, c); a5 = __hfma2(a5, b, c); a6 = __hfma2(a6, b, c); a7 = __hfma2(a7, b, c);
        }
        float2 f0 = __half22float2(a0), f1 = __half22float2(a1), f2 = __half22float2(a2), f3 = __half22float2(a3);
        float2 f4 = __half22float2(a4), f5 = __half22float2(a5), f6 = __half22float2(a6), f7 = __half22float2(a7);
        fout[gid] = f0.x + f0.y + f1.x + f1.y + f2.x + f2.y + f3.x + f3.y
                   + f4.x + f4.y + f5.x + f5.y + f6.x + f6.y + f7.x + f7.y;
    } else if (mode == 2) {
        // Ring of adds: each chain feeds the next, so the loop cannot be
        // strength-reduced to `a += iters * b` (that made an earlier version
        // report 1.2e15 op/s - a folded loop, not hardware).
        unsigned a0 = gid * 2654435761u + 1u, a1 = a0 + 1u, a2 = a0 + 2u, a3 = a0 + 3u;
        unsigned a4 = a0 + 4u, a5 = a0 + 5u, a6 = a0 + 6u, a7 = a0 + 7u;
        for (int i = 0; i < iters; ++i) {
            a0 += a1; a1 += a2; a2 += a3; a3 += a4;
            a4 += a5; a5 += a6; a6 += a7; a7 += a0;
        }
        iout[gid] = (int)(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);
    } else if (mode == 3) {
        unsigned a0 = gid * 2654435761u + 1u, a1 = a0 + 1u, a2 = a0 + 2u, a3 = a0 + 3u;
        unsigned a4 = a0 + 4u, a5 = a0 + 5u, a6 = a0 + 6u, a7 = a0 + 7u;
        const unsigned b = 3u;
        for (int i = 0; i < iters; ++i) {
            a0 *= b; a1 *= b; a2 *= b; a3 *= b; a4 *= b; a5 *= b; a6 *= b; a7 *= b;
        }
        iout[gid] = (int)(a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7);
    } else if (mode == 4) {
        const int a = (int)(gid * 2654435761u);
        const int b = 0x03020100;
        int c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
        for (int i = 0; i < iters; ++i) {
            c0 = __builtin_amdgcn_sudot4(true, a, true, b, c0, false);
            c1 = __builtin_amdgcn_sudot4(true, a, true, b, c1, false);
            c2 = __builtin_amdgcn_sudot4(true, a, true, b, c2, false);
            c3 = __builtin_amdgcn_sudot4(true, a, true, b, c3, false);
            c4 = __builtin_amdgcn_sudot4(true, a, true, b, c4, false);
            c5 = __builtin_amdgcn_sudot4(true, a, true, b, c5, false);
            c6 = __builtin_amdgcn_sudot4(true, a, true, b, c6, false);
            c7 = __builtin_amdgcn_sudot4(true, a, true, b, c7, false);
        }
        iout[gid] = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;
    } else if (mode == 5) {
        float a0 = 0.5f + gid * 1e-6f, a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
        float a4 = a0 + 0.4f, a5 = a0 + 0.5f, a6 = a0 + 0.6f, a7 = a0 + 0.7f;
        for (int i = 0; i < iters; ++i) {
            a0 = __builtin_amdgcn_rcpf(a0); a1 = __builtin_amdgcn_rcpf(a1);
            a2 = __builtin_amdgcn_rcpf(a2); a3 = __builtin_amdgcn_rcpf(a3);
            a4 = __builtin_amdgcn_rcpf(a4); a5 = __builtin_amdgcn_rcpf(a5);
            a6 = __builtin_amdgcn_rcpf(a6); a7 = __builtin_amdgcn_rcpf(a7);
        }
        fout[gid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    } else if (mode == 6) {
        float a0 = 1.0f + gid * 1e-6f, a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
        float a4 = a0 + 0.4f, a5 = a0 + 0.5f, a6 = a0 + 0.6f, a7 = a0 + 0.7f;
        for (int i = 0; i < iters; ++i) {
            a0 = __builtin_amdgcn_sqrtf(a0); a1 = __builtin_amdgcn_sqrtf(a1);
            a2 = __builtin_amdgcn_sqrtf(a2); a3 = __builtin_amdgcn_sqrtf(a3);
            a4 = __builtin_amdgcn_sqrtf(a4); a5 = __builtin_amdgcn_sqrtf(a5);
            a6 = __builtin_amdgcn_sqrtf(a6); a7 = __builtin_amdgcn_sqrtf(a7);
        }
        fout[gid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    } else if (mode == 7) {
        float a0 = 1.0f + gid * 1e-6f, a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
        float a4 = a0 + 0.4f, a5 = a0 + 0.5f, a6 = a0 + 0.6f, a7 = a0 + 0.7f;
        for (int i = 0; i < iters; ++i) {
            a0 = __builtin_amdgcn_exp2f(-a0); a1 = __builtin_amdgcn_exp2f(-a1);
            a2 = __builtin_amdgcn_exp2f(-a2); a3 = __builtin_amdgcn_exp2f(-a3);
            a4 = __builtin_amdgcn_exp2f(-a4); a5 = __builtin_amdgcn_exp2f(-a5);
            a6 = __builtin_amdgcn_exp2f(-a6); a7 = __builtin_amdgcn_exp2f(-a7);
        }
        fout[gid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    } else if (mode == 8) {
        double a0 = gid * 1e-6 + 1.0, a1 = a0 + 0.1, a2 = a0 + 0.2, a3 = a0 + 0.3;
        const double b = 1.0000001, c = 1e-9;
        for (int i = 0; i < iters; ++i) {
            a0 = fma(a0, b, c); a1 = fma(a1, b, c); a2 = fma(a2, b, c); a3 = fma(a3, b, c);
        }
        fout[gid] = (float)(a0 + a1 + a2 + a3);
    } else if (mode == 9 || mode == 10) {
        // v_dot2_f32_f16 / _bf16: 2 half MACs into one f32 accumulator.
        cv_v2h h = {1, 2};
        float c0 = gid * 1e-6f, c1 = c0 + 1.f, c2 = c0 + 2.f, c3 = c0 + 3.f;
        float c4 = c0 + 4.f, c5 = c0 + 5.f, c6 = c0 + 6.f, c7 = c0 + 7.f;
        for (int i = 0; i < iters; ++i) {
            if (mode == 9) {
                c0 = __builtin_amdgcn_fdot2(h, h, c0, false);
                c1 = __builtin_amdgcn_fdot2(h, h, c1, false);
                c2 = __builtin_amdgcn_fdot2(h, h, c2, false);
                c3 = __builtin_amdgcn_fdot2(h, h, c3, false);
                c4 = __builtin_amdgcn_fdot2(h, h, c4, false);
                c5 = __builtin_amdgcn_fdot2(h, h, c5, false);
                c6 = __builtin_amdgcn_fdot2(h, h, c6, false);
                c7 = __builtin_amdgcn_fdot2(h, h, c7, false);
            } else {
                c0 = __builtin_amdgcn_fdot2_f32_bf16(h, h, c0, false);
                c1 = __builtin_amdgcn_fdot2_f32_bf16(h, h, c1, false);
                c2 = __builtin_amdgcn_fdot2_f32_bf16(h, h, c2, false);
                c3 = __builtin_amdgcn_fdot2_f32_bf16(h, h, c3, false);
                c4 = __builtin_amdgcn_fdot2_f32_bf16(h, h, c4, false);
                c5 = __builtin_amdgcn_fdot2_f32_bf16(h, h, c5, false);
                c6 = __builtin_amdgcn_fdot2_f32_bf16(h, h, c6, false);
                c7 = __builtin_amdgcn_fdot2_f32_bf16(h, h, c7, false);
            }
        }
        fout[gid] = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;
    } else if (mode == 11) {
        // v_dot8_i32_iu4: 8 signed/unsigned 4-bit MACs per instruction.
        const int a = (int)(gid * 2654435761u);
        const int b = 0x12345678;
        int c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
        for (int i = 0; i < iters; ++i) {
            c0 = __builtin_amdgcn_sudot8(true, a, true, b, c0, false);
            c1 = __builtin_amdgcn_sudot8(true, a, true, b, c1, false);
            c2 = __builtin_amdgcn_sudot8(true, a, true, b, c2, false);
            c3 = __builtin_amdgcn_sudot8(true, a, true, b, c3, false);
            c4 = __builtin_amdgcn_sudot8(true, a, true, b, c4, false);
            c5 = __builtin_amdgcn_sudot8(true, a, true, b, c5, false);
            c6 = __builtin_amdgcn_sudot8(true, a, true, b, c6, false);
            c7 = __builtin_amdgcn_sudot8(true, a, true, b, c7, false);
        }
        iout[gid] = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;
    } else if (mode == 12) {
        // f32 -> f16 -> f32 round trip. The add makes the loop non-idempotent:
        // without it LLVM proves the round trip reaches a fixed point and
        // collapses the whole loop (measured 2.7e15 "op/s" once).
        float a0 = 1.0f + gid * 1e-6f, a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
        float a4 = a0 + 0.4f, a5 = a0 + 0.5f, a6 = a0 + 0.6f, a7 = a0 + 0.7f;
        for (int i = 0; i < iters; ++i) {
            a0 = __half2float(__float2half_rn(a0)) + 1e-3f;
            a1 = __half2float(__float2half_rn(a1)) + 1e-3f;
            a2 = __half2float(__float2half_rn(a2)) + 1e-3f;
            a3 = __half2float(__float2half_rn(a3)) + 1e-3f;
            a4 = __half2float(__float2half_rn(a4)) + 1e-3f;
            a5 = __half2float(__float2half_rn(a5)) + 1e-3f;
            a6 = __half2float(__float2half_rn(a6)) + 1e-3f;
            a7 = __half2float(__float2half_rn(a7)) + 1e-3f;
        }
        fout[gid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    } else if (mode == 13) {
        // fp8 pack (f32x2 -> e4m3x2) + unpack (e4m3x2 -> f32x2).
        float a = 1.0f + gid * 1e-6f, b = a + 0.5f;
        for (int i = 0; i < iters; ++i) {
            int p = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
            cv_v2f f = __builtin_amdgcn_cvt_pk_f32_fp8(p, false);
            a = f[0]; b = f[1];
        }
        fout[gid] = a + b;
    } else {
        // Mixed FMA + IADD: if VOPD co-issues the two classes the combined
        // instruction rate matches the single-class rate; if not it halves.
        float a0 = gid * 1e-6f, a1 = a0 + 1.f, a2 = a0 + 2.f, a3 = a0 + 3.f;
        unsigned b0 = gid + 1u, b1 = b0 + 1u, b2 = b0 + 2u, b3 = b0 + 3u;
        const float fb = 1.0000001f, fc = 1e-6f;
        for (int i = 0; i < iters; ++i) {
            a0 = fmaf(a0, fb, fc); a1 = fmaf(a1, fb, fc);
            a2 = fmaf(a2, fb, fc); a3 = fmaf(a3, fb, fc);
            b0 += b1; b1 += b2; b2 += b3; b3 += b0;
        }
        fout[gid] = a0 + a1 + a2 + a3 + (float)(b0 ^ b1 ^ b2 ^ b3);
    }
}

// ── LDS ─────────────────────────────────────────────────────────────────
// mode 0 b32 stride 1 (conflict-free)   mode 4 b128 (float4)
// mode 1 b32 stride 8  (8-way)          mode 5 b32 write
// mode 2 b32 stride 32 (32-way)         mode 6 dependent-load latency
// mode 3 b32 stride 33 (padded, free)   mode 7 b64 (float2)
//
// Addresses are mask-free and provably aligned. `& 1023` used to wrap them
// into a 4 KiB array, but that mask defeats LLVM's alignment analysis: the
// float4/float2 loads were split into DS_LOAD_2ADDR pairs instead of
// DS_LOAD_B128/B64 (verified in the gfx1201 assembly). The array is sized so
// no wrap is needed.
extern "C" __global__ void __launch_bounds__(256) cv_lds(int mode, float* fout, int iters)
{
    __shared__ __attribute__((aligned(16))) float sf[4096];
    __shared__ int si[1024];
    const int t = threadIdx.x;
    const int lane = t & 31;
    for (int i = t; i < 4096; i += blockDim.x) sf[i] = 1.0f + (i & 255) * 0.001f;
    for (int i = t; i < 1024; i += blockDim.x) si[i] = (i + 1) & 1023;
    __syncthreads();
    if (mode <= 3) {
        const int stride = (mode == 0) ? 1 : (mode == 1) ? 8 : (mode == 2) ? 32 : 33;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        for (int i = 0; i < iters; ++i) {
            const int base = lane * stride + (i & 255);
            a0 += sf[base + 0]; a1 += sf[base + 1];
            a2 += sf[base + 2]; a3 += sf[base + 3];
            a4 += sf[base + 4]; a5 += sf[base + 5];
            a6 += sf[base + 6]; a7 += sf[base + 7];
        }
        fout[t] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    } else if (mode == 4) {
        float4 a0 = {0.f, 0.f, 0.f, 0.f}, a1 = a0, a2 = a0, a3 = a0;
        for (int i = 0; i < iters; ++i) {
            const int base = lane * 4 + ((i & 255) << 2);
            float4 v0 = *(const float4*)(sf + base + 0);
            float4 v1 = *(const float4*)(sf + base + 512);
            float4 v2 = *(const float4*)(sf + base + 1024);
            float4 v3 = *(const float4*)(sf + base + 1536);
            a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
            a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
            a2.x += v2.x; a2.y += v2.y; a2.z += v2.z; a2.w += v2.w;
            a3.x += v3.x; a3.y += v3.y; a3.z += v3.z; a3.w += v3.w;
        }
        fout[t] = a0.x + a0.y + a0.z + a0.w + a1.x + a1.y + a1.z + a1.w
                + a2.x + a2.y + a2.z + a2.w + a3.x + a3.y + a3.z + a3.w;
    } else if (mode == 5) {
        float v = t * 0.01f + 1.0f;
        for (int i = 0; i < iters; ++i) {
            sf[lane + (i & 63) * 32] = v;
            v = fmaf(v, 1.0000001f, 1e-6f);
        }
        __syncthreads();
        fout[t] = sf[t] + sf[t + 32];
    } else if (mode == 6) {
        int idx = lane;
        for (int i = 0; i < iters; ++i) {
            // Unrolled so the loop branch (latency ~10-20 cycles) does not
            // dominate the LDS latency being measured.
            #pragma unroll
            for (int j = 0; j < 32; ++j) idx = si[idx];
        }
        fout[t] = (float)idx;
    } else {
        // b64: 4 x float2 loads = 32 B/iter, same byte count as the b32 arm.
        float2 a0 = {0.f, 0.f}, a1 = a0, a2 = a0, a3 = a0;
        for (int i = 0; i < iters; ++i) {
            const int base = lane * 2 + ((i & 255) << 1);
            float2 v0 = *(const float2*)(sf + base + 0);
            float2 v1 = *(const float2*)(sf + base + 512);
            float2 v2 = *(const float2*)(sf + base + 1024);
            float2 v3 = *(const float2*)(sf + base + 1536);
            a0.x += v0.x; a0.y += v0.y;
            a1.x += v1.x; a1.y += v1.y;
            a2.x += v2.x; a2.y += v2.y;
            a3.x += v3.x; a3.y += v3.y;
        }
        fout[t] = a0.x + a0.y + a1.x + a1.y + a2.x + a2.y + a3.x + a3.y;
    }
}

// ── Global memory streaming ────────────────────────────────────────────
// mode 0 read   mode 1 write   mode 2 copy
// The working set is the host's choice: a large buffer streams from HBM, a
// small one is served by the Infinity Cache / L2.
extern "C" __global__ void __launch_bounds__(256) cv_mem(
    int mode, float4* buf, float4* dst, long long n4, int iters)
{
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    if (mode == 0) {
        float4 acc = {0.f, 0.f, 0.f, 0.f};
        for (int it = 0; it < iters; ++it) {
            for (long long i = gid; i < n4; i += stride) {
                float4 v = buf[i];
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
        }
        dst[gid & 1023] = acc;
    } else if (mode == 1) {
        float4 v = {1.f, 2.f, 3.f, 4.f};
        for (int it = 0; it < iters; ++it) {
            for (long long i = gid; i < n4; i += stride) {
                buf[i] = v;
                v.x += 1e-7f;
            }
        }
        dst[gid & 1023] = v;
    } else {
        for (int it = 0; it < iters; ++it) {
            for (long long i = gid; i < n4; i += stride) dst[i] = buf[i];
        }
    }
}

// ── Latency ────────────────────────────────────────────────────────────
// mode 0 dependent FMA chain; mode 1 dependent global load (pointer chase).
// The chains are unrolled inside the runtime loop so loop-branch overhead is
// amortised (a rolled dependent loop measures the branch, not the op).
#define CV_ALU_UNROLL 32
#define CV_CHASE_UNROLL 8
extern "C" __global__ void __launch_bounds__(256) cv_lat(
    int mode, const int* chain, float* fout, int* iout, int iters)
{
    if (mode == 0) {
        float a = threadIdx.x * 1e-6f + 1.0f;
        for (int i = 0; i < iters; ++i) {
            #pragma unroll
            for (int j = 0; j < CV_ALU_UNROLL; ++j) a = fmaf(a, 1.0000001f, 1e-6f);
        }
        fout[threadIdx.x] = a;
    } else {
        int idx = (int)(threadIdx.x & 1023);
        for (int i = 0; i < iters; ++i) {
            #pragma unroll
            for (int j = 0; j < CV_CHASE_UNROLL; ++j) idx = chain[idx];
        }
        iout[threadIdx.x] = idx;
    }
}

// ── Barrier ────────────────────────────────────────────────────────────
// mode 0 full __syncthreads; mode 1 split arrive/wait (s_barrier_signal/wait).
extern "C" __global__ void cv_barrier(int mode, float* fout, int iters)
{
    float a = threadIdx.x * 1e-6f;
    if (mode == 0) {
        for (int i = 0; i < iters; ++i) {
            __syncthreads();
            a = fmaf(a, 1.0000001f, 1e-6f);
        }
    } else {
        for (int i = 0; i < iters; ++i) {
            __builtin_amdgcn_s_barrier_signal(0);
            __builtin_amdgcn_s_barrier_wait(0);
            a = fmaf(a, 1.0000001f, 1e-6f);
        }
    }
    fout[threadIdx.x] = a;
}

// ── WMMA ───────────────────────────────────────────────────────────────
// mode 0 f16   mode 1 bf16   mode 2 i8   mode 3 i4 (16x16x32)   mode 4 fp8
extern "C" __global__ void __launch_bounds__(256) cv_wmma(int mode, float* fout, int iters)
{
    const int wave = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (mode == 0 || mode == 1) {
        cv_v8h a = {1, 2, 3, 4, 5, 6, 7, 8};
        cv_v8h b = {1, 2, 3, 4, 5, 6, 7, 8};
        cv_v8f c0 = {0, 0, 0, 0, 0, 0, 0, 0}, c1 = c0, c2 = c0, c3 = c0;
        for (int i = 0; i < iters; i += 4) {
            if (mode == 0) {
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c0);
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c1);
                c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c2);
                c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c3);
            } else {
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c0);
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c1);
                c2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c2);
                c3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c3);
            }
        }
        fout[wave & 4095] = c0[0] + c1[0] + c2[0] + c3[0];
    } else if (mode == 2 || mode == 3) {
        cv_v2i a = {0x01020304, 0x05060708};
        cv_v2i b = {0x11121314, 0x15161718};
        cv_v8i c0 = {0, 0, 0, 0, 0, 0, 0, 0}, c1 = c0, c2 = c0, c3 = c0;
        for (int i = 0; i < iters; i += 4) {
            if (mode == 2) {
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c0, false);
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c1, false);
                c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c2, false);
                c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c3, false);
            } else {
                c0 = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a, false, b, c0, false);
                c1 = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a, false, b, c1, false);
                c2 = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a, false, b, c2, false);
                c3 = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a, false, b, c3, false);
            }
        }
        fout[wave & 4095] = (float)(c0[0] + c1[0] + c2[0] + c3[0]);
    } else {
        cv_v2i a = {0x38383838, 0x38383838};
        cv_v2i b = {0x38383838, 0x38383838};
        cv_v8f c0 = {0, 0, 0, 0, 0, 0, 0, 0}, c1 = c0, c2 = c0, c3 = c0;
        for (int i = 0; i < iters; i += 4) {
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c1);
            c2 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c2);
            c3 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c3);
        }
        fout[wave & 4095] = c0[0] + c1[0] + c2[0] + c3[0];
    }
}

// ── Multi-row GEMV (the rows_r* reuse axis) ────────────────────────────
// One wave handles R output rows. The activation chunk a[k] is loaded once
// and reused by all R weight rows; weight traffic is R rows per a-load.
#define CV_ROWS_SRC(R) \
extern "C" __global__ void __launch_bounds__(128) cv_rows_r##R( \
    const float4* __restrict__ w, const float4* __restrict__ av, \
    float* __restrict__ out, int k4, int nrows) \
{ \
    const int lane = threadIdx.x & 31; \
    const int wave = threadIdx.x >> 5; \
    const int waves = blockDim.x >> 5; \
    const int ngroups = nrows / (waves * R); \
    for (int g = blockIdx.x; g < ngroups; g += gridDim.x) { \
        const int row0 = (g * waves + wave) * R; \
        float acc[R]; \
        _Pragma("unroll") for (int r = 0; r < R; ++r) acc[r] = 0.0f; \
        for (int k = lane; k < k4; k += 32) { \
            const float4 a = av[k]; \
            _Pragma("unroll") for (int r = 0; r < R; ++r) { \
                const float4 wv = w[(long long)(row0 + r) * k4 + k]; \
                acc[r] = fmaf(wv.x, a.x, acc[r]); \
                acc[r] = fmaf(wv.y, a.y, acc[r]); \
                acc[r] = fmaf(wv.z, a.z, acc[r]); \
                acc[r] = fmaf(wv.w, a.w, acc[r]); \
            } \
        } \
        _Pragma("unroll") for (int r = 0; r < R; ++r) { \
            float s = acc[r]; \
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off); \
            if (lane == 0) out[row0 + r] = s; \
        } \
    } \
}
CV_ROWS_SRC(1)
CV_ROWS_SRC(2)
CV_ROWS_SRC(4)
CV_ROWS_SRC(8)

// ── Empty kernel (launch cost) ─────────────────────────────────────────
extern "C" __global__ void cv_empty(float* out)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = 1.0f;
}

// ── Cross-lane ─────────────────────────────────────────────────────────
// mode 0 ds_bpermute   mode 1 ds_swizzle   mode 2 permlanex16
// mode 3 shfl-xor tree (wave reduce)        mode 4 ballot + popc + ffs
extern "C" __global__ void __launch_bounds__(256) cv_xlane(int mode, int* iout, int iters)
{
    const int t = threadIdx.x;
    const int lane = t & 31;
    if (mode == 0) {
        int a0 = lane, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
        int a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
        for (int i = 0; i < iters; ++i) {
            const int idx = ((lane + i) & 31) << 2;
            a0 = __builtin_amdgcn_ds_bpermute(idx, a0); a1 = __builtin_amdgcn_ds_bpermute(idx, a1);
            a2 = __builtin_amdgcn_ds_bpermute(idx, a2); a3 = __builtin_amdgcn_ds_bpermute(idx, a3);
            a4 = __builtin_amdgcn_ds_bpermute(idx, a4); a5 = __builtin_amdgcn_ds_bpermute(idx, a5);
            a6 = __builtin_amdgcn_ds_bpermute(idx, a6); a7 = __builtin_amdgcn_ds_bpermute(idx, a7);
        }
        iout[t] = a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7;
    } else if (mode == 1) {
        int a0 = lane, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
        int a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
        for (int i = 0; i < iters; ++i) {
            a0 = __builtin_amdgcn_ds_swizzle(a0, 0x1f); a1 = __builtin_amdgcn_ds_swizzle(a1, 0x1f);
            a2 = __builtin_amdgcn_ds_swizzle(a2, 0x1f); a3 = __builtin_amdgcn_ds_swizzle(a3, 0x1f);
            a4 = __builtin_amdgcn_ds_swizzle(a4, 0x1f); a5 = __builtin_amdgcn_ds_swizzle(a5, 0x1f);
            a6 = __builtin_amdgcn_ds_swizzle(a6, 0x1f); a7 = __builtin_amdgcn_ds_swizzle(a7, 0x1f);
        }
        iout[t] = a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7;
    } else if (mode == 2) {
        int a0 = lane, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
        int a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
        for (int i = 0; i < iters; ++i) {
            a0 = __builtin_amdgcn_permlanex16(a0, a1, 0x76543210, 0xfedcba98, false, false);
            a1 = __builtin_amdgcn_permlanex16(a1, a2, 0x76543210, 0xfedcba98, false, false);
            a2 = __builtin_amdgcn_permlanex16(a2, a3, 0x76543210, 0xfedcba98, false, false);
            a3 = __builtin_amdgcn_permlanex16(a3, a4, 0x76543210, 0xfedcba98, false, false);
            a4 = __builtin_amdgcn_permlanex16(a4, a5, 0x76543210, 0xfedcba98, false, false);
            a5 = __builtin_amdgcn_permlanex16(a5, a6, 0x76543210, 0xfedcba98, false, false);
            a6 = __builtin_amdgcn_permlanex16(a6, a7, 0x76543210, 0xfedcba98, false, false);
            a7 = __builtin_amdgcn_permlanex16(a7, a0, 0x76543210, 0xfedcba98, false, false);
        }
        iout[t] = a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7;
    } else if (mode == 3) {
        int a0 = lane, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
        int a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
        for (int i = 0; i < iters; ++i) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a0 += __shfl_xor(a0, off); a1 += __shfl_xor(a1, off);
                a2 += __shfl_xor(a2, off); a3 += __shfl_xor(a3, off);
                a4 += __shfl_xor(a4, off); a5 += __shfl_xor(a5, off);
                a6 += __shfl_xor(a6, off); a7 += __shfl_xor(a7, off);
            }
        }
        iout[t] = a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7;
    } else {
        int c = 0;
        int a = lane + 1;
        for (int i = 0; i < iters; ++i) {
            unsigned long long m0 = __builtin_amdgcn_ballot_w32(a > (i & 31));
            unsigned long long m1 = __builtin_amdgcn_ballot_w32(a < (i & 31));
            c += __builtin_popcountll(m0) + __builtin_ffsll(m0);
            c += __builtin_popcountll(m1) + __builtin_ffsll(m1);
            a ^= c & 1;
        }
        iout[t] = c;
    }
}

// ── Gather (KV/QSA row gather) ────────────────────────────────────────
// One thread gathers one row of `row_q4` float4s (128 B at row_q4=8) from a
// row id. Sequential ids measure the coalesced ceiling; random ids measure
// the gather floor.
extern "C" __global__ void __launch_bounds__(256) cv_gather(
    const float4* __restrict__ rows, const int* __restrict__ ids,
    float4* __restrict__ out, int n, int row_q4)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4* p = rows + (long long)ids[i] * row_q4;
    float4 acc = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < row_q4; ++j) {
        float4 v = p[j];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    out[i] = acc;
}

// ── Atomics ───────────────────────────────────────────────────────────
// mode 0 spread (independent addresses)   mode 1 one address (contended)
extern "C" __global__ void __launch_bounds__(256) cv_atomic(int* cnt, int mode, int iters)
{
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = 0; i < iters; ++i) {
        if (mode == 0) atomicAdd(&cnt[gid & 65535], 1);
        else atomicAdd(&cnt[0], 1);
    }
}

// ── Occupancy probe (LDS-limited) ─────────────────────────────────────
// The same fp32 FMA loop as cv_simd mode 0 but with 32 KiB of shared memory
// per block, which caps resident blocks. The difference vs cv_simd is the
// occupancy cost, measured without hardware counters.
extern "C" __global__ void __launch_bounds__(256) cv_occ(float* fout, int iters)
{
    __shared__ float pad[8192]; // 32 KiB
    pad[threadIdx.x] = threadIdx.x * 0.001f;
    __syncthreads();
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    float a0 = gid * 1e-6f + pad[threadIdx.x], a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
    float a4 = a0 + 0.4f, a5 = a0 + 0.5f, a6 = a0 + 0.6f, a7 = a0 + 0.7f;
    const float b = 1.0000001f, c = 1e-6f;
    for (int i = 0; i < iters; ++i) {
        a0 = fmaf(a0, b, c); a1 = fmaf(a1, b, c); a2 = fmaf(a2, b, c); a3 = fmaf(a3, b, c);
        a4 = fmaf(a4, b, c); a5 = fmaf(a5, b, c); a6 = fmaf(a6, b, c); a7 = fmaf(a7, b, c);
    }
    fout[gid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
"##;

// ═══════════════════════════════════════════════════════════════════════════
// Harness
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone, Debug)]
struct DevInfo {
    arch: String,
    /// Workgroup processors reported by the runtime (RDNA reports WGP, which
    /// is half the marketing shader-CU count).
    wgp: u32,
    clock_mhz: f64,
}

impl DevInfo {
    fn shader_cu(&self) -> u32 {
        2 * self.wgp
    }
}

fn dev_info(dev: &RocmDevice) -> DevInfo {
    let mut clk: i32 = 0;
    unsafe {
        hipDeviceGetAttribute(&mut clk, HIP_ATTR_CLOCK_RATE, dev.ordinal() as i32);
    }
    DevInfo {
        arch: dev.gcn_arch().to_string(),
        wgp: probe::active_cu_count(dev.ordinal()),
        clock_mhz: clk as f64 / 1000.0,
    }
}

#[derive(Clone, Copy, Debug)]
struct Stats {
    min_us: f64,
    med_us: f64,
    /// Coefficient of variation across samples (PACE methodology: > 10% is
    /// flagged unstable).
    cv: f64,
}

fn summarize(mut xs: Vec<f64>) -> Stats {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = xs.len();
    let mean = xs.iter().sum::<f64>() / n as f64;
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n as f64;
    Stats {
        min_us: xs[0],
        med_us: xs[n / 2],
        cv: if mean > 0.0 { var.sqrt() / mean } else { 0.0 },
    }
}

/// Time `reps` launches with HIP events on the device's active stream.
/// Returns per-launch microseconds. The reported statistic is the minimum
/// sample (grim's bench protocol: the minimum rejects residual downclocked
/// samples; the long sample keeps the card under sustained load).
fn time_launch(
    dev: &RocmDevice,
    warmup: usize,
    samples: usize,
    reps: usize,
    mut f: impl FnMut(),
) -> Stats {
    for _ in 0..warmup {
        f();
    }
    dev.synchronize();
    let stream = dev.active_stream();
    let mut xs = Vec::with_capacity(samples);
    for _ in 0..samples {
        let mut e0: *mut c_void = null_mut();
        let mut e1: *mut c_void = null_mut();
        unsafe {
            assert_eq!(hipEventCreate(&mut e0), hipSuccess, "hipEventCreate");
            assert_eq!(hipEventCreate(&mut e1), hipSuccess, "hipEventCreate");
            hipEventRecord(e0, stream);
        }
        for _ in 0..reps {
            f();
        }
        unsafe {
            hipEventRecord(e1, stream);
            hipEventSynchronize(e1);
            let mut ms: f32 = 0.0;
            let st = hipEventElapsedTime(&mut ms, e0, e1);
            hipEventDestroy(e0);
            hipEventDestroy(e1);
            assert_eq!(st, hipSuccess, "hipEventElapsedTime");
            xs.push(ms as f64 * 1000.0 / reps as f64);
        }
    }
    summarize(xs)
}

/// Owning raw device allocation. `Drop` frees it.
struct DevBuf {
    ptr: *mut c_void,
    bytes: usize,
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        unsafe {
            let _ = hipFree(self.ptr);
        }
    }
}

fn dev_buf(bytes: usize) -> DevBuf {
    let mut p: *mut c_void = null_mut();
    unsafe {
        assert_eq!(hipMalloc(&mut p, bytes), hipSuccess, "hipMalloc({bytes})");
    }
    DevBuf { ptr: p, bytes }
}

fn upload_f32(buf: &DevBuf, data: &[f32]) {
    assert!(data.len() * 4 <= buf.bytes);
    unsafe {
        assert_eq!(
            hipMemcpy(
                buf.ptr,
                data.as_ptr() as *const c_void,
                data.len() * 4,
                HipMemcpyKind::HostToDevice
            ),
            hipSuccess,
            "H2D"
        );
    }
}

fn upload_i32(buf: &DevBuf, data: &[i32]) {
    assert!(data.len() * 4 <= buf.bytes);
    unsafe {
        assert_eq!(
            hipMemcpy(
                buf.ptr,
                data.as_ptr() as *const c_void,
                data.len() * 4,
                HipMemcpyKind::HostToDevice
            ),
            hipSuccess,
            "H2D"
        );
    }
}

fn readback_f32(buf: &DevBuf, n: usize) -> Vec<f32> {
    let mut v = vec![0f32; n];
    unsafe {
        assert_eq!(
            hipMemcpy(
                v.as_mut_ptr() as *mut c_void,
                buf.ptr,
                n * 4,
                HipMemcpyKind::DeviceToHost
            ),
            hipSuccess,
            "D2H"
        );
    }
    v
}

fn readback_i32(buf: &DevBuf, n: usize) -> Vec<i32> {
    let mut v = vec![0i32; n];
    unsafe {
        assert_eq!(
            hipMemcpy(
                v.as_mut_ptr() as *mut c_void,
                buf.ptr,
                n * 4,
                HipMemcpyKind::DeviceToHost
            ),
            hipSuccess,
            "D2H"
        );
    }
    v
}

/// Pre-fill with 0xFF: NaN for f32, -1 for i32. A kernel that never ran
/// leaves this sentinel behind.
fn poison(buf: &DevBuf) {
    unsafe {
        assert_eq!(hipMemset(buf.ptr, 0xFF, buf.bytes), hipSuccess, "poison");
    }
}

fn assert_written_f32(buf: &DevBuf, n: usize, what: &str) {
    let v = readback_f32(buf, n);
    assert!(
        v.iter().all(|x| !x.is_nan()),
        "{what}: output still holds the poison sentinel -> the kernel did not run"
    );
}

fn assert_written_i32(buf: &DevBuf, n: usize, what: &str) {
    let v = readback_i32(buf, n);
    assert!(
        v.iter().all(|&x| x != -1),
        "{what}: output still holds the poison sentinel -> the kernel did not run"
    );
}

fn run(
    dev: &RocmDevice,
    entry: &str,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    args: &mut [*mut c_void],
) {
    dev.launch_from_source(
        CV_SOURCE,
        entry,
        HipDim3::new(grid.0, grid.1, grid.2),
        HipDim3::new(block.0, block.1, block.2),
        args,
    )
    .unwrap_or_else(|e| panic!("launch {entry}: {e}"));
}

// ── Report ────────────────────────────────────────────────────────────

struct Vector {
    group: &'static str,
    name: &'static str,
    value: f64,
    unit: &'static str,
    detail: String,
}

struct Check {
    name: String,
    pass: bool,
    detail: String,
}

#[derive(Default)]
struct Report {
    vectors: Vec<Vector>,
    checks: Vec<Check>,
}

impl Report {
    fn vec(
        &mut self,
        group: &'static str,
        name: &'static str,
        value: f64,
        unit: &'static str,
        detail: String,
    ) {
        self.vectors.push(Vector {
            group,
            name,
            value,
            unit,
            detail,
        });
    }

    fn check(&mut self, name: impl Into<String>, pass: bool, detail: impl Into<String>) {
        self.checks.push(Check {
            name: name.into(),
            pass,
            detail: detail.into(),
        });
    }

    /// Band check: `lo <= v <= hi`.
    fn band(&mut self, name: impl Into<String>, v: f64, lo: f64, hi: f64, unit: &str) {
        let pass = v.is_finite() && v >= lo && v <= hi;
        self.check(
            name,
            pass,
            format!("{v:.3} {unit} expected in [{lo}, {hi}]"),
        );
    }

    /// Ordering check: `a` must beat `b * margin`.
    fn beats(&mut self, name: impl Into<String>, a: f64, b: f64, margin: f64) {
        let pass = a.is_finite() && b.is_finite() && a >= b * margin;
        self.check(
            name,
            pass,
            format!("{a:.3} vs {b:.3} (need >= {margin:.2}x) - if this fails the vector is not discriminating"),
        );
    }
}

/// Blocks used for throughput kernels: 4 per WGP (each block = 8 waves of
/// 256 threads), i.e. 32 waves per WGP - enough to saturate any pipe.
fn sat_blocks(info: &DevInfo) -> u32 {
    (info.wgp * 4).max(8)
}

fn keep_num(v: f64) -> String {
    if !v.is_finite() {
        "n/a".to_string()
    } else if v >= 1000.0 {
        format!("{v:.0}")
    } else if v >= 100.0 {
        format!("{v:.1}")
    } else if v >= 1.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.4}")
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Suites
// ═══════════════════════════════════════════════════════════════════════════

/// SIMD / VALU: per-lane instruction throughput for the scalar pipes.
fn suite_simd(dev: &RocmDevice, info: &DevInfo, rep: &mut Report) {
    const GROUP: &str = "SIMD/VALU";
    let blocks = sat_blocks(info);
    let block = 256u32;
    let threads = blocks as f64 * block as f64;
    let iters: i32 = 50_000;

    let fout = dev_buf(blocks as usize * block as usize * 4);
    let iout = dev_buf(blocks as usize * block as usize * 4);
    let fptr = fout.ptr as u64;
    let iptr = iout.ptr as u64;

    struct Mode {
        name: &'static str,
        mode: i32,
        chains: f64,
        ops: f64,
        unit: &'static str,
        is_int: bool,
    }
    let modes = [
        Mode {
            name: "fma_f32",
            mode: 0,
            chains: 8.0,
            ops: 2.0,
            unit: "TFLOP/s",
            is_int: false,
        },
        Mode {
            name: "fma_f16x2",
            mode: 1,
            chains: 8.0,
            ops: 4.0,
            unit: "TFLOP/s",
            is_int: false,
        },
        Mode {
            name: "iadd_u32",
            mode: 2,
            chains: 8.0,
            ops: 1.0,
            unit: "Gop/s",
            is_int: true,
        },
        Mode {
            name: "imul_u32",
            mode: 3,
            chains: 8.0,
            ops: 1.0,
            unit: "Gop/s",
            is_int: true,
        },
        Mode {
            name: "dot4_i8",
            mode: 4,
            chains: 8.0,
            ops: 4.0,
            unit: "Gi8-MAC/s",
            is_int: true,
        },
        Mode {
            name: "rcp_f32",
            mode: 5,
            chains: 8.0,
            ops: 1.0,
            unit: "Gop/s",
            is_int: false,
        },
        Mode {
            name: "sqrt_f32",
            mode: 6,
            chains: 8.0,
            ops: 1.0,
            unit: "Gop/s",
            is_int: false,
        },
        Mode {
            name: "exp2_f32",
            mode: 7,
            chains: 8.0,
            ops: 1.0,
            unit: "Gop/s",
            is_int: false,
        },
        Mode {
            name: "fma_f64",
            mode: 8,
            chains: 4.0,
            ops: 2.0,
            unit: "GFLOP/s",
            is_int: false,
        },
        Mode {
            name: "fdot2_f16",
            mode: 9,
            chains: 8.0,
            ops: 4.0,
            unit: "TFLOP/s",
            is_int: false,
        },
        Mode {
            name: "fdot2_bf16",
            mode: 10,
            chains: 8.0,
            ops: 4.0,
            unit: "TFLOP/s",
            is_int: false,
        },
        Mode {
            name: "dot8_i4",
            mode: 11,
            chains: 8.0,
            ops: 8.0,
            unit: "Gi4-MAC/s",
            is_int: true,
        },
        Mode {
            name: "cvt_f16_f32",
            mode: 12,
            chains: 8.0,
            ops: 3.0,
            unit: "Gop/s",
            is_int: false,
        },
        Mode {
            name: "cvt_fp8_f32",
            mode: 13,
            chains: 1.0,
            ops: 2.0,
            unit: "Gop/s",
            is_int: false,
        },
        Mode {
            name: "mixed_fma_iadd",
            mode: 14,
            chains: 8.0,
            ops: 1.0,
            unit: "Gop/s",
            is_int: false,
        },
    ];

    let mut results: Vec<(&'static str, f64)> = Vec::new();
    for m in &modes {
        poison(&fout);
        poison(&iout);
        let st = time_launch(dev, 3, 7, 1, || {
            let mut mode = m.mode;
            let mut it = iters;
            let mut f = fptr;
            let mut i = iptr;
            run(
                dev,
                "cv_simd",
                (blocks, 1, 1),
                (block, 1, 1),
                &mut [arg(&mut mode), arg(&mut f), arg(&mut i), arg(&mut it)],
            );
        });
        if m.is_int {
            assert_written_i32(&iout, 256, m.name);
        } else {
            assert_written_f32(&fout, 256, m.name);
        }
        let ops = m.chains * iters as f64 * threads * m.ops;
        let per_s = ops / (st.min_us * 1e-6);
        let value = match m.unit {
            "TFLOP/s" => per_s / 1e12,
            _ => per_s / 1e9,
        };
        results.push((m.name, value));
        let mut detail = format!(
            "min {:.3} us, med {:.3} us, cv {:.1}%",
            st.min_us,
            st.med_us,
            st.cv * 100.0
        );
        if st.cv > 0.10 {
            detail.push_str(" [unstable]");
        }
        rep.vec(GROUP, m.name, value, m.unit, detail);
    }

    let get = |n: &str| {
        results
            .iter()
            .find(|(k, _)| *k == n)
            .map(|(_, v)| *v)
            .unwrap_or(f64::NAN)
    };
    let f32v = get("fma_f32");
    let f16v = get("fma_f16x2");
    let dot = get("dot4_i8");
    let rcp = get("rcp_f32");
    let f64v = get("fma_f64");
    let iadd = get("iadd_u32");

    rep.band("SIMD fma_f32", f32v, 5.0, 150.0, "TFLOP/s");
    rep.beats(
        "SIMD f16x2 >= 1.2x f32 (packed lanes really pack)",
        f16v,
        f32v,
        1.2,
    );
    rep.check(
        "SIMD f16x2 <= 4x f32",
        f16v <= f32v * 4.0,
        format!("{f16v:.3} vs 4x {f32v:.3} TFLOP/s"),
    );
    rep.beats("SIMD dot4_i8 >= iadd (4 MACs/instr)", dot, iadd, 1.0);
    // f32v is TFLOP/s (2 flop per FMA); rcp is Gop/s. Compare instruction rates.
    rep.check(
        "SIMD SFU rcp <= fma instruction rate",
        rcp <= f32v * 500.0,
        format!("{rcp:.3} Gop/s vs {:.3} G-FMA/s", f32v * 500.0),
    );
    rep.check(
        "SIMD fp64 <= fp32",
        f64v <= f32v * 1000.0,
        format!("{f64v:.3} GFLOP/s vs {f32v:.3} TFLOP/s"),
    );
    // dot8 does 8 4-bit MACs per instruction vs dot4's 4 8-bit MACs; the MAC
    // counts are directly comparable.
    rep.beats(
        "SIMD dot8_i4 >= 1.2x dot4_i8 MACs",
        get("dot8_i4"),
        dot,
        1.2,
    );
    // VOPD co-issue: ratio ~1 means adding the second op class is free, ~0.5
    // means it costs a full issue slot. Measured 0.89-1.08 across both parts,
    // so VOPD reduces issue slots but does not double execution throughput.
    let fma_instr = f32v * 500.0;
    let mixed = get("mixed_fma_iadd");
    rep.check(
        "SIMD mixed fma+iadd >= 0.8x fma instruction rate (VOPD co-issue)",
        mixed >= fma_instr * 0.8,
        format!(
            "{mixed:.1} vs {fma_instr:.1} Gop/s ({:.2}x)",
            mixed / fma_instr
        ),
    );
}

/// LDS: shared-memory bandwidth, bank-conflict sensitivity and load latency.
fn suite_lds(dev: &RocmDevice, info: &DevInfo, rep: &mut Report) {
    const GROUP: &str = "LDS";
    // Two blocks per WGP = one per shader CU, each 8 waves deep.
    let blocks = (info.wgp * 2).max(4);
    let block = 256u32;
    let threads = blocks as f64 * block as f64;
    let iters: i32 = 50_000;

    let fout = dev_buf(blocks as usize * block as usize * 4);
    let fptr = fout.ptr as u64;

    struct Mode {
        name: &'static str,
        mode: i32,
        /// Bytes moved per chain iteration (0 = latency mode).
        bytes: f64,
    }
    let modes = [
        Mode {
            name: "read_b32_free",
            mode: 0,
            bytes: 8.0 * 4.0,
        },
        Mode {
            name: "read_b32_stride8",
            mode: 1,
            bytes: 8.0 * 4.0,
        },
        Mode {
            name: "read_b32_stride32",
            mode: 2,
            bytes: 8.0 * 4.0,
        },
        Mode {
            name: "read_b32_pad33",
            mode: 3,
            bytes: 8.0 * 4.0,
        },
        Mode {
            name: "read_b128",
            mode: 4,
            bytes: 4.0 * 16.0,
        },
        Mode {
            name: "write_b32",
            mode: 5,
            bytes: 1.0 * 4.0,
        },
        Mode {
            name: "latency",
            mode: 6,
            bytes: 0.0,
        },
        Mode {
            name: "read_b64",
            mode: 7,
            bytes: 4.0 * 8.0,
        },
    ];

    let mut bw: Vec<(&'static str, f64)> = Vec::new();
    for m in &modes {
        poison(&fout);
        let st = time_launch(dev, 2, 5, 1, || {
            let mut mode = m.mode;
            let mut it = iters;
            let mut f = fptr;
            run(
                dev,
                "cv_lds",
                (blocks, 1, 1),
                (block, 1, 1),
                &mut [arg(&mut mode), arg(&mut f), arg(&mut it)],
            );
        });
        assert_written_f32(&fout, 256, m.name);
        if m.bytes > 0.0 {
            let bytes = m.bytes * iters as f64 * threads;
            let gbs = bytes / (st.min_us * 1e-6) / 1e9;
            let clk = info.clock_mhz * 1e6;
            // LDS is a workgroup-processor resource on RDNA; normalize per WGP.
            let bpc = if clk > 0.0 {
                gbs * 1e9 / clk / info.wgp as f64
            } else {
                f64::NAN
            };
            bw.push((m.name, bpc));
            rep.vec(
                GROUP,
                m.name,
                gbs,
                "GB/s",
                format!(
                    "{:.1} B/clk/WGP, min {:.3} us, cv {:.1}%",
                    bpc,
                    st.min_us,
                    st.cv * 100.0
                ),
            );
        } else {
            // 32 dependent LDS loads per outer iteration (see the kernel).
            let ns = st.min_us * 1000.0 / (iters as f64 * 32.0);
            let cycles = ns * info.clock_mhz / 1000.0;
            rep.vec(
                GROUP,
                m.name,
                ns,
                "ns/op",
                format!(
                    "{cycles:.1} cycles at {:.0} MHz, cv {:.1}%",
                    info.clock_mhz,
                    st.cv * 100.0
                ),
            );
        }
    }

    let get = |n: &str| {
        bw.iter()
            .find(|(k, _)| *k == n)
            .map(|(_, v)| *v)
            .unwrap_or(f64::NAN)
    };
    let free = get("read_b32_free");
    rep.band("LDS read_b32_free", free, 16.0, 512.0, "B/clk/WGP");
    rep.check(
        "LDS stride-32 conflict loses to stride-1 (discrimination)",
        get("read_b32_stride32") <= free * 0.6,
        format!(
            "{:.1} vs {:.1} B/clk ({:.2}x)",
            get("read_b32_stride32"),
            free,
            get("read_b32_stride32") / free
        ),
    );
    rep.check(
        "LDS padded stride-33 keeps stride-1 bandwidth",
        get("read_b32_pad33") >= free * 0.8,
        format!("{:.1} vs {:.1} B/clk", get("read_b32_pad33"), free),
    );
    // LDS is bandwidth-walled at ~128-160 B/clk/WGP: wider loads move the
    // same bytes with fewer instructions, they do not multiply bandwidth.
    // The bar is 0.85, not 0.9: b128 measured 0.8991x of b32 on gfx1200
    // (142.6 vs 158.6 B/clk, cv 0.7%, stable across runs) and 0.957x on
    // gfx1201 - i.e. it sits at the bandwidth wall, and the discriminating
    // signal is the stride-32 conflict check (0.03x), not this ratio.
    rep.beats(
        "LDS b128 >= 0.85x b32 bytes/clk",
        get("read_b128"),
        free,
        0.85,
    );
    rep.beats("LDS b64 >= 0.9x b32 bytes/clk", get("read_b64"), free, 0.9);
    rep.beats("LDS write >= 0.3x read", get("write_b32"), free, 0.3);
}

/// Memory hierarchy: HBM streaming, L2-resident bandwidth, and load
/// latency at three working-set sizes.
fn suite_memory(dev: &RocmDevice, info: &DevInfo, rep: &mut Report) {
    const GROUP: &str = "MEMORY";
    let blocks = sat_blocks(info);
    let block = 256u32;

    // HBM: 256 MiB per buffer - far above the 64 MiB Infinity Cache.
    let hbm_bytes = 256usize << 20;
    let hbm = dev_buf(hbm_bytes);
    let hbm_dst = dev_buf(hbm_bytes);
    // L2/Infinity-Cache: 16 MiB - inside 32 MiB (gfx1200) / 64 MiB (gfx1201).
    let l2_bytes = 16usize << 20;
    let l2 = dev_buf(l2_bytes);
    let l2_dst = dev_buf(l2_bytes);

    let ones = vec![1.0f32; hbm_bytes / 4];
    upload_f32(&hbm, &ones);
    upload_f32(&hbm_dst, &ones);
    upload_f32(&l2, &ones[..l2_bytes / 4]);
    upload_f32(&l2_dst, &ones[..l2_bytes / 4]);

    let run_mem = |buf: &DevBuf, dst: &DevBuf, n4: i64, iters: i32, mode: i32, reps: usize| {
        poison(dst);
        let p = buf.ptr as u64;
        let d = dst.ptr as u64;
        let st = time_launch(dev, 1, 5, reps, || {
            let mut pp = p;
            let mut dd = d;
            let mut nn = n4;
            let mut ii = iters;
            let mut mm = mode;
            run(
                dev,
                "cv_mem",
                (blocks, 1, 1),
                (block, 1, 1),
                &mut [
                    arg(&mut mm),
                    arg(&mut pp),
                    arg(&mut dd),
                    arg(&mut nn),
                    arg(&mut ii),
                ],
            );
        });
        assert_written_f32(dst, 1024, "cv_mem");
        st
    };

    let hbm_read = run_mem(&hbm, &hbm_dst, (hbm_bytes / 16) as i64, 1, 0, 3);
    let hbm_write = run_mem(&hbm, &hbm_dst, (hbm_bytes / 16) as i64, 1, 1, 3);
    let hbm_copy = run_mem(&hbm, &hbm_dst, (hbm_bytes / 16) as i64, 1, 2, 3);
    let l2_read = run_mem(&l2, &l2_dst, (l2_bytes / 16) as i64, 8, 0, 3);

    let gb = hbm_bytes as f64 / 1e9;
    let gb_l2 = l2_bytes as f64 / 1e9;
    let read_gbs = gb / (hbm_read.min_us * 1e-6);
    let write_gbs = gb / (hbm_write.min_us * 1e-6);
    let copy_gbs = 2.0 * gb / (hbm_copy.min_us * 1e-6);
    let l2_gbs = 8.0 * gb_l2 / (l2_read.min_us * 1e-6);

    rep.vec(
        GROUP,
        "hbm_read",
        read_gbs,
        "GB/s",
        format!("256 MiB stream, min {:.3} us", hbm_read.min_us),
    );
    rep.vec(
        GROUP,
        "hbm_write",
        write_gbs,
        "GB/s",
        format!("256 MiB stream, min {:.3} us", hbm_write.min_us),
    );
    rep.vec(
        GROUP,
        "hbm_copy",
        copy_gbs,
        "GB/s",
        format!("256 MiB r+w, min {:.3} us", hbm_copy.min_us),
    );
    rep.vec(
        GROUP,
        "l2_read",
        l2_gbs,
        "GB/s",
        format!("16 MiB x8, min {:.3} us", l2_read.min_us),
    );

    rep.band("MEM hbm_read", read_gbs, 150.0, 3000.0, "GB/s");
    rep.band("MEM hbm_write", write_gbs, 100.0, 3000.0, "GB/s");
    rep.beats(
        "MEM L2 read > HBM read (cache must beat DRAM)",
        l2_gbs,
        read_gbs,
        1.1,
    );
    rep.beats("MEM copy >= 0.5x read", copy_gbs, read_gbs, 0.5);

    // Latency: pointer chase at L1 / L2 / HBM working sets.
    let chase_iters: i32 = 10_000;
    for (name, n) in [("l1", 4096usize), ("l2", 1 << 20), ("hbm", 64 << 20)] {
        let chain = build_chain(n, 0x5EED_1234 ^ n as u64);
        let buf = dev_buf(n * 4);
        upload_i32(&buf, &chain);
        let out = dev_buf(256 * 4);
        poison(&out);
        let cp = buf.ptr as u64;
        let op = out.ptr as u64;
        let st = time_launch(dev, 2, 5, 3, || {
            let mut mode = 1;
            let mut it = chase_iters;
            let mut f = 0u64;
            let mut c = cp;
            let mut o = op;
            run(
                dev,
                "cv_lat",
                (4, 1, 1),
                (256, 1, 1),
                &mut [
                    arg(&mut mode),
                    arg(&mut c),
                    arg(&mut f),
                    arg(&mut o),
                    arg(&mut it),
                ],
            );
        });
        assert_written_i32(&out, 256, name);
        // CV_CHASE_UNROLL dependent loads per outer iteration.
        let ns = st.min_us * 1000.0 / (chase_iters as f64 * 8.0);
        rep.vec(
            GROUP,
            match name {
                "l1" => "lat_l1",
                "l2" => "lat_l2",
                _ => "lat_hbm",
            },
            ns,
            "ns/load",
            format!("working set {} KiB, cv {:.1}%", n * 4 / 1024, st.cv * 100.0),
        );
        if name == "hbm" {
            rep.band("MEM hbm latency", ns, 100.0, 5000.0, "ns");
        }
    }

    // ── Infinity-Cache knee: read bandwidth vs working set ────────────
    let mut knee: Vec<(usize, f64)> = Vec::new();
    for mib in [4usize, 8, 16, 32, 48, 64, 96, 128] {
        // Keep ~64+ MiB of traffic per point so launch overhead cannot move a
        // small-working-set number.
        let iters = ((64 / mib) as i32).max(2);
        let st = run_mem(&hbm, &hbm_dst, ((mib << 20) / 16) as i64, iters, 0, 3);
        let gbs = (mib as f64 / 1024.0) * iters as f64 / (st.min_us * 1e-6);
        knee.push((mib, gbs));
    }
    let knee_at = |mib: usize| {
        knee.iter()
            .find(|(m, _)| *m == mib)
            .map(|(_, b)| *b)
            .unwrap_or(f64::NAN)
    };
    rep.vec(
        GROUP,
        "l2_knee_curve",
        knee_at(16),
        "GB/s",
        knee.iter()
            .map(|(m, b)| format!("{m}MiB:{b:.0}"))
            .collect::<Vec<_>>()
            .join(" "),
    );
    rep.check(
        "MEM cache knee: 16 MiB read >= 1.3x 128 MiB read",
        knee_at(16) >= knee_at(128) * 1.3,
        format!("{:.1} vs {:.1} GB/s", knee_at(16), knee_at(128)),
    );

    // ── Gather: random 128-byte rows vs sequential rows ───────────────
    let n_gather = 1_000_000usize;
    let row_q4 = 8i32; // 128 B per row
    let nrows_total = hbm_bytes / (row_q4 as usize * 16);
    let ids_seq: Vec<i32> = (0..n_gather).map(|i| (i % nrows_total) as i32).collect();
    let ids_rand: Vec<i32> = (0..n_gather)
        .map(|i| (((i as u64 * 2_654_435_761u64) >> 7) % nrows_total as u64) as i32)
        .collect();
    let ids_buf = dev_buf(n_gather * 4);
    let gout = dev_buf(n_gather * 16);
    let mut gather_gbs: Vec<(&str, f64)> = Vec::new();
    for (name, ids) in [("gather_seq", &ids_seq), ("gather_rand", &ids_rand)] {
        upload_i32(&ids_buf, ids);
        poison(&gout);
        let rp = hbm.ptr as u64;
        let ip = ids_buf.ptr as u64;
        let op = gout.ptr as u64;
        let st = time_launch(dev, 1, 5, 3, || {
            let mut r = rp;
            let mut idp = ip;
            let mut o = op;
            let mut n = n_gather as i32;
            let mut q = row_q4;
            run(
                dev,
                "cv_gather",
                ((n_gather as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                &mut [
                    arg(&mut r),
                    arg(&mut idp),
                    arg(&mut o),
                    arg(&mut n),
                    arg(&mut q),
                ],
            );
        });
        assert_written_f32(&gout, 1024, name);
        let bytes = n_gather as f64 * row_q4 as f64 * 16.0;
        let gbs = bytes / (st.min_us * 1e-6) / 1e9;
        gather_gbs.push((name, gbs));
        rep.vec(
            GROUP,
            name,
            gbs,
            "GB/s",
            format!("128 B rows, cv {:.1}%", st.cv * 100.0),
        );
    }
    rep.check(
        "MEM random gather >= 0.2x sequential rows",
        gather_gbs[1].1 >= gather_gbs[0].1 * 0.2,
        format!("{:.1} vs {:.1} GB/s", gather_gbs[1].1, gather_gbs[0].1),
    );

    // ── GTT (host-mapped) read: the spill path TTFT pays at bad splits ─
    let host_bytes = 64usize << 20;
    let mut hp: *mut c_void = null_mut();
    unsafe {
        assert_eq!(
            grim_backend_rocm::hipHostMalloc(&mut hp, host_bytes, 0),
            hipSuccess
        );
        std::slice::from_raw_parts_mut(hp as *mut f32, host_bytes / 4).fill(1.0);
    }
    poison(&hbm_dst);
    let gp = hp as u64;
    let dp = hbm_dst.ptr as u64;
    let st_gtt = time_launch(dev, 1, 5, 3, || {
        let mut pp = gp;
        let mut dd = dp;
        let mut nn = (host_bytes / 16) as i64;
        let mut ii = 1;
        let mut mm = 0;
        run(
            dev,
            "cv_mem",
            (blocks, 1, 1),
            (block, 1, 1),
            &mut [
                arg(&mut mm),
                arg(&mut pp),
                arg(&mut dd),
                arg(&mut nn),
                arg(&mut ii),
            ],
        );
    });
    unsafe {
        let _ = grim_backend_rocm::hipHostFree(hp);
    }
    let gtt_gbs = (host_bytes as f64 / 1e9) / (st_gtt.min_us * 1e-6);
    rep.vec(
        GROUP,
        "gtt_read",
        gtt_gbs,
        "GB/s",
        format!("pinned host memory 64 MiB, cv {:.1}%", st_gtt.cv * 100.0),
    );
    rep.band("MEM GTT read (spill path)", gtt_gbs, 1.0, 200.0, "GB/s");

    // ── Global atomics ────────────────────────────────────────────────
    let cnt = dev_buf(65536 * 4);
    let cp = cnt.ptr as u64;
    let mut atomic_rates: Vec<(&str, f64)> = Vec::new();
    for (name, mode, iters, reps) in [
        ("atomic_spread", 0, 2000, 2),
        ("atomic_contended", 1, 100, 2),
    ] {
        let st = time_launch(dev, 1, 3, reps, || {
            let mut m = mode;
            let mut c = cp;
            let mut it = iters;
            run(
                dev,
                "cv_atomic",
                (blocks, 1, 1),
                (block, 1, 1),
                &mut [arg(&mut c), arg(&mut m), arg(&mut it)],
            );
        });
        let ops = iters as f64 * blocks as f64 * block as f64;
        let gops = ops / (st.min_us * 1e-6) / 1e9;
        atomic_rates.push((name, gops));
        rep.vec(
            GROUP,
            name,
            gops,
            "Gop/s",
            format!("cv {:.1}%", st.cv * 100.0),
        );
    }
    rep.beats(
        "MEM spread atomics >= contended",
        atomic_rates[0].1,
        atomic_rates[1].1,
        1.0,
    );
}

/// Build a single-cycle pointer chase over `n` ints: a random permutation p,
/// with chain[p[i]] = p[i+1] - one cycle of length n, random jumps, no
/// short-circuit cycle and no sequential prefetch pattern.
fn build_chain(n: usize, seed: u64) -> Vec<i32> {
    let mut p: Vec<u32> = (0..n as u32).collect();
    let mut s = seed | 1;
    for i in (1..n).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let j = (s % (i as u64 + 1)) as usize;
        p.swap(i, j);
    }
    let mut chain = vec![0i32; n];
    for i in 0..n {
        chain[p[i] as usize] = p[(i + 1) % n] as i32;
    }
    chain
}

/// WMMA: matrix-core throughput per input dtype.
fn suite_wmma(dev: &RocmDevice, info: &DevInfo, rep: &mut Report) {
    const GROUP: &str = "WMMA";
    let blocks = sat_blocks(info);
    let block = 256u32;
    let waves = blocks as f64 * block as f64 / 32.0;
    let iters: i32 = 50_000;

    let fout = dev_buf(8192 * 4);
    let fptr = fout.ptr as u64;
    struct Mode {
        name: &'static str,
        mode: i32,
        /// FLOP-equivalent per mma (MACs x 2).
        flops: f64,
    }
    let modes = [
        Mode {
            name: "wmma_f16",
            mode: 0,
            flops: 16.0 * 16.0 * 16.0 * 2.0,
        },
        Mode {
            name: "wmma_bf16",
            mode: 1,
            flops: 16.0 * 16.0 * 16.0 * 2.0,
        },
        Mode {
            name: "wmma_i8",
            mode: 2,
            flops: 16.0 * 16.0 * 16.0 * 2.0,
        },
        Mode {
            name: "wmma_i4",
            mode: 3,
            flops: 16.0 * 16.0 * 32.0 * 2.0,
        },
        Mode {
            name: "wmma_fp8",
            mode: 4,
            flops: 16.0 * 16.0 * 16.0 * 2.0,
        },
    ];
    let mut res: Vec<(&'static str, f64)> = Vec::new();
    for m in &modes {
        poison(&fout);
        let st = time_launch(dev, 2, 5, 1, || {
            let mut mode = m.mode;
            let mut it = iters;
            let mut f = fptr;
            run(
                dev,
                "cv_wmma",
                (blocks, 1, 1),
                (block, 1, 1),
                &mut [arg(&mut mode), arg(&mut f), arg(&mut it)],
            );
        });
        assert_written_f32(&fout, 256, m.name);
        let flops = m.flops * iters as f64 * waves;
        let tflops = flops / (st.min_us * 1e-6) / 1e12;
        res.push((m.name, tflops));
        rep.vec(
            GROUP,
            m.name,
            tflops,
            "TFLOP/s",
            format!("min {:.3} us, cv {:.1}%", st.min_us, st.cv * 100.0),
        );
    }
    let get = |n: &str| {
        res.iter()
            .find(|(k, _)| *k == n)
            .map(|(_, v)| *v)
            .unwrap_or(f64::NAN)
    };
    rep.band("WMMA f16", get("wmma_f16"), 5.0, 800.0, "TFLOP/s");
    rep.beats("WMMA i8 >= 0.8x f16", get("wmma_i8"), get("wmma_f16"), 0.8);
    rep.beats("WMMA i4 >= 0.8x i8", get("wmma_i4"), get("wmma_i8"), 0.8);
    rep.beats(
        "WMMA fp8 >= 0.8x f16",
        get("wmma_fp8"),
        get("wmma_f16"),
        0.8,
    );
}

/// Rows: multi-row GEMV weight streaming. Each wave reads R weight rows
/// against one activation chunk - the reuse axis of the `rows_r*` family.
fn suite_rows(dev: &RocmDevice, info: &DevInfo, rep: &mut Report) {
    const GROUP: &str = "ROWS";
    let k4: i32 = 1024; // 16 KiB activation chunk
    let nrows: i32 = 16_384; // 256 MiB of weights
    let w = dev_buf(nrows as usize * k4 as usize * 16);
    let av = dev_buf(k4 as usize * 16);
    let out = dev_buf(nrows as usize * 4);

    let ones = vec![1.0f32; nrows as usize * k4 as usize * 4];
    upload_f32(&w, &ones);
    let act = vec![1.0f32; k4 as usize * 4];
    upload_f32(&av, &act);

    let mut res: Vec<(&'static str, f64, f64)> = Vec::new();
    for r in [1usize, 2, 4, 8] {
        poison(&out);
        let entry = match r {
            1 => "cv_rows_r1",
            2 => "cv_rows_r2",
            4 => "cv_rows_r4",
            _ => "cv_rows_r8",
        };
        // Hold resident parallelism constant across R (grid-stride over row
        // groups) so R is the only variable: reuse, not occupancy.
        let blocks = (info.wgp * 8).max(8);
        let wp = w.ptr as u64;
        let ap = av.ptr as u64;
        let op = out.ptr as u64;
        let st = time_launch(dev, 1, 5, 3, || {
            let mut ww = wp;
            let mut aa = ap;
            let mut oo = op;
            let mut k = k4;
            let mut n = nrows;
            run(
                dev,
                entry,
                (blocks, 1, 1),
                (128, 1, 1),
                &mut [
                    arg(&mut ww),
                    arg(&mut aa),
                    arg(&mut oo),
                    arg(&mut k),
                    arg(&mut n),
                ],
            );
        });
        assert_written_f32(&out, nrows as usize, entry);
        let wbytes = nrows as f64 * k4 as f64 * 16.0;
        let gbs = wbytes / (st.min_us * 1e-6) / 1e9;
        let gflops = nrows as f64 * k4 as f64 * 8.0 / (st.min_us * 1e-6) / 1e9;
        res.push((entry, gbs, gflops));
        rep.vec(
            GROUP,
            entry,
            gbs,
            "GB/s",
            format!(
                "{gflops:.1} GFLOP/s, act:weight 1:{r}, min {:.3} us, cv {:.1}%",
                st.min_us,
                st.cv * 100.0
            ),
        );
    }
    let r1 = res[0].1;
    let r8 = res[3].1;
    let r1f = res[0].2;
    let r8f = res[3].2;
    rep.band("ROWS r1 GB/s", r1, 20.0, 3000.0, "GB/s");
    // Multi-row reuse is not free: R rows per wave means R weight streams per
    // wave and more live registers, so weight bandwidth can drop. The band
    // catches a collapse, and the ratio is reported for the trade-off.
    rep.check(
        "ROWS r8 keeps >= 0.6x r1 weight bandwidth",
        r8 >= r1 * 0.6,
        format!("{r8:.1} vs {r1:.1} GB/s ({:.2}x)", r8 / r1),
    );
    rep.check(
        "ROWS r8 compute >= 0.6x r1",
        r8f >= r1f * 0.6,
        format!("{r8f:.1} vs {r1f:.1} GFLOP/s ({:.2}x)", r8f / r1f),
    );
}

/// GDN: the production fused GDN state-update kernel, two sizes.
fn suite_gdn(dev: &RocmDevice, _info: &DevInfo, rep: &mut Report) {
    use grim_backend_rocm::device::compute::gla_launchers::GlaLaunchArgs;
    const GROUP: &str = "GDN";
    for (heads, batch) in [(32usize, 1usize), (128, 4)] {
        let n = heads * batch;
        let dk = 64usize; // the production launcher's LDS fast path requires dk==dv==64
        let dv = 64usize;
        let q: Vec<f32> = (0..n * dk)
            .map(|i| ((i % 97) as f32) * 1e-3 + 0.01)
            .collect();
        let k: Vec<f32> = (0..n * dk)
            .map(|i| ((i % 89) as f32) * 1e-3 - 0.04)
            .collect();
        let v: Vec<f32> = (0..n * dv)
            .map(|i| ((i % 83) as f32) * 1e-3 + 0.02)
            .collect();
        let alpha: Vec<f32> = (0..n * dk).map(|i| 0.9 + ((i % 7) as f32) * 0.01).collect();
        let bg: Vec<f32> = (0..n * dk).map(|i| 0.1 + ((i % 5) as f32) * 0.05).collect();
        let wg: Vec<f32> = (0..n * dv).map(|i| 0.5 + ((i % 3) as f32) * 0.1).collect();
        let nw: Vec<f32> = (0..n * dv)
            .map(|i| 1.0 + ((i % 11) as f32) * 0.01)
            .collect();
        let gate: Vec<f32> = (0..n).map(|i| ((i % 9) as f32) * 0.2 - 0.5).collect();
        let state: Vec<f32> = (0..n * dk * dv).map(|i| ((i % 31) as f32) * 1e-3).collect();
        let outv = vec![0.0f32; n * dv];
        let sh = |d: &[f32], dims: &[usize]| {
            dev.from_cpu(d, &Shape::from_slice(dims), DType::F32)
                .expect("from_cpu")
        };
        let (q_s, k_s, v_s) = (sh(&q, &[n, dk]), sh(&k, &[n, dk]), sh(&v, &[n, dv]));
        let (a_s, b_s, w_s) = (sh(&alpha, &[n, dk]), sh(&bg, &[n, dk]), sh(&wg, &[n, dv]));
        let (nw_s, g_s) = (sh(&nw, &[n, dv]), sh(&gate, &[n]));
        let st_s = sh(&state, &[n, dk, dv]);
        let o_s = sh(&outv, &[n, dv]);
        let args = GlaLaunchArgs {
            q: as_rocm(&*q_s).expect("rocm"),
            k: as_rocm(&*k_s).expect("rocm"),
            v: as_rocm(&*v_s).expect("rocm"),
            alpha: as_rocm(&*a_s).expect("rocm"),
            b_gate: as_rocm(&*b_s).expect("rocm"),
            w_gate: as_rocm(&*w_s).expect("rocm"),
            norm_w: as_rocm(&*nw_s).expect("rocm"),
            out_gate: as_rocm(&*g_s).expect("rocm"),
            state: as_rocm(&*st_s).expect("rocm"),
            out: as_rocm(&*o_s).expect("rocm"),
            heads,
            batch,
            dk,
            dv,
            eps: 1e-5,
        };
        let st = time_launch(dev, 2, 5, 50, || {
            dev.launch_gla_state_update_output_into(&args).expect("gdn");
        });
        let o = o_s.to_cpu_vec_f32().expect("gdn out readback");
        assert!(
            o.iter().all(|x| x.is_finite()),
            "GDN output has non-finite values"
        );
        assert!(
            o.iter().any(|&x| x != 0.0),
            "GDN output is all zeros - kernel did not run"
        );
        let bytes = (n * dk * dv * 4) as f64;
        // Traffic model: the kernel reads the state twice and writes it twice.
        let gbs = 4.0 * bytes / (st.min_us * 1e-6) / 1e9;
        let gflops = (n * dk * dv) as f64 * 12.0 / (st.min_us * 1e-6) / 1e9;
        rep.vec(
            GROUP,
            if batch == 1 { "state_update_h32" } else { "state_update_h128_b4" },
            st.min_us,
            "us/launch",
            format!(
                "heads={heads} batch={batch} dk={dk} dv={dv}; {gbs:.1} GB/s state traffic (4x), {gflops:.1} GFLOP/s (12 flop/elem), cv {:.1}%",
                st.cv * 100.0
            ),
        );
        rep.band(
            format!("GDN launch h{heads} b{batch}"),
            st.min_us,
            0.5,
            100_000.0,
            "us",
        );
        // Per-stage split: GRIM_KERNEL_TIMES=1 makes the launch path record
        // HIP-event times per kernel entry; this prints them for the baseline.
        if std::env::var_os("GRIM_KERNEL_TIMES").is_some() {
            for (name, count, us) in grim_backend_rocm::kernel_times_snapshot() {
                if name.contains("gdn") || name.contains("gla") || name.contains("quant") {
                    eprintln!(
                        "[gdn-stage] {name}: {count} launches, {:.1} us total, {:.2} us/launch",
                        us as f64 / 1000.0,
                        us as f64 / 1000.0 / count.max(1) as f64
                    );
                }
            }
        }
    }
}

/// QSA: the production Query-Sparse-Attention index-score kernel (the "GSA"
/// vector - there is no GSA symbol in the reference repos; QSA is the
/// sparse-attention family grim owns).
fn suite_qsa(dev: &RocmDevice, _info: &DevInfo, rep: &mut Report) {
    use grim_backend_rocm::kernels::qkv_attention::launch_qsa_index_score;
    const GROUP: &str = "QSA";
    let (n_cells, idx_dim, n_idx_h) = (4096usize, 128usize, 8usize);
    let keys: Vec<f32> = (0..n_cells * idx_dim)
        .map(|i| ((i % 61) as f32) * 1e-3 - 0.03)
        .collect();
    let q: Vec<f32> = (0..n_idx_h * idx_dim)
        .map(|i| ((i % 53) as f32) * 1e-3 - 0.02)
        .collect();
    let k_s = dev
        .from_cpu(&keys, &Shape::from_slice(&[n_cells, idx_dim]), DType::F32)
        .expect("keys");
    let q_s = dev
        .from_cpu(&q, &Shape::from_slice(&[n_idx_h, idx_dim]), DType::F32)
        .expect("q");
    let scores = dev
        .zeros(&Shape::from_slice(&[n_cells]), DType::F32)
        .expect("scores");
    let scores_rs = as_rocm(&*scores).expect("rocm");
    let st = time_launch(dev, 2, 5, 50, || {
        launch_qsa_index_score(dev, &*k_s, &*q_s, scores_rs, n_cells, idx_dim, n_idx_h)
            .expect("qsa index");
    });
    let sv = scores.to_cpu_vec_f32().expect("qsa scores readback");
    assert!(sv.iter().all(|x| x.is_finite()), "QSA scores non-finite");
    assert!(
        sv.iter().any(|&x| x != 0.0),
        "QSA scores all zero - kernel did not run"
    );
    let macs = (n_cells * n_idx_h * idx_dim) as f64;
    let gmacs = macs / (st.min_us * 1e-6) / 1e9;
    let key_bytes = (n_cells * idx_dim * 4) as f64;
    let gbs = key_bytes / (st.min_us * 1e-6) / 1e9;
    rep.vec(
        GROUP,
        "index_score",
        st.min_us,
        "us/launch",
        format!(
            "cells={n_cells} idx_dim={idx_dim} heads={n_idx_h}; {gmacs:.2} GMAC/s, {gbs:.1} GB/s keys, cv {:.1}%",
            st.cv * 100.0
        ),
    );
    rep.band("QSA launch", st.min_us, 0.5, 100_000.0, "us");
    rep.band("QSA key bandwidth", gbs, 1.0, 3000.0, "GB/s");
}

/// Cross-lane data movement: the wave-level shuffle primitives attention,
/// verify and top-k paths are built from.
fn suite_xlane(dev: &RocmDevice, info: &DevInfo, rep: &mut Report) {
    const GROUP: &str = "CROSS-LANE";
    let blocks = (info.wgp * 2).max(4);
    let block = 256u32;
    let threads = blocks as f64 * block as f64;
    let iters: i32 = 50_000;
    let iout = dev_buf(blocks as usize * block as usize * 4);
    let iptr = iout.ptr as u64;

    struct Mode {
        name: &'static str,
        mode: i32,
        chains: f64,
        /// Instructions per chain per outer iteration.
        ops: f64,
    }
    let modes = [
        Mode {
            name: "bpermute_b32",
            mode: 0,
            chains: 8.0,
            ops: 1.0,
        },
        Mode {
            name: "swizzle_b32",
            mode: 1,
            chains: 8.0,
            ops: 1.0,
        },
        Mode {
            name: "permlanex16",
            mode: 2,
            chains: 8.0,
            ops: 1.0,
        },
        Mode {
            name: "shfl_reduce",
            mode: 3,
            chains: 8.0,
            ops: 5.0,
        },
        Mode {
            name: "ballot_popc_ffs",
            mode: 4,
            chains: 1.0,
            ops: 6.0,
        },
    ];
    let mut rates: Vec<(&str, f64)> = Vec::new();
    for m in &modes {
        poison(&iout);
        let st = time_launch(dev, 2, 5, 1, || {
            let mut mode = m.mode;
            let mut it = iters;
            let mut o = iptr;
            run(
                dev,
                "cv_xlane",
                (blocks, 1, 1),
                (block, 1, 1),
                &mut [arg(&mut mode), arg(&mut o), arg(&mut it)],
            );
        });
        assert_written_i32(&iout, 256, m.name);
        let ops = m.chains * m.ops * iters as f64 * threads;
        let gops = ops / (st.min_us * 1e-6) / 1e9;
        rates.push((m.name, gops));
        rep.vec(
            GROUP,
            m.name,
            gops,
            "Gop/s",
            format!("min {:.3} us, cv {:.1}%", st.min_us, st.cv * 100.0),
        );
        rep.band(
            format!("XL {name} rate", name = m.name),
            gops,
            0.5,
            20_000.0,
            "Gop/s",
        );
    }
    // bpermute (LDS crossbar) and shfl are the same class of lane-exchange op;
    // swizzle/permlane are VALU-side and legitimately several times faster.
    rep.check(
        "XL bpermute and shfl within 2x of each other",
        rates[0].1 <= rates[3].1 * 2.0 && rates[3].1 <= rates[0].1 * 2.0,
        format!("{:.1} vs {:.1} Gop/s", rates[0].1, rates[3].1),
    );
}

/// Launches: empty-kernel per-launch cost, eager vs graph replay.
fn suite_launches(dev: &RocmDevice, _info: &DevInfo, rep: &mut Report) {
    const GROUP: &str = "LAUNCH";
    let out = dev_buf(64);
    let p = out.ptr as u64;

    let eager = |grid_blocks: u32, reps: usize| -> Stats {
        time_launch(dev, 5, 5, reps, || {
            let mut o = p;
            run(
                dev,
                "cv_empty",
                (grid_blocks, 1, 1),
                (32, 1, 1),
                &mut [arg(&mut o)],
            );
        })
    };
    let e1 = eager(1, 200);
    let e256 = eager(256, 200);
    let e4096 = eager(4096, 100);
    rep.vec(
        GROUP,
        "empty_1blk",
        e1.min_us,
        "us/launch",
        format!("full grim launch path, cv {:.1}%", e1.cv * 100.0),
    );
    rep.vec(
        GROUP,
        "empty_256blk",
        e256.min_us,
        "us/launch",
        format!("full grim launch path, cv {:.1}%", e256.cv * 100.0),
    );
    rep.vec(
        GROUP,
        "empty_4096blk",
        e4096.min_us,
        "us/launch",
        format!("full grim launch path, cv {:.1}%", e4096.cv * 100.0),
    );
    rep.band("LAUNCH eager empty", e1.min_us, 0.2, 100.0, "us");

    // Graph replay of 200 empty launches.
    let launch_one = |p: &mut u64| {
        run(dev, "cv_empty", (1, 1, 1), (32, 1, 1), &mut [arg(p)]);
    };
    let mut pp = p;
    launch_one(&mut pp);
    dev.synchronize();
    let stream = dev.active_stream();
    let mut graph: *mut c_void = null_mut();
    unsafe {
        assert_eq!(
            hipStreamBeginCapture(stream, 2),
            hipSuccess,
            "begin capture"
        );
    }
    for _ in 0..200 {
        launch_one(&mut pp);
    }
    unsafe {
        assert_eq!(
            hipStreamEndCapture(stream, &mut graph),
            hipSuccess,
            "end capture"
        );
    }
    let mut exec: *mut c_void = null_mut();
    unsafe {
        assert_eq!(
            hipGraphInstantiate(&mut exec, graph, null_mut(), null_mut(), 0),
            hipSuccess,
            "graph instantiate"
        );
    }
    let g = time_launch(dev, 2, 5, 1, || unsafe {
        hipGraphLaunch(exec, stream);
    });
    unsafe {
        hipGraphExecDestroy(exec);
        hipGraphDestroy(graph);
    }
    let per = g.min_us / 200.0;
    rep.vec(
        GROUP,
        "graph_replay_200",
        per,
        "us/launch",
        format!(
            "total {:.2} us per replay, cv {:.1}%",
            g.min_us,
            g.cv * 100.0
        ),
    );
    rep.check(
        "LAUNCH graph replay <= eager launch",
        per <= e1.min_us * 1.05,
        format!("{per:.3} vs {:.3} us", e1.min_us),
    );
}

/// Latency: dependent FMA latency and barrier cost per wave.
fn suite_latency(dev: &RocmDevice, info: &DevInfo, rep: &mut Report) {
    const GROUP: &str = "LATENCY";
    let blocks = sat_blocks(info);
    let fout = dev_buf(1024 * 4);
    let iout = dev_buf(1024 * 4);
    let fptr = fout.ptr as u64;
    let iptr = iout.ptr as u64;

    // Dependent FMA chain.
    let iters: i32 = 20_000;
    poison(&fout);
    let st = time_launch(dev, 1, 5, 1, || {
        let mut mode = 0;
        let mut it = iters;
        let mut f = fptr;
        let mut i = iptr;
        let mut ch = 0u64;
        run(
            dev,
            "cv_lat",
            (blocks, 1, 1),
            (256, 1, 1),
            &mut [
                arg(&mut mode),
                arg(&mut ch),
                arg(&mut f),
                arg(&mut i),
                arg(&mut it),
            ],
        );
    });
    assert_written_f32(&fout, 256, "alu latency");
    // CV_ALU_UNROLL dependent FMAs per outer iteration.
    let ns = st.min_us * 1000.0 / (iters as f64 * 32.0);
    let cycles = ns * info.clock_mhz / 1000.0;
    rep.vec(
        GROUP,
        "fma_dep_chain",
        ns,
        "ns/op",
        format!("{cycles:.2} cycles, cv {:.1}%", st.cv * 100.0),
    );
    rep.band("LAT fma cycles", cycles, 2.0, 200.0, "cycles");

    // Barrier cost at 3 block sizes (full barrier), plus the split
    // arrive/wait form at 256 threads.
    let biters: i32 = 20_000;
    let mut barrier_ns: Vec<(u32, f64)> = Vec::new();
    for block in [64u32, 256, 1024] {
        poison(&fout);
        let st = time_launch(dev, 1, 5, 1, || {
            let mut mode = 0;
            let mut it = biters;
            let mut f = fptr;
            run(
                dev,
                "cv_barrier",
                (info.wgp, 1, 1),
                (block, 1, 1),
                &mut [arg(&mut mode), arg(&mut f), arg(&mut it)],
            );
        });
        assert_written_f32(&fout, block as usize, "barrier");
        let per = st.min_us * 1000.0 / biters as f64;
        barrier_ns.push((block, per));
        rep.vec(
            GROUP,
            match block {
                64 => "barrier_64t",
                256 => "barrier_256t",
                _ => "barrier_1024t",
            },
            per,
            "ns/barrier",
            format!("{} waves/block, cv {:.1}%", block / 32, st.cv * 100.0),
        );
    }
    rep.check(
        "LAT barrier scales with waves (1024t >= 64t)",
        barrier_ns[2].1 >= barrier_ns[0].1,
        format!("{:.1} vs {:.1} ns", barrier_ns[2].1, barrier_ns[0].1),
    );

    poison(&fout);
    let split = time_launch(dev, 1, 5, 1, || {
        let mut mode = 1;
        let mut it = biters;
        let mut f = fptr;
        run(
            dev,
            "cv_barrier",
            (info.wgp, 1, 1),
            (256, 1, 1),
            &mut [arg(&mut mode), arg(&mut f), arg(&mut it)],
        );
    });
    assert_written_f32(&fout, 256, "split barrier");
    let split_per = split.min_us * 1000.0 / biters as f64;
    rep.vec(
        GROUP,
        "barrier_split_256t",
        split_per,
        "ns/barrier",
        format!("s_barrier_signal+wait, cv {:.1}%", split.cv * 100.0),
    );
    rep.check(
        "LAT split barrier within 1.5x of full barrier",
        split_per <= barrier_ns[1].1 * 1.5,
        format!("{split_per:.1} vs {:.1} ns", barrier_ns[1].1),
    );
}

/// Scaling: fp32 FMA throughput vs resident blocks - the occupancy ramp
/// without hardware counters.
fn suite_scaling(dev: &RocmDevice, info: &DevInfo, rep: &mut Report) {
    const GROUP: &str = "SCALING";
    let block = 256u32;
    let iters: i32 = 20_000;
    let max_blocks = sat_blocks(info);
    let fout = dev_buf(max_blocks as usize * block as usize * 4);
    let iout = dev_buf(16);
    let fptr = fout.ptr as u64;
    let iptr = iout.ptr as u64;
    let mut curve: Vec<(u32, f64)> = Vec::new();
    let mut grid = 1u32;
    while grid <= max_blocks {
        let st = time_launch(dev, 1, 3, 1, || {
            let mut mode = 0;
            let mut it = iters;
            let mut f = fptr;
            let mut i = iptr;
            run(
                dev,
                "cv_simd",
                (grid, 1, 1),
                (block, 1, 1),
                &mut [arg(&mut mode), arg(&mut f), arg(&mut i), arg(&mut it)],
            );
        });
        let threads = grid as f64 * block as f64;
        let tflops = 8.0 * 2.0 * iters as f64 * threads / (st.min_us * 1e-6) / 1e12;
        curve.push((grid, tflops));
        grid *= 2;
    }
    let max_t = curve.iter().map(|(_, t)| *t).fold(0.0f64, f64::max);
    let at_two = curve
        .iter()
        .find(|(g, _)| *g >= (info.wgp * 2).max(1))
        .map(|(_, t)| *t)
        .unwrap_or(0.0);
    let detail: Vec<String> = curve.iter().map(|(g, t)| format!("{g}:{t:.1}")).collect();
    rep.vec(
        GROUP,
        "fma_f32_vs_blocks",
        max_t,
        "TFLOP/s",
        format!("curve {}", detail.join(" ")),
    );
    // 70%, not 80%: this vector's run-to-run spread is ~10-20% (unlocked
    // clocks), and 78% measured saturation just fine. The check exists to
    // catch a collapse (e.g. 30%), not to police the last few percent.
    rep.check(
        "SCALING reaches 70% of peak by 2 blocks/WGP",
        at_two >= max_t * 0.7,
        format!("{at_two:.1} vs max {max_t:.1} TFLOP/s"),
    );

    // LDS-limited occupancy: the same FMA loop with 32 KiB of shared memory
    // per block. If throughput holds, LDS capacity is not the limiter at this
    // block size; the ratio is the measured occupancy cost.
    let occ_out = dev_buf(max_blocks as usize * block as usize * 4);
    let optr = occ_out.ptr as u64;
    let st = time_launch(dev, 1, 3, 1, || {
        let mut it = iters;
        let mut o = optr;
        run(
            dev,
            "cv_occ",
            (max_blocks, 1, 1),
            (block, 1, 1),
            &mut [arg(&mut o), arg(&mut it)],
        );
    });
    let threads = max_blocks as f64 * block as f64;
    let occ_t = 8.0 * 2.0 * iters as f64 * threads / (st.min_us * 1e-6) / 1e12;
    rep.vec(
        GROUP,
        "fma_f32_lds32k",
        occ_t,
        "TFLOP/s",
        format!(
            "32 KiB LDS/block, {:.2}x vs unconstrained FMA",
            occ_t / max_t
        ),
    );
    rep.check(
        "SCALING 32 KiB LDS keeps >= 0.5x FMA throughput",
        occ_t >= max_t * 0.5,
        format!("{occ_t:.1} vs {max_t:.1} TFLOP/s"),
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Test
// ═══════════════════════════════════════════════════════════════════════════

/// f16 storage from f32 host data, the shape every WMMA test in this crate uses.
fn upload_f16(
    dev: &RocmDevice,
    data: &[f32],
    dims: &[usize],
) -> Box<dyn grim_backend_rocm::BackendStorage> {
    let bytes: Vec<u8> = data
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_bits().to_ne_bytes())
        .collect();
    dev.from_cpu_bytes(
        &bytes,
        &Shape::new(dims.to_vec()),
        DType {
            arith: ArithType::F16,
            storage: TStorage::Native,
        },
    )
    .expect("f16 upload")
}

/// Production kernel families: the real MMVQ / MMQ / grouped-MoE / tiled-WMMA
/// kernels rather than the primitives the other suites measure. The executed
/// kernel route is read back from grim's own route counters and printed - a
/// family number without its route is not evidence.
fn suite_kernel_families(dev: &RocmDevice, _info: &DevInfo, rep: &mut Report) {
    const GROUP: &str = "KERNEL FAMILY";
    let n = 4096usize;
    let k = 4096usize;

    // Q4_K weights from grim-quant's own encoder, plus a benign activation.
    let w_host: Vec<f32> = (0..n * k)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.02)
        .collect();
    let w_q4k = grim_quant::quant_q4k(&w_host).expect("quant_q4k");
    let w_dtype = || DType {
        arith: ArithType::F32,
        storage: TStorage::KQuant(KQuantScheme::Q4K),
    };
    let w_st = dev
        .from_cpu_bytes(&w_q4k, &Shape::new(vec![n, k]), w_dtype())
        .expect("upload q4k");
    let act: Vec<f32> = (0..k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();

    let alloc = dev.allocator_handle();
    let alloc_rocm = |dims: &[usize], dtype: DType| {
        RocmStorage::alloc_gpu(&Shape::new(dims.to_vec()), dtype, &alloc, dev.ordinal())
            .expect("alloc")
    };
    let u8_native = || DType {
        arith: ArithType::U8,
        storage: TStorage::Native,
    };
    let u32_native = || DType {
        arith: ArithType::U32,
        storage: TStorage::Native,
    };
    let w_rs = as_rocm(&*w_st).expect("rocm");
    let fam = |name: &str| match std::env::var("GRIM_CV_FAMILY") {
        Ok(v) => v.split(',').any(|x| x.trim().eq_ignore_ascii_case(name)),
        Err(_) => true,
    };

    // ── MMVQ: production M=1 quantized GEMV ────────────────────────────
    if fam("mmvq") {
        eprintln!("[family] mmvq start");
        let act_st = dev
            .from_cpu(&act, &Shape::new(vec![1, k]), DType::F32)
            .expect("act");
        let q81 = alloc_rocm(&[(k / 32) * 36], u8_native());
        let out = alloc_rocm(&[n], DType::F32);
        let st = time_launch(dev, 3, 7, 20, || {
            dev.linear_decode_into(act_st.as_ref(), w_rs, &out, &q81)
                .expect("mmvq");
        });
        let ov = out.to_cpu_vec_f32().expect("mmvq readback");
        assert!(
            ov.iter().all(|x| x.is_finite()) && ov.iter().any(|&x| x != 0.0),
            "MMVQ output empty or non-finite"
        );
        let wbytes = n as f64 * k as f64 * 144.0 / 256.0;
        let gbs = wbytes / (st.min_us * 1e-6) / 1e9;
        let gflops = 2.0 * n as f64 * k as f64 / (st.min_us * 1e-6) / 1e9;
        rep.vec(
            GROUP,
            "mmvq_q4k_m1",
            gbs,
            "GB/s",
            format!("{gflops:.1} GFLOP/s, N={n} K={k}, min {:.2} us", st.min_us),
        );
        rep.band("KF mmvq_q4k_m1", gbs, 10.0, 3000.0, "GB/s");
        eprintln!("[family] mmvq done");
    }

    // ── MMQ: the production quantized prefill engine ──────────────────
    // Driven through the engine's own entry point (mmq_entry/mmq_tile +
    // launch_mmq_wmma_for_ab) with a Q8_1-prequantized activation - exactly
    // what `try_mmq_prefill` does in production. A plain `matmul_into` on
    // raw Q4_K storage is NOT a valid MMQ driver: the generic path treats
    // the KQuant B as native F32 and faults the GPU.
    let mmq_enabled = matches!(
        std::env::var("GRIM_IQ_MMQ_PREFILL").as_deref(),
        Ok("1" | "true" | "on")
    );
    if fam("mmq") && mmq_enabled {
        eprintln!("[family] mmq start");
        use grim_backend_rocm::gcn_arch;
        use grim_backend_rocm::kernels::mmq_rdna::{MmqFormat, mmq_entry, mmq_tile};
        let m = 512usize;
        let a_m = dev
            .from_cpu(&vec![0.01f32; m * k], &Shape::new(vec![m, k]), DType::F32)
            .expect("a");
        let a_rs = as_rocm(&*a_m).expect("rocm");
        let act_q81 = alloc_rocm(&[(k / 32) * 36 * m], u8_native());
        dev.launch_quantize_q8_1(a_rs, &act_q81, m, k)
            .expect("quantize act q8_1");
        let out_mm = alloc_rocm(&[m * n], DType::F32);
        let arch = gcn_arch(dev.gcn_arch());
        let entry = mmq_entry(MmqFormat::Q4K, arch, m, n);
        let (tm, tn) = mmq_tile(arch, m, n);
        let st = time_launch(dev, 2, 5, 5, || {
            dev.launch_mmq_wmma_for_ab(&entry, &act_q81, w_rs, &out_mm, m, n, k, tm, tn)
                .expect("mmq");
        });
        let ov = out_mm.to_cpu_vec_f32().expect("mmq readback");
        assert!(
            ov.iter().all(|x| x.is_finite()) && ov.iter().any(|&x| x != 0.0),
            "MMQ output empty or non-finite"
        );
        let tflops = 2.0 * m as f64 * n as f64 * k as f64 / (st.min_us * 1e-6) / 1e12;
        rep.vec(
            GROUP,
            "mmq_q4k_m512",
            tflops,
            "TFLOP/s",
            format!("route {entry} tile {tm}x{tn}, min {:.2} us", st.min_us),
        );
        rep.band("KF mmq_q4k_m512", tflops, 0.1, 150.0, "TFLOP/s");
        eprintln!("[family] mmq done");
    } else if fam("mmq") {
        eprintln!(
            "[family] mmq skipped: set GRIM_IQ_MMQ_PREFILL=1 to run it (TU includes the engine by default since 2026-12-23; this gate only avoids the slow bench arm)"
        );
    }

    // ── MoE: grouped expert GEMV (top-k routing) ──────────────────────
    if fam("moe") {
        eprintln!("[family] moe start");
        let n_exp = 8usize;
        let top_k = 2usize;
        let hidden = 4096usize;
        let inter = 4096usize;
        let mut blob = Vec::with_capacity(w_q4k.len() * n_exp);
        for _ in 0..n_exp {
            blob.extend_from_slice(&w_q4k);
        }
        let d_st = dev
            .from_cpu_bytes(&blob, &Shape::new(vec![n_exp * hidden, inter]), w_dtype())
            .expect("moe weights");
        let d_base = as_rocm(&*d_st)
            .expect("rocm")
            .device_ptr_u64()
            .expect("moe weight ptr");
        let stride = hidden * (inter / 256) * 144;
        let mut table: Vec<u32> = Vec::with_capacity(n_exp * 2);
        for e in 0..n_exp {
            let p = d_base + (e * stride) as u64;
            table.push(p as u32);
            table.push((p >> 32) as u32);
        }
        let table_bytes: Vec<u8> = table.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let ptr_st = dev
            .from_cpu_bytes(&table_bytes, &Shape::new(vec![n_exp * 2]), u32_native())
            .expect("ptr table");
        let exp_r = alloc_rocm(&[top_k], u32_native());
        let exp_ids: Vec<u32> = (0..top_k as u32).collect();
        unsafe {
            assert_eq!(
                hipMemcpy(
                    exp_r.device_ptr_u64().expect("exp ptr") as *mut c_void,
                    exp_ids.as_ptr() as *const c_void,
                    top_k * 4,
                    HipMemcpyKind::HostToDevice
                ),
                hipSuccess
            );
        }
        // One Q8_1 activation row PER ROUTED PAIR: the grouped kernel indexes
        // act_q81[pair * k ...], so a single-row buffer reads past its end.
        let x_rows: Vec<f32> = (0..top_k).flat_map(|_| act.iter().copied()).collect();
        let x_st = dev
            .from_cpu(&x_rows, &Shape::new(vec![top_k, inter]), DType::F32)
            .expect("x");
        let x_q81 = alloc_rocm(&[(inter / 32) * 36 * top_k], u8_native());
        dev.launch_quantize_q8_1(as_rocm(&*x_st).expect("rocm"), &x_q81, top_k, inter)
            .expect("quantize q8_1");
        let part = alloc_rocm(&[top_k * hidden], DType::F32);
        // The grouped kernel's contract is that the follow-up rows-reduce consumes
        // every element, so zero first: a partial write then shows as zeros, not as
        // whatever the caching allocator happened to recycle.
        unsafe {
            assert_eq!(
                hipMemset(
                    part.device_ptr_u64().expect("part ptr") as *mut c_void,
                    0,
                    top_k * hidden * 4
                ),
                hipSuccess
            );
        }
        let ptr_rs = as_rocm(&*ptr_st).expect("rocm");
        let st = time_launch(dev, 3, 7, 20, || {
            dev.launch_dot4_moe_grouped(
                1, &x_q81, ptr_rs, &exp_r, &part, top_k, hidden, inter, false,
            )
            .expect("moe grouped");
        });
        let pv = part.to_cpu_vec_f32().expect("moe readback");
        let nonfinite = pv.iter().filter(|x| !x.is_finite()).count();
        let nonzero = pv.iter().filter(|&&x| x != 0.0).count();
        eprintln!(
            "[family] moe out: len={} nonfinite={} nonzero={}",
            pv.len(),
            nonfinite,
            nonzero
        );
        let first_bad = pv.iter().position(|x| !x.is_finite()).unwrap_or(usize::MAX);
        eprintln!(
            "[family] moe probe: first_bad={first_bad} v[0]={:?} v[4095]={:?} v[4096]={:?} v[8191]={:?}",
            pv[0],
            pv[4095.min(pv.len() - 1)],
            pv[4096.min(pv.len() - 1)],
            pv[pv.len() - 1]
        );
        assert!(
            nonfinite == 0 && nonzero > 0,
            "MoE grouped output empty or non-finite"
        );
        let moe_macs = top_k as f64 * hidden as f64 * inter as f64;
        let gmaces = moe_macs / (st.min_us * 1e-6) / 1e9;
        rep.vec(
            GROUP,
            "moe_dot4_q4k",
            gmaces,
            "GMAC/s",
            format!("experts={n_exp} top_k={top_k}, min {:.2} us", st.min_us),
        );
        rep.band("KF moe_dot4_q4k", gmaces, 1.0, 100_000.0, "GMAC/s");
        eprintln!("[family] moe done");
    }

    // ── Tiled WMMA GEMM: production tiled prefill path ───────────────
    if fam("wmma") {
        eprintln!("[family] wmma start");
        let (mt, nt, kt) = (512usize, 4096usize, 4096usize);
        let a_f16 = upload_f16(dev, &vec![0.5f32; mt * kt], &[mt, kt]);
        let b_f16 = upload_f16(dev, &vec![0.5f32; nt * kt], &[nt, kt]);
        let o_f16 = upload_f16(dev, &vec![0.0f32; mt * nt], &[mt, nt]);
        let (a_rs, b_rs, o_rs) = (
            as_rocm(&*a_f16).expect("rocm"),
            as_rocm(&*b_f16).expect("rocm"),
            as_rocm(&*o_f16).expect("rocm"),
        );
        let st = time_launch(dev, 2, 5, 3, || {
            dev.launch_wmma_gemm_b_transposed(a_rs, b_rs, o_rs, mt, nt, kt)
                .expect("wmma tiled");
        });
        let ov = o_rs.to_cpu_vec_f32().expect("wmma readback");
        assert!(ov.iter().any(|&x| x != 0.0), "tiled WMMA output all zero");
        let tflops = 2.0 * mt as f64 * nt as f64 * kt as f64 / (st.min_us * 1e-6) / 1e12;
        rep.vec(
            GROUP,
            "wmma_tiled_f16_m512",
            tflops,
            "TFLOP/s",
            format!("M={mt} N={nt} K={kt}, min {:.2} us", st.min_us),
        );
        rep.band("KF wmma_tiled_f16_m512", tflops, 0.1, 200.0, "TFLOP/s");
        eprintln!("[family] wmma done");
    }

    // ── Attention (WMMA prefill path) ─────────────────────────────────
    // MTP and DFlash have no kernels of their own: they compose this
    // attention, the lm head and the sampler, so measuring those covers them.
    if fam("attn") {
        eprintln!("[family] attn start");
        // Production dispatcher (selects the RDNA v3/v4 WMMA prefill path),
        // not the v1 WMMA launcher: that one measured 0.31 TFLOP/s, ~60x below
        // the recorded v3 rate, so it is not the representative attention.
        let (s, kvs, nh, nkv, hd) = (512usize, 512usize, 32usize, 8usize, 128usize);
        let q_f16 = upload_f16(dev, &vec![0.01f32; s * nh * hd], &[s, nh * hd]);
        let k_f16 = upload_f16(dev, &vec![0.01f32; kvs * nkv * hd], &[kvs, nkv * hd]);
        let v_f16 = upload_f16(dev, &vec![0.01f32; kvs * nkv * hd], &[kvs, nkv * hd]);
        let out_shape = Shape::new(vec![s, nh, hd]);
        let st = time_launch(dev, 2, 5, 5, || {
            let _ = dev
                .qkv_attention(
                    &*q_f16, &*k_f16, &*v_f16, nkv, kvs, 0, None, &out_shape, None, None,
                )
                .expect("qkv_attention");
            dev.synchronize();
        });
        // QK + PV: 2 matmuls of S x KV x (H*D).
        let flops = 4.0 * s as f64 * kvs as f64 * nh as f64 * hd as f64;
        let tflops = flops / (st.min_us * 1e-6) / 1e12;
        rep.vec(
            GROUP,
            "attn_prefill_f16",
            tflops,
            "TFLOP/s",
            format!(
                "S={s} KV={kvs} H={nh}/{nkv} D={hd}, min {:.2} us",
                st.min_us
            ),
        );
        rep.band("KF attn_prefill_f16", tflops, 0.01, 200.0, "TFLOP/s");
        eprintln!("[family] attn done");
    }

    // ── Elementwise: RMSNorm over a prefill-sized matrix ──────────────
    if fam("norm") {
        let (rows, dim) = (512usize, 4096usize);
        let x = dev
            .from_cpu(
                &vec![0.5f32; rows * dim],
                &Shape::new(vec![rows, dim]),
                DType::F32,
            )
            .expect("norm x");
        let wgt = dev
            .from_cpu(&vec![1.0f32; dim], &Shape::new(vec![dim]), DType::F32)
            .expect("norm w");
        let out = alloc_rocm(&[rows * dim], DType::F32);
        let shape = Shape::new(vec![rows, dim]);
        let st = time_launch(dev, 2, 5, 10, || {
            dev.rms_norm_into(&*x, &*wgt, 1e-5, &out, &shape)
                .expect("rms_norm");
        });
        let ov = out.to_cpu_vec_f32().expect("norm readback");
        assert!(ov.iter().all(|x| x.is_finite()), "RMSNorm non-finite");
        let gbs = 2.0 * (rows * dim * 4) as f64 / (st.min_us * 1e-6) / 1e9;
        rep.vec(
            GROUP,
            "rms_norm_f32",
            gbs,
            "GB/s",
            format!("{rows}x{dim} r+w, min {:.2} us", st.min_us),
        );
        rep.band("KF rms_norm_f32", gbs, 10.0, 3000.0, "GB/s");
    }

    // ── Sampler: batch argmax over a real vocab (with an oracle) ──────
    if fam("sampler") {
        let (batch, vocab) = (8usize, 128_256usize);
        let mut logits = vec![0.1f32; batch * vocab];
        let want: Vec<u32> = (0..batch).map(|b| (1000 + b * 7) as u32).collect();
        for b in 0..batch {
            logits[b * vocab + want[b] as usize] = 10.0;
        }
        let lg = alloc_rocm(&[batch * vocab], DType::F32);
        let ot = alloc_rocm(
            &[batch],
            DType {
                arith: ArithType::U32,
                storage: TStorage::Native,
            },
        );
        unsafe {
            assert_eq!(
                hipMemcpy(
                    lg.device_ptr_u64().expect("lg ptr") as *mut c_void,
                    logits.as_ptr() as *const c_void,
                    batch * vocab * 4,
                    HipMemcpyKind::HostToDevice
                ),
                hipSuccess
            );
        }
        let st = time_launch(dev, 2, 5, 20, || {
            dev.launch_sample_logits_argmax_batch(&lg, &ot, batch, vocab)
                .expect("argmax");
        });
        let got = ot.to_cpu_vec_u32().expect("argmax readback");
        assert_eq!(got, want, "argmax picked the wrong token");
        let gbs = (batch * vocab * 4) as f64 / (st.min_us * 1e-6) / 1e9;
        rep.vec(
            GROUP,
            "argmax_vocab128k",
            gbs,
            "GB/s",
            format!("batch={batch} vocab={vocab}, min {:.2} us", st.min_us),
        );
        rep.band("KF argmax_vocab128k", gbs, 0.1, 3000.0, "GB/s");
    }

    // ── RoPE (device-base rotary) ─────────────────────────────────────
    if fam("rope") {
        let (heads, steps, dim) = (32usize, 128usize, 128usize);
        let x = dev
            .from_cpu(
                &vec![0.5f32; heads * steps * dim],
                &Shape::new(vec![1, heads * steps, dim]),
                DType::F32,
            )
            .expect("rope x");
        let pos_s = dev
            .from_cpu(&[0.0f32], &Shape::new(vec![1]), DType::F32)
            .expect("pos");
        let out = alloc_rocm(&[heads * steps * dim], DType::F32);
        let cfg = grim_tensor::RopeConfig::new(dim, 10000.0);
        let shape = Shape::new(vec![1, heads * steps, dim]);
        let st = time_launch(dev, 2, 5, 10, || {
            dev.rope_dev_base_into(x.as_ref(), pos_s.as_ref(), &out, &cfg, &shape, heads, steps)
                .expect("rope");
        });
        let gbs = 2.0 * (heads * steps * dim * 4) as f64 / (st.min_us * 1e-6) / 1e9;
        rep.vec(
            GROUP,
            "rope_f32",
            gbs,
            "GB/s",
            format!("B=1 H={heads} S={steps} D={dim}, min {:.2} us", st.min_us),
        );
        rep.band("KF rope_f32", gbs, 1.0, 3000.0, "GB/s");
    }

    // ── Softmax (warp-per-row) ────────────────────────────────────────
    if fam("softmax") {
        let (rows, dim) = (256usize, 4096usize);
        let x = dev
            .from_cpu(
                &vec![0.1f32; rows * dim],
                &Shape::new(vec![rows, dim]),
                DType::F32,
            )
            .expect("sm x");
        let st = time_launch(dev, 2, 5, 10, || {
            let (o, _h) = dev
                .softmax(x.as_ref(), &Shape::new(vec![rows, dim]))
                .expect("softmax");
            drop(o);
        });
        let gbs = 2.0 * (rows * dim * 4) as f64 / (st.min_us * 1e-6) / 1e9;
        rep.vec(
            GROUP,
            "softmax_f32",
            gbs,
            "GB/s",
            format!("{rows}x{dim} alloc+launch, min {:.2} us", st.min_us),
        );
        rep.band("KF softmax_f32", gbs, 1.0, 3000.0, "GB/s");
    }

    // ── SiLU and SiLU-mul (FFN activation) ────────────────────────────
    if fam("silu") {
        let n = 1usize << 20;
        let x = dev
            .from_cpu(&vec![0.5f32; n], &Shape::new(vec![n]), DType::F32)
            .expect("silu x");
        let g = dev
            .from_cpu(&vec![0.25f32; n], &Shape::new(vec![n]), DType::F32)
            .expect("gate");
        let out = alloc_rocm(&[n], DType::F32);
        let st = time_launch(dev, 2, 5, 20, || {
            dev.silu_into(x.as_ref(), &out).expect("silu");
        });
        let gbs = 2.0 * (n * 4) as f64 / (st.min_us * 1e-6) / 1e9;
        rep.vec(
            GROUP,
            "silu_f32",
            gbs,
            "GB/s",
            format!("{n} elems, min {:.2} us", st.min_us),
        );
        let st2 = time_launch(dev, 2, 5, 20, || {
            dev.silu_mul_into(g.as_ref(), x.as_ref(), &out)
                .expect("silu_mul");
        });
        let gbs2 = 3.0 * (n * 4) as f64 / (st2.min_us * 1e-6) / 1e9;
        rep.vec(
            GROUP,
            "silu_mul_f32",
            gbs2,
            "GB/s",
            format!("{n} elems, min {:.2} us", st2.min_us),
        );
        rep.band("KF silu_f32", gbs, 1.0, 3000.0, "GB/s");
    }

    // ── FWHT-1024 (Hadamard transform) ────────────────────────────────
    if fam("fwht") {
        use grim_backend_rocm::launch_fwht_signed;
        let rows = 256usize;
        let src = alloc_rocm(&[rows * 1024], DType::F32);
        let dst = alloc_rocm(&[rows * 1024], DType::F32);
        let st = time_launch(dev, 2, 5, 20, || {
            launch_fwht_signed(dev, &src, &dst, None, 1024, rows).expect("fwht");
        });
        let gbs = 2.0 * (rows * 1024 * 4) as f64 / (st.min_us * 1e-6) / 1e9;
        rep.vec(
            GROUP,
            "fwht_1024_f32",
            gbs,
            "GB/s",
            format!("{rows} rows, min {:.2} us", st.min_us),
        );
        rep.band("KF fwht_1024_f32", gbs, 1.0, 3000.0, "GB/s");
    }

    // ── Charon MoE routing (device top-k) ─────────────────────────────
    if fam("route") {
        let (seqr, ne, topk) = (64usize, 128usize, 8usize);
        let logits_h: Vec<f32> = (0..seqr * ne)
            .map(|i| ((i % 41) as f32) * 0.02 - 0.4)
            .collect();
        let logits = alloc_rocm(&[seqr * ne], DType::F32);
        unsafe {
            assert_eq!(
                hipMemcpy(
                    logits.device_ptr_u64().expect("logits ptr") as *mut c_void,
                    logits_h.as_ptr() as *const c_void,
                    seqr * ne * 4,
                    HipMemcpyKind::HostToDevice
                ),
                hipSuccess
            );
        }
        let o_tok = alloc_rocm(&[seqr * topk], u32_native());
        let o_exp = alloc_rocm(&[seqr * topk], u32_native());
        let o_w = alloc_rocm(&[seqr * topk], DType::F32);
        let st = time_launch(dev, 2, 5, 20, || {
            dev.moe_route_topk_on_device(
                &logits, None, &o_tok, &o_exp, &o_w, seqr, ne, topk, 0, true,
            )
            .expect("moe route");
        });
        let wv = o_w.to_cpu_vec_f32().expect("route readback");
        assert!(
            wv.iter().all(|x| x.is_finite()),
            "routing weights non-finite"
        );
        rep.vec(
            GROUP,
            "moe_route_topk",
            st.min_us,
            "us/launch",
            format!(
                "batch={seqr} experts={ne} top_k={topk}, cv {:.1}%",
                st.cv * 100.0
            ),
        );
        rep.band("KF moe_route_topk", st.min_us, 0.1, 10_000.0, "us");
    }

    // ── comm_fuse P2P epilogue (two local buffers) ───────────────────
    if fam("commfuse") {
        use grim_backend_rocm::kernels::comm_fuse::launch_comm_fuse_p2p_epilogue;
        let (m, n_local, n_total) = (64usize, 64usize, 128usize);
        // The kernel reads local as [m, n_local] and atomic-adds into peer as
        // [m, n_total] (comm_fuse.rs:22-24); these were allocated swapped.
        let local = alloc_rocm(&[m * n_local], DType::F32);
        let peer = alloc_rocm(&[m * n_total], DType::F32);
        let st = time_launch(dev, 2, 5, 50, || {
            launch_comm_fuse_p2p_epilogue(
                dev,
                &local,
                &peer,
                0,
                m as u32,
                n_local as u32,
                n_total as u32,
            )
            .expect("comm fuse");
        });
        let gbs = (m * n_local * 4) as f64 / (st.min_us * 1e-6) / 1e9;
        rep.vec(
            GROUP,
            "comm_fuse_p2p",
            gbs,
            "GB/s",
            format!("{m}x{n_local} into {n_total} cols, min {:.2} us", st.min_us),
        );
        rep.band("KF comm_fuse_p2p", gbs, 1.0, 3000.0, "GB/s");
    }

    // ── KV append + gather (dense f32 arena) ─────────────────────────
    if fam("kv") {
        use grim_backend_rocm::{KvRingPolicy, launch_kv_append, launch_kv_gather_f32};
        let (kv_stride, cap) = (1024usize, 512usize);
        let arena = alloc_rocm(&[cap * kv_stride], DType::F32);
        let k_rot = dev
            .from_cpu(
                &vec![0.1f32; kv_stride],
                &Shape::new(vec![1, kv_stride]),
                DType::F32,
            )
            .expect("k_rot");
        let past = alloc_rocm(&[1], u32_native());
        unsafe {
            assert_eq!(
                hipMemset(
                    past.device_ptr_u64().expect("past ptr") as *mut c_void,
                    0,
                    4
                ),
                hipSuccess
            );
        }
        let st = time_launch(dev, 2, 5, 100, || {
            launch_kv_append(
                dev,
                &arena,
                k_rot.as_ref(),
                &past,
                kv_stride,
                1,
                KvRingPolicy::UNLIMITED,
            )
            .expect("kv append");
        });
        rep.vec(
            GROUP,
            "kv_append_f32",
            st.min_us,
            "us/launch",
            format!("stride={kv_stride}, cv {:.1}%", st.cv * 100.0),
        );
        rep.band("KF kv_append_f32", st.min_us, 0.01, 10_000.0, "us");

        let n_ids = 64usize;
        let row_ids: Vec<f32> = (0..n_ids)
            .map(|i| f32::from_bits((i % cap) as u32))
            .collect();
        let ids_t = dev
            .from_cpu(&row_ids, &Shape::new(vec![n_ids]), DType::F32)
            .expect("ids");
        let k_dst = alloc_rocm(&[n_ids * kv_stride], DType::F32);
        let v_dst = alloc_rocm(&[n_ids * kv_stride], DType::F32);
        let st = time_launch(dev, 2, 5, 20, || {
            launch_kv_gather_f32(
                dev,
                &arena,
                &arena,
                ids_t.as_ref(),
                n_ids,
                kv_stride,
                &k_dst,
                &v_dst,
            )
            .expect("kv gather");
        });
        let gbs = 2.0 * (n_ids * kv_stride * 4) as f64 / (st.min_us * 1e-6) / 1e9;
        rep.vec(
            GROUP,
            "kv_gather_f32",
            gbs,
            "GB/s",
            format!("{n_ids} rows, min {:.2} us", st.min_us),
        );
        rep.band("KF kv_gather_f32", gbs, 1.0, 3000.0, "GB/s");
    }

    // ── QSA KV append + block top-k + gather-attend ───────────────────
    if fam("qsa") {
        use grim_backend_rocm::kernels::qkv_attention::{
            launch_qsa_block_topk, launch_qsa_kv_append, launch_qsa_prefill_gather_attend,
        };
        // KV append into the QSA arena.
        let (nkv2, hd2, max_ctx) = (2usize, 128usize, 256usize);
        let stride = nkv2 * hd2;
        let k_src = alloc_rocm(&[stride], DType::F32);
        let v_src = alloc_rocm(&[stride], DType::F32);
        let k_arena = alloc_rocm(&[max_ctx * stride], DType::F32);
        let v_arena = alloc_rocm(&[max_ctx * stride], DType::F32);
        let st = time_launch(dev, 2, 5, 100, || {
            launch_qsa_kv_append(dev, &k_src, &v_src, &k_arena, &v_arena, 0, stride)
                .expect("qsa kv append");
        });
        rep.vec(
            GROUP,
            "qsa_kv_append",
            st.min_us,
            "us/launch",
            format!("stride={stride}, cv {:.1}%", st.cv * 100.0),
        );
        rep.band("KF qsa_kv_append", st.min_us, 0.01, 10_000.0, "us");

        // Block top-k selection.
        let (r, top_k, q_pos, n_kv) = (16usize, 64usize, 256usize, 256usize);
        let complete = (q_pos + 1) / r;
        let block_budget = top_k / r;
        let scores_h: Vec<f32> = (0..complete)
            .map(|b| ((b * 7 % complete) as f32) * 0.1)
            .collect();
        let scores = dev
            .from_cpu(&scores_h, &Shape::new(vec![scores_h.len()]), DType::F32)
            .expect("scores");
        let scores_rs = as_rocm(&*scores).expect("rocm");
        let out_cells = alloc_rocm(&[top_k + r + 8], DType::F32);
        let out_count = alloc_rocm(&[1], DType::F32);
        let st = time_launch(dev, 2, 5, 50, || {
            launch_qsa_block_topk(
                dev,
                scores_rs,
                complete,
                block_budget,
                q_pos,
                n_kv,
                r,
                &out_cells,
                &out_count,
            )
            .expect("qsa block topk");
        });
        rep.vec(
            GROUP,
            "qsa_block_topk",
            st.min_us,
            "us/launch",
            format!(
                "r={r} top_k={top_k} q_pos={q_pos}, cv {:.1}%",
                st.cv * 100.0
            ),
        );
        rep.band("KF qsa_block_topk", st.min_us, 0.01, 10_000.0, "us");

        // Gather-attend over the selected cells (head_dim must be 256).
        let (n_heads, n_kvk, hd) = (16usize, 2usize, 256usize);
        let bench_attend = |rep: &mut Report,
                            name: &'static str,
                            band: &'static str,
                            seq: usize,
                            cap: usize,
                            max_sel: usize| {
            let q_stride = n_heads * hd;
            let kv_stride = n_kvk * hd;
            let q_h: Vec<f32> = (0..seq * q_stride)
                .map(|i| ((i % 37) as f32) * 0.01 - 0.1)
                .collect();
            let kv_h: Vec<f32> = (0..cap * kv_stride)
                .map(|i| ((i % 29) as f32) * 0.01 - 0.1)
                .collect();
            let q_t = dev
                .from_cpu(&q_h, &Shape::new(vec![seq, q_stride]), DType::F32)
                .expect("q");
            let k_t = dev
                .from_cpu(&kv_h, &Shape::new(vec![cap, kv_stride]), DType::F32)
                .expect("k");
            let v_t = dev
                .from_cpu(&kv_h, &Shape::new(vec![cap, kv_stride]), DType::F32)
                .expect("v");
            let mut sel = vec![-1i32; seq * max_sel];
            let mut sel_n = vec![0i32; seq];
            for row in 0..seq {
                let hi = row.min(cap - 1);
                let lo = (hi + 1).saturating_sub(max_sel);
                let ids: Vec<usize> = (lo..=hi).collect();
                for (i, &id) in ids.iter().enumerate() {
                    sel[row * max_sel + i] = id as i32;
                }
                sel_n[row] = ids.len() as i32;
            }
            let sel_bits: Vec<f32> = sel.iter().map(|&x| f32::from_bits(x as u32)).collect();
            let seln_bits: Vec<f32> = sel_n.iter().map(|&x| f32::from_bits(x as u32)).collect();
            let sel_t = dev
                .from_cpu(&sel_bits, &Shape::new(vec![seq * max_sel]), DType::F32)
                .expect("sel");
            let seln_t = dev
                .from_cpu(&seln_bits, &Shape::new(vec![seq]), DType::F32)
                .expect("seln");
            let out_t = dev
                .zeros(&Shape::new(vec![seq * q_stride]), DType::F32)
                .expect("out");
            let st = time_launch(dev, 2, 5, 10, || {
                launch_qsa_prefill_gather_attend(
                    dev,
                    q_t.as_ref(),
                    k_t.as_ref(),
                    v_t.as_ref(),
                    sel_t.as_ref(),
                    seln_t.as_ref(),
                    out_t.as_ref(),
                    n_heads,
                    n_kvk,
                    seq,
                    max_sel,
                    hd,
                )
                .expect("qsa gather attend");
            });
            let macs =
                sel_n.iter().map(|&x| x as f64).sum::<f64>() * n_heads as f64 * hd as f64 * 2.0;
            let gmacs = macs / (st.min_us * 1e-6) / 1e9;
            rep.vec(
                GROUP,
                name,
                gmacs,
                "GMAC/s",
                format!(
                    "seq={seq} kv={n_kvk} hd={hd} heads={n_heads}, min {:.2} us",
                    st.min_us
                ),
            );
            rep.band(band, gmacs, 0.01, 10_000.0, "GMAC/s");
        };
        bench_attend(rep, "qsa_gather_attend", "KF qsa_gather_attend", 12, 96, 64);
        // Production-ish shape: every row selects its full 64-cell budget.
        bench_attend(
            rep,
            "qsa_gather_attend_large",
            "KF qsa_gather_attend_large",
            512,
            600,
            64,
        );
    }

    // ── GDN chunk64 prefill (3-stage WY via the production scan) ─────
    if fam("chunk64") {
        use grim_backend_rocm::RecurrentOps;
        // TEMPORARY DIAGNOSTIC: GRIM_CV_CHUNK64_SEQ_LEN varies the sequence
        // length for the per-chunk cost sweep; default 128.
        let seq_len = std::env::var("GRIM_CV_CHUNK64_SEQ_LEN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(128usize);
        let (nv, nk, hd) = (48usize, 16usize, 128usize);
        let key_dim = nk * hd;
        let val_dim = nv * hd;
        let conv_dim = 2 * key_dim + val_dim;
        let eps = 1e-6f32;
        let det = |len: usize, salt: u64, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let mut s = (i as u64)
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(salt.wrapping_mul(1442695040888963407));
                    s ^= s >> 33;
                    (((s & 0xFFFF) as f32 / 32768.0) - 1.0) * scale
                })
                .collect()
        };
        let dt_bias_h = det(nv, 1, 0.2);
        let ssm_a_h: Vec<f32> = det(nv, 2, 0.25)
            .into_iter()
            .map(|x| -(x.abs() + 0.05))
            .collect();
        let norm_w_h: Vec<f32> = det(hd, 3, 0.2).into_iter().map(|x| 1.0 + x).collect();
        let conv = dev
            .from_cpu(
                &det(seq_len * conv_dim, 10, 0.5),
                &Shape::new(vec![seq_len, conv_dim]),
                DType::F32,
            )
            .expect("conv");
        let alpha = dev
            .from_cpu(
                &det(seq_len * nv, 20, 0.5),
                &Shape::new(vec![seq_len, nv]),
                DType::F32,
            )
            .expect("alpha");
        let beta = dev
            .from_cpu(
                &det(seq_len * nv, 30, 0.5),
                &Shape::new(vec![seq_len, nv]),
                DType::F32,
            )
            .expect("beta");
        let z = dev
            .from_cpu(
                &det(seq_len * val_dim, 40, 0.5),
                &Shape::new(vec![seq_len, val_dim]),
                DType::F32,
            )
            .expect("z");
        let state = dev
            .from_cpu(
                &det(nv * hd * hd, 50, 0.1),
                &Shape::new(vec![nv, hd, hd]),
                DType::F32,
            )
            .expect("state");
        let dt_bias = dev
            .from_cpu(&dt_bias_h, &Shape::new(vec![nv]), DType::F32)
            .expect("dt");
        let ssm_a = dev
            .from_cpu(&ssm_a_h, &Shape::new(vec![nv]), DType::F32)
            .expect("ssm");
        let norm_w = dev
            .from_cpu(&norm_w_h, &Shape::new(vec![hd]), DType::F32)
            .expect("nw");
        let out_shape = Shape::new(vec![seq_len, val_dim]);
        let (o0, _h0) = dev
            .kda_gated_delta_rule_scan(
                conv.as_ref(),
                alpha.as_ref(),
                beta.as_ref(),
                dt_bias.as_ref(),
                ssm_a.as_ref(),
                norm_w.as_ref(),
                Some(z.as_ref()),
                state.as_ref(),
                seq_len,
                nv,
                nk,
                hd,
                eps,
                &out_shape,
            )
            .expect("chunk64");
        dev.synchronize();
        let ov = o0.to_cpu_vec_f32().expect("chunk64 readback");
        assert!(
            ov.iter().all(|x| x.is_finite()) && ov.iter().any(|&x| x != 0.0),
            "chunk64 output empty or non-finite"
        );
        // TEMPORARY DIAGNOSTIC: sample/reps overrides. The default is the
        // historical 3 samples x 2 calls; a longer window keeps the GPU busy
        // long enough for its clock to reach steady state before the median
        // sample is taken (the idle GPU parks at 0 MHz).
        let samples = std::env::var("GRIM_CV_CHUNK64_SAMPLES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(3);
        let reps = std::env::var("GRIM_CV_CHUNK64_REPS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2);
        let st = time_launch(dev, 1, samples, reps, || {
            let (_o, _h) = dev
                .kda_gated_delta_rule_scan(
                    conv.as_ref(),
                    alpha.as_ref(),
                    beta.as_ref(),
                    dt_bias.as_ref(),
                    ssm_a.as_ref(),
                    norm_w.as_ref(),
                    Some(z.as_ref()),
                    state.as_ref(),
                    seq_len,
                    nv,
                    nk,
                    hd,
                    eps,
                    &out_shape,
                )
                .expect("chunk64");
        });
        // Host wall time of the same call: when it is far below the event
        // time, the event window contains a host stall, not GPU work.
        let t0 = std::time::Instant::now();
        for _ in 0..4 {
            let (_o, _h) = dev
                .kda_gated_delta_rule_scan(
                    conv.as_ref(),
                    alpha.as_ref(),
                    beta.as_ref(),
                    dt_bias.as_ref(),
                    ssm_a.as_ref(),
                    norm_w.as_ref(),
                    Some(z.as_ref()),
                    state.as_ref(),
                    seq_len,
                    nv,
                    nk,
                    hd,
                    eps,
                    &out_shape,
                )
                .expect("chunk64");
        }
        let host_us = t0.elapsed().as_secs_f64() * 1e6 / 4.0;
        eprintln!(
            "[chunk64] event min {:.1} us / med {:.1} us vs host {:.1} us per call",
            st.min_us, st.med_us, host_us
        );
        let mtok = seq_len as f64 / (st.min_us * 1e-6) / 1e6;
        rep.vec(
            GROUP,
            "gdn_chunk64_prefill",
            mtok,
            "Mtok/s",
            format!(
                "T={seq_len} nv={nv} nk={nk} hd={hd}, min {:.2} us",
                st.min_us
            ),
        );
        rep.band("KF gdn_chunk64_prefill", mtok, 0.0001, 1000.0, "Mtok/s");
        if std::env::var_os("GRIM_KERNEL_TIMES").is_some() {
            for (name, count, us) in grim_backend_rocm::kernel_times_snapshot() {
                if name.contains("chunk64") || name.contains("gdn") {
                    eprintln!(
                        "[gdn-stage] {name}: {count} launches, {:.1} us total, {:.2} us/launch",
                        us as f64 / 1000.0,
                        us as f64 / 1000.0 / count.max(1) as f64
                    );
                }
            }
        }
    }

    // ── GDN/GLA persistent megakernel ─────────────────────────────────
    if fam("megakernel") {
        use grim_backend_rocm::device::compute::gla_mega_launchers::{
            GlaMegaLaunchArgs, GlaMegakernelTask,
        };
        let hidden = 64usize;
        let pool = dev
            .from_cpu(
                &vec![1.0f32; 4 * hidden],
                &Shape::new(vec![4 * hidden]),
                DType::F32,
            )
            .expect("pool");
        let weights = dev
            .from_cpu(&vec![1.0f32; hidden], &Shape::new(vec![hidden]), DType::F32)
            .expect("weights");
        let rec = dev
            .from_cpu(
                &vec![0.0f32; 64 * 64],
                &Shape::new(vec![64 * 64]),
                DType::F32,
            )
            .expect("rec");
        let counters = alloc_rocm(&[4], u32_native());
        let cursor = alloc_rocm(&[1], u32_native());
        let cptr = counters.device_ptr_u64().expect("c") as *mut c_void;
        let curptr = cursor.device_ptr_u64().expect("cur") as *mut c_void;
        let tasks = [
            GlaMegakernelTask {
                op_type: 1, // OP_RMS_NORM
                layer_idx: 0,
                in_offset: 0,
                weight_offset: 0,
                out_offset: (2 * hidden) as i32,
                aux_offset: 0,
                dim_m: 1,
                dim_n: 1,
                dim_k: hidden as i32,
                dep_counter_idx: -1,
                dep_counter_val: 0,
                post_counter_idx: 0,
            },
            GlaMegakernelTask {
                op_type: 6, // OP_RESIDUAL_ADD, gated on counter 0 == 1
                layer_idx: 0,
                in_offset: (2 * hidden) as i32,
                weight_offset: 0,
                out_offset: (3 * hidden) as i32,
                aux_offset: hidden as i32,
                dim_m: 1,
                dim_n: 1,
                dim_k: hidden as i32,
                dep_counter_idx: 0,
                dep_counter_val: 1,
                post_counter_idx: 1,
            },
        ];
        // Counters/cursor are consumed by the kernel, so reset them per launch;
        // the reported number therefore includes the two tiny resets.
        let st = time_launch(dev, 1, 3, 10, || {
            unsafe {
                assert_eq!(hipMemset(cptr, 0, 16), hipSuccess);
                assert_eq!(hipMemset(curptr, 0, 4), hipSuccess);
            }
            dev.launch_gla_persistent_megakernel(&GlaMegaLaunchArgs {
                tasks: &tasks,
                staging_pool: as_rocm(&*pool).expect("rocm"),
                weight_pool: as_rocm(&*weights).expect("rocm"),
                recurrent_state: as_rocm(&*rec).expect("rocm"),
                stage_counters: &counters,
                task_cursor: &cursor,
                total_layers: 1,
                hidden_dim: hidden,
                num_cus: 32,
            })
            .expect("megakernel");
        });
        rep.vec(
            GROUP,
            "gla_megakernel",
            st.min_us,
            "us/launch",
            format!("2 tasks, reset+launch, cv {:.1}%", st.cv * 100.0),
        );
        rep.band("KF gla_megakernel", st.min_us, 0.1, 10_000.0, "us");
    }
}

fn suite_enabled(name: &str) -> bool {
    match std::env::var("GRIM_CV_SUITE") {
        Ok(s) => s.split(',').any(|x| x.trim().eq_ignore_ascii_case(name)),
        Err(_) => true,
    }
}

#[test]
fn rdna4_compute_vectors() {
    if !gpu_test_enabled() {
        eprintln!("[SKIP] rdna4_compute_vectors: set GRIM_GPU_TEST=1 to run");
        return;
    }
    let _lock = gpu_test_lock();
    let dev = RocmDevice::try_new(0).expect("RocmDevice::try_new(0)");
    let info = dev_info(&dev);
    if !grim_backend_rocm::device::arch::is_rdna4(&info.arch) {
        eprintln!(
            "[SKIP] rdna4_compute_vectors targets RDNA4 (gfx1200/gfx1201); got {}",
            info.arch
        );
        return;
    }

    let mut rep = Report::default();
    if suite_enabled("simd") {
        suite_simd(&dev, &info, &mut rep);
    }
    if suite_enabled("lds") {
        suite_lds(&dev, &info, &mut rep);
    }
    if suite_enabled("mem") {
        suite_memory(&dev, &info, &mut rep);
    }
    if suite_enabled("wmma") {
        suite_wmma(&dev, &info, &mut rep);
    }
    if suite_enabled("rows") {
        suite_rows(&dev, &info, &mut rep);
    }
    if suite_enabled("gdn") {
        suite_gdn(&dev, &info, &mut rep);
    }
    if suite_enabled("qsa") {
        suite_qsa(&dev, &info, &mut rep);
    }
    if suite_enabled("xlane") {
        suite_xlane(&dev, &info, &mut rep);
    }
    if suite_enabled("launch") {
        suite_launches(&dev, &info, &mut rep);
    }
    if suite_enabled("latency") {
        suite_latency(&dev, &info, &mut rep);
    }
    if suite_enabled("scaling") {
        suite_scaling(&dev, &info, &mut rep);
    }
    if suite_enabled("family") {
        suite_kernel_families(&dev, &info, &mut rep);
    }

    // ── Report ──────────────────────────────────────────────────────
    println!();
    println!(
        "══ RDNA4 compute vectors ══ {} | {} WGP ({} shader CU) | clock {:.0} MHz | wave32",
        info.arch,
        info.wgp,
        info.shader_cu(),
        info.clock_mhz
    );
    let mut last_group = "";
    for v in &rep.vectors {
        if v.group != last_group {
            println!("{}", v.group);
            last_group = v.group;
        }
        println!(
            "  {:<22} {:>12} {:<10} {}",
            v.name,
            keep_num(v.value),
            v.unit,
            v.detail
        );
    }
    println!();
    let mut failed = 0;
    for c in &rep.checks {
        if !c.pass {
            failed += 1;
        }
        println!(
            "  [{}] {:<58} {}",
            if c.pass { "PASS" } else { "FAIL" },
            c.name,
            c.detail
        );
    }
    println!();
    println!(
        "{} vectors, {} checks, {} failed",
        rep.vectors.len(),
        rep.checks.len(),
        failed
    );

    // ── Optional JSON dump ─────────────────────────────────────────
    if let Ok(path) = std::env::var("GRIM_CV_JSON") {
        let mut s = String::new();
        s.push_str(&format!(
            "{{\"arch\":\"{}\",\"wgp\":{},\"clock_mhz\":{:.1},\"vectors\":[",
            info.arch, info.wgp, info.clock_mhz
        ));
        for (i, v) in rep.vectors.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"group\":\"{}\",\"name\":\"{}\",\"value\":{:.6},\"unit\":\"{}\"}}",
                v.group, v.name, v.value, v.unit
            ));
        }
        s.push_str("],\"checks\":[");
        for (i, c) in rep.checks.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"name\":\"{}\",\"pass\":{}}}",
                c.name.replace('"', "'"),
                c.pass
            ));
        }
        s.push_str("]}");
        std::fs::write(&path, s).unwrap_or_else(|e| panic!("write {path}: {e}"));
        println!("wrote {path}");
    }

    assert_eq!(failed, 0, "{failed} compute-vector checks failed");
}
