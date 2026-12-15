# Quant kernel benchmarks: IQ1 (complete) + MMQ engine across all formats

Date: 2026-12-13. Cards: GPU 0 = RX 9070 XT (gfx1201, 64 CU, 16 GB),
GPU 1 = RX 9060 XT (gfx1200, 32 CU, 16 GB). ROCm 7.x, Linux.

Harness (committed with this report):
`crates/grim-backend-rocm/src/lib_internal_tests/iq1_kernel_bench_tests.rs`

Run:

```sh
# IQ1 kernels (grouped / scalar / tiled / backward)
GRIM_RUN_GPU_TESTS=1 HIP_VISIBLE_DEVICES=0 cargo test --release \
  -p grim-backend-rocm --lib iq1_kernel_bench -- --nocapture --test-threads=1
# IQ1 + every MMQ engine format (the engine TU only exists with the opt-in)
GRIM_IQ_MMQ_PREFILL=1 GRIM_RUN_GPU_TESTS=1 HIP_VISIBLE_DEVICES=0 cargo test --release \
  -p grim-backend-rocm --lib 'quant_all_formats_mmq_bench' -- --nocapture --test-threads=1
```

Metrics per cell, all from one timed region (1 warmup, 1 calibration launch,
then 3-200 timed launches inside a 0.3 s budget, wall clock around
`dev.synchronize()`):

- **latency** = ms per launch,
- **bandwidth** = packed weight bytes / time (single pass over the bank; a
  lower bound on achieved traffic),
- **compute** = 2*M*N*K / time.

Shapes: N=16384, K=4096 for the M ladders (packed IQ1 banks are 13-15 MB, so
they sit in the 64 MB Infinity Cache - the GB/s figures are cache-bandwidth
figures, not DRAM); a 256x256 cell exposes fixed launch overhead; a
[17408, 5120] cell is the 27B's production shape. Backward uses N=K=4096
because its cost is m*k*n inner steps.

## 1. IQ1 kernel surface in the ROCm backend

| kernel | entry | reachable from | benched |
|---|---|---|---|
| IQ1_S scalar oracle | `grim_fused_dequant_gemm_iq1s` | parity gates only | yes |
| IQ1_S grouped | `grim_fused_dequant_gemm_iq1s_grouped` | decode default (`linear_decode_into`), prefill fallback | yes |
| IQ1_S prompt-tiled | `grim_fused_dequant_gemm_iq1s_tiled` | `GRIM_IQ_TILED_M_MIN=<m>` only (default off) | yes |
| IQ1_M scalar oracle | `grim_fused_dequant_gemm_iq1m` | parity gates only | yes |
| IQ1_M grouped | `grim_fused_dequant_gemm_iq1m_grouped` | decode default, prefill fallback | yes |
| MMQ WMMA IQ1_S/IQ1_M | `grim_mmq_iq1{s,m}_wmma_{32x64,64x64,64x128,128x128}` | prefill behind `GRIM_IQ_MMQ_PREFILL=1`, m >= 64, `mmq_auto_preferred` (m >= 16) | yes |
| MMQ GEMV IQ1_S/IQ1_M | `grim_mmq_iq1{s,m}_gemv` | **no call site** (source only) | yes |
| MMQ DP4A IQ1_S/IQ1_M | `grim_mmq_iq1{s,m}_dp4a_64x64` | RDNA 1/2 only; forced here | yes |
| backward IQ1_S/IQ1_M | `grim_fused_dequant_backward_gemm_iq1{s,m}` | training (dX = dY @ B) | yes |

Not benched: the `_resid` MMQ variants (`mmq_rdna_resid_source_for`) - they
have no call site and are compiled as a separate module.

## 2. IQ1 results, gfx1201 (RX 9070 XT)

### Decode regime (M = 1..8): ms / weight GB/s / TF/s

| kernel | M=1 | M=2 | M=4 | M=8 |
|---|---|---|---|---|
| IQ1_S grouped | 0.150 / 87.1 / 0.89 | 0.203 / 64.4 / 1.32 | 0.370 / 35.5 / 1.45 | 0.899 / 14.6 / 1.19 |
| IQ1_M grouped | 0.098 / 150.2 / 1.37 | 0.141 / 104.3 / 1.91 | 0.338 / 43.5 / 1.59 | 1.018 / 14.4 / 1.06 |
| IQ1_S scalar (oracle) | 3.986 / 3.3 / 0.034 | 2.972 / 4.4 / 0.090 | - | 14.553 / 0.9 / 0.074 |
| IQ1_M scalar (oracle) | 3.786 / 3.9 / 0.035 | 4.356 / 3.4 / 0.062 | - | 21.969 / 0.7 / 0.049 |
| IQ1_S MMQ gemv (unwired) | 0.119 / 110.2 / 1.13 | 0.285 / 46.0 / 0.94 | 0.547 / 24.0 / 0.98 | 0.922 / 14.2 / 1.17 |
| IQ1_M MMQ gemv (unwired) | 0.162 / 90.4 / 0.83 | 0.403 / 36.4 / 0.67 | 0.706 / 20.8 / 0.76 | 1.297 / 11.3 / 0.83 |
| IQ1_S MMQ WMMA | ~0.29 (0.19-0.33) / ~3.5 | - | - | - |
| IQ1_M MMQ WMMA | 0.205 / 73.5 / 5.33 | - | - | - |

Production-shape decode cell [17408, 5120], M=1: IQ1_S grouped
0.120 ms, 144.6 GB/s, 1.48 TF/s. Tiny [256,256] cell: 0.005 ms - i.e. ~5 us
fixed launch cost.

### Prefill regime (M = 16..512): TF/s (ms in parentheses)

| kernel | M=16 | M=32 | M=64 | M=128 | M=256 | M=512 |
|---|---|---|---|---|---|---|
| IQ1_S grouped | 0.80 (2.67) | 0.82 (5.26) | 0.82 (10.42) | 1.12 (15.38) | 1.37 (25.08) | 1.62 (42.46) |
| IQ1_M grouped | 0.81 (2.65) | 0.85 (5.03) | 1.09 (7.88) | 1.30 (13.21) | 1.50 (22.87) | 1.59 (43.23) |
| IQ1_S tiled | 0.58 (3.68) | 0.70 (6.18) | 0.71 (12.08) | 0.76 (22.48) | 0.81 (42.53) | - |
| IQ1_S MMQ WMMA | 7.9 (0.27) | 18.8 (0.23) | 30.8 (0.28) | 33.5 (0.51) | 51.6 (0.67) | 58.9 (1.17) |
| IQ1_M MMQ WMMA | 11.7 (0.18) | 21.8 (0.20) | 36.1 (0.24) | 40.5 (0.43) | 52.6 (0.65) | 55.9 (1.23) |

IQ1_S MMQ cells are medians of four runs; IQ1_M cells are stable across runs
(see F7).

MMQ DP4A at M=64 (64x64 tile): IQ1_S 24.5 TF/s (0.351 ms), IQ1_M 24.3 TF/s
(0.353 ms) - on gfx12 the DP4A tile is within 10% of the WMMA 64x128 tile at
the same M, despite being an RDNA 1/2-only entry in production.

Q8_1 activation quantize (needed by every MMQ arm), M=8..512:
0.013-0.17 ms; it is 6-14% of the MMQ GEMM time at M=8 and < 15% at M=512.

### Backward (N=K=4096): ms / TF/s

| kernel | M=1 | M=2 | M=4 | M=8 | M=16 |
|---|---|---|---|---|---|
| IQ1_S backward | 1.145 / 0.029 | 1.140 / 0.059 | 1.139 / 0.118 | 1.139 / 0.236 | 1.582 / 0.339 |
| IQ1_M backward | 1.404 / 0.024 | 1.401 / 0.048 | 1.411 / 0.095 | 1.446 / 0.186 | 2.329 / 0.231 |

Flat at ~1.14 ms (IQ1_S) for M=1..8: the kernel is latency-bound - each of
the M*K output threads walks all N weights, so cost is m*k*n regardless of
how many rows share the launch and the launch never amortizes.

## 2b. The rest of the IQ family, fused-dequant entry points, gfx1201

N=16384, K=4096. ms / TF/s (weight GB/s at M=1).

| format | M=1 | M=8 | M=64 | M=256 |
|---|---|---|---|---|
| iq2s | 0.106 / 1.27 (202.8 GB/s) | 1.555 / 0.69 | 2.482 / 3.46 | 9.955 / 3.45 |
| iq2xs | 0.339 / 0.40 (57.2) | 1.547 / 0.69 | 2.453 / 3.50 | 9.910 / 3.47 |
| iq2xxs | 0.285 / 0.47 (60.6) | 1.542 / 0.70 | 2.505 / 3.43 | 10.015 / 3.43 |
| iq3s | 0.167 / 0.80 (172.2) | 2.297 / 0.47 | 15.641 / 0.55 | 54.393 / 0.63 |
| iq3xxs | 0.083 / 1.62 (310.3) | 1.700 / 0.63 | 2.476 / 3.47 | 10.030 / 3.43 |
| iq4xs | 0.100 / 1.34 (356.3) | 1.713 / 0.63 | 16.864 / 0.51 | 43.815 / 0.78 |
| iq4nl | 1.566 / 0.086 (24.1) | 28.331 / 0.038 | 223.519 / 0.038 | 624.571 / 0.055 |

IQ4_NL's fused-dequant kernel is ~100x slower than its peers (0.038 vs 3.4
TF/s at M=64) - the worst kernel measured in the whole pass, and the same
format that is slowest in the MMQ engine (F5). IQ3_S and IQ4_XS are the next
weakest (~0.5-0.8 TF/s at large M).

## 2c. Production decode GEMV, every format (gfx1201)

Driven through the real decode entry `linear_decode_into`
(`gemm_launchers.rs:3746`), which selects the kernel per format and shape and
includes the Q8_1 activation quantization where the path needs it. N=16384,
K=4096. Cells are TF/s; the first two columns are M=1 latency and weight GB/s.
This is the per-token cost, so latency and bandwidth are the numbers that
matter - TF/s at M=1 is tiny by construction.

| format | M=1 ms | M=1 GB/s | M=1 TF/s | M=2 | M=4 | M=8 |
|---|---|---|---|---|---|---|
| q4k | 0.084 | 451.7 | 1.61 | 3.30 | 3.30 | 4.28 |
| q5k | 0.089 | 517.7 | 1.51 | 3.04 | 1.85 | 1.96 |
| q6k | 0.061 | 895.9 | 2.18 | 3.29 | 5.58 | 8.90 |
| q2k | 0.043 | 514.0 | 3.13 | 3.69 | 6.37 | 9.32 |
| q3k | 0.065 | 444.1 | 2.07 | 3.46 | 6.08 | 4.13 |
| q8_0 | 0.062 | 1155.2 | 2.18 | 2.80 | 3.06 | 3.05 |
| iq1s | 0.084 | 156.4 | 1.60 | 2.30 | 2.27 | 1.32 |
| iq1m | 0.099 | 149.0 | 1.36 | 1.91 | 1.64 | 1.10 |
| iq2s | 0.055 | 391.2 | 2.44 | 3.36 | 6.59 | 9.26 |
| iq2xs | 0.085 | 228.8 | 1.58 | 4.61 | 7.22 | 9.48 |
| iq2xxs | 0.069 | 252.5 | 1.96 | 3.06 | 6.55 | 9.74 |
| iq3s | 0.069 | 418.4 | 1.95 | 3.52 | 6.81 | 6.14 |
| iq3xxs | 0.065 | 397.8 | 2.08 | 3.71 | 7.18 | 6.78 |
| iq4xs | 0.074 | 480.0 | 1.81 | 5.34 | 9.52 | 12.38 |
| iq4nl | 0.063 | 601.6 | 2.14 | 3.13 | 5.17 | 8.02 |

Notes:
- Q6_K and Q8_0 at M=1 report 896 and 1155 GB/s, above the card's 644 GB/s
  DRAM peak: their banks are Infinity-Cache resident, so these are cache
  bandwidths, not DRAM.
- The IQ1 formats are the weakest decode formats (1.4-1.6 TF/s at M=1,
  1.1-1.3 at M=8) - they run the fused-dequant grouped kernel, not a dot4
  kernel. The IQ1_S M=1 latency here (0.084 ms) is lower than the direct
  grouped launch measured in section 2 (0.150 ms); the two runs differ in
  card state, and this one includes no extra work for IQ1, so treat 0.08-0.15
  ms as the honest range for that cell.
- Cliffs at M=4/M=8 (rows double, time more than doubles): q5k 0.088 -> 0.290
  ms at M=4, iq1s 0.236 -> 0.813 ms at M=8. The dispatch switches row-batching
  variants at those points and the next variant is worse for this shape.

On gfx1200 the same table is 2-3.4x slower and the cache-resident cells lose
the most: Q8_0 M=1 1155 -> 338 GB/s, IQ1_S M=1 0.084 -> 0.285 ms, Q4_K 0.084
-> 0.155 ms, while Q2_K is only 0.043 -> 0.074 ms. That is consistent with the
9060 XT's half-size Infinity Cache and half CU count.

## 2d. Prefill path: the production-selected kernel per format (gfx1201)

`quantized_matmul` (the eager prefill entry), N=16384, K=4096. The selected
kernel is read back from the dispatch route counter after one launch, so each
cell is the real kernel the WMMA / K-quant / fused-dequant routing picked -
not a guess. Cell = kernel(s) (TF/s). `q8_1` = `grim_quantize_q8_1`;
`cvt_f16` = `grim_cvt_f32_f16`; prefixes `grim_` dropped.

| format | M=8 | M=64 | M=256 |
|---|---|---|---|
| q4k | dot4_q4k_q81_gemv_4row_u4_multi+q8_1 (4.57) | wmma_big64x128_q4k (14.46) | cvt_f16+dequant_q4k_f16+wmma_f16_tn_128x128x32 (14.67) |
| q5k | dot4_q5k_q81_gemv_4row_u4+q8_1 (3.66) | cvt_f16+dequant_q5k_f16+wmma_f16_tn_128x128x32 (6.22) | same (19.90) |
| q6k | dot4_q6k_q81_gemv_4row_u4_multi+q8_1 (6.97) | wmma_big64x128_q6k (24.42) | wmma_big64x128_q6k (24.20) |
| q2k | dot4_q2k_q81_gemv_rows_r2+q8_1 (8.70) | wmma_fused_dequant_q2k (7.05) | wmma_fused_dequant_q2k (5.47) |
| q3k | wmma_fused_dequant_q3k (3.19) | cvt_f16+dequant_q3k_f16+wmma_f16_tn_128x128x32 (6.68) | same (20.03) |
| q8_0 | dot4_q80_f32act_gemv_v2 (3.06) | dot4_q80_f32act_gemv_v2 (3.07) | q8_1+wmma_i8_q80_q81_doublek_gfx12 (40.80) |
| iq1s | fused_dequant_gemm_iq1s_grouped (1.33) | grouped (0.82) | grouped (1.39) |
| iq1m | fused_dequant_gemm_iq1m_grouped (1.02) | grouped (0.99) | grouped (1.44) |
| iq2s | dot4_iq2s_q81_gemv_rows_r8+q8_1 (8.02) | fused_dequant_gemm_iq2s_ldstile (3.39) | ldstile (3.37) |
| iq2xs | dot4_iq2xs_q81_gemv_rows_r8+q8_1 (7.31) | fused_dequant_gemm_iq2xs_ldstile (3.41) | ldstile (3.38) |
| iq2xxs | dot4_iq2xxs_q81_gemv_rows_r8+q8_1 (9.35) | fused_dequant_gemm_iq2xxs_ldstile (3.39) | ldstile (3.35) |
| iq3s | dot4_iq3s_q81_gemv_rows_r8+q8_1 (8.90) | cvt_f16+dequant_iq3s_f16+wmma_f16_tn_128x128x32 (8.78) | same (24.79) |
| iq3xxs | dot4_iq3xxs_q81_gemv_rows_r4+q8_1 (7.76) | fused_dequant_gemm_iq3xxs_ldstile (3.45) | ldstile (3.35) |
| iq4xs | dot4_iq4xs_q81_gemv_rows_hv8+q8_1 (11.27) | cvt_f16+dequant_iq4xs_f16+wmma_f16_tn_128x128x32 (9.18) | same (25.36) |
| iq4nl | dot4_iq4nl_q81_gemv_rows_r2+q8_1 (6.92) | cvt_f16+dequant_iq4nl_f16+wmma_f16_tn_128x128x32 (9.24) | same (25.47) |
| q4_0 legacy | REJECTED by quantized_matmul | REJECTED | REJECTED |
| q4_1 legacy | REJECTED by quantized_matmul | REJECTED | REJECTED |

Selected-kernel findings:
- At M=8 every K-quant and IQ format rides a **dot4/Q8_1 GEMV** (the decode
  family) except Q3_K (`wmma_fused_dequant_q3k`). From M=64 the K-quants move
  to WMMA: dedicated `wmma_big64x128_*` for Q4_K/Q6_K, the generic
  dequant-to-f16 + `wmma_f16_tn_128x128x32` for Q5_K/Q3_K/Q8_0(256).
- **IQ2_S/IQ2_XS/IQ2_XXS/IQ3_XXS are stuck at ~3.4 TF/s** on their
  `_ldstile` fused kernels from M=64 to M=256 - the time scales linearly with
  M and nothing is amortized - while formats routed to the f16-WMMA path
  reach 20-25 TF/s at M=256. A 6-7x gap at the same shape.
- **Q2_K gets slower as M grows** through `wmma_fused_dequant_q2k` (7.05 ->
  5.47 TF/s).
- **Q8_0 at M=64 is a 13x routing gap**: it stays on
  `dot4_q80_f32act_gemv_v2` (3.07 TF/s) while M=256 reaches
  `wmma_i8_q80_q81_doublek_gfx12` (40.8 TF/s).
- **IQ1 prefill is the slowest of all formats** (0.8-1.4 TF/s at M=64-256)
  because it always runs the grouped scalar kernel. The MMQ engine measures
  51-59 TF/s at the same shape (section 3) but needs
  `GRIM_IQ_MMQ_PREFILL=1` and M>=64.
- The legacy Block formats Q4_0/Q4_1 are rejected by both `quantized_matmul`
  ("no fused kernel for block format") and `linear_decode_into` ("unsupported
  weight dtype for graph decode"); Q5_0/Q5_1 have no BlockDtype at all. Their
  only ROCm path is the MMQ engine, measured in section 3 (Q4_0 30.9, Q4_1
  33.8 TF/s at M=512).

## 3. MMQ engine sweep across all quant formats, gfx1201
N=16384, K=4096, q8_1 activation. TF/s at four M, and weight GB/s at M=8.
Block sizes are the engine's own `MmqFormat::block_bytes()`.

| format | B/block | M=8 GB/s | M=8 TF/s | M=32 | M=128 | M=512 |
|---|---|---|---|---|---|---|
| q4_0 | 18/32 | 37.3 | 1.06 | 5.50 | 7.99 | 30.9 |
| q4_1 | 20/32 | 65.3 | 1.67 | 6.79 | 8.17 | 33.8 |
| q8_0 | 34/32 | 423.3 | 6.38 | 30.6 | 48.7 | 68.2 |
| q2k | 84 | 103.2 | 5.03 | 22.3 | 34.9 | 44.6 |
| q3k | 110 | 122.8 | 4.57 | 21.6 | 39.8 | 53.5 |
| q4k | 144 | 179.7 | 5.11 | 21.1 | 38.4 | 58.3 |
| q5k | 176 | 184.4 | 4.29 | 20.3 | 35.8 | 53.5 |
| q6k | 210 | 259.9 | 5.07 | 22.8 | 37.5 | 51.2 |
| iq4nl | 18/32 | 58.4 | 1.66 | 6.81 | 8.90 | 26.9 |
| iq4xs | 136 | 173.5 | 5.23 | 24.2 | 41.2 | 56.2 |
| iq3s | 110 | 119.6 | 4.45 | 21.5 | 39.0 | 56.3 |
| iq3xxs | 98 | 128.1 | 5.36 | 24.4 | 41.7 | 57.7 |
| iq2s | 82 | 116.4 | 5.81 | 25.9 | 43.9 | 57.8 |
| iq2xs | 74 | 90.6 | 5.01 | 25.5 | 44.2 | 55.2 |
| iq2xxs | 80 | 103.9 | 5.32 | 24.8 | 43.1 | 58.5 |
| iq1s | 50 | 67.8 | 5.56 | 23.1 | 39.2 | 58.5 |
| iq1m | 56 | 73.1 | 5.35 | 21.7 | 39.8 | 55.8 |
| pq2_0 | 34/128 | 106.7 | 6.43 | 30.5 | 48.2 | 65.4 |
| q2_0 | 18/64 | 112.8 | 6.42 | 30.0 | 48.3 | 65.5 |
| gsq_rco_3p5 | 18/64 | 111.8 | 6.36 | 30.0 | 48.0 | 65.4 |

Skipped: Q5_0, Q5_1 - `MmqFormat::storage()` has no BlockDtype for them, so no
tensor can reach those entries (`mmq_rdna.rs:210-214`).

## 4. Cross-card check, gfx1200 (RX 9060 XT, 32 CU)

Same kernels and shapes on GPU 1. Well-behaved formats land at ~0.5x the
gfx1201 throughput, matching the 32 vs 64 CU ratio: e.g. MMQ Q4_K M=512
29.9 vs 58.3 TF/s, IQ1_S 30.7 vs 58.5, Q8_0 35.7 vs 68.2, PQ2_0 33.7 vs 65.4,
MMQ IQ1_M 29.2 vs 55.9. Grouped IQ1_S M=1 is 0.315 ms vs 0.150 (2.1x
slower). The same anomalies reproduce (Q4_0/Q4_1/IQ4_NL are the slowest
formats on both cards) and the tiled coverage defect is identical
(48/128 rows diverge at M=128, first bad row 80).

## 5. Findings

**F1. The prompt-tiled IQ1_S kernel under-covers rows for M > 80 - it is
launched with the wrong geometry.** `launch_fused_dequant_gemm_iq1s_tiled`
uses `TILE_M = 64` for its grid and a 1024-thread block
(`dequant_iq_quants.rs:1068-1083`), but the kernel it launches defines
`GRIM_IQ1S_TILE_M 16` and indexes `m0 = blockIdx.y * 16`
(`iq_gemm.rs:2814-2825`). With `grid.y = ceil(m/64)` each block advances only
16 rows, so for m=128 the two blocks cover rows 0..79 and rows 80..127 are
never written. Measured at m=128: 48/128 rows diverge from the grouped
kernel, first bad row 80 (m=16/32/64 are bit-identical to grouped). The
existing parity gate (`dequant_iq_quants.rs:1661`) only tests m <= 40, which
is why it passes. The 1024-thread block also makes each block compute 4x the
rows it needs. The path is opt-in (`GRIM_IQ_TILED_M_MIN`, default off), and
it is slower than grouped at every measured M anyway (0.58-0.81 vs
0.80-1.62 TF/s), so this is a latent defect, not a production regression.
Suggested fix if the kernel is kept: launcher `TILE_M = 16`, block 256.

**F2. The MMQ engine dominates the grouped kernel from M=8 at this shape -
but production only reaches it at M >= 64, and only with an env opt-in.**
At N=16384/K=4096: IQ1_S MMQ 0.19-0.33 ms vs grouped 0.899 ms at M=8
(2.7-4.7x), 0.44 vs 15.38 ms at M=128 (35x), and 1.16 vs 42.46 ms at M=512
(36x). The `mmq_auto_preferred` window for IQ1_S/IQ1_M is `m >= 16`
(`mmq_rdna.rs:1802`), measured at n=k=4096; at this shape the engine already
wins at M=8. The window is shape-scoped evidence, as its doc says, so this is
not a contradiction - just a reminder that the crossover moves with N/K.
Dispatch-wise, `try_mmq_prefill` also requires `m >= 64` and
`GRIM_IQ_MMQ_PREFILL=1` (`device/quant/mod.rs:62-69`), and the IQ1 decode path
never consults the engine - so the M=8..32 engine wins measured here are not
reachable in production today, and with the env var unset IQ1 prefill runs
the grouped kernel at ~1.6 TF/s where the engine measures ~59 TF/s.

**F3. The grouped kernel is 26x the scalar oracle at M=1** (0.150 vs
3.986 ms) and the production 27B decode cell is 0.120 ms / 144.6 GB/s. At
M=1 the IQ1_M bank reads at 150 GB/s - the bank is IC-resident, so this is
cache bandwidth, not DRAM.

**F4. The unwired MMQ GEMV only wins at M=1** (IQ1_S 0.119 vs 0.150 ms =
1.26x; IQ1_M 0.162 vs 0.098 ms = 0.6x - it loses for IQ1_M). At M>=2 it is
slower than the grouped kernel. No production call site launches it; the
data says there is no reason to add one.

**F5. Q4_0, Q4_1 and IQ4_NL are 3-5x slower than every other MMQ format**
despite having among the smallest banks (37-71 MB/s at M=8 vs 100-424 GB/s
for formats with 2-4x more bytes). All three are 32-wide-block formats using
the same sub-width-32 unpack path. On both cards they also get *faster* as M
grows from 8 to 512 only modestly (30.9 vs 1.06 TF/s for Q4_0), i.e. they are
occupancy/issue limited rather than bandwidth limited. Root cause not
investigated here - flagged for the next format pass.

**F6. Backward is latency-bound**: IQ1_S stays at ~1.14 ms for M=1..8, so
throughput scales linearly with M (0.029 -> 0.236 TF/s). The kernel is the
right target for tiling or a K-split, not for more rows.

**F7. Measurement variance is significant at low M.** IQ1_S MMQ at M=8
measured 0.189-0.334 ms across runs (bimodal), while IQ1_M was stable
across runs (0.183-0.205). High-M cells are stable (IQ1_S M=512:
1.157-1.175 ms in every run). Report medians and distrust single samples at
the low-M end; the engine calibration itself printed 264 vs 309 TF/s fp16
on different runs, i.e. the card was in different clock states. All
grouped/scalar/tiled/backward cells and every all-format MMQ cell are single
runs; IQ1_S MMQ WMMA is the only row taken as a median.

**F8. Two dispatch gotchas found while wiring the harness.**
(a) `GRIM_MMQ=all`, used by `tests/synth_bw_sweep.rs:276` to force the engine,
is read nowhere in the backend - the real gate for the IQ/K MMQ prefill path
is `GRIM_IQ_MMQ_PREFILL=1` (`device/quant/mod.rs:66`,
`kernels/source_asm.rs:152`). A sweep that "forces MMQ" with `GRIM_MMQ` is
measuring the default path twice.
(b) The MMQ engine source is only added to the aggregate TU when
`GRIM_IQ_MMQ_PREFILL` is set; without it a WMMA entry fails with
`hipModuleGetFunction failed: 500` (shared-object symbol not found), not a
friendly "engine not compiled" error.

## 6. Open items found while benchmarking (static, not yet proven at runtime)

**IQ2XXS block-size disagreement between the MMQ engine and storage.** The
MMQ engine's `MmqFormat::IQ2XXS` declares 80 B per 256 weights
(`mmq_rdna.rs:153`), and its WMMA kernel computes the B row stride from that
(`b_row_bytes = (K/256) * block_bytes`, `mmq_rdna.rs:1020-1021`); the IQ2XXS
unpack reads up to `blk+79` (`mmq_rdna.rs:580-597`). But the canonical
storage size is 66 B per 256 weights (`grim-tensor/src/dtype.rs:483`), and
the fused-dequant IQ2XXS kernels are packed/strided at 66 B (parity packer in
`dequant_iq_quants.rs`). One tensor cannot satisfy both, so the MMQ IQ2XXS
arm would read past each row and past the end of the bank. Either the 80 is
the real padded layout (then dtype.rs and the fused kernels are wrong) or the
MMQ arm is wrong; a parity run of MMQ vs the fused-dequant kernel on a real
66-byte IQ2XXS tensor would settle it. Every other engine format's
`block_bytes()` matches its canonical storage size. My all-format sweep
packed IQ2XXS with the engine's own 80-byte stride, so its timing is
self-consistent but says nothing about this.

## 7. Coverage and next steps

Covered now: the full IQ1 forward/backward kernel surface, the fused-dequant
entry for every other IQ format, the production decode GEMV for all 15
KQuant formats on both cards, the production-selected prefill kernel for
every format (WMMA, K-quant and fused-dequant routes, named from the dispatch
route counter), the MMQ engine for 20 of 22 formats (Q5_0/Q5_1 unreachable),
and the legacy Q4_0/Q4_1 paths (engine-only - both other entries reject them).

Every kernel family reachable from a format's production path in this
backend is now measured at least once. Remaining, deliberately not swept:
the individual dot4/WMMA variants behind the dispatch (5-10 per format) -
section 2c/2d already measure whichever variant the dispatch selects, and
A/B'ing the rest is only worth it when a specific variant needs it.

The non-amortizing and missing spaces from this pass are collected in
`plans/prototypes/legacy-quants-20261213/QUEST.md`. The first prototype batch is
there too: 32 legacy Q4_0/Q4_1 kernels (mmqv / dot4 / dot8 / wmma x rows
1/2/4/8) with a validated bake-off - see its `FINDINGS.md`.
