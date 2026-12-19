# Kernel bandwidth and compute matrix, gfx1201 (2026-12-19)

Bandwidth at **M=1** (decode GEMV) and compute at **M=512** (prefill GEMM) for every
quant format family with a public ROCm launcher, plus the non-quant reference points
and the raw primitive ceilings.

## Provenance

- Repo: shared working tree at `/drive/bigfast/grim`, `HEAD = 4c85030a4`
  ("docs(bench): kernel occupancy inventory for the ROCm backend"). The tree was
  being edited concurrently by other sessions while this ran (uncommitted changes
  were present before and after), so the exact dirty state is not pinned; the only
  file this measurement added is the harness
  `crates/grim-backend-rocm/tests/kernel_bw_compute_matrix.rs`.
- GPU: RX 9070 XT (gfx1201, 64 shader CU / 32 WGP), device ordinal 0,
  `HIP_VISIBLE_DEVICES` unset. Every GPU run checked `rocm-smi --showuse`
  GPU[0] = 0% and `rocm-smi --showpids` = no KFD PIDs first, and all runs were
  serialized with `flock /tmp/grim-gpu.lock`.
- Build: `--release` (opt-level 3, thin LTO), Rust stable.
- Date: 2026-12-19.

## Method

- Weights are the checkpoint's own bytes: grim-quant's llama.cpp-faithful encoders
  packed on the CPU, uploaded as `DType { arith: F32, storage: KQuant(scheme) }`.
  `N = K = 4096` unless noted. One pack per format, shared by both M.
- **M=1** goes through the production decode entry `dev.linear_decode_into`
  (includes the Q8_1 activation-prequant launch exactly as inference pays it).
  **M=512** goes through the production prefill entry `dev.quantized_matmul`
  (default environment; the opt-in MMQ engine pass is Table 4).
- One cell = **5 HIP-event samples**, each sample = 20 launches (M=1) or 3 launches
  (M=512). Reported: median, best (from the fastest sample), spread = max/min.
  Absolute numbers swing ~2x with DVFS, so the spread is part of the measurement.
  The best statistic was the most stable across processes (the f16 WMMA reference
  read 19.76-19.80 TFLOP/s on its best sample in every run while its median ranged
  7.97-17.10), so both are reported.
- **Correctness sanity per cell:** the output must be finite and non-zero. For M=1
  the caller-owned output is poisoned with `0xFF` first, so a kernel that did not
  run leaves the sentinel and fails; every measured M=1 cell passed. For M=512 the
  output allocation is owned by the backend call, so only finite/non-zero is checked;
  every measured M=512 cell passed.
- Metrics: `GB/s` at M=1 = weight bytes / launch time; `GFLOP/s` at M=1 = 2·N·K / t;
  `TFLOP/s` at M=512 = 2·M·N·K / t; arithmetic intensity AI = FLOP per weight byte
  (AI at M=512 = 512 x AI at M=1, since the weight is read once per M tile).

## Kernel routes (rocprofv3 kernel trace, not inferred)

Traces of the harness itself (`rocprofv3 --kernel-trace`), one process each:

| case | kernels that ran (dispatch count) |
|-|-|
| Q4_K M=1 | `grim_quantize_q8_1` (104) + `grim_dot4_q4k_q81_gemv_4row_u4` (104) |
| Q4_K M=512 | `grim_dequant_q4k_f16` (18) + `grim_cvt_f32_f16` (18) + `grim_wmma_f16_tn_128x128x32` (18) |
| IQ4_XS M=1 | `grim_quantize_q8_1` (104) + `grim_dot4_iq4xs_q81_gemv_4row_u4` (104) |
| IQ4_XS M=512, default | `grim_dequant_iq4xs_f16` (18) + `grim_cvt_f32_f16` (18) + `grim_wmma_f16_tn_128x128x32` (18) |
| IQ4_XS M=512, `GRIM_IQ_MMQ_PREFILL=1` | `grim_mmq_iq4xs_wmma_128x128` (18) |

The Q4_K trace also shows where M=512 time goes: over the 18 dispatches,
WMMA GEMM 5.48 ms, dequant 4.62 ms, f32->f16 convert 0.44 ms - i.e. **the dequant is
~44% of the prefill kernel time** for Q4_K. For IQ4_XS the split is 6.92 / 2.18 / 0.56 ms
(~23% dequant).

## Table 1 - Core matrix, N=K=4096

M=1 through `linear_decode_into`; M=512 through `quantized_matmul`. "med (best)" is
the median and the value from the fastest sample; spread = max/min.

| format | W bytes | bpw | M=1 GB/s med (best) | M=1 GFLOP/s med (best) | M=1 spread | M=512 TFLOP/s med (best) | M=512 spread | AI M=1 | AI M=512 |
|-|-|-|-|-|-|-|-|-|-|
| Q2K | 5.51 MB | 0.328 | 124.2 (124.6) | 757 (760) | 1.05 | 6.60 (7.35) | 1.18 | 6.10 | 3121 |
| Q3K | 7.21 MB | 0.430 | 151.5 (152.2) | 705 (708) | 1.01 | 21.59 (23.92) | 2.02 | 4.65 | 2383 |
| Q4K | 9.44 MB | 0.562 | 186.5 (186.8) | 663 (664) | 1.11 | 11.63 (21.07) | 1.94 | 3.56 | 1820 |
| Q5K | 11.53 MB | 0.688 | 250.9 (363.0) | 730 (1056) | 1.65 | 11.80 (12.32) | 1.16 | 2.91 | 1489 |
| Q6K | 13.76 MB | 0.820 | 248.5 (249.8) | 606 (609) | 1.01 | 15.07 (16.02) | 1.22 | 2.44 | 1248 |
| Q8_0 | 17.83 MB | 1.062 | 693.2 (694.0) | 1305 (1306) | 1.01 | 15.62 (20.34) | 2.15 | 1.88 | 964 |
| IQ2_S | 5.37 MB | 0.320 | 218.2 (218.5) | 1362 (1364) | 1.06 | 13.74 (15.77) | 1.16 | 6.24 | 3197 |
| IQ2_XS | 4.85 MB | 0.289 | 102.5 (194.9) | 709 (1349) | 1.94 | 14.21 (15.37) | 1.19 | 6.92 | 3542 |
| IQ2_XXS | 4.33 MB | 0.258 | 179.5 (180.1) | 1392 (1397) | 1.01 | 16.96 (18.98) | 1.18 | 7.76 | 3972 |
| IQ3_S | 7.21 MB | 0.430 | 149.2 (149.8) | 695 (697) | 1.02 | 14.02 (14.95) | 1.24 | 4.65 | 2383 |
| IQ3_XXS | 6.42 MB | 0.383 | 126.4 (127.2) | 660 (664) | 1.04 | 21.28 (25.54) | 1.69 | 5.22 | 2675 |
| IQ4_NL | 9.44 MB | 0.562 | 220.1 (221.0) | 783 (786) | 1.04 | 23.97 (27.73) | 1.62 | 3.56 | 1820 |
| IQ4_XS | 8.91 MB | 0.531 | 178.1 (178.6) | 671 (672) | 1.01 | 14.86 (22.70) | 1.66 | 3.76 | 1928 |
| IQ1_S | - | - | no entry (no encoder) | - | - | no entry (no encoder) | - | - | - |
| IQ1_M | - | - | no entry (no encoder) | - | - | no entry (no encoder) | - | - | - |
| GSQ-RCO-3.5 | 4.72 MB | 0.281 | SIGSEGV | - | - | 13.40 (15.01) | 1.23 | 7.11 | 3641 |
| Q2_0 | 4.72 MB | 0.281 | no entry (no GEMV arm) | - | - | 3.81 (3.87) | 1.20 | 7.11 | 3641 |

Notes:
- `Q2_0` has a GEMM arm but no arm in `linear_decode_into`: M=1 returns
  `unimplemented: unsupported weight dtype for graph decode`.
- `GSQ-RCO-3.5` has both arms, but its only M=1 route (CityCrow u4 lanes) crashes:
  SIGSEGV inside `hipModuleLaunchKernel`, reproduced at this HEAD both with the
  default environment and with `GRIM_DECODE_W4A4=1`. M=512 was measured in an
  isolated process. (The default environment is expected to *refuse* that route
  with an error because it is env-gated; it crashes instead.)
- `IQ1_S`/`IQ1_M` have both dispatch arms, but grim-quant has no encoder for them
  (dequant-only), so no valid synthetic weights can be built here.

## Table 2 - Non-quant references and primitive ceilings

From the same harness (M=512 GEMMs) and from `rdna4_compute_vectors` (SIMD, WMMA,
MEMORY, ROWS groups; same card, same session).

| reference | value |
|-|-|
| f16 tiled WMMA GEMM, M=512 N=K=4096 (`wmma_tiled_f16_m512` path) | 7.97 (19.80) TFLOP/s, spread 2.54 |
| dense f32 GEMM (`dev.matmul`, native f32), M=512 N=K=4096 | 11.53 (11.89) TFLOP/s, spread 1.17 |
| WMMA f16 / bf16 / i8 / i4 / fp8 primitive | 121.7 / 143.0 / 172.3 / 436.6 / 380.0 TFLOP/s |
| VALU fma_f32 / fma_f16x2 / fdot2_f16 | 23.13 / 37.49 / 24.88 TFLOP/s |
| VALU dot4_i8 / dot8_i4 | 39690 Gi8-MAC/s / 77656 Gi4-MAC/s |
| HBM read / write / copy | 631.4 / 585.9 / 590.1 GB/s |
| L2 (Infinity Cache) read, 16 MiB x8 | 1874 GB/s |
| cache knee curve | 4-64 MiB: 1.65-1.73 TB/s; 96-128 MiB: 586-588 GB/s |
| multi-row GEMV weight streaming r1 / r8 | 628.2 / 536.1 GB/s |

## Table 3 - Large shapes (subset; N·K = 58.7M, 3.5x the core)

Same method, `GRIM_KBC_ONLY` subset. Working sets 19-62 MB.

N=14336, K=4096:

| format | M=1 GB/s med (best) | M=1 spread | M=512 TFLOP/s med (best) | M=512 spread |
|-|-|-|-|-|
| Q2K | 531.5 (534.1) | 1.96 | 5.23 (5.25) | 1.01 |
| Q3K | 528.4 (538.5) | 2.07 | 24.76 (25.61) | 1.16 |
| Q4K | 347.6 (650.8) | 1.89 | 24.23 (25.21) | 1.05 |
| Q5K | 799.9 (809.2) | 1.78 | 24.80 (24.95) | 1.04 |
| Q6K | 873.3 (891.2) | 1.51 | 21.91 (23.70) | 1.12 |
| Q8_0 | 981.5 (1718.5) | 1.76 | 31.54 (32.95) | 1.09 |
| IQ4_XS | 284.8 (518.1) | 1.84 | 28.97 (30.16) | 1.06 |

N=4096, K=14336:

| format | M=1 GB/s med (best) | M=1 spread | M=512 TFLOP/s med (best) | M=512 spread |
|-|-|-|-|-|
| Q2K | 398.0 (401.0) | 2.06 | 7.90 (8.02) | 1.02 |
| Q3K | 481.5 (486.2) | 1.45 | 31.03 (32.41) | 1.08 |
| Q4K | 341.1 (687.1) | 2.02 | 31.32 (32.92) | 1.10 |
| Q5K | 769.5 (778.9) | 2.06 | 31.11 (33.20) | 1.08 |
| Q6K | 824.8 (833.1) | 1.95 | 21.96 (25.59) | 1.22 |
| Q8_0 | 1394.9 (1753.7) | 2.02 | 23.32 (24.42) | 1.19 |
| IQ4_XS | 302.5 (571.1) | 1.90 | 39.47 (40.61) | 1.06 |

## Table 4 - Opt-in MMQ engine at M=512

`GRIM_IQ_MMQ_PREFILL=1` at process start. Only the IQ arms route through
`try_mmq_prefill` (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL,
IQ4_XS); K-quant / GSQ-RCO / Q2_0 arms do not, so their rows are omitted rather than
mislabeled. Separate processes from Table 1: compare best-to-best, and only where the
difference exceeds the f16-reference drift between the runs (19.80 vs 17.29 TFLOP/s).

| format | default TFLOP/s med (best) | MMQ-enabled TFLOP/s med (best) |
|-|-|-|
| IQ2_S | 13.74 (15.77) | 20.29 (24.98) |
| IQ2_XS | 14.21 (15.37) | 21.29 (25.52) |
| IQ2_XXS | 16.96 (18.98) | 17.54 (24.31) |
| IQ3_S | 14.02 (14.95) | 26.77 (29.12) |
| IQ3_XXS | 21.28 (25.54) | 24.73 (28.86) |
| IQ4_NL | 23.97 (27.73) | 13.59 (15.97) |
| IQ4_XS | 14.86 (22.70) | 19.14 (24.70) |

The MMQ engine wins on best TFLOP/s for six of seven IQ formats (IQ3_S ~2x) and
clearly loses for IQ4_NL.

## Reading the numbers

- **The M=1 working sets (4-18 MB) fit in the card's ~64 MB Infinity Cache.** The
  measured cache knee (Table 2) stays at ~1.7 TB/s through 64 MiB and falls to
  ~586 GB/s at 96 MiB. So M=1 "GB/s" is kernel throughput, not HBM bandwidth.
  Consistently, the best M=1 cells at the large shapes (Q8_0: 1718-1754 GB/s) reach
  92-94% of the measured L2 read ceiling (1874 GB/s) - those cells are memory-bound -
  while most K-quant/IQ GEMVs at 100-900 GB/s are limited by the kernel (unpack,
  instruction mix, latency), not by memory.
- Q8_0 is the fastest M=1 format (693 GB/s at 4096; 3.7x Q4_K) even though it reads
  the most bytes: its f32-activation dot4 GEMV has no K-quant unpack.
- At M=1 the K-quant and IQ kernels reach 606-1397 GFLOP/s, i.e. under 2% of the
  measured `dot4_i8` VALU ceiling (39690 Gi8-MAC/s ~ 79 T-MAC/s) and far below the
  memory ceiling. There is a large headroom on both axes; the limiter is neither.
- **M=512 prefill runs at 3.8-39.5 TFLOP/s**, against 121.7 TFLOP/s for the raw
  WMMA f16 primitive - roughly 3-30% of the tensor-core ceiling once the dequant
  (Table: up to ~44% of the Q4_K kernel time) and tiling are included. Q2_K is the
  slowest of the K-quant/IQ families at M=512 (5.2-8.0 TFLOP/s) and Q2_0 is slower
  still (3.8); IQ4_XS at K=14336 is the fastest (39.5 TFLOP/s).
- M=512 numbers are generally much less shape-sensitive than M=1 numbers: the
  prefill GEMM is already compute-tiled, while the GEMV gains 2.5-4x from a larger
  N·K because its per-launch overhead amortizes.

## Reproduce

```text
flock /tmp/grim-gpu.lock env GRIM_RUN_GPU_TEST=1 \
  cargo test -p grim-backend-rocm --release --test kernel_bw_compute_matrix \
  -- --ignored --nocapture
# optional passes:
#   GRIM_KBC_EXCLUDE=GSQRCO           skip the format whose M=1 route crashes
#   GRIM_IQ_MMQ_PREFILL=1 GRIM_KBC_SKIP_M1=1   MMQ engine, M=512 only
#   GRIM_KBC_N=14336 GRIM_KBC_K=4096 GRIM_KBC_ONLY=Q4K,Q6K,Q80,IQ4XS   large shapes
```

The harness (`crates/grim-backend-rocm/tests/kernel_bw_compute_matrix.rs`) is kept in
the tree: it is device-gated and `#[ignore]`d like the other GPU benches, and its
knobs (`GRIM_KBC_ONLY`, `GRIM_KBC_EXCLUDE`, `GRIM_KBC_N/K`, `GRIM_KBC_SKIP_M1`,
`GRIM_KBC_REPS_M1/M512`) make every table above reproducible.
