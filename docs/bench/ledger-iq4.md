# IQ4 kernel arms ledger - gfx1201, 2026-12-19

Branch `perf/gdn-gld-arms` (checked out, not switched). Focus: IQ4_NL / IQ4_XS.
Six recorded arms, one variable each, N=K=4096 unless noted.

## Protocol

- Before every GPU run: `rocm-smi --showuse` GPU[0] = 0% and `rocm-smi --showpids`
  checked. A `grim_engine` process (pid 400551/406367) was always resident on
  **GPU[2]**, never GPU[0] (0 CU occupancy there); GPU[0] was idle for every run.
  All runs serialized with `flock /tmp/grim-gpu.lock`.
- Card: RX 9070 XT (gfx1201), ordinal 0. Reference ceilings from the same suite:
  HBM read 631.4 GB/s, WMMA i4 443 TF/s.
- Two harnesses:
  - `kernel_bw_compute_matrix` (production entries `linear_decode_into` /
    `quantized_matmul`, 5 samples per cell) - the suite the baseline came from.
  - `tests/iq4_arm_ab.rs` (new): all candidates of an arm interleaved in ONE
    process (rotating arm order, 50-launch spin-up, 5 samples x 20 launches,
    median/min). Absolute numbers swing ~2x with DVFS across processes, so
    arm decisions use the paired in-process ratios; the production-entry
    numbers include the Q8_1 activation prequant launch, the kernel-only
    numbers do not (marked "k-only").
- Correctness gate per arm: output compared elementwise with the production
  arm. Every candidate below was **bitwise equal** (`max|diff| = 0`) except where
  noted. Arm 6 additionally passed `iq4xs_gemv_rows_parity_and_speed`.
- `rustfmt`: skipped for `device/compute/dot_gemv.rs`. The file is clean at
  HEAD but the installed rustfmt rewrites 1262 unrelated lines, so formatting
  it would have swept the whole file.

## Baseline (N=K=4096, 5-run median, min in parens)

| arm | GB/s M=1 | GFLOP/s M=1 | TFLOP/s M=512 |
|-|-|-|-|
| IQ4_NL, task-recorded | 220.7 (221.3) | 784.9 | 24.81 (28.58) spread 1.37 |
| IQ4_NL, session re-run | 220.0 (221.0) | 782.2 (785.9) | 26.65 (27.10) spread 1.39 |
| IQ4_XS, task-recorded | 178.2 (178.6) | 670.7 | 25.88 (28.16) spread 1.34 |
| IQ4_XS, session re-run | 178.2 (178.9) | 671.0 (673.5) | 16.19 (22.82) spread 1.61 |

The M=1 numbers reproduce; M=512 swings with DVFS (spread 1.3-1.6 on every run),
so M=512 arms are judged on paired interleaved runs.

## Arms

| # | arm | change | M=1 GB/s (IQ4_NL / IQ4_XS) | M=512 TF/s | median / min | exactness | verdict | gate |
|-|-|-|-|-|-|-|-|-|
| 1 | IQ4_XS M=1 plain gemv | column-sequential restructure of `grim_iq4xs_dot4_body` (one column in flight, scalar accumulator; new `grim_dot4_iq4xs_q81_gemv_colseq`) | XS k-only: fast 56.8 / colseq 42.8 | n/a | fast 147.6 us, colseq 196.2 us -> **-33%** | bitwise (`max|diff|=0`) | **reverted** | occupancy: VGPR 192 unchanged, scratch 620->536 B, spills 366->147; throughput gate red |
| 2 | IQ4_NL M=1 col8 | `grim_dot4_iq4nl_q81_gemv_col8` (8-col tile, 15-wave SGPR ceiling) vs the production `_fast` | NL k-only: fast 670.6 / col8 568.9 | n/a | fast 13.29 us, col8 15.67 us -> **-18%** | bitwise | **reverted** | red (col8 loses at this shape) |
| 3 | IQ4_XS M=512 MMQ | `GRIM_IQ_MMQ_PREFILL=1` routes to `grim_mmq_iq4xs_wmma_iu8_m16n64` (162 VGPR, 9 waves) vs default dequant+WMMA | n/a | default best med 26.11, MMQ best med 26.27 (paired runs) | default min 30.29, MMQ min 30.08 | outputs finite/non-zero (suite gate; same format tolerance) | **reverted** | +0.6% median / -0.7% min = tie, < 5% |
| 4 | IQ4_NL M=512 tile | `GRIM_WMMA_IQ_FAST=1` (`grim_wmma_iq4nl_fast`, 16x16) and `GRIM_PREFILL_DEQUANT_GEMM=0` (fused-dequant v2) vs default 128x128 dequant+WMMA | n/a | default 25.80 (28.16); iq_fast 22.50 (25.39); fused-dequant 1.96 (1.98) | default 610-666 us, iq_fast 677-823 us, fused-dequant 8762 us | finite/non-zero (suite gate) | **reverted** | no 64x128 f16 TN kernel exists to sweep; both reachable alternatives lose (-13%, -92%) |
| 5 | IQ4_XS M=1 LDS sub_v3 | `grim_dot4_iq4xs_q81_gemv_sub_v3` (20 KiB LDS, 3 waves) vs the production entry | XS: production 294.7 / sub_v3 418.3 / v8 730.2 | n/a | production 28.47 us, sub_v3 20.06 us (**+42%**), v8 11.49 us (**+148%**) | bitwise vs production | **reverted** | sub_v3 beats default but is dominated by the already-implemented v8, which the m==1 `4row_u4` branch shadows |
| 6 | IQ4_XS M=2..8 rows | dispatch: hv8 for m>=5, hv4 for m=3..4, hv2 for m=2 | n/a | n/a | m=3: hv4 15.18 vs hv8 16.02 us; m=4: 14.48 vs 15.30; m=5: hv8 18.15 vs hv4 21.37 (**+17.7%**); m=7: 18.03 vs 20.89 (**+15.8%**); m=8: hv8 19.09 | bitwise at every m (all arms vs production) + rows parity test green | **KEPT** (commit `3de8fa399`) | green |

Notes on arm 6: rows_hv8 reads the weights once for an 8-row group, so it wins
whenever m fits one group (m=5..8); at m=3..4 hv4 stays ahead by 5-6%. The rows
kernel table (median us, N=K=4096, k-only) at the winning m: hv8 18.15 / 17.10 /
18.03 / 19.09 for m=5 / 6 / 7 / 8, vs hv4 21.37 / - / 20.89 / - and rows_r8
21.35 / 20.15 / 21.46 / 23.12.

## DRAM-honest baseline (calibration, not an arm decision)

N=K=14336, M=1, IQ4 weights ~100-110 MB (above the 64 MiB Infinity Cache),
same protocol (idle GPU[0], flock, 5 samples). Two independent processes:

| format | run 1 GB/s med (min) | run 2 GB/s med (min) | HBM ceiling |
|-|-|-|-|
| IQ4_NL | 588.1 (589.8) | 589.6 (590.3) | 631.4 |
| IQ4_XS | 544.1 (544.7) | 542.9 (544.4) | 631.4 |

At DRAM scale both GEMVs are memory-bound (93% / 86% of the measured HBM read
ceiling). IC-resident (N=K=4096) vs DRAM-honest (N=K=14336) ratio:
**IQ4_NL 220.0 / 588.1 = 0.37, IQ4_XS 178.2 / 544.1 = 0.33** - the small shape is
*slower* despite staying in Infinity Cache, because it is parallelism/latency
bound (fewer columns to fill the CUs), not bandwidth bound. The N=K=4096 numbers
in the arm table are therefore kernel-throughput figures, not DRAM bandwidth.

## Cross-cutting findings

- The m==1 IQ4_XS production route (`grim_dot4_iq4xs_q81_gemv_4row_u4`,
  21 waves) is 2.5x slower than `sub_v8` at N=K=4096 (k-only: 28.5 vs 11.5 us).
  The 4row_u4 route was added for cold-DRAM wins on big 27B shapes, so a
  shape-scoped switch (weight blob inside the Infinity Cache) is the follow-up
  this arm set suggests, not a global route change.
- The shared Q8_1 activation prequant launch costs ~10 us per call at these
  shapes - about 40% of the m=3..8 production entry time.
- The IQ4_NL production entry is ~8 us slower than fast-kernel + prequant
  measured back-to-back (21.6 vs 13.3 us); worth a look outside this task.
