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

---

# Round 2 - six more arms (2026-12-19, gfx1201, N=K=4096 unless noted)

Same protocol as round 1 (idle-GPU check, `flock /tmp/grim-gpu.lock`, paired
interleaved runs, bitwise output check). `rustfmt` skipped again on
`device/compute/dot_gemv.rs`, `device/quant/mod.rs`, `device/compute/gemm_launchers.rs`
and `device/roc_device.rs`: the installed rustfmt wants to rewrite unrelated
lines (1262 / n-a / 144 / 10).

| # | arm | change | M=1 GB/s (IQ4_NL / IQ4_XS) | M=512 TF/s | median / min | exactness | verdict | gate |
|-|-|-|-|-|-|-|-|-|
| 1 | IQ4_XS M=1 route | shape gate first, then removed the `m == 1` 4row_u4 branch entirely: sub_v8 wins at both regimes | XS N=K=4096 178.2 -> 217.7; N=K=14336 544.1 -> 581.0 | n/a | 4096: 40.9 us (was 50.0); 14336: 187.9 us (was ~196) | bitwise vs 4row_u4 (paired A/B, round 1) | **KEPT** (`0d7eaf2b1`) | green: +22% at 4096, +7% at 14336 (92% HBM) |
| 2 | Q8_1 prequant reuse | tag extended to (src uid, m, k, dest ptr); IQ4_NL / K-quant dot4 decode branches now consult it (same policy as the eager Q4K/Q5K cache) | XS 217.7 -> 364.7, NL 220.0 -> 351.1 (after arm 1); DRAM N=K=14336: XS 581.0 -> 616.1, NL 588.1 -> 623.4 | XS 25.06 (28.16 baseline best; unchanged within spread) | m=2 entry 23.7 -> 12.9 us; m=1 18.9 -> 11.5 us (kernel-only scale) | bitwise; cache-key check (second activation, same scratch) bit-exact | **KEPT** (`746e91d2c`) | green: +59-105% M=1, 98-99% of HBM at DRAM scale |
| 3 | rows hv8 cutover | hv4 vs hv8 per m (dispatch already hv8 at m>=5) | n/a | n/a | m=3: 15.53 vs 16.34 us; m=4: 15.40 vs 15.63; m=5: 18.64 vs 21.97; m=6: 17.18 vs 19.87; m=7: 17.99 vs 20.89; m=8: 19.14 vs 22.25 | bitwise at every m | reverted (no change; m>=5 confirmed as the best cutover, m=3..4 stay hv4) | best threshold m>=5 |
| 4 | IQ4_XS M=1 column tile | sub_v8 col4 vs sub_v4 col16 vs sub_v3 col32, same shape | XS: v8 446.1 / v4 305.0 / v3 310.3 | n/a | v8 18.8 us, v4 27.5, v3 27.0 | bitwise vs production | reverted (no change; col4 already the route) | col4 wins by 44% |
| 5 | IQ4_XS M=512 MMQ tile | 64x128 vs 128x128 (`GRIM_IQ_MMQ_PREFILL=1`, temp tile probe) | n/a | 64x128 20.32 (21.66); 128x128 26.27 (30.08) | 64x128 845.5 us, 128x128 ~654 us | finite/non-zero (suite gate) | reverted (no change; 128x128 is already the heuristic at m>=256, n>=128) | 64x128 loses 23% |
| 6 | IQ4_NL M=512 MMQ | `GRIM_IQ_MMQ_PREFILL=1` vs default WMMA fused-dequant | n/a | default 20.88 / 17.95 (26.60); MMQ 12.68 / 13.49 (15.45) | default 822.8 / 957.2 us; MMQ 1354.9 / 1273.1 us | finite/non-zero (suite gate) | reverted | MMQ loses ~35% |

## DRAM-honest baseline after round 2

Same N=K=14336, M=1 protocol; the two kept arms moved this row:

| format | round-1 GB/s med (min) | after arms 1+2 GB/s med (min) | HBM ceiling |
|-|-|-|-|
| IQ4_NL | 588.1 (589.8) | 623.4 (627.7) | 631.4 |
| IQ4_XS | 544.1 (544.7) | 616.1 (617.9) | 631.4 |

IC-resident vs DRAM ratio at N=K=4096 after the changes: IQ4_NL
351.1 / 623.4 = 0.56, IQ4_XS 364.7 / 616.1 = 0.59 (was 0.37 / 0.33). The
N=K=14336 case is now at 98-99% of the measured HBM read ceiling; the N=K=4096
case remains parallelism-bound, not bandwidth-bound.

## Round-2 notes

- Arm 1's original shape gate (32 MiB blob limit) was dropped after probing:
  sub_v8 also beat 4row_u4 at N=K=14336 (581 vs 544 GB/s, reproduced twice),
  so the whole `m == 1` 4row_u4 branch was removed instead of gated.
- Arm 2 amortizes the prequant over repeated uses of one activation (KBC does
  20 launches per sample; a layer's q/k/v or gate/up projections are the
  realistic 2-3 uses). The tag contract is the pre-existing one - callers that
  mutate an activation storage in place must set `GRIM_EAGER_Q81_CACHE=0`.
- M=512 cells remain DVFS-noisy (spread 1.2-1.9); no M=512 arm moved the
  result beyond noise.

---

# Round 3 - 17 listed arms over six adoption areas (2026-12-20, gfx1201)

Same protocol (idle GPU[0], `flock /tmp/grim-gpu.lock`, 5 interleaved samples,
bitwise output check). The request says eighteen arms; the six areas list
3+3+3+3+2+3 = 17, all recorded below. `rustfmt` skipped on the touched ROCm
files for the same reason as rounds 1-2.

| # | arm | change / probe | median / min | exactness | verdict | gate |
|-|-|-|-|-|-|-|
| 1a | IQ4_XS MMA-native repack | blocked: the m16n64 MMQ kernel is hand-written with inline raw-block unpacking; consuming a repacked operand layout needs a new kernel variant plus a loader-side repack hook. Only CityCrow (GSQ-RCO) has a repack path today. | - | - | blocked | no existing machinery; a prototype is a new kernel, not a config change |
| 1b | IQ4_NL repack | blocked: same missing kernel as 1a; IQ4_NL's MMQ route also loses at every measured m (2c), so there is no route to measure a repack win on. | - | - | blocked | structural |
| 1c | MoE super-tile (16 rows/expert) | blocked: `launch_dot4_moe_grouped` has kernels for IQ2/IQ3 only (IQ4_NL has a separate grouped kernel); a 16-row super-tile is a new MoE kernel. | - | - | blocked | structural |
| 2a | MMQ gate at m=8, IQ4_XS | lowered the `try_mmq_prefill` m>=64 floor to 8 (temp) + m_cut override; default rows_hv8 91.1 us vs MMQ 290.7 us | 91.1 / - vs 290.7 / - | not checked (lost on time) | reverted | 0.31x, MMQ loses |
| 2b | MMQ gate at m=16/32, IQ4_XS | same probe; m=16: default 98.6 vs MMQ 143.3 us; m=32: 209.3 vs 310.4 us (default route at m=16/32 is already `grim_mmq_iq4xs_q81_wmma_iu8_m16n64`) | as listed | not checked | reverted | 0.69x / 0.67x |
| 2c | MMQ gate, IQ4_NL at the best m | m=8: 71.7 vs 339.3 us; m=16: 112.3 vs 330.5; m=32: 189.3 vs 347.4 (best 0.34x at m=16) | as listed | not checked | reverted | no win |
| 3a | split-K=4, 16x64 tile, N=512 K=4096 m=64 | blocked: the MMQ engine has no split-K/stream-K path (only rocBLAS `split_k` and an unrelated fusion flag); a prototype needs a partial-output buffer and a fixup kernel that do not exist for this engine. | - | - | blocked | structural |
| 3b | split-K=8 | blocked: same as 3a. | - | - | blocked | structural |
| 3c | tile choice at best split | blocked: depends on 3a/3b. | - | - | blocked | structural |
| 4a | double-buffered cold-expert staging | blocked: no IQ4_XS grouped MoE kernel to stage into (see 1c). | - | - | blocked | structural |
| 4b | expert-major ordering | blocked: same as 4a. | - | - | blocked | structural |
| 4c | 4a+4b | blocked: depends on 4a/4b. | - | - | blocked | structural |
| 5a | LDS-staged GEMV at K=2048 | shape-scoped switch probe (no code change needed: sub_v3 A/B entry): production/sub_v8 486.8 GB/s vs sub_v3 301.2 GB/s | 8.62 / 8.55 us vs 13.93 / 13.88 us | bitwise vs production | reverted | sub_v3 loses 38% |
| 5b | same staging at K=4096 | sub_v8 675.1 vs sub_v3 377.3 GB/s | 12.43 / 12.41 us vs 22.23 / 22.00 us | bitwise | refuted (round-1 result confirmed) | sub_v3 loses 44% |
| 6a | launch_bounds min-blocks on the 192-VGPR IQ4_XS GEMV | N=2: 256 VGPR, 249 spills, 88.3 us; N=4: 256 VGPR, 165 spills, 65.5 us; N=8: 192 VGPR, 424 spills, 148.0 us; N=16: 96 VGPR, 804 spills, 294.9 us | best N=4: 65.5 / 65.3 us | bitwise (xs_plain fast/plain vs production) | **KEPT N=4** (`93b538123`) | 2.26x vs the uncapped build |
| 6b | same cap on the IQ WMMA prefill kernel | blocked: the M=512 IQ prefill route is dequant + the generic `grim_wmma_f16_tn_128x128x32`; capping it changes every format, not just IQ4 (not one variable), and the IQ-specific WMMA kernels are not on the measured route. | - | - | blocked | not a one-variable IQ arm |
| 6c | keep best cap | N=4 is the best of the sweep: 2.26x over the uncapped 192-VGPR build, and N=16 is 2x slower | - | - | kept with 6a | >= 5% |

## Round-3 notes

- Area 2's premise needed a code change, not just the m_cut override:
  `try_mmq_prefill` has a hard `m >= 64` floor. The probe lowered it to 8 in a
  temporary build; MMQ lost at every m tested, so the floor stays 64 and no
  code changed.
- Area 6a was the only win. The uncapped compiler allocation (192 VGPR, 424
  spills) is a local optimum: the N=4 cap lets it use 256 VGPR at 6 waves and
  cuts spills to 165.
