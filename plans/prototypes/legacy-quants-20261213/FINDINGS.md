# Legacy Q4_0 / Q4_1 prototype bake-off - findings (2026-12-13)

32 prototype kernels (`q4_legacy_bakeoff.hip`): 2 formats x 4 methods x rows
{1, 2, 4, 8}. Shape N=8192, K=4096, M=8 for the GEMV methods and M=128 for
WMMA (its row axis is 16-row tiles). 100 reps (GEMV) / 50 (WMMA), wall clock
around a device sync, one run per cell on each card. Logs:
`bakeoff_gfx1201.log`, `bakeoff_gfx1200.log`.

All 32 kernels pass on both cards: vs the f32 dequantized reference within
each method's precision, and for dot4/dot8 also vs an exact integer
reference (3-4e-7 relative). The integer gate is what lets the dot8 row be
trusted at all: its f32 error is 7e-2, which would hide a real bug under a
"quantization noise" excuse.

## Results, gfx1201 (RX 9070 XT), TF/s

| format | method | r1 | r2 | r4 | r8 | best |
|---|---|---|---|---|---|---|
| q4_0 | mmqv | 0.57 | **1.18** | 0.75 | 0.40 | r2 |
| q4_0 | dot4 | 1.13 | **3.98** | 2.09 | 1.37 | r2 |
| q4_0 | dot8 | 6.65 | **6.76** | 4.79 | 2.78 | r2 |
| q4_0 | wmma | 3.52 | 4.32 | **4.78** | 2.88 | r4 |
| q4_1 | mmqv | 1.00 | **2.02** | 1.15 | 0.52 | r2 |
| q4_1 | dot4 | 0.30 | **2.73** | 2.20 | 1.22 | r2 |
| q4_1 | dot8 | 1.81 | 4.46 | **4.24** | 2.64 | r2 |
| q4_1 | wmma | 5.19 | 5.40 | **5.51** | 3.14 | r4 |

## Results, gfx1200 (RX 9060 XT), TF/s

| format | method | r1 | r2 | r4 | r8 | best |
|---|---|---|---|---|---|---|
| q4_0 | mmqv | 0.05 | 0.77 | **0.92** | 0.48 | r4 |
| q4_0 | dot4 | 0.16 | 0.36 | 0.49 | **0.74** | r8 |
| q4_0 | dot8 | 0.32 | 0.62 | 1.58 | **1.86** | r8 |
| q4_0 | wmma | 2.13 | 2.37 | 2.62 | **2.85** | r8 |
| q4_1 | mmqv | 0.05 | 0.69 | **0.98** | 0.51 | r4 |
| q4_1 | dot4 | 0.10 | 0.25 | 0.28 | **0.46** | r8 |
| q4_1 | dot8 | 0.12 | 0.30 | 0.52 | **0.62** | r8 |
| q4_1 | wmma | 2.86 | **3.05** | 2.99 | 2.88 | r2 |

## Conclusions

1. **Row reuse pays up to a point.** On gfx1201 r2 is 2.1x (mmqv), 3.5x
   (dot4) and 1.02x (dot8) over r1, and WMMA's r4 is 1.36x over r1. The
   weight read (and, for dot4/dot8, the packed-word load) is genuinely shared.
2. **r8 always regresses on gfx1201** (all eight method/format pairs): eight
   float accumulators plus the unrolled 32-wide inner loop cross the
   register/occupancy cliff. On gfx1200, with half the CUs, the wider grids
   still win and r8 is best for six of eight pairs - the sweet spot is a
   property of the card's CU count, not a constant.
3. **Method ranking is card-dependent.** gfx1201: dot8 > dot4 > wmma > mmqv.
   gfx1200: wmma > dot8 > dot4 > mmqv. The f16 WMMA path is the most
   portable (2.1-3.05 TF/s on both cards); the integer dot paths collapse on
   the smaller card (dot8 6.76 -> 0.62-1.86).
4. **Precision ladder at the best variants** (max relative error vs f32):
   mmqv 1.4e-6, wmma 2.4e-4, dot4 3.7e-3, dot8 7.1e-2. dot8's speed comes
   from 4-bit activations, so it buys ~1.7x over dot4 on gfx1201 at 20x the
   error. Any adoption of dot8 needs a PPL gate, not a bit-parity gate.
5. **Against the production engine, the prototypes win the decode regime
   and lose the prefill regime.** MMQ engine Q4_0/Q4_1 (section 3 of the main
   report): 1.06 / 1.67 TF/s at M=8, 30.9 / 33.8 TF/s at M=512. Best
   prototype at M=8: 6.76 / 5.51 TF/s - 6.4x / 3.3x the engine. At prefill
   the engine is 5x the best prototype. So the useful next step for legacy
   formats is a decode-side kernel (M <= 8) from this bake-off, not a
   prefill one - the engine already covers prefill, it is simply not wired
   into the legacy routing.
6. **Open oddity:** q4_1 dot4 r1 (0.297) is 3.8x slower than q4_0 dot4 r1
   (1.126) while r2 is comparable - one sample each, needs a repeat before
   it means anything.

## What to build next from this batch

- A production-shaped decode kernel from `dot8_r2` (fastest, gfx1201) or
  `wmma_r4` (best precision/speed balance that also holds on gfx1200), behind
  a PPL gate for dot8.
- Route legacy Q4_0/Q4_1 decode through it and keep the MMQ engine for
  prefill; that closes quest item Q1 without touching the prefill engine.

---

# Batch 2: IQ2_S / IQ2_XS / IQ2_XXS / IQ3_XXS ldstile amortization (quest Q2)

In-tree harness: `iq_ldstile_tile_bakeoff` in
`crates/grim-backend-rocm/src/lib_internal_tests/iq1_kernel_bench_tests.rs`,
N=16384, K=4096, gfx1201, TF/s (`launch_fused_dequant_gemm_iq_ldstile_for_ab`,
one kernel name per tile shape). `RP = TM*TN/1024` = rows per thread = FMAs fed
by one LDS weight read. Tile shapes: the existing IQ3_XXS bakeoff set, plus
the same shapes instantiated for the other three formats (9 new kernels in
`iq_gemm.rs`, marked as bakeoff prototypes). The `wmma` arm is the existing
`grim_fused_dequant_gemm_iq3xxs_wmma_lds` (f16 WMMA MACs + shared 64-row
dequant, 128 threads).

| format | shape | M=16 | M=64 | M=128 | M=256 |
|---|---|---|---|---|---|
| iq2s | 64x16 (default, RP=1) | 1.36 | 3.45 | 3.52 | 3.38 |
| iq2s | 128x16 (RP=2) | 0.69 | 2.88 | 3.57 | **3.66** |
| iq2s | 64x32 (RP=2) | 1.15 | 3.37 | 3.41 | 3.37 |
| iq2s | 64x64 (RP=4) | 1.16 | 3.09 | 3.08 | 3.09 |
| iq2xs | 64x16 | 1.30 | 3.46 | 3.42 | 3.39 |
| iq2xs | 128x16 | 0.69 | 2.90 | 3.58 | **3.66** |
| iq2xs | 64x32 | 1.20 | 3.38 | 3.42 | 3.38 |
| iq2xs | 64x64 | 1.11 | 2.95 | 2.99 | 3.02 |
| iq2xxs | 64x16 | 1.34 | 3.30 | 3.34 | 3.35 |
| iq2xxs | 128x16 | 0.28 | 1.59 | 1.90 | 2.16 |
| iq2xxs | 64x32 | 1.03 | 1.90 | 1.87 | 2.07 |
| iq2xxs | 64x64 | 1.06 | 2.82 | 2.68 | 2.65 |
| iq3xxs | 64x16 | 1.35 | 3.41 | 3.39 | 3.34 |
| iq3xxs | 128x16 | 0.80 | 2.87 | 3.55 | **3.62** |
| iq3xxs | 64x32 | 1.28 | 3.36 | 3.39 | 3.35 |
| iq3xxs | 128x32 | 0.69 | 2.82 | 3.42 | 3.57 |
| iq3xxs | 64x64 | 1.11 | 3.08 | 3.09 | 3.08 |
| iq3xxs | 96x16 | 0.93 | 3.10 | 3.00 | 3.43 |
| iq3xxs | 96x32 | 0.90 | 3.04 | 2.97 | 3.37 |
| iq3xxs | 96x64 | 0.87 | 2.90 | 2.76 | 3.18 |
| iq3xxs | wmma_lds (tensor cores) | 0.39 | 1.12 | 1.12 | 1.15 |

## Conclusions

1. **The ~3.4 TF/s plateau is not a reuse limit.** Quadrupling RP (rows per
   thread, so one LDS weight read feeds 4 FMAs instead of 1) changes nothing:
   every format lands in 3.0-3.7 TF/s at M >= 64 for every tile shape. More
   rows per CTA and more columns per CTA both do nothing.
2. **Tensor cores lose 3x here.** The WMMA+LDS arm is 1.12-1.15 TF/s against
   3.34-3.41 for the scalar default at M >= 64. The f16 dequant staging
   dominates whatever the MACs save.
3. Best cells are marginal: `t128x16` is +7-8% over the default for
   IQ2_S/IQ2_XS/IQ3_XXS at M=128-256 (3.62-3.66 vs 3.34-3.52). Nothing beats
   the default for IQ2_XXS; its variants are all worse.
4. At M=16 the default 64x16 wins everywhere, because a bigger tile wastes
   rows on a partial tile.
5. **Hypothesis for the next prototype (not proven):** with RP ruled out and
   tensor cores ruled out, the bottleneck is most likely the single dependent
   accumulator chain per row (256 serial `acc += av * ws` FMAs per block).
   The next kernel to prototype is the same tile with 4 independent
   accumulators per row summed at the end - that tests the dependency-chain
   explanation without changing the data flow.

## Quest updates

- Q2 stays **open**: the tile matrix is measured, nothing lifted the
  plateau, next prototype is the multi-accumulator inner loop.
- New Q9 (u4-lane mid-M) and Q10 (MMA-operand weight permutation) added to
  QUEST.md from the owner's follow-up.

Parity: every tile variant is bit-identical to the default kernel at M=64
(max abs difference 0.0 for all 16 shape/format pairs), so the table compares
correct kernels - the tile shape changes only how the work is arranged.

## Batch 2b: loop-order hypothesis (kouter) - REFUTED

The row-outer form re-reads `ws[kk][col]` once per row, so the next hypothesis
was that interchanging the loops (k outer, rows inner: one LDS read feeds RP
FMAs) would unlock RP. 9 `kouter` prototypes were added (`GRIM_IQ_TILE_KERNEL_KOUTER`
in `iq_gemm.rs`) for all four formats at 64x32/64x64 plus an IQ2_S 64x16 control.

| format | shape | default TF/s (M=256) | kouter TF/s (M=256) |
|---|---|---|---|
| iq2s | 64x32 | 3.37 | 1.76 |
| iq2s | 64x64 | 3.09 | 2.02 |
| iq2xs | 64x32 | 3.38 | 2.01 |
| iq2xs | 64x64 | 3.02 | 1.88 |
| iq2xxs | 64x32 | 2.07 | 1.21 |
| iq2xxs | 64x64 | 2.65 | 1.82 |
| iq3xxs | 64x32 | 3.35 | 2.03 |
| iq3xxs | 64x64 | 3.08 | 2.10 |

Every kouter cell is 1.2-1.9x SLOWER than the row-outer default, and all are
bit-identical to it (maxabs 0.0 at M=64 - each row's accumulator still sums kk
ascending, so the interleaving changes nothing numerically). The likely reason
is memory access: row-outer streams each A row contiguously for 256 elements,
kouter touches RP rows at the same k, which are far apart. So the LDS read is
not the limiter, and loop interchange is the wrong fix.

## Q2 status after batch 2b

Ruled out for the 3.4 TF/s plateau: tile shape / RP (batch 2), tensor cores
(batch 2, 3x worse), loop-order/LDS-read amortization (batch 2b, 1.2-1.9x
worse). What remains untested: register blocking on N (each thread computes
CP columns, reusing one A value across them) - that is the one axis that
reduces global A re-reads, which the kouter regression points at as the
actual limiter. Q2 stays open with that as the next prototype.

## Batch 2c: N-register blocking (rc) - also no gain

`GRIM_IQ_TILE_KERNEL_RC` prototypes: each thread owns RP rows x CP columns in
registers, so one global A load feeds CP FMAs and one LDS read feeds RP FMAs.
Shapes: `rc2x2` (64x16 tile, 256 threads) and `rc4x4` (128x32, 256 threads),
instantiated for all four formats and parity-checked against the default
(bit-identical, maxabs 0.0).

| format | default TF/s (M=256) | rc2x2 | rc4x4 |
|---|---|---|---|
| iq2s | 3.38 | 3.16 | 3.03 |
| iq2xs | 3.39 | 3.21 | 3.00 |
| iq2xxs | 3.35 | 3.16 | 2.98 |
| iq3xxs | 3.34 | 3.15 | 3.01 |

No gain: rc2x2 is within 7% of the default and rc4x4 is worse, despite halving
both A loads and LDS reads per FMA.

## Q2 conclusion: the plateau resists every structural axis

Measured and ruled out at N=16384, K=4096, M>=64 (all bitwise-identical to
the default except the WMMA arm):
- tile shape / rows or columns per CTA (batch 2)
- rows per thread RP = 1, 2, 4 (batch 2)
- tensor cores via f16 WMMA+LDS (batch 2, 3x worse)
- loop interchange k-outer (batch 2b, 1.2-1.9x worse)
- register blocking RP x CP = 2x2 and 4x4 (batch 2c, no gain)

The ~3.4 TF/s ceiling is therefore not explained by weight reuse, LDS reads,
A re-reads, or MAC width. Further blind variants have low expected value; the
next step should be a profiler run (rocprof / GRIM_KERNEL_TIMES) on the
default kernel to identify the actual limiter, recorded in QUEST.md.

## Batch 2d: rocprofv3 on the default ldstile kernel - counters are mostly blocked on gfx1201

Probe: `iq_ldstile_profile_probe` (5 launches of the IQ2_S 64x16 default at
M=256, N=16384, K=4096), profiled with rocprofv3 through the
rocprofv3-profiler wrapper (`--mode counters`). Raw data under
`/tmp/iq1_prof` (pmc_1, pmc_2).

What the profile shows (per dispatch):
- Launch config as compiled: 1024 threads, **VGPR 32, SGPR 128, LDS
  17,408 B** per CTA (= 256 x 17 x 4, matching `ws[256][17]`).
- Duration ~12.59 ms at ~2.36 GHz (GRBM_GUI_ACTIVE ~29.65M cycles), SQ_WAVES
  = 131,072 = 4096 CTAs x 32 waves - exactly the launched grid.
- SQ_BUSY_CYCLES ~815-820M, i.e. ~27.5 SQs' worth of busy cycles against the
  GRBM cycle count. With 4 SQs per CU on 64 CUs that is ~11% issue
  occupancy, which points at a stall-bound kernel rather than an issue-bound
  one - but this is tentative because the counter's exact semantics are not
  documented here.

What could NOT be collected (this is the main finding):
- `SQ_INSTS_VALU`, `SQ_INSTS_LDS`, `SQ_INSTS_SALU`, `SQ_INSTS_SMEM` all read
  **0**, and `SQ_WAIT_ANY` reads 0 - the instruction/stall counters are not
  available on gfx1201 in this setup, so the profile cannot partition issue
  slots between FMA, LDS and global loads.
- The LDS/cache pass failed entirely: `SQ_LDS_BANK_CONFLICT`,
  `SQ_INSTS_FLAT_LDS_ONLY`, `TA_BUSY_sum`, `TD_BUSY_sum` were reported as
  "Unable to find all counters" and no TCC counters were written.

Conclusion: rocprofv3 confirms the kernel's resource footprint and duration
but cannot name the limiter on this ASIC with PMC counters. The next tool is
PC sampling (rocprofiler-pc-sampling skill), which attributes stalls to
source lines without needing the blocked counters.

## Batch 2e: PC sampling unsupported -> SASS analysis -> 1.45x win

PC sampling was attempted with `rocprofv3 --pc-sampling-beta-enabled` in every
advertised configuration (stochastic/cycles at 65536 and 32768, host_trap/time
at 1000 us, with and without `HIP_VISIBLE_DEVICES`, `--pc-sampling-beta-enabled`
bare and `true`). Every run is rejected with:
`Given PC sampling configuration is not supported on any of the agents.`
even though `rocprofv3 -L` lists SAMPLE_INTERVAL_SCLK_CYCLES (max 65536) for
gfx1201. So PC sampling is not usable on this system.

Fallback: disassemble the already-compiled kernel from the hsaco cache
(`llvm-objdump --triple=amdgcn --mcpu=gfx1201 -d` on
`grim_fused_dequant_gemm_iq2s_ldstile`, 2252 B of code). The inner loop is
8x unrolled and, per k element, issues:

```
global_load_b32      A[k]
s_and_b32            \ 
s_cselect_b32         |  the runtime `do_norm` test,
s_cmp_lg_u32          |  re-evaluated PER ELEMENT
s_cbranch_scc1       /
ds_load_b32          ws[k][col]
v_fmac_f32           acc += a * w
```

i.e. ~7 issued instructions per MAC, 4 of them scalar overhead from the
`if (do_norm)` check that the compiler did not hoist out of the loop (the
taken branch skips the NORM_W scalar load and the two scaling muls, but the
test itself stays). This was invisible to every structural variant tried in
batches 2-2c because none of them removed the branch.

Prototype: `GRIM_IQ_TILE_KERNEL_NONORM` - the same 64x16 tile kernel with the
norm prologue removed outright (same signature so the normal launcher drives
it; NORM_W/INV_RMS ignored). Bitwise-identical to the default (maxabs 0.0 at
M=64) and:

| format | default TF/s (M=256) | nonorm TF/s (M=256) | speedup |
|---|---|---|---|
| iq2s | 3.38 | 4.97 | 1.47x |
| iq3xxs | 3.34 | 4.90 | 1.47x |

At M=64: iq2s 3.45 -> 4.89, iq3xxs 3.41 -> 4.95.

Conclusion: the first real limiter is the un-hoisted `do_norm` branch, worth
~1.45x on every ldstile call that does not use the RMS-norm prologue (the
common case). The production fix is to hoist it - two loop bodies or a
compile-time flag - rather than a runtime check inside the k loop. The
remaining inner loop is 3 instructions per MAC (1 global load, 1 LDS read,
1 FMA); the next lever after that is vectorized loads.

Tooling note (2026-12-13): `rocprof-compute` (ROCm Compute Profiler) was
installed from the ROCm/rocprofiler-compute source into an isolated Python
3.12 venv (`uv`, wrapper at ~/.local/bin/rocprof-compute). It runs, but it
supports only CDNA Instinct parts (soc_gfx908/90a/94x/950); `-s` on gfx1201
fails with "Cannot find a supported arch in rocminfo: None". It cannot
profile RDNA4, so it does not help the ldstile limiter question.

## Batch 2f: vectorized loads after the no-norm fix - ~1%, not the next lever

`GRIM_IQ_TILE_KERNEL_VEC`: no-norm 64x16 tile with the LDS stage transposed
to `ws[col][kk]` so one `DS_LOAD_B128` reads 4 consecutive weights of the
column, paired with one `GLOBAL_LOAD_B128` of 4 activations (2 load
instructions per 4 MACs instead of 2 per MAC).

First version, row stride 256 floats: **6.5x SLOWER** (0.62-0.75 vs
4.84-4.89 TF/s). 256 floats is a multiple of the 32 LDS banks, so every lane
of a wave hit the same bank on its 128-bit read - a 16-way conflict. Padding
the row stride to 260 floats fixed it.

Padded result (parity vs default 3.5-6.7e-6 maxrel, i.e. f32 reassociation
only):

| format | nonorm TF/s (M=256) | vec TF/s (M=256) | vec TF/s (M=16) |
|---|---|---|---|
| iq2s | 4.84 | 4.85 | 2.41 (nonorm 1.89) |
| iq3xxs | 4.80 | 4.87 | 2.56 (nonorm 1.87) |

Conclusion: once the norm branch is gone the kernel is no longer load-issue
bound, and cutting the load instruction count 4x adds ~1% at M>=64 (it does
help at M=16, where the partial tile wastes less). The worthwhile change is
the no-norm hoist (1.45x); vectorization is not the next big lever. Q2 is at
a natural stopping point: 3.4 -> 4.9 TF/s measured, with the remaining
limiter unnamed and no cheap structural candidate left.

## Batch 2g: rocprof-compute (nightly) - runs on gfx1201, same counter wall

The usable copy is the nightly in the repo: `.rocm-nightly/bin/rocprof-compute`
is 3.12.0 (dev, cef0ad382) and knows gfx1201 behind `--experimental`. (The
GitHub-clone 3.3.0 in ~/.local/bin is CDNA-only and cannot see the card.)
`analyze` needed plotly 6.9.0, pyyaml 6.0.3, sqlalchemy 2.0.46, tabulate 0.9.0
and pandas 2.2.3, installed into the isolated Python 3.12 venv at
~/tools/rocprofiler-compute/.venv and run as
`~/.venv/bin/python .rocm-nightly/bin/rocprof-compute analyze --experimental -p <dir>`.

Profile of `grim_fused_dequant_gemm_iq2s_ldstile` (5 dispatches, M=256,
N=16384, K=4096; full text in /tmp/iq1_analyze.txt):

- **WGP Utilization 99.72%**, GPU Busy 100% - the CUs hold a resident CTA for
  the whole kernel. Max waves/CU is 32, so a 1024-thread CTA (32 waves) is
  exactly one CTA per CU, and 17 KB LDS does not limit it further.
- VGPR 32, SGPR 128, LDS 17,408 B, Scratch 0.
- I-cache hit rate 25.62% (min 22.99, max 82.05) - surprisingly low for a
  2.2 KB kernel, so treat it as suspect until a second metric agrees.
- Scalar data cache hit rate 98.66%.
- **Still zero on gfx1201**: every instruction/memory counter - VALU, LDS,
  VMEM, GL0/GL1/GL2 requests, WMMA - so no attribution of the plateau.

The roofline pass measured this card's peaks (use these as the reference for
every TF/s number in this folder): FP32 VALU 18.66 TFLOPS, FP16 VALU 23.66,
INT32 6.35 TOPS, WMMA F16 113.4, BF16 120.1, FP8 199.3 TFLOPS (FP64 0.85,
WMMA I8 skipped). The ldstile at 4.9 TF/s is 26% of the FP32 VALU peak.

## Batch 2h: can any rocprof-compute option capture LDS/VMEM? No.

Checked, on the nightly 3.12.0 build with `--experimental`:

- **Counter names are right**: the gfx1201 metric config requests
  `SQ_INSTS_LDS_sum`, `SQ_INSTS_LDS_DIRECT_LOAD_sum`, `SQC_LDS_BANK_CONFLICT_sum`,
  `SQC_LDS_IDX_ACTIVE_sum`, `SQC_LDS_STORE_DWORDS_sum`, `SQC_LDS_LOAD_DWORDS_sum`,
  `SQ_INST_CYCLES_VMEM` and friends (raw `counters_pmc_perf_*.csv.gz`). Note the
  gfx12 name is `SQC_LDS_BANK_CONFLICT`, not `SQ_LDS_BANK_CONFLICT`.
- **Every one returns 0**, as do `GL1C_REQ_sum` and
  `GL2C_EA_RDREQ_DRAM_32B_sum`. LDS bank-conflict cycles, LDS load dwords and
  VMEM instructions are all 0 in the collected data, not missing.
- **`--membw-analysis` (block 30)**: same zeros - LDS BW 0.00 B/s against a
  reported 8.15 TB/s peak, VMEM instructions 0.
- **`--pc-sampling` (block 21)**: rejected by the nightly too -
  "PC sampling method 'stochastic' is not supported on any of the agents on
  this system".
- **Direct nightly `rocprofv3` with the same counter names**: the counters are
  listed by `rocprofv3-avail`, but collection on the test binary aborts
  (SIGABRT) because the app loads the incomplete nightly rocBLAS/hipBLASLt
  tree ("Cannot read .../rocblas/library/TensileLibrary.dat for GPU arch
  gfx1201"). Even a minimal 3-counter pass dies the same way.

So there is no option on this system that captures LDS or VMEM activity for
gfx1201: the counters are defined and requested, and the hardware/driver
returns zero for them. Static SASS analysis remains the only working tool.
Useful reference data from the analysis: 32 LDS banks per CU, LDS allocation
17,408 B for the ldstile CTA, reported LDS bandwidth peak 8.15 TB/s.

## Batch 2i: rocprof-compute retry - same wall, all collection modes

- PC sampling retried through the nightly with the other method: `host_trap`
  is also rejected ("PC sampling method 'host_trap' is not supported on any
  of the agents on this system"). Both methods, both toolchains, same answer.
- Single-pass `--set mem_thruput` collection (a different code path from the
  multi-pass profile, includes LDS Bank Conflicts and LDS Bandwidth):
  completed and wrote data, 198 of 246 counter rows nonzero overall, but
  `SQC_LDS_BANK_CONFLICT_sum`, `SQC_LDS_LOAD_DWORDS_sum`,
  `SQC_LDS_STORE_DWORDS_sum`, `SQC_LDS_ATOMIC_DWORDS_sum`, `GL2C_HIT_sum` and
  `GL2C_MISS_sum` are all 0.

So LDS/VMEM activity cannot be captured on gfx1201 in any rocprof-compute
mode (multi-pass full profile, `--membw-analysis`, single-pass set), and PC
sampling is unsupported by both methods. Nothing further to try in this
tool; SASS analysis is the working path.

## Batch 2j: direct nightly rocprofv3 - runs now, LDS/VMEM still zero

With the rocblas Tensile data for gfx1200/gfx1201 in `.rocm-nightly/lib/rocblas/library/`,
and running the app with `LD_LIBRARY_PATH=/opt/rocm/lib` (so the app links the
system ROCm libraries while rocprofv3 loads its own tool library by
LD_PRELOAD), the nightly rocprofv3 collection completes instead of
aborting/segfaulting. The counter request was
`SQ_INSTS_LDS SQ_INSTS_WAVE32_LDS SQ_INSTS_VALU SQ_INSTS_VMEM SQ_INST_CYCLES_VMEM
SQC_LDS_BANK_CONFLICT SQC_LDS_IDX_ACTIVE TA_BUFFER_LOAD_WAVEFRONTS_sum
SQ_WAIT_ANY SQ_INSTS_FLAT` + `SQ_BUSY_CYCLES GRBM_GUI_ACTIVE`.

- `SQ_INSTS_VMEM` is not a valid gfx12 counter (reported missing by the tool).
- Every other requested SQ/LDS counter is accepted but reads **0** for the
  ldstile kernel: SQ_INSTS_LDS, SQ_INSTS_WAVE32_LDS, SQ_INSTS_VALU,
  SQ_INST_CYCLES_VMEM, SQC_LDS_BANK_CONFLICT, SQC_LDS_IDX_ACTIVE,
  TA_BUFFER_LOAD_WAVEFRONTS_sum, SQ_WAIT_ANY, SQ_INSTS_FLAT.
- Only the cycle counters are nonzero: GRBM_GUI_ACTIVE ~29.6-29.8M and
  SQ_BUSY_CYCLES ~943-949M per dispatch (ratio ~31.8, i.e. ~12% of 256 SQs
  busy on average - consistent with the rocprof-compute read).

So the final answer stands with every tool and every mode tried: the gfx12
driver on this system returns zero for SQ instruction, LDS and VMEM counters.
There is nothing more to collect here; SASS analysis is the only working
attribution path.

## Batch 2k: Radeon GPU Analyzer - static only, corroborates the footprint

`/opt/radeon-gpu-profiler/rga` 2.15 (`/usr/sbin/rga` is an unrelated
ripgrep-all). It supports OpenCL/OpenGL/Vulkan plus binary analysis; its
binary-analysis mode (`-s bin --co <hsaco>`) accepts grim's JIT code object
for gfx1201 and emits ISA + per-kernel stats. For
`grim_fused_dequant_gemm_iq2s_ldstile`: USED_LDS_BYTES 17,408, USED_VGPRs 32,
USED_SGPRs 32 (of 106), no VGPR/SGPR spills, ISA size 2,148 B - the same
footprint rocprof reported, from an independent tool.

But RGA is a compiler/code analysis tool: it has no runtime counters, no
stall attribution and no LDS/VMEM activity data. It cannot answer the
limiter question; the SASS reading already recorded in batch 2e remains the
attribution. Only the ldstile ISA/stats pair is kept (rga_out/), not the
1,426 other kernels it dumped.

---

# Batch 3: u4-lane mid-M (quest Q9)

Harness: `u4_lane_mid_m_bench`, N=16384, K=4096, gfx1201, TF/s. Weights go
through the real WhiteCrow requant (`u4_lane_weights`) and activations
through `grim_quantize_u4_group128`, at every M - production only selects
u4 lanes for m<=4 (and gfx12 m<=8 bypasses them), so M=8..64 had no data.
Prototype kernels added (`GRIM_W4A4_ROWS_KERNEL` in `dot_gemv.rs`):
`grim_dot8_w4a4_gemv_rows_r4` and `_r8`, driven by
`launch_dot8_w4a4_gemv_rows_proto_for_ab`.

| format | M | u4 r1 | u4 r2 | u4 r4 | u4 r8 | dot4 |
|---|---|---|---|---|---|---|
| q4k | 1 | 4.72 | - | - | - | 1.70 |
| q4k | 8 | 6.87 | **12.82** | 11.08 | 6.75 | 4.43 |
| q4k | 32 | 8.81 | 15.61 | **12.77** | 9.18 | 11.84 |
| q4k | 64 | 8.90 | 17.24 | **22.57** | 18.32 | 19.20 |
| q5k | 8 | 6.87 | **12.83** | 11.05 | 6.77 | 2.05 |
| q5k | 32 | 8.17 | 17.40 | **18.42** | 13.25 | 12.28 |
| q5k | 64 | 8.67 | 17.73 | **23.81** | 18.96 | 21.46 |
| q6k | 8 | 6.89 | 13.28 | **16.25** | 9.29 | 0.44 |
| q6k | 32 | 8.12 | 17.57 | **22.86** | 15.99 | 0.47 |
| q6k | 64 | 8.62 | 17.71 | **23.66** | 18.90 | 0.47 |

(M=1/2/4 cells are in the run log; r2 is the shipped kernel.)

Parity: r4 and r8 are **bit-identical to the shipped r2 kernel** (maxabs 0.0)
for q4k/q5k/q6k at M=8.

## Conclusions

1. **u4-lane beats dot4 by 2-50x at mid-M**, and the gap grows with M for
   Q6_K (0.44 -> 0.47 TF/s dot4 vs 13-24 TF/s u4). At M=64 the current
   dispatch uses dot4 for m>4 and leaves a 50x gap on Q6_K.
2. **The best row count depends on M**: r2 wins for M<=16, r4 wins for
   M>=32 (up to 2x over r2 at M=64), r8 never wins - the same register/
   occupancy cliff the legacy bakeoff saw at r8 on gfx1201. A production row
   selector would be `m <= 16 ? 2 : 4`.
3. The u4-lane path reaches 23.7 TF/s at M=64, ~1.2x the dot4 best and 40%
   of the card's FP32 VALU roofline (18.66 TFLOPS scalar / higher for dot).

---

# Batch 4: MMA-operand permutation cost (quest Q10, cost side)

The one-time weight permutation that already exists is the WhiteCrow requant
(`u4_lane_weights`). Timed at [16384, 4096] on gfx1201 (cache-miss call):

| format | convert ms (once per tensor) | saved per call at M=8 (dot4 - u4_r4) | payback |
|---|---|---|---|
| q4k | 6.78 | 0.16 | ~43 calls |
| q5k | 5.18 | 0.44 | ~12 calls |
| q6k | 5.42 | 2.35 | ~2.3 calls |

At M=64 the payback is 0.3-2 calls for all three (the per-call saving is
2.4-17.9 ms). So a one-time operand permutation is cheap relative to the GEMM
it accelerates: it is amortized within a handful of decode calls for Q6_K and
within a few dozen for Q4_K, and essentially immediately at prefill M.

Still open for Q10: a NEW permutation kernel that targets the exact WMMA
fragment layout (not the GEMV u4 layout) with r1/r2/r4/r8 row variants, and
the GEMM gain table for it - in particular whether `V_WMMA_I32_16X16X32_IU4`
(half the MMA instructions) is worth a dedicated operand layout.

## Batch 5: MMA-operand permutation with r1/r2/r4/r8 + GEMM gain table (quest Q10)

Prototype: `mma_operand_permute.hip` (standalone, hipcc). The exact fragment
layout is derived from rocWMMA itself: `permute_r{1,2,4,8}` stages B in LDS,
runs `load_matrix_sync` into a `matrix_b` int8 fragment and writes the raw
per-lane words to a permuted buffer indexed `[n_tile][k_tile][lane][word]`.
`gemm_perm_r{1,2,4,8}` loads those words straight into the fragment and runs
`mma_sync` for R A-tiles; `gemm_base_r{1,2,4,8}` is the staged baseline
(LDS + barrier + `load_matrix_sync` per k-tile). All GEMMs are checked
against an exact CPU integer reference.

Correctness: all 8 GEMMs maxabs 0 vs the integer reference.

Timing (M=128, N=8192, K=4096, gfx1201):

| R | baseline ms (TF/s) | permuted ms (TF/s) | gain |
|---|---|---|---|
| 1 | 6.906 (1.24) | 0.116 (74.30) | 59.7x |
| 2 | 2.188 (3.93) | 0.111 (77.44) | 19.7x |
| 4 | 1.399 (6.14) | 0.121 (71.22) | 11.6x |
| 8 | 1.221 (7.03) | 0.118 (72.58) | 10.3x |

Permutation cost over the whole bank: 0.49 / 0.28 / 0.16 / 0.11 ms (r1..r8) -
it pays for itself in about one GEMM call at r8.

Reading the gain honestly: the baseline carries an LDS staging pass and two
barriers per k-tile, so the 10-60x is mostly "no staging/barriers in the hot
loop", not the layout alone. The permuted consumer is FLAT at 71-77 TF/s
across R: once B is a plain register load, B-fragment reuse no longer
matters. The baseline improves with R (1.24 -> 7.03) because staging is
amortized. The layout's value is that it removes the per-tile unpack entirely,
and it is cheap to build (0.1-0.5 ms once).

### V_WMMA_I32_16X16X32_IU4: does it justify a dedicated layout?

Probe: `fragment<matrix_a/matrix_b, 16,16,32, int8_t>` + `mma_sync` compiles,
but the emitted gfx1201 assembly contains only `v_wmma_i32_16x16x16_iu8` (32
across the probe file) and zero `v_wmma_i32_16x16x32_iu4`: rocWMMA decomposes
K=32 int8 into two K=16 IU8 steps. The native IU4 K=32 instruction is not
reachable through rocWMMA at all - using it needs raw builtins plus a
hand-derived 4-bit operand layout (8 nibbles/word, per-operand signedness).
Verdict: not justified as a next step on the IU8 path; it is a separate
research item whose payoff is bounded by the MMA-issue share (the permuted
consumer already runs at 74 TF/s, i.e. it is not MMA-issue-starved at these
shapes).

---

# Batch 6: hv row-sharing ported to IQ4_NL and Q4_K (quest Q11)

In-tree harness: `rows_hv_port_bench` (IQ4_NL) and `rows_hv_q4k_bench` (Q4_K),
N=16384, K=4096, gfx1201, TF/s. The `GRIM_ROWS_HV_KERNEL` structure (lane =
one 32-weight sub-block, slot strides 256-weight super-blocks, 4 columns per
wave, R rows per CTA) was ported by swapping only the B decode:

- `GRIM_ROWS_HV_IQ4NL_KERNEL`: 18 B / 32 weights, one f16 scale per block
  (no per-sub scale). 3 kernels (hv2/4/8).
- `GRIM_ROWS_HV_Q4K_KERNEL`: 144 B super-block, 6-bit scale AND min per
  sub-block, additive-min term. 3 kernels (hv2/4/8).

Both driven by `launch_dot4_{iq4nl,q4k}_q81_gemv_rows_hv_proto_for_ab`.

IQ4_NL (baseline = shipped rows_r2):

| M | rows_r2 | hv2 | hv4 | hv8 |
|---|---|---|---|---|
| 2 | **5.37** (756 GB/s) | 3.95 | 4.89 | 4.81 |
| 4 | 7.11 | 7.84 | **11.74** (826) | 10.99 |
| 8 | 9.45 | 9.78 | 12.65 | **16.12** (567) |

Q4_K (baseline = shipped rows_r4):

| M | rows_r4 | hv2 | hv4 | hv8 |
|---|---|---|---|---|
| 2 | 5.20 | 3.04 | **6.02** (846) | 5.40 |
| 4 | **10.88** | 6.84 | 9.98 | 9.71 |
| 8 | 11.96 | 8.33 | 10.84 | **13.28** (467) |

Parity at M=8:
- IQ4_NL hv2/4/8 vs rows_r2: **bitwise identical** (maxabs 0.0).
- Q4_K hv2/4/8 vs rows_r4: maxrel **1.4e-6** (f32 reassociation only). The
  first version read the f16-rounded Q8_1 sum field for the min term and was
  3.8e-3 off; computing the exact integer sum of the int8 activation codes
  fixed it to 1.4e-6, at ~10-15% timing cost. The exact sum is the more
  accurate formulation.

## Conclusions

1. **IQ4_NL gains the most**: hv4 at M=4 (+65%) and hv8 at M=8 (+71%) over
   the only shipped row kernel; rows_r2 still wins at M=2.
2. **Q4_K gains little**: hv4 wins only at M=2 (+16%) and hv8 only at M=8
   (+11%); rows_r4 remains best at M=4. Q4_K's existing rows kernels already
   cover this ground.
3. The row count that wins tracks M (hv2 for M=2, hv4 for M=4, hv8 for M=8) -
   the same pattern as the u4-lane batch, and again r8 is not universally
   best.
4. A Q4_K-specific trap worth remembering: the Q8_1 block carries an
   f16-rounded code sum; for formats with an additive min, using it costs
   ~3.8e-3 relative accuracy. Recompute the exact sum from the codes.

---

# Batch 7: IQ1 tiled geometry fixed (Q5) and Q8_0 routing threshold fixed (Q4)

## Q5: the prompt-tiled IQ1_S kernel was mis-launched

`launch_fused_dequant_gemm_iq1s_tiled` used TILE_M=64 for its grid while the
kernel's own `GRIM_IQ1S_TILE_M` is 16, so grid.y advanced 64 rows per block
against a kernel that advances 16, with a 1024-thread block for a 256-thread
design. Fixed to TILE_M=16, TILE_N=16 (256 threads), matching the kernel.

| M | before fix TF/s | after fix TF/s | coverage before | coverage after |
|---|---|---|---|---|
| 16 | 0.58 | 0.87 | ok | ok |
| 64 | 0.71 | 0.90 | ok | ok |
| 128 | 0.76 | 0.91 | **48/128 rows never written** | 0/128 diverge |
| 256 | 0.81 | 0.92 | rows 112..255 never written | checksums match grouped |

The kernel is now correct at every M and 1.1-1.5x faster, but it still LOSES
to the grouped kernel (0.92 vs 1.39 TF/s at M=256): the earlier
"measured-neutral" verdict was based on a kernel doing 4x redundant work, and
the honest verdict after the fix is 0.66x - prompt tiling does not pay for
this kernel. It stays opt-in (`GRIM_IQ_TILED_M_MIN`).

## Q4: Q8_0 prefill routing kept M=8..64 on a 13x slower kernel

A/B through `quantized_matmul` with `GRIM_PREFILL_DOT4_M_MAX` (gfx1201,
N=16384, K=4096), TF/s:

| M | dot4 GEMV (old default) | WMMA | winner |
|---|---|---|---|
| 1 | 2.34 | 0.55 | dot4 4.3x |
| 2 | 2.88 | 1.36 | dot4 2.1x |
| 4 | 3.08 | 2.68 | dot4 1.15x |
| 8 | 3.07 | 5.17 | WMMA 1.68x |
| 64 | 3.08 | 41.08 | WMMA 13.3x |
| 256 | 40.7 | 40.9 | tie |

The default threshold was 64 (`mod.rs:1844`), so M=8..64 ran the GEMV at
~3 TF/s instead of the 5-41 TF/s WMMA path. Changed the Q8_0 arm's default to
4 (`GRIM_PREFILL_DOT4_M_MAX` still overrides). Verified: M=8 now routes to
`grim_wmma_fused_dequant_q8_0` at 4.80 TF/s, M<=4 stays dot4, M=64 is 41.4.

## Batch 7b: Q2_K (Q3) and IQ4_NL routing (Q6)

Q3 - Q2_K: the group-hoisted kernel was measured at the same shapes as the
production route (`q2k_prefill_ab`): 0.092 / 0.099 / 0.119 TF/s at
M=64/128/256, versus 7.05 / ~6 / 5.47 for the `wmma_fused_dequant_q2k` route
the dispatch already picks. The grouped kernel is 50-60x WORSE, so it is not
the amortizing variant Q3 hoped for; the existing route is the best kernel
available in-tree and the slow decline with M (7.05 -> 5.47) remains
unexplained but has no competing candidate. Q3 closed: no better variant
found among existing kernels.

Q6 - IQ4_NL: `mmq_auto_preferred(IQ4NL)` was `false`, so even with
`GRIM_IQ_MMQ_PREFILL=1` the engine was never consulted for this format.
Flipped to `true` (its only consumer is try_mmq_prefill at m >= 64).
Verified through `quantized_matmul` with the env on:
- m=64:  route grim_mmq_iq4nl_wmma_64x128, 13.49 TF/s (was 0.038 fused)
- m=256: route grim_mmq_iq4nl_wmma_128x128, 26.40 TF/s (was 0.055 fused)
- m<=8 unchanged (dot4 rows_r2, 7.86 TF/s at m=8) - the decode path does not
  consult this preference.

## Batch 8: IQ1_S backward N-split (quest Q7)

The shipped backward kernel is latency-bound at low M: one thread per
(row, k) output and each walks the whole N reduction, so M=1 launches only
K threads and time stays flat while M grows. Prototype: the same kernel with
the N reduction split across `blockIdx.z` chunks
(`grim_fused_dequant_backward_gemm_iq1s_split{1,2,4,8}`), split>1 summing
chunks with atomicAdd (dX zeroed first), split=1 the plain-store control.

N=K=4096, TF/s:

| M | split1 | split2 | split4 | split8 | split8 speedup |
|---|---|---|---|---|---|
| 1 | 0.029 | 0.052 | 0.110 | 0.225 | **7.8x** |
| 2 | 0.059 | 0.116 | 0.232 | 0.416 | **7.1x** |
| 4 | 0.118 | 0.234 | 0.420 | 0.427 | 3.6x |
| 8 | 0.240 | 0.400 | 0.426 | 0.437 | 1.8x |
| 16 | 0.374 | 0.420 | 0.438 | 0.450 | 1.2x |
| 32 | 0.412 | 0.450 | 0.464 | 0.475 | 1.15x |

Correctness: split8 vs split1 maxrel 2.4e-6 to 3.4e-6 (atomic summation
order only).

Conclusion: the flat-in-M curve was occupancy, not bandwidth - splitting the
reduction 8 ways removes it, 7.8x at M=1 and converging to parity by M=16
where the original already saturates. A production version should pick the
split by M (e.g. split 8 for M<=8, 1 above), and the atomic accumulation
needs the zeroed-dX contract (or a two-stage reduction) to be wired safely.
