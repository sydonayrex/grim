# PLAN C - rows_r8 occupancy: register cap first, new kernel only if it loses

Status: CLOSED 2026-12-11 - null result on the occupancy lever; see "Outcome" at the end.
Do not retry C0-C4. Companion plans: PLAN-kernel-2026-transfers-verify-attention.md,
PLAN-kernel-2026-transfers-kvq-gain.md.
Research corpus: old/kernchuckles/{RESEARCH,SYNTHESIS,GRIM-REVIEW}.md (sources [A#]/[B#] below).

## Goal
Recover the fourth wave lost by rows_r8 (146 VGPR -> 3 waves/SIMD) - with the cheapest
experiment first.

## Evidence
- [A7] instruction wall: at the instruction wall the levers are occupancy/ILP and fewer
  instructions per memory access.
- Measured this session: r8 146 VGPR vs r4 112 (4 waves/SIMD); r8 still wins at m=6..16
  (e.g. m=8: 355 us vs r4 394; m=16: 658 vs 738) despite the occupancy loss.

## C0. Register-cap experiment on the EXISTING r8 (no new kernel)
Files: `crates/grim-backend-rocm/src/kernels/dot_gemv.rs` (r8 launch bounds);
`autotune.rs:166` (`max_registers` -> hiprtc `-maxrregcount`).

Steps:
1. Compile r8 with `__launch_bounds__(128, 2)` and with a `max_registers` cap that targets
   4 waves (<=128 VGPR).
2. Report VGPR AND spill counts via `llvm-objdump`/`llvm-readelf` on the hsaco path returned
   by `jit_compile_or_cache`, plus interleaved time at m=6..8.
3. Explicit stopping rule: the arm stops this plan only if it WINS the interleaved timing at
   m=6..8; spills are reported, not thresholded.

## C1. `rows_r8_c2` for IQ2_XXS (only if C0 loses)
Files: `crates/grim-backend-rocm/src/kernels/dot_gemv.rs`; launcher in
`crates/grim-backend-rocm/src/device/compute/dot_gemv.rs`.

Steps: halve columns per warp (raw_col[2], db_col[2], facc[8][2]); launcher
`grid_x = n.div_ceil(8)` (today div_ceil(16)).

## C2. Gate the c2 arm
Files: `crates/grim-backend-rocm/tests/iq2_variants_bench.rs` - add the arm to the EXISTING
scheme loop so NaN-initialized outputs and the production-dispatch check come for free; gate
bit-exact vs r8 and the existing 1e-4 tolerance vs base dot4.

## C3. Measure
Report VGPR + spills (roc-objdump) and interleaved round-robin time over the FULL m=6..16
range it would replace. Realistic target: <= 128 VGPR, and it must beat r4 at m=6..8 to matter.

## C4. Conditional ladder switch
Only if C2/C3 win: switch the m=6..16 ladder in the XXS master with a revert knob. XS/S c2
is out of scope unless C0/C1 justify it.

## Gates
C0 bakeoff (with spills reported); if C1 exists, bit-exact vs r8 and 1e-4 vs base;
interleaved timing m=6..16.

## Risks
- The register cap may spill enough to lose; that is a valid (cheap) answer and ends the plan.
- VGPR count alone does not capture the cost of a squeeze - spills must be reported with it.

## Outcome (2026-12-11) - CLOSED

C0 (register cap) and C1/C2 (`rows_r8_c2`) lost their timing arms; the m=6..16 ladder keeps
`rows_r8` (commit `26c46889`). The occupancy lever is falsified - do not retry it.

Corrected facts, verified statically (ISA, hsaco metadata, headers; no test run):
- RDNA4 ISA §3.3.2.1: 1536 VGPR/SIMD on these devices, 16-wave/SIMD cap, VGPR blocks of 16
  (24 on 1536 devices), 256 VGPR max per shader. The repo's calibrated model (`bde9ee0f`,
  corroborated `01005b91`) agrees (granule 8 calibrated against HIP).
- Cached hsaco (gfx1200 + gfx1201, wave32): `rows_r8` 146 VGPR / 144 B scratch, `rows_r4`
  112 / 80, `rows_r8_c2` 131 / 80. The "3 vs 4 waves/SIMD" above assumed ~512 VGPR/SIMD; the
  real counts are ~10 vs ~13 waves of a 16-wave cap. All 32 cached r8 builds are identical
  (146/144): the launch-bounds arms changed nothing.
- `max_registers` has no consumer (autotune.rs only: field, check, tests, comment). HIP maps
  the second launch-bounds argument to `amdgpu_waves_per_eu` (`amd_hip_runtime.h:144-151`),
  so `(128,2)` - and `(128,4)` - are non-binding at 146 VGPR; ~16 waves/EU (VGPR <= 96)
  would be needed to bind.
- Scratch is array-driven, not register pressure: 144 = 16 + 4*8*4, 80 = 16 + 4*4*4 =
  16 + 4*8*2 - i.e. `facc[rows][cols]` in private memory. Runtime-indexed sites in the r8
  kernel: `if (j >= active_cols) break;` and the write-back loops bounded by
  `active_rows`/`active_cols` (the main loops are already `#pragma unroll`).

One cheap follow-up worth an arm (new, not a retry): make the epilogue indices constant
(guarded fully-unrolled loops; drop the break - `db_col`/`raw_col` are already zeroed for
inactive columns), confirm `private_segment_fixed_size` drops toward ~16 B in the hsaco,
then interleave m=6..8 vs `rows_r8` (expect bit-exact). Gate: scratch drop AND a timing win;
otherwise stop.

**Follow-up arm executed 2026-12-11: PASS.** XXS r8 first (at that point XS/S r8 and r4/r5
still carried scratch). hsaco on gfx1201: `private_segment_fixed_size` 144 -> **0 B**, VGPR
146 -> 145, SGPR 47 -> 44. Interleaved min-of-4-rounds, IQ2_XXS K=5120 N=48640:
m=6 345.9 -> 251.8 us, m=7 354.6 -> 265.7, m=8 358.4 -> 267.4, m=16 712.0 -> 505.4
(-25..-29%); the untouched r4 control moved -1.5..-4.4% in the same two runs (clock drift).
Parity vs base dot4 max|d| = 0 at every m and the production route == rows_r8 at m=6..16
(`bench_iq2_row24_bakeoff`). The arrays really were the scratch; register pressure was not.

**Second pass 2026-12-11: the same two edits on every remaining IQ2 rows kernel (XXS r4/r5,
XS r4/r5/r8, S r4/r5/r8; r2 already had 0 scratch).** All IQ2 rows kernels now have
`private_segment_fixed_size` = 0 on gfx1201 (was 80 B at r4, 96 B at r5, 144 B at XS/S r8);
VGPR fell too (XXS r4 112 -> 92, XS r8 150 -> 148, S r8 152 -> 150). Interleaved min-of-4
rounds at m=6..16 across the three schemes: r4 -9..-27%, r5 -16..-25%, r8 -17..-27%; m=5 r5
and m=3..4 r4 (XS/S) also improved. The XXS block's m=2..5 rows drifted with clocks this run
(the untouched r2 control moved +38..+77% there) so only its m>=6 rows are trusted. Parity vs
base dot4 max|d| = 0 everywhere, the production route is green at every m, and the ladder is
unchanged (r2 m=2, r4 m=3..4, r5 m=5, r8 m=6..16).

**Third pass 2026-12-11: IQ3_XXS rows_r4 and the IQ4_XS row macros (r2/r8, hv2/hv4/hv8).**
IQ3_XXS r4 is the production arm for every m >= 3 and had no gate; new
`tests/iq3xxs_rows_r4_gate.rs` drives it (bit-exact vs base dot4, production route ==
rows_r4, interleaved timing). Scratch 80 B -> 0, VGPR 128 -> 92; m=3 248.2 -> 189.0 us,
m=4 224.7 -> 176.5, m=5 358.5 -> 296.2, m=7 326.1 -> 256.2 (-17..-24%). IQ4_XS: all five rows
kernels now at 0 scratch (hv8 and r8 were 144 B). The row break became a predicated guard,
not a clamp: a plain clamp regressed the m=2 r8 arm (0.969 -> 0.785) by running invalid
rows, the guard restores it (1.612). `dot4_kquant_grouped_parity::iq4xs_gemv_rows_parity_and_speed`
(bit-exact vs v8 at every shape) green: at k=5120 n=17408 m=8, r2/v8 1.271 -> 1.784 and
r8/v8 1.366 -> 3.386; at k=17408 n=5120 m=8, r8/v8 0.847 -> 2.070. hv4 shares the macro but
has no direct gate.
