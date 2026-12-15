# Prototype quest: kernel spaces without proper amortization

Running list of kernel spaces where the 2026-12-13 benchmark pass
(`docs/quant_kernel_bench_2026-12-13.md`) found either **no kernel at all**
or a kernel whose cost does not amortize with M (time scales linearly or
worse while the weight read could be shared). Each item records the measured
evidence and the prototype that would settle it. Status is updated as
prototypes land.

| id | format(s) | evidence (gfx1201) | wanted | status |
|---|---|---|---|---|
| Q1 | Q4_0, Q4_1 (legacy block) | no fused decode or prefill kernel: `quantized_matmul` and `linear_decode_into` both reject them; only the MMQ engine serves them | mmqv / dot4 / dot8 / wmma prototypes at r1, r2, r4, r8 | **DONE** - `q4_legacy_bakeoff.hip` (32 kernels, see FINDINGS.md) |
| Q2 | IQ2_S, IQ2_XS, IQ2_XXS, IQ3_XXS | `_ldstile` fused prefill flat at ~3.4 TF/s from M=64 to 256 while f16-WMMA formats reach 20-25 TF/s | LDS-tiled variants with M amortization (or route to WMMA) | **limiter found** - tile/RP, WMMA, loop interchange, register blocking all ruled out (bitwise-identical variants). PC sampling unsupported here; SASS showed the runtime `do_norm` test re-evaluated per k element (~7 instructions/MAC). A no-norm prototype is 1.45-1.47x faster at M>=64 (4.9 vs 3.4 TF/s), bitwise-identical. Production fix: hoist the norm branch. Vectorized `DS_LOAD_B128`/`GLOBAL_LOAD_B128` loads were then tried and add only ~1% at M>=64 (6.5x slower until the LDS row stride was bank-padded), so Q2 stops at 4.9 TF/s with no cheap structural candidate left. See FINDINGS.md |
| Q3 | Q2_K | `wmma_fused_dequant_q2k` gets slower with M: 7.05 TF/s at M=64, 5.47 at M=256 | tiled/WMMA variant that amortizes | **closed (negative)** - the grouped kernel is 50-60x WORSE than the current wmma_fused route (0.09-0.12 vs 5.47-7.05 TF/s); no better in-tree variant exists. See FINDINGS batch 7b |
| Q4 | Q8_0 | at M=64 the dispatch keeps the dot4 f32act GEMV (3.07 TF/s) while M=256 reaches WMMA i8 (40.8 TF/s) | routing fix or a 64-row WMMA arm | **fixed** - A/B at N=16384 K=4096: dot4 wins only at M<=4 (2.34/2.88/3.08 vs 0.55/1.36/2.68), WMMA wins at M=8+ (5.17 vs 3.07) and M=64 (41.1 vs 3.08). Default threshold changed 64 -> 4 in the Q8_0 arm. See FINDINGS batch 7 |
| Q5 | IQ1_S, IQ1_M | grouped scalar is the slowest prefill (0.8-1.4 TF/s at M=64..256); the MMQ engine is 36x faster but opt-in; the prompt-tiled kernel is launched with TILE_M=64 against a TILE_M=16 kernel (4x redundant rows AND rows > 80 never written) | correct the tiled geometry (or delete it), and/or a default-on engine route | **fixed** - launcher TILE_M 64 -> 16 matching the kernel: coverage now complete (0/128 rows diverge at M=128, checksums match grouped) and 1.1-1.5x faster, but still 0.66x the grouped kernel so prompt tiling does not pay. See FINDINGS batch 7 |
| Q6 | IQ4_NL | fused-dequant kernel is the slowest measured kernel (0.038 TF/s); MMQ reaches only 26.9 TF/s at M=512 | any amortizing prefill kernel | **fixed** - mmq_auto_preferred(IQ4NL) false -> true; with GRIM_IQ_MMQ_PREFILL=1 it now routes to the engine: 13.49 TF/s at M=64 and 26.40 at M=256 (was 0.038/0.055). See FINDINGS batch 7b |
| Q7 | IQ1_S, IQ1_M backward | flat ~1.14/1.40 ms for M=1..8 (latency-bound; throughput scales only with M) | tiled or K-split backward | **prototyped** - N-split backward (`..._iq1s_split{1,2,4,8}`): 7.8x at M=1, 7.1x at M=2, parity by M=16; parity 2.4-3.4e-6 vs split1. A production version should pick split by M and handle the atomic/zeroed-dX contract. See FINDINGS batch 8 |
| Q8 | IQ1_S/IQ1_M MMQ GEMV | unwired engine GEMV wins only at M=1 (1.26x for IQ1_S, 0.6x for IQ1_M) | none - data says do not wire it | **closed (negative)** |
| Q9 | Q4_K, Q5_K, Q6_K u4-lane | the W4A4 u4-lane decode is opt-in (`GRIM_DECODE_W4A4=1`) and only selected for m<=4 (bypassed on gfx12 m<=8); no measurement exists for mid-M (8..64), where the decode table shows the dot4 4row path at 4.28 TF/s (Q4_K M=8) | u4-lane kernels with R-row reuse for mid-M, plus a u4-lane vs dot4 table at M=8..64 | **prototyped** - added rows_r4/r8 (bit-identical to r2); measured at M=8..64: u4 beats dot4 by 2-50x, best row count is r2 for M<=16 and r4 for M>=32, r8 never wins. See FINDINGS batch 3 |
| Q10 | all KQuant (MMA operands) | every MMQ tile load unpacks the native block layout in the hot loop (`grim_mmq_unpack_*`), and the layouts disagree across kernels (IQ2XXS 66 B in storage vs 80 B in the engine) | one-time weight permutation kernels that repack into the exact WMMA operand layout (as WhiteCrow does for Q4_K), with r1/r2/r4/r8 row variants and a cost-vs-gain table (permutation time amortized over GEMM calls) | **prototyped** - `mma_operand_permute.hip`: permute_r1/r2/r4/r8 + gemm_perm vs gemm_base, all exact vs the integer reference; permuted consumer 71-77 TF/s vs 1.2-7.0 baseline (10-60x, mostly from dropping staging/barriers), permutation 0.11-0.49 ms once. Existing u4 permutation: 5.2-6.8 ms/tensor, pays back in 2-43 decode calls. K=32 IU4: rocWMMA decomposes it to 2x IU8 - native IU4 needs raw builtins + a hand-derived layout, so not justified yet. See FINDINGS batches 4-5 |
| Q11 | Q4_K, IQ4_NL mid-row decode | hv row-sharing kernels exist only for IQ4_XS; M=2 bandwidth 713 vs 466 vs 439 GB/s | port `GRIM_ROWS_HV_KERNEL` to q4k and iq4nl (hv2/hv4/hv8) and A/B at M=2..8 | **DONE** - 6 hv kernels ported (`GRIM_ROWS_HV_IQ4NL_KERNEL`, `GRIM_ROWS_HV_Q4K_KERNEL`). IQ4_NL: hv4 +65% at M=4, hv8 +71% at M=8 (bitwise). Q4_K: hv4 +16% at M=2, hv8 +11% at M=8 (1.4e-6). rows_r2/r4 still win at M=2/M=4. See FINDINGS batch 6 |

## Delivered prototype batch: legacy Q4_0/Q4_1 (Q1)

`q4_legacy_bakeoff.hip` generates, per format and method, four plain kernels:

- `proto_{q4_0,q4_1}_{mmqv,dot4,dot8,wmma}_r{1,2,4,8}`

Method definitions:

- **mmqv** - f32 weights and activations, one thread per output column, R
  activation rows per thread; the dequantized weight is reused R times. No
  repacking: reads the native GGUF block layout.
- **dot4** - int8 activations (per-32-block scale and code sum) x int8 weight
  codes, `sudot4`. Weights repacked once to signed int8 words.
- **dot8** - signed int4 activations x u4 weights, native `sudot8`
  (`V_DOT8_I32_IU4`) on gfx12, with the `udot8` decomposition elsewhere.
- **wmma** - f16 16x16x16 WMMA, f32 accumulate. The B (weight) tile is
  staged in LDS once per 32-block and reused across R 16-row A tiles, so its
  row axis counts 16-row tiles (benched at M=128, not M=8).

Every kernel is validated against two references: a dequantized f32 CPU
matvec, and for dot4/dot8 an exact integer reference built from the same
quantized codes and scales. A kernel that only matched the f32 reference
within a loose tolerance could hide an integer-dot bug; the integer gate
catches that (measured 3-4e-7 relative).

Build and run:

```sh
hipcc -O3 --offload-arch=gfx1201 --offload-arch=gfx1200 \
    q4_legacy_bakeoff.hip -o q4_legacy_bakeoff
HIP_VISIBLE_DEVICES=0 ./q4_legacy_bakeoff
```

## Adding to the quest

Add a row when a benchmark or a review finds a format/method cell that is
missing or does not amortize. Point at the measured number, say what the
prototype should vary, and keep the format/method/row-variant vocabulary of
`q4_legacy_bakeoff.hip` so the prototypes stay comparable.
