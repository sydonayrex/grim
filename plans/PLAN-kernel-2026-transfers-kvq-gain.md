# PLAN B - KVQ arena correctness + quality coverage + norm-preserving gain

Status: proposed (approved 2026-12-11). Companion plans: PLAN-kernel-2026-transfers-verify-attention.md,
PLAN-kernel-2026-transfers-r8-occupancy.md.
Research corpus: old/kernchuckles/{RESEARCH,SYNTHESIS,GRIM-REVIEW}.md (sources [A#]/[B#] below).

## Goal
Make KV4/5/6 arenas correct end-to-end, then A/B a norm-preserving gain against the current
least-squares gain on a real quality harness.

## Evidence
- Octave KV [B2]: least-squares scales shrank vectors ~3%, flattened softmax, 2-3x worse NLL
  at 380k; a norm-preserving scale was the fix.
- Audit (this session): `kvq_lloyd.rs:107-114` (kernel `:106-118`) stores the LS gain after
  RMS-normalized thresholds; `kv_quant_quality.rs:120` only loops f16/int8/q8_1; the pack
  kernel is launched only by tests; the arena append path has no KVQ branch
  (`qwen35.rs:9514-9517`).

## B1. KV4/5/6 arena append correctness
Files: `kv_lloyd_attention.rs` pack kernel; `qwen35.rs:9383-9599`; `qkv_attention.rs:183`.

Steps:
1. Pack kernel: keep the body, add `src_stride`; launch `grid = num_rows*nkv`,
   `row = blockIdx.x / nkv`, `head = blockIdx.x % nkv`;
   `src += row*src_stride + head*head_dim`; `dst += (row*nkv + head)*bs`. Both K and V are packed.
2. `arena_append_kv_rows`: KVQ branch writing `dst_off = row_off*nkv*block_bytes_for_dim(head_dim)`.
3. `bytes_per_elem`: keep 36/64 as a documented UPPER bound (exact at hd=64) and add
   `assert!(nkv*block_bytes_for_dim(hd) <= nkv*hd*bytes_per_elem)`. No API change (no
   grim-cli/grim-core churn for a ~9% accounting overestimate).
4. New test `crates/grim-models/transformer/tests/kvq_arena_append.rs`: two appends +
   truncation, per (row, head) arena bytes vs `quantize_row_d`. Cite
   `kvq_rocm_oracle_and_mutants.rs:157` for pack-kernel parity.

## B2. Quality coverage with pre-registered bars
Files: `crates/grim-models/transformer/tests/kv_quant_quality.rs`.

Steps: add KV4/5/6 to the format loop. Decision rule registered BEFORE the run: KV6 must hold
the existing 8-bit bar (top-1 >= 99%, mean KL <= 0.05); KV5 and KV4 must keep PPL increase
<= 1% and <= 3% respectively, else the format is marked not production-suitable and the
harness fails. Record the numbers.

## B3. Norm-preserving gain A/B
Files: `grim-kvquant/src/kvq_lloyd.rs` (new `quantize_block_np` beside `quantize_block`);
`kv_lloyd_attention.rs` pack kernel gets an int `norm_preserve` arg (capture-safe).

Steps:
1. Gain `d = ||x|| / ||l||`; the guarantee is `||xhat|| = ||x||` (in general
   `<x,xhat> = (||x||/||l||)<x,l> <= ||x||^2` - only `l` parallel to `x` makes it equality).
2. A/B on the B2 harness. Pre-registered margin: promote only if mean KL drops >= 5% OR PPL
   drops >= 0.5% at the long-context window; on a null result DELETE the variant, the flag
   and the kernel arg, keep least-squares.
3. Out of scope, recorded as follow-ups: per-64-dim scales, Kv3 format (both need B3's
   result first).

## Gates
`kvq_rocm_oracle_and_mutants` pack parity; `kvq_rocm_decode_graph_e2e`; new `kvq_arena_append`;
the B2 bars.

## Risks
- The pack kernel's launch shape changes (per (row, head)); the KVQ append path is currently
  latent, so regressions show up only through the new arena test - that test is mandatory.
- Quality bars are pre-registered to keep the A/B from fitting its own tolerance.

## Implementation log (2026-12-11)

- **B1 DONE** (audited against the code: steps 1-2 were already in the tree). The pack
  kernel and launcher carry `src_stride` + `nkv`, launch one block per (row, head), address
  `src[row*src_stride + head*head_dim]` -> `dst[(row*nkv + head)*bs]`, and pack BOTH K and V.
  `arena_append_kv_rows` has the KVQ branch at `row_off*nkv*bs`, now expressed through the
  named `kvq_arena_append_off`.
  `bytes_per_elem`: the KVQ rows are documented as an UPPER bound (exact at hd=64); the
  bound is already pinned by `kvq_reservation_covers_block_bytes` at hd 64/128/256, so no
  duplicate assert was added.
  Test deviation: `arena_append_kv_rows` is private, so the gate is the in-file unit test
  `qwen35::kvq_arena_append_tests::kvq_arena_append_rows_are_independent` instead of
  `tests/kvq_arena_append.rs`: append rows 0..2, append row 2, rewrite row 2, then assert
  (a) earlier rows are byte-unchanged, (b) a fresh one-row arena is the byte oracle for the
  rewritten row, (c) each head block equals a single-head append of that head's source.
  "Truncation" is exercised as a rewrite of the last row (the arena has no truncate API).
- **B2 DONE (coverage + numbers; KV4 blocked).** The harness already loops
  `kv6/kv5/kv4` and carries the pre-registered bars. Measured on Qwen3.5-9B Q4_K_M,
  192 positions, eager (`GRIM_DECODE_GRAPH=0`):
  - kv6: top-1 100.00%, mean KL 0.0000, p99 KL 0.0001, PPL 11162.268 vs f16 11162.246
    (+0.0002%) -> 8-bit bar MET.
  - kv5: top-1 100.00%, mean KL 0.0001, p99 KL 0.0003, PPL 11163.013 (+0.007%) -> <=1% bar MET.
  - kv4: DOES NOT RUN - `hipModuleLoad(kvq_lloyd) failed: 209` on the first forward.
    Reproduced in a fresh run with kv4 FIRST in the loop, so it is KV4-specific and not an
    accumulated module/order artifact. Marked NOT production-suitable. Caveat: the KVQ
    sources carry concurrent uncommitted work, so this may be transient.
  - Frontier: f16 2.000 B/el | int8 1.000 | q8_1 1.125 | k8v4 0.875 | kv6 0.812 | kv5 0.688.
- **B2 correction (same day): the "kv4 DOES NOT RUN" line above is WRONG.** With kv4 placed
  first it scored normally; the crash hits whichever format runs LAST in a multi-format
  process (`hipModuleLoad(kvq_lloyd) failed: 209`), i.e. an end-of-loop accumulation in the
  harness, not a KV format. KV4 measured against f16 (two-format run): top-1 100.00%,
  mean KL 0.0000, p99 KL 0.0003, PPL 11169.264 vs 11162.246 (+0.063%) -> the <=3% bar is
  MET. KV4 also passes both `kvq_rocm_decode_graph_e2e` tests when pinned to Kv4. Open
  harness defect: print per-format metrics before failing so one bad arm cannot erase the
  rest.
- **B3 DONE - NULL, variant deleted.** Norm-preserving gain `d = ||x||/||l||` was
  implemented in the pack kernel (carried in bit 0x100 of the `bits` argument so the kernel
  signature and the raw-launch test stay unchanged) plus `quantize_block_np` on the CPU, and
  A/B'd on the B2 harness (kv6/kv5; kv4 excluded because it cannot run):
  - kv6: mean KL 0.0000 -> 0.0000, PPL 11162.268 -> 11162.140 (-0.0011%)
  - kv5: mean KL 0.0001 -> 0.0001, PPL 11163.013 -> 11162.416 (-0.0053%)
  The pre-registered margin (KL drops >= 5% OR PPL drops >= 0.5%) is not met - PPL moved
  0.005%, about 100x short. Per this plan's rule the variant, the flag and the kernel path
  were deleted; least-squares stays.
- Follow-ups recorded, out of scope: per-64-dim scales, Kv3 format.
