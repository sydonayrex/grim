# PLAN A - Packed verify attention

Status: proposed (approved 2026-12-11). Companion plans: PLAN-kernel-2026-transfers-kvq-gain.md,
PLAN-kernel-2026-transfers-r8-occupancy.md.
Research corpus: old/kernchuckles/{RESEARCH,SYNTHESIS,GRIM-REVIEW}.md (sources [A#]/[B#] below).

## Goal
At MTP verify windows m=2..4 (Q8_1 KV default), read each KV tile once per CTA and keep the
window on the decode path; remove the silent row-drop in the KVQ decode kernel.

## Evidence
- UltraQuant on MI355X [B1]: query widths 2-8 in one four-wave pass, one KV-tile read per
  verify; per-token launches lost 15-19%; query-rotation hoisting was ~13% of verify time.
- Audit (this session, file:line in the plan steps): `grim_qkv_attention_dev_q81_gqa_splitk`
  shares 12 (row,head) slots per CTA (`MAX_Q_PER_WAVE=3`, 4 waves) but
  `grid.z = ceil(q_per_kv*seq_len/12)` re-reads the KV range per tile (m=3/4 -> 2 reads at
  q_per_kv=6); eager m=4 misses the `seq_len<=3` gate (`attention_ops.rs:2451-2468`) and runs
  scalar per-row; `k8v4_gqa_splitk` hardcodes `grid.z=1` (`qkv_attention.rs:13906-13909`);
  KVQ decode has no row dimension and writes only row 0 while `qwen35.rs:9118` allocates
  `[seq_len, ...]`.

## A1. Route instrumentation + audit test
Files: attention launchers in `crates/grim-backend-rocm/src/device/attention/*.rs`;
new `crates/grim-backend-rocm/tests/attention_route_audit.rs`.

Steps:
1. Write the failing test: for m=2,3,4, eager and at graph CAPTURE, snapshot
   `kernel_route_snapshot()` and assert the serving kernel. Today no attention launcher
   records a route, so the snapshot is empty -> test fails.
2. Add explicit `record_kernel_route` (`kernel_infra.rs`) calls to the candidate launchers:
   q81_gqa_splitk, q81_splitk, k8v4_gqa_splitk, q81kv, kvq_lloyd.
3. Re-run: expected PASS with e.g. m=4 eager naming the scalar kernel (the defect A2/A3
   fix). Assert at capture time only - replay executes no host launches.

## A2. 8-wave row sharing (24 slots/CTA)
Files: `crates/grim-backend-rocm/src/kernels/qkv_attention.rs` (q81_gqa_splitk, :5414
region); launchers at `:16305` (eager), `:14202` (graph).

Steps:
1. Block 128 -> 256 threads, `MAX_Q_PER_WAVE` stays 3 (24 slots). Respect the 2026-12-08
   note at `:5296` ("raising to 5 regressed M=1/M=2"): no per-thread register increase.
2. Rewrite the LDS load mapping as a uniform strided loop:
   `for (int ld = tid; ld < JT*32; ld += 256) { int ld_t = ld >> 5; int ld_v = (ld & 31) * 8; ... }`.
   Honest note: with `JT*32 = 128` loads, threads with `tid >= 128` execute zero iterations;
   the loop stays uniform and every `__syncthreads()` is uniform across all 256 threads.
3. Update the query stride `4 * MAX_Q_PER_WAVE` -> `8 *` at `:5323`/`:5393` and the `grid.z`
   formulas at `:16305`/`:14202`.
4. Write the NEW kernel-level parity test (none exists for gqa_splitk): m=1..4 vs the per-row
   `grim_qkv_attention_q81kv` oracle. Pre-register the tolerance by copying the existing
   model-logit bound `max_diff > 1e-2` from `qwen35_m_row_parity.rs` verbatim - it is a
   model-logit bound reused as a conservative upper bound, not a measured attention bound -
   and assert the oracle output is finite and nonzero so a broken oracle cannot pass.
5. Interleaved round-robin timing at >= 32k context vs the current kernel; accept only on a
   measured win.

## A3. Eager gate `seq_len<=3` -> `<=8`
Files: `attention_ops.rs:2451-2468`.
Steps: independent of A2; justified by the graph gate already being 8 and split-K scratch
pre-sized for 8 rows (`qkv_attention.rs:15949`). Run eager m=4..8 parity vs per-row before
flipping, then flip.

## A4. k8v4 `grid.z`
Files: `qkv_attention.rs:13906-13909` and the Quest sparse twin at `:13895`.
Steps: pass `ceil(q_per_kv*seq_len/12)` (or /24 after A2) instead of 1 in both launchers; add
a graph/batch parity test at m=4 (eager k8v4 decode is seq_len<=2, so the graph path with
batch>=3 is where the dropped rows bite).

## A5. KVQ Lloyd flash-decode row loop
Files: `crates/grim-backend-rocm/src/kernels/kv_lloyd_attention.rs:166-238`;
`crates/grim-backend-rocm/tests/kvq_rocm_decode_graph_e2e.rs`.
Steps:
1. Keep grid `(num_heads)`; loop rows inside the KV loop: unpack each K/V tile once, then
   per-row online-softmax state.
2. `MAX_ROWS = 8` compile-time state (`m_acc`, `l_acc`, `o_val` scalars per thread per row
   = 24 regs; `q_val[8]` = 8 regs) with a LOUD runtime guard `rows <= 8` matching A3's cap -
   no silent drop.
3. Per-row Q rotation by sequential reuse of the single shared buffer:
   `for r in 0..rows { load q[(r*nh+h)*hd+tid]; fwht_lds; q_val[r] = q_rot[tid]; }`.
4. Extend `kvq_rocm_decode_graph_e2e.rs` from seq_len=1 to seq_len=2 with distinct rows;
   require graph replay bit-exact vs eager. A fail-loud guard replaces the loop only if it
   cannot be captured.

## Gates
Route audit test; new gqa_splitk parity test at the pre-registered bound; eager m=4..8 parity;
k8v4 graph parity at m=4; KVQ graph replay bit-exact at seq_len=2; interleaved timing; both
cards (gfx1201 + gfx1200).

## Risks
- 256-thread block changes LDS loader mapping and three hardcoded 4-wave strides; all are
  enumerated in A2 and must land together.
- Split-K combine order differs from per-row reduction: bit-exactness is not claimed for A2;
  the pre-registered upper bound is.
- The two M=1 launches at m=2 are a documented numerics invariant (decode_graph.rs:4597-4609)
  and are NOT changed by this plan.

## Implementation log (2026-12-11)

- A1 DONE, premise corrected: attention launches through `launch_compute_kernel`
  already record routes (kernel_infra.rs:1249/1347/1551), so no launcher edits were
  needed for the five arms; only the KVQ raw launch got an explicit
  `record_kernel_route("grim_kvq_lloyd_flash_decode")`.
  New test: crates/grim-backend-rocm/tests/attention_route_audit.rs.
- A3 DONE: eager `q81_gqa_splitk_ok` cap seq_len<=3 -> <=8 (attention_ops.rs).
  Route audit shows m=2/3/4/8 all on grim_qkv_attention_dev_q81_gqa_splitk.
- A4 DONE (launcher only): k8v4 dense + Quest-sparse `grid.z` now
  `ceil(q_per_kv*seq_len/12)` instead of 1. Numeric m=4 graph parity harness for
  k8v4 is still MISSING (no k8v4 kernel parity test exists to extend).
- A2 DONE: q81 gqa kernel 8 waves / 24 slots (qi = blockIdx.z*(8*MAX_Q_PER_WAVE)
  + wave + m*8), both launchers 256 threads and grid.z /24. f16 twin untouched.
  Parity vs per-row oracle: 7.5e-8 (gate 1e-4). Timing m=4 kv=32768: 894.2 ->
  868.6 us (2.9%).
- A5 DONE for correctness: row groups of 8 with shared KV read, per-row causal
  limit (q_hi), group loop covers prefill-scale rows (no loud guard needed).
  Oracle test kvq_rocm_multi_row_causal_limit: rows=9 (one full group + tail)
  bitwise equals per-row references at total=8+r. FOLLOW-UP not done: wave-shuffle
  reduction to cut the per-row reduction cost (measure first).
- Regression: kv_dequant_attention_gpu, paged_attention_quant, hybrid_attention,
  kvq_rocm_oracle_and_mutants, kvq_rocm_decode_graph_e2e all green on gfx1201.
- A4 numeric harness VERIFIED (2026-12-11): `tests/k8v4_row_parity.rs` (m=4, hd=256,
  kv_seq_len=64, graph launcher) passes in BOTH arms - dense, and Quest BC=32 sparse with
  `GRIM_SPARSE_DECODE_PCT=50` (the sparse path is chosen when pct>0 and head_dim==256).
  The harness compares every row of an m-row launch against a 1-row launch bitwise and
  asserts the output is nonzero and finite.
- A5 wave-shuffle reduction follow-up: DEFERRED, not measured. "Measure first" needs
  attribution the box cannot give: PC sampling is unsupported on gfx1201/gfx1200 and
  hardware counters are rejected on gfx1201 (only SQ_WAVES/GRBM_COUNT on gfx1200), so a
  black-box timing probe could not separate the per-row FWHT/reduction from the rest of the
  row work. Revisit with a working profiler or a dedicated rows-scaling probe.
