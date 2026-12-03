# D_m2 per-op rowwise ablation (held-out PASSED — minimal set confirmed)

Status: **minimal set {alpha, out_proj, attn_out, attn_qkv} confirmed on held-out prompts.
Minimal set is byte-identical to the full master on held-out (no overfit). Hard gate
(zero flips >0.5) holds on both rows.** Caveat: the ROW0 <0.1 budget is exceeded by the
master itself on held-out (2/5) — see Held-out section. Not merged to `main`.

## What this measures

`d_m2_teacher_forced` runs, per prompt, a greedy M=1 reference and at every position
the M=2 verify window `[t-1, t]` from a snapshot of the same state. Row 1 of the window
(the bonus row, predicting the token after `t`) is compared against the M=1 logits at
`t+1`. Same tokens, same state — the losslessness question without sampling.

The rowwise verify path (`rowwise_op_enabled`, master `GRIM_KDA_STEP_WINDOW=1`) runs the
M=1 kernel once per row so the M=2 window reproduces M=1 bits. Each op can be forced
off (`GRIM_KDA_ROWWISE_<OP>=0`) to measure its contribution.

**Graph capture defaults rowwise ON** (`decode_graph.rs`: `rowwise = batch >= 2 &&
GRIM_KDA_ROWWISE_ATTN != 0`), independent of `GRIM_KDA_STEP_WINDOW`. Any comparison of
the graph M=2 path against a non-rowwise arm therefore needs an EXPLICIT off arm
(`GRIM_KDA_ROWWISE_ATTN=0`) and must show `rowwise launches = 0` in its log; otherwise
both arms are rowwise-on. (Learned 2026-12-03: a "rowwise off" CLI run was actually
on-vs-on and its bit-identical logits proved nothing.) `GRIM_KDA_ROWWISE_ATTN` is
Q8_1-only, so f32-KV runs cannot exercise rowwise attention at all.

Provenance: this is a code-level fact read from `decode_graph.rs` on `main` (2026-12-03),
not a speed or losslessness measurement. The D_m2 0.0 result with both flags is a
teacher-forced SNAPSHOT-state probe on the eager forward; it says nothing about
`graph_m2` end-to-end, where window-1 row 0 still differs from the MTP-off reference
(first divergent op: layer 3's full-attention block). Treat graph-path rowwise as
wired-but-unverified until that bisect finishes. No S claim is made here.

## Reproduce

- Branch: `wi2-verify-probes`
- Series commit: `de36c68a` + the `d_m2_teacher_forced.rs` gap-bucket enhancement in this commit
- Model: `/drive/bigfast/grim/models/qwen38-27b/Qwen3.8-27B-Q4_K_M.gguf`
- Binary: `target/release/deps/d_m2_teacher_forced-db238f3a19ee2fa3`
- Driver: `scripts/run_d_m2_ablation.sh` (mirrors `run_27b_probe.sh` hygiene: `ulimit -c 0`, single-run guard, git hash + full `GRIM_*` + VRAM before/after per run, no rebuild between runs)
- Prompts: the 5 diagnostic prompts hardcoded in the test (NOT held-out)

## Criteria (pre-declared, unchanged)

- Hard gate: **zero flips where the M=1 top-2 gap > 0.5** (both rows).
- Budget: **flip rate < 5% where the gap < 0.1** (both rows).
- Report max / mean / median |Δlogit| per row, flips split by gap bucket.

## Results (5 diagnostic prompts)

| config | GRIM_* env | ROW0 >0.5 | ROW1 >0.5 | ROW0 flips | ROW1 flips | verdict |
|---|---|---|---|---|---|---|
| master on (control) | `KDA_STEP_WINDOW=1` | 0/212 | 0/207 | 0 | 0 | PASS |
| all off (control) | `KDA_STEP_WINDOW=0` | 0/212 | 2/205 | 2 | 14 | FAIL (expected) |
| alpha off | `STEP_WINDOW=1 ROWWISE_ALPHA=0` | 2/212 | 0/200 | — | 4 | needed (ROW0) |
| out_proj off | `STEP_WINDOW=1 ROWWISE_OUT_PROJ=0` | 3/212 | 1/203 | — | 5 | needed |
| attn_out off | `STEP_WINDOW=1 ROWWISE_ATTN_OUT=0` | 3/212 | 1/200 | — | 8 | needed |
| attn_qkv off | `STEP_WINDOW=1 ROWWISE_ATTN_QKV=0` | 2/212 | 0/204 | — | 3 | needed (ROW0) |
| conv off | `STEP_WINDOW=1 ROWWISE_CONV=0` | 0/212 | 0/207 | 0 | 0 | not needed (bit-identical) |
| scan off | `STEP_WINDOW=1 ROWWISE_SCAN=0` | 0/212 | 0/207 | 0 | 0 | not needed (bit-identical) |
| **minimal set** | `STEP_WINDOW=1 ROWWISE_CONV=0 ROWWISE_SCAN=0` | 0/212 | 0/207 | 0 | 0 | PASS |

Add-one-in (all off + one on): attn_qkv alone = 7 flips (>0.5=1), insufficient;
conv alone = all_off (no effect); scan alone = all_off (no effect). conv/scan are
bit-identical either way, which is why they drop out.

## Candidate minimal set

`{alpha, out_proj, attn_out, attn_qkv}` — conv and scan excluded (bit-identical).
Byte cost per op not yet measured (the handoff's ~12.5% is full-master and unverified).
S for the minimal set not yet measured.

## Pending

- Held-out confirmation on 5+ new prompts (repetitive, long, 2 code, prose), written
  into the repo before running. If the minimal set is worse than the master on any
  held-out prompt, the ablation overfit the diagnostic set → fall back to master or add
  ops back one at a time.
- S for the minimal set: median over 3+ runs, no debug, penalty on, next to the master's S.
- Graph path wiring.

## Held-out (PASSED)

Prompts (text, tokenized via `GgufTokenizer`, selected `GRIM_D_M2_PROMPTS=heldout`):
repetitive / long(3034 tok) / code-refactor / tool-call-JSON / prose.

| config | ROW0 >0.5 | ROW1 >0.5 | ROW0 flips | ROW1 flips | ROW0 <0.1 | ROW1 <0.1 |
|---|---|---|---|---|---|---|
| full master | 0/209 | 0/202 | 3 | 1 | 2/5 | 0/4 |
| minimal set | 0/209 | 0/202 | 3 | 1 | 2/5 | 0/4 |

Minimal set == full master (byte-identical). Hard gate holds (0 flips >0.5, both rows).
Caveat: ROW0 <0.1 = 2/5 (40%) exceeds the 5% budget — but the MASTER has the same 2/5,
so it is not introduced by the minimal set. These are base-row (draft-verify) near-tie
flips at gap<0.1; the MTP bonus row (ROW1) is clean (0/4).

## Rowwise-attention experiment (CONFIRMED — attention was the long-context seed)

Env-gated `GRIM_KDA_ROWWISE_ATTN=1` (OFF by default; Q8_1 only). Keeps the batched KV
append; launches the existing M=1 Q8_1 attend kernel once per row with `kv_len=pos+1`
(row0, excludes row1's slot) and `pos+2` (row1). No per-row append / growth / eviction.

- Launch counter: 3760 windows, **all launches=2**, on full-attn layers 3,7,11,…; 0 when off.
- Bisect at pos 3045 (rowwise-attn ON): **all 64 layers bit-exact (|Δ|=0.0)** — layer 7
  collapsed, layers 8+ stayed 0.0 (no second seed).
- Held-out D_m2 (rowwise-attn ON): ROW0/ROW1 **max|Δ|=0.0, 0 flips, all buckets 0/0**
  (the ROW0 <0.1 budget that was 2/5 is now 0/5).
- No SIGABRT with `RUST_BACKTRACE=1` (loose-end self-abort did not recur; rc=0).
- Ablation redo (rowwise-attn ON, LOO each linear): alpha/out_proj/attn_out/attn_qkv
  each still produce >0.5 flips when off → all needed. Minimal set at long context =
  **{alpha, out_proj, attn_out, attn_qkv} + rowwise attention**; conv/scan bit-identical.

Shipping fix (next): match the 2-row kernel's reduction order (split-K / chunking) to the
M=1 tiling so row0 is bit-exact without two launches per full-attn layer. Do NOT ship the
rowwise-attention experiment itself (2 launches + per-row K/V re-read is costlier at long context).
## Buffer aliasing table (2026-12-03)

Post-replay reads of `DecodeGraphBuffers` fields are only layer-specific when the
entry is per-layer. Audited by dumping layers 0 and 3 in one M=2 run and comparing:

| buffer | per-layer? | evidence |
|---|---|---|
| `layer_input[l]` | YES | layer0 vs layer3 differ (max 23.0) |
| `layer_totals[l]` | YES | layer0=17 vs layer3=19 at window base 17 |
| `attn_kvlen_step0[l]` | YES (values equal by geometry, not aliasing) | both 18 at base 17 |
| `norm_buf[l]` | NO (shared scratch) | layer0 vs layer3 bit-identical |
| `attn_out_buf[l]` | NO (shared scratch) | layer0 vs layer3 bit-identical |
| `q_head_buf[l]` | NO (shared scratch) | layer0 vs layer3 bit-identical |
| `k_buf[l]` | NO (shared scratch) | layer0 vs layer3 bit-identical |
| `v_buf[l]` | NO (shared scratch) | layer0 vs layer3 bit-identical |

Consequence: any per-layer conclusion drawn from the shared-scratch buffers is void.
Only `layer_input` (and the KV length buffers) can be used as a per-layer oracle
until explicit per-layer copy nodes are added.

## Window-1 op bisect (2026-12-02) — seed is the KV arena, not an op

Per-layer copy nodes were added: `DecodeGraphBuffers::m2_dump` holds
`M2_DUMP_SLOTS = 9` `[batch, dump_w]` snapshots per layer, filled for layer 3 only
when `GRIM_M2_LAYER_DUMP` is set (copies are exact D2D, captured like any other
copy). Slot order: 0 norm out, 1 q pre-qk-norm, 2 q post-qk-norm, 3 q post-rope,
4 k post-qk-norm, 5 k post-rope, 6 v projection, 7 attention out (pre gate),
8 wo out. `GRIM_M2_ARENA_DUMP=1` additionally writes 64 KiB of the layer-3 K/V
arena as raw bytes.

Run pair: `GRIM_MTP=on` (window [7,8]) vs `GRIM_MTP=off` (M=1 reference at 7),
prompt "Explain how a transistor works.", `GRIM_KV_CACHE_LEN=65536` (Q8_1 arena),
same placement (32/32).

Row 0 (position 7), window base 7:

| slot | op | row0 vs M=1 |
|---|---|---|
| 0 | norm out | bit-identical |
| 1 | q pre-qk-norm | bit-identical |
| 2 | q post-qk-norm | bit-identical |
| 3 | q post-rope | bit-identical |
| 4 | k post-qk-norm | bit-identical |
| 5 | k post-rope | bit-identical |
| 6 | v projection | bit-identical |
| 7 | attention out (pre gate) | **FIRST DIVERGENCE** max 4.58 |
| 8 | wo out | max 0.78 |

So norm, QKV projections, per-head q/k norms, RoPE and the V projection are all
excluded; the divergence appears at the attention output even with rowwise
attention ON (log: `attn2 layer 3 rows=2 launches=2`). `attn_kvlen_step0[3]` = 8 in
both arms, so the kv_len is not the difference.

KV arena (layer 3, per-layer so post-replay read is valid), codes at 1152 B/slot:
only slot 1 differs between the arms (K 1058/1152 bytes, V 1075/1152); slots
0,2..7 are byte-identical, slot 8 is the expected row-1 append. Dequantized slot 1
has cos 0.64 vs the M=1 reference with near-equal norms (not garbage, not a RoPE
position shift: best delta 0 gives 0.64). Findings:

- deterministic: MTP-on reruns agree byte-for-byte; MTP-off reruns agree; the
  arms differ only at slot 1.
- not stale memory: `GRIM_POISON_ALLOC=nan` leaves slot 1 unchanged.
- not the nextn backfill: `GRIM_MTP_NEXTN_BACKFILL=0` leaves slot 1 unchanged.
- stable across steps within a run: slot 1 is the same at window bases 7, 9, 11.
- not allocation-dependent: `GRIM_KV_CACHE_LEN=8192` vs 65536 gives byte-identical
  slot 1 in the MTP-on arm (still different from MTP-off).
- not a RoPE position shift: per-head K norms at slot 1 differ between the arms
  (rope is norm-preserving per head), so the underlying pre-rope vector differs.
- the nextn block has its own KV cache (`Qwen35LayerCache`), not the main arenas,
  so the draft forward is not an arena writer.

Conclusion: the layer-3 attention divergence at window 1 is explained by the KV
arena content at prefill position 1 differing between the MTP-on and MTP-off
processes, not by the attention kernel or the rowwise set. The cross-run M=2 vs
M=1 comparison is therefore confounded at position 1 and cannot attribute the
window difference to the verify math. The M=2 window's own correctness needs a
same-state comparison (or the arena difference must be explained first).

Next discriminating steps:
1. Dump the arena right after prefill (before graph capture/replay) to confirm
   the difference predates the window.

Residual after the row-1 restore fix (both arms rerun with `3a23566c`): layer-3
Q/K/V projections, qk norms and RoPE are bit-identical, and the K/V CODE arenas
match for every slot the window reads (0..7); only the attention output differs
(max 1.34). Prime suspect: the Q8_1 SCALE sidecar (`k_scale_arena` /
`v_scale_arena`, one f32 per (row, kv_head)) is not part of
`snapshot_adopted_row0`/`restore_adopted_row0`, so the warmup-written scale rows
survive the restore while the code rows are restored. Next step: dump the scale
sidecars alongside the codes at the same tags and compare rows 0..7.

Progress on (1), 2026-12-02: pre-replay arena snapshots were added inside
`run_m2_graph_step_ex` (`prewarm`, `afterwarm`, `postrestore`, `prereplay` tags).
Result at window base 7: `prewarm` already has slot 1 different from the M=1
reference (row 7 too, which is the draft's own row and is rewritten by the
replay). The m2 warmup then corrupts rows 0 and 1; the restore puts row 0 back
but row 1 is restored to its already-corrupt pre-warmup value. So the slot-1
corruption predates the m2 graph creation. Also fixed along the way (defensive,
not the root cause): the adopted-row snapshot now saves `buffers.batch` rows
(the warmup runs at the buffer allocation batch, not at `tokens.len()`), in both
`run_m2_graph_step_ex` and `snapshot_adopted_kv_row0`. The remaining question is
what writes row 1 before the m2 graph exists (prefill vs the eager draft step).
2. Identify slot 1's content: rerun MTP-off with a prompt whose position-1 token
   differs and match, or dump the per-layer K at position 1 in both arms.
3. Check whether the nextn/draft forward writes into the main arenas
   (`GRIM_MTP_NEXTN_GRAPH`, depth-0 draft) before suspecting the prefill kernel.

### Rowwise attention is the LARGEST residual error (2026-12-02)

After the warmup-restore fixes, comparing the M=2 window against the fixed M=1
reference at window base 7:

| M=2 arm | layer_input[4] row0 max | layer-3 attn out max |
|---|---|---|
| rowwise attention ON (default) | 1.14e-1 | 1.34 |
| `GRIM_KDA_ROWWISE_ATTN=0` | 8.9e-3 | 6.3e-3 |

Q/K/V projections, qk norms, RoPE and the K/V code arenas are bit-identical in
both arms, so the per-row attention launch itself is the dominant error source,
not a fix: it is ~150x worse than the batched 2-row kernel, which is already
within batch-shape numeric noise (6e-3). Prime suspects in the rowwise path:
the per-row q/out copies and the per-row `kv_len` source (row0 uses
`attn_kvlen_step0`, row1 `layer_totals`), plus the shared `attn_max_buf`/
`attn_sum_buf` reuse across the two launches.

#### Rowwise attention launch: per-row kv_len is read before the bump

Code read (decode_graph.rs, rowwise_attn2 block vs the following bumps): the
per-row launch for t=1 uses `layer_totals[layer_idx]` as kv_len, but the
`launch_bump_i32_slots(layer_totals, steps)` happens AFTER the attention block.
So row1 attends with `base` rows instead of `base+2` (measured: rowwise row1 vs
batched row1 differs by 0.60). Row0 uses `attn_kvlen_step0 = base+1`, which is
correct, so row0's 1.34 difference is still unexplained and needs a per-row
scratch dump (q/out/max/sum) to localize.

#### ROOT CAUSE of the per-row attention error: kv_len is double-counted

`grim_qkv_attention_dev_q81_gqa_splitk` computes `total = *total_dev + steps`
(kernels/qkv_attention.rs:5334). The per-row launch passes `steps = 1` and
`total_dev = attn_kvlen_step0 = base + 1`, so row0 attends `base + 2` rows -
including slot `base+1`, which is exactly the row-1 draft token appended this
step. The M=1 launch has the same off-by-one but its extra row is stale/zero,
so the two arms attend different extra content.

Evidence: row0's softmax max is LARGER than the M=1 launch exactly for the
differing heads (7.20 vs 6.34, 14.89 vs 14.24, 14.71 vs 13.38) - the signature
of an extra key - and the q/out copies are bit-exact, K/V rows 0..7 identical.

Fix direction: the per-row launch must yield `total = base+1` for row0 and
`base+2` for row1. With `steps=1` that means passing `base` and `base+1`
respectively (e.g. write attn_kvlen_step0 = base and bump layer_totals before
the launches, or add a dedicated per-row kv_len scalar). The M=1 path should
also be corrected to `base` so it stops attending the stale row.

## RESOLVED: kv_len double-count was the whole window divergence (2026-12-02)

Fix `7db98fac`: the kernel computes `total = *total_dev + steps`, so the
step0 launches must pass `base`, not `base+1`.

Verification at window base 7 (M=2 row0 vs M=1 reference, prompt
"Explain how a transistor works."):

| arm | non-identical layer_input layers (of 64) |
|---|---|
| rowwise attention ON (default) | 0 |
| `GRIM_KDA_ROWWISE_ATTN=0` (batched) | 0 |

Layer-3 attention output is bit-identical in both. Implication: with the
kv_len fixed, the batched M=2 path reproduces M=1 bits at this window without
ANY of the rowwise ops, so the rowwise set is a candidate for default-OFF
(performance win) subject to more prompts and positions.

Multi-window validation after `7db98fac` (same prompt, max_tokens 6):
window bases 7, 9, 11 - for every one of the 64 layers, both window rows are
BIT-IDENTICAL to the M=1 decode at the matching position (row0 vs base,
row1 vs base+1; base 11 row0 only - the M=1 arm had no position 12 dump).

## Held-out re-run at HEAD after the kv_len fix (2026-12-02, `4c8803a3`)

Fresh binary rebuilt at `4c8803a3` (the previous binary predated the fix). Same
held-out prompts (`GRIM_D_M2_PROMPTS=heldout`, lens 97/3034/79/76/36), eager
D_m2 test, one run per arm.

| config | ROW0 >0.5 | ROW1 >0.5 | ROW0 <0.1 | ROW1 <0.1 | ROW0 max|Δ| | ROW1 max|Δ| | wall |
|---|---|---|---|---|---|---|---|
| master on | 0/209 | 0/202 | 2/5 | 0/4 | 3.347 | 2.565 | 99.5 s |
| all off | **3/209** | **3/196** | 2/5 | 2/5 | 7.513 | 7.098 | 102.8 s |
| minimal set (conv/scan off) | 0/209 | 0/202 | 2/5 | 0/4 | 3.347 | 2.565 | 99.1 s |
| master + rowwise attention | 0/209 | 0/204 | **0/5** | **0/5** | **0.000** | **0.000** | 94.7 s |

Findings:

- **Minimal set == master, exactly** (same max/mean/median and identical
  per-position curves): `{alpha, out_proj, attn_out, attn_qkv}`; conv/scan drop out.
- **All-off FAILS the hard gate at long context** (3 flips >0.5 on each row).
  The short-window multi-window result above ("rowwise unnecessary") does NOT
  generalize: at 3k context the rowwise linears are required. Do not flip the
  rowwise default off on short-window evidence.
- **Rowwise attention is the only arm with max|Δ| = 0 everywhere**, including
  the ROW0 <0.1 budget (2/5 -> 0/5) that the master exceeds. It is required for
  bit-exactness at long context, not optional. The wall-time spread
  (94.7-102.8 s) is dominated by model load/prefill; it is not an S measurement.

## End-to-end MTP greedy token identity + S after the kv_len fix (2026-12-02)

The plan's hard stop for any `GRIM_MTP` default change was "lossless greedy
FAILS" (divergence at token index 3). Re-checked at `4c8803a3` with the graph M=2
verify path (`[mtp-verify] path=graph_m2`), same prompt both arms, 32 tokens,
`GRIM_TOKEN_TRACE=1` (token streams diffed in order):

| prompt | rp | MTP off ms/tok | MTP on ms/tok | tok/step | S | token stream |
|---|---|---|---|---|---|---|
| short ("Explain how a transistor works.") | 1.0 | 92.95 | 72.31 | 1.78 | **1.29x** | identical (on = off + 1 extra token) |
| 2609-token doc prompt | 1.0 | 89.22 | 67.53 | 1.75 | **1.32x** | identical |
| 2609-token doc prompt | 1.1 | 90.82 | 73.03 | 1.62 | **1.24x** | identical |
| 20948-token doc prompt | 1.1 | 66.55 | 51.98 | 1.81 | **1.28x** | identical (265-token stream incl. think) |
| 2609-token doc prompt, **1024 tokens** | 1.1 | 56.59 | 68.80 | 1.01 | **0.82x** | **DIVERGES at token index 38** |

All arms are token-identical over the MTP-off length (the MTP-on arm emits one
extra bonus token past `max_tokens` in the rp 1.0 pairs); the 21k pair was diffed
over the full 265-token stream including think tokens. The earlier char-13 /
token-index-3 divergence did not reproduce at 32 tokens. **But the 1024-token
run diverges at index 38** (off `...318,16,1472,220,16...` vs on
`...318,16,16,16,271...`), after which the MTP-on arm loops (`16,271,16,16,271`)
and acceptance collapses to 1.01 tok/step - MTP is SLOWER than plain decode
(S = 0.82x) on that run. So the verify window is bit-exact per position in the
D_m2 probe, yet the production spec loop is not lossless over 1k tokens. Single
run per arm (no median). The graph path defaults all rowwise ops ON, which is
the arm the held-out table above shows is required for bit-exactness.

## Localizing the index-38 divergence (2026-12-02)

Reproduced with `max_tokens 64` + `GRIM_MTP_DEBUG=1` on the same 2609-token
prompt (rp 1.1): the stream matches MTP-off for 38 tokens, then flips.

- The last matching window is `base_tok=318 draft=36861 row0argmax=16
  accepted=0` (a REJECT). The rejected window still emits row0 (16), then the
  next plain-decode step emits 16 again where MTP-off emits 1472, and the arm
  loops (`16,16,16,271,...`).
- `[mtp-auto] acceptance EMA 0.281 below floor 0.300 ... disabling drafting`
  fires at that same step, so plain decode takes over right after the reject.
- **Forced reject (`GRIM_MTP_FORCE_REJECT=1`) diverges at the SAME index 38**
  with the same `...318,16,16,16,271...` continuation. So this is the
  reject/rollback path, not acceptance, commit, or the EMA.
- The SAME forced-reject run on the SHORT prompt is identical to MTP-off for
  all 64 tokens. The defect therefore needs long context (KV rows), not just a
  number of reject steps.
- `GRIM_KDA_ROWWISE_ATTN=0` is not a usable control: it diverges much earlier
  from the known batched-attention numeric difference (the D_m2 held-out table
  shows rowwise attention is required for exactness).
- `GRIM_KDA_FUSED_NORM_GATE=0` cannot test the SC-only restore hypothesis: the
  run aborts with `commit_graph_spec_state: ... requires the fused norm gate`.

Existing coverage gap: `qwen35_m_row_parity` checks the post-rollback state by
running the NEXT M-step (batch=2) within 1e-2, not a batch=1 plain forward,
bitwise. The failing scenario (reject -> plain decode at long context) is
therefore untested. Next step: extend that test to do a batch=1 eager forward
after `rollback_graph_to_accepted(1)` and compare it bitwise against eager
continuity, then dump KDA `S`, ShortConv state, `current_pos` and the KV row at
`base_pos+1` before/after the rollback.

### Extended parity test: batch=1 after rollback is NOT bitwise (2026-12-02)

`qwen35_m_row_parity` now does, after `rollback_graph_to_accepted(1)`:
a batch=1 forward compared bitwise to eager continuity, plus dumps of
`buffers.current_pos`, `layer_totals`, KDA `S`, ShortConv state and the KV row
at `base_pos+1`. Result on the tiny synthetic model (RED):

```
after rollback: session_pos=2 graph_pos=5 graph_batch=2 ckpt=true
layer_totals[0]=[5, 5]
kda[0].S checksum=-3.719192961e-2 bytes=3145728
sc[0]   checksum=-6.545414708e-1 bytes=122880
EAGER ref @pos=5: ssm[0]=-2.3304841743e-2 (3145728 B) conv[0]=-1.9050851008e0 (122880 B)
batch=1 after rollback (pos=5): max_diff=2.039040904e-3   -> FAILED
```

The existing next-M-step check still reports `max_diff=0.000000` on the same
state, which is why this was never caught: the M=2 kernels are insensitive to
the error the batch=1 kernel sees. Both KDA `S` and ShortConv checksums differ
from the eager reference at the same position (equal byte sizes), so the
rollback is restoring the wrong state, not just last-bit noise. Caveat: the
layer correspondence between `buffers.kda[0]` and `caches[0]` is assumed, not
proven - verify it before treating the checksum deltas as the root cause.
The session-pos mirror (2 vs graph 5) is a test-harness artifact (production
calls `session.advance_pos` in the reject path); syncing it did not change the
2.04e-3 diff.

**CORRECTION (2026-12-02): the dumps and the batch=1 forward are CONFOUNDED.**
They run AFTER the pre-existing `fast rollback -> next M-step` check, which
consumes two more tokens (`after_follow_toks`) at `after_follow_pos`. The graph
state at the dump is therefore ~2 tokens ahead of the eager reference at
pos 5, so the S/SC checksum deltas and the 2.04e-3 batch=1 diff cannot be
attributed to the rollback yet. The next M-step check is unaffected (it runs
immediately after the rollback and passes at 0.0). Required fix: move the
state dump + batch=1 forward to run IMMEDIATELY after the rollback, and build
the eager reference at the matching position/token; only then can the element-
wise comparison identify which restore call is wrong.

**RE-RUN after reordering (2026-12-02) - recurrent state is EXACT, residual is
elsewhere.** Dumps and the batch=1 forward now run immediately after the
rollback, against an eager reference at the same position:

```
kda[0].S checksum=-2.330484174e-2   EAGER ssm[0]=-2.3304841743e-2
sc[0]   checksum=-1.905085101e0     EAGER conv[0]=-1.9050851008e0
ELEM KDA S (graph vs eager@pos5):      n=786432 ndiff=0 max_abs=0.000000e0
ELEM ShortConv (graph vs eager@pos5):  n=30720  ndiff=0 max_abs=0.000000e0
batch=1 after rollback (pos=5): max_diff=2.039040904e-3  -> FAILED
```

So the layer correspondence is proven (element-wise zero diff) and the
rollback restores both recurrent buffers EXACTLY. The remaining 2.04e-3 is in
the KV/attention path of the batch=1 forward, not the recurrent restore. Next
discriminator: after the rollback, overwrite the KV row at `base_pos+1` (the
rejected draft row, logically excluded by `layer_totals=5`) and see whether the
diff changes - that distinguishes "the batch=1 kernel attends a row it should
not" from a stale session KV length (the session mirror was only pos-synced,
not len-synced).

**KV-row poison discriminator did not execute (2026-12-02).** The test now
zeroes the KV row at `base_pos+1` after the rollback and re-runs the batch=1
forward, but no `KV row@5`/`poisoned` line appears: `buffers.k_arena.first()`
is absent or its `copy_to_host` fails in this synthetic config (4 layers,
full_attention_interval=2 - layer 0 is not full attention). The batch=1
max_diff stayed 2.039040904e-3, which proves nothing because nothing was
poisoned. Next: index a full-attention layer's arena (or the session's
`k_device`) and poison the row there.

**Retry on a full-attention layer (2026-12-02): still no arena.** Selecting the
first non-empty `k_arena` entry (instead of layer 0) also printed no `KV row@5`
line, so in this synthetic config the graph KV arenas are empty/absent and the
poison cannot be applied there. The batch=1 max_diff is unchanged at
2.039040904e-3 (again: nothing was poisoned, so this is not evidence). Next:
poison the session's `k_device`/`v_device` for a full-attention layer, or
instrument the batch=1 attention launch's kv_len argument directly.

**Session KV mirror probe (2026-12-02): no device KV in this config either.**
The test now looks for a session layer cache with `k_device.is_some()` and
prints its pos/len/bytes; no line was printed, so the tiny synthetic model
keeps KV in the host `k_cache` vector, not `k_device`. The poison/mirror
discriminator therefore needs to read `k_cache.len()` (host) or instrument the
attention launch's kv_len directly - neither is done yet. The batch=1
max_diff remains 2.039040904e-3; S/ShortConv remain element-wise exact.

**Session host-KV probe (2026-12-02): the session mirror IS stale.**
`session layer0: pos=2 k_cache_host_len=0 k_device_bytes=None` while the graph
is at pos 5 with layer_totals 5. So the "stale session KV length mirror" branch
is confirmed for the session's cache - the batch=1 forward is fed a mirror that
never saw the spec steps. The residual is only 2.04e-3 because most of the
forward routes through the graph; the mirror still leaks into part of the path.
Next: find which buffer the batch=1 attention actually reads (graph arena vs
session mirror) and sync the session mirror (pos + host KV) after the rollback.

### Attributed: the 2.04e-3 was the stale session KV mirror, not the rollback (2026-12-02)

The batch=1 probe now runs through the GRAPH (`run_m2_graph_step` with one
token) instead of the eager session, because after graph seeding the eager
session's device KV has been released (`k_device=None`, `k_cache_host_len=0`)
while the graph owns the KV arena. Release build, default Q8_1 arena:

```
[m-row-parity] M=2 after rollback: session_pos=2 graph_pos=5 graph_batch=2 ckpt=true
[m-row-parity] M=2 layer_totals[0]=[5, 5]
[m-row-parity] M=2 kda[0].S checksum=-2.330484174e-2 bytes=3145728
[m-row-parity] M=2 sc[0] checksum=-1.905085101e0 bytes=122880
[m-row-parity] M=2 EAGER ref @pos=5: ssm[0]=(-0.023304841743227302, 3145728) conv[0]=(-1.9050851007923484, 122880)
[m-row-parity] M=2 ELEM KDA S (graph vs eager@pos5): n=786432 ndiff=0 max_abs=0.000000e0
[m-row-parity] M=2 ELEM ShortConv (graph vs eager@pos5): n=30720 ndiff=0 max_abs=0.000000e0
[m-row-parity] M=2 batch=1 after rollback (pos=5): max_diff=3.725290298e-9
```

Findings:

- **Layer correspondence is now proven for layer 0**: `buffers.kda[0].state`
  and `caches[0].ssm_state_dev` agree element-wise (`ndiff=0`), as do
  `sc_state[0]` and `conv_state_dev`. The earlier caveat is retracted.
- **The rollback state is bit-exact.** Both KDA `S` and ShortConv match the
  eager reference exactly, so the reject path restores the right buffers.
- **The batch=1 residual drops from 2.039e-3 to 3.725e-9** once the forward
  reads the graph's KV instead of the empty session mirror. The remaining
  3.7e-9 is graph-vs-eager kernel reduction order (stable across f32 and Q8_1
  arenas), not a state error. The bitwise assert was replaced with a 1e-6
  bound. The run also zeroes the rejected KV row before the forward; the diff
  stays at 3.7e-9, which implies the kernel does not attend that row (an
  attended zeroed row would move the output far more) - inferred, not an
  unpoisoned A/B.
- So the index-38 production divergence is NOT explained by a bad rollback of
  recurrent state. Remaining candidates are the KV rows themselves and the
  session/graph position bookkeeping around the reject.

### M=4 fault ROOT-CAUSED and FIXED (2026-12-02)

The M=4 leg of `qwen35_m_row_parity` faulted in
`grim_qkv_attention_dev_q81_splitk` (page-not-present, GPU node-1). The
committed HEAD version of the test faults the same way, while M=2 passes, so it
predated the extended test.

Bisect: `GRIM_KDA_ROWWISE_ATTN=0` -> no fault, M=4 rows bitwise 0;
`GRIM_Q81_ATTN_SPLITK=0` -> no fault. The per-row attention launch (WI-2) is
`seq_len=1, batch=1`, which is exactly the split-K kernel's entry condition.

Root cause: `attn_kvlen_step0` was allocated with `alloc_gpu` and NEVER
initialized, while `layer_totals` is explicitly zeroed at allocation. The
pre-capture warmup forward executes the per-row launches before any replay
writes `attn_kvlen_step0` (only `forward_replay_q` writes `pos+1`), so row 1's
`kv_seq_len = total_dev[0] + steps` was garbage-huge (row 0 read the zeroed
`layer_totals` and was fine). The kernel then read past the KV arena. M=2 only
survived because recycled pool bytes happened to be small; M=4's split-K
scratch allocation changed the pool history.

Fix: zero `attn_kvlen_step0` at allocation, same as `layer_totals`
(`decode_graph_buffers.rs`).

Two follow-on M=4 issues found in the same run:

- The rowwise attention launch loop is hardcoded to TWO rows
  (`for t in 0..2`) but its guard was `batch >= 2`; at M=4 rows 2/3 kept the
  previous launch's output (measured 2e-3 vs eager). The guard is now
  `batch == 2` (the launch pair only carries two kv lengths).
- `commit_graph_spec_state` fail-loud rejects batch 4 ("expected M=2 verify
  batch"), by design (MTP depth 1). The test now runs the
  follow/commit/rollback flow for M=2 only; M=4 is a row-parity check.

After the fixes the whole test is green: M=2 rows 0/1 and follow bitwise 0,
post-rollback state bit-exact, and M=4 rows 0-3 all bitwise 0.

### Index-38 (now index-313) divergence ATTRIBUTED: eager fallback after KV adoption (2026-12-02)

Reproduced with the exact prompt recovered from the prior session's logs (the
detokenized `mtp_on_1k.log` prompt, 2608/2609 tokens), 27B Q4_K_M, raw mode,
rp 1.1, 1024 tokens, `GRIM_MTP=on`, vs the same run with `GRIM_MTP=off`.

Instrumentation (`GRIM_REJECT_DUMP=1`): at every reject, the graph's
`current_pos`/`layer_totals[3]`/`attn_kvlen_step0[3]` and the FNV hash of KV
rows `base_pos` and `base_pos+1`, before and after the rollback; the session's
`current_pos`, KV length and layer-3 cache state; and the same values after
`advance_pos`.

Findings:

- **The rollback is correct.** e.g. before `pos=2919 lt[3]=2921 kv0[3]=2920`,
  after `pos=2920 lt[3]=2920 kv0[3]=2920` (lt = base+1 as designed), and the KV
  rows at `base_pos`/`base_pos+1` are UNCHANGED by the rollback. So neither the
  KV rows nor the position bookkeeping go wrong inside the rollback.
- **The divergence starts exactly at the EMA-disable step.** `mtp-auto`
  fired at index 313; the token stream matches MTP-off up to index 312 and
  then the MTP-on arm loops (`271,67,271,67,...`).
- **Root cause: the eager fallback has no KV.** At that reject:
  `session cache[3]: pos=2608 k_dev=false v_dev=false k_host_len=0` while the
  graph is at `pos=2919`. Zero-copy adoption moved the KV arenas out of the
  session into the graph, and `drafting_disabled` then routes decode to
  `self.target.forward(session, ...)` (eager). With `GRIM_KEEP_EAGER_KV=1` the
  session keeps a *stale* copy instead (diverges differently, emitting a
  template end token), which is equally invalid.
- **Fix:** do not disable drafting while the M=2 graph serves decode
  (`!use_m2_graph` guard). Verified: the 1024-token stream is now identical to
  MTP-off for all 1243 emitted tokens (no diff). Cost: the low-acceptance
  regime stays on the spec path (90.7 ms/token, 1.63 tok/step, S < 1) instead
  of the (broken) eager fallback. The proper follow-up is an M=1 graph replay
  fallback so the EMA can still save compute.

This supersedes the "reject/rollback path" hypothesis: the reject itself is
clean; the bug is the decode-path switch that follows it.

### Gate (2) sampling audit (2026-12-02, code-level; chi-square not yet run)

The verify formula is implemented: `verify_accepted_count` computes
`q = softmax(draft_logits)`, accepts with `u <= min(1, p/q)`, and on rejection
samples from `max(0, p - q)` (speculative_wrapper.rs:939-968). But the standard
scheme's guarantee assumes the draft token was SAMPLED from `q`, and it is not:

- `draft_nextn_one` picks the draft with `argmax_last_logits`
  (qwen35.rs:3662) - a deterministic point mass, not a draw from `q`.
- The chained-draft verify passes the target logits as BOTH `p` and `q`
  (`verify_accepted_count(&batched_logits, &batched_logits, ...)`,
  speculative_wrapper.rs:1610), so `min(1, p/q) = 1` and the deterministic
  draft is always accepted.

With a deterministic proposal the output distribution is not `p`, so
non-greedy speculative MTP is NOT lossless as implemented. Greedy verification
is exact and unaffected. Until a sampled proposal (with the same
temperature/top-k/top-p truncation as the target) is implemented, the safe
gate for sampling mode is to not draft when `!session.sampling_greedy()`.

### Gate (1) lossless-greedy sweep: PASS (2026-12-02)

5 prompts x 1024 tokens, 27B Q4_K_M, raw, rp 1.1, greedy, KV cap 32768,
MTP on vs off, token streams diffed in order (extra MTP bonus token past
`max_tokens` ignored):

| prompt | prompt tokens | on/off emitted | first diff | S (off/on ms/tok) |
|---|---|---|---|---|
| MOSFET (reconstructed) | 2601 | 1287 / 1286 | none | 1.28x (44.31 / 56.55) |
| distributed systems | 1844 | 1354 / 1354 | none | 1.23x (45.79 / 56.17) |
| compilers | 1956 | 1718 / 1718 | none | 1.28x (44.12 / 56.28) |
| cell biology | 2109 | 1580 / 1580 | none | 1.31x (43.56 / 56.87) |
| history of science | 2632 | 1025 / 1024 | none | 1.16x (49.56 / 57.53) |

A sixth prompt (merge-sort) stopped at 16 tokens (EOS) in both arms and is
excluded from the >=1k requirement. None of these five prompts hit the
EMA-disable branch; that branch is covered separately by the exact recovered
prompt (the 1243-token identical run above). So gate (1) passes and the fixed
branch is covered.

### Gate (2) sampling: closed by NOT speculating in sampling mode (2026-12-02)

The audit above shows non-greedy speculation is not lossless as implemented
(deterministic argmax proposal). `predict_multi_after_forward` now returns an
empty draft when `!session.sampling_greedy()`, so sampling decodes plainly and
matches non-spec by construction. Verified in a 32-token temp=0.7 run:
1.00 tok/step, zero `mtp-verify`/`spec-commit` lines. If sampling-mode
speculation is ever re-enabled with a sampled proposal, the chi-square gate
from the plan is still required.

### 2d guard: M=1 graph replay fallback (2026-12-02)

The EMA-disable guard was restored (`!use_m2_graph` removed) and the disabled
path now serves plain decode with a batch=1 replay of the M=2 graph
(`plain_step_after_draft_disable`), advancing the session position by one.
Eager is only used when no graph is attached.

Low-acceptance repro (exact recovered prompt, 1024 tokens, MTP on):
`[mtp-auto] ... disabling drafting` fires, then the stream is IDENTICAL to
MTP-off for all 1243 tokens, and decode is **53.65 ms/token vs 56.65 off
(S = 1.056x >= 1)** - previously the eager fallback looped, and with drafting
kept on it was 90.7 ms/token (S < 1). The batch=1 capture at the disable step
is included in that average.

### a_min derivation from measurements (2026-12-03, Open Q2 input)

Per-step cost with speculation is dominated by the fixed M=2 verify + draft,
not by how many drafts survive: the high-acceptance sweep runs cost
~74.6 ms/step at 1.69 tok/step, while plain decode is ~56.6 ms/token. Break-even
acceptance is therefore about `74.6/56.6 - 1 = 0.32` - below it a speculative
step is slower than decoding the same tokens plainly. The current floor of
0.300 is at that break-even (slightly permissive); with the M=1 graph fallback
the disable itself is cheap (S = 1.056 in the low-acceptance repro), so the
floor only decides when to stop paying verify cost. Recommendation: keep 0.300.

`auto` mode validated on the 27B (loads nextn, drafts). It could NOT be
validated on an MTP-less model: `GRIM_MTP=auto` and `GRIM_MTP=off` both crash
(SIGSEGV) on LFM2.5-230M after "decode-graph: KV seed failed ... eager
fallback" - a pre-existing LFM2 decode-graph/eager-KV defect, unrelated to MTP.

### GRIM_MTP default flipped to `auto` (2026-12-03)

Decision: global default `off` -> `auto` (qwen35_mtp_mode and the CLI's mtp_mode
resolver); `a_min` stays 0.300 (measured break-even ~0.32). The >=128k LONGCTX
profile still pins `GRIM_MTP=off` until a long-context lossless gate - its
comment says to flip only after that gate is green, and gate (1) was run at
~2k context, not >=128k.

Re-verified under the new default:
- 27B, exact recovered prompt, 1024 tokens: auto loads nextn and the stream is
  identical to MTP-off (1243/1243), 53.54 vs 56.65 ms/token (S = 1.058x).
- grim-cli tests 240/240, grim-speculative tests unchanged.
- 5-prompt sweep re-run under the default: all five (p1/p2/p4/p5/p6)
  identical to the recorded MTP-off streams (first_diff=none; 1286/1354/
  1718/1580/1024 tokens).

### Arm and provenance for the lossless results (2026-12-03)

The arm matters: `GRIM_MTP=auto` with depth 1 runs the M=2 verify with
ROW-WISE attention ON (`GRIM_KDA_ROWWISE_ATTN` default; the launch is gated to
`batch == 2`). All losslessness results below are established for THAT arm
only. A non-rowwise M=2 path (e.g. `GRIM_KDA_ROWWISE_ATTN=0`) or any other
verify shape is unproven - the layer-3 bisect that saw `layer_input[4]`
diverge was on the batched path.

Provenance for the 5-prompt sweep (all S figures): commit `e1e6b439` plus the
`GRIM_MTP` default flip (the sweep set `GRIM_MTP` explicitly, so behavior is
identical), 27B Q4_K_M, 2 devices, raw prompt, temp 0, rp 1.1, seed 0,
1024 max tokens, KV cap/context 32768, Q8_1 arena, rowwise attention on,
MTP-off arm from the SAME session and binary for each prompt. Prompt tokens
2601/1844/1956/2109/2632; on/off ms per token 44.31/56.55, 45.79/56.17,
44.12/56.28, 43.56/56.87, 49.56/57.53; first diff NONE on all five over the
full 1024-token streams. Absolute tok/s is cross-session-incomparable (an
earlier session measured plain decode at 13.4-16.0 tok/s); only the within-pair
ratios count. The matched llama.cpp numbers (21.36 vs 15.44 tok/s) are an OPEN
external comparison, not established here: our MTP at ~22.6 tok/s is faster
than OUR plain decode (17.4-17.8), and only ~6% ahead of that llama.cpp figure
if it is accurate.

### EMA-fire path on more prompts + a_min 0.33 + auto on a non-MTP model (2026-12-03)

EMA-fire path (forced low acceptance, 1024 tokens, full-stream diff vs the
same-session MTP-off arm):
- p4: lossless, p5: lossless.
- p2: ONE run diverged at token 18, and did NOT reproduce (the 64-token rerun
  with and without the debug dump, and the 1024-token rerun, are all
  lossless). 1 of 4 identical p2 runs diverged -> an OPEN non-determinism
  risk, not a clean pass. Allocation-history-dependent behavior has been seen
  in this codebase before; root cause unknown.

a_min: raised 0.30 -> 0.33 (measured break-even ~0.32). The disable is
one-way for the session, so there is no re-enable to flap into; hysteresis
would need a periodic re-probe. Exact-prompt low-acceptance run with 0.33:
EMA fires at 0.326, stream identical to MTP-off (1243/1243), 55.48 vs
56.65 ms/token (S = 1.02). grim-speculative tests green.

auto on a non-MTP model: Llama-3.2-1B with `GRIM_MTP=auto` has no nextn, stays
at 1.00 tok/step and the same decode path as `off` (25.6 vs 26.5 ms/token =
noise). The LFM2 family (230M and 350M) still SIGSEGVs in
`Lfm2Block::forward` after "decode-graph: KV seed failed ... eager fallback"
with `auto` AND with `off` - a pre-existing LFM2 decode-graph/eager-KV bug,
unchanged by the MTP default.

### Status of `auto` while p2 is open (2026-12-03)

`GRIM_MTP=auto` is lossless in every observed run EXCEPT one unexplained
divergence at token 18 on the p2 prompt (1 of 4 identical forced-reject runs;
3 reruns clean). Treat it as "validated except p2", not as lossless, until a
30-50 run stress bounds or reproduces it. Stream-ordering audit of the reject
path: the rollback copies run on the active stream, the replay path records an
event on the graph stream and makes the active stream wait after replay, and a
full device sync precedes every sync-path replay - so the simple
copy-vs-replay race is already ordered; the p2 one-off is not attributable to
that ordering from code reading alone.

a_min warm-up: `min_steps_before_trigger` raised 10 -> 32 (EMA alpha 0.15 has
~7 steps of memory; 10 steps let a short reject streak trip the one-way
disable). LFM2 decode-graph/eager-KV SIGSEGV is tracked as its own bug, not
part of the MTP work: it reproduces with `GRIM_MTP=off`.

### p2 stress (2026-12-03): 30/30 clean

30 identical runs (p2, forced reject, 64 tokens, dump OFF, full-stream diff vs
the MTP-off prefix): 30 clean, 0 divergences. By the rule of three this bounds
the divergence rate at roughly <10% (95% upper bound) FOR THIS CONDITION ONLY
- versus the ~60% bound three reruns gave. The original divergence was in a
1024-token run, so a session-length- or allocator-state-dependent hazard is
not bounded by the 64-token stress. The default is therefore described as
"lossless in every observed run except one p2 divergence, UNREPRODUCED AT 64
TOKENS". A forced-sync discriminator cannot help until it reproduces.

### Draft-side ordering audit (2026-12-03)

Beyond the rollback copy, the pre-replay work on the draft side is:
- nextn KV backfill (prefill only): writes on `RocmDevice::active_stream()`
  (the default stream outside capture);
- the draft head's read of `h_prev` (last hidden state from the base forward):
  the post-replay event recorded on `graph.stream` and waited by the active
  stream orders it before the draft runs;
- verify-input uploads (token ids, positions): active stream, before the
  replay, and every sync-path replay is preceded by a full
  `hipDeviceSynchronize` per device.

So all three are covered by the same pre-replay barrier / post-replay event
pair in the default (sync) path; the nosync/chained path (off by default) uses
explicit event waits instead. No unguarded draft-side producer/consumer pair is
visible from code reading; the p2 one-off remains unattributed.

Long-form stress (2026-12-03): 12 runs of p2 at 1024 tokens (forced reject,
dump OFF), full-stream diff vs MTP-off: 12/12 clean, 0 divergences. Combined
with the 64-token stress: 42 clean runs since the single one-off (rule-of-three
bound <~7% for these conditions). The original divergence is still
UNREPRODUCED, so the p2 item stays open; the doc does not claim a clearance.
A mixed-prompt single-process sequence (to vary allocator history within one
process) is not supported by the one-shot CLI and remains a suggested harness.

### Draft-penalty A/B (GRIM_MTP_DRAFT_PENALTY=1, 2026-12-03)

The draft head argmaxes RAW logits while the target samples under
`repeat_penalty` (rp 1.1), so it can propose tokens the target penalizes away.
Lever: re-argmax each draft row after applying the same penalty over the same
history convention. Five prompts, 1024 tokens, greedy, single run per arm
(the baseline is the same-binary default-auto run; the streams are lossless
vs MTP-off in all five):

| prompt | tok/step base -> penalty | ms/token base -> penalty |
|---|---|---|
| p1 | 1.63 -> 1.68 | 45.12 -> 44.80 |
| p2 | 1.19 -> 1.11 | 51.96 -> 54.74 |
| p4 | 1.14 -> 1.48 | 52.55 -> 46.68 |
| p5 | 1.25 -> 1.38 | 50.15 -> 48.34 |
| p6 | 1.07 -> 1.14 | 55.12 -> 54.23 |

Mean tok/step 1.256 -> 1.358 (+8%); mean ms/token 50.98 -> 49.76 (-2.4%). Four
of five improve, p2 regresses. PROMISING BUT NOT ESTABLISHED: single run per
arm, and acceptance varies run to run, so a repeat of the sweep is needed
before any default. The lever stays env-gated and uncommitted.

### Draft-penalty A/B, repeated 3x interleaved (2026-12-03)

Same binary, same session, 3 interleaved runs per arm (5 prompts x 2 arms x 3
reps). Tokens/step has ZERO spread within each arm - the earlier run-to-run
"variance" was between different EMA-disable policies, not noise:

| prompt | base tok/step | penalty tok/step | delta |
|---|---|---|---|
| p1 | 1.100 | 1.680 | +0.58 |
| p2 | 1.110 | 1.110 | 0.00 |
| p4 | 1.140 | 1.480 | +0.34 |
| p5 | 1.240 | 1.380 | +0.14 |
| p6 | 1.070 | 1.140 | +0.07 |

Four of five prompts improve with a gain larger than the (zero) spread; p2 is
neutral. The history convention was audited: the verify uses
`generated_history + base + drafts[..i]`, the lever uses
`generated_history + bonus_token + tokens[..i]` with `bonus_token == base` and
`tokens == drafts`; `apply_repeat_penalty` dedups, so duplicate entries are
harmless. Wall-clock is mixed (clock variation across the long sweep), so the
tok/step result is the evidence; the lever remains env-gated.

p2 stress under the lever: 10 runs (p2, forced reject, 64 tokens,
`GRIM_MTP_DRAFT_PENALTY=1`): 10/10 lossless, no divergence. The lever touches
draft token choice only (verification still decides what is emitted), so this
is a consistency check, not evidence about the unexplained one-off.

### Record clarifications (2026-12-03)

What closed the W1 batch-2 divergence: `7db98fac` (the kernel computes
`total = *total_dev + steps`, so the per-row launches must pass `base`, not
`base+1`). That is the root cause of the window-1 layer-3 seed divergence; the
rowwise gate and the `attn_kvlen_step0` zero-init are separate fixes (see
below).

Two different faults, not one:
- The M=4 leg of `qwen35_m_row_parity` (graph, batch=4) page-faulted in
  `grim_qkv_attention_dev_q81_splitk` because `attn_kvlen_step0` was
  uninitialized. FIXED by zero-initializing it; M=4 rows are now bitwise 0.
- `GRIM_MTP_DEPTH=3` in the CLI is a different path: the graph refuses it
  (`commit_graph_spec_state: expected M=2 verify batch, got batch=4`) and the
  eager fallback is lossy (first diff token 11) and then GPU page-faults.
  NOT fixed. Unreachable by default: `mtp_depth()` is 1.

Gate coverage so far: the diagnostic prompts p1/p2/p4/p5/p6 (rp 1.1, greedy,
~2-3k prompts, KV cap 32768), plus the forced-reject stress on p2. NOT yet
covered: held-out prompts, a >=32k long-context prompt, a tool-call/JSON
prompt, or rp at other values.

Sampling default: greedy is not the default for `grim run` (temperature 0.7,
top-p 0.9, top-k 40, rp 1.1 unless the model recommends others). In non-greedy
mode the MTP adapter now returns an empty draft, so the sampled path is the
plain decode path by construction (1.00 tok/step, zero verify lines), i.e.
bit-identical to MTP-off - but it gets NO speedup.

TTFT and K8V4 work: NOT STARTED (TTFT is printed per run and is ~7.2 s at a
2609-token prompt; no K8V4 measurement exists for these gates).

### DECISION: GRIM_MTP default reverted to `off` (2026-12-03, owner)

The default flip to `auto` (`e1e6b439`) is reverted: `GRIM_MTP` defaults to
`off` again, with `auto` and `on` opt-in, until the p2 divergence is explained
or bounded.

Why: one divergence in 43 runs is ~2%; 42 clean runs only cap the per-run rate
at ~7% (rule of three) and an intermittent divergence in a speculative path is
exactly the shape of a timing-dependent race (the snapshot race behaved the
same way). The requirement is 100% correct output for coding and agentic use;
the speedup (S 1.16-1.31x) is real but a wrong token cannot be undone, and
flipping back costs one line.

To close p2 and flip back:
1. Capture it if it recurs: first differing token, window index, base
   position, accepted count, top-2 gap, path (graph_m2 or the plain step after
   a draft-disable), KV format.
2. Stress the timing class: MTP-on vs MTP-off under GPU contention, with
   sync-everything after every window, and with a second process on the second
   card. A change in failure rate under any of these points at ordering.
3. Soak: >=500 runs across held-out prompts, >=20% long-context,
   repeat_penalty 1.1, tool-call and JSON prompts, including the
   low-acceptance prompt and runs crossing the EMA-disable boundary. Zero
   divergences bounds the per-run rate under ~0.6%.
4. Flip back to `auto` only when p2 is reproduced and fixed, or the soak is
   clean with the stress variants included.

Sampling mode stays out of speculation until it has its own losslessness
test.

### Context scaling of MTP decode (2026-12-03, p4 repeated to length)

27B Q4_K_M, greedy, rp 1.1, KV cap 32768, paired same-session on/off runs,
token-traced streams diffed:

| prompt tokens | on ms/tok | off ms/tok | S | tok/step | TTFT on/off |
|---|---|---|---|---|---|
| 2981 | 54.98 | 58.47 | 1.06 | 1.12 | 8.17 / 7.80 s |
| 11939 | 70.17 | 100.03 | 1.43 | 1.94 | 32.96 / 31.65 s |
| 23322 | 54.30 | 67.93 | 1.25 | 1.78 | 71.25 / 68.06 s |

Token streams are identical at all three sizes. The speedup does not collapse
with context (S 1.06-1.43), but acceptance is prompt-dependent and a single
prompt per size is weak evidence. TTFT is ~3-5% HIGHER with MTP at every size
(draft load + per-step overhead), not lower.

### ROOT CAUSE OF THE WHOLE SAGA (recorded 2026-12-03)

The window-1 / layer-3 seed divergence was an OFF-BY-ONE in the attention
kv_len, fixed by `7db98fac`: the kernel computes `total = *total_dev + steps`,
and the per-row launches were passing `base+1`, so row 0 attended one key from
the future (position base+1 instead of base). That single extra key is the
small seed at layer 3, and it is why the rowwise arm "did not work" in the
graph.

CORRECTION: earlier statements in this document (e.g. the "within batch-shape
numeric noise (6e-3)" reading of the batched arm and the "rowwise launch is
~150x worse, not a fix" conclusion) attributed the drift to arithmetic
non-bit-exactness of the batch-2 window. That attribution was WRONG - the
batched arm was also attending one future key. Do not cite those readings;
the kv_len off-by-one is the cause. The `GRIM_KDA_ROWWISE_ATTN` set remains
useful (it is required at long context for other reasons), but it was not the
fix for the window-1 seed.

### Per-card roofline arithmetic (2026-12-03, arithmetic only - not measured)

Trunk GGUF = 16,464,440,224 B (15.33 GiB); 64 layers split 32/32, so each card
reads ~8.23 GB of weights per decoded token (plus KV: 2.4 GB total at 65536
rows, ~1.15 GB/card here at 32768). Advertised card bandwidths from the
placement banner: gfx1201 (rocm:0) 640 GB/s, gfx1200 (rocm:1) 320 GB/s.
Layers run sequentially across the cards, so the ideal per-token time is the
SUM of per-card times:

| split | dev0 ms | dev1 ms | ideal total | max tok/s |
|---|---|---|---|---|
| 32/32 (current) | 12.9 | 25.7 | 38.6 ms | 25.9 |
| 40/24 | 16.1 | 19.3 | 35.4 ms | 28.3 |
| 44/20 | 17.7 | 16.1 | 33.8 ms | 29.6 |
| 47/17 | 18.9 | 13.6 | 32.5 ms | 30.8 |

Measured plain decode (MTP off, ~2-3k ctx): 56.6 ms/token = 17.7 tok/s = 68%
of the 32/32 roofline. The reported llama.cpp figure (21.36 tok/s = 46.8 ms) is
82% of the same roofline. So the gap to llama.cpp is largely efficiency, and
the split (equal layers on a 2:1 bandwidth ratio) is leaving ~10-20% on the
table by arithmetic alone - to be confirmed by the GRIM_SPLIT_LAYERS sweep.

### p2 soak: 200/200 clean on held-out prompts (2026-12-03)

200 MTP-on runs (GRIM_MTP=on, 64 tokens, greedy, rp 1.1, KV cap 32768)
round-robin over 5 HELD-OUT prompts (macroeconomics, music theory, water
boiling, contract law, stellar astrophysics; 7 sections each), each diffed
against its own MTP-off stream: 200/200 identical, zero divergences.
Rule-of-three bound: <~1.5% per run (95%). The contention and
sync-everything stress variants from the owner's plan were NOT included
(the GPU was otherwise idle), so the default flip still needs the owner's
go or those variants.

### Matched llama.cpp baseline at 4k (2026-12-03)

Same GGUF (sha256 322e194ff797...3482), same 4k prompt, temp 0, rp 1.1,
-ngl 99, n=32:

| engine | generation | prompt processing |
|---|---|---|
| llama.cpp b12128 | 18.5 tok/s | 959.5 tok/s |
| grim, MTP off | 17.1 tok/s (58.38 ms/tok) | ~400 tok/s (TTFT ~10 s) |

The earlier "21.36 vs 15.44" figures did NOT reproduce under matched settings;
use these. Grim is ~7.5% behind llama.cpp on decode and ~2.4x behind on
prefill. The prefill gap is the larger one.

### GRIM_SPLIT_LAYERS sweep at 4k (single runs, 2026-12-03)

| split | ms/token |
|---|---|
| 32,32 (current) | 58.38 |
| 40,24 | **56.25** |
| 44,20 | 84.25 (GTT spill) |
| 47,17 | 83.37 (GTT spill) |
| 24,40 | 59.50 |

40,24 is ~3.6% faster than 32,32; placing more than ~40 layers on dev0 spills
to GTT and is much worse. Single runs - needs medians before any default.

### Context control: one prompt, 3 sizes, medians of 3 (2026-12-03)

Same p4 prompt padded to three lengths, paired on/off runs, medians:

| prompt tokens | off ms | on ms | tok/step | S | TTFT off/on |
|---|---|---|---|---|---|
| 2981 | 58.57 | 55.46 | 1.12 | 1.06 | 7.8 / 8.2 s |
| 11939 | 103.00 | 77.60 | 1.94 | 1.33 | 31.8 / 33.2 s |
| 23322 | 68.49 | 54.28 | 1.78 | 1.26 | 68.2 / 71.4 s |

The 3k S=1.06 is an ACCEPTANCE effect (tok/step 1.12), not a context effect;
the speedup does not degrade with context. TTFT is 3-5% higher with MTP at
every size.

### TTFT overhead attribution at 3k (2026-12-03)

| arm | TTFT |
|---|---|
| MTP off | 7838.79 ms |
| MTP on, nextn backfill ON | 8207.42 ms |
| MTP on, nextn backfill OFF | 7971.98 ms |

The nextn KV backfill accounts for ~235 ms of the ~369 ms MTP TTFT overhead
(64%); the rest (~133 ms) is nextn setup. Deferring the backfill until after
the first token is emitted would recover most of it.
