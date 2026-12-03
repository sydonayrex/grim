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
