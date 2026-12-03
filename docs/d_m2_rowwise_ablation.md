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
