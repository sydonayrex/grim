# D_m2 per-op rowwise ablation (CANDIDATE — held-out confirmation pending)

Status: **candidate minimal set found on the 5 diagnostic prompts. Held-out confirmation PENDING.**
Do not merge to `main` or treat as final until the held-out run passes.

## What this measures

`d_m2_teacher_forced` runs, per prompt, a greedy M=1 reference and at every position
the M=2 verify window `[t-1, t]` from a snapshot of the same state. Row 1 of the window
(the bonus row, predicting the token after `t`) is compared against the M=1 logits at
`t+1`. Same tokens, same state — the losslessness question without sampling.

The rowwise verify path (`rowwise_op_enabled`, master `GRIM_KDA_STEP_WINDOW=1`) runs the
M=1 kernel once per row so the M=2 window reproduces M=1 bits. Each op can be forced
off (`GRIM_KDA_ROWWISE_<OP>=0`) to measure its contribution.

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