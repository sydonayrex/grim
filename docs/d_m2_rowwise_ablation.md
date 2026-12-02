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

## ROW0 long-context seed — bisect (first divergent layer = 7, full attention)

Worst held-out position: prompt 1 (long, 3034 tok), pos 3045, ROW0 gap 0.315, |Δlogit| 1.26.
Per-layer residual dump (`GRIM_D_M2_DUMP_AT=1:3045`, m1 vs v2 row0) shows:

- layers 0–6: bit-exact (|Δ| = 0)
- **layer 7: first divergence, |Δ| = 1.9e-4** (250 elems > 1e-4), then compounds to ~27 by layer 63.

`full_attention_interval=4`, `is_full_attention=(idx+1)%4==0` → layers 3,7,11,… full-attn.
Layer 3 (full-attn) is bit-exact; layer 7 (full-attn) is not → the 2-row attention kernel at
layer 7 (KV-length-dependent tiling / split-K) differs from the M=1 decode kernel. Next: rowwise
attention (row0 through the M=1 kernel) to confirm, then match reduction order inside the 2-row kernel.

### Kernel-selection read (no GPU)

`attention_layer_d2d` (qwen35.rs:6876) dispatches on KV arena format to
`fused_or_scalar_attention_<fmt>_arena_device(q_rope, k_arena, v_arena, total_kv, num_heads,
num_kv_heads, head_dim, seq_len, …)` (K8V4 / Q8_1 / WhiteCrow / Int2V4 / Int4 / f32).
The M=1 and M=2 paths call the SAME kernel with different `(total_kv, seq_len)`:
M=1 → `(pos+1, 1)`; M=2 window → `(pos+2, 2)`. The batched `seq_len=2` tiling/split-K at
KV≈3047 differs from two `seq_len=1` calls → layer-7 |Δ|1.9e-4. The 2-row path appends BOTH
rows' K/V (`arena_append_kv_rows` over `seq_len`) then attends batched.

### Fix plan (rowwise attention experiment)

1. Add op `"attn"` to `rowwise_op_enabled`; env-gate `GRIM_KDA_ROWWISE_ATTN`.
2. When enabled AND `seq_len==2`: append row0 K/V (rows=`current_pos+1`), attend row0
   (`seq_len=1, total_kv=current_pos+1`); then append row1 K/V (`current_pos+2`), attend row1
   (`seq_len=1, total_kv=current_pos+2`) with row0 K/V already written; combine into `[2,out]`.
3. Launch counter (env-gated) per window; fail loudly if 0 (the lost-code no-op guard).
4. Re-run bisect at pos 3045: layer-7 |Δ| must drop to 0.0; check layers 8+ (11,15,… may seed).
5. If it collapses → attention confirmed; match reduction order inside the 2-row kernel to remove
   the per-row K/V re-read cost (rowwise attention is more expensive at long context — do not ship it).
6. Re-run held-out + diagnostic at long context; redo ablation with `attn` in the op list; check K8V4 on.

## Next steps (reordered; GRIM_MTP stays OFF until the gate passes)

1. **BLOCKED as written — eager MTP is not a supported config.** `GRIM_MTP=on
   GRIM_DECODE_GRAPH=0` fails loudly: `commit_graph_spec_state: graph slot is not a captured
   DecodeGraph; a fully-accepted M=2 verify window cannot commit recurrent state` (the
   `1548db42` guard). MTP verify's recurrent-state commit REQUIRES the captured graph, so
   there is no eager MTP CLI path. The D_m2 test bypasses this (it uses snapshot/restore
   directly, not the graph commit). **Consequence: the CLI token gate cannot run until the
   rowwise ops (linears + attention) are wired into the graph path (step 4).**
2. **Measure S** with the 2-launch experiment at 4k / 16k / 32k+ (median 3+ runs, no debug,
   penalty on). Sets the priority of the kernel fix: high S at 32k → fix is an optimization;
   S collapses at long context → the fix is what makes MTP worth shipping.
3. **Ollama baseline** on the same GGUF + prompts (TTFT + decode tok/s, median 3+ runs). No
   dependency on MTP; the headline speed goal still has no number.
4. **Graph path (now the prerequisite for any MTP gate).** `graph_m2` is the shipping path;
   rowwise linears + rowwise attention are eager-only. Needs per-row emit with pointer offsets
   + the same D_m2 and CLI gate on the graph path. Probably the largest remaining item, and it
   unblocks step 1.
5. **Kernel fix:** match the 2-row attention tiling + reduction order, with a per-op bitwise
   gate at real 27B shapes and long `kv_len` on both cards, mutation-tested.
6. **K8V4.** Experiment is Q8_1 only; the quantized-KV kernel may tile differently — check
   separately. Owner's target config; don't let it slip.

## Not started (owner's headline goals — do not lose behind MTP)

- **K8V4 KV cache**: not investigated. The 27B run currently uses Q8_1 KV arena (default);
  K8V4 is a separate goal (max context in constrained VRAM). The attention fix must be
  re-checked with K8V4 on, since the kernel choice differs by format.
- **Ollama / llama.cpp comparison**: not started. TTFT and decode tok/s vs llama.cpp on the
  same GGUF + prompts is still unverified — the speed target has not been checked at all.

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
  **Caveat: D_m2 is teacher-forced — the draft equals the forced token, so every window is
  accepted and NO rejects are exercised. Bit-exact D_m2 says NOTHING about recovery after a
  reject. The 27B CLI gate (MTP on vs off) exercises rejects + the penalty path and is the
  real end-to-end check.**
- No SIGABRT in one run with `RUST_BACKTRACE=1` (loose-end self-abort **not reproduced in one run**
  — NOT resolved; an intermittent abort needs many runs. Keep `RUST_BACKTRACE=1` and `ulimit -c 0`
  on EVERY run).
- Ablation redo (rowwise-attn ON, LOO each linear): alpha/out_proj/attn_out/attn_qkv
  each still produce >0.5 flips when off → all needed. Candidate set at long context =
  **{alpha, out_proj, attn_out, attn_qkv} + rowwise attention**; conv/scan bit-identical.
  **LOO only shows each op is necessary; the set is NOT yet confirmed sufficient (add-one-in /
  as-a-whole on the long held-out prompts with equal ids is pending).**

Shipping fix (next): match the 2-row kernel's reduction order (split-K / chunking) to the
M=1 tiling so row0 is bit-exact without two launches per full-attn layer. Do NOT ship the
rowwise-attention experiment itself (2 launches + per-row K/V re-read is costlier at long context).