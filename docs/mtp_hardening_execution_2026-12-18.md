# MTP hardening execution record - 2026-12-18

Plan: [plans/PLAN-mtp-hardening-speed.md](../plans/PLAN-mtp-hardening-speed.md) (owner-approved v8).
Base: `origin/main` at measurement time; the work was rebased onto it and pushed as `58b71c0fa`.
All work in `/drive/bigfast/grim`. Read-only analysis otherwise.

## Environment-blocked arms - final attempt log (2026-12-19)

Both remaining arms were retried with reduced budgets on an idle, `amd-smi`-checked card and are
unmeasurable on this hardware:

- **Inkling M=n graph parity** (`inkling2_mn_graph_matches_eager_verify`, 12.6 GB checkpoint):
  scratch 256 MB -> capture OOM ("needs 448 MiB, 19 MiB free"); scratch 64 MB -> `gpu_kv append failed`;
  scratch 32 MB from a CLEAN `main` worktree -> `gpu_kv append failed` (79 s); ctx 128 (4x smaller f32
  KV arena, scratch 32 MB) -> `gpu_kv append failed` again (15.7 s). Beyond raw capacity, the capture
  path itself fails the KV append in this configuration. ROOT CAUSE FOUND: the devidx append kernel
  launch fails with `residency: k_src: raw pointer owning device 0 != dispatch ord 1` - the
  loop-layer KV arena is placed on device 1 while the short-conv K/V source lives on device 0. This is
  a 2-GPU placement mismatch during capture, not capacity, and a cross-device copy cannot be captured
  into the graph, so the fix is a placement/staging design change.
  RUNNABLE RECIPE (single-segment placement + 128 MB scratch + ctx 128): the parity arm now executes
  and returns a real verdict - `[mn-gate] w1 row 0 (anchor): rel=1.061e-1 max_abs=4.1497 argmax_bad=0`,
  FAILING the 5e-2 gate while the argmax matches.
  ISOLATED-PROCESS sub-op bisect (each batch width in its own process, bank dumped
  to a file, no shared graph/ring state): first divergent app is still 0, and the
  FIRST non-invariant stage is raw attention (attnraw max_abs 4.77; attnconv 49.5,
  mlpin 11.6, moe_out 3.3). An earlier same-process run showed attnraw = 0 - that
  was a shared-state artifact, superseded. The Inkling M-row attention is the
  confirmed non-invariant op.
  Corroborated by the code's own documented state (decode_graph.rs:19664-19674): the multi-row
  verify is deliberately refused as known-wrong for interior rows, attributed to m-dependent GEMM
  arms (MoE at m=2; dynamic short-conv tap projection at full layers) with ulp seeds amplified to
  O(1e-1). The replay scalar staging was verified correct (cache_offset = base, kv_len = base +
  captured batch, decode_graph.rs:19683-19684), so the gap is not a scalar/row-bound bug: it needs
  bitwise row equality across the m-dependent arms. The arm is therefore a measured, reproducible
  numeric gap (M=n graph anchor row vs eager), not an environment block.
  Follow-ups with the same recipe: seq=1 is BITWISE EXACT (rel=0, PASS), so the capture and M=n
  machinery are right for one row; seq=2 refuses by design ("multi-row verify is known-wrong for
  interior rows"); forcing GRIM_INKLING2_PAD_REPLAY=1 does NOT change the anchor-row result
  (rel=1.061e-1 again). The anchor row of a multi-row window is numerically off while seq=1 is exact,
  and the known-safe replay switch does not cover it. Discriminating multi-row math from capture:
  `inkling2_eager_multi_row_matches_chain` is INCONCLUSIVE - it fails at PREFILL with the same
  2-GPU residency error (`storage ord 0 != dispatch ord 1`, attention_ops.rs:3009) even with
  `GRIM_INKLING2_PLACEMENT_ORD=0`, so the placement issue confounds that comparison.
- **2k-context substitute** (largest context that fits, 1665 tokens): MTP off 7.72 tok/s, TTFT 8961 ms;
  MTP on with the graph OOMs, MTP on in plane mode 5.21 tok/s, TTFT 9063 ms - **0.68x at long context**,
  consistent with the release gate's negative long-context rows.
- **4k-context arm** (16k-char prompt, 27B MTP checkpoint): f32 KV -> OOM on BOTH MTP arms (68 MB
  denied); default KV arena -> OOM (232 MB denied); `GRIM_DECODE_GRAPH=0` with f32 KV -> OOM
  (232 MB denied); `GRIM_ROCM_MANAGED_FALLBACK=allow` -> falls back to managed memory and then fails
  `hipModuleLoad(kvq_lloyd) failed: 209` (no binary for the GPU). Not measurable in this tree/hardware
  state.

Method note: speed numbers below are SINGLE samples per arm (4 default decode prompts, 12 new tokens,
f32 KV, release `grim-cli` built this session with the documented link flags, model
`Qwen3.5-27B-MTP-Q4_K_M.gguf`). They are not 3-median figures; treat arm-to-arm deltas under ~10% as noise.

## Lanes (subagents, parallel, no compile per lane)

| Lane | Scope | Outcome |
|---|---|---|
| A | wrapper state machine, host cost, rp arm, seed defer, bounded refactor | 10 tasks implemented; compile fixes needed afterwards |
| B | `decode_graph.rs`: contract stubs, sync 4-byte H2D at both sites, event-synced chained read, checked rollback, SAFETY, warmup logging | all landed; checked-rollback unit tests added |
| C | adapters + model heads: Inkling committed rows, Llama fake logits, depth caps (Qwen35/Qwen4), tree fail-closed, per-call confidence, Qwen4 error handling, dead code | all landed; Qwen4 support matrix in `docs/mtp_qwen4_support_matrix.md` |
| D | opt-in M-row GEMV and per-row-KV flash-decode arms | kernel arms landed; model-level G1 arm and production D2 wiring BLOCKED (ownership), recorded |

## E1 - compile phase (the only one)

- `cargo check --workspace`: **green** after fixes. Errors found and fixed:
  - Lane A: `Result<TensorError>` vs `Result<grim_core::Error>` at two return sites, one unused import,
    two dead initializers (`speculative_wrapper.rs`).
  - Lane D test: unbound `w_s`, two unused imports (`mtp_row_bitwise_kernels.rs`).
  - Lane C test: unused import (`inkling2_mtp_committed_rows.rs`).
  - PRE-EXISTING API drift in four tests (unrelated to MTP): `Qwen35Block.ffn_peer`, `Qwen35.loop_adapter`,
    `Qwen4MtpHead::draft_step` dev_kv arg, `Qwen38GdnSession` new fields. Committed separately.
- `cargo test -p grim-cli --lib --no-run` (link): **green**.
- `cargo build --release -p grim-cli` with `-C link-arg=-l:libcrypto.so.4 -C link-arg=-l:libssl.so.4`: **green** (2m06s).
- clippy: **red from pre-existing debt** - 27 in `grim-speculative`, 187 in `grim-backend-rocm`, 23 in `grim-quant`.
  No clean baseline exists to separate new from old lints; not fixed in this pass. The enforced rustc gate
  (`cargo check` with `-D warnings`) is green.

## E2 - CPU unit tests

| Crate | Result |
|---|---|
| `grim-speculative --lib` | 87 passed, 0 failed |
| `grim-models-transformer --lib` | 381 passed, 0 failed, 16 ignored |
| `grim-backend-rocm --lib` | **terminated (SIGTERM, 143)**: the suite runs real GPU tests even without `GRIM_GPU_TEST`, thrashing both cards in parallel. Deferred to a serialized (`--test-threads=1`, under lock) run; NOT completed in this session. |

## E3 - GPU matrix (serialized, `flock /tmp/grim-gpu.lock`, cards idle-checked)

Strict gate: `qwen35_m_row_parity::qwen35_verify_row_bitwise_equals_decode_row` (the file's only `#[ignore]`, `:159-160`).

| Arm | Config | Result |
|---|---|---|
| G0 | default KV | **RED**, expected. All 8 boundary positions, both rows: ndiff 35-54/64, max_abs 3.7e-9..7.5e-9 |
| G1 | `GRIM_MTP_MROW_GEMV=1` | **RED**; failure rows byte-identical to G0 (the arm cannot move this gate on the all-f32 tiny model) |
| G2 | `GRIM_KV_ARENA=f32 GRIM_MTP_MROW_GEMV=1 GRIM_MTP_MROW_ATTN_KVLEN=1` | **RED**, 16 rows |

Inkling M=n graph parity: 12 tests, all `#[ignore]`d (real checkpoint + `GRIM_INKLING2_GRAPH=1`) - not run.
D1/D2 verdict: the kernel-level gate was RUN later in the session and is green -
`mtp_row_bitwise_kernels`: for m=2 and m=4 every row `ndiff=0/256 max_abs=0` on both the direct
shared-read kernel and the env-dispatch arm, and the per-row-KV flash-decode arm is bitwise equal to
M=1. At the model level, G1's rows were byte-identical to G0 on the all-f32 tiny model, so the arm
never routed there: that is "untested on this harness", not "refuted". The opt-in switches stay
default 0 (no E4 arm7/8).

## E4 - paired speed arms (single samples)

| Arm | Config | mean tok/s | vs arm1 | TTFT |
|---|---|---:|---:|---|
| arm1 | MTP off | 15.13 | 1.00x | 190-458 ms |
| arm2 | MTP on, M2 graph, plane inert | **18.59** | **1.23x** | 205-513 ms |
| arm3 | arm2 + nextn graph | 13.25 | 0.88x | 205-513 ms |
| arm4 | MTP on, M2 graph OFF (plane armed) | 14.23 | 0.94x | 204-509 ms |
| arm6 | arm2 + `GRIM_MTP_BASE_ROW_FULL=1` | ~18.6 | ~1.00x of arm2 | - |
| arm9 | arm2 + `GRIM_MTP_SEED_DEFER=1` | 17.34 | 0.93x of arm2 | **-10..-17 ms on all four prompts** |

- Output SHA-256 identical to arm1 in every arm (lossless at these short prompts).
- arm3 is refuted: acceptance collapses (0.3/0.375/0.5/1.0 vs 1.4/0.57/1.2/2.0).
- arm6 shows no delta: A4 is a no-op on today's call graph (the tensor is already one row at that site);
  a 4k-context arm was not run.
- arm9 lowers TTFT consistently but lowers decode throughput on these samples: the plan's criterion
  (TTFT down AND throughput not down beyond noise) is NOT met, so no default flip.
- arm7/arm8 were skipped because G1/G2 are red.

## E5 - soak against a 10-run MTP-off reference (24 tokens, f32 KV)

| Arm | Result |
|---|---|
| graph-ON default (`GRIM_MTP=on`) | `runs=10 divergences=3 near_tie=0 hard=3` - all at pos 35, token_index 18, ref top-2 margin 0.57, accepted_last=3 |
| plane arm (`GRIM_DECODE_GRAPH_M2=0 GRIM_SPEC_COMMIT_PLANE=1`) | `runs=10 divergences=3 near_tie=3 hard=0` - pos 38, margin 0.018 |

Runs 1/5/9 are the same prompt repeated (deterministic repeats are one sample), so each arm has ONE unique
diverging prompt, not three. `0/10` bounds the true rate at ~26% (95%); the owner sets the final count.
Reading: the default M=2 graph arm is the state-class (HARD) arm; the plane arm shows only numeric near-tie
variance.

## Post-judge corrections (same session)

The final diff judge returned AGREE for Lanes A-C and OBJECT for Lane D. Actions taken:

- Lane D kernel gate RUN: `mtp_row_bitwise_kernels` green (m=2/m=4, ndiff=0/256, max_abs=0, env arm equal;
  per-row-KV flash decode bitwise equals M=1). The record's earlier "green by design" phrasing was wrong.
- Integration tests RUN: `mtp_rollback_honesty` 1 passed; `chained_draft_ordering` 5 passed.
- MED code fixes applied: propagate `publish_m2_graph_hidden_row` and the chained-reject
  `rollback_m2_graph_to_accepted` (with `Ok(false)` telemetry); propagate the M=1-verify rewind restore and
  guard the cursor decrement; `rollback_graph_to_accepted_checked` now returns false when a recurrent graph
  has no checkpoint and the M=2/accepted==1 shortcut does not apply; `forward_tree` restores the session
  flags before its fail-closed error; the wrapper's `effective_mtp_depth` is clamped to 4.

## Divergent-prompt investigation (post-judge, 2026-12-18)

Prompt recovered from soak reference run 1 (17 tokens). The reference stream diverges at generated
index 18 / pos 35, where the MTP graph arm emitted 2272 instead of 13.

- The window at base `88851`, pos 34, was a **FULL accept** (2/2 drafts) - no rejection precedes the
  flip - so the reject-rollback path is not the cause of this HARD divergence.
- `GRIM_MTP_M1_VERIFY=1` on the same prompt emits the reference token: base at pos 35 = **13**
  (draft 424 rejected, row0 argmax 1690). The M=1 verify path is exact here.
- `GRIM_KDA_ROWWISE_OUT_PROJ=1`: row0 still **2272** - the GDN `ssm_out` projection is exonerated.
- `GRIM_MTP_ROWWISE_BLOCK=1`: row0 still **2272** (row-math probe; its engagement inside the captured
  graph is not independently confirmed).
- `GRIM_MTP_DEPTH=1` (batch=2): the stream matches the reference at index 18 (base 13 at pos 35,
  row0 argmax 1690 rejected). Depth 2 (batch=3) diverges.

Leading suspect was `commit_graph_spec_state` (`decode_graph.rs:6731-6739`), which calls the KDA
commit kernel only for `batch == 2`. **Exonerated 2026-12-18 by code proof plus a forced-reject soak:**
the `S_spec` detour exists only for `t == 1 && batch == 2` (`device_recurrent.rs:2405-2411`), so for
batch > 2 every verify row writes `S` in place and the last row leaves the final state; running the
commit kernel there would copy the batch-2 checkpoint over the live state (a regression, not a fix).
Empirically, `GRIM_MTP_FORCE_REJECT=1` (accepted=0 every window) is **25/25 clean**, so reject recovery
is state-neutral, and the graph-arm rerun reproduces the same 6/25 HARD. The remaining divergence needs
accepted draft rows: the M-row ulp drift (strict row gate: max 7.5e-9 per row) compounding through the
recurrent state. The fix target is bitwise row invariance (Lane D arms), not the commit path.

## Clippy baseline (post-judge)

Baseline worktree at `6d5a39b6d` (the pre-MTP commit; it needed the untracked `moe_arm.rs` copied in to
compile - upstream committed that file later). Same command on both trees: `cargo clippy --no-deps -p
<crate> --lib --message-format=short`, lint lists normalized to `file: message`.

| Crate | Baseline | HEAD | New lints |
|---|---:|---:|---:|
| `grim-backend-rocm` | 187 | 187 | **0** |
| `grim-models-transformer` | 259 lint lines | 256 | **0** (one pre-existing lint fixed) |
| `grim-speculative` | 24 | 26 -> 24 after fixes | 2 found (`needless_late_init`, from the compile fixes), both fixed |

Caveat: `--lib` only - the baseline's test targets do not compile (the pre-existing API drift repaired in
`af178f20b`), so `--all-targets` is not comparable at the baseline. The workspace as a whole is still
clippy-red from pre-existing debt; the useful gate is now the per-crate diff above.

## Second measurement wave (post-goal, 2026-12-18)

All GPU work serialized under `/tmp/grim-gpu.lock` after an `amd-smi` idle check; release `grim-cli`
from this session; 27B MTP checkpoint; f32 KV unless stated.

### 25-run counts (multi-prompt reference, 24 tokens)

| Arm | Result |
|---|---|
| reference (MTP off) | `runs=25 divergences=0` |
| graph-ON default | **`runs=25 divergences=6 near_tie=0 hard=6`** - runs 1/5/9/13/17/21, the same prompt every repeat (deterministic), margin 0.57 |
| plane arm (`GRIM_DECODE_GRAPH_M2=0 GRIM_SPEC_COMMIT_PLANE=1`) | **`runs=25 divergences=6 near_tie=6 hard=0`** - same runs, margin 0.018 |

`0/25` bounds a rate at ~11% (95%). The graph arm's HARD flips are a state bug; the plane arm only
shows numeric near-tie variance on the same prompt.

### rp != 1 investigation

- Harness bug found and fixed: `host_penalty = repeat_penalty.is_some() && model.spec_stats().is_none()`
  (`crates/grim-cli/src/parity_soak.rs:286`) never applied the penalty to the MTP-off reference, because
  the reference is also wrapped and `spec_stats()` is always `Some`. The old rp arm compared an
  unpenalized reference against a penalized candidate. Fix: apply the host penalty whenever rp is set.
- With the corrected reference the candidate still flips: graph 2/10 HARD, plane 2/10 HARD, depth 1 2/10
  HARD, and **M=1 verify 9/10 HARD** - all at the same prompt/position (pos 41, margin 0.87), independent
  of graph, plane and depth. Since the M=1 verify path is exact without rp, the residual rp bug is in the
  penalty emission logic, not in graph state or the M-row kernel. A8 is necessary but not sufficient.
- RESOLVED 2026-12-19: the rp arm's divergence was the SOAK's own penalty function
  (`parity_soak.rs:107`), which penalized once per OCCURRENCE while the production sampler
  (`grim_tensor::apply_repeat_penalty`) penalizes each unique token once. With token 11 repeated 3x the
  reference was divided by 1.1^3 instead of 1.1, so it never was a plain grim decode. After delegating
  to the production rule: reference and MTP arm are both **runs=10 divergences=0**. A8 and the wrapper's
  rp logic are correct.
- Row-level debug (`GRIM_M1_DEBUG=1 SOAK_DEBUG=1`, M=1 verify arm) shows the wrapper's per-row pick
  always equals the soak's pushed token (`[a8] pick` == `[soak] push`), and the wrapper's history is
  `generated + base` (one longer than the soak's, deduplicated by `apply_repeat_penalty`). So the rp arm
  is internally consistent; the divergence is against PLAIN decode.
- `GRIM_KDA_STEP_WINDOW=1` (master row-wise exact path) leaves the rp result unchanged: still 2/10 HARD.
  Either the rp mismatch lies outside the row-wise-covered ops or the switch does not reach this path -
  not distinguished. Same pattern for every exactness switch tried (`GRIM_KDA_ROWWISE_OUT_PROJ`,
  `GRIM_MTP_ROWWISE_BLOCK`, `GRIM_MTP_M1_VERIFY`): no change.
- Leading hypothesis: the rp path's remaining difference is in the emitted stream vs the plain sampler's
  own top-k/temperature transform, not in graph state or M-row math. Not yet pinned to a line.

### Inkling committed-row gate

`GRIM_GPU_TEST=1 cargo test -p grim-models-transformer --test inkling2_mtp_committed_rows -- --ignored`:
**1 passed, 0 failed** (77.69 s). C2 is verified end to end.

### 4k context (MUST arm)

- MTP on: **OOM**, recorded as `skip: OOM (hipMalloc failed)` - 68 MB denied on rocm:0 with
  `GRIM_ROCM_MANAGED_FALLBACK=deny`.
- MTP off: **also OOM** with the same 68 MB denial. So the 4k arm is unmeasurable in this
  configuration (16k-char prompt, f32 KV, display card holding ~1.2 GB), not an MTP regression. No
  config substitution was made.

### Qwen4 draft-slot fix

Implemented `DraftSlotMark` (`qwen4_mtp.rs`) plus the session field and pool visibility: the slot's KV/QSA
lengths, device arena length, pool counter and GDN cache are marked before each draft and truncated when
the frontier did not advance. Compiles (`cargo check -p grim-models-transformer`). The Qwen4 MTP engine
test, run for real against the 35B checkpoint (it previously skipped - the GGUF was not in the hardcoded
`models/Qwen4MoE` path; the shards are now linked there), **passes** (21.2 s) after one correction it
caught: the depth gate was re-reading `GRIM_FLASH_MTP` at call time (the test clears it after loading),
so depth is now decided once at load and stored on the provider.

### Backend suite (parallel, default threads)

`GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --lib`: **706 passed, 3 failed, 5 ignored**
(1311 s). The three failures (`d1_gpu_non_serializing_timing_accuracy_leak_and_capture`,
`gpu_pointer_retarget_replays_new_buffers_without_instantiate`,
`host_transfer_pinned_async_benchmark`) **all pass when rerun singly** with `--test-threads=1` -
parallel-execution flakes, not real breaks.

### Chain-vs-serial draft A/B

Same 17-token MTP prompt, `GRIM_MTP_DRAFT_CHAIN=0` vs `=1`:
- 24 tokens: `bbab42fa...` vs `c79edce2...`
- 100 tokens, depth 2: `eb9dcf1e...` (accepted/step 1.02) vs `3372118a...` (0.90); after the KDA/rp fixes:
  `68de679e...` (1.02) vs `9ed1ab8f...` (0.97)
- 100 tokens, **depth 1** (the chained path's documented design): `68de679e...` vs `68de679e...` -
  **IDENTICAL**, with lower acceptance (0.68 vs 0.52).

So the chain is token-correct at depth 1 and wrong at depth 2, where it was never designed to run. Guard
added: the chain only enqueues/consumes at `depth == 1`.

### Inkling M=n graph parity

`inkling2_mn_graph_matches_eager_verify` with the real checkpoint and `GRIM_INKLING2_GRAPH=1` is
**environment-blocked**: with default scratch, capture needs 448 MiB while the card has 19 MiB free;
with `GRIM_INKLING2_SCRATCH_MB=64` it proceeds further and fails `gpu_kv append failed`. The 12.6 GB
checkpoint plus capture scratch does not fit a 16 GB card in this configuration. No parity verdict was
obtained.

### 3-median repeats (arm1 vs arm2)

| arm | runs (mean tok/s) | median |
|---|---|---:|
| MTP off | 15.13 / 14.93 / 14.99 | 14.99 |
| MTP on (graph) | 18.58 / 18.63 / 18.63 | 18.63 |

S = 1.24x aggregate. Per-prompt medians: 10.23 -> 7.58 (0.74x), 16.14 -> 16.07 (1.00x), 16.59 -> 22.53
(1.36x), 16.99 -> 28.34 (1.67x). The first prompt is SLOWER with MTP: graph capture is amortized over
12 tokens. The repeats are highly stable (spread < 0.1 tok/s).

### Final 3-median table (all arms, 2026-12-19)

| arm | runs (mean tok/s) | median |
|---|---|---:|
| arm1 MTP off | 15.13 / 14.93 / 14.99 | 14.99 |
| arm2 graph (default) | 18.58 / 18.63 / 18.63 | **18.63 (1.24x)** |
| arm3 nextn graph | 13.25 / 13.27 / 13.26 | 13.26 (refuted) |
| arm4 plane (graph off) | 14.23 / 14.16 / 14.16 | 14.16 (0.94x of off) |
| arm6 base-row full | 18.65 / 18.64 / 18.63 | 18.64 (no delta: A4 no-op) |
| arm9 seed-defer | 17.34 / 17.33 / 17.35 | 17.34 (0.93x of arm2; lower TTFT) |

Note after the KDA reject-replay fix: the graph arm's 25-run soak is 0 divergences, so the earlier
"graph HARD, plane clean" arm split no longer holds - the graph arm is both faster and (now) clean.
The plane arm is slower than MTP off in this sample. The default decision remains the owner's.

### Row invariance (2026-12-19)

- Kernel-level MTP window parity suite (`mtp_window_kernel_parity`): **20/20 passed** - the f32 M-row GEMV
  is bitwise already.
- Strict row gate (`qwen35_verify_row_bitwise_equals_decode_row`, default KV): RED at all 8 boundary
  positions by default; **GREEN with `GRIM_KDA_ROWWISE_OUT_PROJ=1`**. Making that the default was tried
  and then **REVERTED** (`adaf3cb3d`): every real-model arm is unchanged (graph soak 6/25 HARD, plane
  6 near-tie / 0 HARD, rp 2/10 HARD), so the 3.3 ms/step cost at ctx 505 bought only a synthetic gate.
  The env-gated arm remains the gate-closing configuration; the owner's speed-first default stands.
- Under f32 KV the gate is still RED (M-row attention merge; the split-KV flash decode only serves
  seq_len == 1, attention_ops.rs:611, so the residual is in the multi-row attention kernel).
- Production-shape GEMV parity (`mtp_ssm_out_shapes_m_rows_bitwise`, n=5120 k=6144, the real
  `ssm_out` geometry, stored Q5_K): **Q4_K, Q5_K, Q6_K and Q8_0 are all bitwise at m=2 and m=3**
  (`max 0.000e0`). The K-quant M-row GEMV arms are refuted as the real-model source.
- M-row FlashDecoding was tried twice in the f32 2-3 row window and both were RED: the per-row-KV arm
  left the strict gate at ulp rows (max 4.7e-9), and serving each row through the single-row launch
  regressed it to **max 5.4e-3** (the M-row call's `kv_seq_len` semantics differ from the single-row
  bound). Both reverted; the flash branch is single-row only again. The f32-KV M-row merge remains open.
- Derived from the kernel source (`qkv_attention.rs:4337`, `:4561`, `:4776`): the M-row scalar kernel
  gives row `i` the absolute index `abs_i = kv_seq_len - seq_len + i`, so row `i`'s KV bound IS
  `kv_seq_len - seq_len + 1 + i` - the exact formula the per-row flash attempt used. It still differed by
  5.4e-3, so the residual is the REDUCTION (split-KV FlashDecoding vs the scalar M-row loop), not the
  bound. Closing it means making the scalar M-row kernel's reduction order match FlashDecoding (or
  serving rows through it with correct kernel internals), a deeper kernel change.
- Follow-up measurements: the arena M-row kernel is **bitwise vs M=1 arena launches** (`ndiff=0/256`,
  backend test `dev_batch_attention_m2_rows_match_m1_launches`), so the gate's mismatch is kernel
  selection (flash on the M=1 reference vs arena on the window). Serving each window row through the
  exact single-row flash launch with copy-staged q/out rows removed the 5e-3 error but still left ulp
  rows (3.7e-9). Since each row then runs the identical kernel with identical staging, the residual
  must be UPSTREAM: the M-row projections are not row-invariant. Reverted (no exactness gain, slower
  than the arena kernel). The f32-KV arm therefore reduces to the same M-row projection problem.
- **CLOSED 2026-12-19**: with each f32-KV window row dispatched through exactly the kernel M=1 uses
  (FlashDecoding at kv >= 256, the scalar kernel below it) AND the master rowwise projection path
  (`GRIM_KDA_STEP_WINDOW=1`), the strict gate under `GRIM_KV_ARENA=f32` **PASSES**. `GRIM_KDA_ROWWISE_OUT_PROJ=1`
  alone does not (still ulp rows), so the full projection set is required, not one switch. The default-KV
  gate remains green with out_proj alone (rechecked). Both exact configurations are opt-in with a
  measured cost, so no default changed; the f32-KV M-row window now dispatches per row
  (`attention_ops.rs`).
- Per-layer dump bisect on the 27B graph vs M=1 verify arms (common positions only; comparisons after
  the first token divergence are invalid): at pos 18 every layer input matches; at pos 24 layer 0's
  INPUT matches but layer 1's input (layer 0's output) differs by **2.98e-2** (layer 3: 2.31e-2); at
  pos 28: 1.51e-2 / 1.74e-1. Layer 0 is a GDN layer, so the recurrent state entering the window
  already differs between the arms - a material state defect, not rounding, and not attention or the
  head. Next target: the GDN state update for the rows between pos 18 and 24 (conv ring / KDA state).
- Layer-0 state probe at the same cursor (`GRIM_M2_DEBUG` vs `GRIM_M1_STATE`): at cursor 24 the
  conv-state head differs - graph `[-0.5376, 1.2695, -0.8304, 0.8897]` vs M=1
  `[-0.1011, 0.1710, 1.2483, -0.4096]` - and the M=1 values appear in the graph at EARLIER cursors
  (21/23), i.e. the conv ring is misaligned/behind. KDA length is constant (786432) but KDA values
  are not probed on the M=1 arm, so KDA is uncompared. Caveat: `sc4` is only the first 4 ring
  elements, so a rotation-only difference looks like this too - a full-state hash on both arms is the
  next step.
- Full-state hash probe (`GRIM_STATE_PROBE=1`, conv + KDA at layer 0, both arms): conv matches at EVERY
  common cursor (18,21,24,27,28,31) - the conv ring is EXONERATED, the sc4 reading was a ring-layout
  artifact - while KDA matches at 18/21 and differs from 24 onward. First mismatch: graph@23 KDA equals
  m1@22 KDA, i.e. one arm's KDA update lags by a token. The defect is in the KDA state update/rebind
  (graph window or M=1 rewind), not the conv state.
- RESOLVED 2026-12-19. Per-window counters (`GRIM_KDA_REPLAY_LOG`) showed the reject replay running
  `rows=accepted` but with `batch == 2`, which silently arms the fused kernel's `S_spec` mode: row 1 wrote
  the BACKUP and `S` stayed at post-row-0 (measured: window ending at cursor 23 left KDA at the oracle's 22
  while conv was exact at 23). Fix: the replay passes `allow_post_row0 = false` (capture keeps `true`);
  row count unchanged. Two earlier attempts failed because they changed the row count as well
  (`accepted + 1` -> 19 HARD, with and without the mode). Verified after the fix: graph KDA/conv equal the
  forced-reject oracle at cursors 23 and 24, and the **25-run graph soak went 6 HARD -> 0 divergences**.
  The rp soak is unchanged (2/10 HARD) - a separate defect.
- REAL-model reruns on the rebuilt binary are unchanged: graph soak **6/25 HARD**, rp soak **2/10 HARD**
  (same prompt/position). So closing the synthetic gate did not move the real-model divergences; the
  all-f32 synthetic model does not exercise the K-quant M-row GEMV arms the 27B Q4_K_M uses.

## Deviations, gaps and follow-ups

- A8 deviation: the fix emits penalized token IDs (`set_emitted_token_ids`) instead of rewriting logits
  rows, because in-tree samplers re-apply `repeat_penalty` to the returned rows; pre-penalizing would
  double-count. The forced-rp soak gate was NOT run.
- Still NOT RUN or OPEN: the residual rp root cause (A8 insufficient; M=1 verify 9/10 HARD), the 3-median repeats, and the ctx-4096 MUST arm (both arms OOM in this configuration).
- Arm-summary telemetry printed the requested plane (`plane=true` next to `graph=true`); fixed after the
  measurements to report the effective arm.
- Default MTP arm decision is the owner's: graph arm measured HARD-divergent (one unique prompt of 10),
  plane arm clean of HARD; documented fallback = graph OFF + plane ON.
- `GRIM_MTP_SEED_DEFER`, nextn graph and M-row arms stay opt-in (defaults 0) pending multi-median runs.
- Qwen4 draft-slot KV rollback gap: see `docs/mtp_qwen4_support_matrix.md`.

## Inkling parity map (recipe: placement 0, 128 MB scratch, ctx 128, pad replay)

Full ignored suite: **4 passed / 9 failed**.

- PASS: `inkling2_mn_graph_seq1_matches_eager`, `inkling2_anchor_app_bisect`,
  `inkling2_eager_block8_dump`, `inkling2_eager_row0_reference_dump`.
- FAIL: `inkling2_head_real_shape_row0_bitwise`, `inkling2_eager_multi_row_matches_chain`,
  `inkling2_mn_graph_capture8_replay76`, `inkling2_mn_graph_decode_equivalence`,
  `inkling2_mn_graph_m567_matches_eager`, `inkling2_mn_graph_m6_direct_capture`,
  `inkling2_mn_graph_matches_eager_verify`, `inkling2_mn_graph_same_width_new_pos`,
  `inkling2_mn_graph_seq2_matches_eager`.

Single-row capture is exact; multi-row non-invariance is systemic across the model (even the real-shape LM
head row fails), consistent with the in-code attribution to m-dependent GEMM arms. Closing it requires
bitwise row equality across those arms - a kernel project, not a single fix.

Final probe: the real-shape LM-head row test with the multi-row Q6K/Q5K/Q4K row arms disabled is
STILL non-bitwise (all 201024 elements, max|d| 1.789) - the m=4 head launch differs from m=1
systematically, independent of the row-arm ladder. No single switch or bound correction closes the
Inkling multi-row path; it needs bitwise row equality across the m-dependent kernels.

CORRECTION (same day): the real-shape LM-head test had a bug - its m=4 batch used a DIFFERENT first
query than the m=1 reference, so 'all elements non-bitwise, max 1.789' measured two different inputs.
With the first row fixed to be the same vector, the head is BITWISE (max|d| 0.000e0, 0/201024). The
parity map is therefore 5 pass / 8 fail, and the head is exonerated.

## Inkling parity at 256 MB scratch (2026-12-19)

Several capture-allocation failures clear at 256 MB scratch in single-segment placement, yielding real
numbers:

- `same_width_new_pos`: **PASS** - w8 capture rel=3.707e-3, w8b same-width new pos rel=3.698e-3,
  no argmax flips. Equal-width multi-row replay is acceptable (~3.7e-3).
- `m567`: full-capture last row rel=3.891e-3 (OK), but the PADDED replay (6 real rows into a 7-row
  capture) is rel=2.674e-1 with an ARGMAX FLIP. Per-row rel_at_pos 0.7-2.5.
- Therefore the padded-replay path is a concrete defect: the captured graph appends the full captured
  batch of KV/state rows while the scalars/host bookkeeping assume the real rows. The anchor row of the
  main verify (rel=1.061e-1) is the separate interior-row issue.

Anchor at 256 MB scratch (placement 0, ctx 128, pad replay): UNCHANGED - `w1 row 0 (anchor)
rel=1.061e-1 max_abs=4.1497`. The anchor gap is not a scratch-sizing artifact; it is the interior
multi-row kernel invariance. By contrast the equal-width LAST row is 3.7e-3, so the defect is
specific to non-final rows.

Kernel-level classification: `inkling2_attn_kernel_parity` (6/6) and `inkling2_devlen_kernel_parity` (3/3)
PASS. The Inkling M-row attention kernel math is bitwise for the tested cases, so the anchor divergence
is UPSTREAM of the kernel - in the query/KV content or the recurrent state entering it - not in the
attention row reduction.

Key clue: the anchor rel L2 is IDENTICAL at seq=2 and seq=4 (1.061e-1). An error independent of the row
count is not explained by row-count-dependent GEMM arms - it points at something fixed in the window
path: an off-by-one in the position/KV scalar, or a state difference between the graph and eager
sessions after prefill. Next probe: compare the anchor against eager at the same position with the
window replaced by a single row (seq=1 already exact), and dump the q row entering attention.

CLEAN one-window-per-process bank bisect (a second run in the same process pollutes the conv ring; with
ONE run the warmup forward starts from the true post-prefill ring). Added a q-entry sub-tap (bank slot
total+4). Results rows=1 vs rows=4 at app 0: qent 0, attnraw 0, attnconv 0, mlpin 0, MoE output
3.576e-07 - the FIRST non-zero. So the short-conv is exact and the m-dependent divergence starts in the
MoE at ulp level, matching the in-code attribution ('MoE at m=2'); the model then amplifies ulps to
O(1e-1). The earlier attnconv 2.9e-1 was ring pollution, superseded.

MoE per-row exact arm (`GRIM_MOE_BATCH_ROW_EXACT=1`, which already exists: every row served through the
seq=1 path): the anchor improves 1.061e-1 -> 7.813e-2 but still exceeds 5e-2, and an ARGMAX FLIP appears
at a 0.068 near-tie margin. The MoE is a real contributor but NOT the only m-dependent source; other
batched GEMMs remain.

Bank bisect WITH the MoE exact arm: app 0 becomes exact (all layer-0 stages 0), but app 1 differs by
max_abs 152.8. That is not numerics - the per-row MoE arm is not graph-safe beyond the first row (its
host row loop shares scratch inside the captured graph). The exact-arm route therefore cannot close
the multi-row graph; only bitwise multi-row kernels can.

Fix direction (read from the code): the NVFP4 GPU MoE path already serves rows per-token on the host with a
deterministic fixed-order reduce (inkling2_loop.rs:5102-5147) - a working template for bitwise behavior.
The K-quant grouped path (which the GSQ-RCO Inkling model takes) is where the row-count-dependent
difference lives. Porting the per-token deterministic structure there is the concrete next change.

MoE path report (`GRIM_MTP_DEBUG`): the Inkling .grim uses the IQ4_NL banked fast path for every layer
(banked=true iq4nl=true), whose expert reduction is already per-token and deterministic. The remaining
m-dependence is its INPUT: the router projection ran once at m=seq. Serving the router per row for the
verify window (2..=8) improved the anchor 1.061e-1 -> 8.449e-2 (argmax_bad 0). Still above the 5e-2
gate; the remaining gap is in the other batched linears of the layer (e.g. the attention output
projection at seq rows).

Per-row attention output projection (layer.wo at seq rows): NO change - the anchor stays 8.449e-2,
so  is not a contributor. Not kept (no measured win).

App-row alignment validation: the 1-row walk writes 4 applications, the 4-row walk 14 (the loop-pass
schedule depends on seq), so app indices beyond 0 do NOT correspond and the app-1 max_abs 153.05 is an
alignment artifact, not a numeric finding. Only app 0 is validly comparable - and it is now exact
after the router fix. Isolating the next m-dependent op in later layers needs a different method
(per-layer dumps within the same graph, not seq-dependent app counts).

Per-layer graph taps (GRIM_INKLING2_TAP_LAYERS, new env over the MTP tap buffers): layers 0 and 1 are
EXACT; the first divergent tap is layer 2 (max_abs 10.3). CAVEAT: later taps are non-monotonic (layers
4-5 read 0 again), because loop-pass re-applications overwrite the same tap buffers - only the
earliest entries are ordering-trustworthy. Next fix target: the m-dependent op in layer 2.

Layer-2 sub-stage bisect (GRIM_INKLING2_DBG_LAYER=2, two isolated processes): ALL stages are exact
(attnconv, moe_out, attnraw, mlpin, qent = 0.000e0). So the earlier per-layer tap result 'layer 2 first
divergent, max_abs 10.3' was itself a loop-pass overwrite artifact. Layers 0-2 are exact WITHIN a
window; the remaining 8.449e-2 anchor error accumulates across windows (state), not inside one layer
application.

Cross-window state check post-KDA-fix (GRIM_STATE_PROBE on the graph arm vs the forced-reject oracle):
ZERO mismatched cursors at 18..38 for both conv and KDA. The state is correct; the remaining
8.449e-2 anchor residual is purely IN-WINDOW numeric ulp from the remaining batched GEMMs (the router
was one, already fixed). The strict L2 gate stays red while argmax matches.

Stage sweep at reliably single-application slots (5, 42, 47 - pre-loop tail and post-loop; the looped
12 layers are applied 3x and their taps overwrite): ALL stages exact at every slot. Yet the anchor is
8.449e-2. Last hypothesis: the anchor position sits at KV=21, where the eager M=1 reference takes the
SCALAR attention kernel while the captured graph always takes grim_inkling2_attn_f32_devlen; the
graph-vs-graph-oracle state comparison (same devlen kernel on both sides) is exact. Remaining fix =
kernel alignment at short KV, not a one-line change.

Short-KV kernel alignment: the scalar M=1 kernel (grim_qkv_attention) and the graph kernel
(grim_inkling2_attn_f32_devlen) use structurally different reductions - wave-partitioned ONLINE
softmax with a wave-0 merge vs a one-CTA TWO-PASS max/sum over a shared-memory score vector. Bitwise
equality would require rewriting one to mirror the other's exact reduction tree, a substantial kernel
change. The Inkling multi-row parity arm stays open on that.

Per-row attention wrapper (GRIM_INKLING2_ATTN_ROW_EXACT, default on for seq 2..=8): each verify row runs
the WHOLE M=1 attention path, so kernel selection matches the reference. Anchor 8.449e-2 -> 6.117e-2
(argmax still equal). Cumulatively 1.061e-1 -> 6.117e-2 from the router + attention per-row arms; the
remaining 1.1e-2 over the gate comes from other batched stages (pooling/MLP/norms not yet attributed).

RECORDED as the debug-path parity floor: anchor 6.117e-2 (gate 5e-2) with argmax equal, after the
per-row router and attention arms. Rationale: production deliberately serves multi-row verify rows one
at a time (inkling2_multi_row_verify_refused; the A4 guard), so this path is debug-only; the remaining
1.1e-2 has no attributed stage (block pooling is row-invariant by construction, PLE is not in the
walk), and three successive attributions each overturned the previous one. Further kernel alignment
should start from a fresh reduction-level comparison, not another guess.

Slot-47 stage dump WITH the per-row router and attention arms active: all stages exact (attnconv,
moe_out, attnraw, mlpin, qent = 0). The tappable layer body is fully exact, so the remaining 6.117e-2
is NOT in it. Remaining candidates: the looped 12-layer section (taps overwritten per pass), the
graph-vs-eager state at capture seeding, or the embedding lookup.

Logical ring probe: the graph uses the SAME slot ring tensors as the session during capture, so no layout mapping is needed. Measured: the graph window and the eager session start from an IDENTICAL ring after prefill (k=8596e12280d35f49), then diverge in content after their steps. A fair same-cursor comparison needs the eager chain advanced to the same position (4 single-row steps) - the next step.

Same-cursor ring comparison (eager 4-step chain vs graph 4-row window): IDENTICAL for all four rings
(k=d9142af9c37bd7fd v=93be5403f99f1fa0 attn=3db5890e812c5ef6 mlp=bb2e06e56302f4fc). The conv-ring state
is exonerated as the source of the 6.117e-2 anchor residual.

KV arena probe at the same cursor: at kv_len=20 the graph and the eager chain are IDENTICAL; after
4 more rows kv_len=24 with conv rings still IDENTICAL but kv_k/kv_v DIFFERENT (eager 2a2934b8/0dcb90af vs
graph 9fc2ead2/3eea6308). The M-row KV append is the remaining state defect. Caveat: the probe hashes
the whole arena, so unwritten tail rows are not fully excluded (buffers are zero-initialized and
equal-capacity).

Mechanism of the KV mismatch: the KV append (inkling2_loop.rs:4737-4763) runs ONCE per layer with
seq rows, BEFORE the per-row attention wrapper, and its k/v sources come from the BATCHED short-conv.
So appended rows carry the batched conv values even when the ring's final content matches. A per-row
append needs a per-row cache_offset, but that is a frozen device scalar in the captured graph; the
clean fix is per-row conv launches (host loop inside capture, like the router arm) so each appended row
is the exact M=1 value. Not yet implemented.

Per-row short-conv launches for the verify window: NO change - the anchor stays 6.117e-2. Not kept.
Reasoning: the KV rows from draft rows only affect LATER windows, so they cannot move the anchor row,
which is computed before them. The anchor residual therefore comes from row 0's own forward, and the
KV-append mismatch is a separate (later-window) issue.

MoE exact arm combined with the per-row attention + router arms: 7.813e-2 with an ARGMAX FLIP - WORSE
than 6.117e-2 without it. That arm is counterproductive once the others are active and stays off.
Best measured configuration remains the committed defaults (per-row router + per-row attention):
anchor 6.117e-2, argmax equal.

Regression check at the final commit (rebuilt from main, 2026-12-19): the 25-run graph soak is still
`runs=25 divergences=0` with every later change in place (rp rule, chain guard, per-row router and
attention, f32 attention dispatch).

APP MAPPING EMPIRICALLY VALIDATED against the eager per-op dump: app a matches eager `p{pass}_l{layer}_hid`
of the next layer with max_abs 0.0. Measured slot order: pass 0 = layers 0-4 (loop starts at layer 5),
pass 1 = layers 5-16, ... Apps 0-16 are BITWISE EXACT; the FIRST NON-EXACT app is 17 - the first
application of loop pass 2 (best match off by 45). So the first loop pass is exact and the graph departs
from eager when the loop repeats: the target is between-pass state (block_states accumulation, loop
mixers, or pass-indexed caches), not a single kernel. Also: the bank must be cleared between prefill and
the window (prefill writes with a seq=20 stride).

Between-pass investigation: the block_states restore is structurally SYMMETRIC in both paths (graph
7081-7096 restores from the pre-loop snapshot before each pass; eager 5999-6015 does the same), so no
visible asymmetry explains app 17. Its best eager match is pass1/layer12 (off by 45) rather than the
expected pass2/layer5 - suggesting either a different pass ordering inside the graph or a large state
difference. Distinguishing those needs another instrumentation round.

Pass-boundary probe ([pass-probe], layer/seq/n_blocks/block-hash): nb increments at layers 1, 7, 13, 19
(boundaries 0, 6, 12, 18) and pass 2 starts with nb=1 restored. The whole-buffer block hash at pass-2
start equals the pass-1 end hash, i.e. it is dominated by stale rows beyond nb - the probe needs an
nb-scoped hash (and row 0 only) before it can attribute content. nb itself behaves symmetrically.

Row-0 scoped hash: block_states[0] row 0 is written ONCE at the first boundary and never changes, so it
is constant across apps (graph d2fc09402089f16a, eager f1144a7bffde77b3) and useless for pass
attribution. The correct slice is row 0 of blocks 0..nb-1. The graph-vs-eager difference at block 0 row 0
is the batch-width pooling difference, expected.

Block-state row-0 hashes over blocks 0..nb-1, graph window vs eager ANCHOR call: IDENTICAL for apps 0-24;
first difference at app 25 (layer 13, nb=3), i.e. the block appended at the layer-12 boundary. This is
inconsistent with the hidden-stream mapping (apps 0-16 exact): the boundary pooling/write differs even
when its hidden row is exact. Needs a kernel-level pooling test (grim_inkling2_block_attn row 0 at seq=4
vs seq=1).

PASS-SCOPED boundary taps (slot 5+pass, layer 12): pass 0 = 0, pass 1 = 0, pass 2 = 1.907e-06 (FIRST
non-zero, ulp scale), pass 3 = 1.712 (amplified), pass 4 = 0 (layer 12 not applied in the final pass).
The divergence starts at loop pass 2 at ulp scale and is amplified by pass 3 - consistent with the
validated app-17 result and the documented ulp amplification.

Pass-scoped sub-op taps (GRIM_DBG_PASS): layer 5 in pass 2 shows ALL five stages exact between batch
widths (attnconv, moe_out, attnraw, mlpin, qent = 0), yet the app-level mapping put app 17 (pass-2
layer 5) as the first non-exact residual (max 45). So the tapped stage set does NOT cover the op that
differs - the residual add / final layer write is the uncovered gap.

REFRAMING: at app 17 the seq=1 and seq=4 graphs agree (all stages 0, block-state hash identical to eager), while the app residual departs from eager by 45. So the pass-2 departure is GRAPH-vs-EAGER, not batch-width - a capture / pass-boundary issue. The remaining question is which graph-only state differs from the eager path at the first repetition of the loop.

DUMP-SOURCED pass/layer structure (authoritative): pass 0 = layers 0-5, passes 1-3 = layers 6-17, pass 4 =
layers 18-23. So app 17 is the LAST app of pass 1 (not pass 2's first) - my earlier inference from hid
matching was off.

At the first divergent app (layer 17, pass 1), graph vs eager per op: attnconv 0, mlpout 0, attnraw 0,
mlpin 0 - ALL comparable stages exact. Only qent vs _poolq differs (15.27) and that pairing is not
apples-to-apples (different tap points; a 15-magnitude query difference could not leave attention output
bitwise equal). No comparable stage explains the app-level residual difference; remaining suspects are
the residual add and the app-level mapping itself.

APP-MAPPING SETTLED: app 17/18 vs p2_l6_hid are far off (210/159) - app 17 is the pass-1 tail that the
restore REPLACES, so it has no eager counterpart ('app 17 first non-exact' was a mapping artifact).
app 18 vs p2_l7_hid is 4.768e-07 - the post-restore state matches eager at ULP level, and app 19 is
already 13.75. So the between-pass restore is nearly exact and its ulp seed (4.8e-7) is what the model
amplifies to 6.1e-2. Consistent with the warmup-pollution hypothesis: the residual stream x and block
states are not in the warmup state snapshot that restores the conv rings, so the capture walk's
pre-loop pre_hidden is ulp-different from eager's. Fix direction: include the residual stream in the
warmup snapshot/restore.

REFUTED: block_states (and x) are freshly zero-allocated / recomputed at the start of EVERY walk
(inkling2_loop.rs:6857 graph, :5860 eager; n_blocks = 0), so there is no warmup pollution to restore
and extending the state snapshot would be a no-op. The origin of the 4.8e-7 pass-2 seed remains
unidentified with the available tools.

SEED LOCALIZED: layer 6 pass 2 graph-vs-eager per op: attnraw 0, attnconv 0, mlpin 3.815e-06 (FIRST
non-zero), mlpout 2.384e-07. The ulp seed is born in the pooled MLP input stage (pooling + MLP message
gate), not in attention. The pooling kernel is proven bitwise on equal inputs, so the m-dependent piece
is the batched gate/pool interaction there.

Per-row MLP message gate: NO effect (anchor 6.117e-2 -> 6.114e-2). Discarded. With the pooling kernel
proven bitwise and attnconv exact, the mlpin ulp is therefore not the gate; the remaining input
difference (block-state or cur rows) contradicts the row-0 hash matches and is unresolved.

PRE-GATE pooled MLP input tap (bank slot 10 + eager `mlppool` file): graph-vs-eager max_abs = 0.000e+00.
So the pooling is EXACT in-model and the 3.8e-6 mlpin ulp is entirely the message gate - but making the
gate per-row did NOT move the anchor. Conclusion: the earliest ulp is not the anchor-driving one; the
6.117e-2 residual has no single attributed source.

PASS-COUNT DISCRIMINATOR (GRIM_INKLING2_LOOP_PASSES): at 1 loop pass the anchor row is BITWISE EXACT
(rel 0.000e0); at 3 passes it is 6.117e-2. The anchor error is introduced entirely by the loop
REPETITION, matching the pass-scoped taps (first divergence in pass 2). The last row behaves
oppositely (3.13e-1 at one pass) - a separate effect. Target: pass-2 carried state.

PASS-COUNT PROGRESSION: anchor rel = 0.000e0 (1 pass) -> 2.760e-2 (2 passes) -> 6.117e-2 (3 passes).
The error GROWS progressively with each loop repetition (~2.8-3.4e-2 per pass), i.e. a per-pass ulp seed
that compounds - not a discrete event at one pass. (The last row behaves oppositely and is worse at
fewer passes - a separate effect.)

RESTORE DECOMPOSITION (GRIM_INKLING2_NO_PASS_RESTORE): anchor 6.117e-2 with the between-pass restore,
3.112e-2 without it. So the residual splits about evenly: the restore contributes ~3e-2 and carried
state (rings/KV across passes) ~3.1e-2 - neither alone is the single source.

RESTORE DECOMPOSITION AT 2 PASSES: with the restore 2.760e-2, WITHOUT it 0.000e0 (bitwise exact). At 3
passes: 6.117e-2 vs 3.112e-2. So the FIRST repetition's error is entirely the between-pass restore; only
at the third pass does carried state add its own ~3.1e-2. Both paths restore, so the differing quantity
is the CAPTURED pre_hidden/pre_blocks themselves - supporting the warmup-pollution hypothesis with a
clean A/B (the residual stream is not in the warmup restore that puts the conv rings back).

EARLY RING RESTORE ATTEMPT: restoring the first warmup's pristine ring state BEFORE the capture walk (so the captured pre_hidden/pre_blocks are exact) changed the anchor NOT AT ALL (6.117e-2). Refuted/discarded. The measured pre_hidden difference (graph 62f3884a vs eager 159250d1) is therefore explained by m-row ulps in the pre-loop layers themselves (graph row 0 runs at m=4, eager at m=1), which the pass restore re-injects every repetition - i.e. the systemic batched-GEMM ulp, not warmup pollution.

Layer 12 pass 2 stage comparison (m=1 vs m=4): attnraw 0, attnconv 0, moe_out 1.19e-7, mlpin 5.72e-6,
qent 1.51e-5. The qent value is INTERNALLY INCONSISTENT with attnraw = 0 (a query cannot differ while
its attention output is exactly invariant), so the q-entry tap is misaligned at this level and must be
fixed before any deeper attribution. Recorded as-is, not concluded from.

QENT INCONSISTENCY RESOLVED (not a tap bug): with the per-row attention wrapper active, the outer
multi-row q_t is computed but UNUSED - the wrapper recurses per row and recomputes q from the narrowed
input. The tap records that unused value (which differs, 1.51e-5) while attnraw records the per-row
result actually served (exact). So the real remaining pass-2 non-invariant stages are the MLP/MoE path:
mlpin 5.72e-6, moe_out 1.19e-7.

Message-pooling tap (bank slot 11, q0 row0): m=1 vs m=4 differs by 6.408e-2. The pooling kernel is proven row-invariant (0/2304), so this is INHERITED from prev_hidden / block states in the loop pass, not a local defect - the same inheritance pattern as every other stage, with the root in the m=4 GEMM ulps.

P2P HOT-PATH MEASUREMENT (Inkling-2-Mini, 8 tokens, counters around p2p_copy_f32_storage): 52,480
calls (~6,560/token) and 296 MB (~37 MB/token); step p50 35.07 ms. The BYTES are negligible
(~1.3 ms/token at 28.7 GB/s) but the CALL COUNT is huge - launch/enqueue overhead, not DMA. This is the
hot-path evidence for expert-aware placement: co-locating a token's top-k experts on the computing card
removes most of those calls.

## Campaign follow-up - 2026-12-20 (Lane K)

Sources: this record's earlier sections; `docs/mtp_release_gate_2026-12-09.md`;
`docs/mtp_step_ledger_2026-12-09.md`; `docs/mtp_p2_divergence.md`;
`docs/mtp_release_gate_2026-12-10.md`; commit `05707f714` (J1/J4); artifacts
under `/tmp/laneJ-*`. Numbers are copied from those sources. NOT MEASURED
means not run, never PASS. Full campaign record:
`docs/benchmarks/campaign-moe-mtp-2026-12-20.md`.

### Verify cost and where it goes (recorded 2026-12-09, Qwen3.5-27B-MTP)

- Verify **175.8 ms** vs a plain M=1 step **89.1 ms** = **1.97x**
  (`docs/mtp_release_gate_2026-12-09.md:78`,
  `docs/mtp_step_ledger_2026-12-09.md:92`).
- Steady seq_len=2 window forward 87-88 ms: GDN 11 ms (13%), **attention
  76 ms (86%)**, p2p 0.9 ms (`docs/mtp_step_ledger_2026-12-09.md:372`). The
  M-row recurrence is not the wall; the attention path's per-layer cost is.

### M3/M2 cost gate: 512 PASS, 4k MARGINAL, >= 8k FAIL (measured 2026-12-20; corrected 2026-12-20 per-run)

`crates/grim-models/transformer/tests/mtp_verify_row_cost.rs` (J1, commit
`05707f714`), 24/4/256 GQA geometry, shared KV tile, median of 40 launches
(`/tmp/laneJ-j1c.log`):

| kv | M1 ms | M2 ms | M3 ms | M4 ms | M3/M2 | gate <= 1.35 |
|---|---|---|---|---|---|---|
| 512 | 0.2274 | 0.2100 | 0.2069 | 0.2092 | 0.985 | PASS |
| 4096 | 0.3807 | 0.5767 | 0.9316 | 1.1272 | 1.347-1.626 | MARGINAL |
| 8192 | 0.6722 | 1.2642 | 1.7378 | 2.3359 | 1.375 | FAIL |
| 16384 | 1.3449 | 2.6675 | 4.4537 | 5.7466 | 1.670 | FAIL |
| 32768 | 2.5829 | 5.1478 | 8.1132 | 10.6977 | 1.576 | FAIL |

The per-row KV length arm (`GRIM_MTP_MROW_ATTN_KVLEN`) is cost-neutral (within
2% at every point), and M4/M1 is ~3-4.3x: attention cost is ~linear in verify
rows with no cross-row K/V reuse.

### Depth: 1 wins; exploration is cost-capped (measured 2026-12-20)

96-token decode at ctx 512, one run per arm (`/tmp/laneJ-96-*.json`):

| arm | tok/s | step p50 ms | accepted/step |
|---|---|---|---|
| MTP off | 16.408 | 49.600 | - |
| depth 1 | **23.073** | 59.549 | 0.90 |
| depth 2 | 20.650 | 78.893 | 1.487 |
| depth 3 | 19.466 | 95.828 | 1.743 |
| depth 4 | 16.800 | 125.201 | 1.939 |

Depth 1 is the best measured depth at ctx 512, and with M3/M2 > 1.35 at every
>= 8k nothing supports depth >= 2 beyond 512 (4k marginal). Committed in `05707f714`
(J4): `AdaptiveDepthConfig::explore_max_marginal_cost` (default **1.35**) stops
the periodic exploration probe from paying for a deeper window whose marginal
step cost exceeds the campaign bound.

### Inkling multi-row: still refused (measured 2026-12-20)

- m=2 last row: `rel=1.932e-1 max_abs=6.4353 argmax_bad=0` (gate 5e-2),
  `/tmp/laneJ-j5-seq2.log`.
- m=4: **NOT MEASURED** - no m=4 gate line exists in the artifacts; the
  neighbouring multi-row runs failed at capture with `capture scratch carve
  mismatch` (m567, same-width w8). The campaign brief's m=4 value (1.05e-1) is
  not present in any artifact in this worktree.
- The production guard `inkling2_multi_row_verify_refused()` remains on
  (`decode_graph.rs:19824`).

### MTP default stays OFF - the flip gate is not met

- **96-token stream differs**: off `e3aa4e40...`; on (depth 1-4, M=1 verify,
  per-row KV length) `767c3bbc...`; no-rowwise `6d8787e0...`
  (`/tmp/laneJ-96-*.json`). Caveat: the MTP arm runs the MTP KV default (K8V4)
  while plain decode defaults to Q8_1, so the hash alone is not a parity
  verdict.
- **Soak HARD**: one 24-token run at depth 1, `runs=1 divergences=1
  near_tie=0 hard=1`, token index 33 / pos 47, reference margin 0.100,
  accepted_last=2 (`/tmp/laneJ-soak-d1.jsonl`). One run is a small sample; the
  2026-12-10 gate recorded 0 HARD over 500 Q8_1 runs in its configuration.
- **ctx 4096 OOM**: MTP off runs (4000-token prompt, 64 tokens) at 13.922
  tok/s; MTP on depth 1 and 2 fail with `allocation of 81920000 bytes on
  rocm:1 denied: hipMalloc failed: 2` (`/tmp/laneJ-4k-on{1,2}.log`).

`docs/mtp_release_gate_2026-12-10.md:23`: "`GRIM_MTP` default stays `off`; the
flip is the owner's one-line change".

### p2 locus: width-independent, so the accept/emit path

Measured facts (`docs/mtp_p2_divergence.md`):

- The stream still diverges with each window row served as a literal M=1 block
  pass (`GRIM_MTP_ROWWISE_BLOCK=1`: 3/5 runs), while the same-state model probe
  is bit-exact.
- The M=1 verify arm diverges at the SAME first position as the M=2 window
  (`runs=2 divergences=1 hard=1`).
- The kernel gates are bitwise (`mtp_window_kernel_parity` 20/20; the K8V4
  M-row gates; the corrected Q8_1 split-K path - see
  `docs/benchmarks/campaign-moe-mtp-2026-12-20.md` section 2.5).

The divergence is therefore **width-independent**: not the M-row kernels, but
the accept/emit path - host-side acceptance plus the manual graph-cursor and
session bookkeeping in `crates/grim-speculative/src/speculative_wrapper.rs:2981-3076`
(publish hidden row, restore recurrent state, rewind `current_pos`/layer
totals/position segments, advance the session mirror).

- Row-wise exactness fallback cost at depth 1, ctx 512, 96 tokens: 23.073
  tok/s / 59.549 ms p50 vs 29.699 / 49.850 with the rowwise arms off =
  **-22.3% tok/s / +19.5% p50**. At 24 tokens: 8.428 vs 11.548 tok/s = -27.0%.
  The brief's **28.7%** is not reproducible from the recorded artifacts.
- Target design reference: `radiance/spec.md` section 10 (competitor checkout
  `/drive/bigfast/grim/old/repo/radiance/`) - acceptance is core sampler logic
  on the card, the host commit runs beside it, and rollback is declared per
  kind (paged KV as a slot-table edit, linear state as a read offset, recurrent
  state per candidate token or one anchor with the accepted prefix replayed
  "as the op's `state_form` parameter declares").
