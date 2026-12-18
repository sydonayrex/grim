# MTP hardening & speed plan (multi-agent)

Status: judge-approved (3 review rounds, final verdict AGREE). Owner: nelson. Date: 2026-12-18.

## Context
grim's MTP stack is mathematically sound in its accept rules (ratio and point-mass verify are textbook) but unsafe in state handling, and slower than MTP-off in every measured speed row: the 2026-12-09 release gate ended 1 FAIL (strict bitwise row gate ignored), 2 FAIL (rp!=1 arm), 3 PASS (Q8 KV, 25 runs), 4 FAIL (0.56-0.80x), 5 FAIL (TTFT +11-32%), 6 FAIL (0.70x sampled), 7 PASS. After the gate, the M=2 decode graph and Qwen35 draft depth 2 were enabled by default without re-validation. Intent: make MTP net-faster at every context by removing silent slow paths and host round-trips, making every rollback/commit honest, and making the M-row verify bitwise so the fast graph can stay on with evidence.

## Global execution rules
- 4 code lanes run in PARALLEL (A-D), then 1 integration lane (E), then a judge lane over the diffs.
- NO lane compiles, runs cargo, or runs GPU tests. Every lane ends with a "Compile items" list only (`cargo check -p <crate>`).
- Exactly ONE compile phase after all lanes land (E1). Then CPU unit tests (E2). Then the GPU matrix at the very end (E3-E5), serialized over the 2 GPUs: GPU0 = reference/soak arm, GPU1 = candidate, one model at a time, `flock /tmp/grim-gpu.lock`, `rocm-smi` idle check first.
- No lane edits a file it does not own. Cross-lane needs go through the contracts below.
- Every fix that claims correctness gets a test that goes red when the fix is removed, except D1/D2 (mutation waived in writing: a broken-kernel run would need a recompile outside the single compile phase; the E3 row-parity gates are the oracle).

## File ownership
| Lane | Files |
|---|---|
| A | `crates/grim-speculative/src/{speculative_wrapper,depth_tuner}.rs`, `crates/grim-speculative/tests/{chained_draft_ordering,mtp_rollback_honesty}.rs` (new) |
| B | `crates/grim-models/transformer/src/decode_graph.rs`, `crates/grim-models/transformer/tests/{qwen35_m_row_parity,k8v4_q8_1_graph_reject_continue}.rs` |
| C | `crates/grim-speculative/src/{qwen35_mtp_adapter,llama_mtp_adapter,mtp_provider_adapter}.rs`, `crates/grim-models/transformer/src/{qwen35,inkling2_loop,qwen4_mtp,native_mtp}.rs`, `crates/grim-models/transformer/tests/{inkling2_mtp_committed_rows.rs (new),inkling2_mn_graph_parity.rs}` |
| D | `crates/grim-backend-rocm/src/kernels/*`, `crates/grim-backend-rocm/src/device/quant/*`, `crates/grim-backend-rocm/tests/mtp_row_bitwise_kernels.rs` (new) |
| E | `docs/*`, `scripts/*` only |

## Cross-lane contracts
- **C1**: keep `decode_graph::rollback_graph_to_accepted(...) -> Result<()>` unchanged (existing test callers stay untouched). Add `rollback_graph_to_accepted_checked(...) -> Result<bool>`: true only if state was restored to `base_pos+accepted`. B implements; C's adapter returns it; A consumes it (false = rebuild eagerly).
- **C2**: `decode_graph::advance_graph_cursor(g: &mut FullDecodeGraph, rows: usize)`. B implements; A replaces every manual `current_pos.wrapping_add(1)` with it.
- **C3**: `read_chained_draft_token` blocks on the producing event before reading (B); A may call it with no extra sync.
- **C4**: the drafter must not depend on `last_accepted_tokens`. Debug-assert `current_pos >= base_pos` at every re-draft.

## Lane A - speculative wrapper state machine and host cost
Owner: `speculative_wrapper.rs` + `depth_tuner.rs`.

- **A1 [H1]** Broken: `speculative_wrapper.rs:1566,1988,2002,2566,3424,3500` discard `kv.rollback_to`; `:2108,:3138` discard `publish_m2_graph_hidden_row`; `:3139-3141` `.unwrap_or(false)` erases rollback errors. Fix: propagate every Result with context (path id, base_pos, accepted); on Err return Err (fail loud, never continue on dirty state); on Ok(false) from C1 take the eager rebuild and count it in telemetry. Right: a step either recovers to exactly base+accepted or aborts. Gate: unit with an empty graph slot asserts no pos advance as if recovered; mutation: rollback returns Err and the step must fail.
- **A2 [M1]** Broken: `:202-215` has 3 OnceLock slots for 4 paths and maps `GraphM1` onto `EagerDraftRows`; test `:3968-3985` omits GraphM1. Fix: 4 slots via a match returning the index; extend the test. Right: every verify path distinguishable in the ledger. Gate: test asserts 4 distinct ids.
- **A3 [M7]** Broken: manual cursor bumps `:1662-1670,:2372,:2480`. Fix: call C2 at each site. Right: one owner of cursor advancement; graph cursor == session pos. Gate: debug assert after every plain step.
- **A4 [P1 perf]** Broken: `:3330` `base_logits_full.to_vec_f32()` copies the whole [seq,vocab] tensor to host every step (1 MB per row at 248k vocab). Fix: extract only the last row on device with `narrow_rows` (pattern at `qwen35.rs:5558`) and D2H just vocab floats; add kill switch `GRIM_MTP_BASE_ROW_FULL=1` restoring the old copy. Right: one row crosses PCIe instead of seq rows. Gate: token-identical parity; E4 arm6 isolates the win.
- **A5 [P4 perf]** Broken: `record_native_outcome :708-765` feeds the depth tuner a 1.0-ms floor when the draft came from the previous step, so the bandit learns on a fake cost. Fix: feed `ledger.draft_ms + ledger.verify_ms` (`verify_ms` recorded at `:2010`) into `DepthController::record` in `depth_tuner.rs:339`. Right: depth maximizes accepted tokens per measured ms and can pick depth 1 when 2 is slower. Gate: unit where depth 2 costs 2x with equal acceptance and the controller converges to 1.
- **A6 [perf/correctness]** Keep the M=2 graph default ON (owner rule, `qwen35_m_row_parity.rs:159`, `:24-27`) but default `GRIM_SPEC_COMMIT_PLANE=ON` for NativeMtp when `rp<=1 && verify_len==1` (the only arm that soaked clean). Implementation lives in `speculative_wrapper.rs` around the existing helper; `grim-core/src/env_config.rs` is untouched. Record the rowwise out_proj cost (3.3 ms/step, `qwen35.rs:6558-6563`). If E5 shows graph-attributable Hard divergences, present the flip to the owner with the measured delta; do not apply it automatically.
- **A7 [L2]** Extract `commit_full_accept`, `commit_partial_accept`, `redraft_after_window` from `decode_native_mtp` (`:1725-3603`), behavior-preserving. Right: one state-transition implementation shared by the M=1/M=2/eager paths. Gate: every extracted helper exercised by a named existing/new test; coverage comparison is an E6 documentation follow-up only.
- **A8 [rp arm]** Broken: with rp>1 the ACCEPT uses penalized argmax but emitted logits rows are unpenalized (gate doc S3.3). Fix: emit penalized rows for every emitted token in the 1-pass and eager paths, sharing `penalized_argmax_row`. Right: emitted stream equals a plain M=1 penalized decode. Gate: forced-rp soak 0 divergences.

Compile items: `cargo check -p grim-speculative`.

## Lane B - ROCm graph and transport
Owner: `decode_graph.rs` + its two test files.

- **B1 [H2]** Broken: `decode_graph.rs:6929-6952` and `:7346-7370` enqueue `hipMemcpyAsync` H2D from addresses of stack locals (`pos_u32`/`tot_u32`), then return while the copy may be in flight (the LFM2 fused-QKV fault class). Fix: persistent pinned staging fields on `NextnDecodeGraph` (like `pinned_tok`) written before the replay, or synchronous `hipMemcpy` for 4 bytes; propagate the copy results at both sites. Right: no stack address in an async copy. Gate: chain-vs-serial token equality over 100 steps, identical with and without `HIP_LAUNCH_BLOCKING=1`.
- **B2 [H3]** Broken: `read_chained_draft_token :7004-7012` reads pinned memory with `read_volatile` and no host-side wait; volatile orders the compiler, not the GPU. Fix: `hipEventSynchronize(ev_tok)` (already wrapped at `device/handles.rs:575`) before the read per C3. Right: the token is read only after its D2H completed. Gate: chain-vs-serial equality; E4 records the wait cost (double-buffering is a follow-up).
- **B3 [H1 graph]** Broken: `rollback_graph_to_accepted :7433-7435` returns `Ok(())` when the slot is not a graph, so a no-op is indistinguishable from a restore. Fix: add `rollback_graph_to_accepted_checked -> Result<bool>` per C1; propagate restore/replay errors. Right: true means exact restore. Gate: empty slot returns false.
- **B4 [L1]** Broken: unsafe blocks `:6900-6996,:7011` lack SAFETY comments. Fix: one `// SAFETY:` per block stating pointer validity and lifetime.
- **B5 [L3]** Broken: `:8007-8008,:8335-8342,:8460-8461` discard `write_batch_embeddings`/`forward_capture`. Fix: capture-affecting results propagate; warmup sites log once.

Compile items: `cargo check -p grim-models-transformer`.

## Lane C - model heads and adapters
Owner: adapters + the four model-head files.

- **C1 [H1 adapter]** Broken: `qwen35_mtp_adapter.rs:387-396` returns `Ok(true)` unconditionally after rollback. Fix: return the bool from C1. Right: false triggers the wrapper's eager rebuild. Gate: adapter unit with an empty graph returns false.
- **C2 [M2]** Broken: `inkling2_loop.rs:9167-9169` computes `committed = 1 + last_accepted_tokens`; the wrapper sets that to emitted (accepted+1) giving accepted+2, and it is stale on the reject path (re-draft at `speculative_wrapper.rs:3192-3202`). Fix: `committed = session.current_pos().saturating_sub(base_pos).clamp(1, ctx_seq)`; never read last_accepted_tokens here (C4). Right: only committed rows condition the drafter. Gate: forced-reject Inkling soak vs serial; tap dump confirms the row count before merging.
- **C3 [M3]** Broken: `llama_mtp_adapter.rs:104-123` fabricates zero draft logits with `point_mass=false` (a uniform q would be lossy under sampling) and sizes confidence by `mtp_depth()` instead of `tokens.len()`. Fix: return an empty draft block (no fake q), mark greedy-only, size confidence by `tokens.len()`. Right: no fabricated distribution can enter the ratio test. Gate: unit asserting sampled dispatch cannot route to the ratio arm.
- **C4 [M4]** Broken: `qwen35.rs:4025-4035` defaults depth 2 by chaining ONE nextn block; `:4242-4252` lets `GRIM_MTP_DRAFT_ITERS` raise it without bound. Fix: hard cap 4, validate against `GRIM_MTP_NEXTN_CTX` KV capacity, log once when raised. Right: depth bounded by checkpoint and KV. Gate: boundary test clamps depth > cap.
- **C5 [M5]** Broken: `forward_tree :4870-4882` restores state only `if let Some(snap)`, leaking state across paths on a recurrent model without hooks; `parents` is ignored (`:4800,:4846-4859`). Fix: fail closed when `has_recurrent_state()` and snapshot is None; use `parents` when non-empty (validate BFS); document O(paths). Gate: recurrent model without hooks returns Err.
- **C6 [M6]** Broken: `want_conf` OnceLock `:4306-4312` latches the first env read. Fix: read per call (chosen implementation). Gate: test toggling the env between calls.
- **C7 [L3]** Broken: `qwen4_mtp.rs:325` discards the prefill draft-step error. Fix: propagate, or log once with a counter and decline MTP explicitly. Gate: fault injection yields a counted decline.
- **C8 [L4]** Delete dead `embedding_row_device` (`native_mtp.rs:605-614`).

Compile items: `cargo check -p grim-models-transformer -p grim-speculative`.

## Lane D - row-invariant verify (experimental arms)
Owner: ROCm kernels + dispatch only. No GPU work in this lane.

- **D0 (read-only)** Feasibility analysis from `docs/mtp_p2_divergence.md` Findings 1-2 and `qwen35.rs:6558-6563` (rowwise out_proj recorded 3.3 ms/step slower at ctx 505): list the bitwise candidate paths and the exact E3 arms that discriminate them.
- **D1** GDN `ssm_out` M=2 projection not row-invariant (Finding 1). Implement a shared-read M-row GEMV whose accumulator order equals the M=1 kernel (dot_gemv.rs family), selected by `GRIM_MTP_MROW_GEMV`, **default 0**. If E3 refutes it, record the negative result and stop.
- **D2** M-row flash-decode stage-2 merge order differs from M=1 (Finding 2). Implement "each row gets its own KV length", selected by `GRIM_MTP_MROW_ATTN_KVLEN`, **default 0**.
- Right: the strict row gate passes at all 8 boundary positions with no rowwise env. Perf: a bitwise anchor row lets the 2.4x graph rollback stay on with evidence.

Compile items: `cargo check -p grim-backend-rocm`.

## Lane E - integration, measurement, docs (after A-D merge)
- **E1 - the only compile phase** (run once, in this order): (a) `cargo check --workspace`; (b) `cargo test -p grim-cli --lib --no-run` (documented to link, gate doc:34); (c) bench binary only via `RUSTFLAGS="-C link-arg=-l:libcrypto.so.4 -C link-arg=-l:libssl.so.4" cargo build --release -p grim-cli` (gate doc:88) - a link failure is a recorded precondition failure; (d) clippy on touched crates.
- **E2 - CPU unit tests**, one process each: `cargo test -p grim-speculative --lib`, `-p grim-models-transformer --lib`, `-p grim-backend-rocm --lib`. Capture the coverage baseline here for the E6 follow-up.
- **E3 - GPU matrix at the very end**, serialized, one model at a time, under the lock:
  - G0 baseline, **expected RED** (owner rule): `GRIM_GPU_TEST=1 cargo test -p grim-models-transformer --test qwen35_m_row_parity qwen35_verify_row_bitwise_equals_decode_row -- --ignored --nocapture` (default KV). Verified: this file has exactly one `#[ignore]` test (`qwen35_m_row_parity.rs:159-160`), so the name filter runs nothing else.
  - G1 D1 gate, expected GREEN if D1 works: same command + `GRIM_MTP_MROW_GEMV=1`.
  - G2 D2 gate, expected GREEN: `GRIM_GPU_TEST=1 GRIM_KV_ARENA=f32 GRIM_MTP_MROW_GEMV=1 GRIM_MTP_MROW_ATTN_KVLEN=1 cargo test ... -- --ignored --nocapture` (Finding 2 reproduces only with f32 KV, `docs/mtp_p2_divergence.md:106-111`).
  - Inkling MTP graph parity test on the other GPU.
- **E4 - paired speed A/B** (same session, 3 medians, record model/quant/ctx/KV arena/split/prompt/memory): arm1 MTP off; arm2 MTP on + M2 graph + commit plane + nextn graph off; arm3 = arm2 + nextn graph on; arm4 = arm2 + M2 graph off; arm5 = arm2 + commit plane off if memory allows; arm6 = arm2 + `GRIM_MTP_BASE_ROW_FULL=1`; arm7 = arm2 + `GRIM_MTP_MROW_GEMV=1` only if G1 green; arm8 = arm2 + `GRIM_MTP_MROW_ATTN_KVLEN=1` only if G2 green. OOM rule: record `skip: OOM (hipMalloc failed)` and never silently substitute a config. Success: the best valid MTP arm >= MTP off at every ctx. "Revert" = leave the opt-in default at 0 and record the number; no code edit after E1.
- **E5 - soak with per-arm expected baselines**: commit-plane ON f32, 25 runs -> 0 divergences (prior 25/25 clean); commit-plane OFF -> negative control, expected to diverge (prior 17/25, 15 Hard), recorded not judged; Q8 KV plane ON -> 0 (prior 25/25); EOS-in-window forced stop, 3 runs -> 0; rp!=1 -> 0 after A8, else explicitly out of scope. 0/25 bounds the rate at ~11% (95%); the owner sets the final count and each count's bound is printed.
- **E6 - docs follow-ups**: append to `docs/mtp_release_gate_2026-12-09.md`, reconcile the 44.9 tok/s claim with the gate's 0.56-0.80x with full provenance in `docs/mtp_p2_divergence.md`, record the nextn-graph flip recommendation (the one-line flip is a follow-up commit, not part of this plan), and record the coverage comparison decision.
- **E7 - nextn graph**: record the E4 arm3 number and a recommendation in docs only; no code flip in this plan.

Compile items: none (E1 is the only compile phase).

## Judge lane (after E5)
Review each lane diff against: correctness of state transitions, error propagation, test/mutation proof presence, no fabricated metrics, file ownership respected, and every perf claim backed by its E4 arm. Verdict per lane: AGREE / OBJECT with file:line.

## Verification summary
One compile phase, CPU unit tests, then the GPU matrix (G0 red baseline, G1/G2 row gates, Inkling graph parity), the 8-arm paired speed A/B, and the per-arm soak. Done = every HIGH/MED fix has its gate green, no MTP-on arm slower than MTP-off at ctx 512/4096, and the soak arms match their stated baselines.
