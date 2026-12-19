# MTP hardening & speed plan (multi-agent)

Status: APPROVED by owner 2026-12-18 after judge review (7 review rounds, final verdict AGREE). Owner: nelson.

## Context
grim's MTP stack is mathematically sound in its accept rules (ratio and point-mass verify are textbook) but unsafe in state handling, and slower than MTP-off in every measured speed row: the 2026-12-09 release gate ended 1 FAIL (strict bitwise row gate ignored), 2 FAIL (rp!=1 arm), 3 PASS (Q8 KV, 25 runs), 4 FAIL (0.56-0.80x), 5 FAIL (TTFT +11-32%), 6 FAIL (0.70x sampled), 7 PASS. After the gate, the M=2 decode graph and Qwen35 draft depth 2 were enabled by default without re-validation. Intent: make MTP net-faster at every context by removing silent slow paths and host round-trips, making every rollback/commit honest, and making the M-row verify bitwise so the fast graph can stay on with evidence. This plan is expected to reach MUST at best; TARGET may require the attention-first verify redesign.

## Global execution rules
- 4 code lanes in PARALLEL (A-D), then integration (E), then a judge lane over the diffs.
- NO lane compiles, runs cargo, or runs GPU tests. Every lane ends with a "Compile items" list only (`cargo check -p <crate>`).
- Exactly ONE compile phase after all lanes land (E1), then CPU unit tests (E2), then the GPU matrix at the very end (E3-E5), serialized over the 2 GPUs: GPU0 reference/soak, GPU1 candidate, one model at a time, `flock /tmp/grim-gpu.lock`, `rocm-smi` idle check first.
- No lane edits a file it does not own; cross-lane needs go through contracts X1-X4.
- Every correctness fix gets a test that goes red when the fix is removed, except D1/D2 (mutation waived in writing: a broken-kernel run needs a recompile outside the single compile phase; the G1/G2 row gates are the oracle).
- No code edit follows E1: every default flip is a follow-up commit recorded in E6.

## File ownership
| Lane | Files |
|---|---|
| A | `crates/grim-speculative/src/{speculative_wrapper,depth_tuner}.rs`, `crates/grim-speculative/tests/{chained_draft_ordering,mtp_rollback_honesty}.rs` (new) |
| B | `crates/grim-models/transformer/src/decode_graph.rs`, `crates/grim-models/transformer/tests/{qwen35_m_row_parity,k8v4_q8_1_graph_reject_continue}.rs` |
| C | `crates/grim-speculative/src/{qwen35_mtp_adapter,llama_mtp_adapter,mtp_provider_adapter}.rs`, `crates/grim-models/transformer/src/{qwen35,inkling2_loop,qwen4_mtp,native_mtp}.rs`, `crates/grim-models/transformer/tests/{inkling2_mtp_committed_rows.rs (new),inkling2_mn_graph_parity.rs}` |
| D | `crates/grim-backend-rocm/src/kernels/*`, `crates/grim-backend-rocm/src/device/quant/*`, `crates/grim-backend-rocm/tests/mtp_row_bitwise_kernels.rs` (new) |
| E | `docs/*`, `scripts/*` only |

## Cross-lane contracts
- **X1**: keep `decode_graph::rollback_graph_to_accepted(...) -> Result<()>` unchanged (existing test callers untouched). Add `rollback_graph_to_accepted_checked(...) -> Result<bool>`: true only if state was restored to `base_pos+accepted`. B implements; C's adapter returns it; A consumes it (false = rebuild eagerly).
- **X2**: `decode_graph::advance_graph_cursor(g: &mut FullDecodeGraph, rows: usize)`. B implements; A replaces every manual `current_pos.wrapping_add(1)`.
- **X3**: `read_chained_draft_token` blocks on the producing event before reading (B).
- **X4**: the drafter must not depend on `last_accepted_tokens`. The wrapper must have run `set_pos(pos_pre_verify + 1 + accepted)` (`speculative_wrapper.rs:3189-3190`) before any re-draft. Debug asserts at re-draft entry: `current_pos >= base_pos`, and where known `current_pos == base_pos + 1 + accepted`.

## Lane A - speculative wrapper state machine and host cost
Owner: `speculative_wrapper.rs` + `depth_tuner.rs`.

- **A1 [H1]** Broken: discarded `kv.rollback_to` at `:1566,:1988,:2002,:2566,:3034,:3424,:3500,:3543`; captured-but-unused at `:3004` (`is_ok()` only reaches a debug print at `:3010`); error-erasing `unwrap_or(false)` at `:2101,:2889,:3141,:3154` (`:2176` is `Option<bool>` from `needs_flush()` - explicit Option handling, no error). Fix: propagate every Result with context (path id, base_pos, accepted); `:2101` is `enqueue_chained_draft`'s error; `:3004` propagates the rollback Result; on Err return Err (never continue on dirty state); on Ok(false) from X1 take the eager rebuild and count it. Right: a step either recovers to exactly base+accepted or aborts. Gate: closure checklist - `grep -n "kv.rollback_to\|unwrap_or(false)"` has no unhandled hit; unit with an empty graph slot asserts no pos advance as if recovered; mutation: rollback returns Err and the step must fail.
- **A2 [M1]** Broken: `:202-215` has 3 OnceLock slots for 4 paths and maps `GraphM1` onto `EagerDraftRows`; test `:3968-3985` omits GraphM1. Fix: 4 slots via a match returning the index; extend the test. Gate: 4 distinct ids asserted.
- **A3 [M7]** Broken: manual cursor bumps `:1662-1670,:2372,:2480`. Fix: call X2. Gate: debug assert graph cursor == session pos after every plain step.
- **A4 [P1 perf]** Broken: `:3330` copies the whole [seq,vocab] logits to host every step (1 MB/row at 248k vocab). Fix: extract only the last row on device with `narrow_rows` (pattern at `qwen35.rs:5558`) and D2H vocab floats; kill switch `GRIM_MTP_BASE_ROW_FULL=1` restores the old copy. Gate: token-identical parity; E4 arm6 isolates the win.
- **A5 [P4 perf]** Broken: `record_native_outcome :708-765` feeds the depth tuner a 1.0-ms floor when the draft came from the previous step. Fix: feed `ledger.draft_ms + ledger.verify_ms` (`:2010`) into `DepthController::record` (`depth_tuner.rs:339`); the unit test constructs `DepthController::adaptive` explicitly; Pid ignores elapsed_ms (code at `:339-345`, now documented) and is out of scope. Gate: depth 2 at 2x cost with equal acceptance converges to depth 1.
- **A6 [arm truth]** Verified: `commit_plane_enabled()` is already default-ON (`env_config.rs:554-559`), but the wrapper arms the plane only when `!use_m2_graph` (`:2232-2236`) and the M=2 graph is default-ON (`:17-34`) - so the default arm is graph-ON with the plane inert, and the clean 25/25 soaks are the plane arm (graph OFF). No default change. Fix: add `mtp_arm_summary()` printing {graph, plane, chained, m1_verify, depth, rp} once per session, and a unit test asserting plane and graph are mutually exclusive by construction. Record the rowwise out_proj cost (3.3 ms/step, `qwen35.rs:6558-6563`). E5 judges the default on the graph-ON arm; if it diverges Hard, the owner decision is presented with the measured delta, documented fallback = graph OFF + plane ON.
- **A7 [L2]** LAST task in Lane A (after A1-A6, A8, A9). Extract `commit_full_accept`, `commit_partial_accept`, `redraft_after_window` from `decode_native_mtp` (`:1725-3603`), behavior-preserving. Gate: every extracted helper exercised by a named test; coverage comparison is an E6 follow-up only.
- **A8 [rp arm]** Broken: with rp>1 the ACCEPT uses penalized argmax but emitted logits rows are unpenalized (gate doc S3.3). Fix: emit penalized rows for every emitted token in the 1-pass and eager paths, sharing `penalized_argmax_row`. Gate: forced-rp soak 0 divergences.
- **A9 [TTFT]** Broken: the prefill seed draft (`:1883-1911`) runs synchronously before the first token is returned. Fix: defer it until after the first emitted token (or skip when the next step cannot verify), behind `GRIM_MTP_SEED_DEFER`, **default OFF**. Trade-off: this moves the cost into the first decode step (which then runs without a pending draft) - TTFT improves, total time does not, and early throughput may dip slightly. The flip is a follow-up commit gated on E4 arm9: TTFT lower than arm2 AND decode tok/s not lower beyond noise (3 medians for both).

Compile items: `cargo check -p grim-speculative`.

## Lane B - ROCm graph and transport
Owner: `decode_graph.rs` + its two test files.

- **B0 (first)** Land the two contract stubs - `rollback_graph_to_accepted_checked` delegating to the existing function, and `advance_graph_cursor` - so A and C code against symbols that exist at E1.
- **B1 [H2]** Broken: `:6929-6952` and `:7346-7370` enqueue `hipMemcpyAsync` H2D from stack locals (`pos_u32`/`tot_u32`), then return while the copy may be in flight. Fix: synchronous `hipMemcpy` for the 4-byte pos/tot copies at both sites; propagate results. Pinned staging is refuted (a persistent field can be overwritten while the previous H2D is in flight). Hazard is LATENT/UNPROVEN (HIP may stage small pageable copies) - the gate decides. Gate: chain-vs-serial token equality over 100 steps, identical with and without `HIP_LAUNCH_BLOCKING=1`.
- **B2 [H3]** Broken: `read_chained_draft_token :7004-7012` reads pinned memory with bare `read_volatile`; volatile orders the compiler, not the GPU. Fix: `hipEventSynchronize(ev_tok)` (wrapped at `device/handles.rs:575`, already used by `drain_chained_draft`) before the read per X3. Gate: chain-vs-serial equality; E4 records the wait cost (double-buffering is a follow-up).
- **B3 [H1 graph]** Broken: `rollback_graph_to_accepted :7433-7435` returns `Ok(())` when the slot is not a graph, so a no-op is indistinguishable from a restore. Fix: the checked variant per X1 returns false; propagate restore/replay errors. Gate: empty slot returns false.
- **B4 [L1]** Broken: unsafe blocks `:6900-6996,:7011` lack SAFETY comments. Fix: one `// SAFETY:` per block stating pointer validity and lifetime.
- **B5 [L3]** Broken: `:8007-8008,:8335-8342,:8460-8461` discard `write_batch_embeddings`/`forward_capture`. Fix: capture-affecting results propagate; warmup sites log once.

Compile items: `cargo check -p grim-models-transformer`.

## Lane C - model heads and adapters
Owner: adapters + the four model-head files.

- **C1 [H1 adapter]** Broken: `qwen35_mtp_adapter.rs:387-396` returns `Ok(true)` unconditionally. Fix: return the bool from X1. Gate: adapter unit with an empty graph returns false.
- **C2 [M2]** Broken: `inkling2_loop.rs:9167-9169` computes `committed = 1 + last_accepted_tokens`; the wrapper sets that to emitted (accepted+1) giving accepted+2, and it is stale on the reject path (re-draft at `speculative_wrapper.rs:3192-3202`). Fix: `committed = session.current_pos().saturating_sub(base_pos).clamp(1, ctx_seq)`; never read last_accepted_tokens here (X4). Gate: forced-reject Inkling soak vs serial; tap dump confirms the row count before merging.
- **C3 [M3]** Broken: `llama_mtp_adapter.rs:104-123` fabricates zero draft logits with `point_mass=false` (a uniform q would be lossy under sampling) and sizes confidence by `mtp_depth()`. Fix: empty draft block (no fake q), greedy-only, confidence sized by `tokens.len()`. Gate: unit asserting sampled dispatch cannot route to the ratio arm.
- **C4 [M4]** Broken: `qwen35.rs:4025-4035` defaults depth 2 by chaining ONE nextn block; `:4242-4252` lets `GRIM_MTP_DRAFT_ITERS` raise it without bound. Fix: hard cap 4, validate against `GRIM_MTP_NEXTN_CTX` KV capacity, log once when raised. Gate: boundary test clamps depth > cap.
- **C5 [M5]** Broken: `forward_tree :4870-4882` restores only `if let Some(snap)`, leaking state across paths on a recurrent model without hooks; `parents` ignored (`:4800,:4846-4859`). Fix: fail closed when `has_recurrent_state()` and snapshot is None; use `parents` when non-empty (validate BFS); document O(paths). Gate: recurrent model without hooks returns Err.
- **C6 [M6]** Broken: `want_conf` OnceLock `:4306-4312` latches the first env read. Fix: read per call. Gate: test toggling the env between calls.
- **C7 [L3]** Broken: `qwen4_mtp.rs:325` discards the prefill draft-step error. Fix: propagate, or log once with a counter and decline MTP explicitly. Gate: fault injection yields a counted decline.
- **C8 [L4]** Delete dead `embedding_row_device` (`native_mtp.rs:605-614`).
- **C9 [Qwen4 coverage]** Build the support matrix for Qwen4exp MTP (`Qwen4MtpProvider` at `qwen4_mtp.rs:199` + `MtpProviderAdapter`): graph verify, reject rollback, depth cap, sampled behavior, draft KV slot rollback, with file:line evidence; Lane C returns it and E6 records it in `docs/mtp_qwen4_support_matrix.md`. Code change in this plan: extend C4's depth validation to `Qwen4MtpProvider` (cap to loaded head count = `nextn_layers`, hard max 4, require `GRIM_FLASH_MTP` / `flash_mtp_enabled()` at `native_mtp.rs:308`). Any other confirmed gap is an E6 follow-up, not a speculative fix.

Compile items: `cargo check -p grim-models-transformer -p grim-speculative`.

## Lane D - row-invariant verify (experimental arms)
Owner: ROCm kernels + dispatch only. No GPU work in this lane.

- **D0 (read-only)** Feasibility analysis from `docs/mtp_p2_divergence.md` Findings 1-2 and `qwen35.rs:6558-6563` (rowwise out_proj recorded 3.3 ms/step slower at ctx 505): list the bitwise candidate paths and the exact E3 arms that discriminate them.
- **D1** GDN `ssm_out` M=2 projection not row-invariant (Finding 1). Shared-read M-row GEMV whose accumulator order equals the M=1 kernel (`dot_gemv.rs` family), selected by `GRIM_MTP_MROW_GEMV`, **default 0**. If E3 refutes it, record and stop.
- **D2** M-row flash-decode stage-2 merge order differs from M=1 (Finding 2). "Each row gets its own KV length", selected by `GRIM_MTP_MROW_ATTN_KVLEN`, **default 0**.

Compile items: `cargo check -p grim-backend-rocm`.

## Lane E - integration, measurement, docs (after A-D merge)
- **E1 - the only compile phase** (once, in order): (a) `cargo check --workspace`; (b) `cargo test -p grim-cli --lib --no-run` (documented to link, gate doc:34); (c) bench binary only via `RUSTFLAGS="-C link-arg=-l:libcrypto.so.4 -C link-arg=-l:libssl.so.4" cargo build --release -p grim-cli` (gate doc:88) - a link failure is a recorded precondition failure; (d) clippy on touched crates.
- **E2 - CPU unit tests**, one process each: `cargo test -p grim-speculative --lib`, `-p grim-models-transformer --lib`, `-p grim-backend-rocm --lib`. Capture the coverage baseline for E6.
- **E3 - GPU matrix**, serialized under the lock:
  - G0 baseline, **expected RED** (owner rule): `GRIM_GPU_TEST=1 cargo test -p grim-models-transformer --test qwen35_m_row_parity qwen35_verify_row_bitwise_equals_decode_row -- --ignored --nocapture` (default KV; this is the file's only `#[ignore]`, `:159-160`).
  - G1, expected GREEN if D1 works: same + `GRIM_MTP_MROW_GEMV=1`.
  - G2, expected GREEN: `GRIM_GPU_TEST=1 GRIM_KV_ARENA=f32 GRIM_MTP_MROW_GEMV=1 GRIM_MTP_MROW_ATTN_KVLEN=1 cargo test ... -- --ignored --nocapture` (Finding 2 reproduces only with f32 KV, `docs/mtp_p2_divergence.md:106-111`).
  - Inkling MTP graph parity test on the other GPU.
- **E4 - paired speed A/B** (same session, 3 medians, TTFT column for every arm; record model/quant/ctx/KV arena/split/prompt/memory): arm1 MTP off; arm2 MTP on + M2 graph ON + plane inert + nextn graph OFF; arm3 = arm2 + nextn graph ON; arm4 = MTP on + M2 graph OFF (plane armed by default - the clean arm); arm6 = arm2 + `GRIM_MTP_BASE_ROW_FULL=1`; arm7 = arm2 + `GRIM_MTP_MROW_GEMV=1` only if G1 green; arm8 = arm2 + `GRIM_MTP_MROW_ATTN_KVLEN=1` only if G2 green; arm9 = arm2 + `GRIM_MTP_SEED_DEFER=1`. OOM rule: record `skip: OOM (hipMalloc failed)`, never silently substitute a config. MUST = best valid MTP arm >= MTP off at ctx 4096; TARGET = >= off at ctx 512. Completion is defined by running every gate and recording results, not by hitting TARGET; if TARGET is missed, E6 records the gap and names the next lever (attention-first verify redesign - attention is 86% of the window forward, gate doc:177). "Revert" = leave the opt-in default at 0 and record the number.
- **E5 - soak with per-arm expected baselines**: plane ON f32, 25 runs -> 0 divergences (prior 25/25 clean); plane OFF -> negative control, expected to diverge (prior 17/25, 15 Hard), recorded not judged; Q8 KV plane ON -> 0 (prior 25/25); **graph-ON arm (`GRIM_DECODE_GRAPH_M2=1 GRIM_MTP=on`) - the arm that judges the default**; EOS-in-window forced stop, 3 runs -> 0; rp!=1 -> 0 after A8, else explicitly out of scope. 0/25 bounds the rate at ~11% (95%); the owner sets the final count and each count's bound is printed.
- **E6 - docs**: append to `docs/mtp_release_gate_2026-12-09.md`; reconcile the 44.9 tok/s claim with the gate's 0.56-0.80x with full provenance in `docs/mtp_p2_divergence.md`; record the Qwen4 matrix (`docs/mtp_qwen4_support_matrix.md`), the coverage decision, and every follow-up flip (`GRIM_MTP_SEED_DEFER` if arm9 passes, nextn graph if arm3 wins).
- **E7 - nextn graph**: record the arm3 number and recommendation in docs only; no code flip.

Compile items: none (E1 is the only compile phase).

## Judge lane (after E5)
Review each lane diff for: correct state transitions, error propagation, test/mutation proof presence, no fabricated metrics, file ownership respected, every perf claim backed by its E4 arm. Verdict per lane: AGREE / OBJECT with file:line.

## Verification summary
One compile phase, CPU unit tests, then the GPU matrix (G0 red baseline, G1/G2 row gates, Inkling graph parity), the paired speed A/B arms 1-4 and 6-9 with TTFT, and the per-arm soak including the graph-ON default arm. Done = every HIGH/MED fix has its gate green, the arm summary matches the measured numbers, and the default arm's soak result is recorded with its verdict.
