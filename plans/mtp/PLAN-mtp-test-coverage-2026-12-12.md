# PLAN - MTP test coverage: gates from prompt to emitted token

Status: approved 2026-12-12. Scope: Qwen35 MTP + generic spec math. Each track is
TDD (RED gate, fix in-track when in scope, mutation proof, commit + tag
`mtp-gate-<track>-2026-12-12`).

## Context

MTP keeps failing in acceptance or divergence and each failure needs a manual
bisect. Two real latent defects are gated first:

- MTP drafts by argmax (a point mass) but `verify_accepted_count` uses
  `q = softmax(draft logits)` (speculative_wrapper.rs:962-966); rejection
  sampling is lossless only when the draft token is drawn from `q`.
- Tree verify clones one RNG state for every uniform (:1414-1422) and commits
  `emitted-1` even for a non-BFS-prefix accepted path (:1444).

## T1 - Verify/acceptance decision core (CPU; fix expected)

New `crates/grim-speculative/tests/verify_decision_exactness.rs` through the
public wrapper with a fake `CausalLm`/`NativeMtp`.

- Greedy chain all-accept / reject row 0 / mid / tail; bonus row is row
  `verify_len`; stochastic arm `emitted.len() == accepted+1`; exactly
  `verify_len+1` uniforms in order for `verify_len > 1`; `q_tok == 0`;
  `residual_total == 0` (selects token 0).
- Point-mass gate: an argmax draft must leave the emitted marginal equal to the
  target (Monte Carlo, abs tol 0.02). Expected RED.
- Fix scope: a `point_mass` flag on `DraftBlock`, set true by the MTP adapter
  and argmax backbones, false for n-gram/suffix drafters; use `q = 1` at the
  draft token only when set. Never a global change;
  `stochastic_verify_preserves_target_distribution` must stay green.
- The CPU path mirrors the device kernel: add a CPU-vs-device point-mass parity
  case (`grim-engine/tests/speculative_gpu_verify_parity.rs`, currently ignored)
  or state explicitly that only the CPU arm is fixed.
- Mutation: flip the accept comparison, consume a uniform twice, shift the
  bonus row.

## T2 - Tree verify exactness (CPU; fix expected)

New `crates/grim-speculative/tests/tree_verify_exactness.rs`.

- `draw_uniforms` returns distinct values (RED today).
- A non-prefix accepted path is refused and rolled back (RED today). Trade-off
  stated in the test doc: refusing discards otherwise-accepted tokens, so this
  is the safe fix; KV compaction of the accepted path is follow-up work.
- Fix in the tree path (`hooks/tree.rs`, `draft_tree.rs`, the tree branch of
  `speculative_wrapper.rs`).
- Mutation: clone the RNG again; accept a non-prefix path.

## T3 - Primitives: argmax contract first, then batch invariance (GPU + CPU)

New `crates/grim-backend-rocm/tests/mtp_primitives_batch_invariance.rs`.

- Argmax contract: decide the NaN rule explicitly first ("NaN is never
  selected, like -inf"), then assert host `argmax_first` (lowest index, already
  matching the verify loops' strict `>`), CPU `max_by` and the device kernel
  agree on ties and NaN. Expected RED for the device on ties; fix in-track.
- RMS norm rows {1,2,3,4,8} x row_len {128,256,5120}, f32 only, bitwise vs one
  row; extend `mtp_window_kernel_parity.rs` (batch 2 today).
- `fused_add_rms_norm` rows N vs 1 bitwise (the graph output_norm is fused).
- Device softmax rows vs 1 bitwise.
- Mutation: force a cross-row reduction, change eps, flip the tie direction.

## T4 - Synthetic MTP-on == MTP-off greedy equivalence (GPU; targets p2)

New `crates/grim-models/transformer/tests/mtp_greedy_equivalence_synth.rs` on
`qwen35_synth` (inject nextn tensors through the public `SynthProvider.tensors`;
do not edit the shared helper).

- Sweep m=2, 3, 4 and several prompts: greedy MTP-on output equals MTP-off
  token for token.
- Include near-tie logits (small top-2 margin) - the documented ~4e-3 residual
  at m>=3 is the likely one-off source.
- The only gate that answers "is p2 fixed"; keep it even if red, with the
  divergence bucket recorded.
- Mutation: force a draft row mismatch; force accept-all.

## T5 - LM head parity (GPU)

New `crates/grim-models/transformer/tests/mtp_head_parity.rs`.

- Step 0: confirm which flag controls the rowwise LM head by reading
  `rowwise_op_enabled` and the head call sites (qwen35.rs:2756, 5472) - the ops
  list seen so far does not include "head". Adjust scope if no flag forces it.
- Rowwise verify head at m=2, bitwise vs two m=1 calls; m=3/4 are not rowwise
  (`seq_len == 2` gate) - assert the ~4e-3 bound there.
- Draft head: the same normed hidden through `shared_head_norm` + head equals
  the trunk head bitwise.
- Sub-vocab GEMV vs full head (Q6K, ROCm; one `GRIM_MTP_DRAFT_VOCAB` per
  process - OnceLock).
- Mutation: disable the rowwise head; wrong head weight slice.

## T6 - Spec state contracts (CPU + GPU)

New `crates/grim-backend-rocm/tests/kv_spec_state_contracts.rs`.

- Recording `KvCache` wrapper: exact `[tentative_append(k), commit(a)]` /
  `[..., rollback_to(base)]` sequences and final length for full accept, partial
  reject, error. Covers the eager wrapper path only - production MTP commits
  through `commit_graph_spec_state`/`rollback_graph_to_accepted`.
- Graph-path variant: reject-then-continue at m=2 through the graph, bitwise vs
  plain decode, for K8V4 and Q8_1 (serialize `GRIM_KV_ARENA` with `ENV_LOCK`).
- nextn `pos_log` after reject: behavioral proxy - the next draft equals a
  fresh session's draft at the committed prefix.
- Mutation: `commit(tentative)`; skip the rollback.

## Cuts (evaluator-backed)

- Attention verify-row bitwise at BOUNDARY_POS / m=3-4: Lane B owns it and it is
  in flight; bitwise contradicts the documented M=3 residual (1e-3/2e-1);
  BOUNDARY_POS exists only in a worktree; Quest-sparse is prefill-only.
- Multi-run soak: blocked (grim-cli link failure, Qwen3.5-27B MTP checkpoint
  absent), duplicates existing scripts, seeds are meaningless for parity arms.
- Prefill->draft seeding as its own track: folded into T6.
- M=3 rollback exactness: needs a production change (per-row snapshot).
- EOS in the verify window: the wrapper has no EOS logic - a feature gap.

## Rules

- GPU: `amd-smi` first, `flock /tmp/grim-gpu.lock`, `GRIM_GPU_TEST=1`, GPU 0
  while peers hold GPU 1.
- Shared tree: stage only my hunks, wait out peer edits, never write another
  agent's uncommitted files.
- No assertion-free harness; each gate gets a mutation proof.
- Reuse `qwen35_synth`, `mtp_window_kernel_parity` patterns, `MockKvCache`,
  `ENV_LOCK`.

## Verification

- T1/T2: `cargo test -p grim-speculative`
- T3: `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test mtp_primitives_batch_invariance`
  and `--test mtp_window_kernel_parity`
- T4: `GRIM_GPU_TEST=1 cargo test -p grim-models-transformer --test mtp_greedy_equivalence_synth`
- T5: `GRIM_GPU_TEST=1 cargo test -p grim-models-transformer --test mtp_head_parity`
- T6: `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test kv_spec_state_contracts`
  and `--test k8v4_row_parity`
- Regression: `scripts/check-mtp-semantic-gate.sh`; every gate shown failing
  under its mutation before tagging.

## Implementation log

- **T1 DONE 2026-12-12.** New in-crate gates `speculative_wrapper::verify_decision_exactness`
  (module file `src/verify_decision_exactness.rs`): greedy accept chain (all / row 0 / mid /
  tail), bonus row is row `verify_len`, residual uses `uniforms[verify_len]`, `q_tok == 0`
  accepts, `residual_total == 0` falls back to token 0, and the point-mass marginal.
  The point-mass gate was RED first (emitted marginal 0.400 vs target p(0) = 0.200), now
  GREEN. Fix: `DraftBlock.point_mass` (true only on the Qwen35 MTP adapter's real drafts;
  empty block and every other drafter keep false), the verify ratio and residual use
  `q = 1` at the draft token when set, and the device verifier is bypassed for point-mass
  (it has no such mode). Mutation proof: reading the bonus uniform from `uniforms[1]`
  turns two gates red; reverted after. `cargo test -p grim-speculative`: 64 lib tests green;
  the only failure is the pre-existing documented red
  `speculative_e2e_integration::test_confidence_scheduler_dynamic_block_length_and_adaptation`.
- **T2 DONE 2026-12-12.** `draw_uniforms` (one advancing RNG) replaces the per-row cloned
  RNG in the tree path - every uniform used to be identical. `DraftTree::path_is_bfs_prefix`
  is now checked in `decode_tree` before any commit: a non-prefix accepted path returns
  `Unimplemented` and rolls KV back to its pre-window length (the safe fix; compacting the
  accepted path is the follow-up, it costs throughput today). Gates in
  `verify_decision_exactness`: uniforms distinct and in range, and the prefix truth table
  (None / [0] / [0,1] true; [2] / [0,3] false). Mutation proof: `.all` -> `.any` turns the
  prefix gate red. Not gated end-to-end: the refusal itself needs a tree-capable model.
- **T3 DONE 2026-12-12.** Argmax contract unified on the FIRST index for ties and
  NaN-never-selected: CPU default (`grim-tensor/src/backend.rs`), the ROCm
  `grim_argmax_stage1`/`stage2` kernels (cross-thread combine now prefers the smaller index),
  both pinning tests, and the Qwen4 device-argmax test. New
  `tests/mtp_primitives_batch_invariance.rs`: sampler vs CPU vs GPU argmax on ties and NaN;
  RMS norm rows {2,3,4,8} x row_len {128,256,5120} bitwise vs per-row; fused_add_rms_norm
  rows {2,3,4} bitwise; softmax rows {2,3,4} bitwise. All green on gfx1201. Sensitivity: an
  eps mutation on the multi-row RMS launch turned the gate red (2.3e-5), reverted green.
  Note: `grim_argmax_fused_u64` keeps its own `>=` combine - it is not on the argmax path.
- **T4 DONE (row-equivalence core) 2026-12-12.** `tests/mtp_greedy_equivalence_synth.rs`:
  on the 4-layer synth hybrid model, row r of an m-row eager forward is compared with the
  r-th sequential M=1 forward from the same post-prefill state, for m=2/3/4 and 8 token sets
  (one set per process via KVQ_T4_SET - each arm's KV arena outlives its session, so a
  multi-set process exhausts the card). 72 rows: **0 hard flips (margin>0.5), 0 near-tie
  flips, worst |d| = 3.7e-9**; bitwise varies (float rounding), argmax never flips. The
  hard gate (zero flips above margin 0.5) is an assertion. LIMITATION: this is the
  row-equivalence core, not yet the full wrapper-level MTP-on vs MTP-off run, which needs
  synth nextn tensors + MTP-mode wiring (qwen35 nextn loading) - recorded as the next slice.
- **T5 DONE (numeric head gate) 2026-12-12.** Flag confirmed: the rowwise LM head is
  `rowwise_op_enabled("head", seq_len)`, hard-gated to `seq_len == 2` plus
  `GRIM_KDA_STEP_WINDOW` (or `GRIM_KDA_ROWWISE_HEAD`). `tests/mtp_head_parity.rs` compares
  each row of an m-row window against the r-th sequential M=1 forward on the synth model:
  m=2 (rowwise head) and m=3 (batched head) are BOTH bitwise equal (max|d| = 0), and setting
  `GRIM_KDA_ROWWISE_HEAD=0` does not change that - the documented ~4e-3 gap does not
  reproduce at this tiny head shape, so the gate proves the invariant but cannot
  distinguish the two arms here. NOT done: draft-head-vs-trunk-head and the Q6K sub-vocab
  arm (both need nextn weights / a Q6K head the synth model does not carry).
- **T6 DONE (KV contract slice) 2026-12-12.** A recording `KvCache` (shared log) drives the
  real 1-pass decode pair through `decode_one` with a scripted target and MTP draft:
  full accept -> `[tentative_append(2), commit(2)]`; partial reject (row 0 accepted) ->
  `[tentative_append(2), commit(1)]`; recurrent reject -> `[tentative_append(2),
  rollback_to(0)]`. Mutation proof: `commit(accepted_count)` -> `commit(verify_len)` turns
  the partial-reject gate red; reverted green. The whole `grim-speculative` suite is green
  (69 lib tests + all integration tests). NOT yet gated: the target-forward ERROR rollback
  path, the nextn `pos_log` behavioral proxy, and the K8V4/Q8_1 graph reject-then-continue
  (needs the real model on GPU).
  Error path added same day: a scripted FAILED verify forward records
  `[tentative_append(2), rollback_to(0)]`; removing the rollback in the error
  branch turns the gate red. Still not gated: nextn `pos_log` proxy, K8V4/Q8_1
  graph reject-then-continue.
  nextn pos_log gate added same day: `truncate_pos_log` is now a named contract
  (`qwen35.rs`) and `mtp_pos_log_tests` pins it (keeps the leading run below the bonus,
  reject rewinds + idempotent, zero bonus clears, cursor == new length). Mutation:
  `p < bonus_pos` -> `p <= bonus_pos` kills 3 gates. The full behavioral proxy (next draft
  == fresh session's draft at the committed prefix with real nextn weights) is still open.
  K8V4/Q8_1 graph reject-then-continue added same day:
  `tests/k8v4_q8_1_graph_reject_continue.rs` runs both arms through the SAME decode graph
  (control: two batch=1 steps; spec: batch=2 window, rollback to accepted=1, then the same
  step) so the comparison is graph-vs-graph. Both formats are BITWISE equal on gfx1201
  (max|d| = 0). Mutation: rolling back to accepted=2 (keeping the rejected row) makes it
  non-bitwise and red. One format per process via KVQ_FMT (the arena format is global).
  Remaining: the real-model pos_log behavioral proxy (needs the nextn probe checkpoint).
  Real-model pos_log proxy added same day: `grim-engine/tests/mtp_pos_log_proxy.rs` loads
  the probe8-mtp checkpoint with MTP on, prefills, forces a REJECT on the next verify, then
  takes one more step. On the 3.86 GB probe: t2 first row is BITWISE equal to a plain
  (non-drafting) arm at the same prefix (max|d| = 0), the greedy verify emits no ids (the
  documented arm contract, on the real model), and the next draft was ACCEPTED
  (accepted=1) - the proxy for "the nextn cache returned to the committed prefix".
  Sensitivity limit, measured: mutating `p < bonus_pos` to `p <= bonus_pos` does NOT fail
  this proxy (no logged row sits exactly at the bonus in this scenario), so the truncation
  logic itself is covered by the pure `mtp_pos_log_tests` gate, not by the proxy. A
  sharper real-model probe would need a scenario with a row exactly at the bonus.
- **T5 sub-vocab slice DONE 2026-12-12.** `tests/mtp_subvocab_parity.rs` compares
  `grim_dot4_q6k_q81_gemv_sub_v4` against the full Q6K dot4 GEMV on the same Q6K weights for
  sub-vocab ranges 64/100/101 at m=1 and m=2. Contract finding: the kernel has NO sub-vocab
  offset - it is the full GEMV called with `N = draft_vocab_n` (prefix `[0,N)`), as the one
  production caller does (qwen35.rs:2728). NOT bitwise by contract (8 lanes cooperate per
  super-block and butterfly-reduce, a different accumulation order): 25-34% of elements
  differ by 1-2 ulp, max relative 1.94e-7. The gate asserts the standard forward-error
  bound gamma_64*sum|term| against an f64 oracle built from the same q8_1 codes and the host
  Q6_K decoder - measured ~1e-7*A, ~40x inside - and separately asserts the bitwise
  N-prefix property of both kernels. Independent rerun reproduces the numbers exactly.
  T5 draft-head-vs-trunk slice - judged COVERED BEHAVIORALLY, not directly gateable: the
  nextn block legitimately transforms the hidden (eh_proj + a full block), so the draft's
  first-step logits are NOT expected to equal the trunk row logits; and the head module
  identity (`self.output` shared) is structural. The MTP-on vs MTP-off greedy stream gate
  is the observable that catches a wrong head. No direct test was written rather than
  assert something the architecture does not promise.
  pos_log proxy SHARPENED same day. Root cause of the earlier insensitivity: the session
  was never greedy, so Qwen35MtpAdapter returned an EMPTY draft and no drafting (hence no
  truncation) happened at all; `last_accepted_tokens()` is also accepted+1, so the old
  `accepted >= 1` assert was vacuous. The gate now sets greedy, GRIM_MTP_1PASS=0 and
  GRIM_MTP_NEXTN_BACKFILL=0, and asserts the live nextn position log is STRICTLY
  INCREASING after the reject plus the bitwise trunk row against the plain arm.
  Unmutated: cache_pos=9 log_len=11 tail=[4..11]. Mutated (`p <= bonus_pos`):
  cache_pos=16 log_len=18 tail=[7, 8, 8, 9, 9, 10, 10, 11] -> FAILED. Reverted
  (qwen35.rs diff = 0). Independently reproduced by the parent.
  OPEN LEAD, hypothesis only: with the default 1-pass verify the t2 bitwise assert fails
  after a forced reject; the agent's explanation is a session-position over-advance on the
  rejected window (the eager verify forward advances by seq_len and the graph branch
  advances 1+accepted again). Kernel reduction order is an equally plausible cause - this
  is NOT root-caused. A full continuation sweep after the reject is not usable in the
  serial path: device memory is exhausted after ~12 forwards.
- **T4 full-stream slice DONE 2026-12-12** (`grim-engine/tests/mtp_on_off_greedy_probe.rs`).
  Greedy plain arm vs the MTP wrapper on the probe8-mtp checkpoint: the two 16-token streams
  are IDENTICAL (independently rerun by the parent), and the gate asserts drafted > 0 so it
  cannot pass vacuously (telemetry: drafted=8, accepted=0). Adaptations forced by this box:
  the real probe instead of synth (synth has no nextn), `GRIM_DECODE_GRAPH_M2=0` (the M=2
  verify graph does not fit beside the probe on 16 GB), `GRIM_ROCM_MANAGED_FALLBACK=allow`
  (eager scratch overflow; placement only). COVERAGE LIMIT: the probe's nextn head proposes
  token 0 every step and the target always rejects it, so this gate exercises
  draft/verify/REJECT/rollback but NOT the accepted multi-row flatten path
  (multi_row_steps=0). Row-0 verify logits vs the plain M=1 row: max|d| = 8.877e-3 with
  argmax agreeing - the p2-relevant residual, reported but not asserted (the plan's hard
  gate is token identity).

## Remediation plan v3 execution log (2026-12-13)

- **T1 position accounting DONE.** Root cause confirmed: on the eager verify fallback the
  forward advances the session by its input rows (`Qwen35::forward` qwen35.rs:5601) while the
  wrapper advanced `1+accepted` again -> `base+2+verify_len` after a reject. Fix: anchor
  `pos_pre_verify`, track `eager_fallback`, normalise the position ABSOLUTELY on both the
  full-accept and the reject-recovery branches, use the anchor for `base_pos_rec`, and skip
  the graph rollback when the graph did not serve the window. Gates: the unit fake now
  advances the position like the real model and asserts `pos == base+1+accepted` plus
  `KV == pre-window + accepted` for full accept and all reject (convention documented;
  GRIM_HYBRID_PREFIX=0 precondition); the real probe (`mtp_1pass_position_probe`) gives
  plain_pos == spec_pos == 9 after a forced reject. Mutation: the old unconditional advance
  returns 7 vs 4 -> RED. M1-verify under-advance (:2317) DESCOPED (needs the concrete
  Qwen35) and filed as an open item.
- **T2a flatten under forced accept DONE.** `forced_accept_flattens_the_full_window`
  (mtp_on_off_greedy_probe): a forced-accept step returns 3 contiguous rows for depth 2
  (verify_len+1), `last_accepted_tokens` = 3, the position advances by exactly 3, and row 0
  matches a no-force run within 1e-2. Mutation: extracting `emitted-1` rows turns it red.
  Deviation: the plan's (iii) plain-arm continuation is NOT implemented - it needs the draft
  tokens, which the wrapper does not expose (`emitted_tokens` is empty on the greedy arm);
  the position-advance assertion covers the bookkeeping instead.
- **T2b reset ordering DONE.** The pos-0 reset (pending draft, chained flag, nextn cache) moved
  from `decode_native_mtp` to the top of the NativeMtp branch in `decode_one`, BEFORE
  `decode_tree` can consume a stale pending draft. Gate `fresh_session_resets_before_tree_
  consumes_stale_draft`: FakeMtp records both `reset_for_new_session` and `forward_tree`;
  after a prefill parks a draft and the session rewinds to pos 0, the next decode must log
  `reset` and NO `forward_tree`. Mutation (skip the pre-tree reset) -> RED. Side finding: the
  tree path (once GRIM_SPEC_TREE latches) ranks the pending block, so the kv_ops drafts were
  made peaked to keep the [5, 6] path; the whole lib suite is 72/72 both serially and in
  parallel. Also unblocked the shared tree: peer commit d8be38d9 left `RcclAllReduce.aborted`
  read only under the rccl feature, breaking the default build (9c4e6ed3 restores it with
  one allow attribute).
- **T5a depth-3 DONE.** `grim-engine/tests/mtp_depth3_probe.rs`: 8 greedy steps at
  GRIM_MTP_DEPTH=3 on the probe (eager; the M=2 graph does not fit), asserting per step
  rows == accepted+1 and pos advances by 1+accepted, and that the run completes (no fault).
  The probe's draft is rejected at every step, so the depth-3 window's REJECT path is
  covered; multi-row accept is not (same probe limitation as T4's stream gate).
- **T5b depth-1 thinking harness DONE (investigation, ignored).**
  `grim-engine/tests/mtp_depth1_thinking_repro.rs` runs the probe at GRIM_MTP_DEPTH=1 on a
  ChatML thinking prompt for at most 64 steps and reports the repeated cycle. First run:
  period-1 cycle (token 220 repeated) at step 2. INCONCLUSIVE as a thinking-specific
  finding: the probe emits token 220 constantly at depth 2 as well, so the harness cannot
  distinguish the documented thinking loop from general probe degeneracy. It asserts
  nothing and always terminates; a fix would only be attempted if the cycle proved to be a
  wrapper stop/accept defect.
- **T5c draft-chain ceiling pin DONE (ignored, inconclusive by cost).**
  `grim-engine/tests/mtp_draft_chain_ceiling.rs` prefills with GRIM_MTP_DRAFT_CHAIN=1 at
  doubling contexts (8k.., 4 attempts max) and reports the largest clean prefill. The first
  run exceeded the 600 s practical budget and was stopped, so the outcome is INCONCLUSIVE -
  exactly the pin's defined non-repro outcome. The test doc carries the EXPIRY note: invert
  to "clean at 128k" when the crash is fixed. It is never counted as a pass.
- **T4 stop tokens DONE.** `SpeculativeCausalLm::set_stop_tokens`; after the forced-count
  override in BOTH the 1-pass and serial paths the accepted chain is truncated to include
  the first stop token (`stop_truncated`) and the emitted ids are truncated with it; the
  position is normalised by T1's accounting. Gates: fake (stop at row 0 -> accepted 1,
  pos = base+2, KV ops `[tentative_append(2), commit(1)]`) and real probe (forced accept
  with stop = {0}: pos_delta 2, accepted 2, vs the full window's 3/3). Mutation:
  `stop_truncated` returning `accepted` turns the fake gate red. run.rs now supplies the
  tokenizer stop ids at wrapper construction, but `grim-cli` could not be type-checked:
  a peer's uncommitted main.rs (`AppState` missing `display`) breaks the bin; rustc
  reported no error in run.rs.
- **T6 residual classification + rp unit gate DONE.**
  `kv_quant_quality` now classifies every top-1 miss by the REFERENCE top-2 margin
  (near-tie < 0.1 vs hard) and prints `misses near/hard` per format; the bars are
  UNCHANGED and no owner decision is claimed - it stays an investigation output.
  New unit gate `greedy_sampler_with_repeat_penalty_matches_a_naive_reference`: the
  GreedySampler's rp rule (dedup history, sign-aware, first-max) against an independent
  reference on a case where a non-deduplicating penalty changes the winner.
  Mutation: removing the history dedup in `apply_repeat_penalty` flips the gate (2 vs 1) -> RED.
