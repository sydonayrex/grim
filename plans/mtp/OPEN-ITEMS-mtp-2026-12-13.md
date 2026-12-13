# Open MTP items after the remediation plan (2026-12-13)

Each item names why it is open and what would close it. Nothing here is silently
dropped: every one has either a gate, a pin, or a written descope.

## 1. M1-verify full-accept under-advance
- Evidence: `crates/grim-speculative/src/speculative_wrapper.rs:2317` - the accept
  branch's `session.advance_pos(1 + accepted_count)` sits inside `if use_m2_graph`, and
  the M1 graph path never advances the session position.
- Why not fixed here: the M1 branch downcasts the target to the concrete
  `Qwen35` (`:1953-1958`), which the unit fakes cannot reach, and the M=1 graph's memory
  headroom beside probe8 on 16 GB is unproven. A fix without a gate would be blind.
- Close with: the same `set_pos(pos_pre + 1 + accepted)` normalisation T1 added, once an
  M1-capable harness exists (a Qwen35-typed fake or a probe run where the M1 graph fits).

## 2. k8v4 and kv6 top-1 below the pre-registered 99% bar
- Evidence: at the current (correct) f16 reference, 192 positions: k8v4 97.40%, kv6
  98.96% (`kv_quant_quality`, `assert!(failures.is_empty())` fails on the bars).
- Why not closed: the bars are owner territory and the reference itself changed from a
  degenerate PPL ~11162 to ~3.703 when peer KVQ/attention fixes landed, so the bar was
  calibrated against a vacuous reference. The harness now prints near-tie vs hard miss
  counts; the decision (recalibrate vs kernel investigation) belongs to the owner.
- Close with: an owner decision informed by the near/hard classification, or a kernel
  fix if the misses are hard.

## 3. Draft-chain >=128k crash root cause
- Evidence: `plans/target_262k_gap_plan.md` - the crash was never root-caused; the
  ordered teardown fix landed (`decode_graph.rs:6135-6178`) but no clean post-fix
  reproduction exists.
- Pin: `crates/grim-engine/tests/mtp_draft_chain_ceiling.rs` (ignored, EXPIRY note).
  First run exceeded the 600 s budget on this box -> INCONCLUSIVE by cost.
- Close with: a machine/time budget where the doubling sweep completes, then invert the
  pin to "clean at 128k".

## 4. Probe coverage limits (not defects)
- The probe's nextn head always proposes token 0 and is always rejected, so no gate on
  this box exercises accepted multi-row flattening (T2a does via FORCE_ACCEPT) or a real
  accept in the stream gate (`multi_row_steps=0`).
- The depth-1 thinking harness is inconclusive: the probe emits token 220 constantly at
  every depth, so a cycle is not thinking-specific.
- Close with: a stronger MTP-capable checkpoint on disk.

## 5. Sampled MTP and the device verifier
- The CPU point-mass path is fixed for MTP (`DraftBlock.point_mass`, q = 1 at the draft
  token), but the device verifier kernel has no point-mass mode.
- CUT because unreachable: point-mass drafts are produced only when greedy
  (`qwen35_mtp_adapter.rs:131`), and the GPU verifier runs only when `!greedy`
  (`speculative_wrapper.rs:797`). Reopen if either invariant changes.

## 7. Tree non-prefix refusal costs throughput
- `decode_tree` now refuses a non-BFS-prefix accepted path and rolls back
  (`mtp-gate-t2-tree`), which discards otherwise-accepted tokens.
- Close with: KV compaction of the accepted path (the real fix, not planned here).

## 8. grim-cli stop-token wiring is type-check-blocked
- `run.rs` supplies the tokenizer stop ids to the wrapper (T4), but `grim-cli` cannot be
  type-checked because a peer's uncommitted `main.rs` (`AppState` missing `display`)
  does not compile. rustc reported no error in `run.rs`.
- Close with: re-running `cargo check -p grim-cli` once the peer's edit lands.
