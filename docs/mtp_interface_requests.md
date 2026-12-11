# MTP interface requests / seam decisions

Append-only notes between lanes. Task 0 owner answers here.

## Task 0 decisions (seam merged)

1. **Base branch is `0c7db879`, not local `main`.** Local `main` (775ecdc2) is 70
   commits behind the trunk tip the plan was written against. All `mtp/*`
   branches are cut from `0c7db879`. Rebase on `0c7db879`/the integration tip,
   never on stale `main`.
2. **`DraftBlock.point_mass: bool` added.** Adding the field touched every
   existing `DraftBlock` literal with a mechanical `point_mass: false`
   (behavior unchanged). Lane C owns flipping `qwen35_mtp_adapter.rs`,
   `tiny_draft_backbone.rs`, `eagle3_drafter.rs` to `true` where the proposer is
   deterministic.
3. **`verify_dispatch` is called at the two block verify sites** in
   `decode_native_mtp` (1-pass block path and the eager draft-rows path). The
   `PointMass` arm calls `hooks::verify::point_mass_path(...)`, a stub that
   returns `Error::Unimplemented` until Lane C fills it. The chained verify path
   has no `DraftBlock` and stays `Existing`.
4. **`hooks::tree::tree_uniforms` keeps the clone-per-draw bug on purpose.**
   `tests/seam_defaults.rs::tree_uniforms_matches_legacy_sequence` pins the
   legacy bits (seed 123456789 -> `0x3bea_a800` repeated). Lane C updates that
   golden in the same change that fixes the RNG.
5. **`hooks::tree::commit_tree` keeps `commit(emitted-1)` without a prefix
   check.** Lane C adds the BFS-prefix refusal there.
6. **`hooks::greedy::GreedyVerifier`** trait exists and
   `SpeculativeCausalLm::set_greedy_verifier` installs it. The wrapper calls it
   in the greedy ROCm branch after the repeat-penalty fallback; `None` (default)
   keeps the host loop. Lane E wires the engine.
7. **`hooks::source::pick(pending_mtp_draft, greedy, cost)`** reproduces the
   legacy suffix gate. Lane F fills the arbitration body.
8. **`SpecStats` is wrapper-level** (`Mutex<SpecStats>`) and reported via
   `CausalLm::spec_stats`. `hooks::stats::on_step` folds one step.
   `hooks::ledger::{StepLedger, Stage}` has the pure math; Lane A adds timing.

## Open

- Pre-existing red at the base commit:
  `speculative_e2e_integration::test_confidence_scheduler_dynamic_block_length_and_adaptation`
  fails at `0c7db879` without any MTP changes. Not a seam regression; do not
  attribute it to a lane.

## Lane A request: `GRIM_DECODE_LEDGER=1` timing brackets in `decode_native_mtp`

Lane A owns `hooks/ledger.rs` and the report side; `speculative_wrapper.rs` is
frozen for this lane, so the brackets below need the wrapper owner. Nothing in
the seam signature changes: the wrapper only fills a `StepLedger` from timers it
already takes and calls `hooks::ledger::record`.

Already available in `hooks/ledger.rs` (Lane A, committed): `enabled()`,
`sync_ms(&Device)` (returns 0.0 when off or non-GPU), `StepLedger`, `record`,
`drain`, `LedgerSummary::from_samples` (fills the Task 7 go/no-go table).
`crates/grim-cli/src/bench_decode.rs` drains the ring per prompt into
`DecodeBenchReport.ledger`, so once the wrapper records, the report has data.

Proposed minimal diff (anchors: `speculative_wrapper.rs` at `73ef2dcb`):

1. Entry, beside `let step_t0 = Instant::now();` (~1544):
   ```rust
   let ledger_on = hooks::ledger::enabled();
   let mut ledger = hooks::ledger::StepLedger::default();
   ```
2. Chained verify path (~1704-1843):
   - `ledger.verify_ms = t_verify_ms;` (~1744)
   - bracket the host accept (verification + emitted-logits extraction,
     ~1745-1793): `let t_accept0 = Instant::now(); ... ledger.accept_ms = t_accept0.elapsed().as_secs_f64() * 1000.0;`
   - bracket the commit/publish/rollback/re-draft block (~1794-1835):
     `ledger.commit_ms = ...` (the re-draft `predict_multi_after_forward` at
     ~1832 goes to `ledger.draft_ms` instead)
   - before `return Ok(emitted_logits);` (~1842):
     ```rust
     ledger.sync_ms = hooks::ledger::sync_ms(session.device());
     ledger.wall_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
     if ledger_on { hooks::ledger::record(ledger); }
     ```
3. 1-pass block verify path (~1853-2536):
   - `ledger.verify_ms = t_verify_ms;` (~2122)
   - `ledger.accept_ms = t_accept_ms;` (~2279) plus a bracket around
     `verify_dispatch` (~2140-2163) if the pre-extract accept cost matters
   - `ledger.commit_ms = t_rb_ms;` (~2474) plus a bracket around the
     commit/rollback sections (~2280-2535) that `t_rb_ms` does not cover
   - `ledger.draft_ms = t_draft_ms;` (~2323 / ~2484 / ~2527)
   - sync/wall/record before the return at ~2535 (same 5 lines as above).
4. No-pending-draft path (~2541-2827):
   - draft: `ledger.draft_ms = t_draft.elapsed()...` (~2599-2605)
   - verify: bracket the verify forward (~2640-2680)
   - accept: bracket `prepend_base_row` + verify_dispatch (~2685-2727)
   - commit: bracket the commit/rollback/replay section (~2729-2821)
   - sync/wall/record before the final `Ok(accepted_logits)` (~2827).

Acceptance: with `GRIM_DECODE_LEDGER=1` a 27B run yields
`covered_frac_p50 >= 0.90` (else a stage is missing); with the flag unset there
are no records and no extra device syncs (`sync_ms` is a 0.0 no-op).

Lane A stops this step here per the interface-request rule.


## Answer (integrator): Lane A ledger request ACCEPTED and implemented

Commit on `mtp/integration` after this doc edit: `perf(spec): decode ledger timing brackets in decode_native_mtp`.
The three verify-return paths (chained, 1-pass block, no-pending-draft) now fill
`StepLedger` (`verify`/`accept`/`commit`/`draft`) and record `sync_ms` + `wall_ms`
before returning, only when `GRIM_DECODE_LEDGER=1`. `commit_ms` is the bracketed
commit/rollback/replay region minus the re-draft portion (clamped at 0).
Not runnable here: the acceptance `covered_frac_p50 >= 0.90` needs a real 27B
run; the first owner run must validate it (bracket attribution is unverified
without a model).

## Open (integrator, 2026-12-09): grim-cli bin link workaround found

The bin links when the final crate is given the system OpenSSL explicitly, with
no global RUSTFLAGS and therefore no full rebuild:

```bash
CARGO_TARGET_DIR=<target> cargo rustc -p grim-cli --bin grim-cli -- \
  -C link-arg=-l:libcrypto.so.4 -C link-arg=-l:libssl.so.4
```

Reason: `/usr/lib/aws-lc/libcrypto.so` shadows the system OpenSSL for `-lcrypto`;
appending the real sonames at the end of the link line resolves
`ERR_get_error_all`. The binary then runs. This is an environment workaround,
not a repo change - not wired into the build system.

## Correction (integrator): the bin link workaround is not sufficient at runtime

`cargo rustc ... -C link-arg=-l:libcrypto.so.4 -C link-arg=-l:libssl.so.4`
makes the bin LINK, but the resulting binary references symbols from two
libcrypto providers that share the SONAME `libcrypto.so` (system OpenSSL 4 and
aws-lc, whose dev symlink in /usr/lib/aws-lc shadows it). At runtime the loader
can fail with `undefined symbol: ECDSA_SIG_get0_r, version AWS_LC_1.0` from
`libcrypto-awslc.so.1`, and it is intermittent across invocations (some runs
start fine, others die before loading the model). A proper fix is
environment-level: stop the aws-lc install from shadowing OpenSSL, or build
with one crypto provider. Until then, CLI runs are not reliable.
