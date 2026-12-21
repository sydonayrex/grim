# Purpose

`hooks` is the frozen seam between `SpeculativeCausalLm` and the MTP lanes: the call
sites (`greedy`, `ledger`, `source`, `stats`, `tree`, `verify`) that lanes fill in
without editing `speculative_wrapper.rs`. Signatures are frozen after the seam merge;
changing one is a cross-lane contract change, not a local edit.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim` on GitHub. Default branch `main`; all work lands via
  pull requests.

# Skills

Inherit the parent chain (`../../TLDR.md`); never drop the baseline.

- Baseline
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Speculative decoding / MTP
  - Source: `grim-mtp`, `mtp-tuning`
  - Trigger: touching verify routing, tree commits, or draft-source arbitration.
- Rust systems work
  - Source: `rust`, `rust-testing`
  - Trigger: any change here.

# Local Contracts

- **Commit plane.** `commit_plane_enabled` is re-exported from `grim_core::env_config`:
  default ON, disabled by `GRIM_SPEC_COMMIT_PLANE=0`/`false`/`off`. Verify windows run in
  speculative state and a partial accept advances the anchor by exactly its accepted
  rows with the device commit kernels `grim_gdn_commit_{ssm,conv}_n`. The predicate
  lives in grim-core so the model's row recording and this gate cannot disagree.
- **Verify routing (`verify`).** `verify_dispatch` picks `PointMass` only for a
  point-mass draft, sampled (non-greedy), and when the device verifier is not ready;
  everything else uses `Existing`. `gpu_verify_ready` requires: non-greedy, identity
  sampler transform (`verify_transform_is_identity`), an installed verifier, target
  logits on device, draft logits on device (or point-mass), and
  `uniforms >= verify_len + 1`. Any active transform keeps the exact CPU path.
- **Point-mass verify.** `p_rows` has one target row per draft position plus the bonus
  row; accept draft `d` with `p(d)`, on reject sample from `p` with `d` removed and
  renormalized, and if all drafts are accepted sample the bonus row. Returns
  `(accepted_count, emitted_tokens)`.
- **Tree uniforms (`tree`).** `tree_uniforms` draws `n` uniforms from one advancing
  request RNG so seeded requests are reproducible and each uniform is distinct; it
  falls back to a fixed-seed `SimpleRng` when the session has no request RNG.
- **Tree commit (`tree`).** `commit_tree` tentatively appends one KV slot per node and
  keeps the accepted prefix. The accepted path must be the BFS prefix `0..len`;
  a non-prefix path is rolled back and fails with `Error::Unimplemented` (compaction is
  deferred, never silently corrupting the cache).
- **Draft source (`source`).** Default gate: suffix only when no MTP draft is pending
  and the step is greedy. With `GRIM_SPEC_ARBITRATE=1` the E[tokens]/ms margin decides;
  a pending MTP draft is still reported `Mtp` because the wrapper verifies it anyway.
  Suffix drafts are greedy-only (they have no draft-head logits).
- **Greedy verify (`greedy`).** `GreedyVerifier` is backend-agnostic; `None` on the
  wrapper keeps the host accept loop. Device greedy is opt-in via
  `GRIM_SPEC_GREEDY_DEVICE` (`1`/`true`/`on`).
- **Ledger (`ledger`).** Enabled only when `GRIM_DECODE_LEDGER` is exactly `"1"`. Stages
  are Base, Draft, Verify, Accept, Commit, Sync; `Recorder` is a process-wide ring drained
  once per prompt. `StepLedger::covered_frac` below ~0.9 means a stage is missing from
  instrumentation. `sync_ms` drains the ROCm queue only when enabled.
- **Stats (`stats`).** `on_step` records drafted/accepted/emitted totals and per-position
  drafted/accepted counters into `grim_core::spec_stats::SpecStats`.
- **Workspace rules.** Edition 2024, MSRV 1.86.0, `[workspace.lints]` deny warnings.

# Work Guidance

- Build: `cargo build -p grim-speculative`.
- Test through the owning crate: `cargo test -p grim-speculative --no-fail-fast`;
  relevant targets are `source_arbitration`, `step_ledger`, `tree_verify_exactness`,
  `seam_defaults`, `point_mass_verify`, and `point_mass_device_route`.
- Lint/format before sending: `cargo fmt --all -- --check` and
  `cargo clippy -p grim-speculative -- -D warnings`.
- Follow the wrapper's pattern for per-token env reads: latch them in `OnceLock` (the
  process environment is not mutated at runtime).

# Verification

`hooks` has no test target of its own; it is covered by the parent suite. Ran on this
box 2026-12-20: `cargo test -p grim-speculative --offline --no-fail-fast` - lib target
98 passed; hook-facing integration targets (`source_arbitration`, `step_ledger`,
`tree_verify_exactness`, `seam_defaults`, `point_mass_verify`, `point_mass_device_route`)
passed. The only failing target was `mtp_rollback_honesty` (3 of 5), which lives outside
`hooks`. `cargo fmt` and clippy were not run.

# Child TLDR Index

No child TLDRs.
