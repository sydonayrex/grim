# Purpose

`src/engine/` holds the `impl Engine` blocks, split by concern out of the former
monolithic `lib.rs`:

- `core.rs` - construction and config (block pool, KV quant/spill, tensor parallel,
  disaggregation bootstrap, scheduler wiring, SCYTHE profiler/controller).
- `model_registry.rs` - model registration, unload, idle eviction, small-M policy
  ownership, MoE budget reconfiguration, DSpark model building.
- `requests.rs` - request enqueue, placement/admission, session hydration, finish.
- `scheduler.rs` - `tick()`, prefill/decode drives, graph capture, bucket groups,
  `step_one`/`step_batch`.
- `speculative.rs` - speculative registration (MTP/Eagle3/DSpark), telemetry, and the
  ROCm rejection/greedy verifiers.
- `scythe.rs` - disaggregation routing and SCYTHE farm registration.
- `telemetry.rs` - metrics, snapshots and state accessors.
- `adapters.rs` - LoRA adapter lifecycle and batched application.

The module is private (`mod engine;` at the end of `lib.rs`); only items re-exported at
the crate root are public API.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim` on GitHub. Default branch `main`; all work lands via
  pull requests.

# Skills

Inherit the parent crate Skill chain (`../TLDR.md`). Narrow it here to:

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems work
  - Source: `rust`
  - Trigger: any change in this subtree.
- Speculative decoding / MTP
  - Source: `grim-mtp`
  - Trigger: `speculative.rs` or the verify paths in `scheduler.rs`.
- ROCm placement and graph capture
  - Source: `rocm-hip`
  - Trigger: `scythe.rs`, decode graph capture, disaggregated KV handling.

# Local Contracts

- **One concern per file.** Every file is an `impl Engine` block (plus private
  helpers) under `use crate::*;`. A new method goes into the file matching its concern;
  do not grow `lib.rs` back into an engine implementation.
- **Visibility.** Only `pub` items re-exported through `lib.rs` are crate API; helpers
  stay `pub(crate)` or private.
- **Tick contract (`scheduler.rs`).** One `schedule()` per tick; prefill runs before
  decode in the scheduler's order; paused ids are skipped; outcomes land in
  `last_outcomes`; TTFT/ITL are measured on forward wall time; tuned knobs are
  re-applied every tick. Tests that need deterministic chunking pin knobs in the
  `SelfTuningController`, not on the scheduler.
- **Prefill bookkeeping.** Scheduler `consumed_tokens` is what was budgeted;
  `prefill_progress` is what the engine actually prefilled. For a chunked request read
  the latest running entry for the id, never the first.
- **Decode identity.** Graph capture/replay keys include model id, sorted adapter ids
  and speculative strategy; bucket-graph groups replay only when the request set
  matches the pinned slot assignment, otherwise the eager path runs.
- **Request lifecycle.** Enqueue creates exactly one session and one scheduler entry,
  or parks the request on the VRAM waitlist. `finish_request` clears sessions,
  outcomes, RNG slots, pins and prefix claims. A request must never own two running
  entries.
- **Speculative registration.** `register_speculative` is the single insertion point
  for `models`: it captures hyperparameters and modality before wrapping, resizes the
  SCYTHE controller from `num_layers_hint`, and installs verifiers. Greedy verification
  must apply the same sampling parameters as the sampler.
- **Disaggregation.** The effective pool role is refreshed every tick from peer
  heartbeats; failover to `Colocated` gates remote KV fetch.
- **State lives on `Engine`.** No new global state: per-request maps are keyed by
  request id and removed on finish; new fields go on `Engine` in `lib.rs`, are
  initialized in `core.rs`, and cleaned up in `requests.rs`.

# Work Guidance

- Find a method: `rg "fn <name>" crates/grim-engine/src/engine`.
- Fast loop: `cargo test -p grim-engine --lib --no-default-features`.
- Adding state: declare the field on `Engine` (with a doc comment) in `lib.rs`,
  initialize it in `Engine::new` (`core.rs`), and release it in `finish_request`
  (`requests.rs`).
- Changing `tick()` / `step_batch` / admission: run the engine lib tests and
  `cargo test -p grim-scheduler`.

# Verification

- Same evidence as the parent crate: 2026-12-20 this session, grim-engine lib
  164 passed / 3 ignored with `--no-default-features`, plus the audio and diffusion
  pipeline test targets. See `../TLDR.md`.
- ROCm-only paths in this subtree (graph capture, SCYTHE farm, disaggregation) were not
  exercised by that CPU run; verify them on the ROCm box and record the evidence.

# Child TLDR Index

No child TLDRs.
