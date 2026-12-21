# Purpose

`grim-scheduler` is grim's continuous-batching decision layer. It owns the request
queues (waiting/running/swapped/paused), latency-aware admission control, chunked
prefill accounting, LoRA/adapter grouping for batch dispatch, the readiness-driven
pipeline dispatcher, the self-tuning knob controller, and the hybrid CPU/GPU attention
block partition. It decides what should run on the next engine tick; it never executes
a model or allocates KV memory.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim` on GitHub. Default branch `main`; all work lands via
  pull requests.

# Skills

Inherit the root Skill chain (`../../TLDR.md`). Narrow it here to:

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems work
  - Source: `rust`
  - Trigger: any change to this crate.
- Measurement
  - Source: `benchmarking`
  - Trigger: claiming a latency, throughput, or scheduling-cost improvement.

# Local Contracts

- **Toolchain.** Inherits the root contract: edition 2024, MSRV 1.86.0, and
  `[workspace.lints]` denies warnings. Fix warnings; an `#[allow]` must be local and
  justified.
- **Decision layer only.** `Scheduler::schedule()` returns a `SchedulerOutput`;
  `grim-engine` executes it and `grim-memory` owns KV blocks. No model calls, no
  allocation, no I/O in this crate.
- **Queues.** `waiting`, `running`, `swapped`, `paused`; `finish(id)` removes the id
  from running/swapped/paused. `pause`/`resume` keep KV alive - paused is not preempted.
- **One tick = `schedule()`.** Order: deterministic or priority sort -> pressure
  evaluation -> swap-in when pressure lifts -> admission -> preemption under token
  pressure -> chunked prefill -> decode ids -> LoRA grouping.
- **Priority is one policy.** Admission is priority-descending with stable arrival
  order breaking ties; preemption evicts the lowest priority, earliest-arrived first.
- **Strict determinism.** `DeterminismMode::Strict` sorts waiting and running by
  request id before deciding.
- **Prompt invariant.** `Request::prompt_ids_agree()`: every prompt-rewriting step
  (text alignment, compression, chunking) must keep `prompt_tokens == input_ids.len()`.
- **Chunked prefill.** `consumed_tokens` accumulates across passes and never resets;
  a partially prefilled request must never appear in `decode_ids`; exactly one running
  entry per request (replace, never push a duplicate). `prefill_block_align` (set to
  `grim_memory::BLOCK_SIZE` under hybrid prefix reuse) rounds passes to block
  boundaries; `chunk_offsets()` exposes drain progress.
- **Pressure.** Token arithmetic (backlog, waiting depth > 10, running tokens) OR a
  wired `KvPressureSource` reporting occupancy >= `KV_PRESSURE_THRESHOLD` (0.9).
- **Admission.** `AdmissionController` predicts TTFT from an EMA throughput estimate
  (alpha 0.3) and defers past `target_ttft_ms`/`target_itl_ms`; a solo waiting request
  is always admitted (livelock bypass); `target_ttft_ms == 0` disables TTFT gating.
- **Output grouping.** `LoraRowSegment::plan_for_rows` is the execution contract for
  fused multi-LoRA; `adapter_batches` and `lora_segments` are advisory.
- **Readiness dispatch (RRFP).** `ReadinessDispatcher` arbitrates dependency-ready
  microbatches; under pressure a ready decode defers contending prefill.
- **Self-tuning.** Four knobs tune independently against EMA observations (alpha
  0.15): chunked prefill size and max batched tokens against TTFT, speculative block
  length against ITL, KV compression bit width against quality drift; each has a
  floor and ceiling.

# Work Guidance

- Build: `cargo build -p grim-scheduler`; test: `cargo test -p grim-scheduler
  --no-fail-fast`.
- CI-style lint: `cargo clippy -p grim-scheduler --lib --no-default-features -- -D
  warnings`.
- Unit tests live in `src/lib.rs`, `src/self_tuning.rs`, `src/readiness_dispatch.rs`;
  the cross-crate integration test is `tests/scheduler_engine_integration.rs`.
- Changing queue semantics: re-run this crate's tests and then
  `cargo test -p grim-engine --lib --no-default-features`, because the engine's tick
  tests depend on scheduler behavior.
- `README.md` documents the public API; keep it and this TLDR consistent.

# Verification

- Ran 2026-12-20 in this session (rustc 1.98.0, CPU):
  `cargo test -p grim-scheduler --no-fail-fast` - lib 44 passed;
  `scheduler_engine_integration` 4 passed; 0 failed.
- CI (`.github/workflows/ci.yml`) runs the clippy command above and
  `cargo test -p grim-scheduler`.
- No performance claim is recorded here; scheduler-cost claims require a same-session
  on/off measurement per the root contract.

# Child TLDR Index

No child TLDRs.
