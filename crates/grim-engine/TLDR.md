# Purpose

`grim-engine` is the inference orchestrator. The `Engine` wires the scheduler, paged KV
block pool, model registry, per-request sessions, LoRA adapters, speculative-decoding
wrappers, SCYTHE-2 placement/routing, tensor-parallel configuration, disaggregated KV
routing and the multimodal execution pipelines into one tick-driven runtime.
`grim-server` and `grim-cli` drive it; it drives `grim-scheduler`, `grim-memory`,
`grim-speculative` and the model/backend crates.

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
- Speculative decoding / MTP
  - Source: `grim-mtp`
  - Trigger: touching the speculative wrapper, verify paths, MTP/Eagle3/DSpark
    registration, or acceptance telemetry.
- Placement / graph capture on ROCm
  - Source: `rocm-hip`
  - Trigger: SCYTHE-2 routing, decode graph capture, disaggregated KV paths.
- Measurement
  - Source: `benchmarking`
  - Trigger: claiming TTFT/ITL/tok/s changes.

# Local Contracts

- **Toolchain.** Inherits the root contract: edition 2024, MSRV 1.86.0, warnings
  denied by `[workspace.lints]`; an `#[allow]` must be local and justified.
- **Orchestrator, not implementer.** It owns loop state and dispatch; tensor algebra
  lives in backends, allocation in `grim-memory`, queue policy in `grim-scheduler`,
  model math in `grim-models/*`, and trait definitions in `grim-core`.
- **`EngineConfig` defaults:** `max_batched_tokens` 4096, `max_num_seqs` 8,
  `block_pool_capacity` 1024, `num_kv_heads` 4, `head_dim` 128, `target_ttft_ms` 2000,
  `target_itl_ms` 100, `Relaxed` determinism; `tp_size`/`tp_gpus` default from
  `GRIM_TP_SIZE`/`GRIM_GPUS`.
- **Registry.** `register_model` wraps every model in `SpeculativeCausalLm`
  (`Strategy::Plain` when no draft bundle is attached) and evicts idle models beyond
  `GRIM_MAX_LOADED_MODELS` (default 4) in load order.
- **Admission path** (`enqueue_request_with_kv`): text alignment -> session-hash record
  -> SCYTHE farm pin or VRAM waitlist -> `admit_placed_request`: memory certificate
  (prompt + `max_new_tokens` against live free device memory and `BoundaryVector`) ->
  pool admission (drops oldest session pins when short) -> session with
  `PagedKvCache` on the model's device -> `prepare_session` hook -> scheduler enqueue.
  A request parked on the VRAM waitlist has no session, pin, or scheduler entry.
- **`tick()` ordering:** retry waitlist -> disaggregation failover -> `schedule()` ->
  prefill in returned order (paused ids skipped) -> decode via `step_batch` -> record
  outcomes, TTFT/ITL and EMAs -> re-apply self-tuning knobs. Errors propagate as
  `Result`; a panic would poison engine state.
- **Sessions.** Exactly one `SessionT` per admitted request in `sessions`. Pause/resume
  must not change `current_pos` or KV. `finish_request` releases radix-tree claims
  before rolling KV back.
- **Speculative wrapper.** All decode goes through the wrapper; verifiers are installed
  at registration (`RocmSpeculativeVerifier`, plus the opt-in RDNA4 device greedy
  verifier behind `GRIM_SPEC_GREEDY_DEVICE`). Greedy output must be token-identical with
  speculation on and off.
- **Determinism.** `DeterminismMode::Strict` gives each request a `DeterministicRng`
  seeded from its id; per-request RNG slots are cleared on finish.
- **Graph capture identity.** Decode graphs fold in request id, model id, sorted
  adapter ids and speculative strategy - two steps that disagree on any of these must
  never replay each other's graph.
- **Feature flags.** `default = ["rocm"]`; `cuda` and `metal` are opt-in backend probes
  (same option for `grim-nn`/`grim-autograd` memory dispatch), `rocm-mem` is a marker.
  Every feature combination must compile; missing hardware degrades with a clear error.
- **Tensor parallel.** `GRIM_TP_SIZE > 1` means one OS process per rank (Design A).
  Invalid distributed config panics in `Engine::new` by design, so it is never silently
  mis-sharded.
- **Subtree split.** `src/lib.rs` owns `Engine`, `EngineConfig`, `LoadedModel`,
  `LoadedAdapter`, `StepOutcome` and re-exports; `src/engine/` holds `impl Engine`
  blocks by concern; `src/pipelines/` holds multimodal execution shells. Put new
  methods in the matching subtree file, not back into `lib.rs`.

# Work Guidance

- Build: `cargo build -p grim-engine`; test: `cargo test -p grim-engine
  --no-fail-fast`.
- CI-style lint: `cargo clippy -p grim-engine --lib --no-default-features -- -D
  warnings`.
- CPU-only fast loop: add `--no-default-features` (the default feature enables ROCm).
  Many `tests/` targets need weights or a GPU and self-skip; a green CPU run does not
  cover them. Full ROCm behavior needs this box's hardware and a recorded run.
- Serve through the CLI: `cargo run -p grim-cli -- serve`.
- After touching `tick()`, `step_batch`, or admission, also run
  `cargo test -p grim-scheduler`.

# Verification

- Ran 2026-12-20 in this session (rustc 1.98.0, CPU):
  `cargo test -p grim-core -p grim-scheduler -p grim-engine --lib
  --no-default-features --no-fail-fast` - exit 0; grim-engine lib 164 passed,
  3 ignored; grim-scheduler 44 passed; grim-core 103 passed.
- `cargo test -p grim-engine --no-default-features --test audio_pipeline_tests --test
  diffusion_pipeline_tests`: audio 1 passed (~4 s), diffusion 1 passed (~32 s).
- CI (`.github/workflows/ci.yml`) runs the clippy command above for grim-engine but
  does not run its tests (they need GPU hardware). GPU work is verified locally on the
  ROCm box and must be recorded with its evidence.
- Not run here: the full `--features rocm` suite, tensor-parallel runs, and the
  weight/GPU-dependent integration tests.

# Child TLDR Index

src/engine/
    Purpose: `impl Engine` blocks split by concern (core, registry, requests, scheduler, speculative, scythe, telemetry, adapters)
    TLDR: src/engine/TLDR.md

src/pipelines/
    Purpose: End-to-end multimodal execution pipelines (audio, diffusion, MoE prefill)
    TLDR: src/pipelines/TLDR.md
