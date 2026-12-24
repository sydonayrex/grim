# Purpose

`grim-backend-rocm` is grim's primary GPU backend: the AMD ROCm/HIP implementation of the
`grim-tensor` backend trait family on `RocmDevice` (`BackendDevice`, `BackendStorage`,
`CoreTensorOps`, `AttentionOps`, `QuantOps`, `GraphCaptureOps`, `MemoryOps`,
`CollectiveOps`, `AutogradOps`, `ElementwiseOps`, `FusionOps`, `OptimizerOps`,
`RecurrentOps`, `SamplingOps`). It owns the HIP runtime adapter, rocBLAS/hipBLASLt
bindings, RCCL collectives, embedded HIP kernel sources JIT-compiled through hipRTC,
quantized GEMM/dequant dispatch, KV-cache attention, MoE routing/dispatch, graph
capture, autotuning, and device memory management. The CPU backend is the reference
oracle; this crate is where the real hardware execution lives. `device/aql/` also holds
a default-off native KFD/AQL submission prototype beside the HIP path.

# Ownership

- Maintained by the grim development team.
- Repository: `sydonayrex/grim`, default branch `main`; work lands via pull requests.
- ROCm toolchain and host specifics belong to whoever operates the ROCm box. GPU work
  is verified locally because there is no GPU CI runner.

# Skills

Resolve skills through the environment's skill registry; the installed set varies by
machine, so discover rather than assume.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- GPU kernel work
  - Source: `grim-kernel`, `rocm-hip`, `rocm-kernels`, `rocm-profiling-perf`, `benchmarking`
  - Trigger: HIP kernels, kernel dispatch, quantization formats, performance claims.
- Rust systems code
  - Source: `rust`, `rust-errors`, `rust-testing`, `rust-unsafe`
  - Trigger: any Rust change here; always for `unsafe` HIP FFI.
- Quantization formats
  - Source: `rocm-quantization-inference`
  - Trigger: adding or changing a quant family, dequant GEMM, or arch gate.
- Model-specific paths
  - Source: `grim-mtp` (MTP rows), `gdl-grave-linear-attention` (GDN/GLA)
  - Trigger: verify-window determinism, GDN/GLA launchers and their math.

# Local Contracts

Inherit every root contract (edition 2024, MSRV 1.86.0, warnings denied, backend gating,
plain-function HIP kernels, shared quant formats). This crate adds:

- **HIP symbols have one home.** `grim-hip-sys` is the only HIP FFI source;
  `src/device/handles.rs` adapts its typed bindings to grim's loose `c_void`/`i32`
  convention. Do not declare a HIP symbol anywhere else.
- **Context discipline.** Every context-bound HIP call is preceded by
  `DeviceGuard::set` / `raw_set_device`, or carries a `HIP_GUARD_EXEMPT:` comment
  explaining why it is context-free. `scripts/check-hip-guards.sh <base-sha>` enforces
  this on added lines.
- **Features.** `default = ["jit-hw-adaptive", "q2k", "q3k", "q4k", "q5k", "q6k"]`.
  The q2k..q6k gates must ship enabled: dispatch routes to their fused kernels
  unconditionally. `cubecl` (the second HIP JIT toolchain) is parity/test config only,
  reached through `parity-tests` - never enable it in a release build. `training` gates
  the Charon MoE backward path; `gpu-test-shims` exposes test-only launchers;
  `multi-gpu` adds RCCL.
- **Kernels are embedded HIP source, JIT-compiled.** Kernel sources are Rust string
  literals under `src/kernels/`, compiled at runtime with hipRTC and cached as
  `.hsaco` files on disk. No C/C++ is compiled at build time. Kernel sources are plain
  functions, never C++ templates.
- **HSACO cache.** Keyed by entry, GPU target, hardware fingerprint, and source hash.
  Directory precedence: `GRIM_HSACO_CACHE_DIR` -> `$XDG_CACHE_HOME/grim/hsaco_cache`
  -> `$HOME/.cache/grim/hsaco_cache` -> `<tmp>/grim_hsaco_cache`.
- **Native AQL submission is default-off.** `device/aql/` owns an AQL queue on
  `/dev/kfd` and publishes dispatch packets itself, without ROCr or HIP on the
  submission path. `GRIM_AQL_SUBMIT` enables it (set and not `0`/`false`/`off`,
  latched per process); any failure is counted, logged once, and the caller falls back
  to HIP explicitly - never silently. `aql_counters()` reports `(dispatches, fallbacks)`.
- **Env knobs are latched.** `device/util.rs::EnvKnob` reads each `GRIM_*` knob exactly
  once per process (`OnceLock`); dispatch paths share one declaration per knob through
  the `knobs` module, so changing a knob after the first dispatch has no effect. Tests
  override through `force_for_test`.
- **`GRIM_IQ_MMQ_PREFILL` is opt-out (2026-12-23).** Unset = AUTO: the measured
  static m-windows in `mmq_auto_preferred` (kernels/TLDR: mmq_rdna) decide per shape;
  `0`/`false`/`off` = kill switch; `1` = legacy spelling (the shape table still
  decides — `mcut_prefill_route.rs` asserts that). The MMQ source is appended to the
  aggregate TU unless the knob disables it. IQ4_NL is statically rejected by the auto
  table (conflicting measurements; see the arm comment in mmq_auto_preferred).
- **D2D-first seams.** Device-sampler entry points accept plain `RocmStorage` OR
  `RocmStorageView` via `storage_device_span` /
  `sample_logits_on_device_storage_at/_penalty_at` (strict `as_rocm` would
  CPU-fallback on views). The capture-safe single-pass argmax is
  `gpu_argmax_single_block_into_dev` (`grim_argmax_f32_u32_single_block`, appended at
  TU END). `copy_ledger_snapshot` is re-exported for the host-copy report.
  `src/kernels/TLDR.md` carries the 2026-12-23 audit results (archives to
  `old/kernels/rocm/`, needs-determination list).
- **Route counters are lock-free.** The per-entry launch table is one open-addressed
  slot array of leaked names plus atomic counts, not a mutex; `GRIM_ROUTE_COUNTERS`
  (default on) gates counting, and `rocm_kernel_route_counter` / `reset_kernel_route_counters`
  are the read/reset surface.
- **Allocator state is one lock.** `RocmCachingAllocator` keeps the free-list, cached
  bytes, live set and slab bookkeeping under a single `Mutex<PoolState>` so "a block is
  in exactly one of pool/live/slab" is checked against one snapshot, not four to five
  sequential locks.
- **Autotuner is read-mostly.** `RocmDevice::autotuner` is an `RwLock<Autotuner>`: a
  cache hit takes the read lock; the write lock is for tuning and persistence.
- **Copy ledger and pinned staging.** `memory/storage.rs::CopyLedger` counts host
  copies per step by kind - H2D, D2H, blocking D2H (a host round-trip) - as
  process-global atomics behind `GRIM_COPY_LEDGER` (default on; `0`/`false`/`off`
  disables). Every storage host copy stages through pinned memory: D2H through a
  reusable thread-local pinned stage (context-bound, chunked at 8 MiB, published only
  after the stream drains), H2D through the pinned H2D ring (64 KiB chunks) with no
  pageable fallback - the copy engine must never touch pageable host memory.
- **QSA select and grouped GEMV kernels.** `kernels/qsa_select.rs`
  (`grim_qsa_topk_select`) does exact device-side QSA top-k selection - score
  descending, ties by lower cell id, `-inf` never selected - one block per query row at
  256 threads, writing selected ids ascending into the mask buffer. `kernels/moe_grouped_run.rs`
  (`grim_fp32_gemv_grouped`) runs the per-layer small fp32 projections as one launch
  and is bitwise equal to N individual GEMV launches (same serial `k` accumulation
  order), one block per `(task, column tile)`.
- **GPU tests never run by accident.** Integration tests under `tests/` are `#[ignore]`d
  and env-gated (`GRIM_GPU_TEST=1`; legacy aliases `GRIM_RUN_GPU_TESTS`,
  `GRIM_RUN_GPU_TEST`); in-crate device tests in `src/lib_internal_tests/` are
  env-gated early returns rather than `#[ignore]`d (see that subtree's TLDR). Tests that
  drive the whole device take `gpu_test_lock()`. `GRIM_REQUIRE_GPU=1` turns a missing GPU
  into a failure instead of a silent skip.
- **Formats are shared.** Quant formats and codecs come from `grim-quant` /
  `grim-format`; this crate dispatches on them and must not fork their constants.
- **No panics on missing hardware.** Probes report unavailable devices; optional
  libraries (MIOpen/SMI) load through `libloading` and fail cleanly.
- **One public surface.** `lib.rs` is the cross-crate API; submodules are `pub` so
  tests can reach them. Do not add a second public path for one op.

# Work Guidance

- Build: `cargo build -p grim-backend-rocm`; full CLI: `cargo build -p grim-cli`
  (ROCm is the default feature). Lean check:
  `cargo check -p grim-backend-rocm --no-default-features`; per family:
  `cargo check -p grim-backend-rocm --features q4k,q5k,fp8`.
- CPU-tier tests: `cargo test -p grim-backend-rocm`; one module:
  `cargo test -p grim-backend-rocm --lib <name>`.
- GPU tier: `GRIM_RUN_GPU_TESTS=1 GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm
  --no-fail-fast -- --ignored` on a ROCm GPU; add `GRIM_REQUIRE_GPU=1` to fail loud.
  Conventions live in `tests/README.md`.
- Debugging: `GRIM_JIT_DUMP=<dir>` writes the exact hipRTC source per entry;
  `GRIM_ALLOC_TRACE=1` logs allocation/launch traces; `GRIM_KERNEL_TIMES=1` collects
  per-kernel timings; `GRIM_TRACE_ARM=1` records MoE arm dispatches. Delete the HSACO
  cache to force recompilation.
- Adding an op: kernel source under `src/kernels/`, launcher under the matching
  `src/device/{attention,compute,quant,routing}` module, record its route, re-export
  from `lib.rs` only if cross-crate, and add a CPU-oracle parity test.
- Commit style: Conventional Commits; one PR per issue with the agent attribution line.

# Verification

- CPU tier: `cargo test -p grim-backend-rocm` (the no-GPU tier described in
  `tests/README.md`).
- GPU tier: `GRIM_RUN_GPU_TESTS=1 GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm
  --no-fail-fast -- --ignored`; `GRIM_REQUIRE_GPU=1` makes a missing device fail.
  There is no GPU CI runner - run it on the ROCm box and record the evidence.
- HIP guard gate: `scripts/check-hip-guards.sh <base-sha>`.
- Format/lint: `cargo fmt --all -- --check`; clippy with `-D warnings`.
- Current pass/fail counts are not asserted here (unknown in this environment). Run
  the commands above and report their output when claiming a change is verified.
  Known waivers are listed in `tests/README.md`.

# Child TLDR Index

src/device/
    Purpose: `RocmDevice` and its per-area trait impls - HIP/rocBLAS plumbing, attention, compute, quant, routing, capture, autotune
    TLDR: src/device/TLDR.md
src/kernels/
    Purpose: Embedded HIP kernel sources per kernel family, plus the HSACO JIT cache and aggregate-source assembly
    TLDR: src/kernels/TLDR.md
src/lib_internal_tests/
    Purpose: In-crate unit test suite, split by concern
    TLDR: src/lib_internal_tests/TLDR.md
src/memory/
    Purpose: Device memory management - allocator, pools, pinned/hugepage buffers, VMM slabs, budgets and ledgers
    TLDR: src/memory/TLDR.md
