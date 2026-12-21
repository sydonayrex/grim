# Purpose

`src/device/routing/` owns MoE routing and Charon kernel dispatch for `RocmDevice`.
`moe_dispatch.rs` holds the fused resident-MoE launchers (on-device top-k routing,
W8A8 int8/fp8, AWQ, MXFP4 variants) plus the Astrum route-prior/residency plumbing;
`charon_grouped_dispatch.rs` the token-sorted grouped Charon roundtrips and per-format
launchers; `charon_fused.rs` the fused and mega-dispatch launches; `charon_roundtrip.rs`
the fused/grouped backward roundtrips and step-time benchmarking helpers;
`moe_arm.rs` the MoE arm matrix and launch recorder. `mod.rs` re-exports them, keeps
the small EPLB / batch-reorder block, and implements the persistent Scythe worker
launch (including `grim_tensor::scythe::ScytheRingOps`).

# Ownership

Same as the crate: grim development team (`Dev Team`; `Senior Dev` reviewer / Git
maintainer) in `sydonayrex/grim`.

# Skills

Inherit the crate chain and narrow.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- MoE / Charon kernel work
  - Source: `grim-kernel`, `rocm-kernels`
  - Trigger: dispatch launchers, routing, persistent workers.
- Measurement
  - Source: `rocm-profiling-perf`, `benchmarking`
  - Trigger: arm selection, step-time or dispatch A/B claims.

# Local Contracts

- **The arm ring is production code.** With `GRIM_TRACE_ARM=1`, every MoE launcher
  records `(launcher, path, fmt, m, arm)` into a 256-entry ring.
  `moe_arm::check_last` turns RED when a launcher dispatches an arm other than the one
  its identity declares. When the var is unset the cost is one cached env check and a
  return - no allocation, no lock.
- **Stable path ids.** `MoePath` is `#[repr(u8)]` with `0..=3` (`Unspecified`,
  `Decode`, `Verify`, `Prefill`); unknown ids map to `Unspecified`. The id is what
  `MoeKernelKey.path` stores and serializes.
- **Arms are admitted before use.** `select` consults the frozen `ADMISSION_BOUNDS`
  table through `ArmGateEntry` and only honors a matrix arm that passes; entries can
  be demoted. `graph_key_suffix()` includes the arm mode in the graph cache key.
- **Persistent dispatch is one bounded wave.** `grim_scythe_persistent_dispatch`
  launches a single 128-thread block. The staged variant forces `resident = 0`
  because its prologue resets `tail`, which a parking wave depends on.
- **Roundtrips stay on device.** `CharonBackwardResult` holds gradient buffers as
  device-resident storages; call `to_cpu` when host data is needed.
- **Alignment is checked.** The dot4 grouped dispatch rejects a hidden size that is
  not a multiple of 32 instead of mis-computing.
- **Astrum switches are env-gated.** Route-prior and expert-residency behavior is
  controlled by `GRIM_ASTRUM_ROUTE_PRIOR` / `GRIM_ASTRUM_EXPERT_RESIDENT`.
- **EPLB and reorder are pure planning.** `eplb_balance_experts` is greedy LPT
  placement; `reorder_batch` partitions into `[Decode : Extend : Prefill]`.
- **GPU tests** are `#[ignore]`d and env-gated; roundtrip tests skip without a device.

# Work Guidance

- CPU-only routing tests:
  `cargo test -p grim-backend-rocm --lib routing` (roundtrip reachability, the
  dot4 alignment rejection, arm selection).
- GPU tier on a ROCm box:
  `GRIM_RUN_GPU_TESTS=1 GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --no-fail-fast -- --ignored`;
  Charon parity tests live in `tests/charon_*`.
- Debugging: `GRIM_TRACE_ARM=1` fills the arm ring (`moe_arm::dump()` prints it);
  `GRIM_RING_DIAG=1` logs persistent-wave launches;
  `GRIM_MOE_PREFILL_GEMM_TRACE=1` traces prefill GEMM dispatch;
  `GRIM_ASTRUM_ROUTE_PRIOR` / `GRIM_ASTRUM_EXPERT_RESIDENT` switch Astrum behavior.
- Adding a Charon variant: kernel source under `src/kernels/charon*`, launcher here,
  record the arm, add the matching wmma/charon sibling gate, and a parity test
  against the f32 roundtrip.

# Verification

- `cargo test -p grim-backend-rocm --lib routing` for the in-module tests.
- GPU dispatch requires the GPU tier above; no GPU CI runner exists, so record local
  output. Current pass/fail state is not asserted here (unknown in this environment).
- `cargo fmt --all -- --check` and clippy with `-D warnings`.

# Child TLDR Index

No child TLDRs.
