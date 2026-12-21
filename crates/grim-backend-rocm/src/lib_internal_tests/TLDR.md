# Purpose

`src/lib_internal_tests/` holds the crate-internal unit tests for the public surface that
`lib.rs` defines and re-exports. It was split out of one monolithic test module by concern
(attention precision, builtin-name oracle, CityCrow dispatch, device lifecycle,
elementwise/norm ops, fault probe, FP8 GEMV hoist, GEMM/matmul, IQ1 kernel bench, graph
capture, layouts, memory cache, native epilogues, precision A/B, quant kernel compilation,
route counters, W4A4 arch gates, WhiteRaven launcher and purity). It is declared in
`lib.rs` as `#[cfg(test)] mod lib_internal_tests;` and never compiled into the library.

# Ownership

- Default for this subtree: grim development team (Multica squad `Dev Team`; `Senior Dev`
  reviewer and Git maintainer) in `sydonayrex/grim`. No narrower owner is declared here.

# Skills

Inherit the root chain; resolve names through the environment registry.

- Baseline (always): `verification-before-completion`, `honesty`, `requirements-clarity`.
- Test authoring: `rust-testing`, `unit-testing`, `test-patterns`
  - Trigger: adding, changing, or debugging a test in this tree.
- ROCm/HIP test bodies: `rocm-hip`
  - Trigger: tests that allocate on a device, capture graphs, or assert kernel output.
- Rust systems code: `rust`, `rust-errors`
  - Trigger: helper changes in `common.rs` or error assertions.

# Local Contracts

- **Test-only tree.** The parent module is `#[cfg(test)]` in `lib.rs`; nothing here ships.
  Do not add non-test code. A few concern modules (`graph_capture_tests`,
  `route_counter_tests`, `white_raven_launcher_tests`) are registered in `mod.rs` without
  their own `#[cfg(test)]`, but they are still test-only because the parent is gated.
- **One concern per file.** Each module is `<concern>_tests.rs` and must be registered in
  `mod.rs` (normally with `#[cfg(test)] mod <concern>_tests;`). Keep the split-by-concern
  structure instead of growing one file.
- **Two-layer GPU gate for device bodies.** Device tests check
  `gpu_test_enabled()` (`GRIM_GPU_TEST=1`, aliases `GRIM_RUN_GPU_TESTS`,
  `GRIM_RUN_GPU_TEST`) and early-return when it is unset; unlike the integration tests
  under `tests/`, they are not `#[ignore]`d. When the tier is explicitly requested,
  `GRIM_REQUIRE_GPU=1` turns device acquisition into a panic so a missing GPU cannot pass
  vacuously.
- **Serialize whole-device tests.** Any test that captures/replays HIP graphs or otherwise
  drives the device takes `gpu_test_lock()` (prefer `take_gpu_test_lock_logged()`);
  concurrent graph capture on one GPU segfaults.
- **CPU-pure tests must stay GPU-free.** Layout, arch-gate decision, route-counter, and
  similar pure tests must run under the default `cargo test` with no device.
- **`common.rs` is shared support.** It exposes `approx_eq` and `run_matmul_on_dev`
  (upload two F32 tensors, `RocmDevice::matmul`, read back) and intentionally carries
  `#![allow(dead_code)]`.
- **Scope boundary.** This tree tests `lib.rs` internals only. Integration tests belong in
  `tests/`; cross-backend conformance belongs in `grim-backend-tests`.
- **Never weaken a test to make it pass.** A known waiver is documented where it lives
  (the crate's `tests/README.md` lists the current ones), not silently disabled.

# Work Guidance

- Run the whole internal test tree: `cargo test -p grim-backend-rocm --lib`.
- Run one concern: `cargo test -p grim-backend-rocm --lib memory_cache_tests`.
- Full local run without stopping at the first failure: add `--no-fail-fast`.
- GPU tier (local ROCm box), with fail-loud device acquisition:
  `GRIM_GPU_TEST=1 GRIM_REQUIRE_GPU=1 cargo test -p grim-backend-rocm --lib --
  --nocapture`.
- Watch for stalls with `--nocapture`: long device tests print heartbeat/progress lines.
- Add a test: create `src/lib_internal_tests/<concern>_tests.rs`, register it in `mod.rs`,
  and use `common::run_matmul_on_dev` / `common::approx_eq` for device numerics.
- Local coverage (not a CI gate): `crates/grim-backend-rocm/scripts/coverage-rocm.sh`.
- Commit style: Conventional Commits; one PR per issue.

# Verification

- `cargo test -p grim-backend-rocm --lib`
- GPU tier: `GRIM_GPU_TEST=1 GRIM_REQUIRE_GPU=1 cargo test -p grim-backend-rocm --lib --
  --nocapture`
- `cargo fmt --all -- --check`
- `cargo build -p grim-backend-rocm` (the tests must keep compiling with the workspace's
  deny-warnings lints)
- Evidence status: not run for this TLDR pass (documentation-only change). No test result
  is claimed here; the crate's `tests/README.md` is the source of the GPU-gate contract.

# Child TLDR Index

No child TLDRs.
