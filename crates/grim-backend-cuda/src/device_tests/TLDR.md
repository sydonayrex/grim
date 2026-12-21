# Purpose

`src/device_tests/` holds the crate's CUDA unit tests. `lib.rs` declares it as
`#[cfg(test)] mod device_tests;`, so it compiles only for test targets. It is split one
module per concern so a failure is isolated to an area: attention, audit regressions,
autograd, collectives, device basics, MoE dispatch, quantized matmul, recurrent ops, RoPE,
and sampling. Shared helpers live in `common.rs`.

# Ownership

Default for this subtree: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviews and maintains Git) in `sydonayrex/grim`. No narrower owner is stated.

# Skills

Inherit the crate chain (`../../TLDR.md`).

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Test authoring
  - Source: `rust-testing`
  - Trigger: adding or changing a test.
- Kernel parity
  - Source: `cuda-kernels`, `grim-kernel`
  - Trigger: when a test pins kernel math or quantization behavior.

# Local Contracts

- **Hardware-optional.** Tests that need a GPU call `dequant_test_device()`, which sets
  `GRIM_CUDA_ORDINAL_OVERRIDE=0` and probes. When no device exists the test returns early,
  so absence is a skip, not a pass.
- **Ignore markers.** `#[ignore]` is reserved for timing probes and tests that need at
  least two CUDA devices; run them explicitly with `--ignored`.
- **Parity, not smoke.** GPU results are compared against host reference math with
  explicit tolerances - for example `assert_dequant_close` requires max error below
  `1e-4`.
- **Helpers stay shared.** `common.rs` provides device selection, packed-byte upload,
  storage downcast, tolerance assertions, and the MXFP4 single-buffer builder; do not
  duplicate them per module.
- **Module set.** `attention_parity_tests`, `audit_regression_tests`,
  `autograd_parity_tests`, `collective_tests`, `device_basics_tests`,
  `moe_dispatch_tests`, `quantized_matmul_tests`, `recurrent_parity_tests`,
  `rope_kernel_tests`, `sampling_parity_tests`.

# Work Guidance

- Run the unit tests: `cargo test -p grim-backend-cuda --lib --no-fail-fast`.
- Run ignored probes: `cargo test -p grim-backend-cuda --lib -- --ignored`.
- Narrow by name: `cargo test -p grim-backend-cuda --lib -- <substring>`.
- New kernel coverage: add the test to the matching module and reuse `common.rs` helpers.
- Tests in this directory mutate `GRIM_CUDA_ORDINAL_OVERRIDE`; do not rely on that env var
  across tests.

# Verification

- Commands: `cargo test -p grim-backend-cuda --lib --no-fail-fast`,
  `cargo test -p grim-backend-cuda --lib -- --ignored`.
- Evidence status: not run for this TLDR; no pass is claimed. On a host without a CUDA
  device most tests skip and the run proves only that the test code compiles.

# Child TLDR Index

No child TLDRs.
