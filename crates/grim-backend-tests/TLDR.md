# Purpose

`grim-backend-tests` is the cross-backend conformance crate: numerical parity tests
between accelerator backends (ROCm, CUDA, Vulkan, Metal) and the CPU reference, plus
known-answer tests (KAT) for quantized ops. It also hosts the shared parity-matrix
constants, the WS-4 divergence diagnostics (`logprob_diag`, `witness`), and an op-timing
benchmark. It is a test harness library, not a backend: `publish = false`, and every
hardware dependency is optional behind a feature.

# Ownership

Default: grim development team (Multica squad `Dev Team`; `Senior Dev` reviewer / Git
maintainer) in `sydonayrex/grim`. No narrower owner is declared.

# Skills

Inherit the root chain (`../../TLDR.md`); resolve names through the environment registry.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Test authoring
  - Source: `rust-testing`
  - Trigger: adding or changing parity/KAT tests or diagnostics.
- GPU parity work
  - Source: `rocm-hip`
  - Trigger: running or writing ROCm-gated parity tests.
- Benchmark claims
  - Source: `benchmarking`
  - Trigger: touching `benches/op_timing.rs` or quoting its numbers.

# Local Contracts

- **CPU-only by default.** `default = []`; `rocm`, `cuda`, `vulkan`, and `metal` each
  enable the matching optional backend dependency. Hardware tests are
  `#[cfg(feature = ...)]`-gated: they must still compile when the feature is off, and
  must never assume a device exists. The `cpu-only` marker feature is declared but not
  referenced by code.
- **The shared matrix is a contract.** `TEST_QUANT_FORMATS` is `Q8_0`, `Q4K`, `Q5K`,
  `Q6K`, `Iq4Nl`; `TEST_K_DIMS` is `256, 512, 1536, 2048, 4096`. Both are public and
  consumed by the test files; widening them widens every consumer - do it deliberately.
- **CPU is the oracle.** Parity asserts accelerator output against `grim-backend-cpu` /
  `grim_quant` reference math, with per-format tolerances (for example 0.05 for Q8_0 up
  to 0.25 for IQ4NL in the ROCm parity file). Changing a tolerance is a claim about
  numerical quality - justify it with evidence.
- **Capability matrix must match reality.** `backend_capability_matrix` probes a
  backend's declared `OpCapability` set: `Ok` or a non-`Unimplemented` error means the
  op is served, `Error::Unimplemented` means it is refused. Every `AttentionKind`,
  `RecurrentKind`, non-quant family, and all 30 `QuantFormat` values are probed; adding
  a capability without a probe fails to compile.
- **Divergence thresholds are the diagnostic contract.** A first greedy divergence with
  top-2 logprob margin `< 0.05` nats is a benign near-tie, `< 0.10` borderline, anything
  else a hard divergence.
- **Witness evidence has three classes.** `WitnessReport` joins Numerical
  (`DivergenceVerdict` + tokens compared), Compiler (backend, ISA/arch, flags), and
  Physical (`median_ratio`, 95% CI, samples) under one witness ID. The bootstrap is
  deterministic (seeded xorshift), so a CI can be reproduced from the seed.
- **Workspace defaults apply.** Edition 2024, MSRV 1.86.0, and `[workspace.lints]`
  (warnings denied) come from the root manifest.

# Work Guidance

- Run the CPU-only suite: `cargo test -p grim-backend-tests`.
- Run with a backend on its hardware: `cargo test -p grim-backend-tests --features
  rocm` (same for `cuda`, `vulkan`, `metal` where a device and toolchain exist).
- Op timing: `cargo bench -p grim-backend-tests --bench op_timing` (`harness = false`;
  it prints per-op ms/iter and GB/s lines meant for the docs benchmark tables).
- Add a parity test: use the CPU reference implementation, gate the device arm behind
  its feature, compare with a stated tolerance, and record the hardware in the test's
  evidence.
- `grim-cli` depends on this crate by path; keep the public constants and diagnostics
  API stable.

# Verification

- `cargo test -p grim-backend-tests`
- `cargo test -p grim-backend-tests --features rocm` (on a ROCm box; likewise for other
  backends)
- `cargo bench -p grim-backend-tests --bench op_timing --no-run` (compile check)
- Evidence status: not run for this TLDR pass; no test result is claimed here. GPU
  numbers must be recorded per the root "Numbers before claims" contract.

# Child TLDR Index

No child TLDRs.
