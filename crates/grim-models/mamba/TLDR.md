# Purpose

`grim-models-mamba` implements grim's state-space and linear-recurrent model family:
Mamba-1 selective SSM, Mamba-2 SSD, and RWKV time-mix/channel-mix layers. These models
carry a continuous recurrent state (`SsmState`) instead of a KV cache, and implement
`StatefulSequence`, `CausalLm`, and `Model` from `grim-core`.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim`, default branch `main`; work lands via pull requests.
- No narrower owner is declared in this subtree.

# Skills

Inherit the root chain (`../../../TLDR.md`); keep the baseline.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems work
  - Source: `rust`
  - Trigger: any Rust change in this crate.
- ML architecture work
  - Source: `rust-ml-llm-architecture`
  - Trigger: changing the selective scan, SSD, or RWKV recurrence.
- Tests
  - Source: `rust-testing`, `tdd`
  - Trigger: new behavior or a bug fix.
- GPU kernel work
  - Source: `rocm-kernels`
  - Trigger: the `rocm` feature path / selective-scan kernel dispatch.

# Local Contracts

- Dependencies: `grim-tensor`, `grim-nn`, `grim-core`, `grim-backend-cpu`,
  `grim-memory`, `thiserror`, and optional `grim-backend-rocm`. Feature
  `rocm = ["grim-backend-rocm"]`; `default = []`.
- Public types: `Mamba`/`MambaConfig`/`MambaState`, `Mamba2`/`Mamba2Block`/`Mamba2State`,
  `Rwkv`/`RwkvConfig`, and `configs` (`Rwkv6Config`, `Rwkv7Config`, `Mamba2Config`,
  `JambaConfig`, `NemotronHConfig`, `GraniteHybridConfig`).
- Recurrent state implements `grim_core::model::SsmState`: `clone_snapshot` /
  `restore_snapshot` exist for speculative-decode rollback, and each state carries its
  layout dimensions plus a `pos` cursor. Layouts: `MambaState` is
  `[batch, d_inner * d_state]`; `Mamba2State` is `[batch, n_heads * d_state]`.
- `b_param` (the SSM B matrix) must never be aliased to `a_log`; the step functions
  refuse to run when it is empty instead of substituting A.
- GPU dispatch is feature- and device-gated: `step_block` uses the ROCm selective-scan
  path only for `Device::Rocm(ordinal)` with `rocm` enabled, and falls back to the CPU
  path on any GPU failure. Without the feature the same device still runs the CPU path.
- Tensor-parallel loading is refused for the SSM path: `require_single_device` reports
  that the recurrence has no row-parallel all-reduce semantics. `Mamba2::load_tp`
  currently returns a randomly initialized model after that check.
- The CPU backend is the reference implementation; `random` constructors take an
  explicit `Device`.

# Work Guidance

- Build: `cargo build -p grim-models-mamba`.
- Test: `cargo test -p grim-models-mamba --no-fail-fast`.
- `cargo test -p grim-models-mamba --features rocm` selects `grim-backend-rocm` for the
  selective-scan path (not run in this session).
- Numerical unit tests compare the scans against f64 references:
  `mamba1_scan_two_steps_match_f64_reference`,
  `mamba2_ssd_two_steps_match_f64_reference`.
- `tests/golden_rng_consistency.rs` shells out to ripgrep: `SimpleRng` must exist only in
  `grim-core/src/rng.rs`, never duplicated under `crates/grim-models/`.

# Verification

- Ran 2026-12-20 with rustc/cargo 1.98.0: `cargo test -p grim-models-mamba --no-fail-fast`
  is green - 12 passed, 0 failed (9 lib, 1 `golden_device_param`, 2
  `golden_rng_consistency`).
- The `rocm` feature path was not built or run in this session; only the CPU path is
  evidenced here.

# Child TLDR Index

No child TLDRs.
