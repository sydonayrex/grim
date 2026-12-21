# Purpose

`grim-graph` provides the small, backend-agnostic pieces of grim's computation graph:
SSA value-fact propagation (`ValueFacts`) for compile-time kernel specialization, and
IR-emission helpers that deduplicate quantization and route normalization variants for
backend and model emitters.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim`, default branch `main`; work lands via pull requests.
- No narrower owner is declared in this subtree.

# Skills

Inherit the root chain (`../../TLDR.md`); keep the baseline.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems work
  - Source: `rust`
  - Trigger: any Rust change in this crate.
- Tests
  - Source: `rust-testing`, `tdd`
  - Trigger: new behavior or a bug fix; the fact-propagation tests are
    mutation-killing, so extend them with any new rule.

# Local Contracts

- Workspace member `crates/grim-graph`; deps are `grim-tensor` and `grim-core` by path.
  There is no README in this crate.
- Public surface (`lib.rs`): `norm::{NormSpec, emit_norm, NormKind, NormEmitter}`,
  `linear::{QuantFlags, emit_linear_dedup, LinearEmitter}`, plus `facts::ValueFacts` (the
  module is public) and `linear::linear_specialization_key`.
- `ValueFacts` carries `min`, `max`, `multiple_of`, `power_of_two`, `encoding`.
  Constructors: `constant(v)` and `assumed_range(min, max, multiple_of, power_of_two)`
  (swaps inverted bounds, floors `multiple_of` at 1).
- Fact propagation: `join_min` takes elementwise min of bounds, gcd of divisibility, and
  logical AND of `power_of_two`; `mul` saturating-multiplies bounds and divisibility and
  ANDs `power_of_two`. `is_known_multiple_of(divisor)` proves tail-check elimination.
- `specialization_key()` is deterministic: `r{min}..{max}m{multiple_of}p{0|1}e{encoding|none}`.
  It is a kernel-cache key, so changing the format invalidates caches.
- Norm contract: `emit_norm` classifies `eps` as `NormKind::Norm` only when
  `|eps - 1e-5| < f32::EPSILON`, otherwise `NormKind::Fallback`, then calls the emitter
  for both the launch and the IR recording. `NormSpec { weight, eps }` is the descriptor.
- Linear contract: `emit_linear_dedup` takes `QuantFlags` by value and returns the
  updated flags. `q81_ready` / `u4_ready` record that the quantize kernel already ran on
  the shared scratch buffer, so consecutive linears do not re-quantize; `record_ir`
  controls whether an IR node is emitted. Callers must use the returned flags, not the
  input copy.
- Consumers: `grim-backend-rocm` and `grim-models-transformer` depend on this crate.

# Work Guidance

- Build: `cargo build -p grim-graph`; test: `cargo test -p grim-graph --no-fail-fast`.
- The tests use mock emitters (`MockTensor`); changing an emitter trait means updating
  the mocks in `norm.rs` / `linear.rs` in the same file.
- When adding a fact, extend `specialization_key` deliberately - it is a cache key.

# Verification

- Ran 2026-12-20 with rustc/cargo 1.98.0: `cargo test -p grim-graph --no-fail-fast` is
  green - 4 passed, 0 failed (2 lib plus 2 in `tests/facts.rs`).

# Child TLDR Index

No child TLDRs.
