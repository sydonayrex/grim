# Purpose

`docs/bench/` holds kernel-level benchmark ledgers: per-arm measurements of individual
GPU kernels with their protocol recorded before the numbers. It currently contains
`ledger-iq4.md` - the IQ4_NL / IQ4_XS GEMV arms ledger on gfx1201 (2026-12-19) with
baseline and six one-variable arms, GB/s and GFLOP/s per arm, and the correctness gate.
Model- and end-to-end-level records live in `../benchmarks/`.

# Ownership

Same as `../TLDR.md`: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`.

# Skills

Inherit `../TLDR.md`. Baseline always: `verification-before-completion`, `honesty`,
`requirements-clarity`. Add:

- `benchmarking`
  - Source: workspace skill registry
  - Trigger: recording, comparing, or judging kernel performance numbers.

# Local Contracts

- **Protocol before numbers.** A ledger states card, idle/occupancy check, locking,
  harness, sample count, and correctness gate before its tables (as `ledger-iq4.md` does
  with `rocm-smi` checks, `flock /tmp/grim-gpu.lock`, paired interleaved in-process runs,
  and a bitwise output comparison).
- **Arm decisions use paired same-session ratios.** Absolute numbers swing with DVFS
  across processes (the ledger itself records ~2x swings), so never compare absolute
  throughput across sessions.
- **Records are immutable history.** Never rewrite a recorded arm's numbers; add a new
  arm or a new ledger file.

# Work Guidance

- Add an arm as one variable change with its correctness result and both paired and
  absolute numbers, then a short conclusion.
- Start a new ledger file (`<topic>.md`) when the kernel family, card, or harness changes.
- Cite the harness by its real test or entry name (`kernel_bw_compute_matrix`,
  `tests/iq4_arm_ab.rs`, production entries `linear_decode_into` / `quantized_matmul`).

# Verification

- Reproduce the baseline in-session before trusting any arm delta.
- Confirm the correctness gate (elementwise compare against the production arm) is
  recorded for every candidate arm.

# Child TLDR Index

No child TLDRs.
