# Purpose

`docs/onboarding/` holds contributor guidance beyond the quick-start `../onboarding.md`.
It currently contains `maintainer-ci.md`: the full local verification suite a maintainer
runs before submitting changes - `cargo check --workspace --all-targets`,
`cargo test --workspace`, `cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets -- -D warnings`, and mutation testing on
`grim-autograd`, `grim-constrain`, and `grim-quant` via the root `mutants.toml`.

# Ownership

Same as `../TLDR.md`: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`.

# Skills

Inherit `../TLDR.md`. Baseline always: `verification-before-completion`, `honesty`,
`requirements-clarity`. Add:

- `technical-writer`
  - Source: workspace skill registry
  - Trigger: writing or revising onboarding guidance.

# Local Contracts

- **Full-workspace gates live here.** The root TLDR lists the common per-change commands;
  this directory documents the heavier pre-submit suite.
- **Commands must be real and current.** Every command must exist in the repo (root
  `mutants.toml`, the workspace manifest) and match `.github/workflows/ci.yml` where they
  overlap.
- Guidance is command-first and reproducible: no environment-specific paths beyond what
  the repository defines.

# Work Guidance

- Add a file per audience or step (`maintainer-ci.md`, and future contributor guides),
  and link it from `../index.md` or `../onboarding.md`.
- Update `maintainer-ci.md` when CI, lints, or mutation targets change.

# Verification

- Run the documented commands (or a cheap subset - fmt, a single crate's tests) before
  changing them.
- Cross-check with `.github/workflows/ci.yml` and the root `mutants.toml` target list.

# Child TLDR Index

No child TLDRs.
