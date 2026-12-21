# Purpose

`docs/` is grim's cross-crate documentation: user guides, reference manuals, howtos,
benchmark records, design notes, and dated research/session notes. Crate-specific prose
lives in each crate's `README.md` and binding per-crate contracts in its `TLDR.md`;
`docs/` covers what spans crates or serves users and operators. `index.md` is the hub.

# Ownership

Same as the root: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`. No narrower owner.

# Skills

Inherit the root chain (`../TLDR.md`). Baseline always: `verification-before-completion`,
`honesty`, `requirements-clarity`. Add for documentation work:

- `technical-writer`
  - Source: workspace skill registry
  - Trigger: writing or restructuring documentation prose.

# Local Contracts

- **Durable references are contracts; dated notes are records.** Top-level files by group:
  - Hub: `index.md` - links every durable document; update it when adding one.
  - Engine: `architecture.md`, `data-model.md`, `integrations.md`, `observability.md`,
    `glossary.md`.
  - Operator: `cli.md` (generated from clap derive in `crates/grim-cli/src/main.rs`),
    `configuration.md` (core `grim.toml`/`GRIM_*` knobs and precedence),
    `environment-variables.md` (full `GRIM_*` inventory, 124 vars at 2026-09-24),
    `debug-vars.md` (same reference, 131 vars at 2026-10-17), `troubleshooting.md`,
    `release.md`.
  - Getting started: `onboarding.md`.
  - Benchmark evidence: `benchmarks.md` - its T7.2 evidence standard is binding; the
    reports below it predate the standard and are historical, not audit evidence.
- **Dated notes are not contracts.** Files with an ISO date in the name
  (`*_YYYY-MM-DD.md` here, `YYYY-MM-DD-*.md` in `benchmarks/`, plans in `superpowers/`)
  plus undated working notes (`mtp_*.md`, `d_m2_rowwise_ablation.md`, `graph_token_gate.md`,
  `ollama_baseline.md`, reviews) record measurements, reviews, MTP work, and format
  design. Consult them; never cite a pre-standard number as evidence, and never rewrite a
  record's numbers - supersede it.
- **Knob docs follow the root rule.** Runtime knobs go in `configuration.md` /
  `environment-variables.md`, debug-only knobs in `debug-vars.md`; documented variables
  must be read somewhere under `crates/`.
- **Crate contracts stay in `crates/`.** Link a crate TLDR, do not duplicate it.

# Work Guidance

- Read `index.md` first, then the relevant reference; for engine work pair
  `architecture.md` with the owning crate TLDR.
- New durable doc: top-level `<topic>.md`, linked from `index.md` (and the root
  `README.md` when user-facing).
- New howto: `howto/<task>.md` in Goal / Prerequisites / Steps style.
- New benchmark record: copy `benchmarks/TEMPLATE.md` to
  `benchmarks/<YYYY-MM-DD>-<slug>.md`, fill every provenance field; a record with `<...>`
  placeholders is a draft and must not be cited.
- New design or session note: dated file at top level, or `design/` for a durable design.

# Verification

- TLDR self-check (`../TLDR.md`): every Child TLDR Index entry resolves to an existing
  `TLDR.md`; every relative link added to `index.md` resolves to an existing file
  (checked by hand - no markdown link checker runs in CI; `.github/workflows` has only
  `ci.yml` and `hip-guard.yml`).
- Benchmark claims: checked against the `benchmarks.md` evidence standard (card, model
  file, context, baseline commit, working set, correctness gate).
- `GRIM_*` variables: grep the read site under `crates/` before documenting.
- `cli.md` claims: checked against the clap derive attributes in
  `crates/grim-cli/src/main.rs`.

# Child TLDR Index

assets/
    Purpose: Vendored PNG screenshots used by the root README
    TLDR: assets/TLDR.md
bench/
    Purpose: Kernel-arm benchmark ledger with its measurement protocol
    TLDR: bench/TLDR.md
benchmarks/
    Purpose: Dated benchmark records (reports plus raw JSON/JSONL/TXT) and the record template
    TLDR: benchmarks/TLDR.md
design/
    Purpose: Durable cross-crate design notes
    TLDR: design/TLDR.md
eval/
    Purpose: Committed evaluation fixtures (wikitext2 sample corpus)
    TLDR: eval/TLDR.md
howto/
    Purpose: Task-oriented user procedures (install, models, inference, adapters, deploy)
    TLDR: howto/TLDR.md
metal-parity/
    Purpose: Metal-to-CUDA kernel parity matrix and per-subsystem gap tickets
    TLDR: metal-parity/TLDR.md
onboarding/
    Purpose: Contributor guidance beyond the quick start (maintainer local CI)
    TLDR: onboarding/TLDR.md
recipes/
    Purpose: Declarative training recipe YAML loaded by `grim-cli train --recipe`
    TLDR: recipes/TLDR.md
superpowers/
    Purpose: Agentic implementation plans under superpowers/plans/
    TLDR: superpowers/TLDR.md
