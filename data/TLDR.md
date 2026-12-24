# Purpose

`data/` holds the dataset registry `dataset_info.json`, which maps a registry id to
a dataset file, its sha256, and a description. `grim-cli` recipes resolve their
`dataset.registry_id` through it (`resolve_dataset` in
`crates/grim-cli/src/recipe.rs`) before training.

# Ownership

Same as the root: grim development team (`Dev Team`; `Senior Dev` reviewer / Git
maintainer) in `sydonayrex/grim`.

# Skills

Inherit the root chain (`../TLDR.md`).

- Baseline (always) - Source: `verification-before-completion`, `honesty`,
  `requirements-clarity`; Trigger: every task.
- Dataset registry changes - Source: `ml-data-evaluation`; Trigger: adding or
  changing registry entries or the referenced eval corpora.

# Local Contracts

- Each top-level key is a registry id; each entry has `file` (absolute or
  workspace-relative), optional `sha256` (verified when present; a mismatch is an
  error), and optional `description`.
- The referenced file must exist, or `resolve_dataset` fails with a config error.
- Current entry: `wikitext2-sample` -> `docs/eval/wikitext2.sample.txt`, sha256
  `e440db59c2d4ad5992ab2e270d9aa460f62300bafb32f7b6d105218f6598fc8e`, described as a
  2 MiB Wikitext-2 raw text slice (test+validation+train prefix) fetched 2026-08-21.
- Adding an entry is only valid once the dataset file exists and the pinned hash is
  the true hash of that file.

# Work Guidance

- Reference an id from a recipe (`dataset.registry_id`), then resolve it through
  `grim-cli` (`grim train --recipe ...` path in `crates/grim-cli/src/main.rs`).
- Add a dataset: place the file in the repository (or an absolute path), compute
  `sha256sum <file>`, and add the id/entry to `dataset_info.json`.

# Verification

- Hash check (ran 2026-12-20): `sha256sum docs/eval/wikitext2.sample.txt` matches the
  manifest value.
- `cargo test -p grim-cli --lib resolve_dataset` covers the resolver (unknown id
  errors; the wikitext sample resolves). Not run while writing this TLDR.

# Child TLDR Index

data/mtp-prompts/
    Purpose: frozen 23-prompt greedy identity set for the MTP identity gate (see PROVENANCE.md)
data/mtp-prompts-kld/
    Purpose: frozen 128-prompt sampled-KLD set for the MTP quality gate (see PROVENANCE.md)
