# Purpose

`docs/eval/` holds committed evaluation fixtures. It currently contains
`wikitext2.sample.txt` - a 2 MiB Wikitext-2 raw text slice (test+validation+train
prefix, fetched 2026-08-21) registered as dataset id `wikitext2-sample` in
`data/dataset_info.json`. It backs the `ppl` (windowed perplexity) eval task in
`crates/grim-cli/src/eval.rs`, tokenizer benchmarking (`tok_bench`), corpus preparation,
training recipes (`dataset.registry_id: wikitext2-sample`), and KV retrieval tests.

# Ownership

Same as `../TLDR.md`: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`.

# Skills

Inherit `../TLDR.md`. Baseline always: `verification-before-completion`, `honesty`,
`requirements-clarity`. No extra skill applies to fixture data.

# Local Contracts

- **Content is pinned.** `data/dataset_info.json` records the file path and sha256
  (`e440db59...`); changing the fixture requires updating that manifest entry in the same
  change.
- **Readers depend on the path.** Crates reference `docs/eval/wikitext2.sample.txt`
  literally; do not move or rename it without updating every reader.
- Fixtures are small committed samples, not full corpora - keep additions small enough
  to commit.

# Work Guidance

- Add a fixture only together with its `data/dataset_info.json` entry and the code that
  reads it.
- Prefer plain text with stable provenance (source, fetch date, slice description) in the
  manifest description.

# Verification

- `sha256sum docs/eval/wikitext2.sample.txt` matches the manifest.
- `cargo test -p grim-cli` covers dataset-id resolution
  (`resolve_dataset_wikitext_sample_resolves`) and the KV retrieval test reads the
  corpus.

# Child TLDR Index

No child TLDRs.
