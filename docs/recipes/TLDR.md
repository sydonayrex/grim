# Purpose

`docs/recipes/` holds declarative training recipes - YAML files loaded with
`grim-cli train --recipe <file>`; explicit CLI flags override recipe values. It currently
contains `lora-lfm25.yaml` (`recipe_version: 1`): LoRA SFT on LFM2.5-350M-Q8_0 with the
`wikitext2-sample` dataset, rank 16 / alpha 32, AdamW with cosine warmup, writing
`adapter-lfm25.grim.train`.

# Ownership

Same as `../TLDR.md`: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`.

# Skills

Inherit `../TLDR.md`. Baseline always: `verification-before-completion`, `honesty`,
`requirements-clarity`. No extra skill applies to recipe files.

# Local Contracts

- **A recipe is an input file, not documentation.** Keys must match what the CLI's
  recipe parser understands (`crates/grim-cli/src/recipe.rs`); `recipe_version: 1`
  pins the schema.
- **Dataset ids resolve through the registry.** `dataset.registry_id` names an entry in
  `data/dataset_info.json` (for example `wikitext2-sample` ->
  `docs/eval/wikitext2.sample.txt`).
- **Recipes reference, they do not bundle.** Model files (`LFM2.5-350M-Q8_0.gguf`) and
  adapters are named, not stored here.
- Keep comments explaining non-obvious settings; the header states how to load the file.

# Work Guidance

- Add a recipe by copying an existing one and changing one dimension at a time; keep the
  load command comment at the top.
- Record the intended model and dataset in the header so the recipe is self-describing.
- Update the recipe when a parser key is renamed.

# Verification

- `cargo test -p grim-cli` (recipe parsing and dataset resolution tests).
- Dry-run the load path with `grim-cli train --recipe docs/recipes/<file>` against an
  available model before publishing.

# Child TLDR Index

No child TLDRs.
