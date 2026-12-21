# Purpose

`docs/howto/` holds task-oriented user procedures, one file per end-to-end job:
`install-grim.md` (build from source, register the service), `download-model.md`
(Ollama registry, Hugging Face, direct URLs), `run-inference.md` (one-shot, interactive,
HTTP server), `convert-model.md` (GGUF/safetensors to `.grim`, optional calibration and
quantization search), `train-adapter.md` (LoRA/QLoRA SFT and serving the result),
`deploy.md` (bare-metal and container production deployment), and `tool-calling.md`
(OpenAI-compatible tool loop). Each is a procedure (Goal / Prerequisites / Steps), not a
reference.

# Ownership

Same as `../TLDR.md`: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`.

# Skills

Inherit `../TLDR.md`. Baseline always: `verification-before-completion`, `honesty`,
`requirements-clarity`. Add:

- `technical-writer`
  - Source: workspace skill registry
  - Trigger: writing or revising a howto.

# Local Contracts

- **Procedures, not specs.** A howto gives runnable commands, expected output, and
  failure recovery; reference material links to `../cli.md`, `../configuration.md`, etc.
  instead of duplicating them.
- **Commands must match the current CLI.** Flags and defaults come from
  `crates/grim-cli/src/main.rs` / `../cli.md`; a howto that no longer runs is a defect.
- **One task per file**, named `<task>.md` after the job (`download-model.md`, not
  `models.md`).

# Work Guidance

- Add `howto/<task>.md` for a new end-to-end job; link it from `../index.md` and the root
  `README.md` when user-facing.
- Update the affected howto in the same change that alters a flag, config default, or
  model workflow.
- Keep model-specific examples clearly labeled and generic instructions first.

# Verification

- Run each command block against a current build (`cargo build -p grim-cli`) before
  publishing.
- Cross-check flags and defaults with `../cli.md`; cross-check env vars with
  `../configuration.md`.

# Child TLDR Index

No child TLDRs.
