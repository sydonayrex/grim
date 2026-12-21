# Purpose

`src/bin/` holds the extra binary targets of `grim-cli` that Cargo auto-discovers (they
are not declared in `Cargo.toml`, unlike the main `grim-cli` bin). They are developer
benchmark and diagnostic harnesses, not subcommands of `grim`:

- `bench_chunked_prefill.rs` - chunked-prefill timing harness.
- `corpus_cache.rs` - builds `<corpus>.tokens.u32` with the same `load_corpus_tokens`
  path the trainers use.
- `corpus_prep.rs` - turns a directory of plain-text dumps into the training corpus
  format (`\n@@DOC <id>\n` separators, Gutenberg header/footer stripping, size and
  language filters).
- `decode_speed_bench.rs` - eager vs graph vs graph+GPU-sampler decode ms/token on a
  tiny in-memory LFM2.
- `diagnose_chunked_state.rs` - KL/metric diagnostics for chunked-prefill state.
- `grave_decode_bench.rs` - GRAVE decode tok/s for an LFM2 GGUF plus a `.grave.json`
  sidecar.
- `test_deterministic_forward.rs` - determinism sweep over forward passes.
- `tok_bench.rs` - tokenizer encode timing on the eval corpus.
- `verify_chunked_parity.rs` - chunked vs full-prefill parity check.

# Ownership

Same as the root: grim development team (Multica squad `Dev Team`; `Senior Dev` reviewer /
Git maintainer) in `sydonayrex/grim`. No narrower owner is declared for this subtree.

# Skills

Inherit the parent chain (`../TLDR.md`); the baseline is always kept.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Measurement harnesses
  - Source: `benchmarking`
  - Trigger: changing what a benchmark measures or reporting its numbers.
- Rust source changes
  - Source: `ponytail`, `rust-testing`
  - Trigger: any code change.

# Local Contracts

- **Separate executables.** Each file is its own bin target (e.g. `tok_bench`); they are
  built by `cargo build -p grim-cli --bins` and are not part of the `grim` CLI surface
  documented in `docs/cli.md`.
- **ROCm by default.** They inherit the crate's `default = ["rocm"]` feature set; several
  construct `RocmDevice::shared(0)` or load GGUF models through `grim-engine`, so they
  need a working ROCm GPU and model files to run.
- **Usage errors exit 2.** Harnesses that take positional arguments print a `usage:`
  line and exit `2` on a wrong arity; runtime failures exit `1` (e.g. `corpus_cache`).
- **Benchmark honesty.** Output is throughput/timing data, not a pass/fail gate; follow
  the root rule that numbers are measured in-session and never compared across sessions.
- **No stable CLI contract.** Arguments and output formats may change with the
  experiment they serve; treat them as internal tooling.

# Work Guidance

- Build all binaries: `cargo build -p grim-cli --bins` (or
  `cargo build --release -p grim-cli --bin tok_bench`).
- Run one: `cargo run -p grim-cli --bin tok_bench -- <model.gguf> <corpus.txt>`.
- Keep new helpers in this directory only if they are small, standalone harnesses; a
  shipped command belongs in `src/main.rs` instead.
- Warnings are errors via `[workspace.lints]`.

# Verification

- Build gate: `cargo build -p grim-cli --bins`.
- There are no dedicated integration tests for these helper binaries; the crate's tests
  (`cargo test -p grim-cli --no-fail-fast`) cover the library code they call.
- Evidence status: no build or run was performed while writing this TLDR; do not claim
  them working without a recorded run.

# Child TLDR Index

No child TLDRs.
