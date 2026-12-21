# Purpose

`grim-compress` is grim's inference-free extractive prompt compressor. It segments a
prompt into sentences, scores them with four signals (TextRank graph centrality,
U-shaped position weighting, mean TF-IDF density, and novelty versus the document
centroid), and greedily selects sentences up to a token budget. It makes no model calls
and returns original sentences verbatim, so it can shrink long prompts without touching
a backend. `grim-server` consumes it.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim` on GitHub. Default branch `main`; all work lands via
  pull requests.

# Skills

Inherit the root chain (`../../TLDR.md`); never drop the baseline.

- Baseline
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems work
  - Source: `rust`, `rust-testing`
  - Trigger: any change to segmentation, scoring, or selection.
- Compression-quality claims
  - Source: `benchmarking`
  - Trigger: claiming better compression or quality.

# Local Contracts

- **Extractive only.** Output sentences come verbatim from the input and are
  reassembled in original order; no paraphrasing, no generated tokens.
- **Deterministic.** No RNG anywhere in the pipeline.
- **Composite score.** `s(i) = w0*TR + w1*pos + w2*TFIDF + w3*nov`, with
  `DEFAULT_WEIGHTS = [0.20, 0.40, 0.35, 0.05]` (documented to sum to 1.0). Each signal is
  max-normalized to [0, 1]; an all-equal signal normalizes to 0.5.
- **Selection.** `PRESERVE_FIRST = 3` leading and `PRESERVE_LAST = 2` trailing sentences
  are always kept, then highest-scoring sentences are added until the budget is reached.
- **Budget is approximate.** Token counts are heuristic: ~4 chars/token for Latin,
  ~1.5 chars/token for CJK (`is_cjk`). `DEFAULT_TOKEN_BUDGET = 512`.
- **Errors.** `compress` returns `CompressError::EmptyInput` for blank input and
  `CompressError::InvalidBudget` for budget 0; `compress_prompt` swallows errors and
  returns the input unchanged. A single sentence (or none) returns the input as-is.
- **Position weight.** `w(i) = 1 - d*sin(pi*i/(n-1))` with `POSITION_DEPTH = 0.5`:
  edges 1.0, middle 0.5.
- **Segmentation.** Rule-based multilingual split on Latin `.!?` (boundary needs
  following whitespace/end) and CJK full-width punctuation; sentences longer than 500
  chars are chopped.
- **Workspace rules.** Edition 2024, MSRV 1.86.0, `[workspace.lints]` deny warnings.

# Work Guidance

- Build: `cargo build -p grim-compress`.
- Test: `cargo test -p grim-compress`; unit tests live beside the code in `src/lib.rs`
  (verbatim preservation, budget, position monotonicity, normalization, CJK detection),
  `src/textrank.rs`, and `src/tfidf.rs`.
- Lint/format before sending: `cargo fmt --all -- --check` and
  `cargo clippy -p grim-compress -- -D warnings`.
- Keep `compress_prompt` infallible for callers; new failure modes belong on
  `PromptCompressor::compress`.

# Verification

Ran on this box 2026-12-20: `cargo test -p grim-compress --offline` is green - 23 tests
passed, 0 failed; doc-tests 0. `cargo fmt` and clippy were not run for this document.

# Child TLDR Index

No child TLDRs.
