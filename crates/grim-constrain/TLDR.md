# Purpose

`grim-constrain` provides structured/grammar-constrained decoding for grim: a
`ConstrainedSampler` that wraps any `grim_core::sampler::Sampler`, masks logits with a
JSON pushdown automaton or a compiled JSON-Schema constraint, then delegates to the
inner sampler. `grim-server` uses it to enforce OpenAI-compatible `response_format`
(`json_object` and `json_schema`); agent tool calls and structured extraction rely on
the same path.

It does not compute logits (models/backends), implement base sampling strategies
(`grim-core::sampler`), or parse HTTP (`grim-server`).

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
  - Trigger: any change to the FSM, schema compiler, or sampler.
- Error-surface changes
  - Source: `rust-errors`
  - Trigger: changing the loud-failure contract or error types.

# Local Contracts

- **Sampler composition.** `ConstrainedSampler` holds `Arc<dyn Sampler>` plus the
  constraint, the `JsonState` FSM, a `TokenMaskCache`, accumulated output text, and an
  optional vocabulary (`with_vocab`). `sample` computes the mask, applies it (invalid
  logits become `f32::NEG_INFINITY`), delegates to the inner sampler, then feeds the
  sampled token's text back into the FSM. `name()` is `"constrained"`.
- **Loud failure (T4.3).** A missing vocabulary, a mask whose length does not cover the
  logits row, or a mask that admits no token are hard errors - never a silent
  unconstrained or partially constrained fallback. The one exception: when the FSM is
  `Done`, the mask is released because the document is complete (EOS/stop closes the
  stream) - a satisfied constraint, not an unsatisfiable one.
- **Vocab required for masking.** Without an attached vocabulary, sampling errors; the
  server attaches token strings from the loaded tokenizer. `feed_sampled_token_id`
  decodes through that vocabulary and warns when it is absent or the id is out of range.
- **JSON FSM.** `JsonState { stack: Vec<Bracket>, mode, escaped, is_key, hex_remaining }`
  is a pushdown automaton for valid JSON prefixes; `TokenMaskCache` memoizes token
  masks keyed on `JsonState`.
- **Schema subset.** `compile_json_schema` accepts an explicit keyword subset
  (`type`, `properties`, `required`, `enum`, `const`, `default`, `items`, `minItems`,
  `maxItems`, `pattern`, `additionalProperties`, `$ref`, `$defs`, `definitions`,
  `oneOf`, `anyOf`, `allOf`, `description`, `title`, `$schema`, `$id`). Unsupported
  keywords are rejected with `JsonSchemaCompilerError` (a 400 at the request layer),
  never ignored.
- **Jump-forward.** `lookahead_literal` returns forced literal continuations (e.g.
  `": "`, `rue`, schema-singleton keys) for the server's lookahead path.
- **Workspace rules.** Edition 2024, MSRV 1.86.0, `[workspace.lints]` deny warnings.

# Work Guidance

- Build: `cargo build -p grim-constrain`.
- Test: `cargo test -p grim-constrain --no-fail-fast`; integration coverage is
  `tests/constrain_format_integration.rs` and `tests/ui_protocol_schema_stress.rs`
  (nested `$defs`/`$ref`, discriminated `oneOf`, `allOf`, `minItems`/`maxItems`,
  `additionalProperties: false`, token-masking throughput).
- Lint/format before sending: `cargo fmt --all -- --check` and
  `cargo clippy -p grim-constrain -- -D warnings`.
- When adding schema keywords, update the subset list and add both accept and reject
  tests - silence is the failure mode this crate is built to avoid.

# Verification

Ran on this box 2026-12-20: `cargo test -p grim-constrain --offline --no-fail-fast` is
green - lib target 46 passed; 2 integration targets passed (5, 2); doc-tests 0;
0 failures. `cargo fmt` and clippy were not run for this document.

# Child TLDR Index

No child TLDRs.
