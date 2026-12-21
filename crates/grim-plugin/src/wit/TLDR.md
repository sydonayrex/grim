# Purpose

`src/wit/` holds the canonical WebAssembly Interface Types definitions for grim's WASM
plugins. They are the contract both sides implement: `wasm_loader.rs` calls into plugin
exports according to these interfaces, and plugin authors compile their WASM components
against them. The three files are embedded into the loader at build time via
`include_str!` as `WIT_SAMPLER_INTERFACE`, `WIT_TOKENIZER_INTERFACE`, and
`WIT_PROCESSOR_INTERFACE`, so editing a `.wit` file changes the shipped interface text.

# Ownership

- Same as the crate (`../../TLDR.md`): grim development team (Multica squad `Dev Team`;
  `Senior Dev` reviewer / Git maintainer) in `sydonayrex/grim`.
- No narrower owner is declared for this subtree.

# Skills

Inherit the crate chain (`../../TLDR.md`); this subtree narrows it:

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- WASM interface contracts
  - Source: `api-design`
  - Trigger: changing an interface function, type, or world export.

# Local Contracts

- **Package.** All three files declare `package grim:plugin@0.1.0;`. Keep the package
  name and version consistent across files.
- **`sampler.wit`.** Interface `sampler`: `get-name() -> string`;
  `sample(logits-ptr: i32, logits-len: i32, history-ptr: i32, history-len: i32) ->
  result<i32, string>` (pointers address WASM memory regions); `memory-usage() -> i32`;
  `init(config: string) -> result<_, string>`; `drop()`. World `grim-sampler` exports
  `sampler` and imports `host { log(level: string, msg: string), now() -> f64 }`.
- **`tokenizer.wit`.** Interface `tokenizer`: `get-name() -> string`;
  `encode(text: string) -> result<list<u32>, string>`; `decode(tokens: list<u32>) ->
  result<string, string>`; `vocab-size() -> u32`; `memory-usage() -> u32`. World
  `grim-tokenizer` exports `tokenizer` only.
- **`processor.wit`.** Interface `processor`: `get-name() -> string`;
  `preprocess(input: string, context-json: string) -> result<string, string>`;
  `postprocess(output: string, context-json: string) -> result<string, string>`;
  `memory-usage() -> u32`. World `grim-processor` exports `processor` only.
- **Error convention.** Fallible calls return `result<..., string>`; the string is the
  error surfaced to the host.
- **Inherited workspace rules.** Edition 2024, MSRV 1.86.0, and `[workspace.lints]`
  deny warnings.

# Work Guidance

- Change an interface: edit the `.wit` file, update the matching Rust trait
  (`TokenizerPlugin`, `ProcessorPlugin`, or the `Sampler` wrapper) and loader bindings in
  `../wasm_loader.rs`, then run `cargo test -p grim-plugin --no-fail-fast`.
- Test WASM fixtures are built from WAT (`wat` dev-dependency) in the plugin tests.

# Verification

- `cargo build -p grim-plugin` and `cargo test -p grim-plugin --no-fail-fast` - no
  result is recorded in this document; run them and report actual output.
- `cargo fmt --all -- --check` and clippy with `-D warnings` (root TLDR).

# Child TLDR Index

No child TLDRs.
