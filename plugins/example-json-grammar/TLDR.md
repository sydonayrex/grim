# Purpose

`example-json-grammar` is the reference package for the WASM plugin path: a
`plugin.grim.toml` manifest declaring a grammar-constrained JSON sampler, plus
`grammar_json.wat`, the WebAssembly text source for the plugin. The manifest is the
`§6.3` example cited in `crates/grim-plugin`.

# Ownership

Same as the root: grim development team (`Dev Team`; `Senior Dev` reviewer / Git
maintainer) in `sydonayrex/grim`.

# Skills

Inherit the root chain (`../../TLDR.md`).

- Baseline (always) - Source: `verification-before-completion`, `honesty`,
  `requirements-clarity`; Trigger: every task.
- WASM sampler work - Source: `rust`, `rust-testing`; Trigger: changing the manifest,
  the WAT module, or the sampler interface.

# Local Contracts

- Manifest values: `name = "grammar-constrained-json"`, `abi_version = 1`,
  `kind = "wasm"`, `capabilities = ["sampler"]`, `entry = "grammar_json.wasm"`,
  `[plugin.limits]` `fuel = 10000000` and `max_memory_mb = 128`.
- `grammar_json.wasm` is not committed; build it from the WAT:
  `wat2wasm grammar_json.wat -o grammar_json.wasm`.
- The WAT is a placeholder module exporting
  `sampler(logits_ptr: i32, logits_len: i32) -> i32` that returns a fixed token
  (`i32.const 1`). It does not read logits or enforce JSON grammar.
- The canonical WASM sampler interface is `crates/grim-plugin/src/wit/sampler.wit`
  (`sample(logits-ptr, logits-len, history-ptr, history-len)`,
  `get-name`, `memory-usage`, `init`, `drop`); a real plugin must implement that
  contract, which this WAT does not.

# Work Guidance

- Build the artifact: `wat2wasm grammar_json.wat -o grammar_json.wasm` (requires
  wabt; not installed as part of this repository).
- Parse-check the manifest via `cargo test -p grim-plugin --no-fail-fast`.
- Treat the WAT as illustrative, not as a working constrained sampler.

# Verification

- `cargo test -p grim-plugin --no-fail-fast` covers manifest parsing, not the WAT. Not
  run while writing this TLDR.
- No `.wasm` is present in the checkout, so the plugin has not been loaded or executed
  here.

# Child TLDR Index

No child TLDRs.
