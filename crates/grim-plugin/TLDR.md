# Purpose

`grim-plugin` is grim's third-party extension system. It parses `plugin.grim.toml`
manifests, models capability flags and deny-by-default grants, keeps a registry of loaded
samplers/tokenizers/processors, and provides two loading strategies: sandboxed WASM
components (`wasmtime`) and in-process dynamic libraries (`libloading`). It also holds
the architecture-compatibility spec parser for HuggingFace `config.json`. It handles
loading, ABI validation, and invocation only; plugin-specific model or sampler logic
lives in the plugins.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim`. Default branch `main`; all work lands via pull requests.
- No narrower owner is declared for this crate.

# Skills

Inherit the root chain (`../../TLDR.md`); this crate narrows it:

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems code
  - Source: `rust`, `rust-testing`
  - Trigger: any change in this crate.
- Unsafe FFI
  - Source: `rust-unsafe`
  - Trigger: the dylib vtable, `libloading` symbols, or raw-pointer calls.

# Local Contracts

- **ABI.** `ENGINE_ABI_VERSION` is `1`. `validate_abi` requires an exact match between
  manifest and engine, and the dylib load path enforces it before the library is
  touched. `GrimPluginVTable` is `#[repr(C)]` with an `abi_version` field; Rust trait
  objects are not used across the FFI boundary.
- **Capabilities.** `PluginCapabilities` is a `#[repr(transparent)]` `u32` bitflag:
  `MODEL_ARCHITECTURE` (1<<0), `BACKEND` (1<<1), `SAMPLER` (1<<2), `TOKENIZER` (1<<3),
  `PRE_POST_PROCESSOR` (1<<4). Manifest `capabilities` tags are `model`, `backend`,
  `sampler`, `tokenizer`, `pre_post`; unknown tags are load errors.
- **Grants are deny-by-default.** `PluginGrants` starts with everything off. A
  filesystem grant requires `[scopes].allowed_dirs`; the legacy `[plugin.grants]` form
  and the top-level `[grants]`/`[scopes]` form are additive. Hot reload is only honored
  for WASM plugins - dylibs force it off because they cannot be sandboxed.
- **Limits.** `PluginLimits` defaults to 50,000 fuel per invocation and 64 MB memory;
  `PluginLimits::default()` applies when the manifest omits `[plugin.limits]`.
- **Registry invariants.** `register_manifest` rejects duplicate plugin names and
  duplicate `(stage, priority)` pairs after defaulting a missing stage to `"default"` and
  a missing priority to `0`; the processor chain is kept sorted by priority.
  `scan_plugin_directory` discovers `<dir>/<plugin>/plugin.grim.toml`.
- **WASM loader.** `WasmPluginLoader::create_sampler` / `create_tokenizer` /
  `create_processor` instantiate the plugin's WIT exports and enforce fuel and memory
  caps; the WIT constants are embedded with `include_str!` from `src/wit/`.
- **Dylib loader.** `DylibPluginLoader::load_with_manifest` opens the library, reads the
  vtable symbol, and exposes init/teardown/name/capabilities/sampler. It runs in process
  memory - a plugin fault can crash grim.
- **Features.** `default = ["wasm-sandbox"]`; `dylib-loading` enables `libloading`.
  wasmtime is pinned to `48.0.7` (advisory fixes).
- **Inherited workspace rules.** Edition 2024, MSRV 1.86.0, and `[workspace.lints]`
  deny warnings.

# Work Guidance

- Build: `cargo build -p grim-plugin` (and `--features dylib-loading` for the dylib path)
- Test: `cargo test -p grim-plugin --no-fail-fast`
- Manifest and registry unit tests live in `src/lib.rs`; grant-matrix tests in
  `tests/grant_matrix.rs`.
- Manifest changes must stay compatible with the examples under the repository
  `plugins/` directory.

# Verification

- `cargo build -p grim-plugin` - no build result is recorded in this document; run it.
- `cargo test -p grim-plugin --no-fail-fast` - no test result is recorded here; run it
  and report actual output.
- `cargo fmt --all -- --check` and clippy with `-D warnings` (root TLDR).

# Child TLDR Index

src/wit/
    Purpose: WIT interface definitions for WASM sampler, tokenizer, and processor plugins
    TLDR: src/wit/TLDR.md
