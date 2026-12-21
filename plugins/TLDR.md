# Purpose

`plugins/` holds reference plugin packages for grim's WASM/dylib plugin system. Each
subdirectory is one plugin with a `plugin.grim.toml` manifest, demonstrating both
loader kinds (`wasm` and `dylib`) against the v1 ABI implemented by `crates/grim-plugin`.
They are documentation for plugin authors, not Cargo members or prebuilt artifacts.

# Ownership

Same as the root: grim development team (`Dev Team`; `Senior Dev` reviewer / Git
maintainer) in `sydonayrex/grim`.

# Skills

Inherit the root chain (`../TLDR.md`).

- Baseline (always) - Source: `verification-before-completion`, `honesty`,
  `requirements-clarity`; Trigger: every task.
- Manifest / loader ABI changes - Source: `rust`, `rust-testing`; Trigger: editing
  `plugin.grim.toml` files, the `grim-plugin` schema, or loader behavior.

# Local Contracts

- **One directory per plugin.** `PluginRegistry::scan_plugin_directory` discovers a
  plugin only in a subdirectory containing a manifest named exactly
  `plugin.grim.toml`.
- **Manifest schema** (`grim_plugin::parse_manifest`, `crates/grim-plugin/src/lib.rs`):
  the `[plugin]` table is required and `name` is mandatory; `abi_version` defaults to
  1 and must equal `ENGINE_ABI_VERSION` (currently 1) for the dylib path
  (`validate_abi` runs before the library is loaded); `kind` is `wasm` (default) or
  `dylib` (anything else is rejected); `capabilities` tags are `model`, `backend`,
  `sampler`, `tokenizer`, `pre_post`; `entry` defaults to `""`; optional `sha256`,
  `stage`, and `priority`.
- **Limits** (`[plugin.limits]`): `fuel` or `fuel_per_invocation`, and `max_memory_mb`
  or `memory_mb`. The WASM loader enforces fuel metering and a memory limiter; for
  dylib plugins the limits are advisory because they run in-process.
- **Grants are deny-by-default** (`PluginGrants`): `[plugin.grants]` with `network`,
  `filesystem`, `request_metadata`, or the top-level `[grants]` form, where a
  filesystem grant requires `[scopes].allowed_dirs` or parsing fails. Hot reload
  (`[plugin.reload].hot_reload`) is honored for WASM only and forced off for dylibs.
- **Entry artifacts are not committed.** `libtop_k_sampler.so` and `grammar_json.wasm`
  must be supplied or built; only the `.wat` source ships.

# Work Guidance

- Compile the grammar plugin: `wat2wasm grammar_json.wat -o grammar_json.wasm` (from
  `plugins/example-json-grammar/`).
- Validate manifest parsing and loader tests: `cargo test -p grim-plugin --no-fail-fast`.
- Use a manifest as a template when adding a plugin: copy the `[plugin]` shape, point
  `entry` at your artifact, and grant nothing you do not need.
- At runtime, plugin directories are scanned via `--plugins <dir>` or the
  `plugins_dir` config key (`dist/install.sh` uses `/var/lib/grim/plugins`).

# Verification

- `cargo test -p grim-plugin --no-fail-fast` exercises `parse_manifest` (including a
  manifest embedded in `lib.rs` tests) and loader/registry behavior. Not run while
  writing this TLDR.
- The example manifests themselves are not loaded by a test; a stale example is
  caught only by review or by loading it with a real `entry` artifact.

# Child TLDR Index

example-custom-sampler/
    Purpose: Dylib sampler manifest with unenforced limits
    TLDR: example-custom-sampler/TLDR.md

example-json-grammar/
    Purpose: WASM grammar-constrained JSON sampler manifest plus WAT source
    TLDR: example-json-grammar/TLDR.md
