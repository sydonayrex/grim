# Purpose

`example-custom-sampler` is the reference package for the dylib plugin path: a
`plugin.grim.toml` manifest declaring a native top-k sampler. It shows how a
high-performance sampler is described when it runs in-process instead of in the WASM
sandbox. The package contains only the manifest; no `.so` is committed.

# Ownership

Same as the root: grim development team (`Dev Team`; `Senior Dev` reviewer / Git
maintainer) in `sydonayrex/grim`.

# Skills

Inherit the root chain (`../../TLDR.md`).

- Baseline (always) - Source: `verification-before-completion`, `honesty`,
  `requirements-clarity`; Trigger: every task.
- Dylib ABI work - Source: `rust`, `rust-unsafe`; Trigger: changing the manifest or
  the `GrimPluginVTable` FFI boundary it targets.

# Local Contracts

- Manifest values: `name = "top-k-sampler"`, `abi_version = 1`, `kind = "dylib"`,
  `capabilities = ["sampler"]`, `entry = "libtop_k_sampler.so"`.
- `[plugin.limits]` are `fuel = 0` and `max_memory_mb = 0`, documented in the manifest
  as "no limit" because dylib plugins run in-process and are trusted. The engine's
  `validate_abi` still requires `abi_version` to equal `ENGINE_ABI_VERSION` (1) before
  the library is touched.
- The entry library must export `grim_plugin_get_vtable` returning a
  `GrimPluginVTable` (`crates/grim-plugin/src/dylib_loader.rs`). A crash inside the
  dylib crashes grim; there is no sandbox.

# Work Guidance

- Keep the manifest a manifest: the `.so` is built elsewhere and dropped next to it
  (or referenced by the runtime plugin directory), never committed here.
- To exercise the dylib loader, provide a real `libtop_k_sampler.so` and point the
  registry at this directory; `cargo test -p grim-plugin --no-fail-fast` covers the
  loader without this package.

# Verification

- `cargo test -p grim-plugin --no-fail-fast` (manifest parsing and dylib-loader tests
  live in `crates/grim-plugin`). Not run while writing this TLDR.
- Loading this example is not verified in-tree because `libtop_k_sampler.so` is absent.

# Child TLDR Index

No child TLDRs.
