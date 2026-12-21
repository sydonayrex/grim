# Purpose

`src/bindings/` holds the committed bindgen output that backs `grim-hip-sys`:

- `bindings_26494.rs` - raw HIP / hipRTC FFI declarations generated for HIP patch
  26494 (ROCm 10.4 nightly tree, HIP 7.19.0) with rust-bindgen 0.73.2.
- `mod.rs` - applies the generated-code lint allows and includes exactly one selected
  file via `include!(concat!(env!("OUT_DIR"), "/bindings.rs"))`.

The build script, not this directory, decides which file is active: it reads the
installed HIP patch and copies that file into `OUT_DIR/bindings.rs` (or rewrites it when
the `dynamic` feature is on).

# Ownership

Same as the crate: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`. The declarations are upstream HIP
headers rendered by bindgen - regenerate, do not hand-edit.

# Skills

Inherit the crate chain (`../../TLDR.md`).

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- FFI / unsafe work
  - Source: `rust-ffi`, `rust-unsafe`
  - Trigger: any change here or in code that consumes a binding.
- HIP behavior
  - Source: `rocm-hip`
  - Trigger: regenerating against a new ROCm install.

# Local Contracts

- **One file per HIP patch.** Name is `bindings_<patch>.rs`; the build script scans
  `src/bindings/` for `.rs` files and turns each into a `rerun-if-changed` dependency.
  Adding a patch means adding a file plus a `hip_<patch> = []` feature in `Cargo.toml`.
- **Generated code is immutable.** Never hand-edit `bindings_*.rs`. Regenerate with:
  `bindgen --no-layout-tests --no-prepend-enum-name \
  --output src/bindings/bindings_<patch>.rs wrapper.h -- \
  -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -resource-dir /usr/lib/clang/23`
  (`PROVENANCE.md` records the exact command used for 26494). `--no-prepend-enum-name`
  keeps the unprefixed constant names (`hipSuccess`, `hipMemcpyHostToDevice`) that
  the consuming crates use.
- **`mod.rs` lint allows are scoped to generated code.** `ambiguous_glob_reexports`,
  `clashing_extern_declarations`, `dead_code`, `improper_ctypes_definitions`,
  `suspicious_runtime_symbol_definitions`, and `unused_imports` exist because bindgen
  output trips them. Do not copy these allows into hand-written modules.
- **The module is private, its items are not.** `lib.rs` declares `mod bindings;` and
  re-exports `pub use bindings::*;` behind `#[allow(unused)]`; new declarations surface
  at the crate root automatically.
- **Not every HIP symbol is here.** `hipGraphExtendFromGlobalStream` is grim-specific
  and hand-declared in `grim-backend-rocm/src/device/handles.rs`; do not add it to the
  generated file.
- **The active file must match the installed runtime.** A stale bindings file against a
  newer HIP can misdeclare layouts; the crate version tracks the patch for that reason.

# Work Guidance

- Regenerate only after installing a new ROCm/HIP: run the bindgen command above,
  add the matching `hip_<patch>` feature, then `cargo build -p grim-hip-sys`.
- Find a symbol without reading the whole generated file, e.g.
  `rg -n "hipMallocAsync" src/bindings/bindings_26494.rs`.
- Check which patch the build will select: `hipconfig --version`.
- Confirm both linkage arms still build: `cargo build -p grim-hip-sys` and
  `cargo build -p grim-hip-sys --features dynamic`.

# Verification

- `cargo build -p grim-hip-sys`
- `cargo build -p grim-hip-sys --features dynamic`
- `cargo test -p grim-hip-sys --lib`
- Evidence status: not run for this TLDR pass; no pass is claimed. The end-to-end HIP
  test lives in `../../tests/hip_e2e.rs` and is `#[ignore]`d (needs a HIP device).

# Child TLDR Index

No child TLDRs.
