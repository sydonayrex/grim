# Purpose

`grim-hip-sys` is grim's vendored HIP FFI crate, adapted from
[tracel-ai/cubecl-hip](https://github.com/tracel-ai/cubecl-hip) (`cubecl-hip-sys`
7.14.6085001, MIT OR Apache-2.0; see `PROVENANCE.md` and the two license files). It
exposes raw bindgen bindings for the HIP runtime and hipRTC to `grim-backend-rocm` and
`grim-cl-hip`.

The package version tracks the HIP patch the bindings were generated for
(`7.19.2649401`, cubecl's `<major>.<minor>.<patch><seq>` scheme), and the crate declares
`links = "amdhip64"`. `publish = false`.

Two linkage arms:

- **static (default):** the committed bindgen output ships verbatim and `build.rs`
  emits link directives for `libamdhip64` / `libhiprtc` discovered by grim's own ROCm
  detection logic.
- **`dynamic` feature:** the bindgen output is rewritten into `libloading`-resolved
  wrappers, so the binary builds and runs without ROCm present.

# Ownership

Default: grim development team (Multica squad `Dev Team`; `Senior Dev` reviewer / Git
maintainer) in `sydonayrex/grim`. The bindings are upstream-generated code - grim owns
the adaptation and build glue, not the generated surface.

# Skills

Inherit the root chain (`../../TLDR.md`).

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- FFI / unsafe work
  - Source: `rust-ffi`, `rust-unsafe`
  - Trigger: any change to `src/lib.rs`, `src/dynamic.rs`, or the binding re-exports.
- HIP / ROCm behavior
  - Source: `rocm-hip`
  - Trigger: changing patch selection, linkage, or the e2e gate.

# Local Contracts

- **Raw bindings only, no safe layer** (same posture as upstream). Every call in
  `grim-backend-rocm` runs under a `DeviceGuard`; do not call these functions from
  outside a pinned device context.
- **Exactly one bindings file is compiled.** `src/bindings/mod.rs` does
  `include!(concat!(env!("OUT_DIR"), "/bindings.rs"))`; `build.rs` selects one
  `src/bindings/bindings_<patch>.rs` and copies (or rewrites) it. Never include a second
  file or a file directly.
- **Patch selection is automatic.** The installed `hipconfig --version` patch picks the
  bindings; with no ROCm the highest committed patch is used with a warning.
  `hip_<patch>` features are cargo-cfg markers emitted by `build.rs` - `build.rs` panics
  if one is set manually.
- **Never hand-edit generated bindings.** To support a new HIP patch, regenerate with
  the documented bindgen invocation (`PROVENANCE.md`) and add a `hip_<patch> = []`
  feature.
- **Linkage semantics are documented, not incidental.** Static: a missing
  `libamdhip64.so` is a loader error before `main`. Dynamic: a missing runtime panics on
  the first HIP call; probe with `grim_hip_sys::is_available()` first.
- **`build.rs` includes shared grim code.** It `include!`s `src/hipconfig.rs` (also part
  of the public runtime API) and `crates/grim-backend-rocm/build_rocm_detect.rs` (the
  single source of ROCm discovery). Keep both compiling in their build-script context.
- **Manifest is pinned deliberately.** This vendored crate sets its own `edition =
  "2021"`, `rust-version = "1.81"`, and `unexpected_cfgs = allow` (because `build.rs`
  injects a cfg the manifest does not declare). Do not "modernize" these without
  regenerating and retesting the bindings; keep the build warning-clean regardless.
- **Version tracks HIP.** Do not bump `version` independently of the bindings patch.

# Work Guidance

- Build (static): `cargo build -p grim-hip-sys`
- Build (dlopen): `cargo build -p grim-hip-sys --features dynamic`
- Unit tests (hipconfig parsing): `cargo test -p grim-hip-sys --lib`
- End-to-end gate (hipRTC-compiles, loads, and launches a kernel; ignored by default,
  needs ROCm and a free card):
  `HIP_VISIBLE_DEVICES=1 cargo test -p grim-hip-sys -- --ignored`, and the same with
  `--features dynamic`.
- Check which patch will be selected: `hipconfig --version`.
- Debug library resolution: `ROCM_PATH` / `HIP_PATH` are the search roots in both arms.

# Verification

- `cargo build -p grim-hip-sys`
- `cargo build -p grim-hip-sys --features dynamic`
- `cargo test -p grim-hip-sys --lib`
- `HIP_VISIBLE_DEVICES=1 cargo test -p grim-hip-sys -- --ignored` (requires ROCm)
- Evidence status (2026-12-20): `cargo check -p grim-hip-sys` (static and `--features
  dynamic`), `--tests`, `cargo check -p grim-backend-rocm` (lib and tests),
  `--features parity-tests`, and `cargo check -p grim-cli` all exit 0 with the HIP 7.19
  bindings selected. On GPU (`HIP_VISIBLE_DEVICES=1`) `tests/hip_e2e.rs` passes in both
  linkage arms; the VMM tests and cubecl parity tests of `grim-backend-rocm` pass too.
  `cargo test -p grim-hip-sys --lib` was not run in that pass.

# Child TLDR Index

src/bindings/
    Purpose: Committed bindgen output per HIP patch, plus the OUT_DIR include
    TLDR: src/bindings/TLDR.md
