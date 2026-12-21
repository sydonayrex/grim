# Purpose

`grim-cl-hip` is grim's fork of [tracel-ai/cubecl](https://github.com/tracel-ai/cubecl)
`cubecl-hip` 0.10.0 (MIT OR Apache-2.0): the AMD ROCm/HIP compute runtime used by
`grim-backend-rocm` on its `cubecl` parity/test path. It owns the `AmdDevice` handle,
`HipRuntime`, the HIP compute server with its streams, fences, and storage, and hipRTC
kernel compilation through the `cubecl-cpp` HIP dialect.

It is a fork, not a verbatim vendor copy: grim fixes and optimizations land here on top
of the crates.io 0.10.0 source. `PROVENANCE.md` is the divergence record; the upstream
0.12.0-pre.2 tree under `old/repo/cubecl-main/` is reference only and is not vendored (it
would need ~10 workspace crates and an MSRV bump to 1.95).

# Ownership

Default: grim development team (Multica squad `Dev Team`; `Senior Dev` reviewer / Git
maintainer) in `sydonayrex/grim`. Upstream code is owned by tracel-ai/cubecl; grim owns
the fork's changes.

# Skills

Inherit the root chain (`../../TLDR.md`).

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- HIP / ROCm runtime work
  - Source: `rocm-hip`
  - Trigger: streams, memory, device properties, kernel launch or compilation.
- Unsafe / FFI code
  - Source: `rust-unsafe`, `rust-ffi`
  - Trigger: any `unsafe` block or `Send`/`Sync` impl.
- Tests
  - Source: `rust-testing`
  - Trigger: changing the `testgen` suite.

# Local Contracts

- **Fork identity is deliberate.** The package is `grim-cl-hip` at `version = "0.10.0"`
  (tracking the upstream base; fork changes do not bump it), `publish = false`. Do not
  rename it to `cubecl-hip`: a `[patch]` entry requires the package name to match, and
  the root manifest deliberately has no patch for `cubecl-hip`. See `PROVENANCE.md`.
- **Bindings come from grim-hip-sys through a dependency rename.**
  `cubecl-hip-sys = { path = "../grim-hip-sys", package = "grim-hip-sys" }` keeps the
  vendored `cubecl_hip_sys::…` import paths valid. Never add the registry
  `cubecl-hip-sys` (the registry bindings are pinned to an old HIP and do not compile
  against the installed ROCm headers).
- **Parity/test configuration only.** `grim-backend-rocm` enables this crate through its
  `cubecl` feature, reachable via the `parity-tests` umbrella - never in a release build.
- **HIP calls stay under a pinned device context.** Per the `grim-hip-sys` contract,
  every call runs inside a `DeviceGuard`; do not call raw HIP functions from elsewhere.
- **Threading rests on serialized access.** `HipServer` and the storage types are
  accessed one thread at a time through the `DeviceHandle`; the `unsafe impl Send`
  blocks are justified by that. Keep the safety comments and do not share handles across
  threads without synchronization.
- **Allocate and synchronize together.** Storage allocations (`hipMallocAsync`,
  `hipHostMallocMapped`) are followed by `hipStreamSynchronize` on the owning stream -
  deliberate, to avoid missing mapped pages. Keep that pairing.
- **Manifest is de-namespaced.** Registry versions are explicit (no `workspace = true`
  deps) and `[lints]` is the crate's own block (`warnings = "warn"`, clippy
  `doc_markdown`, rustdoc lints) rather than `[workspace.lints]`. The workspace's
  edition 2024 / MSRV 1.86.0 still apply through `edition.workspace` /
  `rust-version.workspace`; keep the build warning-clean regardless.
- **WMMA compiler is feature-selected.** Default is `WmmaIntrinsicCompiler`; `rocwmma`
  switches to `RocWmmaCompiler`. Per the README, matmul acceleration targets rdna3 by
  default and other architectures need `rocwmma`.

# Work Guidance

- Build: `cargo build -p grim-cl-hip`
- Test (needs a visible HIP device; the `testgen` suite launches kernels):
  `cargo test -p grim-cl-hip`
- Non-rdna3 hardware: `cargo build -p grim-cl-hip --features rocwmma`
- RDNA2: set `HSA_OVERRIDE_GFX_VERSION=10.3.0` (README); startup errors may need a retry.
- Check the HIP install and selected bindings patch: `hipconfig --version`.
- Change carefully: this is upstream-derived code - keep diffs minimal and record
  grim-specific divergence in `PROVENANCE.md`.

# Verification

- `cargo build -p grim-cl-hip`
- `cargo test -p grim-cl-hip` (HIP device required)
- `cargo build -p grim-cl-hip --features rocwmma`
- Evidence status: not run for this TLDR pass; no test result is claimed.

# Child TLDR Index

src/compute/
    Purpose: HIP compute server, command/context/stream/fence, io and storage
    TLDR: src/compute/TLDR.md
