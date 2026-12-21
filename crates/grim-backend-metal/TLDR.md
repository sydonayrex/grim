# Purpose

`grim-backend-metal` is grim's Apple Metal compatibility backend: it implements the
`grim-tensor` backend traits (`BackendDevice`, `BackendStorage`, `CoreTensorOps`,
`AttentionOps`, `QuantOps`, `GraphCaptureOps`, ...) on Apple GPUs so grim runs on Apple
Silicon through Metal. It owns the device/command queue, the MSL library, caps probing,
autotuning, and the per-op implementations used by `grim-cli --features metal`.

This document sits under the root contract (`../../TLDR.md`) and workspace index
(`../TLDR.md`); children: `src/TLDR.md` -> `src/kernels/TLDR.md`, `src/ops/TLDR.md`.
Read the chain down to the target directory before editing.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer) in `sydonayrex/grim` (`main`, via PRs).
- Apple-host specifics (Xcode, Metal Toolchain) belong to whoever operates the macOS
  host. There is no macOS/Metal CI job (tracked by GRIM-2).

# Skills

Resolve skills through the environment's skill registry; discover rather than assume.

- Metal / MSL kernel work
  - Source: `metal-kernel`, `grim-kernel`
  - Trigger: MSL edits, pipeline/threadgroup sizing, Metal FFI, dispatch, or quant formats.
- Rust systems code
  - Source: `rust-patterns`, `rust-unsafe`
  - Trigger: any Rust change here, especially `unsafe` FFI.
- Kernel measurement
  - Source: `benchmarking`
  - Trigger: performance claims or kernel-variant comparisons.
- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.

# Local Contracts

- **Target gating.** The crate must compile on every platform. Real Metal behavior is
  `#[cfg(target_vendor = "apple")]`. On non-Apple targets `MetalDevice::new` returns a
  stub device with default caps; ops that need real hardware must return a clear error
  instead of pretending to run.
- **objc2 stack versions move together.** Apple-only deps: `objc2 = 0.6.5`,
  `objc2-foundation = 0.3.2` (`NSString`), `objc2-metal = 0.3.2` (the `MTLBuffer`,
  `MTLCommandBuffer`, `MTLCommandEncoder`, `MTLCommandQueue`, `MTLComputeCommandEncoder`,
  `MTLComputePass`, `MTLComputePipeline`, `MTLDevice`, `MTLLibrary`, `MTLResource`,
  `MTLTypes` features). Upgrading one without the others breaks the `msg_send!` calls.
- **Single public API surface.** `lib.rs` is the crate root: it implements the
  `grim-tensor` traits on `MetalDevice` and re-exports them. `ops` is a private module
  tree; each `ops/*.rs` adds inherent methods / trait impls for its area and is
  re-exported from `lib.rs`. Do not create a second public path for the same op.
- **Kernel library source of truth.** `src/kernels.msl` is the single MSL source of
  truth and the only compiled source. `build.rs` attempts
  `xcrun -sdk macosx metal -x metal` + `metallib` on macOS and sets
  `cfg(embed_metallib)` on success. It reruns only when `src/kernels.msl` changes.
- **Runtime library resolution order** (`MetalContext::get`): (1) the cached
  `$HOME/.cache/grim_metal_cache/grim_metal_<fnv1a64(kernels.msl)>.metallib`; (2) the
  embedded metallib written into that cache when `embed_metallib` is set; (3) `xcrun
  metal` + `metallib` rebuilding the cache; (4) `newLibraryWithSource` on the MSL text.
  Every entry in `MetalPipelines` must exist as an MSL function of the same name.
- **Process-wide context.** `MetalContext` is a `OnceLock<Result<MetalContext, MetalError>>`:
  a failed first initialization is cached for the process lifetime.
- **Device construction.** `MetalDevice::new(ordinal) -> Result<Self>` delegates to
  `try_new`. On Apple, `try_new` calls `MetalContext::get()?` and stores
  `inner: Some(Arc<MetalDeviceInner>)`; non-Apple builds have no `inner` field and `new`
  returns a stub device (the same `Result` signature keeps call sites portable).
- **Threading.** Command buffers are cached per device behind a `Mutex`;
  `MetalDeviceInner` is `Send + Sync` only because of the documented safety comments.
  Do not add non-thread-safe handles outside the mutex.
- **CPU fallback.** Where an op cannot run on Metal, it delegates explicitly to
  `grim-backend-cpu` (`CpuDevice` / `CpuStorage`). Quant formats are shared with
  `grim-quant` and `grim-format`; do not fork format constants here.

# Work Guidance

- Build the full Metal CLI: `cargo build -p grim-cli --features metal`; fast crate-only
  check: `cargo build -p grim-backend-metal`.
- Run the suite with `cargo test -p grim-backend-metal --no-fail-fast`; narrow with
  `--test <target>` or `--lib <test_name>`.
- Warnings are errors (`[workspace.lints]`): fix unused imports/variables and
  unnecessary `unsafe` instead of adding `#[allow]` unless justified and local.
- Stale shader behavior: delete the cached library
  (`rm -f "$HOME/.cache/grim_metal_cache"/grim_metal_*.metallib`); read
  `MetalError::Compilation` output before guessing.
- Keep macOS-only fixes `cfg`-gated. Linux/ROCm remains the primary shipping path.

# Verification

**Prerequisites (macOS, Apple Silicon).** macOS 13+; Xcode selected via
`xcode-select -p` with the Metal Toolchain (`xcrun --find metal`/`metallib`;
`xcodebuild -downloadComponent MetalToolchain`); Rust stable with `rustfmt`/`clippy`;
`~/.cargo/env` sourced from `~/.zshenv` for non-login shells.

**Recorded evidence (not re-run for this TLDR pass).**
- Toolchain (2026-12-20): rustc/cargo 1.100.1, rustfmt 1.11.0-stable, clippy 0.1.100;
  Xcode 27.3; macOS 27.2.1 arm64; Metal Toolchain `v27.3.47.0`.
- Build (2026-12-20, branch `fix/macos-metal-build`, PR #36):
  `cargo build -p grim-cli --features metal` exits 0 (only a pre-existing
  `windows-service` unused-dependency manifest warning).
- Tests (2026-12-19): `cargo test -p grim-backend-metal --no-fail-fast` green - 11
  targets (one runs 0 tests), 49 tests, 0 failures: `--lib` 21, `fused_add_rms_norm_tests`
  1, `graph_capture_tests` 2, `iq4nl_parity_tests` 2, `metal_catchup_tests` 6,
  `metal_modern_parity_tests` 2, `metal_modular_kernel_tests` 2, `metal_quant_tests` 3,
  `metal_tests` 4, `standalone_dequant_parity` 6.

# Child TLDR Index

src/
    Purpose: Source subtree - device/context, ops modules, MSL kernels, caps, autotune
    TLDR: src/TLDR.md
