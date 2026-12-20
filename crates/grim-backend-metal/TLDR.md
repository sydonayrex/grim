# Purpose

`grim-backend-metal` is grim's Apple Metal compatibility backend. It implements the
`grim-tensor` backend traits (`BackendDevice`, `BackendStorage`, `CoreTensorOps`,
`AttentionOps`, `QuantOps`, `GraphCaptureOps`, and the rest) on Apple GPUs so grim can
run on Apple Silicon through Metal instead of ROCm/CUDA. It owns the Metal device and
command queue, the MSL kernel library, hardware capability probing, kernel
autotuning, and the per-op Metal implementations used by `grim-cli --features metal`.

This TLDR is currently the top of the TLDR chain for this subtree: the repository has
no root `TLDR.md` yet. Until one exists, treat this document as the crate's primary
contract. See `src/TLDR.md` for the source subtree.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim` on GitHub. Default branch `main`; all work lands via
  pull requests.
- Apple-host specifics (Xcode, Metal Toolchain) are owned by whoever operates the
  macOS host. There is no macOS/Metal CI job yet (tracked by GRIM-2).

# Skills

Resolve skills through the environment's skill registry; its paths and contents vary
by environment, so discover rather than assume.

- Metal / GPU kernel work
  - Source: `metal-kernel` (workspace skill)
  - Trigger: writing or changing MSL kernels, `MTLComputePipelineState`, threadgroup
    sizing, or Metal FFI.
- grim kernel conventions
  - Source: `grim-kernel`
  - Trigger: touching grim's kernel dispatch, quantization formats, or backend
    plumbing.
- Rust systems code
  - Source: `rust-patterns`, `memory-safety-patterns`
  - Trigger: any Rust change in this crate, especially `unsafe` FFI.
- Kernel measurement
  - Source: `kernel-microbenchmark`, `benchmarking`
  - Trigger: claiming performance changes or comparing kernel variants.
- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.

# Local Contracts

- **Target gating.** The crate must compile on every platform. Real Metal behavior is
  `#[cfg(target_vendor = "apple")]`. On non-Apple targets `MetalDevice::new` returns a
  stub with default caps and no `inner`; ops that need a real device must return a
  clear error instead of dereferencing `None`.
- **objc2 stack versions move together.** These are Apple-only dependencies:
  `objc2 = 0.6.5`, `objc2-foundation = 0.3.2` (feature `NSString`),
  `objc2-metal = 0.3.2` (features `MTLBuffer`, `MTLCommandBuffer`, `MTLCommandEncoder`,
  `MTLCommandQueue`, `MTLComputeCommandEncoder`, `MTLComputePass`,
  `MTLComputePipeline`, `MTLDevice`, `MTLLibrary`, `MTLResource`, `MTLTypes`).
  Upgrading one without the others breaks the `msg_send!` API calls.
- **Single public API surface.** `lib.rs` is the crate root: it implements the
  `grim-tensor` traits on `MetalDevice` and re-exports them. `ops` is a private module
  tree; each `ops/*.rs` adds inherent methods / trait impls for its area and is
  re-exported from `lib.rs`. Do not create a second public path for the same op.
- **Kernel library source of truth.** `src/kernels.msl` is the only compiled
  source. The per-domain fragments under `src/kernels/` (`attention`, `gemm`, `math`,
  `optimizer`, `quantization`, `speculative`) are modular references, not part of the
  runtime bundle; `metal_modular_kernel_tests` compiles each one with the Metal
  toolchain to catch drift. `build.rs` attempts `xcrun -sdk macosx metal -x metal` +
  `metallib` on macOS and sets `cfg(embed_metallib)` on success. It reruns only when
  `src/kernels.msl` changes.
- **Runtime library resolution order** (`MetalContext::get`):
  1. cached `$HOME/.cache/grim_metal_cache/grim_metal_<fnv1a64(kernels.msl)>.metallib`;
  2. embedded metallib bytes written into that cache when `embed_metallib` is set;
  3. `xcrun metal` + `metallib` rebuilding the cache;
  4. `newLibraryWithSource` fallback on the MSL text.

  Every entry in `MetalPipelines` must exist as an MSL function of the same name or
  context creation fails.
- **Process-wide context.** `MetalContext` is a `OnceLock<Result<MetalContext, MetalError>>`:
  a failed first initialization is cached for the process lifetime.
- **Device construction.** `MetalDevice::new(ordinal) -> Result<Self>`; on Apple it goes
  through `try_new` and `inner: Option<Arc<MetalDeviceInner>>` is `None` only when Metal
  is unavailable.
- **Threading.** Command buffers are cached per device behind a `Mutex`;
  `MetalDeviceInner` is `Send + Sync` only because of the documented safety comments.
  Do not add non-thread-safe handles outside the mutex.
- **CPU fallback.** Where an op cannot run on Metal, it delegates to `grim-backend-cpu`
  (`CpuDevice` / `CpuStorage`) explicitly. Quant formats are shared with `grim-quant`
  and `grim-format`; do not fork format constants here.

# Work Guidance

- Build the full Metal CLI from the repository root:
  `cargo build -p grim-cli --features metal`.
- Fast crate-only check: `cargo build -p grim-backend-metal`.
- Run the whole backend suite with `cargo test -p grim-backend-metal --no-fail-fast`;
  narrow with `--test <target>` or `--lib <test_name>`.
- The workspace denies warnings (`-D warnings` through `[workspace.lints]`). Fix unused
  imports/variables and unnecessary `unsafe` instead of adding `#[allow]` unless the
  allow is justified and local.
- After editing MSL, touch `src/kernels.msl` (or clean the package) so `build.rs`
  reruns; changes under `src/kernels/*.msl` alone do not trigger it.
- When debugging stale shader behavior, delete the cached library:
  `rm -f "$HOME/.cache/grim_metal_cache"/grim_metal_*.metallib`.
- The error text from `MetalError::Compilation` is the complete MSL compiler output;
  read it before guessing.
- Keep macOS-only fixes `cfg`-gated. Linux/ROCm remains the primary shipping path.
- Commit style: Conventional Commits. One PR per issue, with the attribution line in
  the PR body for agent-authored work.

# Verification

**Prerequisites (macOS, Apple Silicon).** macOS 13 or newer; Xcode selected via
`xcode-select -p` with the Metal Toolchain installed (`xcrun --find metal`,
`xcrun --find metallib`; install with `xcodebuild -downloadComponent MetalToolchain`);
Rust stable via rustup with `rustfmt` and `clippy`; `~/.cargo/env` sourced from
`~/.zshenv` so non-login shells find `cargo`.

**Verified toolchain (2026-12-20).** rustc/cargo 1.100.1, rustfmt 1.11.0-stable,
clippy 0.1.100 (rustup stable); Xcode 27.3; macOS 27.2.1 arm64; Metal Toolchain
`v27.3.47.0` installed.

**Build status (2026-12-20, branch `fix/macos-metal-build`, PR #36).**
`cargo build -p grim-cli --features metal` exits 0. The only remaining output is a
pre-existing `windows-service` unused-dependency manifest warning.

**Test status (2026-12-19).** `cargo test -p grim-backend-metal --no-fail-fast` is green:
11 targets (one runs 0 tests), 49 tests, 0 failures. This includes `--lib` (21), `fused_add_rms_norm_tests` (1),
`graph_capture_tests` (2), `iq4nl_parity_tests` (2), `metal_catchup_tests` (6),
`metal_modern_parity_tests` (2), `metal_modular_kernel_tests` (2), `metal_quant_tests` (3),
`metal_tests` (4), and `standalone_dequant_parity` (6).
- Root cause of the previous 36 failures: MSL compile errors in `kernels.msl` (now fixed:
  atomic include and float atomics, `TileConfig`, duplicate/missing kernels, `restrict`,
  thread-attribute width consistency, Q4_K/IQ4_NL dequant indexing) plus an uncommitted
  command buffer in `MetalHandle::synchronize` and the `B = [N, K]` (SPEED-ROC-16)
  matmul contract in the Metal GEMM kernels.
- Policy established for GRIM-1: a failing Metal test gets its own follow-up issue with
  a reproduction command and log rather than blocking the rest of the board.

# Child TLDR Index

src/
    Purpose: Source subtree - device/context, ops modules, MSL kernels, caps, autotune
    TLDR: src/TLDR.md
