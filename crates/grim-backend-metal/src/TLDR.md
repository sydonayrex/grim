# Purpose

Source subtree of `grim-backend-metal`. This directory contains the whole Metal backend
implementation:

- `lib.rs` - crate root: `MetalContext`, `MetalDevice`, `MetalStorage`, `MetalError`,
  `MetalPipelines`, buffer helpers, the CPU-fallback helpers, and the re-exports of the
  ops modules.
- `ops/` - per-area implementations on `MetalDevice`: `attention_ops`,
  `autograd_ops`, `collective_ops`, `core_tensor_ops`, `device_ops`,
  `elementwise_ops`, `graph_capture_ops`, `gpu_dequant`, `memory_ops`,
  `optimizer_ops`, `quant_ops`, `recurrent_ops` (see `ops/TLDR.md`).
- `kernels.msl` / `kernels/mod.rs` - the unified MSL bundle (single source of truth,
  compiled at runtime) and its `load_unified_msl()` accessor (see `kernels/TLDR.md`).
- `caps.rs` - `MetalCaps` hardware capability probe, limits, gating, and cache-key
  fingerprinting.
- `autotune.rs` - `MetalAutotuner`, `MetalTileConfig`, `GemmOp`, `ShapeClass` for GEMM
  tile selection.
- `matmul_lm_head_shim.rs` - LM-head matmul shim.

Every file above is covered by this document; `ops/` and `kernels/` have their own
child TLDRs.

# Ownership

Same as the crate: maintained by the grim development team (Multica squad `Dev Team`;
`Senior Dev` currently reviewer / Git maintainer) in `sydonayrex/grim`.

# Skills

Inherited from `../TLDR.md`, narrowed to source work:

- Metal / MSL kernel work
  - Source: `metal-kernel`, `grim-kernel`
  - Trigger: any MSL or Metal FFI change, dispatch, or quantization format here.
- Rust systems code
  - Source: `rust-patterns`, `rust-unsafe`
  - Trigger: any Rust change here, especially `unsafe`.
- Kernel measurement
  - Source: `benchmarking`
  - Trigger: performance claims.
- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.

# Local Contracts

- **Ops live in `ops/<area>.rs` and stay private modules.** Implement the matching
  `grim_tensor` trait method on `MetalDevice`, then rely on the `pub use ops::<area>::*`
  re-export in `lib.rs`. Do not add a parallel public function with the same behavior.
- **Every kernel entry point has three registration points:** the MSL function, a field
  in `MetalPipelines`, and a `get_pipeline("<name>")` call in `MetalContext::get`.
  Missing any of them fails device creation at runtime, not at compile time.
- **FFI discipline.** Objective-C objects are held as
  `Retained<ProtocolObject<dyn ...>>`; byte pointers go through `mtl_bytes`; every
  `msg_send!` / raw FFI call stays inside `unsafe` with a safety comment; `NSError`s are
  mapped to `MetalError` variants (`Ffi`, `Compilation`, `AllocationFailed`, `Context`,
  `NullBuffer`, `DataMismatch`, `UnsupportedDType`) and converted to
  `grim_tensor::Error::Backend` at the boundary.
- **No duplicate MSL definitions.** Each kernel name may be defined once within
  `kernels.msl`; a duplicate is a hard compile error that takes down every
  device-creating test.
- **Dtype contract.** Metal kernels are F32-centric; non-F32 paths must either be
  explicitly supported (quantized formats, BF16/FP16 packing where implemented) or
  return `UnsupportedDType` / fall back to CPU deliberately.
- **Graph capture** is per-device state (`MetalGraphCaptureState`) and is replayed
  through `replay_graph_generic`; keep capture state out of global statics.
- **Caps fingerprinting.** Changing capability fields affects the cache key/epoch
  (`CAP_EPOCH`, `CACHED_FINGERPRINT`); treat `MetalCaps` as a versioned contract.

# Work Guidance

- Add an op: find the owning `ops/<area>.rs`, implement the trait method on
  `MetalDevice`, add the pipeline if a new kernel is needed, and add or extend a test in
  `tests/` or the `#[cfg(test)]` modules of `lib.rs`.
- Before editing MSL, inspect the full compiler output captured in `MetalError::Compilation`;
  fix errors top-down, because later errors are often cascades.
- Standalone shader check: `xcrun -sdk macosx metal -x metal -c src/kernels.msl -o /dev/null`.
  The `-x metal` matters: `.msl` is not a recognized extension, so without it the driver
  treats the file as a linker input and exits 0 without compiling anything.
  Note that this can succeed while the runtime path (`newLibraryWithSource` or the cached
  metallib) fails, so always reproduce through `cargo test -p grim-backend-metal` too.
- Clear the shader cache after MSL changes:
  `rm -f "$HOME/.cache/grim_metal_cache"/grim_metal_*.metallib`.
- Keep `unsafe` minimal: do not wrap an existing unsafe block in a second one (the
  workspace denies `unused_unsafe`). Library code returns `Result`; `unwrap`/`expect`
  are acceptable only in tests or after a documented invariant.

# Verification

- `cargo build -p grim-backend-metal`
- `cargo build -p grim-cli --features metal`
- `cargo test -p grim-backend-metal --no-fail-fast`
- Per target, e.g. `cargo test -p grim-backend-metal --test metal_tests`.

Recorded status (2026-12-19, Apple Silicon with the Metal Toolchain): the full suite
passes - 11 targets, 49 tests, 0 failures. See `../TLDR.md` for the evidence detail;
keep this section consistent with it when the suite changes. No status is re-claimed
by this TLDR pass.

# Child TLDR Index

kernels/
    Purpose: `load_unified_msl()` accessor over the MSL bundle at `../kernels.msl`
    TLDR: kernels/TLDR.md

ops/
    Purpose: Per-area MetalDevice trait impls (attention, quant, recurrent, ...)
    TLDR: ops/TLDR.md
