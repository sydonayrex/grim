# Purpose

`src/kernels/` is the Rust module boundary for the Metal shader bundle. It currently
contains only `mod.rs`, which exposes:

```rust
pub fn load_unified_msl() -> &'static str {
    include_str!("../kernels.msl")
}
```

The MSL text itself is the sibling file `src/kernels.msl` (one unified bundle, ~7k lines,
168 `kernel void` entry points at this writing) - not a per-kernel file tree. The module
exists so `lib.rs` and tests call `kernels::load_unified_msl()` instead of reaching for
the file directly, and so the bundle has one documented access path.

# Ownership

Same as the crate: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`.

# Skills

Inherit the crate chain (`../TLDR.md`); resolve names through the environment registry.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Metal / MSL work
  - Source: `metal-kernel`, `grim-kernel`
  - Trigger: editing `kernels.msl`, adding a kernel, or changing launch/dispatch code.
- Measurement
  - Source: `benchmarking`
  - Trigger: claiming a shader or dispatch is faster.

# Local Contracts

- **One accessor.** `load_unified_msl()` is the only way code in this crate reads the
  bundle. `include_str!` is compile-time: the returned `&'static str` is exactly the
  bytes compiled into the binary, with no runtime file I/O and no path configuration.
- **The bundle lives one level up.** MSL edits go to `src/kernels.msl`, not into this
  directory. Do not add per-kernel files here without also changing the loader story;
  nothing in the build reads them today.
- **Unique kernel names.** Every `kernel void` name in the bundle must be defined once.
  A duplicate is a hard MSL compile error that takes down every device-creating test.
- **Three registration points.** A kernel entry point needs its MSL function, a field in
  `MetalPipelines`, and a `get_pipeline("<name>")` call in `MetalContext::get`. Missing
  any of them fails device creation at runtime, not at compile time (see `../TLDR.md`).
- **Shared quant formats.** Codebooks, block layouts, and constants come from
  `grim-quant` / `grim-format`; mirror them in MSL, never fork them.
- **F32-centric dtype contract.** Non-F32 paths must be explicitly supported (quantized
  formats, BF16/FP16 packing where implemented) or return `UnsupportedDType` / fall back
  to the host path deliberately.
- **Bundle integrity is tested.** `tests/metal_modular_kernel_tests.rs` asserts the
  bundle is non-empty and contains `grim_matmul`, `grim_qkv_attention`,
  `grim_sage_attention`, `grim_mla_decode`, and `grim_speculative_acceptor`. Keep those
  kernels present or update the test deliberately.

# Work Guidance

- Edit `../kernels.msl`; the rebuild is automatic because `include_str!` tracks the file.
- Add a kernel: define it in the bundle, add the `MetalPipelines` field, register it in
  `MetalContext::get`, then launch it from the owning module in `../ops/`.
- On macOS, check the shader standalone before running tests:
  `xcrun -sdk macosx metal -x metal -c src/kernels.msl -o /dev/null`. The `-x metal` is
  required; without it the driver exits 0 without compiling.
- After MSL changes, clear the cached library:
  `rm -f "$HOME/.cache/grim_metal_cache"/grim_metal_*.metallib`.
- Read `MetalError::Compilation` output top-down: later errors are often cascades.

# Verification

- `cargo build -p grim-backend-metal`
- `cargo test -p grim-backend-metal --test metal_modular_kernel_tests`
- `cargo test -p grim-backend-metal --no-fail-fast` (full suite; macOS with the Metal
  Toolchain for real GPU execution)
- Evidence status: not run for this TLDR pass. The dated macOS suite result is recorded
  in `../TLDR.md` (2026-12-19: 11 targets, 49 tests, 0 failures) and is not re-claimed
  here.

# Child TLDR Index

No child TLDRs.
