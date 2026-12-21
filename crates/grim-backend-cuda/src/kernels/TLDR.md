# Purpose

`src/kernels/` owns the CUDA kernel source text and the typed registry that maps every
launchable kernel to its symbol name and owning source unit. Sources are CUDA C++ string
constants compiled at runtime by nvcc (see `../device/jit_cache.rs`); there is no
build-time kernel compilation.

# Ownership

Default for this subtree: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviews and maintains Git) in `sydonayrex/grim`. No narrower owner is stated.

# Skills

Inherit the crate chain (`../../TLDR.md`).

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- CUDA kernel work
  - Source: `cuda-kernels`, `grim-kernel`
  - Trigger: editing kernel source, adding a kernel, or changing quantization math.
- Measurement
  - Source: `benchmarking`
  - Trigger: claiming a kernel is faster.

# Local Contracts

- **Registry is the launch gate.** `KernelId` (`registry.rs`) carries `name` and
  `source`; `KernelId::source()` is what gets JIT-compiled, so a launch compiles exactly
  the module that defines the kernel. Add a kernel by registering it, not by passing a
  string.
- **Plain global functions.** Kernels are `extern "C" __global__` functions such as
  `grim_add`; no C++ templates reach the aggregate translation unit.
- **Source units.** `source.rs` (`KERNELS_SOURCE`) is the main TU. Domain units live in
  sibling modules: `charon`, `charon_backward`, `charon_wmma`, `compressed_gemm`,
  `decode_gemm`, `device_sampler`, `flash_decode`, `gptq_gemm`, `iq_gemm`,
  `kv_dequant_attention`, `mla_decode`, `moe_mega_kernel`, `mxfp_gemm`, `nutcracker_gemm`,
  `preshuffled_attention`, `q_gemm`, `sage_attention`, `scythe_persistent`,
  `speculative_sampler`. `mod.rs` re-exports `KERNELS_SOURCE`.
- **Registry coverage tests.** `registry.rs` asserts every registered kernel resolves on a
  device (skipped when none is present) and that `src/device` contains no raw `"grim_*"`
  kernel-name literals.
- **Quant layouts are shared.** Dequant code here must match `grim-quant` block layouts;
  do not fork format constants.

# Work Guidance

- Add a kernel: implement it in the owning source unit, add a `KernelId` entry, launch it
  through a helper that takes `KernelId`, and add or extend a parity test.
- Check: `cargo build -p grim-backend-cuda`.
- Test: `cargo test -p grim-backend-cuda --lib --no-fail-fast`.
- nvcc is required at runtime for any test that actually launches; the JIT returns a
  clear `Error::Backend` when compilation fails.

# Verification

- Commands: `cargo build -p grim-backend-cuda`,
  `cargo test -p grim-backend-cuda --lib --no-fail-fast`.
- Evidence status: not run for this TLDR; no pass is claimed. Kernel correctness is only
  exercised on a host with a CUDA device and nvcc.

# Child TLDR Index

q_gemm/
    Purpose: Q2_K-Q6_K fused dequant-GEMM source with forward and backward kernels
    TLDR: q_gemm/TLDR.md
