# Purpose

`q_gemm` holds `Q_GEMM_SOURCE`, the CUDA C++ translation unit for GGUF K-quant fused
dequantization GEMM. It provides one dequant helper per format plus a macro that emits a
forward and a backward kernel for each, so quantized weights are dequantized inside the
GEMM loop instead of being materialized.

# Ownership

Default for this subtree: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviews and maintains Git) in `sydonayrex/grim`. No narrower owner is stated.

# Skills

Inherit the crate chain (`../../../TLDR.md`).

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- K-quant / CUDA kernel work
  - Source: `cuda-kernels`, `grim-kernel`
  - Trigger: changing block layouts, dequant math, or kernel signatures.
- Rust unsafe / FFI
  - Source: `rust-unsafe`
  - Trigger: changing how raw pointers are passed into the kernels or the launch code.

# Local Contracts

- **Super-block layouts** (256 elements each): Q2_K 84 bytes (`d`, `dmin`, `sc[8]`,
  `m[8]`, `qs[64]`); Q3_K 110 bytes (`hmask[32]`, `qs[64]`, `scales[12]`, `d` at offset
  108); Q4_K 144 bytes (`d`, `dmin`, `scales[12]`, `qs[128]`); Q5_K 176 bytes (Q4_K layout
  plus `qh[32]` at 144); Q6_K 210 bytes (`ql[128]`, `qh[64]`, `scales[16]`, `d` at 208).
  These must match the `grim-quant` codecs.
- **`K` is a multiple of 256.** The kernels compute `bpr = K / 256` and index whole
  super-blocks; there is no partial-block path.
- **`B` layout.** `B` is packed weights addressed per output column:
  `rowB = B + col * bpr * BLOCK_BYTES`, so each of the `N` rows holds `K/256`
  super-blocks.
- **Emitted kernels.** `GRIM_KQUANT_FWD(name, fn, bytes)` emits
  `grim_fused_dequant_gemm_<name>` over `M*N` threads; `GRIM_KQUANT_BWD` emits
  `grim_fused_dequant_backward_gemm_<name>` over `M*K`. Instantiations: q2k, q3k, q4k,
  q5k, q6k for both directions.
- **Registry coverage.** `KernelId` registers `FUSED_DEQUANT_GEMM_Q4K`, `_Q5K`, and
  `_Q6K` from this unit, and `device_quant.rs` maps those three formats to them. The
  q2k/q3k instantiations have no `KernelId` entry today; do not describe them as
  launchable.
- **Self-contained FP16 conversion.** The TU uses its own `q_fp16_to_float` helper
  instead of half-precision intrinsics.

# Work Guidance

- Changing a layout: update the dequant helper and the matching `grim-quant` codec
  together, then run the quant parity tests.
- Build: `cargo build -p grim-backend-cuda`; test:
  `cargo test -p grim-backend-cuda --lib --no-fail-fast` (quantized matmul tests skip
  without a device).
- nvcc must be available on the host; a kernel compile error surfaces at first launch,
  not at `cargo build`.
- Adding a format: add the helper, instantiate the macro, register a `KernelId`, and map
  the format in `device_quant.rs`.

# Verification

- Commands: `cargo build -p grim-backend-cuda`,
  `cargo test -p grim-backend-cuda --lib --no-fail-fast`.
- Evidence status: not run for this TLDR; no pass is claimed. Correctness is only
  exercised on a host with a CUDA device and nvcc.

# Child TLDR Index

No child TLDRs.
