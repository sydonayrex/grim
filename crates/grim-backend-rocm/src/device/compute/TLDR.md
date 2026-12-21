# Purpose

`src/device/compute/` is the core compute surface of `RocmDevice`. It holds the
trait-required impl blocks for `CoreTensorOps`, `ElementwiseOps`, `FusionOps`,
`AutogradOps`, `OptimizerOps`, and `SamplingOps`; the GEMM dispatch (rocBLAS,
hipBLASLt, WMMA, FP8 RDNA4, split-K, stream-K) and the GEMV zoo (VOP3 `dot4`/`dot2`/
`dot8`, fp32); fused layer ops and fused-weight blobs (`FusedQkvWeights`,
`FusedGateUpWeights`, `FusedGateUpQ4KWeights`); kernel-launch infrastructure (JIT cache
access, autotune persistence, stream plumbing, reductions, route counters); the small-M
policy; the measured GEMV dispatch table; the M_cut sweep; GLA/GDN launchers; and Xing
graph-step ops.

# Ownership

Same as the crate: grim development team (`Dev Team`; `Senior Dev` reviewer / Git
maintainer) in `sydonayrex/grim`.

# Skills

Inherit the crate chain and narrow.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Compute kernel and dispatch work
  - Source: `grim-kernel`, `rocm-kernels`
  - Trigger: GEMM/GEMV launchers, dispatch heuristics, fused ops.
- Rust unsafe
  - Source: `rust-unsafe`
  - Trigger: raw device pointers and HIP launch argument lists.
- Measurement
  - Source: `rocm-profiling-perf`, `benchmarking`
  - Trigger: choosing an arm or claiming a speedup.
- Linear attention / GDQA
  - Source: `gdl-grave-linear-attention`
  - Trigger: GLA/GDN launchers and their math.

# Local Contracts

- **Every launch is accountable.** Launches record a route with
  `record_kernel_route(entry)`. hipBLASLt has no HIP entry name, so it records the
  synthetic `BLASLT_ROUTE = "blaslt_external"`; a journey test can then assert
  `route(<kernel>) > 0` and `route(BLASLT_ROUTE) == 0` to prove the kernel ran rather
  than silently falling back. `kernel_route_snapshot`, `kernel_times_snapshot`,
  `rocm_kernel_route_counter`, and `reset_kernel_route_counters` are re-exported at
  the crate root for `tests/`.
- **Capture-safe launchers allocate nothing.** `matmul_op_into` writes into a
  caller-provided `out`; the GLA `_into` variants take `out` plus in-place `state`.
  Stable pointers across replays are required for HIP graph capture.
- **Host-validated dims.** GLA validates `dk == 64`, `dv == 64`, `heads >= 1` and
  returns a clean backend error for anything else - never a silent wrong-math launch.
- **Small-M policy is not latched.** `small_m_policy` reads the installed
  `SmallMPolicy` thread-local handle first and falls back to the documented `GRIM_*`
  env vars; tests and per-model handles can change it between calls.
- **GEMV table is default-OFF.** With `GRIM_ASTRUM_GEMV_TABLE` unset/unloadable, or on
  any lookup miss, dispatch returns `GemvVariant::Plain`, so default behavior is
  bit-identical to the heuristics.
- **M_cut sweep is one arm per process.** Its env flags are `OnceLock`-latched; A/B
  runs happen in two child processes (`grim tune --small-m`).
- **Fused blob layout.** Blobs are row-concatenated quantized weights; the offset
  accessors (`gb_offset`, `gw_offset`, `gf_offset`, `gate_offsets`) define the slicing
  contract for Q/K/V/gate outputs.
- **Quant formats are shared.** Dispatch on `grim-quant` / `grim-format` types; do not
  fork format constants.

# Work Guidance

- Build: `cargo build -p grim-backend-rocm`.
- Unit tests: `cargo test -p grim-backend-rocm --lib`.
- GPU tier: `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm -- --ignored`.
- Offline GEMM tuning: `examples/tune_gemm.rs`; the small-M sweep:
  `grim tune --small-m` (two child processes, merged samples).
- Bench targets live in the crate's `benches/` (`wave_*_ab`, `dot4_*`, `wmma_*`,
  `phase5_dispatch_ab`, ...) and share `tests/common/mod.rs` timing helpers.
- Debugging: `GRIM_KERNEL_TIMES=1` per-kernel timings;
  `GRIM_CAPTURE_STATE_TRACE=1` logs HIP capture status; `GRIM_ALLOC_TRACE=1` logs
  allocation/launch traces; `GRIM_JIT_DUMP=<dir>` dumps the exact hipRTC source.
- Adding an op: kernel source under `src/kernels/`, launcher here, record its route,
  re-export in `mod.rs`, and add a CPU-oracle parity case.

# Verification

- `cargo test -p grim-backend-rocm --lib` for the in-crate tests.
- GPU kernels need the GPU tier above on a ROCm box; there is no GPU CI runner, so
  record local output. Current pass/fail state is not asserted here (unknown in this
  environment).
- `cargo fmt --all -- --check` and clippy with `-D warnings`.

# Child TLDR Index

No child TLDRs.
