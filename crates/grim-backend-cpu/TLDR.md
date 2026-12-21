# Purpose

`grim-backend-cpu` is the host CPU compute backend and the mathematical reference
implementation for grim. It implements the `grim-tensor` backend traits on `CpuDevice`
and provides the host-side primitives other crates use as their correctness oracle:
scalar/SIMD GEMM, canonical-order attention, strict-mode deterministic kernels, a
seeded RNG for speculative paths, MoE grouped dispatch, host GEMV for offloaded experts,
CPU graph capture/replay, NUMA topology discovery, and the CPU performance gate.

It does not dispatch to GPU devices, parse model containers, or manage batching/KV
allocation - those belong to the backends, `grim-format`, `grim-scheduler` and
`grim-memory`.

# Ownership

Same as the root: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`. No narrower owner is declared for this
crate.

# Skills

Inherit the root chain (`../../TLDR.md`); the baseline is always kept.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust source changes
  - Source: `ponytail`, `rust-testing`
  - Trigger: any code change; tests for the affected module.
- Numerical/attention work
  - Source: `rust`, `benchmarking`
  - Trigger: changing reduction order, attention math, or claiming performance.

# Local Contracts

- **Reference semantics first.** This backend defines "correct" for other backends on
  the same operations. Optimizations must be parity-checked against the scalar path
  (see `tests/cpu_parity_tests.rs`, `tests/canonical_attn_oracle.rs`).
- **GEMM dispatch (§4.1).** `CoreTensorOps::matmul` goes through the scalar
  `gemm_b_transposed`. `gemm_dispatch` (M=1 GEMV first, then
  `matrixmultiply::sgemm`) is reached from `quantized_matmul` and the MoE dispatcher.
  The hand-written AVX2 intrinsics in `simd_gemm.rs` (`gemm_f32_simd`,
  `gemm_f32_lora_fused`) are exported but not wired into any op - do not assume they
  run in production.
- **Feature split.** `default = ["oxiblas"]` enables `matrixmultiply` (pure-Rust SIMD
  SGEMM/DGEMM, no Fortran/LAPACK). `--no-default-features` falls back to the scalar GEMM
  loop - keep both paths compiling and correct.
- **ISA probing, not assumption.** `CpuIsa` detects `avx2`, `avx512vl/dq/vnni/bf16`,
  `sve`, etc.; dispatch reads it. There is no AVX-512 kernel in this crate or in
  `grim-quant` yet - only the probe exists.
- **Quant formats are shared.** Packed quant GEMMs and codecs live in `grim-quant`;
  `dequant_row` here must match ROCm kernel numerics for `.grim` mixed-bitwidth, row
  scale, backup layers and outlier merges.
- **Determinism is a mode.** `strict_kernels` provides fixed-order primitives for
  `grim_core::DeterminismMode::Strict`; `DeterministicRng` is a SplitMix64 stream that
  is bit-stable across toolchains. Do not introduce unordered or rayon-split reductions
  into a strict path.
- **Canonical attention is bit-identical by construction.** Keys are chunked at
  `CANONICAL_CHUNK = 1024` and tiled at `CANONICAL_TILE = 32`; chunk partials `(m, l, O)`
  merge strictly in ascending chunk index so decode, k-token verify and batched prefill
  agree to 0 ULP. Changing the merge order or chunk size breaks that contract.
- **Graph capture** is per-device state (`CpuGraphRegistry`, `CpuCapturedGraph`) with
  zero-allocation replay; keep it out of global statics.
- **Perf gate.** `PerfGate` mirrors the ROCm gate: same five types and `fails_ci()`
  contract, JSON round-trip, but measures nanoseconds per call keyed by `CpuCacheKey`.
  A dispatch-tier performance claim must be backed by a baseline entry, not an anecdote.
- **NUMA is a contract for placement.** `CpuNumaTopology` / `CpuNumaPool` own core
  affinity mapping; MoE worker pools and offload paths must respect the discovered
  topology instead of pinning blindly.

# Work Guidance

- Build: `cargo build -p grim-backend-cpu`; scalar path:
  `cargo check -p grim-backend-cpu --no-default-features`.
- Tests: `cargo test -p grim-backend-cpu --no-fail-fast`; single target:
  `cargo test -p grim-backend-cpu --test cpu_parity_tests`.
- When changing a kernel, run the parity/oracle tests plus the strict-mode and canonical
  attention tests; when changing dispatch, run the perf gate against a recorded baseline.
- Warnings are errors via `[workspace.lints]`; fix them instead of adding `#[allow]`.
- Commit style: Conventional Commits; one PR per issue.

# Verification

- `cargo build -p grim-backend-cpu`
- `cargo test -p grim-backend-cpu --no-fail-fast` (integration targets include
  `canonical_attn_oracle`, `cpu_hardware_tests`, `cpu_parity_tests`, `gemv`,
  `inference_trace`, `kda_batched_reference`, `merge_bolt_on`, `path_trace_scalar_helpers`,
  `rerope_golden`)
- Evidence status: no build or test run was performed for this TLDR revision; the
  commands above are the gates to run. Do not claim them green without a recorded run.

# Child TLDR Index

No child TLDRs. Every file under `src/` and `tests/` is covered by this document.
