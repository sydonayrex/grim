# Purpose

`src/kernels/` is the HIP kernel source layer of `grim-backend-rocm`: a flat tree of
kernel-family modules (roughly 90k lines). Each module embeds its HIP C++ as a Rust string
literal (`KERNEL_SOURCE`, `*_KERNEL_SOURCE`, or a generator such as
`quant_kernel_source()` / `mmq_rdna_source()`) alongside any launch helpers and tests for
that family; most launchers live under `src/device/{attention,compute,quant,routing}`. The
directory also owns the aggregate-TU assembly (`source_asm.rs`), the shared `__device__`
preamble (`shared_device_fns.rs`), the on-disk `.hsaco` cache (`jit_cache.rs`), and launch
geometry/tile selection (`tile_geometry.rs`, `tile_picker.rs`). Rust owns dispatch,
argument marshalling and cache plumbing; the numerical work lives in the HIP strings.

# Ownership

- Default for this subtree: grim development team in `sydonayrex/grim`, default branch `main`, work via pull
  requests. No narrower owner is declared here.

# Skills

Inherit the root chain; resolve names through the environment registry.

- Baseline (always): `verification-before-completion`, `honesty`, `requirements-clarity`.
- HIP / GPU kernel work: `grim-kernel`, `rocm-hip`, `rocm-kernels` - editing kernel
  source literals, dispatch, quantization formats, or launch code.
- Performance claims: `rocm-profiling-perf`, `benchmarking` - any statement that a kernel
  is faster/slower; numbers need a same-session measured comparison (root contract).
- Rust systems code: `rust`, `rust-errors`, `rust-unsafe`, `rust-testing` - any Rust
  change here (always `rust-unsafe` for unsafe launch/FFI code), and kernel parity tests.

# Local Contracts

- **Plain HIP functions, no C++ templates.** Kernels are ordinary `extern "C" __global__`
  functions. This is a root owner rule and is currently true of the whole tree (no
  `template<` appears under `kernels/`).
- **Every kernel must be in the aggregate TU.** `source_asm::compute_kernel_source()`
  concatenates each module's source into one TU that hipRTC compiles once at runtime.
  Launch resolution goes through `hipModuleGetFunction` against that TU, so a kernel that
  is not appended fails at first use with `hipModuleGetFunction` error 500. Appending is not
  optional just because the module compiles.
- **Order in the TU is load-bearing.** `shared_device_fns::KERNEL_SOURCE` is pushed first;
  a module may only be pushed after the definitions it reuses, and new kernels that reuse
  earlier helpers are appended at the END (see `source_asm.rs` comments).
- **Shared `__device__` symbols are defined exactly once.** The `source_asm_self_tests`
  guard this (`kernel_source_has_no_duplicate_device_fn_definitions`) plus the Nutcracker
  constants; a duplicate otherwise surfaces only as a hipRTC error on whichever model
  happens to need it.
- **Hardware specialization is macro-based.** `compute_kernel_source_with_spec` appends
  `#define`s from `HardwareSpec` + `TileConfig`: `GRIM_WAVEFRONT_SIZE`, `GRIM_MAX_LDS_BYTES`,
  `GRIM_CU_COUNT`, `GRIM_BLOCK_M/N/K`, `GRIM_SPLIT_K`, `GRIM_GRID_STRIDE_M/N`,
  `GRIM_DEVICE_ID`, `GRIM_NUM_DEVICES`, `GRIM_LDS_DOUBLE_BUFFER`, `GRIM_SCHED_GROUP_BARRIER`.
- **HSACO cache keys are exact.** `JitCacheKey` = (entry, GPU target, hardware fingerprint,
  source hash). For the shared TU the cache reuses one `.hsaco` per `(arch_suffix,
  toolchain, source_hash)` with a `.lowered` sidecar for the mangled kernel name; a rotated
  toolchain, changed source, or missing sidecar is a miss - never a stale binary.
  Directory precedence: `GRIM_HSACO_CACHE_DIR` -> `$XDG_CACHE_HOME/grim/hsaco_cache` ->
  `$HOME/.cache/grim/hsaco_cache` -> `<tmp>/grim_hsaco_cache`.
- **Feature gates:** `default` = `jit-hw-adaptive`, `q2k`, `q3k`, `q4k`, `q5k`, `q6k`.
  The K-quant gates must ship enabled because dispatch routes to their fused GEMM kernels
  unconditionally (a non-default build crashes Q4_K/Q6_K/Q2_K/Q3_K models at first
  forward). `parity-tests`/`cubecl` are test-only umbrellas - never in a release build;
  `gpu-test-shims` widens test-only API; `training` gates Charon MoE backward sources.
- **Arch guards live inside the source strings** (`#if defined(__gfx1100__) ...`). Keep a
  compilable fallback: the crate must build on every platform even where hipRTC never runs.
- **Quant formats are shared.** Byte layouts and constants come from `grim-quant` /
  `grim-format`; kernels mirror them and tests assert no drift (e.g. Nutcracker constants).
  Do not fork a format constant here.
- **Geometry helpers change order, not arithmetic.** `swizzle_tile` only reorders CTA ids
  (L2 reuse); `align_k_to_superblock` only rounds K tiles for the K-quant families.

# Work Guidance

- Build and CPU-only tests: `cargo build -p grim-backend-rocm`;
  `cargo test -p grim-backend-rocm --lib` (see `tests/README.md`).
- GPU tier (local ROCm box): `GRIM_RUN_GPU_TESTS=1 GRIM_GPU_TEST=1 cargo test -p
  grim-backend-rocm --no-fail-fast -- --ignored`.
- Run one kernel area: `cargo test -p grim-backend-rocm --lib kernels::source_asm` or
  `cargo test -p grim-backend-rocm --test <target>` (`-- --list` shows targets).
- `hiprtcCompileProgram failed`: set the arch explicitly (`export GRIM_GPU_TARGET=gfx1201`)
  per `docs/troubleshooting.md`; delete stale `.hsaco` files from the cache dir.
- Conditionally appended sources: `GRIM_IQ_MMQ_PREFILL=1` (MMQ engine), `GRIM_GDN_*` (GDN
  prefill variants). The default TU must stay lean and unchanged.
- Local coverage (not a CI gate): `crates/grim-backend-rocm/scripts/coverage-rocm.sh`.
  Commit style: Conventional Commits; one PR per issue.

# Verification

- `cargo build -p grim-backend-rocm` and `cargo fmt --all -- --check`
- `cargo test -p grim-backend-rocm --lib`
- GPU tier: `GRIM_RUN_GPU_TESTS=1 GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm
  --no-fail-fast -- --ignored`
- Source-assembly guard: `cargo test -p grim-backend-rocm --lib source_asm`.
- Evidence status: not run for this TLDR pass (documentation-only change). The runner
  contract is in `crates/grim-backend-rocm/tests/README.md`; no kernel test result is
  claimed here, and GPU evidence must be recorded per the root "Numbers before claims"
  contract.

# Child TLDR Index

No child TLDRs.

# Needs determination (2026-12-23 audit)

These modules are gated, opt-in, or launched but never A/B-measured in
`docs/benchmarks/`. Keep-vs-archive is UNDECIDED; do not delete without an
owner decision. Some of these lanes are required if the Bonsai 2.5 ternary 27B
model lands in `models/`. Determine by measuring (A/B record per
`docs/benchmarks/TEMPLATE.md`) or when that model lands:

- `synth_g1.rs` — `GRIM_SYNTH_G1` opt-in, never promoted, G3 launcher has no callers.
- `scythe_persistent.rs` / `task_ring.rs` — `GRIM_SCYTHE_RING` / `GRIM_TASK_RING`
  opt-in; benches exist but no docs/benchmarks record; task_ring not wired into
  production decode.
- `grey_rook.rs` / `ice_raven.rs` — `GRIM_MOE_GREYROOK_QWEN4` FP8-WMMA MoE
  experiments (gfx12-only), occupancy-measured only.
- `sage_attention.rs` — launched, never A/B'd vs the paged default.
- `rwkv.rs` / `selective_scan.rs` / `cross_attention.rs` — recurrent-model
  lanes (2026-09 vintage, no bench records); keep if those model families
  remain buildable.

Archived 2026-12-23 to `old/kernels/rocm/`: `prefill_compact.rs` (orphan,
never compiled), `ptq1_0_gemm.rs`, `rmsnorm_quant.rs` (i8 entry;
production q81_dual sources live in `compute_kernels.rs`), `rho_microbench.rs`
(+ its launcher, re-export, benches, Cargo bin), and the HIP half of
`blend_kv_rope.rs` (kept: `blend_kv_rope_full_gpu.rs`; the module retains the
CPU oracle used by tests).
