# Purpose

`src/device/` is the `[device]` grouping of the ROCm backend. It defines `RocmDevice`
itself (`roc_device.rs`) and the per-area `impl RocmDevice` blocks, the HIP FFI adapter
(`handles.rs`), rocBLAS/hipBLASLt bindings, hardware probes and arch predicates,
capability profiling, autotune and GEMM tuning, layout helpers, parallel communication,
expert prefetch / EPLB / batch orchestration, and the `attention/`, `compute/`,
`quant/`, `routing/` children. If it launches work on an AMD GPU, the launching code is
under this directory.

# Ownership

Same as the crate: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`. Hardware-specific behavior belongs to
whoever operates the ROCm host.

# Skills

Inherit the crate chain and narrow to the device layer.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- HIP FFI / unsafe
  - Source: `rocm-hip`, `rust-unsafe`
  - Trigger: `handles.rs`, raw pointers, `hipSetDevice`, stream or module caching.
- Kernel launch and dispatch
  - Source: `grim-kernel`, `rocm-kernels`
  - Trigger: new launchers, dispatch heuristics, kernel routing.
- Measurement
  - Source: `rocm-profiling-perf`, `benchmarking`
  - Trigger: performance claims or A/B arms.

# Local Contracts

- **One HIP adapter.** `handles.rs` adapts the `grim-hip-sys` bindings; no other file
  declares HIP symbols.
- **Context pinning.** A context-bound HIP call is preceded by
  `DeviceGuard::set` / `raw_set_device`, or carries a `HIP_GUARD_EXEMPT:` reason
  (`scripts/check-hip-guards.sh`). The thread-local cached current device must stay in
  sync with the real HIP context, otherwise a code object for one GPU can be loaded
  while another is current (`hipModuleLoad` error 209).
- **Construction is context-neutral.** `RocmDevice::try_new(ordinal)` switches to the
  target device for construction and restores the caller's device afterwards. The
  process-wide `HSA_OVERRIDE_GFX_VERSION` decision is anchored to ordinal 0 so probing
  a second GPU cannot change it for the whole process.
- **Arch predicates are total.** `arch.rs` returns the conservative answer - never a
  panic, never the aggressive answer - for unknown or empty arch strings.
- **Probes degrade, never panic.** Failed attribute queries fall back to conservative
  defaults (`max_threads_per_block` 1024, CU count 64); optional libraries are
  `dlopen`ed and reported cleanly when absent.
- **Flat re-export surface.** Every child `mod.rs` re-exports its submodules, so an op
  is reachable as `device::<area>::<method>`; keep one path per op.
- **Threading.** Mutable device state sits behind `Mutex`/`RwLock`/atomics; hot launch
  lookups take read locks. Shared handles document their safety.
- **GPU tests.** `#[ignore]` plus the env gate; tests driving the whole device take
  `gpu_test_lock()`.

# Work Guidance

- Build: `cargo build -p grim-backend-rocm`.
- Unit tests: `cargo test -p grim-backend-rocm --lib` - this tree carries
  `#[cfg(test)]` blocks (attention dispatch selection, routing roundtrips, kernel-time
  accounting, arch predicates).
- GPU tier: `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm -- --ignored` on a ROCm
  GPU.
- Cubecl parity config: `cargo test -p grim-backend-rocm --features parity-tests`.
- Adding an op: HIP source under `src/kernels/`, launcher or trait impl in the matching
  child, re-export from the child `mod.rs`, and from `lib.rs` only when other crates
  need it.
- Debugging: `GRIM_GPU_TARGET` overrides arch detection; `GRIM_WAVEFRONT_SIZE`
  overrides the probe; `GRIM_CAPTURE_STATE_TRACE=1` logs HIP capture state;
  `GRIM_RING_DIAG=1` logs persistent-wave launches;
  `GRIM_ROCBLAS_DETERMINISTIC=1` disables rocBLAS atomics.

# Verification

- `cargo test -p grim-backend-rocm --lib` for the in-crate suite; the GPU tier needs a
  real device (`GRIM_GPU_TEST=1 ... -- --ignored`).
- `scripts/check-hip-guards.sh <base-sha>` for new HIP call sites.
- `cargo fmt --all -- --check` and clippy with `-D warnings`.
- No GPU CI runner exists; run GPU checks locally and record the output. Current
  pass/fail state is not asserted here (unknown in this environment).

# Child TLDR Index

attention/
    Purpose: `AttentionOps` impl, FlashDecoding, paged/tree/sage attention, RoPE-family launchers
    TLDR: attention/TLDR.md

compute/
    Purpose: Core tensor/GEMM/GEMV/elementwise trait impls, kernel-launch infrastructure, small-M policy
    TLDR: compute/TLDR.md

quant/
    Purpose: `QuantOps` impl, per-family dequant GEMMs, GPTQ/AWQ/MXFP paths, WMMA routing
    TLDR: quant/TLDR.md

routing/
    Purpose: MoE routing/dispatch, Charon grouped kernels, arm recorder, Scythe persistent dispatch
    TLDR: routing/TLDR.md
