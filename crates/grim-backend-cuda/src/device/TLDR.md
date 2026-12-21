# Purpose

`src/device/` is the CUDA device abstraction subsystem. It defines `CudaDevice` and the
CUDA/cuBLAS handles it owns, the JIT module cache, and the per-trait-family
implementations that back the `grim-tensor` backend traits. `lib.rs` declares it as
`pub mod device` and re-exports its public items.

# Ownership

Default for this subtree: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviews and maintains Git) in `sydonayrex/grim`. No narrower owner is stated.

# Skills

Inherit the crate chain (`../../TLDR.md`); nothing here adds a new category.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- CUDA FFI and kernel dispatch
  - Source: `cuda-kernels`, `grim-kernel`
  - Trigger: changing handles, streams, launches, or kernel selection.
- Unsafe Rust
  - Source: `rust-unsafe`
  - Trigger: touching `unsafe extern "C"` calls or `unsafe impl Send/Sync`.
- Tests
  - Source: `rust-testing`
  - Trigger: adding or changing device tests.

# Local Contracts

- **Pooled device.** `CudaDevice::new(ordinal)` returns a clone of one pooled device per
  ordinal (`DEVICE_POOL`). Clones share the owned blocking `CUstream`, the cuBLAS handle
  slot, the graph-capture manager, and the tensor-parallel communicator. Do not create a
  second stream for kernel work.
- **Ordinal pinning.** Driver calls that depend on the current context pin their ordinal
  first. `CudaHandle::synchronize` sets the device, then synchronizes only the owning
  stream (never `cudaDeviceSynchronize`), so it stays legal while another thread captures
  a stream.
- **JIT cache.** `compile_and_load_kernel(src, ordinal)` caches `CUmodule`s by
  `(seahash(source), ordinal)` - a module belongs to the `CUcontext` it was loaded in -
  and publishes PTX atomically under `target/grim_cuda_cache` (`$CARGO_TARGET_DIR` when
  set) as `<hash>.<sm_XY>.ptx`.
- **Kernel names.** Launches resolve a `KernelId` from `kernels/registry.rs`; raw
  `"grim_*"` kernel-name literals in this directory are rejected by a registry test.
- **Storage and shape checks.** Ops downcast to `CudaStorage` and resolve pointers via
  `dev_ptr_or_err`, which returns `Error::Backend` and never panics. `ensure_f32_input`
  rejects non-F32 input because the kernels take `float*`.
- **Capture safety.** `ensure_not_capturing` rejects host-staged work (malloc,
  synchronous memcpy, synchronize) while the stream is being captured.
- **Capability fallback.** `CudaCaps` is probed from the driver; when attribute queries
  fail, `probe_default` supplies Ada-class (`8.9`) defaults. FP8 and block-scaled checks
  are capability predicates, not compile-time assumptions.
- **Module map.** `cuda_device.rs` (device, `BackendDevice`, `ScytheRingOps`);
  `device_compute.rs` (`CoreTensorOps`, `ElementwiseOps`, `SamplingOps`, `FusionOps`,
  `AutogradOps`, `OptimizerOps`); `device_attention.rs` (`AttentionOps`);
  `device_quant.rs` (`QuantOps`, `GpuDequant`); `device_recurrent.rs` (`RecurrentOps`);
  `device_serve.rs` (`CollectiveOps`, `MemoryOps`, `GraphCaptureOps`);
  `device_routing.rs` (inherent MoE routing); `handles.rs` (FFI and `CudaHandle`);
  `cublas.rs`; `jit_cache.rs`; `parallel_comm.rs`.

# Work Guidance

- Build the crate: `cargo build -p grim-backend-cuda`.
- Run this subtree's tests: `cargo test -p grim-backend-cuda --lib`.
- Lint: `cargo clippy -p grim-backend-cuda --all-targets -- -D warnings`.
- Adding an op: implement the `grim-tensor` trait method in the matching `device_*.rs`,
  register any new kernel in `kernels/registry.rs`, and add a parity test under
  `device_tests/`.
- Debugging a missing kernel: the `KernelId` name must exactly match the
  `extern "C" __global__` symbol in its source unit.

# Verification

- Commands: `cargo build -p grim-backend-cuda`, `cargo test -p grim-backend-cuda --lib`,
  `cargo fmt --all -- --check`.
- Evidence status: not run for this TLDR; no pass is claimed. A host without a CUDA device
  skips hardware tests via `dequant_test_device()`.

# Child TLDR Index

No child TLDRs.
