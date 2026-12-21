# Purpose

`src/compute/storage/` provides the `ComputeStorage` implementations that back
cubecl-runtime's memory management for the HIP server:

- `gpu.rs` - `GpuStorage` / `GpuResource` for HIP device memory (allocated with
  `hipMallocAsync`, freed with `hipFreeAsync`).
- `cpu.rs` - `PinnedMemoryStorage` / `PinnedMemoryResource` for page-locked host memory
  (allocated with `hipHostMallocMapped`, freed with `hipFreeHost`), plus the
  `PINNED_MEMORY_ALIGNMENT` constant.

Both are re-exported publicly from `compute/mod.rs` (`pub use storage::*`).

# Ownership

Same as the crate: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`.

# Skills

Inherit the chain from `../TLDR.md` (compute).

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Unsafe / FFI work
  - Source: `rust-unsafe`, `rust-ffi`
  - Trigger: any change to allocation, pointer handling, or `Send` impls.
- HIP memory behavior
  - Source: `rocm-hip`
  - Trigger: changing allocation flags, streams, or synchronization.

# Local Contracts

- **Allocate, then synchronize.** Both storages call `hipStreamSynchronize` on the
  owning stream right after allocating ("reducing the odds of missing mapped memory
  page"). Keep that pairing.
- **GPU deallocation is deferred.** `GpuStorage::dealloc` only pushes the id;
  `flush` -> `perform_deallocations` calls `hipFreeAsync(ptr, stream)`. Do not free
  eagerly while kernels may still use the buffer.
- **Binding ring must outlive launches.** `PtrBindings` holds `AMD_MAX_BINDINGS` (1024)
  `u64` slots; `get` registers `ptr + offset` and hands the slot address to the kernel as
  its binding. Removing or shrinking the ring risks use-after-free of the binding value.
- **Pinned host alignment is `size_of::<u128>()`.** `PinnedMemoryStorage` reports it
  through `ComputeStorage::alignment()`; the I/O controller relies on the same constant.
- **Pinned flush does not wait.** `PinnedMemoryStorage::flush` is a no-op by design
  ("We don't wait for dealloc").
- **Errors are contextual.** HIP failures become `IoError::Unknown` with a captured
  `BackTrace`; keep the status code in the description.
- **`Send` is conditional.** `GpuStorage` / `PinnedMemoryStorage` rely on the
  `DeviceHandle` serializing server access; `GpuResource` is `Send` only with
  caller-maintained stream synchronization. Keep the safety comments true and do not
  move these handles across threads otherwise.
- **`get` panics on an invalid handle** (`expect`/`unwrap`) - that is a programming
  error, not a recoverable path; do not soften it without changing the trait contract.

# Work Guidance

- Build: `cargo build -p grim-cl-hip`
- Test on a HIP host: `cargo test -p grim-cl-hip`
- Trace allocations: `cargo build -p grim-cl-hip --features tracing`.
- HIP environment problems: check `hipconfig --version`; RDNA2 needs
  `HSA_OVERRIDE_GFX_VERSION=10.3.0`.
- When changing a storage: keep the `ComputeStorage` contract (`alloc`, `get`,
  `dealloc`, `flush`), the stream synchronization, and the safety comments in sync.

# Verification

- `cargo build -p grim-cl-hip`
- `cargo test -p grim-cl-hip` (requires a visible HIP device)
- Evidence status: not run for this TLDR pass; no pass is claimed.

# Child TLDR Index

No child TLDRs.
