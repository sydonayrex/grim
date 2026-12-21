# Purpose

`src/memory/` owns CUDA VRAM allocation. `storage.rs` defines `CudaStorage`, the
`BackendStorage` implementation, and a process-global block reuse pool so repeated
allocate/free cycles do not pay `cudaMalloc` every time. `mod.rs` re-exports
`CudaStorage`.

# Ownership

Default for this subtree: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviews and maintains Git) in `sydonayrex/grim`. No narrower owner is stated.

# Skills

Inherit the crate chain (`../../TLDR.md`).

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Unsafe memory handling
  - Source: `rust-unsafe`, `rust-memory-optimization`
  - Trigger: changing the pool, `Drop`, or raw pointer lifetime logic.
- CUDA runtime calls
  - Source: `cuda-kernels`
  - Trigger: changing `cudaMalloc`/`cudaFree`/`cudaMemcpy` usage.

# Local Contracts

- **Pool cap.** `MAX_CACHED_BYTES_PER_ORDINAL` is 512 MiB per GPU; freed blocks past the
  cap go back to the driver, so a long-running process cannot hoard VRAM.
- **Exact-size reuse.** Blocks are keyed by `(ordinal, bytes)`; a request never takes a
  block of another size. Reuse prefers the most recently freed block; eviction pops the
  oldest block of the size class holding the most bytes (a per-class FIFO approximation
  of LRU).
- **Drop recycles.** `CudaStorage::drop` returns its block to the pool and releases only
  evicted or oversized blocks. Never `cudaFree` a storage's block manually on an error
  path - the storage still owns it.
- **Release outside the lock.** `cudaFree` synchronizes with pending work and runs only
  after the pool mutex is dropped (`release_blocks`).
- **Stream ordering.** Reuse is unsynchronized because all work is issued on the device's
  single blocking stream. A caller using a private non-blocking stream must synchronize
  it before dropping storages it used.
- **Malloc retry.** On `cudaMalloc` failure the ordinal's cache is drained and the
  allocation retried once before returning `Error::Backend`.
- **Public escape hatch.** `trim_device_cache()` returns every cached block to the
  driver; live tensors are unaffected.
- **Quantized readback.** `to_cpu_vec_f32` tries on-device dequant first, then host
  dequant through `grim_quant::dequant_*`. Storage with no CUDA route returns
  `Error::Unimplemented` with a named reason (for example Fp8Blocked16, GreyRaven,
  ForestRaven INT8, Prism PQ2_0, ResidualPacked, GroupInt) instead of serving wrong
  weights.
- **No null dereference.** Methods that need a device pointer return `Error::Backend`
  when it is absent; `fill_zeroes` is a no-op only for an already-empty buffer.

# Work Guidance

- Change the pool: keep the 512 MiB cap, exact-size matching, and the "free outside the
  mutex" rule; add a device-basics test for reuse and trimming.
- Check: `cargo build -p grim-backend-cuda`.
- Test: `cargo test -p grim-backend-cuda --lib --no-fail-fast` (pool tests skip without a
  device; the two-GPU reuse test is `#[ignore]`).
- Lint: `cargo clippy -p grim-backend-cuda --all-targets -- -D warnings`.

# Verification

- Commands: `cargo build -p grim-backend-cuda`,
  `cargo test -p grim-backend-cuda --lib --no-fail-fast`.
- Evidence status: not run for this TLDR; no pass is claimed. A host without a CUDA
  device skips the hardware-dependent pool tests.

# Child TLDR Index

No child TLDRs.
