# Purpose

`src/memory/` is the device-memory subsystem of `grim-backend-rocm`. `storage.rs` holds
`RocmStorage` (the backend's owning `BackendStorage` implementation), allocation,
upload/download/copy paths, and capture-scratch hooks; `view.rs` adds the non-owning
`RocmStorageView`. Around them: `allocator.rs` (`RocmCachingAllocator`), `pool.rs`
(`DeviceScratchPool`), `pinned.rs`/`hugepage.rs` (host staging), `vmm_slab.rs` (elastic
slab backend), `budget.rs` (managed-memory policy), `ledger.rs`/`fault.rs`/`faultlog.rs`
(ledger and KMD fault attribution), and `vram_ledger.rs` (per-card VRAM accounting).

# Ownership

- Default for this subtree: grim development team (Multica squad `Dev Team`; `Senior Dev`
  reviewer and Git maintainer) in `sydonayrex/grim`. No narrower owner is declared here.

# Skills

Inherit the root chain; resolve names through the environment registry.

- Baseline (always): `verification-before-completion`, `honesty`, `requirements-clarity`.
- HIP memory APIs: `rocm-hip` - any `hipMalloc`/`hipFree`/`hipMemcpy`/managed-memory/VMM
  change.
- Raw pointers and FFI ownership: `rust-unsafe` - `unsafe impl Send/Sync`, raw device
  pointers, `Drop` freeing logic.
- Error paths and tests: `rust-errors` for allocation failures and HIP status conversion
  (must return `Result`, not panic); `rust-testing`, `unit-testing` for test changes.

# Local Contracts

- **Device-context discipline (WI-M1).** HIP allocates, frees, copies, and maps in the
  calling thread's current device context. Every such call in this tree is wrapped in
  `DeviceGuard::set(ordinal)`; new code must do the same. `RocmPinnedBuffer::alloc_on` is
  the required constructor for new pinned allocations - bare `alloc` can land on a foreign
  context and page-fault later.
- **One owner per allocation.** `RocmStorage` owns its `device_ptr` and frees it on `Drop`
  (managed -> `hipFree`; pooled -> `allocator.free`). `alias: true` and the `released` flag
  suppress that free. `RocmStorageView` has no `Drop` and never frees; it keeps the parent
  alive through `_parent: Arc<dyn BackendStorage>` and adds a byte offset to the pointer.
  Never build a mid-allocation pointer in a bare `RocmStorage`.
- **Allocation failure is a `Result`.** `RocmStorage::alloc_gpu` returns
  `Error::Backend` on failure. Managed fallback after a VRAM failure is denied by default:
  it happens only when `GRIM_ROCM_MANAGED_FALLBACK` is `allow|1|true|on`.
- **Allocator.** Pooling is opt-in (`GRIM_ALLOC_POOL=1`). The default serves exact-size,
  256-byte-aligned blocks, with allocations <= 4 MiB sub-allocated from 128 MiB slabs at
  4 KiB granularity and recycled. Pooled entries carry a fence event recorded at free
  time; reuse waits on it (cross-stream safety). Cap: `GRIM_ALLOC_POOL_CAP_BYTES`
  (documented default total VRAM / 6); `GRIM_ALLOC_AUDIT=1` enables the live-set audit.
- **Managed-memory policy.** `GRIM_ROCM_MANAGED_ALLOCATIONS` = `1|true|always` forces the
  host-backed tier, `auto` decides from free/total VRAM vs `GRIM_ROCM_VRAM_BUDGET_BYTES`
  (default 90% of total, 64 MiB driver cushion), anything else is off. Every fallback is
  counted (`managed_fallback_count` / `managed_fallback_bytes`) and warns once per process.
- **Ledger and faults.** Real allocation paths register in `memory::ledger` and deregister
  on release, so the ledger describes live VRAM. `attribute` classifies an address as
  `Owned`, `WrongDevice`, `Ambiguous`, or `Unowned`. `fault::HsaMemoryAccessFault` mirrors
  the KMD layout (guarded by a size/align test); its `NodeId` is an H-NUMA node, not a grim
  ordinal - the mapping is injected and an unmapped node is an explicit error. `faultlog`
  parses the kernel ring buffer and is deliberately tolerant of kernel-version format
  changes.
- **Scratch pool.** `DeviceScratchPool` buckets by (power-of-two size >= 256, alignment);
  it tries `hipMalloc` then `hipMallocManaged` when VRAM is exhausted; `Drop` synchronizes
  the device before freeing cached pointers.
- **VMM slab.** `RocmVmmSlabBackend` reserves one stable GPU virtual address and maps/
  unmaps physical handles on demand (`hipMemCreate`/`hipMemMap`/`hipMemUnmap`/
  `hipMemRelease`), so pointers baked into captured graphs stay valid. It implements
  `grim_memory::elastic_slab::PhysicalSlabBackend`.
- **Capture scratch.** `capture_scratch_arm` / `capture_scratch_disarm` bracket graph
  capture: while armed, allocations carve aliases from a pre-allocated arena and must not
  hit the caching allocator (an in-bracket `hipMalloc` poisons the graph).
  `GRIM_CAPTURE_SCRATCH_STRICT` (`=0` disables) enforces strict carving.
- **Host pinning.** `HugePagePinnedBuffer` uses 2 MiB-aligned `mmap` with `MAP_HUGETLB` when
  available and registers the pages with HIP; `GRIM_THP_GUARD` / `GRIM_UMA_UNPINNED` affect
  the decision helpers.
- **Tests.** GPU bodies gate on `GRIM_GPU_TEST` (aliases `GRIM_RUN_GPU_TESTS`,
  `GRIM_RUN_GPU_TEST`) and take `gpu_test_lock()` before driving the device.

# Work Guidance

- Build and narrow memory tests: `cargo build -p grim-backend-rocm`;
  `cargo test -p grim-backend-rocm --lib memory`.
- GPU tier (local ROCm box): `GRIM_RUN_GPU_TESTS=1 GRIM_GPU_TEST=1 cargo test -p
  grim-backend-rocm --no-fail-fast -- --ignored`.
- Allocation debugging: `GRIM_ALLOC_AUDIT=1` (double-free/aliasing audit),
  `GRIM_ALLOC_TRACE=1` (per-allocation trace), `GRIM_ALLOC_POOL=1` (opt into pooling),
  `GRIM_POISON_ALLOC` (poisoned allocations).
- Fault debugging: `GRIM_FAULT_PROBE`, `GRIM_FAULTLOG_LIVE=1`; dump the live ledger with
  `memory::ledger::dump_to_file`. Context-drift cases: `cargo test -p grim-backend-rocm
  --lib context_drift` (device cases need >= 2 GPUs).
- Local coverage (not a CI gate): `crates/grim-backend-rocm/scripts/coverage-rocm.sh`.

# Verification

- `cargo build -p grim-backend-rocm` and `cargo fmt --all -- --check`
- `cargo test -p grim-backend-rocm --lib memory`
- Evidence status: not run for this TLDR pass (documentation-only change). No memory test
  result is claimed; the runner contract is the one documented in the crate's
  `tests/README.md`.

# Child TLDR Index

No child TLDRs.
