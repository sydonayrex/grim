# Purpose

`src/compute/io/` is the host-side I/O support layer for the HIP compute server. It
currently contains `controller.rs`, which defines `PinnedMemoryManagedAllocController`:
the bridge between cubecl-runtime's allocator (`ManagedMemoryBinding`,
`AllocationController`) and grim-cl-hip's pinned host memory (`PinnedMemoryResource`
from `../storage/cpu.rs`).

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
  - Trigger: the `memory` / `memory_mut` unsafe methods.
- HIP memory behavior
  - Source: `rocm-hip`
  - Trigger: changing how pinned memory is allocated or released.

# Local Contracts

- **The binding outlives the controller.** `PinnedMemoryManagedAllocController` stores
  `_binding: ManagedMemoryBinding` solely to keep the allocation alive until the
  controller is dropped. Never drop or replace it early; deallocation is tied to it.
- **Alignment and property are fixed.** `alloc_align()` returns `PINNED_MEMORY_ALIGNMENT`
  (the size of `u128`) and `property()` returns `AllocationProperty::Pinned`.
- **Unsafe slice contract.** `memory()` / `memory_mut()` assume the pointer is valid
  while the binding is alive, the allocation is exactly `resource.size` bytes, and
  `MaybeUninit<u8>` has the same layout as `u8`. Callers of `memory_mut()` must only
  write initialized data.
- **No HIP calls here.** Allocation and freeing live in `../storage/cpu.rs`; this layer
  only exposes the allocation to the runtime.

# Work Guidance

- Build: `cargo build -p grim-cl-hip`
- Test on a HIP host: `cargo test -p grim-cl-hip`
- Add a controller: keep the binding field, the alignment/property answers, and the
  safety comments consistent with the allocation it wraps.

# Verification

- `cargo build -p grim-cl-hip`
- `cargo test -p grim-cl-hip` (requires a visible HIP device)
- Evidence status: not run for this TLDR pass; no pass is claimed.

# Child TLDR Index

No child TLDRs.
