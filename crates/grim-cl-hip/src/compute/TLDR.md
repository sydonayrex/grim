# Purpose

`src/compute/` is the HIP compute subsystem of `grim-cl-hip`: the server that owns a HIP
context and its streams, the command layer that executes allocations, copies, kernel
launches, and fences, and the storage backends for device and pinned host memory.

- `server.rs` - `HipServer` (`ctx`, `MultiStream<HipStreamBackend>`, utilities); the
  `ComputeServer` implementation and the public entry point (`pub use server::*`).
- `command.rs` - `Command`, which turns server requests into HIP calls on resolved
  streams (memory, copies, kernel registration, task execution).
- `context.rs` - `HipContext` (compiled-module map keyed by `KernelId`, timestamps,
  compilation options, device properties, optional compilation cache) and
  `HipCompiledKernel`; hipRTC compilation lives here.
- `stream.rs` - `Stream` (HIP stream + GPU/pinned memory management + error list + drop
  queue) and `HipStreamBackend` (`EventStreamBackend`).
- `fence.rs` - `Fence`, a `hipEvent_t` used to synchronize outside the server lock.
- `io/` and `storage/` - allocation controllers and `ComputeStorage` implementations.
- `mod.rs` - visibility and the shared `MB` constant. Only `server` and `storage` are
  re-exported publicly; `command`, `context`, `fence`, `io`, and `stream` are
  `pub(crate)`. Do not widen that surface casually.

# Ownership

Same as the crate: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`.

# Skills

Inherit the crate chain (`../../TLDR.md`).

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- HIP / ROCm runtime work
  - Source: `rocm-hip`
  - Trigger: streams, memory management, kernel compilation or launch.
- Unsafe / FFI code
  - Source: `rust-unsafe`, `rust-ffi`
  - Trigger: any `unsafe` block or `Send`/`Sync` impl.

# Local Contracts

- **Visibility is the API.** `mod.rs` exposes `server::*` and `storage::*`; everything
  else stays crate-private. Adding a public item is an API decision, not an incidental
  re-export.
- **HIP calls run serialized.** `HipServer` is accessed one thread at a time through the
  `DeviceHandle`; the server and storage `Send` impls rest on that. `Fence` and
  `GpuResource` document their own conditions (a consumed event; caller-maintained
  stream synchronization). Keep every safety comment accurate if the threading model
  changes.
- **Fence lifetime.** A `Fence` creates a `hipEvent_t`, records it on the stream, and
  destroys it after the wait consumes the value. Its `Send` impl is safe because streams
  are never closed and the event is consumed, not shared.
- **Deferred deallocation.** `GpuStorage::dealloc` only queues an id; `hipFreeAsync`
  runs in `flush` / `perform_deallocations`. Do not free eagerly while kernels may
  still reference the buffer.
- **Binding pointers stay alive.** `PtrBindings` is a ring of `AMD_MAX_BINDINGS` (1024)
  `u64` slots; the registered pointer is what the kernel receives as its binding. Do not
  remove or shrink the ring.
- **Allocate then synchronize.** Every allocation (`hipMallocAsync`,
  `hipHostMallocMapped`) is followed by `hipStreamSynchronize` on the owning stream.
  Keep that pairing.
- **Errors carry context.** HIP failures become `IoError::Unknown` with a captured
  `BackTrace`; do not swallow them or replace them with panics in library paths.
- **Memory is managed per stream.** Each `Stream` owns `MemoryManagement<GpuStorage>`
  and `MemoryManagement<PinnedMemoryStorage>`; the drop queue flushes fences with the
  configured flushing policy.

# Work Guidance

- Build: `cargo build -p grim-cl-hip`
- Test on a HIP host: `cargo test -p grim-cl-hip`
- Trace allocations: build with `--features tracing` (the `tracing` instruments are
  gated on it).
- HIP environment problems: check `hipconfig --version`; RDNA2 needs
  `HSA_OVERRIDE_GFX_VERSION=10.3.0`.
- Change storage: keep the `ComputeStorage` contract (`alloc`, `get`, `dealloc`,
  `flush`) and the `unsafe impl Send` justifications in sync.

# Verification

- `cargo build -p grim-cl-hip`
- `cargo test -p grim-cl-hip` (requires a visible HIP device)
- Evidence status: not run for this TLDR pass; no pass is claimed.

# Child TLDR Index

io/
    Purpose: Pinned-memory allocation controllers for the HIP server
    TLDR: io/TLDR.md

storage/
    Purpose: `ComputeStorage` implementations for device and pinned host memory
    TLDR: storage/TLDR.md
