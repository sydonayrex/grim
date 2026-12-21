# Purpose

`grim-backend-cuda` is grim's NVIDIA CUDA compatibility backend. It implements the
`grim-tensor` backend trait family (`BackendDevice`, `BackendStorage`, `CoreTensorOps`,
`AttentionOps`, `QuantOps`, `RecurrentOps`, `SamplingOps`, `FusionOps`, `AutogradOps`,
`OptimizerOps`, `CollectiveOps`, `GraphCaptureOps`, `MemoryOps`) on `CudaDevice`, so grim
can run on NVIDIA GPUs instead of the primary ROCm/HIP target. It owns the CUDA device and
stream, the cuBLAS handle, the nvcc-based JIT kernel cache, VRAM storage with a block
reuse pool, capability probing and autotuning, graph capture, FSDP/parallel communication,
and optional NCCL bindings. It sits under the root `TLDR.md` and `crates/TLDR.md`.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim` on GitHub. Default branch `main`; work lands via pull
  requests.

# Skills

Inherit the root chain (`../../TLDR.md`). Resolve skills through the environment's skill
registry; the installed set varies by machine.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- CUDA kernel work
  - Source: `grim-kernel`, `cuda-kernels`, `cuda-kernel-profiling`
  - Trigger: changing kernel source, launch geometry, quantization paths, or perf claims.
- Rust systems code
  - Source: `rust`, `rust-unsafe`, `rust-testing`
  - Trigger: any Rust change; `rust-unsafe` for the FFI and `unsafe impl Send/Sync` code.
- Measurement
  - Source: `benchmarking`
  - Trigger: comparing kernels or claiming speedups.

# Local Contracts

Inherited from the root and not weakened here: Rust edition 2024, MSRV 1.86.0, workspace
lints deny warnings, shared quant formats, verification before completion.

- **Target gating.** The crate must compile on every platform. There is no per-OS `cfg`
  gate: `build.rs` resolves CUDA/ROCm link paths and falls back to a `libcuda.so.1` stub
  when only the stub exists. At runtime an absent device is a clear error -
  `CudaDevice::probe()` returns an empty `Vec` with a stderr diagnostic, and
  `CudaDevice::new` and ops return `Error::Backend` - never UB or a panic.
- **One trait surface.** `lib.rs` re-exports the `grim-tensor` traits; each `device/*.rs`
  implements its trait family for `CudaDevice`. Do not add a parallel public API for an op
  the trait already covers.
- **Typed kernel registry.** Every kernel a launcher can launch is a `KernelId` in
  `kernels/registry.rs`; launch helpers accept only `KernelId`, so a kernel name cannot
  reach the driver unregistered.
- **Shared quantization.** Format constants and codecs live in `grim-quant` /
  `grim-format`; CUDA host dequant dispatches to `grim_quant::dequant_*` and must not fork
  a format. `CudaCaps::SUPPORTED_QUANT_FORMATS` is the explicit capability list - an
  unlisted format is unsupported, not assumed.
- **Pooled device, one stream.** `CudaDevice::new` pools one device per ordinal; launches,
  cuBLAS calls, and captured copies share that device's single blocking stream.
- **JIT requires nvcc.** Kernel source is compiled at runtime by nvcc to PTX and cached
  under `target/grim_cuda_cache`, keyed by source hash and `sm_XY` architecture. The
  optional `nccl` feature adds dynamic NCCL bindings via `libloading`; without it
  collective paths report unavailable.

# Work Guidance

- Check the crate: `cargo build -p grim-backend-cuda`.
- Run the suite: `cargo test -p grim-backend-cuda --no-fail-fast`. Device-dependent tests
  skip when no CUDA device is present; `-- --ignored` adds timing and multi-GPU probes.
- Format and lint: `cargo fmt --all -- --check`;
  `cargo clippy -p grim-backend-cuda --all-targets -- -D warnings`.
- Device ordinal override: `GRIM_CUDA_ORDINAL_OVERRIDE=<n>` (read by `CudaDevice::probe`).
- Fix unused imports/variables instead of adding `#[allow]`; the crate-level clippy
  allows in `lib.rs` cover style lints only.

# Verification

- Commands: `cargo build -p grim-backend-cuda`,
  `cargo test -p grim-backend-cuda --no-fail-fast`, `cargo fmt --all -- --check`,
  `cargo clippy -p grim-backend-cuda --all-targets -- -D warnings`.
- Evidence status: not run for this TLDR; no pass is claimed here. Record command output
  in the PR when you run it. On a host with no CUDA device, device-dependent tests are
  skipped, not passed.

# Child TLDR Index

src/device/
    Purpose: Device abstraction - CudaDevice, handles/stream, cuBLAS, JIT cache, trait impls, comm
    TLDR: src/device/TLDR.md

src/device_tests/
    Purpose: cfg(test) unit tests split by concern
    TLDR: src/device_tests/TLDR.md

src/kernels/
    Purpose: CUDA kernel source units and the typed KernelId registry
    TLDR: src/kernels/TLDR.md

src/memory/
    Purpose: VRAM storage and the device block reuse pool
    TLDR: src/memory/TLDR.md
