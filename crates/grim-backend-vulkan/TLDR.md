# Purpose

`grim-backend-vulkan` is grim's Vulkan 1.1 compute compatibility backend. It implements
the `grim-tensor` backend traits on `VulkanDevice` so grim can run on any Vulkan GPU
(AMD, NVIDIA, Intel, mobile) instead of the primary ROCm/HIP target. It owns the global
Vulkan context, hand-written Vulkan FFI, the GLSL compute kernels compiled to SPIR-V at
build time, buffer storage, capability probing, autotuning, 2 MB huge-page staging,
collectives, graph capture, and FSDP helpers.

# Ownership

- Maintained by the grim development team.
- Repository: `sydonayrex/grim` on GitHub. Default branch `main`; work lands via pull
  requests.

# Skills

Inherit the root chain (`../../TLDR.md`). Resolve skills through the environment's
registry; the installed set varies by machine.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Vulkan / GPU work
  - Source: `vulkan`, `vulkan-compute`, `grim-kernel`
  - Trigger: changing the context, shaders, dispatch, or capability gates.
- Rust systems code
  - Source: `rust`, `rust-unsafe`
  - Trigger: any Rust change; `rust-unsafe` for the FFI and `unsafe impl Send/Sync`.
- Tests
  - Source: `rust-testing`
  - Trigger: adding or changing parity tests.
- Measurement
  - Source: `benchmarking`
  - Trigger: claiming a performance change.

# Local Contracts

Inherited from the root and not weakened here: edition 2024, MSRV 1.86.0, workspace lints
deny warnings, backend gating, shared quant formats, verification before completion.

- **Target gating.** The crate must compile on every platform; there is no per-OS `cfg`
  gate. `build.rs` emits `-lvulkan` only when it finds libvulkan in its search paths. At
  runtime an absent device is a clear error: `VulkanContext::init` returns
  `Error::Backend`, `global_context()` yields `None`, ops return
  `Error::Backend("Vulkan context uninitialized")`, and `VulkanDevice::probe()` returns an
  empty `Vec` - never UB or a panic.
- **Build-time SPIR-V.** `build.rs` compiles every `kernels/*.comp` with
  `glslangValidator` (override with `GLSLANG_VALIDATOR`) targeting `vulkan1.1` and embeds
  the blobs via `include_bytes!`. A missing compiler is a hard build error unless the
  `headless` feature or `GRIM_VULKAN_HEADLESS=1` is set; headless embeds empty stubs that
  cannot run kernels.
- **Single global context.** `GLOBAL_CONTEXT` is a `lazy_static Mutex<Option<VulkanContext>>`.
  Init sets `VK_LOADER_LAYERS_DISABLE=~all~` unless already set, prefers a discrete GPU,
  and rejects `VK_PHYSICAL_DEVICE_TYPE_CPU`. A failed init is retried once through
  `global_context()` / `reset_global_context()`, then stays `None`.
- **Hand-written FFI.** `ffi.rs` declares Vulkan types and `unsafe extern "C"` functions
  directly; no Vulkan wrapper crate is used.
- **Synchronous dispatch.** `run_compute_shader` records and submits work, then waits with
  `vkQueueWaitIdle` under `QUEUE_LOCK`. `VulkanHandle` is therefore an already-ready
  handle; no asynchronous completion is promised.
- **One trait surface.** Trait impls live in `src/lib.rs` and `src/device/`; shared
  dispatch plumbing is in `kernel.rs` and buffers in `storage.rs`. Do not add a parallel
  public path for an op the trait covers.
- **Kernel catalog.** Every shader is a `VulkanKernel` variant resolved through
  `spirv_for`; all shaders share one push-constant `Params` block (`push_params`).
- **GEMM convention.** `matmul` treats `b` as the natural weight `(N, K)` and computes
  `C = A @ B^T` (SPEED-ROC-16).
- **Shared quantization.** Formats and codecs come from `grim-quant`;
  `VulkanCaps::SUPPORTED_QUANT_FORMATS` is the explicit capability list and FP8
  additionally requires device FP8 support.
- **GPU test gate.** Device tests go through `gpu_test_enabled()` / `gpu_test_skip()`,
  which accept `GRIM_GPU_TEST`, `GRIM_RUN_GPU_TESTS` and `GRIM_RUN_GPU_TEST`;
  `GRIM_REQUIRE_GPU=1` turns a skip into a failure. Do not read those env vars directly
  (`scripts/check-vulkan-gpu-gate.sh` enforces this).
- **Argmax ties.** The FIRST index wins and NaN is never selected, matching the
  `grim-tensor` contract and the M=1 greedy sampler.
- **Readback is dtype-aware.** `to_cpu_vec_f32` converts from the declared arithmetic
  dtype; packed/quantized storage refuses with an explicit error instead of
  reinterpreting bytes as f32.
- **Properties queries are buffer-backed.** `vkGetPhysicalDeviceProperties` writes into
  a 4 KiB aligned buffer (`ffi::PROPERTIES_QUERY_BYTES`); only the declared 276-byte
  prefix is read back, and the prefix is never passed to the driver by pointer.

# Work Guidance

- Build (needs a GLSL compiler): `cargo build -p grim-backend-vulkan`
  (`glslangValidator` on `PATH`, or `GLSLANG_VALIDATOR=<path>`).
- Compile-only check without a GLSL compiler:
  `cargo build -p grim-backend-vulkan --features headless` (or
  `GRIM_VULKAN_HEADLESS=1`) - the result cannot run kernels.
- Test: `cargo test -p grim-backend-vulkan --no-fail-fast`.
- Format and lint: `cargo fmt --all -- --check`;
  `cargo clippy -p grim-backend-vulkan --all-targets -- -D warnings`.
- Add a shader: write `kernels/<name>.comp`, list it in `kernels()` in `build.rs`, add a
  `VulkanKernel` variant plus its `spirv_for` and `binding_count` arms.
- Commit style: Conventional Commits; one PR per issue.

# Verification

- Commands: `cargo build -p grim-backend-vulkan`,
  `cargo test -p grim-backend-vulkan --no-fail-fast`, `cargo fmt --all -- --check`.
- Evidence 2026-12-21: build green; `--lib` 49 passed, 2 ignored. The full suite has
  exactly one failure, the PRE-EXISTING `test_vulkan_fused_dequant_gemm_nvfp4_parity`
  (GPU 35.33284 vs CPU 28.5544 at `tests/vulkan_tests.rs:281`), reproduced identically
  with the session's changes stashed - it is not a regression, and it is an open
  parity defect. Integration tests live in `tests/` (for example `vulkan_tests`,
  `vulkan_quant_tests`, `vulkan_catchup_tests`, `vulkan_modern_parity_tests`); record
  their output in the PR when run.

# Child TLDR Index

src/device/
    Purpose: grim-tensor trait implementations split by trait family
    TLDR: src/device/TLDR.md
