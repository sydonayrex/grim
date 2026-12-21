# Purpose

`src/device/` holds the `grim-tensor` trait implementations for `VulkanDevice`, split one
module per trait family. Dispatch plumbing stays in `../kernel.rs` and buffer management
in `../storage.rs`; these modules are thin op implementations.

# Ownership

Default for this subtree: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviews and maintains Git) in `sydonayrex/grim`. No narrower owner is stated.

# Skills

Inherit the crate chain (`../../TLDR.md`).

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Vulkan compute work
  - Source: `vulkan-compute`, `grim-kernel`
  - Trigger: changing shader selection, bindings, or push constants.
- Unsafe Rust
  - Source: `rust-unsafe`
  - Trigger: touching buffer handles or `vk*` calls.
- Tests
  - Source: `rust-testing`
  - Trigger: adding parity coverage for an op.

# Local Contracts

- **Module map.** `attention_ops.rs` implements `AttentionOps`; `core_tensor_ops.rs`
  implements `CoreTensorOps`; `quant_ops.rs` implements `QuantOps`; `recurrent_ops.rs`
  implements `RecurrentOps`. Other trait families are implemented in `../lib.rs`.
- **Context required.** Every op calls `global_context()` and returns
  `Error::Backend("Vulkan context uninitialized")` when no live context exists.
- **Storage downcast.** Inputs must be `VulkanStorage`; anything else is a clear
  `Error::Backend`, never a silent reinterpretation.
- **Dispatch through the catalog.** Use `run_compute_shader` / `run_compute_shader_kernel`
  with a `VulkanKernel` variant and `push_params`; do not inline raw SPIR-V or push-constant
  layouts.
- **Capability gates.** Quant formats answer from `VulkanCaps::supports_quant_format`
  (FP8 additionally requires FP8 shader support); do not dispatch a format or dtype the
  caps reject.
- **Synchronous handles.** `VulkanHandle` is returned as an already-ready handle because
  dispatch waits for the queue; do not treat it as asynchronous.
- **Shared formats.** Quantization block layouts and codecs come from `grim-quant`; do
  not fork them here.

# Work Guidance

- Add an op: implement the trait method in the matching module, reuse an existing
  `VulkanKernel` or add one in `../kernel.rs`, and add a test under `tests/`.
- Build: `cargo build -p grim-backend-vulkan` (needs `glslangValidator`, or use
  `--features headless` for a compile-only check).
- Test: `cargo test -p grim-backend-vulkan --no-fail-fast`.
- Lint: `cargo clippy -p grim-backend-vulkan --all-targets -- -D warnings`.

# Verification

- Commands: `cargo build -p grim-backend-vulkan`,
  `cargo test -p grim-backend-vulkan --no-fail-fast`.
- Evidence status: not run for this TLDR; no pass is claimed. Without a Vulkan device the
  ops return context errors, so hardware paths are not exercised.

# Child TLDR Index

No child TLDRs.
