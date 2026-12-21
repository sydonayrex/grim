# Purpose

`src/ops/` holds the per-area implementation of the `grim-tensor` backend traits on
`MetalDevice`, split out of the former monolithic `lib.rs`. Each module owns one area and
is declared inside the private `mod ops { ... }` block in `lib.rs`, then re-exported from
the crate root:

| Module | Owns |
|---|---|
| `attention_ops` | `AttentionOps`: QKV/paged/tree/flash/cross attention, MLA absorbed decode/prefill, RoPE/rerope, KV-dequant attention, quantized KV variants |
| `autograd_ops` | `AutogradOps`: SiLU-mul, RMSNorm, RoPE, softmax and embedding backward, log-softmax VJP, LoRA accumulation |
| `collective_ops` | `CollectiveOps`: all-reduce, comm-fuse reduce, GEMM latency estimate |
| `core_tensor_ops` | `CoreTensorOps`: matmul, add/mul/silu-mul, RMSNorm, softmax, embedding, transpose, zeros, `from_cpu`, `advise` |
| `device_ops` | Inherent `MetalDevice` launch/encode helpers (`run_elementwise`, `run_unary`, QKV dispatch) shared by the trait impls |
| `elementwise_ops` | `ElementwiseOps`, `SamplingOps` (incl. speculative rejection/tree verify), `FusionOps` (bias broadcast, scale-bias epilogue) |
| `gpu_dequant` | `grim_format::convert::GpuDequant`: host dequant for Q8_0 and Q4_K, `None` otherwise |
| `graph_capture_ops` | Recorded-graph representation and per-device capture state; replay by re-encoding |
| `memory_ops` | `MemoryOps`: `from_cpu_bytes`, `gather_rows_into` |
| `optimizer_ops` | `OptimizerOps`: fused AdamW, Lion, and Madam steps |
| `quant_ops` | `QuantOps`: quantize, quantized matmul, quantized-matmul backward dx |
| `recurrent_ops` | `RecurrentOps`: selective scan (+backward), RWKV time/channel mix and WKV, KDA gated delta rule, short conv1d, delta rule |

# Ownership

Same as the crate: grim development team (Multica squad `Dev Team`; `Senior Dev`
reviewer / Git maintainer) in `sydonayrex/grim`.

# Skills

Inherit the crate chain (`../TLDR.md`).

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Metal / GPU kernel work
  - Source: `metal-kernel`, `grim-kernel`
  - Trigger: touching dispatch, pipelines, quantization math, or MSL bindings here.
- Rust systems code
  - Source: `rust-patterns`, `rust-unsafe`
  - Trigger: any change, always for `unsafe` FFI blocks.
- Test work
  - Source: `rust-testing`
  - Trigger: adding or changing op tests.

# Local Contracts

- **One public path.** Modules are private (`mod ops`); `lib.rs` re-exports their items
  with `pub use ops::<area>::*` (marked `#[allow(unused_imports)] // API surface: ops
  methods stay on MetalDevice`). Implement the trait method on `MetalDevice`; do not add
  a parallel public free function with the same behavior or re-export the module itself.
- **Module by trait, not by kernel.** Put an implementation in the module owning its
  trait; `device_ops` is the exception - it holds inherent helpers only. Graph capture is
  split: `graph_capture_ops` owns the recorded-graph types and per-device state, while
  the `GraphCaptureOps` impl for `MetalDevice` lives in `lib.rs`.
- **Compile everywhere.** Every file must build on non-Apple targets: hardware code is
  `#[cfg(target_vendor = "apple")]`; elsewhere ops either delegate to `grim-backend-cpu`
  (`CpuDevice` / `CpuStorage`) or return a clear `Error`. Never dereference a missing
  device or panic on absent hardware.
- **Registration is threefold.** A kernel used here must exist in `kernels.msl`, have a
  `MetalPipelines` field, and be fetched by `get_pipeline` in `MetalContext::get`.
- **FFI discipline.** Byte pointers go through `mtl_bytes`; every `msg_send!` / raw FFI
  call stays in `unsafe` with a safety comment; `NSError`s map to `MetalError` and cross
  the boundary as `grim_tensor::Error::Backend`.
- **Command-buffer discipline.** Get buffers through
  `MetalDevice::get_or_create_command_buffer`; `MetalHandle::synchronize` commits a
  buffer still in `NotEnqueued` before waiting, so a handle returned before commit
  cannot deadlock. Do not remove that commit.
- **Shared quant formats.** Block layouts and constants come from `grim-quant` /
  `grim-format`; mirror, never fork.
- **No new global state.** Graph-capture state stays per device (`MetalGraphCaptureState`).

# Work Guidance

- Add an op: pick the module by its trait, implement the trait method on `MetalDevice`,
  reuse `run_elementwise` / `run_unary` where they fit, register any new kernel, and add a
  test under `tests/` or a `#[cfg(test)]` module.
- Build: `cargo build -p grim-backend-metal`.
- Test everything: `cargo test -p grim-backend-metal --no-fail-fast`.
- Focus by target: `cargo test -p grim-backend-metal --test metal_quant_tests`,
  `--test metal_tests`, `--test metal_modern_parity_tests`,
  `--test standalone_dequant_parity`, `--test graph_capture_tests`.
- The workspace denies warnings (Metal crate uses `[workspace.lints]`); fix lint output
  instead of adding `#[allow]` unless justified and local.

# Verification

- `cargo build -p grim-backend-metal`
- `cargo test -p grim-backend-metal --no-fail-fast`
- `cargo fmt --all -- --check`
- Evidence status: not run for this TLDR pass. The dated macOS suite result (2026-12-19:
  11 targets, 49 tests, 0 failures) is recorded in `../TLDR.md`; no new pass is claimed.

# Child TLDR Index

No child TLDRs.
