# Purpose

`grim-tensor` is the foundation abstraction crate of the workspace: it defines `Tensor`,
`Shape`, `DType`/`Storage`, `Device`, the checkpoint provider interface
(`TensorProvider`), and the backend-agnostic trait family (`BackendDevice`,
`BackendStorage`, and the op traits) that every hardware backend implements. It contains
no hardware kernels - backends do.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim`, default branch `main`; work lands via pull requests.
- No narrower owner is declared in this subtree.

# Skills

Inherit the root chain (`../../TLDR.md`); keep the baseline.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems work
  - Source: `rust`
  - Trigger: any Rust change in this crate.
- Trait/API design
  - Source: `rust-api-design`
  - Trigger: adding or changing a backend trait or its defaults.
- Tests
  - Source: `rust-testing`, `tdd`
  - Trigger: new behavior or a bug fix.

# Local Contracts

- Workspace member at `crates/grim-tensor`; external deps are only `thiserror` and
  `serde` (dev-dep `grim-backend-cpu`). Most backend, model, and runtime crates depend on
  it, so API changes ripple workspace-wide.
- Public modules: `backend`, `dtype`, `error`, `provider`, `scythe`, `shape`,
  `softmax_merge`, `tensor`, `wavefront`; the root re-exports the trait family and core
  types.
- `BackendDevice` is `Send + Sync` plus `CoreTensorOps`, `ElementwiseOps`, `SamplingOps`,
  `AttentionOps`, `FusionOps`, `AutogradOps`, `OptimizerOps`, `QuantOps`, `RecurrentOps`,
  `CollectiveOps`, `MemoryOps`, `GraphCaptureOps`. Backends implement this family and
  must not invent a parallel op API.
- `Arc<T>` blanket forwarding: every default-overridable `BackendDevice` method must be
  forwarded through the blanket impl. `tests/arc_forwarding.rs` probes each one - a
  missing forward silently routes to the trait default.
- `BackendStorage: Send + Sync` is the per-backend tensor buffer: `dtype`, `provenance`,
  `shape`, `to_cpu_vec_f32`, `as_any`/`as_any_mut`, optional `device_ptr` /
  `device_ordinal`.
- `DType { arith, storage }`: `Storage::Native` plus the quantized families (`KQuant`,
  `GroupInt`, `FloatPack`, `Block`, `W4A16`, `WNA16`, `Awq`, `CompressedTensors*`,
  `W8A8Mxfp8`, ...). `is_quantized` is `storage != Native`; `expected_bytes` is exact for
  fixed-stride formats and an upper bound for variable-metadata ones. Format constants
  are shared with `grim-quant` / `grim-format`; backends must not fork them.
- `Device` is `Cpu | Rocm(usize) | Vulkan | Cuda(usize) | Metal(usize)`; `Display`
  renders `cpu`, `rocm:N`, `vulkan`, `cuda:N`, `metal:N`.
- `Shape` is a fully static row-major shape; out-of-range access returns
  `Error::IndexOutOfBounds`.
- `Tensor` is an `Arc<dyn BackendStorage>` handle plus layout, dtype, provenance, and
  device.
- `TensorProvider` abstracts checkpoint sources (`get`, `get_packed`, `meta`,
  `provider_kind`, `tensor_names`); `TensorMeta.fusion_mask` carries RmsNormMatMul (bit0)
  and QkvAttention (bit1) hints.
- `softmax_merge::merge_partials` is a stable online-softmax merge for split-KV
  attention; it asserts (not debug-asserts) matching head widths.
- `wavefront::padded_dims` rounds rows/cols to a power-of-two wavefront; a
  non-power-of-two argument is a debug assertion.
- `scythe` holds backend-reachable Scythe ring/task descriptors moved out of
  `grim-engine`, which re-exports them.

# Work Guidance

- Build: `cargo build -p grim-tensor`; test: `cargo test -p grim-tensor --no-fail-fast`.
- Adding an op: put it on the narrowest op trait, give it a default where a host fallback
  is correct, and forward it in the `Arc<T>` impl if it is overridable.
- Adding a backend: implement `BackendStorage`, the op traits, and `BackendDevice`, then
  register conformance coverage in `grim-backend-tests`.
- Quantized-format changes ripple into `grim-quant`, `grim-format`, and every backend;
  search the workspace before renaming variants.

# Verification

- Ran 2026-12-20 with rustc/cargo 1.98.0: `cargo test -p grim-tensor --no-fail-fast` is
  green - 40 passed, 0 failed (34 lib plus 6 integration: `arc_forwarding`,
  `golden_lora_accumulate`, `golden_rerope`, `golden_rope`, `reduction_defaults`,
  `stress_numerical_spaces`).
- The tests build against the CPU backend only; GPU backends are exercised by their own
  crates and `grim-backend-tests`.

# Child TLDR Index

No child TLDRs.
