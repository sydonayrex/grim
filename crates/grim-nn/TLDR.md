# Purpose

`grim-nn` provides the reusable neural-network building blocks shared by the model
crates: layer modules (`Linear`, `Embedding`, `RmsNorm`, `Norm`/`NormKind`, `Rope`,
`Conv1d`/`ConvTranspose1d`, `MlaAttention`, `KdaAttention`, `LinearAttentionBlock`), MoE
components (`ExpertBank`, `MoeFfn`, `MoeRouter`, `RouterKind`), expert/embedding offload,
sparse attention, deterministic MoE dispatch, bandwidth-adaptive CPU-GPU hybrid
execution, sharded linears (`Scythe2Linear`), MTP head carry, and the `WeightSource`
hierarchical weight loader. It sits between foundation crates (`grim-tensor`,
`grim-quant`, `grim-format`, `grim-core`) and the `grim-models/*` architecture crates. It
does not define complete model architectures, parse container files, or dispatch raw
kernels.

# Ownership

- Maintained by the grim development team.
- Repository: `sydonayrex/grim`. Default branch `main`; all work lands via pull requests.
- No narrower owner is declared for this crate.

# Skills

Inherit the root chain (`../../TLDR.md`); this crate narrows it:

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems code
  - Source: `rust`, `rust-testing`
  - Trigger: any change in this crate; layer math and loader tests.
- Inference architecture
  - Source: `ai-inference-expert`
  - Trigger: MoE routing, attention variants, offload paths, or weight loading changes.

# Local Contracts

- **Weight loading.** `WeightSource` walks a `grim_tensor::TensorProvider` by
  hierarchical prefix (`ws.pp("model").pp("layers").pp("0").get(...)`); the call-site
  shape determines the storage type returned. It carries a `TensorParallelConfig`
  (default rank 0, world size 1), a parallel prefetch cache, and a host-f32 dequant cache
  populated by `prefetch_all`.
- **Packed weights.** A quantized storage stays packed only when it has a `QuantFormat`
  mapping (canonical `KQuantScheme` plus matching device dispatch). Legacy block formats
  with no mapping (Q4_0/Q4_1) are materialized to f32 at load instead of failing at the
  first forward.
- **Parallelism.** `TensorParallelConfig::from_env` reads `GRIM_TP_SIZE` /
  `GRIM_TP_RANK`; `ExpertParallelConfig::from_env` reads `GRIM_EP_SIZE` / `GRIM_EP_RANK`
  and assigns a contiguous expert range per rank. `validate()` rejects world size 0,
  rank != 0 when world size is 1, and rank >= world size. `require_single_device`
  refuses TP loads for architectures whose forward path does not consume the parallel
  linears.
- **Sharding.** `ColumnParallelLinear` holds pre-sharded weights (out features / world
  size rows); `RowParallelLinear` is the matching row shard. Both need active collective
  communicators when world size > 1.
- **Norm kind.** `NormKind::Rms` is the default; `LayerNorm` is opt-in per model. `Norm`
  keeps weight and bias optional.
- **MoE dispatch.** `moe-deterministic-dispatch` routes through `DeterministicTokenMap`
  (conflict-free prefix-sum addressing) so CPU reference and fused GPU mega-kernel share
  one path; `moe-mega-kernel` additionally requires `rocm-mem`.
- **PLE offload is SSD-tiered with a bounded prefetcher.** `OffloadedPleTable`
  (`ple_offload.rs`) reads individual rows of a file-backed GGUF PLE n-gram table on
  demand through `SplitGgufProvider::get_range`, backed by an 8-way set-associative
  packed DRAM row cache (`PleRowCache`). `GRIM_PLE_CACHE_MB` (default 64, clamped
  1..=512) is the cache budget: row capacity is that budget - further capped at 1/16
  of probed host RAM - divided by packed row size, clamped to 64..=2_097_152 rows.
  `prefetch_rows` enqueues on a bounded background worker (`PlePrefetcher`, queue depth
  4); enqueue is a `try_send` and never blocks - a full queue drops and counts the
  request rather than stalling the forward. Cached rows decode in place through
  `decode_row_into` (native F32/F16/BF16 rows allocate nothing; quantized rows still
  allocate inside the canonical CPU codec).
- **Features.** Default is `rocm-mem`; `cuda-mem`, `metal-mem`, and `vulkan-mem` are
  opt-in; `gpu-selection` enables all four.
- **Inherited workspace rules.** Edition 2024, MSRV 1.86.0, and `[workspace.lints]`
  deny warnings.

# Work Guidance

- Build: `cargo build -p grim-nn`
- Test: `cargo test -p grim-nn --no-fail-fast`
- Named integration tests in `tests/`: `hybrid_moe`, `moe_mega_kernel_parity`,
  `mtp_hc_test`, `norm_kind`, `scythe2_shard_gpu_parity`, `short_conv_multicall`,
  `short_conv_parity`, `sparse_attention`, `tiered_offload_test`,
  `training_materialization`.
- GPU tests run locally on this box's ROCm devices; there is no GPU CI runner.

# Verification

- `cargo build -p grim-nn` - no build result is recorded in this document; run it.
- `cargo test -p grim-nn --no-fail-fast` - no test result is recorded here; run it and
  report actual output.
- `cargo fmt --all -- --check` and clippy with `-D warnings` (root TLDR).

# Child TLDR Index

No child TLDRs.
