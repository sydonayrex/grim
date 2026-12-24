# Purpose

`grim-memory` owns KV-cache memory management for grim: the paged KV block pool, the
logical-to-physical block table, block-granular radix prefix sharing, recurrent/SSM and
conversation state checkpoints, MoE expert-residency budgeting, and the host-RAM/NVMe
spill plumbing behind the pool. It provides `PagedKvCache` (the
`grim_core::kv_cache::KvCache` implementation used by sessions) and `KvBlockPool`
(which implements `grim_kvtransport::KvBlockStore` for network KV receivers).

It does not run attention or compute kernels (backends), schedule requests
(`grim-scheduler`), or perform cross-node migration (`grim-kvtransport`,
`grim-disagg`).

# Ownership

- Maintained by the grim development team.
- Repository: `sydonayrex/grim` on GitHub. Default branch `main`; all work lands via
  pull requests.

# Skills

Inherit the root chain (`../../TLDR.md`); never drop the baseline.

- Baseline
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems work
  - Source: `rust`, `rust-testing`
  - Trigger: any change to the pool, block table, or spill lifecycle.
- Memory/throughput claims
  - Source: `benchmarking`
  - Trigger: claiming an allocation, spill, or bandwidth improvement.

# Local Contracts

- **Block geometry.** `BLOCK_SIZE = 16` and `BlockId = usize`; one block holds
  `BLOCK_SIZE * num_heads * head_dim` f32 per K and V.
- **`KvCache` implementation.** `PagedKvCache: KvCache` (`KvCache: Send`) implements
  `append_slot`, `tentative_append`, `commit`, `rollback_to`, `len`, `store_kv`,
  `append_kv_layer`, `block_table`, `paged_kv_handles`. `commit(accepted)` and
  `rollback_to(len)` keep `ceil(committed_tokens / BLOCK_SIZE)` blocks and return the
  tail to the pool.
- **`KvBlockStore` implementation.** `KvBlockPool` implements it so the KV receiver
  server can write/read blocks by id without knowing the pool.
- **Refcount + tiering.** Blocks are shared through the radix prefix tree; `free` /
  `free_with_tier` demote instead of dropping when a spill manager is attached. After
  the free list and cold eviction are exhausted, spilled pages are reclaimed to serve
  allocation (`SpillTelemetry::reclaimed_for_alloc`).
- **Prefix sharing.** `RadixTree` is block-granular and keyed by block content;
  partial-block matches report `requires_blending`, handled by the prefix-blend path.
- **Compression loop.** An attached `KvCompressor` (from `grim-kvquant`) must close
  compress -> spill -> promote; promoted contents equal the reference dequantization
  (lossiness bounded by the quantizer granularity).
- **Lazy hydration.** Seeded prefix blocks are staged into session pages per layer on
  first append, using the model's real per-token stride - `EngineConfig` geometry may
  disagree with the registered model.
- **Disk prefix store.** Writes are atomic (`tmp -> fsync -> rename`); loads validate
  magic `GRIMKV01`, version, model fingerprint, KV dtype and CRC32. Corrupt files are
  unlinked and reported as a miss, so callers fail closed to cold prefill.
- **Env knobs read here.** `GRIM_PACKED_POOL=1` (packed WhiteCrow/NVFP4 layer
  storage), `GRIM_HYBRID_PREFIX` / `GRIM_HYBRID_PREFIX_POOL`,
  `GRIM_ASTRUM_CONVERSATION_CKPT=1` (default off; `GRIM_RESUME_V2=0` restores pure
  LRU), `GRIM_MOE_*` expert-residency knobs (see `moe_budget`),
  `GRIM_STRATA_MOE_QUOTA=1` or its alias `GRIM_MOE_LAYER_QUOTA=1` (default off; enables
  the per-layer quota + adaptive LRU/LFU + ForesightSwap expert cache),
  `GRIM_PREFIX_QUEUE_BYTES`.
- **KV arena host reference.** `kv_arena` is the CPU twin of the decode-time KV
  arena: `KvArenaFormat` (`DenseF32`, or `K8V4` - q8_0 key rows of 36 B and q4_1 value
  rows of 20 B per 32 elements), per-token sizing, `plan_arena` allocation math (the
  packed layout keeps a 1-row dummy dense mirror unless the debug mirror is on) and
  `KvPageTable` logical-to-physical gather. The model-side `ArenaKv` enum stores the
  matching packed K8V4 or dense f32 arenas. Its quantizers are the arena's device
  round-to-nearest-even semantics, not `grim-kvquant`'s host spill compressor.
- **Elastic VMM slabs are granularity-aligned.** `ElasticSlabPool` manages
  weight/state/workspace slab residency through `PhysicalSlabBackend`; the ROCm backend
  (`RocmVmmSlabBackend`) reserves one stable virtual address per slab and rounds the
  requested size up to `hipMemGetAllocationGranularity`, so detach/reattach never moves
  the pointer baked into captured graphs.
- **Feature.** `rocm-aiter` switches the pool to block-major layout.
- **Workspace rules.** Edition 2024, MSRV 1.86.0, `[workspace.lints]` deny warnings.

# Work Guidance

- Build: `cargo build -p grim-memory`.
- Test: `cargo test -p grim-memory --no-fail-fast`; narrow with
  `--test prefix_store_env_and_sandbox` or `--lib <test_name>`.
- The ignored GPU test runs with `GRIM_GPU_TEST=1 cargo test -p grim-memory -- --ignored`.
- Lint/format before sending: `cargo fmt --all -- --check` and
  `cargo clippy -p grim-memory -- -D warnings`.
- When changing block lifecycle, keep the `KvBlockStore` impl and `SpillTelemetry`
  consistent; the spill tests in `src/lib.rs` and `tests/` encode the contract.

# Verification

Ran on this box 2026-12-20: `cargo test -p grim-memory --offline --no-fail-fast` is
green - lib target 83 passed / 1 ignored, all 13 integration targets passed
(9, 1, 3, 2, 2, 4, 4, 2, 2, 12, 2, 2, 2), 0 failures. The ignored GPU-only test was
not run. `cargo fmt` and clippy were not run for this document.

# Child TLDR Index

No child TLDRs.
