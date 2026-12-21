# Purpose

`src/device/attention/` owns the ROCm attention path for `RocmDevice`:

- `attention_ops.rs` - the trait-required `impl AttentionOps for RocmDevice` block plus
  the bare `qkv_attention_*` / `inkling2_*` launchers it delegates to.
- `flash_decode.rs` - FlashDecoding (split-KV) launchers, the split-count heuristic,
  block-dim autotune, and MLA absorbed-decode launchers.
- `paged_attention.rs` - paged/preshuffled attention, chunked extend, attention-state
  merge, sage and tree attention, KV dequant attention.
- `rope.rs` - RoPE-family launchers (base/YaRN/mRoPE, fused QK-RoPE, RMSNorm+RoPE).
- `fa_config.rs` - per-arch FlashAttention launch configuration.

# Ownership

Same as the crate: grim development team (`Dev Team`; `Senior Dev` reviewer / Git
maintainer) in `sydonayrex/grim`.

# Skills

Inherit the crate chain and narrow.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Attention kernel work
  - Source: `grim-kernel`, `rocm-kernels`
  - Trigger: changing a launcher, split heuristic, or kernel wiring.
- Speculative decoding / MTP
  - Source: `grim-mtp`
  - Trigger: the deterministic split policy and MTP verify-window rows.
- Measurement
  - Source: `rocm-profiling-perf`, `benchmarking`
  - Trigger: any performance claim.

# Local Contracts

- **Determinism under MTP.** Inside an MTP verify window a row must be bit-equal to
  plain M=1 decode at the same position, so the split count (and the merge reduction
  order) must be a pure function of KV length. `GRIM_ATTN_DETERMINISTIC=1` (or
  `true`) forces this, and an enabled MTP mode (`GRIM_MTP` not `off`) does too unless
  the installed small-M family policy says otherwise. The autotune cache is keyed by a
  KV bucket, not the exact length, so a cached split must never be used in
  deterministic mode.
- **Autotune keys are bucketed.** `bucket_kv_len` rounds a KV length up to the next
  power of two (clamped to 65536); keys built from raw lengths would re-sweep on every
  decode token.
- **KV quant format parsing.** `kv_dequant_attention` maps `GRIM_KV_QUANT_FORMAT`
  (`q8_0`/`q8`/`1`, `q4k`/`2`, `q4khalf`/`q4k_half`/`3`, `legacy`) to
  `KvQuantFormat`; unknown values fall back from `quant_bits`. Formats themselves are
  owned by `grim-quant` / `grim-format`.
- **Per-arch config is conservative.** RDNA has no `cp.async`, so `fa_config` relies
  on occupancy and Q-in-registers; non-RDNA4 targets get the minimal config
  (`nthreads` 64, `q_in_reg: false`), RDNA4 gets 64/128 threads and `q_in_reg`.
- **Flat surface.** `mod.rs` re-exports every child, so ops are reachable as
  `device::attention::<method>`; keep one path per op.
- **Tests that mutate process env vars** (`GRIM_FLASH_DECODE_MIN_KV`,
  `GRIM_ATTN_DETERMINISTIC`) run single-threaded with respect to those vars.
- **GPU tests** are `#[ignore]`d and env-gated; they skip without a device.

# Work Guidance

- Module tests (CPU-only cases run without a GPU):
  `cargo test -p grim-backend-rocm --lib attention`.
- Full crate CPU tier: `cargo test -p grim-backend-rocm`.
- GPU tier on a ROCm box:
  `GRIM_RUN_GPU_TESTS=1 GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --no-fail-fast -- --ignored`.
- Useful knobs: `GRIM_ATTENTION_AUTOTUNE=1` enables the flash-decode tile sweep;
  `GRIM_FLASH_DECODE_MIN_KV` overrides the min-KV threshold (arch default 256 on
  RDNA3/4, 512 otherwise); `GRIM_ATTN_DETERMINISTIC=1` pins split counts;
  `GRIM_KV_QUANT_FORMAT` selects the KV dequant format.
- When adding a launcher: HIP source under `src/kernels/`, launcher here, re-export in
  `mod.rs`, route through the `AttentionOps` trait if it is part of the shared surface,
  and add a CPU-oracle parity case.

# Verification

- `cargo test -p grim-backend-rocm --lib attention` for the in-module tests.
- GPU behavior requires the GPU tier above; no GPU CI runner exists, so record local
  output. Current pass/fail state is not asserted here (unknown in this environment).
- `cargo fmt --all -- --check` and clippy with `-D warnings`.

# Child TLDR Index

No child TLDRs.
