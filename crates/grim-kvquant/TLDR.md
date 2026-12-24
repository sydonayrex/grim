# Purpose

`grim-kvquant` is grim's runtime KV-cache compressor for the block pool: TurboQuant-style
random rotation, Lloyd-Max scalar quantization, grouped asymmetric value quantization,
KV-OMNI per-modality policies, Hadamard KV4/KV5/KV6 rows, and per-channel importance
allocation. It is the spill/demote compressor - `compress` runs on the host and is
invoked when a block leaves VRAM for host RAM or NVMe. The decode-time KV arena
(`GRIM_KV_ARENA`) and paged decode formats (`GRIM_KV_QUANT`) belong to the backends, not
this crate.

# Ownership

- Maintained by the grim development team.
- Repository: `sydonayrex/grim` on GitHub. Default branch `main`; all work lands via
  pull requests.

# Skills

Inherit the root chain (`../../TLDR.md`); never drop the baseline.

- Baseline
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Quantization / kernel-adjacent work
  - Source: `grim-kernel`
  - Trigger: changing bit packing, rotation, level tables, or format constants.
- Rust systems work
  - Source: `rust`, `rust-testing`
  - Trigger: any change in this crate.
- Compression ratio / speed claims
  - Source: `benchmarking`
  - Trigger: claiming a memory or throughput improvement.

# Local Contracts

- **Trait.** `KvCompressor: Send + Sync` has `compress(keys, values)`,
  `dequantize_for_attention(block, device, device_type)`, and `fused_attention(block,
  query, device, device_type)`.
- **Self-describing blocks.** `CompressedKvBlock` carries packed key/value bit planes,
  per-group metadata, `num_tokens`, `num_kv_heads`, `head_dim`, `modality`, and optional
  `channel_alloc`. When `channel_alloc` is present the block was quantized per
  `(kv_head, 32-channel group)` and the TurboQuant key rotation was skipped; dequantization
  keys off the field, not the compressor config - the two strategies are alternatives,
  not additive.
- **Config.** `KvQuantConfig` defaults to `key_bits = 3`, `value_bits = 4`,
  `group_size = 64`, `qk_compute_bits = 8`.
- **Named profiles.** `named_profile` / `NAMED_PROFILES` define the `GRIM_KV_QUANT`
  vocabulary and mirror `KvModality::policy`: `text-shallow`/`k8v4`, `text-deep`/`k4v2`,
  `q4_hadamard`, `audio`/`k2v2`, `visual`/`k8v16`. They select how a block is packed for
  storage, not what the model attends over. `k8v4` and `text-shallow` are the same
  profile (8 key bits / 4 value bits, group 64); K8V4 is a first-class format name, not
  only a policy alias.
- **Deterministic q4_0 tie-break.** `quantize_q4_0_deterministic_tiebreak` (32-element
  group) resolves an absmax tie between opposite-sign values in favour of the positive
  one, so the signed scale - and the packed group - is permutation-invariant;
  `dequantize_q4_0_deterministic` is its exact inverse. `quantize_k8v4_head` pairs q8_0
  keys with these q4_0 values.
- **Env knobs.** `GRIM_KV_K8V4=1` enables the asymmetric K8/V4 path; `GRIM_KV_QUANT` and
  `KV_ROTATION` select profiles/rotation. `GRIM_STRATA_K8V4` is the strata alias of
  `GRIM_KV_K8V4` (either accepts `1`/`true`, default off).
- **Deterministic rotation.** `random_orthogonal_matrix(dim, seed)` uses a seeded LCG and
  Box-Muller, orthogonalized by modified Gram-Schmidt with one reorthogonalization pass;
  no OS randomness. `KV_ROTATION=hadamard256` or `GRIM_KV_QUANT=q4_hadamard` selects the
  fixed Hadamard-256 butterfly (falls back when `head_dim != 256`).
- **`kvq_lloyd` row format.** 256 values per row: 4 B f32 least-squares gain plus packed
  little-endian codes where `code = (sign << (bits - 1)) | level_idx`; block bytes
  132 / 164 / 196 for KV4 / KV5 / KV6.
- **Fused-attention bit selection.** For non-CPU fused attention the kernel bit-width is
  3 (Q4KHalf) when a channel allocation is present and `head_dim` is a multiple of 32
  and <= 256; otherwise 4 when both configured bit-widths are <= 4 and `head_dim` is
  even; otherwise 8.
- **Channel importance.** Scores are pair-joint over RoPE channel pairs per 32-element
  group (`CHANNEL_GROUP_SIZE = 32`); produced by calibration sidecars.
- **Modality tag.** `KvModality` encodes Text/Audio/Visual as 0/1/2; unknown bytes decode
  to Text.
- **On-disk bridge.** `KvBlockOnDisk` packages a blob plus bit-widths, rotation flag,
  modality and optional projection rank for `grim-format`; format metadata stays
  abstracted here.
- **Workspace rules.** Edition 2024, MSRV 1.86.0, `[workspace.lints]` deny warnings.

# Work Guidance

- Build: `cargo build -p grim-kvquant`.
- Test: `cargo test -p grim-kvquant --no-fail-fast`; oracle tests live in
  `tests/kvq_lloyd_oracle.rs`, `tests/kv_q4_tiebreak_and_k8v4_oracle.rs`,
  `tests/q4_hadamard.rs`.
- Lint/format before sending: `cargo fmt --all -- --check` and
  `cargo clippy -p grim-kvquant -- -D warnings`.
- Round-trip changes through `CompressedKvBlock::to_bytes` / `from_bytes` and keep blobs
  self-describing - dequantization must not depend on the compressor that produced them.

# Verification

Ran on this box 2026-12-20: `cargo test -p grim-kvquant --offline --no-fail-fast` is
green - lib target 54 passed; 3 integration targets passed (3, 3, 4); doc-tests 0;
0 failures. `cargo fmt` and clippy were not run for this document.

# Child TLDR Index

No child TLDRs.
