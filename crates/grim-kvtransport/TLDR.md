# Purpose

`grim-kvtransport` moves KV-cache blocks between tiers and nodes: the local
GPU -> host RAM -> NVMe spill manager, the NVMe weight-streaming and embedding spill
caches, the block wire protocol and checksums, the TCP/shared-memory network client, and
the receiver server that ingests blocks into a `KvBlockStore`. `grim-memory` depends on
it for spill storage and block I/O; `grim-disagg` and `grim-engine` use it for handoffs.

It does not allocate GPU page tables or radix prefixes (`grim-memory`), decide
prefill/decode routing (`grim-disagg`), or quantize blocks (`grim-kvquant`).

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim` on GitHub. Default branch `main`; all work lands via
  pull requests.

# Skills

Inherit the root chain (`../../TLDR.md`); never drop the baseline.

- Baseline
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems work
  - Source: `rust`, `rust-testing`
  - Trigger: any change to spill, wire protocol, or server code.
- Transport throughput claims
  - Source: `benchmarking`
  - Trigger: claiming a latency or bandwidth change.

# Local Contracts

- **Wire header.** `KvBlockHeader` is 32 bytes, little-endian: `magic` u32,
  `version` u32, `block_id` u64, `layer_idx` u32, `num_elements` u32, `checksum` u32,
  `num_tokens` u32. Magic is `0x4B56434B` ("KVCK"); `KV_PROTOCOL_VERSION = 3` and
  `verify()` requires both magic and version.
- **Checksums.** FNV-1a 32-bit over bytes (`compute_checksum_bytes`) or over the
  little-endian encoding of K/V f32 values (`compute_checksum`) - never a host-endian
  pointer reinterpretation, so NaNs and every IEEE-754 payload hash exactly.
- **V3 ACK contract.** Every push transfer is answered with a one-header ACK, so a
  receiver that silently discards a block (checksum mismatch, out-of-range id) is
  distinguishable from a successful commit.
- **`KvBlockStore` lives here.** The trait is defined in this crate (not
  `grim-memory`) to avoid a circular dependency; `grim-memory`'s pool implements it.
- **Tiers.** `CacheTier` is `Gpu`, `HostRam`, `NvMe`, `NvMeWeightStream`. Raw,
  compressed (`CompressedKvBlock` bytes) and packed (format tag + bytes) representations
  each have host and NVMe storage; the raw and compressed host tiers are mutually
  exclusive per block id.
- **Crash-safe NVMe writes.** Writes go to a temp file, `sync_all`, then atomic rename;
  a failed write/rename restores the block to the host cache. Successful promotion
  deletes the NVMe spill file.
- **Transport selection.** `TransportProtocol` defaults to `Tcp`; `SharedMemP2p` falls
  back to TCP with a logged warning on failure; `RdmaRoce` and `UcxDirect` return an
  error because no hardware backend is implemented in this build.
- **Bounds.** `MAX_PROMPT_TOKENS = 1_000_000`, `MAX_PENDING_PROMPTS = 10_000`.
- **Shared memory root.** `GRIM_SHM_DIR` overrides it; default is `/dev/shm` when
  present, else the OS temp dir.
- **Workspace rules.** Edition 2024, MSRV 1.86.0, `[workspace.lints]` deny warnings.

# Work Guidance

- Build: `cargo build -p grim-kvtransport`.
- Test: `cargo test -p grim-kvtransport --no-fail-fast`; the hardening and quant/disagg
  integration suites are `tests/kvtransport_hardening_tests.rs` and
  `tests/kvtransport_quant_disagg_integration.rs`.
- Lint/format before sending: `cargo fmt --all -- --check` and
  `cargo clippy -p grim-kvtransport -- -D warnings`.
- Any protocol change must bump the version and update both encode and decode sides;
  the header tests pin the current layout.

# Verification

Ran on this box 2026-12-20: `cargo test -p grim-kvtransport --offline --no-fail-fast` is
green - lib target 28 passed; 2 integration targets passed (6, 4); doc-tests 0;
0 failures. `cargo fmt` and clippy were not run for this document.

# Child TLDR Index

No child TLDRs.
