# Purpose

`grim-disagg` is grim's disaggregated-serving layer: it separates the compute-heavy
prefill phase from the bandwidth-bound decode phase across independent worker pools and
moves KV cache blocks between nodes. It defines the pool role/configuration carried by
the engine and serving CLI, an orchestrator that tracks peer heartbeats and fails over to
colocated execution, a router that pushes/pulls KV blocks and prompt tokens over
`grim-kvtransport`, and a background TCP receiver server that writes incoming blocks into
a `grim-memory` `KvBlockPool`.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim`. Default branch `main`; all work lands via pull requests.
- No narrower owner is declared for this crate.

# Skills

Inherit the root chain (`../../TLDR.md`); this crate narrows it:

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems code
  - Source: `rust`, `rust-testing`
  - Trigger: any change in this crate.
- Cluster networking
  - Source: `rust-networking`
  - Trigger: KV transfer protocol, retry, or receiver-thread changes.

# Local Contracts

- **Roles and config.** `PoolRole` is `Colocated`, `Prefill`, or `Decode`.
  `DisaggConfig { role, prefill_addr, decode_addr }` defaults to `Colocated` with empty
  addresses; it lives here so `grim-engine` and `grim-server` can both depend on it
  without a cycle.
- **Failover invariants.** `DisaggOrchestrator::evaluate_failover(now_ms, timeout_ms)`
  treats a peer as fresh when its last heartbeat (or, if it never sent one, the first
  evaluation time) is within the timeout window. A stale peer makes the effective role
  `Colocated`, so `handles_prefill()` and `handles_decode()` both become true; the
  resolved `effective_role` is retained until the peer's heartbeats resume. A
  `Colocated` heartbeat refreshes both role timestamps.
- **Retry policy.** `RetryPolicy` defaults to 3 attempts total, 50 ms initial backoff,
  800 ms cap. Only transient connection-level errors are retried; server-authored
  answers, protocol mismatches, checksum errors, and caller bugs fail on the first
  attempt. Classification is by error display string because `grim-core` carries no
  typed error kinds.
- **KV transfer.** `DisaggRouter::transfer_kv_cache_real` snapshots every layer of each
  block from a `KvBlockPool` and requires a non-empty block list, in-range block ids, and
  blocks that were actually received. Payloads are pipelined 256 messages per
  connection, each ACKed by the receiver, with per-chunk retry.
- **Pull path.** `fetch_kv_block(block_id, layer_idx, block_elems)` returns
  `(keys, values, num_tokens)` from the prefill node; `send_prompt_tokens` pushes prompt
  control messages; `send_layer_block_remote` pushes one layer's K/V with its valid token
  count.
- **Receiver server.** `KvReceiverServer::new(listen_addr, pool)` starts a detached TCP
  receiver thread plus a shared-memory inbox poller when the address has an explicit
  nonzero port. `Drop` sets the stop flags; the accept loop exits on its next poll.
- **Features.** `default = []`.
- **Inherited workspace rules.** Edition 2024, MSRV 1.86.0, and `[workspace.lints]`
  deny warnings.

# Work Guidance

- Build: `cargo build -p grim-disagg`
- Test: `cargo test -p grim-disagg --no-fail-fast`
- Unit tests in `src/lib.rs` cover failover, colocated heartbeat refresh, and a live
  push/pull round-trip against `KvReceiverServer`; `tests/disagg_integration.rs` covers
  receiver write/read with a real `KvBlockPool`.

# Verification

- `cargo build -p grim-disagg` - no build result is recorded in this document; run it.
- `cargo test -p grim-disagg --no-fail-fast` - no test result is recorded here; run it
  and report actual output.
- `cargo fmt --all -- --check` and clippy with `-D warnings` (root TLDR).

# Child TLDR Index

No child TLDRs.
