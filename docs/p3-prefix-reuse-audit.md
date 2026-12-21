# P3: Prefix Reuse Audit

Date: 2026-12-21

## Tier Coverage

| Tier | Status | Evidence |
|---|---|---|
| Extend (live session state reused across requests) | MISSING | `finish_request` rolls back KV to 0 and drops session (`crates/grim-engine/src/engine/requests.rs:510-542`). Only intra-request chunked prefill advances `prefill_progress`. |
| Checkpoint (device D2D recurrent snapshots) | PRESENT (Qwen35 only) | `RecurrentCheckpointPool` on `KvBlockPool` (`crates/grim-memory/src/lib.rs:241,321-327`), gated by `GRIM_HYBRID_PREFIX=1` (`crates/grim-engine/src/engine/core.rs:310-313`, `scheduler.rs:399,415`). Fail-closed on mismatch. |
| Parked (host-pinned KV / disk spill with LRU + fallback) | PARTIAL (non-hybrid only) | `KvBlockPool` LRU + `SharedSpillManager` (`GRIM_KV_SPILL=1`) + `DiskPrefixStore` (`GRIM_PREFIX_DIR`). `PrefixCheckpointV3::validate` rejects hybrid/GDN models (`crates/grim-memory/src/prefix_store.rs:590-592`). |

## GDN & MTP Drafter State Restore Gaps
1. **Qwen35 (`GRIM_HYBRID_PREFIX=1`):** In-RAM radix hit restores GDN + `nextn_cache` via `Qwen35RecurrentHooks` (`qwen35.rs:3780-3832,5207-5228`). `Qwen35Session::snapshot_recurrent_state` (`qwen35.rs:4014-4023`) omits `nextn_cache`.
2. **Qwen4 (`Qwen38FlashNext`):** Does NOT override `prepare_session` — `Qwen38RecurrentHooks` is only installed inside `forward` (`qwen4exp_flash_next.rs:7546`), after `scheduler.rs:454`. Also omits `draft_slot_mark` (`:5738-5756`).
3. **Host `ConversationCheckpointCache`:** Stores empty `state_bytes: Vec::new()` (`scheduler.rs:639-664`), gated `!model_uses_hybrid_kv(id)` (`:360`), bumps `prefill_progress` without hydrating KV pages.
4. **Disk `DiskPrefixStore`:** Rejects hybrid models; `scheduler.rs:334-367` does not call `install_prefix_kv`.

## Follow-up Required (not implemented in this pass)
- Override `prepare_session` on `Qwen38FlashNext` and include `draft_slot_mark` in `Qwen38RecurrentHooks`.
- Wire `install_prefix_kv` in `scheduler.rs` for non-hybrid disk resume and add recurrent payload support to `PrefixCheckpointV3`.
- Integrate E2's `DrafterStateRecord::adopt_if_matching` into prefix reuse admission.
