# Qwen4exp MTP support matrix (2026-12-18)

Scope: `Qwen4MtpProvider` (`crates/grim-models/transformer/src/qwen4_mtp.rs:199`) wrapped by
`MtpProviderAdapter` (`crates/grim-speculative/src/mtp_provider_adapter.rs`). Read-only audit from
Lane C; only the depth validation was changed in this pass. Paths are file:line in `/drive/bigfast/grim`.

| Capability | Status | Evidence |
|---|---|---|
| Graph verify | **NO** - eager multi-row verify only | `MtpProviderAdapter` overrides no graph method: `supports_m2_graph() -> false` (`grim-speculative/src/native_mtp.rs:61-63`), `forward_m2_graph -> Ok(None)` (`:46-58`). The wrapper uses the M=2 graph only when `mtp.supports_m2_graph()` (`speculative_wrapper.rs:2332-2336`). The trunk's own decode graph lives inside `Qwen38FlashNext::forward`, not the MTP window. |
| Reject rollback | **YES** - full session snapshot/restore, no in-graph rollback | `recurrent` true (`speculative_wrapper.rs:2059`); `pre_batch_snapshot` taken (`:2398-2402`); restored on reject (`:3222-3225`) with KV rolled back (`:3210-3219`). Hooks installed at `qwen4exp_flash_next.rs:7481`, snapshot `:5667`, restore `:5731` truncates the `qsa_keys`/`kv_k`/`kv_v` mirrors (`:5783-5798`); base-row fast path `commit_window_base_row` (`:5857`). |
| Depth cap | **YES** (added this pass) | `qwen4_mtp_depth` (`qwen4_mtp.rs:255-264`): 0 unless `GRIM_FLASH_MTP`, else `min(nextn_layers, MTP_MAX_DRAFT_DEPTH = 4)` (`native_mtp.rs:14-21`). The head load already requires flash MTP (`qwen4_mtp.rs:212-222`). Production config has `nextn_layers == 1`, so this is a guard, not a behavior change today. |
| Sampled behavior | **YES** - exact point-mass, no ratio arm | Draft rows are argmax (`q = delta_d`): `MtpProviderAdapter` sets `point_mass: true` for non-empty drafts (`mtp_provider_adapter.rs:88-110`); `verify_dispatch` routes non-greedy + point-mass to `PointMass` (`hooks/verify.rs:24-29`); one argmax row (`qwen4_mtp.rs:509-521`). Acceptance math is host-side for the point-mass arm. |
| Draft KV slot rollback | **NO** - confirmed gap, follow-up | The draft slot is `cfg.num_layers` in the same session vectors (`qwen4_mtp.rs:369-375,485-491`); every draft appends KV/QSA rows (`qwen4exp_flash_next.rs:3354-3355,3609`) and nothing in `qwen4_mtp.rs` ever truncates them. The generic snapshot does include the slot lengths (`qwen4exp_flash_next.rs:5720-5727`) and restore truncates them (`:5783-5798`), but the snapshot is taken before the verify window, after the draft that produced the rows (`speculative_wrapper.rs:2398` vs draft at `:3082`/`:3418`), so rejected draft rows survive into later drafts. Also: `predict_mtp_tokens_after_forward` emits exactly one row regardless of `nextn_layers` (`qwen4_mtp.rs:521`), so depth > 1 is nominal for this head. |

## Follow-ups (not fixed in this pass)

1. Draft-slot KV grows monotonically across a session (memory + stale draft context). Fix direction: truncate the slot to its committed length at window commit/rollback.
2. Depth > 1 is nominal: either honor `nextn_layers` in the draft loop or cap the reported depth at 1 for this head.
3. No graph verify for this provider: the eager window is the supported path.
