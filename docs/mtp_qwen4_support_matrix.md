# Qwen4exp MTP support matrix (updated 2026-12-27 at `ac8891d33`)

Scope: `Qwen4MtpProvider` (`crates/grim-models/transformer/src/qwen4_mtp.rs`) wrapped by
`MtpProviderAdapter` (`crates/grim-speculative/src/mtp_provider_adapter.rs`). Paths are file:line in `/drive/bigfast/grim`.

| Capability | Status | Evidence |
|---|---|---|
| Graph verify | **YES (opt-in)** - fixed-shape `M=2/3` verify graphs with device rollback | Landed in `882279e6e`..`18b316437`: fixed-shape `M=2/3` verify graphs (`GRIM_MTP_VERIFY_GRAPH=1`), aligned draft-slot verify graph keys (`ee31a20c9`), fail-closed QSA tail gate (`b2a75c08f`) and verify-seed errors (`18b316437`). Eager multi-row verify remains the fallback when graph verify is off. |
| Reject rollback | **YES** - device rollback + exact-row draft GDN checkpoints + session snapshot/restore | `DraftSlotMark` + per-step `DraftStepMark` (`qwen4_mtp.rs`), draft-slot rollback row aligned to `accepted_count - 1` (`0b2baf17a`), exact-row draft GDN checkpoints (`b2a75c08f`), fail-closed on rollback (`ee31a20c9`). |
| Depth cap | **YES** | `qwen4_mtp_depth` (`qwen4_mtp.rs`): 0 unless `GRIM_FLASH_MTP`, else `GRIM_MTP_DEPTH` / `GRIM_MTP_DRAFT_ITERS` or `nextn_layers`, clamped to `MTP_MAX_DRAFT_DEPTH = 4`. Multi-step drafting loop `0..steps` is implemented. |
| Sampled behavior | **YES** - exact point-mass, no ratio arm | Draft rows are argmax (`q = delta_d`): `MtpProviderAdapter` sets `point_mass: true` for non-empty drafts; `verify_dispatch` routes non-greedy + point-mass to `PointMass`. |
| Draft KV slot rollback | **YES** | Truncates `qsa_keys`/`kv_k`/`kv_v`, restores `dev_len`/`pool_appended`, and restores draft GDN cache from `DraftSlotMark` / `DraftStepMark` on reject or partial accept. |
| `grim-cli bench --mode decode` | **NO** - still `Qwen35`-only | `crates/grim-cli/src/bench.rs:146` only downcasts `Qwen35` in `wrap_speculative`. Run Qwen4 MTP via `grim-cli run --raw` or `parity-soak`. |

## Follow-ups

1. Run GPU parity gates (`qwen4_mtp_graph_parity`, `qwen4_kernel_parity`, `qwen4_placement_parity`) and paired A/B outcome gates for `GRIM_MTP_VERIFY_GRAPH=1` (`M=2`/`M=3`) vs eager MTP and plain decode.
2. Wire `Qwen4MtpProvider` into `wrap_speculative` in `crates/grim-cli/src/bench.rs`.
3. Evaluate transferable Inkling-2-Mini wins (`grim_fp32_gemv_4wave_4rows_mtp`, `grim_ghost_raven_rmsnorm_q8_1`, `grim_moe_rows_reduce_w_batched`, and `sort` before `dedup` on `capture_scratch`).
