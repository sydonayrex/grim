# E3 Split-KV Determinism Audit & Review Rules

Date: 2026-12-21
Branch: `grim_chunkingmtp_adoption`

## Kernel Audit Findings

Scope: `crates/grim-backend-rocm/src/kernels/flash_decode.rs` and `crates/grim-backend-rocm/src/kernels/qkv_attention.rs`.

### Fixed-Order Combine Reductions (PASS)
- `flash_decode.rs:136-164` (`grim_flash_decode_stage2`): `for (int s = 0; s < num_splits; ++s)`
- `flash_decode.rs:330-356` (`grim_flash_decode_stage2_mrows`): `for (int s = 0; s < sk; ++s)` per row
- `qkv_attention.rs:2774-2796` (`grim_qkv_attention_paged_merge`): `for (int c = 0; c < n_chunks; ++c)`
- `qkv_attention.rs:5364-5378` (`grim_qkv_attention_splitk_combine`): `for (int s = 1; s < split_k; ++s)` / `for (int s = 0; s < split_k; ++s)`
- `qkv_attention.rs:5881-5902` (`grim_qkv_attention_dev_f16_splitk`): `for (int s = 1; s < split_k; ++s)` / `for (int s = 0; s < split_k; ++s)`
- `qkv_attention.rs:6336-6363` (`grim_qkv_attention_dev_whitecrow_merge`): `for (int c = 0; c < n_live_chunks; ++c)`
- `qkv_attention.rs:12114-12129` (`grim_qkv_attention_inkling2_splitk_reduce`): `for (int s = 0; s < num_splits; ++s)`

### Defects / Hazards Found (OPEN — do not assume deterministic across streams or sparse/fused paths)
1. **Non-fixed-order FP32 atomicAdd:** `qkv_attention.rs:6389` (`grim_qkv_attention_dev_whitecrow_merge` when `fuse_o != 0`) uses `atomicAdd` into `out` across `(i, h)` blocks.
2. **Non-fixed-order worklist emit:** `qkv_attention.rs:10745,10752` (`grim_q81_decode_quest_topk_bc32`) uses `atomicAdd(&s_emit, 1)` to populate `block_ids[pos]` in thread-completion order, feeding `grim_qkv_attention_dev_k8v4_gqa_splitk_sparse` (`:10875-10876`).
3. **Cross-stream shared scratch pool:** `qkv_attention.rs:19677-19756, :19761-19807` (`SPLITK_SCRATCH_POOL`) is keyed only by `dev_idx: usize`, not `(dev_idx, stream)`.
4. **Cross-stream module globals:** `qkv_attention.rs:5687,5692` (`grim_splitk_arrivals`, `grim_splitk_desync`) are `__device__ int` globals shared across all streams on a device (`grim_qkv_attention_dev_f16_splitk` `:5860,5866,5914`).
5. **Non-stream-keyed quest registry:** `qkv_attention.rs:16591-16618` (`k8v4_quest_registry`) keyed by `(ord, k_ptr)`, not stream.
6. *(Note: non-split-KV fused-O attention kernels also use `atomicAdd` at `qkv_attention.rs:574,1151,1367,1640,4480,4693,4912,6091,7230,7548`.)*

*(Clean stream-isolated examples: `Q81_SPLITK_MROWS_POOL` at `flash_decode.rs:770,886-888`, `TOT_DEV_POOL` at `qkv_attention.rs:19839-19848`, `Q81_TOT_DEV_POOL` at `qkv_attention.rs:20001-20012`.)*

## Kernel Review Rules (E3)
1. **Fixed-order reductions:** Split-K combine loops must accumulate in ascending split/chunk rank `0..N-1`; never `atomicAdd` floating-point partials into shared output buffers.
2. **Deterministic worklists:** Assign sparse/worklist slots by deterministic rank (prefix scan or sort), never `atomicAdd(&s_emit, 1)` completion order.
3. **Stream-keyed scratch:** Every device scratch pool or arrival counter must be keyed by `(device_ordinal, stream)` — never device-only or module-global `__device__` counters — so concurrent streams cannot race or alias.
4. **Deterministic decode gate:** Any change to decode attention kernels must pass `scripts/check-decode-determinism.sh` (3+ identical greedy runs) under `flock /tmp/grim-gpu.lock`.
