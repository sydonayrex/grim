# MTP p2 divergence

This copy was created on the Lane B branch (`mtp/lane-B-row-invariance`) because
Lane A's copy was not on this branch yet; merge the two by concatenating the
sections. Owner of the file: Lane A; Lane B appends row-parity findings.

Base: `73ef2dcb` (Task 0 seam). Date: 2026-12-09.

## Lane B: row invariance (Task 3)

Setup: tiny hybrid Qwen35 from `tests/common/qwen35_synth.rs`
(`synth_weights_hybrid(4, 2)`: 4 layers, full attention every 2nd layer, so
layers 0/2 are GDN and 1/3 are attention; hidden 256, 4 heads, 2 KV heads,
head_dim 64, vocab 64), `cfg.max_seq_len = 640`. Both arms prefill the same
`pos` tokens in one chunk, then `[t0, t1]` runs once as a 2-row window and once
as two M=1 decode steps. Gate: every window row must be bit-equal to the same
row run as M=1 decode at `BOUNDARY_POS = [254, 255, 256, 257, 510, 511, 512, 513]`
(KV boundaries of the split heuristic `kv_len/256` and of the autotune bucket
`next_power_of_two`).

### Finding 1 (default Q8_1 KV): GDN `ssm_out` projection is not row-invariant

- Result: FAIL at all 8 positions, both rows. 34-57 of 64 logits differ by
  1-2 ulp, `max_abs` 1.9e-9 .. 7.5e-9.
- Bisect with the existing probes (`GRIM_LAYERS_DUMP_DIR`,
  `GRIM_STATE_HASH_DIR`, one position per run via `GRIM_ROW_BITWISE_POS`):
  - layer-0 block output already differs (ndiff=32/256, max 3.7e-9);
  - inside layer 0, `l0_embed`, `l0_xnormed`, `l0_qkv` and the post-conv
    `convout` row hashes are bit-identical for both rows;
  - `GRIM_KDA_ROWWISE_OUT_PROJ=1` alone makes the whole gate bit-exact at all
    8 positions; `GRIM_KDA_ROWWISE_{SCAN,CONV,ALPHA,HEAD}=1` alone do not.
- Conclusion: the first diverging op is the GDN output projection
  (`Qwen35Block::forward` `ssm_out` linear, `qwen35.rs`): M=2 runs a batched
  matmul, M=1 runs the decode GEMV; the two sum in a different order.
- Fix target: make the M=2 `ssm_out` projection bit-invariant - either default
  the verify window to the row-wise path (`rowwise_op_enabled("out_proj", 2)`)
  or make the batched projection reproduce the GEMV reduction. The M=1
  reference kernel lives in `dot_gemv.rs` (Lane D); Lane B did not edit it.

### Finding 2 (f32 KV, FlashDecoding active): attention row also diverges

- With `GRIM_KV_ARENA=f32` (the split-KV FlashDecoding path), the gate still
  FAILS with `GRIM_KDA_ROWWISE_OUT_PROJ=1`, and also with
  `GRIM_ATTN_DETERMINISTIC=1` on top (split count pinned to the heuristic):
  `max_abs` ~1e-9 at every boundary position (only pos 254 row 0 matches).
- Since the split count is pinned, this is not the autotune cache. The 2-row
  window runs the M-row flash-decode kernel (and row 0 sees a KV length that
  includes row 1's KV, masked) while M=1 decode runs the single-row kernel at
  its own KV length; the stage-2 merge order differs.
- Fix target: M-row flash decode must reproduce the M=1 row bits (or the
  window must pass each row its own KV length). Not fixed in Lane B.

### Notes

- `GRIM_ATTN_DETERMINISTIC` (Task 4) is implemented: it returns the static
  split heuristic before the autotune lock/lookup and is auto-enabled when
  `GRIM_MTP != off`. It removes autotune-state variance, not kernel
  M-row variance (Finding 2).
- Reproduce Finding 1:
  `GRIM_GPU_TEST=1 cargo test -p grim-models-transformer --test qwen35_m_row_parity qwen35_verify_row_bitwise_equals_decode_row -- --ignored --nocapture`
  and the passing rowwise configuration:
  `... qwen35_verify_row_bitwise_equals_decode_row_rowwise_out_proj`.
  Add `GRIM_KV_ARENA=f32` to see Finding 2.
- Pre-existing blocker, unrelated to MTP: the graph-path test
  `qwen35_m_row_graph_matches_sequential_eager` panics at
  `decode_graph_buffers.rs:1877` with the default Q8_1 KV arena:
  `kv_arena_bits (Some(36)) disagrees with the arena storage (U8: false)`.
  `DecodeGraphBuffers::kv_arena_packed_width` reads `k_arena.first()`, which is
  a GDN layer in a hybrid model and therefore not U8. It passes with
  `GRIM_KV_ARENA=f32`. Not chased further; the boundary gate above does not
  need the decode graph.
