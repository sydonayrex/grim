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

## Lane B follow-up: M=2 verify row 0 (27B lead)

Claim under test: row 0 of the M=2 batched verify differs MATERIALLY from the
M=1 row at the same KV length (27B: `[verify-row]` row 0 argmax 264 vs plain
279, top-2 margin 1.63), suspecting the causal mask, a per-row KV off-by-one,
or row 0 reading row 1's slot.

### Kernel-level result: mask is correct (bitwise)

`attention/mod.rs::arena_attention_row_tests::dev_batch_attention_m2_rows_match_m1_launches`
launches `launch_qkv_attention_dev_batch` (the kernel the M=2 graph verify
uses for f32 KV) with `seq_len=2, steps=2, batch=1, past=300` and compares each
row bitwise against a separate `seq_len=1, steps=1` launch at the same KV
length:

- row 0 (kv_len 301): ndiff=0/256
- row 1 (kv_len 302): ndiff=0/256

So the mask `abs_i = kv_seq_len - seq_len + i`, the per-row KV bound and the
slot indexing are exact for the M=2 launch; row 0 does not read row 1's slot.

### Model-level result (tiny hybrid, graph replay)

`qwen35_m_row_parity.rs::qwen35_graph_m2_verify_row0_matches_m1_row0`
(`GRIM_KV_ARENA=f32`, pos=300) runs the M=2 graph verify and the M=1 graph
replays from the same prefilled state: both rows have the same argmax and
differ only by 1 ulp (max_abs 3.7e-9 / 4.7e-9), i.e. the GDN `ssm_out`
reduction order of Finding 1, not a mask error.

### 27B observations (`GRIM_MTP=on GRIM_MTP_DEBUG=1 GRIM_KV_ARENA=f32`,
`path=graph_m2`)

- After each accepted 2-token window, `[nextn-trace] bonus_pos` advances
  9, 11, 13, 15, 17 ... while `[window] base_pos` (session mirror) stays at 9
  and the nextn `cache_pos` stays at 9 (pos_log_len does grow: 9, 10, 11 ...).
- `[reject-dump] session before rollback: pos=` advances 8, 9, 10, 11, 12,
  15, 16 ... i.e. the session mirror moves by 1 per step, not by
  `1 + accepted`, and `cache[3].pos` can lag it by one.
- Therefore the position used to compare "row 0" against a plain run is not
  obviously the same position; the 264-vs-279 comparison needs a position
  alignment that the mirror does not provide.
- The M=1-verify arm in this environment fails early with
  `m1 kv seed: session error: eager_kv_seed_sources: KV arenas not ROCm-resident`,
  so the two arms could not be diffed locally.

### Conclusion

The material row-0 difference is NOT in the M-row arena attention kernel (two
bitwise proofs above). The remaining suspects are position bookkeeping around
the MTP graph path (session mirror, nextn cache_pos) in
`speculative_wrapper.rs`, `decode_graph.rs` and the nextn draft path, which Lane B does
not own. What remains red in Lane B's files: the strict bitwise gate
(GDN `ssm_out`, Finding 1), the f32-KV eager-window ulp difference
(Finding 2) and the pre-existing Q8_1 graph-buffer panic.
