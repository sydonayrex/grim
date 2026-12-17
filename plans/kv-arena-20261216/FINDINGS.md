# KV arena bakeoff: WhiteCrow W4A4 audit + K6V4 arena (2026-12-16)

Plan: judge-approved KV arena plan v3 (see conversation). Cards: gfx1201 (RX
9070 XT) primary; gfx1200 cross-check where noted. amd-smi consulted before
every GPU run.

## A. WhiteCrow KV at W4A4 - audit (CLOSED, no kernel needed)

| operand | precision | site |
|---|---|---|
| KV K/V codes | u4 codes + inline bf16 scale + u8 zero, 67 B / 128 values | `qkv_attention.rs:146-156` |
| Query Q | symmetric u4 `[-8,7]`, scale `amax/7` | `grim_whitecrow_quant_q_lane` `:2274` |
| Q.K dot | `sudot8` (A signed, B unsigned) | `grim_whitecrow_qk_dot_scalar` `:2351` |
| P operand | f32 | `:6623` / `:5729` |

The WhiteCrow KV arena is already W4A4 on both sides; the `w4a4` env spelling
is its parser alias. No new kernel was warranted (the v1 plan's A2 would have
duplicated this path with different quantization algebra).

## B. K6V4 arena (K 6-bit + V Q4_1)

Design: K block 28 B / 32 values `[d: f16][pad: f16][24 B = 32 x 6-bit
two's-complement codes, LSB-first]`; 2-byte pad keeps 4-byte alignment. `d =
amax/32`, codes clamp to `[-32,31]`. V is the existing Q4_1 block (20 B / 32),
unchanged. Density 0.75 B/elem vs K8V4 0.875 (-14%).

### Gates (all green on gfx1201 unless noted)

| gate | test | result |
|---|---|---|
| Pack round-trip | `k6_pack_roundtrip` | worst abs error **0.0** for in-range codes; header `0x2800` |
| Eager attention parity | `k6v4_attention_parity` | vs host f32 reference: maxrel **3.71e-7** |
| Graph split-K row parity (hd 256) | `tests/k6v4_row_parity.rs` | m=2/3/4/8 rows bitwise equal to 1-row launches |
| Append ordering | `tests/k6v4_append_ordering_parity.rs` | 3/3 pass, all rows bitwise |
| Speed at 16k | `k6v4_vs_k8v4_speed_16k` | K6V4 **18.27 ms** vs K8V4 21.01 ms = **1.15x** (gate >= 1.0x) |
| Quality | `k6v4_vs_k8v4_quality` | K6V4 cos **0.993076**, maxabs 3.62e-3; K8V4 cos 0.993073, maxabs 3.62e-3; K6 vs K8 cos 1.000000 |
| Model smoke | `GRIM_KV_ARENA=k6v4` on `qwen35_hybrid_prefix_reuse` | runs; tail16 warm-vs-cold bitwise, tail32 6.3e-8 with a 0.0 cold-vs-cold control |

Quality reading: K6V4 is statistically indistinguishable from K8V4 (cos
1.000000 between them; the ~0.993 vs f32 for both is V's 4-bit quantization,
shared by both formats). 6-bit K costs nothing measurable against 8-bit K on
this data.

### Implementation summary

- `KvArenaFormat::K6V4` (spelling `k6v4`), 0.75 B/elem, eager + graph pairs;
  `KV_ARENA_BITS_K6V4 = 48` graph sentinel.
- Pack: `grim_kv_append_k6`, `grim_kv_quantize_rows_k6`; launchers share a
  named helper with the Q8_1 ones (`launch_kv_append_named`,
  `launch_kv_quantize_rows_named`).
- Attention: `grim_qkv_attention_k6v4_decode_v2` (eager, f32 Q), and
  `grim_qkv_attention_dev_k6v4_gqa_splitk` (graph split-K, int8 Q) - the
  graph kernel is a clone of the K8V4 one with K_HEAD_BYTES 288 -> 224 and the
  6-bit lane-code expansion.
- Dispatch: eager append/attention in `qwen35.rs`, graph sentinel/slot
  stride/row bytes/append/attention in `decode_graph.rs`, seed guard in
  `decode_graph_buffers.rs`, launchers parameterized in `qkv_attention.rs`.
- Fail-closed: host-query (CPU Q) with a K6V4 arena returns Unimplemented
  instead of falling through to the f32 reader.

### Known limits / follow-ups

- The graph split-K K6V4 kernel is HD=256 only (inherited from the K8V4
  kernel); the model-level graph replay test runs at hd 64, so the graph gate
  is the direct kernel parity at hd 256 (`k6v4_row_parity`), matching how
  K8V4 is gated.
- No Quest-sparse K6V4 variant (the sparse kernel is Q8_1-specific); the
  launcher passes `None` and always runs dense.
- Host-query K6V4 attention has no CPU implementation (fails closed).
- Speed and quality numbers are single-session measurements on a card that
  had another 13.4 GB process resident; the two arms ran back to back.

## Follow-up: graph kernel generalized beyond head_dim 256

The split-K graph kernel was hd=256-specialized (4 lanes per 32-block x 8
blocks = one full wave; K8V4 has the same constraint). The K6V4 kernel is now
instantiated for hd 64/128/256 (`..._hd64`, `_hd128`, `_hd256`, selected by
head_dim; other dims fail loud) with idle lanes clamped and zeroed in the Q
read, K decode, V decode and the partial-output store. WhiteCrow's graph
kernel was already head_dim-generic (runtime parameter), so it needed nothing.

New gates:
| gate | result |
|---|---|
| row parity at hd 64 / 128 / 256 | bitwise, m=2/3/4/8 each |
| model-level graph replay (`qwen35_packed_graph_replay_matches_eager`, k6v4 arm, hd 64) | capture + replay match eager, logits finite |

Note: the graph replay test's int8/int4 arms are RED on this tree for
pre-existing reasons unrelated to this work (reproduced at HEAD with the
changes reverted: "int8: replay logits non-finite"), so the k6v4 arm is gated
in isolation via a GRIM_GRAPH_REPLAY_ONLY=<format> filter added to that test.
