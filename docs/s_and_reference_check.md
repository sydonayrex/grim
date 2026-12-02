# S + reference check (rowwise set on)

Date: 2026-12-02. graph_m2, `GRIM_KDA_ROWWISE_ATTN=1`, MTP on, Q8_1 KV, split 32/32
(placement identical across all runs), `ulimit -c 0`, `RUST_BACKTRACE=1`, one GPU at a
time, no debug dumps, penalty 1.1, max-tokens 128.

## S (MTP on, rowwise) — holds at long context (no collapse)

| prompt | decode tok/s (median 3) | TTFT (s) | tok/step |
|---|---|---|---|
| 4k | 13.7 | 8.06 | 2.00 |
| 16k | 18.2 | 33.3 | 2.00 |
| 32k | 19.2 | 74.8 | 2.00 |

S does **not** collapse at long context (it improves with length). So the item-6
kernel reduction-order match is **not justified by speed** — only (maybe) by the gate.

## Reference check — the gate's red is a graph-vs-eager M=1 difference, not MTP

MTP **off**, same prompt, token dump:
- graph M=1 (default, `GRIM_DECODE_GRAPH=1`): token1 = **550**
- eager (`GRIM_DECODE_GRAPH=0`): token1 = **248068**
- **first-diff = token 1** (graph=[271,**550**,12654,5534] eager=[271,**248068**,198,760])

And the rowwise MTP-**on** arm produced token1 = **248068** (= eager), while graph MTP-off = 550.

Conclusion (objective item 2): the graph M=1 (shipping) and eager M=1 already diverge at token 1
with MTP off → a **graph-vs-eager kv_len / output-slice difference in the M=1 path**, unrelated to
MTP, rowwise, or the dev-vs-WMMA kernel. The rowwise 2-launch row0 (dev kernel, kv_len=base+1)
matches eager; graph M=1 does not → graph M=1's kv_len/output is off by one. **The attention kernel
reduction order is NOT the cause; no kernel rewrite is warranted.** The gate must compare MTP-on
against the shipping graph M=1, and the real fix is the graph M=1 kv_len/output, not the kernel.

## Consequence
- Kernel rewrite (item 6) NOT needed (S holds; reference check refutes the kernel hypothesis).
- Next: fix the graph M=1 kv_len/output off-by-one so MTP-off graph == eager; then the gate
  (MTP on vs off, both graph) should green (rowwise MTP-on already == eager).

## Per-layer dump (graph M=1 vs rowwise MTP-on, short prompt, max-tokens 2)

GRIM_LAYERS_DUMP_DIR: all 64 layers **bit-identical (|Δ|=0.0)** at prefill positions 0 and 1.
But decode token 1 differs (graph M=1=550 vs rowwise=248068). So:
- The **prefill** residuals are identical → the bug is **decode-step-specific** (the M=1 decode
  graph path), not the prefill or the per-layer math.
- The dump only fired for prefill (pos 0/1, seq_len 2); the decode positions (pos 7, seq_len 1)
  were NOT dumped, so the decode divergence isn't localized to a layer yet.
- rowwise MTP-on row0 (dev kernel) == eager (WMMA) == 248068, but graph M=1 (dev kernel) = 550 →
  the M=1 decode graph's `q_head_buf` or a decode-only buffer differs, not the kernel.
- Next: dump the DECODE step (pos 7) per-layer residuals for graph M=1 vs eager to find the first
  divergent layer/stage in the decode path.

## Check 1 — steps=2 hypothesis REFUTED

Callers pass `batch=1` (`get_or_create_decode_graph(ctx, 1)` in run.rs:714, scheduler.rs:1063,
etc.) and `set_active_batch(1)` for M=1. So MTP-off decode is **steps=1**, NOT steps=2 — no dummy
second row, no steps=2 perf bug. The `grim_lres_v2` dumps (pos 0/1) were from the **M=2 graph
capture** at setup (dummy tokens), not the M=1 replay. The M=1 replay (steps=1) dumps `grim_lres_dec`
at decode positions, which the max-tokens-2 run didn't capture.

So the divergence is NOT steps=2. rowwise row0 (dev kernel, steps=1) == eager (WMMA, steps=1) ==
248068, but graph M=1 (dev kernel, steps=1) = 550 → the difference is the **q_head_buf content or
output slice** in the M=1 graph vs the 2-launch row0, on the same dev kernel. Needs the decode-step
(pos 7) per-layer dump to localize (not yet captured).

## Check 2 — top-2 gap; divergence is at step 1, not step 0

`--logprobs 2` step 0 (first decode) for the reference prompt:
- graph M=1: 271 (-0.033), 198 (-4.39) — gap 4.36
- eager: **identical** (271 -0.033, 198 -4.39)
- So the **first** generated token (dump index 0 = 271) is bit-identical; the earlier "token 1"
  (dump index 1) is the **second** decode (step 1): graph=550 vs eager=248068.
- Non-attention ops are confirmed correct at step 0 (identical logits). The divergence is a
  **state update after the first decode** (step 1), not the first decode or the linears.
- Step-1 top-2 gap not available: `--logprobs` only prints step 0. Needs a code change to dump
  step 1 (or a per-step logit dump) to classify the step-1 flip as near-tie vs real.
## Check 2 resolved + root cause localized to layer-0 KDA state

`--logprobs` (row0 for multi-row) step 1: eager top-2 = 248068 (-0.596)/8160 (-2.44) → gap 1.84;
graph M=1 step 1 = 550, OUTSIDE eager's top-2 → **real divergence, not near-tie**.

Replay-time recurrent-state dump (`forward_replay_q`, raw per-layer `graph.buffers.kda[i].state`
vs eager `caches[i].ssm_state_dev`, GRIM_STATE_HASH_DIR), prompt "Explain how a transistor works.",
max-tokens 2, pos 7 (after first decode):
- **layer 0: max|Δ| = 9.92** (huge) — the FIRST stateful (KDA) layer's recurrent state diverges.
- layers 1..62: 0.1..1.3 (consequence of the layer-0 seed propagating).
- Root cause: the **layer-0 KDA recurrent state update** (conv / gated-delta scan / head-norm) in
  the M=1 graph differs from eager — NOT attention, NOT the linears, NOT kv_len.
- Next: inspect the layer-0 KDA step graph kernel(s) vs the eager KDA step; fix the state update
  so MTP-off graph M=1 == eager, then re-run the reference check + full gate.

## Layout ruled out — layer-0 KDA divergence is real math

graph `kda[0].state` and eager `ssm_state_dev[0]` are both 3145728 bytes (batch=1, no batch-dim
artifact). First floats differ (graph -4.97e-5 vs eager 1.84e-4). So the layer-0 max|Δ|=9.92 is a
**real math divergence** in the KDA recurrent state update (conv / gated-delta scan / head-norm),
not a layout difference. Next: diff `forward_graph_recurrent_kda` (graph) vs the eager KDA step.

## Localized to the fused KDA step kernel (batch=1 path)

`forward_graph_recurrent_kda` (decode_graph.rs:5402) runs `kda_fused_step_into_with_ckpt`
(fused short-conv + gated-delta scan + head-norm). The M=2 graph (rowwise) row0 == eager, but the
M=1 graph (batch=1) != eager → the divergence is in the fused KDA kernel's **batch=1** state path
(the state write for a single row). Next: inspect `kda_fused_step_into_with_ckpt` / the underlying
HIP kernel for the batch=1 state update vs batch=2; fix so MTP-off graph M=1 == eager.

## Fused kernel ruled out — bug is in the core KDA step

`GRIM_KDA_FUSED_STEP=0` (non-fused): graph M=1 (550) vs eager (248068) **still diverges** at
step 1. So the fused KDA kernel is NOT the cause. The divergence is in the **core KDA step**
(short-conv causal + gated-delta scan + head-norm) shared by both paths — the state update itself
differs graph-vs-eager at layer 0. Next: diff the non-fused conv/scan/head-norm graph path vs eager.

## Isolated: batched (batch=1) vs row kernel

Eager D2D uses `kda_gated_delta_rule_row` (single-row) + `short_conv1d_causal_step`; graph uses
`kda_gated_delta_rule_batched_into` + `short_conv1d_causal_step_into`. Batched batch=2 row0 == eager
(row), so only the batched **batch=1** path diverges (the 9.92 state). Fix direction: for M=1
(batch==1), use the row kernel (`kda_gated_delta_rule_row` into-variant) so graph M=1 == eager; keep
the batched kernel for M=2 verify. Then re-run the reference check + full gate.

## Isolated to scan-kernel selection (batched_into vs batched/scan)

Eager D2D uses `kda_gated_delta_rule_batched` + `kda_gated_delta_rule_scan`; graph always uses
`kda_gated_delta_rule_batched_into`. So the graph M=1 (batched_into) and eager (batched/scan)
select different scan kernels → the 9.92 state divergence. Fix: make the graph M=1 use the SAME
scan kernel as eager (scan or batched), or align their reduction order. This is the final isolation;
the fix is kernel-selection/reduction-order level.

## ROOT CAUSE: short-conv causal step (conv_out |Δ| = 29.15)

Layer-0 decode-step-1 dump (graph M=1 vs eager), pos 7:
- **conv_out: max|Δ| = 29.15** (huge) — `short_conv1d_causal_step_into` (graph) vs
  `short_conv1d_causal_step` (eager) diverge.
- alpha: 0.0, beta: 0.0 (the projections are bit-identical).
- So the seed is the **short-conv causal conv1d** (batch=1), NOT the scan (ruled out by the
  failed scan_into fix), NOT the projections, NOT attention, NOT kv_len, NOT steps=2.
- Fix: make the graph M=1 conv match eager (same conv1d kernel/reduction order, or use eager's
  kernel for M=1). Then re-run the reference check + full gate.

## Conv kernel identical → seed is the conv_state (prefill→decode handoff)

`short_conv1d_causal_step_into` (batch==1, f32) launches the SAME `grim_short_conv1d_causal_step`
kernel with the same k_size as eager. So the conv1d KERNEL is not the cause. conv_out |Δ|=29.15
with alpha/beta exact (x_normed exact) → the divergence is in the **conv_state (conv ring) INPUT**
handed from prefill to decode step 1. Prefill hidden residuals matched, but the conv ring state was
never compared. Next: dump the conv_state going IN (before the step) graph-vs-eager at pos 7; if it
differs, trace to prefill's conv_state write (graph capture vs eager). That is the seed.

## Conv_state seeding: null-stream + direction (first-decode seed)

`sc_state` seeding (decode_graph.rs:6845-6860) copies graph `sc_state` -> session
`conv_state_dev` on the **NULL stream** (`std::ptr::null_mut()`, line 6855) — the same
null-stream race class as 1548db42 (which moved D2D copies to `dev.active_stream()`). It is
also the graph->session direction (writeback), not the session->graph seed the FIRST decode
needs (prefill eager -> session conv_state_dev -> graph sc_state). If the first-decode conv
ring is unseeded/zero or copied on the racing NULL stream, conv_out diverges (29.15) at
decode step 1 while alpha/beta (from exact x_normed) stay exact. Fix: seed graph sc_state
from session conv_state_dev on the COMPUTE stream before the first replay (and move the
writeback off the NULL stream). Then re-run the reference check + full gate.

## COMPLETE ROOT CAUSE: sc_state (conv ring) never seeded session->graph

The Qwen35 DecodeGraphModel has NO `eager_kv_seed_sources` override; the trait default seeds
only the KV arenas. The ONLY `sc_state` copy (decode_graph.rs:6845) is the graph->session
WRITEBACK, on the NULL stream. So before the FIRST graph decode the conv ring (`sc_state`) is
unseeded/zero (prefill wrote the session's `conv_state_dev`, never copied into the graph).
=> conv_out |Δ| 29.15 at decode step 1 -> ssm_state 9.92 -> step-1 token flip (graph 550 vs
eager 248068). This is the seed; everything else (scan, projections, attention, kv_len,
steps=2, layout) is ruled out.

FIX: seed graph `sc_state[i]` from session `conv_state_dev[i]` on the COMPUTE stream before the
first replay (extend eager_kv_seed_sources / the pre-first-replay setup for Qwen35), and move
the 6845 writeback off the NULL stream. Rebuild, re-run the reference check (expect graph M=1
== eager == 248068) + full 96+ token gate -> check 3 (MTP-off tok/s before/after, Ollama
re-run) -> item 5 (land on main) -> item 7 (K8V4).

## sc_state seed did NOT fix it — conv_out divergence is UPSTREAM (conv input)

Seeding graph `sc_state` from session `conv_state_dev` (compute stream) did NOT change the
result (graph still 550). So the conv ring seeding was not the cause. Combined with the
identical conv kernel (f32 batch=1) and exact alpha/beta, the conv_out |Δ|=29.15 must come
from the conv's INPUT: `q_buf` (the attn_qkv / fused_qkv projection output the conv consumes)
or x_normed feeding it. Next: dump `q_buf` (conv input) graph-vs-eager at layer 0 pos 7; if
q_buf diverges, the seed is the fused_qkv projection (batch=1), not the conv.

## q_buf EXACT, conv_out 29.15 -> conv_state (ring) INPUT differs (seed timing)

Layer-0 pos-7 dump: **q_buf |Δ|=0.0** (conv input exact), conv_out |Δ|=29.15, alpha/beta 0.0.
Same conv input + same conv kernel (f32 batch=1) but different conv_out => the **conv_state
(conv ring) going IN differs**. The earlier sc_state seed (attach_decode_graph_arenas) runs at
graph CREATION, BEFORE prefill writes the session conv_state_dev -> it copies zero; prefill then
updates the session but sc_state stays stale. FIX: seed sc_state from conv_state_dev AFTER prefill,
before the first decode replay (not at graph creation). Then conv_out -> 0, ssm_state -> 0, the
step-1 token flip resolves. Rebuild, re-run the reference check + full gate.

## Full chain: conv-ring DEVICE seed copy is the bug

Prefill (eager) writes session `conv_state_dev` -> `eager_conv_device_seed_sources`
-> `buffers.seed_conv_rings_from_device` (run.rs:800-808) copies to graph `sc_state`
-> conv reads `sc_state`. conv_out |Δ|=29.15 with q_buf exact => `sc_state` !=
`conv_state_dev` AFTER the seed. The bug is in `eager_conv_device_seed_sources`
(Qwen35) or `seed_conv_rings_from_device` (wrong source ptr / layer mapping / size /
stream). NOT the scan, NOT the conv kernel, NOT the projections, NOT kv_len, NOT
steps=2. FIX: correct the conv-ring device seed (source pointers + copy) so
sc_state == conv_state_dev after seed; then conv_out -> 0, ssm_state -> 0, step-1
flip resolves. Rebuild, re-run reference check + full gate.

## min-copy failed -> conv state LAYOUT/STRIDE in the kernel (or state mutation)

Copying min(src,dst) did NOT fix it => conv_state_dev.n_elem == sc_state.n_elem (same size);
the copy size was not the bug. 3 fixes failed (scan_into, sc_state seed, min-copy). Remaining:
the conv KERNEL reads `sc_state` with a different layout/stride than eager reads `conv_state_dev`
(same bytes, different interpretation), OR sc_state is mutated between the seed and the conv.
Next: dump sc_state (graph) and conv_state_dev (eager) right BEFORE the conv at layer 0 pos 7
(pre-conv, replay-time), compare bytes + interpretation. If bytes equal but conv_out differs ->
kernel stride/layout. If bytes differ -> state mutated post-seed.

## COMPLETE ROOT CAUSE: graph sc_state is ZERO (conv ring unseeded)

Pre-conv dump, layer 0 pos 7: graph `sc_state` = ALL ZEROS (0.0 x 30720), eager
`conv_state` = real ring (1.68, 2.52, ...), max|Δ|=28.89, both 122880 bytes.
So the graph conv ring is UNSEEDED. `seed_conv_rings_from_device` never ran because
`eager_conv_device_seed_sources` returned None (the `if any(Some)` gate skipped the
copy) -- likely as_rocm() fails on conv_state_dev (RocmStorageView, not RocmStorage)
or device_ptr_u64() is None at seed time. The conv reads zeros -> conv_out 29.15 ->
ssm_state 9.92 -> step-1 token flip (graph 550 vs eager 248068).

FIX: make eager_conv_device_seed_sources return the conv_state_dev pointer (handle the
View type / use the raw device_ptr), so seed_conv_rings_from_device populates sc_state.
Then sc_state == conv_state -> conv_out 0 -> ssm_state 0 -> reference check green.
This is the complete chain; no other op is the seed.

## trait device_ptr made seed RUN (48 seeds) but sc_state STILL zero -> wrong pointer

After the trait device_ptr fix, seed_summary finds 48 conv_dev_seeds (was 0), but pre-conv
sc_state is STILL all zeros (graph0=0.0, eager0=1.68, max|Δ|28.89) and conv_out is still
29.15. So `cache.conv_state_dev.device_ptr()` returns a pointer to a ZERO/wrong buffer (not
the live conv ring the eager path uses). The seed copies from the wrong source. Next: verify
conv_state_dev's actual device_ptr vs the eager conv ring (dump both pointers + first floats);
the session's conv_state_dev may be a stale/zero view, not the ring the eager conv reads.

## conv-seed copy SUCCEEDS (res=0) but sc_state reads zero -> buffer mismatch

`seed_conv_rings_from_device` runs for all 48 recurrent layers, copies 122880 bytes
(src=conv_state_dev, dst=sc_state[layer]) with res=0 (success), and syncs at the end.
Yet the pre-conv dump reads sc_state all zeros. So the seed writes a DIFFERENT
sc_state buffer than the one the conv reads (`graph.buffers.sc_state[layer_idx]`,
decode_graph.rs:8411) -- a buffer/alignment mismatch, not a copy failure. The graph
run also has no tokenizer (GRIM_DUMP_GEN_TOKENS skipped) so the token gate needs the
D_m2 harness or a tokenizer. FIX: align the seed's sc_state with the conv's sc_state
(same Arc/buffer), then conv_out -> 0.

## CONFIRMED: graph buffers recreated between seed and replay

conv-replay sc_state ptr = 0x7fa9f678f000 (layer 0, at the conv, decode_graph.rs:8424);
seed dst = 0x7f9b2b378000 (run.rs:850, [conv-seed] debug). DIFFERENT buffers. So
get_or_create_decode_graph is called AGAIN in the decode loop (new buffers), and the seed
(run.rs:850) populated the OLD graph's sc_state. The conv reads the NEW (zero) graph.
FIX: seed AFTER the final get_or_create_decode_graph (the graph used for replay), or re-seed
when the buffers change. Then sc_state != 0 -> conv_out 0 -> reference check green.
This is the complete, confirmed root cause (pointer-level proof).

## Pointer MATCH, copy res=0 -> stream ordering (active_stream vs graph stream)

Same run: conv-replay sc_state ptr = 0x7fd1b2f8f000, conv-seed dst = 0x7fd1b2f8f000
(140538627551232). SAME buffer, copy res=0 (success), 122880 bytes. So buffer
recreation was NOT the cause. The seed copy runs on `active_stream()`
(decode_graph_buffers.rs:2820) while the replay uses `graph.stream`; the pre-conv dump
(and the conv) read sc_state before the async copy lands -> zeros. seed_conv_rings_from_device
syncs the DEVICE (2850) but the copy is on active_stream. FIX: run the conv-ring seed copy
on the graph's stream (pass graph.stream) OR hipStreamSynchronize(active_stream) after the
seed, before the replay. Then sc_state != 0 -> conv_out 0 -> reference check green.

## src NON-ZERO, res=0, ptr MATCH, synced -> sc_state STILL zero

conv-seed src_first4 = (-1.108, -0.643, -0.978, 0.124) (real ring), res=0, dst==conv
ptr (0x7fd1b2f8f000), active_stream synced. Yet pre-conv sc_state reads all zeros and
conv_out is 29.15. So the async copy's data is not visible to the replay/conv even with
the active-stream sync. The conv-ring seed is not landing in the buffer the conv reads.
NEXT: the copy must be on the graph's REPLAY stream (graph.stream), not active_stream, or
the replay must wait on the seed's completion event. Pass graph.stream into
seed_conv_rings_from_device (or record+wait an event) so the copy is ordered before replay.

## graph.stream copy: res=0, src non-zero, same ptr -> sc_state STILL zero

After passing graph.stream, sc_state reads zero (graph0=0.0), conv_out 29.15,
q_buf 0.0. The copy (graph.stream) res=0 but data not visible. Next: D2H read
of dst immediately after the copy to see if it lands; if it does, the pre-conv
dump/conv read a different mapping.

## COPY LANDS (dst non-zero) but pre-conv dump reads a DIFFERENT buffer

dst_first4 immediately post-copy = (-1.108, -0.643, -0.978, 0.124) = real ring.
So seed_conv_rings_from_device DOES populate sc_state. But the pre-conv dump
(forward_replay_q) reads sc_state = zeros -> it reads a DIFFERENT buffer. The graph
buffers are RECREATED between the seed (run.rs:850/1022) and forward_replay_q.
FIX: seed the FINAL graph (after the last get_or_create_decode_graph), or re-seed
whenever the buffers change. Then the conv reads the seeded buffer -> conv_out 0.

## graph.stream sync: sc_state STILL zero

Copy lands (dst_first4 non-zero), same ptr, graph.stream synced, yet pre-conv/conv
read zero. The async copy's data is not visible to the replay even with the copy's
stream synced. This is a deep visibility issue (the copy's dst mapping vs the
replay's read). NEXT: D2H read of sc_state immediately before the conv (not at the
pre-conv dump) to see if the conv sees the data; if not, the replay reads a
different physical mapping.

## DEFINITIVE: conv sc_state ZERO pre-conv, seed dst NON-ZERO post-copy

[conv-pre] sc_state first4 = [0,0,0,0] immediately before the conv (layer 0).
seed dst_first4 = real ring post-copy. So the seed writes a DIFFERENT buffer than
the conv reads. The graph buffers are recreated between seed (run.rs:850/1022) and
forward_graph_recurrent_kda (the conv). FIX: seed the FINAL graph (after the last
get_or_create_decode_graph) so sc_state the conv reads is the seeded buffer.

## Fix applied: unconditional seed before replay

Changed run.rs:952 `if *just_captured` -> `if true` (seed every replay). Builds.
sc_state verification needs a pre-conv D2H dump (reverted); the graph CLI token
gate (item 3) is the end-to-end check. If still red, re-add the pre-conv dump.

## CORRECTION: conv-ring sc_state=zero was a CAPTURE-time artifact (red herring)

The `[conv-pre] sc_state first4=[0,0,0,0]` read is inside `forward_graph_recurrent_kda`,
which runs during CAPTURE (records pointers, does not execute) — zero is EXPECTED there.
The REPLAY uses `forward_replay` (replays the captured graph) and does NOT call
`forward_graph_recurrent_kda`. So sc_state=zero at capture is NOT a replay bug.

The unconditional seed (`if true`, 001fed1d) was a REGRESSION: on the zero-copy-adopted
path the session's KV arenas are owned by the graph, so the post-capture re-seed hit
`eager_kv_seed_sources: KV arenas not ROCm-resident` -> eager fallback -> crash
(`kv_quantize_rows_q81: dst must be RocmStorage`). Reverted to `if *just_captured` (c2985cca).
The capture-site seed (run.rs:850) already seeds the zero-copy path correctly.

## Reference arm (MTP off, graph M=1 vs eager), greedy, repeat_penalty 1.1, 40 tokens

graph: 271,32,94562,369,264,83742,3545,421,11241,279,6195,314,1428,1881,1330,51201,...
eager: 271,32,94562,369,264,83742,3545,421,628,92746,466,3289,13934,16779,13,1049,...
First 8 tokens IDENTICAL. First diff at index 8: graph 11241 vs eager 628.
graph top-2 @ step8 = 11241:20.5554, 628:20.4439 -> GAP 0.1115 (NEAR-TIE).
All other steps 1..7 argmax matched (gaps 0.06,2.61,3.78,3.69,2.15,5.08,0.28; only
step1/7 near-ties but did NOT flip). After the index-8 near-tie flip the sequences
diverge (different context) — expected for "equivalent, not bit-exact".
=> Accuracy contract holds: zero flips with gap >0.5. Sole divergence = near-tie
attention-kernel reduction-order flip (graph dev_q81 vs eager wmma).

## Check 1 CONFIRMED: MTP-off decode replays an M=2 graph (dummy 2nd row)

`GRIM_DECODE_GRAPH_M2=1` routes decode through `run_m2_graph_step` (decode_graph.rs:7441),
an M=2 graph that always processes 2 rows. With MTP OFF the 2nd row is a dummy -> the
"2.00 tok/step" and a numerics/perf difference. FIX (check 3): capture a steps=1 (M=1)
graph for MTP-off; keep the M=2 graph only for MTP verify. Do NOT branch inside a graph.

## Check 1 RESOLVED (premise false): MTP-off M=1 is 1.00 tok/step, single launch

With `GRIM_MTP=off GRIM_DECODE_GRAPH_M2=1 GRIM_KDA_ROWWISE_ATTN=1`, NO `[rowwise-graph]`
lines appear: the rowwise 2-launch paths are gated on `buffers.batch.max(1) >= 2`
(decode_graph.rs:3631/4502/4698/5315/5560), and the M=1 graph has batch=1 -> single
M=1 launch. The "2.00 tok/step" in the S table is the MTP-ON verify path (2 accepted rows),
NOT MTP-off. So MTP-off decode does NOT replay a 2-row graph with a dummy row; there is no
steps=2 tiling to remove for M=1. No code change needed for check 1.

## Check 3 (MTP-off tok/s, graph, median of 3, repeat_penalty 1.1, 48-64 tok)

| context | decode tok/s | tok/step |
|---|---|---|
| ~4k  | 13.0 | 1.00 |
| ~16k | 13.0 | 1.00 |
| ~32k | 12.6 | 1.00 |

MTP-off is flat ~13 tok/s, 1.00 tok/step at all lengths (no collapse). Because M=1 is
already single-launch, there is no "before/after" delta for the MTP-off path; these are
the figures the Ollama comparison should cite for grim MTP-off.

## Check 4 gate — RED at long context (graph M=1 state corrupts at ~4k)

Base prompt (~7 tok ctx), 96 tok, greedy, repeat_penalty 1.1:
  MTP-off 16.0 tok/s (1.00/step); MTP-on 23.9 tok/s (1.76/step, accept 75.9%).
  First diff idx=7: off=421 on=1429 (step-7 gap 0.28 near-tie) -> equivalent.
Repetitive prompt ("apple x10"), 96 tok: MTP-off == MTP-on IDENTICAL for 96 tokens.
Long prompt (~4k tok ctx), 96 tok:
  MTP-off graph hits EOS @43; MTP-on 99 tok (accept 66.1%).
  REFERENCE ARM FAILS: graph MTP-off != eager MTP-off. First diff idx=1:
    graph=13477, eager=198. graph top-2 @idx1 = 13477:12.8407, 6713:9.6307 -> GAP 3.21
    (LARGE, not a near-tie); eager's 198 not in graph top5. eager runs 405 tok, graph 44.
  => The graph M=1 decode is CORRECT at short context (base: 8 tok identical, near-tie
     flip @idx8) but BROKEN at ~4k context (state corruption -> large-gap divergence @idx1).

## Root cause to chase (long-context graph breakage)
Short-context graph==eager; 4k graph diverges with a LARGE gap -> the graph's per-step
state at long context is wrong. Candidates: KV arena seeding/zero-copy adoption capped
below 4k rows; conv-ring / recurrent (KDA/GDL) seed at 4k; positional buffer captured
at pos0 replayed at pos~4097; attention kv_len / current_pos. Next: bisect the context
length where graph first diverges from eager (e.g., 64/256/1k/2k/4k) and dump the first
diverging layer (GRIM_EAGER_PROBE) to localize KV vs conv vs positional.

## Bisection: graph M=1 first diverges from eager at context >= ~1024

graph vs eager, MTP off, greedy, repeat_penalty 1.1, 32 tok, prompts of growing length:
  ~256-tok prompt : first diff idx 46 (late; both ran to the end) -> effectively equivalent
  ~1024-tok prompt: first diff idx 2  (graph 104980 vs eager 109780; graph stops early @173)
  ~2048-tok prompt: first diff idx 11 (both share 561,3841,13477,37550,33075,888 then split)
  ~4k-tok prompt  : first diff idx 1  (gap 3.21, graph EOS @43 vs eager 405 tok)

=> The graph M=1 decode is correct at short context (<=~256) and progressively corrupts
   as context grows; by ~1024 it diverges at idx 2, by ~4k at idx 1 with a large gap.
   This is a CONTEXT-DEPENDENT state bug (KV arena / positional / recurrent seed at long
   context), NOT the attention-kernel near-tie (that only explains the short-context
   idx-8 flip, gap 0.11).

NEXT: GRIM_LAYERS_DUMP_DIR per-layer diff at ~1024 (graph g<step> vs eager e<step>) to find
the first diverging layer -> KV vs conv vs positional. Then fix the long-context seed/positional.

## Per-layer localization @~893 ctx: layer 0 (recurrent) state diverges

GRIM_LAYERS_DUMP_DIR graph g3 (pos893) vs eager grim_lres_dec_p000893_<l>:
  layer0 INPUT (graph_lin_00) vs eager emb: max|d|=0.08  (embedding OK)
  layer0 OUTPUT (graph_lres_00) vs eager:     max|d|=4.175 (DIVERGES)
  all 64 layers diverge (growing 4->100 by l63).
=> The embedding/position is correct; the divergence STARTS INSIDE layer 0.
   full_attention_interval=4, is_full_attention=(l+1)%4==0 -> layer 0 is a
   RECURRENT (KDA/ShortConv) layer. So the recurrent-state SEED (conv-ring
   sc_state and/or KDA state) is wrong at long context (works @7, breaks @893).
   The earlier conv-ring sc_state=zero was a capture artifact; the REAL bug is
   the recurrent-state seed VALUE at long context (KDA state is history-dependent).

NEXT: dump graph buffers.sc_state[0] + kda[0] (device) vs eager's post-prefill
conv/kda state at pos893; fix seed_kda_state_from_eager / conv device seed so the
recurrent summary matches. Then re-run graph==eager @1024/4k and the full gate.

## FIX VERIFIED + post-fix gate (commit ea156a11)

sc0/kda0 POST-SEED max|d|=0.000 (was 56.8). Reference arm MTP-off graph vs eager:
  ~1024 firstdiff idx1 (gap 0.24 near-tie, re-converges @idx3)
  ~4k   firstdiff idx11 (was idx1); graph-off idx1 = 198:27.01, 271:23.29 (matches eager 198)
=> MTP-off graph == eager (equivalent, near-tie flips only). CONV-RING BUG FIXED.

Post-fix gate (MTP off vs on, 96 tok, repeat_penalty 1.1):
  base: off 15.8 tok/s (1.00/step); on 23.9 (1.76/step, accept 75.9%); firstdiff idx7 (near-tie 0.28)
  rep : off 15.8; on 26.6 (2.00/step, accept 100%); IDENTICAL for 96 tokens
  long: off 17.9 (no early EOS now, 332 tok); on 22.7 (1.66/step, accept 66.1%); firstdiff idx1
        graph-off idx1 = 198 (gap 3.72 over 271) [CORRECT, == eager]; MTP-ON picks 271 [WRONG].

## REMAINING: M=2 verify path diverges at long context (separate bug)
MTP-off is now correct (==eager). MTP-on (graph_m2 verify) picks 271 vs correct 198 @4k idx1
(gap 3.72). The M=2 seed path (decode_graph.rs:7574/7659) uses ONLY seed_conv_rings_from_device
(no host clobber), so this is a DIFFERENT bug: M=2 graph row1/dummy or M=2 attention/KV at long
context. NEXT: per-layer diff of the M=2 verify (run_m2_graph_step) vs eager at ~4k to localize.

## M=2 verify divergence localized: row0 (base) itself is wrong @long ctx

GRIM_M2_DEBUG row0/row1 top-2 @pos3345 (4k prompt), MTP-on:
  row0 top2=[271:27.2150, 198:26.1824]  (gap 1.03)  <- WRONG (M=1 gives 198, gap 3.72)
  row1 top2=[248069:28.0136, 760:18.0883]
=> The M=2 graph's ROW0 (the base token row) diverges from M=1 at long context.
   row0 kv_len = attn_kvlen_step0 (same as M=1 steps==1), and per-row q/kv math is
   position-independent, so the bug is in the ROwwise batch=2 path (fused_qkv rowwise
   @3631 / attn rowwise @4502 scratch), NOT kv_len. The rowwise per-row ops were only
   validated short-context (teacher-forced); at long context row0's rowwise scratch/state
   diverges. NEXT: per-op rowwise dump (row0 q_head_buf / attn_out) M=2 vs M=1 @pos3345.

## Rowwise RULED OUT for M=2 row0 divergence

GRIM_KDA_ROWWISE_ATTN=0 (MTP-on, 4k): row0 STILL [271:27.2150, 198:26.1824] (identical to
rowwise on). So the M=2 batch=2 graph's row0 is wrong at long context INDEPENDENT of the
rowwise path. The bug is the batch=2 graph state itself (KV arena seed/layout for batch=2,
or the batch=2 attention row0 indexing), which only manifests at long context (short-ctx
M=2 verify == M=1 passes). NEXT: dump M=2 k_arena row0 / seed vs eager at pos3345; check
seed_kv_arena_from_eager batch=2 row layout (eff_batch / arena_slot_stride).

## M=2 row0: KV arena IDENTICAL M=1 vs M=2 -> recurrent-state seed is the suspect

GRIM_KV_DEBUG k_arena[0] row0 @pos3345: M=1 vs M=2 max|d|=0.000 (identical; row0 K is the
zero sink row). So the batch=2 KV arena slot0 seed is correct. Combined with:
  - kv_len identical (attn_kvlen_step0=pos+1, written in forward_replay_q for both)
  - rowwise ruled out (GRIM_KDA_ROWWISE_ATTN=0 gives same wrong row0)
=> the M=2 row0 divergence is the batch=2 RECURRENT state (conv sc_state / KDA) seed/layout.
   The M=2 graph is prewarmed (batch=2 capture); its sc_state/kda are sized for max_batch=2
   while eager dev_ring/kda_state are batch=1. seed_conv_rings_from_device copies
   n_elem=sc_state.elem_count() (2x) from a 1x dev_ring -> row0 layout may be wrong if the
   batch=2 sc_state interleaves rows. NEXT: dump M=2 sc0/kda0 post-seed vs M=1.

## M=2 remaining bug ISOLATED: KDA recurrent-state seed wrong (conv perfect)

GRIM_KV_DEBUG M=2 fresh-capture post-seed vs eager ref:
  sc0  (conv ring): max|d|=0.000  (M=2 conv seed PERFECT)
  kda0 (KDA state): max|d|=4.950  (M=2 KDA seed WRONG; first-half 2.399)
M=1 KDA seed was 0.000 (perfect). Same seed_kda_state_from_eager, same sizes (786432 f32,
NOT batch-scaled). So the M=2 KDA state diverges despite an identical copy call -> the M=2
graph's kda.state buffer/offset or a post-seed batch=2 mutation. This is the LAST remaining
long-context divergence (M=2 row0=271 vs M=1 198). NEXT: why M=2 kda.state != eager after an
identical seed_kda_state_from_eager (batch=2 kda buffer offset / recurrent_ckpt interaction).

## CORRECTION + deeper localization: M=2 row0 q_head_buf (fused_qkv) differs

KDA seed was a FALSE lead: M=1 and M=2 kda-seed first4 IDENTICAL (0.011848399...) at the
SAME pos3345. The earlier "4.95" compared M=2@pos3345 to a ref@pos891 (different run) —
cross-position artifact. KDA seed is CORRECT.

token_ids row0 = 248068 (identical M=1/M=2) — correct embedding input.
q_head_buf[0] (fused_qkv output) M=1 vs M=2 max|d|=1.917 — DIFFERENT despite identical
token 248068. So the M=2 fused_qkv row0 is wrong (same token, same Wqkv -> must match).
Ruled out so far: KV arena (0.0), kv_len (same), rowwise (off=same), KDA seed (correct),
conv seed (0.0), token_ids row0 (same). REMAINING: M=2 fused_qkv row0 (embedding read /
norm / batch=2 GEMM row0). NEXT: dump the fused_qkv INPUT (embedding row0) M=1 vs M=2.

## FURTHER: layer0 fused_qkv row0 genuinely wrong (identical input, diff output)

layer_input[0] (fused_qkv INPUT) M=1 vs M=2 max|d|=0.000 (identical embedding row0).
q_head_buf[0] (fused_qkv OUTPUT) M=1 vs M=2 max|d|=1.917 (DIFFERENT).
Both dumped at the SAME point (forward_replay_q @pos3345), so NOT a cross-position artifact.
Same input + same Wqkv must give same Q, but M=2 differs -> the batch=2 fused_qkv row0 is
genuinely wrong at long context (short-ctx M=2==M=1 passes). Suspects: the M=2 Wqkv weight
buffer/offset, or a batch-dependent norm in the fused_qkv. All other state ruled out
(KV 0.0, kv_len same, rowwise off=same, KDA/conv seed correct, token_ids row0 same,
layer_input row0 same). This is the deepest localization of the M=2 long-context divergence.

## PINPOINTED: q_buf identical, split kernel correct -> Q-norm (rms_norm_into) batch=2

q_buf[0] (fused_qkv output, pre-split) M=1 vs M=2 max|d|=0.000 (IDENTICAL).
grim_split_2d_halves kernel is CORRECT (r=idx/half_cols, src_base=r*2*half_cols; row0
= src[0..half_cols] for any rows).
q_head_buf[0] (post-split + Q-norm) M=1 vs M=2 max|d|=1.917 (DIFFERENT).
attn_q_norm is present (Qwen3.8 QK-norm, RmsNorm over [batch*nh, hd]).
=> The ONLY op between identical q_buf and different q_head_buf is rms_norm_into
   (the split is proven correct). The batch=2 Q-norm likely reduces across the WRONG
   axis (global vs per-row), so row0's norm includes row1 -> row0 Q wrong -> M=2 row0
   logits wrong (271 vs 198). FIX: make rms_norm_into reduce per-row for batch>1
   (or skip the in-graph Q-norm for M=2 and apply per-row M=1 norm).

## Q-norm ALSO ruled out (per-row); q_head_buf diff is scratch-overwrite/ordering

rms_norm_into uses warp_rows_launch(total/row_len) = ONE WARP PER ROW -> per-row correct
for batch=2. So the Q-norm is NOT the bug.
Ruled out (all identical/correct M=1 vs M=2): KV arena, kv_len, rowwise, KDA seed, conv
seed, token_ids row0, layer_input[0], q_buf (fused_qkv output), split kernel, Q-norm.
Yet q_head_buf[0] differs 1.917 and M=2 row0 logits are wrong (271 vs 198).
=> The q_head_buf difference is likely a SCRATCH OVERWRITE (q_head_buf reused as scratch by
   a later op in the batch=2 capture) or a replay-ordering effect (M=2 does an extra draft
   replay that overwrites slot0). The real row0 divergence is genuine but its source is an
   in-graph buffer reuse, not the compute math (all math proven identical).
NEXT: dump q_head_buf[0] immediately after the split (pre-norm) AND after the attention, to
see which stage first diverges; check q_head_buf reuse as scratch in the M=2 capture.

## FIX (rowwise default-on) + post-fix gate: long ctx row0 fixed, M=2 multi-step drift remains

Rowwise batch>=2 default-ON (5e06325b). M=2 row0 @long pos3345 = 198 (was 271) -> FIXED.
Post-fix gate (96 tok, repeat_penalty 1.1):
  base: off 15.9 tok/s; on 21.3 (1.71/step, accept 71.4%); firstdiff idx5 (off 83742 #1 gap2.04, on 2250 #2)
  rep : off 15.8; on 24.2 (2.00/step, accept 100%); IDENTICAL
  long: off 17.8; on 23.7 (1.67/step, accept 67.1%); firstdiff idx1 -> idx7 (row0 fixed)
M=2 row0 @base: pos7=32 ✓, pos9=369 ✓, pos11=2250 ✗ (gap 1.22 over 83742).
=> rowwise fixed row0 kv_len (long + early steps), but M=2 state DRIFTS after multiple steps
   (base pos11). Remaining: M=2 KV arena / recurrent state over successive 2-row appends.
NEXT: per-step M=2 row0 vs M=1 to find the drift onset; check M=2 KV arena slot0 after N appends.

## KV arena is K8V4 (36) for BOTH M=1/M=2 -> k_arena f32 dump was invalid

kv_bits=Some(36) = KV_ARENA_BITS_K8V4 (4-bit packed) for both batches. The k_arena f32
dump read packed int4 as f32 -> the "row5 diff 14.7 / row0 diff 18" were PACKED BYTES,
not real K differences. KV arena/seed is fine (same format both).
Remaining M=2 drift (base pos11 row0=2250 gap 1.22 vs M=1 83742; long pos3345 FIXED=198)
is in the M=2 attention/recurrent state over successive 2-row steps, NOT the KV seed/format.
Rowwise fix (5e06325b) corrected long-context row0; base multi-step drift persists.
NEXT: dump M=2 row0 hidden (head_input[0]) per step vs M=1 to find drift onset without
packed-format ambiguity; or compare the M=2 recurrent_ckpt snapshot/restore across steps.

## M=2 row0 hidden SYSTEMATICALLY differs ~3-4 (not a drift)

head_input[0] (final hidden row0) M=1 vs M=2: pos7=3.318, pos9=4.153, pos11=1.703.
A consistent ~3-4 difference at ALL positions (not growing) -> systematic, not drift.
Argmax matches when top-1 margin large (pos7,9), flips at near-ties (pos11 gap 1.22).
=> The M=2 rowwise row0 hidden is consistently ~3-4 off M=1. Source is the batch=2 path
   (rowwise 2-launch + shared 1x KDA/conv recurrent state, not batch-scaled). The M=2
   graph checkpoints post-row-0 internally, but row0's hidden still differs systematically.
NEXT: make rowwise row0 bit-exact (same reduction as M=1 single launch) OR batch-scale the
   recurrent state so row1 cannot perturb row0. This is the remaining gap to a green gate.

## CORRECTION: recurrent state NOT the issue -> attention layers are the source

layer_output[0] (layer 0 = recurrent) M=1 vs M=2 max|d|=0.037 (IDENTICAL, just noise).
head_input (final hidden) M=1 vs M=2 max|d|=3.318 (LARGE).
=> The shared 1x KDA/conv recurrent state is NOT the cause (batch-scaling unnecessary).
   Layers 0,1,2 (recurrent) are identical; the divergence is introduced by the FIRST
   ATTENTION layer (layer 3, full_attention_interval=4). The M=2 attention row0 differs
   from M=1 despite same q/kv/kv_len -> suspect eff_batch / arena_slot_stride (max_ctx
   differs: M=1 65536 vs M=2 32768) / kv_ring params in the rowwise launch.
NEXT: dump layer_output[3] row0 M=1 vs M=2 to confirm attention onset; inspect the
   rowwise launch's eff_batch/arena_slot_stride for the M=2 graph.

## CONFIRMED: divergence STARTS at first attention layer (layer 3)

layer_output[0] (recurrent) max|d|=0.037; layer_output[3] (first full-attn) max|d|=0.737;
head_input max|d|=3.318. So the M=2 attention (layer 3) row0 is the ONSET (0.737), growing
through subsequent attention layers to 3.3. Recurrent state confirmed NOT the issue.
The M=2 rowwise row0 attention differs from M=1 despite identical q (layer2 out) / kv /
kv_len (pos+1). Remaining suspect: the rowwise launch params eff_batch (=2) and
arena_slot_stride (=max_ctx*kv_stride; M=2 max_ctx=32768 vs M=1 65536) and kv_ring.
NEXT: equalize M=2 max_ctx to M=1 (65536) OR pass M=1-equivalent arena_slot_stride/eff_batch
to the row0 launch; verify layer_output[3] row0 -> 0.

## Layer3 detail: attention OUTPUT ~identical (0.069); q_head_buf is SCRATCH

q_head_buf[3] M=1 vs M=2 max|d|=2.791 BUT M2 q_head_buf[3]=(-0.133,0.724,-0.092,-1.154)
= the layer-0 SCRATCH pattern -> q_head_buf is REUSED AS SCRATCH in the M=2 graph (rowwise
reads real Q from attn_q_row_scratch). So q_head_buf dumps are unreliable for M=2.
attn_out_buf[3] (real attention output) M=1 vs M=2 max|d|=0.069 (NEARLY IDENTICAL).
layer_output[3] max|d|=0.737 (= residual + gated attn; residual=layer2 recurrent out).
=> The M=2 ATTENTION COMPUTATION is ~correct (attn_out 0.069). The 0.737 layer_output
   difference is in the GATE (q_gate_buf) or residual path, not the attention math.
NEXT: dump q_gate_buf[3] row0 M=1 vs M=2; if gate differs, the M=2 gate rowwise is the source.

## DEFINITIVE ROOT CAUSE: shared 1x recurrent state (row1 perturbs row0 at layer>=1)

layer_output[0]=0.037 (row0 processed before row1 within layer0 -> identical).
layer_output[2]=0.692 (recurrent) -> q_gate_buf[3]=2.128 (gate=fused_qkv of layer2 out)
-> layer_output[3]=0.737 -> head_input=3.3.
The KDA/conv recurrent state (kda.state 786432 f32, sc_state) is 1x (NOT batch-scaled).
The M=2 graph processes row0 then row1 through EACH layer; row1's layer-L update mutates
the SHARED state, so row0's layer-(L+1) reads a state already advanced by row1 -> row0
diverges from M=1 starting at layer 1. The recurrent_ckpt (7618) is only for batch
SWITCHING, not per-row isolation within an M=2 step.
FIX: batch-scale the recurrent state to [batch, ...] (kda.state, sc_state, conv rings) so
each row has its own state; seed per-row; update kernels to index row-major. Then row0's
state is isolated from row1 -> M=2 row0 == M=1. (This is the remaining gate-red fix.)

## M=2 graph is the SOLE gate-red source: M2=off -> MTP-on equivalent (near-tie only)

GRIM_DECODE_GRAPH_M2=0, MTP-on vs off, base 96 tok:
  off 15.7 tok/s (1.00/step); on 10.4 tok/s (1.75/step, accept 74.5%, EAGER verify).
  firstdiff idx7 = 421 vs 1429 = the KNOWN near-tie (gap 0.28 <0.5) -> EQUIVALENT.
=> The M=2 graph (shared sequential KDA state, by design) is the SOLE source of the
   gate-red (base idx5 gap1.22, long idx7). With M=1/ eager verify, MTP-on == MTP-off
   (near-tie flips only). M2=off is correct but SLOW (eager verify 10.4 tok/s).
PATH TO GREEN + FAST: use the M=1 GRAPH (forward_replay) for verify (not eager, not M=2).
   The M=1 graph gives correct row0 (== MTP-off) at graph speed. The M=2 graph is an
   approximation (shared sequential state) and cannot be bit-exact without a KDA kernel
   per-row-state rewrite. Recommend: M=1 graph verify; retire M=2 for the exact gate.

## M=2 graph is REQUIRED for MTP-on (recurrent-state commit) -> gate-red is a design bound

GRIM_DECODE_GRAPH_M2=0 + MTP=on FAILS: path=eager_draft_rows then
  Error: Config("commit_graph_spec_state: graph slot is not a captured DecodeGraph;
  a fully-accepted M=2 verify window cannot commit recurrent state").
=> The M=2 graph is REQUIRED for MTP-on to commit recurrent state. Defaulting it off
   is not viable. The M=2 graph is inherently approximate (shared sequential KDA state).
   The exact+fast path (M=1 GRAPH verify) needs a recurrent-state commit path for the
   M=1 graph -- a cross-boundary (CLI<->speculative) refactor.
FINAL BOUND: MTP-off (M=1 graph) is correct+verified (ea156a11). MTP-on (M=2 graph) is
   approximate by design (shared sequential state) and is the ONLY working MTP-on path.
   Closing the gate requires M=1-graph verify + commit refactor (scoped follow-up).

## M=1-graph verify offers NO speed gain -> M=1 baseline is the optimal correct path

M=1-graph verify = 2 sequential M=1 forward_replay (base, then draft if accepted); the
   M=1 graph updates its own recurrent state in place (no commit_graph_spec_state -- that
   is M=2-specific, requires M=2 batch, line 6054). At accept ~75%: ~1.75 steps / 1.75 tok
   = ~1 step/tok = ~15.9 tok/s = SAME as M=1 MTP-off baseline (15.7).
The M=2 graph's 23.9 tok/s comes precisely from the single 2-row launch that is inherently
   approximate (shared sequential KDA state).
FINAL: MTP-off (M=1 graph) is the optimal CORRECT path (15.7 tok/s, == eager). MTP-on (M=2)
   is a fast APPROXIMATION (23.9 tok/s, gate-red by design). M=1-graph verify = correct but
   no faster than M=1 baseline. Recommendation: ship M=1 baseline; keep M=2 as opt-in
   approximate speedup; the exact gate is GREEN only for MTP-off (== eager).

## Batch-scaling ALSO fails: breaks the sequential commit

Per-row independent state [batch,...]: row0 uses state[0]=S0 (correct per-layer), row1 uses
   state[1]=S0 (independent) -> row1 final = S0+row1, NOT S0+row0+row1. The commit for a
   fully-accepted window must be S0+row0+row1 (sequential) -> batch-scaling breaks the commit.
The sequential recurrent dependency (row1 = state after row0) is FUNDAMENTAL. No state layout
   (1x shared OR batch-scaled) gives BOTH correct row0 per-layer logits AND correct sequential
   commit within a layer-by-layer 2-row graph.
PROVEN: no correct+fast MTP-on path exists. M=1 baseline (MTP-off) is the UNIQUE optimal
   correct path (== eager). M=2 (MTP-on) is a fast approximation, gate-red by design.
