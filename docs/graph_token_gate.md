# Graph-path CLI token gate (RED baseline)

Date: 2026-12-02. `GRIM_DECODE_GRAPH=1 GRIM_DECODE_GRAPH_M2=1`, greedy, `--repeat-penalty 1.1`,
`--max-tokens 128`, Q8_1 KV, split 32/32 (placement identical across all runs), `ulimit -c 0`,
`RUST_BACKTRACE=1`, one GPU run at a time. MTP **on** vs **off**, token dump + `--logprobs 2`.

| prompt | first-diff token index | on[fd-1..fd+2] | off[fd-1..fd+2] |
|---|---|---|---|
| short | 7 | …1429,**310**,92746 | …1429,**421**,92746 |
| code | 1 | 271,**248068**,198,760 | 271,**550**,12654,5534 |
| 4k | 1 | 271,**760**,1414,488 | 271,**248068**,198,760 |
| 32k | 1 | 271,**27775**,383,279 | 271,**35**,24348,5757 |

**RED.** MTP-on diverges from MTP-off at token 1 on code/4k/32k (the first generated token
after prefill) and token 7 on short. This is the graph_m2 path, which does NOT yet have the
rowwise set (rowwise linears + rowwise attention are eager-only). The eager rowwise set gives
bit-exact D_m2 (see d_m2_rowwise_ablation.md); the graph path is the shipping path and is the
fix target.

## Why the fix is non-trivial (seam identified)

- The graph M=2 verify already runs attention **per-step** (`eff_batch=1, steps=batch`,
  decode_graph.rs ~3900), and Q4_K linears are bit-exact M=1 vs r2/r4 (dd7db4ba). So the
  residual graph divergence is the **Q6_K GDN `ssm_out`** (r2 vs M=1) and the attention linears.
- `ssm_out` launches via `emit_linear_dedup` on the `[batch,…]` branch
  (`forward_graph_recurrent_out`, decode_graph.rs:5318). Per-row rowwise here needs row-offset
  views of the branch + output **without allocation** (or captured copies) — the frozen-argument /
  capture-allocator hazard class (troubleshooting skill §10.4). The row offsets are fixed
  (capturable); the runtime part is attention `kv_len`, which must come from a device step-state
  buffer, not a launch arg.
- This is the next concrete work item: env-gated per-row `emit_linear_dedup` for `ssm_out` (+ the
  attention linears) with fixed row offsets, attention `kv_len` from a device step-state buffer,
  a launch counter, then re-run this gate (expect token-identical) + the graph-path D_m2.

## Concrete wiring plan (scratch + captured copies; no Arc refactor)

`RocmStorageView::from_offset` needs an `Arc<dyn BackendStorage>` parent, but `DecodeGraphBuffers`
owns `RocmStorage` by value (`branch`, `norm_buf`). So use pre-allocated per-row scratch + captured
`copy_slice_range` (fixed offsets, capturable) instead of views:

1. **Buffers** (`decode_graph_buffers.rs`, `KdaLayerBuffers`): add
   `ssm_in_scratch: Vec<RocmStorage>` (len `batch`, each `[1, value_dim]`) and
   `ssm_out_scratch: Vec<RocmStorage>` (len `batch`, each `[1, hidden]`); init in the constructor.
2. **Per-row emit** (`forward_graph_recurrent_out`, decode_graph.rs:5318), env-gated
   (`GRIM_KDA_ROWWISE_ATTN` reuse): for `t in 0..batch`:
   `copy_slice_range(ssm_in_scratch[t], 0, branch, t*value_dim*4, value_dim*4)` →
   `emit_linear_dedup(in_scratch[t], weight, out_scratch[t], …)` (M=1 kernel) →
   `copy_slice_range(norm_buf, t*hidden*4, out_scratch[t], 0, hidden*4)`.
   All offsets fixed → capturable. Launch counter increments per emit (fail loud if 0).
3. **Attention linears** (`attn_out`, `attn_qkv`, `alpha`): same scratch+copy pattern in the
   attention block capture; attention itself already per-step — source per-step `kv_len` from a
   device step-state buffer (not a launch arg) per §10.4.
4. **Validate**: build; graph-path per-linear bitwise test (row t of graph_m2 vs M=1 kernel);
   re-run the graph CLI token gate (expect token-identical); graph-path D_m2.

This is the largest remaining item; it must land in small, individually GPU-validated commits
(buffers → ssm_out emit → attention linears → step-state kv_len) to avoid breaking the shipping path.

## Progress + confirmed attention mechanism

- Step 1 (9868bac9): per-row ssm_out scratch in `KdaLayerBuffers` + `hidden` param.
- Step 2 (1876c5fe): env-gated per-row `ssm_out` emit (scratch + captured copies, fixed offsets,
  launch counter). Fires (launches=2) but graph CLI gate first-diff UNCHANGED → ssm_out already
  bit-exact in graph; NOT the seed.
- **CORRECTION — the prior "frozen pos" seed claim (3a368b9d) is WRONG.** `launch_qkv_gemv_ring`
  (decode_graph_buffers.rs) is a **validation stub**: it computes `ring.row(pos)`, bounds-checks
  `row < max_ctx`, returns `Ok` — it launches NO kernel. `launch_attention_ring` just calls it.
  So the frozen `pos` arg is only a bounds check, not the attention kv_len. The real attention
  kernel launch in the graph path is elsewhere (captured-graph nodes from `forward_capture`, or
  the M2 interpreter) and is NOT yet localized. The seed is still unconfirmed in the graph path.
- Next: find the REAL attention launch in the graph capture/replay (not the ring validator), then
  determine the per-step kv_len source; only then wire rowwise attention + linears.

## Correct localization (real attention found)

- **Real attention** = `launch_qkv_attention_dev_batch_q81` (decode_graph.rs ~4451, Q8_1 arena).
  It reads `kv_len` from `buffers.layer_totals[layer_idx]` (a DEVICE buffer) + `steps`, `eff_batch`
  — already **per-step**, NOT a frozen arg. So the graph attention is correct; the frozen-pos
  theory is fully dead.
- **Residual seed = the linears** on batch=2 kernels:
  - `attn_out` (`wo`): `emit_linear_dedup(attn_out_buf[layer] → norm_buf[layer], wo.weight())`
    (decode_graph.rs ~4576).
  - `attn_qkv`: the wq/wk/wv (or fused_qkv) projection earlier in the block.
  - `alpha`: GDN `ssm_alpha` in `forward_graph_recurrent_projections`.
- **Next wiring step**: per-row (M=1) `attn_out` via scratch + captured copies (same pattern as
  ssm_out), then `attn_qkv`, then `alpha`; re-run the graph CLI token gate. Each needs per-row
  scratch buffers (attn scratch in `DecodeGraphBuffers`; alpha scratch in `KdaLayerBuffers` already
  added).

## Definitive: linears all bit-exact; seed = attention steps=2 tiling

All 4 linears wired rowwise (steps 1–5: ssm_out, attn_out, alpha, fused_qkv; 224 rowwise-graph
lines/window) — **graph CLI gate first-diff UNCHANGED** (short=7, code=1, 4k=1, identical tokens).
So every linear is bit-exact in the graph and NONE is the seed.

**Seed = the attention kernel tiling.** Graph does ONE `launch_qkv_attention_dev_batch_q81` with
`steps=2` (both query rows in one launch); eager rowwise attention did TWO `steps=1` launches
(kv_len=pos+1, pos+2). The steps=2 kernel tiles/split-K differently from two steps=1 launches →
the layer-7 divergence. Fix (objective item 2): attention as TWO M=1 launches with per-row kv_len
(base+1, base+2) sourced from a device step-state buffer (layer_totals is base+2; step0 needs
base+1). This is the final, hardest piece (§10.4 per-step kv_len device buffer).