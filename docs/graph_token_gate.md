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