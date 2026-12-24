# Prefill graph capture: structurally not viable (2026-12-23)

Status: design note. Supersedes the T7 "prefill graph capture" item of the
2026-12-23 ROCm kernel audit plan. No code was landed for T7; the prefill
launch reduction it targeted is served by T4 (fused Q4_K gate/up + silu for
rows > 1, `GRIM_Q4K_FUSED_GATEUP`) instead.

## Why capture cannot work for prefill

HIP graph replay re-executes the captured launches with the arguments baked
at capture time. Every attention kernel in the aggregate TU takes `kv_len`
as a scalar launch argument, and the KV ring append writes at
`current_pos % ring_size`.

For decode, `kv_len` and the ring offset advance by one per step, and the
per-step graph is recaptured per kv bucket — bounded and amortized (verified
2.40x eager->graph, `docs/benchmarks/flash-decode-graph.md`).

For prefill, per block of `s` tokens: `kv_len` grows by `s`, the ring write
offset moves by `s mod ring_size`, and the ring-append run structure changes
at every wrap boundary. A captured whole-prefill graph is therefore only
valid for one `(seq_bucket, kv_len, ring_offset)` triple. Keying on all
three is unbounded over a long prompt; recapturing per block costs
approximately what eager execution costs (capture + instantiate dominates).
This is the same reason no surveyed engine (strata, gufo, ninfer, SGLang
RDNA4) captures prefill — they capture decode steps only.

## What reduces prefill launch overhead instead

1. Fused kernels (landed or backlog): `fused_gate_up_q4k_rows` (T4),
   the backlog M>1 fused-gate/up+silu epilogue, router-GEMV+topk merge for
   the eager prefill path (decode side of T8 was skipped — see below).
2. hipBLASLt grouped/fused epilogues for the remaining GEMM pairs.

## T8 (router GEMV + topk merge) — skipped, rationale

The merge requires reproducing `linear_into_named_dedup`'s dispatch
(hadamard folding, q8_1 dedup, u4 lanes, MMQ arms) bit-identically inside
`grim_moe_route_topk`. That is a fork of the whole dispatcher, and last-ulp
logit differences can flip top-k ties, so the bit-identical acceptance
criterion is unmeetable. The decode-side launch it saves is already inside a
captured graph (~1-2 us per node). Revisit only if the eager PREFILL router
becomes a measured hotspot, with a rel-tol gate ratified by the owner.

## Revisit triggers

- A measured prefill trace where launch gaps (not kernel time) dominate
  (the `GRIM_KERNEL_TIMES=1` + rocprofv3 route from
  `docs/benchmarks/2026-12-14-t0-attribution.md`).
- A fixed-shape prefill workload (e.g. repeated identical chunked prompts)
  where per-block shapes genuinely repeat.
