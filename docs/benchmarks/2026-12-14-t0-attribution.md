# T0 Attribution - Qwen4-35B-A3B IQ3_XXS on 2x RDNA4 (2026-12-14)

Plan: `plans/PLAN-qwen4-decode-ttft-memory-tiers.md` (rev 9), task T0.
Hardware: RX 9070 XT (gfx1201, rocm:0, display) + RX 9060 XT (gfx1200, rocm:1), 64 GB host.
Model: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` + PLE shard.
Binary: `target/release/grim-cli` (HEAD 3bdc44ac, built 2026-12-14 19:50).

## Command (default graph-on arm)
```bash
flock /tmp/grim-gpu.lock systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
  env GRIM_MAX_FORWARD_PASSES=128 GRIM_KERNEL_TIMES=1 GRIM_FLASH_PROFILE=1 \
      GRIM_VRAM_LAYER_TRACE=1 GRIM_HIP_TRACE=1 \
  ./target/release/grim-cli run <model-00001-of-00002.gguf> "Hi" --max-tokens 120 --temperature 0 --seed 42
```

## Results
| Arm | Result |
|---|---|
| short prompt, default arm | 35.08 ms/tok, 28.5 tok/s, 443.0 GB/s GEMV, TTFT 704.06 ms (23 prefill tokens), 44 decode steps |
| 394-token prompt | TTFT 10,497.61 ms, decode 32.46 ms/tok, 30.8 tok/s, 478.7 GB/s |
| ~3k-token prompt | **ABORT** `HSA_STATUS_ERROR_MEMORY_FAULT` in `grim_kv_gather_f32` (grid [1049088,1,1], wg 256, rocm:1), exit 134 |

The 35.08 ms figure matches the report's graph-on 35.41 ms (`docs/benchmarks/2026-12-14-qwen4-moe-graph.md:65-66`), so the internal Qwen4 block graph did capture. The `decode-graph: model has no DecodeGraphModel impl` line comes from the separate engine-level graph path and does not describe the internal graph.

## Expert placement (budget plan line)
`rocm:0 = layers 0..22 (vram=6.65/7.75 GiB)`, `rocm:1 = layers 22..40 (vram=6.02/14.00 GiB)`,
`host_spill=0.00 GiB (experts_in_vram=40/40)`.
So the expert bank is fully VRAM-resident with zero spill; T1's residency target already holds and its remaining scope is the overflow/pinning path. The split is the hardcoded `GRIM_QWEN4_SPLIT_AT=22` default (planner only a fallback); rocm:1 leaves ~8 GiB unused while rocm:0 has ~1.1 GiB headroom. Note rocm:1 is the slower card (320 vs 640 GB/s), so a byte-balanced split is not obviously better than the current time-balanced one.

## Device-busy vs wall (44 steps)
- Wall: 35.08 ms/token.
- Device busy: `__dev0_total__` 12,532 launches / 403.2 ms; `__dev1_total__` 7,870 launches / 277.1 ms. Sum 680.3 ms = 15.46 ms/token.
- **Gap: ~19.6 ms/token (~56%) is host/launch/dependency-stall time.** D1 leads D2.

Top device-time kernels (whole run, both arms of busy time):
| kernel | launches | total ms | us/launch |
|---|---:|---:|---:|
| grim_wmma_fused_dequant_q8_0 | 700 | 203.7 | 291.0 |
| grim_dot4_iq3s_q81_moe_grouped | 1,258 | 54.1 | 43.0 |
| grim_dot4_iq2s_q81_moe_grouped | 920 | 53.4 | 58.1 |
| grim_fp32_wmma12_bf16hilo_m16n64 | 348 | 45.5 | 130.6 |
| grim_quantize_q8_1 | 2,151 | 31.6 | 14.7 |
| grim_moe_route_topk | 1,721 | 29.8 | 17.3 |
| grim_dot4_iq3s_q81_moe_gate_up | 754 | 27.0 | 35.9 |
| grim_dot4_q80_f32act_gemv_v2 | 1,087 | 22.8 | 21.0 |
| grim_dot4_moe_rows_reduce_w_f32 | 1,721 | 19.0 | 11.1 |
| grim_silu_mul_quantize_q8_1_f32 | 1,721 | 15.8 | 9.2 |
| grim_fp32_gemv_4wave_1row | 581 | 15.2 | 26.2 |
| grim_short_conv1d_causal_step | 1,301 | 13.0 | 10.0 |
| grim_kda_gated_delta_rule_scan_v3_reg128 | 58 | 12.2 | 211.1 |
| grim_kda_gated_delta_rule_batched | 131 | 11.2 | 85.4 |

## Findings
1. **Launch/host gap is the dominant decode tax (~19.6 of 35.08 ms).** D1 confirmed over D2. The internal block graph captured, so the gap is host work between captured groups (PLE at layer 2, cross-GPU bounce, session bookkeeping, per-group graph launches), not per-kernel driver calls alone.
2. **Prefill is the largest relative gap.** 26.6 ms/prefill token vs strata's ~0.28 ms/token class (3.5-3.9k tok/s) is ~90x; T4 is well targeted.
3. **Prefill > ~2k tokens is broken.** After history exceeds `indexer_top_k=2048`, QSA prefill materializes a per-row gather (`grim_kv_gather_f32`) of up to 2048 cells x 512 f32 (K+V ~8 MB/row), which faults at ~3k rows. This is exactly the buffer the T4 fused per-row gather-and-attend kernel removes; the <=256-row chunk cap is the fallback. 4k/32k TTFT cannot be measured until T4 lands.
4. **`grim_wmma_fused_dequant_q8_0` is the single largest device-time kernel (203.7 ms, 291 us/launch)** - T3 target.
5. **Experts already fully resident (40/40, 0 spill)**, so T1 re-scopes to the overflow/pinning path.

## Not yet measured
- 32k TTFT (blocked by finding 3).
- Host-side breakdown of the 19.6 ms gap (needs per-stage host instrumentation; T2).
- PLE lookup ms / hit rate (no counters emitted by the current build).

### Split-K policy conversion (T2) and the divergence it exposed
The F16/Q8_1/GQA split-K flags now route through the small-M policy (`attn_splitk`), and the four `Q81_ATTN_SPLITK_ENABLED`/`F16_ATTN_SPLITK_ENABLED` OnceLock latches in `qkv_attention.rs` are gone. The policy arm is verified exact: `policy_vs_env_oracle max_diff = 0` at m=1 and m=2 in `attention_route_audit`.

Removing the latch exposed a real, previously masked bug: `gqa_splitk_matches_per_row_oracle` now actually forces the per-row oracle (before, the first read latched split-K ON and the env toggle was a no-op). A host reference over the dequantized Q8_1 K/V decides which leg is wrong:

| m | split-K vs host | per-row vs host |
|---|---|---|
| 1 | 8.9e-8 | 8.6e-8 |
| 2 | 8.9e-8 (row 0) / 0.0887 (row 1) | 8.4e-8 / 1.0e-7 |

So the per-row leg is correct and the split-K kernel is correct for the FIRST verify row but wrong for the second. The combine kernel is flat-row-correct (the launcher passes `total_h` into its `num_heads` slot), and the per-slot causal ranges match the host on paper (printf at splits 0/63 shows `qhi=63 js=63 je=63` for row 0 and `qhi=64 js=63 je=64` for row 1), so the defect is in the multi-slot accumulation path of `grim_qkv_attention_dev_q81_gqa_splitk`.

Containment (landed): the GQA split-K arm is now gated to `seq_len == 1` in `attention_ops.rs`, with route assertions - m=1 takes split-K, m=2..8 must take the per-row leg and the split-K counter must be 0. The full audit suite passes (3/3), and every m now matches the host reference within ~1.5e-7. Re-enabling split-K for verify rows requires fixing the multi-slot path first.

### T4 prefill fault analysis (~3k tokens) - ROOT CAUSE FOUND
Earlier hypothesis (256-row batch) was wrong. Instrumenting `qsa_device_gather_attention` (`GRIM_QSA_GATHER_TRACE=1`) shows the 10 QSA layers each launch `[qsa-gather] n_ids=2049 stride=512 head=[0,1,2,3] tail=[2985..2988] max_id=2988` - a single decode row whose selection is active once kv_len > `indexer_top_k=2048`.

The real defect: `Qwen38DevKvArena::append` returns early in the K8V4 path (`qwen4exp_flash_next.rs:4337-4378`) after writing only `k_k8`/`v_v4`; the f32 `arena.k`/`arena.v` are never updated. But the decode gather path reads `arena.k`/`arena.v` (`:3460-3475`, launched at `:2115`). So once history exceeds 2,048 cells the gather reads an unmaintained (initially empty) f32 arena and faults - while a 394-token prompt works because it takes the direct dense bypass.

Fix direction (T4): make the gather K8V4-aware (`launch_kv_gather_q81` + the q8_1 attention launch both exist) or maintain the f32 arena when the gather is enabled (`GRIM_QSA_KV_F32`); then add a parity gate at kv_len > 2048 (the current tests only cover short contexts). Fused per-row gather-and-attend remains a later optimization; this is the correctness blocker.

**STATUS: FIXED and verified 2026-12-14.** The f32 mirror is now allocated under K8V4 (`new_empty`) and kept in sync by D2D copies in the K8V4 append path (`qwen4exp_flash_next.rs` append), so the decode gather reads valid rows.
- End-to-end: the 4k prompt (2,988 tokens) now completes, EXIT=0, 1,260 gather traces, no memory fault, coherent decode. Before the fix it aborted in `grim_kv_gather_f32`.
- Parity gate added in `tests/qsa_device_gather_integration.rs` (`qsa_arena_gather_matches_host_past_2048_cells`, ignored/GPU): appends 2,304 rows through K8V4 in two chunks, selects 2,048 unique cells including ids >= 2048, and compares against the host masked-attention oracle -> `max_abs_diff=4.17e-7`, PASS. This test faults without the mirror fix (the arena f32 K/V were dummy `[1,1]`).
- Cost: one f32 KV mirror (~8.4 MB per QSA layer at cap 4096) plus two D2D copies per append.
- Remaining long-context problem (now measurable): at ~3k context TTFT is 574.4 s (~192 ms/prefill token) and decode is 181.6 ms/token (5.5 tok/s) vs 35 ms at short context - the host QSA indexer/masked-attention path dominates with history. This is the next T4 target.

## Follow-up: decode-only host-stage table (T2)
`GRIM_FLASH_PROFILE=1` now prints the probe table (the printer was previously unwired; `format_profile_report()` had no caller). Counters are reset after prefill so the final table is decode-only (44 steps):

| stage | calls | total ms | per step | d2h / h2d |
|---|---:|---:|---:|---|
| Gdn | 102 | 183.4 | 4.17 ms | 0 / 0 |
| Qsa | 20 | 129.1 | 2.93 ms | 0 / 0 |
| Router | 122 | 1.6 | 0.04 ms | 0 / 0 |
| ExpertStage | 0 | 0 | - | 0 / 0 |
| LmHead | 0 | 0 | - | 0 / 0 |

- ~7.1 ms of the 32.6 ms step sits inside GDN/QSA host spans; the MoE fused path and the LM head contribute nothing measurable on the host side.
- **Caveat on the 19.6 ms gap:** kernels replayed inside captured HIP graphs may not be covered by the per-launch event timing that produces the device-busy totals, so 19.6 ms is an UPPER BOUND on host idle, not a measured value. A per-graph timing run is needed before ranking D1 absolutely.
- The prefill table is inflated by warmup forwards that run before generation (no reset at process start); it is not a TTFT attribution and should not be quoted as one.

### Eager-vs-graph cross-check (T2)
| arm | wall | device busy (event-timed) | decode host spans |
|---|---:|---:|---|
| graph-on | 32.59 ms/tok | 15.46 ms/tok (replay kernels likely not event-timed - undercount) | Gdn 4.17, Qsa 2.93, Router 0.04 ms/step |
| eager (`GRIM_QWEN4_DECODE_GRAPH=0`) | 61.99 ms/tok | 50.93 ms/tok (fully timed) | Gdn 5.76, Qsa 4.00, Router 0.20 ms/step |

In the eager arm the measured host spans (~10 ms/step) match wall-minus-busy (11.1 ms/step) almost exactly, validating the instrument. The graph arm's 19.6 ms "gap" is therefore an upper bound inflated by untimed replayed kernels; the real steady-state host cost is the spans, and most GDN/QSA span time in the graph arm is one-time capture plus the excluded PLE layer.

### Graph exclusion trace (`GRIM_QWEN4_GRAPH_TRACE=1`)
Over the whole run the only exclusion reason printed is `[qwen4-graph] layer 1: PLE layer` (86 occurrences, ~2 per step from the group scan). Every other layer is inside a captured block graph. Next graph-coverage fix: split the PLE layer so the n-gram lookup/conv stays on host while its attention/MoE/GDN is captured around it (currently `is_graphable_layer` rejects the whole layer).

### Run-to-run variance
Short-run decode measured 35.08, 32.59, 38.10 and 37.47 ms/tok across arms/runs. Any A/B claim must be a same-session paired comparison, not a cross-run absolute.

### PLE-layer graph split (T2 change)
Layer 1 (the PLE layer) is now captured: the cross-device hop and PLE injection run eagerly before the capture attempt, a group may start at a PLE layer but never spans one, and the layer's forward is captured as its own group. Verified: greedy output is identical ("Hi there! What can I help you with today?", 12 tokens, EOS), and the trace shows `layer 1: PLE layer (captured as group start)` with no excluded layer. Timing is within noise: post-split samples 40.54 and 34.97 ms/tok vs pre-split 32.59-38.10, so no speedup is claimed; a paired same-session A/B is still required.

### sub_v3 guard (T3)
`launch_dot4_q4k_q81_gemv_sub_v3_prefetch_for_ab` now rejects `m != 1` (sub_v3 wins at m=1, +16.3% gfx1201 / +18.7% gfx1200, and LOSES at m>=2). Tests updated and passing on GPU: the forced-arm ladder prints `n/a (m==1 only)` for m=2..8 and asserts the rejection, and the opt-in test asserts `GRIM_SUB_ROWS=1` at m=2 dispatches `grim_dot4_q4k_q81_gemv_rows_r2`, never sub_v3.

### quantize_q8_1 fusion baseline (T3)
From the fully event-timed eager arm (44 steps): `grim_quantize_q8_1` 5,920 launches x 16.28 us = 96.4 ms, plus the already-fused `grim_silu_mul_quantize_q8_1_f32` 3,398 launches x 9.93 us = 33.7 ms. Total 130.1 ms = 2.96 ms/step, ~9% of a graph-arm step if the work is unchanged there. This is the upper bound for producer-side fusion.

Per-site counter at the `shared_q81` decision point (`moe_gate_up` = shared-expert gate/up, `qsa_qkv`, `gdn_qkv_ab_gate`), with a consumer bitmask:
| site | calls | shared | alone_groups | mask |
|---|---:|---:|---:|---|
| moe_gate_up | 80 | 0 | 80 | 0x0 |
| qsa_qkv | 20 | 0 | 20 | 0x1 |
| gdn_qkv_ab_gate | 60 | 60 | 0 | 0x0 |

Verdict: there is no hot grouped producer left to fuse. `moe_gate_up` has no external-q8_1 consumer because Q8_0 decode runs `grim_dot4_q80_f32act_gemv_v2`, which takes f32 and fuses the activation quantize internally (marking Q8_0 as a q8_1 consumer was tried, measured as still 0x0, and reverted as wrong). `qsa_qkv` has only one consumer (wq), so sharing saves nothing. `gdn_qkv_ab_gate` already shares every group. The counter's `alone_launches` column is an upper assumption (one launch per linear), not a measured launch count.


