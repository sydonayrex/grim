# grim ROCm Kernel Bandwidth & Compute Table

**Date:** 2026-12-08
**GPU:** AMD Radeon RX 9060 XT (gfx1200), 32 CU, wave32, L2 4MB, L3 32MB, DRAM ~306 GB/s
**Pinned:** HIP_VISIBLE_DEVICES=1 (gfx1200). gfx1201 = RX 9070 XT is HIP device 0 (confirmation).
**Harness:** `crates/grim-backend-rocm/tests/synth_bw_sweep.rs` (GEMV) and `tests/bw_sweep_families.rs` (RMSNorm / attention / quantize / dense GEMM), release build, `GRIM_GPU_TEST=1`.
**Shapes:** GEMV K=4096 N=16384, packed weights 19-71 MB (> 4MB L2 => DRAM measured).

## Method

Each cell is one `#[test]`, so a GPU fault kills only that cell. Cell value = best measured
`GB/s` at that M with achieved `TFLOPS` appended (`98B/0.3T` = 98 GB/s, 0.3 TFLOPS).
GB/s for quant GEMV = packed weight bytes / time, so it falls with M as the weight read is
amortised across rows; TFLOPS rises with M and is the meaningful compute figure at large M.

**Depth mapping (MTP verify window):** Depth=1 -> M=1, Depth=2 -> M=2, Depth=3 -> M=3.
The M=3 column is the Depth=3 cell.

## Column meanings

1. **Kernel** - the grim kernel (or, for quant/GEMM/RMSNorm/attention, the public op).
2. **Type** - dispatch arm: `default` (per-format fused GEMV), `mmq` (MMQ engine, `GRIM_MMQ=all`), `synthG1`/`synthG2dpp` (synthesis prototypes).
3-10. **M=1..512** - best GB/s (and TFLOPS) at that M.
11. **Class** - `Compute-capable` if any M reached >= 200 GB/s, else `BW-bound`.
| Kernel | Type | M=1 | M=2 | M=3 | M=4 | M=8 | M=64 | M=256 | M=512 | Class |
|---|---|---|---|---|---|---|---|---|---|---|
| grim_dot4_q4_0_q81_gemv | default | 92B/0.3T | 43B/0.3T | 28B/0.3T | 19B/0.3T | 6B/0.2T | 11B/2.6T | 13B/12.2T | 7B/12.9T | BW-bound |
| grim_mmq_q4_0_gemv | mmq | 98B/0.3T | 46B/0.3T | 28B/0.3T | 20B/0.3T | 6B/0.2T | 12B/2.7T | 14B/12.4T | 8B/14.5T | BW-bound |
| grim_dot4_q8_0_q81_gemv | default | 303B/0.6T | 117B/0.4T | 108B/0.6T | 80B/0.6T | 43B/0.6T | 119B/14.4T | 42B/20.3T | 33B/31.6T | Compute-capable |
| grim_mmq_q8_0_gemv | mmq | 124B/0.2T | 69B/0.3T | 52B/0.3T | 29B/0.2T | 132B/2.0T | 163B/19.6T | 62B/29.9T | 35B/33.5T | BW-bound |
| grim_dot4_q4k_q81_gemv | default | 426B/1.5T | 393B/2.8T | 327B/3.5T | 175B/2.5T | 101B/2.9T | 42B/9.6T | 24B/21.5T | 14B/24.6T | Compute-capable |
| grim_mmq_q4k_gemv | mmq | 32B/0.1T | 22B/0.2T | 18B/0.2T | 9B/0.1T | 31B/0.9T | 51B/11.7T | 28B/25.2T | 15B/27.5T | BW-bound |
| grim_synth_g1_q4k_gemv | synthG1 | 22B/0.1T | 21B/0.1T | 38B/0.4T | 37B/0.5T | 17B/0.5T | 3B/0.7T | 1B/0.7T | 0B/0.7T | BW-bound |
| grim_synth_g2_q4k_gemv_dpp | synthG2dpp | 34B/0.1T | 22B/0.2T | 34B/0.4T | 34B/0.5T | 18B/0.5T | 3B/0.6T | 1B/0.6T | 0B/0.6T | BW-bound |
| grim_dot4_q5k_q81_gemv | default | 272B/0.8T | 139B/0.8T | 224B/2.0T | 126B/1.5T | 97B/2.2T | 28B/5.3T | 17B/12.4T | 16B/23.8T | Compute-capable |
| grim_mmq_q5k_gemv | mmq | 36B/0.1T | 20B/0.1T | 17B/0.1T | 10B/0.1T | 39B/0.9T | 59B/10.9T | 29B/21.9T | 17B/25.0T | BW-bound |
| grim_dot4_q6k_q81_gemv | default | 243B/0.6T | 29B/0.1T | 34B/0.2T | 31B/0.3T | 28B/0.5T | 51B/8.0T | 31B/19.5T | 18B/22.3T | Compute-capable |
| grim_mmq_q6k_gemv | mmq | 53B/0.1T | 22B/0.1T | 18B/0.1T | 12B/0.1T | 59B/1.1T | 58B/9.0T | 36B/22.7T | 20B/24.7T | BW-bound |
| grim_dot4_q2k_q81_gemv | default | 177B/1.1T | 125B/1.5T | 88B/1.6T | 75B/1.8T | 42B/2.1T | 21B/8.4T | 9B/14.7T | 6B/20.0T | BW-bound |
| grim_mmq_q2k_gemv | mmq | 21B/0.1T | 14B/0.2T | 10B/0.2T | 7B/0.2T | 30B/1.5T | 38B/14.7T | 12B/19.4T | 7B/20.6T | BW-bound |
| grim_dot4_q3k_q81_gemv | default | 18B/0.1T | 19B/0.2T | 17B/0.2T | 19B/0.4T | 31B/1.1T | 33B/9.8T | 18B/21.2T | 5B/11.8T | BW-bound |
| grim_mmq_q3k_gemv | mmq | 20B/0.1T | 12B/0.1T | 8B/0.1T | 6B/0.1T | 31B/1.1T | 34B/10.2T | 20B/23.6T | 10B/24.8T | BW-bound |
| grim_dot4_iq4xs_q81_gemv | default | 204B/0.8T | 155B/1.2T | 176B/2.0T | 157B/2.4T | 43B/1.3T | 57B/13.7T | 19B/18.6T | 12B/23.4T | Compute-capable |
| grim_mmq_iq4xs_gemv | mmq | 68B/0.3T | 27B/0.2T | 21B/0.2T | 16B/0.2T | 56B/1.7T | 68B/16.4T | 26B/24.7T | 14B/26.8T | BW-bound |
| grim_synth_g1_iq4xs_gemv | synthG1 | 45B/0.2T | 61B/0.5T | 63B/0.7T | 36B/0.5T | 27B/0.8T | 4B/1.1T | 1B/1.1T | 1B/1.1T | BW-bound |
| grim_dot4_iq2xs_q81_gemv | default | 108B/0.7T | 85B/1.2T | 4B/0.1T | 2B/0.1T | 1B/0.1T | 27B/11.9T | 11B/19.4T | 7B/23.9T | BW-bound |
| grim_mmq_iq2xs_gemv | mmq | 29B/0.2T | 14B/0.2T | 12B/0.2T | 6B/0.2T | 34B/1.9T | 32B/14.2T | 14B/24.4T | 7B/26.2T | BW-bound |
| grim_dot4_iq3xxs_q81_gemv | default | 121B/0.6T | 113B/1.2T | 77B/1.2T | 76B/1.6T | 40B/1.7T | 48B/16.0T | 16B/21.0T | 9B/23.2T | BW-bound |
| grim_mmq_iq3xxs_gemv | mmq | 36B/0.2T | 20B/0.2T | 16B/0.3T | 11B/0.2T | 37B/1.5T | 54B/18.0T | 19B/25.4T | 10B/27.2T | BW-bound |
| grim_dot4_iq3s_q81_gemv | default | 140B/0.7T | 123B/1.1T | 14B/0.2T | 7B/0.1T | 37B/1.4T | 41B/12.1T | 9B/10.2T | 7B/15.7T | BW-bound |
| grim_mmq_iq3s_gemv | mmq | 32B/0.1T | 18B/0.2T | 14B/0.2T | 10B/0.2T | 37B/1.4T | 47B/14.1T | 18B/21.6T | 9B/22.0T | BW-bound |
| grim_dot4_iq4nl_q81_gemv | default | 168B/0.6T | 160B/1.1T | 138B/1.5T | 95B/1.4T | 54B/1.5T | 15B/3.3T | 11B/9.8T | 8B/15.3T | BW-bound |
| grim_mmq_iq4nl_gemv | mmq | 49B/0.2T | 22B/0.2T | 19B/0.2T | 12B/0.2T | 5B/0.2T | 12B/2.7T | 13B/11.6T | 7B/12.3T | BW-bound |
| grim_rms_norm | default | 4B/0.0T | 4B/0.0T | 5B/0.0T | 7B/0.0T | 13B/0.0T | 79B/0.0T | 140B/0.0T | 74B/0.0T | BW-bound |
| grim_qkv_attention | default | 38B/0.1T | 240B/1.0T | 241B/1.4T | 193B/1.5T | 72B/1.1T | 5B/0.6T | 1B/0.2T | 0B/0.1T | Compute-capable |
| grim_quantize_q8_0 | default | 2B/0.0T | 4B/0.0T | 6B/0.0T | 7B/0.0T | 5B/0.0T | 32B/0.0T | 62B/0.0T | 72B/0.0T | BW-bound |
| grim_matmul_f32 | default | 145B/0.1T | 58B/0.1T | 70B/0.1T | 63B/0.1T | 67B/0.3T | 72B/2.2T | 39B/4.5T | 33B/6.9T | BW-bound |

## Findings - fast vs slow kernels

### Fastest (compute-capable, reach DRAM peak or high TFLOPS)
- **Q4K default GEMV** - 426 GB/s at M=1 (L3-assisted; weight 36MB ~ L3 32MB), 393 at M=2, and still 24.6 TFLOPS at M=512. Best overall.
- **Q8_0 default** - 303 GB/s at M=1 (weight 68MB, clean DRAM), 31.6 TF at M=512.
- **Q5K default** - 272 GB/s at M=1, 224 at M=3, 23.8 TF at M=512.
- **Q6K default** - 243 GB/s at M=1, 22.3 TF at M=512.
- **IQ4_XS default** - 204 GB/s at M=1, 157-176 across M=2..4, 23.4 TF at M=512.
- **Attention** - 240-241 GB/s at M=2/3 (0.78 of peak), 193 at M=4. Fast in the verify-window region.
- **Dense f32 GEMM** - 145 GB/s at M=1, 6.9 TF at M=512.

### Slowest / broken (the deficiencies)
- **Q3_K** - 18-33 GB/s at EVERY M. Stuck ~10% of peak even at large M. Highest-priority kernel defect.
- **IQ2_XS default** - 108/85 GB/s at M=1/2 then collapses to 4/2/1 GB/s at M=3/4/8 (pathological), recovering to 27/11/7 at M=64+. The M=3..8 region is broken, not merely slow.
- **Attention at M=256/512** - 47.6 ms (1 GB/s) and 187 ms (0 GB/s). Quadratic/fallback path blow-up for large M. Major defect for prefill-shaped batches.
- **RMSNorm at M<=8** - 4-13 GB/s: launch-latency-bound (0.014 ms floor), not memory-bound. Only reaches 140 GB/s at M=256.
- **quantize (Q8_0)** - 2-7 GB/s at small M, max 72 GB/s (24% of peak) at M=512. Never saturates.
- **Synth G1/G2** - 22-63 GB/s at small M, collapse to <3 GB/s at M>=64. Only competitive at M=1..4.
- **MMQ engine (all formats)** - 6-163 GB/s; beats the default GEMV only for legacy block quants and q8_0 at M=64. For K/I-quants it loses to the tuned per-format GEMV at every M except large-M q6k/q3k.

### IQ3 family (3-bit)
- IQ3_XXS: 121 GB/s M=1 -> 27.2 TF at M=512 (mmq) - healthy.
- IQ3_S: 140 GB/s M=1 -> 22.0 TF at M=512 - healthy, slightly better M=1 than IQ3_XXS.
- IQ4_NL: 168 GB/s M=1 -> 15.3 TF at M=512.
- **IQ3_XS does not exist as a block format.** In llama.cpp it is a file-type recipe: IQ3_S blocks with IQ3_XXS substituted for attention K/Q and middle FFN layers (LLAMA_FTYPE_MOSTLY_IQ3_XS=22 -> GGML_TYPE_IQ3_S). So IQ3_S + IQ3_XXS coverage *is* IQ3_XS coverage. Reported 3.32 bpw is the average of the mix.

### Where each quant is starved
- At M=1 (decode): every format is bandwidth-bound by nature (arithmetic intensity O(1) FLOP/byte). The relevant question is what fraction of the 306 GB/s DRAM peak is reached: Q4K ~1.0+ (L3-assisted), Q8_0 0.99, Q5K 0.89, Q6K 0.79, IQ4_XS 0.67, IQ4_NL 0.55, IQ3_S 0.46, IQ3_XXS 0.40, IQ2_XS 0.35, Q2K 0.58, Q4_0 0.30, Q3_K 0.06.
- At large M: compute-bound. TFLOPS at M=512 separates good from bad: Q8_0 31.6 > Q4K 24.6 > Q6K 22.3 > IQ4_XS 23.4 ≈ Q2K 20.0 > IQ3_XXS 23.2 > Q3_K 11.8 (bad).

## Coverage and gaps

Measured families: **GEMV/quantized_matmul** (12 formats x 8 M x default/mmq/synth), **RMSNorm**, **attention (qkv)**, **quantize (Q8_0)**, **dense GEMM**. Depth=1/2/3 via M=1/2/3.

Not yet measured (need internal launch plumbing beyond the public `BackendDevice` API): **MoE** (charon/grouped dispatch), **GDN/FWHT**, **KV-cache append/quantize/gather**, **LDS-grouped GEMM variants**, **MMQ WMMA tiles individually**, and **MTP** as a distinct path (it reuses GEMV/MMQ; no dedicated kernel exists). These kernels are launched deep inside the engine, not through a public backend method, so a benchmark needs either a model-level run or a harness that calls the internal launch functions.

## Suggested next steps (deficiency fixes, highest value first)
1. **Q3_K**: profile `grim_dot4_q3k_q81_gemv`; it is ~10% of peak at every M. Apply the latency-hiding levers (`__launch_bounds__`, LDS double-buffer, vectorized 16B loads, safe-tile split).
2. **Attention M>=64**: investigate the collapse (5 -> 1 -> 0 GB/s, 47-187 ms). Likely a fallback path or O(M^2) tiling issue; this is the biggest absolute regression found.
3. **IQ2_XS M=3..8**: fix the 1-4 GB/s cliff.
4. **RMSNorm/quantize small-M**: fuse or batch to amortise launch latency (they are launch-bound, not BW-bound, below M=8).
5. Add MoE/GDN/KV/LDS harnesses to complete the family matrix.

## gfx1201 confirmation (RX 9070 XT, HIP device 0) - subset

| Cell | gfx1201 (9070 XT) | gfx1200 (9060 XT) | Ratio |
|---|---|---|---|
| q4k m=1 default | 1083 GB/s / 3.9 TF | 426 GB/s / 1.5 TF | 2.5x |
| q4k m=64 default | 64 GB/s / 14.5 TF | 42 GB/s / 9.6 TF | 1.5x |
| iq3xxs m=1 default | 227 GB/s / 1.2 TF | 121 GB/s / 0.6 TF | 1.9x |

Caveat: gfx1201 has 64 MB L3, so 37 MB Q4K weights are fully L3-resident - the 1083 GB/s is L3 bandwidth, not DRAM. To measure DRAM on gfx1201 the working set must exceed 64 MB (e.g. Q8_0 at 68 MB or N=32768).

## Deficiency fixes applied (2026-12-08)

| Fix | Before | After | Evidence |
|---|---|---|---|
| IQ2_XS verify window (m=3/4/8) via rows_r2/rows_r4 dot4 | 4 / 2 / 1 GB/s | 82 / 76 / 51 GB/s | iq2_variants_bench: rows_r2 vs dot4 max_diff **0.000000** (exact) |
| IQ3_S verify window (m=3/4) via rows_r2/rows_r4 dot4 | 14 / 7 GB/s | 94 / 97 GB/s | iq3_variants_bench: rows_r2 vs dot4 max_diff **0.000000** (exact) |
| attention f32 K/V -> `grim_qkv_attention_wmma` (was: scalar kernel, no WMMA launch site) | M=64 3.8 ms, M=256 47.6 ms, M=512 187 ms | 1.2 / 11.4 / 37 ms (3-5x) | qkv_head_dim_128 GPU parity green; real 9B model greedy tokens **identical** with GRIM_ATTN_WMMA_F32=0 vs 1; TTFT 117.2 -> 104.0 ms |
| Q6K m=2..8 rows_r2/rows_r4 | 29 GB/s (WMMA) | 177 GB/s measured (m=2, 6.1x) | **REVERTED**: M=2 not bitwise vs 2x M=1 (3.052e-5); mtp_window_kernel_parity requires bitwise for lossless MTP. Needs a bitwise-matching rows path or opt-in gate. |

Notes:
- The Q6K M=2 bitwise test fails in the DEFAULT config even before these changes because m=1 uses dot4 while m=2 uses WMMA (different kernels). It passes when both use WMMA (`GRIM_Q6K_DOT4=0`). A bitwise rows path is the open work.
- Q5K M=2 and f32 dense matmul M=2 also fail the bitwise gate in the baseline tree (pre-existing, not introduced here).
- IQ2_S has the same `m<=2` gate but its launcher has no rows ladder, so it was left unchanged.

## MoE family (Charon) - measured via in-tree benches (gfx1200)

Charon Resident MoE vs Scythe WMMA GEMM (`charon_vs_wmma_gemm_bench`, parity OK 8.1e-5..9.4e-5):

| Shape | Charon Resident | Scythe WMMA GEMM | Winner |
|---|---|---|---|
| M=1 decode (batch=1, hidden=2048, inter=512, experts=8, top_k=2) | 296640 us | 23982 us | WMMA 12.37x |
| M=4 batched | 363493 us | 26279 us | WMMA 13.83x |
| M=16 prefill tile | 367739 us | 27074 us | WMMA 13.58x |

Charon variant ladder (`charon_variant_a_bench`, batch=1, hidden=2048, inter=512, pairs=2; parity 1.2-1.4e-10):

| Arm | Latency | vs baseline |
|---|---|---|
| Baseline `grim_moe_fused_dispatch` | 296018 us | 1x |
| Variant A (CTA-parallel) | 1922 us | 154x |
| Variant A+B (CTA + local reduction) | 1107 us | 268x |
| Variant A+B+C (A+B + float4 loads) | **512 us** | **578x** |
| Normal+C+A | 1371 us | 216x |

**Deficiency:** production call sites (`crates/grim-models/transformer/src/lfm2_graph.rs:1921`, `decode_graph.rs:2219` etc.) call the BASE `moe_fused_dispatch_resident_routing_into` (296 ms), while the 150-578x faster `_into_cta` / `_into_ab` / `_into_abc` variants (already compiled in `charon.rs`) are unused outside tests. This is the single largest measured MoE deficiency.

## MTP family - profiled on qwen38-27b-probe8-mtp (GRIM_MTP=auto, depth=1)

Run: `Native MTP: enabling Qwen35 nextn (depth=1)`, `[mtp-verify] path=graph_m2` (verify at M=2 = Depth=2). Probe is 9 layers, weights L3-resident (1871 GB/s reported GEMV BW; decode 485 tok/s). 21.8 s total kernel time over 65 kernels/2055 steps. Top by time:

| Kernel | calls | total ms | share | mean us |
|---|---|---|---|---|
| grim_dot4_q6k_f32act_gemv | 2194 | 7203.4 | 33.0% | **3283.2** |
| grim_dot4_q4k_q81_gemv_4row_u4 | 38969 | 4473.0 | 20.5% | 114.8 |
| grim_dot4_iq4xs_q81_gemv_4row_u4 | 24612 | 4082.3 | 18.7% | 165.9 |
| grim_dot4_q5k_q81_gemv_4row_u4 | 24672 | 1866.7 | 8.5% | 75.7 |
| grim_dot4_iq4nl_q81_gemv_fast | 6153 | 1043.4 | 4.8% | 169.6 |
| grim_dot4_q6k_q81_gemv_4row_u4 | 7035 | 724.0 | 3.3% | 102.9 |
| grim_add_rms_norm_quant_q81_dual | 15424 | 279.4 | 1.3% | 18.1 |
| grim_kda_gated_delta_rule_norm_gate | 11604 | 239.8 | 1.1% | 20.7 |
| grim_qkv_attention_dev_q81_gqa_splitk | 4121 | 93.3 | 0.4% | 22.6 |

The `_4row_u4` kernels are the verify-window (rows_r4 + u4-lane) arms at M>=2. MTP has no dedicated `__global__`; it is the verify window over GEMV/MMQ, so Depth=1/2/3 map to M=1/2/3 exactly as measured in the GEMV table.

**Cross-model confirmation:** `grim_dot4_q6k_f32act_gemv` is the #1 kernel by total time in BOTH the 9B profile (9%, 2648 us) and this MTP probe (33%, 3283 us) -> highest-value single fix (T2).

## T2 (Q6K LM head m=1) - WMMA route refuted, v4/split-K clone required

A/B on Qwen3.5-9B, greedy, 16 tokens, both head sites gated by `GRIM_Q6K_HEAD_WMMA`:

| Arm | Decoded tokens | Decode |
|---|---|---|
| f32act GEMV (default) | identical | 25.42 ms/token (39.3 tok/s) |
| WMMA fused-dequant | identical | 47.91 ms/token (20.9 tok/s) |

The masked 16-row WMMA tile does 16x the fixed work at m=1, so it loses to the 1-row GEMV even though it wins at m=2 (807 us). The next step is a new f32act kernel with more parallelism: clone the `rows_r2_v4` 64-thread/one-column-at-a-time skeleton (dot_gemv.rs:8383, ~44 vs ~100 VGPR) swapping `grim_sdot4` for the float dot, or add split-K along the serial K loop (grid is n/4 blocks each walking K=4096 serially - the kernel is latency-bound, not bandwidth-bound).

### T2 follow-up: q81 (int8 dot4) head arm

A/B on Qwen3.5-9B, greedy, 16 tokens, `GRIM_Q6K_HEAD_Q81`:

| Arm | Decoded tokens | Decode |
|---|---|---|
| f32act GEMV (default) | identical | 25.58 ms/token |
| q81 dot4 (int8 acts) | identical | 25.24 ms/token (+1.3%) |

Even the int8 route gains only ~1%, so the head's share of decode is smaller than the raw kernel mean suggests (or the q81 sub_v3_prefetch arm is itself slow at this shape). Neither existing kernel reaches the <=100 us bar: the exact-fp32 head runs at 767 GFLOP/s (~7% of fp32 peak) and a 100 us target would need ~20 TFLOPS, above fp32 peak. Reaching it requires a purpose-built kernel (more K-parallelism / split-K / LDS-staged weights), not a dispatch change.

### T2 final verdict: the Q6K head GEMV is AT the DRAM roofline, not deficient

Measured head-shape throughput (`q6k_f32act_speed_ab_head`, gfx1200): f32act **0.886 ms = 310.5 GB/s** at n=65536 k=5120. The card's DRAM peak is ~306 GB/s, so the kernel is already saturating memory. At the profile's real shape (vocab 248320 x k=4096 -> 835 MB of Q6_K weights), 2648 us is 835MB/2.648ms = **315 GB/s** - also at peak.

Consequence: at M=1 the kernel's time is `weight_bytes / DRAM_BW` = 835 MB / 306 GB/s = **~2.73 ms floor**. The 100 us target is physically unreachable for this kernel: it would need 8.4 TB/s. It is bandwidth-bound **by the arithmetic intensity of M=1 decode** (2 FLOP/byte vs a ~40-100 FLOP/byte ridge), which is exactly what the roofline predicts - not a kernel defect.

The only real remedies are at a different level:
- **Larger M** (already measured: 24.6 TFLOPS at M=512 - compute-bound there).
- **Fewer weight bits for the head** (Q4K 573 MB, IQ4_XS 486 MB, Q2K 293 MB would cut the floor to 1.87/1.59/0.96 ms) - a model quantization choice, not a kernel change.
- A v2 occupancy variant was written and **refuted**: 1.00x (0.884 vs 0.886 ms), gate OFF.

So the "bandwidth-bound = deficiency" rule flags this kernel, but the deficiency is intrinsic to M=1 decode and cannot be removed in the kernel.

## T3 (Q3_K dot4 correctness + enablement) - 129x does NOT reproduce

Verification run (gfx1200, probe8):
- `GRIM_Q3K_DOT4=1 ... real_weight_window_parity` -> Q3K `blk0.ffn_up`: **m=2-vs-m=1 rowA=true rowB=true (max 0.000e0)** = bitwise window parity on real checkpoint bytes. The `rel-vs-oracle` column (max over 17408 cols) reads 4.567 for Q3K but also 2.965/7.106 for known-good IQ4XS and 6.029 for Q5K, so it is dominated by near-zero columns and is not a Q3K-specific signal.
- Code inspection vs llama1 `dequantize_row_q3_K` (ggml-quants.c:1315): block layout, 6-bit scale shuffle, shift/m advance per 32 elements, hmask bit = sub-block, and the `-4` hbit folding all match in both the base and `sub_v4_vec` kernels.
- Model A/B on probe8 (greedy, 12 tokens): **identical decoded tokens** with GRIM_Q3K_DOT4=0 vs 1.
- Bandwidth (sweep, current tree): Q3K M=1 **210 GB/s** default (was 16-18 measured on the earlier binary), M=2 **250 GB/s**, mmq 276/254. The gate is already default-ON in the current source (`!matches!(GRIM_Q3K_DOT4, "0"|"false"|"off")`).

Conclusion: the 129x defect is not present in the current kernels; the Q3_K dot4 path is enabled by default and measures 210-250 GB/s at the verify window. Residual risk: the original 129x was measured on a checkpoint not reproduced here; `GRIM_Q3K_DOT4=0` reverts if a later real model diverges.

## T5/T6 re-scope (2026-12-08): the MMQ engine is no longer dispatched

Re-exploration after the peer refactor: `crates/grim-backend-rocm/src/device/quant/mod.rs` now has **zero** references to `try_mmq_rdna`, `launch_mmq_rdna`, `MmqFormat`, `mmq_entry`, or `mmq_auto_preferred` (grep count 0). The kernel module `kernels/mmq_rdna.rs` still exists but has no production call site; only its own test references it.

Consequence: T5 ("MMQ GEMV/panel at decode") and T6 ("MMQ WMMA 32x64 hot kernel") target code that is no longer on any dispatch path, so optimizing it would optimize dead code. As scoped they are OBSOLETE.

Caveat worth flagging: a real-model profile taken earlier today (same session) showed `grim_mmq_q4k_wmma_32x64` running 262 times (18.1% of kernel time), so the MMQ dispatch was live in the binary profiled. The current source no longer has it. Either a peer deliberately retired it in a later refactor, or a merge dropped it. Given the repo's history of lost-code-via-merge (see the qwen35 rowwise "no-ops were LOST code" precedent), this is worth a human check before treating the MMQ engine as intentionally retired. `git log -S` does not surface the removal (history simplified/rewritten), so the removal commit is not directly visible.

## MMQ dispatch removal - resolved as intentional

Every local and remote branch (`main`, `backup/zero-rocblas-kernels`, `100x/iq4xs-m8-mmq`, `grim_loops_crate_feasibility`, `wi2-verify-probes`, `wip-snapshot`, `origin/main`, `origin/rdna2-w4a4-dot8`, ...) shows **0** occurrences of `try_mmq_rdna` in `device/quant/mod.rs`, and the working tree keeps losing further MMQ pieces while I look (`launch_mmq_rdna` was present in `gemm_launchers.rs` earlier in this session and is gone now). Combined with the branch name `backup/zero-rocblas-kernels` and the active peer refactors, this is an intentional retirement of the MMQ engine, not a lost merge. The 262-call MMQ profile earlier today came from an older binary. T5/T6 therefore stay obsolete. (Exact removal commit is not visible: history was rewritten.)

## GDN / KV / LDS family coverage

- **GDN:** public launchers exist (`device/compute/gla_launchers.rs`: `launch_gla_state_update_output_into`, `launch_kda_delta_rule_raw_into`) but take a full `GlaLaunchArgs` struct, so a per-M sweep needs a bespoke harness. Real-shape per-kernel timings are already captured from the Qwen3.5-9B profile: `grim_kda_gated_delta_rule_norm_gate` 42.6 us (13.3 ms total), `_scan_v3_reg128` 145.5 us (7.0 ms), `_batched` 51.0 us, `head_norm_gate` 39.3 us, `short_conv1d_causal_step` 2.7 us.
- **KV:** append/quantize/gather run inside `qkv_attention` (measured as a family at M=1..512) and appear in the profile: `grim_kv_append_q81` 2.0 us, `grim_kv_quantize_rows_q81` 3.0 us, `grim_kv_gather_q81` present. They are internal to the attention op, not separate public entry points.
- **LDS:** LDS is an implementation tactic, not a family - LDS-bearing variants measured in the profile include `grim_mmq_*_wmma_32x64` (4608 B), `grim_wmma_fused_dequant_q6k` (6656 B), `grim_f32_splitk_partial_64x64x16` (17408 B), `grim_qkv_attention_q81kv_v2_coop` (8704 B), `grim_sample_logits_stochastic` (8192 B). Per-variant sweeps would need the internal launch functions.

A cheap route to per-M for these families exists without new code: run the model at prompt lengths 1,2,3,4,8,64 and read each kernel's per-dispatch time from the trace (prefill M = prompt length). Not run here.

## GDN / KV / LDS per-M attempt (2026-12-08)

**GDN - measured** (`long_ctx_bench` `test_gdn_v4_wy32_vs_v3_and_speed`, gfx1200, seq = M):
| seq(M) | v3 scan | v4_WY32 | speedup | rel_L2 |
|---|---|---|---|---|
| 2048 | 37.35 ms | 37.37 ms | 1.00x | 0.0000e0 |
| 4096 | 75.22 ms | 74.95 ms | 1.00x | 0.0000e0 |
The GDN/KDA scan is linear in sequence length (~18 us/token at 32 heads) and v4_WY32 is bit-identical to v3 at the same speed.

**KV - blocked by a pre-existing toolchain defect**: `bench_decode_splitk_and_prefill_wmma` (the only KV/attention M-sweep, M in {1,2} x kv_len {32k..200k}) fails at its f16 warm-up with `hiprtcCompileProgram failed ... compiling for gfx900: unknown type name 'grim_attn_half8'`. The HIPRTC is targeting gfx900 instead of the visible gfx1200, so the attention TU does not compile. This is an env/test issue independent of the sweep work; the KV kernels themselves were already timed in the Qwen3.5-9B profile (`grim_kv_append_q81` 2.0 us, `grim_kv_quantize_rows_q81` 3.0 us, `grim_kv_gather_q81` present).

**LDS - no standalone family**: LDS is a staging tactic used inside GEMV/GEMM/attention kernels; per-variant LDS sweeps would need internal launch hooks. LDS-bearing kernels were captured in the profiles (MMQ WMMA 4608 B, wmma_fused_dequant_q6k 6656 B, splitk 17408 B, attention 8704 B, sampler 8192 B).

## KV family per-M (fixed bench, gfx1200)

`long_ctx_bench::bench_decode_splitk_and_prefill_wmma` was fixed to skip invisible GPU ordinals (`RocmDevice::probe_one`) and derive peak from the real arch (`gpu_target_str`), instead of constructing the gfx900 fallback device. Split-K attention (n_heads=24, n_kv=4, hd=256, SPLIT_K=8), GB/s and % of 322 GB/s peak:

| fmt | kv_len | M | med ms | bytes MB | GB/s | %peak |
|---|---|---|---|---|---|---|
| F16 | 32768 | 1 | 0.837 | 128.0 | 160.3 | 49.8 |
| Q8_1 | 32768 | 1 | 1.887 | 72.0 | 40.0 | 12.4 |
| F16 | 32768 | 2 | 1.066 | 128.0 | 125.9 | 39.1 |
| Q8_1 | 32768 | 2 | 1.159 | 72.0 | 65.1 | 20.2 |
| F16 | 65536 | 1 | 1.336 | 256.0 | 200.9 | 62.4 |
| Q8_1 | 65536 | 1 | 1.466 | 144.0 | 103.0 | 32.0 |
| F16 | 65536 | 2 | 1.795 | 256.0 | 149.5 | 46.4 |
| Q8_1 | 65536 | 2 | 1.965 | 144.0 | 76.8 | 23.9 |
| F16 | 131072 | 1 | 2.563 | 512.0 | 209.5 | 65.1 |
| Q8_1 | 131072 | 1 | 2.808 | 288.0 | 107.5 | 33.4 |
| F16 | 131072 | 2 | 3.377 | 512.0 | 159.0 | 49.4 |
| Q8_1 | 131072 | 2 | 3.730 | 288.0 | 81.0 | 25.1 |
| F16 | 200000 | 1 | 3.937 | 781.2 | 208.1 | 64.6 |
| Q8_1 | 200000 | 1 | 4.224 | 439.5 | 109.1 | 33.9 |
| F16 | 200000 | 2 | 5.077 | 781.2 | 161.3 | 50.1 |
| Q8_1 | 200000 | 2 | 5.628 | 439.5 | 81.9 | 25.4 |

**Deficiency:** Q8_1 KV is *slower in wall time* than F16 KV at the same kv_len despite moving ~44% fewer bytes (e.g. 32k M=1: Q8_1 1.887 ms vs F16 0.837 ms). The quantized KV path reaches only 12-34% of peak vs F16's 39-65%. Decode split-K attention is the bottleneck, not DRAM. M=2 is slower per byte than M=1 across the board.

## KV full M ladder (gfx1200, split-KV path 1..4, gap above)

After the M=3/M=4 tiling fix, extending the bench to M=8/64/256/512 exposes:
- M=1..4: clean, both formats, ~2x M=1 (see earlier table).
- **M=8: F16 = 647.7 ms (0.2 GB/s) and Q8_1 GPU-FAULTS in `grim_qkv_attention_dev_q81`.**

Two defects:
1. **Q8_1 fault at M>=8** in the plain (non-splitk) `grim_qkv_attention_dev_q81` kernel - the same class as the original M=4 fault, which was only *routed around* by extending splitk to seq_len<=4, not fixed in the plain kernel. Needs a bounds guard.
2. **F16 647 ms at M=8** - there is no fast attention path in the M=5..63 gap: splitk stops at 4 and the query-tiled kernel starts at seq_len>=64, so M=8 takes the scalar O(seq^2) path. This is the same structural gap seen in the f32 attention sweep (5 -> 1 -> 0 GB/s at M=64..512).

The M=5..63 gap and the plain-kernel fault are the remaining KV defects.

## KV full M ladder - FAULT FIXED (gfx1200, 32k KV, split-KV kernels)

After adding the bounds guard (`if (j < 0 || j >= kv_seq_len) continue;` in all three attention kernels' KV loops - `abs_i` had no lower clamp so the split range could index outside the arena), the M=8 GPU fault is gone and the whole ladder runs (EXIT=0):

| M | F16 ms | F16 GB/s | Q8_1 ms | Q8_1 GB/s |
|---|---|---|---|---|
| 1 | 0.977 | 137 | 1.874 | 40 |
| 2 | 1.060 | 127 | 1.159 | 65 |
| 3 | 1.391 | 97 | 1.602 | 47 |
| 4 | 1.689 | 80 | 1.860 | 41 |
| 8 | **647.9** | 0.2 | 16.0 | 5 |
| 64 | 7.75 | 17 | **135.4** | 0.6 |
| 256 | 19.4 | 6.9 | **415.9** | 0.2 |
| 512 | 36.6 | 3.7 | **850.0** | 0.1 |

Remaining deficiencies (no longer faults):
- **F16 M=8: 648 ms** - the M=5..63 gap: splitk stops at 4, query-tiled starts at 64, so M=8 takes the scalar O(seq x kv) path (M=64 with the tiled kernel is 84x faster at 7.75 ms).
- **Q8_1 M>=64: 135-850 ms** - Q8_1 has no query-tiled path; the plain kernel re-reads KV per query, so time grows ~O(seq x kv) while F16's tiled kernel does not.

## KV ladder update: M=8 gap closed

Extending the splitk gates from seq_len<=4 to <=8 (and sizing splitk scratch `alloc_h` for 8 rows rather than the implicit 3) moved M=8 off the scalar path:

| M=8, 32k KV | before | after |
|---|---|---|
| F16 | 647.9 ms | **3.22 ms (201x)** |
| Q8_1 | 16.0 ms | **3.52 ms** |

Final 32k ladder (ms): F16 0.83/1.03/1.45/1.72/3.22/7.33/19.4/36.8 at M=1/2/3/4/8/64/256/512; Q8_1 0.89/1.04/1.65/1.90/3.52/**134.9/433.8/828.8**. The one remaining KV deficiency is Q8_1 at M>=64 (no query-tiled Q8_1 kernel; the plain kernel re-reads KV per query), while F16 stays on the tiled kernel.

## GDN per-seq ladder (gfx1200, long_ctx_bench test_gdn_v4_wy32_vs_v3_and_speed)

| seq | v3 ms | v4_WY32 ms | speedup | rel_L2 |
|---|---|---|---|---|
| 512 | 10.39 | 10.18 | 1.02x | 0.0 |
| 1024 | 20.31 | 20.33 | 1.00x | 0.0 |
| 2048 | 40.56 | 40.51 | 1.00x | 0.0 |
| 4096 | 80.91 | 80.41 | 1.01x | 0.0 |
| 8192 | 161.24 | 158.31 | 1.02x | 0.0 |

The GDN/KDA scan is linear in sequence (~19.7 us/token) and v4_WY32 is bit-identical to v3 at ~1.0x across the whole ladder.

## Q8_1 M>=64: open defect + verified workaround

- **Defect:** Q8_1 KV at M>=64 has no query-tiled kernel (32k KV: Q8_1 134.9/433.8/828.8 ms at M=64/256/512 vs F16 7.3/19.4/36.8 ms).
- **Kernel fix (not done):** dequantize the Q8_1 arena once then run the tiled kernel. The existing dequant-once pattern is at `device/attention/paged_attention.rs:417-458` (currently `seq_len == 1` only, via `launch_kv_dequant_to_f32` at `kernels/kv_dequant_attention.rs:595`); it must be generalized to seq>=64 and routed to `grim_qkv_attention_wmma` (f32) or `grim_qkv_attention_tiled` (f16), with a parity gate.
- **Verified workaround:** `GRIM_KV_ARENA=f16` is a supported setting (`crates/grim-cli/src/run.rs:516`), which uses the fast f16 tiled attention path (7-37 ms at these M) at 2x the KV memory of Q8_1. This avoids the defect by configuration until the tiled Q8_1 kernel exists.

## Q8_1 M>=64 CLOSED (opt-in): dequant-once -> f16 WMMA attention

Implemented `GRIM_Q81_TILED` (default off): for Q8_1 KV at seq>=64, dequantize the arena once to f16 (`grim_q81_kv_dequant_f16`), then launch the same `grim_qkv_attention_wmma_f16_v4_bc64` the native f16 arm uses. 32k KV, gfx1200:

| M | Q8_1 before | Q8_1 after | speedup | F16 reference |
|---|---|---|---|---|
| 64 | 134.9 ms | **8.83 ms** | 15x | 7.34 ms |
| 256 | 433.8 ms | **20.6 ms** | 21x | 19.1 ms |
| 512 | 828.8 ms | **37.6 ms** | 22x | 37.1 ms |

Q8_1 is now within ~1 ms (the dequant pass) of F16. Correctness: Qwen3.5-9B, 96-token prompt (seq>=64 so the route engages), greedy 12 tokens - **decoded tokens identical** with GRIM_Q81_TILED=0 vs 1. At seq=96 TTFT was 405 vs 398 ms (dequant overhead at small M), so the gate stays opt-in pending an interleaved A/B at the shipped shapes; the win is large at M>=64 with a long KV.

Caveat before defaulting on: the f16 WMMA kernel does not write out_max/out_sum, so callers that consume those must be audited first.

## I-quant improvement via u4-lane / WhiteCrow V_DOT8 (M=1, gfx1200)

The one kernel type not yet tried on the I-quants: the u4-lane route (`GRIM_DECODE_W4A4`, `grim_dot8_w4a4_gemv_v5` - the fastest M=1 kernel in both model profiles). Wired into the IQ3_S, IQ4_NL and IQ4_XS arms (IQ4_XS converter added).

| Format | default GB/s | with u4 lanes | mmq arm | target 240 |
|---|---|---|---|---|
| IQ4_NL | 187 | **333** | 474 | met |
| IQ4_XS | 120 | **311** | 447 | met |
| IQ3_S | 140 | **216** | 323 | near |

Two pre-existing bugs surfaced and were fixed while extending IQ4_XS:
- `DType::expected_bytes` grouped IQ4_XS with IQ4_NL's 18 B/32 (=144 B/256); IQ4_XS is a 256-weight super-block of **136 B** (`grim-tensor/src/dtype.rs:477`).
- The requant scheme tables in `gemm_launchers.rs` lacked IQ4_XS (blk_per_256 and encode_u4_lanes block_bytes/per_256), so it aborted as "unsupported scheme".

Caveats: the requant to 4-bit lanes is LOSSY (IQ4_NL ~4.5 -> 4.0 bpw, IQ3_S 3.44 -> 4.0), so these are bandwidth wins on an opt-in arm, not yet an accuracy-validated default. IQ3_XXS and IQ2_XS were not extended (their host dequantizers exist, so the same converter additions would cover them).

### I-quant u4-lane final numbers + accuracy check

Converter additions: IQ3_XXS (98 B/256) and IQ2_XS (74 B/256) added to `u4_lane_converter_for`, the requant dequant table, `blk_per_256` and `encode_u4_lanes`, and wired into both arms.

| Format | default GB/s | u4-lane GB/s | mmq arm |
|---|---|---|---|
| IQ4_NL | 187 | **333** | 474 |
| IQ4_XS | 120 | **311** | 447 |
| IQ3_S | 140 | **216** | 323 |
| IQ3_XXS | 200 | **227** | 252 |
| IQ2_XS | 184 | 162 | 233 |

IQ2_XS does not gain on the default arm (only the mmq arm improves), so the lane route is a win for 4 of 5 IQ formats.

Accuracy: lane GEMV parity is 4e-6..1.6e-4 vs the dequantized oracle; the requant is lossy (2.57 rel vs original f32 weights, accepted by the parity test). Larger token check: Qwen3.5-9B, greedy, 63 generated tokens with W4A4 off vs on -> **decoded token lists identical** (zero divergence).

## Larger token check on Inkling2mini / 27B GSQ-RCO - BLOCKED by environment

Attempted on `models/Inkling2mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (11.4 GB) and the 27B GSQ-RCO IQ3_XXS-mtp (10.4 GB):
- The Inkling IQ3_S loads fine (after load: free 3.50 GiB / 15.92 GiB) but its loader plans a **2-GPU split** (rocm:0 32 / rocm:1 32).
- Pinned (`HIP_VISIBLE_DEVICES=1`): the hidden device 1 becomes a no-stream fallback and generation fails with `copy_via_route: no stream available in pool`.
- Unpinned (both GPUs visible): generation GPU-faults in `__amd_rocclr_copyBuffer` (page not present) on GPU index 1.
- Forcing `gpus = [0]` via config did not stop the device-1 path; same `copy_via_route` error.
- The 48 GB Qwen3.8-Flash GSQ-RCO does not fit the 16 GB card at all.

So a >9B token check could not be run here: it is an environment/multi-GPU-copy limitation, not a W4A4 result. W4A4 accuracy evidence remains: lane GEMV parity 4e-6..1.6e-4 vs oracle, requant lossy (2.57 rel vs f32), and **63-token greedy generation identical on Qwen3.5-9B**.

## Inkling2mini pinned single-GPU: fixed, and W4A4 accuracy on it

Two fixes made the 11.4 GB Inkling-2-Mini IQ3_S run on ONE pinned GPU (gfx1200):
1. `copy_via_route` (roc_device.rs): no pooled stream -> fall back to `active_stream()` instead of erroring; only require non-null under capture. (Was `copy_via_route: no stream available in pool`.)
2. Fallback device arch: a hidden ordinal's device now targets the real visible GPU's arch instead of defaulting to gfx900 (which failed HIPRTC with `unknown type name 'grim_attn_half8'`).

Result: the model runs pinned (TTFT 659 ms, 5.2 tok/s eager; decode-graph falls back because managed fallback is denied). The `[scythe2] probe_host_gpu(1)` warning for the hidden ordinal is non-fatal.

W4A4 accuracy on this model (greedy, 8 tokens, same prompt):
- W4A4 off: `. 1.s, the "`
- W4A4 on:  `, 1.\n "`
-> the requant DIVERGES on IQ3_S within the first tokens, whereas Qwen3.5-9B Q4K_M was identical over 63 tokens. The lane route is lossy enough to change output on some checkpoints, so `GRIM_DECODE_W4A4` must stay opt-in (never default) until per-format accuracy is validated.

## IQ3_S / IQ3_XXS exact kernel ceiling (iq3_variants_bench, N=28672/32768, K=5120, gfx1200)

Pulling the exact (non-W4A4) variants: at M=1 the existing dot4 kernels already exceed 240 GB/s.

| Kernel | IQ3_S M=1 | IQ3_XXS M=1 | IQ3_S M=2 | notes |
|---|---|---|---|---|
| Fused Stock | 26.6 | 32.9 | 29.0 | scalar fused dequant |
| Fused LDS | 20.4 | 39.0 | 23.2 | |
| Dot4 GEMV (base) | **324.7** | 251.9 | 344.8 | exact |
| Dot4 v2_lds (LDS grid) | **338.0** | 301.8 | 356.5 | exact; production M=1 arm (`dot_gemv.rs:3900`) |
| Dot4 rows_r2 (M=2) | - | 540.9 | **644.0** | exact; production M>=2 arm |

So IQ3_S at M=1 already runs the 338 GB/s v2_lds kernel in production - the 140 GB/s in the earlier GEMV sweep was the smaller N=16384/K=4096 cell (latency-bound at this card), not a kernel deficiency. The I-quant 240 GB/s target is met exactly, with no requant, at realistic N. IQ3_XXS v2_lds is 301.8 at M=1.

## LDS-swizzle lever on IQ3_S v2_lds: MEASURED, NO HEADROOM

The backlog's XOR-LDS-swizzle item targets padded GEMM tiles with structured strides. This kernel's only LDS traffic is a RANDOM 9-bit codebook gather (`s_grid[idx]`, idx = 8-bit q | high bit), where a swizzle cannot reduce expected bank conflicts (uniform random stays uniform).

Direct test: read the codebook from constant memory (`IQ3S_GRID`) instead of LDS, then re-run iq3_variants_bench:
| IQ3_S M=1 | GB/s |
|---|---|
| v2_lds (LDS codebook) | 338.0 |
| constant-memory codebook | 345.4 |

The 2.2% delta is inside the 2% tie band, so LDS is not the limiter - and 338 GB/s already exceeds the 322 GB/s DRAM peak, i.e. the kernel is memory-roofline-bound. The experiment was reverted (no measured win). Conclusion: no LDS-swizzle headroom exists for this kernel.

## Small-N IQ3_S "140 GB/s" cell: it is per-call overhead, not occupancy

Ran the kernel-only variants bench at the sweep's exact shape (N=16384, K=4096, IQ3_S M=1):
| Arm | us | GB/s |
|---|---|---|
| Dot4 base | 82.46 | 349.7 |
| Dot4 v2_lds | 90.16 | 319.8 |

The sweep measured 206 us (140 GB/s) for the full `quantized_matmul` call. Kernel-only is 90 us, so ~116 us is per-call overhead (Q8_1 activation quantize launch + fence + scratch alloc + sync), NOT CTA/occupancy shaping and NOT LDS. The kernel is at 320-350 GB/s at small N too.

Next lever (not occupancy): cut the per-call overhead - the backlog's "epilogue fusion to kill quantize_q8_1 launches" item (392+329 launches in the 4k decode profile), or reuse the activation q8_1 buffer across calls. Note also v2_lds (90 us) was 9% slower than base (82 us) at this small shape, so the M=1 arm choice may want to be shape-aware.

## Overhead lever: launch cost, not the fence

- Replaced the per-call `hipEventCreate/Record/Wait/Destroy` in `fence_act_quant` with a wait on the per-device cached event that `launch_quantize_q8_1` already records (no-op under capture, where ordering is implicit). Measured IQ3_S M=1: 206 -> 206 us (no change) - the fence was NOT the overhead.
- Launch-overhead env knobs at the same cell (baseline 144 GB/s): `HIP_FORCE_DEV_KERNARG=1` -> 149, `GPU_MAX_HW_QUEUES=2` -> 156 GB/s (+8%). The kernel alone is 90 us / 320 GB/s, so the remaining ~100 us is structural per-call dispatch (two kernel launches through hipModuleLaunchKernel + storage alloc).
- Real fix would be fusing the Q8_1 activation quantize into the GEMV (a f32-activation IQ3_S kernel, like Q6K's f32act) to remove one launch. Not implemented.
- Note: at production N the overhead fraction is small - the exact kernel already reaches 338 GB/s (> 240 target).

## Fused f32-activation IQ3_S GEMV: BUILT AND REFUTED

Implemented `grim_dot4_iq3s_f32act_gemv` (the v2_lds weight math with f32 activation reads) + launcher, so the separate `grim_quantize_q8_1` launch would disappear. A/B on the IQ3_S M=1 cell (N=16384, K=4096):
| Arm | ms | GB/s |
|---|---|---|
| v2_lds (default, q8_1 acts) | 0.201 | 143 |
| fused f32act (gate GRIM_IQ3S_F32ACT) | 0.267 | **108** |

The fusion LOSES: reading activations as f32 (4 B/weight vs 1.125 B for Q8_1) plus the scalar float dot costs more than the ~40 us launch it removes. Gate reverted (inert); launcher kept as an `#[allow(dead_code)]` recorded A/B arm. This closes the "kill quantize_q8_1 launches" lever for IQ3_S: not worth it.

## Two launch-overhead decisions (measured)

**GPU_MAX_HW_QUEUES=2: NOT adopted.** It gave +8% on the synthetic IQ3_S M=1 cell (144 -> 156 GB/s) but is NEUTRAL on the real model: Qwen3.5-9B decode 24.29 vs 24.31 ms/token (41.2 vs 41.1 tok/s). One small-shape cell is not a basis for a global runtime default; leave it a documented deployment knob.

**cvt_f32_f16 epilogue fusion: re-scoped, low value.** The two `grim_cvt_f32_f16` launch sites (gemm_launchers.rs:374, :1269) are the f32->f16 activation conversion feeding the m >= 64 f16 PREFILL GEMM (comment at :368-370), not the decode path. At prefill the GEMM compute dwarfs a launch, and the repo already has the fused-mirror entry `launch_quantize_q8_1_f16` for the q8_1 side. Fusing the prefill cvt into its producer is possible but would not move decode throughput, so it is not pursued.
