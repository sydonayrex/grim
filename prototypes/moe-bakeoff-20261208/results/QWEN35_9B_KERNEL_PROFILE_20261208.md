# /tmp/prof_qwen35/kern_kernel_trace.csv
# total kernel GPU time: 470.9 ms across 48 kernels

| Kernel | calls | total ms | share | mean us | min us | max us | grid sample | wg | LDS | VGPR |
|---|---|---|---|---|---|---|---|---|---|---|
| grim_dot8_w4a4_gemv_v5 | 1703 | 111.50 | 23.7% | 65.5 | 8.5 | 328.1 | ('32768', '1', '1') | ('128', '1', '1') | 0 | 104 |
| grim_mmq_q4k_wmma_32x64 | 262 | 85.32 | 18.1% | 325.6 | 102.5 | 787.9 | ('16384', '1', '1') | ('128', '1', '1') | 4608 | 96 |
| grim_dot4_q6k_f32act_gemv | 16 | 42.37 | 9.0% | 2648.3 | 2630.8 | 2853.0 | ('1986560', '1', '1') | ('32', '1', '1') | 0 | 128 |
| grim_dot4_q5k_q81_gemv_sub_v2 | 624 | 40.52 | 8.6% | 64.9 | 40.0 | 223.4 | ('32768', '1', '1') | ('32', '1', '1') | 0 | 112 |
| grim_dot4_q6k_q81_gemv_sub_v4 | 273 | 31.82 | 6.8% | 116.6 | 13.0 | 447.0 | ('16384', '1', '1') | ('64', '1', '1') | 0 | 56 |
| grim_mmq_q5k_wmma_32x64 | 96 | 21.22 | 4.5% | 221.1 | 147.8 | 596.4 | ('16384', '1', '1') | ('128', '1', '1') | 4608 | 96 |
| grim_wmma_fused_dequant_q6k | 21 | 16.95 | 3.6% | 807.2 | 165.0 | 1700.0 | ('2048', '1', '1') | ('128', '1', '1') | 6656 | 72 |
| grim_mmq_q6k_wmma_32x64 | 42 | 14.55 | 3.1% | 346.3 | 91.2 | 950.9 | ('2048', '1', '1') | ('128', '1', '1') | 4096 | 88 |
| grim_quantize_q8_1 | 993 | 13.87 | 2.9% | 14.0 | 3.5 | 221.1 | ('196608', '1', '1') | ('32', '1', '1') | 0 | 16 |
| grim_kda_gated_delta_rule_norm_gate | 312 | 13.30 | 2.8% | 42.6 | 33.6 | 89.8 | ('4096', '1', '1') | ('128', '1', '1') | 512 | 88 |
| grim_dot8_w4a4_gemv_rows_r2 | 131 | 9.27 | 2.0% | 70.8 | 10.2 | 157.1 | ('32768', '1', '1') | ('128', '1', '1') | 0 | 184 |
| grim_add_rms_norm_decode | 832 | 9.10 | 1.9% | 10.9 | 7.8 | 226.0 | ('256', '1', '1') | ('256', '1', '1') | 512 | 16 |
| grim_kda_gated_delta_rule_scan_v3_reg128 | 48 | 6.98 | 1.5% | 145.5 | 108.0 | 280.1 | ('4096', '1', '1') | ('128', '1', '1') | 1536 | 56 |
| __amd_rocclr_copyBuffer | 1630 | 6.92 | 1.5% | 4.2 | 1.9 | 228.8 | ('1024', '1', '1') | ('512', '1', '1') | 0 | 16 |
| grim_fp32_gemv_row_per_cta | 672 | 5.83 | 1.2% | 8.7 | 4.9 | 77.9 | ('16384', '16', '1') | ('256', '1', '1') | 512 | 16 |
| grim_sample_logits_stochastic | 12 | 5.55 | 1.2% | 462.8 | 303.9 | 764.2 | ('1024', '1', '1') | ('1024', '1', '1') | 8192 | 16 |
| grim_qkv_attention_splitk_combine | 104 | 3.94 | 0.8% | 37.9 | 32.8 | 66.2 | ('4096', '1', '1') | ('256', '1', '1') | 0 | 16 |
| grim_f32_splitk_partial_64x64x16 | 24 | 3.86 | 0.8% | 161.0 | 100.2 | 258.4 | ('128', '1', '2') | ('128', '1', '1') | 17408 | 256 |
| grim_rms_norm | 256 | 3.54 | 0.8% | 13.8 | 10.7 | 30.9 | ('1024', '1', '1') | ('256', '1', '1') | 0 | 16 |
| grim_dot4_q5k_q81_gemv_rows_r2 | 48 | 3.44 | 0.7% | 71.6 | 42.2 | 154.9 | ('32768', '1', '1') | ('32', '1', '1') | 0 | 104 |
| grim_kda_gated_delta_rule_batched | 48 | 2.45 | 0.5% | 51.0 | 32.1 | 82.2 | ('4096', '1', '1') | ('256', '1', '1') | 0 | 80 |
| grim_quantize_u4_group128 | 1275 | 2.28 | 0.5% | 1.8 | 1.2 | 5.8 | ('1024', '1', '1') | ('32', '1', '1') | 0 | 24 |
| grim_rms_norm_decode | 208 | 2.22 | 0.5% | 10.7 | 8.6 | 18.4 | ('256', '1', '1') | ('256', '1', '1') | 512 | 16 |
| grim_kda_head_norm_gate | 48 | 1.88 | 0.4% | 39.3 | 23.9 | 64.3 | ('256', '1', '1') | ('256', '1', '1') | 0 | 40 |
| grim_rope_dev_base | 208 | 1.70 | 0.4% | 8.2 | 6.4 | 19.3 | ('2048', '1', '1') | ('256', '1', '1') | 0 | 56 |
| grim_row_copy | 345 | 1.38 | 0.3% | 4.0 | 1.8 | 16.1 | ('256', '1', '1') | ('256', '1', '1') | 0 | 8 |
| __amd_rocclr_fillBufferUnAligned | 314 | 1.21 | 0.3% | 3.8 | 1.7 | 32.1 | ('1024', '1', '1') | ('256', '1', '1') | 0 | 8 |
| grim_add | 192 | 1.21 | 0.3% | 6.3 | 2.0 | 29.6 | ('65536', '1', '1') | ('256', '1', '1') | 0 | 8 |
| grim_silu_mul | 304 | 0.89 | 0.2% | 2.9 | 1.2 | 9.9 | ('12288', '1', '1') | ('256', '1', '1') | 0 | 16 |
| grim_short_conv1d_causal_step | 312 | 0.84 | 0.2% | 2.7 | 2.1 | 7.8 | ('8192', '1', '1') | ('256', '1', '1') | 0 | 16 |
| grim_transpose_2d_f32 | 48 | 0.78 | 0.2% | 16.3 | 6.2 | 28.1 | ('131072', '1', '1') | ('256', '1', '1') | 0 | 8 |
| grim_short_conv1d_scan | 72 | 0.62 | 0.1% | 8.6 | 3.6 | 24.4 | ('8192', '1', '1') | ('256', '1', '1') | 0 | 24 |
| grim_silu_mul_quant_q81 | 208 | 0.46 | 0.1% | 2.2 | 1.5 | 7.2 | ('12288', '1', '1') | ('256', '1', '1') | 0 | 16 |
| grim_qkv_attention_q81kv_v2_coop | 24 | 0.43 | 0.1% | 17.9 | 6.6 | 27.0 | ('2048', '16', '1') | ('128', '1', '1') | 8704 | 48 |
| grim_kv_append_q81 | 208 | 0.41 | 0.1% | 2.0 | 1.4 | 8.0 | ('1024', '1', '1') | ('32', '1', '1') | 0 | 8 |
| grim_qkv_attention_dev_q81_gqa_splitk | 104 | 0.36 | 0.1% | 3.5 | 2.8 | 10.8 | ('8192', '4', '1') | ('128', '1', '1') | 2560 | 104 |
| grim_bump_i32 | 208 | 0.32 | 0.1% | 1.5 | 1.0 | 6.2 | ('1', '1', '1') | ('1', '1', '1') | 0 | 8 |
| grim_col_copy | 48 | 0.26 | 0.1% | 5.4 | 4.2 | 12.2 | ('4096', '1', '1') | ('256', '1', '1') | 0 | 8 |
| grim_sigmoid | 24 | 0.26 | 0.1% | 10.7 | 2.2 | 26.2 | ('65536', '1', '1') | ('256', '1', '1') | 0 | 8 |
| grim_mul | 24 | 0.20 | 0.0% | 8.5 | 2.1 | 25.3 | ('65536', '1', '1') | ('256', '1', '1') | 0 | 8 |
| grim_sigmoid_mul | 104 | 0.19 | 0.0% | 1.8 | 1.4 | 6.2 | ('4096', '1', '1') | ('256', '1', '1') | 0 | 16 |
| grim_split_2d_halves | 104 | 0.17 | 0.0% | 1.6 | 1.2 | 7.0 | ('4096', '1', '1') | ('256', '1', '1') | 0 | 16 |
| grim_rope_yarn | 48 | 0.16 | 0.0% | 3.2 | 2.5 | 5.7 | ('12288', '1', '1') | ('256', '1', '1') | 0 | 24 |
| grim_kv_quantize_rows_q81 | 48 | 0.15 | 0.0% | 3.0 | 2.4 | 6.8 | ('16384', '1', '1') | ('256', '1', '1') | 0 | 16 |
| grim_split_k_reduction_f32 | 24 | 0.07 | 0.0% | 2.9 | 2.3 | 3.9 | ('256', '1', '1') | ('256', '1', '1') | 0 | 8 |
| grim_embedding_q4k_gather | 13 | 0.04 | 0.0% | 3.3 | 2.1 | 7.8 | ('4096', '1', '1') | ('256', '1', '1') | 0 | 16 |
| grim_repeat_penalty_apply | 12 | 0.04 | 0.0% | 3.2 | 2.6 | 6.7 | ('1024', '1', '1') | ('1024', '1', '1') | 0 | 16 |
| grim_embedding_q4k | 3 | 0.04 | 0.0% | 12.7 | 4.5 | 27.4 | ('65536', '1', '1') | ('256', '1', '1') | 0 | 16 |

## Run context

- Model: `models/qwen35-9b/Qwen3.5-9B-Q4_K_M.gguf` (Qwen3.5 hybrid: 32 layers, hidden 4096, GQA 16 heads / 4 KV heads, head_dim 256, full-attention every 4th layer, KDA/GDN state 128).
- GPU: HIP device 1 = RX 9060 XT (gfx1200). Profiler: rocprofv3 `--kernel-trace`.
- Prompt 23 tokens, max 12 new tokens: TTFT **110.67 ms**, decode **28.70 ms/token = 34.8 tok/s**, engine-reported **197.9 GB/s achieved GEMV bandwidth**, KV arena Q8_1 (4096 cap), prefill chunk 32768, dequant_prefill min_m=64.
- Total kernel GPU time in trace: **470.9 ms** over **48 distinct kernels**.

## Family coverage from this one run

| Family | Exercised? | Kernels seen |
|---|---|---|
| GEMV (dot4/dot8) | yes | `grim_dot8_w4a4_gemv_v5` (23.7% of time), `grim_dot4_q6k_f32act_gemv`, `grim_dot4_q5k_q81_gemv_sub_v2`, `grim_dot4_q6k_q81_gemv_sub_v4`, `grim_dot4_q5k_q81_gemv_rows_r2` |
| MMQ | yes | `grim_mmq_q4k_wmma_32x64` (18.1%), `grim_mmq_q5k_wmma_32x64`, `grim_mmq_q6k_wmma_32x64` |
| WMMA / GEMM | yes | `grim_wmma_fused_dequant_q6k`, `grim_fp32_gemv_row_per_cta`, `grim_f32_splitk_partial_64x64x16`, `grim_split_k_reduction_f32` |
| Quant | yes | `grim_quantize_q8_1` (993 calls), `grim_quantize_u4_group128` |
| GDN / KDA | yes | `grim_kda_gated_delta_rule_norm_gate`, `grim_kda_gated_delta_rule_scan_v3_reg128`, `grim_kda_gated_delta_rule_batched`, `grim_kda_head_norm_gate`, `grim_short_conv1d_causal_step`, `grim_short_conv1d_scan` |
| Attention | yes | `grim_qkv_attention_splitk_combine`, `grim_qkv_attention_q81kv_v2_coop`, `grim_qkv_attention_dev_q81_gqa_splitk` |
| KV cache | yes | `grim_kv_append_q81`, `grim_kv_quantize_rows_q81` |
| RMSNorm | yes | `grim_rms_norm`, `grim_rms_norm_decode`, `grim_add_rms_norm_decode` |
| LDS | yes | LDS-bearing kernels: `grim_mmq_*_wmma_32x64` (4608 B), `grim_wmma_fused_dequant_q6k` (6656 B), `grim_f32_splitk_partial_64x64x16` (17408 B), `grim_qkv_attention_q81kv_v2_coop` (8704 B), `grim_sample_logits_stochastic` (8192 B) |
| MoE | **no** | dense 9B model has no MoE layers — needs a MoE checkpoint |
| MTP | **no** | this checkpoint has no MTP head — needs an MTP model |

## Reading the table (slow vs fast)

- **Dominant kernels by total time:** `grim_dot8_w4a4_gemv_v5` 111.5 ms (23.7%) and `grim_mmq_q4k_wmma_32x64` 85.3 ms (18.1%) alone are 42% of all kernel time. `grim_dot4_q6k_f32act_gemv` is third at 42.4 ms from only 16 calls (2.65 ms each) — the worst per-call latency in the run.
- **High per-call cost:** `grim_dot4_q6k_f32act_gemv` 2648 us/call, `grim_wmma_fused_dequant_q6k` 807 us, `grim_sample_logits_stochastic` 463 us, `grim_mmq_q6k_wmma_32x64` 346 us, `grim_mmq_q4k_wmma_32x64` 326 us.
- **Cheap/fast:** the KDA scan/norm/gate kernels (~40-146 us), `grim_rms_norm` (~14 us), `grim_kv_append_q81` (~2 us), `grim_quantize_q8_1` (~14 us).
- The engine's own summary puts end-to-end decode at 197.9 GB/s achieved GEMV bandwidth, i.e. ~65% of the ~306 GB/s DRAM peak at M=1 decode.
