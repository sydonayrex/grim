# Metal ↔ CUDA kernel parity

Generated 2026-12-20 from kernel names in
`crates/grim-backend-cuda/src/kernels` (110) and `crates/grim-backend-metal/src/kernels.msl` (88).

- 39 kernel names are identical in both backends.
- 71 CUDA names have no same-named Metal kernel; the table below records the
  Metal equivalent where one exists under a different name.
- Tickets are grouped by subsystem in this directory (`MP-*.md`).

## CUDA-only names → Metal equivalent or gap

| CUDA name(s) | Metal equivalent | Gap ticket |
|---|---|---|
| `grim_flash_decode_stage1`, `grim_flash_decode_stage2` | `grim_flash_decode_split_k` + `grim_softmax_merge` | - (equivalent) |
| `grim_mla_q_kv_norm_split` | `grim_copy_strided` (host split) | MP-5 |
| `grim_mrope_qk` | `grim_mrope` | - (equivalent) |
| `grim_rwkv_channel_mix`, `grim_rwkv_time_mix` | `grim_rwkv_channel_mix_full`, `grim_rwkv_wkv_recurrence` | MP-6 |
| `grim_zero_f32` | `grim_zeros_f32` | - (equivalent) |
| `grim_fused_dequant_gemm_*` (backward) | `grim_fused_dequant_gemm_*` (forward only) | MP-3 |
| `grim_fused_quant_gemm_{fp8,iq4nl,iq4xs,mxfp4,nutcracker,q4_k,q5_k,q6_k,q8_0,q8_0_packed}` | partial: `grim_fused_dequant_gemm_*` | MP-3 |
| `grim_gptq_dequant_gemm`, `grim_awq_dequant_gemm`, `grim_nvfp4_gemm`, `grim_nvfp4_gemv`, `grim_nutcracker_gemm`, `grim_nutcracker_gemv`, `grim_w8a8_fp8_dequant_gemm`, `grim_w8a8_int8_dequant_gemm`, `grim_decode_gemm_f16`, `grim_mxfp4_gemm`, `grim_marlin_gemm_w4a16` | `grim_marlin_gemm` only | MP-3 |
| `grim_moe_align_block_size`, `grim_moe_fused_grouped`, `grim_moe_wmma_gate_up`, `grim_moe_wmma_down`, `grim_moe_backward_dx`, `grim_moe_backward_dw` | `grim_moe_fused_dispatch`, `grim_moe_mega_kernel` | MP-4 |
| `grim_preshuffled_paged_attention`, `grim_reshape_and_cache_preshuffled`, `grim_mla_absorbed_prefill`, `grim_qk_norm_rope`, `grim_rerope` | none | MP-5 |
| `grim_kda_{step,scan,batched}`, `grim_kda_head_norm_gate`, `grim_selective_scan_backward`, `grim_short_conv1d_causal_step` | `grim_gated_delta_net_decode`, `grim_selective_scan*` | MP-6 |
| `grim_sample_logits_argmax`, `grim_sample_logits_stochastic`, `grim_sample_stochastic`, `grim_repeat_penalty_apply`, `grim_speculative_rejection_sample`, `grim_speculative_tree_verify` | `grim_speculative_acceptor` only; `impl SamplingOps for MetalDevice {}` is empty | MP-1 |
| `grim_add_scalar`, `grim_broadcast_bias`, `grim_gelu_tanh_mul`, `grim_log_softmax_vjp_kernel`, `grim_lora_accumulate`, `grim_rms_norm_inplace`, `grim_row_scale`, `grim_scale_bias_epilogue`, `grim_silu_mul_quant_q8_0`, `grim_tanh`, `grim_gather_rows_bytes`, `grim_embedding_backward`, `grim_fused_{adamw,lion,madam}_step`, `grim_scythe_persistent_loop` | partial | MP-8 |
| `grim_dequant_q5k`, `grim_dequant_q6k` | none | MP-9 |
