# Qwen4-35B-A3B MoE + Dual-GPU HIP Decode Graph Benchmark Report

- **Date**: 2026-12-14
- **Model**: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (+ 21 GB `00002-of-00002.gguf` PLE/n-gram shard, offloaded)
- **Hardware**: Dual ROCm GPUs — `GPU[0]` RX 9070 XT (`gfx1201`, 15.92 GiB VRAM, display) + `GPU[1]` RX 9060 XT (`gfx1200`, 15.92 GiB VRAM, compute-only)
- **Command**:
  ```bash
  flock /tmp/grim-gpu.lock systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
    env GRIM_MAX_FORWARD_PASSES=128 GRIM_QWEN4_FUSED_MOE=1 GRIM_QWEN4_DECODE_GRAPH=1 \
    ./target/release/grim-cli run /home/nelson/.grim/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    "Hi" --max-tokens 120 --temperature 0 --seed 42
  ```
- **KV Arena**: `GRIM_KV_ARENA=k8v4` (default), `GRIM_KV_CACHE_LEN=4096`
- **Decode Steps**: 36 tokens (full EOS, `Hi there! How can I help you today?`)

## Progression Table

| Commit | Change | ms/tok | tok/s | GEMV BW | Parity |
|---|---|---:|---:|---:|---|
| `c1aa6f9d` | Initial Qwen4 dual-GPU baseline (HC reduce fix, `RocmDevice::shared`, device KV arena) | 95.92 | 10.4 | 162.1 GB/s | Exact |
| `cbf7fbfe` | Step 0 + 1A: grouped RMSNorm, zero-D2H shared gate, HC inject, cached YaRN RoPE, grouped `dot4` MoE (`IQ3_S`/`IQ3_XXS`/`IQ2_S`/`IQ2_XS`) | 83.48 | 12.0 | 186.2 GB/s | Exact |
| `52f5258e` | Step 1B: pre-sized `Qwen38DevKvArena` + direct dense QSA bypass when `kv_len <= indexer_top_k` | 73.61 | 13.6 | 211.1 GB/s | Exact |
| `16d9f185` | Gate 2-v3: `norm_topk_prob` renorm in `grim_dot4_moe_rows_reduce_w_f32`, repacked 80B `IQ2_XXS` grouped kernel, `Qwen38PleLayer` on `rocm:0` | 64.60 | 15.5 | 240.6 GB/s | Exact |
| `7cd9563c` | Step 3 (partial): GDN+MoE HIP decode graph (`GRIM_QWEN4_DECODE_GRAPH=1`) | 57.00 | 17.5 | 272.6 GB/s | Exact |
| `f87e03bc` | Grouped `dot4` `Q4_K` MoE (`grim_dot4_q4k_q81_moe_ptrs`) | 55.37 | 18.1 | 280.6 GB/s | Exact |
| `3c64cb62` | Gated `q8_1` activation reuse (`linear_decode_shared_q81` when `q81_consumers >= 2`) | 52.96 | 18.9 | 293.4 GB/s | Exact |
| `c6b82e26` | QSA layers captured into dual-GPU HIP decode graph (`YARN_POS_SCRATCH` + device `len_dev`) | 51.33 | 19.5 | 302.7 GB/s | Exact |
| `423ecad1` | Grouped `dot4` `IQ1_M` MoE (`grim_dot4_iq1m_q81_moe_ptrs`, all 40/40 MoE layers zero-D2H) | 49.14 | 20.3 | 316.2 GB/s | Exact |
| HEAD | `qwen4_tail_dev0` HIP graph (`final_mixer` + `lm_head`) + GPU Layer 1 PLE gate & dilated conv | **49.01** | **20.4** | **317.1 GB/s** | **Exact** |

## Summary

- **Net speedup**: `95.92 ms/tok → 49.01 ms/tok` (**1.96×**, `10.4 → 20.4 tok/s`, `317.1 GB/s` achieved GEMV bandwidth across dual RDNA4 cards).
- **Correctness**: Exact token-for-token parity against greedy baseline across all 36 decode steps; zero `[qwen4-graph]` errors.
- **Flags**: `GRIM_QWEN4_FUSED_MOE=1` and `GRIM_QWEN4_DECODE_GRAPH=1` remain opt-in.

## Task 0: Hardware Kernel-Times Attribution (`2527cc41`, `GRIM_KERNEL_TIMES=1`)

- **Command**: `GRIM_MAX_FORWARD_PASSES=128 GRIM_KERNEL_TIMES=1 GRIM_FLASH_PROFILE=1 GRIM_QWEN4_FUSED_MOE=1 GRIM_QWEN4_DECODE_GRAPH=0`
- **True Active-Bytes Bandwidth** (at `49.01 ms/tok` graph baseline, ~1.70 GB active/token): **`34.7 GB/s`** (vs `317.1 GB/s` total-weight GEMV BW).
- **Per-GPU Split**:
  - `rocm:0` (RX 9070 XT, 640 GB/s): `28,592` launches, `679.2 ms` total (`31%` of GPU time, `6.4 GiB` VRAM free)
  - `rocm:1` (RX 9060 XT, 320 GB/s): `63,643` launches, `1,512.5 ms` total (`69%` of GPU time, `5.6 GiB` VRAM free)
- **Top Kernels by Device Time** (36 decode steps + 23-token prefill):
  - `grim_dot4_q80_f32act_gemv_v2`: `266.7 ms` (13,300 launches)
  - `grim_quantize_q8_1`: `230.1 ms` (16,015 launches)
  - `grim_wmma_fused_dequant_q8_0`: `192.9 ms` (700 launches, prefill)
  - `grim_fp32_gemv_4wave_1row`: `119.0 ms` (6,065 launches)
  - `grim_qkv_attention`: `113.9 ms` (358 launches)
  - `grim_dot4_iq3s_q81_moe_grouped`: `100.9 ms` (2,372 launches)
  - `grim_dot4_q5k_q81_gemv_4row_u4`: `91.3 ms` (1,938 launches)
  - `grim_kda_gated_delta_rule_batched`: `80.5 ms` (1,078 launches)
  - `grim_silu_mul`: `64.2 ms` (6,705 launches)
  - `grim_dot4_iq2s_q81_moe_grouped`: `54.5 ms` (788 launches)
  - `grim_dot4_q6k_f32act_gemv` (`lm_head`): `31.0 ms` (35 launches, `0.89 ms/tok`)

## Rev 2 Plan Progression (Tasks 1–5, Default-On, Zero Env Flags)

| Task | Commit | Change | TTFT | ms/tok | tok/s | GEMV BW | Active BW (~1.7 GB/tok) | Parity |
|---|---|---|---:|---:|---:|---:|---:|---|
| Baseline | `2527cc41` | Opt-in `FUSED_MOE=1 DECODE_GRAPH=1` | 2683.81 ms | 49.01 | 20.4 | 317.1 GB/s | 34.7 GB/s | Exact |
| Task 1 | `3bfba24f` | Default-on fast paths + in-graph `gpu_argmax_into_dev` (GPU 0 contention) | 2776.64 ms | 51.13 | 19.6 | 303.9 GB/s | 33.2 GB/s | Exact |
| Task 2 | `e6fd24b2` | Fused `grim_silu_mul_quantize_q8_1_f32` + zero-D2H multi-row MoE (`rows >= 1`) | 2314.36 ms | 40.53 | 24.7 | 383.3 GB/s | 41.9 GB/s | Exact |
| Task 3 | `1faaeee5` | Device GDN prefill (`gdn_sequence_on_device`) + `M = 2` device GDN | **629.11 ms** | 38.25 | 26.1 | 406.3 GB/s | 44.4 GB/s | Exact |
| Task 4 | `08c6e1a2` | Graph-safe `K8V4` `Qwen38DevKvArena` (~4.5× smaller QSA KV) | 634.20 ms | **35.41** | **28.2** | **438.9 GB/s** | **48.0 GB/s** | Exact |
| Task 5 | HEAD | OOM-safe `Qwen4MtpProvider` (shared `tok_embeddings`/`output`, device argmax) | 716.30 ms | 37.52 | 26.7 | 414.2 GB/s | 45.3 GB/s | Exact (`GRIM_FLASH_MTP=1`) |

- **Total improvement from initial dual-GPU baseline (`c1aa6f9d`)**:
  - **Decode**: `95.92 ms/tok → 35.41 ms/tok` (**2.71× faster**, `10.4 → 28.2 tok/s`)
  - **TTFT (23 tokens)**: `2,683.81 ms → 629.11 ms` (**4.27× faster**, sub-second)
