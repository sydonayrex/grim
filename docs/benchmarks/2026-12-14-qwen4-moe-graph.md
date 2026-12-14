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
