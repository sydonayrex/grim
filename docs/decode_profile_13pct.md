# Decode profile — the 13% deficit (MTP-off, M=1 graph)

## tok/s (M=1 graph, fixed)
| context | grim M=1 | Ollama | note |
|---|---|---|---|
| base (~7) | 13.4 | 15.44 | grim ~13% slower |
| 4k | 17.2 | — | grim faster (Ollama base 15.44) |
| 16k | 13.0 | — | |
| 32k | 12.6 | — | |

The deficit is at SHORT context (capture/warmup amortized over few tokens); at 4k grim is faster.

## 4k kernel breakdown (top launches, 32-tok run, 267 steps)
- grim_dot4_q5k_q81_gemv_sub_v2 : 393  (Q5_K GEMV)
- grim_cvt_f32_f16              : 392  (f32->f16 conversion — overhead target)
- grim_wmma_f16_tn_128x128x32   : 369  (WMMA GEMM)
- grim_dot4_iq4xs_q81_gemv_sub_v8 : 351 (IQ4XS GEMV)
- grim_quantize_q8_1            : 329  (quantize)
- grim_dot8_w4a4_gemv / _v5     : 309 each
- grim_fp32_gemv_row_per_cta    : 288
- grim_argmax_stage1/2          : 268 each (sampling)

## Optimization targets (help both M=1 and M=2)
1. grim_cvt_f32_f16 (392) — eliminate f32->f16 conversion (keep f16 or fuse).
2. grim_quantize_q8_1 (329) — fuse quantize into the producing kernel.
3. GEMV kernels dominate — the decode is memory-bound (282 GB/s achieved).

## llama.cpp kernel/decoder comparison (built from source, ROCm, same 27B Q4_K_M, 2 GPUs)
`llama-bench -m models/qwen38-27b/Qwen3.8-27B-Q4_K_M.gguf -p 8 -n 64 -r 2`:
- prompt eval: 117.87 tok/s
- decode: 21.36 ± 0.18 tok/s
Grim MTP-off: 13.4 tok/s base, 17.2 tok/s at 4k -> ~37% (base) / ~19% (4k) slower than
llama.cpp decode. Ollama (15.44) sits between. llama.cpp uses f16 KV by default; grim Q8_1.
Per-kernel breakdown not exposed by llama-bench; the aggregate is the comparable number.
