# IQ prefill profile + checkpoint census (2026-12-11)

27B GSQ-RCO IQ3_XXS, `GRIM_SPLIT_LAYERS=64,0`, MTP off, warm hsaco, rocprofv3
kernel trace at 301 prompt tokens (TTFT 4.48 s under the profiler).

## Kernel-time breakdown (total 4490 ms)

| ms | % | launches | family |
|---|---|---|---|
| 3397 | 75.7% | 349 | IQ dense GEMM (ldstile) |
| 372 | 8.3% | 504 | WMMA/MMQ GEMM |
| 264 | 5.9% | 24 | IQ/K dense GEMM (grouped scalar) |
| 208 | 4.6% | 28 | WMMA fused dequant |
| 162 | 3.6% | 2371 | other |
| 60 | 1.3% | 506 | GEMV/dot4 (decode-style) |
| 11 | 0.2% | 579 | norm |
| 6 | 0.1% | 192 | silu/act |
| 5 | 0.1% | 653 | quantize |
| 3 | 0.1% | 1128 | memcpy |

The four IQ dense GEMMs:

| kernel | ms | launches |
|---|---|---|
| grim_fused_dequant_gemm_iq2s_ldstile | 1217 | 142 |
| grim_fused_dequant_gemm_iq3xxs_ldstile | 1133 | 83 |
| grim_fused_dequant_gemm_iq2xxs_ldstile | 530 | 60 |
| grim_fused_dequant_gemm_iq2xs_ldstile | 517 | 64 |
| **sum** | **3397** | **75.7%** |

Gate: >= 30% -> proceed with the port plan.

## Checkpoint census (866 tensors, 10.43 GB weights)

| scheme | GB | % weights | tensors |
|---|---|---|---|
| IQ3_S | 2.26 | 21.7% | 97 |
| IQ3_XXS | 2.04 | 19.6% | 83 |
| IQ2_S | 2.00 | 19.2% | 72 |
| IQ4_XS | 1.45 | 13.9% | 33 |
| Q2_K | 0.62 | 6.0% | 28 |
| IQ2_XS | 0.62 | 5.9% | 32 |
| IQ2_XXS | 0.57 | 5.4% | 30 |
| Q4_K | 0.38 | 3.7% | 19 |
| Q6_K | 0.35 | 3.3% | 8 |
| BF16 | 0.05 | 0.5% | 96 |
| IQ1_M / IQ1_S | 0.08 | 0.8% | 8 |
| F32 | 0.01 | 0.1% | 360 |

IQ family: 9.02 GB = 86.5% of weights. Share of IQ bytes: IQ3_S 25.1%, IQ3_XXS 22.7%,
IQ2_S 22.2%, IQ4_XS 16.1%, IQ2_XS 6.8%, IQ2_XXS 6.3%, IQ1_S/IQ1_M 0.8%.

Gate: IQ3_XXS is 22.7% of IQ bytes (>= 10%) -> keep IQ3_XXS as the A1 target, but
the A1 bench must also cover IQ3_S (the largest scheme) and IQ2_S (the largest
measured time share).
