---
id: MP-3
state: open
area: quant-gemm
---

Specialized quantized GEMM families (MP-3): GPTQ, AWQ, NVFP4, Nutcracker, W8A8, f16 decode GEMM, MXFP4 GEMM and the fused_quant_gemm_* variants have no Metal kernels; CUDA has dedicated families for each.

Evidence: kernel-name mapping in [README.md](README.md).
