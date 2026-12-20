---
id: MP-3
state: open
area: quant-gemm
---

Specialized quantized GEMM families (MP-3): GPTQ, AWQ, NVFP4, Nutcracker, W8A8, f16 decode GEMM, MXFP4 GEMM and the fused_quant_gemm_* variants have no Metal kernels; CUDA has dedicated families for each.

Evidence: kernel-name mapping in [README.md](README.md).
- First quant GEMM family: `grim_fused_dequant_gemm_mxfp8` (A f32 x MXFP8 B), wired into `quantized_matmul` for MxFp8 storage, with a CPU-reference parity test.
- Second quant GEMM family: `grim_fused_dequant_gemm_nvfp4` (A f32 x NVFP4 B), wired into `quantized_matmul` for NvFp4 storage, with a CPU-reference parity test.
- Third quant GEMM family: `grim_fused_dequant_gemm_nutfp4` (Nutcracker decode over the NVFP4 byte layout), wired into `quantized_matmul` for NutFp4 storage, with a CPU-reference parity test.
- Fourth quant GEMM family: `grim_decode_gemm_f16` (f16 x f16 with f32 accumulation) as `MetalDevice::decode_gemm_f16`, with a parity test.
- Fifth quant GEMM family: `grim_w8a8_fp8_gemm` (FP8 E4M3 x FP8 with per-tensor scales) with a parity test.
- GPTQ/AWQ: blocked on the GroupInt layout logic (`gptq_segment_offsets`) living in the CUDA backend; it must move to a shared crate before Metal can route it.
