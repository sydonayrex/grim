---
id: MP-2
state: resolved
area: packed-readback
---

Packed readback coverage (MP-2): dequantize_packed_bytes only knows Q8_0/Q4_K/FP8/MXFP4/MXFP8; every other packed storage (IQ*, Q2K-Q6K, ...) is silently reinterpreted as f32. Extend the match using grim_quant dequantizers and add parity tests.

Evidence: kernel-name mapping in [README.md](README.md).
