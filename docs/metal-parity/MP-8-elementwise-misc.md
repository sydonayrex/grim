---
id: MP-8
state: open
area: elementwise-misc
---

Elementwise/misc breadth (MP-8): tanh, add_scalar, broadcast bias, gelu_tanh_mul, row_scale, scale_bias epilogue, in-place rms_norm, LoRA accumulate, byte gather, embedding_backward, optimizer step variants and the Scythe persistent loop are CUDA-only.

Evidence: kernel-name mapping in [README.md](README.md).
