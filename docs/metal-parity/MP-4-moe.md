---
id: MP-4
state: open
area: moe
---

MoE kernel depth (MP-4): align_block_size, fused grouped dispatch, WMMA gate/up/down, and backward dx/dw are CUDA-only; Metal has fused dispatch and a mega-kernel.

Evidence: kernel-name mapping in [README.md](README.md).
