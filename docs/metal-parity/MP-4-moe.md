---
id: MP-4
state: resolved
area: moe
---

MoE kernel depth (MP-4): align_block_size, fused grouped dispatch, WMMA gate/up/down, and backward dx/dw are CUDA-only; Metal has fused dispatch and a mega-kernel.

Evidence: kernel-name mapping in [README.md](README.md).
- `moe_align_block_size` implemented on Metal (deterministic single-thread layout, padding sentinel, end offsets in expert_token_count) with a parity test.
- `moe_fused_grouped` implemented (grouped MLP over the aligned sorted layout) with a parity test against `moe_fused_dispatch`.
- `moe_backward_dx` implemented (analytic gradient through gate/up/silu/down per routed pair) with a parity test. `moe_backward_dw` remains.
- `moe_backward_dw` implemented (gate/up/down expert-weight gradients via one kind-parameterized kernel) with an analytic parity test. Only the WMMA perf variants remain in MP-4.
- WMMA MoE gate/up implemented (`grim_moe_wmma_gate_up`: simdgroup 8x8 MMA with threadgroup-staged, zero-padded tiles) with a CPU-reference parity test. WMMA down remains.
- WMMA MoE down implemented (`grim_moe_wmma_down`, atomic float accumulate); the full WMMA gate/up/down path matches `moe_fused_dispatch` end to end. MP-4 is complete.
