---
id: MP-8
state: open
area: elementwise-misc
---

Elementwise/misc breadth (MP-8): tanh, add_scalar, broadcast bias, gelu_tanh_mul, row_scale, scale_bias epilogue, in-place rms_norm, LoRA accumulate, byte gather, embedding_backward, optimizer step variants and the Scythe persistent loop are CUDA-only.

Evidence: kernel-name mapping in [README.md](README.md).

## Progress

- `add_scalar` device kernel implemented (`grim_add_scalar`) with a parity test.
- Remaining: broadcast_bias, row_scale, scale_bias_epilogue, rms_norm_inplace,
  lora_accumulate, gather_rows_bytes, embedding_backward, optimizer step variants,
  scythe persistent loop.
- `broadcast_bias` and `row_scale` device kernels implemented with a parity test.
- `rms_norm_inplace` (row-per-threadgroup, alias-safe) and `scale_bias_epilogue` implemented with parity tests.
- `gather_rows_into` device kernel (byte-addressed row gather) with parity + bounds tests.
- `lora_accumulate` fused two-stage kernels and the AdamW/Lion/MADAM optimizer steps now dispatch on the GPU and write back (previously the result was discarded).

## Scythe persistent loop - blocked on an engine abstraction

`ScytheTaskDescriptor`/`MoETaskDescriptor` live in `grim-backend-rocm`, and
`grim-engine`'s `ScytheRingExec` is typed to ROCm storage with
`launch_scythe_persistent_dispatch` as an inherent ROCm method (not a
`grim-tensor` trait). A Metal persistent kernel cannot be used until the ring
types move to a backend-neutral crate and the launcher becomes a trait. This is
a design dependency, not a missing MSL kernel.

## Finding: the descriptor module is not backend-neutral yet

`scythe_task_descriptors.rs` (300 lines) mixes the pure descriptor structs/opcodes
with ring-exec code that references `RocmStorage`, so it cannot move to `grim-tensor`
whole (a direct move fails with `cannot find type RocmStorage in the crate root`).
The prerequisite is to split it: descriptors + opcode constants into a neutral
`grim-tensor::scythe`, and the ROCm ring exec (storage-dependent) left in
`grim-backend-rocm`. Only then can a Metal persistent-loop launcher share the contract.
- Metal persistent ring worker implemented (`grim_scythe_persistent_dispatch` + `MetalDevice::launch_scythe_persistent_dispatch`): 64-byte descriptor slots, status lifecycle, bounded and resident modes, uniform threadgroup control flow. Ring protocol test added. Opcode arms beyond nop (RMSNorm/GEMM/MoE) remain.
- Ring opcode arms added: col\/row GEMM (1\/2) and RMSNorm (4), plus `MetalStorage::device_ptr_u64` via `MTLResource.gpuAddress` (the CPU mapping is not the GPU address). Ring test chains norm -> GEMM against a host reference. MoE (6), attention (3), CommFuse (5) and add (7) arms remain.
- Ring ADD arm (opcode 7, elementwise sum of [m,n] buffers) implemented with a ring test. MoE (6), attention (3) and CommFuse (5) arms remain.
- Ring CommFuse arm (opcode 5, copy to peer and local outputs) implemented with a ring test. MoE (6) and attention (3) arms remain.
- Ring attention arm (opcode 3, causal multi-head online softmax) implemented with a ring parity test. Only the MoE (6) arm remains.
- Ring MoE arm (opcode 6) implemented for the FP32 path: parses MoETaskDescriptor from device memory and runs the routed expert gate/up/down MLP. Ring parity test added. The Metal ring now covers every upstream opcode (nop, GEMM, attention, norm, CommFuse, MoE, add).
