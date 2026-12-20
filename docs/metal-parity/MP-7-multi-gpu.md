---
id: MP-7
state: closed-not-applicable
area: multi-gpu
---

Multi-GPU and sharding (MP-7): CUDA ships NCCL collectives and FSDP; Metal has no multi-device transport or sharded-data-parallel support.

Not a parity requirement: Apple hardware has no multi-GPU interconnect, so Metal cannot offer NCCL/FSDP equivalents. Closed per the project owner.

Evidence: kernel-name mapping in [README.md](README.md).
