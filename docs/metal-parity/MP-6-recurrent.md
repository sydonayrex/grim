---
id: MP-6
state: open
area: recurrent
---

Recurrent/KDA depth (MP-6): KDA step/scan/batched, head norm gate, selective-scan backward and short causal conv1d are CUDA-only; rwkv time/channel mix still has host fallbacks.

Evidence: kernel-name mapping in [README.md](README.md).
