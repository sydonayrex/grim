---
id: MP-6
state: open
area: recurrent
---

Recurrent/KDA depth (MP-6): KDA step/scan/batched, head norm gate, selective-scan backward and short causal conv1d are CUDA-only; rwkv time/channel mix still has host fallbacks.

Evidence: kernel-name mapping in [README.md](README.md).

## Finding (needs a decision)

`rwkv_time_mix` and `rwkv_channel_mix` are host-only simplified models
(`state = w*state + k*v; out = state*sigmoid(g)`) while the registered
`grim_rwkv_wkv_recurrence` / `grim_rwkv_channel_mix_full` kernels implement the
full RWKV-4 WKV formulation (`time_first`, `time_decay`, `state_aa/bb/pp`, `r`
gate, token shift). They are not interchangeable: wiring the kernels into those
ops would silently change results. MP-6 needs a decision on which formulation is
canonical before the RWKV path can be completed. The KDA step/scan/batched and
short-conv1d methods have no Metal implementation yet.
- `short_conv1d_causal_step` implemented (causal depthwise conv with in-place state shift) with a parity test. KDA step/scan/batched remain.
- `kda_gated_delta_rule_step` implemented (per-value-row delta rule with in-place state) with a parity test. Batched/scan variants remain.
