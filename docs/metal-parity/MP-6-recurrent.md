---
id: MP-6
state: resolved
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

## KDA batched step: extracted reference semantics (from CUDA)

For one token, `idx` over `num_value_heads * head_dim`, `h = idx/head_dim`,
`j = idx % head_dim`, `key_dim = num_key_heads * head_dim`:

- `q_raw = conv_out + (h % num_key_heads)*head_dim`
- `k_raw = conv_out + key_dim + (h % num_key_heads)*head_dim`
- `v_raw = conv_out + 2*key_dim + h*head_dim`
- `gate = softplus(alpha[h] + dt_bias[h]) * ssm_a[h]`, `decay = exp(gate)`,
  `beta = sigmoid(beta[h])`
- `q`/`k` are L2-normalised; `s_row = S + (h*head_dim + j)*head_dim`
- `pred = sum_i k_norm[i] * (decay * s_row[i])`,
  `delta = beta * (silu(v_raw[j]) - pred)`,
  `s_row[i] = decay*s_row[i] + k_norm[i]*delta`,
  `acc[j] = (sum_i q_norm[i]*s_row[i]) * rsqrt(head_dim)`
- separate `kda_head_norm_gate`: `out[j] = acc[j] * inv_rms * norm_weight[j] * g`,
  `inv_rms = 1/sqrt(sum(acc^2)/head_dim + eps)`, `g = silu(z[j])` or 1.

Assumption to confirm in the CUDA host: the exact L2-norm epsilon (`rsqrt(ss + eps)`
vs `rsqrt(max(ss, eps))`).
- `kda_gated_delta_rule_batched` implemented (one threadgroup per value head; serial L2 norms, in-place state rows, RMS-norm + norm_weight + optional silu(z) gate) with a parity test. `kda_gated_delta_rule_scan` remains.
- `kda_gated_delta_rule_scan` implemented by replaying the batched kernel per position with buffer/output offsets, with a parity test against per-position batched calls. KDA family complete; RWKV path still awaits the formulation decision.
- `selective_scan_backward` implemented (dx and previous-state gradient, mirroring the CPU reference) with a parity test.
- RWKV formulation decided: canonical RWKV-4 WKV (option #2). Time-mix now runs on device (`grim_rwkv_time_mix_seq`, one thread per (batch, channel) carrying aa/bb state, r = gate, time_decay = w[d], zero time-first) with a parity test. Channel-mix remains.
- RWKV channel-mix now runs on device (`grim_rwkv_channel_mix`, matching the op formula sigmoid(r)*relu(k)^2*v) with a parity test. MP-6 is complete.
- `kda_head_norm_gate` implemented as a standalone device kernel (per-head RMS norm, norm_weight, optional silu(z) gate) with a parity test.
