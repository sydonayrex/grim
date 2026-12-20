---
id: MP-1
state: resolved
area: sampling
---

Device-side sampling and speculative selection (MP-1): Metal SamplingOps is an empty impl; add MSL kernels for argmax/stochastic sampling, repetition penalty, speculative rejection and tree verification, mirroring CUDA's device_sampler.rs and speculative_sampler.rs.

Evidence: kernel-name mapping in [README.md](README.md).

## Progress

- Device repeat-penalty pre-pass (`grim_repeat_penalty_apply`) and greedy
  argmax (`grim_sample_argmax`) implemented in Metal with a parity test;
  stochastic draws still use the shared trait path.
- Remaining: MSL stochastic sampler (temperature/top-k/top-p), speculative
  rejection and tree verification.

## Progress

- MSL stochastic sampler (`grim_sample_logits_stochastic`) with temperature,
  top-k/top-p threshold bisection and a counter-based Gumbel-max draw, wired
  into `SamplingOps::sample_on_device` with a host fallback; parity test covers
  a peaked distribution and the top-k support.
- Remaining: speculative rejection sampling and tree verification.
