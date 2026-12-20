---
id: MP-1
state: open
area: sampling
---

Device-side sampling and speculative selection (MP-1): Metal SamplingOps is an empty impl; add MSL kernels for argmax/stochastic sampling, repetition penalty, speculative rejection and tree verification, mirroring CUDA's device_sampler.rs and speculative_sampler.rs.

Evidence: kernel-name mapping in [README.md](README.md).
