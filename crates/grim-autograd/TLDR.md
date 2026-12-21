# Purpose

`grim-autograd` is grim's scoped reverse-mode automatic differentiation engine for
parameter-efficient and full-parameter fine-tuning. It records a tape of only the
operations that touch the trainable path (LoRA/QLoRA adapters, DoRA, Scythe, VeRA, ...),
runs exact backward passes into `TrainableParams` gradient buffers, and supplies
optimizers (AdamW, PagedAdamW, Lion, Adafactor, GaLore, LOMO/AdaLomo, CAME, Sophia,
Muon), preference losses (DPO, GRPO, KTO, SimPO, ORPO), adapter initializers, collators,
and gradient-transform helpers. It is a runtime-layer crate consumed by `grim-engine`,
`grim-garage`, and `grim-cli`.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim`. Default branch `main`; all work lands via pull requests.
- No narrower owner is declared for this crate.

# Skills

Inherit the root chain (`../../TLDR.md`); this crate narrows it:

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems code
  - Source: `rust`, `rust-testing`
  - Trigger: any change in this crate; parity/golden tests for tape, loss, and optimizer math.
- Training semantics
  - Source: `ai-training-expert`
  - Trigger: changes to the tape, backward rules, optimizer updates, or PEFT variants.

# Local Contracts

- **Scope.** `AutogradScope` is `LoRAOnly` (default) or `FullParameter`; the tape is
  designed to record only adapter-touching ops in the default mode.
- **Tape contents.** `TapeKind` covers MatMul, Add, Scale, LoRAApply, SiluMul, RmsNorm,
  Rope, Softmax, Embedding, and SelectiveScan. Each `TapeEntry` stores kind, input and
  output `TensorId`s, an optional `ParamId`, op metadata, `segment_idx`, and
  `is_checkpoint`.
- **Tensor ownership.** `TensorId` is a `u32` id only; the tape owns tensor data in its
  `HashMap<TensorId, Tensor>`. `register_param` also records the `ParamId -> TensorId`
  mapping used to route gradients.
- **Backward traversal.** `backward` walks entries in reverse, skips entries whose
  output has no incoming gradient, accumulates per-tensor gradients, and accumulates
  adapter gradients into `TrainableParams`. `accumulate_grad` is a no-op for frozen
  parameters, so base weights are tracked without allocating updates.
- **Gradient checkpointing.** `set_checkpoint_segs(n)` enables segment-wise
  checkpointing when `n > 1`; `mark_segment_boundary` sets `current_segment` and stores
  a boundary tensor. `free_intermediate_activations` retains boundaries, parameter
  tensors, cross-segment inputs, and externally produced inputs; backward replays freed
  segments into an overlay and evicts them when leaving a segment.
- **Fused step.** `Tape::drain_and_step(loss_grad, loss_id, params, optimizer)` runs
  `backward_step`, returns per-tensor gradients, and clears the tape.
- **Parameter identity.** `ParamId { layer_idx, adapter_id, point, is_a }`;
  `LoRAInjectionPoint` has 8 variants (Q/K/V/O/Gate/Up/Down projections plus Logits), and
  `all_standard_qlora()` is the 7 non-logits points.
- **Device dispatch.** `pick_device_for_tensor` matches the tensor's storage device.
  ROCm uses the process-wide shared `RocmDevice` (per-op `try_new` + drop would run the
  ROCm destructor on every dispatch); unavailable optional backends fall back to CPU.
- **Features.** Default is `rocm-mem`; `cuda-mem`, `metal-mem`, and `vulkan-mem` are
  opt-in; `gpu-selection` enables all four.
- **Inherited workspace rules.** Edition 2024, MSRV 1.86.0, and `[workspace.lints]`
  deny warnings - do not paper over warnings with `#[allow]`.

# Work Guidance

- Build: `cargo build -p grim-autograd`
- Test: `cargo test -p grim-autograd --no-fail-fast`
- Integration tests live in `tests/` (golden LoRA, cross-entropy GPU, L0 parity, MXFP and
  Q4_K backward, optimizer parity, preference trainer, Scythe, selective scan, turbo
  finetune, OmniGrad).
- Numerical changes need a golden/parity test; performance claims need a measured
  same-session comparison (root TLDR, "Numbers before claims").

# Verification

- `cargo build -p grim-autograd` - no build result is recorded in this document; run it.
- `cargo test -p grim-autograd --no-fail-fast` - no test result is recorded here; run it
  and report actual output.
- `cargo fmt --all -- --check` and clippy with `-D warnings` (root TLDR).

# Child TLDR Index

No child TLDRs.
