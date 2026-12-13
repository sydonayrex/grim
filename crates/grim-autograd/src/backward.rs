//! Reverse-mode tape autograd traversal (WI-T1 item 3).
//! Iterates over the tape entries in reverse order, executing backward functions for each recorded operation.

use crate::ops::{
    AddArgs, MatMulArgs, ScaleArgs, add_backward, lora_backward, matmul_backward, scale_backward,
    silu_mul_backward,
};
use crate::param::TrainableParams;
use crate::replay::replay_segment;
use crate::tape::{Tape, TapeEntry, TapeMetadata, TensorId};
use grim_tensor::{
    Tensor,
    error::{Error, Result},
};
use std::collections::HashMap;

/// Context state during backward pass traversal.
#[derive(Debug)]
pub struct BackwardContext<'a> {
    pub tape: &'a Tape,
    pub grads: HashMap<TensorId, Tensor>,
}

impl<'a> BackwardContext<'a> {
    pub fn new(tape: &'a Tape, loss_grad: Tensor, loss_tensor_id: TensorId) -> Self {
        let mut grads = HashMap::new();
        grads.insert(loss_tensor_id, loss_grad);
        Self { tape, grads }
    }

    /// Retrieve gradient for a tensor ID, or return error if not present.
    pub fn get_grad(&self, id: TensorId) -> Result<&Tensor> {
        self.grads
            .get(&id)
            .ok_or_else(|| Error::Backend(format!("missing gradient for tensor {:?}", id)))
    }
}

/// Look a tensor up in the checkpoint-replay overlay first, then in the tape.
fn get_any<'a>(
    tape: &'a Tape,
    overlay: &'a HashMap<TensorId, Tensor>,
    id: TensorId,
) -> Option<&'a Tensor> {
    overlay.get(&id).or_else(|| tape.get(id))
}

/// WI-X13: if any tensor this entry needs was freed by checkpointing, replay its whole segment once into `overlay`.
/// Cheap no-op while every activation is still resident (`checkpoint_segs <= 1`, or already replayed).
fn ensure_entry_resolved(
    tape: &Tape,
    entry: &TapeEntry,
    overlay: &mut HashMap<TensorId, Tensor>,
) -> Result<()> {
    let missing = entry
        .inputs
        .iter()
        .chain(std::iter::once(&entry.output))
        .any(|id| !overlay.contains_key(id) && tape.get(*id).is_none());
    if missing {
        replay_segment(tape, entry.segment_idx, overlay)?;
    }
    Ok(())
}

/// Drop a finished segment's replayed activations from the overlay to bound
/// peak memory. Live (retained) tensors stay untouched in the tape.
fn evict_segment_overlay(tape: &Tape, seg: usize, overlay: &mut HashMap<TensorId, Tensor>) {
    for e in tape.entries().iter().filter(|e| e.segment_idx == seg) {
        overlay.remove(&e.output);
    }
}

/// Execute reverse-mode autograd pass over `tape`, starting from `loss_grad` at `loss_tensor_id`.
/// Accumulates parameter gradients into `trainable_params`.
pub fn backward(
    tape: &Tape,
    loss_grad: Tensor,
    loss_tensor_id: TensorId,
    trainable_params: &mut TrainableParams,
) -> Result<HashMap<TensorId, Tensor>> {
    let mut ctx = BackwardContext::new(tape, loss_grad, loss_tensor_id);
    // Checkpoint-replay overlay (WI-X13): recomputed activations live here.
    let mut overlay: HashMap<TensorId, Tensor> = HashMap::new();
    let mut active_segment: Option<usize> = None;

    for entry in tape.iter_rev() {
        if !ctx.grads.contains_key(&entry.output) {
            continue;
        }

        // Leaving segment S downward: release its replayed outputs.
        if let Some(prev_seg) = active_segment {
            if prev_seg != entry.segment_idx {
                evict_segment_overlay(tape, prev_seg, &mut overlay);
            }
        }
        ensure_entry_resolved(tape, entry, &mut overlay)?;
        active_segment = Some(entry.segment_idx);

        let out_grad = ctx.get_grad(entry.output)?.clone();

        match &entry.metadata {
            TapeMetadata::LoRAApply { scale, a, b, .. } => {
                let _base = get_any(tape, &overlay, entry.inputs[0])
                    .ok_or_else(|| Error::Backend("missing base tensor".into()))?;
                let x = get_any(tape, &overlay, entry.inputs[1])
                    .ok_or_else(|| Error::Backend("missing x tensor".into()))?;
                let a_t = get_any(tape, &overlay, entry.inputs[2])
                    .ok_or_else(|| Error::Backend("missing a tensor".into()))?;
                let b_t = get_any(tape, &overlay, entry.inputs[3])
                    .ok_or_else(|| Error::Backend("missing b tensor".into()))?;

                // The forward's effective scale, used verbatim: recomputing
                // alpha/rank here disagreed with the forward for RsLoRA.
                let scale = *scale;
                let (g_base, g_x, g_a, g_b) = lora_backward(&out_grad, x, a_t, b_t, scale)?;

                // Accumulate gradients into trainable params
                if let Some(param_a) = trainable_params.get_mut(*a) {
                    param_a.accumulate_grad(&g_a)?;
                }
                if let Some(param_b) = trainable_params.get_mut(*b) {
                    param_b.accumulate_grad(&g_b)?;
                }

                // Propagate gradients to inputs
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], g_base)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[1], g_x)?;
            }
            TapeMetadata::DoRAApply { scale, a, b, m } => {
                let x = get_any(tape, &overlay, entry.inputs[0])
                    .ok_or_else(|| Error::Backend("missing dora x".into()))?;
                let a_t = get_any(tape, &overlay, entry.inputs[1])
                    .ok_or_else(|| Error::Backend("missing dora a".into()))?;
                let b_t = get_any(tape, &overlay, entry.inputs[2])
                    .ok_or_else(|| Error::Backend("missing dora b".into()))?;
                let m_t = get_any(tape, &overlay, entry.inputs[3])
                    .ok_or_else(|| Error::Backend("missing dora m".into()))?;
                let w_base = get_any(tape, &overlay, entry.inputs[4])
                    .ok_or_else(|| Error::Backend("missing dora w_base".into()))?;

                let (dx, _dw, da, db, dm) =
                    crate::ops::dora_backward(&out_grad, x, w_base, a_t, b_t, m_t, *scale)?;

                if let Some(param) = trainable_params.get_mut(*a) {
                    param.accumulate_grad(&da)?;
                }
                if let Some(param) = trainable_params.get_mut(*b) {
                    param.accumulate_grad(&db)?;
                }
                // Magnitude lives in the auxiliary namespace.
                if let Some(param) = trainable_params.aux.get_mut(*m) {
                    param.accumulate_grad(&dm)?;
                }
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], dx)?;
            }
            TapeMetadata::ScytheApply {
                scale,
                u,
                v,
                sigma,
            } => {
                let x = get_any(tape, &overlay, entry.inputs[0])
                    .ok_or_else(|| Error::Backend("missing scythe x".into()))?;
                let u_t = get_any(tape, &overlay, entry.inputs[1])
                    .ok_or_else(|| Error::Backend("missing scythe u".into()))?;
                let v_t = get_any(tape, &overlay, entry.inputs[2])
                    .ok_or_else(|| Error::Backend("missing scythe v".into()))?;
                let s_t = get_any(tape, &overlay, entry.inputs[3])
                    .ok_or_else(|| Error::Backend("missing scythe sigma".into()))?;
                let adapter = crate::soul_eater::SoulEaterAdapter {
                    u: u_t.clone(),
                    v: v_t.clone(),
                    sigma: s_t.clone(),
                    scale: *scale,
                    rank: s_t.shape().dims()[0],
                };
                let (g_x, g_u, g_v, g_sigma) = adapter.backward(&out_grad, x)?;
                if let Some(p) = trainable_params.aux.get_mut(*u) {
                    p.accumulate_grad(&grim_backend_cpu::cpu_tensor(
                        g_u,
                        u_t.shape().clone(),
                    ))?;
                }
                if let Some(p) = trainable_params.aux.get_mut(*v) {
                    p.accumulate_grad(&grim_backend_cpu::cpu_tensor(
                        g_v,
                        v_t.shape().clone(),
                    ))?;
                }
                if let Some(p) = trainable_params.aux.get_mut(*sigma) {
                    p.accumulate_grad(&grim_backend_cpu::cpu_tensor(
                        g_sigma,
                        s_t.shape().clone(),
                    ))?;
                }
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], g_x)?;
            }
            TapeMetadata::MatMul {
                transpose_a,
                transpose_b,
                ..
            } => {
                let a = get_any(tape, &overlay, entry.inputs[0])
                    .ok_or_else(|| Error::Backend("missing matmul input a".into()))?;
                let b = get_any(tape, &overlay, entry.inputs[1])
                    .ok_or_else(|| Error::Backend("missing matmul input b".into()))?;

                let args = MatMulArgs {
                    a: a.clone(),
                    b: b.clone(),
                    out_grad: out_grad.clone(),
                    transpose_a: *transpose_a,
                    transpose_b: *transpose_b,
                };
                let (g_a, g_b) = matmul_backward(&args)?;

                if let Some(pid) = entry.param_id {
                    if let Some(param) = trainable_params.get_mut(pid) {
                        // The parameter is the WEIGHT, recorded as input b
                        // (transpose_b): its gradient is g_b, not g_a.
                        param.accumulate_grad(&g_b)?;
                    }
                }

                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], g_a)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[1], g_b)?;
            }
            TapeMetadata::Add => {
                let lhs_shape = get_any(tape, &overlay, entry.inputs[0]).map(|t| t.shape().clone());
                let rhs_shape = get_any(tape, &overlay, entry.inputs[1]).map(|t| t.shape().clone());
                let args = AddArgs {
                    out_grad: out_grad.clone(),
                    lhs_shape,
                    rhs_shape,
                };
                let (gl, gr) = add_backward(&args)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], gl)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[1], gr)?;
            }
            TapeMetadata::Scale { factor } => {
                let args = ScaleArgs {
                    input_grad: out_grad.clone(),
                    factor: *factor,
                };
                let g = scale_backward(&args)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], g)?;
            }
            TapeMetadata::SiluMul => {
                let gate = get_any(tape, &overlay, entry.inputs[0])
                    .ok_or_else(|| Error::Backend("missing silu_mul gate".into()))?;
                let up = get_any(tape, &overlay, entry.inputs[1])
                    .ok_or_else(|| Error::Backend("missing silu_mul up".into()))?;
                let (d_gate, d_up) = silu_mul_backward(gate, up, &out_grad)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], d_gate)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[1], d_up)?;
            }
            TapeMetadata::RmsNorm { eps, weight_param } => {
                let x = get_any(tape, &overlay, entry.inputs[0])
                    .ok_or_else(|| Error::Backend("missing rmsnorm input x".into()))?;
                let weight = get_any(tape, &overlay, entry.inputs[1])
                    .ok_or_else(|| Error::Backend("missing rmsnorm input weight".into()))?;

                let (dx, dw) = crate::ops::rmsnorm_backward(x, weight, &out_grad, *eps)?;

                if let Some(pid) = weight_param {
                    if let Some(param) = trainable_params.get_mut(*pid) {
                        param.accumulate_grad(&dw)?;
                    }
                }

                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], dx)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[1], dw)?;
            }
            TapeMetadata::Rope => {
                let cos = get_any(tape, &overlay, entry.inputs[1])
                    .ok_or_else(|| Error::Backend("missing rope cos".into()))?;
                let sin = get_any(tape, &overlay, entry.inputs[2])
                    .ok_or_else(|| Error::Backend("missing rope sin".into()))?;

                let dx = crate::ops::rope_backward(&out_grad, cos, sin)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], dx)?;
            }
            TapeMetadata::Softmax => {
                let s = get_any(tape, &overlay, entry.output)
                    .ok_or_else(|| Error::Backend("missing softmax output".into()))?;
                let dx = crate::ops::softmax_backward(&out_grad, s)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], dx)?;
            }
            TapeMetadata::Embedding {
                token_ids,
                vocab_size,
                hidden_dim,
                weight_param,
            } => {
                let dw =
                    crate::ops::embedding_backward(&out_grad, token_ids, *vocab_size, *hidden_dim)?;

                if let Some(pid) = weight_param {
                    if let Some(param) = trainable_params.get_mut(*pid) {
                        param.accumulate_grad(&dw)?;
                    }
                }

                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], dw)?;
            }
            TapeMetadata::SelectiveScan {
                batch_index,
                d_inner,
                d_state,
            } => {
                let x = get_any(tape, &overlay, entry.inputs[0])
                    .ok_or_else(|| Error::Backend("missing selective_scan x".into()))?;
                let a_log = get_any(tape, &overlay, entry.inputs[1])
                    .ok_or_else(|| Error::Backend("missing selective_scan a_log".into()))?;
                let b = get_any(tape, &overlay, entry.inputs[2])
                    .ok_or_else(|| Error::Backend("missing selective_scan b".into()))?;
                let d = get_any(tape, &overlay, entry.inputs[3])
                    .ok_or_else(|| Error::Backend("missing selective_scan d".into()))?;

                let (dx, _dh) = crate::ops::selective_scan_backward(
                    &out_grad,
                    a_log,
                    b,
                    d,
                    x,
                    *batch_index,
                    *d_inner,
                    *d_state,
                )?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], dx)?;
            }
        }
    }

    Ok(ctx.grads)
}

/// Execute reverse-mode autograd pass over `tape`, directly fusing backward gradient calculation with optimizer parameter update stepping (LOMO style).
/// This eliminates the need to retain parameter gradient tensors in memory across the entire backward.
pub fn backward_step(
    tape: &Tape,
    loss_grad: Tensor,
    loss_tensor_id: TensorId,
    trainable_params: &mut TrainableParams,
    optimizer: &mut crate::adamw::Optimizer,
) -> Result<HashMap<TensorId, Tensor>> {
    let mut ctx = BackwardContext::new(tape, loss_grad, loss_tensor_id);
    // Checkpoint-replay overlay (WI-X13): recomputed activations live here.
    let mut overlay: HashMap<TensorId, Tensor> = HashMap::new();
    let mut active_segment: Option<usize> = None;
    // Audit fix (grim-models-adjacent pass): a parameter contributing through MULTIPLE tape entries gets an optimizer step PER ENTRY here - partial gradient stepped, zeroed, next partial stepped again.
    // That silently mis-trains tied/shared params (Adam moments update once per fragment, not once per summed.
    let mut stepped_params: std::collections::HashSet<crate::param::ParamId> =
        std::collections::HashSet::new();

    for entry in tape.iter_rev() {
        if !ctx.grads.contains_key(&entry.output) {
            continue;
        }

        // Leaving segment S downward: release its replayed outputs.
        if active_segment.is_some_and(|s| s != entry.segment_idx) {
            evict_segment_overlay(tape, active_segment.unwrap(), &mut overlay);
        }
        ensure_entry_resolved(tape, entry, &mut overlay)?;
        active_segment = Some(entry.segment_idx);

        let out_grad = ctx.get_grad(entry.output)?.clone();

        match &entry.metadata {
            TapeMetadata::LoRAApply { scale, a, b, .. } => {
                let _base = get_any(tape, &overlay, entry.inputs[0])
                    .ok_or_else(|| Error::Backend("missing base tensor".into()))?;
                let x = get_any(tape, &overlay, entry.inputs[1])
                    .ok_or_else(|| Error::Backend("missing x tensor".into()))?;
                let a_t = get_any(tape, &overlay, entry.inputs[2])
                    .ok_or_else(|| Error::Backend("missing a tensor".into()))?;
                let b_t = get_any(tape, &overlay, entry.inputs[3])
                    .ok_or_else(|| Error::Backend("missing b tensor".into()))?;

                // The forward's effective scale, used verbatim: recomputing
                // alpha/rank here disagreed with the forward for RsLoRA.
                let scale = *scale;
                let (g_base, g_x, g_a, g_b) = lora_backward(&out_grad, x, a_t, b_t, scale)?;

                // Fused LOMO step: immediately step parameter and release gradient buffer
                if let Some(param_a) = trainable_params.get_mut(*a) {
                    if !stepped_params.insert(*a) {
                        return Err(Error::Backend(format!(
                            "backward_step: parameter {a:?} contributes through multiple tape \
                             entries; the fused path would step it once per fragment. Sum the \
                             gradients on the plain `backward` path instead."
                        )));
                    }
                    param_a.accumulate_grad(&g_a)?;
                    optimizer.step_param(*a, param_a)?;
                    param_a.zero_grad()?;
                }
                if let Some(param_b) = trainable_params.get_mut(*b) {
                    if !stepped_params.insert(*b) {
                        return Err(Error::Backend(format!(
                            "backward_step: parameter {b:?} contributes through multiple tape \
                             entries; the fused path would step it once per fragment. Sum the \
                             gradients on the plain `backward` path instead."
                        )));
                    }
                    param_b.accumulate_grad(&g_b)?;
                    optimizer.step_param(*b, param_b)?;
                    param_b.zero_grad()?;
                }

                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], g_base)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[1], g_x)?;
            }
            TapeMetadata::DoRAApply { scale, a, b, m } => {
                let x = get_any(tape, &overlay, entry.inputs[0])
                    .ok_or_else(|| Error::Backend("missing dora x".into()))?;
                let a_t = get_any(tape, &overlay, entry.inputs[1])
                    .ok_or_else(|| Error::Backend("missing dora a".into()))?;
                let b_t = get_any(tape, &overlay, entry.inputs[2])
                    .ok_or_else(|| Error::Backend("missing dora b".into()))?;
                let m_t = get_any(tape, &overlay, entry.inputs[3])
                    .ok_or_else(|| Error::Backend("missing dora m".into()))?;
                let w_base = get_any(tape, &overlay, entry.inputs[4])
                    .ok_or_else(|| Error::Backend("missing dora w_base".into()))?;

                let (dx, _dw, da, db, dm) =
                    crate::ops::dora_backward(&out_grad, x, w_base, a_t, b_t, m_t, *scale)?;

                for (pid, grad) in [(*a, &da), (*b, &db)] {
                    if let Some(param) = trainable_params.get_mut(pid) {
                        if !stepped_params.insert(pid) {
                            return Err(Error::Backend(format!(
                                "backward_step: parameter {pid:?} contributes through multiple tape entries"
                            )));
                        }
                        param.accumulate_grad(grad)?;
                        optimizer.step_param(pid, param)?;
                        param.zero_grad()?;
                    }
                }
                // The magnitude is stepped by Optimizer::step_aux after this pass.
                if let Some(param) = trainable_params.aux.get_mut(*m) {
                    param.accumulate_grad(&dm)?;
                }
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], dx)?;
            }
            TapeMetadata::ScytheApply {
                scale,
                u,
                v,
                sigma,
            } => {
                let x = get_any(tape, &overlay, entry.inputs[0])
                    .ok_or_else(|| Error::Backend("missing scythe x".into()))?;
                let u_t = get_any(tape, &overlay, entry.inputs[1])
                    .ok_or_else(|| Error::Backend("missing scythe u".into()))?;
                let v_t = get_any(tape, &overlay, entry.inputs[2])
                    .ok_or_else(|| Error::Backend("missing scythe v".into()))?;
                let s_t = get_any(tape, &overlay, entry.inputs[3])
                    .ok_or_else(|| Error::Backend("missing scythe sigma".into()))?;
                let adapter = crate::soul_eater::SoulEaterAdapter {
                    u: u_t.clone(),
                    v: v_t.clone(),
                    sigma: s_t.clone(),
                    scale: *scale,
                    rank: s_t.shape().dims()[0],
                };
                let (g_x, g_u, g_v, g_sigma) = adapter.backward(&out_grad, x)?;
                // U/V/Sigma are auxiliary parameters; the optimizer steps them.
                if let Some(p) = trainable_params.aux.get_mut(*u) {
                    p.accumulate_grad(&grim_backend_cpu::cpu_tensor(
                        g_u,
                        u_t.shape().clone(),
                    ))?;
                }
                if let Some(p) = trainable_params.aux.get_mut(*v) {
                    p.accumulate_grad(&grim_backend_cpu::cpu_tensor(
                        g_v,
                        v_t.shape().clone(),
                    ))?;
                }
                if let Some(p) = trainable_params.aux.get_mut(*sigma) {
                    p.accumulate_grad(&grim_backend_cpu::cpu_tensor(
                        g_sigma,
                        s_t.shape().clone(),
                    ))?;
                }
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], g_x)?;
            }
            TapeMetadata::MatMul {
                transpose_a,
                transpose_b,
                ..
            } => {
                let a = get_any(tape, &overlay, entry.inputs[0])
                    .ok_or_else(|| Error::Backend("missing matmul input a".into()))?;
                let b = get_any(tape, &overlay, entry.inputs[1])
                    .ok_or_else(|| Error::Backend("missing matmul input b".into()))?;

                let args = MatMulArgs {
                    a: a.clone(),
                    b: b.clone(),
                    out_grad: out_grad.clone(),
                    transpose_a: *transpose_a,
                    transpose_b: *transpose_b,
                };
                let (g_a, g_b) = matmul_backward(&args)?;

                if let Some(pid) = entry.param_id {
                    if let Some(param) = trainable_params.get_mut(pid) {
                        if !stepped_params.insert(pid) {
                            return Err(Error::Backend(format!(
                                "backward_step: parameter {pid:?} contributes through multiple tape \
                                 entries; the fused path would step it once per fragment. Sum the \
                                 gradients on the plain `backward` path instead."
                            )));
                        }
                        param.accumulate_grad(&g_a)?;
                        optimizer.step_param(pid, param)?;
                        param.zero_grad()?;
                    }
                }

                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], g_a)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[1], g_b)?;
            }
            TapeMetadata::Add => {
                let lhs_shape = get_any(tape, &overlay, entry.inputs[0]).map(|t| t.shape().clone());
                let rhs_shape = get_any(tape, &overlay, entry.inputs[1]).map(|t| t.shape().clone());
                let args = AddArgs {
                    out_grad: out_grad.clone(),
                    lhs_shape,
                    rhs_shape,
                };
                let (gl, gr) = add_backward(&args)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], gl)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[1], gr)?;
            }
            TapeMetadata::Scale { factor } => {
                let args = ScaleArgs {
                    input_grad: out_grad.clone(),
                    factor: *factor,
                };
                let g = scale_backward(&args)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], g)?;
            }
            TapeMetadata::SiluMul => {
                let gate = get_any(tape, &overlay, entry.inputs[0])
                    .ok_or_else(|| Error::Backend("missing silu_mul gate".into()))?;
                let up = get_any(tape, &overlay, entry.inputs[1])
                    .ok_or_else(|| Error::Backend("missing silu_mul up".into()))?;
                let (d_gate, d_up) = silu_mul_backward(gate, up, &out_grad)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], d_gate)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[1], d_up)?;
            }
            TapeMetadata::RmsNorm { eps, weight_param } => {
                let x = get_any(tape, &overlay, entry.inputs[0])
                    .ok_or_else(|| Error::Backend("missing rmsnorm input x".into()))?;
                let weight = get_any(tape, &overlay, entry.inputs[1])
                    .ok_or_else(|| Error::Backend("missing rmsnorm input weight".into()))?;

                let (dx, dw) = crate::ops::rmsnorm_backward(x, weight, &out_grad, *eps)?;

                if let Some(pid) = weight_param {
                    if let Some(param) = trainable_params.get_mut(*pid) {
                        if !stepped_params.insert(*pid) {
                            return Err(Error::Backend(format!(
                                "backward_step: parameter {pid:?} contributes through multiple tape \
                                 entries; the fused path would step it once per fragment. Sum the \
                                 gradients on the plain `backward` path instead."
                            )));
                        }
                        param.accumulate_grad(&dw)?;
                        optimizer.step_param(*pid, param)?;
                        param.zero_grad()?;
                    }
                }

                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], dx)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[1], dw)?;
            }
            TapeMetadata::Rope => {
                let cos = get_any(tape, &overlay, entry.inputs[1])
                    .ok_or_else(|| Error::Backend("missing rope cos".into()))?;
                let sin = get_any(tape, &overlay, entry.inputs[2])
                    .ok_or_else(|| Error::Backend("missing rope sin".into()))?;

                let dx = crate::ops::rope_backward(&out_grad, cos, sin)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], dx)?;
            }
            TapeMetadata::Softmax => {
                let s = get_any(tape, &overlay, entry.output)
                    .ok_or_else(|| Error::Backend("missing softmax output".into()))?;
                let dx = crate::ops::softmax_backward(&out_grad, s)?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], dx)?;
            }
            TapeMetadata::Embedding {
                token_ids,
                vocab_size,
                hidden_dim,
                weight_param,
            } => {
                let dw =
                    crate::ops::embedding_backward(&out_grad, token_ids, *vocab_size, *hidden_dim)?;

                if let Some(pid) = weight_param {
                    if let Some(param) = trainable_params.get_mut(*pid) {
                        if !stepped_params.insert(*pid) {
                            return Err(Error::Backend(format!(
                                "backward_step: parameter {pid:?} contributes through multiple tape \
                                 entries; the fused path would step it once per fragment. Sum the \
                                 gradients on the plain `backward` path instead."
                            )));
                        }
                        param.accumulate_grad(&dw)?;
                        optimizer.step_param(*pid, param)?;
                        param.zero_grad()?;
                    }
                }

                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], dw)?;
            }
            TapeMetadata::SelectiveScan {
                batch_index,
                d_inner,
                d_state,
            } => {
                let x = get_any(tape, &overlay, entry.inputs[0])
                    .ok_or_else(|| Error::Backend("missing selective_scan x".into()))?;
                let a_log = get_any(tape, &overlay, entry.inputs[1])
                    .ok_or_else(|| Error::Backend("missing selective_scan a_log".into()))?;
                let b = get_any(tape, &overlay, entry.inputs[2])
                    .ok_or_else(|| Error::Backend("missing selective_scan b".into()))?;
                let d = get_any(tape, &overlay, entry.inputs[3])
                    .ok_or_else(|| Error::Backend("missing selective_scan d".into()))?;

                let (dx, _dh) = crate::ops::selective_scan_backward(
                    &out_grad,
                    a_log,
                    b,
                    d,
                    x,
                    *batch_index,
                    *d_inner,
                    *d_state,
                )?;
                accumulate_tensor_grad(&mut ctx.grads, entry.inputs[0], dx)?;
            }
        }
    }

    Ok(ctx.grads)
}

fn accumulate_tensor_grad(
    grads: &mut HashMap<TensorId, Tensor>,
    id: TensorId,
    g: Tensor,
) -> Result<()> {
    if let Some(existing) = grads.get_mut(&id) {
        let dev = crate::pick_device_for_tensor(existing);
        let g_storage = if g.device() == existing.device() {
            g.storage().clone()
        } else {
            std::sync::Arc::from(dev.from_cpu(
                &g.to_vec_f32()?,
                existing.shape(),
                grim_tensor::DType::F32,
            )?)
        };
        let (sum_storage, handle) = grim_tensor::CoreTensorOps::add(
            &*dev,
            existing.storage().as_ref(),
            g_storage.as_ref(),
            existing.shape(),
        )?;
        handle.synchronize()?;
        *existing = Tensor::new(
            std::sync::Arc::from(sum_storage),
            existing.shape().clone(),
            grim_tensor::DType::F32,
            existing.provenance().clone(),
            existing.device().clone(),
        );
    } else {
        grads.insert(id, g);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::injection::LoRAInjectionPoint;
    use crate::param::ParamId;
    use grim_backend_cpu::cpu_tensor;
    use grim_tensor::Shape;

    #[test]
    fn backward_accumulates_lora_gradients() {
        let mut tape = Tape::new();
        let mut params = TrainableParams::new();

        let base = tape.register(cpu_tensor(vec![1.0, 2.0], Shape::new(vec![1, 2])));
        let x = tape.register(cpu_tensor(vec![1.0, 1.0], Shape::new(vec![1, 2])));

        let pid_a = ParamId::a(0, 1, LoRAInjectionPoint::QProj);
        let pid_b = ParamId::b(0, 1, LoRAInjectionPoint::QProj);

        let a_data = cpu_tensor(vec![0.5, 0.5], Shape::new(vec![1, 2]));
        let b_data = cpu_tensor(vec![1.0, 1.0], Shape::new(vec![2, 1]));

        let a_id = tape.register_param(pid_a, a_data.clone());
        let b_id = tape.register_param(pid_b, b_data.clone());

        params.insert(crate::param::TrainableParam::new(pid_a, a_data).unwrap());
        params.insert(crate::param::TrainableParam::new(pid_b, b_data).unwrap());

        let out = tape.record_lora_apply(
            base,
            x,
            a_id,
            b_id,
            cpu_tensor(vec![2.0, 3.0], Shape::new(vec![1, 2])),
            1.0,
            1,
            pid_a,
            pid_b,
        );

        let loss_grad = cpu_tensor(vec![1.0, 1.0], Shape::new(vec![1, 2]));
        let grads = backward(&tape, loss_grad, out, &mut params).unwrap();

        assert!(grads.contains_key(&base));
        assert!(grads.contains_key(&x));
        assert!(
            !params
                .get(pid_a)
                .unwrap()
                .grad()
                .to_vec_f32()
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn backward_step_accumulates_and_steps_optimizer() {
        let mut tape = Tape::new();
        let mut params = TrainableParams::new();

        let base = tape.register(cpu_tensor(vec![1.0, 2.0], Shape::new(vec![1, 2])));
        let x = tape.register(cpu_tensor(vec![1.0, 1.0], Shape::new(vec![1, 2])));

        let pid_a = ParamId::a(0, 1, LoRAInjectionPoint::QProj);
        let pid_b = ParamId::b(0, 1, LoRAInjectionPoint::QProj);

        let a_data = cpu_tensor(vec![0.5, 0.5], Shape::new(vec![1, 2]));
        let b_data = cpu_tensor(vec![1.0, 1.0], Shape::new(vec![2, 1]));

        let a_id = tape.register_param(pid_a, a_data.clone());
        let b_id = tape.register_param(pid_b, b_data.clone());

        params.insert(crate::param::TrainableParam::new(pid_a, a_data).unwrap());
        params.insert(crate::param::TrainableParam::new(pid_b, b_data).unwrap());

        let out = tape.record_lora_apply(
            base,
            x,
            a_id,
            b_id,
            cpu_tensor(vec![2.0, 3.0], Shape::new(vec![1, 2])),
            1.0,
            1,
            pid_a,
            pid_b,
        );

        let loss_grad = cpu_tensor(vec![1.0, 1.0], Shape::new(vec![1, 2]));
        let mut optimizer =
            crate::adamw::Optimizer::new(crate::adamw::OptimizerKind::AdamW, 1e-3).unwrap();
        let initial_a = params.get(pid_a).unwrap().data.to_vec_f32().unwrap();

        let grads = backward_step(&tape, loss_grad, out, &mut params, &mut optimizer).unwrap();

        assert!(grads.contains_key(&base));
        let stepped_a = params.get(pid_a).unwrap().data.to_vec_f32().unwrap();
        assert_ne!(initial_a, stepped_a);
    }

    /// Audit gate: a parameter contributing through MULTIPLE tape entries must make
    /// `backward_step` fail loudly - stepping each fragment separately mis-trains tied/shared params.
    #[test]
    fn backward_step_refuses_multi_entry_param() {
        let mut tape = Tape::new();
        let mut params = TrainableParams::new();

        let x = tape.register(cpu_tensor(vec![1.0, 1.0], Shape::new(vec![1, 2])));
        let pid_a = ParamId::a(0, 1, LoRAInjectionPoint::QProj);
        let pid_b = ParamId::b(0, 1, LoRAInjectionPoint::QProj);
        // SAME A matrix used by two CHAINED LoRA applications (weight tying): out1 = f(x; A, B1), out2 = f(out1;
        // A, B2), loss = out2 - so A contributes through two entries that BOTH lie on the loss path.
        let a_data = cpu_tensor(vec![0.5, 0.5], Shape::new(vec![1, 2]));
        let b1_data = cpu_tensor(vec![1.0, 1.0], Shape::new(vec![2, 1]));
        let b2_data = cpu_tensor(vec![2.0, 2.0], Shape::new(vec![2, 1]));

        let a_id = tape.register_param(pid_a, a_data.clone());
        let b1_id = tape.register_param(pid_b, b1_data.clone());
        let base1 = tape.register(cpu_tensor(vec![0.0, 0.0], Shape::new(vec![1, 2])));
        let out1 = tape.record_lora_apply(
            base1,
            x,
            a_id,
            b1_id,
            cpu_tensor(vec![1.0, 1.0], Shape::new(vec![1, 2])),
            1.0,
            1,
            pid_a,
            pid_b,
        );

        let b2_pid = ParamId::b(0, 2, LoRAInjectionPoint::VProj);
        let b2_id = tape.register_param(b2_pid, b2_data.clone());
        let base2 = tape.register(cpu_tensor(vec![0.0, 0.0], Shape::new(vec![1, 2])));
        let out2 = tape.record_lora_apply(
            base2,
            out1,
            a_id,
            b2_id,
            cpu_tensor(vec![2.0, 2.0], Shape::new(vec![1, 2])),
            1.0,
            1,
            pid_a,
            b2_pid,
        );

        params.insert(crate::param::TrainableParam::new(pid_a, a_data.clone()).unwrap());
        params.insert(crate::param::TrainableParam::new(pid_b, b1_data).unwrap());
        params.insert(crate::param::TrainableParam::new(b2_pid, b2_data).unwrap());

        let loss_grad = cpu_tensor(vec![1.0, 1.0], Shape::new(vec![1, 2]));
        let mut optimizer =
            crate::adamw::Optimizer::new(crate::adamw::OptimizerKind::AdamW, 1e-3).unwrap();
        let res =
            crate::backward::backward_step(&tape, loss_grad, out2, &mut params, &mut optimizer);
        let err = match res {
            Err(e) => e,
            Ok(_) => panic!("backward_step must refuse a multi-entry parameter"),
        };
        assert!(
            err.to_string().contains("multiple tape entries"),
            "error should explain the refusal: {err}"
        );
    }

    /// S1.3 gate: the tape carries the forward's effective scale, so backward
    /// cannot disagree with it (the old code recomputed alpha/rank).
    #[test]
    fn lora_backward_uses_the_forward_scale_verbatim() {
        let mut tape = Tape::new();
        let mut params = TrainableParams::new();

        let base = tape.register(cpu_tensor(vec![0.0], Shape::new(vec![1, 1])));
        let x = tape.register(cpu_tensor(vec![1.0, -0.5], Shape::new(vec![1, 2])));

        let pid_a = ParamId::a(0, 1, LoRAInjectionPoint::QProj);
        let pid_b = ParamId::b(0, 1, LoRAInjectionPoint::QProj);
        let a_data = cpu_tensor(vec![0.3, -0.7], Shape::new(vec![1, 2]));
        let b_data = cpu_tensor(vec![0.5], Shape::new(vec![1, 1]));
        let a_id = tape.register_param(pid_a, a_data.clone());
        let b_id = tape.register_param(pid_b, b_data.clone());
        params.insert(crate::param::TrainableParam::new(pid_a, a_data).unwrap());
        params.insert(crate::param::TrainableParam::new(pid_b, b_data).unwrap());

        // RsLoRA effective scale for alpha=2, rank=4 is 1.0 (standard LoRA: 0.5).
        // Record 1.0 and require backward to use exactly that.
        let out = tape.record_lora_apply(
            base,
            x,
            a_id,
            b_id,
            cpu_tensor(vec![0.325], Shape::new(vec![1, 1])),
            1.0,
            4,
            pid_a,
            pid_b,
        );

        let loss_grad = cpu_tensor(vec![1.0], Shape::new(vec![1, 1]));
        backward(&tape, loss_grad, out, &mut params).unwrap();

        let g_b = params.get(pid_b).unwrap().grad().to_vec_f32().unwrap();
        let g_a = params.get(pid_a).unwrap().grad().to_vec_f32().unwrap();
        // dB = scale * (A x) = 1.0 * 0.65; dA = scale * B^T * out_grad * x^T
        assert!((g_b[0] - 0.65).abs() < 1e-5, "g_b {} != 0.65", g_b[0]);
        assert!((g_a[0] - 0.5).abs() < 1e-5, "g_a[0] {}", g_a[0]);
        assert!((g_a[1] + 0.25).abs() < 1e-5, "g_a[1] {}", g_a[1]);
    }

    /// DoRA gate: tape-computed gradients for A, B and the magnitude match
    /// finite differences of the same forward.
    #[test]
    fn dora_backward_matches_finite_differences() {
        use crate::param::{AuxKind, AuxParamId, TrainableAuxParam};

        // out=2, in=2, rank=1, batch=1.
        let x = cpu_tensor(vec![1.0, -0.5], Shape::new(vec![1, 2]));
        let w = cpu_tensor(vec![0.2, 0.1, -0.3, 0.4], Shape::new(vec![2, 2]));
        let a0 = vec![0.3f32, -0.7];
        let b0 = vec![0.5f32, -0.2];
        let m0 = vec![1.1f32, 0.9];
        let scale = 0.7f32;

        let forward = |a: &[f32], b: &[f32], m: &[f32]| -> f32 {
            let a_t = cpu_tensor(a.to_vec(), Shape::new(vec![1, 2]));
            let b_t = cpu_tensor(b.to_vec(), Shape::new(vec![2, 1]));
            let m_t = cpu_tensor(m.to_vec(), Shape::new(vec![2]));
            crate::ops::dora_forward(&x, &w, &a_t, &b_t, &m_t, scale)
                .unwrap()
                .to_vec_f32()
                .unwrap()
                .iter()
                .sum()
        };

        let mut tape = Tape::new();
        let mut params = TrainableParams::new();
        let pid_a = ParamId::a(0, 1, LoRAInjectionPoint::QProj);
        let pid_b = ParamId::b(0, 1, LoRAInjectionPoint::QProj);
        let aux_id = AuxParamId::new(0, LoRAInjectionPoint::QProj, AuxKind::Magnitude);

        let a_t = cpu_tensor(a0.clone(), Shape::new(vec![1, 2]));
        let b_t = cpu_tensor(b0.clone(), Shape::new(vec![2, 1]));
        let m_t = cpu_tensor(m0.clone(), Shape::new(vec![2]));
        let x_id = tape.register(x.clone());
        let w_id = tape.register(w.clone());
        let a_id = tape.register_param(pid_a, a_t.clone());
        let b_id = tape.register_param(pid_b, b_t.clone());
        let m_id = tape.register(m_t.clone());
        params.insert(crate::param::TrainableParam::new(pid_a, a_t).unwrap());
        params.insert(crate::param::TrainableParam::new(pid_b, b_t).unwrap());
        params
            .aux
            .insert(TrainableAuxParam::new(aux_id, m_t).unwrap());

        let out_tensor = crate::ops::dora_forward(
            &x,
            &w,
            &cpu_tensor(a0.clone(), Shape::new(vec![1, 2])),
            &cpu_tensor(b0.clone(), Shape::new(vec![2, 1])),
            &cpu_tensor(m0.clone(), Shape::new(vec![2])),
            scale,
        )
        .unwrap();
        let out = tape.record_dora_apply(
            x_id, a_id, b_id, m_id, w_id, out_tensor, scale, pid_a, pid_b, aux_id,
        );

        let out_grad = cpu_tensor(vec![1.0, 1.0], Shape::new(vec![2]));
        backward(&tape, out_grad, out, &mut params).unwrap();

        let eps = 1e-3f32;
        let check = |base: &[f32], analytic: &[f32], f: &dyn Fn(&[f32]) -> f32| {
            for i in 0..base.len() {
                let mut plus = base.to_vec();
                plus[i] += eps;
                let mut minus = base.to_vec();
                minus[i] -= eps;
                let numeric = (f(&plus) - f(&minus)) / (2.0 * eps);
                assert!(
                    (numeric - analytic[i]).abs() < 2e-2,
                    "idx {i}: numeric {numeric} vs analytic {}",
                    analytic[i]
                );
            }
        };

        let ga = params.get(pid_a).unwrap().grad().to_vec_f32().unwrap();
        check(&a0, &ga, &|v| forward(v, &b0, &m0));
        let gb = params.get(pid_b).unwrap().grad().to_vec_f32().unwrap();
        check(&b0, &gb, &|v| forward(&a0, v, &m0));
        let gm = params.aux.get(aux_id).unwrap().grad.to_vec_f32().unwrap();
        check(&m0, &gm, &|v| forward(&a0, &b0, v));
    }

    /// Scythe1 gate: tape plumbing for the U/V/Sigma adapter matches the
    /// adapter's own (parity-tested) backward, and all three aux grads land.
    #[test]
    fn scythe_apply_backward_matches_adapter() {
        use crate::param::{AuxKind, AuxParamId, TrainableAuxParam};
        use crate::soul_eater::SoulEaterAdapter;

        let (d_out, d_in, r) = (2usize, 3usize, 2usize);
        let adapter = SoulEaterAdapter::new(d_out, d_in, r, 2.0).unwrap();
        let x = cpu_tensor(vec![1.0, -0.5, 0.25], Shape::new(vec![1, d_in]));
        let out_grad = cpu_tensor(vec![0.5, -1.0], Shape::new(vec![1, d_out]));
        let out = adapter.forward(&x).unwrap();

        let mut tape = Tape::new();
        let mut params = TrainableParams::new();
        let u_id = AuxParamId::new(0, LoRAInjectionPoint::QProj, AuxKind::U);
        let v_id = AuxParamId::new(0, LoRAInjectionPoint::QProj, AuxKind::V);
        let s_id = AuxParamId::new(0, LoRAInjectionPoint::QProj, AuxKind::Sigma);
        let x_tid = tape.register(x.clone());
        let u_tid = tape.register(adapter.u.clone());
        let v_tid = tape.register(adapter.v.clone());
        let s_tid = tape.register(adapter.sigma.clone());
        params
            .aux
            .insert(TrainableAuxParam::new(u_id, adapter.u.clone()).unwrap());
        params
            .aux
            .insert(TrainableAuxParam::new(v_id, adapter.v.clone()).unwrap());
        params
            .aux
            .insert(TrainableAuxParam::new(s_id, adapter.sigma.clone()).unwrap());

        let out_id = tape.record_scythe_apply(
            x_tid,
            u_tid,
            v_tid,
            s_tid,
            out,
            adapter.scale,
            u_id,
            v_id,
            s_id,
        );
        let grads = backward(&tape, out_grad.clone(), out_id, &mut params).unwrap();

        let (g_x, g_u, g_v, g_s) = adapter.backward(&out_grad, &x).unwrap();
        assert_eq!(params.aux.get(u_id).unwrap().grad.to_vec_f32().unwrap(), g_u);
        assert_eq!(params.aux.get(v_id).unwrap().grad.to_vec_f32().unwrap(), g_v);
        assert_eq!(
            params.aux.get(s_id).unwrap().grad.to_vec_f32().unwrap(),
            g_s
        );
        assert_eq!(
            grads.get(&x_tid).unwrap().to_vec_f32().unwrap(),
            g_x.to_vec_f32().unwrap()
        );
    }
}
