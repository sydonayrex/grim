//! Autograd tape (WI-T1 item 2). Records only the ops touching adapter parameters
//! during forward - matmul, elementwise add, scale, and the fused LoRA application.

use crate::param::ParamId;
use grim_tensor::Tensor;
use grim_tensor::error::Result;
use std::collections::{HashMap, HashSet};

/// Identifier for a tensor in the tape's registry.
/// Id-only (no reference) because the tape owns the tensor data and the graph rewrites itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorId(pub u32);

/// What kind of op a tape entry represents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapeKind {
    /// `output = input @ weight^T`. Arity is 2.
    MatMul,
    /// `output = lhs + rhs`. Arity is 2.
    Add,
    /// `output = input * scale`. Arity is 1.
    Scale,
    /// Fused LoRA: `output = base + scale * (x @ A^T) @ B^T`. Arity is 4.
    LoRAApply,
    /// SwiGLU activation: `output = silu(gate) * up`. Arity is 2.
    SiluMul,
    /// RMSNorm: `output = (x / rms) * weight`. Arity is 2.
    RmsNorm,
    /// RoPE: `output = rope(x, cos, sin)`. Arity is 3.
    Rope,
    /// Softmax: `output = softmax(x)`. Arity is 1.
    Softmax,
    /// Token embedding lookup: `output = embedding(ids, weight)`. Arity is 1.
    Embedding,
    /// Mamba selective scan: `output = selective_scan(x, a_log, b, c, d, state)`. Arity is 5.
    SelectiveScan,
}

/// A single recorded operation on the tape.
/// Holds the data needed to replay its backward pass *without* needing the input tensors to.
#[derive(Debug, Clone)]
pub struct TapeEntry {
    pub kind: TapeKind,
    /// Input tensor ids in declaration order.
    pub inputs: Vec<TensorId>,
    /// Output tensor id.
    pub output: TensorId,
    /// If this op touches a trainable parameter, its id (for
    /// `trainable_params.accumulate_grad`).
    pub param_id: Option<ParamId>,
    /// Operation-specific context.
    pub metadata: TapeMetadata,
    /// Checkpoint segment index (0 = default).
    pub segment_idx: usize,
    /// Whether this entry serves as a segment checkpoint boundary.
    pub is_checkpoint: bool,
}

/// Operation-specific context. Mirrors the existing forward op semantics so
/// backward can compute the right gradient.
#[derive(Debug, Clone)]
pub enum TapeMetadata {
    /// MatMul with optional transposes (the LoRA path uses transposed operands).
    MatMul {
        transpose_a: bool,
        transpose_b: bool,
        m: usize,
        k: usize,
        n: usize,
    },
    /// Add — gradient just routes through.
    Add,
    /// Scale with `alpha / rank` factor.
    Scale { factor: f32 },
    /// LoRA fused op — both A and B are trainable.
    LoRAApply {
        /// The EFFECTIVE scale applied by the forward (`cfg.scale()`), used
        /// verbatim by backward so the two cannot disagree (RsLoRA etc.).
        scale: f32,
        rank: usize,
        a: ParamId,
        b: ParamId,
    },
    /// DoRA fused op: `y = m * normalize(W0 + scale * B A) @ x^T`.
    DoRAApply {
        scale: f32,
        a: ParamId,
        b: ParamId,
        m: crate::param::AuxParamId,
    },
    /// Scythe1 fused op: `y = scale * ((x V) * Sigma) U^T`.
    ScytheApply {
        scale: f32,
        u: crate::param::AuxParamId,
        v: crate::param::AuxParamId,
        sigma: crate::param::AuxParamId,
    },
    /// SwiGLU activation: `output = silu(gate) * up`.
    SiluMul,
    /// RMSNorm with epsilon and optional parameter id.
    RmsNorm {
        eps: f32,
        weight_param: Option<ParamId>,
    },
    /// RoPE rotation.
    Rope,
    /// Softmax.
    Softmax,
    /// Embedding with token ids and parameter id.
    Embedding {
        token_ids: Vec<u32>,
        vocab_size: usize,
        hidden_dim: usize,
        weight_param: Option<ParamId>,
    },
    /// Mamba selective scan single-step.
    SelectiveScan {
        batch_index: i32,
        d_inner: i32,
        d_state: i32,
    },
}

#[derive(Debug, Default)]
pub struct Tape {
    entries: Vec<TapeEntry>,
    tensors: HashMap<TensorId, Tensor>,
    param_tensors: HashMap<ParamId, TensorId>,
    next_id: u32,
    /// Configured checkpoint segments count (0 or 1 = disabled).
    pub checkpoint_segs: usize,
    /// Current segment index during forward recording.
    pub current_segment: usize,
    /// Segment boundary markers: segment_idx -> boundary TensorId.
    pub checkpoint_boundaries: HashMap<usize, TensorId>,
}

impl Tape {
    pub fn new() -> Self {
        Self::default()
    }

    /// Configure segment-wise gradient checkpointing.
    pub fn set_checkpoint_segs(&mut self, segs: usize) {
        self.checkpoint_segs = segs;
    }

    /// Mark a segment boundary for gradient checkpointing.
    pub fn mark_segment_boundary(&mut self, segment_idx: usize, input_id: TensorId) {
        self.current_segment = segment_idx;
        self.checkpoint_boundaries.insert(segment_idx, input_id);
    }

    /// True if gradient checkpointing is active.
    pub fn is_checkpointing_enabled(&self) -> bool {
        self.checkpoint_segs > 1
    }

    /// Register a tensor and return its `TensorId`.
    pub fn register(&mut self, t: Tensor) -> TensorId {
        let id = TensorId(self.next_id);
        self.next_id += 1;
        self.tensors.insert(id, t);
        id
    }

    /// Register a trainable parameter tensor — also records the param→tensor mapping
    /// so `accumulate_grad` can route the gradient.
    pub fn register_param(&mut self, p: ParamId, t: Tensor) -> TensorId {
        let id = self.register(t);
        self.param_tensors.insert(p, id);
        id
    }

    pub fn get(&self, id: TensorId) -> Option<&Tensor> {
        self.tensors.get(&id)
    }

    pub fn get_mut(&mut self, id: TensorId) -> Option<&mut Tensor> {
        self.tensors.get_mut(&id)
    }

    pub fn param_tensor(&self, p: ParamId) -> Option<TensorId> {
        self.param_tensors.get(&p).copied()
    }

    pub fn entries(&self) -> &[TapeEntry] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Free non-boundary intermediate activations to reduce VRAM during gradient checkpointing (WI-X13).
    /// Retention policy - a tensor survives if any of the following hold: 1.
    pub fn free_intermediate_activations(&mut self) {
        if !self.is_checkpointing_enabled() {
            return;
        }
        let mut retain: HashSet<TensorId> = self.checkpoint_boundaries.values().copied().collect();
        retain.extend(self.param_tensors.values().copied());

        // Producer map: output tensor id -> segment index of its producer.
        let mut producer_segment: HashMap<TensorId, usize> = HashMap::new();
        for e in &self.entries {
            producer_segment.insert(e.output, e.segment_idx);
        }

        for e in &self.entries {
            for &inp in &e.inputs {
                match producer_segment.get(&inp) {
                    // Produced in an earlier segment: keep for later segments.
                    Some(&seg) if seg < e.segment_idx => {
                        retain.insert(inp);
                    }
                    // No producer entry: externally computed, unrecomputable.
                    None => {
                        retain.insert(inp);
                    }
                    _ => {}
                }
            }
        }

        self.tensors.retain(|id, _| retain.contains(id));
    }

    /// Clear the tape (call between training steps).
    pub fn clear(&mut self) {
        self.entries.clear();
        self.tensors.clear();
        self.param_tensors.clear();
        self.checkpoint_boundaries.clear();
        self.next_id = 0;
    }

    /// Record a MatMul `output = a @ b` (possibly transposed).
    /// `m`, `k`, `n` are the matmul dims before any transpose so that backward can reconstruct.
    #[allow(clippy::too_many_arguments)]
    pub fn record_matmul(
        &mut self,
        a: TensorId,
        b: TensorId,
        output: Tensor,
        transpose_a: bool,
        transpose_b: bool,
        m: usize,
        k: usize,
        n: usize,
        param_id: Option<ParamId>,
    ) -> TensorId {
        let out_id = self.register(output);
        self.entries.push(TapeEntry {
            kind: TapeKind::MatMul,
            inputs: vec![a, b],
            output: out_id,
            param_id,
            metadata: TapeMetadata::MatMul {
                transpose_a,
                transpose_b,
                m,
                k,
                n,
            },
            segment_idx: self.current_segment,
            is_checkpoint: false,
        });
        out_id
    }

    pub fn record_add(
        &mut self,
        lhs: TensorId,
        rhs: TensorId,
        output: Tensor,
        param_id: Option<ParamId>,
    ) -> TensorId {
        let out_id = self.register(output);
        self.entries.push(TapeEntry {
            kind: TapeKind::Add,
            inputs: vec![lhs, rhs],
            output: out_id,
            param_id,
            metadata: TapeMetadata::Add,
            segment_idx: self.current_segment,
            is_checkpoint: false,
        });
        out_id
    }

    pub fn record_scale(
        &mut self,
        input: TensorId,
        output: Tensor,
        factor: f32,
        param_id: Option<ParamId>,
    ) -> TensorId {
        let out_id = self.register(output);
        self.entries.push(TapeEntry {
            kind: TapeKind::Scale,
            inputs: vec![input],
            output: out_id,
            param_id,
            metadata: TapeMetadata::Scale { factor },
            segment_idx: self.current_segment,
            is_checkpoint: false,
        });
        out_id
    }

    /// Record a fused LoRA application `output = base + scale * (x @ A^T) @ B^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_lora_apply(
        &mut self,
        base: TensorId,
        x: TensorId,
        a: TensorId,
        b: TensorId,
        output: Tensor,
        scale: f32,
        rank: usize,
        a_param: ParamId,
        b_param: ParamId,
    ) -> TensorId {
        let out_id = self.register(output);
        self.entries.push(TapeEntry {
            kind: TapeKind::LoRAApply,
            inputs: vec![base, x, a, b],
            output: out_id,
            // Mark as a trainable op using the A id — both A and B grads are
            // accumulated by backward() and the registry picks them up.
            param_id: Some(a_param),
            metadata: TapeMetadata::LoRAApply {
                scale,
                rank,
                a: a_param,
                b: b_param,
            },
            segment_idx: self.current_segment,
            is_checkpoint: false,
        });
        out_id
    }

    /// Record a DoRA application. Inputs are `[x, a, b, m, w_base]`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_dora_apply(
        &mut self,
        x: TensorId,
        a: TensorId,
        b: TensorId,
        m: TensorId,
        w_base: TensorId,
        output: Tensor,
        scale: f32,
        a_param: ParamId,
        b_param: ParamId,
        m_aux: crate::param::AuxParamId,
    ) -> TensorId {
        let out_id = self.register(output);
        self.entries.push(TapeEntry {
            kind: TapeKind::LoRAApply,
            inputs: vec![x, a, b, m, w_base],
            output: out_id,
            param_id: Some(a_param),
            metadata: TapeMetadata::DoRAApply {
                scale,
                a: a_param,
                b: b_param,
                m: m_aux,
            },
            segment_idx: self.current_segment,
            is_checkpoint: false,
        });
        out_id
    }

    /// Record a Scythe1 (SoulEater U/V/Sigma) application. Inputs are `[x, u, v, sigma]`.
    pub fn record_scythe_apply(
        &mut self,
        x: TensorId,
        u: TensorId,
        v: TensorId,
        sigma: TensorId,
        output: Tensor,
        scale: f32,
        u_aux: crate::param::AuxParamId,
        v_aux: crate::param::AuxParamId,
        s_aux: crate::param::AuxParamId,
    ) -> TensorId {
        let out_id = self.register(output);
        self.entries.push(TapeEntry {
            kind: TapeKind::LoRAApply,
            inputs: vec![x, u, v, sigma],
            output: out_id,
            param_id: None,
            metadata: TapeMetadata::ScytheApply {
                scale,
                u: u_aux,
                v: v_aux,
                sigma: s_aux,
            },
            segment_idx: self.current_segment,
            is_checkpoint: false,
        });
        out_id
    }

    /// Record a SwiGLU activation `output = silu(gate) * up`.
    pub fn record_silu_mul(&mut self, gate: TensorId, up: TensorId, output: Tensor) -> TensorId {
        let out_id = self.register(output);
        self.entries.push(TapeEntry {
            kind: TapeKind::SiluMul,
            inputs: vec![gate, up],
            output: out_id,
            param_id: None,
            metadata: TapeMetadata::SiluMul,
            segment_idx: self.current_segment,
            is_checkpoint: false,
        });
        out_id
    }

    /// Record an RMSNorm operation `output = (x / rms) * weight`.
    pub fn record_rmsnorm(
        &mut self,
        x: TensorId,
        weight: TensorId,
        output: Tensor,
        eps: f32,
        weight_param: Option<ParamId>,
    ) -> TensorId {
        let out_id = self.register(output);
        self.entries.push(TapeEntry {
            kind: TapeKind::RmsNorm,
            inputs: vec![x, weight],
            output: out_id,
            param_id: weight_param,
            metadata: TapeMetadata::RmsNorm { eps, weight_param },
            segment_idx: self.current_segment,
            is_checkpoint: false,
        });
        out_id
    }

    /// Record a RoPE rotation operation.
    pub fn record_rope(
        &mut self,
        x: TensorId,
        cos: TensorId,
        sin: TensorId,
        output: Tensor,
    ) -> TensorId {
        let out_id = self.register(output);
        self.entries.push(TapeEntry {
            kind: TapeKind::Rope,
            inputs: vec![x, cos, sin],
            output: out_id,
            param_id: None,
            metadata: TapeMetadata::Rope,
            segment_idx: self.current_segment,
            is_checkpoint: false,
        });
        out_id
    }

    /// Record a Softmax operation along the last dimension.
    pub fn record_softmax(&mut self, input: TensorId, output: Tensor) -> TensorId {
        let out_id = self.register(output);
        self.entries.push(TapeEntry {
            kind: TapeKind::Softmax,
            inputs: vec![input],
            output: out_id,
            param_id: None,
            metadata: TapeMetadata::Softmax,
            segment_idx: self.current_segment,
            is_checkpoint: false,
        });
        out_id
    }

    /// Record an Embedding lookup table forward pass.
    pub fn record_embedding(
        &mut self,
        weight: TensorId,
        output: Tensor,
        token_ids: Vec<u32>,
        vocab_size: usize,
        hidden_dim: usize,
        weight_param: Option<ParamId>,
    ) -> TensorId {
        let out_id = self.register(output);
        self.entries.push(TapeEntry {
            kind: TapeKind::Embedding,
            inputs: vec![weight],
            output: out_id,
            param_id: weight_param,
            metadata: TapeMetadata::Embedding {
                token_ids,
                vocab_size,
                hidden_dim,
                weight_param,
            },
            segment_idx: self.current_segment,
            is_checkpoint: false,
        });
        out_id
    }

    /// Record a Mamba selective scan single-step forward op (Task 10.9).
    pub fn record_selective_scan(
        &mut self,
        x: TensorId,
        a_log: TensorId,
        b: TensorId,
        d: TensorId,
        output: Tensor,
        batch_index: i32,
        d_inner: i32,
        d_state: i32,
    ) -> TensorId {
        let out_id = self.register(output);
        self.entries.push(TapeEntry {
            kind: TapeKind::SelectiveScan,
            inputs: vec![x, a_log, b, d],
            output: out_id,
            param_id: None,
            metadata: TapeMetadata::SelectiveScan {
                batch_index,
                d_inner,
                d_state,
            },
            segment_idx: self.current_segment,
            is_checkpoint: false,
        });
        out_id
    }

    /// Reverse-order iteration for backward pass.
    pub fn iter_rev(&self) -> impl Iterator<Item = &TapeEntry> {
        self.entries.iter().rev()
    }

    /// Drains the tape and executes the backward pass, directly dispatching on-device fused optimizer step updates into `trainable_params` using `optimizer`.
    /// This eliminates host synchronization barriers and CPU-GPU roundtrips during training epochs.
    pub fn drain_and_step(
        &mut self,
        loss_grad: Tensor,
        loss_tensor_id: TensorId,
        trainable_params: &mut crate::param::TrainableParams,
        optimizer: &mut crate::adamw::Optimizer,
    ) -> Result<HashMap<TensorId, Tensor>> {
        let grads = crate::backward::backward_step(
            self,
            loss_grad,
            loss_tensor_id,
            trainable_params,
            optimizer,
        )?;
        self.clear();
        Ok(grads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::injection::LoRAInjectionPoint;
    use grim_backend_cpu::cpu_tensor;
    use grim_tensor::Shape;

    fn t(data: Vec<f32>, shape: Vec<usize>) -> Tensor {
        cpu_tensor(data, Shape::new(shape))
    }

    #[test]
    fn tape_records_and_returns_tensors() {
        let mut tape = Tape::new();
        let a = tape.register(t(vec![1.0, 2.0], vec![2]));
        let b = tape.register(t(vec![3.0, 4.0], vec![2]));
        assert_eq!(tape.get(a).unwrap().to_vec_f32().unwrap(), vec![1.0, 2.0]);
        assert_eq!(tape.get(b).unwrap().to_vec_f32().unwrap(), vec![3.0, 4.0]);
    }

    #[test]
    fn tape_records_matmul() {
        let mut tape = Tape::new();
        let a = tape.register(t(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]));
        let b = tape.register(t(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2]));
        let out = tape.record_matmul(
            a,
            b,
            t(vec![19.0, 22.0, 43.0, 50.0], vec![2, 2]),
            false,
            false,
            2,
            2,
            2,
            None,
        );
        assert_eq!(tape.len(), 1);
        let entry = &tape.entries()[0];
        assert_eq!(entry.kind, TapeKind::MatMul);
        assert!(entry.outputs_check(out));
    }

    #[test]
    fn tape_records_lora_apply_with_trainable_params() {
        let mut tape = Tape::new();
        let base = tape.register(t(vec![1.0, 2.0], vec![1, 2]));
        let x = tape.register(t(vec![0.5, 0.5], vec![1, 2]));
        let a_param = ParamId::a(0, 1, LoRAInjectionPoint::QProj);
        let b_param = ParamId::b(0, 1, LoRAInjectionPoint::QProj);
        let a = tape.register_param(a_param, t(vec![0.1, 0.1], vec![1, 2]));
        let b = tape.register_param(b_param, t(vec![0.2, 0.3], vec![2, 1]));
        let _out = tape.record_lora_apply(
            base,
            x,
            a,
            b,
            t(vec![1.01, 2.01], vec![1, 2]),
            1.0,
            1,
            a_param,
            b_param,
        );
        assert_eq!(tape.len(), 1);
        let e = &tape.entries()[0];
        assert_eq!(e.kind, TapeKind::LoRAApply);
        assert_eq!(e.param_id, Some(a_param));
        assert_eq!(tape.param_tensor(a_param), Some(a));
        assert_eq!(tape.param_tensor(b_param), Some(b));
    }

    #[test]
    fn test_tape_drain_and_step_dispatches_optimizer() {
        let mut tape = Tape::new();
        let mut params = crate::param::TrainableParams::new();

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

        assert_eq!(tape.len(), 1);
        let initial_a = params.get(pid_a).unwrap().data.to_vec_f32().unwrap();

        let grads = tape
            .drain_and_step(loss_grad, out, &mut params, &mut optimizer)
            .unwrap();

        // Check grads returned, tape cleared, and params updated by optimizer step
        assert!(grads.contains_key(&base));
        assert!(tape.is_empty());
        let stepped_a = params.get(pid_a).unwrap().data.to_vec_f32().unwrap();
        assert_ne!(initial_a, stepped_a);
    }

    #[test]
    fn test_gradient_checkpointing_segments_and_parity() {
        let mut tape = Tape::new();
        tape.set_checkpoint_segs(4);
        assert!(tape.is_checkpointing_enabled());

        let x = tape.register(cpu_tensor(vec![1.0, 2.0], Shape::new(vec![1, 2])));
        tape.mark_segment_boundary(0, x);

        let w1 = tape.register(cpu_tensor(vec![0.5, 0.5, 0.5, 0.5], Shape::new(vec![2, 2])));
        let h1 = tape.record_matmul(
            x,
            w1,
            cpu_tensor(vec![1.5, 1.5], Shape::new(vec![1, 2])),
            false,
            false,
            1,
            2,
            2,
            None,
        );
        assert_eq!(tape.entries()[0].segment_idx, 0);

        tape.mark_segment_boundary(1, h1);
        let w2 = tape.register(cpu_tensor(vec![0.2, 0.2, 0.2, 0.2], Shape::new(vec![2, 2])));
        let _h2 = tape.record_matmul(
            h1,
            w2,
            cpu_tensor(vec![0.6, 0.6], Shape::new(vec![1, 2])),
            false,
            false,
            1,
            2,
            2,
            None,
        );
        assert_eq!(tape.entries()[1].segment_idx, 1);
        assert_eq!(tape.checkpoint_boundaries.len(), 2);
    }

    // WI-X13: build the same two-segment graph on a fresh tape.
    // Segment 0: y = x @ w1.
    fn build_two_segment_tape(tape: &mut Tape) -> (TensorId, TensorId, TensorId) {
        let x = tape.register(t(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]));
        let w1 = tape.register(t(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]));
        tape.mark_segment_boundary(0, x);
        // y = x @ I = x
        let y_id = tape.record_matmul(
            x,
            w1,
            t(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]),
            false,
            false,
            2,
            2,
            2,
            None,
        );
        tape.mark_segment_boundary(1, y_id);
        // z = 2 * y
        let z_id = tape.record_scale(y_id, t(vec![2.0, 4.0, 6.0, 8.0], vec![2, 2]), 2.0, None);
        let s = tape.register(t(vec![1.0, 1.0, 1.0, 1.0], vec![2, 2]));
        let out_id = tape.record_add(z_id, s, t(vec![3.0, 5.0, 7.0, 9.0], vec![2, 2]), None);
        (y_id, z_id, out_id)
    }

    #[test]
    fn checkpointed_gradients_match_uncheckpointed() {
        use crate::backward::backward;
        use crate::param::TrainableParams;

        // Run 1: full residency.
        let mut tape_a = Tape::new();
        let (_, _, out_a) = build_two_segment_tape(&mut tape_a);
        let mut params_a = TrainableParams::new();
        let grads_a = backward(&tape_a, t(vec![1.0; 4], vec![2, 2]), out_a, &mut params_a)
            .expect("plain backward");

        // Run 2: checkpointed — activations freed before backward, so the
        // backward pass must replay segment 1 to rebuild `z`.
        crate::replay::reset_replay_count();
        let mut tape_b = Tape::new();
        let (y_b, z_b, out_b) = build_two_segment_tape(&mut tape_b);
        tape_b.set_checkpoint_segs(4);
        tape_b.free_intermediate_activations();
        // The scale output is internal to segment 1 → freed; the boundary
        // input y and the unproduced constant s stay resident.
        assert!(
            tape_b.get(z_b).is_none(),
            "internal activation should be freed under checkpointing"
        );
        assert!(tape_b.get(y_b).is_some(), "boundary input must be retained");

        let mut params_b = TrainableParams::new();
        let grads_b = backward(&tape_b, t(vec![1.0; 4], vec![2, 2]), out_b, &mut params_b)
            .expect("checkpointed backward with replay");
        assert!(
            crate::replay::replay_count() > 0,
            "backward should have replayed at least one freed segment"
        );

        assert_eq!(grads_a.len(), grads_b.len());
        for (id, ga) in &grads_a {
            let gb = grads_b
                .get(id)
                .unwrap_or_else(|| panic!("grad missing in checkpointed run: {id:?}"));
            let va = ga.to_vec_f32().unwrap();
            let vb = gb.to_vec_f32().unwrap();
            assert_eq!(va.len(), vb.len());
            for (i, (&a, &b)) in va.iter().zip(vb.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-6,
                    "grad divergence at tensor {id:?}[{i}]: {a} vs {b}"
                );
            }
        }
    }

    // Helper for the test above
    impl TapeEntry {
        pub(crate) fn outputs_check(&self, out: TensorId) -> bool {
            self.output == out
        }
    }
}
