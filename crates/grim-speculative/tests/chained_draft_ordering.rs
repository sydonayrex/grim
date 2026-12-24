//! Chained-draft ordering (Lane A, A1/A3): the chained verify window must
//! roll its tentative KV back BEFORE the eager fallback forward, and the
//! chained draft is enqueued only after the accepted rows are committed.
//!
//! The KV recorder makes the order observable; with the pre-fix swallowed
//! rollback the eager forward could run on a window that was never rolled back.

use std::sync::{Arc, Mutex};

use grim_backend_cpu::cpu_tensor;
use grim_core::error::Result;
use grim_core::model::AdapterHandle;
use grim_core::session::{Inner, SessionT};
use grim_core::{CausalLm, KvCache, Model, ModelConfig};
use grim_models_transformer::LlamaConfig;
use grim_speculative::{M2GraphProvider, NativeMtp, SpeculativeCausalLm};
use grim_tensor::{ArithType, Device, Shape, Tensor};

const VOCAB: usize = 8;
const HIDDEN: usize = 16;

static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Shared, ordered log of every state-changing operation in a step.
type Ops = Arc<Mutex<Vec<&'static str>>>;

fn test_cfg() -> LlamaConfig {
    LlamaConfig {
        vocab_size: VOCAB,
        hidden_size: HIDDEN,
        num_heads: 2,
        num_kv_heads: 2,
        head_dim: 8,
        intermediate_size: 32,
        num_layers: 1,
        rope_theta: 10000.0,
        max_seq_len: 256,
        rms_norm_eps: 1e-5,
        partial_rotary_factor: 1.0,
        yarn: None,
        ..Default::default()
    }
}

fn flat(vals: &[f32]) -> Tensor {
    cpu_tensor(vals.to_vec(), Shape::new(vec![vals.len()]))
}

fn one_hot(tok: u32) -> Tensor {
    let mut row = vec![0.0f32; VOCAB];
    row[(tok as usize) % VOCAB] = 1.0;
    cpu_tensor(row, Shape::new(vec![1, VOCAB]))
}

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as u32
}

/// KV cache that records the order of speculative operations.
struct RecordingKv {
    committed: usize,
    tentative: usize,
    ops: Ops,
}

impl KvCache for RecordingKv {
    fn append_slot(&mut self) -> Result<()> {
        self.committed += 1;
        self.ops.lock().unwrap().push("append_slot");
        Ok(())
    }
    fn tentative_append(&mut self, n: usize) -> Result<()> {
        self.tentative += n;
        self.ops.lock().unwrap().push("tentative_append");
        Ok(())
    }
    fn commit(&mut self, accepted_len: usize) -> Result<()> {
        self.committed += accepted_len.min(self.tentative);
        self.tentative = 0;
        self.ops.lock().unwrap().push("commit");
        Ok(())
    }
    fn rollback_to(&mut self, len: usize) -> Result<()> {
        self.committed = self.committed.min(len);
        self.tentative = 0;
        self.ops.lock().unwrap().push("rollback_to");
        Ok(())
    }
    fn len(&self) -> usize {
        self.committed + self.tentative
    }
    fn current_k(&self) -> Result<Tensor> {
        Ok(cpu_tensor(vec![], Shape::new(vec![0, 2, 8])))
    }
    fn current_v(&self) -> Result<Tensor> {
        Ok(cpu_tensor(vec![], Shape::new(vec![0, 2, 8])))
    }
    fn store_kv(&mut self, _k: &Tensor, _v: &Tensor) -> Result<()> {
        Ok(())
    }
}

/// Target + mock MTP. Drafts `base_argmax + 1`, so the first verify accepts.
#[derive(Clone)]
struct ChainMock {
    cfg: LlamaConfig,
    device: Device,
    ops: Ops,
}

impl ChainMock {
    fn wrapper(&self) -> SpeculativeCausalLm {
        let mtp: Arc<dyn NativeMtp> = Arc::new(self.clone());
        SpeculativeCausalLm::with_native_mtp(Box::new(self.clone()), mtp)
    }
}

impl Model for ChainMock {
    fn config(&self) -> &dyn ModelConfig {
        &self.cfg
    }
    fn device(&self) -> &Device {
        &self.device
    }
    fn param_arith(&self) -> ArithType {
        ArithType::F32
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl CausalLm for ChainMock {
    fn new_session(&self) -> Box<dyn SessionT> {
        Box::new(Inner::new(self.device.clone()))
    }
    fn forward(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        _adapters: &[AdapterHandle],
    ) -> Result<Tensor> {
        self.ops.lock().unwrap().push("forward");
        let toks = input_ids.to_vec_f32()?;
        let pos = positions.to_vec_f32()?;
        let mut rows = vec![0.0f32; toks.len() * VOCAB];
        for j in 0..toks.len() {
            let next = ((toks[j] as usize) + (pos.get(j).copied().unwrap_or(0.0) as usize)) % VOCAB;
            rows[j * VOCAB + next] = 1.0;
        }
        session.set_last_hidden_state(cpu_tensor(
            vec![0.5f32; toks.len() * HIDDEN],
            Shape::new(vec![1, toks.len(), HIDDEN]),
        ));
        session.advance_pos(toks.len());
        Ok(cpu_tensor(rows, Shape::new(vec![toks.len(), VOCAB])))
    }
}

impl NativeMtp for ChainMock {
    fn as_causal_lm(&self) -> &dyn CausalLm {
        self
    }
    fn mtp_depth(&self) -> usize {
        1
    }
    fn predict_multi(
        &self,
        _session: &mut dyn SessionT,
        _input_ids: &Tensor,
        _positions: &Tensor,
    ) -> Result<grim_speculative::DraftBlock> {
        Err(grim_core::error::Error::Unimplemented(
            "mock mtp: predict_multi".into(),
        ))
    }
    fn predict_multi_after_forward(
        &self,
        _session: &mut dyn SessionT,
        _input_ids: &Tensor,
        _positions: &Tensor,
        base_logits: &Tensor,
    ) -> Result<grim_speculative::DraftBlock> {
        let flat = base_logits.to_vec_f32()?;
        let last = &flat[flat.len().saturating_sub(VOCAB)..];
        let tok = ((argmax(last) as usize) + 1) % VOCAB;
        Ok(grim_speculative::DraftBlock {
            tokens: vec![tok as u32],
            base_logits: one_hot(tok as u32),
            confidence: vec![1.0],
            point_mass: true,
        })
    }
}

impl M2GraphProvider for ChainMock {
    fn forward_m2_graph_chained(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _session: &mut dyn SessionT,
        _base_token: u32,
        _pos: u32,
    ) -> Result<Option<Tensor>> {
        self.ops.lock().unwrap().push("chained_verify");
        // Decline: the wrapper must roll the tentative window back before the
        // eager fallback.
        Ok(None)
    }
    fn enqueue_chained_draft(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _session: &mut dyn SessionT,
        _input_ids: &Tensor,
        _positions: &Tensor,
        _emitted_logits: &Tensor,
    ) -> Result<bool> {
        self.ops.lock().unwrap().push("enqueue");
        Ok(true)
    }
}

#[test]
fn chained_window_rolls_back_before_eager_fallback() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = std::env::var("GRIM_MTP_DRAFT_CHAIN").ok();
    unsafe { std::env::set_var("GRIM_MTP_DRAFT_CHAIN", "1") };

    let ops: Ops = Arc::new(Mutex::new(Vec::new()));
    let mock = ChainMock {
        cfg: test_cfg(),
        device: Device::Cpu,
        ops: ops.clone(),
    };
    let wrapper = mock.wrapper();
    let mut session = Inner::new(Device::Cpu);
    session.set_sampling_greedy(true);
    session.kv = Some(Box::new(RecordingKv {
        committed: 0,
        tentative: 0,
        ops: ops.clone(),
    }));

    // Step 1: base forward at pos 0 seeds a draft.
    wrapper
        .forward(&mut session, &flat(&[1.0]), &flat(&[0.0]), &[])
        .expect("seed step");
    ops.lock().unwrap().clear();

    // Step 2: the draft is accepted; the accepted rows are committed BEFORE
    // the next chained draft is enqueued (the enqueue reads committed state).
    wrapper
        .forward(&mut session, &flat(&[1.0]), &flat(&[1.0]), &[])
        .expect("full-accept step");
    assert_eq!(
        ops.lock().unwrap().as_slice(),
        ["tentative_append", "forward", "commit", "enqueue"],
        "commit must precede the chained enqueue"
    );
    ops.lock().unwrap().clear();

    // Step 3: chained verify declines -> rollback BEFORE the eager forward.
    wrapper
        .forward(&mut session, &flat(&[4.0]), &flat(&[3.0]), &[])
        .expect("chained decline falls back eagerly");
    assert_eq!(
        ops.lock().unwrap().as_slice(),
        ["tentative_append", "chained_verify", "rollback_to", "forward"],
        "the tentative window must be rolled back before the eager fallback"
    );
    let kv = session.kv.as_ref().expect("kv");
    assert_eq!(kv.len(), 1, "rollback restores the committed length");

    unsafe {
        match prev {
            Some(v) => std::env::set_var("GRIM_MTP_DRAFT_CHAIN", v),
            None => std::env::remove_var("GRIM_MTP_DRAFT_CHAIN"),
        }
    }
}
