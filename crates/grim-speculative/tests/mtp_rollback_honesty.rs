//! Rollback honesty (Lane A, A1): a speculative step either recovers to
//! exactly `base + accepted` or fails. A rollback error must never be
//! swallowed and the step must never continue on dirty state.
//!
//! Each test is a mutation proof: with the pre-fix `let _ = rollback` /
//! `unwrap_or(false)` the wrapper returned `Ok`, so the assertions below fail
//! exactly when the propagation is removed.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use grim_backend_cpu::cpu_tensor;
use grim_core::error::{Error, Result};
use grim_core::model::AdapterHandle;
use grim_core::session::{Inner, SessionT};
use grim_core::{CausalLm, KvCache, Model, ModelConfig};
use grim_models_transformer::LlamaConfig;
use grim_speculative::{NativeMtp, SpeculativeCausalLm};
use grim_tensor::{ArithType, Device, Shape, Tensor};

const VOCAB: usize = 8;
const HIDDEN: usize = 16;

static ENV_LOCK: Mutex<()> = Mutex::new(());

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

/// Rollback outcome the mock graph reports.
#[derive(Clone, Copy, PartialEq)]
enum Rollback {
    Recovered,
    Declined,
    Fail,
}

/// A `KvCache` whose rollback always fails: the wrapper must surface it.
struct FailingKv {
    len: usize,
}

impl KvCache for FailingKv {
    fn append_slot(&mut self) -> Result<()> {
        self.len += 1;
        Ok(())
    }
    fn tentative_append(&mut self, n: usize) -> Result<()> {
        self.len += n;
        Ok(())
    }
    fn commit(&mut self, _accepted_len: usize) -> Result<()> {
        Ok(())
    }
    fn rollback_to(&mut self, _len: usize) -> Result<()> {
        Err(Error::KvCache("injected rollback failure".into()))
    }
    fn len(&self) -> usize {
        self.len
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

/// Target + mock MTP in one. Position contract matches `Qwen35::forward`
/// (advance by the rows processed); the MTP drafts `base_argmax + offset`.
struct ArmMock {
    cfg: LlamaConfig,
    device: Device,
    draft_offset: usize,
    recurrent: bool,
    /// `forward_m2_graph` serves the window with these one-hot row tokens.
    m2_rows: Vec<u32>,
    rollback: Rollback,
    enqueue_fails: bool,
    /// The multi-row (verify) forward fails: exercises the forward-error
    /// cleanup path.
    forward_fails_multi: bool,
    forwards: Arc<AtomicUsize>,
}

impl ArmMock {
    fn new(forwards: Arc<AtomicUsize>) -> Self {
        Self {
            cfg: test_cfg(),
            device: Device::Cpu,
            draft_offset: 1,
            recurrent: false,
            m2_rows: Vec::new(),
            rollback: Rollback::Recovered,
            enqueue_fails: false,
            forward_fails_multi: false,
            forwards,
        }
    }
    fn wrapper(self) -> SpeculativeCausalLm {
        let mtp: Arc<dyn NativeMtp> = Arc::new(self.clone());
        SpeculativeCausalLm::with_native_mtp(Box::new(self), mtp)
    }
}

impl Clone for ArmMock {
    fn clone(&self) -> Self {
        Self {
            cfg: self.cfg.clone(),
            device: self.device.clone(),
            draft_offset: self.draft_offset,
            recurrent: self.recurrent,
            m2_rows: self.m2_rows.clone(),
            rollback: self.rollback,
            enqueue_fails: self.enqueue_fails,
            forward_fails_multi: self.forward_fails_multi,
            forwards: self.forwards.clone(),
        }
    }
}

impl Model for ArmMock {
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

impl CausalLm for ArmMock {
    fn new_session(&self) -> Box<dyn SessionT> {
        Box::new(Inner::new(self.device.clone()))
    }
    fn has_recurrent_state(&self) -> bool {
        self.recurrent
    }
    fn forward(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        _adapters: &[AdapterHandle],
    ) -> Result<Tensor> {
        self.forwards.fetch_add(1, Ordering::SeqCst);
        let toks = input_ids.to_vec_f32()?;
        if self.forward_fails_multi && toks.len() > 1 {
            return Err(Error::Session("injected forward failure".into()));
        }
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

impl NativeMtp for ArmMock {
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
        Err(Error::Unimplemented("mock mtp: predict_multi".into()))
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
        let tok = ((argmax(last) as usize + self.draft_offset) % VOCAB) as u32;
        Ok(grim_speculative::DraftBlock {
            tokens: vec![tok],
            base_logits: one_hot(tok),
            confidence: vec![1.0],
            point_mass: true,
        })
    }
    // M2 hooks live on NativeMtp since the 2026-12-24 merge folded the
    // M2GraphProvider split back onto the trait.
    fn supports_m2_graph(&self) -> bool {
        true
    }
    fn prewarm_m2_graph(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        // Attach a type-erased graph slot: the wrapper only checks presence and
        // hands it back to the mock.
        *graph_slot = Some(Box::new(0u8));
        Ok(())
    }
    fn forward_m2_graph(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _session: &mut dyn SessionT,
        _tokens: &[u32],
        _pos: u32,
    ) -> Result<Option<Tensor>> {
        if self.m2_rows.is_empty() {
            return Ok(None);
        }
        let mut rows = Vec::with_capacity(self.m2_rows.len() * VOCAB);
        for &t in &self.m2_rows {
            rows.extend_from_slice(&one_hot(t).to_vec_f32()?);
        }
        Ok(Some(cpu_tensor(
            rows,
            Shape::new(vec![self.m2_rows.len(), VOCAB]),
        )))
    }
    fn rollback_m2_graph_to_accepted(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _base_pos: u32,
        _accepted_tokens: usize,
    ) -> Result<bool> {
        match self.rollback {
            Rollback::Recovered => Ok(true),
            Rollback::Declined => Ok(false),
            Rollback::Fail => Err(Error::Session("injected graph rollback failure".into())),
        }
    }
    fn enqueue_chained_draft(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _session: &mut dyn SessionT,
        _input_ids: &Tensor,
        _positions: &Tensor,
        _emitted_logits: &Tensor,
    ) -> Result<bool> {
        if self.enqueue_fails {
            return Err(Error::Session("injected enqueue failure".into()));
        }
        Ok(true)
    }
}

/// Step 1 seeds a draft; step 2 verifies it. Returns the wrapper + session.
fn seeded(mock: ArmMock) -> (SpeculativeCausalLm, Box<dyn SessionT>) {
    let wrapper = mock.wrapper();
    let mut session = wrapper.new_session();
    session.set_sampling_greedy(true);
    // Step 1: base forward at pos 0, seeds the pending draft.
    wrapper
        .forward(&mut *session, &flat(&[1.0]), &flat(&[0.0]), &[])
        .expect("seed step");
    (wrapper, session)
}

/// A graph rollback returning Err must fail the step. Pre-fix the error was
/// erased by `unwrap_or(false)`, the eager rebuild ran and the step returned
/// Ok - so this assertion is the mutation proof.
#[test]
fn graph_rollback_error_fails_the_step() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let forwards = Arc::new(AtomicUsize::new(0));
    let mut mock = ArmMock::new(forwards.clone());
    mock.recurrent = true;
    mock.m2_rows = vec![7]; // row 0 argmax != the draft -> partial accept
    mock.rollback = Rollback::Fail;
    let (wrapper, mut session) = seeded(mock);
    wrapper.prewarm_m2_graph().expect("attach graph slot");
    let err = wrapper
        .forward(&mut *session, &flat(&[1.0]), &flat(&[1.0]), &[])
        .expect_err("a rollback error must fail the step, not be swallowed");
    assert!(
        format!("{err}").contains("injected graph rollback failure"),
        "context must carry the rollback error, got: {err}"
    );
}

/// A graph rollback declining (X1 `Ok(false)`) is not "recovered": the step
/// must take the eager rebuild (one extra target forward) and still land on
/// exactly base + 1 + accepted.
#[test]
fn declined_graph_rollback_takes_the_eager_rebuild() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let forwards = Arc::new(AtomicUsize::new(0));
    let mut mock = ArmMock::new(forwards.clone());
    mock.recurrent = true;
    mock.m2_rows = vec![7];
    mock.rollback = Rollback::Declined;
    let (wrapper, mut session) = seeded(mock);
    wrapper.prewarm_m2_graph().expect("attach graph slot");
    let before = forwards.load(Ordering::SeqCst);
    wrapper
        .forward(&mut *session, &flat(&[1.0]), &flat(&[1.0]), &[])
        .expect("a declined rollback recovers through the eager rebuild");
    assert!(
        forwards.load(Ordering::SeqCst) > before,
        "a declined rollback must run the eager rebuild"
    );
    // base_pos 1, nothing accepted -> committed position is 2.
    assert_eq!(session.current_pos(), 2);
}

/// Control: a recovered graph rollback skips the rebuild and lands on the
/// same position. If the rebuild ran anyway the counter assertion fails.
#[test]
fn recovered_graph_rollback_skips_the_rebuild() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let forwards = Arc::new(AtomicUsize::new(0));
    let mut mock = ArmMock::new(forwards.clone());
    mock.recurrent = true;
    mock.m2_rows = vec![7];
    mock.rollback = Rollback::Recovered;
    let (wrapper, mut session) = seeded(mock);
    wrapper.prewarm_m2_graph().expect("attach graph slot");
    let before = forwards.load(Ordering::SeqCst);
    wrapper
        .forward(&mut *session, &flat(&[1.0]), &flat(&[1.0]), &[])
        .expect("recovered rollback");
    assert_eq!(
        forwards.load(Ordering::SeqCst),
        before,
        "a recovered rollback must not re-forward"
    );
    assert_eq!(session.current_pos(), 2);
}

/// An enqueue error in the full-accept branch must fail the step. Pre-fix
/// `unwrap_or(false)` treated it as "chain declined" and returned Ok.
#[test]
fn chained_enqueue_error_fails_the_step() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = std::env::var("GRIM_MTP_DRAFT_CHAIN").ok();
    unsafe { std::env::set_var("GRIM_MTP_DRAFT_CHAIN", "1") };
    let forwards = Arc::new(AtomicUsize::new(0));
    let mut mock = ArmMock::new(forwards);
    mock.enqueue_fails = true;
    let (wrapper, mut session) = seeded(mock);
    let err = wrapper
        .forward(&mut *session, &flat(&[1.0]), &flat(&[1.0]), &[])
        .expect_err("an enqueue error must fail the step, not be swallowed");
    assert!(
        format!("{err}").contains("injected enqueue failure"),
        "context must carry the enqueue error, got: {err}"
    );
    unsafe {
        match prev {
            Some(v) => std::env::set_var("GRIM_MTP_DRAFT_CHAIN", v),
            None => std::env::remove_var("GRIM_MTP_DRAFT_CHAIN"),
        }
    }
}

/// A verify-forward error must still surface a failed KV rollback: the step
/// cannot return "just" the forward error while the KV may be dirty. Pre-fix
/// the rollback error was discarded and only the forward error came back -
/// the assertion on the rollback text is the mutation proof.
#[test]
fn verify_forward_error_reports_rollback_failure() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let forwards = Arc::new(AtomicUsize::new(0));
    let mut mock = ArmMock::new(forwards);
    mock.forward_fails_multi = true;
    let wrapper = mock.wrapper();
    let mut session = Inner::new(Device::Cpu);
    session.set_sampling_greedy(true);
    session.kv = Some(Box::new(FailingKv { len: 4 }));
    // Step 1: the one-row base forward seeds the pending draft.
    wrapper
        .forward(&mut session, &flat(&[1.0]), &flat(&[0.0]), &[])
        .expect("seed step");
    // Step 2: the multi-row verify forward fails; its tentative KV slot must be
    // rolled back, and that rollback fails too.
    let err = wrapper
        .forward(&mut session, &flat(&[1.0]), &flat(&[1.0]), &[])
        .expect_err("the step must fail");
    let msg = format!("{err}");
    assert!(
        msg.contains("injected forward failure"),
        "primary error kept, got: {msg}"
    );
    assert!(
        msg.contains("injected rollback failure"),
        "rollback failure must be surfaced, got: {msg}"
    );
}
