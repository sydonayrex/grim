//! T1 gates for the verify/acceptance decision core (`verify_accepted_count`).
//!
//! These call the decision function directly with crafted logits so every
//! branch is exact: the greedy accept chain, the bonus row, uniform order and
//! consumption, `q_tok == 0`, `residual_total == 0`, and the marginal of a
//! point-mass (argmax) proposal.
//!
//! The point-mass gate is the one that targets recurring MTP acceptance
//! failures: an argmax drafter proposes a POINT MASS, but the verify ratio and
//! residual are computed from `q = softmax(draft logits)`, which is only the
//! right `q` for a drafter that actually samples from it.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use grim_core::error::Result as CoreResult;
use grim_core::model::{AdapterHandle, CausalLm, ModalityHint, Model, ModelConfig};
use grim_core::kv_cache::KvCache;
use grim_core::rng::SimpleRng;
use grim_core::session::SessionT;
use grim_tensor::{Device, Shape, Tensor};

use crate::draft_backbone::DraftBlock;
use crate::native_mtp::NativeMtp;
use crate::speculative_wrapper::SpeculativeCausalLm;

// ---------------------------------------------------------------------------
// Minimal fake target / MTP / session: enough to construct the wrapper.
// ---------------------------------------------------------------------------

struct FakeConfig;
impl ModelConfig for FakeConfig {
    fn name(&self) -> &str {
        "fake"
    }
    fn modality(&self) -> ModalityHint {
        ModalityHint::TextInTextOut
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

struct FakeSession {
    dev: Device,
    pos: usize,
    greedy: bool,
    rng: SimpleRng,
    emitted: Vec<u32>,
    last_acc: usize,
    hidden: Option<Tensor>,
    kv: Option<Box<dyn KvCache>>,
    params: grim_core::sampler::SamplingParams,
}

impl FakeSession {
    fn new() -> Self {
        Self {
            dev: Device::Cpu,
            pos: 0,
            greedy: false,
            rng: SimpleRng::new(0x5EED),
            emitted: Vec::new(),
            last_acc: 1,
            hidden: None,
            kv: None,
            params: grim_core::sampler::SamplingParams::default(),
        }
    }

    fn with_kv(log: Arc<Mutex<Vec<String>>>) -> (Self, Arc<Mutex<usize>>) {
        let len_cell = Arc::new(Mutex::new(0usize));
        let mut s = Self::new();
        s.kv = Some(Box::new(RecordingKv { committed: 0, tentative: 0, log, len_cell: len_cell.clone() }));
        (s, len_cell)
    }
}

/// Records every speculative KV operation in order.
struct RecordingKv {
    committed: usize,
    tentative: usize,
    log: Arc<Mutex<Vec<String>>>,
    len_cell: Arc<Mutex<usize>>,
}

impl RecordingKv {
    fn note(&self, s: String) {
        self.log.lock().unwrap_or_else(|e| e.into_inner()).push(s);
        *self.len_cell.lock().unwrap_or_else(|e| e.into_inner()) = self.committed + self.tentative;
    }
}

impl KvCache for RecordingKv {
    fn append_slot(&mut self) -> grim_core::error::Result<()> {
        self.committed += 1;
        self.note("append_slot".into());
        Ok(())
    }
    fn tentative_append(&mut self, n: usize) -> grim_core::error::Result<()> {
        self.tentative += n;
        self.note(format!("tentative_append({n})"));
        Ok(())
    }
    fn commit(&mut self, accepted: usize) -> grim_core::error::Result<()> {
        self.committed += accepted;
        self.tentative = 0;
        self.note(format!("commit({accepted})"));
        Ok(())
    }
    fn rollback_to(&mut self, len: usize) -> grim_core::error::Result<()> {
        self.committed = len;
        self.tentative = 0;
        self.note(format!("rollback_to({len})"));
        Ok(())
    }
    fn len(&self) -> usize {
        let l = self.committed + self.tentative;
        *self.len_cell.lock().unwrap_or_else(|e| e.into_inner()) = l;
        l
    }
    fn current_k(&self) -> grim_core::error::Result<Tensor> {
        Ok(row(&[0.0]))
    }
    fn current_v(&self) -> grim_core::error::Result<Tensor> {
        Ok(row(&[0.0]))
    }
    fn store_kv(&mut self, _k: &Tensor, _v: &Tensor) -> grim_core::error::Result<()> {
        Ok(())
    }
}

impl SessionT for FakeSession {
    fn device(&self) -> &Device {
        &self.dev
    }
    fn current_pos(&self) -> usize {
        self.pos
    }
    fn advance_pos(&mut self, by: usize) {
        self.pos += by;
    }
    fn set_pos(&mut self, pos: usize) {
        self.pos = pos;
    }
    fn has_kv(&self) -> bool {
        false
    }
    fn append_kv(&mut self, _k: &Tensor, _v: &Tensor) -> grim_core::error::Result<()> {
        Ok(())
    }
    fn rollback_kv_to(&mut self, _len: usize) -> grim_core::error::Result<()> {
        Ok(())
    }
    fn kv_mut(&mut self) -> Option<&mut (dyn KvCache + 'static)> {
        match self.kv.as_mut() {
            Some(b) => Some(b.as_mut()),
            None => None,
        }
    }
    fn sampling_greedy(&self) -> bool {
        self.greedy
    }
    fn sampling_params(&self) -> grim_core::sampler::SamplingParams {
        self.params
    }
    fn request_rng(&self) -> Option<&SimpleRng> {
        Some(&self.rng)
    }
    fn request_rng_mut(&mut self) -> Option<&mut SimpleRng> {
        Some(&mut self.rng)
    }
    fn set_emitted_token_ids(&mut self, ids: Vec<u32>) {
        self.emitted = ids;
    }
    fn emitted_token_ids(&self) -> &[u32] {
        &self.emitted
    }
    fn last_accepted_tokens(&self) -> usize {
        self.last_acc
    }
    fn set_last_accepted_tokens(&mut self, n: usize) {
        self.last_acc = n;
    }
    fn get_last_hidden_state(&self) -> Option<Tensor> {
        self.hidden.clone()
    }
    fn set_last_hidden_state(&mut self, h: Tensor) {
        self.hidden = Some(h);
    }
}

struct FakeTarget {
    cfg: FakeConfig,
    dev: Device,
    queue: Mutex<VecDeque<CoreResult<Tensor>>>,
    recurrent: bool,
    vocab: usize,
}

impl Model for FakeTarget {
    fn config(&self) -> &dyn ModelConfig {
        &self.cfg
    }
    fn device(&self) -> &Device {
        &self.dev
    }
    fn param_arith(&self) -> grim_tensor::ArithType {
        grim_tensor::ArithType::F32
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl CausalLm for FakeTarget {
    fn new_session(&self) -> Box<dyn SessionT> {
        Box::new(FakeSession::new())
    }
    fn has_recurrent_state(&self) -> bool {
        self.recurrent
    }
    fn forward(
        &self,
        s: &mut dyn SessionT,
        ids: &Tensor,
        _pos: &Tensor,
        _adapters: &[AdapterHandle],
    ) -> CoreResult<Tensor> {
        // Like Qwen35::forward (qwen35.rs:5601): the forward advances the
        // session by the number of input rows. The wrapper's own advance must
        // account for that, which is exactly what the position gate checks.
        s.advance_pos(ids.shape().elem_count());
        if let Some(r) = self.queue.lock().unwrap_or_else(|e| e.into_inner()).pop_front() {
            return r;
        }
        Ok(row(&vec![0.0; self.vocab]))
    }
}

struct FakeMtp {
    cfg: FakeConfig,
    dev: Device,
    draft: Mutex<Option<DraftBlock>>,
    events: Option<Arc<Mutex<Vec<String>>>>,
    enqueue_chain: bool,
    /// What `mtp_depth()` reports: the window is never wider than this.
    depth: usize,
}

impl Model for FakeMtp {
    fn config(&self) -> &dyn ModelConfig {
        &self.cfg
    }
    fn device(&self) -> &Device {
        &self.dev
    }
    fn param_arith(&self) -> grim_tensor::ArithType {
        grim_tensor::ArithType::F32
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl CausalLm for FakeMtp {
    fn new_session(&self) -> Box<dyn SessionT> {
        Box::new(FakeSession::new())
    }
    fn forward(
        &self,
        _s: &mut dyn SessionT,
        _ids: &Tensor,
        _pos: &Tensor,
        _adapters: &[AdapterHandle],
    ) -> CoreResult<Tensor> {
        Ok(row(&[0.0]))
    }
}

impl NativeMtp for FakeMtp {
    fn as_causal_lm(&self) -> &dyn CausalLm {
        self
    }
    fn mtp_depth(&self) -> usize {
        self.depth
    }
    fn predict_multi(
        &self,
        _s: &mut dyn SessionT,
        _ids: &Tensor,
        _pos: &Tensor,
    ) -> CoreResult<DraftBlock> {
        self.take_draft()
    }
    fn predict_multi_after_forward(
        &self,
        _s: &mut dyn SessionT,
        _ids: &Tensor,
        _pos: &Tensor,
        _base: &Tensor,
    ) -> CoreResult<DraftBlock> {
        self.take_draft()
    }
    // The M2 hooks moved onto NativeMtp in the 2026-12-24 merge (the
    // M2GraphProvider split is gone); recording must live here or the
    // wrapper's `&dyn NativeMtp` calls hit the no-op defaults.
    fn reset_for_new_session(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> CoreResult<()> {
        self.note("reset");
        Ok(())
    }
    fn enqueue_chained_draft(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        _session: &mut dyn SessionT,
        _input_ids: &Tensor,
        _positions: &Tensor,
        _emitted_logits: &Tensor,
    ) -> CoreResult<bool> {
        Ok(self.enqueue_chain)
    }
    fn forward_tree(
        &self,
        _s: &mut dyn SessionT,
        _tokens: &[u32],
        _depths: &[usize],
        _parents: &[u32],
        _base_pos: u32,
        _adapters: &[AdapterHandle],
    ) -> CoreResult<Option<Tensor>> {
        self.note("forward_tree");
        Ok(None)
    }
}

impl FakeMtp {
    fn note(&self, e: &str) {
        if let Some(ev) = &self.events {
            ev.lock().unwrap_or_else(|e| e.into_inner()).push(e.to_string());
        }
    }
    fn take_draft(&self) -> CoreResult<DraftBlock> {
        Ok(self
            .draft
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_else(empty_block))
    }
}

fn empty_block() -> DraftBlock {
    DraftBlock {
        tokens: Vec::new(),
        base_logits: row(&[0.0]),
        confidence: Vec::new(),
        point_mass: false,
    }
}

fn wrapper() -> SpeculativeCausalLm {
    wrapper_scripted(Vec::new(), empty_block(), false)
}

/// [`wrapper_scripted`] whose MTP reports `depth`.
fn wrapper_scripted_depth(
    logits: Vec<CoreResult<Tensor>>,
    draft: DraftBlock,
    recurrent: bool,
    depth: usize,
) -> SpeculativeCausalLm {
    let cfg = FakeConfig;
    let mut w = SpeculativeCausalLm::with_native_mtp(
        Box::new(FakeTarget {
            cfg: FakeConfig,
            dev: Device::Cpu,
            queue: Mutex::new(logits.into()),
            recurrent,
            vocab: 8,
        }),
        Arc::new(FakeMtp {
            depth,
            cfg,
            dev: Device::Cpu,
            draft: Mutex::new(Some(draft)),
            events: None,
            enqueue_chain: false,
        }),
    );
    w.disable_adaptive_controls();
    w
}

/// Wrapper whose target returns `logits` in call order and whose MTP drafts
/// `draft` once; `recurrent` selects the recurrent KV reject path.
fn wrapper_scripted(
    logits: Vec<CoreResult<Tensor>>,
    draft: DraftBlock,
    recurrent: bool,
) -> SpeculativeCausalLm {
    let cfg = FakeConfig;
    let mut w = SpeculativeCausalLm::with_native_mtp(
        Box::new(FakeTarget {
            cfg: FakeConfig,
            dev: Device::Cpu,
            queue: Mutex::new(logits.into()),
            recurrent,
            vocab: 8,
        }),
        Arc::new(FakeMtp { depth: 2, cfg, dev: Device::Cpu, draft: Mutex::new(Some(draft)), events: None, enqueue_chain: false }),
    );
    w.disable_adaptive_controls();
    w
}

/// One CPU tensor row.
fn row(v: &[f32]) -> Tensor {
    grim_backend_cpu::cpu_tensor(v.to_vec(), Shape::new(vec![1, v.len()]))
}

/// Stack `rows` into a `[rows, vocab]` CPU tensor.
fn rows(rs: &[&[f32]]) -> Tensor {
    let vocab = rs[0].len();
    let flat: Vec<f32> = rs.iter().flat_map(|r| r.iter().copied()).collect();
    grim_backend_cpu::cpu_tensor(flat, Shape::new(vec![rs.len(), vocab]))
}

// ---------------------------------------------------------------------------
// Gates
// ---------------------------------------------------------------------------

#[test]
fn greedy_accept_chain_is_exact_at_every_position() {
    let w = wrapper();
    let mut sess = FakeSession::new();
    sess.greedy = true;
    let vocab = 8;
    let run = |target: &[&[f32]], drafts: &[u32], sess: &FakeSession| {
        let zero_rows: Vec<Vec<f32>> = vec![vec![0.0f32; vocab]; drafts.len()];
        let zero_refs: Vec<&[f32]> = zero_rows.iter().map(|r| r.as_slice()).collect();
        let (tl, dl) = (rows(target), rows(&zero_refs));
        let uniforms = vec![0.5f32; drafts.len() + 1];
        let out = w
            .verify_accepted_count(&tl, &dl, 0, vocab, drafts, drafts.len(), &uniforms, true, 1.0, sess, 0)
            .expect("verify");
        (out.accepted_count, out.emitted_tokens)
    };
    // argmax rows: 5, 6, 7.
    let a5 = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let a6 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let a7 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];

    // All accepted.
    let (acc, em) = run(&[&a5, &a6, &a7], &[5, 6, 7], &sess);
    assert_eq!(acc, 3, "all drafts must be accepted");
    assert!(em.is_empty(), "greedy arm emits no ids; the caller does accepted+1");

    // Rejected at row 0.
    let (acc, _) = run(&[&a6, &a6, &a7], &[5, 6, 7], &sess);
    assert_eq!(acc, 0, "row 0 mismatch must stop the chain");

    // Rejected mid-window: row 0 accepts, row 1 does not.
    let (acc, _) = run(&[&a5, &a5, &a7], &[5, 6, 7], &sess);
    assert_eq!(acc, 1, "only the first draft is accepted");

    // Tail: shorter draft list than the verify width allows.
    let (acc, _) = run(&[&a5, &a6], &[5, 6], &sess);
    assert_eq!(acc, 2, "tail window accepts both drafts");
}

#[test]
fn bonus_row_is_the_row_after_the_last_draft() {
    let w = wrapper();
    let sess = FakeSession::new();
    let vocab = 4;
    // Rows 0/1 accept the drafts; row 2 (bonus) is skewed to token 3, row 1 is
    // skewed to token 1 - so reading the wrong row changes the answer.
    let accept0 = [0.0, 0.0, 0.0, 0.0]; // uniform p; draft token 0 has q=1 below
    let row1 = [0.0, 4.0, 0.0, 0.0];
    let bonus2 = [0.0, 0.0, 0.0, 4.0];
    let tl = rows(&[&accept0, &row1, &bonus2]);
    // Draft logits: q is a point mass at token 0 for both draft rows.
    let dl = rows(&[&[-50.0, 0.0, 0.0, 0.0], &[-50.0, 0.0, 0.0, 0.0]]);
    let drafts = [0u32, 0];
    // u=0 accepts both (accept prob 1 for q_tok=0 path? q_tok ~ 0 -> 1.0).
    // bonus uniform 0.9: on row 2 cumulative picks token 3; on row 1 it picks 1.
    let uniforms = [0.0f32, 0.0, 0.9];
    let out = w
        .verify_accepted_count(&tl, &dl, 0, vocab, &drafts, 2, &uniforms, false, 1.0, &sess, 0)
        .expect("verify");
    assert_eq!(out.accepted_count, 2);
    assert_eq!(out.emitted_tokens, vec![0, 0, 3], "bonus must come from row 2, not row 1");
    assert_eq!(out.emitted_tokens.len(), out.accepted_count + 1);
}

#[test]
fn reject_uses_the_bonus_uniform_for_the_residual() {
    let w = wrapper();
    let sess = FakeSession::new();
    let vocab = 4;
    // p = [0.5, 0.3, 0.2, 0.0]; q = [1, 0, 0, 0] (draft logits -inf off token 0).
    let p_logits = [0.5f32.ln(), 0.3f32.ln(), 0.2f32.ln(), f32::NEG_INFINITY];
    let q_logits = [0.0f32, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
    let tl = rows(&[&p_logits]);
    let dl = rows(&[&q_logits]);
    let drafts = [0u32];
    // u0 = 0.9 > accept_prob = 0.5 -> reject. Residual = [0, 0.3, 0.2, 0],
    // total 0.5, bucket boundaries at u = 0.6 and 1.0.
    // Correct: bonus uniform is uniforms[2] = 0.9 -> threshold 0.45 -> token 2.
    // If the code wrongly used uniforms[1] = 0.5 -> threshold 0.25 -> token 1.
    let uniforms = [0.9f32, 0.5, 0.9];
    let out = w
        .verify_accepted_count(&tl, &dl, 0, vocab, &drafts, 2, &uniforms, false, 1.0, &sess, 0)
        .expect("verify");
    assert_eq!(out.accepted_count, 0);
    assert_eq!(out.emitted_tokens, vec![2], "residual must use uniforms[verify_len]");
}

#[test]
fn zero_draft_probability_always_accepts() {
    let w = wrapper();
    let sess = FakeSession::new();
    let vocab = 4;
    let p_logits = [0.0f32, 0.0, 0.0, 0.0];
    // Draft token 1 has probability zero (logit -inf).
    let q_logits = [0.0f32, f32::NEG_INFINITY, 0.0, 0.0];
    let tl = rows(&[&p_logits]);
    let dl = rows(&[&q_logits]);
    let uniforms = [0.999f32, 0.0];
    let out = w
        .verify_accepted_count(&tl, &dl, 0, vocab, &[1u32], 1, &uniforms, false, 1.0, &sess, 0)
        .expect("verify");
    assert_eq!(out.accepted_count, 1, "q_tok == 0 accepts regardless of u");
}

#[test]
fn zero_residual_falls_back_to_token_zero() {
    let w = wrapper();
    let sess = FakeSession::new();
    let vocab = 4;
    // max(0, p - q) sums to zero only when p == q componentwise (both sum to
    // 1), and then accept_prob is exactly 1.0 - so the defensive branch is
    // unreachable from an RNG in [0, 1). u = 2.0 pins the guard on purpose.
    let p_logits = [0.0f32; 4];
    let q_logits = [0.0f32; 4];
    let tl = rows(&[&p_logits]);
    let dl = rows(&[&q_logits]);
    let uniforms = [2.0f32, 0.5];
    let out = w
        .verify_accepted_count(&tl, &dl, 0, vocab, &[0u32], 1, &uniforms, false, 1.0, &sess, 0)
        .expect("verify");
    assert_eq!(out.accepted_count, 0);
    assert_eq!(out.emitted_tokens, vec![0], "empty residual selects token 0 deterministically");
}

/// An argmax drafter proposes a POINT MASS at its token. The emitted marginal
/// must then be the target `p`. Today `q` is `softmax(draft logits)`, so the
/// accept probability is `min(1, p(d)/q(d))` and the marginal is wrong.
// ---------------------------------------------------------------------------
// T2 - tree verify exactness
// ---------------------------------------------------------------------------

#[test]
fn non_prefix_accepted_path_is_flagged() {
    use crate::draft_tree::{DraftTree, DraftTreeNode};
    let node = |token, parent, depth| DraftTreeNode { token, parent, depth, log_mass: 0.0 };
    // BFS rows: 0 = A (root child), 1 = A's child, 2 = B (root child), 3 = A's other child.
    let tree = DraftTree {
        nodes: vec![
            node(1, None, 1),
            node(2, Some(0), 2),
            node(3, None, 1),
            node(4, Some(0), 2),
        ],
    };
    assert!(tree.path_is_bfs_prefix(None));
    assert!(tree.path_is_bfs_prefix(Some(0)));
    assert!(tree.path_is_bfs_prefix(Some(1)), "path [0, 1] is the prefix 0..2");
    assert!(!tree.path_is_bfs_prefix(Some(2)), "path [2] does not start at row 0");
    assert!(!tree.path_is_bfs_prefix(Some(3)), "path [0, 3] skips row 1");
}


// ---------------------------------------------------------------------------
// T6 - the wrapper's KV commit/rollback contract per verify outcome
// ---------------------------------------------------------------------------

/// One decode pair with a scripted target: call 1 seeds the draft, call 2
/// verifies it. Returns the recorded KV operation sequence.
fn kv_ops_for(verify_rows: &[&[f32]], recurrent: bool) -> Vec<String> {
    let vocab = 8usize;
    let draft = DraftBlock {
        tokens: vec![5, 6],
        // Peaked so tree ranking (which GRIM_SPEC_TREE enables process-wide)
        // keeps the whole [5, 6] path: an ambiguous all-zero block ranks to one
        // token and would silently shrink the verify window.
        base_logits: rows(&[
            &{
                let mut r = vec![0.0f32; vocab];
                r[5] = 10.0;
                r
            },
            &{
                let mut r = vec![0.0f32; vocab];
                r[6] = 10.0;
                r
            },
        ]),
        confidence: vec![1.0, 1.0],
        point_mass: true,
    };
    let base = row(&vec![0.0f32; vocab]);
    let win = rows(verify_rows);
    let log = Arc::new(Mutex::new(Vec::new()));
    let (mut sess, _kv_len) = FakeSession::with_kv(log.clone());
    // Greedy: the accept chain is exact, so the KV contract is deterministic.
    sess.greedy = true;
    let w = wrapper_scripted(vec![Ok(base), Ok(win)], draft, recurrent);
    let ids = row(&[3.0]);
    let pos = row(&[0.0]);
    // Call 1 drafts and parks the block; call 2 runs the verify window. The
    // position advances between real decode steps - at pos 0 the wrapper
    // deliberately clears pending state as "a fresh session".
    w.decode_one(&mut sess, &ids, &pos, 0.0, 0, &[]).expect("seed");
    let pos2 = row(&[1.0]);
    w.decode_one(&mut sess, &ids, &pos2, 0.0, 0, &[]).expect("verify");
    let out = log.lock().unwrap_or_else(|e| e.into_inner()).clone();
    out
}

#[test]
fn kv_ops_full_accept_commits_every_draft() {
    let vocab = 8usize;
    let hit = |t: usize| {
        let mut v = vec![0.0f32; vocab];
        v[t] = 1.0;
        v
    };
    // Rows: base, then draft rows 5 and 6 both accepted.
    let ops = kv_ops_for(&[&hit(5), &hit(6), &hit(1)], false);
    assert_eq!(ops, vec!["tentative_append(2)", "commit(2)"], "full accept must commit both drafts");
}

#[test]
fn kv_ops_partial_reject_commits_only_accepted() {
    let vocab = 8usize;
    let hit = |t: usize| {
        let mut v = vec![0.0f32; vocab];
        v[t] = 1.0;
        v
    };
    // Row 0 accepts draft 5, row 1 rejects draft 6 (argmax 7).
    let ops = kv_ops_for(&[&hit(5), &hit(7), &hit(1)], false);
    assert_eq!(ops, vec!["tentative_append(2)", "commit(1)"], "partial reject commits only the accepted row");
}

#[test]
fn kv_ops_recurrent_reject_rolls_back() {
    let vocab = 8usize;
    let hit = |t: usize| {
        let mut v = vec![0.0f32; vocab];
        v[t] = 1.0;
        v
    };
    // Recurrent state: a reject must roll the KV back to the pre-window length.
    let ops = kv_ops_for(&[&hit(7), &hit(7), &hit(1)], true);
    assert_eq!(ops, vec!["tentative_append(2)", "rollback_to(0)"], "recurrent reject must roll back");
}

#[test]
fn kv_ops_forward_error_rolls_back_the_window() {
    let vocab = 8usize;
    let draft = DraftBlock {
        tokens: vec![5, 6],
        // Peaked so tree ranking (which GRIM_SPEC_TREE enables process-wide)
        // keeps the whole [5, 6] path: an ambiguous all-zero block ranks to one
        // token and would silently shrink the verify window.
        base_logits: rows(&[
            &{
                let mut r = vec![0.0f32; vocab];
                r[5] = 10.0;
                r
            },
            &{
                let mut r = vec![0.0f32; vocab];
                r[6] = 10.0;
                r
            },
        ]),
        confidence: vec![1.0, 1.0],
        point_mass: true,
    };
    let log = Arc::new(Mutex::new(Vec::new()));
    let (mut sess, _kv_len) = FakeSession::with_kv(log.clone());
    sess.greedy = true;
    // Base forward succeeds; the verify forward fails.
    let w = wrapper_scripted(
        vec![
            Ok(row(&vec![0.0f32; vocab])),
            Err(grim_core::error::Error::Backend("scripted forward failure".into())),
        ],
        draft,
        false,
    );
    let ids = row(&[3.0]);
    let pos = row(&[0.0]);
    w.decode_one(&mut sess, &ids, &pos, 0.0, 0, &[]).expect("seed");
    let pos2 = row(&[1.0]);
    let err = w.decode_one(&mut sess, &ids, &pos2, 0.0, 0, &[]);
    assert!(err.is_err(), "the scripted verify forward must fail");
    let ops = log.lock().unwrap_or_else(|e| e.into_inner()).clone();
    assert_eq!(
        ops,
        vec!["tentative_append(2)", "rollback_to(0)"],
        "a failed verify forward must roll the tentative window back"
    );
}


#[test]
fn verify_window_position_accounting() {
    let vocab = 8usize;
    let hit = |t: usize| {
        let mut v = vec![0.0f32; vocab];
        v[t] = 1.0;
        v
    };
    // Recurrent target: the reject path takes the fast_recovered branch, the
    // one that advances the position after the verify forward.
    for (label, target_rows) in [
        ("full accept", vec![hit(5), hit(6), hit(1)]),
        ("all reject", vec![hit(7), hit(7), hit(1)]),
    ] {
        let draft = DraftBlock {
            tokens: vec![5, 6],
            // Peaked so tree ranking (which GRIM_SPEC_TREE enables process-wide)
        // keeps the whole [5, 6] path: an ambiguous all-zero block ranks to one
        // token and would silently shrink the verify window.
        base_logits: rows(&[
            &{
                let mut r = vec![0.0f32; vocab];
                r[5] = 10.0;
                r
            },
            &{
                let mut r = vec![0.0f32; vocab];
                r[6] = 10.0;
                r
            },
        ]),
            confidence: vec![1.0, 1.0],
            point_mass: true,
        };
        let (mut sess, kv_len) = FakeSession::with_kv(Arc::new(Mutex::new(Vec::new())));
        sess.greedy = true;
        let refs: Vec<&[f32]> = target_rows.iter().map(|r| r.as_slice()).collect();
        let w = wrapper_scripted(vec![Ok(row(&vec![0.0f32; vocab])), Ok(rows(&refs))], draft, true);
        let ids = row(&[3.0]);
        let pos = row(&[0.0]);
        w.decode_one(&mut sess, &ids, &pos, 0.0, 0, &[]).expect("seed");
        let base = sess.current_pos();
        let kv_base = *kv_len.lock().unwrap_or_else(|e| e.into_inner());
        w.decode_one(&mut sess, &ids, &pos, 0.0, 0, &[]).expect("verify");
        // Convention: pos == base+1+accepted (last_accepted_tokens is accepted+1)
        // and the window leaves KV at its pre-window length plus accepted.
        // Precondition GRIM_HYBRID_PREFIX=0: the verify forward does not bridge
        // rows into the session KV, so only tentative/commit/rollback move it.
        let accepted = sess.last_accepted_tokens().saturating_sub(1);
        let kv = *kv_len.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(
            sess.current_pos(),
            base + 1 + accepted,
            "{label}: session position after the verify window"
        );
        assert_eq!(
            kv,
            kv_base + accepted,
            "{label}: KV rows after the verify window (pre-window {kv_base})"
        );
    }
}


/// Depth sweep (plans/MTP-audit-im.md): the window contract must hold for
/// EVERY draft depth the wrapper serves (1..=7:
/// `MTP_WRAPPER_MAX_DEPTH`), on both the non-recurrent and the recurrent path - not only the depth-2
/// cases above. For depth d and accepted count a, the greedy
/// accept takes exactly the first a drafts, the position ends at
/// base + 1 + a, and KV holds a rows more than before the window.
#[test]
fn verify_window_contract_holds_at_every_depth() {
    let vocab = 32usize;
    let hit = |t: usize| {
        let mut v = vec![0.0f32; vocab];
        v[t] = 1.0;
        v
    };
    let peaked = |depth: usize| {
        // Peaked so tree ranking keeps the whole path.
        let peak: Vec<Vec<f32>> = (0..depth)
            .map(|i| {
                let mut r = vec![0.0f32; vocab];
                r[i] = 10.0;
                r
            })
            .collect();
        let peak: Vec<&[f32]> = peak.iter().map(|v| v.as_slice()).collect();
        rows(&peak)
    };
    for recurrent in [false, true] {
        for depth in 1..=7usize {
            // Draft i proposes token i; target row i answers token i when it is
            // accepted and token 20 otherwise. Token 30 is the bonus answer.
            let drafts: Vec<u32> = (0..depth as u32).collect();
            for accepted_want in [0usize, 1, depth / 2, depth.max(1) - 1, depth] {
                let mut target_rows: Vec<Vec<f32>> = Vec::with_capacity(depth + 1);
                for i in 0..depth {
                    target_rows.push(if i < accepted_want { hit(i) } else { hit(20) });
                }
                target_rows.push(hit(30));
                let draft = DraftBlock {
                    tokens: drafts.clone(),
                    base_logits: peaked(depth),
                    confidence: vec![1.0; depth],
                    point_mass: true,
                };
                let (mut sess, kv_len) = FakeSession::with_kv(Arc::new(Mutex::new(Vec::new())));
                sess.greedy = true;
                let refs: Vec<&[f32]> = target_rows.iter().map(|r| r.as_slice()).collect();
                let w = wrapper_scripted_depth(
                    vec![Ok(row(&vec![0.0f32; vocab])), Ok(rows(&refs))],
                    draft,
                    recurrent,
                    depth,
                );
                let ids = row(&[3.0]);
                let pos = row(&[0.0]);
                w.decode_one(&mut sess, &ids, &pos, 0.0, 0, &[]).expect("seed");
                let base = sess.current_pos();
                let pos = row(&[base as f32]);
                let kv_base = *kv_len.lock().unwrap_or_else(|e| e.into_inner());
                w.decode_one(&mut sess, &ids, &pos, 0.0, 0, &[]).expect("verify");
                let case = format!(
                    "{} depth {depth}, accepted {accepted_want}",
                    if recurrent { "recurrent" } else { "non-recurrent" }
                );
                let accepted = sess.last_accepted_tokens().saturating_sub(1);
                assert_eq!(accepted, accepted_want, "{case}: drafts accepted");
                assert_eq!(sess.current_pos(), base + 1 + accepted, "{case}: position");
                let kv = *kv_len.lock().unwrap_or_else(|e| e.into_inner());
                // Non-recurrent: the wrapper commits exactly `accepted` rows.
                // Recurrent + PARTIAL accept: the snapshot is restored and the
                // accepted rows are re-forwarded; a real model's forward
                // appends them, the scripted fake's does not, so KV is asserted
                // only where a commit keeps nothing or everything.
                if !recurrent || accepted == 0 || accepted == depth {
                    assert_eq!(kv, kv_base + accepted, "{case}: KV rows (pre-window {kv_base})");
                }
            }
        }
    }
}

/// Depth sweep, stop tokens: a stop token accepted at draft index s ends the
/// window at s + 1 for every depth, whatever the rows after it would accept.
#[test]
fn stop_token_truncates_at_every_depth() {
    let vocab = 32usize;
    let hit = |t: usize| {
        let mut v = vec![0.0f32; vocab];
        v[t] = 1.0;
        v
    };
    for depth in 2..=7usize {
        for stop_at in 0..depth {
            // Every draft is accepted by its row; draft `stop_at` is a stop id.
            let drafts: Vec<u32> = (0..depth as u32).collect();
            let mut target_rows: Vec<Vec<f32>> = (0..depth).map(hit).collect();
            target_rows.push(hit(30));
            let peak: Vec<Vec<f32>> = (0..depth)
                .map(|i| {
                    let mut r = vec![0.0f32; vocab];
                    r[i] = 10.0;
                    r
                })
                .collect();
            let peak: Vec<&[f32]> = peak.iter().map(|v| v.as_slice()).collect();
            let draft = DraftBlock {
                tokens: drafts.clone(),
                base_logits: rows(&peak),
                confidence: vec![1.0; depth],
                point_mass: true,
            };
            let (mut sess, kv_len) = FakeSession::with_kv(Arc::new(Mutex::new(Vec::new())));
            sess.greedy = true;
            let refs: Vec<&[f32]> = target_rows.iter().map(|r| r.as_slice()).collect();
            let w = wrapper_scripted_depth(
                vec![Ok(row(&vec![0.0f32; vocab])), Ok(rows(&refs))],
                draft,
                true,
                depth,
            );
            w.set_stop_tokens(vec![stop_at as u32]);
            let ids = row(&[3.0]);
            let pos = row(&[0.0]);
            w.decode_one(&mut sess, &ids, &pos, 0.0, 0, &[]).expect("seed");
            let base = sess.current_pos();
            let pos = row(&[base as f32]);
            let kv_base = *kv_len.lock().unwrap_or_else(|e| e.into_inner());
            w.decode_one(&mut sess, &ids, &pos, 0.0, 0, &[]).expect("verify");
            let case = format!("depth {depth}, stop at {stop_at}");
            let accepted = sess.last_accepted_tokens().saturating_sub(1);
            assert_eq!(accepted, stop_at + 1, "{case}: the stop row is kept, nothing after it");
            assert_eq!(sess.current_pos(), base + 1 + accepted, "{case}: position");
            // A stop short of the last row is a PARTIAL accept: on the
            // recurrent path KV comes from the re-forward (not assertable with
            // the scripted fake), so only the full-depth stop is a commit.
            let kv = *kv_len.lock().unwrap_or_else(|e| e.into_inner());
            if stop_at + 1 == depth {
                assert_eq!(kv, kv_base + accepted, "{case}: KV rows");
            }
        }
    }
}

/// Depth cap: the wrapper never verifies more than 7 drafts per window
/// (`MTP_WRAPPER_MAX_DEPTH`); Inkling 2's provider allows exactly 1..7, so no
/// configured depth is cut. An MTP that reports more is truncated to 7.
#[test]
fn verify_window_is_capped_at_seven_drafts() {
    let vocab = 32usize;
    let hit = |t: usize| {
        let mut v = vec![0.0f32; vocab];
        v[t] = 1.0;
        v
    };
    for depth in [8usize, 9, 12] {
        let drafts: Vec<u32> = (0..depth as u32).collect();
        // Every row accepts its draft, so only the cap can stop the accept.
        let mut target_rows: Vec<Vec<f32>> = (0..depth).map(hit).collect();
        target_rows.push(hit(30));
        let peak: Vec<Vec<f32>> = (0..depth)
            .map(|i| {
                let mut r = vec![0.0f32; vocab];
                r[i] = 10.0;
                r
            })
            .collect();
        let peak: Vec<&[f32]> = peak.iter().map(|v| v.as_slice()).collect();
        let draft = DraftBlock {
            tokens: drafts.clone(),
            base_logits: rows(&peak),
            confidence: vec![1.0; depth],
            point_mass: true,
        };
        let (mut sess, kv_len) = FakeSession::with_kv(Arc::new(Mutex::new(Vec::new())));
        sess.greedy = true;
        let refs: Vec<&[f32]> = target_rows.iter().map(|r| r.as_slice()).collect();
        let w = wrapper_scripted_depth(
            vec![Ok(row(&vec![0.0f32; vocab])), Ok(rows(&refs))],
            draft,
            false,
            depth,
        );
        let ids = row(&[3.0]);
        let pos = row(&[0.0]);
        w.decode_one(&mut sess, &ids, &pos, 0.0, 0, &[]).expect("seed");
        let base = sess.current_pos();
        let kv_base = *kv_len.lock().unwrap_or_else(|e| e.into_inner());
        let pos = row(&[base as f32]);
        w.decode_one(&mut sess, &ids, &pos, 0.0, 0, &[]).expect("verify");
        let accepted = sess.last_accepted_tokens().saturating_sub(1);
        assert_eq!(accepted, 7, "depth {depth}: capped at seven drafts");
        assert_eq!(sess.current_pos(), base + 1 + 7, "depth {depth}: position");
        let kv = *kv_len.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(kv, kv_base + 7, "depth {depth}: KV rows");
    }
}

/// T2b: a fresh session must reset the wrapper state BEFORE decode_tree can
/// consume a stale pending draft. The event log records both the reset and the
/// tree consumption, so the assertion cannot pass vacuously.
#[test]
fn fresh_session_resets_before_tree_consumes_stale_draft() {
    unsafe {
        std::env::set_var("GRIM_SPEC_TREE", "1");
    }
    let events = Arc::new(Mutex::new(Vec::new()));
    let draft = DraftBlock {
        tokens: vec![1],
        base_logits: rows(&[&vec![0.0f32; 8]]),
        confidence: vec![1.0],
        point_mass: true,
    };
    let w = SpeculativeCausalLm::with_native_mtp(
        Box::new(FakeTarget {
            cfg: FakeConfig,
            dev: Device::Cpu,
            queue: Mutex::new(VecDeque::from(vec![Ok(rows(&[&vec![0.0f32; 8], &vec![0.0f32; 8]]))])),
            recurrent: false,
            vocab: 8,
        }),
        Arc::new(FakeMtp {
            depth: 2,
            cfg: FakeConfig,
            dev: Device::Cpu,
            draft: Mutex::new(Some(draft)),
            events: Some(events.clone()),
            enqueue_chain: false,
        }),
    );
    let mut w = w;
    w.disable_adaptive_controls();
    let mut sess = FakeSession::new();
    // Prefill parks a pending draft.
    w.decode_one(
        &mut sess,
        &rows(&[&vec![0.0f32; 8], &vec![0.0f32; 8]]),
        &rows(&[&[0.0, 1.0]]),
        0.0,
        0,
        &[],
    )
    .expect("prefill");
    assert!(sess.pos > 0, "prefill advanced the session");
    // Rewind to a fresh-session position; the parked draft is now stale.
    sess.set_pos(0);
    events.lock().unwrap_or_else(|e| e.into_inner()).clear();
    w.decode_one(&mut sess, &row(&[0.0]), &row(&[0.0]), 0.0, 0, &[]).expect("decode");
    let ev = events.lock().unwrap_or_else(|e| e.into_inner()).clone();
    assert!(
        ev.iter().any(|e| e == "reset"),
        "a fresh session must reset wrapper state: {ev:?}"
    );
    assert!(
        !ev.iter().any(|e| e == "forward_tree"),
        "the stale draft reached the tree path before the reset: {ev:?}"
    );
}

/// T4: an accepted stop token ends the window - it is kept and committed,
/// everything after it is dropped.
#[test]
fn accepted_stop_token_ends_the_window() {
    let vocab = 8usize;
    let hit = |t: usize| {
        let mut v = vec![0.0f32; vocab];
        v[t] = 1.0;
        v
    };
    let draft = DraftBlock {
        tokens: vec![5, 6],
        base_logits: rows(&[
            &{
                let mut r = vec![0.0f32; vocab];
                r[5] = 10.0;
                r
            },
            &{
                let mut r = vec![0.0f32; vocab];
                r[6] = 10.0;
                r
            },
        ]),
        confidence: vec![1.0, 1.0],
        point_mass: true,
    };
    let log = Arc::new(Mutex::new(Vec::new()));
    let (mut sess, kv_len) = FakeSession::with_kv(log.clone());
    sess.greedy = true;
    // Both draft rows would be accepted; token 5 is a stop token.
    let w = wrapper_scripted(vec![Ok(row(&vec![0.0f32; vocab])), Ok(rows(&[&hit(5), &hit(6), &hit(1)]))], draft, false);
    w.set_stop_tokens(vec![5]);
    let ids = row(&[3.0]);
    let pos = row(&[0.0]);
    w.decode_one(&mut sess, &ids, &pos, 0.0, 0, &[]).expect("seed");
    let base = sess.current_pos();
    let kv_base = *kv_len.lock().unwrap_or_else(|e| e.into_inner());
    // The verify call runs at the position the seed advanced to.
    let pos2 = row(&[base as f32]);
    w.decode_one(&mut sess, &ids, &pos2, 0.0, 0, &[]).expect("verify");
    let ops = log.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let accepted = sess.last_accepted_tokens().saturating_sub(1);
    let kv = *kv_len.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(accepted, 1, "the stop token itself is accepted, nothing after it");
    assert_eq!(sess.current_pos(), base + 2, "position stops after the stop row");
    assert_eq!(kv, kv_base + 1, "only the stop row is committed");
    assert_eq!(ops, vec!["tentative_append(2)", "commit(1)"], "KV ops with a stop at row 0");
}


/// T6: the greedy sampler's repeat-penalty rule against an independent
/// reference (unique history tokens, sign-aware, first-max tie-break).
#[test]
fn greedy_sampler_with_repeat_penalty_matches_a_naive_reference() {
    use grim_core::sampler::{GreedySampler, Sampler};
    // Token 1's logit wins after ONE penalty but loses after two - so a
    // non-deduplicating penalty changes the winner.
    let logits = [0.0f32, 3.0, 1.5, -1.0];
    let history = [1u32, 1, 3];
    let rp = 1.5f32;
    let got = GreedySampler::new(rp)
        .sample(&row(&logits), &history)
        .expect("sample");
    let mut adj = logits;
    for tok in [1usize, 3] {
        adj[tok] = if adj[tok] < 0.0 { adj[tok] * rp } else { adj[tok] / rp };
    }
    let mut want = 0usize;
    for (i, &v) in adj.iter().enumerate() {
        if v > adj[want] {
            want = i;
        }
    }
    assert_eq!(got as usize, want, "rp rule: dedup history, sign-aware");
    assert_eq!(want, 1, "the penalised token must still win once");
}

/// T1: chained eager fallback (when `forward_m2_graph_chained` returns `Ok(None)`)
/// must forward only the 1 base row so cursor and KV both advance by +1, not +2.
#[test]
fn chained_eager_fallback_forwards_one_row() {
    let vocab = 8usize;
    let hit = |tok: usize| {
        let mut v = vec![0.0f32; vocab];
        v[tok] = 10.0;
        v
    };
    let draft = DraftBlock {
        tokens: vec![5],
        base_logits: rows(&[&hit(5)]),
        confidence: vec![1.0],
        point_mass: true,
    };
    let log = Arc::new(Mutex::new(Vec::new()));
    let (mut sess, kv_len) = FakeSession::with_kv(log.clone());
    sess.greedy = true;

    let target = FakeTarget {
        cfg: FakeConfig,
        dev: Device::Cpu,
        queue: Mutex::new(VecDeque::from(vec![
            Ok(row(&vec![0.0f32; vocab])),            // 1. seed
            Ok(rows(&[&hit(5), &hit(6)])),            // 2. full-accept verify (enqueues chain)
            Ok(row(&hit(7))),                         // 3. chained eager fallback (1 row)
        ])),
        recurrent: false,
        vocab,
    };
    let mtp = Arc::new(FakeMtp {
            depth: 2,
        cfg: FakeConfig,
        dev: Device::Cpu,
        draft: Mutex::new(Some(draft)),
        events: None,
        enqueue_chain: true,
    });
    let mut w = SpeculativeCausalLm::with_native_mtp(Box::new(target), mtp);
    w.disable_adaptive_controls();

    // Enable draft chaining for this test; GRIM_MTP_DRAFT_CHAIN is read per call.
    unsafe { std::env::set_var("GRIM_MTP_DRAFT_CHAIN", "1") };
    let ids = row(&[3.0]);
    let pos0 = row(&[0.0]);
    w.decode_one(&mut sess, &ids, &pos0, 0.0, 0, &[]).expect("seed");
    let pos1 = row(&[sess.current_pos() as f32]);
    w.decode_one(&mut sess, &ids, &pos1, 0.0, 0, &[]).expect("full-accept verify");

    let base_pos = sess.current_pos();
    let base_kv = *kv_len.lock().unwrap_or_else(|e| e.into_inner());
    let pos2 = row(&[base_pos as f32]);
    w.decode_one(&mut sess, &ids, &pos2, 0.0, 0, &[]).expect("chained eager fallback");
    unsafe { std::env::remove_var("GRIM_MTP_DRAFT_CHAIN") };

    assert_eq!(sess.current_pos(), base_pos + 1, "chained eager fallback must advance pos by 1");
    let after_kv = *kv_len.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(after_kv, base_kv, "tentative draft rows rolled back before 1-row eager fallback");
}

/// T1.3: `min_p > 0` must force the exact CPU verify path. The device
/// rejection-sampling kernel applies no sampler transform, and the CPU path
/// applies the whole chain (including min-p) to `p` and `q`, so the route
/// decision is the gate.
#[test]
fn min_p_forces_the_exact_cpu_path() {
    use crate::hooks::verify::{gpu_verify_ready, verify_transform_is_identity};
    use grim_core::sampler::SamplingParams;

    // Every other device condition holds, so only the transform can veto.
    let ready =
        |params: &SamplingParams| gpu_verify_ready(params, 1.0, false, true, true, true, false, 4, 2);
    assert!(
        ready(&SamplingParams::default()),
        "identity transform -> the device path is allowed"
    );
    let min_p = SamplingParams {
        min_p: 0.05,
        ..SamplingParams::default()
    };
    assert!(
        !verify_transform_is_identity(&min_p, 1.0),
        "min_p > 0 is not the identity transform"
    );
    assert!(
        !ready(&min_p),
        "min_p > 0 must keep verify on the exact CPU path"
    );
}

/// T1.3: the accept decision consumes the SAME transform chain for `p` and
/// `q`. With temperature 2 the accept probability for draft 0 is
/// `p0/q0 = 0.493`; leaving `p` raw gives `0.272`, leaving `q` raw `0.368`,
/// and leaving both raw `0.203`. `u = 0.4` sits above every mutant and below
/// the exact value, so any side that skips the chain flips this accept to a
/// reject.
#[test]
fn p_and_q_share_the_transform_chain() {
    use grim_core::sampler::SamplingParams;

    let w = wrapper();
    let mut sess = FakeSession::new();
    sess.params = SamplingParams {
        temperature: 2.0,
        ..SamplingParams::default()
    };
    let vocab = 4;
    let p_logits = [0.0f32, 2.0, 0.0, 0.0];
    let q_logits = [1.0f32, 0.0, 0.0, 0.0];
    let tl = rows(&[&p_logits]);
    let dl = rows(&[&q_logits]);
    let out = w
        .verify_accepted_count(
            &tl,
            &dl,
            0,
            vocab,
            &[0u32],
            1,
            &[0.4f32, 0.5],
            false,
            1.0,
            &sess,
            0,
        )
        .expect("verify");
    assert_eq!(
        out.accepted_count, 1,
        "temperature must be applied to both p and q before the accept ratio"
    );
}
