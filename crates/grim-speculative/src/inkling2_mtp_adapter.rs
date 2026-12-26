//! `NativeMtp` adapter for `Inkling2Loop` that serves the MTP verify batch
//! through the seq=N HIP decode graph (`inkling2_run_mn_graph_step`) and drafts
//! with the folded DFlare head — `MtpProviderAdapter` plus a graph verify path.

use std::sync::Arc;

use grim_core::error::Result;
use grim_core::model::CausalLm;
use grim_core::session::SessionT;
use grim_models_transformer::{Inkling2Loop, MtpDepthProvider};
use grim_tensor::{DType, Device, QuantProvenance, Shape, Tensor};

use crate::draft_backbone::DraftBlock;
use crate::native_mtp::NativeMtp;

/// True while an `Inkling2MtpGraphAdapter` was constructed this process: the
/// decode driver must NOT allocate its own M=1 graph — both graphs' scratch
/// arenas together exceed single-GPU free VRAM and the M=n capture OOMs
/// (observed: 32 MiB hipMalloc denial at graph pool alloc).
pub fn inkling2_graph_mtp_active() -> bool {
    static ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    ACTIVE.load(std::sync::atomic::Ordering::Relaxed)
}

pub struct Inkling2MtpGraphAdapter {
    inner: Arc<Inkling2Loop>,
    /// D4: set while the LAST `forward_m2_graph` call served the window
    /// eagerly itself (the T3 per-row guard), so the wrapper treats the
    /// window as an eager fallback and normalises the commit position
    /// absolutely instead of advancing again (position overshoot).
    last_serve_eager: std::sync::atomic::AtomicBool,
    last_graph_real_seq: std::sync::atomic::AtomicUsize,
}

impl Inkling2MtpGraphAdapter {
    pub fn new(inner: Arc<Inkling2Loop>) -> Self {
        static ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        ACTIVE.store(true, std::sync::atomic::Ordering::Relaxed);
        Self {
            inner,
            last_serve_eager: std::sync::atomic::AtomicBool::new(false),
            last_graph_real_seq: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    pub fn set_last_graph_real_seq(&self, real_seq: usize) {
        self.last_graph_real_seq
            .store(real_seq, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn inner(&self) -> &Arc<Inkling2Loop> {
        &self.inner
    }
}

impl grim_core::Model for Inkling2MtpGraphAdapter {
    fn config(&self) -> &dyn grim_core::model::ModelConfig {
        self.inner.config()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn device(&self) -> &Device {
        self.inner.device()
    }
    fn param_arith(&self) -> grim_tensor::ArithType {
        self.inner.param_arith()
    }
}

impl CausalLm for Inkling2MtpGraphAdapter {
    fn new_session(&self) -> Box<dyn SessionT> {
        self.inner.new_session()
    }
    fn has_recurrent_state(&self) -> bool {
        self.inner.has_recurrent_state()
    }
    fn forward(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        adapters: &[grim_core::model::AdapterHandle],
    ) -> Result<Tensor> {
        self.inner.forward(session, input_ids, positions, adapters)
    }
}

impl NativeMtp for Inkling2MtpGraphAdapter {
    fn set_graph_real_seq(&self, real_seq: usize) {
        self.last_graph_real_seq
            .store(real_seq, std::sync::atomic::Ordering::Relaxed);
    }
    fn as_causal_lm(&self) -> &dyn CausalLm {
        self.inner.as_ref()
    }

    /// Repeat-penalty realign seam: anchor the next draft block on the token
    /// the pipeline actually committed (see `Inkling2Loop::
    /// inkling2_set_emitted_override`).
    fn realign_after_emission(&self, emitted: u32) -> Result<()> {
        self.inner.inkling2_set_emitted_override(emitted);
        Ok(())
    }

    fn mtp_depth(&self) -> usize {
        self.inner.mtp_depth()
    }

    fn predict_multi(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
    ) -> Result<DraftBlock> {
        let base_logits = self.inner.forward(session, input_ids, positions, &[])?;
        self.predict_multi_after_forward(session, input_ids, positions, &base_logits)
    }

    fn predict_multi_after_forward(
        &self,
        session: &mut dyn SessionT,
        _input_ids: &Tensor,
        _positions: &Tensor,
        base_logits: &Tensor,
    ) -> Result<DraftBlock> {
        // Greedy-only adapter: stochastic speculation without real q is not
        // lossless, so decline under sampling and let the wrapper fall back.
        if !session.sampling_greedy() {
            return Ok(empty_draft());
        }
        let tokens = self
            .inner
            .predict_mtp_tokens_after_forward(session, base_logits)?;
        if tokens.is_empty() {
            return Ok(empty_draft());
        }
        let n = tokens.len();
        // Deterministic (argmax) proposal, so the block is a point mass: its
        // `empty_logits` is a placeholder, and a tree re-rank over placeholder
        // rows would rewrite the proposal (the default-on spec-tree path did
        // exactly that, emitting `[0]`).
        Ok(DraftBlock { point_mass: true,
            tokens,
            base_logits: empty_logits(),
            confidence: vec![1.0; n],
        })
    }

    // ─── M2 graph hooks ─────────────────────────────────────────────────
    // Folded onto NativeMtp in the 2026-12-24 merge (the M2GraphProvider
    // split is gone); they were unreachable through `&dyn NativeMtp` before.

    fn rollback_m2_graph_to_accepted(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        base_pos: u32,
        accepted_tokens: usize,
    ) -> Result<bool> {
        let _ = graph_slot;
        // The wrapper's `accepted_tokens` parameter is the window's committed
        // ROW count (1 base + accepted drafts) — NOT the draft count. Adding
        // another +1 here double-counted the base row on every reject: the
        // rollback target sat one row past the frontier and the ring rebuild
        // kept a REJECTED draft row (ledger probe, 2026-12-24: reject at
        // window 51/accepted=0 rewound to 53/keep=2 instead of 52/keep=1;
        // arena drifted +1 per reject).
        let rows = accepted_tokens;
        let target = base_pos as usize + rows;
        Ok(self.inner.inkling2_rollback_mn(target, rows))
    }

    fn supports_m2_graph(&self) -> bool {
        true
    }

    fn m2_graph_served_eager(&self) -> bool {
        self.last_serve_eager
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    fn forward_m2_graph(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        session: &mut dyn SessionT,
        tokens: &[u32],
        pos: u32,
    ) -> Result<Option<Tensor>> {
        // Do not detach adopted graph arenas during decode; reuse the fixed graph slot.
        let real_seq = {
            let rs = self.last_graph_real_seq.load(std::sync::atomic::Ordering::Relaxed);
            if rs > 0 { rs } else { tokens.len().max(1) }
        };
        match self
            .inner
            .inkling2_run_mn_graph_step(session, graph_slot, tokens, pos, real_seq)
        {
            Ok(t) => {
                // A real graph serve: the session was NOT advanced by this
                // call, so the D4 eager report must be clear.
                self.last_serve_eager
                    .store(false, std::sync::atomic::Ordering::Relaxed);
                Ok(Some(t))
            }
            // Capture unavailable (VRAM, guards): fall back to eager verify.
            // Log once — a per-step retry storm would hide the root cause.
            Err(e) => {
                use std::sync::atomic::{AtomicBool, Ordering};
                static LOGGED: AtomicBool = AtomicBool::new(false);
                if !LOGGED.swap(true, Ordering::Relaxed) {
                    eprintln!("[inkling2 m=n graph: {e}; eager verify fallback]");
                }
                // Verify guard (T3): while multi-row verify is refused (the
                // default - the multi-row path is not bitwise decode-equivalent
                // and the model amplifies ulp seeds to O(1e-1)), serve the
                // window one row at a time instead of letting the caller run
                // the multi-row eager forward. Each row is a plain 1-row decode
                // forward on the state left by the previous rows, i.e. exactly
                // the chain the decode path is defined by.
                //
                // D4: this serve advances the session by 1+verify_len (one
                // forward per row, inkling2_loop.rs:7142/7237), so it MUST be
                // reported as an eager fallback - a graph-serve commit would
                // advance on top and overshoot the position.
                if inkling2_verify_guard_serves_per_row(
                    tokens.len(),
                    grim_models_transformer::decode_graph::inkling2_multi_row_verify_refused_for(
                        std::env::var("GRIM_INKLING2_PAD_REPLAY").ok().as_deref(),
                    ),
                ) {
                    self.last_serve_eager
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                    let mut rows: Vec<f32> = Vec::new();
                    let mut vocab = 0usize;
                    for r in 0..tokens.len() {
                        let ids = grim_backend_cpu::cpu_tensor(
                            vec![tokens[r] as f32],
                            Shape::new(vec![1]),
                        );
                        let posr = grim_backend_cpu::cpu_tensor(
                            vec![(pos + r as u32) as f32],
                            Shape::new(vec![1]),
                        );
                        let t = self.inner.forward(session, &ids, &posr, &[])?;
                        let v = t.to_vec_f32()?;
                        vocab = *t.shape().dims().last().unwrap_or(&v.len());
                        rows.extend_from_slice(&v);
                    }
                    let n = rows.len() / vocab.max(1);
                    return Ok(Some(grim_backend_cpu::cpu_tensor(
                        rows,
                        Shape::new(vec![n, vocab]),
                    )));
                }
                self.last_serve_eager
                    .store(false, std::sync::atomic::Ordering::Relaxed);
                Ok(None)
            }
        }
    }
}

fn empty_draft() -> DraftBlock {
    DraftBlock { point_mass: false,
        tokens: Vec::new(),
        base_logits: empty_logits(),
        confidence: Vec::new(),
    }
}

fn empty_logits() -> Tensor {
    let storage = Arc::new(grim_backend_cpu::CpuStorage::new(
        vec![0.0f32],
        Shape::new(vec![1, 1]),
        DType::F32,
    )) as Arc<dyn grim_tensor::BackendStorage>;
    Tensor::new(
        storage,
        Shape::new(vec![1, 1]),
        DType::F32,
        QuantProvenance::GrimNative,
        Device::Cpu,
    )
}

/// Pure: does the MTP per-row verify guard serve this window itself? Only a
/// multi-row window while multi-row verify is refused (the same predicate the
/// decode graph's refusal reads - `inkling2_multi_row_verify_refused_for`).
pub fn inkling2_verify_guard_serves_per_row(n_tokens: usize, refused: bool) -> bool {
    n_tokens > 1 && refused
}
