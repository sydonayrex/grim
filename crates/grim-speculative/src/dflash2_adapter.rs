//! Adapter wiring a [`BlockDrafter`] into grim's exact verify lane.
//!
//! Tracks explicit counters (`proposal_syncs`, `ctx_rows_ingested`, `rollbacks`)
//! and fails closed when `GRIM_SPEC_REQUIRE_GRAPH_VERIFY=1` is requested on an
//! eager-only drafter.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use grim_core::error::{Error, Result};
use grim_core::session::SessionT;

use crate::block_drafter::{BlockDrafter, DeviceTaps, VerifyPath};
use crate::draft_backbone::DraftBlock;

/// Runtime counters for a [`DFlash2Adapter`] round.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DFlash2Counters {
    pub proposal_syncs: u64,
    pub ctx_rows_ingested: u64,
    pub rollbacks: u64,
    pub commits: u64,
}

/// Adapts a [`BlockDrafter`] to the speculative verify lane with explicit state
/// lifecycle and fail-closed graph-verify enforcement.
pub struct DFlash2Adapter {
    drafter: Arc<dyn BlockDrafter>,
    verify_path: VerifyPath,
    proposal_syncs: AtomicU64,
    ctx_rows_ingested: AtomicU64,
    rollbacks: AtomicU64,
    commits: AtomicU64,
}

impl DFlash2Adapter {
    pub fn new(drafter: Arc<dyn BlockDrafter>, verify_path: VerifyPath) -> Self {
        Self {
            drafter,
            verify_path,
            proposal_syncs: AtomicU64::new(0),
            ctx_rows_ingested: AtomicU64::new(0),
            rollbacks: AtomicU64::new(0),
            commits: AtomicU64::new(0),
        }
    }

    pub fn eager(drafter: Arc<dyn BlockDrafter>) -> Self {
        Self::new(drafter, VerifyPath::Eager)
    }

    /// Enforce `GRIM_SPEC_REQUIRE_GRAPH_VERIFY=1`: fail loudly if this adapter
    /// only supports eager verify.
    pub fn check_verify_policy(&self, require_graph_verify: bool) -> Result<()> {
        if require_graph_verify && !self.verify_path.is_graph() {
            return Err(Error::Config(format!(
                "DFlash2Adapter verify_path={} does not satisfy GRIM_SPEC_REQUIRE_GRAPH_VERIFY=1",
                self.verify_path.as_str()
            )));
        }
        Ok(())
    }

    pub fn verify_path(&self) -> VerifyPath {
        self.verify_path
    }

    pub fn drafter(&self) -> &Arc<dyn BlockDrafter> {
        &self.drafter
    }

    pub fn tap_layers(&self) -> &[usize] {
        self.drafter.tap_layers()
    }

    pub fn block_len(&self) -> usize {
        self.drafter.block_len()
    }

    pub fn ingest_context(
        &self,
        session: &mut dyn SessionT,
        taps: &DeviceTaps,
        rows: Range<usize>,
    ) -> Result<()> {
        let count = rows.len() as u64;
        self.drafter.ingest_context(session, taps, rows)?;
        self.ctx_rows_ingested.fetch_add(count, Ordering::Relaxed);
        Ok(())
    }

    /// Zero-copy GPU ingest: gather taps directly from device pointers.
    pub fn ingest_context_from_device_taps(
        &self,
        tap_ptrs: [u64; 4],
        rows: usize,
        row_offset: usize,
    ) -> Result<bool> {
        if rows == 0 {
            return Ok(true);
        }
        let used = self.drafter.ingest_context_from_device_taps(tap_ptrs, rows, row_offset)?;
        if used {
            self.ctx_rows_ingested.fetch_add(rows as u64, Ordering::Relaxed);
        }
        Ok(used)
    }

    pub fn draft(
        &self,
        session: &mut dyn SessionT,
        anchor: u32,
        depth: usize,
    ) -> Result<DraftBlock> {
        let block = self.drafter.draft(session, anchor, depth)?;
        self.proposal_syncs.fetch_add(1, Ordering::Relaxed);
        Ok(block)
    }

    pub fn commit(&self, session: &mut dyn SessionT, accepted: usize) -> Result<()> {
        self.drafter.commit(session, accepted)?;
        self.commits.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    pub fn rollback(&self, session: &mut dyn SessionT) -> Result<()> {
        self.drafter.rollback(session)?;
        self.rollbacks.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    pub fn reset(&self) {
        self.drafter.reset();
    }

    pub fn gpu_device_ordinal(&self) -> Option<usize> {
        self.drafter.gpu_device_ordinal()
    }

    pub fn gpu_stream_ptr(&self) -> Option<*mut std::ffi::c_void> {
        self.drafter.gpu_stream_ptr()
    }

    pub fn counters(&self) -> DFlash2Counters {
        DFlash2Counters {
            proposal_syncs: self.proposal_syncs.load(Ordering::Relaxed),
            ctx_rows_ingested: self.ctx_rows_ingested.load(Ordering::Relaxed),
            rollbacks: self.rollbacks.load(Ordering::Relaxed),
            commits: self.commits.load(Ordering::Relaxed),
        }
    }

    /// Mean committed/accepted ratio across completed rounds (for bench reporting).
    pub fn mean_accepted_per_step(&self) -> Option<f64> {
        let c = self.counters();
        let rounds = c.commits + c.rollbacks;
        if rounds == 0 {
            None
        } else {
            Some(c.commits as f64 / rounds as f64)
        }
    }
}

/// Borrowed reference to a target model's shared embedding table and `lm_head`.
///
/// DFlash2 checkpoints ship neither embeddings nor an `lm_head`; the drafter
/// borrows both from the target with zero weight duplication.
pub trait TargetHeadBorrow: Send + Sync {
    /// Embed a slice of token IDs into `[tokens.len() * hidden_size]`.
    fn embed_tokens(&self, tokens: &[u32]) -> Result<Vec<f32>>;
    /// GPU-only embed+norm into destination pointer on `dst_ord`. Returns Ok(true) if handled.
    fn embed_token_row_gpu(
        &self,
        _token: u32,
        _dst_ptr: u64,
        _dst_ord: usize,
        _row_index: usize,
        _dst_stream: *mut std::ffi::c_void,
    ) -> Result<bool> {
        Ok(false)
    }
    /// Compute top-`k` candidate `(token_id, logit)` pairs from a final hidden state row.
    fn lm_head_topk(&self, hidden_row: &[f32], topk: usize) -> Result<Vec<(u32, f32)>>;

    /// Run unembed on GPU and return `(logits_tensor [rows, row_stride], valid_vocab)` on device.
    fn unembed_logits_gpu(
        &self,
        _hidden_rows: &[f32],
        _rows: usize,
        _dst_stream: *mut std::ffi::c_void,
    ) -> Result<Option<(grim_tensor::Tensor, usize)>> {
        Ok(None)
    }

    fn unembed_logits_gpu_from_ptr(
        &self,
        _hidden_ptr: u64,
        _rows: usize,
        _dst_stream: *mut std::ffi::c_void,
    ) -> Result<Option<(grim_tensor::Tensor, usize)>> {
        Ok(None)
    }
    /// Batched top-`k` candidate `(token_id, logit)` pairs for `rows` hidden state rows (`[rows, hidden]`).
    fn lm_head_topk_batch(
        &self,
        hidden_rows: &[f32],
        rows: usize,
        topk: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        let stride = hidden_rows.len() / rows;
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            out.push(self.lm_head_topk(&hidden_rows[r * stride..(r + 1) * stride], topk)?);
        }
        Ok(out)
    }
}

/// [`TargetHeadBorrow`] adapter lending an [`Inkling2Loop`](grim_models_transformer::inkling2_loop::Inkling2Loop)'s
/// shared embeddings and `unembed` head to a DFlash2 drafter with zero weight copy.
pub struct Inkling2TargetHead {
    model: Arc<dyn grim_core::model::CausalLm>,
}

impl Inkling2TargetHead {
    pub fn new(model: Arc<dyn grim_core::model::CausalLm>) -> Self {
        if let Some(ink) = model
            .as_any()
            .downcast_ref::<grim_models_transformer::inkling2_loop::Inkling2Loop>()
        {
            ink.set_dflash2_taps_enabled(true);
        }
        Self { model }
    }
}

impl TargetHeadBorrow for Inkling2TargetHead {
    fn embed_tokens(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let m = self
            .model
            .as_any()
            .downcast_ref::<grim_models_transformer::inkling2_loop::Inkling2Loop>()
            .ok_or_else(|| grim_core::Error::Config("Inkling2TargetHead: target is not Inkling2Loop".into()))?;
        m.dflash2_embed_tokens(tokens)
    }

    fn embed_token_row_gpu(&self, token: u32, dst_ptr: u64, dst_ord: usize, row_index: usize, dst_stream: *mut std::ffi::c_void) -> Result<bool> {
        let m = self
            .model
            .as_any()
            .downcast_ref::<grim_models_transformer::inkling2_loop::Inkling2Loop>()
            .ok_or_else(|| grim_core::Error::Config("Inkling2TargetHead: target is not Inkling2Loop".into()))?;
        m.dflash2_embed_token_row_gpu(token, dst_ptr, dst_ord, row_index, dst_stream.cast())
    }

    fn unembed_logits_gpu(
        &self,
        hidden_rows: &[f32],
        rows: usize,
        dst_stream: *mut std::ffi::c_void,
    ) -> Result<Option<(grim_tensor::Tensor, usize)>> {
        let m = self
            .model
            .as_any()
            .downcast_ref::<grim_models_transformer::inkling2_loop::Inkling2Loop>()
            .ok_or_else(|| grim_core::Error::Config("Inkling2TargetHead: target is not Inkling2Loop".into()))?;
        Ok(Some(m.dflash2_unembed_logits_gpu(hidden_rows, rows, dst_stream.cast())?))
    }

    fn unembed_logits_gpu_from_ptr(
        &self,
        hidden_ptr: u64,
        rows: usize,
        dst_stream: *mut std::ffi::c_void,
    ) -> Result<Option<(grim_tensor::Tensor, usize)>> {
        if std::env::var("GRIM_DFLASH2_GPU_UNEMBED_PTR").as_deref() == Ok("0") {
            return Ok(None);
        }
        let m = self
            .model
            .as_any()
            .downcast_ref::<grim_models_transformer::inkling2_loop::Inkling2Loop>()
            .ok_or_else(|| grim_core::Error::Config("Inkling2TargetHead: target is not Inkling2Loop".into()))?;
        Ok(Some(m.dflash2_unembed_logits_gpu_from_ptr(hidden_ptr, rows, dst_stream.cast())?))
    }

    fn lm_head_topk(&self, hidden_row: &[f32], topk: usize) -> Result<Vec<(u32, f32)>> {
        let m = self
            .model
            .as_any()
            .downcast_ref::<grim_models_transformer::inkling2_loop::Inkling2Loop>()
            .ok_or_else(|| grim_core::Error::Config("Inkling2TargetHead: target is not Inkling2Loop".into()))?;
        m.dflash2_unembed_topk(hidden_row, topk)
    }

    fn lm_head_topk_batch(
        &self,
        hidden_rows: &[f32],
        rows: usize,
        topk: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let m = self
            .model
            .as_any()
            .downcast_ref::<grim_models_transformer::inkling2_loop::Inkling2Loop>()
            .ok_or_else(|| grim_core::Error::Config("Inkling2TargetHead: target is not Inkling2Loop".into()))?;
        m.dflash2_unembed_topk_batch(hidden_rows, rows, topk)
    }
}

/// [`BlockDrafter`] wrapper around a loaded [`grim_models_transformer::dflash::DFlash2Model`].
pub struct DFlash2ModelDrafter {
    model: std::sync::Mutex<grim_models_transformer::dflash::DFlash2Model>,
    tap_layers: Vec<usize>,
    block_len: usize,
    target_head: Option<Arc<dyn TargetHeadBorrow>>,
    draft_vocab_misses: std::sync::atomic::AtomicUsize,
}

impl DFlash2ModelDrafter {
    pub fn new(model: grim_models_transformer::dflash::DFlash2Model) -> Self {
        let tap_layers = model.cfg.target_layer_ids.clone();
        let block_len = model.cfg.block_size;
        Self {
            model: std::sync::Mutex::new(model),
            tap_layers,
            block_len,
            target_head: None,
            draft_vocab_misses: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    pub fn with_target_head(
        mut model: grim_models_transformer::dflash::DFlash2Model,
        target_head: Arc<dyn TargetHeadBorrow>,
    ) -> Self {
        let tap_layers = model.cfg.target_layer_ids.clone();
        let block_len = model.cfg.block_size;
        // Precompute mask row once at load/init ONLY when `model` already has GPU state attached
        // (avoids hardcoding ordinal 0 or attaching GPU state to CPU-only unit-test models).
        if let Some(gpu) = model.gpu.clone() {
            let mask_id = model.cfg.mask_token_id;
            if let Ok(mask_embed) = target_head.embed_tokens(&[mask_id]) {
                if model.ensure_mask_row_gpu(&gpu.device, &mask_embed).is_ok() {
                    model.mask_row_gpu_ready = true;
                }
            }
        }
        Self {
            model: std::sync::Mutex::new(model),
            tap_layers,
            block_len,
            target_head: Some(target_head),
            draft_vocab_misses: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

impl BlockDrafter for DFlash2ModelDrafter {
    fn tap_layers(&self) -> &[usize] {
        &self.tap_layers
    }

    fn block_len(&self) -> usize {
        self.block_len
    }

    fn ingest_context(
        &self,
        _session: &mut dyn SessionT,
        taps: &DeviceTaps,
        rows: Range<usize>,
    ) -> Result<()> {
        let mut m = self.model.lock().unwrap_or_else(|e| e.into_inner());
        let in_dim = m.cfg.n_taps * m.cfg.hidden_size;
        let expected = rows.len() * in_dim;
        if expected > 0 {
            if let Ok(data) = taps.hidden_taps.to_vec_f32() {
                if data.len() >= expected {
                    return if m.gpu.is_some() {
                        m.ingest_context_gpu(&data[..expected], rows.len())
                    } else {
                        m.ingest_context_cpu(&data[..expected], rows.len())
                    };
                }
            }
        }
        m.paged_kv.stage(rows.len());
        Ok(())
    }

    fn ingest_context_from_device_taps(
        &self,
        tap_ptrs: [u64; 4],
        rows: usize,
        row_offset: usize,
    ) -> Result<bool> {
        let mut m = self.model.lock().unwrap_or_else(|e| e.into_inner());
        let Some(gpu) = m.gpu.clone() else {
            return Ok(false);
        };
        m.ingest_context_gpu_from_device_taps(&gpu.device, tap_ptrs, rows, row_offset)?;
        Ok(true)
    }

    fn gpu_device_ordinal(&self) -> Option<usize> {
        let m = self.model.lock().unwrap_or_else(|e| e.into_inner());
        m.gpu.as_ref().map(|g| g.device.ordinal())
    }

    fn gpu_stream_ptr(&self) -> Option<*mut std::ffi::c_void> {
        let m = self.model.lock().unwrap_or_else(|e| e.into_inner());
        m.gpu.as_ref().map(|g| g.stream.cast())
    }

    fn draft(
        &self,
        _session: &mut dyn SessionT,
        anchor: u32,
        depth: usize,
    ) -> Result<DraftBlock> {
        let empty_logits = || {
            let storage = Arc::new(grim_backend_cpu::CpuStorage::new(
                vec![0.0f32],
                grim_tensor::Shape::new(vec![1, 1]),
                grim_tensor::DType::F32,
            )) as Arc<dyn grim_tensor::BackendStorage>;
            grim_tensor::Tensor::new(
                storage,
                grim_tensor::Shape::new(vec![1, 1]),
                grim_tensor::DType::F32,
                grim_tensor::QuantProvenance::GrimNative,
                grim_tensor::Device::Cpu,
            )
        };

        let Some(head) = &self.target_head else {
            return Ok(DraftBlock {
                tokens: Vec::new(),
                base_logits: empty_logits(),
                confidence: Vec::new(),
                point_mass: true,
            });
        };

        let steps = depth.min(self.block_len.saturating_sub(1));
        if steps == 0 {
            return Ok(DraftBlock {
                tokens: Vec::new(),
                base_logits: empty_logits(),
                confidence: Vec::new(),
                point_mass: true,
            });
        }

        let (hidden_size, mask_id, topk) = {
            let m = self.model.lock().unwrap_or_else(|e| e.into_inner());
            (m.cfg.hidden_size, m.cfg.mask_token_id, m.cfg.selector_topk)
        };
        let (hidden, hidden_dev_ptr) = {
            let mut m = self.model.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(gpu) = m.gpu.clone() {
                // Precompute mask_row once on GPU at load; then D2D-broadcast mask rows.
                if !m.mask_row_gpu_ready {
                    let mask_embed = head.embed_tokens(&[mask_id])?;
                    m.ensure_mask_row_gpu(&gpu.device, &mask_embed)?;
                    m.mask_row_gpu_ready = true;
                }
                m.broadcast_mask_rows_gpu(&gpu.device, steps)?;
                // Anchor row: GPU embed+norm direct to scratch_x row 0 (no CPU round-trip) when available.
                let x_ptr = gpu.scratch_x.device_ptr().ok_or_else(|| {
                    grim_core::Error::Config("DFlash2 scratch_x missing device_ptr".into())
                })?;
                let gpu_anchor = head
                    .embed_token_row_gpu(anchor, x_ptr, gpu.device.ordinal(), 0, gpu.stream.cast())
                    .unwrap_or(false);
                if !gpu_anchor {
                    let anchor_embed = head.embed_tokens(&[anchor])?;
                    m.prepare_draft_input_gpu(&gpu.device, &anchor_embed, steps)?;
                }
                let o_ptr = m.forward_block_gpu_device_only(&gpu.device, &[], 1 + steps)?;
                let h_dim = m.cfg.hidden_size;
                let hidden_dev_ptr = o_ptr + (h_dim * 4) as u64;
                // Skip CPU download on GPU path; fallback below will download only if needed.
                (Vec::<f32>::new(), hidden_dev_ptr)
            } else {
                let mut block_ids = Vec::with_capacity(1 + steps);
                block_ids.push(anchor);
                block_ids.resize(1 + steps, mask_id);
                let embeds = head.embed_tokens(&block_ids)?;
                (m.forward_block_with_kv_cpu(&embeds, 1 + steps)?, 0u64)
            }
        };
        if std::env::var_os("GRIM_DFLASH2_TRACE").is_some() {
            let h_ssq: f32 = hidden.iter().map(|v| v * v).sum();
            eprintln!("[dflash2-draft] anchor={anchor} steps={steps} mask_id={mask_id} h_ssq={h_ssq:.4e}");
        }

        let use_unary_only = matches!(
            std::env::var("GRIM_DFLASH2_UNARY_ONLY").ok().as_deref(),
            Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON")
        );
        // GPU path: unembed logits on GPU + top16 kernel on GPU + select on GPU => 56-byte D2H (ids+conf).
        let mut selected: Vec<(u32, f32)> = Vec::new();
        let mut used_gpu_path = false;
        let drafter_gpu_ord = {
            let m = self.model.lock().unwrap_or_else(|e| e.into_inner());
            m.gpu.as_ref().map(|g| g.device.ordinal())
        };
        if !use_unary_only {
            if let Some(gpu_ord) = drafter_gpu_ord {
                let dst_stream = { let m = self.model.lock().unwrap_or_else(|e| e.into_inner()); m.gpu.as_ref().map(|g| g.stream.cast()).unwrap_or(std::ptr::null_mut()) };
                let draft_vocab_limit: Option<usize> = std::env::var("GRIM_DFLASH2_DRAFT_VOCAB").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0);
                let miss_limit: usize = std::env::var("GRIM_DFLASH2_DRAFT_VOCAB_MISS_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
                let logits_res = if hidden_dev_ptr != 0 {
                    head.unembed_logits_gpu_from_ptr(hidden_dev_ptr, steps, dst_stream)?
                } else {
                    let batch_rows = &hidden[hidden_size..(1 + steps) * hidden_size];
                    head.unembed_logits_gpu(batch_rows, steps, dst_stream)?
                };
                if let Some((logits, valid_vocab)) = logits_res {
                    let same_ord = matches!(
                        logits.device(),
                        grim_tensor::Device::Rocm(ord) if *ord as usize == gpu_ord
                    );
                    if same_ord {
                        if let Some(logits_ptr) = logits.storage().device_ptr() {
                            let row_stride = logits.shape().dims().last().copied().unwrap_or(0);
                            let mut vv = valid_vocab;
                            if let Some(limit) = draft_vocab_limit {
                                let misses = self.draft_vocab_misses.load(std::sync::atomic::Ordering::Relaxed);
                                vv = vv.min(limit);
                                // fallback to full vocab when anchor outside draft vocab window
                                // or after repeated misses in accepted window.
                                if (anchor as usize) >= vv || misses >= miss_limit {
                                    vv = valid_vocab;
                                    if (anchor as usize) >= limit {
                                        self.draft_vocab_misses.store(misses.saturating_add(1), std::sync::atomic::Ordering::Relaxed);
                                    }
                                } else {
                                    self.draft_vocab_misses.store(0, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                            if row_stride > 0 && vv > 0 {
                                let mut m = self.model.lock().unwrap_or_else(|e| e.into_inner());
                                let batch_rows: &[f32] = &[];
                                selected = m.select_block_gpu_from_logits(
                                    logits_ptr,
                                    batch_rows,
                                    hidden_dev_ptr,
                                    steps,
                                    topk,
                                    anchor,
                                    row_stride,
                                    vv,
                                )?;
                                used_gpu_path = true;
                            }
                        }
                    }
                }
            }
        }
        if !used_gpu_path {
            let hidden_cpu = if hidden.is_empty() && hidden_dev_ptr != 0 {
                let mut out_bytes = vec![0u8; (1 + steps) * hidden_size * 4];
                grim_backend_rocm::kernels::dflash2::download_bytes_from_ptr(hidden_dev_ptr - (hidden_size * 4) as u64, &mut out_bytes)
                    .map_err(grim_core::Error::Tensor)?;
                out_bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0],b[1],b[2],b[3]])).collect::<Vec<f32>>()
            } else { hidden };
            let batch_rows = &hidden_cpu[hidden_size..(1 + steps) * hidden_size];
            let raw_cands = head.lm_head_topk_batch(batch_rows, steps, topk)?;
            let mut per_step_cands = Vec::with_capacity(steps);
            for (s, cands) in raw_cands.into_iter().enumerate() {
                if std::env::var_os("GRIM_DFLASH2_TRACE").is_some() && s == 0 {
                    let top5: Vec<(u32, f32)> = cands.iter().take(5).copied().collect();
                    eprintln!("[dflash2-draft] s=0 top5={top5:?}");
                }
                if cands.is_empty() {
                    break;
                }
                per_step_cands.push(cands);
            }
            // Rank-256 bilinear selector is the default (raw unary logits + softcapped
            // tail-LSE confidence after bilinear scoring). Set GRIM_DFLASH2_UNARY_ONLY=1
            // to force unary top-1 fallback for A/B debugging.
            selected = if use_unary_only {
                per_step_cands
                    .iter()
                    .filter_map(|c| c.first().copied())
                    .collect()
            } else {
                let mut m = self.model.lock().unwrap_or_else(|e| e.into_inner());
                if m.gpu.is_some() {
                    m.select_block_gpu(batch_rows, &per_step_cands, anchor)?
                } else {
                    m.select_block_cpu(batch_rows, &per_step_cands, anchor)?
                }
            };
        }
        let mut tokens = Vec::with_capacity(selected.len());
        let mut confidence = Vec::with_capacity(selected.len());
        for (tok, conf) in selected {
            tokens.push(tok);
            let conf = if conf.is_finite() { conf } else { 0.0 };
            confidence.push(conf);
        }
        Ok(DraftBlock {
            tokens,
            base_logits: empty_logits(),
            confidence,
            point_mass: true,
        })
    }

    fn commit(&self, _session: &mut dyn SessionT, accepted: usize) -> Result<()> {
        let mut m = self.model.lock().unwrap_or_else(|e| e.into_inner());
        m.commit_gpu(accepted)
    }

    fn rollback(&self, _session: &mut dyn SessionT) -> Result<()> {
        let mut m = self.model.lock().unwrap_or_else(|e| e.into_inner());
        m.paged_kv.rollback();
        Ok(())
    }

    fn reset(&self) {
        let mut m = self.model.lock().unwrap_or_else(|e| e.into_inner());
        m.paged_kv.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use grim_tensor::{DType, Device, QuantProvenance, Shape, Tensor};

    struct DummySession {
        pos: usize,
    }
    impl SessionT for DummySession {
        fn device(&self) -> &Device {
            &Device::Cpu
        }
        fn current_pos(&self) -> usize {
            self.pos
        }
        fn advance_pos(&mut self, n: usize) {
            self.pos += n;
        }
        fn has_kv(&self) -> bool {
            false
        }
        fn append_kv(&mut self, _k: &Tensor, _v: &Tensor) -> Result<()> {
            Ok(())
        }
        fn rollback_kv_to(&mut self, pos: usize) -> Result<()> {
            self.pos = pos;
            Ok(())
        }
    }

    struct MockDrafter {
        taps: Vec<usize>,
        block_len: usize,
        staged: Mutex<usize>,
        live: Mutex<usize>,
    }

    impl MockDrafter {
        fn new(taps: Vec<usize>, block_len: usize) -> Self {
            Self {
                taps,
                block_len,
                staged: Mutex::new(0),
                live: Mutex::new(0),
            }
        }
    }

    impl BlockDrafter for MockDrafter {
        fn tap_layers(&self) -> &[usize] {
            &self.taps
        }
        fn block_len(&self) -> usize {
            self.block_len
        }
        fn ingest_context(
            &self,
            _s: &mut dyn SessionT,
            _taps: &DeviceTaps,
            rows: Range<usize>,
        ) -> Result<()> {
            *self.staged.lock().unwrap() += rows.len();
            Ok(())
        }
        fn draft(&self, _s: &mut dyn SessionT, anchor: u32, depth: usize) -> Result<DraftBlock> {
            let n = depth.min(self.block_len.saturating_sub(1));
            let tokens: Vec<u32> = (0..n).map(|i| anchor + i as u32 + 1).collect();
            let storage = Arc::new(grim_backend_cpu::CpuStorage::new(
                vec![0.0f32],
                Shape::new(vec![1, 1]),
                DType::F32,
            )) as Arc<dyn grim_tensor::BackendStorage>;
            let base_logits = Tensor::new(
                storage,
                Shape::new(vec![1, 1]),
                DType::F32,
                QuantProvenance::GrimNative,
                Device::Cpu,
            );
            Ok(DraftBlock {
                tokens,
                base_logits,
                confidence: vec![1.0; n],
                point_mass: true,
            })
        }
        fn commit(&self, _s: &mut dyn SessionT, accepted: usize) -> Result<()> {
            let mut staged = self.staged.lock().unwrap();
            let pub_n = accepted.min(*staged);
            *self.live.lock().unwrap() += pub_n;
            *staged = 0;
            Ok(())
        }
        fn rollback(&self, _s: &mut dyn SessionT) -> Result<()> {
            *self.staged.lock().unwrap() = 0;
            Ok(())
        }
    }

    fn dummy_taps(rows: usize) -> DeviceTaps {
        let storage = Arc::new(grim_backend_cpu::CpuStorage::new(
            vec![0.0f32; rows.max(1)],
            Shape::new(vec![rows.max(1), 1]),
            DType::F32,
        )) as Arc<dyn grim_tensor::BackendStorage>;
        let t = Tensor::new(
            storage,
            Shape::new(vec![rows.max(1), 1]),
            DType::F32,
            QuantProvenance::GrimNative,
            Device::Cpu,
        );
        DeviceTaps::new(t, rows)
    }

    #[test]
    fn require_graph_verify_fails_closed_for_eager_adapter() {
        let d = Arc::new(MockDrafter::new(vec![5, 23, 41, 48], 8));
        let a = DFlash2Adapter::eager(d);
        assert!(a.check_verify_policy(false).is_ok());
        assert!(a.check_verify_policy(true).is_err());
    }

    #[test]
    fn reject_and_partial_accept_do_not_mutate_live_past_accepted() {
        let mock = Arc::new(MockDrafter::new(vec![5, 23, 41, 48], 8));
        let adapter = DFlash2Adapter::eager(mock.clone());
        let mut s = DummySession { pos: 0 };

        // Round 1: ingest 4, draft 3, rollback -> live stays 0
        adapter.ingest_context(&mut s, &dummy_taps(4), 0..4).unwrap();
        let block = adapter.draft(&mut s, 10, 3).unwrap();
        assert!(block.point_mass);
        assert_eq!(block.tokens, vec![11, 12, 13]);
        adapter.rollback(&mut s).unwrap();
        assert_eq!(*mock.live.lock().unwrap(), 0);
        assert_eq!(*mock.staged.lock().unwrap(), 0);

        // Round 2: ingest 3, draft 3, partial accept 2 -> live becomes 2
        adapter.ingest_context(&mut s, &dummy_taps(3), 0..3).unwrap();
        let _ = adapter.draft(&mut s, 20, 3).unwrap();
        adapter.commit(&mut s, 2).unwrap();
        assert_eq!(*mock.live.lock().unwrap(), 2);
        assert_eq!(*mock.staged.lock().unwrap(), 0);

        let c = adapter.counters();
        assert_eq!(c.ctx_rows_ingested, 7);
        assert_eq!(c.proposal_syncs, 2);
        assert_eq!(c.rollbacks, 1);
        assert_eq!(c.commits, 1);
    }
}
