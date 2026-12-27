//! Qwen4 MTP (nextn) draft head.
//!
//! Reference: vLLM `qwen4_exp/amd/mtp.py` (the only local implementation; HF
//! ignores `mtp.*`). The draft is a one-layer Qwen4 backbone - full attention,
//! PLE forced off, hyper-connection count kept - with a fusion front-end:
//!
//! 1. `e  = fc_embedding(enorm(embed(ids)))`            `[T, H]`
//! 2. `hn = fc_hidden(hnorm(wide))` per HC stream       `[T, hc*H]`
//! 3. `x  = e.unsqueeze(-2) + hn` flattened             `[T, hc*H]`
//! 4. one QSA+MoE decoder layer on `x`
//! 5. `multi, sample = hc_head_mixer(x)` - `sample` `[T, H]` feeds the LM head,
//!    `multi` `[T, hc*H]` feeds the next draft step.
//!
//! GGUF mapping: `nextn.eh_proj` `[H, 2H]` is `concat(fc_embedding, fc_hidden)`
//! along the INPUT dimension; `nextn.hc_head_{norm,down,up}` is the final mixer
//! (no inject); `blk.<n>` holds the decoder layer itself.

use grim_backend_cpu::cpu_tensor;
use grim_core::error::{Error, Result};
use grim_core::model::{AdapterHandle, CausalLm, Model, ModelConfig};
use grim_core::session::SessionT;
use grim_nn::{Linear, RmsNorm, TensorParallelConfig, WeightSource};
use grim_tensor::{Shape, Tensor};

use crate::qwen4exp_flash_next::{
    GroupedRmsNorm, Qwen38FlashNextBlock, Qwen38FlashNextConfig, Qwen38HyperConnection,
};

/// Loaded Qwen4 MTP draft head.
pub struct Qwen4MtpHead {
    /// `nextn.enorm` - pre-fusion norm of the token embedding.
    pub enorm: RmsNorm,
    /// `nextn.hnorm` - pre-fusion RMSNorm over the whole flattened stream
    /// (vLLM `GemmRMSNorm(hidden_size * hc_count)`); the head mixer's norm is
    /// the grouped one.
    pub hnorm: GroupedRmsNorm,
    /// First half of `nextn.eh_proj` (input dim): embedding -> hidden.
    pub fc_embedding: Linear,
    /// Second half of `nextn.eh_proj`: each HC stream -> hidden.
    pub fc_hidden: Linear,
    /// `nextn.hc_head_{norm,down,up}` - final mixer to the sampling stream.
    pub mixer: Qwen38HyperConnection,
    /// The MTP decoder layer (`blk.<num_layers>`): full attention + MoE.
    pub layer: Qwen38FlashNextBlock,
    pub hc_count: usize,
    pub hidden_size: usize,
}

impl Qwen4MtpHead {
    /// Loads the MTP head from the block after the trunk.
    pub fn load(
        ws: &WeightSource<'_>,
        cfg: &Qwen38FlashNextConfig,
        tp: TensorParallelConfig,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_dim = hc * h;
        let mtp_ws = ws.scoped("blk").scoped(&cfg.num_layers.to_string());
        let nextn = mtp_ws.scoped("nextn");

        let enorm = RmsNorm::load(&nextn.scoped("enorm"), h, cfg.rms_norm_eps)?;
        let hnorm = GroupedRmsNorm::load(&nextn.scoped("hnorm"), hc, h, cfg.rms_norm_eps)?;

        // eh_proj is quantized, and splitting the INPUT dimension cuts inside
        // a row, so it cannot stay packed: dequantize once (32 MB at H=2048)
        // and build the two H x H halves.
        let eh = nextn.get([h, 2 * h], "eh_proj.weight")?.to_vec_f32()?;
        let (mut w_e, mut w_h) = (Vec::with_capacity(h * h), Vec::with_capacity(h * h));
        for row in 0..h {
            w_e.extend_from_slice(&eh[row * 2 * h..row * 2 * h + h]);
            w_h.extend_from_slice(&eh[row * 2 * h + h..(row + 1) * 2 * h]);
        }
        let w_e_t = cpu_tensor(w_e, Shape::new(vec![h, h]));
        let w_h_t = cpu_tensor(w_h, Shape::new(vec![h, h]));
        let (w_e_dev, w_h_dev) = if ws.device().is_cpu() {
            (w_e_t, w_h_t)
        } else {
            (
                grim_nn::modules::move_to_device(&w_e_t, &ws.device())?,
                grim_nn::modules::move_to_device(&w_h_t, &ws.device())?,
            )
        };
        let fc_embedding = Linear::from_tensor(w_e_dev, None);
        let fc_hidden = Linear::from_tensor(w_h_dev, None);

        let mixer = Qwen38HyperConnection {
            hc_norm: GroupedRmsNorm::load(
                &nextn.scoped("hc_head_norm"),
                hc,
                h,
                cfg.rms_norm_eps,
            )?,
            input_mix_down: Linear::load_shape(
                &nextn.scoped("hc_head_down"),
                [hc_dim, cfg.hc_lowrank],
            )?,
            input_mix_up: Linear::load_shape(
                &nextn.scoped("hc_head_up"),
                [cfg.hc_lowrank, hc_dim],
            )?,
            block_inject: None,
        };

        let layer = Qwen38FlashNextBlock::load(&mtp_ws, cfg, cfg.num_layers, tp)?;

        Ok(Self {
            enorm,
            hnorm,
            fc_embedding,
            fc_hidden,
            mixer,
            layer,
            hc_count: hc,
            hidden_size: h,
        })
    }

    /// Fusion front-end: builds the draft decoder input `[T, hc*H]`.
    pub fn fuse(&self, token_embedding: &Tensor, wide_hidden: &Tensor) -> Result<Tensor> {
        let h = self.hidden_size;
        let hc = self.hc_count;
        let rows = token_embedding.shape().elem_count() / h;

        let e = self.fc_embedding.forward(&self.enorm.forward(token_embedding)?)?;
        // fc_hidden is shared across HC streams (H -> H per stream), so it runs
        // on the flattened [T*hc, H] view, not on the concatenated row.
        let hn = self.hnorm.forward(wide_hidden)?;
        let hn = crate::block::reshaped_view(&hn, &Shape::new(vec![rows * hc, h]))?;
        let hn = self.fc_hidden.forward(&hn)?;
        let hn = crate::block::reshaped_view(&hn, &Shape::new(vec![rows, hc * h]))?;

        if let Some(ord) = token_embedding.device().ordinal() {
            if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                let (storage, _handle) = rocm.qwen4_mtp_broadcast_add(
                    e.storage().as_ref(),
                    hn.storage().as_ref(),
                    rows,
                    hc,
                    h,
                )?;
                return Ok(Tensor::new(
                    std::sync::Arc::from(storage),
                    Shape::new(vec![rows, hc * h]),
                    grim_tensor::DType::F32,
                    e.provenance().clone(),
                    token_embedding.device().clone(),
                ));
            }
        }

        count_draft_host_copy(token_embedding.device().is_cpu());
        let e_v = e.to_vec_f32()?;
        let hn_v = hn.to_vec_f32()?;
        let mut out = vec![0.0f32; rows * hc * h];
        for t in 0..rows {
            for c in 0..hc {
                let dst = (t * hc + c) * h;
                let src = (t * hc + c) * h;
                for i in 0..h {
                    out[dst + i] = e_v[t * h + i] + hn_v[src + i];
                }
            }
        }
        let out_cpu = cpu_tensor(out, Shape::new(vec![rows, hc * h]));
        if token_embedding.device().is_cpu() {
            Ok(out_cpu)
        } else {
            Ok(grim_nn::modules::move_to_device(
                &out_cpu,
                token_embedding.device(),
            )?)
        }
    }

    /// Runs one draft step: fuse, decode through the MTP layer, then split the
    /// dual outputs with the `hc_head` mixer.
    ///
    /// Returns `(sample, multi)`: `sample` `[T, H]` goes to the LM head and
    /// `multi` `[T, hc*H]` (the pre-mixer stream) feeds the next draft step.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_step(
        &self,
        token_embedding: &Tensor,
        wide_hidden: &Tensor,
        positions: &[u32],
        cfg: &Qwen38FlashNextConfig,
        gdn_cache: &mut crate::qwen4exp_gdn::Qwen38GdnCache,
        qsa_keys: &mut Vec<f32>,
        kv_k: &mut Vec<f32>,
        kv_v: &mut Vec<f32>,
        dev_kv: Option<&mut Option<crate::qwen4exp_flash_next::Qwen38DevKvArena>>,
    ) -> Result<(Tensor, Tensor)> {
        let x = self.fuse(token_embedding, wide_hidden)?;
        let multi = self.layer.forward_with_dev_gdn(
            &x,
            positions,
            None,
            cfg,
            gdn_cache,
            None,
            None,
            qsa_keys,
            kv_k,
            kv_v,
            dev_kv,
        )?;
        // The head mixer has no inject: `combine_and_mix` is the mixed stream.
        let sample = self.mixer.prepare(&multi, cfg)?.1;
        Ok((sample, multi))
    }
}

/// Pre-draft state of the draft head's dedicated slot (index `cfg.num_layers`
/// in the session's per-layer vectors), recorded so a draft whose frontier did
/// not advance can be dropped before the next one runs. Without it the slot's
/// KV/QSA history grows monotonically and rejected rows condition later drafts.
#[derive(Debug, Clone, Default)]
pub struct DraftStepMark {
    pub qsa_len: usize,
    pub k_len: usize,
    pub v_len: usize,
    pub dev_len: Option<usize>,
    pub pool_appended: Option<usize>,
    pub cache: Option<crate::qwen4exp_gdn::Qwen38GdnCache>,
}

#[derive(Debug, Clone, Default)]
pub struct DraftSlotMark {
    /// Position the marked draft ran at (`current_pos - 1` at draft time).
    pub pos: u32,
    pub qsa_len: usize,
    pub k_len: usize,
    pub v_len: usize,
    /// Device KV arena length, when the slot has one.
    pub dev_len: Option<usize>,
    /// QSA device pool appended count, when present.
    pub pool_appended: Option<usize>,
    /// Recurrent (conv + delta-rule) state before the draft.
    pub cache: Option<crate::qwen4exp_gdn::Qwen38GdnCache>,
    /// Post-step marks after each emitted draft (one per emitted token, at most
    /// `steps`) so partial accepts (`1 <= advanced < depth`) restore the exact
    /// committed draft-slot state.
    pub steps: Vec<DraftStepMark>,
}

/// Counts host round-trips of draft-path tensors on device runs (`0` on the D2D route).
pub static QWEN4_MTP_DRAFT_HOST_COPIES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

fn count_draft_host_copy(device_is_cpu: bool) {
    if !device_is_cpu {
        QWEN4_MTP_DRAFT_HOST_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Truncate draft-slot KV/QSA caches and restore the recurrent state to a marked
/// snapshot. Only shrinks lengths; the device arena length and pool counter are
/// restored alongside the host mirrors.
fn apply_draft_slot_snapshot(
    state: &mut crate::qwen4exp_flash_next::Qwen38GdnSession,
    slot: usize,
    qsa_len: usize,
    k_len: usize,
    v_len: usize,
    dev_len: Option<usize>,
    pool_appended: Option<usize>,
    cache: Option<crate::qwen4exp_gdn::Qwen38GdnCache>,
) {
    state.qsa_keys[slot].truncate(qsa_len);
    state.kv_k[slot].truncate(k_len);
    state.kv_v[slot].truncate(v_len);
    if let Some(c) = cache {
        state.caches[slot] = c;
    }
    if let Some(arena) = state.dev_kv.get_mut(slot).and_then(|a| a.as_mut()) {
        if let Some(l) = dev_len {
            if l <= arena.len {
                arena.len = l;
                if let (Some(ord), Some(len_r)) = (
                    arena.len_dev.device().ordinal(),
                    arena
                        .len_dev
                        .storage()
                        .as_any()
                        .downcast_ref::<grim_backend_rocm::RocmStorage>(),
                ) {
                    if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                        let _ = rocm.write_i32_scalar(len_r, l as i32);
                    }
                }
            }
        }
        if let Some(app) = pool_appended {
            if let Some(pool) = arena.idx_pool.as_mut() {
                if app <= pool.appended {
                    pool.appended = app;
                }
            }
        }
    }
}

/// `MtpDepthProvider` adapter over [`Qwen4MtpHead`] for the speculative path.
///
/// The draft layer keeps its own K/V history and QSA keys in the session,
/// indexed by a dedicated slot after the trunk (`num_layers`), so each draft
/// step sees the whole draft context.
pub struct Qwen4MtpProvider {
    /// The trunk this draft extends. Owning it is what lets the provider
    /// satisfy `MtpProviderAdapter`'s `CausalLm + MtpDepthProvider` bound
    /// and reuse the trunk's `tok_embeddings` + `output` (`lm_head`) with
    /// zero duplicate VRAM allocation.
    pub base: std::sync::Arc<crate::qwen4exp_flash_next::Qwen38FlashNext>,
    pub head: Qwen4MtpHead,
    pub cfg: Qwen38FlashNextConfig,
    /// Draft depth decided at load time (never re-read from the environment:
    /// the caller may clear `GRIM_FLASH_MTP` after loading).
    pub depth: usize,
    /// Per draft row top-1 softmax probability from the last prediction call.
    pub last_confidence: std::sync::Arc<std::sync::Mutex<Vec<f32>>>,
}

/// Kill-switch semantics for the Qwen4 MTP draft: DEFAULT ON.
/// `GRIM_FLASH_MTP` set to `0`, `false` or `off` (trimmed, case-insensitive)
/// is the only way to disable; unset keeps the draft loaded.
pub fn flash_mtp_gate(flash: Option<&str>) -> bool {
    !matches!(
        flash.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off")
    )
}

pub fn flash_mtp_gate_env() -> bool {
    flash_mtp_gate(std::env::var("GRIM_FLASH_MTP").ok().as_deref())
}

fn mtp_min_conf() -> f32 {
    std::env::var("GRIM_MTP_MIN_CONF")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.65)
}

impl Qwen4MtpProvider {
    /// Loads unless the `GRIM_FLASH_MTP` kill-switch is explicitly off.
    pub fn maybe_load(
        ws: &WeightSource<'_>,
        cfg: &Qwen38FlashNextConfig,
        tp: TensorParallelConfig,
        base: std::sync::Arc<crate::qwen4exp_flash_next::Qwen38FlashNext>,
    ) -> Result<Option<Self>> {
        if !flash_mtp_gate_env() {
            return Ok(None);
        }
        Self::load(ws, cfg, tp, base).map(Some)
    }

    /// Number of draft rows the confidence policy emits: the first draft is
    /// always emitted, subsequent rows require `>= GRIM_MTP_MIN_CONF`.
    pub fn effective_depth(rows: usize, conf: &[f32]) -> usize {
        if rows == 0 {
            return 0;
        }
        let min_conf = mtp_min_conf();
        1 + conf
            .iter()
            .skip(1)
            .take(rows - 1)
            .take_while(|&&c| c >= min_conf)
            .count()
    }

    /// Loads the MTP head, reusing the trunk's embedding and LM head (zero duplicate VRAM).
    pub fn load(
        ws: &WeightSource<'_>,
        cfg: &Qwen38FlashNextConfig,
        tp: TensorParallelConfig,
        base: std::sync::Arc<crate::qwen4exp_flash_next::Qwen38FlashNext>,
    ) -> Result<Self> {
        if base.device() != &ws.device() {
            return Err(Error::Config(format!(
                "Qwen4 MTP: trunk is on {:?} but the head weights come from {:?}",
                base.device(),
                ws.device()
            )));
        }
        let head = Qwen4MtpHead::load(ws, cfg, tp)?;
        let depth = qwen4_mtp_depth(cfg.nextn_layers, flash_mtp_gate_env());
        Ok(Self {
            base,
            head,
            cfg: cfg.clone(),
            depth,
            last_confidence: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
        })
    }
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Draft depth the Qwen4 MTP head serves.
///
/// Zero unless `GRIM_FLASH_MTP` is on (default on, kill-switch off), otherwise
/// the explicit `GRIM_MTP_DEPTH`/`GRIM_MTP_DRAFT_ITERS` override or depth 2,
/// clamped to [`crate::native_mtp::MTP_MAX_DRAFT_DEPTH`].
fn qwen4_mtp_depth(nextn_layers: usize, flash_mtp: bool) -> usize {
    if !flash_mtp || nextn_layers == 0 {
        return 0;
    }
    let env_depth = std::env::var("GRIM_MTP_DEPTH")
        .ok()
        .or_else(|| std::env::var("GRIM_MTP_DRAFT_ITERS").ok())
        .and_then(|v| v.trim().parse::<usize>().ok());
    match env_depth {
        Some(d) => d.clamp(1, crate::native_mtp::MTP_MAX_DRAFT_DEPTH),
        None => 2.min(crate::native_mtp::MTP_MAX_DRAFT_DEPTH),
    }
}

/// Prefill draft-step failures since process start.
///
/// Each one means the drafter declined to seed its KV from the prompt for
/// that request. The trunk stream is unaffected, but every later draft runs
/// without prompt context until the next successful seed. Exposed so the
/// fault-injection gate can assert the decline was counted, not silently
/// dropped.
pub static QWEN4_PREFILL_DRAFT_DECLINES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Handles a failed prefill draft step without poisoning the drafter.
///
/// A failed step may already have appended KV/QSA rows and advanced the GDN
/// cache; keeping them would condition every later draft on a half-written
/// context. Clear the draft slot back to its virgin state, count the decline,
/// and log the first one only.
fn decline_prefill_draft(
    state: &mut crate::qwen4exp_flash_next::Qwen38GdnSession,
    slot: usize,
    error: &Error,
) {
    if let Some(k) = state.kv_k.get_mut(slot) {
        k.clear();
    }
    if let Some(v) = state.kv_v.get_mut(slot) {
        v.clear();
    }
    if let Some(q) = state.qsa_keys.get_mut(slot) {
        q.clear();
    }
    if let Some(c) = state.caches.get_mut(slot) {
        *c = Default::default();
    }
    let n = QWEN4_PREFILL_DRAFT_DECLINES
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        + 1;
    if n == 1 {
        eprintln!("[qwen4-mtp] prefill draft step failed; MTP seed declined: {error}");
    }
}

impl Model for Qwen4MtpProvider {
    fn config(&self) -> &dyn ModelConfig {
        self.base.config()
    }
    fn device(&self) -> &grim_tensor::Device {
        self.base.device()
    }
    fn param_arith(&self) -> grim_tensor::ArithType {
        self.base.param_arith()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl CausalLm for Qwen4MtpProvider {
    fn new_session(&self) -> Box<dyn SessionT> {
        self.base.new_session()
    }
    fn forward(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        adapters: &[AdapterHandle],
    ) -> Result<Tensor> {
        let logits = self.base.forward(session, input_ids, positions, adapters)?;
        let seq_len = input_ids.shape().elem_count();
        // Prefill blk.40's QSA KV cache on (ids[1..T], wide[0..T-1], pos[0..T-1])
        // so subsequent draft steps have the full prompt context.
        // GRIM_QWEN4_SKIP_DRAFT_PREFILL=1: parity diagnostic - skip it entirely
        // (draft quality degrades; the trunk stream must still match a plain
        // decode if this prefill is what corrupts it).
        if seq_len > 1 && !matches!(
            std::env::var("GRIM_QWEN4_SKIP_DRAFT_PREFILL").as_deref(),
            Ok("1" | "true" | "on")
        ) {
            if let Some(wide) = session.get_last_wide_hidden_state() {
                let hc_dim = self.cfg.hc_count * self.cfg.hidden_size;
                let wide_rows = wide.shape().elem_count() / hc_dim.max(1);
                if wide_rows == seq_len {
                    let ids_u32 = input_ids.to_vec_u32()?;
                    let pos_u32 = positions.to_vec_u32()?;
                    let pre_len = seq_len - 1;
                    let embed_pre = self.base.embed_token_ids(&ids_u32[1..seq_len])?;
                    let wide_v = wide.to_vec_f32()?;
                    let wide_pre_cpu = cpu_tensor(
                        wide_v[..pre_len * hc_dim].to_vec(),
                        Shape::new(vec![pre_len, hc_dim]),
                    );
                    let wide_pre = if self.base.device().is_cpu() {
                        wide_pre_cpu
                    } else {
                        grim_nn::modules::move_to_device(&wide_pre_cpu, self.base.device())?
                    };
                    let mut state: crate::qwen4exp_flash_next::Qwen38GdnSession = match session
                        .model_state_mut()
                        .and_then(|s| s.downcast_mut())
                    {
                        Some(s) => std::mem::take(s),
                        None => Default::default(),
                    };
                    let slot = self.cfg.num_layers;
                    if state.kv_k.len() <= slot {
                        state.kv_k.resize(slot + 1, Vec::new());
                        state.kv_v.resize(slot + 1, Vec::new());
                        state.qsa_keys.resize(slot + 1, Vec::new());
                        state.caches.resize(slot + 1, Default::default());
                        state.dev_kv.resize(slot + 1, None);
                    }
                    let draft_seed = self.head.draft_step(
                        &embed_pre,
                        &wide_pre,
                        &pos_u32[..pre_len],
                        &self.cfg,
                        &mut state.caches[slot],
                        &mut state.qsa_keys[slot],
                        &mut state.kv_k[slot],
                        &mut state.kv_v[slot],
                        state.dev_kv.get_mut(slot),
                    );
                    if let Err(e) = draft_seed {
                        // Declining the seed must not fail the trunk stream,
                        // but it must be visible and must not leave partial
                        // draft rows behind.
                        decline_prefill_draft(&mut state, slot, &e);
                    }
                    // The seed advanced the slot to the prompt frontier: any
                    // mark from an earlier request is meaningless.
                    state.draft_slot_mark = None;
                    session.set_model_state(Box::new(state));
                }
            }
        }
        Ok(logits)
    }
    fn has_recurrent_state(&self) -> bool {
        self.base.has_recurrent_state()
    }
    fn num_layers_hint(&self) -> Option<usize> {
        self.base.num_layers_hint()
    }
    fn prepare_session(&self, session: &mut dyn SessionT) {
        self.base.prepare_session(session)
    }
    fn arch_hyperparams(&self) -> Option<grim_core::hyperparams::ArchHyperparameters> {
        self.base.arch_hyperparams()
    }
    fn hidden_size_hint(&self) -> Option<usize> {
        self.base.hidden_size_hint()
    }
}

impl Qwen4MtpProvider {
    /// Eager rollback of the draft slot after a verify window: shrink the
    /// draft KV/QSA/recurrent state back to `accepted_tokens` committed rows.
    /// Returns `true` when a mark was consumed and state was restored.
    pub fn rollback_draft_slot_to_accepted(
        &self,
        session: &mut dyn SessionT,
        base_pos: u32,
        accepted_tokens: usize,
    ) -> Result<bool> {
        let Some(state) = session
            .model_state_mut()
            .and_then(|s| s.downcast_mut::<crate::qwen4exp_flash_next::Qwen38GdnSession>())
        else {
            return Ok(false);
        };
        if !state
            .draft_slot_mark
            .as_ref()
            .map(|m| m.pos.saturating_add(1) == base_pos)
            .unwrap_or(false)
        {
            return Ok(false);
        }
        let slot = self.cfg.num_layers;
        let accepted = accepted_tokens.min(self.depth.max(1));
        // Validate before consuming the mark: a too-large accepted count must
        // leave the mark intact for the caller's next rollback attempt.
        if accepted > 0
            && !state
                .draft_slot_mark
                .as_ref()
                .map(|m| m.steps.len() >= accepted)
                .unwrap_or(false)
        {
            return Ok(false);
        }
        let mark = state.draft_slot_mark.take().expect("checked above");
        let (qsa_len, k_len, v_len, dev_len, pool_appended, cache) = if accepted == 0 {
            (
                mark.qsa_len,
                mark.k_len,
                mark.v_len,
                mark.dev_len,
                mark.pool_appended,
                mark.cache,
            )
        } else if let Some(sm) = mark.steps.get(accepted - 1) {
            (
                sm.qsa_len,
                sm.k_len,
                sm.v_len,
                sm.dev_len,
                sm.pool_appended,
                sm.cache.clone(),
            )
        } else {
            return Ok(false);
        };
        apply_draft_slot_snapshot(
            state, slot, qsa_len, k_len, v_len, dev_len, pool_appended, cache,
        );
        Ok(true)
    }
}

impl crate::native_mtp::MtpDepthProvider for Qwen4MtpProvider {
    fn mtp_depth(&self) -> usize {
        // Decided at load: default-on with `GRIM_FLASH_MTP=0` kill switch; capped at the hard max.
        self.depth
    }

    fn last_draft_confidence(&self) -> Vec<f32> {
        self.last_confidence
            .lock()
            .map(|c| c.clone())
            .unwrap_or_default()
    }

    fn predict_mtp_tokens(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
    ) -> Result<Vec<u32>> {
        let base_logits = self.base.forward(session, input_ids, positions, &[])?;
        self.predict_mtp_tokens_after_forward(session, &base_logits)
    }

    fn predict_mtp_tokens_after_forward(
        &self,
        session: &mut dyn SessionT,
        base_logits: &Tensor,
    ) -> Result<Vec<u32>> {
        let vocab = self.cfg.vocab_size;
        let next_id = if !base_logits.device().is_cpu()
            && crate::qwen4exp_flash_next::qwen4_device_argmax_enabled()
        {
            crate::qwen4exp_flash_next::argmax_last_row_on_device(base_logits)?
        } else {
            let logits = base_logits.to_vec_f32()?;
            if logits.len() < vocab {
                return Err(Error::Session(format!(
                    "MTP draft: base logits hold {} values, need {vocab}",
                    logits.len()
                )));
            }
            argmax(&logits[logits.len() - vocab..]) as u32
        };

        let wide = session
            .get_last_wide_hidden_state()
            .ok_or_else(|| Error::Session("MTP draft: no wide hidden state; run the base forward first".into()))?;
        let hc_dim = self.cfg.hc_count * self.cfg.hidden_size;
        let rows = wide.shape().elem_count() / hc_dim.max(1);
        let wide_last = if rows > 1 {
            if let Some(rocm) = wide
                .device()
                .ordinal()
                .and_then(grim_backend_rocm::RocmDevice::shared_if_alive)
            {
                let (storage, _handle) =
                    rocm.slice_rows_f32(wide.storage().as_ref(), rows - 1, 1, hc_dim)?;
                Tensor::new(
                    std::sync::Arc::from(storage),
                    Shape::new(vec![1, hc_dim]),
                    grim_tensor::DType::F32,
                    wide.provenance().clone(),
                    wide.device().clone(),
                )
            } else {
                count_draft_host_copy(wide.device().is_cpu());
                let v = wide.to_vec_f32()?;
                let t = cpu_tensor(
                    v[(rows - 1) * hc_dim..].to_vec(),
                    Shape::new(vec![1, hc_dim]),
                );
                if self.base.device().is_cpu() {
                    t
                } else {
                    grim_nn::modules::move_to_device(&t, self.base.device())?
                }
            }
        } else {
            wide
        };

        let mut state: crate::qwen4exp_flash_next::Qwen38GdnSession = match session
            .model_state_mut()
            .and_then(|s| s.downcast_mut())
        {
            Some(s) => std::mem::take(s),
            None => Default::default(),
        };
        // Dedicated draft slot after the trunk layers.
        let slot = self.cfg.num_layers;
        if state.kv_k.len() <= slot {
            state.kv_k.resize(slot + 1, Vec::new());
            state.kv_v.resize(slot + 1, Vec::new());
            state.qsa_keys.resize(slot + 1, Vec::new());
            state.caches.resize(slot + 1, Default::default());
            state.dev_kv.resize(slot + 1, None);
        }
        let pos = session.current_pos().saturating_sub(1) as u32;

        // A marked draft whose frontier did not advance (or only partially advanced
        // when depth > 1) left uncommitted draft rows in the draft slot: truncate
        // the rejected tail so future drafts are never conditioned on rejected tokens.
        if let Some(mark) = state.draft_slot_mark.take() {
            let advanced = pos.saturating_sub(mark.pos) as usize;
            if mark.pos == pos {
                state.qsa_keys[slot].truncate(mark.qsa_len);
                state.kv_k[slot].truncate(mark.k_len);
                state.kv_v[slot].truncate(mark.v_len);
                if let Some(c) = mark.cache {
                    state.caches[slot] = c;
                }
                if let Some(arena) = state.dev_kv.get_mut(slot).and_then(|a| a.as_mut()) {
                    if let Some(l) = mark.dev_len {
                        arena.len = l;
                        if let (Some(ord), Some(len_r)) = (
                            arena.len_dev.device().ordinal(),
                            arena
                                .len_dev
                                .storage()
                                .as_any()
                                .downcast_ref::<grim_backend_rocm::RocmStorage>(),
                        ) {
                            if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                                let _ = rocm.write_i32_scalar(len_r, l as i32);
                            }
                        }
                    }
                    if let Some(app) = mark.pool_appended {
                        if let Some(pool) = arena.idx_pool.as_mut() {
                            pool.appended = app;
                        }
                    }
                }
                if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                    eprintln!("[qwen4-mtp-trunc] pos={pos} dropped an uncommitted draft row");
                }
            } else if advanced < self.depth {
                // Multi-step draft partially accepted: restore the exact draft-slot
                // state right after the `advanced` committed rows.
                if let Some(sm) = mark.steps.get(advanced - 1) {
                    state.qsa_keys[slot].truncate(sm.qsa_len);
                    state.kv_k[slot].truncate(sm.k_len);
                    state.kv_v[slot].truncate(sm.v_len);
                    if let Some(c) = sm.cache.clone() {
                        state.caches[slot] = c;
                    }
                    if let Some(arena) = state.dev_kv.get_mut(slot).and_then(|a| a.as_mut()) {
                        if let Some(target_len) = sm.dev_len {
                            if target_len < arena.len {
                                arena.len = target_len;
                                if let (Some(ord), Some(len_r)) = (
                                    arena.len_dev.device().ordinal(),
                                    arena
                                        .len_dev
                                        .storage()
                                        .as_any()
                                        .downcast_ref::<grim_backend_rocm::RocmStorage>(),
                                ) {
                                    if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                                        let _ = rocm.write_i32_scalar(len_r, target_len as i32);
                                    }
                                }
                            }
                        }
                        if let Some(target_app) = sm.pool_appended {
                            if let Some(pool) = arena.idx_pool.as_mut() {
                                if target_app < pool.appended {
                                    pool.appended = target_app;
                                }
                            }
                        }
                    }
                } else if let Some(arena) = state.dev_kv.get_mut(slot).and_then(|a| a.as_mut()) {
                    if let Some(base_len) = mark.dev_len {
                        let target_len = (base_len + advanced).min(arena.len);
                        if target_len < arena.len {
                            arena.len = target_len;
                            if let (Some(ord), Some(len_r)) = (
                                arena.len_dev.device().ordinal(),
                                arena
                                    .len_dev
                                    .storage()
                                    .as_any()
                                    .downcast_ref::<grim_backend_rocm::RocmStorage>(),
                            ) {
                                if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                                    let _ = rocm.write_i32_scalar(len_r, target_len as i32);
                                }
                            }
                        }
                    }
                    if let Some(base_app) = mark.pool_appended {
                        if let Some(pool) = arena.idx_pool.as_mut() {
                            let target_app = (base_app + advanced).min(pool.appended);
                            pool.appended = target_app;
                        }
                    }
                }
            }
        }
        let mut mark = DraftSlotMark {
            pos,
            qsa_len: state.qsa_keys[slot].len(),
            k_len: state.kv_k[slot].len(),
            v_len: state.kv_v[slot].len(),
            dev_len: state.dev_kv.get(slot).and_then(|a| a.as_ref()).map(|a| a.len),
            pool_appended: state
                .dev_kv
                .get(slot)
                .and_then(|a| a.as_ref())
                .and_then(|a| a.idx_pool.as_ref())
                .map(|p| p.appended),
            cache: Some(state.caches[slot].clone()),
            steps: Vec::new(),
        };

        let steps = self.depth.max(1);
        let mut drafts = Vec::with_capacity(steps);
        let mut cur_tok = next_id;
        let mut cur_wide = wide_last;
        let mut step_err: Option<Error> = None;
        if let Ok(mut c) = self.last_confidence.lock() {
            c.clear();
        }
        let min_conf = mtp_min_conf();
        for step in 0..steps {
            let embed = match self.base.embed_single_token(cur_tok) {
                Ok(e) => e,
                Err(e) => {
                    step_err = Some(e);
                    break;
                }
            };
            let draft = self.head.draft_step(
                &embed,
                &cur_wide,
                &[pos + step as u32],
                &self.cfg,
                &mut state.caches[slot],
                &mut state.qsa_keys[slot],
                &mut state.kv_k[slot],
                &mut state.kv_v[slot],
                state.dev_kv.get_mut(slot),
            );
            let (sample, multi) = match draft {
                Ok(pair) => pair,
                Err(e) => {
                    step_err = Some(e);
                    break;
                }
            };
            let draft_logits = match crate::draft_head::draft_head_logits(
                &sample,
                self.base.output_head(),
            ) {
                Some(l) => l,
                None => match self.base.lm_head_forward(&sample) {
                    Ok(l) => l,
                    Err(e) => {
                        step_err = Some(e);
                        break;
                    }
                },
            };
            let conf = match crate::qwen4exp_flash_next::top1_confidence_on_device(&draft_logits) {
                Ok(c) => c,
                Err(e) => {
                    step_err = Some(e);
                    break;
                }
            };
            if step > 0 && conf < min_conf {
                // `draft_step` already appended a row: restore the pre-step
                // snapshot so no un-emitted row conditions later drafts and
                // `mark.steps` stays aligned with emitted tokens.
                let (qsa_len, k_len, v_len, dev_len, pool_appended, cache) =
                    match mark.steps.last() {
                        Some(sm) => (
                            sm.qsa_len,
                            sm.k_len,
                            sm.v_len,
                            sm.dev_len,
                            sm.pool_appended,
                            sm.cache.clone(),
                        ),
                        None => (
                            mark.qsa_len,
                            mark.k_len,
                            mark.v_len,
                            mark.dev_len,
                            mark.pool_appended,
                            mark.cache.clone(),
                        ),
                    };
                apply_draft_slot_snapshot(
                    &mut state, slot, qsa_len, k_len, v_len, dev_len, pool_appended, cache,
                );
                break;
            }
            if let Ok(mut c) = self.last_confidence.lock() {
                c.push(conf);
            }
            let draft_id = if !draft_logits.device().is_cpu()
                && crate::qwen4exp_flash_next::qwen4_device_argmax_enabled()
            {
                match crate::qwen4exp_flash_next::argmax_last_row_on_device(&draft_logits) {
                    Ok(id) => id,
                    Err(e) => {
                        step_err = Some(e);
                        break;
                    }
                }
            } else {
                let row_len = draft_logits
                    .shape()
                    .dims()
                    .last()
                    .copied()
                    .unwrap_or(vocab);
                match draft_logits.to_vec_f32() {
                    Ok(logits) => argmax(&logits[logits.len().saturating_sub(row_len)..]) as u32,
                    Err(e) => {
                        step_err = Some(Error::Tensor(e));
                        break;
                    }
                }
            };
            drafts.push(draft_id);
            mark.steps.push(DraftStepMark {
                qsa_len: state.qsa_keys[slot].len(),
                k_len: state.kv_k[slot].len(),
                v_len: state.kv_v[slot].len(),
                dev_len: state.dev_kv.get(slot).and_then(|a| a.as_ref()).map(|a| a.len),
                pool_appended: state
                    .dev_kv
                    .get(slot)
                    .and_then(|a| a.as_ref())
                    .and_then(|a| a.idx_pool.as_ref())
                    .map(|p| p.appended),
                cache: Some(state.caches[slot].clone()),
            });
            cur_tok = draft_id;
            cur_wide = multi;
        }
        state.draft_slot_mark = Some(mark);
        session.set_model_state(Box::new(state));
        if let Some(e) = step_err {
            return Err(e);
        }
        if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
            eprintln!("[qwen4-mtp-draft] pos={pos} next_id={next_id} drafts={drafts:?}");
        }
        Ok(drafts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flash_mtp_gate_defaults_on_and_is_a_kill_switch() {
        assert!(flash_mtp_gate(None));
        assert!(flash_mtp_gate(Some("1")));
        assert!(flash_mtp_gate(Some("true")));
        assert!(!flash_mtp_gate(Some("0")));
        assert!(!flash_mtp_gate(Some("false")));
        assert!(!flash_mtp_gate(Some("off")));
        assert!(!flash_mtp_gate(Some("  OFF ")));
    }

    #[test]
    fn depth_defaults_to_two_and_is_capped_to_the_hard_max() {
        let expected = 2.min(crate::native_mtp::MTP_MAX_DRAFT_DEPTH);
        assert_eq!(qwen4_mtp_depth(8, true), expected);
        assert_eq!(qwen4_mtp_depth(1, true), expected);
        assert_eq!(qwen4_mtp_depth(0, true), 0);
    }

    #[test]
    fn depth_requires_flash_mtp() {
        assert_eq!(qwen4_mtp_depth(2, false), 0);
    }

    #[test]
    fn draft_slot_snapshot_restores_rejected_rows() {
        let slot = 2;
        let mut state = crate::qwen4exp_flash_next::Qwen38GdnSession::default();
        state.qsa_keys.resize(slot + 1, vec![1.0, 2.0, 3.0]);
        state.kv_k.resize(slot + 1, vec![4.0, 5.0, 6.0]);
        state.kv_v.resize(slot + 1, vec![7.0, 8.0, 9.0]);
        state.caches.resize(slot + 1, Default::default());
        apply_draft_slot_snapshot(
            &mut state,
            slot,
            2,
            1,
            1,
            None,
            None,
            Some(Default::default()),
        );
        assert_eq!(state.qsa_keys[slot], vec![1.0, 2.0]);
        assert_eq!(state.kv_k[slot], vec![4.0]);
        assert_eq!(state.kv_v[slot], vec![7.0]);
    }

    #[test]
    fn failed_prefill_seed_is_declined_and_counted() {
        let slot = 3;
        let mut state = crate::qwen4exp_flash_next::Qwen38GdnSession::default();
        state.kv_k.resize(slot + 1, vec![1.0, 2.0]);
        state.kv_v.resize(slot + 1, vec![3.0]);
        state.qsa_keys.resize(slot + 1, vec![4.0, 5.0, 6.0]);
        let before = QWEN4_PREFILL_DRAFT_DECLINES.load(std::sync::atomic::Ordering::Relaxed);
        let err = Error::Session("injected draft failure".into());
        decline_prefill_draft(&mut state, slot, &err);
        assert!(state.kv_k[slot].is_empty(), "partial draft K rows must not survive");
        assert!(state.kv_v[slot].is_empty(), "partial draft V rows must not survive");
        assert!(state.qsa_keys[slot].is_empty(), "partial QSA keys must not survive");
        assert_eq!(
            QWEN4_PREFILL_DRAFT_DECLINES.load(std::sync::atomic::Ordering::Relaxed),
            before + 1,
            "the decline must be counted"
        );
    }
}
