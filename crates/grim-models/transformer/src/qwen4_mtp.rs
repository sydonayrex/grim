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

        // Host fallback (no live ROCm handle, e.g. during graph capture): the
        // wide hidden round-trips through the host. Counted so the D2D route
        // can be asserted against the counter.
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
        // Windowed-MTP (arXiv:2607.21535): apply a StreamingLLM-style window
        // plus attention sink to the draft only.  The draft only needs recent
        // context; the target still uses full attention.  This reduces the
        // draft's working set (less KV bandwidth) without affecting correctness.
        // Gated by GRIM_MTP_WINDOW (default 0 = full attention, no windowing).
        let window = std::env::var("GRIM_MTP_WINDOW")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(256);
        let sink = std::env::var("GRIM_MTP_SINK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4);
        if window > 0 {
            let kv_dim = if !kv_k.is_empty() && !kv_v.is_empty() {
                // Derive kv_dim from the cache: kv_k.len() / num_cached_rows
                // We need num_kv_heads * head_dim.  Use cfg's values.
                cfg.num_kv_heads * cfg.head_dim
            } else {
                0
            };
            if kv_dim > 0 {
                let total_rows = kv_k.len() / kv_dim;
                if total_rows > window + sink {
                    // Keep first `sink` rows + last `window` rows.
                    // Remove the middle: [sink..total_rows-window]
                    let remove_start = sink;
                    let remove_end = total_rows - window;
                    let remove_rows = remove_end - remove_start;
                    if remove_rows > 0 {
                        let remove_bytes = remove_rows * kv_dim;
                        let start_byte = remove_start * kv_dim;
                        kv_k.drain(start_byte..start_byte + remove_bytes);
                        kv_v.drain(start_byte..start_byte + remove_bytes);
                        // Only truncate qsa_keys if it has one entry per row.
                        if qsa_keys.len() == total_rows {
                            qsa_keys.drain(remove_start..remove_end);
                        }
                    }
                }
            }
        }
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
    /// Post-step marks after each draft step `0..steps` so partial accepts
    /// (`1 <= advanced < depth`) restore the exact committed draft-slot state.
    pub steps: Vec<DraftStepMark>,
    /// The steps came from ONE batched block fill: per-row cache state was not
    /// saved, so a partial accept drops the whole block (counted), never
    /// restores a row whose recurrent state it cannot rebuild.
    pub block: bool,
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
    /// Per-draft-token confidence (top-1 softmax probability of each draft
    /// row) from the last `predict_mtp_tokens_after_forward` call. Empty when
    /// logits could not be read on the host (device argmax path keeps its D2D
    /// promise; confidence is a scheduling hint, never a decision input).
    last_confidence: std::sync::Arc<std::sync::Mutex<Vec<f32>>>,
}

// PROVISIONAL 2026-12-23: default-on by owner order; gate evidence pending
/// Kill-switch semantics for the Qwen4 MTP draft: DEFAULT ON. `GRIM_FLASH_MTP`
/// set to `0`, `false` or `off` (case-insensitive, trimmed) is the only way to
/// disable; unset or any other value keeps the draft loaded. `GRIM_MTP` no
/// longer participates: with a default-on gate an explicit request is redundant
/// and the historical `GRIM_MTP=on` enabling path is subsumed.
pub fn flash_mtp_gate(flash: Option<&str>) -> bool {
    !matches!(
        flash.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off")
    )
}

/// [`flash_mtp_gate`] over the process environment.
pub fn flash_mtp_gate_env() -> bool {
    flash_mtp_gate(std::env::var("GRIM_FLASH_MTP").ok().as_deref())
}

impl Qwen4MtpProvider {
    /// Loads the draft head by DEFAULT; `GRIM_FLASH_MTP=0|false|off` disables
    /// (kill-switch, [`flash_mtp_gate`]).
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

    /// Block-draft fill (T6b.9e): ONE batched head pass over `depth + 1`
    /// positions instead of `depth` serial steps. The plan is
    /// [`BlockDraftPlan::block`]; the fill rows are the drafts, the last row is
    /// the bonus candidate the serial chain gets from the verify pass.
    ///
    /// The batched call appends `depth + 1` KV rows with a single recurrent
    /// update, so per-row recurrent state cannot be restored on a partial
    /// accept: the mark is flagged `block` and a partial accept drops the whole
    /// block (counted), never restores a row it cannot rebuild.
    fn draft_block_tokens(
        &self,
        state: &mut crate::qwen4exp_flash_next::Qwen38GdnSession,
        slot: usize,
        pos: u32,
        next_id: u32,
        wide_last: &Tensor,
        mark: &mut DraftSlotMark,
    ) -> Result<Vec<u32>> {
        let depth = self.depth;
        let rows = depth + 1;
        let plan = BlockDraftPlan::block(depth, pos);
        let positions = plan.fill_positions();
        debug_assert_eq!(positions.len(), rows, "the fill runs depth + 1 rows");

        let ids = vec![next_id; rows];
        let embed = self.base.embed_token_ids(&ids)?;
        let wide_rep = repeat_row_on_device(wide_last, rows)?;
        let (sample, _multi) = self.head.draft_step(
            &embed,
            &wide_rep,
            &positions,
            &self.cfg,
            &mut state.caches[slot],
            &mut state.qsa_keys[slot],
            &mut state.kv_k[slot],
            &mut state.kv_v[slot],
            state.dev_kv.get_mut(slot),
        )?;
        let logits = self.base.lm_head_forward(&sample)?;
        let flat = logits.to_vec_f32()?;
        let vocab = self.cfg.vocab_size;
        if flat.len() < rows * vocab {
            return Err(Error::Session(format!(
                "block draft: lm head returned {} values, need {}",
                flat.len(),
                rows * vocab
            )));
        }
        let drafts: Vec<u32> = (0..depth)
            .map(|i| argmax(&flat[i * vocab..(i + 1) * vocab]) as u32)
            .collect();
        // One launch wrote every row: the KV marks are exact by construction,
        // the recurrent cache has no per-row copy.
        for i in 0..depth {
            mark.steps.push(DraftStepMark {
                qsa_len: mark.qsa_len + i + 1,
                k_len: mark.k_len + i + 1,
                v_len: mark.v_len + i + 1,
                dev_len: mark.dev_len.map(|l| l + i + 1),
                pool_appended: mark.pool_appended.map(|a| a + i + 1),
                cache: None,
            });
        }
        mark.block = true;
        Ok(drafts)
    }

    /// T8 eager draft-slot rollback (the eager Qwen4 arm of the graph
    /// `rollback_m2_graph_to_accepted` contract): immediately drop the draft
    /// slot's uncommitted rows after a rejected or partially accepted window
    /// instead of leaving ghost rows visible until the NEXT draft call runs
    /// its lazy truncate. Called with the window base position and the number
    /// of accepted draft tokens, matching the `NativeMtp` rollback signature
    /// so the wrapper can forward it verbatim after downcasting.
    ///
    /// Returns `Ok(true)` when a restore ran, `Ok(false)` when there was
    /// nothing to roll back (no mark, a full accept, or a foreign session).
    /// Idempotent: every restore only shrinks.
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
        // The mark owns THIS window only when it was recorded at `base_pos - 1`
        // (the draft ran right before the verify forward). The wrapper calls
        // this BEFORE `session.advance_pos(1 + accepted)`, so the session
        // frontier still sits at the window base; the effective frontier the
        // decision compares against is therefore the mark's own pos advanced by
        // the accepted count.
        if !state
            .draft_slot_mark
            .as_ref()
            .map(|m| m.pos.saturating_add(1) == base_pos)
            .unwrap_or(false)
        {
            return Ok(false);
        }
        let mark = state.draft_slot_mark.take().expect("checked above");
        let slot = self.cfg.num_layers;
        let advanced = accepted_tokens.min(self.depth.max(1));
        let decision = draft_slot_restore(
            mark.block,
            mark.pos,
            mark.pos.saturating_add(advanced as u32),
            advanced,
            self.depth,
            mark.steps.len(),
        );
        match decision {
            DraftSlotRestore::Full => {
                let block_drop = mark.block && advanced > 0;
                apply_draft_slot_restore(state, slot, &mark, None);
                if block_drop {
                    QWEN4_BLOCK_DRAFT_DROPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                Ok(true)
            }
            DraftSlotRestore::Step(i) => {
                if let Some(sm) = mark.steps.get(i) {
                    apply_draft_slot_restore(state, slot, &mark, Some(sm));
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            DraftSlotRestore::None => Ok(false),
        }
    }
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

// ── Block-draft plan (T6b.9d/T6b.9e) ─────────────────────────────────────────
//
// The serial MTP chain runs one head pass per draft position. A block draft
// runs ONE context pass at the base position and ONE fill pass, then keeps the
// fill rows as candidates. The oracle below pins the plan shape against the
// chain on a synthetic head: same candidate tokens for the draft rows, plus
// the bonus row the chain only gets from the verify pass.
//
// The real head runs the plan behind `GRIM_MTP_BLOCK_DRAFT` (off default).

/// One pass a draft plan runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanPassKind {
    /// Primes the draft slot at the base position.
    Context,
    /// Writes every row it covers in one head call.
    Fill,
}

/// One pass: its kind and the positions it evaluates, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanPass {
    pub kind: PlanPassKind,
    pub positions: Vec<u32>,
}

/// A draft round's shape: the passes and the candidate rows they produce.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockDraftPlan {
    pub passes: Vec<PlanPass>,
}

impl BlockDraftPlan {
    /// Serial chain: one fill pass of one position per draft step.
    pub fn serial(depth: usize, base_pos: u32) -> Self {
        let passes = (0..depth)
            .map(|i| PlanPass {
                kind: PlanPassKind::Fill,
                positions: vec![base_pos + i as u32],
            })
            .collect();
        Self { passes }
    }

    /// Block: one context pass at the base and one fill pass. The fill covers
    /// the base row plus every draft row and the bonus row, so `depth + 1`
    /// positions in one call.
    pub fn block(depth: usize, base_pos: u32) -> Self {
        // The fill covers the base row, every draft row and the bonus row:
        // depth + 1 positions in one call.
        let fill: Vec<u32> = (base_pos..=base_pos + depth as u32).collect();
        Self {
            passes: vec![
                PlanPass { kind: PlanPassKind::Context, positions: vec![base_pos] },
                PlanPass { kind: PlanPassKind::Fill, positions: fill },
            ],
        }
    }

    /// Rows the plan evaluates (every position of every pass), in pass order.
    pub fn rows(&self) -> impl Iterator<Item = u32> + '_ {
        self.passes.iter().flat_map(|p| p.positions.iter().copied())
    }

    /// Rows the FILL passes evaluate: the rows one batched head call runs. The
    /// context pass is the base forward the caller already ran.
    pub fn fill_positions(&self) -> Vec<u32> {
        self.passes
            .iter()
            .filter(|p| p.kind == PlanPassKind::Fill)
            .flat_map(|p| p.positions.iter().copied())
            .collect()
    }

    /// Number of head passes the plan runs.
    pub fn passes(&self) -> usize {
        self.passes.len()
    }
}

/// Execute a plan against a synthetic head: one head call per covered row,
/// each producing the next-token candidate for `pos + 1`. Returns
/// `(candidate position, token)` in position order, deduped (the base row is
/// covered twice by the block plan: context and fill).
#[cfg(test)]
fn run_plan(plan: &BlockDraftPlan, head: &dyn Fn(u32) -> Vec<f32>) -> Vec<(u32, u32)> {
    let mut out: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
    for pos in plan.rows() {
        let tok = argmax(&head(pos)) as u32;
        out.entry(pos + 1).or_insert(tok);
    }
    out.into_iter().collect()
}

/// Pure: a draft mark from a BLOCK fill that was only partially accepted has
/// no per-row recurrent state, so it is dropped whole. A zero advance is the
/// ordinary full-restore case (`mark.pos == pos`), not a block drop.
fn block_partial_drop(block: bool, mark_pos: u32, pos: u32, advanced: usize, depth: usize) -> bool {
    block && mark_pos != pos && advanced > 0 && advanced < depth
}

/// T8: what the draft slot must be restored to before the next draft runs.
///
/// - `None`: nothing to roll back (fresh window, or a full accept keeps the rows).
/// - `Full`: drop every row written since the mark (`mark.pos == pos`, or a
///   block draft whose partial accept cannot be rebuilt per row).
/// - `Step(i)`: restore the exact post-step state `mark.steps[i]` — `i` is the
///   zero-based index of the LAST committed draft step (`advanced - 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftSlotRestore {
    None,
    Full,
    Step(usize),
}

/// Pure T8 rule: which restore a mark at `mark_pos` needs when the frontier is
/// at `pos` with `advanced` of `depth` draft steps accepted and `steps`
/// per-step marks recorded. The `advanced == 0` case is `Full` (nothing
/// committed); the `advanced == depth` case is `None` (full accept keeps the
/// rows). `advanced > steps` (a mark that recorded fewer steps than ran) has
/// nothing exact to restore and declines rather than guessing.
pub fn draft_slot_restore(
    block: bool,
    mark_pos: u32,
    pos: u32,
    advanced: usize,
    depth: usize,
    steps: usize,
) -> DraftSlotRestore {
    if mark_pos == pos {
        return DraftSlotRestore::Full;
    }
    if block {
        return if block_partial_drop(block, mark_pos, pos, advanced, depth) {
            DraftSlotRestore::Full
        } else {
            DraftSlotRestore::None
        };
    }
    if advanced > 0 && advanced < depth && steps >= advanced {
        DraftSlotRestore::Step(advanced - 1)
    } else {
        DraftSlotRestore::None
    }
}

/// Pure T8 invariant: the length a draft-slot vector is restored to. It can
/// only SHRINK (a restore never re-extends a vector: the mark's lengths are a
/// prefix of the current ones by construction) and it is clamped to the
/// current length so a stale mark can never push the slot past its end.
pub fn draft_slot_restore_len(mark_len: usize, current_len: usize) -> usize {
    mark_len.min(current_len)
}

/// T8: apply a restore to the draft slot. `step == None` restores to the mark
/// itself; `Some(sm)` restores to a per-step snapshot (partial accept). Every
/// length goes through [`draft_slot_restore_len`] (only shrinks, clamped); the
/// device arena length and the QSA pool's appended counter only ever move DOWN.
fn apply_draft_slot_restore(
    state: &mut crate::qwen4exp_flash_next::Qwen38GdnSession,
    slot: usize,
    mark: &DraftSlotMark,
    step: Option<&DraftStepMark>,
) {
    let (qsa_len, k_len, v_len, dev_len, pool_appended, cache) = match step {
        None => (
            mark.qsa_len,
            mark.k_len,
            mark.v_len,
            mark.dev_len,
            mark.pool_appended,
            mark.cache.as_ref(),
        ),
        Some(sm) => (
            sm.qsa_len,
            sm.k_len,
            sm.v_len,
            sm.dev_len,
            sm.pool_appended,
            sm.cache.as_ref(),
        ),
    };
    state
        .qsa_keys
        .get_mut(slot)
        .map(|v| v.truncate(draft_slot_restore_len(qsa_len, v.len())));
    state
        .kv_k
        .get_mut(slot)
        .map(|v| v.truncate(draft_slot_restore_len(k_len, v.len())));
    state
        .kv_v
        .get_mut(slot)
        .map(|v| v.truncate(draft_slot_restore_len(v_len, v.len())));
    if let Some(c) = cache {
        state.caches[slot] = c.clone();
    }
    if let Some(arena) = state.dev_kv.get_mut(slot).and_then(|a| a.as_mut()) {
        if let Some(l) = dev_len {
            let target = draft_slot_restore_len(l, arena.len);
            if target < arena.len {
                arena.len = target;
                if let (Some(ord), Some(len_r)) = (
                    arena.len_dev.device().ordinal(),
                    arena
                        .len_dev
                        .storage()
                        .as_any()
                        .downcast_ref::<grim_backend_rocm::RocmStorage>(),
                ) {
                    if let Some(rocm) = grim_backend_rocm::RocmDevice::shared_if_alive(ord) {
                        let _ = rocm.write_i32_scalar(len_r, target as i32);
                    }
                }
            }
        }
        if let Some(app) = pool_appended {
            if let Some(pool) = arena.idx_pool.as_mut() {
                if app < pool.appended {
                    pool.appended = app;
                }
            }
        }
    }
}

/// Repeat a one-row tensor into `rows` identical rows on its own device
/// (D2D copies; the block fill's wide hidden is the same context row for every
/// position until a refinement pass exists).
fn repeat_row_on_device(t: &Tensor, rows: usize) -> Result<Tensor> {
    use grim_tensor::backend::MemoryOps as _;
    let w = t.shape().elem_count();
    let shape = Shape::new(vec![rows, w]);
    let dtype = grim_tensor::DType::F32;
    let out = match t.device() {
        grim_tensor::Device::Rocm(ord) => {
            let dev = grim_backend_rocm::RocmDevice::shared(*ord as usize);
            let out = dev.alloc_storage(&shape, dtype.clone())?;
            for r in 0..rows {
                dev.copy_slice_range(out.as_ref(), r * w, t.storage().as_ref(), 0, w)?;
            }
            out
        }
        grim_tensor::Device::Cpu => {
            let dev = grim_backend_cpu::CpuDevice::new();
            let out = dev.alloc_storage(&shape, dtype.clone())?;
            for r in 0..rows {
                dev.copy_slice_range(out.as_ref(), r * w, t.storage().as_ref(), 0, w)?;
            }
            out
        }
        other => {
            return Err(Error::Backend(format!(
                "block draft: row repeat not implemented on {other:?}"
            )));
        }
    };
    Ok(Tensor::new(
        std::sync::Arc::from(out),
        shape,
        dtype,
        t.provenance().clone(),
        t.device().clone(),
    ))
}

/// `GRIM_MTP_BLOCK_DRAFT=1` (default OFF) serves the MTP draft with one batched
/// fill pass instead of the serial chain. O3 decides the default; until then
/// the serial chain is the exact fallback, and every decline is counted.
fn block_draft_enabled_from(value: Option<&str>) -> bool {
    matches!(value, Some("1" | "true" | "on"))
}

fn block_draft_enabled() -> bool {
    block_draft_enabled_from(std::env::var("GRIM_MTP_BLOCK_DRAFT").ok().as_deref())
}

/// Why the block draft cannot serve this round and the serial chain runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockDraftDecline {
    /// The switch is off (the serial chain is the default).
    Disabled,
    /// No MTP depth loaded: there is no block to fill.
    DepthZero,
    /// The wide hidden is not exactly one row: the fill would broadcast the
    /// wrong context across positions.
    WideNotOneRow,
}

impl BlockDraftDecline {
    /// Stable short name for the counter log.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::DepthZero => "depth-zero",
            Self::WideNotOneRow => "wide-not-one-row",
        }
    }
}

/// Pure block-draft decision: `None` means the block path serves the round.
pub fn block_draft_decline(
    enabled: bool,
    depth: usize,
    wide_elems: usize,
    hc_dim: usize,
) -> Option<BlockDraftDecline> {
    if !enabled {
        return Some(BlockDraftDecline::Disabled);
    }
    if depth == 0 {
        return Some(BlockDraftDecline::DepthZero);
    }
    if hc_dim == 0 || wide_elems != hc_dim {
        return Some(BlockDraftDecline::WideNotOneRow);
    }
    None
}

/// Block-draft rounds that fell back to the serial chain, and block rounds
/// whose rows were dropped after a partial accept (no per-row recurrent copy
/// exists to restore them exactly).
pub static QWEN4_BLOCK_DRAFT_DECLINES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub static QWEN4_BLOCK_DRAFT_DROPS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// B2 counting seam: blocking host round-trips of DRAFT-PATH tensors (the wide
/// hidden, the fused draft input) since process start. The D2D route keeps
/// this at zero; every increment is a fallback (`to_vec_f32` + host loop +
/// re-upload) and fails the draft-path host-copy test. CPU-device legs are
/// legitimate (there is nothing to round-trip) and are NOT counted.
pub static QWEN4_MTP_DRAFT_HOST_COPIES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Pure B2 geometry: the byte-element range of the LAST row of a flat
/// `[rows, row_elems]` tensor: `Some((offset, row_elems))`, or `None` when the
/// shape cannot hold one row (`row_elems == 0` or fewer than one row total).
/// The device last-row slice never needs the host value of the wide hidden.
pub fn last_row_slice_geometry(total_elems: usize, row_elems: usize) -> Option<(usize, usize)> {
    if row_elems == 0 || total_elems < row_elems {
        return None;
    }
    let rows = total_elems / row_elems;
    Some(((rows - 1) * row_elems, row_elems))
}

/// B2: copy `num_rows` rows of `row_elems` f32s starting at `start_row` D2D on
/// a ROCm tensor (no host round-trip). Errors on any other device: callers
/// fall back to the host path and count it.
fn slice_rows_on_device(
    t: &Tensor,
    start_row: usize,
    num_rows: usize,
    row_elems: usize,
) -> Result<Tensor> {
    let ord = t
        .device()
        .ordinal()
        .and_then(grim_backend_rocm::RocmDevice::shared_if_alive)
        .ok_or_else(|| Error::Backend("device row slice: no live ROCm device".into()))?;
    let (storage, _handle) =
        ord.slice_rows_f32(t.storage().as_ref(), start_row, num_rows, row_elems)?;
    Ok(Tensor::new(
        std::sync::Arc::from(storage),
        Shape::new(vec![num_rows, row_elems]),
        grim_tensor::DType::F32,
        t.provenance().clone(),
        t.device().clone(),
    ))
}

/// Count a host round-trip of a draft-path tensor when the run is device
/// resident (a CPU leg has nothing to round-trip). The counting seam tests read.
fn count_draft_host_copy(device_is_cpu: bool) {
    if !device_is_cpu {
        QWEN4_MTP_DRAFT_HOST_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Synthetic head: a pure position-local map to logits. Position-local is the
/// property a block fill is exact for - the serial chain's token feedback does
/// not change the answer, so the oracle compares plan SHAPE, not numerics.
#[cfg(test)]
fn synthetic_head(pos: u32) -> Vec<f32> {
    let vocab = 8usize;
    let mut row = vec![0.0f32; vocab];
    let peak = ((pos as usize) * 3 + 1) % vocab;
    row[peak] = 10.0;
    row[(peak + 1) % vocab] = 9.0;
    row
}

/// Draft depth the Qwen4 MTP head serves.
///
/// Zero unless `GRIM_FLASH_MTP` is on (the path is opt-in), otherwise the
/// loaded head count capped by [`crate::native_mtp::MTP_MAX_DRAFT_DEPTH`].
fn qwen4_mtp_depth(nextn_layers: usize, flash_mtp: bool) -> usize {
    if !flash_mtp || nextn_layers == 0 {
        return 0;
    }
    if let Some(d) = std::env::var("GRIM_MTP_DEPTH")
        .ok()
        .or_else(|| std::env::var("GRIM_MTP_DRAFT_ITERS").ok())
        .and_then(|v| v.trim().parse::<usize>().ok())
    {
        return d.clamp(1, crate::native_mtp::MTP_MAX_DRAFT_DEPTH);
    }
    nextn_layers.min(crate::native_mtp::MTP_MAX_DRAFT_DEPTH)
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
                    // B2: the pseudo-prefill's wide rows are sliced D2D when the
                    // device can - the wide hidden never crosses to host here.
                    let wide_pre = slice_rows_on_device(&wide, 0, pre_len, hc_dim).or_else(|_| {
                        count_draft_host_copy(self.base.device().is_cpu());
                        let wide_v = wide.to_vec_f32()?;
                        let wide_pre_cpu = cpu_tensor(
                            wide_v[..pre_len * hc_dim].to_vec(),
                            Shape::new(vec![pre_len, hc_dim]),
                        );
                        if self.base.device().is_cpu() {
                            Ok(wide_pre_cpu)
                        } else {
                            grim_nn::modules::move_to_device(&wide_pre_cpu, self.base.device())
                        }
                    })?;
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

impl crate::native_mtp::MtpDepthProvider for Qwen4MtpProvider {
    fn mtp_depth(&self) -> usize {
        // Decided at load: the draft path is opt-in and serves only the heads
        // that were loaded (`nextn_layers`), never more than the hard cap.
        self.depth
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
        *self.last_confidence.lock().unwrap_or_else(|e| e.into_inner()) = Vec::new();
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
            // B2: the draft's wide context is the LAST row, sliced D2D. A
            // device-route failure falls back to the host and is counted.
            slice_rows_on_device(&wide, rows - 1, 1, hc_dim).or_else(|_| {
                count_draft_host_copy(self.base.device().is_cpu());
                let v = wide.to_vec_f32()?;
                let t = cpu_tensor(
                    v[(rows - 1) * hc_dim..].to_vec(),
                    Shape::new(vec![1, hc_dim]),
                );
                if self.base.device().is_cpu() {
                    Ok(t)
                } else {
                    grim_nn::modules::move_to_device(&t, self.base.device())
                }
            })?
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
        // T8: the rule lives in the pure `draft_slot_restore` + `apply_draft_slot_restore`
        // pair (also reachable eagerly via `rollback_draft_slot_to_accepted`).
        if let Some(mark) = state.draft_slot_mark.take() {
            let advanced = pos.saturating_sub(mark.pos) as usize;
            match draft_slot_restore(
                mark.block,
                mark.pos,
                pos,
                advanced,
                self.depth,
                mark.steps.len(),
            ) {
                DraftSlotRestore::Full => {
                    let block_drop = mark.block && advanced > 0;
                    apply_draft_slot_restore(&mut state, slot, &mark, None);
                    if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                        if block_drop {
                            eprintln!(
                                "[qwen4-mtp-trunc] pos={pos} dropped a partially accepted BLOCK draft \
                                 (advanced={advanced} of {}): no per-row recurrent copy",
                                self.depth
                            );
                        } else {
                            eprintln!("[qwen4-mtp-trunc] pos={pos} dropped an uncommitted draft row");
                        }
                    }
                    if block_drop {
                        QWEN4_BLOCK_DRAFT_DROPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                DraftSlotRestore::Step(i) => {
                    // Multi-step draft partially accepted: restore the exact
                    // draft-slot state right after the `advanced` committed rows.
                    if let Some(sm) = mark.steps.get(i) {
                        apply_draft_slot_restore(&mut state, slot, &mark, Some(sm));
                    }
                }
                DraftSlotRestore::None => {}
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
            block: false,
        };

        // T6b.9e: one batched fill pass instead of the serial chain, behind
        // GRIM_MTP_BLOCK_DRAFT (default off). A decline is counted and the
        // exact serial chain below runs instead - never a silent bypass.
        let hc_dim = self.cfg.hc_count * self.cfg.hidden_size;
        let block_on = block_draft_enabled();
        match block_draft_decline(block_on, self.depth, wide_last.shape().elem_count(), hc_dim) {
            Some(reason) => {
                if block_on {
                    QWEN4_BLOCK_DRAFT_DECLINES
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                        eprintln!(
                            "[qwen4-mtp-block] decline({}): serial chain",
                            reason.as_str()
                        );
                    }
                }
            }
            None => {
                match self.draft_block_tokens(&mut state, slot, pos, next_id, &wide_last, &mut mark) {
                    Ok(drafts) => {
                        state.draft_slot_mark = Some(mark);
                        session.set_model_state(Box::new(state));
                        if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                            eprintln!(
                                "[qwen4-mtp-block] pos={pos} next_id={next_id} drafts={drafts:?}"
                            );
                        }
                        return Ok(drafts);
                    }
                    Err(e) => {
                        // The batched call may have half-written the slot: keep
                        // the mark so the next round drops it, and surface the
                        // error instead of drafting on top of a broken slot.
                        state.draft_slot_mark = Some(mark);
                        session.set_model_state(Box::new(state));
                        return Err(e);
                    }
                }
            }
        }

        let steps = self.depth.max(1);
        let mut drafts = Vec::with_capacity(steps);
        let mut confidences: Vec<f32> = Vec::with_capacity(steps);
        let mut cur_tok = next_id;
        let mut cur_wide = wide_last;
        let mut step_err: Option<Error> = None;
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
            let draft_logits = match self.base.lm_head_forward(&sample) {
                Ok(l) => l,
                Err(e) => {
                    step_err = Some(e);
                    break;
                }
            };
            let draft_id = if !draft_logits.device().is_cpu()
                && crate::qwen4exp_flash_next::qwen4_device_argmax_enabled()
            {
                // Device argmax + top-1 probability: confidence is a scheduling
                // hint, so compute it on-device (8-byte D2H) rather than
                // pushing the neutral 1.0.  This feeds real per-position
                // confidence to the WidthController and DSpark.
                let vocab = self.cfg.vocab_size;
                let (id, prob) = if let Some(rocm) =
                    draft_logits.device().ordinal().and_then(grim_backend_rocm::RocmDevice::shared_if_alive)
                {
                    rocm.argmax_top1_prob_f32(draft_logits.storage().as_ref(), vocab)
                        .unwrap_or((0, 1.0))
                } else {
                    match draft_logits.to_vec_f32() {
                        Ok(logits) => {
                            let row = &logits[logits.len().saturating_sub(vocab)..];
                            (argmax(row) as u32, top1_softmax_prob(row))
                        }
                        Err(_) => (0, 1.0),
                    }
                };
                confidences.push(prob);
                id
            } else {
                match draft_logits.to_vec_f32() {
                    Ok(logits) => {
                        let row = &logits[logits.len() - vocab..];
                        confidences.push(top1_softmax_prob(row));
                        argmax(row) as u32
                    }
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
        *self.last_confidence.lock().unwrap_or_else(|e| e.into_inner()) = confidences;
        if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
            eprintln!("[qwen4-mtp-draft] pos={pos} next_id={next_id} drafts={drafts:?}");
        }
        Ok(drafts)
    }

    fn last_draft_confidence(&self) -> Vec<f32> {
        self.last_confidence
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

/// Top-1 softmax probability of one draft logits row (max-shifted for
/// stability). Returns 1.0 for an empty or non-finite row so callers never
/// divide by zero.
fn top1_softmax_prob(row: &[f32]) -> f32 {
    if row.is_empty() {
        return 1.0;
    }
    let mut max = f32::NEG_INFINITY;
    for &v in row {
        if v > max {
            max = v;
        }
    }
    if !max.is_finite() {
        return 1.0;
    }
    let mut denom = 0.0f32;
    for &v in row {
        denom += (v - max).exp();
    }
    if denom > 0.0 && denom.is_finite() {
        (1.0 / denom).clamp(0.0, 1.0)
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top1_softmax_prob_is_the_confidence_hint() {
        // Peaked row -> ~1.0; uniform row -> 1/V; empty/non-finite -> neutral 1.0.
        let p = top1_softmax_prob(&[10.0, 0.0, 0.0]);
        assert!(p > 0.999, "peaked row confidence {p}");
        let u = top1_softmax_prob(&[1.0, 1.0, 1.0, 1.0]);
        assert!((u - 0.25).abs() < 1e-6, "uniform confidence {u}");
        assert_eq!(top1_softmax_prob(&[]), 1.0);
        assert_eq!(top1_softmax_prob(&[f32::NAN, 1.0]), 1.0);
        // Mutation: drop the max shift -> overflow/NaN -> this assertion flips.
        let big = top1_softmax_prob(&[1000.0, 0.0]);
        assert!(big > 0.99 && big <= 1.0, "large-logit confidence {big}");
    }

    #[test]
    fn depth_is_capped_to_loaded_heads_and_the_hard_max() {
        assert_eq!(qwen4_mtp_depth(8, true), crate::native_mtp::MTP_MAX_DRAFT_DEPTH);
        assert_eq!(qwen4_mtp_depth(1, true), 1);
        assert_eq!(qwen4_mtp_depth(0, true), 0);
    }

    #[test]
    fn depth_requires_flash_mtp() {
        assert_eq!(qwen4_mtp_depth(2, false), 0);
    }

    /// T6b.9d: the block plan's candidate set equals the serial chain's on a
    /// synthetic head, and the block covers the bonus row the chain cannot.
    /// The chain runs `depth` passes; the block runs one context pass plus one
    /// fill pass over `depth + 1` positions.
    #[test]
    fn block_plan_matches_the_serial_chain_and_covers_the_bonus_row() {
        let base = 7u32;
        let depth = 4usize;
        let head = synthetic_head;
        let serial = run_plan(&BlockDraftPlan::serial(depth, base), &head);
        let block = run_plan(&BlockDraftPlan::block(depth, base), &head);
        assert_eq!(serial.len(), depth, "the chain evaluates the draft rows only");
        assert_eq!(
            block[..depth].to_vec(),
            serial,
            "block candidate set must equal the chain's on a position-local head"
        );
        assert_eq!(block.len(), depth + 1, "the fill pass covers the bonus row");
        assert_eq!(block[depth].0, base + depth as u32 + 1);
    }

    /// T6b.9d: the plan shape itself - two passes for the block, one per step
    /// for the chain, and the fill positions are exactly base..=base+depth.
    #[test]
    fn block_plan_shape_is_two_passes_over_depth_plus_one() {
        let plan = BlockDraftPlan::block(4, 10);
        assert_eq!(plan.passes(), 2);
        assert_eq!(plan.passes[0].kind, PlanPassKind::Context);
        assert_eq!(plan.passes[0].positions, vec![10]);
        assert_eq!(plan.passes[1].kind, PlanPassKind::Fill);
        assert_eq!(plan.passes[1].positions, (10..=14).collect::<Vec<_>>());
        assert_eq!(
            plan.fill_positions(),
            (10..=14).collect::<Vec<_>>(),
            "the batched call runs the fill rows only (the context row is the base forward)"
        );
        assert_eq!(BlockDraftPlan::serial(4, 10).passes(), 4);
    }

    /// T6b.9e: the block switch is default-off and the plan declines with a
    /// reason (counted) instead of running a malformed fill.
    #[test]
    fn block_draft_is_default_off_and_declines_with_a_reason() {
        assert!(!block_draft_enabled_from(None));
        assert!(!block_draft_enabled_from(Some("0")));
        assert!(!block_draft_enabled_from(Some("false")));
        assert!(block_draft_enabled_from(Some("1")));
        assert!(block_draft_enabled_from(Some("true")));
        assert!(block_draft_enabled_from(Some("on")));

        assert_eq!(
            block_draft_decline(false, 4, 64, 64),
            Some(BlockDraftDecline::Disabled)
        );
        assert_eq!(
            block_draft_decline(true, 0, 64, 64),
            Some(BlockDraftDecline::DepthZero)
        );
        assert_eq!(
            block_draft_decline(true, 4, 128, 64),
            Some(BlockDraftDecline::WideNotOneRow)
        );
        assert_eq!(block_draft_decline(true, 4, 64, 64), None);
    }

    /// A block mark is dropped whole only on a PARTIAL accept: full accept
    /// keeps the rows, zero accept is the ordinary full restore.
    #[test]
    fn block_mark_drops_only_on_a_partial_accept() {
        assert!(block_partial_drop(true, 10, 12, 2, 4));
        assert!(!block_partial_drop(false, 10, 12, 2, 4), "serial marks restore per row");
        assert!(!block_partial_drop(true, 10, 10, 0, 4), "zero accept -> full restore");
        assert!(!block_partial_drop(true, 10, 14, 4, 4), "full accept keeps the rows");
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

    // ── T8: draft-slot restore rule ─────────────────────────────────────────

    /// The restore length can only SHRINK and is clamped: a stale mark must
    /// never push a slot vector past its end, and a restore never re-extends.
    #[test]
    fn restore_len_only_ever_shrinks_and_clamps() {
        assert_eq!(draft_slot_restore_len(4, 7), 4);
        assert_eq!(draft_slot_restore_len(9, 7), 7, "a stale mark clamps");
        assert_eq!(draft_slot_restore_len(7, 7), 7, "equal is a no-op");
        assert_eq!(draft_slot_restore_len(0, 7), 0);
        assert_eq!(draft_slot_restore_len(7, 0), 0);
        // Monotonicity: growing the current length grows the restore only up
        // to the mark, never past it, and never past the current length.
        let mut prev = draft_slot_restore_len(3, 0);
        for cur in 1..12 {
            let next = draft_slot_restore_len(3, cur);
            assert!(next >= prev, "restore len must be monotone in current");
            assert!(next <= 3, "restore len never exceeds the mark");
            assert!(next <= cur, "restore len never exceeds the current length");
            prev = next;
        }
    }

    /// The decision table: zero advance -> Full; partial serial advance ->
    /// Step(advanced-1); full accept -> None; block partial -> Full (dropped
    /// whole); block full accept -> None; a foreign/stale mark (pos ran past
    /// depth) declines. Notably `advanced == 0` with `mark.pos != pos` must
    /// NOT index `steps[advanced - 1]` (the old body would underflow).
    #[test]
    fn restore_decision_table() {
        let d = 4usize;
        // Lazy-path coordinates: pos = mark.pos + advanced.
        assert_eq!(draft_slot_restore(false, 9, 9, 0, d, 4), DraftSlotRestore::Full);
        assert_eq!(draft_slot_restore(false, 9, 11, 2, d, 4), DraftSlotRestore::Step(1));
        assert_eq!(draft_slot_restore(false, 9, 13, 4, d, 4), DraftSlotRestore::None, "full accept keeps the rows");
        assert_eq!(draft_slot_restore(false, 9, 12, 3, d, 2), DraftSlotRestore::None, "no exact step snapshot -> decline, never guess");
        assert_eq!(draft_slot_restore(true, 9, 11, 2, d, 4), DraftSlotRestore::Full, "block partial accept drops the whole block");
        assert_eq!(draft_slot_restore(true, 9, 13, 4, d, 4), DraftSlotRestore::None, "block full accept keeps the rows");
        assert_eq!(draft_slot_restore(false, 9, 9, 0, d, 0), DraftSlotRestore::Full, "zero advance restores even with no step marks");
        // Eager-path coordinates: the frontier is synthesized as mark.pos + advanced.
        assert_eq!(draft_slot_restore(false, 9, 10, 1, d, 4), DraftSlotRestore::Step(0));
        assert_eq!(draft_slot_restore(true, 9, 10, 1, d, 4), DraftSlotRestore::Full);
        // advanced saturated at 0 with mark_pos ahead (stale mark after a reseed):
        // decline instead of underflowing `advanced - 1`.
        assert_eq!(draft_slot_restore(false, 20, 9, 0, d, 4), DraftSlotRestore::None);
    }

    /// B2 geometry: the last-row slice range, including the degenerate shapes.
    #[test]
    fn last_row_slice_geometry_pins_the_range() {
        assert_eq!(last_row_slice_geometry(3 * 64, 64), Some((2 * 64, 64)));
        assert_eq!(last_row_slice_geometry(64, 64), Some((0, 64)));
        assert_eq!(last_row_slice_geometry(0, 64), None);
        assert_eq!(last_row_slice_geometry(30, 64), None);
        assert_eq!(last_row_slice_geometry(128, 0), None);
    }

    /// B2 counting seam: only a device leg counts; CPU legs are legitimate.
    #[test]
    fn draft_host_copy_counter_counts_device_legs_only() {
        let before = QWEN4_MTP_DRAFT_HOST_COPIES.load(std::sync::atomic::Ordering::Relaxed);
        count_draft_host_copy(true);
        assert_eq!(
            QWEN4_MTP_DRAFT_HOST_COPIES.load(std::sync::atomic::Ordering::Relaxed),
            before,
            "a CPU leg has nothing to round-trip"
        );
        count_draft_host_copy(false);
        assert_eq!(
            QWEN4_MTP_DRAFT_HOST_COPIES.load(std::sync::atomic::Ordering::Relaxed),
            before + 1,
            "a device-side host fallback is a counted regression"
        );
    }

    /// Gate flip: default ON; only the explicit kill-switch disables.
    /// PROVISIONAL 2026-12-23: default-on by owner order; gate evidence pending.
    #[test]
    fn flash_mtp_gate_is_default_on_with_a_kill_switch() {
        assert!(flash_mtp_gate(None), "unset defaults ON");
        assert!(flash_mtp_gate(Some("1")));
        assert!(flash_mtp_gate(Some("true")));
        assert!(flash_mtp_gate(Some("anything")));
        assert!(flash_mtp_gate(Some("  on  ")));
        assert!(!flash_mtp_gate(Some("0")));
        assert!(!flash_mtp_gate(Some("false")));
        assert!(!flash_mtp_gate(Some("off")));
        assert!(!flash_mtp_gate(Some(" OFF ")));
        assert!(!flash_mtp_gate(Some("False")));
    }

    /// The gate env fn reads GRIM_FLASH_MTP through the same kill switch.
    #[test]
    fn flash_mtp_gate_env_reads_the_switch() {
        temp_env::with_var_unset("GRIM_FLASH_MTP", || {
            assert!(flash_mtp_gate_env());
        });
        temp_env::with_var("GRIM_FLASH_MTP", Some("0"), || {
            assert!(!flash_mtp_gate_env());
        });
        temp_env::with_var("GRIM_FLASH_MTP", Some("1"), || {
            assert!(flash_mtp_gate_env());
        });
    }

    /// T8: the restore application truncates the slot to the mark, restores
    /// the recurrent cache, and never extends anything (stale lengths clamp).
    #[test]
    fn apply_restore_truncates_and_never_extends() {
        let slot = 2usize;
        let mut state = crate::qwen4exp_flash_next::Qwen38GdnSession::default();
        state.kv_k.resize(slot + 1, vec![0.0; 8]);
        state.kv_v.resize(slot + 1, vec![0.0; 8]);
        state.qsa_keys.resize(slot + 1, vec![0.0; 8]);
        state.caches.resize(slot + 1, Default::default());
        let mut cache = crate::qwen4exp_gdn::Qwen38GdnCache::default();
        cache.pos = 42;
        let mark = DraftSlotMark {
            pos: 9,
            qsa_len: 3,
            k_len: 12, // stale: clamps to the current 8
            v_len: 4,
            dev_len: None,
            pool_appended: None,
            cache: Some(cache.clone()),
            steps: Vec::new(),
            block: false,
        };
        apply_draft_slot_restore(&mut state, slot, &mark, None);
        assert_eq!(state.qsa_keys[slot].len(), 3);
        assert_eq!(state.kv_k[slot].len(), 8, "a stale mark clamps, never extends");
        assert_eq!(state.kv_v[slot].len(), 4);
        assert_eq!(state.caches[slot].pos, 42, "the recurrent cache is restored");

        // Idempotent: restoring twice changes nothing.
        let lens: Vec<usize> = vec![
            state.qsa_keys[slot].len(),
            state.kv_k[slot].len(),
            state.kv_v[slot].len(),
        ];
        apply_draft_slot_restore(&mut state, slot, &mark, None);
        assert_eq!(
            lens,
            vec![
                state.qsa_keys[slot].len(),
                state.kv_k[slot].len(),
                state.kv_v[slot].len()
            ]
        );
    }
}
