//! Adapter exposing [`grim_models_transformer::Qwen35`] nextn/MTP draft capability
//! through [`NativeMtp`] (M1/M3/M4 wiring).

use std::sync::Arc;

use grim_core::error::{Error, Result};
use grim_core::model::CausalLm;
use grim_core::session::SessionT;
use grim_models_transformer::Qwen35;
use grim_tensor::{DType, Device, QuantProvenance, Shape, Tensor};

use crate::draft_backbone::DraftBlock;
use crate::native_mtp::NativeMtp;

/// M1+ adapter wrapping a Qwen3.5/3.8 model that has a loaded nextn block.
pub struct Qwen35MtpAdapter {
    inner: Arc<dyn CausalLm>,
}

impl Qwen35MtpAdapter {
    pub fn new(inner: Arc<dyn CausalLm>) -> Self {
        Self { inner }
    }

    pub fn from_qwen35(inner: Arc<Qwen35>) -> Self {
        Self {
            inner: inner as Arc<dyn CausalLm>,
        }
    }

/// The last row of a `[..., hidden]` hidden-state tensor, collapsed to a single
/// row. No-op when there is only one row.
///
/// On a device tensor the row is a VIEW, not a copy: the host path pulled the
/// whole hidden state over PCIe (10 MB at 512 ctx, 640 MB at 32k) on every
/// draft, which made the first-token seed cost grow with the context.
fn last_hidden_row(h: &Tensor) -> Result<Tensor> {
    let dims = h.shape().dims().to_vec();
    let width = dims.last().copied().unwrap_or(0);
    let total = h.shape().elem_count();
    if width == 0 || total <= width {
        return Ok(h.clone());
    }
    let mut nd = dims;
    let upto = nd.len().saturating_sub(1);
    for d in nd.iter_mut().take(upto) {
        *d = 1;
    }
    if let Device::Rocm(ord) = h.device() {
        use grim_tensor::backend::ElementwiseOps as _;
        let dev_b = grim_backend_rocm::RocmDevice::shared(*ord);
        let (row, _shape) = dev_b.narrow_rows(
            h.storage().as_ref(),
            total / width - 1,
            1,
            width,
            &Shape::new(vec![1, width]),
        )?;
        return Ok(Tensor::new(
            row.into(),
            Shape::new(nd),
            DType::F32,
            h.provenance().clone(),
            h.device().clone(),
        ));
    }
    let vals = h.to_vec_f32()?;
    let last = vals[vals.len() - width..].to_vec();
    Ok(grim_backend_cpu::cpu_tensor(last, Shape::new(nd)))
}

/// The nextn cell's rope position for the next draft: the last position the
/// trunk has committed.
///
/// vLLM convention (as documented in strata's MTP layer): cell i pairs the
/// trunk residual at position i with the token at i+1, at rope position i,
/// and predicts i+2. After a window ending at `p` the bonus token is at
/// `p+1`, so the next cell is i = p = `positions.last()`. Every draft entry
/// point must use THIS function: the chained path used to add 1 while the
/// 1-pass path did not.
fn nextn_bonus_pos(positions: &Tensor, trunk_pos: usize) -> Result<u32> {
    let pos = positions
        .to_vec_f32()
        .ok()
        .and_then(|v| v.last().copied())
        .unwrap_or(0.0) as u32;
    // Draft-trails-trunk invariant (gufo review, Am-1): the nextn cell consumes
    // token i+1 with the trunk hidden of position i, so it may never be AHEAD
    // of what the trunk has committed. A position past the frontier reads
    // hidden/KV rows that do not exist yet.
    if pos as usize > trunk_pos {
        return Err(Error::Session(format!(
            "nextn position {pos} is ahead of the trunk frontier {trunk_pos}"
        )));
    }
    Ok(pos)
}

    fn qwen(&self) -> Result<&Qwen35> {
        self.inner
            .as_any()
            .downcast_ref::<Qwen35>()
            .ok_or_else(|| Error::Config("Qwen35MtpAdapter: inner model is not Qwen35".into()))
    }

    pub fn inner(&self) -> &Arc<dyn CausalLm> {
        &self.inner
    }
}

impl grim_core::Model for Qwen35MtpAdapter {
    fn config(&self) -> &dyn grim_core::ModelConfig {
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

impl CausalLm for Qwen35MtpAdapter {
    fn new_session(&self) -> Box<dyn SessionT> {
        self.inner.new_session()
    }

    fn has_recurrent_state(&self) -> bool {
        self.inner.has_recurrent_state()
    }

    fn hidden_size_hint(&self) -> Option<usize> {
        self.inner.hidden_size_hint()
    }

    fn num_layers_hint(&self) -> Option<usize> {
        self.inner.num_layers_hint()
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

impl NativeMtp for Qwen35MtpAdapter {
    fn as_causal_lm(&self) -> &dyn CausalLm {
        self.inner.as_ref()
    }

    fn mtp_depth(&self) -> usize {
        self.qwen().map(|q| q.mtp_depth()).unwrap_or(0)
    }

    fn predict_multi(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
    ) -> Result<DraftBlock> {
        let qwen = self.qwen()?;
        let depth = qwen.mtp_iter_cap();
        if depth == 0 {
            return Ok(empty_block(grim_core::Model::device(qwen)));
        }

        // Run trunk forward to obtain base logits and populate last hidden state.
        let base_logits = self.inner.forward(session, input_ids, positions, &[])?;
        self.predict_multi_after_forward(session, input_ids, positions, &base_logits)
    }

    /// M3: draft from the *already-run* base forward. Never re-runs the base input; doing so
    /// would append the same token at the same position twice and desync the KV cache.
    fn predict_multi_after_forward(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        base_logits: &Tensor,
    ) -> Result<DraftBlock> {
        let qwen = self.qwen()?;
        let depth = qwen.mtp_iter_cap();
        if depth == 0 {
            return Ok(empty_block(grim_core::Model::device(qwen)));
        }

        // Sampled-mode speculation: the draft is `argmax` (a deterministic
        // proposal), so verification must use the exact point-mass rule. That
        // path is gated by GRIM_MTP_SAMPLED (default off); until it is on,
        // decode plainly.
        if !session.sampling_greedy() && !mtp_sampled_enabled() {
            return Ok(empty_block(grim_core::Model::device(qwen)));
        }

        // The trunk hidden state saved by the base forward is the nextn block's input. Without
        // it we cannot draft; return empty and let the caller fall back to a plain step.
        let Some(h_prev) = session.get_last_hidden_state() else {
            return Ok(empty_block(grim_core::Model::device(qwen)));
        };
        // Only the cell at `positions.last()` is drafted, so keep just the last
        // hidden row. After a prefill the hidden carries every prompt row, and
        // running the nextn block + the 248K head over all of them was 50 ms of
        // first-token work (25x this step's weight-read bound).
        let h_prev = Self::last_hidden_row(&h_prev)?;

        let bonus_pos = Self::nextn_bonus_pos(positions, session.current_pos())?;
        // nextn predicts tok_{t+2} conditioned on (embed(tok_{t+1}), h_t), where tok_{t+1}
        // is the token the trunk predicts for the next position. Greedy and sampled
        // arms both use argmax(base_logits): the sampled arm used `last_sampled_token`
        // (the token at position t, one behind) and its drafts were near-zero
        // probability under the target (measured p_d 1e-4 vs 0.2-0.7 argmax).
        let vocab_size = qwen.cfg.vocab_size;
        let bonus_token = if vocab_size > 0 {
            grim_models_transformer::Qwen35::argmax_last_logits(base_logits, vocab_size)
                .unwrap_or_else(|_| {
                    let input_vec = input_ids.to_vec_f32().unwrap_or_default();
                    input_vec.last().copied().unwrap_or(0.0) as u32
                })
        } else {
            let input_vec = input_ids.to_vec_f32().unwrap_or_default();
            input_vec.last().copied().unwrap_or(0.0) as u32
        };

        // Trunk seed is post-output_norm hidden (`h_nextn`-equivalent, llama.cpp qwen3next /
        // Strata normed-seed contract); nextn applies its own enorm/hnorm in forward_step.
        // TODO(gpu-verify): confirm acceptance/identity on clean sequential GPUs.
        let (mut tokens, step_logits, confidence) = qwen.predict_nextn_draft(
            bonus_token,
            &h_prev,
            bonus_pos.saturating_add(1),
            depth,
        )?;

        // A/B lever (GRIM_MTP_DRAFT_PENALTY=1): the draft head argmaxes RAW
        // logits while the target samples under `repeat_penalty`, so the draft
        // can propose a token the target then penalizes away. Re-argmax each
        // draft row after applying the same penalty over the same history
        // convention as the verify (generated + bonus + drafts[..row]).
        if std::env::var("GRIM_MTP_DRAFT_PENALTY").as_deref() == Ok("1")
            && !tokens.is_empty()
            && vocab_size > 0
        {
            let rp = session.repeat_penalty();
            if rp != 1.0 {
                let mut hist: Vec<u32> = session.generated_history().to_vec();
                hist.push(bonus_token);
                for (i, logits) in step_logits.iter().enumerate() {
                    if let Ok(v) = logits.to_vec_f32() {
                        if v.len() >= vocab_size {
                            let row = &v[v.len() - vocab_size..];
                            let pen = grim_tensor::apply_repeat_penalty(row, rp, &hist);
                            let (best, _) = pen.iter().enumerate().fold(
                                (0usize, f32::NEG_INFINITY),
                                |(bi, bv), (j, &x)| if x > bv { (j, x) } else { (bi, bv) },
                            );
                            tokens[i] = best as u32;
                        }
                    }
                    if let Some(t) = tokens.get(i) {
                        hist.push(*t);
                    }
                }
            }
        }

        if tokens.is_empty() {
            return Ok(DraftBlock { point_mass: false,
                tokens: vec![],
                base_logits: empty_block(grim_core::Model::device(qwen)).base_logits,
                confidence: vec![],
            });
        }

        // The proposal tokens are deterministic argmax rows (`q = delta_d`),
        // independent of whether the target session is greedy or sampled.
        // Point-mass verification (`hooks::verify::point_mass_path_with_params`)
        // does not read `DraftBlock.base_logits` — skip the 1 MB/token D2H copy.
        //
        // Historical note: an earlier experiment saw the delta rule reject
        // almost every sampled draft because `bonus_token` was conditioned on
        // `last_sampled_token` (off by one position, yielding p(d) ~ 1e-4).
        // With `bonus_token = argmax(base_logits)` above, p(d) is 0.2–0.7 and
        // point-mass verification is both high-acceptance and 100% lossless.
        let base_logits = empty_block(grim_core::Model::device(qwen)).base_logits;

        Ok(DraftBlock {
            point_mass: true,
            // Real per-position top-1 softmax probabilities (empty when no
            // width consumer is enabled, in which case the honest default is
            // 1.0 = "no information"). The width scheduler treats a missing
            // entry as `default_confidence`.
            confidence: if confidence.is_empty() {
                vec![1.0; tokens.len()]
            } else {
                confidence
            },
            tokens,
            base_logits,
        })
    }


    // ─── M2 graph hooks ────────────────────────────────────
    // Folded onto NativeMtp in the 2026-12-24 merge (the M2GraphProvider
    // split is gone); unreachable through &dyn NativeMtp before.
    fn supports_m2_graph(&self) -> bool {
        true
    }

    fn forward_m2_graph(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        session: &mut dyn SessionT,
        tokens: &[u32],
        pos: u32,
    ) -> Result<Option<Tensor>> {
        let out = self.qwen()?.run_m2_graph_step(graph_slot, session, tokens, pos)?;
        if std::env::var_os("GRIM_M2_DEBUG").is_some() {
            if let Some(t) = out.as_ref() {
                let v = *t.shape().dims().last().unwrap_or(&0);
                if let Ok(flat) = t.to_vec_f32() {
                    for r in 0..2usize.min(flat.len() / v.max(1)) {
                        let row = &flat[r * v..(r + 1) * v];
                        let mut idx: Vec<usize> = (0..v).collect();
                        idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                        eprintln!(
                            "[m2dbg] pos={pos} row={r} top2=[{}:{:.3},{}:{:.3}]",
                            idx[0], row[idx[0]], idx[1], row[idx[1]]
                        );
                    }
                }
            }
            if let Some(g) = graph_slot.as_mut().and_then(|a| a.downcast_mut::<grim_backend_rocm::FullDecodeGraph>()) {
                use grim_tensor::BackendStorage as _;
                let mut sc4 = [0f32; 4];
                if g.buffers.sc_state[0].bytes() >= 16 {
                    if let Some(p) = g.buffers.sc_state[0].device_ptr() {
                        // SAFETY: `p` is the device pointer of a live RocmStorage
                        // whose byte length is >= 16 (checked above); `sc4` is a
                        // 16-byte host buffer, and D2H copy size matches both.
                        unsafe { grim_backend_rocm::hipMemcpy(sc4.as_mut_ptr() as *mut std::ffi::c_void, p as *const std::ffi::c_void, 16, grim_backend_rocm::HipMemcpyKind::DeviceToHost) };
                    }
                }
                let mut kd4 = [0f32; 4];
                if let Some(k0) = g.buffers.kda[0].as_ref() {
                    if k0.state.bytes() >= 16 {
                        if let Some(p) = k0.state.device_ptr() {
                            // SAFETY: `p` is the device pointer of a live
                            // RocmStorage with >= 16 bytes (checked above);
                            // `kd4` is a 16-byte host buffer.
                            unsafe { grim_backend_rocm::hipMemcpy(kd4.as_mut_ptr() as *mut std::ffi::c_void, p as *const std::ffi::c_void, 16, grim_backend_rocm::HipMemcpyKind::DeviceToHost) };
                        }
                    }
                }
                eprintln!("[m2state] cursor={} sc4={:?} kd4={:?}",
                    g.buffers.current_pos, sc4, kd4);
            }
        }
        Ok(out)
    }

    fn restore_m2_graph_recurrent(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        self.qwen()?.restore_graph_recurrent(graph_slot)
    }

    fn prewarm_m2_graph(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        let qwen = self.qwen()?;
        qwen.prewarm_m2_graph(graph_slot)
    }

    fn reset_for_new_session(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        self.qwen()?.reset_session_state(graph_slot)
    }

    fn publish_m2_graph_hidden_row(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        session: &mut dyn SessionT,
        row: usize,
    ) -> Result<()> {
        self.qwen()?.publish_graph_hidden_row(graph_slot, session, row)
    }

    fn rollback_m2_graph_to_accepted(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        base_pos: u32,
        accepted_tokens: usize,
    ) -> Result<bool> {
        // X1: the checked variant reports whether state was actually restored
        // to `base_pos + accepted_tokens`. Returning an unconditional `true`
        // hid an empty graph slot from the wrapper, which then skipped the
        // eager rebuild on a no-op rollback (dirty state carried forward).
        self.qwen()?
            .rollback_graph_to_accepted_checked(graph_slot, base_pos, accepted_tokens)
    }

    fn commit_m2_graph_spec_state(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
    ) -> Result<()> {
        self.qwen()?.commit_graph_spec_state(graph_slot)
    }

    fn supports_replay_binding(&self) -> bool {
        true
    }

    fn forward_tree(
        &self,
        session: &mut dyn SessionT,
        tokens: &[u32],
        depths: &[usize],
        parents: &[u32],
        base_pos: u32,
        adapters: &[grim_core::model::AdapterHandle],
    ) -> Result<Option<Tensor>> {
        self.qwen()?
            .forward_tree(session, tokens, depths, parents, base_pos, adapters)
    }

    fn append_replay_record(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        token: u32,
        pos: u32,
    ) -> Result<()> {
        grim_models_transformer::Qwen35::append_graph_replay_record(graph_slot, token, pos)
    }

    fn commit_replay_records(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        accepted: usize,
    ) -> Result<()> {
        grim_models_transformer::Qwen35::commit_graph_replay_records(graph_slot, accepted)
    }

    fn enqueue_chained_draft(
        &self,
        _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        session: &mut dyn SessionT,
        _input_ids: &Tensor,
        positions: &Tensor,
        emitted_logits: &Tensor,
    ) -> Result<bool> {
        let qwen = self.qwen()?;
        let Some(nextn) = qwen.nextn.as_ref() else {
            return Ok(false);
        };
        let debug = std::env::var_os("GRIM_MTP_DEBUG").is_some();
        // Greedy-only: the bonus token is argmax of the last emitted row.
        if !session.sampling_greedy() {
            return Ok(false);
        }
        let vocab_size = qwen.cfg.vocab_size;
        let bonus_tok =
            grim_models_transformer::Qwen35::argmax_last_logits(emitted_logits, vocab_size)
                .unwrap_or(0);
        let Some(h_prev) = session.get_last_hidden_state() else {
            return Ok(false);
        };
        // Same position contract as predict_multi_after_forward.
        let bonus_pos = Self::nextn_bonus_pos(positions, session.current_pos())?;
        let mut cache_guard = nextn.cache.lock().unwrap_or_else(|e| e.into_inner());
        let (ref mut cache_opt, ref mut pos_log) = *cache_guard;
        let cache = cache_opt
            .get_or_insert_with(|| grim_models_transformer::qwen35::Qwen35LayerCache::new(&qwen.cfg));
        let persist_kv = !matches!(
            std::env::var("GRIM_MTP_NEXTN_KV_PERSIST").as_deref(),
            Ok("0") | Ok("false") | Ok("off")
        );
        if !persist_kv || bonus_pos == 0 {
            cache.current_pos = 0;
            pos_log.clear();
        } else {
            let valid_len = pos_log.iter().take_while(|&&p| p < bonus_pos).count();
            pos_log.truncate(valid_len);
            cache.current_pos = valid_len;
        }
        let ok = qwen.draft_nextn_enqueue_chained(nextn, bonus_tok, &h_prev, bonus_pos, cache, debug)?;
        pos_log.push(bonus_pos);
        if debug {
            eprintln!("[chain-debug] adapter enqueue ok={ok} bonus_tok={bonus_tok} pos={bonus_pos}");
        }
        Ok(ok)
    }

    fn forward_m2_graph_chained(
        &self,
        graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        session: &mut dyn SessionT,
        base_token: u32,
        pos: u32,
    ) -> Result<Option<Tensor>> {
        let qwen = self.qwen()?;
        let Some(nextn) = qwen.nextn.as_ref() else {
            return Ok(None);
        };
        qwen.run_m2_graph_step_chained(graph_slot, session, nextn, base_token, pos)
    }

    fn read_chained_draft_token(&self, _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>) -> u32 {
        let Ok(qwen) = self.qwen() else { return 0 };
        let Some(nextn) = qwen.nextn.as_ref() else { return 0 };
        qwen.read_chained_draft_token(nextn)
    }

    fn drain_chained_draft(&self, _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>) {
        let Ok(qwen) = self.qwen() else { return };
        let Some(nextn) = qwen.nextn.as_ref() else { return };
        qwen.drain_chained_draft(nextn)
    }
}

/// Sampled (T>0) MTP is enabled by `GRIM_MTP_SAMPLED=1` (default OFF).
/// Verification for these deterministic proposals is the exact point-mass rule.
fn mtp_sampled_enabled() -> bool {
    matches!(
        std::env::var("GRIM_MTP_SAMPLED").as_deref(),
        Ok("1") | Ok("true") | Ok("on")
    )
}

fn empty_block(device: &Device) -> DraftBlock {
    let storage = std::sync::Arc::new(grim_backend_cpu::CpuStorage::new(
        vec![0.0f32],
        Shape::new(vec![1, 1]),
        DType::F32,
    )) as std::sync::Arc<dyn grim_tensor::BackendStorage>;
    DraftBlock { point_mass: false,
        tokens: vec![],
        base_logits: Tensor::new(
            storage,
            Shape::new(vec![1, 1]),
            DType::F32,
            QuantProvenance::GrimNative,
            device.clone(),
        ),
        confidence: vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pos_t(v: &[f32]) -> Tensor {
        grim_backend_cpu::cpu_tensor(v.to_vec(), Shape::new(vec![v.len()]))
    }

    /// Both draft entry points call this one helper, so they cannot disagree;
    /// this pins its semantics: the cell index is the last committed position.
    #[test]
    fn nextn_bonus_pos_is_the_last_position() {
        // A verify window [base@p, draft@p+1]: the next cell is i = p+1.
        assert_eq!(Qwen35MtpAdapter::nextn_bonus_pos(&pos_t(&[8.0, 9.0]), 9).unwrap(), 9);
        assert_eq!(Qwen35MtpAdapter::nextn_bonus_pos(&pos_t(&[42.0]), 42).unwrap(), 42);
        // Degenerate input falls back to 0 instead of panicking.
        assert_eq!(Qwen35MtpAdapter::nextn_bonus_pos(&pos_t(&[]), 0).unwrap(), 0);
        // A draft ahead of the trunk frontier is rejected (Am-1).
        assert!(Qwen35MtpAdapter::nextn_bonus_pos(&pos_t(&[8.0, 9.0]), 8).is_err());
    }
}
