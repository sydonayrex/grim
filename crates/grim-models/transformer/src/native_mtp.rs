//! Native Multi-Token Prediction (MTP) implementation for transformer models.
//! Real MTP employs dedicated autoregressive prediction heads $k \in [1..D]$: each head $k$ takes the.

use grim_backend_cpu::cpu_tensor;
use grim_core::error::{Error, Result};
use grim_core::model::{AdapterHandle, CausalLm};
use grim_core::session::SessionT;
use grim_core::{Model, ModelConfig};
use grim_nn::{Linear, RmsNorm, WeightSource};
use grim_tensor::{ArithType, Device, Shape, Tensor};

use crate::Llama;

/// Hard ceiling on speculative draft iterations per step.
///
/// Every extra row costs a full head forward inside the verify window and the
/// measured curve turns over past this (27B GSQ-RCO: 75/45/35/19 tok/s at
/// depth 1/2/3/4). No checkpoint, environment variable or config may raise it.
pub const MTP_MAX_DRAFT_DEPTH: usize = 4;

/// MTP depth control trait for speculative decoding.
pub trait MtpDepthProvider: Send + Sync {
    /// How many extra speculative tokens this model predicts per forward step.
    fn mtp_depth(&self) -> usize;

    /// Autoregressively predict `mtp_depth()` speculative candidate tokens
    /// using genuine MTP projection and LM head layers.
    ///
    /// This runs the trunk forward itself. Callers that already ran the base
    /// forward must use [`MtpDepthProvider::predict_mtp_tokens_after_forward`]
    /// instead, or the same input token is appended to the KV cache twice.
    fn predict_mtp_tokens(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
    ) -> Result<Vec<u32>>;

    /// Same prediction as [`MtpDepthProvider::predict_mtp_tokens`], but using a base forward
    /// that the caller already executed (`base_logits`) and the session's already-set last
    /// hidden state. Must not run another trunk forward.
    fn predict_mtp_tokens_after_forward(
        &self,
        session: &mut dyn SessionT,
        base_logits: &Tensor,
    ) -> Result<Vec<u32>>;

    /// Per-draft-token confidence from the most recent
    /// [`MtpDepthProvider::predict_mtp_tokens_after_forward`] call (top-1
    /// softmax probability of each draft row). Empty when the provider has no
    /// estimate; callers fall back to 1.0.
    fn last_draft_confidence(&self) -> Vec<f32> {
        Vec::new()
    }
}

/// A single Multi-Token Prediction (MTP) stage.
/// Fuses previous hidden state $h \in \mathbb{R}^D$ and previous token embedding $e \in \mathbb{R}^D$ via.
pub struct MtpLayer {
    /// Projection from concatenated $[h, e]$ ($2D \to D$).
    pub proj: Linear,
    /// RMS normalization applied to the projected hidden state.
    pub norm: RmsNorm,
    /// Output projection mapping hidden state to vocabulary logits ($D \to V$).
    pub lm_head: Linear,
    /// Model hidden dimension ($D$).
    pub hidden_size: usize,
    /// Vocabulary size ($V$).
    pub vocab_size: usize,
}

impl MtpLayer {
    /// Load an MTP stage from checkpoint weight source.
    /// # Contract Fails loudly if MTP projection layers or LM head are not found in.
    pub fn load(
        ws: &WeightSource<'_>,
        hidden_size: usize,
        vocab_size: usize,
        eps: f32,
    ) -> Result<Self> {
        let proj = Linear::load_shape(&ws.scoped("fc_hidden"), [hidden_size, hidden_size])
            .or_else(|_| Linear::load_shape(&ws.scoped("proj"), [hidden_size * 2, hidden_size]))?;
        let norm = RmsNorm::load(&ws.scoped("pre_fc_norm_hidden"), hidden_size, eps)
            .or_else(|_| RmsNorm::load(&ws.scoped("norm"), hidden_size, eps))?;
        let lm_head = Linear::load_shape(&ws.scoped("lm_head"), [hidden_size, vocab_size])?;
        Ok(Self {
            proj,
            norm,
            lm_head,
            hidden_size,
            vocab_size,
        })
    }

    /// Construct an MTP stage with random/mock weights for testing.
    pub fn random(hidden_size: usize, vocab_size: usize, eps: f32) -> Self {
        let proj_w = cpu_tensor(
            vec![0.01f32; hidden_size * (hidden_size * 2)],
            Shape::new(vec![hidden_size, hidden_size * 2]),
        );
        let proj = Linear::from_tensor(proj_w, None);

        let norm = RmsNorm {
            weight: cpu_tensor(vec![1.0f32; hidden_size], Shape::new(vec![hidden_size])),
            eps,
        };

        let lm_head_w = cpu_tensor(
            vec![0.01f32; vocab_size * hidden_size],
            Shape::new(vec![vocab_size, hidden_size]),
        );
        let lm_head = Linear::from_tensor(lm_head_w, None);

        Self {
            proj,
            norm,
            lm_head,
            hidden_size,
            vocab_size,
        }
    }

    /// Forward pass through the MTP stage: computes $h_{\text{next}} =
    /// \text{Norm}(W_{\text{proj}} \cdot [h, e])$ and $\text{logits} = W_{\text{head}} \cdot h_{\text{next}}$.
    pub fn forward(&self, h: &[f32], e: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        if h.len() != self.hidden_size || e.len() != self.hidden_size {
            return Err(Error::Session(format!(
                "MtpLayer::forward dimension mismatch: expected h={}, e={}, got h={}, e={}",
                self.hidden_size,
                self.hidden_size,
                h.len(),
                e.len()
            )));
        }

        let mut concat = Vec::with_capacity(self.hidden_size * 2);
        concat.extend_from_slice(h);
        concat.extend_from_slice(e);

        let concat_cpu = cpu_tensor(concat, Shape::new(vec![1, self.hidden_size * 2]));
        let target_dev = self.proj.weight.device();
        let concat_t = grim_nn::modules::move_to_device(&concat_cpu, target_dev)?;

        let projected = self.proj.forward(&concat_t)?;
        let normed = self.norm.forward(&projected)?;
        let logits = self.lm_head.forward(&normed)?;

        let h_next = normed.to_vec_f32()?;
        let logits_vec = logits.to_vec_f32()?;
        Ok((h_next, logits_vec))
    }

    /// Device-native forward pass through the MTP stage: computes $h_{\text{next}} =
    /// \text{Norm}(W_{\text{proj}} \cdot [h, e])$ and $\text{logits} = W_{\text{head}} \cdot h_{\text{next}}$.
    pub fn forward_tensor(&self, h: &[f32], e: &[f32]) -> Result<(Tensor, Tensor)> {
        let (h_next_vec, logits_vec) = self.forward(h, e)?;
        let target_dev = self.proj.weight.device();
        let h_t = grim_nn::modules::move_to_device(
            &cpu_tensor(h_next_vec, Shape::new(vec![1, self.hidden_size])),
            target_dev,
        )?;
        let l_t = grim_nn::modules::move_to_device(
            &cpu_tensor(logits_vec, Shape::new(vec![1, self.vocab_size])),
            target_dev,
        )?;
        Ok((h_t, l_t))
    }

    /// One autoregressive MTP step: returns `(h_next, argmax(logits))`.
    /// GPU-first: the vocabulary logits never cross to host - the argmax runs on the device.
    pub fn forward_step(&self, h: &[f32], e: &[f32]) -> Result<(Vec<f32>, u32)> {
        if h.len() != self.hidden_size || e.len() != self.hidden_size {
            return Err(Error::Session(format!(
                "MtpLayer::forward dimension mismatch: expected h={}, e={}, got h={}, e={}",
                self.hidden_size,
                self.hidden_size,
                h.len(),
                e.len()
            )));
        }

        let target_dev = self.proj.weight.device();
        let h_t = grim_nn::modules::move_to_device(
            &cpu_tensor(h.to_vec(), Shape::new(vec![1, self.hidden_size])),
            target_dev,
        )?;
        let e_t = grim_nn::modules::move_to_device(
            &cpu_tensor(e.to_vec(), Shape::new(vec![1, self.hidden_size])),
            target_dev,
        )?;
        let (h_next_t, next_token) = self.forward_step_tensor(&h_t, &e_t)?;
        Ok((h_next_t.to_vec_f32()?, next_token))
    }

    /// Fully device-resident MTP step: takes `h` [1, D] and `e` [1, D] on device,
    /// fuses them via on-device concatenation, computes projection, norm, and lm_head,
    /// and performs on-device argmax. Only the predicted token ID is returned to the host.
    pub fn forward_step_tensor(&self, h: &Tensor, e: &Tensor) -> Result<(Tensor, u32)> {
        let concat_t = grim_nn::modules::concat_2d_horizontal_on_device(h, e)?;
        let projected = self.proj.forward(&concat_t)?;
        let normed = self.norm.forward(&projected)?;
        let logits = self.lm_head.forward(&normed)?;
        let next_token = argmax_last_row_device(&logits, self.vocab_size)?;
        Ok((normed, next_token))
    }
}

/// Llama model with genuine Multi-Token Prediction (MTP) layers.
pub struct LlamaMtp {
    pub base: Llama,
    pub mtp_layers: Vec<MtpLayer>,
}

impl LlamaMtp {
    pub fn new(base: Llama, mtp_layers: Vec<MtpLayer>) -> Self {
        Self { base, mtp_layers }
    }

    pub fn new_random(base: Llama, depth: usize) -> Self {
        let hidden_size = base.cfg.hidden_size;
        let vocab_size = base.cfg.vocab_size;
        let eps = base.cfg.rms_norm_eps;
        let mtp_layers = (0..depth)
            .map(|_| MtpLayer::random(hidden_size, vocab_size, eps))
            .collect();
        Self { base, mtp_layers }
    }
}

impl Model for LlamaMtp {
    fn config(&self) -> &dyn ModelConfig {
        self.base.config()
    }
    fn device(&self) -> &Device {
        self.base.device()
    }
    fn param_arith(&self) -> ArithType {
        self.base.param_arith()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl CausalLm for LlamaMtp {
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
        self.base.forward(session, input_ids, positions, adapters)
    }
}

impl MtpDepthProvider for LlamaMtp {
    fn mtp_depth(&self) -> usize {
        self.mtp_layers.len()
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
        let vocab_size = self.base.cfg.vocab_size;
        let hidden_size = self.base.cfg.hidden_size;

        if base_logits.shape().elem_count() == 0 || vocab_size == 0 {
            return Ok(vec![]);
        }

        // Device-side argmax over the final position's vocab row — the
        // [seq, vocab] logits tensor never crosses to host.
        let mut curr_token = argmax_last_row_device(base_logits, vocab_size)?;

        // Retrieve last hidden state from session or approximate from a
        // single-row embedding gather (never the whole table).
        let mut curr_h = if let Some(last_h) = session.get_last_hidden_state() {
            grim_nn::modules::slice_last_row_2d_on_device(&last_h)?
        } else {
            embedding_row_tensor(
                &self.base.tok_embeddings.weight,
                curr_token,
                hidden_size,
                vocab_size,
            )?
        };

        let mut tokens = Vec::with_capacity(self.mtp_layers.len());
        for layer in &self.mtp_layers {
            let curr_e = embedding_row_tensor(
                &self.base.tok_embeddings.weight,
                curr_token,
                hidden_size,
                vocab_size,
            )?;
            let (next_h, next_token) = layer.forward_step_tensor(&curr_h, &curr_e)?;
            tokens.push(next_token);
            curr_h = next_h;
            curr_token = next_token;
        }

        Ok(tokens)
    }
}

/// Returns `true` when the Flash-Next MTP head should be loaded: `GRIM_FLASH_MTP`
/// is truthy (`1` or `true`), or `GRIM_MTP` explicitly asks for MTP. `auto` is
/// deliberately NOT enough: loading the head costs VRAM, and `auto` must not
/// change a run that works without it.
#[inline]
pub fn flash_mtp_enabled() -> bool {
    flash_mtp_requested(
        std::env::var("GRIM_FLASH_MTP").ok().as_deref(),
        std::env::var("GRIM_MTP").ok().as_deref(),
    )
}

/// Pure switch combination behind [`flash_mtp_enabled`], testable without the
/// environment. `GRIM_MTP=on|1|true` is an explicit request; `auto` is not.
pub fn flash_mtp_requested(flash: Option<&str>, mtp: Option<&str>) -> bool {
    fn norm(v: Option<&str>) -> Option<String> {
        v.map(|s| s.trim().to_ascii_lowercase())
    }
    let flash = norm(flash);
    let mtp = norm(mtp);
    // GRIM_FLASH_MTP keeps its historical polarity: 1/true only.
    let flash_on = matches!(flash.as_deref(), Some("1" | "true"));
    let mtp_on = matches!(mtp.as_deref(), Some("1" | "true" | "on"));
    flash_on || mtp_on
}

/// Qwen3.8-Flash-Next model with genuine Multi-Token Prediction (MTP) layers
/// and optional wide-stream Hyper-Connection MTP (`grim_nn::MtpHcBlock`).
pub struct Qwen38FlashNextMtp {
    pub base: crate::qwen4exp_flash_next::Qwen38FlashNext,
    pub mtp_layers: Vec<MtpLayer>,
    pub mtp_hc: Option<grim_nn::MtpHcBlock>,
    pub hc_draft_depth: usize,
}

impl Qwen38FlashNextMtp {
    pub fn new(
        base: crate::qwen4exp_flash_next::Qwen38FlashNext,
        mtp_layers: Vec<MtpLayer>,
    ) -> Self {
        Self {
            base,
            mtp_layers,
            mtp_hc: None,
            hc_draft_depth: 0,
        }
    }

    pub fn with_mtp_hc(
        base: crate::qwen4exp_flash_next::Qwen38FlashNext,
        mtp_hc: grim_nn::MtpHcBlock,
        draft_depth: usize,
    ) -> Self {
        Self {
            base,
            mtp_layers: Vec::new(),
            mtp_hc: Some(mtp_hc),
            hc_draft_depth: draft_depth,
        }
    }

    pub fn new_random(base: crate::qwen4exp_flash_next::Qwen38FlashNext, depth: usize) -> Self {
        let hidden_size = base.cfg.hidden_size;
        let vocab_size = base.cfg.vocab_size;
        let eps = base.cfg.rms_norm_eps;
        let mtp_layers = (0..depth)
            .map(|_| MtpLayer::random(hidden_size, vocab_size, eps))
            .collect();
        Self {
            base,
            mtp_layers,
            mtp_hc: None,
            hc_draft_depth: 0,
        }
    }

    pub fn new_random_hc(base: crate::qwen4exp_flash_next::Qwen38FlashNext, depth: usize) -> Self {
        let hc = grim_nn::MtpHcBlock::seeded(
            base.cfg.hc_count.max(1),
            base.cfg.hidden_size,
            base.cfg.rms_norm_eps,
            42,
        );
        Self::with_mtp_hc(base, hc, depth)
    }

    /// Runs a multi-token speculative verification forward (`K + 1` tokens)
    /// while forcing `session.set_full_output_logits(true)` so Q1a
    /// (`GRIM_FLASH_LAST_ROW_LMHEAD=1`) never slices away draft-position logits,
    /// then restores the previous `full_output_logits` flag.
    pub fn verify_draft_tokens(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        adapters: &[AdapterHandle],
    ) -> Result<Tensor> {
        let prev_full = session.full_output_logits();
        session.set_full_output_logits(true);
        let res = self.base.forward(session, input_ids, positions, adapters);
        session.set_full_output_logits(prev_full);
        res
    }
}

impl Model for Qwen38FlashNextMtp {
    fn config(&self) -> &dyn ModelConfig {
        self.base.config()
    }
    fn device(&self) -> &Device {
        self.base.device()
    }
    fn param_arith(&self) -> ArithType {
        self.base.param_arith()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl CausalLm for Qwen38FlashNextMtp {
    fn new_session(&self) -> Box<dyn SessionT> {
        self.base.new_session()
    }

    fn has_recurrent_state(&self) -> bool {
        self.base.has_recurrent_state()
    }

    fn forward(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        adapters: &[AdapterHandle],
    ) -> Result<Tensor> {
        self.base.forward(session, input_ids, positions, adapters)
    }
}

impl MtpDepthProvider for Qwen38FlashNextMtp {
    fn mtp_depth(&self) -> usize {
        if self.mtp_hc.is_some() && grim_nn::mtp_hc_enabled() {
            self.hc_draft_depth
        } else {
            self.mtp_layers.len()
        }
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
        let vocab_size = self.base.cfg.vocab_size;
        let hidden_size = self.base.cfg.hidden_size;

        if base_logits.shape().elem_count() == 0 || vocab_size == 0 {
            return Ok(vec![]);
        }

        let mut curr_token = argmax_last_row_device(base_logits, vocab_size)?;

        if let Some(ref hc) = self.mtp_hc {
            if grim_nn::mtp_hc_enabled() && self.hc_draft_depth > 0 {
                if let Some(wide_h) = session.get_last_wide_hidden_state() {
                    let wide_dim = hc.hc_count * hc.hidden_size;
                    let wide_row = if wide_h.shape().dims().last() == Some(&wide_dim) {
                        wide_h
                    } else {
                        // Tile narrow hidden across hc_count sub-streams if trunk ran narrow.
                        let last = grim_nn::modules::slice_last_row_2d_on_device(&wide_h)?;
                        let v = last.to_vec_f32()?;
                        let mut tiled = Vec::with_capacity(wide_dim);
                        for _ in 0..hc.hc_count {
                            tiled.extend_from_slice(&v[..hc.hidden_size.min(v.len())]);
                        }
                        grim_nn::modules::move_to_device(
                            &cpu_tensor(tiled, Shape::new(vec![1, wide_dim])),
                            last.device(),
                        )?
                    };
                    let mut carry = grim_nn::MtpHcCarry::new(
                        wide_row.device(),
                        hc.hc_count,
                        hc.hidden_size,
                    )?;
                    let (toks, _) = hc.draft_k_tokens(
                        &wide_row,
                        curr_token,
                        session.current_pos() as u32,
                        self.hc_draft_depth,
                        &self.base.tok_embeddings.weight,
                        vocab_size,
                        &self.base.output,
                        &mut carry,
                        |w, _| Ok(w.clone()),
                    )?;
                    return Ok(toks);
                }
            }
        }

        let mut curr_h = if let Some(last_h) = session.get_last_hidden_state() {
            grim_nn::modules::slice_last_row_2d_on_device(&last_h)?
        } else {
            embedding_row_tensor(
                &self.base.tok_embeddings.weight,
                curr_token,
                hidden_size,
                vocab_size,
            )?
        };

        let mut tokens = Vec::with_capacity(self.mtp_layers.len());
        for layer in &self.mtp_layers {
            let curr_e = embedding_row_tensor(
                &self.base.tok_embeddings.weight,
                curr_token,
                hidden_size,
                vocab_size,
            )?;
            let (next_h, next_token) = layer.forward_step_tensor(&curr_h, &curr_e)?;
            tokens.push(next_token);
            curr_h = next_h;
            curr_token = next_token;
        }

        Ok(tokens)
    }
}

// Helpers

fn argmax(slice: &[f32]) -> usize {
    let mut best_idx = 0;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

/// Argmax of the LAST `[*, vocab]` row of `logits`, on the tensor's device.
/// Stages only that row D2D (`copy_slice_range`) and runs the `argmax` kernel; falls back to a.
fn argmax_last_row_device(logits: &Tensor, vocab_size: usize) -> Result<u32> {
    if vocab_size == 0 {
        return Err(Error::Session("argmax over empty vocabulary".into()));
    }
    let total = logits.shape().elem_count();
    if total == 0 || total < vocab_size {
        return Err(Error::Session(format!(
            "argmax_last_row_device: logits has {total} elements, vocab {vocab_size}"
        )));
    }
    let rows = total / vocab_size;
    let dev = grim_nn::modules::pick_device_for_storage_device(logits.device());
    if let Ok(scratch) =
        dev.alloc_storage(&Shape::new(vec![1, vocab_size]), grim_tensor::DType::F32)
    {
        if dev
            .copy_slice_range(
                scratch.as_ref(),
                0,
                logits.storage().as_ref(),
                (rows - 1) * vocab_size,
                vocab_size,
            )
            .is_ok()
        {
            if let Ok(idx) = dev.argmax(scratch.as_ref()) {
                return Ok(idx);
            }
        }
    }
    // Fallback: pull only the final vocab row.
    let all = logits.to_vec_f32()?;
    let offset = all.len().saturating_sub(vocab_size);
    Ok(argmax(&all[offset..]) as u32)
}

/// Single-row embedding gather: pulls exactly one hidden-size row from the table (via the device gather kernel), never the whole vocab×hidden table.
/// OOV tokens clamp to row 0 (matches the legacy host helper).
fn embedding_row_tensor(
    weight: &Tensor,
    tok: u32,
    hidden_size: usize,
    vocab_size: usize,
) -> Result<Tensor> {
    let tok = if (tok as usize) < vocab_size { tok } else { 0 };
    Ok(grim_nn::embedding_gather_on_device(
        weight,
        &[tok],
        1,
        hidden_size,
    )?)
}

// Tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LlamaConfig;

    #[test]
    fn test_llama_mtp_creation_and_prediction() {
        let base_cfg = LlamaConfig {
            vocab_size: 64,
            hidden_size: 32,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 16,
            num_layers: 1,
            intermediate_size: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq_len: 32,
            partial_rotary_factor: 1.0,
            yarn: None,
            ..Default::default()
        };
        let base = Llama::random(Device::Cpu, base_cfg);
        let mtp = LlamaMtp::new_random(base, 2);

        assert_eq!(mtp.mtp_depth(), 2);

        let mut session = mtp.new_session();
        let input_ids = cpu_tensor(vec![3.0, 7.0], Shape::new(vec![2]));
        let positions = cpu_tensor(vec![0.0, 1.0], Shape::new(vec![2]));

        let tokens = mtp
            .predict_mtp_tokens(session.as_mut(), &input_ids, &positions)
            .unwrap();
        assert_eq!(tokens.len(), 2);
        for &tok in &tokens {
            assert!(tok < 64);
        }
    }

    #[test]
    fn test_qwen4exp_flash_next_mtp_creation_and_prediction() {
        let cfg = crate::qwen4exp_flash_next::Qwen38FlashNextConfig {
            vocab_size: 128,
            hidden_size: 64,
            num_layers: 1,
            ngram_vocab_size: Some(64),
            ngram_dim: Some(16),
            ..Default::default()
        };
        let base = crate::qwen4exp_flash_next::Qwen38FlashNext::random(Device::Cpu, cfg);
        let mtp = Qwen38FlashNextMtp::new_random(base, 3);
        assert_eq!(mtp.mtp_depth(), 3);

        let mut session = mtp.new_session();
        let input_ids = cpu_tensor(vec![5.0, 12.0], Shape::new(vec![2]));
        let positions = cpu_tensor(vec![0.0, 1.0], Shape::new(vec![2]));

        let tokens = mtp
            .predict_mtp_tokens(session.as_mut(), &input_ids, &positions)
            .unwrap();
        assert_eq!(tokens.len(), 3);
        for &tok in &tokens {
            assert!(tok < 128);
        }

        // Verify that the trunk forward pass populated the real contextual hidden state in session
        let trunk_last_h = session.get_last_hidden_state();
        assert!(
            trunk_last_h.is_some(),
            "trunk forward must populate session.last_hidden_state"
        );
        let h_dims = trunk_last_h.unwrap().shape().dims().to_vec();
        assert_eq!(h_dims, vec![2, 64]);
    }
}

#[cfg(test)]
mod flash_mtp_switch_tests {
    use super::*;

    /// The head-load switch table. `GRIM_MTP=on` is an explicit request (the
    /// Qwen4 checkpoint carries its nextn block); `auto` stays opt-in.
    #[test]
    fn explicit_mtp_request_loads_the_head() {
        assert!(flash_mtp_requested(Some("1"), None));
        assert!(flash_mtp_requested(Some("true"), None));
        assert!(!flash_mtp_requested(Some("0"), None));
        assert!(flash_mtp_requested(None, Some("on")));
        assert!(flash_mtp_requested(None, Some("1")));
        assert!(flash_mtp_requested(None, Some("true")));
        assert!(!flash_mtp_requested(None, Some("auto")));
        assert!(!flash_mtp_requested(None, Some("off")));
        assert!(!flash_mtp_requested(None, None));
    }
}
