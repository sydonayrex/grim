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
use grim_core::error::Result;
use grim_nn::{Linear, RmsNorm, TensorParallelConfig, WeightSource};
use grim_tensor::{Shape, Tensor};

use crate::qwen4exp_flash_next::{
    GroupedRmsNorm, Qwen38FlashNextBlock, Qwen38FlashNextConfig, Qwen38HyperConnection,
};

/// Loaded Qwen4 MTP draft head.
pub struct Qwen4MtpHead {
    /// `nextn.enorm` - pre-fusion norm of the token embedding.
    pub enorm: RmsNorm,
    /// `nextn.hnorm` - grouped pre-fusion norm of the HC streams.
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
        let hnorm =
            GroupedRmsNorm::load(&nextn.scoped("hnorm"), hc, h, cfg.rms_norm_eps)?;

        // eh_proj is quantized, and splitting the INPUT dimension cuts inside
        // a row, so it cannot stay packed: dequantize once (32 MB at H=2048)
        // and build the two H x H halves.
        let eh = nextn.get([h, 2 * h], "eh_proj.weight")?.to_vec_f32()?;
        let (mut w_e, mut w_h) = (Vec::with_capacity(h * h), Vec::with_capacity(h * h));
        for row in 0..h {
            w_e.extend_from_slice(&eh[row * 2 * h..row * 2 * h + h]);
            w_h.extend_from_slice(&eh[row * 2 * h + h..(row + 1) * 2 * h]);
        }
        let fc_embedding = Linear::from_tensor(cpu_tensor(w_e, Shape::new(vec![h, h])), None);
        let fc_hidden = Linear::from_tensor(cpu_tensor(w_h, Shape::new(vec![h, h])), None);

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
        Ok(cpu_tensor(out, Shape::new(vec![rows, hc * h])))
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
        )?;
        // The head mixer has no inject: `combine_and_mix` is the mixed stream.
        let sample = self.mixer.prepare(&multi, cfg)?.1;
        Ok((sample, multi))
    }
}
