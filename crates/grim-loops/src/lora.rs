//! Pre-folded, GPU-pre-transposed pass-conditioned LoRA slices for looped models.
//!
//! Unlike `grim-models-transformer::lora::transpose_last_two`, `PreFoldedLoraSlice` pre-folds
//! `scale * (1 + pass_delta[pi] + rem_delta[ri])` and pre-transposes `(a_t [in, r], b_eff_t [r, out])`
//! **once at load time on the owning device**, guaranteeing zero runtime transposes and zero
//! GPU->CPU->GPU syncs on the decode hot path.

use std::collections::HashMap;
use std::sync::Arc;

use grim_backend_cpu::cpu_tensor;
use grim_core::error::{Error, Result};
use grim_tensor::{DType, Device, Shape, Tensor};

/// Projection target for pass-conditioned loop LoRAs across dense, hybrid, and MoE models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoopLoraTarget {
    AttnQ,
    AttnK,
    AttnV,
    AttnO,
    QsaIndexerQk,
    GdnInQkv,
    GdnInZ,
    GdnInA,
    GdnInB,
    GdnOut,
    MlpGate,
    MlpUp,
    MlpDown,
    SharedExpertGate,
    SharedExpertUp,
    SharedExpertDown,
    MoeRouterGate,
}

impl LoopLoraTarget {
    /// Parse a HuggingFace / `loopedqwen` / `alesha_v3` submodule path into a `LoopLoraTarget`.
    pub fn from_subkey(subkey: &str) -> Option<Self> {
        match subkey {
            "self_attn.q_proj" => Some(Self::AttnQ),
            "self_attn.k_proj" => Some(Self::AttnK),
            "self_attn.v_proj" => Some(Self::AttnV),
            "self_attn.o_proj" => Some(Self::AttnO),
            "self_attn.indexer.index_qk_proj" => Some(Self::QsaIndexerQk),
            "linear_attn.in_proj_qkv" => Some(Self::GdnInQkv),
            "linear_attn.in_proj_z" => Some(Self::GdnInZ),
            "linear_attn.in_proj_a" => Some(Self::GdnInA),
            "linear_attn.in_proj_b" => Some(Self::GdnInB),
            "linear_attn.out_proj" => Some(Self::GdnOut),
            "mlp.gate_proj" => Some(Self::MlpGate),
            "mlp.up_proj" => Some(Self::MlpUp),
            "mlp.down_proj" => Some(Self::MlpDown),
            "mlp.shared_expert.gate_proj" => Some(Self::SharedExpertGate),
            "mlp.shared_expert.up_proj" => Some(Self::SharedExpertUp),
            "mlp.shared_expert.down_proj" => Some(Self::SharedExpertDown),
            "mlp.gate" | "mlp.gate.lora_proj" => Some(Self::MoeRouterGate),
            _ => None,
        }
    }
}

/// Pre-folded, pre-transposed LoRA pair `(a_t [in_dim, rank], b_eff_t [rank, out_dim])`.
#[derive(Debug, Clone)]
pub struct PreFoldedLoraSlice {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    /// `[in_dim, rank]` F32 tensor on owning layer's device.
    pub a_t: Tensor,
    /// `[rank, out_dim]` F32 tensor on owning layer's device (already scaled by `alpha/r * (1 + pass + rem)`).
    pub b_eff_t: Tensor,
    pub is_zero: bool,
}

impl PreFoldedLoraSlice {
    /// Build from raw checkpoint matrices `a [rank, in_dim]`, `b [out_dim, rank]`,
    /// optional `gate [rank]` (`1 + pass_delta[pi] + rem_delta[ri]`), and `scale`.
    pub fn from_raw_f32(
        a: &[f32],
        b: &[f32],
        rank: usize,
        in_dim: usize,
        out_dim: usize,
        scale: f32,
        gate: Option<&[f32]>,
    ) -> Result<Self> {
        if a.len() != rank * in_dim {
            return Err(Error::Shape(format!(
                "PreFoldedLoraSlice: A len {} != rank*in_dim ({rank}*{in_dim})",
                a.len()
            )));
        }
        if b.len() != out_dim * rank {
            return Err(Error::Shape(format!(
                "PreFoldedLoraSlice: B len {} != out_dim*rank ({out_dim}*{rank})",
                b.len()
            )));
        }
        let is_zero = b.iter().all(|&v| v == 0.0) || rank == 0 || scale == 0.0;

        // Transpose A [rank, in_dim] -> a_t [in_dim, rank]
        let mut a_t_vec = vec![0.0f32; in_dim * rank];
        for r in 0..rank {
            for i in 0..in_dim {
                a_t_vec[i * rank + r] = a[r * in_dim + i];
            }
        }

        // Fold scale * gate[r] into B and transpose [out_dim, rank] -> b_eff_t [rank, out_dim]
        let mut b_t_vec = vec![0.0f32; rank * out_dim];
        for r in 0..rank {
            let g = gate.and_then(|gv| gv.get(r).copied()).unwrap_or(1.0) * scale;
            for o in 0..out_dim {
                b_t_vec[r * out_dim + o] = b[o * rank + r] * g;
            }
        }

        Ok(Self {
            in_dim,
            out_dim,
            rank,
            a_t: cpu_tensor(a_t_vec, Shape::new(vec![in_dim, rank])),
            b_eff_t: cpu_tensor(b_t_vec, Shape::new(vec![rank, out_dim])),
            is_zero,
        })
    }

    /// Permute output columns of `b_eff_t` according to `perm` (`new_col[dst] = old_col[perm[dst]]`).
    /// Used at bind time on `Qwen35`'s `AttnQ` to match `qwen35.rs:498-505` `attn_q_perm`.
    pub fn permute_output_rows(&mut self, perm: &[usize]) -> Result<()> {
        if perm.len() != self.out_dim {
            return Err(Error::Shape(format!(
                "permute_output_rows: perm len {} != out_dim {}",
                perm.len(),
                self.out_dim
            )));
        }
        let orig = self.b_eff_t.to_vec_f32()?;
        let mut permuted = vec![0.0f32; self.rank * self.out_dim];
        for r in 0..self.rank {
            for (dst, &src) in perm.iter().enumerate() {
                if src >= self.out_dim {
                    return Err(Error::Shape(format!(
                        "permute_output_rows: src index {src} >= out_dim {}",
                        self.out_dim
                    )));
                }
                permuted[r * self.out_dim + dst] = orig[r * self.out_dim + src];
            }
        }
        let dev = self.b_eff_t.device().clone();
        let cpu_t = cpu_tensor(permuted, Shape::new(vec![self.rank, self.out_dim]));
        self.b_eff_t = if dev == Device::Cpu {
            cpu_t
        } else {
            grim_nn::modules::move_to_device(&cpu_t, &dev)?
        };
        Ok(())
    }

    /// Move `a_t` and `b_eff_t` onto `device` once at bind time.
    pub fn move_to_device(&mut self, device: &Device) -> Result<()> {
        if self.a_t.device() != device {
            self.a_t = grim_nn::modules::move_to_device(&self.a_t, device)?;
        }
        if self.b_eff_t.device() != device {
            self.b_eff_t = grim_nn::modules::move_to_device(&self.b_eff_t, device)?;
        }
        Ok(())
    }

    /// Compute `base_out + (act @ a_t) @ b_eff_t` on `base_out`'s device (zero host transposes).
    pub fn apply_onto(&self, act: &Tensor, base_out: &Tensor) -> Result<Tensor> {
        if self.is_zero {
            return Ok(base_out.clone());
        }
        let act_dims = act.shape().dims();
        let out_dims = base_out.shape().dims();
        let rows = act.shape().elem_count() / self.in_dim;
        if act.shape().elem_count() != rows * self.in_dim {
            return Err(Error::Shape(format!(
                "PreFoldedLoraSlice::apply_onto: act {:?} incompatible with in_dim {}",
                act_dims, self.in_dim
            )));
        }
        if base_out.shape().elem_count() != rows * self.out_dim {
            return Err(Error::Shape(format!(
                "PreFoldedLoraSlice::apply_onto: base_out {:?} incompatible with [{rows}, {}]",
                out_dims, self.out_dim
            )));
        }

        if *base_out.device() == Device::Cpu {
            let xv = act.to_vec_f32()?;
            let at = self.a_t.to_vec_f32()?;
            let bt = self.b_eff_t.to_vec_f32()?;
            let mut yv = base_out.to_vec_f32()?;
            let mut mid = vec![0.0f32; rows * self.rank];
            for r in 0..rows {
                for i in 0..self.in_dim {
                    let x = xv[r * self.in_dim + i];
                    for k in 0..self.rank {
                        mid[r * self.rank + k] += x * at[i * self.rank + k];
                    }
                }
                for k in 0..self.rank {
                    let m = mid[r * self.rank + k];
                    for o in 0..self.out_dim {
                        yv[r * self.out_dim + o] += m * bt[k * self.out_dim + o];
                    }
                }
            }
            return Ok(cpu_tensor(yv, Shape::new(out_dims.to_vec())));
        }

        // Device path: 2 on-device matmuls + on-device add (zero host transposes, zero syncs).
        let dev = grim_nn::modules::pick_device_for_tensor(base_out);
        let a_t_dev = if self.a_t.device() == base_out.device() {
            self.a_t.clone()
        } else {
            grim_nn::modules::move_to_device(&self.a_t, base_out.device())?
        };
        let b_t_dev = if self.b_eff_t.device() == base_out.device() {
            self.b_eff_t.clone()
        } else {
            grim_nn::modules::move_to_device(&self.b_eff_t, base_out.device())?
        };
        let mid_shape = Shape::new(vec![rows, self.rank]);
        let (mid_s, _) = dev.matmul(act.storage().as_ref(), a_t_dev.storage().as_ref(), &mid_shape)?;
        let out_2d = Shape::new(vec![rows, self.out_dim]);
        let (delta_s, _) = dev.matmul(mid_s.as_ref(), b_t_dev.storage().as_ref(), &out_2d)?;
        let (added_s, _) = dev.add(base_out.storage().as_ref(), delta_s.as_ref(), base_out.shape())?;
        Ok(Tensor::new(
            Arc::from(added_s),
            base_out.shape().clone(),
            DType::F32,
            base_out.provenance().clone(),
            base_out.device().clone(),
        ))
    }
}

/// Collection of pre-folded LoRA slices for one `(layer, pass)` slot.
#[derive(Debug, Clone, Default)]
pub struct LayerLoraBank {
    pub slices: HashMap<LoopLoraTarget, PreFoldedLoraSlice>,
}

impl LayerLoraBank {
    pub fn insert(&mut self, target: LoopLoraTarget, slice: PreFoldedLoraSlice) {
        self.slices.insert(target, slice);
    }

    pub fn get(&self, target: LoopLoraTarget) -> Option<&PreFoldedLoraSlice> {
        self.slices.get(&target)
    }

    pub fn is_empty(&self) -> bool {
        self.slices.is_empty()
    }

    /// Apply LoRA for `target` onto `base_out` if present; otherwise return `base_out` unchanged.
    pub fn apply_if_present(
        &self,
        target: LoopLoraTarget,
        act: &Tensor,
        base_out: Tensor,
    ) -> Result<Tensor> {
        match self.slices.get(&target) {
            Some(s) if !s.is_zero => s.apply_onto(act, &base_out),
            _ => Ok(base_out),
        }
    }

    pub fn move_to_device(&mut self, device: &Device) -> Result<()> {
        for slice in self.slices.values_mut() {
            slice.move_to_device(device)?;
        }
        Ok(())
    }
}
