//! Stream-unified (`hc_count = 1` dense and `hc_count = 4` HyperConnection MoE) FP32 loop math:
//! - `GroupedRmsNorm` (always `1.0`-centered effective weight)
//! - `rms_match_grouped_f32`
//! - `PreFoldedWorkspaceEntry`
//! - `PreFoldedCrossPassMixer`
//! - `apply_loop_cd_hidden`

use grim_backend_cpu::cpu_tensor;
use grim_core::error::{Error, Result};
use grim_tensor::{Device, Shape, Tensor};

use crate::config::{LoopCdRmsMode, SHatMode};
use crate::guards::detect_outlier_mask_f32;

pub const DEFAULT_RMS_EPS: f32 = 1e-6;

/// Match per-`(row, stream)` RMS of `src` to `ref_v` in FP32.
/// Both slices have length `rows * hc_count * hidden`.
pub fn rms_match_grouped_f32(
    src: &[f32],
    ref_v: &[f32],
    rows: usize,
    hc_count: usize,
    hidden: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    let n_groups = rows * hc_count;
    for g in 0..n_groups {
        let base = g * hidden;
        let s_sl = &src[base..base + hidden];
        let r_sl = &ref_v[base..base + hidden];
        let s_ms = s_sl.iter().map(|&v| v * v).sum::<f32>() / hidden as f32;
        let r_ms = r_sl.iter().map(|&v| v * v).sum::<f32>() / hidden as f32;
        let scale = (r_ms + eps).sqrt() / (s_ms + eps).sqrt();
        for d in 0..hidden {
            out[base + d] = s_sl[d] * scale;
        }
    }
    out
}

/// Per-stream RMSNorm in FP32 with `1.0`-centered effective weight `[hc_count * hidden]`.
#[derive(Debug, Clone)]
pub struct GroupedRmsNorm {
    pub hc_count: usize,
    pub hidden_size: usize,
    pub eps: f32,
    pub weight: Vec<f32>,
}

impl GroupedRmsNorm {
    pub fn new(hc_count: usize, hidden_size: usize, weight: Vec<f32>, eps: f32) -> Result<Self> {
        let expected = hc_count * hidden_size;
        if weight.len() != expected {
            return Err(Error::Shape(format!(
                "GroupedRmsNorm: weight len {} != hc_count*hidden ({expected})",
                weight.len()
            )));
        }
        Ok(Self {
            hc_count,
            hidden_size,
            eps,
            weight,
        })
    }

    pub fn forward_f32(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let stream_dim = self.hc_count * self.hidden_size;
        let mut out = vec![0.0f32; rows * stream_dim];
        for r in 0..rows {
            for s in 0..self.hc_count {
                let x_base = r * stream_dim + s * self.hidden_size;
                let w_base = s * self.hidden_size;
                let sl = &x[x_base..x_base + self.hidden_size];
                let ms = sl.iter().map(|&v| v * v).sum::<f32>() / self.hidden_size as f32;
                let inv = 1.0f32 / (ms + self.eps).sqrt();
                for d in 0..self.hidden_size {
                    out[x_base + d] = sl[d] * inv * self.weight[w_base + d];
                }
            }
        }
        out
    }
}

/// Compute `y[rows, out_dim] = x[rows, in_dim] @ w_t[in_dim, out_dim]` in FP32.
fn matmul_f32(x: &[f32], rows: usize, in_dim: usize, w_t: &[f32], out_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        let x_row = &x[r * in_dim..(r + 1) * in_dim];
        let o_row = &mut out[r * out_dim..(r + 1) * out_dim];
        for k in 0..in_dim {
            let xv = x_row[k];
            let w_row = &w_t[k * out_dim..(k + 1) * out_dim];
            for o in 0..out_dim {
                o_row[o] += xv * w_row[o];
            }
        }
    }
    out
}

/// Pre-folded `WorkspaceEntry` for a fixed `(pass p, T)` slot.
#[derive(Debug, Clone)]
pub struct PreFoldedWorkspaceEntry {
    pub hc_count: usize,
    pub hidden_size: usize,
    pub rank: usize,
    pub s_hat_mode: SHatMode,
    pub delta_rms_match: bool,
    pub norm_s: GroupedRmsNorm,
    pub norm_a: GroupedRmsNorm,
    /// `[2 * stream_dim, rank]` row-major.
    pub entry_a_t: Vec<f32>,
    /// `[rank, stream_dim]` row-major.
    pub entry_b_t: Vec<f32>,
    /// Pre-folded `tanh(g_state_eff)` `[stream_dim]`.
    pub gs_tanh: Vec<f32>,
    /// Pre-folded `tanh(g_mix_eff)` (when `delta_rms_match`) or `g_mix_eff` `[stream_dim]`.
    pub gm_eff: Vec<f32>,
    pub exact_zero: bool,
}

impl PreFoldedWorkspaceEntry {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hc_count: usize,
        hidden_size: usize,
        rank: usize,
        s_hat_mode: SHatMode,
        delta_rms_match: bool,
        norm_s: GroupedRmsNorm,
        norm_a: GroupedRmsNorm,
        entry_a_t: Vec<f32>,
        entry_b_t: Vec<f32>,
        gs_raw: &[f32],
        gm_raw: &[f32],
    ) -> Result<Self> {
        let stream_dim = hc_count * hidden_size;
        if gs_raw.len() != stream_dim || gm_raw.len() != stream_dim {
            return Err(Error::Shape(format!(
                "PreFoldedWorkspaceEntry: gate len mismatch (expected {stream_dim})"
            )));
        }
        let exact_zero = gs_raw.iter().all(|&v| v == 0.0) && gm_raw.iter().all(|&v| v == 0.0);
        let gs_tanh: Vec<f32> = gs_raw.iter().map(|&v| v.tanh()).collect();
        let gm_eff: Vec<f32> = if delta_rms_match {
            gm_raw.iter().map(|&v| v.tanh()).collect()
        } else {
            gm_raw.to_vec()
        };
        Ok(Self {
            hc_count,
            hidden_size,
            rank,
            s_hat_mode,
            delta_rms_match,
            norm_s,
            norm_a,
            entry_a_t,
            entry_b_t,
            gs_tanh,
            gm_eff,
            exact_zero,
        })
    }

    /// Execute `WorkspaceEntry(anchor, s_prev)` on FP32 slices `[rows, stream_dim]`.
    pub fn forward_f32(&self, anchor: &[f32], s_prev: &[f32], rows: usize, anchor_only: bool) -> Vec<f32> {
        if !anchor_only && self.exact_zero {
            return anchor.to_vec();
        }
        if anchor_only && self.delta_rms_match {
            return anchor.to_vec();
        }
        let stream_dim = self.hc_count * self.hidden_size;
        let na = self.norm_a.forward_f32(anchor, rows);
        let ns = if anchor_only {
            vec![0.0f32; rows * stream_dim]
        } else {
            self.norm_s.forward_f32(s_prev, rows)
        };

        let mut cat = vec![0.0f32; rows * 2 * stream_dim];
        for r in 0..rows {
            let dst = r * 2 * stream_dim;
            let src = r * stream_dim;
            cat[dst..dst + stream_dim].copy_from_slice(&ns[src..src + stream_dim]);
            cat[dst + stream_dim..dst + 2 * stream_dim].copy_from_slice(&na[src..src + stream_dim]);
        }
        let mid = matmul_f32(&cat, rows, 2 * stream_dim, &self.entry_a_t, self.rank);
        let raw_delta = matmul_f32(&mid, rows, self.rank, &self.entry_b_t, stream_dim);

        if anchor_only {
            let mut out = vec![0.0f32; rows * stream_dim];
            for r in 0..rows {
                for c in 0..stream_dim {
                    out[r * stream_dim + c] =
                        anchor[r * stream_dim + c] + self.gm_eff[c] * raw_delta[r * stream_dim + c];
                }
            }
            return out;
        }

        let s_hat = match self.s_hat_mode {
            SHatMode::RmsMatch => {
                rms_match_grouped_f32(&ns, anchor, rows, self.hc_count, self.hidden_size, self.norm_s.eps)
            }
            SHatMode::MulRefRms => {
                let mut sh = vec![0.0f32; rows * stream_dim];
                for r in 0..rows {
                    for s in 0..self.hc_count {
                        let base = r * stream_dim + s * self.hidden_size;
                        let a_sl = &anchor[base..base + self.hidden_size];
                        let a_rms = (a_sl.iter().map(|&v| v * v).sum::<f32>()
                            / self.hidden_size as f32
                            + self.norm_s.eps)
                            .sqrt();
                        for d in 0..self.hidden_size {
                            sh[base + d] = ns[base + d] * a_rms;
                        }
                    }
                }
                sh
            }
        };

        let delta_eff = if self.delta_rms_match {
            rms_match_grouped_f32(
                &raw_delta,
                anchor,
                rows,
                self.hc_count,
                self.hidden_size,
                self.norm_s.eps,
            )
        } else {
            raw_delta
        };

        let mut out = vec![0.0f32; rows * stream_dim];
        for r in 0..rows {
            for c in 0..stream_dim {
                let i = r * stream_dim + c;
                out[i] = anchor[i]
                    + self.gs_tanh[c] * (s_hat[i] - anchor[i])
                    + self.gm_eff[c] * delta_eff[i];
            }
        }
        out
    }

    pub fn forward(&self, anchor: &Tensor, s_prev: &Tensor, anchor_only: bool) -> Result<Tensor> {
        if !anchor_only && self.exact_zero {
            return Ok(anchor.clone());
        }
        if anchor_only && self.delta_rms_match {
            return Ok(anchor.clone());
        }
        let dims = anchor.shape().dims();
        let stream_dim = self.hc_count * self.hidden_size;
        let rows = anchor.shape().elem_count() / stream_dim;
        let a_vec = anchor.to_vec_f32()?;
        let s_vec = s_prev.to_vec_f32()?;
        let out_vec = self.forward_f32(&a_vec, &s_vec, rows, anchor_only);
        let out_cpu = cpu_tensor(out_vec, Shape::new(dims.to_vec()));
        if *anchor.device() == Device::Cpu {
            Ok(out_cpu)
        } else {
            Ok(grim_nn::modules::move_to_device(&out_cpu, anchor.device())?)
        }
    }
}

/// Pre-folded `CrossPassMixer` for a fixed `(pass p, layer lid)` slot.
#[derive(Debug, Clone)]
pub struct PreFoldedCrossPassMixer {
    pub hc_count: usize,
    pub hidden_size: usize,
    pub rank: usize,
    pub delta_rms_match: bool,
    pub norm: GroupedRmsNorm,
    /// `[stream_dim, rank]` row-major.
    pub mix_a_t: Vec<f32>,
    /// `[rank, stream_dim]` row-major.
    pub mix_b_t: Vec<f32>,
    pub g_eff: Vec<f32>,
    pub dk_eff: Vec<f32>,
    pub exact_zero: bool,
}

impl PreFoldedCrossPassMixer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hc_count: usize,
        hidden_size: usize,
        rank: usize,
        delta_rms_match: bool,
        norm: GroupedRmsNorm,
        mix_a_t: Vec<f32>,
        mix_b_t: Vec<f32>,
        g_raw: &[f32],
        dk_raw: &[f32],
    ) -> Result<Self> {
        let stream_dim = hc_count * hidden_size;
        if g_raw.len() != stream_dim || dk_raw.len() != stream_dim {
            return Err(Error::Shape(format!(
                "PreFoldedCrossPassMixer: gate len mismatch (expected {stream_dim})"
            )));
        }
        let exact_zero = g_raw.iter().all(|&v| v == 0.0) && dk_raw.iter().all(|&v| v == 0.0);
        let g_eff: Vec<f32> = if delta_rms_match {
            g_raw.iter().map(|&v| v.tanh()).collect()
        } else {
            g_raw.to_vec()
        };
        let dk_eff: Vec<f32> = if delta_rms_match {
            dk_raw.iter().map(|&v| v.tanh()).collect()
        } else {
            dk_raw.to_vec()
        };
        Ok(Self {
            hc_count,
            hidden_size,
            rank,
            delta_rms_match,
            norm,
            mix_a_t,
            mix_b_t,
            g_eff,
            dk_eff,
            exact_zero,
        })
    }

    pub fn forward_f32(&self, x: &[f32], m_prev: &[f32], rows: usize, anchor_only: bool) -> Vec<f32> {
        if anchor_only || self.exact_zero {
            return x.to_vec();
        }
        let stream_dim = self.hc_count * self.hidden_size;
        let u = self.norm.forward_f32(m_prev, rows);
        let mid = matmul_f32(&u, rows, stream_dim, &self.mix_a_t, self.rank);
        let raw_delta = matmul_f32(&mid, rows, self.rank, &self.mix_b_t, stream_dim);
        let delta_eff = if self.delta_rms_match {
            rms_match_grouped_f32(
                &raw_delta,
                x,
                rows,
                self.hc_count,
                self.hidden_size,
                self.norm.eps,
            )
        } else {
            raw_delta
        };
        let mut out = vec![0.0f32; rows * stream_dim];
        for r in 0..rows {
            for c in 0..stream_dim {
                let i = r * stream_dim + c;
                out[i] = x[i] + self.dk_eff[c] * x[i] + self.g_eff[c] * delta_eff[i];
            }
        }
        out
    }

    pub fn forward(&self, x: &Tensor, m_prev: &Tensor, anchor_only: bool) -> Result<Tensor> {
        if anchor_only || self.exact_zero {
            return Ok(x.clone());
        }
        let dims = x.shape().dims();
        let stream_dim = self.hc_count * self.hidden_size;
        let rows = x.shape().elem_count() / stream_dim;
        let x_vec = x.to_vec_f32()?;
        let m_vec = m_prev.to_vec_f32()?;
        let out_vec = self.forward_f32(&x_vec, &m_vec, rows, anchor_only);
        let out_cpu = cpu_tensor(out_vec, Shape::new(dims.to_vec()));
        if *x.device() == Device::Cpu {
            Ok(out_cpu)
        } else {
            Ok(grim_nn::modules::move_to_device(&out_cpu, x.device())?)
        }
    }
}

/// Apply `LoopCD-Hidden` extrapolation right before Coda:
/// `h_cd = rms_match(final_h + omega * (final_h - ref_h), final_h)`
/// gated per token by `thinking_mask` (if `Some`) and optionally preserving outlier channels.
#[allow(clippy::too_many_arguments)]
pub fn apply_loop_cd_hidden(
    final_h: &Tensor,
    ref_h: &Tensor,
    omega: f32,
    hc_count: usize,
    hidden_size: usize,
    rms_match: bool,
    rms_mode: LoopCdRmsMode,
    outlier_thresh: f32,
    thinking_mask: Option<&[bool]>,
) -> Result<Tensor> {
    if omega == 0.0 {
        return Ok(final_h.clone());
    }
    if let Some(mask) = thinking_mask {
        if mask.iter().all(|&b| !b) {
            return Ok(final_h.clone());
        }
    }
    let dims = final_h.shape().dims();
    let stream_dim = hc_count * hidden_size;
    let rows = final_h.shape().elem_count() / stream_dim;
    let mf = final_h.to_vec_f32()?;
    let rf = ref_h.to_vec_f32()?;

    let keep_mask = if outlier_thresh > 0.0 {
        Some(detect_outlier_mask_f32(
            &mf,
            rows,
            stream_dim,
            outlier_thresh,
            DEFAULT_RMS_EPS,
        ))
    } else {
        None
    };

    let mut extrap = vec![0.0f32; mf.len()];
    for r in 0..rows {
        let active = thinking_mask.map(|m| m.get(r).copied().unwrap_or(false)).unwrap_or(true);
        for c in 0..stream_dim {
            let i = r * stream_dim + c;
            let keep = keep_mask.as_ref().map(|km| km[i]).unwrap_or(true);
            extrap[i] = if active && keep {
                mf[i] + omega * (mf[i] - rf[i])
            } else {
                mf[i]
            };
        }
    }

    let final_vec = if rms_match {
        let (eff_hc, eff_hd) = match rms_mode {
            LoopCdRmsMode::PerStream => (hc_count, hidden_size),
            LoopCdRmsMode::Global => (1, stream_dim),
        };
        let mut matched = rms_match_grouped_f32(&extrap, &mf, rows, eff_hc, eff_hd, DEFAULT_RMS_EPS);
        // Preserve exact original values for non-thinking rows and outlier channels.
        for r in 0..rows {
            let active = thinking_mask.map(|m| m.get(r).copied().unwrap_or(false)).unwrap_or(true);
            for c in 0..stream_dim {
                let i = r * stream_dim + c;
                let keep = keep_mask.as_ref().map(|km| km[i]).unwrap_or(true);
                if !active || !keep {
                    matched[i] = mf[i];
                }
            }
        }
        matched
    } else {
        extrap
    };

    let out_cpu = cpu_tensor(final_vec, Shape::new(dims.to_vec()));
    if *final_h.device() == Device::Cpu {
        Ok(out_cpu)
    } else {
        Ok(grim_nn::modules::move_to_device(&out_cpu, final_h.device())?)
    }
}
