//! Isolated HIP decode-graph planning & capture helpers for `grim-loops` on `Qwen35`.
//!
//! Kept separate from `decode_graph.rs` (18.3k lines) so looped virtual-slot allocation,
//! fixed-address loop scratch buffers (`anchor_h`, `s_prev`, `s_ref`, `lora_rank_scratch`,
//! `lora_delta_scratch`), and capture-safe `lora_addmm_into` / `rms_match_into` helpers
//! remain modular and independently testable.

use std::collections::HashMap;

use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_core::error::Result;
use grim_loops::{
    LayerLoraBank, LoadedLoopAdapter, LoopLoraTarget, PreFoldedCrossPassMixer,
    PreFoldedWorkspaceEntry,
};
use grim_tensor::{BackendStorage, DType, Device, Shape};

use crate::qwen35::Qwen35;

/// Pre-computed virtual-slot and scratch layout for capturing a looped `Qwen35` decode graph.
#[derive(Debug, Clone)]
pub struct LoopedGraphPlan {
    pub num_physical_layers: usize,
    pub total_virtual_slots: usize,
    pub num_passes: usize,
    pub core_start: usize,
    pub core_end: usize,
    /// Maps each virtual cache slot `0..total_virtual_slots` to its physical layer index.
    pub slot_to_physical: Vec<usize>,
    /// Owning device for each virtual cache slot (drives `DecodeGraph::set_layer_devices`).
    pub slot_devices: Vec<Device>,
    /// Maximum LoRA rank across all attached `PreFoldedLoraSlice`s (0 if no LoRAs).
    pub max_lora_rank: usize,
    /// Maximum LoRA output dimension across all attached `PreFoldedLoraSlice`s.
    pub max_lora_out_dim: usize,
}

impl LoopedGraphPlan {
    /// Build a `LoopedGraphPlan` from a `Qwen35` model with an attached `LoadedLoopAdapter`.
    pub fn from_qwen35(model: &Qwen35) -> Option<Self> {
        let adapter = model.loop_adapter.as_ref()?;
        let num_physical = model.blocks.len();
        let slot_to_physical = adapter.cfg.slot_to_physical(num_physical);
        let total_virtual_slots = slot_to_physical.len();
        let slot_devices: Vec<Device> = slot_to_physical
            .iter()
            .map(|&phys| model.blocks[phys].device.clone())
            .collect();
        let (max_lora_rank, max_lora_out_dim) = max_lora_dims(adapter);
        Some(Self {
            num_physical_layers: num_physical,
            total_virtual_slots,
            num_passes: adapter.cfg.num_passes,
            core_start: adapter.cfg.core_start,
            core_end: adapter.cfg.core_end,
            slot_to_physical,
            slot_devices,
            max_lora_rank,
            max_lora_out_dim,
        })
    }

    /// Count how many virtual slots reside on `(GPU0, GPU1)` for 2-GPU ROCm diagnostics.
    pub fn rocm_slot_split(&self) -> (usize, usize) {
        let mut d0 = 0usize;
        let mut d1 = 0usize;
        for d in &self.slot_devices {
            match d {
                Device::Rocm(0) => d0 += 1,
                Device::Rocm(1) => d1 += 1,
                _ => {}
            }
        }
        (d0, d1)
    }
}

/// Pre-uploaded GPU weights for a single pass's `PreFoldedWorkspaceEntry`.
pub struct GpuWorkspaceEntry {
    pub exact_zero: bool,
    pub delta_rms_match: bool,
    pub hidden_size: usize,
    pub rank: usize,
    pub eps_s: f32,
    pub eps_a: f32,
    pub norm_s_w: Box<dyn BackendStorage>,
    pub norm_a_w: Box<dyn BackendStorage>,
    /// `[hidden_size, rank]` (top half of `entry_a_t` for `ns`)
    pub entry_a_ns_t: Box<dyn BackendStorage>,
    /// `[hidden_size, rank]` (bottom half of `entry_a_t` for `na`)
    pub entry_a_na_t: Box<dyn BackendStorage>,
    /// `[rank, hidden_size]`
    pub entry_b_t: Box<dyn BackendStorage>,
    pub gs_tanh: Box<dyn BackendStorage>,
    pub gm_eff: Box<dyn BackendStorage>,
}

/// Pre-uploaded GPU weights for a single `(pass, layer)` `PreFoldedCrossPassMixer`.
pub struct GpuCrossPassMixer {
    pub exact_zero: bool,
    pub delta_rms_match: bool,
    pub hidden_size: usize,
    pub rank: usize,
    pub eps: f32,
    pub norm_w: Box<dyn BackendStorage>,
    pub mix_a_t: Box<dyn BackendStorage>,
    pub mix_b_t: Box<dyn BackendStorage>,
    pub g_eff: Box<dyn BackendStorage>,
    pub dk_eff: Box<dyn BackendStorage>,
}

fn upload_f32(dev: &RocmDevice, data: &[f32], dims: Vec<usize>) -> Result<Box<dyn BackendStorage>> {
    use grim_tensor::MemoryOps;
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) };
    Ok(dev.from_cpu_bytes(bytes, &Shape::new(dims), DType::F32)?)
}

fn as_rocm<'a>(st: &'a dyn BackendStorage, name: &str) -> Result<&'a RocmStorage> {
    st.as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend(format!("{name} not RocmStorage")))
}

/// Fixed-address GPU scratch buffers allocated once before HIP graph capture.
pub struct LoopGraphScratch {
    pub batch: usize,
    pub hidden_size: usize,
    pub anchor_h: Box<dyn BackendStorage>,
    pub s_0: Box<dyn BackendStorage>,
    pub s_prev: Box<dyn BackendStorage>,
    pub s_ref: Box<dyn BackendStorage>,
    pub tmp_a: Box<dyn BackendStorage>,
    pub tmp_b: Box<dyn BackendStorage>,
    pub tmp_c: Box<dyn BackendStorage>,
    pub tmp_mid: Option<Box<dyn BackendStorage>>,
    pub tmp_mid2: Option<Box<dyn BackendStorage>>,
    pub prev_taps: HashMap<usize, Box<dyn BackendStorage>>,
    pub gpu_entries: Vec<GpuWorkspaceEntry>,
    pub gpu_mixers: Vec<HashMap<usize, GpuCrossPassMixer>>,
    pub lora_rank_scratch: Option<Box<dyn BackendStorage>>,
    pub lora_delta_scratch: Option<Box<dyn BackendStorage>>,
}

impl LoopGraphScratch {
    /// Allocate fixed-address scratch buffers + pre-upload loop boundary weights on `dev`
    /// before HIP graph capture (zero `hipMalloc` / zero H2D during capture).
    pub fn allocate(
        dev: &RocmDevice,
        batch: usize,
        hidden_size: usize,
        max_lora_rank: usize,
        max_lora_out_dim: usize,
        adapter: Option<&LoadedLoopAdapter>,
    ) -> Result<Self> {
        use grim_tensor::CoreTensorOps;
        let h_shape = Shape::new(vec![batch, hidden_size]);
        let anchor_h = dev.zeros(&h_shape, DType::F32)?;
        let s_0 = dev.zeros(&h_shape, DType::F32)?;
        let s_prev = dev.zeros(&h_shape, DType::F32)?;
        let s_ref = dev.zeros(&h_shape, DType::F32)?;
        let tmp_a = dev.zeros(&h_shape, DType::F32)?;
        let tmp_b = dev.zeros(&h_shape, DType::F32)?;
        let tmp_c = dev.zeros(&h_shape, DType::F32)?;

        let mut max_mix_rank = 0usize;
        let mut gpu_entries = Vec::new();
        let mut gpu_mixers = Vec::new();
        let mut prev_taps = HashMap::new();

        if let Some(ad) = adapter {
            for e in &ad.entries {
                max_mix_rank = max_mix_rank.max(e.rank);
                gpu_entries.push(upload_workspace_entry(dev, e)?);
            }
            for pass_map in &ad.mixers {
                let mut gmap = HashMap::with_capacity(pass_map.len());
                for (&lid, m) in pass_map {
                    max_mix_rank = max_mix_rank.max(m.rank);
                    gmap.insert(lid, upload_cross_pass_mixer(dev, m)?);
                }
                gpu_mixers.push(gmap);
            }
            if ad.cfg.mixer_source != grim_loops::MixerSource::CoreExit {
                for lid in ad.cfg.mixer_layer_set() {
                    prev_taps.insert(lid, dev.zeros(&h_shape, DType::F32)?);
                }
            }
        }

        let (tmp_mid, tmp_mid2) = if max_mix_rank > 0 {
            let m_shape = Shape::new(vec![batch, max_mix_rank]);
            (
                Some(dev.zeros(&m_shape, DType::F32)?),
                Some(dev.zeros(&m_shape, DType::F32)?),
            )
        } else {
            (None, None)
        };

        let (lora_rank_scratch, lora_delta_scratch) = if max_lora_rank > 0 && max_lora_out_dim > 0 {
            let r_shape = Shape::new(vec![batch, max_lora_rank]);
            let d_shape = Shape::new(vec![batch, max_lora_out_dim]);
            (
                Some(dev.zeros(&r_shape, DType::F32)?),
                Some(dev.zeros(&d_shape, DType::F32)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            batch,
            hidden_size,
            anchor_h,
            s_0,
            s_prev,
            s_ref,
            tmp_a,
            tmp_b,
            tmp_c,
            tmp_mid,
            tmp_mid2,
            prev_taps,
            gpu_entries,
            gpu_mixers,
            lora_rank_scratch,
            lora_delta_scratch,
        })
    }

    /// Capture-safe stream-ordered D2D copy `src -> dst`.
    pub fn copy_hidden_into(
        &self,
        dev: &RocmDevice,
        src: &dyn BackendStorage,
        dst: &RocmStorage,
    ) -> Result<()> {
        dev.loop_blend_into(src, src, src, src, src, dst, self.hidden_size, 2, 0.0)?;
        Ok(())
    }

    /// Capture-safe `PreFoldedWorkspaceEntry` into `hidden_buf` using `self.anchor_h` and `self.s_prev`.
    pub fn record_workspace_entry(
        &self,
        dev: &RocmDevice,
        pass_idx: usize,
        hidden_buf: &RocmStorage,
        anchor_only: bool,
    ) -> Result<()> {
        let Some(e) = self.gpu_entries.get(pass_idx) else {
            return Ok(());
        };
        if (!anchor_only && e.exact_zero) || (anchor_only && e.delta_rms_match) {
            return self.copy_hidden_into(dev, self.anchor_h.as_ref(), hidden_buf);
        }
        let h_shape = Shape::new(vec![self.batch, self.hidden_size]);
        let tmp_a = as_rocm(self.tmp_a.as_ref(), "tmp_a")?;
        let tmp_b = as_rocm(self.tmp_b.as_ref(), "tmp_b")?;
        let tmp_c = as_rocm(self.tmp_c.as_ref(), "tmp_c")?;
        let tmp_mid = as_rocm(
            self.tmp_mid
                .as_ref()
                .ok_or_else(|| grim_core::error::Error::Backend("missing tmp_mid".into()))?
                .as_ref(),
            "tmp_mid",
        )?;
        let tmp_mid2 = as_rocm(
            self.tmp_mid2
                .as_ref()
                .ok_or_else(|| grim_core::error::Error::Backend("missing tmp_mid2".into()))?
                .as_ref(),
            "tmp_mid2",
        )?;

        // na = norm_a(anchor_h) -> tmp_a
        dev.rms_norm_into(self.anchor_h.as_ref(), e.norm_a_w.as_ref(), e.eps_a, tmp_a, &h_shape)?;
        // mid = na @ entry_a_na_t -> tmp_mid
        dev.matmul_into(tmp_a, e.entry_a_na_t.as_ref(), tmp_mid)?;

        if !anchor_only {
            // ns = norm_s(s_prev) -> tmp_b
            dev.rms_norm_into(self.s_prev.as_ref(), e.norm_s_w.as_ref(), e.eps_s, tmp_b, &h_shape)?;
            // mid += ns @ entry_a_ns_t
            dev.matmul_into(tmp_b, e.entry_a_ns_t.as_ref(), tmp_mid2)?;
            dev.add_into(tmp_mid, tmp_mid2, tmp_mid)?;
        }

        // raw_delta = mid @ entry_b_t -> tmp_c
        dev.matmul_into(tmp_mid, e.entry_b_t.as_ref(), tmp_c)?;

        if anchor_only {
            // out = anchor + 0 * (anchor - anchor) + gm_eff * raw_delta
            dev.loop_blend_into(
                self.anchor_h.as_ref(),
                self.anchor_h.as_ref(),
                tmp_c,
                e.gs_tanh.as_ref(),
                e.gm_eff.as_ref(),
                hidden_buf,
                self.hidden_size,
                0,
                0.0,
            )?;
            return Ok(());
        }

        // s_hat = rms_match(ns, anchor_h) -> tmp_a
        dev.rms_match_into(tmp_b, self.anchor_h.as_ref(), tmp_a, self.hidden_size, e.eps_s)?;
        // delta_eff = rms_match(raw_delta, anchor_h) if delta_rms_match else raw_delta -> tmp_b
        let delta_ref: &dyn BackendStorage = if e.delta_rms_match {
            dev.rms_match_into(tmp_c, self.anchor_h.as_ref(), tmp_b, self.hidden_size, e.eps_s)?;
            tmp_b
        } else {
            tmp_c
        };
        // hidden_buf = anchor_h + gs_tanh * (s_hat - anchor_h) + gm_eff * delta_eff
        dev.loop_blend_into(
            self.anchor_h.as_ref(),
            tmp_a,
            delta_ref,
            e.gs_tanh.as_ref(),
            e.gm_eff.as_ref(),
            hidden_buf,
            self.hidden_size,
            0,
            0.0,
        )?;
        Ok(())
    }

    /// Capture-safe `PreFoldedCrossPassMixer` in-place on `hidden_buf`.
    pub fn record_cross_pass_mixer(
        &self,
        dev: &RocmDevice,
        pass_idx: usize,
        phys_idx: usize,
        hidden_buf: &RocmStorage,
        is_core_exit: bool,
        anchor_only: bool,
    ) -> Result<()> {
        let Some(m) = self.gpu_mixers.get(pass_idx).and_then(|map| map.get(&phys_idx)) else {
            return Ok(());
        };
        if anchor_only || m.exact_zero {
            return Ok(());
        }
        let m_prev: &dyn BackendStorage = if is_core_exit {
            self.s_prev.as_ref()
        } else if let Some(tap) = self.prev_taps.get(&phys_idx) {
            tap.as_ref()
        } else {
            self.s_prev.as_ref()
        };
        let h_shape = Shape::new(vec![self.batch, self.hidden_size]);
        let tmp_a = as_rocm(self.tmp_a.as_ref(), "tmp_a")?;
        let tmp_b = as_rocm(self.tmp_b.as_ref(), "tmp_b")?;
        let tmp_c = as_rocm(self.tmp_c.as_ref(), "tmp_c")?;
        let tmp_mid = as_rocm(
            self.tmp_mid
                .as_ref()
                .ok_or_else(|| grim_core::error::Error::Backend("missing tmp_mid".into()))?
                .as_ref(),
            "tmp_mid",
        )?;

        // u = norm(m_prev) -> tmp_a
        dev.rms_norm_into(m_prev, m.norm_w.as_ref(), m.eps, tmp_a, &h_shape)?;
        // mid = u @ mix_a_t -> tmp_mid; raw_delta = mid @ mix_b_t -> tmp_c
        dev.matmul_into(tmp_a, m.mix_a_t.as_ref(), tmp_mid)?;
        dev.matmul_into(tmp_mid, m.mix_b_t.as_ref(), tmp_c)?;

        let delta_ref: &dyn BackendStorage = if m.delta_rms_match {
            dev.rms_match_into(tmp_c, hidden_buf, tmp_b, self.hidden_size, m.eps)?;
            tmp_b
        } else {
            tmp_c
        };
        // hidden_buf = hidden_buf + dk_eff * hidden_buf + g_eff * delta_eff
        dev.loop_blend_into(
            hidden_buf,
            hidden_buf,
            delta_ref,
            m.dk_eff.as_ref(),
            m.g_eff.as_ref(),
            hidden_buf,
            self.hidden_size,
            1,
            0.0,
        )?;
        Ok(())
    }

    /// Capture-safe `LoopCD-Hidden` extrapolation right before Coda.
    pub fn record_loop_cd_hidden(
        &self,
        dev: &RocmDevice,
        hidden_buf: &RocmStorage,
        use_first_ref: bool,
        omega: f32,
        rms_match: bool,
    ) -> Result<()> {
        if omega == 0.0 {
            return Ok(());
        }
        let ref_buf: &dyn BackendStorage = if use_first_ref {
            self.s_0.as_ref()
        } else {
            self.s_ref.as_ref()
        };
        let tmp_a = as_rocm(self.tmp_a.as_ref(), "tmp_a")?;
        // tmp_a = hidden_buf + omega * (hidden_buf - ref_buf)
        dev.loop_blend_into(
            hidden_buf,
            ref_buf,
            hidden_buf,
            hidden_buf,
            hidden_buf,
            tmp_a,
            self.hidden_size,
            2,
            omega,
        )?;
        if rms_match {
            dev.rms_match_into(tmp_a, hidden_buf, hidden_buf, self.hidden_size, 1e-6)?;
        } else {
            self.copy_hidden_into(dev, tmp_a, hidden_buf)?;
        }
        Ok(())
    }
}

fn transpose_f32(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

fn upload_workspace_entry(dev: &RocmDevice, e: &PreFoldedWorkspaceEntry) -> Result<GpuWorkspaceEntry> {
    let d = e.hc_count * e.hidden_size;
    let r = e.rank;
    let half = d * r;
    // `RocmDevice::matmul_into(a[M,K], b[N,K], out[M,N])` expects `b` in `[N, K]` row-major.
    let a_ns = transpose_f32(&e.entry_a_t[..half], d, r);
    let a_na = transpose_f32(&e.entry_a_t[half..2 * half], d, r);
    let b_nk = transpose_f32(&e.entry_b_t, r, d);
    Ok(GpuWorkspaceEntry {
        exact_zero: e.exact_zero,
        delta_rms_match: e.delta_rms_match,
        hidden_size: d,
        rank: r,
        eps_s: e.norm_s.eps,
        eps_a: e.norm_a.eps,
        norm_s_w: upload_f32(dev, &e.norm_s.weight, vec![d])?,
        norm_a_w: upload_f32(dev, &e.norm_a.weight, vec![d])?,
        entry_a_ns_t: upload_f32(dev, &a_ns, vec![r, d])?,
        entry_a_na_t: upload_f32(dev, &a_na, vec![r, d])?,
        entry_b_t: upload_f32(dev, &b_nk, vec![d, r])?,
        gs_tanh: upload_f32(dev, &e.gs_tanh, vec![d])?,
        gm_eff: upload_f32(dev, &e.gm_eff, vec![d])?,
    })
}

fn upload_cross_pass_mixer(dev: &RocmDevice, m: &PreFoldedCrossPassMixer) -> Result<GpuCrossPassMixer> {
    let d = m.hc_count * m.hidden_size;
    let r = m.rank;
    let mix_a_nk = transpose_f32(&m.mix_a_t, d, r);
    let mix_b_nk = transpose_f32(&m.mix_b_t, r, d);
    Ok(GpuCrossPassMixer {
        exact_zero: m.exact_zero,
        delta_rms_match: m.delta_rms_match,
        hidden_size: d,
        rank: r,
        eps: m.norm.eps,
        norm_w: upload_f32(dev, &m.norm.weight, vec![d])?,
        mix_a_t: upload_f32(dev, &mix_a_nk, vec![r, d])?,
        mix_b_t: upload_f32(dev, &mix_b_nk, vec![d, r])?,
        g_eff: upload_f32(dev, &m.g_eff, vec![d])?,
        dk_eff: upload_f32(dev, &m.dk_eff, vec![d])?,
    })
}

/// Capture-safe LoRA accumulate into `out` using `RocmDevice::lora_addmm_into` and
/// pre-allocated fixed-address `LoopGraphScratch` (zero `hipMalloc`, zero host syncs).
pub fn record_loop_lora_if(
    dev: &RocmDevice,
    pass_loras: Option<&LayerLoraBank>,
    target: LoopLoraTarget,
    x: &dyn grim_tensor::BackendStorage,
    out: &RocmStorage,
    scratch: &LoopGraphScratch,
) -> Result<()> {
    let Some(bank) = pass_loras else {
        return Ok(());
    };
    let Some(slice) = bank.get(target) else {
        return Ok(());
    };
    let (Some(rank_st), Some(delta_st)) = (
        scratch.lora_rank_scratch.as_ref(),
        scratch.lora_delta_scratch.as_ref(),
    ) else {
        return Ok(());
    };
    let rank_buf = rank_st
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("lora_rank_scratch not RocmStorage".into()))?;
    let delta_buf = delta_st
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| grim_core::error::Error::Backend("lora_delta_scratch not RocmStorage".into()))?;
    dev.lora_addmm_into(
        x,
        slice.a_t.storage().as_ref(),
        slice.b_eff_t.storage().as_ref(),
        rank_buf,
        delta_buf,
        out,
    )?;
    Ok(())
}

fn max_lora_dims(adapter: &LoadedLoopAdapter) -> (usize, usize) {
    let mut max_r = 0usize;
    let mut max_out = 0usize;
    let mut scan_bank = |bank: &LayerLoraBank| {
        for slice in bank.slices.values() {
            let b_dims = slice.b_eff_t.shape().dims();
            if b_dims.len() == 2 {
                max_r = max_r.max(b_dims[0]);
                max_out = max_out.max(b_dims[1]);
            }
        }
    };
    for pass_map in &adapter.core_loras {
        for bank in pass_map.values() {
            scan_bank(bank);
        }
    }
    for bank in adapter.coda_loras.values() {
        scan_bank(bank);
    }
    (max_r, max_out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use grim_loops::LoopConfig;

    #[test]
    fn looped_graph_plan_40_24_split_keeps_all_core_slots_on_gpu0() {
        // 64L Qwen3.8-27B: Prelude 0..24, Core 24..40, Coda 40..64.
        // 40,24 split puts L0..39 on GPU0 and L40..63 on GPU1.
        let mut cfg = LoopConfig::default();
        cfg.core_start = 24;
        cfg.core_end = 40;
        cfg.num_passes = 2;
        let slot_map = cfg.slot_to_physical(64);
        assert_eq!(slot_map.len(), 80);

        let slot_devices: Vec<Device> = slot_map
            .iter()
            .map(|&phys| if phys < 40 { Device::Rocm(0) } else { Device::Rocm(1) })
            .collect();
        let plan = LoopedGraphPlan {
            num_physical_layers: 64,
            total_virtual_slots: 80,
            num_passes: 2,
            core_start: 24,
            core_end: 40,
            slot_to_physical: slot_map,
            slot_devices,
            max_lora_rank: 16,
            max_lora_out_dim: 12288,
        };
        // T=2: 24 Prelude + 2*16 Core = 56 slots on GPU0, 24 Coda on GPU1 -> 1 PCIe hop/tok!
        assert_eq!(plan.rocm_slot_split(), (56, 24));
    }

    #[test]
    #[ignore = "requires live ROCm GPU0"]
    fn rocm_gpu0_loop_boundary_ops_match_cpu_reference() {
        use grim_loops::{
            GroupedRmsNorm, LoopCdRmsMode, SHatMode, apply_loop_cd_hidden,
        };

        let dev = RocmDevice::shared(0);
        let d = 64usize;
        let rank = 8usize;
        let eps = 1e-6f32;

        let anchor: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.13 - 2.0).sin()).collect();
        let s_prev: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.21 + 0.5).cos()).collect();
        let norm_s = GroupedRmsNorm::new(1, d, vec![1.05; d], eps).unwrap();
        let norm_a = GroupedRmsNorm::new(1, d, vec![0.95; d], eps).unwrap();
        let entry_a_t: Vec<f32> = (0..2 * d * rank)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.02)
            .collect();
        let entry_b_t: Vec<f32> = (0..rank * d)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.02)
            .collect();
        let gs_raw: Vec<f32> = (0..d).map(|i| 0.15 + 0.01 * (i % 5) as f32).collect();
        let gm_raw: Vec<f32> = (0..d).map(|i| 0.10 + 0.01 * (i % 7) as f32).collect();

        let entry = PreFoldedWorkspaceEntry::new(
            1,
            d,
            rank,
            SHatMode::RmsMatch,
            true,
            norm_s.clone(),
            norm_a,
            entry_a_t,
            entry_b_t,
            &gs_raw,
            &gm_raw,
        )
        .unwrap();

        let mix_a_t: Vec<f32> = (0..d * rank)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.02)
            .collect();
        let mix_b_t: Vec<f32> = (0..rank * d)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.02)
            .collect();
        let mixer = PreFoldedCrossPassMixer::new(
            1,
            d,
            rank,
            true,
            norm_s,
            mix_a_t,
            mix_b_t,
            &gm_raw,
            &gs_raw,
        )
        .unwrap();

        let mut cfg = LoopConfig::default();
        cfg.core_start = 1;
        cfg.core_end = 3;
        cfg.num_passes = 2;
        cfg.delta_rms_match = true;
        cfg.loop_cd_omega = 0.15;
        cfg.loop_cd_thinking = false;
        let mut mixer_map = HashMap::new();
        mixer_map.insert(1usize, mixer.clone());
        let adapter = LoadedLoopAdapter {
            cfg: cfg.clone(),
            entries: vec![entry.clone()],
            mixers: vec![mixer_map],
            core_loras: vec![HashMap::new()],
            coda_loras: HashMap::new(),
        };

        let scratch = LoopGraphScratch::allocate(&dev, 1, d, 0, 0, Some(&adapter)).unwrap();

        let anchor_gpu = upload_f32(&dev, &anchor, vec![1, d]).unwrap();
        let s_prev_gpu = upload_f32(&dev, &s_prev, vec![1, d]).unwrap();
        let hidden_gpu = upload_f32(&dev, &anchor, vec![1, d]).unwrap();
        let hidden_rocm = as_rocm(hidden_gpu.as_ref(), "hidden").unwrap();

        scratch
            .copy_hidden_into(
                &dev,
                anchor_gpu.as_ref(),
                as_rocm(scratch.anchor_h.as_ref(), "anchor_h").unwrap(),
            )
            .unwrap();
        scratch
            .copy_hidden_into(
                &dev,
                s_prev_gpu.as_ref(),
                as_rocm(scratch.s_prev.as_ref(), "s_prev").unwrap(),
            )
            .unwrap();
        scratch
            .copy_hidden_into(
                &dev,
                s_prev_gpu.as_ref(),
                as_rocm(scratch.s_ref.as_ref(), "s_ref").unwrap(),
            )
            .unwrap();

        // 1. WorkspaceEntry parity
        scratch.record_workspace_entry(&dev, 0, hidden_rocm, false).unwrap();
        dev.synchronize();
        let gpu_entry_bytes = hidden_rocm.copy_to_host().unwrap();
        let gpu_entry: Vec<f32> = gpu_entry_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let cpu_entry = entry.forward_f32(&anchor, &s_prev, 1, false);
        let entry_max_diff = gpu_entry
            .iter()
            .zip(cpu_entry.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(entry_max_diff < 1e-5, "workspace_entry max_diff={entry_max_diff}");

        // 2. CrossPassMixer parity
        scratch
            .record_cross_pass_mixer(&dev, 0, 1, hidden_rocm, true, false)
            .unwrap();
        dev.synchronize();
        let gpu_mix_bytes = hidden_rocm.copy_to_host().unwrap();
        let gpu_mix: Vec<f32> = gpu_mix_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let cpu_mix = mixer.forward_f32(&cpu_entry, &s_prev, 1, false);
        let mix_max_diff = gpu_mix
            .iter()
            .zip(cpu_mix.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(mix_max_diff < 1e-5, "cross_pass_mixer max_diff={mix_max_diff}");

        // 3. LoopCD-Hidden parity
        scratch
            .record_loop_cd_hidden(&dev, hidden_rocm, false, 0.15, true)
            .unwrap();
        dev.synchronize();
        let gpu_cd_bytes = hidden_rocm.copy_to_host().unwrap();
        let gpu_cd: Vec<f32> = gpu_cd_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let cpu_cd = apply_loop_cd_hidden(
            &grim_backend_cpu::cpu_tensor(cpu_mix, Shape::new(vec![1, d])),
            &grim_backend_cpu::cpu_tensor(s_prev, Shape::new(vec![1, d])),
            0.15,
            1,
            d,
            true,
            LoopCdRmsMode::PerStream,
            0.0,
            None,
        )
        .unwrap()
        .to_vec_f32()
        .unwrap();
        let cd_max_diff = gpu_cd
            .iter()
            .zip(cpu_cd.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[GPU0 loop_boundary_ops parity] entry={entry_max_diff:.3e} mix={mix_max_diff:.3e} cd={cd_max_diff:.3e}"
        );
        assert!(cd_max_diff < 1e-5, "loop_cd_hidden max_diff={cd_max_diff}");
    }
}
