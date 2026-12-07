//! Architecture-agnostic `LoopableBackbone` trait and `LoopRunner` trunk orchestrator.

use std::collections::HashMap;

use grim_core::error::Result;
use grim_core::session::SessionT;
use grim_tensor::{Device, Tensor};

use crate::config::{LoopCdRef, MixerSource};
use crate::loader::LoadedLoopAdapter;
use crate::lora::LayerLoraBank;
use crate::math::apply_loop_cd_hidden;

/// Residual stream geometry of a backbone (`hc_count = 1` dense, `hc_count = 4` HyperConnection MoE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamLayout {
    pub hc_count: usize,
    pub hidden_size: usize,
}

/// Minimal opt-in contract implemented by architectures in `grim-models/transformer`.
pub trait LoopableBackbone {
    fn num_physical_layers(&self) -> usize;

    /// Macro-block stride (`1` for standard transformers, `4` for `3×GDN + 1×FullAttn` hybrids).
    fn macro_block_stride(&self) -> usize {
        1
    }

    fn stream_layout(&self) -> StreamLayout;

    /// Owning device of physical layer `phys_layer` (used for cross-GPU boundary transfers).
    fn layer_device(&self, phys_layer: usize) -> &Device;

    /// Ensure `session` holds `slot_to_physical.len()` isolated cache slots.
    fn ensure_virtual_cache_slots(
        &self,
        session: &mut dyn SessionT,
        slot_to_physical: &[usize],
    ) -> Result<()>;

    /// Execute physical layer `phys_layer` using isolated `cache_slot` and optional pass LoRAs.
    fn run_layer(
        &self,
        phys_layer: usize,
        cache_slot: usize,
        h: &Tensor,
        positions: &[u32],
        session: &mut dyn SessionT,
        pass_loras: Option<&LayerLoraBank>,
    ) -> Result<Tensor>;
}

/// Drives Prelude -> Core (x T) -> LoopCD-Hidden -> Coda over any [`LoopableBackbone`].
pub struct LoopRunner;

impl LoopRunner {
    pub fn run_trunk<B: LoopableBackbone + ?Sized>(
        backbone: &B,
        adapter: &LoadedLoopAdapter,
        h_embed: Tensor,
        positions: &[u32],
        session: &mut dyn SessionT,
        thinking_mask: Option<&[bool]>,
    ) -> Result<Tensor> {
        let cfg = &adapter.cfg;
        let n_layers = backbone.num_physical_layers();
        cfg.validate(n_layers, backbone.macro_block_stride())?;

        let slot_map = cfg.slot_to_physical(n_layers);
        backbone.ensure_virtual_cache_slots(session, &slot_map)?;

        let t_eff = cfg.effective_passes();
        let mut h = h_embed;
        let mut slot = 0usize;

        // 1. Prelude `0 .. core_start` (runs once, frozen).
        for lid in 0..cfg.core_start {
            h = backbone.run_layer(lid, slot, &h, positions, session, None)?;
            slot += 1;
        }

        let anchor_h = h.clone();
        let is_core_exit = cfg.mixer_source == MixerSource::CoreExit;
        let mixer_set = cfg.mixer_layer_set();
        let mut prev_taps: HashMap<usize, Tensor> = HashMap::new();

        // 2. Core Pass 0 `core_start .. core_end`.
        let ctrl_loras = if cfg.control_t1 {
            adapter.core_loras.first()
        } else {
            None
        };
        for lid in cfg.core_start..cfg.core_end {
            if !is_core_exit && t_eff > 1 && mixer_set.contains(&lid) {
                prev_taps.insert(lid, h.clone());
            }
            let loras = ctrl_loras.and_then(|m| m.get(&lid));
            h = backbone.run_layer(lid, slot, &h, positions, session, loras)?;
            slot += 1;
        }

        // Fast path: `T == 1` (or `control_t1`) -> Coda directly, bit-exact stock identity at T=1.
        if t_eff == 1 {
            for lid in cfg.core_end..n_layers {
                let loras = if cfg.control_t1 {
                    adapter.coda_loras.get(&lid)
                } else {
                    None
                };
                h = backbone.run_layer(lid, slot, &h, positions, session, loras)?;
                slot += 1;
            }
            return Ok(h);
        }

        let s_0 = h.clone();
        let mut s_prev = s_0.clone();
        let mut s_penultimate = s_0.clone();

        // 3. Extra Core Passes `p = 1 .. T - 1`.
        for p in 1..t_eff {
            let p_idx = p - 1;
            if p == t_eff - 1 {
                s_penultimate = s_prev.clone();
            }

            // Cross-GPU safety: bring `s_prev` onto `anchor_h`'s device before WorkspaceEntry.
            let s_prev_on_entry = if s_prev.device() != anchor_h.device() {
                grim_nn::modules::move_to_device(&s_prev, anchor_h.device())?
            } else {
                s_prev.clone()
            };
            let mut h_cur = adapter.entries[p_idx].forward(&anchor_h, &s_prev_on_entry, cfg.anchor_only)?;
            let mut next_taps: HashMap<usize, Tensor> = HashMap::new();
            let pass_mixers = &adapter.mixers[p_idx];
            let pass_loras_map = adapter.core_loras.get(p_idx);

            for lid in cfg.core_start..cfg.core_end {
                let layer_dev = backbone.layer_device(lid);
                if h_cur.device() != layer_dev {
                    h_cur = grim_nn::modules::move_to_device(&h_cur, layer_dev)?;
                }
                if let Some(mixer) = pass_mixers.get(&lid) {
                    let m_raw = if is_core_exit {
                        &s_prev
                    } else {
                        prev_taps
                            .get(&lid)
                            .expect("prev_taps populated for all mixer_layers")
                    };
                    let m_in = if m_raw.device() != layer_dev {
                        grim_nn::modules::move_to_device(m_raw, layer_dev)?
                    } else {
                        m_raw.clone()
                    };
                    if !is_core_exit && p < t_eff - 1 {
                        next_taps.insert(lid, h_cur.clone());
                    }
                    h_cur = mixer.forward(&h_cur, &m_in, cfg.anchor_only)?;
                }
                let loras = pass_loras_map.and_then(|m| m.get(&lid));
                h_cur = backbone.run_layer(lid, slot, &h_cur, positions, session, loras)?;
                slot += 1;
            }
            prev_taps = next_taps;
            s_prev = h_cur;
        }

        // 4. LoopCD-Hidden extrapolation right before Coda.
        let mut coda_in = s_prev;
        if cfg.loop_cd_omega != 0.0 && t_eff >= 2 {
            let ref_s = match cfg.loop_cd_ref {
                LoopCdRef::First => &s_0,
                LoopCdRef::Prev => &s_penultimate,
            };
            let ref_on_dev = if ref_s.device() != coda_in.device() {
                grim_nn::modules::move_to_device(ref_s, coda_in.device())?
            } else {
                ref_s.clone()
            };
            let layout = backbone.stream_layout();
            let eff_mask = if cfg.loop_cd_thinking {
                thinking_mask
            } else {
                None
            };
            coda_in = apply_loop_cd_hidden(
                &coda_in,
                &ref_on_dev,
                cfg.loop_cd_omega,
                layout.hc_count,
                layout.hidden_size,
                cfg.loop_cd_rms_match,
                cfg.loop_cd_rms_mode,
                cfg.loop_cd_outlier_thresh,
                eff_mask,
            )?;
        }

        // 5. Coda `core_end .. n_layers`.
        let mut h_out = coda_in;
        for lid in cfg.core_end..n_layers {
            let loras = adapter.coda_loras.get(&lid);
            h_out = backbone.run_layer(lid, slot, &h_out, positions, session, loras)?;
            slot += 1;
        }
        Ok(h_out)
    }
}
