//! Loop configuration, schema normalization, pass-slot clamping, and topology validation.

use std::collections::HashSet;

use grim_core::error::{Error, Result};
use serde::{Deserialize, Serialize};

/// Checkpoint tensor/metadata schema family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum LoopSchema {
    /// `loopedqwen-main` dense `v1`/`v2`/`v3`/`v3.1`/`v4`/`v4.1` (`core_steps.*`, `1.0`-centered norms).
    #[default]
    LoopedQwenDense,
    /// `alesha-pro` `version: 3` MoE (`core_steps.*`/`coda.*`, `hc_count=4`, `1.0`-centered norms).
    AleshaV3,
    /// `loopedqwen-next` `looped-qwen4-exp-v1` (`cross_pass_mixers.*`/`layers.*`, `0.0`-centered norms).
    LoopedQwen4ExpV1,
}

/// How `WorkspaceEntry` scales `norm_s(s_prev)` to match `anchor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SHatMode {
    /// Full RMS match `ns * (rms(anchor) / rms(ns))`.
    #[default]
    RmsMatch,
    /// `ns * rms(anchor)` (`alesha_v3`).
    MulRefRms,
}

/// Source tensor fed into `CrossPassMixer` on extra pass `p >= 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum MixerSource {
    /// Exit state of the previous core pass (`m_{p-1}`, default for `LoopedQwenDense` & `AleshaV3`).
    #[default]
    CoreExit,
    /// Pre-layer tap from the same core layer on pass `p-1` (`looped-qwen4-exp-v1`).
    LayerTap,
}

/// Reference pass for `LoopCD-Hidden` extrapolation (`m_{T-1} + omega * (m_{T-1} - m_ref)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum LoopCdRef {
    /// Previous pass exit `m_{T-2}` (default for `T >= 3`).
    #[default]
    Prev,
    /// Pass-0 exit `m_0` (default for `T == 2`).
    First,
}

/// RMS matching granularity for `LoopCD-Hidden`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum LoopCdRmsMode {
    /// Per-stream `[..., hc_count, hidden]` RMS match.
    #[default]
    PerStream,
    /// Global `[..., hc_count * hidden]` RMS match (`alesha_v3`).
    Global,
}

/// Clamp `(p_idx, rem_idx)` to trained slot bounds so `T > T_train` extrapolates safely.
#[inline]
pub fn clamp_pass_slot(
    idx: usize,
    n_slots: usize,
    max_trained_slot: Option<usize>,
    env_clamp: Option<usize>,
) -> usize {
    if n_slots == 0 {
        return 0;
    }
    let mut cap = n_slots - 1;
    if let Some(m) = max_trained_slot {
        cap = cap.min(m);
    }
    if let Some(e) = env_clamp {
        cap = cap.min(e);
    }
    idx.min(cap)
}

/// Runtime overrides supplied via CLI flags or environment variables.
#[derive(Debug, Clone, Default)]
pub struct LoopOverrides {
    pub num_passes: Option<usize>,
    pub loop_cd_omega: Option<f32>,
    pub loop_cd_ref: Option<LoopCdRef>,
    pub loop_cd_thinking: Option<bool>,
    pub loop_cd_outlier_thresh: Option<f32>,
    pub control_t1: Option<bool>,
    pub anchor_only: Option<bool>,
    pub delta_rms_match: Option<bool>,
    pub clamp_pass_idx: Option<usize>,
    pub think_start_token_id: Option<u32>,
    pub think_end_token_id: Option<u32>,
}

/// Unified runtime configuration for a retrofitted recurrent-depth loop adapter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopConfig {
    pub schema: LoopSchema,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub max_passes: usize,
    pub max_trained_passes: Option<usize>,
    pub hc_count: usize,
    pub hidden_size: usize,
    pub entry_rank: usize,
    pub mixer_rank: usize,
    /// Physical layer indices inside `core_start..core_end` that carry a `CrossPassMixer`.
    pub mixer_layers: Vec<usize>,
    pub mixer_source: MixerSource,
    pub s_hat_mode: SHatMode,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub coda_lora_rank: usize,
    pub coda_lora_layers: usize,
    pub per_pass_conditioning: bool,
    pub delta_rms_match: bool,
    pub loop_cd_omega: f32,
    pub loop_cd_ref: LoopCdRef,
    pub loop_cd_rms_match: bool,
    pub loop_cd_rms_mode: LoopCdRmsMode,
    /// Gate `LoopCD-Hidden` to active `<think>...</think>` spans (`omega = 0` outside).
    pub loop_cd_thinking: bool,
    /// FP32 outlier channel threshold (`0.0` = disabled; `8.0` = standard guard).
    pub loop_cd_outlier_thresh: f32,
    /// Single-pass LoRA ablation control (`T=1` with Pass-0 Core + Coda LoRAs, channel shut).
    pub control_t1: bool,
    /// Discard `s_prev` at `WorkspaceEntry` / `CrossPassMixer` (isolates static depth vs state carry).
    pub anchor_only: bool,
    pub clamp_pass_idx: Option<usize>,
    pub think_start_token_id: u32,
    pub think_end_token_id: u32,
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            schema: LoopSchema::LoopedQwenDense,
            core_start: 24,
            core_end: 40,
            num_passes: 3,
            max_passes: 8,
            max_trained_passes: Some(4),
            hc_count: 1,
            hidden_size: 5120,
            entry_rank: 128,
            mixer_rank: 128,
            mixer_layers: (24..40).collect(),
            mixer_source: MixerSource::CoreExit,
            s_hat_mode: SHatMode::RmsMatch,
            lora_rank: 16,
            lora_alpha: 32.0,
            coda_lora_rank: 16,
            coda_lora_layers: 12,
            per_pass_conditioning: true,
            delta_rms_match: false,
            loop_cd_omega: 0.15,
            loop_cd_ref: LoopCdRef::Prev,
            loop_cd_rms_match: true,
            loop_cd_rms_mode: LoopCdRmsMode::PerStream,
            loop_cd_thinking: true,
            loop_cd_outlier_thresh: 0.0,
            control_t1: false,
            anchor_only: false,
            clamp_pass_idx: None,
            think_start_token_id: 248_068,
            think_end_token_id: 248_069,
        }
    }
}

impl LoopConfig {
    /// Parse a sibling `.json` adapter metadata file (supports `loopedqwen` v1..v4.1,
    /// `alesha_v3`, and `looped-qwen4-exp-v1`) and apply runtime overrides.
    pub fn from_metadata_json(raw: &serde_json::Value, overrides: &LoopOverrides) -> Self {
        let lc = raw.get("loop_config").unwrap_or(raw);
        let top_ver = raw.get("version").and_then(|v| v.as_u64());
        let lc_ver = lc.get("version").and_then(|v| v.as_u64());

        let has_hc = lc
            .get("hc_count")
            .and_then(|v| v.as_u64())
            .map(|h| h > 1)
            .unwrap_or(false);
        let is_alesha_v3 = (top_ver == Some(3) || lc_ver == Some(3)) && has_hc
            || lc.get("lora_moe_router").is_some()
            || lc.get("router_lora_rank").is_some();
        let is_qwen4_v1 = !is_alesha_v3
            && (has_hc
                || lc.get("mixer_layers").is_some()
                || lc.get("s_hat_mode").is_some());

        let schema = if is_alesha_v3 {
            LoopSchema::AleshaV3
        } else if is_qwen4_v1 {
            LoopSchema::LoopedQwen4ExpV1
        } else {
            LoopSchema::LoopedQwenDense
        };

        let mut cfg = Self {
            schema,
            ..Self::default()
        };

        let gu = |k: &str| lc.get(k).or_else(|| raw.get(k)).and_then(|v| v.as_u64()).map(|v| v as usize);
        let gf = |k: &str| lc.get(k).or_else(|| raw.get(k)).and_then(|v| v.as_f64()).map(|v| v as f32);
        let gb = |k: &str| lc.get(k).or_else(|| raw.get(k)).and_then(|v| v.as_bool());
        let gs = |k: &str| lc.get(k).or_else(|| raw.get(k)).and_then(|v| v.as_str());

        if let Some(v) = gu("core_start") {
            cfg.core_start = v;
        } else if schema != LoopSchema::LoopedQwenDense {
            cfg.core_start = 16;
        }
        if let Some(v) = gu("core_end") {
            cfg.core_end = v;
        } else if schema != LoopSchema::LoopedQwenDense {
            cfg.core_end = 32;
        }
        if let Some(v) = gu("num_passes") {
            cfg.num_passes = v;
        }
        if let Some(v) = gu("max_passes") {
            cfg.max_passes = v;
        }
        cfg.max_trained_passes = gu("max_trained_passes")
            .or_else(|| gu("T_max"))
            .or_else(|| gu("t_max"))
            .or(cfg.max_trained_passes);
        if let Some(v) = gu("hc_count") {
            cfg.hc_count = v;
        } else if schema != LoopSchema::LoopedQwenDense {
            cfg.hc_count = 4;
        }
        if let Some(v) = gu("hidden_size") {
            cfg.hidden_size = v;
        } else if schema != LoopSchema::LoopedQwenDense {
            cfg.hidden_size = 2560;
        }
        if let Some(v) = gu("entry_rank") {
            cfg.entry_rank = v;
        }
        if let Some(v) = gu("mixer_rank") {
            cfg.mixer_rank = v;
        }
        if let Some(arr) = lc.get("mixer_layers").and_then(|v| v.as_array()) {
            cfg.mixer_layers = arr
                .iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect();
        } else {
            cfg.mixer_layers = (cfg.core_start..cfg.core_end).collect();
        }

        cfg.mixer_source = match gs("mixer_source") {
            Some("layer_tap") => MixerSource::LayerTap,
            Some("core_exit") => MixerSource::CoreExit,
            _ => match schema {
                LoopSchema::LoopedQwen4ExpV1 => MixerSource::LayerTap,
                LoopSchema::LoopedQwenDense | LoopSchema::AleshaV3 => MixerSource::CoreExit,
            },
        };
        cfg.s_hat_mode = match gs("s_hat_mode") {
            Some("mul_ref_rms") => SHatMode::MulRefRms,
            Some("rms_match") => SHatMode::RmsMatch,
            _ => match schema {
                LoopSchema::AleshaV3 => SHatMode::MulRefRms,
                _ => SHatMode::RmsMatch,
            },
        };

        if let Some(v) = gu("lora_rank") {
            cfg.lora_rank = v;
        }
        if let Some(v) = gf("lora_alpha") {
            cfg.lora_alpha = v;
        } else if top_ver.unwrap_or(2) < 2 && schema == LoopSchema::LoopedQwenDense {
            cfg.lora_alpha = 0.0; // v1 unscaled LoRA
        }
        if let Some(v) = gu("coda_lora_rank") {
            cfg.coda_lora_rank = v;
        }
        if let Some(v) = gu("coda_lora_layers") {
            cfg.coda_lora_layers = v;
        } else if schema == LoopSchema::AleshaV3 {
            cfg.coda_lora_layers = 8;
        }
        if let Some(v) = gb("per_pass_conditioning") {
            cfg.per_pass_conditioning = v;
        } else if top_ver.unwrap_or(2) < 2 && schema == LoopSchema::LoopedQwenDense {
            cfg.per_pass_conditioning = false;
        }
        if let Some(v) = gb("delta_rms_match") {
            cfg.delta_rms_match = v;
        }
        if let Some(v) = gf("loop_cd_omega") {
            cfg.loop_cd_omega = v;
        }
        if let Some(s) = gs("loop_cd_ref") {
            cfg.loop_cd_ref = if s == "first" {
                LoopCdRef::First
            } else {
                LoopCdRef::Prev
            };
        }
        if let Some(v) = gb("loop_cd_rms_match") {
            cfg.loop_cd_rms_match = v;
        }
        cfg.loop_cd_rms_mode = match gs("loop_cd_rms_mode") {
            Some("global") => LoopCdRmsMode::Global,
            Some("per_stream") => LoopCdRmsMode::PerStream,
            _ => match schema {
                LoopSchema::AleshaV3 => LoopCdRmsMode::Global,
                _ => LoopCdRmsMode::PerStream,
            },
        };
        if let Some(v) = gb("loop_cd_thinking") {
            cfg.loop_cd_thinking = v;
        }
        if let Some(v) = gf("loop_cd_outlier_thresh") {
            cfg.loop_cd_outlier_thresh = v;
        }
        if let Some(v) = gb("control_t1") {
            cfg.control_t1 = v;
        }
        if let Some(v) = gu("think_start_token_id") {
            cfg.think_start_token_id = v as u32;
        }
        if let Some(v) = gu("think_end_token_id") {
            cfg.think_end_token_id = v as u32;
        }

        cfg.apply_overrides(overrides);
        cfg
    }

    pub fn apply_overrides(&mut self, ov: &LoopOverrides) {
        if let Some(v) = ov.control_t1 {
            self.control_t1 = v;
        }
        if let Some(v) = ov.anchor_only {
            self.anchor_only = v;
        }
        if let Some(v) = ov.delta_rms_match {
            self.delta_rms_match = v;
        }
        if let Some(v) = ov.clamp_pass_idx {
            self.clamp_pass_idx = Some(v);
        }
        if self.control_t1 {
            self.num_passes = 1;
        } else if let Some(t) = ov.num_passes {
            self.num_passes = t;
        }
        if let Some(w) = ov.loop_cd_omega {
            self.loop_cd_omega = w;
        }
        if let Some(r) = ov.loop_cd_ref {
            self.loop_cd_ref = r;
        }
        if let Some(th) = ov.loop_cd_thinking {
            self.loop_cd_thinking = th;
        }
        if let Some(o) = ov.loop_cd_outlier_thresh {
            self.loop_cd_outlier_thresh = o;
        }
        if let Some(id) = ov.think_start_token_id {
            self.think_start_token_id = id;
        }
        if let Some(id) = ov.think_end_token_id {
            self.think_end_token_id = id;
        }
    }

    #[inline]
    pub fn effective_passes(&self) -> usize {
        if self.control_t1 {
            1
        } else {
            self.num_passes.max(1)
        }
    }

    #[inline]
    pub fn core_len(&self) -> usize {
        self.core_end.saturating_sub(self.core_start)
    }

    #[inline]
    pub fn stream_dim(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    #[inline]
    pub fn max_trained_slot(&self) -> Option<usize> {
        self.max_trained_passes
            .filter(|&t| t >= 2)
            .map(|t| t - 2)
    }

    /// Total virtual cache slots: `N_pre + T * N_core + N_coda`.
    #[inline]
    pub fn total_virtual_slots(&self, num_physical_layers: usize) -> usize {
        let t = self.effective_passes();
        num_physical_layers + (t.saturating_sub(1)) * self.core_len()
    }

    /// Deterministic mapping from each virtual cache slot `0..total_slots` to its physical layer id.
    pub fn slot_to_physical(&self, num_physical_layers: usize) -> Vec<usize> {
        let t = self.effective_passes();
        let mut map = Vec::with_capacity(self.total_virtual_slots(num_physical_layers));
        for lid in 0..self.core_start {
            map.push(lid);
        }
        for _pass in 0..t {
            for lid in self.core_start..self.core_end {
                map.push(lid);
            }
        }
        for lid in self.core_end..num_physical_layers {
            map.push(lid);
        }
        map
    }

    /// Validate topology against a concrete backbone's layer count and macro-block stride.
    pub fn validate(&self, num_physical_layers: usize, macro_block_stride: usize) -> Result<()> {
        if self.num_passes < 1 {
            return Err(Error::Config("grim-loops: num_passes must be >= 1".into()));
        }
        if self.core_start == 0 || self.core_start >= self.core_end || self.core_end >= num_physical_layers {
            return Err(Error::Config(format!(
                "grim-loops: require 0 < core_start ({}) < core_end ({}) < num_layers ({})",
                self.core_start, self.core_end, num_physical_layers
            )));
        }
        let stride = macro_block_stride.max(1);
        if self.core_start % stride != 0 || self.core_end % stride != 0 {
            return Err(Error::Config(format!(
                "grim-loops: core_start ({}) and core_end ({}) must be multiples of macro_block_stride ({stride})",
                self.core_start, self.core_end
            )));
        }
        if !self.loop_cd_omega.is_finite() {
            return Err(Error::Config(format!(
                "grim-loops: loop_cd_omega must be finite, got {}",
                self.loop_cd_omega
            )));
        }
        for &lid in &self.mixer_layers {
            if lid < self.core_start || lid >= self.core_end {
                return Err(Error::Config(format!(
                    "grim-loops: mixer layer {lid} outside core [{}..{})",
                    self.core_start, self.core_end
                )));
            }
        }
        Ok(())
    }

    pub fn mixer_layer_set(&self) -> HashSet<usize> {
        self.mixer_layers.iter().copied().collect()
    }
}
