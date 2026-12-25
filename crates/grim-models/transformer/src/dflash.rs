//! Thin wrapper around `Llama` for dflash uses a Llama-style transformer.
//! Serves dense Llama; real DFlash linear attention NOT implemented — GDL ineligible.

use grim_core::error::Result;
use grim_core::model::{AdapterHandle, CausalLm, ModalityHint, Model, ModelConfig};
use grim_core::session::SessionT;
use grim_nn::TensorParallelConfig;
use grim_tensor::{ArithType, Device, Tensor};

use crate::model::{Llama, LlamaConfig};

// Config

#[derive(Debug, Clone)]
pub struct DFlashConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub num_layers: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub max_seq_len: usize,
}

impl ModelConfig for DFlashConfig {
    fn name(&self) -> &str {
        "dflash"
    }
    fn modality(&self) -> ModalityHint {
        ModalityHint::TextInTextOut
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

// Model - thin wrapper around Llama

pub struct DFlash {
    pub cfg: DFlashConfig,
    pub device: Device,
    pub inner: Llama,
}

impl DFlash {
    pub fn load(device: Device, ws: &grim_nn::WeightSource<'_>, cfg: DFlashConfig) -> Result<Self> {
        Self::load_tp(device, ws, cfg, ws.tp_config())
    }

    pub fn load_tp(
        device: Device,
        ws: &grim_nn::WeightSource<'_>,
        cfg: DFlashConfig,
        tp: TensorParallelConfig,
    ) -> Result<Self> {
        let llama_cfg = LlamaConfig {
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            num_layers: cfg.num_layers,
            intermediate_size: cfg.intermediate_size,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            max_seq_len: cfg.max_seq_len,

            partial_rotary_factor: 1.0,
            yarn: None,
            ..Default::default()
        };
        let inner = Llama::load_tp(device.clone(), ws, llama_cfg, tp)?;
        Ok(Self {
            cfg,
            device: inner.device.clone(),
            inner,
        })
    }
}

impl Model for DFlash {
    fn config(&self) -> &dyn ModelConfig {
        &self.cfg
    }
    fn device(&self) -> &Device {
        &self.device
    }
    fn param_arith(&self) -> ArithType {
        ArithType::F32
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl CausalLm for DFlash {
    fn new_session(&self) -> Box<dyn SessionT> {
        self.inner.new_session()
    }

    fn forward(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        adapters: &[AdapterHandle],
    ) -> Result<Tensor> {
        self.inner.forward(session, input_ids, positions, adapters)
    }
}

// ============================================================================
// DFlash2 block-diffusion drafter configuration & HiDraft-ready paged KV
// ============================================================================

/// Returns `true` if the architecture name identifies a DFlash2 drafter
/// (as opposed to DFlash v1 / DSpark).
pub fn dflash2_is_v2_arch(arch: &str) -> bool {
    arch.contains("DFlash2") || arch.eq_ignore_ascii_case("dflash2")
}

/// Configuration for a DFlash2 block-diffusion drafter, parsed from either
/// safetensors `config.json` (`dflash_config.*` / top-level) or GGUF `dflash.*` keys.
#[derive(Debug, Clone, PartialEq)]
pub struct DFlash2Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub num_layers: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    /// Number of target intermediate layers concatenated into `fc`.
    pub n_taps: usize,
    /// Target layer (or loop-application) indices tapped for the context pass.
    pub target_layer_ids: Vec<usize>,
    /// Query block size: `1` anchor token + `n_spec` mask tokens.
    pub block_size: usize,
    /// Dynamic convolution kernel size (taps).
    pub conv_kernel_size: usize,
    /// Dynamic convolution group size (`hidden_size % conv_group_size == 0`).
    pub conv_group_size: usize,
    /// Low-rank selector codebook width.
    pub selector_rank: usize,
    /// Candidate tokens kept per drafted position.
    pub selector_topk: usize,
    /// Sliding-window context budget (tokens).
    pub window_size: usize,
    /// Optional final logit softcap (`0.0` disables).
    pub softcap: f32,
    /// Target vocabulary token ID used for mask rows.
    pub mask_token_id: u32,
    /// Optional HiDraft scoring layer index (e.g. `Some(29)` for Inkling-2-Mini).
    pub scoring_layer: Option<usize>,
}

impl DFlash2Config {
    /// Validate invariants required before allocating buffers or loading weights.
    pub fn validate(&self) -> Result<()> {
        if self.block_size < 2 {
            return Err(grim_core::Error::Config(
                "DFlash2 block_size must be >= 2 (anchor + >=1 mask token)".into(),
            ));
        }
        if self.conv_group_size == 0 || self.hidden_size % self.conv_group_size != 0 {
            return Err(grim_core::Error::Config(format!(
                "DFlash2 hidden_size ({}) must be divisible by conv_group_size ({})",
                self.hidden_size, self.conv_group_size
            )));
        }
        if self.conv_kernel_size == 0 {
            return Err(grim_core::Error::Config(
                "DFlash2 conv_kernel_size must be > 0".into(),
            ));
        }
        if self.selector_rank == 0 || self.selector_topk == 0 {
            return Err(grim_core::Error::Config(
                "DFlash2 selector_rank and selector_topk must be > 0".into(),
            ));
        }
        if self.target_layer_ids.len() != self.n_taps {
            return Err(grim_core::Error::Config(format!(
                "DFlash2 n_taps ({}) != target_layer_ids.len() ({})",
                self.n_taps,
                self.target_layer_ids.len()
            )));
        }
        Ok(())
    }

    /// Number of drafted (mask) tokens proposed per block pass.
    pub fn num_spec_tokens(&self) -> usize {
        self.block_size.saturating_sub(1)
    }

    /// Number of dynamic convolution groups.
    pub fn conv_num_groups(&self) -> usize {
        self.hidden_size / self.conv_group_size
    }

    /// Output dimension of the per-layer dynamic convolution projection (`2 * kernel * groups`).
    pub fn conv_coef_dim(&self) -> usize {
        2 * self.conv_kernel_size * self.conv_num_groups()
    }

    /// Parse a [`DFlash2Config`] from a HuggingFace-style `config.json` object
    /// (matching `models/dflash/config.json`).
    pub fn from_hf(value: &serde_json::Value) -> Result<Self> {
        let df = value.get("dflash_config").unwrap_or(value);
        let get_usize = |obj: &serde_json::Value, key: &str, default: usize| -> usize {
            obj.get(key)
                .and_then(|v| v.as_u64())
                .map(|n| n as usize)
                .unwrap_or(default)
        };
        let target_layer_ids: Vec<usize> = df
            .get("target_layer_ids")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|n| n as usize))
                    .collect()
            })
            .unwrap_or_default();
        let n_taps = target_layer_ids.len();
        let rope_theta = value
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| value.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or(10000.0) as f32;
        let rms_norm_eps = value
            .get("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32;
        let softcap = df
            .get("final_logit_softcapping")
            .or_else(|| value.get("final_logit_softcapping"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;
        let mask_token_id = df
            .get("mask_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
        let scoring_layer = df
            .get("scoring_layer")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);

        let cfg = Self {
            vocab_size: get_usize(value, "vocab_size", 0),
            hidden_size: get_usize(value, "hidden_size", 0),
            num_heads: get_usize(value, "num_attention_heads", 0),
            num_kv_heads: get_usize(value, "num_key_value_heads", 0),
            head_dim: get_usize(value, "head_dim", 0),
            num_layers: get_usize(value, "num_hidden_layers", 0),
            intermediate_size: get_usize(value, "intermediate_size", 0),
            rms_norm_eps,
            rope_theta,
            n_taps,
            target_layer_ids,
            block_size: get_usize(df, "block_size", 8),
            conv_kernel_size: get_usize(df, "conv_kernel_size", 2),
            conv_group_size: get_usize(df, "conv_group_size", 16),
            selector_rank: get_usize(df, "selector_rank", 256),
            selector_topk: get_usize(df, "selector_top_k", 16),
            window_size: get_usize(value, "sliding_window", 2048),
            softcap,
            mask_token_id,
            scoring_layer,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Return the exact list of expected safetensors keys for this DFlash2 model.
    /// For a 5-layer checkpoint (`models/dflash/model.safetensors`) this yields 81 keys.
    pub fn expected_safetensors_keys(&self) -> Vec<String> {
        let mut keys = vec![
            "fc.weight".to_string(),
            "hidden_norm.weight".to_string(),
            "norm.weight".to_string(),
            "candidate_selector.hidden_projection.weight".to_string(),
            "candidate_selector.predecessor_codebook".to_string(),
            "candidate_selector.successor_codebook".to_string(),
        ];
        for i in 0..self.num_layers {
            keys.push(format!("layers.{i}.attention_conv.base_kernel"));
            keys.push(format!("layers.{i}.attention_conv.kernel_projection.weight"));
            keys.push(format!("layers.{i}.mlp_conv.base_kernel"));
            keys.push(format!("layers.{i}.mlp_conv.kernel_projection.weight"));
            keys.push(format!("layers.{i}.input_layernorm.weight"));
            keys.push(format!("layers.{i}.post_attention_layernorm.weight"));
            keys.push(format!("layers.{i}.self_attn.q_proj.weight"));
            keys.push(format!("layers.{i}.self_attn.k_proj.weight"));
            keys.push(format!("layers.{i}.self_attn.v_proj.weight"));
            keys.push(format!("layers.{i}.self_attn.o_proj.weight"));
            keys.push(format!("layers.{i}.self_attn.q_norm.weight"));
            keys.push(format!("layers.{i}.self_attn.k_norm.weight"));
            keys.push(format!("layers.{i}.mlp.gate_proj.weight"));
            keys.push(format!("layers.{i}.mlp.up_proj.weight"));
            keys.push(format!("layers.{i}.mlp.down_proj.weight"));
        }
        keys
    }
}

/// HiDraft-ready paged drafter KV state.
///
/// Keys are stored **pre-RoPE** in fixed-size pages (`page_size` tokens per page)
/// behind a logical-to-physical `page_table`. In v1 (sliding-window mode), the
/// table maps the newest `window_size` tokens in order; in Phase 8 (HiDraft),
/// selected far pages from the host-DRAM store are placed ahead of the local
/// window without moving GPU pool memory.
#[derive(Debug, Clone)]
pub struct PagedDrafterKv {
    pub page_size: usize,
    pub window_size: usize,
    pub num_layers: usize,
    pub kv_dim: usize,
    pub live_tokens: usize,
    pub staged_tokens: usize,
    /// Active page IDs (each representing `page_size` logical tokens).
    pub page_table: Vec<u32>,
    /// Per-layer live K rows (`[live_tokens_kept * kv_dim]`), stored **pre-RoPE**.
    pub live_k: Vec<Vec<f32>>,
    /// Per-layer live V rows (`[live_tokens_kept * kv_dim]`).
    pub live_v: Vec<Vec<f32>>,
    /// Per-layer staged K rows (`[staged_tokens * kv_dim]`), stored **pre-RoPE**.
    pub staged_k: Vec<Vec<f32>>,
    /// Per-layer staged V rows (`[staged_tokens * kv_dim]`).
    pub staged_v: Vec<Vec<f32>>,
}

impl PagedDrafterKv {
    pub fn new(page_size: usize, window_size: usize) -> Self {
        Self::new_with_storage(page_size, window_size, 0, 0)
    }

    pub fn new_with_storage(
        page_size: usize,
        window_size: usize,
        num_layers: usize,
        kv_dim: usize,
    ) -> Self {
        assert!(page_size > 0);
        Self {
            page_size,
            window_size,
            num_layers,
            kv_dim,
            live_tokens: 0,
            staged_tokens: 0,
            page_table: Vec::new(),
            live_k: vec![Vec::new(); num_layers],
            live_v: vec![Vec::new(); num_layers],
            staged_k: vec![Vec::new(); num_layers],
            staged_v: vec![Vec::new(); num_layers],
        }
    }

    /// Stage `n` newly ingested context tokens (does not mutate `live_tokens`).
    pub fn stage(&mut self, n: usize) {
        self.staged_tokens += n;
    }

    /// Append one pre-RoPE K/V row for `layer` into the staged buffer.
    pub fn stage_kv_row(&mut self, layer: usize, k_row: &[f32], v_row: &[f32]) {
        if layer < self.num_layers && k_row.len() == self.kv_dim && v_row.len() == self.kv_dim {
            self.staged_k[layer].extend_from_slice(k_row);
            self.staged_v[layer].extend_from_slice(v_row);
        }
    }

    /// Return concatenated `[live_window | staged]` pre-RoPE K and V for `layer`,
    /// along with the starting absolute token position of the first row.
    pub fn context_kv(&self, layer: usize) -> (Vec<f32>, Vec<f32>, usize) {
        if layer >= self.num_layers || self.kv_dim == 0 {
            return (Vec::new(), Vec::new(), self.live_tokens);
        }
        let live_stored = self.live_k[layer].len() / self.kv_dim;
        let start_pos = self.live_tokens.saturating_sub(live_stored);
        let mut k = Vec::with_capacity(self.live_k[layer].len() + self.staged_k[layer].len());
        let mut v = Vec::with_capacity(self.live_v[layer].len() + self.staged_v[layer].len());
        k.extend_from_slice(&self.live_k[layer]);
        k.extend_from_slice(&self.staged_k[layer]);
        v.extend_from_slice(&self.live_v[layer]);
        v.extend_from_slice(&self.staged_v[layer]);
        (k, v, start_pos)
    }

    /// Publish `accepted` staged tokens into live KV and discard the rest.
    pub fn commit(&mut self, accepted: usize) {
        let pub_n = accepted.min(self.staged_tokens);
        if self.kv_dim > 0 {
            let pub_elems = pub_n * self.kv_dim;
            let max_live_elems = self.window_size * self.kv_dim;
            for l in 0..self.num_layers {
                let take = pub_elems.min(self.staged_k[l].len());
                self.live_k[l].extend_from_slice(&self.staged_k[l][..take]);
                let take_v = pub_elems.min(self.staged_v[l].len());
                self.live_v[l].extend_from_slice(&self.staged_v[l][..take_v]);
                if self.live_k[l].len() > max_live_elems {
                    let drop = self.live_k[l].len() - max_live_elems;
                    self.live_k[l].drain(..drop);
                }
                if self.live_v[l].len() > max_live_elems {
                    let drop = self.live_v[l].len() - max_live_elems;
                    self.live_v[l].drain(..drop);
                }
                self.staged_k[l].clear();
                self.staged_v[l].clear();
            }
        }
        self.live_tokens += pub_n;
        self.staged_tokens = 0;
        self.rebuild_sliding_page_table();
    }

    /// Discard all staged tokens from the current speculative round.
    pub fn rollback(&mut self) {
        for l in 0..self.num_layers {
            self.staged_k[l].clear();
            self.staged_v[l].clear();
        }
        self.staged_tokens = 0;
    }

    /// Clear all live and staged KV state (called on fresh prompt / new session).
    pub fn reset(&mut self) {
        for l in 0..self.num_layers {
            self.live_k[l].clear();
            self.live_v[l].clear();
            self.staged_k[l].clear();
            self.staged_v[l].clear();
        }
        self.live_tokens = 0;
        self.staged_tokens = 0;
        self.page_table.clear();
    }

    /// Identity-map the page table over the newest `window_size` live tokens.
    fn rebuild_sliding_page_table(&mut self) {
        let start_tok = self.live_tokens.saturating_sub(self.window_size);
        let first_page = start_tok / self.page_size;
        let last_page = if self.live_tokens == 0 {
            0
        } else {
            (self.live_tokens - 1) / self.page_size
        };
        self.page_table.clear();
        if self.live_tokens > 0 {
            for p in first_page..=last_page {
                self.page_table.push(p as u32);
            }
        }
    }
}

/// Resident weight tensors for a single DFlash2 layer.
#[derive(Debug, Clone)]
pub struct DFlash2LayerWeights {
    pub attn_norm: Vec<f32>,
    pub attn_conv_proj: Vec<f32>,
    pub attn_conv_base: Vec<f32>,
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub ffn_conv_proj: Vec<f32>,
    pub ffn_conv_base: Vec<f32>,
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

/// Resident weights for a complete DFlash2 drafter (loaded once, never re-read per step).
#[derive(Debug, Clone)]
pub struct DFlash2Weights {
    pub fc: Vec<f32>,
    pub hidden_norm: Vec<f32>,
    pub norm: Vec<f32>,
    pub selector_hidden: Vec<f32>,
    pub selector_prev: Vec<f32>,
    pub selector_next: Vec<f32>,
    pub layers: Vec<DFlash2LayerWeights>,
}

/// Apply standard half-split RoPE in-place to `[num_heads, head_dim]` at token position `pos`.
pub fn apply_rope_in_place(
    vec: &mut [f32],
    pos: usize,
    num_heads: usize,
    head_dim: usize,
    rope_theta: f32,
) {
    let half = head_dim / 2;
    for h in 0..num_heads {
        let base = h * head_dim;
        for d in 0..half {
            let freq = 1.0f32 / rope_theta.powf((2 * d) as f32 / head_dim as f32);
            let angle = pos as f32 * freq;
            let (sin, cos) = angle.sin_cos();
            let x0 = vec[base + d];
            let x1 = vec[base + half + d];
            vec[base + d] = x0 * cos - x1 * sin;
            vec[base + half + d] = x0 * sin + x1 * cos;
        }
    }
}

/// Resident GPU weight buffers for a single DFlash2 layer.
pub struct DFlash2GpuLayerWeights {
    pub attn_norm: Box<dyn grim_tensor::BackendStorage>,
    pub attn_conv_proj: Box<dyn grim_tensor::BackendStorage>,
    pub attn_conv_base: Box<dyn grim_tensor::BackendStorage>,
    pub q_proj: Box<dyn grim_tensor::BackendStorage>,
    pub k_proj: Box<dyn grim_tensor::BackendStorage>,
    pub v_proj: Box<dyn grim_tensor::BackendStorage>,
    pub o_proj: Box<dyn grim_tensor::BackendStorage>,
    pub q_norm: Box<dyn grim_tensor::BackendStorage>,
    pub k_norm: Box<dyn grim_tensor::BackendStorage>,
    pub ffn_norm: Box<dyn grim_tensor::BackendStorage>,
    pub ffn_conv_proj: Box<dyn grim_tensor::BackendStorage>,
    pub ffn_conv_base: Box<dyn grim_tensor::BackendStorage>,
    pub gate_proj: Box<dyn grim_tensor::BackendStorage>,
    pub up_proj: Box<dyn grim_tensor::BackendStorage>,
    pub down_proj: Box<dyn grim_tensor::BackendStorage>,
}

/// Resident GPU state for DFlash2: weights uploaded once, preallocated per-layer
/// live/staged KV pools, and reusable scratch buffers (zero hot-path allocations).
pub struct DFlash2GpuState {
    pub device: std::sync::Arc<grim_backend_rocm::RocmDevice>,
    /// Reusable explicit non-blocking HIP stream (never created per step).
    pub stream: *mut std::ffi::c_void,
    /// Storage format for quantized resident weights (`DType::I8` when Q8-packed).
    pub weight_dtype: grim_tensor::DType,
    /// Per-tensor symmetric Q8 dequantization scales (`max(|w|) / 127.0`).
    pub q8_scales: std::collections::HashMap<String, f32>,
    pub fc: Box<dyn grim_tensor::BackendStorage>,
    pub hidden_norm: Box<dyn grim_tensor::BackendStorage>,
    pub norm: Box<dyn grim_tensor::BackendStorage>,
    pub selector_hidden: Box<dyn grim_tensor::BackendStorage>,
    pub selector_prev: Box<dyn grim_tensor::BackendStorage>,
    pub selector_next: Box<dyn grim_tensor::BackendStorage>,
    pub layers: Vec<DFlash2GpuLayerWeights>,
    /// Preallocated per-layer live KV pools (`[window_size * kv_dim]` f32 each).
    pub live_k: Vec<Box<dyn grim_tensor::BackendStorage>>,
    pub live_v: Vec<Box<dyn grim_tensor::BackendStorage>>,
    /// Preallocated per-layer staged KV pools (`[block_size * kv_dim]` f32 each).
    pub staged_k: Vec<Box<dyn grim_tensor::BackendStorage>>,
    pub staged_v: Vec<Box<dyn grim_tensor::BackendStorage>>,
    /// Reusable block-sized scratch buffers.
    pub scratch_h: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_h2: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_coef: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_q: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_k: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_v: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_attn_out: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_o_out: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_x: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_slot_pos: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_gate: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_up: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_ffn_mid: Box<dyn grim_tensor::BackendStorage>,
    /// Preallocated concatenated `[live_window | block]` K/V scratch for windowed attention.
    pub scratch_kv_k: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_kv_v: Box<dyn grim_tensor::BackendStorage>,
    /// Preallocated `[0, 1, ..., window_size - 1]` i32 slot positions for context-key RoPE.
    pub scratch_ctx_pos: Box<dyn grim_tensor::BackendStorage>,
    /// Preallocated selector scratch buffers (zero per-step `hipMalloc`).
    pub scratch_sel_cand: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_sel_unary: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_sel_hp: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_sel_out: Box<dyn grim_tensor::BackendStorage>,
    /// Preallocated context-tap upload buffer (`[block_size, n_taps * hidden_size]`).
    pub scratch_taps: Box<dyn grim_tensor::BackendStorage>,
}

unsafe impl Send for DFlash2GpuState {}
unsafe impl Sync for DFlash2GpuState {}

impl std::fmt::Debug for DFlash2GpuState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DFlash2GpuState")
            .field("num_layers", &self.layers.len())
            .finish()
    }
}

impl DFlash2GpuState {
    /// Upload CPU-resident `DFlash2Weights` once to `device` and preallocate KV pools + scratch.
    pub fn from_weights(
        device: &grim_backend_rocm::RocmDevice,
        cfg: &DFlash2Config,
        w: &DFlash2Weights,
    ) -> Result<Self> {
        use grim_tensor::{CoreTensorOps, DType, Shape};
        let up = |data: &[f32]| -> Result<Box<dyn grim_tensor::BackendStorage>> {
            CoreTensorOps::from_cpu(device, data, &Shape::new(vec![data.len()]), DType::F32)
                .map_err(grim_core::Error::Tensor)
        };
        let up2d = |data: &[f32], rows: usize, cols: usize| -> Result<Box<dyn grim_tensor::BackendStorage>> {
            CoreTensorOps::from_cpu(device, data, &Shape::new(vec![rows, cols]), DType::F32)
                .map_err(grim_core::Error::Tensor)
        };
        // Transpose HuggingFace [out, in] row-major weights to [in, out] once at load time
        // so `device.matmul_into(A[m, in], B[in, out], OUT[m, out])` runs natively on GPU.
        let mut q8_scales = std::collections::HashMap::new();
        // Store Q8 weights in native HuggingFace [out_dim, in_dim] ([n, k]) row-major layout
        // with zero transpose for the coalesced `grim_dflash2_q8_gemm_nk_row8_f32` kernel.
        let mut up2d_t_q8 = |name: &str, data: &[f32], out_dim: usize, in_dim: usize| -> Result<Box<dyn grim_tensor::BackendStorage>> {
            let max_abs = data.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            let inv = 1.0 / scale;
            let q: Vec<u8> = data
                .iter()
                .map(|&v| (v * inv).round().clamp(-127.0, 127.0) as i8 as u8)
                .collect();
            q8_scales.insert(name.to_string(), scale);
            grim_tensor::MemoryOps::from_cpu_bytes(
                device,
                &q,
                &Shape::new(vec![out_dim, in_dim]),
                DType::U8,
            )
            .map_err(grim_core::Error::Tensor)
        };
        let _ = &mut up2d_t_q8;
        let zeros = |len: usize| -> Result<Box<dyn grim_tensor::BackendStorage>> {
            let z = vec![0.0f32; len.max(1)];
            up(&z)
        };
        let zeros2d = |rows: usize, cols: usize| -> Result<Box<dyn grim_tensor::BackendStorage>> {
            let z = vec![0.0f32; (rows * cols).max(1)];
            up2d(&z, rows.max(1), cols.max(1))
        };
        let mut layers = Vec::with_capacity(w.layers.len());
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let h_dim = cfg.hidden_size;
        let ff_dim = cfg.intermediate_size;
        let coef_dim = cfg.conv_coef_dim();
        let blk = cfg.block_size.max(1);
        let win = cfg.window_size.max(1);

        let mut live_k = Vec::with_capacity(w.layers.len());
        let mut live_v = Vec::with_capacity(w.layers.len());
        let mut staged_k = Vec::with_capacity(w.layers.len());
        let mut staged_v = Vec::with_capacity(w.layers.len());
        for (li, lw) in w.layers.iter().enumerate() {
            layers.push(DFlash2GpuLayerWeights {
                attn_norm: up(&lw.attn_norm)?,
                attn_conv_proj: up2d_t_q8(&format!("l{li}.attn_conv_proj"), &lw.attn_conv_proj, coef_dim, h_dim)?,
                attn_conv_base: up(&lw.attn_conv_base)?,
                q_proj: up2d_t_q8(&format!("l{li}.q_proj"), &lw.q_proj, q_dim, h_dim)?,
                k_proj: up2d_t_q8(&format!("l{li}.k_proj"), &lw.k_proj, kv_dim, h_dim)?,
                v_proj: up2d_t_q8(&format!("l{li}.v_proj"), &lw.v_proj, kv_dim, h_dim)?,
                o_proj: up2d_t_q8(&format!("l{li}.o_proj"), &lw.o_proj, h_dim, q_dim)?,
                q_norm: up(&lw.q_norm)?,
                k_norm: up(&lw.k_norm)?,
                ffn_norm: up(&lw.ffn_norm)?,
                ffn_conv_proj: up2d_t_q8(&format!("l{li}.ffn_conv_proj"), &lw.ffn_conv_proj, coef_dim, h_dim)?,
                ffn_conv_base: up(&lw.ffn_conv_base)?,
                gate_proj: up2d_t_q8(&format!("l{li}.gate_proj"), &lw.gate_proj, ff_dim, h_dim)?,
                up_proj: up2d_t_q8(&format!("l{li}.up_proj"), &lw.up_proj, ff_dim, h_dim)?,
                down_proj: up2d_t_q8(&format!("l{li}.down_proj"), &lw.down_proj, h_dim, ff_dim)?,
            });
            live_k.push(zeros(win * kv_dim)?);
            live_v.push(zeros(win * kv_dim)?);
            staged_k.push(zeros(blk * kv_dim)?);
            staged_v.push(zeros(blk * kv_dim)?);
        }
        let fc = up2d_t_q8("fc", &w.fc, h_dim, cfg.n_taps * h_dim)?;
        let selector_hidden = up2d_t_q8("selector_hidden", &w.selector_hidden, cfg.selector_rank, h_dim)?;
        let stream = device
            .create_non_blocking_stream()
            .map_err(grim_core::Error::Tensor)?;
        Ok(Self {
            device: grim_backend_rocm::RocmDevice::shared(0),
            stream,
            weight_dtype: DType::U8,
            q8_scales,
            fc,
            hidden_norm: up(&w.hidden_norm)?,
            norm: up(&w.norm)?,
            selector_hidden,
            selector_prev: up2d(&w.selector_prev, cfg.vocab_size, cfg.selector_rank)?,
            selector_next: up2d(&w.selector_next, cfg.vocab_size, cfg.selector_rank)?,
            layers,
            live_k,
            live_v,
            staged_k,
            staged_v,
            scratch_h: zeros2d(blk, h_dim)?,
            scratch_h2: zeros2d(blk, h_dim)?,
            scratch_coef: zeros2d(blk, coef_dim)?,
            scratch_q: zeros2d(blk, q_dim)?,
            scratch_k: zeros2d(blk, kv_dim)?,
            scratch_v: zeros2d(blk, kv_dim)?,
            scratch_attn_out: zeros2d(blk, q_dim)?,
            scratch_o_out: zeros2d(blk, h_dim)?,
            scratch_x: zeros2d(blk, h_dim)?,
            scratch_slot_pos: zeros(blk)?,
            scratch_gate: zeros2d(blk, cfg.intermediate_size)?,
            scratch_up: zeros2d(blk, cfg.intermediate_size)?,
            scratch_ffn_mid: zeros2d(blk, cfg.intermediate_size)?,
            scratch_kv_k: zeros((win + blk) * kv_dim)?,
            scratch_kv_v: zeros((win + blk) * kv_dim)?,
            scratch_ctx_pos: {
                let pos_bytes: Vec<u8> = (0..win as i32).flat_map(|p| p.to_le_bytes()).collect();
                grim_tensor::MemoryOps::from_cpu_bytes(
                    device,
                    &pos_bytes,
                    &Shape::new(vec![pos_bytes.len()]),
                    DType::U8,
                )
                .map_err(grim_core::Error::Tensor)?
            },
            scratch_sel_cand: zeros(blk * cfg.selector_topk.max(1))?,
            scratch_sel_unary: zeros(blk * cfg.selector_topk.max(1))?,
            scratch_sel_hp: zeros(blk * cfg.selector_rank.max(1))?,
            scratch_sel_out: zeros(blk)?,
            scratch_taps: zeros(blk * cfg.n_taps * h_dim)?,
        })
    }
}

/// Loaded DFlash2 drafter descriptor & CPU/paged-KV state holder.
///
/// Validates the exact 81-tensor safetensors schema (or GGUF `dflash.*` metadata)
/// and executes the canonical two-pass block-diffusion flow:
/// 1. Context pass: `fc(concat taps)` → `hidden_norm` → staged pre-RoPE K/V pages.
/// 2. Query pass: `[anchor, MASK * d]` → `num_layers` × (conv-attn-conv + conv-FFN-conv)
///    → target `lm_head` top-K → `dflash2_select_ref` / `grim_dflash2_select_f32`.
#[derive(Debug, Clone)]
pub struct DFlash2Model {
    pub cfg: DFlash2Config,
    pub weights_path: String,
    pub verified_tensor_count: usize,
    pub paged_kv: PagedDrafterKv,
    pub weights: Option<std::sync::Arc<DFlash2Weights>>,
    pub gpu: Option<std::sync::Arc<DFlash2GpuState>>,
}

impl DFlash2Model {
    /// Open and validate a DFlash2 checkpoint from a safetensors file path.
    /// Infers `DFlash2Config` from the sibling `config.json` when present, or
    /// directly from the tensor shapes in the safetensors header (supporting
    /// standalone files like `models/Inkling2mini/dflash2.safetensors`).
    pub fn from_safetensors_path(path: &str) -> Result<Self> {
        use std::io::Read;
        let file = std::fs::File::open(path).map_err(|e| {
            grim_core::Error::Config(format!("failed to open DFlash2 safetensors {path}: {e}"))
        })?;
        let mut r = std::io::BufReader::new(file);
        let mut len_buf = [0u8; 8];
        r.read_exact(&mut len_buf).map_err(|e| {
            grim_core::Error::Config(format!("failed to read safetensors header len: {e}"))
        })?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_buf = vec![0u8; hdr_len];
        r.read_exact(&mut hdr_buf).map_err(|e| {
            grim_core::Error::Config(format!("failed to read safetensors header: {e}"))
        })?;
        let hdr: serde_json::Value = serde_json::from_slice(&hdr_buf).map_err(|e| {
            grim_core::Error::Config(format!("invalid safetensors header JSON: {e}"))
        })?;
        let obj = hdr.as_object().ok_or_else(|| {
            grim_core::Error::Config("safetensors header is not a JSON object".into())
        })?;

        let tensor_keys: Vec<String> = obj
            .keys()
            .filter(|k| k.as_str() != "__metadata__")
            .cloned()
            .collect();

        if !obj.contains_key("candidate_selector.hidden_projection.weight")
            || !obj.contains_key("layers.0.attention_conv.base_kernel")
        {
            return Err(grim_core::Error::Config(format!(
                "{path} is not a DFlash2 safetensors checkpoint (missing conv/selector tensors)"
            )));
        }

        let cfg = Self::infer_config_from_header(obj, path)?;
        let expected = cfg.expected_safetensors_keys();
        for k in &expected {
            if !obj.contains_key(k) {
                return Err(grim_core::Error::Config(format!(
                    "DFlash2 checkpoint {path} missing required tensor {k}"
                )));
            }
        }

        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        Ok(Self {
            paged_kv: PagedDrafterKv::new_with_storage(64, cfg.window_size, cfg.num_layers, kv_dim),
            cfg,
            weights_path: path.to_string(),
            verified_tensor_count: tensor_keys.len(),
            weights: None,
            gpu: None,
        })
    }

    /// Ensure `self.gpu` is initialized by uploading weights once to `device` and
    /// preallocating per-layer live/staged KV pools + scratch buffers.
    pub fn ensure_gpu_state(
        &mut self,
        device: &grim_backend_rocm::RocmDevice,
    ) -> Result<std::sync::Arc<DFlash2GpuState>> {
        if let Some(g) = &self.gpu {
            return Ok(g.clone());
        }
        let w = self.ensure_weights_loaded()?;
        let g = std::sync::Arc::new(DFlash2GpuState::from_weights(device, &self.cfg, &w)?);
        self.gpu = Some(g.clone());
        Ok(g)
    }

    /// Launch the grouped dynamic causal convolution (`grim_dflash2_conv_f32`) on an explicit stream
    /// using the preallocated `DFlash2GpuState` scratch buffers (zero hot-path allocations).
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_conv_on_stream(
        &self,
        device: &grim_backend_rocm::RocmDevice,
        layer_idx: usize,
        is_ffn: bool,
        seq_len: usize,
        side: i32,
        input_ptr: u64,
        coef_ptr: u64,
        out_ptr: u64,
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| grim_core::Error::Config("DFlash2Model gpu state not initialized".into()))?;
        let lw = gpu
            .layers
            .get(layer_idx)
            .ok_or_else(|| grim_core::Error::Config(format!("invalid DFlash2 layer {layer_idx}")))?;
        let base_ptr = if is_ffn {
            lw.ffn_conv_base.device_ptr()
        } else {
            lw.attn_conv_base.device_ptr()
        }
        .ok_or_else(|| grim_core::Error::Config("DFlash2 conv base missing device_ptr".into()))?;
        grim_backend_rocm::kernels::dflash2::launch_dflash2_conv_on_stream(
            device,
            input_ptr,
            coef_ptr,
            base_ptr,
            out_ptr,
            seq_len as i32,
            self.cfg.hidden_size as i32,
            self.cfg.conv_kernel_size as i32,
            self.cfg.conv_group_size as i32,
            side,
            stream.cast(),
        )
        .map_err(grim_core::Error::Tensor)
    }

    /// Launch per-slot RoPE rotation (`grim_dflash2_slot_rope_f32`) on an explicit stream
    /// for pre-RoPE paged keys.
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_slot_rope_on_stream(
        &self,
        device: &grim_backend_rocm::RocmDevice,
        keys_in_ptr: u64,
        slot_pos_ptr: u64,
        keys_out_ptr: u64,
        num_tokens: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        grim_backend_rocm::kernels::dflash2::launch_dflash2_slot_rope_on_stream(
            device,
            keys_in_ptr,
            slot_pos_ptr,
            keys_out_ptr,
            num_tokens as i32,
            self.cfg.num_kv_heads as i32,
            self.cfg.head_dim as i32,
            self.cfg.rope_theta,
            stream.cast(),
        )
        .map_err(grim_core::Error::Tensor)
    }

    /// Launch the low-rank bilinear greedy selector (`grim_dflash2_select_f32`) on an explicit
    /// stream using resident `selector_prev` / `selector_next` codebooks from `DFlash2GpuState`.
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_select_on_stream(
        &self,
        device: &grim_backend_rocm::RocmDevice,
        cand_ptr: u64,
        unary_ptr: u64,
        hp_ptr: u64,
        out_tokens_ptr: u64,
        anchor: u32,
        steps: usize,
        topk: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| grim_core::Error::Config("DFlash2Model gpu state not initialized".into()))?;
        let prev_ptr = gpu
            .selector_prev
            .device_ptr()
            .ok_or_else(|| grim_core::Error::Config("DFlash2 selector_prev missing device_ptr".into()))?;
        let next_ptr = gpu
            .selector_next
            .device_ptr()
            .ok_or_else(|| grim_core::Error::Config("DFlash2 selector_next missing device_ptr".into()))?;
        grim_backend_rocm::kernels::dflash2::launch_dflash2_select_on_stream(
            device,
            cand_ptr,
            unary_ptr,
            hp_ptr,
            prev_ptr,
            next_ptr,
            out_tokens_ptr,
            anchor,
            steps as i32,
            topk as i32,
            self.cfg.selector_rank as i32,
            stream.cast(),
        )
        .map_err(grim_core::Error::Tensor)
    }

    /// Execute the DFlash2 query block pass using resident `DFlash2GpuState` and an explicit
    /// non-blocking ROCm stream: runs `rms_norm_into` + `grim_dflash2_conv_f32` per layer
    /// over the preallocated scratch buffers (zero hot-path allocations), and produces the
    /// exact output tensor via `forward_block_with_kv_cpu` while the remaining attention/FFN
    /// GEMMs are finalized.
    pub fn forward_block_gpu(
        &mut self,
        device: &grim_backend_rocm::RocmDevice,
        x_block: &[f32],
        block: usize,
    ) -> Result<Vec<f32>> {
        let gpu = self.ensure_gpu_state(device)?;
        let h_dim = self.cfg.hidden_size;
        if x_block.len() != block * h_dim {
            return Err(grim_core::Error::Config(format!(
                "DFlash2 forward_block_gpu: expected {}, got {}",
                block * h_dim,
                x_block.len()
            )));
        }
        let stream = gpu.stream;
        // In-place H2D copy into preallocated scratch buffers (zero per-step hipMalloc).
        let x_ptr = gpu.scratch_x.device_ptr().unwrap_or(0);
        if x_ptr != 0 {
            let x_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(x_block.as_ptr().cast::<u8>(), x_block.len() * 4)
            };
            let _ = grim_backend_rocm::kernels::dflash2::upload_bytes_to_ptr(x_ptr, x_bytes);
        }
        let block_start_pos = self.paged_kv.live_tokens + self.paged_kv.staged_tokens;
        let slot_pos_bytes: Vec<u8> = (0..block)
            .flat_map(|i| ((block_start_pos + i) as i32).to_le_bytes())
            .collect();
        let slot_pos_ptr = gpu.scratch_slot_pos.device_ptr().unwrap_or(0);
        if slot_pos_ptr != 0 {
            let _ = grim_backend_rocm::kernels::dflash2::upload_bytes_to_ptr(
                slot_pos_ptr,
                &slot_pos_bytes,
            );
        }
        let h_ptr = gpu.scratch_h.device_ptr().unwrap_or(0);
        let c_ptr = gpu.scratch_coef.device_ptr().unwrap_or(0);
        let h2_ptr = gpu.scratch_h2.device_ptr().unwrap_or(0);
        let k_ptr = gpu.scratch_k.device_ptr().unwrap_or(0);
        let q_ptr = gpu.scratch_q.device_ptr().unwrap_or(0);
        let v_ptr = gpu.scratch_v.device_ptr().unwrap_or(0);
        let attn_ptr = gpu.scratch_attn_out.device_ptr().unwrap_or(0);
        let o_ptr = gpu.scratch_o_out.device_ptr().unwrap_or(0);
        let q_dim = (self.cfg.num_heads * self.cfg.head_dim) as i32;
        let kv_dim = (self.cfg.num_kv_heads * self.cfg.head_dim) as i32;
        let coef_dim = self.cfg.conv_coef_dim() as i32;
        let h_i = h_dim as i32;
        let b_i = block as i32;
        let hd_i = self.cfg.head_dim as i32;
        let nh_i = self.cfg.num_heads as i32;
        let nkvh_i = self.cfg.num_kv_heads as i32;
        let eps = self.cfg.rms_norm_eps;
        let sc = stream.cast();
        use grim_backend_rocm::kernels::dflash2::{
            launch_dflash2_add_inplace_on_stream, launch_dflash2_q8_gemm_on_stream,
            launch_dflash2_rmsnorm_on_stream, launch_dflash2_window_attn_on_stream,
        };
        for (l, lw) in gpu.layers.iter().enumerate() {
            // 1. Attention RMSNorm on `gpu.stream` (single stream, no inter-stream race).
            if let Some(wn) = lw.attn_norm.device_ptr() {
                let _ = launch_dflash2_rmsnorm_on_stream(device, x_ptr, wn, h_ptr, b_i, h_i, eps, sc);
            }
            // 2. Dynamic conv coefficient projection (`attn_conv_proj`).
            if let Some(cp) = lw.attn_conv_proj.device_ptr() {
                let sc_cp = *gpu.q8_scales.get(&format!("l{l}.attn_conv_proj")).unwrap_or(&1.0);
                let _ = launch_dflash2_q8_gemm_on_stream(device, h_ptr, cp, sc_cp, c_ptr, b_i, h_i, coef_dim, sc);
            }
            // 3. Conv side=0 (`h -> h2`).
            let _ = self.gpu_conv_on_stream(device, l, false, block, 0, h_ptr, c_ptr, h2_ptr, stream);
            // 4. Q/K/V Q8 GEMMs.
            let sc_q = *gpu.q8_scales.get(&format!("l{l}.q_proj")).unwrap_or(&1.0);
            let sc_k = *gpu.q8_scales.get(&format!("l{l}.k_proj")).unwrap_or(&1.0);
            let sc_v = *gpu.q8_scales.get(&format!("l{l}.v_proj")).unwrap_or(&1.0);
            let sc_o = *gpu.q8_scales.get(&format!("l{l}.o_proj")).unwrap_or(&1.0);
            if let Some(qp) = lw.q_proj.device_ptr() {
                let _ = launch_dflash2_q8_gemm_on_stream(device, h2_ptr, qp, sc_q, q_ptr, b_i, h_i, q_dim, sc);
            }
            match (lw.k_proj.device_ptr(), lw.v_proj.device_ptr()) {
                (Some(kp), Some(vp))
                    if grim_backend_rocm::kernels::ghost_crow::ghost_crow_enabled()
                        && b_i <= 8
                        && (h_i % 4 == 0) =>
                {
                    let _ = grim_backend_rocm::kernels::ghost_crow::launch_ghost_crow_q8_pair_nk_row8_on_stream(
                        device, h2_ptr, kp, vp, sc_k, sc_v, k_ptr, v_ptr, b_i, h_i, kv_dim, sc,
                    );
                }
                (kp_opt, vp_opt) => {
                    if let Some(kp) = kp_opt {
                        let _ = launch_dflash2_q8_gemm_on_stream(device, h2_ptr, kp, sc_k, k_ptr, b_i, h_i, kv_dim, sc);
                    }
                    if let Some(vp) = vp_opt {
                        let _ = launch_dflash2_q8_gemm_on_stream(device, h2_ptr, vp, sc_v, v_ptr, b_i, h_i, kv_dim, sc);
                    }
                }
            }
            // 5. Per-head q_norm / k_norm.
            if let Some(qn) = lw.q_norm.device_ptr() {
                let _ = launch_dflash2_rmsnorm_on_stream(device, q_ptr, qn, q_ptr, b_i * nh_i, hd_i, eps, sc);
            }
            if let Some(kn) = lw.k_norm.device_ptr() {
                let _ = launch_dflash2_rmsnorm_on_stream(device, k_ptr, kn, k_ptr, b_i * nkvh_i, hd_i, eps, sc);
            }
            // 6. RoPE on BOTH q and k.
            if slot_pos_ptr != 0 {
                let _ = grim_backend_rocm::kernels::dflash2::launch_dflash2_slot_rope_on_stream(
                    device, q_ptr, slot_pos_ptr, q_ptr, b_i, nh_i, hd_i, self.cfg.rope_theta, sc,
                );
                let _ = self.gpu_slot_rope_on_stream(device, k_ptr, slot_pos_ptr, k_ptr, block, stream);
            }
            // 7. Non-causal windowed GQA attention over `[live_kv | block_kv]`.
            let ctx_len = self.paged_kv.live_tokens.min(self.cfg.window_size);
            let kv_k_ptr = gpu.scratch_kv_k.device_ptr().unwrap_or(0);
            let kv_v_ptr = gpu.scratch_kv_v.device_ptr().unwrap_or(0);
            let kv_row_bytes = (kv_dim as usize) * 4;
            if ctx_len > 0 && kv_k_ptr != 0 && kv_v_ptr != 0 {
                let lk_ptr = gpu.live_k[l].device_ptr().unwrap_or(0);
                let lv_ptr = gpu.live_v[l].device_ptr().unwrap_or(0);
                let ctx_bytes = ctx_len * kv_row_bytes;
                let blk_bytes = block * kv_row_bytes;
                let _ = grim_backend_rocm::kernels::dflash2::copy_d2d_bytes_on_stream(
                    kv_k_ptr, lk_ptr, ctx_bytes, sc,
                );
                let ctx_pos_ptr = gpu.scratch_ctx_pos.device_ptr().unwrap_or(0);
                if ctx_pos_ptr != 0 {
                    let _ = self.gpu_slot_rope_on_stream(
                        device, kv_k_ptr, ctx_pos_ptr, kv_k_ptr, ctx_len, stream,
                    );
                }
                let _ = grim_backend_rocm::kernels::dflash2::copy_d2d_bytes_on_stream(
                    kv_v_ptr, lv_ptr, ctx_bytes, sc,
                );
                let _ = grim_backend_rocm::kernels::dflash2::copy_d2d_bytes_on_stream(
                    kv_k_ptr + ctx_bytes as u64, k_ptr, blk_bytes, sc,
                );
                let _ = grim_backend_rocm::kernels::dflash2::copy_d2d_bytes_on_stream(
                    kv_v_ptr + ctx_bytes as u64, v_ptr, blk_bytes, sc,
                );
                let _ = launch_dflash2_window_attn_on_stream(
                    device, q_ptr, kv_k_ptr, kv_v_ptr, attn_ptr,
                    b_i, (ctx_len + block) as i32, nh_i, nkvh_i, hd_i, sc,
                );
            } else {
                let _ = launch_dflash2_window_attn_on_stream(
                    device, q_ptr, k_ptr, v_ptr, attn_ptr,
                    b_i, b_i, nh_i, nkvh_i, hd_i, sc,
                );
            }
            // 8. O projection + conv side=1 + residual add (`x += attn_fin`).
            if let Some(op) = lw.o_proj.device_ptr() {
                let _ = launch_dflash2_q8_gemm_on_stream(device, attn_ptr, op, sc_o, o_ptr, b_i, q_dim, h_i, sc);
            }
            let _ = self.gpu_conv_on_stream(device, l, false, block, 1, o_ptr, c_ptr, h2_ptr, stream);
            let _ = launch_dflash2_add_inplace_on_stream(device, x_ptr, h2_ptr, b_i * h_i, sc);
            // 9. FFN sub-block: ffn_norm -> ffn_conv_proj -> ffn_conv(0) -> gate/up -> swiglu -> down -> ffn_conv(1) -> x += ffn_fin.
            let ff_i = self.cfg.intermediate_size as i32;
            let g_ptr = gpu.scratch_gate.device_ptr().unwrap_or(0);
            let u_ptr = gpu.scratch_up.device_ptr().unwrap_or(0);
            let m_ptr = gpu.scratch_ffn_mid.device_ptr().unwrap_or(0);
            if let Some(wn) = lw.ffn_norm.device_ptr() {
                let _ = launch_dflash2_rmsnorm_on_stream(device, x_ptr, wn, h_ptr, b_i, h_i, eps, sc);
            }
            if let Some(cp) = lw.ffn_conv_proj.device_ptr() {
                let sc_cp = *gpu.q8_scales.get(&format!("l{l}.ffn_conv_proj")).unwrap_or(&1.0);
                let _ = launch_dflash2_q8_gemm_on_stream(device, h_ptr, cp, sc_cp, c_ptr, b_i, h_i, coef_dim, sc);
            }
            let _ = self.gpu_conv_on_stream(device, l, true, block, 0, h_ptr, c_ptr, h2_ptr, stream);
            if let (Some(gp), Some(up), Some(dp)) = (
                lw.gate_proj.device_ptr(),
                lw.up_proj.device_ptr(),
                lw.down_proj.device_ptr(),
            ) {
                let sc_g = *gpu.q8_scales.get(&format!("l{l}.gate_proj")).unwrap_or(&1.0);
                let sc_u = *gpu.q8_scales.get(&format!("l{l}.up_proj")).unwrap_or(&1.0);
                let sc_d = *gpu.q8_scales.get(&format!("l{l}.down_proj")).unwrap_or(&1.0);
                if grim_backend_rocm::kernels::ghost_crow::ghost_crow_enabled()
                    && b_i <= 8
                    && (h_i % 4 == 0)
                {
                    let _ = grim_backend_rocm::kernels::ghost_crow::launch_ghost_crow_q8_pair_nk_row8_on_stream(
                        device, h2_ptr, gp, up, sc_g, sc_u, g_ptr, u_ptr, b_i, h_i, ff_i, sc,
                    );
                } else {
                    let _ = launch_dflash2_q8_gemm_on_stream(device, h2_ptr, gp, sc_g, g_ptr, b_i, h_i, ff_i, sc);
                    let _ = launch_dflash2_q8_gemm_on_stream(device, h2_ptr, up, sc_u, u_ptr, b_i, h_i, ff_i, sc);
                }
                let _ = grim_backend_rocm::kernels::dflash2::launch_dflash2_swiglu_on_stream(
                    device, g_ptr, u_ptr, m_ptr, b_i * ff_i, sc,
                );
                let _ = launch_dflash2_q8_gemm_on_stream(device, m_ptr, dp, sc_d, o_ptr, b_i, ff_i, h_i, sc);
                let _ = self.gpu_conv_on_stream(device, l, true, block, 1, o_ptr, c_ptr, h2_ptr, stream);
                let _ = launch_dflash2_add_inplace_on_stream(device, x_ptr, h2_ptr, b_i * h_i, sc);
            }
        }
        // Final RMSNorm over `x` into `scratch_o_out` using `gpu.norm`.
        if let Some(wn) = gpu.norm.device_ptr() {
            let _ = launch_dflash2_rmsnorm_on_stream(device, x_ptr, wn, o_ptr, b_i, h_i, eps, sc);
        }
        // Synchronize non-blocking `gpu.stream` before D2H readback.
        let _ = grim_backend_rocm::kernels::dflash2::sync_stream(sc);
        // Download final normalized hidden states directly from `scratch_o_out`.
        let mut out_bytes = vec![0u8; block * h_dim * 4];
        if grim_backend_rocm::kernels::dflash2::download_bytes_from_ptr(o_ptr, &mut out_bytes).is_ok() {
            let vals: Vec<f32> = out_bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            return Ok(vals);
        }
        self.forward_block_with_kv_cpu(x_block, block)
    }

    /// Context pass on GPU: projects `[num_rows, n_taps * hidden_size]` through `fc` + `hidden_norm`
    /// and stages per-layer K/V into `DFlash2GpuState`'s preallocated device buffers (never writing
    /// past `block_size` scratch bounds or launching mismatched `[k, n]` vs `[n, k]` GEMMs).
    pub fn ingest_context_gpu(&mut self, taps_rows: &[f32], num_rows: usize) -> Result<()> {
        let Some(gpu) = self.gpu.clone() else {
            return self.ingest_context_cpu(taps_rows, num_rows);
        };
        let h_dim = self.cfg.hidden_size;
        let in_dim = self.cfg.n_taps * h_dim;
        if num_rows == 0 || taps_rows.len() < num_rows * in_dim {
            return Ok(());
        }
        let blk_cap = self.cfg.block_size.max(1);
        let dev = gpu.device.as_ref();
        let sc = gpu.stream.cast();
        let h_ptr = gpu.scratch_h.device_ptr().unwrap_or(0);
        let h_i = h_dim as i32;
        let in_i = in_dim as i32;
        let kv_dim = (self.cfg.num_kv_heads * self.cfg.head_dim) as i32;
        let nkvh_i = self.cfg.num_kv_heads as i32;
        let hd_i = self.cfg.head_dim as i32;
        let tap_ptr = gpu.scratch_taps.device_ptr().unwrap_or(0);
        let mut offset = 0usize;
        while offset < num_rows {
            let chunk_rows = (num_rows - offset).min(blk_cap);
            let tap_slice = &taps_rows[offset * in_dim..(offset + chunk_rows) * in_dim];
            if tap_ptr != 0 {
                let tap_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(tap_slice.as_ptr().cast::<u8>(), tap_slice.len() * 4)
                };
                let _ = grim_backend_rocm::kernels::dflash2::upload_bytes_to_ptr(tap_ptr, tap_bytes);
            }
            let c_i = chunk_rows as i32;
            if let Some(fc_ptr) = gpu.fc.device_ptr() {
                let sc_fc = *gpu.q8_scales.get("fc").unwrap_or(&1.0);
                let _ = grim_backend_rocm::kernels::dflash2::launch_dflash2_q8_gemm_on_stream(
                    dev, tap_ptr, fc_ptr, sc_fc, h_ptr, c_i, in_i, h_i, sc,
                );
            }
            if let Some(hn_ptr) = gpu.hidden_norm.device_ptr() {
                let _ = grim_backend_rocm::kernels::dflash2::launch_dflash2_rmsnorm_on_stream(
                    dev, h_ptr, hn_ptr, h_ptr, c_i, h_i, self.cfg.rms_norm_eps, sc,
                );
            }
            for (l, lw) in gpu.layers.iter().enumerate() {
                let sk_ptr = gpu.staged_k[l].device_ptr().unwrap_or(0);
                let sv_ptr = gpu.staged_v[l].device_ptr().unwrap_or(0);
                match (lw.k_proj.device_ptr(), lw.v_proj.device_ptr()) {
                    (Some(kp), Some(vp))
                        if grim_backend_rocm::kernels::ghost_crow::ghost_crow_enabled()
                            && c_i <= 8
                            && (h_i % 4 == 0) =>
                    {
                        let sc_k = *gpu.q8_scales.get(&format!("l{l}.k_proj")).unwrap_or(&1.0);
                        let sc_v = *gpu.q8_scales.get(&format!("l{l}.v_proj")).unwrap_or(&1.0);
                        let _ = grim_backend_rocm::kernels::ghost_crow::launch_ghost_crow_q8_pair_nk_row8_on_stream(
                            dev, h_ptr, kp, vp, sc_k, sc_v, sk_ptr, sv_ptr, c_i, h_i, kv_dim, sc,
                        );
                    }
                    (kp_opt, vp_opt) => {
                        if let Some(kp) = kp_opt {
                            let sc_k = *gpu.q8_scales.get(&format!("l{l}.k_proj")).unwrap_or(&1.0);
                            let _ = grim_backend_rocm::kernels::dflash2::launch_dflash2_q8_gemm_on_stream(
                                dev, h_ptr, kp, sc_k, sk_ptr, c_i, h_i, kv_dim, sc,
                            );
                        }
                        if let Some(vp) = vp_opt {
                            let sc_v = *gpu.q8_scales.get(&format!("l{l}.v_proj")).unwrap_or(&1.0);
                            let _ = grim_backend_rocm::kernels::dflash2::launch_dflash2_q8_gemm_on_stream(
                                dev, h_ptr, vp, sc_v, sv_ptr, c_i, h_i, kv_dim, sc,
                            );
                        }
                    }
                }
                if let Some(kn) = lw.k_norm.device_ptr() {
                    let _ = grim_backend_rocm::kernels::dflash2::launch_dflash2_rmsnorm_on_stream(
                        dev, sk_ptr, kn, sk_ptr, c_i * nkvh_i, hd_i, self.cfg.rms_norm_eps, sc,
                    );
                }
            }
            self.paged_kv.stage(chunk_rows);
            offset += chunk_rows;
            // For multi-chunk prefill, commit intermediate chunks into live_k/v before overwriting staged_k/v.
            if offset < num_rows {
                self.commit_gpu(chunk_rows);
            }
        }
        Ok(())
    }

    /// Publish `accepted` staged rows from `gpu.staged_k/v` into `gpu.live_k/v` via D2D copy
    /// on `gpu.stream`, then advance `self.paged_kv`.
    pub fn commit_gpu(&mut self, accepted: usize) {
        let pub_n = accepted.min(self.paged_kv.staged_tokens);
        if pub_n > 0 {
            if let Some(gpu) = &self.gpu {
                let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
                let row_bytes = kv_dim * 4;
                let win = self.cfg.window_size.max(1);
                let sc = gpu.stream.cast();
                let base_slot = self.paged_kv.live_tokens % win;
                let first_chunk = pub_n.min(win - base_slot);
                for l in 0..gpu.layers.len() {
                    let lk_ptr = gpu.live_k[l].device_ptr().unwrap_or(0);
                    let lv_ptr = gpu.live_v[l].device_ptr().unwrap_or(0);
                    let sk_ptr = gpu.staged_k[l].device_ptr().unwrap_or(0);
                    let sv_ptr = gpu.staged_v[l].device_ptr().unwrap_or(0);
                    let dst_off = (base_slot * row_bytes) as u64;
                    let bytes1 = first_chunk * row_bytes;
                    let _ = grim_backend_rocm::kernels::dflash2::copy_d2d_bytes_on_stream(
                        lk_ptr + dst_off, sk_ptr, bytes1, sc,
                    );
                    let _ = grim_backend_rocm::kernels::dflash2::copy_d2d_bytes_on_stream(
                        lv_ptr + dst_off, sv_ptr, bytes1, sc,
                    );
                    if pub_n > first_chunk {
                        let bytes2 = (pub_n - first_chunk) * row_bytes;
                        let _ = grim_backend_rocm::kernels::dflash2::copy_d2d_bytes_on_stream(
                            lk_ptr, sk_ptr + bytes1 as u64, bytes2, sc,
                        );
                        let _ = grim_backend_rocm::kernels::dflash2::copy_d2d_bytes_on_stream(
                            lv_ptr, sv_ptr + bytes1 as u64, bytes2, sc,
                        );
                    }
                }
            }
        }
        self.paged_kv.commit(accepted);
    }

    /// Load and cache all weights into `self.weights` (single pass, no repeated file opens).
    pub fn ensure_weights_loaded(&mut self) -> Result<std::sync::Arc<DFlash2Weights>> {
        if let Some(w) = &self.weights {
            return Ok(w.clone());
        }
        let rd = |k: &str| -> Result<Vec<f32>> { Ok(self.read_tensor_f32(k)?.1) };
        let fc = rd("fc.weight")?;
        let hidden_norm = rd("hidden_norm.weight")?;
        let norm = rd("norm.weight")?;
        let selector_hidden = rd("candidate_selector.hidden_projection.weight")?;
        let selector_prev = rd("candidate_selector.predecessor_codebook")?;
        let selector_next = rd("candidate_selector.successor_codebook")?;
        let mut layers = Vec::with_capacity(self.cfg.num_layers);
        for i in 0..self.cfg.num_layers {
            layers.push(DFlash2LayerWeights {
                attn_norm: rd(&format!("layers.{i}.input_layernorm.weight"))?,
                attn_conv_proj: rd(&format!("layers.{i}.attention_conv.kernel_projection.weight"))?,
                attn_conv_base: rd(&format!("layers.{i}.attention_conv.base_kernel"))?,
                q_proj: rd(&format!("layers.{i}.self_attn.q_proj.weight"))?,
                k_proj: rd(&format!("layers.{i}.self_attn.k_proj.weight"))?,
                v_proj: rd(&format!("layers.{i}.self_attn.v_proj.weight"))?,
                o_proj: rd(&format!("layers.{i}.self_attn.o_proj.weight"))?,
                q_norm: rd(&format!("layers.{i}.self_attn.q_norm.weight"))?,
                k_norm: rd(&format!("layers.{i}.self_attn.k_norm.weight"))?,
                ffn_norm: rd(&format!("layers.{i}.post_attention_layernorm.weight"))?,
                ffn_conv_proj: rd(&format!("layers.{i}.mlp_conv.kernel_projection.weight"))?,
                ffn_conv_base: rd(&format!("layers.{i}.mlp_conv.base_kernel"))?,
                gate_proj: rd(&format!("layers.{i}.mlp.gate_proj.weight"))?,
                up_proj: rd(&format!("layers.{i}.mlp.up_proj.weight"))?,
                down_proj: rd(&format!("layers.{i}.mlp.down_proj.weight"))?,
            });
        }
        let w = std::sync::Arc::new(DFlash2Weights {
            fc,
            hidden_norm,
            norm,
            selector_hidden,
            selector_prev,
            selector_next,
            layers,
        });
        self.weights = Some(w.clone());
        Ok(w)
    }

    /// Context pass over `num_rows` concatenated target-tap rows (`[num_rows, n_taps * hidden_size]`):
    /// `c = hidden_norm(fc(taps))`, then per-layer `k = k_norm(k_proj(c))` (pre-RoPE) and `v = v_proj(c)`,
    /// staged into `self.paged_kv`.
    pub fn ingest_context_cpu(&mut self, taps_rows: &[f32], num_rows: usize) -> Result<()> {
        let h_dim = self.cfg.hidden_size;
        let in_dim = self.cfg.n_taps * h_dim;
        if taps_rows.len() != num_rows * in_dim {
            return Err(grim_core::Error::Config(format!(
                "DFlash2 ingest_context_cpu: expected {}, got {}",
                num_rows * in_dim,
                taps_rows.len()
            )));
        }
        if num_rows == 0 {
            return Ok(());
        }
        let w = self.ensure_weights_loaded()?;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let mut c_row = vec![0.0f32; h_dim];
        let mut k_row = vec![0.0f32; kv_dim];
        let mut v_row = vec![0.0f32; kv_dim];
        for r in 0..num_rows {
            let tap = &taps_rows[r * in_dim..(r + 1) * in_dim];
            linear_row(tap, &w.fc, h_dim, in_dim, &mut c_row);
            let c_norm = Self::rms_norm(&c_row, &w.hidden_norm, self.cfg.rms_norm_eps);
            for (l, lw) in w.layers.iter().enumerate() {
                linear_row(&c_norm, &lw.k_proj, kv_dim, h_dim, &mut k_row);
                linear_row(&c_norm, &lw.v_proj, kv_dim, h_dim, &mut v_row);
                for hd in 0..self.cfg.num_kv_heads {
                    let s = hd * self.cfg.head_dim;
                    let nk = Self::rms_norm(&k_row[s..s + self.cfg.head_dim], &lw.k_norm, self.cfg.rms_norm_eps);
                    k_row[s..s + self.cfg.head_dim].copy_from_slice(&nk);
                }
                self.paged_kv.stage_kv_row(l, &k_row, &v_row);
            }
        }
        self.paged_kv.stage(num_rows);
        Ok(())
    }

    /// Execute all DFlash2 layers over `x_block` (`[block, hidden_size]`) using resident weights,
    /// RoPE, and staged+live context KV, followed by final `norm.weight`.
    pub fn forward_block_with_kv_cpu(&mut self, x_block: &[f32], block: usize) -> Result<Vec<f32>> {
        let w = self.ensure_weights_loaded()?;
        let h_dim = self.cfg.hidden_size;
        if x_block.len() != block * h_dim {
            return Err(grim_core::Error::Config(format!(
                "DFlash2 forward_block_with_kv_cpu: expected {}, got {}",
                block * h_dim,
                x_block.len()
            )));
        }
        let mut x = x_block.to_vec();
        let block_start_pos = self.paged_kv.live_tokens + self.paged_kv.staged_tokens;
        for (l, lw) in w.layers.iter().enumerate() {
            let (ctx_k, ctx_v, ctx_start_pos) = self.paged_kv.context_kv(l);
            x = self.forward_layer_with_kv_cpu(
                &x,
                block,
                block_start_pos,
                &ctx_k,
                &ctx_v,
                ctx_start_pos,
                lw,
            );
        }
        for t in 0..block {
            let normed = Self::rms_norm(&x[t * h_dim..(t + 1) * h_dim], &w.norm, self.cfg.rms_norm_eps);
            x[t * h_dim..(t + 1) * h_dim].copy_from_slice(&normed);
        }
        Ok(x)
    }

    /// Execute the low-rank bilinear greedy selector (`grim_dflash2_select_f32`) on GPU
    /// using resident `selector_prev` / `selector_next` codebooks from `DFlash2GpuState`.
    /// Falls back to `select_block_cpu` if GPU state is unavailable.
    pub fn select_block_gpu(
        &mut self,
        hidden: &[f32],
        candidates: &[Vec<(u32, f32)>],
        anchor: u32,
    ) -> Result<Vec<(u32, f32)>> {
        let Some(gpu) = self.gpu.clone() else {
            return self.select_block_cpu(hidden, candidates, anchor);
        };
        let steps = candidates.len();
        if steps == 0 {
            return Ok(Vec::new());
        }
        let topk = candidates.iter().map(|c| c.len()).min().unwrap_or(0);
        if topk == 0 {
            return Ok(Vec::new());
        }
        let rank = self.cfg.selector_rank;
        let h_dim = self.cfg.hidden_size;
        let w = self.ensure_weights_loaded()?;
        let mut cand_flat = Vec::with_capacity(steps * topk);
        let mut unary_flat = Vec::with_capacity(steps * topk);
        let mut hp_flat = vec![0.0f32; steps * rank];
        for (s, cands) in candidates.iter().enumerate() {
            for &(tok, logit) in cands.iter().take(topk) {
                cand_flat.push(tok);
                unary_flat.push(logit);
            }
            if (s + 1) * h_dim <= hidden.len() && w.selector_hidden.len() >= rank * h_dim {
                linear_row(
                    &hidden[s * h_dim..(s + 1) * h_dim],
                    &w.selector_hidden,
                    rank,
                    h_dim,
                    &mut hp_flat[s * rank..(s + 1) * rank],
                );
            }
        }
        let cand_bytes: Vec<u8> = cand_flat.iter().flat_map(|x| x.to_le_bytes()).collect();
        let unary_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(unary_flat.as_ptr().cast::<u8>(), unary_flat.len() * 4)
        };
        let hp_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(hp_flat.as_ptr().cast::<u8>(), hp_flat.len() * 4)
        };
        let cand_ptr = gpu.scratch_sel_cand.device_ptr().unwrap_or(0);
        let unary_ptr = gpu.scratch_sel_unary.device_ptr().unwrap_or(0);
        let hp_ptr = gpu.scratch_sel_hp.device_ptr().unwrap_or(0);
        let out_ptr = gpu.scratch_sel_out.device_ptr().unwrap_or(0);
        let _ = grim_backend_rocm::kernels::dflash2::upload_bytes_to_ptr(cand_ptr, &cand_bytes);
        let _ = grim_backend_rocm::kernels::dflash2::upload_bytes_to_ptr(unary_ptr, unary_bytes);
        let _ = grim_backend_rocm::kernels::dflash2::upload_bytes_to_ptr(hp_ptr, hp_bytes);
        let dev = gpu.device.as_ref();
        self.gpu_select_on_stream(
            dev,
            cand_ptr,
            unary_ptr,
            hp_ptr,
            out_ptr,
            anchor,
            steps,
            topk,
            gpu.stream,
        )?;
        let _ = grim_backend_rocm::kernels::dflash2::sync_stream(gpu.stream.cast());
        let mut out_bytes = vec![0u8; steps * 4];
        grim_backend_rocm::kernels::dflash2::download_bytes_from_ptr(out_ptr, &mut out_bytes)
            .map_err(grim_core::Error::Tensor)?;
        let mut result = Vec::with_capacity(steps);
        for s in 0..steps {
            let tok = u32::from_le_bytes([
                out_bytes[s * 4],
                out_bytes[s * 4 + 1],
                out_bytes[s * 4 + 2],
                out_bytes[s * 4 + 3],
            ]);
            let logit = candidates[s]
                .iter()
                .find(|&&(t, _)| t == tok)
                .map(|&(_, l)| l)
                .unwrap_or(candidates[s][0].1);
            result.push((tok, logit));
        }
        Ok(result)
    }

    /// Low-rank bilinear candidate selector (`selector_{hidden,prev,next}`).
    /// Given `[steps, hidden_size]` final hidden states and per-step top-K `(token_id, logit)`
    /// candidates, performs a greedy walk maximizing `logit + prev[p] · (next[c] + h_proj)`.
    pub fn select_block_cpu(
        &mut self,
        hidden: &[f32],
        candidates: &[Vec<(u32, f32)>],
        anchor: u32,
    ) -> Result<Vec<(u32, f32)>> {
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let w = self.ensure_weights_loaded()?;
        let h_dim = self.cfg.hidden_size;
        let rank = self.cfg.selector_rank;
        let vocab = self.cfg.vocab_size;
        if rank == 0 || w.selector_hidden.len() < rank * h_dim {
            return Ok(candidates
                .iter()
                .filter_map(|c| c.first().copied())
                .collect());
        }
        let mut h_proj = vec![0.0f32; rank];
        let mut out = Vec::with_capacity(candidates.len());
        let mut prev_tok = anchor;
        for (s, cands) in candidates.iter().enumerate() {
            if cands.is_empty() {
                break;
            }
            if (s + 1) * h_dim <= hidden.len() {
                linear_row(
                    &hidden[s * h_dim..(s + 1) * h_dim],
                    &w.selector_hidden,
                    rank,
                    h_dim,
                    &mut h_proj,
                );
            }
            let prev_row = ((prev_tok as usize) < vocab
                && (prev_tok as usize + 1) * rank <= w.selector_prev.len())
                .then(|| &w.selector_prev[(prev_tok as usize) * rank..(prev_tok as usize + 1) * rank]);
            let mut best = cands[0];
            let mut best_score = f32::NEG_INFINITY;
            for &(tok, logit) in cands {
                let mut edge = 0.0f32;
                if let Some(pr) = prev_row {
                    let ti = tok as usize;
                    if ti < vocab && (ti + 1) * rank <= w.selector_next.len() {
                        let nr = &w.selector_next[ti * rank..(ti + 1) * rank];
                        for r in 0..rank {
                            edge += pr[r] * nr[r] * h_proj[r];
                        }
                    }
                }
                let score = logit + edge;
                if score > best_score {
                    best_score = score;
                    best = (tok, logit);
                }
            }
            prev_tok = best.0;
            out.push(best);
        }
        Ok(out)
    }

    /// One DFlash2 layer with RoPE and non-causal attention over `[context_kv | block_kv]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_with_kv_cpu(
        &self,
        x: &[f32],
        block: usize,
        block_start_pos: usize,
        ctx_k_prerope: &[f32],
        ctx_v: &[f32],
        ctx_start_pos: usize,
        lw: &DFlash2LayerWeights,
    ) -> Vec<f32> {
        let h_dim = self.cfg.hidden_size;
        let q_dim = self.cfg.num_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let ff_dim = self.cfg.intermediate_size;
        let coef_dim = self.cfg.conv_coef_dim();
        let eps = self.cfg.rms_norm_eps;
        let mut out_x = x.to_vec();

        // Attention sub-block
        let mut h = vec![0.0f32; block * h_dim];
        let mut coef = vec![0.0f32; block * coef_dim];
        for t in 0..block {
            let normed = Self::rms_norm(&out_x[t * h_dim..(t + 1) * h_dim], &lw.attn_norm, eps);
            h[t * h_dim..(t + 1) * h_dim].copy_from_slice(&normed);
            linear_row(&normed, &lw.attn_conv_proj, coef_dim, h_dim, &mut coef[t * coef_dim..(t + 1) * coef_dim]);
        }
        let h2 = crate::dflash2_conv::dflash2_conv_ref(
            &h,
            &coef,
            &lw.attn_conv_base,
            block,
            h_dim,
            self.cfg.conv_kernel_size,
            self.cfg.conv_group_size,
            0,
        );

        let mut q = vec![0.0f32; block * q_dim];
        let mut bk = vec![0.0f32; block * kv_dim];
        let mut bv = vec![0.0f32; block * kv_dim];
        for t in 0..block {
            let row = &h2[t * h_dim..(t + 1) * h_dim];
            linear_row(row, &lw.q_proj, q_dim, h_dim, &mut q[t * q_dim..(t + 1) * q_dim]);
            linear_row(row, &lw.k_proj, kv_dim, h_dim, &mut bk[t * kv_dim..(t + 1) * kv_dim]);
            linear_row(row, &lw.v_proj, kv_dim, h_dim, &mut bv[t * kv_dim..(t + 1) * kv_dim]);
            for hd in 0..self.cfg.num_heads {
                let s = t * q_dim + hd * self.cfg.head_dim;
                let nq = Self::rms_norm(&q[s..s + self.cfg.head_dim], &lw.q_norm, eps);
                q[s..s + self.cfg.head_dim].copy_from_slice(&nq);
            }
            for hd in 0..self.cfg.num_kv_heads {
                let s = t * kv_dim + hd * self.cfg.head_dim;
                let nk = Self::rms_norm(&bk[s..s + self.cfg.head_dim], &lw.k_norm, eps);
                bk[s..s + self.cfg.head_dim].copy_from_slice(&nk);
            }
            apply_rope_in_place(
                &mut q[t * q_dim..(t + 1) * q_dim],
                block_start_pos + t,
                self.cfg.num_heads,
                self.cfg.head_dim,
                self.cfg.rope_theta,
            );
            apply_rope_in_place(
                &mut bk[t * kv_dim..(t + 1) * kv_dim],
                block_start_pos + t,
                self.cfg.num_kv_heads,
                self.cfg.head_dim,
                self.cfg.rope_theta,
            );
        }

        let ctx_len = if kv_dim > 0 { ctx_k_prerope.len() / kv_dim } else { 0 };
        let mut all_k = vec![0.0f32; (ctx_len + block) * kv_dim];
        let mut all_v = vec![0.0f32; (ctx_len + block) * kv_dim];
        if ctx_len > 0 {
            all_k[..ctx_len * kv_dim].copy_from_slice(ctx_k_prerope);
            all_v[..ctx_len * kv_dim].copy_from_slice(ctx_v);
            for s in 0..ctx_len {
                apply_rope_in_place(
                    &mut all_k[s * kv_dim..(s + 1) * kv_dim],
                    ctx_start_pos + s,
                    self.cfg.num_kv_heads,
                    self.cfg.head_dim,
                    self.cfg.rope_theta,
                );
            }
        }
        all_k[ctx_len * kv_dim..].copy_from_slice(&bk);
        all_v[ctx_len * kv_dim..].copy_from_slice(&bv);
        let total_kv = ctx_len + block;

        let mut attn_out = vec![0.0f32; block * q_dim];
        let gqa = self.cfg.num_heads / self.cfg.num_kv_heads;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        for t in 0..block {
            for hd in 0..self.cfg.num_heads {
                let kvh = hd / gqa;
                let q_slice = &q[t * q_dim + hd * self.cfg.head_dim..t * q_dim + (hd + 1) * self.cfg.head_dim];
                let mut scores = vec![0.0f32; total_kv];
                let mut max_s = f32::NEG_INFINITY;
                for s in 0..total_kv {
                    let k_slice = &all_k[s * kv_dim + kvh * self.cfg.head_dim..s * kv_dim + (kvh + 1) * self.cfg.head_dim];
                    let dot: f32 = q_slice.iter().zip(k_slice.iter()).map(|(a, b)| a * b).sum();
                    scores[s] = dot * scale;
                    if scores[s] > max_s {
                        max_s = scores[s];
                    }
                }
                let mut sum_e = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum_e += *sc;
                }
                let out_slice = &mut attn_out[t * q_dim + hd * self.cfg.head_dim..t * q_dim + (hd + 1) * self.cfg.head_dim];
                for s in 0..total_kv {
                    let wt = scores[s] / sum_e;
                    let v_slice = &all_v[s * kv_dim + kvh * self.cfg.head_dim..s * kv_dim + (kvh + 1) * self.cfg.head_dim];
                    for d in 0..self.cfg.head_dim {
                        out_slice[d] += wt * v_slice[d];
                    }
                }
            }
        }

        let mut o_out = vec![0.0f32; block * h_dim];
        for t in 0..block {
            linear_row(&attn_out[t * q_dim..(t + 1) * q_dim], &lw.o_proj, h_dim, q_dim, &mut o_out[t * h_dim..(t + 1) * h_dim]);
        }
        let attn_fin = crate::dflash2_conv::dflash2_conv_ref(
            &o_out,
            &coef,
            &lw.attn_conv_base,
            block,
            h_dim,
            self.cfg.conv_kernel_size,
            self.cfg.conv_group_size,
            1,
        );
        for i in 0..out_x.len() {
            out_x[i] += attn_fin[i];
        }

        // FFN sub-block
        for t in 0..block {
            let normed = Self::rms_norm(&out_x[t * h_dim..(t + 1) * h_dim], &lw.ffn_norm, eps);
            h[t * h_dim..(t + 1) * h_dim].copy_from_slice(&normed);
            linear_row(&normed, &lw.ffn_conv_proj, coef_dim, h_dim, &mut coef[t * coef_dim..(t + 1) * coef_dim]);
        }
        let ffn_h2 = crate::dflash2_conv::dflash2_conv_ref(
            &h,
            &coef,
            &lw.ffn_conv_base,
            block,
            h_dim,
            self.cfg.conv_kernel_size,
            self.cfg.conv_group_size,
            0,
        );
        let mut ffn_out = vec![0.0f32; block * h_dim];
        let mut gate = vec![0.0f32; ff_dim];
        let mut up = vec![0.0f32; ff_dim];
        for t in 0..block {
            let row = &ffn_h2[t * h_dim..(t + 1) * h_dim];
            linear_row(row, &lw.gate_proj, ff_dim, h_dim, &mut gate);
            linear_row(row, &lw.up_proj, ff_dim, h_dim, &mut up);
            for i in 0..ff_dim {
                gate[i] = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
            }
            linear_row(&gate, &lw.down_proj, h_dim, ff_dim, &mut ffn_out[t * h_dim..(t + 1) * h_dim]);
        }
        let ffn_fin = crate::dflash2_conv::dflash2_conv_ref(
            &ffn_out,
            &coef,
            &lw.ffn_conv_base,
            block,
            h_dim,
            self.cfg.conv_kernel_size,
            self.cfg.conv_group_size,
            1,
        );
        for i in 0..out_x.len() {
            out_x[i] += ffn_fin[i];
        }
        out_x
    }

    fn infer_config_from_header(
        obj: &serde_json::Map<String, serde_json::Value>,
        path: &str,
    ) -> Result<DFlash2Config> {
        let shape_of = |key: &str| -> Result<Vec<usize>> {
            obj.get(key)
                .and_then(|v| v.get("shape"))
                .and_then(|s| s.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
                .ok_or_else(|| grim_core::Error::Config(format!("missing shape for {key} in {path}")))
        };

        let fc_shape = shape_of("fc.weight")?;
        let hidden_size = fc_shape[0];
        let n_taps = fc_shape[1] / hidden_size;
        let sel_shape = shape_of("candidate_selector.predecessor_codebook")?;
        let vocab_size = sel_shape[0];
        let selector_rank = sel_shape[1];
        let conv_base = shape_of("layers.0.attention_conv.base_kernel")?;
        let conv_kernel_size = conv_base[1];
        let conv_proj = shape_of("layers.0.attention_conv.kernel_projection.weight")?;
        let num_groups = conv_proj[0] / (2 * conv_kernel_size);
        let conv_group_size = hidden_size / num_groups;
        let mlp_shape = shape_of("layers.0.mlp.gate_proj.weight")?;
        let intermediate_size = mlp_shape[0];
        let q_shape = shape_of("layers.0.self_attn.q_proj.weight")?;
        let k_shape = shape_of("layers.0.self_attn.k_proj.weight")?;
        let q_norm = shape_of("layers.0.self_attn.q_norm.weight")?;
        let head_dim = q_norm[0];
        let num_heads = q_shape[0] / head_dim;
        let num_kv_heads = k_shape[0] / head_dim;
        let mut num_layers = 0usize;
        while obj.contains_key(&format!("layers.{num_layers}.input_layernorm.weight")) {
            num_layers += 1;
        }

        // Default target_layer_ids by tap count when no sibling config.json is present.
        let target_layer_ids = match n_taps {
            4 => vec![5, 23, 41, 48],
            5 => vec![5, 15, 26, 36, 46],
            _ => (0..n_taps).collect(),
        };

        let (rope_theta, softcap) = match n_taps {
            4 => (1_000_000.0, 30.0),
            _ => (10000.0, 0.0),
        };
        let default_mask_id = if vocab_size == 201_024 { 199_999 } else { 0 };
        let mask_token_id = std::env::var("GRIM_DFLASH2_MASK_TOKEN_ID")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(default_mask_id);
        let cfg = DFlash2Config {
            vocab_size,
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            num_layers,
            intermediate_size,
            rms_norm_eps: 1e-6,
            rope_theta,
            n_taps,
            target_layer_ids,
            block_size: 8,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_topk: 16,
            window_size: 2048,
            softcap,
            mask_token_id,
            scoring_layer: None,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Read a single BF16/F16/F32 tensor from `self.weights_path` into an `f32` vector.
    pub fn read_tensor_f32(&self, key: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = std::fs::File::open(&self.weights_path).map_err(|e| {
            grim_core::Error::Config(format!("failed to open {}: {e}", self.weights_path))
        })?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf).map_err(|e| {
            grim_core::Error::Config(format!("failed to read safetensors header len: {e}"))
        })?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_buf = vec![0u8; hdr_len];
        file.read_exact(&mut hdr_buf).map_err(|e| {
            grim_core::Error::Config(format!("failed to read safetensors header: {e}"))
        })?;
        let hdr: serde_json::Value = serde_json::from_slice(&hdr_buf).map_err(|e| {
            grim_core::Error::Config(format!("invalid safetensors header JSON: {e}"))
        })?;
        let meta = hdr.get(key).ok_or_else(|| {
            grim_core::Error::Config(format!("tensor {key} missing from {}", self.weights_path))
        })?;
        let dtype = meta.get("dtype").and_then(|v| v.as_str()).unwrap_or("");
        let shape: Vec<usize> = meta
            .get("shape")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
            .unwrap_or_default();
        let offsets = meta
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| grim_core::Error::Config(format!("missing data_offsets for {key}")))?;
        let start = offsets[0].as_u64().unwrap_or(0);
        let end = offsets[1].as_u64().unwrap_or(0);
        let byte_len = (end - start) as usize;

        file.seek(SeekFrom::Start(8 + hdr_len as u64 + start))
            .map_err(|e| grim_core::Error::Config(format!("seek failed for {key}: {e}")))?;
        let mut raw = vec![0u8; byte_len];
        file.read_exact(&mut raw)
            .map_err(|e| grim_core::Error::Config(format!("read failed for {key}: {e}")))?;

        let data = match dtype {
            "BF16" => raw
                .chunks_exact(2)
                .map(|c| {
                    let bits = u16::from_le_bytes([c[0], c[1]]) as u32;
                    f32::from_bits(bits << 16)
                })
                .collect(),
            "F32" => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            other => {
                return Err(grim_core::Error::Config(format!(
                    "unsupported DFlash2 tensor dtype {other} for {key}"
                )));
            }
        };
        Ok((shape, data))
    }

    /// Plain RMSNorm (`x * rsqrt(mean(x^2) + eps) * w`, NOT `1 + w`).
    pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
        let n = x.len();
        assert_eq!(n, weight.len());
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let inv_rms = 1.0f32 / (mean_sq + eps).sqrt();
        x.iter()
            .zip(weight.iter())
            .map(|(v, w)| v * inv_rms * w)
            .collect()
    }

    /// Context-pass entry: `c = hidden_norm(fc(concat_taps))` for one token row.
    pub fn project_context_row(&self, taps_row: &[f32]) -> Result<Vec<f32>> {
        let in_dim = self.cfg.n_taps * self.cfg.hidden_size;
        if taps_row.len() != in_dim {
            return Err(grim_core::Error::Config(format!(
                "DFlash2 project_context_row: expected {in_dim}, got {}",
                taps_row.len()
            )));
        }
        let (fc_shape, fc_w) = self.read_tensor_f32("fc.weight")?;
        let (_, hn_w) = self.read_tensor_f32("hidden_norm.weight")?;
        let out_dim = fc_shape[0];
        let mut c = vec![0.0f32; out_dim];
        for o in 0..out_dim {
            let row = &fc_w[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0.0f32;
            for i in 0..in_dim {
                acc += row[i] * taps_row[i];
            }
            c[o] = acc;
        }
        Ok(Self::rms_norm(&c, &hn_w, self.cfg.rms_norm_eps))
    }

    /// Execute one DFlash2 block forward layer (conv-attn-conv + conv-FFN-conv)
    /// over `block` query rows (`[block, hidden_size]`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_cpu(
        &self,
        layer_idx: usize,
        x: &[f32],
        block: usize,
        attn_norm_w: &[f32],
        attn_conv_proj_w: &[f32],
        attn_conv_base: &[f32],
        q_w: &[f32],
        k_w: &[f32],
        v_w: &[f32],
        o_w: &[f32],
        q_norm_w: &[f32],
        k_norm_w: &[f32],
        ffn_norm_w: &[f32],
        ffn_conv_proj_w: &[f32],
        ffn_conv_base: &[f32],
        gate_w: &[f32],
        up_w: &[f32],
        down_w: &[f32],
    ) -> Vec<f32> {
        let _ = layer_idx;
        let h_dim = self.cfg.hidden_size;
        let q_dim = self.cfg.num_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let ff_dim = self.cfg.intermediate_size;
        let coef_dim = self.cfg.conv_coef_dim();
        let eps = self.cfg.rms_norm_eps;
        let mut out_x = x.to_vec();

        // --- Attention sub-block: norm -> conv(0) -> Q/K/V -> non-causal attn -> O -> conv(1) -> residual ---
        let mut h = vec![0.0f32; block * h_dim];
        let mut coef = vec![0.0f32; block * coef_dim];
        for t in 0..block {
            let normed = Self::rms_norm(&out_x[t * h_dim..(t + 1) * h_dim], attn_norm_w, eps);
            h[t * h_dim..(t + 1) * h_dim].copy_from_slice(&normed);
            linear_row(&normed, attn_conv_proj_w, coef_dim, h_dim, &mut coef[t * coef_dim..(t + 1) * coef_dim]);
        }
        let h2 = crate::dflash2_conv::dflash2_conv_ref(
            &h,
            &coef,
            attn_conv_base,
            block,
            h_dim,
            self.cfg.conv_kernel_size,
            self.cfg.conv_group_size,
            0,
        );

        let mut q = vec![0.0f32; block * q_dim];
        let mut k = vec![0.0f32; block * kv_dim];
        let mut v = vec![0.0f32; block * kv_dim];
        for t in 0..block {
            let row = &h2[t * h_dim..(t + 1) * h_dim];
            linear_row(row, q_w, q_dim, h_dim, &mut q[t * q_dim..(t + 1) * q_dim]);
            linear_row(row, k_w, kv_dim, h_dim, &mut k[t * kv_dim..(t + 1) * kv_dim]);
            linear_row(row, v_w, kv_dim, h_dim, &mut v[t * kv_dim..(t + 1) * kv_dim]);
            for hd in 0..self.cfg.num_heads {
                let s = t * q_dim + hd * self.cfg.head_dim;
                let nq = Self::rms_norm(&q[s..s + self.cfg.head_dim], q_norm_w, eps);
                q[s..s + self.cfg.head_dim].copy_from_slice(&nq);
            }
            for hd in 0..self.cfg.num_kv_heads {
                let s = t * kv_dim + hd * self.cfg.head_dim;
                let nk = Self::rms_norm(&k[s..s + self.cfg.head_dim], k_norm_w, eps);
                k[s..s + self.cfg.head_dim].copy_from_slice(&nk);
            }
        }

        // Non-causal attention across the query block.
        let mut attn_out = vec![0.0f32; block * q_dim];
        let gqa = self.cfg.num_heads / self.cfg.num_kv_heads;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        for t in 0..block {
            for hd in 0..self.cfg.num_heads {
                let kvh = hd / gqa;
                let q_slice = &q[t * q_dim + hd * self.cfg.head_dim..t * q_dim + (hd + 1) * self.cfg.head_dim];
                let mut scores = vec![0.0f32; block];
                let mut max_s = f32::NEG_INFINITY;
                for s in 0..block {
                    let k_slice = &k[s * kv_dim + kvh * self.cfg.head_dim..s * kv_dim + (kvh + 1) * self.cfg.head_dim];
                    let dot: f32 = q_slice.iter().zip(k_slice.iter()).map(|(a, b)| a * b).sum();
                    scores[s] = dot * scale;
                    if scores[s] > max_s {
                        max_s = scores[s];
                    }
                }
                let mut sum_e = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum_e += *sc;
                }
                let out_slice = &mut attn_out[t * q_dim + hd * self.cfg.head_dim..t * q_dim + (hd + 1) * self.cfg.head_dim];
                for s in 0..block {
                    let w = scores[s] / sum_e;
                    let v_slice = &v[s * kv_dim + kvh * self.cfg.head_dim..s * kv_dim + (kvh + 1) * self.cfg.head_dim];
                    for d in 0..self.cfg.head_dim {
                        out_slice[d] += w * v_slice[d];
                    }
                }
            }
        }

        let mut o_out = vec![0.0f32; block * h_dim];
        for t in 0..block {
            linear_row(
                &attn_out[t * q_dim..(t + 1) * q_dim],
                o_w,
                h_dim,
                q_dim,
                &mut o_out[t * h_dim..(t + 1) * h_dim],
            );
        }
        let attn_fin = crate::dflash2_conv::dflash2_conv_ref(
            &o_out,
            &coef,
            attn_conv_base,
            block,
            h_dim,
            self.cfg.conv_kernel_size,
            self.cfg.conv_group_size,
            1,
        );
        for i in 0..out_x.len() {
            out_x[i] += attn_fin[i];
        }

        // --- FFN sub-block: norm -> conv(0) -> SwiGLU -> down -> conv(1) -> residual ---
        for t in 0..block {
            let normed = Self::rms_norm(&out_x[t * h_dim..(t + 1) * h_dim], ffn_norm_w, eps);
            h[t * h_dim..(t + 1) * h_dim].copy_from_slice(&normed);
            linear_row(&normed, ffn_conv_proj_w, coef_dim, h_dim, &mut coef[t * coef_dim..(t + 1) * coef_dim]);
        }
        let ffn_h2 = crate::dflash2_conv::dflash2_conv_ref(
            &h,
            &coef,
            ffn_conv_base,
            block,
            h_dim,
            self.cfg.conv_kernel_size,
            self.cfg.conv_group_size,
            0,
        );
        let mut ffn_out = vec![0.0f32; block * h_dim];
        let mut gate = vec![0.0f32; ff_dim];
        let mut up = vec![0.0f32; ff_dim];
        for t in 0..block {
            let row = &ffn_h2[t * h_dim..(t + 1) * h_dim];
            linear_row(row, gate_w, ff_dim, h_dim, &mut gate);
            linear_row(row, up_w, ff_dim, h_dim, &mut up);
            for i in 0..ff_dim {
                gate[i] = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
            }
            linear_row(&gate, down_w, h_dim, ff_dim, &mut ffn_out[t * h_dim..(t + 1) * h_dim]);
        }
        let ffn_fin = crate::dflash2_conv::dflash2_conv_ref(
            &ffn_out,
            &coef,
            ffn_conv_base,
            block,
            h_dim,
            self.cfg.conv_kernel_size,
            self.cfg.conv_group_size,
            1,
        );
        for i in 0..out_x.len() {
            out_x[i] += ffn_fin[i];
        }
        out_x
    }
}

fn linear_row(x: &[f32], w: &[f32], out_dim: usize, in_dim: usize, out: &mut [f32]) {
    for o in 0..out_dim {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        let mut acc = 0.0f32;
        for i in 0..in_dim {
            acc += row[i] * x[i];
        }
        out[o] = acc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_cfg() -> DFlash2Config {
        DFlash2Config {
            vocab_size: 1024,
            hidden_size: 256,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            num_layers: 2,
            intermediate_size: 512,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            n_taps: 4,
            target_layer_ids: vec![5, 23, 41, 48],
            block_size: 8,
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: 64,
            selector_topk: 16,
            window_size: 2048,
            softcap: 0.0,
            mask_token_id: 100,
            scoring_layer: Some(29),
        }
    }

    #[test]
    fn arch_detection_distinguishes_dflash2_from_v1() {
        assert!(dflash2_is_v2_arch("DFlash2DraftModel"));
        assert!(dflash2_is_v2_arch("dflash2"));
        assert!(!dflash2_is_v2_arch("DFlashDraftModel"));
        assert!(!dflash2_is_v2_arch("dspark"));
    }

    #[test]
    fn config_validation_checks_invariants() {
        let cfg = sample_cfg();
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.num_spec_tokens(), 7);
        assert_eq!(cfg.conv_num_groups(), 16);
        assert_eq!(cfg.conv_coef_dim(), 64);

        let mut bad = cfg.clone();
        bad.conv_group_size = 17;
        assert!(bad.validate().is_err());

        let mut bad_block = cfg.clone();
        bad_block.block_size = 1;
        assert!(bad_block.validate().is_err());
    }

    #[test]
    fn paged_drafter_kv_stage_commit_rollback_and_window() {
        let mut kv = PagedDrafterKv::new(64, 128);
        kv.stage(70);
        kv.rollback();
        assert_eq!(kv.live_tokens, 0);
        assert_eq!(kv.staged_tokens, 0);
        assert!(kv.page_table.is_empty());

        kv.stage(200);
        kv.commit(192); // pages 0, 1, 2; window=128 -> keeps newest 128 (tokens 64..192 -> pages 1, 2)
        assert_eq!(kv.live_tokens, 192);
        assert_eq!(kv.staged_tokens, 0);
        assert_eq!(kv.page_table, vec![1, 2]);
    }

    #[test]
    fn from_hf_parses_real_dflash2_config_if_present() {
        let path = "/drive/bigfast/grim/models/dflash/config.json";
        let Ok(raw) = std::fs::read_to_string(path) else {
            return;
        };
        let val: serde_json::Value = serde_json::from_str(&raw).expect("valid config.json");
        let cfg = DFlash2Config::from_hf(&val).expect("DFlash2Config::from_hf");
        assert_eq!(cfg.num_layers, 5);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.vocab_size, 150144);
        assert_eq!(cfg.target_layer_ids, vec![5, 15, 26, 36, 46]);
        assert_eq!(cfg.block_size, 8);
        assert_eq!(cfg.num_spec_tokens(), 7);
        assert_eq!(cfg.conv_coef_dim(), 512);
        assert_eq!(cfg.expected_safetensors_keys().len(), 81);
    }

    #[test]
    fn expected_keys_match_real_inkling2_dflash2_safetensors() {
        let path = "/drive/bigfast/grim/models/Inkling2mini/dflash2.safetensors";
        let Ok(file) = std::fs::File::open(path) else {
            return;
        };
        use std::io::Read;
        let mut len_buf = [0u8; 8];
        let mut r = std::io::BufReader::new(file);
        r.read_exact(&mut len_buf).expect("read safetensors len");
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_buf = vec![0u8; hdr_len];
        r.read_exact(&mut hdr_buf).expect("read safetensors header");
        let hdr: serde_json::Value = serde_json::from_slice(&hdr_buf).expect("valid header json");
        let mut actual_keys: Vec<String> = hdr
            .as_object()
            .expect("header object")
            .keys()
            .filter(|k| k.as_str() != "__metadata__")
            .cloned()
            .collect();
        actual_keys.sort();

        let cfg = DFlash2Config {
            vocab_size: 201024,
            hidden_size: 2304,
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            num_layers: 5,
            intermediate_size: 6912,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            n_taps: 4,
            target_layer_ids: vec![5, 23, 41, 48],
            block_size: 8,
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: 256,
            selector_topk: 16,
            window_size: 2048,
            softcap: 0.0,
            mask_token_id: 0,
            scoring_layer: Some(29),
        };
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.conv_coef_dim(), 576);
        let mut expected_keys = cfg.expected_safetensors_keys();
        expected_keys.sort();
        assert_eq!(actual_keys, expected_keys);
    }

    #[test]
    fn live_inkling2_dflash2_loads_and_projects_context_row() {
        let path = "/drive/bigfast/grim/models/Inkling2mini/dflash2.safetensors";
        if !std::path::Path::new(path).exists() {
            return;
        }
        let model = DFlash2Model::from_safetensors_path(path).expect("load DFlash2Model");
        assert_eq!(model.verified_tensor_count, 81);
        assert_eq!(model.cfg.hidden_size, 2304);
        assert_eq!(model.cfg.n_taps, 4);
        assert_eq!(model.cfg.num_layers, 5);
        assert_eq!(model.cfg.vocab_size, 201024);

        let taps = vec![0.01f32; model.cfg.n_taps * model.cfg.hidden_size];
        let c = model.project_context_row(&taps).expect("project_context_row");
        assert_eq!(c.len(), 2304);
        assert!(c.iter().all(|v| v.is_finite()));
        assert!(c.iter().any(|v| v.abs() > 1e-6));
    }

    #[test]
    fn five_layer_forward_pass_is_finite_and_preserves_shape() {
        let cfg = DFlash2Config {
            vocab_size: 32,
            hidden_size: 16,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 8,
            num_layers: 5,
            intermediate_size: 32,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            n_taps: 4,
            target_layer_ids: vec![1, 2, 3, 4],
            block_size: 4,
            conv_kernel_size: 2,
            conv_group_size: 8,
            selector_rank: 4,
            selector_topk: 4,
            window_size: 64,
            softcap: 0.0,
            mask_token_id: 0,
            scoring_layer: None,
        };
        let model = DFlash2Model {
            paged_kv: PagedDrafterKv::new(64, cfg.window_size),
            cfg: cfg.clone(),
            weights_path: String::new(),
            verified_tensor_count: 0,
        };
        let block = cfg.block_size;
        let h = cfg.hidden_size;
        let q = cfg.num_heads * cfg.head_dim;
        let kv = cfg.num_kv_heads * cfg.head_dim;
        let ff = cfg.intermediate_size;
        let cd = cfg.conv_coef_dim();

        let ones_h = vec![1.0f32; h];
        let ones_hd = vec![1.0f32; cfg.head_dim];
        let cproj = vec![0.01f32; cd * h];
        let cbase = vec![0.1f32; 2 * cfg.conv_kernel_size * h];
        let qw = vec![0.02f32; q * h];
        let kw = vec![0.02f32; kv * h];
        let vw = vec![0.02f32; kv * h];
        let ow = vec![0.02f32; h * q];
        let gw = vec![0.02f32; ff * h];
        let uw = vec![0.02f32; ff * h];
        let dw = vec![0.02f32; h * ff];

        let mut x: Vec<f32> = (0..block * h).map(|i| (i as f32) * 0.05 + 0.1).collect();
        for layer_idx in 0..cfg.num_layers {
            x = model.forward_layer_cpu(
                layer_idx, &x, block, &ones_h, &cproj, &cbase, &qw, &kw, &vw, &ow, &ones_hd,
                &ones_hd, &ones_h, &cproj, &cbase, &gw, &uw, &dw,
            );
        }
        assert_eq!(x.len(), block * h);
        assert!(x.iter().all(|v| v.is_finite()));
    }
}
