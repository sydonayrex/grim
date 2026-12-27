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
        let mut softcap = df
            .get("final_logit_softcapping")
            .or_else(|| value.get("final_logit_softcapping"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;
        let mut mask_token_id = df
            .get("mask_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
        let vocab_size = get_usize(value, "vocab_size", 0);
        // Inkling-2-Mini defaults when config omits explicit DFlash2 fields.
        if mask_token_id == 0 && vocab_size == 201_024 {
            mask_token_id = 200_056;
        }
        if softcap == 0.0 && vocab_size == 201_024 {
            softcap = 30.0;
        }
        let scoring_layer = df
            .get("scoring_layer")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);

        let cfg = Self {
            vocab_size,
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
/// Keys are stored **post-RoPE** (NeoX half-split, per-head k_norm already applied)
/// in fixed-size ring slots. In sliding-window mode, logical token position `p` maps to
/// ring slot `p % window_size`; only committed (accepted) rows are published.
/// In Phase 8 (HiDraft), selected far pages from host-DRAM can be placed ahead of the
/// local window without moving GPU pool memory.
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
    /// Per-layer live K rows (`[live_tokens_kept * kv_dim]`), stored **post-RoPE**.
    pub live_k: Vec<Vec<f32>>,
    /// Per-layer live V rows (`[live_tokens_kept * kv_dim]`).
    pub live_v: Vec<Vec<f32>>,
    /// Per-layer staged K rows (`[staged_tokens * kv_dim]`), stored **post-RoPE**.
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
    /// Explicit non-blocking stream for event-fenced packed decision readback.
    pub readback_stream: *mut std::ffi::c_void,
    /// Reusable timing-disabled event for the packed decision readback.
    pub readback_event: *mut std::ffi::c_void,
    /// Storage format for quantized resident weights (`DType::I8` when Q8-packed).
    pub weight_dtype: grim_tensor::DType,
    /// Active grouped-Q8 group size for resident weights (`0` = per-row scales).
    pub q8_group: i32,
    /// Per-row symmetric Q8 dequantization scales (`max(|row|) / 127.0`), `[out_dim]` f32 on GPU.
    pub q8_row_scales: std::collections::HashMap<String, Box<dyn grim_tensor::BackendStorage>>,
    /// Packed W4 nibble weights keyed by tensor name (kernel layout `[n,k/2]` row-major).
    pub w4_packed: std::collections::HashMap<String, Box<dyn grim_tensor::BackendStorage>>,
    /// Scalar dequant scales for packed W4 tensors.
    pub w4_scales: std::collections::HashMap<String, f32>,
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
    /// Device scalar: ring head offset (i32) for split-KV attention.
    pub scratch_ring_head: Box<dyn grim_tensor::BackendStorage>,
    /// Preallocated selector scratch buffers (zero per-step `hipMalloc`).
    pub scratch_sel_cand: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_sel_unary: Box<dyn grim_tensor::BackendStorage>,
    pub scratch_sel_hp: Box<dyn grim_tensor::BackendStorage>,
    /// Packed `[steps u32 ids | steps f32 conf]` decision buffer; one D2H per draft.
    pub scratch_sel_decision: Box<dyn grim_tensor::BackendStorage>,
    /// Persistent 4-byte device scalar for the selector anchor (graph-capturable).
    pub scratch_sel_anchor: Box<dyn grim_tensor::BackendStorage>,
    /// Pinned host staging for the packed decision readback.
    pub decision_host: std::sync::Mutex<grim_backend_rocm::memory::pinned::RocmPinnedBuffer<u8>>,
    /// Preallocated context-tap upload buffer (`[block_size, n_taps * hidden_size]`).
    pub scratch_taps: Box<dyn grim_tensor::BackendStorage>,
    /// Precomputed embed_norm(embed(mask_token_id)) row (`[hidden_size]` f32), device-resident.
    pub scratch_mask_row: Box<dyn grim_tensor::BackendStorage>,
    /// Persistent 4-byte device scalar holding `seq_kv = ctx_len + block` for graph-safe attention.
    pub scratch_kv_len: Box<dyn grim_tensor::BackendStorage>,
    /// Persistent logits staging buffer `[steps, row_stride]` for graph-captured `topk16`.
    pub tail_logits_buf: std::sync::Mutex<Option<(usize, Box<dyn grim_tensor::BackendStorage>)>>,
    /// Cached `hipGraphExec_t` handles for the fixed-shape draft tail (`topk16` + `selector_hidden`),
    /// keyed by shape plus every baked device pointer `(steps, row_stride, valid_vocab, k_eff,
    /// tail_logits_ptr, h_ptr, selector_hidden_ptr, selector_hidden_scales_ptr)`.
    /// A graph exec bakes its kernel argument pointers at capture; keying on them
    /// prevents silent replay against a reallocated/stale buffer.
    pub tail_graphs: std::sync::Mutex<
        std::collections::HashMap<
            (usize, usize, usize, usize, u64, u64, u64, u64),
            std::sync::Arc<grim_backend_rocm::kernels::dflash2::DFlash2GraphExec>,
        >,
    >,
    /// Cached full-trunk draft graphs keyed by block size (1+steps).
    pub trunk_graphs: std::sync::Mutex<
        std::collections::HashMap<
            usize,
            std::sync::Arc<grim_backend_rocm::kernels::dflash2::DFlash2GraphExec>,
        >,
    >,
    /// Count of trunk graph capture failures; never latches capture off.
    pub trunk_graph_failures: std::sync::atomic::AtomicU64,
    /// Count of tail graph capture failures; never latches capture off.
    pub tail_graph_capture_failures: std::sync::atomic::AtomicU64,
    /// Persistent BF16 activation scratch buffer for GhostRaven W4 projections.
    pub scratch_a_bf16: Box<dyn grim_tensor::BackendStorage>,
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
        Self::from_weights_and_packed_w4(
            device,
            cfg,
            w,
            &std::collections::HashMap::new(),
            &std::collections::HashMap::new(),
        )
    }

    /// Upload weights to GPU, using packed W4 payloads for projection tensors when present.
    pub fn from_weights_and_packed_w4(
        device: &grim_backend_rocm::RocmDevice,
        cfg: &DFlash2Config,
        w: &DFlash2Weights,
        packed_w4: &std::collections::HashMap<String, (Vec<u8>, f32, usize, usize)>,
        packed_w4_row_scales: &std::collections::HashMap<String, Vec<f32>>,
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
        let mut q8_row_scales = std::collections::HashMap::new();
        let mut w4_packed_bufs: std::collections::HashMap<String, Box<dyn grim_tensor::BackendStorage>> = std::collections::HashMap::new();
        let mut w4_scales: std::collections::HashMap<String, f32> = std::collections::HashMap::new();

        let q8_group: usize = std::env::var("GRIM_DFLASH2_Q8_GROUP").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let q8_group_layout = std::env::var("GRIM_DFLASH2_Q8_GROUP_LAYOUT").ok().as_deref() == Some("1");
        let q8_group_active: i32 = if q8_group_layout && q8_group > 0 { q8_group as i32 } else { 0 };
        if q8_group > 0 && !q8_group_layout {
            eprintln!("[dflash2] GRIM_DFLASH2_Q8_GROUP={q8_group} requested (per-row layout active; set GRIM_DFLASH2_Q8_GROUP_LAYOUT=1 only with full grouped dispatch)");
        }
        // Store Q8 weights in native HuggingFace [out_dim, in_dim] ([n, k]) row-major layout
        // with per-row symmetric scales (`max(|row|) / 127.0`) so outlier rows never crush others.
        let mut up2d_t_q8 = |name: &str, data: &[f32], out_dim: usize, in_dim: usize| -> Result<Box<dyn grim_tensor::BackendStorage>> {
            let resolve_alt = |s: &str| -> Option<String> {
                match s {
                    "fc" => Some("fc.weight".to_string()),
                    "selector_hidden" => Some("candidate_selector.hidden_projection.weight".to_string()),
                    s if s.starts_with('l') => {
                        let rest = &s[1..];
                        let (li, suffix) = rest.split_once('.')?;
                        let mapped = match suffix {
                            "attn_conv_proj" => "attention_conv.projected_kernel.weight",
                            "q_proj" => "attention.q_proj.weight",
                            "k_proj" => "attention.k_proj.weight",
                            "v_proj" => "attention.v_proj.weight",
                            "o_proj" => "attention.o_proj.weight",
                            "ffn_conv_proj" => "ffn_conv.projected_kernel.weight",
                            "gate_proj" => "mlp.gate_proj.weight",
                            "up_proj" => "mlp.up_proj.weight",
                            "down_proj" => "mlp.down_proj.weight",
                            _ => return None,
                        };
                        Some(format!("layers.{li}.{mapped}"))
                    }
                    _ => None,
                }
            };
            let w4_key_entry = packed_w4
                .get(name)
                .map(|e| (name.to_string(), e))
                .or_else(|| resolve_alt(name).and_then(|k| packed_w4.get(&k).map(|e| (k, e))));
            if let Some((resolved_key, (bytes, scale, rows, cols))) = w4_key_entry {
                if *rows != out_dim || *cols != in_dim {
                    return Err(grim_core::Error::Config(format!(
                        "packed w4 tensor {name} shape {rows}x{cols} != expected {out_dim}x{in_dim}"
                    )));
                }
                let expected = out_dim * in_dim / 2;
                if bytes.len() != expected {
                    return Err(grim_core::Error::Config(format!(
                        "packed w4 tensor {name} byte len {} != expected {expected}",
                        bytes.len()
                    )));
                }
                let buf = grim_tensor::MemoryOps::from_cpu_bytes(
                    device,
                    bytes,
                    &Shape::new(vec![bytes.len()]),
                    DType::U8,
                )
                .map_err(grim_core::Error::Tensor)?;
                w4_packed_bufs.insert(name.to_string(), buf);
                w4_scales.insert(name.to_string(), *scale);
                if let Some(rs) = packed_w4_row_scales
                    .get(name)
                    .or_else(|| packed_w4_row_scales.get(&resolved_key))
                {
                    let g32_len = out_dim * (in_dim / 32);
                    if rs.len() == out_dim || (in_dim % 32 == 0 && rs.len() == g32_len) {
                        let rs_buf = CoreTensorOps::from_cpu(
                            device,
                            rs,
                            &Shape::new(vec![rs.len()]),
                            DType::F32,
                        )
                        .map_err(grim_core::Error::Tensor)?;
                        q8_row_scales.insert(name.to_string(), rs_buf);
                    }
                }
                // Return a small dummy U8 buffer so existing call sites keep a storage slot.
                return grim_tensor::MemoryOps::from_cpu_bytes(
                    device,
                    &[0u8],
                    &Shape::new(vec![1]),
                    DType::U8,
                )
                .map_err(grim_core::Error::Tensor);
            }
            let mut q = Vec::with_capacity(data.len());
            let (scales, scale_shape) = if q8_group_layout && q8_group > 0 && in_dim % q8_group == 0 {
                let groups = in_dim / q8_group;
                let mut scales = Vec::with_capacity(out_dim * groups);
                for row in data.chunks_exact(in_dim) {
                    for g in 0..groups {
                        let chunk = &row[g*q8_group..(g+1)*q8_group];
                        let max_abs = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
                        scales.push(scale);
                        let inv = 1.0 / scale;
                        for &v in chunk {
                            q.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
                        }
                    }
                }
                (scales, Shape::new(vec![out_dim, groups]))
            } else {
                let mut scales = Vec::with_capacity(out_dim);
                for row in data.chunks_exact(in_dim) {
                    let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
                    let inv = 1.0 / scale;
                    scales.push(scale);
                    for &v in row {
                        q.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
                    }
                }
                (scales, Shape::new(vec![out_dim]))
            };
            let scale_buf = CoreTensorOps::from_cpu(device, &scales, &scale_shape, DType::F32)
                .map_err(grim_core::Error::Tensor)?;
            q8_row_scales.insert(name.to_string(), scale_buf);
            grim_tensor::MemoryOps::from_cpu_bytes(device, &q, &Shape::new(vec![out_dim, in_dim]), DType::U8)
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
        let readback_stream = device
            .create_non_blocking_stream()
            .map_err(grim_core::Error::Tensor)?;
        let mut readback_event: *mut std::ffi::c_void = std::ptr::null_mut();
        grim_backend_rocm::kernels::dflash2::create_readback_event(device, &mut readback_event)
            .map_err(grim_core::Error::Tensor)?;
        Ok(Self {
            device: grim_backend_rocm::RocmDevice::shared(device.ordinal()),
            stream,
            weight_dtype: DType::U8,
            q8_group: q8_group_active,
            q8_row_scales,
            w4_packed: w4_packed_bufs,
            w4_scales,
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
            scratch_a_bf16: zeros(
                (blk * (cfg.n_taps * h_dim).max(cfg.intermediate_size).max(q_dim)).max(1),
            )?,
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
            scratch_ring_head: zeros(1)?,
            scratch_sel_cand: zeros(blk * cfg.selector_topk.max(1))?,
            scratch_sel_unary: zeros(blk * cfg.selector_topk.max(1))?,
            scratch_sel_hp: zeros(blk * cfg.selector_rank.max(1))?,
            scratch_sel_decision: zeros(2 * blk)?,
            scratch_sel_anchor: zeros(1)?,
            decision_host: std::sync::Mutex::new(
                grim_backend_rocm::memory::pinned::RocmPinnedBuffer::<u8>::alloc_on(
                    device.ordinal(),
                    2 * blk * 4,
                )
                .map_err(grim_core::Error::Tensor)?,
            ),
            scratch_taps: zeros(blk * cfg.n_taps * h_dim)?,
            scratch_mask_row: zeros(h_dim)?,
            scratch_kv_len: zeros(1)?,
            tail_logits_buf: std::sync::Mutex::new(None),
            tail_graphs: std::sync::Mutex::new(std::collections::HashMap::new()),
            trunk_graphs: std::sync::Mutex::new(std::collections::HashMap::new()),
            trunk_graph_failures: std::sync::atomic::AtomicU64::new(0),
            tail_graph_capture_failures: std::sync::atomic::AtomicU64::new(0),
            readback_stream,
            readback_event,
        })
    }
}

impl Drop for DFlash2GpuState {
    fn drop(&mut self) {
        if !self.readback_event.is_null() {
            let _guard = grim_backend_rocm::DeviceGuard::set(self.device.ordinal() as i32);
            unsafe {
                let _ = grim_backend_rocm::device::handles::hipEventDestroy(self.readback_event);
            }
            self.readback_event = std::ptr::null_mut();
        }
        self.device.destroy_stream(self.readback_stream);
        self.readback_stream = std::ptr::null_mut();
    }
}

/// Dispatch a DFlash2 linear projection GEMM.
/// - If `name` is a packed W4 tensor in `gpu`, dispatches explicit W4 kernel (no Q8 fallback).
/// - Otherwise dispatches Q8 grouped/per-row using the resident Q8 layout.
#[allow(clippy::too_many_arguments)]
fn launch_dflash2_linear_gemm(
    device: &grim_backend_rocm::RocmDevice,
    gpu: &DFlash2GpuState,
    name: &str,
    a_ptr: u64,
    b_q8_ptr: u64,
    scales_ptr: u64,
    out_ptr: u64,
    m: i32,
    k: i32,
    n: i32,
    stream: *mut std::ffi::c_void,
) -> Result<()> {
    let sc = stream.cast();
    if let (Some(w4), Some(scale)) = (gpu.w4_packed.get(name), gpu.w4_scales.get(name)) {
        let w4_ptr = w4.device_ptr().ok_or_else(|| {
            grim_core::Error::Config(format!("DFlash2 W4 tensor {name} missing device_ptr"))
        })?;
        // GhostRaven W4 dispatch: cast F32 activations to BF16 into `scratch_a_bf16`,
        // then run `grim_dflash2_w4_ghostraven_nk_row8_f32` directly on packed `[n, k/2]`
        // nibbles (little-endian 8 nibbles per u32, byte-identical to `pack_w4_nk_nibbles`).
        let bf16_ptr = gpu.scratch_a_bf16.device_ptr().ok_or_else(|| {
            grim_core::Error::Config("DFlash2 scratch_a_bf16 missing device_ptr".into())
        })?;
        grim_backend_rocm::kernels::dflash2::launch_dflash2_f32_to_bf16_on_stream(
            device,
            a_ptr,
            bf16_ptr,
            m * k,
            sc,
        )
        .map_err(grim_core::Error::Tensor)?;
        if let Some(rs_buf) = gpu.q8_row_scales.get(name) {
            if let Some(rs_ptr) = rs_buf.device_ptr() {
                let rs_elems = rs_buf.shape().elem_count();
                if k % 32 == 0 && rs_elems == (n as usize) * (k as usize / 32) {
                    return grim_backend_rocm::kernels::dflash2::launch_dflash2_w4_ghostraven_g32_nk_row8_on_stream(
                        device,
                        bf16_ptr,
                        w4_ptr,
                        rs_ptr,
                        out_ptr,
                        m,
                        k,
                        n,
                        sc,
                    )
                    .map_err(grim_core::Error::Tensor);
                }
                return grim_backend_rocm::kernels::dflash2::launch_dflash2_w4_ghostraven_per_row_nk_row8_on_stream(
                    device,
                    bf16_ptr,
                    w4_ptr,
                    rs_ptr,
                    out_ptr,
                    m,
                    k,
                    n,
                    sc,
                )
                .map_err(grim_core::Error::Tensor);
            }
        }
        return grim_backend_rocm::kernels::dflash2::launch_dflash2_gemm_proto_on_stream(
            device,
            "grim_dflash2_w4_ghostraven_nk_row8_f32",
            8,
            bf16_ptr,
            w4_ptr,
            *scale,
            out_ptr,
            m,
            k,
            n,
            sc,
        )
        .map_err(grim_core::Error::Tensor);
    }
    if gpu.q8_group > 0 && k > 0 && k % gpu.q8_group == 0 {
        grim_backend_rocm::kernels::dflash2::launch_dflash2_q8_grouped_gemm_on_stream(
            device, a_ptr, b_q8_ptr, scales_ptr, out_ptr, m, k, n, gpu.q8_group, sc,
        )
    } else {
        grim_backend_rocm::kernels::dflash2::launch_dflash2_q8_per_row_gemm_on_stream(
            device, a_ptr, b_q8_ptr, scales_ptr, out_ptr, m, k, n, sc,
        )
    }
    .map_err(grim_core::Error::Tensor)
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
    pub mask_row_gpu_ready: bool,
    /// Packed W4 tensor payloads loaded from a `.w4pack` (name -> (packed_bytes, scale, rows, cols)).
    /// When present, `ensure_gpu_state` uploads these as W4 weights and dispatches W4 kernels.
    pub packed_w4: Option<std::collections::HashMap<String, (Vec<u8>, f32, usize, usize)>>,
    pub packed_w4_row_scales: Option<std::collections::HashMap<String, Vec<f32>>>,
}

impl DFlash2Model {
    /// Open and validate a DFlash2 checkpoint from a safetensors file path.
    /// Infers `DFlash2Config` from the sibling `config.json` when present, or
    /// directly from the tensor shapes in the safetensors header (supporting
    /// standalone files like `models/Inkling2mini/dflash2.safetensors`).
    pub fn from_safetensors_path(path: &str) -> Result<Self> {
        // Packed-head artifact: JSON manifest pointing at source safetensors.
        if path.ends_with(".pack.json") {
            let txt = std::fs::read_to_string(path).map_err(|e| {
                grim_core::Error::Config(format!("failed to read DFlash2 pack manifest {path}: {e}"))
            })?;
            let v: serde_json::Value = serde_json::from_str(&txt).map_err(|e| {
                grim_core::Error::Config(format!("invalid DFlash2 pack manifest {path}: {e}"))
            })?;
            let src = v.get("source").and_then(|x| x.as_str()).ok_or_else(|| {
                grim_core::Error::Config(format!("DFlash2 pack manifest missing source: {path}"))
            })?;
            return Self::from_safetensors_path(src);
        }
        // W4 packed binary container (v1): magic + version + toc_len + toc_json + blobs.
        if path.ends_with(".w4pack") {
            return Self::from_w4pack_path(path);
        }
        // GGUF (e.g. Q8_0 DSpark/DFlash export).
        if path.ends_with(".gguf") {
            return Self::from_gguf_path(path);
        }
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
            mask_row_gpu_ready: false,
            packed_w4: None,
            packed_w4_row_scales: None,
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
        let g = if let Some(packed_w4) = &self.packed_w4 {
            let empty_rs = std::collections::HashMap::new();
            let row_scales = self.packed_w4_row_scales.as_ref().unwrap_or(&empty_rs);
            std::sync::Arc::new(DFlash2GpuState::from_weights_and_packed_w4(
                device, &self.cfg, &w, packed_w4, row_scales,
            )?)
        } else {
            std::sync::Arc::new(DFlash2GpuState::from_weights(device, &self.cfg, &w)?)
        };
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
        out_conf_ptr: u64,
        anchor_ptr: u64,
        steps: usize,
        topk: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        if anchor_ptr == 0 {
            return Err(grim_core::Error::Config(
                "DFlash2 gpu_select_on_stream: anchor_ptr missing".into(),
            ));
        }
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
            out_conf_ptr,
            anchor_ptr,
            steps as i32,
            topk as i32,
            self.cfg.selector_rank as i32,
            self.cfg.softcap,
            stream.cast(),
        )
        .map_err(grim_core::Error::Tensor)
    }

    /// One event-fenced packed D2H (`ids | conf`) for the selector decision,
    /// using persistent pinned host staging and an explicit non-blocking readback
    /// stream (no `hipStreamSynchronize` on the producer stream).
    fn read_packed_decision(&self, steps: usize) -> Result<Vec<(u32, f32)>> {
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| grim_core::Error::Config("DFlash2Model gpu state not initialized".into()))?;
        let blk = self.cfg.block_size.max(1);
        if steps > blk {
            return Err(grim_core::Error::Config(format!(
                "DFlash2 read_packed_decision: steps {steps} > block_size {blk}"
            )));
        }
        let decision_ptr = gpu
            .scratch_sel_decision
            .device_ptr()
            .ok_or_else(|| grim_core::Error::Config("DFlash2 scratch_sel_decision missing device_ptr".into()))?;
        let bytes = 2 * blk * 4;
        let _dev_guard = grim_backend_rocm::DeviceGuard::set(gpu.device.ordinal() as i32);
        grim_backend_rocm::kernels::dflash2::fence_stream_to_stream(
            &gpu.device,
            gpu.stream,
            gpu.readback_stream,
        )
        .map_err(grim_core::Error::Tensor)?;
        {
            let mut host = gpu.decision_host.lock().unwrap_or_else(|e| e.into_inner());
            let dst = &mut host.as_mut_slice()[..bytes];
            grim_backend_rocm::kernels::dflash2::download_bytes_async_on_stream(
                &gpu.device,
                decision_ptr,
                dst,
                gpu.readback_stream.cast(),
                gpu.readback_event,
            )
            .map_err(grim_core::Error::Tensor)?;
            let mut result = Vec::with_capacity(steps);
            for s in 0..steps {
                let tok = u32::from_le_bytes([
                    dst[s * 4],
                    dst[s * 4 + 1],
                    dst[s * 4 + 2],
                    dst[s * 4 + 3],
                ]);
                let off = blk * 4 + s * 4;
                let conf = f32::from_le_bytes([
                    dst[off],
                    dst[off + 1],
                    dst[off + 2],
                    dst[off + 3],
                ]);
                result.push((tok, conf));
            }
            Ok(result)
        }
    }

    /// Precompute mask_row = embed_norm(embed(mask_token_id)) once on GPU.
    pub fn ensure_mask_row_gpu(&mut self, device: &grim_backend_rocm::RocmDevice, mask_row: &[f32]) -> Result<()> {
        let h_dim = self.cfg.hidden_size;
        if mask_row.len() != h_dim {
            return Err(grim_core::Error::Config(format!(
                "DFlash2 mask_row expected {h_dim}, got {}", mask_row.len()
            )));
        }
        if self.mask_row_gpu_ready {
            return Ok(());
        }
        let _dev_guard = grim_backend_rocm::DeviceGuard::set(device.ordinal() as i32);
        let gpu = self.ensure_gpu_state(device)?;
        let ptr = gpu.scratch_mask_row.device_ptr().ok_or_else(|| {
            grim_core::Error::Config("DFlash2 mask_row missing device_ptr".into())
        })?;
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(mask_row.as_ptr().cast::<u8>(), mask_row.len() * 4) };
        grim_backend_rocm::kernels::dflash2::upload_bytes_to_ptr(ptr, bytes).map_err(grim_core::Error::Tensor)?;
        self.mask_row_gpu_ready = true;
        Ok(())
    }

    /// Broadcast precomputed mask row into scratch_x rows 1..=steps (GPU-only).
    pub fn broadcast_mask_rows_gpu(&mut self, device: &grim_backend_rocm::RocmDevice, steps: usize) -> Result<()> {
        let _dev_guard = grim_backend_rocm::DeviceGuard::set(device.ordinal() as i32);
        let h_dim = self.cfg.hidden_size;
        let block = 1 + steps;
        let gpu = self.ensure_gpu_state(device)?;
        let x_ptr = gpu.scratch_x.device_ptr().ok_or_else(|| {
            grim_core::Error::Config("DFlash2 scratch_x missing device_ptr".into())
        })?;
        let mask_ptr = gpu.scratch_mask_row.device_ptr().ok_or_else(|| {
            grim_core::Error::Config("DFlash2 scratch_mask_row missing device_ptr".into())
        })?;
        let row_bytes = h_dim * 4;
        let sc = gpu.stream.cast();
        for i in 1..block {
            grim_backend_rocm::kernels::dflash2::copy_d2d_bytes_on_stream(
                x_ptr + (i * row_bytes) as u64,
                mask_ptr,
                row_bytes,
                sc,
            )
            .map_err(grim_core::Error::Tensor)?;
        }
        Ok(())
    }

    /// Build draft input on GPU: upload anchor row (row 0) and broadcast precomputed mask row into rows 1..=steps.
    pub fn prepare_draft_input_gpu(
        &mut self,
        device: &grim_backend_rocm::RocmDevice,
        anchor_row: &[f32],
        steps: usize,
    ) -> Result<()> {
        let _dev_guard = grim_backend_rocm::DeviceGuard::set(device.ordinal() as i32);
        let h_dim = self.cfg.hidden_size;
        let block = 1 + steps;
        if anchor_row.len() != h_dim {
            return Err(grim_core::Error::Config(format!("DFlash2 anchor_row expected {h_dim}, got {}", anchor_row.len())));
        }
        let gpu = self.ensure_gpu_state(device)?;
        let x_ptr = gpu.scratch_x.device_ptr().ok_or_else(|| {
            grim_core::Error::Config("DFlash2 scratch_x missing device_ptr".into())
        })?;
        let mask_ptr = gpu.scratch_mask_row.device_ptr().ok_or_else(|| {
            grim_core::Error::Config("DFlash2 scratch_mask_row missing device_ptr".into())
        })?;
        let anchor_bytes: &[u8] = unsafe { std::slice::from_raw_parts(anchor_row.as_ptr().cast::<u8>(), anchor_row.len() * 4) };
        grim_backend_rocm::kernels::dflash2::upload_bytes_to_ptr(x_ptr, anchor_bytes).map_err(grim_core::Error::Tensor)?;
        let row_bytes = h_dim * 4;
        let sc = gpu.stream.cast();
        for i in 1..block {
            grim_backend_rocm::kernels::dflash2::copy_d2d_bytes_on_stream(
                x_ptr + (i * row_bytes) as u64,
                mask_ptr,
                row_bytes,
                sc,
            )
            .map_err(grim_core::Error::Tensor)?;
        }
        Ok(())
    }

    /// Execute the DFlash2 query block pass using resident `DFlash2GpuState` and an explicit
    /// non-blocking ROCm stream: runs `rms_norm_into` + `grim_dflash2_conv_f32` per layer
    /// over the preallocated scratch buffers (zero hot-path allocations), returning `scratch_o_out` device ptr.
    fn forward_block_gpu_inner(
        &mut self,
        device: &grim_backend_rocm::RocmDevice,
        x_block: &[f32],
        block: usize,
    ) -> Result<u64> {
        let max_blk = self.cfg.block_size.max(1);
        if block == 0 || block > max_blk {
            return Err(grim_core::Error::Config(format!(
                "DFlash2 forward_block_gpu: block={block} out of bounds 1..={max_blk}"
            )));
        }
        let _dev_guard = grim_backend_rocm::DeviceGuard::set(device.ordinal() as i32);
        let gpu = self.ensure_gpu_state(device)?;
        let h_dim = self.cfg.hidden_size;
        if !x_block.is_empty() && x_block.len() != block * h_dim {
            return Err(grim_core::Error::Config(format!(
                "DFlash2 forward_block_gpu: expected {}, got {}",
                block * h_dim,
                x_block.len()
            )));
        }
        let stream = gpu.stream;
        // In-place H2D copy into preallocated scratch buffers (zero per-step hipMalloc).
        // If x_block is empty, caller has already prepared scratch_x on GPU (mask broadcast / anchor upload).
        let x_ptr = gpu.scratch_x.device_ptr().unwrap_or(0);
        if !x_block.is_empty() && x_ptr != 0 {
            let x_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(x_block.as_ptr().cast::<u8>(), x_block.len() * 4)
            };
            grim_backend_rocm::kernels::dflash2::upload_bytes_to_ptr(x_ptr, x_bytes)
                .map_err(grim_core::Error::Tensor)?;
        }
        let sc = stream.cast();
        let block_start_pos = self.paged_kv.live_tokens + self.paged_kv.staged_tokens;
        let slot_pos_bytes: Vec<u8> = (0..block)
            .flat_map(|i| ((block_start_pos + i) as i32).to_le_bytes())
            .collect();
        let slot_pos_ptr = gpu.scratch_slot_pos.device_ptr().unwrap_or(0);
        if slot_pos_ptr != 0 {
            grim_backend_rocm::kernels::dflash2::upload_bytes_async_on_stream(
                device,
                slot_pos_ptr,
                &slot_pos_bytes,
                sc,
            )
            .map_err(grim_core::Error::Tensor)?;
        }
        // Metadata for split-KV attention (outside per-layer loop / capture-safe).
        let ctx_len = self.paged_kv.live_tokens.min(self.cfg.window_size);
        let win = self.cfg.window_size.max(1);
        let ring_head = if self.paged_kv.live_tokens > win { (self.paged_kv.live_tokens % win) as i32 } else { 0i32 };
        let kv_len_ptr = gpu.scratch_kv_len.device_ptr().unwrap_or(0);
        let ring_head_ptr = gpu.scratch_ring_head.device_ptr().unwrap_or(0);
        if kv_len_ptr != 0 {
            grim_backend_rocm::kernels::dflash2::upload_bytes_async_on_stream(
                device,
                kv_len_ptr,
                &(ctx_len as i32).to_le_bytes(),
                sc,
            )
            .map_err(grim_core::Error::Tensor)?;
        }
        if ring_head_ptr != 0 {
            grim_backend_rocm::kernels::dflash2::upload_bytes_async_on_stream(
                device,
                ring_head_ptr,
                &ring_head.to_le_bytes(),
                sc,
            )
            .map_err(grim_core::Error::Tensor)?;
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
        use grim_backend_rocm::kernels::dflash2::{
            launch_dflash2_add_inplace_on_stream,
            launch_dflash2_rmsnorm_on_stream, launch_dflash2_window_attn_on_stream,
        };
        let run_trunk = | | -> Result<()> {
        for (l, lw) in gpu.layers.iter().enumerate() {
            // 1. Attention RMSNorm on `gpu.stream` (single stream, no inter-stream race).
            if let Some(wn) = lw.attn_norm.device_ptr() {
                launch_dflash2_rmsnorm_on_stream(device, x_ptr, wn, h_ptr, b_i, h_i, eps, sc)
                    .map_err(grim_core::Error::Tensor)?;
            }
            // 2. Dynamic conv coefficient projection (`attn_conv_proj`).
            if let (Some(cp), Some(sc_cp)) = (
                lw.attn_conv_proj.device_ptr(),
                gpu.q8_row_scales.get(&format!("l{l}.attn_conv_proj")).and_then(|s| s.device_ptr()),
            ) {
                launch_dflash2_linear_gemm(device, gpu.as_ref(), &format!("l{l}.attn_conv_proj"), h_ptr, cp, sc_cp, c_ptr, b_i, h_i, coef_dim, stream)?;
            }
            // 3. Conv side=0 (`h -> h2`).
            self.gpu_conv_on_stream(device, l, false, block, 0, h_ptr, c_ptr, h2_ptr, stream)?;
            // 4. Q/K/V per-row Q8 GEMMs.
            if let (Some(qp), Some(sc_q)) = (
                lw.q_proj.device_ptr(),
                gpu.q8_row_scales.get(&format!("l{l}.q_proj")).and_then(|s| s.device_ptr()),
            ) {
                launch_dflash2_linear_gemm(device, gpu.as_ref(), &format!("l{l}.q_proj"), h2_ptr, qp, sc_q, q_ptr, b_i, h_i, q_dim, stream)?;
            }
            if let (Some(kp), Some(sc_k)) = (
                lw.k_proj.device_ptr(),
                gpu.q8_row_scales.get(&format!("l{l}.k_proj")).and_then(|s| s.device_ptr()),
            ) {
                launch_dflash2_linear_gemm(device, gpu.as_ref(), &format!("l{l}.k_proj"), h2_ptr, kp, sc_k, k_ptr, b_i, h_i, kv_dim, stream)?;
            }
            if let (Some(vp), Some(sc_v)) = (
                lw.v_proj.device_ptr(),
                gpu.q8_row_scales.get(&format!("l{l}.v_proj")).and_then(|s| s.device_ptr()),
            ) {
                launch_dflash2_linear_gemm(device, gpu.as_ref(), &format!("l{l}.v_proj"), h2_ptr, vp, sc_v, v_ptr, b_i, h_i, kv_dim, stream)?;
            }
            // 5. Per-head q_norm / k_norm.
            if let Some(qn) = lw.q_norm.device_ptr() {
                launch_dflash2_rmsnorm_on_stream(device, q_ptr, qn, q_ptr, b_i * nh_i, hd_i, eps, sc)
                    .map_err(grim_core::Error::Tensor)?;
            }
            if let Some(kn) = lw.k_norm.device_ptr() {
                launch_dflash2_rmsnorm_on_stream(device, k_ptr, kn, k_ptr, b_i * nkvh_i, hd_i, eps, sc)
                    .map_err(grim_core::Error::Tensor)?;
            }
            // 6. RoPE on BOTH q and k.
            if slot_pos_ptr != 0 {
                grim_backend_rocm::kernels::dflash2::launch_dflash2_slot_rope_on_stream(
                    device, q_ptr, slot_pos_ptr, q_ptr, b_i, nh_i, hd_i, self.cfg.rope_theta, sc,
                )
                .map_err(grim_core::Error::Tensor)?;
                self.gpu_slot_rope_on_stream(device, k_ptr, slot_pos_ptr, k_ptr, block, stream)?;
            }
            // 7. Non-causal windowed GQA attention over live ring + block KV (split-KV, no D2D concat).
            // Keys in live_k are post-RoPE at true absolute positions (applied at ingest).
            if ctx_len > 0 && kv_len_ptr != 0 && ring_head_ptr != 0 {
                let lk_ptr = gpu.live_k[l].device_ptr().unwrap_or(0);
                let lv_ptr = gpu.live_v[l].device_ptr().unwrap_or(0);
                grim_backend_rocm::kernels::dflash2::launch_dflash2_window_attn_splitkv_devlen_on_stream(
                    device,
                    q_ptr,
                    lk_ptr,
                    lv_ptr,
                    k_ptr,
                    v_ptr,
                    attn_ptr,
                    b_i,
                    win as i32,
                    kv_len_ptr,
                    ring_head_ptr,
                    nh_i,
                    nkvh_i,
                    hd_i,
                    sc,
                )
                .map_err(grim_core::Error::Tensor)?;
            } else {
                launch_dflash2_window_attn_on_stream(
                    device, q_ptr, k_ptr, v_ptr, attn_ptr,
                    b_i, b_i, nh_i, nkvh_i, hd_i, sc,
                )
                .map_err(grim_core::Error::Tensor)?;
            }
            // 8. O projection + conv side=1 + residual add (`x += attn_fin`).
            if let (Some(op), Some(sc_o)) = (
                lw.o_proj.device_ptr(),
                gpu.q8_row_scales.get(&format!("l{l}.o_proj")).and_then(|s| s.device_ptr()),
            ) {
                launch_dflash2_linear_gemm(device, gpu.as_ref(), &format!("l{l}.o_proj"), attn_ptr, op, sc_o, o_ptr, b_i, q_dim, h_i, stream)?;
            }
            self.gpu_conv_on_stream(device, l, false, block, 1, o_ptr, c_ptr, h2_ptr, stream)?;
            launch_dflash2_add_inplace_on_stream(device, x_ptr, h2_ptr, b_i * h_i, sc)
                .map_err(grim_core::Error::Tensor)?;
            // 9. FFN sub-block: ffn_norm -> ffn_conv_proj -> ffn_conv(0) -> gate/up -> swiglu -> down -> ffn_conv(1) -> x += ffn_fin.
            let ff_i = self.cfg.intermediate_size as i32;
            let g_ptr = gpu.scratch_gate.device_ptr().unwrap_or(0);
            let u_ptr = gpu.scratch_up.device_ptr().unwrap_or(0);
            let m_ptr = gpu.scratch_ffn_mid.device_ptr().unwrap_or(0);
            if let Some(wn) = lw.ffn_norm.device_ptr() {
                launch_dflash2_rmsnorm_on_stream(device, x_ptr, wn, h_ptr, b_i, h_i, eps, sc)
                    .map_err(grim_core::Error::Tensor)?;
            }
            if let (Some(cp), Some(sc_cp)) = (
                lw.ffn_conv_proj.device_ptr(),
                gpu.q8_row_scales.get(&format!("l{l}.ffn_conv_proj")).and_then(|s| s.device_ptr()),
            ) {
                launch_dflash2_linear_gemm(device, gpu.as_ref(), &format!("l{l}.ffn_conv_proj"), h_ptr, cp, sc_cp, c_ptr, b_i, h_i, coef_dim, stream)?;
            }
            self.gpu_conv_on_stream(device, l, true, block, 0, h_ptr, c_ptr, h2_ptr, stream)?;
            if let (Some(gp), Some(up), Some(dp), Some(sc_g), Some(sc_u), Some(sc_d)) = (
                lw.gate_proj.device_ptr(),
                lw.up_proj.device_ptr(),
                lw.down_proj.device_ptr(),
                gpu.q8_row_scales.get(&format!("l{l}.gate_proj")).and_then(|s| s.device_ptr()),
                gpu.q8_row_scales.get(&format!("l{l}.up_proj")).and_then(|s| s.device_ptr()),
                gpu.q8_row_scales.get(&format!("l{l}.down_proj")).and_then(|s| s.device_ptr()),
            ) {
                launch_dflash2_linear_gemm(device, gpu.as_ref(), &format!("l{l}.gate_proj"), h2_ptr, gp, sc_g, g_ptr, b_i, h_i, ff_i, stream)?;
                launch_dflash2_linear_gemm(device, gpu.as_ref(), &format!("l{l}.up_proj"), h2_ptr, up, sc_u, u_ptr, b_i, h_i, ff_i, stream)?;
                grim_backend_rocm::kernels::dflash2::launch_dflash2_swiglu_on_stream(
                    device, g_ptr, u_ptr, m_ptr, b_i * ff_i, sc,
                )
                .map_err(grim_core::Error::Tensor)?;
                launch_dflash2_linear_gemm(device, gpu.as_ref(), &format!("l{l}.down_proj"), m_ptr, dp, sc_d, o_ptr, b_i, ff_i, h_i, stream)?;
                self.gpu_conv_on_stream(device, l, true, block, 1, o_ptr, c_ptr, h2_ptr, stream)?;
                launch_dflash2_add_inplace_on_stream(device, x_ptr, h2_ptr, b_i * h_i, sc)
                    .map_err(grim_core::Error::Tensor)?;
            }
        }
        // Final RMSNorm over `x` into `scratch_o_out` using `gpu.norm`.
        if let Some(wn) = gpu.norm.device_ptr() {
            launch_dflash2_rmsnorm_on_stream(device, x_ptr, wn, o_ptr, b_i, h_i, eps, sc)
                .map_err(grim_core::Error::Tensor)?;
        }
            Ok(())
        };

        let cached_trunk = gpu.trunk_graphs.lock().unwrap().get(&block).cloned();
        if let Some(g) = cached_trunk {
            if std::env::var_os("GRIM_DFLASH2_TRACE").is_some() {
                eprintln!("[dflash2-trunk-graph] launch block={block}");
            }
            g.launch_on_stream(sc).map_err(grim_core::Error::Tensor)?;
        } else {
            // Eager warmup (pre-resolve kernels).
            run_trunk()?;
            // Capture on second pass when not cached. A failure is counted and
            // retried on the next occurrence; never latch capture permanently off.
            let record = || -> grim_tensor::error::Result<()> { run_trunk().map_err(|e| match e { grim_core::Error::Tensor(te) => te, other => grim_tensor::error::Error::Backend(other.to_string()) }) };
            match grim_backend_rocm::kernels::dflash2::DFlash2GraphExec::capture_on_stream(device, sc, record) {
                Ok(g) => {
                    gpu.trunk_graphs.lock().unwrap().insert(block, std::sync::Arc::new(g));
                    if std::env::var_os("GRIM_DFLASH2_TRACE").is_some() {
                        eprintln!("[dflash2-trunk-graph] captured block={block}");
                    }
                }
                Err(e) => {
                    let n = gpu.trunk_graph_failures.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if n == 1 || std::env::var_os("GRIM_DFLASH2_TRACE").is_some() {
                        eprintln!("[dflash2-trunk-graph] capture failed block={block} count={n}: {e}; retrying");
                    }
                }
            }
        }
        // Event-fence `gpu.stream` → the device's active stream instead of
        // blocking the host with `hipStreamSynchronize`. The consumer's hidden
        // upload + unembed launch on active_stream are ordered after the trunk
        // graph and can overlap host-side preparation with trunk GPU work.
        let active = gpu.device.active_stream();
        if !active.is_null() && active != sc.cast::<std::ffi::c_void>() {
            grim_backend_rocm::kernels::dflash2::fence_stream_to_stream(
                &gpu.device,
                sc.cast(),
                active,
            )
            .map_err(grim_core::Error::Tensor)?;
        } else {
            grim_backend_rocm::kernels::dflash2::sync_stream(sc)
                .map_err(grim_core::Error::Tensor)?;
        }
        // Final normalized hidden states live in `scratch_o_out`.
        Ok(o_ptr)
    }

    /// Run forward block and return device pointer to normalized hidden rows in `scratch_o_out`.
    pub fn forward_block_gpu_device_only(
        &mut self,
        device: &grim_backend_rocm::RocmDevice,
        x_block: &[f32],
        block: usize,
    ) -> Result<u64> {
        self.forward_block_gpu_inner(device, x_block, block)
    }

    /// Run forward block and download normalized hidden rows to CPU.
    pub fn forward_block_gpu(
        &mut self,
        device: &grim_backend_rocm::RocmDevice,
        x_block: &[f32],
        block: usize,
    ) -> Result<Vec<f32>> {
        let o_ptr = self.forward_block_gpu_inner(device, x_block, block)?;
        let h_dim = self.cfg.hidden_size;
        let mut out_bytes = vec![0u8; block * h_dim * 4];
        grim_backend_rocm::kernels::dflash2::download_bytes_from_ptr(o_ptr, &mut out_bytes)
            .map_err(grim_core::Error::Tensor)?;
        Ok(out_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    /// Context pass on GPU: projects `[num_rows, n_taps * hidden_size]` through `fc` + `hidden_norm`
    /// and stages per-layer K/V into `DFlash2GpuState`'s preallocated device buffers (never writing
    /// past `block_size` scratch bounds or launching mismatched `[k, n]` vs `[n, k]` GEMMs).
    pub fn ingest_context_gpu(&mut self, taps_rows: &[f32], num_rows: usize) -> Result<()> {
        let Some(gpu) = self.gpu.clone() else {
            return self.ingest_context_cpu(taps_rows, num_rows);
        };
        let _dev_guard = grim_backend_rocm::DeviceGuard::set(gpu.device.ordinal() as i32);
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
                grim_backend_rocm::kernels::dflash2::upload_bytes_to_ptr(tap_ptr, tap_bytes)
                    .map_err(grim_core::Error::Tensor)?;
            }
            let c_i = chunk_rows as i32;
            if let (Some(fc_ptr), Some(sc_fc)) = (
                gpu.fc.device_ptr(),
                gpu.q8_row_scales.get("fc").and_then(|s| s.device_ptr()),
            ) {
                launch_dflash2_linear_gemm(dev, gpu.as_ref(), "fc", tap_ptr, fc_ptr, sc_fc, h_ptr, c_i, in_i, h_i, gpu.stream)?;
            }
            if let Some(hn_ptr) = gpu.hidden_norm.device_ptr() {
                grim_backend_rocm::kernels::dflash2::launch_dflash2_rmsnorm_on_stream(
                    dev, h_ptr, hn_ptr, h_ptr, c_i, h_i, self.cfg.rms_norm_eps, sc,
                )
                .map_err(grim_core::Error::Tensor)?;
            }
            for (l, lw) in gpu.layers.iter().enumerate() {
                let sk_ptr = gpu.staged_k[l].device_ptr().unwrap_or(0);
                let sv_ptr = gpu.staged_v[l].device_ptr().unwrap_or(0);
                if let (Some(kp), Some(sc_k)) = (
                    lw.k_proj.device_ptr(),
                    gpu.q8_row_scales.get(&format!("l{l}.k_proj")).and_then(|s| s.device_ptr()),
                ) {
                    launch_dflash2_linear_gemm(dev, gpu.as_ref(), &format!("l{l}.k_proj"), h_ptr, kp, sc_k, sk_ptr, c_i, h_i, kv_dim, gpu.stream)?;
                }
                if let (Some(vp), Some(sc_v)) = (
                    lw.v_proj.device_ptr(),
                    gpu.q8_row_scales.get(&format!("l{l}.v_proj")).and_then(|s| s.device_ptr()),
                ) {
                    launch_dflash2_linear_gemm(dev, gpu.as_ref(), &format!("l{l}.v_proj"), h_ptr, vp, sc_v, sv_ptr, c_i, h_i, kv_dim, gpu.stream)?;
                }
                if let Some(kn) = lw.k_norm.device_ptr() {
                    grim_backend_rocm::kernels::dflash2::launch_dflash2_rmsnorm_on_stream(
                        dev, sk_ptr, kn, sk_ptr, c_i * nkvh_i, hd_i, self.cfg.rms_norm_eps, sc,
                    )
                    .map_err(grim_core::Error::Tensor)?;
                }
            }
            // Apply NeoX half-split RoPE at ingest time using each row's true absolute position.
            let pos_base = (self.paged_kv.live_tokens + self.paged_kv.staged_tokens) as i32;
            let pos_bytes: Vec<u8> = (0..c_i).flat_map(|i| (pos_base + i).to_le_bytes()).collect();
            let slot_pos_ptr = gpu.scratch_slot_pos.device_ptr().unwrap_or(0);
            if slot_pos_ptr != 0 {
                grim_backend_rocm::kernels::dflash2::upload_bytes_to_ptr(slot_pos_ptr, &pos_bytes)
                    .map_err(grim_core::Error::Tensor)?;
                for l in 0..gpu.layers.len() {
                    let sk_ptr = gpu.staged_k[l].device_ptr().unwrap_or(0);
                    grim_backend_rocm::kernels::dflash2::launch_dflash2_slot_rope_on_stream(
                        dev, sk_ptr, slot_pos_ptr, sk_ptr, c_i, nkvh_i, hd_i, self.cfg.rope_theta, sc,
                    )
                    .map_err(grim_core::Error::Tensor)?;
                }
            }
            self.paged_kv.stage(chunk_rows);
            offset += chunk_rows;
            // For multi-chunk prefill, commit intermediate chunks into live_k/v before overwriting staged_k/v.
            if offset < num_rows {
                self.commit_gpu(chunk_rows)?;
            }
        }
        Ok(())
    }

    /// Gather DFlash2 taps directly on GPU (`[rows, hidden] x4 -> [rows, 4*hidden]`) and ingest them.
    /// `tap_ptrs` are device pointers for taps 0..3 in DFlash2 order.
    pub fn ingest_context_gpu_from_device_taps(
        &mut self,
        device: &grim_backend_rocm::RocmDevice,
        tap_ptrs: [u64; 4],
        num_rows: usize,
        row_offset: usize,
    ) -> Result<()> {
        if num_rows == 0 {
            return Ok(());
        }
        let _dev_guard = grim_backend_rocm::DeviceGuard::set(device.ordinal() as i32);
        let gpu = self.ensure_gpu_state(device)?;
        let h_dim = self.cfg.hidden_size;
        let in_dim = self.cfg.n_taps * h_dim;
        let blk_cap = self.cfg.block_size.max(1);
        let dev = gpu.device.as_ref();
        let sc = gpu.stream.cast();
        let h_ptr = gpu.scratch_h.device_ptr().unwrap_or(0);
        let tap_ptr = gpu.scratch_taps.device_ptr().unwrap_or(0);
        let in_i = in_dim as i32;
        let kv_dim = (self.cfg.num_kv_heads * self.cfg.head_dim) as i32;
        let nkvh_i = self.cfg.num_kv_heads as i32;
        let hd_i = self.cfg.head_dim as i32;
        let h_i = h_dim as i32;
        let mut offset = 0usize;
        while offset < num_rows {
            let chunk_rows = (num_rows - offset).min(blk_cap);
            let src_row = row_offset + offset;
            let c_i = chunk_rows as i32;
            let row_off_bytes = (src_row * h_dim * 4) as u64;
            grim_backend_rocm::kernels::dflash2::launch_dflash2_gather_taps_on_stream(
                dev,
                tap_ptrs[0] + row_off_bytes,
                tap_ptrs[1] + row_off_bytes,
                tap_ptrs[2] + row_off_bytes,
                tap_ptrs[3] + row_off_bytes,
                tap_ptr,
                c_i,
                h_i,
                sc,
            )
            .map_err(grim_core::Error::Tensor)?;
            if let (Some(fc_ptr), Some(sc_fc)) = (
                gpu.fc.device_ptr(),
                gpu.q8_row_scales.get("fc").and_then(|s| s.device_ptr()),
            ) {
                launch_dflash2_linear_gemm(dev, gpu.as_ref(), "fc", tap_ptr, fc_ptr, sc_fc, h_ptr, c_i, in_i, h_i, gpu.stream)?;
            }
            if let Some(hn_ptr) = gpu.hidden_norm.device_ptr() {
                grim_backend_rocm::kernels::dflash2::launch_dflash2_rmsnorm_on_stream(
                    dev, h_ptr, hn_ptr, h_ptr, c_i, h_i, self.cfg.rms_norm_eps, sc,
                )
                .map_err(grim_core::Error::Tensor)?;
            }
            for (l, lw) in gpu.layers.iter().enumerate() {
                let sk_ptr = gpu.staged_k[l].device_ptr().unwrap_or(0);
                let sv_ptr = gpu.staged_v[l].device_ptr().unwrap_or(0);
                if let (Some(kp), Some(sc_k)) = (
                    lw.k_proj.device_ptr(),
                    gpu.q8_row_scales.get(&format!("l{l}.k_proj")).and_then(|s| s.device_ptr()),
                ) {
                    launch_dflash2_linear_gemm(dev, gpu.as_ref(), &format!("l{l}.k_proj"), h_ptr, kp, sc_k, sk_ptr, c_i, h_i, kv_dim, gpu.stream)?;
                }
                if let (Some(vp), Some(sc_v)) = (
                    lw.v_proj.device_ptr(),
                    gpu.q8_row_scales.get(&format!("l{l}.v_proj")).and_then(|s| s.device_ptr()),
                ) {
                    launch_dflash2_linear_gemm(dev, gpu.as_ref(), &format!("l{l}.v_proj"), h_ptr, vp, sc_v, sv_ptr, c_i, h_i, kv_dim, gpu.stream)?;
                }
                if let Some(kn) = lw.k_norm.device_ptr() {
                    grim_backend_rocm::kernels::dflash2::launch_dflash2_rmsnorm_on_stream(
                        dev, sk_ptr, kn, sk_ptr, c_i * nkvh_i, hd_i, self.cfg.rms_norm_eps, sc,
                    )
                    .map_err(grim_core::Error::Tensor)?;
                }
            }
            let pos_base = (self.paged_kv.live_tokens + self.paged_kv.staged_tokens) as i32;
            let pos_bytes: Vec<u8> = (0..c_i).flat_map(|i| (pos_base + i).to_le_bytes()).collect();
            let slot_pos_ptr = gpu.scratch_slot_pos.device_ptr().unwrap_or(0);
            if slot_pos_ptr != 0 {
                grim_backend_rocm::kernels::dflash2::upload_bytes_to_ptr(slot_pos_ptr, &pos_bytes)
                    .map_err(grim_core::Error::Tensor)?;
                for l in 0..gpu.layers.len() {
                    let sk_ptr = gpu.staged_k[l].device_ptr().unwrap_or(0);
                    grim_backend_rocm::kernels::dflash2::launch_dflash2_slot_rope_on_stream(
                        dev, sk_ptr, slot_pos_ptr, sk_ptr, c_i, nkvh_i, hd_i, self.cfg.rope_theta, sc,
                    )
                    .map_err(grim_core::Error::Tensor)?;
                }
            }
            self.paged_kv.stage(chunk_rows);
            offset += chunk_rows;
            if offset < num_rows {
                self.commit_gpu(chunk_rows)?;
            }
        }
        Ok(())
    }

    /// Publish `accepted` staged rows from `gpu.staged_k/v` into `gpu.live_k/v` via D2D copy
    /// on `gpu.stream`, then advance `self.paged_kv`.
    pub fn commit_gpu(&mut self, accepted: usize) -> Result<()> {
        let pub_n = accepted.min(self.paged_kv.staged_tokens);
        if pub_n > 0 {
            if let Some(gpu) = &self.gpu {
                let _dev_guard = grim_backend_rocm::DeviceGuard::set(gpu.device.ordinal() as i32);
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
                    grim_backend_rocm::kernels::dflash2::copy_d2d_bytes_on_stream(
                        lk_ptr + dst_off, sk_ptr, bytes1, sc,
                    )
                    .map_err(grim_core::Error::Tensor)?;
                    grim_backend_rocm::kernels::dflash2::copy_d2d_bytes_on_stream(
                        lv_ptr + dst_off, sv_ptr, bytes1, sc,
                    )
                    .map_err(grim_core::Error::Tensor)?;
                    if pub_n > first_chunk {
                        let bytes2 = (pub_n - first_chunk) * row_bytes;
                        grim_backend_rocm::kernels::dflash2::copy_d2d_bytes_on_stream(
                            lk_ptr, sk_ptr + bytes1 as u64, bytes2, sc,
                        )
                        .map_err(grim_core::Error::Tensor)?;
                        grim_backend_rocm::kernels::dflash2::copy_d2d_bytes_on_stream(
                            lv_ptr, sv_ptr + bytes1 as u64, bytes2, sc,
                        )
                        .map_err(grim_core::Error::Tensor)?;
                    }
                }
            }
        }
        self.paged_kv.commit(accepted);
        Ok(())
    }

    /// Load a W4 packed binary container (v1).
    /// Format: magic[8]="GRIMD4PK" | version:u32 | toc_len:u64 | toc_json bytes | blob bytes...
    ///
    /// When the TOC contains packed tensor payloads (`dtype:"w4"` or `dtype:"f32"` with
    /// shape metadata), they are loaded directly (no safetensors fallback for packed tensors).
    /// Legacy manifest-only packs (`source` + opaque `bytes` entries) fall back to `source`.
    pub fn from_w4pack_path(path: &str) -> Result<Self> {
        let (v, blobs) = Self::read_w4pack_payloads(path)?;
        let has_packed_tensors = v
            .get("tensors")
            .and_then(|x| x.as_array())
            .map(|arr| {
                arr.iter().any(|t| {
                    matches!(
                        t.get("dtype").and_then(|x| x.as_str()),
                        Some("w4") | Some("f32") | Some("q8_row")
                    )
                })
            })
            .unwrap_or(false);

        if has_packed_tensors {
            return Self::from_w4pack_packed(path, &v, &blobs);
        }

        let src = v.get("source").and_then(|x| x.as_str()).ok_or_else(|| {
            grim_core::Error::Config(format!("w4pack missing source: {path}"))
        })?;
        Self::from_safetensors_path(src)
    }

    fn from_w4pack_packed(
        path: &str,
        toc: &serde_json::Value,
        blobs: &std::collections::HashMap<String, Vec<u8>>,
    ) -> Result<Self> {
        let cfg_val = toc.get("config").ok_or_else(|| {
            grim_core::Error::Config(format!("packed w4pack missing config: {path}"))
        })?;
        let cfg = DFlash2Config::from_hf(cfg_val)?;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;

        let get_f32 = |name: &str| -> Result<Vec<f32>> {
            let b = blobs.get(name).ok_or_else(|| {
                grim_core::Error::Config(format!("packed w4pack missing f32 tensor {name}: {path}"))
            })?;
            if b.len() % 4 != 0 {
                return Err(grim_core::Error::Config(format!(
                    "packed w4pack tensor {name} has invalid f32 byte len {}",
                    b.len()
                )));
            }
            Ok(b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            layers.push(DFlash2LayerWeights {
                attn_norm: get_f32(&format!("layers.{i}.attention_norm.weight"))?,
                attn_conv_proj: Vec::new(),
                attn_conv_base: get_f32(&format!("layers.{i}.attention_conv.base_kernel"))?,
                q_proj: Vec::new(),
                k_proj: Vec::new(),
                v_proj: Vec::new(),
                o_proj: Vec::new(),
                q_norm: get_f32(&format!("layers.{i}.attention.q_norm.weight"))?,
                k_norm: get_f32(&format!("layers.{i}.attention.k_norm.weight"))?,
                ffn_norm: get_f32(&format!("layers.{i}.ffn_norm.weight"))?,
                ffn_conv_proj: Vec::new(),
                ffn_conv_base: get_f32(&format!("layers.{i}.ffn_conv.base_kernel"))?,
                gate_proj: Vec::new(),
                up_proj: Vec::new(),
                down_proj: Vec::new(),
            });
        }

        let weights = DFlash2Weights {
            fc: Vec::new(),
            hidden_norm: get_f32("hidden_norm.weight")?,
            norm: get_f32("norm.weight")?,
            selector_hidden: Vec::new(),
            selector_prev: get_f32("candidate_selector.predecessor_codebook")?,
            selector_next: get_f32("candidate_selector.successor_codebook")?,
            layers,
        };

        let mut packed_w4 = std::collections::HashMap::new();
        let mut packed_w4_row_scales = std::collections::HashMap::new();
        if let Some(arr) = toc.get("tensors").and_then(|x| x.as_array()) {
            for t in arr {
                let dtype = t.get("dtype").and_then(|x| x.as_str()).unwrap_or("");
                if dtype != "w4" {
                    continue;
                }
                let name = t.get("name").and_then(|x| x.as_str()).unwrap_or_default().to_string();
                let rows = t.get("rows").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                let cols = t.get("cols").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                let scale = t.get("scale").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
                let layout = t.get("layout").and_then(|x| x.as_str()).unwrap_or("");
                if layout != "nk_nibble_u8" {
                    return Err(grim_core::Error::Config(format!(
                        "packed w4pack tensor {name} has unsupported layout {layout}: {path}"
                    )));
                }
                let b = blobs.get(&name).ok_or_else(|| {
                    grim_core::Error::Config(format!("packed w4pack missing blob for {name}: {path}"))
                })?;
                let expected = rows * cols / 2;
                if b.len() != expected {
                    return Err(grim_core::Error::Config(format!(
                        "packed w4pack tensor {name} byte len {} != expected {expected} ({rows}x{cols}/2)",
                        b.len()
                    )));
                }
                if let Some(rs_name) = t.get("row_scales").and_then(|x| x.as_str()) {
                    if let Ok(rs_vals) = get_f32(rs_name) {
                        if rs_vals.len() == rows || (cols % 32 == 0 && rs_vals.len() == rows * (cols / 32)) {
                            packed_w4_row_scales.insert(name.clone(), rs_vals);
                        }
                    }
                }
                packed_w4.insert(name, (b.clone(), scale, rows, cols));
            }
        }
        if packed_w4.is_empty() {
            return Err(grim_core::Error::Config(format!(
                "packed w4pack has no w4 tensor payloads: {path}"
            )));
        }

        Ok(Self {
            paged_kv: PagedDrafterKv::new_with_storage(64, cfg.window_size, cfg.num_layers, kv_dim),
            cfg,
            weights_path: path.to_string(),
            verified_tensor_count: packed_w4.len(),
            weights: Some(std::sync::Arc::new(weights)),
            gpu: None,
            mask_row_gpu_ready: false,
            packed_w4: Some(packed_w4),
            packed_w4_row_scales: if packed_w4_row_scales.is_empty() {
                None
            } else {
                Some(packed_w4_row_scales)
            },
        })
    }

    /// Read .w4pack container and return (toc_json, payload_map).
    pub fn read_w4pack_payloads(path: &str) -> Result<(serde_json::Value, std::collections::HashMap<String, Vec<u8>>)> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(path).map_err(|e| {
            grim_core::Error::Config(format!("failed to open DFlash2 w4pack {path}: {e}"))
        })?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).map_err(|e| grim_core::Error::Config(format!("read w4pack magic: {e}")))?;
        if &magic != b"GRIMD4PK" {
            return Err(grim_core::Error::Config(format!("invalid w4pack magic in {path}")));
        }
        let mut vbuf = [0u8; 4];
        f.read_exact(&mut vbuf).map_err(|e| grim_core::Error::Config(format!("read w4pack version: {e}")))?;
        let version = u32::from_le_bytes(vbuf);
        if version != 1 {
            return Err(grim_core::Error::Config(format!("unsupported w4pack version {version} in {path}")));
        }
        let mut lbuf = [0u8; 8];
        f.read_exact(&mut lbuf).map_err(|e| grim_core::Error::Config(format!("read w4pack toc len: {e}")))?;
        let toc_len = u64::from_le_bytes(lbuf) as usize;
        let mut toc = vec![0u8; toc_len];
        f.read_exact(&mut toc).map_err(|e| grim_core::Error::Config(format!("read w4pack toc: {e}")))?;
        let v: serde_json::Value = serde_json::from_slice(&toc).map_err(|e| {
            grim_core::Error::Config(format!("invalid w4pack toc json {path}: {e}"))
        })?;
        let blob_base = 8u64 + 4 + 8 + toc_len as u64;
        let mut out = std::collections::HashMap::new();
        if let Some(arr) = v.get("tensors").and_then(|x| x.as_array()) {
            for t in arr {
                let name = t.get("name").and_then(|x| x.as_str()).unwrap_or_default().to_string();
                let off = t.get("offset").and_then(|x| x.as_u64()).unwrap_or(0);
                let len = t.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                if name.is_empty() || len == 0 { continue; }
                f.seek(SeekFrom::Start(blob_base + off)).map_err(|e| grim_core::Error::Config(format!("seek w4pack blob: {e}")))?;
                let mut buf = vec![0u8; len];
                f.read_exact(&mut buf).map_err(|e| grim_core::Error::Config(format!("read w4pack blob {name}: {e}")))?;
                out.insert(name, buf);
            }
        }
        Ok((v, out))
    }

    /// Load DFlash2/DSpark-style weights from GGUF (Q8_0/Q4K etc.) by tensor name.
    pub fn from_gguf_path(path: &str) -> Result<Self> {
        // Minimal GGUF path: reuse safetensors loader if a sibling safetensors exists,
        // otherwise report unsupported GGUF tensor mapping.
        let p = std::path::Path::new(path);
        if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
            let sib = p.with_file_name("dflash2.safetensors");
            if sib.exists() {
                return Self::from_safetensors_path(&sib.to_string_lossy());
            }
            let _ = stem;
        }
        Err(grim_core::Error::Config(format!(
            "DFlash2 GGUF loader not wired for tensor mapping: {path} (use dflash2.safetensors or .w4pack manifest)"
        )))
    }

    /// Write a v1 .w4pack container with TOC JSON and optional blob bytes.
    pub fn write_w4pack(path: &str, source: &str, blobs: &[(&str, &[u8])]) -> Result<()> {
        use std::io::Write;
        let mut toc = serde_json::json!({
            "format":"grim-dflash2-w4pack-v1",
            "source": source,
            "tensors": [],
        });
        let mut blob_bytes: Vec<u8> = Vec::new();
        if let Some(arr) = toc.get_mut("tensors").and_then(|v| v.as_array_mut()) {
            for (name, bytes) in blobs {
                let off = blob_bytes.len();
                blob_bytes.extend_from_slice(bytes);
                arr.push(serde_json::json!({"name": name, "offset": off, "len": bytes.len(), "dtype":"bytes"}));
            }
        }
        let toc_bytes = serde_json::to_vec(&toc).map_err(|e| grim_core::Error::Config(format!("w4pack toc: {e}")))?;
        let mut f = std::fs::File::create(path).map_err(|e| grim_core::Error::Config(format!("create w4pack {path}: {e}")))?;
        f.write_all(b"GRIMD4PK").map_err(|e| grim_core::Error::Config(format!("write w4pack magic: {e}")))?;
        f.write_all(&1u32.to_le_bytes()).map_err(|e| grim_core::Error::Config(format!("write w4pack version: {e}")))?;
        f.write_all(&(toc_bytes.len() as u64).to_le_bytes()).map_err(|e| grim_core::Error::Config(format!("write w4pack toc len: {e}")))?;
        f.write_all(&toc_bytes).map_err(|e| grim_core::Error::Config(format!("write w4pack toc: {e}")))?;
        f.write_all(&blob_bytes).map_err(|e| grim_core::Error::Config(format!("write w4pack blobs: {e}")))?;
        Ok(())
    }

    /// Pack an f32 [rows_n, cols_k] row-major matrix into W4 nibbles for the
    /// `grim_dflash2_w4_*_nk_row8_f32` kernel layout: `[n, k/2]` bytes, low nibble = even k.
    pub fn pack_w4_nk_nibbles(data: &[f32], rows_n: usize, cols_k: usize) -> Result<(Vec<u8>, f32)> {
        if cols_k % 2 != 0 {
            return Err(grim_core::Error::Config(format!(
                "W4 pack requires even cols_k, got {cols_k}"
            )));
        }
        if data.len() != rows_n * cols_k {
            return Err(grim_core::Error::Config(format!(
                "W4 pack shape mismatch: data len {} != {}x{}",
                data.len(), rows_n, cols_k
            )));
        }
        let max_abs = data.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
        let inv = 1.0 / scale;
        let k_pairs = cols_k / 2;
        let mut out = vec![0u8; rows_n * k_pairs];
        for n in 0..rows_n {
            for p in 0..k_pairs {
                let i0 = p * 2;
                let i1 = i0 + 1;
                let v0 = (data[n * cols_k + i0] * inv).round().clamp(-8.0, 7.0) as i32;
                let v1 = (data[n * cols_k + i1] * inv).round().clamp(-8.0, 7.0) as i32;
                let lo = ((v0 + 8) as u8) & 0x0F;
                let hi = ((v1 + 8) as u8) & 0x0F;
                out[n * k_pairs + p] = lo | (hi << 4);
            }
        }
        Ok((out, scale))
    }

    /// Per-output-row symmetric W4 packing matching `grim_dflash2_w4_ghostraven_per_row_nk_row8_f32`.
    pub fn pack_w4_nk_nibbles_per_row(
        data: &[f32],
        rows_n: usize,
        cols_k: usize,
    ) -> Result<(Vec<u8>, Vec<f32>)> {
        if cols_k % 2 != 0 {
            return Err(grim_core::Error::Config(format!(
                "W4 pack requires even cols_k, got {cols_k}"
            )));
        }
        if data.len() != rows_n * cols_k {
            return Err(grim_core::Error::Config(format!(
                "W4 pack shape mismatch: data len {} != {}x{}",
                data.len(), rows_n, cols_k
            )));
        }
        let k_pairs = cols_k / 2;
        let mut out = vec![0u8; rows_n * k_pairs];
        let mut row_scales = Vec::with_capacity(rows_n);
        for n in 0..rows_n {
            let row = &data[n * cols_k..(n + 1) * cols_k];
            let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
            let inv = 1.0 / scale;
            row_scales.push(scale);
            for p in 0..k_pairs {
                let i0 = p * 2;
                let i1 = i0 + 1;
                let v0 = (row[i0] * inv).round().clamp(-8.0, 7.0) as i32;
                let v1 = (row[i1] * inv).round().clamp(-8.0, 7.0) as i32;
                let lo = ((v0 + 8) as u8) & 0x0F;
                let hi = ((v1 + 8) as u8) & 0x0F;
                out[n * k_pairs + p] = lo | (hi << 4);
            }
        }
        Ok((out, row_scales))
    }

    /// Per-group-32 symmetric W4 packing matching `grim_dflash2_w4_ghostraven_g32_nk_row8_f32`.
    pub fn pack_w4_nk_nibbles_g32(
        data: &[f32],
        rows_n: usize,
        cols_k: usize,
    ) -> Result<(Vec<u8>, Vec<f32>)> {
        if cols_k % 32 != 0 {
            return Err(grim_core::Error::Config(format!(
                "W4 g32 pack requires cols_k % 32 == 0, got {cols_k}"
            )));
        }
        if data.len() != rows_n * cols_k {
            return Err(grim_core::Error::Config(format!(
                "W4 g32 pack shape mismatch: data len {} != {}x{}",
                data.len(), rows_n, cols_k
            )));
        }
        let k_pairs = cols_k / 2;
        let n_groups = cols_k / 32;
        let mut out = vec![0u8; rows_n * k_pairs];
        let mut group_scales = Vec::with_capacity(rows_n * n_groups);
        for n in 0..rows_n {
            let row = &data[n * cols_k..(n + 1) * cols_k];
            for g in 0..n_groups {
                let chunk = &row[g * 32..(g + 1) * 32];
                let max_abs = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
                let inv = 1.0 / scale;
                group_scales.push(scale);
                for p in 0..16 {
                    let i0 = p * 2;
                    let i1 = i0 + 1;
                    let v0 = (chunk[i0] * inv).round().clamp(-8.0, 7.0) as i32;
                    let v1 = (chunk[i1] * inv).round().clamp(-8.0, 7.0) as i32;
                    let lo = ((v0 + 8) as u8) & 0x0F;
                    let hi = ((v1 + 8) as u8) & 0x0F;
                    out[n * k_pairs + g * 16 + p] = lo | (hi << 4);
                }
            }
        }
        Ok((out, group_scales))
    }

    /// Write a packed `.w4pack` containing f32 tensors (norms/biases/codebooks/config)
    /// and W4-packed projection tensors that can be loaded directly by `from_w4pack_path`.
    pub fn write_w4pack_packed(
        path: &str,
        cfg: &DFlash2Config,
        weights: &DFlash2Weights,
    ) -> Result<()> {
        use std::io::Write;
        let config_json = serde_json::json!({
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "num_attention_heads": cfg.num_heads,
            "num_key_value_heads": cfg.num_kv_heads,
            "head_dim": cfg.head_dim,
            "num_hidden_layers": cfg.num_layers,
            "intermediate_size": cfg.intermediate_size,
            "rms_norm_eps": cfg.rms_norm_eps,
            "rope_theta": cfg.rope_theta,
            "sliding_window": cfg.window_size,
            "dflash_config": {
                "block_size": cfg.block_size,
                "conv_kernel_size": cfg.conv_kernel_size,
                "conv_group_size": cfg.conv_group_size,
                "selector_rank": cfg.selector_rank,
                "selector_top_k": cfg.selector_topk,
                "target_layer_ids": cfg.target_layer_ids,
                "mask_token_id": cfg.mask_token_id,
                "final_logit_softcapping": cfg.softcap,
                "scoring_layer": cfg.scoring_layer,
            }
        });
        let mut toc = serde_json::json!({
            "format": "grim-dflash2-w4pack-v1",
            "config": config_json,
            "tensors": [],
        });
        let mut blob_bytes: Vec<u8> = Vec::new();

        let h = cfg.hidden_size;
        let kv = cfg.num_kv_heads * cfg.head_dim;
        let q = cfg.num_heads * cfg.head_dim;
        let ff = cfg.intermediate_size;
        let coef = cfg.conv_coef_dim();

        fn push_f32(name: &str, data: &[f32], rows: usize, cols: usize, toc: &mut serde_json::Value, blob_bytes: &mut Vec<u8>) {
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for v in data { bytes.extend_from_slice(&v.to_le_bytes()); }
            let off = blob_bytes.len();
            blob_bytes.extend_from_slice(&bytes);
            if let Some(arr) = toc.get_mut("tensors").and_then(|v| v.as_array_mut()) {
                arr.push(serde_json::json!({"name":name,"dtype":"f32","rows":rows,"cols":cols,"offset":off,"len":bytes.len()}));
            }
        }
        fn push_w4(name: &str, data: &[f32], rows: usize, cols: usize, toc: &mut serde_json::Value, blob_bytes: &mut Vec<u8>) -> Result<()> {
            let (packed, scales) = if cols % 32 == 0 {
                DFlash2Model::pack_w4_nk_nibbles_g32(data, rows, cols)?
            } else {
                DFlash2Model::pack_w4_nk_nibbles_per_row(data, rows, cols)?
            };
            let max_scale = scales.iter().copied().fold(0.0f32, f32::max);
            let off = blob_bytes.len();
            blob_bytes.extend_from_slice(&packed);
            let rs_name = format!("{name}.row_scales");
            push_f32(&rs_name, &scales, 1, scales.len(), toc, blob_bytes);
            if let Some(arr) = toc.get_mut("tensors").and_then(|v| v.as_array_mut()) {
                arr.push(serde_json::json!({"name":name,"dtype":"w4","layout":"nk_nibble_u8","rows":rows,"cols":cols,"scale":max_scale,"row_scales":rs_name,"offset":off,"len":packed.len()}));
            }
            Ok(())
        }

        push_f32("hidden_norm.weight", &weights.hidden_norm, 1, h, &mut toc, &mut blob_bytes);
        push_f32("norm.weight", &weights.norm, 1, h, &mut toc, &mut blob_bytes);
        push_f32("candidate_selector.predecessor_codebook", &weights.selector_prev, cfg.vocab_size, cfg.selector_rank, &mut toc, &mut blob_bytes);
        push_f32("candidate_selector.successor_codebook", &weights.selector_next, cfg.vocab_size, cfg.selector_rank, &mut toc, &mut blob_bytes);

        // selector_hidden + fc as W4 projections
        push_w4("candidate_selector.hidden_projection.weight", &weights.selector_hidden, cfg.selector_rank, h, &mut toc, &mut blob_bytes)?;
        push_w4("fc.weight", &weights.fc, h, cfg.n_taps * h, &mut toc, &mut blob_bytes)?;

        for (i, lw) in weights.layers.iter().enumerate() {
            push_f32(&format!("layers.{i}.attention_norm.weight"), &lw.attn_norm, 1, h, &mut toc, &mut blob_bytes);
            push_f32(&format!("layers.{i}.attention_conv.base_kernel"), &lw.attn_conv_base, 1, lw.attn_conv_base.len(), &mut toc, &mut blob_bytes);
            push_w4(&format!("layers.{i}.attention_conv.projected_kernel.weight"), &lw.attn_conv_proj, coef, h, &mut toc, &mut blob_bytes)?;
            push_w4(&format!("layers.{i}.attention.q_proj.weight"), &lw.q_proj, q, h, &mut toc, &mut blob_bytes)?;
            push_w4(&format!("layers.{i}.attention.k_proj.weight"), &lw.k_proj, kv, h, &mut toc, &mut blob_bytes)?;
            push_w4(&format!("layers.{i}.attention.v_proj.weight"), &lw.v_proj, kv, h, &mut toc, &mut blob_bytes)?;
            push_w4(&format!("layers.{i}.attention.o_proj.weight"), &lw.o_proj, h, q, &mut toc, &mut blob_bytes)?;
            push_f32(&format!("layers.{i}.attention.q_norm.weight"), &lw.q_norm, 1, lw.q_norm.len(), &mut toc, &mut blob_bytes);
            push_f32(&format!("layers.{i}.attention.k_norm.weight"), &lw.k_norm, 1, lw.k_norm.len(), &mut toc, &mut blob_bytes);
            push_f32(&format!("layers.{i}.ffn_norm.weight"), &lw.ffn_norm, 1, h, &mut toc, &mut blob_bytes);
            push_f32(&format!("layers.{i}.ffn_conv.base_kernel"), &lw.ffn_conv_base, 1, lw.ffn_conv_base.len(), &mut toc, &mut blob_bytes);
            push_w4(&format!("layers.{i}.ffn_conv.projected_kernel.weight"), &lw.ffn_conv_proj, coef, h, &mut toc, &mut blob_bytes)?;
            push_w4(&format!("layers.{i}.mlp.gate_proj.weight"), &lw.gate_proj, ff, h, &mut toc, &mut blob_bytes)?;
            push_w4(&format!("layers.{i}.mlp.up_proj.weight"), &lw.up_proj, ff, h, &mut toc, &mut blob_bytes)?;
            push_w4(&format!("layers.{i}.mlp.down_proj.weight"), &lw.down_proj, h, ff, &mut toc, &mut blob_bytes)?;
        }

        let toc_bytes = serde_json::to_vec(&toc).map_err(|e| grim_core::Error::Config(format!("w4pack toc: {e}")))?;
        let mut f = std::fs::File::create(path).map_err(|e| grim_core::Error::Config(format!("create w4pack {path}: {e}")))?;
        f.write_all(b"GRIMD4PK").map_err(|e| grim_core::Error::Config(format!("write w4pack magic: {e}")))?;
        f.write_all(&1u32.to_le_bytes()).map_err(|e| grim_core::Error::Config(format!("write w4pack version: {e}")))?;
        f.write_all(&(toc_bytes.len() as u64).to_le_bytes()).map_err(|e| grim_core::Error::Config(format!("write w4pack toc len: {e}")))?;
        f.write_all(&toc_bytes).map_err(|e| grim_core::Error::Config(format!("write w4pack toc: {e}")))?;
        f.write_all(&blob_bytes).map_err(|e| grim_core::Error::Config(format!("write w4pack blobs: {e}")))?;
        Ok(())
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
    /// `c = hidden_norm(fc(taps))`, then per-layer `k = RoPE(k_norm(k_proj(c)), pos0+i)` and `v = v_proj(c)`,
    /// staged into `self.paged_kv` (post-RoPE keys). Caller commits accepted rows only.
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
        let pos_base = self.paged_kv.live_tokens + self.paged_kv.staged_tokens;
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
                apply_rope_in_place(
                    &mut k_row,
                    pos_base + r,
                    self.cfg.num_kv_heads,
                    self.cfg.head_dim,
                    self.cfg.rope_theta,
                );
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
        let _dev_guard = grim_backend_rocm::DeviceGuard::set(gpu.device.ordinal() as i32);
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
        let blk = self.cfg.block_size.max(1);
        let decision_ptr = gpu.scratch_sel_decision.device_ptr().unwrap_or(0);
        let anchor_ptr = gpu.scratch_sel_anchor.device_ptr().unwrap_or(0);
        grim_backend_rocm::kernels::dflash2::upload_bytes_async_on_stream(
            &gpu.device, cand_ptr, &cand_bytes, gpu.stream.cast(),
        )
        .map_err(grim_core::Error::Tensor)?;
        grim_backend_rocm::kernels::dflash2::upload_bytes_async_on_stream(
            &gpu.device, unary_ptr, unary_bytes, gpu.stream.cast(),
        )
        .map_err(grim_core::Error::Tensor)?;
        grim_backend_rocm::kernels::dflash2::upload_bytes_async_on_stream(
            &gpu.device, hp_ptr, hp_bytes, gpu.stream.cast(),
        )
        .map_err(grim_core::Error::Tensor)?;
        grim_backend_rocm::kernels::dflash2::upload_bytes_async_on_stream(
            &gpu.device,
            anchor_ptr,
            &anchor.to_le_bytes(),
            gpu.stream.cast(),
        )
        .map_err(grim_core::Error::Tensor)?;
        let dev = gpu.device.as_ref();
        self.gpu_select_on_stream(
            dev,
            cand_ptr,
            unary_ptr,
            hp_ptr,
            decision_ptr,
            decision_ptr + (blk * 4) as u64,
            anchor_ptr,
            steps,
            topk,
            gpu.stream,
        )?;
        self.read_packed_decision(steps)
    }

    /// GPU top16 + selector path: logits on GPU, only 56-byte D2H (ids+conf for 7 steps).
    #[allow(clippy::too_many_arguments)]
    pub fn select_block_gpu_from_logits(
        &mut self,
        logits_ptr: u64,
        hidden_rows: &[f32],
        hidden_dev_ptr: u64,
        steps: usize,
        topk: usize,
        anchor: u32,
        row_stride: usize,
        valid_vocab: usize,
    ) -> Result<Vec<(u32, f32)>> {
        let Some(gpu) = self.gpu.clone() else {
            return Ok(Vec::new());
        };
        let _dev_guard = grim_backend_rocm::DeviceGuard::set(gpu.device.ordinal() as i32);
        let valid_vocab = valid_vocab.min(row_stride).min(self.cfg.vocab_size);
        let k_eff = topk.min(self.cfg.selector_topk).min(16).min(valid_vocab);
        if steps == 0 || k_eff == 0 || valid_vocab == 0 || steps > self.cfg.block_size.max(1) {
            return Ok(Vec::new());
        }
        let rank = self.cfg.selector_rank;
        let h_dim = self.cfg.hidden_size;
        if hidden_dev_ptr == 0 && hidden_rows.len() < steps * h_dim {
            return Err(grim_core::Error::Config(format!(
                "DFlash2 select_block_gpu_from_logits: hidden_rows len {} < {}",
                hidden_rows.len(),
                steps * h_dim
            )));
        }
        let sc = gpu.stream.cast();
        let dev = gpu.device.as_ref();
        let cand_ptr = gpu.scratch_sel_cand.device_ptr().unwrap_or(0);
        let unary_ptr = gpu.scratch_sel_unary.device_ptr().unwrap_or(0);
        let hp_ptr = gpu.scratch_sel_hp.device_ptr().unwrap_or(0);
        let blk = self.cfg.block_size.max(1);
        let decision_ptr = gpu.scratch_sel_decision.device_ptr().unwrap_or(0);
        let anchor_ptr = gpu.scratch_sel_anchor.device_ptr().unwrap_or(0);
        grim_backend_rocm::kernels::dflash2::upload_bytes_async_on_stream(
            &gpu.device,
            anchor_ptr,
            &anchor.to_le_bytes(),
            sc,
        )
        .map_err(grim_core::Error::Tensor)?;
        // Copy logits into persistent `tail_logits_buf` so the captured graph address stays fixed.
        let need_elems = steps * row_stride;
        let tail_logits_ptr = {
            let mut guard = gpu.tail_logits_buf.lock().unwrap_or_else(|e| e.into_inner());
            let realloc = match guard.as_ref() {
                Some((cap, _)) => *cap < need_elems,
                None => true,
            };
            if realloc {
                let buf = grim_tensor::CoreTensorOps::zeros(
                    dev,
                    &grim_tensor::Shape::new(vec![need_elems]),
                    grim_tensor::DType::F32,
                )
                .map_err(grim_core::Error::Tensor)?;
                *guard = Some((need_elems, buf));
                // Clear cached graphs since the backing pointer changed.
                gpu.tail_graphs.lock().unwrap_or_else(|e| e.into_inner()).clear();
            }
            guard.as_ref().and_then(|(_, b)| b.device_ptr()).unwrap_or(0)
        };
        grim_backend_rocm::kernels::dflash2::copy_d2d_bytes_on_stream(
            tail_logits_ptr,
            logits_ptr,
            need_elems * 4,
            sc,
        )
        .map_err(grim_core::Error::Tensor)?;
        // HP projection input: prefer device hidden ptr (zero H2D), else upload CPU slice.
        let h_ptr = if hidden_dev_ptr != 0 {
            hidden_dev_ptr
        } else {
            let hidden_slice = &hidden_rows[..steps * h_dim];
            let hidden_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(hidden_slice.as_ptr().cast::<u8>(), hidden_slice.len() * 4)
            };
            let hp_in_ptr = gpu.scratch_h.device_ptr().unwrap_or(0);
            grim_backend_rocm::kernels::dflash2::upload_bytes_to_ptr(hp_in_ptr, hidden_bytes)
                .map_err(grim_core::Error::Tensor)?;
            hp_in_ptr
        };
        let _w = self.ensure_weights_loaded()?;
        let gpu = self.gpu.clone().ok_or_else(|| grim_core::Error::Config("DFlash2 gpu state missing".into()))?;
        let sh_pair = (
            gpu.selector_hidden.device_ptr(),
            gpu.q8_row_scales.get("selector_hidden").and_then(|s| s.device_ptr()),
        );
        let (sh_ptr, sc_sh) = sh_pair;
        let graph_key = (
            steps,
            row_stride,
            valid_vocab,
            k_eff,
            tail_logits_ptr,
            h_ptr,
            sh_ptr.unwrap_or(0),
            sc_sh.unwrap_or(0),
        );
        let cached_graph = gpu
            .tail_graphs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&graph_key)
            .cloned();
        let force_cpu_hp = matches!(std::env::var("GRIM_DFLASH2_SELECTOR_HIDDEN_F32").ok().as_deref(), Some("1")|Some("true")|Some("on"));
        if force_cpu_hp {
            grim_backend_rocm::kernels::dflash2::launch_dflash2_topk16_rows_on_stream(
                dev, tail_logits_ptr, cand_ptr, unary_ptr, steps as i32, row_stride as i32, valid_vocab as i32, k_eff as i32, sc,
            ).map_err(grim_core::Error::Tensor)?;
            // CPU f32 HP projection A/B path.
            let w = self.ensure_weights_loaded()?;
            let mut hp_flat = vec![0.0f32; steps * rank];
            if hidden_dev_ptr == 0 {
                for s in 0..steps {
                    linear_row(
                        &hidden_rows[s * h_dim..(s + 1) * h_dim],
                        &w.selector_hidden,
                        rank,
                        h_dim,
                        &mut hp_flat[s * rank..(s + 1) * rank],
                    );
                }
            } else {
                // A/B fallback: event-fenced readback of hidden rows, no stream sync.
                let mut hb = vec![0u8; steps * h_dim * 4];
                grim_backend_rocm::kernels::dflash2::fence_stream_to_stream(
                    &gpu.device,
                    gpu.stream,
                    gpu.readback_stream,
                )
                .map_err(grim_core::Error::Tensor)?;
                let mut host = gpu.decision_host.lock().unwrap_or_else(|e| e.into_inner());
                if hb.len() > host.as_slice().len() {
                    return Err(grim_core::Error::Config(format!(
                        "DFlash2 CPU-HP A/B fallback: hidden bytes {} exceed pinned decision bank {}",
                        hb.len(),
                        host.as_slice().len()
                    )));
                }
                let dst = &mut host.as_mut_slice()[..hb.len()];
                grim_backend_rocm::kernels::dflash2::download_bytes_async_on_stream(
                    &gpu.device,
                    hidden_dev_ptr,
                    dst,
                    gpu.readback_stream.cast(),
                    gpu.readback_event,
                )
                .map_err(grim_core::Error::Tensor)?;
                hb.copy_from_slice(dst);
                drop(host);
                let hv: Vec<f32> = hb
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                for s in 0..steps {
                    linear_row(
                        &hv[s * h_dim..(s + 1) * h_dim],
                        &w.selector_hidden,
                        rank,
                        h_dim,
                        &mut hp_flat[s * rank..(s + 1) * rank],
                    );
                }
            }
            let hp_bytes: &[u8] = unsafe { std::slice::from_raw_parts(hp_flat.as_ptr().cast::<u8>(), hp_flat.len()*4) };
            grim_backend_rocm::kernels::dflash2::upload_bytes_to_ptr(hp_ptr, hp_bytes).map_err(grim_core::Error::Tensor)?;
            self.gpu_select_on_stream(
                dev, cand_ptr, unary_ptr, hp_ptr, decision_ptr, decision_ptr + (blk * 4) as u64,
                anchor_ptr, steps, k_eff, gpu.stream,
            )?;
        } else if let Some(graph) = cached_graph {
            graph.launch_on_stream(sc).map_err(grim_core::Error::Tensor)?;
        } else {
            // Capture-ready full draft tail: topk16 + selector_hidden GEMM + select.
            // Anchor and all per-step inputs live in persistent device buffers, so
            // one captured graph serves every anchor without recapture.
            let has_sh_weights = gpu.w4_packed.contains_key("selector_hidden") || sc_sh.is_some();
            let run_tail = || -> grim_tensor::error::Result<()> {
                grim_backend_rocm::kernels::dflash2::launch_dflash2_topk16_rows_on_stream(
                    dev,
                    tail_logits_ptr,
                    cand_ptr,
                    unary_ptr,
                    steps as i32,
                    row_stride as i32,
                    valid_vocab as i32,
                    k_eff as i32,
                    sc,
                )?;
                if has_sh_weights {
                    let sh_ptr = sh_ptr.ok_or_else(|| grim_tensor::error::Error::Backend(
                        "DFlash2 selector_hidden device pointer missing".into(),
                    ))?;
                    launch_dflash2_linear_gemm(
                        dev, gpu.as_ref(), "selector_hidden", h_ptr, sh_ptr, sc_sh.unwrap_or(0), hp_ptr,
                        steps as i32, h_dim as i32, rank as i32, gpu.stream,
                    )
                    .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                }
                self.gpu_select_on_stream(
                    dev, cand_ptr, unary_ptr, hp_ptr, decision_ptr, decision_ptr + (blk * 4) as u64,
                    anchor_ptr, steps, k_eff, gpu.stream,
                )
                .map_err(|e| match e {
                    grim_core::Error::Tensor(te) => te,
                    other => grim_tensor::error::Error::Backend(other.to_string()),
                })
            };
            // First call runs eagerly to pre-resolve kernels into `resolved_kernel_cache`.
            run_tail().map_err(grim_core::Error::Tensor)?;
            match grim_backend_rocm::kernels::dflash2::DFlash2GraphExec::capture_on_stream(
                dev,
                sc,
                run_tail,
            ) {
                Ok(graph) => {
                    gpu.tail_graphs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(graph_key, std::sync::Arc::new(graph));
                }
                Err(e) => {
                    let n = gpu.tail_graph_capture_failures.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if n == 1 || std::env::var_os("GRIM_DFLASH2_TRACE").is_some() {
                        eprintln!("[dflash2-tail-graph] capture failed block={steps} count={n}: {e}; retrying");
                    }
                }
            }
        }
        self.read_packed_decision(steps)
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
            let mut step_scores: Vec<f32> = Vec::with_capacity(cands.len());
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
                // Unary logits remain un-softcapped entering select; softcap is applied after bilinear scoring.
                let score = logit + edge;
                step_scores.push(score);
                if score > best_score {
                    best_score = score;
                    best = (tok, logit);
                }
            }
            let conf = {
                if step_scores.is_empty() { 0.0 } else {
                    let mut max_s = f32::NEG_INFINITY;
                    for &v in &step_scores { if v > max_s { max_s = v; } }
                    let mut sum = 0.0f32;
                    for &v in &step_scores { sum += (v - max_s).exp(); }
                    let lse = max_s + sum.ln();
                    apply_softcap(lse, self.cfg.softcap)
                }
            };
            prev_tok = best.0;
            out.push((best.0, conf));
        }
        Ok(out)
    }



    /// One DFlash2 layer with RoPE and non-causal attention over `[context_kv | block_kv]`.
    /// Context K is expected post-RoPE (RoPE applied at ingest time with true absolute positions).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_with_kv_cpu(
        &self,
        x: &[f32],
        block: usize,
        block_start_pos: usize,
        ctx_k_prerope: &[f32],
        ctx_v: &[f32],
        _ctx_start_pos: usize,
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
            // Context K is already post-RoPE (RoPE applied at ingest time at true absolute positions).
            all_k[..ctx_len * kv_dim].copy_from_slice(ctx_k_prerope);
            all_v[..ctx_len * kv_dim].copy_from_slice(ctx_v);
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
            4 => (10_000.0, 30.0),
            _ => (10_000.0, 0.0),
        };
        let default_mask_id = if vocab_size == 201_024 { 200_056 } else { 0 };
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

#[inline]
fn apply_softcap(x: f32, softcap: f32) -> f32 {
    if softcap > 0.0 {
        softcap * (x / softcap).tanh()
    } else {
        x
    }
}

/// Softcapped tail-LSE confidence over already-scored candidates.

#[cfg(test)]
mod tests {
    use super::*;

    /// Source guard: the GPU selector path must never upload `hidden_rows` H2D
    /// before checking the device-resident `hidden_dev_ptr`.
    #[test]
    fn dflash2_hot_path_has_no_redundant_hidden_h2d() {
        let src = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../crates/grim-models/transformer/src/dflash.rs"
        ))
        .unwrap();
        let select = &src[src.find("fn select_block_gpu_from_logits").unwrap()..];
        let select = &select[..select.find("pub fn select_block_cpu").unwrap()];
        let dev_check = select
            .find("if hidden_dev_ptr != 0")
            .expect("hidden_dev_ptr check");
        assert!(
            !select[..dev_check].contains("upload_bytes_to_ptr(h_ptr"),
            "unconditional hidden_rows H2D before hidden_dev_ptr check"
        );
    }

    /// Source guard: the full draft tail (topk16 + selector_hidden + select)
    /// is captured in one graph, with one packed decision D2H behind an event wait.
    #[test]
    fn dflash2_tail_graph_captures_selector_and_uses_one_packed_decision_readback() {
        let src = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../crates/grim-models/transformer/src/dflash.rs"
        ))
        .unwrap();
        let select = &src[src.find("fn select_block_gpu_from_logits").unwrap()..];
        let select = &select[..select.find("pub fn select_block_cpu").unwrap()];
        let capture = &select[select.find("let run_tail").unwrap()..select.find("self.read_packed_decision(steps)").unwrap()];
        assert!(
            capture.contains("self.gpu_select_on_stream"),
            "selector kernel must be inside the captured draft tail"
        );
        assert_eq!(
            select.matches("download_bytes_async_on_stream").count(),
            1,
            "expected one packed ids+conf D2H per draft step"
        );
        assert!(
            !select.contains("download_bytes_from_ptr"),
            "no blocking full-stream D2H on the draft selector path"
        );
        assert!(
            !select.contains("sync_stream(gpu.stream.cast())"),
            "use an event-fenced decision readback, not a blocking stream sync"
        );
    }

    #[test]
    fn dflash2_trunk_capture_failure_does_not_latch() {
        let src = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../crates/grim-models/transformer/src/dflash.rs"
        ))
        .unwrap();
        let tail = &src[src.find("fn forward_block_gpu_inner").unwrap()..];
        assert!(
            !tail.contains("trunk_graph_failures") || tail.contains("fetch_add(1"),
            "capture failure must not permanently disable trunk capture"
        );
    }

    #[test]
    fn w4pack_roundtrip_payloads() {
        let dir = std::env::temp_dir().join("grim_dflash2_w4pack_test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.w4pack");
        let path = p.to_string_lossy().to_string();
        DFlash2Model::write_w4pack(&path, "models/Inkling2mini/dflash2.safetensors", &[("foo", b"abc123"), ("bar", &[1,2,3,4])]).unwrap();
        let (toc, blobs) = DFlash2Model::read_w4pack_payloads(&path).unwrap();
        assert_eq!(toc.get("source").and_then(|v| v.as_str()).unwrap(), "models/Inkling2mini/dflash2.safetensors");
        assert_eq!(blobs.get("foo").unwrap(), b"abc123");
        assert_eq!(blobs.get("bar").unwrap(), &vec![1u8,2,3,4]);
    }

    #[test]
    fn w4pack_packed_roundtrip_loads_packed_weights() {
        let dir = std::env::temp_dir().join("grim_dflash2_w4pack_packed_test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t_packed.w4pack");
        let path = p.to_string_lossy().to_string();
        let cfg = sample_cfg();
        let h = cfg.hidden_size;
        let kv = cfg.num_kv_heads * cfg.head_dim;
        let q = cfg.num_heads * cfg.head_dim;
        let ff = cfg.intermediate_size;
        let coef = cfg.conv_coef_dim();
        let mk = |n: usize| (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect::<Vec<f32>>();
        let lw = DFlash2LayerWeights {
            attn_norm: vec![1.0; h],
            attn_conv_proj: mk(coef * h),
            attn_conv_base: vec![0.0; h * cfg.conv_kernel_size],
            q_proj: mk(q * h),
            k_proj: mk(kv * h),
            v_proj: mk(kv * h),
            o_proj: mk(h * q),
            q_norm: vec![1.0; cfg.head_dim],
            k_norm: vec![1.0; cfg.head_dim],
            ffn_norm: vec![1.0; h],
            ffn_conv_proj: mk(coef * h),
            ffn_conv_base: vec![0.0; h * cfg.conv_kernel_size],
            gate_proj: mk(ff * h),
            up_proj: mk(ff * h),
            down_proj: mk(h * ff),
        };
        let weights = DFlash2Weights {
            fc: mk(h * cfg.n_taps * h),
            hidden_norm: vec![1.0; h],
            norm: vec![1.0; h],
            selector_hidden: mk(cfg.selector_rank * h),
            selector_prev: mk(cfg.vocab_size * cfg.selector_rank),
            selector_next: mk(cfg.vocab_size * cfg.selector_rank),
            layers: vec![lw.clone(), lw],
        };
        DFlash2Model::write_w4pack_packed(&path, &cfg, &weights).unwrap();
        let (toc, blobs) = DFlash2Model::read_w4pack_payloads(&path).unwrap();
        let tensors = toc.get("tensors").and_then(|v| v.as_array()).unwrap();
        assert!(tensors.iter().any(|t| t.get("dtype").and_then(|v| v.as_str()) == Some("w4")));
        assert!(blobs.contains_key("layers.0.attention.q_proj.weight"));
        let m = DFlash2Model::from_w4pack_path(&path).unwrap();
        let packed = m.packed_w4.as_ref().unwrap();
        assert!(packed.contains_key("fc.weight"));
        let (bytes, scale, rows, cols) = packed.get("fc.weight").unwrap();
        assert_eq!(*rows, h);
        assert_eq!(*cols, cfg.n_taps * h);
        assert_eq!(bytes.len(), rows * cols / 2);
        assert!((*scale) > 0.0);
    }

    #[test]
    fn generate_real_dflash2_w4pack_when_requested() {
        if std::env::var("GRIM_GEN_W4PACK").as_deref() != Ok("1") {
            return;
        }
        let src = "/drive/bigfast/grim/models/Inkling2mini/dflash2.safetensors";
        let dst = "/drive/bigfast/grim/scratch/dflash2.w4pack";
        let mut model = DFlash2Model::from_safetensors_path(src).expect("load safetensors");
        let weights = model.ensure_weights_loaded().expect("load weights");
        DFlash2Model::write_w4pack_packed(dst, &model.cfg, &weights).expect("write w4pack");
        let meta = std::fs::metadata(dst).expect("stat w4pack");
        eprintln!("[w4pack-gen] wrote {dst} ({} bytes)", meta.len());
    }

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
            weights: None,
            gpu: None,
            mask_row_gpu_ready: false,
            packed_w4: None,
            packed_w4_row_scales: None,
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

    #[test]
    fn dflash2_gpu_vs_cpu_parity_on_rocm() {
        let path = "/drive/bigfast/grim/models/Inkling2mini/dflash2.safetensors";
        if !std::path::Path::new(path).exists() {
            return;
        }
        let mut model = DFlash2Model::from_safetensors_path(path).expect("load DFlash2Model");
        assert_eq!(model.cfg.mask_token_id, 200_056);
        assert!((model.cfg.rope_theta - 10_000.0).abs() < 1e-3);
        let rocm = grim_backend_rocm::RocmDevice::shared(0);
        let gpu = model.ensure_gpu_state(&rocm).expect("ensure_gpu_state");
        let w = model.ensure_weights_loaded().expect("ensure_weights_loaded");

        let block = 4usize;
        let h = model.cfg.hidden_size;
        let x: Vec<f32> = (0..block * h)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
            .collect();

        // Quick stage-0 check: rmsnorm on x using layer 0 attn_norm
        let lw0 = &w.layers[0];
        let mut cpu_h = vec![0.0f32; block * h];
        for t in 0..block {
            let n = DFlash2Model::rms_norm(&x[t * h..(t + 1) * h], &lw0.attn_norm, model.cfg.rms_norm_eps);
            cpu_h[t * h..(t + 1) * h].copy_from_slice(&n);
        }
        let x_ptr = gpu.scratch_x.device_ptr().unwrap();
        let h_ptr = gpu.scratch_h.device_ptr().unwrap();
        let x_bytes: &[u8] = unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), x.len() * 4) };
        grim_backend_rocm::kernels::dflash2::upload_bytes_to_ptr(x_ptr, x_bytes).unwrap();
        grim_backend_rocm::kernels::dflash2::launch_dflash2_rmsnorm_on_stream(
            &rocm, x_ptr, gpu.layers[0].attn_norm.device_ptr().unwrap(), h_ptr,
            block as i32, h as i32, model.cfg.rms_norm_eps, gpu.stream.cast(),
        ).unwrap();
        grim_backend_rocm::kernels::dflash2::sync_stream(gpu.stream.cast()).unwrap();
        let mut hb = vec![0u8; block * h * 4];
        grim_backend_rocm::kernels::dflash2::download_bytes_from_ptr(h_ptr, &mut hb).unwrap();
        let gpu_h: Vec<f32> = hb.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let norm_max = gpu_h.iter().zip(cpu_h.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("[dflash2-parity] stage0_rmsnorm max_abs={norm_max:.6e}");

        // Stage-1 check: attn_conv_proj Q8 GEMM vs CPU F32
        let coef_dim = model.cfg.conv_coef_dim();
        let mut cpu_c = vec![0.0f32; block * coef_dim];
        for t in 0..block {
            linear_row(&cpu_h[t * h..(t + 1) * h], &lw0.attn_conv_proj, coef_dim, h, &mut cpu_c[t * coef_dim..(t + 1) * coef_dim]);
        }
        let c_ptr = gpu.scratch_coef.device_ptr().unwrap();
        launch_dflash2_linear_gemm(
            &rocm, gpu.as_ref(), "l0.attn_conv_proj", h_ptr, gpu.layers[0].attn_conv_proj.device_ptr().unwrap(),
            gpu.q8_row_scales.get("l0.attn_conv_proj").unwrap().device_ptr().unwrap(),
            c_ptr, block as i32, h as i32, coef_dim as i32, gpu.stream,
        ).unwrap();
        grim_backend_rocm::kernels::dflash2::sync_stream(gpu.stream.cast()).unwrap();
        let mut cb = vec![0u8; block * coef_dim * 4];
        grim_backend_rocm::kernels::dflash2::download_bytes_from_ptr(c_ptr, &mut cb).unwrap();
        let gpu_c: Vec<f32> = cb.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let c_max = gpu_c.iter().zip(cpu_c.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let c_cos: f64 = {
            let d: f64 = gpu_c.iter().zip(cpu_c.iter()).map(|(&a, &b)| a as f64 * b as f64).sum();
            let na: f64 = gpu_c.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
            let nb: f64 = cpu_c.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
            d / (na * nb).max(1e-12)
        };
        eprintln!("[dflash2-parity] stage1_conv_proj max_abs={c_max:.6e} cos={c_cos:.6}");

        // Stage-2 check: conv side=0
        let h2_ptr = gpu.scratch_h2.device_ptr().unwrap();
        model.gpu_conv_on_stream(&rocm, 0, false, block, 0, h_ptr, c_ptr, h2_ptr, gpu.stream).unwrap();
        grim_backend_rocm::kernels::dflash2::sync_stream(gpu.stream.cast()).unwrap();
        let mut h2b = vec![0u8; block * h * 4];
        grim_backend_rocm::kernels::dflash2::download_bytes_from_ptr(h2_ptr, &mut h2b).unwrap();
        let gpu_h2: Vec<f32> = h2b.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let cpu_h2 = crate::dflash2_conv::dflash2_conv_ref(
            &cpu_h, &cpu_c, &lw0.attn_conv_base, block, h,
            model.cfg.conv_kernel_size, model.cfg.conv_group_size, 0,
        );
        let h2_max = gpu_h2.iter().zip(cpu_h2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let h2_cos: f64 = {
            let d: f64 = gpu_h2.iter().zip(cpu_h2.iter()).map(|(&a, &b)| a as f64 * b as f64).sum();
            let na: f64 = gpu_h2.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
            let nb: f64 = cpu_h2.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
            d / (na * nb).max(1e-12)
        };
        eprintln!("[dflash2-parity] stage2_conv0 max_abs={h2_max:.6e} cos={h2_cos:.6}");

        // Stage-3..7: Compare GPU vs CPU for the rest of layer 0
        let h_dim = model.cfg.hidden_size;
        let q_dim = model.cfg.num_heads * model.cfg.head_dim;
        let kv_dim = model.cfg.num_kv_heads * model.cfg.head_dim;
        let eps = model.cfg.rms_norm_eps;
        let nh_i = model.cfg.num_heads as i32;
        let nkvh_i = model.cfg.num_kv_heads as i32;
        let hd_i = model.cfg.head_dim as i32;
        let b_i = block as i32;
        let sc = gpu.stream.cast();
        let lw_g = &gpu.layers[0];
        let q_ptr = gpu.scratch_q.device_ptr().unwrap();
        let k_ptr = gpu.scratch_k.device_ptr().unwrap();
        let v_ptr = gpu.scratch_v.device_ptr().unwrap();
        let attn_ptr = gpu.scratch_attn_out.device_ptr().unwrap();
        let o_ptr = gpu.scratch_o_out.device_ptr().unwrap();
        let slot_pos_ptr = gpu.scratch_slot_pos.device_ptr().unwrap();
        let slot_pos_bytes: Vec<u8> = (0..block).flat_map(|i| (i as i32).to_le_bytes()).collect();
        grim_backend_rocm::kernels::dflash2::upload_bytes_to_ptr(slot_pos_ptr, &slot_pos_bytes).unwrap();
        launch_dflash2_linear_gemm(
            &rocm, gpu.as_ref(), "l0.q_proj", h2_ptr, lw_g.q_proj.device_ptr().unwrap(), gpu.q8_row_scales["l0.q_proj"].device_ptr().unwrap(), q_ptr, b_i, h_dim as i32, q_dim as i32, gpu.stream,
        ).unwrap();
        launch_dflash2_linear_gemm(
            &rocm, gpu.as_ref(), "l0.k_proj", h2_ptr, lw_g.k_proj.device_ptr().unwrap(), gpu.q8_row_scales["l0.k_proj"].device_ptr().unwrap(), k_ptr, b_i, h_dim as i32, kv_dim as i32, gpu.stream,
        ).unwrap();
        launch_dflash2_linear_gemm(
            &rocm, gpu.as_ref(), "l0.v_proj", h2_ptr, lw_g.v_proj.device_ptr().unwrap(), gpu.q8_row_scales["l0.v_proj"].device_ptr().unwrap(), v_ptr, b_i, h_dim as i32, kv_dim as i32, gpu.stream,
        ).unwrap();
        grim_backend_rocm::kernels::dflash2::launch_dflash2_rmsnorm_on_stream(&rocm, q_ptr, lw_g.q_norm.device_ptr().unwrap(), q_ptr, b_i * nh_i, hd_i, eps, sc).unwrap();
        grim_backend_rocm::kernels::dflash2::launch_dflash2_rmsnorm_on_stream(&rocm, k_ptr, lw_g.k_norm.device_ptr().unwrap(), k_ptr, b_i * nkvh_i, hd_i, eps, sc).unwrap();
        grim_backend_rocm::kernels::dflash2::launch_dflash2_slot_rope_on_stream(&rocm, q_ptr, slot_pos_ptr, q_ptr, b_i, nh_i, hd_i, model.cfg.rope_theta, sc).unwrap();
        grim_backend_rocm::kernels::dflash2::launch_dflash2_slot_rope_on_stream(&rocm, k_ptr, slot_pos_ptr, k_ptr, b_i, nkvh_i, hd_i, model.cfg.rope_theta, sc).unwrap();
        grim_backend_rocm::kernels::dflash2::launch_dflash2_window_attn_on_stream(&rocm, q_ptr, k_ptr, v_ptr, attn_ptr, b_i, b_i, nh_i, nkvh_i, hd_i, sc).unwrap();
        launch_dflash2_linear_gemm(
            &rocm, gpu.as_ref(), "l0.o_proj", attn_ptr, lw_g.o_proj.device_ptr().unwrap(), gpu.q8_row_scales["l0.o_proj"].device_ptr().unwrap(), o_ptr, b_i, q_dim as i32, h_dim as i32, gpu.stream,
        ).unwrap();
        model.gpu_conv_on_stream(&rocm, 0, false, block, 1, o_ptr, c_ptr, h2_ptr, gpu.stream).unwrap();
        grim_backend_rocm::kernels::dflash2::launch_dflash2_add_inplace_on_stream(&rocm, x_ptr, h2_ptr, b_i * h_dim as i32, sc).unwrap();
        grim_backend_rocm::kernels::dflash2::sync_stream(sc).unwrap();
        let mut l0a_b = vec![0u8; block * h * 4];
        grim_backend_rocm::kernels::dflash2::download_bytes_from_ptr(x_ptr, &mut l0a_b).unwrap();
        let gpu_l0a: Vec<f32> = l0a_b.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let mut cpu_q = vec![0.0f32; block * q_dim];
        let mut cpu_k = vec![0.0f32; block * kv_dim];
        let mut cpu_v = vec![0.0f32; block * kv_dim];
        for t in 0..block {
            let row = &cpu_h2[t * h_dim..(t + 1) * h_dim];
            linear_row(row, &lw0.q_proj, q_dim, h_dim, &mut cpu_q[t * q_dim..(t + 1) * q_dim]);
            linear_row(row, &lw0.k_proj, kv_dim, h_dim, &mut cpu_k[t * kv_dim..(t + 1) * kv_dim]);
            linear_row(row, &lw0.v_proj, kv_dim, h_dim, &mut cpu_v[t * kv_dim..(t + 1) * kv_dim]);
            for hd in 0..model.cfg.num_heads {
                let s = t * q_dim + hd * model.cfg.head_dim;
                let nq = DFlash2Model::rms_norm(&cpu_q[s..s + model.cfg.head_dim], &lw0.q_norm, eps);
                cpu_q[s..s + model.cfg.head_dim].copy_from_slice(&nq);
            }
            for hd in 0..model.cfg.num_kv_heads {
                let s = t * kv_dim + hd * model.cfg.head_dim;
                let nk = DFlash2Model::rms_norm(&cpu_k[s..s + model.cfg.head_dim], &lw0.k_norm, eps);
                cpu_k[s..s + model.cfg.head_dim].copy_from_slice(&nk);
            }
            apply_rope_in_place(&mut cpu_q[t * q_dim..(t + 1) * q_dim], t, model.cfg.num_heads, model.cfg.head_dim, model.cfg.rope_theta);
            apply_rope_in_place(&mut cpu_k[t * kv_dim..(t + 1) * kv_dim], t, model.cfg.num_kv_heads, model.cfg.head_dim, model.cfg.rope_theta);
        }
        let mut cpu_attn = vec![0.0f32; block * q_dim];
        let gqa = model.cfg.num_heads / model.cfg.num_kv_heads;
        let ascale = 1.0f32 / (model.cfg.head_dim as f32).sqrt();
        for t in 0..block {
            for hd in 0..model.cfg.num_heads {
                let kvh = hd / gqa;
                let qs = &cpu_q[t * q_dim + hd * model.cfg.head_dim..t * q_dim + (hd + 1) * model.cfg.head_dim];
                let mut scores = vec![0.0f32; block];
                let mut ms = f32::NEG_INFINITY;
                for s in 0..block {
                    let ks = &cpu_k[s * kv_dim + kvh * model.cfg.head_dim..s * kv_dim + (kvh + 1) * model.cfg.head_dim];
                    let dot: f32 = qs.iter().zip(ks.iter()).map(|(a, b)| a * b).sum();
                    scores[s] = dot * ascale;
                    ms = ms.max(scores[s]);
                }
                let mut se = 0.0f32;
                for sv in &mut scores { *sv = (*sv - ms).exp(); se += *sv; }
                let os = &mut cpu_attn[t * q_dim + hd * model.cfg.head_dim..t * q_dim + (hd + 1) * model.cfg.head_dim];
                for s in 0..block {
                    let wt = scores[s] / se;
                    let vs = &cpu_v[s * kv_dim + kvh * model.cfg.head_dim..s * kv_dim + (kvh + 1) * model.cfg.head_dim];
                    for d in 0..model.cfg.head_dim { os[d] += wt * vs[d]; }
                }
            }
        }
        let mut cpu_o = vec![0.0f32; block * h_dim];
        for t in 0..block {
            linear_row(&cpu_attn[t * q_dim..(t + 1) * q_dim], &lw0.o_proj, h_dim, q_dim, &mut cpu_o[t * h_dim..(t + 1) * h_dim]);
        }
        let cpu_fin = crate::dflash2_conv::dflash2_conv_ref(
            &cpu_o, &cpu_c, &lw0.attn_conv_base, block, h_dim, model.cfg.conv_kernel_size, model.cfg.conv_group_size, 1,
        );
        let cpu_l0a: Vec<f32> = x.iter().zip(cpu_fin.iter()).map(|(a, b)| a + b).collect();
        let l0a_cos: f64 = {
            let d: f64 = gpu_l0a.iter().zip(cpu_l0a.iter()).map(|(&a, &b)| a as f64 * b as f64).sum();
            let na: f64 = gpu_l0a.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
            let nb: f64 = cpu_l0a.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
            d / (na * nb).max(1e-12)
        };
        let l0a_max = gpu_l0a.iter().zip(cpu_l0a.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("[dflash2-parity] stage6_l0_attn_out max_abs={l0a_max:.6e} cos={l0a_cos:.6}");

        let gpu_out = model
            .forward_block_gpu(&rocm, &x, block)
            .expect("forward_block_gpu");
        let cpu_out = model
            .forward_block_with_kv_cpu(&x, block)
            .expect("forward_block_with_kv_cpu");
        assert_eq!(gpu_out.len(), cpu_out.len());
        let mut max_abs = 0.0f32;
        let mut dot = 0.0f64;
        let mut ng = 0.0f64;
        let mut nc = 0.0f64;
        for (&g, &c) in gpu_out.iter().zip(cpu_out.iter()) {
            assert!(g.is_finite() && c.is_finite(), "non-finite output g={g} c={c}");
            max_abs = max_abs.max((g - c).abs());
            dot += (g as f64) * (c as f64);
            ng += (g as f64) * (g as f64);
            nc += (c as f64) * (c as f64);
        }
        let cos = dot / (ng.sqrt() * nc.sqrt()).max(1e-12);
        eprintln!(
            "[dflash2-parity] block={block} max_abs={max_abs:.6} cosine={cos:.6}"
        );
        // Q8 per-row weights vs F32 CPU reference: high cosine similarity expected.
        assert!(cos > 0.99, "cosine similarity too low: {cos}");
    }

    #[test]
    fn dflash2_topk16_and_select_gpu_vs_cpu_parity_on_rocm() {
        let path = "/drive/bigfast/grim/models/Inkling2mini/dflash2.safetensors";
        if !std::path::Path::new(path).exists() {
            return;
        }
        let mut model = DFlash2Model::from_safetensors_path(path).expect("load dflash2");
        let rocm = grim_backend_rocm::RocmDevice::shared(0);
        model.ensure_gpu_state(&rocm).expect("ensure_gpu_state");

        let steps = 4usize;
        let row_stride = model.cfg.vocab_size;
        let valid_vocab = 200_058usize.min(row_stride);
        let topk = model.cfg.selector_topk.min(16);
        let h_dim = model.cfg.hidden_size;
        let anchor = 200_001u32;

        // Deterministic logits with distinct top-K values inside 0..valid_vocab,
        // and huge decoy values in the padded tail valid_vocab..row_stride.
        let mut logits = vec![-10.0f32; steps * row_stride];
        for s in 0..steps {
            let row = &mut logits[s * row_stride..(s + 1) * row_stride];
            for k in 0..topk {
                let tok = ((s * 97 + k * 131 + 17) % valid_vocab) as usize;
                row[tok] = 20.0 - k as f32 * 0.5;
            }
            for pad in valid_vocab..row_stride {
                row[pad] = 100.0;
            }
        }
        let d_logits = grim_tensor::CoreTensorOps::from_cpu(
            rocm.as_ref(),
            &logits,
            &grim_tensor::Shape::new(vec![steps, row_stride]),
            grim_tensor::DType::F32,
        )
        .expect("upload logits");
        let logits_ptr = d_logits.device_ptr().expect("logits device_ptr");
        rocm.synchronize();

        let hidden_rows: Vec<f32> = (0..steps * h_dim)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();

        // 1. New GPU path: grim_dflash2_topk16_rows_f32 + Q8 selector_hidden + grim_dflash2_select_f32
        let gpu_sel = model
            .select_block_gpu_from_logits(
                logits_ptr,
                &hidden_rows,
                0u64,
                steps,
                topk,
                anchor,
                row_stride,
                valid_vocab,
            )
            .expect("select_block_gpu_from_logits");

        // 2. Old CPU top-K scan (0..valid_vocab) + select_block_gpu (F32 selector_hidden)
        let mut cands: Vec<Vec<(u32, f32)>> = Vec::with_capacity(steps);
        for s in 0..steps {
            let row = &logits[s * row_stride..s * row_stride + valid_vocab];
            let mut top: Vec<(u32, f32)> = Vec::with_capacity(topk);
            for (i, &v) in row.iter().enumerate() {
                if top.len() < topk {
                    top.push((i as u32, v));
                    if top.len() == topk {
                        top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    }
                } else if v > top[topk - 1].1 {
                    let mut pos = topk - 1;
                    while pos > 0 && v > top[pos - 1].1 {
                        top[pos] = top[pos - 1];
                        pos -= 1;
                    }
                    top[pos] = (i as u32, v);
                }
            }
            cands.push(top);
        }
        let ref_gpu = model
            .select_block_gpu(&hidden_rows, &cands, anchor)
            .expect("select_block_gpu");
        let ref_cpu = model
            .select_block_cpu(&hidden_rows, &cands, anchor)
            .expect("select_block_cpu");

        assert_eq!(gpu_sel.len(), steps);
        assert_eq!(ref_gpu.len(), steps);
        assert_eq!(ref_cpu.len(), steps);

        let mut max_conf_diff = 0.0f32;
        for s in 0..steps {
            assert!(
                (gpu_sel[s].0 as usize) < valid_vocab,
                "step {s}: padded token {} leaked past valid_vocab {valid_vocab}",
                gpu_sel[s].0
            );
            assert_eq!(
                gpu_sel[s].0, ref_gpu[s].0,
                "step {s}: token mismatch gpu_from_logits={} vs ref_gpu={} (ref_cpu={})",
                gpu_sel[s].0, ref_gpu[s].0, ref_cpu[s].0
            );
            let cd = (gpu_sel[s].1 - ref_gpu[s].1).abs();
            max_conf_diff = max_conf_diff.max(cd);
            eprintln!(
                "[dflash2-sel-parity] s={s} gpu=({}, {:.4}) ref_gpu=({}, {:.4}) ref_cpu=({}, {:.4}) conf_diff={cd:.6}",
                gpu_sel[s].0, gpu_sel[s].1, ref_gpu[s].0, ref_gpu[s].1, ref_cpu[s].0, ref_cpu[s].1
            );
        }
        assert!(max_conf_diff < 0.1, "confidence diff too large: {max_conf_diff}");
    }
}
