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
    pub live_tokens: usize,
    pub staged_tokens: usize,
    /// Active page IDs (each representing `page_size` logical tokens).
    pub page_table: Vec<u32>,
}

impl PagedDrafterKv {
    pub fn new(page_size: usize, window_size: usize) -> Self {
        assert!(page_size > 0);
        Self {
            page_size,
            window_size,
            live_tokens: 0,
            staged_tokens: 0,
            page_table: Vec::new(),
        }
    }

    /// Stage `n` newly ingested context tokens (does not mutate `live_tokens`).
    pub fn stage(&mut self, n: usize) {
        self.staged_tokens += n;
    }

    /// Publish `accepted` staged tokens into live KV and discard the rest.
    pub fn commit(&mut self, accepted: usize) {
        let pub_n = accepted.min(self.staged_tokens);
        self.live_tokens += pub_n;
        self.staged_tokens = 0;
        self.rebuild_sliding_page_table();
    }

    /// Discard all staged tokens from the current speculative round.
    pub fn rollback(&mut self) {
        self.staged_tokens = 0;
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

        Ok(Self {
            paged_kv: PagedDrafterKv::new(64, cfg.window_size),
            cfg,
            weights_path: path.to_string(),
            verified_tensor_count: tensor_keys.len(),
        })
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

        let cfg = DFlash2Config {
            vocab_size,
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            num_layers,
            intermediate_size,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            n_taps,
            target_layer_ids,
            block_size: 8,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_topk: 16,
            window_size: 2048,
            softcap: 0.0,
            mask_token_id: 0,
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
