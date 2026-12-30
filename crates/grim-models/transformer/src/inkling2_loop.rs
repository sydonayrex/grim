//! Compatibility loader and native implementation for `thinkingmachines/Inkling-2-Mini`
//! (`model_type: "inkling2_loop"`, TML looped hybrid transformer).
//!
//! Reference semantics: HF `transformers.models.inkling2_loop.modeling_inkling2_loop`
//! (v5.24). Architecture: 24 layers, middle layers 6..18 run `loop_num_passes` times with
//! shared weights, block-residual attention pooling every `n_layers_per_attn_res_block`
//! layers, per-layer relative position bias + attention sinks, hybrid
//! sliding-window/full attention, short-convolution key/value mixing, sigmoid-routed
//! 128-expert MoE with softcapped SwiGLU, message gates across loop passes.
//!
//! Scope of this increment (correctness first):
//! - text tower only (vision tower + MTP head are NOT loaded)
//! - full-sequence recompute per forward (no KV cache, no conv-state reuse) — matches the
//!   reference with `cache=None` exactly; O(n^2) decode is the documented ceiling
//! - all math host-side f32; MoE experts dequantized on demand from NVFP4
//!
//! ponytail: once parity vs the HF reference is green, port attention/KV/sconv to the
//! device kernels and cache states; this host path is the parity oracle for that work.

use grim_core::error::Result;
use grim_core::memory_certificate::{
    ExpertByteModel, VramBudget, VramComponent, VramHolder, probe_host_ram_budget,
    probe_vram_holders_for, vram_preflight,
};
use grim_core::model::{AdapterHandle, CausalLm, ModalityHint, Model, ModelConfig};
use grim_core::session::SessionT;
use grim_memory::moe_budget::{
    INKLING2_LOOP_LAYER_PASSES, ExpertTierPlanConfig, HeatProfile, expert_placement_budget,
};
use grim_memory::{ExpertPlacementTier, TieredExpertConfig, TieredExpertPlacement};
use grim_nn::{Embedding, Linear, WeightSource};
use grim_quant::{mxfp4_e2m1_to_f32, nvfp4_e4m3_scale};
use grim_tensor::provider::RawTensor;
use grim_tensor::{ArithType, Device, Shape, Tensor};

/// Capture placement as one `GraphPolicy` bit (see `grim_core::graph_policy`):
/// on by default since the 2026-12-23 owner decision (Phase 4 measured +25%
/// on Inkling ctx512; O1 aggregate still FAIL). `GRIM_INKLING2_CAPTURE_PLACEMENT=0`
/// is the explicit opt-out.
fn capture_placement_enabled() -> bool {
    grim_core::graph_policy::capture_placement(grim_core::graph_policy::GraphPolicy::resolve(
        grim_core::graph_policy::ModelGraphCapability {
            driver: true,
            verify: false,
            block: false,
        },
        &grim_core::graph_policy::GraphEnv::from_env(),
    ))
}

/// Placement is a GPU layout decision: only a ROCm target can be placed, so a
/// CPU load keeps the eager layout regardless of the policy default.
fn capture_placement_enabled_on(device: &Device) -> bool {
    matches!(device, Device::Rocm(_)) && capture_placement_enabled()
}

// Config

/// Configuration for the `inkling2_loop` text tower. Defaults mirror the
/// `Inkling2LoopTextConfig` defaults in HF transformers 5.24.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Inkling2LoopConfig {
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub swa_num_attention_heads: usize,
    pub swa_num_key_value_heads: usize,
    pub swa_head_dim: usize,
    pub sliding_window_size: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f32,
    /// true = "hybrid" (full attention), false = "hybrid_sliding"
    pub layer_is_full: Vec<bool>,
    pub rms_norm_eps: f32,
    pub sconv_kernel_size: usize,
    pub moe_intermediate_size: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub route_scale: f32,
    pub use_gate_bias: bool,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub n_layers_per_attn_res_block: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub final_logit_softcapping: f32,
    pub loop_layer_index_start: usize,
    pub loop_layer_index_end: usize,
    pub loop_num_passes: usize,
    pub loop_gate_rank: usize,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
}

impl Default for Inkling2LoopConfig {
    fn default() -> Self {
        Self {
            vocab_size: 201024,
            unpadded_vocab_size: 200058,
            hidden_size: 2304,
            num_hidden_layers: 24,
            num_attention_heads: 24,
            num_key_value_heads: 8,
            head_dim: 128,
            swa_num_attention_heads: 24,
            swa_num_key_value_heads: 8,
            swa_head_dim: 128,
            sliding_window_size: 1024,
            d_rel: 16,
            rel_extent: 1024,
            log_scaling_n_floor: 8192,
            log_scaling_alpha: 0.1,
            layer_is_full: Vec::new(),
            rms_norm_eps: 1e-6,
            sconv_kernel_size: 4,
            moe_intermediate_size: 1152,
            n_routed_experts: 128,
            num_experts_per_tok: 8,
            route_scale: 8.0,
            use_gate_bias: true,
            qk_l2_clip_threshold: 22.627_417,
            rel_l2_clip_threshold: 8.0,
            n_layers_per_attn_res_block: 6,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            final_logit_softcapping: 30.0,
            loop_layer_index_start: 6,
            loop_layer_index_end: 18,
            loop_num_passes: 3,
            loop_gate_rank: 64,
            eos_token_id: 200006,
            pad_token_id: 199999,
        }
    }
}

impl ModelConfig for Inkling2LoopConfig {
    fn name(&self) -> &str {
        "inkling2_loop"
    }
    fn modality(&self) -> ModalityHint {
        ModalityHint::TextInTextOut
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Inkling2LoopConfig {
    /// Parse an HF `config.json` value (top-level `inkling2_loop` config with a
    /// `text_config` sub-object, or a bare text-config value).
    pub fn from_hf(value: &serde_json::Value) -> Self {
        // text_config nests the real fields; fall back to the value itself.
        let text = value.get("text_config").unwrap_or(value);
        let us = |k: &str, default: usize| {
            text.get(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(default)
        };
        let fs = |k: &str, default: f32| {
            text.get(k)
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .unwrap_or(default)
        };

        let mut cfg = Self {
            vocab_size: us("vocab_size", 201024),
            unpadded_vocab_size: us("unpadded_vocab_size", 200058),
            hidden_size: us("hidden_size", 2304),
            num_hidden_layers: us("num_hidden_layers", 24),
            num_attention_heads: us("num_attention_heads", 24),
            num_key_value_heads: us("num_key_value_heads", 8),
            head_dim: us("head_dim", 128),
            swa_num_attention_heads: us("swa_num_attention_heads", 24),
            swa_num_key_value_heads: us("swa_num_key_value_heads", 8),
            swa_head_dim: us("swa_head_dim", 128),
            sliding_window_size: us("sliding_window_size", 1024),
            d_rel: us("d_rel", 16),
            rel_extent: us("rel_extent", 1024),
            log_scaling_n_floor: us("log_scaling_n_floor", 8192),
            log_scaling_alpha: fs("log_scaling_alpha", 0.1),
            layer_is_full: Vec::new(),
            rms_norm_eps: fs("rms_norm_eps", 1e-6),
            sconv_kernel_size: us("sconv_kernel_size", 4),
            moe_intermediate_size: us("intermediate_size", 1152),
            n_routed_experts: us("n_routed_experts", 128),
            num_experts_per_tok: us("num_experts_per_tok", 8),
            route_scale: fs("route_scale", 8.0),
            use_gate_bias: text
                .get("use_gate_bias")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
            qk_l2_clip_threshold: fs("qk_l2_clip_threshold", 22.627_417),
            rel_l2_clip_threshold: fs("rel_l2_clip_threshold", 8.0),
            n_layers_per_attn_res_block: us("n_layers_per_attn_res_block", 6),
            mlp_gate_softcap: fs("mlp_gate_softcap", 4.0),
            mlp_up_softcap: fs("mlp_up_softcap", 25.0),
            final_logit_softcapping: fs("final_logit_softcapping", 30.0),
            loop_layer_index_start: us("loop_layer_index_start", 6),
            loop_layer_index_end: us("loop_layer_index_end", 18),
            loop_num_passes: us("loop_num_passes", 3),
            loop_gate_rank: us("loop_gate_rank", 64),
            eos_token_id: value
                .get("eos_token_id")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32)
                .unwrap_or(200006),
            pad_token_id: value
                .get("pad_token_id")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32)
                .unwrap_or(199999),
        };

        // loop_config sub-object carries the loop fields under different keys.
        if let Some(lc) = text.get("loop_config") {
            cfg.loop_layer_index_start = lc
                .get("core_start")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(cfg.loop_layer_index_start);
            cfg.loop_layer_index_end = lc
                .get("core_end")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(cfg.loop_layer_index_end);
            cfg.loop_num_passes = lc
                .get("num_passes")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(cfg.loop_num_passes);
            cfg.loop_gate_rank = lc
                .get("gate_rank")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(cfg.loop_gate_rank);
        }

        // Diagnostic override: both the graph and the eager path load the same
        // config, so running one loop pass separates an intrinsic one-pass
        // error from state carried by the pass repetition.
        if let Ok(v) = std::env::var("GRIM_INKLING2_LOOP_PASSES") {
            if let Ok(n) = v.parse::<usize>() {
                if n >= 1 {
                    cfg.loop_num_passes = n;
                }
            }
        }

        // layer_types: "hybrid" = full attention, "hybrid_sliding" = sliding.
        if let Some(types) = text.get("layer_types").and_then(|v| v.as_array()) {
            cfg.layer_is_full = types.iter().map(|t| t.as_str() == Some("hybrid")).collect();
        } else if let Some(local) = text.get("local_layer_ids").and_then(|v| v.as_array()) {
            // TML variant: local_layer_ids lists the sliding layers.
            let local: Vec<usize> = local
                .iter()
                .filter_map(|v| v.as_u64())
                .map(|v| v as usize)
                .collect();
            cfg.layer_is_full = (0..cfg.num_hidden_layers)
                .map(|i| !local.contains(&i))
                .collect();
        } else {
            // HF default rule: full attention every n_layers_per_attn_res_block-th layer.
            cfg.layer_is_full = (0..cfg.num_hidden_layers)
                .map(|i| (i + 1) % cfg.n_layers_per_attn_res_block == 0)
                .collect();
        }

        cfg.validate();
        cfg
    }

    /// Construct from GGUF generic hparams (when `config.json` is absent).
    /// Falls back to Inkling-2-Mini defaults for inkling-specific fields not
    /// exposed by generic GGUF hparams.
    pub fn from_gguf_hparams(
        vocab_size: usize,
        hidden_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        intermediate_size: usize,
        rms_norm_eps: f32,
        n_routed_experts: usize,
        num_experts_per_tok: usize,
        sliding_window_size: usize,
    ) -> Self {
        let mut cfg = Self::default();
        if vocab_size > 0 {
            cfg.vocab_size = vocab_size;
            cfg.unpadded_vocab_size = cfg.unpadded_vocab_size.min(vocab_size);
        }
        if hidden_size > 0 {
            cfg.hidden_size = hidden_size;
        }
        if num_hidden_layers > 0 {
            cfg.num_hidden_layers = num_hidden_layers;
        }
        if num_attention_heads > 0 {
            cfg.num_attention_heads = num_attention_heads;
            cfg.swa_num_attention_heads = num_attention_heads;
        }
        if num_key_value_heads > 0 {
            cfg.num_key_value_heads = num_key_value_heads;
            cfg.swa_num_key_value_heads = num_key_value_heads;
        }
        if head_dim > 0 {
            cfg.head_dim = head_dim;
            cfg.swa_head_dim = head_dim;
        }
        if intermediate_size > 0 {
            cfg.moe_intermediate_size = intermediate_size;
        }
        if rms_norm_eps > 0.0 {
            cfg.rms_norm_eps = rms_norm_eps;
        }
        if n_routed_experts > 0 {
            cfg.n_routed_experts = n_routed_experts;
        }
        if num_experts_per_tok > 0 {
            cfg.num_experts_per_tok = num_experts_per_tok;
        }
        if sliding_window_size > 0 {
            cfg.sliding_window_size = sliding_window_size;
        }
        cfg.layer_is_full = (0..cfg.num_hidden_layers)
            .map(|i| (i + 1) % cfg.n_layers_per_attn_res_block == 0)
            .collect();
        cfg.validate();
        cfg
    }

    fn validate(&self) {
        assert!(self.loop_num_passes >= 1, "loop_num_passes must be >= 1");
        assert!(
            self.loop_layer_index_start % self.n_layers_per_attn_res_block == 0
                && self.loop_layer_index_end % self.n_layers_per_attn_res_block == 0,
            "loop bounds must be multiples of n_layers_per_attn_res_block"
        );
        assert_eq!(
            self.layer_is_full.len(),
            self.num_hidden_layers,
            "layer_is_full must cover every layer"
        );
        assert!(
            self.num_attention_heads % self.num_key_value_heads == 0,
            "num_attention_heads must be divisible by num_key_value_heads"
        );
    }
}

// Small host-side math helpers

/// RMS norm over each `dim`-wide row of `x`; `weight` is a per-channel gamma
/// broadcast across rows.
fn rms_norm_flat(x: &[f32], weight: Option<&[f32]>, eps: f32, dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(dim) {
        let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        match weight {
            Some(w) => out.extend(row.iter().zip(w).map(|(v, g)| v * inv * g)),
            None => out.extend(row.iter().map(|v| v * inv)),
        }
    }
    out
}

fn rms_norm(x: &[f32], weight: Option<&[f32]>, eps: f32, dim: usize) -> Vec<f32> {
    rms_norm_flat(x, weight, eps, dim)
}

// ─── A1 aligned differential dumps (test instrumentation) ──────────────────
// Keys are semantic - `p{pass}_l{layer}_{stage}_pos{position}` - never call
// counters: the multi-row and chain arms must align by construction. The
// previous occurrence-keyed dumps misaligned across arms (different call
// counts) and produced two false leads.

thread_local! {
    static DUMP_PASS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Scope guard setting the loop-pass label read by the dump helpers.
struct DumpPassScope(usize);

impl DumpPassScope {
    fn enter(pass: usize) -> Self {
        Self(DUMP_PASS.with(|c| c.replace(pass)))
    }
}

impl Drop for DumpPassScope {
    fn drop(&mut self) {
        DUMP_PASS.with(|c| c.set(self.0));
    }
}

fn dump_pass() -> usize {
    DUMP_PASS.with(|c| c.get())
}

/// The dump directory when `GRIM_INKLING2_SUB_DUMP` is set and not capturing
/// (capture would bake the D2H copies into the graph). Fully synchronizes the
/// device first: the D2H read is not ordered with every compute stream, and an
/// unsynchronized read produced 1-3 ulp garbage that looked like a real
/// divergence (the sconv kernel is bitwise row-exact in isolation).
fn sub_dump_dir(rocm: &grim_backend_rocm::RocmDevice) -> Option<std::path::PathBuf> {
    if rocm.is_capturing() {
        return None;
    }
    let dir = std::env::var("GRIM_INKLING2_SUB_DUMP")
        .ok()
        .map(std::path::PathBuf::from)?;
    let _ = rocm.synchronize();
    let _ = std::fs::create_dir_all(&dir);
    Some(dir)
}

/// Write `rows` consecutive `dim`-wide f32 rows of `host`, starting at
/// `first_row`, one file per row: `{tag}_pos{pos}.f32`. `pos_v` is indexed by
/// row-within-call, so both arms key a row by its true position.
fn dump_host_rows(
    host: &[f32],
    dir: &std::path::Path,
    first_row: usize,
    rows: usize,
    dim: usize,
    tag: &str,
    pos_v: &[u32],
) {
    for r in 0..rows {
        let lo = (first_row + r) * dim;
        if dim == 0 || lo + dim > host.len() {
            break;
        }
        let pos = pos_v.get(r).copied().unwrap_or(r as u32);
        let bytes: Vec<u8> = host[lo..lo + dim].iter().flat_map(|x| x.to_le_bytes()).collect();
        let _ = std::fs::write(dir.join(format!("{tag}_pos{pos}.f32")), bytes);
    }
}

/// Read `st` once and dump `rows` rows of width `dim` starting at `first_row`.
fn dump_rows(
    st: &dyn grim_tensor::BackendStorage,
    dir: &std::path::Path,
    first_row: usize,
    rows: usize,
    dim: usize,
    tag: &str,
    pos_v: &[u32],
) {
    if rows == 0 {
        return;
    }
    if let Ok(v) = st.to_cpu_vec_f32() {
        dump_host_rows(&v, dir, first_row, rows, dim, tag, pos_v);
    }
}

/// Dump a `[seq, ...]`-shaped buffer as one file per row (row width inferred).
fn dump_seq(
    st: &dyn grim_tensor::BackendStorage,
    dir: &std::path::Path,
    seq: usize,
    tag: &str,
    pos_v: &[u32],
) {
    if seq == 0 {
        return;
    }
    if let Ok(v) = st.to_cpu_vec_f32() {
        if v.len() % seq == 0 {
            dump_host_rows(&v, dir, 0, seq, v.len() / seq, tag, pos_v);
        }
    }
}

/// Dump a whole buffer under one key (state, weights).
fn dump_whole(st: &dyn grim_tensor::BackendStorage, dir: &std::path::Path, tag: &str) {
    if let Ok(v) = st.to_cpu_vec_f32() {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let _ = std::fs::write(dir.join(format!("{tag}.f32")), bytes);
    }
}

/// Append one line to the per-run scalar log (`scalars.log`).
fn dump_scalar_line(dir: &std::path::Path, line: &str) {
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("scalars.log"))
    {
        let _ = writeln!(f, "{line}");
    }
}

/// torch `F.linear`: W stored [out, in], returns out.
fn linear(x: &[f32], w: &[f32], out_dim: usize) -> Vec<f32> {
    let in_dim = x.len();
    let mut out = vec![0.0f32; out_dim];
    for (o, row) in out.iter_mut().enumerate() {
        let w_row = &w[o * in_dim..(o + 1) * in_dim];
        *row = x.iter().zip(w_row).map(|(a, b)| a * b).sum::<f32>();
    }
    out
}

/// Execute a device-resident `grim_nn::Linear` on `device` (ROCm GPU or CPU)
/// given a flat `[seq, in_dim]` f32 activation slice, returning flat `[seq, out_dim]` f32.
fn linear_on_device(device: &Device, lin: &Linear, x: &[f32], seq: usize, in_dim: usize) -> Vec<f32> {
    let cpu = grim_backend_cpu::cpu_tensor(x.to_vec(), Shape::new(vec![seq, in_dim]));
    let dev = grim_nn::modules::move_to_device(&cpu, device)
        .expect("inkling2 linear_on_device: move_to_device failed");
    let out = lin
        .forward(&dev)
        .expect("inkling2 linear_on_device: forward failed");
    if let Device::Rocm(ord) = device {
        grim_backend_rocm::RocmDevice::shared(*ord as usize).synchronize();
    }
    out.to_vec_f32()
        .expect("inkling2 linear_on_device: to_vec_f32 failed")
}

/// Batched `F.linear` for `[seq, in_dim]` x `[out_dim, in_dim]^T -> [seq, out_dim]`
/// with 4-way accumulator unrolling for auto-vectorization.
fn linear_device(
    _device: &Device,
    x: &[f32],
    w: &[f32],
    seq: usize,
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; seq * out_dim];
    for s in 0..seq {
        let x_row = &x[s * in_dim..(s + 1) * in_dim];
        let o_row = &mut out[s * out_dim..(s + 1) * out_dim];
        for (o, dst) in o_row.iter_mut().enumerate() {
            let w_row = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            let chunks = in_dim / 4;
            for c in 0..chunks {
                let i = c * 4;
                acc0 += x_row[i] * w_row[i];
                acc1 += x_row[i + 1] * w_row[i + 1];
                acc2 += x_row[i + 2] * w_row[i + 2];
                acc3 += x_row[i + 3] * w_row[i + 3];
            }
            let mut sum = (acc0 + acc1) + (acc2 + acc3);
            for i in (chunks * 4)..in_dim {
                sum += x_row[i] * w_row[i];
            }
            *dst = sum;
        }
    }
    out
}

fn softcap(x: f32, cap: f32) -> f32 {
    (x / cap).tanh() * cap
}

/// First context row a draft attention head scores. SWA layers (strata
/// `is_swa = {1,0,1}`) see only the last `window` rows; full layers see all.
fn swa_ctx_t0(swa: bool, window: usize, total_ctx: usize) -> usize {
    if swa && window > 0 {
        total_ctx.saturating_sub(window)
    } else {
        0
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `Inkling2LoopL2Clip`-family: per-head scaled L2 clip + optional log position scaling.
/// `states` is [seq][heads][dim].
#[allow(dead_code)]
fn scaled_log_l2_clip(
    states: &mut [Vec<Vec<f32>>],
    scale: &[f32],
    threshold: f32,
    positions: &[u32],
    log_scaling: bool,
    log_alpha: f32,
    log_floor: f64,
    eps: f32,
) {
    let (seq, heads, dim) = (states.len(), states[0].len(), states[0][0].len());
    for s in 0..seq {
        let pos_scale = if log_scaling {
            1.0 + log_alpha * (((positions[s] as f64 + 1.0) / log_floor).max(1.0).ln()) as f32
        } else {
            1.0
        };
        for h in 0..heads {
            let v = &mut states[s][h];
            for (d, item) in v.iter_mut().enumerate() {
                *item *= scale[h * dim + d] * pos_scale;
            }
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            let factor = (threshold / (norm + eps)).min(1.0);
            for item in v.iter_mut() {
                *item *= factor;
            }
        }
    }
}

// Weight loads

/// Quantize a native F32 `[N, K]` ROCm `Linear` weight to `Q8_0` in-place (3.7× less VRAM + BW).
/// Lossless (<0.001 RMSE) and frees ~3.0 GiB on `rocm:0` for Inkling 2 Mini safetensors.
/// Fast coalesced `Y [seq, N] = A [seq, K] @ W^T [N, K]` on ROCm using `matmul_into`
/// (`grim_fp32_gemv_4wave_1row` at 608.7 GB/s for `seq==1`, `wmma12_bf16hilo` for `seq>=8`).
fn rocm_linear_f32(
    rocm: &grim_backend_rocm::RocmDevice,
    a: &dyn grim_tensor::BackendStorage,
    w_nk: &dyn grim_tensor::BackendStorage,
    seq: usize,
    out_dim: usize,
) -> grim_tensor::error::Result<Box<dyn grim_tensor::BackendStorage>> {
    let out = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::new(vec![seq, out_dim]),
        grim_tensor::DType::F32,
        &rocm.allocator_handle(),
        rocm.ordinal(),
    )?;
    rocm.matmul_into(a, w_nk, &out)?;
    Ok(Box::new(out))
}

fn f32_to_f16_le(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x7FFFFF;
    let h = if exp == 0 {
        sign
    } else if exp == 255 {
        sign | 0x7C00 | if frac != 0 { 1 } else { 0 }
    } else {
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            sign | 0x7BFF
        } else if new_exp <= 0 {
            // Subnormal f16 with round-to-nearest-even.
            if new_exp < -10 {
                sign
            } else {
                let mant = frac | 0x800000;
                let shift = (14 - new_exp) as u32;
                let round_bit = 1u32 << (shift - 1);
                let sticky_mask = round_bit - 1;
                let mut sub = mant >> shift;
                let rem = mant & (round_bit | sticky_mask);
                if rem > round_bit || (rem == round_bit && (sub & 1) != 0) {
                    sub += 1;
                }
                sign | (sub as u16)
            }
        } else {
            // Normal f16 with round-to-nearest-even.
            let mut m = frac >> 13;
            let rem = frac & 0x1FFF;
            let mut e = new_exp as u16;
            if rem > 0x1000 || (rem == 0x1000 && (m & 1) != 0) {
                m += 1;
                if m == 0x400 {
                    m = 0;
                    e += 1;
                    if e >= 31 {
                        return (sign | 0x7BFF).to_le_bytes();
                    }
                }
            }
            sign | (e << 10) | (m as u16)
        }
    };
    h.to_le_bytes()
}

/// Quantize a native F32 `[V, K]` ROCm `Embedding` table to `Q6_K` (210 B / 256 elems, 4.9× smaller).
/// Frees ~1.47 GiB on `rocm:0` so 100% of Inkling 2 Mini (all 24 layers / 48 passes) fits on GPU0 with DecodeGraph.
fn quantize_f32_embedding_to_q6_k(emb: &mut Embedding) {
    use grim_tensor::{ArithType, DType, KQuantScheme, MemoryOps, Shape, Storage, Tensor};
    let w = &emb.weight;
    if w.dtype().arith != ArithType::F32 || !matches!(w.dtype().storage, Storage::Native) {
        return;
    }
    let Device::Rocm(ord) = *w.device() else {
        return;
    };
    let dims = w.shape().dims();
    if dims.len() != 2 || dims[1] == 0 || dims[1] % 256 != 0 {
        return;
    }
    let (v, k) = (dims[0], dims[1]);
    let Ok(vals) = w.to_vec_f32() else {
        return;
    };
    let n_sb = (v * k) / 256;
    let mut q6k = vec![0u8; n_sb * 210];
    for sb in 0..n_sb {
        let x = &vals[sb * 256..(sb + 1) * 256];
        let mut sub_amax = [0.0f32; 16];
        let mut max_sub = 0.0f32;
        for s in 0..16 {
            let mut a = 0.0f32;
            for j in 0..16 {
                let av = x[s * 16 + j].abs();
                if av > a {
                    a = av;
                }
            }
            sub_amax[s] = a;
            if a > max_sub {
                max_sub = a;
            }
        }
        let d = if max_sub > 1e-12 { max_sub / (31.0 * 127.0) } else { 0.0 };
        let dst = &mut q6k[sb * 210..(sb + 1) * 210];
        let d_f16 = f32_to_f16_le(d);
        dst[208] = d_f16[0];
        dst[209] = d_f16[1];
        let mut q = [32u8; 256];
        for s in 0..16 {
            let sc = if d > 0.0 {
                (sub_amax[s] / (31.0 * d)).round().clamp(1.0, 127.0) as i8
            } else {
                0i8
            };
            dst[192 + s] = sc as u8;
            let inv = if d > 0.0 && sc > 0 { 1.0 / (d * sc as f32) } else { 0.0 };
            for j in 0..16 {
                q[s * 16 + j] = (x[s * 16 + j] * inv + 32.0).round().clamp(0.0, 63.0) as u8;
            }
        }
        for h in 0..2 {
            for l in 0..32 {
                let q1 = q[h * 128 + l];
                let q2 = q[h * 128 + 32 + l];
                let q3 = q[h * 128 + 64 + l];
                let q4 = q[h * 128 + 96 + l];
                dst[h * 64 + l] = (q1 & 0xF) | ((q3 & 0xF) << 4);
                dst[h * 64 + 32 + l] = (q2 & 0xF) | ((q4 & 0xF) << 4);
                dst[128 + h * 32 + l] =
                    ((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) | (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6);
            }
        }
    }
    let rocm = grim_backend_rocm::RocmDevice::shared(ord);
    let q6k_dt = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q6K),
    };
    if let Ok(st) = rocm.from_cpu_bytes(&q6k, &Shape::new(vec![v, k]), q6k_dt.clone()) {
        emb.weight = Tensor::new(
            std::sync::Arc::from(st),
            Shape::new(vec![v, k]),
            q6k_dt,
            w.provenance().clone(),
            Device::Rocm(ord),
        );
        rocm.empty_cache();
    }
}

fn quantize_f32_linear_to_q8_0(lin: &mut Linear) {
    use grim_tensor::{ArithType, DType, KQuantScheme, MemoryOps, Shape, Storage, Tensor};
    let w = lin.weight();
    if w.dtype().arith != ArithType::F32 || !matches!(w.dtype().storage, Storage::Native) {
        return;
    }
    let Device::Rocm(ord) = *w.device() else {
        return;
    };
    let dims = w.shape().dims();
    if dims.len() != 2 || dims[1] == 0 || dims[1] % 32 != 0 {
        return;
    }
    let (n, k) = (dims[0], dims[1]);
    let Ok(vals) = w.to_vec_f32() else {
        return;
    };
    let n_blocks = (n * k) / 32;
    let mut q80 = vec![0u8; n_blocks * 34];
    for b in 0..n_blocks {
        let slice = &vals[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in slice {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = if amax > 1e-12 { amax / 127.0 } else { 0.0 };
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let d_f16 = f32_to_f16_le(d);
        let dst = &mut q80[b * 34..(b + 1) * 34];
        dst[0] = d_f16[0];
        dst[1] = d_f16[1];
        for i in 0..32 {
            let q = (slice[i] * inv_d).round().clamp(-127.0, 127.0) as i8;
            dst[2 + i] = q as u8;
        }
    }
    let rocm = grim_backend_rocm::RocmDevice::shared(ord);
    let q80_dt = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q80),
    };
    if let Ok(st) = rocm.from_cpu_bytes(&q80, &Shape::new(vec![n, k]), q80_dt.clone()) {
        let t = Tensor::new(
            std::sync::Arc::from(st),
            Shape::new(vec![n, k]),
            q80_dt,
            w.provenance().clone(),
            Device::Rocm(ord),
        );
        *lin = Linear::from_tensor(t, None);
        if n * k >= 32 * 1024 * 1024 {
            rocm.empty_cache();
        }
    }
}

fn load_f32(ws: &WeightSource<'_>, leaf: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let t = ws.get_f32(Shape::new(shape.to_vec()), leaf).map_err(|e| {
        grim_core::error::Error::Backend(format!("inkling2_loop load '{leaf}' {shape:?}: {e}"))
    })?;
    t.to_vec_f32().map_err(grim_core::error::Error::from)
}

// Layer

/// One decoder layer. `is_full` selects the head geometry; `is_loop` adds the message
/// gates (controllers).

struct TbMoeScratch {
    cap_seq: usize,
    group_expert: std::sync::Arc<dyn grim_tensor::BackendStorage>,
    group_count: std::sync::Arc<dyn grim_tensor::BackendStorage>,
    group_slots: std::sync::Arc<dyn grim_tensor::BackendStorage>,
    group_n_active: std::sync::Arc<dyn grim_tensor::BackendStorage>,
    gu_i8: std::sync::Arc<dyn grim_tensor::BackendStorage>,
    gu_sc: std::sync::Arc<dyn grim_tensor::BackendStorage>,
    gu_dev: std::sync::Arc<dyn grim_tensor::BackendStorage>,
    dn_i8: std::sync::Arc<dyn grim_tensor::BackendStorage>,
    dn_sc: std::sync::Arc<dyn grim_tensor::BackendStorage>,
    out_rows: std::sync::Arc<dyn grim_tensor::BackendStorage>,
}

impl Clone for TbMoeScratch {
    fn clone(&self) -> Self {
        Self {
            cap_seq: self.cap_seq,
            group_expert: std::sync::Arc::clone(&self.group_expert),
            group_count: std::sync::Arc::clone(&self.group_count),
            group_slots: std::sync::Arc::clone(&self.group_slots),
            group_n_active: std::sync::Arc::clone(&self.group_n_active),
            gu_i8: std::sync::Arc::clone(&self.gu_i8),
            gu_sc: std::sync::Arc::clone(&self.gu_sc),
            gu_dev: std::sync::Arc::clone(&self.gu_dev),
            dn_i8: std::sync::Arc::clone(&self.dn_i8),
            dn_sc: std::sync::Arc::clone(&self.dn_sc),
            out_rows: std::sync::Arc::clone(&self.out_rows),
        }
    }
}

#[allow(dead_code)]
pub struct Inkling2LoopLayer {
    // attention (device-resident in ROCm VRAM when loaded on GPU)
    wq: Linear,        // [H -> nq*hd]
    wk: Linear,        // [H -> nkv*hd]
    wv: Linear,        // [H -> nkv*hd]
    o_gate: Linear,    // gate_attn [H -> nq*hd]
    wo: Linear,        // wo_ud [nq*hd -> H]
    sink: Linear,      // attn_sink_proj [H -> nq]
    q_scale: Vec<f32>,   // q_l2_clip.scale [nq, hd]
    rel_scale: Vec<f32>, // rel_l2_clip.scale [nq, d_rel]
    rel_proj: Vec<f32>,  // rel_logits_proj.proj [d_rel, rel_extent]
    q_scale_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    rel_scale_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    rel_proj_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    rel_proj_dev_gpu1: Option<Box<dyn grim_tensor::BackendStorage>>,
    k_conv_static_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    v_conv_static_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    k_conv_proj_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    v_conv_proj_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    attn_sconv_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    mlp_sconv_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    q_norm_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    k_norm_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    mlp_norm_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    router_w_t_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    wr: Linear,        // wr_du [H -> nq*d_rel]
    // k/v short convolutions: static-only (sliding) or static + dynamic (full)
    k_conv_static: Vec<f32>, // [K, nkv*hd] (sliding: conv1d weight transposed)
    v_conv_static: Vec<f32>,
    k_conv_proj: Option<Vec<f32>>, // [nkv*K, H]
    v_conv_proj: Option<Vec<f32>>,
    // post-sublayer static convs
    attn_sconv: Vec<f32>, // [K, H]
    mlp_sconv: Vec<f32>,
    // norms
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    v_norm: Vec<f32>,
    mlp_norm: Vec<f32>,
    // attention-residual queries (shared, held on the model)
    // MoE
    router_w: Vec<f32>, // [E, H]
    // loop message gates (None on non-loop layers): (down, forget, gain) per q/k/v/mlp
    gates: Option<[MessageGate; 4]>,
    // per-layer flags
    is_full: bool,
    is_loop: bool,
    // geometry
    nq: usize,
    nkv: usize,
    hd: usize,
    d_rel: usize,
    rel_extent: usize,
    sliding_window: Option<usize>,
    hidden: usize,
    inter: usize,
    k: usize, // sconv kernel
    /// Optional Neutrino-2 trellis-coded expert bank on `rocm:0`.
    #[allow(dead_code)]
    neutrino_tb: Option<crate::neutrino2_loader::NeutrinoTbExpertBank>,
    /// Optional native NF3/NF4/NF5 attention matrices on `rocm:0` (`GRIM_NEUTRINO_NF_NATIVE=1`).
    wq_nf: Option<crate::neutrino2_loader::NeutrinoNfLinear>,
    wk_nf: Option<crate::neutrino2_loader::NeutrinoNfLinear>,
    wv_nf: Option<crate::neutrino2_loader::NeutrinoNfLinear>,
    o_gate_nf: Option<crate::neutrino2_loader::NeutrinoNfLinear>,
    wo_nf: Option<crate::neutrino2_loader::NeutrinoNfLinear>,
    wr_nf: Option<crate::neutrino2_loader::NeutrinoNfLinear>,
}

struct MessageGate {
    down: Vec<f32>,   // [rank, 2H]
    forget: Vec<f32>, // [H, rank]
    gain: Vec<f32>,   // [H, rank]
    down_t_dev: Option<Box<dyn grim_tensor::BackendStorage>>,   // [2H, rank]
    forget_t_dev: Option<Box<dyn grim_tensor::BackendStorage>>, // [rank, H]
    gain_t_dev: Option<Box<dyn grim_tensor::BackendStorage>>,   // [rank, H]
}

impl MessageGate {
    fn load(ws: &WeightSource<'_>, cfg: &Inkling2LoopConfig, which: &str) -> Result<Self> {
        let cws = ws.scoped("controllers").scoped(which);
        let rank = cfg.loop_gate_rank;
        let h = cfg.hidden_size;
        let down = load_f32(&cws, "down_weight", &[rank, 2 * h])?;
        let forget = load_f32(&cws, "forget_weight", &[h, rank])?;
        let gain = load_f32(&cws, "gain_weight", &[h, rank])?;
        let (down_t_dev, forget_t_dev, gain_t_dev) = if let Device::Rocm(ord) = ws.device() {
            use grim_tensor::CoreTensorOps;
            let rocm = grim_backend_rocm::RocmDevice::shared(ord);
            (
                rocm.from_cpu(&down, &Shape::new(vec![rank, 2 * h]), grim_tensor::DType::F32).ok(),
                rocm.from_cpu(&forget, &Shape::new(vec![h, rank]), grim_tensor::DType::F32).ok(),
                rocm.from_cpu(&gain, &Shape::new(vec![h, rank]), grim_tensor::DType::F32).ok(),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            down,
            forget,
            gain,
            down_t_dev,
            forget_t_dev,
            gain_t_dev,
        })
    }

    fn apply_gpu(
        &self,
        rocm: &grim_backend_rocm::RocmDevice,
        h: &dyn grim_tensor::BackendStorage,
        m: &dyn grim_tensor::BackendStorage,
        eps: f32,
        seq: usize,
        dim: usize,
    ) -> grim_tensor::error::Result<Box<dyn grim_tensor::BackendStorage>> {
        let rank = self.forget.len() / dim;
        let down_w = self.down_t_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("msg_gate down_t_dev".into()))?;
        let forget_w = self.forget_t_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("msg_gate forget_t_dev".into()))?;
        let gain_w = self.gain_t_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("msg_gate gain_t_dev".into()))?;
        let (cat, _) = rocm.inkling2_rmsnorm_pair_concat(h, m, seq, dim, eps)?;
        let g = rocm_linear_f32(rocm, cat.as_ref(), down_w, seq, rank)?;
        let fuse_fg = (2..=8).contains(&seq)
            && rank % 4 == 0
            && !matches!(
                std::env::var("GRIM_MSG_GATE_FG_FUSE").ok().as_deref(),
                Some("0" | "false" | "off" | "no")
            );
        let (f, a) = if fuse_fg {
            let f_buf = grim_backend_rocm::RocmStorage::alloc_gpu(
                &Shape::new(vec![seq, dim]),
                grim_tensor::DType::F32,
                &rocm.allocator_handle(),
                rocm.ordinal(),
            )?;
            let a_buf = grim_backend_rocm::RocmStorage::alloc_gpu(
                &Shape::new(vec![seq, dim]),
                grim_tensor::DType::F32,
                &rocm.allocator_handle(),
                rocm.ordinal(),
            )?;
            rocm.launch_fp32_gemv_4wave_rows_r4_pair(
                g.as_ref(), forget_w, gain_w, &f_buf, &a_buf, seq, dim, rank,
            )?;
            (Box::new(f_buf) as Box<dyn grim_tensor::BackendStorage>, Box::new(a_buf) as Box<dyn grim_tensor::BackendStorage>)
        } else {
            let f = rocm_linear_f32(rocm, g.as_ref(), forget_w, seq, dim)?;
            let a = rocm_linear_f32(rocm, g.as_ref(), gain_w, seq, dim)?;
            (f, a)
        };
        let (out, _) = rocm.inkling2_msg_gate_combine(h, m, f.as_ref(), a.as_ref(), seq * dim)?;
        Ok(out)
    }

    /// `(1 - forget) * h + gain * m`, reference `Inkling2LoopMessageGate::forward`.
    /// `h`/`m` are [seq * dim]; the gate runs per position.
    fn apply(&self, h: &[f32], m: &[f32], eps: f32, dim: usize) -> Vec<f32> {
        let rank = self.forget.len() / dim;
        let seq = h.len() / dim;
        let mut out = vec![0.0f32; h.len()];
        for s in 0..seq {
            let (h_row, m_row) = (&h[s * dim..(s + 1) * dim], &m[s * dim..(s + 1) * dim]);
            let mut gate_in = Vec::with_capacity(2 * dim);
            gate_in.extend_from_slice(&rms_norm(h_row, None, eps, dim));
            gate_in.extend_from_slice(&rms_norm(m_row, None, eps, dim));
            let g = linear(&gate_in, &self.down, rank);
            let f = linear(&g, &self.forget, dim);
            let a = linear(&g, &self.gain, dim);
            for d in 0..dim {
                out[s * dim + d] = (1.0 - f[d].tanh()) * h_row[d] + a[d].tanh() * m_row[d];
            }
        }
        out
    }

}

/// Depthwise causal short convolution, static taps, kernel `K`.
/// `weight` is [K, C] (tap 0 = current token); returns `(conv + residual) / sqrt(K + 1)`.
/// `state` holds up to `K - 1` prior token rows (oldest first) and is updated in place.
fn static_sconv(
    x: &[f32],
    weight: &[f32],
    k: usize,
    seq: usize,
    dim: usize,
    state: &mut Vec<Vec<f32>>,
) -> Vec<f32> {
    let norm = (k as f32 + 1.0).sqrt();
    let prev_len = state.len();
    let mut out = vec![0.0f32; seq * dim];
    for s in 0..seq {
        for tap in 0..k {
            let src_slice: &[f32] = if tap <= s {
                let src = (s - tap) * dim;
                &x[src..src + dim]
            } else {
                let back = tap - s;
                if back <= prev_len {
                    &state[prev_len - back]
                } else {
                    continue;
                }
            };
            let w = &weight[tap * dim..(tap + 1) * dim];
            for (d, o) in out[s * dim..(s + 1) * dim].iter_mut().enumerate() {
                *o += src_slice[d] * w[d];
            }
        }
        for d in 0..dim {
            out[s * dim + d] = (out[s * dim + d] + x[s * dim + d]) / norm;
        }
    }
    if k > 1 {
        let keep = k - 1;
        for s in 0..seq {
            state.push(x[s * dim..(s + 1) * dim].to_vec());
        }
        if state.len() > keep {
            let drop_n = state.len() - keep;
            state.drain(0..drop_n);
        }
    }
    out
}

/// Dynamic short convolution (full-attention k/v): per-token taps
/// `static + weight_proj(dynamic_input)`, shared per key/value head.
/// `(conv + residual) / sqrt(2K + 1)`.
#[allow(clippy::too_many_arguments)]
fn dynamic_sconv(
    x: &[f32],
    dynamic: &[f32],
    static_w: &[f32],
    proj: &[f32],
    k: usize,
    heads: usize,
    seq: usize,
    dim: usize,
    proj_input_dim: usize,
    state: &mut Vec<Vec<f32>>,
) -> Vec<f32> {
    let head_dim = dim / heads;
    let norm = (2.0 * k as f32 + 1.0).sqrt();
    let prev_len = state.len();
    // Per (token, head, tap) the reference adds one proj-derived scalar onto the
    // per-channel static weight: static_weight is [K, dim] (per-channel), the
    // weight_proj contribution is shared across the head's channels.
    let mut out = vec![0.0f32; seq * dim];
    for s in 0..seq {
        let dyn_row = &dynamic[s * proj_input_dim..(s + 1) * proj_input_dim];
        for h in 0..heads {
            // dynamic tap weights for this (token, head): [k]
            let mut taps = vec![0.0f32; k];
            let pw = &proj[(h * k) * proj_input_dim..(h * k + k) * proj_input_dim];
            for t in 0..k {
                taps[t] = dyn_row
                    .iter()
                    .zip(&pw[t * proj_input_dim..(t + 1) * proj_input_dim])
                    .map(|(a, b)| a * b)
                    .sum::<f32>();
            }
            for tap in 0..k {
                let src_slice: &[f32] = if tap <= s {
                    let src = (s - tap) * dim + h * head_dim;
                    &x[src..src + head_dim]
                } else {
                    let back = tap - s;
                    if back <= prev_len {
                        let row = &state[prev_len - back];
                        &row[h * head_dim..(h + 1) * head_dim]
                    } else {
                        continue;
                    }
                };
                let sw = &static_w[tap * dim + h * head_dim..tap * dim + (h + 1) * head_dim];
                for c in 0..head_dim {
                    out[s * dim + h * head_dim + c] += src_slice[c] * (sw[c] + taps[tap]);
                }
            }
            for c in 0..head_dim {
                let idx = s * dim + h * head_dim + c;
                out[idx] = (out[idx] + x[idx]) / norm;
            }
        }
    }
    if k > 1 {
        let keep = k - 1;
        for s in 0..seq {
            state.push(x[s * dim..(s + 1) * dim].to_vec());
        }
        if state.len() > keep {
            let drop_n = state.len() - keep;
            state.drain(0..drop_n);
        }
    }
    out
}

/// conv1d weight [C,1,K] row-major -> tap-major [K,C] with causal reversal
/// (PyTorch causal conv1d multiplies current token `s` by `weight[c, K-1]` -> `tap = 0`).
fn transpose_conv(bytes: Vec<f32>, channels: usize, k: usize) -> Vec<f32> {
    let mut w = vec![0.0f32; k * channels];
    for ci in 0..channels {
        for ki in 0..k {
            w[(k - 1 - ki) * channels + ci] = bytes[ci * k + ki];
        }
    }
    w
}

impl Inkling2LoopLayer {
    fn load(ws: &WeightSource<'_>, cfg: &Inkling2LoopConfig, idx: usize) -> Result<Self> {
        let lws = ws.scoped("layers").scoped(&idx.to_string());
        let aws = lws.scoped("attn");
        let is_full = cfg.layer_is_full[idx];
        let (nq, nkv, hd) = if is_full {
            (
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
            )
        } else {
            (
                cfg.swa_num_attention_heads,
                cfg.swa_num_key_value_heads,
                cfg.swa_head_dim,
            )
        };
        let hidden = cfg.hidden_size;
        let k = cfg.sconv_kernel_size;
        let conv_dim = nkv * hd;

        // wq_du [H -> nq*hd], wk_dv/wv_dv [H -> nkv*hd] kept resident on `ws.device()` (VRAM on ROCm)
        let mut wq = Linear::load_shape(&aws.scoped("wq_du"), [hidden, nq * hd])?;
        let mut wk = Linear::load_shape(&aws.scoped("wk_dv"), [hidden, conv_dim])?;
        let mut wv = Linear::load_shape(&aws.scoped("wv_dv"), [hidden, conv_dim])?;
        let mut o_gate = Linear::load_shape(&aws.scoped("gate_attn"), [hidden, nq * hd])?;
        let mut wo = Linear::load_shape(&aws.scoped("wo_ud"), [nq * hd, hidden])?;
        let mut sink = Linear::load_shape(&aws.scoped("attn_sink_proj"), [hidden, nq])?;
        let q_scale = load_f32(&aws, "q_l2_clip.scale", &[nq, hd])?;
        let rel_scale = load_f32(&aws, "rel_l2_clip.scale", &[nq, cfg.d_rel])?;
        // HF sizes the bias proj [d_rel, rel_extent] with rel_extent = window on
        // sliding layers; GGUF stores it transposed [rel_extent, d_rel].
        let rel_ext = if is_full {
            cfg.rel_extent
        } else {
            cfg.sliding_window_size
        };
        let rel_proj = match load_f32(&aws, "rel_logits_proj.proj", &[cfg.d_rel, rel_ext]) {
            Ok(v) => v,
            Err(_) => {
                let raw = load_f32(&aws, "rel_logits_proj.proj", &[rel_ext, cfg.d_rel])?;
                let mut t = vec![0.0f32; cfg.d_rel * rel_ext];
                for e in 0..rel_ext {
                    for d in 0..cfg.d_rel {
                        t[d * rel_ext + e] = raw[e * cfg.d_rel + d];
                    }
                }
                t
            }
        };
        let mut wr = Linear::load_shape(&aws.scoped("wr_du"), [hidden, nq * cfg.d_rel])?;

        // Capture placement is VRAM-bound: the dense stack is stored twice
        // (weight + private transpose) although only `forward_fused_linear`
        // ever reads the transpose and inkling2 never calls it. Alias instead,
        // reclaiming ~100 MB per layer so the GPU-resident expert banks fit on
        // the base device.
        if capture_placement_enabled_on(&ws.device()) {
            for lin in [&mut wq, &mut wk, &mut wv, &mut o_gate, &mut wo, &mut sink, &mut wr] {
                lin.alias_transpose_to_weight();
            }
            for lin in [&mut wq, &mut wk, &mut wv, &mut o_gate, &mut wo, &mut wr] {
                quantize_f32_linear_to_q8_0(lin);
            }
        }

        // k/v sconv: sliding = fused conv1d weight [C,1,K] (or [C,K] in GGUF);
        // full = static_w [K,C] (or [C,K] in GGUF) + proj [nkv*K, H]
        let load_conv = |scope: &WeightSource<'_>, leaf: &str, c: usize| -> Result<Vec<f32>> {
            if let Ok(v) = load_f32(scope, leaf, &[c, 1, k]) {
                Ok(transpose_conv(v, c, k))
            } else if let Ok(v) = load_f32(scope, leaf, &[c, k]) {
                Ok(transpose_conv(v, c, k))
            } else {
                load_f32(scope, leaf, &[k, c])
            }
        };
        let (k_conv_static, v_conv_static, k_conv_proj, v_conv_proj) = if is_full {
            (
                load_conv(&aws.scoped("k_sconv"), "static_w", conv_dim)?,
                load_conv(&aws.scoped("v_sconv"), "static_w", conv_dim)?,
                Some(load_f32(
                    &aws.scoped("k_sconv"),
                    "weight_proj",
                    &[nkv * k, hidden],
                )?),
                Some(load_f32(
                    &aws.scoped("v_sconv"),
                    "weight_proj",
                    &[nkv * k, hidden],
                )?),
            )
        } else {
            (
                load_conv(&aws.scoped("k_sconv"), "weight", conv_dim)?,
                load_conv(&aws.scoped("v_sconv"), "weight", conv_dim)?,
                None,
                None,
            )
        };

        let attn_sconv = load_conv(&lws.scoped("attn_sconv"), "weight", hidden)?;
        let mlp_sconv = load_conv(&lws.scoped("mlp_sconv"), "weight", hidden)?;

        // norms: sliding layers share attn_norm for q/k/v; full layers have separate
        // q/k/v input norms (no gamma on the value norm).
        let (q_norm, k_norm, v_norm) = if is_full {
            (
                load_f32(&lws.scoped("q_input_norm"), "weight", &[hidden])?,
                load_f32(&lws.scoped("k_input_norm"), "weight", &[hidden])?,
                // v norm has no gamma (`use_value_norm_no_gamma`): loaded as None below.
                Vec::new(),
            )
        } else {
            let shared = load_f32(&lws.scoped("attn_norm"), "weight", &[hidden])?;
            (shared.clone(), shared, Vec::new())
        };
        let mlp_norm = load_f32(&lws.scoped("mlp_norm"), "weight", &[hidden])?;

        let router_w = load_f32(
            &lws.scoped("mlp").scoped("gate"),
            "weight",
            &[cfg.n_routed_experts, hidden],
        )?;

        let is_loop = cfg.loop_layer_index_start <= idx && idx < cfg.loop_layer_index_end;
        let gates = if is_loop {
            Some([
                MessageGate::load(&lws, cfg, "attn")?,
                MessageGate::load(&lws, cfg, "k")?,
                MessageGate::load(&lws, cfg, "v")?,
                MessageGate::load(&lws, cfg, "mlp")?,
            ])
        } else {
            None
        };

        let mut rel_proj_t = vec![0.0f32; rel_ext * cfg.d_rel];
        for d in 0..cfg.d_rel {
            for e in 0..rel_ext {
                rel_proj_t[e * cfg.d_rel + d] = rel_proj[d * rel_ext + e];
            }
        }
        let (
            q_scale_dev,
            rel_scale_dev,
            rel_proj_dev,
            k_conv_static_dev,
            v_conv_static_dev,
            k_conv_proj_dev,
            v_conv_proj_dev,
            attn_sconv_dev,
            mlp_sconv_dev,
            q_norm_dev,
            k_norm_dev,
            mlp_norm_dev,
            router_w_t_dev,
        ) = if let Device::Rocm(ord) = ws.device() {
            use grim_tensor::CoreTensorOps;
            let rocm = grim_backend_rocm::RocmDevice::shared(ord);
            let k_cp_dev = k_conv_proj.as_ref().and_then(|v| {
                let rows = nkv * cfg.sconv_kernel_size;
                rocm.from_cpu(v, &Shape::new(vec![rows, cfg.hidden_size]), grim_tensor::DType::F32).ok()
            });
            let v_cp_dev = v_conv_proj.as_ref().and_then(|v| {
                let rows = nkv * cfg.sconv_kernel_size;
                rocm.from_cpu(v, &Shape::new(vec![rows, cfg.hidden_size]), grim_tensor::DType::F32).ok()
            });
            (
                rocm.from_cpu(&q_scale, &Shape::new(vec![nq, hd]), grim_tensor::DType::F32).ok(),
                rocm.from_cpu(&rel_scale, &Shape::new(vec![nq, cfg.d_rel]), grim_tensor::DType::F32).ok(),
                rocm.from_cpu(&rel_proj_t, &Shape::new(vec![rel_ext, cfg.d_rel]), grim_tensor::DType::F32).ok(),
                rocm.from_cpu(&k_conv_static, &Shape::new(vec![cfg.sconv_kernel_size, nkv * hd]), grim_tensor::DType::F32).ok(),
                rocm.from_cpu(&v_conv_static, &Shape::new(vec![cfg.sconv_kernel_size, nkv * hd]), grim_tensor::DType::F32).ok(),
                k_cp_dev,
                v_cp_dev,
                rocm.from_cpu(&attn_sconv, &Shape::new(vec![cfg.sconv_kernel_size, cfg.hidden_size]), grim_tensor::DType::F32).ok(),
                rocm.from_cpu(&mlp_sconv, &Shape::new(vec![cfg.sconv_kernel_size, cfg.hidden_size]), grim_tensor::DType::F32).ok(),
                rocm.from_cpu(&q_norm, &Shape::new(vec![cfg.hidden_size]), grim_tensor::DType::F32).ok(),
                rocm.from_cpu(&k_norm, &Shape::new(vec![cfg.hidden_size]), grim_tensor::DType::F32).ok(),
                rocm.from_cpu(&mlp_norm, &Shape::new(vec![cfg.hidden_size]), grim_tensor::DType::F32).ok(),
                rocm.from_cpu(&router_w, &Shape::new(vec![cfg.n_routed_experts, cfg.hidden_size]), grim_tensor::DType::F32).ok(),
            )
        } else {
            (None, None, None, None, None, None, None, None, None, None, None, None, None)
        };

        let rel_proj_dev_gpu1 = if is_full
            && matches!(ws.device(), Device::Rocm(0))
            && grim_backend_rocm::vram_info_detailed(1).2 > 0
        {
            use grim_tensor::CoreTensorOps;
            let rocm1 = grim_backend_rocm::RocmDevice::shared(placement_secondary_ord(0));
            rocm1
                .from_cpu(
                    &rel_proj_t,
                    &Shape::new(vec![rel_ext, cfg.d_rel]),
                    grim_tensor::DType::F32,
                )
                .ok()
        } else {
            None
        };

        Ok(Self {
            wq,
            wk,
            wv,
            o_gate,
            wo,
            sink,
            q_scale,
            rel_scale,
            rel_proj,
            q_scale_dev,
            rel_scale_dev,
            rel_proj_dev,
            rel_proj_dev_gpu1,
            k_conv_static_dev,
            v_conv_static_dev,
            k_conv_proj_dev,
            v_conv_proj_dev,
            attn_sconv_dev,
            mlp_sconv_dev,
            q_norm_dev,
            k_norm_dev,
            mlp_norm_dev,
            router_w_t_dev,
            wr,
            k_conv_static,
            v_conv_static,
            k_conv_proj,
            v_conv_proj,
            attn_sconv,
            mlp_sconv,
            q_norm,
            k_norm,
            v_norm,
            mlp_norm,
            router_w,
            gates,
            is_full,
            is_loop,
            nq,
            nkv,
            hd,
            d_rel: cfg.d_rel,
            rel_extent: if is_full {
                cfg.rel_extent
            } else {
                cfg.sliding_window_size
            },
            sliding_window: if is_full {
                None
            } else {
                Some(cfg.sliding_window_size)
            },
            hidden,
            inter: cfg.moe_intermediate_size,
            k,
            neutrino_tb: None,
            wq_nf: None,
            wk_nf: None,
            wv_nf: None,
            o_gate_nf: None,
            wo_nf: None,
            wr_nf: None,
        })
    }
}

// Model

struct ContiguousIq4nlBank {
    w13_bank: Box<dyn grim_tensor::BackendStorage>,
    w2_bank: Box<dyn grim_tensor::BackendStorage>,
    /// `[n_exp]` i32 stored as F32 bits: local bank slot index or `-1` if on peer GPU.
    expert_map: Box<dyn grim_tensor::BackendStorage>,
    /// Host mirror of how many experts `expert_map` actually banks (slot >= 0).
    /// The grouped kernels early-return on a negative slot, so a layer is only
    /// safe on the grouped path when the union over both banks covers every
    /// expert (see `moe_gpu`'s coverage guard).
    covered: usize,
    /// Device ordinal that owns this bank's storage.
    ordinal: usize,
    /// Weight block layout inside `w13_bank` and `w2_bank`. Selects the grouped
    /// dot4 kernel at dispatch (supports mixed pairs like Q3_K w13 + IQ4_NL w2).
    w13_layout: BankLayout,
    w2_layout: BankLayout,
}

/// Opt-in flag for Radiance/Strata-style pointer-table indirection (`GRIM_INKLING2_EXPERT_PTRS=1`).
#[allow(dead_code)]
fn expert_ptrs_enabled() -> bool {
    matches!(
        std::env::var("GRIM_INKLING2_EXPERT_PTRS").ok().as_deref(),
        Some("1" | "true" | "TRUE" | "on" | "ON")
    )
}

/// Radiance/Strata-style per-layer device pointer table (`w13_ptrs[e]`, `w2_ptrs[e]`).
/// Lets a captured graph keep fixed table pointers while individual experts are
/// promoted/demoted between `rocm:0` hot slots and `rocm:1` cold peer storage
/// between replays with zero graph recapture.
#[allow(dead_code)]
struct ExpertPtrTable {
    w13_ptrs_dev: Box<dyn grim_tensor::BackendStorage>,
    w2_ptrs_dev: Box<dyn grim_tensor::BackendStorage>,
    host_w13_ptrs: Vec<u64>,
    host_w2_ptrs: Vec<u64>,
    /// Maps each `rocm:0` hot slot index -> global expert ID currently resident there.
    slot_owner: Vec<Option<usize>>,
    ordinal: usize,
}

#[allow(dead_code)]
impl ExpertPtrTable {
    fn alloc(ordinal: usize, n_exp: usize, hot_slots: usize) -> Option<Self> {
        use grim_tensor::CoreTensorOps;
        let rocm = grim_backend_rocm::RocmDevice::shared(ordinal);
        let bytes = n_exp.checked_mul(8)?;
        let w13_ptrs_dev = rocm
            .zeros(&Shape::new(vec![bytes]), grim_tensor::DType::U8)
            .ok()?;
        let w2_ptrs_dev = rocm
            .zeros(&Shape::new(vec![bytes]), grim_tensor::DType::U8)
            .ok()?;
        Some(Self {
            w13_ptrs_dev,
            w2_ptrs_dev,
            host_w13_ptrs: vec![0u64; n_exp],
            host_w2_ptrs: vec![0u64; n_exp],
            slot_owner: vec![None; hot_slots],
            ordinal,
        })
    }

    fn set_expert_ptrs(&mut self, expert_id: usize, w13_ptr: u64, w2_ptr: u64) {
        if let Some(p) = self.host_w13_ptrs.get_mut(expert_id) {
            *p = w13_ptr;
        }
        if let Some(p) = self.host_w2_ptrs.get_mut(expert_id) {
            *p = w2_ptr;
        }
    }

    fn sync_table_to_device(&self) -> grim_tensor::error::Result<()> {
        use grim_tensor::MemoryOps;
        let rocm = grim_backend_rocm::RocmDevice::shared(self.ordinal);
        let w13_bytes: Vec<u8> = self
            .host_w13_ptrs
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let w2_bytes: Vec<u8> = self
            .host_w2_ptrs
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        if let (Some(dst13), Some(dst2)) = (
            self.w13_ptrs_dev.device_ptr(),
            self.w2_ptrs_dev.device_ptr(),
        ) {
            let src13 = rocm.from_cpu_bytes(&w13_bytes, &Shape::new(vec![w13_bytes.len()]), grim_tensor::DType::U8)?;
            let src2 = rocm.from_cpu_bytes(&w2_bytes, &Shape::new(vec![w2_bytes.len()]), grim_tensor::DType::U8)?;
            if let (Some(sp13), Some(sp2)) = (src13.device_ptr(), src2.device_ptr()) {
                rocm.copy_via_direct_if_possible(self.ordinal as i32, self.ordinal as i32, sp13 as *const std::ffi::c_void, dst13 as *mut std::ffi::c_void, w13_bytes.len())
                    .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                rocm.copy_via_direct_if_possible(self.ordinal as i32, self.ordinal as i32, sp2 as *const std::ffi::c_void, dst2 as *mut std::ffi::c_void, w2_bytes.len())
                    .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            }
        }
        Ok(())
    }

    /// Build a pointer table over an existing `(gpu0, gpu1)` bank pair,
    /// pointing hot experts at `gpu0` VRAM and cold experts at `gpu1`'s
    /// peer-mapped address. Enables P2P access once (outside capture).
    fn from_contiguous_banks(
        ordinal: usize,
        n_exp: usize,
        bpe13: usize,
        bpe2: usize,
        g0_map: &[i32],
        g0_w13_base: u64,
        g0_w2_base: u64,
        g1_map: &[i32],
        g1_w13_base: u64,
        g1_w2_base: u64,
    ) -> grim_tensor::error::Result<Option<Self>> {
        if g1_w13_base != 0 {
            let _ = grim_backend_rocm::peer_access::enable_peer_access(ordinal as i32, 1);
        }
        let hot_slots = g0_map.iter().filter(|&&v| v >= 0).count();
        let Some(mut tbl) = Self::alloc(ordinal, n_exp, hot_slots) else {
            return Ok(None);
        };
        for e in 0..n_exp {
            if let Some(&slot) = g0_map.get(e) {
                if slot >= 0 {
                    let s = slot as usize;
                    tbl.set_expert_ptrs(
                        e,
                        g0_w13_base + (s * bpe13) as u64,
                        g0_w2_base + (s * bpe2) as u64,
                    );
                    if let Some(owner) = tbl.slot_owner.get_mut(s) {
                        *owner = Some(e);
                    }
                    continue;
                }
            }
            if let Some(&slot) = g1_map.get(e) {
                if slot >= 0 && g1_w13_base != 0 && g1_w2_base != 0 {
                    let s = slot as usize;
                    tbl.set_expert_ptrs(
                        e,
                        g1_w13_base + (s * bpe13) as u64,
                        g1_w2_base + (s * bpe2) as u64,
                    );
                }
            }
        }
        tbl.sync_table_to_device()?;
        Ok(Some(tbl))
    }

    fn w13_ptrs_rocm(&self) -> Option<&grim_backend_rocm::RocmStorage> {
        inkling2_rocm_storage(self.w13_ptrs_dev.as_ref())
    }

    fn w2_ptrs_rocm(&self) -> Option<&grim_backend_rocm::RocmStorage> {
        inkling2_rocm_storage(self.w2_ptrs_dev.as_ref())
    }

    /// Rebalance hot/cold expert pointers between replays using a per-expert
    /// hit-count histogram (`heat`). Swaps the coldest resident `rocm:0` slot
    /// with the hottest cold expert when its heat exceeds `min_delta`.
    #[allow(dead_code)]
    fn maybe_rebalance_from_heat(&mut self, heat: &[u64], min_delta: u64) -> grim_tensor::error::Result<usize> {
        if self.slot_owner.is_empty() || heat.len() < self.host_w13_ptrs.len() {
            return Ok(0);
        }
        let mut resident = vec![false; self.host_w13_ptrs.len()];
        for opt in &self.slot_owner {
            if let Some(e) = *opt {
                if let Some(r) = resident.get_mut(e) {
                    *r = true;
                }
            }
        }
        let coldest = self
            .slot_owner
            .iter()
            .enumerate()
            .filter_map(|(s, opt)| opt.map(|e| (s, e, heat[e])))
            .min_by_key(|&(_, _, h)| h);
        let hottest_cold = (0..self.host_w13_ptrs.len())
            .filter(|&e| !resident[e] && self.host_w13_ptrs[e] != 0)
            .map(|e| (e, heat[e]))
            .max_by_key(|&(_, h)| h);
        let (Some((slot_idx, cold_e, cold_h)), Some((hot_e, hot_h))) = (coldest, hottest_cold) else {
            return Ok(0);
        };
        if hot_h <= cold_h.saturating_add(min_delta) {
            return Ok(0);
        }
        self.host_w13_ptrs.swap(cold_e, hot_e);
        self.host_w2_ptrs.swap(cold_e, hot_e);
        self.slot_owner[slot_idx] = Some(hot_e);
        self.sync_table_to_device()?;
        Ok(1)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BankLayout {
    Iq1S,
    Iq3S,
    Iq3Xxs,
    Iq2S,
    Iq2Xs,
    Iq2Xxs,
    Q2_0,
    Iq4Nl,
    Q80,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
}

impl BankLayout {
    fn from_storage(s: &grim_tensor::Storage) -> Option<Self> {
        let layout = match s {
            grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::IQ1S) => Self::Iq1S,
            grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::IQ3S) => Self::Iq3S,
            grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::IQ3XXS) => Self::Iq3Xxs,
            grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::IQ2S) => Self::Iq2S,
            grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::IQ2XS) => Self::Iq2Xs,
            grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::IQ2XXS) => Self::Iq2Xxs,
            grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::Q2_0) => Self::Q2_0,
            grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::IQ4NL) => Self::Iq4Nl,
            grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::Q80) => Self::Q80,
            grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::Q3K) => Self::Q3K,
            grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::Q4K) => Self::Q4K,
            grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::Q5K) => Self::Q5K,
            grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::Q6K) => Self::Q6K,
            _ => return None,
        };
        if let Ok(dis) = std::env::var("GRIM_BANK_DISABLE") {
            let tag = format!("{layout:?}").to_ascii_uppercase();
            if dis.split(',').any(|p| p.trim().eq_ignore_ascii_case("ALL") || p.trim().to_ascii_uppercase() == tag) {
                return None;
            }
        }
        Some(layout)
    }

    fn kernel_name(self) -> &'static str {
        match self {
            Self::Iq1S => "grim_dot4_iq1s_q81_moe_grouped_bank",
            Self::Iq3S => "grim_dot4_iq3s_q81_moe_grouped_bank",
            Self::Iq3Xxs => "grim_dot4_iq3xxs_q81_moe_grouped_bank",
            Self::Iq2S => "grim_dot4_iq2s_q81_moe_grouped_bank",
            Self::Iq2Xs => "grim_dot4_iq2xs_q81_moe_grouped_bank",
            Self::Iq2Xxs => "grim_dot4_iq2xxs_q81_moe_grouped_bank",
            Self::Q2_0 => {
                if std::env::var("GRIM_GSQ_BIAS").as_deref() == Ok("2") {
                    "grim_dot4_q2_0_bias2_q81_moe_grouped_bank"
                } else {
                    "grim_dot4_q2_0_q81_moe_grouped_bank"
                }
            }
            Self::Iq4Nl => {
                if grim_backend_rocm::kernels::ghost_raven::moe_ghost_raven_enabled() {
                    "grim_ghost_raven_iq4nl_q81_moe_grouped"
                } else {
                    "grim_dot4_iq4nl_q81_moe_grouped"
                }
            }
            Self::Q80 => "grim_dot4_q80_q81_moe_grouped",
            Self::Q3K => {
                if grim_backend_rocm::kernels::ghost_raven::moe_ghost_raven_enabled() {
                    "grim_ghost_raven_q3k_q81_moe_grouped"
                } else {
                    "grim_dot4_q3k_q81_moe_grouped"
                }
            }
            Self::Q4K => "grim_dot4_q4k_q81_moe_grouped",
            Self::Q5K => "grim_dot4_q5k_q81_moe_grouped",
            Self::Q6K => "grim_dot4_q6k_q81_moe_grouped",
        }
    }
}

/// Contiguous per-GPU NVFP4 expert bank (`grim_nvfp4_moe_grouped`): packed
/// 9-byte-per-16 planes for the tier's experts concatenated in slot order.
struct ContiguousNvFp4Bank {
    w13_bank: Box<dyn grim_tensor::BackendStorage>,
    w2_bank: Box<dyn grim_tensor::BackendStorage>,
    /// `[n_exp]` i32 stored as F32 bits: local bank slot index or `-1` if on peer GPU.
    expert_map: Box<dyn grim_tensor::BackendStorage>,
    /// Host mirror of how many experts `expert_map` actually banks (slot >= 0).
    /// See `ContiguousIq4nlBank::covered`.
    covered: usize,
    /// Device ordinal that owns this bank's storage.
    ordinal: usize,
    /// `[slots]` per-slot second-level scale (amax/2688) for the w13 plane.
    slot_scale13: Box<dyn grim_tensor::BackendStorage>,
    /// `[slots]` per-slot second-level scale for the w2 plane.
    slot_scale2: Box<dyn grim_tensor::BackendStorage>,
}

/// Per-layer, per-expert packed GPU VRAM handles (GPU 0 = hot / looped core,
/// GPU 1 = inactive / cold, routed via `[1, H]` activation transfer).
struct LayerGpuExpertBank {
    experts: Vec<Option<(Device, Linear, Linear)>>,
    iq4nl_gpu0: Option<ContiguousIq4nlBank>,
    iq4nl_gpu1: Option<(usize, ContiguousIq4nlBank)>,
    nvfp4_gpu0: Option<ContiguousNvFp4Bank>,
    nvfp4_gpu1: Option<(usize, ContiguousNvFp4Bank)>,
    #[allow(dead_code)]
    expert_ptrs: Option<ExpertPtrTable>,
}

pub struct Inkling2Loop {
    pub cfg: Inkling2LoopConfig,
    pub device: Device,
    /// Repeat-penalty realign (rp>1.0): when the pipeline commits a token
    /// other than the raw argmax the drafter conditioned on, the next window's
    /// drafts must extend the COMMITTED token. The wrapper's
    /// `realign_after_emission` seam lands here; consumed (and cleared) by
    /// `predict_mtp_tokens_after_forward`. Every penalty flip otherwise
    /// poisons a whole verify window (drafts extend a token never emitted).
    emitted_override: std::sync::Mutex<Option<u32>>,
    embed: Embedding,     // [vocab, H] (device-resident in ROCm VRAM)
    embed_norm: Vec<f32>, // [H]
    embed_norm_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    layers: Vec<Inkling2LoopLayer>,
    attn_queries: Vec<Vec<f32>>, // per layer: [2304] or [3, 2304] (flattened)
    attn_queries_dev: Vec<Option<Box<dyn grim_tensor::BackendStorage>>>,
    /// Capture placement: GPU1 copies for loop-layer slots (empty otherwise).
    attn_queries_dev1: Vec<Option<Box<dyn grim_tensor::BackendStorage>>>,
    mlp_queries: Vec<Vec<f32>>,  // per layer: [2304]
    mlp_queries_dev: Vec<Option<Box<dyn grim_tensor::BackendStorage>>>,
    /// Capture placement: GPU1 copies for loop-layer slots.
    mlp_queries_dev1: Vec<Option<Box<dyn grim_tensor::BackendStorage>>>,
    /// message_input query rows: [n_loop_layers, 4, H], assembled from
    /// middle_cycle_cross_pass_queries + middle_cycle_cross_pass_kv_queries.
    message_queries: Vec<Vec<f32>>,
    message_queries_dev: Vec<Option<Box<dyn grim_tensor::BackendStorage>>>,
    /// Capture placement: GPU1 copies (message pooling runs in the GPU1 segment).
    message_queries_dev1: Vec<Option<Box<dyn grim_tensor::BackendStorage>>>,
    output_query: Vec<f32>, // [H]
    output_query_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    final_norm: Vec<f32>,   // [H]
    final_norm_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    unembed: Linear,        // [H -> vocab_size] (device-resident in ROCm VRAM)
    /// router bias (mlp.gate.bias). The HF reference ignores it (zero buffer), but
    /// the TML checkpoint ships it; calibration knob until HF parity on the real
    /// checkpoint settles the question.
    router_bias: Vec<Vec<f32>>,
    /// Shared Neutrino-2 `trellis_codebook` (`I32 [1024]`) on `rocm:0` when loaded
    /// from `neutrino-2-packed.gguf`.
    #[allow(dead_code)]
    trellis_codebook_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    /// Shared Neutrino-2 `nf_table` (`I32 [1347]`) on `rocm:0` when `GRIM_NEUTRINO_NF_NATIVE=1`.
    nf_table_dev: Option<std::sync::Arc<dyn grim_tensor::BackendStorage>>,
    /// Reusable `(cap_rows, rot_i8 [cap_rows * 3072 B], rot_sc [cap_rows * 48 f32])` scratch for `nf_gemv_i8_dot4`.
    nf_rot_scratch: std::sync::Mutex<Option<(usize, std::sync::Arc<dyn grim_tensor::BackendStorage>, std::sync::Arc<dyn grim_tensor::BackendStorage>)>>,
    /// Reusable scratch buffers for expert-grouped `tb_moe_grouped_i8_dot4` (zero per-layer allocs).
    tb_moe_scratch: std::sync::Mutex<Option<TbMoeScratch>>,
    router_bias_dev: Vec<Option<Box<dyn grim_tensor::BackendStorage>>>,
    /// Capture placement: GPU1 copies for loop-layer slots.
    router_bias_dev1: Vec<Option<Box<dyn grim_tensor::BackendStorage>>>,
    /// packed expert bytes + scales per layer (dequanted on demand);
    /// layers 0..19 are NVFP4, layers 20..23 are MXFP8 (mixed per model README)
    expert_w13: Vec<RawTensor>,
    expert_w13_scale: Vec<RawTensor>,
    expert_w2: Vec<RawTensor>,
    expert_w2_scale: Vec<RawTensor>,
    /// per-expert NVFP4 second-level scale amax[e]/denominator (1.0 for MXFP8)
    expert_w13_second: Vec<Vec<f32>>,
    expert_w2_second: Vec<Vec<f32>>,
    expert_fmt: Vec<ExpertFormat>,
    /// Packed bytes of one layer's routed experts (w13 + w2 + their scales),
    /// captured before host tensors are dropped after a full GPU upload, so the
    /// shared byte model stays size-aware for fully-banked layers too.
    expert_packed_bytes: Vec<u64>,
    /// 4-tier heterogeneous MoE expert placement (PrimaryGpu -> SecondaryGpu -> PinnedRam -> NvmeSpill)
    /// weighted 3:1 in favor of looped core layers `loop_layer_index_start..loop_layer_index_end`.
    expert_placement: std::sync::Mutex<TieredExpertPlacement>,
    /// Contiguous per-layer, per-GPU packed expert VRAM banks (GPU 0 = hot / looped core,
    /// GPU 1 = inactive / cold).
    expert_gpu_banks: Vec<LayerGpuExpertBank>,
    /// Decode-graph state: moved-out session slots + host mirror while a
    /// captured graph is live (attach -> capture -> replay -> return).
    graph_state: std::sync::Mutex<Option<Inkling2GraphState>>,
    /// Device pointer to graph attention scalars (set at attach; read by
    /// attention_gpu without locking graph_state, which the capture step holds).
    graph_scalars_ptrs: [std::sync::atomic::AtomicU64; 2],
    /// Capture carve arenas, one per segment device (allocated outside capture).
    pub capture_scratch: std::sync::Mutex<Vec<(usize, Box<dyn grim_tensor::BackendStorage>)>>,
    /// GRIM_INKLING2_CAPTURE_PLACEMENT=1 at load: loop layers relocated to
    /// GPU1; ALL paths (eager, prefill, capture) route per segment.
    pub capture_placement: bool,
    /// Default gate/up layout for `w13`: `true` (interleaved) for safetensors packed U8 experts,
    /// `false` (concatenated `[gate, up]`) for GGUF `ffn_gate_up_exps`.
    w13_interleaved_default: bool,
    /// Optional folded 3-layer DFlare MTP speculative draft head (`mtp.*` inside `.grim`).
    pub mtp_head: Option<Inkling2MtpHead>,
    /// Intermediate hidden states `(base_pos, seq, [n_targets][seq * H])` at `target_layer_ids`
    /// (`[5, 23, 41, 48]`) captured during forward for `MtpDepthProvider`.
    last_mtp_hiddens: std::sync::Mutex<(usize, usize, Vec<Vec<f32>>)>,
    dflash2_taps_enabled: std::sync::atomic::AtomicBool,
    /// `GRIM_INKLING2_ROUTE_HIST=1`: per-device `[num_layers * num_experts]` U32
    /// router top-k histograms, accumulated on the device and read back once via
    /// [`Inkling2Loop::read_route_hist`]. Empty when disabled.
    route_hist_dev: Vec<(usize, Box<dyn grim_tensor::BackendStorage>)>,
    /// Last cumulative histogram returned by `read_route_hist`, to derive the
    /// per-step delta for decaying heat without a second readback.
    route_hist_last: std::sync::Mutex<Option<Vec<Vec<u64>>>>,
}

/// Quantized K8V4 KV entry for a single token's KV heads (used on the 8 full-attention
/// slots when `GRIM_KV_ARENA=k8v4` is active, reducing 262k/512k/1M KV memory by ~5.3x
/// vs f32: 1 byte/elem for K + 0.5 bytes/elem for V).
#[derive(Clone)]
struct K8V4TokenKv {
    k_q: Vec<i8>,     // [nkv * hd]
    k_scale: Vec<f32>, // [nkv]
    v_q: Vec<u8>,     // [nkv * hd / 2] (two 4-bit signed nibbles per byte)
    v_scale: Vec<f32>, // [nkv]
    /// Per-head min/max K summary for Quest sparse attention block scoring.
    #[allow(dead_code)]
    k_min: Vec<f32>,  // [nkv]
    #[allow(dead_code)]
    k_max: Vec<f32>,  // [nkv]
}

impl K8V4TokenKv {
    fn encode(kh: &[Vec<f32>], vh: &[Vec<f32>]) -> Self {
        let nkv = kh.len();
        let hd = kh[0].len();
        let mut k_q = Vec::with_capacity(nkv * hd);
        let mut k_scale = Vec::with_capacity(nkv);
        let mut k_min = Vec::with_capacity(nkv);
        let mut k_max = Vec::with_capacity(nkv);
        let mut v_q = Vec::with_capacity(nkv * (hd / 2));
        let mut v_scale = Vec::with_capacity(nkv);

        for h in 0..nkv {
            let mut amax_k = 0.0f32;
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &x in &kh[h] {
                amax_k = amax_k.max(x.abs());
                mn = mn.min(x);
                mx = mx.max(x);
            }
            let sk = if amax_k > 0.0 { amax_k / 127.0 } else { 1.0 };
            let inv_sk = 1.0 / sk;
            k_scale.push(sk);
            k_min.push(mn);
            k_max.push(mx);
            for &x in &kh[h] {
                k_q.push((x * inv_sk).round().clamp(-127.0, 127.0) as i8);
            }

            let mut amax_v = 0.0f32;
            for &x in &vh[h] {
                amax_v = amax_v.max(x.abs());
            }
            let sv = if amax_v > 0.0 { amax_v / 7.0 } else { 1.0 };
            let inv_sv = 1.0 / sv;
            v_scale.push(sv);
            for pair in vh[h].chunks_exact(2) {
                let q0 = ((pair[0] * inv_sv).round().clamp(-7.0, 7.0) as i8 + 8) as u8 & 0x0F;
                let q1 = ((pair[1] * inv_sv).round().clamp(-7.0, 7.0) as i8 + 8) as u8 & 0x0F;
                v_q.push(q0 | (q1 << 4));
            }
        }
        Self {
            k_q,
            k_scale,
            v_q,
            v_scale,
            k_min,
            k_max,
        }
    }

    fn dot_k(&self, kv_h: usize, hd: usize, qh: &[f32]) -> f32 {
        let base = kv_h * hd;
        let s = self.k_scale[kv_h];
        let mut acc = 0.0f32;
        for d in 0..hd {
            acc += qh[d] * (self.k_q[base + d] as f32);
        }
        acc * s
    }

    fn accum_v(&self, kv_h: usize, hd: usize, weight: f32, out: &mut [f32]) {
        let base = kv_h * (hd / 2);
        let ws = weight * self.v_scale[kv_h];
        for p in 0..(hd / 2) {
            let b = self.v_q[base + p];
            let v0 = ((b & 0x0F) as i32 - 8) as f32;
            let v1 = ((b >> 4) as i32 - 8) as f32;
            out[2 * p] += ws * v0;
            out[2 * p + 1] += ws * v1;
        }
    }
}

/// GPU-resident KV arena for a single `(layer, pass)` slot on ROCm.
/// - Sliding-window slots (40 slots): compact F16 buffer (`[cap, nkv, hd]`, `2 B/elem`),
///   automatically compacted when `len + seq > cap` so VRAM stays ~2 MiB/slot (~84 MiB total).
/// - Full-attention slots (8 slots): K8V4 (`Q8_1` 36 B/32-elem K + `Q4_1` 20 B/32-elem V)
///   distributed across GPU 0 and GPU 1 (`1.75 GiB/GPU` at 262k, `3.50 GiB/GPU` at 512k).
struct Inkling2GpuKvArena {
    ordinal: usize,
    is_k8v4: bool,
    /// True when Grim's central `GRIM_KV_ARENA=kv4` is active (20 B K + 20 B V per 32 elems).
    is_kv4: bool,
    /// f32 storage + f32 math (precision path; mutually exclusive with is_k8v4)
    is_f32: bool,
    nkv: usize,
    hd: usize,
    cap: usize,
    len: usize,
    /// For F16: `k_buf`/`v_buf` are `[cap * nkv * hd * 2]` U8 (fp16 bytes).
    /// For K8V4: `k_buf` is `[cap * nkv * (hd/32) * 36]` U8 (`Q8_1`),
    ///           `v_buf` is `[cap * nkv * (hd/32) * 20]` U8 (`Q4_1`).
    k_buf: Box<dyn grim_tensor::BackendStorage>,
    v_buf: Box<dyn grim_tensor::BackendStorage>,
}

/// Process-wide counters for peer-to-peer (cross-device) copies and the
/// stream synchronizations that order them. Snapshot with [`p2p_counters`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct P2pCounters {
    /// Successful P2P copies issued.
    pub calls: u64,
    /// Bytes moved by those copies.
    pub bytes: u64,
    /// Stream synchronizations issued to order a peer block.
    pub syncs: u64,
}

static P2P_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static P2P_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static P2P_SYNCS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Snapshot the process-wide P2P copy/sync counters (monotonic; never reset).
pub fn p2p_counters() -> P2pCounters {
    P2pCounters {
        calls: P2P_CALLS.load(std::sync::atomic::Ordering::Relaxed),
        bytes: P2P_BYTES.load(std::sync::atomic::Ordering::Relaxed),
        syncs: P2P_SYNCS.load(std::sync::atomic::Ordering::Relaxed),
    }
}

/// Eager tier-plan mode: usage-weighted tier planning is active only on the
/// eager ROCm path (`GRIM_INKLING2_CAPTURE_PLACEMENT=0`). Capture placement
/// keeps whole-layer residency, so capture replay has no tier-plan consumer.
pub fn eager_tier_plan_mode() -> bool {
    !capture_placement_enabled()
        && (residency_mode() == Inkling2Residency::Hybrid
            || std::env::var("GRIM_MOE_TIER_PLAN").as_deref() == Ok("1"))
}

/// `GRIM_INKLING2_ROUTE_HIST=1` enables the device-side routing record (C3).
/// In eager tier-plan mode it is on by default (one readback per step, not per
/// layer) to feed decaying heat; elsewhere it is off unless explicitly opted in
/// for `--save-heat` / histogram tests. `GRIM_INKLING2_ROUTE_HIST=0` opts out.
pub fn route_hist_enabled() -> bool {
    match std::env::var("GRIM_INKLING2_ROUTE_HIST").ok().as_deref() {
        Some("0" | "false" | "off" | "OFF" | "FALSE") => false,
        Some("1" | "true" | "TRUE" | "on" | "ON") => true,
        _ => eager_tier_plan_mode(),
    }
}

/// `GRIM_INKLING2_PEER_ROWS=1` (default OFF): a peer card returns its raw
/// `[k_top, hidden]` rows and the executing device reduces once in fixed k
/// order, so the MoE result cannot depend on the expert partition (C4).
fn peer_rows_combine_enabled() -> bool {
    matches!(
        std::env::var("GRIM_INKLING2_PEER_ROWS").as_deref(),
        Ok("1" | "true" | "on")
    )
}

/// Count one stream synchronization that orders a peer block.
fn note_p2p_sync() {
    P2P_SYNCS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Copy an F32 `BackendStorage` directly between two ROCm devices via P2P DMA
/// (`copy_via_direct_if_possible`), falling back to host staging only if device pointers
/// are unavailable.
fn p2p_copy_f32_storage(
    src_ord: usize,
    dst_rocm: &grim_backend_rocm::RocmDevice,
    dst_ord: usize,
    src_st: &dyn grim_tensor::BackendStorage,
    shape: &Shape,
) -> grim_tensor::error::Result<Box<dyn grim_tensor::BackendStorage>> {
    let elems: usize = shape.dims().iter().product();
    let r = p2p_copy_f32_storage_impl(src_ord, dst_rocm, dst_ord, src_st, shape);
    if r.is_ok() {
        let calls = P2P_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let bytes = P2P_BYTES
            .fetch_add((elems * 4) as u64, std::sync::atomic::Ordering::Relaxed)
            + (elems * 4) as u64;
        if calls % 256 == 0 && std::env::var_os("GRIM_MTP_DEBUG").is_some() {
            eprintln!("[p2p] calls={calls} bytes={bytes}");
        }
    }
    r
}

fn p2p_copy_f32_storage_impl(
    src_ord: usize,
    dst_rocm: &grim_backend_rocm::RocmDevice,
    dst_ord: usize,
    src_st: &dyn grim_tensor::BackendStorage,
    shape: &Shape,
) -> grim_tensor::error::Result<Box<dyn grim_tensor::BackendStorage>> {
    use grim_tensor::CoreTensorOps;
    let elems: usize = shape.dims().iter().product();
    let len_bytes = elems * 4;
    if let Some(src_rocm_st) = src_st
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
    {
        if let Some(src_ptr) = src_rocm_st.device_ptr_u64() {
            let dst = dst_rocm.zeros(shape, grim_tensor::DType::F32)?;
            if let Some(dst_rocm_st) = dst
                .as_any()
                .downcast_ref::<grim_backend_rocm::RocmStorage>()
            {
                if let Some(dst_ptr) = dst_rocm_st.device_ptr_u64() {
                    dst_rocm.copy_via_direct_if_possible(
                        src_ord as i32,
                        dst_ord as i32,
                        src_ptr as *const std::ffi::c_void,
                        dst_ptr as *mut std::ffi::c_void,
                        len_bytes,
                    )?;
                    return Ok(dst);
                }
            }
        }
    }
    // Host bounce = D2H + H2D, both illegal inside a capture bracket and
    // invisible to the graph. Fail closed instead of silently executing.
    if dst_rocm.is_capturing() {
        return Err(grim_tensor::error::Error::Backend(
            "p2p_copy_f32_storage: host bounce is not capture-safe (source is not a GPU buffer)"
                .into(),
        ));
    }
    let host = src_st.to_cpu_vec_f32()?;
    dst_rocm.from_cpu(&host, shape, grim_tensor::DType::F32)
}

/// Run one grouped-bank body per bank on the bank's owning device.
///
/// The token's activation/ids/weights are crossed to a peer only when the
/// bank's owner differs from the executing ordinal; a bank that already lives
/// on the executing ordinal runs in place. When EVERY bank lives on the
/// executing ordinal the cross-device leg is skipped entirely: the legacy code
/// copied a device's activations onto itself (4 copies + 2 syncs per
/// layer-pass) just to run the bank on the same card.
///
/// `run` writes its output into the given `[1, out_elems]` buffer on the device
/// it is handed (a `[k_top, hidden]` rows buffer for the C4 combine). `x_elems`
/// is the width of the INPUT activation (`x_tok` is `[1, x_elems]`) and is
/// independent of `out_elems`: the C4 rows arm reads a `hidden`-wide token but
/// writes `k_top * hidden` rows. Contributions from every bank - local or peer
/// - accumulate into one buffer: whichever bank runs first establishes the
/// base and later banks add, so a peer add can never be overwritten by a
/// subsequent local write. The combine order is fixed by `banks` order.
///
/// `GRIM_INKLING2_PEER_SKIP=0` restores the legacy always-cross behavior for
/// A/B measurement.
#[allow(clippy::too_many_arguments)]
fn run_grouped_banks_routed<B, F>(
    rocm0: &grim_backend_rocm::RocmDevice,
    banks: &[(usize, bool, &B)],
    x_elems: usize,
    out_elems: usize,
    k_top: usize,
    x_tok: &dyn grim_tensor::BackendStorage,
    ids_tok: &dyn grim_tensor::BackendStorage,
    wts_tok: &dyn grim_tensor::BackendStorage,
    out_tok: &dyn grim_tensor::BackendStorage,
    mut run: F,
) -> grim_tensor::error::Result<()>
where
    F: FnMut(
        &grim_backend_rocm::RocmDevice,
        &B,
        &dyn grim_tensor::BackendStorage,
        &dyn grim_tensor::BackendStorage,
        &dyn grim_tensor::BackendStorage,
        &dyn grim_tensor::BackendStorage,
    ) -> grim_tensor::error::Result<()>,
{
    use grim_tensor::{CoreTensorOps, MemoryOps};
    let exec = rocm0.ordinal();
    let peer_skip = std::env::var("GRIM_INKLING2_PEER_SKIP").as_deref() != Ok("0");
    // Legacy (A/B) arm: the secondary bank crosses unconditionally, exactly as
    // it did before the exact-skip; the primary bank stays on the executing
    // device. Exact-skip arm: every bank whose owner is the executing ordinal
    // stays, the rest cross to their owner.
    let wants_cross = |ord: usize, secondary: bool| {
        if peer_skip { ord != exec } else { secondary }
    };
    let cross_needed = banks.iter().any(|(ord, sec, _)| wants_cross(*ord, *sec));
    let use_host_sync =
        std::env::var("GRIM_INKLING2_PEER_SYNC").as_deref() == Ok("host");
    if cross_needed && rocm0.is_capturing() {
        return Err(grim_tensor::error::Error::Backend(
            "run_grouped_banks_routed: cross-device expert bank read is illegal during stream capture"
                .into(),
        ));
    }
    if cross_needed && !rocm0.is_capturing() && use_host_sync {
        note_p2p_sync();
        rocm0.synchronize();
    }
    // True once `out_tok` holds a contribution (local OR peer). The first
    // writer establishes the base; every later bank adds.
    let mut have_out = false;
    for (ord, sec, bank) in banks.iter() {
        if !wants_cross(*ord, *sec) {
            if !have_out {
                run(rocm0, bank, x_tok, ids_tok, wts_tok, out_tok)?;
                have_out = true;
            } else {
                // reduce_w overwrites its output: stage then add.
                let tmp = rocm0.zeros(&Shape::new(vec![1, out_elems]), grim_tensor::DType::F32)?;
                run(rocm0, bank, x_tok, ids_tok, wts_tok, tmp.as_ref())?;
                rocm0.inkling2_add_inplace(out_tok, tmp.as_ref(), out_elems)?;
            }
            continue;
        }
        let peer = grim_backend_rocm::RocmDevice::shared(*ord);
        if !use_host_sync {
            grim_backend_rocm::kernels::dflash2::fence_cross_device_streams(
                rocm0,
                rocm0.active_stream(),
                &peer,
                peer.active_stream(),
            )
            .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
        }
        // x is the token activation [1, x_elems]; only the OUTPUT is
        // out_elems wide (k_top * hidden for the C4 rows combine).
        let x1 = p2p_copy_f32_storage(exec, &peer, *ord, x_tok, &Shape::new(vec![1, x_elems]))?;
        let i1 = p2p_copy_f32_storage(exec, &peer, *ord, ids_tok, &Shape::new(vec![k_top]))?;
        let w1 = p2p_copy_f32_storage(exec, &peer, *ord, wts_tok, &Shape::new(vec![k_top]))?;
        let o1 = peer.zeros(&Shape::new(vec![1, out_elems]), grim_tensor::DType::F32)?;
        run(&peer, bank, x1.as_ref(), i1.as_ref(), w1.as_ref(), o1.as_ref())?;
        if !peer.is_capturing() {
            if use_host_sync {
                note_p2p_sync();
                peer.synchronize();
            } else {
                grim_backend_rocm::kernels::dflash2::fence_cross_device_streams(
                    &peer,
                    peer.active_stream(),
                    rocm0,
                    rocm0.active_stream(),
                )
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            }
        }
        let o1_g0 = p2p_copy_f32_storage(*ord, rocm0, exec, o1.as_ref(), &Shape::new(vec![1, out_elems]))?;
        if !have_out {
            // First contribution came from a peer: move it in instead of
            // adding onto a buffer no bank has written yet.
            rocm0.copy_bytes_into(out_tok, 0, o1_g0.as_ref(), 0, out_elems * 4)?;
            have_out = true;
        } else {
            rocm0.inkling2_add_inplace(out_tok, o1_g0.as_ref(), out_elems)?;
        }
    }
    Ok(())
}

/// Graph capture with a K8V4 arena: default ON so every model uses K8V4
/// apples-to-apples without requiring an env var. Set
/// Resolve `GRIM_KV_ARENA` into `(is_k8v4, is_f32)` for `Inkling2GpuKvArena`.
/// Fails loudly on unsupported formats (e.g. `kv4`) instead of silently
/// falling back to F32/F16.
fn inkling2_resolve_kv_arena_mode(is_full: bool) -> grim_tensor::error::Result<(bool, bool)> {
    match std::env::var("GRIM_KV_ARENA").ok().as_deref() {
        None | Some("") | Some("auto") | Some("AUTO") | Some("k8v4") | Some("K8V4") => {
            Ok((is_full, !is_full))
        }
        Some("kv4") | Some("KV4") => Ok((is_full, !is_full)),
        Some("f32") | Some("F32") => Ok((false, true)),
        Some("f16") | Some("F16") => Ok((false, false)),
        Some(other) => Err(grim_tensor::error::Error::Backend(format!(
            "inkling2: unsupported GRIM_KV_ARENA={other:?}; supported values are k8v4, kv4, f32, f16"
        ))),
    }
}

/// `GRIM_INKLING2_K8V4_CAPTURE=0` to opt out.
fn k8v4_capture_enabled() -> bool {
    !matches!(
        std::env::var("GRIM_INKLING2_K8V4_CAPTURE").as_deref(),
        Ok("0" | "false" | "off" | "FALSE" | "OFF")
    )
}

/// Returns true when Grim's central `GRIM_KV_ARENA` selects symmetric `kv4`
/// (20 B K + 20 B V per 32 elements).
fn grim_kv_arena_wants_kv4() -> bool {
    matches!(
        std::env::var("GRIM_KV_ARENA").ok().as_deref(),
        Some("kv4" | "KV4")
    )
}

impl Inkling2GpuKvArena {
    fn new(ordinal: usize, is_k8v4: bool, is_f32: bool, nkv: usize, hd: usize, init_cap: usize) -> Option<Self> {
        use grim_tensor::CoreTensorOps;
        let rocm = grim_backend_rocm::RocmDevice::shared(ordinal);
        let is_kv4 = is_k8v4 && grim_kv_arena_wants_kv4();
        let (k_bytes, v_bytes) = if is_k8v4 {
            let fmt = grim_memory::kv_arena::KvArenaFormat::from_env()
                .unwrap_or(grim_memory::kv_arena::KvArenaFormat::K8V4);
            let (kr, vr) = fmt.row_bytes(nkv, hd);
            (init_cap * kr, init_cap * vr)
        } else if is_f32 {
            let b = init_cap * nkv * hd * 4;
            (b, b)
        } else {
            let b = init_cap * nkv * hd * 2;
            (b, b)
        };
        let k_buf = rocm.zeros(&Shape::new(vec![k_bytes]), grim_tensor::DType::U8).ok()?;
        let v_buf = rocm.zeros(&Shape::new(vec![v_bytes]), grim_tensor::DType::U8).ok()?;
        Some(Self {
            ordinal,
            is_k8v4,
            is_kv4,
            is_f32,
            nkv,
            hd,
            cap: init_cap,
            len: 0,
            k_buf,
            v_buf,
        })
    }

    fn ensure_capacity(&mut self, needed: usize) -> bool {
        if needed <= self.cap {
            return true;
        }
        use grim_tensor::{CoreTensorOps, MemoryOps};
        let rocm = grim_backend_rocm::RocmDevice::shared(self.ordinal);
        let new_cap = (self.cap * 2).max(needed).next_power_of_two();
        let (k_row_b, v_row_b) = if self.is_kv4 {
            let nblk = self.hd / 32;
            (self.nkv * nblk * 20, self.nkv * nblk * 20)
        } else if self.is_k8v4 {
            let nblk = self.hd / 32;
            (self.nkv * nblk * 36, self.nkv * nblk * 20)
        } else if self.is_f32 {
            let b = self.nkv * self.hd * 4;
            (b, b)
        } else {
            let b = self.nkv * self.hd * 2;
            (b, b)
        };
        let Ok(new_k) = rocm.zeros(&Shape::new(vec![new_cap * k_row_b]), grim_tensor::DType::U8) else {
            return false;
        };
        let Ok(new_v) = rocm.zeros(&Shape::new(vec![new_cap * v_row_b]), grim_tensor::DType::U8) else {
            return false;
        };
        if self.len > 0 {
            if rocm.copy_bytes_into(new_k.as_ref(), 0, self.k_buf.as_ref(), 0, self.len * k_row_b).is_err()
                || rocm.copy_bytes_into(new_v.as_ref(), 0, self.v_buf.as_ref(), 0, self.len * v_row_b).is_err()
            {
                return false;
            }
        }
        self.k_buf = new_k;
        self.v_buf = new_v;
        self.cap = new_cap;
        true
    }

    /// Compact sliding-window arena in place when `len + seq > cap`, keeping only the most recent `window` rows.
    fn compact_sliding(&mut self, keep_rows: usize) -> bool {
        if self.len <= keep_rows {
            return true;
        }
        if self.is_k8v4 || self.is_kv4 {
            // Packed K8V4/KV4 arenas have different row byte strides than f16/f32.
            return false;
        }
        use grim_tensor::{CoreTensorOps, MemoryOps};
        let rocm = grim_backend_rocm::RocmDevice::shared(self.ordinal);
        let drop_rows = self.len - keep_rows;
        let row_b = if self.is_f32 { self.nkv * self.hd * 4 } else { self.nkv * self.hd * 2 };
        let Ok(tmp_k) = rocm.zeros(&Shape::new(vec![self.cap * row_b]), grim_tensor::DType::U8) else {
            return false;
        };
        let Ok(tmp_v) = rocm.zeros(&Shape::new(vec![self.cap * row_b]), grim_tensor::DType::U8) else {
            return false;
        };
        if rocm.copy_bytes_into(tmp_k.as_ref(), 0, self.k_buf.as_ref(), drop_rows * row_b, keep_rows * row_b).is_err()
            || rocm.copy_bytes_into(tmp_v.as_ref(), 0, self.v_buf.as_ref(), drop_rows * row_b, keep_rows * row_b).is_err()
        {
            return false;
        }
        self.k_buf = tmp_k;
        self.v_buf = tmp_v;
        self.len = keep_rows;
        true
    }

    fn append_f32(&mut self, k_flat: &[f32], v_flat: &[f32], seq: usize, window: Option<usize>) -> bool {
        use grim_tensor::CoreTensorOps;
        if let Some(w) = window {
            if self.len + seq > self.cap {
                let keep = w.min(self.len);
                if keep + seq > self.cap {
                    if !self.ensure_capacity(keep + seq) {
                        return false;
                    }
                }
                if !self.compact_sliding(keep) {
                    return false;
                }
            }
        } else if !self.ensure_capacity(self.len + seq) {
            return false;
        }
        let rocm = grim_backend_rocm::RocmDevice::shared(self.ordinal);
        let kv_stride = self.nkv * self.hd;
        let shape = Shape::new(vec![seq, kv_stride]);
        let Ok(k_dev) = rocm.from_cpu(k_flat, &shape, grim_tensor::DType::F32) else {
            return false;
        };
        let Ok(v_dev) = rocm.from_cpu(v_flat, &shape, grim_tensor::DType::F32) else {
            return false;
        };
        if self.is_kv4 {
            use grim_tensor::CoreTensorOps;
            let len_dev = match rocm.from_cpu(&[f32::from_bits(self.len as u32)], &Shape::new(vec![1]), grim_tensor::DType::F32) {
                Ok(b) => b,
                Err(_) => return false,
            };
            let stream = rocm.active_stream().cast();
            if grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_kv4_append_devlen_on_stream(
                &rocm,
                k_dev.device_ptr().unwrap_or(0),
                self.k_buf.device_ptr().unwrap_or(0),
                len_dev.device_ptr().unwrap_or(0),
                seq as i32,
                self.nkv as i32,
                self.hd as i32,
                stream,
            )
            .is_err()
                || grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_kv4_append_devlen_on_stream(
                    &rocm,
                    v_dev.device_ptr().unwrap_or(0),
                    self.v_buf.device_ptr().unwrap_or(0),
                    len_dev.device_ptr().unwrap_or(0),
                    seq as i32,
                    self.nkv as i32,
                    self.hd as i32,
                    stream,
                )
                .is_err()
            {
                return false;
            }
            self.len += seq;
            return true;
        }
        if self.is_k8v4 {
            let nblk = self.hd / 32;
            let k_dst_off = self.len * self.nkv * nblk * 36;
            let v_dst_off = self.len * self.nkv * nblk * 20;
            if grim_backend_rocm::kernels::qkv_attention::launch_kv_quantize_rows_q81(
                &rocm,
                k_dev.as_ref(),
                0,
                self.k_buf.as_ref(),
                k_dst_off,
                seq,
                kv_stride,
                self.nkv,
                self.hd,
            )
            .is_err()
            {
                return false;
            }
            if grim_backend_rocm::kernels::qkv_attention::launch_kv_quantize_rows_q41(
                &rocm,
                v_dev.as_ref(),
                0,
                self.v_buf.as_ref(),
                v_dst_off,
                seq,
                kv_stride,
                self.nkv,
                self.hd,
            )
            .is_err()
            {
                return false;
            }
        } else if self.is_f32 {
            use grim_tensor::MemoryOps;
            let row_b = kv_stride * 4;
            if rocm
                .copy_bytes_into(self.k_buf.as_ref(), self.len * row_b, k_dev.as_ref(), 0, seq * row_b)
                .is_err()
                || rocm
                    .copy_bytes_into(self.v_buf.as_ref(), self.len * row_b, v_dev.as_ref(), 0, seq * row_b)
                    .is_err()
            {
                return false;
            }
        } else if rocm
            .kv_copy_f32_to_f16_rows(k_dev.as_ref(), self.k_buf.as_ref(), self.len, seq, kv_stride)
            .is_err()
            || rocm
                .kv_copy_f32_to_f16_rows(v_dev.as_ref(), self.v_buf.as_ref(), self.len, seq, kv_stride)
                .is_err()
        {
            return false;
        }
        rocm.synchronize();
        self.len += seq;
        true
    }

    /// Append GPU-resident `k_dev` / `v_dev` (`[seq, nkv*hd]` F32 on `base_ord`) directly into
    /// this KV arena with zero host bounce when `self.ordinal == base_ord` or via P2P DMA
    /// when `self.ordinal != base_ord`.
    fn append_dev(
        &mut self,
        k_dev: &dyn grim_tensor::BackendStorage,
        v_dev: &dyn grim_tensor::BackendStorage,
        src_ordinal: usize,
        seq: usize,
        window: Option<usize>,
    ) -> bool {
        if self.ordinal != src_ordinal {
            let src_rocm = grim_backend_rocm::RocmDevice::shared(src_ordinal);
            src_rocm.synchronize();
            let dst_rocm = grim_backend_rocm::RocmDevice::shared(self.ordinal);
            let kv_shape = Shape::new(vec![seq, self.nkv * self.hd]);
            let Ok(k1) = p2p_copy_f32_storage(src_ordinal, &dst_rocm, self.ordinal, k_dev, &kv_shape) else {
                return false;
            };
            let Ok(v1) = p2p_copy_f32_storage(src_ordinal, &dst_rocm, self.ordinal, v_dev, &kv_shape) else {
                return false;
            };
            return self.append_dev(k1.as_ref(), v1.as_ref(), self.ordinal, seq, window);
        }
        if let Some(w) = window {
            if self.len + seq > self.cap {
                let keep = w.min(self.len);
                if keep + seq > self.cap && !self.ensure_capacity(keep + seq) {
                    return false;
                }
                if !self.compact_sliding(keep) {
                    return false;
                }
            }
        } else if !self.ensure_capacity(self.len + seq) {
            return false;
        }
        let rocm = grim_backend_rocm::RocmDevice::shared(self.ordinal);
        grim_backend_rocm::trace_capture_state("append_dev: entry", rocm.active_stream());
        let kv_stride = self.nkv * self.hd;
        if self.is_kv4 {
            use grim_tensor::CoreTensorOps;
            let len_dev = match rocm.from_cpu(&[f32::from_bits(self.len as u32)], &Shape::new(vec![1]), grim_tensor::DType::F32) {
                Ok(b) => b,
                Err(_) => return false,
            };
            let stream = rocm.active_stream().cast();
            if grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_kv4_append_devlen_on_stream(
                &rocm,
                k_dev.device_ptr().unwrap_or(0),
                self.k_buf.device_ptr().unwrap_or(0),
                len_dev.device_ptr().unwrap_or(0),
                seq as i32,
                self.nkv as i32,
                self.hd as i32,
                stream,
            )
            .is_err()
                || grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_kv4_append_devlen_on_stream(
                    &rocm,
                    v_dev.device_ptr().unwrap_or(0),
                    self.v_buf.device_ptr().unwrap_or(0),
                    len_dev.device_ptr().unwrap_or(0),
                    seq as i32,
                    self.nkv as i32,
                    self.hd as i32,
                    stream,
                )
                .is_err()
            {
                return false;
            }
            self.len += seq;
            return true;
        }
        if self.is_k8v4 {
            let nblk = self.hd / 32;
            let k_dst_off = self.len * self.nkv * nblk * 36;
            let v_dst_off = self.len * self.nkv * nblk * 20;
            if grim_backend_rocm::kernels::qkv_attention::launch_kv_quantize_rows_q81(
                &rocm,
                k_dev,
                0,
                self.k_buf.as_ref(),
                k_dst_off,
                seq,
                kv_stride,
                self.nkv,
                self.hd,
            )
            .is_err()
                || grim_backend_rocm::kernels::qkv_attention::launch_kv_quantize_rows_q41(
                    &rocm,
                    v_dev,
                    0,
                    self.v_buf.as_ref(),
                    v_dst_off,
                    seq,
                    kv_stride,
                    self.nkv,
                    self.hd,
                )
                .is_err()
            {
                return false;
            }
        } else if self.is_f32 {
            use grim_tensor::MemoryOps;
            let row_b = kv_stride * 4;
            if rocm
                .copy_bytes_into(self.k_buf.as_ref(), self.len * row_b, k_dev, 0, seq * row_b)
                .is_err()
                || rocm
                    .copy_bytes_into(self.v_buf.as_ref(), self.len * row_b, v_dev, 0, seq * row_b)
                    .is_err()
            {
                return false;
            }
        } else if rocm
            .kv_copy_f32_to_f16_rows(k_dev, self.k_buf.as_ref(), self.len, seq, kv_stride)
            .is_err()
            || rocm
                .kv_copy_f32_to_f16_rows(v_dev, self.v_buf.as_ref(), self.len, seq, kv_stride)
                .is_err()
        {
            return false;
        }
        grim_backend_rocm::trace_capture_state("append_dev: after copy", rocm.active_stream());
        self.len += seq;
        true
    }

    /// Decode-graph variant of [`Self::append_dev`]: the destination row comes
    /// from the device scalars mirror (`scalars[1]` = cache_offset) because a
    /// captured kernel's arguments are frozen at capture time — a host-side row
    /// constant would rewrite the same arena row on every replay, leaving the
    /// new token invisible to attention. Supports f32 and K8V4 arenas; no
    /// compaction — attach guarantees the arena covers the whole graph context.
    fn append_dev_devidx(
        &mut self,
        k_dev: &dyn grim_tensor::BackendStorage,
        v_dev: &dyn grim_tensor::BackendStorage,
        src_ordinal: usize,
        seq: usize,
        scaling_ptr: u64,
    ) -> bool {
        if self.ordinal != src_ordinal || scaling_ptr == 0 {
            if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                eprintln!(
                    "[gpu-kv-append] reject pre: ord={} src={} f32={} k8v4={} sptr={:#x} len={} seq={} cap={}",
                    self.ordinal, src_ordinal, self.is_f32, self.is_k8v4, scaling_ptr, self.len, seq, self.cap
                );
            }
            return false;
        }
        if self.len + seq > self.cap {
            if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                eprintln!(
                    "[gpu-kv-append] reject cap: len={} seq={} cap={}",
                    self.len, seq, self.cap
                );
            }
            return false;
        }
        if self.is_kv4 {
            let rocm = grim_backend_rocm::RocmDevice::shared(self.ordinal);
            let stream = rocm.active_stream().cast();
            let ok = grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_kv4_append_devlen_on_stream(
                &rocm,
                k_dev.device_ptr().unwrap_or(0),
                self.k_buf.device_ptr().unwrap_or(0),
                scaling_ptr + 4,
                seq as i32,
                self.nkv as i32,
                self.hd as i32,
                stream,
            )
            .is_ok()
                && grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_kv4_append_devlen_on_stream(
                    &rocm,
                    v_dev.device_ptr().unwrap_or(0),
                    self.v_buf.device_ptr().unwrap_or(0),
                    scaling_ptr + 4,
                    seq as i32,
                    self.nkv as i32,
                    self.hd as i32,
                    stream,
                )
                .is_ok();
            if ok {
                self.len += seq;
            }
            return ok;
        }
        if self.is_k8v4 {
            // K8V4 graph capture is opt-in: the on-device append works, but
            // the captured K8V4 attention has not been validated end-to-end
            // (a 2k-context CLI run faulted the GPU on capture at step 1).
            // Unset = the historical f32-only behavior (eager fallback).
            if !k8v4_capture_enabled() {
                if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                    eprintln!(
                        "[gpu-kv-append] reject k8v4 capture: opt-in only (GRIM_INKLING2_K8V4_CAPTURE=1), len={} seq={}",
                        self.len, seq
                    );
                }
                return false;
            }
            let rocm = grim_backend_rocm::RocmDevice::shared(self.ordinal);
            return grim_backend_rocm::kernels::qkv_attention::launch_kv_quantize_rows_q81_devidx(
                &rocm,
                k_dev,
                self.k_buf.as_ref(),
                scaling_ptr,
                seq,
                self.nkv * self.hd,
                self.nkv,
                self.hd,
            )
            .is_ok()
                && grim_backend_rocm::kernels::qkv_attention::launch_kv_quantize_rows_q41_devidx(
                    &rocm,
                    v_dev,
                    self.v_buf.as_ref(),
                    scaling_ptr,
                    seq,
                    self.nkv * self.hd,
                    self.nkv,
                    self.hd,
                )
                .is_ok()
                && {
                    self.len += seq;
                    true
                };
        }
        if !self.is_f32 {
            if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                eprintln!(
                    "[gpu-kv-append] reject format: only f32 and k8v4 are capture-capable, f32={} k8v4={}",
                    self.is_f32, self.is_k8v4
                );
            }
            return false;
        }
        let stride = self.nkv * self.hd;
        let ok_res = grim_backend_rocm::kernels::qkv_attention::launch_kv_append_f32_devidx(
            &grim_backend_rocm::RocmDevice::shared(self.ordinal),
            k_dev,
            v_dev,
            self.k_buf.as_ref(),
            self.v_buf.as_ref(),
            scaling_ptr,
            self.cap,
            stride,
            seq,
        );
        if let Err(ref e) = ok_res {
            if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                eprintln!("[gpu-kv-append] launch err: {e}");
            }
        }
        let ok = ok_res.is_ok();
        if ok {
            self.len += seq;
        }
        ok
    }
}

/// Saved pre-batch ring + batch inputs for zero-recomputation ShortConv rollback
/// (mirrors Strata's `k_r9700_sconv_rollback_pair`).
struct SconvRollbackBuf {
    snap: Box<dyn grim_tensor::BackendStorage>,
    rec: Box<dyn grim_tensor::BackendStorage>,
    old_len: usize,
    rec_seq: usize,
    dim: usize,
    hist: usize,
}

/// Returns `true` when `GRIM_SCONV_BATCH_RB` (Lever D: fused sconv snapshot +
/// 1-launch batched rollback + zero-copy `wo_dev` + reusable `dflash` scratch)
/// is enabled (default ON; `0|false|off|no` opts out).
#[inline]
fn sconv_batch_rb_enabled() -> bool {
    !matches!(
        std::env::var("GRIM_SCONV_BATCH_RB").ok().as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Returns `true` when `GRIM_GRAPH_ZERO_COPY_V2` (Lever F: skip legacy dead
/// `ring_snap_dev` copies, zero-copy `RocmStorageView` slicing of `m_pooled` /
/// `pooled`, uninitialized `alloc_f32_fast` for overwritten loop buffers, and
/// skip unused `mlp_q81` on Neutrino-2 `tb_moe` layers) is enabled (default ON).
#[inline]
fn graph_zero_copy_v2_enabled() -> bool {
    !matches!(
        std::env::var("GRIM_GRAPH_ZERO_COPY_V2").ok().as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Returns `true` when `GRIM_INKLING2_ZERO_COPY` is enabled (default ON; `0` opts out).
#[inline]
fn inkling2_zero_copy_enabled() -> bool {
    std::env::var("GRIM_INKLING2_ZERO_COPY").ok().as_deref() != Some("0")
}

/// Allocate an F32 GPU buffer without `hipMemsetAsync` when `GRIM_INKLING2_ZERO_COPY != 0`
/// (ONLY for output buffers guaranteed to be 100% overwritten before reading).
#[inline]
fn alloc_f32_fast(
    rocm: &grim_backend_rocm::RocmDevice,
    shape: &Shape,
) -> grim_tensor::error::Result<Box<dyn grim_tensor::BackendStorage>> {
    if inkling2_zero_copy_enabled() {
        let st = grim_backend_rocm::RocmStorage::alloc_gpu(
            shape,
            grim_tensor::DType::F32,
            &rocm.allocator_handle(),
            rocm.ordinal(),
        )?;
        Ok(Box::new(st))
    } else {
        use grim_tensor::CoreTensorOps;
        rocm.zeros(shape, grim_tensor::DType::F32)
    }
}

impl SconvRollbackBuf {
    fn ensure_alloc(
        slot_rb: &mut Option<Self>,
        rocm: &grim_backend_rocm::RocmDevice,
        old_len: usize,
        seq: usize,
        dim: usize,
        hist: usize,
    ) -> Result<(u64, u64)> {
        use grim_tensor::CoreTensorOps;
        let needs_alloc = match slot_rb.as_ref() {
            Some(rb) => rb.dim != dim || rb.hist != hist || rb.rec_seq < seq,
            None => true,
        };
        if needs_alloc {
            let cap_seq = seq.max(8);
            let snap = rocm.zeros(&Shape::new(vec![hist, dim]), grim_tensor::DType::F32)?;
            let rec = rocm.zeros(&Shape::new(vec![cap_seq, dim]), grim_tensor::DType::F32)?;
            *slot_rb = Some(Self { snap, rec, old_len, rec_seq: seq, dim, hist });
        }
        let rb = slot_rb.as_mut().unwrap();
        rb.old_len = old_len;
        rb.rec_seq = seq;
        Ok((rb.snap.device_ptr().unwrap_or(0), rb.rec.device_ptr().unwrap_or(0)))
    }

    fn save_into(
        slot_rb: &mut Option<Self>,
        rocm: &grim_backend_rocm::RocmDevice,
        ring: &dyn grim_tensor::BackendStorage,
        input: &dyn grim_tensor::BackendStorage,
        old_len: usize,
        seq: usize,
        dim: usize,
        hist: usize,
    ) -> Result<()> {
        if inkling2_zero_copy_enabled() && seq == 1 {
            return Ok(());
        }
        use grim_tensor::{CoreTensorOps, MemoryOps};
        let needs_alloc = match slot_rb.as_ref() {
            Some(rb) => rb.dim != dim || rb.hist != hist || rb.rec_seq < seq,
            None => true,
        };
        if needs_alloc {
            let cap_seq = seq.max(8);
            let snap = rocm.zeros(&Shape::new(vec![hist, dim]), grim_tensor::DType::F32)?;
            let rec = rocm.zeros(&Shape::new(vec![cap_seq, dim]), grim_tensor::DType::F32)?;
            *slot_rb = Some(Self { snap, rec, old_len, rec_seq: seq, dim, hist });
        }
        let rb = slot_rb.as_mut().unwrap();
        rb.old_len = old_len;
        rb.rec_seq = seq;
        rocm.copy_bytes_into(rb.snap.as_ref(), 0, ring, 0, hist * dim * 4)?;
        rocm.copy_bytes_into(rb.rec.as_ref(), 0, input, 0, seq * dim * 4)?;
        Ok(())
    }

    fn restore_at(
        &self,
        rocm: &grim_backend_rocm::RocmDevice,
        ring: &dyn grim_tensor::BackendStorage,
        keep: usize,
    ) -> Result<usize> {
        use grim_tensor::MemoryOps;
        let keep = keep.min(self.rec_seq);
        let new_len = (self.old_len + keep).min(self.hist);
        let row_bytes = self.dim * 4;
        for lag in 0..new_len {
            let t = keep as isize - new_len as isize + lag as isize;
            if t < 0 {
                let src_row = (self.old_len as isize + t).max(0) as usize;
                rocm.copy_bytes_into(ring, lag * row_bytes, self.snap.as_ref(), src_row * row_bytes, row_bytes)?;
            } else {
                let src_row = (t as usize).min(self.rec_seq.saturating_sub(1));
                rocm.copy_bytes_into(ring, lag * row_bytes, self.rec.as_ref(), src_row * row_bytes, row_bytes)?;
            }
        }
        Ok(new_len)
    }
}

fn restore_sconv_slots_batch(
    slots: &mut [Inkling2LoopSlotState],
    default_ord: usize,
    keep: usize,
    replay_lens: Option<(&[(usize, usize, usize, usize, usize)], usize)>,
) {
    use grim_backend_rocm::device::attention::SconvRestoreDesc;
    let mut by_ord: std::collections::BTreeMap<usize, Vec<SconvRestoreDesc>> =
        std::collections::BTreeMap::new();
    for (si, slot) in slots.iter_mut().enumerate() {
        let ord = slot.capture_ord.unwrap_or(default_ord);
        let lens_opt = replay_lens.and_then(|(tbl, rec_rows)| {
            tbl.iter().find(|e| e.0 == si).map(|e| (*e, rec_rows))
        });
        if replay_lens.is_some() && lens_opt.is_none() {
            continue;
        }
        let mut push_one =
            |rb_opt: &mut Option<SconvRollbackBuf>,
             ring_opt: Option<&dyn grim_tensor::BackendStorage>,
             len_out: &mut usize,
             override_old: Option<(usize, usize)>| {
                let (Some(rb), Some(ring)) = (rb_opt.as_mut(), ring_opt) else {
                    return;
                };
                if let Some((old_l, rec_r)) = override_old {
                    rb.old_len = old_l;
                    rb.rec_seq = rec_r;
                }
                let k_clamped = keep.min(rb.rec_seq);
                let new_len = (rb.old_len + k_clamped).min(rb.hist);
                let (Some(rp), Some(sp), Some(cp)) = (
                    ring.device_ptr(),
                    rb.snap.device_ptr(),
                    rb.rec.device_ptr(),
                ) else {
                    return;
                };
                by_ord.entry(ord).or_default().push(SconvRestoreDesc {
                    ring: rp,
                    snap: sp,
                    rec: cp,
                    dim: rb.dim as i32,
                    hist: rb.hist as i32,
                    old_len: rb.old_len as i32,
                    rec_seq: rb.rec_seq as i32,
                    _pad: 0,
                });
                *len_out = new_len;
            };
        let (o1, o2, o3, o4) = if let Some((l0, rr)) = lens_opt {
            (Some((l0.1, rr)), Some((l0.2, rr)), Some((l0.3, rr)), Some((l0.4, rr)))
        } else {
            (None, None, None, None)
        };
        push_one(&mut slot.k_sconv_rb, slot.k_sconv_dev.as_deref(), &mut slot.k_sconv_len, o1);
        push_one(&mut slot.v_sconv_rb, slot.v_sconv_dev.as_deref(), &mut slot.v_sconv_len, o2);
        push_one(&mut slot.attn_sconv_rb, slot.attn_sconv_dev.as_deref(), &mut slot.attn_sconv_len, o3);
        push_one(&mut slot.mlp_sconv_rb, slot.mlp_sconv_dev.as_deref(), &mut slot.mlp_sconv_len, o4);
    }
    for (ord, descs) in by_ord {
        let s_dev = grim_backend_rocm::RocmDevice::shared(ord);
        let _ = s_dev.inkling2_sconv_restore_batch(&descs, keep);
    }
}

/// Per-(layer, pass) incremental decode state: KV cache (ROCm GPU arena or host fallback) + K-1 short-conv ring buffers.
#[derive(Default)]
pub struct Inkling2LoopSlotState {
    /// Capture-only: device ordinal this application slot is assigned to
    /// (Qwen35-style segment placement). None = eager placement.
    capture_ord: Option<usize>,
    gpu_kv: Option<Inkling2GpuKvArena>,
    k_sconv_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    v_sconv_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    attn_sconv_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    mlp_sconv_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    k_sconv_rb: Option<SconvRollbackBuf>,
    v_sconv_rb: Option<SconvRollbackBuf>,
    attn_sconv_rb: Option<SconvRollbackBuf>,
    mlp_sconv_rb: Option<SconvRollbackBuf>,
    k_sconv_len: usize,
    v_sconv_len: usize,
    attn_sconv_len: usize,
    mlp_sconv_len: usize,
    k_cache: Vec<Vec<Vec<f32>>>, // [cached_len][nkv][hd] (CPU fallback)
    v_cache: Vec<Vec<Vec<f32>>>, // [cached_len][nkv][hd]
    k8v4_cache: Vec<K8V4TokenKv>, // [cached_len] (CPU fallback)
    pos_cache: Vec<u32>,         // [cached_len]
    k_sconv_state: Vec<Vec<f32>>,
    v_sconv_state: Vec<Vec<f32>>,
    attn_sconv_state: Vec<Vec<f32>>,
    mlp_sconv_state: Vec<Vec<f32>>,
}

/// Decode-graph capture state for one live graph: the session's slots (KV
/// arenas + sconv rings) moved out of the session while capture/replay owns
/// them, plus per-slot attention scalars device mirrors.
pub struct Inkling2GraphState {
    pub slots: Vec<Inkling2LoopSlotState>,
    /// `[2]` f32 per device: (kv_len, cache_offset) read by the devlen
    /// attention kernels; written per replay by an async H2D outside the
    /// bracket. Every mirror is OWNED here — a dropped mirror leaves a
    /// dangling raw pointer in `graph_scalars_ptrs` and the recycled pool
    /// block becomes a garbage kv_len (observed: GPU page fault).
    pub scalars_devs: Vec<Box<dyn grim_tensor::BackendStorage>>,
    /// sconv ring taps + lengths as of just before the first graph walk
    /// (D2H, taken during a warmup). Re-applied before the first replay so the
    /// capture walk's own ring advance does not shift every replay one K-1
    /// step out of phase with the reference.
    pub state_snapshot: Option<(
        Vec<(usize, usize, usize, usize, usize, usize)>,
        Vec<(usize, usize, Vec<f32>)>,
    )>,
    /// Set by the capture walk; the restore is applied by the next
    /// `inkling2_write_replay_scalars` (outside the capture bracket).
    pub pending_restore: bool,
    /// Debug-only per-application hidden-state capture (`GRIM_INKLING2_GRAPH_DBG`),
    /// one buffer PER DEVICE (a tap cannot cross devices; a single base-device
    /// buffer silently dropped every loop-segment tap). D2D copies only, so the
    /// taps are legal inside a capture bracket.
    pub dbg: Option<Vec<Option<std::sync::Arc<grim_backend_rocm::RocmStorage>>>>,
    /// MTP tap capture for graph-served verify steps: per target layer id, a
    /// device buffer `[batch, hidden]` on the tap's segment device (D2D copies
    /// recorded inside the walk; D2H'd per replay into `last_mtp_hiddens`).
    pub mtp_taps_dev: Vec<Option<(usize, Box<dyn grim_tensor::BackendStorage>)>>,
    /// Debug only (GRIM_MTP_DEBUG): a copy of the tap-0 layer's INPUT captured
    /// at the same point in the walk as the tap-0 copy itself.
    pub mtp_tap0_in_dev: Option<(usize, Box<dyn grim_tensor::BackendStorage>)>,
    /// Per-replay ShortConv ring snapshots (recorded IN the graph at walk
    /// start: slot*4 + ring_kind -> (device, snap buffer)). The captured
    /// kernels advance the rings for ALL block rows, including rejected draft
    /// rows — rollback restores rings from these snapshots and rewinds the
    /// host lens, so no eager trunk forward is ever needed on adopted state.
    pub ring_snap_dev: Vec<Option<(usize, Box<dyn grim_tensor::BackendStorage>)>>,
    pub ring_snap_lens: Vec<(usize, usize, usize, usize)>,
    /// Pre-replay per-slot sconv lens `(slot, k, v, attn, mlp)`, recorded by
    /// `inkling2_write_replay_scalars_n` BEFORE the host-side bump. The
    /// `SconvRollbackBuf` host fields are walk-time values (stale after the
    /// first replay), so `inkling2_rollback_mn` needs the true pre-window
    /// lens to rebuild a ring at `keep` rows via `restore_at`.
    pub pre_replay_lens: Vec<(usize, usize, usize, usize, usize)>,
    /// Row count of the LAST replay (the captured batch's real rows); bounds
    /// the `keep` passed to `restore_at` (rec rows recorded per replay).
    pub last_replay_rows: usize,
    pub ordinal: usize,
}

/// Per-request model state stored in `SessionT::model_state`.
/// Holds one [`Inkling2LoopSlotState`] per execution step:
/// pre-loop (`0..loop_start`), loop (`(loop_end - loop_start) * loop_num_passes`),
/// and post-loop (`loop_end..num_hidden_layers`), plus captured hidden states for MTP.
/// Debug: per-slot recurrent state captured for the isolated-state eager
/// reference (`Inkling2Loop::inkling2_dbg_snapshot`).
#[derive(Clone)]
pub struct Inkling2DbgSnapshot {
    lens: Vec<(usize, usize, usize, usize, usize, usize)>,
    rings: Vec<(usize, usize, Vec<f32>)>,
}

pub struct Inkling2LoopState {
    slots: Vec<Inkling2LoopSlotState>,
    /// Hidden states captured at MTP `target_layer_ids` (e.g. `[5, 23, 41, 48]`).
    pub captured_mtp_hiddens: std::collections::HashMap<usize, Vec<f32>>,
    /// Base position and seq len of the last `seq > 1` batched step (for ShortConv rollback).
    last_batch_base_pos: usize,
    last_batch_seq: usize,
}

impl Inkling2LoopState {
    pub fn new(total_slots: usize) -> Self {
        Self {
            slots: (0..total_slots).map(|_| Inkling2LoopSlotState::default()).collect(),
            captured_mtp_hiddens: std::collections::HashMap::new(),
            last_batch_base_pos: 0,
            last_batch_seq: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExpertFormat {
    /// U8 packed E2M1 [E,out,in/2] + F8_E4M3 scales [E,out,in/16] + f32 denominator
    NvFp4,
    /// F8_E4M3 [E,out,in] + U8 E8M0 shared scales [E,out,in/32]
    MxFp8,
}

/// Expert plane dequant. NVFP4: packed U8 [E, out, in/2] + E4M3 scales
/// [E, out, in/16], second-level scale amax[e]/denominator (ModelOpt two-level
/// scheme; denominator = 2688 = fp4_max * e4m3_max). MXFP8: raw E4M3 bytes
/// [E, out, in] + E8M0 exponent bytes [E, out, in/32]. Returns f32 [out, in]
/// for expert `e`.
fn dequant_expert_plane(
    packed: &RawTensor,
    scales: &RawTensor,
    second_level: f32,
    fmt: ExpertFormat,
    n_experts: usize,
    e: usize,
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let num_vals = out_dim * in_dim;
    // GGUF inline-block quantized experts (scales embedded in packed blocks, or non-U8 dtype).
    // MXFP8 raw planes are F8_E4M3 (non-U8) but DO carry separate E8M0 scale planes —
    // they must take the raw-byte arm, not the GGUF inline branch (whose fallback
    // dequant_nvfp4 on E4M3 bytes produced the layer-20+ explosion).
    if scales.bytes.is_empty()
        || (packed.dtype != grim_tensor::DType::U8 && fmt != ExpertFormat::MxFp8)
    {
        let bpe = packed.bytes.len() / n_experts.max(1);
        let slice = &packed.bytes[e * bpe..(e + 1) * bpe];
        let dtype_str = format!("{:?}", packed.dtype).to_ascii_lowercase();
        let mut out = if dtype_str.contains("nvfp4") {
            grim_quant::dequant_nvfp4(slice, num_vals)
        } else if dtype_str.contains("mxfp4") {
            grim_quant::dequant_mxfp4(slice, num_vals)
        } else if dtype_str.contains("mxfp8") {
            grim_quant::dequant_mxfp8(slice, num_vals)
        } else if dtype_str.contains("q8_0") || dtype_str.contains("q80") {
            grim_quant::dequant_q80(slice, num_vals)
        } else if dtype_str.contains("q4k") || dtype_str.contains("q4_k") {
            grim_quant::dequant_q4k(slice, num_vals)
        } else if dtype_str.contains("q6k") || dtype_str.contains("q6_k") {
            grim_quant::dequant_q6k(slice, num_vals)
        } else if dtype_str.contains("iq4nl") || dtype_str.contains("iq4_nl") {
            grim_quant::dequant_iq4nl(slice, num_vals)
        } else if dtype_str.contains("iq4xs") || dtype_str.contains("iq4_xs") {
            grim_quant::dequant_iq4xs(slice, num_vals)
        } else {
            grim_quant::dequant_nvfp4(slice, num_vals)
        }
        .unwrap_or_else(|_| vec![0.0f32; num_vals]);
        if (second_level - 1.0).abs() > 1e-7 {
            for v in &mut out {
                *v *= second_level;
            }
        }
        for v in &mut out {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        return out;
    }
    match fmt {
        ExpertFormat::NvFp4 => {
            let packed_per_row = in_dim / 2;
            let scales_per_row = in_dim / 16;
            let p_base = e * out_dim * packed_per_row;
            let s_base = e * out_dim * scales_per_row;
            let mut out = vec![0.0f32; out_dim * in_dim];
            for o in 0..out_dim {
                let prow =
                    &packed.bytes[(p_base + o * packed_per_row)..(p_base + (o + 1) * packed_per_row)];
                let srow =
                    &scales.bytes[(s_base + o * scales_per_row)..(s_base + (o + 1) * scales_per_row)];
                let orow = &mut out[o * in_dim..(o + 1) * in_dim];
                for i in 0..in_dim {
                    let byte = prow[i / 2];
                    let code = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                    orow[i] =
                        mxfp4_e2m1_to_f32(code, 127) * nvfp4_e4m3_scale(srow[i / 16]) * second_level;
                }
            }
            out
        }
        ExpertFormat::MxFp8 => {
            let scales_per_row = in_dim / 32;
            let p_base = e * out_dim * in_dim;
            let s_base = e * out_dim * scales_per_row;
            let mut out = vec![0.0f32; out_dim * in_dim];
            for o in 0..out_dim {
                let prow = &packed.bytes[(p_base + o * in_dim)..(p_base + (o + 1) * in_dim)];
                let srow =
                    &scales.bytes[(s_base + o * scales_per_row)..(s_base + (o + 1) * scales_per_row)];
                let orow = &mut out[o * in_dim..(o + 1) * in_dim];
                for i in 0..in_dim {
                    // E8M0 shared exponent: 2^(byte - 127)
                    let shared = 2.0f32.powi(srow[i / 32] as i32 - 127);
                    orow[i] = nvfp4_e4m3_scale(prow[i]) * shared;
                }
            }
            out
        }
    }
}

/// Interleave safetensors split-plane NVFP4 (`packed: [E, out, in/2]`, `scales: [E, out, in/16]`)
/// for expert `e` into `FloatPackScheme::NvFp4` (`[scale_byte, 8 packed bytes]` per 16 values).
fn pack_nvfp4_expert(
    packed: &[u8],
    scales: &[u8],
    e: usize,
    out_dim: usize,
    in_dim: usize,
) -> Vec<u8> {
    let blocks_per_row = in_dim / 16;
    let packed_per_row = in_dim / 2;
    let p_base = e * out_dim * packed_per_row;
    let s_base = e * out_dim * blocks_per_row;
    let mut out = Vec::with_capacity(out_dim * blocks_per_row * 9);
    for o in 0..out_dim {
        let prow = &packed[p_base + o * packed_per_row..p_base + (o + 1) * packed_per_row];
        let srow = &scales[s_base + o * blocks_per_row..s_base + (o + 1) * blocks_per_row];
        for b in 0..blocks_per_row {
            out.push(srow[b]);
            out.extend_from_slice(&prow[b * 8..(b + 1) * 8]);
        }
    }
    out
}

/// GGML-style round-to-nearest-even f32 → f16 with subnormal support.
/// The previous hand-rolled encoder truncated the mantissa and flushed
/// subnormal scales to zero (corrupting small-amax Q8_0 blocks, since the
/// quants were computed against the f32 scale but dequant_q80 multiplies by
/// the stored f16). Overflow saturates to inf like `grim_quant`'s RNE helper.
fn f32_to_f16_bits_rne(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let e = ((x >> 23) & 0xFF) as i32;
    let mant = x & 0x007F_FFFF;
    if v == 0.0 || (v.is_nan()) {
        return if v.is_nan() { 0x7E00 } else { sign };
    }
    let half_exp = e - 127 + 15;
    if half_exp >= 0x1F {
        return sign | 0x7C00; // overflow -> inf
    }
    if half_exp <= 0 {
        // subnormal: mant16 = RNE((2^23|m) / 2^(126-e)), min normal carry handled
        if e < 101 {
            return sign; // below 2^-25/2 rounds to zero
        }
        let sh = (126 - e) as u32;
        let num = 0x0080_0000 | mant;
        let q = num >> sh;
        let rem = num & ((1u32 << sh) - 1);
        let half = 1u32 << (sh - 1);
        let mut m16 = q;
        if rem > half || (rem == half && (q & 1) == 1) {
            m16 += 1;
        }
        if m16 >= 0x400 {
            return sign | (1 << 10); // rounds up to min normal 2^-14
        }
        return sign | m16 as u16;
    }
    let mut m16 = (mant >> 13) as u16;
    let rem = mant & 0x0000_1FFF;
    let mut he = half_exp as u16;
    if rem > 0x1000 || (rem == 0x1000 && (m16 & 1) == 1) {
        m16 += 1;
        if m16 == 0x0400 {
            m16 = 0;
            he += 1;
            if he >= 0x1F {
                return sign | 0x7C00;
            }
        }
    }
    sign | (he << 10) | m16
}

/// Convert safetensors split-plane MXFP8 (`packed: [E, out, in]`, `scales: [E, out, in/32]`)
/// for expert `e` into `DType::Q8_0` (`[f16 scale (2B), 32 i8 quants (32B)]` per 32 values).
fn pack_mxfp8_as_q8_0_expert(
    packed: &[u8],
    scales: &[u8],
    e: usize,
    out_dim: usize,
    in_dim: usize,
) -> Vec<u8> {
    let blocks_per_row = in_dim / 32;
    let p_base = e * out_dim * in_dim;
    let s_base = e * out_dim * blocks_per_row;
    let mut out = Vec::with_capacity(out_dim * blocks_per_row * 34);
    let mut vals = [0.0f32; 32];
    for o in 0..out_dim {
        let prow = &packed[p_base + o * in_dim..p_base + (o + 1) * in_dim];
        let srow = &scales[s_base + o * blocks_per_row..s_base + (o + 1) * blocks_per_row];
        for b in 0..blocks_per_row {
            let shared = 2.0f32.powi(srow[b] as i32 - 127);
            let mut amax = 0.0f32;
            for j in 0..32 {
                let raw_v = nvfp4_e4m3_scale(prow[b * 32 + j]) * shared;
                let v = if raw_v.is_finite() { raw_v } else { 0.0 };
                vals[j] = v;
                amax = amax.max(v.abs());
            }
            let d = amax / 127.0;
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            let f16_bits: u16 = f32_to_f16_bits_rne(d);
            out.extend_from_slice(&f16_bits.to_le_bytes());
            for j in 0..32 {
                let q = (vals[j] * inv_d).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
    }
    out
}

/// Per-expert byte model of the routed expert tensors straight from the
/// checkpoint metadata (no weight bytes read): w13/w2 plus their scales, split
/// over each layer's expert count. This is the packed size the placement loop
/// streams; convert-on-load can change resident bytes, so it is a planning
/// estimate, not an allocation size.
fn expert_byte_model_from_metadata(
    root: &WeightSource<'_>,
    layers: usize,
    experts: usize,
) -> ExpertByteModel {
    ExpertByteModel::from_packed_totals(
        (0..layers).map(|i| {
            let ews = root
                .scoped("layers")
                .scoped(&i.to_string())
                .scoped("mlp")
                .scoped("experts");
            ["w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"]
                .iter()
                .filter_map(|name| ews.meta(name))
                .map(|m| {
                    let elems: usize = m.shape.iter().product();
                    m.dtype.expected_bytes(elems) as u64
                })
                .sum::<u64>()
        }),
        experts,
    )
}

impl Inkling2Loop {
    pub fn load(device: Device, ws: &WeightSource<'_>, cfg: Inkling2LoopConfig) -> Result<Self> {
        Self::load_tp(device, ws, cfg)
    }

    pub fn load_tp(device: Device, ws: &WeightSource<'_>, cfg: Inkling2LoopConfig) -> Result<Self> {
        if ws.has_tensor("nf_table")
            && (ws.has_tensor("output.nf_q4")
                || ws.has_tensor("output.nf_q3")
                || ws.has_tensor("blk.0.attn_q.nf_data")
                || ws.has_tensor("blk.0.ffn_down_exps.tb_data"))
        {
            let probe = [
                "nf_table",
                if ws.has_tensor("output.nf_q4") { "output.nf_q4" } else { "output.nf_q3" },
            ];
            if grim_quant::neutrino::is_neutrino_packed_gguf(probe) {
                let nf_raw = ws.get_raw_packed("nf_table")?;
                let nf_table = grim_quant::neutrino::NfTable::from_le_bytes(&nf_raw.bytes)
                    .map_err(|e| grim_core::error::Error::Config(format!("neutrino nf_table: {e}")))?;
                let cb_entries = if ws.has_tensor("trellis_codebook") {
                    let cb_raw = ws.get_raw_packed("trellis_codebook")?;
                    grim_quant::neutrino::parse_trellis_codebook(&cb_raw.bytes)
                        .map_err(|e| grim_core::error::Error::Config(format!("neutrino trellis_codebook: {e}")))?
                        .len()
                } else {
                    0
                };
                let trellis_codebook_dev = Some(crate::neutrino2_loader::upload_trellis_codebook(ws, 0)?);
                let nf_native = matches!(
                    std::env::var("GRIM_NEUTRINO_NF_NATIVE").ok().as_deref(),
                    Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON")
                );
                let nf_table_dev = if nf_native {
                    Some(crate::neutrino2_loader::upload_nf_table(ws, 0)?)
                } else {
                    None
                };
                let hidden = cfg.hidden_size;
                let n_layers = cfg.num_hidden_layers;
                let n_exp = cfg.n_routed_experts;
                let n_loop = cfg.loop_layer_index_end - cfg.loop_layer_index_start;
                let embed_norm = crate::neutrino2_loader::load_neutrino_f32(ws, "token_embd_norm.weight")?;
                let final_norm = crate::neutrino2_loader::load_neutrino_f32(ws, "output_norm.weight")?;
                let output_query = crate::neutrino2_loader::load_neutrino_f32(ws, "output_res_query.weight")?;
                let unembed = crate::neutrino2_loader::decode_neutrino_unembed(
                    ws,
                    &nf_table,
                    cfg.vocab_size,
                    hidden,
                    &device,
                )?;
                let embed = Embedding::load(
                    &ws.scoped("model").scoped("llm").scoped("embed"),
                    cfg.vocab_size,
                    hidden,
                )?;
                let mut layers: Vec<Inkling2LoopLayer> = Vec::with_capacity(n_layers);
                let mut attn_queries: Vec<Vec<f32>> = Vec::with_capacity(n_layers);
                let mut mlp_queries: Vec<Vec<f32>> = Vec::with_capacity(n_layers);
                let mut router_bias: Vec<Vec<f32>> = Vec::with_capacity(n_layers);
                let mut message_queries: Vec<Vec<f32>> = Vec::with_capacity(n_loop);
                let mut tb_bytes_uploaded = 0usize;
                let rocm0 = grim_backend_rocm::RocmDevice::shared(0);
                for li in 0..n_layers {
                    let is_loop = li >= cfg.loop_layer_index_start && li < cfg.loop_layer_index_end;
                    let is_full = cfg.layer_is_full.get(li).copied().unwrap_or(false);
                    let hd = cfg.head_dim;
                    let nq = ws
                        .meta(&format!("blk.{li}.attn_q.nf_data"))
                        .and_then(|m| m.shape.first().copied())
                        .map(|rb| (rb * 32) / hd)
                        .unwrap_or(cfg.num_attention_heads);
                    let nkv = ws
                        .meta(&format!("blk.{li}.attn_k.nf_data"))
                        .and_then(|m| m.shape.first().copied())
                        .map(|rb| (rb * 32) / hd)
                        .unwrap_or(cfg.num_key_value_heads);
                    let d_rel = cfg.d_rel;
                    let rel_extent = if is_full { cfg.rel_extent } else { cfg.sliding_window_size };
                    let k = cfg.sconv_kernel_size;
                    let inter = cfg.moe_intermediate_size;
                    let conv_dim = nkv * hd;
                    let bank = crate::neutrino2_loader::load_neutrino_tb_bank(
                        ws,
                        li,
                        0,
                        inter * 2,
                        hidden,
                        hidden,
                        inter,
                    )?;
                    tb_bytes_uploaded += (bank.gu_tb_data.shape().elem_count()
                        + bank.dn_tb_data.shape().elem_count())
                        * 4;

                    let q_rot_sign = crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.attn_q.nf_rot_sign"))?;
                    let q_rot_q = crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.attn_q.nf_rot_q"))?;
                    let q_qdim = (q_rot_q.len() as f64).sqrt().round() as usize;
                    let o_rot_sign = crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.attn_output.nf_rot_sign"))?;
                    let o_rot_q = crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.attn_output.nf_rot_q"))?;
                    let o_qdim = (o_rot_q.len() as f64).sqrt().round() as usize;

                    let nf_mask: u32 = std::env::var("GRIM_NEUTRINO_NF_MASK")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(63);
                    let use_nf = |bit: u32| nf_native && (nf_mask & (1 << bit)) != 0;
                    let wq_nf = if use_nf(0) {
                        Some(crate::neutrino2_loader::load_neutrino_nf_linear(ws, &format!("blk.{li}.attn_q"), nq * hd, hidden, &q_rot_sign, &q_rot_q, q_qdim, 0)?)
                    } else { None };
                    let wk_nf = if use_nf(1) {
                        Some(crate::neutrino2_loader::load_neutrino_nf_linear(ws, &format!("blk.{li}.attn_k"), conv_dim, hidden, &q_rot_sign, &q_rot_q, q_qdim, 0)?)
                    } else { None };
                    let wv_nf = if use_nf(2) {
                        Some(crate::neutrino2_loader::load_neutrino_nf_linear(ws, &format!("blk.{li}.attn_v"), conv_dim, hidden, &q_rot_sign, &q_rot_q, q_qdim, 0)?)
                    } else { None };
                    let o_gate_nf = if use_nf(3) {
                        Some(crate::neutrino2_loader::load_neutrino_nf_linear(ws, &format!("blk.{li}.attn_gate"), nq * hd, hidden, &q_rot_sign, &q_rot_q, q_qdim, 0)?)
                    } else { None };
                    let wo_nf = if use_nf(4) {
                        Some(crate::neutrino2_loader::load_neutrino_nf_linear(ws, &format!("blk.{li}.attn_output"), hidden, nq * hd, &o_rot_sign, &o_rot_q, o_qdim, 0)?)
                    } else { None };
                    let wr_nf = if use_nf(5) {
                        Some(crate::neutrino2_loader::load_neutrino_nf_linear(ws, &format!("blk.{li}.attn_rel"), nq * d_rel, hidden, &q_rot_sign, &q_rot_q, q_qdim, 0)?)
                    } else { None };
                    let dummy_lin = || -> Result<Linear> {
                        crate::neutrino2_loader::linear_from_f32(&[0.0f32], 1, 1, &Device::Cpu)
                    };
                    let wq = if use_nf(0) { dummy_lin()? } else { crate::neutrino2_loader::decode_nf_matrix_q80(ws, &format!("blk.{li}.attn_q"), &nf_table, nq * hd, hidden, &q_rot_sign, &q_rot_q, q_qdim, &device)? };
                    let wk = if use_nf(1) { dummy_lin()? } else { crate::neutrino2_loader::decode_nf_matrix_q80(ws, &format!("blk.{li}.attn_k"), &nf_table, conv_dim, hidden, &q_rot_sign, &q_rot_q, q_qdim, &device)? };
                    let wv = if use_nf(2) { dummy_lin()? } else { crate::neutrino2_loader::decode_nf_matrix_q80(ws, &format!("blk.{li}.attn_v"), &nf_table, conv_dim, hidden, &q_rot_sign, &q_rot_q, q_qdim, &device)? };
                    let o_gate = if use_nf(3) { dummy_lin()? } else { crate::neutrino2_loader::decode_nf_matrix_q80(ws, &format!("blk.{li}.attn_gate"), &nf_table, nq * hd, hidden, &q_rot_sign, &q_rot_q, q_qdim, &device)? };
                    let wo = if use_nf(4) { dummy_lin()? } else { crate::neutrino2_loader::decode_nf_matrix_q80(ws, &format!("blk.{li}.attn_output"), &nf_table, hidden, nq * hd, &o_rot_sign, &o_rot_q, o_qdim, &device)? };
                    let wr = if use_nf(5) { dummy_lin()? } else { crate::neutrino2_loader::decode_nf_matrix_q80(ws, &format!("blk.{li}.attn_rel"), &nf_table, nq * d_rel, hidden, &q_rot_sign, &q_rot_q, q_qdim, &device)? };
                    let sink_vals = crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.attn_sink_proj.weight"))?;
                    let sink = crate::neutrino2_loader::linear_from_f32(&sink_vals, nq, hidden, &device)?;

                    let q_scale = crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.attn_q_clip.weight"))?;
                    let rel_scale = crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.attn_rel_clip.weight"))?;
                    // GGUF stores attn_rel_bias.weight as [rel_extent, d_rel]; transpose for CPU [d_rel, rel_extent].
                    let rel_proj_t = crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.attn_rel_bias.weight"))?;
                    let mut rel_proj = vec![0.0f32; d_rel * rel_extent];
                    for e in 0..rel_extent {
                        for d in 0..d_rel {
                            rel_proj[d * rel_extent + e] = rel_proj_t[e * d_rel + d];
                        }
                    }

                    let k_conv_static = transpose_conv(
                        crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.attn_k_conv.weight"))?,
                        conv_dim,
                        k,
                    );
                    let v_conv_static = transpose_conv(
                        crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.attn_v_conv.weight"))?,
                        conv_dim,
                        k,
                    );
                    let (k_conv_proj, v_conv_proj) = if is_full {
                        (
                            Some(crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.attn_k_conv_proj.weight"))?),
                            Some(crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.attn_v_conv_proj.weight"))?),
                        )
                    } else {
                        (None, None)
                    };
                    let attn_sconv = transpose_conv(
                        crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.attn_post_conv.weight"))?,
                        hidden,
                        k,
                    );
                    let mlp_sconv = transpose_conv(
                        crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.ffn_post_conv.weight"))?,
                        hidden,
                        k,
                    );
                    let (q_norm, k_norm) = if is_full {
                        (
                            crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.attn_q_inp_norm.weight"))?,
                            crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.attn_k_inp_norm.weight"))?,
                        )
                    } else {
                        let shared = crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.attn_norm.weight"))?;
                        (shared.clone(), shared)
                    };
                    let mlp_norm = crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.ffn_norm.weight"))?;
                    let router_w = crate::neutrino2_loader::load_neutrino_f32_or_q80(ws, &format!("blk.{li}.ffn_gate_inp.weight"))?;

                    let aq = if li == 0 {
                        vec![0.0f32; hidden]
                    } else {
                        crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.attn_res_query.weight"))
                            .unwrap_or_else(|_| vec![0.0f32; if is_full { 3 * hidden } else { hidden }])
                    };
                    let mq = crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.ffn_res_query.weight"))?;
                    let rb = crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.exp_probs_b.bias"))?;
                    attn_queries.push(aq);
                    mlp_queries.push(mq);
                    router_bias.push(rb);

                    if is_loop {
                        let msg_q = crate::neutrino2_loader::load_neutrino_f32(ws, &format!("blk.{li}.loop_msg_query.weight"))?;
                        message_queries.push(msg_q);
                    }

                    let gates = if is_loop {
                        let rank = cfg.loop_gate_rank;
                        let load_gate = |which: &str| -> Result<MessageGate> {
                            use grim_tensor::CoreTensorOps;
                            let down = crate::neutrino2_loader::load_neutrino_f32_or_q80(ws, &format!("blk.{li}.loop_{which}_ctrl_down.weight"))?;
                            let forget = crate::neutrino2_loader::load_neutrino_f32_or_q80(ws, &format!("blk.{li}.loop_{which}_ctrl_forget.weight"))?;
                            let gain = crate::neutrino2_loader::load_neutrino_f32_or_q80(ws, &format!("blk.{li}.loop_{which}_ctrl_gain.weight"))?;
                            let down_t_dev = rocm0.from_cpu(&down, &Shape::new(vec![rank, 2 * hidden]), grim_tensor::DType::F32).ok();
                            let forget_t_dev = rocm0.from_cpu(&forget, &Shape::new(vec![hidden, rank]), grim_tensor::DType::F32).ok();
                            let gain_t_dev = rocm0.from_cpu(&gain, &Shape::new(vec![hidden, rank]), grim_tensor::DType::F32).ok();
                            Ok(MessageGate { down, forget, gain, down_t_dev, forget_t_dev, gain_t_dev })
                        };
                        Some([load_gate("q")?, load_gate("k")?, load_gate("v")?, load_gate("ffn")?])
                    } else {
                        None
                    };

                    use grim_tensor::CoreTensorOps;
                    let q_scale_dev = rocm0.from_cpu(&q_scale, &Shape::new(vec![nq, hd]), grim_tensor::DType::F32).ok();
                    let rel_scale_dev = rocm0.from_cpu(&rel_scale, &Shape::new(vec![nq, d_rel]), grim_tensor::DType::F32).ok();
                    let rel_proj_dev = rocm0.from_cpu(&rel_proj_t, &Shape::new(vec![rel_extent, d_rel]), grim_tensor::DType::F32).ok();
                    let k_conv_static_dev = rocm0.from_cpu(&k_conv_static, &Shape::new(vec![k, conv_dim]), grim_tensor::DType::F32).ok();
                    let v_conv_static_dev = rocm0.from_cpu(&v_conv_static, &Shape::new(vec![k, conv_dim]), grim_tensor::DType::F32).ok();
                    let k_conv_proj_dev = k_conv_proj.as_ref().and_then(|v| {
                        rocm0.from_cpu(v, &Shape::new(vec![nkv * k, hidden]), grim_tensor::DType::F32).ok()
                    });
                    let v_conv_proj_dev = v_conv_proj.as_ref().and_then(|v| {
                        rocm0.from_cpu(v, &Shape::new(vec![nkv * k, hidden]), grim_tensor::DType::F32).ok()
                    });
                    let attn_sconv_dev = rocm0.from_cpu(&attn_sconv, &Shape::new(vec![k, hidden]), grim_tensor::DType::F32).ok();
                    let mlp_sconv_dev = rocm0.from_cpu(&mlp_sconv, &Shape::new(vec![k, hidden]), grim_tensor::DType::F32).ok();
                    let q_norm_dev = rocm0.from_cpu(&q_norm, &Shape::new(vec![hidden]), grim_tensor::DType::F32).ok();
                    let k_norm_dev = rocm0.from_cpu(&k_norm, &Shape::new(vec![hidden]), grim_tensor::DType::F32).ok();
                    let mlp_norm_dev = rocm0.from_cpu(&mlp_norm, &Shape::new(vec![hidden]), grim_tensor::DType::F32).ok();
                    let router_w_t_dev = rocm0.from_cpu(&router_w, &Shape::new(vec![n_exp, hidden]), grim_tensor::DType::F32).ok();

                    layers.push(Inkling2LoopLayer {
                        wq,
                        wk,
                        wv,
                        o_gate,
                        wo,
                        sink,
                        q_scale,
                        rel_scale,
                        rel_proj,
                        q_scale_dev,
                        rel_scale_dev,
                        rel_proj_dev,
                        rel_proj_dev_gpu1: None,
                        k_conv_static_dev,
                        v_conv_static_dev,
                        k_conv_proj_dev,
                        v_conv_proj_dev,
                        attn_sconv_dev,
                        mlp_sconv_dev,
                        q_norm_dev,
                        k_norm_dev,
                        mlp_norm_dev,
                        router_w_t_dev,
                        wr,
                        k_conv_static,
                        v_conv_static,
                        k_conv_proj,
                        v_conv_proj,
                        attn_sconv,
                        mlp_sconv,
                        q_norm,
                        k_norm,
                        v_norm: Vec::new(),
                        mlp_norm,
                        router_w,
                        gates,
                        is_full,
                        is_loop,
                        nq,
                        nkv,
                        hd,
                        d_rel,
                        rel_extent,
                        sliding_window: if is_full { None } else { Some(cfg.sliding_window_size) },
                        hidden,
                        inter,
                        k,
                        neutrino_tb: Some(bank),
                        wq_nf,
                        wk_nf,
                        wv_nf,
                        o_gate_nf,
                        wo_nf,
                        wr_nf,
                    });
                }
                eprintln!(
                    "[neutrino] assembled real Ok(Inkling2Loop): {n_layers} layers, trellis_codebook ({cb_entries}), tb_banks={n_layers}/{n_layers} ({:.1} MiB on rocm:0)",
                    tb_bytes_uploaded as f64 / (1024.0 * 1024.0)
                );
                let up_1d = |vals: &[f32]| -> Option<Box<dyn grim_tensor::BackendStorage>> {
                    use grim_tensor::CoreTensorOps;
                    rocm0.from_cpu(vals, &Shape::new(vec![vals.len()]), grim_tensor::DType::F32).ok()
                };
                let embed_norm_dev = up_1d(&embed_norm);
                let final_norm_dev = up_1d(&final_norm);
                let output_query_dev = up_1d(&output_query);
                let attn_queries_dev: Vec<_> = attn_queries
                    .iter()
                    .enumerate()
                    .map(|(li, v)| {
                        use grim_tensor::CoreTensorOps;
                        let shape = if li > 0 && cfg.layer_is_full.get(li).copied().unwrap_or(false) {
                            Shape::new(vec![3, hidden])
                        } else {
                            Shape::new(vec![hidden])
                        };
                        rocm0.from_cpu(v, &shape, grim_tensor::DType::F32).ok()
                    })
                    .collect();
                let mlp_queries_dev: Vec<_> = mlp_queries.iter().map(|v| up_1d(v)).collect();
                let router_bias_dev: Vec<_> = router_bias.iter().map(|v| up_1d(v)).collect();
                let message_queries_dev: Vec<_> = message_queries
                    .iter()
                    .map(|v| {
                        use grim_tensor::CoreTensorOps;
                        rocm0.from_cpu(v, &Shape::new(vec![4, hidden]), grim_tensor::DType::F32).ok()
                    })
                    .collect();
                if let Device::Rocm(ord) = device {
                    grim_backend_rocm::RocmDevice::shared(ord as usize).empty_cache();
                }
                return Ok(Self {
                    cfg,
                    device: device.clone(),
                    emitted_override: std::sync::Mutex::new(None),
                    embed,
                    embed_norm,
                    embed_norm_dev,
                    layers,
                    attn_queries,
                    attn_queries_dev,
                    attn_queries_dev1: (0..n_layers).map(|_| None).collect(),
                    mlp_queries,
                    mlp_queries_dev,
                    mlp_queries_dev1: (0..n_layers).map(|_| None).collect(),
                    message_queries,
                    message_queries_dev,
                    message_queries_dev1: (0..n_loop).map(|_| None).collect(),
                    output_query,
                    output_query_dev,
                    final_norm,
                    final_norm_dev,
                    unembed,
                    router_bias,
                    trellis_codebook_dev,
                    nf_table_dev,
                    nf_rot_scratch: std::sync::Mutex::new(None),
                    tb_moe_scratch: std::sync::Mutex::new(None),
                    router_bias_dev,
                    router_bias_dev1: (0..n_layers).map(|_| None).collect(),
                    expert_w13: Vec::new(),
                    expert_w13_scale: Vec::new(),
                    expert_w2: Vec::new(),
                    expert_w2_scale: Vec::new(),
                    expert_w13_second: Vec::new(),
                    expert_w2_second: Vec::new(),
                    expert_fmt: Vec::new(),
                    expert_packed_bytes: Vec::new(),
                    expert_placement: std::sync::Mutex::new(TieredExpertPlacement::new(
                        grim_memory::moe_budget::TieredExpertConfig::from_env(
                            n_layers,
                            n_exp,
                            vec![1; n_layers],
                        ),
                    )),
                    expert_gpu_banks: Vec::new(),
                    graph_state: std::sync::Mutex::new(None),
                    graph_scalars_ptrs: [
                        std::sync::atomic::AtomicU64::new(0),
                        std::sync::atomic::AtomicU64::new(0),
                    ],
                    capture_scratch: std::sync::Mutex::new(Vec::new()),
                    capture_placement: false,
                    w13_interleaved_default: false,
                    mtp_head: {
                        let draft_path = std::env::var("GRIM_INKLING2_DSPARK_GGUF")
                            .ok()
                            .filter(|p| !p.is_empty())
                            .or_else(|| {
                                let p = "models/neutrino/neutrino-2-draft.gguf";
                                std::path::Path::new(p).exists().then(|| p.to_string())
                            });
                        match draft_path {
                            Some(p) => match Inkling2MtpHead::load_dspark_gguf_path(
                                device.clone(),
                                &p,
                                Inkling2MtpConfig::default(),
                            ) {
                                Ok(h) => {
                                    eprintln!(
                                        "[neutrino] loaded 3-layer DSpark draft head ({} layers) from {p}",
                                        h.cfg.num_hidden_layers
                                    );
                                    Some(h)
                                }
                                Err(e) => {
                                    eprintln!("[neutrino] WARNING: failed to load draft head '{p}': {e}");
                                    None
                                }
                            },
                            None => None,
                        }
                    },
                    last_mtp_hiddens: std::sync::Mutex::new((0, 0, Vec::new())),
                    dflash2_taps_enabled: std::sync::atomic::AtomicBool::new(false),
                    route_hist_dev: Vec::new(),
                    route_hist_last: std::sync::Mutex::new(None),
                });
            }
        }
        let residency = parse_residency(std::env::var("GRIM_INKLING2_RESIDENCY").ok().as_deref())
            .map_err(|e| grim_core::error::Error::Config(e))?;
        let root = ws.scoped("model").scoped("llm");
        let hidden = cfg.hidden_size;

        let mut embed = Embedding::load(&root.scoped("embed"), cfg.vocab_size, hidden)?;
        if capture_placement_enabled_on(&device)
            && (placement_secondary_ord(0) == 0 || loop_on_primary_enabled())
        {
            quantize_f32_embedding_to_q6_k(&mut embed);
        }
        let embed_norm = load_f32(&root.scoped("embed_norm"), "weight", &[hidden])?;
        let final_norm = load_f32(&root.scoped("norm"), "weight", &[hidden])?;
        // Keep unembed resident on `ws.device()` (ROCm VRAM) and slice to unpadded_vocab_size at output.
        let mut unembed = Linear::load_shape(&root.scoped("unembed"), [hidden, cfg.vocab_size])?;
        // Same reasoning as the per-layer dense stack: the vocab projection is
        // the largest single matrix in the model and its transpose is a second
        // full copy (~1.8 GB here).
        if capture_placement_enabled_on(&device) {
            unembed.alias_transpose_to_weight();
            quantize_f32_linear_to_q8_0(&mut unembed);
        }

        // attention-residual query banks. The checkpoint's attn_queries.{i} bank
        // belongs to layer i+1 (verified against the checkpoint: the [3, H] banks sit
        // at i in {4, 10, 16, 22}, in front of the full-attention layers
        // {5, 11, 17, 23}); layer 0 has no attention input and gets a zero query.
        // mlp_queries.{i} banks layer i directly ([H] everywhere). The checkpoint
        // keys carry no `.weight` suffix on the query banks.
        let arws = root.scoped("attn_res");
        let mut attn_queries = Vec::with_capacity(cfg.num_hidden_layers);
        let mut mlp_queries = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            if i == 0 {
                attn_queries.push(vec![0.0f32; hidden]);
            } else {
                let shape: Vec<usize> = if cfg.layer_is_full[i] {
                    vec![3, hidden]
                } else {
                    vec![hidden]
                };
                attn_queries.push(load_f32(&arws, &format!("attn_queries.{}", i - 1), &shape)?);
            }
            mlp_queries.push(load_f32(&arws, &format!("mlp_queries.{i}"), &[hidden])?);
        }
        let output_query = load_f32(&root.scoped("attn_res"), "output_query", &[hidden])?;

        // Message-gate queries. HF's message_input.query is [n_loop, 4, H]; the TML
        // checkpoint ships two [2*n_loop, H] banks. Assembly order below is the
        // documented guess: cross_pass rows = (q, mlp) pairs, kv rows = (k, v) pairs.
        // ponytail: flip the pairing if HF parity shows message-attention mismatch.
        let n_loop = cfg.loop_layer_index_end - cfg.loop_layer_index_start;
        let mut message_queries = Vec::with_capacity(n_loop);
        if root.has_tensor("middle_cycle_cross_pass_queries") {
            let cross = load_f32(
                &root,
                "middle_cycle_cross_pass_queries",
                &[2 * n_loop, hidden],
            )?;
            let cross_kv = load_f32(
                &root,
                "middle_cycle_cross_pass_kv_queries",
                &[2 * n_loop, hidden],
            )?;
            // Message-query bank pairing variants (calibration knob until HF parity on
            // the real checkpoint settles the layout):
            // 0: cross=(q,mlp), kv=(k,v) per layer   [default]
            // 1: cross=(q,v),   kv=(k,mlp) per layer
            // 2: cross=(q,k),   kv=(v,mlp) per layer
            let pair = std::env::var("GRIM_INKLING2_MSGPAIR")
                .ok()
                .and_then(|v| v.parse::<u8>().ok())
                .unwrap_or(0);
            for j in 0..n_loop {
                let c0 = cross[j * 2 * hidden..(j * 2 + 1) * hidden].to_vec();
                let c1 = cross[(j * 2 + 1) * hidden..(j * 2 + 2) * hidden].to_vec();
                let k0 = cross_kv[j * 2 * hidden..(j * 2 + 1) * hidden].to_vec();
                let k1 = cross_kv[(j * 2 + 1) * hidden..(j * 2 + 2) * hidden].to_vec();
                let (q, k, v, mlp) = match pair {
                    1 => (c0, k0, c1, k1),
                    2 => (c0, c1, k0, k1),
                    _ => (c0, k0, k1, c1),
                };
                message_queries.push(vec![q, k, v, mlp].into_iter().flatten().collect());
            }
        } else {
            // GGUF layout: per-layer `blk.{li}.loop_msg_query.weight` [4, H].
            for li in cfg.loop_layer_index_start..cfg.loop_layer_index_end {
                let lws = root.scoped("layers").scoped(&li.to_string());
                message_queries.push(load_f32(&lws, "loop_msg_query.weight", &[4, hidden])?);
            }
        }

        let layer_weights: Vec<usize> = (0..cfg.num_hidden_layers)
            .map(|i| {
                if cfg.loop_layer_index_start <= i && i < cfg.loop_layer_index_end {
                    cfg.loop_num_passes.max(1)
                } else {
                    1
                }
            })
            .collect();
        let mut placement_cfg =
            TieredExpertConfig::from_env(cfg.num_hidden_layers, cfg.n_routed_experts, layer_weights);
        let total_exp = cfg.num_hidden_layers * cfg.n_routed_experts;
        // Task 1: `onecard` (default) keeps every layer and every expert on the
        // primary 16 GB card. No secondary GPU, no pinned host tier.
        if residency == Inkling2Residency::Onecard {
            placement_cfg.primary_gpu_slots = total_exp * 4;
            placement_cfg.secondary_gpu = None;
            placement_cfg.pinned_ram_slots = 0;
        }
        // Decode-graph capture (single contiguous segment) needs every expert
        // resident on GPU0: opt in locally (small models / gates). The 26B
        // checkpoint cannot fit this way and keeps the tiered placement, with
        // capture honestly refusing via capture_preconditions().
        if capture_placement_enabled_on(&device) {
            placement_cfg.primary_gpu_slots = total_exp * 4;
            placement_cfg.secondary_gpu = None;
            placement_cfg.pinned_ram_slots = 0;
        }
        let is_rocm = matches!(device, Device::Rocm(_));
        let inter = cfg.moe_intermediate_size;
        // Auto-enroll GPU 1 as Tier 1 (SecondaryGpu) when running on ROCm GPU 0 and GPU 1 is available.
        // Packed NVFP4/MXFP8 experts are ~3.5-4.5 MB each (~11 GB total across 3,072 experts),
        // so ~55% (looped core 6..18 weighted 3:1) fit on GPU 0 and ~45% fit on GPU 1.
        if residency != Inkling2Residency::Onecard
            && matches!(device, Device::Rocm(0))
            && placement_cfg.secondary_gpu.is_none()
            && std::env::var("GRIM_MOE_SECONDARY_GPU").is_err()
        {
            let probe = grim_backend_cpu::cpu_tensor(vec![0.0f32], Shape::new(vec![1]));
            if grim_nn::modules::move_to_device(&probe, &Device::Rocm(1)).is_ok() {
                let gpu0_slots = (total_exp * 30) / 100;
                placement_cfg.primary_gpu_slots = gpu0_slots;
                placement_cfg.secondary_gpu = Some((1, total_exp - gpu0_slots));
            }
        }
        // Capture placement: loop-layer experts ALL land on the loop device
        // (12 of 24 layers for Inkling-2-Mini ≈ 7 GB), so the non-loop experts
        // must fit the OTHER card — an even non-loop split double-books the
        // loop device and spills the tail layers to host, which is not
        // capturable at all (host->device H2D inside the bracket). Keep every
        // non-loop expert on GPU0; if a config cannot fit that, the preflight
        // expert-residency check names the spilled layers instead of failing
        // mid-capture.
        if capture_placement_enabled_on(&device)
            && grim_backend_rocm::vram_info_detailed(1).2 > 0
            && std::env::var("GRIM_MOE_SECONDARY_GPU").is_err()
            && std::env::var("GRIM_MOE_GPU0_EXPERTS").is_err()
        {
            let loop_layers = cfg.loop_layer_index_end - cfg.loop_layer_index_start;
            let non_loop = total_exp - loop_layers * cfg.n_routed_experts;
            placement_cfg.primary_gpu_slots = non_loop.max(1);
            placement_cfg.secondary_gpu = Some((1, 0));
            placement_cfg.pinned_ram_slots = 0;
        }
        // Hybrid eager: default to a two-card split before the heat-ranked tier
        // plan reassigns hot experts to primary and cold experts to secondary/host.
        if residency == Inkling2Residency::Hybrid
            && !capture_placement_enabled_on(&device)
            && placement_cfg.secondary_gpu.is_none()
        {
            placement_cfg.primary_gpu_slots = (total_exp * 30) / 100;
            placement_cfg.secondary_gpu = Some((1, total_exp - placement_cfg.primary_gpu_slots));
        }
        let mut expert_placement = TieredExpertPlacement::new(placement_cfg.clone());
        // Saved before any re-plan: the host tier target of a usage-weighted plan.
        let planned_secondary_ord = placement_cfg.secondary_gpu.map(|(ord, _)| ord);
        // Capture-only placement: every expert of a physical layer lives on
        // that layer's segment device (loop layers on GPU1, others on GPU0).
        // Set the tiers EXPLICITLY per layer: the slot-count fields are
        // weighted by loop passes, so a `primary_gpu_slots` budget silently
        // starves the tail layers and they spill to host (not capturable).
        // Eager placement is untouched unless placement is on for this device.
        if capture_placement_enabled_on(&device) {
            for i in 0..cfg.num_hidden_layers {
                let tier = if layer_is_on_secondary(&cfg, i) {
                    ExpertPlacementTier::SecondaryGpu(1)
                } else {
                    ExpertPlacementTier::PrimaryGpu
                };
                for e in 0..cfg.n_routed_experts {
                    expert_placement.set_tier(i, e, tier);
                }
            }
        }

        // T3.2 / Task 1: usage-weighted, size-aware tier plan. Opt-in
        // (GRIM_MOE_TIER_PLAN=1), and ON BY DEFAULT in `hybrid` eager mode.
        // Driven by `GRIM_MOE_HEAT_PROFILE=path.json` when supplied, or by a
        // loop-passes-weighted prior (loop layers x3) in hybrid. Hard rule:
        // capture forbids host-resident layers and cross-device bank reads, so
        // the tier plan runs EAGER ONLY; capture keeps whole-layer placement.
        let tier_plan_on = is_rocm
            && !capture_placement_enabled_on(&device)
            && match std::env::var("GRIM_MOE_TIER_PLAN").ok().as_deref() {
                Some("0" | "false" | "off") => false,
                _ => residency == Inkling2Residency::Hybrid
                    || std::env::var("GRIM_MOE_TIER_PLAN").as_deref() == Ok("1"),
            };
        if tier_plan_on {
            let heat_source: Option<HeatProfile> = match std::env::var("GRIM_MOE_HEAT_PROFILE") {
                Ok(path) if !path.is_empty() => match HeatProfile::load(std::path::Path::new(&path)) {
                    Ok(h)
                        if h.layers() == cfg.num_hidden_layers
                            && h.experts() == cfg.n_routed_experts =>
                    {
                        Some(h)
                    }
                    Ok(h) => {
                        eprintln!(
                            "[inkling2] tier plan: heat profile {path} is {}x{}, model is {}x{}; ignored",
                            h.layers(), h.experts(), cfg.num_hidden_layers, cfg.n_routed_experts
                        );
                        None
                    }
                    Err(e) => {
                        eprintln!("[inkling2] tier plan: heat profile {path} ignored: {e}");
                        None
                    }
                },
                _ => {
                    if residency == Inkling2Residency::Hybrid {
                        // Prior heat: loop layers get 3x the weight of non-loop
                        // layers, matching `loop_num_passes` before a saved
                        // `--save-heat` artifact is available.
                        let counts: Vec<Vec<u64>> = (0..cfg.num_hidden_layers)
                            .map(|l| {
                                vec![
                                    placement_cfg.layer_weights.get(l).copied().unwrap_or(1) as u64;
                                    cfg.n_routed_experts
                                ]
                            })
                            .collect();
                        Some(HeatProfile::from_usage_matrix(
                            counts,
                            "inkling2-mini",
                            cfg.num_experts_per_tok,
                            "loop_pass_prior",
                        ))
                    } else {
                        eprintln!(
                            "[inkling2] tier plan: GRIM_MOE_TIER_PLAN=1 needs GRIM_MOE_HEAT_PROFILE=path.json; keeping slot-count placement"
                        );
                        None
                    }
                }
            };
            if let Some(heat) = heat_source {
                if std::env::var("GRIM_MOE_HEAT_PROFILE")
                    .ok()
                    .is_some_and(|p| !p.is_empty())
                {
                    expert_placement.set_prior_heat(&heat);
                }
                let meta_model = expert_byte_model_from_metadata(
                    &root,
                    cfg.num_hidden_layers,
                    cfg.n_routed_experts,
                );
                let card_bytes: u64 = (0..cfg.num_hidden_layers)
                    .map(|l| {
                        let n = (0..cfg.n_routed_experts)
                            .filter(|&e| {
                                expert_placement.tier(l, e) == ExpertPlacementTier::PrimaryGpu
                            })
                            .count() as u64;
                        meta_model.expert_bytes(l).saturating_mul(n)
                    })
                    .sum();
                let plan_cfg = ExpertTierPlanConfig {
                    card_bytes,
                    host_bytes: None,
                    min_card_per_layer: cfg.num_experts_per_tok,
                    weighted: true,
                    secondary_gpu: planned_secondary_ord,
                };
                let opts = grim_memory::moe_budget::ExpertTierPlanOptions::from_env();
                let before = expert_placement.card_served_share(&heat);
                match grim_memory::moe_budget::plan_expert_tiers_with(
                    &meta_model,
                    &heat,
                    &plan_cfg,
                    &opts,
                ) {
                    Ok(plan) => {
                        let base_ord = match device {
                            Device::Rocm(o) => o as usize,
                            _ => 0,
                        };
                        let floor = std::env::var("GRIM_MOE_CARD_FLOOR_BYTES")
                            .ok()
                            .and_then(|v| v.parse::<u64>().ok())
                            .unwrap_or(512 * 1024 * 1024);
                        // Each tier is checked against ITS device: the
                        // gpu0 component against gpu0, the secondary/host
                        // component against gpu1 or host RAM. Never the sum
                        // against one card.
                        let mut card = VramBudget::new(
                            format!("inkling2 expert tiers (gpu{base_ord})"),
                            Some("GRIM_MOE_HEAT_PROFILE"),
                        );
                        card.add(
                            VramComponent::ExpertBank,
                            "gpu0 card experts (unchanged budget)",
                            plan.card_bytes_used(),
                        );
                        card.set_floor_bytes(floor);
                        let mut offcard = VramBudget::new(
                            "inkling2 expert tiers (off-card)",
                            Some("GRIM_MOE_HEAT_PROFILE"),
                        );
                        offcard.add(
                            VramComponent::ExpertBank,
                            "host/secondary experts",
                            plan.host_bytes_used(),
                        );
                        for line in card.summary_lines() {
                            eprintln!("[inkling2] {line}");
                        }
                        for line in offcard.summary_lines() {
                            eprintln!("[inkling2] {line}");
                        }
                        let (free0, _, _) = grim_backend_rocm::vram_info_detailed(base_ord);
                        let card_fit = card.fit(free0);
                        let (off_label, off_total, off_fit) = match planned_secondary_ord {
                            Some(ord) => {
                                let (free1, _, _) = grim_backend_rocm::vram_info_detailed(ord);
                                (format!("gpu{ord}"), free1, offcard.fit(free1))
                            }
                            None => {
                                let host = probe_host_ram_budget();
                                ("host RAM".to_string(), host.available_bytes, offcard.fit(host.available_bytes))
                            }
                        };
                        match (card_fit, off_fit) {
                            (Ok(res_card), Ok(res_off)) => {
                                eprintln!(
                                    "[inkling2] tier plan ({}): applying before placement - gpu{base_ord} {} MiB over {} layers ({} MiB reserved of {} MiB free), {off_label} {} MiB reserved of {} MiB, predicted served {:.1}% (was {:.1}%); measured gates run in the GPU matrix",
                                    residency.as_str(),
                                    plan.card_bytes_used() / (1 << 20),
                                    cfg.num_hidden_layers,
                                    res_card / (1 << 20),
                                    free0 / (1 << 20),
                                    res_off / (1 << 20),
                                    off_total / (1 << 20),
                                    plan.expected_served_share() * 100.0,
                                    before * 100.0
                                );
                                expert_placement.apply_plan(&plan);
                            }
                            (card_res, off_res) => {
                                if let Err(e) = card_res {
                                    eprintln!("[inkling2] tier plan refused, keeping slot-count placement: {e}");
                                }
                                if let Err(e) = off_res {
                                    eprintln!("[inkling2] tier plan refused, keeping slot-count placement: {e}");
                                }
                            }
                        }
                    }
                    Err(e) => eprintln!(
                        "[inkling2] tier plan refused, keeping slot-count placement: {e}"
                    ),
                }
            }
        }
        // One /proc scan per distinct card at most, and only if an upload fails.
        let vram_holder_cache: std::sync::Mutex<
            std::collections::HashMap<Option<String>, Vec<VramHolder>>,
        > = std::sync::Mutex::new(std::collections::HashMap::new());

        // Stream experts layer-by-layer directly into GPU 0 / GPU 1 VRAM and immediately
        // drop host `RawTensor` bytes once uploaded so we never hoard 14 GB in host DRAM.
        let mut expert_w13 = Vec::with_capacity(cfg.num_hidden_layers);
        let mut expert_w13_scale = Vec::with_capacity(cfg.num_hidden_layers);
        let mut expert_w2 = Vec::with_capacity(cfg.num_hidden_layers);
        let mut expert_w2_scale = Vec::with_capacity(cfg.num_hidden_layers);
        let mut expert_w13_second = Vec::with_capacity(cfg.num_hidden_layers);
        let mut expert_w2_second = Vec::with_capacity(cfg.num_hidden_layers);
        let mut expert_fmt = Vec::with_capacity(cfg.num_hidden_layers);
        let mut expert_packed_bytes = Vec::with_capacity(cfg.num_hidden_layers);
        let mut expert_gpu_banks: Vec<LayerGpuExpertBank> =
            Vec::with_capacity(cfg.num_hidden_layers);
        let mut w13_interleaved_default = false;

        // router bias, per layer (empty when absent)
        let router_bias: Vec<Vec<f32>> = (0..cfg.num_hidden_layers)
            .map(|i| {
                let lws = root.scoped("layers").scoped(&i.to_string()).scoped("mlp").scoped("gate");
                if lws.has_tensor("bias") {
                    load_f32(&lws, "bias", &[cfg.n_routed_experts]).unwrap_or_default()
                } else {
                    Vec::new()
                }
            })
            .collect();

        let empty_raw = || RawTensor {
            bytes: Vec::new(),
            shape: Vec::new(),
            dtype: grim_tensor::DType::U8,
            provenance: grim_tensor::QuantProvenance::GrimNative,
        };

        // M4: name the VRAM the expert banks are planned against, once, before
        // the per-layer uploads; the per-layer warnings then say what actually
        // failed to fit.
        let (free0, _q0, _t0) = grim_backend_rocm::vram_info_detailed(0);
        let (free1, _q1, _t1) = grim_backend_rocm::vram_info_detailed(1);
        eprintln!(
            "[inkling2] expert banks: gpu0 {} MiB free, gpu1 {} MiB free before upload",
            free0 / (1 << 20),
            free1 / (1 << 20)
        );
        let reserve_mb = std::env::var("GRIM_INKLING2_GPU0_RESERVE_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        let mut g0_expert_budget: u64 = if reserve_mb > 0 {
            free0.saturating_sub(reserve_mb * 1024 * 1024)
        } else {
            u64::MAX
        };
        let mut onecard_max_layer_bytes = 0u64;
        for i in 0..cfg.num_hidden_layers {
            let ews = root
                .scoped("layers")
                .scoped(&i.to_string())
                .scoped("mlp")
                .scoped("experts");
            let w13 = ews.get_raw_packed("w13_weight")?;
            let w13s = if ews.has_tensor("w13_weight_scale") {
                ews.get_raw_packed("w13_weight_scale")?
            } else {
                empty_raw()
            };
            let w2 = ews.get_raw_packed("w2_weight")?;
            let w2s = if ews.has_tensor("w2_weight_scale") {
                ews.get_raw_packed("w2_weight_scale")?
            } else {
                empty_raw()
            };
            // Onecard residency promises every expert on the primary card.
            // Preflight the measured bank footprint before uploading so a
            // larger checkpoint fails loudly with VRAM evidence instead of
            // silently spilling to host.
            let onecard_fit = residency == Inkling2Residency::Onecard
                || capture_placement_enabled_on(&device);
            let onecard_ord = match device {
                Device::Rocm(ord) => Some(ord),
                _ => None,
            };
            if onecard_fit && is_rocm {
                if let Some(ord) = onecard_ord {
                    let layer_bytes = (w13.bytes.len()
                        + w13s.bytes.len()
                        + w2.bytes.len()
                        + w2s.bytes.len()) as u64;
                    onecard_max_layer_bytes = onecard_max_layer_bytes.max(layer_bytes);
                    let (free_b, _q, total_b) = grim_backend_rocm::vram_info_detailed(ord);
                    let pdev = grim_backend_rocm::device::util::get_device_pci_bus_id(ord);
                    let holders = {
                        let mut cache = vram_holder_cache.lock().unwrap_or_else(|e| e.into_inner());
                        cache
                            .entry(pdev.clone())
                            .or_insert_with(|| probe_vram_holders_for(pdev.as_deref()))
                            .clone()
                    };
                    onecard_expert_fit_check(
                        i,
                        cfg.num_hidden_layers,
                        onecard_max_layer_bytes,
                        free_b,
                        total_b,
                        &holders,
                    )
                    .map_err(|e| {
                        grim_core::error::Error::Config(format!(
                            "{e}\nSet GRIM_INKLING2_RESIDENCY=hybrid to allow tiered expert placement."
                        ))
                    })?;
                }
            }
            let fmt = if w13.shape.get(2).copied().unwrap_or(0) == cfg.hidden_size / 2 {
                ExpertFormat::NvFp4
            } else {
                ExpertFormat::MxFp8
            };
            let load_second_level = |prefix: &str| -> Result<Vec<f32>> {
                // GGUF per-expert outer scale (`ffn_gate_up_exps.scale` / `ffn_down_exps.scale` [E] f32).
                let scale_name = format!("{prefix}_weight_scale");
                if ews.has_tensor(&scale_name) {
                    if let Ok(scales) = load_f32(&ews, &scale_name, &[cfg.n_routed_experts]) {
                        return Ok(scales);
                    }
                }
                match fmt {
                    ExpertFormat::NvFp4 => {
                        let amax_name = format!("{prefix}_weight_amax");
                        let denom_name = format!("{prefix}_weight_outer_scale_denominator");
                        if ews.has_tensor(&amax_name) {
                            let denom = load_f32(&ews, &denom_name, &[1])?[0];
                            let a = load_f32(&ews, &amax_name, &[cfg.n_routed_experts])?;
                            Ok(a.iter().map(|&v| v / denom).collect())
                        } else {
                            Ok(vec![1.0; cfg.n_routed_experts])
                        }
                    }
                    ExpertFormat::MxFp8 => Ok(vec![1.0; cfg.n_routed_experts]),
                }
            };
            let w13_second = load_second_level("w13")?;
            let w2_second = load_second_level("w2")?;

            // Capture placement invariant: a layer's grouped expert bank MUST
            // live on the device that executes that layer's segment — the
            // grouped MoE kernel indexes its bank with no residency check, so a
            // non-loop bank parked on the loop device faults the GPU the moment
            // the captured post-loop segment reads it. Non-loop layers therefore
            // stay on the base device unconditionally; if they do not fit, the
            // upload fails, the layer stays host-resident and the capture
            // preflight names it (host-resident experts are not capturable).
            let has_gpu1 = grim_backend_rocm::vram_info_detailed(1).2 > 0;
            let n_exp = cfg.n_routed_experts;
            if reserve_mb > 0 && has_gpu1 && n_exp > 0 && !layer_is_on_secondary(&cfg, i) {
                let bpe = ((w13.bytes.len() + w2.bytes.len()) / n_exp).max(1) as u64;
                let mut keep = ((g0_expert_budget / bpe) as usize).min(n_exp);
                // HIP graph capture is per-device: inside a capture bracket,
                // cross-device bank reads fail (`fence_cross_device_streams`).
                // Snap partial splits to whole-layer boundaries when graph
                // capture placement is active so every captured segment stays
                // single-device.
                if capture_placement_enabled_on(&device) && keep < n_exp {
                    keep = 0;
                }
                g0_expert_budget = g0_expert_budget.saturating_sub(keep as u64 * bpe);
                // Preserve heat-ranked placement from `apply_plan(&plan)`:
                // prioritize experts already assigned to `PrimaryGpu` before
                // pulling any remaining slots onto GPU0.
                let mut order: Vec<usize> = (0..n_exp).collect();
                order.sort_by_key(|&e| {
                    let is_primary =
                        expert_placement.tier(i, e) == ExpertPlacementTier::PrimaryGpu;
                    (!is_primary, e)
                });
                let mut kept = 0usize;
                let mut spilled = 0usize;
                for e in order {
                    if kept < keep {
                        expert_placement.set_tier(i, e, ExpertPlacementTier::PrimaryGpu);
                        kept += 1;
                    } else {
                        expert_placement.set_tier(i, e, ExpertPlacementTier::SecondaryGpu(1));
                        spilled += 1;
                    }
                }
                if spilled > 0 {
                    eprintln!(
                        "[inkling2] expert split L{i}: kept {kept}/{n_exp} on gpu0, spilled {spilled} to gpu1 (remaining_budget={} MiB, reserve={reserve_mb} MiB)",
                        g0_expert_budget / (1 << 20)
                    );
                }
            } else if capture_placement_enabled_on(&device) && !layer_is_on_secondary(&cfg, i) {
                for e in 0..n_exp {
                    expert_placement.set_tier(i, e, ExpertPlacementTier::PrimaryGpu);
                }
            }

            let mut layer_experts = Vec::with_capacity(cfg.n_routed_experts);
            let mut iq4nl_gpu0: Option<ContiguousIq4nlBank> = None;
            let mut iq4nl_gpu1: Option<(usize, ContiguousIq4nlBank)> = None;
            let mut nvfp4_gpu0: Option<ContiguousNvFp4Bank> = None;
            let mut nvfp4_gpu1: Option<(usize, ContiguousNvFp4Bank)> = None;
            let mut expert_ptrs: Option<ExpertPtrTable> = None;
            let mut all_on_gpu = false;
            let is_mxfp8_two_plane = fmt == ExpertFormat::MxFp8
                && matches!(w13.dtype.storage, grim_tensor::Storage::Native)
                && !w13s.bytes.is_empty();
            let can_gpu_slice = is_rocm
                && w13.dtype != grim_tensor::DType::U8
                // MXFP8 planes (F8_E4M3 + E8M0 scales) need the two-level repack
                // (pack_mxfp8_as_q8_0_expert); raw slicing would upload undecoded
                // E4M3 bytes that Linear's quant reader then decodes as garbage
                // (the layer-20+ NaN explosion).
                && !is_mxfp8_two_plane
                && w13.bytes.len() % cfg.n_routed_experts == 0
                && w2.bytes.len() % cfg.n_routed_experts == 0;
            let grouped_quant_layouts = if can_gpu_slice
                && std::env::var("GRIM_INKLING2_GROUPED_IQ4NL").as_deref() != Ok("0")
            {
                BankLayout::from_storage(&w13.dtype.storage)
                    .zip(BankLayout::from_storage(&w2.dtype.storage))
            } else {
                None
            };
            let is_iq4nl_bankable = grouped_quant_layouts.is_some();
            if w13.dtype == grim_tensor::DType::U8 || w13s.bytes.is_empty() {
                w13_interleaved_default = true;
            }
            let can_gpu_pack_safetensors = is_rocm
                && w13.dtype == grim_tensor::DType::U8
                && w2.dtype == grim_tensor::DType::U8
                && !w13s.bytes.is_empty()
                && !w2s.bytes.is_empty()
                && std::env::var("GRIM_INKLING2_GPU_NVFP4").as_deref() != Ok("0");
            if is_iq4nl_bankable {
                let bpe13 = w13.bytes.len() / cfg.n_routed_experts;
                let bpe2 = w2.bytes.len() / cfg.n_routed_experts;
                let mut g0_w13 = Vec::new();
                let mut g0_w2 = Vec::new();
                let mut g0_map = vec![-1i32; cfg.n_routed_experts];
                let mut g0_cnt = 0i32;
                let mut g1_ord: Option<usize> = None;
                let mut g1_w13 = Vec::new();
                let mut g1_w2 = Vec::new();
                let mut g1_map = vec![-1i32; cfg.n_routed_experts];
                let mut g1_cnt = 0i32;
                all_on_gpu = true;
                for e in 0..cfg.n_routed_experts {
                    match expert_placement.tier(i, e) {
                        ExpertPlacementTier::PrimaryGpu => {
                            g0_map[e] = g0_cnt;
                            g0_cnt += 1;
                            g0_w13.extend_from_slice(&w13.bytes[e * bpe13..(e + 1) * bpe13]);
                            g0_w2.extend_from_slice(&w2.bytes[e * bpe2..(e + 1) * bpe2]);
                        }
                        ExpertPlacementTier::SecondaryGpu(ord) => {
                            g1_ord = Some(ord);
                            g1_map[e] = g1_cnt;
                            g1_cnt += 1;
                            g1_w13.extend_from_slice(&w13.bytes[e * bpe13..(e + 1) * bpe13]);
                            g1_w2.extend_from_slice(&w2.bytes[e * bpe2..(e + 1) * bpe2]);
                        }
                        _ => {
                            all_on_gpu = false;
                        }
                    }
                }
                let (l13, l2) = grouped_quant_layouts.unwrap();
                let upload_bank = |ord: usize, w13_b: Vec<u8>, w2_b: Vec<u8>, map: &[i32]| -> Option<ContiguousIq4nlBank> {
                    use grim_tensor::{CoreTensorOps, MemoryOps};
                    let rocm = grim_backend_rocm::RocmDevice::shared(ord);
                    let w13_st = rocm.from_cpu_bytes(&w13_b, &Shape::new(vec![w13_b.len()]), grim_tensor::DType::U8).ok()?;
                    let w2_st = rocm.from_cpu_bytes(&w2_b, &Shape::new(vec![w2_b.len()]), grim_tensor::DType::U8).ok()?;
                    let map_f32: Vec<f32> = map.iter().map(|&v| f32::from_bits(v as u32)).collect();
                    let map_st = rocm.from_cpu(&map_f32, &Shape::new(vec![map.len()]), grim_tensor::DType::F32).ok()?;
                    Some(ContiguousIq4nlBank {
                        w13_bank: w13_st,
                        w2_bank: w2_st,
                        expert_map: map_st,
                        covered: map.iter().filter(|&&v| v >= 0).count(),
                        ordinal: ord,
                        w13_layout: l13,
                        w2_layout: l2,
                    })
                };
                if g0_cnt > 0 {
                    let ord0 = match device { Device::Rocm(o) => o as usize, _ => 0 };
                    iq4nl_gpu0 = upload_bank(ord0, g0_w13, g0_w2, &g0_map);
                    if iq4nl_gpu0.is_none() { all_on_gpu = false; }
                }
                if let Some(ord1) = g1_ord {
                    if g1_cnt > 0 {
                        iq4nl_gpu1 = upload_bank(ord1, g1_w13, g1_w2, &g1_map).map(|b| (ord1, b));
                        if iq4nl_gpu1.is_none() { all_on_gpu = false; }
                    }
                }
                if expert_ptrs_enabled() && (iq4nl_gpu0.is_some() || iq4nl_gpu1.is_some()) {
                    let ord0 = match device { Device::Rocm(o) => o as usize, _ => 0 };
                    let (g0_w13_b, g0_w2_b) = iq4nl_gpu0
                        .as_ref()
                        .map(|b| (b.w13_bank.device_ptr().unwrap_or(0), b.w2_bank.device_ptr().unwrap_or(0)))
                        .unwrap_or((0, 0));
                    let (g1_w13_b, g1_w2_b) = iq4nl_gpu1
                        .as_ref()
                        .map(|(_, b)| (b.w13_bank.device_ptr().unwrap_or(0), b.w2_bank.device_ptr().unwrap_or(0)))
                        .unwrap_or((0, 0));
                    if let Ok(tbl) = ExpertPtrTable::from_contiguous_banks(
                        ord0,
                        cfg.n_routed_experts,
                        bpe13,
                        bpe2,
                        &g0_map,
                        g0_w13_b,
                        g0_w2_b,
                        &g1_map,
                        g1_w13_b,
                        g1_w2_b,
                    ) {
                        expert_ptrs = tbl;
                    }
                }
            } else if fmt == ExpertFormat::NvFp4
                && can_gpu_pack_safetensors
                // Grouped NVFP4 bank (grim_nvfp4_moe_grouped): zero host router
                // sync + 2 grouped GEMVs per layer application instead of
                // 16 per-expert launches + a D2H ids read. GRIM_INKLING2_GROUPED_NVFP4=0
                // falls back to the per-expert Linear path below.
                && std::env::var("GRIM_INKLING2_GROUPED_NVFP4").as_deref() != Ok("0")
            {
                let blocks13 = hidden / 16;
                let bpe13g = 2 * inter * blocks13 * 9;
                let mut g0_w13 = Vec::new();
                let mut g0_w2 = Vec::new();
                let mut g0_map = vec![-1i32; cfg.n_routed_experts];
                let mut g0_s13 = Vec::new();
                let mut g0_s2 = Vec::new();
                let mut g0_cnt = 0i32;
                let mut g1_ord: Option<usize> = None;
                let mut g1_w13 = Vec::new();
                let mut g1_w2 = Vec::new();
                let mut g1_map = vec![-1i32; cfg.n_routed_experts];
                let mut g1_s13 = Vec::new();
                let mut g1_s2 = Vec::new();
                let mut g1_cnt = 0i32;
                all_on_gpu = true;
                for e in 0..cfg.n_routed_experts {
                    let p13 = pack_nvfp4_expert(&w13.bytes, &w13s.bytes, e, 2 * inter, hidden);
                    let p2 = pack_nvfp4_expert(&w2.bytes, &w2s.bytes, e, hidden, inter);
                    match expert_placement.tier(i, e) {
                        ExpertPlacementTier::PrimaryGpu => {
                            g0_map[e] = g0_cnt;
                            g0_cnt += 1;
                            g0_w13.extend_from_slice(&p13);
                            g0_w2.extend_from_slice(&p2);
                            g0_s13.push(w13_second[e]);
                            g0_s2.push(w2_second[e]);
                        }
                        ExpertPlacementTier::SecondaryGpu(ord) => {
                            g1_ord = Some(ord);
                            g1_map[e] = g1_cnt;
                            g1_cnt += 1;
                            g1_w13.extend_from_slice(&p13);
                            g1_w2.extend_from_slice(&p2);
                            g1_s13.push(w13_second[e]);
                            g1_s2.push(w2_second[e]);
                        }
                        _ => {
                            all_on_gpu = false;
                        }
                    }
                }
                let banked = g0_cnt as usize + g1_cnt as usize;
                assert_eq!(
                    g0_w13.len() + g1_w13.len(),
                    banked * bpe13g,
                    "nvfp4 bank13 size"
                );
                let upload_nvfp4_bank = |ord: usize,
                                         w13_b: Vec<u8>,
                                         w2_b: Vec<u8>,
                                         map: &[i32],
                                         s13: Vec<f32>,
                                         s2: Vec<f32>|
                 -> Option<ContiguousNvFp4Bank> {
                    use grim_tensor::{CoreTensorOps, MemoryOps};
                    let rocm = grim_backend_rocm::RocmDevice::shared(ord);
                    let w13_st = rocm.from_cpu_bytes(&w13_b, &Shape::new(vec![w13_b.len()]), grim_tensor::DType::U8).ok()?;
                    let w2_st = rocm.from_cpu_bytes(&w2_b, &Shape::new(vec![w2_b.len()]), grim_tensor::DType::U8).ok()?;
                    let map_f32: Vec<f32> = map.iter().map(|&v| f32::from_bits(v as u32)).collect();
                    let map_st = rocm.from_cpu(&map_f32, &Shape::new(vec![map.len()]), grim_tensor::DType::F32).ok()?;
                    let s13_st = rocm.from_cpu(&s13, &Shape::new(vec![s13.len().max(1)]), grim_tensor::DType::F32).ok()?;
                    let s2_st = rocm.from_cpu(&s2, &Shape::new(vec![s2.len().max(1)]), grim_tensor::DType::F32).ok()?;
                    Some(ContiguousNvFp4Bank {
                        w13_bank: w13_st,
                        w2_bank: w2_st,
                        expert_map: map_st,
                        covered: map.iter().filter(|&&v| v >= 0).count(),
                        ordinal: ord,
                        slot_scale13: s13_st,
                        slot_scale2: s2_st,
                    })
                };
                if g0_cnt > 0 {
                    let ord0 = match device { Device::Rocm(o) => o as usize, _ => 0 };
                    nvfp4_gpu0 = upload_nvfp4_bank(ord0, g0_w13, g0_w2, &g0_map, g0_s13, g0_s2);
                    if nvfp4_gpu0.is_none() { all_on_gpu = false; }
                }
                if let Some(ord1) = g1_ord {
                    if g1_cnt > 0 {
                        nvfp4_gpu1 = upload_nvfp4_bank(ord1, g1_w13, g1_w2, &g1_map, g1_s13, g1_s2).map(|b| (ord1, b));
                        if nvfp4_gpu1.is_none() { all_on_gpu = false; }
                    }
                }
            } else if is_mxfp8_two_plane
                && is_rocm
                && !w2s.bytes.is_empty()
                // Grouped Q8_0 bank (grim_dot4_q80_q81_moe_grouped) for the
                // MXFP8 layers: same zero-host-sync contract as the NVFP4 bank.
                && std::env::var("GRIM_INKLING2_GROUPED_MXFP8").as_deref() != Ok("0")
            {
                let bpe13g = 2 * inter * (hidden / 32) * 34;
                let bpe2g = hidden * (inter / 32) * 34;
                let mut g0_w13 = Vec::new();
                let mut g0_w2 = Vec::new();
                let mut g0_map = vec![-1i32; cfg.n_routed_experts];
                let mut g0_cnt = 0i32;
                let mut g1_ord: Option<usize> = None;
                let mut g1_w13 = Vec::new();
                let mut g1_w2 = Vec::new();
                let mut g1_map = vec![-1i32; cfg.n_routed_experts];
                let mut g1_cnt = 0i32;
                all_on_gpu = true;
                for e in 0..cfg.n_routed_experts {
                    let p13 = pack_mxfp8_as_q8_0_expert(&w13.bytes, &w13s.bytes, e, 2 * inter, hidden);
                    let p2 = pack_mxfp8_as_q8_0_expert(&w2.bytes, &w2s.bytes, e, hidden, inter);
                    assert_eq!(p13.len(), bpe13g, "mxfp8 bank13 bpe");
                    assert_eq!(p2.len(), bpe2g, "mxfp8 bank2 bpe");
                    match expert_placement.tier(i, e) {
                        ExpertPlacementTier::PrimaryGpu => {
                            g0_map[e] = g0_cnt;
                            g0_cnt += 1;
                            g0_w13.extend_from_slice(&p13);
                            g0_w2.extend_from_slice(&p2);
                        }
                        ExpertPlacementTier::SecondaryGpu(ord) => {
                            g1_ord = Some(ord);
                            g1_map[e] = g1_cnt;
                            g1_cnt += 1;
                            g1_w13.extend_from_slice(&p13);
                            g1_w2.extend_from_slice(&p2);
                        }
                        _ => {
                            all_on_gpu = false;
                        }
                    }
                }
                let upload_q80_bank = |ord: usize, w13_b: Vec<u8>, w2_b: Vec<u8>, map: &[i32]| -> Option<ContiguousIq4nlBank> {
                    use grim_tensor::{CoreTensorOps, MemoryOps};
                    let rocm = grim_backend_rocm::RocmDevice::shared(ord);
                    let w13_st = rocm.from_cpu_bytes(&w13_b, &Shape::new(vec![w13_b.len()]), grim_tensor::DType::U8).ok()?;
                    let w2_st = rocm.from_cpu_bytes(&w2_b, &Shape::new(vec![w2_b.len()]), grim_tensor::DType::U8).ok()?;
                    let map_f32: Vec<f32> = map.iter().map(|&v| f32::from_bits(v as u32)).collect();
                    let map_st = rocm.from_cpu(&map_f32, &Shape::new(vec![map.len()]), grim_tensor::DType::F32).ok()?;
                    Some(ContiguousIq4nlBank {
                        w13_bank: w13_st,
                        w2_bank: w2_st,
                        expert_map: map_st,
                        covered: map.iter().filter(|&&v| v >= 0).count(),
                        ordinal: ord,
                        w13_layout: BankLayout::Q80,
                        w2_layout: BankLayout::Q80,
                    })
                };
                if g0_cnt > 0 {
                    let ord0 = match device { Device::Rocm(o) => o as usize, _ => 0 };
                    iq4nl_gpu0 = upload_q80_bank(ord0, g0_w13, g0_w2, &g0_map);
                    if iq4nl_gpu0.is_none() { all_on_gpu = false; }
                }
                if let Some(ord1) = g1_ord {
                    if g1_cnt > 0 {
                        iq4nl_gpu1 = upload_q80_bank(ord1, g1_w13, g1_w2, &g1_map).map(|b| (ord1, b));
                        if iq4nl_gpu1.is_none() { all_on_gpu = false; }
                    }
                }
            } else if can_gpu_slice
                || can_gpu_pack_safetensors
                // MXFP8 layers: repack E4M3+E8M0 planes to Q8_0 per expert (GPU-resident)
                || (is_rocm
                    && fmt == ExpertFormat::MxFp8
                    && !w13s.bytes.is_empty()
                    && !w2s.bytes.is_empty())
            {
                let bpe13 = w13.bytes.len() / cfg.n_routed_experts;
                let bpe2 = w2.bytes.len() / cfg.n_routed_experts;
                all_on_gpu = true;
                for e in 0..cfg.n_routed_experts {
                    let target_dev = match expert_placement.tier(i, e) {
                        ExpertPlacementTier::PrimaryGpu => Some(device.clone()),
                        ExpertPlacementTier::SecondaryGpu(ord) => Some(Device::Rocm(ord)),
                        _ => None,
                    };
                    if let Some(tdev) = target_dev {
                        let (r13, r2) = if can_gpu_slice {
                            (
                                RawTensor {
                                    bytes: w13.bytes[e * bpe13..(e + 1) * bpe13].to_vec(),
                                    shape: vec![2 * inter, hidden],
                                    dtype: w13.dtype.clone(),
                                    provenance: w13.provenance.clone(),
                                },
                                RawTensor {
                                    bytes: w2.bytes[e * bpe2..(e + 1) * bpe2].to_vec(),
                                    shape: vec![hidden, inter],
                                    dtype: w2.dtype.clone(),
                                    provenance: w2.provenance.clone(),
                                },
                            )
                        } else {
                            let (b13, b2, dt) = match fmt {
                                ExpertFormat::NvFp4 => (
                                    pack_nvfp4_expert(&w13.bytes, &w13s.bytes, e, 2 * inter, hidden),
                                    pack_nvfp4_expert(&w2.bytes, &w2s.bytes, e, hidden, inter),
                                    grim_tensor::DType {
                                        arith: grim_tensor::ArithType::F32,
                                        storage: grim_tensor::Storage::FloatPack(
                                            grim_tensor::FloatPackScheme::NvFp4,
                                        ),
                                    },
                                ),
                                ExpertFormat::MxFp8 => (
                                    pack_mxfp8_as_q8_0_expert(&w13.bytes, &w13s.bytes, e, 2 * inter, hidden),
                                    pack_mxfp8_as_q8_0_expert(&w2.bytes, &w2s.bytes, e, hidden, inter),
                                    grim_tensor::DType {
                                        arith: grim_tensor::ArithType::F32,
                                        storage: grim_tensor::Storage::KQuant(
                                            grim_tensor::KQuantScheme::Q80,
                                        ),
                                    },
                                ),
                            };
                            (
                                RawTensor {
                                    bytes: b13,
                                    shape: vec![2 * inter, hidden],
                                    dtype: dt.clone(),
                                    provenance: w13.provenance.clone(),
                                },
                                RawTensor {
                                    bytes: b2,
                                    shape: vec![hidden, inter],
                                    dtype: dt,
                                    provenance: w2.provenance.clone(),
                                },
                            )
                        };
                        let t13 = ws.materialize_raw_on_device(
                            r13,
                            Shape::new(vec![2 * inter, hidden]),
                            &tdev,
                        );
                        let t2 = ws.materialize_raw_on_device(
                            r2,
                            Shape::new(vec![hidden, inter]),
                            &tdev,
                        );
                        if let (Ok(t13), Ok(t2)) = (t13, t2) {
                            layer_experts.push(Some((
                                tdev,
                                Linear::from_tensor(t13, None),
                                Linear::from_tensor(t2, None),
                            )));
                            continue;
                        }
                    }
                    all_on_gpu = false;
                    layer_experts.push(None);
                }
            } else {
                layer_experts.resize_with(cfg.n_routed_experts, || None);
            }
            let banked_n = layer_experts.iter().filter(|e| e.is_some()).count();
            if std::env::var("GRIM_INKLING2_BANK_PROBE").as_deref() == Ok("1") {
                eprintln!("[bank-probe] layer {i}: banked {banked_n}/{}", cfg.n_routed_experts);
            }
            expert_gpu_banks.push(LayerGpuExpertBank {
                experts: layer_experts,
                iq4nl_gpu0,
                iq4nl_gpu1,
                nvfp4_gpu0,
                nvfp4_gpu1,
                expert_ptrs,
            });

            // Drop host RawTensor bytes immediately when every expert in this layer is in GPU VRAM.
            // Record the packed size first: the byte model must stay size-aware
            // for layers whose host copy is about to be dropped.
            expert_packed_bytes.push(
                (w13.bytes.len() + w13s.bytes.len() + w2.bytes.len() + w2s.bytes.len()) as u64,
            );
            if all_on_gpu {
                expert_w13.push(empty_raw());
                expert_w13_scale.push(empty_raw());
                expert_w2.push(empty_raw());
                expert_w2_scale.push(empty_raw());
            } else {
                // LOUD spill: this layer's experts stay host-resident and every
                // token bounces through DRAM (the "experts in host ram" cliff —
                // usually VRAM exhaustion from a zombie process holding the cards).
                // Name the device the bank was aimed at, the bytes still missing,
                // and (once per card) the processes holding it.
                let target_ord = match expert_placement.tier(i, 0) {
                    ExpertPlacementTier::SecondaryGpu(ord) => ord,
                    _ => 0,
                };
                let layer_bytes = (w13.bytes.len()
                    + w13s.bytes.len()
                    + w2.bytes.len()
                    + w2s.bytes.len()) as u64;
                let per_expert = layer_bytes / cfg.n_routed_experts.max(1) as u64;
                let still_needed =
                    per_expert.saturating_mul((cfg.n_routed_experts - banked_n) as u64);
                let pdev = grim_backend_rocm::device::util::get_device_pci_bus_id(target_ord);
                let holders = {
                    let mut cache =
                        vram_holder_cache.lock().unwrap_or_else(|e| e.into_inner());
                    cache
                        .entry(pdev.clone())
                        .or_insert_with(|| probe_vram_holders_for(pdev.as_deref()))
                        .clone()
                };
                let (free_b, _q, total_b) = grim_backend_rocm::vram_info_detailed(target_ord);
                let holder_msg = match vram_preflight(
                    still_needed,
                    free_b,
                    total_b,
                    &holders,
                    "the expert bank",
                ) {
                    Ok(()) => format!(
                        "gpu{target_ord} has {} MiB free of {} MiB",
                        free_b >> 20,
                        total_b >> 20
                    ),
                    Err(e) => e.to_string(),
                };
                if onecard_fit {
                    // Onecard / capture placement promises all experts on gpu0.
                    // Never silently fall back to host-resident experts.
                    return Err(grim_core::error::Error::Config(format!(
                        "onecard residency: expert bank upload FAILED at layer {i} — {}/{} experts banked, {} would spill to host\n[inkling2] {holder_msg}\nSet GRIM_INKLING2_RESIDENCY=hybrid to allow tiered expert placement.",
                        banked_n,
                        cfg.n_routed_experts,
                        cfg.n_routed_experts - banked_n
                    )));
                }
                eprintln!(
                    "[inkling2] WARNING layer {i}: expert bank upload FAILED — {}/{} experts banked, {} host-resident (MoE will spill to system memory)\n[inkling2] {holder_msg}",
                    banked_n,
                    cfg.n_routed_experts,
                    cfg.n_routed_experts - banked_n
                );
                let budget = expert_placement_budget(
                    cfg.num_hidden_layers,
                    cfg.n_routed_experts,
                    &expert_packed_bytes,
                    &expert_placement,
                );
                for line in budget.summary_lines() {
                    eprintln!("[inkling2] {line}");
                }
                expert_w13.push(w13);
                expert_w13_scale.push(w13s);
                expert_w2.push(w2);
                expert_w2_scale.push(w2s);
            }

            // Capture placement: release pooled staging blocks between layers.
            // Each bank upload builds one large host->device copy per layer; the
            // caching allocator holds those transient blocks (up to its 2.8 GiB
            // cap) and the resident banks then cannot fit — the load OOMs ~28 MB
            // short of the full set.
            if capture_placement_enabled_on(&device) {
                let base_ord = match device {
                    Device::Rocm(o) => o as usize,
                    _ => 0,
                };
                grim_backend_rocm::RocmDevice::shared(base_ord).empty_cache();
                let loop_ord = placement_secondary_ord(base_ord);
                if loop_ord != base_ord {
                    grim_backend_rocm::RocmDevice::shared(loop_ord).empty_cache();
                }
            }
            expert_w13_second.push(w13_second);
            expert_w2_second.push(w2_second);
            expert_fmt.push(fmt);
        }

        let capture_placement = capture_placement_enabled_on(&device)
            && matches!(device, Device::Rocm(0));
        // T3.2 post-upload check: the metadata byte model planned the tiers.
        // The streamed packed bytes are now known per layer - warn loudly when
        // the estimate was off by more than 1% on a layer, because the plan's
        // byte guarantees inherit that error.
        if is_rocm
            && !capture_placement
            && std::env::var("GRIM_MOE_TIER_PLAN").as_deref() == Ok("1")
            && std::env::var("GRIM_MOE_HEAT_PROFILE").is_ok_and(|p| !p.is_empty())
        {
            let meta_model =
                expert_byte_model_from_metadata(&root, cfg.num_hidden_layers, cfg.n_routed_experts);
            let streamed = ExpertByteModel::from_packed_totals(
                expert_packed_bytes.iter().copied(),
                cfg.n_routed_experts,
            );
            for l in 0..cfg.num_hidden_layers {
                let (est, act) = (meta_model.expert_bytes(l), streamed.expert_bytes(l));
                if act > 0 && est.abs_diff(act) * 100 > act {
                    eprintln!(
                        "[inkling2] tier plan: layer {l} expert size estimate {est} B vs streamed {act} B differ by >1%; plan byte guarantees are estimates"
                    );
                }
            }
        }
        let loop_seg_ord = if loop_on_primary_enabled() {
            1
        } else {
            placement_secondary_ord(0)
        };
        let root_dev1 = if capture_placement {
            Some(root.with_device(Device::Rocm(loop_seg_ord)))
        } else {
            None
        };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let on_sec = layer_is_on_secondary(&cfg, i);
            let src = if on_sec { root_dev1.as_ref().unwrap_or(&root) } else { &root };
            let layer = Inkling2LoopLayer::load(src, &cfg, i)?;
            layers.push(layer);
        }
        let expert_placement = std::sync::Mutex::new(expert_placement);

        let (
            embed_norm_dev,
            final_norm_dev,
            output_query_dev,
            attn_queries_tmp,
            mlp_queries_tmp,
            message_queries_tmp,
        ) = if let Device::Rocm(ord) = device {
            use grim_tensor::CoreTensorOps;
            let rocm = grim_backend_rocm::RocmDevice::shared(ord as usize);
            let aq: Vec<_> = attn_queries
                .iter()
                .map(|q| rocm.from_cpu(q, &Shape::new(vec![q.len() / hidden, hidden]), grim_tensor::DType::F32).ok())
                .collect();
            let mq: Vec<_> = mlp_queries
                .iter()
                .map(|q| rocm.from_cpu(q, &Shape::new(vec![1, hidden]), grim_tensor::DType::F32).ok())
                .collect();
            let msgq: Vec<_> = message_queries
                .iter()
                .map(|q| rocm.from_cpu(q, &Shape::new(vec![4, hidden]), grim_tensor::DType::F32).ok())
                .collect();
            (
                rocm.from_cpu(&embed_norm, &Shape::new(vec![hidden]), grim_tensor::DType::F32).ok(),
                rocm.from_cpu(&final_norm, &Shape::new(vec![hidden]), grim_tensor::DType::F32).ok(),
                rocm.from_cpu(&output_query, &Shape::new(vec![1, hidden]), grim_tensor::DType::F32).ok(),
                aq,
                mq,
                msgq,
            )
        } else {
            (
                None,
                None,
                None,
                (0..attn_queries.len()).map(|_| None).collect(),
                (0..mlp_queries.len()).map(|_| None).collect(),
                (0..message_queries.len()).map(|_| None).collect(),
            )
        };
        let attn_queries_dev = attn_queries_tmp;
        let mlp_queries_dev = mlp_queries_tmp;
        let message_queries_dev = message_queries_tmp;
        // Capture placement: GPU1 copies of banks read by the GPU1 segment.
        let (attn_queries_dev1, mlp_queries_dev1, message_queries_dev1): (
            Vec<Option<Box<dyn grim_tensor::BackendStorage>>>,
            Vec<Option<Box<dyn grim_tensor::BackendStorage>>>,
            Vec<Option<Box<dyn grim_tensor::BackendStorage>>>,
        ) = if capture_placement {
            use grim_tensor::CoreTensorOps;
            let rocm1 = grim_backend_rocm::RocmDevice::shared(if loop_on_primary_enabled() {
                1
            } else {
                placement_secondary_ord(0)
            });
            let on_sec = |i: usize| layer_is_on_secondary(&cfg, i);
            (
                (0..cfg.num_hidden_layers)
                    .map(|i| {
                        if on_sec(i) && !attn_queries[i].is_empty() {
                            rocm1.from_cpu(&attn_queries[i], &Shape::new(vec![attn_queries[i].len()/hidden, hidden]), grim_tensor::DType::F32).ok()
                        } else { None }
                    })
                    .collect(),
                (0..cfg.num_hidden_layers)
                    .map(|i| {
                        if on_sec(i) && !mlp_queries[i].is_empty() {
                            rocm1.from_cpu(&mlp_queries[i], &Shape::new(vec![1, hidden]), grim_tensor::DType::F32).ok()
                        } else { None }
                    })
                    .collect(),
                (0..message_queries.len())
                    .map(|j| {
                        if loop_on_primary_enabled() || message_queries[j].is_empty() {
                            None
                        } else {
                            rocm1.from_cpu(&message_queries[j], &Shape::new(vec![4, hidden]), grim_tensor::DType::F32).ok()
                        }
                    })
                    .collect(),
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        let mut router_bias_dev1: Vec<Option<Box<dyn grim_tensor::BackendStorage>>> = Vec::new();
        let router_bias_dev: Vec<Option<Box<dyn grim_tensor::BackendStorage>>> =
            if let Device::Rocm(ord) = device {
                use grim_tensor::CoreTensorOps;
                let rocm = grim_backend_rocm::RocmDevice::shared(ord as usize);
                router_bias
                    .iter()
                    .map(|b| {
                        if b.is_empty() {
                            None
                        } else {
                            rocm.from_cpu(b, &Shape::new(vec![b.len()]), grim_tensor::DType::F32).ok()
                        }
                    })
                    .collect()
            } else {
                (0..cfg.num_hidden_layers).map(|_| None).collect()
            };
        if capture_placement {
            use grim_tensor::CoreTensorOps;
            let rocm1 = grim_backend_rocm::RocmDevice::shared(placement_secondary_ord(0));
            router_bias_dev1 = router_bias
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    if layer_is_on_secondary(&cfg, i) && !b.is_empty() {
                        rocm1.from_cpu(b, &Shape::new(vec![b.len()]), grim_tensor::DType::F32).ok()
                    } else {
                        None
                    }
                })
                .collect();
        }
        let mtp_head = if ws.has_tensor("mtp.fuse_weight") {
            match Inkling2MtpHead::load(
                device.clone(),
                &ws.scoped("mtp"),
                Inkling2MtpConfig::default(),
            ) {
                Ok(h) => {
                    eprintln!(
                        "[inkling2] Loaded folded 3-layer DFlare MTP head ({} layers) from .grim",
                        h.cfg.num_hidden_layers
                    );
                    Some(h)
                }
                Err(e) => {
                    eprintln!("[inkling2] WARNING: failed to load folded MTP head: {e}");
                    None
                }
            }
        } else if let Ok(dspark_path) = std::env::var("GRIM_INKLING2_DSPARK_GGUF") {
            match Inkling2MtpHead::load_dspark_gguf_path(
                device.clone(),
                &dspark_path,
                Inkling2MtpConfig::default(),
            ) {
                Ok(h) => {
                    eprintln!(
                        "[inkling2] Loaded 3-layer DSpark draft head ({} layers) from {dspark_path}",
                        h.cfg.num_hidden_layers
                    );
                    Some(h)
                }
                Err(e) => {
                    eprintln!("[inkling2] WARNING: failed to load DSpark GGUF '{dspark_path}': {e}");
                    None
                }
            }
        } else {
            None
        };

        // C3 routing record: one U32 histogram per participating device so the
        // atomic increments never cross a PCIe link; the host sums the buffers
        // on the single readback.
        let route_hist_dev: Vec<(usize, Box<dyn grim_tensor::BackendStorage>)> =
            if route_hist_enabled() && is_rocm {
                use grim_tensor::CoreTensorOps;
                let mut v = Vec::new();
                // Derive the device count instead of assuming two cards: the
                // record must cover every device the loop can execute on.
                let n_dev = grim_backend_rocm::enumerate_devices().unwrap_or(0);
                for ord in 0..n_dev {
                    if ord > 0 && grim_backend_rocm::vram_info_detailed(ord).2 == 0 {
                        continue;
                    }
                    let rocm = grim_backend_rocm::RocmDevice::shared(ord);
                    v.push((
                        ord,
                        rocm.zeros(
                            &Shape::new(vec![cfg.num_hidden_layers * cfg.n_routed_experts]),
                            grim_tensor::DType::U32,
                        )?,
                    ));
                }
                v
            } else {
                Vec::new()
            };
        Ok(Self {
            cfg,
            device,
            embed,
            embed_norm,
            embed_norm_dev,
            layers,
            attn_queries,
            attn_queries_dev,
            attn_queries_dev1,
            mlp_queries,
            mlp_queries_dev,
            mlp_queries_dev1,
            message_queries,
            message_queries_dev,
            message_queries_dev1,
            output_query,
            output_query_dev,
            final_norm,
            final_norm_dev,
            unembed,
            expert_w13,
            expert_w13_scale,
            expert_w2,
            expert_w2_scale,
            expert_w13_second,
            expert_w2_second,
            expert_fmt,
            expert_packed_bytes,
            expert_placement,
            expert_gpu_banks,
            graph_state: std::sync::Mutex::new(None),
            graph_scalars_ptrs: [
                std::sync::atomic::AtomicU64::new(0),
                std::sync::atomic::AtomicU64::new(0),
            ],
            capture_scratch: std::sync::Mutex::new(Vec::new()),
            emitted_override: std::sync::Mutex::new(None),
            capture_placement,
            w13_interleaved_default,
            mtp_head,
            last_mtp_hiddens: std::sync::Mutex::new((0, 0, Vec::new())),
            dflash2_taps_enabled: std::sync::atomic::AtomicBool::new(false),
            route_hist_dev,
            route_hist_last: std::sync::Mutex::new(None),
            router_bias,
            trellis_codebook_dev: None,
            nf_table_dev: None,
            nf_rot_scratch: std::sync::Mutex::new(None),
            tb_moe_scratch: std::sync::Mutex::new(None),
            router_bias_dev,
            router_bias_dev1,
        })
    }

    /// Read the accumulated router top-k histogram ONCE: `[num_layers][num_experts]`
    /// counts, summed across the per-device buffers. `Ok(None)` unless
    /// `GRIM_INKLING2_ROUTE_HIST=1` was set at load.
    ///
    /// This is the only host readback of the routing record: one D2H per
    /// participating device, never per layer. A failed readback is returned as
    /// an error, never folded into `None` - a caller must not mistake a copy
    /// failure for "recording disabled".
    pub fn read_route_hist(&self) -> grim_tensor::error::Result<Option<Vec<Vec<u64>>>> {
        if self.route_hist_dev.is_empty() {
            return Ok(None);
        }
        let layers = self.cfg.num_hidden_layers;
        let n_exp = self.cfg.n_routed_experts.max(1);
        let mut acc = vec![0u64; layers * n_exp];
        for (ord, buf) in &self.route_hist_dev {
            let rocm = grim_backend_rocm::RocmDevice::shared(*ord);
            rocm.synchronize();
            let st = buf
                .as_any()
                .downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| {
                    grim_tensor::error::Error::Backend(format!(
                        "read_route_hist: device {ord} histogram buffer is not ROCm storage"
                    ))
                })?;
            let raw = st.copy_to_host()?;
            for (i, c) in raw.chunks_exact(4).enumerate().take(acc.len()) {
                acc[i] += u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64;
            }
        }
        Ok(Some(acc.chunks(n_exp).map(|r| r.to_vec()).collect()))
    }

    /// Router passes per layer (3 for loop layers, 1 otherwise).
    pub fn layer_passes(&self) -> Vec<usize> {
        (0..self.cfg.num_hidden_layers)
            .map(|l| {
                if self.cfg.loop_layer_index_start <= l && l < self.cfg.loop_layer_index_end {
                    INKLING2_LOOP_LAYER_PASSES
                } else {
                    1
                }
            })
            .collect()
    }

    /// One readback per step (never per layer) of the device-side routing
    /// histogram written by `moe_gpu`, feeding decaying heat for
    /// `--save-heat` export and load-time `GRIM_MOE_HEAT_PROFILE` tier plans.
    /// Returns the number of routed experts observed in this step.
    pub fn step_decaying_heat(&self) -> grim_tensor::error::Result<usize> {
        let Some(hist) = self.read_route_hist()? else {
            return Ok(0);
        };
        let delta = {
            let mut last = self.route_hist_last.lock().unwrap_or_else(|e| e.into_inner());
            let prev = last.as_deref();
            let d: Vec<Vec<u64>> = (0..hist.len())
                .map(|l| {
                    (0..hist[l].len())
                        .map(|e| {
                            let cur = hist[l][e];
                            let old = prev.and_then(|p| p.get(l)).and_then(|r| r.get(e)).copied().unwrap_or(0);
                            cur.saturating_sub(old)
                        })
                        .collect()
                })
                .collect();
            *last = Some(hist);
            d
        };
        let passes = self.layer_passes();
        let mut p = self.expert_placement.lock().unwrap_or_else(|e| e.into_inner());
        Ok(p.decaying_heat_mut().observe_delta(&delta, &passes))
    }

    fn w13_interleaved(&self) -> bool {
        match std::env::var("GRIM_INKLING2_W13_INTERLEAVED").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => self.w13_interleaved_default,
        }
    }

    /// Sigmoid top-k router (fp32, reference `Inkling2LoopTopKRouter`).
    /// When `use_gate_bias` is enabled, `router_bias` (`exp_probs_b.bias`) is added
    /// only for top-k selection; routing weights use the unbiased `sigmoid(dot(x, w))`.
    fn route(&self, layer: usize, x: &[f32]) -> (Vec<usize>, Vec<f32>) {
        // TML original: bias for top-k selection (see moe_gpu note)
        let has_bias = self.router_bias.get(layer).map(|b| !b.is_empty()).unwrap_or(false);
        let use_bias = has_bias
            && std::env::var("GRIM_INKLING2_ROUTER_BIAS").as_deref() != Ok("0");
        let raw_scores: Vec<f32> = self.layers[layer]
            .router_w
            .chunks(self.cfg.hidden_size)
            .map(|row| sigmoid(x.iter().zip(row).map(|(a, b)| a * b).sum::<f32>()))
            .collect();
        let sel_scores: Vec<f32> = if use_bias {
            raw_scores
                .iter()
                .enumerate()
                .map(|(e, &s)| s + self.router_bias[layer][e])
                .collect()
        } else {
            raw_scores.clone()
        };
        let k = self.cfg.num_experts_per_tok;
        let mut idx: Vec<usize> = (0..sel_scores.len()).collect();
        idx.sort_by(|a, b| sel_scores[*b].total_cmp(&sel_scores[*a]));
        idx.truncate(k);
        let mut weights: Vec<f32> = idx.iter().map(|&i| raw_scores[i]).collect();
        let sum: f32 = weights.iter().sum::<f32>() + 1e-20;
        for w in &mut weights {
            *w /= sum;
        }
        for w in &mut weights {
            *w *= self.cfg.route_scale;
        }
        (idx, weights)
    }

    /// Softcapped-SwiGLU MoE for one token; partitions routed experts by
    /// `TieredExpertPlacement` (PrimaryGpu -> SecondaryGpu -> PinnedRam -> NvmeSpill)
    /// and updates hysteresis-gated promotion counters.
    fn moe(&self, layer: usize, x: &[f32]) -> Vec<f32> {
        let (experts, weights) = self.route(layer, x);
        let plan = if let Ok(mut p) = self.expert_placement.lock() {
            let plan = p.plan_dispatch(layer, &experts);
            for &e in &experts {
                p.record_usage(layer, e);
            }
            Some(plan)
        } else {
            None
        };
        let hidden = self.cfg.hidden_size;
        let inter = self.cfg.moe_intermediate_size;
        let mut out = vec![0.0f32; hidden];

        // Dispatch in tier order: PrimaryGpu -> SecondaryGpu (activation-routed) -> PinnedRam -> NvmeSpill.
        let ordered: Vec<usize> = match plan {
            Some(p) => p
                .primary_gpu
                .into_iter()
                .chain(p.secondary_gpu)
                .chain(p.pinned_ram)
                .chain(p.nvme_spill)
                .collect(),
            None => experts.clone(),
        };
        let tail_skip: f32 = std::env::var("GRIM_MOE_TAIL_SKIP_THRESH")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.0);
        // The HF checkpoint's w13_weight rows are gate/up INTERLEAVED (gate0,up0,gate1,up1,
        // ...): verified against the HF reference dequant (old/inkling2-ref/hf_l0_e0_w13.npy,
        // hf row r == packed row 2r). Default interleaved; GRIM_INKLING2_W13_INTERLEAVED=0
        // opts out for non-interleaved containers (e.g. converted GGUFs).
        let interleaved_w13 = self.w13_interleaved();

        // Partition active GPU experts by device so GPU 0 and GPU 1 execute concurrently
        // with a single activation upload per GPU per layer.
        let mut gpu0_work: Vec<(usize, f32, &Linear, &Linear)> = Vec::new();
        let mut gpu1_work: Vec<(usize, f32, &Device, &Linear, &Linear)> = Vec::new();
        let mut cpu_work: Vec<(usize, f32)> = Vec::new();
        for e in ordered {
            let w = experts
                .iter()
                .position(|&ex| ex == e)
                .map(|idx| weights[idx])
                .unwrap_or(0.0);
            if tail_skip > 0.0 && w < tail_skip {
                continue;
            }
            if let Some(Some((edev, lin13, lin2))) = self
                .expert_gpu_banks
                .get(layer)
                .and_then(|b| b.experts.get(e))
            {
                if *edev == self.device {
                    gpu0_work.push((e, w, lin13, lin2));
                } else {
                    gpu1_work.push((e, w, edev, lin13, lin2));
                }
            } else if self
                .expert_w13
                .get(layer)
                .is_some_and(|t| !t.bytes.is_empty())
            {
                cpu_work.push((e, w));
            }
        }

        let run_gpu_expert = |x_dev: &Tensor,
                              edev: &Device,
                              e: usize,
                              lin13: &Linear,
                              lin2: &Linear|
         -> Vec<f32> {
            macro_rules! fail {
                ($op:expr, $err:expr) => {
                    panic!("inkling2 moe l{layer} e{e} on {edev:?}: {}: {}", $op, $err)
                };
            }
            let s13 = self.expert_w13_second[layer][e];
            let s2 = self.expert_w2_second[layer][e];
            let gu_dev = lin13.forward(x_dev).unwrap_or_else(|err| fail!("w13 forward", err));
            let y_dev = if let Device::Rocm(ord) = *edev {
                let rocm = grim_backend_rocm::RocmDevice::shared(ord as usize);
                let (h_st, _) = rocm
                    .inkling2_moe_swiglu_softcap(
                        gu_dev.storage().as_ref(),
                        1,
                        inter,
                        s13,
                        self.cfg.mlp_gate_softcap,
                        self.cfg.mlp_up_softcap,
                        interleaved_w13,
                    )
                    .unwrap_or_else(|err| fail!("swiglu softcap", err));
                let h_dev = Tensor::new(
                    std::sync::Arc::from(h_st),
                    Shape::new(vec![1, inter]),
                    grim_tensor::DType::F32,
                    grim_tensor::QuantProvenance::default(),
                    edev.clone(),
                );
                let out_t = lin2.forward(&h_dev).unwrap_or_else(|err| fail!("w2 forward", err));
                rocm.synchronize();
                out_t
            } else {
                let gu = gu_dev.to_vec_f32().unwrap_or_else(|err| fail!("w13 readback", err));
                if gu.len() != 2 * inter {
                    fail!("w13 width", format!("got {}, expected {}", gu.len(), 2 * inter));
                }
                let mut h = vec![0.0f32; inter];
                for i in 0..inter {
                    let (g_raw, u_raw) = if interleaved_w13 {
                        (gu[2 * i], gu[2 * i + 1])
                    } else {
                        (gu[i], gu[inter + i])
                    };
                    let g = g_raw * s13;
                    let u = u_raw * s13;
                    h[i] = softcap(g, self.cfg.mlp_gate_softcap)
                        * sigmoid(g)
                        * softcap(u, self.cfg.mlp_up_softcap);
                }
                let h_cpu = grim_backend_cpu::cpu_tensor(h, Shape::new(vec![1, inter]));
                lin2.forward(&h_cpu).unwrap_or_else(|err| fail!("w2 forward", err))
            };
            let mut y = y_dev.to_vec_f32().unwrap_or_else(|err| fail!("w2 readback", err));
            if y.len() != hidden {
                fail!("w2 width", format!("got {}, expected {}", y.len(), hidden));
            }
            if (s2 - 1.0).abs() > 1e-7 {
                for v in &mut y {
                    *v *= s2;
                }
            }
            y
        };

        // Run GPU 0 and GPU 1 expert groups concurrently (1 activation H2D per GPU).
        let (out0, out1) = std::thread::scope(|scope| {
            let h1 = if !gpu1_work.is_empty() {
                let g1_ref = &gpu1_work;
                Some(scope.spawn(move || {
                    let mut acc = vec![0.0f32; hidden];
                    let x_cpu =
                        grim_backend_cpu::cpu_tensor(x.to_vec(), Shape::new(vec![1, hidden]));
                    let edev = g1_ref[0].2;
                    let x_dev = grim_nn::modules::move_to_device(&x_cpu, edev).unwrap_or(x_cpu);
                    for &(e, w, dev, lin13, lin2) in g1_ref {
                        let y = run_gpu_expert(&x_dev, dev, e, lin13, lin2);
                        for (a, &yv) in acc.iter_mut().zip(&y) {
                            *a += w * yv;
                        }
                    }
                    acc
                }))
            } else {
                None
            };

            let mut acc0 = vec![0.0f32; hidden];
            if !gpu0_work.is_empty() {
                let x_cpu = grim_backend_cpu::cpu_tensor(x.to_vec(), Shape::new(vec![1, hidden]));
                let x_dev =
                    grim_nn::modules::move_to_device(&x_cpu, &self.device).unwrap_or(x_cpu);
                for &(e, w, lin13, lin2) in &gpu0_work {
                    let y = run_gpu_expert(&x_dev, &self.device, e, lin13, lin2);
                    for (a, &yv) in acc0.iter_mut().zip(&y) {
                        *a += w * yv;
                    }
                }
            }
            let acc1 = h1.map(|h| {
                h.join()
                    .unwrap_or_else(|_| panic!("inkling2 moe l{layer} gpu1 expert thread panicked"))
            });
            (acc0, acc1)
        });

        for (a, &v0) in out.iter_mut().zip(&out0) {
            *a += v0;
        }
        if let Some(v1) = out1 {
            for (a, &yv) in out.iter_mut().zip(&v1) {
                *a += yv;
            }
        }

        for (e, w) in cpu_work {
            let w13 = dequant_expert_plane(
                &self.expert_w13[layer],
                &self.expert_w13_scale[layer],
                self.expert_w13_second[layer][e],
                self.expert_fmt[layer],
                self.cfg.n_routed_experts,
                e,
                2 * inter,
                hidden,
            );
            // w13 rows: interleaved (gate_i,up_i) per the HF checkpoint layout
            // (see moe_gpu note); GRIM_INKLING2_W13_INTERLEAVED=0 = concatenated
            let interleaved = self.w13_interleaved();
            let mut h = vec![0.0f32; inter];
            for i in 0..inter {
                let row: &[f32] = &w13[i * hidden..(i + 1) * hidden];
                let (g_v, u_v) = if interleaved {
                    let g_row: &[f32] = &w13[(2 * i) * hidden..(2 * i + 1) * hidden];
                    let u_row: &[f32] = &w13[(2 * i + 1) * hidden..(2 * i + 2) * hidden];
                    (
                        g_row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>(),
                        u_row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>(),
                    )
                } else {
                    (
                        row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>(),
                        w13[(inter + i) * hidden..(inter + i + 1) * hidden]
                            .iter()
                            .zip(x)
                            .map(|(a, b)| a * b)
                            .sum::<f32>(),
                    )
                };
                let _ = g_v;
                h[i] = softcap(g_v, self.cfg.mlp_gate_softcap)
                    * sigmoid(g_v)
                    * softcap(u_v, self.cfg.mlp_up_softcap);
            }
            let w2 = dequant_expert_plane(
                &self.expert_w2[layer],
                &self.expert_w2_scale[layer],
                self.expert_w2_second[layer][e],
                self.expert_fmt[layer],
                self.cfg.n_routed_experts,
                e,
                hidden,
                inter,
            );
            for (o, acc) in out.iter_mut().enumerate() {
                *acc += w
                    * h.iter()
                        .zip(&w2[o * inter..(o + 1) * inter])
                        .map(|(a, b)| a * b)
                        .sum::<f32>();
            }
        }
        out
    }

    /// Expert-batched MoE for `seq > 1` prefill: groups tokens by routed expert so each
    /// active expert runs a single `[M_e, hidden]` batched GEMM (engaging ROCm WMMA,
    /// sdot4/sdot8 GEMM, and MMQ LDS kernels) concurrently across GPU 0 and GPU 1.
    fn moe_batch(&self, layer: usize, x_all: &[f32], seq: usize) -> Vec<f32> {
        let hidden = self.cfg.hidden_size;
        let inter = self.cfg.moe_intermediate_size;
        // The HF checkpoint's w13_weight rows are gate/up INTERLEAVED (gate0,up0,gate1,up1,
        // ...): verified against the HF reference dequant (old/inkling2-ref/hf_l0_e0_w13.npy,
        // hf row r == packed row 2r). Default interleaved; GRIM_INKLING2_W13_INTERLEAVED=0
        // opts out for non-interleaved containers (e.g. converted GGUFs).
        let interleaved_w13 = self.w13_interleaved();
        // Correctness fallback: the GPU expert banks only cover non-U8 planes
        // (can_gpu_slice excludes packed NVFP4 U8). When ANY expert of this layer
        // has no bank (e.g. the safetensors NVFP4 container), compute the whole
        // layer's MoE on the host via `moe` — dropping unbanked experts (the old
        // behavior) silently zeroed the MoE and produced garbage.
        // ponytail: device NVFP4 GEMV banks are the perf phase; host fallback is
        // correct but slow.
        let any_unbanked = self
            .expert_gpu_banks
            .get(layer)
            .map(|b| b.experts.iter().any(|e| e.is_none()))
            .unwrap_or(true);
        // Bake-off arm 1 (GRIM_MOE_BATCH_ROW_EXACT=1): serve every row through
        // the SAME per-token `moe` path plain decode uses, so an M-row window is
        // bitwise equal to M single-row steps by construction. Costs the
        // weight sharing across rows (each row re-reads its experts); the
        // default arm 2 keeps the sharing and is not bitwise.
        let row_exact = matches!(
            std::env::var("GRIM_MOE_BATCH_ROW_EXACT").as_deref(),
            Ok("1" | "true" | "on")
        );
        if any_unbanked || row_exact {
            let mut out = vec![0.0f32; seq * hidden];
            for s in 0..seq {
                let mo = self.moe(layer, &x_all[s * hidden..(s + 1) * hidden]);
                out[s * hidden..(s + 1) * hidden].copy_from_slice(&mo);
            }
            return out;
        }

        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); self.cfg.n_routed_experts];
        for s in 0..seq {
            let (experts, weights) = self.route(layer, &x_all[s * hidden..(s + 1) * hidden]);
            for (&e, &w) in experts.iter().zip(&weights) {
                by_expert[e].push((s, w));
            }
        }

        let mut gpu0_jobs: Vec<(usize, Vec<(usize, f32)>, &Linear, &Linear)> = Vec::new();
        let mut gpu1_jobs: Vec<(usize, Vec<(usize, f32)>, &Device, &Linear, &Linear)> = Vec::new();
        let mut cpu_jobs: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();

        for (e, toks) in by_expert.into_iter().enumerate() {
            if toks.is_empty() {
                continue;
            }
            if let Some(Some((edev, lin13, lin2))) = self
                .expert_gpu_banks
                .get(layer)
                .and_then(|b| b.experts.get(e))
            {
                if *edev == self.device {
                    gpu0_jobs.push((e, toks, lin13, lin2));
                } else {
                    gpu1_jobs.push((e, toks, edev, lin13, lin2));
                }
            } else if self
                .expert_w13
                .get(layer)
                .is_some_and(|t| !t.bytes.is_empty())
            {
                cpu_jobs.push((e, toks));
            }
        }

        let run_gpu_bank = |edev: &Device, jobs: &[(usize, Vec<(usize, f32)>, &Linear, &Linear)]| -> Option<Vec<f32>> {
            if jobs.is_empty() {
                return None;
            }
            let Device::Rocm(ord) = *edev else {
                return None;
            };
            use grim_tensor::CoreTensorOps;
            let rocm = grim_backend_rocm::RocmDevice::shared(ord as usize);
            let total_m: usize = jobs.iter().map(|(_, t, _, _)| t.len()).sum();
            let mut tok_ids_flat = Vec::with_capacity(total_m);
            let mut weights_flat = Vec::with_capacity(total_m);
            let mut offsets = Vec::with_capacity(jobs.len());
            for (_, toks, _, _) in jobs {
                offsets.push(tok_ids_flat.len());
                for &(s, w) in toks {
                    tok_ids_flat.push(s as f32);
                    weights_flat.push(w);
                }
            }
            let x_all_dev = rocm.from_cpu(x_all, &Shape::new(vec![seq, hidden]), grim_tensor::DType::F32).ok()?;
            let tok_ids_dev = rocm.from_cpu(&tok_ids_flat, &Shape::new(vec![total_m]), grim_tensor::DType::F32).ok()?;
            let weights_dev = rocm.from_cpu(&weights_flat, &Shape::new(vec![total_m]), grim_tensor::DType::F32).ok()?;
            let out_dev = rocm.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32).ok()?;

            for ((e, toks, lin13, lin2), &off) in jobs.iter().zip(&offsets) {
                let m = toks.len();
                let s13 = self.expert_w13_second[layer][*e];
                let s2 = self.expert_w2_second[layer][*e];
                let (x_st, _) = rocm.inkling2_moe_gather(x_all_dev.as_ref(), tok_ids_dev.as_ref(), off, m, hidden).ok()?;
                let x_dev = Tensor::new(
                    std::sync::Arc::from(x_st),
                    Shape::new(vec![m, hidden]),
                    grim_tensor::DType::F32,
                    grim_tensor::QuantProvenance::default(),
                    edev.clone(),
                );
                let gu_dev = lin13.forward(&x_dev).ok()?;
                let (h_st, _) = rocm
                    .inkling2_moe_swiglu_softcap(
                        gu_dev.storage().as_ref(),
                        m,
                        inter,
                        s13,
                        self.cfg.mlp_gate_softcap,
                        self.cfg.mlp_up_softcap,
                        interleaved_w13,
                    )
                    .ok()?;
                let h_dev = Tensor::new(
                    std::sync::Arc::from(h_st),
                    Shape::new(vec![m, inter]),
                    grim_tensor::DType::F32,
                    grim_tensor::QuantProvenance::default(),
                    edev.clone(),
                );
                let y_dev = lin2.forward(&h_dev).ok()?;
                rocm.inkling2_moe_scatter_add_inplace(
                    y_dev.storage().as_ref(),
                    tok_ids_dev.as_ref(),
                    weights_dev.as_ref(),
                    out_dev.as_ref(),
                    off,
                    m,
                    hidden,
                    s2,
                )
                .ok()?;
            }
            rocm.synchronize();
            out_dev.to_cpu_vec_f32().ok()
        };

        let mut out = vec![0.0f32; seq * hidden];
        let gpu1_dev_opt = gpu1_jobs.first().map(|j| j.2.clone());
        let gpu1_slim: Vec<(usize, Vec<(usize, f32)>, &Linear, &Linear)> = gpu1_jobs
            .into_iter()
            .map(|(e, toks, _, lin13, lin2)| (e, toks, lin13, lin2))
            .collect();
        let has_gpu0 = !gpu0_jobs.is_empty();
        let has_gpu1 = gpu1_dev_opt.is_some();
        let (out0, out1) = std::thread::scope(|s| {
            let h1 = gpu1_dev_opt.as_ref().map(|d1| {
                let jobs1 = &gpu1_slim;
                s.spawn(move || run_gpu_bank(d1, jobs1))
            });
            let r0 = run_gpu_bank(&self.device, &gpu0_jobs);
            let r1 = h1.map(|h| {
                h.join()
                    .expect("inkling2 moe_batch: gpu1 expert thread panicked")
            });
            (r0, r1)
        });
        if has_gpu0 {
            let v0 = out0.expect("inkling2 moe_batch: gpu0 run_gpu_bank failed");
            for (a, &b) in out.iter_mut().zip(&v0) {
                *a += b;
            }
        }
        if has_gpu1 {
            let v1 = out1
                .flatten()
                .expect("inkling2 moe_batch: gpu1 run_gpu_bank failed");
            for (a, &b) in out.iter_mut().zip(&v1) {
                *a += b;
            }
        }
        if !cpu_jobs.is_empty() {
            // Unbanked experts are already routed to per-token `self.moe` by the
            // earlier `any_unbanked` guard; reaching here indicates a logic bug.
            panic!(
                "inkling2 moe_batch: unexpected cpu_jobs (len={}) after bank coverage check",
                cpu_jobs.len()
            );
        }
        out
    }

    /// Per-position non-causal block-state pooling (reference
    /// `Inkling2LoopBlockAttentionResidual`): at every position the learned queries
    /// attend over that position's own stacked block states + the partial state.
    /// `block_states` is [pos][state][H]; `partial` is seq*H. Returns nq vectors of
    /// seq*H.
    fn block_attention(
        &self,
        queries: &[f32],
        nq: usize,
        block_states: &[Vec<Vec<f32>>],
        partial: &[f32],
    ) -> Vec<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let seq = partial.len() / h;
        let scale = (h as f32).sqrt().recip();
        let mut out = vec![vec![0.0f32; seq * h]; nq];
        for s in 0..seq {
            let mut states: Vec<&[f32]> = block_states[s].iter().map(|v| v.as_slice()).collect();
            states.push(&partial[s * h..(s + 1) * h]);
            let normed: Vec<Vec<f32>> = states
                .iter()
                .map(|st| rms_norm(st, None, self.cfg.rms_norm_eps, self.cfg.hidden_size))
                .collect();
            for qi in 0..nq {
                let q = &queries[qi * h..(qi + 1) * h];
                let weights: Vec<f32> = normed
                    .iter()
                    .map(|k| scale * q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>())
                    .collect();
                let max = weights.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = weights.iter().map(|w| (w - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for (ki, k) in normed.iter().enumerate() {
                    let wk = exps[ki] / sum;
                    for (d, a) in out[qi][s * h..(s + 1) * h].iter_mut().enumerate() {
                        *a += wk * k[d];
                    }
                }
            }
        }
        out
    }


    /// One attention sublayer. `q_in`/`k_in`/`v_in` are the (already normed) inputs.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        layer: &Inkling2LoopLayer,
        layer_idx: usize,
        q_in: &[f32],
        k_in: &[f32],
        v_in: &[f32],
        seq: usize,
        positions: &[u32],
        slot: &mut Inkling2LoopSlotState,
    ) -> Vec<f32> {
        let (nq, nkv, hd) = (layer.nq, layer.nkv, layer.hd);
        let groups = nq / nkv;

        // Fast device-resident ROCm path: single q_in_dev upload feeds wq, wr, sink, o_gate;
        // Q/rel L2-clip, rel_proj matmul, WMMA/Split-KV attention, gated sigmoid mul, and wo all stay on GPU.
        if let Device::Rocm(base_ord) = self.device {
            use grim_tensor::CoreTensorOps;
            let rocm0 = grim_backend_rocm::RocmDevice::shared(base_ord as usize);
            let q_in_cpu = grim_backend_cpu::cpu_tensor(q_in.to_vec(), Shape::new(vec![seq, layer.hidden]));
            let q_in_dev = grim_nn::modules::move_to_device(&q_in_cpu, &self.device).unwrap_or(q_in_cpu);

            // Device-resident K/V + sconv + K L2-clip + V RMSNorm + KV append on GPU 0
            let k_in_dev = if !layer.is_full {
                q_in_dev.clone()
            } else {
                let kc = grim_backend_cpu::cpu_tensor(k_in.to_vec(), Shape::new(vec![seq, layer.hidden]));
                grim_nn::modules::move_to_device(&kc, &self.device).unwrap_or(kc)
            };
            let v_in_dev = if !layer.is_full {
                q_in_dev.clone()
            } else {
                let vc = grim_backend_cpu::cpu_tensor(v_in.to_vec(), Shape::new(vec![seq, layer.hidden]));
                grim_nn::modules::move_to_device(&vc, &self.device).unwrap_or(vc)
            };
            let kv_dim = nkv * hd;
            let hist = layer.k.saturating_sub(1).max(1);
            if slot.k_sconv_dev.is_none() {
                slot.k_sconv_dev = rocm0.zeros(&Shape::new(vec![hist, kv_dim]), grim_tensor::DType::F32).ok();
                slot.k_sconv_len = 0;
            }
            if slot.v_sconv_dev.is_none() {
                slot.v_sconv_dev = rocm0.zeros(&Shape::new(vec![hist, kv_dim]), grim_tensor::DType::F32).ok();
                slot.v_sconv_len = 0;
            }
            let kv_dev_res = (|| -> grim_tensor::error::Result<(Box<dyn grim_tensor::BackendStorage>, Box<dyn grim_tensor::BackendStorage>)> {
                let k_lin = layer.wk.forward(&k_in_dev)?;
                let v_lin = layer.wv.forward(&v_in_dev)?;
                let ks_w = layer.k_conv_static_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("k_conv_static_dev".into()))?;
                let vs_w = layer.v_conv_static_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("v_conv_static_dev".into()))?;
                let k_st = slot.k_sconv_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("k_sconv_dev".into()))?;
                let v_st = slot.v_sconv_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("v_sconv_dev".into()))?;
                let (k_conv, v_conv) = if layer.is_full {
                    let kp_w = layer.k_conv_proj_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("k_conv_proj_dev".into()))?;
                    let vp_w = layer.v_conv_proj_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("v_conv_proj_dev".into()))?;
                    let k_taps = rocm_linear_f32(&rocm0, k_in_dev.storage().as_ref(), kp_w, seq, nkv * layer.k)?;
                    let v_taps = rocm_linear_f32(&rocm0, v_in_dev.storage().as_ref(), vp_w, seq, nkv * layer.k)?;
                    let (kc, _) = rocm0.inkling2_sconv_dynamic(k_lin.storage().as_ref(), k_taps.as_ref(), ks_w, k_st, seq, nkv, hd, layer.k, slot.k_sconv_len)?;
                    let (vc, _) = rocm0.inkling2_sconv_dynamic(v_lin.storage().as_ref(), v_taps.as_ref(), vs_w, v_st, seq, nkv, hd, layer.k, slot.v_sconv_len)?;
                    (kc, vc)
                } else {
                    let (kc, _) = rocm0.inkling2_sconv_static(k_lin.storage().as_ref(), ks_w, k_st, seq, kv_dim, layer.k, slot.k_sconv_len)?;
                    let (vc, _) = rocm0.inkling2_sconv_static(v_lin.storage().as_ref(), vs_w, v_st, seq, kv_dim, layer.k, slot.v_sconv_len)?;
                    (kc, vc)
                };
                slot.k_sconv_len = (slot.k_sconv_len + seq).min(hist);
                slot.v_sconv_len = (slot.v_sconv_len + seq).min(hist);
                rocm0.inkling2_l2_clip_inplace(
                    k_conv.as_ref(),
                    None,
                    None,
                    self.cfg.qk_l2_clip_threshold,
                    seq,
                    nkv,
                    hd,
                )?;
                let (v_normed, _) = rocm0.inkling2_rmsnorm(
                    v_conv.as_ref(),
                    None,
                    seq * nkv,
                    hd,
                    self.cfg.rms_norm_eps,
                )?;
                Ok((k_conv, v_normed))
            })();

            let window = layer.sliding_window;
            let use_k8v4 = layer.is_full
                && !matches!(
                    std::env::var("GRIM_KV_ARENA").as_deref(),
                    Ok("f16" | "f32" | "F16" | "F32")
                );
            let arena_ord = if layer.is_full {
                let has_gpu1 = grim_backend_rocm::vram_info_detailed(1).2 > 0;
                // Place looped full-attention layers (6 slots: 11x3 + 17x3) on GPU 1 (~11.5 GiB free)
                // and non-looped full-attention layers (2 slots: 5x1 + 23x1) on GPU 0 (~4.2 GiB free)
                // so all 8 K8V4 slots fit in VRAM up to 1M tokens (3.5 GiB on GPU 0 + 10.5 GiB on GPU 1).
                if has_gpu1 && layer_is_on_secondary(&self.cfg, layer_idx) {
                    1
                } else {
                    base_ord as usize
                }
            } else {
                base_ord as usize
            };
            if slot.gpu_kv.is_none() {
                let init_cap = if let Some(w) = window {
                    (w + seq).max(2048)
                } else {
                    std::env::var("GRIM_KV_CACHE_LEN")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(seq.max(4096))
                        .max(seq)
                };
                let arena_f32 = !use_k8v4
                && std::env::var("GRIM_KV_ARENA").as_deref() != Ok("f16");
            slot.gpu_kv = Inkling2GpuKvArena::new(arena_ord, use_k8v4, arena_f32, nkv, hd, init_cap);
            }
            if let (Some(arena), Ok((k_dev, v_dev))) = (slot.gpu_kv.as_mut(), kv_dev_res) {
                if arena.append_dev(k_dev.as_ref(), v_dev.as_ref(), base_ord as usize, seq, window) {
                    let pos_scales: Option<Vec<f32>> = if layer.is_full {
                        Some(
                            positions
                                .iter()
                                .map(|&p| {
                                    1.0 + self.cfg.log_scaling_alpha
                                        * (((p as f64 + 1.0) / self.cfg.log_scaling_n_floor as f64)
                                            .max(1.0)
                                            .ln() as f32)
                                })
                                .collect(),
                        )
                    } else {
                        None
                    };
                    let res = (|| -> grim_tensor::error::Result<Vec<f32>> {
                        let q_dev = layer.wq.forward(&q_in_dev)?;
                        let wr_dev = layer.wr.forward(&q_in_dev)?;
                        let sinks_dev = layer.sink.forward(&q_in_dev)?;
                        let gate_dev = layer.o_gate.forward(&q_in_dev)?;
                        let ps_dev = match &pos_scales {
                            Some(ps) => Some(rocm0.from_cpu(ps, &Shape::new(vec![seq]), grim_tensor::DType::F32)?),
                            None => None,
                        };
                        rocm0.inkling2_l2_clip_inplace(
                            q_dev.storage().as_ref(),
                            layer.q_scale_dev.as_deref(),
                            ps_dev.as_deref(),
                            self.cfg.qk_l2_clip_threshold,
                            seq,
                            nq,
                            hd,
                        )?;
                        rocm0.inkling2_l2_clip_inplace(
                            wr_dev.storage().as_ref(),
                            layer.rel_scale_dev.as_deref(),
                            ps_dev.as_deref(),
                            self.cfg.rel_l2_clip_threshold,
                            seq,
                            nq,
                            layer.d_rel,
                        )?;
                        let rel_w_storage;
                        let rel_proj_t_ref: &dyn grim_tensor::BackendStorage = match &layer.rel_proj_dev {
                            Some(b) => b.as_ref(),
                            None => {
                                let mut rpt = vec![0.0f32; layer.rel_extent * layer.d_rel];
                                for d in 0..layer.d_rel {
                                    for e in 0..layer.rel_extent {
                                        rpt[e * layer.d_rel + d] = layer.rel_proj[d * layer.rel_extent + e];
                                    }
                                }
                                rel_w_storage = rocm0.from_cpu(
                                    &rpt,
                                    &Shape::new(vec![layer.rel_extent, layer.d_rel]),
                                    grim_tensor::DType::F32,
                                )?;
                                rel_w_storage.as_ref()
                            }
                        };

                        let kv_len = arena.len;
                        let cache_offset = (kv_len - seq) as u32;
                        let out_shape = Shape::new(vec![seq, nq, hd]);

                        let attn_st: Box<dyn grim_tensor::BackendStorage> = if arena.ordinal == base_ord as usize {
                            let (out_st, _) = if arena.is_k8v4 {
                                rocm0.qkv_attention_inkling2_k8v4(
                                    q_dev.storage().as_ref(),
                                    arena.k_buf.as_ref(),
                                    arena.v_buf.as_ref(),
                                    Some(wr_dev.storage().as_ref()),
                                    Some(rel_proj_t_ref),
                                    Some(sinks_dev.storage().as_ref()),
                                    nkv,
                                    kv_len,
                                    cache_offset,
                                    layer.d_rel,
                                    layer.rel_extent,
                                    &out_shape,
                                )?
                            } else if arena.is_f32 {
                                rocm0.qkv_attention_inkling2_f32(
                                    q_dev.storage().as_ref(),
                                    arena.k_buf.as_ref(),
                                    arena.v_buf.as_ref(),
                                    Some(wr_dev.storage().as_ref()),
                                    Some(rel_proj_t_ref),
                                    Some(sinks_dev.storage().as_ref()),
                                    nkv,
                                    kv_len,
                                    cache_offset,
                                    window,
                                    layer.d_rel,
                                    layer.rel_extent,
                                    &out_shape,
                                )?
                            } else {
                                rocm0.qkv_attention_inkling2_f16(
                                    q_dev.storage().as_ref(),
                                    arena.k_buf.as_ref(),
                                    arena.v_buf.as_ref(),
                                    Some(wr_dev.storage().as_ref()),
                                    Some(rel_proj_t_ref),
                                    Some(sinks_dev.storage().as_ref()),
                                    nkv,
                                    kv_len,
                                    cache_offset,
                                    window,
                                    layer.d_rel,
                                    layer.rel_extent,
                                    &out_shape,
                                )?
                            };
                            out_st
                        } else {
                            // Cross-GPU full-attention slot on GPU 1: transfer compact wr_dev ([seq, nq, d_rel], 64x smaller than rel_logits)
                            rocm0.synchronize();
                            let rocm1 = grim_backend_rocm::RocmDevice::shared(arena.ordinal);
                            let q1 = rocm1.from_cpu(&q_dev.to_vec_f32()?, &Shape::new(vec![seq, nq, hd]), grim_tensor::DType::F32)?;
                            let rq1 = rocm1.from_cpu(&wr_dev.to_vec_f32()?, &Shape::new(vec![seq, nq, layer.d_rel]), grim_tensor::DType::F32)?;
                            let mut rpt = vec![0.0f32; layer.rel_extent * layer.d_rel];
                            for d in 0..layer.d_rel {
                                for e in 0..layer.rel_extent {
                                    rpt[e * layer.d_rel + d] = layer.rel_proj[d * layer.rel_extent + e];
                                }
                            }
                            let rp1 = rocm1.from_cpu(&rpt, &Shape::new(vec![layer.rel_extent, layer.d_rel]), grim_tensor::DType::F32)?;
                            let s1 = rocm1.from_cpu(&sinks_dev.to_vec_f32()?, &Shape::new(vec![seq, nq]), grim_tensor::DType::F32)?;
                            let (out1, _) = if arena.is_k8v4 {
                                rocm1.qkv_attention_inkling2_k8v4(
                                    q1.as_ref(),
                                    arena.k_buf.as_ref(),
                                    arena.v_buf.as_ref(),
                                    Some(rq1.as_ref()),
                                    Some(rp1.as_ref()),
                                    Some(s1.as_ref()),
                                    nkv,
                                    kv_len,
                                    cache_offset,
                                    layer.d_rel,
                                    layer.rel_extent,
                                    &out_shape,
                                )?
                            } else if arena.is_f32 {
                                rocm1.qkv_attention_inkling2_f32(
                                    q1.as_ref(),
                                    arena.k_buf.as_ref(),
                                    arena.v_buf.as_ref(),
                                    Some(rq1.as_ref()),
                                    Some(rp1.as_ref()),
                                    Some(s1.as_ref()),
                                    nkv,
                                    kv_len,
                                    cache_offset,
                                    window,
                                    layer.d_rel,
                                    layer.rel_extent,
                                    &out_shape,
                                )?
                            } else {
                                rocm1.qkv_attention_inkling2_f16(
                                    q1.as_ref(),
                                    arena.k_buf.as_ref(),
                                    arena.v_buf.as_ref(),
                                    Some(rq1.as_ref()),
                                    Some(rp1.as_ref()),
                                    Some(s1.as_ref()),
                                    nkv,
                                    kv_len,
                                    cache_offset,
                                    window,
                                    layer.d_rel,
                                    layer.rel_extent,
                                    &out_shape,
                                )?
                            };
                            rocm1.synchronize();
                            let out_host = out1.to_cpu_vec_f32()?;
                            rocm0.from_cpu(&out_host, &Shape::new(vec![seq, nq * hd]), grim_tensor::DType::F32)?
                        };

                        rocm0.inkling2_gated_sigmoid_mul_inplace(
                            attn_st.as_ref(),
                            gate_dev.storage().as_ref(),
                            seq * nq * hd,
                        )?;
                        let attn_tensor = Tensor::new(
                            std::sync::Arc::from(attn_st),
                            Shape::new(vec![seq, nq * hd]),
                            grim_tensor::DType::F32,
                            grim_tensor::QuantProvenance::default(),
                            self.device.clone(),
                        );
                        let wo_dev = layer.wo.forward(&attn_tensor)?;
                        rocm0.synchronize();
                        wo_dev.to_vec_f32()
                    })();
                    if let Ok(out) = res {
                        return out;
                    }
                }
            }
        }

        // Q: device-resident linear + scaled/L2 clip (+ log scaling on full layers)
        let q_flat = linear_on_device(&self.device, &layer.wq, q_in, seq, layer.hidden);
        let mut q_contig = q_flat;
        for s in 0..seq {
            let pos_scale = if layer.is_full {
                1.0 + self.cfg.log_scaling_alpha
                    * (((positions[s] as f64 + 1.0) / self.cfg.log_scaling_n_floor as f64)
                        .max(1.0)
                        .ln() as f32)
            } else {
                1.0
            };
            for h in 0..nq {
                let row = &mut q_contig[(s * nq + h) * hd..(s * nq + h + 1) * hd];
                let mut sum_sq = 0.0f32;
                for d in 0..hd {
                    let v = row[d] * layer.q_scale[h * hd + d] * pos_scale;
                    row[d] = v;
                    sum_sq += v * v;
                }
                let factor = (self.cfg.qk_l2_clip_threshold / (sum_sq.sqrt() + 1e-6)).min(1.0);
                if factor < 1.0 {
                    for v in row.iter_mut() {
                        *v *= factor;
                    }
                }
            }
        }

        // K/V: device-resident linear + sconv + norm (L2 clip for K, unweighted RMS for V)
        let mut k = linear_on_device(&self.device, &layer.wk, k_in, seq, layer.hidden);
        let mut v = linear_on_device(&self.device, &layer.wv, v_in, seq, layer.hidden);
        if layer.is_full {
            k = dynamic_sconv(
                &k,
                k_in,
                &layer.k_conv_static,
                layer.k_conv_proj.as_ref().unwrap(),
                layer.k,
                nkv,
                seq,
                nkv * hd,
                layer.hidden,
                &mut slot.k_sconv_state,
            );
            v = dynamic_sconv(
                &v,
                v_in,
                &layer.v_conv_static,
                layer.v_conv_proj.as_ref().unwrap(),
                layer.k,
                nkv,
                seq,
                nkv * hd,
                layer.hidden,
                &mut slot.v_sconv_state,
            );
        } else {
            k = static_sconv(
                &k,
                &layer.k_conv_static,
                layer.k,
                seq,
                nkv * hd,
                &mut slot.k_sconv_state,
            );
            v = static_sconv(
                &v,
                &layer.v_conv_static,
                layer.k,
                seq,
                nkv * hd,
                &mut slot.v_sconv_state,
            );
        }

        // K: per-head L2 clip in-place; V: unweighted RMS norm in-place
        for s in 0..seq {
            for h in 0..nkv {
                let krow = &mut k[(s * nkv + h) * hd..(s * nkv + h + 1) * hd];
                let knorm = krow.iter().map(|x| x * x).sum::<f32>().sqrt();
                let kfac = (self.cfg.qk_l2_clip_threshold / (knorm + 1e-6)).min(1.0);
                if kfac < 1.0 {
                    for x in krow.iter_mut() {
                        *x *= kfac;
                    }
                }
                let vrow = &mut v[(s * nkv + h) * hd..(s * nkv + h + 1) * hd];
                let mean_sq = vrow.iter().map(|x| x * x).sum::<f32>() / hd as f32;
                let inv = 1.0 / (mean_sq + self.cfg.rms_norm_eps).sqrt();
                for x in vrow.iter_mut() {
                    *x *= inv;
                }
            }
        }

        let wr_all = linear_on_device(&self.device, &layer.wr, q_in, seq, layer.hidden);
        let sinks_all = linear_on_device(&self.device, &layer.sink, q_in, seq, layer.hidden);
        let window = layer.sliding_window;

        // Compute clipped relative-position query states `[seq * nq, d_rel]`
        let d_rel = layer.d_rel;
        let mut rel_flat = vec![0.0f32; seq * nq * d_rel];
        for s in 0..seq {
            let pos_scale = if layer.is_full {
                1.0 + self.cfg.log_scaling_alpha
                    * (((positions[s] as f64 + 1.0) / self.cfg.log_scaling_n_floor as f64)
                        .max(1.0)
                        .ln() as f32)
            } else {
                1.0
            };
            for h in 0..nq {
                let src = &wr_all[(s * nq + h) * d_rel..(s * nq + h + 1) * d_rel];
                let dst = &mut rel_flat[(s * nq + h) * d_rel..(s * nq + h + 1) * d_rel];
                let mut sum_sq = 0.0f32;
                for d in 0..d_rel {
                    let rv = src[d] * layer.rel_scale[h * d_rel + d] * pos_scale;
                    dst[d] = rv;
                    sum_sq += rv * rv;
                }
                let factor = (self.cfg.rel_l2_clip_threshold / (sum_sq.sqrt() + 1e-6)).min(1.0);
                if factor < 1.0 {
                    for rv in dst.iter_mut() {
                        *rv *= factor;
                    }
                }
            }
        }

        // Fast ROCm GPU path: device-resident KV arena (F16 for sliding, K8V4 across GPU 0/1 for full)
        // + fused WMMA FlashAttention (prefill) / Split-KV FlashDecode (decode).
        let gpu_attn: Option<Vec<f32>> = if let Device::Rocm(base_ord) = self.device {
            use grim_tensor::CoreTensorOps;
            let use_k8v4 = layer.is_full
                && !matches!(
                    std::env::var("GRIM_KV_ARENA").as_deref(),
                    Ok("f16" | "f32" | "F16" | "F32")
                );
            let arena_ord = if layer.is_full {
                let has_gpu1 = grim_backend_rocm::vram_info_detailed(1).2 > 0;
                if has_gpu1 && layer_is_on_secondary(&self.cfg, layer_idx) {
                    1
                } else {
                    base_ord as usize
                }
            } else {
                base_ord as usize
            };
            if slot.gpu_kv.is_none() {
                let init_cap = if let Some(w) = window {
                    (w + seq).max(2048)
                } else {
                    std::env::var("GRIM_KV_CACHE_LEN")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(seq.max(4096))
                        .min(32768)
                        .max(seq)
                };
                let arena_f32 = !use_k8v4
                && std::env::var("GRIM_KV_ARENA").as_deref() != Ok("f16");
            slot.gpu_kv = Inkling2GpuKvArena::new(arena_ord, use_k8v4, arena_f32, nkv, hd, init_cap);
            }
            if let Some(arena) = slot.gpu_kv.as_mut() {
                if arena.append_f32(&k, &v, seq, window) {
                    let rocm = grim_backend_rocm::RocmDevice::shared(arena.ordinal);
                    let kv_len = arena.len;
                    let cache_offset = (kv_len - seq) as u32;
                    let q_shape = Shape::new(vec![seq, nq, hd]);
                    let out_shape = Shape::new(vec![seq, nq, hd]);
                    let rel_in_shape = Shape::new(vec![seq, nq, d_rel]);
                    let rel_w_shape = Shape::new(vec![layer.rel_extent, d_rel]);
                    let sink_shape = Shape::new(vec![seq, nq]);
                    let res = (|| -> grim_tensor::error::Result<Vec<f32>> {
                        let q_dev = rocm.from_cpu(&q_contig, &q_shape, grim_tensor::DType::F32)?;
                        let rel_in_dev = rocm.from_cpu(&rel_flat, &rel_in_shape, grim_tensor::DType::F32)?;
                        let mut rpt = vec![0.0f32; layer.rel_extent * d_rel];
                        for d in 0..d_rel {
                            for e in 0..layer.rel_extent {
                                rpt[e * d_rel + d] = layer.rel_proj[d * layer.rel_extent + e];
                            }
                        }
                        let rel_w_dev = rocm.from_cpu(&rpt, &rel_w_shape, grim_tensor::DType::F32)?;
                        let sinks_dev = rocm.from_cpu(&sinks_all, &sink_shape, grim_tensor::DType::F32)?;
                        let (out_st, _) = if arena.is_k8v4 {
                            rocm.qkv_attention_inkling2_k8v4(
                                q_dev.as_ref(),
                                arena.k_buf.as_ref(),
                                arena.v_buf.as_ref(),
                                Some(rel_in_dev.as_ref()),
                                Some(rel_w_dev.as_ref()),
                                Some(sinks_dev.as_ref()),
                                nkv,
                                kv_len,
                                cache_offset,
                                d_rel,
                                layer.rel_extent,
                                &out_shape,
                            )?
                        } else if arena.is_f32 {
                            rocm.qkv_attention_inkling2_f32(
                                q_dev.as_ref(),
                                arena.k_buf.as_ref(),
                                arena.v_buf.as_ref(),
                                Some(rel_in_dev.as_ref()),
                                Some(rel_w_dev.as_ref()),
                                Some(sinks_dev.as_ref()),
                                nkv,
                                kv_len,
                                cache_offset,
                                window,
                                d_rel,
                                layer.rel_extent,
                                &out_shape,
                            )?
                        } else {
                            rocm.qkv_attention_inkling2_f16(
                                q_dev.as_ref(),
                                arena.k_buf.as_ref(),
                                arena.v_buf.as_ref(),
                                Some(rel_in_dev.as_ref()),
                                Some(rel_w_dev.as_ref()),
                                Some(sinks_dev.as_ref()),
                                nkv,
                                kv_len,
                                cache_offset,
                                window,
                                d_rel,
                                layer.rel_extent,
                                &out_shape,
                            )?
                        };
                        rocm.synchronize();
                        out_st.to_cpu_vec_f32()
                    })();
                    res.ok()
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let attn = if let Some(gpu_out) = gpu_attn {
            gpu_out
        } else {
            // CPU fallback path (used on Device::Cpu or if GPU arena allocation fails)
            // k8v4 is the DEFAULT for the Inkling full-attention KV arena
            // (owner request 2026-12-19); GRIM_KV_ARENA=f32|f16 opts out.
            let use_k8v4 = layer.is_full
                && std::env::var("GRIM_KV_ARENA")
                    .map(|v| !matches!(v.to_ascii_lowercase().as_str(), "f16" | "f32"))
                    .unwrap_or(true);
            let kh: Vec<Vec<Vec<f32>>> = (0..seq)
                .map(|s| {
                    (0..nkv)
                        .map(|h| k[(s * nkv + h) * hd..(s * nkv + h + 1) * hd].to_vec())
                        .collect()
                })
                .collect();
            let vh: Vec<Vec<Vec<f32>>> = (0..seq)
                .map(|s| {
                    (0..nkv)
                        .map(|h| v[(s * nkv + h) * hd..(s * nkv + h + 1) * hd].to_vec())
                        .collect()
                })
                .collect();
            if use_k8v4 {
                for s in 0..seq {
                    slot.k8v4_cache.push(K8V4TokenKv::encode(&kh[s], &vh[s]));
                }
            } else {
                slot.k_cache.extend(kh);
                slot.v_cache.extend(vh);
            }
            slot.pos_cache.extend_from_slice(positions);
            if let Some(w) = window {
                let max_keep = w + seq;
                if slot.pos_cache.len() > max_keep {
                    let drop_n = slot.pos_cache.len() - max_keep;
                    if use_k8v4 {
                        slot.k8v4_cache.drain(0..drop_n);
                    } else {
                        slot.k_cache.drain(0..drop_n);
                        slot.v_cache.drain(0..drop_n);
                    }
                    slot.pos_cache.drain(0..drop_n);
                }
            }
            let kv_len = slot.pos_cache.len();
            let kv_base = kv_len - seq;
            let mut attn = vec![0.0f32; seq * nq * hd];
            for s in 0..seq {
                let rel_logits: Vec<Vec<f32>> = (0..nq)
                    .map(|h| {
                        let r = &rel_flat[(s * nq + h) * d_rel..(s * nq + h + 1) * d_rel];
                        (0..layer.rel_extent)
                            .map(|e| {
                                (0..d_rel)
                                    .map(|d| r[d] * layer.rel_proj[d * layer.rel_extent + e])
                                    .sum::<f32>()
                            })
                            .collect()
                    })
                    .collect();
                let sinks = &sinks_all[s * nq..(s + 1) * nq];
                let max_t = kv_base + s;
                for h in 0..nq {
                    let qh = &q_contig[(s * nq + h) * hd..(s * nq + h + 1) * hd];
                    let kv_h = h / groups;
                    let scale = (hd as f32).sqrt().recip();
                    let mut best = f32::NEG_INFINITY;
                    let mut logits = Vec::with_capacity(max_t + 1);
                    for t in 0..=max_t {
                        let dist = positions[s] as i64 - slot.pos_cache[t] as i64;
                        if dist < 0 || (window.is_some() && dist >= window.unwrap() as i64) {
                            logits.push(f32::NEG_INFINITY);
                            continue;
                        }
                        let mut z = if use_k8v4 {
                            scale * slot.k8v4_cache[t].dot_k(kv_h, hd, qh)
                        } else {
                            scale
                                * qh.iter()
                                    .zip(&slot.k_cache[t][kv_h])
                                    .map(|(a, b)| a * b)
                                    .sum::<f32>()
                        };
                        if (dist as usize) < layer.rel_extent {
                            z += rel_logits[h][dist as usize];
                        }
                        if z > best {
                            best = z;
                        }
                        logits.push(z);
                    }
                    let sink_logit = sinks[h];
                    if sink_logit > best {
                        best = sink_logit;
                    }
                    let mut denom = (sink_logit - best).exp();
                    let mut exps = Vec::with_capacity(max_t + 1);
                    for z in &logits {
                        let e = if *z == f32::NEG_INFINITY {
                            0.0
                        } else {
                            (*z - best).exp()
                        };
                        denom += e;
                        exps.push(e);
                    }
                    let inv = 1.0 / denom;
                    for (t, e) in exps.iter().enumerate() {
                        let w = e * inv;
                        if w == 0.0 {
                            continue;
                        }
                        let out_slice =
                            &mut attn[s * nq * hd + h * hd..s * nq * hd + (h + 1) * hd];
                        if use_k8v4 {
                            slot.k8v4_cache[t].accum_v(kv_h, hd, w, out_slice);
                        } else {
                            for (d, a) in out_slice.iter_mut().enumerate() {
                                *a += w * slot.v_cache[t][kv_h][d];
                            }
                        }
                    }
                }
            }
            attn
        };

        // gated output projection (device-resident on ROCm GPU)
        let gate_all = linear_on_device(&self.device, &layer.o_gate, q_in, seq, layer.hidden);
        let gated_all: Vec<f32> = attn
            .iter()
            .zip(&gate_all)
            .map(|(a, g)| a * sigmoid(*g))
            .collect();
        linear_on_device(&self.device, &layer.wo, &gated_all, seq, nq * hd)
    }

    /// One decoder layer forward; returns (new_hidden, updated_block_states).
    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        layer_idx: usize,
        hidden: &[f32],
        block_states: &[Vec<Vec<f32>>],
        seq: usize,
        positions: &[u32],
        messages: Option<&[Vec<f32>; 4]>,
        slot: &mut Inkling2LoopSlotState,
    ) -> Result<(Vec<f32>, Vec<Vec<Vec<f32>>>)> {
        let layer = &self.layers[layer_idx];
        let cfg = &self.cfg;
        let eps = cfg.rms_norm_eps;
        let block_residual = hidden.to_vec();

        // attention input: block-state pooling (all layers except layer 0)
        let qkv_in: Vec<Vec<f32>> = if layer_idx == 0 {
            // no attention input; the shared q/k/v norms below run ONCE (do not
            // pre-norm here)
            vec![hidden.to_vec(), hidden.to_vec(), hidden.to_vec()]
        } else {
            let nq = if layer.is_full { 3 } else { 1 };
            let pooled = self.block_attention(
                &self.attn_queries[layer_idx],
                nq,
                block_states,
                &block_residual,
            );
            if layer.is_full {
                pooled
            } else {
                vec![pooled[0].clone(), pooled[0].clone(), pooled[0].clone()]
            }
        };

        // normed q/k/v inputs (with message gates on loop layers after pass 1)
        let norm_q = rms_norm(&qkv_in[0], Some(&layer.q_norm), eps, layer.hidden);
        let norm_k = if layer.is_full {
            rms_norm(&qkv_in[1], Some(&layer.k_norm), eps, layer.hidden)
        } else {
            norm_q.clone()
        };
        let norm_v = if layer.is_full {
            // value norm has no gamma
            rms_norm(&qkv_in[2], None, eps, layer.hidden)
        } else {
            norm_q.clone()
        };
        let (q_in, k_in, v_in) = if let Some(msgs) = messages {
            (
                layer.gates.as_ref().unwrap()[0].apply(&norm_q, &msgs[0], eps, layer.hidden),
                layer.gates.as_ref().unwrap()[1].apply(&norm_k, &msgs[1], eps, layer.hidden),
                layer.gates.as_ref().unwrap()[2].apply(&norm_v, &msgs[2], eps, layer.hidden),
            )
        } else {
            (norm_q, norm_k, norm_v)
        };

        let mut h = self.attention(layer, layer_idx, &q_in, &k_in, &v_in, seq, positions, slot);
        h = static_sconv(
            &h,
            &layer.attn_sconv,
            layer.k,
            seq,
            layer.hidden,
            &mut slot.attn_sconv_state,
        );
        // block-boundary bookkeeping: the boundary appends the pre-layer hidden state
        // to EVERY position's own stack, and skips the residual add of the attention
        // output onto it
        let is_boundary = layer_idx % cfg.n_layers_per_attn_res_block == 0;
        let hdim = layer.hidden;
        let mut new_block_states: Vec<Vec<Vec<f32>>> = block_states.to_vec();
        let residual: Vec<f32>;
        let h_f32: Vec<f32>;
        if is_boundary {
            for s in 0..seq {
                new_block_states[s].push(block_residual[s * hdim..(s + 1) * hdim].to_vec());
            }
            residual = h.clone();
            h_f32 = h;
        } else {
            let mut acc = block_residual.clone();
            for i in 0..acc.len() {
                acc[i] += h[i];
            }
            residual = acc.clone();
            h_f32 = acc;
        }

        // mlp input pooling
        let mut mlp_in =
            self.block_attention(&self.mlp_queries[layer_idx], 1, &new_block_states, &h_f32)[0]
                .clone();
        if let Some(msgs) = messages {
            mlp_in = layer.gates.as_ref().unwrap()[3].apply(&mlp_in, &msgs[3], eps, layer.hidden);
        }
        let mlp_normed = rms_norm(&mlp_in, Some(&layer.mlp_norm), eps, layer.hidden);
        let mut mlp_out = if seq > 1 {
            self.moe_batch(layer_idx, &mlp_normed, seq)
        } else {
            self.moe(layer_idx, &mlp_normed)
        };
        mlp_out = static_sconv(
            &mlp_out,
            &layer.mlp_sconv,
            layer.k,
            seq,
            layer.hidden,
            &mut slot.mlp_sconv_state,
        );
        for i in 0..residual.len() {
            mlp_out[i] += residual[i];
        }
        Ok((mlp_out, new_block_states))
    }

    /// 100% GPU-resident attention for ROCm: takes `q_in_dev`, `k_in_dev`, `v_in_dev` on GPU 0
    /// and returns `[seq, hidden]` on GPU 0 with zero intermediate host copies on GPU 0 layers.
    #[allow(clippy::too_many_arguments)]
    fn attention_gpu(
        &self,
        rocm0: &grim_backend_rocm::RocmDevice,
        base_ord: usize,
        layer: &Inkling2LoopLayer,
        layer_idx: usize,
        q_in_dev: &Tensor,
        k_in_dev: &Tensor,
        v_in_dev: &Tensor,
        seq: usize,
        positions: &[u32],
        slot: &mut Inkling2LoopSlotState,
    ) -> grim_tensor::error::Result<std::sync::Arc<dyn grim_tensor::BackendStorage>> {
        self.attention_gpu_row(
            rocm0, base_ord, layer, layer_idx, q_in_dev, k_in_dev, v_in_dev, seq, positions, slot, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_gpu_row(
        &self,
        rocm0: &grim_backend_rocm::RocmDevice,
        base_ord: usize,
        layer: &Inkling2LoopLayer,
        layer_idx: usize,
        q_in_dev: &Tensor,
        k_in_dev: &Tensor,
        v_in_dev: &Tensor,
        seq: usize,
        positions: &[u32],
        slot: &mut Inkling2LoopSlotState,
        row_off: Option<usize>,
    ) -> grim_tensor::error::Result<std::sync::Arc<dyn grim_tensor::BackendStorage>> {
        use grim_tensor::CoreTensorOps;
        // Verify-window attention mode (`GRIM_INKLING2_ATTN_ROW_EXACT`):
        // - `full`: legacy recursion (runs all 7 dense projections at M=1 per row).
        // - `0`: fully batched (projections + split-K QKV).
        // - default / `proj_batched`: runs all 7 dense projections (`wk, wv, wq, wr,
        //   sink, o_gate, wo`) ONCE across `[seq, hidden]` (sharing Q3_K weights via
        //   `rows_r2_vec`/`rows_r4_vec` with identical per-row dot order), while keeping
        //   per-row split-K `qkv_attention_*_devlen` only during capture when `seq > 1`.
        let attn_row_exact_full = matches!(
            std::env::var("GRIM_INKLING2_ATTN_ROW_EXACT").as_deref(),
            Ok("full" | "FULL" | "1")
        );
        if (2..=8).contains(&seq) && attn_row_exact_full {
            use grim_tensor::backend::ElementwiseOps as _;
            use grim_tensor::{CoreTensorOps, MemoryOps};
            let qw = *q_in_dev.shape().dims().last().unwrap_or(&0);
            let kw = *k_in_dev.shape().dims().last().unwrap_or(&0);
            let vw = *v_in_dev.shape().dims().last().unwrap_or(&0);
            let out = rocm0.zeros(&Shape::new(vec![seq, layer.hidden]), grim_tensor::DType::F32)?;
            for r in 0..seq {
                let row_t = |s: &Tensor, w: usize| -> grim_tensor::error::Result<Tensor> {
                    let (row, _h) = rocm0.narrow_rows(
                        s.storage().as_ref(),
                        r,
                        1,
                        w,
                        &Shape::new(vec![1, w]),
                    )?;
                    Ok(Tensor::new(
                        std::sync::Arc::from(row),
                        Shape::new(vec![1, w]),
                        grim_tensor::DType::F32,
                        grim_tensor::QuantProvenance::default(),
                        Device::Rocm(base_ord),
                    ))
                };
                let q_t = row_t(q_in_dev, qw)?;
                let k_t = row_t(k_in_dev, kw)?;
                let v_t = row_t(v_in_dev, vw)?;
                let y = self.attention_gpu_row(
                    rocm0,
                    base_ord,
                    layer,
                    layer_idx,
                    &q_t,
                    &k_t,
                    &v_t,
                    1,
                    &positions[r..r + 1],
                    slot,
                    Some(r),
                )?;
                rocm0.copy_bytes_into(
                    out.as_ref(),
                    r * layer.hidden * 4,
                    y.as_ref(),
                    0,
                    layer.hidden * 4,
                )?;
            }
            return Ok(std::sync::Arc::from(out));
        }
        let (nq, nkv, hd) = (layer.nq, layer.nkv, layer.hd);
        let kv_dim = nkv * hd;
        let hist = layer.k.saturating_sub(1).max(1);
        if slot.k_sconv_dev.is_none() {
            slot.k_sconv_dev = Some(rocm0.zeros(&Shape::new(vec![hist, kv_dim]), grim_tensor::DType::F32)?);
            slot.k_sconv_len = 0;
        }
        if slot.v_sconv_dev.is_none() {
            slot.v_sconv_dev = Some(rocm0.zeros(&Shape::new(vec![hist, kv_dim]), grim_tensor::DType::F32)?);
            slot.v_sconv_len = 0;
        }
        let get_nf_rot_scratch = |need_rows: usize| -> grim_tensor::Result<(std::sync::Arc<dyn grim_tensor::BackendStorage>, std::sync::Arc<dyn grim_tensor::BackendStorage>)> {
            let mut guard = self.nf_rot_scratch.lock().unwrap();
            let need = need_rows.max(1);
            if let Some((cap, ref i8b, ref scb)) = *guard {
                if cap >= need {
                    return Ok((std::sync::Arc::clone(i8b), std::sync::Arc::clone(scb)));
                }
            }
            let cap = need.max(64);
            let i8_words = (cap * 3072) / 4;
            let sc_floats = cap * 48;
            let i8_buf: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
                rocm0.zeros(&Shape::new(vec![i8_words]), grim_tensor::DType::F32)?,
            );
            let sc_buf: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
                rocm0.zeros(&Shape::new(vec![sc_floats]), grim_tensor::DType::F32)?,
            );
            *guard = Some((cap, std::sync::Arc::clone(&i8_buf), std::sync::Arc::clone(&sc_buf)));
            Ok((i8_buf, sc_buf))
        };
        let nf_lin_fwd = |nf: &crate::neutrino2_loader::NeutrinoNfLinear,
                          x_in: &Tensor,
                          x_i8: &dyn grim_tensor::BackendStorage,
                          x_sc: &dyn grim_tensor::BackendStorage,
                          out_rows: usize|
         -> grim_tensor::Result<Tensor> {
            let tbl = self.nf_table_dev.as_deref().unwrap();
            let out_st = rocm0.zeros(&Shape::new(vec![seq, out_rows]), grim_tensor::DType::F32)?;
            crate::neutrino2_loader::dispatch_neutrino_nf_gemv_i8(
                rocm0,
                nf,
                tbl,
                x_i8,
                x_sc,
                out_st.as_ref(),
                seq as i32,
            )
            .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            if let (Some(a_lin), Some(b_lin)) = (&nf.corr_a_lin, &nf.corr_b_lin) {
                let mid = b_lin.forward(x_in)?;
                let corr = a_lin.forward(&mid)?;
                rocm0.inkling2_add_inplace(
                    out_st.as_ref(),
                    corr.storage().as_ref(),
                    seq * out_rows,
                )?;
            }
            Ok(Tensor::new(
                std::sync::Arc::from(out_st),
                Shape::new(vec![seq, out_rows]),
                grim_tensor::DType::F32,
                grim_tensor::QuantProvenance::default(),
                Device::Rocm(rocm0.ordinal()),
            ))
        };
        let k_lin = if let (Some(wk_nf), Some(_)) = (&layer.wk_nf, &self.nf_table_dev) {
            let (i8b, scb) = get_nf_rot_scratch(seq)?;
            crate::neutrino2_loader::dispatch_neutrino_nf_rot_t_i8(rocm0, wk_nf, k_in_dev.storage().as_ref(), i8b.as_ref(), scb.as_ref(), seq as i32)
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            nf_lin_fwd(wk_nf, k_in_dev, i8b.as_ref(), scb.as_ref(), kv_dim)?
        } else {
            layer.wk.forward(k_in_dev)?
        };
        let v_lin = if let (Some(wv_nf), Some(_)) = (&layer.wv_nf, &self.nf_table_dev) {
            let (i8b, scb) = get_nf_rot_scratch(seq)?;
            crate::neutrino2_loader::dispatch_neutrino_nf_rot_t_i8(rocm0, wv_nf, v_in_dev.storage().as_ref(), i8b.as_ref(), scb.as_ref(), seq as i32)
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            nf_lin_fwd(wv_nf, v_in_dev, i8b.as_ref(), scb.as_ref(), kv_dim)?
        } else {
            layer.wv.forward(v_in_dev)?
        };
        #[cfg_attr(not(test), allow(unused))]
        if let Some(dir) = sub_dump_dir(&rocm0) {
            let p = dump_pass();
            dump_seq(k_lin.storage().as_ref(), &dir, seq, &format!("p{p}_l{layer_idx}_klin"), positions);
            dump_seq(v_lin.storage().as_ref(), &dir, seq, &format!("p{p}_l{layer_idx}_vlin"), positions);
        }

        let ks_w = layer.k_conv_static_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("k_conv_static_dev".into()))?;
        let vs_w = layer.v_conv_static_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("v_conv_static_dev".into()))?;
        let k_st = slot.k_sconv_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("k_sconv_dev".into()))?;
        let v_st = slot.v_sconv_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("v_sconv_dev".into()))?;
        // A1 self-consistency probe (debug only): snapshot the ring and the
        // pre-call length, then after the conv re-run the exact same kernel on
        // the exact same arguments into a fresh buffer. Disagreement means the
        // in-situ call is not self-consistent (aliasing or a concurrent
        // writer); agreement means the dumped files are what is inconsistent.
        let sconv_probe = if sub_dump_dir(&rocm0).is_some() {
            use grim_tensor::{CoreTensorOps, MemoryOps};
            let snap = rocm0.zeros(&Shape::new(vec![hist, kv_dim]), grim_tensor::DType::F32)?;
            rocm0.copy_bytes_into(snap.as_ref(), 0, k_st, 0, hist * kv_dim * 4)?;
            Some((snap, slot.k_sconv_len))
        } else {
            None
        };
        // Also record during capture: replays must refresh the rollback buffers.
        let use_fused_snap = seq > 1 && sconv_batch_rb_enabled();
        let (k_snap_ptr, k_rec_ptr, v_snap_ptr, v_rec_ptr) = if use_fused_snap {
            let (ks, kr) = SconvRollbackBuf::ensure_alloc(&mut slot.k_sconv_rb, rocm0, slot.k_sconv_len, seq, kv_dim, hist).unwrap_or((0, 0));
            let (vs, vr) = SconvRollbackBuf::ensure_alloc(&mut slot.v_sconv_rb, rocm0, slot.v_sconv_len, seq, kv_dim, hist).unwrap_or((0, 0));
            (ks, kr, vs, vr)
        } else {
            if seq > 1 {
                let _ = SconvRollbackBuf::save_into(&mut slot.k_sconv_rb, rocm0, k_st, k_lin.storage().as_ref(), slot.k_sconv_len, seq, kv_dim, hist);
                let _ = SconvRollbackBuf::save_into(&mut slot.v_sconv_rb, rocm0, v_st, v_lin.storage().as_ref(), slot.v_sconv_len, seq, kv_dim, hist);
            }
            (0, 0, 0, 0)
        };
        // A1: pre-conv ring state, keyed by the call's first position (multi's
        // pre state at p equals chain's row call at p).
        if let Some(dir) = sub_dump_dir(&rocm0) {
            let p = dump_pass();
            let first = positions.first().copied().unwrap_or(0);
            dump_whole(k_st, &dir, &format!("p{p}_l{layer_idx}_ring_k_pre_pos{first}_len{}", slot.k_sconv_len));
            dump_whole(v_st, &dir, &format!("p{p}_l{layer_idx}_ring_v_pre_pos{first}_len{}", slot.v_sconv_len));
            dump_whole(ks_w, &dir, &format!("p{p}_l{layer_idx}_w_k"));
            dump_whole(vs_w, &dir, &format!("p{p}_l{layer_idx}_w_v"));
        }
        let capturing_early = rocm0.is_capturing()
            || self.graph_state.try_lock().map(|g| g.is_some()).unwrap_or(true);
        let scalars_idx_early = slot.capture_ord.unwrap_or(base_ord).min(1);
        let (_sconv_scalars_guard, sconv_sptr) = if capturing_early {
            let base_sptr = self.graph_scalars_ptrs[scalars_idx_early]
                .load(std::sync::atomic::Ordering::Acquire);
            if base_sptr != 0 {
                if let Some(r) = row_off {
                    let (buf, ptr) = rocm0.inkling2_offset_scalars(base_sptr, r)?;
                    (Some(buf), ptr)
                } else {
                    (None, base_sptr)
                }
            } else {
                (None, 0u64)
            }
        } else {
            (None, 0u64)
        };
        let (k_conv, v_conv, k_clipped) = if layer.is_full {
            let kp_w = layer.k_conv_proj_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("k_conv_proj_dev".into()))?;
            let vp_w = layer.v_conv_proj_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("v_conv_proj_dev".into()))?;
            let k_taps = rocm_linear_f32(rocm0, k_in_dev.storage().as_ref(), kp_w, seq, nkv * layer.k)?;
            let v_taps = rocm_linear_f32(rocm0, v_in_dev.storage().as_ref(), vp_w, seq, nkv * layer.k)?;
            let (kc, _) = rocm0.inkling2_sconv_dynamic_devseq_snap(k_lin.storage().as_ref(), k_taps.as_ref(), ks_w, k_st, seq, nkv, hd, layer.k, slot.k_sconv_len, sconv_sptr, k_snap_ptr, k_rec_ptr)?;
            let (vc, _) = rocm0.inkling2_sconv_dynamic_devseq_snap(v_lin.storage().as_ref(), v_taps.as_ref(), vs_w, v_st, seq, nkv, hd, layer.k, slot.v_sconv_len, sconv_sptr, v_snap_ptr, v_rec_ptr)?;
            (kc, vc, false)
        } else {
            let (kc, _) = rocm0.inkling2_sconv_static_l2_clip_devseq_snap(
                k_lin.storage().as_ref(), ks_w, k_st, seq, nkv, hd, layer.k, slot.k_sconv_len,
                self.cfg.qk_l2_clip_threshold, sconv_sptr, k_snap_ptr, k_rec_ptr,
            )?;
            let (vc, _) = rocm0.inkling2_sconv_static_devseq_snap(v_lin.storage().as_ref(), vs_w, v_st, seq, kv_dim, layer.k, slot.v_sconv_len, sconv_sptr, v_snap_ptr, v_rec_ptr)?;
            (kc, vc, true)
        };
        slot.k_sconv_len = (slot.k_sconv_len + seq).min(hist);
        slot.v_sconv_len = (slot.v_sconv_len + seq).min(hist);
        // A1: replay the exact in-situ conv on the snapshot and compare.
        if let Some((snap, prev_len)) = sconv_probe.as_ref() {
            if let Some(dir) = sub_dump_dir(&rocm0) {
                let (kc2, _) = rocm0.inkling2_sconv_static(
                    k_lin.storage().as_ref(), ks_w, snap.as_ref(), seq, kv_dim, layer.k, *prev_len,
                )?;
                if let (Ok(v1), Ok(v2)) = (k_conv.to_cpu_vec_f32(), kc2.to_cpu_vec_f32()) {
                    let bad = v1.iter().zip(&v2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    let md = v1.iter().zip(&v2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    let first = positions.first().copied().unwrap_or(0);
                    dump_scalar_line(
                        &dir,
                        &format!(
                            "p{} l{layer_idx} pos{first} sconv_selfcheck full={} bad={bad}/{} max={md:.3e}",
                            dump_pass(),
                            layer.is_full,
                            v1.len()
                        ),
                    );
                }
            }
        }
        #[cfg_attr(not(test), allow(unused))]
        if let Some(dir) = sub_dump_dir(&rocm0) {
            let p = dump_pass();
            let last = positions.last().copied().unwrap_or(0);
            dump_seq(k_conv.as_ref(), &dir, seq, &format!("p{p}_l{layer_idx}_ksconv"), positions);
            dump_seq(v_conv.as_ref(), &dir, seq, &format!("p{p}_l{layer_idx}_vsconv"), positions);
            dump_whole(k_st, &dir, &format!("p{p}_l{layer_idx}_ring_k_post_pos{last}"));
            dump_whole(v_st, &dir, &format!("p{p}_l{layer_idx}_ring_v_post_pos{last}"));
        }

        if !k_clipped {
            rocm0.inkling2_l2_clip_inplace(k_conv.as_ref(), None, None, self.cfg.qk_l2_clip_threshold, seq, nkv, hd)?;
        }
        let (v_normed, _) = rocm0.inkling2_rmsnorm(v_conv.as_ref(), None, seq * nkv, hd, self.cfg.rms_norm_eps)?;

        let window = layer.sliding_window;
        // Decode-graph capture mode: single device (segments are contiguous
        // layer runs), log-scale tau is exactly 1.0 for pos < log_scaling_n_floor
        // (the whole graph ctx), so ps_dev is dropped and attention reads
        // kv_len/cache_offset from the device scalars mirror.
        // Graph mode (attached state) uses the devlen path in warmups too,
        // so every kernel is JIT-resolved BEFORE the capture bracket.
        // The capture step holds the graph-state mutex for its whole duration;
        // try_lock avoids a self-deadlock (and a held lock means graph mode).
        let capturing = rocm0.is_capturing()
            || self.graph_state.try_lock().map(|g| g.is_some()).unwrap_or(true);
        // k8v4 (int8/4 KV) is opt-in: f16/f32 precision paths are the default
        // for inkling2 (near-tie pooling amplifies KV rounding)
        // k8v4 is the DEFAULT for the Inkling full-attention KV arena
        // (owner request 2026-12-19); f32/f16 remain available via
        // GRIM_KV_ARENA=f32|f16.
        let (use_k8v4, arena_f32) = inkling2_resolve_kv_arena_mode(layer.is_full)?;
        let arena_ord = if let Some(ord) = slot.capture_ord {
            ord
        } else if capturing {
            base_ord
        } else if layer.is_full {
            let has_gpu1 = grim_backend_rocm::vram_info_detailed(1).2 > 0;
            if has_gpu1 && layer_is_on_secondary(&self.cfg, layer_idx) {
                1
            } else {
                base_ord
            }
        } else {
            base_ord
        };
        if slot.gpu_kv.is_none() {
            let init_cap = if let Some(w) = window {
                (w + seq).max(2048)
            } else {
                std::env::var("GRIM_KV_CACHE_LEN")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(seq.max(4096))
                    .max(seq)
            };
            slot.gpu_kv = Inkling2GpuKvArena::new(arena_ord, use_k8v4, arena_f32, nkv, hd, init_cap);
        }
        let arena = slot.gpu_kv.as_mut().ok_or_else(|| grim_tensor::error::Error::Backend("gpu_kv alloc failed".into()))?;
        let scalars_idx = slot.capture_ord.unwrap_or(base_ord).min(1);
        let (_row_scalars_guard, active_sptr) = if capturing {
            let base_sptr = self.graph_scalars_ptrs[scalars_idx]
                .load(std::sync::atomic::Ordering::Acquire);
            if base_sptr == 0 {
                return Err(grim_tensor::error::Error::Backend("inkling2 capture: scalars not attached".into()));
            }
            if let Some(r) = row_off {
                let (buf, ptr) = rocm0.inkling2_offset_scalars(base_sptr, r)?;
                (Some(buf), ptr)
            } else {
                (None, base_sptr)
            }
        } else {
            (None, 0u64)
        };
        let appended = if capturing {
            // Graph path: append at the DEVICE-side cache_offset (the captured
            // copy's destination offset is a frozen kernel argument otherwise).
            arena.append_dev_devidx(k_conv.as_ref(), v_normed.as_ref(), base_ord, seq, active_sptr)
        } else {
            arena.append_dev(k_conv.as_ref(), v_normed.as_ref(), base_ord, seq, window)
        };
        if !appended {
            return Err(grim_tensor::error::Error::Backend("gpu_kv append failed".into()));
        }
        // A1 aligned KV-row probe: one file per window row, keyed by position,
        // holding that row's K and V. The old probe dumped the last seq+2 rows
        // in one file, which cannot align across arms (multi writes one file
        // for the whole window, chain one file per call).
        if arena.is_f32 {
            if let Some(dir) = sub_dump_dir(&rocm0) {
                use grim_tensor::{CoreTensorOps, MemoryOps};
                rocm0.synchronize();
                let row_elems = arena.nkv * arena.hd;
                let row_b = row_elems * 4;
                let shape = Shape::new(vec![row_elems]);
                let p = dump_pass();
                for r in 0..seq {
                    let idx = arena.len - seq + r;
                    let pos = positions.get(r).copied().unwrap_or(r as u32);
                    if let (Ok(tk), Ok(tv)) = (
                        rocm0.zeros(&shape, grim_tensor::DType::F32),
                        rocm0.zeros(&shape, grim_tensor::DType::F32),
                    ) {
                        let copied = rocm0
                            .copy_bytes_into(tk.as_ref(), 0, arena.k_buf.as_ref(), idx * row_b, row_b)
                            .and_then(|_| {
                                rocm0.copy_bytes_into(tv.as_ref(), 0, arena.v_buf.as_ref(), idx * row_b, row_b)
                            });
                        if copied.is_ok() {
                            let mut out: Vec<u8> = Vec::with_capacity(row_b * 2);
                            for t in [&tk, &tv] {
                                if let Ok(v) = t.to_cpu_vec_f32() {
                                    out.extend(v.iter().flat_map(|x| x.to_le_bytes()));
                                }
                            }
                            let _ = std::fs::write(
                                dir.join(format!("p{p}_l{layer_idx}_kvrow_pos{pos}.f32")),
                                out,
                            );
                        }
                    }
                }
            }
        }
        let q_rot_opt = if self.nf_table_dev.is_some() {
            if let Some(ref any_nf) = layer.wq_nf.as_ref().or(layer.wr_nf.as_ref()).or(layer.o_gate_nf.as_ref()) {
                let (i8b, scb) = get_nf_rot_scratch(seq)?;
                crate::neutrino2_loader::dispatch_neutrino_nf_rot_t_i8(rocm0, any_nf, q_in_dev.storage().as_ref(), i8b.as_ref(), scb.as_ref(), seq as i32)
                    .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                Some((i8b, scb))
            } else { None }
        } else { None };
        let use_shared_q81 = grim_backend_rocm::RocmDevice::iq4nl_rows_hv4_enabled()
            && q_rot_opt.is_none()
            && seq <= 63
            && layer.hidden % 32 == 0
            && matches!(
                layer.wq.weight.dtype().storage,
                grim_tensor::dtype::Storage::KQuant(grim_tensor::dtype::KQuantScheme::IQ4NL)
            )
            && matches!(
                layer.wr.weight.dtype().storage,
                grim_tensor::dtype::Storage::KQuant(grim_tensor::dtype::KQuantScheme::IQ4NL)
            )
            && matches!(
                layer.o_gate.weight.dtype().storage,
                grim_tensor::dtype::Storage::KQuant(grim_tensor::dtype::KQuantScheme::IQ4NL)
            );
        let q_in_q81: Option<Tensor> = if use_shared_q81 {
            let src_rocm = grim_backend_rocm::as_rocm(q_in_dev.storage().as_ref())
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            let q81_dt = grim_tensor::dtype::DType {
                arith: grim_tensor::dtype::ArithType::U8,
                storage: grim_tensor::dtype::Storage::Native,
            };
            let q81_bytes = (layer.hidden / 32) * 36 * seq;
            let q81_buf = grim_backend_rocm::RocmStorage::alloc_gpu(
                &Shape::new(vec![q81_bytes]),
                q81_dt.clone(),
                &rocm0.allocator_handle(),
                rocm0.ordinal(),
            )
            .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            rocm0
                .launch_quantize_q8_1(src_rocm, &q81_buf, seq, layer.hidden)
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            Some(Tensor::new(
                std::sync::Arc::new(q81_buf),
                Shape::new(vec![seq, layer.hidden]),
                q81_dt,
                grim_tensor::QuantProvenance::default(),
                q_in_dev.device().clone(),
            ))
        } else {
            None
        };
        let q_in_lin = q_in_q81.as_ref().unwrap_or(q_in_dev);
        let use_multi3 = use_shared_q81
            && q_in_q81.is_some()
            && seq >= 3
            && layer.hidden % 256 == 0
            && grim_backend_rocm::RocmDevice::iq4nl_multi_out_enabled()
            && layer.wq_nf.is_none()
            && layer.wr_nf.is_none()
            && layer.o_gate_nf.is_none();
        let (q_dev, wr_dev, gate_dev) = if use_multi3 {
            let f32_dt = grim_tensor::dtype::DType {
                arith: grim_tensor::dtype::ArithType::F32,
                storage: grim_tensor::dtype::Storage::Native,
            };
            let q_out = rocm0
                .alloc_f32_uninit(&Shape::new(vec![seq, nq * hd]))
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            let wr_out = rocm0
                .alloc_f32_uninit(&Shape::new(vec![seq, nq * layer.d_rel]))
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            let g_out = rocm0
                .alloc_f32_uninit(&Shape::new(vec![seq, nq * hd]))
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            let q81_rocm = grim_backend_rocm::as_rocm(q_in_q81.as_ref().unwrap().storage().as_ref())
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            let wq_rocm = grim_backend_rocm::as_rocm(layer.wq.weight.storage().as_ref())
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            let wr_rocm = grim_backend_rocm::as_rocm(layer.wr.weight.storage().as_ref())
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            let og_rocm = grim_backend_rocm::as_rocm(layer.o_gate.weight.storage().as_ref())
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            rocm0
                .launch_dot4_iq4nl_q81_gemv_rows_hv4_multi3(
                    q81_rocm,
                    wq_rocm, nq * hd, &q_out,
                    wr_rocm, nq * layer.d_rel, &wr_out,
                    og_rocm, nq * hd, &g_out,
                    seq,
                    layer.hidden,
                )
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            let dev = q_in_dev.device().clone();
            (
                Tensor::new(std::sync::Arc::new(q_out), Shape::new(vec![seq, nq * hd]), f32_dt.clone(), grim_tensor::QuantProvenance::default(), dev.clone()),
                Tensor::new(std::sync::Arc::new(wr_out), Shape::new(vec![seq, nq * layer.d_rel]), f32_dt.clone(), grim_tensor::QuantProvenance::default(), dev.clone()),
                Tensor::new(std::sync::Arc::new(g_out), Shape::new(vec![seq, nq * hd]), f32_dt, grim_tensor::QuantProvenance::default(), dev),
            )
        } else {
            let q_dev = if let (Some(wq_nf), Some((i8b, scb))) = (&layer.wq_nf, &q_rot_opt) {
                nf_lin_fwd(wq_nf, q_in_dev, i8b.as_ref(), scb.as_ref(), nq * hd)?
            } else {
                layer.wq.forward(q_in_lin)?
            };
            let wr_dev = if let (Some(wr_nf), Some((i8b, scb))) = (&layer.wr_nf, &q_rot_opt) {
                nf_lin_fwd(wr_nf, q_in_dev, i8b.as_ref(), scb.as_ref(), nq * layer.d_rel)?
            } else {
                layer.wr.forward(q_in_lin)?
            };
            let gate_dev = if let (Some(og_nf), Some((i8b, scb))) = (&layer.o_gate_nf, &q_rot_opt) {
                nf_lin_fwd(og_nf, q_in_dev, i8b.as_ref(), scb.as_ref(), nq * hd)?
            } else {
                layer.o_gate.forward(q_in_lin)?
            };
            (q_dev, wr_dev, gate_dev)
        };
        grim_backend_rocm::trace_capture_state("attn: before sink", rocm0.active_stream());
        let sinks_dev = layer.sink.forward(q_in_dev)?;
        let ps_dev = if layer.is_full {
            if capturing {
                if active_sptr == 0 {
                    return Err(grim_tensor::error::Error::Backend("inkling2 capture: scalars not attached for pos_scale".into()));
                }
                Some(rocm0.inkling2_pos_scale_from_scalars(
                    active_sptr,
                    seq,
                    self.cfg.log_scaling_alpha,
                    self.cfg.log_scaling_n_floor as f32,
                )?)
            } else {
                let ps: Vec<f32> = positions
                    .iter()
                    .map(|&p| {
                        1.0 + self.cfg.log_scaling_alpha
                            * (((p as f64 + 1.0) / self.cfg.log_scaling_n_floor as f64)
                                .max(1.0)
                                .ln() as f32)
                    })
                    .collect();
                Some(rocm0.from_cpu(&ps, &Shape::new(vec![seq]), grim_tensor::DType::F32)?)
            }
        } else {
            None
        };
        rocm0.inkling2_l2_clip_inplace(q_dev.storage().as_ref(), layer.q_scale_dev.as_deref(), ps_dev.as_deref(), self.cfg.qk_l2_clip_threshold, seq, nq, hd)?;
        rocm0.inkling2_l2_clip_inplace(wr_dev.storage().as_ref(), layer.rel_scale_dev.as_deref(), ps_dev.as_deref(), self.cfg.rel_l2_clip_threshold, seq, nq, layer.d_rel)?;
        let rel_proj_t_ref = layer.rel_proj_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("rel_proj_dev".into()))?;
        #[cfg_attr(not(test), allow(unused))]
        if let Some(dir) = sub_dump_dir(&rocm0) {
            let p = dump_pass();
            for (nm, t) in [("qclip", &q_dev), ("relclip", &wr_dev), ("sinks", &sinks_dev), ("gate", &gate_dev)] {
                match t.to_vec_f32() {
                    Ok(v) => dump_host_rows(&v, &dir, 0, seq, v.len() / seq.max(1), &format!("p{p}_l{layer_idx}_{nm}"), positions),
                    Err(e) => eprintln!("[subdump-fail] l{layer_idx} {nm}: {e}"),
                }
            }
            for (nm, st) in [("kclip", k_conv.as_ref()), ("vnorm", v_normed.as_ref())] {
                dump_seq(st, &dir, seq, &format!("p{p}_l{layer_idx}_{nm}"), positions);
            }
            // Static per-layer weight: same in every arm, dumped once per layer.
            if layer_idx == 0 {
                dump_whole(rel_proj_t_ref, &dir, "relproj_weight");
            }
        }

        let kv_len = arena.len;
        let cache_offset = (kv_len - seq) as u32;
        let out_shape = Shape::new(vec![seq, nq, hd]);
        // Debug-only: record L0 attention inputs into spare dbg_bank slots (12=k_conv, 13=v_normed, 14=q_dev).
        if layer_idx == 0 && dump_pass() == 0 {
            DBG_BANKS.with(|d| {
                if let Some(bank) = d.borrow().as_ref().and_then(|v| v.get(base_ord)).and_then(|b| b.as_ref()) {
                    use grim_tensor::MemoryOps;
                    let rb = self.cfg.hidden_size * 4;
                    let base = self.total_slots() * rb;
                    let kb = (nkv * hd * 4).min(rb);
                    let qb = (nq * hd * 4).min(rb);
                    let _ = rocm0.copy_bytes_into(bank.as_ref(), base + 12 * rb, k_conv.as_ref(), 0, kb);
                    let _ = rocm0.copy_bytes_into(bank.as_ref(), base + 13 * rb, v_normed.as_ref(), 0, kb);
                    let _ = rocm0.copy_bytes_into(bank.as_ref(), base + 14 * rb, q_dev.storage().as_ref(), 0, qb);
                }
            });
        }
        #[cfg_attr(not(test), allow(unused))]
        if std::env::var("GRIM_INKLING2_SUB_DUMP").is_ok() && !rocm0.is_capturing() {
            eprintln!("[kprobe] l{layer_idx} full={} seq={seq} nq={nq} nkv={nkv} hd={hd} window={window:?} extent={} k8v4={} kvlen={kv_len}", layer.is_full, layer.rel_extent, arena.is_k8v4);
        }

        let attn_st: Box<dyn grim_tensor::BackendStorage> = if arena.ordinal == base_ord {
            let out_st = if capturing {
                // Devlen variant: kv_len/cache_offset come from the graph
                // scalars mirror (written per replay), so the captured graph
                // needs no per-step node-param patching. Used for warmup too —
                // the warmup walk must exercise exactly the ops the capture
                // bracket records (kernel modules are loaded on first use and
                // a module load inside the bracket invalidates the capture).
                let scalars_ptr = active_sptr;
                if scalars_ptr == 0 {
                    return Err(grim_tensor::error::Error::Backend("inkling2 capture: scalars not attached".into()));
                }
                #[cfg_attr(not(test), allow(unused))]
                if layer_idx == 0 && std::env::var_os("GRIM_INKLING2_DEVLEN_DEBUG").is_some() {
                    let view = unsafe {
                        grim_backend_rocm::RocmStorageView::from_raw_unowned(
                            scalars_ptr, 8, Shape::new(vec![2]),
                            grim_tensor::DType::F32,
                            grim_tensor::QuantProvenance::default(), scalars_idx,
                        )
                    };
                    let bits = grim_tensor::BackendStorage::to_cpu_vec_f32(&view).unwrap_or_default();
                    eprintln!(
                        "[devlen-dbg] l0 arena.len={} cap={} kv_seen={} co_seen={} seq={seq} window={window:?} kbytes={}",
                        arena.len, arena.cap,
                        bits.first().map(|x| x.to_bits() as i32).unwrap_or(-1),
                        bits.get(1).map(|x| x.to_bits() as i32).unwrap_or(-1),
                        grim_tensor::BackendStorage::shape(arena.k_buf.as_ref()).dims().first().copied().unwrap_or(0),
                    );
                }
                let mut out_buf = alloc_f32_fast(rocm0, &Shape::new(vec![seq, nq * hd]))?;
                // Dispatch on the arena representation so capture runs the SAME
                // kernel family as eager. Previously this always called the f32
                // devlen kernel, which would reinterpret packed K8V4 bytes as
                // f32 - silently wrong once capture placement allows K8V4.
                if arena.is_kv4 {
                    let attn_scale = (hd as f32).sqrt().recip();
                    grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_attn_kv4_devlen_on_stream(
                        &rocm0,
                        q_dev.storage().device_ptr().unwrap_or(0),
                        arena.k_buf.device_ptr().unwrap_or(0),
                        arena.v_buf.device_ptr().unwrap_or(0),
                        scalars_ptr,
                        out_buf.device_ptr().unwrap_or(0),
                        seq as i32,
                        nq as i32,
                        nkv as i32,
                        hd as i32,
                        attn_scale,
                        wr_dev.storage().device_ptr().unwrap_or(0),
                        rel_proj_t_ref.device_ptr().unwrap_or(0),
                        sinks_dev.storage().device_ptr().unwrap_or(0),
                        window.unwrap_or(0) as i32,
                        layer.d_rel as i32,
                        layer.rel_extent as i32,
                        rocm0.active_stream().cast(),
                    )?;
                } else if arena.is_k8v4 {
                    rocm0.qkv_attention_inkling2_k8v4_devlen(
                        q_dev.storage().as_ref(), arena.k_buf.as_ref(), arena.v_buf.as_ref(),
                        Some(wr_dev.storage().as_ref()), Some(rel_proj_t_ref), Some(sinks_dev.storage().as_ref()),
                        scalars_ptr, out_buf.as_mut(),
                        nkv, arena.cap.max(kv_len), layer.d_rel, layer.rel_extent, &out_shape,
                    )?;
                } else if arena.is_f32 {
                    rocm0.qkv_attention_inkling2_f32_devlen(
                        q_dev.storage().as_ref(), arena.k_buf.as_ref(), arena.v_buf.as_ref(),
                        Some(wr_dev.storage().as_ref()), Some(rel_proj_t_ref), Some(sinks_dev.storage().as_ref()),
                        scalars_ptr, out_buf.as_mut(),
                        nkv, arena.cap.max(kv_len), window, layer.d_rel, layer.rel_extent, &out_shape,
                    )?;
                } else {
                    return Err(grim_tensor::error::Error::Backend(
                        "inkling2 capture: no device-length attention kernel for the f16 arena \
                         (use GRIM_KV_ARENA=f32, k8v4, or kv4)"
                            .into(),
                    ));
                }
                out_buf
            } else {
                if arena.is_kv4 {
                    let out_buf = alloc_f32_fast(rocm0, &Shape::new(vec![seq, nq * hd]))?;
                    let len_dev = rocm0.from_cpu(
                        &[f32::from_bits(kv_len as u32)],
                        &Shape::new(vec![1]),
                        grim_tensor::DType::F32,
                    )?;
                    let attn_scale = (hd as f32).sqrt().recip();
                    grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_attn_kv4_devlen_on_stream(
                        &rocm0,
                        q_dev.storage().device_ptr().unwrap_or(0),
                        arena.k_buf.device_ptr().unwrap_or(0),
                        arena.v_buf.device_ptr().unwrap_or(0),
                        len_dev.device_ptr().unwrap_or(0),
                        out_buf.device_ptr().unwrap_or(0),
                        seq as i32,
                        nq as i32,
                        nkv as i32,
                        hd as i32,
                        attn_scale,
                        wr_dev.storage().device_ptr().unwrap_or(0),
                        rel_proj_t_ref.device_ptr().unwrap_or(0),
                        sinks_dev.storage().device_ptr().unwrap_or(0),
                        window.unwrap_or(0) as i32,
                        layer.d_rel as i32,
                        layer.rel_extent as i32,
                        rocm0.active_stream().cast(),
                    )?;
                    out_buf
                } else {
                let (out_st, _) = if arena.is_k8v4 {
                rocm0.qkv_attention_inkling2_k8v4(
                    q_dev.storage().as_ref(), arena.k_buf.as_ref(), arena.v_buf.as_ref(),
                    Some(wr_dev.storage().as_ref()), Some(rel_proj_t_ref), Some(sinks_dev.storage().as_ref()),
                    nkv, kv_len, cache_offset, layer.d_rel, layer.rel_extent, &out_shape,
                )?
            } else if arena.is_f32 {
                rocm0.qkv_attention_inkling2_f32(
                    q_dev.storage().as_ref(), arena.k_buf.as_ref(), arena.v_buf.as_ref(),
                    Some(wr_dev.storage().as_ref()), Some(rel_proj_t_ref), Some(sinks_dev.storage().as_ref()),
                    nkv, kv_len, cache_offset, window, layer.d_rel, layer.rel_extent, &out_shape,
                )?
            } else {
                rocm0.qkv_attention_inkling2_f16(
                    q_dev.storage().as_ref(), arena.k_buf.as_ref(), arena.v_buf.as_ref(),
                    Some(wr_dev.storage().as_ref()), Some(rel_proj_t_ref), Some(sinks_dev.storage().as_ref()),
                    nkv, kv_len, cache_offset, window, layer.d_rel, layer.rel_extent, &out_shape,
                )?
            };
                out_st
                }
            };
            out_st
        } else {
            rocm0.synchronize();
            let rocm1 = grim_backend_rocm::RocmDevice::shared(arena.ordinal);
            let q1 = p2p_copy_f32_storage(base_ord, &rocm1, arena.ordinal, q_dev.storage().as_ref(), &Shape::new(vec![seq, nq, hd]))?;
            let rq1 = p2p_copy_f32_storage(base_ord, &rocm1, arena.ordinal, wr_dev.storage().as_ref(), &Shape::new(vec![seq, nq, layer.d_rel]))?;
            let rp1_fallback;
            let rp1_ref: &dyn grim_tensor::BackendStorage = if let Some(ref cached) = layer.rel_proj_dev_gpu1 {
                cached.as_ref()
            } else {
                rp1_fallback = p2p_copy_f32_storage(base_ord, &rocm1, arena.ordinal, rel_proj_t_ref, &Shape::new(vec![layer.rel_extent, layer.d_rel]))?;
                rp1_fallback.as_ref()
            };
            let s1 = p2p_copy_f32_storage(base_ord, &rocm1, arena.ordinal, sinks_dev.storage().as_ref(), &Shape::new(vec![seq, nq]))?;
            let (out1, _) = if arena.is_k8v4 {
                rocm1.qkv_attention_inkling2_k8v4(
                    q1.as_ref(), arena.k_buf.as_ref(), arena.v_buf.as_ref(),
                    Some(rq1.as_ref()), Some(rp1_ref), Some(s1.as_ref()),
                    nkv, kv_len, cache_offset, layer.d_rel, layer.rel_extent, &out_shape,
                )?
            } else if arena.is_f32 {
                rocm1.qkv_attention_inkling2_f32(
                    q1.as_ref(), arena.k_buf.as_ref(), arena.v_buf.as_ref(),
                    Some(rq1.as_ref()), Some(rp1_ref), Some(s1.as_ref()),
                    nkv, kv_len, cache_offset, window, layer.d_rel, layer.rel_extent, &out_shape,
                )?
            } else {
                rocm1.qkv_attention_inkling2_f16(
                    q1.as_ref(), arena.k_buf.as_ref(), arena.v_buf.as_ref(),
                    Some(rq1.as_ref()), Some(rp1_ref), Some(s1.as_ref()),
                    nkv, kv_len, cache_offset, window, layer.d_rel, layer.rel_extent, &out_shape,
                )?
            };
                        if !rocm1.is_capturing() {
            rocm1.synchronize();
                        }
            p2p_copy_f32_storage(arena.ordinal, rocm0, base_ord, out1.as_ref(), &Shape::new(vec![seq, nq * hd]))?
        };

        #[cfg_attr(not(test), allow(unused))]
        if let Some(dir) = sub_dump_dir(&rocm0) {
            rocm0.synchronize();
            dump_seq(attn_st.as_ref(), &dir, seq, &format!("p{}_l{layer_idx}_attn_pre_gate", dump_pass()), positions);
        }
        #[cfg_attr(not(test), allow(unused))]
        if layer.is_full {
            if let Some(dir) = sub_dump_dir(&rocm0) {
                dump_seq(attn_st.as_ref(), &dir, seq, &format!("p{}_l{layer_idx}_attnvals", dump_pass()), positions);
            }
        }
        rocm0.inkling2_gated_sigmoid_mul_inplace(attn_st.as_ref(), gate_dev.storage().as_ref(), seq * nq * hd)?;
        let attn_tensor = Tensor::new(
            std::sync::Arc::from(attn_st),
            Shape::new(vec![seq, nq * hd]),
            grim_tensor::DType::F32,
            grim_tensor::QuantProvenance::default(),
            Device::Rocm(base_ord),
        );
        let wo_dev = if let (Some(wo_nf), Some(_)) = (&layer.wo_nf, &self.nf_table_dev) {
            let (i8b, scb) = get_nf_rot_scratch(seq)?;
            crate::neutrino2_loader::dispatch_neutrino_nf_rot_t_i8(
                rocm0,
                wo_nf,
                attn_tensor.storage().as_ref(),
                i8b.as_ref(),
                scb.as_ref(),
                seq as i32,
            )
            .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            nf_lin_fwd(wo_nf, &attn_tensor, i8b.as_ref(), scb.as_ref(), layer.hidden)?
        } else {
            layer.wo.forward(&attn_tensor)?
        };
        if sconv_batch_rb_enabled() {
            Ok(wo_dev.storage().clone())
        } else {
            let out_bytes = seq * layer.hidden * 4;
            let dst = alloc_f32_fast(rocm0, &Shape::new(vec![seq, layer.hidden]))?;
            {
                use grim_tensor::MemoryOps;
                rocm0.copy_bytes_into(dst.as_ref(), 0, wo_dev.storage().as_ref(), 0, out_bytes)?;
            }
            Ok(std::sync::Arc::from(dst))
        }
    }

    /// 100% GPU-resident MoE for ROCm: router matmul on GPU 0, GPU gather/scatter on GPU 0 & GPU 1.
    fn moe_gpu(
        &self,
        rocm0: &grim_backend_rocm::RocmDevice,
        layer_idx: usize,
        x_dev: &dyn grim_tensor::BackendStorage,
        seq: usize,
        pre_q81: Option<&dyn grim_tensor::BackendStorage>,
    ) -> grim_tensor::error::Result<Box<dyn grim_tensor::BackendStorage>> {
        use grim_tensor::CoreTensorOps;
        let hidden = self.cfg.hidden_size;
        let inter = self.cfg.moe_intermediate_size;
        let n_exp = self.cfg.n_routed_experts;
        let k_top = self.cfg.num_experts_per_tok;
        // Bake-off arm (GRIM_MOE_BATCH_ROW_EXACT=1): serve every row through
        // the seq=1 path so an M-row window is bitwise equal to M single-row
        // steps by construction. The grouped default shares weight reads across
        // rows and is not bitwise.
        let row_exact = matches!(
            std::env::var("GRIM_MOE_BATCH_ROW_EXACT").as_deref(),
            Ok("1" | "true" | "on")
        );
        if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
            let bank = self.expert_gpu_banks.get(layer_idx);
            eprintln!(
                "[moe-path] layer={layer_idx} seq={seq} banked={} nvfp4={} iq4nl={} row_exact={row_exact}",
                bank.is_some(),
                bank.map(|b| b.nvfp4_gpu0.is_some() || b.nvfp4_gpu1.is_some()).unwrap_or(false),
                bank.map(|b| b.iq4nl_gpu0.is_some() || b.iq4nl_gpu1.is_some()).unwrap_or(false),
            );
        }
        if row_exact && seq > 1 {
            use grim_tensor::{CoreTensorOps, MemoryOps};
            let row_bytes = hidden * std::mem::size_of::<f32>();
            let out = rocm0.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
            for s in 0..seq {
                let row_in = rocm0.zeros(&Shape::new(vec![1, hidden]), grim_tensor::DType::F32)?;
                rocm0.copy_bytes_into(row_in.as_ref(), 0, x_dev, s * row_bytes, row_bytes)?;
                let row_out = self.moe_gpu(rocm0, layer_idx, row_in.as_ref(), 1, None)?;
                rocm0.copy_bytes_into(out.as_ref(), s * row_bytes, row_out.as_ref(), 0, row_bytes)?;
            }
            return Ok(out);
        }
        // The HF checkpoint's w13_weight rows are gate/up INTERLEAVED (gate0,up0,gate1,up1,
        // ...): verified against the HF reference dequant (old/inkling2-ref/hf_l0_e0_w13.npy,
        // hf row r == packed row 2r). Default interleaved; GRIM_INKLING2_W13_INTERLEAVED=0
        // opts out for non-interleaved containers (e.g. converted GGUFs).
        let interleaved_w13 = self.w13_interleaved();

        // Router logits [seq, E] -> GPU sigmoid top-k router (zero CPU sort)
        let rw_t = self.layers[layer_idx].router_w_t_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("router_w_t_dev".into()))?;
        // The m=seq router GEMM sums in a different order than m=1 and ulp-changes
        // row 0's router logits, hence its top-k weights and the MoE output. For
        // verify windows (2..=8) use grim_fp32_gemv_4wave_4rows_mtp: 4 activation
        // rows per CTA share one router weight load while preserving the exact
        // per-row fmaf/warp/smem reduction order of the m=1 kernel (bitwise
        // identical to M standalone calls, 1 launch per layer instead of M).
        // GRIM_INKLING2_ROUTER_PER_ROW=1 restores the legacy per-row loop for A/B.
        let r_logits_dev = if (2..=8).contains(&seq)
            && std::env::var("GRIM_INKLING2_ROUTER_PER_ROW").as_deref() != Ok("1")
        {
            let x_r = x_dev
                .as_any()
                .downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| grim_tensor::error::Error::Backend("router x_dev".into()))?;
            let w_r = rw_t
                .as_any()
                .downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| grim_tensor::error::Error::Backend("router_w_t_dev".into()))?;
            let out = grim_backend_rocm::RocmStorage::alloc_gpu(
                &Shape::new(vec![seq, n_exp]),
                grim_tensor::DType::F32,
                &rocm0.allocator_handle(),
                rocm0.ordinal(),
            )?;
            rocm0.launch_fp32_gemv_4wave_4rows_mtp(x_r, w_r, &out, seq, n_exp, hidden)?;
            Box::new(out)
        } else if (2..=8).contains(&seq) {
            use grim_tensor::backend::ElementwiseOps as _;
            use grim_tensor::{CoreTensorOps, MemoryOps};
            let out = rocm0.zeros(&Shape::new(vec![seq, n_exp]), grim_tensor::DType::F32)?;
            for s in 0..seq {
                let (row, _h) = rocm0.narrow_rows(
                    x_dev,
                    s,
                    1,
                    hidden,
                    &Shape::new(vec![1, hidden]),
                )?;
                let r = rocm_linear_f32(rocm0, row.as_ref(), rw_t, 1, n_exp)?;
                rocm0.copy_bytes_into(out.as_ref(), s * n_exp * 4, r.as_ref(), 0, n_exp * 4)?;
            }
            out
        } else {
            rocm_linear_f32(rocm0, x_dev, rw_t, seq, n_exp)?
        };

        // TML's original model uses mlp.gate.bias as the router score-correction
        // bias. Default ON for selection; GRIM_INKLING2_ROUTER_BIAS=0 opts out.
        let has_bias = self.router_bias.get(layer_idx).map(|b| !b.is_empty()).unwrap_or(false);
        let use_bias = has_bias
            && std::env::var("GRIM_INKLING2_ROUTER_BIAS").as_deref() != Ok("0");
        let bias_dev = if use_bias {
            let dev1 = self.capture_placement && rocm0.ordinal() == 1;
            if dev1 {
                self.router_bias_dev1.get(layer_idx).and_then(|b| b.as_deref())
            } else {
                self.router_bias_dev.get(layer_idx).and_then(|b| b.as_deref())
            }
        } else {
            None
        };
        let (ids_dev, wts_dev, _) = rocm0.inkling2_sigmoid_topk_router(
            r_logits_dev.as_ref(),
            bias_dev,
            seq,
            n_exp,
            k_top,
            self.cfg.route_scale,
        )?;
        // C3 routing record: device-side histogram of the router top-k (one
        // atomic per routed slot). No D2H here - legal under capture; the host
        // reads it back once, at the end (`read_route_hist`).
        if let Some((_, hist)) = self
            .route_hist_dev
            .iter()
            .find(|(ord, _)| *ord == rocm0.ordinal())
        {
            rocm0.inkling2_route_hist(ids_dev.as_ref(), hist.as_ref(), seq * k_top, layer_idx * n_exp)?;
        }
        // Coverage guard (C1): the grouped kernels early-return on a negative
        // expert_map slot, so an expert living in neither bank (host tier)
        // would be silently dropped from the sum. The routed ids live on the
        // device, so the host cannot check "every ROUTED expert" without a
        // sync; requiring the union of both maps to cover EVERY expert is the
        // conservative form and needs no readback. Layers that fail it take
        // the scalar/host path below (which still holds their weights).
        let (nvfp4_cover, iq4nl_cover) = match self.expert_gpu_banks.get(layer_idx) {
            Some(b) => {
                let nv = b.nvfp4_gpu0.as_ref().map(|x| x.covered).unwrap_or(0)
                    + b.nvfp4_gpu1.as_ref().map(|(_, x)| x.covered).unwrap_or(0);
                let iq = b.iq4nl_gpu0.as_ref().map(|x| x.covered).unwrap_or(0)
                    + b.iq4nl_gpu1.as_ref().map(|(_, x)| x.covered).unwrap_or(0);
                (
                    (b.nvfp4_gpu0.is_some() || b.nvfp4_gpu1.is_some()).then_some(nv),
                    (b.iq4nl_gpu0.is_some() || b.iq4nl_gpu1.is_some()).then_some(iq),
                )
            }
            None => (None, None),
        };
        let grouped_incomplete =
            nvfp4_cover.is_some_and(|c| c < n_exp) || iq4nl_cover.is_some_and(|c| c < n_exp);
        if grouped_incomplete {
            INKLING2_GROUPED_COVERAGE_FALLBACKS
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        // Neutrino-2 native GhostRaven trellis (`tb_data`) MoE fast path:
        // 100% on-device (GPU `R^T` rotation + `tb_moe` + `swiglu` + reduce),
        // zero host sync, HIP decode-graph capturable.
        if let (Some(ntb), Some(cb)) = (&self.layers[layer_idx].neutrino_tb, &self.trellis_codebook_dev) {
            use grim_tensor::CoreTensorOps;
            let total_k = seq * k_top;
            let out0_dev = alloc_f32_fast(rocm0, &Shape::new(vec![seq, hidden]))?;
            let use_f32_tb = matches!(
                std::env::var("GRIM_NEUTRINO_TB_F32").ok().as_deref(),
                Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON")
            );
            let out_rows_arc: std::sync::Arc<dyn grim_tensor::BackendStorage> = if use_f32_tb {
                let a_rot_dev = rocm0.zeros(&Shape::new(vec![total_k, hidden]), grim_tensor::DType::F32)?;
                let gu_dev = rocm0.zeros(&Shape::new(vec![total_k, 2 * inter]), grim_tensor::DType::F32)?;
                let h_rot_dev = rocm0.zeros(&Shape::new(vec![total_k, inter]), grim_tensor::DType::F32)?;
                let out_rows = rocm0.zeros(&Shape::new(vec![total_k, hidden]), grim_tensor::DType::F32)?;
                crate::neutrino2_loader::dispatch_neutrino_rot_t(
                    &rocm0,
                    ntb,
                    x_dev,
                    a_rot_dev.as_ref(),
                    seq as i32,
                    k_top as i32,
                    false,
                )
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                crate::neutrino2_loader::dispatch_neutrino_tb_moe(
                    &rocm0,
                    ntb,
                    cb.as_ref(),
                    a_rot_dev.as_ref(),
                    ids_dev.as_ref(),
                    gu_dev.as_ref(),
                    total_k as i32,
                    false,
                )
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                let (h_dev, _) = rocm0.inkling2_moe_swiglu_softcap(
                    gu_dev.as_ref(),
                    total_k,
                    inter,
                    1.0,
                    self.cfg.mlp_gate_softcap,
                    self.cfg.mlp_up_softcap,
                    false,
                )?;
                crate::neutrino2_loader::dispatch_neutrino_rot_t(
                    &rocm0,
                    ntb,
                    h_dev.as_ref(),
                    h_rot_dev.as_ref(),
                    total_k as i32,
                    1,
                    true,
                )
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                crate::neutrino2_loader::dispatch_neutrino_tb_moe(
                    &rocm0,
                    ntb,
                    cb.as_ref(),
                    h_rot_dev.as_ref(),
                    ids_dev.as_ref(),
                    out_rows.as_ref(),
                    total_k as i32,
                    true,
                )
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                std::sync::Arc::from(out_rows)
            } else {
                // Default fast path: expert-grouped int8 `grim_sdot4` trellis MoE with reusable scratch.
                let sc = {
                    let mut guard = self.tb_moe_scratch.lock().unwrap();
                    let need_realloc = match guard.as_ref() {
                        Some(s) => s.cap_seq < seq,
                        None => true,
                    };
                    if need_realloc {
                        let cap_seq = seq.max(8);
                        let cap_k = cap_seq * k_top;
                        let gu_tiles = hidden / 576;
                        let dn_tiles = inter / 576;
                        let mk = |elems: usize| -> grim_tensor::error::Result<std::sync::Arc<dyn grim_tensor::BackendStorage>> {
                            Ok(std::sync::Arc::from(rocm0.zeros(&Shape::new(vec![elems.max(1)]), grim_tensor::DType::F32)?))
                        };
                        *guard = Some(TbMoeScratch {
                            cap_seq,
                            group_expert: mk(cap_k)?,
                            group_count: mk(cap_k)?,
                            group_slots: mk(cap_k * 8)?,
                            group_n_active: mk(1)?,
                            gu_i8: mk((cap_seq * hidden).div_ceil(4))?,
                            gu_sc: mk(cap_seq * gu_tiles)?,
                            gu_dev: mk(cap_k * 2 * inter)?,
                            dn_i8: mk((cap_k * inter).div_ceil(4))?,
                            dn_sc: mk(cap_k * dn_tiles)?,
                            out_rows: mk(cap_k * hidden)?,
                        });
                    }
                    guard.as_ref().unwrap().clone()
                };
                crate::neutrino2_loader::dispatch_neutrino_tb_group_slots(
                    &rocm0,
                    ids_dev.as_ref(),
                    sc.group_expert.as_ref(),
                    sc.group_count.as_ref(),
                    sc.group_slots.as_ref(),
                    sc.group_n_active.as_ref(),
                    total_k as i32,
                    n_exp as i32,
                )
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                crate::neutrino2_loader::dispatch_neutrino_rot_t_tb_i8(
                    &rocm0,
                    ntb,
                    x_dev,
                    sc.gu_i8.as_ref(),
                    sc.gu_sc.as_ref(),
                    seq as i32,
                    false,
                )
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                crate::neutrino2_loader::dispatch_neutrino_tb_moe_i8(
                    &rocm0,
                    ntb,
                    cb.as_ref(),
                    sc.gu_i8.as_ref(),
                    sc.gu_sc.as_ref(),
                    sc.group_expert.as_ref(),
                    sc.group_count.as_ref(),
                    sc.group_slots.as_ref(),
                    sc.group_n_active.as_ref(),
                    sc.gu_dev.as_ref(),
                    k_top as i32,
                    total_k as i32,
                    false,
                )
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                if crate::neutrino2_loader::tb_moe_opt_enabled() {
                    crate::neutrino2_loader::dispatch_neutrino_swiglu_rot_t_tb_i8(
                        &rocm0,
                        ntb,
                        sc.gu_dev.as_ref(),
                        sc.dn_i8.as_ref(),
                        sc.dn_sc.as_ref(),
                        total_k as i32,
                        self.cfg.mlp_gate_softcap,
                        self.cfg.mlp_up_softcap,
                    )
                    .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                } else {
                    let (h_dev, _) = rocm0.inkling2_moe_swiglu_softcap(
                        sc.gu_dev.as_ref(),
                        total_k,
                        inter,
                        1.0,
                        self.cfg.mlp_gate_softcap,
                        self.cfg.mlp_up_softcap,
                        false,
                    )?;
                    crate::neutrino2_loader::dispatch_neutrino_rot_t_tb_i8(
                        &rocm0,
                        ntb,
                        h_dev.as_ref(),
                        sc.dn_i8.as_ref(),
                        sc.dn_sc.as_ref(),
                        total_k as i32,
                        true,
                    )
                    .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                }
                let use_dn_fused = !matches!(
                    std::env::var("GRIM_TB_MOE_DN_FUSED").ok().as_deref(),
                    Some("0" | "false" | "off" | "no")
                ) && !matches!(
                    std::env::var("GRIM_TB_MOE_SPLITTILE").ok().as_deref(),
                    Some("0" | "false" | "off" | "no")
                ) && !matches!(
                    std::env::var("GRIM_TB_MOE_WG256").ok().as_deref(),
                    Some("0" | "false" | "off" | "no")
                ) && total_k <= 64
                    && hidden <= 2304
                    && inter <= 4 * 576;
                if use_dn_fused {
                    crate::neutrino2_loader::dispatch_neutrino_tb_moe_i8_dn_fused(
                        &rocm0,
                        ntb,
                        cb.as_ref(),
                        sc.dn_i8.as_ref(),
                        sc.dn_sc.as_ref(),
                        sc.group_expert.as_ref(),
                        sc.group_count.as_ref(),
                        sc.group_slots.as_ref(),
                        sc.group_n_active.as_ref(),
                        wts_dev.as_ref(),
                        out0_dev.as_ref(),
                        seq as i32,
                        k_top as i32,
                        total_k as i32,
                    )
                    .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                    return Ok(out0_dev);
                }
                crate::neutrino2_loader::dispatch_neutrino_tb_moe_i8(
                    &rocm0,
                    ntb,
                    cb.as_ref(),
                    sc.dn_i8.as_ref(),
                    sc.dn_sc.as_ref(),
                    sc.group_expert.as_ref(),
                    sc.group_count.as_ref(),
                    sc.group_slots.as_ref(),
                    sc.group_n_active.as_ref(),
                    sc.out_rows.as_ref(),
                    k_top as i32,
                    total_k as i32,
                    true,
                )
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                std::sync::Arc::clone(&sc.out_rows)
            };
            if seq == 1 {
                rocm0.launch_moe_rows_reduce_w(
                    grim_backend_rocm::as_rocm(out_rows_arc.as_ref())
                        .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                    grim_backend_rocm::as_rocm(wts_dev.as_ref())
                        .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                    grim_backend_rocm::as_rocm(out0_dev.as_ref())
                        .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                    hidden,
                    k_top,
                )?;
            } else {
                rocm0.launch_moe_rows_reduce_w_batched(
                    grim_backend_rocm::as_rocm(out_rows_arc.as_ref())
                        .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                    grim_backend_rocm::as_rocm(wts_dev.as_ref())
                        .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                    grim_backend_rocm::as_rocm(out0_dev.as_ref())
                        .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                    hidden,
                    k_top,
                    seq,
                )?;
            }
            return Ok(out0_dev);
        }
        // Fast zero-host-sync grouped NVFP4 MoE GEMV path (safetensors layers 0-19:
        // 2 grouped GEMVs per token per GPU tier, no D2H router sync, no per-expert launches)
        if let Some(bank) = self.expert_gpu_banks.get(layer_idx) {
            if nvfp4_cover == Some(n_exp) {
                use grim_tensor::{CoreTensorOps, MemoryOps};
                let out0_dev = rocm0.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
                let peer_rows = peer_rows_combine_enabled();
                // Raw per-slot rows [k_top, hidden] (zeros for non-resident
                // slots): the unit the partition-independent combine sums.
                let run_grouped_nvfp4_rows = |rocm: &grim_backend_rocm::RocmDevice,
                                              cb: &ContiguousNvFp4Bank,
                                              x_tok: &dyn grim_tensor::BackendStorage,
                                              ids_tok: &dyn grim_tensor::BackendStorage,
                                              wts_tok: &dyn grim_tensor::BackendStorage,
                                              out_rows: &dyn grim_tensor::BackendStorage|
                 -> grim_tensor::error::Result<()> {
                    let gu_dev = rocm.zeros(&Shape::new(vec![k_top, 2 * inter]), grim_tensor::DType::F32)?;
                    rocm.inkling2_nvfp4_moe_grouped(
                        x_tok, cb.w13_bank.as_ref(), ids_tok, wts_tok,
                        cb.expert_map.as_ref(), cb.slot_scale13.as_ref(), gu_dev.as_ref(),
                        k_top, 2 * inter, hidden, false, false, 1.0,
                    )?;
                    let (h_dev, _) = rocm.inkling2_moe_swiglu_softcap(
                        gu_dev.as_ref(), k_top, inter, 1.0,
                        self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap, interleaved_w13,
                    )?;
                    rocm.inkling2_nvfp4_moe_grouped(
                        h_dev.as_ref(), cb.w2_bank.as_ref(), ids_tok, wts_tok,
                        cb.expert_map.as_ref(), cb.slot_scale2.as_ref(), out_rows,
                        k_top, hidden, inter, true, false, 1.0,
                    )?;
                    Ok(())
                };
                let run_grouped_nvfp4_one_tok = |rocm: &grim_backend_rocm::RocmDevice,
                                                 cb: &ContiguousNvFp4Bank,
                                                 x_tok: &dyn grim_tensor::BackendStorage,
                                                 ids_tok: &dyn grim_tensor::BackendStorage,
                                                 wts_tok: &dyn grim_tensor::BackendStorage,
                                                 out_tok: &dyn grim_tensor::BackendStorage|
                 -> grim_tensor::error::Result<()> {
                    // DETERMINISTIC w2 combine (same reason as the K-quant
                    // path below): non-scatter rows are unweighted, so the
                    // weighted fixed-order reduce replaces the atomicAdd.
                    let out_rows = rocm.zeros(&Shape::new(vec![k_top, hidden]), grim_tensor::DType::F32)?;
                    run_grouped_nvfp4_rows(rocm, cb, x_tok, ids_tok, wts_tok, out_rows.as_ref())?;
                    rocm.launch_moe_rows_reduce_w(
                        grim_backend_rocm::as_rocm(out_rows.as_ref())
                            .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                        grim_backend_rocm::as_rocm(wts_tok)
                            .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                        grim_backend_rocm::as_rocm(out_tok)
                            .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                        hidden,
                        k_top,
                    )?;
                    Ok(())
                };
                for s in 0..seq {
                    let (x_tok, ids_tok, wts_tok, out_tok): (
                        Box<dyn grim_tensor::BackendStorage>,
                        Box<dyn grim_tensor::BackendStorage>,
                        Box<dyn grim_tensor::BackendStorage>,
                        Box<dyn grim_tensor::BackendStorage>,
                    ) = if seq == 1 {
                        let o = rocm0.zeros(&Shape::new(vec![1, hidden]), grim_tensor::DType::F32)?;
                        let x_c = rocm0.zeros(&Shape::new(vec![1, hidden]), grim_tensor::DType::F32)?;
                        rocm0.copy_bytes_into(x_c.as_ref(), 0, x_dev, 0, hidden * 4)?;
                        let i_c = rocm0.zeros(&Shape::new(vec![k_top]), grim_tensor::DType::U32)?;
                        rocm0.copy_bytes_into(i_c.as_ref(), 0, ids_dev.as_ref(), 0, k_top * 4)?;
                        let w_c = rocm0.zeros(&Shape::new(vec![k_top]), grim_tensor::DType::F32)?;
                        rocm0.copy_bytes_into(w_c.as_ref(), 0, wts_dev.as_ref(), 0, k_top * 4)?;
                        (x_c, i_c, w_c, o)
                    } else {
                        let x_c = rocm0.zeros(&Shape::new(vec![1, hidden]), grim_tensor::DType::F32)?;
                        rocm0.copy_bytes_into(x_c.as_ref(), 0, x_dev, s * hidden * 4, hidden * 4)?;
                        let i_c = rocm0.zeros(&Shape::new(vec![k_top]), grim_tensor::DType::U32)?;
                        rocm0.copy_bytes_into(i_c.as_ref(), 0, ids_dev.as_ref(), s * k_top * 4, k_top * 4)?;
                        let w_c = rocm0.zeros(&Shape::new(vec![k_top]), grim_tensor::DType::F32)?;
                        rocm0.copy_bytes_into(w_c.as_ref(), 0, wts_dev.as_ref(), s * k_top * 4, k_top * 4)?;
                        let o = rocm0.zeros(&Shape::new(vec![1, hidden]), grim_tensor::DType::F32)?;
                        (x_c, i_c, w_c, o)
                    };
                    let banks: Vec<(usize, bool, &ContiguousNvFp4Bank)> = bank
                        .nvfp4_gpu0
                        .iter()
                        .map(|b| (b.ordinal, false, b))
                        .chain(bank.nvfp4_gpu1.iter().map(|(_, b)| (b.ordinal, true, b)))
                        .collect();
                    if peer_rows {
                        // C4: every bank returns its raw rows; the executing
                        // device sums them and reduces ONCE in fixed k order,
                        // so the result cannot depend on the partition.
                        let rows = rocm0.zeros(&Shape::new(vec![k_top, hidden]), grim_tensor::DType::F32)?;
                        run_grouped_banks_routed(
                            rocm0, &banks, hidden, k_top * hidden, k_top,
                            x_tok.as_ref(), ids_tok.as_ref(), wts_tok.as_ref(), rows.as_ref(),
                            |rocm, cb, x, ids, wts, out| run_grouped_nvfp4_rows(rocm, cb, x, ids, wts, out),
                        )?;
                        rocm0.launch_moe_rows_reduce_w(
                            grim_backend_rocm::as_rocm(rows.as_ref())
                                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                            grim_backend_rocm::as_rocm(wts_tok.as_ref())
                                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                            grim_backend_rocm::as_rocm(out_tok.as_ref())
                                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                            hidden,
                            k_top,
                        )?;
                    } else {
                        run_grouped_banks_routed(
                            rocm0, &banks, hidden, hidden, k_top,
                            x_tok.as_ref(), ids_tok.as_ref(), wts_tok.as_ref(), out_tok.as_ref(),
                            |rocm, cb, x, ids, wts, out| run_grouped_nvfp4_one_tok(rocm, cb, x, ids, wts, out),
                        )?;
                    }
                    rocm0.copy_bytes_into(out0_dev.as_ref(), s * hidden * 4, out_tok.as_ref(), 0, hidden * 4)?;
                }
                return Ok(out0_dev);
            }
        }
        // Fast zero-host-sync grouped IQ4_NL MoE GEMV path (decode + prefill, zero D2H router sync!)
        if let Some(bank) = self.expert_gpu_banks.get(layer_idx) {
            if iq4nl_cover == Some(n_exp) {
                use grim_tensor::{CoreTensorOps, MemoryOps};
                let out0_dev = rocm0.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
                let gu_reuse = rocm0.zeros(&Shape::new(vec![k_top, 2 * inter]), grim_tensor::DType::F32)?;
                let q81_row_bytes = (hidden / 32) * 36;
                let peer_rows = peer_rows_combine_enabled();
                // Raw per-slot rows [k_top, hidden] (zeros for non-resident
                // slots): the unit the partition-independent combine sums.
                let run_grouped_rows = |rocm: &grim_backend_rocm::RocmDevice,
                                        cb: &ContiguousIq4nlBank,
                                        x_tok: &dyn grim_tensor::BackendStorage,
                                        ids_tok: &dyn grim_tensor::BackendStorage,
                                        wts_tok: &dyn grim_tensor::BackendStorage,
                                        out_rows: &dyn grim_tensor::BackendStorage,
                                        gu_opt: Option<&dyn grim_tensor::BackendStorage>|
                 -> grim_tensor::error::Result<()> {
                    let grouped = |layout: BankLayout,
                                   a_q81: &dyn grim_tensor::BackendStorage,
                                   bank: &dyn grim_tensor::BackendStorage,
                                   out: &dyn grim_tensor::BackendStorage,
                                   n: usize,
                                   k: usize,
                                   ipe: bool,
                                   sa: bool|
                     -> grim_tensor::error::Result<()> {
                        rocm.inkling2_dot4_quant_q81_moe_grouped(
                            layout.kernel_name(),
                            a_q81, bank, ids_tok, wts_tok,
                            cb.expert_map.as_ref(), out, k_top, n, k, ipe, sa, 1.0,
                        )?;
                        Ok(())
                    };
                    // `x_tok` arrives pre-quantized as Q8_1 bytes (row-major,
                    // `(hidden/32)*36` bytes per row) from the fused RMSNorm pass
                    // or from the caller's one-shot quantize.
                    let x_q81 = x_tok;
                    let gu_owned;
                    let gu_ref: &dyn grim_tensor::BackendStorage = if let Some(g) = gu_opt {
                        g
                    } else {
                        gu_owned = rocm.zeros(&Shape::new(vec![k_top, 2 * inter]), grim_tensor::DType::F32)?;
                        gu_owned.as_ref()
                    };
                    grouped(cb.w13_layout, x_q81, cb.w13_bank.as_ref(), gu_ref, 2 * inter, hidden, false, false)?;
                    let h_q81 = rocm.inkling2_moe_swiglu_softcap_q8_1(
                        gu_ref, k_top, inter, 1.0,
                        self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap, interleaved_w13,
                    )?;
                    grouped(cb.w2_layout, h_q81.as_ref(), cb.w2_bank.as_ref(), out_rows, hidden, inter, true, false)?;
                    if layer_idx == 0 && std::env::var_os("GRIM_L0_MOE_PROBE").is_some() {
                        if let (Ok(gv), Ok(ov)) = (gu_ref.to_cpu_vec_f32(), out_rows.to_cpu_vec_f32()) {
                            let gn = gv.iter().map(|v| v * v).sum::<f32>().sqrt();
                            let on = ov.iter().map(|v| v * v).sum::<f32>().sqrt();
                            eprintln!(
                                "[l0-moe-probe] w13={:?} w2={:?} gu_norm={gn:.3} out_rows_norm={on:.3} gu_len={} out_len={} interleaved={interleaved_w13}",
                                cb.w13_layout, cb.w2_layout, gv.len(), ov.len()
                            );
                        }
                    }
                    Ok(())
                };
                let run_grouped_one_tok = |rocm: &grim_backend_rocm::RocmDevice,
                                           cb: &ContiguousIq4nlBank,
                                           x_tok: &dyn grim_tensor::BackendStorage,
                                           ids_tok: &dyn grim_tensor::BackendStorage,
                                           wts_tok: &dyn grim_tensor::BackendStorage,
                                           out_tok: &dyn grim_tensor::BackendStorage,
                                           gu_opt: Option<&dyn grim_tensor::BackendStorage>|
                 -> grim_tensor::error::Result<()> {
                    // DETERMINISTIC w2 combine. The scatter_add arm atomically
                    // accumulates the k_top experts into out_tok, so the float
                    // sum order is the CTA completion order (measured: three
                    // identical greedy CLI runs emitted three different
                    // texts). The non-scatter arm writes each expert slot's
                    // row unweighted into its own row; the weighted
                    // fixed-order reduce then sums slot 0..k_top in order.
                    let out_rows = rocm.zeros(&Shape::new(vec![k_top, hidden]), grim_tensor::DType::F32)?;
                    run_grouped_rows(rocm, cb, x_tok, ids_tok, wts_tok, out_rows.as_ref(), gu_opt)?;
                    rocm.launch_moe_rows_reduce_w(
                        grim_backend_rocm::as_rocm(out_rows.as_ref())
                            .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                        grim_backend_rocm::as_rocm(wts_tok)
                            .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                        grim_backend_rocm::as_rocm(out_tok)
                            .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                        hidden,
                        k_top,
                    )?;
                    Ok(())
                };
                let banks: Vec<(usize, bool, &ContiguousIq4nlBank)> = bank
                    .iq4nl_gpu0
                    .iter()
                    .map(|b| (b.ordinal, false, b))
                    .chain(bank.iq4nl_gpu1.iter().map(|(_, b)| (b.ordinal, true, b)))
                    .collect();
                // Batched multi-token MoE path: launches `w13(seq * k_top)`,
                // `swiglu(seq * k_top)`, `w2(seq * k_top)` ONCE across the entire
                // verify window instead of looping `for s in 0..seq`. The Q8_1
                // activation comes from the fused RMSNorm+quantize pass (or one
                // quantize call here when no prequantized buffer is supplied).
                if seq > 1 {
                    let x_q81_owned;
                    let x_q81_all: &dyn grim_tensor::BackendStorage = if let Some(q) = pre_q81 {
                        q
                    } else {
                        x_q81_owned = rocm0.inkling2_quantize_q8_1(x_dev, seq, hidden)?;
                        x_q81_owned.as_ref()
                    };
                    let total_k = seq * k_top;
                    let gu_all = rocm0.zeros(&Shape::new(vec![total_k, 2 * inter]), grim_tensor::DType::F32)?;
                    let rows_all = rocm0.zeros(&Shape::new(vec![total_k, hidden]), grim_tensor::DType::F32)?;
                    if expert_ptrs_enabled() {
                        let layout_pair = bank
                            .iq4nl_gpu0
                            .as_ref()
                            .or_else(|| bank.iq4nl_gpu1.as_ref().map(|(_, b)| b))
                            .map(|b| (b.w13_layout, b.w2_layout));
                        let fmt_pair = layout_pair.and_then(|(l13, l2)| {
                            let f = |l: BankLayout| match l {
                                BankLayout::Iq4Nl => Some(7i32),
                                BankLayout::Q3K => Some(3i32),
                                _ => None,
                            };
                            Some((f(l13)?, f(l2)?))
                        });
                        if let (Some((w13_fmt, w2_fmt)), Some(pt)) = (fmt_pair, bank.expert_ptrs.as_ref()) {
                            if let (
                                Some(w13_ptrs),
                                Some(w2_ptrs),
                                Some(x_q81_r),
                                Some(ids_r),
                                Some(gu_r),
                                Some(rows_r),
                            ) = (
                                pt.w13_ptrs_rocm(),
                                pt.w2_ptrs_rocm(),
                                inkling2_rocm_storage(x_q81_all),
                                inkling2_rocm_storage(ids_dev.as_ref()),
                                inkling2_rocm_storage(gu_all.as_ref()),
                                inkling2_rocm_storage(rows_all.as_ref()),
                            ) {
                                rocm0
                                    .launch_ghost_raven_moe_grouped_ptrs(
                                        w13_fmt,
                                        x_q81_r,
                                        w13_ptrs,
                                        ids_r,
                                        grim_backend_rocm::as_rocm(wts_dev.as_ref())
                                            .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                                        gu_r,
                                        total_k,
                                        2 * inter,
                                        hidden,
                                        k_top as i32,
                                        false,
                                        1.0,
                                    )
                                    .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                                let h_q81 = rocm0.inkling2_moe_swiglu_softcap_q8_1(
                                    gu_all.as_ref(),
                                    total_k,
                                    inter,
                                    1.0,
                                    self.cfg.mlp_gate_softcap,
                                    self.cfg.mlp_up_softcap,
                                    interleaved_w13,
                                )?;
                                if let Some(act_q81_r) = inkling2_rocm_storage(h_q81.as_ref()) {
                                    rocm0
                                        .launch_ghost_raven_moe_grouped_ptrs(
                                            w2_fmt,
                                            act_q81_r,
                                            w2_ptrs,
                                            ids_r,
                                            grim_backend_rocm::as_rocm(wts_dev.as_ref())
                                                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                                            rows_r,
                                            total_k,
                                            hidden,
                                            inter,
                                            1,
                                            false,
                                            1.0,
                                        )
                                        .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                                    rocm0.launch_moe_rows_reduce_w_batched(
                                        rows_r,
                                        grim_backend_rocm::as_rocm(wts_dev.as_ref())
                                            .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                                        grim_backend_rocm::as_rocm(out0_dev.as_ref())
                                            .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                                        hidden,
                                        k_top,
                                        seq,
                                    )?;
                                    return Ok(out0_dev);
                                }
                            }
                        }
                    }
                    let run_grouped_rows_batched = |rocm: &grim_backend_rocm::RocmDevice,
                                                    cb: &ContiguousIq4nlBank,
                                                    x_all: &dyn grim_tensor::BackendStorage,
                                                    ids_all: &dyn grim_tensor::BackendStorage,
                                                    wts_all: &dyn grim_tensor::BackendStorage,
                                                    out_rows: &dyn grim_tensor::BackendStorage,
                                                    gu_opt: Option<&dyn grim_tensor::BackendStorage>|
                     -> grim_tensor::error::Result<()> {
                        let x_q81 = x_all;
                        let gu_owned;
                        let gu_ref: &dyn grim_tensor::BackendStorage = if let Some(g) = gu_opt {
                            g
                        } else {
                            gu_owned = rocm.zeros(&Shape::new(vec![total_k, 2 * inter]), grim_tensor::DType::F32)?;
                            gu_owned.as_ref()
                        };
                        rocm.inkling2_dot4_quant_q81_moe_grouped_mode(
                            cb.w13_layout.kernel_name(),
                            x_q81, cb.w13_bank.as_ref(), ids_all, wts_all,
                            cb.expert_map.as_ref(), gu_ref, total_k, 2 * inter, hidden,
                            k_top as i32, false, 1.0,
                        )?;
                        let h_q81 = rocm.inkling2_moe_swiglu_softcap_q8_1(
                            gu_ref, total_k, inter, 1.0,
                            self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap, interleaved_w13,
                        )?;
                        rocm.inkling2_dot4_quant_q81_moe_grouped_mode(
                            cb.w2_layout.kernel_name(),
                            h_q81.as_ref(), cb.w2_bank.as_ref(), ids_all, wts_all,
                            cb.expert_map.as_ref(), out_rows, total_k, hidden, inter,
                            1, false, 1.0,
                        )?;
                        Ok(())
                    };
                    run_grouped_banks_routed(
                        rocm0, &banks, (seq * q81_row_bytes) / 4, total_k * hidden, total_k,
                        x_q81_all, ids_dev.as_ref(), wts_dev.as_ref(), rows_all.as_ref(),
                        |rocm, cb, x, ids, wts, out| {
                            let gu = if rocm.ordinal() == rocm0.ordinal() { Some(gu_all.as_ref()) } else { None };
                            run_grouped_rows_batched(rocm, cb, x, ids, wts, out, gu)
                        },
                    )?;
                    let use_batched_reduce = std::env::var("GRIM_MOE_ROWS_REDUCE_BATCHED")
                        .as_deref()
                        != Ok("0");
                    if use_batched_reduce {
                        rocm0.launch_moe_rows_reduce_w_batched(
                            grim_backend_rocm::as_rocm(rows_all.as_ref())
                                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                            grim_backend_rocm::as_rocm(wts_dev.as_ref())
                                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                            grim_backend_rocm::as_rocm(out0_dev.as_ref())
                                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                            hidden,
                            k_top,
                            seq,
                        )?;
                    } else {
                        let out_tok = rocm0.zeros(&Shape::new(vec![1, hidden]), grim_tensor::DType::F32)?;
                        let rows_tok = rocm0.zeros(&Shape::new(vec![k_top, hidden]), grim_tensor::DType::F32)?;
                        let wts_tok = rocm0.zeros(&Shape::new(vec![k_top]), grim_tensor::DType::F32)?;
                        for s in 0..seq {
                            rocm0.copy_bytes_into(rows_tok.as_ref(), 0, rows_all.as_ref(), s * k_top * hidden * 4, k_top * hidden * 4)?;
                            rocm0.copy_bytes_into(wts_tok.as_ref(), 0, wts_dev.as_ref(), s * k_top * 4, k_top * 4)?;
                            rocm0.launch_moe_rows_reduce_w(
                                grim_backend_rocm::as_rocm(rows_tok.as_ref())
                                    .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                                grim_backend_rocm::as_rocm(wts_tok.as_ref())
                                    .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                                grim_backend_rocm::as_rocm(out_tok.as_ref())
                                    .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                                hidden,
                                k_top,
                            )?;
                            rocm0.copy_bytes_into(out0_dev.as_ref(), s * hidden * 4, out_tok.as_ref(), 0, hidden * 4)?;
                        }
                    }
                    return Ok(out0_dev);
                }
                // Hoist per-token scratch buffers outside `for s in 0..seq` to eliminate
                // `4 * seq` device allocations per layer on every verify step.
                let out_tok = rocm0.zeros(&Shape::new(vec![1, hidden]), grim_tensor::DType::F32)?;
                let x_tok = rocm0.zeros(&Shape::new(vec![1, hidden]), grim_tensor::DType::F32)?;
                let ids_tok = rocm0.zeros(&Shape::new(vec![k_top]), grim_tensor::DType::U32)?;
                let wts_tok = rocm0.zeros(&Shape::new(vec![k_top]), grim_tensor::DType::F32)?;
                let x_q81_tok = rocm0.zeros(&Shape::new(vec![q81_row_bytes]), grim_tensor::DType::U8)?;
                let rows_scratch = if peer_rows {
                    Some(rocm0.zeros(&Shape::new(vec![k_top, hidden]), grim_tensor::DType::F32)?)
                } else {
                    None
                };
                for s in 0..seq {
                    rocm0.copy_bytes_into(x_tok.as_ref(), 0, x_dev, s * hidden * 4, hidden * 4)?;
                    if let Some(q) = pre_q81 {
                        rocm0.copy_bytes_into(x_q81_tok.as_ref(), 0, q, s * q81_row_bytes, q81_row_bytes)?;
                    } else {
                        let q_tok = rocm0.inkling2_quantize_q8_1(x_tok.as_ref(), 1, hidden)?;
                        rocm0.copy_bytes_into(x_q81_tok.as_ref(), 0, q_tok.as_ref(), 0, q81_row_bytes)?;
                    }
                    rocm0.copy_bytes_into(ids_tok.as_ref(), 0, ids_dev.as_ref(), s * k_top * 4, k_top * 4)?;
                    rocm0.copy_bytes_into(wts_tok.as_ref(), 0, wts_dev.as_ref(), s * k_top * 4, k_top * 4)?;
                    if let Some(rows) = rows_scratch.as_ref() {
                        // Zero `rows` per token (`if (slot < 0) return;` in grouped MoE skips
                        // peer-owned expert slots instead of overwriting them).
                        let rows_rocm = grim_backend_rocm::as_rocm(rows.as_ref())
                            .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                        rocm0.launch_memset_u8(rows_rocm, 0, k_top * hidden * 4)?;
                        // C4: every bank returns its raw rows; the executing
                        // device sums them and reduces ONCE in fixed k order,
                        // so the result cannot depend on the partition.
                        run_grouped_banks_routed(
                            rocm0, &banks, q81_row_bytes / 4, k_top * hidden, k_top,
                            x_q81_tok.as_ref(), ids_tok.as_ref(), wts_tok.as_ref(), rows.as_ref(),
                            |rocm, cb, x, ids, wts, out| {
                                let gu = if rocm.ordinal() == rocm0.ordinal() { Some(gu_reuse.as_ref()) } else { None };
                                run_grouped_rows(rocm, cb, x, ids, wts, out, gu)
                            },
                        )?;
                        rocm0.launch_moe_rows_reduce_w(
                            grim_backend_rocm::as_rocm(rows.as_ref())
                                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                            grim_backend_rocm::as_rocm(wts_tok.as_ref())
                                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                            grim_backend_rocm::as_rocm(out_tok.as_ref())
                                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?,
                            hidden,
                            k_top,
                        )?;
                    } else {
                        run_grouped_banks_routed(
                            rocm0, &banks, q81_row_bytes / 4, hidden, k_top,
                            x_q81_tok.as_ref(), ids_tok.as_ref(), wts_tok.as_ref(), out_tok.as_ref(),
                            |rocm, cb, x, ids, wts, out| {
                                let gu = if rocm.ordinal() == rocm0.ordinal() { Some(gu_reuse.as_ref()) } else { None };
                                run_grouped_one_tok(rocm, cb, x, ids, wts, out, gu)
                            },
                        )?;
                    }
                    rocm0.copy_bytes_into(out0_dev.as_ref(), s * hidden * 4, out_tok.as_ref(), 0, hidden * 4)?;
                }
                return Ok(out0_dev);
            }
        }
        // A grouped bank that does not cover every expert is treated exactly
        // like an unbanked layer: the host path (`moe`) still has the weights
        // and is the only path that can compute a host-resident expert.
        let any_unbanked = grouped_incomplete
            || self
                .expert_gpu_banks
                .get(layer_idx)
                .map(|b| b.experts.iter().any(|e| e.is_none()))
                .unwrap_or(true);
        if any_unbanked {
            let x_all = x_dev.to_cpu_vec_f32()?;
            let mut out = vec![0.0f32; seq * hidden];
            for s in 0..seq {
                let mo = self.moe(layer_idx, &x_all[s * hidden..(s + 1) * hidden]);
                out[s * hidden..(s + 1) * hidden].copy_from_slice(&mo);
            }
            let st = grim_backend_cpu::cpu_tensor(out, Shape::new(vec![seq, hidden]));
            let dev = grim_nn::modules::move_to_device(&st, &self.device)
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            let dst = rocm0.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
            let bytes = seq * hidden * 4;
            use grim_tensor::{CoreTensorOps, MemoryOps};
            rocm0.copy_bytes_into(dst.as_ref(), 0, dev.storage().as_ref(), 0, bytes)
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            return Ok(dst);
        }

        // Fail closed under capture: this fallback decodes router ids on the
        // HOST (blocking D2H + stream sync), which silently invalidates a HIP
        // capture bracket. Capture requires the grouped on-device path.
        if rocm0.is_capturing() {
            return Err(grim_tensor::error::Error::Backend(
                "moe_gpu: per-expert D2H router dispatch is not capture-safe; grouped banks required".into(),
            ));
        }
        rocm0.synchronize();
        let ids_h = ids_dev.to_cpu_vec_f32()?;
        let wts_h = wts_dev.to_cpu_vec_f32()?;
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
        for s in 0..seq {
            for j in 0..k_top {
                let e = ids_h[s * k_top + j].to_bits() as usize;
                let w = wts_h[s * k_top + j];
                if e < n_exp {
                    by_expert[e].push((s, w));
                }
            }
        }

        let mut gpu0_jobs: Vec<(usize, Vec<(usize, f32)>, &Linear, &Linear)> = Vec::new();
        let mut gpu1_jobs: Vec<(usize, Vec<(usize, f32)>, &Linear, &Linear)> = Vec::new();
        let mut gpu1_dev_opt: Option<Device> = None;

        for (e, toks) in by_expert.into_iter().enumerate() {
            if toks.is_empty() {
                continue;
            }
            if let Some(Some((edev, lin13, lin2))) = self
                .expert_gpu_banks
                .get(layer_idx)
                .and_then(|b| b.experts.get(e))
            {
                if *edev == self.device {
                    gpu0_jobs.push((e, toks, lin13, lin2));
                } else {
                    if gpu1_dev_opt.is_none() {
                        gpu1_dev_opt = Some(edev.clone());
                    }
                    gpu1_jobs.push((e, toks, lin13, lin2));
                }
            }
        }

        let out0_dev = rocm0.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
        let base_ord = rocm0.ordinal();

        // P2P-copy x_dev from GPU 0 -> GPU 1 ONLY if GPU 1 has active experts (zero host bounce)
        let x1_dev_opt = if let Some(Device::Rocm(ord1)) = gpu1_dev_opt {
            note_p2p_sync();
            rocm0.synchronize();
            let rocm1 = grim_backend_rocm::RocmDevice::shared(ord1 as usize);
            Some(p2p_copy_f32_storage(base_ord, &rocm1, ord1 as usize, x_dev, &Shape::new(vec![seq, hidden]))?)
        } else {
            None
        };

        let run_bank_on_dev = |rocm: &grim_backend_rocm::RocmDevice,
                               edev: &Device,
                               x_in_dev: &dyn grim_tensor::BackendStorage,
                               out_acc: &dyn grim_tensor::BackendStorage,
                               jobs: &[(usize, Vec<(usize, f32)>, &Linear, &Linear)]|
         -> grim_tensor::error::Result<()> {
            if jobs.is_empty() {
                return Ok(());
            }
            let total_m: usize = jobs.iter().map(|(_, t, _, _)| t.len()).sum();
            let mut tok_ids_flat = Vec::with_capacity(total_m);
            let mut weights_flat = Vec::with_capacity(total_m);
            let mut offsets = Vec::with_capacity(jobs.len());
            for (_, toks, _, _) in jobs {
                offsets.push(tok_ids_flat.len());
                for &(s, w) in toks {
                    tok_ids_flat.push(s as f32);
                    weights_flat.push(w);
                }
            }
            let tok_ids_dev = rocm.from_cpu(&tok_ids_flat, &Shape::new(vec![total_m]), grim_tensor::DType::F32)?;
            let weights_dev = rocm.from_cpu(&weights_flat, &Shape::new(vec![total_m]), grim_tensor::DType::F32)?;
            for ((e, toks, lin13, lin2), &off) in jobs.iter().zip(&offsets) {
                let m = toks.len();
                let s13 = self.expert_w13_second[layer_idx][*e];
                let s2 = self.expert_w2_second[layer_idx][*e];
                let (x_st, _) = rocm.inkling2_moe_gather(x_in_dev, tok_ids_dev.as_ref(), off, m, hidden)?;
                let x_t = Tensor::new(
                    std::sync::Arc::from(x_st),
                    Shape::new(vec![m, hidden]),
                    grim_tensor::DType::F32,
                    grim_tensor::QuantProvenance::default(),
                    edev.clone(),
                );
                let gu_dev = lin13.forward(&x_t)?;
                let (h_st, _) = rocm.inkling2_moe_swiglu_softcap(
                    gu_dev.storage().as_ref(), m, inter, s13,
                    self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap, interleaved_w13,
                )?;
                let h_t = Tensor::new(
                    std::sync::Arc::from(h_st),
                    Shape::new(vec![m, inter]),
                    grim_tensor::DType::F32,
                    grim_tensor::QuantProvenance::default(),
                    edev.clone(),
                );
                let y_dev = lin2.forward(&h_t)?;
                rocm.inkling2_moe_scatter_add_inplace(
                    y_dev.storage().as_ref(), tok_ids_dev.as_ref(), weights_dev.as_ref(),
                    out_acc, off, m, hidden, s2,
                )?;
            }
            Ok(())
        };

        let out1_on_gpu0: Option<Box<dyn grim_tensor::BackendStorage>> = std::thread::scope(|s| {
            let h1 = if let (Some(d1), Some(x1_dev)) = (&gpu1_dev_opt, &x1_dev_opt) {
                let Device::Rocm(ord1) = *d1 else { return None };
                let jobs1 = &gpu1_jobs;
                Some(s.spawn(move || -> Option<Box<dyn grim_tensor::BackendStorage>> {
                    let rocm1 = grim_backend_rocm::RocmDevice::shared(ord1 as usize);
                    let o1_dev = rocm1.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32).ok()?;
                    if let Err(e) = run_bank_on_dev(&rocm1, d1, x1_dev.as_ref(), o1_dev.as_ref(), jobs1) {
                        eprintln!("[moe-gpu1-err] l{layer_idx}: {e}");
                        return None;
                    }
                    note_p2p_sync();
                    rocm1.synchronize();
                    p2p_copy_f32_storage(ord1 as usize, rocm0, base_ord, o1_dev.as_ref(), &Shape::new(vec![seq, hidden])).ok()
                }))
            } else {
                None
            };
            if let Err(e) = run_bank_on_dev(rocm0, &self.device, x_dev, out0_dev.as_ref(), &gpu0_jobs) {
                eprintln!("[moe-gpu0-err] l{layer_idx}: {e}");
            }
            h1.and_then(|h| h.join().ok().flatten())
        });

        if let Some(v1_dev) = out1_on_gpu0 {
            rocm0.inkling2_add_inplace(out0_dev.as_ref(), v1_dev.as_ref(), seq * hidden)?;
        }
        Ok(out0_dev)
    }

    /// 100% GPU-resident single layer forward on ROCm GPU 0.
    #[allow(clippy::too_many_arguments)]
    fn run_layer_gpu(
        &self,
        rocm0: &grim_backend_rocm::RocmDevice,
        base_ord: usize,
        layer_idx: usize,
        hidden_dev: &dyn grim_tensor::BackendStorage,
        block_states_dev: &dyn grim_tensor::BackendStorage,
        n_blocks: usize,
        seq: usize,
        positions: &[u32],
        messages_dev: Option<&[Box<dyn grim_tensor::BackendStorage>; 4]>,
        slot: &mut Inkling2LoopSlotState,
    ) -> grim_tensor::error::Result<(Box<dyn grim_tensor::BackendStorage>, usize)> {
        use grim_tensor::{CoreTensorOps, MemoryOps};
        let layer = &self.layers[layer_idx];
        let cfg = &self.cfg;
        let eps = cfg.rms_norm_eps;
        let hdim = layer.hidden;
        let row_bytes = seq * hdim * 4;
        // Capture-only segment placement: this slot's ops run on its assigned
        // device (Qwen35-style). Eager keeps the model's base ordinal.
        let base_ord = slot.capture_ord.unwrap_or(base_ord);
        let rocm0 = if let Some(ord) = slot.capture_ord {
            grim_backend_rocm::RocmDevice::shared(ord)
        } else {
            grim_backend_rocm::RocmDevice::shared(rocm0.ordinal())
        };
        // Sub-stage debug taps (GRIM_INKLING2_GRAPH_DBG): capture-scoped bank
        // for this device, if any.
        let dbg_bank: Option<std::sync::Arc<grim_backend_rocm::RocmStorage>> = DBG_BANKS.with(|d| {
            d.borrow()
                .as_ref()
                .and_then(|b| b.get(rocm0.ordinal()).and_then(|x| x.as_ref()).cloned())
        });
        let dbg_layer: usize = std::env::var("GRIM_INKLING2_DBG_LAYER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let dbg_pass: Option<usize> = std::env::var("GRIM_DBG_PASS")
            .ok()
            .and_then(|v| v.parse().ok());
        // Pass-boundary probe: n_blocks and the block-state content at every
        // application, so a graph window's passes can be compared with eager.
        // Folds ROW 0 of every live block 0..nb-1: block 0's row is fixed after
        // its first append, and stale rows beyond nb are not read at all.
        if std::env::var_os("GRIM_PASS_PROBE").is_some() && !rocm0.is_capturing() {
            let blk = (|| {
                use grim_tensor::{CoreTensorOps, MemoryOps};
                let row = rocm0.zeros(&Shape::new(vec![hdim]), grim_tensor::DType::F32).ok()?;
                let mut acc: u64 = 0xcbf29ce484222325;
                for bi in 0..n_blocks {
                    rocm0
                        .copy_bytes_into(
                            row.as_ref(),
                            0,
                            block_states_dev,
                            bi * seq * hdim * 4,
                            hdim * 4,
                        )
                        .ok()?;
                    let h = crate::qwen35::probe_state_hash(row.as_ref())?;
                    acc = (acc ^ h).wrapping_mul(0x100000001b3);
                }
                Some(format!("{acc:016x}"))
            })()
            .unwrap_or_else(|| "none".into());
            eprintln!("[pass-probe] layer={layer_idx} seq={seq} nb={n_blocks} blkall={blk}");
        }
        // Logical ring probe: the graph uses these SAME slot tensors during
        // capture, so hashing them lets a graph window and an eager session be
        // compared at the same cursor without a layout mapping.
        if std::env::var_os("GRIM_STATE_PROBE").is_some() && layer_idx == dbg_layer {
            let hh = |o: &Option<Box<dyn grim_tensor::BackendStorage>>| {
                o.as_deref()
                    .and_then(crate::qwen35::probe_state_hash)
                    .map(|v| format!("{v:016x}"))
                    .unwrap_or_else(|| "none".into())
            };
            eprintln!(
                "[ring-probe] layer={layer_idx} seq={seq} k={} v={} attn={} mlp={} lens=({},{},{},{}) kv_k={} kv_v={} kv_len={}",
                hh(&slot.k_sconv_dev),
                hh(&slot.v_sconv_dev),
                hh(&slot.attn_sconv_dev),
                hh(&slot.mlp_sconv_dev),
                slot.k_sconv_len,
                slot.v_sconv_len,
                slot.attn_sconv_len,
                slot.mlp_sconv_len,
                slot.gpu_kv.as_ref().and_then(|a| crate::qwen35::probe_state_hash(a.k_buf.as_ref())).map(|v| format!("{v:016x}")).unwrap_or_else(|| "none".into()),
                slot.gpu_kv.as_ref().and_then(|a| crate::qwen35::probe_state_hash(a.v_buf.as_ref())).map(|v| format!("{v:016x}")).unwrap_or_else(|| "none".into()),
                slot.gpu_kv.as_ref().map(|a| a.len).unwrap_or(0),
            );
        }

        // 1. Attention input pooling on GPU 0
        let (q_raw_owned, k_raw, v_raw): (
            Option<Box<dyn grim_tensor::BackendStorage>>,
            Option<Box<dyn grim_tensor::BackendStorage>>,
            Option<Box<dyn grim_tensor::BackendStorage>>,
        ) = if layer_idx == 0 {
            if graph_zero_copy_v2_enabled() {
                (None, None, None)
            } else {
                let copy = alloc_f32_fast(&rocm0, &Shape::new(vec![seq, hdim]))?;
                rocm0.copy_bytes_into(copy.as_ref(), 0, hidden_dev, 0, row_bytes)?;
                (Some(copy), None, None)
            }
        } else {
            let nq = if layer.is_full { 3 } else { 1 };
            let on_dev1 = slot.capture_ord == Some(1) && self.capture_placement;
            let aq = if on_dev1 {
                self.attn_queries_dev1.get(layer_idx).and_then(|o| o.as_deref())
            } else {
                self.attn_queries_dev.get(layer_idx).and_then(|o| o.as_deref())
            }
            .ok_or_else(|| grim_tensor::error::Error::Backend("attn_queries_dev".into()))?;
            let (pooled, _) = rocm0.inkling2_block_attn(
                if n_blocks > 0 { Some(block_states_dev) } else { None },
                hidden_dev, aq, n_blocks, nq, seq, hdim, eps,
            )?;
            if layer.is_full {
                if graph_zero_copy_v2_enabled() {
                    let parent: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(pooled);
                    let sh = Shape::new(vec![seq, hdim]);
                    let p0 = Box::new(grim_backend_rocm::RocmStorageView::from_offset(
                        std::sync::Arc::clone(&parent), 0, row_bytes, sh.clone(),
                    )?) as Box<dyn grim_tensor::BackendStorage>;
                    let p1 = Box::new(grim_backend_rocm::RocmStorageView::from_offset(
                        std::sync::Arc::clone(&parent), row_bytes, row_bytes, sh.clone(),
                    )?) as Box<dyn grim_tensor::BackendStorage>;
                    let p2 = Box::new(grim_backend_rocm::RocmStorageView::from_offset(
                        parent, 2 * row_bytes, row_bytes, sh,
                    )?) as Box<dyn grim_tensor::BackendStorage>;
                    (Some(p0), Some(p1), Some(p2))
                } else {
                    let p0 = alloc_f32_fast(&rocm0, &Shape::new(vec![seq, hdim]))?;
                    let p1 = alloc_f32_fast(&rocm0, &Shape::new(vec![seq, hdim]))?;
                    let p2 = alloc_f32_fast(&rocm0, &Shape::new(vec![seq, hdim]))?;
                    rocm0.copy_bytes_into(p0.as_ref(), 0, pooled.as_ref(), 0, row_bytes)?;
                    rocm0.copy_bytes_into(p1.as_ref(), 0, pooled.as_ref(), row_bytes, row_bytes)?;
                    rocm0.copy_bytes_into(p2.as_ref(), 0, pooled.as_ref(), 2 * row_bytes, row_bytes)?;
                    (Some(p0), Some(p1), Some(p2))
                }
            } else {
                (Some(pooled), None, None)
            }
        };
        let q_raw: &dyn grim_tensor::BackendStorage = q_raw_owned.as_deref().unwrap_or(hidden_dev);
        // A1 aligned dump: layer input hidden, one file per row, keyed by
        // (pass, layer, position) so the multi-row and chain arms align.
        #[cfg_attr(not(test), allow(unused))]
        if layer_idx > 0 {
            if let Some(dir) = sub_dump_dir(&rocm0) {
                dump_seq(hidden_dev, &dir, seq, &format!("p{}_l{layer_idx}_hid", dump_pass()), positions);
            }
        }

        // A1 aligned dump: pooled attention_input (q_raw/k_raw/v_raw, pre-norm).
        #[cfg_attr(not(test), allow(unused))]
        if layer_idx > 0 {
            if let Some(dir) = sub_dump_dir(&rocm0) {
                let p = dump_pass();
                dump_seq(q_raw, &dir, seq, &format!("p{p}_l{layer_idx}_poolq"), positions);
                if let Some(k) = k_raw.as_ref() {
                    dump_seq(k.as_ref(), &dir, seq, &format!("p{p}_l{layer_idx}_poolk"), positions);
                }
                if let Some(vv) = v_raw.as_ref() {
                    dump_seq(vv.as_ref(), &dir, seq, &format!("p{p}_l{layer_idx}_poolv"), positions);
                }
            }
        }

        // 2. Normed q/k/v inputs (+ message gates on loop pass 2..3) on GPU 0
        let (mut q_normed, _) = rocm0.inkling2_rmsnorm(q_raw, layer.q_norm_dev.as_deref(), seq, hdim, eps)?;
        let (mut k_normed, mut v_normed) = if layer.is_full {
            let (kn, _) = rocm0.inkling2_rmsnorm(k_raw.as_deref().unwrap(), layer.k_norm_dev.as_deref(), seq, hdim, eps)?;
            let (vn, _) = rocm0.inkling2_rmsnorm(v_raw.as_deref().unwrap(), None, seq, hdim, eps)?;
            (Some(kn), Some(vn))
        } else {
            (None, None)
        };
        if let Some(msgs) = messages_dev {
            let gates = layer.gates.as_ref().unwrap();
            let q_in = gates[0].apply_gpu(&rocm0, q_normed.as_ref(), msgs[0].as_ref(), eps, seq, hdim)?;
            let k_src = k_normed.as_deref().unwrap_or(q_normed.as_ref());
            let v_src = v_normed.as_deref().unwrap_or(q_normed.as_ref());
            let k_in = gates[1].apply_gpu(&rocm0, k_src, msgs[1].as_ref(), eps, seq, hdim)?;
            let v_in = gates[2].apply_gpu(&rocm0, v_src, msgs[2].as_ref(), eps, seq, hdim)?;
            if let Some(dir) = sub_dump_dir(&rocm0) {
                let p = dump_pass();
                dump_seq(q_in.as_ref(), &dir, seq, &format!("p{p}_l{layer_idx}_gate0"), positions);
                dump_seq(k_in.as_ref(), &dir, seq, &format!("p{p}_l{layer_idx}_gate1"), positions);
                dump_seq(v_in.as_ref(), &dir, seq, &format!("p{p}_l{layer_idx}_gate2"), positions);
            }
            q_normed = q_in;
            k_normed = Some(k_in);
            v_normed = Some(v_in);
        }
        let wrap_t = |st: Box<dyn grim_tensor::BackendStorage>| {
            Tensor::new(
                std::sync::Arc::from(st),
                Shape::new(vec![seq, hdim]),
                grim_tensor::DType::F32,
                grim_tensor::QuantProvenance::default(),
                Device::Rocm(base_ord),
            )
        };
        let q_t = wrap_t(q_normed);
        let k_t = match k_normed {
            Some(k) => wrap_t(k),
            None => q_t.clone(),
        };
        let v_t = match v_normed {
            Some(v) => wrap_t(v),
            None => q_t.clone(),
        };

        // Sub-tap 4: the q row ENTERING layer-0 attention (post-norm/RoPE).
        // Splits the residual between the q-side transforms and the conv/KV path.
        if layer_idx == dbg_layer && dbg_pass.map(|q| q == dump_pass()).unwrap_or(true) {
            if let Some(bank) = dbg_bank.as_ref() {
                let sub_off = self.total_slots() * row_bytes + 4 * row_bytes;
                let _ = rocm0.copy_bytes_into(bank.as_ref(), sub_off, q_t.storage().as_ref(), 0, row_bytes);
            }
        }
        // 3. Attention + attn_sconv on GPU 0
        let h_attn = self.attention_gpu(&rocm0, base_ord, layer, layer_idx, &q_t, &k_t, &v_t, seq, positions, slot)?;
        // Sub-tap 2: raw attention output of layer 0 (before short-conv).
        if layer_idx == dbg_layer && dbg_pass.map(|q| q == dump_pass()).unwrap_or(true) {
            if let Some(bank) = dbg_bank.as_ref() {
                let sub_off = self.total_slots() * row_bytes + 2 * row_bytes;
                let _ = rocm0.copy_bytes_into(bank.as_ref(), sub_off, h_attn.as_ref(), 0, row_bytes);
            }
        }
        #[cfg_attr(not(test), allow(unused))]
        if let Some(dir) = sub_dump_dir(&rocm0) {
            dump_seq(h_attn.as_ref(), &dir, seq, &format!("p{}_l{layer_idx}_attnraw", dump_pass()), positions);
        }

        let hist = layer.k.saturating_sub(1).max(1);
        if slot.attn_sconv_dev.is_none() {
            slot.attn_sconv_dev = Some(rocm0.zeros(&Shape::new(vec![hist, hdim]), grim_tensor::DType::F32)?);
            slot.attn_sconv_len = 0;
        }
        // Also record during capture: replays must refresh the rollback buffers.
        let (attn_snap_ptr, attn_rec_ptr) = if seq > 1 && sconv_batch_rb_enabled() {
            SconvRollbackBuf::ensure_alloc(&mut slot.attn_sconv_rb, &rocm0, slot.attn_sconv_len, seq, hdim, hist).unwrap_or((0, 0))
        } else {
            if seq > 1 {
                let _ = SconvRollbackBuf::save_into(&mut slot.attn_sconv_rb, &rocm0, slot.attn_sconv_dev.as_deref().unwrap(), h_attn.as_ref(), slot.attn_sconv_len, seq, hdim, hist);
            }
            (0, 0)
        };
        let attn_sconv_sptr = if rocm0.is_capturing()
            || self.graph_state.try_lock().map(|g| g.is_some()).unwrap_or(true)
        {
            self.graph_scalars_ptrs[slot.capture_ord.unwrap_or(base_ord).min(1)]
                .load(std::sync::atomic::Ordering::Acquire)
        } else {
            0u64
        };
        let (h_conv, _) = rocm0.inkling2_sconv_static_devseq_snap(
            h_attn.as_ref(),
            layer.attn_sconv_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("attn_sconv_dev".into()))?,
            slot.attn_sconv_dev.as_deref().unwrap(),
            seq, hdim, layer.k, slot.attn_sconv_len, attn_sconv_sptr, attn_snap_ptr, attn_rec_ptr,
        )?;
        slot.attn_sconv_len = (slot.attn_sconv_len + seq).min(hist);
        if let Some(dir) = sub_dump_dir(&rocm0) {
            let p = dump_pass();
            let last = positions.last().copied().unwrap_or(0);
            if let Some(ring) = slot.attn_sconv_dev.as_deref() {
                dump_whole(ring, &dir, &format!("p{p}_l{layer_idx}_ring_attn_pos{last}"));
            }
        }
        // Sub-tap 0: attention + short-conv output of layer 0.
        if layer_idx == dbg_layer && dbg_pass.map(|q| q == dump_pass()).unwrap_or(true) {
            if let Some(bank) = dbg_bank.as_ref() {
                let sub_off = self.total_slots() * row_bytes;
                let _ = rocm0.copy_bytes_into(bank.as_ref(), sub_off, h_conv.as_ref(), 0, row_bytes);
            }
        }
        #[cfg_attr(not(test), allow(unused))]
        if let Some(dir) = sub_dump_dir(&rocm0) {
            dump_seq(h_conv.as_ref(), &dir, seq, &format!("p{}_l{layer_idx}_attnconv", dump_pass()), positions);
        }


        // 4. Block-boundary bookkeeping on GPU 0 (zero host copy!)
        let is_boundary = layer_idx % cfg.n_layers_per_attn_res_block == 0;
        let new_n_blocks = if is_boundary {
            rocm0.copy_bytes_into(block_states_dev, n_blocks * row_bytes, hidden_dev, 0, row_bytes)?;
            // Capturable boundary tap: pure D2D copy of the written block's row 0
            // into a spare bank slot (no allocation inside the bracket).
            if let Some(bank) = dbg_bank.as_ref() {
                let want: usize = std::env::var("GRIM_BOUNDARY_TAP")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(12);
                if layer_idx == want {
                    // PASS-SCOPED: slot 5+pass keeps every loop pass (a single
                    // slot only ever held the last pass's write).
                    let sub_off = self.total_slots() * row_bytes
                        + (5 + dump_pass().min(4)) * row_bytes;
                    let _ = rocm0.copy_bytes_into(
                        bank.as_ref(),
                        sub_off,
                        block_states_dev,
                        n_blocks * seq * hdim * 4,
                        hdim * 4,
                    );
                }
            }
            n_blocks + 1
        } else {
            rocm0.inkling2_add_inplace(h_conv.as_ref(), hidden_dev, seq * hdim)?;
            n_blocks
        };

        // 5. MLP input pooling + optional msg gate + mlp_norm on GPU 0
        let on_dev1 = slot.capture_ord == Some(1) && self.capture_placement;
        let mq = if on_dev1 {
            self.mlp_queries_dev1[layer_idx].as_deref()
        } else {
            self.mlp_queries_dev[layer_idx].as_deref()
        }
        .ok_or_else(|| grim_tensor::error::Error::Backend("mlp_queries_dev".into()))?;
        let fused_q81 = std::env::var("GRIM_INKLING2_FUSED_RMSNORM_Q81").as_deref() != Ok("0")
            && !(graph_zero_copy_v2_enabled() && layer.neutrino_tb.is_some());
        let block_attn_rmsnorm = !matches!(
            std::env::var("GRIM_BLOCK_ATTN_RMSNORM").ok().as_deref(),
            Some("0" | "false" | "off" | "no")
        );
        let has_dbg_taps = dbg_bank.is_some() || sub_dump_dir(&rocm0).is_some();
        let (mlp_normed, mlp_q81) = if block_attn_rmsnorm
            && !fused_q81
            && messages_dev.is_none()
            && !has_dbg_taps
        {
            let (f32_out, _) = rocm0.inkling2_block_attn_rmsnorm(
                if new_n_blocks > 0 { Some(block_states_dev) } else { None },
                h_conv.as_ref(),
                mq,
                layer.mlp_norm_dev.as_deref(),
                new_n_blocks,
                seq,
                hdim,
                eps,
            )?;
            (f32_out, None)
        } else {
            let (mut mlp_in, _) = rocm0.inkling2_block_attn(
                if new_n_blocks > 0 { Some(block_states_dev) } else { None },
                h_conv.as_ref(), mq, new_n_blocks, 1, seq, hdim, eps,
            )?;
            // Pre-gate tap (bank slot 10 + eager file `mlppool`): separates the
            // pooling result from the message gate.
            if layer_idx == dbg_layer && dbg_pass.map(|q| q == dump_pass()).unwrap_or(true) {
                if let Some(bank) = dbg_bank.as_ref() {
                    let sub_off = self.total_slots() * row_bytes + 10 * row_bytes;
                    let _ = rocm0.copy_bytes_into(bank.as_ref(), sub_off, mlp_in.as_ref(), 0, row_bytes);
                }
            }
            #[cfg_attr(not(test), allow(unused))]
            if let Some(dir) = sub_dump_dir(&rocm0) {
                dump_seq(mlp_in.as_ref(), &dir, seq, &format!("p{}_l{layer_idx}_mlppool", dump_pass()), positions);
            }
            if let Some(msgs) = messages_dev {
                let gates = layer.gates.as_ref().unwrap();
                mlp_in = gates[3].apply_gpu(&rocm0, mlp_in.as_ref(), msgs[3].as_ref(), eps, seq, hdim)?;
                if let Some(dir) = sub_dump_dir(&rocm0) {
                    dump_seq(mlp_in.as_ref(), &dir, seq, &format!("p{}_l{layer_idx}_gate3", dump_pass()), positions);
                }
            }
            // Sub-tap 3: layer-0 pooled MLP input (compare with l0_mlpin).
            if layer_idx == dbg_layer && dbg_pass.map(|q| q == dump_pass()).unwrap_or(true) {
                if let Some(bank) = dbg_bank.as_ref() {
                    let sub_off = self.total_slots() * row_bytes + 3 * row_bytes;
                    let _ = rocm0.copy_bytes_into(bank.as_ref(), sub_off, mlp_in.as_ref(), 0, row_bytes);
                }
            }
            #[cfg_attr(not(test), allow(unused))]
            if let Some(dir) = sub_dump_dir(&rocm0) {
                dump_seq(mlp_in.as_ref(), &dir, seq, &format!("p{}_l{layer_idx}_mlpin", dump_pass()), positions);
            }

            if fused_q81 {
                let (f32_out, q81_out) = rocm0.inkling2_rmsnorm_quant_q8_1(
                    mlp_in.as_ref(), layer.mlp_norm_dev.as_deref(), seq, hdim, eps,
                )?;
                (f32_out, Some(q81_out))
            } else {
                let (f32_out, _) = rocm0.inkling2_rmsnorm(
                    mlp_in.as_ref(), layer.mlp_norm_dev.as_deref(), seq, hdim, eps,
                )?;
                (f32_out, None)
            }
        };

        // 6. MoE + mlp_sconv + residual add on GPU 0
        let mlp_raw = self.moe_gpu(&rocm0, layer_idx, mlp_normed.as_ref(), seq, mlp_q81.as_deref())?;
        // Sub-tap 1: MoE output of layer 0.
        if layer_idx == dbg_layer && dbg_pass.map(|q| q == dump_pass()).unwrap_or(true) {
            if let Some(bank) = dbg_bank.as_ref() {
                let sub_off = self.total_slots() * row_bytes + row_bytes;
                let _ = rocm0.copy_bytes_into(bank.as_ref(), sub_off, mlp_raw.as_ref(), 0, row_bytes);
            }
        }
        #[cfg_attr(not(test), allow(unused))]
        if let Some(dir) = sub_dump_dir(&rocm0) {
            dump_seq(mlp_raw.as_ref(), &dir, seq, &format!("p{}_l{layer_idx}_mlpout", dump_pass()), positions);
        }

        if slot.mlp_sconv_dev.is_none() {
            slot.mlp_sconv_dev = Some(rocm0.zeros(&Shape::new(vec![hist, hdim]), grim_tensor::DType::F32)?);
            slot.mlp_sconv_len = 0;
        }
        // Also record during capture: replays must refresh the rollback buffers.
        let (mlp_snap_ptr, mlp_rec_ptr) = if seq > 1 && sconv_batch_rb_enabled() {
            SconvRollbackBuf::ensure_alloc(&mut slot.mlp_sconv_rb, &rocm0, slot.mlp_sconv_len, seq, hdim, hist).unwrap_or((0, 0))
        } else {
            if seq > 1 {
                let _ = SconvRollbackBuf::save_into(&mut slot.mlp_sconv_rb, &rocm0, slot.mlp_sconv_dev.as_deref().unwrap(), mlp_raw.as_ref(), slot.mlp_sconv_len, seq, hdim, hist);
            }
            (0, 0)
        };
        let (mlp_out, _) = rocm0.inkling2_sconv_static_devseq_snap(
            mlp_raw.as_ref(),
            layer.mlp_sconv_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("mlp_sconv_dev".into()))?,
            slot.mlp_sconv_dev.as_deref().unwrap(),
            seq, hdim, layer.k, slot.mlp_sconv_len, attn_sconv_sptr, mlp_snap_ptr, mlp_rec_ptr,
        )?;
        slot.mlp_sconv_len = (slot.mlp_sconv_len + seq).min(hist);
        rocm0.inkling2_add_inplace(mlp_out.as_ref(), h_conv.as_ref(), seq * hdim)?;
        if let Some(dir) = sub_dump_dir(&rocm0) {
            let p = dump_pass();
            let last = positions.last().copied().unwrap_or(0);
            if let Some(ring) = slot.mlp_sconv_dev.as_deref() {
                dump_whole(ring, &dir, &format!("p{p}_l{layer_idx}_ring_mlp_pos{last}"));
            }
            dump_scalar_line(
                &dir,
                &format!(
                    "p{p} l{layer_idx} pos{}..{last} attn_len={} mlp_len={} n_blocks={new_n_blocks}",
                    positions.first().copied().unwrap_or(0),
                    slot.attn_sconv_len,
                    slot.mlp_sconv_len
                ),
            );
        }
        // GRIM_INKLING2_STAGE_DUMP=<dir>: per-call hidden-state dump (call order)
        if let Some(dir) = std::env::var("GRIM_INKLING2_STAGE_DUMP").ok().map(std::path::PathBuf::from) {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static CALL: AtomicUsize = AtomicUsize::new(0);
            let n = CALL.fetch_add(1, Ordering::Relaxed);
            let _ = std::fs::create_dir_all(&dir);
            if let Ok(v) = mlp_out.to_cpu_vec_f32() {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                let _ = std::fs::write(dir.join(format!("call{n:02}_L{layer_idx}.f32")), bytes);
            }
        }
        Ok((mlp_out, new_n_blocks))
    }

    /// 100% GPU-resident ROCm forward pass: zero per-layer host activation bounces.
    fn forward_rocm(
        &self,
        base_ord: usize,
        session: &mut dyn SessionT,
        ids: &[u32],
        pos_v: &[u32],
    ) -> Result<Tensor> {
        use grim_tensor::{CoreTensorOps, MemoryOps};
        let seq = ids.len();
        let hidden = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let rocm0 = grim_backend_rocm::RocmDevice::shared(base_ord);

        // 1. Embed + embed_norm on GPU 0
        let emb_dev = self.embed.forward(ids, seq, hidden)?;
        let (mut x_dev, _) = rocm0.inkling2_rmsnorm(
            emb_dev.storage().as_ref(),
            self.embed_norm_dev.as_deref(),
            seq,
            hidden,
            eps,
        )?;
        let loop_start = self.cfg.loop_layer_index_start;
        let loop_end = self.cfg.loop_layer_index_end;
        let total_slots = loop_start
            + (loop_end - loop_start) * self.cfg.loop_num_passes
            + (self.cfg.num_hidden_layers - loop_end);

        let kv_cap_for_placement = std::env::var("GRIM_KV_CACHE_LEN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(seq.max(4096))
            .max(seq);
        if session
            .model_state()
            .and_then(|s| s.downcast_ref::<Inkling2LoopState>())
            .is_none()
        {
            session.set_model_state(Box::new(Inkling2LoopState::new(total_slots)));
        }
        let mut fallback_state = None;
        let state: &mut Inkling2LoopState = match session
            .model_state_mut()
            .and_then(|s| s.downcast_mut::<Inkling2LoopState>())
        {
            Some(s) => s,
            None => fallback_state.insert(Inkling2LoopState::new(total_slots)),
        };
        // The decode graph ADOPTED the session slots (mem::take at attach):
        // an eager forward here would run on empty slot state and silently
        // corrupt outputs. Fail loudly instead — graph-served callers must
        // route through the m=n decode graph while state is adopted.
        if state.slots.len() != total_slots {
            // Self-healing detach: an eager (multi-token/prefill) forward needs
            // the session's slots back. Return them, restore the capture-time
            // ring phase first, and drop the graph state; the adapter drops the
            // stale DecodeGraph slot on its next call and re-captures fresh.
            eprintln!("[inkling2] eager forward on graph-adopted state; detaching decode graph");
            {
                let mut g = self.graph_state.lock().unwrap();
                if let Some(gs) = g.as_mut() {
                    if gs.pending_restore {
                        if let Some((lens, rings)) = gs.state_snapshot.take() {
                            self.inkling2_apply_state_snapshot(gs, lens, rings);
                        }
                        gs.pending_restore = false;
                    }
                    std::mem::swap(&mut state.slots, &mut gs.slots);
                }
                *g = None;
            }
        }
        // Speculative decoding rollback sync: if pos_v[0] < cached kv_len,
        // truncate all slot KV arenas and restore ShortConv rings back to pos_v[0]
        // with zero recomputation so rejected draft tokens never pollute state.
        if let Some(&first_pos) = pos_v.first() {
            let target_len = first_pos as usize;
            let sconv_restore_on = std::env::var("GRIM_SCONV_RESTORE").as_deref() != Ok("0");
            let sconv_keep = if sconv_restore_on
                && state.last_batch_seq > 1
                && target_len > state.last_batch_base_pos
                && target_len < state.last_batch_base_pos + state.last_batch_seq
                && target_len >= state.last_batch_base_pos
                && target_len < state.last_batch_base_pos + state.last_batch_seq
            {
                Some(target_len - state.last_batch_base_pos)
            } else {
                None
            };
            if std::env::var_os("GRIM_MTP_TRACE").is_some() {
                if let Some(s) = state.slots.first() {
                    eprintln!(
                        "[mtp-trace] stage=state(fwd) pos={target_len} kv_len={:?} keep={:?} last_base={} last_seq={} k_len={} v_len={}",
                        s.gpu_kv.as_ref().map(|a| a.len),
                        sconv_keep,
                        state.last_batch_base_pos,
                        state.last_batch_seq,
                        s.k_sconv_len,
                        s.v_sconv_len,
                    );
                }
            }
            let use_batch_rb = sconv_batch_rb_enabled() && sconv_keep.is_some();
            for slot in state.slots.iter_mut() {
                if let Some(ref mut arena) = slot.gpu_kv {
                    if arena.len > target_len {
                        arena.len = target_len;
                    }
                }
                if slot.pos_cache.len() > target_len {
                    slot.pos_cache.truncate(target_len);
                }
                if slot.k8v4_cache.len() > target_len {
                    slot.k8v4_cache.truncate(target_len);
                }
                if !use_batch_rb {
                    if let Some(keep) = sconv_keep {
                        let s_dev = grim_backend_rocm::RocmDevice::shared(slot.capture_ord.unwrap_or(0));
                        if let (Some(rb), Some(ring)) = (slot.k_sconv_rb.as_ref(), slot.k_sconv_dev.as_deref()) {
                            if let Ok(nl) = rb.restore_at(&s_dev, ring, keep) { slot.k_sconv_len = nl; }
                        }
                        if let (Some(rb), Some(ring)) = (slot.v_sconv_rb.as_ref(), slot.v_sconv_dev.as_deref()) {
                            if let Ok(nl) = rb.restore_at(&s_dev, ring, keep) { slot.v_sconv_len = nl; }
                        }
                        if let (Some(rb), Some(ring)) = (slot.attn_sconv_rb.as_ref(), slot.attn_sconv_dev.as_deref()) {
                            if let Ok(nl) = rb.restore_at(&s_dev, ring, keep) { slot.attn_sconv_len = nl; }
                        }
                        if let (Some(rb), Some(ring)) = (slot.mlp_sconv_rb.as_ref(), slot.mlp_sconv_dev.as_deref()) {
                            if let Ok(nl) = rb.restore_at(&s_dev, ring, keep) { slot.mlp_sconv_len = nl; }
                        }
                    }
                }
            }
            if use_batch_rb {
                if let Some(keep) = sconv_keep {
                    restore_sconv_slots_batch(&mut state.slots, 0, keep, None);
                }
            }
            if seq > 1 {
                state.last_batch_base_pos = target_len;
                state.last_batch_seq = seq;
            } else {
                state.last_batch_seq = 0;
            }
            if std::env::var_os("GRIM_MTP_TRACE").is_some() {
                if let Some(s) = state.slots.first() {
                    eprintln!(
                        "[mtp-trace] stage=state(fwd-post) pos={target_len} kv_len={:?} k_len={} v_len={}",
                        s.gpu_kv.as_ref().map(|a| a.len),
                        s.k_sconv_len,
                        s.v_sconv_len,
                    );
                }
            }
        }
        let mut slot_idx = 0usize;

        // Capture placement: seed every slot onto its segment device BEFORE
        // the walk; all ops then route per segment (eager is the reference).
        if self.capture_placement {
            let devices = capture_layer_devices(&self.cfg, base_ord);
            self.seed_slots_to_devices(&mut state.slots, &devices, kv_cap_for_placement)
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
        }
        let mut cur_ord = base_ord;
        let mut rocm_cur = rocm0.clone();

        let max_blocks = (self.cfg.num_hidden_layers / self.cfg.n_layers_per_attn_res_block) + 4;
        let row_bytes = seq * hidden * 4;
        let mut block_states_dev = rocm_cur.zeros(&Shape::new(vec![max_blocks, seq, hidden]), grim_tensor::DType::F32)?;
        let mut n_blocks = 0usize;
        const DFLASH2_INKLING2_TAPS: &[usize] = &[5, 23, 41, 48];
        let mtp_targets: &[usize] = if let Some(m) = self.mtp_head.as_ref() {
            m.cfg.target_layer_ids.as_slice()
        } else if self
            .dflash2_taps_enabled
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            DFLASH2_INKLING2_TAPS
        } else {
            &[]
        };
        let mut mtp_taps: Vec<Vec<f32>> = vec![Vec::new(); mtp_targets.len()];
        // Per-ordinal device scratch so tap capture moves only seq*hidden bytes
        // D2H instead of the full layer output buffer (the buffer can be far
        // larger than seq rows on loop-pass segments).
        let mut tap_scratch: std::collections::HashMap<usize, Box<dyn grim_tensor::BackendStorage>> =
            std::collections::HashMap::new();
        let mut tap_mtp = |slot: usize, x_st: &dyn grim_tensor::BackendStorage, taps: &mut [Vec<f32>]| {
            if let Some(pos) = mtp_targets.iter().position(|&t| t == slot) {
                let want_bytes = seq * hidden * 4;
                let want_elems = seq * hidden;
                if let Some(rs) = x_st.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                    if x_st.shape().elem_count() * 4 > want_bytes {
                        // Device-resident layer output larger than the block rows:
                        // partial D2D into per-ordinal scratch, then a small D2H.
                        let ord = rs.device_ordinal();
                        let scratch = match tap_scratch.entry(ord) {
                            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                            std::collections::hash_map::Entry::Vacant(e) => {
                                match grim_backend_rocm::RocmDevice::shared(ord)
                                    .zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)
                                {
                                    Ok(s) => e.insert(s),
                                    Err(_) => {
                                        // Scratch alloc failed (e.g. mid-capture):
                                        // fall through to the full-buffer copy.
                                        if let Ok(v) = rs.copy_to_host() {
                                            let vals: Vec<f32> = v
                                                .chunks_exact(4)
                                                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                                                .collect();
                                            if vals.len() >= want_elems {
                                                taps[pos] = vals[..want_elems].to_vec();
                                            }
                                        }
                                        return;
                                    }
                                }
                            }
                        };
                        let dev = grim_backend_rocm::RocmDevice::shared(ord);
                        if dev.copy_bytes_into(scratch.as_ref(), 0, x_st, 0, want_bytes).is_ok() {
                            let host = scratch
                                .as_any()
                                .downcast_ref::<grim_backend_rocm::RocmStorage>()
                                .and_then(|s| s.copy_to_host().ok());
                            if let Some(v) = host {
                                let vals: Vec<f32> = v
                                    .chunks_exact(4)
                                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                                    .collect();
                                if vals.len() >= want_elems {
                                    taps[pos] = vals[..want_elems].to_vec();
                                }
                            }
                        }
                        return;
                    }
                }
                if let Ok(v) = x_st.to_cpu_vec_f32() {
                    if v.len() >= want_elems {
                        taps[pos] = v[..want_elems].to_vec();
                    }
                }
            }
        };

        // Pre-loop layers (dump pass 0)
        let _dp = DumpPassScope::enter(0);
        for i in 0..loop_start {
            let (nx, nb) = self.run_layer_gpu(
                &rocm_cur, cur_ord, i, x_dev.as_ref(), block_states_dev.as_ref(), n_blocks,
                seq, pos_v, None, &mut state.slots[slot_idx],
            )?;
            slot_idx += 1;
            x_dev = nx;
            n_blocks = nb;
            tap_mtp(slot_idx, x_dev.as_ref(), &mut mtp_taps);
        }

        // Segment crossing 1: pre-loop -> loop passes (only when the loop
        // segment is a different device; loop-on-primary or single-segment skips it).
        let loop_seg_ord = if loop_on_primary_enabled() {
            base_ord
        } else {
            placement_secondary_ord(base_ord)
        };
        if self.capture_placement && loop_seg_ord != base_ord {
            INKLING2_P2P_CROSSINGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let next_ord = loop_seg_ord;
            let next = grim_backend_rocm::RocmDevice::shared(next_ord);
            let nx: Box<dyn grim_tensor::BackendStorage> =
                next.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
            let nbs: Box<dyn grim_tensor::BackendStorage> =
                next.zeros(&Shape::new(vec![max_blocks, seq, hidden]), grim_tensor::DType::F32)?;
            let sx = x_dev.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| grim_tensor::error::Error::Backend("crossing: x not ROCm".into()))?;
            let sbs = block_states_dev.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| grim_tensor::error::Error::Backend("crossing: bs not ROCm".into()))?;
            let nxs = nx.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| grim_tensor::error::Error::Backend("crossing: nx not ROCm".into()))?;
            let nbss = nbs.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| grim_tensor::error::Error::Backend("crossing: nbs not ROCm".into()))?;
            self.ordered_cross_copy(sx, nxs, cur_ord, next_ord)?;
            self.ordered_cross_copy(sbs, nbss, cur_ord, next_ord)?;
            x_dev = nx;
            block_states_dev = nbs;
            rocm_cur = next.clone();
            cur_ord = next_ord;
        }

        // Snapshot pre-loop hidden and block_states on the current segment device (D2D)
        let pre_hidden_dev = rocm_cur.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
        rocm_cur.copy_bytes_into(pre_hidden_dev.as_ref(), 0, x_dev.as_ref(), 0, row_bytes)?;
        if std::env::var_os("GRIM_PASS_PROBE").is_some() && !rocm0.is_capturing() {
            if let Ok(v) = grim_tensor::BackendStorage::to_cpu_vec_f32(pre_hidden_dev.as_ref()) {
                let mut hsh: u64 = 0xcbf29ce484222325;
                for &f in v.iter().take(hidden) {
                    hsh = (hsh ^ f.to_bits() as u64).wrapping_mul(0x100000001b3);
                }
                eprintln!("[pre-hid] eager {hsh:016x}");
            }
        }
        let pre_blocks_dev = rocm_cur.zeros(&Shape::new(vec![max_blocks, seq, hidden]), grim_tensor::DType::F32)?;
        if n_blocks > 0 {
            rocm_cur.copy_bytes_into(pre_blocks_dev.as_ref(), 0, block_states_dev.as_ref(), 0, n_blocks * row_bytes)?;
        }
        let n_pre_blocks = n_blocks;

        // Loop pass 1
        let _dp = DumpPassScope::enter(1);
        for i in loop_start..loop_end {
            let (nx, nb) = self.run_layer_gpu(
                &rocm_cur, cur_ord, i, x_dev.as_ref(), block_states_dev.as_ref(), n_blocks,
                seq, pos_v, None, &mut state.slots[slot_idx],
            )?;
            slot_idx += 1;
            x_dev = nx;
            n_blocks = nb;
            tap_mtp(slot_idx, x_dev.as_ref(), &mut mtp_taps);
        }

        // Loop passes 2..N (message-gated, 100% GPU-resident)
        let msg_blocks_dev = if graph_zero_copy_v2_enabled() {
            alloc_f32_fast(&rocm_cur, &Shape::new(vec![max_blocks, seq, hidden]))?
        } else {
            rocm_cur.zeros(&Shape::new(vec![max_blocks, seq, hidden]), grim_tensor::DType::F32)?
        };
        for _pass in 1..self.cfg.loop_num_passes {
            let _dp = DumpPassScope::enter(_pass + 1);
            let msg_drop = n_pre_blocks + 1;
            let n_msg_blocks = n_blocks.saturating_sub(msg_drop);
            if n_msg_blocks > 0 {
                rocm_cur.copy_bytes_into(
                    msg_blocks_dev.as_ref(), 0,
                    block_states_dev.as_ref(), msg_drop * row_bytes,
                    n_msg_blocks * row_bytes,
                )?;
            }
            let prev_hidden_dev = x_dev;
            // Restore pre-loop state on GPU 0 (D2D). Diagnostic: with
            // GRIM_INKLING2_NO_PASS_RESTORE the pass continues from the
            // previous pass's end state instead.
            let no_restore =
                std::env::var_os("GRIM_INKLING2_NO_PASS_RESTORE").is_some();
            let restore_src = if no_restore { &prev_hidden_dev } else { &pre_hidden_dev };
            let mut cur_dev = if graph_zero_copy_v2_enabled() {
                alloc_f32_fast(&rocm_cur, &Shape::new(vec![seq, hidden]))?
            } else {
                rocm_cur.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?
            };
            rocm_cur.copy_bytes_into(cur_dev.as_ref(), 0, restore_src.as_ref(), 0, row_bytes)?;
            if !no_restore && n_pre_blocks > 0 {
                rocm_cur.copy_bytes_into(block_states_dev.as_ref(), 0, pre_blocks_dev.as_ref(), 0, n_pre_blocks * row_bytes)?;
            }
            let mut cur_nb = if no_restore { n_blocks } else { n_pre_blocks };
            for (j, li) in (loop_start..loop_end).enumerate() {
                let use1 = self.capture_placement && cur_ord == 1;
                let mq = if use1 {
                    self.message_queries_dev1.get(j).and_then(|q| q.as_deref())
                } else {
                    self.message_queries_dev[j].as_deref()
                }
                .ok_or_else(|| grim_tensor::error::Error::Backend("message_queries_dev".into()))?;
                let (m_pooled, _) = rocm_cur.inkling2_block_attn(
                    if n_msg_blocks > 0 { Some(msg_blocks_dev.as_ref()) } else { None },
                    prev_hidden_dev.as_ref(), mq, n_msg_blocks, 4, seq, hidden, eps,
                )?;
                let msgs: [Box<dyn grim_tensor::BackendStorage>; 4] = if graph_zero_copy_v2_enabled() {
                    let parent: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(m_pooled);
                    let sh = Shape::new(vec![seq, hidden]);
                    [
                        Box::new(grim_backend_rocm::RocmStorageView::from_offset(std::sync::Arc::clone(&parent), 0, row_bytes, sh.clone())?),
                        Box::new(grim_backend_rocm::RocmStorageView::from_offset(std::sync::Arc::clone(&parent), row_bytes, row_bytes, sh.clone())?),
                        Box::new(grim_backend_rocm::RocmStorageView::from_offset(std::sync::Arc::clone(&parent), 2 * row_bytes, row_bytes, sh.clone())?),
                        Box::new(grim_backend_rocm::RocmStorageView::from_offset(parent, 3 * row_bytes, row_bytes, sh)?),
                    ]
                } else {
                    let m0 = rocm_cur.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
                    let m1 = rocm_cur.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
                    let m2 = rocm_cur.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
                    let m3 = rocm_cur.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
                    rocm_cur.copy_bytes_into(m0.as_ref(), 0, m_pooled.as_ref(), 0, row_bytes)?;
                    rocm_cur.copy_bytes_into(m1.as_ref(), 0, m_pooled.as_ref(), row_bytes, row_bytes)?;
                    rocm_cur.copy_bytes_into(m2.as_ref(), 0, m_pooled.as_ref(), 2 * row_bytes, row_bytes)?;
                    rocm_cur.copy_bytes_into(m3.as_ref(), 0, m_pooled.as_ref(), 3 * row_bytes, row_bytes)?;
                    [m0, m1, m2, m3]
                };
                #[cfg_attr(not(test), allow(unused))]
                if let Some(dir) = sub_dump_dir(&rocm_cur) {
                    let p = dump_pass();
                    dump_rows(prev_hidden_dev.as_ref(), &dir, 0, seq, hidden, &format!("p{p}_msgprev"), pos_v);
                    if let Ok(v) = msg_blocks_dev.to_cpu_vec_f32() {
                        for o in 0..n_msg_blocks {
                            dump_host_rows(&v, &dir, o * seq, seq, hidden, &format!("p{p}_msgblk_o{o}"), pos_v);
                        }
                    }
                    for q in 0..4 {
                        dump_rows(msgs[q].as_ref(), &dir, 0, seq, hidden, &format!("p{p}_m_pooled_q{q}"), pos_v);
                    }
                }
                let (nx, nb) = self.run_layer_gpu(
                    &rocm_cur, cur_ord, li, cur_dev.as_ref(), block_states_dev.as_ref(), cur_nb,
                    seq, pos_v, Some(&msgs), &mut state.slots[slot_idx],
                )?;
                slot_idx += 1;
                cur_dev = nx;
                cur_nb = nb;
                tap_mtp(slot_idx, cur_dev.as_ref(), &mut mtp_taps);
            }
            x_dev = cur_dev;
            n_blocks = cur_nb;
        }

        // Segment crossing 2: loop passes -> post-loop/head device.
        if self.capture_placement && loop_seg_ord != base_ord {
            INKLING2_P2P_CROSSINGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let next_ord = base_ord;
            let next = grim_backend_rocm::RocmDevice::shared(next_ord);
            let nx: Box<dyn grim_tensor::BackendStorage> = next.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
            let nbs: Box<dyn grim_tensor::BackendStorage> = next.zeros(&Shape::new(vec![max_blocks, seq, hidden]), grim_tensor::DType::F32)?;
            let sx = x_dev.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| grim_tensor::error::Error::Backend("crossing: x not ROCm".into()))?;
            let sbs = block_states_dev.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| grim_tensor::error::Error::Backend("crossing: bs not ROCm".into()))?;
            let nxs = nx.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| grim_tensor::error::Error::Backend("crossing: nx not ROCm".into()))?;
            let nbss = nbs.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
                .ok_or_else(|| grim_tensor::error::Error::Backend("crossing: nbs not ROCm".into()))?;
            self.ordered_cross_copy(sx, nxs, cur_ord, next_ord)?;
            self.ordered_cross_copy(sbs, nbss, cur_ord, next_ord)?;
            x_dev = nx;
            block_states_dev = nbs;
            rocm_cur = next.clone();
            cur_ord = next_ord;
        }

        // Post-loop layers (with loop-on-primary 3-segment crossings when enabled)
        let _dp = DumpPassScope::enter(self.cfg.loop_num_passes + 1);
        let post_layers = self.cfg.num_hidden_layers.saturating_sub(loop_end);
        let spill_n = if self.capture_placement && loop_on_primary_enabled() && post_layers >= 2 {
            let kept_tail = post_layers.saturating_sub(tail_spill_count(&self.cfg)).max(1);
            post_layers.saturating_sub(kept_tail)
        } else {
            0
        };
        for i in loop_end..self.cfg.num_hidden_layers {
            if spill_n > 0 && i == loop_end {
                INKLING2_P2P_CROSSINGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let next_ord = 1usize;
                let next = grim_backend_rocm::RocmDevice::shared(next_ord);
                let nx: Box<dyn grim_tensor::BackendStorage> = next.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
                let nbs: Box<dyn grim_tensor::BackendStorage> = next.zeros(&Shape::new(vec![max_blocks, seq, hidden]), grim_tensor::DType::F32)?;
                let sx = x_dev.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().ok_or_else(|| grim_tensor::error::Error::Backend("crossing: x not ROCm".into()))?;
                let sbs = block_states_dev.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().ok_or_else(|| grim_tensor::error::Error::Backend("crossing: bs not ROCm".into()))?;
                let nxs = nx.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().ok_or_else(|| grim_tensor::error::Error::Backend("crossing: nx not ROCm".into()))?;
                let nbss = nbs.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().ok_or_else(|| grim_tensor::error::Error::Backend("crossing: nbs not ROCm".into()))?;
                self.ordered_cross_copy(sx, nxs, cur_ord, next_ord)?;
                self.ordered_cross_copy(sbs, nbss, cur_ord, next_ord)?;
                x_dev = nx;
                block_states_dev = nbs;
                rocm_cur = next;
                cur_ord = next_ord;
            } else if spill_n > 0 && i == loop_end + spill_n {
                INKLING2_P2P_CROSSINGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let next_ord = base_ord;
                let next = grim_backend_rocm::RocmDevice::shared(next_ord);
                let nx: Box<dyn grim_tensor::BackendStorage> = next.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
                let nbs: Box<dyn grim_tensor::BackendStorage> = next.zeros(&Shape::new(vec![max_blocks, seq, hidden]), grim_tensor::DType::F32)?;
                let sx = x_dev.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().ok_or_else(|| grim_tensor::error::Error::Backend("crossing: x not ROCm".into()))?;
                let sbs = block_states_dev.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().ok_or_else(|| grim_tensor::error::Error::Backend("crossing: bs not ROCm".into()))?;
                let nxs = nx.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().ok_or_else(|| grim_tensor::error::Error::Backend("crossing: nx not ROCm".into()))?;
                let nbss = nbs.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>().ok_or_else(|| grim_tensor::error::Error::Backend("crossing: nbs not ROCm".into()))?;
                self.ordered_cross_copy(sx, nxs, cur_ord, next_ord)?;
                self.ordered_cross_copy(sbs, nbss, cur_ord, next_ord)?;
                x_dev = nx;
                block_states_dev = nbs;
                rocm_cur = next;
                cur_ord = next_ord;
            }
            let (nx, nb) = self.run_layer_gpu(
                &rocm_cur, cur_ord, i, x_dev.as_ref(), block_states_dev.as_ref(), n_blocks,
                seq, pos_v, None, &mut state.slots[slot_idx],
            )?;
            slot_idx += 1;
            x_dev = nx;
            n_blocks = nb;
            tap_mtp(slot_idx, x_dev.as_ref(), &mut mtp_taps);
        }

        let full_logits = session.full_output_logits()
            || std::env::var_os("GRIM_FULL_PREFILL_LOGITS").is_some()
            || std::env::var_os("GRIM_SCORE_FILE").is_some();
        let skip_head = session.skip_output_projection();
        session.set_skip_output_projection(false);
        if skip_head {
            rocm0.synchronize();
            session.advance_pos(seq);
            return Ok(grim_backend_cpu::cpu_tensor(Vec::new(), Shape::new(vec![0])));
        }

        // Final pooling + norm + unembed + softcap on GPU 0
        let oq = self.output_query_dev.as_deref().ok_or_else(|| grim_tensor::error::Error::Backend("output_query_dev".into()))?;
        let (pooled_dev, _) = rocm0.inkling2_block_attn(
            if n_blocks > 0 { Some(block_states_dev.as_ref()) } else { None },
            x_dev.as_ref(), oq, n_blocks, 1, seq, hidden, eps,
        )?;
        let taps_needed = self.mtp_head.is_some()
            || self
                .dflash2_taps_enabled
                .load(std::sync::atomic::Ordering::Relaxed);
        // DFlash2/MTP taps need full-seq normed rows. Logits may only need the last row.
        let (normed_dev, out_seq) = if seq > 1 && !full_logits && !taps_needed {
            let last = rocm0.zeros(&Shape::new(vec![1, hidden]), grim_tensor::DType::F32)?;
            rocm0.copy_bytes_into(last.as_ref(), 0, pooled_dev.as_ref(), (seq - 1) * hidden * 4, hidden * 4)?;
            let (n, _) = rocm0.inkling2_rmsnorm(last.as_ref(), self.final_norm_dev.as_deref(), 1, hidden, eps)?;
            (n, 1usize)
        } else if seq > 1 && !full_logits && taps_needed {
            // Capture full-seq normed rows for taps, then keep only last row for logits.
            let (normed_all, _) = rocm0.inkling2_rmsnorm(pooled_dev.as_ref(), self.final_norm_dev.as_deref(), seq, hidden, eps)?;
            let tap48_src: &dyn grim_tensor::BackendStorage =
                if std::env::var_os("GRIM_TAP48_PRE_NORM").is_some() {
                    pooled_dev.as_ref()
                } else {
                    normed_all.as_ref()
                };
            tap_mtp(self.cfg.num_hidden_layers + self.cfg.loop_num_passes * 12, tap48_src, &mut mtp_taps);
            // Also directly target tap slot 48 (c_.n_visits = final normed hidden state).
            if let Some(pos48) = mtp_targets.iter().position(|&t| t == 48) {
                if let Some(rs) = tap48_src.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                    if let Ok(v) = rs.copy_to_host() {
                        let vals: Vec<f32> = v
                            .chunks_exact(4)
                            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                            .collect();
                        if vals.len() >= seq * hidden {
                            mtp_taps[pos48] = vals[..seq * hidden].to_vec();
                        }
                    }
                }
            }
            let last = rocm0.zeros(&Shape::new(vec![1, hidden]), grim_tensor::DType::F32)?;
            rocm0.copy_bytes_into(last.as_ref(), 0, normed_all.as_ref(), (seq - 1) * hidden * 4, hidden * 4)?;
            (last, 1usize)
        } else {
            let (n, _) = rocm0.inkling2_rmsnorm(pooled_dev.as_ref(), self.final_norm_dev.as_deref(), seq, hidden, eps)?;
            (n, seq)
        };
        if taps_needed && !(seq > 1 && !full_logits) {
            tap_mtp(self.cfg.num_hidden_layers + self.cfg.loop_num_passes * 12, normed_dev.as_ref(), &mut mtp_taps);
            // Also directly target tap slot 48 (c_.n_visits = final normed hidden state).
            if let Some(pos48) = mtp_targets.iter().position(|&t| t == 48) {
                if let Some(rs) = normed_dev.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>() {
                    if let Ok(v) = rs.copy_to_host() {
                        let vals: Vec<f32> = v
                            .chunks_exact(4)
                            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                            .collect();
                        if vals.len() >= seq * hidden {
                            mtp_taps[pos48] = vals[..seq * hidden].to_vec();
                        } else if vals.len() >= out_seq * hidden {
                            mtp_taps[pos48] = vals[..out_seq * hidden].to_vec();
                        }
                    }
                }
            }
        }
        let n_tensor = Tensor::new(
            std::sync::Arc::from(normed_dev),
            Shape::new(vec![out_seq, hidden]),
            grim_tensor::DType::F32,
            grim_tensor::QuantProvenance::default(),
            self.device.clone(),
        );
        if self.mtp_head.is_some()
            || self
                .dflash2_taps_enabled
                .load(std::sync::atomic::Ordering::Relaxed)
        {
            let base_pos = pos_v.first().copied().unwrap_or(0) as usize;
            if let Ok(all_h) = n_tensor.to_vec_f32() {
                if all_h.len() >= hidden {
                    let last_slice = &all_h[all_h.len() - hidden..];
                    for slot in mtp_taps.iter_mut() {
                        if slot.len() != seq * hidden {
                            let mut rep = Vec::with_capacity(seq * hidden);
                            for _ in 0..seq {
                                rep.extend_from_slice(last_slice);
                            }
                            *slot = rep;
                        }
                    }
                    if base_pos == 0 && seq > 1 {
                        if let Some(ref mtp) = self.mtp_head {
                            mtp.set_prefill_taps(base_pos, mtp_taps.clone());
                        }
                    }
                    if let Ok(mut g) = self.last_mtp_hiddens.lock() {
                        *g = (base_pos, seq, mtp_taps);
                    }
                }
            }
        }
        let logits_dev = self.unembed.forward(&n_tensor)?;
        let full_vocab = logits_dev.shape().dims().last().copied().unwrap_or(self.cfg.vocab_size);
        let (capped_st, _) = rocm0.inkling2_logit_softcap(
            logits_dev.storage().as_ref(),
            out_seq,
            full_vocab,
            self.cfg.unpadded_vocab_size,
            self.cfg.final_logit_softcapping,
        )?;
        rocm0.synchronize();
        if std::env::var_os("GRIM_NEUTRINO_STEP_DBG").is_some() {
            if let Ok(v) = capped_st.to_cpu_vec_f32() {
                let vocab = self.cfg.unpadded_vocab_size;
                if v.len() >= vocab {
                    let row = &v[v.len() - vocab..];
                    let (mut b1, mut i1, mut b2, mut i2) = (f32::NEG_INFINITY, 0usize, f32::NEG_INFINITY, 0usize);
                    for (idx, &val) in row.iter().enumerate() {
                        if val > b1 { b2 = b1; i2 = i1; b1 = val; i1 = idx; }
                        else if val > b2 { b2 = val; i2 = idx; }
                    }
                    eprintln!("[step-dbg:eager] pos={:?} seq={seq} top1=({i1},{b1:.4}) top2=({i2},{b2:.4}) margin={:.4}", pos_v, b1 - b2);
                }
            }
        }
        // Task 1: consume the route histogram written by moe_gpu with ONE host
        // readback per step to update decaying heat for `--save-heat` export and
        // load-time `GRIM_MOE_HEAT_PROFILE` tier plans. Never inside capture and
        // never per layer.
        if !self.route_hist_dev.is_empty() {
            if let Err(e) = self.step_decaying_heat() {
                eprintln!("[inkling2] step_decaying_heat readback failed: {e}");
            }
        }
        // B4 (plans/MTP-audit-im.md), kill-switch `GRIM_INKLING2_DEVLOGITS`:
        // hand the verify window's logits to the caller device-resident so the
        // accept decision can run on the device instead of on a full-window
        // copy. The host dumps and probes below need the copy, so they stay on
        // the host path. Read per call: tests toggle it. PROVISIONAL
        // 2026-12-23: default-on by owner order; gate evidence pending
        // (gate: tests/inkling2_dev_logits_parity.rs).
        let keep_on_device = inkling2_logits_stay_on_device();
        let logits = if keep_on_device {
            Vec::new()
        } else {
            capped_st.to_cpu_vec_f32()?
        };
        // A1 aligned dump: the returned logits rows, keyed by position, so the
        // end-to-end rel is computable from dumps alone.
        if let Some(dir) = sub_dump_dir(&rocm0) {
            let vw = self.cfg.unpadded_vocab_size;
            for r in 0..out_seq {
                let pos = pos_v.get(seq - out_seq + r).copied().unwrap_or(r as u32);
                let lo = r * vw;
                if lo + vw <= logits.len() {
                    let bytes: Vec<u8> = logits[lo..lo + vw].iter().flat_map(|x| x.to_le_bytes()).collect();
                    let _ = std::fs::write(dir.join(format!("logits_pos{pos}.f32")), bytes);
                }
            }
        }
        // GRIM_INKLING2_PROBE=1: print last-row top-5 (compare against the HF
        // reference: top-1 should be <|message_model|> = 200001 on the templated
        // "capital of France" prompt)
        if std::env::var("GRIM_INKLING2_PROBE").as_deref() == Ok("1") && !keep_on_device {
            let last = &logits[(out_seq - 1) * self.cfg.unpadded_vocab_size..];
            let mut top: Vec<usize> = (0..last.len()).collect();
            top.sort_by(|a, b| last[*b].partial_cmp(&last[*a]).unwrap());
            top.truncate(5);
            eprintln!("[inkling2-probe] prefill top5: {:?}", top);
        }
        session.advance_pos(seq);
        let shape = Shape::new(vec![out_seq, self.cfg.unpadded_vocab_size]);
        if keep_on_device {
            let ordinal = match self.device {
                Device::Rocm(o) => o,
                _ => return Err(grim_core::error::Error::Backend(
                    "inkling2: device logits requested on a non-ROCm device".into(),
                )),
            };
            let storage: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(capped_st);
            return Ok(Tensor::new(
                storage,
                shape,
                grim_tensor::DType::F32,
                grim_tensor::QuantProvenance::GrimNative,
                Device::Rocm(ordinal),
            ));
        }
        Ok(grim_backend_cpu::cpu_tensor(logits, shape))
    }
}

/// Pure: should the forward paths return the window logits device-resident
/// instead of a host copy? Kill-switch env (`GRIM_INKLING2_DEVLOGITS`).
/// PROVISIONAL 2026-12-23: default-on by owner order; gate evidence pending.
/// Explicit `0` / `false` / `off` disables; everything else (including unset)
/// keeps logits on the device.
pub fn inkling2_logits_stay_on_device() -> bool {
    !matches!(
        std::env::var("GRIM_INKLING2_DEVLOGITS").as_deref(),
        Ok("0" | "false" | "off")
    )
}

/// B5 (2026-12-23): should the Inkling draft markov loop run as a
/// device-resident chain (per-step GEMVs + on-device argmax, no
/// upload+sync+readback round trips)? Default ON. `GRIM_INKLING2_DRAFT_HOSTLOOP`
/// set to `1` / `true` / `on` opts back into the legacy per-step
/// `linear_on_device` host loop.
pub fn inkling2_draft_device_chain() -> bool {
    !matches!(
        std::env::var("GRIM_INKLING2_DRAFT_HOSTLOOP").as_deref(),
        Ok("1" | "true" | "on")
    )
}

/// Pure B5 step-plan helper: the per-step concat layout of the markov draft
/// chain. The exact `dspark.cpp` order is `[state, w1_prev, hidden_i, f_rnn]`;
/// the device chain assembles the input buffer with these byte offsets and the
/// host fallback builds the same Vec. CPU-oracle tested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MarkovStepLayout {
    pub rank: usize,
    pub hidden: usize,
    pub rnn_in: usize,
    /// byte offsets into the `[1, rnn_in]` input buffer
    pub state_off: usize,
    pub w1_off: usize,
    pub hidden_off: usize,
    pub frnn_off: usize,
}

pub(crate) fn markov_step_layout(rank: usize, hidden: usize) -> MarkovStepLayout {
    MarkovStepLayout {
        rank,
        hidden,
        rnn_in: 2 * hidden + 2 * rank,
        state_off: 0,
        w1_off: rank,
        hidden_off: 2 * rank,
        frnn_off: 2 * rank + hidden,
    }
}

/// Pure B5 step-plan helper (CPU oracle): the GRU state update the device chain
/// must reproduce. `joint` is `[3 * rank]` = `[pre-gate, candidate, markov]`;
/// `state` is updated in place and `markov` receives the emitted vector.
pub(crate) fn markov_gru_update(joint: &[f32], state: &mut [f32], markov: &mut [f32]) {
    let rank = state.len();
    for r_i in 0..rank {
        let gate = 1.0 / (1.0 + (-joint[r_i]).exp());
        let cand = joint[rank + r_i].tanh();
        state[r_i] = gate * state[r_i] + (1.0 - gate) * cand;
        markov[r_i] = joint[2 * rank + r_i].tanh();
    }
}

/// Pure B5 step-plan helper (CPU oracle): first-index-wins argmax over the
/// first `n` logits. The device argmax kernels (`gpu_argmax*`) break ties on
/// the FIRST index; the legacy host loop used `max_by(total_cmp)` which on an
/// exact tie keeps the LAST. The host fallback now uses this helper so both
/// arms share tie semantics.
pub(crate) fn argmax_first_wins(logits: &[f32], n: usize) -> u32 {
    let n = n.min(logits.len());
    let mut best = 0usize;
    for (i, &x) in logits[..n].iter().enumerate() {
        if x > logits[best] {
            best = i;
        }
    }
    best as u32
}

impl Model for Inkling2Loop {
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


impl Inkling2Loop {
    /// Arm the capture carve arena for `ord` (deterministic reset per segment).
    pub fn arm_capture_scratch(&self, ord: usize) -> bool {
        let guard = self.capture_scratch.lock().unwrap();
        let found = guard.iter().find(|(o, _)| *o == ord).and_then(|(_, st)| {
            grim_tensor::BackendStorage::device_ptr(st.as_ref()).map(|ptr| {
                (ptr, grim_tensor::BackendStorage::shape(st.as_ref()).elem_count())
            })
        });
        if let Some((ptr, bytes)) = found {
            grim_backend_rocm::capture_scratch_arm(ptr, bytes, ord);
            true
        } else {
            false
        }
    }

    /// Segment device for physical layer `i` (capture placement). Single
    /// source of truth for loader, eager walk, and capture walk.
    pub fn layer_device_ord(&self, phys_layer: usize, base_ord: usize) -> usize {
        if !self.capture_placement {
            return base_ord;
        }
        if layer_is_on_secondary(&self.cfg, phys_layer) {
            1
        } else {
            base_ord
        }
    }

    /// Point every slot at its segment device, moving KV arenas + sconv rings
    /// there (P2P-copying existing contents). Used by eager placement init and
    /// by attach.
    pub fn seed_slots_to_devices(
        &self,
        slots: &mut [Inkling2LoopSlotState],
        devices: &[usize],
        kv_cap: usize,
    ) -> std::result::Result<(), grim_core::error::Error> {
        use grim_tensor::CoreTensorOps;
        for (slot_i, slot) in slots.iter_mut().enumerate() {
            let dev_ord = devices.get(slot_i).copied().unwrap_or(
                match self.device {
                    Device::Rocm(o) => o as usize,
                    _ => 0,
                },
            );
            slot.capture_ord = Some(dev_ord);
            let mut arena_opt = slot.gpu_kv.take();
            let arena_info = arena_opt
                .as_ref()
                .map(|a| (a.is_k8v4, a.is_f32, a.ordinal, a.cap, a.nkv, a.hd, a.len));
            if let Some((is_k8v4, is_f32, aord, acap, nkv, hd, alen)) = arena_info {
                // K8V4 capture is opt-in (see k8v4_capture_enabled): a CLI
                // run faulted the GPU capturing K8V4 attention at step 1, so
                // the default keeps the historical f32-only capture.
                if is_k8v4 && !is_f32 && !k8v4_capture_enabled() {
                    return Err(grim_core::error::Error::Backend(
                        "inkling2 placement: capture requires GRIM_KV_ARENA=f32 \
                         (or GRIM_INKLING2_K8V4_CAPTURE=1 for the unvalidated K8V4 path)"
                            .into(),
                    ));
                }
                // Capture placement preserves the arena's representation: the
                // capture attention path dispatches on is_k8v4 / is_f32 / f16
                // (see the arena.is_k8v4 branch in the forward walk), so a
                // device move must not silently rewrite K8V4 to f32.
                if aord != dev_ord {
                    let old = arena_opt.take().expect("arena");
                    let cap = acap.max(kv_cap);
                    let fresh = Inkling2GpuKvArena::new(dev_ord, is_k8v4, is_f32, nkv, hd, cap)
                        .ok_or_else(|| {
                            grim_core::error::Error::Backend("inkling2 placement: arena alloc failed".into())
                        })?;
                    // Per-row bytes differ by representation: K8V4 stores 36 B
                    // (K) + 20 B (V) per 32 elements, f32/f16 store 4/2 B per
                    // element in each buffer.
                    let (k_row_b, v_row_b) = if is_k8v4 {
                        let nblk = hd / 32;
                        (nkv * nblk * 36, nkv * nblk * 20)
                    } else if is_f32 {
                        (nkv * hd * 4, nkv * hd * 4)
                    } else {
                        (nkv * hd * 2, nkv * hd * 2)
                    };
                    let _guard = grim_backend_rocm::device::util::DeviceGuard::set(dev_ord as i32);
                    for (src, dst, row_b) in [
                        (old.k_buf.as_ref(), fresh.k_buf.as_ref(), k_row_b),
                        (old.v_buf.as_ref(), fresh.v_buf.as_ref(), v_row_b),
                    ] {
                        let bytes = alen * row_b;
                        if bytes == 0 {
                            continue;
                        }
                        let sp = grim_tensor::BackendStorage::device_ptr(src).unwrap_or(0)
                            as *const std::ffi::c_void;
                        let dp = grim_tensor::BackendStorage::device_ptr(dst).unwrap_or(0)
                            as *mut std::ffi::c_void;
                        grim_backend_rocm::RocmDevice::shared(dev_ord)
                            .copy_via_direct_if_possible(
                                aord as i32,
                                dev_ord as i32,
                                sp,
                                dp,
                                bytes,
                            )
                            .map_err(|e| grim_core::error::Error::Backend(format!(
                                "inkling2 placement KV seed: {e}"
                            )))?;
                    }
                    // Ensure async P2P copyBuffer on `dev_ord` finishes reading
                    // `old` before `old` is dropped and its pages unmapped.
                    grim_backend_rocm::RocmDevice::shared(dev_ord).synchronize();
                    arena_opt = Some(fresh);
                }
                let arena_mut = arena_opt.as_mut().expect("arena");
                let (ls, le, np) = (
                    self.cfg.loop_layer_index_start,
                    self.cfg.loop_layer_index_end,
                    self.cfg.loop_num_passes,
                );
                let loop_len = le.saturating_sub(ls);
                let phys_layer = if slot_i < ls || loop_len == 0 {
                    slot_i
                } else if slot_i < ls + loop_len * np {
                    ls + ((slot_i - ls) % loop_len)
                } else {
                    le + (slot_i - ls - loop_len * np)
                };
                let is_full = self
                    .layers
                    .get(phys_layer)
                    .map(|l| l.is_full)
                    .unwrap_or(false);
                let slot_cap = if is_full {
                    kv_cap
                } else {
                    kv_cap.min(self.cfg.sliding_window_size.max(1024) + 64)
                };
                if arena_mut.cap < slot_cap && !arena_mut.ensure_capacity(slot_cap) {
                    return Err(grim_core::error::Error::Backend(
                        "inkling2 placement: arena capacity growth failed".into(),
                    ));
                }
            }
            if arena_opt.is_none() {
                let (nkv, hd) = (self.cfg.num_key_value_heads, self.cfg.head_dim);
                let (ls, le, np) = (
                    self.cfg.loop_layer_index_start,
                    self.cfg.loop_layer_index_end,
                    self.cfg.loop_num_passes,
                );
                let loop_len = le.saturating_sub(ls);
                let phys_layer = if slot_i < ls || loop_len == 0 {
                    slot_i
                } else if slot_i < ls + loop_len * np {
                    ls + ((slot_i - ls) % loop_len)
                } else {
                    le + (slot_i - ls - loop_len * np)
                };
                let is_full = self
                    .layers
                    .get(phys_layer)
                    .map(|l| l.is_full)
                    .unwrap_or(false);
                let (use_k8v4, arena_f32) = inkling2_resolve_kv_arena_mode(is_full)
                    .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
                let slot_cap = if is_full {
                    kv_cap
                } else {
                    kv_cap.min(self.cfg.sliding_window_size.max(1024) + 64)
                };
                arena_opt = Inkling2GpuKvArena::new(dev_ord, use_k8v4, arena_f32, nkv, hd, slot_cap);
            }
            // Re-seed the four sconv rings on the slot's device (P2P, outside capture).
            for buf in [
                &mut slot.k_sconv_dev,
                &mut slot.v_sconv_dev,
                &mut slot.attn_sconv_dev,
                &mut slot.mlp_sconv_dev,
            ] {
                let need_move = buf
                    .as_ref()
                    .map(|b| grim_tensor::BackendStorage::device_ordinal(b.as_ref()) as usize != dev_ord)
                    .unwrap_or(false);
                if !need_move {
                    continue;
                }
                let old_buf = buf.take().expect("ring");
                let shape = grim_tensor::BackendStorage::shape(old_buf.as_ref()).clone();
                let dtype = grim_tensor::BackendStorage::dtype(old_buf.as_ref());
                let fresh = grim_backend_rocm::RocmDevice::shared(dev_ord)
                    .zeros(&shape, dtype)
                    .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
                let bytes = shape.elem_count() * 4;
                let sp = grim_tensor::BackendStorage::device_ptr(old_buf.as_ref()).unwrap_or(0)
                    as *const std::ffi::c_void;
                let dp = grim_tensor::BackendStorage::device_ptr(fresh.as_ref()).unwrap_or(0)
                    as *mut std::ffi::c_void;
                let old_ord = grim_tensor::BackendStorage::device_ordinal(old_buf.as_ref()) as i32;
                let _guard = grim_backend_rocm::device::util::DeviceGuard::set(dev_ord as i32);
                grim_backend_rocm::RocmDevice::shared(dev_ord)
                    .copy_via_direct_if_possible(old_ord, dev_ord as i32, sp, dp, bytes)
                    .map_err(|e| grim_core::error::Error::Backend(format!(
                        "inkling2 placement ring seed: {e}"
                    )))?;
                *buf = Some(fresh);
            }
            slot.gpu_kv = arena_opt;
        }
        Ok(())
    }

    pub fn total_slots(&self) -> usize {
        let (ls, le, np) = (
            self.cfg.loop_layer_index_start,
            self.cfg.loop_layer_index_end,
            self.cfg.loop_num_passes,
        );
        ls + (le - ls) * np + (self.cfg.num_hidden_layers - le)
    }

    /// Per-expert byte size of the routed expert weights in each layer
    /// (w13 + w2 plus their scales): the shared size-aware model the tier
    /// planner consumes. Recorded before host copies are dropped, so it holds
    /// for layers fully resident in VRAM.
    pub fn expert_byte_model(&self) -> ExpertByteModel {
        ExpertByteModel::from_packed_totals(
            self.expert_packed_bytes.iter().copied(),
            self.cfg.n_routed_experts,
        )
    }

    /// Routed picks per (layer, expert) observed by the tier placement.
    pub fn expert_usage_counts(&self) -> Vec<Vec<u64>> {
        match self.expert_placement.lock() {
            Ok(p) => p.usage_counts(),
            Err(e) => e.into_inner().usage_counts(),
        }
    }

    /// Versioned heat-profile artifact of the observed routing, ready to save
    /// and feed back into the usage-weighted tier plan. When the route histogram
    /// is active, exports decaying heat (blended with any load-time prior).
    pub fn heat_profile(&self) -> HeatProfile {
        let p = self.expert_placement.lock().unwrap_or_else(|e| e.into_inner());
        if self.route_hist_dev.is_empty() {
            HeatProfile::from_usage_matrix(
                p.usage_counts(),
                "inkling2",
                self.cfg.num_experts_per_tok,
                "usage_matrix",
            )
        } else {
            p.decaying_heat().profile("inkling2", self.cfg.num_experts_per_tok)
        }
    }

    /// Per-model expert-bank placement budget as loaded: card tiers by planned
    /// tier plus host pins over the recorded streamed bytes. Derived from the
    /// tier table, not a physical VRAM reading; disk-spilled experts are not
    /// charged.
    pub fn expert_placement_budget(&self) -> VramBudget {
        expert_placement_budget(
            self.cfg.num_hidden_layers,
            self.cfg.n_routed_experts,
            &self.expert_packed_bytes,
            &self.expert_placement.lock().unwrap_or_else(|e| e.into_inner()),
        )
    }

    /// Capture preconditions: single-GPU expert placement, f32-native embedding
    /// table, f32 KV arenas, ROCm device. Returns the base ordinal.
    pub fn capture_preconditions(&self) -> std::result::Result<usize, grim_core::error::Error> {
        let Device::Rocm(ord) = self.device else {
            return Err(grim_core::error::Error::Backend("inkling2 graph: not ROCm".into()));
        };
        if !capture_placement_enabled() {
            for bank in &self.expert_gpu_banks {
                if bank.iq4nl_gpu1.is_some() || bank.nvfp4_gpu1.is_some() {
                    return Err(grim_core::error::Error::Backend(
                        "inkling2 graph: capture requires segment placement (GRIM_INKLING2_CAPTURE_PLACEMENT=1)".into(),
                    ));
                }
            }
        }
        let dt = self.embed.weight.dtype();
        let embed_capturable = (dt.arith == grim_tensor::ArithType::F32
            && matches!(dt.storage, grim_tensor::Storage::Native))
            || matches!(
                dt.storage,
                grim_tensor::Storage::KQuant(
                    grim_tensor::KQuantScheme::Q3K
                        | grim_tensor::KQuantScheme::Q4K
                        | grim_tensor::KQuantScheme::Q6K
                        | grim_tensor::KQuantScheme::IQ3S
                        | grim_tensor::KQuantScheme::IQ2S
                )
            );
        if !embed_capturable {
            return Err(grim_core::error::Error::Backend(format!(
                "inkling2 graph: capture requires an f32 or supported K-quant embedding table, got {:?}",
                dt
            )));
        }
        // Host-resident experts cannot be captured: the MoE gather would issue
        // an H2D from pageable host memory inside the capture bracket, which
        // HIP rejects (hipErrorStreamCaptureImplicit) and the whole step falls
        // back to eager. Fail here, with the layer list, instead of after a
        // 200 s prefill.
        let host_layers: Vec<usize> = (0..self.cfg.num_hidden_layers)
            .filter(|&i| self.expert_w13.get(i).is_some_and(|t| !t.bytes.is_empty()))
            .collect();
        if !host_layers.is_empty() {
            return Err(grim_core::error::Error::Backend(format!(
                "inkling2 graph: {} layers have host-resident experts (not capturable): {:?}; \
                 free VRAM (zombie processes?) and reload",
                host_layers.len(),
                host_layers
            )));
        }
        Ok(ord as usize)
    }

    /// Move session slots into the graph state (adopt). KV arenas keep their
    /// own stable device buffers; ensure capacity covers the whole graph ctx
    /// so sliding-window compaction can never trigger mid-replay.
    pub fn inkling2_attach_graph(
        &self,
        session: &mut dyn SessionT,
        kv_cap: usize,
    ) -> std::result::Result<(), grim_core::error::Error> {
        use grim_tensor::CoreTensorOps;
        let ord = self.capture_preconditions()?;
        // `ps_dev` is computed dynamically inside the capture bracket via
        // `inkling2_pos_scale_from_scalars(active_sptr, seq, alpha, n_floor)`,
        // so graph replay is exact at positions past `log_scaling_n_floor`.
        // VRAM precondition: segmented capture allocates one 256 MiB step
        // scratch arena per unique device and every arena must already cover
        // the whole graph context (no compaction mid-replay). Check it here,
        // once, with numbers — a mid-capture OOM surfaces as an opaque HIP
        // error inside the bracket, which is unfixable at that point.
        {
            let mut devs = capture_layer_devices(&self.cfg, ord);
            devs.dedup();
            for d in devs {
                let (free_b, _q, total_b) = grim_backend_rocm::vram_info_detailed(d);
                if total_b == 0 {
                    continue;
                }
                // 256 MiB step scratch + 64 MiB slack. That is the REAL
                // requirement: every other graph buffer (KV arenas, weights,
                // scalars) is already resident when attach runs. The 1 GiB
                // reserve this used to carry was sized for a MoE bank fault that
                // turned out to be the non-captured `copy_via_route` (now fixed),
                // and it refused attach on cards that capture cleanly.
                let need = (crate::decode_graph::inkling2_step_scratch_bytes() + (64 * 1024 * 1024)) as u64;
                if free_b < need {
                    return Err(grim_core::error::Error::Backend(format!(
                        "inkling2 attach: GPU{d} has {} MiB free, capture needs {} MiB \
                         (256 MiB step scratch + 64 MiB slack for ctx {kv_cap})",
                        free_b / (1024 * 1024),
                        need / (1024 * 1024)
                    )));
                }
            }
        }
        let total = self.total_slots();
        let (ls, le, np) = (
            self.cfg.loop_layer_index_start,
            self.cfg.loop_layer_index_end,
            self.cfg.loop_num_passes,
        );
        let _ = (ls, le, np);
        if session
            .model_state()
            .and_then(|st| st.downcast_ref::<Inkling2LoopState>())
            .is_none()
        {
            session.set_model_state(Box::new(Inkling2LoopState::new(total)));
        }
        let state = session
            .model_state_mut()
            .and_then(|st| st.downcast_mut::<Inkling2LoopState>())
            .ok_or_else(|| grim_core::error::Error::Backend("inkling2 attach: no model state".into()))?;
        let mut slots = std::mem::take(&mut state.slots);
        if slots.len() != total {
            slots = (0..total).map(|_| Inkling2LoopSlotState::default()).collect();
        }
        let devices = capture_layer_devices(&self.cfg, ord);
        self.seed_slots_to_devices(&mut slots, &devices, kv_cap)?;
        // No compaction may fire mid-replay: every arena must already cover
        // the whole graph context.
        for (slot_i, slot) in slots.iter().enumerate() {
            if let Some(arena) = slot.gpu_kv.as_ref() {
                let (ls, le, np) = (
                    self.cfg.loop_layer_index_start,
                    self.cfg.loop_layer_index_end,
                    self.cfg.loop_num_passes,
                );
                let loop_len = le.saturating_sub(ls);
                let phys_layer = if slot_i < ls || loop_len == 0 {
                    slot_i
                } else if slot_i < ls + loop_len * np {
                    ls + ((slot_i - ls) % loop_len)
                } else {
                    le + (slot_i - ls - loop_len * np)
                };
                let is_full = self
                    .layers
                    .get(phys_layer)
                    .map(|l| l.is_full)
                    .unwrap_or(false);
                let slot_cap = if is_full {
                    kv_cap
                } else {
                    kv_cap.min(self.cfg.sliding_window_size.max(1024) + 64)
                };
                if arena.cap < slot_cap {
                    return Err(grim_core::error::Error::Backend(format!(
                        "inkling2 attach: slot {slot_i} arena cap {} < required cap {slot_cap}",
                        arena.cap
                    )));
                }
            }
        }
        // Per-device scalars mirrors for the devlen attention kernels.
        let mut scalars_devs: Vec<Box<dyn grim_tensor::BackendStorage>> = Vec::new();
        for (dev, ptr_atomic) in self.graph_scalars_ptrs.iter().enumerate() {
            let dev_rocm = grim_backend_rocm::RocmDevice::shared(dev);
            let mirror = dev_rocm
                .zeros(&Shape::new(vec![3]), grim_tensor::DType::F32)
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
            // The zero fill must be VISIBLE before the first captured launch:
            // the devlen kernel reads this pair as (kv_len, cache_offset), and
            // an unlanded write leaves recycled pool contents there (observed
            // as kv_len=9.8e8 → out-of-bounds K read → GPU page fault).
            dev_rocm
                .synchronize();
            ptr_atomic.store(
                grim_tensor::BackendStorage::device_ptr(mirror.as_ref()).unwrap_or(0),
                std::sync::atomic::Ordering::Release,
            );
            scalars_devs.push(mirror);
        }
        // Every mirror stays owned by the graph state: the earlier version kept
        // only device 0's box and dropped device 1's, so `graph_scalars_ptrs[1]`
        // dangled into a recycled pool block and the devlen kernel read a
        // garbage kv_len (9.8e8) → out-of-bounds K read → GPU page fault.
        self.graph_state.lock().unwrap().replace(Inkling2GraphState {
            slots,
            scalars_devs,
            state_snapshot: None,
            pending_restore: false,
            mtp_taps_dev: (0..self.mtp_tap_layers().len())
                .map(|_| None)
                .collect(),
            mtp_tap0_in_dev: None,
            ring_snap_dev: Vec::new(),
            ring_snap_lens: Vec::new(),
            pre_replay_lens: Vec::new(),
            last_replay_rows: 0,
            dbg: if std::env::var_os("GRIM_INKLING2_GRAPH_DBG").is_some() {
                let mut banks: Vec<Option<std::sync::Arc<grim_backend_rocm::RocmStorage>>> =
                    vec![None; 2];
                for d in capture_layer_devices(&self.cfg, ord) {
                    if banks[d].is_some() {
                        continue;
                    }
                    banks[d] = Some(std::sync::Arc::new(
                        grim_backend_rocm::RocmStorage::alloc_gpu(
                            // One row set PER APPLICATION: each app writes
                            // seq*hidden, so the old [total+4, hidden] sizing
                            // overflowed past app ~6 at seq=8.
                            &Shape::new(
                                vec![(total + 12) * INKLING2_DBG_SEQ_CAP, self.cfg.hidden_size],
                            ),
                            grim_tensor::DType::F32,
                            &grim_backend_rocm::RocmDevice::shared(d).allocator_handle(),
                            d,
                        )
                        .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?,
                    ));
                }
                Some(banks)
            } else {
                None
            },
            ordinal: ord,
        });
        Ok(())
    }

    /// Move slots back into the session (capture abandoned or finished).
    pub fn inkling2_return_graph(&self, session: &mut dyn SessionT) {
        for p in &self.graph_scalars_ptrs {
            p.store(0, std::sync::atomic::Ordering::Release);
        }
        let gs = self.graph_state.lock().unwrap().take();
        let Some(gs) = gs else { return };
        if session
            .model_state()
            .and_then(|st| st.downcast_ref::<Inkling2LoopState>())
            .is_none()
        {
            session.set_model_state(Box::new(Inkling2LoopState::new(gs.slots.len())));
        }
        if let Some(state) = session
            .model_state_mut()
            .and_then(|st| st.downcast_mut::<Inkling2LoopState>())
        {
            state.slots = gs.slots;
        }
    }

    /// Device-side ordered peer copy for eager/warmup segment crossings.
    /// The event-fenced `hipMemcpyPeerAsync` variant was measured racy on this
    /// ROCm stack (1 greedy divergence in 24 paired runs, `f2f2a200...`), so
    /// only the double-`synchronize` producer/consumer drain remains.
    fn ordered_cross_copy(
        &self,
        src: &grim_backend_rocm::RocmStorage,
        dst: &grim_backend_rocm::RocmStorage,
        src_ord: usize,
        dst_ord: usize,
    ) -> std::result::Result<(), grim_core::error::Error> {
        let producer = grim_backend_rocm::RocmDevice::shared(src_ord);
        let consumer = grim_backend_rocm::RocmDevice::shared(dst_ord);
        let bytes = src.bytes().min(dst.bytes());
        let sp = src.device_ptr_u64().unwrap_or(0) as *const std::ffi::c_void;
        let dp = dst.device_ptr_u64().unwrap_or(0) as *mut std::ffi::c_void;
        if sp.is_null() || dp.is_null() {
            return Err(grim_core::error::Error::Backend(
                "crossing: null peer copy pointer".into(),
            ));
        }
        producer.synchronize();
        let _cg = grim_backend_rocm::device::util::DeviceGuard::set(dst_ord as i32);
        consumer
            .copy_via_route(src_ord as i32, dst_ord as i32, sp, dp, bytes)
            .map_err(|e| grim_core::error::Error::Backend(format!("crossing: {e}")))?;
        consumer.synchronize();
        Ok(())
    }

    /// Cross one segment boundary inside a captured decode step. Writes the
    /// producer-side activation + block-state handoff buffers, advances the
    /// capture segment (or does ordered copies during warmups), and returns
    /// consumer-side views plus the consumer device for the next slot walk.
    #[allow(clippy::too_many_arguments)]
    fn inkling2_cross_segment(
        &self,
        graph: &mut grim_backend_rocm::decode_graph_buffers::DecodeGraph,
        si: usize,
        x_dev: &dyn grim_tensor::BackendStorage,
        block_states: &dyn grim_tensor::BackendStorage,
        row_bytes: usize,
        max_blocks: usize,
        hidden: usize,
    ) -> std::result::Result<
        (
            Box<dyn grim_tensor::BackendStorage>,
            Box<dyn grim_tensor::BackendStorage>,
            std::sync::Arc<grim_backend_rocm::RocmDevice>,
            usize,
        ),
        grim_core::error::Error,
    > {
        use grim_tensor::{CoreTensorOps, MemoryOps};
        let next_start = graph.segments[si + 1].layers.start;
        let dst_dev = graph.segments[si + 1].device;
        let bout = &graph.buffers.boundary_out[si];
        let producer = grim_backend_rocm::RocmDevice::shared(graph.segments[si].device);
        producer
            .copy_bytes_into(bout, 0, x_dev, 0, row_bytes)
            .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
        if let Some(extra) = graph.boundary_extra.get(si).and_then(|v| v.first()) {
            producer
                .copy_bytes_into(extra.src.as_ref(), 0, block_states, 0, max_blocks * row_bytes)
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
        }
        if graph.capturing {
            graph.end_capture_segment(si)?;
            graph.begin_capture_segment(si + 1)?;
            if !self.arm_capture_scratch(dst_dev) {
                return Err(grim_core::error::Error::Backend(
                    "inkling2 capture: missing segment scratch arena".into(),
                ));
            }
        } else {
            // Warmup executes: use the same sync-ordered peer copy as eager
            // (the event/staging variant measured racy in this path).
            self.ordered_cross_copy(
                bout,
                &graph.buffers.layer_input[next_start],
                graph.segments[si].device,
                graph.segments[si + 1].device,
            )?;
            if let Some(extra) = graph.boundary_extra.get(si).and_then(|v| v.first()) {
                self.ordered_cross_copy(
                    extra.src.as_ref(),
                    extra.dst.as_ref(),
                    graph.segments[si].device,
                    graph.segments[si + 1].device,
                )?;
            }
        }
        // Consumer-side buffers are REAL carved RocmStorage (backend launchers
        // downcast to RocmStorage; views are rejected). Record the D2D copies
        // from the graph-owned handoff buffers on the consumer device; during
        // replay replay_chain fills the handoff buffers before this segment's
        // graph launches, so these copies see the new values.
        let consumer = grim_backend_rocm::RocmDevice::shared(dst_dev);
        let seq = row_bytes / (hidden * 4);
        let x_next = consumer
            .zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)
            .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
        consumer
            .copy_bytes_into(x_next.as_ref(), 0, &graph.buffers.layer_input[next_start], 0, row_bytes)
            .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
        let b_next = consumer
            .zeros(&Shape::new(vec![max_blocks, seq, hidden]), grim_tensor::DType::F32)
            .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
        if let Some(extra) = graph.boundary_extra.get(si).and_then(|v| v.first()) {
            consumer
                .copy_bytes_into(b_next.as_ref(), 0, extra.dst.as_ref(), 0, max_blocks * row_bytes)
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
        }
        Ok((x_next, b_next, consumer, dst_dev))
    }

    /// The captured decode step (seq=1). Called by `DecodeGraphModel::
    /// forward_capture` under the driver's capture bracket (kernels are
    /// RECORDED, not executed, when `graph.capturing`; the driver's warmup
    /// calls run with `capturing=false` and must restore state afterwards).
    /// `warmup_snapshot` is Some for driver warmups: arena lens + sconv ring
    /// contents are snapshotted before and restored after each warmup call.
    pub fn inkling2_forward_capture_step(
        &self,
        graph: &mut grim_backend_rocm::decode_graph_buffers::DecodeGraph,
        token_id: u32,
        warmup: bool,
    ) -> std::result::Result<(), grim_core::error::Error> {
        self.inkling2_forward_capture_step_n(graph, &[token_id][..], warmup)
    }

    /// seq=N variant of the captured decode step (MTP verify batch: the anchor
    /// plus N-1 drafted rows). Same walk with seq-wide buffers and per-row
    /// positions; the graph must be created with `batch = tokens.len()` so
    /// `token_ids_dev` / `head_output` / boundary extras are seq-sized.
    pub fn inkling2_forward_capture_step_n(
        &self,
        graph: &mut grim_backend_rocm::decode_graph_buffers::DecodeGraph,
        tokens: &[u32],
        warmup: bool,
    ) -> std::result::Result<(), grim_core::error::Error> {
        let seq = tokens.len().max(1);
        use grim_tensor::{CoreTensorOps, MemoryOps};
        let mut ord = self
            .capture_preconditions()
            .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
        let mut rocm0 = grim_backend_rocm::RocmDevice::shared(ord);
        let hidden = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let _capturing = graph.capturing;

        // Take the graph state out for the duration of the step.
        let mut gs_guard = self.graph_state.lock().unwrap();
        let gs = gs_guard
            .as_mut()
            .ok_or_else(|| grim_tensor::error::Error::Backend("inkling2 capture: not attached".into()))?;

        // Drift probe (GRIM_MTP_DEBUG): per-walk entry state of slot 0, so
        // warmup1 vs warmup2 (same S0 in principle) can be diffed on the
        // fields the snapshot does NOT cover.
        if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
            static WALK_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let n = WALK_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if let Some(s) = gs.slots.first() {
                let ring_d = s
                    .k_sconv_dev
                    .as_ref()
                    .and_then(|b| grim_tensor::BackendStorage::to_cpu_vec_f32(b.as_ref()).ok())
                    .map(|v| {
                        let n: f64 = v.iter().take(64).map(|&x| (x as f64) * (x as f64)).sum();
                        format!("{n:.6e}")
                    })
                    .unwrap_or_else(|| "none".into());
                eprintln!(
                    "[walk{n}] slot0: k_len={} v_len={} kv_len={:?} pos_cache={} k8v4={} ring_k0={ring_d}",
                    s.k_sconv_len,
                    s.v_sconv_len,
                    s.gpu_kv.as_ref().map(|a| a.len),
                    s.pos_cache.len(),
                    s.k8v4_cache.len(),
                );
            }
        }

        // Warmup snapshot: sconv ring contents (D2H). The warmups EXECUTE
        // (capture brackets only record), so ring taps are undone after each
        // warmup below. Ring taps poison the first replayed tokens if left
        // shifted by warmup garbage, so this restore is exactness-critical,
        // not cosmetic.
        //
        // The capture walk executes for real too (it advances the rings one K-1
        // step out of phase with the reference). It cannot snapshot or restore
        // inside the bracket — a blocking D2H/H2D there INVALIDATES the capture
        // (hipErrorStreamCaptureInvalidated) — so the warmup snapshot is kept in
        // the graph state and re-applied before the first replay, outside any
        // bracket.
        let mut lens_snap: Vec<(usize, usize, usize, usize, usize, usize)> = Vec::new();
        let mut rings_snap: Vec<(usize, usize, Vec<f32>)> = Vec::new();
        if warmup {
            for (i, slot) in gs.slots.iter().enumerate() {
                lens_snap.push((
                    i,
                    slot.k_sconv_len,
                    slot.v_sconv_len,
                    slot.attn_sconv_len,
                    slot.mlp_sconv_len,
                    // The KV arena length is part of the walk's live position
                    // (live_pos derives from it): without restoring it, warmup
                    // 2 runs at pos+seq and the walk accumulates off-frontier
                    // KV rows (measured: 21 -> 23 -> 25 across warmups).
                    slot.gpu_kv.as_ref().map(|a| a.len).unwrap_or(0),
                ));
                for (key, buf) in [
                    (0usize, slot.k_sconv_dev.as_ref()),
                    (1, slot.v_sconv_dev.as_ref()),
                    (2, slot.attn_sconv_dev.as_ref()),
                    (3, slot.mlp_sconv_dev.as_ref()),
                ] {
                    if let Some(b) = buf {
                        let hist = b.shape().dims().first().copied().unwrap_or(0);
                        let dim = b.shape().dims().get(1).copied().unwrap_or(0);
                        if hist * dim == 0 {
                            continue;
                        }
                        if let Ok(v) = b.to_cpu_vec_f32() {
                            rings_snap.push((i, key, v));
                        }
                    }
                }
            }
            gs.state_snapshot = Some((lens_snap.clone(), rings_snap.clone()));
        }

        // Pre-allocate the MTP tap buffers (and the debug tap-0 input) BEFORE
        // the capture-scratch carve is armed. The carve is a bump arena reset
        // by every `capture_scratch_arm`, so a buffer carved during walk N is
        // re-handed to walk N+1's temporaries: the recorded in-graph tap copy
        // then reads/writes recycled memory. Measured (2026-12-23/24): replay
        // tap-0 held data matching NO application row while the debug-bank
        // copy from the same source replayed bitwise - the bank is allocated
        // at attach time from the normal allocator, so the tap buffers must
        // take the same route. Loop-segment taps escaped because the carve is
        // armed for the base ordinal only.
        {
            let targets = self.mtp_tap_layers();
            let per_app = capture_layer_devices(&self.cfg, ord);
            for (ti, slot_idx) in targets.iter().enumerate() {
                let want_ord = per_app.get(*slot_idx).copied().unwrap_or(ord);
                let need = match gs.mtp_taps_dev.get(ti).and_then(|t| t.as_ref()) {
                    Some((o, b)) => *o != want_ord || b.shape().elem_count() < seq * hidden,
                    None => true,
                };
                if need {
                    match grim_backend_rocm::RocmDevice::shared(want_ord).zeros(
                        &Shape::new(vec![seq, hidden]),
                        grim_tensor::DType::F32,
                    ) {
                        Ok(b) => {
                            if ti >= gs.mtp_taps_dev.len() {
                                gs.mtp_taps_dev.resize_with(ti + 1, || None);
                            }
                            gs.mtp_taps_dev[ti] = Some((want_ord, b));
                        }
                        Err(_) => {}
                    }
                }
            }
            if std::env::var_os("GRIM_MTP_DEBUG").is_some()
                && targets.first().copied().is_some()
            {
                let t0 = targets[0].saturating_sub(1);
                let want_ord = per_app.get(t0).copied().unwrap_or(ord);
                let need = match gs.mtp_tap0_in_dev.as_ref() {
                    Some((o, b)) => *o != want_ord || b.shape().elem_count() < seq * hidden,
                    None => true,
                };
                if need {
                    if let Ok(b) = grim_backend_rocm::RocmDevice::shared(want_ord).zeros(
                        &Shape::new(vec![seq, hidden]),
                        grim_tensor::DType::F32,
                    ) {
                        gs.mtp_tap0_in_dev = Some((want_ord, b));
                    }
                }
            }
        }

        if !self.arm_capture_scratch(ord) {
            grim_backend_rocm::capture_scratch_disarm();
            return Err(grim_core::error::Error::Backend(
                "inkling2 capture: no scratch arena for base device".into(),
            ));
        }

        // Stage the token + gather the embedding row (device-index gather).
        // Inside the capture bracket an async H2D from host memory is illegal
        // (HIP 906); the recorded gather reads token_ids_dev, which replay
        // stages before graph launch. Warmups (executed) stage normally.
        if !graph.capturing {
            if let Err(e) = grim_backend_rocm::decode_graph_buffers::write_embeddings_to_buffer_batch(
                &rocm0,
                &graph.buffers.token_ids_dev,
                tokens,
            ) {
                grim_backend_rocm::capture_scratch_disarm();
                return Err(grim_core::error::Error::Backend(e.to_string()));
            }
        }
        let emb_w = inkling2_rocm_storage(self.embed.weight.storage().as_ref())
            .ok_or_else(|| grim_tensor::error::Error::Backend("inkling2 capture: embed not ROCm".into()))?;
        let emb_row = grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::new(vec![seq, hidden]),
            grim_tensor::DType::F32,
            &rocm0.allocator_handle(),
            ord,
        )
        .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
        let idx_shape = Shape::new(vec![1]);
        let _ = idx_shape;
        {
            let gathered = rocm0
                .launch_embedding_gather_dev_idx(
                    &emb_w,
                    &emb_row,
                    &graph.buffers.token_ids_dev,
                    hidden,
                    // `total` is the element count (seq * hidden): the gather
                    // fills the whole [seq, hidden] block from token_ids_dev.
                    seq * hidden,
                )
                .map_err(|e| {
                    grim_backend_rocm::capture_scratch_disarm();
                    grim_core::error::Error::Backend(e.to_string())
                })?;
            let _ = gathered;
        }
        let (mut x_dev, _) = rocm0
            .inkling2_rmsnorm(&emb_row, self.embed_norm_dev.as_deref(), seq, hidden, eps)
            .map_err(|e| {
                grim_backend_rocm::capture_scratch_disarm();
                grim_core::error::Error::Backend(e.to_string())
            })?;
        // Per-application walk (same order as forward_rocm; seq=1).
        let mut slot_idx = 0usize;
        let mut n_blocks = 0usize;
        let max_blocks = (self.cfg.num_hidden_layers / self.cfg.n_layers_per_attn_res_block) + 4;
        let mut block_states = rocm0
            .zeros(&Shape::new(vec![max_blocks, seq, hidden]), grim_tensor::DType::F32)
            .map_err(|e| {
                grim_backend_rocm::capture_scratch_disarm();
                grim_core::error::Error::Backend(e.to_string())
            })?;
        let row_bytes = seq * hidden * 4;
        // The live position is the number of rows already in the adopted KV
        // arenas, NOT whatever the driver last wrote into `current_pos`: the
        // driver only seeds positions immediately before capture, so warmups
        // run with a stale 0. A stale position makes the warmup append its
        // token's K/V over row 0 and poisons the whole prefill context (and
        // the devlen attention then attends one row instead of the prefix).
        let live_pos: u32 = gs
            .slots
            .iter()
            .filter_map(|s| s.gpu_kv.as_ref().map(|a| a.len))
            .min()
            .unwrap_or(graph.buffers.current_pos as usize)
            as u32;
        // Warmups run with graph.capturing=false but must still supply a valid
        // position (tau = 1.0 for pos < log_scaling_n_floor; the captured
        // bracket itself drops ps_dev entirely).
        let step_positions: Vec<u32> = (live_pos..live_pos + seq as u32).collect();
        // The devlen attention reads kv_len/cache_offset from the device
        // scalars mirror at execution time. Warmup walks execute for real
        // outside any capture bracket, so stage this step's position; the
        // capture walk reuses it (the mirror is only rewritten per replay) —
        // a zeroed/foreign value would make the kernel loop to a garbage
        // length and read out of bounds. The staged H2D is a synchronous
        // pinned copy, which is illegal inside a capture bracket, hence the
        // `!graph.capturing` guard.
        if warmup || !graph.capturing {
            self.inkling2_write_scalars_for_pos(gs, live_pos, seq)
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
        }
        let dbg_arc = gs.dbg.clone();
        let dbg_arc_len = self.total_slots();
        let dbg_row = seq * hidden * 4;
        // MTP tap targets + lazily-allocated per-target device buffers. The
        // copies are D2D (capture-legal); the D2H happens per replay outside
        // the bracket. Rebind via std::mem::take to appease the borrow while
        // `gs` is mutably borrowed by the walk.
        let mtp_tap_targets: Vec<usize> = self.mtp_tap_layers();
        let mut mtp_taps_dev = std::mem::take(&mut gs.mtp_taps_dev);
        let mut ring_snap_dev: Vec<Option<(usize, Box<dyn grim_tensor::BackendStorage>)>> =
            std::mem::take(&mut gs.ring_snap_dev);
        let mut ring_snap_lens: Vec<(usize, usize, usize, usize)> = std::mem::take(&mut gs.ring_snap_lens);
        let capture_mtp_tap = |slot_idx: usize,
                                   x: &dyn grim_tensor::BackendStorage,
                                   rocm: &grim_backend_rocm::RocmDevice,
                                   taps: &mut Vec<Option<(usize, Box<dyn grim_tensor::BackendStorage>)>>| {
            let Some(ti) = mtp_tap_targets.iter().position(|&t| t == slot_idx) else {
                return;
            };
            let bytes = seq * hidden * 4;
            if ti >= taps.len() {
                return;
            }
            let need_alloc = match taps[ti].as_ref() {
                Some((ord, b)) => *ord != rocm.ordinal() || b.shape().elem_count() < seq * hidden,
                None => true,
            };
            if need_alloc {
                match rocm.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32) {
                    Ok(b) => taps[ti] = Some((rocm.ordinal(), b)),
                    Err(_) => return,
                }
            }
            if let Some((_, b)) = taps[ti].as_ref() {
                if ti == 0 && std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                    eprintln!(
                        "[tap-cap] ti=0 slot={slot_idx} x_ptr={:?} b_ptr={:?} bytes={bytes}",
                        x.device_ptr(),
                        b.device_ptr()
                    );
                }
                let _ = rocm.copy_bytes_into(b.as_ref(), 0, x, 0, bytes);
            }
        };
        let step_inner = |graph: &mut grim_backend_rocm::decode_graph_buffers::DecodeGraph| -> grim_tensor::error::Result<Box<dyn grim_tensor::BackendStorage>> {
            // Make the debug banks available to run_layer_gpu for sub-stage taps.
            let _dbg_scope = DbgBankScope::enter(dbg_arc.clone());
            // Debug tap: record each application's residual (D2D only, so the
            // copies are capturable and show the replayed graph's own outputs).
            let mut dbg_app = 0usize;
            let mut tap = |rocm: &std::sync::Arc<grim_backend_rocm::RocmDevice>, ord: usize, x: &dyn grim_tensor::BackendStorage| {
                if let Some(banks) = dbg_arc.as_ref() {
                    if let Some(Some(dbg)) = banks.get(ord) {
                        let _ = rocm.copy_bytes_into(dbg.as_ref(), dbg_app * dbg_row, x, 0, dbg_row);
                    }
                }
                dbg_app += 1;
            };
            let loop_start = self.cfg.loop_layer_index_start;
            let loop_end = self.cfg.loop_layer_index_end;

            // Per-replay ring snapshots: D2D copies recorded in the graph so
            // every replay snapshots its pre-step ring state (rollback source).
            // When Lever D (`sconv_batch_rb_enabled()`) + Lever F
            // (`graph_zero_copy_v2_enabled()`) are both on, every sconv kernel
            // fuses its own snapshot into `SconvRollbackBuf`, so the 192
            // wholesale copies (384 FILL+COPY dispatches / 1.57 ms/step) are dead.
            let slots_n = gs.slots.len();
            ring_snap_dev.clear();
            ring_snap_lens.clear();
            let skip_legacy_ring_snap = graph_zero_copy_v2_enabled() && sconv_batch_rb_enabled();
            if !skip_legacy_ring_snap {
                for (si, slot) in gs.slots.iter_mut().enumerate() {
                    for (k, ring) in [
                        slot.k_sconv_dev.as_ref(),
                        slot.v_sconv_dev.as_ref(),
                        slot.attn_sconv_dev.as_ref(),
                        slot.mlp_sconv_dev.as_ref(),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let Some(r) = ring else { continue };
                        let dims = grim_tensor::BackendStorage::shape(r.as_ref()).dims().to_vec();
                        let elems: usize = dims.iter().product::<usize>();
                        if elems == 0 {
                            continue;
                        }
                        let ord_i = slot.capture_ord.unwrap_or(ord);
                        let idx = si * 4 + k;
                        if ring_snap_dev.len() <= idx {
                            ring_snap_dev.resize_with(idx + 1, || None);
                        }
                        if ring_snap_dev[idx].is_none()
                            || ring_snap_dev[idx].as_ref().map(|(o, _)| *o) != Some(ord_i)
                        {
                            if let Ok(snap) =
                                grim_backend_rocm::RocmDevice::shared(ord_i)
                                    .zeros(&Shape::new(dims.to_vec()), grim_tensor::DType::F32)
                            {
                                ring_snap_dev[idx] = Some((ord_i, snap));
                            }
                        }
                        if let Some((o, snap)) = ring_snap_dev[idx].as_ref() {
                            let _ = grim_backend_rocm::RocmDevice::shared(*o).copy_bytes_into(
                                snap.as_ref(), 0, r.as_ref(), 0, elems * 4,
                            );
                        }
                    }
                    ring_snap_lens.push((
                        slot.k_sconv_len,
                        slot.v_sconv_len,
                        slot.attn_sconv_len,
                        slot.mlp_sconv_len,
                    ));
                }
            }
            let _ = slots_n;

            // Pre-loop layers 0..loop_start
            let _dp = DumpPassScope::enter(0);
            let mut tap0_ptrs: Option<(u64, u64)> = None;
            for i in 0..loop_start {
                // Debug: capture the tap-0 layer's INPUT (its predecessor's
                // output) at the same walk position, to compare warmup vs
                // replay.
                if std::env::var_os("GRIM_MTP_DEBUG").is_some()
                    && mtp_tap_targets.first().copied() == Some(slot_idx + 1)
                {
                    let need = match gs.mtp_tap0_in_dev.as_ref() {
                        Some((ord, b)) => {
                            *ord != rocm0.ordinal() || b.shape().elem_count() < seq * hidden
                        }
                        None => true,
                    };
                    if need {
                        if let Ok(b) = rocm0.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)
                        {
                            gs.mtp_tap0_in_dev = Some((rocm0.ordinal(), b));
                        }
                    }
                    if let Some((_, b)) = gs.mtp_tap0_in_dev.as_ref() {
                        let _ = rocm0.copy_bytes_into(
                            b.as_ref(),
                            0,
                            x_dev.as_ref(),
                            0,
                            seq * hidden * 4,
                        );
                    }
                }
                let (nx, nb) = self.run_layer_gpu(
                    &rocm0, ord, i, x_dev.as_ref(), block_states.as_ref(), n_blocks,
                    seq, &step_positions, None, &mut gs.slots[slot_idx],
                )?;
                slot_idx += 1;
                x_dev = nx;
                n_blocks = nb;
                capture_mtp_tap(slot_idx, x_dev.as_ref(), &rocm0, &mut mtp_taps_dev);
                if std::env::var_os("GRIM_MTP_DEBUG").is_some()
                    && Some(slot_idx) == mtp_tap_targets.first().copied()
                {
                    if let Some((_, b)) = mtp_taps_dev.first().and_then(|t| t.as_ref()) {
                        if let (Some(sp), Some(dp)) = (x_dev.device_ptr(), b.device_ptr()) {
                            tap0_ptrs = Some((sp, dp));
                        }
                    }
                }
                tap(&rocm0, ord, x_dev.as_ref());
            }
            // Delayed duplicate copy for tap 0 (debug): re-copy the same
            // source into the same destination at the END of the pre-loop.
            // If the delayed copy is the correct one after replay, the
            // captured copy's ordering relative to the pre-loop handoff is
            // what corrupts tap 0.
            if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                if let Some((sp, dp)) = tap0_ptrs {
                    let bytes = seq * hidden * 4;
                    unsafe {
                        let _ = grim_backend_rocm::hipMemcpyAsync(
                            dp as *mut std::ffi::c_void,
                            sp as *const std::ffi::c_void,
                            bytes,
                            grim_backend_rocm::HipMemcpyKind::DeviceToDevice,
                            rocm0.active_stream().cast(),
                        );
                    }
                }
            }

            // Segment crossing 1: pre-loop -> loop passes. When loop_on_primary is active,
            // both pre-loop and loop passes stay on segment 0 (rocm:0) and crossings happen
            // around the spilled post-loop layers instead.
            let (pre_hidden, pre_blocks, n_pre_blocks);
            if graph.segments.len() > 1 && !loop_on_primary_enabled() {
                let (nx, nb, next_rocm, next_ord) = self.inkling2_cross_segment(
                    graph, 0, x_dev.as_ref(), block_states.as_ref(), row_bytes, max_blocks, hidden,
                ).map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                x_dev = nx;
                block_states = nb;
                rocm0 = next_rocm;
                ord = next_ord;
                if let Some(banks) = dbg_arc.as_ref() {
                    if let Some(Some(dbg)) = banks.get(ord) {
                        let _ = rocm0.copy_bytes_into(
                            dbg.as_ref(),
                            dbg_arc_len * dbg_row,
                            x_dev.as_ref(), 0, dbg_row,
                        );
                        // First block-state row of the handoff: this is the
                        // tensor the activation boundary does NOT carry.
                        let _ = rocm0.copy_bytes_into(
                            dbg.as_ref(),
                            (dbg_arc_len + 2) * dbg_row,
                            block_states.as_ref(), 0, dbg_row,
                        );
                    }
                }
                // Rebuild the pre-loop snapshots on the consumer device from
                // the handed-off state (no cross-device traffic in the bracket).
                pre_hidden = if graph_zero_copy_v2_enabled() {
                    alloc_f32_fast(&rocm0, &Shape::new(vec![seq, hidden]))?
                } else {
                    rocm0.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?
                };
                rocm0.copy_bytes_into(pre_hidden.as_ref(), 0, x_dev.as_ref(), 0, row_bytes)?;
                if std::env::var_os("GRIM_PASS_PROBE").is_some() && !rocm0.is_capturing() {
                    if let Some(Some(dbg)) = dbg_arc.as_ref().and_then(|b| b.get(ord)) {
                        let _ = rocm0.copy_bytes_into(
                            dbg.as_ref(),
                            (dbg_arc_len + 7) * dbg_row,
                            pre_hidden.as_ref(),
                            0,
                            hidden * 4,
                        );
                    }
                }
                pre_blocks = if graph_zero_copy_v2_enabled() {
                    alloc_f32_fast(&rocm0, &Shape::new(vec![max_blocks, seq, hidden]))?
                } else {
                    rocm0.zeros(&Shape::new(vec![max_blocks, seq, hidden]), grim_tensor::DType::F32)?
                };
                n_pre_blocks = n_blocks;
                if n_pre_blocks > 0 {
                    rocm0.copy_bytes_into(pre_blocks.as_ref(), 0, block_states.as_ref(), 0, n_pre_blocks * row_bytes)?;
                }
            } else {
                pre_hidden = if graph_zero_copy_v2_enabled() {
                    alloc_f32_fast(&rocm0, &Shape::new(vec![seq, hidden]))?
                } else {
                    rocm0.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?
                };
                rocm0.copy_bytes_into(pre_hidden.as_ref(), 0, x_dev.as_ref(), 0, row_bytes)?;
                if std::env::var_os("GRIM_PASS_PROBE").is_some() && !rocm0.is_capturing() {
                    if let Some(Some(dbg)) = dbg_arc.as_ref().and_then(|b| b.get(ord)) {
                        let _ = rocm0.copy_bytes_into(
                            dbg.as_ref(),
                            (dbg_arc_len + 7) * dbg_row,
                            pre_hidden.as_ref(),
                            0,
                            hidden * 4,
                        );
                    }
                }
                pre_blocks = if graph_zero_copy_v2_enabled() {
                    alloc_f32_fast(&rocm0, &Shape::new(vec![max_blocks, seq, hidden]))?
                } else {
                    rocm0.zeros(&Shape::new(vec![max_blocks, seq, hidden]), grim_tensor::DType::F32)?
                };
                n_pre_blocks = n_blocks;
                if n_blocks > 0 {
                    rocm0.copy_bytes_into(pre_blocks.as_ref(), 0, block_states.as_ref(), 0, n_blocks * row_bytes)?;
                }
            }

            // Loop pass 1 (no message gates)
            let _dp = DumpPassScope::enter(1);
            for i in loop_start..loop_end {
                let (nx, nb) = self.run_layer_gpu(
                    &rocm0, ord, i, x_dev.as_ref(), block_states.as_ref(), n_blocks,
                    seq, &step_positions, None, &mut gs.slots[slot_idx],
                )?;
                slot_idx += 1;
                x_dev = nx;
                n_blocks = nb;
                capture_mtp_tap(slot_idx, x_dev.as_ref(), &rocm0, &mut mtp_taps_dev);
                tap(&rocm0, ord, x_dev.as_ref());
            }

            // Loop passes 2..N (message-gated, mirrors forward_rocm exactly)
            let msg_blocks = if graph_zero_copy_v2_enabled() {
                alloc_f32_fast(&rocm0, &Shape::new(vec![max_blocks, seq, hidden]))?
            } else {
                rocm0.zeros(&Shape::new(vec![max_blocks, seq, hidden]), grim_tensor::DType::F32)?
            };
            for _pass in 1..self.cfg.loop_num_passes {
                let _dp = DumpPassScope::enter(_pass + 1);
                let msg_drop = n_pre_blocks + 1;
                let n_msg_blocks = n_blocks.saturating_sub(msg_drop);
                if n_msg_blocks > 0 {
                    rocm0.copy_bytes_into(
                        msg_blocks.as_ref(), 0,
                        block_states.as_ref(), msg_drop * row_bytes,
                        n_msg_blocks * row_bytes,
                    )?;
                }
                let prev_hidden = x_dev;
                let no_restore =
                    std::env::var_os("GRIM_INKLING2_NO_PASS_RESTORE").is_some();
                let restore_src = if no_restore { &prev_hidden } else { &pre_hidden };
                let mut cur = if graph_zero_copy_v2_enabled() {
                    alloc_f32_fast(&rocm0, &Shape::new(vec![seq, hidden]))?
                } else {
                    rocm0.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?
                };
                rocm0.copy_bytes_into(cur.as_ref(), 0, restore_src.as_ref(), 0, row_bytes)?;
                if !no_restore && n_pre_blocks > 0 {
                    rocm0.copy_bytes_into(block_states.as_ref(), 0, pre_blocks.as_ref(), 0, n_pre_blocks * row_bytes)?;
                }
                let mut cur_nb = if no_restore { n_blocks } else { n_pre_blocks };
                for (j, li) in (loop_start..loop_end).enumerate() {
                    let use1 = self.capture_placement && ord == 1;
                let mq = if use1 {
                    self.message_queries_dev1.get(j).and_then(|q| q.as_deref())
                } else {
                    self.message_queries_dev[j].as_deref()
                }
                .ok_or_else(|| grim_tensor::error::Error::Backend("message_queries_dev".into()))?;
                    let (m_pooled, _) = rocm0.inkling2_block_attn(
                        if n_msg_blocks > 0 { Some(msg_blocks.as_ref()) } else { None },
                        prev_hidden.as_ref(), mq, n_msg_blocks, 4, seq, hidden, eps,
                    )?;
                    // Message-pooling tap (bank slot 11, q0 row0): the last
                    // batched stage outside the per-row attention wrapper.
                    if let Some(Some(dbg)) = dbg_arc.as_ref().and_then(|b| b.get(ord)) {
                        let _ = rocm0.copy_bytes_into(
                            dbg.as_ref(),
                            (dbg_arc_len + 11) * dbg_row,
                            m_pooled.as_ref(),
                            0,
                            hidden * 4,
                        );
                    }
                    let msgs: [Box<dyn grim_tensor::BackendStorage>; 4] = if graph_zero_copy_v2_enabled() {
                        let parent: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(m_pooled);
                        let sh = Shape::new(vec![seq, hidden]);
                        [
                            Box::new(grim_backend_rocm::RocmStorageView::from_offset(std::sync::Arc::clone(&parent), 0, row_bytes, sh.clone())?),
                            Box::new(grim_backend_rocm::RocmStorageView::from_offset(std::sync::Arc::clone(&parent), row_bytes, row_bytes, sh.clone())?),
                            Box::new(grim_backend_rocm::RocmStorageView::from_offset(std::sync::Arc::clone(&parent), 2 * row_bytes, row_bytes, sh.clone())?),
                            Box::new(grim_backend_rocm::RocmStorageView::from_offset(parent, 3 * row_bytes, row_bytes, sh)?),
                        ]
                    } else {
                        let m0 = rocm0.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
                        let m1 = rocm0.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
                        let m2 = rocm0.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
                        let m3 = rocm0.zeros(&Shape::new(vec![seq, hidden]), grim_tensor::DType::F32)?;
                        rocm0.copy_bytes_into(m0.as_ref(), 0, m_pooled.as_ref(), 0, row_bytes)?;
                        rocm0.copy_bytes_into(m1.as_ref(), 0, m_pooled.as_ref(), row_bytes, row_bytes)?;
                        rocm0.copy_bytes_into(m2.as_ref(), 0, m_pooled.as_ref(), 2 * row_bytes, row_bytes)?;
                        rocm0.copy_bytes_into(m3.as_ref(), 0, m_pooled.as_ref(), 3 * row_bytes, row_bytes)?;
                        [m0, m1, m2, m3]
                    };
                    #[cfg_attr(not(test), allow(unused))]
                    if let Some(dir) = std::env::var("GRIM_INKLING2_SUB_DUMP")
                        .ok()
                        .map(std::path::PathBuf::from)
                        .filter(|_| !rocm0.is_capturing())
                    {
                        use std::sync::atomic::{AtomicUsize, Ordering};
                        static MSG_CALL: AtomicUsize = AtomicUsize::new(0);
                        let c = MSG_CALL.fetch_add(1, Ordering::Relaxed);
                        let _ = std::fs::create_dir_all(&dir);
                        for (k, mt) in msgs.iter().enumerate() {
                            if let Ok(v) = mt.to_cpu_vec_f32() {
                                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                                let _ = std::fs::write(dir.join(format!("msgs_c{c:03}_m{k}.f32")), bytes);
                            }
                        }
                    }
                    let (nx, nb) = self.run_layer_gpu(
                        &rocm0, ord, li, cur.as_ref(), block_states.as_ref(), cur_nb,
                        seq, &step_positions, Some(&msgs), &mut gs.slots[slot_idx],
                    )?;
                    slot_idx += 1;
                    cur = nx;
                    cur_nb = nb;
                    capture_mtp_tap(slot_idx, cur.as_ref(), &rocm0, &mut mtp_taps_dev);
                    tap(&rocm0, ord, cur.as_ref());
                }
                x_dev = cur;
                n_blocks = cur_nb;
            }

            // Segment crossing 2: loop passes -> post-loop/head device.
            if graph.segments.len() > 2 && !loop_on_primary_enabled() {
                let (nx, nb, next_rocm, next_ord) = self.inkling2_cross_segment(
                    graph, 1, x_dev.as_ref(), block_states.as_ref(), row_bytes, max_blocks, hidden,
                ).map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                x_dev = nx;
                block_states = nb;
                rocm0 = next_rocm;
                ord = next_ord;
                if let Some(banks) = dbg_arc.as_ref() {
                    if let Some(Some(dbg)) = banks.get(ord) {
                        let _ = rocm0.copy_bytes_into(
                            dbg.as_ref(),
                            (dbg_arc_len + 1) * dbg_row,
                            x_dev.as_ref(), 0, dbg_row,
                        );
                        let _ = rocm0.copy_bytes_into(
                            dbg.as_ref(),
                            (dbg_arc_len + 3) * dbg_row,
                            block_states.as_ref(), 0, dbg_row,
                        );
                    }
                }
            }

            // Post-loop layers (with loop-on-primary 3-segment crossings when enabled)
            let _dp = DumpPassScope::enter(self.cfg.loop_num_passes + 1);
            let post_layers = self.cfg.num_hidden_layers.saturating_sub(loop_end);
            let spill_n = if loop_on_primary_enabled() && graph.segments.len() > 2 && post_layers >= 2 {
                let kept_tail = post_layers.saturating_sub(tail_spill_count(&self.cfg)).max(1);
                post_layers.saturating_sub(kept_tail)
            } else {
                0
            };
            for i in loop_end..self.cfg.num_hidden_layers {
                if spill_n > 0 && i == loop_end {
                    let (nx, nb, next_rocm, next_ord) = self.inkling2_cross_segment(
                        graph, 0, x_dev.as_ref(), block_states.as_ref(), row_bytes, max_blocks, hidden,
                    ).map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                    x_dev = nx;
                    block_states = nb;
                    rocm0 = next_rocm;
                    ord = next_ord;
                } else if spill_n > 0 && i == loop_end + spill_n {
                    let (nx, nb, next_rocm, next_ord) = self.inkling2_cross_segment(
                        graph, 1, x_dev.as_ref(), block_states.as_ref(), row_bytes, max_blocks, hidden,
                    ).map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
                    x_dev = nx;
                    block_states = nb;
                    rocm0 = next_rocm;
                    ord = next_ord;
                }
                let (nx, nb) = self.run_layer_gpu(
                    &rocm0, ord, i, x_dev.as_ref(), block_states.as_ref(), n_blocks,
                    seq, &step_positions, None, &mut gs.slots[slot_idx],
                )?;
                slot_idx += 1;
                x_dev = nx;
                n_blocks = nb;
                capture_mtp_tap(slot_idx, x_dev.as_ref(), &rocm0, &mut mtp_taps_dev);
                tap(&rocm0, ord, x_dev.as_ref());
            }
            Ok(x_dev)
        };
        let step_result = step_inner(graph);
        let x_final = match step_result {
            Ok(x) => x,
            Err(e) => {
                grim_backend_rocm::capture_scratch_disarm();
                return Err(grim_core::error::Error::Backend(e.to_string()));
            }
        };

        // Final pooling + norm + unembed + softcap into graph logits storage.
        let logits_res = (|| -> std::result::Result<(), grim_core::error::Error> {
            let oq = self
                .output_query_dev
                .as_deref()
                .ok_or_else(|| grim_core::error::Error::Backend("output_query_dev".into()))?;
            let (pooled, _) = rocm0.inkling2_block_attn(
                Some(block_states.as_ref()),
                x_final.as_ref(),
                oq,
                n_blocks,
                1,
                seq,
                hidden,
                eps,
            )?;
            let (normed, _) =
                rocm0.inkling2_rmsnorm(pooled.as_ref(), self.final_norm_dev.as_deref(), seq, hidden, eps)?;
            // Tap 48 is the final normed hidden state (after output_query depth pooling + final_norm).
            capture_mtp_tap(48, normed.as_ref(), &rocm0, &mut mtp_taps_dev);
            let n_tensor = Tensor::new(
                std::sync::Arc::from(normed),
                Shape::new(vec![seq, hidden]),
                grim_tensor::DType::F32,
                grim_tensor::QuantProvenance::default(),
                self.device.clone(),
            );
            let logits_dev = self.unembed.forward(&n_tensor)?;
            let (capped, _) = rocm0.inkling2_logit_softcap(
                logits_dev.storage().as_ref(),
                seq,
                self.cfg.vocab_size,
                self.cfg.unpadded_vocab_size,
                self.cfg.final_logit_softcapping,
            )?;
            if std::env::var_os("GRIM_NEUTRINO_STEP_DBG").is_some() && !graph.capturing && !rocm0.is_capturing() {
                if let Ok(v) = capped.to_cpu_vec_f32() {
                    let vocab = self.cfg.unpadded_vocab_size;
                    if v.len() >= vocab {
                        let row = &v[..vocab];
                        let (mut b1, mut i1, mut b2, mut i2) = (f32::NEG_INFINITY, 0usize, f32::NEG_INFINITY, 0usize);
                        for (idx, &val) in row.iter().enumerate() {
                            if val > b1 { b2 = b1; i2 = i1; b1 = val; i1 = idx; }
                            else if val > b2 { b2 = val; i2 = idx; }
                        }
                        eprintln!("[step-dbg:graph] pos={:?} seq={seq} top1=({i1},{b1:.4}) top2=({i2},{b2:.4}) margin={:.4}", step_positions, b1 - b2);
                    }
                }
            }
            let out_bytes = seq * self.cfg.unpadded_vocab_size * 4;
            let out = std::sync::Arc::clone(&graph.buffers.head_output);
            rocm0.copy_bytes_into(
                out.as_ref(),
                0,
                capped.as_ref(),
                0,
                out_bytes.min(out.bytes()),
            )
            .map_err(|e| grim_core::error::Error::Backend(e.to_string()))
        })();
        grim_backend_rocm::capture_scratch_disarm();

        // Warmup restore: exact lens + ring taps (the warmup walked for real).
        // The capture walk defers the same restore to the first replay, where
        // it is outside the capture bracket.
        gs.mtp_taps_dev = mtp_taps_dev;
        gs.ring_snap_dev = ring_snap_dev;
        gs.ring_snap_lens = ring_snap_lens;
        if warmup {
            self.inkling2_apply_state_snapshot(gs, lens_snap, rings_snap);
        } else if graph.capturing {
            gs.pending_restore = true;
        }
        logits_res?;
        Ok(())
    }

    /// Restore the per-slot sconv ring taps and lengths captured before the
    /// first graph walk. Called at the end of a warmup, and once before the
    /// first replay (the capture walk advances the rings for real and must not
    /// leave that shift in place).
    fn inkling2_apply_state_snapshot(
        &self,
        gs: &mut Inkling2GraphState,
        lens_snap: Vec<(usize, usize, usize, usize, usize, usize)>,
        rings_snap: Vec<(usize, usize, Vec<f32>)>,
    ) {
        for (i, kl, vl, al, ml, kv_len) in lens_snap {
            if let Some(slot) = gs.slots.get_mut(i) {
                slot.k_sconv_len = kl;
                slot.v_sconv_len = vl;
                slot.attn_sconv_len = al;
                slot.mlp_sconv_len = ml;
                if let Some(a) = slot.gpu_kv.as_mut() {
                    a.len = kv_len;
                }
            }
        }
        for (slot_i, key, data) in rings_snap {
            let Some(slot) = gs.slots.get_mut(slot_i) else { continue };
            let buf = match key {
                0 => slot.k_sconv_dev.as_ref(),
                1 => slot.v_sconv_dev.as_ref(),
                2 => slot.attn_sconv_dev.as_ref(),
                _ => slot.mlp_sconv_dev.as_ref(),
            };
            if let Some(b) = buf {
                let ord = grim_tensor::BackendStorage::device_ordinal(b.as_ref()) as usize;
                let _ = grim_backend_rocm::RocmDevice::shared(ord)
                    .write_f32_into_async(b.as_ref(), &data);
            }
        }
    }

    /// Write the devlen scalars pair (kv_len = pos+1, cache_offset = pos, as
    /// f32 bit patterns of i32) into every per-device mirror. Used by replay
    /// AND by the capture step's warmup/capture walks: the kernel reads these
    /// at execution time, so a stale (zeroed or reused) mirror makes the
    /// attention loop run to a garbage length — an out-of-bounds K/V read that
    /// faults the GPU instead of failing loudly.
    fn inkling2_write_scalars_for_pos(
        &self,
        gs: &Inkling2GraphState,
        pos: u32,
        seq: usize,
    ) -> std::result::Result<(), grim_core::error::Error> {
        let kv_len = (pos + seq as u32) as i32;
        let cache_offset = pos as i32;
        let real_seq = seq as i32;
        let bits = [
            f32::from_bits(kv_len as u32),
            f32::from_bits(cache_offset as u32),
            f32::from_bits(real_seq as u32),
        ];
        for (dev, mirror) in gs.scalars_devs.iter().enumerate() {
            grim_backend_rocm::RocmDevice::shared(dev)
                .write_f32_into_async(mirror.as_ref(), &bits)
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
        }
        Ok(())
    }

    /// Layers captured into the graph MTP taps: `GRIM_INKLING2_TAP_LAYERS`
    /// (comma-separated) when set, else the MTP head's target layers.
    /// Repeat-penalty realign: record the token the pipeline actually
    /// committed. `predict_mtp_tokens_after_forward` anchors its next draft
    /// block on this token instead of the raw base-row argmax (which the
    /// penalty may have overridden). Cleared on consumption.
    pub fn inkling2_set_emitted_override(&self, emitted: u32) {
        if let Ok(mut g) = self.emitted_override.lock() {
            *g = Some(emitted);
        }
    }

    pub fn mtp_tap_layers(&self) -> Vec<usize> {
        if self
            .dflash2_taps_enabled
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return vec![5, 23, 41, 48];
        }
        std::env::var("GRIM_INKLING2_TAP_LAYERS")
            .ok()
            .map(|v| {
                v.split(',')
                    .filter_map(|x| x.trim().parse().ok())
                    .collect()
            })
            .unwrap_or_else(|| {
                if let Some(m) = self.mtp_head.as_ref() {
                    m.cfg.target_layer_ids.clone()
                } else {
                    Vec::new()
                }
            })
    }

    /// Debug: the last graph-captured tap rows `(base_pos, ctx_seq, per-layer)`,
    /// one `[ctx_seq * hidden]` row set per tapped layer (see
    /// [`Self::mtp_tap_layers`]).
    pub fn set_dflash2_taps_enabled(&self, enabled: bool) {
        self.dflash2_taps_enabled
            .store(enabled, std::sync::atomic::Ordering::Relaxed);
    }

    /// True when the drafter reads graph-captured tap buffers directly on the
    /// device (`inkling2_dflash2_taps_dev_ptrs`), so per-replay blocking D2H of
    /// the same taps to `last_mtp_hiddens` is redundant. Set
    /// `GRIM_INKLING2_PUBLISH_TAPS=1` to restore the legacy host publish.
    pub fn inkling2_dev_taps_only(&self) -> bool {
        self.dflash2_taps_enabled
            .load(std::sync::atomic::Ordering::Relaxed)
            && std::env::var("GRIM_INKLING2_PUBLISH_TAPS")
                .ok()
                .as_deref()
                != Some("1")
    }

    /// Update only the `(base_pos, ctx_seq)` metadata of `last_mtp_hiddens`
    /// without copying the tap bytes to the host (zero D2H / zero sync).
    /// Clears the host tap vectors so no consumer can mistake a previous step's
    /// taps for this step's; a CPU tap consumer must call
    /// `inkling2_publish_mn_taps` first, or set `GRIM_INKLING2_PUBLISH_TAPS=1`
    /// to restore the legacy host publish on every replay.
    pub fn inkling2_publish_taps_meta(&self, pos: usize, seq: usize) {
        if let Ok(mut g) = self.last_mtp_hiddens.lock() {
            *g = (pos, seq, Vec::new());
        }
    }

    pub fn inkling2_last_taps(&self) -> (usize, usize, Vec<Vec<f32>>) {
        self.last_mtp_hiddens
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Pack the last captured tap rows into DFlash2's `[ctx_seq, n_taps * hidden]`
    /// row-major layout. Returns `None` when no taps were captured (zero-cost off path).
    pub fn inkling2_dflash2_taps_packed(&self) -> Option<(usize, usize, Vec<f32>)> {
        let (base_pos, ctx_seq, per_layer) = self.inkling2_last_taps();
        if ctx_seq == 0 || per_layer.is_empty() {
            return None;
        }
        let hidden = self.cfg.hidden_size;
        let packed = crate::dflash2_taps::pack_taps_row_major(&per_layer, ctx_seq, hidden);
        Some((base_pos, ctx_seq, packed))
    }

    /// Device-resident DFlash2 taps: returns `(base_pos, ctx_seq, [tap0..tap3 ptrs])`
    /// ONLY when all 4 graph-captured MTP tap buffers live on `target_ord` and hold at
    /// least `min_rows` rows (prevents cross-GPU pointer faults on multi-GPU splits and
    /// out-of-bounds reads on eager/prefill steps).
    pub fn inkling2_dflash2_taps_dev_ptrs(
        &self,
        target_ord: usize,
        min_rows: usize,
        dst_stream: *mut std::ffi::c_void,
    ) -> Option<(usize, usize, [u64; 4])> {
        if min_rows == 0 {
            return None;
        }
        let hidden = self.cfg.hidden_size;
        let gs_guard = self.graph_state.lock().ok()?;
        let gs = gs_guard.as_ref()?;
        if gs.mtp_taps_dev.len() < 4 {
            return None;
        }
        let mut ptrs = [0u64; 4];
        for i in 0..4 {
            let (tap_ord, b) = gs.mtp_taps_dev[i].as_ref()?;
            if *tap_ord != target_ord || b.shape().elem_count() < min_rows * hidden {
                return None;
            }
            ptrs[i] = b.device_ptr()?;
        }
        drop(gs_guard);
        let (base_pos, ctx_seq, _) = self
            .last_mtp_hiddens
            .lock()
            .ok()
            .map(|g| g.clone())
            .unwrap_or_default();
        if ctx_seq < min_rows {
            return None;
        }
        // Ensure graph replay writes on target active stream are complete before
        // DFlash2's non-blocking `gpu.stream` reads tap buffers.
        let rocm = grim_backend_rocm::RocmDevice::shared(target_ord);
        let _dev_guard = grim_backend_rocm::DeviceGuard::set(target_ord as i32);
        let producer = rocm.active_stream();
        if !dst_stream.is_null() && dst_stream != producer {
            let _ = grim_backend_rocm::kernels::dflash2::fence_stream_to_stream(&rocm, producer, dst_stream);
        } else {
            let _ = grim_backend_rocm::kernels::dflash2::sync_stream(producer.cast());
        }
        Some((base_pos, ctx_seq, ptrs))
    }

    /// Borrowed target embedding lookup + `embed_norm` for a DFlash2 drafter (`[tokens.len() * hidden]`).
    pub fn dflash2_embed_tokens(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let emb = self.embed.forward(tokens, tokens.len(), h)?;
        let raw = emb.to_vec_f32().map_err(grim_core::Error::Tensor)?;
        let mut out = Vec::with_capacity(raw.len());
        for t in 0..tokens.len() {
            let row = &raw[t * h..(t + 1) * h];
            out.extend_from_slice(&rms_norm(row, Some(&self.embed_norm), self.cfg.rms_norm_eps, h));
        }
        Ok(out)
    }

    /// GPU-only embed+norm for one token row, D2D-copied into `dst_ptr + row_index*hidden*4`
    /// on `dst_ord`. Synchronizes `rocm` before returning so `normed` stays alive across the
    /// D2D copy and `dst_ptr` is visible to DFlash2's non-blocking `gpu.stream`.
    pub fn dflash2_embed_token_row_gpu(
        &self,
        token: u32,
        dst_ptr: u64,
        dst_ord: usize,
        row_index: usize,
        dst_stream: *mut std::ffi::c_void,
    ) -> Result<bool> {
        let Device::Rocm(ord) = self.device else {
            return Ok(false);
        };
        if ord as usize != dst_ord {
            return Ok(false);
        }
        let _dev_guard = grim_backend_rocm::DeviceGuard::set(ord as i32);
        let h = self.cfg.hidden_size;
        let emb = self.embed.forward(&[token], 1, h)?;
        let rocm = grim_backend_rocm::RocmDevice::shared(ord as usize);
        let (normed, _) = rocm
            .inkling2_rmsnorm(
                emb.storage().as_ref(),
                self.embed_norm_dev.as_deref(),
                1,
                h,
                self.cfg.rms_norm_eps,
            )
            .map_err(grim_core::Error::Tensor)?;
        let src_ptr = normed.device_ptr().ok_or_else(|| {
            grim_core::Error::Config("dflash2 embed normed missing device_ptr".into())
        })?;
        let bytes = h * 4;
        let dst = dst_ptr + (row_index * bytes) as u64;
        let producer = rocm.active_stream();
        grim_backend_rocm::kernels::dflash2::copy_d2d_bytes_on_stream(dst, src_ptr, bytes, producer.cast())
            .map_err(grim_core::Error::Tensor)?;
        if !dst_stream.is_null() && dst_stream != producer {
            grim_backend_rocm::kernels::dflash2::fence_stream_to_stream(&rocm, producer, dst_stream)
                .map_err(grim_core::Error::Tensor)?;
        } else {
            grim_backend_rocm::kernels::dflash2::sync_stream(producer.cast())
                .map_err(grim_core::Error::Tensor)?;
        }
        Ok(true)
    }

    /// Run unembed on GPU from a device hidden pointer (zero D2H/H2D).
    pub fn dflash2_unembed_logits_gpu_from_ptr(
        &self,
        hidden_ptr: u64,
        rows: usize,
        dst_stream: *mut std::ffi::c_void,
    ) -> Result<(grim_tensor::Tensor, usize)> {
        let h = self.cfg.hidden_size;
        if rows == 0 || hidden_ptr == 0 {
            return Err(grim_core::Error::Config("dflash2_unembed_logits_gpu_from_ptr: empty input".into()));
        }
        let Device::Rocm(ord) = self.device else {
            return Err(grim_core::Error::Config("dflash2_unembed_logits_gpu_from_ptr requires ROCm".into()));
        };
        let rocm = grim_backend_rocm::RocmDevice::shared(ord as usize);
        let shape = Shape::new(vec![rows, h]);
        let st = grim_tensor::CoreTensorOps::zeros(rocm.as_ref(), &shape, grim_tensor::DType::F32)
            .map_err(grim_core::Error::Tensor)?;
        let dst_ptr = st.device_ptr().ok_or_else(|| grim_core::Error::Config("dflash2_unembed tmp missing device_ptr".into()))?;
        let bytes = rows * h * 4;
        let producer = rocm.active_stream();
        if !dst_stream.is_null() && dst_stream != producer {
            let _dev_guard = grim_backend_rocm::DeviceGuard::set(rocm.ordinal() as i32);
            grim_backend_rocm::kernels::dflash2::fence_stream_to_stream(&rocm, dst_stream, producer)
                .map_err(grim_core::Error::Tensor)?;
        }
        grim_backend_rocm::kernels::dflash2::copy_d2d_bytes_on_stream(dst_ptr, hidden_ptr, bytes, producer.cast())
            .map_err(grim_core::Error::Tensor)?;
        let t = Tensor::new(std::sync::Arc::from(st), shape, grim_tensor::DType::F32, grim_tensor::QuantProvenance::GrimNative, self.device.clone());
        let logits = self.unembed.forward(&t).map_err(grim_core::Error::Tensor)?;
        if !dst_stream.is_null() && dst_stream != producer {
            let _dev_guard = grim_backend_rocm::DeviceGuard::set(rocm.ordinal() as i32);
            grim_backend_rocm::kernels::dflash2::fence_stream_to_stream(&rocm, producer, dst_stream)
                .map_err(grim_core::Error::Tensor)?;
        }
        let row_stride = logits.shape().dims().last().copied().unwrap_or(0);
        let valid_vocab = self.cfg.unpadded_vocab_size.min(row_stride);
        Ok((logits, valid_vocab))
    }

    /// Run unembed on GPU for hidden rows, returning `(logits_tensor, valid_vocab)` on device.
    /// Synchronizes `rocm` before returning so `Linear::forward`'s async GEMV completes before
    /// DFlash2's non-blocking `gpu.stream` reads `logits_tensor` (and before `logits_tensor` drops).
    pub fn dflash2_unembed_logits_gpu(
        &self,
        hidden_rows: &[f32],
        rows: usize,
        dst_stream: *mut std::ffi::c_void,
    ) -> Result<(grim_tensor::Tensor, usize)> {
        let h = self.cfg.hidden_size;
        let expected = rows * h;
        if rows == 0 || hidden_rows.len() < expected {
            return Err(grim_core::Error::Config(format!(
                "dflash2_unembed_logits_gpu: hidden_rows len {} < expected {}",
                hidden_rows.len(),
                expected
            )));
        }
        let slice = &hidden_rows[..expected];
        let shape = Shape::new(vec![rows, h]);
        let (t, rocm_opt) = if let Device::Rocm(ord) = self.device {
            let rocm = grim_backend_rocm::RocmDevice::shared(ord as usize);
            let st = grim_tensor::CoreTensorOps::from_cpu(
                rocm.as_ref(),
                slice,
                &shape,
                grim_tensor::DType::F32,
            )
            .map_err(grim_core::Error::Tensor)?;
            (
                Tensor::new(
                    std::sync::Arc::from(st),
                    shape,
                    grim_tensor::DType::F32,
                    grim_tensor::QuantProvenance::GrimNative,
                    self.device.clone(),
                ),
                Some(rocm),
            )
        } else {
            let storage = std::sync::Arc::new(grim_backend_cpu::CpuStorage::new(
                slice.to_vec(),
                shape.clone(),
                grim_tensor::DType::F32,
            )) as std::sync::Arc<dyn grim_tensor::BackendStorage>;
            (
                Tensor::new(
                    storage,
                    shape,
                    grim_tensor::DType::F32,
                    grim_tensor::QuantProvenance::GrimNative,
                    Device::Cpu,
                ),
                None,
            )
        };
        let logits = self.unembed.forward(&t).map_err(grim_core::Error::Tensor)?;
        if let Some(rocm) = rocm_opt {
            let _dev_guard = grim_backend_rocm::DeviceGuard::set(rocm.ordinal() as i32);
            let producer = rocm.active_stream();
            if !dst_stream.is_null() && dst_stream != producer {
                grim_backend_rocm::kernels::dflash2::fence_stream_to_stream(&rocm, producer, dst_stream)
                    .map_err(grim_core::Error::Tensor)?;
            } else {
                grim_backend_rocm::kernels::dflash2::sync_stream(producer.cast())
                    .map_err(grim_core::Error::Tensor)?;
            }
        }
        let row_stride = logits.shape().dims().last().copied().unwrap_or(0);
        let valid_vocab = self.cfg.unpadded_vocab_size.min(row_stride);
        Ok((logits, valid_vocab))
    }

    /// Borrowed target `unembed` projection returning top-`k` `(token_id, logit)` pairs.
    pub fn dflash2_unembed_topk(&self, hidden_row: &[f32], topk: usize) -> Result<Vec<(u32, f32)>> {
        if topk == 0 || hidden_row.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = self.dflash2_unembed_topk_batch(hidden_row, 1, topk)?;
        Ok(out.pop().unwrap_or_default())
    }

    /// Batched target `unembed` projection for `rows` hidden vectors (`[rows, hidden]`),
    /// returning top-`k` `(token_id, logit)` pairs per row.
    ///
    /// Replaces `rows` unbatched per-row `self.unembed.forward` launches with a single
    /// batched `[rows, h] -> [rows, V]` projection (GhostRaven `w4_bf16dot_nk_row8` path
    /// when `GRIM_GHOST_RAVEN` is enabled and packed W4 weights are wired).
    pub fn dflash2_unembed_topk_batch(
        &self,
        hidden_rows: &[f32],
        rows: usize,
        topk: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        if topk == 0 || rows == 0 || hidden_rows.is_empty() {
            return Ok(vec![Vec::new(); rows]);
        }
        let h = self.cfg.hidden_size;
        let expected = rows * h;
        if hidden_rows.len() < expected {
            return Ok(vec![Vec::new(); rows]);
        }
        let slice = &hidden_rows[..expected];
        let h_tensor = if let Device::Rocm(ord) = self.device {
            let rocm = grim_backend_rocm::RocmDevice::shared(ord as usize);
            let st = grim_tensor::CoreTensorOps::from_cpu(
                rocm.as_ref(),
                slice,
                &grim_tensor::Shape::new(vec![rows, h]),
                grim_tensor::DType::F32,
            )
            .map_err(grim_core::Error::Tensor)?;
            Tensor::new(
                std::sync::Arc::from(st),
                grim_tensor::Shape::new(vec![rows, h]),
                grim_tensor::DType::F32,
                grim_tensor::QuantProvenance::GrimNative,
                self.device.clone(),
            )
        } else {
            let storage = std::sync::Arc::new(grim_backend_cpu::CpuStorage::new(
                slice.to_vec(),
                grim_tensor::Shape::new(vec![rows, h]),
                grim_tensor::DType::F32,
            )) as std::sync::Arc<dyn grim_tensor::BackendStorage>;
            Tensor::new(
                storage,
                grim_tensor::Shape::new(vec![rows, h]),
                grim_tensor::DType::F32,
                grim_tensor::QuantProvenance::GrimNative,
                Device::Cpu,
            )
        };
        let logits_t = self.unembed.forward(&h_tensor)?;
        let logits = logits_t
            .to_vec_f32()
            .map_err(grim_core::Error::Tensor)?;
        let vocab = logits.len() / rows;
        let valid_vocab = self.cfg.unpadded_vocab_size.min(vocab);
        let k_keep = topk.min(valid_vocab);
        let mut results = Vec::with_capacity(rows);
        for r in 0..rows {
            let row_logits = &logits[r * vocab..r * vocab + valid_vocab];
            // Zero-allocation top-K scan (avoids allocating a 200K-element Vec per row).
            let mut top: Vec<(u32, f32)> = Vec::with_capacity(k_keep);
            for (i, &v) in row_logits.iter().enumerate() {
                if top.len() < k_keep {
                    top.push((i as u32, v));
                    if top.len() == k_keep {
                        top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    }
                } else if v > top[k_keep - 1].1 {
                    let mut pos = k_keep - 1;
                    while pos > 0 && v > top[pos - 1].1 {
                        top[pos] = top[pos - 1];
                        pos -= 1;
                    }
                    top[pos] = (i as u32, v);
                }
            }
            if top.len() < k_keep {
                top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            }
            results.push(top);
        }
        Ok(results)
    }

    /// Debug: read back the per-application hidden states recorded by
    /// `GRIM_INKLING2_GRAPH_DBG` (warmup or replayed graph), `[total_slots, hidden]`.
    pub fn inkling2_read_dbg(&self, ord: usize) -> Option<Vec<f32>> {
        let g = self.graph_state.lock().unwrap();
        let gs = g.as_ref()?;
        let bank = gs.dbg.as_ref()?.get(ord).and_then(|b| b.as_ref())?;
        // The graph replay is async: an unsynchronized D2H reads rows that are
        // still being written and makes identical runs look different.
        grim_backend_rocm::RocmDevice::shared(ord).synchronize();
        grim_tensor::BackendStorage::to_cpu_vec_f32(bank.as_ref()).ok()
    }

    /// Debug: zero the `GRIM_INKLING2_GRAPH_DBG` bank so the next run's app rows
    /// are not confused with a previous run's stale rows.
    pub fn inkling2_clear_dbg(&self, ord: usize) -> grim_tensor::error::Result<()> {
        let g = self.graph_state.lock().unwrap();
        let Some(bank) = g
            .as_ref()
            .and_then(|gs| gs.dbg.as_ref())
            .and_then(|b| b.get(ord))
            .and_then(|b| b.as_ref())
        else {
            return Ok(());
        };
        use grim_tensor::{BackendStorage as _, CoreTensorOps, MemoryOps};
        let rocm = grim_backend_rocm::RocmDevice::shared(ord);
        let zeros = rocm.zeros(bank.shape(), grim_tensor::DType::F32)?;
        rocm.copy_bytes_into(bank.as_ref(), 0, zeros.as_ref(), 0, bank.bytes())?;
        Ok(())
    }

    /// Debug: return the adopted graph slots to the session (restoring the
    /// capture-time ring phase) and drop the decode graph, so the session can
    /// run eagerly as an isolated-state reference. Recapture afterwards.
    pub fn inkling2_dbg_detach(&self, session: &mut dyn grim_core::session::SessionT) {
        let mut g = self.graph_state.lock().unwrap();
        if let Some(gs) = g.as_mut() {
            if gs.pending_restore {
                if let Some((lens, rings)) = gs.state_snapshot.take() {
                    self.inkling2_apply_state_snapshot(gs, lens, rings);
                }
                gs.pending_restore = false;
            }
            if let Some(state) = session
                .model_state_mut()
                .and_then(|s| s.downcast_mut::<Inkling2LoopState>())
            {
                std::mem::swap(&mut state.slots, &mut gs.slots);
            }
        }
        *g = None;
    }

    /// Debug: snapshot the session's recurrent state (short-conv rings and
    /// lengths plus each slot's KV arena length).
    pub fn inkling2_dbg_snapshot(
        &self,
        session: &mut dyn grim_core::session::SessionT,
    ) -> Option<Inkling2DbgSnapshot> {
        let state = session
            .model_state_mut()
            .and_then(|s| s.downcast_mut::<Inkling2LoopState>())?;
        let mut lens = Vec::new();
        let mut rings = Vec::new();
        for (i, slot) in state.slots.iter().enumerate() {
            lens.push((
                i,
                slot.k_sconv_len,
                slot.v_sconv_len,
                slot.attn_sconv_len,
                slot.mlp_sconv_len,
                slot.gpu_kv.as_ref().map(|a| a.len).unwrap_or(0),
            ));
            for (key, buf) in [
                (0usize, slot.k_sconv_dev.as_ref()),
                (1, slot.v_sconv_dev.as_ref()),
                (2, slot.attn_sconv_dev.as_ref()),
                (3, slot.mlp_sconv_dev.as_ref()),
            ] {
                if let Some(b) = buf {
                    if let Ok(v) = b.to_cpu_vec_f32() {
                        rings.push((i, key, v));
                    }
                }
            }
        }
        Some(Inkling2DbgSnapshot { lens, rings })
    }

    /// Debug: restore a snapshot from [`Self::inkling2_dbg_snapshot`].
    pub fn inkling2_dbg_restore(
        &self,
        session: &mut dyn grim_core::session::SessionT,
        snap: &Inkling2DbgSnapshot,
    ) {
        let Some(state) = session
            .model_state_mut()
            .and_then(|s| s.downcast_mut::<Inkling2LoopState>())
        else {
            return;
        };
        for &(i, kl, vl, al, ml, kvl) in &snap.lens {
            if let Some(slot) = state.slots.get_mut(i) {
                slot.k_sconv_len = kl;
                slot.v_sconv_len = vl;
                slot.attn_sconv_len = al;
                slot.mlp_sconv_len = ml;
                if let Some(a) = slot.gpu_kv.as_mut() {
                    a.len = kvl;
                }
            }
        }
        for (i, key, data) in &snap.rings {
            let Some(slot) = state.slots.get(*i) else {
                continue;
            };
            let buf = match key {
                0 => slot.k_sconv_dev.as_ref(),
                1 => slot.v_sconv_dev.as_ref(),
                2 => slot.attn_sconv_dev.as_ref(),
                _ => slot.mlp_sconv_dev.as_ref(),
            };
            if let Some(b) = buf {
                let ord = grim_tensor::BackendStorage::device_ordinal(b.as_ref()) as usize;
                let _ = grim_backend_rocm::RocmDevice::shared(ord)
                    .write_f32_into_async(b.as_ref(), data);
            }
        }
    }

    /// Per-slot scalars for replay: kv_len = pos+1, cache_offset = pos (f32
    /// bits of i32) for every slot — valid because attach ensures arena cap
    /// covers the whole graph ctx so compaction never fires mid-replay.
    pub fn inkling2_write_replay_scalars(
        &self,
        graph: &mut grim_backend_rocm::decode_graph_buffers::DecodeGraph,
    ) -> std::result::Result<(), grim_core::error::Error> {
        let mut gs_guard = self.graph_state.lock().unwrap();
        let gs = gs_guard
            .as_mut()
            .ok_or_else(|| grim_tensor::error::Error::Backend("inkling2 replay: not attached".into()))?;
        // The capture walk advanced the sconv rings for real; put the
        // pre-capture taps back once, here (outside any capture bracket).
        if std::mem::take(&mut gs.pending_restore) {
            if let Some((lens, rings)) = gs.state_snapshot.take() {
                self.inkling2_apply_state_snapshot(gs, lens, rings);
            }
        }
        self.inkling2_write_scalars_for_pos(gs, graph.buffers.current_pos, 1)
    }

    /// seq=N replay staging: per-row positions `pos..pos+seq` folded into the
    /// scalar mirror the captured devlen kernels read at execution time.
    /// kv_len = pos + seq (prefix plus the whole appended block; intra-block
    /// causality comes from the kernel's `dist < 0` mask), cache_offset = pos.
    /// Also advances host-side state (arena len, sconv ring lens) by seq so an
    /// interleaved eager forward sees consistent lengths.
    pub fn inkling2_write_replay_scalars_n(
        &self,
        graph: &mut grim_backend_rocm::decode_graph_buffers::DecodeGraph,
        seq: usize,
        host_advance: usize,
    ) -> std::result::Result<(), grim_core::error::Error> {
        let mut gs_guard = self.graph_state.lock().unwrap();
        let gs = gs_guard
            .as_mut()
            .ok_or_else(|| grim_tensor::error::Error::Backend("inkling2 replay: not attached".into()))?;
        if std::mem::take(&mut gs.pending_restore) {
            if let Some((lens, rings)) = gs.state_snapshot.take() {
                self.inkling2_apply_state_snapshot(gs, lens, rings);
            }
        }
        let pos = graph.buffers.current_pos;
        // Record the true pre-replay lens + row count BEFORE the bump: the
        // `SconvRollbackBuf` host fields are walk-time values, so the rollback
        // needs these to rebuild a ring at `keep` rows via `restore_at`.
        gs.pre_replay_lens = gs
            .slots
            .iter()
            .enumerate()
            .map(|(i, s)| {
                (
                    i,
                    s.k_sconv_len,
                    s.v_sconv_len,
                    s.attn_sconv_len,
                    s.mlp_sconv_len,
                )
            })
            .collect();
        gs.last_replay_rows = host_advance.max(1);
        // kv_len covers the whole PADDED block (pos..pos+seq in the captured
        // walk); intra-block causality is the kernel's dist<0 mask, so shorter
        // real steps padded to the captured batch stay exactly correct.
        // NOTE (2026-12-16): writing pos+host_advance instead was measured - it
        // leaves the current window unchanged (8->7 still 2.77e-1) and only
        // shifts the NEXT window (8->6 2.62e-1 -> 2.23e-1), so the scalar is not
        // the current-window leak; the change was reverted as unproven.
        let kv_len = (pos + seq as u32) as i32;
        let cache_offset = pos as i32;
        let real_seq = host_advance as i32;
        let bits = [
            f32::from_bits(kv_len as u32),
            f32::from_bits(cache_offset as u32),
            f32::from_bits(real_seq as u32),
        ];
        for (dev, mirror) in gs.scalars_devs.iter().enumerate() {
            grim_backend_rocm::RocmDevice::shared(dev)
                .write_f32_into_async(mirror.as_ref(), &bits)
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
        }
        // Host-side bookkeeping so eager fallbacks after replays see exact lens.
        // Sconv rings cap at hist = k-1 (kernel updates min(prev_len+seq, hist) rows).
        let hist = self.cfg.sconv_kernel_size.saturating_sub(1).max(1);
        if std::env::var_os("GRIM_MTP_TRACE").is_some() {
            if let Some(sl) = gs.slots.first() {
                eprintln!(
                    "[mtp-trace] stage=ledger(replay-bump) pos={pos} seq={seq} host_advance={host_advance} kv_before={:?} kv_after={:?}",
                    sl.gpu_kv.as_ref().map(|a| a.len),
                    sl.gpu_kv.as_ref().map(|a| (a.len + host_advance).min(a.cap)),
                );
            }
        }
        for slot in gs.slots.iter_mut() {
            if let Some(a) = slot.gpu_kv.as_mut() {
                a.len = (a.len + host_advance).min(a.cap);
            }
            let bump = |l: &mut usize| {
                *l = (*l + host_advance).min(hist);
            };
            bump(&mut slot.k_sconv_len);
            bump(&mut slot.v_sconv_len);
            bump(&mut slot.attn_sconv_len);
            bump(&mut slot.mlp_sconv_len);
        }
        Ok(())
    }

    /// Pure: a slot length after `inkling2_rollback_mn(target_pos, _)`. The
    /// rewind only ever shrinks: a slot already at or below `target_pos` is
    /// left alone. Extracted so the rule is testable without a device.
    pub fn inkling2_rollback_len(cur_len: usize, target_pos: usize) -> usize {
        cur_len.min(target_pos)
    }

    /// True while the decode graph holds the session slots (adopted).
    pub fn inkling2_adopted(&self) -> bool {
        self.graph_state.lock().unwrap().is_some()
    }

    /// Roll graph-served state back to `target_pos` with `keep` block rows
    /// committed (slot lengths through [`inkling2_rollback_len`]): rings restore from the per-replay in-graph snapshots (zero
    /// recomputation), KV arenas rewind to `target_pos` host-side (device rows
    /// beyond it are never read — the next replay's cache_offset overwrites
    /// them). Returns false when no snapshot exists (nothing served by graph).
    pub fn inkling2_rollback_mn(&self, target_pos: usize, keep: usize) -> bool {
        use grim_tensor::MemoryOps;
        let mut gs_guard = self.graph_state.lock().unwrap();
        let Some(gs) = gs_guard.as_mut() else {
            return false;
        };
        let exact = !gs.pre_replay_lens.is_empty() && gs.last_replay_rows > 0;
        if !exact && gs.ring_snap_dev.is_empty() {
            return false;
        }
        // EXACT per-row ring rebuild when the replay recorded rollback bufs
        if exact {
            let rec_rows = gs.last_replay_rows;
            let keep = keep.min(rec_rows);
            let use_batch_rb = sconv_batch_rb_enabled();
            if use_batch_rb {
                restore_sconv_slots_batch(
                    &mut gs.slots,
                    gs.ordinal,
                    keep,
                    Some((&gs.pre_replay_lens, rec_rows)),
                );
            }
            for (si, slot) in gs.slots.iter_mut().enumerate() {
                let Some(l0) = gs.pre_replay_lens.iter().find(|e| e.0 == si) else {
                    continue;
                };
                if !use_batch_rb {
                    let s_dev = grim_backend_rocm::RocmDevice::shared(
                        slot.capture_ord.unwrap_or(gs.ordinal),
                    );
                    for (rb, l) in [
                        (slot.k_sconv_rb.as_mut(), l0.1),
                        (slot.v_sconv_rb.as_mut(), l0.2),
                        (slot.attn_sconv_rb.as_mut(), l0.3),
                        (slot.mlp_sconv_rb.as_mut(), l0.4),
                    ] {
                        if let Some(rb) = rb {
                            rb.old_len = l;
                            rb.rec_seq = rec_rows;
                        }
                    }
                    if let (Some(rb), Some(ring)) =
                        (slot.k_sconv_rb.as_ref(), slot.k_sconv_dev.as_deref())
                    {
                        if let Ok(nl) = rb.restore_at(&s_dev, ring, keep) {
                            slot.k_sconv_len = nl;
                        }
                    }
                    if let (Some(rb), Some(ring)) =
                        (slot.v_sconv_rb.as_ref(), slot.v_sconv_dev.as_deref())
                    {
                        if let Ok(nl) = rb.restore_at(&s_dev, ring, keep) {
                            slot.v_sconv_len = nl;
                        }
                    }
                    if let (Some(rb), Some(ring)) =
                        (slot.attn_sconv_rb.as_ref(), slot.attn_sconv_dev.as_deref())
                    {
                        if let Ok(nl) = rb.restore_at(&s_dev, ring, keep) {
                            slot.attn_sconv_len = nl;
                        }
                    }
                    if let (Some(rb), Some(ring)) =
                        (slot.mlp_sconv_rb.as_ref(), slot.mlp_sconv_dev.as_deref())
                    {
                        if let Ok(nl) = rb.restore_at(&s_dev, ring, keep) {
                            slot.mlp_sconv_len = nl;
                        }
                    }
                }
                let kv_pre = slot.gpu_kv.as_ref().map(|a| a.len);
                if let Some(a) = slot.gpu_kv.as_mut() {
                    a.len = Self::inkling2_rollback_len(a.len, target_pos);
                }
                if std::env::var_os("GRIM_MTP_TRACE").is_some() && si == 0 {
                    eprintln!(
                        "[mtp-trace] stage=ledger(rollback) target={target_pos} keep={keep} kv_before={kv_pre:?} kv_after={:?}",
                        slot.gpu_kv.as_ref().map(|a| a.len),
                    );
                }
                slot.pos_cache
                    .truncate(Self::inkling2_rollback_len(slot.pos_cache.len(), target_pos));
                slot.k8v4_cache
                    .truncate(Self::inkling2_rollback_len(slot.k8v4_cache.len(), target_pos));
            }
            return true;
        }
        for (si, slot) in gs.slots.iter_mut().enumerate() {
            for k in 0..4usize {
                let idx = si * 4 + k;
                let Some((o, snap)) = gs.ring_snap_dev.get(idx).and_then(|e| e.as_ref()) else {
                    continue;
                };
                let ring = match k {
                    0 => slot.k_sconv_dev.as_ref(),
                    1 => slot.v_sconv_dev.as_ref(),
                    2 => slot.attn_sconv_dev.as_ref(),
                    _ => slot.mlp_sconv_dev.as_ref(),
                };
                let Some(r) = ring else { continue };
                let bytes = (grim_tensor::BackendStorage::shape(snap.as_ref()).elem_count()) * 4;
                let _ = grim_backend_rocm::RocmDevice::shared(*o).copy_bytes_into(
                    r.as_ref(),
                    0,
                    snap.as_ref(),
                    0,
                    bytes,
                );
            }
            if let Some(l) = gs.ring_snap_lens.get(si) {
                slot.k_sconv_len = l.0;
                slot.v_sconv_len = l.1;
                slot.attn_sconv_len = l.2;
                slot.mlp_sconv_len = l.3;
            }
            if let Some(a) = slot.gpu_kv.as_mut() {
                a.len = Self::inkling2_rollback_len(a.len, target_pos);
            }
            slot.pos_cache.truncate(Self::inkling2_rollback_len(slot.pos_cache.len(), target_pos));
            slot.k8v4_cache.truncate(Self::inkling2_rollback_len(slot.k8v4_cache.len(), target_pos));
        }
        // Degraded path ignores `keep` (no per-row history to rebuild from).
        let _ = keep;
        true
    }

    /// D2H the graph-captured MTP taps into `last_mtp_hiddens` so the DFlare
    /// drafter drafts from a graph-replayed verify step. Called per replay,
    /// outside any capture bracket.
    pub fn inkling2_publish_mn_taps(&self, pos: usize, seq: usize) {
        let mut gs_guard = self.graph_state.lock().unwrap();
        let Some(gs) = gs_guard.as_mut() else { return };
        if Inkling2MtpHead::dflash_gpu_taps_enabled()
            && Inkling2MtpHead::dflash_gpu_ctx_enabled()
            && std::env::var_os("GRIM_MTP_DEBUG").is_none()
            && gs.mtp_taps_dev.len() >= 4
            && gs.mtp_taps_dev.iter().take(4).all(|slot| {
                slot.as_ref().is_some_and(|(_, b)| {
                    b.shape().elem_count() >= seq * self.cfg.hidden_size
                        && b.device_ptr().is_some()
                })
            })
        {
            drop(gs_guard);
            if let Ok(mut g) = self.last_mtp_hiddens.lock() {
                g.0 = pos;
                g.1 = seq;
                g.2.clear();
            }
            return;
        }
        let mut taps: Vec<Vec<f32>> = Vec::with_capacity(gs.mtp_taps_dev.len());
        for ti in 0..gs.mtp_taps_dev.len() {
            let Some((ord, b)) = gs.mtp_taps_dev[ti].as_ref() else {
                if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                    eprintln!("[taps-skip] ti={ti} no buffer");
                }
                return;
            };
            let host = b
                .as_any()
                .downcast_ref::<grim_backend_rocm::RocmStorage>()
                .and_then(|s| s.copy_to_host().ok());
            let Some(v) = host else {
                if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                    eprintln!("[taps-skip] ti={ti} host copy failed");
                }
                return;
            };
            let vals: Vec<f32> = v
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            if vals.len() < seq * self.cfg.hidden_size {
                if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                    eprintln!(
                        "[taps-skip] ti={ti} vals={} need={} (seq={seq})",
                        vals.len(),
                        seq * self.cfg.hidden_size
                    );
                }
                return;
            }
            taps.push(vals[..seq * self.cfg.hidden_size].to_vec());
            let _ = ord;
        }
        drop(gs_guard);
        if let Ok(mut g) = self.last_mtp_hiddens.lock() {
            *g = (pos, seq, taps);
        }
    }

    /// Debug (GRIM_MTP_DEBUG): digest the live graph tap buffers (per tap, the
    /// sum of squares of the first row) without touching `last_mtp_hiddens`.
    /// Used to tell whether a tap is wrong from warmup, capture, or replay.
    /// Trace (GRIM_MTP_TRACE): slot-0 entry state of a graph-served verify
    /// step, the graph-arm counterpart of the forward's `[state(fwd-post)]`
    /// line so the two arms diff at the same granularity.
    pub fn inkling2_trace_slot0(&self) -> Option<(usize, usize, usize)> {
        let gs = self.graph_state.lock().unwrap_or_else(|e| e.into_inner());
        let s = gs.as_ref()?.slots.first()?;
        Some((
            s.gpu_kv.as_ref().map(|a| a.len).unwrap_or(0),
            s.k_sconv_len,
            s.v_sconv_len,
        ))
    }

    pub fn inkling2_debug_tap_digest(&self, tag: &str) {
        let gs_guard = self.graph_state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(gs) = gs_guard.as_ref() else { return };
        let h = self.cfg.hidden_size.max(1);
        let mut out = String::new();
        for ti in 0..gs.mtp_taps_dev.len() {
            let ssq = gs.mtp_taps_dev[ti]
                .as_ref()
                .and_then(|(_, b)| b.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>())
                .and_then(|s| s.copy_to_host().ok())
                .map(|v| {
                    v.chunks_exact(4)
                        .take(h)
                        .map(|c| {
                            let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64;
                            f * f
                        })
                        .sum::<f64>()
                });
            match ssq {
                Some(s) => {
                    out.push_str(&format!("ti{ti}={s:.6e} "));
                    // Debug: when the tap row does not belong to the expected
                    // walk, name the app row it equals (or "no app match").
                    if let Some(ref banks) = gs.dbg {
                        let napp = self.total_slots();
                        let mut hits = String::new();
                        for (ord, bank) in banks.iter().enumerate() {
                            let Some(bank) = bank.as_ref() else { continue };
                            let Some(vals) =
                                grim_tensor::BackendStorage::to_cpu_vec_f32(bank.as_ref()).ok()
                            else {
                                continue;
                            };
                            for seq_try in 1..=INKLING2_DBG_SEQ_CAP {
                                let row = seq_try * h;
                                if row == 0 || vals.len() < row * napp {
                                    continue;
                                }
                                for app in 0..napp {
                                    let s2: f64 = vals[app * row..app * row + h]
                                        .iter()
                                        .map(|&f| (f as f64) * (f as f64))
                                        .sum();
                                    if (s2 - s).abs() <= 1e-6 * s.max(1e-12) {
                                        hits.push_str(&format!(
                                            "(ti{ti}~gpu{ord}_app{app}_s{seq_try})"
                                        ));
                                    }
                                }
                            }
                        }
                        if hits.is_empty() {
                            hits.push_str(&format!("(ti{ti}=no-app-match)"));
                        }
                        out.push_str(&hits);
                    }
                }
                None => out.push_str(&format!("ti{ti}=none ")),
            }
        }
        if let Some((_, b)) = gs.mtp_tap0_in_dev.as_ref() {
            let ssq = b
                .as_any()
                .downcast_ref::<grim_backend_rocm::RocmStorage>()
                .and_then(|s| s.copy_to_host().ok())
                .map(|v| {
                    v.chunks_exact(4)
                        .take(h)
                        .map(|c| {
                            let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64;
                            f * f
                        })
                        .sum::<f64>()
                });
            match ssq {
                Some(s) => out.push_str(&format!("in4={s:.6e}")),
                None => out.push_str("in4=none"),
            }
        }
        eprintln!("[tap-buf] {tag}: {out}");
    }
}

/// Ordered-segment crossings performed since process start (diagnostic:
/// non-vacuous placement gates assert 2 per forward under placement).
pub static INKLING2_P2P_CROSSINGS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Times a grouped expert bank was bypassed because the union of its maps did
/// not cover every expert of the layer. The grouped MoE kernels early-return
/// on a negative map slot, so a host-resident expert would be silently
/// dropped; the guard routes such a layer through the scalar/host path
/// instead. Diagnostic: the C1 gate asserts this trips for a forced host tier.
pub static INKLING2_GROUPED_COVERAGE_FALLBACKS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Ordinal used for the loop-layer segment (env override for gates:
/// GRIM_INKLING2_PLACEMENT_ORD=0 makes placement single-segment while the
/// loader and slot routing stay consistent).
pub fn placement_secondary_ord(base_ord: usize) -> usize {
    std::env::var("GRIM_INKLING2_PLACEMENT_ORD")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| if grim_backend_rocm::vram_info_detailed(1).2 > 0 { 1 } else { base_ord })
}

/// Qwen35-style segment placement: one device per application slot
/// (pre-loop | loop passes | post-loop are contiguous runs).
/// Widest M=n window the debug banks (`GRIM_INKLING2_GRAPH_DBG`) are sized for.
pub const INKLING2_DBG_SEQ_CAP: usize = 16;

thread_local! {
    /// The GRIM_INKLING2_GRAPH_DBG banks for the walk running on this thread
    /// (capture-scoped; debug-only).
    static DBG_BANKS: std::cell::RefCell<
        Option<Vec<Option<std::sync::Arc<grim_backend_rocm::RocmStorage>>>>,
    > = const { std::cell::RefCell::new(None) };
}

/// Installs [`DBG_BANKS`] for the duration of a walk and clears it on drop
/// (including on `?` early return).
struct DbgBankScope;

impl DbgBankScope {
    fn enter(banks: Option<Vec<Option<std::sync::Arc<grim_backend_rocm::RocmStorage>>>>) -> Self {
        DBG_BANKS.with(|d| *d.borrow_mut() = banks);
        Self
    }
}

impl Drop for DbgBankScope {
    fn drop(&mut self) {
        DBG_BANKS.with(|d| *d.borrow_mut() = None);
    }
}

/// Expert/layer residency policy for Inkling-2-Mini (Task 1).
///
/// - `onecard` (default): the whole model fits one 16 GB card; loop layers and
///   all experts stay on the primary GPU, no cross-card traffic.
/// - `hybrid`: explicit two-card heat-ranked residency (tier plan + decaying
///   heat + mapped pinned host overflow in eager mode).
/// - `flat`: historical flat 30/70 two-card split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Inkling2Residency {
    Onecard,
    Hybrid,
    Flat,
}

impl Inkling2Residency {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Onecard => "onecard",
            Self::Hybrid => "hybrid",
            Self::Flat => "flat",
        }
    }
}

/// Measured fit check for onecard residency: all expert banks must fit in
/// the primary card's free VRAM (with 10% arena headroom). Uses the largest
/// measured per-layer packed bank size times the number of remaining layers
/// so a larger checkpoint fails loudly at load instead of silently spilling.
pub fn onecard_expert_fit_check(
    layer: usize,
    num_layers: usize,
    max_layer_bytes: u64,
    free_b: u64,
    total_b: u64,
    holders: &[VramHolder],
) -> Result<()> {
    let remaining = num_layers.saturating_sub(layer) as u64;
    let need = max_layer_bytes
        .saturating_mul(remaining)
        .saturating_mul(11)
        / 10;
    vram_preflight(need, free_b, total_b, holders, "onecard expert banks on the primary GPU")
        .map_err(|e| grim_core::error::Error::Config(format!("onecard residency: {e}")))
}

/// Parse `GRIM_INKLING2_RESIDENCY` case-insensitively, failing loudly on an
/// unknown value (consistent with `residency_mode`).
pub fn parse_residency(value: Option<&str>) -> std::result::Result<Inkling2Residency, String> {
    let lower = value.map(str::trim).unwrap_or("").to_ascii_lowercase();
    match lower.as_str() {
        "" | "onecard" | "1" | "true" | "on" => Ok(Inkling2Residency::Onecard),
        "hybrid" => Ok(Inkling2Residency::Hybrid),
        "flat" => Ok(Inkling2Residency::Flat),
        other => Err(format!(
            "GRIM_INKLING2_RESIDENCY={other:?}: expected onecard | hybrid | flat"
        )),
    }
}

/// Active residency; an invalid env value defaults to `onecard` in pure
/// predicates (`load_tp` calls [`parse_residency`] so the load fails loudly).
pub fn residency_mode() -> Inkling2Residency {
    parse_residency(std::env::var("GRIM_INKLING2_RESIDENCY").ok().as_deref())
        .unwrap_or(Inkling2Residency::Onecard)
}

/// Default KV capacity cap that leaves decode-graph capture headroom when all
/// Inkling-2-Mini layers/experts live on one 16 GB card.
pub const INKLING2_ONECARD_KV_CAP: usize = 2048;

/// Whether this CLI invocation is the Inkling-2-Mini `.grim` model eligible for
/// the one-card KV arena bound.
pub fn inkling2_onecard_kv_cap_applies(model_path: &str) -> bool {
    residency_mode() == Inkling2Residency::Onecard
        && model_path.to_ascii_lowercase().contains("inkling2mini")
}

pub fn loop_on_primary_enabled() -> bool {
    if residency_mode() == Inkling2Residency::Onecard {
        return true;
    }
    match std::env::var("GRIM_INKLING2_LOOP_ON_PRIMARY").ok().as_deref() {
        Some("1" | "true" | "TRUE" | "on" | "ON") => true,
        Some("0" | "false" | "FALSE" | "off" | "OFF") => false,
        _ => false,
    }
}

/// Adaptive tail-layer spill count: keeps as many post-loop layers on GPU0 as
/// safely fit alongside `capture_scratch` (384 MiB), slack (64 MiB), and the
/// projected `k8v4` KV arena for `kv_cap` (~14 MiB / 1k tokens on GPU0).
/// An explicit numeric `GRIM_INKLING2_TAIL_SPILL` always wins.
pub fn adaptive_tail_spill(post_layers: usize, kv_cap: usize, gpu0_free_mb: u64) -> usize {
    let max_spill = post_layers.saturating_sub(1);
    if max_spill == 0 {
        return 0;
    }
    // Projected GPU0 KV footprint for `k8v4` (measured 14 MiB / 1k tokens).
    let kv_mb = ((kv_cap as u64).saturating_mul(14)) / 1024;
    // Scale from 0 (at 2k/4k when GPU0 has headroom) up to `max_spill` as
    // context grows or GPU0 free VRAM drops.
    let base_spill = if kv_cap <= 8192 {
        2usize
    } else {
        // Each spilled tail layer frees ~200-250 MiB; scale smoothly with
        // projected KV footprint beyond 8k.
        2usize.saturating_add(((kv_mb.saturating_sub(112)) / 256) as usize)
    };
    let pressure_spill = if gpu0_free_mb > 0 && gpu0_free_mb < 12_000 {
        ((12_000 - gpu0_free_mb) / 512) as usize
    } else {
        0usize
    };
    let chosen = base_spill.saturating_add(pressure_spill).min(max_spill);
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!(
            "[inkling2] adaptive_tail_spill: chose {chosen}/{max_spill} (post_layers={post_layers}, kv_cap={kv_cap}, kv_mb={kv_mb}, gpu0_free_mb={gpu0_free_mb})"
        );
    }
    chosen
}

pub fn tail_spill_count(cfg: &Inkling2LoopConfig) -> usize {
    let post_layers = cfg.num_hidden_layers.saturating_sub(cfg.loop_layer_index_end);
    if residency_mode() == Inkling2Residency::Onecard {
        return 0;
    }
    match std::env::var("GRIM_INKLING2_TAIL_SPILL").ok().as_deref() {
        Some(v) if !v.is_empty() && !v.eq_ignore_ascii_case("auto") => {
            if let Ok(n) = v.parse::<usize>() {
                return n.min(post_layers);
            }
        }
        _ => {}
    }
    let kv_cap = std::env::var("GRIM_KV_CACHE_LEN")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 64)
        .unwrap_or(4096);
    let gpu0_free_mb = grim_backend_rocm::vram_info_detailed(0).0 / (1024 * 1024);
    adaptive_tail_spill(post_layers, kv_cap, gpu0_free_mb).min(post_layers)
}

pub fn layer_is_on_secondary(cfg: &Inkling2LoopConfig, phys_layer: usize) -> bool {
    if residency_mode() == Inkling2Residency::Onecard {
        return false;
    }
    let has_gpu1 = grim_backend_rocm::vram_info_detailed(1).2 > 0;
    if !has_gpu1 {
        return false;
    }
    if loop_on_primary_enabled() {
        let post_layers = cfg.num_hidden_layers.saturating_sub(cfg.loop_layer_index_end);
        if post_layers < 2 {
            return false;
        }
        let spill = tail_spill_count(cfg);
        let kept_tail = post_layers.saturating_sub(spill).max(1);
        let actual_spill = post_layers.saturating_sub(kept_tail);
        phys_layer >= cfg.loop_layer_index_end
            && phys_layer < cfg.loop_layer_index_end + actual_spill
    } else {
        placement_secondary_ord(0) != 0
            && phys_layer >= cfg.loop_layer_index_start
            && phys_layer < cfg.loop_layer_index_end
    }
}

pub fn capture_layer_devices(cfg: &Inkling2LoopConfig, base_ord: usize) -> Vec<usize> {
    let loop_ord = placement_secondary_ord(base_ord);
    let post_layers = cfg.num_hidden_layers.saturating_sub(cfg.loop_layer_index_end);
    let mut v = Vec::with_capacity(
        cfg.num_hidden_layers
            + (cfg.loop_layer_index_end - cfg.loop_layer_index_start) * cfg.loop_num_passes,
    );
    if loop_on_primary_enabled() && post_layers >= 2 {
        let spill = tail_spill_count(cfg);
        let kept_tail = post_layers.saturating_sub(spill).max(1);
        let actual_spill = post_layers.saturating_sub(kept_tail);
        v.extend(std::iter::repeat(base_ord).take(cfg.loop_layer_index_start));
        for _ in 0..cfg.loop_num_passes {
            v.extend(
                std::iter::repeat(base_ord)
                    .take(cfg.loop_layer_index_end - cfg.loop_layer_index_start),
            );
        }
        v.extend(std::iter::repeat(1usize).take(actual_spill));
        v.extend(std::iter::repeat(base_ord).take(kept_tail));
        return v;
    }
    v.extend(std::iter::repeat(base_ord).take(cfg.loop_layer_index_start));
    for _ in 0..cfg.loop_num_passes {
        v.extend(std::iter::repeat(loop_ord).take(cfg.loop_layer_index_end - cfg.loop_layer_index_start));
    }
    v.extend(std::iter::repeat(base_ord).take(post_layers));
    v
}

/// Downcast a storage to ROCm (capture path helper).
fn inkling2_rocm_storage(st: &dyn grim_tensor::BackendStorage) -> Option<&grim_backend_rocm::RocmStorage> {
    st.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()
}

impl CausalLm for Inkling2Loop {
    fn new_session(&self) -> Box<dyn SessionT> {
        Box::new(grim_core::session::Session::new(self.device.clone()))
    }

    /// Inkling2Loop carries per-slot short-conv rings and adopted KV arenas.
    /// Overriding this is exactness-critical AND safe only since the M=n graph
    /// rollback rebuilds rings at `keep` rows via `SconvRollbackBuf::restore_at`
    /// (the replay-refreshed per-row history); the pre-window-only snapshot it
    /// used before left the ring phase one row behind the KV frontier and the
    /// next verify window returned garbage (2026-12-24).
    fn has_recurrent_state(&self) -> bool {
        true
    }

    fn small_m_flavor(&self) -> Option<grim_core::small_m::ModelFlavor> {
        grim_core::small_m::ModelFlavor::resolve(
            grim_core::ModelArchitecture::Inkling2Loop,
            self.cfg.num_hidden_layers,
            self.cfg.n_routed_experts,
        )
    }

    fn forward(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        _adapters: &[AdapterHandle],
    ) -> Result<Tensor> {
        let ids_f32 = input_ids.to_vec_f32()?;
        let seq = ids_f32.len();
        let ids: Vec<u32> = ids_f32.iter().map(|&t| t as u32).collect();
        let pos_v: Vec<u32> = positions
            .to_vec_f32()
            .map(|v| v.into_iter().map(|p| p as u32).collect())
            .unwrap_or_else(|_| (0..seq as u32).collect());
        if let Device::Rocm(ord) = self.device {
            return self.forward_rocm(ord as usize, session, &ids, &pos_v);
        }
        let hidden = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;

        // embed (device-resident on ROCm VRAM) + embed norm
        let emb_dev = self.embed.forward(&ids, seq, hidden)?;
        if let Device::Rocm(ord) = self.device {
            grim_backend_rocm::RocmDevice::shared(ord as usize).synchronize();
        }
        let mut x = emb_dev.to_vec_f32()?;
        for v in x.chunks_mut(hidden) {
            let nv = rms_norm(v, Some(&self.embed_norm), eps, hidden);
            v.copy_from_slice(&nv);
        }

        let loop_start = self.cfg.loop_layer_index_start;
        let loop_end = self.cfg.loop_layer_index_end;
        let total_slots = loop_start
            + (loop_end - loop_start) * self.cfg.loop_num_passes
            + (self.cfg.num_hidden_layers - loop_end);

        // Lazily attach per-(layer, pass) KV + sconv state to the session.
        if session
            .model_state()
            .and_then(|s| s.downcast_ref::<Inkling2LoopState>())
            .is_none()
        {
            session.set_model_state(Box::new(Inkling2LoopState::new(total_slots)));
        }
        let mut fallback_state = None;
        let state: &mut Inkling2LoopState = match session
            .model_state_mut()
            .and_then(|s| s.downcast_mut::<Inkling2LoopState>())
        {
            Some(s) => s,
            None => fallback_state.insert(Inkling2LoopState::new(total_slots)),
        };
        // The decode graph ADOPTED the session slots (mem::take at attach):
        // an eager forward here would run on empty slot state and silently
        // corrupt outputs. Fail loudly instead — graph-served callers must
        // route through the m=n decode graph while state is adopted.
        if state.slots.len() != total_slots {
            // Self-healing detach: an eager (multi-token/prefill) forward needs
            // the session's slots back. Return them, restore the capture-time
            // ring phase first, and drop the graph state; the adapter drops the
            // stale DecodeGraph slot on its next call and re-captures fresh.
            eprintln!("[inkling2] eager forward on graph-adopted state; detaching decode graph");
            {
                let mut g = self.graph_state.lock().unwrap();
                if let Some(gs) = g.as_mut() {
                    if gs.pending_restore {
                        if let Some((lens, rings)) = gs.state_snapshot.take() {
                            self.inkling2_apply_state_snapshot(gs, lens, rings);
                        }
                        gs.pending_restore = false;
                    }
                    std::mem::swap(&mut state.slots, &mut gs.slots);
                }
                *g = None;
            }
        }
        // Speculative decoding rollback sync: if pos_v[0] < cached kv_len,
        // truncate all slot KV arenas and restore ShortConv rings back to pos_v[0]
        // with zero recomputation so rejected draft tokens never pollute state.
        if let Some(&first_pos) = pos_v.first() {
            let target_len = first_pos as usize;
            let sconv_restore_on = std::env::var("GRIM_SCONV_RESTORE").as_deref() != Ok("0");
            let sconv_keep = if sconv_restore_on
                && state.last_batch_seq > 1
                && target_len > state.last_batch_base_pos
                && target_len < state.last_batch_base_pos + state.last_batch_seq
                && target_len >= state.last_batch_base_pos
                && target_len < state.last_batch_base_pos + state.last_batch_seq
            {
                Some(target_len - state.last_batch_base_pos)
            } else {
                None
            };
            if std::env::var_os("GRIM_MTP_TRACE").is_some() {
                if let Some(s) = state.slots.first() {
                    eprintln!(
                        "[mtp-trace] stage=state(fwd) pos={target_len} kv_len={:?} keep={:?} last_base={} last_seq={} k_len={} v_len={}",
                        s.gpu_kv.as_ref().map(|a| a.len),
                        sconv_keep,
                        state.last_batch_base_pos,
                        state.last_batch_seq,
                        s.k_sconv_len,
                        s.v_sconv_len,
                    );
                }
            }
            let use_batch_rb = sconv_batch_rb_enabled() && sconv_keep.is_some();
            for slot in state.slots.iter_mut() {
                if let Some(ref mut arena) = slot.gpu_kv {
                    if arena.len > target_len {
                        arena.len = target_len;
                    }
                }
                if slot.pos_cache.len() > target_len {
                    slot.pos_cache.truncate(target_len);
                }
                if slot.k8v4_cache.len() > target_len {
                    slot.k8v4_cache.truncate(target_len);
                }
                if !use_batch_rb {
                    if let Some(keep) = sconv_keep {
                        let s_dev = grim_backend_rocm::RocmDevice::shared(slot.capture_ord.unwrap_or(0));
                        if let (Some(rb), Some(ring)) = (slot.k_sconv_rb.as_ref(), slot.k_sconv_dev.as_deref()) {
                            if let Ok(nl) = rb.restore_at(&s_dev, ring, keep) { slot.k_sconv_len = nl; }
                        }
                        if let (Some(rb), Some(ring)) = (slot.v_sconv_rb.as_ref(), slot.v_sconv_dev.as_deref()) {
                            if let Ok(nl) = rb.restore_at(&s_dev, ring, keep) { slot.v_sconv_len = nl; }
                        }
                        if let (Some(rb), Some(ring)) = (slot.attn_sconv_rb.as_ref(), slot.attn_sconv_dev.as_deref()) {
                            if let Ok(nl) = rb.restore_at(&s_dev, ring, keep) { slot.attn_sconv_len = nl; }
                        }
                        if let (Some(rb), Some(ring)) = (slot.mlp_sconv_rb.as_ref(), slot.mlp_sconv_dev.as_deref()) {
                            if let Ok(nl) = rb.restore_at(&s_dev, ring, keep) { slot.mlp_sconv_len = nl; }
                        }
                    }
                }
            }
            if use_batch_rb {
                if let Some(keep) = sconv_keep {
                    restore_sconv_slots_batch(&mut state.slots, 0, keep, None);
                }
            }
            if seq > 1 {
                state.last_batch_base_pos = target_len;
                state.last_batch_seq = seq;
            } else {
                state.last_batch_seq = 0;
            }
            if std::env::var_os("GRIM_MTP_TRACE").is_some() {
                if let Some(s) = state.slots.first() {
                    eprintln!(
                        "[mtp-trace] stage=state(fwd-post) pos={target_len} kv_len={:?} k_len={} v_len={}",
                        s.gpu_kv.as_ref().map(|a| a.len),
                        s.k_sconv_len,
                        s.v_sconv_len,
                    );
                }
            }
        }
        let mut slot_idx = 0usize;

        // per-position stacks of boundary hidden states: block_states[s] grows at
        // every block boundary
        let mut block_states: Vec<Vec<Vec<f32>>> = vec![Vec::new(); seq];
        for i in 0..loop_start {
            let (nx, nbs) =
                self.run_layer(i, &x, &block_states, seq, &pos_v, None, &mut state.slots[slot_idx])?;
            slot_idx += 1;
            x = nx;
            block_states = nbs;
        }
        let pre_hidden = x.clone();
        let pre_blocks = block_states.clone();
        let n_pre_blocks = pre_blocks[0].len();

        // loop pass 1
        for i in loop_start..loop_end {
            let (nx, nbs) =
                self.run_layer(i, &x, &block_states, seq, &pos_v, None, &mut state.slots[slot_idx])?;
            slot_idx += 1;
            x = nx;
            block_states = nbs;
        }

        // passes 2..N: restart from the pre-loop states, message-gated. The message
        // keys are the previous pass's own appended block states (dropping the first,
        // per the reference `num_pre_loop_blocks + 1:` slice) + the previous hidden.
        for _pass in 1..self.cfg.loop_num_passes {
            let prev_blocks: Vec<Vec<Vec<f32>>> = block_states
                .iter()
                .map(|bs| bs[n_pre_blocks + 1..].to_vec())
                .collect();
            let prev_hidden = x.clone();
            let mut cur_blocks = pre_blocks.clone();
            let mut cur = pre_hidden.clone();
            for (j, li) in (loop_start..loop_end).enumerate() {
                let msgs_raw =
                    self.block_attention(&self.message_queries[j], 4, &prev_blocks, &prev_hidden);
                let msgs = [
                    msgs_raw[0].clone(),
                    msgs_raw[1].clone(),
                    msgs_raw[2].clone(),
                    msgs_raw[3].clone(),
                ];
                let (nc, nbs) = self.run_layer(
                    li,
                    &cur,
                    &cur_blocks,
                    seq,
                    &pos_v,
                    Some(&msgs),
                    &mut state.slots[slot_idx],
                )?;
                slot_idx += 1;
                cur = nc;
                cur_blocks = nbs;
            }
            x = cur;
            block_states = cur_blocks;
        }

        // post-loop layers
        for i in loop_end..self.cfg.num_hidden_layers {
            let (nx, nbs) =
                self.run_layer(i, &x, &block_states, seq, &pos_v, None, &mut state.slots[slot_idx])?;
            slot_idx += 1;
            x = nx;
            block_states = nbs;
        }

        // Capture final hidden state for MTP target slot 48 (post-loop output).
        state.captured_mtp_hiddens.insert(slot_idx, x.clone());

        // Skip output projection on intermediate prefill chunks, and slice to the last
        // token [1, hidden] on causal generation prefill unless full logits are requested.
        let full_logits = session.full_output_logits()
            || std::env::var_os("GRIM_FULL_PREFILL_LOGITS").is_some()
            || std::env::var_os("GRIM_SCORE_FILE").is_some();
        let skip_head = session.skip_output_projection();
        session.set_skip_output_projection(false);
        if skip_head {
            session.advance_pos(seq);
            return Ok(grim_backend_cpu::cpu_tensor(Vec::new(), Shape::new(vec![0])));
        }

        // final per-position pooling + norm + unembed + softcap
        let pooled = self.block_attention(&self.output_query, 1, &block_states, &x)[0].clone();
        let (out_seq, start_s) = if seq > 1 && !full_logits {
            (1usize, seq - 1)
        } else {
            (seq, 0usize)
        };
        let mut normed_all = Vec::with_capacity(out_seq * hidden);
        for s in start_s..seq {
            let normed = rms_norm(
                &pooled[s * hidden..(s + 1) * hidden],
                Some(&self.final_norm),
                eps,
                hidden,
            );
            normed_all.extend_from_slice(&normed);
        }
        let logits = if let Device::Rocm(ord) = self.device {
            let rocm = grim_backend_rocm::RocmDevice::shared(ord as usize);
            let n_cpu = grim_backend_cpu::cpu_tensor(normed_all, Shape::new(vec![out_seq, hidden]));
            let n_dev = grim_nn::modules::move_to_device(&n_cpu, &self.device).unwrap_or(n_cpu);
            let logits_dev = self.unembed.forward(&n_dev)?;
            let full_vocab = logits_dev.shape().dims().last().copied().unwrap_or(self.cfg.vocab_size);
            let (capped_st, _) = rocm.inkling2_logit_softcap(
                logits_dev.storage().as_ref(),
                out_seq,
                full_vocab,
                self.cfg.unpadded_vocab_size,
                self.cfg.final_logit_softcapping,
            )?;
            rocm.synchronize();
            capped_st.to_cpu_vec_f32()?
        } else {
            let logits_full = linear_on_device(&self.device, &self.unembed, &normed_all, out_seq, hidden);
            let full_vocab = logits_full.len() / out_seq.max(1);
            let mut logits = Vec::with_capacity(out_seq * self.cfg.unpadded_vocab_size);
            for s in 0..out_seq {
                let row = &logits_full[s * full_vocab..s * full_vocab + self.cfg.unpadded_vocab_size];
                logits.extend(
                    row.iter()
                        .map(|&l| softcap(l, self.cfg.final_logit_softcapping)),
                );
            }
            logits
        };

        session.advance_pos(seq);
        Ok(grim_backend_cpu::cpu_tensor(
            logits,
            Shape::new(vec![out_seq, self.cfg.unpadded_vocab_size]),
        ))
    }
}

// Vision Tower (`vision_config`, `model.visual.backbone.*`)

/// Image preprocessing settings from `processor_config.json` (`Inkling2ImageProcessor`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Inkling2ImageProcessorConfig {
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub rescale_factor: f32,
    pub base_height: usize,
    pub base_width: usize,
    pub image_token: String,
}

impl Default for Inkling2ImageProcessorConfig {
    fn default() -> Self {
        Self {
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            rescale_factor: 1.0 / 255.0,
            base_height: 40,
            base_width: 40,
            image_token: "<|unused_200054|>".into(),
        }
    }
}

impl Inkling2ImageProcessorConfig {
    /// Normalize interleaved RGB u8 pixels (`[H * W * 3]`) to f32 `[-1, 1]`.
    pub fn preprocess_rgb_u8(&self, rgb: &[u8]) -> Vec<f32> {
        let mut out = Vec::with_capacity(rgb.len());
        for px in rgb.chunks_exact(3) {
            for c in 0..3 {
                let v = px[c] as f32 * self.rescale_factor;
                out.push((v - self.image_mean[c]) / self.image_std[c]);
            }
        }
        out
    }

}

/// Configuration for the Inkling-2-Mini vision encoder (`vision_config` in `config.json`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Inkling2VisionConfig {
    pub hidden_size: usize,
    pub text_hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub mlp_ratio: f32,
    pub native_patch_size: usize,
    pub temporal_patch_size: usize,
    pub adapter_merge_size: usize,
    pub projection_hidden_dim: usize,
    pub posemb_grid_size: usize,
    pub layer_norm_eps: f32,
}

impl Default for Inkling2VisionConfig {
    fn default() -> Self {
        Self {
            hidden_size: 1024,
            text_hidden_size: 2304,
            num_hidden_layers: 23,
            num_attention_heads: 16,
            mlp_ratio: 4.0,
            native_patch_size: 20,
            temporal_patch_size: 2,
            adapter_merge_size: 2,
            projection_hidden_dim: 4096,
            posemb_grid_size: 32,
            layer_norm_eps: 1e-5,
        }
    }
}

impl Inkling2VisionConfig {
    pub fn from_hf(value: &serde_json::Value) -> Option<Self> {
        let v = value.get("vision_config")?;
        let us = |k: &str, d: usize| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(d);
        let fs = |k: &str, d: f32| v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(d);
        Some(Self {
            hidden_size: us("hidden_size", 1024),
            text_hidden_size: us("text_hidden_size", 2304),
            num_hidden_layers: us("num_hidden_layers", 23),
            num_attention_heads: us("num_attention_heads", 16),
            mlp_ratio: fs("mlp_ratio", 4.0),
            native_patch_size: us("native_patch_size", 20),
            temporal_patch_size: us("temporal_patch_size", 2),
            adapter_merge_size: us("adapter_merge_size", 2),
            projection_hidden_dim: us("projection_hidden_dim", 4096),
            posemb_grid_size: us("posemb_grid_size", 32),
            layer_norm_eps: fs("layer_norm_eps", 1e-5),
        })
    }
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32, dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(dim) {
        let mean = row.iter().sum::<f32>() / dim as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for (i, &v) in row.iter().enumerate() {
            out.push((v - mean) * inv * w[i] + b[i]);
        }
    }
    out
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

struct Inkling2VisionLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    ls1: Vec<f32>,
    ls2: Vec<f32>,
    q_w: Vec<f32>,
    q_b: Vec<f32>,
    k_w: Vec<f32>,
    k_b: Vec<f32>,
    v_w: Vec<f32>,
    v_b: Vec<f32>,
    o_w: Vec<f32>,
    o_b: Vec<f32>,
    fc_w: Vec<f32>,
    fc_b: Vec<f32>,
    proj_w: Vec<f32>,
    proj_b: Vec<f32>,
}

/// Inkling-2-Mini ViT vision encoder (`model.visual.backbone.*`).
pub struct Inkling2VisionEncoder {
    pub cfg: Inkling2VisionConfig,
    pub device: Device,
    layers: Vec<Inkling2VisionLayer>,
}

impl Inkling2VisionEncoder {
    pub fn load(device: Device, ws: &WeightSource<'_>, cfg: Inkling2VisionConfig) -> Result<Self> {
        let h = cfg.hidden_size;
        let inter = (h as f32 * cfg.mlp_ratio) as usize;
        let bws = ws.scoped("model").scoped("visual").scoped("backbone").scoped("layers");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let lws = bws.scoped(&i.to_string());
            let aws = lws.scoped("self_attn");
            let mws = lws.scoped("mlp");
            layers.push(Inkling2VisionLayer {
                ln1_w: load_f32(&lws.scoped("ln_1"), "weight", &[h])?,
                ln1_b: load_f32(&lws.scoped("ln_1"), "bias", &[h])?,
                ln2_w: load_f32(&lws.scoped("ln_2"), "weight", &[h])?,
                ln2_b: load_f32(&lws.scoped("ln_2"), "bias", &[h])?,
                ls1: load_f32(&lws.scoped("ls_1"), "gamma", &[h])?,
                ls2: load_f32(&lws.scoped("ls_2"), "gamma", &[h])?,
                q_w: load_f32(&aws.scoped("q_proj"), "weight", &[h, h])?,
                q_b: load_f32(&aws.scoped("q_proj"), "bias", &[h])?,
                k_w: load_f32(&aws.scoped("k_proj"), "weight", &[h, h])?,
                k_b: load_f32(&aws.scoped("k_proj"), "bias", &[h])?,
                v_w: load_f32(&aws.scoped("v_proj"), "weight", &[h, h])?,
                v_b: load_f32(&aws.scoped("v_proj"), "bias", &[h])?,
                o_w: load_f32(&aws.scoped("out_proj"), "weight", &[h, h])?,
                o_b: load_f32(&aws.scoped("out_proj"), "bias", &[h])?,
                fc_w: load_f32(&mws.scoped("c_fc"), "weight", &[inter, h])?,
                fc_b: load_f32(&mws.scoped("c_fc"), "bias", &[inter])?,
                proj_w: load_f32(&mws.scoped("c_proj"), "weight", &[h, inter])?,
                proj_b: load_f32(&mws.scoped("c_proj"), "bias", &[h])?,
            });
        }
        Ok(Self { cfg, device, layers })
    }

    /// Encode pre-embedded patch tokens `[num_tokens, hidden_size]` through all ViT layers.
    pub fn encode_tokens(&self, tokens: &[f32], num_tokens: usize) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads;
        let hd = h / nh;
        let inter = (h as f32 * self.cfg.mlp_ratio) as usize;
        let scale = (hd as f32).sqrt().recip();
        let mut x = tokens.to_vec();

        for layer in &self.layers {
            let n1 = layer_norm(&x, &layer.ln1_w, &layer.ln1_b, self.cfg.layer_norm_eps, h);
            let mut q = linear_device(&self.device, &n1, &layer.q_w, num_tokens, h, h);
            let mut k = linear_device(&self.device, &n1, &layer.k_w, num_tokens, h, h);
            let mut v = linear_device(&self.device, &n1, &layer.v_w, num_tokens, h, h);
            for t in 0..num_tokens {
                for d in 0..h {
                    q[t * h + d] += layer.q_b[d];
                    k[t * h + d] += layer.k_b[d];
                    v[t * h + d] += layer.v_b[d];
                }
            }
            let mut attn = vec![0.0f32; num_tokens * h];
            for head in 0..nh {
                for i in 0..num_tokens {
                    let qi = &q[i * h + head * hd..i * h + (head + 1) * hd];
                    let mut scores = Vec::with_capacity(num_tokens);
                    let mut best = f32::NEG_INFINITY;
                    for j in 0..num_tokens {
                        let kj = &k[j * h + head * hd..j * h + (head + 1) * hd];
                        let s = scale * qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>();
                        if s > best {
                            best = s;
                        }
                        scores.push(s);
                    }
                    let exps: Vec<f32> = scores.iter().map(|s| (s - best).exp()).collect();
                    let inv = 1.0 / exps.iter().sum::<f32>();
                    for (j, &e) in exps.iter().enumerate() {
                        let w = e * inv;
                        let vj = &v[j * h + head * hd..j * h + (head + 1) * hd];
                        for d in 0..hd {
                            attn[i * h + head * hd + d] += w * vj[d];
                        }
                    }
                }
            }
            let o = linear_device(&self.device, &attn, &layer.o_w, num_tokens, h, h);
            for t in 0..num_tokens {
                for d in 0..h {
                    x[t * h + d] += layer.ls1[d] * (o[t * h + d] + layer.o_b[d]);
                }
            }

            let n2 = layer_norm(&x, &layer.ln2_w, &layer.ln2_b, self.cfg.layer_norm_eps, h);
            let mut fc = linear_device(&self.device, &n2, &layer.fc_w, num_tokens, h, inter);
            for t in 0..num_tokens {
                for d in 0..inter {
                    fc[t * inter + d] = gelu(fc[t * inter + d] + layer.fc_b[d]);
                }
            }
            let proj = linear_device(&self.device, &fc, &layer.proj_w, num_tokens, inter, h);
            for t in 0..num_tokens {
                for d in 0..h {
                    x[t * h + d] += layer.ls2[d] * (proj[t * h + d] + layer.proj_b[d]);
                }
            }
        }
        Ok(x)
    }
}

// MTP Speculative Decoding Head (`mtp_config`, `mtp.safetensors`)

/// Configuration for the Inkling-2-Mini Multi-Token Prediction (MTP) draft head.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Inkling2MtpConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window_size: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub target_layer_ids: Vec<usize>,
}

impl Default for Inkling2MtpConfig {
    fn default() -> Self {
        Self {
            hidden_size: 2304,
            num_hidden_layers: 3,
            num_attention_heads: 24,
            num_key_value_heads: 8,
            head_dim: 128,
            intermediate_size: 9216,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            sliding_window_size: 1024,
            block_size: 8,
            markov_rank: 256,
            target_layer_ids: vec![5, 23, 41, 48],
        }
    }
}

impl Inkling2MtpConfig {
    pub fn from_hf(value: &serde_json::Value) -> Option<Self> {
        let m = value.get("mtp_config")?;
        let us = |k: &str, d: usize| m.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(d);
        let fs = |k: &str, d: f32| m.get(k).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(d);
        let target_layer_ids = m
            .get("target_layer_ids")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
            .unwrap_or_else(|| vec![5, 23, 41, 48]);
        Some(Self {
            hidden_size: us("hidden_size", 2304),
            num_hidden_layers: us("num_hidden_layers", 3),
            num_attention_heads: us("num_attention_heads", 24),
            num_key_value_heads: us("num_key_value_heads", 8),
            head_dim: us("head_dim", 128),
            intermediate_size: us("intermediate_size", 9216),
            rms_norm_eps: fs("rms_norm_eps", 1e-6),
            rope_theta: fs("rope_theta", 1_000_000.0),
            sliding_window_size: us("sliding_window_size", 1024),
            block_size: us("block_size", 8),
            markov_rank: us("markov_rank", 256),
            target_layer_ids,
        })
    }
}

struct Inkling2MtpLayer {
    input_norm: Vec<f32>,
    dflare_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    q_proj: Linear,
    k_proj: Linear,
    k_proj_ctx: Linear,
    v_proj: Linear,
    v_proj_ctx: Linear,
    o_proj: Linear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    k_norm_ctx: Vec<f32>,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    /// Sliding-window attention (strata trains draft layers with is_swa = {1,0,1}):
    /// when set, context keys are limited to the last `swa_window` rows.
    swa: bool,
}

struct Inkling2MarkovHead {
    dflare_norm: Vec<f32>,  // [H]
    markov_w1: Vec<f32>,    // [vocab, rank]
    rnn_proj: Linear,       // [3*rank, 2*H + 2*rank] GPU-resident
    rnn_bias: Vec<f32>,     // [3*rank]
    hidden_out: Linear,     // [H, rank] GPU-resident
    hidden_bias: Vec<f32>,  // [H]
    rank: usize,
    vocab: usize,
}

struct DflashGraphState {
    depth: usize,
    dev_cap: usize,
    ordinal: usize,
    exec: *mut std::ffi::c_void,
    step0_emb_dev: Box<dyn grim_tensor::BackendStorage>,
    step0_tok_dev: Box<dyn grim_tensor::BackendStorage>,
    #[allow(dead_code)]
    emb_tmp_dev: Box<dyn grim_tensor::BackendStorage>,
    step_pos_dev: Box<dyn grim_tensor::BackendStorage>,
    ctx_len_dev: Box<dyn grim_tensor::BackendStorage>,
    draft_out_ids_dev: Box<dyn grim_tensor::BackendStorage>,
    #[allow(dead_code)]
    x_dev: Box<dyn grim_tensor::BackendStorage>,
    prev_state_dev: Box<dyn grim_tensor::BackendStorage>,
}

unsafe impl Send for DflashGraphState {}
unsafe impl Sync for DflashGraphState {}

impl Drop for DflashGraphState {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            let _dg = grim_backend_rocm::device::util::DeviceGuard::set(self.ordinal as i32);
            unsafe {
                let _ = grim_backend_rocm::hipGraphExecDestroy(self.exec);
            }
            self.exec = std::ptr::null_mut();
        }
    }
}

struct Inkling2MtpKvCache {
    k_ctx: Vec<Vec<f32>>, // [n_layers][cached_len * nkv * hd]
    v_ctx: Vec<Vec<f32>>, // [n_layers][cached_len * nkv * hd]
    cached_len: usize,
    /// Persistent device-resident context KV buffers (`[dev_cap, nkv*hd]`).
    k_ctx_dev: Vec<Option<Box<dyn grim_tensor::BackendStorage>>>,
    v_ctx_dev: Vec<Option<Box<dyn grim_tensor::BackendStorage>>>,
    /// Persistent device-resident draft self-KV buffers (`[max_depth, nkv*hd]`).
    k_self_dev: Vec<Option<Box<dyn grim_tensor::BackendStorage>>>,
    v_self_dev: Vec<Option<Box<dyn grim_tensor::BackendStorage>>>,
    dev_cap: usize,
    self_cap: usize,
    /// Reusable draft step scratch buffers (`GRIM_SCONV_BATCH_RB=1`).
    argmax_out_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    ring_head_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    q_rope_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    k_rope_dev: Option<Box<dyn grim_tensor::BackendStorage>>,
    attn_out_dev: Option<Tensor>,
    /// Captured `depth`-step `dflash` HIP graph (`GRIM_DFLASH_GRAPH=1`).
    dflash_graph: Option<DflashGraphState>,
    dflash_graph_failed: bool,
}

fn apply_rope_neox_f32(buf: &mut [f32], seq: usize, n_heads: usize, hd: usize, pos_start: usize, theta: f32) {
    let half = hd / 2;
    for s in 0..seq {
        let pos = (pos_start + s) as f32;
        for head in 0..n_heads {
            let base = (s * n_heads + head) * hd;
            for i in 0..half {
                let freq = theta.powf(-(2.0 * i as f32) / (hd as f32));
                let ang = pos * freq;
                let (sin_a, cos_a) = ang.sin_cos();
                let x0 = buf[base + i];
                let x1 = buf[base + half + i];
                buf[base + i] = x0 * cos_a - x1 * sin_a;
                buf[base + half + i] = x0 * sin_a + x1 * cos_a;
            }
        }
    }
}

/// DSpark GGUF Markov head (`joint_proj` + `markov_w2` logit delta).
pub struct Inkling2DsparkMarkov {
    dflare_norm: Vec<f32>, // [H]
    markov_w1: Vec<f32>,   // [vocab, rank]
    joint_proj: Linear,    // [2*H + 2*rank, 3*rank]
    joint_bias: Vec<f32>,  // [3*rank]
    markov_w2: Linear,     // [rank, vocab]
    markov_w2_bias: Vec<f32>, // [vocab]
    rank: usize,
    vocab: usize,
}

/// Inkling-2-Mini 3-layer DFlare MTP speculative draft head (`mtp.safetensors`).
pub struct Inkling2MtpHead {
    pub cfg: Inkling2MtpConfig,
    pub device: Device,
    fuse_weight: Vec<f32>, // [n_targets, n_targets] (softmax logits per row)
    mask_embed: Option<Vec<f32>>, // [H] or [7*H] for DSpark GGUF
    norm: Option<Vec<f32>>, // [H] final RMSNorm before unembed
    markov: Option<Inkling2MarkovHead>,
    dspark_markov: Option<Inkling2DsparkMarkov>,
    /// Optional Neutrino-2 `dflash` draft-to-target token map (`d2t[32826]`).
    #[allow(dead_code)]
    d2t: Option<Vec<u32>>,
    /// Optional Neutrino-2 `dflash` recurrent state norm×gate (`rec_norm.weight`).
    #[allow(dead_code)]
    rec_norm: Option<Vec<f32>>,
    /// Optional Neutrino-2 `dflash` step bias (`token_embd_norm.bias`).
    #[allow(dead_code)]
    step_bias: Option<Vec<f32>>,
    /// Optional Neutrino-2 `dflash` 32,826-token output head (`output.weight`).
    draft_output: Option<Linear>,
    /// Optional Neutrino-2 `dflash` 32,826-token draft embedding table (`draft_embd.weight`).
    draft_embd: Option<Embedding>,
    /// Reverse lookup `target_token_id -> draft_token_id` built from `d2t`.
    t2d: Option<std::collections::HashMap<u32, u32>>,
    /// Per-channel context fusion weights from Neutrino-2 `dflash`
    /// (`blk.{0..3}.ctx_mix.weight` + `markov_ctx_mix.weight`, each `[nt, H]`).
    ctx_mix_ch: Option<Vec<Vec<f32>>>,
    /// Neutrino-2 `dflash` step-0 context norm×gate (`markov_ctx_norm.weight == input_dflare_norm * gate_tgt`).
    markov_ctx_norm: Option<Vec<f32>>,
    /// Neutrino-2 `dflash` token embedding norm weight (`token_embd_norm.weight`).
    step_norm: Option<Vec<f32>>,
    layers: Vec<Inkling2MtpLayer>,
    /// Rows a sliding-window draft layer attends (sliding_window_size + 1).
    swa_window: usize,
    /// Device copies of the draft head's RMSNorm weight vectors (uploaded once).
    norm_dev_cache: std::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<dyn grim_tensor::BackendStorage>>>,
    /// GRIM_DRAFT_TRACE=1 op-level host/device trace buffers (empty otherwise).
    trace_host: std::sync::Mutex<Vec<(String, Vec<f32>)>>,
    trace_dev: std::sync::Mutex<Vec<(String, Vec<f32>)>>,
    kv_cache: std::sync::Mutex<Inkling2MtpKvCache>,
    /// Taps of the last PREFILL forward (base_pos 0, seq>1). A single-token
    /// step-0 forward overwrites `last_mtp_hiddens` before the first draft
    /// call, which would leave the draft ctx KV seeded with 1 row instead of
    /// the whole prompt (observed: degenerate drafts, acceptance ~0.3/step).
    prefill_taps: std::sync::Mutex<Option<(usize, Vec<Vec<f32>>)>>,
}

impl Inkling2MtpHead {
    pub fn load(device: Device, ws: &WeightSource<'_>, cfg: Inkling2MtpConfig) -> Result<Self> {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let nt = cfg.target_layer_ids.len().max(1);
        let fuse_weight = load_f32(ws, "fuse_weight", &[nt, nt])?;
        let mask_embed = if ws.has_tensor("mask_embed") {
            load_f32(ws, "mask_embed", &[h]).ok()
        } else {
            None
        };
        let norm = if ws.scoped("norm").has_tensor("weight") {
            load_f32(&ws.scoped("norm"), "weight", &[h]).ok()
        } else {
            None
        };
        let mws = ws.scoped("markov_head");
        let markov = if mws.scoped("rnn_proj").has_tensor("weight") {
            let rank = cfg.markov_rank;
            let rnn_in = 2 * h + 2 * rank;
            let vocab = 201024usize;
            (|| -> Result<Inkling2MarkovHead> {
                Ok(Inkling2MarkovHead {
                    dflare_norm: load_f32(&mws.scoped("dflare_norm"), "weight", &[h])?,
                    markov_w1: load_f32(&mws.scoped("markov_w1"), "weight", &[vocab, rank])?,
                    rnn_proj: Linear::load_shape(&mws.scoped("rnn_proj"), [rnn_in, 3 * rank])?,
                    rnn_bias: load_f32(&mws.scoped("rnn_proj"), "bias", &[3 * rank])?,
                    hidden_out: Linear::load_shape(&mws.scoped("hidden_out"), [rank, h])?,
                    hidden_bias: load_f32(&mws.scoped("hidden_out"), "bias", &[h])?,
                    rank,
                    vocab,
                })
            })()
            .ok()
        } else {
            None
        };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let lws = ws.scoped("layers").scoped(&i.to_string());
            let aws = lws.scoped("self_attn");
            let mws = lws.scoped("mlp");
            layers.push(Inkling2MtpLayer {
                input_norm: load_f32(&lws.scoped("input_layernorm"), "weight", &[h])?,
                dflare_norm: load_f32(&lws.scoped("dflare_norm"), "weight", &[h])?,
                post_attn_norm: load_f32(&lws.scoped("post_attention_layernorm"), "weight", &[h])?,
                q_proj: Linear::load_shape(&aws.scoped("q_proj"), [h, q_dim])?,
                k_proj: Linear::load_shape(&aws.scoped("k_proj"), [h, kv_dim])?,
                k_proj_ctx: Linear::load_shape(&aws.scoped("k_proj_ctx"), [h, kv_dim])?,
                v_proj: Linear::load_shape(&aws.scoped("v_proj"), [h, kv_dim])?,
                v_proj_ctx: Linear::load_shape(&aws.scoped("v_proj_ctx"), [h, kv_dim])?,
                o_proj: Linear::load_shape(&aws.scoped("o_proj"), [q_dim, h])?,
                q_norm: load_f32(&aws.scoped("q_norm"), "weight", &[cfg.head_dim])?,
                k_norm: load_f32(&aws.scoped("k_norm"), "weight", &[cfg.head_dim])?,
                k_norm_ctx: load_f32(&aws.scoped("k_norm_ctx"), "weight", &[cfg.head_dim])?,
                gate_proj: Linear::load_shape(&mws.scoped("gate_proj"), [h, inter])?,
                up_proj: Linear::load_shape(&mws.scoped("up_proj"), [h, inter])?,
                down_proj: Linear::load_shape(&mws.scoped("down_proj"), [inter, h])?,
                // strata trains the 3 draft layers with is_swa = {1, 0, 1}
                swa: i % 2 == 0,
            });
        }
        let n_layers = layers.len();
        // strata: SWA layers see window = sliding_window_size + 1 rows
        let swa_window = cfg.sliding_window_size + 1;
        Ok(Self {
            cfg,
            device,
            fuse_weight,
            mask_embed,
            norm,
            markov,
            dspark_markov: None,
            d2t: None,
            rec_norm: None,
            step_bias: None,
            draft_output: None,
            draft_embd: None,
            t2d: None,
            ctx_mix_ch: None,
            markov_ctx_norm: None,
            step_norm: None,
            layers,
            swa_window,
            prefill_taps: std::sync::Mutex::new(None),
            norm_dev_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
            trace_host: std::sync::Mutex::new(Vec::new()),
            trace_dev: std::sync::Mutex::new(Vec::new()),
            kv_cache: std::sync::Mutex::new(Inkling2MtpKvCache {
                k_ctx: vec![Vec::new(); n_layers],
                v_ctx: vec![Vec::new(); n_layers],
                cached_len: 0,
                k_ctx_dev: (0..n_layers).map(|_| None).collect(),
                v_ctx_dev: (0..n_layers).map(|_| None).collect(),
                k_self_dev: (0..n_layers).map(|_| None).collect(),
                v_self_dev: (0..n_layers).map(|_| None).collect(),
                dev_cap: 0,
                self_cap: 0,
                argmax_out_dev: None,
                ring_head_dev: None,
                q_rope_dev: None,
                k_rope_dev: None,
                attn_out_dev: None,
                dflash_graph: None,
                dflash_graph_failed: false,
            }),
        })
    }

    /// Load a standalone DSpark GGUF (`dspark-Inkling-2-Mini-Q8_0.gguf`) into
    /// `Inkling2MtpHead`. The 3 transformer layers, per-layer `ctx_mix`,
    /// `output_norm`, and `mask_embd` map 1-to-1 onto `Inkling2MtpHead`.
    pub fn load_dspark_gguf_path(
        device: Device,
        path: &str,
        cfg: Inkling2MtpConfig,
    ) -> Result<Self> {
        let gguf = grim_format::tprov::GgufProvider::open(path)
            .map_err(|e| grim_tensor::error::Error::Backend(format!("dspark gguf open '{path}': {e}")))?;
        let ws = WeightSource::root(&gguf, device.clone());
        let mut cfg = cfg;
        let is_dflash = ws.has_tensor("d2t") && ws.scoped("draft_embd").has_tensor("weight");
        if is_dflash {
            // slot_idx is 1-based after `slot_idx += 1`: pass 0/1/2 exits (post L17) = 18, 30, 42; final = 48.
            cfg.target_layer_ids = vec![18, 30, 42, 48];
        }
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let nt = cfg.target_layer_ids.len().max(1);

        // Assemble fuse_weight [nt, nt] (scalar DSpark) OR ctx_mix_ch [nt][nt*H] (per-channel dflash).
        let mut fuse_weight = vec![0.0f32; nt * nt];
        let mut ctx_mix_ch_vec: Option<Vec<Vec<f32>>> = if is_dflash {
            Some(Vec::with_capacity(nt))
        } else {
            None
        };
        for i in 0..cfg.num_hidden_layers.min(nt) {
            let key = format!("blk.{i}.ctx_mix");
            if ws.scoped(&key).has_tensor("weight") {
                if let Some(ref mut ch) = ctx_mix_ch_vec {
                    if let Ok(mat) = load_f32(&ws.scoped(&key), "weight", &[nt, h]) {
                        ch.push(mat);
                    }
                } else if let Ok(row) = load_f32(&ws.scoped(&key), "weight", &[nt]) {
                    fuse_weight[i * nt..(i + 1) * nt].copy_from_slice(&row);
                }
            }
        }
        if nt > cfg.num_hidden_layers && ws.scoped("markov_ctx_mix").has_tensor("weight") {
            let row_idx = cfg.num_hidden_layers;
            if let Some(ref mut ch) = ctx_mix_ch_vec {
                if let Ok(mat) = load_f32(&ws.scoped("markov_ctx_mix"), "weight", &[nt, h]) {
                    ch.push(mat);
                }
            } else if let Ok(row) = load_f32(&ws.scoped("markov_ctx_mix"), "weight", &[nt]) {
                fuse_weight[row_idx * nt..(row_idx + 1) * nt].copy_from_slice(&row);
            }
        }
        let ctx_mix_ch = ctx_mix_ch_vec.filter(|v| v.len() == nt);

        // mask_embd.weight is [7, h] (GGUF dims (2304, 7)); keep all 7 slots for per-k lookup.
        let mask_embed = if ws.scoped("mask_embd").has_tensor("weight") {
            load_f32(&ws.scoped("mask_embd"), "weight", &[7, h]).ok()
        } else {
            None
        };
        let norm = if ws.scoped("output_norm").has_tensor("weight") {
            load_f32(&ws.scoped("output_norm"), "weight", &[h]).ok()
        } else {
            None
        };
        let dflash_iq4nl = is_dflash
            && std::env::var("GRIM_DFLASH_IQ4NL").ok().as_deref() != Some("0");
        let load_dflash_lin = |lws: &WeightSource<'_>, in_f: usize, out_f: usize| -> Result<Linear> {
            if dflash_iq4nl && in_f % 32 == 0 {
                if let Ok(vals) = load_f32(lws, "weight", &[out_f, in_f]) {
                    if let Ok(lin) = crate::neutrino2_loader::linear_q40_from_f32(&vals, out_f, in_f, &device) {
                        return Ok(lin);
                    }
                }
            }
            Ok(Linear::load_shape(lws, [in_f, out_f])?)
        };
        let (dspark_markov, d2t, rec_norm, step_bias, draft_output, draft_embd, t2d, markov_ctx_norm, step_norm) = if ws.scoped("joint_proj").has_tensor("weight")
            && ws.scoped("markov_w2").has_tensor("weight")
            && ws.scoped("markov_w1").has_tensor("weight")
        {
            let rank = 256usize;
            let rnn_in = 2 * h + 2 * rank;
            let vocab = 200058usize;
            let dm = match (|| -> Result<Inkling2DsparkMarkov> {
                Ok(Inkling2DsparkMarkov {
                    dflare_norm: load_f32(&ws.scoped("markov_ctx_norm"), "weight", &[h])?,
                    markov_w1: load_f32(&ws.scoped("markov_w1"), "weight", &[vocab, rank])?,
                    joint_proj: Linear::load_shape(&ws.scoped("joint_proj"), [rnn_in, 3 * rank])?,
                    joint_bias: load_f32(&ws.scoped("joint_proj"), "bias", &[3 * rank])?,
                    markov_w2: Linear::load_shape(&ws.scoped("markov_w2"), [rank, vocab])?,
                    markov_w2_bias: load_f32(&ws.scoped("markov_w2"), "bias", &[vocab])?,
                    rank,
                    vocab,
                })
            })() {
                Ok(dm) => {
                    eprintln!("[inkling2] Loaded DSpark Markov head (rank={rank}, vocab={vocab})");
                    Some(dm)
                }
                Err(e) => {
                    eprintln!("[inkling2] WARNING: failed to load DSpark Markov head: {e}");
                    None
                }
            };
            (dm, None, None, None, None, None, None, None, None)
        } else if is_dflash {
            let d2t_vec = ws.get_raw_packed("d2t").ok().map(|raw| {
                raw.bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect::<Vec<u32>>()
            });
            let t2d_map = d2t_vec.as_ref().map(|v| {
                v.iter()
                    .enumerate()
                    .map(|(di, &ti)| (ti, di as u32))
                    .collect::<std::collections::HashMap<u32, u32>>()
            });
            let rec_n = load_f32(&ws.scoped("rec_norm"), "weight", &[h]).ok();
            let step_b = load_f32(&ws.scoped("token_embd_norm"), "bias", &[h]).ok();
            let step_n = load_f32(&ws.scoped("token_embd_norm"), "weight", &[h]).ok();
            let mcn = load_f32(&ws.scoped("markov_ctx_norm"), "weight", &[h]).ok();
            let d_vocab = d2t_vec.as_ref().map(|v| v.len()).unwrap_or(0);
            let d_out = if d_vocab > 0 && ws.scoped("output").has_tensor("weight") {
                load_dflash_lin(&ws.scoped("output"), h, d_vocab).ok()
            } else {
                None
            };
            let d_emb = if d_vocab > 0 {
                Embedding::load(&ws.scoped("draft_embd"), d_vocab, h).ok()
            } else {
                None
            };
            eprintln!(
                "[neutrino] loaded eagle3_v2 dflash head (taps={:?}, d2t={d_vocab}, draft_embd={}, draft_output={}, markov_ctx_norm={}, rec_norm={}, step_norm={}, step_bias={})",
                cfg.target_layer_ids,
                d_emb.is_some(),
                d_out.is_some(),
                mcn.is_some(),
                rec_n.is_some(),
                step_n.is_some(),
                step_b.is_some()
            );
            (None, d2t_vec, rec_n, step_b, d_out, d_emb, t2d_map, mcn, step_n)
        } else {
            eprintln!("[inkling2] WARNING: DSpark GGUF missing joint_proj/markov_w1/markov_w2");
            (None, None, None, None, None, None, None, None, None)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let lws = ws.scoped(&format!("blk.{i}"));
            layers.push(Inkling2MtpLayer {
                input_norm: load_f32(&lws.scoped("attn_norm"), "weight", &[h])?,
                dflare_norm: load_f32(&lws.scoped("ctx_norm"), "weight", &[h])?,
                post_attn_norm: load_f32(&lws.scoped("ffn_norm"), "weight", &[h])?,
                q_proj: load_dflash_lin(&lws.scoped("attn_q"), h, q_dim)?,
                k_proj: load_dflash_lin(&lws.scoped("attn_k"), h, kv_dim)?,
                k_proj_ctx: load_dflash_lin(&lws.scoped("attn_k_ctx"), h, kv_dim)?,
                v_proj: load_dflash_lin(&lws.scoped("attn_v"), h, kv_dim)?,
                v_proj_ctx: load_dflash_lin(&lws.scoped("attn_v_ctx"), h, kv_dim)?,
                o_proj: load_dflash_lin(&lws.scoped("attn_output"), q_dim, h)?,
                q_norm: load_f32(&lws.scoped("attn_q_norm"), "weight", &[cfg.head_dim])?,
                k_norm: load_f32(&lws.scoped("attn_k_norm"), "weight", &[cfg.head_dim])?,
                k_norm_ctx: load_f32(&lws.scoped("attn_k_ctx_norm"), "weight", &[cfg.head_dim])?,
                gate_proj: load_dflash_lin(&lws.scoped("ffn_gate"), h, inter)?,
                up_proj: load_dflash_lin(&lws.scoped("ffn_up"), h, inter)?,
                down_proj: load_dflash_lin(&lws.scoped("ffn_down"), inter, h)?,
                swa: i % 2 == 0,
            });
        }
        let n_layers = layers.len();
        let swa_window = cfg.sliding_window_size + 1;
        Ok(Self {
            cfg,
            device,
            fuse_weight,
            mask_embed,
            norm,
            markov: None,
            dspark_markov,
            d2t,
            rec_norm,
            step_bias,
            draft_output,
            draft_embd,
            t2d,
            ctx_mix_ch,
            markov_ctx_norm,
            step_norm,
            layers,
            swa_window,
            prefill_taps: std::sync::Mutex::new(None),
            norm_dev_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
            trace_host: std::sync::Mutex::new(Vec::new()),
            trace_dev: std::sync::Mutex::new(Vec::new()),
            kv_cache: std::sync::Mutex::new(Inkling2MtpKvCache {
                k_ctx: vec![Vec::new(); n_layers],
                v_ctx: vec![Vec::new(); n_layers],
                cached_len: 0,
                k_ctx_dev: (0..n_layers).map(|_| None).collect(),
                v_ctx_dev: (0..n_layers).map(|_| None).collect(),
                k_self_dev: (0..n_layers).map(|_| None).collect(),
                v_self_dev: (0..n_layers).map(|_| None).collect(),
                dev_cap: 0,
                self_cap: 0,
                argmax_out_dev: None,
                ring_head_dev: None,
                q_rope_dev: None,
                k_rope_dev: None,
                attn_out_dev: None,
                dflash_graph: None,
                dflash_graph_failed: false,
            }),
        })
    }

    /// Remember the prefill forward's taps for ctx seeding.
    pub fn set_prefill_taps(&self, base_pos: usize, taps: Vec<Vec<f32>>) {
        *self.prefill_taps.lock().unwrap_or_else(|e| e.into_inner()) = Some((base_pos, taps));
    }

    /// Seed the draft ctx KV with the prefill taps when the cache is cold and
    /// the current call only carries the step-0 single-token row. The seed pass
    /// reuses forward_draft_at (its block output is discarded); the caller's
    /// own forward_draft_at call then truncates to its base_pos and re-extends,
    /// so positions stay consistent.
    pub fn ensure_ctx_seeded(&self, cur_ctx_rows: usize, cur_base_pos: usize) {
        let cold = self
            .kv_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cached_len
            == 0;
        if !cold || cur_ctx_rows >= 2 {
            return;
        }
        let stored = self.prefill_taps.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some((base_pos, taps)) = stored else {
            return;
        };
        if taps.is_empty() || taps.iter().any(|t| t.is_empty()) {
            return;
        }
        let refs: Vec<&[f32]> = taps.iter().map(|v| v.as_slice()).collect();
        let rows = refs.first().map(|r| r.len() / self.cfg.hidden_size).unwrap_or(1);
        if self.ctx_mix_ch.is_some() {
            let _ = self.ingest_dflash_ctx(&refs, base_pos, rows);
        } else {
            let empty_embeds = vec![0.0f32; self.cfg.hidden_size];
            let _ = self.forward_draft_at(&refs, base_pos, rows, &empty_embeds);
        }
        let _ = cur_base_pos;
    }

    /// Run the 3-layer DFlare MTP head given fused target context `[ctx_seq, H]` at `base_pos`
    /// and draft token embeddings `[draft_seq, H]`, returning draft hidden states `[draft_seq, H]`.
    pub fn forward_draft(&self, target_hiddens: &[&[f32]], draft_embeds: &[f32]) -> Result<Vec<f32>> {
        let rows = target_hiddens.first().map(|t| t.len() / self.cfg.hidden_size).unwrap_or(1);
        self.forward_draft_at(target_hiddens, 0, rows, draft_embeds)
    }

    pub fn forward_draft_at(
        &self,
        target_hiddens: &[&[f32]],
        base_pos: usize,
        committed_rows: usize,
        draft_embeds: &[f32],
    ) -> Result<Vec<f32>> {
        let trace_on = std::env::var("GRIM_DRAFT_TRACE").as_deref() == Ok("1");
        if trace_on {
            *self.trace_host.lock().unwrap_or_else(|e| e.into_inner()) = Vec::new();
            *self.trace_dev.lock().unwrap_or_else(|e| e.into_inner()) = Vec::new();
        }
        if std::env::var("GRIM_DRAFT_PARITY").as_deref() == Ok("1")
            && matches!(self.device, Device::Rocm(_))
        {
            // Both paths mutate the shared KV cache; run the host path first,
            // snapshot it, run the device path, and diff the outputs.
            let host = self.forward_draft_at_host(target_hiddens, base_pos, committed_rows, draft_embeds)?;
            let kv_snapshot = {
                let kv = self.kv_cache.lock().unwrap_or_else(|e| e.into_inner());
                (kv.cached_len, kv.k_ctx.clone(), kv.v_ctx.clone())
            };
            let dev = self.forward_draft_at_device(target_hiddens, base_pos, committed_rows, draft_embeds)?;
            if trace_on {
                self.dump_draft_trace();
            }
            // FAIL-LOUD: f32::max hides NaN (max(0, NaN)=0) — count non-finite
            // explicitly or an all-NaN device output reads as perfect parity.
            let host_bad = host.iter().filter(|v| !v.is_finite()).count();
            let dev_bad = dev.iter().filter(|v| !v.is_finite()).count();
            let max_diff = host
                .iter()
                .zip(&dev)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            // Relative scale: the device arm's batched GEMMs (BF16-hilo WMMA)
            // legitimately differ from the host arm's per-call fp32 tile by
            // ~1e-3 relative on large-magnitude rows, amplified ~10x through
            // 3 draft layers. Gate on rel diff (with an absolute floor so a
            // near-zero output can't pass vacuously), not raw max|d|.
            let host_scale = host.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let rel_diff = max_diff / host_scale.max(1.0);
            let len_ok = host.len() == dev.len();
            // Per-row diff: row 0 vs later rows separates a position/KV bug
            // (all rows wrong) from a block-attention bug (row >= 1 only).
            let hdim = self.cfg.hidden_size.max(1);
            let mut row_msg = String::new();
            if len_ok && host.len() >= hdim {
                for r in 0..(host.len() / hdim).min(8) {
                    let d = host[r * hdim..(r + 1) * hdim]
                        .iter()
                        .zip(&dev[r * hdim..(r + 1) * hdim])
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    row_msg.push_str(&format!(" r{r}={d:.4}"));
                }
            }
            eprintln!(
                "[draft-parity] len_ok={len_ok} nonfinite host={host_bad} dev={dev_bad} max|host-dev|={max_diff:.5} rel={rel_diff:.6} host_scale={host_scale:.3} rows={} base_pos={base_pos} committed={committed_rows}{row_msg}",
                host.len() / hdim,
            );
            assert!(
                len_ok && host_bad == 0 && dev_bad == 0 && rel_diff < 2e-2,
                "[draft-parity] FAIL len_ok={len_ok} host_nonfinite={host_bad} dev_nonfinite={dev_bad} max_diff={max_diff} rel={rel_diff} (tol rel 2e-2)",
            );
            {
                let mut kv = self.kv_cache.lock().unwrap_or_else(|e| e.into_inner());
                kv.cached_len = kv_snapshot.0;
                kv.k_ctx = kv_snapshot.1;
                kv.v_ctx = kv_snapshot.2;
            }
            return Ok(host);
        }
        // Device-resident pipeline on ROCm: projections/rmsnorms run on the GPU
        // with ~3 transfers per layer instead of ~12 sync'd round trips.
        // OPT-IN (GRIM_DRAFT_DEVICE=1): a numeric divergence vs the host path
        // is still being hunted — acceptance measured 0.33 vs 0.67 on the host
        // path, so this is NOT default until parity is proven.
        if std::env::var("GRIM_DRAFT_DEVICE").as_deref() == Ok("1")
            && matches!(self.device, Device::Rocm(_))
        {
            return self.forward_draft_at_device(target_hiddens, base_pos, committed_rows, draft_embeds);
        }
        self.forward_draft_at_host(target_hiddens, base_pos, committed_rows, draft_embeds)
    }

    /// True sequential `eagle3_v2` draft head (`neutrino-2-draft.gguf`):
    /// 1. Appends `committed_rows` of `target_hiddens` into the 3 layers' context KV
    ///    using per-channel `ctx_mix_ch[li]` (`fuse_ch_weight * tap_norms`) + `ctx_norm`.
    /// 2. Computes step 0 state: `rms_norm(sum_t ctx_mix_ch[3][t] * rms_norm(tap_t[last]), markov_ctx_norm)`.
    /// 3. Runs `depth` sequential steps (`seq=1` each) with per-layer windows `[1024, 8192, 1024]`,
    ///    causal self-KV over draft steps `0..=step`, `draft_output[32826]` + `d2t` mapping,
    ///    and `rec_norm * rms_norm(prev_h)` recurrence for `step > 0`.
    /// Seed the `eagle3_v2` (`dflash`) context KV cache using per-channel
    /// `ctx_mix_ch` (`blk.{0..2}.ctx_mix.weight`) + `dflare_norm` + RoPE.
    pub fn ingest_dflash_ctx(
        &self,
        target_hiddens: &[&[f32]],
        base_pos: usize,
        committed_rows: usize,
    ) -> Result<()> {
        let Some(ch_all) = &self.ctx_mix_ch else {
            return Ok(());
        };
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let theta = self.cfg.rope_theta;
        let nt = self.cfg.target_layer_ids.len().min(target_hiddens.len());
        let ctx_seq = committed_rows.max(1).min(
            target_hiddens
                .first()
                .map(|t| t.len() / h)
                .unwrap_or(0)
                .max(1),
        );
        let kv_row = nkv * hd;
        let mut kv = self.kv_cache.lock().unwrap_or_else(|e| e.into_inner());
        if kv.cached_len > base_pos {
            for l in 0..kv.k_ctx.len() {
                kv.k_ctx[l].truncate(base_pos * kv_row);
                kv.v_ctx[l].truncate(base_pos * kv_row);
            }
            kv.cached_len = base_pos;
        }
        let normed_taps: Vec<Vec<f32>> = target_hiddens
            .iter()
            .take(nt)
            .map(|th| rms_norm(&th[..ctx_seq * h], None, eps, h))
            .collect();
        for (li, layer) in self.layers.iter().enumerate() {
            let mut ctx = vec![0.0f32; ctx_seq * h];
            let ch_mat = &ch_all[li];
            for (ti, tn) in normed_taps.iter().enumerate() {
                let w_row = &ch_mat[ti * h..(ti + 1) * h];
                for r in 0..ctx_seq {
                    let dst = &mut ctx[r * h..(r + 1) * h];
                    let src = &tn[r * h..(r + 1) * h];
                    for d in 0..h {
                        dst[d] += w_row[d] * src[d];
                    }
                }
            }
            let cn = rms_norm(&ctx, Some(&layer.dflare_norm), eps, h);
            let k_ctx_new = linear_on_device(&self.device, &layer.k_proj_ctx, &cn, ctx_seq, h);
            let v_ctx_new = linear_on_device(&self.device, &layer.v_proj_ctx, &cn, ctx_seq, h);
            let mut kc_new = rms_norm(&k_ctx_new, Some(&layer.k_norm_ctx), eps, hd);
            apply_rope_neox_f32(&mut kc_new, ctx_seq, nkv, hd, base_pos, theta);
            kv.k_ctx[li].extend_from_slice(&kc_new);
            kv.v_ctx[li].extend_from_slice(&v_ctx_new);
        }
        kv.cached_len = base_pos + ctx_seq;
        Ok(())
    }

/// Returns `true` when `GRIM_DFLASH_GRAPH` (Lever K: capture all `depth`
/// `dflash` draft steps in a single `hipGraphExec_t`) is enabled (default ON).
#[inline]
fn dflash_graph_enabled() -> bool {
    !matches!(
        std::env::var("GRIM_DFLASH_GRAPH").ok().as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Returns `true` when `GRIM_DFLASH_GPU_CTX` (Lever J: on-device `dflash`
/// `ctx_mix` + `dflare_norm` + `k/v_proj_ctx` + `k_norm_ctx` + `slot_rope`
/// directly into persistent `k_ctx_dev`/`v_ctx_dev`) is enabled (default ON).
#[inline]
fn dflash_gpu_ctx_enabled() -> bool {
    !matches!(
        std::env::var("GRIM_DFLASH_GPU_CTX").ok().as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Returns `true` when `GRIM_DFLASH_GPU_TAPS` (Lever Q: skip D2H copy of
/// graph-captured MTP taps and feed `gs.mtp_taps_dev` directly into
/// `forward_dflash_sequential`) is enabled (default ON).
#[inline]
fn dflash_gpu_taps_enabled() -> bool {
    !matches!(
        std::env::var("GRIM_DFLASH_GPU_TAPS").ok().as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

    pub fn forward_dflash_sequential(
        &self,
        target_embed: &Embedding,
        target_hiddens: &[&[f32]],
        tap_dev: Option<&[&dyn grim_tensor::BackendStorage]>,
        base_pos: usize,
        committed_rows: usize,
        mut cur_tok: u32,
        depth: usize,
    ) -> Result<Vec<u32>> {
        let (Some(ch_all), Some(d_out), Some(d2t)) =
            (&self.ctx_mix_ch, &self.draft_output, &self.d2t)
        else {
            return Ok(Vec::new());
        };
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let nh = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let groups = nh / nkv;
        let inter = self.cfg.intermediate_size;
        let scale = (hd as f32).sqrt().recip();
        let theta = self.cfg.rope_theta;
        let nt = self.cfg.target_layer_ids.len().min(
            tap_dev.map(|d| d.len()).unwrap_or(target_hiddens.len()),
        );
        let ctx_seq = committed_rows.max(1).min(
            if let Some(d) = tap_dev {
                d.first().map(|t| t.shape().elem_count() / h).unwrap_or(0).max(1)
            } else {
                target_hiddens
                    .first()
                    .map(|t| t.len() / h)
                    .unwrap_or(0)
                    .max(1)
            },
        );
        let kv_row = nkv * hd;
        let mut kv = self.kv_cache.lock().unwrap_or_else(|e| e.into_inner());
        if kv.cached_len > base_pos {
            for l in 0..kv.k_ctx.len() {
                kv.k_ctx[l].truncate(base_pos * kv_row);
                kv.v_ctx[l].truncate(base_pos * kv_row);
            }
            kv.cached_len = base_pos;
        }
        let rocm_opt = match &self.device {
            Device::Rocm(o) => Some(grim_backend_rocm::RocmDevice::shared(*o as usize)),
            _ => None,
        };
        let use_gpu_ctx = rocm_opt.is_some()
            && Self::dflash_gpu_ctx_enabled()
            && nt <= 4
            && sconv_batch_rb_enabled();
        let mut prev_state_dev: Option<Tensor> = None;
        let mut state = vec![0.0f32; h];

        if use_gpu_ctx {
            let rocm = rocm_opt.as_ref().unwrap();
            use grim_tensor::{CoreTensorOps, MemoryOps};
            // Ensure persistent device KV buffers cover `base_pos + ctx_seq` and `depth`.
            let need_dev_kv = base_pos + ctx_seq;
            let need_realloc = kv.dev_cap < need_dev_kv
                || kv.self_cap < depth
                || kv.k_ctx_dev.len() != self.layers.len()
                || kv.k_ctx_dev.iter().any(|o| o.is_none());
            if need_realloc {
                let new_cap = need_dev_kv.next_power_of_two().max(1024);
                let new_self = depth.max(8);
                let mut new_k = Vec::with_capacity(self.layers.len());
                let mut new_v = Vec::with_capacity(self.layers.len());
                let mut new_ks = Vec::with_capacity(self.layers.len());
                let mut new_vs = Vec::with_capacity(self.layers.len());
                for li in 0..self.layers.len() {
                    let kb = rocm.zeros(&Shape::new(vec![new_cap, kv_row]), grim_tensor::DType::F32)?;
                    let vb = rocm.zeros(&Shape::new(vec![new_cap, kv_row]), grim_tensor::DType::F32)?;
                    let ksb = rocm.zeros(&Shape::new(vec![new_self, kv_row]), grim_tensor::DType::F32)?;
                    let vsb = rocm.zeros(&Shape::new(vec![new_self, kv_row]), grim_tensor::DType::F32)?;
                    let prev_rows = kv.cached_len.min(base_pos).min(kv.k_ctx_dev.get(li).and_then(|o| o.as_ref()).map(|_| kv.dev_cap).unwrap_or(0));
                    if prev_rows > 0 {
                        if let (Some(ok), Some(ov)) = (kv.k_ctx_dev.get(li).and_then(|o| o.as_ref()), kv.v_ctx_dev.get(li).and_then(|o| o.as_ref())) {
                            let bytes = prev_rows * kv_row * 4;
                            let _ = rocm.copy_bytes_into(kb.as_ref(), 0, ok.as_ref(), 0, bytes);
                            let _ = rocm.copy_bytes_into(vb.as_ref(), 0, ov.as_ref(), 0, bytes);
                        }
                    } else if base_pos > 0 && kv.k_ctx[li].len() >= base_pos * kv_row {
                        let bytes = base_pos * kv_row * 4;
                        if let (Ok(ku), Ok(vu)) = (
                            rocm.from_cpu(&kv.k_ctx[li][..base_pos * kv_row], &Shape::new(vec![base_pos, kv_row]), grim_tensor::DType::F32),
                            rocm.from_cpu(&kv.v_ctx[li][..base_pos * kv_row], &Shape::new(vec![base_pos, kv_row]), grim_tensor::DType::F32),
                        ) {
                            let _ = rocm.copy_bytes_into(kb.as_ref(), 0, ku.as_ref(), 0, bytes);
                            let _ = rocm.copy_bytes_into(vb.as_ref(), 0, vu.as_ref(), 0, bytes);
                        }
                    }
                    new_k.push(Some(kb));
                    new_v.push(Some(vb));
                    new_ks.push(Some(ksb));
                    new_vs.push(Some(vsb));
                }
                kv.k_ctx_dev = new_k;
                kv.v_ctx_dev = new_v;
                kv.k_self_dev = new_ks;
                kv.v_self_dev = new_vs;
                kv.dev_cap = new_cap;
                kv.self_cap = new_self;
            }
            // Upload (or read directly on-device via Lever Q) + RMSNorm the 4 target tap states on GPU.
            let mut tap_ptrs = [0u64; 4];
            let mut _tap_keep: Vec<Tensor> = Vec::with_capacity(nt);
            if let Some(d_taps) = tap_dev {
                for (ti, st) in d_taps.iter().take(nt).enumerate() {
                    let tn = rocm.inkling2_rmsnorm(*st, None, ctx_seq, h, eps)?;
                    let tnt = self.wrap_box(tn.0, ctx_seq, h);
                    tap_ptrs[ti] = tnt.storage().device_ptr().unwrap_or(0);
                    _tap_keep.push(tnt);
                }
            } else {
                for (ti, th) in target_hiddens.iter().take(nt).enumerate() {
                    let raw = self.draft_upload(&th[..ctx_seq * h], ctx_seq, h)?;
                    let tn = rocm.inkling2_rmsnorm(raw.storage().as_ref(), None, ctx_seq, h, eps)?;
                    let tnt = self.wrap_box(tn.0, ctx_seq, h);
                    tap_ptrs[ti] = tnt.storage().device_ptr().unwrap_or(0);
                    _tap_keep.push(tnt);
                }
            }
            let pos_list: Vec<f32> = (0..ctx_seq).map(|s| f32::from_bits((base_pos + s) as u32)).collect();
            let pos_ctx_dev = rocm.from_cpu(&pos_list, &Shape::new(vec![ctx_seq]), grim_tensor::DType::F32)?;
            let pos_ctx_ptr = pos_ctx_dev.device_ptr().unwrap_or(0);
            let stream = rocm.active_stream().cast();
            let off_bytes = base_pos * kv_row * 4;
            let ctx_bytes = ctx_seq * kv_row * 4;
            for (li, layer) in self.layers.iter().enumerate() {
                let ch_t = self.draft_norm_weight_tensor(&format!("ch{li}"), &ch_all[li])?;
                let df_t = self.draft_norm_weight_tensor(&format!("df{li}"), &layer.dflare_norm)?;
                let cn_buf = alloc_f32_fast(rocm, &Shape::new(vec![ctx_seq, h]))?;
                grim_backend_rocm::kernels::dflash2::launch_dflash_ctx_mix_norm_on_stream(
                    rocm,
                    tap_ptrs[0], tap_ptrs[1], tap_ptrs[2], tap_ptrs[3],
                    ch_t.storage().device_ptr().unwrap_or(0),
                    df_t.storage().device_ptr().unwrap_or(0),
                    cn_buf.device_ptr().unwrap_or(0),
                    ctx_seq as i32, h as i32, nt as i32, eps, stream,
                )?;
                let cn_t = self.wrap_box(cn_buf, ctx_seq, h);
                let kc_raw = layer.k_proj_ctx.forward(&cn_t)?;
                let vc_raw = layer.v_proj_ctx.forward(&cn_t)?;
                let w_knc = self.draft_norm_weight_tensor(&format!("knc{li}"), &layer.k_norm_ctx)?;
                let kc_norm = rocm.inkling2_rmsnorm(kc_raw.storage().as_ref(), Some(w_knc.storage().as_ref()), ctx_seq * nkv, hd, eps)?;
                let kb = kv.k_ctx_dev[li].as_ref().unwrap();
                let vb = kv.v_ctx_dev[li].as_ref().unwrap();
                grim_backend_rocm::kernels::dflash2::launch_dflash2_slot_rope_on_stream(
                    rocm,
                    kc_norm.0.device_ptr().unwrap_or(0),
                    pos_ctx_ptr,
                    kb.device_ptr().unwrap_or(0) + off_bytes as u64,
                    ctx_seq as i32, nkv as i32, hd as i32, theta, stream,
                )?;
                let _ = rocm.copy_bytes_into(vb.as_ref(), off_bytes, vc_raw.storage().as_ref(), 0, ctx_bytes);
            }
            // Step-0 context state from `markov_ctx_mix` + `markov_ctx_norm` on GPU.
            let last_r = ctx_seq.saturating_sub(1);
            let last_off = (last_r * h * 4) as u64;
            let st_buf = alloc_f32_fast(rocm, &Shape::new(vec![1, h]))?;
            let ch3_t = self.draft_norm_weight_tensor("ch3", &ch_all[self.layers.len()])?;
            let mcn_ptr = if let Some(ref mcn) = self.markov_ctx_norm {
                self.draft_norm_weight_tensor("mcn", mcn)?.storage().device_ptr().unwrap_or(0)
            } else {
                0u64
            };
            grim_backend_rocm::kernels::dflash2::launch_dflash_ctx_mix_norm_on_stream(
                rocm,
                if tap_ptrs[0] != 0 { tap_ptrs[0] + last_off } else { 0 },
                if tap_ptrs[1] != 0 { tap_ptrs[1] + last_off } else { 0 },
                if tap_ptrs[2] != 0 { tap_ptrs[2] + last_off } else { 0 },
                if tap_ptrs[3] != 0 { tap_ptrs[3] + last_off } else { 0 },
                ch3_t.storage().device_ptr().unwrap_or(0),
                mcn_ptr,
                st_buf.device_ptr().unwrap_or(0),
                1, h as i32, nt as i32, eps, stream,
            )?;
            prev_state_dev = Some(self.wrap_box(st_buf, 1, h));
            kv.cached_len = base_pos + ctx_seq;
        } else {
            // Pre-normalize the 4 target tap states once for `ctx_seq` rows.
            let normed_taps: Vec<Vec<f32>> = target_hiddens
                .iter()
                .take(nt)
                .map(|th| rms_norm(&th[..ctx_seq * h], None, eps, h))
                .collect();

            // Update context KV cache for all 3 layers.
            for (li, layer) in self.layers.iter().enumerate() {
                let mut ctx = vec![0.0f32; ctx_seq * h];
                let ch_mat = &ch_all[li];
                for (ti, tn) in normed_taps.iter().enumerate() {
                    let w_row = &ch_mat[ti * h..(ti + 1) * h];
                    for r in 0..ctx_seq {
                        let dst = &mut ctx[r * h..(r + 1) * h];
                        let src = &tn[r * h..(r + 1) * h];
                        for d in 0..h {
                            dst[d] += w_row[d] * src[d];
                        }
                    }
                }
                let cn = rms_norm(&ctx, Some(&layer.dflare_norm), eps, h);
                let k_ctx_new = linear_on_device(&self.device, &layer.k_proj_ctx, &cn, ctx_seq, h);
                let v_ctx_new = linear_on_device(&self.device, &layer.v_proj_ctx, &cn, ctx_seq, h);
                let mut kc_new = rms_norm(&k_ctx_new, Some(&layer.k_norm_ctx), eps, hd);
                apply_rope_neox_f32(&mut kc_new, ctx_seq, nkv, hd, base_pos, theta);
                kv.k_ctx[li].extend_from_slice(&kc_new);
                kv.v_ctx[li].extend_from_slice(&v_ctx_new);
            }
            kv.cached_len = base_pos + ctx_seq;

            // Step-0 context state from `markov_ctx_mix` (`ch_all[3]`) + `markov_ctx_norm`.
            let last_r = ctx_seq.saturating_sub(1);
            let mut mix0 = vec![0.0f32; h];
            if let Some(ch3) = ch_all.get(self.layers.len()) {
                for (ti, tn) in normed_taps.iter().enumerate() {
                    let w_row = &ch3[ti * h..(ti + 1) * h];
                    let src = &tn[last_r * h..(last_r + 1) * h];
                    for d in 0..h {
                        mix0[d] += w_row[d] * src[d];
                    }
                }
            }
            state = rms_norm(&mix0, self.markov_ctx_norm.as_deref(), eps, h);
        }

        let draft_pos = base_pos + ctx_seq;
        let windows = [1024usize, 8192usize, 1024usize];
        let mut self_k: Vec<Vec<f32>> = vec![Vec::new(); self.layers.len()];
        let mut self_v: Vec<Vec<f32>> = vec![Vec::new(); self.layers.len()];
        let mut preds = Vec::with_capacity(depth);
        let d_vocab = d2t.len();

        let use_reuse_scratch = sconv_batch_rb_enabled();
        let argmax_out_dev = if let Some(rocm) = &rocm_opt {
            use grim_tensor::CoreTensorOps;
            if use_reuse_scratch {
                if kv.argmax_out_dev.is_none() {
                    kv.argmax_out_dev = rocm.zeros(&Shape::new(vec![1]), grim_tensor::DType::U32).ok();
                }
                if kv.ring_head_dev.is_none() {
                    kv.ring_head_dev = rocm.from_cpu(&[f32::from_bits(0u32)], &Shape::new(vec![1]), grim_tensor::DType::F32).ok();
                }
                if kv.q_rope_dev.is_none() {
                    kv.q_rope_dev = rocm.zeros(&Shape::new(vec![nh, hd]), grim_tensor::DType::F32).ok();
                }
                if kv.k_rope_dev.is_none() {
                    kv.k_rope_dev = rocm.zeros(&Shape::new(vec![nkv, hd]), grim_tensor::DType::F32).ok();
                }
                if kv.attn_out_dev.is_none() {
                    if let Ok(b) = rocm.zeros(&Shape::new(vec![1, nh * hd]), grim_tensor::DType::F32) {
                        kv.attn_out_dev = Some(self.wrap_box(b, 1, nh * hd));
                    }
                }
                None
            } else {
                rocm.zeros(&Shape::new(vec![1]), grim_tensor::DType::U32).ok()
            }
        } else {
            None
        };
        // Persistent `k_ctx_dev`/`v_ctx_dev` (incremental append of `ctx_seq` rows only)
        // + persistent `k_self_dev`/`v_self_dev` for split-KV wave attention on `rocm:0`.
        let need_dev_kv = base_pos + ctx_seq;
        let use_dev_kv = if use_gpu_ctx {
            true
        } else if let Some(rocm) = &rocm_opt {
            use grim_tensor::{CoreTensorOps, MemoryOps};
            let need_realloc = kv.dev_cap < need_dev_kv
                || kv.self_cap < depth
                || kv.k_ctx_dev.len() != self.layers.len()
                || kv.k_ctx_dev.iter().any(|o| o.is_none());
            if need_realloc {
                let new_cap = need_dev_kv.next_power_of_two().max(1024);
                let new_self = depth.max(8);
                let mut ok = true;
                let mut new_k = Vec::with_capacity(self.layers.len());
                let mut new_v = Vec::with_capacity(self.layers.len());
                let mut new_ks = Vec::with_capacity(self.layers.len());
                let mut new_vs = Vec::with_capacity(self.layers.len());
                for li in 0..self.layers.len() {
                    let total_rows = kv.k_ctx[li].len() / kv_row;
                    match (
                        rocm.zeros(&Shape::new(vec![new_cap, kv_row]), grim_tensor::DType::F32),
                        rocm.zeros(&Shape::new(vec![new_cap, kv_row]), grim_tensor::DType::F32),
                        rocm.zeros(&Shape::new(vec![new_self, kv_row]), grim_tensor::DType::F32),
                        rocm.zeros(&Shape::new(vec![new_self, kv_row]), grim_tensor::DType::F32),
                    ) {
                        (Ok(kb), Ok(vb), Ok(ksb), Ok(vsb)) => {
                            if total_rows > 0 {
                                if let (Ok(ku), Ok(vu)) = (
                                    rocm.from_cpu(&kv.k_ctx[li], &Shape::new(vec![total_rows, kv_row]), grim_tensor::DType::F32),
                                    rocm.from_cpu(&kv.v_ctx[li], &Shape::new(vec![total_rows, kv_row]), grim_tensor::DType::F32),
                                ) {
                                    let bytes = total_rows * kv_row * 4;
                                    let _ = rocm.copy_bytes_into(kb.as_ref(), 0, ku.as_ref(), 0, bytes);
                                    let _ = rocm.copy_bytes_into(vb.as_ref(), 0, vu.as_ref(), 0, bytes);
                                }
                            }
                            new_k.push(Some(kb));
                            new_v.push(Some(vb));
                            new_ks.push(Some(ksb));
                            new_vs.push(Some(vsb));
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    kv.k_ctx_dev = new_k;
                    kv.v_ctx_dev = new_v;
                    kv.k_self_dev = new_ks;
                    kv.v_self_dev = new_vs;
                    kv.dev_cap = new_cap;
                    kv.self_cap = new_self;
                }
                ok
            } else {
                let off_bytes = base_pos * kv_row * 4;
                let row_bytes = ctx_seq * kv_row * 4;
                for li in 0..self.layers.len() {
                    if let (Some(kb), Some(vb)) = (kv.k_ctx_dev[li].as_ref(), kv.v_ctx_dev[li].as_ref()) {
                        let ks = &kv.k_ctx[li][base_pos * kv_row..(base_pos + ctx_seq) * kv_row];
                        let vs = &kv.v_ctx[li][base_pos * kv_row..(base_pos + ctx_seq) * kv_row];
                        if let (Ok(ku), Ok(vu)) = (
                            rocm.from_cpu(ks, &Shape::new(vec![ctx_seq, kv_row]), grim_tensor::DType::F32),
                            rocm.from_cpu(vs, &Shape::new(vec![ctx_seq, kv_row]), grim_tensor::DType::F32),
                        ) {
                            let _ = rocm.copy_bytes_into(kb.as_ref(), off_bytes, ku.as_ref(), 0, row_bytes);
                            let _ = rocm.copy_bytes_into(vb.as_ref(), off_bytes, vu.as_ref(), 0, row_bytes);
                        }
                    }
                }
                true
            }
        } else {
            false
        };

        // Lever K (`GRIM_DFLASH_GRAPH=1`): capture & replay all `depth` draft
        // steps in a single `hipGraphExec_t` when `total_ctx <= 1024` (constant
        // base pointers on `k_ctx_dev`/`v_ctx_dev`) and `draft_embd` is F32.
        let total_ctx_now = base_pos + ctx_seq;
        let can_dflash_graph = rocm_opt.is_some()
            && Self::dflash_graph_enabled()
            && !kv.dflash_graph_failed
            && use_dev_kv
            && total_ctx_now <= 1024
            && depth >= 1
            && depth <= 8
            && kv.ring_head_dev.is_some()
            && kv.q_rope_dev.is_some()
            && kv.attn_out_dev.is_some()
            && self
                .draft_embd
                .as_ref()
                .map(|de| {
                    de.weight.dtype() == grim_tensor::DType::F32
                        && de.weight.storage().device_ptr().is_some()
                })
                .unwrap_or(false);
        if can_dflash_graph {
            let rocm = rocm_opt.as_ref().unwrap();
            use grim_tensor::{CoreTensorOps, MemoryOps};
            let stream = rocm.active_stream();
            let de = self.draft_embd.as_ref().unwrap();
            let emb_w_ptr = de.weight.storage().device_ptr().unwrap_or(0);
            let step_norm_ptr = if let Some(ref sn) = self.step_norm {
                self.draft_norm_weight_tensor("step_norm", sn)?.storage().device_ptr().unwrap_or(0)
            } else {
                0u64
            };
            let step_bias_ptr = if let Some(ref sb) = self.step_bias {
                self.draft_norm_weight_tensor("step_bias", sb)?.storage().device_ptr().unwrap_or(0)
            } else {
                0u64
            };
            let need_init = match kv.dflash_graph.as_ref() {
                Some(g) => g.depth != depth || g.dev_cap != kv.dev_cap || g.ordinal != rocm.ordinal(),
                None => true,
            };
            if need_init {
                kv.dflash_graph = None;
                let step0_emb_dev = rocm.zeros(&Shape::new(vec![1, h]), grim_tensor::DType::F32)?;
                let step0_tok_dev = rocm.zeros(&Shape::new(vec![1]), grim_tensor::DType::F32)?;
                let emb_tmp_dev = rocm.zeros(&Shape::new(vec![1, h]), grim_tensor::DType::F32)?;
                let step_pos_dev = rocm.zeros(&Shape::new(vec![8]), grim_tensor::DType::F32)?;
                let ctx_len_dev = rocm.zeros(&Shape::new(vec![1]), grim_tensor::DType::F32)?;
                let draft_out_ids_dev = rocm.zeros(&Shape::new(vec![8]), grim_tensor::DType::U32)?;
                let x_dev = rocm.zeros(&Shape::new(vec![1, h]), grim_tensor::DType::F32)?;
                let ps_dev = rocm.zeros(&Shape::new(vec![1, h]), grim_tensor::DType::F32)?;
                let ring_head_ptr = kv.ring_head_dev.as_ref().and_then(|b| b.device_ptr()).unwrap_or(0);
                let q_rope_ptr = kv.q_rope_dev.as_ref().and_then(|b| b.device_ptr()).unwrap_or(0);
                let attn_out_t = kv.attn_out_dev.as_ref().unwrap().clone();
                let attn_out_ptr = attn_out_t.storage().device_ptr().unwrap_or(0);
                let x_t = Tensor::new(
                    std::sync::Arc::from(rocm.zeros(&Shape::new(vec![1, h]), grim_tensor::DType::F32)?),
                    Shape::new(vec![1, h]),
                    grim_tensor::DType::F32,
                    grim_tensor::QuantProvenance::default(),
                    self.device.clone(),
                );
                let _ = &x_dev;
                let run_body = || -> Result<()> {
                    let x_ptr = x_t.storage().device_ptr().unwrap_or(0);
                    let ps_ptr = ps_dev.device_ptr().unwrap_or(0);
                    let out_ids_base = draft_out_ids_dev.device_ptr().unwrap_or(0);
                    let pos_base = step_pos_dev.device_ptr().unwrap_or(0);
                    let ctx_len_ptr = ctx_len_dev.device_ptr().unwrap_or(0);
                    for s in 0..depth {
                        let emb_ptr = if s == 0 {
                            step0_emb_dev.device_ptr().unwrap_or(0)
                        } else {
                            let mut wp = emb_w_ptr;
                            let mut op = emb_tmp_dev.device_ptr().unwrap_or(0);
                            let mut ip = out_ids_base + ((s - 1) * 4) as u64;
                            let mut dm = h as i32;
                            let mut tot = h as i32;
                            let mut params = [
                                grim_backend_rocm::arg(&mut wp),
                                grim_backend_rocm::arg(&mut op),
                                grim_backend_rocm::arg(&mut ip),
                                grim_backend_rocm::arg(&mut dm),
                                grim_backend_rocm::arg(&mut tot),
                            ];
                            let _ = rocm.launch_compute_kernel_on_stream(
                                "grim_embedding",
                                grim_backend_rocm::HipDim3::new((h as u32).div_ceil(256), 1, 1),
                                grim_backend_rocm::HipDim3::new(256, 1, 1),
                                &mut params,
                                stream.cast::<std::ffi::c_void>(),
                                0,
                            )?;
                            emb_tmp_dev.device_ptr().unwrap_or(0)
                        };
                        grim_backend_rocm::kernels::dflash2::launch_dflash_step_norm_bias_add_on_stream(
                            rocm, emb_ptr, step_norm_ptr, step_bias_ptr, ps_ptr, x_ptr, h as i32, eps, stream.cast(),
                        )?;
                        let pos_ptr = pos_base + (s * 4) as u64;
                        let self_off = s * kv_row * 4;
                        let kv_bytes = kv_row * 4;
                        for (li, layer) in self.layers.iter().enumerate() {
                            let w_in = self.draft_norm_weight_tensor(&format!("in{li}"), &layer.input_norm)?;
                            let xn = rocm.inkling2_rmsnorm(x_t.storage().as_ref(), Some(w_in.storage().as_ref()), 1, h, eps)?;
                            let xn_t = self.wrap_box(xn.0, 1, h);
                            let share_qkv = grim_backend_rocm::RocmDevice::iq4nl_rows_hv4_enabled()
                                && h % 32 == 0
                                && matches!(layer.q_proj.weight.dtype().storage, grim_tensor::dtype::Storage::KQuant(grim_tensor::dtype::KQuantScheme::IQ4NL))
                                && matches!(layer.k_proj.weight.dtype().storage, grim_tensor::dtype::Storage::KQuant(grim_tensor::dtype::KQuantScheme::IQ4NL))
                                && matches!(layer.v_proj.weight.dtype().storage, grim_tensor::dtype::Storage::KQuant(grim_tensor::dtype::KQuantScheme::IQ4NL));
                            let xn_q81: Option<Tensor> = if share_qkv {
                                let q81_dt = grim_tensor::dtype::DType {
                                    arith: grim_tensor::dtype::ArithType::U8,
                                    storage: grim_tensor::dtype::Storage::Native,
                                };
                                let buf = grim_backend_rocm::RocmStorage::alloc_gpu(
                                    &Shape::new(vec![(h / 32) * 36]),
                                    q81_dt.clone(),
                                    &rocm.allocator_handle(),
                                    rocm.ordinal(),
                                )?;
                                let src_r = grim_backend_rocm::as_rocm(xn_t.storage().as_ref())?;
                                rocm.launch_quantize_q8_1(src_r, &buf, 1, h)?;
                                Some(Tensor::new(std::sync::Arc::new(buf), Shape::new(vec![1, h]), q81_dt, grim_tensor::QuantProvenance::default(), self.device.clone()))
                            } else { None };
                            let xn_lin = xn_q81.as_ref().unwrap_or(&xn_t);
                            let q_dev = layer.q_proj.forward(xn_lin)?;
                            let k_dev = layer.k_proj.forward(xn_lin)?;
                            let v_dev = layer.v_proj.forward(xn_lin)?;
                            let w_qn = self.draft_norm_weight_tensor(&format!("qn{li}"), &layer.q_norm)?;
                            let w_kn = self.draft_norm_weight_tensor(&format!("kn{li}"), &layer.k_norm)?;
                            let qn = rocm.inkling2_rmsnorm(q_dev.storage().as_ref(), Some(w_qn.storage().as_ref()), nh, hd, eps)?;
                            let kn = rocm.inkling2_rmsnorm(k_dev.storage().as_ref(), Some(w_kn.storage().as_ref()), nkv, hd, eps)?;
                            let kb = kv.k_ctx_dev[li].as_ref().unwrap();
                            let vb = kv.v_ctx_dev[li].as_ref().unwrap();
                            let ksb = kv.k_self_dev[li].as_ref().unwrap();
                            let vsb = kv.v_self_dev[li].as_ref().unwrap();
                            let win = windows.get(li).copied().unwrap_or(1024);
                            grim_backend_rocm::kernels::dflash2::launch_dflash2_slot_rope_on_stream(
                                rocm, qn.0.device_ptr().unwrap_or(0), pos_ptr, q_rope_ptr,
                                1, nh as i32, hd as i32, theta, stream.cast(),
                            )?;
                            grim_backend_rocm::kernels::dflash2::launch_dflash2_slot_rope_on_stream(
                                rocm, kn.0.device_ptr().unwrap_or(0), pos_ptr, ksb.device_ptr().unwrap_or(0) + self_off as u64,
                                1, nkv as i32, hd as i32, theta, stream.cast(),
                            )?;
                            rocm.copy_bytes_into(vsb.as_ref(), self_off, v_dev.storage().as_ref(), 0, kv_bytes)?;
                            grim_backend_rocm::kernels::dflash2::launch_dflash2_window_attn_splitkv_devlen_self_on_stream(
                                rocm,
                                q_rope_ptr,
                                kb.device_ptr().unwrap_or(0),
                                vb.device_ptr().unwrap_or(0),
                                ksb.device_ptr().unwrap_or(0),
                                vsb.device_ptr().unwrap_or(0),
                                attn_out_ptr,
                                1,
                                (s + 1) as i32,
                                win.max(1) as i32,
                                ctx_len_ptr,
                                ring_head_ptr,
                                nh as i32,
                                nkv as i32,
                                hd as i32,
                                stream.cast(),
                            )?;
                            let o_dev = layer.o_proj.forward(&attn_out_t)?;
                            let w_pa = self.draft_norm_weight_tensor(&format!("pa{li}"), &layer.post_attn_norm)?;
                            let mn = rocm.inkling2_add_rmsnorm(x_t.storage().as_ref(), o_dev.storage().as_ref(), Some(w_pa.storage().as_ref()), 1, h, eps)?;
                            let mn_t = self.wrap_box(mn.0, 1, h);
                            let share_gu = grim_backend_rocm::RocmDevice::iq4nl_rows_hv4_enabled()
                                && h % 32 == 0
                                && matches!(layer.gate_proj.weight.dtype().storage, grim_tensor::dtype::Storage::KQuant(grim_tensor::dtype::KQuantScheme::IQ4NL))
                                && matches!(layer.up_proj.weight.dtype().storage, grim_tensor::dtype::Storage::KQuant(grim_tensor::dtype::KQuantScheme::IQ4NL));
                            let mn_q81: Option<Tensor> = if share_gu {
                                let q81_dt = grim_tensor::dtype::DType {
                                    arith: grim_tensor::dtype::ArithType::U8,
                                    storage: grim_tensor::dtype::Storage::Native,
                                };
                                let buf = grim_backend_rocm::RocmStorage::alloc_gpu(
                                    &Shape::new(vec![(h / 32) * 36]),
                                    q81_dt.clone(),
                                    &rocm.allocator_handle(),
                                    rocm.ordinal(),
                                )?;
                                let src_r = grim_backend_rocm::as_rocm(mn_t.storage().as_ref())?;
                                rocm.launch_quantize_q8_1(src_r, &buf, 1, h)?;
                                Some(Tensor::new(std::sync::Arc::new(buf), Shape::new(vec![1, h]), q81_dt, grim_tensor::QuantProvenance::default(), self.device.clone()))
                            } else { None };
                            let mn_lin = mn_q81.as_ref().unwrap_or(&mn_t);
                            let gate_dev = layer.gate_proj.forward(mn_lin)?;
                            let up_dev = layer.up_proj.forward(mn_lin)?;
                            let sw_dev = rocm.silu_mul(gate_dev.storage().as_ref(), up_dev.storage().as_ref(), &Shape::new(vec![1, inter]))?.0;
                            let sw_t = self.wrap_box(sw_dev, 1, inter);
                            let down_dev = layer.down_proj.forward(&sw_t)?;
                            rocm.inkling2_add_inplace(x_t.storage().as_ref(), down_dev.storage().as_ref(), h)?;
                        }
                        let h_normed_t = if let Some(ref nw) = self.norm {
                            let w_fin = self.draft_norm_weight_tensor("final", nw)?;
                            let fin = rocm.inkling2_rmsnorm(x_t.storage().as_ref(), Some(w_fin.storage().as_ref()), 1, h, eps)?;
                            self.wrap_box(fin.0, 1, h)
                        } else {
                            x_t.clone()
                        };
                        let logits_dev = d_out.forward(&h_normed_t)?;
                        let lp = logits_dev.storage().device_ptr().unwrap_or(0);
                        let _ = rocm.gpu_argmax_into_dev(lp, d_vocab, out_ids_base + (s * 4) as u64);
                        if s + 1 < depth {
                            if let Some(ref rn) = self.rec_norm {
                                let w_rn = self.draft_norm_weight_tensor("rec_norm", rn)?;
                                let st_dev = rocm.inkling2_rmsnorm(x_t.storage().as_ref(), Some(w_rn.storage().as_ref()), 1, h, eps)?;
                                rocm.copy_bytes_into(ps_dev.as_ref(), 0, st_dev.0.as_ref(), 0, h * 4)?;
                            } else {
                                rocm.copy_bytes_into(ps_dev.as_ref(), 0, x_t.storage().as_ref(), 0, h * 4)?;
                            }
                        }
                    }
                    Ok(())
                };
                // Stage initial dummy scalars for warmup & capture.
                let init_pos: Vec<f32> = (0..8).map(|s| f32::from_bits((draft_pos + s) as u32)).collect();
                let _ = rocm.write_f32_into_async(step_pos_dev.as_ref(), &init_pos);
                let _ = rocm.write_f32_into_async(ctx_len_dev.as_ref(), &[f32::from_bits(total_ctx_now as u32)]);
                let _ = run_body();
                rocm.synchronize();
                let _dg = grim_backend_rocm::device::util::DeviceGuard::set(rocm.ordinal() as i32);
                let beg = unsafe { grim_backend_rocm::hipStreamBeginCapture(stream.cast(), 2) };
                if beg == 0 {
                    let body_res = run_body();
                    let mut graph: *mut std::ffi::c_void = std::ptr::null_mut();
                    let end = unsafe { grim_backend_rocm::hipStreamEndCapture(stream.cast(), &mut graph) };
                    if body_res.is_ok() && end == 0 && !graph.is_null() {
                        let mut exec: *mut std::ffi::c_void = std::ptr::null_mut();
                        let inst = unsafe {
                            grim_backend_rocm::hipGraphInstantiate(
                                &mut exec, graph, std::ptr::null_mut(), std::ptr::null_mut(), 0,
                            )
                        };
                        unsafe { let _ = grim_backend_rocm::hipGraphDestroy(graph); }
                        if inst == 0 && !exec.is_null() {
                            kv.dflash_graph = Some(DflashGraphState {
                                depth,
                                dev_cap: kv.dev_cap,
                                ordinal: rocm.ordinal(),
                                exec,
                                step0_emb_dev,
                                step0_tok_dev,
                                emb_tmp_dev,
                                step_pos_dev,
                                ctx_len_dev,
                                draft_out_ids_dev,
                                x_dev,
                                prev_state_dev: ps_dev,
                            });
                            eprintln!("[dflash-graph] captured depth={depth} dev_cap={}", kv.dev_cap);
                        } else {
                            kv.dflash_graph_failed = true;
                            eprintln!("[dflash-graph] instantiate failed ({inst}), falling back to eager");
                        }
                    } else {
                        if !graph.is_null() { unsafe { let _ = grim_backend_rocm::hipGraphDestroy(graph); } }
                        kv.dflash_graph_failed = true;
                        eprintln!("[dflash-graph] capture failed (body={:?} end={end}), falling back to eager", body_res.err());
                    }
                } else {
                    kv.dflash_graph_failed = true;
                    eprintln!("[dflash-graph] begin capture failed ({beg}), falling back to eager");
                }
            }
            if let Some(ref g) = kv.dflash_graph {
                // Stage step-0 embedding on GPU (zero D2H sync on t2d hit),
                // falling back to host gather only on rare t2d miss.
                let t2d_hit = self.t2d.as_ref().and_then(|t2d| t2d.get(&cur_tok).copied());
                if let Some(d_id) = t2d_hit {
                    let _ = rocm.write_f32_into_async(g.step0_tok_dev.as_ref(), &[f32::from_bits(d_id)]);
                    let mut wp = emb_w_ptr;
                    let mut op = g.step0_emb_dev.device_ptr().unwrap_or(0);
                    let mut ip = g.step0_tok_dev.device_ptr().unwrap_or(0);
                    let mut dm = h as i32;
                    let mut tot = h as i32;
                    let mut params = [
                        grim_backend_rocm::arg(&mut wp),
                        grim_backend_rocm::arg(&mut op),
                        grim_backend_rocm::arg(&mut ip),
                        grim_backend_rocm::arg(&mut dm),
                        grim_backend_rocm::arg(&mut tot),
                    ];
                    let _ = rocm.launch_compute_kernel_on_stream(
                        "grim_embedding",
                        grim_backend_rocm::HipDim3::new((h as u32).div_ceil(256), 1, 1),
                        grim_backend_rocm::HipDim3::new(256, 1, 1),
                        &mut params,
                        stream.cast::<std::ffi::c_void>(),
                        0,
                    );
                } else {
                    let emb0 = target_embed.forward(&[cur_tok], 1, h)?.to_vec_f32()?;
                    let _ = rocm.write_f32_into_async(g.step0_emb_dev.as_ref(), &emb0);
                }
                let pos_v: Vec<f32> = (0..8).map(|s| f32::from_bits((draft_pos + s) as u32)).collect();
                let _ = rocm.write_f32_into_async(g.step_pos_dev.as_ref(), &pos_v);
                let _ = rocm.write_f32_into_async(g.ctx_len_dev.as_ref(), &[f32::from_bits(total_ctx_now as u32)]);
                if let Some(ref ps_src) = prev_state_dev {
                    let _ = rocm.copy_bytes_into(g.prev_state_dev.as_ref(), 0, ps_src.storage().as_ref(), 0, h * 4);
                } else {
                    let _ = rocm.write_f32_into_async(g.prev_state_dev.as_ref(), &state);
                }
                let _dg = grim_backend_rocm::device::util::DeviceGuard::set(g.ordinal as i32);
                let lres = unsafe { grim_backend_rocm::hipGraphLaunch(g.exec, stream.cast()) };
                if lres == 0 {
                    rocm.synchronize();
                    let raw = g.draft_out_ids_dev
                        .as_any()
                        .downcast_ref::<grim_backend_rocm::RocmStorage>()
                        .and_then(|s| s.copy_to_host().ok())
                        .unwrap_or_default();
                    if raw.len() >= depth * 4 {
                        for s in 0..depth {
                            let d_id = u32::from_le_bytes([
                                raw[s * 4], raw[s * 4 + 1], raw[s * 4 + 2], raw[s * 4 + 3],
                            ]);
                            let tgt_id = d2t.get(d_id as usize).copied().unwrap_or(d_id);
                            preds.push(tgt_id);
                        }
                        return Ok(preds);
                    }
                }
            }
        }

        for step in 0..depth {
            let (emb_raw, t2d_hit) = if let (Some(de), Some(t2d)) = (&self.draft_embd, &self.t2d) {
                if let Some(&d_id) = t2d.get(&cur_tok) {
                    (de.forward(&[d_id], 1, h)?.to_vec_f32()?, true)
                } else {
                    (target_embed.forward(&[cur_tok], 1, h)?.to_vec_f32()?, false)
                }
            } else {
                (target_embed.forward(&[cur_tok], 1, h)?.to_vec_f32()?, false)
            };
            let mut x = rms_norm(&emb_raw, self.step_norm.as_deref(), eps, h);
            if let Some(ref sb) = self.step_bias {
                for d in 0..h {
                    x[d] += sb[d];
                }
            }
            if !(use_reuse_scratch && prev_state_dev.is_some()) {
                for d in 0..h {
                    x[d] += state[d];
                }
            }

            let cur_pos = draft_pos + step;
            let (draft_id, next_state) = if let Some(rocm) = &rocm_opt {
                use grim_tensor::{CoreTensorOps, MemoryOps};
                let x_dev = self.draft_upload(&x, 1, h)?;
                if use_reuse_scratch {
                    if let Some(ref ps_dev) = prev_state_dev {
                        rocm.inkling2_add_inplace(x_dev.storage().as_ref(), ps_dev.storage().as_ref(), h)?;
                    }
                }
                let pos_dev = rocm.from_cpu(&[f32::from_bits(cur_pos as u32)], &Shape::new(vec![1]), grim_tensor::DType::F32)?;
                let pos_ptr = pos_dev.device_ptr().unwrap_or(0);
                let ring_head_local = if use_reuse_scratch && kv.ring_head_dev.is_some() {
                    None
                } else {
                    Some(rocm.from_cpu(&[f32::from_bits(0u32)], &Shape::new(vec![1]), grim_tensor::DType::F32)?)
                };
                let ring_head_ptr = if use_reuse_scratch {
                    kv.ring_head_dev.as_ref().and_then(|b| b.device_ptr()).unwrap_or(0)
                } else {
                    ring_head_local.as_ref().and_then(|b| b.device_ptr()).unwrap_or(0)
                };
                let stream = rocm.active_stream().cast();
                for (li, layer) in self.layers.iter().enumerate() {
                    let w_in = self.draft_norm_weight_tensor(&format!("in{li}"), &layer.input_norm)?;
                    let xn = rocm.inkling2_rmsnorm(x_dev.storage().as_ref(), Some(w_in.storage().as_ref()), 1, h, eps)?;
                    let xn_t = self.wrap_box(xn.0, 1, h);
                    let share_qkv = grim_backend_rocm::RocmDevice::iq4nl_rows_hv4_enabled()
                        && h % 32 == 0
                        && matches!(layer.q_proj.weight.dtype().storage, grim_tensor::dtype::Storage::KQuant(grim_tensor::dtype::KQuantScheme::IQ4NL))
                        && matches!(layer.k_proj.weight.dtype().storage, grim_tensor::dtype::Storage::KQuant(grim_tensor::dtype::KQuantScheme::IQ4NL))
                        && matches!(layer.v_proj.weight.dtype().storage, grim_tensor::dtype::Storage::KQuant(grim_tensor::dtype::KQuantScheme::IQ4NL));
                    let xn_q81: Option<Tensor> = if share_qkv {
                        let q81_dt = grim_tensor::dtype::DType {
                            arith: grim_tensor::dtype::ArithType::U8,
                            storage: grim_tensor::dtype::Storage::Native,
                        };
                        let buf = grim_backend_rocm::RocmStorage::alloc_gpu(
                            &Shape::new(vec![(h / 32) * 36]),
                            q81_dt.clone(),
                            &rocm.allocator_handle(),
                            rocm.ordinal(),
                        )?;
                        let src_r = grim_backend_rocm::as_rocm(xn_t.storage().as_ref())?;
                        rocm.launch_quantize_q8_1(src_r, &buf, 1, h)?;
                        Some(Tensor::new(std::sync::Arc::new(buf), Shape::new(vec![1, h]), q81_dt, grim_tensor::QuantProvenance::default(), self.device.clone()))
                    } else { None };
                    let xn_lin = xn_q81.as_ref().unwrap_or(&xn_t);
                    let q_dev = layer.q_proj.forward(xn_lin)?;
                    let k_dev = layer.k_proj.forward(xn_lin)?;
                    let v_dev = layer.v_proj.forward(xn_lin)?;
                    let w_qn = self.draft_norm_weight_tensor(&format!("qn{li}"), &layer.q_norm)?;
                    let w_kn = self.draft_norm_weight_tensor(&format!("kn{li}"), &layer.k_norm)?;
                    let qn = rocm.inkling2_rmsnorm(q_dev.storage().as_ref(), Some(w_qn.storage().as_ref()), nh, hd, eps)?;
                    let kn = rocm.inkling2_rmsnorm(k_dev.storage().as_ref(), Some(w_kn.storage().as_ref()), nkv, hd, eps)?;
                    let attn_t = if use_dev_kv {
                        let kb = kv.k_ctx_dev[li].as_ref().unwrap();
                        let vb = kv.v_ctx_dev[li].as_ref().unwrap();
                        let ksb = kv.k_self_dev[li].as_ref().unwrap();
                        let vsb = kv.v_self_dev[li].as_ref().unwrap();
                        let total_ctx = base_pos + ctx_seq;
                        let win = windows.get(li).copied().unwrap_or(1024);
                        let ctx_t0 = total_ctx.saturating_sub(win);
                        let ctx_len = (total_ctx - ctx_t0) as u32;
                        let ctx_len_dev = rocm.from_cpu(&[f32::from_bits(ctx_len)], &Shape::new(vec![1]), grim_tensor::DType::F32)?;
                        let (q_rope_owned, k_rope_owned, attn_out_owned) = if use_reuse_scratch
                            && kv.q_rope_dev.is_some()
                            && kv.k_rope_dev.is_some()
                            && kv.attn_out_dev.is_some()
                        {
                            (None, None, None)
                        } else {
                            (
                                Some(rocm.zeros(&Shape::new(vec![nh, hd]), grim_tensor::DType::F32)?),
                                Some(rocm.zeros(&Shape::new(vec![nkv, hd]), grim_tensor::DType::F32)?),
                                Some(rocm.zeros(&Shape::new(vec![1, nh * hd]), grim_tensor::DType::F32)?),
                            )
                        };
                        let q_rope: &dyn grim_tensor::BackendStorage = q_rope_owned
                            .as_deref()
                            .unwrap_or_else(|| kv.q_rope_dev.as_deref().unwrap());
                        let k_rope: &dyn grim_tensor::BackendStorage = k_rope_owned
                            .as_deref()
                            .unwrap_or_else(|| kv.k_rope_dev.as_deref().unwrap());
                        let attn_out_ref: &dyn grim_tensor::BackendStorage = attn_out_owned
                            .as_deref()
                            .unwrap_or_else(|| kv.attn_out_dev.as_ref().unwrap().storage().as_ref());
                        let self_off = step * kv_row * 4;
                        let kv_bytes = kv_row * 4;
                        grim_backend_rocm::kernels::dflash2::launch_dflash2_slot_rope_on_stream(
                            rocm, qn.0.device_ptr().unwrap_or(0), pos_ptr, q_rope.device_ptr().unwrap_or(0),
                            1, nh as i32, hd as i32, theta, stream,
                        )?;
                        let direct_k_self = !matches!(
                            std::env::var("GRIM_DFLASH_GEMV_FUSE").ok().as_deref(),
                            Some("0" | "false" | "off" | "no")
                        );
                        if direct_k_self {
                            grim_backend_rocm::kernels::dflash2::launch_dflash2_slot_rope_on_stream(
                                rocm, kn.0.device_ptr().unwrap_or(0), pos_ptr, ksb.device_ptr().unwrap_or(0) + self_off as u64,
                                1, nkv as i32, hd as i32, theta, stream,
                            )?;
                        } else {
                            grim_backend_rocm::kernels::dflash2::launch_dflash2_slot_rope_on_stream(
                                rocm, kn.0.device_ptr().unwrap_or(0), pos_ptr, k_rope.device_ptr().unwrap_or(0),
                                1, nkv as i32, hd as i32, theta, stream,
                            )?;
                            rocm.copy_bytes_into(ksb.as_ref(), self_off, k_rope, 0, kv_bytes)?;
                        }
                        rocm.copy_bytes_into(vsb.as_ref(), self_off, v_dev.storage().as_ref(), 0, kv_bytes)?;
                        let base_off_bytes = (ctx_t0 * kv_row * 4) as u64;
                        grim_backend_rocm::kernels::dflash2::launch_dflash2_window_attn_splitkv_devlen_self_on_stream(
                            rocm,
                            q_rope.device_ptr().unwrap_or(0),
                            kb.device_ptr().unwrap_or(0) + base_off_bytes,
                            vb.device_ptr().unwrap_or(0) + base_off_bytes,
                            ksb.device_ptr().unwrap_or(0),
                            vsb.device_ptr().unwrap_or(0),
                            attn_out_ref.device_ptr().unwrap_or(0),
                            1,
                            (step + 1) as i32,
                            win.max(1) as i32,
                            ctx_len_dev.device_ptr().unwrap_or(0),
                            ring_head_ptr,
                            nh as i32,
                            nkv as i32,
                            hd as i32,
                            stream,
                        )?;
                        if let Some(ao) = attn_out_owned {
                            self.wrap_box(ao, 1, nh * hd)
                        } else {
                            kv.attn_out_dev.as_ref().unwrap().clone()
                        }
                    } else {
                        let mut q = self.draft_to_host(&self.wrap_box(qn.0, nh, hd));
                        let mut ks = self.draft_to_host(&self.wrap_box(kn.0, nkv, hd));
                        let v_self = self.draft_to_host(&v_dev);
                        apply_rope_neox_f32(&mut q, 1, nh, hd, cur_pos, theta);
                        apply_rope_neox_f32(&mut ks, 1, nkv, hd, cur_pos, theta);
                        self_k[li].extend_from_slice(&ks);
                        self_v[li].extend_from_slice(&v_self);
                        let total_ctx = kv.k_ctx[li].len() / kv_row;
                        let win = windows.get(li).copied().unwrap_or(1024);
                        let ctx_t0 = total_ctx.saturating_sub(win);
                        let n_self = step + 1;
                        let kc_all = &kv.k_ctx[li];
                        let vc_all = &kv.v_ctx[li];
                        let mut attn = vec![0.0f32; nh * hd];
                        for head in 0..nh {
                            let kv_h = head / groups;
                            let qh = &q[head * hd..(head + 1) * hd];
                            let mut scores = Vec::with_capacity(total_ctx - ctx_t0 + n_self);
                            let mut best = f32::NEG_INFINITY;
                            for t in ctx_t0..total_ctx {
                                let khc = &kc_all[t * kv_row + kv_h * hd..t * kv_row + (kv_h + 1) * hd];
                                let zc = scale * qh.iter().zip(khc).map(|(a, b)| a * b).sum::<f32>();
                                if zc > best { best = zc; }
                                scores.push((true, t, zc));
                            }
                            for t in 0..n_self {
                                let kh = &self_k[li][t * kv_row + kv_h * hd..t * kv_row + (kv_h + 1) * hd];
                                let z = scale * qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>();
                                if z > best { best = z; }
                                scores.push((false, t, z));
                            }
                            let exps: Vec<f32> = scores.iter().map(|(_, _, z)| (z - best).exp()).collect();
                            let inv = 1.0 / exps.iter().sum::<f32>().max(1e-12);
                            for ((is_ctx, t, _), &e) in scores.iter().zip(&exps) {
                                let w = e * inv;
                                let vh = if *is_ctx {
                                    &vc_all[*t * kv_row + kv_h * hd..*t * kv_row + (kv_h + 1) * hd]
                                } else {
                                    &self_v[li][*t * kv_row + kv_h * hd..*t * kv_row + (kv_h + 1) * hd]
                                };
                                for d in 0..hd {
                                    attn[head * hd + d] += w * vh[d];
                                }
                            }
                        }
                        self.draft_upload(&attn, 1, nh * hd)?
                    };
                    let o_dev = layer.o_proj.forward(&attn_t)?;
                    let w_pa = self.draft_norm_weight_tensor(&format!("pa{li}"), &layer.post_attn_norm)?;
                    let mn = rocm.inkling2_add_rmsnorm(x_dev.storage().as_ref(), o_dev.storage().as_ref(), Some(w_pa.storage().as_ref()), 1, h, eps)?;
                    let mn_t = self.wrap_box(mn.0, 1, h);
                    let share_gu = grim_backend_rocm::RocmDevice::iq4nl_rows_hv4_enabled()
                        && h % 32 == 0
                        && matches!(layer.gate_proj.weight.dtype().storage, grim_tensor::dtype::Storage::KQuant(grim_tensor::dtype::KQuantScheme::IQ4NL))
                        && matches!(layer.up_proj.weight.dtype().storage, grim_tensor::dtype::Storage::KQuant(grim_tensor::dtype::KQuantScheme::IQ4NL));
                    let mn_q81: Option<Tensor> = if share_gu {
                        let q81_dt = grim_tensor::dtype::DType {
                            arith: grim_tensor::dtype::ArithType::U8,
                            storage: grim_tensor::dtype::Storage::Native,
                        };
                        let buf = grim_backend_rocm::RocmStorage::alloc_gpu(
                            &Shape::new(vec![(h / 32) * 36]),
                            q81_dt.clone(),
                            &rocm.allocator_handle(),
                            rocm.ordinal(),
                        )?;
                        let src_r = grim_backend_rocm::as_rocm(mn_t.storage().as_ref())?;
                        rocm.launch_quantize_q8_1(src_r, &buf, 1, h)?;
                        Some(Tensor::new(std::sync::Arc::new(buf), Shape::new(vec![1, h]), q81_dt, grim_tensor::QuantProvenance::default(), self.device.clone()))
                    } else { None };
                    let mn_lin = mn_q81.as_ref().unwrap_or(&mn_t);
                    let gate_dev = layer.gate_proj.forward(mn_lin)?;
                    let up_dev = layer.up_proj.forward(mn_lin)?;
                    let sw_dev = {
                        use grim_tensor::CoreTensorOps;
                        rocm.silu_mul(gate_dev.storage().as_ref(), up_dev.storage().as_ref(), &Shape::new(vec![1, inter]))?.0
                    };
                    let sw_t = self.wrap_box(sw_dev, 1, inter);
                    let down_dev = layer.down_proj.forward(&sw_t)?;
                    rocm.inkling2_add_inplace(x_dev.storage().as_ref(), down_dev.storage().as_ref(), h)?;
                }
                let h_normed_t = if let Some(ref nw) = self.norm {
                    let w_fin = self.draft_norm_weight_tensor("final", nw)?;
                    let fin = rocm.inkling2_rmsnorm(x_dev.storage().as_ref(), Some(w_fin.storage().as_ref()), 1, h, eps)?;
                    self.wrap_box(fin.0, 1, h)
                } else {
                    x_dev.clone()
                };
                let logits_dev = d_out.forward(&h_normed_t)?;
                let ao_ref: Option<&dyn grim_tensor::BackendStorage> = if use_reuse_scratch {
                    kv.argmax_out_dev.as_deref()
                } else {
                    argmax_out_dev.as_deref()
                };
                let d_id = if let (Some(ao), Some(lp)) = (ao_ref, logits_dev.storage().device_ptr()) {
                    let _ = rocm.gpu_argmax_into_dev(lp, d_vocab, ao.device_ptr().unwrap_or(0));
                    let bytes = ao
                        .as_any()
                        .downcast_ref::<grim_backend_rocm::RocmStorage>()
                        .and_then(|s| s.copy_to_host().ok())
                        .unwrap_or_default();
                    if bytes.len() >= 4 {
                        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
                    } else {
                        let logits_v = logits_dev.to_vec_f32()?;
                        argmax_first_wins(&logits_v, d_vocab)
                    }
                } else {
                    let logits_v = logits_dev.to_vec_f32()?;
                    argmax_first_wins(&logits_v, d_vocab)
                };
                let ns = if step + 1 < depth {
                    if let Some(ref rn) = self.rec_norm {
                        let w_rn = self.draft_norm_weight_tensor("rec_norm", rn)?;
                        let st_dev = rocm.inkling2_rmsnorm(x_dev.storage().as_ref(), Some(w_rn.storage().as_ref()), 1, h, eps)?;
                        let st_t = self.wrap_box(st_dev.0, 1, h);
                        if use_reuse_scratch {
                            prev_state_dev = Some(st_t);
                            Vec::new()
                        } else {
                            self.draft_to_host(&st_t)
                        }
                    } else if use_reuse_scratch {
                        prev_state_dev = Some(x_dev);
                        Vec::new()
                    } else {
                        self.draft_to_host(&x_dev)
                    }
                } else {
                    prev_state_dev = None;
                    Vec::new()
                };
                (d_id, ns)
            } else {
                for (li, layer) in self.layers.iter().enumerate() {
                    let xn = rms_norm(&x, Some(&layer.input_norm), eps, h);
                    let q_raw = linear_on_device(&self.device, &layer.q_proj, &xn, 1, h);
                    let k_self = linear_on_device(&self.device, &layer.k_proj, &xn, 1, h);
                    let v_self = linear_on_device(&self.device, &layer.v_proj, &xn, 1, h);
                    let mut q = rms_norm(&q_raw, Some(&layer.q_norm), eps, hd);
                    let mut ks = rms_norm(&k_self, Some(&layer.k_norm), eps, hd);
                    apply_rope_neox_f32(&mut q, 1, nh, hd, cur_pos, theta);
                    apply_rope_neox_f32(&mut ks, 1, nkv, hd, cur_pos, theta);
                    self_k[li].extend_from_slice(&ks);
                    self_v[li].extend_from_slice(&v_self);

                    let total_ctx = kv.k_ctx[li].len() / kv_row;
                    let win = windows.get(li).copied().unwrap_or(1024);
                    let ctx_t0 = total_ctx.saturating_sub(win);
                    let n_self = step + 1;
                    let kc_all = &kv.k_ctx[li];
                    let vc_all = &kv.v_ctx[li];

                    let mut attn = vec![0.0f32; nh * hd];
                    for head in 0..nh {
                        let kv_h = head / groups;
                        let qh = &q[head * hd..(head + 1) * hd];
                        let mut scores = Vec::with_capacity(total_ctx - ctx_t0 + n_self);
                        let mut best = f32::NEG_INFINITY;
                        for t in ctx_t0..total_ctx {
                            let khc = &kc_all[t * kv_row + kv_h * hd..t * kv_row + (kv_h + 1) * hd];
                            let zc = scale * qh.iter().zip(khc).map(|(a, b)| a * b).sum::<f32>();
                            if zc > best { best = zc; }
                            scores.push((true, t, zc));
                        }
                        for t in 0..n_self {
                            let kh = &self_k[li][t * kv_row + kv_h * hd..t * kv_row + (kv_h + 1) * hd];
                            let z = scale * qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>();
                            if z > best { best = z; }
                            scores.push((false, t, z));
                        }
                        let exps: Vec<f32> = scores.iter().map(|(_, _, z)| (z - best).exp()).collect();
                        let inv = 1.0 / exps.iter().sum::<f32>().max(1e-12);
                        for ((is_ctx, t, _), &e) in scores.iter().zip(&exps) {
                            let w = e * inv;
                            let vh = if *is_ctx {
                                &vc_all[*t * kv_row + kv_h * hd..*t * kv_row + (kv_h + 1) * hd]
                            } else {
                                &self_v[li][*t * kv_row + kv_h * hd..*t * kv_row + (kv_h + 1) * hd]
                            };
                            for d in 0..hd {
                                attn[head * hd + d] += w * vh[d];
                            }
                        }
                    }
                    let o = linear_on_device(&self.device, &layer.o_proj, &attn, 1, nh * hd);
                    for (xi, oi) in x.iter_mut().zip(&o) {
                        *xi += oi;
                    }
                    let mn = rms_norm(&x, Some(&layer.post_attn_norm), eps, h);
                    let gate = linear_on_device(&self.device, &layer.gate_proj, &mn, 1, h);
                    let up = linear_on_device(&self.device, &layer.up_proj, &mn, 1, h);
                    let swiglu: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| g * sigmoid(g) * u).collect();
                    let down = linear_on_device(&self.device, &layer.down_proj, &swiglu, 1, inter);
                    for (xi, di) in x.iter_mut().zip(&down) {
                        *xi += di;
                    }
                }

                let h_normed = if let Some(ref nw) = self.norm {
                    rms_norm(&x, Some(nw), eps, h)
                } else {
                    x.clone()
                };
                let logits_v = linear_on_device(&self.device, d_out, &h_normed, 1, h);
                let d_id = argmax_first_wins(&logits_v, d_vocab);
                let ns = if step + 1 < depth {
                    rms_norm(&x, self.rec_norm.as_deref(), eps, h)
                } else {
                    Vec::new()
                };
                (d_id, ns)
            };
            let next_tok = d2t.get(draft_id as usize).copied().unwrap_or(draft_id);
            if std::env::var_os("GRIM_DFLASH_STEP_TRACE").is_some() {
                eprintln!(
                    "[dflash-step] base={base_pos} ctx_seq={ctx_seq} cached={} step={step} cur_tok={cur_tok} t2d_hit={t2d_hit} draft_id={draft_id} next_tok={next_tok}",
                    kv.cached_len
                );
            }
            preds.push(next_tok);
            cur_tok = next_tok;
            if step + 1 < depth {
                state = next_state;
            }
        }
        Ok(preds)
    }

    fn draft_trace_enabled() -> bool {
        std::env::var("GRIM_DRAFT_TRACE").as_deref() == Ok("1")
    }

    /// Record one intermediate for the host arm (`host=true`) or device arm.
    fn draft_trace_push(&self, host: bool, tag: &str, v: &[f32]) {
        if !Self::draft_trace_enabled() {
            return;
        }
        let buf = if host { &self.trace_host } else { &self.trace_dev };
        buf.lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((tag.to_string(), v.to_vec()));
    }

    fn dump_draft_trace(&self) {
        let h = self.trace_host.lock().unwrap_or_else(|e| e.into_inner());
        let d = self.trace_dev.lock().unwrap_or_else(|e| e.into_inner());
        for ((tag, hv), (_, dv)) in h.iter().zip(d.iter()) {
            let bad = hv.iter().filter(|v| !v.is_finite()).count()
                + dv.iter().filter(|v| !v.is_finite()).count();
            let md = hv
                .iter()
                .zip(dv.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let hmax = hv.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            eprintln!("[draft-trace] {tag}: max|h-d|={md:.6} host_max={hmax:.4} len={} nonfinite={bad}", hv.len());
        }
    }

    /// Upload `[rows, dim]` f32 to the head's device.
    fn draft_upload(&self, data: &[f32], rows: usize, dim: usize) -> Result<Tensor> {
        let cpu = grim_backend_cpu::cpu_tensor(data.to_vec(), Shape::new(vec![rows, dim]));
        grim_nn::modules::move_to_device(&cpu, &self.device)
            .map_err(|e| grim_core::error::Error::Backend(e.to_string()))
    }

    /// Ensure the device copy of a norm weight vector exists (cached by key).
    fn draft_norm_weight(&self, key: &str, w: &[f32]) -> Result<()> {
        let mut cache = self.norm_dev_cache.lock().unwrap_or_else(|e| e.into_inner());
        let needs = match cache.get(key) {
            Some(a) => a.shape().elem_count() != w.len(),
            None => true,
        };
        if needs {
            let cpu = grim_backend_cpu::cpu_tensor(w.to_vec(), Shape::new(vec![w.len(), 1]));
            let t = grim_nn::modules::move_to_device(&cpu, &self.device)
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
            cache.insert(key.to_string(), t.storage().clone());
        }
        Ok(())
    }

    /// Keep a cached storage alive across a kernel call.
    fn draft_norm_weight_tensor(&self, key: &str, w: &[f32]) -> Result<Tensor> {
        let _ = self.draft_norm_weight(key, w)?;
        let cache = self.norm_dev_cache.lock().unwrap_or_else(|e| e.into_inner());
        let arc = cache.get(key).expect("cached just now").clone();
        Ok(Tensor::new(
            arc,
            Shape::new(vec![w.len(), 1]),
            grim_tensor::DType::F32,
            grim_tensor::QuantProvenance::default(),
            self.device.clone(),
        ))
    }

    fn draft_to_host(&self, t: &Tensor) -> Vec<f32> {
        if let Device::Rocm(ord) = self.device {
            grim_backend_rocm::RocmDevice::shared(ord as usize).synchronize();
        }
        t.to_vec_f32().unwrap_or_default()
    }

    /// Device-resident draft trunk: the same math as forward_draft_at_host but
    /// projections and rmsnorms run on the GPU; per layer only q/k/kc/v are
    /// downloaded (host rope + attention + KV cache), and residuals add on
    /// device. ~3 blocking transfers per layer instead of ~12 round trips.
    fn forward_draft_at_device(
        &self,
        target_hiddens: &[&[f32]],
        base_pos: usize,
        committed_rows: usize,
        draft_embeds: &[f32],
    ) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let seq = draft_embeds.len() / h;
        // Only COMMITTED rows may enter the draft ctx KV (rejected draft rows
        // of a verify batch would pollute the drafter's context). The block
        // itself starts at base_pos + committed_rows — the true next position.
        let ctx_seq = committed_rows.max(1).min(
            target_hiddens
                .first()
                .map(|t| t.len() / h)
                .unwrap_or(0)
                .max(1),
        );
        let nt = self.cfg.target_layer_ids.len().min(target_hiddens.len());
        let nh = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let groups = nh / nkv;
        let inter = self.cfg.intermediate_size;
        let scale = (hd as f32).sqrt().recip();
        let theta = self.cfg.rope_theta;

        let rocm = match &self.device {
            Device::Rocm(o) => grim_backend_rocm::RocmDevice::shared(*o as usize),
            _ => unreachable!("device path requires ROCm"),
        };
        // GRIM_DRAFT_SYNC=1 diagnostic: force a full device sync after every
        // op. If parity passes only with syncs, the divergence is an ordering
        // race, not math. (Trace downloads also sync — keep the two separate.)
        let sync_on = std::env::var("GRIM_DRAFT_SYNC").as_deref() == Ok("1");
        let trace_on = Self::draft_trace_enabled();

        let mut kv = self.kv_cache.lock().unwrap_or_else(|e| e.into_inner());
        let kv_row = nkv * hd;
        if kv.cached_len > base_pos {
            for l in 0..kv.k_ctx.len() {
                kv.k_ctx[l].truncate(base_pos * kv_row);
                kv.v_ctx[l].truncate(base_pos * kv_row);
            }
            kv.cached_len = base_pos;
        }
        let draft_pos = base_pos + ctx_seq;

        let x_dev = self.draft_upload(draft_embeds, seq, h)?;

        for (li, layer) in self.layers.iter().enumerate() {
            // ctx mix for this draft layer (host; taps are host f32)
            let mut ctx = vec![0.0f32; ctx_seq * h];
            let row_base = li * nt;
            let row = &self.fuse_weight[row_base..(row_base + nt).min(self.fuse_weight.len())];
            let max_w = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|&v| (v - max_w).exp()).collect();
            let inv_sum = 1.0 / exps.iter().sum::<f32>().max(1e-12);
            for (ti, th) in target_hiddens.iter().take(nt).enumerate() {
                let w = exps.get(ti).copied().unwrap_or(1.0 / nt.max(1) as f32) * inv_sum;
                for (d, &v) in ctx.iter_mut().zip(th.iter().take(ctx_seq * h)) {
                    *d += w * v;
                }
            }

            if trace_on {
                self.draft_trace_push(false, &format!("L{li}.ctx"), &ctx);
                self.draft_trace_push(false, &format!("L{li}.x_pre"), &self.draft_to_host(&x_dev));
            }
            // norms + projections on device (no sync)
            let w_in = self.draft_norm_weight_tensor(&format!("in{li}"), &layer.input_norm)?;
            let xn = rocm.inkling2_rmsnorm(
                x_dev.storage().as_ref(),
                Some(w_in.storage().as_ref()),
                seq, h, self.cfg.rms_norm_eps,
            )?;
            if sync_on {
                rocm.synchronize();
            }
            let xn_t = self.wrap_box(xn.0, seq, h);
            let q_dev = layer.q_proj.forward(&xn_t)?;
            let k_dev = layer.k_proj.forward(&xn_t)?;
            let v_dev = layer.v_proj.forward(&xn_t)?;
            if sync_on {
                rocm.synchronize();
            }
            let ctx_t = self.draft_upload(&ctx, ctx_seq, h)?;
            // host path rms_norms the ctx mix with the layer's dflare_norm
            // before the ctx projections — the device path must too.
            let w_df = self.draft_norm_weight_tensor(&format!("df{li}"), &layer.dflare_norm)?;
            let cn = rocm.inkling2_rmsnorm(ctx_t.storage().as_ref(), Some(w_df.storage().as_ref()), ctx_seq, h, self.cfg.rms_norm_eps)?;
            if sync_on {
                rocm.synchronize();
            }
            let cn_t = self.wrap_box(cn.0, ctx_seq, h);
            let kc_dev = layer.k_proj_ctx.forward(&cn_t)?;
            let vc_dev = layer.v_proj_ctx.forward(&cn_t)?;
            if sync_on {
                rocm.synchronize();
            }
            if trace_on {
                self.draft_trace_push(false, &format!("L{li}.xn"), &self.draft_to_host(&xn_t));
                self.draft_trace_push(false, &format!("L{li}.cn"), &self.draft_to_host(&cn_t));
                self.draft_trace_push(false, &format!("L{li}.q_raw"), &self.draft_to_host(&q_dev));
                self.draft_trace_push(false, &format!("L{li}.k_raw"), &self.draft_to_host(&k_dev));
                self.draft_trace_push(false, &format!("L{li}.kc_raw"), &self.draft_to_host(&kc_dev));
                self.draft_trace_push(false, &format!("L{li}.v_raw"), &self.draft_to_host(&v_dev));
                self.draft_trace_push(false, &format!("L{li}.vc_raw"), &self.draft_to_host(&vc_dev));
            }
            // per-head RMSNorm: flat [seq*nh, hd] / [seq*nkv, hd] / [ctx_seq*nkv, hd]
            let w_qn = self.draft_norm_weight_tensor(&format!("qn{li}"), &layer.q_norm)?;
            let w_kn = self.draft_norm_weight_tensor(&format!("kn{li}"), &layer.k_norm)?;
            let w_kcn = self.draft_norm_weight_tensor(&format!("kcn{li}"), &layer.k_norm_ctx)?;
            let qn = rocm.inkling2_rmsnorm(q_dev.storage().as_ref(), Some(w_qn.storage().as_ref()), seq * nh, hd, self.cfg.rms_norm_eps)?;
            let kn = rocm.inkling2_rmsnorm(k_dev.storage().as_ref(), Some(w_kn.storage().as_ref()), seq * nkv, hd, self.cfg.rms_norm_eps)?;
            let kcn = rocm.inkling2_rmsnorm(kc_dev.storage().as_ref(), Some(w_kcn.storage().as_ref()), ctx_seq * nkv, hd, self.cfg.rms_norm_eps)?;
            if sync_on {
                rocm.synchronize();
            }
            // packed download for host rope + attention + KV append
            let mut q = self.draft_to_host(&self.wrap_box(qn.0, seq * nh, hd));
            if trace_on {
                self.draft_trace_push(false, &format!("L{li}.q_pre_rope"), &q);
            }
            let mut ks = self.draft_to_host(&self.wrap_box(kn.0, seq * nkv, hd));
            let mut kc_new = self.draft_to_host(&self.wrap_box(kcn.0, ctx_seq * nkv, hd));
            let vc_h = self.draft_to_host(&vc_dev);
            let v_self_h = self.draft_to_host(&v_dev);
            if trace_on {
                self.draft_trace_push(false, &format!("L{li}.ks_pre_rope"), &ks);
                self.draft_trace_push(false, &format!("L{li}.kc_pre_rope"), &kc_new);
                self.draft_trace_push(false, &format!("L{li}.v"), &v_self_h);
                self.draft_trace_push(false, &format!("L{li}.vc"), &vc_h);
            }
            apply_rope_neox_f32(&mut q, seq, nh, hd, draft_pos, theta);
            apply_rope_neox_f32(&mut ks, seq, nkv, hd, draft_pos, theta);
            apply_rope_neox_f32(&mut kc_new, ctx_seq, nkv, hd, base_pos, theta);
            if trace_on {
                self.draft_trace_push(false, &format!("L{li}.q_rope"), &q);
                self.draft_trace_push(false, &format!("L{li}.ks_rope"), &ks);
                self.draft_trace_push(false, &format!("L{li}.kc_rope"), &kc_new);
            }

            kv.k_ctx[li].extend_from_slice(&kc_new);
            kv.v_ctx[li].extend_from_slice(&vc_h);
            let total_ctx = kv.k_ctx[li].len() / kv_row;
            let kc_all = &kv.k_ctx[li];
            let vc_all = &kv.v_ctx[li];

            let mut attn = vec![0.0f32; seq * nh * hd];
            // Mirror the host path: SWA layers (is_swa = {1,0,1}) attend only
            // the last `swa_window` ctx rows. Omitting this scored the full
            // history on L0/L2 and is a deterministic divergence at ctx > window.
            let ctx_t0 = swa_ctx_t0(layer.swa, self.swa_window, total_ctx);
            for s in 0..seq {
                for head in 0..nh {
                    let kv_h = head / groups;
                    let qh = &q[s * nh * hd + head * hd..s * nh * hd + (head + 1) * hd];
                    let mut scores = Vec::with_capacity(total_ctx - ctx_t0 + seq);
                    let mut best = f32::NEG_INFINITY;
                    for t in ctx_t0..total_ctx {
                        let khc = &kc_all[t * kv_row + kv_h * hd..t * kv_row + (kv_h + 1) * hd];
                        let zc = scale * qh.iter().zip(khc).map(|(a, b)| a * b).sum::<f32>();
                        if zc > best { best = zc; }
                        scores.push((true, t, zc));
                    }
                    for t in 0..seq {
                        let kh = &ks[t * kv_row + kv_h * hd..t * kv_row + (kv_h + 1) * hd];
                        let z = scale * qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>();
                        if z > best { best = z; }
                        scores.push((false, t, z));
                    }
                    let exps: Vec<f32> = scores.iter().map(|(_, _, z)| (z - best).exp()).collect();
                    let inv = 1.0 / exps.iter().sum::<f32>();
                    for ((is_ctx, t, _), &e) in scores.iter().zip(&exps) {
                        let w = e * inv;
                        let vh = if *is_ctx {
                            &vc_all[*t * kv_row + kv_h * hd..*t * kv_row + (kv_h + 1) * hd]
                        } else {
                            &v_self_h[*t * kv_row + kv_h * hd..*t * kv_row + (kv_h + 1) * hd]
                        };
                        for d in 0..hd {
                            attn[s * nh * hd + head * hd + d] += w * vh[d];
                        }
                    }
                }
            }

            if trace_on {
                self.draft_trace_push(false, &format!("L{li}.attn"), &attn);
                self.draft_trace_push(false, &format!("L{li}.kc_all"), &kv.k_ctx[li]);
                self.draft_trace_push(false, &format!("L{li}.vc_all"), &kv.v_ctx[li]);
            }
            let attn_t = self.draft_upload(&attn, seq, nh * hd)?;
            let o_dev = layer.o_proj.forward(&attn_t)?;
            if sync_on {
                rocm.synchronize();
            }
            if trace_on {
                self.draft_trace_push(false, &format!("L{li}.o_raw"), &self.draft_to_host(&o_dev));
            }
            let w_pa = self.draft_norm_weight_tensor(&format!("pa{li}"), &layer.post_attn_norm)?;
            let mn = rocm.inkling2_add_rmsnorm(x_dev.storage().as_ref(), o_dev.storage().as_ref(), Some(w_pa.storage().as_ref()), seq, h, self.cfg.rms_norm_eps)?;
            if sync_on {
                rocm.synchronize();
            }
            if trace_on {
                self.draft_trace_push(false, &format!("L{li}.x_attn"), &self.draft_to_host(&x_dev));
            }
            let mn_t = self.wrap_box(mn.0, seq, h);
            let gate_dev = layer.gate_proj.forward(&mn_t)?;
            let up_dev = layer.up_proj.forward(&mn_t)?;
            let gate_h = self.draft_to_host(&gate_dev);
            let up_h = self.draft_to_host(&up_dev);
            let swiglu: Vec<f32> = gate_h
                .iter()
                .zip(&up_h)
                .map(|(&g, &u)| g * sigmoid(g) * u)
                .collect();
            if trace_on {
                self.draft_trace_push(false, &format!("L{li}.mn"), &self.draft_to_host(&mn_t));
                self.draft_trace_push(false, &format!("L{li}.gate_raw"), &gate_h);
                self.draft_trace_push(false, &format!("L{li}.up_raw"), &up_h);
                self.draft_trace_push(false, &format!("L{li}.swiglu"), &swiglu);
            }
            let sw_t = self.draft_upload(&swiglu, seq, inter)?;
            let down_dev = layer.down_proj.forward(&sw_t)?;
            if sync_on {
                rocm.synchronize();
            }
            if trace_on {
                self.draft_trace_push(false, &format!("L{li}.down_raw"), &self.draft_to_host(&down_dev));
            }
            rocm.inkling2_add_inplace(x_dev.storage().as_ref(), down_dev.storage().as_ref(), seq * h)?;
            if sync_on {
                rocm.synchronize();
            }
            if trace_on {
                self.draft_trace_push(false, &format!("L{li}.x_mlp"), &self.draft_to_host(&x_dev));
            }
        }
        let nw = self.norm.as_ref().expect("draft final norm").clone();
        let w_fin = self.draft_norm_weight_tensor("final", &nw)?;
        let fin = rocm.inkling2_rmsnorm(x_dev.storage().as_ref(), Some(w_fin.storage().as_ref()), seq, h, self.cfg.rms_norm_eps)?;
        // Mirror the host path: record how many ctx rows are now cached so the
        // next call's truncate-on-rollback (and ensure_ctx_seeded's cold check)
        // see the same state. Leaving it stale kept cached_len < the vec
        // lengths forever, so rollbacks silently stopped truncating.
        kv.cached_len = base_pos + ctx_seq;
        drop(kv);
        Ok(self.draft_to_host(&self.wrap_box(fin.0, seq, h)))
    }

    fn wrap_box(&self, s: Box<dyn grim_tensor::BackendStorage>, rows: usize, dim: usize) -> Tensor {
        Tensor::new(
            std::sync::Arc::from(s),
            Shape::new(vec![rows, dim]),
            grim_tensor::DType::F32,
            grim_tensor::QuantProvenance::default(),
            self.device.clone(),
        )
    }

    /// Legacy host path (CPU devices; kept for parity reference).
    fn forward_draft_at_host(
        &self,
        target_hiddens: &[&[f32]],
        base_pos: usize,
        committed_rows: usize,
        draft_embeds: &[f32],
    ) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let seq = draft_embeds.len() / h;
        // Only COMMITTED rows may enter the draft ctx KV (rejected draft rows
        // of a verify batch would pollute the drafter's context). The block
        // itself starts at base_pos + committed_rows — the true next position —
        // not at base_pos + ctx_seq: the trained drafter expects block row s at
        // position apos+s with apos the next unfilled position, and the old
        // ctx_seq-based offset shifted every draft row's RoPE by the
        // acceptance-dependent remainder of the last batch.
        let ctx_seq = committed_rows.max(1).min(
            target_hiddens
                .first()
                .map(|t| t.len() / h)
                .unwrap_or(0)
                .max(1),
        );
        let nt = self.cfg.target_layer_ids.len().min(target_hiddens.len());
        let nh = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let groups = nh / nkv;
        let inter = self.cfg.intermediate_size;
        let scale = (hd as f32).sqrt().recip();
        let theta = self.cfg.rope_theta;
        let mut x = draft_embeds.to_vec();

        let mut kv = self.kv_cache.lock().unwrap_or_else(|e| e.into_inner());
        let kv_row = nkv * hd;
        if kv.cached_len > base_pos {
            for l in 0..kv.k_ctx.len() {
                kv.k_ctx[l].truncate(base_pos * kv_row);
                kv.v_ctx[l].truncate(base_pos * kv_row);
            }
            kv.cached_len = base_pos;
        }
        let draft_pos = base_pos + ctx_seq; // ctx rows fill [base_pos, base_pos+ctx_seq); block continues here
        let trace_on = Self::draft_trace_enabled();

        for (li, layer) in self.layers.iter().enumerate() {
            let mut ctx = vec![0.0f32; ctx_seq * h];
            if let Some(ch_mat) = self.ctx_mix_ch.as_ref().and_then(|v| v.get(li)) {
                // Neutrino-2 dflash per-channel fusion: rms_norm each tap state,
                // then multiply by pre-folded `ctx_mix[li]` (`fuse_ch_weight * tap_norms`).
                for (ti, th) in target_hiddens.iter().take(nt).enumerate() {
                    let tn = rms_norm(&th[..ctx_seq * h], None, self.cfg.rms_norm_eps, h);
                    let w_row = &ch_mat[ti * h..(ti + 1) * h];
                    for r in 0..ctx_seq {
                        let dst = &mut ctx[r * h..(r + 1) * h];
                        let src = &tn[r * h..(r + 1) * h];
                        for d in 0..h {
                            dst[d] += w_row[d] * src[d];
                        }
                    }
                }
            } else {
                let row_base = li * nt;
                let row = &self.fuse_weight[row_base..(row_base + nt).min(self.fuse_weight.len())];
                let max_w = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = row.iter().map(|&v| (v - max_w).exp()).collect();
                let inv_sum = 1.0 / exps.iter().sum::<f32>().max(1e-12);
                for (ti, th) in target_hiddens.iter().take(nt).enumerate() {
                    let w = exps.get(ti).copied().unwrap_or(1.0 / nt.max(1) as f32) * inv_sum;
                    for (d, &v) in ctx.iter_mut().zip(th.iter().take(ctx_seq * h)) {
                        *d += w * v;
                    }
                }
            }
            if trace_on {
                self.draft_trace_push(true, &format!("L{li}.ctx"), &ctx);
                self.draft_trace_push(true, &format!("L{li}.x_pre"), &x);
            }
            let xn = rms_norm(&x, Some(&layer.input_norm), self.cfg.rms_norm_eps, h);
            let cn = rms_norm(&ctx, Some(&layer.dflare_norm), self.cfg.rms_norm_eps, h);
            let q_raw = linear_on_device(&self.device, &layer.q_proj, &xn, seq, h);
            let k_self = linear_on_device(&self.device, &layer.k_proj, &xn, seq, h);
            let k_ctx_new = linear_on_device(&self.device, &layer.k_proj_ctx, &cn, ctx_seq, h);
            let v_self = linear_on_device(&self.device, &layer.v_proj, &xn, seq, h);
            let v_ctx_new = linear_on_device(&self.device, &layer.v_proj_ctx, &cn, ctx_seq, h);
            if trace_on {
                self.draft_trace_push(true, &format!("L{li}.xn"), &xn);
                self.draft_trace_push(true, &format!("L{li}.cn"), &cn);
                self.draft_trace_push(true, &format!("L{li}.q_raw"), &q_raw);
                self.draft_trace_push(true, &format!("L{li}.k_raw"), &k_self);
                self.draft_trace_push(true, &format!("L{li}.kc_raw"), &k_ctx_new);
                self.draft_trace_push(true, &format!("L{li}.v_raw"), &v_self);
                self.draft_trace_push(true, &format!("L{li}.vc_raw"), &v_ctx_new);
            }

            let mut q = rms_norm(&q_raw, Some(&layer.q_norm), self.cfg.rms_norm_eps, hd);
            let mut ks = rms_norm(&k_self, Some(&layer.k_norm), self.cfg.rms_norm_eps, hd);
            let mut kc_new = rms_norm(&k_ctx_new, Some(&layer.k_norm_ctx), self.cfg.rms_norm_eps, hd);
            if trace_on {
                self.draft_trace_push(true, &format!("L{li}.q_pre_rope"), &q);
                self.draft_trace_push(true, &format!("L{li}.ks_pre_rope"), &ks);
                self.draft_trace_push(true, &format!("L{li}.kc_pre_rope"), &kc_new);
                self.draft_trace_push(true, &format!("L{li}.v"), &v_self);
                self.draft_trace_push(true, &format!("L{li}.vc"), &v_ctx_new);
            }

            apply_rope_neox_f32(&mut q, seq, nh, hd, draft_pos, theta);
            apply_rope_neox_f32(&mut ks, seq, nkv, hd, draft_pos, theta);
            apply_rope_neox_f32(&mut kc_new, ctx_seq, nkv, hd, base_pos, theta);
            if trace_on {
                self.draft_trace_push(true, &format!("L{li}.q_rope"), &q);
                self.draft_trace_push(true, &format!("L{li}.ks_rope"), &ks);
                self.draft_trace_push(true, &format!("L{li}.kc_rope"), &kc_new);
            }

            kv.k_ctx[li].extend_from_slice(&kc_new);
            kv.v_ctx[li].extend_from_slice(&v_ctx_new);
            let total_ctx = kv.k_ctx[li].len() / kv_row;
            let kc_all = &kv.k_ctx[li];
            let vc_all = &kv.v_ctx[li];

            let mut attn = vec![0.0f32; seq * nh * hd];
            // Sliding-window layers (strata is_swa = {1,0,1}) attend only the last
            // `swa_window` context rows; full layers attend everything.
            let ctx_t0 = swa_ctx_t0(layer.swa, self.swa_window, total_ctx);
            for s in 0..seq {
                for head in 0..nh {
                    let kv_h = head / groups;
                    let qh = &q[s * nh * hd + head * hd..s * nh * hd + (head + 1) * hd];
                    let mut scores = Vec::with_capacity(total_ctx - ctx_t0 + seq);
                    let mut best = f32::NEG_INFINITY;
                    for t in ctx_t0..total_ctx {
                        let khc = &kc_all[t * kv_row + kv_h * hd..t * kv_row + (kv_h + 1) * hd];
                        let zc = scale * qh.iter().zip(khc).map(|(a, b)| a * b).sum::<f32>();
                        if zc > best { best = zc; }
                        scores.push((true, t, zc));
                    }
                    // Non-causal DFlash/DSpark draft block attention: every draft slot
                    // attends to the full context KV ring plus all draft block keys.
                    for t in 0..seq {
                        let kh = &ks[t * kv_row + kv_h * hd..t * kv_row + (kv_h + 1) * hd];
                        let z = scale * qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>();
                        if z > best { best = z; }
                        scores.push((false, t, z));
                    }
                    let exps: Vec<f32> = scores.iter().map(|(_, _, z)| (z - best).exp()).collect();
                    let inv = 1.0 / exps.iter().sum::<f32>();
                    for ((is_ctx, t, _), &e) in scores.iter().zip(&exps) {
                        let w = e * inv;
                        let vh = if *is_ctx {
                            &vc_all[*t * kv_row + kv_h * hd..*t * kv_row + (kv_h + 1) * hd]
                        } else {
                            &v_self[*t * kv_row + kv_h * hd..*t * kv_row + (kv_h + 1) * hd]
                        };
                        for d in 0..hd {
                            attn[s * nh * hd + head * hd + d] += w * vh[d];
                        }
                    }
                }
            }
            if trace_on {
                self.draft_trace_push(true, &format!("L{li}.attn"), &attn);
                self.draft_trace_push(true, &format!("L{li}.kc_all"), &kv.k_ctx[li]);
                self.draft_trace_push(true, &format!("L{li}.vc_all"), &kv.v_ctx[li]);
            }
            let o = linear_on_device(&self.device, &layer.o_proj, &attn, seq, nh * hd);
            if trace_on {
                self.draft_trace_push(true, &format!("L{li}.o_raw"), &o);
            }
            for (xi, oi) in x.iter_mut().zip(&o) {
                *xi += oi;
            }
            if trace_on {
                self.draft_trace_push(true, &format!("L{li}.x_attn"), &x);
            }

            let mn = rms_norm(&x, Some(&layer.post_attn_norm), self.cfg.rms_norm_eps, h);
            let gate = linear_on_device(&self.device, &layer.gate_proj, &mn, seq, h);
            let up = linear_on_device(&self.device, &layer.up_proj, &mn, seq, h);
            let swiglu: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(&g, &u)| g * sigmoid(g) * u)
                .collect();
            if trace_on {
                self.draft_trace_push(true, &format!("L{li}.mn"), &mn);
                self.draft_trace_push(true, &format!("L{li}.gate_raw"), &gate);
                self.draft_trace_push(true, &format!("L{li}.up_raw"), &up);
                self.draft_trace_push(true, &format!("L{li}.swiglu"), &swiglu);
            }
            let down = linear_on_device(&self.device, &layer.down_proj, &swiglu, seq, inter);
            if trace_on {
                self.draft_trace_push(true, &format!("L{li}.down_raw"), &down);
            }
            for (xi, di) in x.iter_mut().zip(&down) {
                *xi += di;
            }
            if trace_on {
                self.draft_trace_push(true, &format!("L{li}.x_mlp"), &x);
            }
        }
        kv.cached_len = base_pos + ctx_seq;
        drop(kv);
        if let Some(ref nw) = self.norm {
            x = rms_norm(&x, Some(nw), self.cfg.rms_norm_eps, h);
        }
        Ok(x)
    }
}

/// Rows of an MTP tap window that are committed context for the DFlare
/// drafter.
///
/// `current_pos` is the session frontier at draft time (`base_pos + 1 +
/// accepted` on the re-draft path, contract X4) and `base_pos` is the first
/// position of the tap window, so the difference is exactly the base row plus
/// the accepted drafts. Clamped to the window and to at least one row.
pub fn committed_context_rows(current_pos: usize, base_pos: usize, ctx_seq: usize) -> usize {
    current_pos.saturating_sub(base_pos).clamp(1, ctx_seq.max(1))
}

/// Committed tap rows used by the last DFlare draft.
///
/// Diagnostic tap, not state: the committed-rows gate reads it to prove the
/// row count comes from the session frontier instead of
/// `last_accepted_tokens`.
pub static INKLING2_DFLARE_COMMITTED_ROWS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

impl crate::MtpDepthProvider for Inkling2Loop {
    fn mtp_depth(&self) -> usize {
        if self.mtp_head.is_none() {
            return 0;
        }
        std::env::var("GRIM_MTP_DEPTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(3)
            // the DSpark drafter is trained with block size 8 (anchor + 7 masks):
            // drafting up to 7 lets the verifier accept any prefix of the block
            .clamp(1, 7)
    }

    fn predict_mtp_tokens(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
    ) -> Result<Vec<u32>> {
        let base_logits = self.forward(session, input_ids, positions, &[])?;
        self.predict_mtp_tokens_after_forward(session, &base_logits)
    }

    fn predict_mtp_tokens_after_forward(
        &self,
        session: &mut dyn SessionT,
        base_logits: &Tensor,
    ) -> Result<Vec<u32>> {
        let Some(ref mtp) = self.mtp_head else {
            return Ok(Vec::new());
        };
        let depth = self.mtp_depth();
        if depth == 0 {
            return Ok(Vec::new());
        }
        let (base_pos, ctx_seq, taps) = self
            .last_mtp_hiddens
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| (0, 0, Vec::new()));
        let h = self.cfg.hidden_size;
        if std::env::var_os("GRIM_MTP_DEBUG").is_some() && !taps.is_empty() {
            // Per-tap row digest (sum of squares) so a graph-vs-eager run can
            // be diffed per layer and per row at the same base_pos.
            for (ti, t) in taps.iter().enumerate() {
                let rows = if h == 0 { 0 } else { t.len() / h };
                let mut digest = String::new();
                for r in 0..rows.min(4) {
                    let s: f64 = t[r * h..(r + 1) * h]
                        .iter()
                        .map(|&v| (v as f64) * (v as f64))
                        .sum();
                    digest.push_str(&format!("{s:.6e} "));
                }
                eprintln!(
                    "[tap-row] base={base_pos} seq={ctx_seq} ti={ti} rows={rows} ssq={digest}"
                );
            }
        }
        let use_gpu_taps = Inkling2MtpHead::dflash_gpu_taps_enabled()
            && Inkling2MtpHead::dflash_gpu_ctx_enabled()
            && taps.is_empty()
            && ctx_seq > 0
            && mtp.ctx_mix_ch.is_some()
            && mtp.draft_output.is_some()
            && mtp.d2t.is_some();
        if !use_gpu_taps && (ctx_seq == 0 || taps.is_empty() || taps.iter().any(|t| t.len() != ctx_seq * h)) {
            return Ok(Vec::new());
        }
        let base_v = base_logits.to_vec_f32()?;
        let vocab = base_logits
            .shape()
            .dims()
            .last()
            .copied()
            .unwrap_or(self.cfg.unpadded_vocab_size);
        if vocab == 0 || base_v.len() < vocab {
            return Ok(Vec::new());
        }
        let last_row = &base_v[base_v.len() - vocab..];
        let mut cur_tok = last_row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        // Repeat-penalty realign: if the pipeline committed a token other than
        // this raw argmax, anchor the draft block on the committed token - the
        // verify window extends it, so the drafts must too (a raw-argmax anchor
        // under a flip conditions the drafter on a token never emitted, and
        // every flipped window rejects its whole draft).
        if let Ok(mut g) = self.emitted_override.lock() {
            if let Some(emitted) = g.take() {
                if std::env::var_os("GRIM_MTP_DEBUG").is_some() && emitted != cur_tok {
                    eprintln!("[realign] draft anchor {cur_tok} -> committed {emitted}");
                }
                cur_tok = emitted;
            }
        }

        // Neutrino-2 `eagle3_v2` sequential draft path (bypass DSpark block-mask).
        if mtp.ctx_mix_ch.is_some() && mtp.draft_output.is_some() && mtp.d2t.is_some() {
            mtp.ensure_ctx_seeded(ctx_seq, base_pos);
            let committed = committed_context_rows(session.current_pos(), base_pos, ctx_seq);
            INKLING2_DFLARE_COMMITTED_ROWS.store(committed, std::sync::atomic::Ordering::Relaxed);
            if use_gpu_taps {
                if let (Device::Rocm(target_ord), Ok(gs_guard)) = (&mtp.device, self.graph_state.lock()) {
                    if let Some(gs) = gs_guard.as_ref() {
                        if gs.mtp_taps_dev.len() >= 4 {
                            let mut tap_refs: Vec<&dyn grim_tensor::BackendStorage> = Vec::with_capacity(4);
                            let mut ok = true;
                            for i in 0..4 {
                                if let Some((tap_ord, b)) = gs.mtp_taps_dev[i].as_ref() {
                                    if *tap_ord == (*target_ord as usize)
                                        && b.shape().elem_count() >= ctx_seq * h
                                    {
                                        tap_refs.push(b.as_ref());
                                        continue;
                                    }
                                }
                                ok = false;
                                break;
                            }
                            if ok {
                                return mtp.forward_dflash_sequential(
                                    &self.embed,
                                    &[],
                                    Some(&tap_refs),
                                    base_pos,
                                    committed,
                                    cur_tok,
                                    depth,
                                );
                            }
                        }
                    }
                }
                return Ok(Vec::new());
            }
            let refs: Vec<&[f32]> = taps.iter().map(|v| v.as_slice()).collect();
            return mtp.forward_dflash_sequential(
                &self.embed,
                &refs,
                None,
                base_pos,
                committed,
                cur_tok,
                depth,
            );
        }

        // DSpark/dflash block: slot 0 is the anchor token (prefer Neutrino-2's
        // own `draft_embd` table when `cur_tok` is in `d2t`), slots 1..=depth are mask_embed.
        let emb_raw = if let (Some(de), Some(t2d)) = (&mtp.draft_embd, &mtp.t2d) {
            if let Some(&d_id) = t2d.get(&cur_tok) {
                de.forward(&[d_id], 1, h)?.to_vec_f32()?
            } else {
                self.embed.forward(&[cur_tok], 1, h)?.to_vec_f32()?
            }
        } else {
            self.embed.forward(&[cur_tok], 1, h)?.to_vec_f32()?
        };
        let emb_0 = rms_norm(&emb_raw, Some(&self.embed_norm), self.cfg.rms_norm_eps, h);
        let block_len = depth + 1;
        let mut block_embeds = Vec::with_capacity(block_len * h);
        block_embeds.extend_from_slice(&emb_0);
        for k in 1..block_len {
            if let Some(ref me) = mtp.mask_embed {
                let off = if me.len() >= k * h { (k - 1) * h } else { 0 };
                block_embeds.extend_from_slice(&me[off..off + h]);
            } else {
                block_embeds.extend_from_slice(&emb_0);
            }
        }
        let refs: Vec<&[f32]> = taps.iter().map(|v| v.as_slice()).collect();
        mtp.ensure_ctx_seeded(ctx_seq, base_pos);
        // Committed context = rows the session kept since this tap window's
        // base position. Never `last_accepted_tokens` (contract X4): the
        // wrapper stores EMITTED = accepted + 1 there, and on the reject path
        // the value is stale until the re-draft, so the old `1 + accepted`
        // over-counted by one and conditioned on rejected draft rows.
        let committed = committed_context_rows(session.current_pos(), base_pos, ctx_seq);
        if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
            eprintln!(
                "[draft-taps] base_pos={base_pos} ctx_seq={ctx_seq} session_pos={} committed={committed} taps={}",
                session.current_pos(),
                taps.len()
            );
        }
        INKLING2_DFLARE_COMMITTED_ROWS.store(committed, std::sync::atomic::Ordering::Relaxed);
        let draft_hs = mtp.forward_draft_at(&refs, base_pos, committed, &block_embeds)?;

        let mut preds = Vec::with_capacity(depth);
        if let Some(ref mk) = mtp.markov {
            let nt = mtp.cfg.target_layer_ids.len().min(refs.len());
            let row_base = 3 * nt;
            let row = &mtp.fuse_weight[row_base..(row_base + nt).min(mtp.fuse_weight.len())];
            let max_w = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|&v| (v - max_w).exp()).collect();
            let inv_sum = 1.0 / exps.iter().sum::<f32>().max(1e-12);
            let mut ctx_m = vec![0.0f32; h];
            // f_rnn conditions on the last COMMITTED row (rejected draft rows
            // of the previous verify batch are not context).
            let last_off = (committed.max(1) - 1) * h;
            for (ti, th) in refs.iter().take(nt).enumerate() {
                let w = exps.get(ti).copied().unwrap_or(1.0 / nt.max(1) as f32) * inv_sum;
                for (d, &v) in ctx_m.iter_mut().zip(th[last_off..last_off + h].iter()) {
                    *d += w * v;
                }
            }
            let f_rnn = rms_norm(&ctx_m, Some(&mk.dflare_norm), mtp.cfg.rms_norm_eps, h);
            let rank = mk.rank;
            let rnn_in = 2 * h + 2 * rank;
            if inkling2_draft_device_chain() && matches!(self.device, Device::Rocm(_)) {
                return self.predict_markov_device(mtp, mk, &draft_hs, &f_rnn, cur_tok, block_len);
            }
            let mut state = vec![0.0f32; rank];
            for k in 1..block_len {
                let hidden_i = &draft_hs[k * h..(k + 1) * h];
                let tid = (cur_tok as usize).min(mk.vocab - 1);
                let w1_prev = &mk.markov_w1[tid * rank..(tid + 1) * rank];
                // Exact dspark.cpp concat order: [state, w1_prev, hidden_i, f_rnn]
                let layout = markov_step_layout(rank, h);
                debug_assert_eq!(layout.rnn_in, rnn_in);
                let mut inp = Vec::with_capacity(rnn_in);
                inp.extend_from_slice(&state);
                inp.extend_from_slice(w1_prev);
                inp.extend_from_slice(hidden_i);
                inp.extend_from_slice(&f_rnn);
                let mut joint = linear_on_device(&self.device, &mk.rnn_proj, &inp, 1, rnn_in);
                for (g, &b) in joint.iter_mut().zip(mk.rnn_bias.iter()) {
                    *g += b;
                }
                let mut markov = vec![0.0f32; rank];
                markov_gru_update(&joint, &mut state, &mut markov);
                let delta = linear_on_device(&self.device, &mk.hidden_out, &markov, 1, rank);
                let mut out_h = vec![0.0f32; h];
                for d in 0..h {
                    out_h[d] = hidden_i[d] + delta[d] + mk.hidden_bias[d];
                }
                let logits_v = linear_on_device(&self.device, &self.unembed, &out_h, 1, h);
                if std::env::var_os("GRIM_DRAFT_PROBE").is_some() {
                    let mut top: Vec<(usize, f32)> =
                        logits_v.iter().enumerate().map(|(i, &v)| (i, v)).collect();
                    top.sort_by(|a, b| b.1.total_cmp(&a.1));
                    top.truncate(3);
                    eprintln!(
                        "[draft-probe] anchor={cur_tok} k={k} top={:?} margin0={:.3} margin1={:.3}",
                        top.iter().map(|(i, _)| i).collect::<Vec<_>>(),
                        top[0].1 - top[1].1,
                        top[1].1 - top.get(2).map(|x| x.1).unwrap_or(f32::MIN),
                    );
                }
                let next_tok = argmax_first_wins(&logits_v, self.cfg.unpadded_vocab_size);
                preds.push(next_tok);
                cur_tok = next_tok;
            }
        } else if let Some(ref dm) = mtp.dspark_markov {
            let nt = mtp.cfg.target_layer_ids.len().min(refs.len());
            let row_base = 3 * nt;
            let row = &mtp.fuse_weight[row_base..(row_base + nt).min(mtp.fuse_weight.len())];
            let max_w = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|&v| (v - max_w).exp()).collect();
            let inv_sum = 1.0 / exps.iter().sum::<f32>().max(1e-12);
            let mut ctx_m = vec![0.0f32; h];
            let last_off = (committed.max(1) - 1) * h;
            for (ti, th) in refs.iter().take(nt).enumerate() {
                let w = exps.get(ti).copied().unwrap_or(1.0 / nt.max(1) as f32) * inv_sum;
                for (d, &v) in ctx_m.iter_mut().zip(th[last_off..last_off + h].iter()) {
                    *d += w * v;
                }
            }
            let f_rnn = rms_norm(&ctx_m, Some(&dm.dflare_norm), mtp.cfg.rms_norm_eps, h);
            let rank = dm.rank;
            let rnn_in = 2 * h + 2 * rank;
            let mut state = vec![0.0f32; rank];
            for k in 1..block_len {
                let hidden_i = &draft_hs[k * h..(k + 1) * h];
                let tid = (cur_tok as usize).min(dm.vocab - 1);
                let w1_prev = &dm.markov_w1[tid * rank..(tid + 1) * rank];
                let mut inp = Vec::with_capacity(rnn_in);
                inp.extend_from_slice(&state);
                inp.extend_from_slice(w1_prev);
                inp.extend_from_slice(hidden_i);
                inp.extend_from_slice(&f_rnn);
                let mut joint = linear_on_device(&self.device, &dm.joint_proj, &inp, 1, rnn_in);
                for (g, &b) in joint.iter_mut().zip(dm.joint_bias.iter()) {
                    *g += b;
                }
                let mut markov = vec![0.0f32; rank];
                for r_i in 0..rank {
                    let gate = 1.0 / (1.0 + (-joint[r_i]).exp());
                    let cand = joint[rank + r_i].tanh();
                    state[r_i] = gate * state[r_i] + (1.0 - gate) * cand;
                    markov[r_i] = joint[2 * rank + r_i].tanh();
                }
                let base_l = linear_on_device(&self.device, &self.unembed, hidden_i, 1, h);
                let delta_l = linear_on_device(&self.device, &dm.markov_w2, &markov, 1, rank);
                let vlim = self.cfg.unpadded_vocab_size.min(base_l.len()).min(delta_l.len());
                let logits_v: Vec<f32> = (0..vlim)
                    .map(|i| base_l[i] + delta_l[i] + dm.markov_w2_bias.get(i).copied().unwrap_or(0.0))
                    .collect();
                if std::env::var_os("GRIM_DRAFT_PROBE").is_some() {
                    let mut top: Vec<(usize, f32)> =
                        logits_v.iter().enumerate().map(|(i, &v)| (i, v)).collect();
                    top.sort_by(|a, b| b.1.total_cmp(&a.1));
                    top.truncate(3);
                    eprintln!(
                        "[draft-probe] anchor={cur_tok} k={k} top={:?} margin0={:.3} margin1={:.3}",
                        top.iter().map(|(i, _)| i).collect::<Vec<_>>(),
                        top[0].1 - top.get(1).map(|x| x.1).unwrap_or(f32::MIN),
                        top.get(1).map(|x| x.1).unwrap_or(0.0) - top.get(2).map(|x| x.1).unwrap_or(f32::MIN),
                    );
                }
                let next_tok = logits_v
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
                preds.push(next_tok);
                cur_tok = next_tok;
            }
        } else if let (Some(d_out), Some(d2t)) = (&mtp.draft_output, &mtp.d2t) {
            // Dedicated Neutrino-2 dflash step: project through the 32,826-token
            // draft head output.weight and map draft index i -> d2t[i].
            let d_vocab = d2t.len();
            for k in 1..block_len {
                let xk = &draft_hs[k * h..(k + 1) * h];
                let logits_v = linear_on_device(&self.device, d_out, xk, 1, h);
                let draft_id = argmax_first_wins(&logits_v, d_vocab);
                let target_id = d2t.get(draft_id as usize).copied().unwrap_or(draft_id);
                preds.push(target_id);
            }
        } else {
            if inkling2_draft_device_chain() && matches!(self.device, Device::Rocm(_)) {
                return self.draft_argmax_device(mtp, &draft_hs, block_len);
            }
            for k in 1..block_len {
                let xk = &draft_hs[k * h..(k + 1) * h];
                let logits_v = linear_on_device(&self.device, &self.unembed, xk, 1, h);
                let next_tok = argmax_first_wins(&logits_v, self.cfg.unpadded_vocab_size);
                preds.push(next_tok);
            }
        }
        Ok(preds)
    }
}

impl Inkling2Loop {
    /// B5 device draft chain (markov arm): the per-step loop stays
    /// device-resident — joint GEMV, bias add, GRU update (sigmoid/tanh/axpy
    /// kernels), delta GEMV, unembed GEMV and the argmax
    /// (`gpu_argmax_into_dev`) never leave the GPU. Per step there is ONE tiny
    /// H2D (the next `markov_w1` row) and ONE 4-byte D2H (the drafted id, read
    /// through pinned staging). Honest deviation from the "single D2H" brief:
    /// the backend exposes no public u32->f32 cast or u32-index row gather, so
    /// the chain cannot select the next `markov_w1` row on device from the
    /// argmax result; the 4-byte id read IS the drafted-ids D2H.
    fn predict_markov_device(
        &self,
        mtp: &Inkling2MtpHead,
        mk: &Inkling2MarkovHead,
        draft_hs: &[f32],
        f_rnn: &[f32],
        mut cur_tok: u32,
        block_len: usize,
    ) -> Result<Vec<u32>> {
        use grim_tensor::backend::ElementwiseOps as _;
        use grim_tensor::CoreTensorOps as _;
        use grim_tensor::MemoryOps as _;
        let Device::Rocm(ord) = self.device else {
            return Err(grim_core::error::Error::Backend(
                "draft chain: device-resident markov loop requires ROCm".into(),
            ));
        };
        let rocm = grim_backend_rocm::RocmDevice::shared(ord as usize);
        let _guard = grim_backend_rocm::DeviceGuard::set(ord as i32);
        let h = mtp.cfg.hidden_size;
        let rank = mk.rank;
        let layout = markov_step_layout(rank, h);
        let n_steps = block_len.saturating_sub(1);
        let mut preds = Vec::with_capacity(n_steps);
        if n_steps == 0 {
            return Ok(preds);
        }

        // Pinned staging cell + event for the 4-byte id readback (context
        // pinned under the DeviceGuard above; memory/pinned.rs lesson).
        let mut pinned: *mut std::ffi::c_void = std::ptr::null_mut();
        let hp = unsafe { grim_backend_rocm::hipHostMalloc(&mut pinned, 4, 0) };
        if hp != 0 {
            return Err(grim_core::error::Error::Backend(format!(
                "draft chain pinned: hipHostMalloc {hp}"
            )));
        }
        let mut ev: *mut std::ffi::c_void = std::ptr::null_mut();
        let ec = unsafe { grim_backend_rocm::hipEventCreate(&mut ev) };
        if ec != 0 {
            let _ = unsafe { grim_backend_rocm::hipHostFree(pinned) };
            return Err(grim_core::error::Error::Backend(format!(
                "draft chain ev: hipEventCreate {ec}"
            )));
        }

        let wrap = |a: &std::sync::Arc<dyn grim_tensor::BackendStorage>,
                    rows: usize,
                    cols: usize|
         -> Tensor {
            Tensor::new(
                std::sync::Arc::clone(a),
                Shape::new(vec![rows, cols]),
                grim_tensor::DType::F32,
                grim_tensor::QuantProvenance::default(),
                self.device.clone(),
            )
        };
        fn rocm_ref<'a>(
            a: &'a std::sync::Arc<dyn grim_tensor::BackendStorage>,
        ) -> std::result::Result<&'a grim_backend_rocm::RocmStorage, grim_core::error::Error> {
            grim_backend_rocm::as_rocm(a.as_ref())
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))
        }
        let dev_ptr = |a: &std::sync::Arc<dyn grim_tensor::BackendStorage>|
         -> std::result::Result<u64, grim_core::error::Error> {
            Ok(grim_backend_rocm::as_rocm(a.as_ref())
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?
                .device_ptr_u64()
                .ok_or_else(|| {
                    grim_core::error::Error::Backend("draft chain: storage has no device ptr".into())
                })?)
        };

        // Persistent per-call device buffers (uploaded once).
        let state_dev: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
            rocm.zeros(&Shape::new(vec![1, rank]), grim_tensor::DType::F32)?,
        );
        let inp_dev: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
            rocm.zeros(&Shape::new(vec![1, layout.rnn_in]), grim_tensor::DType::F32)?,
        );
        let frnn_dev: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
            rocm.from_cpu(f_rnn, &Shape::new(vec![1, h]), grim_tensor::DType::F32)?,
        );
        let hid_rows: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
            rocm.from_cpu(
                draft_hs,
                &Shape::new(vec![block_len, h]),
                grim_tensor::DType::F32,
            )?,
        );
        let bias_dev: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
            rocm.from_cpu(
                &mk.rnn_bias,
                &Shape::new(vec![mk.rnn_bias.len()]),
                grim_tensor::DType::F32,
            )?,
        );
        let hbias_dev: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
            rocm.from_cpu(
                &mk.hidden_bias,
                &Shape::new(vec![mk.hidden_bias.len()]),
                grim_tensor::DType::F32,
            )?,
        );
        let ids_dev: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
            rocm.zeros(&Shape::new(vec![n_steps]), grim_tensor::DType::U32)?,
        );
        let ids_ptr = dev_ptr(&ids_dev)?;
        let stream = rocm.active_stream();

        let res: Result<Vec<u32>> = (|| {
            for k in 1..block_len {
                let tid = (cur_tok as usize).min(mk.vocab - 1);
                let w1_prev = &mk.markov_w1[tid * rank..(tid + 1) * rank];
                let w1_dev: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
                    rocm.from_cpu(
                        w1_prev,
                        &Shape::new(vec![1, rank]),
                        grim_tensor::DType::F32,
                    )?,
                );
                // Assemble inp = [state, w1_prev, hidden_i, f_rnn] (D2D copies
                // + one tiny H2D), per markov_step_layout's byte offsets.
                rocm.copy_bytes_into(
                    inp_dev.as_ref(),
                    layout.state_off * 4,
                    state_dev.as_ref(),
                    0,
                    rank * 4,
                )?;
                rocm.copy_bytes_into(
                    inp_dev.as_ref(),
                    layout.w1_off * 4,
                    w1_dev.as_ref(),
                    0,
                    rank * 4,
                )?;
                rocm.copy_bytes_into(
                    inp_dev.as_ref(),
                    layout.hidden_off * 4,
                    hid_rows.as_ref(),
                    k * h * 4,
                    h * 4,
                )?;
                rocm.copy_bytes_into(
                    inp_dev.as_ref(),
                    layout.frnn_off * 4,
                    frnn_dev.as_ref(),
                    0,
                    h * 4,
                )?;

                // joint = rnn_proj(inp) + rnn_bias  (device GEMV, no readback)
                let joint_t = mk.rnn_proj.forward(&wrap(&inp_dev, 1, layout.rnn_in))?;
                let joint_st = joint_t.storage().as_ref();
                rocm.inkling2_add_inplace(joint_st, bias_dev.as_ref(), layout.rnn_in)?;
                let (j0, _) = rocm.narrow_rows(
                    joint_st,
                    0,
                    1,
                    rank,
                    &Shape::new(vec![1, rank]),
                )?;
                let (j1, _) = rocm.narrow_rows(
                    joint_st,
                    1,
                    1,
                    rank,
                    &Shape::new(vec![1, rank]),
                )?;
                let (j2, _) = rocm.narrow_rows(
                    joint_st,
                    2,
                    1,
                    rank,
                    &Shape::new(vec![1, rank]),
                )?;

                // GRU update on device: state = g*state + (1-g)*tanh(j1);
                // markov = tanh(j2). Mirrors markov_gru_update.
                let gs: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
                    rocm.zeros(&Shape::new(vec![1, rank]), grim_tensor::DType::F32)?,
                );
                rocm.copy_bytes_into(gs.as_ref(), 0, state_dev.as_ref(), 0, rank * 4)?;
                rocm.sigmoid_mul_into(j0.as_ref(), rocm_ref(&gs)?)?;
                let cand: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
                    rocm.zeros(&Shape::new(vec![1, rank]), grim_tensor::DType::F32)?,
                );
                rocm.tanh_softcap_into(j1.as_ref(), 1.0, rocm_ref(&cand)?)?;
                let gc: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
                    rocm.zeros(&Shape::new(vec![1, rank]), grim_tensor::DType::F32)?,
                );
                rocm.copy_bytes_into(gc.as_ref(), 0, cand.as_ref(), 0, rank * 4)?;
                rocm.sigmoid_mul_into(j0.as_ref(), rocm_ref(&gc)?)?;
                let t1: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
                    rocm.zeros(&Shape::new(vec![1, rank]), grim_tensor::DType::F32)?,
                );
                rocm.axpy_into(gs.as_ref(), 1.0, cand.as_ref(), rocm_ref(&t1)?)?;
                let state_new: std::sync::Arc<dyn grim_tensor::BackendStorage> =
                    std::sync::Arc::from(
                        rocm.zeros(&Shape::new(vec![1, rank]), grim_tensor::DType::F32)?,
                    );
                rocm.axpy_into(t1.as_ref(), -1.0, gc.as_ref(), rocm_ref(&state_new)?)?;
                rocm.copy_bytes_into(state_dev.as_ref(), 0, state_new.as_ref(), 0, rank * 4)?;
                let markov: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
                    rocm.zeros(&Shape::new(vec![1, rank]), grim_tensor::DType::F32)?,
                );
                rocm.tanh_softcap_into(j2.as_ref(), 1.0, rocm_ref(&markov)?)?;

                // delta = hidden_out(markov); out_h = hidden_i + delta + bias
                let delta_t = mk.hidden_out.forward(&wrap(&markov, 1, rank))?;
                let (hid_i, _) = rocm.narrow_rows(
                    hid_rows.as_ref(),
                    k,
                    1,
                    h,
                    &Shape::new(vec![1, h]),
                )?;
                let out_h: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
                    rocm.zeros(&Shape::new(vec![1, h]), grim_tensor::DType::F32)?,
                );
                rocm.axpy_into(hid_i.as_ref(), 1.0, delta_t.storage().as_ref(), rocm_ref(&out_h)?)?;
                rocm.inkling2_add_inplace(out_h.as_ref(), hbias_dev.as_ref(), h)?;

                // logits = unembed(out_h); argmax over the unpadded vocab
                // straight into this step's ids slot (no readback).
                let logits_t = self.unembed.forward(&wrap(&out_h, 1, h))?;
                let lg_ptr = dev_ptr(&std::sync::Arc::clone(logits_t.storage()))?;
                rocm.gpu_argmax_into_dev(
                    lg_ptr,
                    self.cfg.unpadded_vocab_size,
                    ids_ptr + (4 * (k - 1)) as u64,
                )?;

                // One 4-byte D2H per step through pinned staging (the drafted
                // id feeds the next w1_prev row gather).
                let r = unsafe {
                    grim_backend_rocm::hipMemcpyAsync(
                        pinned,
                        (ids_ptr + (4 * (k - 1)) as u64) as *const std::ffi::c_void,
                        4,
                        grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                        stream,
                    )
                };
                if r != 0 {
                    return Err(grim_core::error::Error::Backend(format!(
                        "draft chain id d2h: hipMemcpyAsync {r}"
                    )));
                }
                let _ = unsafe { grim_backend_rocm::hipEventRecord(ev, stream) };
                let es = unsafe { grim_backend_rocm::hipEventSynchronize(ev) };
                if es != 0 {
                    return Err(grim_core::error::Error::Backend(format!(
                        "draft chain id d2h: hipEventSynchronize {es}"
                    )));
                }
                let next_tok = unsafe { *(pinned as *const u32) };
                preds.push(next_tok);
                cur_tok = next_tok;
            }
            Ok(preds)
        })();

        let _ = unsafe { grim_backend_rocm::hipEventDestroy(ev) };
        let _ = unsafe { grim_backend_rocm::hipHostFree(pinned) };
        res
    }

    /// B5 device draft chain (no-markov arm): each draft row goes unembed GEMV
    /// + `gpu_argmax_into_dev` on device; ONE small D2H of the drafted ids at
    /// the end.
    fn draft_argmax_device(
        &self,
        mtp: &Inkling2MtpHead,
        draft_hs: &[f32],
        block_len: usize,
    ) -> Result<Vec<u32>> {
        use grim_tensor::backend::ElementwiseOps as _;
        use grim_tensor::CoreTensorOps as _;
        let Device::Rocm(ord) = self.device else {
            return Err(grim_core::error::Error::Backend(
                "draft chain: device-resident argmax loop requires ROCm".into(),
            ));
        };
        let rocm = grim_backend_rocm::RocmDevice::shared(ord as usize);
        let _guard = grim_backend_rocm::DeviceGuard::set(ord as i32);
        let h = mtp.cfg.hidden_size;
        let n_steps = block_len.saturating_sub(1);
        let mut preds = Vec::with_capacity(n_steps);
        if n_steps == 0 {
            return Ok(preds);
        }
        let wrap = |a: &std::sync::Arc<dyn grim_tensor::BackendStorage>,
                    rows: usize,
                    cols: usize|
         -> Tensor {
            Tensor::new(
                std::sync::Arc::clone(a),
                Shape::new(vec![rows, cols]),
                grim_tensor::DType::F32,
                grim_tensor::QuantProvenance::default(),
                self.device.clone(),
            )
        };
        let hid_rows: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
            rocm.from_cpu(
                draft_hs,
                &Shape::new(vec![block_len, h]),
                grim_tensor::DType::F32,
            )?,
        );
        let ids_dev: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(
            rocm.zeros(&Shape::new(vec![n_steps]), grim_tensor::DType::U32)?,
        );
        let ids_ptr = grim_backend_rocm::as_rocm(ids_dev.as_ref())
            .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?
            .device_ptr_u64()
            .ok_or_else(|| {
                grim_core::error::Error::Backend("draft chain: ids has no device ptr".into())
            })?;
        let stream = rocm.active_stream();
        for k in 1..block_len {
            let (row, _) = grim_backend_rocm::RocmDevice::shared(ord as usize).narrow_rows(
                hid_rows.as_ref(),
                k,
                1,
                h,
                &Shape::new(vec![1, h]),
            )?;
            let logits_t = self.unembed.forward(&wrap(
                &(std::sync::Arc::from(row) as std::sync::Arc<dyn grim_tensor::BackendStorage>),
                1,
                h,
            ))?;
            let lg_ptr = grim_backend_rocm::as_rocm(logits_t.storage().as_ref())
                .map_err(|e| grim_core::error::Error::Backend(e.to_string()))?
                .device_ptr_u64()
                .ok_or_else(|| {
                    grim_core::error::Error::Backend("draft chain: logits has no device ptr".into())
                })?;
            rocm.gpu_argmax_into_dev(
                lg_ptr,
                self.cfg.unpadded_vocab_size,
                ids_ptr + (4 * (k - 1)) as u64,
            )?;
        }
        // ONE small D2H of the drafted ids.
        let mut pinned: *mut std::ffi::c_void = std::ptr::null_mut();
        let hp = unsafe { grim_backend_rocm::hipHostMalloc(&mut pinned, n_steps * 4, 0) };
        if hp != 0 {
            return Err(grim_core::error::Error::Backend(format!(
                "draft chain pinned: hipHostMalloc {hp}"
            )));
        }
        let mut ev: *mut std::ffi::c_void = std::ptr::null_mut();
        let ec = unsafe { grim_backend_rocm::hipEventCreate(&mut ev) };
        if ec != 0 {
            let _ = unsafe { grim_backend_rocm::hipHostFree(pinned) };
            return Err(grim_core::error::Error::Backend(format!(
                "draft chain ev: hipEventCreate {ec}"
            )));
        }
        let r = unsafe {
            grim_backend_rocm::hipMemcpyAsync(
                pinned,
                ids_ptr as *const std::ffi::c_void,
                n_steps * 4,
                grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                stream,
            )
        };
        if r == 0 {
            let _ = unsafe { grim_backend_rocm::hipEventRecord(ev, stream) };
            let es = unsafe { grim_backend_rocm::hipEventSynchronize(ev) };
            if es == 0 {
                for i in 0..n_steps {
                    preds.push(unsafe { *((pinned as *const u32).add(i)) });
                }
            } else {
                return Err(grim_core::error::Error::Backend(format!(
                    "draft chain ids d2h: hipEventSynchronize {es}"
                )));
            }
        } else {
            return Err(grim_core::error::Error::Backend(format!(
                "draft chain ids d2h: hipMemcpyAsync {r}"
            )));
        }
        let _ = unsafe { grim_backend_rocm::hipEventDestroy(ev) };
        let _ = unsafe { grim_backend_rocm::hipHostFree(pinned) };
        Ok(preds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use grim_core::architecture::ModelArchitecture;
    use grim_tensor::provider::{TensorMeta, TensorProvider};
    use grim_tensor::{DType as TDType, QuantProvenance};
    use std::collections::HashMap;

    // ---- B5 device draft chain: CPU oracle tests for the pure step-plan helpers ----

    /// Oracle: `markov_gru_update` must reproduce the original inline GRU math
    /// (the legacy host loop, copied verbatim below) bit-for-bit.
    #[test]
    fn markov_gru_update_matches_legacy_inline_math() {
        let rank = 16;
        let mut rng: u64 = 0x9e3779b97f4a7c15;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng % 20001) as f32 / 1000.0 - 10.0
        };
        for _case in 0..64 {
            let joint: Vec<f32> = (0..3 * rank).map(|_| next()).collect();
            let state0: Vec<f32> = (0..rank).map(|_| next()).collect();

            // legacy inline loop (the pre-B5 host code)
            let mut state = state0.clone();
            let mut markov_legacy = vec![0.0f32; rank];
            for r_i in 0..rank {
                let gate = 1.0 / (1.0 + (-joint[r_i]).exp());
                let cand = joint[rank + r_i].tanh();
                state[r_i] = gate * state[r_i] + (1.0 - gate) * cand;
                markov_legacy[r_i] = joint[2 * rank + r_i].tanh();
            }

            let mut state_h = state0.clone();
            let mut markov_h = vec![0.0f32; rank];
            markov_gru_update(&joint, &mut state_h, &mut markov_h);
            assert_eq!(state, state_h, "state update diverged from legacy math");
            assert_eq!(markov_legacy, markov_h, "markov vector diverged from legacy math");
        }
    }

    /// Oracle: the step-plan layout must reproduce the exact dspark.cpp concat
    /// order `[state, w1_prev, hidden_i, f_rnn]` the legacy loop built.
    #[test]
    fn markov_step_layout_rebuilds_legacy_concat() {
        let (rank, h) = (8, 12);
        let layout = markov_step_layout(rank, h);
        assert_eq!(layout.rnn_in, 2 * h + 2 * rank);
        assert_eq!(layout.state_off, 0);
        assert_eq!(layout.w1_off, rank);
        assert_eq!(layout.hidden_off, 2 * rank);
        assert_eq!(layout.frnn_off, 2 * rank + h);
        let state: Vec<f32> = (0..rank).map(|i| i as f32).collect();
        let w1: Vec<f32> = (0..rank).map(|i| 100.0 + i as f32).collect();
        let hid: Vec<f32> = (0..h).map(|i| 200.0 + i as f32).collect();
        let frnn: Vec<f32> = (0..h).map(|i| 300.0 + i as f32).collect();
        // legacy concat
        let mut legacy = Vec::with_capacity(layout.rnn_in);
        legacy.extend_from_slice(&state);
        legacy.extend_from_slice(&w1);
        legacy.extend_from_slice(&hid);
        legacy.extend_from_slice(&frnn);
        // layout-driven rebuild (what the device chain writes per segment)
        let mut buf = vec![0.0f32; layout.rnn_in];
        buf[layout.state_off..layout.state_off + rank].copy_from_slice(&state);
        buf[layout.w1_off..layout.w1_off + rank].copy_from_slice(&w1);
        buf[layout.hidden_off..layout.hidden_off + h].copy_from_slice(&hid);
        buf[layout.frnn_off..layout.frnn_off + h].copy_from_slice(&frnn);
        assert_eq!(legacy, buf);
    }

    /// Oracle: first-index-wins argmax (device tie semantics) vs the legacy
    /// `max_by` (last-index-wins on exact ties).
    #[test]
    fn argmax_first_wins_matches_device_tie_semantics() {
        let v = [1.0f32, 3.0, 2.0, 3.0, 0.0];
        assert_eq!(argmax_first_wins(&v, 5), 1);
        assert_eq!(argmax_first_wins(&v, 3), 1);
        assert_eq!(argmax_first_wins(&v, 0), 0);
        let legacy: u32 = v
            .iter()
            .take(5)
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        assert_ne!(legacy, argmax_first_wins(&v, 5), "tie must flip to first index");
        // non-tie values agree with the legacy argmax
        let w = [0.1f32, -2.0, 7.5, 3.0];
        let legacy_w = w
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        assert_eq!(legacy_w, argmax_first_wins(&w, 4));
    }

    const INKLING2_CONFIG: &str = r#"{
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "d_rel": 16,
            "rel_extent": 1024,
            "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
            "sconv_kernel_size": 4,
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "intermediate_size": 1152,
            "route_scale": 8.0,
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64}
        }
    }"#;

    /// GPU op-parity: the device rmsnorm kernel vs the host rms_norm on the
    /// exact groupings the draft head uses (per-h, per-hd). Fails loudly with
    /// the max diff — run with GRIM_GPU_TEST=1.
    #[test]
    fn gpu_rmsnorm_matches_host_oracle() {
        if std::env::var("GRIM_GPU_TEST").is_err() {
            eprintln!("[test-skip] set GRIM_GPU_TEST=1 to run");
            return;
        }
        let device = Device::Rocm(0);
        let rocm = grim_backend_rocm::RocmDevice::shared(0);
        let eps = 1e-6f32;

        // deterministic pseudo-random data (LCG), includes large/small magnitudes
        let mut st = 0x12345678u64;
        let mut rnd = move || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32 - 1.0) * (1.0 + (st >> 60) as f32)
        };

        for (rows, dim, tag) in [(4, 2304, "per-h"), (96, 128, "per-hd-q"), (8, 1024, "per-hd-k")] {
            let x: Vec<f32> = (0..rows * dim).map(|_| rnd()).collect();
            let w: Vec<f32> = (0..dim).map(|_| 0.5 + rnd().abs()).collect();
            let host = rms_norm(&x, Some(&w), eps, dim);

            let x_dev = grim_backend_rocm::RocmStorage::alloc_gpu(
                &Shape::new(vec![rows, dim]),
                grim_tensor::DType::F32,
                &rocm.allocator_handle(),
                rocm.ordinal(),
            )
            .expect("alloc x");
            rocm.write_f32_into(&x_dev, &x).expect("write x");
            let w_cpu = grim_backend_cpu::cpu_tensor(w.clone(), Shape::new(vec![dim]));
            let w_dev = grim_nn::modules::move_to_device(&w_cpu, &device).expect("w to dev");

            let (out, _h) = rocm
                .inkling2_rmsnorm(&x_dev, Some(w_dev.storage().as_ref()), rows, dim, eps)
                .expect("rmsnorm");
            rocm.synchronize();
            let dev = out.to_cpu_vec_f32().expect("read out");
            // Non-finite must fail directly: f32::max(0, NaN) = 0 hides a NaN kernel.
            let bad = dev.iter().filter(|v| !v.is_finite()).count();
            let max_diff = host
                .iter()
                .zip(&dev)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let denom = host.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            let rel = max_diff / denom;
            eprintln!("[rmsnorm-parity] {tag}: max|host-dev|={max_diff:.6} rel={rel:.6} nonfinite={bad}");
            assert_eq!(bad, 0, "{tag}: device rmsnorm emitted {bad} non-finite values");
            assert!(
                max_diff < 1e-3,
                "{tag}: device rmsnorm diverges from host oracle: max={max_diff}"
            );
        }
    }

    #[test]
    fn swa_window_bounds_are_total() {
        // Full layers always start at 0.
        assert_eq!(super::swa_ctx_t0(false, 1025, 10), 0);
        assert_eq!(super::swa_ctx_t0(false, 1025, 100_000), 0);
        // SWA layer with context shorter than the window sees everything.
        assert_eq!(super::swa_ctx_t0(true, 1025, 0), 0);
        assert_eq!(super::swa_ctx_t0(true, 1025, 1024), 0);
        assert_eq!(super::swa_ctx_t0(true, 1025, 1025), 0);
        // SWA layer past the window keeps exactly `window` rows.
        assert_eq!(super::swa_ctx_t0(true, 1025, 1026), 1);
        assert_eq!(super::swa_ctx_t0(true, 1025, 50_000), 50_000 - 1025);
        // window=0 must not invert into "score nothing".
        assert_eq!(super::swa_ctx_t0(true, 0, 7), 0);
    }

    #[test]
    fn p2p_counters_expose_calls_bytes_syncs() {
        // Monotonic snapshot with the exact public field set the CLI consumes.
        let a = p2p_counters();
        let b = p2p_counters();
        assert!(b.calls >= a.calls);
        assert!(b.bytes >= a.bytes);
        assert!(b.syncs >= a.syncs);
        let manual = P2pCounters { calls: 1, bytes: 2, syncs: 3 };
        assert_eq!((manual.calls, manual.bytes, manual.syncs), (1, 2, 3));
    }

    #[test]
    fn parses_inkling2_loop_config() {
        let v: serde_json::Value = serde_json::from_str(INKLING2_CONFIG).unwrap();
        let cfg = Inkling2LoopConfig::from_hf(&v);
        assert_eq!(cfg.name(), "inkling2_loop");
        assert_eq!(cfg.hidden_size, 2304);
        assert_eq!(cfg.loop_layer_index_start, 6);
        assert_eq!(cfg.loop_num_passes, 3);
        assert_eq!(cfg.layer_is_full.iter().filter(|f| **f).count(), 4);
        assert!(cfg.layer_is_full[5]);
        assert!(!cfg.layer_is_full[4]);
    }

    #[test]
    fn dispatches_inkling2_loop_architecture() {
        assert_eq!(
            ModelArchitecture::from_str("inkling2_loop"),
            ModelArchitecture::Inkling2Loop
        );
        assert_eq!(ModelArchitecture::Inkling2Loop.as_str(), "inkling2_loop");
    }

    struct MemProvider {
        tensors: HashMap<String, RawTensor>,
    }
    impl TensorProvider for MemProvider {
        fn get(&self, name: &str) -> grim_tensor::error::Result<RawTensor> {
            self.tensors
                .get(name)
                .cloned()
                .ok_or_else(|| grim_tensor::error::Error::Backend(format!("missing {name}")))
        }
        fn meta(&self, name: &str) -> grim_tensor::error::Result<TensorMeta> {
            let t = self.get(name)?;
            Ok(TensorMeta {
                dtype: t.dtype,
                provenance: t.provenance,
                shape: t.shape,
                fusion_mask: 0,
            })
        }
        fn tensor_names(&self) -> Vec<String> {
            self.tensors.keys().cloned().collect()
        }
    }

    fn raw_f32(shape: &[usize], seed: u32) -> RawTensor {
        let n: usize = shape.iter().product();
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(7);
        let mut bytes = Vec::with_capacity(n * 4);
        for _ in 0..n {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let v = (((s >> 8) as f32 / 8_388_608.0) - 1.0) * 0.05;
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        RawTensor {
            bytes,
            shape: shape.to_vec(),
            dtype: TDType::F32,
            provenance: QuantProvenance::GrimNative,
        }
    }

    fn raw_u8(shape: &[usize], seed: u32) -> RawTensor {
        let n: usize = shape.iter().product();
        let mut s = seed | 1;
        let mut bytes = Vec::with_capacity(n);
        for _ in 0..n {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            bytes.push((s >> 24) as u8);
        }
        // packed fp4: mask so e2m1 codes stay small (|v| <= 6)
        for b in bytes.iter_mut() {
            *b &= 0x07;
        }
        RawTensor {
            bytes,
            shape: shape.to_vec(),
            dtype: TDType::U8,
            provenance: QuantProvenance::GrimNative,
        }
    }

    /// NVFP4 scale plane filled with one E4M3 scale byte.
    fn raw_scale_b(shape: &[usize], scale_byte: u8) -> RawTensor {
        let n: usize = shape.iter().product();
        RawTensor {
            bytes: vec![scale_byte; n],
            shape: shape.to_vec(),
            dtype: TDType::U8,
            provenance: QuantProvenance::GrimNative,
        }
    }

    fn small_cfg() -> Inkling2LoopConfig {
        let mut cfg = Inkling2LoopConfig::default();
        cfg.vocab_size = 64;
        cfg.unpadded_vocab_size = 64;
        cfg.hidden_size = 16;
        cfg.num_hidden_layers = 6;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 4;
        cfg.swa_num_attention_heads = 4;
        cfg.swa_num_key_value_heads = 2;
        cfg.swa_head_dim = 4;
        cfg.sliding_window_size = 4;
        cfg.d_rel = 2;
        cfg.rel_extent = 8;
        cfg.log_scaling_n_floor = 8;
        cfg.sconv_kernel_size = 2;
        cfg.moe_intermediate_size = 16;
        cfg.n_routed_experts = 2;
        cfg.num_experts_per_tok = 2;
        cfg.route_scale = 1.0;
        cfg.n_layers_per_attn_res_block = 2;
        cfg.loop_layer_index_start = 2;
        cfg.loop_layer_index_end = 4;
        cfg.loop_num_passes = 2;
        cfg.loop_gate_rank = 4;
        cfg.layer_is_full = vec![false, true, false, true, false, true];
        cfg
    }

    fn build_provider(cfg: &Inkling2LoopConfig) -> MemProvider {
        build_provider_scaled(cfg, 0x00)
    }

    /// Provider variant with a chosen E4M3 scale byte on the expert weight
    /// planes. 0x00 (legacy) zeroes the MoE; 0x38 = 1.0 makes the experts
    /// contribute, which the C1 coverage and C4 combine gates require to be
    /// non-vacuous.
    fn build_provider_scaled(cfg: &Inkling2LoopConfig, scale_byte: u8) -> MemProvider {
        let h = cfg.hidden_size;
        let mut t: HashMap<String, RawTensor> = HashMap::new();
        let mut ins = |name: String, r: RawTensor| {
            t.insert(name, r);
        };
        ins("model.llm.embed.weight".into(), raw_f32(&[cfg.vocab_size, h], 1));
        ins("model.llm.embed_norm.weight".into(), raw_f32(&[h], 2));
        ins("model.llm.norm.weight".into(), raw_f32(&[h], 3));
        ins("model.llm.unembed.weight".into(), raw_f32(&[cfg.unpadded_vocab_size, h], 4));
        ins("model.llm.attn_res.output_query".into(), raw_f32(&[h], 5));
        ins("model.llm.middle_cycle_cross_pass_queries".into(), raw_f32(&[4, h], 6));
        ins("model.llm.middle_cycle_cross_pass_kv_queries".into(), raw_f32(&[4, h], 7));
        let nq = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let k = cfg.sconv_kernel_size;
        let e = cfg.n_routed_experts;
        let inter = cfg.moe_intermediate_size;
        for i in 0..cfg.num_hidden_layers {
            let full = cfg.layer_is_full[i];
            let (lq, lkv, lhd) = if full {
                (nq, nkv, hd)
            } else {
                (cfg.swa_num_attention_heads, cfg.swa_num_key_value_heads, cfg.swa_head_dim)
            };
            let conv_dim = lkv * lhd;
            let off = i as u32 * 100;
            let p = move |s: u32, shape: &[usize]| raw_f32(shape, s + off);
            let base = format!("model.llm.layers.{i}");
            ins(format!("{base}.attn.wq_du.weight"), p(10, &[lq * lhd, h]));
            ins(format!("{base}.attn.wk_dv.weight"), p(11, &[conv_dim, h]));
            ins(format!("{base}.attn.wv_dv.weight"), p(12, &[conv_dim, h]));
            ins(format!("{base}.attn.gate_attn.weight"), p(13, &[lq * lhd, h]));
            ins(format!("{base}.attn.wo_ud.weight"), p(14, &[h, lq * lhd]));
            ins(format!("{base}.attn.attn_sink_proj.weight"), p(15, &[lq, h]));
            ins(format!("{base}.attn.q_l2_clip.scale"), p(16, &[lq, lhd]));
            ins(format!("{base}.attn.rel_l2_clip.scale"), p(17, &[lq, cfg.d_rel]));
            let ext = if full { cfg.rel_extent } else { cfg.sliding_window_size };
            ins(format!("{base}.attn.rel_logits_proj.proj"), p(18, &[cfg.d_rel, ext]));
            ins(format!("{base}.attn.wr_du.weight"), p(19, &[lq * cfg.d_rel, h]));
            if full {
                ins(format!("{base}.attn.k_sconv.static_w"), p(20, &[k, conv_dim]));
                ins(format!("{base}.attn.k_sconv.weight_proj"), p(21, &[lkv * k, h]));
                ins(format!("{base}.attn.v_sconv.static_w"), p(22, &[k, conv_dim]));
                ins(format!("{base}.attn.v_sconv.weight_proj"), p(23, &[lkv * k, h]));
                ins(format!("{base}.q_input_norm.weight"), p(24, &[h]));
                ins(format!("{base}.k_input_norm.weight"), p(25, &[h]));
            } else {
                ins(format!("{base}.attn.k_sconv.weight"), p(20, &[conv_dim, 1, k]));
                ins(format!("{base}.attn.v_sconv.weight"), p(22, &[conv_dim, 1, k]));
                ins(format!("{base}.attn_norm.weight"), p(24, &[h]));
            }
            ins(format!("{base}.attn_sconv.weight"), p(26, &[h, 1, k]));
            ins(format!("{base}.mlp_sconv.weight"), p(27, &[h, 1, k]));
            ins(format!("{base}.mlp_norm.weight"), p(28, &[h]));
            ins(format!("{base}.mlp.gate.weight"), p(29, &[e, h]));
            ins(format!("{base}.mlp.experts.w13_weight"), raw_u8(&[e, 2 * inter, h / 2], 30));
            ins(format!("{base}.mlp.experts.w13_weight_scale"), raw_scale_b(&[e, 2 * inter, h / 16], scale_byte));
            ins(format!("{base}.mlp.experts.w2_weight"), raw_u8(&[e, h, inter / 2], 32));
            ins(format!("{base}.mlp.experts.w2_weight_scale"), raw_scale_b(&[e, h, inter / 16], scale_byte));
            ins(
                format!("{base}.mlp.experts.w13_weight_outer_scale_denominator"),
                RawTensor {
                    bytes: 1.0f32.to_le_bytes().to_vec(),
                    shape: vec![1],
                    dtype: TDType::F32,
                    provenance: QuantProvenance::GrimNative,
                },
            );
            // bank i belongs to layer i+1 (mirrors the checkpoint layout)
            let nxt_full = cfg.layer_is_full.get(i + 1).copied().unwrap_or(true);
            let qshape = if nxt_full { vec![3, h] } else { vec![h] };
            ins(
                format!("model.llm.attn_res.attn_queries.{i}"),
                p(34, &qshape),
            );
            ins(format!("model.llm.attn_res.mlp_queries.{i}"), p(35, &[h]));
            if cfg.loop_layer_index_start <= i && i < cfg.loop_layer_index_end {
                for which in ["attn", "k", "v", "mlp"] {
                    ins(
                        format!("{base}.controllers.{which}.down_weight"),
                        p(40, &[cfg.loop_gate_rank, 2 * h]),
                    );
                    ins(
                        format!("{base}.controllers.{which}.forget_weight"),
                        p(41, &[h, cfg.loop_gate_rank]),
                    );
                    ins(
                        format!("{base}.controllers.{which}.gain_weight"),
                        p(42, &[h, cfg.loop_gate_rank]),
                    );
                }
            }
        }
        drop(ins);
        MemProvider { tensors: t }
    }

    #[test]
    fn synthetic_forward_smoke() {
        let cfg = small_cfg();
        let provider = build_provider(&cfg);
        let ws = WeightSource::root(&provider, Device::Cpu);
        let model = Inkling2Loop::load(Device::Cpu, &ws, cfg).expect("load");
        let ids: Vec<f32> = (3u32..9).map(|t| t as f32).collect();
        let input = grim_backend_cpu::cpu_tensor(ids.clone(), Shape::new(vec![6]));
        let pos = grim_backend_cpu::cpu_tensor(
            (0u32..6).map(|p| p as f32).collect::<Vec<_>>(),
            Shape::new(vec![6]),
        );
        let mut sess = model.new_session();
        let logits = model.forward(sess.as_mut(), &input, &pos, &[]).expect("forward");
        let out = logits.to_vec_f32().expect("logits f32");
        // forward returns LAST-position logits unless full-output mode is set
        assert_eq!(out.len(), 64);
        assert!(out.iter().all(|v| v.is_finite()), "non-finite logits");
        // deterministic: same input -> same output
        let mut sess2 = model.new_session();
        let out2 = model
            .forward(sess2.as_mut(), &input, &pos, &[])
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_eq!(out, out2);

        // parity vs the HF-reference port when /tmp/inkling2/ref_logits.bin exists
        // (see /tmp/inkling2/gen_synth_and_diff.py)
        if let Ok(ref_bytes) = std::fs::read("/tmp/inkling2/ref_logits.bin") {
            let refv: Vec<f32> = ref_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let ref_last = &refv[5 * 64..6 * 64];
            assert_eq!(ref_last.len(), out.len(), "ref logits size mismatch");
            let max: f32 = out
                .iter()
                .zip(ref_last)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("parity max_abs_diff = {max}");
            assert!(max < 2e-3, "parity vs reference failed: max_abs_diff={max}");
        }
    }

    #[test]
    fn cached_incremental_matches_full_sequence() {
        let cfg = small_cfg();
        let vocab = cfg.unpadded_vocab_size;
        let provider = build_provider(&cfg);
        let ws = WeightSource::root(&provider, Device::Cpu);
        let model = Inkling2Loop::load(Device::Cpu, &ws, cfg).expect("load");

        let tokens: Vec<u32> = vec![3, 4, 5, 6, 7, 8];
        let full_in = grim_backend_cpu::cpu_tensor(
            tokens.iter().map(|&t| t as f32).collect(),
            Shape::new(vec![tokens.len()]),
        );
        let full_pos = grim_backend_cpu::cpu_tensor(
            (0..tokens.len() as u32).map(|p| p as f32).collect(),
            Shape::new(vec![tokens.len()]),
        );
        let mut full_sess = model.new_session();
        full_sess.set_full_output_logits(true);
        let full_out = model
            .forward(full_sess.as_mut(), &full_in, &full_pos, &[])
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let full_last = &full_out[(tokens.len() - 1) * vocab..];

        // Prefill first 3 tokens, then decode 1 token at a time reusing the session.
        let mut inc_sess = model.new_session();
        let prefill_in = grim_backend_cpu::cpu_tensor(
            tokens[..3].iter().map(|&t| t as f32).collect(),
            Shape::new(vec![3]),
        );
        let prefill_pos = grim_backend_cpu::cpu_tensor(vec![0.0, 1.0, 2.0], Shape::new(vec![3]));
        let mut inc_out = model
            .forward(inc_sess.as_mut(), &prefill_in, &prefill_pos, &[])
            .unwrap()
            .to_vec_f32()
            .unwrap();
        for pos in 3..tokens.len() {
            let step_in = grim_backend_cpu::cpu_tensor(vec![tokens[pos] as f32], Shape::new(vec![1]));
            let step_pos = grim_backend_cpu::cpu_tensor(vec![pos as f32], Shape::new(vec![1]));
            let step_out = model
                .forward(inc_sess.as_mut(), &step_in, &step_pos, &[])
                .unwrap()
                .to_vec_f32()
                .unwrap();
            assert_eq!(step_out.len(), vocab);
            inc_out = step_out;
        }

        assert_eq!(full_out.len(), 6 * vocab);
        assert_eq!(inc_out.len(), vocab);
        let max_diff = full_last
            .iter()
            .zip(&inc_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "cached incremental decode diverged from full sequence: max_diff={max_diff}"
        );
    }

    /// Step-0 isolation: no prefill, no crossings, no replay — a single graph
    /// WARMUP step (fully eager execution through the graph walk) vs a single
    /// eager forward of the same token at position 0. Localizes divergence to
    /// the walk maths instead of the prefill/attach state handoff.
    #[test]
    #[ignore]
    fn gpu_graph_warmup_step0_matches_eager() {
        if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1") {
            eprintln!("[test-skip] set GRIM_GPU_TEST=1 to run");
            return;
        }
        unsafe { std::env::set_var("GRIM_KV_ARENA", "f32") };
        unsafe { std::env::set_var("GRIM_MOE_SECONDARY_GPU", "off") };
        unsafe { std::env::set_var("GRIM_INKLING2_CAPTURE_PLACEMENT", "1") };
        unsafe { std::env::set_var("GRIM_INKLING2_PLACEMENT_ORD", "0") };
        let cfg = small_cfg();
        let provider = build_provider(&cfg);
        let gpu_ws = WeightSource::root(&provider, Device::Rocm(0));
        let model = Inkling2Loop::load(Device::Rocm(0), &gpu_ws, cfg).expect("load");
        let tok = 5u32;
        let ids_t = |ids: &[u32]| grim_backend_cpu::cpu_tensor(ids.iter().map(|&i| i as f32).collect(), Shape::new(vec![ids.len()]));
        let pos_t = |n: usize| grim_backend_cpu::cpu_tensor((0..n).map(|p| p as f32).collect(), Shape::new(vec![n]));
        let rel = |a: &[f32], b: &[f32]| -> f64 {
            let na: f64 = a.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
            let d: f64 = a.iter().zip(b).map(|(x, y)| ((*x as f64) - (*y as f64)).powi(2)).sum::<f64>().sqrt();
            d / (na.max(nb) + 1e-9)
        };
        use grim_core::model::CausalLm;
        use crate::decode_graph::DecodeGraphModel;
        // Reference: plain eager single-token forward at position 0.
        let mut b = model.new_session();
        let ref_logits = CausalLm::forward(&model, b.as_mut(), &ids_t(&[tok]), &pos_t(1), &[])
            .unwrap()
            .to_vec_f32()
            .unwrap();
        drop(b);
        // Graph walk: attach on an EMPTY session, one executed warmup at pos 0.
        let mut a = model.new_session();
        model.inkling2_attach_graph(a.as_mut(), 64).expect("attach");
        let mut g = model.get_or_create_decode_graph(64, 1).expect("graph");
        g.buffers.current_pos = 0;
        model.inkling2_forward_capture_step(&mut g, tok, true).expect("warmup");
        let got = g.read_logits_f32().expect("graph logits");
        let d = rel(&got, &ref_logits);
        let am = |v: &[f32]| -> u32 {
            let mut best = 0usize;
            for (i, &x) in v.iter().enumerate() { if x > v[best] { best = i; } }
            best as u32
        };
        eprintln!("[graph-step0] rel={d:.3e} argmax graph={} eager={}", am(&got), am(&ref_logits));
        assert!(d < 5e-2, "graph walk diverges from eager at step 0: {d:.3e}");
    }

    /// Synthetic single-GPU decode-graph capture parity: eager prefill ->
    /// capture -> N replays vs an independent eager session. Verifies the
    /// capture machinery (devlen attention, carve scratch, message gates,
    /// warmup restore, replay scalars) without the 26B model's multi-GPU
    /// expert placement (which requires segmented capture, deferred).
    #[test]
    #[ignore]
    fn gpu_decode_graph_matches_eager() {
        if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1") {
            eprintln!("[test-skip] set GRIM_GPU_TEST=1 to run");
            return;
        }
        unsafe { std::env::set_var("GRIM_KV_ARENA", "f32") };
        // Capture requires all experts on GPU0 (single-segment graph); disable
        // the auto GPU1 enrollment before model load.
        unsafe { std::env::set_var("GRIM_MOE_SECONDARY_GPU", "off") };
        unsafe { std::env::set_var("GRIM_INKLING2_CAPTURE_PLACEMENT", "1") };
        let cfg = small_cfg();
        let provider = build_provider(&cfg);
        let gpu_ws = WeightSource::root(&provider, Device::Rocm(0));
        let model = Inkling2Loop::load(Device::Rocm(0), &gpu_ws, cfg).expect("load");

        let prompt: Vec<u32> = vec![3, 4, 5, 6, 7, 8];
        let n_replay = 5usize;
        let kv_cap = 512usize;
        let ids_t = |ids: &[u32]| grim_backend_cpu::cpu_tensor(ids.iter().map(|&i| i as f32).collect(), Shape::new(vec![ids.len()]));
        let pos_t = |n: usize| grim_backend_cpu::cpu_tensor((0..n).map(|p| p as f32).collect(), Shape::new(vec![n]));
        let argmax = |v: &[f32]| -> u32 {
            let mut best = 0usize;
            for (i, &x) in v.iter().enumerate() { if x > v[best] { best = i; } }
            best as u32
        };
        let rel = |a: &[f32], b: &[f32]| -> f64 {
            let na: f64 = a.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
            let d: f64 = a.iter().zip(b).map(|(x, y)| ((*x as f64) - (*y as f64)).powi(2)).sum::<f64>().sqrt();
            d / (na.max(nb) + 1e-9)
        };

        use grim_core::model::CausalLm;
        use crate::decode_graph::DecodeGraphModel;

        // Independent eager reference (session B), completed and dropped first.
        let mut b = model.new_session();
        let l0 = CausalLm::forward(&model, b.as_mut(), &ids_t(&prompt), &pos_t(prompt.len()), &[]).unwrap().to_vec_f32().unwrap();
        let mut ref_logits = vec![l0.clone()];
        let mut ref_argmax = vec![argmax(&l0)];
        let mut next = ref_argmax[0];
        for step in 0..n_replay {
            let l = CausalLm::forward(&model, b.as_mut(), &ids_t(&[next]), &pos_t(vec![prompt.len() as u32 + step as u32].len()), &[]).unwrap().to_vec_f32().unwrap();
            next = argmax(&l);
            ref_logits.push(l);
            ref_argmax.push(next);
        }
        drop(b);

        // Session A: eager prefill + attach + capture + replay.
        let mut a = model.new_session();
        let a0 = CausalLm::forward(&model, a.as_mut(), &ids_t(&prompt), &pos_t(prompt.len()), &[]).unwrap().to_vec_f32().unwrap();
        let d0 = rel(&a0, &ref_logits[0]);
        eprintln!("[graph-gate] prefill A-vs-B rel={d0:.3e}");
        assert!(d0 < 5e-2, "prefill sessions diverge: {d0}");
        model.inkling2_attach_graph(a.as_mut(), kv_cap).expect("attach");
        let mut g = model.get_or_create_decode_graph(kv_cap, 1).expect("graph");
        eprintln!("[graph-gate] segments={}", g.segments.len());
        // GRIM_INKLING2_PLACEMENT_ORD=0 collapses placement to one segment
        // (device-boundary isolation runs); the default box yields 3.
        let want_segments = if std::env::var("GRIM_INKLING2_PLACEMENT_ORD").as_deref() == Ok("0") {
            1
        } else {
            3
        };
        assert_eq!(g.segments.len(), want_segments, "unexpected device segment count");
        let warm_tok = ref_argmax[0];
        // Warmup 1 deliberately runs with a STALE `current_pos` (0) — exactly
        // what a driver that seeds positions only before capture does. The
        // model must derive the live position from the adopted KV arenas, or
        // the warmup writes K/V over row 0 and poisons the prefill context.
        g.buffers.current_pos = 0;
        model.inkling2_forward_capture_step(&mut g, warm_tok, true).expect("warmup 1");
        let w1 = g.read_logits_f32().expect("warmup logits");
        let w1_rel = rel(&w1, &ref_logits[1]);
        eprintln!(
            "[graph-gate] warmup-vs-eager rel={w1_rel:.3e} argmax {} vs {}",
            argmax(&w1),
            ref_argmax[1]
        );
        assert!(
            w1_rel < 5e-2,
            "warmup diverged with a stale driver position: {w1_rel:.3e}"
        );
        g.buffers.current_pos = prompt.len() as u32;
        model.inkling2_forward_capture_step(&mut g, warm_tok, true).expect("warmup 2");
        g.begin_capture().expect("begin");
        model.inkling2_forward_capture_step(&mut g, warm_tok, false).expect("capture");
        g.end_capture().expect("end");
        assert!(g.is_captured, "capture failed");
        g.buffers.current_pos = prompt.len() as u32;
        let mut graph_toks = Vec::new();
        for step in 0..n_replay {
            let tok = if step == 0 { ref_argmax[0] } else { graph_toks[step - 1] };
            model.inkling2_write_replay_scalars(&mut g).expect("scalars");
            model.forward_replay(&mut g, tok).expect("replay");
            g.buffers.current_pos += 1;
            let flat = g.read_logits_f32().expect("graph logits");
            graph_toks.push(argmax(&flat));
            let d = rel(&flat, &ref_logits[step + 1]);
            eprintln!("[graph-gate] step {step} rel={d:.3e} graph={} eager={}", graph_toks[step], ref_argmax[step + 1]);
            assert!(d < 5e-2, "graph vs eager rel diff {d:.3e} at step {step}");
        }
        for (i, (&gt, &rt)) in graph_toks.iter().zip(ref_argmax[1..].iter()).enumerate() {
            assert_eq!(gt, rt, "argmax mismatch at step {i}: graph {gt} vs eager {rt}");
        }
        eprintln!("[graph-gate] PASS: {n_replay} replayed tokens match eager");
    }

    /// End-to-end GPU-vs-CPU parity gate for the 100% GPU-resident ROCm path.
    /// Covers inkling2_rmsnorm, inkling2_sconv_static/dynamic, inkling2_block_attn,
    /// message-gate apply_gpu, GPU MoE gather/scatter, inkling2 attention and the
    /// logit softcap against the host f32 oracle on the same synthetic weights.
    /// KV arena capacity arithmetic vs device VRAM: reports the maximum
    /// context each KV dtype can hold for the capture placement, so "1M ctx"
    /// is a measured number, not a claim. Pure arithmetic + free-VRAM probe.
    #[test]
    fn ctx_capacity_arithmetic_report() {
        let nkv = 8usize;
        let hd = 128usize;
        let full_slots = 8usize; // L5 x1, L11 x3, L17 x3, L23 x1
        let kv_stride = nkv * hd;
        let f32_row = 2 * kv_stride * 4; // K + V planes, f32
        let k8v4_row = nkv * (hd / 32) * (36 + 20);
        let free_gpu1 = if std::env::var("GRIM_GPU_TEST").is_ok() {
            grim_backend_rocm::vram_info_detailed(1).0
        } else {
            u64::MAX
        };
        eprintln!(
            "[ctx-capacity] row bytes: f32={f32_row} k8v4={k8v4_row}; full-attn slots={full_slots}; gpu1 free={} MiB",
            free_gpu1 / (1024 * 1024)
        );
        for ctx in [4096usize, 32768, 262144, 1048576] {
            let f32_bytes = (full_slots * f32_row * ctx) as u64;
            let k8v4_bytes = (full_slots * k8v4_row * ctx) as u64;
            let fits = |b: u64| free_gpu1 == u64::MAX || b <= free_gpu1;
            eprintln!(
                "[ctx-capacity] ctx={ctx:>8} f32={:>8.2} GiB ({}) k8v4={:>8.2} GiB ({})",
                f32_bytes as f64 / (1u64 << 30) as f64,
                if fits(f32_bytes) { "fits" } else { "NO" },
                k8v4_bytes as f64 / (1u64 << 30) as f64,
                if fits(k8v4_bytes) { "fits" } else { "NO" },
            );
            // Linear scaling sanity: 2x ctx must be 2x bytes.
            assert_eq!(
                (full_slots * f32_row * ctx * 2) as u64,
                2 * f32_bytes,
                "f32 scaling not linear"
            );
        }
        // Arithmetic requirement: f32 at 1M needs >= 64 GiB for full slots
        // alone — documented as infeasible on 2x16 GB.
        assert!((full_slots * f32_row * 1_048_576) as f64 > 60.0 * (1u64 << 30) as f64);
        // k8v4 at 1M needs >= 14 GiB for full slots alone.
        assert!((full_slots * k8v4_row * 1_048_576) as f64 > 13.0 * (1u64 << 30) as f64);
        // Thin-window slots are ctx-independent: cap stays (window+seq).max(2048).
        assert!(2048 * f32_row <= 32 * 1024 * 1024, "sliding arena must stay small");
    }

    #[test]
    fn gpu_forward_matches_cpu_oracle() {
        if std::env::var("GRIM_GPU_TEST").is_err() {
            eprintln!("[test-skip] set GRIM_GPU_TEST=1 to run");
            return;
        }
        // synthetic head_dim=4 cannot feed the Q8/V4 row-quantize kernels
        // (nblk = hd/32 = 0); pin an f32 arena for this gate
        // safety: test-only, single-threaded before GPU threads spawn
        unsafe { std::env::set_var("GRIM_KV_ARENA", "f32") };
        // Capture requires all experts on GPU0 (single-segment graph); disable
        // the auto GPU1 enrollment before model load.
        unsafe { std::env::set_var("GRIM_MOE_SECONDARY_GPU", "off") };
        unsafe { std::env::set_var("GRIM_INKLING2_CAPTURE_PLACEMENT", "1") };
        let cfg = small_cfg();
        let provider = build_provider(&cfg);
        let ws = WeightSource::root(&provider, Device::Cpu);
        let cpu_model = Inkling2Loop::load(Device::Cpu, &ws, cfg.clone()).expect("cpu load");

        let ids: Vec<f32> = (3u32..9).map(|t| t as f32).collect();
        let input = grim_backend_cpu::cpu_tensor(ids.clone(), Shape::new(vec![6]));
        let pos = grim_backend_cpu::cpu_tensor(
            (0u32..6).map(|p| p as f32).collect::<Vec<_>>(),
            Shape::new(vec![6]),
        );

        let mut sess = cpu_model.new_session();
        let cpu_out = cpu_model
            .forward(sess.as_mut(), &input, &pos, &[])
            .unwrap()
            .to_vec_f32()
            .unwrap();

        // Non-vacuous placement assertions: 8 slots -> [0,0,1,1,1,1,0,0],
        // two ordered crossings per forward, both GPU0 and GPU1 touched.
        let devices = capture_layer_devices(&cfg, 0);
        assert_eq!(devices, vec![0, 0, 1, 1, 1, 1, 0, 0], "placement map");
        assert_eq!(std::env::var("GRIM_INKLING2_CAPTURE_PLACEMENT").as_deref(), Ok("1"));

        // Baseline arm: same synthetic weights, no placement (single GPU).
        unsafe { std::env::set_var("GRIM_INKLING2_CAPTURE_PLACEMENT", "0") };
        unsafe { std::env::set_var("GRIM_INKLING2_STAGE_DUMP", "/tmp/ink2-stage-base") };
        unsafe { std::env::set_var("GRIM_INKLING2_SUB_DUMP", "/tmp/ink2-sub-base") };
        let gpu_ws_base = WeightSource::root(&provider, Device::Rocm(0));
        let gpu_base = Inkling2Loop::load(Device::Rocm(0), &gpu_ws_base, cfg.clone())
            .expect("gpu baseline load");
        let base_out = {
            let mut bs = gpu_base.new_session();
            gpu_base
                .forward(bs.as_mut(), &input, &pos, &[])
                .unwrap()
                .to_vec_f32()
                .unwrap()
        };
        let base_diff = base_out
            .iter()
            .zip(&cpu_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[placement-gate] baseline maxdiff={base_diff:.3e}");

        unsafe { std::env::set_var("GRIM_INKLING2_CAPTURE_PLACEMENT", "1") };
        unsafe { std::env::set_var("GRIM_INKLING2_PLACEMENT_ORD", "0") };
        let gpu_ws_single = WeightSource::root(&provider, Device::Rocm(0));
        let gpu_single = Inkling2Loop::load(Device::Rocm(0), &gpu_ws_single, cfg.clone())
            .expect("gpu single-segment placement load");
        let single_out = {
            let mut ss = gpu_single.new_session();
            gpu_single
                .forward(ss.as_mut(), &input, &pos, &[])
                .unwrap()
                .to_vec_f32()
                .unwrap()
        };
        let single_diff = single_out
            .iter()
            .zip(&cpu_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[placement-gate] single-segment maxdiff={single_diff:.3e}");
        unsafe { std::env::set_var("GRIM_INKLING2_PLACEMENT_ORD", "1") };
        unsafe { std::env::set_var("GRIM_INKLING2_STAGE_DUMP", "/tmp/ink2-stage-place") };
        unsafe { std::env::set_var("GRIM_INKLING2_SUB_DUMP", "/tmp/ink2-sub-place") };
        let gpu_ws = WeightSource::root(&provider, Device::Rocm(0));
        let gpu_model = Inkling2Loop::load(Device::Rocm(0), &gpu_ws, cfg.clone()).expect("gpu load");
        assert!(gpu_model.capture_placement, "model must load under placement");
        INKLING2_P2P_CROSSINGS.store(0, std::sync::atomic::Ordering::SeqCst);
        let mut gsess = gpu_model.new_session();
        let gpu_out = gpu_model
            .forward(gsess.as_mut(), &input, &pos, &[])
            .unwrap()
            .to_vec_f32()
            .unwrap();

        assert_eq!(cpu_out.len(), gpu_out.len());
        let max: f32 = cpu_out
            .iter()
            .zip(&gpu_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("gpu-vs-cpu prefill max_abs_diff = {max}");
        eprintln!("[placement-gate] placement maxdiff={max:.3e}");
        assert!(
            single_diff <= base_diff * 1.2 + 1e-4,
            "single-segment placement regressed: {single_diff:.3e} vs baseline {base_diff:.3e}"
        );
        assert!(
            max <= base_diff * 1.2 + 1e-4,
            "placement regressed vs baseline: placement {max:.3e} baseline {base_diff:.3e}"
        );
        let crossings = INKLING2_P2P_CROSSINGS.load(std::sync::atomic::Ordering::SeqCst);
        assert_eq!(crossings, 2, "eager-under-placement must cross GPU0->GPU1->GPU0 twice");

        // incremental cached decode on both paths (exercises sconv history, KV
        // arenas and block-state slots across steps, as the CLI decode loop does)
        let mut cpu_sess = cpu_model.new_session();
        let pre_in = grim_backend_cpu::cpu_tensor(ids[..3].to_vec(), Shape::new(vec![3]));
        let pre_pos = grim_backend_cpu::cpu_tensor(vec![0.0, 1.0, 2.0], Shape::new(vec![3]));
        cpu_model
            .forward(cpu_sess.as_mut(), &pre_in, &pre_pos, &[])
            .unwrap();
        let mut gpu_sess = gpu_model.new_session();
        gpu_model
            .forward(gpu_sess.as_mut(), &pre_in, &pre_pos, &[])
            .unwrap();
        let mut gmax = 0.0f32;
        for (p, tok) in [(3u32, 6u32), (4, 7), (5, 8)] {
            let s_in = grim_backend_cpu::cpu_tensor(vec![tok as f32], Shape::new(vec![1]));
            let s_pos = grim_backend_cpu::cpu_tensor(vec![p as f32], Shape::new(vec![1]));
            let c = cpu_model
                .forward(cpu_sess.as_mut(), &s_in, &s_pos, &[])
                .unwrap()
                .to_vec_f32()
                .unwrap();
            let g = gpu_model
                .forward(gpu_sess.as_mut(), &s_in, &s_pos, &[])
                .unwrap()
                .to_vec_f32()
                .unwrap();
            let d: f32 = c.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            eprintln!("gpu-vs-cpu decode step pos={p} max_abs_diff = {d}");
            gmax = gmax.max(d);
        }
        assert!(gmax < 8e-3, "GPU cached decode diverged from CPU oracle: {gmax}");
    }

    /// C1: a grouped-format layer with a host-resident expert must not take the
    /// grouped path. The grouped kernels early-return on expert_map slot < 0,
    /// so before the guard a host-tier expert was silently dropped from the
    /// sum. Forces a host tier by starving the GPU slot budgets, asserts the
    /// guard trips at least once, and asserts the forward stays within the
    /// GPU-vs-CPU oracle tolerance.
    #[test]
    fn gpu_host_tier_grouped_coverage_guard_parity() {
        if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1") {
            eprintln!("[test-skip] set GRIM_GPU_TEST=1 to run");
            return;
        }
        unsafe { std::env::set_var("GRIM_KV_ARENA", "f32") };
        // 12 (layer, expert) pairs, only 3 GPU slots: the grouped NVFP4 bank
        // exists but cannot cover every expert, so most weights stay in host
        // RAM and the scalar path must take over.
        unsafe { std::env::set_var("GRIM_MOE_GPU0_EXPERTS", "2") };
        unsafe { std::env::set_var("GRIM_MOE_SECONDARY_GPU", "1") };
        unsafe { std::env::set_var("GRIM_MOE_GPU1_EXPERTS", "1") };
        unsafe { std::env::set_var("GRIM_MOE_RAM_EXPERTS", "9") };
        let cfg = small_cfg();
        // 0x38 = E4M3 1.0: experts actually contribute, so dropping one is
        // visible (the legacy 0x00 scale zeroes the whole MoE).
        let provider = build_provider_scaled(&cfg, 0x38);
        let ws = WeightSource::root(&provider, Device::Rocm(0));
        let model = Inkling2Loop::load(Device::Rocm(0), &ws, cfg.clone()).expect("gpu load");
        assert!(
            model.expert_w13.iter().any(|w| !w.bytes.is_empty()),
            "test is vacuous: no host-resident experts after load"
        );

        let cpu_ws = WeightSource::root(&provider, Device::Cpu);
        let cpu_model = Inkling2Loop::load(Device::Cpu, &cpu_ws, cfg.clone()).expect("cpu load");
        let ids: Vec<f32> = (3u32..9).map(|t| t as f32).collect();
        let input = grim_backend_cpu::cpu_tensor(ids.clone(), Shape::new(vec![6]));
        let pos = grim_backend_cpu::cpu_tensor(
            (0u32..6).map(|p| p as f32).collect::<Vec<_>>(),
            Shape::new(vec![6]),
        );
        let mut cs = cpu_model.new_session();
        let cpu_out = cpu_model
            .forward(cs.as_mut(), &input, &pos, &[])
            .unwrap()
            .to_vec_f32()
            .unwrap();

        let before = INKLING2_GROUPED_COVERAGE_FALLBACKS.load(std::sync::atomic::Ordering::Relaxed);
        let mut gs = model.new_session();
        let gpu_out = model
            .forward(gs.as_mut(), &input, &pos, &[])
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let after = INKLING2_GROUPED_COVERAGE_FALLBACKS.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            after > before,
            "guard did not trip: a grouped bank with a host tier was taken"
        );
        let max: f32 = cpu_out
            .iter()
            .zip(&gpu_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[c1-gate] host-tier grouped guard maxdiff={max:.3e} fallbacks={}",
            after - before
        );
        // Guarded: ~4e-9 (the fallback runs the same host math as the oracle).
        // Guard removed: 2.4e-3 (the grouped kernel drops the host expert).
        assert!(max < 1e-5, "host-tier fallback diverged from CPU oracle: {max}");
    }

    /// C2: a loop layer executing on GPU1 with its whole expert bank there
    /// must not cross to itself. A/B with the C0 counters:
    /// `GRIM_INKLING2_PEER_SKIP=0` (legacy) records 4 copies + 2 syncs per
    /// layer-pass, exact skip records none, and the outputs stay bitwise equal.
    #[test]
    fn gpu_exact_skip_removes_self_peer_block() {
        if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1") {
            eprintln!("[test-skip] set GRIM_GPU_TEST=1 to run");
            return;
        }
        unsafe { std::env::set_var("GRIM_KV_ARENA", "f32") };
        unsafe { std::env::set_var("GRIM_INKLING2_CAPTURE_PLACEMENT", "1") };
        unsafe { std::env::set_var("GRIM_INKLING2_PLACEMENT_ORD", "1") };
        let cfg = small_cfg();
        let provider = build_provider(&cfg);
        let ws = WeightSource::root(&provider, Device::Rocm(0));
        let model = Inkling2Loop::load(Device::Rocm(0), &ws, cfg.clone()).expect("gpu load");
        let ids: Vec<f32> = (3u32..9).map(|t| t as f32).collect();
        // Measure a ONE-TOKEN decode step (seq=1) after an identical prefill:
        // the peer block is per layer-pass, so the expected counts are exactly
        // 4 copies + 2 syncs for each loop layer-pass.
        let pre_input = grim_backend_cpu::cpu_tensor(ids.clone(), Shape::new(vec![6]));
        let pre_pos = grim_backend_cpu::cpu_tensor(
            (0u32..6).map(|p| p as f32).collect::<Vec<_>>(),
            Shape::new(vec![6]),
        );
        let one_input = grim_backend_cpu::cpu_tensor(vec![8.0], Shape::new(vec![1]));
        let one_pos = grim_backend_cpu::cpu_tensor(vec![6.0], Shape::new(vec![1]));
        let run = |skip: bool| -> (Vec<f32>, P2pCounters) {
            unsafe {
                std::env::set_var("GRIM_INKLING2_PEER_SKIP", if skip { "1" } else { "0" });
            }
            let mut sess = model.new_session();
            let _ = model
                .forward(sess.as_mut(), &pre_input, &pre_pos, &[])
                .unwrap();
            let before = p2p_counters();
            let out = model
                .forward(sess.as_mut(), &one_input, &one_pos, &[])
                .unwrap()
                .to_vec_f32()
                .unwrap();
            let after = p2p_counters();
            (
                out,
                P2pCounters {
                    calls: after.calls - before.calls,
                    bytes: after.bytes - before.bytes,
                    syncs: after.syncs - before.syncs,
                },
            )
        };
        let (out_skip, c_skip) = run(true);
        let (out_legacy, c_legacy) = run(false);
        eprintln!(
            "[c2-gate] skip: calls={} bytes={} syncs={} | legacy: calls={} bytes={} syncs={}",
            c_skip.calls, c_skip.bytes, c_skip.syncs, c_legacy.calls, c_legacy.bytes, c_legacy.syncs
        );
        assert_eq!(out_skip, out_legacy, "exact skip changed the math");
        let passes = (cfg.loop_layer_index_end - cfg.loop_layer_index_start) * cfg.loop_num_passes;
        assert_eq!(
            c_legacy.calls - c_skip.calls,
            (4 * passes) as u64,
            "expected 4 self-copies per layer-pass in the legacy arm"
        );
        assert_eq!(
            c_legacy.syncs - c_skip.syncs,
            (2 * passes) as u64,
            "expected 2 syncs per layer-pass in the legacy arm"
        );

        // Capture arm (recorded recipe: placement 1, 256 MB scratch, ctx 128):
        // under the capture bracket the loop layer on GPU1 used to RECORD the
        // self peer block into the graph. With exact skip the capture call
        // records zero P2P copies/syncs, and the replayed token still matches
        // an eager decode of the same session state.
        unsafe {
            std::env::set_var("GRIM_INKLING2_PEER_SKIP", "1");
            std::env::set_var("GRIM_INKLING2_SCRATCH_MB", "256");
            std::env::set_var("GRIM_KV_ARENA", "f32");
            std::env::set_var("GRIM_INKLING2_CAPTURE_PLACEMENT", "1");
            std::env::set_var("GRIM_INKLING2_PLACEMENT_ORD", "1");
        }
        let mut cfg_cap = small_cfg();
        // Graph ctx 128 must stay below the frozen-tau floor.
        cfg_cap.log_scaling_n_floor = 512;
        let provider_cap = build_provider(&cfg_cap);
        let ws_cap = WeightSource::root(&provider_cap, Device::Rocm(0));
        let model_cap = Inkling2Loop::load(Device::Rocm(0), &ws_cap, cfg_cap.clone()).expect("capture load");
        let ids_t = |ids: &[u32]| {
            grim_backend_cpu::cpu_tensor(ids.iter().map(|&i| i as f32).collect(), Shape::new(vec![ids.len()]))
        };
        let pos_t = |n: usize| {
            grim_backend_cpu::cpu_tensor((0..n).map(|p| p as f32).collect(), Shape::new(vec![n]))
        };
        let argmax = |v: &[f32]| -> u32 {
            let mut best = 0usize;
            for (i, &x) in v.iter().enumerate() {
                if x > v[best] {
                    best = i;
                }
            }
            best as u32
        };
        let rel = |a: &[f32], b: &[f32]| -> f64 {
            let na: f64 = a.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
            let d: f64 = a.iter().zip(b).map(|(x, y)| ((*x as f64) - (*y as f64)).powi(2)).sum::<f64>().sqrt();
            d / (na.max(nb) + 1e-9)
        };
        use crate::decode_graph::DecodeGraphModel;
        let prompt: Vec<u32> = (3..9).collect();
        let kv_cap = 128usize;
        // Reference: independent eager session.
        let mut b = model_cap.new_session();
        let lb = model_cap
            .forward(b.as_mut(), &ids_t(&prompt), &pos_t(prompt.len()), &[])
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let warm_tok = argmax(&lb);
        let one_pos = grim_backend_cpu::cpu_tensor(
            vec![prompt.len() as f32],
            Shape::new(vec![1]),
        );
        let lb1 = model_cap
            .forward(b.as_mut(), &ids_t(&[warm_tok]), &one_pos, &[])
            .unwrap()
            .to_vec_f32()
            .unwrap();
        drop(b);
        // Capture session.
        let mut a = model_cap.new_session();
        let _ = model_cap
            .forward(a.as_mut(), &ids_t(&prompt), &pos_t(prompt.len()), &[])
            .unwrap();
        model_cap.inkling2_attach_graph(a.as_mut(), kv_cap).expect("attach");
        let mut g = model_cap.get_or_create_decode_graph(kv_cap, 1).expect("graph");
        assert_eq!(g.segments.len(), 3, "capture placement must span 3 segments");
        g.buffers.current_pos = prompt.len() as u32;
        model_cap.inkling2_forward_capture_step(&mut g, warm_tok, true).expect("warmup");
        g.begin_capture().expect("begin");
        let cap_before = p2p_counters();
        model_cap.inkling2_forward_capture_step(&mut g, warm_tok, false).expect("capture");
        let cap_after = p2p_counters();
        g.end_capture().expect("end");
        assert!(g.is_captured, "capture failed");
        eprintln!(
            "[c2-gate] capture: calls={} bytes={} syncs={}",
            cap_after.calls - cap_before.calls,
            cap_after.bytes - cap_before.bytes,
            cap_after.syncs - cap_before.syncs
        );
        assert_eq!(cap_after.calls - cap_before.calls, 0, "self peer block was recorded into the graph");
        assert_eq!(cap_after.syncs - cap_before.syncs, 0, "sync inside capture bracket");
        g.buffers.current_pos = prompt.len() as u32;
        model_cap.inkling2_write_replay_scalars(&mut g).expect("scalars");
        model_cap.forward_replay(&mut g, warm_tok).expect("replay");
        g.buffers.current_pos += 1;
        let flat = g.read_logits_f32().expect("graph logits");
        let d = rel(&flat, &lb1);
        eprintln!("[c2-gate] replay-vs-eager rel={d:.3e}");
        assert!(d < 5e-2, "captured replay diverged from eager: {d:.3e}");
    }

    /// C3: the routing record is accumulated on the device (one atomic per
    /// routed slot, no per-layer D2H) and read back once at the end. Also
    /// proves the record is legal under capture: the capture step records
    /// without counting, the replay executes and counts.
    #[test]
    fn gpu_route_hist_records_on_device() {
        if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1") {
            eprintln!("[test-skip] set GRIM_GPU_TEST=1 to run");
            return;
        }
        unsafe { std::env::set_var("GRIM_KV_ARENA", "f32") };
        unsafe { std::env::set_var("GRIM_INKLING2_ROUTE_HIST", "1") };
        unsafe { std::env::set_var("GRIM_INKLING2_CAPTURE_PLACEMENT", "1") };
        unsafe { std::env::set_var("GRIM_INKLING2_PLACEMENT_ORD", "1") };
        unsafe { std::env::set_var("GRIM_INKLING2_SCRATCH_MB", "256") };
        let cfg = small_cfg();
        let provider = build_provider(&cfg);
        let ws = WeightSource::root(&provider, Device::Rocm(0));
        let model = Inkling2Loop::load(Device::Rocm(0), &ws, cfg.clone()).expect("gpu load");
        assert!(!model.route_hist_dev.is_empty(), "histogram buffer missing");
        let ids: Vec<f32> = (3u32..9).map(|t| t as f32).collect();
        let input = grim_backend_cpu::cpu_tensor(ids.clone(), Shape::new(vec![6]));
        let pos = grim_backend_cpu::cpu_tensor(
            (0u32..6).map(|p| p as f32).collect::<Vec<_>>(),
            Shape::new(vec![6]),
        );
        let d2h = || grim_backend_rocm::memory::storage::blocking_d2h_count();
        let forward = |m: &Inkling2Loop| {
            let mut sess = m.new_session();
            m.forward(sess.as_mut(), &input, &pos, &[]).unwrap();
        };
        // Warm the JIT, then measure one forward: the record must add no D2H.
        forward(&model);
        let d0 = d2h();
        forward(&model);
        let d_hist_fwd = d2h() - d0;
        let h1 = model
            .read_route_hist()
            .expect("read_route_hist must not fail")
            .expect("hist enabled");
        let slots = model.total_slots();
        let one_tok = 6 * cfg.num_experts_per_tok;
        let total: u64 = h1.iter().flatten().sum();
        // Two warm+measured forwards on every slot of the walk.
        assert_eq!(total, (2 * slots * one_tok) as u64, "routed-slot count mismatch");
        assert_eq!(h1[0].iter().sum::<u64>(), (2 * one_tok) as u64, "layer 0 applied once per forward");
        assert_eq!(
            h1[cfg.loop_layer_index_start].iter().sum::<u64>(),
            (2 * cfg.loop_num_passes * one_tok) as u64,
            "loop layer must be recorded once per pass"
        );
        // Single readback: one D2H per device buffer.
        let d1 = d2h();
        let _ = model.read_route_hist().expect("readback must not fail");
        assert_eq!(d2h() - d1, model.route_hist_dev.len() as u64, "readback is not one D2H per device");
        // Same forward without the record issues the same D2H count.
        unsafe { std::env::set_var("GRIM_INKLING2_ROUTE_HIST", "0") };
        let ws2 = WeightSource::root(&provider, Device::Rocm(0));
        let model2 = Inkling2Loop::load(Device::Rocm(0), &ws2, cfg.clone()).expect("gpu load 2");
        assert!(
            model2.read_route_hist().expect("readback must not fail").is_none(),
            "record enabled without the env"
        );
        forward(&model2);
        let d2 = d2h();
        forward(&model2);
        assert_eq!(d2h() - d2, d_hist_fwd, "routing record changed host transfers");
        unsafe { std::env::set_var("GRIM_INKLING2_ROUTE_HIST", "1") };

        // Capture arm: recorded, not executed, then executed on replay.
        use crate::decode_graph::DecodeGraphModel;
        let mut cfg_cap = cfg.clone();
        cfg_cap.log_scaling_n_floor = 512;
        let provider_cap = build_provider(&cfg_cap);
        let ws_cap = WeightSource::root(&provider_cap, Device::Rocm(0));
        let model_cap =
            Inkling2Loop::load(Device::Rocm(0), &ws_cap, cfg_cap.clone()).expect("capture load");
        let kv_cap = 128usize;
        let mut a = model_cap.new_session();
        model_cap
            .forward(a.as_mut(), &input, &pos, &[])
            .unwrap();
        model_cap.inkling2_attach_graph(a.as_mut(), kv_cap).expect("attach");
        let mut g = model_cap.get_or_create_decode_graph(kv_cap, 1).expect("graph");
        let tok = 5u32;
        g.buffers.current_pos = 6;
        model_cap.inkling2_forward_capture_step(&mut g, tok, true).expect("warmup");
        let sum = |m: &Inkling2Loop| -> u64 {
            m.read_route_hist().expect("readback must not fail").unwrap().iter().flatten().sum()
        };
        let hb = sum(&model_cap);
        g.begin_capture().expect("begin");
        model_cap.inkling2_forward_capture_step(&mut g, tok, false).expect("capture");
        g.end_capture().expect("end");
        assert!(g.is_captured, "capture failed");
        let hc = sum(&model_cap);
        assert_eq!(hc, hb, "capture step executed the histogram instead of recording it");
        model_cap.inkling2_write_replay_scalars(&mut g).expect("scalars");
        model_cap.forward_replay(&mut g, tok).expect("replay");
        let hd = sum(&model_cap);
        assert_eq!(hd - hc, (slots * cfg.num_experts_per_tok) as u64, "replay did not execute the recorded histogram");
    }

    /// R2: the peer leg must cross the INPUT activation width (`x_elems`,
    /// `x_tok` is `[1, hidden]`) and not the wider C4 rows OUTPUT width, and a
    /// peer contribution must survive a later local write. Banks are ordered
    /// peer-first (GPU 1) then local (GPU 0 = executing), which is the order a
    /// GPU-1 executor sees; the old code added the peer rows and then let the
    /// first local `reduce_w` overwrite them.
    #[test]
    fn gpu_peer_first_contribution_survives_local_write() {
        if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1") {
            eprintln!("[test-skip] set GRIM_GPU_TEST=1 to run");
            return;
        }
        use grim_tensor::CoreTensorOps;
        use grim_tensor::MemoryOps;
        assert!(
            grim_backend_rocm::enumerate_devices().unwrap_or(0) >= 2,
            "needs two GPUs"
        );
        let rocm0 = grim_backend_rocm::RocmDevice::shared(0);
        let x_elems = 3usize;
        // C4 output: k_top * hidden rows, wider than the token activation.
        let out_elems = 6usize;
        let k_top = 2usize;
        let x_vals = vec![1.0f32, 2.0, 3.0];
        let x = rocm0
            .from_cpu(&x_vals, &Shape::new(vec![1, x_elems]), grim_tensor::DType::F32)
            .expect("x");
        let ids = rocm0.zeros(&Shape::new(vec![k_top]), grim_tensor::DType::U32).expect("ids");
        let wts = rocm0
            .from_cpu(&[0.5f32, 0.5], &Shape::new(vec![k_top]), grim_tensor::DType::F32)
            .expect("wts");
        let out = rocm0
            .zeros(&Shape::new(vec![1, out_elems]), grim_tensor::DType::F32)
            .expect("out");
        let unit = ();
        let banks: Vec<(usize, bool, &())> = vec![(1, true, &unit), (0, false, &unit)];
        let mut seen_x: Vec<Vec<f32>> = Vec::new();
        run_grouped_banks_routed(
            &rocm0,
            &banks,
            x_elems,
            out_elems,
            k_top,
            x.as_ref(),
            ids.as_ref(),
            wts.as_ref(),
            out.as_ref(),
            |rocm, _b, xd, _ids, _wts, od| {
                seen_x.push(xd.to_cpu_vec_f32()?);
                let ones = rocm.from_cpu(
                    &vec![1.0f32; out_elems],
                    &Shape::new(vec![1, out_elems]),
                    grim_tensor::DType::F32,
                )?;
                rocm.copy_bytes_into(od, 0, ones.as_ref(), 0, out_elems * 4)?;
                Ok(())
            },
        )
        .expect("grouped run");
        assert_eq!(seen_x.len(), 2, "both banks must run");
        for got in &seen_x {
            assert_eq!(
                got, &x_vals,
                "activation crossed to the peer with the wrong width/content"
            );
        }
        let got = out.to_cpu_vec_f32().expect("read out");
        eprintln!("[r2-gate] out={got:?} (want 2.0 per element)");
        assert_eq!(
            got,
            vec![2.0f32; out_elems],
            "peer contribution was overwritten by the first local write"
        );
    }

    /// C4: the default-off peer-rows combine must make the MoE result
    /// independent of the expert partition. Same routing, two partitions of
    /// the SAME experts over the SAME device, bitwise-equal logits.
    ///
    /// Both banks are parked on GPU0 (`GRIM_MOE_SECONDARY_GPU=0`) so the
    /// comparison is not polluted by cross-device kernel ulps. Partition P1
    /// splits every layer 1+1 across the two banks; P2 gives most layers a
    /// single bank (the per-layer quota distributes the slots).
    ///
    /// The parity reference for the new bit pattern is
    /// `/tmp/inkling2/c4_ref_logits.bin` (regenerate with GRIM_C4_REGENERATE=1).
    #[test]
    fn gpu_peer_rows_combine_is_partition_independent() {
        if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1") {
            eprintln!("[test-skip] set GRIM_GPU_TEST=1 to run");
            return;
        }
        unsafe { std::env::set_var("GRIM_KV_ARENA", "f32") };
        let cfg = small_cfg();
        // 0x38 = E4M3 1.0: experts contribute, so a partition error is visible.
        let provider = build_provider_scaled(&cfg, 0x38);
        let load = || {
            let ws = WeightSource::root(&provider, Device::Rocm(0));
            Inkling2Loop::load(Device::Rocm(0), &ws, cfg.clone()).expect("gpu load")
        };
        // Partition P1: every layer split 1+1 across two banks, both on GPU0.
        unsafe { std::env::set_var("GRIM_MOE_GPU0_EXPERTS", "6") };
        unsafe { std::env::set_var("GRIM_MOE_SECONDARY_GPU", "0") };
        unsafe { std::env::set_var("GRIM_MOE_GPU1_EXPERTS", "6") };
        unsafe { std::env::set_var("GRIM_MOE_RAM_EXPERTS", "0") };
        let model_split = load();
        // Partition P2: same experts, same device, mostly one bank per layer.
        unsafe { std::env::set_var("GRIM_MOE_GPU0_EXPERTS", "12") };
        let model_ref = load();
        for (i, b) in model_split.expert_gpu_banks.iter().enumerate() {
            assert_eq!(
                (b.nvfp4_gpu0.as_ref().map(|x| x.covered).unwrap_or(0),
                 b.nvfp4_gpu1.as_ref().map(|(_, x)| x.covered).unwrap_or(0)),
                (1, 1),
                "P1 layer {i} is not split 1+1"
            );
            assert_eq!(b.nvfp4_gpu0.as_ref().unwrap().ordinal, 0);
            assert_eq!(b.nvfp4_gpu1.as_ref().unwrap().0, 0);
        }
        assert_ne!(
            model_ref.expert_gpu_banks[0].nvfp4_gpu1.is_some(),
            model_split.expert_gpu_banks[0].nvfp4_gpu1.is_some(),
            "test is vacuous: the two partitions are the same"
        );
        let ids: Vec<f32> = (3u32..9).map(|t| t as f32).collect();
        let input = grim_backend_cpu::cpu_tensor(ids, Shape::new(vec![6]));
        let pos = grim_backend_cpu::cpu_tensor(
            (0u32..6).map(|p| p as f32).collect::<Vec<_>>(),
            Shape::new(vec![6]),
        );
        let fwd = |m: &Inkling2Loop| -> Vec<f32> {
            let mut sess = m.new_session();
            m.forward(sess.as_mut(), &input, &pos, &[])
                .unwrap()
                .to_vec_f32()
                .unwrap()
        };
        let maxdiff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
        };
        // A/B: legacy combine (default OFF) vs the single fixed-order reduce.
        unsafe { std::env::set_var("GRIM_INKLING2_PEER_ROWS", "0") };
        let off_split = fwd(&model_split);
        let off_ref = fwd(&model_ref);
        unsafe { std::env::set_var("GRIM_INKLING2_PEER_ROWS", "1") };
        let on_split = fwd(&model_split);
        let on_ref = fwd(&model_ref);
        eprintln!(
            "[c4-gate] OFF split-vs-ref maxdiff={:.3e} | ON split-vs-ref maxdiff={:.3e}",
            maxdiff(&off_split, &off_ref),
            maxdiff(&on_split, &on_ref),
        );
        assert!(
            maxdiff(&off_split, &off_ref) > 0.0,
            "legacy combine was already partition independent: test is vacuous"
        );
        assert_eq!(
            on_split, on_ref,
            "peer-rows combine still depends on the partition"
        );
        // The combine is a real bit-pattern change (A/B), not a no-op.
        assert_ne!(on_split, off_split, "peer-rows combine changed nothing");
        // Cross-device permutation: the same 1+1 split, second bank on GPU 1.
        // (The A/B above pins both banks to GPU 0; this arms the PCIe peer leg
        // that the C4 rows combine actually crosses.)
        unsafe {
            std::env::set_var("GRIM_MOE_GPU0_EXPERTS", "6");
            std::env::set_var("GRIM_MOE_SECONDARY_GPU", "1");
            std::env::set_var("GRIM_MOE_GPU1_EXPERTS", "6");
            std::env::set_var("GRIM_MOE_RAM_EXPERTS", "0");
        }
        let model_cross = load();
        for (i, b) in model_cross.expert_gpu_banks.iter().enumerate() {
            assert_eq!(
                b.nvfp4_gpu0.as_ref().unwrap().ordinal, 0,
                "P3 layer {i} bank 1 is not on GPU 0"
            );
            assert_eq!(
                b.nvfp4_gpu1.as_ref().unwrap().0, 1,
                "P3 layer {i} bank 2 is not on GPU 1"
            );
        }
        unsafe { std::env::set_var("GRIM_INKLING2_PEER_ROWS", "0") };
        let off_cross = fwd(&model_cross);
        unsafe { std::env::set_var("GRIM_INKLING2_PEER_ROWS", "1") };
        let on_cross = fwd(&model_cross);
        eprintln!(
            "[c4-gate] cross ON-vs-sameON maxdiff={:.3e} | cross OFF-vs-sameOFF maxdiff={:.3e} | cross ON-vs-ref maxdiff={:.3e}",
            maxdiff(&on_cross, &on_split),
            maxdiff(&off_cross, &off_split),
            maxdiff(&on_cross, &on_ref),
        );
        assert!(
            on_cross.iter().all(|v| v.is_finite()),
            "cross-device combine produced non-finite output"
        );
        // The fixed-order combine must stay partition independent across the
        // PCIe leg too; measured bitwise here (same as the same-device arm).
        assert_eq!(
            on_cross, on_ref,
            "cross-device peer-rows combine depends on the partition"
        );
        unsafe { std::env::set_var("GRIM_MOE_SECONDARY_GPU", "0") };
        // Parity reference for the new bit pattern (final-position logits).
        let ref_path = "/tmp/inkling2/c4_ref_logits.bin";
        if std::env::var("GRIM_C4_REGENERATE").as_deref() == Ok("1") {
            std::fs::create_dir_all("/tmp/inkling2").unwrap();
            let mut bytes = Vec::with_capacity(on_split.len() * 4);
            for v in &on_split {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(ref_path, bytes).unwrap();
            eprintln!("[c4-gate] regenerated {ref_path}");
        }
        if let Ok(raw) = std::fs::read(ref_path) {
            let want: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(want, on_split, "C4 bit pattern drifted from the reference");
        }
    }

    /// Weight-diff probe vs the HF reference dump (env-gated): loads the real
    /// Inkling safetensors, dequants layer-0 expert-0 planes, writes f32 raw for
    /// numpy comparison against old/inkling2-ref/hf_l0_e0_w13.npy.
    #[test]
    #[ignore]
    fn wdiff_dump_real_layer0_expert0() {
        let ws_root = std::path::Path::new("/drive/bigfast/grim/models/Inkling2mini/model-00001-of-00001.safetensors").to_path_buf();
        let provider = grim_format::tprov::SafetensorsProvider::open(ws_root.to_str().unwrap()).unwrap();
        let ws = WeightSource::root(&provider, Device::Cpu);
        let raw = std::fs::read_to_string(
            ws_root.parent().unwrap().join("config.json")).unwrap();
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let cfg = Inkling2LoopConfig::from_hf(&v);
        let model = Inkling2Loop::load(Device::Cpu, &ws, cfg).unwrap();
        let out_dir = std::path::Path::new("/drive/bigfast/grim/old/inkling2-ref").to_path_buf();
        let hidden = model.cfg.hidden_size;
        let inter = model.cfg.moe_intermediate_size;
        let w13 = dequant_expert_plane(
            &model.expert_w13[0], &model.expert_w13_scale[0],
            model.expert_w13_second[0][0], model.expert_fmt[0],
            model.cfg.n_routed_experts, 0, 2 * inter, hidden);
        let w2 = dequant_expert_plane(
            &model.expert_w2[0], &model.expert_w2_scale[0],
            model.expert_w2_second[0][0], model.expert_fmt[0],
            model.cfg.n_routed_experts, 0, hidden, inter);
        std::fs::write(out_dir.join("grim_l0_e0_w13.f32"),
            unsafe { std::slice::from_raw_parts(w13.as_ptr() as *const u8, w13.len()*4) }).unwrap();
        std::fs::write(out_dir.join("grim_l0_e0_w2.f32"),
            unsafe { std::slice::from_raw_parts(w2.as_ptr() as *const u8, w2.len()*4) }).unwrap();
        eprintln!("wrote grim dumps: w13={} w2={}", w13.len(), w2.len());
    }

    /// Minimal discriminating gate for the L20-23 MXFP8 expert path: repack real
    /// layer-20 expert-0 bytes via `pack_mxfp8_as_q8_0_expert`, run the REAL GPU
    /// Q8_0 Linear (dot4 contract) on one real activation row (dumped l20_mlpin
    /// row 0), and compare against the CPU dequant oracle. isolates the L20
    /// mlpout 4e6/NaN explosion to repack vs GEMV in one shot.
    #[test]
    #[ignore]
    fn mxfp8_l20_expert_gpu_gemv_matches_cpu_oracle() {
        if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1") {
            eprintln!("[skipped: GRIM_GPU_TEST not set]");
            return;
        }
        let ws_root = std::path::Path::new("/drive/bigfast/grim/models/Inkling2mini/model-00001-of-00001.safetensors").to_path_buf();
        let provider = grim_format::tprov::SafetensorsProvider::open(ws_root.to_str().unwrap()).unwrap();
        let ws = WeightSource::root(&provider, Device::Cpu);
        let ews = ws.scoped("model").scoped("llm").scoped("layers").scoped("20")
            .scoped("mlp").scoped("experts");
        let w13 = ews.get_raw_packed("w13_weight").map_err(|e| e.to_string()).unwrap();
        let w13s = ews.get_raw_packed("w13_weight_scale").map_err(|e| e.to_string()).unwrap();
        let hidden = 2304usize;
        let out_dim = 2304usize; // 2 * inter
        let packed = pack_mxfp8_as_q8_0_expert(&w13.bytes, &w13s.bytes, 0, out_dim, hidden);
        assert_eq!(packed.len(), out_dim * (hidden / 32) * 34, "repack size");

        // CPU oracle: dequant the repacked Q8_0 exactly as grim_quant::dequant_q80 does
        let dvals = grim_quant::dequant_q80(&packed, out_dim * hidden).unwrap();
        // and the true MXFP8 values for the error budget
        let true_f32 = dequant_expert_plane(
            &w13, &w13s, 1.0, ExpertFormat::MxFp8, 128, 0, out_dim, hidden);

        // real activation row (grim's own l20_mlpin row 0)
        let pin = std::path::Path::new("/drive/bigfast/grim/old/inkling2-ref/grim_true/l20_mlpin.f32");
        let pin_raw = std::fs::read(pin).unwrap();
        let x: Vec<f32> = pin_raw[0..hidden * 4].chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64 as f32)
            .collect();

        // GPU path: real Linear with Q8_0 storage on ROCm
        let dev = Device::Rocm(0);
        let shape = grim_tensor::Shape::new(vec![out_dim, hidden]);
        let raw = RawTensor { bytes: packed.clone(), shape: shape.dims().to_vec(),
            dtype: grim_tensor::DType { arith: grim_tensor::ArithType::F32,
                storage: grim_tensor::Storage::KQuant(grim_tensor::dtype::KQuantScheme::Q80) },
            provenance: w13.provenance.clone() };
        let t = ws.materialize_raw_on_device(raw, shape, &dev).map_err(|e| e.to_string()).unwrap();
        let lin = grim_nn::Linear::from_tensor(t, None);
        let xt = grim_backend_cpu::cpu_tensor(x.clone(), grim_tensor::Shape::new(vec![1, hidden]));
        let xd = grim_nn::modules::move_to_device(&xt, &dev).unwrap();
        let got = lin.forward(&xd).unwrap().to_vec_f32().unwrap();

        // CPU oracle matmul
        let mut want = vec![0f32; out_dim];
        for o in 0..out_dim {
            let row = &true_f32[o * hidden..(o + 1) * hidden];
            want[o] = row.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>() as f32;
        }
        let qerr: f32 = dvals.iter().zip(&true_f32).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let gerr: f32 = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let wrms: f32 = want.iter().map(|v| v * v).sum::<f32>().sqrt();
        eprintln!("repack-vs-true max={qerr:.3e} | gemv-vs-oracle max={gerr:.3e} (rms {wrms:.3e}) finite={}", got.iter().all(|v| v.is_finite()), );
        assert!(got.iter().all(|v| v.is_finite()), "GPU Q8_0 gemv produced non-finite output");
        assert!(gerr < 5e-2 * wrms.max(1.0), "GPU Q8_0 gemv diverged from CPU oracle: {gerr}");
    }

    /// Real-checkpoint CPU forward top-5 on the HF-templated prompt. HF reference
    /// top-1 = 200001 (<|message_model|>). Discriminates weight-loading/host-math
    /// divergence from GPU-kernel divergence.
    #[test]
    #[ignore]
    fn real_prefill_top5_cpu() {
        let ws_root = std::path::Path::new("/drive/bigfast/grim/models/Inkling2mini/model-00001-of-00001.safetensors").to_path_buf();
        let provider = grim_format::tprov::SafetensorsProvider::open(ws_root.to_str().unwrap()).unwrap();
        let ws = WeightSource::root(&provider, Device::Cpu);
        let raw = std::fs::read_to_string(ws_root.parent().unwrap().join("config.json")).unwrap();
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let cfg = Inkling2LoopConfig::from_hf(&v);
        let model = Inkling2Loop::load(Device::Cpu, &ws, cfg).unwrap();
        let ids: Vec<u32> = vec![200002,200004,34182,279,154554,150628,25,220,15,13,24,200010,200000,200004,371,151451,149879,151194,149884,200010];
        let input = grim_backend_cpu::cpu_tensor(
            ids.iter().map(|&t| t as f32).collect::<Vec<_>>(), Shape::new(vec![ids.len()]));
        let pos = grim_backend_cpu::cpu_tensor(
            (0..ids.len() as u32).map(|p| p as f32).collect::<Vec<_>>(), Shape::new(vec![ids.len()]));
        let mut sess = model.new_session();
        let logits = model.forward(sess.as_mut(), &input, &pos, &[]).unwrap();
        let row = logits.to_vec_f32().unwrap();
        let vocab = row.len();
        let mut top: Vec<usize> = (0..vocab).collect();
        top.sort_by(|a,b| row[*b].partial_cmp(&row[*a]).unwrap());
        top.truncate(5);
        eprintln!("[cpu-probe] prefill top5: {:?}", top);
        assert!(top[0] == 200001, "cpu top-1 {} != HF 200001", top[0]);
    }

    /// Isolated kernel check: inkling2_block_attn on the REAL layer-0 inputs
    /// (normed embed rows + HF attnconv dump + checkpoint mlp query) vs the
    /// verified CPU formula. Env-gated; writes nothing.
    #[test]
    fn block_attn_real_inputs() {
        if std::env::var("GRIM_GPU_TEST").is_err() {
            eprintln!("[test-skip] set GRIM_GPU_TEST=1");
            return;
        }
        let dir = "/drive/bigfast/grim/old/inkling2-ref";
        let emb = std::fs::read(format!("{dir}/hf_embed_ids.npy")).unwrap();
        let conv = std::fs::read(format!("{dir}/hfsub_attnconv.npy")).unwrap();
        let q = std::fs::read(format!("{dir}/hf_l0_mlpq.npy")).unwrap();
        // npy -> f32 (simple parser for our own dumps: skip 128-byte header)
        let f32s = |b: &[u8]| -> Vec<f32> {
            b[128..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect()
        };
        let xn = f32s(&emb);
        let h2 = f32s(&conv);
        let qv = f32s(&q);
        // CPU formula (verified vs HF)
        let h = 2304usize;
        let rms = |v: &[f32]| -> Vec<f32> {
            let ms = v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32;
            v.iter().map(|x| x / (ms + 1e-6f32).sqrt()).collect()
        };
        let mut expect = vec![0.0f32; 20 * h];
        for s in 0..20 {
            let k0 = rms(&xn[s * h..(s + 1) * h]);
            let k1 = rms(&h2[s * h..(s + 1) * h]);
            let ks = [k0, k1];
            let sc = (h as f32).sqrt().recip();
            let mut z: Vec<f32> = ks.iter().map(|k| sc * k.iter().zip(&qv).map(|(a, b)| a * b).sum::<f32>()).collect();
            let mx = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = z.iter().map(|v| (v - mx).exp()).collect();
            let sum: f32 = ex.iter().sum();
            for (ki, k) in ks.iter().enumerate() {
                for d in 0..h {
                    expect[s * h + d] += ex[ki] / sum * k[d];
                }
            }
            z.clear();
        }
        let dev = Device::Rocm(0);
        let rocm = grim_backend_rocm::RocmDevice::shared(0);
        let mk = |v: &[f32], shape: &[usize]| -> grim_tensor::Tensor {
            grim_backend_cpu::cpu_tensor(v.to_vec(), Shape::new(shape.to_vec()))
        };
        let states = mk(&xn, &[1, 20, h]);
        let cur = mk(&h2, &[20, h]);
        let queries = mk(&qv, &[1, h]);
        let st_dev = grim_nn::modules::move_to_device(&states, &dev).unwrap();
        let cur_dev = grim_nn::modules::move_to_device(&cur, &dev).unwrap();
        let q_dev = grim_nn::modules::move_to_device(&queries, &dev).unwrap();
        let (out, _) = rocm
            .inkling2_block_attn(
                Some(st_dev.storage().as_ref()),
                cur_dev.storage().as_ref(),
                q_dev.storage().as_ref(),
                1, 1, 20, h, 1e-6,
            )
            .unwrap();
        let got = out.to_cpu_vec_f32().unwrap();
        let max: f32 = expect.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        eprintln!("block_attn real-input maxdiff = {max}");
        // control: n_blocks=0 (cur only) — isolates states-path vs cur-path
        let (out0, _) = rocm
            .inkling2_block_attn(None, cur_dev.storage().as_ref(), q_dev.storage().as_ref(), 0, 1, 20, h, 1e-6)
            .unwrap();
        let got0 = out0.to_cpu_vec_f32().unwrap();
        // expected for cur-only: softmax over 1 state = identity on normed cur
        let mut expect0 = vec![0.0f32; 20 * h];
        for s in 0..20 {
            let k1 = {
                let v = &h2[s * h..(s + 1) * h];
                let ms = v.iter().map(|x| x * x).sum::<f32>() / h as f32;
                v.iter().map(|x| x / (ms + 1e-6f32).sqrt()).collect::<Vec<f32>>()
            };
            expect0[s * h..(s + 1) * h].copy_from_slice(&k1);
        }
        let max0: f32 = expect0.iter().zip(&got0).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        eprintln!("block_attn cur-only maxdiff = {max0}");
        assert!(max < 1e-3 && max0 < 1e-3, "kernel diverges: full={max} cur-only={max0}");
    }

    /// Isolated L5 full-attention kernel check vs HF dumps, with ablations
    /// (rel off / sinks off) to isolate the divergent stage.
    #[test]
    fn l5_attn_kernel_isolated() {
        if std::env::var("GRIM_GPU_TEST").is_err() {
            eprintln!("[test-skip] set GRIM_GPU_TEST=1");
            return;
        }
        let dir = "/drive/bigfast/grim/old/inkling2-ref";
        let f32s = |name: &str| -> Vec<f32> {
            let b = std::fs::read(format!("{dir}/{name}")).unwrap();
            b[128..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        // dumps are [heads, seq, hd]; the kernel wants [seq, heads, hd]
        let q = {
            let raw = f32s("hf5_q_postclip.npy");
            let mut t = vec![0.0f32; raw.len()];
            for h in 0..24 { for s in 0..20 { for d in 0..128 {
                t[(s * 24 + h) * 128 + d] = raw[(h * 20 + s) * 128 + d];
            }}}
            t
        };
        let k = {
            let raw = f32s("hf5_k_post.npy");
            let mut t = vec![0.0f32; raw.len()];
            for h in 0..8 { for s in 0..20 { for d in 0..128 {
                t[(s * 8 + h) * 128 + d] = raw[(h * 20 + s) * 128 + d];
            }}}
            t
        };
        let v = {
            let raw = f32s("hf5_v_post.npy");
            let mut t = vec![0.0f32; raw.len()];
            for h in 0..8 { for s in 0..20 { for d in 0..128 {
                t[(s * 8 + h) * 128 + d] = raw[(h * 20 + s) * 128 + d];
            }}}
            t
        };
        let rel_q = f32s("hf5_rel_states.npy");  // [20, 24, 16]
        let sinks = f32s("hf5_sinks.npy");       // [20, 24]
        let relbias = f32s("hf5_relbias.npy");   // [24, 20, 20] (final bias, for reference)
        let expect = f32s("hf5_attnvals.npy");   // [20, 3072] pre-o_proj
        let seq = 20usize; let nh = 24usize; let nkv = 8usize; let hd = 128usize; let d_rel = 16usize;
        let extent = 1024usize;
        // rel_proj_t: [extent, d_rel] transposed from checkpoint [d_rel, extent]
        let rp: Vec<f32> = {
            let b = std::fs::read("/drive/bigfast/grim/models/Inkling2mini/model-00001-of-00001.safetensors").unwrap();
            // use the hfz dump instead (already extracted)
            let w = f32s("hfz_rel_proj.npy");
            let mut t = vec![0.0f32; extent * d_rel];
            for d in 0..d_rel { for e in 0..extent { t[e * d_rel + d] = w[d * extent + e]; } }
            let _ = b;
            t
        };
        let dev = Device::Rocm(0);
        let rocm = grim_backend_rocm::RocmDevice::shared(0);
        use grim_tensor::CoreTensorOps;
        let mk = |v: &[f32], shape: &[usize], dt: grim_tensor::DType| -> grim_tensor::Tensor {
            let shape = Shape::new(shape.to_vec());
            let storage = grim_backend_cpu::CpuDevice::new().from_cpu(v, &shape, dt.clone()).unwrap();
            Tensor::new(
                std::sync::Arc::from(storage),
                shape,
                dt,
                grim_tensor::QuantProvenance::default(),
                Device::Cpu,
            )
        };
        let run = |rel: bool, snk: bool| -> Vec<f32> {
            let q_t = mk(&q, &[seq, nh, hd], grim_tensor::DType::F32);
            let k_t = mk(&k, &[seq, nkv * hd], grim_tensor::DType::F16);
            let v_t = mk(&v, &[seq, nkv * hd], grim_tensor::DType::F16);
            let rq_t = mk(&rel_q, &[seq, nh, d_rel], grim_tensor::DType::F32);
            let rp_t = mk(&rp, &[extent, d_rel], grim_tensor::DType::F32);
            let sk_t = mk(&sinks, &[seq, nh], grim_tensor::DType::F32);
            let qd = grim_nn::modules::move_to_device(&q_t, &dev).unwrap();
            let kd = grim_nn::modules::move_to_device(&k_t, &dev).unwrap();
            let vd = grim_nn::modules::move_to_device(&v_t, &dev).unwrap();
            let rqd = grim_nn::modules::move_to_device(&rq_t, &dev).unwrap();
            let rpd = grim_nn::modules::move_to_device(&rp_t, &dev).unwrap();
            let skd = grim_nn::modules::move_to_device(&sk_t, &dev).unwrap();
            let (out, _) = rocm
                .qkv_attention_inkling2_f16(
                    qd.storage().as_ref(), kd.storage().as_ref(), vd.storage().as_ref(),
                    if rel { Some(rqd.storage().as_ref()) } else { None },
                    if rel { Some(rpd.storage().as_ref()) } else { None },
                    if snk { Some(skd.storage().as_ref()) } else { None },
                    nkv, seq, 0, None, d_rel, extent,
                    &Shape::new(vec![seq, nh, hd]),
                )
                .unwrap();
            rocm.synchronize();
            out.to_cpu_vec_f32().unwrap()
        };
        // trivial sanity: seq=1, kv=1, q=k=v=arange -> out must equal v
        {
            let q1: Vec<f32> = (0..128).map(|i| i as f32 * 0.01).collect();
            let k1 = q1.clone(); let v1 = q1.clone();
            let t1 = |v: &[f32], shape: &[usize], dt: grim_tensor::DType| -> grim_tensor::Tensor {
                let shape = Shape::new(shape.to_vec());
                let storage = grim_backend_cpu::CpuDevice::new().from_cpu(v, &shape, dt.clone()).unwrap();
                Tensor::new(std::sync::Arc::from(storage), shape, dt, grim_tensor::QuantProvenance::default(), Device::Cpu)
            };
            let qd = grim_nn::modules::move_to_device(&t1(&q1, &[1, 1, 128], grim_tensor::DType::F32), &dev).unwrap();
            let kd = grim_nn::modules::move_to_device(&t1(&k1, &[1, 128], grim_tensor::DType::F16), &dev).unwrap();
            let vd = grim_nn::modules::move_to_device(&t1(&v1, &[1, 128], grim_tensor::DType::F16), &dev).unwrap();
            let (o1, _) = rocm.qkv_attention_inkling2_f16(
                qd.storage().as_ref(), kd.storage().as_ref(), vd.storage().as_ref(),
                None, None, None, 1, 1, 0, None, d_rel, extent,
                &Shape::new(vec![1, 1, 128]),
            ).unwrap();
            rocm.synchronize();
            let g1 = o1.to_cpu_vec_f32().unwrap();
            let d1: f32 = v1.iter().zip(&g1).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            eprintln!("trivial seq1 maxdiff={d1:.3e} got[:4]={:?} want[:4]={:?}", &g1[..4], &v1[..4]);
        }
        for (rel, snk) in [(true, true), (false, true), (true, false), (false, false)] {
            let got = run(rel, snk);
            let max: f32 = expect.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            eprintln!("l5_attn rel={rel} sinks={snk} maxdiff={max:.3e}");
        }
        let _ = relbias;
    }
}
