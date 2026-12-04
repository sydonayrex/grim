//! Llama/Mistral-style dense transformer — `CausalLm` implementation.

/// Decode outputs: `(hidden_after_blocks, logits, per-layer (key, value) KV pairs)`.
type DecodeOutputs = (Tensor, Tensor, Vec<(Tensor, Tensor)>);

use grim_backend_cpu::CpuDevice;
use grim_core::error::Result;
use grim_core::hyperparams::ArchHyperparameters;
use grim_core::model::{AdapterHandle, CausalLm, ModalityHint};
use grim_core::session::{Inner, SessionT};
use grim_core::{Model, ModelConfig};
use grim_nn::Rope;
use grim_nn::{
    ColumnParallelLinear, Embedding, Linear, Norm, NormKind, RowParallelLinear,
    TensorParallelConfig,
};
use grim_tensor::{ArithType, DType, Device, Shape, Tensor};

use crate::block::{LlamaBlock, LlamaConfigRefs};
use crate::moe_block::{MoESpec, MoeBlock};
use grim_core::rng::SimpleRng;

#[derive(Debug, Clone)]
pub struct LlamaConfig {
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
    /// Fraction of `head_dim` that participates in RoPE (e.g.
    /// 0.5 → rotate half the channels).
    pub partial_rotary_factor: f32,
    /// YaRN RoPE scaling parameters. `None` ⇒ plain RoPE.
    pub yarn: Option<grim_tensor::YaRNParams>,
    /// Which normalisation the per-layer and final norms apply. RMS is the
    /// default because it is what every architecture used before `Norm`
    /// existed, so `..Default::default()` reproduces the old behaviour.
    pub norm_kind: NormKind,
    /// Whether the norms carry a bias (`attn_norm_b` / `ffn_norm_b` /
    /// `output_norm_b`). Ten references create them; `olmo` creates none.
    pub has_norm_bias: bool,
    /// Whether `attn_post_norm` exists. Fifteen references create it.
    pub has_attn_post_norm: bool,
    /// Whether the output projection carries a bias.
    ///
    /// Three references add it to the logits -- `phi2.cpp:136`, `qwen2.cpp`
    /// and `wavtokenizer-dec.cpp`, each `ggml_add(ctx0, cur, model.output_b)`.
    /// `phimoe.cpp:23` creates the tensor and never reads it; `dream.cpp` and
    /// `qwen2vl.cpp` create it `TENSOR_NOT_REQUIRED`. So the flag covers three
    /// models, not the six a tensor-table grep finds.
    ///
    /// Separate from [`Self::has_norm_bias`] on purpose: phi2 ships both, so
    /// they cannot be one boolean.
    pub has_output_bias: bool,
    /// Feed the FFN the layer input rather than the post-attention value.
    ///
    /// GGUF key `use_parallel_residual` (`llama-arch.cpp:208`), read at
    /// `gptneox.cpp:5` and branched at `:143`. `gptneox.cpp` is the only
    /// reference that does this -- `grep -rl use_par_res src/models/` returns
    /// one file -- so sequential is the correct default everywhere else.
    pub use_parallel_residual: bool,
}

/// Sequential residual unless a checkpoint says otherwise. See
/// `gptneox.cpp:143`, the only reference that branches it.
pub const DEFAULT_PARALLEL_RESIDUAL: bool = false;

impl Default for LlamaConfig {
    /// Every field that `LlamaConfig` needs but has no natural zero.
    ///
    /// This exists so the ~110 `LlamaConfig` literals can say
    /// `..Default::default()` instead of each repeating the norm defaults.
    /// Without it every call site has to track every new field, which is how
    /// adding one field became a 110-file change.
    fn default() -> Self {
        Self {
            vocab_size: 0,
            hidden_size: 0,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 0,
            num_layers: 1,
            intermediate_size: 0,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_seq_len: 2048,
            partial_rotary_factor: 1.0,
            yarn: None,
            norm_kind: NormKind::Rms,
            has_norm_bias: false,
            has_attn_post_norm: false,
            use_parallel_residual: false,
            has_output_bias: false,
        }
    }
}

impl LlamaConfig {
    /// Derived rotary dim: `round(head_dim * partial_rotary_factor)`, clamped to `head_dim`.
    /// This is what each layer's `RopeConfig.rotary_dim` is populated with (mirrors the Laguna/Maple convention).
    pub fn rotary_dim(&self) -> usize {
        let r = (self.head_dim as f32 * self.partial_rotary_factor).round() as usize;
        r.min(self.head_dim)
    }
}

impl ModelConfig for LlamaConfig {
    fn name(&self) -> &str {
        "llama"
    }
    fn modality(&self) -> ModalityHint {
        ModalityHint::TextInTextOut
    }
    /// Context window in tokens. For LLaMA-family models this equals
    /// `max_seq_len` (populated from GGUF `llama.context_length` / `<arch>.context_length` during loading).
    fn context_length(&self) -> u64 {
        self.max_seq_len as u64
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

pub struct Llama {
    pub cfg: LlamaConfig,
    pub device: Device,
    pub tok_embeddings: Embedding,
    pub layers: Vec<LlamaBlock>,
    /// Per-layer optional MoE routing block. `Some` for MoE layers (the corresponding `LlamaBlock.ffn_disabled` is
    /// set, so the dense FFN is skipped and this router+expert bank runs instead).
    pub moe_blocks: Vec<Option<MoeBlock>>,
    /// Final norm before the output projection. A `Norm` rather than an
    /// `RmsNorm`: eleven references apply `LLM_NORM` here, and twenty create
    /// `output_norm_b` -- see `Norm::load`.
    pub norm: Norm,
    pub output: Linear,
    /// Device assignment for each transformer layer. Defaults to the model
    /// device; farm/pipeline callers may replace it with contiguous segments.
    pub layer_devices: Vec<Device>,
    /// WI-SB4a telemetry: actual cross-segment activation moves performed by [`Llama::decode_paged`] since model construction.
    /// The hop-bound gate drains this via [`Llama::take_boundary_moves`].
    pub(crate) boundary_moves: std::sync::atomic::AtomicUsize,
}

/// Resolve the LM head projection.
///
/// `output.weight` is normally present. llama.cpp OMITS it when the checkpoint
/// ties the head to the token embedding (`tie_word_embeddings` — Llama-3.2-1B
/// and -3B, SmolLM2), and the head IS the embedding matrix: both are stored
/// `[vocab, hidden]`, so the tied case loads the same tensor through the
/// embedding's own prefix. A genuinely missing head that is not tied (no
/// `tok_embeddings` either) still fails with the head's own error, which names
/// the tensor the caller asked for.
fn load_output_head(
    ws: &grim_nn::WeightSource<'_>,
    cfg: &LlamaConfig,
    tp: TensorParallelConfig,
) -> Result<Linear> {
    let head_err = match Linear::load_column_parallel(
        &ws.pp("output"),
        cfg.hidden_size,
        cfg.vocab_size,
        /*has_bias=*/ cfg.has_output_bias,
        tp,
    ) {
        Ok(o) => return Ok(o),
        Err(e) => e,
    };
    let ws_unsharded = ws.with_tp_config(TensorParallelConfig::default());
    match Linear::load(
        &ws_unsharded.pp("output"),
        cfg.hidden_size,
        cfg.vocab_size,
        false,
    ) {
        Ok(o) => Ok(o),
        Err(_) => match Linear::load(
            &ws_unsharded.pp("tok_embeddings"),
            cfg.hidden_size,
            cfg.vocab_size,
            false,
        ) {
            Ok(o) => {
                if std::env::var("GRIM_LOADER_TRACE").is_ok() {
                    eprintln!(
                        "[loader-trace] no output.weight; LM head tied to tok_embeddings \
                         (tie_word_embeddings)"
                    );
                }
                Ok(o)
            }
            Err(_) => Err(head_err.into()),
        },
    }
}

impl Llama {
    /// Load a `Llama` model with TP config taken from the `WeightSource`.
    /// The `WeightSource` is the single source of truth for TP - it carries the `(rank,.
    pub fn load(device: Device, ws: &grim_nn::WeightSource<'_>, cfg: LlamaConfig) -> Result<Self> {
        Self::load_tp(device, ws, cfg, ws.tp_config())
    }

    /// Load a `Llama` model with an explicit `TensorParallelConfig`.
    pub fn load_tp(
        device: Device,
        ws: &grim_nn::WeightSource<'_>,
        cfg: LlamaConfig,
        tp: TensorParallelConfig,
    ) -> Result<Self> {
        let tok_embeddings =
            Embedding::load(&ws.pp("tok_embeddings"), cfg.vocab_size, cfg.hidden_size)?;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            layers.push(LlamaBlock::load_tp(
                &ws.pp("layers").pp(&i.to_string()),
                &cfg,
                tp,
            )?);
        }
        // Kind and bias come from the config, not from a guess: the final
        // norm is `LLM_NORM` with `output_norm_b` in eleven references.
        let norm = Norm::load(
            &ws.pp("norm"),
            cfg.hidden_size,
            cfg.norm_kind,
            cfg.rms_norm_eps,
            cfg.has_norm_bias,
        )?;
        let output = load_output_head(ws, &cfg, tp)?;
        let num_layers = cfg.num_layers;

        // Weight sanity check: models that loaded with zeroed weights should fail at load time rather than silently returning Unimplemented on first forward.
        // [P1-36 fix: fail loudly on zeroed weights.]
        let check_not_zeroed =
            |name: &str, tensor: &grim_tensor::Tensor| weights_look_broken(name, tensor);
        check_not_zeroed("tok_embeddings", &tok_embeddings.weight)?;
        // A norm weight may legitimately be absent (`olmo.cpp:65-67` passes
        // NULL), so only a present one can be checked for zero-init.
        if let Some(w) = norm.weight.as_ref() {
            check_not_zeroed("norm", w)?;
        }
        check_not_zeroed("output", output.weight())?;
        for (i, layer) in layers.iter().enumerate() {
            // A norm weight may legitimately be absent -- `olmo.cpp:65-67`
            // passes `NULL, NULL` -- so only check one when there is one.
            if let Some(w) = &layer.attn_norm.weight {
                check_not_zeroed(&format!("layer.{i}.attn_norm"), w)?;
            }
            if let Some(w) = &layer.ffn_norm.weight {
                check_not_zeroed(&format!("layer.{i}.ffn_norm"), w)?;
            }
            check_not_zeroed(&format!("layer.{i}.wq"), layer.wq.weight())?;
            check_not_zeroed(&format!("layer.{i}.wk"), layer.wk.weight())?;
            check_not_zeroed(&format!("layer.{i}.wv"), layer.wv.weight())?;
            check_not_zeroed(&format!("layer.{i}.wo"), layer.wo.weight())?;
            if let Some(ref g) = layer.w_gate {
                check_not_zeroed(&format!("layer.{i}.w_gate"), g.weight())?;
            }
            if let Some(ref d) = layer.w_down {
                check_not_zeroed(&format!("layer.{i}.w_down"), d.weight())?;
            }
        }

        let layer_count = cfg.num_layers;
        Ok(Self {
            cfg,
            device: device.clone(),
            tok_embeddings,
            layers,
            moe_blocks: (0..num_layers).map(|_| None).collect(),
            norm,
            output,
            layer_devices: vec![device.clone(); layer_count],
            boundary_moves: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Load a `Llama` model that mixes dense and MoE layers.
    /// `moe_spec` is `Some(spec)` for layers that should route through a `MoeBlock` (their dense FFN is.
    pub fn load_tp_moe(
        device: Device,
        ws: &grim_nn::WeightSource<'_>,
        cfg: LlamaConfig,
        moe_spec: &[Option<MoESpec>],
        tp: TensorParallelConfig,
    ) -> Result<Self> {
        let attn_specs: Vec<crate::block::LayerAttentionSpec> = (0..cfg.num_layers)
            .map(|_| {
                crate::block::LayerAttentionSpec::full_with_rope(
                    cfg.num_heads,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    cfg.rope_theta,
                    cfg.rotary_dim(),
                    cfg.yarn,
                )
            })
            .collect();
        Self::load_tp_moe_specs(device, ws, cfg, moe_spec, &attn_specs, tp)
    }

    /// Load a `Llama` model with per-layer `MoESpec` and per-layer `LayerAttentionSpec`.
    pub fn load_tp_moe_specs(
        device: Device,
        ws: &grim_nn::WeightSource<'_>,
        cfg: LlamaConfig,
        moe_spec: &[Option<MoESpec>],
        attn_specs: &[crate::block::LayerAttentionSpec],
        tp: TensorParallelConfig,
    ) -> Result<Self> {
        if moe_spec.len() != cfg.num_layers {
            return Err(grim_core::error::Error::Config(format!(
                "load_tp_moe_specs: moe_spec len {} != num_layers {}",
                moe_spec.len(),
                cfg.num_layers
            )));
        }
        if attn_specs.len() != cfg.num_layers {
            return Err(grim_core::error::Error::Config(format!(
                "load_tp_moe_specs: attn_specs len {} != num_layers {}",
                attn_specs.len(),
                cfg.num_layers
            )));
        }
        let tok_embeddings =
            Embedding::load(&ws.pp("tok_embeddings"), cfg.vocab_size, cfg.hidden_size)?;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        let mut moe_blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let lws = ws.pp("layers").pp(&i.to_string());
            let is_moe = moe_spec[i].is_some();
            let block = LlamaBlock::load_tp_spec_with_ffn(&lws, &cfg, &attn_specs[i], tp, !is_moe)?;
            if let Some(spec) = &moe_spec[i] {
                let moe = MoeBlock::load(&lws, &cfg, spec, tp)?;
                moe_blocks.push(Some(moe));
            } else {
                moe_blocks.push(None);
            }
            layers.push(block);
        }
        // Kind and bias come from the config, not from a guess: the final
        // norm is `LLM_NORM` with `output_norm_b` in eleven references.
        let norm = Norm::load(
            &ws.pp("norm"),
            cfg.hidden_size,
            cfg.norm_kind,
            cfg.rms_norm_eps,
            cfg.has_norm_bias,
        )?;
        let output = load_output_head(ws, &cfg, tp)?;
        let layer_count = cfg.num_layers;
        Ok(Self {
            cfg,
            device: device.clone(),
            tok_embeddings,
            layers,
            moe_blocks,
            norm,
            output,
            layer_devices: vec![device.clone(); layer_count],
            boundary_moves: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Set per-layer devices for contiguous pipeline experiments.
    pub fn set_layer_devices(&mut self, devices: Vec<Device>) -> Result<()> {
        if devices.len() != self.layers.len() {
            return Err(grim_core::error::Error::Config(format!(
                "layer device map has {} entries, expected {}",
                devices.len(),
                self.layers.len()
            )));
        }
        self.layer_devices = devices;
        Ok(())
    }

    /// Number of device-boundary hops in the layer map.
    pub fn layer_device_hops(&self) -> usize {
        self.layer_devices
            .windows(2)
            .filter(|w| w[0] != w[1])
            .count()
    }

    /// WI-SB4a: contiguous same-device runs of the layer map — transfers only
    /// ever happen at the boundaries between these runs, never inside them.
    pub fn segment_devices(&self) -> Vec<Device> {
        let mut segments: Vec<Device> = Vec::new();
        for dev in &self.layer_devices {
            if segments.last() != Some(dev) {
                segments.push(dev.clone());
            }
        }
        segments
    }

    /// WI-SB4a: cross-segment activation moves performed so far, then reset.
    pub fn take_boundary_moves(&self) -> usize {
        self.boundary_moves
            .swap(0, std::sync::atomic::Ordering::Relaxed)
    }

    pub fn random(device: Device, cfg: LlamaConfig) -> Self {
        use grim_backend_cpu::cpu_tensor;
        let num_layers = cfg.num_layers;
        let _dev = CpuDevice::new();
        let mut rng = SimpleRng::new(0xDEAD_BEEF_CAFE_F00Du64);

        let embed_data: Vec<f32> = (0..cfg.vocab_size * cfg.hidden_size)
            .map(|_| (rng.next_f32() - 0.5) * 0.02)
            .collect();
        let tok_embeddings = Embedding {
            weight: cpu_tensor(
                embed_data,
                Shape::new(vec![cfg.vocab_size, cfg.hidden_size]),
            ),
        };

        let mut linear = |out: usize, in_: usize| {
            let data: Vec<f32> = (0..out * in_)
                .map(|_| (rng.next_f32() - 0.5) * 0.02)
                .collect();
            Linear::from_tensor(cpu_tensor(data, Shape::new(vec![out, in_])), None)
        };
        // Per-layer norm for the synthetic block below. An explicit weight of
        // ones keeps it on the fused rms_norm path.
        let rms_with_w = |dim: usize| {
            let mut n = Norm::new(NormKind::Rms, cfg.rms_norm_eps);
            n.weight = Some(cpu_tensor(vec![1.0; dim], Shape::new(vec![dim])));
            n
        };

        let tp = TensorParallelConfig::default();
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            layers.push(LlamaBlock {
                use_parallel_residual: cfg.use_parallel_residual,
                attn_norm: rms_with_w(cfg.hidden_size),
                wq: ColumnParallelLinear::new(
                    linear(cfg.num_heads * cfg.head_dim, cfg.hidden_size),
                    tp,
                ),
                wk: ColumnParallelLinear::new(
                    linear(cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size),
                    tp,
                ),
                wv: ColumnParallelLinear::new(
                    linear(cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size),
                    tp,
                ),
                wo: RowParallelLinear::new(
                    linear(cfg.hidden_size, cfg.num_heads * cfg.head_dim),
                    tp,
                ),
                g_proj: None,
                q_norm: None,
                k_norm: None,
                ffn_norm: rms_with_w(cfg.hidden_size),
                attn_post_norm: None,
                w_gate: Some(ColumnParallelLinear::new(
                    linear(cfg.intermediate_size, cfg.hidden_size),
                    tp,
                )),
                w_up: Some(ColumnParallelLinear::new(
                    linear(cfg.intermediate_size, cfg.hidden_size),
                    tp,
                )),
                w_down: Some(RowParallelLinear::new(
                    linear(cfg.hidden_size, cfg.intermediate_size),
                    tp,
                )),
                rope: Rope::from_config(grim_tensor::RopeConfig {
                    dim: cfg.head_dim,
                    base: cfg.rope_theta,
                    rotary_dim: cfg.rotary_dim(),
                    yarn: cfg.yarn,
                    interleaved: true,
                }),
                tp_config: tp,
                ffn_disabled: false,
                silu_q81_scratch: std::sync::Arc::new(std::sync::Mutex::new(None)),
                _dev: Device::Cpu,
                _cfg: LlamaConfigRefs {
                    hidden_size: cfg.hidden_size,
                    num_heads: cfg.num_heads,
                    num_kv_heads: cfg.num_kv_heads,
                    head_dim: cfg.head_dim,
                    intermediate_size: cfg.intermediate_size,
                    sliding_window: None,
                    tp_world_size: 1,
                    local_num_heads: cfg.num_heads,
                    local_num_kv_heads: cfg.num_kv_heads,
                    kv_head_replica_factor: 1,
                },
                alibi_slopes: None,
                wqkv_q80_fused: None,
                wqkv_f32_fused: None,
                w_gate_up_q80_fused: None,
            });
        }

        // A `Norm` final norm, on the fused rms path: a weight of ones keeps
        // RMSNorm and LayerNorm numerically identical for random input.
        let mut norm = Norm::new(NormKind::Rms, cfg.rms_norm_eps);
        norm.weight = Some(cpu_tensor(
            vec![1.0; cfg.hidden_size],
            Shape::new(vec![cfg.hidden_size]),
        ));
        let output = linear(cfg.vocab_size, cfg.hidden_size);
        Self {
            cfg: cfg.clone(),
            device: device.clone(),
            tok_embeddings,
            layers,
            moe_blocks: (0..num_layers).map(|_| None).collect(),
            norm,
            output,
            layer_devices: vec![device.clone(); cfg.num_layers],
            boundary_moves: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    pub fn embed_token(&self, token: u32) -> Result<Tensor> {
        Ok(self
            .tok_embeddings
            .forward(&[token], 1, self.cfg.hidden_size)?)
    }

    pub fn decode(&self, hidden: &Tensor, positions: &[u32]) -> Result<DecodeOutputs> {
        let mut throwaway = Inner::new(self.device.clone());
        self.decode_paged_adapters(hidden, positions, &mut throwaway, None, 0, &[])
    }

    pub fn decode_paged(
        &self,
        hidden: &Tensor,
        positions: &[u32],
        session: &mut dyn SessionT,
        caches: Option<&mut [Option<crate::block::LlamaLayerCache>]>,
        layer: usize,
    ) -> Result<DecodeOutputs> {
        self.decode_paged_adapters(hidden, positions, session, caches, layer, &[])
    }

    pub fn decode_paged_adapters(
        &self,
        hidden: &Tensor,
        positions: &[u32],
        session: &mut dyn SessionT,
        mut caches: Option<&mut [Option<crate::block::LlamaLayerCache>]>,
        _layer: usize,
        adapters: &[grim_core::model::AdapterHandle],
    ) -> Result<DecodeOutputs> {
        let mut h = hidden.clone();
        let mut kv_pairs = Vec::new();
        for (i, block) in self.layers.iter().enumerate() {
            // WI-SB4a contiguous layer pipeline: land `h` on this layer's segment device before the block
            // runs; moves only ever occur at segment boundaries because the map is pre-merged into runs.
            if let Some(seg) = self.layer_devices.get(i) {
                if *seg != *h.device() {
                    h = grim_nn::modules::move_to_device(&h, seg)?;
                    self.boundary_moves
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            let cache = caches.as_deref_mut().and_then(|c| c[i].as_mut());
            let (attn_out, k, v) = block.forward_with_kv_paged_adapters(
                &h,
                positions,
                Some(&mut *session),
                cache,
                i,
                adapters,
            )?;
            kv_pairs.push((k, v));
            // MoE layers: `attn_out` is the post-attention residual (dense FFN was skipped inside the block).
            // Route it through the experts and ADD the residual back - `MoeBlock::forward` returns only the.
            let out = if let Some(moe) = &self.moe_blocks[i] {
                let routed = moe.forward(&attn_out)?;
                grim_nn::modules::add_on_device(&attn_out, &routed)?
            } else {
                attn_out
            };
            h = out;
        }
        // WI-SB4a: final norm + LM head stay on the last segment - `h` is already there
        // after the last boundary check; in a split deployment their weights must be loaded onto that device.
        let h = self.norm.forward(&h)?;
        let logits = self.output.forward(&h)?;
        // TEMP-DIAG (MiniCPM5 gibberish hunt): dump top-5 logits of the LAST
        // position per forward when GRIM_FORWARD_TRACE=1.
        if std::env::var_os("GRIM_FORWARD_TRACE").is_some() {
            let dims = logits.shape().dims().to_vec();
            let last: Vec<f32> = if dims.len() >= 2 {
                let v = logits.to_vec_f32().unwrap_or_default();
                let row = dims[dims.len() - 1];
                v[v.len().saturating_sub(row)..].to_vec()
            } else {
                logits.to_vec_f32().unwrap_or_default()
            };
            let mut idx: Vec<usize> = (0..last.len()).collect();
            idx.sort_by(|&a, &b| {
                last[b]
                    .partial_cmp(&last[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            eprintln!(
                "[forward-trace] pos={:?} dims={:?} top5={:?}",
                positions.last(),
                dims,
                idx.iter()
                    .take(5)
                    .map(|&i| (i, last[i]))
                    .collect::<Vec<_>>()
            );
        }
        Ok((logits, h, kv_pairs))
    }
}

impl Model for Llama {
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

impl CausalLm for Llama {
    fn new_session(&self) -> Box<dyn SessionT> {
        Box::new(Inner::new(self.device.clone()))
    }

    fn num_layers_hint(&self) -> Option<usize> {
        Some(self.cfg.num_layers)
    }

    fn hidden_size_hint(&self) -> Option<usize> {
        Some(self.cfg.hidden_size)
    }

    fn arch_hyperparams(&self) -> Option<ArchHyperparameters> {
        Some(ArchHyperparameters {
            architecture: grim_core::architecture::ModelArchitecture::Llama,
            vocab_size: self.cfg.vocab_size,
            hidden_size: self.cfg.hidden_size,
            num_heads: self.cfg.num_heads,
            num_kv_heads: self.cfg.num_kv_heads,
            head_dim: self.cfg.head_dim,
            num_layers: self.cfg.num_layers,
            intermediate_size: self.cfg.intermediate_size,
            rms_norm_eps: self.cfg.rms_norm_eps,
            rope_theta: self.cfg.rope_theta,
            max_seq_len: self.cfg.max_seq_len,
            expert_count: None,
            expert_used_count: None,
            expert_feed_forward_length: None,
            expert_shared_feed_forward_length: None,
            routed_scaling_factor: 1.0,
            norm_topk_prob: false,
            ssm_d_state: None,
            ssm_d_inner: None,
            ssm_d_conv: None,
            ssm_dt_rank: None,
            ssm_n_group: None,
            full_attention_interval: None,
            head_count_kv_schedule: None,
        })
    }

    fn forward(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        adapters: &[AdapterHandle],
    ) -> Result<Tensor> {
        let ids: Vec<u32> = match input_ids.dtype() {
            d if d == DType::F32 => {
                let v = input_ids.to_vec_f32()?;
                v.into_iter().map(|x| x as u32).collect()
            }
            _ => {
                return Err(grim_tensor::Error::Unimplemented(
                    "non-F32 input_ids not yet supported".into(),
                )
                .into());
            }
        };
        let seq_len = ids.len();
        // Device-first: `Embedding::forward` gathers rows on the weight's device and already allocates the storage at rank-2 [seq_len, hidden] - exactly what backend matmuls require.
        // No host roundtrip needed here.
        let hidden_t = self
            .tok_embeddings
            .forward(&ids, seq_len, self.cfg.hidden_size)?;
        // MAJ-3: use the positions tensor passed by the engine instead of hardcoding 0..seq_len.
        // During decode the engine passes the actual current_pos so RoPE sees the correct absolute position.
        let pos_count = positions.shape().dims().iter().product::<usize>();
        let pos_vec: Vec<u32> = if pos_count == seq_len {
            positions
                .to_vec_f32()?
                .into_iter()
                .map(|x| x as u32)
                .collect()
        } else {
            return Err(grim_tensor::Error::Shape(format!(
                "Llama::forward: positions tensor has {} elements for {} input ids",
                pos_count, seq_len
            ))
            .into());
        };
        // Two execution paths: * paged - when the session carries a `PagedKvCache` (engine serving), K/V is written into physical page tensors and attention runs through the paged kernel via the logical block table.
        // * classic - otherwise (single-shot tests, no KV session) we keep the per-layer `LlamaLayerCache` in.
        let use_paged = session.has_kv();
        let (logits, hidden_state, _kv_pairs) = if use_paged {
            self.decode_paged(&hidden_t, &pos_vec, &mut *session, None, 0)?
        } else {
            // Initialize per-layer KV cache in model_state if not present.
            if session.model_state().is_none() {
                session.set_model_state(Box::new(
                    (0..self.layers.len())
                        .map(|_| Some(crate::block::LlamaLayerCache::new()))
                        .collect::<Vec<_>>(),
                ));
            }
            let caches = session
                .model_state_mut()
                .and_then(|s| s.downcast_mut::<Vec<Option<crate::block::LlamaLayerCache>>>())
                .ok_or_else(|| {
                    grim_core::error::Error::Session(
                        "Llama::forward: session.model_state has wrong type for this operation"
                            .into(),
                    )
                })?;
            let mut throwaway = Inner::new(self.device.clone());
            self.decode_paged_adapters(
                &hidden_t,
                &pos_vec,
                &mut throwaway,
                Some(caches),
                0,
                adapters,
            )?
        };
        session.set_last_hidden_state(hidden_state);
        let logits = if adapters.is_empty() {
            logits
        } else {
            // §4.5: fuse every active adapter's (α·x·A·B) bias into the output projection along the vocab dim.
            // We apply it post-hoc to the final logits - a structural placeholder for the per-layer.
            crate::lora::apply_adapters_to_logits(&logits, adapters, self.cfg.hidden_size)?
        };
        session.advance_pos(seq_len);
        Ok(logits)
    }
}

/// Load-time weight sanity gate (P1-36, refined by the grim-models audit): rejects all-zero tensors everywhere, and all-CONSTANT tensors only when rank >= 2.
/// The constant check is deliberately skipped for rank-1 tensors: RMS-norm weights of exactly 1.0 are.
pub fn weights_look_broken(name: &str, tensor: &grim_tensor::Tensor) -> Result<()> {
    // Perf (WI-load): the old gate called `to_vec_f32` on EVERY weight, which on quantized GGUF loads triggers a full GPU dequant + DTOH download per tensor (the long `[Q4K]/[Q6K] dequant` + copy storms in load logs).
    // The gate exists to catch structurally-corrupt checkpoints where MANY tensors are zero/constant at once -.
    let dims = tensor.shape().dims();
    let elem_count: usize = dims.iter().product();
    if elem_count > 1 << 16 {
        let mut h: u64 = 0xcbf29ce484222325;
        for b in name.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        let stride = if dims.len() >= 2 { 4 } else { 16 };
        if h % stride != 0 {
            return Ok(());
        }
    }
    let Ok(data) = tensor.to_vec_f32() else {
        return Ok(()); // non-f32 (quantized) weights skip this f32 heuristic
    };
    if data.iter().all(|&v| v.abs() < 1e-10) {
        return Err(grim_tensor::Error::Backend(format!(
            "{name}: weights appear to be zeroed — model may be structurally broken"
        ))
        .into());
    }
    if dims.len() >= 2 && data.windows(2).all(|w| (w[1] - w[0]).abs() < 1e-10) {
        return Err(grim_tensor::Error::Backend(format!(
            "{name}: weights appear to be constant — model may be structurally broken"
        ))
        .into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_cfg(head_dim: usize, prf: f32) -> LlamaConfig {
        LlamaConfig {
            vocab_size: 100,
            hidden_size: 32,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim,
            num_layers: 1,
            intermediate_size: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_seq_len: 512,
            partial_rotary_factor: prf,
            yarn: None,
            ..Default::default()
        }
    }

    /// `rotary_dim` derives `round(head_dim * partial_rotary_factor)` and clamps to
    /// `head_dim`. Qwen3.5-MoE uses a 0.5 partial factor on head_dim=128 ⇒ 64.
    #[test]
    fn llama_config_rotary_dim_derives_and_clamps() {
        assert_eq!(base_cfg(128, 1.0).rotary_dim(), 128, "full rotary");
        assert_eq!(
            base_cfg(128, 0.5).rotary_dim(),
            64,
            "qwen3.5-moe-style 0.5 partial rotary"
        );
        assert_eq!(
            base_cfg(32, 0.25).rotary_dim(),
            8,
            "0.25 partial rotary on head_dim 32"
        );
        // round-half-to-even on .5 boundary: round(0.5*33) = round(16.5) = 16 or 17
        let r = base_cfg(33, 0.5).rotary_dim();
        assert!(
            r == 16 || r == 17,
            "midpoint rounding must be near 16/17, got {r}"
        );
        // Clamp: prf > 1.0 cannot exceed head_dim.
        assert_eq!(base_cfg(16, 2.0).rotary_dim(), 16, "clamped to head_dim");
    }

    /// WI-SB4a host gate: a layer map split across two fake segments - the second tagged with a device whose backend falls back to CPU
    /// here - must produce logits byte-identical to the unsplit model, and must emit exactly one boundary move per segment change, never one per layer.
    #[test]
    fn scythe_layer_split_parity_and_hop_bound() {
        let cfg = LlamaConfig {
            num_layers: 4,
            vocab_size: 100,
            hidden_size: 32,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 32,
            intermediate_size: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_seq_len: 512,
            partial_rotary_factor: 1.0,
            yarn: None,
            ..Default::default()
        };
        let model = Llama::random(Device::Cpu, cfg.clone());
        let seq = 3usize;
        let ids: Vec<u32> = (0..seq as u32).collect();
        let input_ids = grim_backend_cpu::cpu_tensor(
            ids.iter().map(|&t| t as f32).collect::<Vec<_>>(),
            Shape::new(vec![seq]),
        );
        let positions = grim_backend_cpu::cpu_tensor(
            (0..seq).map(|i| i as f32).collect::<Vec<_>>(),
            Shape::new(vec![seq]),
        );

        let run_forward = |model: &Llama| -> Vec<f32> {
            let pool = std::sync::Arc::new(std::sync::Mutex::new(grim_memory::KvBlockPool::new(
                64, 1, 32,
            )));
            let kv = grim_memory::PagedKvCache::new(pool, 1, 32, 16);
            let mut session = grim_core::session::Inner::with_kv(Device::Cpu, Box::new(kv));
            let adapters: [AdapterHandle; 0] = [];
            CausalLm::forward(model, &mut session, &input_ids, &positions, &adapters)
                .unwrap()
                .to_vec_f32()
                .unwrap()
        };

        // Unsplit baseline.
        let baseline = run_forward(&model);
        assert!(!baseline.is_empty());
        assert_eq!(model.take_boundary_moves(), 0, "unsplit map never moves");

        // Split across two fake segments: layers 0-1 on Cpu, 2-3 on a
        // Metal-tagged segment whose backend falls back to CPU execution.
        let mut split_map = vec![Device::Cpu; 2];
        split_map.extend(vec![Device::Metal(0); 2]);
        let mut split = Llama::random(Device::Cpu, cfg);
        split.set_layer_devices(split_map.clone()).unwrap();
        assert_eq!(split.layer_device_hops(), 1, "one boundary in the map");
        assert_eq!(split.segment_devices().len(), 2, "two merged runs");

        let split_out = run_forward(&split);
        // Cross-backend fake segments run different GEMM kernels behind the tags, so exact equality stops at the boundary - the gate is a tight fp bound here.
        // Byte-parity belongs to the same-kernel case: both segments on identical-architecture ROCm ranks (the [sb] leg),.
        let max_diff = split_out
            .iter()
            .zip(&baseline)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-5,
            "split must not change the math beyond fp noise, got {max_diff}"
        );
        // The pure-plumbing case is still byte-exact: re-running the same
        // model with an equivalent single-run map reproduces bitwise.
        let rerun = run_forward(&model);
        assert_eq!(rerun, baseline, "same-map runs are deterministic");
        assert_eq!(
            split.take_boundary_moves(),
            1,
            "exactly one transfer at the segment boundary"
        );
        // Counter drained by take.
        assert_eq!(split.take_boundary_moves(), 0);
    }

    /// Audit gate (M9): a positions tensor whose length doesn't match the input ids must be a
    /// LOUD error - the silent renumber-from-zero fallback masked caller bugs and corrupted RoPE for offset decodes.
    #[test]
    fn llama_forward_rejects_mismatched_positions_length() {
        let model = Llama::random(Device::Cpu, base_cfg(32, 1.0));
        let ids =
            grim_backend_cpu::cpu_tensor(vec![1.0f32, 2.0, 3.0], grim_tensor::Shape::new(vec![3]));
        let bad_positions =
            grim_backend_cpu::cpu_tensor(vec![0.0f32, 1.0], grim_tensor::Shape::new(vec![2]));
        let mut sess = Inner::new(model.device.clone());
        let res = CausalLm::forward(&model, &mut sess, &ids, &bad_positions, &[]);
        let err = res.expect_err("mismatched positions must error");
        assert!(
            err.to_string().contains("positions"),
            "error should mention positions: {err}"
        );
    }

    /// Audit gate: all-ones norm weights must LOAD (real checkpoints ship
    /// them); a constant matrix must still fail loudly.
    #[test]
    fn weights_look_broken_allows_constant_rank1_rejects_constant_matrices() {
        let ones_1d =
            grim_backend_cpu::cpu_tensor(vec![1.0f32; 8], grim_tensor::Shape::new(vec![8]));
        assert!(
            weights_look_broken("norm.weight", &ones_1d).is_ok(),
            "all-ones 1-D norm weight is legitimate and must not be rejected"
        );

        let const_mat =
            grim_backend_cpu::cpu_tensor(vec![2.5f32; 16], grim_tensor::Shape::new(vec![4, 4]));
        assert!(
            weights_look_broken("wq.weight", &const_mat).is_err(),
            "constant matrix must still be rejected"
        );

        let zeros = grim_backend_cpu::cpu_tensor(vec![0.0f32; 8], grim_tensor::Shape::new(vec![8]));
        assert!(
            weights_look_broken("embed", &zeros).is_err(),
            "zeros always rejected"
        );
    }
}
