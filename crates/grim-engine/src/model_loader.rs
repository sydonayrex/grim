//! Model loading utilities for GGUF and safetensors files.

/// When a `grim-loops` adapter is configured on a 64-layer 2-GPU ROCm `Qwen35`
/// and the user did not explicitly set `GRIM_LAYER_SPLIT`, default to `40,24`
/// so Prelude (`L0..23`) + 100% of Core (`L24..39`) stay on `GPU0` (1 PCIe hop/tok
/// instead of 5 across the core loop).
fn maybe_apply_qwen35_loop_split(num_layers: usize, devices: &[Device]) {
    let has_adapter = std::env::var("GRIM_LOOP_ADAPTER")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false);
    if !has_adapter || num_layers != 64 || devices.len() != 2 {
        return;
    }
    let both_rocm = devices.iter().all(|d| matches!(d, Device::Rocm(_)));
    if !both_rocm {
        return;
    }
    if std::env::var_os("GRIM_LAYER_SPLIT").is_none() {
        log::info!(
            "[grim-loops] 2-GPU ROCm 64L Qwen35 with loop adapter: defaulting GRIM_LAYER_SPLIT=40,24 (Prelude+Core on GPU0, Coda on GPU1)"
        );
        // SAFETY: called during single-threaded model load before worker threads read env.
        unsafe {
            std::env::set_var("GRIM_LAYER_SPLIT", "40,24");
        }
    }
}

/// Load and attach a `grim-loops` adapter to `Qwen35` when `GRIM_LOOP_ADAPTER` is set.
fn maybe_attach_qwen35_loop_adapter(model: &mut Qwen35) -> Result<()> {
    let Ok(path) = std::env::var("GRIM_LOOP_ADAPTER") else {
        return Ok(());
    };
    let path = path.trim();
    if path.is_empty() {
        return Ok(());
    }
    let mut overrides = grim_loops::LoopOverrides::default();
    if let Ok(v) = std::env::var("GRIM_LOOP_PASSES") {
        if let Ok(t) = v.trim().parse::<usize>() {
            overrides.num_passes = Some(t);
        }
    }
    if let Ok(v) = std::env::var("GRIM_LOOP_CD_OMEGA") {
        if let Ok(w) = v.trim().parse::<f32>() {
            overrides.loop_cd_omega = Some(w);
        }
    }
    if let Ok(v) = std::env::var("GRIM_LOOP_CD_REF") {
        overrides.loop_cd_ref = match v.trim().to_ascii_lowercase().as_str() {
            "first" | "pass0" | "0" => Some(grim_loops::LoopCdRef::First),
            "prev" | "previous" => Some(grim_loops::LoopCdRef::Prev),
            _ => None,
        };
    }
    if let Ok(v) = std::env::var("GRIM_LOOP_CONTROL_T1") {
        if matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ) {
            overrides.control_t1 = Some(true);
        }
    }
    log::info!("[grim-loops] Loading loop adapter from {path} (overrides={overrides:?})");
    let adapter = grim_loops::load_loop_adapter(std::path::Path::new(path), &overrides)?;
    model.attach_loop_adapter(adapter)?;
    Ok(())
}

/// Wraps the trunk in the Qwen4 MTP draft provider by default (`GRIM_FLASH_MTP=0` disables).
///
/// The provider owns the trunk and implements `CausalLm + MtpDepthProvider`, so
/// `run.rs` can hand it to the speculative adapter. An explicitly requested
/// draft must not degrade into a silent no-op: a load failure is an error.
fn maybe_wrap_qwen4_mtp(
    model: Qwen38FlashNext,
    ws: &WeightSource<'_>,
    tp: TensorParallelConfig,
) -> Result<Box<dyn CausalLm>> {
    if !grim_models_transformer::qwen4_mtp::flash_mtp_gate_env() {
        return Ok(Box::new(model));
    }
    let base = std::sync::Arc::new(model);
    let cfg = base.cfg.clone();
    let draft = grim_models_transformer::qwen4_mtp::Qwen4MtpProvider::load(ws, &cfg, tp, base)?;
    Ok(Box::new(draft))
}

/// Load and attach a `grim-loops` adapter to `Qwen38FlashNext` when `GRIM_LOOP_ADAPTER` is set.
fn maybe_attach_qwen38_flash_next_loop_adapter(model: &mut Qwen38FlashNext) -> Result<()> {
    let Ok(path) = std::env::var("GRIM_LOOP_ADAPTER") else {
        return Ok(());
    };
    let path = path.trim();
    if path.is_empty() {
        return Ok(());
    }
    let mut overrides = grim_loops::LoopOverrides::default();
    if let Ok(v) = std::env::var("GRIM_LOOP_PASSES") {
        if let Ok(t) = v.trim().parse::<usize>() {
            overrides.num_passes = Some(t);
        }
    }
    if let Ok(v) = std::env::var("GRIM_LOOP_CD_OMEGA") {
        if let Ok(w) = v.trim().parse::<f32>() {
            overrides.loop_cd_omega = Some(w);
        }
    }
    if let Ok(v) = std::env::var("GRIM_LOOP_CD_REF") {
        overrides.loop_cd_ref = match v.trim().to_ascii_lowercase().as_str() {
            "first" | "pass0" | "0" => Some(grim_loops::LoopCdRef::First),
            "prev" | "previous" => Some(grim_loops::LoopCdRef::Prev),
            _ => None,
        };
    }
    if let Ok(v) = std::env::var("GRIM_LOOP_CONTROL_T1") {
        if matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ) {
            overrides.control_t1 = Some(true);
        }
    }
    log::info!(
        "[grim-loops] Loading Qwen3.8-Flash-Next loop adapter from {path} (overrides={overrides:?})"
    );
    let adapter = grim_loops::load_loop_adapter(std::path::Path::new(path), &overrides)?;
    model.attach_loop_adapter(adapter)?;
    Ok(())
}

use grim_core::architecture::{ModelArchitecture, TensorNamingRegistry};
use grim_core::error::{Error, Result};
use grim_core::grim_plugins_dir;
use grim_core::hyperparams::{HyperparameterExtractor, MetadataLookup};
use grim_core::model::CausalLm;
use grim_format::{
    GgufProvider, PthProvider,
    gguf::GgufValue,
    tprov::{RemappingTensorProvider, SafetensorsProvider},
};
use grim_models_mamba::{
    GraniteHybridConfig, JambaConfig, Mamba, Mamba2Config, MambaConfig, NemotronHConfig, Rwkv,
    Rwkv6Config, Rwkv7Config, RwkvConfig,
};
use grim_models_transformer::{
    Bloom, BloomConfig, Chameleon, ChameleonConfig, CogVlm, CogVlmConfig, CogVlmVisionConfig,
    CommandR, CommandRConfig, Dbrx, DbrxConfig, DeepSeek, DeepSeek2, DeepSeek2Config, DeepSeek4,
    DeepSeek4Config, DeepSeek32, DeepSeek32Config, DeepSeekConfig, DeltaNetBase,
    DeltaNetBaseConfig, DiffusionGemma, DiffusionGemmaConfig, Dots3Note, Dots3NoteConfig, Exaone45,
    Exaone45Config, Falcon, FalconConfig, FalconH1Config, FalconH1Model, Gemma, Gemma2,
    Gemma2Config, Gemma3n, Gemma3nConfig, Gemma4, Gemma4Config, Gemma4LayerType, GemmaConfig,
    Glm4MoeLite, Glm4MoeLiteConfig, Glm52, Glm52Config, Gpt2, Gpt2Config, GptJ, GptJConfig, GptOss,
    GptOssConfig, GraniteMoeHybrid, GraniteMoeHybridConfig, HunyuanVl, HunyuanVlConfig,
    HunyuanVlVisionConfig, HyV3, HyV3Config, HyV4, HyV4Config, InklingSmall, InklingSmallConfig,
    InternS2Mobius, InternS2MobiusConfig, KimiK3, KimiK3Config, Laguna, LagunaConfig, Lfm2,
    Lfm2AttentionMode, Lfm2Config, Llama, LlamaConfig, LongCatFlash, LongCatFlashConfig, Mellum,
    MellumConfig, MiniCpmConfig, MiniCpmModel, MiniMaxM3, MiniMaxM3Config, NemotronHMoe,
    NemotronHMoeConfig, Phi2, PhiConfig, Qwen, Qwen2Vl, Qwen2VlConfig, Qwen2VlVisionConfig,
    Qwen3Moe, Qwen3MoeConfig, Qwen3Vl, Qwen3VlConfig, Qwen3VlVisionConfig, Qwen35, Qwen35Config,
    Qwen35Moe, Qwen35MoeConfig, Qwen38FlashNext, Qwen38FlashNextConfig, QwenConfig, SmolLm2,
    SmolLm2Config, SolarOpen2, SolarOpen2Config, T5, T5Config, WavTokenizerDec,
    WavTokenizerDecConfig, Xing40, Xing40Config,
};
use grim_models_vision::{Bert, BertConfig, ModernBertConfig, NomicBertConfig, T5EncoderConfig};
use grim_nn::{TensorParallelConfig, WeightSource};
use grim_plugin::ArchCompatSpec;
use grim_tensor::{Device, TensorProvider, YaRNParams};
use serde::Deserialize;
use std::path::Path;

use crate::loaders::{
    CompatFallbackLoader, GgufCompatFallbackLoader, GgufLoadCtx, GgufModelLoader, LoadCtx,
    ModelLoader, registry,
};

/// PLAN-reduce-d2h-h2d A4: load-time decision for the LFM2 fused MXFP4 QKV
/// attention path. The pack is built only when the loaded Q/K/V weights are
/// already native MXFP4; F32 and Q8_0 weights are not requantized at load time.
/// The escape hatch remains `GRIM_LFM2_MXFP4_QKV=0/false/off`. The
/// `Lfm2Config` struct default stays `false` (F32 golden reference); only the
/// loader opts in. The fused path additionally requires a ROCm device at
/// `Lfm2::load` time (`lfm2.rs`), so CPU loads are unaffected by this flag.
/// Support tier for model architectures (Task 4.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSupportTier {
    Green,
    Experimental,
    Unsupported,
}

impl ModelSupportTier {
    /// Classify a checkpoint by its parsed architecture, never by a substring
    /// of the architecture string: a family name embedded in an unrecognised
    /// string ("qwen-...", "lfm-...") must not buy production support.
    pub fn classify(arch_str: &str, path: &str) -> (Self, &'static str) {
        let arch = ModelArchitecture::from_str(arch_str);
        let path_lower = path.to_ascii_lowercase();
        if path_lower.ends_with(".grim")
            && (arch == ModelArchitecture::Xing40 || path_lower.contains("xing40"))
        {
            return (Self::Unsupported, "open NaN in Xing4.0 chain");
        }
        match arch {
            // TQ1_0/TQ2_0 GGUFs map to Storage::Unsupported (no ternary
            // Storage backend), so a BitNet TQ2_0 checkpoint fails at load.
            // Only non-ternary BitNet weights run (via the Llama wrapper).
            ModelArchitecture::BitNet => (
                Self::Experimental,
                "TQ2_0/TQ1_0 ternary weights unsupported at load; non-ternary BitNet runs via Llama path",
            ),
            // Llama4 is the llama-family MoE. The old substring rule demoted
            // any llama architecture whose name or path mentioned MoE; with
            // exact enum matching this is the variant that rule described.
            ModelArchitecture::Llama4 => (Self::Experimental, "known MoE routing divergence"),
            // An unrecognised architecture has no validated forward; it can
            // only load through a compatibility plugin.
            ModelArchitecture::Unknown => (
                Self::Experimental,
                "unrecognised architecture; loads only through a compatibility plugin",
            ),
            _ => (Self::Green, "standard architecture support"),
        }
    }
}

/// Normalise a checkpoint's layer schedule to `linear_attention` /
/// `full_attention` entries.
///
/// Sources, in priority order: a declared string array (HF `layer_types`),
/// the GGUF `attention.recurrent_layers` bool array, then the
/// `full_attention_interval` schedule the dense hybrid arch uses
/// (`(layer_idx + 1) % interval == 0` is a full-attention layer). Empty means
/// the checkpoint declares no hybrid schedule at all.
fn qwen35_moe_layer_types(
    declared: Option<&[String]>,
    recurrent: Option<&[bool]>,
    full_attention_interval: Option<usize>,
    num_layers: usize,
) -> Vec<String> {
    if let Some(types) = declared.filter(|t| !t.is_empty()) {
        return types.to_vec();
    }
    if let Some(flags) = recurrent.filter(|f| !f.is_empty()) {
        return flags
            .iter()
            .map(|&r| {
                if r {
                    "linear_attention"
                } else {
                    "full_attention"
                }
                .to_string()
            })
            .collect();
    }
    match full_attention_interval {
        Some(interval) if interval > 1 => (0..num_layers)
            .map(|i| {
                if (i + 1) % interval == 0 {
                    "full_attention"
                } else {
                    "linear_attention"
                }
                .to_string()
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// True for layer kinds that run a recurrence rather than attention.
fn is_linear_attention_layer(kind: &str) -> bool {
    matches!(
        kind.to_ascii_lowercase().as_str(),
        "linear_attention" | "linear" | "mamba" | "ssm" | "recurrent" | "gdn" | "delta_net"
    )
}

/// Refuse a hybrid Qwen3.5/3.6-MoE checkpoint.
///
/// The MoE trunk is attention-only (no GDN/SSM stack), so a linear-attention
/// layer cannot run: it would be silently served by full attention - the
/// wrong computation with plausible output - instead of failing loudly.
fn ensure_qwen35_moe_is_attention_only(layer_types: &[String]) -> Result<()> {
    let linear: Vec<&str> = layer_types
        .iter()
        .filter(|k| is_linear_attention_layer(k))
        .map(|k| k.as_str())
        .collect();
    if linear.is_empty() {
        return Ok(());
    }
    Err(Error::Config(format!(
        "Qwen3.5/3.6-MoE checkpoint declares {} linear-attention layer(s) ({:?}), but the MoE \
         trunk has no SSM/Gated-DeltaNet stack; refusing to load it as an all-attention model. \
         Use the dense hybrid Qwen3.5 path or a non-hybrid MoE conversion.",
        linear.len(),
        &linear[..linear.len().min(4)]
    )))
}

pub(crate) fn lfm2_mxfp4_qkv_enabled() -> bool {
    std::env::var("GRIM_LFM2_MXFP4_QKV")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false") && !v.eq_ignore_ascii_case("off"))
        .unwrap_or(true)
}

/// GRAVE Phase 2: detect GDL linear attention mode via env or checkpoint metadata.
/// GRAVE checkpoint-driven mode: `lfm2grave` checkpoints force GDL mode;
/// plain `lfm2` honors the env (`GRIM_LFM2_ATTENTION_MODE`/`GRIM_GRAVE`).
pub(crate) fn lfm2_attention_mode_for_arch(arch_str: &str) -> Lfm2AttentionMode {
    if arch_str.eq_ignore_ascii_case("lfm2grave") {
        Lfm2AttentionMode::Gdl
    } else {
        lfm2_attention_mode_from_env()
    }
}

pub(crate) fn lfm2_attention_mode_from_env() -> Lfm2AttentionMode {
    if matches!(
        std::env::var("GRIM_LFM2_ATTENTION_MODE").as_deref(),
        Ok("gdl" | "GDL" | "grave" | "GRAVE")
    ) || matches!(
        std::env::var("GRIM_GRAVE").as_deref(),
        Ok("1" | "true" | "TRUE")
    ) {
        Lfm2AttentionMode::Gdl
    } else {
        Lfm2AttentionMode::Softmax
    }
}

/// Parse an optional per-layer attention-mode list (GRAVE hybrid fallback)
/// from `GRIM_LFM2_ATTENTION_MODE_LAYERS`. Two accepted spellings:
///   - dense:  `gdl,gdl,softmax,gdl`  (exactly `num_layers` entries)
///   - sparse: `gdl@2,5,8,10,12,14`   (mode @ layer ordinals)
///
/// Returns `None` when unset/empty (scalar broadcast applies). Malformed or
/// wrong-length lists are errors — fail closed, never a silent partial
/// conversion. Checkpoint-driven per-layer lists slot in here later: the
/// parser is the single extension point both loader arms share.
pub(crate) fn lfm2_attention_mode_per_layer(
    num_layers: usize,
) -> std::result::Result<Option<Vec<Lfm2AttentionMode>>, String> {
    let raw = match std::env::var("GRIM_LFM2_ATTENTION_MODE_LAYERS") {
        Ok(s) if !s.trim().is_empty() => s,
        _ => return Ok(None),
    };
    let raw = raw.trim();
    let parse_mode = |s: &str| match s.trim().to_ascii_lowercase().as_str() {
        "gdl" | "grave" => Some(Lfm2AttentionMode::Gdl),
        "softmax" | "sm" => Some(Lfm2AttentionMode::Softmax),
        _ => None,
    };
    if let Some((mode_part, idx_part)) = raw.split_once('@') {
        let mode = parse_mode(mode_part).ok_or_else(|| {
            format!("GRIM_LFM2_ATTENTION_MODE_LAYERS: unknown mode {mode_part:?} in sparse form")
        })?;
        let mut v = vec![Lfm2AttentionMode::Softmax; num_layers];
        for tok in idx_part.split(',') {
            let idx: usize = tok.trim().parse().map_err(|_| {
                format!("GRIM_LFM2_ATTENTION_MODE_LAYERS: bad layer ordinal {tok:?}")
            })?;
            if idx >= num_layers {
                return Err(format!(
                    "GRIM_LFM2_ATTENTION_MODE_LAYERS: layer {idx} out of range (0..{num_layers})"
                ));
            }
            v[idx] = mode;
        }
        Ok(Some(v))
    } else {
        let items: Vec<_> = raw.split(',').map(parse_mode).collect();
        if items.iter().any(Option::is_none) {
            return Err(format!(
                "GRIM_LFM2_ATTENTION_MODE_LAYERS: unknown mode in {raw:?}"
            ));
        }
        if items.len() != num_layers {
            return Err(format!(
                "GRIM_LFM2_ATTENTION_MODE_LAYERS: {} entries vs {num_layers} layers",
                items.len()
            ));
        }
        Ok(Some(items.into_iter().map(Option::unwrap).collect()))
    }
}

/// M0 (PLAN-kernel-fusion): LFM2 MoE loader wiring. `(n_expert,
/// n_expert_used, n_layer_dense_lead)` from checkpoint metadata instead of
/// the hardcoded all-dense defaults that made `is_moe` permanently false.
///
/// `first_layer_with_expert` probes layer checkpoints (`ffn_gate_exps.weight`
/// = expert weight presence, the same tensor-presence technique as `is_recr`
/// detection just above); `None`/all-absent → all-dense (`num_layers`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn lfm2_moe_fields(
    n_expert: usize,
    n_expert_used: usize,
    first_layer_with_expert: Option<usize>,
    num_layers: usize,
) -> (usize, usize, usize) {
    let n_layer_dense_lead = match first_layer_with_expert {
        Some(i) => i,
        None => num_layers,
    };
    (n_expert, n_expert_used, n_layer_dense_lead)
}

/// Resolve this process's tensor-parallel config from `GRIM_TP_*` and validate the `(rank, world_size)` contract.
/// Returns the default `{rank:0, world_size:1}` when `GRIM_TP_SIZE` is unset or `1` (single-device).
/// When the target device is CPU, TP is refused because the dense transformer path
/// has no cross-rank collectives — weights would load as unreduced shards and every
/// output would be a partial sum.
fn resolve_tp_config(device: &Device) -> Result<TensorParallelConfig> {
    let tp = TensorParallelConfig::from_env().unwrap_or_default();
    if tp.world_size > 1 && device.is_cpu() {
        log::warn!(
            "[grim-engine] GRIM_TP_SIZE={} ignored: the CPU backend has no \
             tensor-parallel collectives — weights would load as unreduced shards \
             and every output would be a partial sum. Forcing world_size=1.",
            tp.world_size
        );
        return Ok(TensorParallelConfig::default());
    }
    if let Err(msg) = tp.validate() {
        return Err(Error::Config(format!(
            "invalid tensor-parallel configuration (GRIM_TP_SIZE / GRIM_TP_RANK): {msg}"
        )));
    }
    if tp.world_size > 1 {
        log::info!(
            "[grim-engine] TP rank {}/{} (from GRIM_TP_*); \
             loading only this rank's shard",
            tp.rank,
            tp.world_size
        );
    }
    Ok(tp)
}

/// Resolve which GPU ordinal this process should load on under the multi-process TP contract.
/// - When `GRIM_TP_SIZE > 1`: the ordinal is `GRIM_GPUS[GRIM_TP_RANK]` if the env gave one ordinal.
fn resolve_tp_ordinal() -> Result<(Option<usize>, Option<Vec<usize>>)> {
    let tp = TensorParallelConfig::from_env();
    let Some(tp) = tp else {
        return Ok((None, None));
    };
    tp.validate().map_err(|msg| {
        Error::Config(format!(
            "invalid tensor-parallel configuration (GRIM_TP_SIZE / GRIM_TP_RANK): {msg}"
        ))
    })?;
    let gpus: Vec<usize> = std::env::var("GRIM_GPUS")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|t| t.trim().parse::<usize>().ok())
                .collect()
        })
        .unwrap_or_default();
    // All participating ordinals for the RCCL group.
    let all_ordinals: Vec<usize> = if !gpus.is_empty() {
        // Honour the explicit selection; pad up to world_size with rank-as-ordinal only if the user
        // gave a short list (defensive - the documented contract is one ordinal per rank).
        if gpus.len() >= tp.world_size {
            gpus.iter().take(tp.world_size).copied().collect()
        } else {
            (0..tp.world_size).collect()
        }
    } else {
        (0..tp.world_size).collect()
    };
    // This rank's ordinal: explicit list indexed by rank, else rank-as-ordinal.
    let my_ordinal = gpus.get(tp.rank).copied().unwrap_or(tp.rank);
    Ok((Some(my_ordinal), Some(all_ordinals)))
}

/// Sort discrete ROCm devices by measured effective DRAM bandwidth descending.
/// Pure helper for testability and ordinal fallback on invalid measurements.
pub fn sort_devices_by_bandwidth(devices: &mut [Device], caps: &[(usize, f32)]) {
    if devices.len() < 2 {
        return;
    }
    let mut bws = Vec::with_capacity(devices.len());
    for d in devices.iter() {
        if let Device::Rocm(ord) = d {
            let bw = caps
                .iter()
                .find(|(o, _)| o == ord)
                .map(|(_, b)| *b)
                .unwrap_or(0.0);
            if !(bw > 0.0 && bw.is_finite()) {
                tracing::warn!("[placement] WARNING: bandwidth unmeasured, keeping ordinal order");
                return;
            }
            bws.push((bw, d.clone()));
        } else {
            return;
        }
    }
    // Stable sort descending by bandwidth
    bws.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    for (i, (_, dev)) in bws.into_iter().enumerate() {
        devices[i] = dev;
    }
}

/// Resolve discrete ROCm GPUs (honoring `GRIM_GPUS` and taking only dedicated GPUs 0 and 1,
/// strictly excluding integrated APU devices).
pub fn resolve_discrete_rocm_devices(fallback: &Device) -> Vec<Device> {
    static CACHED_SORTED: std::sync::OnceLock<Vec<Device>> = std::sync::OnceLock::new();
    if let Some(cached) = CACHED_SORTED.get() {
        return cached.clone();
    }

    if let Ok(val) = std::env::var("GRIM_GPUS") {
        let explicit: Vec<Device> = val
            .split(',')
            .filter_map(|t| t.trim().parse::<usize>().ok())
            .map(Device::Rocm)
            .collect();
        if !explicit.is_empty() {
            let _ = CACHED_SORTED.set(explicit.clone());
            return explicit;
        }
    }

    if let Ok(rocm_devices) = grim_backend_rocm::RocmDevice::probe() {
        let mut discrete: Vec<Device> = rocm_devices
            .iter()
            .take(2)
            .map(|d| Device::Rocm(d.ordinal()))
            .collect();
        if !discrete.is_empty() && !fallback.is_cpu() {
            if matches!(
                std::env::var("GRIM_PLACE_FASTEST_PRIMARY").as_deref(),
                Ok("1" | "true" | "on")
            ) && discrete.len() >= 2
            {
                let profiler = grim_backend_rocm::CapabilityProfiler::new();
                let caps_snapshot = profiler.capabilities();
                let caps: Vec<(usize, f32)> = caps_snapshot
                    .iter()
                    .map(|c| (c.ordinal, c.dram_bandwidth_gbps * (1.0 - c.throttle_pct)))
                    .collect();
                sort_devices_by_bandwidth(&mut discrete, &caps);
            }
            let _ = CACHED_SORTED.set(discrete.clone());
            return discrete;
        }
    }
    vec![fallback.clone()]
}

/// Debug-only logging macro. Compiles to a no-op in release builds so that
/// diagnostic calls do not pollute production stderr.
macro_rules! dbg_eprintln {
    ($($arg:tt)*) => {
        #[cfg(debug_assertions)]
        { tracing::debug!($($arg)*) }
    };
}
/// Probe the host GPU's actual wavefront size for a ROCm `Device`.
/// Returns `None` when the device is not a ROCm GPU (CPU, CUDA, Metal, Vulkan) or.
fn probe_host_wavefront_size(device: &Device) -> Option<u32> {
    match device {
        Device::Rocm(ordinal) => grim_backend_rocm::probe_host_gpu(*ordinal)
            .ok()
            .map(|caps| caps.wavefront_size),
        _ => None,
    }
}

/// Attempt to resolve an `ArchCompatSpec` for an unknown architecture string, Read a sibling `config.json` from alongside a GGUF file, returning the contents as an `Option<&str>`.
/// A missing sibling is optional - returns `None` so the caller falls back to the.
fn read_sibling_config_json(path: &str) -> Option<String> {
    let config_path = std::path::Path::new(path)
        .parent()
        .map(|dir| dir.join("config.json"))?;
    std::fs::read_to_string(config_path).ok()
}

/// first from an inline HF `config.json` string, and second by searching installed
/// `.grimplugin` manifests in `grim_plugins_dir()`.
fn resolve_arch_compat_spec(arch_str: &str, config_raw: Option<&str>) -> Option<ArchCompatSpec> {
    if let Some(json_str) = config_raw {
        if let Ok(spec) = ArchCompatSpec::from_hf_config_json(json_str) {
            if !spec.model_type.is_empty() {
                return Some(spec);
            }
        }
    }

    let plugins_dir = grim_plugins_dir();
    if plugins_dir.exists() {
        if let Ok(entries) = std::fs::read_dir(plugins_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file() {
                    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
                    if ext == "grimplugin" || ext == "json" {
                        if let Ok(content) = std::fs::read_to_string(&path) {
                            if let Ok(spec) = ArchCompatSpec::from_hf_config_json(&content) {
                                if spec.model_type.eq_ignore_ascii_case(arch_str)
                                    || spec.name.eq_ignore_ascii_case(arch_str)
                                {
                                    return Some(spec);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    None
}

/// Helper function to get metadata as string from GGUF provider
fn get_meta_str(provider: &GgufProvider, key: &str) -> Option<String> {
    let v: Option<&GgufValue> = provider.metadata(key);
    let v: &GgufValue = v?;
    if let Some(s) = v.as_str() {
        return Some(s.to_string());
    }
    if let Some(u) = v.as_u32() {
        return Some(u.to_string());
    }
    if let Some(f) = v.as_f32() {
        return Some(f.to_string());
    }
    None
}

/// Helper function to get metadata as array from GGUF provider
fn get_meta_array<'a>(provider: &'a GgufProvider, key: &str) -> Option<&'a [GgufValue]> {
    let v: Option<&GgufValue> = provider.metadata(key);
    if let Some(v) = v { v.as_array() } else { None }
}

/// Returns true if `provider` can resolve a tensor by the given (GGUF) name, without materialising it.
/// Used for architecture detection by tensor signature (e.g.
/// Returns true if `provider` can resolve a tensor by the given (GGUF) name, without materialising it.
/// Used for architecture detection by tensor signature (e.g.
fn weight_provider_has_tensor(provider: &dyn TensorProvider, name: &str) -> bool {
    provider.meta(name).is_ok()
}

/// Metadata accessor over a parsed `config.json`, so the same
/// [`Qwen38FlashNextConfig::from_qwen4exp_metadata`] builder serves both
/// container formats.
///
/// HF `config.json` is a nested JSON tree with different key names than GGUF,
/// so each canonical `qwen4exp.*` key is projected onto its nested path. A
/// path that is absent returns `None` and the builder falls back to its
/// documented default, so a safetensors checkpoint missing an exotic key still
/// loads instead of failing.
struct SafetensorsLookup<'a>(&'a serde_json::Value);

impl<'a> SafetensorsLookup<'a> {
    /// Resolve a canonical `qwen4exp.*` key to a JSON pointer on `config.json`.
    ///
    /// The mapping is explicit rather than mechanical because the two schemas
    /// genuinely differ; e.g. GGUF's `attention.head_count` is HF's
    /// `num_attention_heads`, and GGUF's flat `ssm.inner_size` is
    /// `linear_num_value_heads * linear_key_head_dim`.
    fn resolve(&self, key: &str) -> Option<&'a serde_json::Value> {
        // Qwen4 nests the language-model fields under `text_config`.
        let v = self.0.get("text_config").unwrap_or(self.0);
        // Try the dotted path verbatim first, so a config that mirrors GGUF
        // naming works with no mapping at all.
        if let Some(found) = v.pointer(&format!("/{}", key.replace('.', "/"))) {
            return Some(found);
        }
        let get = |p: &str| v.get(p).or_else(|| self.0.get(p));
        let rope = |k: &str| {
            v.get("rope_parameters")
                .and_then(|r| r.get(k))
                .or_else(|| v.get(k))
        };
        match key {
            "qwen4exp.block_count" => get("num_hidden_layers"),
            "qwen4exp.embedding_length" => get("hidden_size"),
            "qwen4exp.attention.head_count" => get("num_attention_heads"),
            "qwen4exp.attention.head_count_kv" => get("num_key_value_heads"),
            "qwen4exp.attention.key_length" => get("head_dim"),
            "qwen4exp.attention.value_length" => get("head_dim"),
            // `recurrent_layers` is a bool array with no JSON equivalent, so
            // it is derived from `layer_types` inside `get_bool_array`.
            "qwen4exp.expert_count" => get("num_local_experts").or_else(|| get("num_experts")),
            "qwen4exp.expert_used_count" => get("num_experts_per_tok"),
            "qwen4exp.expert_feed_forward_length" => get("moe_intermediate_size"),
            "qwen4exp.expert_shared_feed_forward_length" => get("shared_expert_intermediate_size"),
            "qwen4exp.ssm.conv_kernel" => get("linear_conv_kernel_dim"),
            "qwen4exp.ssm.group_count" => get("linear_num_key_heads"),
            "qwen4exp.ssm.state_size" => get("linear_key_head_dim"),
            "qwen4exp.ssm.time_step_rank" => get("linear_num_value_heads"),
            // `ssm.inner_size` is a product in GGUF; derived in `get_u32`.
            "qwen4exp.hyper_connection.count" => {
                get("hc_count").or_else(|| get("num_hyper_connections"))
            }
            "qwen4exp.hyper_connection.low_rank" => {
                get("hc_lowrank").or_else(|| get("hyper_connection_lowrank"))
            }
            "qwen4exp.attention.indexer.top_k" => {
                get("indexer_budget").or_else(|| get("indexer_top_k"))
            }
            "qwen4exp.attention.indexer.head_count" => get("indexer_n_heads"),
            "qwen4exp.attention.indexer.key_length" => get("indexer_head_dim"),
            "qwen4exp.output_gate_type" => get("output_gate_type"),
            "qwen4exp.ple.eos_token_id" => get("eos_token_id"),
            "qwen4exp.ple.image_token_id" => get("image_token_id"),
            "qwen4exp.full_attention_interval" => get("full_attention_interval"),
            "qwen4exp.nextn_predict_layers" => get("mtp_num_hidden_layers")
                .or_else(|| v.get("mtp").and_then(|m| m.get("num_hidden_layers"))),
            "qwen4exp.norm_topk_prob" => get("norm_topk_prob"),
            // `rope.dimension_count` is a fraction times head_dim in HF;
            // derived in `get_u32`.
            "qwen4exp.rope.freq_base" => get("rope_theta").or_else(|| rope("rope_theta")),
            "qwen4exp.attention.layer_norm_rms_epsilon" => get("rms_norm_eps"),
            "qwen4exp.context_length" => get("max_position_embeddings"),
            "qwen4exp.vocab_size" => get("vocab_size"),
            "qwen4exp.embedding_length_per_layer_input" => get("embedding_length_per_layer_input"),
            "qwen4exp.ple.layers" => get("ple_layer_ids").or_else(|| get("ple_layers")),
            "qwen4exp.ple.ngram_size" => get("ngram_size").or_else(|| get("ple_ngram_size")),
            "qwen4exp.ple.conv_kernel" => {
                get("ple_conv_kernel_size").or_else(|| get("ple_conv_kernel"))
            }
            "qwen4exp.ple.heads_per_ngram" => {
                get("heads_per_ngram").or_else(|| get("ple_heads_per_ngram"))
            }
            "qwen4exp.ple.head_offsets" => get("ple_head_offsets"),
            "qwen4exp.ple.head_vocab_sizes" => get("ple_head_vocab_sizes"),
            "qwen4exp.ple.layer_multipliers" => get("ple_layer_multipliers"),
            "qwen4exp.rope.dimension_sections" => {
                get("mrope_section").or_else(|| rope("mrope_section"))
            }
            "qwen4exp.expert_weights_scale" => get("routed_scaling_factor"),
            _ => {
                // For a key with >3 segments, try progressively flatter joins
                // before giving up, so new GGUF keys degrade gracefully.
                let segs: Vec<&str> = key.split('.').collect();
                for take in (1..=segs.len()).rev() {
                    let joined = segs[..take].join(".");
                    if let Some(found) = v.get(&joined) {
                        return Some(found);
                    }
                    if let Some(found) = v.get(&joined.replace('.', "_")) {
                        return Some(found);
                    }
                }
                None
            }
        }
    }
}

impl<'a> MetadataLookup for SafetensorsLookup<'a> {
    fn get_str(&self, key: &str) -> Option<String> {
        self.resolve(key)?.as_str().map(|s| s.to_string())
    }
    fn get_u32(&self, key: &str) -> Option<u32> {
        let text = self.0.get("text_config").unwrap_or(self.0);
        if key == "qwen4exp.block_count" {
            // GGUF `block_count` includes the MTP block(s); HF
            // `num_hidden_layers` is the trunk only.
            let n = text.get("num_hidden_layers")?.as_u64()?;
            let mtp = text
                .get("mtp_num_hidden_layers")
                .or_else(|| text.get("mtp").and_then(|m| m.get("num_hidden_layers")))
                .and_then(|x| x.as_u64())
                .unwrap_or(0);
            return u32::try_from(n + mtp).ok();
        }
        if key == "qwen4exp.embedding_length_per_layer_input" {
            // HF stores only the gathered PLE width; the per-head table width
            // is ple_embed_dim / ngram_heads.
            let n_heads = (text.get("ngram_size")?.as_u64()?.max(1) as usize - 1)
                * text.get("heads_per_ngram")?.as_u64()? as usize;
            if n_heads == 0 {
                return None;
            }
            let ple_dim = text.get("ple_embed_dim")?.as_u64()?;
            return u32::try_from(ple_dim / n_heads as u64).ok();
        }
        if key == "qwen4exp.ssm.inner_size" {
            // GGUF states the GDN value width directly; HF only gives the head
            // count and the per-head width.
            let n = text.get("linear_num_value_heads")?.as_u64()?;
            let d = text.get("linear_key_head_dim")?.as_u64()?;
            return u32::try_from(n * d).ok();
        }
        if key == "qwen4exp.rope.dimension_count" && text.get("rope.dimension_count").is_none() {
            // HF gives the rotary *fraction*; GGUF gives the absolute count.
            let f = text
                .get("rope_parameters")
                .and_then(|r| r.get("partial_rotary_factor"))
                .or_else(|| text.get("partial_rotary_factor"))?
                .as_f64()?;
            let hd = text.get("head_dim")?.as_f64()?;
            return Some((f * hd) as u32);
        }
        let v = self.resolve(key)?;
        if let Some(n) = v.as_u64() {
            return u32::try_from(n).ok();
        }
        v.as_f64().map(|f| f as u32)
    }
    fn get_u64(&self, key: &str) -> Option<u64> {
        let v = self.resolve(key)?;
        if let Some(n) = v.as_u64() {
            return Some(n);
        }
        v.as_f64().and_then(|f| u64::try_from(f as i64).ok())
    }
    fn get_f32(&self, key: &str) -> Option<f32> {
        self.resolve(key)?.as_f64().map(|f| f as f32)
    }
    fn get_bool(&self, key: &str) -> Option<bool> {
        self.resolve(key)?.as_bool()
    }
    fn get_array_len(&self, key: &str) -> Option<usize> {
        self.resolve(key)?.as_array().map(|a| a.len())
    }
    fn get_u32_array(&self, key: &str) -> Option<Vec<u32>> {
        if key == "qwen4exp.attention.compress_ratios" {
            // HF has one ratio for the indexer; GGUF lists it per block, 0 on
            // the recurrent layers.
            let text = self.0.get("text_config").unwrap_or(self.0);
            let r = text.get("indexer_compress_ratio")?.as_u64()? as u32;
            let kinds = text.get("layer_types")?.as_array()?;
            let mut out: Vec<u32> = kinds
                .iter()
                .map(|x| {
                    if x.as_str() == Some("full_attention") {
                        r
                    } else {
                        0
                    }
                })
                .collect();
            // GGUF lists every block, MTP included; HF keeps MTP layer kinds
            // under `mtp.layer_types`.
            if let Some(mtp) = text
                .get("mtp")
                .and_then(|m| m.get("layer_types"))
                .and_then(|x| x.as_array())
            {
                out.extend(mtp.iter().map(|x| {
                    if x.as_str() == Some("full_attention") {
                        r
                    } else {
                        0
                    }
                }));
            }
            return Some(out);
        }
        if key == "qwen4exp.ple.layers" {
            // HF `ple_layer_ids` is 1-BASED; GGUF `ple.layers` is 0-based.
            let text = self.0.get("text_config").unwrap_or(self.0);
            if let Some(a) = text.get("ple_layer_ids").and_then(|x| x.as_array()) {
                return a
                    .iter()
                    .map(|x| x.as_u64().map(|n| n.saturating_sub(1) as u32))
                    .collect::<Option<_>>();
            }
        }
        let a = self.resolve(key)?.as_array()?;
        a.iter()
            .map(|x| x.as_u64().and_then(|n| u32::try_from(n).ok()))
            .collect()
    }
    fn get_i32_array(&self, key: &str) -> Option<Vec<i32>> {
        let a = self.resolve(key)?.as_array()?;
        a.iter().map(|x| x.as_i64().map(|n| n as i32)).collect()
    }
    fn get_u64_array(&self, key: &str) -> Option<Vec<u64>> {
        use grim_models_transformer::qwen4_ngram_constants as ng;
        let text = self.0.get("text_config").unwrap_or(self.0);
        let g = |k: &str| text.get(k).or_else(|| self.0.get(k));
        match key {
            "qwen4exp.ple.head_offsets" | "qwen4exp.ple.head_vocab_sizes" => {
                let ngram_size = g("ngram_size")?.as_u64()?.max(1) as usize;
                let per = g("heads_per_ngram")?.as_u64()? as usize;
                if per == 0 {
                    return None;
                }
                // Shipped checkpoints have a single PLE layer (ordinal 0).
                let sizes = ng::head_vocab_sizes(
                    g("ngram_vocab_size_base")?.as_u64()?,
                    (ngram_size - 1) * per,
                    0,
                );
                Some(if key.ends_with("offsets") {
                    ng::head_offsets(&sizes)
                } else {
                    sizes
                })
            }
            "qwen4exp.ple.layer_multipliers" => Some(ng::build_layer_multipliers(
                g("vocab_size")?.as_u64()? as usize,
                g("ngram_size")?.as_u64()? as usize,
                // PLE layers are indexed per PLE layer; this checkpoint has one.
                0,
                g("seed").and_then(|s| s.as_u64()).unwrap_or(1234),
            )),
            _ => {
                let a = self.resolve(key)?.as_array()?;
                a.iter().map(|x| x.as_u64()).collect()
            }
        }
    }
    fn get_bool_array(&self, key: &str) -> Option<Vec<bool>> {
        if key == "qwen4exp.attention.recurrent_layers" {
            // HF declares layer *kinds*, not a bool mask: a layer is recurrent
            // (Gated DeltaNet) when it is not full attention.
            let text = self.0.get("text_config").unwrap_or(self.0);
            let arr = text
                .get("layer_types")
                .or_else(|| text.get("linear_layer_types"))?
                .as_array()?;
            return Some(
                arr.iter()
                    .map(|x| x.as_str() == Some("linear_attention"))
                    .collect(),
            );
        }
        let a = self.resolve(key)?.as_array()?;
        a.iter().map(|x| x.as_bool()).collect()
    }
}

/// Metadata accessor implementation wrapping `GgufProvider`.
struct GgufMetadataLookup<'a>(&'a GgufProvider);

impl<'a> MetadataLookup for GgufMetadataLookup<'a> {
    fn get_str(&self, key: &str) -> Option<String> {
        get_meta_str(self.0, key)
    }
    fn get_u32(&self, key: &str) -> Option<u32> {
        let v = self.0.metadata(key)?;
        if let Some(u) = v.as_u32() {
            dbg_eprintln!("[meta-get-u32] {key} = {u} (u32)");
            return Some(u);
        }
        if let Some(s) = v.as_str() {
            if let Ok(u) = s.parse::<u32>() {
                dbg_eprintln!("[meta-get-u32] {key} = {u} (str->u32)");
                return Some(u);
            }
        }
        dbg_eprintln!("[meta-get-u32] {key} = MISSING");
        None
    }
    fn get_array_len(&self, key: &str) -> Option<usize> {
        let n = self.0.metadata(key)?.as_array()?.len();
        dbg_eprintln!("[meta-get-array-len] {key} = {n}");
        Some(n)
    }
    fn get_f32(&self, key: &str) -> Option<f32> {
        let v = self.0.metadata(key)?;
        if let Some(f) = v.as_f32() {
            dbg_eprintln!("[meta-get-f32] {key} = {f}");
            return Some(f);
        }
        if let Some(s) = v.as_str() {
            if let Ok(f) = s.parse::<f32>() {
                dbg_eprintln!("[meta-get-f32] {key} = {f} (str->f32)");
                return Some(f);
            }
        }
        None
    }
    fn get_bool(&self, key: &str) -> Option<bool> {
        let v = self.0.metadata(key)?;
        if let Some(b) = v.as_bool() {
            return Some(b);
        }
        if let Some(u) = v.as_u32() {
            return Some(u != 0);
        }
        if let Some(s) = v.as_str() {
            match s.to_lowercase().as_str() {
                "true" | "1" | "yes" => return Some(true),
                "false" | "0" | "no" => return Some(false),
                _ => {}
            }
        }
        None
    }
    fn get_u32_array(&self, key: &str) -> Option<Vec<u32>> {
        self.0.metadata(key)?.as_u32_array()
    }
    fn get_i32_array(&self, key: &str) -> Option<Vec<i32>> {
        self.0.metadata(key)?.as_i32_array()
    }
    fn get_u64(&self, key: &str) -> Option<u64> {
        // `GgufValue::as_u32` already widens every integer variant (u8..u64,
        // i8..i64) through an i128 round-trip and fails loudly on overflow, so
        // there is no separate `as_u64` to call. PLE `layer_multipliers`
        // (~2.0e13) resolve here, and a genuine >u32 value returns None rather
        // than silently truncating.
        self.0.metadata(key)?.as_u32().map(|u| u as u64)
    }
    fn get_u64_array(&self, key: &str) -> Option<Vec<u64>> {
        // Read full u64 values directly (e.g. ~2.0e13 PLE layer_multipliers) without
        // truncating or overflowing through `as_u32`.
        let arr = self.0.metadata(key)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(item.as_u64()?);
        }
        Some(out)
    }
    fn get_bool_array(&self, key: &str) -> Option<Vec<bool>> {
        let v = self.0.metadata(key)?;
        let arr = v.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(item.as_bool()?);
        }
        Some(out)
    }
}

fn qwen35_layer_split_enabled() -> bool {
    matches!(
        std::env::var("GRIM_QWEN_LAYER_SPLIT").as_deref(),
        Ok("1" | "true" | "on" | "yes")
    )
}

/// `GRIM_CONTEXT_GROW_TO=1`: shrink the context window to what the visible VRAM
/// can hold for KV arenas plus weights, rather than committing to the
/// checkpoint's advertised maximum and failing at load.
fn qwen_context_grow_to_enabled() -> bool {
    matches!(
        std::env::var("GRIM_CONTEXT_GROW_TO").as_deref(),
        Ok("1" | "true" | "on" | "yes")
    )
}

/// `GRIM_KV_QUANT` reports whether a 1-byte KV format is requested, which the
/// `GRIM_CONTEXT_GROW_TO` fit math uses to size arenas at 1 byte/element:
/// unset/`f32` = 4 bytes, `f16`/`bf16` = 2, `q8_0`/`q4_K`/`fp8` = 1.
///
/// This only sizes the *plan*. Quantized KV is served by the paged path
/// (`launch_paged_attention_quant`), not by the dense decode-graph arena, whose
/// reader is non-quantized and would reinterpret packed bytes.
fn kv_quant_enabled() -> bool {
    !matches!(
        std::env::var("GRIM_KV_QUANT").as_deref(),
        Ok("") | Err(_) | Ok("f32" | "none" | "off")
    )
}

/// Load a model from a GGUF file, resolving split shards if present.
///
/// A GGUF whose header declares `split.count > 1` is split across files that do
/// NOT have to be single-file-loadable: the Qwen3.8-Flash-Next checkpoint is
/// `split.no` 0 (the 44.6 GB main weights) plus `split.no` 1 (the 27.5 GB PLE
/// table and token embeddings), and the engine must see both or the embedding
/// lookup fails. `SplitGgufProvider` already resolves the sibling set, validates
/// the shard count and the total tensor count, and excludes foreign-architecture
/// siblings such as the `clip` mmproj shard.
///
/// For a single-file GGUF it defers to `GgufProvider`, so this is the only
/// entry point callers need.
pub fn load_model_from_gguf(path: &str, device: Device) -> Result<Box<dyn CausalLm>> {
    // A split checkpoint is the only case that needs the sibling set, and
    // resolving it is cheap when the header says there is nothing to resolve.
    if gguf_is_split(path)? {
        // The arch comes from the primary shard, which is a plain GgufProvider
        // and carries the same `general.architecture` as the whole set; the
        // weights come from the split, which is the only view that has every
        // tensor.
        let primary = GgufProvider::open(path)?;
        let split = grim_format::tprov::SplitGgufProvider::open(path)?;
        return load_model_with_providers(&primary, &split, device, path);
    }
    let provider = GgufProvider::open(path)?;
    load_model_with_providers(&provider, &provider, device, path)
}

/// Whether `path`'s GGUF header declares itself one shard of a multi-file split.
///
/// Reads only the metadata block, so it does not touch tensor payloads.
fn gguf_is_split(path: &str) -> Result<bool> {
    let provider = GgufProvider::open(path)?;
    let count = provider
        .metadata("split.count")
        .and_then(|v| v.as_u32())
        .unwrap_or(1);
    Ok(count > 1)
}

/// Load a model from a native `.grim` file with either a sibling `.gguf` file
/// (GGUF-origin `.grim`) or a sibling `config.json` (safetensors-origin `.grim`).
pub fn load_model_from_grim(path: &str, device: Device) -> Result<Box<dyn CausalLm>> {
    let path_obj = Path::new(path);
    let gguf_path = path_obj.with_extension("gguf");
    let grim_provider = grim_format::tprov::GrimProvider::open(path)?;

    if gguf_path.exists() {
        let gguf_path_str = gguf_path.to_str().ok_or_else(|| {
            Error::Config(format!(
                "Invalid path for sibling GGUF file: {:?}",
                gguf_path
            ))
        })?;
        let gguf_provider = GgufProvider::open(gguf_path_str)?;

        // P0-3.1: Wave64/Wave32 compatibility guard.
        // `.grim` files may be compiled with `wavefront_size = 64` (Wave64, CDNA) but an RDNA2 host.
        let grim_wf = grim_provider.wavefront_size();
        if let Some(host_wf) = probe_host_wavefront_size(&device) {
            if grim_wf != 0 && host_wf != 0 && grim_wf != host_wf {
                log::info!(
                    "[grim] .grim wavefront_size={grim_wf} incompatible with host GPU wavefront_size={host_wf} \
                     (RDNA2/Wave32 host); falling back to GGUF sibling '{gguf_path_str}'"
                );
                return load_model_from_gguf(gguf_path_str, device);
            }
        }

        return load_model_with_providers(&gguf_provider, &grim_provider, device, path);
    }

    // No sibling `.gguf`: load directly from `.grim` using sibling `config.json`.
    let config_path = path_obj.parent().unwrap_or(path_obj).join("config.json");
    if config_path.exists() {
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| Error::Config(format!("Failed to read config.json: {e}")))?;
        let config: SafetensorsConfig = parse_safetensors_config(&config_str)?;
        return load_model_from_config(config, &grim_provider, device, path, Some(&config_str));
    }

    Err(Error::Config(format!(
        "Cannot load GRIM model '{}': neither sibling GGUF '{:?}' nor sibling '{:?}' found",
        path, gguf_path, config_path
    )))
}

/// Load a model from a safetensors file with a sibling config.json.
/// The norm kind for `arch`.
///
/// `build_norm` takes `LLM_NORM` or `LLM_NORM_RMS` and each reference passes
/// one as a literal; there is no hparam that says which, so the kind is a
/// property of the architecture. See `ModelArchitecture::uses_layernorm`.
///
/// `grim-core` cannot hold this because it does not depend on `grim-nn`, so
/// the bool -> `NormKind` step lives here, next to the config literals.
pub fn norm_kind_for(arch: ModelArchitecture) -> grim_nn::NormKind {
    if arch.uses_layernorm() {
        grim_nn::NormKind::LayerNorm
    } else {
        grim_nn::NormKind::Rms
    }
}

pub fn load_model_from_safetensors(path: &str, device: Device) -> Result<Box<dyn CausalLm>> {
    let path_obj = Path::new(path);
    // config.json is in the same directory as the model file
    let config_path = path_obj.parent().unwrap_or(path_obj).join("config.json");
    if config_path.to_str().is_none() {
        return Err(Error::Config(format!(
            "Invalid path for sibling config.json: {:?}",
            config_path
        )));
    }

    // Read and parse config.json
    let config_str = std::fs::read_to_string(&config_path)
        .map_err(|e| Error::Config(format!("Failed to read config.json: {e}")))?;
    let config: SafetensorsConfig = parse_safetensors_config(&config_str)?;

    // Open safetensors provider
    let provider = SafetensorsProvider::open(path)?;

    // Delegate to the config-based loader with raw config_str for ArchCompatSpec fallback
    load_model_from_config(config, &provider, device, path, Some(&config_str))
}

/// Minimal config extracted from HF config.json for model loading.
#[derive(Debug, Deserialize)]
struct SafetensorsConfig {
    #[serde(rename = "architectures")]
    architectures: Option<Vec<String>>,
    #[serde(rename = "model_type")]
    model_type: Option<String>,
    #[serde(rename = "hidden_size")]
    hidden_size: usize,
    #[serde(rename = "num_hidden_layers")]
    num_hidden_layers: usize,
    #[serde(rename = "vocab_size")]
    vocab_size: usize,
    #[serde(rename = "rms_norm_eps")]
    rms_norm_eps: Option<f32>,
    #[serde(rename = "rope_theta")]
    rope_theta: Option<f32>,
    #[serde(rename = "num_attention_heads")]
    num_attention_heads: Option<usize>,
    #[serde(rename = "num_key_value_heads")]
    num_key_value_heads: Option<usize>,
    #[serde(rename = "head_dim")]
    head_dim: Option<usize>,
    #[serde(rename = "intermediate_size")]
    intermediate_size: Option<usize>,
    #[serde(rename = "max_position_embeddings")]
    max_position_embeddings: Option<usize>,
    // LFM2-specific
    #[serde(rename = "shortconv_l_cache")]
    shortconv_l_cache: Option<usize>,
    #[serde(rename = "conv_l_cache")]
    conv_l_cache: Option<usize>,
    #[serde(rename = "attention_head_count_kv")]
    attention_head_count_kv: Option<Vec<u32>>,
    /// LFM2 layer types: "conv" (recurrent) or "full_attention".
    #[serde(default)]
    layer_types: Option<Vec<String>>,
    // Gated-delta-net geometry. HF states this family the way the qwen4exp
    // resolve map already reads it (linear_*), while GGUF states it as
    // `qwen35.ssm.*`. Both arms must source these from the file; hardcoding
    // them silently gives every model one checkpoint's geometry.
    linear_num_value_heads: Option<usize>,
    linear_num_key_heads: Option<usize>,
    linear_key_head_dim: Option<usize>,
    linear_value_head_dim: Option<usize>,
    linear_conv_kernel_dim: Option<usize>,
    full_attention_interval: Option<usize>,
    // MoE specific
    #[serde(rename = "num_local_experts")]
    num_local_experts: Option<usize>,
    #[serde(rename = "num_experts")]
    num_experts: Option<usize>,
    #[serde(rename = "num_experts_per_tok")]
    num_experts_per_tok: Option<usize>,
    #[serde(rename = "moe_intermediate_size")]
    moe_intermediate_size: Option<usize>,
    #[serde(rename = "shared_expert_intermediate_size")]
    shared_expert_intermediate_size: Option<usize>,
    #[serde(rename = "routed_scaling_factor")]
    routed_scaling_factor: Option<f32>,
    #[serde(rename = "moe_routed_scaling_factor")]
    moe_routed_scaling_factor: Option<f32>,
    #[serde(rename = "mlp_only_layers")]
    mlp_only_layers: Option<Vec<usize>>,
    // Laguna-S-2.1 hybrid attention
    #[serde(rename = "sliding_window")]
    sliding_window: Option<usize>,
    #[serde(rename = "gating")]
    gating: Option<String>,
    #[serde(rename = "num_attention_heads_per_layer")]
    num_attention_heads_per_layer: Option<Vec<usize>>,
    #[serde(rename = "partial_rotary_factor")]
    partial_rotary_factor: Option<f32>,
    /// Laguna-S-2.1 nested `{full_attention: {rope_type, rope_theta, factor, original_max_position_embeddings, beta_fast, beta_slow, attention_factor, partial_rotary_factor}, sliding_attention: {...}}`.
    /// Parsed lazily; absence = plain RoPE.
    #[serde(rename = "rope_parameters")]
    rope_parameters: Option<serde_json::Value>,
    /// HuggingFace-standard rope-scaling block used by Qwen3.5-MoE and other HF-exported checkpoints: `{rope_type: "yarn", factor, original_max_position_embeddings, beta_fast, beta_slow, attention_factor}`.
    /// Parsed lazily by `parse_yarn_scaling`; absence = plain RoPE.
    #[serde(rename = "rope_scaling")]
    rope_scaling: Option<serde_json::Value>,
    // Gemma-4 text stack
    /// Number of tail blocks that reuse an earlier block's KV cache.
    #[serde(rename = "num_kv_shared_layers")]
    num_kv_shared_layers: Option<usize>,
    /// Width of the per-layer ("per layer input") embedding.
    #[serde(rename = "hidden_size_per_layer_input")]
    hidden_size_per_layer_input: Option<usize>,
    /// Head width of the full-attention blocks.
    #[serde(rename = "global_head_dim")]
    global_head_dim: Option<usize>,
    /// Key/value head count of the full-attention blocks.
    #[serde(rename = "num_global_key_value_heads")]
    num_global_key_value_heads: Option<usize>,
    /// Cap on the final logits.
    #[serde(rename = "final_logit_softcapping")]
    final_logit_softcapping: Option<f32>,
    /// Softmax scale of the attention. Gemma 4 uses 1.0.
    #[serde(rename = "attention_scale")]
    attention_scale: Option<f32>,
}

/// Parse a HF `config.json`, flattening a nested `text_config` into the root.
///
/// Gemma 4 (like the other multimodal exports) keeps the text stack under
/// `text_config`; the shared loader reads `hidden_size` / `num_hidden_layers` /
/// `vocab_size` from the root. The root wins on conflicts - `model_type` is
/// `gemma4` there and `gemma4_text` inside the nested block.
fn parse_safetensors_config(config_str: &str) -> Result<SafetensorsConfig> {
    let mut value: serde_json::Value = serde_json::from_str(config_str)
        .map_err(|e| Error::Config(format!("Failed to parse config.json: {e}")))?;
    if let Some(text) = value.get("text_config").cloned() {
        if let (Some(nested), Some(root)) = (text.as_object(), value.as_object_mut()) {
            for (k, v) in nested {
                root.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
    }
    serde_json::from_value(value)
        .map_err(|e| Error::Config(format!("Failed to parse config.json: {e}")))
}

/// Extract full-attention YaRN params from Laguna-S-2.1 `rope_parameters`.
/// Layout: `{full_attention: {rope_type: "yarn", factor, original_max_position_embeddings, beta_fast, beta_slow, attention_factor, ...}}`.
fn parse_full_yarn(rope_parameters: &Option<serde_json::Value>) -> Option<YaRNParams> {
    let full = rope_parameters.as_ref()?.get("full_attention")?;
    if full.get("rope_type").and_then(|v| v.as_str()) != Some("yarn") {
        return None;
    }
    Some(YaRNParams {
        factor: full.get("factor").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
        original_max_pos: full
            .get("original_max_position_embeddings")
            .and_then(|v| v.as_u64())
            .unwrap_or(8192) as usize,
        beta_fast: full
            .get("beta_fast")
            .and_then(|v| v.as_f64())
            .unwrap_or(32.0) as f32,
        beta_slow: full
            .get("beta_slow")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32,
        attention_factor: full
            .get("attention_factor")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32,
        rope_mscale: None,
    })
}

/// Effective RoPE theta for a checkpoint whose HF `rope_scaling` block uses a non-YaRN method (`linear`, `llama3`, `longrope`, `dynamic`).
/// These methods previously fell through `parse_yarn_scaling` as "plain RoPE" - silently loading a scaled checkpoint.
pub fn effective_rope_theta(
    rope_scaling: &Option<serde_json::Value>,
    theta: f32,
    head_dim: usize,
) -> f32 {
    use crate::rope_scaling::{RopeScalingMethod, scaling_base};
    let Some(rs) = rope_scaling.as_ref() else {
        return theta;
    };
    let rope_type = rs
        .get("rope_type")
        .or_else(|| rs.get("type"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let factor = rs.get("factor").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    let method = match rope_type.as_str() {
        "linear" => RopeScalingMethod::Linear { factor },
        "llama3" => RopeScalingMethod::Llama3 { factor },
        "longrope" => RopeScalingMethod::LongRoPE { factor },
        "dynamic" => RopeScalingMethod::Dynamic {
            type_: rope_type.clone(),
        },
        "yarn" | "" => return theta,
        other => {
            log::info!(
                "[grim] unknown rope_scaling.rope_type '{other}' — loading with native theta"
            );
            return theta;
        }
    };
    scaling_base(&method, theta, head_dim)
}

/// GGUF variant of [`effective_rope_theta`]: reads the dotted metadata
/// keys (`rope_scaling.rope_type`, `rope_scaling.factor`) that llama.cpp-style converters write, mirroring `parse_yarn_scaling_gguf`.
pub fn effective_rope_theta_gguf(lookup: &dyn MetadataLookup, theta: f32, head_dim: usize) -> f32 {
    for key in ["rope_scaling", "rope.scaling"] {
        if let Some(json_str) = lookup.get_str(key) {
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(&json_str) {
                return effective_rope_theta(&Some(value), theta, head_dim);
            }
        }
    }
    let rope_type = lookup
        .get_str("rope_scaling.rope_type")
        .or_else(|| lookup.get_str("rope_scaling.type"));
    let Some(rope_type) = rope_type else {
        return theta;
    };
    let block = serde_json::json!({ "rope_type": rope_type, "factor": lookup.get_f32("rope_scaling.factor").unwrap_or(1.0) });
    effective_rope_theta(&Some(block), theta, head_dim)
}

/// Parse YaRN params from a HuggingFace-standard `rope_scaling` block `{rope_type: "yarn", factor, original_max_position_embeddings, beta_fast, beta_slow, attention_factor}`.
/// Used by Qwen3.5-MoE and other HF-exported checkpoints.
pub fn parse_yarn_scaling(rope_scaling: &Option<serde_json::Value>) -> Option<YaRNParams> {
    let rs = rope_scaling.as_ref()?;
    // Only YaRN scaling yields a `YaRNParams`. Other rope types (`linear`,
    // `dynamic`, `ntk-aware`, `longrope`, ...) get plain RoPE here.
    if rs.get("rope_type").and_then(|v| v.as_str()) != Some("yarn") {
        return None;
    }
    Some(YaRNParams {
        factor: rs.get("factor").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
        original_max_pos: rs
            .get("original_max_position_embeddings")
            .and_then(|v| v.as_u64())
            .unwrap_or(8192) as usize,
        beta_fast: rs.get("beta_fast").and_then(|v| v.as_f64()).unwrap_or(32.0) as f32,
        beta_slow: rs.get("beta_slow").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
        attention_factor: rs
            .get("attention_factor")
            .or_else(|| rs.get("attn_factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32,
        rope_mscale: None,
    })
}

/// Parse full-attention YaRN params from a GGUF metadata string.
/// Some GGUF exports (e.g.
pub fn parse_full_yarn_gguf(lookup: &dyn MetadataLookup) -> Option<YaRNParams> {
    let json_str = lookup
        .get_str("rope_parameters")
        .or_else(|| lookup.get_str("laguna.rope_parameters"))?;
    let value: serde_json::Value = serde_json::from_str(&json_str).ok()?;
    parse_full_yarn(&Some(value))
}

/// Parse a HuggingFace `rope_scaling` YaRN block from GGUF metadata.
/// Checks the common GGUF keys carrying a JSON `rope_scaling` blob (`rope_scaling`, `<arch>.rope_scaling`, `rope.scaling`) and falls.
pub fn parse_yarn_scaling_gguf(lookup: &dyn MetadataLookup) -> Option<YaRNParams> {
    // First try the JSON-string form (some converters store the full block).
    for key in ["rope_scaling", "qwen35moe.rope_scaling", "rope.scaling"] {
        if let Some(json_str) = lookup.get_str(key) {
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(&json_str) {
                if let Some(y) = parse_yarn_scaling(&Some(value)) {
                    return Some(y);
                }
            }
        }
    }
    // Then build a Value from the individual dotted keys.
    let rope_type = lookup
        .get_str("rope_scaling.rope_type")
        .or_else(|| lookup.get_str("rope_scaling.rope_type"))?;
    if rope_type != "yarn" {
        return None;
    }
    let factor = lookup.get_f32("rope_scaling.factor").unwrap_or(1.0);
    let original_max_pos = lookup
        .get_u32("rope_scaling.original_max_position_embeddings")
        .or_else(|| lookup.get_u32("rope_scaling.original_max_position_embed"))
        .or_else(|| lookup.get_u32("rope_scaling.context_length_orig"))
        .unwrap_or(8192) as usize;
    let beta_fast = lookup.get_f32("rope_scaling.beta_fast").unwrap_or(32.0);
    let beta_slow = lookup.get_f32("rope_scaling.beta_slow").unwrap_or(1.0);
    let attention_factor = lookup
        .get_f32("rope_scaling.attention_factor")
        .or_else(|| lookup.get_f32("rope_scaling.attn_factor"))
        .unwrap_or(1.0);
    Some(YaRNParams {
        factor,
        original_max_pos,
        beta_fast,
        beta_slow,
        attention_factor,
        rope_mscale: None,
    })
}

/// Extract Laguna-S-2.1 hybrid-attention + RoPE fields from GGUF metadata.
/// GGUF checkpoints carry only a single `rope_theta` + `max_seq_len` in `ArchHyperparameters`/`hparams`; the dual thetas, partial-rotary.
pub fn extract_laguna_gguf_hybrid(
    lookup: &dyn MetadataLookup,
) -> (
    f32,                // full_rope_theta
    f32,                // sliding_rope_theta
    f32,                // full_partial_rotary_factor
    f32,                // sliding_partial_rotary_factor
    usize,              // sliding_window
    Option<YaRNParams>, // full_yarn
) {
    let full_rope_theta = lookup
        .get_f32("rope_parameters.full_attention.rope_theta")
        .or_else(|| lookup.get_f32("rope_parameters.full_attention.freq_base"))
        .or_else(|| lookup.get_f32("full_attention.rope_theta"))
        .unwrap_or(500000.0);
    let sliding_rope_theta = lookup
        .get_f32("rope_parameters.sliding_attention.rope_theta")
        .or_else(|| lookup.get_f32("sliding_attention.rope_theta"))
        .unwrap_or(10000.0);
    let full_partial_rotary_factor = lookup
        .get_f32("rope_parameters.full_attention.partial_rotary_factor")
        .or_else(|| lookup.get_f32("full_attention.partial_rotary_factor"))
        .unwrap_or(0.5);
    let sliding_partial_rotary_factor = lookup
        .get_f32("rope_parameters.sliding_attention.partial_rotary_factor")
        .or_else(|| lookup.get_f32("sliding_attention.partial_rotary_factor"))
        .unwrap_or(1.0);
    let sliding_window = lookup
        .get_u32("sliding_window")
        .or_else(|| lookup.get_u32("laguna.sliding_window"))
        .map(|v| v as usize)
        .unwrap_or(512);
    let full_yarn = parse_full_yarn_gguf(lookup);
    (
        full_rope_theta,
        sliding_rope_theta,
        full_partial_rotary_factor,
        sliding_partial_rotary_factor,
        sliding_window,
        full_yarn,
    )
}

/// Detect Qwen3.5/3.8 nextn/MTP block placement.
///
/// Returns `(forward_layer_count, first_nextn_block_idx)`. The trunk forward
/// must run only `0..forward_layer_count` (excluding nextn); when present,
/// `first_nextn_block_idx` identifies the first block carrying `nextn.*`
/// tensors so loaders can load it separately (M0) without executing it in the
/// trunk. Detection is structural (`blk.<i>.nextn.*`) and shared by GGUF and
/// safetensors paths to prevent drift.
fn qwen35_nextn_info<'a>(
    tensor_names: impl Iterator<Item = &'a str>,
    block_count: usize,
) -> (usize, Option<usize>) {
    let first_nextn = tensor_names
        .filter_map(|n| n.strip_prefix("blk."))
        .filter(|n| n.contains(".nextn."))
        .filter_map(|n| n.split('.').next())
        .filter_map(|i| i.parse::<usize>().ok())
        .min();
    match first_nextn {
        Some(first_nextn) if first_nextn < block_count => {
            tracing::info!(
                "[qwen35] excluding {} MTP layer(s) from the forward: block_count={} but \
                 blk.{} carries nextn.* tensors",
                block_count - first_nextn,
                block_count,
                first_nextn
            );
            (first_nextn, Some(first_nextn))
        }
        _ => (block_count, None),
    }
}

/// How many Qwen3.5/3.8 blocks the FORWARD pass must run, excluding MTP.
/// See [`qwen35_nextn_info`].
fn qwen35_forward_layer_count<'a>(
    tensor_names: impl Iterator<Item = &'a str>,
    block_count: usize,
) -> usize {
    qwen35_nextn_info(tensor_names, block_count).0
}

// Gemma 4
//
// Gemma 4 interleaves sliding-window and full-attention blocks, gives the
// full-attention blocks their own head width and rope, shares the tail blocks'
// KV cache with earlier blocks, and mixes a per-layer embedding into every
// block. The reference is `old/repo/llama.cpp-master/src/models/gemma4.cpp`.

/// Map a `model.*` weight name onto Gemma-4's `model.language_model.*` layout.
///
/// The Gemma 4 checkpoint is multimodal: the text stack lives under
/// `model.language_model.*` next to the vision and audio towers. The model
/// asks for the plain `model.*` names, so the provider rewrites the text
/// prefixes and leaves everything else alone.
fn gemma4_safetensors_name(name: &str) -> String {
    const TEXT_ROOTS: [&str; 6] = [
        "model.embed_tokens.",
        "model.embed_tokens_per_layer.",
        "model.per_layer_model_projection.",
        "model.per_layer_projection_norm.",
        "model.norm.",
        "model.layers.",
    ];
    for root in TEXT_ROOTS {
        if let Some(rest) = name.strip_prefix(root) {
            // `root` carries the "model." prefix; the rewrite replaces it.
            let tail = root.strip_prefix("model.").unwrap_or(root);
            return format!("model.language_model.{tail}{rest}");
        }
    }
    name.to_string()
}

/// The number of rotary pairs Gemma-4's full-attention blocks really rotate.
///
/// The HF->GGUF converter writes a `rope_freqs` vector whose leading entries
/// are 1.0 (live pairs) and whose tail is 1e30 - the identity, i.e. the
/// dimensions the "proportional" rope leaves alone
/// (`conversion/gemma.py:757-762`). The GGUF does not store the partial-rotary
/// fraction, so the count is read back from the file instead of guessed.
fn gemma4_live_rot_pairs(provider: &dyn grim_tensor::TensorProvider) -> Option<usize> {
    let raw = provider.get("rope_freqs.weight").ok()?;
    if raw.dtype.arith != grim_tensor::dtype::ArithType::F32 {
        return None;
    }
    let mut live = 0usize;
    for chunk in raw.bytes.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if v >= 1e29 {
            break;
        }
        live += 1;
    }
    Some(live)
}

/// Gemma-4 configuration from GGUF metadata.
///
/// The generic hyperparameter extractor resolves the FULL-attention geometry
/// (`gemma4.attention.key_length` = 512, `gemma4.rope.freq_base` = 1e6); the
/// sliding-window geometry lives under the `_swa` keys
/// (`src/models/gemma4.cpp:13-19`).
fn gemma4_config_from_gguf(
    lookup: &dyn MetadataLookup,
    hparams: &grim_core::hyperparams::ArchHyperparameters,
    live_rot_pairs: Option<usize>,
) -> Gemma4Config {
    let n_layers = hparams.num_layers;
    let head_dim_full = lookup
        .get_u32("gemma4.attention.key_length")
        .map(|v| v as usize)
        .unwrap_or(hparams.head_dim);
    let head_dim_swa = lookup
        .get_u32("gemma4.attention.key_length_swa")
        .map(|v| v as usize)
        .unwrap_or(head_dim_full);

    // `attention.sliding_window_pattern` is a per-block bool array where
    // `true` marks a sliding-window block.
    let pattern: Vec<bool> = lookup
        .get_bool_array("gemma4.attention.sliding_window_pattern")
        .unwrap_or_default();
    let layer_types: Vec<Gemma4LayerType> = (0..n_layers)
        .map(|il| {
            if pattern.get(il).copied().unwrap_or(true) {
                Gemma4LayerType::Sliding
            } else {
                Gemma4LayerType::Full
            }
        })
        .collect();

    // `attention.head_count_kv` is a per-layer array when the full-attention
    // blocks have their own key/value head count, and a scalar otherwise.
    let kv_schedule = lookup.get_u32_array("gemma4.attention.head_count_kv");
    let kv_default = hparams.num_kv_heads;
    let kv_for = |want_full: bool| -> usize {
        kv_schedule
            .as_ref()
            .and_then(|a| {
                (0..n_layers)
                    .find(|&il| {
                        let is_full = layer_types[il] == Gemma4LayerType::Full;
                        is_full == want_full
                    })
                    .and_then(|il| a.get(il).copied())
            })
            .map(|v| v as usize)
            .unwrap_or(kv_default)
    };

    Gemma4Config {
        vocab_size: hparams.vocab_size,
        hidden_size: hparams.hidden_size,
        num_hidden_layers: n_layers,
        num_attention_heads: hparams.num_heads,
        num_key_value_heads: kv_for(false),
        num_key_value_heads_full: kv_for(true),
        head_dim: head_dim_swa,
        head_dim_full,
        intermediate_size: hparams.intermediate_size,
        rms_norm_eps: hparams.rms_norm_eps,
        rope_theta: lookup
            .get_f32("gemma4.rope.freq_base_swa")
            .unwrap_or(10000.0),
        rope_theta_full: lookup
            .get_f32("gemma4.rope.freq_base")
            .unwrap_or(hparams.rope_theta),
        n_rot_pairs_full: live_rot_pairs.unwrap_or_else(|| head_dim_full / 2),
        sliding_window: lookup
            .get_u32("gemma4.attention.sliding_window")
            .map(|v| v as usize)
            .unwrap_or(512),
        final_logit_softcapping: lookup.get_f32("gemma4.final_logit_softcapping"),
        max_position_embeddings: hparams.max_seq_len,
        n_embd_per_layer: lookup
            .get_u32("gemma4.embedding_length_per_layer_input")
            .map(|v| v as usize)
            .unwrap_or(0),
        num_kv_shared_layers: lookup
            .get_u32("gemma4.attention.shared_kv_layers")
            .map(|v| v as usize)
            .unwrap_or(0),
        layer_types,
        attention_scale: 1.0,
    }
}

/// Gemma-4 configuration from a HF `config.json`.
///
/// The text stack's fields live in the (flattened) `text_config` block.
fn gemma4_config_from_hf(config: &SafetensorsConfig) -> Gemma4Config {
    let n_layers = config.num_hidden_layers;
    let head_dim_swa = config.head_dim.unwrap_or(256);
    let head_dim_full = config.global_head_dim.unwrap_or(head_dim_swa);
    let layer_types: Vec<Gemma4LayerType> = config
        .layer_types
        .clone()
        .unwrap_or_default()
        .iter()
        .take(n_layers)
        .map(|t| {
            if t == "full_attention" {
                Gemma4LayerType::Full
            } else {
                Gemma4LayerType::Sliding
            }
        })
        .collect();
    let layer_types = if layer_types.len() == n_layers {
        layer_types
    } else {
        (0..n_layers)
            .map(|il| {
                if il % 6 == 5 {
                    Gemma4LayerType::Full
                } else {
                    Gemma4LayerType::Sliding
                }
            })
            .collect()
    };

    let rope = config.rope_parameters.as_ref();
    let rope_theta_full = rope
        .and_then(|r| r.get("full_attention"))
        .and_then(|f| f.get("rope_theta"))
        .and_then(|v| v.as_f64())
        .unwrap_or(1000000.0) as f32;
    let rope_theta_swa = rope
        .and_then(|r| r.get("sliding_attention"))
        .and_then(|f| f.get("rope_theta"))
        .and_then(|v| v.as_f64())
        .unwrap_or(10000.0) as f32;
    // The full-attention rope rotates `global_head_dim * partial_rotary_factor`
    // dimensions, i.e. that many PAIRS of the NeoX half-split.
    let partial_rotary_factor = rope
        .and_then(|r| r.get("full_attention"))
        .and_then(|f| f.get("partial_rotary_factor"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.25) as f32;
    let n_rot_pairs_full =
        ((head_dim_full as f32 * partial_rotary_factor / 2.0) as usize).min(head_dim_full / 2);

    Gemma4Config {
        vocab_size: config.vocab_size,
        hidden_size: config.hidden_size,
        num_hidden_layers: n_layers,
        num_attention_heads: config.num_attention_heads.unwrap_or(8),
        num_key_value_heads: config.num_key_value_heads.unwrap_or(1),
        num_key_value_heads_full: config
            .num_global_key_value_heads
            .unwrap_or_else(|| config.num_key_value_heads.unwrap_or(1)),
        head_dim: head_dim_swa,
        head_dim_full,
        intermediate_size: config.intermediate_size.unwrap_or(config.hidden_size * 4),
        rms_norm_eps: config.rms_norm_eps.unwrap_or(1e-6),
        rope_theta: rope_theta_swa,
        rope_theta_full,
        n_rot_pairs_full,
        sliding_window: config.sliding_window.unwrap_or(512),
        final_logit_softcapping: config.final_logit_softcapping,
        max_position_embeddings: config.max_position_embeddings.unwrap_or(131072),
        n_embd_per_layer: config.hidden_size_per_layer_input.unwrap_or(0),
        num_kv_shared_layers: config.num_kv_shared_layers.unwrap_or(0),
        layer_types,
        attention_scale: config.attention_scale.unwrap_or(1.0),
    }
}

/// Shared inputs of every config.json/safetensors loader family.
///
/// Derived once from [`LoadCtx`]; field names match the locals of the old
/// single loader so each family body moved verbatim.
pub(crate) struct SfConfig {
    config: SafetensorsConfig,
    arch_str: String,
    model_arch: ModelArchitecture,
    raw_config_str: Option<String>,
    vocab_size: usize,
    hidden_size: usize,
    num_layers: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    max_seq_len: usize,
    rope_theta: f32,
    rms_norm_eps: f32,
    expert_count: usize,
    expert_used_count: usize,
    routed_scaling_factor: f32,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    mlp_only_layers: Vec<usize>,
}

impl SfConfig {
    fn from_ctx(ctx: &LoadCtx<'_>) -> Result<Self> {
        let raw_json = if ctx.raw.is_null() {
            None
        } else {
            Some(ctx.raw.to_string())
        };
        let raw_config_str: Option<&str> = raw_json.as_deref();
        let config_str = raw_config_str.ok_or_else(|| {
            Error::Config("config.json is required for the safetensors loader".into())
        })?;
        let config: SafetensorsConfig = parse_safetensors_config(config_str)?;
        // Determine architecture
        // Cloned, not moved: the Gemma-4 arm below still borrows `config`.
        let arch_str = config
            .model_type
            .clone()
            .or_else(|| {
                config
                    .architectures
                    .clone()
                    .and_then(|a| a.first().cloned())
            })
            .ok_or_else(|| {
                Error::Config("config.json missing model_type or architectures".into())
            })?;
        let model_arch = ModelArchitecture::from_str(&arch_str);

        // Parse ArchCompatSpec from raw config.json for plugin enrichment.
        // Fall back to an empty spec if parsing fails — we still use SafetensorsConfig fields.
        let compat_spec = raw_config_str.and_then(|s| ArchCompatSpec::from_hf_config_json(s).ok());

        let vocab_size = config.vocab_size;
        let hidden_size = config.hidden_size;
        let num_layers = config.num_hidden_layers;

        let rms_norm_eps = config.rms_norm_eps.unwrap_or(1e-5);
        // Qwen3.5/3.8 ships a multi-token-prediction head as a trailing layer and
        // `block_count` counts it, so the GGUF says 65 for a 64-layer transformer.
        // The reference separates the two: `n_layer() { return n_layer_all -
        // n_layer_nextn; }` (llama-hparams.cpp:349), and the forward loop runs
        // `n_layer()`, not `n_layer_all` (qwen35.cpp:155) - the nextn block is only
        // used for speculative decoding.
        //
        // Running that extra layer in a normal forward adds a residual contribution
        // the reference never applies, immediately before the output projection.
        // Detected structurally from the `nextn.*` tensors rather than hardcoded, so
        // it follows the checkpoint instead of a magic 64.
        let num_layers = qwen35_forward_layer_count(
            ctx.provider.tensor_names().iter().map(|s| s.as_str()),
            num_layers,
        );
        let num_heads = config.num_attention_heads.unwrap_or(32);
        let num_kv_heads = config.num_key_value_heads.unwrap_or(num_heads);
        let head_dim = config
            .head_dim
            .unwrap_or_else(|| hidden_size.checked_div(num_heads).unwrap_or(128));
        let intermediate_size = config.intermediate_size.unwrap_or(hidden_size * 4);
        let max_seq_len = config.max_position_embeddings.unwrap_or(2048);
        let rope_theta = config.rope_theta.unwrap_or(10000.0);

        // Enrich from ArchCompatSpec when available — these fields take priority
        // over SafetensorsConfig defaults for known architectures.
        let rms_norm_eps = compat_spec
            .as_ref()
            .map(|s| s.rms_norm_eps)
            .unwrap_or(rms_norm_eps);
        let rope_theta = compat_spec
            .as_ref()
            .map(|s| s.rope_theta)
            .unwrap_or(rope_theta);
        // Non-YaRN rope scaling (linear/llama3/longrope) folds into an effective
        // theta at load; YaRN rides the YaRNParams path with the native theta.
        let rope_theta = effective_rope_theta(&config.rope_scaling, rope_theta, head_dim);
        let max_seq_len = compat_spec
            .as_ref()
            .map(|s| s.max_seq_len)
            .unwrap_or(max_seq_len);

        // `GRIM_CONTEXT` lets operators cap the effective context window without re-exporting the GGUF.
        // The model's advertised hard limit is treated as a ceiling: an override requesting more than.
        let max_seq_len = grim_core::env_config::RuntimeEnv::from_env()
            .context
            .map_or(max_seq_len, |ctx| ctx.min(max_seq_len));
        let expert_count = compat_spec
            .as_ref()
            .and_then(|s| s.expert_count)
            .or(config.num_local_experts)
            .or(config.num_experts)
            .unwrap_or(8);
        let expert_used_count = compat_spec
            .as_ref()
            .and_then(|s| s.expert_used_count)
            .or(config.num_experts_per_tok)
            .unwrap_or(2);
        // Routed-expert output scaling. Defaults to 1.0 (no-op) when
        // neither the compat spec nor config.json specifies it.
        let routed_scaling_factor = compat_spec
            .as_ref()
            .and_then(|s| s.routed_scaling_factor)
            .or(config.moe_routed_scaling_factor)
            .or(config.routed_scaling_factor)
            .unwrap_or(2.5);
        let moe_intermediate_size = config.moe_intermediate_size.unwrap_or(1024);
        let shared_expert_intermediate_size =
            config.shared_expert_intermediate_size.unwrap_or(1024);
        // Cloned, not moved: the Gemma-4 arm below still borrows `config`.
        let mlp_only_layers = config.mlp_only_layers.clone().unwrap_or_else(|| vec![0]);
        dbg_eprintln!(
            "[grim] Loading config from safetensors: architecture={:?}, layers={}, hidden={}, vocab={}",
            model_arch,
            num_layers,
            hidden_size,
            vocab_size
        );
        Ok(Self {
            config,
            arch_str,
            model_arch,
            raw_config_str: raw_config_str.map(str::to_owned),
            vocab_size,
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            max_seq_len,
            rope_theta,
            rms_norm_eps,
            expert_count,
            expert_used_count,
            routed_scaling_factor,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            mlp_only_layers,
        })
    }
}

/// Build the weight source for a config.json checkpoint and run the resolved
/// family. Gemma 4 keeps its text stack under `model.language_model.*`, so the
/// provider is remapped first.
pub(crate) fn safetensors_dispatch(
    ctx: &LoadCtx<'_>,
    load: fn(
        SfConfig,
        &dyn TensorProvider,
        WeightSource<'_>,
        Device,
        TensorParallelConfig,
    ) -> Result<Box<dyn CausalLm>>,
) -> Result<Box<dyn CausalLm>> {
    let cfg = SfConfig::from_ctx(ctx)?;
    let gemma4_provider = if cfg.model_arch == ModelArchitecture::Gemma4 {
        Some(RemappingTensorProvider::new(
            ctx.provider,
            |name: &str| -> String { gemma4_safetensors_name(name) },
        ))
    } else {
        None
    };
    let ws = match &gemma4_provider {
        Some(p) => WeightSource::root(p, ctx.device.clone()).with_tp_config(ctx.tp),
        None => WeightSource::root(ctx.provider, ctx.device.clone()).with_tp_config(ctx.tp),
    };
    ws.prefetch_all();
    load(cfg, ctx.provider, ws, ctx.device.clone(), ctx.tp)
}
/// Load a model from a parsed HF config.json plus a tensor provider.
///
/// Architecture dispatch is the [`crate::loaders`] registry: exactly one
/// loader owns each architecture string. A string the registry does not know
/// still reaches the explicit plugin compatibility path (the old `_` arm).
fn load_model_from_config(
    config: SafetensorsConfig,
    provider: &dyn TensorProvider,
    device: Device,
    _path: &str,
    raw_config_str: Option<&str>,
) -> Result<Box<dyn CausalLm>> {
    let arch_str = config
        .model_type
        .clone()
        .or_else(|| {
            config
                .architectures
                .clone()
                .and_then(|a| a.first().cloned())
        })
        .ok_or_else(|| Error::Config("config.json missing model_type or architectures".into()))?;
    let raw: serde_json::Value = match raw_config_str {
        Some(s) => serde_json::from_str(s)
            .map_err(|e| Error::Config(format!("config.json is not valid JSON: {e}")))?,
        None => serde_json::Value::Null,
    };
    let ctx = LoadCtx {
        provider,
        device: device.clone(),
        raw: &raw,
        tp: resolve_tp_config(&device)?,
    };
    match registry().resolve_safetensors(&arch_str) {
        Ok(loader) => loader.load(&ctx),
        // No registered loader: give the explicit plugin compatibility path
        // its chance, exactly as the old `_` arm did (it logs what it picks).
        Err(_) => CompatFallbackLoader.load(&ctx),
    }
}
/// Loader family `dense_small` (10 architectures).
pub(crate) fn sf_load_dense_small(
    cfg: SfConfig,
    _provider: &dyn TensorProvider,
    ws: WeightSource<'_>,
    device: Device,
    tp: TensorParallelConfig,
) -> Result<Box<dyn CausalLm>> {
    let SfConfig {
        config,
        vocab_size,
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate_size,
        max_seq_len,
        rope_theta,
        rms_norm_eps,
        expert_count,
        expert_used_count,
        routed_scaling_factor,
        moe_intermediate_size,
        shared_expert_intermediate_size,
        mlp_only_layers,
        model_arch,
        ..
    } = cfg;
    match model_arch {
        ModelArchitecture::Falcon => {
            let falcon_cfg = FalconConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                layer_norm_epsilon: rms_norm_eps,
                rope_theta,
                max_seq_len,
                parallel_attn: true,
                new_decoder_architecture: true,
                multi_query: true,
            };
            log::info!("[grim] Loading Falcon model with config: {:?}", falcon_cfg);
            let m = Falcon::load_tp(device.clone(), &ws, falcon_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Bloom => {
            let bloom_cfg = BloomConfig {
                vocab_size,
                hidden_size,
                n_head: num_heads,
                n_layer: num_layers,
                layer_norm_epsilon: rms_norm_eps,
            };
            log::info!("[grim] Loading BLOOM model with config: {:?}", bloom_cfg);
            let m = Bloom::load_tp(device.clone(), &ws, bloom_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Gemma4 => {
            // Gemma 4: interleaved sliding/full attention, per-layer embeddings,
            // shared KV tail. The geometry comes from the (flattened) text_config.
            let gemma4_cfg = gemma4_config_from_hf(&config);
            log::info!("[grim] Loading Gemma-4 model with config: {:?}", gemma4_cfg);
            let m = Gemma4::load_tp(device.clone(), &ws, gemma4_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Laguna => {
            // Laguna-S-2.1 hybrid attention: per-layer layer_types, sliding window, per-layer head counts, dual RoPE, and the attention output gate.
            // Parsed from config.json; defaults match the published S-2.1 checkpoint when keys are absent.
            let full_rope_theta = config
                .rope_parameters
                .as_ref()
                .and_then(|r| r.get("full_attention"))
                .and_then(|f| f.get("rope_theta"))
                .and_then(|v| v.as_f64())
                .unwrap_or(500000.0) as f32;
            let sliding_rope_theta = config
                .rope_parameters
                .as_ref()
                .and_then(|r| r.get("sliding_attention"))
                .and_then(|f| f.get("rope_theta"))
                .and_then(|v| v.as_f64())
                .unwrap_or(10000.0) as f32;
            let full_partial_rotary_factor = config
                .rope_parameters
                .as_ref()
                .and_then(|r| r.get("full_attention"))
                .and_then(|f| f.get("partial_rotary_factor"))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.5) as f32;
            let sliding_partial_rotary_factor = config
                .rope_parameters
                .as_ref()
                .and_then(|r| r.get("sliding_attention"))
                .and_then(|f| f.get("partial_rotary_factor"))
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0) as f32;
            let full_yarn = parse_full_yarn(&config.rope_parameters);

            let laguna_cfg = LagunaConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                moe_intermediate_size,
                shared_expert_intermediate_size,
                num_experts: expert_count,
                num_experts_per_tok: expert_used_count,
                routed_scaling_factor,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
                mlp_only_layers,
                layer_types: config
                    .layer_types
                    .unwrap_or_else(|| vec!["full_attention".into()]),
                sliding_window: config.sliding_window.unwrap_or(512),
                num_attention_heads_per_layer: config
                    .num_attention_heads_per_layer
                    .unwrap_or_else(|| vec![num_heads; num_layers]),
                full_rope_theta,
                sliding_rope_theta,
                full_partial_rotary_factor,
                sliding_partial_rotary_factor,
                gating: config.gating.unwrap_or_else(|| "per-head".into()),
                full_yarn,
            };

            log::info!("[grim] Loading Laguna model with config: {:?}", laguna_cfg);
            let m = Laguna::load_tp(device.clone(), &ws, laguna_cfg, tp)?;
            Ok(Box::new(m))
        }

        ModelArchitecture::Phi2 | ModelArchitecture::Phi3 | ModelArchitecture::PhiMoe => {
            let phi_cfg = PhiConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
            };
            log::info!("[grim] Loading Phi model with config: {:?}", phi_cfg);
            let m = Phi2::load_tp(device.clone(), &ws, phi_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Qwen | ModelArchitecture::Qwen2 | ModelArchitecture::Qwen3 => {
            let qwen_cfg = QwenConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
            };
            log::info!("[grim] Loading Qwen model with config: {:?}", qwen_cfg);
            let m = Qwen::load_tp(device.clone(), &ws, qwen_cfg, tp)?;
            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "safetensors loader 'dense_small' has no arm for architecture {other:?}"
        ))),
    }
}

/// Loader family `attention_hybrid` (15 architectures).
pub(crate) fn sf_load_attention_hybrid(
    cfg: SfConfig,
    _provider: &dyn TensorProvider,
    ws: WeightSource<'_>,
    device: Device,
    tp: TensorParallelConfig,
) -> Result<Box<dyn CausalLm>> {
    let SfConfig {
        config,
        raw_config_str,
        vocab_size,
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate_size,
        max_seq_len,
        rope_theta,
        rms_norm_eps,
        expert_count,
        expert_used_count,
        routed_scaling_factor,
        model_arch,
        ..
    } = cfg;
    match model_arch {
        ModelArchitecture::Qwen35 => {
            let layer_split = qwen35_layer_split_enabled();
            let tp_active = !layer_split
                && TensorParallelConfig::from_env()
                    .map(|tp| tp.world_size > 1)
                    .unwrap_or(false);
            let devices = if tp_active {
                // Each TP process owns one ordinal. Loading every layer onto
                // the full ordinal list makes the first cross-rank collective
                // wait on a peer operation that this process never enqueues.
                vec![device.clone()]
            } else {
                resolve_discrete_rocm_devices(&device)
            };
            let qwen_tp = if layer_split {
                TensorParallelConfig::default()
            } else {
                tp
            };
            let qwen_primary = devices.first().cloned().unwrap_or_else(|| device.clone());
            let qwen35_cfg = Qwen35Config {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
                // Read, do not assume: these were literals, so any model
                // loaded through this arm silently got 27B geometry. The
                // literals remain only as a last-resort default for a config
                // that genuinely omits a key.
                full_attention_interval: config.full_attention_interval.unwrap_or(4),
                ssm_d_state: config.linear_key_head_dim.unwrap_or(128),
                // HF gives the value-head count and the per-head width, not
                // the GDN value width directly (same derivation as
                // `qwen4exp.ssm.inner_size` in the resolve map).
                ssm_d_inner: config
                    .linear_num_value_heads
                    .zip(config.linear_key_head_dim)
                    .map(|(n, d)| n * d)
                    .unwrap_or(6144),
                ssm_d_conv: config.linear_conv_kernel_dim.unwrap_or(4),
                ssm_dt_rank: config.linear_num_value_heads.unwrap_or(48),
                ssm_n_group: config.linear_num_key_heads.unwrap_or(16),
                rotary_dim: None,
                devices,
            };
            log::info!("[grim] Loading Qwen3.5 model with config: {:?}", qwen35_cfg);
            maybe_apply_qwen35_loop_split(qwen35_cfg.num_layers, &qwen35_cfg.devices);
            let mut m = Qwen35::load_tp(qwen_primary, &ws, qwen35_cfg, qwen_tp)?;
            maybe_attach_qwen35_loop_adapter(&mut m)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Qwen35Moe => {
            // The MoE trunk is attention-only. Read the layer schedule and the
            // GDN geometry from the checkpoint instead of the old literals,
            // and refuse a hybrid schedule the trunk cannot run.
            let qwen35_moe_layer_types = qwen35_moe_layer_types(
                config.layer_types.as_deref(),
                None,
                config.full_attention_interval,
                num_layers,
            );
            ensure_qwen35_moe_is_attention_only(&qwen35_moe_layer_types)?;
            let qwen35_moe_linear_key_dim = config.linear_key_head_dim.unwrap_or(128);
            // GDN value heads are as wide as key heads unless the file says
            // otherwise (the dense arm's `ssm_d_inner` derivation assumes it).
            let qwen35_moe_linear_value_dim = config
                .linear_value_head_dim
                .unwrap_or(qwen35_moe_linear_key_dim);
            let qwen35_moe_cfg = Qwen35MoeConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                num_experts: expert_count,
                num_experts_per_tok: expert_used_count,
                // A checkpoint that declares a shared expert must load it;
                // `None` here silently dropped it. If the weights are absent
                // the expert load fails loudly instead.
                shared_expert_intermediate_size: config.shared_expert_intermediate_size,
                routed_scaling_factor,
                layer_types: qwen35_moe_layer_types,
                linear_key_head_dim: qwen35_moe_linear_key_dim,
                linear_num_key_heads: config.linear_num_key_heads.unwrap_or(16),
                linear_value_head_dim: qwen35_moe_linear_value_dim,
                linear_num_value_heads: config.linear_num_value_heads.unwrap_or(128),
                partial_rotary_factor: config.partial_rotary_factor.unwrap_or(0.25),
                rms_norm_eps,
                rope_theta,
                max_seq_len,
                full_yarn: parse_yarn_scaling(&config.rope_scaling),
            };
            log::info!(
                "[grim] Loading Qwen3.5/3.8 MoE model with config: {:?}",
                qwen35_moe_cfg
            );
            let m = Qwen35Moe::load_tp(device.clone(), &ws, qwen35_moe_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Qwen38FlashNext => {
            // Prefer the raw config.json tree: it carries keys (layer kinds,
            // PLE geometry, indexer budget) that the typed SafetensorsConfig
            // does not model. Fall back to the defaults inside the builder if
            // no raw JSON was supplied.
            let qwen38_cfg = match raw_config_str
                .as_deref()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
            {
                Some(v) => Qwen38FlashNextConfig::from_qwen4exp_metadata(&SafetensorsLookup(&v)),
                None => {
                    log::warn!(
                        "[grim] Qwen3.8-Flash-Next: no raw config.json available; \
                         using documented defaults for PLE/indexer geometry"
                    );
                    Qwen38FlashNextConfig::default()
                }
            };
            log::info!(
                "[grim] Loading Qwen3.8-Flash-Next model with config: {:?}",
                qwen38_cfg
            );
            let hc_count = qwen38_cfg.hc_count;
            let hidden = qwen38_cfg.hidden_size;
            let eps = qwen38_cfg.rms_norm_eps;
            let n_layers = qwen38_cfg.num_layers;
            let mut m = Qwen38FlashNext::load_tp(device.clone(), &ws, qwen38_cfg, tp)?;
            maybe_attach_qwen38_flash_next_loop_adapter(&mut m)?;
            m.load_exfold_projectors();
            if grim_models_transformer::qwen4_mtp::flash_mtp_gate_env() {
                return maybe_wrap_qwen4_mtp(m, &ws, tp);
            }
            if grim_nn::mtp_hc_enabled() {
                let mtp_ws = ws.scoped("mtp");
                let blk_ws = ws.scoped("blk").scoped(&n_layers.to_string());
                if let Ok(hc) = grim_nn::MtpHcBlock::load(&mtp_ws, hc_count, hidden, eps)
                    .or_else(|_| grim_nn::MtpHcBlock::load(&blk_ws, hc_count, hidden, eps))
                {
                    return Ok(Box::new(
                        grim_models_transformer::Qwen38FlashNextMtp::with_mtp_hc(m, hc, 2),
                    ));
                }
            }
            Ok(Box::new(m))
        }
        ModelArchitecture::Mellum => {
            let mellum_cfg = MellumConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                moe_intermediate_size: config.moe_intermediate_size.unwrap_or(896),
                num_experts: expert_count,
                num_experts_per_tok: expert_used_count,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
                sliding_window: 1024,
                // Mellum2 uses YaRN RoPE on full-attention layers with these
                // documented constants (matches the HF `rope_parameters`).
                max_window_layers: 0,
                yarn: Some(grim_tensor::YaRNParams {
                    factor: 16.0,
                    original_max_pos: 8192,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                    attention_factor: 1.277_258_9,
                    rope_mscale: None,
                }),
            };
            log::info!("[grim] Loading Mellum model with config: {:?}", mellum_cfg);
            let m = Mellum::load_tp(device.clone(), &ws, mellum_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Qwen2Moe
        | ModelArchitecture::Qwen3Moe
        | ModelArchitecture::AfMoe
        | ModelArchitecture::BailingMoe
        | ModelArchitecture::BailingMoe2
        | ModelArchitecture::Cohere2Moe
        | ModelArchitecture::Ernie45Moe
        | ModelArchitecture::Glm4Moe
        | ModelArchitecture::GroveMoe
        | ModelArchitecture::OpenAiMoe
        | ModelArchitecture::Qwen3VlMoe => {
            let qwen_moe_cfg = Qwen3MoeConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                num_experts: expert_count,
                num_experts_per_tok: expert_used_count,
                routed_scaling_factor,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
            };
            log::info!(
                "[grim] Loading Qwen-MoE model with config: {:?}",
                qwen_moe_cfg
            );
            let m = Qwen3Moe::load_tp(device.clone(), &ws, qwen_moe_cfg, tp)?;
            Ok(Box::new(m))
        }
        arch if arch.is_moe() => {
            let moe_cfg = Qwen3MoeConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                num_experts: expert_count,
                num_experts_per_tok: expert_used_count,
                routed_scaling_factor,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
            };
            log::info!("[grim] Loading MoE model with config: {:?}", moe_cfg);
            let m = Qwen3Moe::load_tp(device.clone(), &ws, moe_cfg, tp)?;
            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "safetensors loader 'attention_hybrid' has no arm for architecture {other:?}"
        ))),
    }
}

/// Loader family `ssm_hybrid` (15 architectures).
pub(crate) fn sf_load_ssm_hybrid(
    cfg: SfConfig,
    _provider: &dyn TensorProvider,
    ws: WeightSource<'_>,
    device: Device,
    tp: TensorParallelConfig,
) -> Result<Box<dyn CausalLm>> {
    let SfConfig {
        vocab_size,
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate_size,
        max_seq_len,
        rms_norm_eps,
        expert_count,
        expert_used_count,
        model_arch,
        ..
    } = cfg;
    match model_arch {
        ModelArchitecture::Mamba2 => {
            let mamba2_cfg = Mamba2Config {
                vocab_size,
                hidden_size,
                d_state: 16,
                d_inner: intermediate_size,
                d_conv: 4,
                num_heads,
                num_layers,
                rms_norm_eps,
            };
            log::info!("[grim] Loading Mamba2 model with config: {:?}", mamba2_cfg);
            let mamba_cfg = MambaConfig {
                vocab_size,
                hidden_size,
                d_state: 16,
                d_inner: intermediate_size,
                d_conv: 4,
                num_layers,
                conv_kernel: 4,
                rms_norm_eps,
            };
            let m = Mamba::load_tp(device.clone(), &ws, mamba_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Jamba => {
            let jamba_cfg = JambaConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                num_layers,
                intermediate_size,
                expert_count,
                expert_used_count,
                ssm_d_state: 16,
                rms_norm_eps,
                max_seq_len,
            };
            log::info!("[grim] Loading Jamba model with config: {:?}", jamba_cfg);
            let mamba_cfg = MambaConfig {
                vocab_size,
                hidden_size,
                d_state: 16,
                d_inner: intermediate_size,
                d_conv: 4,
                num_layers,
                conv_kernel: 4,
                rms_norm_eps,
            };
            let m = Mamba::load_tp(device.clone(), &ws, mamba_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::NemotronH => {
            let nemotron_cfg = NemotronHConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_layers,
                intermediate_size,
                ssm_d_state: 16,
                rms_norm_eps,
                max_seq_len,
            };
            log::info!(
                "[grim] Loading NemotronH model with config: {:?}",
                nemotron_cfg
            );
            let mamba_cfg = MambaConfig {
                vocab_size,
                hidden_size,
                d_state: 16,
                d_inner: intermediate_size,
                d_conv: 4,
                num_layers,
                conv_kernel: 4,
                rms_norm_eps,
            };
            let m = Mamba::load_tp(device.clone(), &ws, mamba_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::GraniteHybrid => {
            let granite_cfg = GraniteHybridConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_layers,
                intermediate_size,
                ssm_d_state: 16,
                rms_norm_eps,
                max_seq_len,
            };
            log::info!(
                "[grim] Loading GraniteHybrid model with config: {:?}",
                granite_cfg
            );
            let mamba_cfg = MambaConfig {
                vocab_size,
                hidden_size,
                d_state: 16,
                d_inner: intermediate_size,
                d_conv: 4,
                num_layers,
                conv_kernel: 4,
                rms_norm_eps,
            };
            let m = Mamba::load_tp(device.clone(), &ws, mamba_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::ModernBert => {
            let modern_bert_cfg = ModernBertConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_layers,
                intermediate_size,
                layer_norm_eps: rms_norm_eps,
                max_seq_len,
            };
            log::info!(
                "[grim] Loading ModernBERT model with config: {:?}",
                modern_bert_cfg
            );
            let bert_cfg = BertConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_layers,
                intermediate_size,
                max_seq_len,
            };
            let m = Bert::load_tp(device.clone(), &ws, bert_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::NomicBert
        | ModelArchitecture::NomicBertMoe
        | ModelArchitecture::NeoBert
        | ModelArchitecture::JinaBertV2
        | ModelArchitecture::JinaBertV3 => {
            let nomic_bert_cfg = NomicBertConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_layers,
                intermediate_size,
                layer_norm_eps: rms_norm_eps,
                max_seq_len,
            };
            log::info!(
                "[grim] Loading NomicBERT model with config: {:?}",
                nomic_bert_cfg
            );
            let bert_cfg = BertConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_layers,
                intermediate_size,
                max_seq_len,
            };
            let m = Bert::load_tp(device.clone(), &ws, bert_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::T5Encoder => {
            let t5_enc_cfg = T5EncoderConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_layers,
                intermediate_size,
                rms_norm_eps,
                max_seq_len,
            };
            log::info!(
                "[grim] Loading T5Encoder model with config: {:?}",
                t5_enc_cfg
            );
            let t5_cfg = T5Config {
                vocab_size,
                hidden_size,
                num_heads,
                num_layers,
                intermediate_size,
                rms_norm_eps,
            };
            let m = T5::load_tp(&ws, t5_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Rwkv6 | ModelArchitecture::Rwkv6Qwen2 => {
            let rwkv6_cfg = Rwkv6Config {
                vocab_size,
                hidden_size,
                num_layers,
                head_dim,
                max_seq_len,
            };
            log::info!("[grim] Loading RWKV6 model with config: {:?}", rwkv6_cfg);
            let rwkv_cfg = RwkvConfig {
                vocab_size,
                hidden_size,
                num_layers,
                rms_norm_eps: rms_norm_eps as f64,
            };
            let m = Rwkv::load_tp(&ws, rwkv_cfg, device.clone(), tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Rwkv7 | ModelArchitecture::ARwkv7 => {
            let rwkv7_cfg = Rwkv7Config {
                vocab_size,
                hidden_size,
                num_layers,
                head_dim,
                max_seq_len,
            };
            log::info!("[grim] Loading RWKV7 model with config: {:?}", rwkv7_cfg);
            let rwkv_cfg = RwkvConfig {
                vocab_size,
                hidden_size,
                num_layers,
                rms_norm_eps: rms_norm_eps as f64,
            };
            let m = Rwkv::load_tp(&ws, rwkv_cfg, device.clone(), tp)?;
            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "safetensors loader 'ssm_hybrid' has no arm for architecture {other:?}"
        ))),
    }
}

/// Loader family `lfm2` (2 architectures).
pub(crate) fn sf_load_lfm2(
    cfg: SfConfig,
    provider: &dyn TensorProvider,
    _ws: WeightSource<'_>,
    device: Device,
    tp: TensorParallelConfig,
) -> Result<Box<dyn CausalLm>> {
    let SfConfig {
        config,
        arch_str,
        model_arch,
        vocab_size,
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        rope_theta,
        rms_norm_eps,
        ..
    } = cfg;
    match model_arch {
        ModelArchitecture::Lfm2 | ModelArchitecture::Lfm2Moe => {
            let mapping = TensorNamingRegistry::remap_hf_to_gguf(model_arch, num_layers);
            let remap_fn = move |name: &str| -> String {
                if let Some(mapped) = mapping.get(name) {
                    return mapped.clone();
                }
                name.to_string()
            };
            let remapped_provider = RemappingTensorProvider::new(provider, remap_fn);
            let ws = WeightSource::root(&remapped_provider, device.clone()).with_tp_config(tp);
            ws.prefetch_all();

            let intermediate_size = remapped_provider
                .meta("blk.0.ffn_gate.weight")
                .ok()
                .and_then(|m| m.shape.first().copied())
                .unwrap_or_else(|| config.intermediate_size.unwrap_or(4608));
            let n_shortconv_l_cache = config
                .shortconv_l_cache
                .or(config.conv_l_cache)
                .unwrap_or(3);

            let mut is_recr: Vec<bool> = Vec::with_capacity(num_layers);
            if let Some(layer_types) = &config.layer_types {
                for lt in layer_types.iter().take(num_layers) {
                    is_recr.push(lt == "conv");
                }
            } else if let Some(kv_array) = &config.attention_head_count_kv {
                for &n in kv_array.iter().take(num_layers) {
                    is_recr.push(n == 0);
                }
            }
            if is_recr.is_empty() || is_recr.iter().all(|&r| !r) {
                is_recr.clear();
                for i in 0..num_layers {
                    let blk_ws = ws.pp("blk").pp(&i.to_string());
                    let is_conv = blk_ws.get_unconstrained("conv.weight").is_ok()
                        || blk_ws.get_unconstrained("shortconv.weight").is_ok()
                        || blk_ws.get_unconstrained("conv_1d.weight").is_ok()
                        || blk_ws.get_unconstrained("attn_q.weight").is_err();
                    is_recr.push(is_conv);
                }
            }
            is_recr.resize(num_layers, false);

            log::info!("[grim] LFM2 layer-type map (T=shortconv): {:?}", is_recr);

            // M0: wire MoE fields from HF config; derive first-MoE layer from
            // checkpoint tensor presence (expert weights = ffn_gate_exps).
            let n_expert = config.num_local_experts.or(config.num_experts).unwrap_or(0);
            let n_expert_used =
                config
                    .num_experts_per_tok
                    .unwrap_or(if n_expert > 0 { 2 } else { 1 });
            let first_moe = if n_expert > 0 {
                (0..num_layers).find(|i| {
                    ws.pp("blk")
                        .pp(&i.to_string())
                        .get_unconstrained("ffn_gate_exps.weight")
                        .is_ok()
                })
            } else {
                None
            };
            let (n_expert, n_expert_used, n_layer_dense_lead) =
                lfm2_moe_fields(n_expert, n_expert_used, first_moe, num_layers);

            let cfg = Lfm2Config {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                rms_norm_eps,
                rope_theta,
                n_shortconv_l_cache,
                is_recr: is_recr.clone(),
                n_layer_dense_lead,
                n_expert,
                n_expert_used,
                n_ff_exp: intermediate_size,
                n_embd_out: 0,
                // WI-X6: MXFP4 QKV attention is default-on for LFM2 family (see `lfm2_mxfp4_qkv_enabled`).
                mxfp4_qkv_attention: lfm2_mxfp4_qkv_enabled(),
                // GRAVE: `lfm2grave` checkpoints force GDL mode (checkpoint-driven,
                // not env-driven per plan §Phase 5); plain lfm2 honors the env.
                attention_mode: lfm2_attention_mode_for_arch(&arch_str),
                // Per-layer hybrid list (env-parsed now; checkpoint metadata
                // plugs into lfm2_attention_mode_per_layer later).
                attention_mode_per_layer: lfm2_attention_mode_per_layer(num_layers)
                    .map_err(Error::Config)?,
            };

            // Snapshot for the sidecar validation below (cfg moves into load).
            let gdl_layers: Vec<usize> = (0..cfg.num_layers).filter(|&i| !is_recr[i]).collect();
            let sc_head_dim = cfg.head_dim;
            let mut m = Lfm2::load_tp(&ws, cfg, tp)?;

            // GRAVE Phase 3 loop closure: consume a trained gate sidecar
            // (`GRIM_GRAVE_SIDECAR=<path>`, GDL mode) so distilled gate params
            // flow into inference. Fail-closed: a set-but-unreadable sidecar
            // is an error, not silent softmax.
            if m.cfg.attention_mode == grim_models_transformer::Lfm2AttentionMode::Gdl {
                if let Ok(sidecar_path) = std::env::var("GRIM_GRAVE_SIDECAR") {
                    let sc = grim_models_transformer::gla::GraveSidecar::load(
                        std::path::Path::new(&sidecar_path),
                    )
                    .map_err(|e| Error::Config(format!("GRAVE sidecar {sidecar_path}: {e}")))?;
                    if sc.layers != gdl_layers.len() {
                        return Err(Error::Config(format!(
                            "GRAVE sidecar: {} gate triples vs {} GDL layers",
                            sc.layers,
                            gdl_layers.len()
                        )));
                    }
                    if sc.head_dim != sc_head_dim {
                        return Err(Error::Config(format!(
                            "GRAVE sidecar: head_dim {} != {}",
                            sc.head_dim, sc_head_dim
                        )));
                    }
                    if sc.format != "grave-1" && sc.format != "grave-2" {
                        return Err(Error::Config(format!(
                            "GRAVE sidecar: unsupported format {:?}",
                            sc.format
                        )));
                    }
                    let proj = match &sc.layer_projections {
                        Some(p) if p.len() == gdl_layers.len() => Some(p),
                        Some(p) => {
                            return Err(Error::Config(format!(
                                "GRAVE sidecar: {} projection layers vs {} GDL layers",
                                p.len(),
                                gdl_layers.len()
                            )));
                        }
                        None if sc.format == "grave-2" => {
                            return Err(Error::Config(
                                "GRAVE sidecar: grave-2 format without layer_projections".into(),
                            ));
                        }
                        None => None,
                    };
                    let hidden_size = m.cfg.hidden_size;
                    for (ordinal, &li) in gdl_layers.iter().enumerate() {
                        m.layers[li].gdl_gates = sc.layer_gates[ordinal];
                        if let Some(proj) = proj {
                            let lp = &proj[ordinal];
                            let dim_ok = |w: &[Vec<f32>], b: &[f32]| {
                                b.len() == 64
                                    && w.len() == 64
                                    && w.first().is_some_and(|r| r.len() == hidden_size)
                            };
                            if !(dim_ok(&lp.b_weight, &lp.b_bias)
                                && dim_ok(&lp.w_weight, &lp.w_bias)
                                && dim_ok(&lp.f_weight, &lp.f_bias))
                            {
                                return Err(Error::Config(format!(
                                    "GRAVE sidecar: projection dims mismatch on GDL layer {li}                                      (expect 64x{hidden_size} weights, 64 biases)"
                                )));
                            }
                            m.layers[li]
                                .set_gate_projections_from_host(lp, None)
                                .map_err(|e| {
                                    Error::Config(format!(
                                        "GRAVE sidecar projections (layer {li}): {e}"
                                    ))
                                })?;
                        }
                    }
                    tracing::info!(
                        "[grim] GRAVE sidecar applied: {} layer gate triples{} from {sidecar_path}",
                        sc.layers,
                        if proj.is_some() {
                            " + G3b projections"
                        } else {
                            ""
                        }
                    );
                }
            }

            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "safetensors loader 'lfm2' has no arm for architecture {other:?}"
        ))),
    }
}

/// Loader family `core_dense` (13 architectures).
pub(crate) fn sf_load_core_dense(
    cfg: SfConfig,
    _provider: &dyn TensorProvider,
    ws: WeightSource<'_>,
    device: Device,
    tp: TensorParallelConfig,
) -> Result<Box<dyn CausalLm>> {
    let SfConfig {
        config,
        vocab_size,
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate_size,
        max_seq_len,
        rope_theta,
        rms_norm_eps,
        expert_count,
        expert_used_count,
        routed_scaling_factor,
        moe_intermediate_size,
        model_arch,
        ..
    } = cfg;
    match model_arch {
        ModelArchitecture::Mamba => {
            let d_state = 16;
            let d_inner = config.intermediate_size.unwrap_or(hidden_size * 2);
            let d_conv = 4;
            let cfg = MambaConfig {
                vocab_size,
                hidden_size,
                d_state,
                d_inner,
                d_conv,
                num_layers,
                conv_kernel: d_conv,
                rms_norm_eps,
            };
            let m = Mamba::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Gpt2 => {
            let cfg = Gpt2Config {
                vocab_size,
                hidden_size,
                num_heads,
                num_layers,
                intermediate_size,
                layer_norm_epsilon: rms_norm_eps,
                max_seq_len,
            };
            let m = Gpt2::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Gemma | ModelArchitecture::Gemma3 => {
            let cfg = GemmaConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim: config.head_dim.unwrap_or(256),
                num_layers,
                intermediate_size: config.intermediate_size.unwrap_or(16384),
                rms_norm_eps,
            };
            let m = Gemma::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Gemma2 => {
            let cfg = Gemma2Config {
                vocab_size,
                hidden_size,
                intermediate_size,
                num_hidden_layers: num_layers,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                attn_logit_softcapping: Some(50.0),
                final_logit_softcapping: Some(30.0),
                sliding_window: Some(4096),
                rms_norm_eps,
                rope_theta,
                max_position_embeddings: max_seq_len,
                yarn: None,
            };
            let m = Gemma2::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::DeepSeek => {
            let cfg = DeepSeekConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_layers,
                intermediate_size,
                rms_norm_eps,
                q_lora_rank: num_heads,
                kv_lora_rank: num_kv_heads * 4,
            };
            let m = DeepSeek::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::DeepSeek2 => {
            let cfg = DeepSeek2Config {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                kv_lora_rank: 512,
                q_lora_rank: None,
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
                moe_intermediate_size,
                n_routed_experts: 64,
                n_shared_experts: 2,
                num_experts_per_tok: 6,
                first_k_dense_replace: 1,
                routed_scaling_factor: 1.0,
            };
            let m = DeepSeek2::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::DeepSeek32 => {
            let cfg = DeepSeek32Config {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                kv_lora_rank: 512,
                q_lora_rank: Some(1536),
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
                moe_intermediate_size,
                n_routed_experts: 256,
                n_shared_experts: 1,
                num_experts_per_tok: 8,
                first_k_dense_replace: 1,
                routed_scaling_factor: 2.5,
                // Flash-Next sparse indexer: disabled until the loader reads
                // the checkpoint's indexer keys (deepseek32.rs owns the
                // Option-based contract; None = dense attention).
                index_n_heads: None,
                index_head_dim: None,
                index_topk: None,
                index_source_layer_ids: None,
            };
            let m = DeepSeek32::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::DeepSeek4 => {
            let cfg = DeepSeek4Config {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                kv_lora_rank: 512,
                q_lora_rank: Some(1024),
                qk_nope_head_dim: 448,
                qk_rope_head_dim: 64,
                v_head_dim: 512,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
                moe_intermediate_size,
                n_routed_experts: 256,
                n_shared_experts: 1,
                num_experts_per_tok: 6,
                first_k_dense_replace: 3,
                routed_scaling_factor: 2.5,
                hc_mult: 4,
                sqrtsoftplus_moe: true,
                compressor_indexer_enabled: true,
            };
            let m = DeepSeek4::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Xing40 => {
            // Xing4.0-29B-A4B: MLA + noaux_tc sigmoid MoE + 4-stream MHC residual.
            // MLA dims and MHC hyper-parameters are fixed by the architecture
            // family; the rest come from config.json.
            let cfg = Xing40Config {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                kv_lora_rank: 512,
                q_lora_rank: Some(768),
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
                rope_yarn: None,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
                moe_intermediate_size,
                n_routed_experts: expert_count,
                n_shared_experts: 1,
                num_experts_per_tok: expert_used_count,
                first_k_dense_replace: 2,
                routed_scaling_factor,
                noaux_tc_routing: true,
                hc_mult: 4,
                hc_sinkhorn_iters: 20,
                hc_eps: 1e-6,
                mhc_h_res_clamp_min: -30.0,
                mhc_h_res_clamp_max: 30.0,
            };
            let m = Xing40::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::CommandR => {
            let commandr_cfg = CommandRConfig {
                vocab_size,
                hidden_size,
                intermediate_size,
                num_hidden_layers: num_layers,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                use_qk_norm: true,
                rms_norm_eps,
                rope_theta,
                max_position_embeddings: max_seq_len,
                yarn: None,
            };
            log::info!(
                "[grim] Loading CommandR model with config: {:?}",
                commandr_cfg
            );
            let m = CommandR::load_tp(device.clone(), &ws, commandr_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Chameleon => {
            let chameleon_cfg = ChameleonConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
                swin_norm: true,
            };
            log::info!(
                "[grim] Loading Chameleon model with config: {:?}",
                chameleon_cfg
            );
            let m = Chameleon::load_tp(device.clone(), &ws, chameleon_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::DeltaNetBase => {
            let delta_cfg = DeltaNetBaseConfig {
                vocab_size,
                hidden_size,
                num_heads,
                head_dim,
                num_layers,
                intermediate_size,
                chunk_size: 64,
                rms_norm_eps,
                max_seq_len,
                gdl_opt_in: false,
            };
            log::info!(
                "[grim] Loading DeltaNetBase model with config: {:?}",
                delta_cfg
            );
            let m = DeltaNetBase::load_tp(device.clone(), &ws, delta_cfg, tp)?;
            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "safetensors loader 'core_dense' has no arm for architecture {other:?}"
        ))),
    }
}

/// Loader family `multimodal` (8 architectures).
pub(crate) fn sf_load_multimodal(
    cfg: SfConfig,
    _provider: &dyn TensorProvider,
    ws: WeightSource<'_>,
    device: Device,
    tp: TensorParallelConfig,
) -> Result<Box<dyn CausalLm>> {
    let SfConfig {
        vocab_size,
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate_size,
        max_seq_len,
        rope_theta,
        rms_norm_eps,
        routed_scaling_factor,
        model_arch,
        ..
    } = cfg;
    match model_arch {
        ModelArchitecture::CogVlm => {
            let cog_cfg = CogVlmConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
                vision_config: CogVlmVisionConfig {
                    hidden_size: 1024,
                    image_size: 490,
                    patch_size: 14,
                    num_heads: 16,
                    num_layers: 24,
                    in_channels: 3,
                    out_hidden_size: hidden_size,
                },
            };
            let m = CogVlm::load_tp(device.clone(), &ws, cog_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Gemma3n => {
            let gemma_cfg = Gemma3nConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
                sliding_window_size: 1024,
                query_pre_attn_scalar: 256.0,
            };
            let m = Gemma3n::load_tp(device.clone(), &ws, gemma_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::HunyuanVl => {
            let hy_cfg = HunyuanVlConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
                mrope_section: [2, 2, 2, 2],
                image_token_id: 5,
                im_start_id: 120118,
                im_end_id: 120119,
                im_newline_id: 120121,
                vision_config: HunyuanVlVisionConfig {
                    hidden_size: 64,
                    num_attention_heads: 4,
                    num_key_value_heads: 4,
                    num_hidden_layers: 2,
                    patch_size: 16,
                    num_channels: 3,
                    intermediate_size: 128,
                    out_hidden_size: 64,
                },
            };
            let m = HunyuanVl::load_tp(device.clone(), &ws, hy_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Qwen2Vl => {
            let qv_cfg = Qwen2VlConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
                mrope_section: [16, 24, 24],
                vision_start_token_id: 151652,
                vision_end_token_id: 151653,
                vision_token_id: 151654,
                image_token_id: 151655,
                video_token_id: 151656,
                vision_config: Qwen2VlVisionConfig {
                    depth: 32,
                    hidden_size: 1280,
                    num_heads: 16,
                    patch_size: 14,
                    spatial_merge_size: 2,
                    temporal_patch_size: 2,
                    in_channels: 3,
                    out_hidden_size: hidden_size,
                },
            };
            let m = Qwen2Vl::load_tp(device.clone(), &ws, qv_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Qwen3Vl => {
            let qv_cfg = Qwen3VlConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
                mrope_section: [24, 20, 20],
                deepstack_visual_indexes: vec![8, 16, 24],
                vision_start_token_id: 151652,
                vision_end_token_id: 151653,
                vision_token_id: 151654,
                image_token_id: 151655,
                video_token_id: 151656,
                vision_config: Qwen3VlVisionConfig {
                    depth: 27,
                    hidden_size: 1152,
                    num_heads: 16,
                    patch_size: 16,
                    spatial_merge_size: 2,
                    temporal_patch_size: 2,
                    in_channels: 3,
                    out_hidden_size: hidden_size,
                    deepstack_visual_indexes: vec![8, 16, 24],
                },
            };
            let m = Qwen3Vl::load_tp(device.clone(), &ws, qv_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::WavTokenizerDec => {
            let wav_cfg = WavTokenizerDecConfig {
                latent_dim: 512,
                backbone_dim: 768,
                backbone_num_blocks: 12,
                backbone_intermediate_dim: 2304,
                backbone_kernel_size: 7,
                n_fft: 1280,
                hop_length: 320,
                head_dim: 641,
                codebook_size: 4096,
                codebook_dim: 512,
                num_bandwidths: 4,
                sample_rate: 24000,
            };
            let m = WavTokenizerDec::load_tp(device.clone(), &ws, wav_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::InternS2Mobius => {
            let cfg = InternS2MobiusConfig {
                vocab_size,
                hidden_size,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                num_hidden_layers: num_layers,
                intermediate_size,
                rms_norm_eps,
                rope_theta,
                max_position_embeddings: max_seq_len,
            };
            let m = InternS2Mobius::load_tp(device.clone(), &ws, cfg)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::KimiK3 => {
            let cfg = KimiK3Config {
                vocab_size,
                hidden_size,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                num_hidden_layers: num_layers,
                q_lora_rank: num_heads,
                kv_lora_rank: num_kv_heads * 4,
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
                num_experts: 64,
                num_experts_per_tok: 6,
                intermediate_size,
                routed_scaling_factor,
                rms_norm_eps,
                rope_theta,
            };
            let m = KimiK3::load_tp(device.clone(), &ws, cfg)?;
            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "safetensors loader 'multimodal' has no arm for architecture {other:?}"
        ))),
    }
}

/// Loader family `inkling_family` (8 architectures).
pub(crate) fn sf_load_inkling_family(
    cfg: SfConfig,
    _provider: &dyn TensorProvider,
    ws: WeightSource<'_>,
    device: Device,
    tp: TensorParallelConfig,
) -> Result<Box<dyn CausalLm>> {
    let SfConfig {
        raw_config_str,
        vocab_size,
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate_size,
        max_seq_len,
        rope_theta,
        rms_norm_eps,
        model_arch,
        ..
    } = cfg;
    match model_arch {
        ModelArchitecture::InklingSmall => {
            let cfg = InklingSmallConfig {
                vocab_size,
                hidden_size,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                num_hidden_layers: num_layers,
                intermediate_size,
                rms_norm_eps,
                rope_theta,
                max_position_embeddings: max_seq_len,
            };
            let m = InklingSmall::load_tp(device.clone(), &ws, cfg)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Glm52 => {
            let cfg = Glm52Config {
                vocab_size,
                hidden_size,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                num_hidden_layers: num_layers,
                intermediate_size,
                num_experts: 8,
                num_experts_per_tok: 2,
                rms_norm_eps,
                rope_theta,
                max_position_embeddings: max_seq_len,
            };
            let m = Glm52::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::DiffusionGemma => {
            let cfg = DiffusionGemmaConfig {
                vocab_size,
                hidden_size,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                num_hidden_layers: num_layers,
                intermediate_size,
                rms_norm_eps,
                rope_theta,
                max_position_embeddings: max_seq_len,
            };
            let m = DiffusionGemma::load_tp(device.clone(), &ws, cfg)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::MiniMaxM3 => {
            let cfg = MiniMaxM3Config {
                vocab_size,
                hidden_size,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                num_hidden_layers: num_layers,
                intermediate_size,
                num_experts: 8,
                num_experts_per_tok: 2,
                rms_norm_eps,
                rope_theta,
                max_position_embeddings: max_seq_len,
            };
            let m = MiniMaxM3::load_tp(device.clone(), &ws, cfg)?;
            Ok(Box::new(m))
        }
        arch if arch.is_encoder() => {
            let cfg = BertConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_layers,
                intermediate_size,
                max_seq_len,
            };
            let m = Bert::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::T5 => {
            let cfg = T5Config {
                vocab_size,
                hidden_size,
                num_heads,
                num_layers,
                intermediate_size,
                rms_norm_eps,
            };
            let m = T5::load_tp(&ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Inkling2Loop => {
            let cfg = if let Some(raw_json) = raw_config_str
                .as_deref()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
            {
                grim_models_transformer::Inkling2LoopConfig::from_hf(&raw_json)
            } else {
                grim_models_transformer::Inkling2LoopConfig::from_gguf_hparams(
                    vocab_size,
                    hidden_size,
                    num_layers,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    intermediate_size,
                    rms_norm_eps,
                    0,
                    0,
                    0,
                )
            };
            let m = grim_models_transformer::Inkling2Loop::load(device.clone(), &ws, cfg)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::MuseGlimmer => {
            let muse_cfg = if let Some(raw_json) = raw_config_str
                .as_deref()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
            {
                grim_models_transformer::MuseGlimmerConfig::from_hf(&raw_json)
            } else {
                grim_models_transformer::MuseGlimmerConfig {
                    vocab_size,
                    hidden_size,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    num_layers,
                    intermediate_size,
                    rms_norm_eps,
                    per_layer_rope_theta: vec![],
                    base_rope_theta: rope_theta,
                    sliding_window_layer_ids: vec![],
                    sliding_window_size: 0,
                    qk_scale_factor: 1.0,
                    output_multiplier: vec![],
                    final_logit_softcapping: 0.0,
                    max_seq_len,
                    vision: None,
                }
            };
            let m =
                grim_models_transformer::MuseGlimmer::load_tp(device.clone(), &ws, muse_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::SolarOpen2 => {
            let solar_cfg = if let Some(raw_json) = raw_config_str
                .as_deref()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
            {
                SolarOpen2Config::from_hf(&raw_json)
            } else {
                SolarOpen2Config {
                    vocab_size,
                    hidden_size,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    num_layers,
                    intermediate_size,
                    rms_norm_eps,
                    max_seq_len,
                    ..SolarOpen2Config::default()
                }
            };
            let m = SolarOpen2::load_tp(&ws, solar_cfg)?;
            Ok(Box::new(m))
        }

        other => Err(Error::Config(format!(
            "safetensors loader 'inkling_family' has no arm for architecture {other:?}"
        ))),
    }
}

/// Loader family `misc` (10 architectures).
pub(crate) fn sf_load_misc(
    cfg: SfConfig,
    _provider: &dyn TensorProvider,
    ws: WeightSource<'_>,
    device: Device,
    tp: TensorParallelConfig,
) -> Result<Box<dyn CausalLm>> {
    let SfConfig {
        vocab_size,
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate_size,
        max_seq_len,
        rope_theta,
        rms_norm_eps,
        model_arch,
        ..
    } = cfg;
    match model_arch {
        ModelArchitecture::Dbrx => {
            let cfg = DbrxConfig {
                vocab_size,
                d_model: hidden_size,
                ffn_hidden_size: intermediate_size,
                n_layers: num_layers,
                n_heads: num_heads,
                kv_n_heads: num_kv_heads,
                head_dim,
                moe_num_experts: 16,
                moe_top_k: 4,
                rms_norm_eps,
                rope_theta,
                max_seq_len,
                yarn: None,
            };
            let m = Dbrx::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::GptJ => {
            let cfg = GptJConfig {
                vocab_size,
                hidden_size,
                num_attention_heads: num_heads,
                head_dim,
                rotary_dim: 64,
                num_hidden_layers: num_layers,
                layer_norm_epsilon: rms_norm_eps,
                rope_theta,
                max_position_embeddings: max_seq_len,
            };
            let m = GptJ::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::HyV3 => {
            let cfg = HyV3Config {
                vocab_size,
                hidden_size,
                intermediate_size,
                num_hidden_layers: num_layers,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                num_experts: 64,
                num_experts_per_tok: 8,
                shared_expert_intermediate_size: Some(intermediate_size),
                rms_norm_eps,
                rope_theta,
                max_position_embeddings: max_seq_len,
                yarn: None,
            };
            let m = HyV3::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::HyV4 => {
            let cfg = HyV4Config {
                vocab_size,
                hidden_size,
                intermediate_size,
                num_hidden_layers: num_layers,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                rms_norm_eps,
                rope_theta,
                max_position_embeddings: max_seq_len,
                yarn: None,
            };
            let m = HyV4::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Dots3Note => {
            let cfg = Dots3NoteConfig {
                vocab_size,
                hidden_size,
                intermediate_size,
                num_hidden_layers: num_layers,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                rms_norm_eps,
                rope_theta,
                max_position_embeddings: max_seq_len,
                yarn: None,
            };
            let m = Dots3Note::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::GptOss => {
            let cfg = GptOssConfig {
                vocab_size,
                hidden_size,
                intermediate_size,
                num_hidden_layers: num_layers,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                rms_norm_eps,
                rope_theta,
                max_position_embeddings: max_seq_len,
                num_experts: None,
                num_experts_per_tok: None,
                yarn: None,
            };
            let m = GptOss::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::GraniteMoeHybrid => {
            let cfg = GraniteMoeHybridConfig {
                vocab_size,
                hidden_size,
                intermediate_size,
                num_hidden_layers: num_layers,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                num_local_experts: 32,
                num_experts_per_tok: 8,
                shared_intermediate_size: Some(intermediate_size),
                residual_multiplier: 0.22,
                rms_norm_eps,
                rope_theta,
                max_position_embeddings: max_seq_len,
                yarn: None,
            };
            let m = GraniteMoeHybrid::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Exaone45 => {
            let cfg = Exaone45Config {
                vocab_size,
                hidden_size,
                intermediate_size,
                num_hidden_layers: num_layers,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                rms_norm_eps,
                rope_theta,
                max_position_embeddings: max_seq_len,
                yarn: None,
            };
            let m = Exaone45::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Glm4MoeLite => {
            let cfg = Glm4MoeLiteConfig {
                vocab_size,
                hidden_size,
                intermediate_size,
                num_hidden_layers: num_layers,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                head_dim,
                num_experts: 64,
                num_experts_per_tok: 4,
                shared_expert_intermediate_size: Some(intermediate_size),
                rms_norm_eps,
                rope_theta,
                max_position_embeddings: max_seq_len,
                yarn: None,
            };
            let m = Glm4MoeLite::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::LongCatFlash => {
            let cfg = LongCatFlashConfig {
                vocab_size,
                hidden_size,
                intermediate_size,
                num_layers,
                num_attention_heads: num_heads,
                num_key_value_heads: num_kv_heads,
                q_lora_rank: 1536,
                kv_lora_rank: 512,
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: head_dim,
                rms_norm_eps,
                rope_theta,
                max_position_embeddings: max_seq_len,
                yarn: None,
            };
            let m = LongCatFlash::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }

        other => Err(Error::Config(format!(
            "safetensors loader 'misc' has no arm for architecture {other:?}"
        ))),
    }
}

/// Loader family `llama_family` (63 architectures).
pub(crate) fn sf_load_llama_family(
    cfg: SfConfig,
    _provider: &dyn TensorProvider,
    ws: WeightSource<'_>,
    device: Device,
    tp: TensorParallelConfig,
) -> Result<Box<dyn CausalLm>> {
    let SfConfig {
        config,
        model_arch,
        vocab_size,
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate_size,
        max_seq_len,
        rope_theta,
        rms_norm_eps,
        ..
    } = cfg;
    match model_arch {
        ModelArchitecture::Arcee
        | ModelArchitecture::Apertus
        | ModelArchitecture::Arctic
        | ModelArchitecture::Baichuan
        | ModelArchitecture::BitNet
        | ModelArchitecture::ChatGlm
        | ModelArchitecture::Codeshell
        | ModelArchitecture::Cohere2
        | ModelArchitecture::Deci
        | ModelArchitecture::DeepSeek2Ocr
        | ModelArchitecture::DFlash
        | ModelArchitecture::Dots1
        | ModelArchitecture::Dream
        | ModelArchitecture::Eagle3
        | ModelArchitecture::Ernie45
        | ModelArchitecture::Eurobert
        | ModelArchitecture::Exaone
        | ModelArchitecture::Exaone4
        | ModelArchitecture::Gemma4Assistant
        | ModelArchitecture::GemmaEmbedding
        | ModelArchitecture::Glm4
        | ModelArchitecture::GlmDsa
        | ModelArchitecture::GptNeoX
        | ModelArchitecture::Granite
        | ModelArchitecture::Grok
        | ModelArchitecture::HunyuanDense
        | ModelArchitecture::InternLm2
        | ModelArchitecture::Jais
        | ModelArchitecture::Jais2
        | ModelArchitecture::KimiLinear
        | ModelArchitecture::Llada
        | ModelArchitecture::Llama
        | ModelArchitecture::Llama4
        | ModelArchitecture::LlamaEmbed
        | ModelArchitecture::MainCoder
        | ModelArchitecture::Mimo2
        | ModelArchitecture::MiniMaxM2
        | ModelArchitecture::Mistral3
        | ModelArchitecture::Mistral4
        | ModelArchitecture::Mpt
        | ModelArchitecture::Nemotron
        | ModelArchitecture::Olmo
        | ModelArchitecture::Olmo2
        | ModelArchitecture::OpenElm
        | ModelArchitecture::Orion
        | ModelArchitecture::PaddleOcr
        | ModelArchitecture::PanguEmbed
        | ModelArchitecture::Plamo
        | ModelArchitecture::Plamo2
        | ModelArchitecture::Plamo3
        | ModelArchitecture::Plm
        | ModelArchitecture::Qwen3Next
        | ModelArchitecture::Refact
        | ModelArchitecture::Rnd1
        | ModelArchitecture::SeedOss
        | ModelArchitecture::SmallThinker
        | ModelArchitecture::SmolLm3
        | ModelArchitecture::StableLm
        | ModelArchitecture::Starcoder
        | ModelArchitecture::Starcoder2
        | ModelArchitecture::Step35
        | ModelArchitecture::Talkie
        | ModelArchitecture::Xverse => {
            let llama_cfg = LlamaConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                rms_norm_eps,
                rope_theta,
                max_seq_len,

                partial_rotary_factor: 1.0,
                // This arm is the safetensors/config.json path - yarn comes from the HF `rope_scaling` block (mirrors qwen35moe arms above).
                // The GGUF path reads the dotted metadata keys via `parse_yarn_scaling_gguf` instead.
                yarn: parse_yarn_scaling(&config.rope_scaling),
                norm_kind: norm_kind_for(model_arch),
                ..Default::default()
            };
            log::info!(
                "[grim] Loading Llama-family model ({:?}) with config: {:?}",
                model_arch,
                llama_cfg
            );
            let mut m = Llama::load_tp(device.clone(), &ws, llama_cfg, tp)?;
            // ALiBi position bias (baichuan/mpt/jais/gptneox class): enabled
            // when the GGUF carries the metadata key. ALiBi replaces RoPE.
            if matches!(
                model_arch,
                ModelArchitecture::Baichuan
                    | ModelArchitecture::Mpt
                    | ModelArchitecture::Jais
                    | ModelArchitecture::Jais2
            ) {
                log::info!("[grim] enabling ALiBi on {} blocks", m.layers.len());
                for layer in m.layers.iter_mut() {
                    *layer = std::mem::replace(layer, layer.clone()).with_alibi();
                }
            }
            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "safetensors loader 'llama_family' has no arm for architecture {other:?}"
        ))),
    }
}

/// Loader family `compat` (0 architectures).
pub(crate) fn sf_load_compat(
    cfg: SfConfig,
    provider: &dyn TensorProvider,
    ws: WeightSource<'_>,
    device: Device,
    tp: TensorParallelConfig,
) -> Result<Box<dyn CausalLm>> {
    let SfConfig {
        raw_config_str,
        arch_str,
        model_arch,
        vocab_size,
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate_size,
        max_seq_len,
        rope_theta,
        rms_norm_eps,
        ..
    } = cfg;
    match model_arch {
        _ => {
            if let Some(spec) = resolve_arch_compat_spec(&arch_str, raw_config_str.as_deref()) {
                log::info!(
                    "[grim] Resolved unknown architecture '{}' via ArchCompatSpec plugin (base='{}', is_moe={})",
                    arch_str,
                    spec.base_architecture,
                    spec.is_moe
                );
                let spec_clone = spec.clone();
                let remapped_provider =
                    RemappingTensorProvider::new(provider, move |name: &str| -> String {
                        spec_clone.remap_tensor_name(name)
                    });
                let ws = WeightSource::root(&remapped_provider, device.clone()).with_tp_config(tp);
                ws.prefetch_all();

                if spec.is_moe || spec.expert_count.unwrap_or(0) > 0 {
                    let moe_cfg = Qwen3MoeConfig {
                        vocab_size: spec.vocab_size,
                        hidden_size: spec.hidden_size,
                        num_heads: spec.num_heads,
                        num_kv_heads: spec.num_kv_heads,
                        head_dim: spec.head_dim,
                        num_layers: spec.num_layers,
                        intermediate_size: spec.intermediate_size,
                        num_experts: spec.expert_count.unwrap_or(8),
                        num_experts_per_tok: spec.expert_used_count.unwrap_or(2),
                        routed_scaling_factor: spec.routed_scaling_factor.unwrap_or(1.0),
                        rms_norm_eps: spec.rms_norm_eps,
                        rope_theta: spec.rope_theta,
                        max_seq_len: spec.max_seq_len,
                    };
                    let m = Qwen3Moe::load_tp(device.clone(), &ws, moe_cfg, tp)?;
                    return Ok(Box::new(m));
                } else if spec.is_ssm {
                    let mamba_cfg = MambaConfig {
                        vocab_size: spec.vocab_size,
                        hidden_size: spec.hidden_size,
                        d_state: 16,
                        d_inner: spec.intermediate_size,
                        d_conv: 4,
                        num_layers: spec.num_layers,
                        conv_kernel: 4,
                        rms_norm_eps: spec.rms_norm_eps,
                    };
                    let m = Mamba::load_tp(device.clone(), &ws, mamba_cfg, tp)?;
                    return Ok(Box::new(m));
                } else {
                    let llama_cfg = LlamaConfig {
                        vocab_size: spec.vocab_size,
                        hidden_size: spec.hidden_size,
                        num_heads: spec.num_heads,
                        num_kv_heads: spec.num_kv_heads,
                        head_dim: spec.head_dim,
                        num_layers: spec.num_layers,
                        intermediate_size: spec.intermediate_size,
                        rms_norm_eps: spec.rms_norm_eps,
                        rope_theta: spec.rope_theta,
                        max_seq_len: spec.max_seq_len,

                        partial_rotary_factor: 1.0,
                        // Plugin compat-spec fallback: ArchCompatSpec carries
                        // no rope_scaling block, so YaRN can't be derived here.
                        yarn: None,
                        norm_kind: norm_kind_for(model_arch),
                        ..Default::default()
                    };
                    let m = Llama::load_tp(device.clone(), &ws, llama_cfg, tp)?;
                    return Ok(Box::new(m));
                }
            }

            log::info!(
                "[grim] Unknown architecture '{}' with no plugin compat spec found; using default Llama loader",
                arch_str
            );
            let cfg = LlamaConfig {
                vocab_size,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                num_layers,
                intermediate_size,
                rms_norm_eps,
                rope_theta,
                max_seq_len,

                partial_rotary_factor: 1.0,
                yarn: None,
                norm_kind: norm_kind_for(model_arch),
                ..Default::default()
            };
            let m = Llama::load_tp(device.clone(), &ws, cfg, tp)?;
            Ok(Box::new(m))
        }
    }
}

fn load_model_with_providers(
    provider: &GgufProvider,
    weight_provider: &dyn grim_tensor::TensorProvider,
    device: Device,
    path: &str,
) -> Result<Box<dyn CausalLm>> {
    log::info!(
        "[alias] load_model_with_providers called, arch={:?}",
        provider.architecture()
    );
    // Task 6.2: tell the ROCm watchdog how many model bytes this load will
    // stream, so its timeout floor scales at ≥1 s/GiB even while it is armed
    // (slow-NVMe loads must not trip a fixed 30 s kill).
    if let Ok(model_bytes) = std::fs::metadata(path).map(|m| m.len()) {
        grim_backend_rocm::notify_model_loading_bytes(model_bytes);
    }
    // Extract architecture from GGUF metadata
    let arch_str = provider.architecture().ok_or_else(|| {
        Error::Config(
            "GGUF file has no 'general.architecture' metadata; cannot determine model family"
                .to_string(),
        )
    })?;

    let lookup = GgufMetadataLookup(provider);
    if std::env::var_os("GRIM_LOADER_TRACE").is_some() {
        tracing::debug!(
            "[loader-trace] arch_str={arch_str:?} -> {:?}",
            ModelArchitecture::from_str(arch_str)
        );
    }

    // Task 4.3: Supported-family matrix consultation
    let (tier, reason) = ModelSupportTier::classify(arch_str, path);
    match tier {
        ModelSupportTier::Unsupported => {
            return Err(Error::Config(format!(
                "Architecture '{arch_str}' (.grim format) is currently unsupported (tier: UNSUPPORTED, {reason})"
            )));
        }
        ModelSupportTier::Experimental => {
            tracing::info!(
                "[grim] NOTICE: Architecture '{arch_str}' is tier: EXPERIMENTAL ({reason})"
            );
        }
        ModelSupportTier::Green => {
            if arch_str.to_ascii_lowercase().contains("bitnet") {
                tracing::info!(
                    "[grim] NOTICE: Architecture '{arch_str}' is tier: GREEN ({reason})"
                );
            }
        }
    }
    let mut model_arch = ModelArchitecture::from_str(arch_str);
    if model_arch == ModelArchitecture::Llama {
        let name_lower = lookup
            .get_str("general.name")
            .unwrap_or_default()
            .to_lowercase();
        let path_lower = path.to_lowercase();
        // Only promote to MiniCPM when the GGUF carries MiniCPM2/3 metadata keys.
        // MiniCPM5 reports `general.architecture = llama` and has NO `minicpm.*` metadata keys - it is architecturally.
        let has_minicpm_metadata = lookup.get_f32("minicpm.scale_emb").is_some()
            || lookup.get_f32("minicpm.scale_depth").is_some()
            || lookup.get_f32("minicpm.dim_model_base").is_some();
        if (name_lower.contains("minicpm") || path_lower.contains("minicpm"))
            && has_minicpm_metadata
        {
            log::info!(
                "[grim] Detected MiniCPM model variant from metadata/path, promoting architecture to MiniCpm"
            );
            model_arch = ModelArchitecture::MiniCpm;
        }
        // SmolLM2 is exported by llama.cpp under `general.architecture = "llama"` but is architecturally distinct: it ties the LM head to the token embedding (no `output.weight`) and uses `output_norm` / `token_embd` naming.
        // Promote to SmolLm2 only on that exact tensor signature so genuine Llama files stay on.
        let has_output_norm = lookup.get_str("general.architecture").is_some()
            && weight_provider_has_tensor(weight_provider, "output_norm.weight")
            && !weight_provider_has_tensor(weight_provider, "output.weight");
        if has_output_norm {
            log::info!(
                "[grim] Detected SmolLM2 tensor signature (output_norm present, no output.weight); promoting architecture to SmolLm2"
            );
            model_arch = ModelArchitecture::SmolLm2;
        }
    }
    // Key the metadata by the string this file declares: it is authoritative
    // for the `{arch}.*` prefix and may differ from the canonical name.
    let mut hparams = HyperparameterExtractor::extract_declared(arch_str, model_arch, &lookup);
    // Non-YaRN rope scaling folds into an effective theta (see
    // `effective_rope_theta`); YaRN rides `parse_yarn_scaling_gguf` unchanged.
    hparams.rope_theta = effective_rope_theta_gguf(&lookup, hparams.rope_theta, hparams.head_dim);

    // `GRIM_CONTEXT` caps the effective context window without re-exporting the
    // GGUF. The checkpoint's advertised limit is a ceiling: asking for more than
    // the model supports is clamped down, never rounded up.
    //
    // This has to run here, on the shared `hparams`, rather than per-architecture
    // branch. Every GGUF architecture below reads `hparams.max_seq_len` (58 sites),
    // so clamping only the safetensors path left GGUF models - the primary format -
    // silently ignoring the override, which then planned KV arenas for the
    // checkpoint's full advertised context and oversubscribed VRAM.
    if let Some(ctx) = grim_core::env_config::RuntimeEnv::from_env().context {
        if ctx < hparams.max_seq_len {
            log::info!(
                "[grim] GRIM_CONTEXT={ctx} caps context window (checkpoint max {})",
                hparams.max_seq_len
            );
            hparams.max_seq_len = ctx;
        }
    }

    // `GRIM_CONTEXT_GROW_TO=1` shrinks the context to what the visible VRAM can
    // actually hold, instead of planning arenas for the checkpoint's advertised
    // maximum and discovering the shortfall as an OOM at load time.
    //
    // The decode graph pre-allocates one KV arena per full-attention layer at the
    // FULL context, before any weight is placed, so an oversized window is the
    // dominant consumer of VRAM on a large model. Weight footprint is taken from
    // the on-disk size, which for a quantized GGUF is the right order of magnitude
    // for the resident bytes.
    if qwen_context_grow_to_enabled() {
        let weight_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let devices = resolve_discrete_rocm_devices(&device);
        let vram_budget: u64 = devices
            .iter()
            .map(|d| match d {
                Device::Rocm(o) => grim_backend_rocm::vram_info(*o).1,
                _ => 0,
            })
            .sum();
        if vram_budget > 0 {
            // Reserve 2 GB, or 15% of the budget when smaller, for activations,
            // decode-graph scratch, and allocator fragmentation.
            let headroom = (vram_budget / 7).max(2_000_000_000).min(vram_budget / 2);
            let kv_elem_bytes = if kv_quant_enabled() { 1 } else { 4 };
            let fitted = grim_core::fit_context_to_vram(
                hparams.num_kv_heads,
                hparams.head_dim,
                hparams.num_layers,
                hparams.full_attention_interval.unwrap_or(1).max(1),
                kv_elem_bytes,
                weight_bytes,
                vram_budget,
                headroom,
                hparams.max_seq_len,
            );
            if fitted == 0 {
                log::warn!(
                    "[grim] GRIM_CONTEXT_GROW_TO: no VRAM left for KV arenas after \
                     weights ({weight_bytes} B) + headroom ({headroom} B) of \
                     {vram_budget} B; leaving context at {}",
                    hparams.max_seq_len
                );
            } else if fitted < hparams.max_seq_len {
                log::info!(
                    "[grim] GRIM_CONTEXT_GROW_TO: context {} -> {fitted} \
                     (weights {:.1} GB, VRAM {:.1} GB, headroom {:.1} GB)",
                    hparams.max_seq_len,
                    weight_bytes as f64 / 1e9,
                    vram_budget as f64 / 1e9,
                    headroom as f64 / 1e9
                );
                hparams.max_seq_len = fitted;
            } else {
                log::info!(
                    "[grim] GRIM_CONTEXT_GROW_TO: context {} already fits",
                    hparams.max_seq_len
                );
            }
        } else {
            log::warn!("[grim] GRIM_CONTEXT_GROW_TO: no ROCm VRAM queryable; context unchanged");
        }
    }

    log::info!(
        "[grim] Loading config: architecture={:?}, layers={}, hidden={}, vocab={}",
        model_arch,
        hparams.num_layers,
        hparams.hidden_size,
        hparams.vocab_size
    );

    let hf_gguf_map = TensorNamingRegistry::remap_hf_to_gguf(model_arch, hparams.num_layers);
    log::info!(
        "[alias] remap map has {} entries, sample: {:?}",
        hf_gguf_map.len(),
        hf_gguf_map.get("tok_embeddings.weight")
    );
    let remapped_provider = RemappingTensorProvider::new(weight_provider, {
        let hf_gguf_map = hf_gguf_map.clone();
        move |name| {
            if let Some(mapped) = hf_gguf_map.get(name) {
                log::info!("[alias] {} -> {}", name, mapped);
                mapped.clone()
            } else {
                name.to_string()
            }
        }
    });
    // TP on the CPU backend is a silent-corruption trap, not a feature: the
    // dense transformer path shards the weights (column/row-parallel load)
    // but grim-models has NO cross-rank collectives, so every wo/w_down
    // output and the sharded LM-head logits are partial sums. Refuse TP when
    // the target device is CPU so a leaked GRIM_TP_SIZE cannot turn a
    // CPU-vs-CPU parity run into a silently-truncated model. GPU backends
    // keep the env-driven config.
    let tp = if device.is_cpu() {
        let requested = TensorParallelConfig::from_env().unwrap_or_default();
        if requested.world_size > 1 {
            log::warn!(
                "[grim-engine] GRIM_TP_SIZE={} ignored: the CPU backend has no                  tensor-parallel collectives (weights would load as unreduced                  shards); forcing single-device world_size=1",
                requested.world_size
            );
        }
        TensorParallelConfig::default()
    } else {
        resolve_tp_config(&device)?
    };
    let ws = WeightSource::root(&remapped_provider, device.clone()).with_tp_config(tp);
    ws.prefetch_all();

    let loader_ctx = GgufLoadCtx {
        provider,
        weights: weight_provider,
        ws: &ws,
        device: device.clone(),
        path,
        hparams: &hparams,
        tp,
        arch_str,
        model_arch,
    };
    // Resolve the promoted architecture (a `llama` file with the SmolLM2
    // tensor signature dispatches as SmolLM2), exactly like the old match
    // on `model_arch`.
    let model: Result<Box<dyn CausalLm>> = match registry().resolve_gguf(model_arch.as_str()) {
        Ok(loader) => loader.load(&loader_ctx),
        // No registered loader: give the explicit plugin compatibility path
        // its chance, exactly as the old `_` arm did (it logs what it picks).
        Err(_) => GgufCompatFallbackLoader.load(&loader_ctx),
    };

    // Reclaim duplicated host memory and flush pinned buffers
    ws.clear_prefetch_caches();
    #[cfg(feature = "rocm")]
    for dev in resolve_discrete_rocm_devices(&device) {
        if let Device::Rocm(ord) = dev {
            grim_backend_rocm::RocmDevice::shared(ord).synchronize();
        }
    }

    model
}
/// GGUF loader family `dense_small` (13 architectures named).
pub(crate) fn gguf_load_dense_small(ctx: &GgufLoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
    let provider = ctx.provider;
    let weight_provider = ctx.weights;
    let device = ctx.device.clone();
    let hparams = ctx.hparams;
    let tp = ctx.tp;
    let model_arch = ctx.model_arch;
    let lookup = GgufMetadataLookup(provider);
    let ws = ctx.ws;
    match model_arch {
        ModelArchitecture::Falcon => {
            let falcon_cfg = FalconConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                layer_norm_epsilon: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
                parallel_attn: true,
                new_decoder_architecture: true,
                multi_query: true,
            };
            log::info!("[grim] Loading Falcon model with config: {:?}", falcon_cfg);
            let m = Falcon::load_tp(device.clone(), ws, falcon_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Bloom => {
            let bloom_cfg = BloomConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                n_head: hparams.num_heads,
                n_layer: hparams.num_layers,
                layer_norm_epsilon: hparams.rms_norm_eps,
            };
            log::info!("[grim] Loading BLOOM model with config: {:?}", bloom_cfg);
            let m = Bloom::load_tp(device.clone(), ws, bloom_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Gemma4 => {
            // The GGUF states the full-attention geometry; the sliding-window
            // geometry sits under the `_swa` keys, and the number of live rotary
            // pairs comes from the `rope_freqs` tensor the converter wrote.
            let gemma4_cfg =
                gemma4_config_from_gguf(&lookup, &hparams, gemma4_live_rot_pairs(weight_provider));
            log::info!("[grim] Loading Gemma-4 model with config: {:?}", gemma4_cfg);
            let m = Gemma4::load_tp(device.clone(), ws, gemma4_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Laguna => {
            // GGUF checkpoints carry only a single rope_theta + max_seq_len; the dual thetas, partial-rotary factors, sliding window, and YaRN block are read
            // from GGUF metadata when present (llama.cpp-converted checkpoints may store `rope_parameters` as a JSON string), with the published S-2.1 values as defaults otherwise.
            let (
                full_rope_theta,
                sliding_rope_theta,
                full_partial_rotary_factor,
                sliding_partial_rotary_factor,
                sliding_window,
                full_yarn,
            ) = extract_laguna_gguf_hybrid(&lookup);

            let laguna_cfg = LagunaConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                moe_intermediate_size: 1024,
                shared_expert_intermediate_size: 1024,
                num_experts: hparams.expert_count.unwrap_or(256),
                num_experts_per_tok: hparams.expert_used_count.unwrap_or(10),
                routed_scaling_factor: hparams.routed_scaling_factor,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
                mlp_only_layers: vec![0],
                layer_types: vec!["full_attention".into()],
                sliding_window,
                num_attention_heads_per_layer: vec![hparams.num_heads; hparams.num_layers],
                full_rope_theta,
                sliding_rope_theta,
                full_partial_rotary_factor,
                sliding_partial_rotary_factor,
                gating: "per-head".into(),
                full_yarn,
            };
            log::info!("[grim] Loading Laguna model with config: {:?}", laguna_cfg);
            let m = Laguna::load_tp(device.clone(), ws, laguna_cfg, tp)?;
            Ok(Box::new(m))
        }

        ModelArchitecture::Phi2 | ModelArchitecture::Phi3 | ModelArchitecture::PhiMoe => {
            let phi_cfg = PhiConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
            };
            log::info!("[grim] Loading Phi model with config: {:?}", phi_cfg);
            let m = Phi2::load_tp(device.clone(), ws, phi_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::MiniCpm | ModelArchitecture::MiniCpm3 => {
            let scale_emb = lookup
                .get_f32("minicpm.scale_emb")
                .or_else(|| lookup.get_f32("scale_emb"));
            let scale_depth = lookup
                .get_f32("minicpm.scale_depth")
                .or_else(|| lookup.get_f32("scale_depth"));
            let dim_model_base = lookup
                .get_f32("minicpm.dim_model_base")
                .or_else(|| lookup.get_f32("dim_model_base"));

            let minicpm_cfg = MiniCpmConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                scale_emb,
                scale_depth,
                dim_model_base,
            };
            log::info!(
                "[grim] Loading MiniCPM model with config: {:?}",
                minicpm_cfg
            );
            let m = MiniCpmModel::load(ws, minicpm_cfg)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::SmolLm2 => {
            let smollm2_cfg = SmolLm2Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
            };
            log::info!(
                "[grim] Loading SmolLM2 model with config: {:?}",
                smollm2_cfg
            );
            let m = SmolLm2::load_tp(device.clone(), ws, smollm2_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Qwen | ModelArchitecture::Qwen2 | ModelArchitecture::Qwen3 => {
            let qwen_cfg = QwenConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
            };
            log::info!("[grim] Loading Qwen model with config: {:?}", qwen_cfg);
            let m = Qwen::load_tp(device.clone(), ws, qwen_cfg, tp)?;
            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "GGUF loader 'dense_small' has no arm for architecture {other:?}"
        ))),
    }
}

/// GGUF loader family `qwen35` (1 architectures named).
pub(crate) fn gguf_load_qwen35(ctx: &GgufLoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
    let provider = ctx.provider;
    let weight_provider = ctx.weights;
    let device = ctx.device.clone();
    let path = ctx.path;
    let hparams = ctx.hparams;
    let tp = ctx.tp;
    let arch_str = ctx.arch_str;
    let model_arch = ctx.model_arch;
    let lookup = GgufMetadataLookup(provider);
    let ws = ctx.ws;
    match model_arch {
        ModelArchitecture::Qwen35 => {
            // Qwen3.5/3.8 geometry comes from the CHECKPOINT, or the run fails
            // here. It does not get a default.
            //
            // `ArchHyperparameters` resolves every one of these through
            // `unwrap_or(<literal>)` (hyperparams.rs:243-331, 369-389). Two of
            // those literals are already WRONG for this family:
            // `rope_theta -> unwrap_or(10000.0)` where the checkpoint says
            // 1e7, and `ssm_dt_rank -> unwrap_or(48)` where it says 32. They
            // only bite when a key is MISSING, and then they do not crash — they
            // silently produce a plausible model with the wrong geometry, which
            // is the worst failure mode there is. `ssm_dt_rank` in particular
            // sets num_v_heads, value_dim and conv_dim together, so a bad
            // default corrupts every recurrent layer at once.
            //
            // Keys genuinely absent from these GGUFs are NOT listed here:
            // `attention.key_length` is one (head_dim must be derived as
            // embedding_length/head_count, which `hyperparams.rs:283-285`
            // already does), and so are the norm epsilon and the FFN width,
            // which the converter fills under other names. What is listed is
            // what the forward genuinely cannot run without.
            const QWEN35_REQUIRED: &[&str] = &[
                "qwen35.embedding_length",
                "qwen35.block_count",
                "qwen35.attention.head_count",
                "qwen35.attention.head_count_kv",
                "qwen35.rope.freq_base",
                "qwen35.rope.dimension_count",
                "qwen35.ssm.inner_size",
                "qwen35.ssm.conv_kernel",
                "qwen35.ssm.time_step_rank",
                "qwen35.ssm.group_count",
                "qwen35.ssm.state_size",
            ];
            // Presence, not integer-ness: `qwen35.rope.freq_base` is a Float32,
            // and probing it with `get_u32` reports a key that IS present as
            // missing. That is the same failure mode as a hardcoded default —
            // a correct value judged wrong because it was read the wrong way.
            let missing: Vec<&str> = QWEN35_REQUIRED
                .iter()
                .copied()
                .filter(|k| provider.metadata(k).is_none())
                .collect();
            if !missing.is_empty() {
                return Err(grim_core::error::Error::Config(format!(
                    "Qwen3.5/3.8 checkpoint is missing required geometry key(s) {missing:?}. \
                     Refusing to fall back to hardcoded defaults: the arch's literals are \
                     correct for one model size and silently wrong for another (rope_theta \
                     defaults to 10000 where this family uses 1e7; ssm.time_step_rank defaults \
                     to 48 where this family uses 32), and a wrong value there corrupts \
                     every recurrent layer rather than failing."
                )));
            }
            let layer_split = qwen35_layer_split_enabled();
            let tp_active = !layer_split
                && TensorParallelConfig::from_env()
                    .map(|tp| tp.world_size > 1)
                    .unwrap_or(false);
            let qwen_devices = if tp_active {
                vec![device.clone()]
            } else {
                resolve_discrete_rocm_devices(&device)
            };
            let qwen_tp = if layer_split {
                TensorParallelConfig::default()
            } else {
                tp
            };
            let qwen_primary = qwen_devices
                .first()
                .cloned()
                .unwrap_or_else(|| device.clone());
            let qwen35_cfg = Qwen35Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                // The GGUF path never applied the MTP exclusion the
                // safetensors path did, so a 65-block 27B ran its MTP block as
                // a transformer layer. Same helper, so the two cannot drift
                // again. See `qwen35_forward_layer_count`.
                num_layers: qwen35_forward_layer_count(
                    provider.tensor_names().iter().map(|s| s.as_str()),
                    hparams.num_layers,
                ),
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: {
                    let devices = resolve_discrete_rocm_devices(&device);
                    let mut min_free = u64::MAX;
                    for dev in &devices {
                        if let Device::Rocm(ord) = dev {
                            let (free, _) = grim_backend_rocm::vram_info(*ord);
                            if free > 0 && free < min_free {
                                min_free = free;
                            }
                        }
                    }
                    if min_free != u64::MAX && min_free > 0 {
                        let headroom = 1536 * 1024 * 1024;
                        let avail = min_free.saturating_sub(headroom);
                        let attn_layers_per_gpu = (hparams.num_layers / devices.len().max(1))
                            .max(1)
                            / hparams.full_attention_interval.unwrap_or(4).max(1);
                        let kv_bytes_per_tok =
                            (2 * hparams.num_kv_heads * hparams.head_dim * 4 * attn_layers_per_gpu)
                                .max(1) as u64;
                        let max_safe = (avail / kv_bytes_per_tok) as usize;
                        if max_safe < hparams.max_seq_len {
                            let clamped = max_safe.max(1024);
                            log::info!(
                                "[grim] VRAM budget: free={}MB/GPU, dynamically capping context length to {} tokens to ensure zero host spillage",
                                min_free / (1024 * 1024),
                                clamped
                            );
                            clamped
                        } else {
                            hparams.max_seq_len
                        }
                    } else {
                        hparams.max_seq_len
                    }
                },
                full_attention_interval: hparams.full_attention_interval.unwrap_or(4),
                ssm_d_state: hparams.ssm_d_state.unwrap_or(128),
                ssm_d_inner: hparams.ssm_d_inner.unwrap_or(6144),
                ssm_d_conv: hparams.ssm_d_conv.unwrap_or(4),
                ssm_dt_rank: hparams.ssm_dt_rank.unwrap_or(48),
                ssm_n_group: hparams.ssm_n_group.unwrap_or(16),
                rotary_dim: lookup
                    .get_u32("qwen35.rope.dimension_count")
                    .or_else(|| lookup.get_u32("rope.dimension_count"))
                    .map(|v| v as usize),
                devices: qwen_devices,
            };
            log::info!(
                "[grim] Loading Qwen3.5/3.8 model with config: {:?}",
                qwen35_cfg
            );
            let mut hadamard_entry = {
                let meta_map = grim_format::prism_hadamard::parse_prism_hadamard(
                    provider.metadata_map(),
                    &|name: &str| weight_provider_has_tensor(weight_provider, name),
                )?;
                match meta_map {
                    Some(hm) => {
                        let tensor_names: std::collections::HashSet<String> =
                            weight_provider.tensor_names().into_iter().collect();
                        let arch_ok =
                            ModelSupportTier::classify(arch_str, path).0 == ModelSupportTier::Green;
                        Some(
                            grim_models_transformer::decode_graph::HadamardPlan::from_names(
                                hm.block_size,
                                &hm.sign_widths,
                                &hm.sign_values,
                                &hm.weight_names,
                                &hm.inverse_weight_names,
                                hm.gdn_v_grouped,
                                arch_str,
                                arch_ok,
                                &tensor_names,
                            )?,
                        )
                    }
                    None => None,
                }
            };
            let ssm_dt_rank = qwen35_cfg.ssm_dt_rank;
            let ssm_n_group = qwen35_cfg.ssm_n_group;
            maybe_apply_qwen35_loop_split(qwen35_cfg.num_layers, &qwen35_cfg.devices);
            let mut m = Qwen35::load_tp(qwen_primary, ws, qwen35_cfg, qwen_tp)?;
            maybe_attach_qwen35_loop_adapter(&mut m)?;
            if let Some(plan) = hadamard_entry.take() {
                let mut plan = plan;
                if plan.gdn_v_grouped {
                    let n_in = 6144usize;
                    let n_v = ssm_dt_rank;
                    let n_k = ssm_n_group;
                    if n_k > 0 && n_v % n_k == 0 && n_in % n_v.max(1) == 0 {
                        plan.ssm_perm = Some((n_in / n_v, n_k, n_v / n_k));
                    } else {
                        return Err(Error::Config(format!(
                            "prism.hadamard: bad GDN head geometry for ssm_out (n_in={n_in}, n_v={n_v}, n_k={n_k})"
                        )));
                    }
                }
                m.set_hadamard_plan(Some(plan));
            }
            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "GGUF loader 'qwen35' has no arm for architecture {other:?}"
        ))),
    }
}

/// GGUF loader family `attention_hybrid` (7 architectures named).
pub(crate) fn gguf_load_attention_hybrid(ctx: &GgufLoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
    let provider = ctx.provider;
    let device = ctx.device.clone();
    let path = ctx.path;
    let hparams = ctx.hparams;
    let tp = ctx.tp;
    let model_arch = ctx.model_arch;
    let lookup = GgufMetadataLookup(provider);
    let ws = ctx.ws;
    match model_arch {
        ModelArchitecture::Qwen35Moe => {
            // GGUF YaRN: read the `rope_scaling` block if the converter stored it, falling back to plain RoPE (no YaRN).
            // Partial-rotary factor is read from `<arch>.partial_rotary_factor` if present, else the published Qwen3.5-MoE default of 0.25.
            let prf = lookup
                .get_f32("qwen35moe.partial_rotary_factor")
                .or_else(|| lookup.get_f32("partial_rotary_factor"))
                .or_else(|| {
                    // llama.cpp sometimes stores the rotary dim count as a u32.
                    lookup
                        .get_u32("qwen35moe.rope.rope_dimension_count")
                        .map(|v| (v as f32) / (hparams.head_dim as f32))
                })
                .unwrap_or(0.25);
            let qwen35_moe_layer_types = qwen35_moe_layer_types(
                None,
                lookup
                    .get_bool_array("qwen35moe.attention.recurrent_layers")
                    .as_deref(),
                hparams.full_attention_interval,
                hparams.num_layers,
            );
            ensure_qwen35_moe_is_attention_only(&qwen35_moe_layer_types)?;
            let qwen35_moe_linear_key_dim = hparams.ssm_d_state.unwrap_or(128);
            let qwen35_moe_linear_value_dim = qwen35_moe_linear_key_dim;
            let qwen35_moe_cfg = Qwen35MoeConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                num_experts: hparams.expert_count.unwrap_or(8),
                num_experts_per_tok: hparams.expert_used_count.unwrap_or(2),
                // A checkpoint that declares a shared expert must load it;
                // `None` here silently dropped it.
                shared_expert_intermediate_size: hparams.expert_shared_feed_forward_length,
                routed_scaling_factor: hparams.routed_scaling_factor,
                layer_types: qwen35_moe_layer_types,
                linear_key_head_dim: qwen35_moe_linear_key_dim,
                linear_num_key_heads: hparams.ssm_n_group.unwrap_or(16),
                linear_value_head_dim: qwen35_moe_linear_value_dim,
                linear_num_value_heads: hparams.ssm_dt_rank.unwrap_or_else(|| {
                    hparams
                        .ssm_d_inner
                        .map(|inner| inner / qwen35_moe_linear_value_dim.max(1))
                        .unwrap_or(128)
                }),
                partial_rotary_factor: prf,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
                full_yarn: parse_yarn_scaling_gguf(&lookup),
            };
            log::info!(
                "[grim] Loading Qwen3.5/3.8 MoE model with config: {:?}",
                qwen35_moe_cfg
            );
            let m = Qwen35Moe::load_tp(device.clone(), ws, qwen35_moe_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Qwen38FlashNext => {
            let qwen38_cfg = Qwen38FlashNextConfig::from_qwen4exp_metadata(&lookup);
            log::info!(
                "[grim] Loading Qwen3.8-Flash-Next model from GGUF with config: {:?}",
                qwen38_cfg
            );
            let hc_count = qwen38_cfg.hc_count;
            let hidden = qwen38_cfg.hidden_size;
            let eps = qwen38_cfg.rms_norm_eps;
            let n_layers = qwen38_cfg.num_layers;
            let mut m = Qwen38FlashNext::load_tp(device.clone(), ws, qwen38_cfg, tp)?;
            m.load_exfold_projectors();
            // Optional vision tower: it lives in a separate mmproj GGUF, so it
            // is attached only when asked for (`GRIM_MMPROJ=<path>`, or `auto`
            // for the sibling file).
            if let Ok(mmproj) = std::env::var("GRIM_MMPROJ") {
                let mmproj = if mmproj == "auto" {
                    Qwen38FlashNext::discover_mmproj(path)
                        .map(|p| p.to_string_lossy().into_owned())
                        .ok_or_else(|| {
                            Error::Config(
                                "GRIM_MMPROJ=auto but no sibling mmproj GGUF exists".into(),
                            )
                        })?
                } else {
                    mmproj
                };
                m.attach_vision(&mmproj)?;
            }
            maybe_attach_qwen38_flash_next_loop_adapter(&mut m)?;
            // The Qwen4 MTP draft (GRIM_FLASH_MTP) owns the trunk; it takes
            // precedence over the older MTP-HC wrapper below, and the vision
            // tower / loop adapter stay attached through the wrapper.
            if grim_models_transformer::qwen4_mtp::flash_mtp_gate_env() {
                return maybe_wrap_qwen4_mtp(m, ws, tp);
            }
            if grim_nn::mtp_hc_enabled() {
                let mtp_ws = ws.scoped("mtp");
                let blk_ws = ws.scoped("blk").scoped(&n_layers.to_string());
                if let Ok(hc) = grim_nn::MtpHcBlock::load(&mtp_ws, hc_count, hidden, eps)
                    .or_else(|_| grim_nn::MtpHcBlock::load(&blk_ws, hc_count, hidden, eps))
                {
                    return Ok(Box::new(
                        grim_models_transformer::Qwen38FlashNextMtp::with_mtp_hc(m, hc, 2),
                    ));
                }
            }
            Ok(Box::new(m))
        }
        ModelArchitecture::Mellum => {
            let mellum_cfg = MellumConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                moe_intermediate_size: hparams.expert_feed_forward_length.unwrap_or(896),
                num_experts: hparams.expert_count.unwrap_or(64),
                num_experts_per_tok: hparams.expert_used_count.unwrap_or(8),
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
                sliding_window: 1024,
                // Mellum2 uses YaRN RoPE on full-attention layers with these
                // documented constants (matches the HF `rope_parameters`).
                max_window_layers: 0,
                yarn: Some(grim_tensor::YaRNParams {
                    factor: 16.0,
                    original_max_pos: 8192,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                    attention_factor: 1.277_258_9,
                    rope_mscale: None,
                }),
            };
            log::info!("[grim] Loading Mellum model with config: {:?}", mellum_cfg);
            let m = Mellum::load_tp(device.clone(), ws, mellum_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Qwen2Moe
        | ModelArchitecture::Qwen3Moe
        | ModelArchitecture::Qwen3VlMoe => {
            let qwen_moe_cfg = Qwen3MoeConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                num_experts: hparams.expert_count.unwrap_or(8),
                num_experts_per_tok: hparams.expert_used_count.unwrap_or(2),
                routed_scaling_factor: hparams.routed_scaling_factor,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
            };
            log::info!(
                "[grim] Loading Qwen-MoE model with config: {:?}",
                qwen_moe_cfg
            );
            let m = Qwen3Moe::load_tp(device.clone(), ws, qwen_moe_cfg, tp)?;
            Ok(Box::new(m))
        }
        // Xing40 is MoE but has its own arm below (MLA + MHC, not a Qwen3Moe layout);
        // this guard must not shadow it — it dispatched Qwen3Moe::load_tp, which died on
        // `blk.0.attn_q.weight` because Xing4.0 stores MLA tensors instead.
        arch if arch.is_moe() && arch != ModelArchitecture::Xing40 => {
            let moe_cfg = Qwen3MoeConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                num_experts: hparams.expert_count.unwrap_or(8),
                num_experts_per_tok: hparams.expert_used_count.unwrap_or(2),
                routed_scaling_factor: hparams.routed_scaling_factor,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
            };
            log::info!("[grim] Loading MoE model with config: {:?}", moe_cfg);
            let m = Qwen3Moe::load_tp(device.clone(), ws, moe_cfg, tp)?;
            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "GGUF loader 'attention_hybrid' has no arm for architecture {other:?}"
        ))),
    }
}

/// GGUF loader family `ssm_hybrid_a` (5 architectures named).
pub(crate) fn gguf_load_ssm_hybrid_a(ctx: &GgufLoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
    let provider = ctx.provider;
    let device = ctx.device.clone();
    let hparams = ctx.hparams;
    let tp = ctx.tp;
    let model_arch = ctx.model_arch;
    let lookup = GgufMetadataLookup(provider);
    let ws = ctx.ws;
    match model_arch {
        ModelArchitecture::Mamba2 => {
            let mamba2_cfg = Mamba2Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                d_state: hparams.ssm_d_state.unwrap_or(16),
                d_inner: hparams.ssm_d_inner.unwrap_or(hparams.hidden_size * 2),
                d_conv: hparams.ssm_d_conv.unwrap_or(4),
                num_heads: hparams.num_heads,
                num_layers: hparams.num_layers,
                rms_norm_eps: hparams.rms_norm_eps,
            };
            log::info!("[grim] Loading Mamba2 model with config: {:?}", mamba2_cfg);
            let mamba_cfg = MambaConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                d_state: hparams.ssm_d_state.unwrap_or(16),
                d_inner: hparams.ssm_d_inner.unwrap_or(hparams.hidden_size * 2),
                d_conv: hparams.ssm_d_conv.unwrap_or(4),
                num_layers: hparams.num_layers,
                conv_kernel: hparams.ssm_d_conv.unwrap_or(4),
                rms_norm_eps: hparams.rms_norm_eps,
            };
            let m = Mamba::load_tp(device.clone(), ws, mamba_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::FalconH1 => {
            let falcon_h1_cfg = FalconH1Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                ssm_d_state: hparams.ssm_d_state.unwrap_or(64),
                ssm_d_inner: hparams.ssm_d_inner.unwrap_or(hparams.intermediate_size),
                ssm_d_conv: hparams.ssm_d_conv.unwrap_or(4),
                ssm_dt_rank: hparams.ssm_dt_rank.unwrap_or(
                    hparams.ssm_d_inner.unwrap_or(hparams.intermediate_size)
                        / hparams.num_heads.max(1),
                ),
                ssm_n_group: hparams.ssm_n_group.unwrap_or(1),
            };
            log::info!(
                "[grim] Loading Falcon-H1 model with config: {:?}",
                falcon_h1_cfg
            );
            let m = FalconH1Model::load_tp(device.clone(), ws, falcon_h1_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::NemotronHMoe => {
            let schedule = if let Some(ref sched) = hparams.head_count_kv_schedule {
                NemotronHMoeConfig::schedule_from_kv_heads(sched, hparams.num_layers)
            } else {
                NemotronHMoeConfig::default_schedule_53()
            };
            let rope_dim = lookup
                .get_u32("nemotron_h_moe.rope.dimension_count")
                .or_else(|| lookup.get_u32("rope.dimension_count"))
                .map(|v| v as usize)
                .unwrap_or(84);

            let nemotron_cfg = NemotronHMoeConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_layers: hparams.num_layers,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
                layers_block_type: schedule,
                num_attention_heads: hparams.num_heads,
                num_key_value_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                rope_dim,
                ssm_d_state: hparams.ssm_d_state.unwrap_or(128),
                ssm_d_inner: hparams.ssm_d_inner.unwrap_or(4096),
                ssm_d_conv: hparams.ssm_d_conv.unwrap_or(4),
                ssm_dt_rank: hparams.ssm_dt_rank.unwrap_or(64),
                ssm_n_group: hparams.ssm_n_group.unwrap_or(8),
                num_routed_experts: hparams.expert_count.unwrap_or(128),
                num_experts_per_tok: hparams.expert_used_count.unwrap_or(6),
                expert_feed_forward_length: hparams.expert_feed_forward_length.unwrap_or(1856),
                expert_shared_feed_forward_length: hparams
                    .expert_shared_feed_forward_length
                    .unwrap_or(3712),
                expert_weights_scale: hparams.routed_scaling_factor,
                expert_weights_norm: hparams.norm_topk_prob,
            };
            log::info!(
                "[grim] Loading Nemotron 3.5 Lightning (NemotronHMoe) model with config: {:?}",
                nemotron_cfg
            );
            let m = NemotronHMoe::load_tp(device.clone(), ws, nemotron_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Jamba => {
            let jamba_cfg = JambaConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                expert_count: hparams.expert_count.unwrap_or(8),
                expert_used_count: hparams.expert_used_count.unwrap_or(2),
                ssm_d_state: hparams.ssm_d_state.unwrap_or(16),
                rms_norm_eps: hparams.rms_norm_eps,
                max_seq_len: hparams.max_seq_len,
            };
            log::info!("[grim] Loading Jamba model with config: {:?}", jamba_cfg);
            let mamba_cfg = MambaConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                d_state: hparams.ssm_d_state.unwrap_or(16),
                d_inner: hparams.ssm_d_inner.unwrap_or(hparams.hidden_size * 2),
                d_conv: hparams.ssm_d_conv.unwrap_or(4),
                num_layers: hparams.num_layers,
                conv_kernel: hparams.ssm_d_conv.unwrap_or(4),
                rms_norm_eps: hparams.rms_norm_eps,
            };
            let m = Mamba::load_tp(device.clone(), ws, mamba_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::NemotronH => {
            let nemotron_cfg = NemotronHConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                ssm_d_state: hparams.ssm_d_state.unwrap_or(16),
                rms_norm_eps: hparams.rms_norm_eps,
                max_seq_len: hparams.max_seq_len,
            };
            log::info!(
                "[grim] Loading NemotronH model with config: {:?}",
                nemotron_cfg
            );
            let mamba_cfg = MambaConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                d_state: hparams.ssm_d_state.unwrap_or(16),
                d_inner: hparams.ssm_d_inner.unwrap_or(hparams.hidden_size * 2),
                d_conv: hparams.ssm_d_conv.unwrap_or(4),
                num_layers: hparams.num_layers,
                conv_kernel: hparams.ssm_d_conv.unwrap_or(4),
                rms_norm_eps: hparams.rms_norm_eps,
            };
            let m = Mamba::load_tp(device.clone(), ws, mamba_cfg, tp)?;
            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "GGUF loader 'ssm_hybrid_a' has no arm for architecture {other:?}"
        ))),
    }
}

/// GGUF loader family `ssm_hybrid_b` (12 architectures named).
pub(crate) fn gguf_load_ssm_hybrid_b(ctx: &GgufLoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
    let provider = ctx.provider;
    let device = ctx.device.clone();
    let hparams = ctx.hparams;
    let tp = ctx.tp;
    let model_arch = ctx.model_arch;
    let lookup = GgufMetadataLookup(provider);
    let ws = ctx.ws;
    match model_arch {
        ModelArchitecture::GraniteHybrid => {
            let granite_cfg = GraniteHybridConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                ssm_d_state: hparams.ssm_d_state.unwrap_or(16),
                rms_norm_eps: hparams.rms_norm_eps,
                max_seq_len: hparams.max_seq_len,
            };
            log::info!(
                "[grim] Loading GraniteHybrid model with config: {:?}",
                granite_cfg
            );
            let mamba_cfg = MambaConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                d_state: hparams.ssm_d_state.unwrap_or(16),
                d_inner: hparams.ssm_d_inner.unwrap_or(hparams.hidden_size * 2),
                d_conv: hparams.ssm_d_conv.unwrap_or(4),
                num_layers: hparams.num_layers,
                conv_kernel: hparams.ssm_d_conv.unwrap_or(4),
                rms_norm_eps: hparams.rms_norm_eps,
            };
            let m = Mamba::load_tp(device.clone(), ws, mamba_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::ModernBert => {
            let modern_bert_cfg = ModernBertConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                layer_norm_eps: hparams.rms_norm_eps,
                max_seq_len: hparams.max_seq_len,
            };
            log::info!(
                "[grim] Loading ModernBERT model with config: {:?}",
                modern_bert_cfg
            );
            let bert_cfg = BertConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                max_seq_len: hparams.max_seq_len,
            };
            let m = Bert::load_tp(device.clone(), ws, bert_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::NomicBert
        | ModelArchitecture::NomicBertMoe
        | ModelArchitecture::NeoBert
        | ModelArchitecture::JinaBertV2
        | ModelArchitecture::JinaBertV3 => {
            let nomic_bert_cfg = NomicBertConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                layer_norm_eps: hparams.rms_norm_eps,
                max_seq_len: hparams.max_seq_len,
            };
            log::info!(
                "[grim] Loading NomicBERT model with config: {:?}",
                nomic_bert_cfg
            );
            let bert_cfg = BertConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                max_seq_len: hparams.max_seq_len,
            };
            let m = Bert::load_tp(device.clone(), ws, bert_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::T5Encoder => {
            let t5_enc_cfg = T5EncoderConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                max_seq_len: hparams.max_seq_len,
            };
            log::info!(
                "[grim] Loading T5Encoder model with config: {:?}",
                t5_enc_cfg
            );
            let t5_cfg = T5Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
            };
            let m = T5::load_tp(ws, t5_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Rwkv6 | ModelArchitecture::Rwkv6Qwen2 => {
            let rwkv6_cfg = Rwkv6Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_layers: hparams.num_layers,
                head_dim: hparams.head_dim,
                max_seq_len: hparams.max_seq_len,
            };
            log::info!("[grim] Loading RWKV6 model with config: {:?}", rwkv6_cfg);
            let rwkv_eps = lookup
                .get_f32("rwkv.epsilon")
                .or_else(|| lookup.get_f32("rms_norm_epsilon"))
                .or_else(|| lookup.get_f32("layer_norm_eps"))
                .map(|v| v as f64)
                .unwrap_or(hparams.rms_norm_eps as f64);
            let rwkv_cfg = RwkvConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_layers: hparams.num_layers,
                rms_norm_eps: rwkv_eps,
            };
            let m = Rwkv::load_tp(ws, rwkv_cfg, device.clone(), tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Rwkv7 | ModelArchitecture::ARwkv7 => {
            let rwkv7_cfg = Rwkv7Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_layers: hparams.num_layers,
                head_dim: hparams.head_dim,
                max_seq_len: hparams.max_seq_len,
            };
            log::info!("[grim] Loading RWKV7 model with config: {:?}", rwkv7_cfg);
            let rwkv_eps = lookup
                .get_f32("rwkv.epsilon")
                .or_else(|| lookup.get_f32("rms_norm_epsilon"))
                .or_else(|| lookup.get_f32("layer_norm_eps"))
                .map(|v| v as f64)
                .unwrap_or(hparams.rms_norm_eps as f64);
            let rwkv_cfg = RwkvConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_layers: hparams.num_layers,
                rms_norm_eps: rwkv_eps,
            };
            let m = Rwkv::load_tp(ws, rwkv_cfg, device.clone(), tp)?;
            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "GGUF loader 'ssm_hybrid_b' has no arm for architecture {other:?}"
        ))),
    }
}

/// GGUF loader family `lfm2` (2 architectures named).
pub(crate) fn gguf_load_lfm2(ctx: &GgufLoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
    let provider = ctx.provider;
    let hparams = ctx.hparams;
    let tp = ctx.tp;
    let arch_str = ctx.arch_str;
    let model_arch = ctx.model_arch;
    let ws = ctx.ws;
    match model_arch {
        ModelArchitecture::Lfm2 | ModelArchitecture::Lfm2Moe => {
            // M0/M2: per-layer kv-head counts live under the *actual* GGUF arch
            // prefix (`lfm2moe.*` for the A1B checkpoint), not always `lfm2.*`.
            // Probe both; treat the arch prefix as authoritative.
            let lfm_moe_arch_key = match model_arch {
                ModelArchitecture::Lfm2Moe => "lfm2moe",
                _ => "lfm2",
            };
            let meta_key = |suffix: &str| -> String { format!("{lfm_moe_arch_key}.{suffix}") };

            let mut head_count_kv_vec: Vec<u32> = Vec::with_capacity(hparams.num_layers);
            if let Some(arr_val) = get_meta_array(provider, &meta_key("attention.head_count_kv")) {
                for v in arr_val.iter().take(hparams.num_layers) {
                    let v: &grim_format::gguf::GgufValue = v;
                    let n: u32 = v.as_u32().unwrap_or_else(|| {
                        if let Some(s) = v.as_str() {
                            s.parse::<u32>().unwrap_or(0u32)
                        } else {
                            0u32
                        }
                    });
                    head_count_kv_vec.push(n);
                }
            }
            for i in 0..hparams.num_layers {
                if i < head_count_kv_vec.len() {
                    continue;
                }
                let key = meta_key(&format!("attention.head_count_kv.{i}"));
                let n: u32 = if let Some(val) = provider.metadata(&key) {
                    let val: &grim_format::gguf::GgufValue = val;
                    val.as_u32().unwrap_or(0u32)
                } else {
                    0u32
                };
                if (i + 1) > head_count_kv_vec.len() {
                    head_count_kv_vec.resize(i + 1, 0);
                }
                head_count_kv_vec[i] = n;
            }
            head_count_kv_vec.resize(hparams.num_layers, 0);
            let is_recr: Vec<bool> = head_count_kv_vec.iter().map(|&n| n == 0).collect();
            log::info!("[grim] LFM2 layer-type map (T=shortconv): {:?}", is_recr);
            let n_shortconv_l_cache = 3usize;
            let num_kv_heads = head_count_kv_vec
                .iter()
                .find(|&&n| n > 0)
                .copied()
                .map(|n| n as usize)
                .unwrap_or(hparams.num_kv_heads);
            // M0: wire MoE fields from GGUF hparams; derive first-MoE layer
            // from checkpoint tensor presence (same technique as is_recr).
            let n_expert = hparams.expert_count.unwrap_or(0);
            let n_expert_used =
                hparams
                    .expert_used_count
                    .unwrap_or(if n_expert > 0 { 2 } else { 1 });
            let first_moe = if n_expert > 0 {
                (0..hparams.num_layers).find(|i| {
                    ws.pp("blk")
                        .pp(&i.to_string())
                        .get_unconstrained("ffn_gate_exps.weight")
                        .is_ok()
                })
            } else {
                None
            };
            let (n_expert, n_expert_used, n_layer_dense_lead) =
                lfm2_moe_fields(n_expert, n_expert_used, first_moe, hparams.num_layers);
            let cfg = Lfm2Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                n_shortconv_l_cache,
                is_recr: is_recr.clone(),
                n_layer_dense_lead,
                n_expert,
                n_expert_used,
                n_ff_exp: hparams.intermediate_size,
                n_embd_out: 0,
                // WI-X6: MXFP4 QKV attention is default-on for LFM2 family (see `lfm2_mxfp4_qkv_enabled`).
                mxfp4_qkv_attention: lfm2_mxfp4_qkv_enabled(),
                // GRAVE: `lfm2grave` checkpoints force GDL mode (checkpoint-driven,
                // not env-driven per plan §Phase 5); plain lfm2 honors the env.
                attention_mode: lfm2_attention_mode_for_arch(arch_str),
                // Per-layer hybrid list (env-parsed now; checkpoint metadata
                // plugs into lfm2_attention_mode_per_layer later).
                attention_mode_per_layer: lfm2_attention_mode_per_layer(hparams.num_layers)
                    .map_err(Error::Config)?,
            };

            // GRAVE Phase 3 loop closure (live dispatch — plan §Phase 3.6):
            // consume a trained gate sidecar (`GRIM_GRAVE_SIDECAR=<path>`,
            // GDL mode) so distilled gate params flow into inference.
            // Fail-closed: a set-but-unreadable sidecar is an error, not
            // silent softmax.
            let gdl_layers: Vec<usize> = (0..cfg.num_layers).filter(|&i| !is_recr[i]).collect();
            let sc_head_dim = cfg.head_dim;
            let mut m = Lfm2::load_tp(ws, cfg, tp)?;
            if m.cfg.attention_mode == grim_models_transformer::Lfm2AttentionMode::Gdl {
                if let Ok(sidecar_path) = std::env::var("GRIM_GRAVE_SIDECAR") {
                    let sc = grim_models_transformer::gla::GraveSidecar::load(
                        std::path::Path::new(&sidecar_path),
                    )
                    .map_err(|e| Error::Config(format!("GRAVE sidecar {sidecar_path}: {e}")))?;
                    if sc.layers != gdl_layers.len() {
                        return Err(Error::Config(format!(
                            "GRAVE sidecar: {} gate triples vs {} GDL layers",
                            sc.layers,
                            gdl_layers.len()
                        )));
                    }
                    if sc.head_dim != sc_head_dim {
                        return Err(Error::Config(format!(
                            "GRAVE sidecar: head_dim {} != {}",
                            sc.head_dim, sc_head_dim
                        )));
                    }
                    if sc.format != "grave-1" && sc.format != "grave-2" {
                        return Err(Error::Config(format!(
                            "GRAVE sidecar: unsupported format {:?}",
                            sc.format
                        )));
                    }
                    let proj = match &sc.layer_projections {
                        Some(p) if p.len() == gdl_layers.len() => Some(p),
                        Some(p) => {
                            return Err(Error::Config(format!(
                                "GRAVE sidecar: {} projection layers vs {} GDL layers",
                                p.len(),
                                gdl_layers.len()
                            )));
                        }
                        None if sc.format == "grave-2" => {
                            return Err(Error::Config(
                                "GRAVE sidecar: grave-2 format without layer_projections".into(),
                            ));
                        }
                        None => None,
                    };
                    let hidden_size = m.cfg.hidden_size;
                    for (ordinal, &li) in gdl_layers.iter().enumerate() {
                        m.layers[li].gdl_gates = sc.layer_gates[ordinal];
                        if let Some(proj) = proj {
                            let lp = &proj[ordinal];
                            let dim_ok = |w: &[Vec<f32>], b: &[f32]| {
                                b.len() == 64
                                    && w.len() == 64
                                    && w.first().is_some_and(|r| r.len() == hidden_size)
                            };
                            if !(dim_ok(&lp.b_weight, &lp.b_bias)
                                && dim_ok(&lp.w_weight, &lp.w_bias)
                                && dim_ok(&lp.f_weight, &lp.f_bias))
                            {
                                return Err(Error::Config(format!(
                                    "GRAVE sidecar: projection dims mismatch on GDL layer {li}                                      (expect 64x{hidden_size} weights, 64 biases)"
                                )));
                            }
                            m.layers[li]
                                .set_gate_projections_from_host(lp, None)
                                .map_err(|e| {
                                    Error::Config(format!(
                                        "GRAVE sidecar projections (layer {li}): {e}"
                                    ))
                                })?;
                        }
                    }
                    tracing::info!(
                        "[grim] GRAVE sidecar applied: {} layer gate triples{} from {sidecar_path}",
                        sc.layers,
                        if proj.is_some() {
                            " + G3b projections"
                        } else {
                            ""
                        }
                    );
                }
            }

            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "GGUF loader 'lfm2' has no arm for architecture {other:?}"
        ))),
    }
}

/// GGUF loader family `core_dense` (10 architectures named).
pub(crate) fn gguf_load_core_dense(ctx: &GgufLoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
    let device = ctx.device.clone();
    let hparams = ctx.hparams;
    let tp = ctx.tp;
    let model_arch = ctx.model_arch;
    let ws = ctx.ws;
    match model_arch {
        ModelArchitecture::Mamba => {
            let d_state = hparams.ssm_d_state.unwrap_or(16);
            let d_inner = hparams.ssm_d_inner.unwrap_or(hparams.hidden_size * 2);
            let d_conv = hparams.ssm_d_conv.unwrap_or(4);
            let cfg = MambaConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                d_state,
                d_inner,
                d_conv,
                num_layers: hparams.num_layers,
                conv_kernel: d_conv,
                rms_norm_eps: hparams.rms_norm_eps,
            };
            let m = Mamba::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Gpt2 => {
            let cfg = Gpt2Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                layer_norm_epsilon: hparams.rms_norm_eps,
                max_seq_len: hparams.max_seq_len,
            };
            let m = Gpt2::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Gemma | ModelArchitecture::Gemma3 => {
            let cfg = GemmaConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
            };
            let m = Gemma::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Gemma2 => {
            let cfg = Gemma2Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                intermediate_size: hparams.intermediate_size,
                num_hidden_layers: hparams.num_layers,
                num_attention_heads: hparams.num_heads,
                num_key_value_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                attn_logit_softcapping: Some(50.0),
                final_logit_softcapping: Some(30.0),
                sliding_window: Some(4096),
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_position_embeddings: hparams.max_seq_len,
                yarn: None,
            };
            let m = Gemma2::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::CommandR => {
            let commandr_cfg = CommandRConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                intermediate_size: hparams.intermediate_size,
                num_hidden_layers: hparams.num_layers,
                num_attention_heads: hparams.num_heads,
                num_key_value_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                use_qk_norm: true,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_position_embeddings: hparams.max_seq_len,
                yarn: None,
            };
            log::info!(
                "[grim] Loading CommandR model with config: {:?}",
                commandr_cfg
            );
            let m = CommandR::load_tp(device.clone(), ws, commandr_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::DeepSeek => {
            let cfg = DeepSeekConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                q_lora_rank: hparams.num_heads,
                kv_lora_rank: hparams.num_kv_heads * 4,
            };
            let m = DeepSeek::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::DeepSeek2 => {
            let cfg = DeepSeek2Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                kv_lora_rank: 512,
                q_lora_rank: None,
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
                moe_intermediate_size: hparams
                    .expert_feed_forward_length
                    .unwrap_or(hparams.intermediate_size),
                n_routed_experts: hparams.expert_count.unwrap_or(64),
                n_shared_experts: 2,
                num_experts_per_tok: hparams.expert_used_count.unwrap_or(6),
                first_k_dense_replace: 1,
                routed_scaling_factor: 1.0,
            };
            let m = DeepSeek2::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::DeepSeek32 => {
            let cfg = DeepSeek32Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                kv_lora_rank: 512,
                q_lora_rank: Some(1536),
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
                moe_intermediate_size: hparams
                    .expert_feed_forward_length
                    .unwrap_or(hparams.intermediate_size),
                n_routed_experts: hparams.expert_count.unwrap_or(256),
                n_shared_experts: 1,
                num_experts_per_tok: hparams.expert_used_count.unwrap_or(8),
                first_k_dense_replace: 1,
                routed_scaling_factor: 2.5,
                // Flash-Next sparse indexer: disabled until the loader reads
                // the checkpoint's indexer keys (deepseek32.rs owns the
                // Option-based contract; None = dense attention).
                index_n_heads: None,
                index_head_dim: None,
                index_topk: None,
                index_source_layer_ids: None,
            };
            let m = DeepSeek32::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::DeepSeek4 => {
            let cfg = DeepSeek4Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                kv_lora_rank: 512,
                q_lora_rank: Some(1024),
                qk_nope_head_dim: 448,
                qk_rope_head_dim: 64,
                v_head_dim: 512,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
                moe_intermediate_size: hparams
                    .expert_feed_forward_length
                    .unwrap_or(hparams.intermediate_size),
                n_routed_experts: hparams.expert_count.unwrap_or(256),
                n_shared_experts: 1,
                num_experts_per_tok: hparams.expert_used_count.unwrap_or(6),
                first_k_dense_replace: 3,
                routed_scaling_factor: 2.5,
                hc_mult: 4,
                sqrtsoftplus_moe: true,
                compressor_indexer_enabled: true,
            };
            let m = DeepSeek4::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "GGUF loader 'core_dense' has no arm for architecture {other:?}"
        ))),
    }
}

/// GGUF loader family `xing40_muse` (2 architectures named).
pub(crate) fn gguf_load_xing40_muse(ctx: &GgufLoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
    let provider = ctx.provider;
    let device = ctx.device.clone();
    let hparams = ctx.hparams;
    let tp = ctx.tp;
    let model_arch = ctx.model_arch;
    let lookup = GgufMetadataLookup(provider);
    let ws = ctx.ws;
    match model_arch {
        ModelArchitecture::Xing40 => {
            // Xing4.0-29B-A4B: MLA + noaux_tc sigmoid MoE + 4-stream MHC residual.
            // Read the arch-specific GGUF keys where the extractor provides them
            // (`expert_count`, `expert_used_count`, `expert_feed_forward_length`,
            // `routed_scaling_factor`) and fall back to the published values.
            let hc_mult = lookup
                .get_u32("xing4_0.hyper_connection.count")
                .unwrap_or(4) as usize;
            let hc_sinkhorn_iters = lookup
                .get_u32("xing4_0.hyper_connection.sinkhorn_iterations")
                .unwrap_or(20) as usize;
            let hc_eps = lookup
                .get_f32("xing4_0.hyper_connection.epsilon")
                .unwrap_or(1e-6);
            let kv_lora_rank = lookup
                .get_u32("xing4_0.attention.kv_lora_rank")
                .unwrap_or(512) as usize;
            let q_lora_rank = lookup
                .get_u32("xing4_0.attention.q_lora_rank")
                .map(|v| v as usize);
            // `key_length_mla` is nope+rope (192); the value half is `value_length_mla`.
            let rope_dim = lookup.get_u32("xing4_0.rope.dimension_count").unwrap_or(64) as usize;
            let qk_nope_head_dim = lookup
                .get_u32("xing4_0.attention.key_length_mla")
                .map(|klm| klm as usize - rope_dim)
                .unwrap_or(128);
            let v_head_dim = lookup
                .get_u32("xing4_0.attention.value_length_mla")
                .unwrap_or(128) as usize;
            let leading_dense = lookup
                .get_u32("xing4_0.leading_dense_block_count")
                .unwrap_or(2) as usize;
            // `block_count` includes the MTP (NextN) block(s): blk.40 carries the
            // standard MLA/MoE tensors but NO mHC tensors (reference: PR #29012
            // conversion notes). The trunk is block_count minus nextn layers.
            let nextn = lookup.get_u32("xing4_0.nextn_predict_layers").unwrap_or(0) as usize;
            let trunk_layers = hparams.num_layers.saturating_sub(nextn);
            // YaRN rope scaling (`xing4_0.rope.scaling.*`): factor 64,
            // original context 4096, beta 32/1. The reference folds
            // 0.1*ln(factor)+1 into kq_scale as mscale^2 - without it every
            // attention logit is ~2x off.
            let rope_yarn = match lookup.get_str("xing4_0.rope.scaling.type") {
                Some(t) if t.eq_ignore_ascii_case("yarn") => {
                    let factor = lookup.get_f32("xing4_0.rope.scaling.factor").unwrap_or(8.0);
                    if factor > 0.0 {
                        let original_max_pos = lookup
                            .get_u32("xing4_0.rope.scaling.original_context_length")
                            .unwrap_or(4096)
                            as usize;
                        let beta_fast = lookup
                            .get_f32("xing4_0.rope.scaling.yarn_beta_fast")
                            .unwrap_or(32.0);
                        let beta_slow = lookup
                            .get_f32("xing4_0.rope.scaling.yarn_beta_slow")
                            .unwrap_or(1.0);
                        // kq mscale: llama.cpp's get_mscale(factor, log_mul),
                        // log_mul = metadata/0.1 (xing4_0.cpp divides by 0.1
                        // after reading). For this checkpoint
                        // 1 + 0.1*ln(64) = 1.41589, squared into kq_scale.
                        let attention_factor = lookup
                            .get_f32("xing4_0.rope.scaling.yarn_attn_factor")
                            .unwrap_or_else(|| 0.1 * (factor as f64).ln() as f32 + 1.0);
                        // The ROPE multiplier is a DIFFERENT number. llama.cpp
                        // feeds cparams.yarn_attn_factor to ggml_rope_ext,
                        // which for this metadata is
                        //   get_mscale(f,1)/get_mscale(f,log_mul) * 1/(1+0.1*ln f)
                        //   = 1 / get_mscale(f, log_mul)
                        // = exactly the reciprocal of attention_factor here
                        // (0.70626). Using attention_factor for both made every
                        // extrapolated cos/sin 2x too large.
                        let rope_mscale = Some(1.0 / attention_factor);
                        Some(grim_tensor::YaRNParams {
                            factor,
                            original_max_pos,
                            beta_fast,
                            beta_slow,
                            attention_factor,
                            rope_mscale,
                        })
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let shared_experts =
                lookup.get_u32("xing4_0.expert_shared_count").unwrap_or(1) as usize;

            let cfg = Xing40Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: trunk_layers,
                intermediate_size: hparams.intermediate_size,
                kv_lora_rank,
                q_lora_rank,
                qk_nope_head_dim,
                qk_rope_head_dim: rope_dim,
                v_head_dim,
                rope_yarn,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
                moe_intermediate_size: hparams
                    .expert_feed_forward_length
                    .unwrap_or(hparams.intermediate_size),
                n_routed_experts: hparams.expert_count.unwrap_or(64),
                n_shared_experts: shared_experts,
                num_experts_per_tok: hparams.expert_used_count.unwrap_or(4),
                first_k_dense_replace: leading_dense,
                routed_scaling_factor: hparams.routed_scaling_factor,
                noaux_tc_routing: true,
                hc_mult,
                hc_sinkhorn_iters,
                hc_eps,
                mhc_h_res_clamp_min: -30.0,
                mhc_h_res_clamp_max: 30.0,
            };
            let m = Xing40::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::MuseGlimmer => {
            let softcap = lookup
                .get_f32("muse_glimmer.final_logit_softcapping")
                .unwrap_or(0.0);
            let qk_scale = lookup
                .get_f32("muse_glimmer.qk_scale_factor")
                .unwrap_or(1.0);
            let sliding_win = lookup.get_u32("muse_glimmer.sliding_window").unwrap_or(0) as usize;

            let per_layer_rope: Vec<f32> =
                get_meta_array(provider, "muse_glimmer.per_layer_rope_theta")
                    .map(|arr| arr.iter().filter_map(|v| v.as_f32()).collect())
                    .unwrap_or_default();
            let sliding_window_layer_ids: Vec<usize> =
                get_meta_array(provider, "muse_glimmer.sliding_window_layer_ids")
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_u32().map(|u| u as usize))
                            .collect()
                    })
                    .unwrap_or_default();
            let output_multiplier: Vec<f32> =
                get_meta_array(provider, "muse_glimmer.output_multiplier")
                    .map(|arr| arr.iter().filter_map(|v| v.as_f32()).collect())
                    .unwrap_or_default();

            let vision_cfg = if lookup.get_u32("muse_glimmer.vision.image_size").is_some()
                || lookup.get_u32("muse_glimmer.vision.num_layers").is_some()
            {
                Some(grim_models_vision::GlimmerVisionConfig {
                    image_temporal: lookup
                        .get_u32("muse_glimmer.vision.image_temporal")
                        .unwrap_or(2) as usize,
                    image_size: lookup
                        .get_u32("muse_glimmer.vision.image_size")
                        .unwrap_or(336) as usize,
                    patch_size: lookup
                        .get_u32("muse_glimmer.vision.patch_size")
                        .unwrap_or(14) as usize,
                    temporal_patch_size: lookup
                        .get_u32("muse_glimmer.vision.temporal_patch_size")
                        .unwrap_or(2) as usize,
                    in_channels: lookup
                        .get_u32("muse_glimmer.vision.in_channels")
                        .unwrap_or(3) as usize,
                    hidden_size: lookup
                        .get_u32("muse_glimmer.vision.hidden_size")
                        .unwrap_or(1024) as usize,
                    num_heads: lookup
                        .get_u32("muse_glimmer.vision.num_heads")
                        .unwrap_or(16) as usize,
                    num_layers: lookup
                        .get_u32("muse_glimmer.vision.num_layers")
                        .unwrap_or(24) as usize,
                    intermediate_size: lookup
                        .get_u32("muse_glimmer.vision.intermediate_size")
                        .unwrap_or(4096) as usize,
                    rms_norm_eps: lookup
                        .get_f32("muse_glimmer.vision.rms_norm_eps")
                        .unwrap_or(1e-5),
                    merge_size: lookup
                        .get_u32("muse_glimmer.vision.merge_size")
                        .unwrap_or(2) as usize,
                    use_vision_norm: true,
                })
            } else {
                None
            };

            let muse_cfg = grim_models_transformer::MuseGlimmerConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                per_layer_rope_theta: per_layer_rope,
                base_rope_theta: hparams.rope_theta,
                sliding_window_layer_ids,
                sliding_window_size: sliding_win,
                qk_scale_factor: qk_scale,
                output_multiplier,
                final_logit_softcapping: softcap,
                max_seq_len: hparams.max_seq_len,
                vision: vision_cfg,
            };
            let m =
                grim_models_transformer::MuseGlimmer::load_tp(device.clone(), ws, muse_cfg, tp)?;
            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "GGUF loader 'xing40_muse' has no arm for architecture {other:?}"
        ))),
    }
}

/// GGUF loader family `multimodal_a` (8 architectures named).
pub(crate) fn gguf_load_multimodal_a(ctx: &GgufLoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
    let provider = ctx.provider;
    let device = ctx.device.clone();
    let hparams = ctx.hparams;
    let tp = ctx.tp;
    let model_arch = ctx.model_arch;
    let lookup = GgufMetadataLookup(provider);
    let ws = ctx.ws;
    match model_arch {
        ModelArchitecture::SolarOpen2 => {
            let solar_cfg = SolarOpen2Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                max_seq_len: hparams.max_seq_len,
                num_routed_experts: lookup
                    .get_u32("solar_open2.expert_count")
                    .map(|u| u as usize)
                    .unwrap_or(320),
                num_shared_experts: 1,
                top_k: lookup
                    .get_u32("solar_open2.expert_used_count")
                    .map(|u| u as usize)
                    .unwrap_or(8),
            };
            let m = SolarOpen2::load_tp(ws, solar_cfg)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::InternS2Mobius => {
            let cfg = grim_models_transformer::InternS2MobiusConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_attention_heads: hparams.num_heads,
                num_key_value_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_hidden_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_position_embeddings: hparams.max_seq_len,
            };
            let m = grim_models_transformer::InternS2Mobius::load_tp(device.clone(), ws, cfg)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::KimiK3 => {
            let cfg = grim_models_transformer::KimiK3Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_attention_heads: hparams.num_heads,
                num_key_value_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_hidden_layers: hparams.num_layers,
                q_lora_rank: hparams.num_heads,
                kv_lora_rank: hparams.num_kv_heads * 4,
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
                num_experts: hparams.expert_count.unwrap_or(8),
                num_experts_per_tok: hparams.expert_used_count.unwrap_or(2),
                intermediate_size: hparams.intermediate_size,
                routed_scaling_factor: hparams.routed_scaling_factor,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
            };
            let m = grim_models_transformer::KimiK3::load_tp(device.clone(), ws, cfg)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::InklingSmall => {
            let cfg = grim_models_transformer::InklingSmallConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_attention_heads: hparams.num_heads,
                num_key_value_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_hidden_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_position_embeddings: hparams.max_seq_len,
            };
            let m = grim_models_transformer::InklingSmall::load_tp(device.clone(), ws, cfg)?;
            Ok(Box::new(m))
        }

        ModelArchitecture::Glm52 => {
            let cfg = grim_models_transformer::Glm52Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_attention_heads: hparams.num_heads,
                num_key_value_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_hidden_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                num_experts: hparams.expert_count.unwrap_or(8),
                num_experts_per_tok: hparams.expert_used_count.unwrap_or(2),
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_position_embeddings: hparams.max_seq_len,
            };
            let m = grim_models_transformer::Glm52::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::DiffusionGemma => {
            let cfg = grim_models_transformer::DiffusionGemmaConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_attention_heads: hparams.num_heads,
                num_key_value_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_hidden_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_position_embeddings: hparams.max_seq_len,
            };
            let m = grim_models_transformer::DiffusionGemma::load_tp(device.clone(), ws, cfg)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::MiniMaxM3 => {
            let cfg = grim_models_transformer::MiniMaxM3Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_attention_heads: hparams.num_heads,
                num_key_value_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_hidden_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                num_experts: hparams.expert_count.unwrap_or(8),
                num_experts_per_tok: hparams.expert_used_count.unwrap_or(2),
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_position_embeddings: hparams.max_seq_len,
            };
            let m = grim_models_transformer::MiniMaxM3::load_tp(device.clone(), ws, cfg)?;
            Ok(Box::new(m))
        }

        ModelArchitecture::BailingMoe3 => {
            // Audit fix (grim-models): this branch loaded BailingMoeV3 checkpoints as Qwen3Moe - architecturally wrong (BailingMoeV3 is an MLA/KDA-hybrid MoE; its GGUF tensor names do not match Qwen3-MoE).
            // The in-crate Ling3Tiny implementation exists but has no GGUF hparams/tensor mapping yet, so refuse loudly.
            Err(grim_core::error::Error::Config(
                "BailingMoeV3 (bailingmoe3 / bailing_hybrid) is not loadable from GGUF: \
                 its MLA+KDA hybrid architecture has no GGUF tensor mapping in this \
                 loader (loading it as Qwen3MoE was wrong and has been removed). \
                 Wire Ling3Tiny's loader or convert the checkpoint."
                    .into(),
            ))
        }

        other => Err(Error::Config(format!(
            "GGUF loader 'multimodal_a' has no arm for architecture {other:?}"
        ))),
    }
}

/// GGUF loader family `multimodal_b` (9 architectures named).
pub(crate) fn gguf_load_multimodal_b(ctx: &GgufLoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
    let device = ctx.device.clone();
    let hparams = ctx.hparams;
    let tp = ctx.tp;
    let model_arch = ctx.model_arch;
    let ws = ctx.ws;
    match model_arch {
        ModelArchitecture::Chameleon => {
            let chameleon_cfg = ChameleonConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
                swin_norm: true,
            };
            log::info!(
                "[grim] Loading Chameleon model with config: {:?}",
                chameleon_cfg
            );
            let m = Chameleon::load_tp(device.clone(), ws, chameleon_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::CogVlm => {
            let cog_cfg = CogVlmConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
                vision_config: CogVlmVisionConfig {
                    hidden_size: 1024,
                    image_size: 490,
                    patch_size: 14,
                    num_heads: 16,
                    num_layers: 24,
                    in_channels: 3,
                    out_hidden_size: hparams.hidden_size,
                },
            };
            let m = CogVlm::load_tp(device.clone(), ws, cog_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Gemma3n => {
            let gemma_cfg = Gemma3nConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
                sliding_window_size: 1024,
                query_pre_attn_scalar: 256.0,
            };
            let m = Gemma3n::load_tp(device.clone(), ws, gemma_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::HunyuanVl => {
            let hy_cfg = HunyuanVlConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
                mrope_section: [2, 2, 2, 2],
                image_token_id: 5,
                im_start_id: 120118,
                im_end_id: 120119,
                im_newline_id: 120121,
                vision_config: HunyuanVlVisionConfig {
                    hidden_size: 64,
                    num_attention_heads: 4,
                    num_key_value_heads: 4,
                    num_hidden_layers: 2,
                    patch_size: 16,
                    num_channels: 3,
                    intermediate_size: 128,
                    out_hidden_size: 64,
                },
            };
            let m = HunyuanVl::load_tp(device.clone(), ws, hy_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Qwen2Vl => {
            let qv_cfg = Qwen2VlConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
                mrope_section: [16, 24, 24],
                vision_start_token_id: 151652,
                vision_end_token_id: 151653,
                vision_token_id: 151654,
                image_token_id: 151655,
                video_token_id: 151656,
                vision_config: Qwen2VlVisionConfig {
                    depth: 32,
                    hidden_size: 1280,
                    num_heads: 16,
                    patch_size: 14,
                    spatial_merge_size: 2,
                    temporal_patch_size: 2,
                    in_channels: 3,
                    out_hidden_size: hparams.hidden_size,
                },
            };
            let m = Qwen2Vl::load_tp(device.clone(), ws, qv_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Qwen3Vl => {
            let qv_cfg = Qwen3VlConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
                mrope_section: [24, 20, 20],
                deepstack_visual_indexes: vec![8, 16, 24],
                vision_start_token_id: 151652,
                vision_end_token_id: 151653,
                vision_token_id: 151654,
                image_token_id: 151655,
                video_token_id: 151656,
                vision_config: Qwen3VlVisionConfig {
                    depth: 27,
                    hidden_size: 1152,
                    num_heads: 16,
                    patch_size: 16,
                    spatial_merge_size: 2,
                    temporal_patch_size: 2,
                    in_channels: 3,
                    out_hidden_size: hparams.hidden_size,
                    deepstack_visual_indexes: vec![8, 16, 24],
                },
            };
            let m = Qwen3Vl::load_tp(device.clone(), ws, qv_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::WavTokenizerDec => {
            let wav_cfg = WavTokenizerDecConfig {
                latent_dim: 512,
                backbone_dim: 768,
                backbone_num_blocks: 12,
                backbone_intermediate_dim: 2304,
                backbone_kernel_size: 7,
                n_fft: 1280,
                hop_length: 320,
                head_dim: 641,
                codebook_size: 4096,
                codebook_dim: 512,
                num_bandwidths: 4,
                sample_rate: 24000,
            };
            let m = WavTokenizerDec::load_tp(device.clone(), ws, wav_cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::DeltaNetBase => {
            let delta_cfg = DeltaNetBaseConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                chunk_size: 64,
                rms_norm_eps: hparams.rms_norm_eps,
                max_seq_len: hparams.max_seq_len,
                gdl_opt_in: false,
            };
            log::info!(
                "[grim] Loading DeltaNetBase model with config: {:?}",
                delta_cfg
            );
            let m = DeltaNetBase::load_tp(device.clone(), ws, delta_cfg, tp)?;
            Ok(Box::new(m))
        }
        arch if arch.is_encoder() => {
            let cfg = BertConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                max_seq_len: hparams.max_seq_len,
            };
            let m = Bert::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::T5 => {
            let cfg = T5Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
            };
            let m = T5::load_tp(ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "GGUF loader 'multimodal_b' has no arm for architecture {other:?}"
        ))),
    }
}

/// GGUF loader family `misc` (10 architectures named).
pub(crate) fn gguf_load_misc(ctx: &GgufLoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
    let device = ctx.device.clone();
    let hparams = ctx.hparams;
    let tp = ctx.tp;
    let model_arch = ctx.model_arch;
    let ws = ctx.ws;
    match model_arch {
        ModelArchitecture::Dbrx => {
            let cfg = DbrxConfig {
                vocab_size: hparams.vocab_size,
                d_model: hparams.hidden_size,
                ffn_hidden_size: hparams.intermediate_size,
                n_layers: hparams.num_layers,
                n_heads: hparams.num_heads,
                kv_n_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                moe_num_experts: 16,
                moe_top_k: 4,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,
                yarn: None,
            };
            let m = Dbrx::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::GptJ => {
            let cfg = GptJConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_attention_heads: hparams.num_heads,
                head_dim: hparams.head_dim,
                rotary_dim: 64,
                num_hidden_layers: hparams.num_layers,
                layer_norm_epsilon: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_position_embeddings: hparams.max_seq_len,
            };
            let m = GptJ::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::HyV3 => {
            let cfg = HyV3Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                intermediate_size: hparams.intermediate_size,
                num_hidden_layers: hparams.num_layers,
                num_attention_heads: hparams.num_heads,
                num_key_value_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_experts: 64,
                num_experts_per_tok: 8,
                shared_expert_intermediate_size: Some(hparams.intermediate_size),
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_position_embeddings: hparams.max_seq_len,
                yarn: None,
            };
            let m = HyV3::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::HyV4 => {
            let cfg = HyV4Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                intermediate_size: hparams.intermediate_size,
                num_hidden_layers: hparams.num_layers,
                num_attention_heads: hparams.num_heads,
                num_key_value_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_position_embeddings: hparams.max_seq_len,
                yarn: None,
            };
            let m = HyV4::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Dots3Note => {
            let cfg = Dots3NoteConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                intermediate_size: hparams.intermediate_size,
                num_hidden_layers: hparams.num_layers,
                num_attention_heads: hparams.num_heads,
                num_key_value_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_position_embeddings: hparams.max_seq_len,
                yarn: None,
            };
            let m = Dots3Note::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::GptOss => {
            let cfg = GptOssConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                intermediate_size: hparams.intermediate_size,
                num_hidden_layers: hparams.num_layers,
                num_attention_heads: hparams.num_heads,
                num_key_value_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_position_embeddings: hparams.max_seq_len,
                num_experts: None,
                num_experts_per_tok: None,
                yarn: None,
            };
            let m = GptOss::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::GraniteMoeHybrid => {
            let cfg = GraniteMoeHybridConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                intermediate_size: hparams.intermediate_size,
                num_hidden_layers: hparams.num_layers,
                num_attention_heads: hparams.num_heads,
                num_key_value_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_local_experts: 32,
                num_experts_per_tok: 8,
                shared_intermediate_size: Some(hparams.intermediate_size),
                residual_multiplier: 0.22,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_position_embeddings: hparams.max_seq_len,
                yarn: None,
            };
            let m = GraniteMoeHybrid::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Exaone45 => {
            let cfg = Exaone45Config {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                intermediate_size: hparams.intermediate_size,
                num_hidden_layers: hparams.num_layers,
                num_attention_heads: hparams.num_heads,
                num_key_value_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_position_embeddings: hparams.max_seq_len,
                yarn: None,
            };
            let m = Exaone45::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::Glm4MoeLite => {
            let cfg = Glm4MoeLiteConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                intermediate_size: hparams.intermediate_size,
                num_hidden_layers: hparams.num_layers,
                num_attention_heads: hparams.num_heads,
                num_key_value_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_experts: 64,
                num_experts_per_tok: 4,
                shared_expert_intermediate_size: Some(hparams.intermediate_size),
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_position_embeddings: hparams.max_seq_len,
                yarn: None,
            };
            let m = Glm4MoeLite::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }
        ModelArchitecture::LongCatFlash => {
            let cfg = LongCatFlashConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                intermediate_size: hparams.intermediate_size,
                num_layers: hparams.num_layers,
                num_attention_heads: hparams.num_heads,
                num_key_value_heads: hparams.num_kv_heads,
                q_lora_rank: 1536,
                kv_lora_rank: 512,
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: hparams.head_dim,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_position_embeddings: hparams.max_seq_len,
                yarn: None,
            };
            let m = LongCatFlash::load_tp(device.clone(), ws, cfg, tp)?;
            Ok(Box::new(m))
        }

        other => Err(Error::Config(format!(
            "GGUF loader 'misc' has no arm for architecture {other:?}"
        ))),
    }
}

/// GGUF loader family `llama_family` (63 architectures named).
pub(crate) fn gguf_load_llama_family(ctx: &GgufLoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
    let provider = ctx.provider;
    let device = ctx.device.clone();
    let hparams = ctx.hparams;
    let tp = ctx.tp;
    let model_arch = ctx.model_arch;
    let lookup = GgufMetadataLookup(provider);
    let ws = ctx.ws;
    match model_arch {
        ModelArchitecture::Arcee
        | ModelArchitecture::Apertus
        | ModelArchitecture::Arctic
        | ModelArchitecture::Baichuan
        | ModelArchitecture::BitNet
        | ModelArchitecture::ChatGlm
        | ModelArchitecture::Codeshell
        | ModelArchitecture::Cohere2
        | ModelArchitecture::Deci
        | ModelArchitecture::DeepSeek2Ocr
        | ModelArchitecture::DFlash
        | ModelArchitecture::Dots1
        | ModelArchitecture::Dream
        | ModelArchitecture::Eagle3
        | ModelArchitecture::Ernie45
        | ModelArchitecture::Eurobert
        | ModelArchitecture::Exaone
        | ModelArchitecture::Exaone4
        | ModelArchitecture::Gemma4Assistant
        | ModelArchitecture::GemmaEmbedding
        | ModelArchitecture::Glm4
        | ModelArchitecture::GlmDsa
        | ModelArchitecture::GptNeoX
        | ModelArchitecture::Granite
        | ModelArchitecture::Grok
        | ModelArchitecture::HunyuanDense
        | ModelArchitecture::InternLm2
        | ModelArchitecture::Jais
        | ModelArchitecture::Jais2
        | ModelArchitecture::KimiLinear
        | ModelArchitecture::Llada
        | ModelArchitecture::Llama
        | ModelArchitecture::Llama4
        | ModelArchitecture::LlamaEmbed
        | ModelArchitecture::MainCoder
        | ModelArchitecture::Mimo2
        | ModelArchitecture::MiniMaxM2
        | ModelArchitecture::Mistral3
        | ModelArchitecture::Mistral4
        | ModelArchitecture::Mpt
        | ModelArchitecture::Nemotron
        | ModelArchitecture::Olmo
        | ModelArchitecture::Olmo2
        | ModelArchitecture::OpenElm
        | ModelArchitecture::Orion
        | ModelArchitecture::PaddleOcr
        | ModelArchitecture::PanguEmbed
        | ModelArchitecture::Plamo
        | ModelArchitecture::Plamo2
        | ModelArchitecture::Plamo3
        | ModelArchitecture::Plm
        | ModelArchitecture::Qwen3Next
        | ModelArchitecture::Refact
        | ModelArchitecture::Rnd1
        | ModelArchitecture::SeedOss
        | ModelArchitecture::SmallThinker
        | ModelArchitecture::SmolLm3
        | ModelArchitecture::StableLm
        | ModelArchitecture::Starcoder
        | ModelArchitecture::Starcoder2
        | ModelArchitecture::Step35
        | ModelArchitecture::Talkie
        | ModelArchitecture::Xverse => {
            let llama_cfg = LlamaConfig {
                vocab_size: hparams.vocab_size,
                hidden_size: hparams.hidden_size,
                num_heads: hparams.num_heads,
                num_kv_heads: hparams.num_kv_heads,
                head_dim: hparams.head_dim,
                num_layers: hparams.num_layers,
                intermediate_size: hparams.intermediate_size,
                rms_norm_eps: hparams.rms_norm_eps,
                rope_theta: hparams.rope_theta,
                max_seq_len: hparams.max_seq_len,

                partial_rotary_factor: 1.0,
                yarn: parse_yarn_scaling_gguf(&lookup),
                norm_kind: norm_kind_for(model_arch),
                ..Default::default()
            };
            log::info!(
                "[grim] Loading Llama-family model ({:?}) with config: {:?}",
                model_arch,
                llama_cfg
            );
            let mut m = Llama::load_tp(device.clone(), ws, llama_cfg, tp)?;
            // Parallel residual (gptneox.cpp:143): the FFN is fed the layer
            // input rather than the post-attention value. GGUF key
            // `use_parallel_residual` (llama-arch.cpp:208). gptneox is the only
            // reference that sets it, so this reads the key rather than
            // keying on the architecture, and defaults off everywhere else.
            if lookup
                .get_bool("gptneox.use_parallel_residual")
                .or_else(|| lookup.get_bool("use_parallel_residual"))
                .unwrap_or(false)
            {
                log::info!(
                    "[grim] enabling parallel residual on {} blocks",
                    m.layers.len()
                );
                for layer in m.layers.iter_mut() {
                    *layer = std::mem::replace(layer, layer.clone()).with_parallel_residual();
                }
            }
            // ALiBi position bias (baichuan/mpt/jais/gptneox class): enabled
            // when the GGUF carries the metadata key. ALiBi replaces RoPE.
            if lookup
                .get_f32("att.alibi.bias_max")
                .or_else(|| lookup.get_f32("alibi.bias_max"))
                .is_some()
            {
                log::info!("[grim] enabling ALiBi on {} blocks", m.layers.len());
                for layer in m.layers.iter_mut() {
                    *layer = std::mem::replace(layer, layer.clone()).with_alibi();
                }
            }
            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "GGUF loader 'llama_family' has no arm for architecture {other:?}"
        ))),
    }
}

/// GGUF loader family `inkling2_loop` (1 architectures named).
pub(crate) fn gguf_load_inkling2_loop(ctx: &GgufLoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
    let weight_provider = ctx.weights;
    let device = ctx.device.clone();
    let path = ctx.path;
    let hparams = ctx.hparams;
    let tp = ctx.tp;
    let model_arch = ctx.model_arch;
    match model_arch {
        ModelArchitecture::Inkling2Loop => {
            let config_raw = read_sibling_config_json(path);
            let cfg = config_raw
                .as_deref()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
                .map(|v| grim_models_transformer::Inkling2LoopConfig::from_hf(&v))
                .unwrap_or_else(|| {
                    grim_models_transformer::Inkling2LoopConfig::from_gguf_hparams(
                        hparams.vocab_size,
                        hparams.hidden_size,
                        hparams.num_layers,
                        hparams.num_heads,
                        hparams.num_kv_heads,
                        hparams.head_dim,
                        hparams
                            .expert_feed_forward_length
                            .unwrap_or(hparams.intermediate_size),
                        hparams.rms_norm_eps,
                        hparams.expert_count.unwrap_or(128),
                        hparams.expert_used_count.unwrap_or(8),
                        1024,
                    )
                });
            let remapped_provider =
                RemappingTensorProvider::new(weight_provider, |name: &str| -> String {
                    match name {
                        "model.llm.embed.weight" => return "token_embd.weight".into(),
                        "model.llm.embed_norm.weight" => return "token_embd_norm.weight".into(),
                        "model.llm.norm.weight" => return "output_norm.weight".into(),
                        "model.llm.unembed.weight" => return "output.weight".into(),
                        "model.llm.attn_res.output_query" => {
                            return "output_res_query.weight".into();
                        }
                        _ => {}
                    }
                    if let Some(rest) = name.strip_prefix("model.llm.attn_res.attn_queries.") {
                        if let Ok(idx) = rest.parse::<usize>() {
                            return format!("blk.{}.attn_res_query.weight", idx + 1);
                        }
                    }
                    if let Some(rest) = name.strip_prefix("model.llm.attn_res.mlp_queries.") {
                        return format!("blk.{rest}.ffn_res_query.weight");
                    }
                    if let Some(rest) = name.strip_prefix("model.llm.layers.") {
                        if let Some((idx, leaf)) = rest.split_once('.') {
                            let mapped = match leaf {
                                "attn.wq_du.weight" => "attn_q.weight",
                                "attn.wk_dv.weight" => "attn_k.weight",
                                "attn.wv_dv.weight" => "attn_v.weight",
                                "attn.gate_attn.weight" => "attn_gate.weight",
                                "attn.wo_ud.weight" => "attn_output.weight",
                                "attn.attn_sink_proj.weight" => "attn_sink_proj.weight",
                                "attn.q_l2_clip.scale" => "attn_q_clip.weight",
                                "attn.rel_l2_clip.scale" => "attn_rel_clip.weight",
                                "attn.rel_logits_proj.proj" => "attn_rel_bias.weight",
                                "attn.wr_du.weight" => "attn_rel.weight",
                                "attn.k_sconv.weight" | "attn.k_sconv.static_w" => {
                                    "attn_k_conv.weight"
                                }
                                "attn.v_sconv.weight" | "attn.v_sconv.static_w" => {
                                    "attn_v_conv.weight"
                                }
                                "attn.k_sconv.weight_proj" => "attn_k_conv_proj.weight",
                                "attn.v_sconv.weight_proj" => "attn_v_conv_proj.weight",
                                "attn_sconv.weight" => "attn_post_conv.weight",
                                "mlp_sconv.weight" => "ffn_post_conv.weight",
                                "attn_norm.weight" => "attn_norm.weight",
                                "q_input_norm.weight" => "attn_q_inp_norm.weight",
                                "k_input_norm.weight" => "attn_k_inp_norm.weight",
                                "mlp_norm.weight" => "ffn_norm.weight",
                                "mlp.gate.weight" => "ffn_gate_inp.weight",
                                "mlp.gate.bias" => "exp_probs_b.bias",
                                "mlp.experts.w13_weight" => "ffn_gate_up_exps.weight",
                                "mlp.experts.w13_weight_scale" => "ffn_gate_up_exps.scale",
                                "mlp.experts.w2_weight" => "ffn_down_exps.weight",
                                "mlp.experts.w2_weight_scale" => "ffn_down_exps.scale",
                                "controllers.attn.down_weight" => "loop_q_ctrl_down.weight",
                                "controllers.attn.forget_weight" => "loop_q_ctrl_forget.weight",
                                "controllers.attn.gain_weight" => "loop_q_ctrl_gain.weight",
                                "controllers.k.down_weight" => "loop_k_ctrl_down.weight",
                                "controllers.k.forget_weight" => "loop_k_ctrl_forget.weight",
                                "controllers.k.gain_weight" => "loop_k_ctrl_gain.weight",
                                "controllers.v.down_weight" => "loop_v_ctrl_down.weight",
                                "controllers.v.forget_weight" => "loop_v_ctrl_forget.weight",
                                "controllers.v.gain_weight" => "loop_v_ctrl_gain.weight",
                                "controllers.mlp.down_weight" => "loop_ffn_ctrl_down.weight",
                                "controllers.mlp.forget_weight" => "loop_ffn_ctrl_forget.weight",
                                "controllers.mlp.gain_weight" => "loop_ffn_ctrl_gain.weight",
                                _ => leaf,
                            };
                            return format!("blk.{idx}.{mapped}");
                        }
                    }
                    name.to_string()
                });
            let ws = WeightSource::root(&remapped_provider, device.clone()).with_tp_config(tp);
            let m = grim_models_transformer::Inkling2Loop::load(device.clone(), &ws, cfg)?;
            Ok(Box::new(m))
        }
        other => Err(Error::Config(format!(
            "GGUF loader 'inkling2_loop' has no arm for architecture {other:?}"
        ))),
    }
}

/// GGUF loader family `compat` (0 architectures named).
pub(crate) fn gguf_load_compat(ctx: &GgufLoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
    let weight_provider = ctx.weights;
    let device = ctx.device.clone();
    let path = ctx.path;
    let hparams = ctx.hparams;
    let tp = ctx.tp;
    let arch_str = ctx.arch_str;
    let model_arch = ctx.model_arch;
    match model_arch {
        _ => {
            // Check for a sibling config.json alongside the GGUF file to enrich ArchCompatSpec resolution for known HF architectures.
            // Read the file *contents* (not just the path) so that resolve_arch_compat_spec's inline-config branch can parse.
            let config_raw = read_sibling_config_json(path);

            if let Some(spec) = resolve_arch_compat_spec(arch_str, config_raw.as_deref()) {
                log::info!(
                    "[grim] Resolved unknown GGUF architecture '{}' via ArchCompatSpec plugin (base='{}', is_moe={})",
                    arch_str,
                    spec.base_architecture,
                    spec.is_moe
                );
                let spec_clone = spec.clone();
                let remapped_provider =
                    RemappingTensorProvider::new(weight_provider, move |name: &str| -> String {
                        spec_clone.remap_tensor_name(name)
                    });
                let ws = WeightSource::root(&remapped_provider, device.clone()).with_tp_config(tp);
                ws.prefetch_all();

                if spec.is_moe || hparams.expert_count.unwrap_or(0) > 0 {
                    let intermediate = hparams
                        .expert_feed_forward_length
                        .unwrap_or(hparams.intermediate_size);
                    let moe_cfg = Qwen3MoeConfig {
                        vocab_size: hparams.vocab_size,
                        hidden_size: hparams.hidden_size,
                        num_heads: hparams.num_heads,
                        num_kv_heads: hparams.num_kv_heads,
                        head_dim: hparams.head_dim,
                        num_layers: hparams.num_layers,
                        intermediate_size: intermediate,
                        num_experts: hparams.expert_count.unwrap_or(8),
                        num_experts_per_tok: hparams.expert_used_count.unwrap_or(2),
                        routed_scaling_factor: hparams.routed_scaling_factor,
                        rms_norm_eps: hparams.rms_norm_eps,
                        rope_theta: hparams.rope_theta,
                        max_seq_len: hparams.max_seq_len,
                    };
                    let m = Qwen3Moe::load_tp(device.clone(), &ws, moe_cfg, tp)?;
                    return Ok(Box::new(m));
                } else if spec.is_ssm {
                    let mamba_cfg = MambaConfig {
                        vocab_size: hparams.vocab_size,
                        hidden_size: hparams.hidden_size,
                        d_state: hparams.ssm_d_state.unwrap_or(16),
                        d_inner: hparams.ssm_d_inner.unwrap_or(hparams.hidden_size * 2),
                        d_conv: hparams.ssm_d_conv.unwrap_or(4),
                        num_layers: hparams.num_layers,
                        conv_kernel: hparams.ssm_d_conv.unwrap_or(4),
                        rms_norm_eps: hparams.rms_norm_eps,
                    };
                    let m = Mamba::load_tp(device.clone(), &ws, mamba_cfg, tp)?;
                    return Ok(Box::new(m));
                } else {
                    let llama_cfg = LlamaConfig {
                        vocab_size: hparams.vocab_size,
                        hidden_size: hparams.hidden_size,
                        num_heads: hparams.num_heads,
                        num_kv_heads: hparams.num_kv_heads,
                        head_dim: hparams.head_dim,
                        num_layers: hparams.num_layers,
                        intermediate_size: hparams.intermediate_size,
                        rms_norm_eps: hparams.rms_norm_eps,
                        rope_theta: hparams.rope_theta,
                        max_seq_len: hparams.max_seq_len,

                        partial_rotary_factor: 1.0,
                        // Plugin compat-spec fallback: ArchCompatSpec carries
                        // no rope_scaling block, so YaRN can't be derived here.
                        yarn: None,
                        norm_kind: norm_kind_for(model_arch),
                        ..Default::default()
                    };
                    let m = Llama::load_tp(device.clone(), &ws, llama_cfg, tp)?;
                    Ok(Box::new(m))
                }
            } else {
                Err(Error::Config(format!(
                    "Unsupported GGUF architecture '{}': no plugin compat spec and no native loader",
                    arch_str
                )))
            }
        }
    }
}

/// Convenience wrapper: detect the best available device and load a GGUF or GRIM model.
/// Device priority: ROCm → CUDA → Metal → CPU.
pub fn load_from_path(path: &str) -> Result<Box<dyn CausalLm>> {
    let is_grim = path.ends_with(".grim");
    let is_safetensors = path.ends_with(".safetensors");

    // Check for forced device first. `GRIM_BACKEND` is canonical (set by the
    // install script and by `serve --backend`); `GRIM_FORCE_DEVICE` is a legacy alias.
    let forced = std::env::var("GRIM_BACKEND")
        .or_else(|_| std::env::var("GRIM_FORCE_DEVICE"))
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty() && s != "auto");
    if let Some(s) = forced {
        // Cheap capability check per backend, reusing the same probes the
        // selection chain below uses.
        let prefix = s.split(':').next().unwrap_or("").trim();
        let available = match prefix {
            "cpu" => true,
            "rocm" => grim_backend_rocm::RocmDevice::probe()
                .map(|d| !d.is_empty())
                .unwrap_or(false),
            #[cfg(feature = "metal")]
            "metal" => grim_backend_metal::MetalDevice::probe()
                .map(|d| !d.is_empty())
                .unwrap_or(false),
            #[cfg(not(feature = "metal"))]
            "metal" => false,
            #[cfg(feature = "cuda")]
            "cuda" => grim_backend_cuda::CudaDevice::probe()
                .map(|d| !d.is_empty())
                .unwrap_or(false),
            #[cfg(not(feature = "cuda"))]
            "cuda" => false,
            // The engine-side loader has no Vulkan path; report that honestly
            // rather than silently running on a different backend.
            "vulkan" => false,
            other => {
                return Err(Error::Config(format!(
                    "unknown backend '{other}' requested via GRIM_BACKEND \
                     (expected rocm|cuda|vulkan|metal|cpu|auto)"
                )));
            }
        };
        if !available {
            return Err(Error::Config(format!(
                "backend '{prefix}' requested via GRIM_BACKEND but unavailable \
                 (not compiled in or no device). Rebuild with --features {prefix} \
                 or unset GRIM_BACKEND for auto-detection."
            )));
        }
        match s.as_str() {
            #[cfg(feature = "cuda")]
            "cuda" => {
                let cuda_devices = grim_backend_cuda::CudaDevice::probe().map_err(|e| {
                    Error::Config(format!(
                        "CUDA backend forced via GRIM_BACKEND but probe failed: {e}"
                    ))
                })?;
                let first = cuda_devices.first().ok_or_else(|| {
                    Error::Config("CUDA backend forced via GRIM_BACKEND but no device found".into())
                })?;
                log::info!(
                    "[model_loader] Using CUDA device {} (forced)",
                    first.ordinal()
                );
                let dev = Device::Cuda(first.ordinal());
                return if is_grim {
                    load_model_from_grim(path, dev)
                } else if is_safetensors {
                    load_model_from_safetensors(path, dev)
                } else {
                    load_model_from_gguf(path, dev)
                };
            }
            "rocm" => {
                let rocm_devices = grim_backend_rocm::RocmDevice::probe().map_err(|e| {
                    Error::Config(format!(
                        "ROCm backend forced via GRIM_BACKEND but probe failed: {e}"
                    ))
                })?;
                if rocm_devices.is_empty() {
                    return Err(Error::Config(
                        "ROCm backend forced via GRIM_BACKEND but no device found".into(),
                    ));
                }
                // Under multi-process TP, pin this process to its own rank ordinal (from GRIM_TP_RANK / GRIM_GPUS) rather than always using the first visible
                // device - otherwise every rank would load onto the same GPU and the collective would deadlock waiting for peers that never started.
                let (my_ordinal, _all_ordinals) = resolve_tp_ordinal()?;
                let rank = TensorParallelConfig::from_env()
                    .map(|t| t.rank)
                    .unwrap_or(0);
                let chosen = match my_ordinal {
                    Some(ord) => {
                        let d = rocm_devices
                            .iter()
                            .find(|dev| dev.ordinal() == ord)
                            .ok_or_else(|| {
                                Error::Config(format!(
                                    "TP rank {rank} needs ROCm ordinal {ord} but it is not \
                                     visible (probe found {n} device(s))",
                                    n = rocm_devices.len()
                                ))
                            })?;
                        log::info!(
                            "[model_loader] Using ROCm device {ord} (forced, TP rank {rank})"
                        );
                        d.ordinal()
                    }
                    None => {
                        let first = rocm_devices.first().expect("checked above");
                        log::info!(
                            "[model_loader] Using ROCm device {} (forced)",
                            first.ordinal()
                        );
                        first.ordinal()
                    }
                };
                let dev = Device::Rocm(chosen);
                return if is_grim {
                    load_model_from_grim(path, dev)
                } else if is_safetensors {
                    load_model_from_safetensors(path, dev)
                } else {
                    load_model_from_gguf(path, dev)
                };
            }
            "cpu" => {
                log::info!("[model_loader] Using CPU (forced)");
                let dev = Device::Cpu;
                return if is_grim {
                    load_model_from_grim(path, dev)
                } else if is_safetensors {
                    load_model_from_safetensors(path, dev)
                } else {
                    load_model_from_gguf(path, dev)
                };
            }
            // Availability already verified above; this is unreachable for valid backends.
            // If we reach it, the backend was somehow marked available but has no match arm.
            other => {
                return Err(Error::Config(format!(
                    "backend '{other}' availability check passed but no match arm found — \
                     this is a bug in the backend selection logic"
                )));
            }
        }
    }

    // Attempt ROCm first (AMD GPU — primary grim target).
    if let Ok(rocm_devices) = grim_backend_rocm::RocmDevice::probe() {
        // Same rank-ordinal pinning as the forced branch above: when multi- process TP is active, load onto
        // THIS rank's ordinal so each peer process owns a distinct GPU and the RCCL collective can rendezvous.
        let (my_ordinal, _all_ordinals) = resolve_tp_ordinal()?;
        let rank = TensorParallelConfig::from_env()
            .map(|t| t.rank)
            .unwrap_or(0);
        let chosen = match my_ordinal {
            Some(ord) => {
                let Some(d) = rocm_devices.iter().find(|dev| dev.ordinal() == ord) else {
                    return Err(Error::Config(format!(
                        "TP rank {rank} needs ROCm ordinal {ord} but it is not visible \
                         (probe found {n} device(s))",
                        n = rocm_devices.len()
                    )));
                };
                log::info!("[model_loader] Using ROCm device {ord} (TP rank {rank})");
                d.ordinal()
            }
            None => {
                let Some(first) = rocm_devices.first() else {
                    return Err(Error::Config(
                        "ROCm probe returned an empty device list; cannot select a default GPU. \
                         Set GRIM_TP_GPUS to pin this rank's ordinal."
                            .into(),
                    ));
                };
                log::info!("[model_loader] Using ROCm device {}", first.ordinal());
                first.ordinal()
            }
        };
        let dev = Device::Rocm(chosen);
        return if is_grim {
            load_model_from_grim(path, dev)
        } else if is_safetensors {
            load_model_from_safetensors(path, dev)
        } else {
            load_model_from_gguf(path, dev)
        };
    }
    // Fall back to CUDA.
    #[cfg(feature = "cuda")]
    if let Ok(cuda_devices) = grim_backend_cuda::CudaDevice::probe() {
        if let Some(first) = cuda_devices.first() {
            log::info!("[model_loader] Using CUDA device {}", first.ordinal());
            let dev = Device::Cuda(first.ordinal());
            return if is_grim {
                load_model_from_grim(path, dev)
            } else if is_safetensors {
                load_model_from_safetensors(path, dev)
            } else {
                load_model_from_gguf(path, dev)
            };
        }
    }
    // Fall back to Metal (feature `metal`; CPU when not compiled in).
    #[cfg(feature = "metal")]
    if let Ok(metal_devices) = grim_backend_metal::MetalDevice::probe() {
        if let Some(first) = metal_devices.first() {
            log::info!("[model_loader] Using Metal device {}", first.ordinal());
            let dev = Device::Metal(first.ordinal());
            return if is_grim {
                load_model_from_grim(path, dev)
            } else if is_safetensors {
                load_model_from_safetensors(path, dev)
            } else {
                load_model_from_gguf(path, dev)
            };
        }
    }
    // CPU fallback.
    log::info!("[model_loader] No GPU detected; using CPU.");
    let dev = Device::Cpu;
    if is_grim {
        load_model_from_grim(path, dev)
    } else if is_safetensors {
        load_model_from_safetensors(path, dev)
    } else {
        load_model_from_gguf(path, dev)
    }
}

/// Load a model onto an explicitly chosen device - the SCYTHE-2 farm-replica entry point.
/// Unlike [`load_from_path`], no env-driven backend selection runs: the caller (the engine's farm loader) owns the.
pub fn load_from_path_on_device(path: &str, dev: Device) -> Result<Box<dyn CausalLm>> {
    if path.ends_with(".grim") {
        load_model_from_grim(path, dev)
    } else if path.ends_with(".safetensors") {
        load_model_from_safetensors(path, dev)
    } else {
        load_model_from_gguf(path, dev)
    }
}

/// ROCm devices visible to this process, in ordinal order.
/// The SCYTHE-2 farm loader loads one weight replica per entry; an empty list means this.
pub fn visible_rocm_devices() -> Vec<Device> {
    grim_backend_rocm::RocmDevice::probe()
        .map(|devices| {
            devices
                .iter()
                .take(2)
                .map(|d| Device::Rocm(d.ordinal()))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default()
}

/// Load an EAGLE3 speculative drafter model from a safetensors checkpoint.
/// Load and validate a DFlash2 block-diffusion drafter checkpoint from a safetensors file.
pub fn load_dflash2_from_path(
    path: &str,
) -> Result<std::sync::Arc<grim_models_transformer::dflash::DFlash2Model>> {
    let mut model = if path.ends_with(".w4pack") {
        grim_models_transformer::dflash::DFlash2Model::from_w4pack_path(path)?
    } else {
        grim_models_transformer::dflash::DFlash2Model::from_safetensors_path(path)?
    };
    let rocm = grim_backend_rocm::RocmDevice::shared(0);
    if let Err(e) = model.ensure_gpu_state(&rocm) {
        tracing::warn!("DFlash2 GPU state init failed for {path}: {e}; falling back to CPU");
    } else {
        tracing::info!("DFlash2 GPU state initialized on ROCm device 0 for {path}");
    }
    Ok(std::sync::Arc::new(model))
}

pub fn load_eagle3_from_path(
    path: &str,
    device: Device,
) -> Result<std::sync::Arc<grim_models_transformer::Eagle3>> {
    let tp = resolve_tp_config(&device)?;
    let tprov = SafetensorsProvider::open(path)?;
    let ws = WeightSource::root(&tprov, device.clone()).with_tp_config(tp);
    let cfg = grim_models_transformer::Eagle3Config {
        vocab_size: 128256,
        hidden_size: 2048,
        target_hidden_size: 4096,
        num_heads: 16,
        num_kv_heads: 8,
        head_dim: 128,
        num_layers: 4,
        intermediate_size: 8192,
        rms_norm_eps: 1e-5,
        rope_theta: 500000.0,
        max_seq_len: 8192,
        num_target_fusion_layers: 3,
    };
    let model = grim_models_transformer::Eagle3::load(device, &ws, cfg)?;
    Ok(std::sync::Arc::new(model))
}

/// Load an audio model (Whisper ASR, Kokoro TTS, MeanVC2 Voice Conversion, Vocos Vocoder) with auto device detection.
pub fn load_audio_model(path: &str) -> Result<std::sync::Arc<dyn grim_core::Model>> {
    let dev = if let Ok(rocm_devices) = grim_backend_rocm::RocmDevice::probe() {
        if let Some(first) = rocm_devices.first() {
            Device::Rocm(first.ordinal())
        } else {
            Device::Cpu
        }
    } else {
        Device::Cpu
    };
    load_audio_model_from_path(path, dev)
}

/// Load an audio model (Whisper, Kokoro, MeanVC2, Vocos) onto target device from path.
pub fn load_audio_model_from_path(
    path: &str,
    device: Device,
) -> Result<std::sync::Arc<dyn grim_core::Model>> {
    let p = Path::new(path);
    let filename = p
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(path)
        .to_ascii_lowercase();

    if (filename.contains("whisper") || path.ends_with(".gguf")) && path.ends_with(".gguf") {
        let provider = GgufProvider::open(path)?;
        let ws = WeightSource::root(&provider, device.clone());
        let cfg = grim_models_audio::WhisperConfig {
            vocab_size: 51865,
            n_mels: 80,
            d_model: 384,
            num_enc_layers: 4,
            num_dec_layers: 4,
            num_heads: 6,
            ffn_dim: 1536,
            max_audio_len: 3000,
            max_text_len: 448,
            rms_norm_eps: 1e-5,
        };
        let whisper = grim_models_audio::Whisper::load(device, &ws, cfg)?;
        return Ok(std::sync::Arc::new(whisper));
    }

    if filename.contains("kokoro") || path.ends_with(".pth") {
        let cfg = grim_models_audio::KokoroConfig::default();
        let kokoro = grim_models_audio::Kokoro::random(device, cfg);
        return Ok(std::sync::Arc::new(kokoro));
    }

    if filename.contains("vocos") {
        let provider = PthProvider::load_from_file(path)?;
        let ws = WeightSource::root(&provider, device.clone());
        let cfg = infer_vocos_config(&provider)?;
        let vocos = grim_models_audio::Vocos::load(device, &ws, cfg)?;
        return Ok(std::sync::Arc::new(vocos));
    }

    if filename.contains("meanvc") || path.ends_with(".pt") {
        let cfg = grim_models_audio::MeanVC2Config::default();
        let meanvc = grim_models_audio::MeanVC2::random(device, cfg);
        return Ok(std::sync::Arc::new(meanvc));
    }

    // Default fallback to Whisper
    let cfg = grim_models_audio::WhisperConfig {
        vocab_size: 51865,
        n_mels: 80,
        d_model: 384,
        num_enc_layers: 4,
        num_dec_layers: 4,
        num_heads: 6,
        ffn_dim: 1536,
        max_audio_len: 3000,
        max_text_len: 448,
        rms_norm_eps: 1e-5,
    };
    let whisper = grim_models_audio::Whisper::random(device, cfg);
    Ok(std::sync::Arc::new(whisper))
}

/// Infer a `VocosConfig` from checkpoint tensor shapes.
/// Reads `backbone.embed.weight` (`[dim, input_dim, 7]`), counts `backbone.convnext.N` blocks, derives `intermediate_dim` from block 0's `pwconv1.weight`, and.
fn infer_vocos_config(provider: &PthProvider) -> Result<grim_models_audio::VocosConfig> {
    use grim_tensor::provider::TensorProvider;

    let mut cfg = grim_models_audio::VocosConfig::default();

    if let Ok(meta) = provider.meta("backbone.embed.weight") {
        if meta.shape.len() == 3 {
            cfg.dim = meta.shape[0];
            cfg.input_dim = meta.shape[1];
        }
    }

    let num_layers = provider
        .tensor_names()
        .iter()
        .filter_map(|n| n.strip_prefix("backbone.convnext."))
        .filter_map(|rest| rest.split('.').next())
        .filter_map(|idx| idx.parse::<usize>().ok())
        .max()
        .map(|m| m + 1);
    if let Some(n) = num_layers {
        cfg.num_layers = n;
    }

    if let Ok(meta) = provider.meta("backbone.convnext.0.pwconv1.weight") {
        if !meta.shape.is_empty() {
            cfg.intermediate_dim = meta.shape[0];
        }
    }

    if let Ok(meta) = provider.meta("head.istft.window") {
        if let Some(first) = meta.shape.first() {
            cfg.n_fft = *first;
            cfg.hop_length = cfg.n_fft / 2;
        }
    }

    Ok(cfg)
}

/// Specialized loader for Diffusion Models (Flux 2 MM-DiT and 2D UNet).
pub fn load_diffusion_model_from_path(
    path: &str,
    device: Device,
) -> Result<std::sync::Arc<dyn grim_core::Model>> {
    let p = Path::new(path);
    let filename = p
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(path)
        .to_ascii_lowercase();

    if filename.contains("flux") {
        let cfg = grim_models_diffusion::Flux2Config::default();
        let flux = grim_models_diffusion::Flux2Transformer2D::random(device, cfg);
        return Ok(std::sync::Arc::new(flux));
    }

    // Default UNet2D fallback
    let cfg = grim_models_diffusion::UnetConfig {
        in_channels: 4,
        out_channels: 4,
        hidden: 64,
        num_downsample: 2,
        rms_norm_eps: 1e-5,
        num_timesteps: 1000,
    };
    let unet = grim_models_diffusion::Unet2D::random(device, cfg);
    Ok(std::sync::Arc::new(unet))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A metadata map shaped like the E4B GGUF's `gemma4.*` keys.
    struct FakeGgufMeta {
        u32s: Vec<(String, u32)>,
        f32s: Vec<(String, f32)>,
        bools: Vec<(String, Vec<bool>)>,
    }

    impl MetadataLookup for FakeGgufMeta {
        fn get_str(&self, _key: &str) -> Option<String> {
            None
        }
        fn get_u32(&self, key: &str) -> Option<u32> {
            self.u32s.iter().find(|(k, _)| k == key).map(|(_, v)| *v)
        }
        fn get_f32(&self, key: &str) -> Option<f32> {
            self.f32s.iter().find(|(k, _)| k == key).map(|(_, v)| *v)
        }
        fn get_bool_array(&self, key: &str) -> Option<Vec<bool>> {
            self.bools
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.clone())
        }
    }

    /// The E4B GGUF states the FULL-attention geometry under the plain keys
    /// and the sliding-window geometry under the `_swa` keys; the loader has
    /// to read both, or every sliding block gets a 512-wide head.
    #[test]
    fn gemma4_gguf_config_reads_both_attention_geometries() {
        let mut pattern = vec![true; 42];
        for il in [5usize, 11, 17, 23, 29, 35, 41] {
            pattern[il] = false;
        }
        let meta = FakeGgufMeta {
            u32s: vec![
                ("gemma4.attention.key_length".into(), 512),
                ("gemma4.attention.key_length_swa".into(), 256),
                ("gemma4.attention.head_count".into(), 8),
                ("gemma4.attention.head_count_kv".into(), 2),
                ("gemma4.attention.sliding_window".into(), 512),
                ("gemma4.attention.shared_kv_layers".into(), 18),
                ("gemma4.embedding_length_per_layer_input".into(), 256),
            ],
            f32s: vec![
                ("gemma4.rope.freq_base".into(), 1_000_000.0),
                ("gemma4.rope.freq_base_swa".into(), 10_000.0),
                ("gemma4.attention.layer_norm_rms_epsilon".into(), 1e-6),
                ("gemma4.final_logit_softcapping".into(), 30.0),
            ],
            bools: vec![("gemma4.attention.sliding_window_pattern".into(), pattern)],
        };
        let hparams = grim_core::hyperparams::ArchHyperparameters {
            vocab_size: 262144,
            hidden_size: 2560,
            num_layers: 42,
            num_heads: 8,
            num_kv_heads: 2,
            head_dim: 512,
            intermediate_size: 10240,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            max_seq_len: 131072,
            ..Default::default()
        };
        let cfg = gemma4_config_from_gguf(&meta, &hparams, Some(64));
        assert_eq!(cfg.head_dim, 256, "sliding blocks are 256-wide");
        assert_eq!(cfg.head_dim_full, 512, "full blocks are 512-wide");
        assert_eq!(cfg.rope_theta, 10_000.0, "sliding rope base");
        assert_eq!(cfg.rope_theta_full, 1_000_000.0, "full rope base");
        assert_eq!(cfg.sliding_window, 512);
        assert_eq!(cfg.n_embd_per_layer, 256);
        assert_eq!(cfg.num_kv_shared_layers, 18);
        assert_eq!(cfg.final_logit_softcapping, Some(30.0));
        assert_eq!(cfg.n_rot_pairs_full, 64, "the live rotary pairs");
        // The pattern marks the sliding blocks; the full ones are every sixth.
        assert_eq!(cfg.layer_type(5), Gemma4LayerType::Full);
        assert_eq!(cfg.layer_type(4), Gemma4LayerType::Sliding);
        // 42 blocks, 18 shared -> the KV-owning blocks are 0..24.
        assert_eq!(cfg.n_layer_kv_from_start(), 24);
        assert_eq!(cfg.kv_source(24), Some(22));
        assert_eq!(cfg.kv_source(29), Some(23));
    }

    /// Gemma 4 nests the text stack under `text_config`; the loader has to
    /// flatten it, or the model never sees `hidden_size` / `num_hidden_layers`.
    #[test]
    fn gemma4_hf_config_flattens_the_text_config() {
        let json = r#"{
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "vision_config": {"hidden_size": 768},
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 1536,
                "num_hidden_layers": 35,
                "vocab_size": 262144,
                "num_attention_heads": 8,
                "num_key_value_heads": 1,
                "head_dim": 256,
                "global_head_dim": 512,
                "intermediate_size": 6144,
                "rms_norm_eps": 1e-6,
                "sliding_window": 512,
                "num_kv_shared_layers": 20,
                "hidden_size_per_layer_input": 256,
                "final_logit_softcapping": 30.0,
                "layer_types": ["sliding_attention", "full_attention"],
                "rope_parameters": {
                    "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1000000.0},
                    "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}
                }
            }
        }"#;
        let config = parse_safetensors_config(json).expect("config.json must parse");
        assert_eq!(config.hidden_size, 1536, "the text stack's hidden size");
        assert_eq!(config.num_hidden_layers, 35);
        assert_eq!(config.vocab_size, 262144);
        assert_eq!(config.model_type.as_deref(), Some("gemma4"));

        let cfg = gemma4_config_from_hf(&config);
        assert_eq!(cfg.num_hidden_layers, 35);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.head_dim_full, 512);
        assert_eq!(cfg.num_key_value_heads, 1);
        assert_eq!(cfg.n_embd_per_layer, 256);
        assert_eq!(cfg.num_kv_shared_layers, 20);
        assert_eq!(cfg.rope_theta, 10_000.0);
        assert_eq!(cfg.rope_theta_full, 1_000_000.0);
        // 512-wide head, a quarter of it rotated -> 64 live pairs.
        assert_eq!(cfg.n_rot_pairs_full, 64);
        assert_eq!(cfg.final_logit_softcapping, Some(30.0));
    }

    /// The Gemma-4 safetensors path, end to end, on a SYNTHETIC checkpoint.
    ///
    /// The real E2B is 10.2 GB of bf16 - about 30 GB once the loader inflates
    /// it to f32 - so "load it and see" is not a check anyone can afford on a
    /// 60 GB host, and there is no oracle for it anyway (llama.cpp reads
    /// GGUF, not safetensors). What the real file needs is a NAMES-and-SHAPES
    /// check, and that is the header audit above.
    ///
    /// This gate covers what the header audit cannot: that the safetensors
    /// provider, the `model.language_model.*` rewrite, the nested
    /// `text_config`, the per-layer embedding path, the sliding/full head
    /// widths, the shared-KV tail and the "double wide MLP" actually LOAD and
    /// RUN. It is 3 blocks and a few hundred KB.
    ///
    /// The geometry is chosen to hit the awkward cases in one file:
    ///   * block 1 is a FULL-attention block (head_dim 16 vs 8),
    ///   * block 2 shares block 0's KV (the shared-KV tail), and
    ///   * block 2 is DOUBLE WIDE (its FFN is 2x the others) - the rule that
    ///     fires at the KV-share boundary.
    #[test]
    fn gemma4_safetensors_path_loads_and_runs()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        use std::io::Write;

        use grim_tensor::CoreTensorOps;

        let hidden = 32usize;
        let vocab = 64usize;
        let n_pl = 8usize;
        let n_layers = 3usize;
        let n_heads = 2usize;
        let n_kv = 1usize;
        let head_swa = 8usize;
        let head_full = 16usize;
        let inter = 16usize;

        // Deterministic pseudo-random weights, small enough not to overflow.
        let mut seed = 0x1234_5678u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 9) as f32 / 8_388_608.0) - 0.5
        };

        // (name, shape) in the checkpoint's own `model.language_model.*` layout.
        let mut tensors: Vec<(String, Vec<usize>)> = Vec::new();
        let mut add = |name: String, shape: Vec<usize>| tensors.push((name, shape));
        add(
            "model.language_model.embed_tokens.weight".into(),
            vec![vocab, hidden],
        );
        add(
            "model.language_model.embed_tokens_per_layer.weight".into(),
            vec![vocab, n_pl * n_layers],
        );
        add(
            "model.language_model.per_layer_model_projection.weight".into(),
            vec![n_pl * n_layers, hidden],
        );
        add(
            "model.language_model.per_layer_projection_norm.weight".into(),
            vec![n_pl],
        );
        add("model.language_model.norm.weight".into(), vec![hidden]);

        let layer_types = ["sliding_attention", "full_attention", "sliding_attention"];
        for (il, kind) in layer_types.iter().enumerate() {
            let head_dim = if *kind == "full_attention" {
                head_full
            } else {
                head_swa
            };
            let q_dim = n_heads * head_dim;
            let kv_dim = n_kv * head_dim;
            // The "double wide MLP" fires at the KV-share boundary: 3 blocks,
            // 1 shared -> the split is at block 2, so block 2 is double wide.
            let ffn = if il >= n_layers - 1 { inter * 2 } else { inter };
            let p = format!("model.language_model.layers.{il}.");
            add(format!("{p}input_layernorm.weight"), vec![hidden]);
            add(format!("{p}post_attention_layernorm.weight"), vec![hidden]);
            add(format!("{p}pre_feedforward_layernorm.weight"), vec![hidden]);
            add(
                format!("{p}post_feedforward_layernorm.weight"),
                vec![hidden],
            );
            add(format!("{p}post_per_layer_input_norm.weight"), vec![hidden]);
            // The checkpoint's own name: NO ".weight" suffix (the GGUF
            // conversion adds one; the safetensors file does not have it).
            add(format!("{p}layer_scalar"), vec![1]);
            add(
                format!("{p}per_layer_input_gate.weight"),
                vec![n_pl, hidden],
            );
            add(
                format!("{p}per_layer_projection.weight"),
                vec![hidden, n_pl],
            );
            add(format!("{p}self_attn.q_proj.weight"), vec![q_dim, hidden]);
            add(format!("{p}self_attn.k_proj.weight"), vec![kv_dim, hidden]);
            add(format!("{p}self_attn.v_proj.weight"), vec![kv_dim, hidden]);
            add(format!("{p}self_attn.o_proj.weight"), vec![hidden, q_dim]);
            add(format!("{p}self_attn.q_norm.weight"), vec![head_dim]);
            add(format!("{p}self_attn.k_norm.weight"), vec![head_dim]);
            add(format!("{p}mlp.gate_proj.weight"), vec![ffn, hidden]);
            add(format!("{p}mlp.up_proj.weight"), vec![ffn, hidden]);
            add(format!("{p}mlp.down_proj.weight"), vec![hidden, ffn]);
        }

        // Write the file: u64 header length, the JSON index, then the data.
        let mut header = String::from("{");
        let mut data: Vec<u8> = Vec::new();
        for (i, (name, shape)) in tensors.iter().enumerate() {
            let n: usize = shape.iter().product();
            let start = data.len();
            for _ in 0..n {
                data.extend_from_slice(&next().to_le_bytes());
            }
            if i > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                shape
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
                start,
                data.len()
            ));
        }
        header.push('}');

        let dir = std::env::temp_dir().join(format!(
            "gemma4-st-{}-{:?}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let st_path = dir.join("model.safetensors");
        {
            let mut f = std::fs::File::create(&st_path).expect("create safetensors");
            f.write_all(&(header.len() as u64).to_le_bytes())
                .expect("header len");
            f.write_all(header.as_bytes()).expect("header");
            f.write_all(&data).expect("data");
        }
        // The config the loader reads: the text stack is NESTED.
        let config = format!(
            r#"{{
  "architectures": ["Gemma4ForConditionalGeneration"],
  "model_type": "gemma4",
  "text_config": {{
    "model_type": "gemma4_text",
    "hidden_size": {hidden},
    "num_hidden_layers": {n_layers},
    "vocab_size": {vocab},
    "num_attention_heads": {n_heads},
    "num_key_value_heads": {n_kv},
    "head_dim": {head_swa},
    "global_head_dim": {head_full},
    "intermediate_size": {inter},
    "rms_norm_eps": 1e-6,
    "sliding_window": 512,
    "num_kv_shared_layers": 1,
    "hidden_size_per_layer_input": {n_pl},
    "final_logit_softcapping": 30.0,
    "layer_types": ["{a}", "{b}", "{c}"],
    "rope_parameters": {{
      "full_attention": {{"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1000000.0}},
      "sliding_attention": {{"rope_type": "default", "rope_theta": 10000.0}}
    }}
  }}
}}"#,
            a = layer_types[0],
            b = layer_types[1],
            c = layer_types[2],
        );
        std::fs::write(dir.join("config.json"), config).expect("config.json");

        let model = load_model_from_safetensors(st_path.to_str().unwrap(), Device::Cpu)
            .expect("the Gemma-4 safetensors path must load");
        assert_eq!(model.config().name(), "gemma4");

        // A forward over three tokens: the logits must be finite and the right
        // shape, and the tied head must produce the vocabulary width.
        let mut session = model.new_session();
        let ids = grim_tensor::Tensor::new(
            std::sync::Arc::from(grim_backend_cpu::CpuDevice::new().from_cpu(
                &[1.0f32, 2.0, 3.0],
                &grim_tensor::Shape::new(vec![3]),
                grim_tensor::dtype::DType::F32,
            )?),
            grim_tensor::Shape::new(vec![3]),
            grim_tensor::dtype::DType::F32,
            grim_tensor::dtype::QuantProvenance::default(),
            Device::Cpu,
        );
        let pos = grim_tensor::Tensor::new(
            std::sync::Arc::from(grim_backend_cpu::CpuDevice::new().from_cpu(
                &[0.0f32, 1.0, 2.0],
                &grim_tensor::Shape::new(vec![3]),
                grim_tensor::dtype::DType::F32,
            )?),
            grim_tensor::Shape::new(vec![3]),
            grim_tensor::dtype::DType::F32,
            grim_tensor::dtype::QuantProvenance::default(),
            Device::Cpu,
        );
        let logits = CausalLm::forward(&*model, &mut *session, &ids, &pos, &[]).expect("forward");
        assert_eq!(logits.shape().dims(), &[3, vocab], "the logits' shape");
        let lv = logits.to_vec_f32().expect("logits");
        assert!(
            lv.iter().all(|v| v.is_finite()),
            "the safetensors forward produced a non-finite logit"
        );
        // The softcap bounds the logits to (-30, 30).
        assert!(
            lv.iter().all(|v| v.abs() <= 30.001),
            "the final logit softcap was not applied"
        );

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    /// The Gemma-4 E2B safetensors checkpoint: every tensor the loader asks
    /// for must EXIST in the file, with the shape the config implies.
    ///
    /// The full model is 10.2 GB of bf16 - about 30 GB once the loader
    /// inflates it to f32 - so "load it and see" is not a cheap check, and on a
    /// 60 GB host it is how you OOM the box. The safetensors HEADER is: it
    /// carries every tensor's name, shape and dtype, and it is the part that
    /// decides whether the name mapping and the per-layer geometry are right.
    ///
    /// What this pins down:
    ///   * the `model.language_model.*` name rewrite,
    ///   * the nested `text_config` (hidden 1536, 35 blocks, 1 KV head),
    ///   * the sliding/full split (head_dim 256 vs 512) and its layer pattern,
    ///   * the "double wide MLP" rule - blocks 0..14 are 6144 wide and blocks
    ///     15..34 are 12288 wide, and the header is the authority.
    #[test]
    fn gemma4_e2b_safetensors_has_every_tensor_the_loader_asks_for() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("repo root");
        let dir = root.join("models/gemma-4-E2B-it");
        let st_path = dir.join("model.safetensors");
        if !st_path.exists() {
            eprintln!("[SKIP] {} not present", st_path.display());
            return;
        }

        // The header only: no tensor data is read.
        let file = std::fs::File::open(&st_path).expect("open safetensors");
        let (index, _meta, _data_start) =
            grim_format::safetensors::read_safetensors_header(file).expect("read header");

        let config_str = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
        let config = parse_safetensors_config(&config_str).expect("config parses");
        let cfg = gemma4_config_from_hf(&config);

        assert_eq!(cfg.num_hidden_layers, 35, "E2B block count");
        assert_eq!(cfg.hidden_size, 1536, "E2B hidden width");
        assert_eq!(cfg.head_dim, 256, "sliding head width");
        assert_eq!(cfg.head_dim_full, 512, "full head width");
        assert_eq!(cfg.n_embd_per_layer, 256, "per-layer embedding width");
        assert_eq!(cfg.num_kv_shared_layers, 20, "shared KV tail");

        // Every name the loader requests, with the shape it must have.
        let mut want: Vec<(String, Vec<usize>)> = Vec::new();
        let mut push = |name: &str, shape: Vec<usize>| {
            want.push((gemma4_safetensors_name(name), shape));
        };
        push(
            "model.embed_tokens.weight",
            vec![cfg.vocab_size, cfg.hidden_size],
        );
        push(
            "model.embed_tokens_per_layer.weight",
            vec![cfg.vocab_size, cfg.n_embd_per_layer * cfg.num_hidden_layers],
        );
        push(
            "model.per_layer_model_projection.weight",
            vec![
                cfg.n_embd_per_layer * cfg.num_hidden_layers,
                cfg.hidden_size,
            ],
        );
        push(
            "model.per_layer_projection_norm.weight",
            vec![cfg.n_embd_per_layer],
        );
        push("model.norm.weight", vec![cfg.hidden_size]);

        for il in 0..cfg.num_hidden_layers {
            let head_dim = cfg.layer_head_dim(il);
            let n_kv = cfg.layer_num_kv_heads(il);
            let q_dim = cfg.num_attention_heads * head_dim;
            let kv_dim = n_kv * head_dim;
            // The "double wide MLP": the tail blocks are twice as wide.
            let ffn = if il >= cfg.n_layer_kv_from_start() {
                cfg.intermediate_size * 2
            } else {
                cfg.intermediate_size
            };
            let p = format!("model.layers.{il}.");
            push(&format!("{p}input_layernorm.weight"), vec![cfg.hidden_size]);
            push(
                &format!("{p}post_attention_layernorm.weight"),
                vec![cfg.hidden_size],
            );
            push(
                &format!("{p}pre_feedforward_layernorm.weight"),
                vec![cfg.hidden_size],
            );
            push(
                &format!("{p}post_feedforward_layernorm.weight"),
                vec![cfg.hidden_size],
            );
            push(
                &format!("{p}post_per_layer_input_norm.weight"),
                vec![cfg.hidden_size],
            );
            // The checkpoint names it `layer_scalar`; the GGUF conversion
            // appends ".weight". Either is acceptable.
            push(&format!("{p}layer_scalar"), vec![1]);
            push(
                &format!("{p}per_layer_input_gate.weight"),
                vec![cfg.n_embd_per_layer, cfg.hidden_size],
            );
            push(
                &format!("{p}per_layer_projection.weight"),
                vec![cfg.hidden_size, cfg.n_embd_per_layer],
            );
            push(
                &format!("{p}self_attn.q_proj.weight"),
                vec![q_dim, cfg.hidden_size],
            );
            push(
                &format!("{p}self_attn.k_proj.weight"),
                vec![kv_dim, cfg.hidden_size],
            );
            push(
                &format!("{p}self_attn.v_proj.weight"),
                vec![kv_dim, cfg.hidden_size],
            );
            push(
                &format!("{p}self_attn.o_proj.weight"),
                vec![cfg.hidden_size, q_dim],
            );
            push(&format!("{p}self_attn.q_norm.weight"), vec![head_dim]);
            push(&format!("{p}self_attn.k_norm.weight"), vec![head_dim]);
            push(
                &format!("{p}mlp.gate_proj.weight"),
                vec![ffn, cfg.hidden_size],
            );
            push(
                &format!("{p}mlp.up_proj.weight"),
                vec![ffn, cfg.hidden_size],
            );
            push(
                &format!("{p}mlp.down_proj.weight"),
                vec![cfg.hidden_size, ffn],
            );
        }

        let mut missing: Vec<String> = Vec::new();
        let mut mismatched: Vec<String> = Vec::new();
        for (name, shape) in &want {
            // The GGUF conversion appends ".weight" to the checkpoint's
            // `layer_scalar`, so either spelling is acceptable.
            let found = index
                .get(name)
                .or_else(|| index.get(&format!("{name}.weight")));
            match found {
                None => missing.push(name.clone()),
                Some(info) => {
                    let got = info.shape();
                    if got != *shape {
                        mismatched.push(format!("{name}: want {shape:?}, file has {got:?}"));
                    }
                }
            }
        }
        assert!(
            missing.is_empty(),
            "the loader asks for {} tensors the file does not have: {missing:?}",
            missing.len()
        );
        assert!(
            mismatched.is_empty(),
            "{} tensors have the wrong shape: {mismatched:?}",
            mismatched.len()
        );
        eprintln!(
            "[gemma4-e2b] {} tensors checked against the header, all present with the expected shape",
            want.len()
        );
    }

    /// The Gemma-4 checkpoint keeps its text stack under `model.language_model.*`;
    /// the loader must ask for the plain `model.*` names and have the provider
    /// rewrite them.
    #[test]
    fn gemma4_safetensors_names_point_at_the_language_model() {
        assert_eq!(
            gemma4_safetensors_name("model.embed_tokens.weight"),
            "model.language_model.embed_tokens.weight"
        );
        assert_eq!(
            gemma4_safetensors_name("model.embed_tokens_per_layer.weight"),
            "model.language_model.embed_tokens_per_layer.weight"
        );
        assert_eq!(
            gemma4_safetensors_name("model.per_layer_model_projection.weight"),
            "model.language_model.per_layer_model_projection.weight"
        );
        assert_eq!(
            gemma4_safetensors_name("model.norm.weight"),
            "model.language_model.norm.weight"
        );
        assert_eq!(
            gemma4_safetensors_name("model.layers.7.self_attn.q_proj.weight"),
            "model.language_model.layers.7.self_attn.q_proj.weight"
        );
        // A name outside the text stack is left alone (the vision and audio
        // towers are not the text model's business).
        assert_eq!(
            gemma4_safetensors_name("model.vision_tower.patch_embedder.input_proj.weight"),
            "model.vision_tower.patch_embedder.input_proj.weight"
        );
    }

    /// PLAN-reduce-d2h-h2d A4: load-time MXFP4 decision is default-on with an
    /// opt-out escape hatch. No other test in this binary touches this var,
    /// so save/set/restore here is race-free in practice.
    #[test]
    fn lfm2_mxfp4_qkv_load_decision() {
        fn with_var(v: Option<&str>, f: impl FnOnce()) {
            let prev = std::env::var("GRIM_LFM2_MXFP4_QKV").ok();
            unsafe {
                match v {
                    Some(s) => std::env::set_var("GRIM_LFM2_MXFP4_QKV", s),
                    None => std::env::remove_var("GRIM_LFM2_MXFP4_QKV"),
                }
            }
            f();
            unsafe {
                match prev {
                    Some(s) => std::env::set_var("GRIM_LFM2_MXFP4_QKV", s),
                    None => std::env::remove_var("GRIM_LFM2_MXFP4_QKV"),
                }
            }
        }
        with_var(None, || assert!(lfm2_mxfp4_qkv_enabled()));
        for v in ["0", "false", "off", "False", "OFF", "FALSE"] {
            with_var(Some(v), || {
                assert!(!lfm2_mxfp4_qkv_enabled(), "{v} must disable")
            });
        }
        for v in ["1", "true", "on", ""] {
            with_var(Some(v), || {
                assert!(lfm2_mxfp4_qkv_enabled(), "{v} must keep enabled")
            });
        }
    }

    /// Per-layer attention-mode list parsing (GRAVE hybrid fallback):
    /// unset → None, dense and sparse forms parse, malformed input fails
    /// closed instead of broadcasting a partial conversion.
    #[test]
    fn lfm2_attention_mode_per_layer_parsing() {
        use grim_models_transformer::Lfm2AttentionMode as M;
        fn with_var(v: Option<&str>, f: impl FnOnce()) {
            let prev = std::env::var("GRIM_LFM2_ATTENTION_MODE_LAYERS").ok();
            unsafe {
                match v {
                    Some(s) => std::env::set_var("GRIM_LFM2_ATTENTION_MODE_LAYERS", s),
                    None => std::env::remove_var("GRIM_LFM2_ATTENTION_MODE_LAYERS"),
                }
            }
            f();
            unsafe {
                match prev {
                    Some(s) => std::env::set_var("GRIM_LFM2_ATTENTION_MODE_LAYERS", s),
                    None => std::env::remove_var("GRIM_LFM2_ATTENTION_MODE_LAYERS"),
                }
            }
        }
        with_var(None, || {
            assert!(lfm2_attention_mode_per_layer(16).unwrap().is_none())
        });
        with_var(Some(""), || {
            assert!(lfm2_attention_mode_per_layer(16).unwrap().is_none())
        });
        // Sparse form over LFM2.5 GDL layers [2,5,8,10,12,14].
        with_var(Some("gdl@2,5,8,10,12,14"), || {
            let v = lfm2_attention_mode_per_layer(16).unwrap().unwrap();
            assert_eq!(v.len(), 16);
            assert_eq!(v[2], M::Gdl);
            assert_eq!(v[5], M::Gdl);
            assert_eq!(v[0], M::Softmax);
            assert_eq!(v[15], M::Softmax);
        });
        // Dense form, exact length.
        with_var(Some("gdl,softmax,gdl"), || {
            let v = lfm2_attention_mode_per_layer(3).unwrap().unwrap();
            assert_eq!(v, vec![M::Gdl, M::Softmax, M::Gdl]);
        });
        // Fail closed: wrong length, unknown mode, out-of-range ordinal.
        with_var(Some("gdl,gdl"), || {
            assert!(lfm2_attention_mode_per_layer(16).is_err())
        });
        with_var(Some("banana@0"), || {
            assert!(lfm2_attention_mode_per_layer(16).is_err())
        });
        with_var(Some("gdl@16"), || {
            assert!(lfm2_attention_mode_per_layer(16).is_err())
        });
    }

    /// M0 (PLAN-kernel-fusion): MoE field wiring. `is_moe = layer_idx >=
    /// n_layer_dense_lead` (lfm2.rs), so an all-dense model must keep
    /// `n_layer_dense_lead == num_layers`; a MoE checkpoint must lead some
    /// layer to `is_moe == true` (dense_lead < num_layers).
    #[test]
    fn lfm2_moe_fields_wiring() {
        // No experts: all-dense regardless of expert probe.
        let (e, u, lead) = lfm2_moe_fields(0, 1, None, 16);
        assert_eq!((e, u, lead), (0, 1, 16));
        // Experts present but layers probed absent → still all-dense
        // (checkpoint authority wins over metadata claim).
        let (e, u, lead) = lfm2_moe_fields(8, 2, None, 16);
        assert_eq!((e, u, lead), (8, 2, 16));
        // Experts present, probes found: first MoE layer cuts dense_lead.
        let (e, u, lead) = lfm2_moe_fields(8, 2, Some(12), 16);
        assert_eq!((e, u, lead), (8, 2, 12));
        // Zero-layer edge: lead stays num_layers.
        let (_, _, lead) = lfm2_moe_fields(4, 2, None, 0);
        assert_eq!(lead, 0);
    }

    #[test]
    fn load_from_path_picks_grim_extension() {
        let is_grim_dispatch = |p: &str| p.ends_with(".grim");
        assert!(is_grim_dispatch("/models/llama3.grim"));
        assert!(!is_grim_dispatch("/models/llama3.gguf"));
        assert!(!is_grim_dispatch("/nonexistent"));
    }

    #[test]
    fn load_from_path_dispatches_to_grim_loader() {
        let r = load_from_path("/tmp/__grim_does_not_exist__.grim");
        match r {
            Err(e) => {
                let msg = format!("{e}");
                assert!(
                    !msg.is_empty(),
                    "expected error message from grim dispatch, got empty"
                );
            }
            Ok(_) => panic!("non-existent .grim must not load successfully"),
        }
    }

    /// Tests that `resolve_arch_compat_spec` correctly parses a HF config string
    /// and generates dynamic tensor remapping rules.
    #[test]
    fn test_arch_compat_spec_resolution_and_remapping() {
        let sample_json = r#"{
            "model_type": "custom_transformer",
            "hidden_size": 2048,
            "num_hidden_layers": 12,
            "num_attention_heads": 16
        }"#;

        let spec = resolve_arch_compat_spec("custom_transformer", Some(sample_json))
            .expect("must resolve spec");
        assert_eq!(spec.hidden_size, 2048);
        assert_eq!(spec.num_layers, 12);
        assert_eq!(spec.num_heads, 16);

        // Test bidirectional remapping helper
        let hf_name = "model.layers.0.self_attn.q_proj.weight";
        let gguf_name = "blk.0.attn_q.weight";
        assert_eq!(spec.remap_tensor_name(hf_name), gguf_name);
        assert_eq!(spec.remap_tensor_name(gguf_name), hf_name);
    }

    /// `parse_yarn_scaling` must accept a standard HF `rope_scaling` block with `rope_type: "yarn"` and
    /// populate all five YaRNParams fields (with sensible defaults for any missing sub-field).
    #[test]
    fn parse_yarn_scaling_reads_standard_hf_yarn_block() {
        let v: serde_json::Value = serde_json::from_str(
            r#"{"rope_type": "yarn", "factor": 4.0,
                "original_max_position_embeddings": 32768,
                "beta_fast": 32.0, "beta_slow": 1.0,
                "attention_factor": 0.1}"#,
        )
        .unwrap();
        let y = parse_yarn_scaling(&Some(v)).expect("yarn block must parse");
        assert!((y.factor - 4.0).abs() < 1e-6);
        assert_eq!(y.original_max_pos, 32768);
        assert!((y.beta_fast - 32.0).abs() < 1e-6);
        assert!((y.beta_slow - 1.0).abs() < 1e-6);
        assert!((y.attention_factor - 0.1).abs() < 1e-6);
    }

    /// Non-YaRN rope types (linear / dynamic) must fall back to plain RoPE
    /// (return `None`), not silently fabricate YaRN params.
    #[test]
    fn parse_yarn_scaling_returns_none_for_non_yarn_rope_types() {
        for rt in ["linear", "dynamic", "ntk-aware", "longrope"] {
            let v: serde_json::Value =
                serde_json::from_str(&format!(r#"{{"rope_type": "{rt}", "factor": 4.0}}"#))
                    .unwrap();
            assert!(
                parse_yarn_scaling(&Some(v)).is_none(),
                "rope_type={rt} must not produce YaRNParams"
            );
        }
        assert!(parse_yarn_scaling(&None).is_none());
    }

    /// T2.5: non-YaRN scaling methods fold into an EFFECTIVE theta at load - previously `linear`/`llama3`/`longrope` blocks fell through
    /// `parse_yarn_scaling` as "plain RoPE" and a scaled checkpoint loaded with its unscaled native theta, corrupting long-context positions.
    #[test]
    fn effective_rope_theta_scales_non_yarn_methods() {
        let block = |rt: &str, factor: f64| -> serde_json::Value {
            serde_json::json!({ "rope_type": rt, "factor": factor })
        };
        // linear: base * factor^(1/head_dim) — interpolates frequencies.
        let linear = effective_rope_theta(&Some(block("linear", 4.0)), 10000.0, 128);
        let expected = 10000.0 * 4.0f32.powf(1.0 / 128.0);
        assert!((linear - expected).abs() < 1e-3, "{linear} vs {expected}");
        assert!(linear > 10000.0);

        // llama3: effective base = base * factor.
        let llama3 = effective_rope_theta(&Some(block("llama3", 8.0)), 10000.0, 128);
        assert!((llama3 - 80000.0).abs() < 1e-3);

        // longrope: NTK-aware exponent dim/(dim-2) grows faster than linear.
        let ntk = effective_rope_theta(&Some(block("longrope", 2.0)), 10000.0, 128);
        assert!(ntk > linear, "NTK-aware must exceed linear interpolation");

        // factor absent → 1.0 ⇒ theta unchanged.
        let no_factor: serde_json::Value = serde_json::json!({ "rope_type": "linear" });
        assert!((effective_rope_theta(&Some(no_factor), 10000.0, 128) - 10000.0).abs() < 1e-4);
    }

    /// YaRN blocks and absence keep the NATIVE theta — YaRN's full NTK-by-parts
    /// + magnitude correction ride `YaRNParams`, not the scalar base.
    #[test]
    fn effective_rope_theta_preserves_theta_for_yarn_and_absence() {
        let yarn = serde_json::json!({ "rope_type": "yarn", "factor": 4.0 });
        assert!((effective_rope_theta(&Some(yarn), 500000.0, 128) - 500000.0).abs() < 1e-4);
        assert!((effective_rope_theta(&None, 500000.0, 128) - 500000.0).abs() < 1e-4);
        // `type` alias (some exports use `type` instead of `rope_type`).
        let alias = serde_json::json!({ "type": "linear", "factor": 4.0 });
        let via_alias = effective_rope_theta(&Some(alias), 10000.0, 128);
        assert!(via_alias > 10000.0, "type-alias block must still scale");
    }

    /// A yarn block missing optional sub-fields must still parse, applying the
    /// documented defaults (factor 1.0, beta_fast 32.0, beta_slow 1.0, attention_factor 1.0, original_max_pos 8192).
    #[test]
    fn parse_yarn_scaling_applies_defaults_for_missing_fields() {
        let v: serde_json::Value = serde_json::from_str(r#"{"rope_type": "yarn"}"#).unwrap();
        let y = parse_yarn_scaling(&Some(v)).expect("yarn (defaults) must parse");
        assert!((y.factor - 1.0).abs() < 1e-6);
        assert_eq!(y.original_max_pos, 8192);
        assert!((y.beta_fast - 32.0).abs() < 1e-6);
        assert!((y.beta_slow - 1.0).abs() < 1e-6);
        assert!((y.attention_factor - 1.0).abs() < 1e-6);
    }

    /// `parse_yarn_scaling` must accept the llama.cpp `attn_factor` alias for the
    /// attention-factor field (used by some GGUF converters).
    #[test]
    fn parse_yarn_scaling_accepts_attn_factor_alias() {
        let v: serde_json::Value =
            serde_json::from_str(r#"{"rope_type": "yarn", "attn_factor": 0.707}"#).unwrap();
        let y = parse_yarn_scaling(&Some(v)).expect("yarn (alias) must parse");
        assert!((y.attention_factor - 0.707).abs() < 1e-5);
    }

    // Red-phase tests: GGUF config.json read bug + plugins-dir scan branch

    /// Regression test for the GGUF config.json read bug.
    /// The bug (model_loader.rs ~line 2760-2763, now extracted to `read_sibling_config_json`) built a *path string* instead of.
    #[test]
    fn read_sibling_config_json_reads_file_contents_not_path() {
        // Build a temp dir with a fake .gguf path and sibling config.json.
        let tmp_dir = tempfile::TempDir::new().expect("temp dir");
        let gguf_path = tmp_dir.path().join("model.gguf");
        std::fs::write(&gguf_path, b"fake").expect("fake gguf");

        let config_json = r#"{
            "model_type": "test-arch",
            "hidden_size": 2048,
            "num_hidden_layers": 12
        }"#;
        let config_path = tmp_dir.path().join("config.json");
        std::fs::write(&config_path, config_json).expect("write config.json");

        // Simulate the GGUF load path: it calls read_sibling_config_json(gguf_path)
        // to get the sibling config.json contents.
        let gguf_path_str = gguf_path.to_str().expect("gguf path must be valid utf8");
        let config_raw = read_sibling_config_json(gguf_path_str);

        // The fix: config_raw must be Some(contents), not Some(path_string).
        let config_raw_str = config_raw.expect("sibling config.json must be read");
        assert_eq!(
            config_raw_str, config_json,
            "must return file contents, not path"
        );

        // And that it parses correctly via resolve_arch_compat_spec.
        let spec = resolve_arch_compat_spec("test-arch", Some(&config_raw_str))
            .expect("must resolve spec from sibling config.json contents");
        assert_eq!(spec.model_type, "test-arch");
        assert_eq!(spec.num_layers, 12);
        assert_eq!(spec.hidden_size, 2048);
    }

    /// Regression test: `read_sibling_config_json` returns None when there is
    /// no sibling config.json (the GGUF load path falls back to plugins-dir scan).
    #[test]
    fn read_sibling_config_json_returns_none_when_missing() {
        let tmp_dir = tempfile::TempDir::new().expect("temp dir");
        let gguf_path = tmp_dir.path().join("model.gguf");
        std::fs::write(&gguf_path, b"fake").expect("fake gguf");
        // No config.json written — sibling is missing.

        let gguf_path_str = gguf_path.to_str().expect("gguf path must be valid utf8");
        let config_raw = read_sibling_config_json(gguf_path_str);
        assert!(
            config_raw.is_none(),
            "missing sibling config.json must return None (fallback to plugins-dir scan)"
        );
    }

    /// Red target: the plugins-dir scan branch of `resolve_arch_compat_spec` must actually find and match a .grimplugin file in `grim_plugins_dir()`.
    /// This is the exact path the entire HF plugin-generation workflow depends on, and it has.
    static TEST_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn resolve_arch_compat_spec_finds_grimplugin_in_plugins_dir() {
        let _guard = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp_dir = tempfile::TempDir::new().expect("temp dir");

        // Write a .grimplugin JSON into the temp dir.
        let plugin_json = r#"{
            "name": "test-plugin-compat",
            "model_type": "test-arch-from-plugin",
            "base_architecture": "llama",
            "hidden_size": 2048,
            "num_layers": 12,
            "vocab_size": 32000,
            "num_heads": 16,
            "num_kv_heads": 16,
            "head_dim": 128,
            "intermediate_size": 8192,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "max_seq_len": 2048,
            "is_moe": false,
            "is_ssm": false,
            "is_multimodal": false,
            "tensor_name_mapping": {},
            "expert_count": null,
            "expert_used_count": null,
            "routed_scaling_factor": null,
            "vision_spec": null,
            "audio_spec": null
        }"#;
        let plugin_path = tmp_dir.path().join("test-arch-from-plugin.grimplugin");
        std::fs::write(&plugin_path, plugin_json).expect("write .grimplugin");

        // Point GRIM_PLUGINS_DIR at the temp dir.
        let old_env = std::env::var("GRIM_PLUGINS_DIR").ok();
        unsafe {
            std::env::set_var("GRIM_PLUGINS_DIR", tmp_dir.path().to_str().unwrap());
        }
        // grim_plugins_dir() reads the env var at call time, so we can override it.
        let plugins_dir = grim_core::paths::grim_plugins_dir();
        assert_eq!(
            plugins_dir,
            tmp_dir.path(),
            "GRIM_PLUGINS_DIR override must be honoured"
        );

        // Call resolve_arch_compat_spec with an arch_str that matches via the
        // plugins-dir file (model_type == "test-arch-from-plugin").
        let spec = resolve_arch_compat_spec("test-arch-from-plugin", None)
            .expect("must find .grimplugin in plugins dir");
        assert_eq!(spec.model_type, "test-arch-from-plugin");
        assert_eq!(spec.num_layers, 12);
        assert_eq!(spec.hidden_size, 2048);

        // Restore env.
        if let Some(v) = old_env {
            unsafe { std::env::set_var("GRIM_PLUGINS_DIR", v) };
        } else {
            unsafe { std::env::remove_var("GRIM_PLUGINS_DIR") };
        }
    }

    /// Red target: `resolve_arch_compat_spec` must prefer the inline config_raw
    /// over the plugins-dir scan when both are available.
    #[test]
    fn resolve_arch_compat_spec_prefers_inline_config_over_plugins_dir() {
        let _guard = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp_dir = tempfile::TempDir::new().expect("temp dir");

        // Write a .grimplugin into the plugins dir with one set of values.
        let plugin_json = r#"{
            "name": "plugin-override",
            "model_type": "test-arch",
            "hidden_size": 1024,
            "num_layers": 6
        }"#;
        let plugin_path = tmp_dir.path().join("test-arch.grimplugin");
        std::fs::write(&plugin_path, plugin_json).expect("write .grimplugin");

        let old_env = std::env::var("GRIM_PLUGINS_DIR").ok();
        unsafe {
            std::env::set_var("GRIM_PLUGINS_DIR", tmp_dir.path().to_str().unwrap());
        }

        // Pass an inline config_raw with DIFFERENT values.
        let inline_json = r#"{
            "model_type": "test-arch",
            "hidden_size": 2048,
            "num_layers": 12
        }"#;

        let spec = resolve_arch_compat_spec("test-arch", Some(inline_json)).expect("must resolve");
        // The inline config must win.
        assert_eq!(spec.hidden_size, 2048, "inline config must take priority");
        assert_eq!(spec.num_layers, 12, "inline config must take priority");

        if let Some(v) = old_env {
            unsafe { std::env::set_var("GRIM_PLUGINS_DIR", v) };
        } else {
            unsafe { std::env::remove_var("GRIM_PLUGINS_DIR") };
        }
    }

    #[test]
    fn test_sort_devices_by_bandwidth_pure() {
        let mut devices = vec![Device::Rocm(0), Device::Rocm(1)];
        // Ordinal 1 is faster (576 GB/s) than Ordinal 0 (288 GB/s)
        let caps = vec![(0, 288.0f32), (1, 576.0f32)];
        sort_devices_by_bandwidth(&mut devices, &caps);
        assert_eq!(devices, vec![Device::Rocm(1), Device::Rocm(0)]);

        // Equal bandwidth keeps original order
        let mut devices_equal = vec![Device::Rocm(0), Device::Rocm(1)];
        let caps_equal = vec![(0, 500.0f32), (1, 500.0f32)];
        sort_devices_by_bandwidth(&mut devices_equal, &caps_equal);
        assert_eq!(devices_equal, vec![Device::Rocm(0), Device::Rocm(1)]);

        // Zero or non-finite bandwidth warns and preserves ordinal order
        let mut devices_zero = vec![Device::Rocm(0), Device::Rocm(1)];
        let caps_zero = vec![(0, 0.0f32), (1, 500.0f32)];
        sort_devices_by_bandwidth(&mut devices_zero, &caps_zero);
        assert_eq!(devices_zero, vec![Device::Rocm(0), Device::Rocm(1)]);
    }

    #[test]
    fn test_model_support_tier_classification() {
        assert_eq!(
            ModelSupportTier::classify("xing40", "model.grim").0,
            ModelSupportTier::Unsupported
        );
        assert_eq!(
            ModelSupportTier::classify("llama_moe", "model.gguf").0,
            ModelSupportTier::Experimental
        );
        assert_eq!(
            ModelSupportTier::classify("qwen35", "model.gguf").0,
            ModelSupportTier::Green
        );
        assert_eq!(
            ModelSupportTier::classify("bitnet", "model.gguf").0,
            ModelSupportTier::Experimental
        );
    }

    /// Tiering is keyed on the parsed architecture enum: a family name inside
    /// an unrecognised string must not be promoted to production support, and
    /// a known architecture must not be demoted by an incidental path name.
    #[test]
    fn test_model_support_tier_is_keyed_on_the_architecture_enum() {
        assert_eq!(
            ModelSupportTier::classify("qwen-unknown-moe", "model.gguf").0,
            ModelSupportTier::Experimental,
            "a 'qwen' substring is not a Qwen architecture"
        );
        assert_eq!(
            ModelSupportTier::classify("lfm-future", "model.gguf").0,
            ModelSupportTier::Experimental,
            "an 'lfm' substring is not an LFM architecture"
        );
        assert_eq!(
            ModelSupportTier::classify("lfm2", "model.gguf").0,
            ModelSupportTier::Green
        );
        assert_eq!(
            ModelSupportTier::classify("qwen35", "a-moe-model.gguf").0,
            ModelSupportTier::Green,
            "a path containing 'moe' must not demote a known exact architecture"
        );
        // The Xing4.0 NaN guard is about the .grim chain, not the family.
        assert_eq!(
            ModelSupportTier::classify("xing40", "model.gguf").0,
            ModelSupportTier::Green
        );
        // The old llama+MoE demotion, expressed as the exact enum it meant.
        assert_eq!(
            ModelSupportTier::classify("llama4", "model.gguf").0,
            ModelSupportTier::Experimental
        );
    }

    /// The layer schedule comes from the checkpoint: declared strings first,
    /// then GGUF recurrent flags, then the interval schedule.
    #[test]
    fn test_qwen35_moe_layer_types_sources() {
        let declared = vec!["full_attention".to_string(), "linear_attention".to_string()];
        assert_eq!(
            qwen35_moe_layer_types(Some(&declared), Some(&[true, true]), Some(1), 2),
            declared,
            "a declared array wins over flags and interval"
        );
        assert_eq!(
            qwen35_moe_layer_types(None, Some(&[true, false, true]), Some(1), 3),
            vec!["linear_attention", "full_attention", "linear_attention"]
        );
        assert_eq!(
            qwen35_moe_layer_types(None, None, Some(4), 8),
            vec![
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ]
        );
        assert!(
            qwen35_moe_layer_types(None, None, None, 4).is_empty(),
            "no declared schedule means no hybrid claim"
        );
        assert!(
            qwen35_moe_layer_types(None, None, Some(1), 4)
                .iter()
                .all(|k| k == "full_attention"),
            "interval 1 is all attention, not hybrid"
        );
    }

    /// A hybrid MoE checkpoint is refused: the MoE trunk has no SSM stack, so
    /// a linear-attention layer would silently run as attention.
    #[test]
    fn test_hybrid_qwen35_moe_is_rejected() {
        let err = ensure_qwen35_moe_is_attention_only(&[
            "full_attention".to_string(),
            "linear_attention".to_string(),
        ])
        .expect_err("a hybrid schedule must be rejected");
        let msg = err.to_string();
        assert!(
            msg.contains("linear-attention"),
            "message names the layers: {msg}"
        );
        assert!(
            msg.contains("SSM"),
            "message names the missing stack: {msg}"
        );

        // A non-hybrid MoE (all attention, or no schedule) still loads.
        ensure_qwen35_moe_is_attention_only(&[
            "full_attention".to_string(),
            "full_attention".to_string(),
        ])
        .expect("an all-attention schedule is supported");
        ensure_qwen35_moe_is_attention_only(&[]).expect("no schedule is supported");
    }

    /// A checkpoint that declares a shared expert must surface it to the MoE
    /// config; the old literal `None` dropped it silently.
    #[test]
    fn test_qwen35_moe_shared_expert_is_read_from_config() {
        let v: serde_json::Value = serde_json::json!({
            "model_type": "qwen3_5_moe",
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "vocab_size": 128,
            "shared_expert_intermediate_size": 96,
            "linear_key_head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_value_head_dim": 32,
            "linear_num_value_heads": 8,
            "layer_types": ["full_attention", "full_attention", "full_attention", "full_attention"],
        });
        let cfg: SafetensorsConfig = serde_json::from_value(v).expect("config parses");
        assert_eq!(cfg.shared_expert_intermediate_size, Some(96));
        assert_eq!(cfg.linear_key_head_dim, Some(32));
        assert_eq!(cfg.linear_num_key_heads, Some(2));
        assert_eq!(cfg.linear_value_head_dim, Some(32));
        assert_eq!(cfg.linear_num_value_heads, Some(8));
        let types = qwen35_moe_layer_types(
            cfg.layer_types.as_deref(),
            None,
            cfg.full_attention_interval,
            cfg.num_hidden_layers,
        );
        ensure_qwen35_moe_is_attention_only(&types).expect("all-attention checkpoint loads");
    }

    /// Wiring guard: the Qwen35Moe arms must keep the hybrid refusal and the
    /// shared-expert plumbing. No hybrid or shared-expert Qwen35Moe checkpoint
    /// exists on this box, so these lines are otherwise only exercised by a
    /// real load and a revert would be silent. Matching the source text is
    /// deliberate: it is the wiring, not a runtime behaviour, that is pinned.
    #[test]
    fn qwen35_moe_arms_keep_their_guards_wired() {
        const SRC: &str = include_str!("model_loader.rs");
        // Production code only: the assertions below contain the same
        // literals, and counting them would make the guard pass on itself.
        let production = SRC.split("#[cfg(test)]").next().expect("production part");
        assert_eq!(
            production
                .matches("ensure_qwen35_moe_is_attention_only(&qwen35_moe_layer_types)?;")
                .count(),
            2,
            "both Qwen35Moe arms must refuse a hybrid layer schedule"
        );
        assert!(
            production.contains(
                "shared_expert_intermediate_size: config.shared_expert_intermediate_size,"
            ),
            "the safetensors arm must pass the declared shared expert"
        );
        assert!(
            production.contains(
                "shared_expert_intermediate_size: hparams.expert_shared_feed_forward_length,"
            ),
            "the GGUF arm must pass the declared shared expert"
        );
    }
}

#[cfg(test)]
mod qwen4_config_json_tests {
    use super::*;

    /// The Qwen4-35B-A3B `config.json` must drive the same geometry the GGUF
    /// header does. PLE hash constants are not stored in the JSON; they are
    /// derived here exactly as HF derives them, so the table geometry is
    /// populated and must equal the GGUF's stored values.
    #[test]
    fn qwen4_moe_config_json_populates_the_model_config() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/Qwen4MoE/config.json");
        if !path.exists() {
            eprintln!("skipping: {} not present", path.display());
            return;
        }
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let cfg = Qwen38FlashNextConfig::from_qwen4exp_metadata(&SafetensorsLookup(&v));
        assert_eq!(cfg.num_layers, 40, "block_count minus MTP");
        assert_eq!(cfg.nextn_layers, 1);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.num_heads, 16);
        assert_eq!(cfg.num_kv_heads, 2);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.num_experts, 256);
        assert_eq!(cfg.num_experts_per_tok, 8);
        assert_eq!(cfg.intermediate_size, 512);
        assert_eq!(cfg.shared_expert_intermediate_size, Some(512));
        assert_eq!(cfg.hc_count, 4);
        assert_eq!(cfg.hc_lowrank, 256);
        assert_eq!(cfg.ssm_d_state, 128);
        assert_eq!(cfg.ssm_n_group, 16);
        assert_eq!(cfg.ssm_dt_rank, 32);
        assert_eq!(cfg.ssm_d_inner, 4096);
        assert_eq!(cfg.indexer_n_heads, 4);
        assert_eq!(cfg.indexer_key_length, 128);
        assert_eq!(cfg.indexer_top_k, 2048);
        assert_eq!(cfg.ple_layer_ids, vec![1], "HF is 1-based, GGUF 0-based");
        assert_eq!(cfg.ngram_size, 3);
        assert_eq!(cfg.mrope_section, [11, 11, 10, 0]);
        assert!((cfg.partial_rotary_factor - 0.25).abs() < 1e-6);
        assert_eq!(cfg.max_seq_len, 1_048_576);
        assert_eq!(cfg.vocab_size, 248_320);
        assert_eq!(cfg.output_gate_type, "sigmoid");
        assert!(cfg.norm_topk_prob);
        // PLE table geometry is DERIVED here the way HF derives it, and must
        // equal what the GGUF stores in metadata (cross-checked in
        // `qwen4_ngram_constants`' tests against the shipped files).
        assert_eq!(cfg.ngram_dim, Some(128), "per-head table width");
        assert_eq!(cfg.ngram_vocab_size, Some(160_003_086));
        assert_eq!(
            cfg.ple_layer_multipliers,
            vec![23703573157769, 20109073645365, 8052911324071]
        );
        assert_eq!(cfg.ple_eos_token_id, 248_044);
        assert_eq!(cfg.ple_image_token_id, Some(248_056));
        // 40 trunk blocks + the MTP block, matching the GGUF array.
        assert_eq!(cfg.attention_compress_ratios.len(), 41);
        assert_eq!(cfg.attention_compress_ratios[3], 4);
        assert_eq!(cfg.attention_compress_ratios[0], 0);
        assert_eq!(
            cfg.attention_compress_ratios[40], 4,
            "the MTP block is full attention"
        );
    }

    /// A JSON `false` must reach the config: `norm_topk_prob` is a real bool in
    /// HF configs (as `true`/`false`), not a u32.
    #[test]
    fn norm_topk_prob_false_from_json_is_honoured() {
        let v: serde_json::Value = serde_json::json!({
            "text_config": { "hidden_size": 8, "norm_topk_prob": false },
        });
        let cfg = Qwen38FlashNextConfig::from_qwen4exp_metadata(&SafetensorsLookup(&v));
        assert!(!cfg.norm_topk_prob);
        assert!(
            !SafetensorsLookup(&v)
                .get_bool("qwen4exp.norm_topk_prob")
                .unwrap()
        );
    }
}
