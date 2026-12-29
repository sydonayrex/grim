//! `grim run` — load a model, run a prompt, or start HTTP server.

use crate::catalog::resolve_model_path;
use grim_backend_cpu;
#[cfg(feature = "cuda")]
use grim_backend_cuda;
#[cfg(feature = "metal")]
use grim_backend_metal;
#[cfg(feature = "rocm")]
use grim_backend_rocm;
#[cfg(feature = "vulkan")]
use grim_backend_vulkan;
use grim_core::error::{Error, Result};
use grim_core::model::CausalLm;
use grim_core::sampler::{Sampler, SamplingParams};
use grim_core::session::{Inner as SessionInner, SessionT};
use grim_engine::{
    Engine, EngineConfig,
    model_loader::{load_model_from_gguf, load_model_from_grim, load_model_from_safetensors},
};
use grim_format::GgufTokenizer;

/// One-file speculative loading: when no --draft-model was given, a `.grim`
/// carrying an embedded MTP sidecar supplies the draft from the same file —
/// extracted to a content-addressed cache path (sha-prefixed, so repeat runs
/// reuse the extraction and different models never collide).
fn embedded_mtp_draft_path(model_path: &str) -> Option<String> {
    if !model_path.ends_with(".grim") {
        return None;
    }
    let att = grim_format::format::attachment_index_from_file(model_path)
        .ok()?
        .into_iter()
        .find(|a| a.kind == "mtp")?;
    let sha16: String = att
        .sha256
        .iter()
        .take(8)
        .map(|b| format!("{b:02x}"))
        .collect();
    let dest = std::env::temp_dir()
        .join("grim-sidecars")
        .join(format!("{sha16}-mtp.gguf"));
    match grim_format::format::extract_attachment_from_file(model_path, "mtp", &dest) {
        Ok(Some(p)) => {
            eprintln!(
                "[grim] embedded MTP sidecar -> draft model at {}",
                p.display()
            );
            Some(p.to_string_lossy().into_owned())
        }
        Ok(None) => None,
        Err(e) => {
            eprintln!("[grim] WARNING: embedded MTP sidecar extraction failed: {e}");
            None
        }
    }
}
use grim_models_transformer::{
    Chameleon, DecodeGraphModel, DeepSeek2, DeepSeek4, DeepSeek32, Gemma2, Lfm2, Lfm2Config, Llama,
    LlamaConfig, Mistral3, Qwen35,
};
use grim_tensor::{CoreTensorOps, Device};
use std::sync::Arc;

enum GraphDecodeResult {
    Sampled(u32),
    Logits(Box<grim_tensor::Tensor>),
    /// WI-2 exact MTP: multiple tokens emitted by one verify window.
    Emitted(Vec<u32>),
}

/// Shared tokenizer loader for the `grim run` entry points (M12/M15).
/// Sibling `.gguf` provider or sibling `tokenizer.json`; `None` when neither
/// exists. Non-UTF8 paths are a typed Config error (never `to_str().unwrap()`);
/// BOS token to prepend, per the checkpoint's own tokenizer contract.
///
/// Previously this searched a hardcoded name list (`<|startoftext|>`, `<s>`,
/// `<|im_start|>`) and pushed whatever it found. That guessed a token the
/// checkpoint never declared: Qwen3.8 declares `add_bos_token = false` and
/// `bos_token_id = 248044`, but the list matched `<|im_start|>` = 248045, which
/// was prepended anyway — including in `--raw` mode, where the prompt is meant
/// to go in verbatim. Feeding an undeclared special token at position 0 pushes
/// the model off-distribution and it emits well-formed garbage.
///
/// Now: prepend only when the CHECKPOINT says to, using the id it declares —
/// in every mode, including --raw. Raw means "no chat template", not "no
/// BOS": llama.cpp adds the BOS to verbatim prompts too (its --no-bos is a
/// separate switch), and LFM2.5 runs off-distribution without it (its
/// tokenizer pre-type "lfm2" defaults add_bos on; see tokenizer.rs). A
/// checkpoint that does not ask for a BOS (qwen35, or an explicit
/// add_bos_token = false) still gets none.
/// Stop ids a native-MTP wrapper must arm: nothing past an accepted stop
/// token may be committed to the verify window. Same list the sampling loop
/// checks; one source for every MTP arm.
fn mtp_stop_ids(tok: &GgufTokenizer) -> Vec<u32> {
    let mut stops: Vec<u32> = [
        tok.token_to_id.get("<|im_end|>").copied(),
        tok.token_to_id.get("<|endoftext|>").copied(),
        tok.token_to_id.get("</s>").copied(),
        tok.eos_token_id,
    ]
    .into_iter()
    .flatten()
    .collect();
    // eos can equal one of the named stops: keep the first occurrence only.
    let mut seen = Vec::<u32>::with_capacity(stops.len());
    stops.retain(|t| if seen.contains(t) { false } else { seen.push(*t); true });
    stops
}

fn bos_token_to_prepend(tok: &GgufTokenizer, _raw_mode: bool) -> Option<u32> {
    // When the checkpoint declares add_bos_token = true (or defaults on for lfm2/llama3),
    // prepend the declared bos_token_id even in raw mode so the model stays on distribution.
    if !tok.add_bos_token {
        return None;
    }
    tok.bos_token_id
}

/// a present-but-unreadable tokenizer warns loudly instead of vanishing into
/// `.ok()` — sampling defaults then stay CLI-provided, visibly.
fn load_run_tokenizer(
    path_obj: &std::path::Path,
    model_path_str: &str,
    use_gguf: bool,
    use_grim: bool,
    use_safetensors: bool,
) -> Result<Option<GgufTokenizer>> {
    if use_gguf {
        let provider = grim_format::GgufProvider::open(model_path_str)?;
        return Ok(Some(provider.tokenizer()?));
    }
    if use_grim {
        let gguf_path = path_obj.with_extension("gguf");
        if gguf_path.exists() {
            let gguf_str = gguf_path.to_str().ok_or_else(|| {
                grim_core::error::Error::Config(format!(
                    "sibling GGUF path is not valid UTF-8: {}",
                    gguf_path.display()
                ))
            })?;
            let provider = grim_format::GgufProvider::open(gguf_str)?;
            return Ok(Some(provider.tokenizer()?));
        }
    }
    if use_safetensors || use_grim {
        let dir = path_obj.parent().unwrap_or(std::path::Path::new("."));
        let tokenizer_json = dir.join("tokenizer.json");
        if !tokenizer_json.exists() {
            return Ok(None);
        }
        let json_str = tokenizer_json.to_str().ok_or_else(|| {
            grim_core::error::Error::Config(format!(
                "tokenizer.json path is not valid UTF-8: {}",
                tokenizer_json.display()
            ))
        })?;
        match grim_format::GgufTokenizer::from_hf_json(json_str) {
            Ok(t) => return Ok(Some(t)),
            Err(e) => {
                eprintln!(
                    "[grim run] WARNING: present tokenizer.json unreadable ({e}); continuing without tokenizer defaults"
                );
                return Ok(None);
            }
        }
    }
    Ok(None)
}

/// Emit diffable JSON startup config banner to stderr
pub(crate) fn emit_startup_config_banner(
    model: &dyn CausalLm,
    device: &Device,
    prompt_len: usize,
    max_tokens: usize,
) {
    let mut banner = serde_json::Map::new();
    banner.insert(
        "banner_type".into(),
        serde_json::Value::String("grim_config".into()),
    );

    // Device topology mapping (rocm ordinal -> sysfs card -> PCI bus)
    let mut devices_json = Vec::new();
    let gm = resolve_graph_model(model);
    let split_tuple = gm.and_then(|g| g.layer_devices_split()).unwrap_or((32, 32));

    if let Device::Rocm(_) = device {
        if let Ok(devs) = grim_backend_rocm::RocmDevice::probe() {
            for d in &devs {
                let ord = d.ordinal();
                let mut dev_map = serde_json::Map::new();
                dev_map.insert("rocm_idx".into(), serde_json::Value::Number(ord.into()));
                let pci = grim_backend_rocm::device::util::get_device_pci_bus_id(ord)
                    .unwrap_or_else(|| "unknown".into());
                let sysfs = grim_backend_rocm::device::util::get_device_sysfs_card(ord)
                    .unwrap_or_else(|| format!("card{ord}"));
                let arch = grim_backend_rocm::device::util::detect_gpu_arch(ord as i32);
                let (free, total) = grim_backend_rocm::device::capability_profiler::vram_info(ord);
                let (free_raw, _quantized_free, total_raw) =
                    grim_backend_rocm::device::capability_profiler::vram_info_detailed(ord);
                let layers = if ord == 0 {
                    split_tuple.0
                } else {
                    split_tuple.1
                };

                dev_map.insert("sysfs".into(), serde_json::Value::String(sysfs));
                dev_map.insert("pci".into(), serde_json::Value::String(pci));
                dev_map.insert("arch".into(), serde_json::Value::String(arch));
                dev_map.insert("layers".into(), serde_json::Value::Number(layers.into()));
                dev_map.insert(
                    "free_vram_mb".into(),
                    serde_json::Value::Number((free / (1024 * 1024)).into()),
                );
                dev_map.insert(
                    "total_vram_mb".into(),
                    serde_json::Value::Number((total / (1024 * 1024)).into()),
                );
                dev_map.insert(
                    "free_vram_raw_bytes".into(),
                    serde_json::Value::Number(free_raw.into()),
                );
                dev_map.insert(
                    "total_vram_raw_bytes".into(),
                    serde_json::Value::Number(total_raw.into()),
                );
                devices_json.push(serde_json::Value::Object(dev_map));
            }
        }
    }
    banner.insert("devices".into(), serde_json::Value::Array(devices_json));

    // Split
    let mut split_map = serde_json::Map::new();
    split_map.insert(
        "rocm:0".into(),
        serde_json::Value::Number(split_tuple.0.into()),
    );
    split_map.insert(
        "rocm:1".into(),
        serde_json::Value::Number(split_tuple.1.into()),
    );
    banner.insert("split".into(), serde_json::Value::Object(split_map));

    // KV Cache
    let kv_fmt = grim_backend_rocm::parse_kv_arena_env(
        std::env::var("GRIM_KV_ARENA")
            .ok()
            .as_deref()
            .unwrap_or("q8_1"),
    )
    .unwrap_or(grim_backend_rocm::KvArenaFormat::Q8_1);
    let kv_cap: usize = std::env::var("GRIM_KV_CACHE_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let mut kv_map = serde_json::Map::new();
    kv_map.insert(
        "dtype".into(),
        serde_json::Value::String(format!("{kv_fmt:?}")),
    );
    kv_map.insert("capacity".into(), serde_json::Value::Number(kv_cap.into()));
    let bytes_per_elem = kv_fmt.bytes_per_elem();
    let qwen_attn_layers = 16;
    let n_kv = 4;
    let head_dim = 256;
    let dev0_attn_layers =
        (split_tuple.0 * qwen_attn_layers) / (split_tuple.0 + split_tuple.1).max(1);
    let dev1_attn_layers = qwen_attn_layers - dev0_attn_layers;
    let dev0_kv_mb = (dev0_attn_layers * n_kv * head_dim * 2 * kv_cap) as f32 * bytes_per_elem
        / (1024.0 * 1024.0);
    let dev1_kv_mb = (dev1_attn_layers * n_kv * head_dim * 2 * kv_cap) as f32 * bytes_per_elem
        / (1024.0 * 1024.0);
    kv_map.insert(
        "dev0_bytes_mb".into(),
        serde_json::Value::Number(
            serde_json::Number::from_f64(dev0_kv_mb as f64).unwrap_or(serde_json::Number::from(0)),
        ),
    );
    kv_map.insert(
        "dev1_bytes_mb".into(),
        serde_json::Value::Number(
            serde_json::Number::from_f64(dev1_kv_mb as f64).unwrap_or(serde_json::Number::from(0)),
        ),
    );
    banner.insert("kv".into(), serde_json::Value::Object(kv_map));

    // Dot4 kernels
    let dot4_enabled = !matches!(
        std::env::var("GRIM_DOT_GEMV").as_deref(),
        Ok("0" | "false" | "off")
    );
    let mut dot4_map = serde_json::Map::new();
    dot4_map.insert("enabled".into(), serde_json::Value::Bool(dot4_enabled));
    dot4_map.insert("iq4nl".into(), serde_json::Value::Bool(dot4_enabled));
    dot4_map.insert("iq4xs".into(), serde_json::Value::Bool(dot4_enabled));
    dot4_map.insert("q4k".into(), serde_json::Value::Bool(dot4_enabled));
    dot4_map.insert("q5k".into(), serde_json::Value::Bool(dot4_enabled));
    dot4_map.insert("q6k".into(), serde_json::Value::Bool(dot4_enabled));
    banner.insert("dot4".into(), serde_json::Value::Object(dot4_map));

    // Dequant prefill path
    let dequant_on = !matches!(
        std::env::var("GRIM_PREFILL_DEQUANT_GEMM").as_deref(),
        Ok("0" | "false" | "off")
    );
    let dequant_min_m: usize = std::env::var("GRIM_PREFILL_DEQUANT_MIN_M")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let mut dequant_map = serde_json::Map::new();
    dequant_map.insert("enabled".into(), serde_json::Value::Bool(dequant_on));
    dequant_map.insert(
        "min_m".into(),
        serde_json::Value::Number(dequant_min_m.into()),
    );
    banner.insert(
        "dequant_prefill".into(),
        serde_json::Value::Object(dequant_map),
    );

    // Chunk size
    let chunk_size = compute_auto_chunk_size(prompt_len, max_tokens);
    banner.insert(
        "chunk_size".into(),
        serde_json::Value::Number(chunk_size.into()),
    );

    // Active env flags
    let mut flags_map = serde_json::Map::new();
    let dev0 = grim_backend_rocm::RocmDevice::shared(0);
    if let Ok(h0) = dev0.get_rocblas_handle() {
        let mut mode: grim_backend_rocm::RocblasAtomicsMode = 0;
        unsafe {
            grim_backend_rocm::rocblas_get_atomics_mode(h0, &mut mode);
        }
        flags_map.insert(
            "rocblas_atomics_mode".into(),
            serde_json::Value::Number(mode.into()),
        );
        flags_map.insert(
            "rocblas_atomics_not_allowed".into(),
            serde_json::Value::Bool(mode == grim_backend_rocm::rocblas_atomics_not_allowed),
        );
    }
    for key in [
        "GRIM_KV_ARENA",
        "GRIM_DECODE_W4A4",
        "GRIM_BW_PLACEMENT",
        "GRIM_SPLIT_LAYERS",
        "GRIM_PREWARM",
        "GRIM_PREFILL_CHUNK_SIZE",
        "GRIM_ROCBLAS_DETERMINISTIC",
        "GRIM_POISON_ALLOC",
    ] {
        let val = std::env::var(key).unwrap_or_else(|_| "default".into());
        flags_map.insert(key.into(), serde_json::Value::String(val));
    }
    banner.insert("flags".into(), serde_json::Value::Object(flags_map));

    if let Ok(json_str) = serde_json::to_string(&banner) {
        eprintln!("{json_str}");
    }
}

/// Single source of truth for DecodeGraph KV arena capacity (rows).
#[cfg(feature = "rocm")]
fn resolve_kv_cache_len() -> usize {
    std::env::var("GRIM_KV_CACHE_LEN")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(4096)
}

/// Query minimum free VRAM (in MiB) across all active ROCm devices.
#[cfg(feature = "rocm")]
pub(crate) fn min_free_rocm_vram_mb() -> Option<u64> {
    let mut min_free_mb: Option<u64> = None;
    for ord in 0..8usize {
        let (free_raw, _q, total_raw) =
            grim_backend_rocm::device::capability_profiler::vram_info_detailed(ord);
        if total_raw == 0 {
            break;
        }
        let mb = free_raw / (1024 * 1024);
        min_free_mb = Some(min_free_mb.map_or(mb, |cur| cur.min(mb)));
    }
    min_free_mb
}

/// Decide whether to pre-capture DecodeGraph(s) during load-time prewarm.
/// For long contexts (`kv_cap > 4096`) or tight VRAM (`< 4096 MiB` free), defer
/// capture to decode step 1 so `~2.75 GiB` of DecodeGraph arena/checkpoint
/// scratch is not held simultaneously with multi-chunk prefill activations
/// (prevents `rocm:1` OOM under `GRIM_MTP=on` at `28k`).
pub(crate) fn should_prewarm_decode_graph(kv_cap: usize, min_free_mb: Option<u64>) -> bool {
    if kv_cap > 4096 {
        return false;
    }
    if let Some(mb) = min_free_mb {
        if mb < 4096 {
            return false;
        }
    }
    true
}

/// gfx12 (RDNA4) tolerates a much larger prefill chunk than the conservative
/// default. Measured on gfx12: 20K prompt +12.1%, 64K +2.6%, UD-Q4_K_XL 20K
/// +26%, first-token KL <= 5e-5.
#[cfg(test)]
pub(crate) const PREFILL_CHUNK_CEILING_GFX12: usize = 32768;
/// Conservative ceiling for every other arch.
#[cfg(test)]
pub(crate) const PREFILL_CHUNK_CEILING_DEFAULT: usize = 4096;

/// Pure arch -> chunk ceiling. Unknown arch never raises the ceiling.
#[cfg(test)]
pub(crate) fn chunk_ceiling_for_arch(gcn_arch: &str) -> usize {
    match gcn_arch {
        "gfx1200" | "gfx1201" => PREFILL_CHUNK_CEILING_GFX12,
        _ => PREFILL_CHUNK_CEILING_DEFAULT,
    }
}

/// Pure VRAM -> chunk_size mapping with an explicit `>= 512` floor so 200k KV
/// shrinking free VRAM never collapses chunk size below 512.
#[cfg(test)]
pub(crate) fn compute_auto_chunk_size_for_vram(min_free_mb: u64, gcn_arch: &str) -> usize {
    grim_engine::prefill_chunk_cap::chunk_for_free_mb(min_free_mb, gcn_arch)
}

/// Pure VRAM + planned KV -> chunk_size mapping: subtracts planned per-card KV
/// MiB from pre-KV free VRAM so long-context runs (200k/262k) clamp to 512
/// before the KV arena lands.
pub(crate) fn compute_auto_chunk_size_for_vram_after_kv(
    min_free_mb: u64,
    planned_kv_mb: u64,
    gcn_arch: &str,
) -> usize {
    grim_engine::prefill_chunk_cap::clamp_after_planned_kv(min_free_mb, planned_kv_mb, gcn_arch)
}

/// Env vars the >=128k long-context auto-profile would set. Any of these being
/// already present in the environment disables the profile (least-surprise:
/// explicit user configuration always wins — see the GRIM_KV_ARENA rule).
/// NOTE: `GRIM_MTP_DRAFT_CHAIN` is deliberately NOT in the profile. The
/// originally-reported defect was misread as "prefill-start death": the log
/// evidence (/tmp/auto.log, 2026-11-27 13:34) shows the FULL prefill (134,278
/// tokens) and decode completed, then the process exited rc=1 silently after
/// the final summary — a TEARDOWN-time failure. On the chunk-512 binary
/// (86f9eb99+) two fresh DC=1 runs at 130,886 and 134,278 tokens completed
/// rc=0; `NextnDecodeGraph` now has an ordered Drop (event sync -> device
/// sync -> graph evict -> event destroy -> pinned free, loud breadcrumbs).
/// Manual-only until one clean post-fix reproduction of the rc=1 is either
/// observed (breadcrumbs will name the failing HIP call) or ruled out.
pub(crate) const LONGCTX_PROFILE_VARS: [&str; 7] = [
    "GRIM_KV_ARENA",
    "GRIM_SPLIT_LAYERS",
    "GRIM_SPARSE_PREFILL_PCT",
    "GRIM_SPARSE_DECODE_PCT",
    "GRIM_MTP",
    "GRIM_MTP_NEXTN_BACKFILL",
    "GRIM_PREFILL_CHUNK_SIZE",
];

/// Pure selector for the measured 262k long-context configuration. Fires only
/// when the request needs >= 131072 context on EXACTLY two RDNA4 (gfx1200/
/// gfx1201) cards and none of [`LONGCTX_PROFILE_VARS`] is already set.
/// `env_set` = profile var names already present in the environment.
pub(crate) fn auto_longctx_profile(
    ctx_tokens: usize,
    device_count: usize,
    gpu_targets: &[&str],
    env_set: &[&str],
) -> Option<Vec<(&'static str, &'static str)>> {
    const LONGCTX_MIN: usize = 131_072;
    if ctx_tokens < LONGCTX_MIN {
        return None;
    }
    if device_count != 2 {
        return None;
    }
    if gpu_targets.len() != 2
        || !gpu_targets
            .iter()
            .all(|t| matches!(*t, "gfx1200" | "gfx1201"))
    {
        return None;
    }
    if LONGCTX_PROFILE_VARS.iter().any(|v| env_set.contains(v)) {
        return None;
    }
    Some(vec![
        ("GRIM_KV_ARENA", "k8v4"),
        ("GRIM_SPLIT_LAYERS", "33,31"),
        // 25% is the proven 3/3-needle budget (12% clips needle tails without
        // the halo fix; the tail-protection kernel landed alongside).
        ("GRIM_SPARSE_PREFILL_PCT", "25"),
        ("GRIM_SPARSE_DECODE_PCT", "25"),
        // GRIM_MTP stays OFF in the profile until lossless verify lands. The
        // fast M=2 verify path is NOT token-identical to MTP-off decode (first
        // divergence at a ~0.36-logit near-tie), so shipping it as the >=128k
        // default would make long-context decode silently lossy. The slot is
        // kept (as "off") so LONGCTX_PROFILE_VARS stays 7 and a future opt-in
        // is a one-line flip here; GRIM_MTP_NEXTN_BACKFILL=0 is inert without
        // MTP and is retained for that flip.
        ("GRIM_MTP", "off"),
        // Nextn backfill is disabled at 262k for VRAM; costs ~0.4 tok/step of
        // MTP acceptance (1.45 vs 1.89 with backfill) but fits the cards.
        // GRIM_MTP_DRAFT_CHAIN is excluded: see the LONGCTX_PROFILE_VARS doc.
        // chunk=512 is part of the proven manual 200k/262k operating point —
        // at these sizes auto-chunk's residual estimate leaves rocm:1's slab
        // exhausted mid-prefill at 2048 (783 KB hipMalloc(slab) failure).
        ("GRIM_MTP_NEXTN_BACKFILL", "0"),
        ("GRIM_PREFILL_CHUNK_SIZE", "512"),
    ])
}

#[cfg(feature = "rocm")]
fn planned_kv_arena_per_card_mb(prompt_len: usize) -> u64 {
    let kv_fmt = match std::env::var("GRIM_KV_ARENA")
        .unwrap_or_else(|_| "q8_1".into())
        .to_lowercase()
        .as_str()
    {
        "f16" => grim_backend_rocm::KvArenaFormat::F16,
        "f32" => grim_backend_rocm::KvArenaFormat::F32,
        "k8v4" | "q8v4" => grim_backend_rocm::KvArenaFormat::K8V4,
        _ => grim_backend_rocm::KvArenaFormat::Q8_1,
    };
    let kv_cap: usize = std::env::var("GRIM_KV_CACHE_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(prompt_len.max(4096));
    let mut n_devs = 0usize;
    for ord in 0..8usize {
        if grim_backend_rocm::device::capability_profiler::vram_info_detailed(ord).2 == 0 {
            break;
        }
        // The HIP driver exposes phantom gfx900 devices past the real GPUs;
        // counting them divided the attention layers by 8 and under-estimated
        // planned KV ~3x (691 MB vs the real ~1.9 GiB/card at 200k K8V4),
        // which kept chunk_size too large and exhausted rocm:1's slab.
        let arch = grim_backend_rocm::device::util::detect_gpu_arch(ord as i32);
        if arch == "gfx1200" || arch == "gfx1201" {
            n_devs += 1;
        }
    }
    let n_devs = n_devs.max(1);
    let attn_layers_per_card = 16usize.div_ceil(n_devs);
    let bytes =
        (attn_layers_per_card * 4 * 256 * 2 * kv_cap) as f64 * kv_fmt.bytes_per_elem() as f64;
    (bytes / (1024.0 * 1024.0)).ceil() as u64
}

/// Compute auto chunk size from measured free VRAM minus planned per-card KV
/// arena bytes (default 4096, clamped when residual VRAM on any active ROCm
/// device is tight so long prompts do not OOM on prefill intermediates).
pub(crate) fn compute_auto_chunk_size(prompt_len: usize, _max_tokens: usize) -> usize {
    if let Ok(v) = std::env::var("GRIM_PREFILL_CHUNK_SIZE") {
        if let Ok(n) = v.parse::<usize>() {
            return n.max(16);
        }
    }
    #[cfg(feature = "rocm")]
    {
        if let Some(mb) = min_free_rocm_vram_mb() {
            let kv_mb = planned_kv_arena_per_card_mb(prompt_len);
            let residual_mb = mb.saturating_sub(kv_mb);
            let arch = grim_backend_rocm::device::util::detect_gpu_arch(0);
            // Cap at 4096 even when VRAM is plentiful: the GDN chunk64 scan
            // allocates four [T, ssm_d_inner] f32 workspaces (~4 x T x 4096 x 4 B),
            // i.e. ~1.1 GB at T=16843, which OOM'd a 16.8k prefill that fit the
            // VRAM heuristic. 4096 rows is ~268 MB.
            let chunk = compute_auto_chunk_size_for_vram_after_kv(mb, kv_mb, &arch).min(4096);
            if chunk < 4096 && prompt_len > chunk {
                eprintln!(
                    "[prefill-chunk] clamped chunk_size 4096 -> {chunk} (min_free_vram={mb} MiB, planned_kv={kv_mb} MiB, residual={residual_mb} MiB, prompt_len={prompt_len})"
                );
            }
            return chunk;
        }
    }
    4096
}

/// Resolve a `&dyn DecodeGraphModel` from a model reference, unwrapping `SpeculativeCausalLm`
/// when operating under single-token `Strategy::Plain`. Fails closed (`None`) if wrapped under
/// multi-token strategies (e.g. DSpark) during decode steps to prevent KV state / token offset corruption.
pub(crate) fn resolve_graph_model<'a>(model: &'a dyn CausalLm) -> Option<&'a dyn DecodeGraphModel> {
    resolve_graph_model_inner(model, false)
}

/// Resolve the underlying `DecodeGraphModel` even when wrapped by `SpeculativeCausalLm` (e.g. for
/// load-time u4 lane-weight prewarm).
pub(crate) fn resolve_graph_model_for_prewarm<'a>(model: &'a dyn CausalLm) -> Option<&'a dyn DecodeGraphModel> {
    resolve_graph_model_inner(model, true)
}

fn resolve_graph_model_inner<'a>(model: &'a dyn CausalLm, allow_speculative: bool) -> Option<&'a dyn DecodeGraphModel> {
    let target: &'a dyn CausalLm = if let Some(spec) = model
        .as_any()
        .downcast_ref::<grim_speculative::SpeculativeCausalLm>(
    ) {
        if !allow_speculative && spec.strategy() != grim_speculative::Strategy::Plain {
            return None;
        }
        spec.inner_target()
    } else {
        model
    };
    let target: &'a dyn CausalLm = if let Some(mtp) = target
        .as_any()
        .downcast_ref::<grim_speculative::Qwen35MtpAdapter>()
    {
        mtp.inner().as_ref()
    } else {
        target
    };

    if let Some(m) = target.as_any().downcast_ref::<Lfm2>() {
        Some(m)
    } else if let Some(m) = target.as_any().downcast_ref::<Llama>() {
        Some(m)
    } else if let Some(m) = target.as_any().downcast_ref::<Mistral3>() {
        Some(m)
    } else if let Some(m) = target.as_any().downcast_ref::<Qwen35>() {
        Some(m)
    } else if let Some(m) = target.as_any().downcast_ref::<Gemma2>() {
        Some(m)
    } else if let Some(m) = target.as_any().downcast_ref::<DeepSeek2>() {
        Some(m)
    } else if let Some(m) = target.as_any().downcast_ref::<DeepSeek32>() {
        Some(m)
    } else if let Some(m) = target.as_any().downcast_ref::<DeepSeek4>() {
        Some(m)
    } else if let Some(m) = target
        .as_any()
        .downcast_ref::<grim_models_transformer::Xing40>()
    {
        Some(m)
    } else if let Some(m) = target.as_any().downcast_ref::<Chameleon>() {
        Some(m)
    } else if let Some(m) = target
        .as_any()
        .downcast_ref::<grim_models_transformer::MiniMaxM3>()
    {
        Some(m)
    } else if let Some(m) = target
        .as_any()
        .downcast_ref::<grim_models_transformer::Glm4MoeLite>()
    {
        Some(m)
    } else if let Some(m) = target
        .as_any()
        .downcast_ref::<grim_models_transformer::GraniteMoeHybrid>()
    {
        Some(m)
    } else if let Some(m) = target
        .as_any()
        .downcast_ref::<grim_models_transformer::HyV3>()
    {
        Some(m)
    } else if let Some(m) = target
        .as_any()
        .downcast_ref::<grim_models_transformer::inkling2_loop::Inkling2Loop>()
    {
        Some(m)
    } else {
        grim_models_transformer::llama_wrapper_graph_model(target.as_any())
    }
}

/// Probe hook (`GRIM_M2_ARENA_DUMP`): raw first 64 KiB of layer 3's K/V arena,
/// tagged so pre-window and post-replay snapshots can be compared byte-wise.
fn dump_layer3_kv_arena(dir: &str, tag: &str, buffers: &grim_backend_rocm::DecodeGraphBuffers) {
    use grim_tensor::BackendStorage as _;
    let _ = std::fs::create_dir_all(dir);
    for (name, arena) in [("k", &buffers.k_arena[3]), ("v", &buffers.v_arena[3])] {
        let _gd = grim_backend_rocm::device::util::DeviceGuard::set(
            arena.device_ordinal() as i32,
        );
        if let Some(p) = arena.device_ptr() {
            let n = 64 * 1024;
            let mut host = vec![0u8; n];
            unsafe {
                let _ = grim_backend_rocm::hipMemcpy(
                    host.as_mut_ptr() as *mut std::ffi::c_void,
                    p as *const std::ffi::c_void,
                    n,
                    grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                );
            }
            let _ = std::fs::write(format!("{dir}/{tag}_arena_{name}3.bin"), &host);
        }
    }
}

/// i-was-dumb-graph.md Phase 5 + twinkie-zombieland P0: decode-loop graph trigger (LFM2 + ROCm only).
/// If GPU sampler can be used, samples directly from device logits with zero D2H!
/// Falls back to reading logits to host only when repeat penalty or CPU sampler is forced.
fn try_graph_decode_step(
    model: &dyn CausalLm,
    device: &Device,
    token_id: u32,
    vocab: usize,
    graph: &std::sync::Arc<std::sync::Mutex<Option<grim_backend_rocm::FullDecodeGraph>>>,
    graph_retry: &mut grim_backend_rocm::graph_capture::GraphRetryPolicy,
    graph_fallback_step: &mut Option<usize>,
    sampling_params: &SamplingParams,
    seed: u64,
    step: usize,
    allow_gpu_sample: bool,
    history: &[u32],
    // Session reference for generic KV arena seeding (`None` → fail closed to eager).
    mut session: Option<&mut dyn grim_core::session::SessionT>,
    // Rows valid in every dense arena (prompt_len + decode steps so far).
    valid_rows: u32,
    // GRAVE task 0.3 follow-up: set when decode has reached the graph's hard
    // capacity. Capacity exhaustion is a CLEAN STOP (like any engine's context
    // window) — falling back to eager here would run against a stale session
    // (the graph owns all rows appended since capture) and emit garbage.
    ctx_exhausted: &mut bool,
    // Set when the previous call captured a fresh graph: the capture bracket
    // only RECORDS (it does not execute), so the capture-step token never
    // entered graph state. The eager forward for that step ran in the caller
    // afterwards — re-seed from the session once, at the first replay.
    just_captured: &mut bool,
) -> Option<GraphDecodeResult> {
    // who-dat.md P3-10: a transient capture/replay failure no longer kills
    // graph decode for the rest of the run — the policy re-arms after
    // `GRIM_GRAPH_RETRY_INTERVAL` eager steps (default 32), capped by
    // `GRIM_GRAPH_MAX_RETRIES` (default 3; 0 = old one-shot behaviour).
    if !graph_retry.should_attempt(step) || !grim_backend_rocm::decode_graph_enabled() {
        return None;
    }
    // Graph-served MTP (seq=N verify) owns the VRAM budget: the M=1 driver
    // graph's scratch arena on top of it OOMs the M=n capture.
    if grim_speculative::inkling2_graph_mtp_active() {
        return None;
    }
    if !matches!(device, Device::Rocm(_)) {
        return None;
    }

    let m1_early_adopt = std::env::var_os("GRIM_MTP_M1_VERIFY").is_some()
        && valid_rows <= 512
        && model
            .as_any()
            .downcast_ref::<grim_speculative::SpeculativeCausalLm>()
            .is_some();
    let graph_model: &dyn DecodeGraphModel = match if m1_early_adopt {
        // WI-2 M=1 verify: unwrap the speculative wrapper to the inner Qwen35 so
        // the M=1 graph is adopted at step 1, before the MTP draft machinery
        // touches the session KV (the wrapper then reuses this adopted graph).
        resolve_graph_model_inner(model, true)
    } else {
        resolve_graph_model(model)
    } {
        Some(m) => m,
        None => {
            if step == 0 {
                eprintln!("[grim] decode-graph: model has no DecodeGraphModel impl (using eager decode)");
            }
            return None;
        }
    };
    // Lazily allocate once; stable addresses across steps.
    let graph_ctx = resolve_kv_cache_len();
    let mut graph_guard = graph.lock().unwrap_or_else(|e| e.into_inner());
    let graph = &mut *graph_guard;
    if graph.is_none() {
        // GRAVE task 0.3 (revised after research review): capacity exhaustion
        // is a clean stop, NOT an eager fallback — the eager session is stale
        // by every row the graph appended since capture, so switching modes
        // mid-run emits garbage. Raise GRIM_KV_CACHE_LEN for longer runs.
        if (valid_rows as usize) + 1 >= graph_ctx {
            *ctx_exhausted = true;
            eprintln!(
                "[grim] decode-graph: context capacity {} rows reached at step {}; \
                 stopping. Raise GRIM_KV_CACHE_LEN for longer contexts.",
                graph_ctx, step
            );
            return None;
        }
        let (adopted_mask, adopted_bytes) = if let Some(sess) = session.as_deref_mut() {
            graph_model.prepare_zero_copy_kv_adopt(sess, graph_ctx)
        } else {
            (Vec::new(), 0)
        };
        let any_adopted = adopted_bytes > 0;
        match graph_model.get_or_create_decode_graph(graph_ctx, 1) {
            Ok(mut g) => {
                let saved_row0 = if any_adopted {
                    graph_model.snapshot_adopted_kv_row0(&g, &adopted_mask)
                } else {
                    Vec::new()
                };
                // Slot-based models (Inkling2) move their per-slot KV arenas and
                // ShortConv rings into the graph here, re-seeding them onto each
                // segment device. Must run before the warmups so those walks see
                // attached state. Default impl is a no-op.
                if let Some(sess) = session.as_deref_mut() {
                    if let Err(e) = graph_model.attach_decode_graph_arenas(sess, &g.buffers) {
                        graph_retry.note_fail(step);
                        *graph_fallback_step = Some(step);
                        eprintln!(
                            "[grim] decode-graph: attach failed at step {step} ({e}); eager fallback (retry {})",
                            graph_retry.failures()
                        );
                        if any_adopted {
                            if let Some(sess) = session.as_deref_mut() {
                                graph_model.return_adopted_kv_to_session(g, sess, &adopted_mask, &saved_row0);
                            }
                        }
                        return None;
                    }
                }
                // Seed = copy prompt state (KV arenas + conv rings) from the
                // eager session into the graph pool. Runs OUTSIDE any capture
                // bracket (D2D + H2D + sync are capture-poison) and AFTER the
                // warmups (their state writes are discarded by the seed).
                macro_rules! seed_from_session {
                    ($g:expr) => {
                        (|| -> std::result::Result<(), String> {
                            if any_adopted {
                                graph_model.restore_adopted_kv_row0(&mut $g, &saved_row0, valid_rows);
                                eprintln!(
                                    "[decode-graph] zero-copy adopted {:.1} MiB of eager Q8_1 KV arenas (1.0x peak)",
                                    adopted_bytes as f64 / (1024.0 * 1024.0)
                                );
                            }
                            let sess = session.as_deref().ok_or_else(|| "no session".to_string())?;
                            let Device::Rocm(ordinal) = *device else {
                                return Err("non-ROCm device".to_string());
                            };
                            let dev = grim_backend_rocm::RocmDevice::shared(ordinal);
                            let adopted_cnt = adopted_mask.iter().filter(|&&b| b).count();
                            if graph_model.kv_seeding_is_model_internal() {
                                // Slot-based models (Inkling2) already moved and
                                // re-seeded their per-slot arenas during attach;
                                // replay positions must follow the adopted rows.
                                eprintln!("[seed-summary] model manages its own KV state; skipping export (valid_rows={valid_rows})");
                                $g.buffers.current_pos = valid_rows;
                            } else if adopted_cnt == 0 {
                                let srcs = graph_model
                                    .eager_kv_seed_sources(sess, valid_rows)
                                    .map_err(|e| format!("export: {e}"))?;
                                let kv_seeded = srcs.iter().filter(|s| s.is_some()).count();
                                eprintln!("[seed-summary] found {kv_seeded} kv_seeds, valid_rows={valid_rows}");
                                if valid_rows > 0 && kv_seeded == 0 {
                                    return Err(format!("expected attention KV seed sources for valid_rows={valid_rows}, found 0"));
                                }
                                $g.buffers
                                    .seed_kv_arena_from_eager(&dev, &srcs)
                                    .map_err(|e| format!("seed: {e}"))?;
                                // GDL layers: D2D copy eager recurrent state into the
                                // graph's GDL state buffer so replay doesn't start
                                // from zero after prefill.
                                $g.buffers
                                    .seed_gdl_state_from_eager(&dev, &srcs)
                                    .map_err(|e| format!("gdl seed: {e}"))?;
                            } else {
                                eprintln!("[seed-summary] zero-copy adopted {adopted_cnt} full-attn KV layers, valid_rows={valid_rows}");
                            }
                            if valid_rows > 0 && $g.buffers.current_pos != valid_rows {
                                return Err(format!(
                                    "seed_kv_arena_from_eager left current_pos={} != valid_rows={valid_rows}",
                                    $g.buffers.current_pos
                                ));
                            }
                            // Recurrent (ShortConv) layers: seed the graph's conv
                            // rings from wherever the eager prefill left the live
                            // state. D2D prefill writes conv_state_dev and never
                            // the host mirror — seeding from the mirror would
                            // replay every recurrent layer against zeros. Prefer
                            // the device rings; fall back to the host mirror.
                            let conv_dev_seeds = graph_model
                                .eager_conv_device_seed_sources(sess)
                                .map_err(|e| format!("conv dev export: {e}"))?;
                            let any_conv = conv_dev_seeds.iter().filter(|s| s.is_some()).count();
                            eprintln!("[seed-summary] found {any_conv} conv_dev_seeds");
                            if conv_dev_seeds.iter().any(|s| s.is_some()) {
                                $g.buffers
                                    .seed_conv_rings_from_device(&dev, &conv_dev_seeds)
                                    .map_err(|e| format!("conv dev seed: {e}"))?;
                            }
                            let conv_seeds = graph_model
                                .eager_conv_seed_rings(sess)
                                .map_err(|e| format!("conv export: {e}"))?;
                            let any_host_conv = conv_seeds.iter().filter(|s| s.is_some()).count();
                            eprintln!("[seed-summary] found {any_host_conv} conv_host_seeds");
                            // WI-2 FIX: only host-seed when there were NO device seeds.
                            // D2D prefill writes conv_state_dev and leaves the host mirror
                            // STALE (zeros); running seed_conv_rings after the device seed
                            // clobbers the good device ring with zeros -> graph conv reads
                            // zeros and diverges from eager at long context.
                            if any_conv == 0 && !conv_seeds.is_empty() {
                                $g.buffers
                                    .seed_conv_rings(&conv_seeds)
                                    .map_err(|e| format!("conv seed: {e}"))?;
                            }
                            let kda_seeds = graph_model
                                .eager_kda_seed_sources(sess)
                                .map_err(|e| format!("kda export: {e}"))?;
                            let any_kda = kda_seeds.iter().filter(|s| s.is_some()).count();
                            eprintln!("[seed-summary] found {any_kda} kda_seeds");
                            if !kda_seeds.is_empty() {
                                $g.buffers
                                    .seed_kda_state_from_eager(&dev, &kda_seeds)
                                    .map_err(|e| format!("kda seed: {e}"))?;
                            }
                            if let Ok(base) = std::env::var("GRIM_LAYERS_DUMP_DIR") {
                                if !base.is_empty() {
                                    let rd = format!("{base}/ref");
                                    let _ = std::fs::create_dir_all(&rd);
                                    unsafe {
                                        if let Some(s0) = conv_dev_seeds.get(0).and_then(|s| s.as_ref()) {
                                            let mut v = vec![0f32; 122880 / 4];
                                            grim_backend_rocm::hipMemcpy(v.as_mut_ptr() as *mut std::ffi::c_void, s0.dev_ring as *const std::ffi::c_void, 122880, grim_backend_rocm::HipMemcpyKind::DeviceToHost);
                                            let _ = std::fs::write(format!("{rd}/ref_sc0.bin"), v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>());
                                        }
                                        if let Some(k0) = kda_seeds.get(0).and_then(|s| s.as_ref()) {
                                            let mut v = vec![0f32; 3145728 / 4];
                                            grim_backend_rocm::hipMemcpy(v.as_mut_ptr() as *mut std::ffi::c_void, k0.kda_state as *const std::ffi::c_void, 3145728, grim_backend_rocm::HipMemcpyKind::DeviceToHost);
                                            let _ = std::fs::write(format!("{rd}/ref_kda0.bin"), v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>());
                                        }
                                        if let Ok(r) = grim_backend_rocm::device::util::as_rocm(&$g.buffers.sc_state[0]) {
                                            if let Ok(b) = r.copy_to_host() { let _ = std::fs::write(format!("{rd}/graph_sc0_postseed.bin"), &b); }
                                        }
                                        if let Some(k0) = $g.buffers.kda[0].as_ref() {
                                            if let Ok(r) = grim_backend_rocm::device::util::as_rocm(&k0.state) {
                                                if let Ok(b) = r.copy_to_host() { let _ = std::fs::write(format!("{rd}/graph_kda0_postseed.bin"), &b); }
                                            }
                                        }
                                    }
                                }
                            }
                            Ok(())
                        })()
                    };
                }
                // who-dat.md P3-11: Warmup before capture to prime JIT compiler,
                // Scythe WI-SB0 calibration, and caching allocator (hipModuleLaunchKernel 901 prevention).
                // Warmups run on UNSEEDED buffers and their state writes are
                // discarded — the seed below re-establishes prompt state
                // afterwards, so warmup side effects (KV appends, conv-ring
                // advances) can't desync graph state from the eager session.
                let wt = std::time::Instant::now();
                let _ = graph_model.forward_capture(&mut g, token_id);
                let w1 = wt.elapsed();
                let wt2 = std::time::Instant::now();
                let _ = graph_model.forward_capture(&mut g, token_id);
                let w2 = wt2.elapsed();
                if std::env::var("GRIM_CAPTURE_TRACE").is_ok() {
                    eprintln!("[capture-trace] warmup1={w1:?} warmup2={w2:?}");
                }
                // Pre-window probe: the arena right after the two warmup walks
                // (which write KV state that the seed is supposed to discard).
                if std::env::var_os("GRIM_M2_ARENA_DUMP").is_some() {
                    if let Ok(dir) = std::env::var("GRIM_M2_LAYER_DUMP") {
                        dump_layer3_kv_arena(&dir, "afterwarm", &g.buffers);
                    }
                }

                if let Err(e) = seed_from_session!(g) {
                    graph_retry.note_fail(step);
                    *graph_fallback_step = Some(step);
                    eprintln!(
                        "[grim] decode-graph: KV seed failed at step {step} ({e}); eager fallback (retry {})",
                        graph_retry.failures()
                    );
                    if any_adopted {
                        if let Some(sess) = session.as_deref_mut() {
                            graph_model.return_adopted_kv_to_session(g, sess, &adopted_mask, &saved_row0);
                        }
                    }
                    return None;
                }
                // Pre-window probe: the arena the first replay starts from,
                // after the seed (compare against "afterwarm" to see what the
                // seed actually restores).
                if std::env::var_os("GRIM_M2_ARENA_DUMP").is_some() {
                    if let Ok(dir) = std::env::var("GRIM_M2_LAYER_DUMP") {
                        dump_layer3_kv_arena(&dir, "postseed", &g.buffers);
                    }
                }

                // First step: capture. Any failure -> abort the open capture
                // (else the stream stays capturing and later copies fail
                // with hipMemcpyDtoH 906), then eager fallback.
                // B3: log on the fallback side only (never inside the capture
                // bracket) so logging itself can't abort a capture.
                if let Err(e) = g.begin_capture() {
                    graph_retry.note_fail(step);
                    *graph_fallback_step = Some(step);
                    eprintln!(
                        "[grim] decode-graph: begin_capture failed at step {step} ({e}); eager fallback (retry {})",
                        graph_retry.failures()
                    );
                    if any_adopted {
                        if let Some(sess) = session.as_deref_mut() {
                            graph_model.return_adopted_kv_to_session(g, sess, &adopted_mask, &saved_row0);
                        }
                    }
                    return None;
                }
                let bt = std::time::Instant::now();
                let cap = graph_model.forward_capture(&mut g, token_id);
                let rt = bt.elapsed();
                let et = std::time::Instant::now();
                let end = g.end_capture();
                let et_d = et.elapsed();
                if std::env::var("GRIM_CAPTURE_TRACE").is_ok() {
                    eprintln!("[capture-trace] begin+record={rt:?} end+instantiate={et_d:?}");
                }
                if cap.is_err() || end.is_err() {
                    let _ = g.abort_capture();
                    graph_retry.note_fail(step);
                    *graph_fallback_step = Some(step);
                    eprintln!(
                        "[grim] decode-graph: capture failed at step {step} (forward: {}, end: {}); eager fallback (retry {})",
                        cap.as_ref()
                            .err()
                            .map(|e| e.to_string())
                            .unwrap_or_else(|| "ok".into()),
                        end.as_ref()
                            .err()
                            .map(|e| e.to_string())
                            .unwrap_or_else(|| "ok".into()),
                        graph_retry.failures()
                    );
                    if any_adopted {
                        if let Some(sess) = session.as_deref_mut() {
                            graph_model.return_adopted_kv_to_session(g, sess, &adopted_mask, &saved_row0);
                        }
                    }
                    return None;
                }
                *graph = Some(g);
                graph_retry.note_success();
                if m1_early_adopt {
                    // The wrapper owns decode from here; it reuses this adopted
                    // graph via graph_m1 (no copy seed). Never replay here.
                    return None;
                }
                if !any_adopted && !graph_model.kv_seeding_is_model_internal() {
                    // The capture bracket only RECORDS — it does not execute — so
                    // the capture-step token never entered graph state. The eager
                    // forward for this step runs in the caller after we return;
                    // `just_captured` makes the FIRST replay re-seed from the
                    // session (which then includes the capture-step token).
                    *just_captured = true;
                    return None; // capture step ran eagerly path this token; replay from next.
                }
                // Zero-copy adopted KV already owns rows 0..valid_rows (eager KV was
                // moved into the graph), so fall straight through to replay step 1
                // immediately without running an eager step or re-seeding.
            }
            Err(e) => {
                if any_adopted {
                    if let Some(sess) = session.as_deref_mut() {
                        graph_model.return_pending_adopted_kv_to_session(sess);
                    }
                }
                graph_retry.note_fail(step);
                *graph_fallback_step = Some(step);
                eprintln!(
                    "[grim] decode-graph: graph allocation failed at step {step} ({e}); eager fallback (retry {})",
                    graph_retry.failures()
                );
                return None;
            }
        }
    }
    let g = graph.as_mut()?;
    // First replay after a fresh capture: the capture step's token went
    // through the eager session (the caller ran it after we returned), but
    // the recorded graph never applied it. Re-seed so graph state matches
    // the session exactly before the first replay appends to it.
    if *just_captured {
        macro_rules! seed_from_session {
            ($g:expr) => {
                (|| -> std::result::Result<(), String> {
                    if graph_model.kv_seeding_is_model_internal() {
                        eprintln!("[seed-summary-postcapture] model manages its own KV state; skipping export (valid_rows={valid_rows})");
                        $g.buffers.current_pos = valid_rows;
                        return Ok(());
                    }
                    let sess = session.as_deref_mut().ok_or_else(|| "no session".to_string())?;
                    let srcs = graph_model
                        .eager_kv_seed_sources(sess, valid_rows)
                        .map_err(|e| format!("export: {e}"))?;
                    let kv_seeded = srcs.iter().filter(|s| s.is_some()).count();
                    eprintln!("[seed-summary-postcapture] found {kv_seeded} kv_seeds, valid_rows={valid_rows}");
                    if valid_rows > 0 && kv_seeded == 0 {
                        return Err(format!("expected attention KV seed sources for valid_rows={valid_rows}, found 0"));
                    }
                    let Device::Rocm(ordinal) = *device else {
                        return Err("non-ROCm device".to_string());
                    };
                    let dev = grim_backend_rocm::RocmDevice::shared(ordinal);
                    $g.buffers
                        .seed_kv_arena_from_eager(&dev, &srcs)
                        .map_err(|e| format!("seed: {e}"))?;
                    if valid_rows > 0 && $g.buffers.current_pos != valid_rows {
                        return Err(format!(
                            "seed_kv_arena_from_eager left current_pos={} != valid_rows={valid_rows}",
                            $g.buffers.current_pos
                        ));
                    }
                    $g.buffers
                        .seed_gdl_state_from_eager(&dev, &srcs)
                        .map_err(|e| format!("gdl seed: {e}"))?;
                    // Device-first conv seeding (see the capture-site macro):
                    // D2D prefill leaves the live ring in conv_state_dev.
                    let conv_dev_seeds = graph_model
                        .eager_conv_device_seed_sources(sess)
                        .map_err(|e| format!("conv dev export: {e}"))?;
                    let any_conv = conv_dev_seeds.iter().filter(|s| s.is_some()).count();
                    eprintln!("[seed-summary-postcapture] found {any_conv} conv_dev_seeds");
                    if conv_dev_seeds.iter().any(|s| s.is_some()) {
                        $g.buffers
                            .seed_conv_rings_from_device(&dev, &conv_dev_seeds)
                            .map_err(|e| format!("conv dev seed: {e}"))?;
                    }
                    let conv_seeds = graph_model
                        .eager_conv_seed_rings(sess)
                        .map_err(|e| format!("conv export: {e}"))?;
                    let any_host_conv = conv_seeds.iter().filter(|s| s.is_some()).count();
                    eprintln!("[seed-summary-postcapture] found {any_host_conv} conv_host_seeds");
                    // WI-2 FIX: only host-seed when there were NO device seeds (stale mirror).
                    if any_conv == 0 && !conv_seeds.is_empty() {
                        $g.buffers
                            .seed_conv_rings(&conv_seeds)
                            .map_err(|e| format!("conv seed: {e}"))?;
                    }
                    let kda_seeds = graph_model
                        .eager_kda_seed_sources(sess)
                        .map_err(|e| format!("kda export: {e}"))?;
                    let any_kda = kda_seeds.iter().filter(|s| s.is_some()).count();
                    eprintln!("[seed-summary-postcapture] found {any_kda} kda_seeds");
                    if !kda_seeds.is_empty() {
                        $g.buffers
                            .seed_kda_state_from_eager(&dev, &kda_seeds)
                            .map_err(|e| format!("kda seed: {e}"))?;
                    }
                    Ok(())
                })()
            };
        }
        if let Err(e) = seed_from_session!(g) {
            graph_retry.note_fail(step);
            *graph_fallback_step = Some(step);
            *graph = None;
            *just_captured = false;
            eprintln!(
                "[grim] decode-graph: post-capture re-seed failed at step {step} ({e}); eager fallback (retry {})",
                graph_retry.failures()
            );
            return None;
        }
        *just_captured = false;


    }
    // Opt-in only: fused head+argmax requires the captured lm_head kernel to
    // write [u32 tok_id, f32 max_val] into logits[0..8]; Q6_K/standard heads
    // write raw f32 logits, which would otherwise be misread as u32 token IDs.
    let fused_head_argmax = allow_gpu_sample
        && sampling_params.temperature <= 0.0
        && sampling_params.repeat_penalty <= 1.0
        && matches!(
            std::env::var("GRIM_FUSED_HEAD_ARGMAX").as_deref(),
            Ok("1" | "true" | "on")
        );
    if fused_head_argmax {
        if let Some(ptr) = g.logits_device_storage().device_ptr_u64() {
            let stream = if !g.stream.is_null() {
                g.stream
            } else {
                grim_backend_rocm::RocmDevice::shared(g.logits_device_storage().device_ordinal())
                    .active_stream()
            };
            unsafe {
                let _ = grim_backend_rocm::hipMemsetAsync(ptr as *mut std::ffi::c_void, 0, 8, stream);
            }
        }
    }
    // Optional per-application replay debug bank clear (requires both env vars).
    if std::env::var_os("GRIM_INKLING2_GRAPH_DBG_DIR").is_some()
        && std::env::var_os("GRIM_INKLING2_GRAPH_DBG").is_some()
    {
        let _ = graph_model.dbg_clear_graph_bank(0);
        let _ = graph_model.dbg_clear_graph_bank(1);
    }
    if let Err(e) = graph_model.forward_replay(g, token_id) {
        // Replay failure drops the stale graph so the next attempt (after
        // the retry interval) re-seeds + re-captures from the eager caches.
        graph_retry.note_fail(step);
        *graph_fallback_step = Some(step);
        *graph = None;
        eprintln!(
            "[grim] decode-graph: replay failed at step {step} ({e}); eager fallback (retry {})",
            graph_retry.failures()
        );
        return None;
    }
    g.buffers.current_pos = g.buffers.current_pos.wrapping_add(1);
    if std::env::var_os("GRIM_INKLING2_GRAPH_DBG_DIR").is_some() {
        eprintln!("[g1-tok] pos={} token_id={token_id}", g.buffers.current_pos.saturating_sub(1));
    }
    if std::env::var_os("GRIM_M1_STATE").is_some() {
        use grim_tensor::BackendStorage as _;
        let mut sc4 = [0f32; 4];
        if let Some(p) = g.buffers.sc_state[0].device_ptr() {
            unsafe {
                grim_backend_rocm::hipMemcpy(
                    sc4.as_mut_ptr() as *mut std::ffi::c_void,
                    p as *const std::ffi::c_void,
                    16,
                    grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                );
            }
        }
        // kd4 mirrors the [m2state] probe so the reference arm is comparable
        // field-for-field (position, base token id, sc4, kda head).
        let mut kd4 = [0f32; 4];
        if let Some(k0) = g.buffers.kda[0].as_ref() {
            if let Some(p) = k0.state.device_ptr() {
                unsafe {
                    grim_backend_rocm::hipMemcpy(
                        kd4.as_mut_ptr() as *mut std::ffi::c_void,
                        p as *const std::ffi::c_void,
                        16,
                        grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                    );
                }
            }
        }
        eprintln!(
            "[offstate] cursor={} token={} sc4={:?} kd4={:?}",
            g.buffers.current_pos, token_id, sc4, kd4
        );
    }
    // Reference-arm logits dump, keyed by the position just processed, so the
    // MTP-off rows can be compared in floats against the M=2 verify rows
    // (GRIM_MTP_LOGITS_PREFIX on the speculative path: p{pos}.r0 = row after
    // the token at pos, p{pos}.r1 = row after the draft at pos+1).
    if let Ok(prefix) = std::env::var("GRIM_MTP_LOGITS_PREFIX") {
        if let Ok(flat) = g.read_logits_f32() {
            if flat.len() >= vocab {
                let pos = g.buffers.current_pos.saturating_sub(1);
                let path = format!("{prefix}.p{pos:06}.r0.bin");
                if let Ok(mut f) = std::fs::File::create(&path) {
                    use std::io::Write as _;
                    for x in &flat[flat.len() - vocab..] {
                        let _ = f.write_all(&x.to_le_bytes());
                    }
                }
            }
        }
    }
    // Optional per-application replay debug bank dump at pos=48 (control) and pos=49.
    if let (Ok(dir), Some(_)) = (
        std::env::var("GRIM_INKLING2_GRAPH_DBG_DIR"),
        std::env::var_os("GRIM_INKLING2_GRAPH_DBG"),
    ) {
        let pos = g.buffers.current_pos.saturating_sub(1);
        if pos == 48 || pos == 49 {
            let _ = std::fs::create_dir_all(&dir);
            for ord in 0..2 {
                if let Some(vals) = graph_model.dbg_read_graph_bank(ord) {
                    eprintln!("[graph-dbg-dump] pos={pos} ord={ord} elems={}", vals.len());
                    let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
                    let _ = std::fs::write(format!("{dir}/dbg_pos{pos}_ord{ord}.f32"), bytes);
                }
            }
        }
    }
    // Reference-arm per-layer input dump (batch-1 decode), keyed by position:
    // p{pos}_layer{l}.bin holds [1, hidden]; the M=2 dump holds [2, hidden] at
    // the same key, so row r is the r-th hidden slice.
    if let Ok(dir) = std::env::var("GRIM_M2_LAYER_DUMP") {
        use grim_tensor::BackendStorage as _;
        let _ = std::fs::create_dir_all(&dir);
        let pos = g.buffers.current_pos.saturating_sub(1);
        let dump = |name: &str, buf: &grim_backend_rocm::RocmStorage| {
            let n: usize = buf.shape().elem_count();
            if n == 0 {
                return;
            }
            if let Some(p) = buf.device_ptr() {
                let mut host = vec![0f32; n];
                unsafe {
                    let _ = grim_backend_rocm::hipMemcpy(
                        host.as_mut_ptr() as *mut std::ffi::c_void,
                        p as *const std::ffi::c_void,
                        n * 4,
                        grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                    );
                }
                let path = format!("{dir}/p{pos:06}_{name}.bin");
                if let Ok(mut f) = std::fs::File::create(&path) {
                    use std::io::Write as _;
                    for x in &host {
                        let _ = f.write_all(&x.to_le_bytes());
                    }
                }
            }
        };
        for (l, buf) in g.buffers.layer_input.iter().enumerate() {
            dump(&format!("layer{l:03}"), buf);
            if let Some(nb) = g.buffers.norm_buf.get(l) {
                dump(&format!("normall{l:03}"), nb);
            }
            if let Some(a) = g.buffers.attn_out_buf.get(l) {
                dump(&format!("attn_out{l:03}"), a);
            }
        }
        // Per-op layer-3 snapshots (same slot order as M2_DUMP_SLOTS) so the
        // M=1 reference can be diffed op-by-op against the M=2 verify window.
        {
            let stride = grim_backend_rocm::decode_graph_buffers::M2_DUMP_SLOTS;
            for slot in 0..stride {
                if let Some(buf) = g.buffers.m2_dump.get(3 * stride + slot) {
                    dump(&format!("m2slot{slot:02}"), buf);
                }
            }
        }
        // Layer-3 KV arena raw bytes, matching the M=2 arm's dump.
        if std::env::var_os("GRIM_M2_ARENA_DUMP").is_some() {
            for (tag, arena) in [("k", &g.buffers.k_arena[3]), ("v", &g.buffers.v_arena[3])] {
                let _gd =
                    grim_backend_rocm::device::util::DeviceGuard::set(arena.device_ordinal() as i32);
                if let Some(p) = arena.device_ptr() {
                    let n = 64 * 1024;
                    let mut host = vec![0u8; n];
                    unsafe {
                        let _ = grim_backend_rocm::hipMemcpy(
                            host.as_mut_ptr() as *mut std::ffi::c_void,
                            p as *const std::ffi::c_void,
                            n,
                            grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                        );
                    }
                    let _ = std::fs::write(format!("{dir}/p{pos:06}_arena_{tag}3.bin"), &host);
                }
            }
        }
        if std::env::var_os("GRIM_M2_KVLEN").is_some() {
            let read = |name: &str, b: &grim_backend_rocm::RocmStorage| {
                let mut v = 0u32;
                if let Some(p) = b.device_ptr() {
                    unsafe {
                        let _ = grim_backend_rocm::hipMemcpy(
                            &mut v as *mut u32 as *mut std::ffi::c_void,
                            p as *const std::ffi::c_void,
                            4,
                            grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                        );
                    }
                }
                eprintln!("[kvlen-ref] pos={pos} {name}={v}");
            };
            if let Some(t) = g.buffers.layer_totals.get(3) {
                read("layer_totals[3]", t);
            }
            if let Some(t) = g.buffers.attn_kvlen_step0.get(3) {
                read("attn_kvlen_step0[3]", t);
            }
        }
        dump("head_input", &g.buffers.head_input);
        if let Some(q) = g.buffers.q_head_buf.get(3) {
            dump("q_head003", q);
        }
        if let Some(k) = g.buffers.k_buf.get(3) {
            dump("k_buf003", k);
        }
        if let Some(v) = g.buffers.v_buf.get(3) {
            dump("v_buf003", v);
        }
        if let Some(nb) = g.buffers.norm_buf.get(3) {
            dump("norm003", nb);
        }
    }
    if m1_early_adopt {
        // WI-2 verify-in-CLI: greedy MTP verify on the adopted M=1 graph.
        let sampler = sampling_params.into_sampler(seed);
        let sample_row = |logits: &[f32]| -> Result<u32> {
            let sh = grim_tensor::Shape::new(vec![vocab]);
            let t = grim_tensor::Tensor::new(
                std::sync::Arc::from(grim_backend_cpu::CpuDevice::new().from_cpu(
                    &logits[logits.len().saturating_sub(vocab)..],
                    &sh,
                    grim_tensor::dtype::DType::F32,
                )?),
                sh,
                grim_tensor::dtype::DType::F32,
                grim_tensor::dtype::QuantProvenance::default(),
                grim_tensor::Device::Cpu,
            );
            sampler.sample(&t, history).map_err(|e| grim_core::error::Error::Backend(format!("sample: {e}")))
        };
        let flat = match g.read_logits_f32() { Ok(v) => v, Err(_) => return None };
        let first = match sample_row(&flat) { Ok(t) => t, Err(_) => return None };
        // Publish the adopted graph's hidden row so nextn drafts from the
        // CURRENT state (the CLI replay does not set session.last_hidden_state).
        if let (Some(w), Some(sess)) = (
            model.as_any().downcast_ref::<grim_speculative::SpeculativeCausalLm>(),
            session.as_deref_mut(),
        ) {
            w.m1_publish_hidden(g, sess, 0);
        }
        let draft = {
            let wrapper = model
                .as_any()
                .downcast_ref::<grim_speculative::SpeculativeCausalLm>();
            let pending = wrapper.map(|w| w.m1_take_draft()).unwrap_or_default();
            if pending.is_empty() {
                if let (Some(w), Some(sess)) = (wrapper, (&mut session).as_deref_mut()) {
                    let ish = grim_tensor::Shape::new(vec![1]);
                    let it = match build_tensor(&[token_id as f32], &ish, &device) { Ok(t) => t, Err(_) => return None };
                    let pt = match build_tensor(&[(g.buffers.current_pos - 1) as f32], &ish, &device) { Ok(t) => t, Err(_) => return None };
                    let sh = grim_tensor::Shape::new(vec![vocab]);
                    let st = match grim_backend_cpu::CpuDevice::new().from_cpu(
                        &flat[flat.len().saturating_sub(vocab)..], &sh, grim_tensor::dtype::DType::F32) {
                        Ok(s) => s, Err(_) => return None };
                    let lt = grim_tensor::Tensor::new(
                        std::sync::Arc::from(st), sh, grim_tensor::dtype::DType::F32,
                        grim_tensor::dtype::QuantProvenance::default(), grim_tensor::Device::Cpu);
                    w.m1_draft(sess, &it, &pt, &lt)
                } else { Vec::new() }
            } else { pending }
        };
        // MTP verify: nextn's draft predicts tok_{t+2}; compare it to row1's
        // argmax (after replaying `first` = tok_{t+1}), not row0's.
        if g.buffers.recurrent_ckpt.is_none() {
            match g.buffers.alloc_recurrent_checkpoint() { Ok(c) => g.buffers.recurrent_ckpt = Some(c), Err(_) => return None }
        }
        if let Some(ckpt) = g.buffers.recurrent_ckpt.as_ref() {
            let _ = g.buffers.snapshot_recurrent_state(ckpt, std::ptr::null_mut());
        }
        if graph_model.forward_replay(g, first).is_err() { return None; }
        g.buffers.current_pos = g.buffers.current_pos.wrapping_add(1);
        let second = match g.read_logits_f32() { Ok(f2) => match sample_row(&f2) { Ok(t) => t, Err(_) => return None }, Err(_) => return None };
        let mut emitted = vec![first];
        if draft.first().copied() == Some(second) {
            // Accepted: graph already advanced through `first`; emit both.
            emitted.push(second);
        } else {
            // Rejected: rewind the graph to its post-base state.
            if let Some(ckpt) = g.buffers.recurrent_ckpt.as_ref() {
                let _ = g.buffers.restore_recurrent_state(ckpt, std::ptr::null_mut());
            }
            g.buffers.current_pos = g.buffers.current_pos.wrapping_sub(1);
        }
        if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
            eprintln!("[m1-cli] draft={:?} emitted={:?}", draft, emitted);
        }
        return Some(GraphDecodeResult::Emitted(emitted));
    }
    if fused_head_argmax {
        if let Some(ptr) = g.logits_device_storage().device_ptr_u64() {
            let stream = if !g.stream.is_null() {
                g.stream
            } else {
                grim_backend_rocm::RocmDevice::shared(g.logits_device_storage().device_ordinal())
                    .active_stream()
            };
            let mut res_u64: u64 = 0;
            unsafe {
                let _ = grim_backend_rocm::hipMemcpyAsync(
                    &mut res_u64 as *mut u64 as *mut std::ffi::c_void,
                    ptr as *mut std::ffi::c_void,
                    8,
                    grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                    stream,
                );
                let _ = grim_backend_rocm::hip_stream_synchronize(stream);
            }
            return Some(GraphDecodeResult::Sampled((res_u64 & 0xFFFF_FFFF) as u32));
        }
    }

    // Diagnostic: dump the replayed graph's own logits — the Sampled path
    // below never materializes them, so a diverging replay is invisible
    // (steps 2+ print no logprobs). GRIM_DEBUG_TOPLOGITS=1 enables.
    if std::env::var_os("GRIM_DEBUG_TOPLOGITS").is_some() {
        unsafe {
            let _ = grim_backend_rocm::hipDeviceSynchronize();
        }
        let _guard = grim_backend_rocm::device::util::DeviceGuard::set(0);
        // Localize the first NaN: scan each layer's graph-owned input buffer
        // (post-replay, stream synced by read paths below... sync first).
        unsafe {
            let _ = grim_backend_rocm::hipDeviceSynchronize();
        }
        use grim_tensor::BackendStorage as _BS;
        let classify = |buf: &dyn grim_tensor::BackendStorage| -> &'static str {
            let mut v = [0f32; 4];
            let p = match _BS::device_ptr(buf) {
                Some(q) => q as *mut std::ffi::c_void,
                None => return "no-ptr",
            };
            let _ = unsafe {
                grim_backend_rocm::hipMemcpy(
                    v.as_mut_ptr() as *mut std::ffi::c_void,
                    p,
                    16,
                    grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                )
            };
            if v.iter().any(|x| x.is_nan()) {
                "NaN"
            } else if v.iter().any(|x| x.is_infinite()) {
                "Inf"
            } else {
                "ok"
            }
        };
        let first_nan_in = (0..g.buffers.layer_input.len())
            .find(|&i| classify(&g.buffers.layer_input[i]) == "NaN");
        let first_bad_out = (0..g.buffers.layer_output.len())
            .find(|&i| classify(&g.buffers.layer_output[i]) != "ok");
        // Optional raw peek (GRIM_PEEK_ADDR=0x...): read 4 f32 from any
        // device address after the replay sync — localizes which baked
        // graph pointer actually goes stale.
        let mut addrs: Vec<(String, usize)> = std::env::var("GRIM_PEEK_ADDR")
            .ok()
            .and_then(|a| usize::from_str_radix(a.trim_start_matches("0x"), 16).ok())
            .map(|q| vec![("GRIM_PEEK_ADDR".to_string(), q)])
            .unwrap_or_default();
        if let Some(a) =
            grim_backend_rocm::device::compute::gemm_launchers::last_captured_head_gemv_a()
        {
            addrs.push(("head_gemv_A".to_string(), a));
        }
        for (tag, q) in addrs {
            {
                let mut v = [0f32; 4];
                let _ = unsafe {
                    grim_backend_rocm::hipMemcpy(
                        v.as_mut_ptr() as *mut std::ffi::c_void,
                        q as *mut std::ffi::c_void,
                        16,
                        grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                    )
                };
                eprintln!("[graph-peek] {tag} {q:#x} head={v:?}");
            }
        }
        if let Ok(addr) = std::env::var("GRIM_PEEK_ADDR") {
            let hex = addr.trim_start_matches("0x");
            if let Ok(q) = usize::from_str_radix(hex, 16) {
                let mut v = [0f32; 4];
                let _ = unsafe {
                    grim_backend_rocm::hipMemcpy(
                        v.as_mut_ptr() as *mut std::ffi::c_void,
                        q as *mut std::ffi::c_void,
                        16,
                        grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                    )
                };
                eprintln!("[graph-peek] {addr} head={v:?}");
            }
        }
        let hiptr = _BS::device_ptr(&g.buffers.head_input)
            .map(|q| q as *mut std::ffi::c_void)
            .unwrap_or(std::ptr::null_mut());
        eprintln!("[graph-nanscan] head_input ptr={hiptr:p}");
        let head_in = classify(&g.buffers.head_input);
        let head_out = classify(&*g.buffers.head_output);
        eprintln!(
            "[graph-nanscan] first NaN layer_input={first_nan_in:?}; first non-ok layer_output={first_bad_out:?} of {} layers; head_input={head_in} head_output={head_out}",
            g.buffers.layer_output.len()
        );
        if let Ok(flat) = g.read_logits_f32() {
            if flat.len() == vocab {
                let mut idx: Vec<u32> = (0..vocab as u32).collect();
                idx.sort_by(|&a, &b| flat[b as usize].total_cmp(&flat[a as usize]));
                let top: Vec<String> = idx[..5]
                    .iter()
                    .map(|&i| format!("{i}:{:.4}", flat[i as usize]))
                    .collect();
                eprintln!(
                    "[graph-toplogits] step={step} top5=[{}] argmax={}",
                    top.join(", "),
                    idx[0]
                );
            } else {
                eprintln!(
                    "[graph-toplogits] step={step} logits len {} != vocab {vocab}",
                    flat.len()
                );
            }
        } else {
            eprintln!("[graph-toplogits] step={step} read_logits_f32 failed");
        }
        // Dump the first 4 floats of layer_input and layer_output for each layer
        for l in 0..g.buffers.layer_input.len() {
            let mut vin = [0f32; 4];
            let mut vout = [0f32; 4];
            let pin = _BS::device_ptr(&g.buffers.layer_input[l]).map(|q| q as *mut std::ffi::c_void);
            let pout = _BS::device_ptr(&g.buffers.layer_output[l]).map(|q| q as *mut std::ffi::c_void);
            if let Some(p) = pin {
                let _ = unsafe {
                    grim_backend_rocm::hipMemcpy(
                        vin.as_mut_ptr() as *mut std::ffi::c_void,
                        p,
                        16,
                        grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                    )
                };
            }
            if let Some(p) = pout {
                let _ = unsafe {
                    grim_backend_rocm::hipMemcpy(
                        vout.as_mut_ptr() as *mut std::ffi::c_void,
                        p,
                        16,
                        grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                    )
                };
            }
            eprintln!("[layer-probe] l={l} in={:?} out={:?}", vin, vout);
        }
        // EAGER-PROBE counterpart: persist the replayed graph's per-layer
        // residual rows so they can be diffed against the eager session's
        // `grim_lres_dec_<l>.bin` dumps (same GRIM_LAYERS_DUMP_DIR).
        if let Ok(base) = std::env::var("GRIM_LAYERS_DUMP_DIR") {
            if !base.is_empty() {
                // Per-step subdir: the eager probe runs on EVERY replay, so
                // same-step pairs (g<step> vs e<step>) can be diffed.
                let dir = format!("{base}/g{step}");
                let _ = std::fs::create_dir_all(&dir);
                for l in 0..g.buffers.layer_output.len() {
                    for (tag, buf) in [("graph_lin", &g.buffers.layer_input[l]), ("graph_lres", &g.buffers.layer_output[l])] {
                        if let Ok(r) = grim_backend_rocm::device::util::as_rocm(buf) {
                            if let Ok(b) = r.copy_to_host() {
                                let _ = std::fs::write(format!("{dir}/{tag}_{l:02}.bin"), &b);
                            }
                        }
                    }
                }
                if let Some(k0) = g.buffers.kda[0].as_ref() {
                    for (tag, buf) in [("graph_sc0", &g.buffers.sc_state[0]), ("graph_kda0", &k0.state)] {
                        if let Ok(r) = grim_backend_rocm::device::util::as_rocm(buf) {
                            if let Ok(b) = r.copy_to_host() {
                                let _ = std::fs::write(format!("{dir}/{tag}.bin"), &b);
                            }
                        }
                    }
                }
                if let Ok(r) = grim_backend_rocm::device::util::as_rocm(&g.buffers.head_input) {
                    if let Ok(b) = r.copy_to_host() {
                        let _ = std::fs::write(format!("{dir}/graph_emb.bin"), &b);
                    }
                }
                // Position actually used by the replay + layer-0 attention
                // intermediates. If pos_dev != current_pos-1 the RoPE position
                // is stale; if k_arena rows differ from the eager cache the
                // seed is bad.
                {
                    let mut pv = [0f32; 4];
                    if let Ok(r) = grim_backend_rocm::device::util::as_rocm(&g.buffers.pos_dev) {
                        if let Ok(b) = r.copy_to_host() {
                            for (i, slot) in pv.iter_mut().enumerate().take(4) {
                                if i * 4 + 4 <= b.len() {
                                    *slot = f32::from_le_bytes([
                                        b[i * 4],
                                        b[i * 4 + 1],
                                        b[i * 4 + 2],
                                        b[i * 4 + 3],
                                    ]);
                                }
                            }
                        }
                    }
                    eprintln!(
                        "[pos-probe] current_pos={} pos_dev={:?} replicas={:?}",
                        g.buffers.current_pos, pv, g.buffers.pos_replica_ords
                    );
                    for (tag, buf) in [
                        ("graph_q0", &g.buffers.q_buf[0]),
                        ("graph_k0", &g.buffers.k_buf[0]),
                        ("graph_v0", &g.buffers.v_buf[0]),
                    ] {
                        if let Ok(r) = grim_backend_rocm::device::util::as_rocm(buf) {
                            if let Ok(b) = r.copy_to_host() {
                                let _ = std::fs::write(format!("{dir}/{tag}.bin"), &b);
                            }
                        }
                    }
                    // K arena layer 0: dump rows [0, current_pos] (post-replay
                    // append includes the current token's row).
                    if !g.buffers.k_arena.is_empty() {
                        if let Ok(r) =
                            grim_backend_rocm::device::util::as_rocm(&g.buffers.k_arena[0])
                        {
                            if let Ok(b) = r.copy_to_host() {
                                let _ = std::fs::write(format!("{dir}/graph_karena_l0.bin"), &b);
                                eprintln!(
                                    "[pos-probe] k_arena l0 bytes={} current_pos={}",
                                    b.len(),
                                    g.buffers.current_pos
                                );
                            }
                        }
                    }
                    // Recurrent state actually seeded into the graph's KDA
                    // buffers — diff against the eager side's
                    // eager_conv_dev_l*.bin / eager_kda_dev_l*.bin. Layer
                    // chosen by GRIM_PROBE_LAYER (default 0).
                    let pl: usize = std::env::var("GRIM_PROBE_LAYER")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                    if pl < g.buffers.sc_state.len() {
                        if let Ok(r) =
                            grim_backend_rocm::device::util::as_rocm(&g.buffers.sc_state[pl])
                        {
                            if let Ok(b) = r.copy_to_host() {
                                let _ = std::fs::write(
                                    format!("{dir}/graph_sc_state_l{pl}.bin"),
                                    &b,
                                );
                                eprintln!("[pos-probe] sc_state l{pl} bytes={}", b.len());
                            }
                        }
                    }
                    if let Some(kda) = g.buffers.kda.get(pl).and_then(|o| o.as_ref()) {
                        if let Ok(r) = grim_backend_rocm::device::util::as_rocm(&kda.state) {
                            if let Ok(b) = r.copy_to_host() {
                                let _ = std::fs::write(
                                    format!("{dir}/graph_kda_state_l{pl}.bin"),
                                    &b,
                                );
                                eprintln!("[pos-probe] kda state l{pl} bytes={}", b.len());
                            }
                        }
                    }
                    // KV arena for the probe layer (attention layers): the
                    // seeded rows [0, current_pos] the replay attends over.
                    if let Some(ka) = g.buffers.k_arena.get(pl) {
                        if let Ok(r) = grim_backend_rocm::device::util::as_rocm(ka) {
                            if let Ok(b) = r.copy_to_host() {
                                let _ = std::fs::write(
                                    format!("{dir}/graph_karena_l{pl}.bin"),
                                    &b,
                                );
                                eprintln!("[pos-probe] k_arena l{pl} bytes={}", b.len());
                            }
                        }
                    }
                    if let Some(va) = g.buffers.v_arena.get(pl) {
                        if let Ok(r) = grim_backend_rocm::device::util::as_rocm(va) {
                            if let Ok(b) = r.copy_to_host() {
                                let _ = std::fs::write(
                                    format!("{dir}/graph_varena_l{pl}.bin"),
                                    &b,
                                );
                                eprintln!("[pos-probe] v_arena l{pl} bytes={}", b.len());
                            }
                        }
                    }
                    // Pre-append K/V for the probe layer (post-RoPE, pre-quant)
                    // and the attention output — to split "projection/RoPE
                    // differs" from "append kernel differs".
                    for (tag, buf) in [
                        ("graph_kbuf", &g.buffers.k_buf[pl]),
                        ("graph_vbuf", &g.buffers.v_buf[pl]),
                        ("graph_qbuf", &g.buffers.q_buf[pl]),
                    ] {
                        if let Ok(r) = grim_backend_rocm::device::util::as_rocm(buf) {
                            if let Ok(b) = r.copy_to_host() {
                                let _ = std::fs::write(format!("{dir}/{tag}_l{pl}.bin"), &b);
                            }
                        }
                    }
                    // KDA layer intermediates: normed input, qkv, alpha, beta,
                    // gate — diff against the eager dumps of the same names.
                    if let Ok(r) = grim_backend_rocm::device::util::as_rocm(&g.buffers.norm_buf[pl]) {
                        if let Ok(b) = r.copy_to_host() {
                            let _ = std::fs::write(format!("{dir}/graph_xnormed_l{pl}.bin"), &b);
                        }
                    }
                    // The q8_1-quantized activation the graph's GEMVs consume.
                    if let Some(aq) = g.buffers.act_q81_buf.get(pl) {
                        if let Ok(r) = grim_backend_rocm::device::util::as_rocm(aq) {
                            if let Ok(b) = r.copy_to_host() {
                                let _ =
                                    std::fs::write(format!("{dir}/graph_actq81_l{pl}.bin"), &b);
                                eprintln!("[pos-probe] act_q81 l{pl} bytes={}", b.len());
                            }
                        }
                    }
                    if let Some(kda) = g.buffers.kda.get(pl).and_then(|o| o.as_ref()) {
                        for (tag, buf) in [
                            ("graph_alpha", &kda.alpha),
                            ("graph_beta", &kda.beta),
                            ("graph_z", &kda.gate),
                        ] {
                            if let Ok(r) = grim_backend_rocm::device::util::as_rocm(buf) {
                                if let Ok(b) = r.copy_to_host() {
                                    let _ =
                                        std::fs::write(format!("{dir}/{tag}_l{pl}.bin"), &b);
                                }
                            }
                        }
                    }
                    if let Some(fq) = g.buffers.fused_qkv_out.get(pl) {
                        if let Ok(r) = grim_backend_rocm::device::util::as_rocm(fq) {
                            if let Ok(b) = r.copy_to_host() {
                                let _ =
                                    std::fs::write(format!("{dir}/graph_fqkv_l{pl}.bin"), &b);
                                eprintln!("[pos-probe] fused_qkv l{pl} bytes={}", b.len());
                            }
                        }
                    }
                }
            }
        }
    }

    if allow_gpu_sample {
        // G1: launch the sampler on `g.stream` (the replay stream) so it is
        // stream-ordered AFTER `hipGraphLaunch`. Ambient `active_stream()`
        // would order only by today's implicit pool-0 == default_stream
        // coincidence — a future split of graph/sampler streams would
        // silently race. On miss (kernel not yet pre-resolved), sync the
        // graph stream once and take the ambient path (one-time cost).
        if let Device::Rocm(_) = device {
            let logits_ord = g.logits_device_storage().device_ordinal();
            let dev = grim_backend_rocm::RocmDevice::shared(logits_ord);
            let stream = if !g.stream.is_null() {
                g.stream
            } else {
                dev.active_stream()
            };
            let gate = sampling_params;
            match grim_backend_rocm::sample_logits_on_device_with_penalty_at_stream(
                &dev,
                g.logits_device_storage(),
                vocab,
                gate.temperature,
                gate.top_k as i32,
                gate.top_p,
                (seed & 0xffff_ffff) | ((step as u64) << 32),
                step as u32,
                gate.repeat_penalty,
                history,
                stream,
            ) {
                Ok(Some(tok)) => return Some(GraphDecodeResult::Sampled(tok)),
                // Miss or error: anything launched after this point (ambient
                // sampler, fallback D2H) must be ordered after the replayed
                // graph — one blocking sync, then fall through.
                Ok(None) | Err(_) => {
                    // `stream` belongs to the replayed graph's device, so pin
                    // that ordinal before syncing it, and go through the
                    // sanctioned wrapper rather than the raw FFI symbol.
                    let _guard =
                        grim_backend_rocm::device::util::DeviceGuard::set(dev.ordinal() as i32);
                    let _ = grim_backend_rocm::hip_stream_synchronize(stream);
                }
            }
        }
        let logits_device = Device::Rocm(g.logits_device_storage().device_ordinal());
        if let Ok(tok) = sample_storage_on_rocm(
            &logits_device,
            g.logits_device_storage(),
            sampling_params,
            seed,
            step,
            history,
        ) {
            return Some(GraphDecodeResult::Sampled(tok));
        }
    }

    // who-dat P1-4: this full-vocab D2H is reached ONLY when the user forces
    // the CPU sampler (GRIM_CPU_SAMPLER) — the GPU sampler above already
    // applies repeat penalty on-device, so penalty-active steps never D2H.
    // Ordering: `to_cpu_vec_f32` copies via blocking `hipMemcpy`, which is
    // ordered after the replayed graph on every stream.
    let flat = g.read_logits_f32().ok()?;
    if flat.len() != vocab {
        return None;
    }
    let shape = grim_tensor::Shape::new(vec![1, vocab]);
    let tensor = build_tensor(&flat, &shape, device).ok()?;
    Some(GraphDecodeResult::Logits(Box::new(tensor)))
}

/// Resolve the GPU ordinal for this TP rank's process.
/// Only returns `Some` when multi-process TP is active (`GRIM_TP_SIZE > 1`).
fn tp_ordinal(devices: &[grim_backend_rocm::RocmDevice]) -> Option<usize> {
    let world_size = std::env::var("GRIM_TP_SIZE")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&w| w > 1)?;
    let rank = std::env::var("GRIM_TP_RANK")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    if rank >= world_size {
        return None;
    }
    // GRIM_GPUS may specify ordinals per rank; fall back to rank-as-ordinal.
    let gpus: Vec<usize> = std::env::var("GRIM_GPUS")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|t| t.trim().parse::<usize>().ok())
                .collect()
        })
        .unwrap_or_default();
    let my_ordinal = gpus.get(rank).copied().unwrap_or(rank);
    // Verify the ordinal is visible among the probed devices.
    devices
        .iter()
        .any(|d| d.ordinal() == my_ordinal)
        .then_some(my_ordinal)
}

/// Auto-detect best available device. Probed once, reused by interactive REPL.
fn probe_device() -> Result<(Device, String)> {
    // `GRIM_BACKEND` is canonical (set by the install script); `GRIM_FORCE_DEVICE`
    // is accepted as a legacy alias for backward compatibility.
    let requested = std::env::var("GRIM_BACKEND").or_else(|_| std::env::var("GRIM_FORCE_DEVICE"));
    probe_device_with(requested.ok().as_deref())
}

/// Hard error for an explicitly requested backend that is unavailable in
/// this build or on this host (WS-E1: no silent CPU fallback).
fn backend_unavailable(name: &str, why: &str) -> grim_core::error::Error {
    grim_core::error::Error::Config(format!(
        "backend '{name}' requested via GRIM_BACKEND but unavailable ({why}). \
         Rebuild with --features {name} or unset GRIM_BACKEND for auto-detection."
    ))
}

/// Vulkan probe behind feature `vulkan` (Phase 7 item 1): single call site
/// for explicit selection and auto-detection. `None` when no device is
/// present.
#[cfg(feature = "vulkan")]
fn probe_vulkan() -> Option<(Device, String)> {
    match grim_backend_vulkan::VulkanDevice::probe() {
        Ok(devices) if !devices.is_empty() => Some((Device::Vulkan, "vulkan".into())),
        _ => None,
    }
}

/// Feature `vulkan` off (default): no Vulkan device can ever be present.
#[cfg(not(feature = "vulkan"))]
fn probe_vulkan() -> Option<(Device, String)> {
    None
}

/// Resolve the device for an explicit selection string (`"rocm"`, `"cuda:1"`, `"auto"`, ...); `None` means auto-detect.
/// Split from [`probe_device`] so the unavailable-backend error path is unit-testable without mutating the process environment.
pub(crate) fn probe_device_with(requested: Option<&str>) -> Result<(Device, String)> {
    if let Some(s) = requested
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty() && s != "auto")
    {
        let prefix = s.split(':').next().unwrap_or("").trim();
        return match prefix {
            "cuda" => {
                #[cfg(feature = "cuda")]
                {
                    let ord_req = s
                        .split(':')
                        .nth(1)
                        .and_then(|x| x.parse::<usize>().ok())
                        .unwrap_or(0);
                    if let Ok(cuda_devices) = grim_backend_cuda::CudaDevice::probe() {
                        if let Some(dev) = cuda_devices
                            .iter()
                            .find(|d| d.ordinal() == ord_req)
                            .or_else(|| cuda_devices.first())
                        {
                            return Ok((
                                Device::Cuda(dev.ordinal()),
                                format!("cuda:{}", dev.ordinal()),
                            ));
                        }
                    }
                    Err(backend_unavailable("cuda", "no CUDA device found"))
                }
                #[cfg(not(feature = "cuda"))]
                {
                    Err(backend_unavailable("cuda", "not compiled in"))
                }
            }
            "rocm" => {
                let ord_req = s.split(':').nth(1).and_then(|x| x.parse::<usize>().ok());
                if let Ok(rocm_devices) = grim_backend_rocm::RocmDevice::probe() {
                    if let Some(req) = ord_req {
                        if let Some(dev) = rocm_devices.iter().find(|d| d.ordinal() == req) {
                            return Ok((
                                Device::Rocm(dev.ordinal()),
                                format!("rocm:{}", dev.ordinal()),
                            ));
                        }
                    }
                    if let Some(ord) = tp_ordinal(&rocm_devices) {
                        return Ok((Device::Rocm(ord), format!("rocm:{}", ord)));
                    }
                    if let Some(first) = rocm_devices.first() {
                        return Ok((
                            Device::Rocm(first.ordinal()),
                            format!("rocm:{}", first.ordinal()),
                        ));
                    }
                }
                Err(backend_unavailable("rocm", "no ROCm devices probed"))
            }
            "metal" => {
                #[cfg(feature = "metal")]
                {
                    let ord_req = s
                        .split(':')
                        .nth(1)
                        .and_then(|x| x.parse::<usize>().ok())
                        .unwrap_or(0);
                    match grim_backend_metal::vram_info(ord_req) {
                        Some((_free, total)) if total > 0 => {
                            Ok((Device::Metal(ord_req), format!("metal:{ord_req}")))
                        }
                        _ => Err(backend_unavailable(
                            "metal",
                            "host unsupported or no Metal device found",
                        )),
                    }
                }
                #[cfg(not(feature = "metal"))]
                Err(backend_unavailable("metal", "not compiled in"))
            }
            "vulkan" => {
                #[cfg(feature = "vulkan")]
                {
                    match probe_vulkan() {
                        Some(found) => Ok(found),
                        None => Err(backend_unavailable("vulkan", "no Vulkan devices found")),
                    }
                }
                #[cfg(not(feature = "vulkan"))]
                Err(backend_unavailable("vulkan", "not compiled in"))
            }
            "cpu" => Ok((Device::Cpu, "cpu".into())),
            other => Err(grim_core::error::Error::Config(format!(
                "unknown backend '{other}' requested via GRIM_BACKEND \
                 (expected rocm|cuda|vulkan|metal|cpu|auto)"
            ))),
        };
    }
    if let Ok(rocm_devices) = grim_backend_rocm::RocmDevice::probe() {
        if let Some(first) = rocm_devices.first() {
            // Under multi-process TP, pin this rank process to its own GPU.
            let ordinal = tp_ordinal(&rocm_devices).unwrap_or_else(|| first.ordinal());
            let wavefront = format!("{:?}", first.wavefront_size());
            let xnack = first.xnack_enabled();
            eprintln!(
                "[grim] ROCm GPU {} detected (wavefront={}, xnack={})",
                ordinal, wavefront, xnack
            );
            Ok((Device::Rocm(ordinal), format!("rocm:{}", ordinal)))
        } else {
            // ROCm available but no devices; check Metal → CUDA → Vulkan fallback.
            #[cfg(all(target_vendor = "apple", feature = "metal"))]
            {
                if let Some((_free, total)) = grim_backend_metal::vram_info(0) {
                    if total > 0 {
                        eprintln!("[grim] Metal GPU detected");
                        return Ok((Device::Metal(0), "metal:0".into()));
                    }
                }
            }
            #[cfg(feature = "cuda")]
            if let Ok(cuda_devices) = grim_backend_cuda::CudaDevice::probe() {
                if let Some(first) = cuda_devices.first() {
                    let ordinal = first.ordinal();
                    eprintln!("[grim] CUDA GPU {} detected", ordinal);
                    return Ok((Device::Cuda(ordinal), format!("cuda:{}", ordinal)));
                }
            }
            if let Some(found) = probe_vulkan() {
                eprintln!("[grim] Vulkan GPU detected");
                Ok(found)
            } else {
                eprintln!("[grim] No GPU detected; using CPU backend.");
                Ok((Device::Cpu, "cpu".into()))
            }
        }
    } else {
        // Check Metal on Apple platforms first, then Vulkan as fallback
        #[cfg(all(target_vendor = "apple", feature = "metal"))]
        {
            let Some((_free, total)) = grim_backend_metal::vram_info(0) else {
                return Ok((Device::Cpu, "cpu".into()));
            };
            if total > 0 {
                eprintln!("[grim] Metal GPU detected");
                return Ok((Device::Metal(0), "metal:0".into()));
            }
        }
        #[cfg(not(all(target_vendor = "apple", feature = "metal")))]
        {
            if let Some(found) = probe_vulkan() {
                eprintln!("[grim] Vulkan GPU detected");
                return Ok(found);
            }
        }
        eprintln!("[grim] GPU runtime not available; using CPU backend.");
        Ok((Device::Cpu, "cpu".into()))
    }
}

pub async fn cmd_run(
    model_path: String,
    prompt: Option<String>,
    serve: bool,
    address: String,
    _plugins: &str,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    max_tokens: usize,
    // Top-N token logprobs printed per step, shaped like Ollama's
    // `top_logprobs` so a run diffs against an Ollama reference. 0 = off.
    logprobs: usize,
    seed: u64,
    repeat_penalty: f32,
    min_tokens: u32,
    draft_model: Option<String>,
    _lookahead: bool,
    raw: bool,
    system: Option<String>,
) -> Result<()> {
    let prompt = prompt.unwrap_or_else(|| "Hello".to_string());

    // Resolve model name to file path
    let resolved_path = resolve_model_path(&model_path)
        .or_else(|| {
            // Accept a direct file path if it exists on disk.
            let p = std::path::Path::new(&model_path);
            if p.exists() {
                Some(p.to_path_buf())
            } else {
                None
            }
        })
        .ok_or_else(|| {
            grim_core::error::Error::Config(format!(
                "Model '{}' not found. Run 'grim pull {}' to download it.",
                model_path, model_path
            ))
        })?;
    let model_path_str = resolved_path.to_string_lossy().to_string();
    eprintln!("[grim] Resolved model path: {}", model_path_str);

    // Probe for ROCm GPUs; fail closed if path can't be opened (§13.2).
    let path_obj = std::path::Path::new(&model_path_str);
    let use_gguf = path_obj.is_file() && model_path_str.to_lowercase().ends_with(".gguf");
    let use_grim = path_obj.is_file() && model_path_str.to_lowercase().ends_with(".grim");
    let use_safetensors = path_obj.is_file()
        && (model_path_str.to_lowercase().ends_with(".safetensors")
            || model_path_str.to_lowercase().ends_with(".bin"));

    let (device, device_name) = probe_device()?;

    if serve {
        let mut engine = Engine::new(EngineConfig::default());
        let model: Box<dyn CausalLm> = if use_gguf {
            eprintln!("[grim] Loading GGUF model: {}", model_path_str);
            match load_model_from_gguf(&model_path_str, device.clone()) {
                Ok(m) => {
                    eprintln!("[grim] GGUF model loaded successfully.");
                    m
                }
                Err(e) => {
                    eprintln!(
                        "[grim] ERROR: failed to load GGUF model '{}': {}",
                        model_path_str, e
                    );
                    return Err(e);
                }
            }
        } else if use_grim {
            eprintln!("[grim] Loading GRIM model: {}", model_path_str);
            match load_model_from_grim(&model_path_str, device.clone()) {
                Ok(m) => {
                    eprintln!("[grim] GRIM model loaded successfully.");
                    m
                }
                Err(e) => {
                    eprintln!(
                        "[grim] ERROR: failed to load GRIM model '{}': {}",
                        model_path_str, e
                    );
                    return Err(e);
                }
            }
        } else if use_safetensors {
            eprintln!("[grim] Loading safetensors model: {}", model_path_str);
            match load_model_from_safetensors(&model_path_str, device.clone()) {
                Ok(m) => {
                    eprintln!("[grim] safetensors model loaded successfully.");
                    m
                }
                Err(e) => {
                    eprintln!(
                        "[grim] ERROR: failed to load safetensors model '{}': {}",
                        model_path_str, e
                    );
                    return Err(e);
                }
            }
        } else {
            // Never silently run a toy model — error loudly so the user
            // knows they need to pull a real model first.
            return Err(grim_core::error::Error::Config(format!(
                "Model '{}' is not a valid .gguf, .grim, or .safetensors file or does not exist. \
                 Run 'grim pull <name>' to download a model first.",
                model_path_str
            )));
        };

        let model_id = "default";
        let serve_flavor = model.small_m_flavor();
        engine.register_model(model_id, model);
        // Small-M policy for the served model: same resolution as the
        // one-shot path (seed < toml=None < sidecar < env). The engine stores
        // the handle per model and installs it on the model's device; request
        // forwards read it from the thread-local stack.
        if let Some(flavor) = serve_flavor {
            let gpu_target = grim_backend_rocm::RocmDevice::shared(0).gpu_target_str().to_string();
            let cache_dir = std::path::PathBuf::from(".autotune_cache");
            let sidecar = grim_core::small_m::SmallMSidecar::load(
                &grim_core::small_m::SmallMSidecar::path(&cache_dir, &gpu_target, flavor),
            )?;
            let policy = grim_core::small_m::resolve_layered(
                flavor, None, sidecar.as_ref(), |k| std::env::var(k).ok(),
            )?;
            let handle = std::sync::Arc::new(grim_core::small_m::SmallMPolicyCell::new(policy));
            let _ = engine.install_model_small_m_policy(model_id, handle);
        }
        eprintln!("[grim] Starting HTTP server on {address}...");
        let serve_model_path = Some(std::path::PathBuf::from(&model_path_str));
        grim_server::serve(&address, engine, serve_model_path, None).await?;
        return Ok(());
    }

    // One-shot inference path with generation loop.
    //
    // The tokenizer load, prompt tokenization, and the dynamic KV policy below
    // all run BEFORE the model is loaded, deliberately: the placement planner
    // inside `load_model_from_gguf` reads live free VRAM to reserve KV arenas
    // and split layers, and the policy sets GRIM_KV_ARENA / GRIM_KV_CACHE_LEN
    // from a VRAM probe. Probing after the load (the old order) addressed VRAM
    // the planner had already committed, so the two disagreed about how much
    // arena the cards could hold. Probing pre-load sees exactly the free VRAM
    // the planner sees, so they agree. None of this touches the model object,
    // which is why it can precede the load.
    let tokenizer = load_run_tokenizer(
        path_obj,
        &model_path_str,
        use_gguf,
        use_grim,
        use_safetensors,
    )?;

    // Apply model-recommended sampling defaults if CLI didn't override and not in raw mode.
    let (temperature, repeat_penalty, top_k) = if !raw {
        if let Some((rec_temp, rec_rep, rec_k)) =
            tokenizer.as_ref().and_then(|t| t.default_sampling_params())
        {
            // Use recommended default if temperature was default 0.7
            let t = if (temperature - 0.7).abs() < 1e-4 {
                rec_temp
            } else {
                temperature
            };
            let r = if (repeat_penalty - 1.1).abs() < 1e-4 {
                rec_rep
            } else {
                repeat_penalty
            };
            let k = if top_k == 40 { rec_k } else { top_k };
            (t, r, k)
        } else {
            (temperature, repeat_penalty, top_k)
        }
    } else {
        (temperature, repeat_penalty, top_k)
    };

    // Create sampler based on parameters
    let sampling_params = SamplingParams {
        temperature,
        top_p,
        top_k,
        repeat_penalty,
        thinking_level: grim_core::sampler::ThinkingLevel::Default,
        min_tokens: 0,
        min_p: 0.0,
    };
    let sampler: Box<dyn Sampler> = sampling_params.into_sampler(seed);

    // Tokenize prompt
    let mut tokens: Vec<u32> = if let Some(tok) = &tokenizer {
        let mut ids = Vec::new();

        // If raw mode is requested, pass prompt unformatted.
        // Otherwise, render through chat template and inject default/explicit system prompt.
        let prompt_text = if !raw && tok.chat_template.is_some() {
            let mut messages = Vec::new();
            if let Some(ref sys) = system {
                messages.push(grim_format::ChatMessage {
                    role: "system".to_string(),
                    content: sys.clone(),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                });
            } else if let Some(default_sys) = tok.default_system_prompt() {
                messages.push(grim_format::ChatMessage {
                    role: "system".to_string(),
                    content: default_sys.to_string(),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                });
            }
            messages.push(grim_format::ChatMessage {
                role: "user".to_string(),
                content: prompt.clone(),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
            let rendered = grim_format::render_messages_or_last(tok, &messages);
            if std::env::var_os("GRIM_XING_TRACE").is_some() {
                eprintln!("[xing-prompt] rendered={rendered:?}");
            }
            rendered
        } else {
            // BOS only when the checkpoint says to, using the id it declares.
            if let Some(bos) = bos_token_to_prepend(tok, raw) {
                ids.push(bos);
            }
            prompt.clone()
        };

        ids.extend(tok.encode(&prompt_text));
        // GRAVE Phase 0.1: long-context baseline harness — `GRIM_CTX_TOKENS=N`
        // pads the prompt with neutral filler up to N total prompt tokens so
        // decode throughput can be measured as a function of context length.
        if let Ok(ctx) = std::env::var("GRIM_CTX_TOKENS").map(|v| v.parse::<usize>()) {
            if let Ok(ctx) = ctx {
                // Leave headroom for the chat-template suffix tokens AND at
                // least one generated position, or the KV arena overflows
                // (seed_kv_arena > arena) and the eager fallback faults.
                let kv_cap = std::env::var("GRIM_KV_CACHE_LEN")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(4096);
                let ctx = ctx.min(kv_cap.saturating_sub(16));
                let filler_text = "The history of grain production in the northern valley is documented in great detail across many seasons. ";
                let filler = tok.encode(filler_text);
                let target = ctx.saturating_sub(ids.len());
                let mut pad = Vec::with_capacity(target);
                let mut i = 0;
                while pad.len() < target {
                    pad.push(filler[i % filler.len()]);
                    i += 1;
                }
                pad.truncate(target);
                // Insert filler AFTER the BOS token so the template stays intact.
                let bos_count = ids.iter().take(2).count().min(1);
                let split = bos_count;
                let tail = ids.split_off(split);
                let pad_len = pad.len();
                ids.extend(pad);
                ids.extend(tail);
                eprintln!(
                    "[grim] ctx pad: {} filler tokens, total prompt {}",
                    pad_len,
                    ids.len()
                );
            }
        }
        eprintln!("[grim] Encoded prompt: {} tokens: {:?}", ids.len(), ids);
        let decoded: Vec<&str> = ids
            .iter()
            .filter_map(|&id| tok.tokens.get(id as usize).map(|s| s.as_str()))
            .collect();
        eprintln!("[grim] Decoded tokens: {:?}", decoded);
        ids
    } else {
        prompt.bytes().map(|b| b as u32 % 512).collect()
    };

    // Dynamic KV policy & preflight sizing:
    // If GRIM_KV_CACHE_LEN or GRIM_KV_ARENA are not explicitly fixed, derive optimal
    // format and capacity from PRE-LOAD free VRAM across both cards — the same
    // reading the placement planner inside the load uses to reserve arenas, so
    // the two agree instead of the policy addressing VRAM the planner already
    // committed.
    let max_thinking: usize = std::env::var("GRIM_MAX_THINK_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    let total_budget_needed = tokens.len() + max_tokens + max_thinking;

    // Task 2: >=128k long-context auto-profile. When the request needs
    // >= 131072 context on exactly two RDNA4 cards and the user has not set
    // ANY of the profile's env vars, apply the measured 262k configuration
    // out-of-the-box. Runs BEFORE the dynamic-kv policy below so the profiled
    // values are respected as explicit, and before the startup banner so it
    // reflects the selection. Opt out by setting any profile var explicitly.
    if matches!(device, Device::Rocm(_)) {
        // The HIP driver can expose phantom gfx900 devices past the real GPUs,
        // so the profile counts REAL RDNA4 devices by arch, not raw enumerations.
        let rdna4: Vec<String> = (0..8usize)
            .take_while(|&ord| grim_backend_rocm::vram_info_detailed(ord).2 != 0)
            .map(|ord| grim_backend_rocm::device::util::detect_gpu_arch(ord as i32))
            .filter(|a| a == "gfx1200" || a == "gfx1201")
            .collect();
        let archs: Vec<&str> = rdna4.iter().map(|s| s.as_str()).collect();
        let env_set: Vec<&str> = LONGCTX_PROFILE_VARS
            .iter()
            .filter(|v| std::env::var(*v).is_ok())
            .copied()
            .collect();
        if let Some(profile) =
            auto_longctx_profile(total_budget_needed, archs.len(), &archs, &env_set)
        {
            for (k, v) in &profile {
                unsafe { std::env::set_var(k, v) };
            }
            let names: Vec<&str> = profile.iter().map(|(k, _)| *k).collect();
            eprintln!(
                "[longctx-profile] ctx={} >= 131072 on {}x {:?}: auto-selected {} \
                 (opt out by setting any of these env vars explicitly)",
                total_budget_needed,
                archs.len(),
                archs,
                names.join(", ")
            );
        }
    }

    if matches!(device, Device::Rocm(_)) {
        // Task 1: default `onecard` residency puts every Inkling-2-Mini layer
        // and expert on one 16 GB card. Bound the KV arena to leave decode-graph
        // capture headroom (the unbounded arena otherwise reserves every free
        // byte and silently falls back to eager decode). Explicit capacities
        // and contexts always win.
        if grim_models_transformer::inkling2_loop::inkling2_onecard_kv_cap_applies(&model_path_str)
            && std::env::var("GRIM_KV_CACHE_LEN").is_err()
            && std::env::var("GRIM_CONTEXT").is_err()
        {
            let cap = grim_models_transformer::inkling2_loop::INKLING2_ONECARD_KV_CAP;
            eprintln!(
                "[inkling2] onecard residency: bounding KV arena with GRIM_KV_CACHE_LEN={cap} for decode-graph headroom"
            );
            unsafe { std::env::set_var("GRIM_KV_CACHE_LEN", cap.to_string()) };
        }
        // Captured BEFORE the auto-resolution below writes GRIM_KV_CACHE_LEN:
        // only a capacity the user actually asked for may bound the KV arena
        // (see `arena_ctx_from_explicit_capacity` for the measurement).
        let explicit_capacity = std::env::var("GRIM_KV_CACHE_LEN").ok();
        let (d0_free_raw, _, _) = grim_backend_rocm::vram_info_detailed(0);
        let (d1_free_raw, _, _) = grim_backend_rocm::vram_info_detailed(1);
        let safety_floor_bytes = 512 * 1024 * 1024u64; // 512 MB floor
        let d0_available = d0_free_raw.saturating_sub(safety_floor_bytes);
        let d1_available = d1_free_raw.saturating_sub(safety_floor_bytes);
        let min_headroom_bytes = d0_available.min(d1_available);

        // Qwen3.8-27B geometry: 16 full-attention layers, 4 KV heads, head_dim 256.
        // Distributed across 2 cards = 8 attention layers per card.
        // Per-token row per card:
        // K and V tensors: 8 layers * 4 kv_heads * 256 head_dim * 2 (K+V) = 16,384 elements / token row.
        let attn_layers_per_card = 8u64;
        let elems_per_token_row = attn_layers_per_card * 4 * 256 * 2; // 16384 elements

        // Format selection if not explicitly set: keep `k8v4` as the default KV arena format.
        if std::env::var("GRIM_KV_ARENA").is_err() {
            let chosen_format = "k8v4";
            unsafe {
                std::env::set_var("GRIM_KV_ARENA", chosen_format);
            }
            eprintln!(
                "[dynamic-kv] Probed min free VRAM {} MB (safety floor 512 MB). Target budget {} tokens -> default GRIM_KV_ARENA={}",
                min_headroom_bytes / (1024 * 1024),
                total_budget_needed,
                chosen_format
            );
        }

        // Capacity resolution if not explicitly set:
        if std::env::var("GRIM_KV_CACHE_LEN").is_err() {
            let kv_fmt = grim_backend_rocm::parse_kv_arena_env(
                std::env::var("GRIM_KV_ARENA")
                    .ok()
                    .as_deref()
                    .unwrap_or("q8_1"),
            )
            .unwrap_or(grim_backend_rocm::KvArenaFormat::Q8_1);

            let bytes_per_elem = kv_fmt.bytes_per_elem();
            let sidecar_bytes = match kv_fmt {
                grim_backend_rocm::KvArenaFormat::F32
                | grim_backend_rocm::KvArenaFormat::F16
                | grim_backend_rocm::KvArenaFormat::Q8_1
                | grim_backend_rocm::KvArenaFormat::WhiteCrow => 0u64,
                _ => attn_layers_per_card * 4 * 4 * 2,
            };
            let row_bytes =
                (elems_per_token_row as f64 * (bytes_per_elem as f64)) as u64 + sidecar_bytes;
            let max_fit_capacity = if row_bytes > 0 {
                (min_headroom_bytes / row_bytes) as usize
            } else {
                4096
            };
            // Budget at least total_budget_needed, clamped to max headroom and minimum 4096:
            let resolved_cap = total_budget_needed
                .max(4096)
                .min(max_fit_capacity.max(4096));
            unsafe {
                std::env::set_var("GRIM_KV_CACHE_LEN", resolved_cap.to_string());
            }
            eprintln!(
                "[dynamic-kv] Dynamic capacity resolved: GRIM_KV_CACHE_LEN={} (max fit {} tokens)",
                resolved_cap, max_fit_capacity
            );
        }

        if let Some(ctx) = arena_ctx_from_explicit_capacity(
            explicit_capacity.as_deref(),
            std::env::var("GRIM_CONTEXT").ok().as_deref(),
        ) {
            eprintln!(
                "[dynamic-kv] GRIM_KV_CACHE_LEN={ctx} is explicit -> bounding the KV arena with \
                 GRIM_CONTEXT={ctx} (the arena is sized from GRIM_CONTEXT, not from the graph's \
                 row capacity; leaving it at the advertised context reserves every free byte and \
                 blocks decode-graph capture)"
            );
            // SAFETY: single-threaded startup path, before any model is loaded.
            unsafe { std::env::set_var("GRIM_CONTEXT", ctx.to_string()) };
        }
    }

    let model: Box<dyn CausalLm> = if use_gguf {
        eprintln!("[grim] Loading GGUF model: {}", model_path_str);
        match load_model_from_gguf(&model_path_str, device.clone()) {
            Ok(m) => {
                eprintln!("[grim] GGUF model loaded successfully.");
                if let Device::Rocm(o) = &device {
                    grim_backend_rocm::RocmDevice::shared(*o).empty_cache();
                    let (free, total) = grim_backend_rocm::vram_info(*o);
                    eprintln!(
                        "[vram] after load: free {:.2} GiB / total {:.2} GiB",
                        free as f64 / (1 << 30) as f64,
                        total as f64 / (1 << 30) as f64
                    );
                }
                m
            }
            Err(e) => {
                eprintln!(
                    "[grim] ERROR: failed to load GGUF model '{}': {}",
                    model_path_str, e
                );
                return Err(e);
            }
        }
    } else if use_grim {
        eprintln!("[grim] Loading GRIM model: {}", model_path_str);
        match load_model_from_grim(&model_path_str, device.clone()) {
            Ok(m) => {
                eprintln!("[grim] GRIM model loaded successfully.");
                m
            }
            Err(e) => {
                eprintln!(
                    "[grim] ERROR: failed to load GRIM model '{}': {}",
                    model_path_str, e
                );
                return Err(e);
            }
        }
    } else if use_safetensors {
        eprintln!("[grim] Loading safetensors model: {}", model_path_str);
        match load_model_from_safetensors(&model_path_str, device.clone()) {
            Ok(m) => {
                eprintln!("[grim] safetensors model loaded successfully.");
                m
            }
            Err(e) => {
                eprintln!(
                    "[grim] ERROR: failed to load safetensors model '{}': {}",
                    model_path_str, e
                );
                return Err(e);
            }
        }
    } else {
        // Fail loudly — never generate from a toy model.
        return Err(grim_core::error::Error::Config(format!(
            "Model '{}' is not a valid .gguf, .grim, or .safetensors file or could not be found.\n\
             Run 'grim pull <name>' to download a model, or provide an\n\
             explicit path to a .gguf, .grim, or .safetensors file.",
            model_path_str
        )));
    };

    // Speculative decoding: if --draft-model was provided, wrap the base model.
    // Full DSpark (markov+confidence scheduling) is wired in the HTTP engine path;
    // CLI one-shot uses plain autoregressive + pre-loaded draft for future extension.
    // ponytail: plain wrapper — add DSpark when CLI speculation throughput is measured.
    // One-file speculative loading: fall back to an embedded MTP sidecar
    // when --draft-model was not given.
    let draft_model = draft_model.or_else(|| embedded_mtp_draft_path(&model_path_str));
    // Default `auto` (owner order 2026-12-23): MTP on by default, PROVISIONAL;
    // kill-switch GRIM_MTP=off|0|false disables.
    let mtp_mode = std::env::var("GRIM_MTP")
        .unwrap_or_else(|_| "auto".to_string())
        .to_ascii_lowercase();
    let model: Box<dyn CausalLm> = if let Some(ref d_path) = draft_model {
        let dev = model.device().clone();
        if let Ok(dflash2) = grim_engine::model_loader::load_dflash2_from_path(d_path) {
            eprintln!("[grim] Speculative decoding: DFlash2 drafter loaded from {d_path}");
            let (arc_model, mtp_opt): (
                Arc<dyn CausalLm>,
                Option<Arc<dyn grim_speculative::NativeMtp>>,
            ) = if model
                .as_any()
                .downcast_ref::<grim_models_transformer::Inkling2Loop>()
                .is_some()
            {
                let raw = Box::into_raw(model) as *mut grim_models_transformer::Inkling2Loop;
                let arc_ink = Arc::new(*unsafe { Box::from_raw(raw) });
                let mtp: Arc<dyn grim_speculative::NativeMtp> = Arc::new(
                    grim_speculative::Inkling2MtpGraphAdapter::new(arc_ink.clone()),
                );
                let causal: Arc<dyn CausalLm> = arc_ink;
                (causal, Some(mtp))
            } else if model
                .as_any()
                .downcast_ref::<grim_models_transformer::qwen4_mtp::Qwen4MtpProvider>()
                .is_some()
            {
                let raw = Box::into_raw(model)
                    as *mut grim_models_transformer::qwen4_mtp::Qwen4MtpProvider;
                let arc_q4 = Arc::new(*unsafe { Box::from_raw(raw) });
                let mtp: Arc<dyn grim_speculative::NativeMtp> = Arc::new(
                    grim_speculative::MtpProviderAdapter::new(arc_q4.clone()),
                );
                let causal: Arc<dyn CausalLm> = arc_q4;
                (causal, Some(mtp))
            } else {
                (Arc::from(model), None)
            };
            let head = Arc::new(grim_speculative::Inkling2TargetHead::new(arc_model.clone()));
            let drafter = Arc::new(grim_speculative::DFlash2ModelDrafter::with_target_head(
                (*dflash2).clone(),
                head,
            ));
            let adapter = Arc::new(grim_speculative::DFlash2Adapter::eager(drafter));
            struct RunArcCausalLm(Arc<dyn CausalLm>);
            impl grim_core::model::Model for RunArcCausalLm {
                fn config(&self) -> &dyn grim_core::model::ModelConfig { self.0.config() }
                fn device(&self) -> &grim_tensor::Device { self.0.device() }
                fn param_arith(&self) -> grim_tensor::ArithType { self.0.param_arith() }
                fn as_any(&self) -> &dyn std::any::Any { self.0.as_any() }
            }
            impl CausalLm for RunArcCausalLm {
                fn new_session(&self) -> Box<dyn grim_core::session::SessionT> { self.0.new_session() }
                fn forward(
                    &self,
                    session: &mut dyn grim_core::session::SessionT,
                    input_ids: &grim_tensor::Tensor,
                    positions: &grim_tensor::Tensor,
                    adapters: &[grim_core::model::AdapterHandle],
                ) -> grim_core::error::Result<grim_tensor::Tensor> {
                    self.0.forward(session, input_ids, positions, adapters)
                }
            }
            let target_box: Box<dyn CausalLm> = Box::new(RunArcCausalLm(arc_model.clone()));
            let mut wrapped = grim_speculative::SpeculativeCausalLm::with_dflash2(target_box, adapter);
            // Attach Inkling2Loop's M2GraphProvider so DFlash2's bucketed `graph_dflash2`
            // verify slot replays instead of falling back to eager when GRIM_MTP=off.
            if let Some(mtp) = mtp_opt {
                wrapped.set_mtp_target(mtp);
            }
            wrapped.set_gpu_verifier(Arc::new(grim_engine::RocmSpeculativeVerifier));
            Box::new(wrapped) as Box<dyn CausalLm>
        } else {
            match grim_engine::model_loader::load_eagle3_from_path(d_path, dev) {
                Ok(eagle3) => {
                    eprintln!("[grim] Speculative decoding: Eagle3 draft loaded from {d_path}");
                    let _drafter = Arc::new(grim_speculative::Eagle3Drafter::new(eagle3));
                    // ponytail: plain for now; swap to with_dspark when markov/confidence CLI path added
                    Box::new(grim_speculative::SpeculativeCausalLm::plain(model)) as Box<dyn CausalLm>
                }
                Err(_) => match grim_engine::model_loader::load_from_path(d_path) {
                    Ok(_draft_raw) => {
                        eprintln!(
                            "[grim] Draft loaded from {d_path} (plain autoregressive; full DSpark via HTTP engine path)"
                        );
                        Box::new(grim_speculative::SpeculativeCausalLm::plain(model))
                            as Box<dyn CausalLm>
                    }
                    Err(e) => {
                        eprintln!(
                            "[grim] WARNING: draft model '{d_path}' load failed: {e}; using base model"
                        );
                        model
                    }
                },
            }
        }
    } else {
        // M3/M4: in-model native MTP (Qwen35 nextn), not routed through --draft-model.
        let wants_mtp = matches!(mtp_mode.as_str(), "auto" | "on" | "1" | "true");
        let qwen_has_mtp = model
            .as_any()
            .downcast_ref::<grim_models_transformer::Qwen35>()
            .map(|q| q.has_mtp())
            .unwrap_or(false);
        let flash_mtp_depth = model
            .as_any()
            .downcast_ref::<grim_models_transformer::Qwen38FlashNextMtp>()
            .map(|m| grim_models_transformer::MtpDepthProvider::mtp_depth(m))
            .unwrap_or(0);
        let qwen4_mtp_depth = model
            .as_any()
            .downcast_ref::<grim_models_transformer::qwen4_mtp::Qwen4MtpProvider>()
            .map(|m| grim_models_transformer::MtpDepthProvider::mtp_depth(m))
            .unwrap_or(0);
        let inkling2_mtp_depth = model
            .as_any()
            .downcast_ref::<grim_models_transformer::Inkling2Loop>()
            .map(|m| grim_models_transformer::MtpDepthProvider::mtp_depth(m))
            .unwrap_or(0);
        if wants_mtp && qwen_has_mtp && std::env::var("GRIM_SCORE_MTP_EVAL").as_deref() != Ok("1") {
            let depth = model
                .as_any()
                .downcast_ref::<grim_models_transformer::Qwen35>()
                .map(|q| q.mtp_depth())
                .unwrap_or(0);
            eprintln!(
                "[grim] Native MTP: enabling Qwen35 nextn (GRIM_MTP={mtp_mode}, depth={depth})"
            );
            let arc_model: Arc<dyn CausalLm> = Arc::from(model);
            let adapter = Arc::new(grim_speculative::Qwen35MtpAdapter::new(arc_model.clone()));
            let mut wrapped = grim_speculative::SpeculativeCausalLm::with_native_mtp(
                Box::new(grim_speculative::Qwen35MtpAdapter::new(arc_model)),
                adapter,
            );
            wrapped.set_gpu_verifier(Arc::new(grim_engine::RocmSpeculativeVerifier));
            // Stop ids inside a verify window: nothing past an accepted stop
            // token may be committed. Same list the sampling loop checks.
            if let Some(tok) = &tokenizer {
                let stops = mtp_stop_ids(tok);
                wrapped.set_stop_tokens(stops);
            }
            Box::new(wrapped) as Box<dyn CausalLm>
        } else if wants_mtp && flash_mtp_depth > 0 {
            eprintln!(
                "[grim] Native MTP: enabling Qwen38FlashNextMtp (GRIM_MTP={mtp_mode}, depth={flash_mtp_depth})"
            );
            let arc_flash = Arc::new(
                *model
                    .as_any()
                    .downcast_ref::<grim_models_transformer::Qwen38FlashNextMtp>()
                    .map(|_| ())
                    .ok_or_else(|| {
                        grim_core::error::Error::Config("Qwen38FlashNextMtp downcast failed".into())
                    })
                    .map(|_| {
                        // Safe: we verified the concrete type above via `as_any().downcast_ref`.
                        let raw = Box::into_raw(model) as *mut grim_models_transformer::Qwen38FlashNextMtp;
                        unsafe { Box::from_raw(raw) }
                    })?,
            );
            let adapter = Arc::new(grim_speculative::MtpProviderAdapter::new(arc_flash.clone()));
            let mut wrapped = grim_speculative::SpeculativeCausalLm::with_native_mtp(
                Box::new(grim_speculative::MtpProviderAdapter::new(arc_flash)),
                adapter,
            );
            wrapped.set_gpu_verifier(Arc::new(grim_engine::RocmSpeculativeVerifier));
            Box::new(wrapped) as Box<dyn CausalLm>
        } else if wants_mtp && qwen4_mtp_depth > 0 {
            eprintln!(
                "[grim] Native MTP: enabling Qwen4 MTP draft (GRIM_MTP={mtp_mode}, depth={qwen4_mtp_depth})"
            );
            // Same verified-downcast ownership dance as the arm above.
            let arc_draft = Arc::new(
                *model
                    .as_any()
                    .downcast_ref::<grim_models_transformer::qwen4_mtp::Qwen4MtpProvider>()
                    .map(|_| ())
                    .ok_or_else(|| {
                        grim_core::error::Error::Config("Qwen4MtpProvider downcast failed".into())
                    })
                    .map(|_| {
                        // Safe: the concrete type was verified above via `as_any().downcast_ref`.
                        let raw = Box::into_raw(model) as *mut grim_models_transformer::qwen4_mtp::Qwen4MtpProvider;
                        unsafe { Box::from_raw(raw) }
                    })?,
            );
            let adapter = Arc::new(grim_speculative::MtpProviderAdapter::new(arc_draft.clone()));
            let mut wrapped = grim_speculative::SpeculativeCausalLm::with_native_mtp(
                Box::new(grim_speculative::MtpProviderAdapter::new(arc_draft)),
                adapter,
            );
            wrapped.set_gpu_verifier(Arc::new(grim_engine::RocmSpeculativeVerifier));
            if let Some(tok) = &tokenizer {
                let stops = mtp_stop_ids(tok);
                wrapped.set_stop_tokens(stops);
            }
            Box::new(wrapped) as Box<dyn CausalLm>
        } else if wants_mtp && inkling2_mtp_depth > 0 {
            eprintln!(
                "[grim] Native MTP: enabling Inkling2Loop DFlare MTP (GRIM_MTP={mtp_mode}, depth={inkling2_mtp_depth})"
            );
            let arc_ink = Arc::new(
                *model
                    .as_any()
                    .downcast_ref::<grim_models_transformer::Inkling2Loop>()
                    .map(|_| ())
                    .ok_or_else(|| {
                        grim_core::error::Error::Config("Inkling2Loop downcast failed".into())
                    })
                    .map(|_| {
                        let raw = Box::into_raw(model) as *mut grim_models_transformer::Inkling2Loop;
                        unsafe { Box::from_raw(raw) }
                    })?,
            );
            // Graph-served verify: the policy owns the switch values.
            // PROVISIONAL 2026-12-23: default-on by owner order; gate evidence
            // pending (graph_m2 verify has a residual tap-value defect after
            // the second accept; kill-switch GRIM_DECODE_GRAPH_M2=0|false|off).
            let graph_env = grim_core::graph_policy::GraphEnv::from_env();
            let verify_policy = grim_core::graph_policy::GraphPolicy::resolve(
                grim_core::graph_policy::ModelGraphCapability {
                    driver: false,
                    verify: true,
                    block: false,
                },
                &graph_env,
            );
            let use_graph_verify = verify_policy.verify;
            let (c_lm, adapter): (Box<dyn CausalLm>, Arc<dyn grim_speculative::NativeMtp>) =
                if use_graph_verify {
                    let a: Arc<grim_speculative::Inkling2MtpGraphAdapter> =
                        Arc::new(grim_speculative::Inkling2MtpGraphAdapter::new(arc_ink.clone()));
                    (
                        Box::new(grim_speculative::MtpProviderAdapter::new(arc_ink)),
                        a,
                    )
                } else {
                    let a: Arc<grim_speculative::MtpProviderAdapter<grim_models_transformer::Inkling2Loop>> =
                        Arc::new(grim_speculative::MtpProviderAdapter::new(arc_ink.clone()));
                    (
                        Box::new(grim_speculative::MtpProviderAdapter::new(arc_ink)),
                        a,
                    )
                };
            let mut wrapped =
                grim_speculative::SpeculativeCausalLm::with_native_mtp(c_lm, adapter);
            wrapped.set_gpu_verifier(Arc::new(grim_engine::RocmSpeculativeVerifier));
            if let Some(tok) = &tokenizer {
                let stops = mtp_stop_ids(tok);
                wrapped.set_stop_tokens(stops);
            }
            Box::new(wrapped) as Box<dyn CausalLm>
        } else if mtp_mode == "on"
            && std::env::var("GRIM_SCORE_MTP_EVAL").as_deref() != Ok("1")
        {
            if model.config().name() == "inkling2_loop" {
                eprintln!(
                    "[grim] Native MTP: GRIM_MTP=on requested (e.g. via longctx-profile), \
                     but Inkling2Loop GGUF has no inline nextn block; continuing with native decode."
                );
                model
            } else {
                return Err(grim_core::error::Error::Config(
                    "GRIM_MTP=on but native MTP is unavailable for this model/run (no loaded nextn block)"
                        .into(),
                ));
            }
        } else {
            model
        }
    };

    // Prewarm u4 lane weights at model load time BEFORE any requests/prefill.
    // Eliminates memory contention and peak VRAM spikes during prefill, and gives
    // short prompts the fast ~141 ms decode rate from token one.
    let decode_graph: std::sync::Arc<std::sync::Mutex<Option<grim_backend_rocm::FullDecodeGraph>>> =
        model
            .as_any()
            .downcast_ref::<grim_speculative::SpeculativeCausalLm>()
            .map(|w| w.graph_m1_handle())
            .unwrap_or_else(|| std::sync::Arc::new(std::sync::Mutex::new(None)));
    let mut graph_just_captured = false;
    let prewarm_opt_out = matches!(
        std::env::var("GRIM_PREWARM").as_deref(),
        Ok("0" | "false" | "off")
    );
    let prewarm_lanes = !prewarm_opt_out
        && !matches!(
            std::env::var("GRIM_PREWARM_LANES").as_deref(),
            Ok("0" | "false" | "off")
        );
    let prewarm_kernels = !prewarm_opt_out
        && !matches!(
            std::env::var("GRIM_PREWARM_KERNELS").as_deref(),
            Ok("0" | "false" | "off")
        );
    if prewarm_lanes {
        if let Some(gm) = resolve_graph_model_for_prewarm(&*model) {
            let t0 = std::time::Instant::now();
            let r = gm.prewarm_lane_weights();
            if std::env::var("GRIM_PREWARM_TRACE").is_ok()
                || std::env::var("GRIM_PLACEMENT_TRACE").is_ok()
            {
                eprintln!(
                    "[prewarm-load] lane weights {:?} ok={:?}",
                    t0.elapsed(),
                    r.is_ok()
                );
            }
        }
    }
    if prewarm_kernels {
        #[cfg(feature = "rocm")]
        {
            const PREWARM_ENTRIES: &[&str] = &[
                "grim_wmma_fused_dequant_q6k",
                "grim_wmma_fused_dequant_q3k",
                "grim_wmma_fused_dequant_q4k",
                "grim_wmma_fused_dequant_q5k",
                "grim_mmq_q4k_q81_wmma_iu8_m16n64",
            ];
            let n_gpus = grim_backend_rocm::enumerate_devices().unwrap_or(1).max(1);
            for ord in 0..n_gpus {
                let rdev = grim_backend_rocm::RocmDevice::shared(ord);
                rdev.prewarm_compute_entries(PREWARM_ENTRIES);
            }
        }
        // Warm up rocBLAS/hipBLASLt TensileLite heuristics during model load
        // so first-prompt TTFT does not pay MsgPack deserialization cost.
        let mut warm_sess = model.new_session();
        if let (Ok(in_s), Ok(pos_s)) = (
            grim_backend_cpu::CpuDevice::new().from_cpu(
                &[1.0f32, 1.0f32],
                &grim_tensor::Shape::new(vec![1, 2]),
                grim_tensor::dtype::DType::F32,
            ),
            grim_backend_cpu::CpuDevice::new().from_cpu(
                &[0.0f32, 1.0f32],
                &grim_tensor::Shape::new(vec![1, 2]),
                grim_tensor::dtype::DType::F32,
            ),
        ) {
            let warm_ids = grim_tensor::Tensor::new(
                std::sync::Arc::from(in_s),
                grim_tensor::Shape::new(vec![1, 2]),
                grim_tensor::dtype::DType::F32,
                grim_tensor::dtype::QuantProvenance::default(),
                model.device().clone(),
            );
            let warm_pos = grim_tensor::Tensor::new(
                std::sync::Arc::from(pos_s),
                grim_tensor::Shape::new(vec![1, 2]),
                grim_tensor::dtype::DType::F32,
                grim_tensor::dtype::QuantProvenance::default(),
                model.device().clone(),
            );
            let _ = model.forward(warm_sess.as_mut(), &warm_ids, &warm_pos, &[]);
        }
        // Warm a full-length prompt forward (M=64) so the first real prompt does
        // not cold-start the prefill route: rocBLAS f16 heuristics/Tensile objects,
        // dequant kernel module loads, F16 scratch hipMalloc, KV arena growth on
        // every layer, and (with GRIM_MTP=on) the first eager nextn draft. The
        // [1,2] warmup above only exercises the decode-GEMV lane and leaves all
        // of that inside the TTFT window.
        {
            const WARM_PREFILL_TOKENS: usize = 16;
            let ids: Vec<f32> = (0..WARM_PREFILL_TOKENS)
                .map(|i| ((i % 255) + 1) as f32)
                .collect();
            let poss: Vec<f32> = (0..WARM_PREFILL_TOKENS).map(|i| i as f32).collect();
            let shape = grim_tensor::Shape::new(vec![1, WARM_PREFILL_TOKENS]);
            if let (Ok(in_s), Ok(pos_s)) = (
                grim_backend_cpu::CpuDevice::new().from_cpu(
                    &ids,
                    &shape,
                    grim_tensor::dtype::DType::F32,
                ),
                grim_backend_cpu::CpuDevice::new().from_cpu(
                    &poss,
                    &shape,
                    grim_tensor::dtype::DType::F32,
                ),
            ) {
                let warm_ids = grim_tensor::Tensor::new(
                    std::sync::Arc::from(in_s),
                    shape.clone(),
                    grim_tensor::dtype::DType::F32,
                    grim_tensor::dtype::QuantProvenance::default(),
                    model.device().clone(),
                );
                let warm_pos = grim_tensor::Tensor::new(
                    std::sync::Arc::from(pos_s),
                    shape,
                    grim_tensor::dtype::DType::F32,
                    grim_tensor::dtype::QuantProvenance::default(),
                    model.device().clone(),
                );
                let _ = model.forward(warm_sess.as_mut(), &warm_ids, &warm_pos, &[]);
            }
        }
        #[cfg(feature = "rocm")]
        grim_backend_rocm::device::compute::kernel_infra::mark_prewarm_complete();
        // Pre-capture DecodeGraph(s) during load-time prewarm for short contexts with
        // ample VRAM; for long contexts (> 4096) or tight VRAM (< 4096 MiB free), defer
        // capture to decode step 1 so ~2.75 GiB of DecodeGraph arena/checkpoint scratch
        // does not collide with multi-chunk prefill activations on rocm:1.
        let prewarm_ctx = resolve_kv_cache_len();
        #[cfg(feature = "rocm")]
        let prewarm_min_free_mb = min_free_rocm_vram_mb();
        #[cfg(not(feature = "rocm"))]
        let prewarm_min_free_mb: Option<u64> = None;
        if should_prewarm_decode_graph(prewarm_ctx, prewarm_min_free_mb) {
            if let Some(spec) = model
                .as_any()
                .downcast_ref::<grim_speculative::SpeculativeCausalLm>()
            {
                let _ = spec.prewarm_m2_graph();
            }
            if let Some(gm) = resolve_graph_model(&*model) {
                if let Ok(mut g) = gm.get_or_create_decode_graph(prewarm_ctx, 1) {
                    if !g.is_captured {
                        let _ = gm.forward_capture(&mut g, 1);
                        let _ = gm.forward_capture(&mut g, 1);
                        if g.begin_capture().is_ok() {
                            let ok = gm.forward_capture(&mut g, 1).is_ok();
                            let _ = g.end_capture();
                            if ok {
                                g.buffers.current_pos = 0;
                                graph_just_captured = true;
                                *decode_graph.lock().unwrap_or_else(|e| e.into_inner()) = Some(g);
                            } else {
                                g.is_captured = false;
                            }
                        }
                    }
                }
            }
        } else {
            eprintln!(
                "[prewarm] deferring DecodeGraph capture to decode step 1 (kv_cap={prewarm_ctx}, min_free_vram_mb={:?})",
                prewarm_min_free_mb
            );
        }
    }

    // Determine vocab size — fall back to tokenizer vocab length if model
    // config type is unknown (GPT2, Gemma, DeepSeek, etc.)
    let vocab: usize = if let Some(cfg) = model.config().as_any().downcast_ref::<LlamaConfig>() {
        cfg.vocab_size as usize
    } else if let Some(cfg) = model
        .config()
        .as_any()
        .downcast_ref::<grim_models_mamba::MambaConfig>()
    {
        cfg.vocab_size as usize
    } else if let Some(cfg) = model.config().as_any().downcast_ref::<Lfm2Config>() {
        cfg.vocab_size as usize
    } else if let Some(tok) = &tokenizer {
        tok.tokens.len()
    } else {
        512
    };

    // Emit diffable JSON startup config banner
    emit_startup_config_banner(&*model, &device, tokens.len(), max_tokens);

    // Preflight context budget check: verify prompt + max_tokens + thinking budget against KV capacity
    let kv_cap_configured: usize = std::env::var("GRIM_KV_CACHE_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    if total_budget_needed > kv_cap_configured {
        eprintln!(
            "[preflight warning] Prompt ({}) + max_new ({}) + thinking_budget ({}) = {} tokens, \
             which exceeds configured GRIM_KV_CACHE_LEN ({}). Cache overflow will occur if generation does not terminate early.",
            tokens.len(),
            max_tokens,
            max_thinking,
            total_budget_needed,
            kv_cap_configured
        );
    }

    println!("Prompt: {prompt}");
    println!("Device: {device_name}");
    println!(
        "Sampling: temp={}, top_p={}, top_k={}, max_tokens={}, seed={}",
        temperature, top_p, top_k, max_tokens, seed
    );
    println!();
    use std::io::Write;
    std::io::stdout()
        .flush()
        .map_err(|e| grim_core::error::Error::Config(format!("stdout flush failed: {e}")))?;

    let mut session = SessionInner::new(model.device().clone());
    session.set_sampling_params(SamplingParams {
        temperature,
        top_p,
        top_k,
        repeat_penalty,
        ..SamplingParams::default()
    });

    // GRAVE Phase 0.2: teacher-forced perplexity scorer (`GRIM_SCORE_FILE`).
    // Scores a text file chunk-by-chunk with plain forward passes (no chat
    // template, no sampling) and prints the aggregate PPL. The SAME harness
    // later scores distilled GRAVE students, so quality gates compare like
    // with like. Cross-checked against llama.cpp logprobs at gate G0b.
    if let Ok(score_path) = std::env::var("GRIM_SCORE_FILE") {
        let Some(tok) = tokenizer.as_ref() else {
            return Err(grim_core::error::Error::Config(
                "GRIM_SCORE_FILE requires a tokenizer (GGUF path)".into(),
            ));
        };
        let text = std::fs::read_to_string(&score_path)
            .map_err(|e| grim_core::error::Error::Backend(format!("score file read: {e}")))?;
        let full = tok.encode(&text);
        // G3c: context-length sweep via GRIM_SCORE_CHUNK_LEN (default 1024,
        // the historical value). Measures PPL flatness vs context — the
        // GRAVE quality gate for the GDL swap's context-invariance claim.
        let chunk_len: usize = std::env::var("GRIM_SCORE_CHUNK_LEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&v| v >= 16 && v <= 32768)
            .unwrap_or_else(|| {
                if full.len() > 1 {
                    (full.len() - 1).min(1024)
                } else {
                    1024
                }
            });
        let decode_mode = matches!(
            std::env::var("GRIM_SCORE_DECODE_MODE").as_deref(),
            Ok("1" | "true" | "on")
        );
        let mut nll = 0.0f64;
        let mut n_target = 0usize;
        let mut chunks = 0usize;
        let mut start = 0usize;
        let score_start = std::time::Instant::now();

        let dump_nll_path = std::env::var("GRIM_DUMP_NLL_FILE").ok();
        let score_mtp_eval = std::env::var("GRIM_SCORE_MTP_EVAL").as_deref() == Ok("1");
        let mut mtp_steps = 0usize;
        let mut mtp_cum_hits = [0usize; 4];
        let mut mtp_pos_hits = [0usize; 4];
        let mut mtp_base_top1_hits = 0usize;
        let dump_logits_path = std::env::var("GRIM_DUMP_LOGITS_FILE").ok();
        let mut dump_logits_file = match &dump_logits_path {
            Some(p) => Some(
                std::fs::File::create(p).map_err(|e| {
                    grim_core::error::Error::Backend(format!("dump logits create: {e}"))
                })?,
            ),
            None => None,
        };
        let mut per_pos_nll: Vec<(usize, f64, u32)> = Vec::new();

        if decode_mode {
            let max_seq_eval = std::env::var("GRIM_SCORE_MAX_TOKENS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4096);
            let eval_total = full.len().saturating_sub(1);
            eprintln!(
                "[ppl-decode] Running M=1 step-by-step decode evaluation across {eval_total} tokens (chunked to {max_seq_eval})..."
            );

            let prefill_len = std::env::var("GRIM_SCORE_PREFILL_SEED")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(32);
            let mut chunk_start = 0;
            while chunk_start + prefill_len + 1 < full.len() {
                let chunk_end = (chunk_start + max_seq_eval).min(full.len().saturating_sub(1));
                if chunk_end <= chunk_start + prefill_len {
                    break;
                }
                let mut sess = SessionInner::new(model.device().clone());
                let pref_ids = &full[chunk_start..chunk_start + prefill_len];
                let in_pref = grim_tensor::Tensor::new(
                    std::sync::Arc::from(grim_backend_cpu::CpuDevice::new().from_cpu(
                        &pref_ids.iter().map(|&i| i as f32).collect::<Vec<f32>>(),
                        &grim_tensor::Shape::new(vec![1, prefill_len]),
                        grim_tensor::dtype::DType::F32,
                    )?),
                    grim_tensor::Shape::new(vec![1, prefill_len]),
                    grim_tensor::dtype::DType::F32,
                    grim_tensor::dtype::QuantProvenance::default(),
                    model.device().clone(),
                );
                let pos_pref = grim_tensor::Tensor::new(
                    std::sync::Arc::from(
                        grim_backend_cpu::CpuDevice::new().from_cpu(
                            &(0..prefill_len as u32)
                                .map(|i| i as f32)
                                .collect::<Vec<f32>>(),
                            &grim_tensor::Shape::new(vec![1, prefill_len]),
                            grim_tensor::dtype::DType::F32,
                        )?,
                    ),
                    grim_tensor::Shape::new(vec![1, prefill_len]),
                    grim_tensor::dtype::DType::F32,
                    grim_tensor::dtype::QuantProvenance::default(),
                    model.device().clone(),
                );
                let mut last_logits =
                    CausalLm::forward(&*model, &mut sess, &in_pref, &pos_pref, &[])?;

                let score_use_graph = std::env::var("GRIM_SCORE_USE_GRAPH").as_deref() == Ok("1");
                let mut tf_graph_seeded = false;
                if score_use_graph {
                    if let (Some(gm), Some(ref mut g)) = (resolve_graph_model(&*model), decode_graph.lock().unwrap_or_else(|e| e.into_inner()).as_mut()) {
                        let dev = grim_backend_rocm::RocmDevice::shared(0);
                        let srcs = gm.eager_kv_seed_sources(&sess, prefill_len as u32)?;
                        g.buffers.seed_kv_arena_from_eager(&dev, &srcs)?;
                        let conv_dev = gm.eager_conv_device_seed_sources(&sess)?;
                        if conv_dev.iter().any(|s| s.is_some()) {
                            g.buffers.seed_conv_rings_from_device(&dev, &conv_dev)?;
                        }
                        let kda_seeds = gm.eager_kda_seed_sources(&sess)?;
                        if !kda_seeds.is_empty() {
                            g.buffers.seed_kda_state_from_eager(&dev, &kda_seeds)?;
                        }
                        g.buffers.current_pos = prefill_len as u32;
                        tf_graph_seeded = true;
                        eprintln!("[score-graph] seeded DecodeGraph at pos={prefill_len}");
                    }
                }

                // KV4-RL (arXiv:2610.14448 Appendix B.5): 8 evenly spaced positions
                // round(j * (L - 1) / 7) for j = 0..7 across the forced continuation.
                let cont_len = (chunk_end - chunk_start).saturating_sub(prefill_len);
                let mut dump_positions: std::collections::HashSet<usize> =
                    std::collections::HashSet::new();
                if dump_logits_file.is_some() && cont_len > 0 {
                    for j in 0..8usize {
                        let rel = if cont_len == 1 {
                            0
                        } else {
                            ((j as f64) * ((cont_len - 1) as f64) / 7.0).round() as usize
                        };
                        dump_positions.insert(prefill_len + rel);
                    }
                }

                for local_pos in prefill_len..(chunk_end - chunk_start) {
                    let global_pos = chunk_start + local_pos;
                    let tgt = full[global_pos] as usize;
                    let lv = last_logits.to_vec_f32()?;
                    let last_start = lv.len().saturating_sub(vocab);
                    let row = &lv[last_start..];
                    if let Some(ref mut f) = dump_logits_file {
                        if dump_positions.contains(&local_pos) {
                            use std::io::Write;
                            let bytes = unsafe {
                                std::slice::from_raw_parts(
                                    row.as_ptr() as *const u8,
                                    row.len() * std::mem::size_of::<f32>(),
                                )
                            };
                            f.write_all(bytes).map_err(|e| {
                                grim_core::error::Error::Backend(format!("dump logits write: {e}"))
                            })?;
                        }
                    }
                    let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let logsumexp: f32 = row
                        .iter()
                        .map(|&x| ((x - max) as f64).exp() as f32)
                        .sum::<f32>()
                        .ln()
                        + max;
                    let tok_nll = -((row[tgt] - logsumexp) as f64);
                    nll += tok_nll;
                    n_target += 1;
                    if dump_nll_path.is_some() {
                        // argmax top-1 token
                        let mut best_tok = 0u32;
                        let mut best_val = f32::NEG_INFINITY;
                        for (idx, &val) in row.iter().enumerate() {
                            if val > best_val {
                                best_val = val;
                                best_tok = idx as u32;
                            }
                        }
                        per_pos_nll.push((global_pos, tok_nll, best_tok));
                    }

                    if score_mtp_eval {
                        if let Some(qwen) = model.as_any().downcast_ref::<grim_models_transformer::Qwen35>() {
                            let eval_depth = qwen.mtp_depth().min(4);
                            if eval_depth > 0 && global_pos + eval_depth < full.len() {
                                // Base trunk top-1 agreement with Ollama's actual next token
                                let mut best_tok = 0u32;
                                let mut best_val = f32::NEG_INFINITY;
                                for (idx, &val) in row.iter().enumerate() {
                                    if val > best_val {
                                        best_val = val;
                                        best_tok = idx as u32;
                                    }
                                }
                                if best_tok == full[global_pos] {
                                    mtp_base_top1_hits += 1;
                                }
                                if let Some(h_prev) = sess.get_last_hidden_state() {
                                    if let Ok((drafts, _, _)) = qwen.predict_nextn_draft(
                                        full[global_pos],
                                        &h_prev,
                                        (local_pos - 1) as u32,
                                        eval_depth,
                                    ) {
                                        mtp_steps += 1;
                                        let mut all_ok = true;
                                        for k in 0..drafts.len().min(4) {
                                            let hit = drafts[k] == full[global_pos + 1 + k];
                                            if hit {
                                                mtp_pos_hits[k] += 1;
                                            }
                                            all_ok = all_ok && hit;
                                            if all_ok {
                                                mtp_cum_hits[k] += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Step 1 token through M=1 decode
                    let next_token_val = full[global_pos];
                    if tf_graph_seeded {
                        if let (Some(gm), Some(ref mut g)) = (resolve_graph_model(&*model), decode_graph.lock().unwrap_or_else(|e| e.into_inner()).as_mut()) {
                            gm.forward_replay(g, next_token_val)?;
                            g.buffers.current_pos = g.buffers.current_pos.wrapping_add(1);
                            let logits_vec = grim_tensor::BackendStorage::to_cpu_vec_f32(
                                g.logits_device_storage(),
                            )?;
                            last_logits = grim_tensor::Tensor::new(
                                std::sync::Arc::from(grim_backend_cpu::CpuDevice::new().from_cpu(
                                    &logits_vec,
                                    &grim_tensor::Shape::new(vec![1, vocab]),
                                    grim_tensor::dtype::DType::F32,
                                )?),
                                grim_tensor::Shape::new(vec![1, vocab]),
                                grim_tensor::dtype::DType::F32,
                                grim_tensor::dtype::QuantProvenance::default(),
                                grim_tensor::Device::Cpu,
                            );
                            continue;
                        }
                    }
                    let in_tok = grim_tensor::Tensor::new(
                        std::sync::Arc::from(grim_backend_cpu::CpuDevice::new().from_cpu(
                            &[next_token_val as f32],
                            &grim_tensor::Shape::new(vec![1, 1]),
                            grim_tensor::dtype::DType::F32,
                        )?),
                        grim_tensor::Shape::new(vec![1, 1]),
                        grim_tensor::dtype::DType::F32,
                        grim_tensor::dtype::QuantProvenance::default(),
                        model.device().clone(),
                    );
                    let pos_tok = grim_tensor::Tensor::new(
                        std::sync::Arc::from(grim_backend_cpu::CpuDevice::new().from_cpu(
                            &[local_pos as f32],
                            &grim_tensor::Shape::new(vec![1, 1]),
                            grim_tensor::dtype::DType::F32,
                        )?),
                        grim_tensor::Shape::new(vec![1, 1]),
                        grim_tensor::dtype::DType::F32,
                        grim_tensor::dtype::QuantProvenance::default(),
                        model.device().clone(),
                    );
                    last_logits = CausalLm::forward(&*model, &mut sess, &in_tok, &pos_tok, &[])?;
                }
                chunks += 1;
                chunk_start += chunk_end - chunk_start;
            }
            if score_mtp_eval && mtp_steps > 0 {
                let b_rate = mtp_base_top1_hits as f64 / mtp_steps as f64;
                let cum_str: Vec<String> = mtp_cum_hits
                    .iter()
                    .map(|&h| format!("{:.3}", h as f64 / mtp_steps as f64))
                    .collect();
                let pos_str: Vec<String> = mtp_pos_hits
                    .iter()
                    .map(|&h| format!("{:.3}", h as f64 / mtp_steps as f64))
                    .collect();
                let mean_len = 1.0 + mtp_cum_hits.iter().sum::<usize>() as f64 / mtp_steps as f64;
                eprintln!(
                    "[mtp-tf-eval] steps={mtp_steps} base_top1={mtp_base_top1_hits}/{mtp_steps} ({b_rate:.3}) | cum_acc=({}) | pos_acc=({}) | mean_len={mean_len:.2}",
                    cum_str.join(", "),
                    pos_str.join(", ")
                );
            }
        } else {
            while start + chunk_len + 1 <= full.len() {
                let ids_c: Vec<u32> = full[start..start + chunk_len].to_vec();
                let targets: Vec<u32> = full[start + 1..start + chunk_len + 1].to_vec();
                let global_offset = start;
                start += chunk_len;
                let mut sess = SessionInner::new(model.device().clone());
                let seq = ids_c.len();
                let in_t = grim_tensor::Tensor::new(
                    std::sync::Arc::from(grim_backend_cpu::CpuDevice::new().from_cpu(
                        &ids_c.iter().map(|&i| i as f32).collect::<Vec<f32>>(),
                        &grim_tensor::Shape::new(vec![1, seq]),
                        grim_tensor::dtype::DType::F32,
                    )?),
                    grim_tensor::Shape::new(vec![1, seq]),
                    grim_tensor::dtype::DType::F32,
                    grim_tensor::dtype::QuantProvenance::default(),
                    model.device().clone(),
                );
                let pos_t = grim_tensor::Tensor::new(
                    std::sync::Arc::from(grim_backend_cpu::CpuDevice::new().from_cpu(
                        &(0..seq as u32).map(|i| i as f32).collect::<Vec<f32>>(),
                        &grim_tensor::Shape::new(vec![1, seq]),
                        grim_tensor::dtype::DType::F32,
                    )?),
                    grim_tensor::Shape::new(vec![1, seq]),
                    grim_tensor::dtype::DType::F32,
                    grim_tensor::dtype::QuantProvenance::default(),
                    model.device().clone(),
                );
                let logits = CausalLm::forward(&*model, &mut sess, &in_t, &pos_t, &[])?;
                let lv = logits.to_vec_f32()?;
                for t in 0..seq - 1 {
                    let row = &lv[t * vocab..(t + 1) * vocab];
                    let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let logsumexp: f32 = row
                        .iter()
                        .map(|&x| ((x - max) as f64).exp() as f32)
                        .sum::<f32>()
                        .ln()
                        + max;
                    let tgt = targets[t] as usize;
                    let tok_nll = -((row[tgt] - logsumexp) as f64);
                    nll += tok_nll;
                    n_target += 1;
                    if dump_nll_path.is_some() {
                        let mut best_tok = 0u32;
                        let mut best_val = f32::NEG_INFINITY;
                        for (idx, &val) in row.iter().enumerate() {
                            if val > best_val {
                                best_val = val;
                                best_tok = idx as u32;
                            }
                        }
                        // position of target token in full is global_offset + t + 1
                        per_pos_nll.push((global_offset + t + 1, tok_nll, best_tok));
                    }
                }
                chunks += 1;
            }
        }
        if let Some(path) = &dump_nll_path {
            use std::io::Write;
            if let Ok(mut f) = std::fs::File::create(path) {
                for (pos, nll_val, best_tok) in &per_pos_nll {
                    let _ = writeln!(f, "{pos}\t{nll_val:.6}\t{best_tok}");
                }
            }
        }
        let elapsed_s = score_start.elapsed().as_secs_f64();
        let ppl = (nll / n_target as f64).exp();
        let tps = if elapsed_s > 0.0 {
            n_target as f64 / elapsed_s
        } else {
            0.0
        };
        let model_size_bytes = std::fs::metadata(&model_path_str)
            .map(|m| m.len())
            .unwrap_or(0);
        let bw_str = if model_size_bytes > 0 && tps > 0.0 {
            format!(
                ", {:.1} GB/s bandwidth",
                (model_size_bytes as f64 * tps) / 1e9
            )
        } else {
            String::new()
        };
        println!(
            "[ppl] chunks={} scored_tokens={} ppl={:.4} ({:.1} tokens/sec{}, elapsed={:.2}s)",
            chunks, n_target, ppl, tps, bw_str, elapsed_s
        );
        return Ok(());
    }

    let mut generated = 0;
    // Absolute position of the next token fed to the model. Prefill consumes
    // `prefill_len` tokens so the first decode step runs at position
    // `prefill_len`. Every generated token needs its OWN position: RoPE at a
    // constant position gives each of them the same sinusoidal embedding as
    // prompt token 0, desynchronising Q from the KV history, which is what
    // makes the model emit confident nonsense. The interactive path has always
    // got this right via `total_tokens`; the one-shot path did not.
    let mut prefill_len: usize = 0;
    let mut history: Vec<u32> = Vec::new();
    let mut first_pass = true;
    let mut generated_tokens: Vec<u32> = Vec::new();

    // SPEED-ROC: decode-step tensors preallocated on first decode pass and
    // rewritten in place afterwards (write_f32_into) — no per-token device
    // allocs on the Rocm hot path.
    let mut decode_input: Option<grim_tensor::Tensor> = None;
    let mut decode_pos: Option<grim_tensor::Tensor> = None;

    // i-was-dumb-graph.md Phase 5: full-model graph state. Allocated once,
    // reused for stable addresses. `None` + `graph_failed` = eager fallback.
    let mut ctx_exhausted = false;
    // One-shot: the decode-only lane-weight prewarm was completed at model load.
    let mut prewarm_done = true;
    let mut graph_retry = grim_backend_rocm::graph_capture::GraphRetryPolicy::default_policy();
    let mut graph_fallback_step: Option<usize> = None;
    // Owns the one prefill tensor pair so the borrow lives across the step.
    let mut decode_prefill_cache: Vec<(grim_tensor::Tensor, grim_tensor::Tensor)> = Vec::new();

    // Generation loop
    let mut decode_total_us: u64 = 0;
    let mut decode_count: u64 = 0;
    let mut decode_steps: u64 = 0;
    let mut prefill_us: u64 = 0;
    grim_backend_rocm::reset_kernel_route_counters();
    let initial_launch_count = if let Device::Rocm(ord) = device {
        grim_backend_rocm::RocmDevice::new(ord).launch_count()
    } else {
        0
    };
    // GRIM_PHASE_TRACE=1: the phase-level wall-clock breakdown of the decode
    // window (experiment (c) of plans/PLAN-m1-decode-regime-experiments.md).
    //
    // The plan's open item was the ~12 s CONSTANT inside the 27B's reported
    // per-token number: a constant that size is a ONE-TIME cost landing
    // inside the averaged window, not per-token work, and until it is named
    // "606 ms/token" is an average over an unexplained constant. The
    // per-step (path, duration) list is what identifies it: a constant shows
    // up as a few steps that are orders of magnitude above the steady state.
    let phase_trace_on = std::env::var_os("GRIM_PHASE_TRACE").is_some();
    let phase_window_start = std::time::Instant::now();
    let mut phase_steps: Vec<(u64, &'static str)> = Vec::new();
    // res0-addendum (HybridAgents): a compute budget counted in FORWARD PASSES
    // (prefill + every decode step) rather than emitted tokens. A draft/verify
    // or any multi-forward primitive spends passes without emitting tokens, so
    // a token cap cannot bound compute; this can. GRIM_MAX_FORWARD_PASSES=N.
    let max_forward_passes: Option<usize> = std::env::var("GRIM_MAX_FORWARD_PASSES")
        .ok()
        .and_then(|v| v.parse().ok());
    let mut forward_passes = 0usize;

    // Track reasoning (<think> ... </think>) state:
    // If prompt ended with <think> or model emits it, do not count reasoning tokens
    // towards `max_tokens` (capped by max_reasoning_passes safety budget).
    let prompt_has_think = tokenizer.as_ref().map_or(false, |tok| {
        let decoded = tok.decode(&tokens);
        decoded.contains("<think>") && !decoded.contains("</think>")
    });
    let mut in_thinking = prompt_has_think;
    let max_thinking_passes: usize = std::env::var("GRIM_MAX_THINK_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    let mut thinking_passes = 0usize;

    // Small-M policy: resolve for this model's flavor (seed < toml < sidecar <
    // env) and keep it on the decode thread for the whole loop, so kernel
    // dispatch reads it. `None` (model reports no flavor) keeps today's
    // behavior. The guard is a thread-local push/pop; the CLI process exits
    // right after the loop, so a cross-thread drop cannot leak into anything.
    let _small_m_guard = match model.small_m_flavor() {
        Some(flavor) => {
            let dev0 = grim_backend_rocm::RocmDevice::shared(0);
            let gpu_target = dev0.gpu_target_str().to_string();
            let cache_dir = std::path::PathBuf::from(".autotune_cache");
            let sidecar = grim_core::small_m::SmallMSidecar::load(
                &grim_core::small_m::SmallMSidecar::path(&cache_dir, &gpu_target, flavor),
            )?;
            let policy = grim_core::small_m::resolve_layered(
                flavor,
                None,
                sidecar.as_ref(),
                |k| std::env::var(k).ok(),
            )?;
            let handle = std::sync::Arc::new(grim_core::small_m::SmallMPolicyCell::new(policy));
            dev0.install_small_m_policy(handle.clone());
            Some(grim_core::small_m::enter_small_m_policy(&handle))
        }
        None => None,
    };

    while generated < max_tokens {
        if let Some(budget) = max_forward_passes {
            if forward_passes >= budget {
                eprintln!(
                    "[grim] Forward-pass budget {budget} reached ({generated} tokens generated); stopping."
                );
                break;
            }
        }
        // Prefill on first pass to populate KV caches; decode one token at a time after.
        // HIGH-3: save first_pass before input_ids block mutates it to avoid wrong positions.
        let is_prefill = first_pass;
        let input_ids: Vec<f32> = if first_pass {
            first_pass = false;
            tokens.iter().map(|t| *t as f32).collect()
        } else if let Some(&last) = tokens.last() {
            vec![last as f32]
        } else {
            break;
        };

        // Host vecs: no transfer yet. Positions value matches old logic
        let n_hint = input_ids.len();
        let positions: Vec<f32> = if is_prefill {
            prefill_len = n_hint;
            (0..n_hint).map(|i| i as f32).collect()
        } else {
            // The ABSOLUTE position of the token being decoded, not its index
            // within this step — which is always 0 for a one-token step, and
            // was the bug. `generated` already counts the token sampled from
            // the prefill pass, so the token fed back for the first decode
            // step (the one after the last prompt token) must run at
            // `prefill_len + generated - 1`. Without the -1 the first decode
            // step runs at 6 after a 5-token prompt: RoPE desynchronises the
            // token from the KV slot it was written to by exactly one.
            vec![tokens.len().saturating_sub(1) as f32]
        };
        // SPEED-ROC: ROCm decode steps reuse preallocated [1]-shape tensors —
        // async in-place update, zero H2D allocs on the reuse path (old code
        // built + discarded two tensors per token). Non-Rocm: per-step build.
        let cached_tensors = if !is_prefill && matches!(device, Device::Rocm(_)) {
            if let (Some(din), Some(dpos)) = (&decode_input, &decode_pos) {
                // Update in place async on the active stream, ordered vs forward.
                if let Device::Rocm(ordinal) = &device {
                    let dev = grim_backend_rocm::RocmDevice::shared(*ordinal);
                    dev.write_f32_into_async(din.storage().as_ref(), &input_ids)?;
                    dev.write_f32_into_async(dpos.storage().as_ref(), &positions)?;
                }
                Some((din, dpos))
            } else {
                None
            }
        } else {
            None
        };

        let (input_tensor, positions_tensor) = if let Some((din, dpos)) = cached_tensors {
            (din, dpos)
        } else {
            // Build tensor from selected token(s). Prefill + first decode
            // step allocate; later ROCm steps never reach here.
            let n_tokens = input_ids.len();
            let shape = grim_tensor::Shape::new(vec![n_tokens]);
            let float_tokens = input_ids.clone();
            let input_tensor = build_tensor(&float_tokens, &shape, &device)?;

            // Forward pass with proper positions tensor (CRIT-1).
            let pos_shape = grim_tensor::Shape::new(vec![positions.len()]);
            let positions_tensor = build_tensor(&positions, &pos_shape, &device)?;
            if !is_prefill {
                decode_input = Some(input_tensor);
                decode_pos = Some(positions_tensor);
                // Both were assigned `Some` two lines above in this same block;
                // a None here is a logic bug, not bad input, so surface it as a
                // typed error instead of panicking.
                let din = decode_input.as_ref().ok_or_else(|| {
                    Error::Backend("decode input tensor missing after assignment".into())
                })?;
                let dpos = decode_pos.as_ref().ok_or_else(|| {
                    Error::Backend("decode position tensor missing after assignment".into())
                })?;
                (din, dpos)
            } else {
                // Prefill temps: leak via small Vec to keep borrow simple.
                // One alloc on prefill only, never on decode.
                decode_prefill_cache.push((input_tensor, positions_tensor));
                // Pushed one element on the line above, so `last` cannot be
                // None; a logic bug surfaces as a typed error, not a panic.
                let (i, p) = decode_prefill_cache.last().ok_or_else(|| {
                    Error::Backend("prefill cache empty after push".into())
                })?;
                (i, p)
            }
        };

        let step_start = std::time::Instant::now();
        // Phase 5 trigger: LFM2 decode steps try single-launch replay first.
        // Capture step + any miss fall through to eager (spec §Fallback).
        // B1: repeat penalty now applies on-device (pre-pass kernel), so the
        // GPU sampler stays eligible on penalty-active steps. `Err` inside
        // still falls back to the CPU sampler per call site below.
        let allow_gpu_sample =
            std::env::var("GRIM_CPU_SAMPLER").is_err() && matches!(device, Device::Rocm(_));

        if ctx_exhausted {
            eprintln!("[grim] context window exhausted; stopping generation.");
            break;
        }

        let graph_hit = if !is_prefill {
            let tid = tokens.last().copied().unwrap_or(0);
            try_graph_decode_step(
                &*model,
                &device,
                tid,
                vocab,
                &decode_graph,
                &mut graph_retry,
                &mut graph_fallback_step,
                &sampling_params,
                seed,
                generated,
                allow_gpu_sample,
                &history,
                Some(&mut session as &mut dyn grim_core::session::SessionT),
                // Fix off-by-one: `tokens` contains the prompt plus the unscheduled token
                // being decoded in this step. The eager cache only contains tokens forwarded
                // so far (`tokens.len() - 1`). Passing `tokens.len()` read unwritten tail rows!
                tokens.len().saturating_sub(1) as u32,
                &mut ctx_exhausted,
                &mut graph_just_captured,
            )
        } else {
            None
        };
        // GRIM_TOKEN_TRACE: which path served this step. Resolved HERE, before
        // `graph_hit` is partially moved by the sampling match below.
        let graph_path = match &graph_hit {
            Some(GraphDecodeResult::Sampled(_)) => "graph-sample",
            Some(GraphDecodeResult::Logits(_)) => "graph-logits",
            Some(GraphDecodeResult::Emitted(_)) => "graph-emitted",
            None => "eager",
        };

        // EAGER-PROBE (GRIM_EAGER_PROBE=1 + GRIM_LAYERS_DUMP_DIR):
        // side-by-side reference on EVERY successful replay. Runs the SAME
        // token through the eager session at the SAME absolute position the
        // replay just consumed; qwen35's dump branch writes
        // `grim_lres_dec_<l>.bin`, copied here into `<dir>/e<step>/` so it can
        // be diffed against the replay probe's `<dir>/g<step>/` same-step pair.
        // The first diverging layer pair localizes the offending component.
        if graph_hit.is_some() && std::env::var_os("GRIM_EAGER_PROBE").is_some() {
            let pos = tokens.len().saturating_sub(1);
            let tid = tokens.last().copied().unwrap_or(0);
            // GRIM_EAGER_PROBE_FRESH=1: run the reference on a brand-new
            // session (zero recurrent state, empty KV) instead of the live
            // one. If the replay's layer outputs then MATCH this fresh run,
            // the graph is effectively running with unseeded state.
            let fresh_mode = std::env::var_os("GRIM_EAGER_PROBE_FRESH").is_some();
            let mut fresh_session = model.new_session();
            let live_ptr: *mut dyn grim_core::session::SessionT = &mut session;
            let sess: &mut dyn grim_core::session::SessionT = if fresh_mode {
                fresh_session.as_mut()
            } else {
                // SAFETY: `live_ptr` derives from `session`, which outlives
                // this block; no other use of `session` overlaps it.
                unsafe { &mut *live_ptr }
            };
            eprintln!(
                "[eager-probe] reference forward tok={tid} pos={pos} fresh={fresh_mode}"
            );
            let shape = grim_tensor::Shape::new(vec![1]);
            let in_t = build_tensor(&[tid as f32], &shape, &device)?;
            let pos_t = build_tensor(&[pos as f32], &shape, &device)?;
            let logits = CausalLm::forward(&*model, sess, &in_t, &pos_t, &[])?;
            forward_passes += 1;
            if let Ok(base) = std::env::var("GRIM_LAYERS_DUMP_DIR") {
                if !base.is_empty() {
                    let dir = format!("{base}/e{generated}");
                    let _ = std::fs::create_dir_all(&dir);
                    let tag = if fresh_mode { "eager_fresh" } else { "eager" };
                    let _ = std::fs::copy(
                        format!("{base}/grim_emb_dec.bin"),
                        format!("{dir}/{tag}_emb.bin"),
                    );
                    // Copy every dump file that exists (layer count varies by
                    // model); missing files just don't copy.
                    for l in 0..128usize {
                        let _ = std::fs::copy(
                            format!("{base}/grim_lres_dec_{l:02}.bin"),
                            format!("{dir}/{tag}_lres_{l:02}.bin"),
                        );
                    }
                    // KDA intermediates (written by qwen35.rs into the base
                    // dir, overwritten per forward) — snapshot them per step.
                    for f in [
                        "eager_xnormed.bin",
                        "eager_xnormed_t.bin",
                        "eager_qkv.bin",
                        "eager_alpha.bin",
                        "eager_beta.bin",
                        "eager_z.bin",
                        "eager_conv_dev_l0.bin",
                        "eager_kda_dev_l0.bin",
                    ] {
                        let _ = std::fs::copy(format!("{base}/{f}"), format!("{dir}/{f}"));
                    }
                }
            }
            if let Ok(flat) = logits.to_vec_f32() {
                let mut idx: Vec<u32> = (0..flat.len() as u32).collect();
                idx.sort_by(|&a, &b| flat[b as usize].total_cmp(&flat[a as usize]));
                let top: Vec<String> = idx[..5]
                    .iter()
                    .map(|&i| format!("{i}:{:.4}", flat[i as usize]))
                    .collect();
                eprintln!("[eager-probe] top5=[{}] argmax={}", top.join(", "), idx[0]);
            }
        }

        // GRIM_DEBUG_STEP_TIMING=1: one line per step with which path served it.
        // The run's reported average is dominated by one-time costs (lane
        // conversions, warmup, capture) unless you can see the distribution —
        // a 9B run reported "355 ms/token" whose steady-state replays were
        // 35 ms and whose first steps were 345 ms eager (rocprof /tmp/rp9e).
        macro_rules! step_timing {
            ($us:expr, $path:expr) => {
                if std::env::var_os("GRIM_DEBUG_STEP_TIMING").is_some() {
                    eprintln!(
                        "[step-timing] step={} path={} {:.2} ms",
                        generated,
                        $path,
                        $us as f64 / 1000.0
                    );
                }
            };
        }
        let emitted_toks: Vec<u32> = match graph_hit {
            Some(GraphDecodeResult::Sampled(tok)) => {
                forward_passes += 1;
                let step_us = step_start.elapsed().as_micros() as u64;
                decode_total_us += step_us;
                decode_count += 1;
                decode_steps += 1;
                if phase_trace_on {
                    phase_steps.push((step_us, "graph-sampled"));
                }
                step_timing!(step_us, "graph-sampled");
                vec![tok]
            }
            Some(GraphDecodeResult::Logits(logits)) => {
                forward_passes += 1;
                let step_us = step_start.elapsed().as_micros() as u64;
                decode_total_us += step_us;
                decode_count += 1;
                decode_steps += 1;
                if phase_trace_on {
                    phase_steps.push((step_us, "graph-logits"));
                }
                step_timing!(step_us, "graph-logits");
                let logits_vec = logits.to_vec_f32()?;
                let last_start = logits_vec.len().saturating_sub(vocab);
                let last_logits = &logits_vec[last_start..];
                let last_shape = grim_tensor::Shape::new(vec![vocab]);
                let last_logits_tensor = grim_tensor::Tensor::new(
                    std::sync::Arc::from(grim_backend_cpu::CpuDevice::new().from_cpu(
                        last_logits,
                        &last_shape,
                        grim_tensor::dtype::DType::F32,
                    )?),
                    last_shape,
                    grim_tensor::dtype::DType::F32,
                    grim_tensor::dtype::QuantProvenance::default(),
                    grim_tensor::Device::Cpu,
                );
                vec![sampler.sample(&last_logits_tensor, &history)?]
            }
            Some(GraphDecodeResult::Emitted(toks)) => {
                forward_passes += 1;
                let step_us = step_start.elapsed().as_micros() as u64;
                decode_total_us += step_us;
                decode_count += toks.len() as u64;
                decode_steps += 1;
                step_timing!(step_us, "graph-emitted");
                toks
            }
            None => {
                let gm_ref = resolve_graph_model(&*model);
                // Hoisted above prewarm so pre-captured graph is reused on first decode step.
    let prewarm_opt_out = matches!(
                    std::env::var("GRIM_PREWARM").as_deref(),
                    Ok("0" | "false" | "off")
                );
                let want_prewarm =
                    is_prefill && !prewarm_done && gm_ref.is_some() && !prewarm_opt_out;
                if is_prefill {
                    grim_backend_rocm::set_prefill_in_flight(true);
                    prewarm_done = true;
                }
                if std::env::var_os("GRIM_MGPU_SYNC").is_some() {
                    if let Ok(devs) = grim_backend_rocm::RocmDevice::probe() {
                        for d in &devs {
                            d.synchronize();
                        }
                    }
                }
                let logits = if want_prewarm {
                    std::thread::scope(|scope| {
                        let handle = scope.spawn(|| {
                            let t0 = std::time::Instant::now();
                            let r = gm_ref.map(|gm| gm.prewarm_lane_weights());
                            if std::env::var("GRIM_PREWARM_TRACE").is_ok() {
                                eprintln!(
                                    "[prewarm-trace] lane weights {:?} ok={:?}",
                                    t0.elapsed(),
                                    r.map(|x| x.is_ok())
                                );
                            }
                        });
                        let out = CausalLm::forward(
                            &*model,
                            &mut session,
                            input_tensor,
                            positions_tensor,
                            &[],
                        );
                        forward_passes += 1;
                        let _ = handle.join();
                        out
                    })?
                } else if is_prefill
                    && input_ids.len() > compute_auto_chunk_size(tokens.len(), max_tokens)
                {
                    let total_prompt = input_ids.len();
                    let max_chunk = compute_auto_chunk_size(tokens.len(), max_tokens);
                    let n_chunks = (total_prompt + max_chunk - 1) / max_chunk;
                    let mut chunk_start = 0;
                    let mut rem_tokens_count = total_prompt;
                    let mut rem_chunks = n_chunks;
                    let mut final_out = None;
                    while chunk_start < total_prompt {
                        let chunk_sz = (rem_tokens_count + rem_chunks - 1) / rem_chunks;
                        let chunk_end = (chunk_start + chunk_sz).min(total_prompt);
                        let is_last = chunk_end == total_prompt;
                        session.set_skip_output_projection(!is_last);
                        let sub_input: Vec<f32> = input_ids[chunk_start..chunk_end].to_vec();
                        let sub_pos: Vec<f32> =
                            (chunk_start..chunk_end).map(|i| i as f32).collect();
                        let sub_in_shape = grim_tensor::Shape::new(vec![sub_input.len()]);
                        let sub_in_tensor = build_tensor(&sub_input, &sub_in_shape, &device)?;
                        let sub_pos_shape = grim_tensor::Shape::new(vec![sub_pos.len()]);
                        let sub_pos_tensor = build_tensor(&sub_pos, &sub_pos_shape, &device)?;
                        let out = CausalLm::forward(
                            &*model,
                            &mut session,
                            &sub_in_tensor,
                            &sub_pos_tensor,
                            &[],
                        )?;
                        forward_passes += 1;
                        if is_last {
                            final_out = Some(out);
                        }
                        chunk_start = chunk_end;
                        rem_tokens_count = rem_tokens_count.saturating_sub(chunk_sz);
                        rem_chunks = rem_chunks.saturating_sub(1);
                    }
                    final_out.expect("at least one chunk was processed")
                } else {
                    let out = CausalLm::forward(
                        &*model,
                        &mut session,
                        input_tensor,
                        positions_tensor,
                        &[],
                    )?;
                    forward_passes += 1;
                    out
                };
                if is_prefill {
                    grim_backend_rocm::set_prefill_in_flight(false);
                    // Probe (GRIM_M2_ARENA_DUMP): layer-3 K arena straight after
                    // prefill, before any draft step or graph creation, so a
                    // row-1 difference can be attributed to prefill vs draft.
                    if std::env::var_os("GRIM_M2_ARENA_DUMP").is_some() {
                        if let (Some(gm), Ok(dir)) = (
                            gm_ref.or_else(|| resolve_graph_model_inner(&*model, true)),
                            std::env::var("GRIM_M2_LAYER_DUMP"),
                        ) {
                            let valid = session.current_pos() as u32;
                            match gm.eager_kv_seed_sources(&session, valid) {
                                Ok(srcs) => {
                                    if let Some(Some(s)) = srcs.get(3) {
                                        let ord = match device {
                                            Device::Rocm(o) => o,
                                            _ => 0,
                                        };
                                        let _gd = grim_backend_rocm::device::util::DeviceGuard::set(
                                            ord as i32,
                                        );
                                        let n = 64 * 1024;
                                        let mut host = vec![0u8; n];
                                        unsafe {
                                            let _ = grim_backend_rocm::hipMemcpy(
                                                host.as_mut_ptr() as *mut std::ffi::c_void,
                                                s.k_dev as *const std::ffi::c_void,
                                                n,
                                                grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                                            );
                                        }
                                        let _ = std::fs::create_dir_all(&dir);
                                        let _ = std::fs::write(
                                            format!("{dir}/prefill_arena_k3.bin"),
                                            &host,
                                        );
                                    }
                                }
                                Err(e) => eprintln!("[prefill-probe] seed sources: {e}"),
                            }
                        }
                    }
                }
                let step_us = step_start.elapsed().as_micros() as u64;
                let emitted = session.last_accepted_tokens().max(1);
                if !is_prefill {
                    decode_total_us += step_us;
                    decode_count += emitted as u64;
                    decode_steps += 1;
                    if phase_trace_on {
                        phase_steps.push((step_us, "eager"));
                    }
                    step_timing!(step_us, "eager");
                } else {
                    let first_prefill = prefill_us == 0;
                    prefill_us = step_us;
                    if grim_models_transformer::qwen4exp_baseline_probe::flash_profile_enabled() {
                        if first_prefill {
                            eprintln!(
                                "[flash-profile:prefill]\n{}",
                                grim_models_transformer::qwen4exp_baseline_probe::format_profile_report()
                            );
                        }
                        // Decode-only attribution: drop prefill (and any capture) time.
                        grim_models_transformer::qwen4exp_baseline_probe::reset_profile();
                    }
                    if phase_trace_on {
                        phase_steps.push((step_us, "prefill"));
                    }
                    step_timing!(step_us, "prefill");
                }

                // M3/native-MTP: wrapper may return [emitted, vocab] logits and set
                // session.last_accepted_tokens(); sample each emitted row in order.
                let dims = logits.shape().dims();
                let rows = if dims.len() == 2 { dims[0] } else { 1 };
                let use_multi = !is_prefill && emitted > 1 && rows >= emitted && (logits.shape().elem_count() % vocab == 0);

                // Eager M=1 logits dump (absolute-position naming matching the graph path).
                if !is_prefill && !use_multi && std::env::var("GRIM_DECODE_GRAPH").as_deref() == Ok("0") {
                    if let Ok(prefix) = std::env::var("GRIM_MTP_LOGITS_PREFIX") {
                        if let Ok(flat) = logits.to_vec_f32() {
                            if flat.len() >= vocab {
                                let pos = session.current_pos().saturating_sub(1);
                                let path = format!("{prefix}.p{pos:06}.r0.bin");
                                if let Ok(mut f) = std::fs::File::create(&path) {
                                    use std::io::Write as _;
                                    for x in &flat[flat.len() - vocab..] {
                                        let _ = f.write_all(&x.to_le_bytes());
                                    }
                                }
                            }
                        }
                    }
                }

                if logprobs > 0 {
                    let logits_vec = logits.to_vec_f32()?;
                    // For the multi-row (verify) path, report ROW 0 (the committed
                    // base) so per-step top-2 gaps are available for every decode.
                    let last_start = if use_multi { 0 } else { logits_vec.len().saturating_sub(vocab) };
                    let last = &logits_vec[last_start..last_start + vocab];
                    let mx = last.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sumexp: f64 = last.iter().map(|&v| ((v - mx) as f64).exp()).sum();
                    let lse = mx as f64 + sumexp.ln();
                    let mut idx: Vec<u32> = (0..vocab as u32).collect();
                    idx.sort_by(|&a, &b| last[b as usize].total_cmp(&last[a as usize]));
                    idx.truncate(logprobs);
                    let parts: Vec<String> = idx
                        .iter()
                        .map(|&i| {
                            let text = tokenizer
                                .as_ref()
                                .map(|t| t.decode(&[i]))
                                .unwrap_or_default();
                            format!(
                                "{{\"token\": {:?}, \"id\": {}, \"logprob\": {:.6}}}",
                                text,
                                i,
                                last[i as usize] as f64 - lse
                            )
                        })
                        .collect();
                    eprintln!(
                        "[logprobs] step={} top{}: [{}]",
                        generated,
                        logprobs,
                        parts.join(", ")
                    );
                }

                let verified_forced =
                    consume_verified_emitted_tokens(is_prefill, emitted, session.emitted_token_ids());
                let sampled_toks = if let Some(forced) = verified_forced {
                    // A stochastic speculative verify already performed rejection
                    // sampling: its emitted ids (accepted drafts + residual/bonus,
                    // including the single residual token when emitted == 1) are
                    // the only lossless tokens to output. Re-sampling the base
                    // row would re-roll accepted drafts or lose the residual.
                    forced
                } else if use_multi {
                    // Multi-row emission (native MTP greedy). Sample per-row on CPU to preserve
                    // per-token history/repeat-penalty semantics.
                    let logits_vec = logits.to_vec_f32()?;
                    let mut toks = Vec::with_capacity(emitted);
                    let mut hist = history.clone();
                    for r in 0..emitted {
                        let start = r * vocab;
                        let end = start + vocab;
                        if end > logits_vec.len() { break; }
                        let row = &logits_vec[start..end];
                        let row_shape = grim_tensor::Shape::new(vec![vocab]);
                        let row_tensor = grim_tensor::Tensor::new(
                            std::sync::Arc::from(grim_backend_cpu::CpuDevice::new().from_cpu(
                                row,
                                &row_shape,
                                grim_tensor::dtype::DType::F32,
                            )?),
                            row_shape,
                            grim_tensor::dtype::DType::F32,
                            grim_tensor::dtype::QuantProvenance::default(),
                            grim_tensor::Device::Cpu,
                        );
                        let tok = sampler.sample(&row_tensor, &hist)?;
                        hist.push(tok);
                        toks.push(tok);
                    }
                    if toks.is_empty() { vec![0u32] } else { toks }
                } else {
                    // Single-row decode/prefill sampling (existing path).
                    let gpu_sample_ok = logits.shape().elem_count() == vocab
                        && std::env::var("GRIM_CPU_SAMPLER").is_err()
                        && matches!(device, Device::Rocm(_));

                    let device_token: Option<u32> = if gpu_sample_ok {
                        let logits_device =
                            Device::Rocm(logits.storage().as_ref().device_ordinal() as usize);
                        sample_on_rocm(
                            &logits_device,
                            &logits,
                            vocab,
                            &sampling_params,
                            seed,
                            generated,
                            &history,
                        )
                        .ok()
                    } else {
                        None
                    };
                    let cpu_sample = || -> Result<u32> {
                        let logits_vec = logits.to_vec_f32()?;
                        let last_start = logits_vec.len().saturating_sub(vocab);
                        let last_logits = &logits_vec[last_start..];
                        if std::env::var_os("GRIM_DEBUG_TOPLOGITS").is_some() {
                            if let Ok(path) = std::env::var("GRIM_DEBUG_LOGITS_PATH") {
                                use std::io::Write as _;
                                // Dump EVERY row, keyed by step and row: the
                                // MTP bonus row is row 1, and the last-row
                                // dump could not see it.
                                let rows = if logits.shape().dims().len() == 2 {
                                    logits.shape().dims()[0]
                                } else {
                                    1
                                };
                                let all = logits.to_vec_f32()?;
                                let vw = vocab.max(1);
                                for r in 0..rows {
                                    let row = &all[r * vw..(r + 1) * vw];
                                    let rp = format!("{path}.s{generated}.r{r}.bin");
                                    if let Ok(mut f) = std::fs::File::create(&rp) {
                                        for v in row {
                                            let _ = f.write_all(&v.to_le_bytes());
                                        }
                                    }
                                }
                                eprintln!(
                                    "[toplogits] dumped {rows} rows x {vw} to {path}.s{generated}.r*.bin"
                                );
                            }
                            let mut idx: Vec<u32> = (0..vocab as u32).collect();
                            idx.sort_by(|&a, &b| {
                                last_logits[b as usize].total_cmp(&last_logits[a as usize])
                            });
                            eprintln!(
                                "[toplogits] step={} top5: {:?}",
                                generated,
                                idx[..5]
                                    .iter()
                                    .map(|&i| (
                                        i,
                                        (last_logits[i as usize] * 10_000.0).round() / 10_000.0
                                    ))
                                    .collect::<Vec<_>>()
                            );
                        }
                        let last_shape = grim_tensor::Shape::new(vec![vocab]);
                        let last_logits_tensor = grim_tensor::Tensor::new(
                            std::sync::Arc::from(grim_backend_cpu::CpuDevice::new().from_cpu(
                                last_logits,
                                &last_shape,
                                grim_tensor::dtype::DType::F32,
                            )?),
                            last_shape,
                            grim_tensor::dtype::DType::F32,
                            grim_tensor::dtype::QuantProvenance::default(),
                            grim_tensor::Device::Cpu,
                        );
                        Ok(sampler.sample(&last_logits_tensor, &history)?)
                    };
                    vec![match device_token {
                        Some(tok) => tok,
                        None => cpu_sample()?,
                    }]
                }
                ;

                // Near-tie forensics (E1 identity gate): with GRIM_DUMP_TOP2=<path>,
                // append one line per decode step: the emitted ids plus the top1/top2
                // logits of the row each token was sampled from. The D2H readback runs
                // only when the env is set, so benches never pay for it.
                if let Ok(top2_path) = std::env::var("GRIM_DUMP_TOP2") {
                    if let Ok(all) = logits.to_vec_f32() {
                        let vw = vocab.max(1);
                        let lrows = (all.len() / vw).max(1);
                        let mut line = format!("s{generated}:");
                        for (r, t) in sampled_toks.iter().enumerate() {
                            let row_sel = if use_multi { r } else { lrows - 1 };
                            let row = &all[row_sel.min(lrows - 1) * vw..][..vw];
                            let mut top1 = f32::NEG_INFINITY;
                            let mut top2 = f32::NEG_INFINITY;
                            for &v in row {
                                if v > top1 {
                                    top2 = top1;
                                    top1 = v;
                                } else if v > top2 {
                                    top2 = v;
                                }
                            }
                            line.push_str(&format!("{t},{top1:.6},{top2:.6};"));
                        }
                        if let Ok(mut f) = std::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(&top2_path)
                        {
                            use std::io::Write as _;
                            let _ = writeln!(f, "{line}");
                        }
                    }
                }
                sampled_toks
            }
        };

        // Accumulate and apply per-token stop/thinking rules. M3/native-MTP may emit multiple
        // tokens in one step; process them in order and truncate the block on stop/EOS.
        // Cap the block at the remaining `--max-tokens` budget: a 3-token MTP
        // commit with 2 tokens left previously overshot by one token, changing
        // the greedy response vs plain M=1 decode.
        let emitted_toks: Vec<u32> = emitted_toks
            .into_iter()
            .take(max_tokens.saturating_sub(generated))
            .collect();
        let mut stop_generation = false;
        for next_token in emitted_toks {
            generated_tokens.push(next_token);
            if std::env::var_os("GRIM_TOKEN_TRACE").is_some() {
                // `kv=` joins the trace so an MTP-on vs MTP-off run can be
                // aligned on BOTH the emitted token and the KV length at that
                // step: a token that differs while the lengths agree points at
                // numerics/state, whereas length drift at the divergence step
                // points at the tentative/commit accounting in the spec loop.
                let kv_len = session
                    .kv_mut()
                    .map(|k| grim_core::kv_cache::KvCache::len(k))
                    .unwrap_or(0);
                eprintln!(
                    "[token-trace] gen={generated} tok={next_token} path={graph_path} kv={kv_len}"
                );
            }

            tokens.push(next_token);
            history.push(next_token);
            session.push_generated(next_token);
            session.set_last_sampled_token(Some(next_token));

            // Check if thinking concluded or began
            if let Some(tok) = &tokenizer {
                let piece = tok.decode(&[next_token]);
                if in_thinking {
                    thinking_passes += 1;
                    if piece.contains("</think>")
                        || tok.decode(&generated_tokens).contains("</think>")
                    {
                        in_thinking = false;
                    } else if thinking_passes >= max_thinking_passes {
                        eprintln!(
                            "[grim] Reached max thinking token limit ({max_thinking_passes}); ending think phase."
                        );
                        in_thinking = false;
                    }
                } else if piece.contains("<think>") {
                    in_thinking = true;
                    thinking_passes += 1;
                } else {
                    generated += 1;
                }
            } else {
                generated += 1;
            }

            // Check for EOS or ChatML stop tokens, respecting min_tokens budget.
            if let Some(tok) = &tokenizer {
                let stop_tokens: Vec<u32> = vec![
                    tok.token_to_id.get("<|im_end|>").copied(),
                    tok.token_to_id.get("<|endoftext|>").copied(),
                    tok.token_to_id.get("</s>").copied(),
                    // the tokenizer's authoritative EOS may differ from the
                    // hardcoded ChatML trio above (e.g. Inkling's
                    // `<|content_model_end_sampling|>`)
                    tok.eos_token_id,
                ]
                .into_iter()
                .flatten()
                .collect();

                if grim_core::sampler::should_stop(
                    next_token,
                    generated as u32,
                    min_tokens,
                    tok.eos_token_id,
                    &stop_tokens,
                ) {
                    generated_tokens.pop();
                    eprintln!("[grim] EOS token {} reached, stopping generation.", next_token);
                    stop_generation = true;
                    break;
                }
            }
        }
        if stop_generation {
            break;
        }
    }

    // Decode all tokens together for correct BPE boundary handling.
    if let Some(tok) = &tokenizer {
        if let Ok(dump_path) = std::env::var("GRIM_DUMP_GEN_TOKENS") {
            let line = generated_tokens
                .iter()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let _ = std::fs::write(&dump_path, format!("{line}\n"));
        }
        let text = tok.decode(&generated_tokens);
        if prompt_has_think {
            if let Some((thinking, response)) = text.split_once("</think>") {
                println!("[Thinking]\n{}\n\n[Response]\n{}", thinking.trim(), response.trim());
            } else {
                println!("[Thinking]\n{}\n\n[Response]\n(none — reached max thinking token limit)", text.trim());
            }
        } else if let Some(start) = text.find("<think>") {
            let after_start = &text[start + "<think>".len()..];
            if let Some((thinking, response)) = after_start.split_once("</think>") {
                let prefix = text[..start].trim();
                if !prefix.is_empty() {
                    println!("{}", prefix);
                }
                println!("[Thinking]\n{}\n\n[Response]\n{}", thinking.trim(), response.trim());
            } else {
                println!("[Thinking]\n{}", after_start.trim());
            }
        } else {
            println!("[Response]\n{}", text.trim());
        }
        std::io::stdout()
            .flush()
            .map_err(|e| grim_core::error::Error::Config(format!("stdout flush failed: {e}")))?;
    } else {
        for t in &generated_tokens {
            print!("{} ", t);
        }
        std::io::stdout()
            .flush()
            .map_err(|e| grim_core::error::Error::Config(format!("stdout flush failed: {e}")))?;
    }

    // GRIM_MTP_DRAFT_CHAIN teardown safety.
    if let Some(spec) = model.as_any().downcast_ref::<grim_speculative::SpeculativeCausalLm>() {
        spec.drain_chained_draft();
    }

    println!("\n[grim] Done. Generated {} tokens.", generated);
    if prefill_us > 0 {
        eprintln!(
            "[grim] Time to first token (TTFT): {:.2} ms (prefill tokens: {})",
            prefill_us as f64 / 1000.0,
            prefill_len
        );
    }
    if decode_count > 0 {
        let avg_us = decode_total_us / decode_count;
        let tps = 1_000_000.0 / avg_us as f64;
        let model_size_bytes = std::fs::metadata(&model_path_str)
            .map(|m| m.len())
            .unwrap_or(0);
        let bw_str = if model_size_bytes > 0 {
            let gb_s = (model_size_bytes as f64 * tps) / 1e9;
            format!(", {:.1} GB/s achieved GEMV bandwidth", gb_s)
        } else {
            String::new()
        };
        let steps = decode_steps.max(1);
        let tok_per_step = decode_count as f64 / steps as f64;
        let ms_per_step = (decode_total_us as f64 / steps as f64) / 1000.0;
        eprintln!(
            "[grim] Decode: {:.2} ms/token avg ({} tokens, {} steps, {:.2} tok/step, {:.2} ms/step, {:.1} tokens/sec{})",
            avg_us as f64 / 1000.0,
            decode_count,
            steps,
            tok_per_step,
            ms_per_step,
            tps,
            bw_str
        );
        if mtp_mode != "off" {
            let depth: f64 = if std::env::var_os("GRIM_MTP_DEPTH").is_some() {
                std::env::var("GRIM_MTP_DEPTH")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1.0)
            } else if draft_model.is_some() {
                grim_speculative::speculative_wrapper::dflash2_graph_m_cap()
                    .saturating_sub(1)
                    .max(1) as f64
            } else {
                1.0
            };
            let accepted_per_step = (tok_per_step - 1.0).max(0.0);
            let accept_rate = accepted_per_step / depth;
            eprintln!(
                "[grim] MTP accept rate: {:.1}% (accepted/step={:.2}, max_depth={}, tok/step={:.2})",
                accept_rate * 100.0,
                accepted_per_step,
                depth as usize,
                tok_per_step
            );
        }
    }
    if grim_models_transformer::qwen4exp_baseline_probe::flash_profile_enabled() {
        eprintln!(
            "[flash-profile]\n{}",
            grim_models_transformer::qwen4exp_baseline_probe::format_profile_report()
        );
        let q81 = grim_models_transformer::qwen4exp_flash_next::format_q81_site_report();
        if !q81.is_empty() {
            eprintln!("[q81-sites]\n{q81}");
        }
    }
    let final_launches = if let Device::Rocm(ord) = device {
        grim_backend_rocm::RocmDevice::new(ord)
            .launch_count()
            .saturating_sub(initial_launch_count)
    } else {
        0
    };
    eprintln!("[grim] Total GPU kernel launches: {}", final_launches);
    let routes = grim_backend_rocm::kernel_route_snapshot();
    if !routes.is_empty() {
        eprintln!("[grim] Top kernel launches by entry:");
        let mut sorted_routes = routes;
        sorted_routes.sort_by(|a, b| b.1.cmp(&a.1));
        for (name, count) in sorted_routes.iter().take(10) {
            eprintln!("  - {:<40}: {}", name, count);
        }
    }
    // GRIM_KERNEL_TIMES=1: cumulative device time per kernel (HIP events).
    // Only meaningful on the eager path — event timing breaks graph capture.
    if std::env::var_os("GRIM_KERNEL_TIMES").is_some() {
        let mut times = grim_backend_rocm::kernel_times_snapshot();
        if !times.is_empty() {
            times.sort_by(|a, b| b.2.cmp(&a.2));
            let total_us: u64 = times.iter().map(|t| t.2).sum();
            eprintln!(
                "[kernel-times] total={:.1} ms across {} kernels; top 25 by device time:",
                total_us as f64 / 1000.0,
                times.len()
            );
            for (name, count, us) in times.iter().take(25) {
                eprintln!(
                    "  - {:<44}: {:>6} launches, {:>10.1} us total, {:>7.2} us each",
                    name,
                    count,
                    *us as f64,
                    *us as f64 / *count as f64
                );
            }
        }
    }
    // GRIM_PHASE_TRACE=1: name the constant. The reported average is
    // total/count; if the window also holds a one-time cost (the graph
    // capture's eager warmup, the prefill tail, the lane prewarm) the average
    // is that cost smeared over every token. The steady state is the
    // MEDIAN step; the excess is everything above median*n.
    if phase_trace_on && !phase_steps.is_empty() {
        let mut durs: Vec<u64> = phase_steps.iter().map(|(us, _)| *us).collect();
        durs.sort_unstable();
        let n = durs.len();
        let p50 = durs[n / 2];
        let p90 = durs[((n as f64 * 0.9) as usize).min(n - 1)];
        let max = durs[n - 1];
        let sum: u64 = durs.iter().sum();
        let steady = p50 as u64 * n as u64;
        let excess = sum.saturating_sub(steady);
        eprintln!(
            "[phase-trace] window={:.3}s steps={n} p50={:.1}ms p90={:.1}ms max={:.1}ms",
            phase_window_start.elapsed().as_secs_f64(),
            p50 as f64 / 1000.0,
            p90 as f64 / 1000.0,
            max as f64 / 1000.0
        );
        eprintln!(
            "[phase-trace] step_sum={:.3}s  steady(median*n)={:.3}s  EXCESS={:.3}s ({:.1}% of the window)",
            sum as f64 / 1e6,
            steady as f64 / 1e6,
            excess as f64 / 1e6,
            excess as f64 / 1e6 / (phase_window_start.elapsed().as_secs_f64().max(1e-9)) * 100.0
        );
        // The slowest steps, with their path: the constant is NAMED by which
        // path carried it.
        let mut by_cost: Vec<(u64, &'static str)> = phase_steps.clone();
        by_cost.sort_by(|a, b| b.0.cmp(&a.0));
        let mut shown = 0usize;
        for (us, path) in &by_cost {
            if shown >= 6 {
                break;
            }
            eprintln!(
                "[phase-trace] slow step #{shown}: {:.1} ms  path={path}",
                *us as f64 / 1000.0
            );
            shown += 1;
        }
        // Per-path totals.
        let mut paths: Vec<(&'static str, u64, u64)> = Vec::new();
        for (us, path) in &phase_steps {
            match paths.iter_mut().find(|(p, _, _)| p == path) {
                Some((_, tot, cnt)) => {
                    *tot += us;
                    *cnt += 1;
                }
                None => paths.push((path, *us, 1)),
            }
        }
        for (path, tot, cnt) in &paths {
            eprintln!(
                "[phase-trace] path {path:<14} n={cnt:<5} total={:.3}s  mean={:.2}ms",
                *tot as f64 / 1e6,
                *tot as f64 / 1e3 / (*cnt).max(1) as f64
            );
        }
    }
    // B3: operator-visible graph status (PLAN-reduce-d2h-h2d).
    if matches!(device, Device::Rocm(_)) {
        let spec_graph_active = model
            .as_any()
            .downcast_ref::<grim_speculative::SpeculativeCausalLm>()
            .map(|s| s.has_active_m2_graph() || s.has_active_dflash2_graph())
            .unwrap_or(false);
        let qwen4_block_graph_active =
            grim_models_transformer::qwen4exp_flash_next::qwen4_block_graph_replays() > 0;
        if decode_graph.lock().unwrap().is_some() || spec_graph_active || qwen4_block_graph_active {
            eprintln!("[grim] decode-graph: active (replay path served decode steps)");
        } else if let Some(s) = graph_fallback_step {
            eprintln!(
                "[grim] decode-graph: eager at end-of-run ({} failure(s), last at step {s})",
                graph_retry.failures()
            );
        } else {
            eprintln!("[grim] decode-graph: inactive (eager; capture never succeeded)");
        }
    }
    Ok(())
}

/// Holds state for one or more generation runs against the same model. Avoids reloading per turn.
pub struct GenerationContext {
    pub model: Box<dyn CausalLm>,
    pub session: SessionInner,
    pub tokenizer: Option<GgufTokenizer>,
    pub sampler: Box<dyn Sampler>,
    pub device: Device,
    pub vocab: usize,
    pub max_tokens: usize,
}

/// Load model and prepare generation context. Model loaded once; tokenizer/sampler persist between turns.
pub fn init_generation(
    model_path: String,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    seed: u64,
    repeat_penalty: f32,
    max_tokens: usize,
) -> Result<GenerationContext> {
    // Resolve model name to file path
    let resolved_path = resolve_model_path(&model_path)
        .or_else(|| {
            let p = std::path::Path::new(&model_path);
            if p.exists() {
                Some(p.to_path_buf())
            } else {
                None
            }
        })
        .ok_or_else(|| {
            grim_core::error::Error::Config(format!(
                "Model '{}' not found. Run 'grim pull {}' to download it.",
                model_path, model_path
            ))
        })?;
    let model_path_str = resolved_path.to_string_lossy().to_string();

    let path_obj = std::path::Path::new(&model_path_str);
    let use_gguf = path_obj.is_file() && model_path_str.to_lowercase().ends_with(".gguf");
    let use_grim = path_obj.is_file() && model_path_str.to_lowercase().ends_with(".grim");
    let use_safetensors = path_obj.is_file()
        && (model_path_str.to_lowercase().ends_with(".safetensors")
            || model_path_str.to_lowercase().ends_with(".bin"));

    let (device, _device_name) = probe_device()?;

    let model: Box<dyn CausalLm> = if use_gguf {
        eprintln!("[grim] Loading GGUF model: {}", model_path_str);
        load_model_from_gguf(&model_path_str, device.clone())?
    } else if use_grim {
        eprintln!("[grim] Loading GRIM model: {}", model_path_str);
        load_model_from_grim(&model_path_str, device.clone())?
    } else if use_safetensors {
        eprintln!("[grim] Loading safetensors model: {}", model_path_str);
        load_model_from_safetensors(&model_path_str, device.clone())?
    } else {
        return Err(grim_core::error::Error::Config(format!(
            "Model '{}' is not a valid .gguf, .grim, or .safetensors file or does not exist.",
            model_path_str
        )));
    };

    let tokenizer = load_run_tokenizer(
        path_obj,
        &model_path_str,
        use_gguf,
        use_grim,
        use_safetensors,
    )?;

    let sampling_params = SamplingParams {
        temperature,
        top_p,
        top_k,
        repeat_penalty,
        thinking_level: grim_core::sampler::ThinkingLevel::Default,
        min_tokens: 0,
        min_p: 0.0,
    };
    let sampler: Box<dyn Sampler> = sampling_params.into_sampler(seed);

    let vocab: usize = if let Some(cfg) = model.config().as_any().downcast_ref::<LlamaConfig>() {
        cfg.vocab_size as usize
    } else if let Some(cfg) = model
        .config()
        .as_any()
        .downcast_ref::<grim_models_mamba::MambaConfig>()
    {
        cfg.vocab_size as usize
    } else if let Some(cfg) = model.config().as_any().downcast_ref::<Lfm2Config>() {
        cfg.vocab_size as usize
    } else if let Some(tok) = &tokenizer {
        tok.tokens.len()
    } else {
        512
    };

    let mut session = SessionInner::new(model.device().clone());
    session.set_sampling_params(SamplingParams {
        temperature,
        top_p,
        top_k,
        repeat_penalty,
        ..SamplingParams::default()
    });

    Ok(GenerationContext {
        model,
        session,
        tokenizer,
        sampler,
        device,
        vocab,
        max_tokens,
    })
}

/// Build an F32 tensor from host data. Eliminates 5-way device match duplication.
/// SPEED-ROC: sample one token entirely on the GPU via the WI-X3 device sampler.
/// Reads the caller's device-resident logits tensor — no D2H, no CPU sort.
/// RNG stream advances per step: `SamplingOps::sample_on_device` packs the
/// position into the high 32 bits of `seed` (see `device_sampler::sample_impl`).
/// B1: repeat penalty applies on-device via `sample_on_device_with_penalty`
/// (pre-pass kernel over host-deduped history ids); `Err` → caller CPU-fallback.
fn sample_storage_on_rocm(
    device: &Device,
    storage: &dyn grim_tensor::BackendStorage,
    params: &SamplingParams,
    seed: u64,
    step: usize,
    history: &[u32],
) -> Result<u32> {
    use grim_tensor::SamplingOps;
    let Device::Rocm(ordinal) = device else {
        return Err(grim_core::error::Error::Unimplemented(
            "sample_on_rocm requires a ROCm device".into(),
        ));
    };
    let dev = grim_backend_rocm::RocmDevice::shared(*ordinal);
    let step_seed = (seed & 0xffff_ffff) | ((step as u64) << 32);
    Ok(dev.sample_on_device_with_penalty(
        storage,
        params.temperature,
        params.top_p,
        params.top_k,
        step_seed,
        params.repeat_penalty,
        history,
    )?)
}

#[allow(clippy::too_many_arguments)]
fn sample_on_rocm(
    device: &Device,
    logits: &grim_tensor::Tensor,
    _vocab: usize,
    params: &SamplingParams,
    seed: u64,
    step: usize,
    history: &[u32],
) -> Result<u32> {
    sample_storage_on_rocm(
        device,
        logits.storage().as_ref(),
        params,
        seed,
        step,
        history,
    )
}

pub(crate) fn build_tensor(
    data: &[f32],
    shape: &grim_tensor::Shape,
    device: &grim_tensor::Device,
) -> Result<grim_tensor::Tensor> {
    let dtype = grim_tensor::dtype::DType::F32;
    let storage: Arc<dyn grim_tensor::BackendStorage> = match device {
        grim_tensor::Device::Cpu => {
            let dev = grim_backend_cpu::CpuDevice::new();
            Arc::from(dev.from_cpu(data, shape, dtype.clone())?)
        }
        #[cfg(feature = "cuda")]
        grim_tensor::Device::Cuda(ordinal) => {
            let dev = grim_backend_cuda::CudaDevice::new(*ordinal)?;
            Arc::from(dev.from_cpu(data, shape, dtype.clone())?)
        }
        #[cfg(not(feature = "cuda"))]
        grim_tensor::Device::Cuda(_) => {
            return Err(grim_core::error::Error::Unimplemented(
                "CUDA backend is not enabled in this build".into(),
            ));
        }
        grim_tensor::Device::Rocm(ordinal) => {
            // Shared singleton: per-weight `new()` + drop would flush the
            // allocator cache and unload HIP modules on every upload.
            let dev = grim_backend_rocm::RocmDevice::shared(*ordinal);
            Arc::from(dev.from_cpu(data, shape, dtype.clone())?)
        }
        #[cfg(feature = "vulkan")]
        grim_tensor::Device::Vulkan => {
            let dev = grim_backend_vulkan::VulkanDevice::new();
            Arc::from(dev.from_cpu(data, shape, dtype.clone())?)
        }
        #[cfg(not(feature = "vulkan"))]
        grim_tensor::Device::Vulkan => {
            return Err(grim_core::error::Error::Unimplemented(
                "Vulkan backend is not enabled in this build".into(),
            ));
        }
        #[cfg(feature = "metal")]
        grim_tensor::Device::Metal(ordinal) => {
            let dev = grim_backend_metal::MetalDevice::try_new(*ordinal)?;
            Arc::from(dev.from_cpu(data, shape, dtype.clone())?)
        }
        #[cfg(not(feature = "metal"))]
        grim_tensor::Device::Metal(_) => {
            return Err(grim_core::error::Error::Unimplemented(
                "Metal backend is not enabled in this build".into(),
            ));
        }
    };
    Ok(grim_tensor::Tensor::new(
        storage,
        shape.clone(),
        dtype,
        grim_tensor::dtype::QuantProvenance::default(),
        device.clone(),
    ))
}

/// Interactive REPL: loads model once, loops reading prompts without reloading. Fixes B.4.
pub async fn cmd_run_interactive(
    model_path: String,
    _address: String,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    max_tokens: usize,
    seed: u64,
    repeat_penalty: f32,
    draft_model: Option<String>,
    _lookahead: bool,
    raw: bool,
    system: Option<String>,
) -> Result<()> {
    // ---- resolve path ----
    let resolved_path = resolve_model_path(&model_path)
        .or_else(|| {
            let p = std::path::Path::new(&model_path);
            if p.exists() {
                Some(p.to_path_buf())
            } else {
                None
            }
        })
        .ok_or_else(|| {
            grim_core::error::Error::Config(format!(
                "Model '{}' not found. Run 'grim pull {}' to download it.",
                model_path, model_path
            ))
        })?;
    let model_path_str = resolved_path.to_string_lossy().to_string();
    eprintln!("[grim] Resolved model path: {}", model_path_str);

    let path_obj = std::path::Path::new(&model_path_str);
    let use_gguf = path_obj.is_file() && model_path_str.to_lowercase().ends_with(".gguf");
    let use_grim = path_obj.is_file() && model_path_str.to_lowercase().ends_with(".grim");
    let use_safetensors = path_obj.is_file()
        && (model_path_str.to_lowercase().ends_with(".safetensors")
            || model_path_str.to_lowercase().ends_with(".bin"));

    let (device, device_name) = probe_device()?;

    // ---- model (loaded once) ----
    let model: Box<dyn CausalLm> = if use_gguf {
        eprintln!("[grim] Loading GGUF model: {}", model_path_str);
        load_model_from_gguf(&model_path_str, device.clone())?
    } else if use_grim {
        eprintln!("[grim] Loading GRIM model: {}", model_path_str);
        load_model_from_grim(&model_path_str, device.clone())?
    } else if use_safetensors {
        eprintln!("[grim] Loading safetensors model: {}", model_path_str);
        load_model_from_safetensors(&model_path_str, device.clone())?
    } else {
        return Err(grim_core::error::Error::Config(format!(
            "Model '{}' is not a valid .gguf, .grim, or .safetensors file or does not exist.",
            model_path_str
        )));
    };

    // Speculative decoding: wrap base model when --draft-model was provided.
    // ponytail: plain wrapper — full DSpark via HTTP engine path.
    // DSpark speculative wrapping (see cmd_run): draft backbone + markov +
    // entropy confidence + PID depth tuner; the old plain() ignored the draft.
    // One-file speculative loading: fall back to an embedded MTP sidecar
    // when --draft-model was not given.
    let draft_model = draft_model.or_else(|| embedded_mtp_draft_path(&model_path_str));
    let model: Box<dyn CausalLm> = if let Some(ref d_path) = draft_model {
        let dev = model.device().clone();
        if let Ok(dflash2) = grim_engine::model_loader::load_dflash2_from_path(d_path) {
            eprintln!("[grim] Speculative decoding: DFlash2 drafter loaded from {d_path}");
            let (arc_model, mtp_opt): (
                Arc<dyn CausalLm>,
                Option<Arc<dyn grim_speculative::NativeMtp>>,
            ) = if model
                .as_any()
                .downcast_ref::<grim_models_transformer::Inkling2Loop>()
                .is_some()
            {
                let raw = Box::into_raw(model) as *mut grim_models_transformer::Inkling2Loop;
                let arc_ink = Arc::new(*unsafe { Box::from_raw(raw) });
                let mtp: Arc<dyn grim_speculative::NativeMtp> = Arc::new(
                    grim_speculative::Inkling2MtpGraphAdapter::new(arc_ink.clone()),
                );
                let causal: Arc<dyn CausalLm> = arc_ink;
                (causal, Some(mtp))
            } else if model
                .as_any()
                .downcast_ref::<grim_models_transformer::qwen4_mtp::Qwen4MtpProvider>()
                .is_some()
            {
                let raw = Box::into_raw(model)
                    as *mut grim_models_transformer::qwen4_mtp::Qwen4MtpProvider;
                let arc_q4 = Arc::new(*unsafe { Box::from_raw(raw) });
                let mtp: Arc<dyn grim_speculative::NativeMtp> = Arc::new(
                    grim_speculative::MtpProviderAdapter::new(arc_q4.clone()),
                );
                let causal: Arc<dyn CausalLm> = arc_q4;
                (causal, Some(mtp))
            } else {
                (Arc::from(model), None)
            };
            let head = Arc::new(grim_speculative::Inkling2TargetHead::new(arc_model.clone()));
            let drafter = Arc::new(grim_speculative::DFlash2ModelDrafter::with_target_head(
                (*dflash2).clone(),
                head,
            ));
            let adapter = Arc::new(grim_speculative::DFlash2Adapter::eager(drafter));
            struct RunArcCausalLm2(Arc<dyn CausalLm>);
            impl grim_core::model::Model for RunArcCausalLm2 {
                fn config(&self) -> &dyn grim_core::model::ModelConfig { self.0.config() }
                fn device(&self) -> &grim_tensor::Device { self.0.device() }
                fn param_arith(&self) -> grim_tensor::ArithType { self.0.param_arith() }
                fn as_any(&self) -> &dyn std::any::Any { self.0.as_any() }
            }
            impl CausalLm for RunArcCausalLm2 {
                fn new_session(&self) -> Box<dyn grim_core::session::SessionT> { self.0.new_session() }
                fn forward(
                    &self,
                    session: &mut dyn grim_core::session::SessionT,
                    input_ids: &grim_tensor::Tensor,
                    positions: &grim_tensor::Tensor,
                    adapters: &[grim_core::model::AdapterHandle],
                ) -> grim_core::error::Result<grim_tensor::Tensor> {
                    self.0.forward(session, input_ids, positions, adapters)
                }
            }
            let target_box: Box<dyn CausalLm> = Box::new(RunArcCausalLm2(arc_model));
            let mut wrapped = grim_speculative::SpeculativeCausalLm::with_dflash2(target_box, adapter);
            if let Some(mtp) = mtp_opt {
                wrapped.set_mtp_target(mtp);
            }
            wrapped.set_gpu_verifier(Arc::new(grim_engine::RocmSpeculativeVerifier));
            Box::new(wrapped) as Box<dyn CausalLm>
        } else {
            match grim_engine::model_loader::load_eagle3_from_path(d_path, dev) {
            Ok(eagle3) => {
                eprintln!("[grim] Speculative decoding: Eagle3 draft loaded from {d_path}");
                let drafter = Arc::new(grim_speculative::Eagle3Drafter::new(eagle3));
                grim_engine::Engine::build_dspark_model(model, drafter) as Box<dyn CausalLm>
            }
            Err(_) => match grim_engine::model_loader::load_from_path(d_path) {
                Ok(_draft_raw) => {
                    let is_qwen4_mtp = model
                        .as_any()
                        .downcast_ref::<grim_models_transformer::qwen4_mtp::Qwen4MtpProvider>()
                        .is_some();
                    if is_qwen4_mtp {
                        eprintln!(
                            "[grim] Draft loaded from {d_path} (DSpark: MTP backbone + markov + confidence)"
                        );
                        let qwen4 = *model
                            .into_any()
                            .downcast::<grim_models_transformer::qwen4_mtp::Qwen4MtpProvider>()
                            .map_err(|_| {
                                grim_core::error::Error::Config(
                                    "Qwen4MtpProvider downcast failed".into(),
                                )
                            })?;
                        let arc_qwen4 = std::sync::Arc::new(qwen4);
                        let adapter = std::sync::Arc::new(
                            grim_speculative::MtpProviderAdapter::new(arc_qwen4.clone()),
                        );
                        let native_mtp: std::sync::Arc<dyn grim_speculative::NativeMtp> =
                            adapter.clone();
                        let drafter = std::sync::Arc::new(
                            grim_speculative::MtpDraftBackbone::new(native_mtp),
                        );
                        let target = Box::new(grim_speculative::MtpProviderAdapter::new(
                            arc_qwen4,
                        )) as Box<dyn grim_core::model::CausalLm>;
                        grim_engine::Engine::build_dspark_model(target, drafter)
                            as Box<dyn grim_core::model::CausalLm>
                    } else {
                        eprintln!(
                            "[grim] Draft loaded from {d_path} (DSpark: tiny backbone + markov + confidence)"
                        );
                        let dims = model
                            .arch_hyperparams()
                            .map(|h| (h.vocab_size, h.hidden_size))
                            .unwrap_or((128256, 2048));
                        let drafter = Arc::new(grim_speculative::TinyDraftBackbone::new(
                            dims.0, dims.1, 4, 42,
                        ));
                        grim_engine::Engine::build_dspark_model(model, drafter)
                            as Box<dyn grim_core::model::CausalLm>
                    }
                }
                Err(e) => {
                    eprintln!(
                        "[grim] WARNING: draft model '{d_path}' load failed: {e}; using base model"
                    );
                    model
                }
            },
        }
        }
    } else {
        model
    };

    // ---- tokenizer (loaded once) ----
    let tokenizer = load_run_tokenizer(
        path_obj,
        &model_path_str,
        use_gguf,
        use_grim,
        use_safetensors,
    )?;

    // Apply model-recommended sampling defaults if CLI didn't override and not in raw mode.
    let (temperature, repeat_penalty, top_k) = if !raw {
        if let Some((rec_temp, rec_rep, rec_k)) =
            tokenizer.as_ref().and_then(|t| t.default_sampling_params())
        {
            let t = if (temperature - 0.7).abs() < 1e-4 {
                rec_temp
            } else {
                temperature
            };
            let r = if (repeat_penalty - 1.1).abs() < 1e-4 {
                rec_rep
            } else {
                repeat_penalty
            };
            let k = if top_k == 40 { rec_k } else { top_k };
            (t, r, k)
        } else {
            (temperature, repeat_penalty, top_k)
        }
    } else {
        (temperature, repeat_penalty, top_k)
    };

    // ---- sampler (created once) ----
    let sampling_params = SamplingParams {
        temperature,
        top_p,
        top_k,
        repeat_penalty,
        thinking_level: grim_core::sampler::ThinkingLevel::Default,
        min_tokens: 0,
        min_p: 0.0,
    };
    let sampler: Box<dyn Sampler> = sampling_params.into_sampler(seed);

    // ---- vocab size (computed once) ----
    let vocab: usize = if let Some(cfg) = model.config().as_any().downcast_ref::<LlamaConfig>() {
        cfg.vocab_size as usize
    } else if let Some(cfg) = model
        .config()
        .as_any()
        .downcast_ref::<grim_models_mamba::MambaConfig>()
    {
        cfg.vocab_size as usize
    } else if let Some(cfg) = model.config().as_any().downcast_ref::<Lfm2Config>() {
        cfg.vocab_size as usize
    } else if let Some(tok) = &tokenizer {
        tok.tokens.len()
    } else {
        512
    };

    eprintln!("[grim] Device: {device_name}");
    eprintln!(
        "[grim] Sampling: temp={temperature}, top_p={top_p}, top_k={top_k}, max_tokens={max_tokens}, seed={seed}"
    );
    eprintln!("[grim] Type your prompt below (Ctrl+C to exit):");

    // Session and KV cache persist across turns.
    let mut session = SessionInner::new(model.device().clone());
    session.set_sampling_params(SamplingParams {
        temperature,
        top_p,
        top_k,
        repeat_penalty,
        ..SamplingParams::default()
    });
    // Repeat-penalty history persists across turns.
    let mut history: Vec<u32> = Vec::new();
    // Multi-turn chat template history.
    let mut messages: Vec<grim_format::ChatMessage> = Vec::new();
    let mut raw_mode = raw;

    // Initialize system prompt if configured or model provides a default
    let active_sys_prompt = system
        .as_deref()
        .or_else(|| tokenizer.as_ref().and_then(|t| t.default_system_prompt()));
    if let Some(sys) = active_sys_prompt {
        messages.push(grim_format::ChatMessage {
            role: "system".to_string(),
            content: sys.to_string(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });
    }

    // Running token count for position offset across turns.
    let mut total_tokens: usize = 0;

    use std::io::Write;
    loop {
        print!("> ");
        std::io::stdout()
            .flush()
            .map_err(|e| grim_core::error::Error::Config(format!("stdout flush failed: {e}")))?;
        let mut line = String::new();
        if std::io::stdin().read_line(&mut line).unwrap_or(0) == 0 {
            break Ok(());
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if trimmed == "/reset" {
            session = SessionInner::new(model.device().clone());
            session.set_sampling_greedy(temperature <= 0.0);
            session.set_repeat_penalty(repeat_penalty);
            messages.clear();
            if let Some(sys) = active_sys_prompt {
                messages.push(grim_format::ChatMessage {
                    role: "system".to_string(),
                    content: sys.to_string(),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                });
            }
            history.clear();
            session.clear_generated_history();
            total_tokens = 0;
            println!("(conversation reset)");
            continue;
        }
        if trimmed == "/raw" {
            raw_mode = !raw_mode;
            println!("(raw mode: {})", if raw_mode { "ON" } else { "OFF" });
            continue;
        }
        if trimmed == "/exit" || trimmed == "/quit" {
            break Ok(());
        }

        // Append the user message to the conversation history.
        messages.push(grim_format::ChatMessage {
            role: "user".to_string(),
            content: trimmed.to_string(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });

        let mut tokens: Vec<u32> = if let Some(tok) = &tokenizer {
            let mut ids = Vec::new();
            let prompt_text = if !raw_mode && tok.chat_template.is_some() {
                if tok.add_bos_token {
                    if let Some(bos_id) = tok.bos_token_id {
                        ids.push(bos_id);
                    }
                }
                let rendered = grim_format::render_messages_or_last(tok, &messages);
                if std::env::var_os("GRIM_XING_TRACE").is_some() {
                    eprintln!("[xing-prompt] rendered={rendered:?}");
                }
                rendered
            } else {
                // BOS only when the checkpoint says to, using the id it declares.
                if let Some(bos) = bos_token_to_prepend(tok, raw_mode) {
                    ids.push(bos);
                }
                trimmed.to_string()
            };
            ids.extend(tok.encode(&prompt_text));
            ids
        } else {
            trimmed.bytes().map(|b| b as u32 % 512).collect()
        };

        let mut generated = 0;
        let mut first_pass = true;
        let mut generated_tokens: Vec<u32> = Vec::new();

        // SPEED-ROC: per-turn decode tensor reuse (reset each turn —
        // positions depend on total_tokens which shifts between turns).
        let mut decode_input: Option<grim_tensor::Tensor> = None;
        let mut decode_pos: Option<grim_tensor::Tensor> = None;

        while generated < max_tokens {
            let is_prefill = first_pass;
            let input_ids: Vec<f32> = if first_pass {
                first_pass = false;
                tokens.iter().map(|t| *t as f32).collect()
            } else if let Some(&last) = tokens.last() {
                vec![last as f32]
            } else {
                break;
            };

            let n_tokens = input_ids.len();
            let shape = grim_tensor::Shape::new(vec![n_tokens]);

            let positions: Vec<f32> = if is_prefill {
                (0..n_tokens).map(|i| (total_tokens + i) as f32).collect()
            } else {
                vec![(total_tokens + n_tokens - 1) as f32]
            };
            let pos_shape = grim_tensor::Shape::new(vec![positions.len()]);

            // SPEED-ROC: decode steps reuse preallocated [1]-shape tensors
            // (write_f32_into, no per-token alloc). Prefill + first decode
            // step allocate and seed the reuse buffers.
            let input_tensor;
            let positions_tensor;
            let it;
            let pt;
            if let (false, Some(din), Some(dpos)) = (is_prefill, &decode_input, &decode_pos) {
                if let Device::Rocm(ordinal) = &device {
                    let dev = grim_backend_rocm::RocmDevice::shared(*ordinal);
                    dev.write_f32_into(din.storage().as_ref(), &input_ids)?;
                    dev.write_f32_into(dpos.storage().as_ref(), &positions)?;
                }
                input_tensor = din;
                positions_tensor = dpos;
            } else {
                it = build_tensor(&input_ids, &shape, &device)?;
                pt = build_tensor(&positions, &pos_shape, &device)?;
                if !is_prefill {
                    decode_input = Some(it.clone());
                    decode_pos = Some(pt.clone());
                    // Proof: assigned `Some` two lines above; no await/branch
                    // between. `None` is a logic bug, not bad input — `expect`
                    // stays per the unwrap-sweep rule.
                    input_tensor = decode_input.as_ref().expect("just assigned");
                    positions_tensor = decode_pos.as_ref().expect("just assigned");
                } else {
                    input_tensor = &it;
                    positions_tensor = &pt;
                }
            };

            let logits =
                CausalLm::forward(&*model, &mut session, input_tensor, positions_tensor, &[])?;

            // SPEED-ROC: GPU-direct sampling on decode steps — see one-shot loop.
            // B1: penalty on-device; kernel miss degrades to CPU (never errors).
            let gpu_sample_ok = logits.shape().elem_count() == vocab
                && std::env::var("GRIM_CPU_SAMPLER").is_err()
                && matches!(device, Device::Rocm(_));

            let device_token = if gpu_sample_ok {
                sample_on_rocm(
                    &device,
                    &logits,
                    vocab,
                    &sampling_params,
                    seed,
                    generated,
                    &history,
                )
                .ok()
            } else if temperature <= 0.0 {
                session.take_device_argmax()
            } else {
                None
            };
            let next_token = match device_token {
                Some(tok) => tok,
                None => {
                    let logits_vec = logits.to_vec_f32()?;
                    let last_start = logits_vec.len().saturating_sub(vocab);
                    let last_logits = &logits_vec[last_start..];

                    let last_shape = grim_tensor::Shape::new(vec![vocab]);
                    let last_logits_tensor = build_tensor(last_logits, &last_shape, &device)?;

                    sampler.sample(&last_logits_tensor, &history)?
                }
            };

            generated_tokens.push(next_token);
            tokens.push(next_token);
            history.push(next_token);
            session.push_generated(next_token);
            session.set_last_sampled_token(Some(next_token));
            total_tokens += n_tokens;
            generated += 1;

            if let Some(tok) = &tokenizer {
                let is_eos = tok.eos_token_id.map_or(false, |id| next_token == id)
                    || tok.token_to_id.get("<|im_end|>").copied() == Some(next_token)
                    || tok.token_to_id.get("<|endoftext|>").copied() == Some(next_token)
                    || tok.token_to_id.get("</s>").copied() == Some(next_token);
                if is_eos {
                    break;
                }
            }
        }

        if let Some(tok) = &tokenizer {
            if let Ok(dump_path) = std::env::var("GRIM_DUMP_GEN_TOKENS") {
            let line = generated_tokens
                .iter()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let _ = std::fs::write(&dump_path, format!("{line}\n"));
        }
        let text = tok.decode(&generated_tokens);
            print!("{}", text);
            // Record assistant response for next turn's full conversation history.
            messages.push(grim_format::ChatMessage {
                role: "assistant".to_string(),
                content: text,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
        } else {
            for t in &generated_tokens {
                print!("{} ", t);
            }
        }
        std::io::stdout()
            .flush()
            .map_err(|e| grim_core::error::Error::Config(format!("stdout flush failed: {e}")))?;
        println!();
    }
}

/// Should the Qwen35 KV arena inherit the user's explicit decode-graph
/// capacity?
///
/// The arena is sized from `GRIM_CONTEXT` (grim-core `env_config`), while
/// `GRIM_KV_CACHE_LEN` is the decode graph's row capacity. They are different
/// quantities, so asking for a smaller capacity used to leave the arena at the
/// model's FULL advertised context: it reserves every free byte, leaves less
/// than the 0.52 GB the graph needs to capture, and the whole run silently
/// falls back to eager decode. Measured on 27B Q4_K_M dual-RDNA4 — arena at the
/// advertised 208896 rows: eager, 69.15 ms/tok; arena bounded to 32768: replay
/// active, 59.60 ms/tok.
///
/// Only an EXPLICIT `GRIM_KV_CACHE_LEN` is inherited. The CLI also writes that
/// variable when it auto-resolves a capacity, and inheriting the auto value
/// would cap contexts the user never asked to cap (server sessions grow past a
/// single request's budget). An explicit `GRIM_CONTEXT` always wins.
pub(crate) fn arena_ctx_from_explicit_capacity(
    user_capacity: Option<&str>,
    context: Option<&str>,
) -> Option<usize> {
    if context.is_some() {
        return None;
    }
    user_capacity
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|c| *c > 0)
}

#[cfg(test)]
mod tests {
    /// D2 (plans/MTP-audit-im.md): every native-MTP arm must arm the wrapper's
    /// stop ids; the Qwen 4 and Inkling 2 arms used to skip it, so an accepted
    /// stop row was committed past the stop. One source for the list.
    #[test]
    fn mtp_stop_ids_collects_every_stop_source_once() {
        let mut tok = grim_format::GgufTokenizer {
            token_to_id: [
                ("<|im_end|>".to_string(), 151645u32),
                ("<|endoftext|>".to_string(), 151643),
                ("</s>".to_string(), 2),
                ("hello".to_string(), 9),
            ]
            .into_iter()
            .collect(),
            eos_token_id: Some(151645),
            ..Default::default()
        };
        // eos duplicates <|im_end|>: listed once.
        assert_eq!(mtp_stop_ids(&tok), vec![151645, 151643, 2]);
        tok.eos_token_id = Some(77);
        assert_eq!(mtp_stop_ids(&tok), vec![151645, 151643, 2, 77]);
        tok.eos_token_id = None;
        tok.token_to_id.clear();
        assert!(mtp_stop_ids(&tok).is_empty());
    }

    use super::*;

    /// WI-0b follow-up (PLAN-qwen35-decode-ttft §12 item 2): an explicit
    /// capacity must reach the KV ARENA, not just the decode graph.
    ///
    /// The arena is sized from `GRIM_CONTEXT`; `GRIM_KV_CACHE_LEN` is the
    /// graph's row capacity. With the two unrelated, asking for a smaller
    /// capacity left the arena reserving the model's FULL advertised context,
    /// which eats every free byte and leaves less than the 0.52 GB the decode
    /// graph needs to capture — so the run silently fell back to eager decode.
    /// Measured on 27B Q4_K_M dual-RDNA4: arena at the advertised 208896 rows
    /// -> eager, 69.15 ms/tok; arena bounded to 32768 -> replay active,
    /// 59.60 ms/tok.
    ///
    /// Only an EXPLICIT `GRIM_KV_CACHE_LEN` is inherited: the CLI writes that
    /// variable itself when it auto-resolves a capacity, and inheriting the
    /// auto value would cap contexts the user never asked to cap (server
    /// sessions). An explicit `GRIM_CONTEXT` always wins.
    #[test]
    fn explicit_capacity_bounds_the_arena_but_auto_resolution_does_not() {
        // Explicit capacity, no explicit context -> the arena follows it.
        assert_eq!(
            arena_ctx_from_explicit_capacity(Some("32768"), None),
            Some(32768)
        );
        // Auto-resolved (the CLI wrote it) -> leave the arena alone.
        assert_eq!(arena_ctx_from_explicit_capacity(None, None), None);
        // Explicit context beats the capacity, both ways.
        assert_eq!(
            arena_ctx_from_explicit_capacity(Some("32768"), Some("131072")),
            None
        );
        // Junk and zero must not become a zero-row arena.
        assert_eq!(arena_ctx_from_explicit_capacity(Some("banana"), None), None);
        assert_eq!(arena_ctx_from_explicit_capacity(Some("0"), None), None);
        assert_eq!(arena_ctx_from_explicit_capacity(Some(" 4096 "), None), Some(4096));
    }

    /// >=128k auto-profile: fires on 2x RDNA4 with clean env, correct contents.
    #[test]
    fn longctx_profile_fires_on_two_rdna4() {
        let p = auto_longctx_profile(200_000, 2, &["gfx1200", "gfx1201"], &[])
            .expect("profile should fire");
        let get = |k: &str| {
            p.iter()
                .find(|(key, _)| *key == k)
                .map(|(_, v)| *v)
                .expect(k)
        };
        assert_eq!(get("GRIM_KV_ARENA"), "k8v4");
        assert_eq!(get("GRIM_SPLIT_LAYERS"), "33,31");
        assert_eq!(get("GRIM_SPARSE_PREFILL_PCT"), "25");
        assert_eq!(get("GRIM_SPARSE_DECODE_PCT"), "25");
        // MTP must stay OFF in the profile: the M=2 verify path is not yet
        // token-identical to MTP-off (lossy near-tie), so a lossy default must
        // not ship at >=128k. Flip to "on" only after the lossless gate is green.
        assert_eq!(get("GRIM_MTP"), "off");
        assert_eq!(get("GRIM_MTP_NEXTN_BACKFILL"), "0");
        // GRIM_MTP_DRAFT_CHAIN must NOT be set: it crashes >=128k prefill
        // (silent death, isolated by A/B) — manual-only until root-caused.
        assert!(p.iter().all(|(k, _)| *k != "GRIM_MTP_DRAFT_CHAIN"));
    }

    #[test]
    fn longctx_profile_suppressed_below_131072() {
        assert!(auto_longctx_profile(131_071, 2, &["gfx1200", "gfx1201"], &[]).is_none());
        assert!(auto_longctx_profile(131_072, 2, &["gfx1200", "gfx1201"], &[]).is_some());
    }

    /// Least-surprise: single-GPU runs never receive a 33,31 split.
    #[test]
    fn longctx_profile_suppressed_on_one_gpu() {
        assert!(auto_longctx_profile(200_000, 1, &["gfx1201"], &[]).is_none());
        assert!(auto_longctx_profile(200_000, 3, &["gfx1200", "gfx1201", "gfx1200"], &[]).is_none());
    }

    #[test]
    fn longctx_profile_suppressed_on_non_rdna4() {
        assert!(auto_longctx_profile(200_000, 2, &["gfx1100", "gfx1100"], &[]).is_none());
        assert!(auto_longctx_profile(200_000, 2, &["gfx90a", "gfx90a"], &[]).is_none());
    }

    /// Least-surprise: ANY explicit profile var disables the whole profile.
    #[test]
    fn longctx_profile_suppressed_when_any_var_set() {
        for var in LONGCTX_PROFILE_VARS {
            assert!(
                auto_longctx_profile(200_000, 2, &["gfx1200", "gfx1201"], &[var]).is_none(),
                "profile must not fire when {var} is explicitly set"
            );
        }
    }

    /// Qwen3.8's own contract: `add_bos_token = false`, `bos_token_id = 248044`.
    /// No BOS may be prepended, and certainly not a token the file never named.
    #[test]
    fn no_bos_when_checkpoint_declares_add_bos_token_false() {
        let mut tok = GgufTokenizer::default();
        tok.add_bos_token = false;
        tok.bos_token_id = Some(248044);
        tok.token_to_id.insert("<|im_start|>".into(), 248045);
        assert_eq!(bos_token_to_prepend(&tok, false), None);
    }

    /// Even in raw mode, if the checkpoint explicitly asks for add_bos_token (like LFM2.5 / Llama),
    /// we prepend BOS so the model stays on-distribution. Verbatim prompts without declared BOS do not get one.
    #[test]
    fn raw_mode_prepends_bos_if_checkpoint_requests() {
        let mut tok = GgufTokenizer::default();
        tok.add_bos_token = true;
        tok.bos_token_id = Some(1);
        assert_eq!(
            bos_token_to_prepend(&tok, true),
            Some(1),
            "raw mode prepends declared BOS when add_bos_token is true"
        );
    }

    /// When the checkpoint does ask for a BOS, use the id IT declares — never a
    /// name guessed from a hardcoded list.
    #[test]
    fn bos_uses_the_declared_id_not_a_guessed_name() {
        let mut tok = GgufTokenizer::default();
        tok.add_bos_token = true;
        tok.bos_token_id = Some(248044);
        // A name list would have matched this and produced the wrong id.
        tok.token_to_id.insert("<|im_start|>".into(), 248045);
        assert_eq!(bos_token_to_prepend(&tok, false), Some(248044));
    }

    /// A checkpoint that wants a BOS but declares no id gets none, rather than
    /// a token invented by name matching.
    #[test]
    fn bos_is_omitted_when_id_is_undeclared() {
        let mut tok = GgufTokenizer::default();
        tok.add_bos_token = true;
        tok.bos_token_id = None;
        tok.token_to_id.insert("<|startoftext|>".into(), 5);
        assert_eq!(bos_token_to_prepend(&tok, false), None);
    }

    #[test]
    fn requested_unavailable_backend_errors_loudly() {
        // On the default (no-cuda) build this exercises the "not compiled in" path; on a cuda build without a GPU it exercises "no device".
        // In both cases it must hard-error naming the backend and the env var - never.
        match probe_device_with(Some("cuda")) {
            Err(e) => {
                let msg = e.to_string();
                assert!(msg.contains("cuda"), "error must name the backend: {msg}");
                assert!(
                    msg.contains("GRIM_BACKEND"),
                    "error must name the env var: {msg}"
                );
            }
            // A cuda build with a live device legitimately resolves cuda.
            Ok((Device::Cuda(_), name)) => assert!(name.starts_with("cuda")),
            Ok((_dev, name)) => panic!("GRIM_BACKEND=cuda silently resolved to {name}"),
        }
    }

    #[test]
    fn requested_cpu_always_works() {
        let (dev, name) = probe_device_with(Some("cpu")).expect("cpu is always available");
        assert!(matches!(dev, Device::Cpu));
        assert_eq!(name, "cpu");
    }

    #[test]
    fn unknown_backend_is_rejected() {
        let msg = probe_device_with(Some("quantum")).unwrap_err().to_string();
        assert!(
            msg.contains("quantum"),
            "error must name the backend: {msg}"
        );
        assert!(
            msg.contains("GRIM_BACKEND"),
            "error must name the env var: {msg}"
        );
    }

    #[test]
    fn auto_and_unset_keep_the_fallback_chain() {
        // `auto` and unset must never hard-error: the probe chain falls back
        // through GPU backends down to CPU.
        assert!(probe_device_with(Some("auto")).is_ok());
        assert!(probe_device_with(None).is_ok());
        assert!(probe_device_with(Some("")).is_ok());
    }

    /// M12: missing tokenizer sources degrade to `None` (CLI defaults apply),
    /// never panic. Present-but-unreadable warns loudly inside the loader.
    #[test]
    fn missing_tokenizer_sources_yield_none() {
        let dir = tempfile::tempdir().unwrap();
        let fake_model = dir.path().join("model.safetensors");
        std::fs::write(&fake_model, b"stub").unwrap();
        let out = load_run_tokenizer(&fake_model, "model.safetensors", false, false, true)
            .expect("missing tokenizer.json must not error");
        assert!(out.is_none());
        // Garbage tokenizer.json: warns + None, never Err, never panic.
        std::fs::write(dir.path().join("tokenizer.json"), b"not json{{{").unwrap();
        let out = load_run_tokenizer(&fake_model, "model.safetensors", false, false, true)
            .expect("unreadable tokenizer.json must not error");
        assert!(out.is_none());
    }

    /// M15: non-UTF8 sibling paths are a typed Config error, not a
    /// `to_str().unwrap()` panic. Unix-only: only Unix allows such names.
    /// `m\xffdel.grim`'s `.gguf` sibling exists but is not valid UTF-8.
    #[cfg(unix)]
    #[test]
    fn non_utf8_sibling_path_errors_loudly() {
        use std::ffi::OsString;
        use std::os::unix::ffi::{OsStrExt, OsStringExt};
        let dir = tempfile::tempdir().unwrap();
        let mk = |name: &[u8]| {
            let mut v = dir.path().as_os_str().as_bytes().to_vec();
            v.extend_from_slice(name);
            let p = std::path::PathBuf::from(OsString::from_vec(v));
            std::fs::write(&p, b"stub").unwrap();
            p
        };
        mk(b"/m\xffdel.gguf");
        let bad_grim = mk(b"/m\xffdel.grim");
        let err = match load_run_tokenizer(&bad_grim, "x", false, true, false) {
            Ok(_) => panic!("non-UTF8 existing sibling must Err"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("UTF-8"),
            "error must name the cause: {err}"
        );
    }

    #[test]
    fn decode_graph_prewarm_defers_for_long_context_or_tight_vram() {
        // Short context with ample VRAM: prewarm enabled (zero 4k TTFT regression).
        assert!(should_prewarm_decode_graph(4096, Some(5200)));
        assert!(should_prewarm_decode_graph(2048, None));
        // Long context (> 4096): defer capture to decode step 1 after prefill
        // frees activation scratch, preventing rocm:1 OOM under GRIM_MTP=on.
        assert!(!should_prewarm_decode_graph(29329, Some(5200)));
        assert!(!should_prewarm_decode_graph(8192, Some(8192)));
        // Tight VRAM (< 4096 MiB free): defer even at 4k.
        assert!(!should_prewarm_decode_graph(4096, Some(3072)));
    }

    #[test]
    fn chunk_ladder_by_arch() {
        // gfx12 gets the 32768 ceiling.
        assert_eq!(super::chunk_ceiling_for_arch("gfx1201"), 32768);
        assert_eq!(super::chunk_ceiling_for_arch("gfx1200"), 32768);
        // Every other arch keeps 4096.
        assert_eq!(super::chunk_ceiling_for_arch("gfx1100"), 4096);
        assert_eq!(super::chunk_ceiling_for_arch("gfx1036"), 4096);
        // Totality: unknown and empty never raise the ceiling, never panic.
        assert_eq!(super::chunk_ceiling_for_arch("gfx0000"), 4096);
        assert_eq!(super::chunk_ceiling_for_arch(""), 4096);
    }

    #[test]
    fn chunk_size_clamps_to_ceiling_and_never_below_512() {
        // gfx12: ample VRAM takes the ceiling.
        assert_eq!(super::compute_auto_chunk_size_for_vram(20_480, "gfx1201"), 32768);
        assert_eq!(super::compute_auto_chunk_size_for_vram(3_072, "gfx1201"), 32768);
        // RDNA3 keeps the old answers at the old thresholds.
        assert_eq!(super::compute_auto_chunk_size_for_vram(4_096, "gfx1100"), 4096);
        assert_eq!(super::compute_auto_chunk_size_for_vram(2_560, "gfx1100"), 4096);
        assert_eq!(super::compute_auto_chunk_size_for_vram(2_000, "gfx1100"), 2048);
        assert_eq!(super::compute_auto_chunk_size_for_vram(1_000, "gfx1100"), 1024);
        assert_eq!(super::compute_auto_chunk_size_for_vram(500, "gfx1100"), 512);
        assert_eq!(super::compute_auto_chunk_size_for_vram(0, "gfx1100"), 512);
        // +/-1 around every ladder step, on gfx12.
        assert_eq!(super::compute_auto_chunk_size_for_vram(2_559, "gfx1201"), 2048);
        assert_eq!(super::compute_auto_chunk_size_for_vram(2_560, "gfx1201"), 32768);
        assert_eq!(super::compute_auto_chunk_size_for_vram(1_199, "gfx1201"), 1024);
        assert_eq!(super::compute_auto_chunk_size_for_vram(1_200, "gfx1201"), 2048);
        assert_eq!(super::compute_auto_chunk_size_for_vram(639, "gfx1201"), 512);
        assert_eq!(super::compute_auto_chunk_size_for_vram(640, "gfx1201"), 1024);
    }

    #[test]
    fn planned_kv_subtracts_before_the_ladder() {
        // 20480 - 19456 = 1024 MiB residual -> the 1024 rung, not the ceiling.
        assert_eq!(
            super::compute_auto_chunk_size_for_vram_after_kv(20_480, 19 * 1024, "gfx1201"),
            1024
        );
        // KV larger than free VRAM saturates at the 512 floor.
        assert_eq!(
            super::compute_auto_chunk_size_for_vram_after_kv(20_480, 20_480, "gfx1201"),
            512
        );
        assert_eq!(
            super::compute_auto_chunk_size_for_vram_after_kv(20_480, 0, "gfx1201"),
            32768
        );
    }

    #[test]
    fn auto_chunk_size_subtracts_planned_kv_vram() {
        // 200k Q8_1: 4096 MiB pre-KV free - 3600 MiB KV = 496 MiB residual -> must clamp to 512
        // (activation footprint 512 * 49152 = 24 MiB << 496 MiB residual).
        let c200k = compute_auto_chunk_size_for_vram_after_kv(4096, 3600, "gfx1100");
        assert_eq!(c200k, 512);
        assert!((c200k * 49_152) < (496 * 1024 * 1024));

        // 262k Q8_1: 4096 MiB pre-KV free - 4608 MiB KV = 0 MiB residual -> 512 floor.
        assert_eq!(compute_auto_chunk_size_for_vram_after_kv(4096, 4608, "gfx1100"), 512);

        // 64k Q8_1: 4864 MiB pre-KV free - 1152 MiB KV = 3712 MiB residual -> 4096.
        assert_eq!(compute_auto_chunk_size_for_vram_after_kv(4864, 1152, "gfx1100"), 4096);

        // 128k Q8_1: 4096 MiB pre-KV free - 2304 MiB KV = 1792 MiB residual -> 2048.
        assert_eq!(compute_auto_chunk_size_for_vram_after_kv(4096, 2304, "gfx1100"), 2048);
    }

    /// M-CHUNK-01: with PREFILL_CHUNK_CEILING_GFX12 mutated to 4096 this fails.
    #[test]
    fn mutation_chunk_01_gfx12_ceiling_is_detected() {
        assert_eq!(super::chunk_ceiling_for_arch("gfx1201"), 32768);
        assert_ne!(super::chunk_ceiling_for_arch("gfx1201"), super::PREFILL_CHUNK_CEILING_DEFAULT);
    }

    /// A1a gate: rejected draft row (emitted == 1) must consume the verifier's
    /// residual token instead of falling back to base-row resampling.
    #[test]
    fn a1a_consume_verified_emitted_handles_single_residual_token() {
        assert_eq!(
            super::consume_verified_emitted_tokens(false, 1, &[42]),
            Some(vec![42])
        );
        assert_eq!(
            super::consume_verified_emitted_tokens(false, 2, &[7, 9]),
            Some(vec![7, 9])
        );
        // Prefill or empty forced list falls through to normal sampling.
        assert_eq!(super::consume_verified_emitted_tokens(true, 1, &[42]), None);
        assert_eq!(super::consume_verified_emitted_tokens(false, 1, &[]), None);
    }

    /// A1a gate: end-to-end distribution test through the CLI emission helper
    /// with configured sampler (T=0.5, top_k=3, top_p=0.9, repeat_penalty=1.2)
    /// and fake target/draft:
    /// 1) Emitted frequencies match the target sampler's transformed `p` within
    ///    a 5-sigma binomial band;
    /// 2) Seeded scalar reference matches token-for-token;
    /// 3) Plain T=1 softmax `p` mutation falls outside the binomial band.
    #[test]
    fn a1a_e2e_cli_emission_matches_configured_sampler_distribution() {
        use grim_core::sampler::{logits_to_probs_with_params, SamplingParams};
        use grim_speculative::hooks::verify::point_mass_path_with_params;

        let target_logits_row = vec![2.0f32, 1.5, 0.8, 0.1, -0.5];
        let vocab = target_logits_row.len();
        let params = SamplingParams {
            temperature: 0.5,
            top_p: 0.9,
            top_k: 3,
            repeat_penalty: 1.2,
            ..SamplingParams::default()
        };
        let history = vec![0u32];
        let expected_p = logits_to_probs_with_params(&target_logits_row, &params, &history);
        let plain_t1_p = logits_to_probs_with_params(
            &target_logits_row,
            &SamplingParams::default(),
            &[],
        );

        // Two-row [base, bonus] tensor so verify_len = 1.
        let mut flat = target_logits_row.clone();
        flat.extend_from_slice(&target_logits_row);
        let tensor = grim_backend_cpu::cpu_tensor(flat, grim_tensor::Shape::new(vec![2, vocab]));

        let draft = [0u32]; // deterministic argmax proposal
        let draws = 20_000usize;
        let mut counts = vec![0usize; vocab];
        let mut state: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_u = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) as f32) / ((1u32 << 24) as f32)
        };

        let mut seeded_run_a = Vec::with_capacity(64);
        for step in 0..draws {
            let u0 = next_u();
            let u1 = next_u();
            let out = point_mass_path_with_params(
                &tensor,
                0,
                vocab,
                &draft,
                1,
                &[u0, u1],
                &params,
                &history,
                None,
            )
            .unwrap();
            let emitted_len = out.accepted_count + 1;
            let cli_tokens =
                super::consume_verified_emitted_tokens(false, emitted_len, &out.emitted_tokens)
                    .expect("CLI emission helper must consume verifier tokens even when emitted == 1");
            // First emitted token is the marginal draw for position 0.
            let tok0 = cli_tokens[0] as usize;
            counts[tok0] += 1;
            if step < 64 {
                seeded_run_a.push(cli_tokens[0]);
            }
        }

        // 1) Binomial 5-sigma band check against expected_p.
        for v in 0..vocab {
            let p = expected_p[v] as f64;
            let obs = counts[v] as f64 / draws as f64;
            let se = (p * (1.0 - p) / draws as f64).sqrt().max(1e-6);
            assert!(
                (obs - p).abs() <= 5.0 * se,
                "token {v}: obs={obs:.5} expected={p:.5} (5*se={:.5})",
                5.0 * se
            );
        }

        // 2) Seeded scalar reference matches token-for-token.
        let mut ref_state: u64 = 0xD1B5_4A32_D192_ED03;
        let mut ref_next_u = || -> f32 {
            ref_state = ref_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((ref_state >> 40) as f32) / ((1u32 << 24) as f32)
        };
        for (step, &got) in seeded_run_a.iter().enumerate() {
            let u0 = ref_next_u();
            let u1 = ref_next_u();
            let expected = if u0 <= expected_p[0] {
                0u32
            } else {
                let total: f32 = expected_p[1..].iter().sum();
                let mut cum = 0.0f32;
                let mut pick = 1u32;
                for (i, &pv) in expected_p.iter().enumerate().skip(1) {
                    cum += pv / total;
                    if cum > u1 {
                        pick = i as u32;
                        break;
                    }
                    if pv > 0.0 {
                        pick = i as u32;
                    }
                }
                pick
            };
            assert_eq!(got, expected, "seeded reference mismatch at step {step}");
        }

        // 3) Mutation check: plain T=1 softmax `p` must fail the 5-sigma band.
        let plain_violates = (0..vocab).any(|v| {
            let p = plain_t1_p[v] as f64;
            let obs = counts[v] as f64 / draws as f64;
            let se = (p * (1.0 - p) / draws as f64).sqrt().max(1e-6);
            (obs - p).abs() > 5.0 * se
        });
        assert!(
            plain_violates,
            "mutation (plain T=1 softmax) must be rejected by the distribution gate"
        );
    }
}

/// Consume verifier-emitted token IDs on non-prefill decode steps whenever the
/// speculative verifier performed rejection/residual sampling — including when
/// `emitted == 1` (draft rejected, single residual/correction token emitted).
pub(crate) fn consume_verified_emitted_tokens(
    is_prefill: bool,
    emitted: usize,
    forced: &[u32],
) -> Option<Vec<u32>> {
    if !is_prefill && emitted >= 1 && forced.len() == emitted {
        Some(forced.to_vec())
    } else {
        None
    }
}
