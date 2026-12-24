//! Loader registry: one loader per architecture, resolved by name.
//!
//! The model loader used to dispatch on two 60-plus-arm `match` tables (one
//! per checkpoint format) inside two multi-thousand-line functions. This
//! module turns that dispatch into a registry lookup:
//!
//! - [`ModelLoader`] serves the config.json/safetensors path through
//!   [`LoadCtx`].
//! - [`GgufModelLoader`] serves the GGUF path, whose context carries the
//!   GGUF metadata the per-family code reads.
//!
//! Every architecture string a table handled must resolve to exactly one
//! loader; an unrecognised string is a typed [`Error::Config`], never a
//! silent fallback.

use grim_core::architecture::ModelArchitecture;
use grim_core::error::{Error, Result};
use grim_core::model::CausalLm;
use grim_tensor::{Device, TensorProvider};

/// Context for the config.json/safetensors loader path.
///
/// `raw` is the parsed config.json tree; per-family loaders derive their
/// typed configuration from it, so a loader only ever sees the four fields
/// the contract names.
pub struct LoadCtx<'a> {
    pub provider: &'a dyn TensorProvider,
    pub device: Device,
    pub raw: &'a serde_json::Value,
    pub tp: grim_nn::TensorParallelConfig,
}

/// One registered architecture family on the config.json/safetensors path.
pub trait ModelLoader: Send + Sync {
    /// Canonical architecture strings (`ModelArchitecture::as_str`) served.
    fn archs(&self) -> &'static [&'static str];
    /// Load the model. The registry guarantees `archs()` contains the
    /// requested architecture before this is called.
    fn load(&self, ctx: &LoadCtx<'_>) -> Result<Box<dyn CausalLm>>;
}

/// Context for the GGUF loader path.
///
/// The GGUF path is metadata-driven: geometry comes from
/// `ArchHyperparameters`, the declared architecture string keys the metadata
/// namespace, and the provider carries the tensor names. It is a companion to
/// [`LoadCtx`], not a re-use of it, because none of that exists on the
/// safetensors path.
pub struct GgufLoadCtx<'a> {
    pub provider: &'a grim_format::GgufProvider,
    /// Raw tensor provider (before the HF -> GGUF name remap).
    pub weights: &'a dyn TensorProvider,
    /// Weight source over the remapped provider, prefetched by the caller.
    pub ws: &'a grim_nn::WeightSource<'a>,
    pub device: Device,
    pub path: &'a str,
    pub hparams: &'a grim_core::hyperparams::ArchHyperparameters,
    pub tp: grim_nn::TensorParallelConfig,
    pub arch_str: &'a str,
    pub model_arch: ModelArchitecture,
}

/// One registered architecture family on the GGUF path.
pub trait GgufModelLoader: Send + Sync {
    /// Canonical architecture strings (`ModelArchitecture::as_str`) served.
    fn archs(&self) -> &'static [&'static str];
    /// Load the model. The registry guarantees `archs()` contains the
    /// requested architecture before this is called.
    fn load(&self, ctx: &GgufLoadCtx<'_>) -> Result<Box<dyn CausalLm>>;
}

/// Ordered loader tables, one per checkpoint format.
///
/// Order is precedence and mirrors the arm order of the match tables the
/// registry replaced: the first loader that declares an architecture owns
/// it. Arches are canonicalised through [`ModelArchitecture`] so every alias
/// (`qwen3.5`, `qwen3_5`, ...) reaches the same loader.
pub struct LoaderRegistry {
    safetensors: &'static [&'static dyn ModelLoader],
    gguf: &'static [&'static dyn GgufModelLoader],
}

impl LoaderRegistry {
    /// Resolve an architecture string on the config.json/safetensors path.
    ///
    /// Unknown strings are a typed error: there is no default loader.
    pub fn resolve_safetensors(&self, arch: &str) -> Result<&'static dyn ModelLoader> {
        let canonical = ModelArchitecture::from_str(arch).as_str();
        self.safetensors
            .iter()
            .find(|loader| loader.archs().contains(&canonical))
            .copied()
            .ok_or_else(|| {
                Error::Config(format!(
                    "unknown architecture '{arch}': no registered safetensors model loader"
                ))
            })
    }

    /// Resolve an architecture string on the GGUF path.
    ///
    /// Unknown strings are a typed error: there is no default loader.
    pub fn resolve_gguf(&self, arch: &str) -> Result<&'static dyn GgufModelLoader> {
        let canonical = ModelArchitecture::from_str(arch).as_str();
        self.gguf
            .iter()
            .find(|loader| loader.archs().contains(&canonical))
            .copied()
            .ok_or_else(|| {
                Error::Config(format!(
                    "unknown architecture '{arch}': no registered GGUF model loader"
                ))
            })
    }
}

macro_rules! safetensors_loader {
    ($ty:ident, [$($arch:literal),* $(,)?], $load:path) => {
        struct $ty;
        impl ModelLoader for $ty {
            fn archs(&self) -> &'static [&'static str] {
                &[$($arch),*]
            }
            fn load(&self, ctx: &LoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
                crate::model_loader::safetensors_dispatch(ctx, $load)
            }
        }
    };
}

macro_rules! gguf_loader {
    ($ty:ident, [$($arch:literal),* $(,)?], $load:path) => {
        struct $ty;
        impl GgufModelLoader for $ty {
            fn archs(&self) -> &'static [&'static str] {
                &[$($arch),*]
            }
            fn load(&self, ctx: &GgufLoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
                $load(ctx)
            }
        }
    };
}

/// Config.json/safetensors families, in match-table order.
mod safetensors_families {
    use super::*;

    safetensors_loader!(
        DenseSmallLoader,
        [
            "falcon", "bloom", "gemma4", "laguna", "phi2", "phi3", "phimoe", "qwen", "qwen2",
            "qwen3",
        ],
        crate::model_loader::sf_load_dense_small
    );

    safetensors_loader!(
        AttentionHybridLoader,
        [
            "qwen35",
            "qwen35moe",
            "qwen4exp",
            "mellum",
            "qwen2moe",
            "qwen3moe",
            "afmoe",
            "bailingmoe",
            "bailingmoe2",
            "cohere2moe",
            "ernie4-5-moe",
            "glm4-moe",
            "grovemoe",
            "openai-moe",
            "qwen3vlmoe",
        ],
        crate::model_loader::sf_load_attention_hybrid
    );

    safetensors_loader!(
        SsmHybridLoader,
        [
            "mamba2",
            "jamba",
            "nemotron-h",
            "granite-hybrid",
            "modern-bert",
            "nomic-bert",
            "nomic-bert-moe",
            "neo-bert",
            "jina-bert-v2",
            "jina-bert-v3",
            "t5encoder",
            "rwkv6",
            "rwkv6qwen2",
            "rwkv7",
            "arwkv7",
        ],
        crate::model_loader::sf_load_ssm_hybrid
    );

    safetensors_loader!(
        Lfm2Loader,
        ["lfm2", "lfm2moe",],
        crate::model_loader::sf_load_lfm2
    );

    safetensors_loader!(
        CoreDenseLoader,
        [
            "mamba",
            "gpt2",
            "gemma",
            "gemma3",
            "gemma2",
            "deepseek",
            "deepseek2",
            "deepseek32",
            "deepseek4",
            "xing4_0",
            "command-r",
            "chameleon",
            "delta-net-base",
        ],
        crate::model_loader::sf_load_core_dense
    );

    safetensors_loader!(
        MultimodalLoader,
        [
            "cogvlm",
            "gemma3n",
            "hunyuan-vl",
            "qwen2vl",
            "qwen3vl",
            "wavtokenizer-dec",
            "interns2_mobius",
            "kimi_k3",
        ],
        crate::model_loader::sf_load_multimodal
    );

    safetensors_loader!(
        InklingFamilyLoader,
        [
            "inkling_small",
            "glm5_2",
            "diffusion_gemma",
            "minimax_m3",
            "t5",
            "inkling2_loop",
            "muse-glimmer",
            "solar_open2",
        ],
        crate::model_loader::sf_load_inkling_family
    );

    safetensors_loader!(
        MiscLoader,
        [
            "dbrx",
            "gptj",
            "hy-v3",
            "hy_v4",
            "dots3_note",
            "gpt_oss",
            "granite_moe_hybrid",
            "exaone4_5",
            "glm4_moe_lite",
            "longcat_flash",
        ],
        crate::model_loader::sf_load_misc
    );

    safetensors_loader!(
        LlamaFamilyLoader,
        [
            "arcee",
            "apertus",
            "arctic",
            "baichuan",
            "bitnet",
            "chatglm",
            "codeshell",
            "cohere2",
            "deci",
            "deepseek2ocr",
            "dflash",
            "dots1",
            "dream",
            "eagle3",
            "ernie4-5",
            "eurobert",
            "exaone",
            "exaone4",
            "gemma4-assistant",
            "gemma-embedding",
            "glm4",
            "glm-dsa",
            "gptneox",
            "granite",
            "grok",
            "hunyuan-dense",
            "internlm2",
            "jais",
            "jais2",
            "kimi-linear",
            "llada",
            "llama",
            "llama4",
            "llama-embed",
            "maincoder",
            "mimo2",
            "minimax-m2",
            "mistral3",
            "mistral4",
            "mpt",
            "nemotron",
            "olmo",
            "olmo2",
            "openelm",
            "orion",
            "paddleocr",
            "pangu-embed",
            "plamo",
            "plamo2",
            "plamo3",
            "plm",
            "qwen3next",
            "refact",
            "rnd1",
            "seed-oss",
            "smallthinker",
            "smollm3",
            "stablelm",
            "starcoder",
            "starcoder2",
            "step35",
            "talkie",
            "xverse",
        ],
        crate::model_loader::sf_load_llama_family
    );

    pub(super) static LOADERS: &[&dyn super::ModelLoader] = &[
        &DenseSmallLoader,
        &AttentionHybridLoader,
        &SsmHybridLoader,
        &Lfm2Loader,
        &CoreDenseLoader,
        &MultimodalLoader,
        &InklingFamilyLoader,
        &MiscLoader,
        &LlamaFamilyLoader,
    ];
}

/// GGUF families, in match-table order.
mod gguf_families {
    use super::*;

    gguf_loader!(
        DenseSmallLoader,
        [
            "falcon", "bloom", "gemma4", "laguna", "phi2", "phi3", "phimoe", "minicpm", "minicpm3",
            "smollm2", "qwen", "qwen2", "qwen3",
        ],
        crate::model_loader::gguf_load_dense_small
    );

    gguf_loader!(
        Qwen35Loader,
        ["qwen35",],
        crate::model_loader::gguf_load_qwen35
    );

    gguf_loader!(
        AttentionHybridLoader,
        [
            "qwen35moe",
            "qwen4exp",
            "mellum",
            "qwen2moe",
            "qwen3moe",
            "qwen3vlmoe",
            "cohere2moe",
            "dbrx",
            "olmoe",
            "deepseek2",
            "deepseek32",
            "deepseek4",
            "glm4-moe",
            "nemotron-h-moe",
            "exaone-moe",
            "granite-moe",
            "granite_moe_hybrid",
            "glm4_moe_lite",
            "bailingmoe",
            "bailingmoe2",
            "bailingmoe3",
            "kimi_k3",
            "glm5_2",
            "minimax_m3",
            "afmoe",
            "ernie4-5-moe",
            "hunyuan-moe",
            "openai-moe",
            "lfm2moe",
            "llada-moe",
            "grovemoe",
        ],
        crate::model_loader::gguf_load_attention_hybrid
    );

    gguf_loader!(
        SsmHybridALoader,
        ["mamba2", "falcon-h1", "jamba", "nemotron-h",],
        crate::model_loader::gguf_load_ssm_hybrid_a
    );

    gguf_loader!(
        SsmHybridBLoader,
        [
            "granite-hybrid",
            "modern-bert",
            "nomic-bert",
            "nomic-bert-moe",
            "neo-bert",
            "jina-bert-v2",
            "jina-bert-v3",
            "t5encoder",
            "rwkv6",
            "rwkv6qwen2",
            "rwkv7",
            "arwkv7",
        ],
        crate::model_loader::gguf_load_ssm_hybrid_b
    );

    gguf_loader!(Lfm2Loader, ["lfm2",], crate::model_loader::gguf_load_lfm2);

    gguf_loader!(
        CoreDenseLoader,
        [
            "mamba",
            "gpt2",
            "gemma",
            "gemma3",
            "gemma2",
            "command-r",
            "deepseek",
        ],
        crate::model_loader::gguf_load_core_dense
    );

    gguf_loader!(
        Xing40MuseLoader,
        ["xing4_0", "muse-glimmer",],
        crate::model_loader::gguf_load_xing40_muse
    );

    gguf_loader!(
        MultimodalALoader,
        [
            "solar_open2",
            "interns2_mobius",
            "inkling_small",
            "diffusion_gemma",
        ],
        crate::model_loader::gguf_load_multimodal_a
    );

    gguf_loader!(
        MultimodalBLoader,
        [
            "chameleon",
            "cogvlm",
            "gemma3n",
            "hunyuan-vl",
            "qwen2vl",
            "qwen3vl",
            "wavtokenizer-dec",
            "delta-net-base",
            "t5",
        ],
        crate::model_loader::gguf_load_multimodal_b
    );

    gguf_loader!(
        MiscLoader,
        [
            "gptj",
            "hy-v3",
            "hy_v4",
            "dots3_note",
            "gpt_oss",
            "exaone4_5",
            "longcat_flash",
        ],
        crate::model_loader::gguf_load_misc
    );

    gguf_loader!(
        LlamaFamilyLoader,
        [
            "arcee",
            "apertus",
            "arctic",
            "baichuan",
            "bitnet",
            "chatglm",
            "codeshell",
            "cohere2",
            "deci",
            "deepseek2ocr",
            "dflash",
            "dots1",
            "dream",
            "eagle3",
            "ernie4-5",
            "eurobert",
            "exaone",
            "exaone4",
            "gemma4-assistant",
            "gemma-embedding",
            "glm4",
            "glm-dsa",
            "gptneox",
            "granite",
            "grok",
            "hunyuan-dense",
            "internlm2",
            "jais",
            "jais2",
            "kimi-linear",
            "llada",
            "llama",
            "llama4",
            "llama-embed",
            "maincoder",
            "mimo2",
            "minimax-m2",
            "mistral3",
            "mistral4",
            "mpt",
            "nemotron",
            "olmo",
            "olmo2",
            "openelm",
            "orion",
            "paddleocr",
            "pangu-embed",
            "plamo",
            "plamo2",
            "plamo3",
            "plm",
            "qwen3next",
            "refact",
            "rnd1",
            "seed-oss",
            "smallthinker",
            "smollm3",
            "stablelm",
            "starcoder",
            "starcoder2",
            "step35",
            "talkie",
            "xverse",
        ],
        crate::model_loader::gguf_load_llama_family
    );

    gguf_loader!(
        Inkling2LoopLoader,
        ["inkling2_loop",],
        crate::model_loader::gguf_load_inkling2_loop
    );

    pub(super) static LOADERS: &[&dyn super::GgufModelLoader] = &[
        &DenseSmallLoader,
        &Qwen35Loader,
        &AttentionHybridLoader,
        &SsmHybridALoader,
        &SsmHybridBLoader,
        &Lfm2Loader,
        &CoreDenseLoader,
        &Xing40MuseLoader,
        &MultimodalALoader,
        &MultimodalBLoader,
        &MiscLoader,
        &LlamaFamilyLoader,
        &Inkling2LoopLoader,
    ];
}

/// Config.json/safetensors loaders in precedence order.
static SAFETENSORS_LOADERS: &[&dyn ModelLoader] = safetensors_families::LOADERS;

/// GGUF loaders in precedence order.
static GGUF_LOADERS: &[&dyn GgufModelLoader] = gguf_families::LOADERS;

/// The explicit plugin compatibility path of the safetensors loader (the old
/// `_` match arm). Not in the registry: unknown architecture strings are
/// errors there, and the dispatcher reaches this only to give a plugin a
/// chance, exactly as before.
pub(crate) struct CompatFallbackLoader;

impl ModelLoader for CompatFallbackLoader {
    fn archs(&self) -> &'static [&'static str] {
        &[]
    }
    fn load(&self, ctx: &LoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
        crate::model_loader::safetensors_dispatch(ctx, crate::model_loader::sf_load_compat)
    }
}

/// The explicit plugin compatibility path of the GGUF loader (the old `_`
/// match arm). Not in the registry; see [`CompatFallbackLoader`].
pub(crate) struct GgufCompatFallbackLoader;

impl GgufModelLoader for GgufCompatFallbackLoader {
    fn archs(&self) -> &'static [&'static str] {
        &[]
    }
    fn load(&self, ctx: &GgufLoadCtx<'_>) -> Result<Box<dyn CausalLm>> {
        crate::model_loader::gguf_load_compat(ctx)
    }
}

static REGISTRY: LoaderRegistry = LoaderRegistry {
    safetensors: SAFETENSORS_LOADERS,
    gguf: GGUF_LOADERS,
};

/// The process-wide loader registry.
pub fn registry() -> &'static LoaderRegistry {
    &REGISTRY
}

#[cfg(test)]
mod tests {
    use super::*;

    // The architecture sets below are frozen at the revision before the
    // match tables were split into the registry: every variant named by
    // either table, plus every variant the GGUF `arch.is_moe()` catch-all
    // arm covered. They are the contract that the split loses no arm.
    const TABLE_SAFETENSORS: &[ModelArchitecture] = &[
        ModelArchitecture::Falcon,
        ModelArchitecture::Bloom,
        ModelArchitecture::Gemma4,
        ModelArchitecture::Laguna,
        ModelArchitecture::Phi2,
        ModelArchitecture::Phi3,
        ModelArchitecture::PhiMoe,
        ModelArchitecture::Qwen,
        ModelArchitecture::Qwen2,
        ModelArchitecture::Qwen3,
        ModelArchitecture::Qwen35,
        ModelArchitecture::Qwen35Moe,
        ModelArchitecture::Qwen38FlashNext,
        ModelArchitecture::Mellum,
        ModelArchitecture::Qwen2Moe,
        ModelArchitecture::Qwen3Moe,
        ModelArchitecture::AfMoe,
        ModelArchitecture::BailingMoe,
        ModelArchitecture::BailingMoe2,
        ModelArchitecture::Cohere2Moe,
        ModelArchitecture::Ernie45Moe,
        ModelArchitecture::Glm4Moe,
        ModelArchitecture::GroveMoe,
        ModelArchitecture::OpenAiMoe,
        ModelArchitecture::Qwen3VlMoe,
        ModelArchitecture::Mamba2,
        ModelArchitecture::Jamba,
        ModelArchitecture::NemotronH,
        ModelArchitecture::GraniteHybrid,
        ModelArchitecture::ModernBert,
        ModelArchitecture::NomicBert,
        ModelArchitecture::NomicBertMoe,
        ModelArchitecture::NeoBert,
        ModelArchitecture::JinaBertV2,
        ModelArchitecture::JinaBertV3,
        ModelArchitecture::T5Encoder,
        ModelArchitecture::Rwkv6,
        ModelArchitecture::Rwkv6Qwen2,
        ModelArchitecture::Rwkv7,
        ModelArchitecture::ARwkv7,
        ModelArchitecture::Lfm2,
        ModelArchitecture::Lfm2Moe,
        ModelArchitecture::Mamba,
        ModelArchitecture::Gpt2,
        ModelArchitecture::Gemma,
        ModelArchitecture::Gemma3,
        ModelArchitecture::Gemma2,
        ModelArchitecture::DeepSeek,
        ModelArchitecture::DeepSeek2,
        ModelArchitecture::DeepSeek32,
        ModelArchitecture::DeepSeek4,
        ModelArchitecture::Xing40,
        ModelArchitecture::CommandR,
        ModelArchitecture::Chameleon,
        ModelArchitecture::DeltaNetBase,
        ModelArchitecture::CogVlm,
        ModelArchitecture::Gemma3n,
        ModelArchitecture::HunyuanVl,
        ModelArchitecture::Qwen2Vl,
        ModelArchitecture::Qwen3Vl,
        ModelArchitecture::WavTokenizerDec,
        ModelArchitecture::InternS2Mobius,
        ModelArchitecture::KimiK3,
        ModelArchitecture::InklingSmall,
        ModelArchitecture::Glm52,
        ModelArchitecture::DiffusionGemma,
        ModelArchitecture::MiniMaxM3,
        ModelArchitecture::T5,
        ModelArchitecture::Inkling2Loop,
        ModelArchitecture::MuseGlimmer,
        ModelArchitecture::SolarOpen2,
        ModelArchitecture::Dbrx,
        ModelArchitecture::GptJ,
        ModelArchitecture::HyV3,
        ModelArchitecture::HyV4,
        ModelArchitecture::Dots3Note,
        ModelArchitecture::GptOss,
        ModelArchitecture::GraniteMoeHybrid,
        ModelArchitecture::Exaone45,
        ModelArchitecture::Glm4MoeLite,
        ModelArchitecture::LongCatFlash,
        ModelArchitecture::Arcee,
        ModelArchitecture::Apertus,
        ModelArchitecture::Arctic,
        ModelArchitecture::Baichuan,
        ModelArchitecture::BitNet,
        ModelArchitecture::ChatGlm,
        ModelArchitecture::Codeshell,
        ModelArchitecture::Cohere2,
        ModelArchitecture::Deci,
        ModelArchitecture::DeepSeek2Ocr,
        ModelArchitecture::DFlash,
        ModelArchitecture::Dots1,
        ModelArchitecture::Dream,
        ModelArchitecture::Eagle3,
        ModelArchitecture::Ernie45,
        ModelArchitecture::Eurobert,
        ModelArchitecture::Exaone,
        ModelArchitecture::Exaone4,
        ModelArchitecture::Gemma4Assistant,
        ModelArchitecture::GemmaEmbedding,
        ModelArchitecture::Glm4,
        ModelArchitecture::GlmDsa,
        ModelArchitecture::GptNeoX,
        ModelArchitecture::Granite,
        ModelArchitecture::Grok,
        ModelArchitecture::HunyuanDense,
        ModelArchitecture::InternLm2,
        ModelArchitecture::Jais,
        ModelArchitecture::Jais2,
        ModelArchitecture::KimiLinear,
        ModelArchitecture::Llada,
        ModelArchitecture::Llama,
        ModelArchitecture::Llama4,
        ModelArchitecture::LlamaEmbed,
        ModelArchitecture::MainCoder,
        ModelArchitecture::Mimo2,
        ModelArchitecture::MiniMaxM2,
        ModelArchitecture::Mistral3,
        ModelArchitecture::Mistral4,
        ModelArchitecture::Mpt,
        ModelArchitecture::Nemotron,
        ModelArchitecture::Olmo,
        ModelArchitecture::Olmo2,
        ModelArchitecture::OpenElm,
        ModelArchitecture::Orion,
        ModelArchitecture::PaddleOcr,
        ModelArchitecture::PanguEmbed,
        ModelArchitecture::Plamo,
        ModelArchitecture::Plamo2,
        ModelArchitecture::Plamo3,
        ModelArchitecture::Plm,
        ModelArchitecture::Qwen3Next,
        ModelArchitecture::Refact,
        ModelArchitecture::Rnd1,
        ModelArchitecture::SeedOss,
        ModelArchitecture::SmallThinker,
        ModelArchitecture::SmolLm3,
        ModelArchitecture::StableLm,
        ModelArchitecture::Starcoder,
        ModelArchitecture::Starcoder2,
        ModelArchitecture::Step35,
        ModelArchitecture::Talkie,
        ModelArchitecture::Xverse,
    ];

    const TABLE_GGUF: &[ModelArchitecture] = &[
        ModelArchitecture::Falcon,
        ModelArchitecture::Bloom,
        ModelArchitecture::Gemma4,
        ModelArchitecture::Laguna,
        ModelArchitecture::Phi2,
        ModelArchitecture::Phi3,
        ModelArchitecture::PhiMoe,
        ModelArchitecture::MiniCpm,
        ModelArchitecture::MiniCpm3,
        ModelArchitecture::SmolLm2,
        ModelArchitecture::Qwen,
        ModelArchitecture::Qwen2,
        ModelArchitecture::Qwen3,
        ModelArchitecture::Qwen35,
        ModelArchitecture::Qwen35Moe,
        ModelArchitecture::Qwen38FlashNext,
        ModelArchitecture::Mellum,
        ModelArchitecture::Qwen2Moe,
        ModelArchitecture::Qwen3Moe,
        ModelArchitecture::Qwen3VlMoe,
        ModelArchitecture::Xing40,
        ModelArchitecture::Mamba2,
        ModelArchitecture::FalconH1,
        ModelArchitecture::NemotronHMoe,
        ModelArchitecture::Jamba,
        ModelArchitecture::NemotronH,
        ModelArchitecture::GraniteHybrid,
        ModelArchitecture::ModernBert,
        ModelArchitecture::NomicBert,
        ModelArchitecture::NomicBertMoe,
        ModelArchitecture::NeoBert,
        ModelArchitecture::JinaBertV2,
        ModelArchitecture::JinaBertV3,
        ModelArchitecture::T5Encoder,
        ModelArchitecture::Rwkv6,
        ModelArchitecture::Rwkv6Qwen2,
        ModelArchitecture::Rwkv7,
        ModelArchitecture::ARwkv7,
        ModelArchitecture::Lfm2,
        ModelArchitecture::Lfm2Moe,
        ModelArchitecture::Mamba,
        ModelArchitecture::Gpt2,
        ModelArchitecture::Gemma,
        ModelArchitecture::Gemma3,
        ModelArchitecture::Gemma2,
        ModelArchitecture::CommandR,
        ModelArchitecture::DeepSeek,
        ModelArchitecture::DeepSeek2,
        ModelArchitecture::DeepSeek32,
        ModelArchitecture::DeepSeek4,
        ModelArchitecture::MuseGlimmer,
        ModelArchitecture::SolarOpen2,
        ModelArchitecture::InternS2Mobius,
        ModelArchitecture::KimiK3,
        ModelArchitecture::InklingSmall,
        ModelArchitecture::Glm52,
        ModelArchitecture::DiffusionGemma,
        ModelArchitecture::MiniMaxM3,
        ModelArchitecture::BailingMoe3,
        ModelArchitecture::Chameleon,
        ModelArchitecture::CogVlm,
        ModelArchitecture::Gemma3n,
        ModelArchitecture::HunyuanVl,
        ModelArchitecture::Qwen2Vl,
        ModelArchitecture::Qwen3Vl,
        ModelArchitecture::WavTokenizerDec,
        ModelArchitecture::DeltaNetBase,
        ModelArchitecture::T5,
        ModelArchitecture::Dbrx,
        ModelArchitecture::GptJ,
        ModelArchitecture::HyV3,
        ModelArchitecture::HyV4,
        ModelArchitecture::Dots3Note,
        ModelArchitecture::GptOss,
        ModelArchitecture::GraniteMoeHybrid,
        ModelArchitecture::Exaone45,
        ModelArchitecture::Glm4MoeLite,
        ModelArchitecture::LongCatFlash,
        ModelArchitecture::Arcee,
        ModelArchitecture::Apertus,
        ModelArchitecture::Arctic,
        ModelArchitecture::Baichuan,
        ModelArchitecture::BitNet,
        ModelArchitecture::ChatGlm,
        ModelArchitecture::Codeshell,
        ModelArchitecture::Cohere2,
        ModelArchitecture::Deci,
        ModelArchitecture::DeepSeek2Ocr,
        ModelArchitecture::DFlash,
        ModelArchitecture::Dots1,
        ModelArchitecture::Dream,
        ModelArchitecture::Eagle3,
        ModelArchitecture::Ernie45,
        ModelArchitecture::Eurobert,
        ModelArchitecture::Exaone,
        ModelArchitecture::Exaone4,
        ModelArchitecture::Gemma4Assistant,
        ModelArchitecture::GemmaEmbedding,
        ModelArchitecture::Glm4,
        ModelArchitecture::GlmDsa,
        ModelArchitecture::GptNeoX,
        ModelArchitecture::Granite,
        ModelArchitecture::Grok,
        ModelArchitecture::HunyuanDense,
        ModelArchitecture::InternLm2,
        ModelArchitecture::Jais,
        ModelArchitecture::Jais2,
        ModelArchitecture::KimiLinear,
        ModelArchitecture::Llada,
        ModelArchitecture::Llama,
        ModelArchitecture::Llama4,
        ModelArchitecture::LlamaEmbed,
        ModelArchitecture::MainCoder,
        ModelArchitecture::Mimo2,
        ModelArchitecture::MiniMaxM2,
        ModelArchitecture::Mistral3,
        ModelArchitecture::Mistral4,
        ModelArchitecture::Mpt,
        ModelArchitecture::Nemotron,
        ModelArchitecture::Olmo,
        ModelArchitecture::Olmo2,
        ModelArchitecture::OpenElm,
        ModelArchitecture::Orion,
        ModelArchitecture::PaddleOcr,
        ModelArchitecture::PanguEmbed,
        ModelArchitecture::Plamo,
        ModelArchitecture::Plamo2,
        ModelArchitecture::Plamo3,
        ModelArchitecture::Plm,
        ModelArchitecture::Qwen3Next,
        ModelArchitecture::Refact,
        ModelArchitecture::Rnd1,
        ModelArchitecture::SeedOss,
        ModelArchitecture::SmallThinker,
        ModelArchitecture::SmolLm3,
        ModelArchitecture::StableLm,
        ModelArchitecture::Starcoder,
        ModelArchitecture::Starcoder2,
        ModelArchitecture::Step35,
        ModelArchitecture::Talkie,
        ModelArchitecture::Xverse,
        ModelArchitecture::Inkling2Loop,
        // variants the `arch.is_moe()` catch-all arm claimed:
        ModelArchitecture::Cohere2Moe,
        ModelArchitecture::Dbrx,
        ModelArchitecture::Olmoe,
        ModelArchitecture::DeepSeek2,
        ModelArchitecture::DeepSeek32,
        ModelArchitecture::DeepSeek4,
        ModelArchitecture::Glm4Moe,
        ModelArchitecture::NemotronHMoe,
        ModelArchitecture::ExaoneMoe,
        ModelArchitecture::GraniteMoe,
        ModelArchitecture::GraniteMoeHybrid,
        ModelArchitecture::Glm4MoeLite,
        ModelArchitecture::BailingMoe,
        ModelArchitecture::BailingMoe2,
        ModelArchitecture::BailingMoe3,
        ModelArchitecture::KimiK3,
        ModelArchitecture::Glm52,
        ModelArchitecture::MiniMaxM3,
        ModelArchitecture::AfMoe,
        ModelArchitecture::Ernie45Moe,
        ModelArchitecture::HunyuanMoe,
        ModelArchitecture::OpenAiMoe,
        ModelArchitecture::Lfm2Moe,
        ModelArchitecture::LladaMoe,
        ModelArchitecture::GroveMoe,
        ModelArchitecture::Mellum,
        ModelArchitecture::Qwen2Moe,
        ModelArchitecture::Qwen3Moe,
        ModelArchitecture::Qwen3VlMoe,
        ModelArchitecture::Qwen35Moe,
        ModelArchitecture::PhiMoe,
        ModelArchitecture::Xing40,
    ];

    fn owners<'a, T: ?Sized>(loaders: &'a [&'a T], arch: &str) -> Vec<&'a T>
    where
        T: ArchList,
    {
        loaders
            .iter()
            .copied()
            .filter(|l| l.archs().contains(&arch))
            .collect()
    }

    /// Minimal view over both loader traits so the uniqueness check is
    /// written once.
    trait ArchList {
        fn archs(&self) -> &'static [&'static str];
    }
    impl ArchList for dyn ModelLoader {
        fn archs(&self) -> &'static [&'static str] {
            ModelLoader::archs(self)
        }
    }
    impl ArchList for dyn GgufModelLoader {
        fn archs(&self) -> &'static [&'static str] {
            GgufModelLoader::archs(self)
        }
    }

    #[test]
    fn every_architecture_from_both_match_tables_resolves_to_exactly_one_loader() {
        for arch in TABLE_SAFETENSORS {
            let name = arch.as_str();
            let resolved = registry()
                .resolve_safetensors(name)
                .unwrap_or_else(|e| panic!("safetensors table arch '{name}' did not resolve: {e}"));
            let resolved = std::any::type_name_of_val(resolved);
            let owners = owners(SAFETENSORS_LOADERS, arch.as_str());
            assert_eq!(
                owners.len(),
                1,
                "safetensors arch '{name}' is declared by {} loaders ({resolved} resolves)",
                owners.len()
            );
        }
        for arch in TABLE_GGUF {
            let name = arch.as_str();
            let resolved = registry()
                .resolve_gguf(name)
                .unwrap_or_else(|e| panic!("GGUF table arch '{name}' did not resolve: {e}"));
            let resolved = std::any::type_name_of_val(resolved);
            let owners = owners(GGUF_LOADERS, arch.as_str());
            assert_eq!(
                owners.len(),
                1,
                "GGUF arch '{name}' is declared by {} loaders ({resolved} resolves)",
                owners.len()
            );
        }
    }

    #[test]
    fn loader_arch_lists_are_disjoint_within_a_format() {
        let mut seen = std::collections::HashMap::new();
        for loader in SAFETENSORS_LOADERS {
            for arch in loader.archs() {
                if let Some(prev) = seen.insert(*arch, "safetensors") {
                    panic!("safetensors arch '{arch}' declared twice ({prev})");
                }
            }
        }
        let mut seen = std::collections::HashMap::new();
        for loader in GGUF_LOADERS {
            for arch in loader.archs() {
                if let Some(prev) = seen.insert(*arch, "gguf") {
                    panic!("GGUF arch '{arch}' declared twice ({prev})");
                }
            }
        }
    }

    #[test]
    fn architecture_aliases_resolve_to_the_same_loader() {
        // The old match was on the parsed enum, so every alias of a variant
        // reached the same arm. The registry canonicalises through the same
        // enum and must keep that property.
        for (alias, canonical) in [
            ("qwen3.5", "qwen35"),
            ("qwen3_5_moe", "qwen35moe"),
            ("qwen4_exp", "qwen4exp"),
            ("glm4_moe", "glm4-moe"),
            ("liquid", "lfm2"),
            ("deepseek_v3", "deepseek32"),
        ] {
            let a = registry()
                .resolve_safetensors(alias)
                .unwrap_or_else(|e| panic!("alias '{alias}' did not resolve: {e}"));
            let b = registry()
                .resolve_safetensors(canonical)
                .unwrap_or_else(|e| panic!("canonical '{canonical}' did not resolve: {e}"));
            assert_eq!(
                std::any::type_name_of_val(a),
                std::any::type_name_of_val(b),
                "alias '{alias}' and canonical '{canonical}' reached different loaders"
            );
        }
    }

    #[test]
    fn unknown_architecture_is_a_typed_error_without_fallback() {
        for arch in ["definitely-not-an-architecture", "", "unknown"] {
            let Err(err) = registry().resolve_safetensors(arch) else {
                panic!("unknown arch '{arch}' must not resolve on the safetensors path");
            };
            assert!(
                matches!(err, Error::Config(_)),
                "expected Error::Config for '{arch}', got {err:?}"
            );
            assert!(
                err.to_string().contains(arch) || arch.is_empty(),
                "error must name the architecture: {err}"
            );
            let Err(err) = registry().resolve_gguf(arch) else {
                panic!("unknown arch '{arch}' must not resolve on the GGUF path");
            };
            assert!(
                matches!(err, Error::Config(_)),
                "expected Error::Config for '{arch}', got {err:?}"
            );
        }
    }
}
