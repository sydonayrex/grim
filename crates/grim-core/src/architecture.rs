//! Centralized model architecture enumeration and tensor naming registry for Grim.
//! Provides `ModelArchitecture` matching llama.cpp specifications and a unified `TensorNamingRegistry` for translating tensor names across GGUF,.

use crate::model::ModalityHint;
use std::collections::HashMap;

/// Comprehensive enumeration of model architectures supported by llama.cpp and Grim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ModelArchitecture {
    Llama,
    Llama4,
    Deci,
    Falcon,
    Baichuan,
    Grok,
    Gpt2,
    GptJ,
    GptNeoX,
    Mpt,
    Starcoder,
    Refact,
    Bert,
    ModernBert,
    NomicBert,
    NomicBertMoe,
    NeoBert,
    JinaBertV2,
    JinaBertV3,
    Eurobert,
    Bloom,
    StableLm,
    Qwen,
    Qwen2,
    Qwen2Moe,
    Qwen2Vl,
    Qwen3,
    Qwen3Moe,
    Qwen3Next,
    Qwen3Vl,
    Qwen3VlMoe,
    Qwen35,
    Qwen35Moe,
    Qwen38FlashNext,
    Phi2,
    Phi3,
    PhiMoe,
    Plamo,
    Plamo2,
    Plamo3,
    Codeshell,
    Orion,
    InternLm2,
    MiniCpm,
    MiniCpm3,
    Gemma,
    Gemma2,
    Gemma3,
    Gemma3n,
    Gemma4,
    Gemma4Assistant,
    GemmaEmbedding,
    Starcoder2,
    Mamba,
    Mamba2,
    Jamba,
    FalconH1,
    Xverse,
    CommandR,
    Cohere2,
    Cohere2Moe,
    Dbrx,
    Olmo,
    Olmo2,
    Olmoe,
    OpenElm,
    Arctic,
    DeepSeek,
    DeepSeek2,
    DeepSeek2Ocr,
    DeepSeek32,
    DeepSeek4,
    ChatGlm,
    Glm4,
    Glm4Moe,
    GlmDsa,
    BitNet,
    T5,
    T5Encoder,
    Jais,
    Jais2,
    Nemotron,
    NemotronH,
    NemotronHMoe,
    Exaone,
    Exaone4,
    ExaoneMoe,
    Rwkv6,
    Rwkv6Qwen2,
    Rwkv7,
    ARwkv7,
    Granite,
    GraniteMoe,
    GraniteHybrid,
    Chameleon,
    WavTokenizerDec,
    Whisper,
    Kokoro,
    StyleTts2,
    Vocos,
    DiT,
    Plm,
    BailingMoe,
    BailingMoe2,
    BailingMoe3,
    Dots1,
    Arcee,
    AfMoe,
    Laguna,
    Ernie45,
    Ernie45Moe,
    HunyuanMoe,
    HunyuanDense,
    HunyuanVl,
    HyV3,
    SmolLm2,
    SmolLm3,
    OpenAiMoe,
    Lfm2,
    Lfm2Moe,
    Dream,
    SmallThinker,
    Llada,
    LladaMoe,
    SeedOss,
    GroveMoe,
    Apertus,
    MiniMaxM2,
    CogVlm,
    Rnd1,
    PanguEmbed,
    Mistral3,
    Mistral4,
    PaddleOcr,
    Mimo2,
    Step35,
    LlamaEmbed,
    MainCoder,
    KimiLinear,
    Talkie,
    Mellum,
    Eagle3,
    DFlash,
    DeltaNetBase,
    InternS2Mobius,
    KimiK3,
    InklingSmall,
    Inkling2Loop,
    Glm52,
    DiffusionGemma,
    MiniMaxM3,
    MuseGlimmer,
    SolarOpen2,
    GptOss,
    GraniteMoeHybrid,
    Exaone45,
    Glm4MoeLite,
    LongCatFlash,
    HyV4,
    Dots3Note,
    Xing40,
    Unknown,
}

impl ModelArchitecture {
    /// Parse string identifier into `ModelArchitecture` enum variant.
    /// Matches GGUF `general.architecture` strings and HuggingFace `model_type` values.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        let s_lower = s.to_lowercase();
        match s_lower.as_str() {
            "llama" => Self::Llama,
            "llama4" => Self::Llama4,
            "deci" => Self::Deci,
            "falcon" => Self::Falcon,
            "baichuan" => Self::Baichuan,
            "grok" => Self::Grok,
            "gpt2" => Self::Gpt2,
            "gptj" | "gpt-j" => Self::GptJ,
            "gptneox" | "gpt-neox" => Self::GptNeoX,
            "mpt" => Self::Mpt,
            "starcoder" => Self::Starcoder,
            "refact" => Self::Refact,
            "bert" => Self::Bert,
            "modern-bert" | "modernbert" => Self::ModernBert,
            "nomic-bert" | "nomic_bert" => Self::NomicBert,
            "nomic-bert-moe" => Self::NomicBertMoe,
            "neo-bert" | "neobert" => Self::NeoBert,
            "jina-bert-v2" => Self::JinaBertV2,
            "jina-bert-v3" => Self::JinaBertV3,
            "eurobert" => Self::Eurobert,
            "bloom" => Self::Bloom,
            "stablelm" => Self::StableLm,
            "qwen" => Self::Qwen,
            "qwen2" => Self::Qwen2,
            "qwen2moe" | "qwen2_moe" => Self::Qwen2Moe,
            "qwen2vl" | "qwen2_vl" => Self::Qwen2Vl,
            "qwen3" => Self::Qwen3,
            "qwen3moe" => Self::Qwen3Moe,
            "qwen3next" => Self::Qwen3Next,
            "qwen3vl" => Self::Qwen3Vl,
            "qwen3vlmoe" => Self::Qwen3VlMoe,
            "qwen35" | "qwen3.5" | "qwen3_5" => Self::Qwen35,
            "qwen35moe" | "qwen3_5_moe" | "qwen3_5_moe_text" => Self::Qwen35Moe,
            "qwen38flashnext" | "qwen3_8_flash_next" | "qwen3.8-flash-next" | "qwen4_exp"
            | "qwen4exp" | "qwen4_moe" | "qwen4_moe_text" => Self::Qwen38FlashNext,
            "phi" | "phi2" | "phi-2" => Self::Phi2,
            "phi3" | "phi-3" | "phishort" => Self::Phi3,
            "phimoe" => Self::PhiMoe,
            "plamo" => Self::Plamo,
            "plamo2" => Self::Plamo2,
            "plamo3" => Self::Plamo3,
            "codeshell" => Self::Codeshell,
            "orion" => Self::Orion,
            "internlm2" | "internlm" => Self::InternLm2,
            "minicpm" => Self::MiniCpm,
            "minicpm3" => Self::MiniCpm3,
            "gemma" => Self::Gemma,
            "gemma2" => Self::Gemma2,
            "gemma3" => Self::Gemma3,
            "gemma3n" => Self::Gemma3n,
            "gemma4" => Self::Gemma4,
            "gemma4-assistant" => Self::Gemma4Assistant,
            "gemma-embedding" => Self::GemmaEmbedding,
            "starcoder2" => Self::Starcoder2,
            "mamba" => Self::Mamba,
            "mamba2" => Self::Mamba2,
            "jamba" => Self::Jamba,
            "falcon-h1" => Self::FalconH1,
            "xverse" => Self::Xverse,
            "command-r" => Self::CommandR,
            "cohere2" => Self::Cohere2,
            "cohere2moe" => Self::Cohere2Moe,
            "dbrx" => Self::Dbrx,
            "olmo" => Self::Olmo,
            "olmo2" => Self::Olmo2,
            "olmoe" => Self::Olmoe,
            "openelm" => Self::OpenElm,
            "arctic" => Self::Arctic,
            "deepseek" => Self::DeepSeek,
            "deepseek2" | "deepseek_v2" => Self::DeepSeek2,
            "deepseek2ocr" => Self::DeepSeek2Ocr,
            "deepseek32" | "deepseek_v3" => Self::DeepSeek32,
            "deepseek4" | "deepseek_v4" | "deepseek_r1" => Self::DeepSeek4,
            "chatglm" => Self::ChatGlm,
            "glm4" => Self::Glm4,
            "glm4moe" | "glm4_moe" => Self::Glm4Moe,
            "glm-dsa" => Self::GlmDsa,
            "bitnet" => Self::BitNet,
            "t5" => Self::T5,
            "t5encoder" => Self::T5Encoder,
            "jais" => Self::Jais,
            "jais2" => Self::Jais2,
            "nemotron" => Self::Nemotron,
            "nemotron-h" | "nemotron_h" => Self::NemotronH,
            "nemotron-h-moe" | "nemotron_h_moe" | "nemotronhmoe" | "nemotronhforcausallm" => {
                Self::NemotronHMoe
            }
            "exaone" => Self::Exaone,
            "exaone4" => Self::Exaone4,
            "exaone-moe" => Self::ExaoneMoe,
            "rwkv6" | "rwkv" => Self::Rwkv6,
            "rwkv6qwen2" => Self::Rwkv6Qwen2,
            "rwkv7" => Self::Rwkv7,
            "arwkv7" => Self::ARwkv7,
            "granite" => Self::Granite,
            "granite-moe" => Self::GraniteMoe,
            "granite-hybrid" => Self::GraniteHybrid,
            "chameleon" => Self::Chameleon,
            "wavtokenizer-dec" | "wavtokenizer_dec" | "wavtokenizer" => Self::WavTokenizerDec,
            "whisper" => Self::Whisper,
            "kokoro" => Self::Kokoro,
            "styletts2" | "style-tts2" | "style_tts2" => Self::StyleTts2,
            "vocos" => Self::Vocos,
            // MeanVC2 and other flow-matching voice models declare
            // `"model_type": "DiT"` in their config.json.
            "dit" => Self::DiT,
            "plm" => Self::Plm,
            "bailingmoe" => Self::BailingMoe,
            "bailingmoe2" => Self::BailingMoe2,
            "bailingmoe3" | "bailing_hybrid" => Self::BailingMoe3,
            "dots1" => Self::Dots1,
            "arcee" => Self::Arcee,
            "afmoe" => Self::AfMoe,
            "laguna" => Self::Laguna,
            "ernie4-5" => Self::Ernie45,
            "dflash" => Self::DFlash,
            "ernie4-5-moe" => Self::Ernie45Moe,
            "glm4-moe" => Self::Glm4Moe,
            "grovemoe" => Self::GroveMoe,
            "hy-v3" => Self::HyV3,
            "maincoder" => Self::MainCoder,
            "openai-moe" => Self::OpenAiMoe,
            "smallthinker" => Self::SmallThinker,
            "smollm2" => Self::SmolLm2,
            "smollm3" => Self::SmolLm3,
            "hunyuan-moe" => Self::HunyuanMoe,
            "hunyuan-dense" => Self::HunyuanDense,
            "hunyuan-vl" => Self::HunyuanVl,
            "lfm2" | "liquid" | "lfm2grave" => Self::Lfm2,
            "lfm2moe" => Self::Lfm2Moe,
            "dream" => Self::Dream,
            "llada" => Self::Llada,
            "llada-moe" => Self::LladaMoe,
            "seed-oss" => Self::SeedOss,
            "apertus" => Self::Apertus,
            "minimax-m2" => Self::MiniMaxM2,
            "cogvlm" => Self::CogVlm,
            "rnd1" => Self::Rnd1,
            "pangu-embed" => Self::PanguEmbed,
            "mistral3" => Self::Mistral3,
            "mistral4" => Self::Mistral4,
            "paddleocr" => Self::PaddleOcr,
            "mimo2" => Self::Mimo2,
            "step35" => Self::Step35,
            "llama-embed" => Self::LlamaEmbed,
            "kimi-linear" => Self::KimiLinear,
            "talkie" => Self::Talkie,
            "mellum" => Self::Mellum,
            "eagle3" => Self::Eagle3,
            "interns2_mobius" | "interns2-mobius" | "intern_s2_mobius" => Self::InternS2Mobius,
            "kimi-k3" | "kimi_k3" | "kimik3" => Self::KimiK3,
            "inkling-small" | "inkling_small" | "inklingsmall" | "inkling" => Self::InklingSmall,
            "inkling2-loop" | "inkling2_loop" | "inkling2loop" => Self::Inkling2Loop,
            "glm5_2" | "glm5-2" | "glm-5.2" | "glm5.2" | "glm52" => Self::Glm52,
            "diffusion_gemma" | "diffusion-gemma" | "diffusiongemma" => Self::DiffusionGemma,
            "minimax-m3" | "minimax_m3" | "minimaxm3" => Self::MiniMaxM3,
            "delta_net_base" | "delta-net-base" | "delta_net" | "deltanet" => Self::DeltaNetBase,
            "muse-glimmer" | "museglimmer" | "muse_glimmer" => Self::MuseGlimmer,
            "solar_open2" | "solaropen2" | "solar-open2" => Self::SolarOpen2,
            "gpt_oss" | "gpt-oss" | "gptoss" => Self::GptOss,
            "granite_moe_hybrid" | "granite-moe-hybrid" | "granitemoehybrid" => {
                Self::GraniteMoeHybrid
            }
            "exaone4_5" | "exaone4.5" | "exaone-4.5" => Self::Exaone45,
            "glm4_moe_lite" | "glm4-moe-lite" | "glm4moelite" => Self::Glm4MoeLite,
            "longcat_flash" | "longcat-flash" | "longcat" => Self::LongCatFlash,
            "hy_v4" | "hy-v4" | "hyv4" => Self::HyV4,
            "dots3_note" | "dots3-note" | "dots-note" => Self::Dots3Note,
            "xing4_0" | "xing40" | "xing4.0" | "xing4-0" | "xing4_0_moe" => Self::Xing40,
            _ => Self::Unknown,
        }
    }

    /// Return canonical string representation of architecture.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Llama4 => "llama4",
            Self::Deci => "deci",
            Self::Falcon => "falcon",
            Self::Baichuan => "baichuan",
            Self::Grok => "grok",
            Self::Gpt2 => "gpt2",
            Self::GptJ => "gptj",
            Self::GptNeoX => "gptneox",
            Self::Mpt => "mpt",
            Self::Starcoder => "starcoder",
            Self::Refact => "refact",
            Self::Bert => "bert",
            Self::ModernBert => "modern-bert",
            Self::NomicBert => "nomic-bert",
            Self::NomicBertMoe => "nomic-bert-moe",
            Self::NeoBert => "neo-bert",
            Self::JinaBertV2 => "jina-bert-v2",
            Self::JinaBertV3 => "jina-bert-v3",
            Self::Eurobert => "eurobert",
            Self::Bloom => "bloom",
            Self::Qwen => "qwen",
            Self::Qwen2 => "qwen2",
            Self::Qwen2Moe => "qwen2moe",
            Self::Qwen2Vl => "qwen2vl",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Moe => "qwen3moe",
            Self::Qwen3Next => "qwen3next",
            Self::Qwen3Vl => "qwen3vl",
            Self::Qwen3VlMoe => "qwen3vlmoe",
            Self::Qwen35 => "qwen35",
            Self::Qwen35Moe => "qwen35moe",
            // Must equal the GGUF metadata prefix: the hyperparameter
            // extractor builds every key as `{arch_name}.<key>`, and the
            // checkpoints declare `general.architecture = qwen4exp`.
            Self::Qwen38FlashNext => "qwen4exp",
            Self::Phi2 => "phi2",
            Self::Phi3 => "phi3",
            Self::PhiMoe => "phimoe",
            Self::Plamo => "plamo",
            Self::Plamo2 => "plamo2",
            Self::Plamo3 => "plamo3",
            Self::Codeshell => "codeshell",
            Self::Orion => "orion",
            Self::InternLm2 => "internlm2",
            Self::MiniCpm => "minicpm",
            Self::MiniCpm3 => "minicpm3",
            Self::Gemma => "gemma",
            Self::Gemma2 => "gemma2",
            Self::Gemma3 => "gemma3",
            Self::Gemma3n => "gemma3n",
            Self::Gemma4 => "gemma4",
            Self::Gemma4Assistant => "gemma4-assistant",
            Self::GemmaEmbedding => "gemma-embedding",
            Self::Starcoder2 => "starcoder2",
            Self::Mamba => "mamba",
            Self::Mamba2 => "mamba2",
            Self::Jamba => "jamba",
            Self::FalconH1 => "falcon-h1",
            Self::Xverse => "xverse",
            Self::CommandR => "command-r",
            Self::Cohere2 => "cohere2",
            Self::Cohere2Moe => "cohere2moe",
            Self::Dbrx => "dbrx",
            Self::Olmo => "olmo",
            Self::Olmo2 => "olmo2",
            Self::Olmoe => "olmoe",
            Self::OpenElm => "openelm",
            Self::Arctic => "arctic",
            Self::DeepSeek => "deepseek",
            Self::DeepSeek2 => "deepseek2",
            Self::DeepSeek2Ocr => "deepseek2ocr",
            Self::DeepSeek32 => "deepseek32",
            Self::DeepSeek4 => "deepseek4",
            Self::ChatGlm => "chatglm",
            Self::Glm4 => "glm4",
            Self::Glm4Moe => "glm4-moe",
            Self::GlmDsa => "glm-dsa",
            Self::BitNet => "bitnet",
            Self::T5 => "t5",
            Self::T5Encoder => "t5encoder",
            Self::Jais => "jais",
            Self::Jais2 => "jais2",
            Self::Nemotron => "nemotron",
            Self::NemotronH => "nemotron-h",
            Self::NemotronHMoe => "nemotron-h-moe",
            Self::Exaone => "exaone",
            Self::Exaone4 => "exaone4",
            Self::ExaoneMoe => "exaone-moe",
            Self::Rwkv6 => "rwkv6",
            Self::Rwkv6Qwen2 => "rwkv6qwen2",
            Self::Rwkv7 => "rwkv7",
            Self::ARwkv7 => "arwkv7",
            Self::Granite => "granite",
            Self::GraniteMoe => "granite-moe",
            Self::GraniteHybrid => "granite-hybrid",
            Self::Chameleon => "chameleon",
            Self::WavTokenizerDec => "wavtokenizer-dec",
            Self::Whisper => "whisper",
            Self::Kokoro => "kokoro",
            Self::StyleTts2 => "styletts2",
            Self::Vocos => "vocos",
            Self::DiT => "dit",
            Self::Plm => "plm",
            Self::BailingMoe => "bailingmoe",
            Self::BailingMoe2 => "bailingmoe2",
            Self::BailingMoe3 => "bailingmoe3",
            Self::Dots1 => "dots1",
            Self::Arcee => "arcee",
            Self::AfMoe => "afmoe",
            Self::Laguna => "laguna",
            Self::Ernie45 => "ernie4-5",
            Self::Ernie45Moe => "ernie4-5-moe",
            Self::HunyuanMoe => "hunyuan-moe",
            Self::HunyuanDense => "hunyuan-dense",
            Self::HunyuanVl => "hunyuan-vl",
            Self::HyV3 => "hy-v3",
            Self::SmolLm2 => "smollm2",
            Self::SmolLm3 => "smollm3",
            Self::OpenAiMoe => "openai-moe",
            Self::Lfm2 => "lfm2",
            Self::Lfm2Moe => "lfm2moe",
            Self::Dream => "dream",
            Self::SmallThinker => "smallthinker",
            Self::Llada => "llada",
            Self::LladaMoe => "llada-moe",
            Self::SeedOss => "seed-oss",
            Self::GroveMoe => "grovemoe",
            Self::Apertus => "apertus",
            Self::MiniMaxM2 => "minimax-m2",
            Self::CogVlm => "cogvlm",
            Self::Rnd1 => "rnd1",
            Self::PanguEmbed => "pangu-embed",
            Self::Mistral3 => "mistral3",
            Self::Mistral4 => "mistral4",
            Self::PaddleOcr => "paddleocr",
            Self::Mimo2 => "mimo2",
            Self::Step35 => "step35",
            Self::LlamaEmbed => "llama-embed",
            Self::KimiLinear => "kimi-linear",
            Self::Talkie => "talkie",
            Self::Mellum => "mellum",
            Self::Eagle3 => "eagle3",
            Self::MainCoder => "maincoder",
            Self::DFlash => "dflash",
            Self::MuseGlimmer => "muse-glimmer",
            Self::StableLm => "stablelm",
            Self::DeltaNetBase => "delta-net-base",
            Self::InternS2Mobius => "interns2_mobius",
            Self::KimiK3 => "kimi_k3",
            Self::InklingSmall => "inkling_small",
            Self::Inkling2Loop => "inkling2_loop",
            Self::Glm52 => "glm5_2",
            Self::DiffusionGemma => "diffusion_gemma",
            Self::MiniMaxM3 => "minimax_m3",
            Self::SolarOpen2 => "solar_open2",
            Self::GptOss => "gpt_oss",
            Self::GraniteMoeHybrid => "granite_moe_hybrid",
            Self::Exaone45 => "exaone4_5",
            Self::Glm4MoeLite => "glm4_moe_lite",
            Self::LongCatFlash => "longcat_flash",
            Self::HyV4 => "hy_v4",
            Self::Dots3Note => "dots3_note",
            Self::Xing40 => "xing4_0",
            Self::Unknown => "unknown",
        }
    }

    /// Return coarse modality hint for architecture.
    pub fn modality(&self) -> ModalityHint {
        match self {
            Self::Bert
            | Self::ModernBert
            | Self::NomicBert
            | Self::NeoBert
            | Self::JinaBertV2
            | Self::JinaBertV3
            | Self::GemmaEmbedding
            | Self::PanguEmbed
            | Self::LlamaEmbed => ModalityHint::VisionEncoder,
            // Audio families: ASR enc-dec (Whisper) and codec decoders (WavTokenizer) route through the enc-dec hint;
            // TTS (Kokoro/StyleTTS2) and vocoders (Vocos/iSTFTNet) get their own hints matching the KokoroConfig/VocosConfig ModelConfig impls.
            Self::Whisper | Self::WavTokenizerDec => ModalityHint::AudioEncoderDecoder,
            Self::Kokoro | Self::StyleTts2 => ModalityHint::TextToSpeech,
            Self::Vocos => ModalityHint::AudioVocoder,
            // Diffusion transformers (MeanVC2-style mel CFM backbones).
            Self::DiT => ModalityHint::Diffusion,
            Self::T5 | Self::T5Encoder => ModalityHint::TextInTextOut,
            _ => ModalityHint::TextInTextOut,
        }
    }

    /// Returns `true` if architecture uses Mixture of Experts (MoE).
    /// Whether this architecture's layer norms are LayerNorm rather than RMSNorm.
    ///
    /// `build_norm` takes exactly two kinds and each reference passes one as a
    /// literal -- `LLM_NORM` or `LLM_NORM_RMS`. There is no norm-type
    /// hyperparameter: `llama-arch.cpp` has `attention.layer_norm_epsilon` and
    /// `attention.layer_norm_rms_epsilon`, but nothing that says which. So the
    /// kind is a property of the architecture, and this is where it belongs.
    ///
    /// The list is derived from the references by
    /// `tests/norm_kind_by_architecture.rs`, which re-reads
    /// `old/repo/llama.cpp-master/src/models/` so the two cannot drift apart.
    ///
    /// LayerNorm subtracts the mean; RMSNorm does not. On any input with a
    /// non-zero mean the two disagree, so serving the wrong one is a silent
    /// wrong-numerics bug, not a rounding difference.
    pub fn uses_layernorm(&self) -> bool {
        matches!(
            self,
            Self::Bert
                | Self::Bloom
                | Self::Codeshell
                | Self::Cohere2
                | Self::Dbrx
                | Self::Falcon
                | Self::Gpt2
                | Self::GptNeoX
                | Self::Jais
                | Self::Jais2
                | Self::Mpt
                | Self::Nemotron
                | Self::Olmo
                | Self::Orion
                | Self::Phi2
                | Self::Rwkv6
                | Self::Rwkv7
                | Self::StableLm
                | Self::Starcoder
                | Self::Starcoder2
        )
    }

    pub fn is_moe(&self) -> bool {
        matches!(
            self,
            Self::Qwen2Moe
                | Self::Qwen3Moe
                | Self::Qwen3VlMoe
                | Self::Qwen35Moe
                | Self::PhiMoe
                | Self::Cohere2Moe
                | Self::Dbrx
                | Self::Olmoe
                | Self::DeepSeek2
                | Self::DeepSeek32
                | Self::DeepSeek4
                | Self::Glm4Moe
                | Self::NemotronHMoe
                | Self::ExaoneMoe
                | Self::GraniteMoe
                | Self::GraniteMoeHybrid
                | Self::Glm4MoeLite
                | Self::BailingMoe
                | Self::BailingMoe2
                | Self::BailingMoe3
                | Self::KimiK3
                | Self::Glm52
                | Self::MiniMaxM3
                | Self::AfMoe
                | Self::Ernie45Moe
                | Self::HunyuanMoe
                | Self::OpenAiMoe
                | Self::Lfm2Moe
                | Self::LladaMoe
                | Self::GroveMoe
                | Self::Mellum
                | Self::Xing40
        )
    }

    /// Returns `true` if architecture is an SSM/Mamba variant.
    pub fn is_ssm(&self) -> bool {
        matches!(
            self,
            Self::Mamba
                | Self::Mamba2
                | Self::Jamba
                | Self::NemotronH
                | Self::NemotronHMoe
                | Self::GraniteHybrid
        )
    }

    /// Returns `true` if architecture is an RWKV variant.
    pub fn is_rwkv(&self) -> bool {
        matches!(
            self,
            Self::Rwkv6 | Self::Rwkv6Qwen2 | Self::Rwkv7 | Self::ARwkv7
        )
    }

    /// Returns `true` if architecture is an encoder-only model.
    pub fn is_encoder(&self) -> bool {
        matches!(
            self,
            Self::Bert
                | Self::ModernBert
                | Self::NomicBert
                | Self::NomicBertMoe
                | Self::NeoBert
                | Self::JinaBertV2
                | Self::JinaBertV3
                | Self::Eurobert
                | Self::GemmaEmbedding
                | Self::PanguEmbed
                | Self::LlamaEmbed
        )
    }
}

/// Abstract representation of logical tensor roles within a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorRole {
    TokenEmb,
    TokenEmbNorm,
    OutputNorm,
    Output,
    AttnQ,
    AttnK,
    AttnV,
    AttnOutput,
    AttnNorm,
    AttnQNorm,
    AttnKNorm,
    FfnNorm,
    FfnGate,
    FfnDown,
    FfnUp,
    MoeGate,
    MoeExperts,
    ConvIn,
    ConvWeight,
    ConvOut,
    SsmA,
    SsmB,
    SsmC,
    SsmD,
    SsmDt,
    RwkvTimeMixK,
    RwkvTimeMixV,
    RwkvTimeMixR,
    RwkvTimeMixG,
    RwkvTimeDecay,
}

/// Registry providing standard GGUF and HuggingFace tensor names per architecture.
pub struct TensorNamingRegistry;

impl TensorNamingRegistry {
    /// Return the canonical GGUF tensor name for a given role and layer index.
    /// NOTE: `_arch` is intentionally unused - this returns the STANDARD Llama-family GGUF naming for every.
    #[allow(unused_variables)]
    pub fn gguf_name(
        _arch: ModelArchitecture,
        role: TensorRole,
        layer_idx: Option<usize>,
    ) -> String {
        let prefix = match layer_idx {
            Some(i) => format!("blk.{i}."),
            None => String::new(),
        };

        match role {
            TensorRole::TokenEmb => "token_embd.weight".to_string(),
            TensorRole::TokenEmbNorm => "token_embd_norm.weight".to_string(),
            TensorRole::OutputNorm => "output_norm.weight".to_string(),
            TensorRole::Output => "output.weight".to_string(),
            TensorRole::AttnQ => format!("{prefix}attn_q.weight"),
            TensorRole::AttnK => format!("{prefix}attn_k.weight"),
            TensorRole::AttnV => format!("{prefix}attn_v.weight"),
            TensorRole::AttnOutput => format!("{prefix}attn_output.weight"),
            TensorRole::AttnNorm => format!("{prefix}attn_norm.weight"),
            TensorRole::AttnQNorm => format!("{prefix}attn_q_norm.weight"),
            TensorRole::AttnKNorm => format!("{prefix}attn_k_norm.weight"),
            TensorRole::FfnNorm => format!("{prefix}ffn_norm.weight"),
            TensorRole::FfnGate => format!("{prefix}ffn_gate.weight"),
            TensorRole::FfnDown => format!("{prefix}ffn_down.weight"),
            TensorRole::FfnUp => format!("{prefix}ffn_up.weight"),
            TensorRole::MoeGate => format!("{prefix}ffn_gate_inp.weight"),
            TensorRole::MoeExperts => format!("{prefix}ffn_gate_exps.weight"),
            TensorRole::ConvIn => format!("{prefix}shortconv.in_proj.weight"),
            TensorRole::ConvWeight => format!("{prefix}shortconv.conv.weight"),
            TensorRole::ConvOut => format!("{prefix}shortconv.out_proj.weight"),
            TensorRole::SsmA => format!("{prefix}ssm_a"),
            TensorRole::SsmB => format!("{prefix}ssm_b"),
            TensorRole::SsmC => format!("{prefix}ssm_c"),
            TensorRole::SsmD => format!("{prefix}ssm_d"),
            TensorRole::SsmDt => format!("{prefix}ssm_dt"),
            TensorRole::RwkvTimeMixK => format!("{prefix}time_mix_k"),
            TensorRole::RwkvTimeMixV => format!("{prefix}time_mix_v"),
            TensorRole::RwkvTimeMixR => format!("{prefix}time_mix_r"),
            TensorRole::RwkvTimeMixG => format!("{prefix}time_mix_g"),
            TensorRole::RwkvTimeDecay => format!("{prefix}time_decay"),
        }
    }

    /// Return a HuggingFace to GGUF tensor name translation map for a specific architecture.
    pub fn remap_hf_to_gguf(arch: ModelArchitecture, num_layers: usize) -> HashMap<String, String> {
        let mut map = HashMap::new();

        // Common default HF -> GGUF mappings. These handle the most common name variants that appear across the HF
        // ecosystem: with/without `model.` prefix, internal canonical names from older loaders (`tok_embeddings`, `layers.N.attn.wq` style), and the standard HF naming patterns.
        map.insert(
            "model.embed_tokens.weight".to_string(),
            "token_embd.weight".to_string(),
        );
        map.insert(
            "tok_embeddings.weight".to_string(),
            "token_embd.weight".to_string(),
        );
        map.insert(
            "token_embeddings.weight".to_string(),
            "token_embd.weight".to_string(),
        );
        map.insert(
            "model.norm.weight".to_string(),
            "output_norm.weight".to_string(),
        );
        map.insert("norm.weight".to_string(), "output_norm.weight".to_string());
        map.insert("lm_head.weight".to_string(), "output.weight".to_string());

        match arch {
            ModelArchitecture::Lfm2 => {
                map.insert(
                    "model.embedding_norm.weight".to_string(),
                    "token_embd_norm.weight".to_string(),
                );
                for i in 0..num_layers {
                    let hf_p = format!("model.layers.{i}.");
                    let gg_p = format!("blk.{i}.");
                    map.insert(
                        format!("{hf_p}operator_norm.weight"),
                        format!("{gg_p}attn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.q_proj.weight"),
                        format!("{gg_p}attn_q.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.k_proj.weight"),
                        format!("{gg_p}attn_k.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.v_proj.weight"),
                        format!("{gg_p}attn_v.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.out_proj.weight"),
                        format!("{gg_p}attn_output.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.q_layernorm.weight"),
                        format!("{gg_p}attn_q_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.k_layernorm.weight"),
                        format!("{gg_p}attn_k_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}conv.in_proj.weight"),
                        format!("{gg_p}shortconv.in_proj.weight"),
                    );
                    map.insert(
                        format!("{hf_p}conv.conv.weight"),
                        format!("{gg_p}shortconv.conv.weight"),
                    );
                    map.insert(
                        format!("{hf_p}conv.out_proj.weight"),
                        format!("{gg_p}shortconv.out_proj.weight"),
                    );
                    map.insert(
                        format!("{hf_p}ffn_norm.weight"),
                        format!("{gg_p}ffn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}feed_forward.w1.weight"),
                        format!("{gg_p}ffn_gate.weight"),
                    );
                    map.insert(
                        format!("{hf_p}feed_forward.w3.weight"),
                        format!("{gg_p}ffn_up.weight"),
                    );
                    map.insert(
                        format!("{hf_p}feed_forward.w2.weight"),
                        format!("{gg_p}ffn_down.weight"),
                    );
                }
            }
            ModelArchitecture::Falcon => {
                for i in 0..num_layers {
                    let hf_p = format!("transformer.h.{i}.");
                    let gg_p = format!("blk.{i}.");
                    map.insert(
                        format!("{hf_p}input_layernorm.weight"),
                        format!("{gg_p}attn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attention.query_key_value.weight"),
                        format!("{gg_p}attn_qkv.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attention.dense.weight"),
                        format!("{gg_p}attn_output.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.dense_h_to_4h.weight"),
                        format!("{gg_p}ffn_up.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.dense_4h_to_h.weight"),
                        format!("{gg_p}ffn_down.weight"),
                    );
                }
                // Falcon root tensors (shared with Bloom-style embeddings).
                map.insert(
                    "transformer.word_embeddings.weight".to_string(),
                    "token_embd.weight".to_string(),
                );
                map.insert(
                    "transformer.ln_f.weight".to_string(),
                    "output_norm.weight".to_string(),
                );
            }
            ModelArchitecture::GptJ => {
                // GPT-J (HF: `transformer.h.{i}.*`): separate q/k/v projections,
                // MLP uses `fc_in`/`fc_out` (no gate), single `ln_1` per block.
                map.insert(
                    "transformer.wte.weight".to_string(),
                    "token_embd.weight".to_string(),
                );
                for i in 0..num_layers {
                    let hf_p = format!("transformer.h.{i}.");
                    let gg_p = format!("blk.{i}.");
                    map.insert(
                        format!("{hf_p}attn.q_proj.weight"),
                        format!("{gg_p}attn_q.weight"),
                    );
                    map.insert(
                        format!("{hf_p}attn.k_proj.weight"),
                        format!("{gg_p}attn_k.weight"),
                    );
                    map.insert(
                        format!("{hf_p}attn.v_proj.weight"),
                        format!("{gg_p}attn_v.weight"),
                    );
                    map.insert(
                        format!("{hf_p}attn.out_proj.weight"),
                        format!("{gg_p}attn_output.weight"),
                    );
                    map.insert(
                        format!("{hf_p}ln_1.weight"),
                        format!("{gg_p}attn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.fc_in.weight"),
                        format!("{gg_p}ffn_up.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.fc_out.weight"),
                        format!("{gg_p}ffn_down.weight"),
                    );
                }
                map.insert(
                    "transformer.ln_f.weight".to_string(),
                    "output_norm.weight".to_string(),
                );
            }
            ModelArchitecture::GptNeoX => {
                // GPT-NeoX (HF: `gpt_neox.layers.{i}.*`): merged QKV (`attention.query_key_value.weight`), `dense_h_to_4h`/
                // `dense_4h_to_h` MLP (no gate), `input_layernorm` + `post_attention_layernorm`.
                map.insert(
                    "gpt_neox.embed_in.weight".to_string(),
                    "token_embd.weight".to_string(),
                );
                for i in 0..num_layers {
                    let hf_p = format!("gpt_neox.layers.{i}.");
                    let gg_p = format!("blk.{i}.");
                    map.insert(
                        format!("{hf_p}attention.query_key_value.weight"),
                        format!("{gg_p}attn_qkv.weight"),
                    );
                    map.insert(
                        format!("{hf_p}attention.dense.weight"),
                        format!("{gg_p}attn_output.weight"),
                    );
                    map.insert(
                        format!("{hf_p}input_layernorm.weight"),
                        format!("{gg_p}attn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}post_attention_layernorm.weight"),
                        format!("{gg_p}ffn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.dense_h_to_4h.weight"),
                        format!("{gg_p}ffn_up.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.dense_4h_to_h.weight"),
                        format!("{gg_p}ffn_down.weight"),
                    );
                }
                map.insert(
                    "gpt_neox.final_layer_norm.weight".to_string(),
                    "output_norm.weight".to_string(),
                );
            }
            ModelArchitecture::Mpt => {
                // MPT (HF: `transformer.blocks.{i}.*`): merged Wqkv (`attn.Wqkv.weight`), `attn.out_proj`, `norm_1`/`norm_2`, `ffn.up_proj`/`down_proj`.
                map.insert(
                    "transformer.wte.weight".to_string(),
                    "token_embd.weight".to_string(),
                );
                for i in 0..num_layers {
                    let hf_p = format!("transformer.blocks.{i}.");
                    let gg_p = format!("blk.{i}.");
                    map.insert(
                        format!("{hf_p}attn.Wqkv.weight"),
                        format!("{gg_p}attn_qkv.weight"),
                    );
                    map.insert(
                        format!("{hf_p}attn.out_proj.weight"),
                        format!("{gg_p}attn_output.weight"),
                    );
                    map.insert(
                        format!("{hf_p}norm_1.weight"),
                        format!("{gg_p}attn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}norm_2.weight"),
                        format!("{gg_p}ffn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}ffn.up_proj.weight"),
                        format!("{gg_p}ffn_up.weight"),
                    );
                    map.insert(
                        format!("{hf_p}ffn.down_proj.weight"),
                        format!("{gg_p}ffn_down.weight"),
                    );
                }
                map.insert(
                    "transformer.norm_f.weight".to_string(),
                    "output_norm.weight".to_string(),
                );
            }
            ModelArchitecture::Bloom => {
                // Bloom (HF: `transformer.h.{i}.*`): merged QKV (`self_attention.query_key_value.weight`), `self_attention.dense`, `input_layernorm`/`post_attention_layernorm`, `mlp.dense_h_to_4h`/`dense_4h_to_h` - structurally near-identical to Falcon but
                // with `word_embeddings` root (also mapped above via the Falcon arm's root, kept here for independence).
                map.insert(
                    "transformer.word_embeddings.weight".to_string(),
                    "token_embd.weight".to_string(),
                );
                for i in 0..num_layers {
                    let hf_p = format!("transformer.h.{i}.");
                    let gg_p = format!("blk.{i}.");
                    map.insert(
                        format!("{hf_p}input_layernorm.weight"),
                        format!("{gg_p}attn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attention.query_key_value.weight"),
                        format!("{gg_p}attn_qkv.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attention.dense.weight"),
                        format!("{gg_p}attn_output.weight"),
                    );
                    map.insert(
                        format!("{hf_p}post_attention_layernorm.weight"),
                        format!("{gg_p}ffn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.dense_h_to_4h.weight"),
                        format!("{gg_p}ffn_up.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.dense_4h_to_h.weight"),
                        format!("{gg_p}ffn_down.weight"),
                    );
                }
                map.insert(
                    "transformer.ln_f.weight".to_string(),
                    "output_norm.weight".to_string(),
                );
            }
            ModelArchitecture::Gemma4 => {
                // Gemma 4 (HF `model.language_model.*`, GGUF root + `blk.{i}.*`).
                // The per-layer ("per layer input") embedding tables are the
                // parts that do not exist in any earlier family:
                //   `embed_tokens_per_layer`  -> `per_layer_token_embd`
                //   `per_layer_model_projection` -> `per_layer_model_proj`
                //   `per_layer_projection_norm`  -> `per_layer_proj_norm`
                // and each block carries a `per_layer_input_gate` /
                // `per_layer_projection` pair plus a `layer_scalar`.
                map.insert(
                    "model.embed_tokens_per_layer.weight".to_string(),
                    "per_layer_token_embd.weight".to_string(),
                );
                map.insert(
                    "model.per_layer_model_projection.weight".to_string(),
                    "per_layer_model_proj.weight".to_string(),
                );
                map.insert(
                    "model.per_layer_projection_norm.weight".to_string(),
                    "per_layer_proj_norm.weight".to_string(),
                );
                for i in 0..num_layers {
                    let hf_p = format!("model.layers.{i}.");
                    let gg_p = format!("blk.{i}.");
                    map.insert(
                        format!("{hf_p}input_layernorm.weight"),
                        format!("{gg_p}attn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}post_attention_layernorm.weight"),
                        format!("{gg_p}post_attention_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}pre_feedforward_layernorm.weight"),
                        format!("{gg_p}ffn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}post_feedforward_layernorm.weight"),
                        format!("{gg_p}post_ffw_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}post_per_layer_input_norm.weight"),
                        format!("{gg_p}post_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}per_layer_input_gate.weight"),
                        format!("{gg_p}inp_gate.weight"),
                    );
                    map.insert(
                        format!("{hf_p}per_layer_projection.weight"),
                        format!("{gg_p}proj.weight"),
                    );
                    map.insert(
                        format!("{hf_p}layer_scalar.weight"),
                        format!("{gg_p}layer_output_scale.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.q_proj.weight"),
                        format!("{gg_p}attn_q.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.k_proj.weight"),
                        format!("{gg_p}attn_k.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.v_proj.weight"),
                        format!("{gg_p}attn_v.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.o_proj.weight"),
                        format!("{gg_p}attn_output.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.q_norm.weight"),
                        format!("{gg_p}attn_q_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.k_norm.weight"),
                        format!("{gg_p}attn_k_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.gate_proj.weight"),
                        format!("{gg_p}ffn_gate.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.up_proj.weight"),
                        format!("{gg_p}ffn_up.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.down_proj.weight"),
                        format!("{gg_p}ffn_down.weight"),
                    );
                }
            }
            ModelArchitecture::Laguna => {
                for i in 0..num_layers {
                    let hf_p = format!("model.layers.{i}.");
                    let gg_p = format!("blk.{i}.");
                    map.insert(
                        format!("{hf_p}input_layernorm.weight"),
                        format!("{gg_p}attn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.q_proj.weight"),
                        format!("{gg_p}attn_q.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.k_proj.weight"),
                        format!("{gg_p}attn_k.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.v_proj.weight"),
                        format!("{gg_p}attn_v.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.o_proj.weight"),
                        format!("{gg_p}attn_output.weight"),
                    );
                    // Laguna-S-2.1 attention output gate (per-head softplus gate, applied before o_proj).
                    // GGUF name matches llama.cpp `LLM_TENSOR_ATTN_GATE` -> `blk.{i}.attn_gate.weight`.
                    map.insert(
                        format!("{hf_p}self_attn.g_proj.weight"),
                        format!("{gg_p}attn_gate.weight"),
                    );
                    map.insert(
                        format!("{hf_p}post_attention_layernorm.weight"),
                        format!("{gg_p}ffn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.gate_proj.weight"),
                        format!("{gg_p}ffn_gate.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.up_proj.weight"),
                        format!("{gg_p}ffn_up.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.down_proj.weight"),
                        format!("{gg_p}ffn_down.weight"),
                    );
                }
            }
            ModelArchitecture::Gpt2 => {
                map.insert(
                    "transformer.wte.weight".to_string(),
                    "token_embd.weight".to_string(),
                );
                map.insert(
                    "transformer.ln_f.weight".to_string(),
                    "output_norm.weight".to_string(),
                );
                for i in 0..num_layers {
                    let hf_p = format!("transformer.h.{i}.");
                    let gg_p = format!("blk.{i}.");
                    map.insert(
                        format!("{hf_p}ln_1.weight"),
                        format!("{gg_p}attn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}attn.c_attn.weight"),
                        format!("{gg_p}attn_qkv.weight"),
                    );
                    map.insert(
                        format!("{hf_p}attn.c_proj.weight"),
                        format!("{gg_p}attn_output.weight"),
                    );
                    map.insert(
                        format!("{hf_p}ln_2.weight"),
                        format!("{gg_p}ffn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.c_fc.weight"),
                        format!("{gg_p}ffn_up.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.c_proj.weight"),
                        format!("{gg_p}ffn_down.weight"),
                    );
                }
            }
            ModelArchitecture::Qwen35 => {
                for i in 0..num_layers {
                    let hf_p = format!("model.layers.{i}.");
                    let gg_p = format!("blk.{i}.");
                    let il_p = format!("layers.{i}.");
                    map.insert(
                        format!("{hf_p}input_layernorm.weight"),
                        format!("{gg_p}attn_norm.weight"),
                    );
                    map.insert(
                        format!("{il_p}attn_norm.weight"),
                        format!("{gg_p}attn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.qkv_proj.weight"),
                        format!("{gg_p}attn_qkv.weight"),
                    );
                    map.insert(
                        format!("{il_p}attn.qkv.weight"),
                        format!("{gg_p}attn_qkv.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.gate_proj.weight"),
                        format!("{gg_p}attn_gate.weight"),
                    );
                    map.insert(
                        format!("{il_p}attn.gate.weight"),
                        format!("{gg_p}attn_gate.weight"),
                    );
                    map.insert(
                        format!("{hf_p}post_attention_layernorm.weight"),
                        format!("{gg_p}post_attention_norm.weight"),
                    );
                    map.insert(
                        format!("{il_p}post_attention_norm.weight"),
                        format!("{gg_p}post_attention_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.gate_proj.weight"),
                        format!("{gg_p}ffn_gate.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn.w_gate.weight"),
                        format!("{gg_p}ffn_gate.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.up_proj.weight"),
                        format!("{gg_p}ffn_up.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn.w_up.weight"),
                        format!("{gg_p}ffn_up.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.down_proj.weight"),
                        format!("{gg_p}ffn_down.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn.w_down.weight"),
                        format!("{gg_p}ffn_down.weight"),
                    );
                    map.insert(
                        format!("{il_p}ssm.conv1d.weight"),
                        format!("{gg_p}ssm_conv1d.weight"),
                    );
                    map.insert(format!("{il_p}ssm.a"), format!("{gg_p}ssm_a"));
                    map.insert(
                        format!("{il_p}ssm.alpha.weight"),
                        format!("{gg_p}ssm_alpha.weight"),
                    );
                    map.insert(
                        format!("{il_p}ssm.beta.weight"),
                        format!("{gg_p}ssm_beta.weight"),
                    );
                    map.insert(format!("{il_p}ssm.dt.bias"), format!("{gg_p}ssm_dt.bias"));
                    map.insert(
                        format!("{il_p}ssm.norm.weight"),
                        format!("{gg_p}ssm_norm.weight"),
                    );
                    map.insert(
                        format!("{il_p}ssm.out.weight"),
                        format!("{gg_p}ssm_out.weight"),
                    );
                }
            }
            ModelArchitecture::Mellum => {
                // Mellum2 GGUF uses a different MoE tensor naming convention than the default Qwen3-MoE mapping.
                // The GGUF (quantized by Unsloth) stores: ffn_gate_inp.weight = [hidden, num_experts] (router gate) ffn_gate_exps.weight = [num_experts,.
                for i in 0..num_layers {
                    let hf_p = format!("model.layers.{i}.");
                    let gg_p = format!("blk.{i}.");
                    let il_p = format!("layers.{i}.");
                    // Standard Llama attention (same as default)
                    map.insert(
                        format!("{hf_p}input_layernorm.weight"),
                        format!("{gg_p}attn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.q_proj.weight"),
                        format!("{gg_p}attn_q.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.k_proj.weight"),
                        format!("{gg_p}attn_k.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.v_proj.weight"),
                        format!("{gg_p}attn_v.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.o_proj.weight"),
                        format!("{gg_p}attn_output.weight"),
                    );
                    map.insert(
                        format!("{hf_p}post_attention_layernorm.weight"),
                        format!("{gg_p}ffn_norm.weight"),
                    );
                    // Per-head QK-norm (Qwen3/Mellum2 `attn_q_norm`/`attn_k_norm`,
                    // [head_dim]).
                    map.insert(
                        format!("{hf_p}self_attn.q_norm.weight"),
                        format!("{gg_p}attn_q_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.k_norm.weight"),
                        format!("{gg_p}attn_k_norm.weight"),
                    );
                    map.insert(
                        format!("{il_p}attn_q_norm.weight"),
                        format!("{gg_p}attn_q_norm.weight"),
                    );
                    map.insert(
                        format!("{il_p}attn_k_norm.weight"),
                        format!("{gg_p}attn_k_norm.weight"),
                    );
                    // Internal loader canonical names
                    map.insert(
                        format!("{il_p}attn_norm.weight"),
                        format!("{gg_p}attn_norm.weight"),
                    );
                    map.insert(
                        format!("{il_p}attn.wq.weight"),
                        format!("{gg_p}attn_q.weight"),
                    );
                    map.insert(
                        format!("{il_p}attn.wk.weight"),
                        format!("{gg_p}attn_k.weight"),
                    );
                    map.insert(
                        format!("{il_p}attn.wv.weight"),
                        format!("{gg_p}attn_v.weight"),
                    );
                    map.insert(
                        format!("{il_p}attn.wo.weight"),
                        format!("{gg_p}attn_output.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn_norm.weight"),
                        format!("{gg_p}ffn_norm.weight"),
                    );
                    // Router gate: Mellum uses `ffn_gate_inp.weight` (NOT `ffn_gate.weight`).
                    // This is the key difference from the default mapping.
                    map.insert(
                        format!("{hf_p}mlp.gate_proj.weight"),
                        format!("{gg_p}ffn_gate_inp.weight"),
                    );
                    // Internal canonical name for the router gate.
                    map.insert(
                        format!("{il_p}ffn.w_gate.weight"),
                        format!("{gg_p}ffn_gate_inp.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn_gate_inp.weight"),
                        format!("{gg_p}ffn_gate_inp.weight"),
                    );
                    // MoE expert tensors (3D, same naming as default MoE path)
                    map.insert(
                        format!("{hf_p}mlp.experts.gate_proj.weight"),
                        format!("{gg_p}ffn_gate_exps.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.experts.up_proj.weight"),
                        format!("{gg_p}ffn_up_exps.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.experts.down_proj.weight"),
                        format!("{gg_p}ffn_down_exps.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn_gate_exps.weight"),
                        format!("{gg_p}ffn_gate_exps.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn_up_exps.weight"),
                        format!("{gg_p}ffn_up_exps.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn_down_exps.weight"),
                        format!("{gg_p}ffn_down_exps.weight"),
                    );
                }
            }
            _ => {
                // Default Llama-family HF -> GGUF mappings per layer.
                // Covers both `model.layers.N.xxx` (standard HF) and `layers.N.attn.xxx` / `layers.N.ffn.xxx` (internal loader canonical names used by.
                for i in 0..num_layers {
                    let hf_p = format!("model.layers.{i}.");
                    let gg_p = format!("blk.{i}.");
                    let il_p = format!("layers.{i}.");
                    // HF standard naming
                    map.insert(
                        format!("{hf_p}input_layernorm.weight"),
                        format!("{gg_p}attn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.q_proj.weight"),
                        format!("{gg_p}attn_q.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.k_proj.weight"),
                        format!("{gg_p}attn_k.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.v_proj.weight"),
                        format!("{gg_p}attn_v.weight"),
                    );
                    map.insert(
                        format!("{hf_p}self_attn.o_proj.weight"),
                        format!("{gg_p}attn_output.weight"),
                    );
                    map.insert(
                        format!("{hf_p}post_attention_layernorm.weight"),
                        format!("{gg_p}ffn_norm.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.gate_proj.weight"),
                        format!("{gg_p}ffn_gate.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.up_proj.weight"),
                        format!("{gg_p}ffn_up.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.down_proj.weight"),
                        format!("{gg_p}ffn_down.weight"),
                    );
                    // Internal loader canonical names (no `model.` prefix, dot-separated sub-modules)
                    map.insert(
                        format!("{il_p}attn_norm.weight"),
                        format!("{gg_p}attn_norm.weight"),
                    );
                    map.insert(
                        format!("{il_p}attn.wq.weight"),
                        format!("{gg_p}attn_q.weight"),
                    );
                    map.insert(
                        format!("{il_p}attn.wk.weight"),
                        format!("{gg_p}attn_k.weight"),
                    );
                    map.insert(
                        format!("{il_p}attn.wv.weight"),
                        format!("{gg_p}attn_v.weight"),
                    );
                    map.insert(
                        format!("{il_p}attn.wo.weight"),
                        format!("{gg_p}attn_output.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn_norm.weight"),
                        format!("{gg_p}ffn_norm.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn.w_gate.weight"),
                        format!("{gg_p}ffn_gate.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn.w_up.weight"),
                        format!("{gg_p}ffn_up.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn.w_down.weight"),
                        format!("{gg_p}ffn_down.weight"),
                    );
                    // --- MoE expert-indexed tensor names (WI-M1) --- llama.cpp stores per-expert FFN weights as 3D tensors (experts are the OUTERMOST dimension): ffn_gate_exps.weight = [n_experts, inter, hidden] ffn_up_exps.weight  = [n_experts, inter, hidden] ffn_down_exps.weight = [n_experts, inter, hidden] Each expert's `[inter, hidden]` block is sliced out; the down projection is transposed to `[hidden, inter]` for the `Linear` (out=hidden, in=inter).
                    // Matches `ExpertBank::load`.
                    map.insert(
                        format!("{hf_p}mlp.experts.gate_proj.weight"),
                        format!("{gg_p}ffn_gate_exps.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.experts.up_proj.weight"),
                        format!("{gg_p}ffn_up_exps.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.experts.down_proj.weight"),
                        format!("{gg_p}ffn_down_exps.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn_gate_exps.weight"),
                        format!("{gg_p}ffn_gate_exps.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn_up_exps.weight"),
                        format!("{gg_p}ffn_up_exps.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn_down_exps.weight"),
                        format!("{gg_p}ffn_down_exps.weight"),
                    );
                    // Router gate (the dedup router, NOT the expert bank).
                    // HF convention for Qwen2/3-MoE / Mixtral is `mlp.gate.weight`.
                    map.insert(
                        format!("{hf_p}mlp.gate.weight"),
                        format!("{gg_p}ffn_gate_inp.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn_gate_inp.weight"),
                        format!("{gg_p}ffn_gate_inp.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.gate.e_score_correction_bias"),
                        format!("{gg_p}ffn_exp_probs_b.bias"),
                    );
                    map.insert(
                        format!("{il_p}ffn_exp_probs_b.bias"),
                        format!("{gg_p}ffn_exp_probs_b.bias"),
                    );
                    // Shared/always-on expert (Laguna, Qwen3-MoE, DeepSeek).
                    map.insert(
                        format!("{hf_p}mlp.shared_expert.gate_proj.weight"),
                        format!("{gg_p}ffn_gate_she.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.shared_expert.up_proj.weight"),
                        format!("{gg_p}ffn_up_she.weight"),
                    );
                    map.insert(
                        format!("{hf_p}mlp.shared_expert.down_proj.weight"),
                        format!("{gg_p}ffn_down_she.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn_gate_she.weight"),
                        format!("{gg_p}ffn_gate_she.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn_up_she.weight"),
                        format!("{gg_p}ffn_up_she.weight"),
                    );
                    map.insert(
                        format!("{il_p}ffn_down_she.weight"),
                        format!("{gg_p}ffn_down_she.weight"),
                    );
                }
            }
        }

        // Qwen MoE checkpoints spell the shared expert `ffn_*_shexp`, not the
        // generic `ffn_*_she` the default mapping uses (verified in the shipped
        // Qwen4MoE and Qwen3.8-Flash GGUFs). Override just those keys so the
        // rest of the default Qwen-MoE naming stays in force.
        if arch == ModelArchitecture::Qwen35Moe {
            for i in 0..num_layers {
                let hf_p = format!("model.layers.{i}.");
                let gg_p = format!("blk.{i}.");
                let il_p = format!("layers.{i}.");
                for (hf, il, gg) in [
                    (
                        "mlp.shared_expert.gate_proj.weight",
                        "ffn_gate_shexp.weight",
                        "ffn_gate_shexp.weight",
                    ),
                    (
                        "mlp.shared_expert.up_proj.weight",
                        "ffn_up_shexp.weight",
                        "ffn_up_shexp.weight",
                    ),
                    (
                        "mlp.shared_expert.down_proj.weight",
                        "ffn_down_shexp.weight",
                        "ffn_down_shexp.weight",
                    ),
                ] {
                    map.insert(format!("{hf_p}{hf}"), format!("{gg_p}{gg}"));
                    map.insert(format!("{il_p}{il}"), format!("{gg_p}{gg}"));
                }
            }
        }

        // Norm-bias counterparts, derived rather than written out.
        //
        // Eighteen references create `attn_norm_b` or `ffn_norm_b` and twenty
        // create `output_norm_b`. Deriving the keys from the weight mappings
        // that are already above means a norm added later cannot arrive
        // without its bias, which is the failure this replaces: 21 norm
        // weight mappings and zero bias mappings.
        let mut norm_bias: Vec<(String, String)> = map
            .iter()
            .filter(|(_, gg)| gg.contains("norm") && gg.ends_with(".weight"))
            .map(|(hf, gg)| {
                (
                    format!("{}.bias", hf.trim_end_matches(".weight")),
                    format!("{}.bias", gg.trim_end_matches(".weight")),
                )
            })
            .collect();
        norm_bias.sort();
        for (hf, gg) in norm_bias {
            // An explicit mapping wins: some architectures name the bias
            // differently from the weight.
            map.entry(hf).or_insert(gg);
        }

        map
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_architecture_parsing() {
        assert_eq!(
            ModelArchitecture::from_str("llama"),
            ModelArchitecture::Llama
        );
        assert_eq!(
            ModelArchitecture::from_str("qwen2"),
            ModelArchitecture::Qwen2
        );
        assert_eq!(ModelArchitecture::from_str("lfm2"), ModelArchitecture::Lfm2);
        assert_eq!(
            ModelArchitecture::from_str("rwkv6"),
            ModelArchitecture::Rwkv6
        );
        assert_eq!(
            ModelArchitecture::from_str("mamba2"),
            ModelArchitecture::Mamba2
        );
        assert_eq!(
            ModelArchitecture::from_str("modern-bert"),
            ModelArchitecture::ModernBert
        );
        assert_eq!(
            ModelArchitecture::from_str("deepseek_v4"),
            ModelArchitecture::DeepSeek4
        );
        assert_eq!(
            ModelArchitecture::from_str("unknown_arch"),
            ModelArchitecture::Unknown
        );
    }

    /// Audio model families found in `models/audio/` (Kokoro-82m TTS, MeanVC2 voice conversion with its `"model_type": "DiT"` config)
    /// plus Whisper ASR must parse and route to the right modality hint instead of collapsing into `Unknown`/`TextInTextOut`.
    #[test]
    fn test_audio_architecture_parsing_and_modality() {
        assert_eq!(
            ModelArchitecture::from_str("whisper"),
            ModelArchitecture::Whisper
        );
        assert_eq!(
            ModelArchitecture::from_str("kokoro"),
            ModelArchitecture::Kokoro
        );
        assert_eq!(
            ModelArchitecture::from_str("styletts2"),
            ModelArchitecture::StyleTts2
        );
        assert_eq!(
            ModelArchitecture::from_str("vocos"),
            ModelArchitecture::Vocos
        );
        // MeanVC2 ships `config_40ms_40ms.json` with `"model_type": "DiT"`.
        assert_eq!(ModelArchitecture::from_str("DiT"), ModelArchitecture::DiT);
        assert_eq!(
            ModelArchitecture::from_str("wavtokenizer-dec"),
            ModelArchitecture::WavTokenizerDec
        );

        for arch in [
            ModelArchitecture::Whisper,
            ModelArchitecture::WavTokenizerDec,
        ] {
            assert_eq!(
                arch.modality(),
                ModalityHint::AudioEncoderDecoder,
                "{arch:?} must hint AudioEncoderDecoder"
            );
        }
        assert_eq!(
            ModelArchitecture::Kokoro.modality(),
            ModalityHint::TextToSpeech
        );
        assert_eq!(
            ModelArchitecture::StyleTts2.modality(),
            ModalityHint::TextToSpeech
        );
        assert_eq!(
            ModelArchitecture::Vocos.modality(),
            ModalityHint::AudioVocoder
        );
        assert_eq!(ModelArchitecture::DiT.modality(), ModalityHint::Diffusion);
    }

    /// Gemma 4's GGUF tensor names, checked against llama.cpp's own name
    /// table (`old/repo/llama.cpp-master/src/llama-arch.cpp:430-561`).
    ///
    /// The per-layer ("per layer input") tensors are the ones a family gets
    /// wrong: llama.cpp names them `post_norm`, `inp_gate` and `proj`, NOT
    /// `per_layer_post_norm` / `per_layer_inp_gate` / `per_layer_proj`, and a
    /// wrong name is a missing weight at load time.
    #[test]
    fn gemma4_tensor_names_match_the_reference() {
        let remap = TensorNamingRegistry::remap_hf_to_gguf(ModelArchitecture::Gemma4, 2);
        let expect = [
            ("model.embed_tokens.weight", "token_embd.weight"),
            ("model.embed_tokens_per_layer.weight", "per_layer_token_embd.weight"),
            ("model.per_layer_model_projection.weight", "per_layer_model_proj.weight"),
            ("model.per_layer_projection_norm.weight", "per_layer_proj_norm.weight"),
            ("model.norm.weight", "output_norm.weight"),
            ("model.layers.1.input_layernorm.weight", "blk.1.attn_norm.weight"),
            ("model.layers.1.post_attention_layernorm.weight", "blk.1.post_attention_norm.weight"),
            ("model.layers.1.pre_feedforward_layernorm.weight", "blk.1.ffn_norm.weight"),
            ("model.layers.1.post_feedforward_layernorm.weight", "blk.1.post_ffw_norm.weight"),
            ("model.layers.1.post_per_layer_input_norm.weight", "blk.1.post_norm.weight"),
            ("model.layers.1.per_layer_input_gate.weight", "blk.1.inp_gate.weight"),
            ("model.layers.1.per_layer_projection.weight", "blk.1.proj.weight"),
            ("model.layers.1.layer_scalar.weight", "blk.1.layer_output_scale.weight"),
            ("model.layers.1.self_attn.q_proj.weight", "blk.1.attn_q.weight"),
            ("model.layers.1.self_attn.k_proj.weight", "blk.1.attn_k.weight"),
            ("model.layers.1.self_attn.v_proj.weight", "blk.1.attn_v.weight"),
            ("model.layers.1.self_attn.o_proj.weight", "blk.1.attn_output.weight"),
            ("model.layers.1.self_attn.q_norm.weight", "blk.1.attn_q_norm.weight"),
            ("model.layers.1.self_attn.k_norm.weight", "blk.1.attn_k_norm.weight"),
            ("model.layers.1.mlp.gate_proj.weight", "blk.1.ffn_gate.weight"),
            ("model.layers.1.mlp.up_proj.weight", "blk.1.ffn_up.weight"),
            ("model.layers.1.mlp.down_proj.weight", "blk.1.ffn_down.weight"),
        ];
        for (hf, gguf) in expect {
            assert_eq!(
                remap.get(hf).map(|s| s.as_str()),
                Some(gguf),
                "{hf} must map to {gguf}"
            );
        }
    }

    #[test]
    fn qwen35moe_shared_expert_uses_shexp_names() {
        let remap = TensorNamingRegistry::remap_hf_to_gguf(ModelArchitecture::Qwen35Moe, 2);
        // Real Qwen MoE GGUFs spell the shared expert `ffn_*_shexp`.
        for (hf, gguf) in [
            (
                "model.layers.1.mlp.shared_expert.gate_proj.weight",
                "blk.1.ffn_gate_shexp.weight",
            ),
            (
                "model.layers.0.mlp.shared_expert.up_proj.weight",
                "blk.0.ffn_up_shexp.weight",
            ),
            (
                "model.layers.1.mlp.shared_expert.down_proj.weight",
                "blk.1.ffn_down_shexp.weight",
            ),
        ] {
            assert_eq!(
                remap.get(hf).map(|s| s.as_str()),
                Some(gguf),
                "{hf} must map to {gguf}"
            );
        }
        // The default Qwen-MoE naming is preserved alongside the override.
        assert_eq!(
            remap
                .get("model.layers.0.mlp.experts.gate_proj.weight")
                .map(|s| s.as_str()),
            Some("blk.0.ffn_gate_exps.weight")
        );
        assert_eq!(
            remap
                .get("model.layers.0.mlp.gate.weight")
                .map(|s| s.as_str()),
            Some("blk.0.ffn_gate_inp.weight")
        );
    }

    #[test]
    fn test_tensor_naming_registry() {
        let name =
            TensorNamingRegistry::gguf_name(ModelArchitecture::Llama, TensorRole::AttnQ, Some(0));
        assert_eq!(name, "blk.0.attn_q.weight");

        let remap = TensorNamingRegistry::remap_hf_to_gguf(ModelArchitecture::Lfm2, 1);
        assert_eq!(
            remap.get("model.layers.0.self_attn.q_proj.weight").unwrap(),
            "blk.0.attn_q.weight"
        );

        // MoE remap split: router gate vs expert bank must resolve to distinct GGUF tensors.
        // `mlp.gate.weight` (Qwen2/3-MoE / Mixtral router) maps to the router `ffn_gate_inp.weight`, NOT the expert bank.
        let moe = TensorNamingRegistry::remap_hf_to_gguf(ModelArchitecture::Qwen3Moe, 4);
        assert_eq!(
            moe.get("model.layers.0.mlp.gate.weight").unwrap(),
            "blk.0.ffn_gate_inp.weight"
        );
        assert_eq!(
            moe.get("model.layers.0.mlp.experts.gate_proj.weight")
                .unwrap(),
            "blk.0.ffn_gate_exps.weight"
        );
        // Qwen2/3-MoE has no per-layer `mlp.gate_proj.weight` (that key is the dense-Llama FFN gate, correctly mapped to `ffn_gate.weight` above).
        // The Qwen3-MoE "always-on" shared expert's gate is the meaningful sibling of the router and must.
        assert_eq!(
            moe.get("model.layers.0.mlp.shared_expert.gate_proj.weight")
                .unwrap(),
            "blk.0.ffn_gate_she.weight"
        );
    }

    /// Regression lock for the pre-existing Qwen2/3-MoE `mlp.gate_proj.weight` semantics: in dense Llama-family checkpoints `mlp.gate_proj` is the FFN gate (`ffn_gate.weight`), NOT the MoE router.
    /// The router lives in `mlp.gate.weight` (see above).
    #[test]
    fn test_dense_llama_gate_proj_is_not_moe_router() {
        let dense = TensorNamingRegistry::remap_hf_to_gguf(ModelArchitecture::Llama, 32);
        assert_eq!(
            dense.get("model.layers.0.mlp.gate_proj.weight").unwrap(),
            "blk.0.ffn_gate.weight"
        );
        // A MoE arch (Qwen2-MoE here) still has `mlp.gate.weight` as router...
        let moe = TensorNamingRegistry::remap_hf_to_gguf(ModelArchitecture::Qwen2Moe, 4);
        assert_eq!(
            moe.get("model.layers.0.mlp.gate.weight").unwrap(),
            "blk.0.ffn_gate_inp.weight"
        );
        // ...and must keep the dense meaning of `mlp.gate_proj.weight`.
        assert_eq!(
            moe.get("model.layers.0.mlp.gate_proj.weight").unwrap(),
            "blk.0.ffn_gate.weight"
        );
    }

    /// P2-26a: regression lock for the per-family HF -> GGUF canonical mappings added for the non-Llama families that previously fell through to the wrong Llama-style default.
    /// (Kept separate from `test_tensor_naming_registry` because that test's pre-existing Qwen3-MoE `mlp.gate.weight` assertion fails independently of these.
    #[test]
    fn test_p2_26a_family_hf_mappings() {
        let falcon = TensorNamingRegistry::remap_hf_to_gguf(ModelArchitecture::Falcon, 32);
        assert_eq!(
            falcon
                .get("transformer.h.0.input_layernorm.weight")
                .unwrap(),
            "blk.0.attn_norm.weight"
        );
        assert_eq!(
            falcon
                .get("transformer.h.0.self_attention.query_key_value.weight")
                .unwrap(),
            "blk.0.attn_qkv.weight"
        );
        assert_eq!(
            falcon
                .get("transformer.h.0.self_attention.dense.weight")
                .unwrap(),
            "blk.0.attn_output.weight"
        );
        assert_eq!(
            falcon.get("transformer.word_embeddings.weight").unwrap(),
            "token_embd.weight"
        );
        assert_eq!(
            falcon.get("transformer.ln_f.weight").unwrap(),
            "output_norm.weight"
        );

        let gptj = TensorNamingRegistry::remap_hf_to_gguf(ModelArchitecture::GptJ, 28);
        assert_eq!(
            gptj.get("transformer.h.0.attn.q_proj.weight").unwrap(),
            "blk.0.attn_q.weight"
        );
        assert_eq!(
            gptj.get("transformer.h.0.attn.k_proj.weight").unwrap(),
            "blk.0.attn_k.weight"
        );
        assert_eq!(
            gptj.get("transformer.h.0.attn.v_proj.weight").unwrap(),
            "blk.0.attn_v.weight"
        );
        assert_eq!(
            gptj.get("transformer.h.0.attn.out_proj.weight").unwrap(),
            "blk.0.attn_output.weight"
        );
        assert_eq!(
            gptj.get("transformer.h.0.ln_1.weight").unwrap(),
            "blk.0.attn_norm.weight"
        );
        assert_eq!(
            gptj.get("transformer.h.0.mlp.fc_in.weight").unwrap(),
            "blk.0.ffn_up.weight"
        );
        assert_eq!(
            gptj.get("transformer.h.0.mlp.fc_out.weight").unwrap(),
            "blk.0.ffn_down.weight"
        );
        assert_eq!(
            gptj.get("transformer.wte.weight").unwrap(),
            "token_embd.weight"
        );
        assert_eq!(
            gptj.get("transformer.ln_f.weight").unwrap(),
            "output_norm.weight"
        );

        let neox = TensorNamingRegistry::remap_hf_to_gguf(ModelArchitecture::GptNeoX, 32);
        assert_eq!(
            neox.get("gpt_neox.layers.0.attention.query_key_value.weight")
                .unwrap(),
            "blk.0.attn_qkv.weight"
        );
        assert_eq!(
            neox.get("gpt_neox.layers.0.attention.dense.weight")
                .unwrap(),
            "blk.0.attn_output.weight"
        );
        assert_eq!(
            neox.get("gpt_neox.layers.0.input_layernorm.weight")
                .unwrap(),
            "blk.0.attn_norm.weight"
        );
        assert_eq!(
            neox.get("gpt_neox.layers.0.post_attention_layernorm.weight")
                .unwrap(),
            "blk.0.ffn_norm.weight"
        );
        assert_eq!(
            neox.get("gpt_neox.embed_in.weight").unwrap(),
            "token_embd.weight"
        );
        assert_eq!(
            neox.get("gpt_neox.final_layer_norm.weight").unwrap(),
            "output_norm.weight"
        );

        let mpt = TensorNamingRegistry::remap_hf_to_gguf(ModelArchitecture::Mpt, 12);
        assert_eq!(
            mpt.get("transformer.blocks.0.attn.Wqkv.weight").unwrap(),
            "blk.0.attn_qkv.weight"
        );
        assert_eq!(
            mpt.get("transformer.blocks.0.norm_1.weight").unwrap(),
            "blk.0.attn_norm.weight"
        );
        assert_eq!(
            mpt.get("transformer.blocks.0.norm_2.weight").unwrap(),
            "blk.0.ffn_norm.weight"
        );
        assert_eq!(
            mpt.get("transformer.wte.weight").unwrap(),
            "token_embd.weight"
        );
        assert_eq!(
            mpt.get("transformer.norm_f.weight").unwrap(),
            "output_norm.weight"
        );

        let bloom = TensorNamingRegistry::remap_hf_to_gguf(ModelArchitecture::Bloom, 24);
        assert_eq!(
            bloom
                .get("transformer.h.0.self_attention.query_key_value.weight")
                .unwrap(),
            "blk.0.attn_qkv.weight"
        );
        assert_eq!(
            bloom.get("transformer.word_embeddings.weight").unwrap(),
            "token_embd.weight"
        );
        assert_eq!(
            bloom.get("transformer.ln_f.weight").unwrap(),
            "output_norm.weight"
        );
    }

    #[test]
    fn test_qwen4exp_architecture_match() {
        assert_eq!(
            ModelArchitecture::from_str("qwen4exp"),
            ModelArchitecture::Qwen38FlashNext
        );
        assert_eq!(
            ModelArchitecture::from_str("qwen4_exp"),
            ModelArchitecture::Qwen38FlashNext
        );
        assert_eq!(
            ModelArchitecture::from_str("qwen38flashnext"),
            ModelArchitecture::Qwen38FlashNext
        );
        assert_eq!(
            ModelArchitecture::from_str("qwen3_8_flash_next"),
            ModelArchitecture::Qwen38FlashNext
        );
        assert_eq!(
            ModelArchitecture::from_str("qwen3.8-flash-next"),
            ModelArchitecture::Qwen38FlashNext
        );
        // The Qwen4-35B-A3B release's HF config uses the qwen4_moe model type.
        assert_eq!(
            ModelArchitecture::from_str("qwen4_moe"),
            ModelArchitecture::Qwen38FlashNext
        );
        assert_eq!(
            ModelArchitecture::from_str("qwen4_moe_text"),
            ModelArchitecture::Qwen38FlashNext
        );
    }
}
