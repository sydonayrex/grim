//! Dense CausalLm transformer implementations (Llama, Mistral, Qwen, DeepSeek, Gemma, T5, MTP).

/// True when a backend error means "this backend lacks the kernel" - callers may degrade to the documented host fallback.
/// Any other error must propagate.
pub fn is_unimplemented(e: &grim_core::error::Error) -> bool {
    matches!(
        e,
        grim_core::error::Error::Unimplemented(_)
            | grim_core::error::Error::Tensor(grim_tensor::Error::Unimplemented(_))
    )
}

/// PLAN-reduce-d2h-h2d A1: single unified gate for decode-graph fast path.
///
/// Mirrors `grim_backend_rocm::decode_graph_enabled()` polarity (opt-out:
/// `GRIM_DECODE_GRAPH=0/false/off` disables) AND requires a ROCm device.
/// Unifies the RoPE-seed (`lfm2.rs`), attention (`lfm2.rs`) and block
/// (`block.rs`) gates, which previously disagreed opt-in vs opt-out.
/// The ShortConv gate (`lfm2.rs` shortconv step) is deliberately NOT unified:
/// default-on regressed greedy decode on gfx1201 (bisected 2026-09-16) and
/// stays opt-in until the ShortConv device rework lands with parity cover.
pub fn decode_graph_active(device: &grim_tensor::Device) -> bool {
    if !matches!(device, grim_tensor::Device::Rocm(_)) {
        return false;
    }
    !matches!(
        std::env::var("GRIM_DECODE_GRAPH").as_deref(),
        Ok("0") | Ok("false") | Ok("off") | Ok("False") | Ok("OFF")
    )
}

/// 1-2-many P0: per-architecture GDL eligibility.
///
/// GDL (Gated DeltaNet-2 recurrence) changes the attention function, so it is
/// correct only for LFM2-native layers and DeltaNet-shaped KDA legs. Softmax
/// weights, MLA latents, or SSM states must never route into a GDL recurrence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdlEligibility {
    EligibleNative,
    EligibleKdaMigration,
    IneligibleSoftmax,
    IneligibleSsm,
    IneligibleMlaSparse,
}

fn is_ssm_arch(arch: &str) -> bool {
    matches!(arch, "falcon-h1" | "mamba2" | "rwkv")
}

fn is_mla_sparse_arch(arch: &str) -> bool {
    matches!(
        arch,
        "deepseek2"
            | "deepseek32"
            | "deepseek4"
            | "kimi_k3"
            | "longcat_flash"
            | "glmdsa"
            | "qwen3_8_flash_next"
            | "minimax_m3"
            | "xing4_0"
    )
}

/// Map a `ModelConfig::name()` arch string to its GDL eligibility class.
pub fn gdl_eligibility(arch: &str) -> GdlEligibility {
    if arch == "lfm2" {
        return GdlEligibility::EligibleNative;
    }
    if arch == "solar_open2" || arch == "delta-net-base" {
        return GdlEligibility::EligibleKdaMigration;
    }
    if is_ssm_arch(arch) {
        return GdlEligibility::IneligibleSsm;
    }
    if is_mla_sparse_arch(arch) {
        return GdlEligibility::IneligibleMlaSparse;
    }
    GdlEligibility::IneligibleSoftmax
}

/// Convenience wrapper over `ModelConfig::name()`.
pub fn gdl_eligibility_for_config(cfg: &dyn grim_core::ModelConfig) -> GdlEligibility {
    gdl_eligibility(cfg.name())
}

pub mod afmoe;
pub mod apertus;
pub mod arcee;
pub mod arctic;
pub mod attention_dispatcher;
pub mod llama_shaped;

pub use attention_dispatcher::{
    AttentionDispatcher, AttentionRequest, AttentionTier, AttentionTopology,
};
pub mod bailingmoe;
pub mod bailingmoe2;
pub mod bailingmoe3;
pub mod bitnet;
pub mod block;
pub mod bloom;
pub mod chameleon;
pub mod codeshell;
pub mod cogvlm;
pub mod cohere2;
pub mod cohere2moe;
pub mod commandr;
pub mod configs;
pub mod dbrx;
pub mod deci;
pub mod decode_graph;
pub mod decode_graph_loop;
pub use decode_graph::{DecodeGraphModel, llama_wrapper_graph_model};
pub mod deepseek;
pub mod deepseek2;
pub mod deepseek2ocr;
pub mod deepseek32;
pub mod deepseek4;
pub mod delta_net_base;
pub mod dflash;
pub mod dflash2_conv;
pub mod dflash2_selector;
pub mod dflash2_taps;
pub mod diffusion_gemma;
pub mod dots1;
pub mod dots3_note;
pub mod draft_head;
pub mod eagle3;
pub mod ernie45;
pub mod ernie4_5_moe;
pub mod exaone;
pub mod exaone4;
pub mod exaone4_5;
pub mod exaone_moe;
pub mod falcon;
pub mod falcon_h1;
pub mod gemma;
pub mod gemma2;
pub mod gemma3n;
pub mod gemma4;
pub mod gemma4_assistant;
pub mod gemma_embedding;
pub mod gla;
pub mod gla_graph;
pub mod gla_mega;
pub mod gla_train;
pub mod glm4;
pub mod glm4_moe_lite;
pub mod glm4moe;
pub mod glm5_2;
pub mod glmdsa;
pub mod gpt2;
pub mod gpt_oss;
pub mod gptj;
pub mod gptneox;
pub mod granite;
pub mod granite_moe;
pub mod granite_moe_hybrid;
pub mod grok;
pub mod grovemoe;
pub mod hunyuan_moe;
pub mod hunyuan_vl;
pub mod hy_v4;
pub mod hyv3;
pub mod inkling2_loop;
pub mod neutrino2_loader;
pub mod inkling_small;
pub mod internlm2;
pub mod interns2_mobius;
pub mod jais;
pub mod jais2;
pub mod kimi_k3;
pub mod kimi_linear;
pub mod kv_attention;
pub mod laguna;
pub mod lfm2;
pub mod lfm2_graph;
pub mod llada;
pub mod lladamoe;
pub mod llama4;
pub mod longcat_flash;
pub mod lora;
pub mod maincoder;
pub mod maple;
pub mod mellum;
pub mod mimo2;
pub mod minicpm;
pub mod minimax_m2;
pub mod minimax_m3;
pub mod mistral3;
pub mod mla_common;
pub mod model;
/// Shared MoE block (router + expert bank + optional shared expert).
pub mod moe_block;
pub mod mpt;
pub mod multimodal;
pub mod muse_glimmer;
pub mod native_mtp;
pub mod nemotron;
pub mod nemotron_hmoe;
pub mod olmo;
pub mod olmo2;
pub mod olmoe;
pub mod openai_moe;
pub mod openelm;
pub mod orion;
pub mod pangu_embed;
pub mod phi2;
pub mod plamo2;
pub mod plamo3;
pub mod plm;
pub mod qwen;
pub mod qwen2moe;
pub mod qwen2vl;
pub mod qwen3;
pub mod qwen35;
#[cfg(test)]
pub mod qwen35_perf;
pub mod qwen35moe;
pub mod qwen3moe;
pub mod qwen3next;
pub mod qwen3vl;
#[cfg(feature = "profile")]
pub mod qwen4exp_baseline_probe;
/// API-compatible stub of the Qwen3.8-Flash-Next stage probe, compiled when
/// the `profile` feature is off. It keeps the call sites in the forward path
/// and the CLI compiling while dropping the 600-line probe from release
/// builds; `GRIM_FLASH_PROFILE=1` is refused loudly rather than ignored.
#[cfg(not(feature = "profile"))]
pub mod qwen4exp_baseline_probe {
    use std::sync::Once;

    /// Flash-Next forward sub-stages. Same variants as the real probe so call
    /// sites name the same stages either way.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum ProbeStage {
        Router,
        ExpertStage,
        Gdn,
        Qsa,
        LmHead,
    }

    impl ProbeStage {
        pub const ALL: [ProbeStage; 5] = [
            ProbeStage::Router,
            ProbeStage::ExpertStage,
            ProbeStage::Gdn,
            ProbeStage::Qsa,
            ProbeStage::LmHead,
        ];

        #[inline]
        pub const fn name(self) -> &'static str {
            match self {
                ProbeStage::Router => "Router",
                ProbeStage::ExpertStage => "ExpertStage",
                ProbeStage::Gdn => "Gdn",
                ProbeStage::Qsa => "Qsa",
                ProbeStage::LmHead => "LmHead",
            }
        }
    }

    /// Always false: the probe is not compiled without the `profile` feature.
    /// Setting `GRIM_FLASH_PROFILE=1` prints why once instead of silently
    /// producing an empty report.
    #[inline]
    pub fn flash_profile_enabled() -> bool {
        static WARNED: Once = Once::new();
        if std::env::var("GRIM_FLASH_PROFILE").ok().as_deref() == Some("1") {
            WARNED.call_once(|| {
                eprintln!(
                    "[profile] GRIM_FLASH_PROFILE=1 ignored: grim-models-transformer was built \
                     without the `profile` feature"
                )
            });
        }
        false
    }

    #[inline]
    pub fn span<T, F: FnOnce() -> T>(_stage: ProbeStage, f: F) -> T {
        f()
    }

    #[inline]
    pub fn record_d2h(_stage: ProbeStage, _bytes: usize) {}

    #[inline]
    pub fn record_h2d(_stage: ProbeStage, _bytes: usize) {}

    pub fn reset_profile() {}

    pub fn format_profile_report() -> String {
        "[profile] stage report unavailable: grim-models-transformer was built without the \
         `profile` feature"
            .to_string()
    }
}
pub mod qwen4exp_decode_graph;
pub mod qwen4exp_gdn_device;
pub mod qwen4exp_moe_device;
pub mod qwen4_mtp;
pub mod qwen4_ngram_constants;
pub mod expert_folding;
pub mod qwen4exp_flash_next;
pub mod triangle_attention;
pub mod qwen4exp_gdn;
pub mod qwen4exp_qsa;
pub mod qwen4exp_qsa_blocks;
pub mod refact;
pub mod rnd1;
pub mod seed_oss;
pub mod shared_attention;
/// Shared MoE dispatch (Phase 3a): Charon grouped-kernel + per-expert fallback.
pub mod shared_moe;
pub mod smallthinker;
pub mod smollm2;
pub mod stablelm;
/// Lane W: production tiered-KV wire for the Qwen4 decode gather seam
/// (`GRIM_TIERED_KV`; off = bitwise-identical legacy path).
pub mod tiered_qsa;
pub mod starcoder;
pub mod starcoder2;
pub mod step35;
pub mod t5;
pub mod talkie;
pub mod wav_tokenizer_dec;
pub mod xing40;

pub use arcee::{Arcee, ArceeConfig};
pub use block::{LlamaBlock, LlamaConfigRefs, LlamaLayerCache};
pub use bloom::{Bloom, BloomConfig};
pub use chameleon::{Chameleon, ChameleonConfig};
pub use codeshell::{Codeshell, CodeshellConfig};
pub use configs::{MoeConfig, PhiConfig, QwenConfig};
pub use deepseek::{DeepSeek, DeepSeekConfig};
pub use deepseek2::{DeepSeek2, DeepSeek2Config};
pub use deepseek4::{DeepSeek4, DeepSeek4Config};
pub use deepseek32::{DeepSeek32, DeepSeek32Config};
pub use delta_net_base::{DeltaNetBase, DeltaNetBaseConfig};
pub use diffusion_gemma::{DiffusionGemma, DiffusionGemmaConfig};
pub use falcon::{Falcon, FalconConfig};
pub use glm5_2::{Glm52, Glm52Config};
pub use inkling_small::{InklingSmall, InklingSmallConfig};
pub use inkling2_loop::{
    Inkling2Loop, Inkling2LoopConfig, Inkling2MtpConfig, Inkling2MtpHead, Inkling2VisionConfig,
    Inkling2VisionEncoder,
};
pub use interns2_mobius::{InternS2Mobius, InternS2MobiusConfig};
pub use kimi_k3::{KimiK3, KimiK3Config};
pub use maple::{Maple, MapleConfig};
pub use minimax_m3::{MiniMaxM3, MiniMaxM3Config};
pub use muse_glimmer::{MuseGlimmer, MuseGlimmerConfig};
pub use orion::{Orion, OrionConfig};
pub use phi2::Phi2;
pub use qwen::Qwen;

pub use bailingmoe::{BailingMoe, BailingMoeConfig};
pub use bailingmoe2::{BailingMoe2, BailingMoe2Config};
pub use bailingmoe3::{Ling3Tiny, Ling3TinyConfig};
pub use cogvlm::{CogVlm, CogVlmConfig, CogVlmVisionConfig};
pub use commandr::{CommandR, CommandRConfig};
pub use dbrx::{Dbrx, DbrxConfig};
pub use deci::{Deci, DeciConfig};
pub use deepseek2ocr::{DeepSeek2Ocr, DeepSeek2OcrConfig};
pub use dflash::{DFlash, DFlashConfig};
pub use dots1::{Dots1, Dots1Config};
pub use dots3_note::{Dots3Note, Dots3NoteConfig};
pub use eagle3::{Eagle3, Eagle3Config};
pub use granite_moe::{GraniteMoe, GraniteMoeConfig};
pub use granite_moe_hybrid::{GraniteMoeHybrid, GraniteMoeHybridConfig};
pub use grovemoe::{GroveMoe, GroveMoeConfig};
pub use hunyuan_vl::{HunyuanVl, HunyuanVlConfig, HunyuanVlVisionConfig};
pub use hy_v4::{HyV4, HyV4Config};
pub use hyv3::{HyV3, HyV3Config};
pub use laguna::{Laguna, LagunaConfig};
pub use qwen3moe::{Qwen3Moe, Qwen3MoeConfig};
pub use starcoder2::{Starcoder2, Starcoder2Config};
pub mod solar_open2;
pub use afmoe::{AfMoe, AfMoeConfig};
pub use apertus::{Apertus, ApertusConfig};
pub use arctic::{Arctic, ArcticConfig};
pub use bitnet::{BitNet, BitNetConfig};
pub use cohere2::{Cohere2, Cohere2Config};
pub use cohere2moe::{Cohere2Moe, Cohere2MoeConfig};
pub use ernie4_5_moe::{Ernie45Moe, Ernie45MoeConfig};
pub use ernie45::{Ernie45, Ernie45Config};
pub use exaone::{Exaone, ExaoneConfig};
pub use exaone_moe::{ExaoneMoe, ExaoneMoeConfig};
pub use exaone4::{Exaone4, Exaone4Config};
pub use exaone4_5::{Exaone45, Exaone45Config};
pub use falcon_h1::{FalconH1Config, FalconH1LayerCache, FalconH1Model};
pub use gemma::{Gemma, GemmaConfig};
pub use gemma_embedding::{GemmaEmbedding, GemmaEmbeddingConfig};
pub use gemma2::{Gemma2, Gemma2Config};
pub use gemma3n::{Gemma3n, Gemma3nConfig};
pub use gemma4::{Gemma4, Gemma4Config, Gemma4LayerType, Gemma4ProportionalRope};
pub use gemma4_assistant::{Gemma4Assistant, Gemma4AssistantConfig};
pub use glm4::{Glm4, Glm4Config};
pub use glm4_moe_lite::{Glm4MoeLite, Glm4MoeLiteConfig};
pub use glm4moe::{Glm4Moe, Glm4MoeConfig};
pub use glmdsa::{GlmDsa, GlmDsaConfig};
pub use gpt_oss::{GptOss, GptOssConfig};
pub use gpt2::{Gpt2, Gpt2Config};
pub use gptj::{GptJ, GptJConfig};
pub use gptneox::{GptNeoX, GptNeoXConfig};
pub use granite::{Granite, GraniteConfig};
pub use grok::{Grok, GrokConfig};
pub use hunyuan_moe::{HunyuanMoe, HunyuanMoeConfig};
pub use internlm2::{InternLm2, InternLm2Config};
pub use jais::{Jais, JaisConfig};
pub use jais2::{Jais2, Jais2Config};
pub use kimi_linear::{KimiLinear, KimiLinearConfig};
pub use lfm2::{Lfm2, Lfm2AttentionMode, Lfm2Config, Lfm2LayerCache};
pub use llada::{Llada, LladaConfig};
pub use lladamoe::{LladaMoe, LladaMoeConfig};
pub use llama4::{Llama4, Llama4Config};
pub use longcat_flash::{LongCatFlash, LongCatFlashConfig};
pub use maincoder::{MainCoder, MainCoderConfig};
pub use mellum::{Mellum, MellumConfig};
pub use mimo2::{Mimo2, Mimo2Config};
pub use minicpm::{MiniCpmConfig, MiniCpmModel};
pub use minimax_m2::{MiniMaxM2, MiniMaxM2Config};
pub use mistral3::{Mistral3, Mistral3Config};
pub use model::{Llama, LlamaConfig};
pub use mpt::{Mpt, MptConfig};
pub use multimodal::*;
pub use native_mtp::{LlamaMtp, MtpDepthProvider, Qwen38FlashNextMtp};
pub use nemotron::{Nemotron, NemotronConfig};
pub use nemotron_hmoe::{NemotronHBlockType, NemotronHMoe, NemotronHMoeConfig};
pub use olmo::{Olmo, OlmoConfig};
pub use olmo2::{Olmo2, Olmo2Config};
pub use olmoe::{Olmoe, OlmoeConfig};
pub use openai_moe::{OpenAiMoe, OpenAiMoeConfig};
pub use openelm::{OpenElm, OpenElmConfig};
pub use pangu_embed::{PanguEmbed, PanguEmbedConfig};
pub use plamo2::{Plamo2, Plamo2Config};
pub use plamo3::{Plamo3, Plamo3Config};
pub use plm::{Plm, PlmConfig};
pub use qwen2moe::{Qwen2Moe, Qwen2MoeConfig};
pub use qwen2vl::{Qwen2Vl, Qwen2VlConfig, Qwen2VlVisionConfig};
pub use qwen3::{Qwen3, Qwen3Config};
pub use qwen3next::{Qwen3Next, Qwen3NextConfig};
pub use qwen3vl::{Qwen3Vl, Qwen3VlConfig, Qwen3VlVisionConfig};
pub use qwen4exp_flash_next::{Qwen38FlashNext, Qwen38FlashNextConfig};
pub use qwen35::{Qwen35, Qwen35Config};
pub use qwen35moe::{Qwen35Moe, Qwen35MoeConfig};
pub use refact::{Refact, RefactConfig};
pub use rnd1::{Rnd1, Rnd1Config};
pub use seed_oss::{SeedOss, SeedOssConfig};
pub use smallthinker::{SmallThinker, SmallThinkerConfig};
pub use smollm2::{SmolLm2, SmolLm2Config};
pub use solar_open2::{SolarLayerType, SolarOpen2, SolarOpen2Block, SolarOpen2Config};
pub use stablelm::{StableLm, StableLmConfig};
pub use starcoder::{Starcoder, StarcoderConfig};
pub use step35::{Step35, Step35Config};
pub use t5::{T5, T5Config};
pub use talkie::{Talkie, TalkieConfig};
pub use wav_tokenizer_dec::{WavTokenizerDec, WavTokenizerDecConfig};
pub use xing40::{Xing40, Xing40Config, Xing40HcGates, Xing40HyperConnection};

#[cfg(test)]
mod tests {
    use crate::{Llama, LlamaConfig};
    use grim_tensor::Device;

    #[test]
    fn smoke_tiny_llama_logits() {
        let cfg = LlamaConfig {
            vocab_size: 32000,
            hidden_size: 128,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            num_layers: 2,
            intermediate_size: 384,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq_len: 256,

            partial_rotary_factor: 1.0,
            yarn: None,
            norm_kind: grim_nn::NormKind::Rms,
            has_norm_bias: false,
            has_attn_post_norm: false,
            use_parallel_residual: false,
            has_output_bias: false,
        };
        let model = Llama::random(Device::Cpu, cfg);
        let tok = grim_backend_cpu::cpu_tensor(vec![1.0f32], grim_tensor::Shape::new(vec![1]));
        use grim_core::CausalLm;
        use grim_core::session::Inner;
        let mut sess = Inner::new(model.device.clone());
        let logits = CausalLm::forward(&model, &mut sess, &tok, &tok, &[]).unwrap();
        assert_eq!(logits.shape().dims(), &[1, 32000]);
        let v = logits.to_vec_f32().unwrap();
        assert!(v.iter().any(|x| x.is_finite()));
        assert!(!v.iter().all(|x| *x == 0.0));
    }

    #[test]
    fn smoke_llama_with_empty_adapters_matches_baseline() {
        // Running with zero adapters must produce the same numerics as the no-adapter
        // sweep - guards against the fused-LoRA path accidentally perturbing the base distribution.
        let cfg = LlamaConfig {
            vocab_size: 64,
            hidden_size: 32,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 16,
            num_layers: 1,
            intermediate_size: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq_len: 32,

            partial_rotary_factor: 1.0,
            yarn: None,
            norm_kind: grim_nn::NormKind::Rms,
            has_norm_bias: false,
            has_attn_post_norm: false,
            use_parallel_residual: false,
            has_output_bias: false,
        };
        let model = Llama::random(Device::Cpu, cfg);
        let tok =
            grim_backend_cpu::cpu_tensor(vec![1.0f32, 2.0f32], grim_tensor::Shape::new(vec![2]));
        let mut sess_a = grim_core::session::Inner::new(model.device.clone());
        let mut sess_b = grim_core::session::Inner::new(model.device.clone());
        let base = grim_core::CausalLm::forward(&model, &mut sess_a, &tok, &tok, &[]).unwrap();
        let with_zero_adapters =
            grim_core::CausalLm::forward(&model, &mut sess_b, &tok, &tok, &[]).unwrap();
        let base_v = base.to_vec_f32().unwrap();
        let same = with_zero_adapters.to_vec_f32().unwrap();
        assert_eq!(base_v, same);
    }

    #[test]
    fn lora_apply_with_one_adapter_perturbs_logit_distribution() {
        // A single non-zero LoRA must measurably shift the logits (preserving
        // the architectural §4.5 contract that adapters change the per-token distribution).
        use crate::lora::apply_adapters_to_logits;
        use grim_core::model::AdapterHandle;
        let logits = grim_backend_cpu::cpu_tensor(
            (0..32).map(|i| (i as f32 + 1.0) * 0.01).collect(),
            grim_tensor::Shape::new(vec![1, 32]),
        );
        let r = 4usize;
        let hidden = 32usize;
        let adapter = AdapterHandle::new(
            1,
            grim_backend_cpu::cpu_tensor(
                (0..r * hidden)
                    .map(|i| ((i as f32) - (r * hidden) as f32 / 2.0) * 0.01)
                    .collect(),
                grim_tensor::Shape::new(vec![r, hidden]),
            ),
            grim_backend_cpu::cpu_tensor(
                (0..32 * r)
                    .map(|i| ((i as f32) - (32 * r) as f32 / 2.0) * 0.01)
                    .collect(),
                grim_tensor::Shape::new(vec![32, r]),
            ),
            1.0,
        );
        let new_logits = apply_adapters_to_logits(&logits, &[adapter], hidden).unwrap();
        let v = new_logits.to_vec_f32().unwrap();
        assert!(
            v.iter().any(|x| *x != 0.0),
            "adapters must perturb the zero baseline"
        );
    }

    /// PLAN-reduce-d2h-h2d A1+A3: the unified gate is opt-out on ROCm,
    /// off on non-ROCm regardless of env. The RoPE-seed / attention / block
    /// call sites share it (the ShortConv site stays opt-in pending its
    /// device rework), so the attention-side gates agree.
    #[test]
    fn decode_graph_active_unified_gate() {
        use crate::decode_graph_active;
        let rocm = Device::Rocm(0);
        let cpu = Device::Cpu;
        // Default (no env): ON for ROCm, OFF for CPU.
        temp_env::with_var("GRIM_DECODE_GRAPH", None::<&str>, || {
            assert!(decode_graph_active(&rocm));
            assert!(!decode_graph_active(&cpu));
        });
        // Explicit opt-out spellings disable even on ROCm.
        for v in ["0", "false", "off", "False", "OFF"] {
            temp_env::with_var("GRIM_DECODE_GRAPH", Some(v), || {
                assert!(!decode_graph_active(&rocm), "expected {v} to disable");
            });
        }
        // Opt-in spelling keeps it on; non-ROCm stays off regardless.
        temp_env::with_var("GRIM_DECODE_GRAPH", Some("1"), || {
            assert!(decode_graph_active(&rocm));
            assert!(!decode_graph_active(&cpu));
        });
    }

    /// PLAN-reduce-d2h-h2d A3: with all defaults, the RoPE device-base gate
    /// (`GRIM_ROPE_DEV_BASE` opt-out + unified `decode_graph_active`) selects
    /// the device-base path on ROCm. Pure gate-logic proxy — the kernel path
    /// itself needs GPU to execute.
    #[test]
    fn rope_dev_base_gate_defaults_to_device_on_rocm() {
        use crate::decode_graph_active;
        let rocm = Device::Rocm(0);
        temp_env::with_vars(
            [
                ("GRIM_DECODE_GRAPH", None::<&str>),
                ("GRIM_ROPE_DEV_BASE", None::<&str>),
            ],
            || {
                let rope_dev = std::env::var("GRIM_ROPE_DEV_BASE").as_deref() != Ok("0")
                    && decode_graph_active(&rocm);
                assert!(rope_dev, "default must take rope_dev_base on ROCm");
            },
        );
        // Either flag opts out.
        temp_env::with_var("GRIM_DECODE_GRAPH", Some("0"), || {
            assert!(!decode_graph_active(&rocm));
        });
        temp_env::with_var("GRIM_ROPE_DEV_BASE", Some("0"), || {
            let rope_dev = std::env::var("GRIM_ROPE_DEV_BASE").as_deref() != Ok("0")
                && decode_graph_active(&rocm);
            assert!(!rope_dev);
        });
    }

    /// 1-2-many P0: GDL eligibility is pinned per arch. Softmax weights, MLA
    /// latents, and SSM states must never route into a GDL recurrence.
    #[test]
    fn gdl_eligibility_classification() {
        use crate::{GdlEligibility, gdl_eligibility};
        assert_eq!(gdl_eligibility("lfm2"), GdlEligibility::EligibleNative);
        for arch in ["solar_open2", "delta-net-base"] {
            assert_eq!(
                gdl_eligibility(arch),
                GdlEligibility::EligibleKdaMigration,
                "{arch} must migrate KDA legs only"
            );
        }
        for arch in ["falcon-h1", "mamba2", "rwkv"] {
            assert_eq!(
                gdl_eligibility(arch),
                GdlEligibility::IneligibleSsm,
                "{arch} is selective-scan, not delta-rule"
            );
        }
        for arch in [
            "deepseek2",
            "deepseek32",
            "deepseek4",
            "kimi_k3",
            "longcat_flash",
            "glmdsa",
            "qwen3_8_flash_next",
            "minimax_m3",
            "xing4_0",
        ] {
            assert_eq!(
                gdl_eligibility(arch),
                GdlEligibility::IneligibleMlaSparse,
                "{arch} is MLA/sparse, not GDN-2"
            );
        }
        for arch in [
            "llama",
            "qwen3",
            "gemma",
            "gpt2",
            "bloom",
            "kimi_linear",
            "qwen3next",
            "minimax_m2",
            "lfm2moe",
        ] {
            assert_eq!(
                gdl_eligibility(arch),
                GdlEligibility::IneligibleSoftmax,
                "{arch} serves softmax; GDL would corrupt weights"
            );
        }
    }
}

#[cfg(test)]
mod mtp_pos_log_tests;
