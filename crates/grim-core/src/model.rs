//! `Model` trait family + capability traits.
//! See architecture §4.4.

use grim_tensor::{ArithType, Device, Tensor};

use crate::error::Result;
use crate::hyperparams::ArchHyperparameters;

/// Target module for per-layer LoRA projections (Task 10.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetModule {
    AttnQ,
    AttnK,
    AttnV,
    AttnOutput,
    FfnGate,
    FfnUp,
    FfnDown,
    Logits,
}

impl TargetModule {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::AttnQ => "attn_q",
            Self::AttnK => "attn_k",
            Self::AttnV => "attn_v",
            Self::AttnOutput => "attn_output",
            Self::FfnGate => "ffn_gate",
            Self::FfnUp => "ffn_up",
            Self::FfnDown => "ffn_down",
            Self::Logits => "output",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        let n = name.to_ascii_lowercase();
        if n.contains("attn_q") || n.contains("q_proj") || n.ends_with(".wq") {
            Some(Self::AttnQ)
        } else if n.contains("attn_k") || n.contains("k_proj") || n.ends_with(".wk") {
            Some(Self::AttnK)
        } else if n.contains("attn_v") || n.contains("v_proj") || n.ends_with(".wv") {
            Some(Self::AttnV)
        } else if n.contains("attn_output") || n.contains("o_proj") || n.ends_with(".wo") {
            Some(Self::AttnOutput)
        } else if n.contains("ffn_gate") || n.contains("gate_proj") || n.ends_with(".w_gate") {
            Some(Self::FfnGate)
        } else if n.contains("ffn_up") || n.contains("up_proj") || n.ends_with(".w_up") {
            Some(Self::FfnUp)
        } else if n.contains("ffn_down") || n.contains("down_proj") || n.ends_with(".w_down") {
            Some(Self::FfnDown)
        } else if n.contains("output") || n.contains("lm_head") || n.contains("logits") {
            Some(Self::Logits)
        } else {
            None
        }
    }
}

/// Handle to a loaded adapter (LoRA weights + A/B rank + scaling factor).
/// Zero or more adapters may be active per request; the engine fuses their low-rank updates.
#[derive(Clone)]
pub struct AdapterHandle {
    pub id: u32,
    pub a: Tensor,
    pub b: Tensor,
    pub alpha: f32,
    pub layer_idx: Option<usize>,
    pub target: Option<TargetModule>,
}

impl AdapterHandle {
    pub fn new(id: u32, a: Tensor, b: Tensor, alpha: f32) -> Self {
        Self {
            id,
            a,
            b,
            alpha,
            layer_idx: None,
            target: None,
        }
    }

    pub fn with_target(
        id: u32,
        a: Tensor,
        b: Tensor,
        alpha: f32,
        layer_idx: usize,
        target: TargetModule,
    ) -> Self {
        Self {
            id,
            a,
            b,
            alpha,
            layer_idx: Some(layer_idx),
            target: Some(target),
        }
    }
}

/// Concrete dynamic model config — what every `load` constructor expects.
pub trait ModelConfig: Send + Sync {
    fn name(&self) -> &str;
    /// Return a coarse `Modality` tag for routing in the serving layer.
    /// Capability traits stay the source of truth — this is just a hint.
    fn modality(&self) -> ModalityHint;
    /// Return the model's context window in tokens, or `0` if unknown.
    /// The server uses this to reject requests whose total token count (prompt + max_tokens) exceeds.
    fn context_length(&self) -> u64 {
        0
    }
    fn as_any(&self) -> &dyn std::any::Any;
}

/// Coarse modality hint for serving-side heuristics.
/// Capability traits (`CausalLm`, `Encoder`, etc.) remain authoritative - this enum only powers request-routing shortcuts, not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModalityHint {
    TextInTextOut,
    VisionEncoder,
    AudioEncoderDecoder,
    Diffusion,
    MultimodalInTextOut,
    TextToSpeech,
    VoiceConversion,
    AudioVocoder,
}

/// Inputs for multimodal causal models (text + vision patches + audio mel frames).
#[derive(Debug, Clone)]
pub struct MultimodalInputs {
    pub input_ids: Tensor,
    pub image_patches: Option<Tensor>,
    pub mel_frames: Option<Tensor>,
    pub image_placeholder_mask: Option<Vec<usize>>,
    pub audio_placeholder_mask: Option<Vec<usize>>,
}

/// Every model implements this. It says nothing about modality.
pub trait Model: Send + Sync + crate::any::IntoAny {
    fn config(&self) -> &dyn ModelConfig;
    fn device(&self) -> &Device;
    /// Arithmetic type used for inner-product / softmax computation.
    /// Most backends compute in F32 or F16 regardless of how the weights are stored -.
    fn param_arith(&self) -> ArithType;
    /// Downcast to concrete type for debugging/inspection.
    fn as_any(&self) -> &dyn std::any::Any;
}

/// Autoregressive, token-level generation — dense transformers, Mamba, hybrids.
pub trait CausalLm: Model {
    fn new_session(&self) -> Box<dyn crate::session::SessionT>;

    /// T2: let the model install per-session hooks (e.g. recurrent
    /// snapshot/restore dispatch) right after the engine builds the session,
    /// before the first forward. Default no-op.
    fn prepare_session(&self, _session: &mut dyn crate::session::SessionT) {}

    /// Architecture hyperparameters, when the model can report them.
    /// Used by the engine's memory-sovereign admission gate (R4) to certify a request's footprint against currently-free.
    fn arch_hyperparams(&self) -> Option<ArchHyperparameters> {
        None
    }
    /// Transformer depth of this model, when it is layer-structured.
    /// Used by the engine to size per-model subsystems (e.g.
    fn num_layers_hint(&self) -> Option<usize> {
        None
    }
    /// Residual-stream width of this model, when known.
    /// Used by the engine's WI-SB2 admission guard for the activation working-set floor.
    fn hidden_size_hint(&self) -> Option<usize> {
        None
    }
    /// Small-M dispatch flavor of this model, when it can report one. The run
    /// path resolves the per-flavor policy from it (seed < toml < sidecar <
    /// env) and installs it around inference; the default keeps today's
    /// behavior (no policy installed).
    fn small_m_flavor(&self) -> Option<crate::small_m::ModelFlavor> {
        None
    }
    /// True when the model carries recurrent/SSM/conv state that a paged-KV
    /// prefix seed cannot reconstruct (hybrid GDN, short-conv, Mamba/SSM, RWKV).
    /// Radix prefix reuse must be blocked for such models unless recurrent
    /// checkpoints are explicitly restored.
    fn has_recurrent_state(&self) -> bool {
        false
    }
    /// Speculative decode counters, when the model wraps a speculative path.
    /// Plain models keep the default `None`.
    fn spec_stats(&self) -> Option<crate::spec_stats::SpecStats> {
        None
    }
    fn forward(
        &self,
        session: &mut dyn crate::session::SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        adapters: &[AdapterHandle],
    ) -> Result<Tensor>;
}

/// Multimodal autoregressive generation — accepts text tokens + vision/audio inputs.
pub trait MultimodalCausalLm: CausalLm {
    fn forward_multimodal(
        &self,
        session: &mut dyn crate::session::SessionT,
        inputs: &MultimodalInputs,
        positions: &Tensor,
        adapters: &[AdapterHandle],
    ) -> Result<Tensor>;
}

/// Sequence-state models - Mamba/SSM/hybrid.
/// These need an explicit state cache instead of KV blocks.
pub trait StatefulSequence: Model {
    fn init_state(&self, batch: usize) -> Box<dyn SsmState>;
    fn step(&self, state: &mut dyn SsmState, input: &Tensor) -> Result<Tensor>;
}

/// Per-sequence SSM state. Cheap to init/drop because Mamba-style state
/// is O(model dimension) per sequence, not O(sequence-length) like KV.
pub trait SsmState: Send {
    fn clone_snapshot(&self) -> Result<Box<dyn SsmState>>;
    fn restore_snapshot(&mut self, snap: &dyn SsmState) -> Result<()>;
    fn as_any(&self) -> &dyn std::any::Any;
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

/// Non-autoregressive encoders — vision towers, CLIP, audio encoders.
pub trait Encoder: Model {
    fn encode(&self, input: &Tensor) -> Result<Tensor>;
}

/// Encoder-decoder, cross-attention-conditioned generation - Whisper-style ASR.
/// The encoder runs once; the decoder consumes encoder output via cross-attention.
pub trait EncoderDecoderLm: Model {
    fn encode(&self, input: &Tensor) -> Result<Tensor>;
    fn decode_step(
        &self,
        session: &mut dyn crate::session::SessionT,
        encoder_out: &Tensor,
        input_ids: &Tensor,
    ) -> Result<Tensor>;
}

/// Iterative denoising models — UNet/DiT diffusion.
pub trait DiffusionModel: Model {
    /// One denoising step. Returns the predicted noise (epsilon-prediction),
    /// velocity (v-prediction), or sample, depending on scheduler.
    fn denoise_step(&self, latents: &Tensor, timestep: &Tensor, cond: &Tensor) -> Result<Tensor>;
    fn scheduler(&self) -> &dyn crate::model::NoiseScheduler;
}

/// Noise scheduler for diffusion / flow models. Concrete impls: DDPM,
/// DDIM, Euler, DPM++, Karras — registry-driven so models bring their own.
pub trait NoiseScheduler: Send + Sync {
    fn step(&self, model_output: &Tensor, latents: &Tensor, timestep: u32) -> Result<Tensor>;
}

/// Text-to-speech synthesis models (e.g. Kokoro, StyleTTS2).
pub trait TextToSpeechModel: Model {
    /// Synthesizes raw audio waveform samples from input phoneme/token IDs and style conditioning.
    fn synthesize(&self, phoneme_ids: &[u32], style: &Tensor, speed: f32) -> Result<Tensor>;
}

/// Voice conversion and speech-to-speech models (e.g. MeanVC2, FastU2++).
pub trait VoiceConversionModel: Model {
    /// Converts source mel spectrogram / audio features into target voice audio features.
    fn convert_voice(&self, source_mel: &Tensor, target_style: &Tensor) -> Result<Tensor>;
}

/// Neural audio vocoders (e.g. Vocos, iSTFTNet, HiFi-GAN).
pub trait AudioVocoder: Model {
    /// Decodes intermediate mel-spectrogram or latent features into raw time-domain audio samples.
    fn mel_to_audio(&self, mel: &Tensor) -> Result<Tensor>;
}
