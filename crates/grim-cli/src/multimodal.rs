//! `grim multimodal` — Top-level routing shell for Vision, Audio, and Diffusion workflows.

use clap::Subcommand;
use grim_core::error::{Error, Result};
use std::path::PathBuf;

#[derive(Subcommand, Debug)]
pub enum MultimodalCmd {
    /// Vision model operations (image encoding and VLM embeddings).
    Vision {
        #[command(subcommand)]
        cmd: VisionCmd,
    },
    /// Audio model operations (speech-to-text transcription and audio tokens).
    Audio {
        #[command(subcommand)]
        cmd: AudioCmd,
    },
    /// Diffusion operations (text-to-image and latent diffusion generation).
    Diffusion {
        #[command(subcommand)]
        cmd: DiffusionCmd,
    },
}

#[derive(Subcommand, Debug)]
pub enum VisionCmd {
    /// Encode an image into embedding tensors using a Vision Transformer model.
    Encode {
        /// Path to input image file (PNG or JPEG).
        #[arg(short, long)]
        image: PathBuf,
        /// Vision tower GGUF, text checkpoint with a sibling mmproj, or catalog name.
        #[arg(short, long)]
        model: String,
    },
}

#[derive(Subcommand, Debug)]
pub enum AudioCmd {
    /// Transcribe speech audio into text using an ASR model.
    Transcribe {
        /// Path to input audio file (WAV, MP3, FLAC).
        #[arg(short, long)]
        audio: PathBuf,
        /// Model name or path (e.g. Whisper, WavTokenizer).
        #[arg(short, long)]
        model: String,
    },
}

#[derive(Subcommand, Debug)]
pub enum DiffusionCmd {
    /// Generate an image from a text prompt using a diffusion model.
    Generate {
        /// Text prompt describing the desired image.
        #[arg(short, long)]
        prompt: String,
        /// Output path for the generated image (PNG).
        #[arg(short, long, default_value = "output.png")]
        output: PathBuf,
        /// Model name or path (e.g. Diffusion-Gemma, StableDiffusion).
        #[arg(short, long)]
        model: String,
    },
}

pub fn cmd_multimodal(cmd: MultimodalCmd) -> Result<()> {
    // Every arm validates inputs against the real catalog and fails with a precise, actionable error.
    // No arm prints a success banner for an unwired pipeline (registry item 1 in fit-it-damn-you.md.
    match cmd {
        MultimodalCmd::Vision { cmd } => match cmd {
            VisionCmd::Encode { image, model } => {
                println!("=== Grim Multimodal: Vision ===");
                println!("Image Input : {}", image.display());
                println!("Model       : {model}");
                if !image.exists() {
                    return Err(Error::Config(format!(
                        "image file not found: {}",
                        image.display()
                    )));
                }
                // `model` may be a vision/mmproj GGUF, a text checkpoint whose
                // sibling mmproj should be used, or a catalog name resolving to
                // either.
                let given = std::path::Path::new(&model);
                let candidate: PathBuf = if given.is_file() {
                    given.to_path_buf()
                } else if given.exists() {
                    return Err(Error::Config(format!(
                        "'{model}' is a directory; pass the mmproj/vision GGUF file"
                    )));
                } else {
                    grim_core::catalog::resolve_model_preferring_grim(&model).ok_or_else(|| {
                        Error::Config(format!(
                            "vision model '{model}' is neither an existing file nor in the \
                             catalog. Pass the mmproj/vision GGUF path directly."
                        ))
                    })?
                };
                let model_path: PathBuf =
                    if grim_models_transformer::qwen4exp_flash_next::Qwen38FlashNext::is_mmproj_candidate(&candidate) {
                        candidate
                    } else {
                        // A text checkpoint: pair its sibling mmproj, the same
                        // way the engine does.
                        grim_models_transformer::qwen4exp_flash_next::Qwen38FlashNext::discover_mmproj(
                            candidate.to_str().unwrap_or(""),
                        )
                        .ok_or_else(|| {
                            Error::Config(format!(
                                "'{}' is not a vision tower and no sibling mmproj GGUF was \
                                 found; pass the mmproj path directly.",
                                candidate.display()
                            ))
                        })?
                    };
                let path_str = model_path.to_str().ok_or_else(|| {
                    Error::Config(format!("model path is not UTF-8: {}", model_path.display()))
                })?;
                let provider = grim_format::tprov::GgufProvider::open(path_str).map_err(|e| {
                    Error::Config(format!("cannot open vision checkpoint '{path_str}': {e}"))
                })?;
                let cfg = grim_models_vision::qwen3vl_clip::Qwen3VlClipConfig::from_provider(
                    &provider,
                )
                .map_err(|e| {
                    Error::Config(format!("'{path_str}' is not a supported vision tower: {e}"))
                })?;
                let clip = grim_models_vision::qwen3vl_clip::Qwen3VlClip::load(&provider, cfg.clone())
                    .map_err(|e| Error::Config(format!("cannot load vision weights: {e}")))?;

                let rgb = grim_models_vision::qwen4_preprocess::load_rgb_image(&image)
                    .map_err(|e| Error::Config(format!("cannot decode image: {e}")))?;
                // The processor's resize budget (preprocessor_config.json).
                let geom = grim_models_vision::qwen4_preprocess::image_geometry(
                    rgb.height,
                    rgb.width,
                    cfg.patch_size,
                    cfg.spatial_merge_size,
                    65536,
                    16_777_216,
                )
                .map_err(|e| Error::Config(format!("image geometry: {e}")))?;
                let pixels = grim_models_vision::qwen4_preprocess::preprocess_rgb(
                    &rgb,
                    geom.height,
                    geom.width,
                    &cfg.image_mean,
                    &cfg.image_std,
                )
                .map_err(|e| Error::Config(format!("image preprocessing: {e}")))?;
                let emb = clip
                    .forward_cpu(&pixels, geom.height, geom.width)
                    .map_err(|e| Error::Config(format!("vision forward: {e}")))?;

                println!(
                    "Resized     : {}x{} ({} patches, {} merged tokens)",
                    geom.height, geom.width, geom.patches, geom.tokens
                );
                println!(
                    "Embedding   : {} values ({} tokens x {} dims)",
                    emb.len(),
                    geom.tokens,
                    cfg.projection_dim
                );
                let n = emb.len().max(1) as f32;
                let mean: f32 = emb.iter().sum::<f32>() / n;
                let rms: f32 = (emb.iter().map(|v| v * v).sum::<f32>() / n).sqrt();
                println!("Stats       : mean {mean:.6} rms {rms:.6}");
                Ok(())
            }
        },
        MultimodalCmd::Audio { cmd } => match cmd {
            AudioCmd::Transcribe { audio, model } => {
                println!("=== Grim Multimodal: Audio ===");
                println!("Audio Input : {}", audio.display());
                println!("Model       : {model}");
                if !audio.exists() {
                    return Err(Error::Config(format!(
                        "audio file not found: {}",
                        audio.display()
                    )));
                }
                let resolved = grim_core::catalog::resolve_model_preferring_grim(&model)
                    .ok_or_else(|| {
                        Error::Config(format!(
                            "ASR model '{model}' not found in the catalog. Transcription \
                             requires a Whisper-family GGUF; pull one and retry."
                        ))
                    })?;
                Err(Error::Config(format!(
                    "ASR pipeline is not wired in this build: '{}' resolved but the Whisper \
                     mel-encoder → decoder → detokenize path has no runtime caller. The \
                     whisper structs are real; wiring lands with the first ASR model release.",
                    resolved.display()
                )))
            }
        },
        MultimodalCmd::Diffusion { cmd } => match cmd {
            DiffusionCmd::Generate {
                prompt,
                output,
                model,
            } => {
                println!("=== Grim Multimodal: Diffusion ===");
                println!("Prompt      : \"{prompt}\"");
                println!("Output File : {}", output.display());
                println!("Model       : {model}");
                let resolved = grim_core::catalog::resolve_model_preferring_grim(&model)
                    .ok_or_else(|| {
                        Error::Config(format!(
                            "diffusion model '{model}' not found in the catalog. Generation \
                             requires a UNet + DDIM checkpoint; pull one and retry."
                        ))
                    })?;
                Err(Error::Config(format!(
                    "diffusion pipeline is not wired in this build: '{}' resolved but the \
                     Unet2D + DdimScheduler sampling loop has no runtime caller. The structs \
                     are real; wiring lands with the first diffusion model release.",
                    resolved.display()
                )))
            }
        },
    }
}
