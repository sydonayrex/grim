//! Core model traits, session state, KV cache abstractions, sampler pipelines, and error types.

pub mod any;
pub mod architecture;
pub mod catalog;
pub mod client;
pub mod config;
pub mod disagg_placement;
pub mod dual_gpu_split;
pub mod env_config;
pub mod error;
pub mod graph_policy;
pub mod hyperparams;
pub mod kv_cache;
pub mod memory_certificate;
pub mod model;
pub mod paths;
pub mod rng;
pub mod sampler;
pub mod session;
pub mod small_m;
pub mod spec_stats;
pub mod telemetry;

pub use architecture::{ModelArchitecture, TensorNamingRegistry, TensorRole};
pub use catalog::{ModelEntry, list_local_models, resolve_model_path};
pub use client::{
    DownloadProgress, download_model, download_model_with_progress, is_bind_address_allowed,
};
pub use disagg_placement::{
    GpuCapability, PlacementAdvice, advise_placement, bandwidth_split, validate,
};
pub use env_config::{Backend, RuntimeEnv};
pub use error::{Error, Result, TensorError};
pub use hyperparams::{
    ArchHyperparameters, HyperparameterExtractor, MetadataLookup, fit_context_to_vram,
    kv_bytes_per_token,
};
pub use kv_cache::KvCache;
pub use memory_certificate::{
    AuthorityGrade, BoundaryVector, ExactnessContract, MemoryCertificate, ModelInventory,
};
pub use model::{
    AudioVocoder, CausalLm, DiffusionModel, Encoder, EncoderDecoderLm, ModalityHint, Model,
    ModelConfig, NoiseScheduler, SsmState, StatefulSequence, TextToSpeechModel,
    VoiceConversionModel,
};
pub use paths::{grim_config_dir, grim_log_dir, grim_models_dir, grim_plugins_dir, home_dir};
pub use sampler::Sampler;
pub use session::{DeterminismMode, GraphBuilder, Session};
pub use spec_stats::SpecStats;
pub use telemetry::{
    FallbackEvent, FallbackReason, FastPathCollector, FastPathEntry, FastPathStatus,
    emit_fallback, fallback_enabled, strict_fastpath_enabled,
};
