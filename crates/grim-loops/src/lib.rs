//! `grim-loops` — retrofitted recurrent-depth looping for non-looped dense and MoE transformers.
//!
//! Supports Prelude -> Core (x T) -> Coda execution with zero base-weight duplication:
//! - Unified single-stream (`hc_count = 1`, e.g. `Qwen3.8-27B`, `Llama`) and 4-stream
//!   HyperConnection (`hc_count = 4`, e.g. `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`) math.
//! - Multi-schema `.safetensors` + `.json` adapter loader (`loopedqwen` v1..v4.1, `alesha_v3`,
//!   `looped-qwen4-exp-v1`).
//! - Pre-folded, GPU-pre-transposed pass-conditioned LoRA slices with optional output row
//!   permutation (`attn_q_perm`).
//! - `LoopCD-Hidden` extrapolation with `<think>`-span gating, FP32 outlier channel masking,
//!   Riccati orbit damping, and EchoLock adaptive halting.
//! - Architecture-agnostic [`LoopableBackbone`] trait and [`LoopRunner`] orchestrator.

pub mod config;
pub mod guards;
pub mod loader;
pub mod lora;
pub mod math;
pub mod runner;

pub use config::{
    LoopCdRef, LoopCdRmsMode, LoopConfig, LoopOverrides, LoopSchema, MixerSource, SHatMode,
    clamp_pass_slot,
};
pub use guards::{
    EchoLockHaltState, ThinkingSpanTracker, detect_outlier_mask_f32, riccati_damp_step,
};
pub use loader::{LoadedLoopAdapter, load_loop_adapter};
pub use lora::{LayerLoraBank, LoopLoraTarget, PreFoldedLoraSlice};
pub use math::{
    GroupedRmsNorm, PreFoldedCrossPassMixer, PreFoldedWorkspaceEntry, apply_loop_cd_hidden,
    rms_match_grouped_f32,
};
pub use runner::{LoopRunner, LoopableBackbone, StreamLayout};
