//! `grim-speculative` - default-on speculative decoding for Grim.
//! Per §5.3, the engine picks one of three paths automatically: - **Native MTP** - when.

pub mod block_drafter;
pub mod confidence_head;
pub mod confidence_scheduler;
pub mod depth_tuner;
pub mod dflash2_adapter;
pub mod distill;
pub mod draft_backbone;
pub mod draft_vocab_tiers;
pub mod eagle3_drafter;
pub mod entropy_confidence_head;
pub mod hooks;
pub use hooks::verify::{sparse_verify_depth, sparse_verify_enabled};
pub mod llama_mtp_adapter;
pub mod qwen35_mtp_adapter;
pub mod mamba_speculative;
pub mod markov_head;
pub mod may_verify;
mod inkling2_mtp_adapter;
pub mod mtp_provider_adapter;
pub mod m2_graph_provider;
pub use m2_graph_provider::M2GraphProvider;
pub mod mtp_draft_backbone;
pub mod native_mtp;
pub mod draft_policy;
pub mod replay_state;
pub mod draft_tree;
pub mod speculative_wrapper;
pub mod suffix_drafter;

pub mod tiny_draft_backbone;
pub mod uniform_markov_head;
pub mod verify_width;

pub use block_drafter::{BlockDrafter, DeviceTaps, VerifyPath};
pub use confidence_head::ConfidenceHead;
pub use dflash2_adapter::{
    DFlash2Adapter, DFlash2Counters, DFlash2ModelDrafter, Inkling2TargetHead, TargetHeadBorrow,
};
pub use confidence_scheduler::{
    ConfidenceScheduler, SpeculationConfig, SpeculationDepthConfig, ThroughputProfile,
};
pub use depth_tuner::{
    AdaptiveDepthBandit, AdaptiveDepthConfig, DepthController, SpeculativeDepthPidConfig,
    SpeculativeDepthPidController,
};
pub use draft_policy::{draft_policy_enabled, DraftPolicy, DraftSource};
pub use may_verify::{spec_may_verify_enabled, FallbackConfig, MayVerifyGate, SpecFallback, CrossRequestBudget};
pub use inkling2_mtp_adapter::{inkling2_graph_mtp_active, inkling2_verify_guard_serves_per_row, Inkling2MtpGraphAdapter};
pub use mtp_provider_adapter::MtpProviderAdapter;
pub use mtp_draft_backbone::MtpDraftBackbone;
pub use distill::{compress_distill_report, train_speculative_draft};
pub use draft_backbone::{DraftBackbone, DraftBlock};
pub use draft_vocab_tiers::{vocab_tiers_enabled, DraftVocabTiers, MIN_TIER_OBSERVATIONS};
pub use draft_tree::{
    path_q, verify_tree_greedy, verify_tree_stochastic, DraftTree, DraftTreeNode, TreeBuildConfig,
    TreeVerification,
};
pub use eagle3_drafter::Eagle3Drafter;
pub use entropy_confidence_head::EntropyConfidenceHead;
pub use llama_mtp_adapter::LlamaMtpAdapter;
pub use qwen35_mtp_adapter::Qwen35MtpAdapter;
pub use mamba_speculative::{MambaSpeculativeEngine, MambaStepState};
pub use markov_head::MarkovHead;
pub use native_mtp::NativeMtp;
pub use speculative_wrapper::{SpeculativeCausalLm, SpeculativeTelemetry, SpeculativeVerifier, Strategy};
pub use suffix_drafter::SuffixDrafter;
pub use tiny_draft_backbone::TinyDraftBackbone;
pub use uniform_markov_head::UniformMarkovHead;
pub use verify_width::{WidthConfig, WidthController};
pub use replay_state::ReplayRing;

#[cfg(test)]
mod verify_decision_exactness;
