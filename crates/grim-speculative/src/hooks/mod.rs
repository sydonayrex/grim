//! Seam hooks (Task 0): call sites the MTP lanes fill in without touching
//! `speculative_wrapper.rs`. Signatures are frozen after the seam merge.

pub mod greedy;
pub mod ledger;
pub mod source;
pub mod stats;
pub mod tree;
pub mod verify;
pub use verify::{sparse_verify_depth, sparse_verify_enabled};

/// Verify windows run in speculative state and a partial accept advances the
/// anchor by exactly its accepted rows with the device commit kernels
/// (`grim_gdn_commit_{ssm,conv}_n`). The predicate lives in grim-core so the
/// model's window-row recording and this gate cannot disagree.
pub use grim_core::env_config::commit_plane_enabled;

