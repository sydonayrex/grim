//! Seam hooks (Task 0): call sites the MTP lanes fill in without touching
//! `speculative_wrapper.rs`. Signatures are frozen after the seam merge.

pub mod greedy;
pub mod ledger;
pub mod source;
pub mod stats;
pub mod tree;
pub mod verify;

/// `GRIM_SPEC_COMMIT_PLANE=1`: verify windows run in speculative state and a
/// partial accept advances the anchor by exactly its accepted rows with the
/// device commit kernels (`grim_gdn_commit_{ssm,conv}_n`).
pub fn commit_plane_enabled() -> bool {
    matches!(
        std::env::var("GRIM_SPEC_COMMIT_PLANE").as_deref(),
        Ok("1" | "true" | "on")
    )
}
