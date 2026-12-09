//! Seam hooks (Task 0): call sites the MTP lanes fill in without touching
//! `speculative_wrapper.rs`. Signatures are frozen after the seam merge.

pub mod greedy;
pub mod ledger;
pub mod source;
pub mod stats;
pub mod tree;
pub mod verify;
