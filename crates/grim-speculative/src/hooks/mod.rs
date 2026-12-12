//! Seam hooks (Task 0): call sites the MTP lanes fill in without touching
//! `speculative_wrapper.rs`. Signatures are frozen after the seam merge.
//!
//! Ported subset: only the ledger is here. The other seam modules
//! (`greedy`, `source`, `stats`, `tree`, `verify`) and the `commit_plane`
//! predicate live on the MTP branch and come over with the lanes that use them.

pub mod ledger;
