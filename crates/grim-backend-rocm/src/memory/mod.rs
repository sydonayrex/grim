//! Device-side memory subsystem (Phase-3 §3.1 of the QKV spec). [see: `memory/`, `lib.rs`, `pool`, `DeviceScratchPool`]

pub mod allocator;
pub mod budget;
pub mod fault;
pub mod faultlog;
pub mod hugepage;
pub mod ledger;
pub mod pinned;
pub mod pool;
pub mod storage;
pub mod view;
pub mod vmm_slab;
pub mod vram_ledger;
