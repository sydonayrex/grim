//! `BlockDrafter` trait — block-diffusion drafter seam consuming target hidden-state taps.
//!
//! Replaces the context-free `DraftBackbone` + `MarkovHead` + `ConfidenceHead` triple
//! for DFlash2-style drafters. Draft rows never mutate live target state; drafter KV
//! is staged per round and published only for accepted rows.

use std::ops::Range;

use grim_core::error::Result;
use grim_core::session::SessionT;
use grim_tensor::Tensor;

use crate::draft_backbone::DraftBlock;

/// Verify-lane mode declared by a drafter adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyPath {
    /// Eager multi-row target verify with snapshot/restore rollback.
    Eager,
    /// Captured multi-row graph verify (requires bitwise parity proof).
    GraphM2,
}

impl VerifyPath {
    /// Whether this verify path uses a captured graph.
    pub fn is_graph(self) -> bool {
        matches!(self, VerifyPath::GraphM2)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            VerifyPath::Eager => "eager",
            VerifyPath::GraphM2 => "graph_m2",
        }
    }
}

/// Target intermediate hidden-state taps passed to a [`BlockDrafter`]'s context pass.
///
/// The concatenated tensor has layout `[rows, n_taps * hidden_size]`, matching the
/// column order of the drafter's `fc` projection. Optional scoring-layer handles
/// support HiDraft target-guided page selection without changing this seam.
#[derive(Clone)]
pub struct DeviceTaps {
    /// Concatenated tap residual streams `[num_rows, n_taps * hidden_size]`.
    pub hidden_taps: Tensor,
    /// Number of tokens covered by `hidden_taps`.
    pub num_rows: usize,
    /// Optional middle full-attention layer queries `[q_rows, num_heads * head_dim]`
    /// for HiDraft page scoring.
    pub scoring_queries: Option<Tensor>,
    /// Target scoring layer index (e.g. 29 of 48 for Inkling-2-Mini).
    pub scoring_layer: Option<usize>,
}

impl DeviceTaps {
    pub fn new(hidden_taps: Tensor, num_rows: usize) -> Self {
        Self {
            hidden_taps,
            num_rows,
            scoring_queries: None,
            scoring_layer: None,
        }
    }

    pub fn with_scoring_queries(mut self, queries: Tensor, layer: usize) -> Self {
        self.scoring_queries = Some(queries);
        self.scoring_layer = Some(layer);
        self
    }
}

/// Parallel block drafter conditioned on target hidden-state taps.
///
/// Lifecycle per speculative decode step:
/// 1. `ingest_context` — project target taps into staged drafter KV (no live mutation).
/// 2. `draft` — run one query pass over `[anchor, MASK * depth]` and return point-mass tokens.
/// 3. Target verifies `1 + verify_len` rows and produces `accepted`.
/// 4. `commit(accepted)` publishes accepted rows to live drafter KV, or `rollback()` discards
///    all staged rows on rejection.
pub trait BlockDrafter: Send + Sync {
    /// Target layer (or loop application) indices whose residual streams are tapped.
    fn tap_layers(&self) -> &[usize];

    /// Maximum query block length: `1 + n_spec` (anchor plus mask tokens).
    fn block_len(&self) -> usize;

    /// Ingest `rows` from `taps` into the drafter's staged KV cache.
    fn ingest_context(
        &self,
        session: &mut dyn SessionT,
        taps: &DeviceTaps,
        rows: Range<usize>,
    ) -> Result<()>;

    /// Propose up to `depth` tokens conditioned on `anchor` and the drafter KV.
    /// Returned `DraftBlock` has `point_mass == true`.
    fn draft(
        &self,
        session: &mut dyn SessionT,
        anchor: u32,
        depth: usize,
    ) -> Result<DraftBlock>;

    /// Publish `accepted` staged rows into live drafter KV and discard the rest.
    fn commit(&self, session: &mut dyn SessionT, accepted: usize) -> Result<()>;

    /// Discard all staged drafter KV rows from the current round.
    fn rollback(&self, session: &mut dyn SessionT) -> Result<()>;

    /// Optional zero-copy GPU ingest path (gather taps from device pointers).
    fn ingest_context_from_device_taps(
        &self,
        _tap_ptrs: [u64; 4],
        _rows: usize,
        _row_offset: usize,
    ) -> Result<bool> {
        Ok(false)
    }

    /// ROCm device ordinal hosting this drafter's GPU state, if GPU-resident.
    fn gpu_device_ordinal(&self) -> Option<usize> {
        None
    }

    /// ROCm stream pointer for drafter GPU state.
    fn gpu_stream_ptr(&self) -> Option<*mut std::ffi::c_void> {
        None
    }

    /// Clear all live and staged drafter KV (called on fresh prompt / new session).
    fn reset(&self) {}
}
