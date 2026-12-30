//! Paged KV cache memory pool, logical block tables, prefix sharing, and multi-tier spilling.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};

use grim_backend_cpu::CpuDevice;
use grim_core::error::{Error, Result};
use grim_core::kv_cache::KvCache;
use grim_kvquant::{CompressedKvBlock, KvCompressor};
pub use grim_kvtransport::{BlockId as TransportBlockId, CacheTier, SharedSpillManager};
use grim_tensor::{DType, Device, Shape, Tensor};

/// MoE resident-set HBM budget (`rocm_kernel_plan.md` WI-C).
pub mod moe_budget;

pub use moe_budget::{
    ElasticMoEAllocation, ExpertDispatchPlan, ExpertPlacementTier, ForesightSwapWindow,
    LayerQuotaExpertCache, LruResidencyTracker, MoeResidentBudget, ResidentTier,
    TieredExpertConfig, TieredExpertPlacement, UseCappedResidentPolicy, moe_layer_quota_enabled,
    moe_use_victim_enabled,
};
pub use grim_core::memory_certificate::{
    check_host_alloc_budget, probe_host_ram_budget, HostRamBudget,
};

/// Block-granular radix tree for prefix (RadixAttention-style) KV sharing.
pub mod radix;

pub use radix::RadixTree;

/// Liveness interval-coloring arena packer and step-level lending (`rad_bufplan`).
pub mod bufplan;

/// WS-5b: Elastic slab pool with Conflict #2 pin/graph safety guard.
pub mod elastic_slab;

/// Bounded-window shared-backing weight pipeline.
pub mod window_pipeline;

/// Semantic-aware state caching for recurrent/hybrid-attention models.
pub mod semantic_anchor;

pub use semantic_anchor::{
    CheckpointId, DualRecurrentSlot, RecurrentCheckpointPool, RecurrentLayerState,
    RecurrentStateCheckpoint, SemanticAnchorRegistry, SharedSessionSnapshot,
};

/// Paged KV cache device-resident mirror and asynchronous tiering coordinator (F10).
pub mod kv_mirror;

pub use kv_mirror::{KvDeviceMirror, KvDeviceMirrorConfig, MirrorSyncState};

/// Host reference of the decode-time KV arena layouts: packed block codecs,
/// per-token sizing and the logical-to-physical page table.
pub mod kv_arena;

pub use kv_arena::{
    ArenaAllocation, K8_BLOCK_BYTES, KVQ_HEAD_BLOCK, KvArenaFormat, KvPageTable, V4_BLOCK_BYTES,
    plan_arena,
};

/// NVMe disk persistence for cross-process hybrid prefix checkpoints (Phase E).
pub mod prefix_store;

pub use prefix_store::{
    hash_tokens_u64, DiskPrefixStore, ModelEnvFingerprint, PrefixCheckpoint, PrefixCheckpointMeta,
    PrefixCheckpointReject, PrefixKvDtype,
};

/// Chunk-aligned intermediate hidden-state cache on host pinned memory.
pub mod hidden_state_store;

pub use hidden_state_store::{
    HiddenStateChunk, HiddenStateKey, HiddenStateStore, SharedHiddenStateStore,
};

/// Multimodal vision and audio dense embedding cache.
pub mod encoder_cache;

pub use encoder_cache::{EncoderCache, EncoderEmbedding, EncoderKey, SharedEncoderCache};

/// Conversation checkpoint cache (astrum P10 + WS-3a cost-aware & divergence-sig).
pub mod conversation_checkpoint;
pub use conversation_checkpoint::{
    CheckpointKind, ConversationCheckpoint, ConversationCheckpointCache, DivergenceSignatureRing,
    RestoredState,
};

/// Heterogeneous KV layer grouping and layout metadata.
pub mod moment_residual;

// Lane W (production tiered-KV wire): re-exports so downstream consumers
// (grim-models-transformer) can reach the tier plan / budget ledger / f64
// oracle without new direct workspace deps. Purely additive.
pub use grim_kvquant::moment_box::{
    exact_attention as kv_exact_attention, merge_attention_partials as kv_merge_attention_partials,
    AttentionPartial as KvAttentionPartial,
};
pub use grim_scheduler::{
    DemoteTarget as KvDemoteTarget,
    plan_tiered_attention_step as kv_plan_tiered_attention_step, KvBudgetLedger, KvVramBudget,
    TierAction as KvTierAction,
};

pub mod layer_groups;

pub use layer_groups::{LayerGroupIdentity, LayerGroupRegistry};

pub const BLOCK_SIZE: usize = 16;

pub type BlockId = usize;

impl grim_kvtransport::KvBlockStore for KvBlockPool {
    fn num_blocks(&self) -> usize {
        self.num_blocks()
    }
    fn block_elem_per_token(&self) -> usize {
        self.num_heads * self.head_dim
    }
    fn block_size(&self) -> usize {
        BLOCK_SIZE
    }
    fn write_keys(&mut self, id: BlockId, keys: &[f32], num_tokens: usize) {
        self.write_keys(id, keys, num_tokens);
    }
    fn write_values(&mut self, id: BlockId, values: &[f32]) {
        self.write_values(id, values);
    }
    fn block_is_received(&self, id: BlockId) -> bool {
        self.block_is_received(id)
    }
    fn block_num_tokens(&self, id: BlockId) -> Option<usize> {
        KvBlockPool::block_num_tokens(self, id)
    }
    // F8/F10: pull-mode fetch support. The inherent methods already exist; they were just never exposed through the trait
    // the KV receiver server is generic over, so the server had no way to answer a fetch request.
    fn read_keys(&self, id: BlockId) -> Option<Vec<f32>> {
        if id < self.num_blocks() {
            Some(KvBlockPool::read_keys(self, id).to_vec())
        } else {
            None
        }
    }
    fn read_values(&self, id: BlockId) -> Option<Vec<f32>> {
        if id < self.num_blocks() {
            Some(KvBlockPool::read_values(self, id).to_vec())
        } else {
            None
        }
    }
    fn read_layer_keys(&self, id: BlockId, layer_idx: u32) -> Option<Vec<f32>> {
        self.read_layer_keys(id, layer_idx as usize)
            .map(|s| s.to_vec())
    }
    fn read_layer_values(&self, id: BlockId, layer_idx: u32) -> Option<Vec<f32>> {
        self.read_layer_values(id, layer_idx as usize)
            .map(|s| s.to_vec())
    }
    fn write_layer_keys(&mut self, id: BlockId, layer_idx: u32, keys: &[f32], num_tokens: usize) {
        self.write_layer_keys(id, layer_idx as usize, keys, num_tokens);
    }
    fn write_layer_values(&mut self, id: BlockId, layer_idx: u32, values: &[f32]) {
        self.write_layer_values(id, layer_idx as usize, values);
    }
    fn try_write_layer_keys(
        &mut self,
        id: BlockId,
        layer_idx: u32,
        keys: &[f32],
        num_tokens: usize,
    ) -> Result<()> {
        self.try_write_layer_keys(id, layer_idx as usize, keys, num_tokens)
    }
    fn try_write_layer_values(
        &mut self,
        id: BlockId,
        layer_idx: u32,
        values: &[f32],
    ) -> Result<()> {
        self.try_write_layer_values(id, layer_idx as usize, values)
    }
}

/// Physical layer storage for a block: either raw f32 or packed quantized bytes.
#[derive(Clone, Debug, PartialEq)]
pub enum LayerStorage {
    DenseF32 { keys: Vec<f32>, values: Vec<f32> },
    Packed { format: grim_tensor::PagedKvQuantFormat, bytes: Vec<u8> },
}

/// One physical KV block in the pool.
struct KvBlock {
    _id: BlockId,
    /// Flat `[BLOCK_SIZE, num_kv_heads, head_dim]` for keys (layer 0).
    key_data: Vec<f32>,
    /// Flat `[BLOCK_SIZE, num_kv_heads, head_dim]` for values (layer 0).
    value_data: Vec<f32>,
    /// Per-layer key storage for multi-layer handoffs.
    layer_keys: Vec<Vec<f32>>,
    /// Per-layer value storage for multi-layer handoffs.
    layer_values: Vec<Vec<f32>>,
    /// Optional packed storage per layer (WhiteCrow or NVFP4) behind GRIM_PACKED_POOL=1.
    layer_packed: Vec<Option<LayerStorage>>,
    num_tokens: usize,
    /// Whether this block has received real KV data (via `store_kv`, network ingestion, or explicit `write_keys`).
    /// Replaces the fragile non-zero-content sniff in the decode fetch loop: a genuinely all-zero KV block.
    received: bool,
    /// Current tier residency (Phase 2.3): explicit so promotion can be
    /// decided without re-querying the spill manager.
    location: CacheTier,
    /// Whether this block's current contents are mirrored cleanly on host memory.
    clean_on_host: bool,
}

/// Outcome of a single demote-before-drop operation.
/// Recorded so callers (engine, telemetry) can observe the tier migration without holding an internal mutator.
#[derive(Debug, Clone)]
pub struct DemotionRecord {
    pub block_id: BlockId,
    pub from_tier: CacheTier,
    pub to_tier: CacheTier,
    /// Bytes freed on the GPU tier after the demotion.
    pub bytes_freed: usize,
    /// Bytes consumed by the destination tier.
    pub bytes_consumed: usize,
}

/// Shared pool of physical blocks, pre-allocated.
/// The pool optionally carries: - a [`KvCompressor`] - any block whose allocation history would be.
/// WI-HYBRID-ATTENTION-OFFLOAD Phase 1: spill-path counters. Cache-level
/// instrumentation for demote/promote/reclaim so the offload tier is
/// observable (plan gap 2).
#[derive(Default, Clone, Copy)]
pub struct SpillTelemetry {
    /// Blocks whose contents were demoted out of GPU residency.
    pub demoted_blocks: u64,
    /// Blocks restored from spill back into GPU residency.
    pub promoted_blocks: u64,
    /// Spilled GPU pages reclaimed to satisfy an allocation after the free
    /// list and cold eviction were exhausted (contents remain authoritative
    /// in spill; the prefix-tree mapping is pruned so the bid cannot be
    /// attended or promoted while reused).
    pub reclaimed_for_alloc: u64,
}

/// Per-layer KV geometry configuration (e.g. for heterogeneous topologies and indexer-K caches).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerGeom {
    pub elem: usize,
}

pub struct KvBlockPool {
    blocks: Vec<KvBlock>,
    free_list: VecDeque<BlockId>,
    /// Optional per-layer element count; falls back to uniform `BLOCK_SIZE * num_heads * head_dim`.
    layer_geoms: HashMap<usize, LayerGeom>,
    /// Block id → refcount; 0 means released and eligible for tiering.
    ref_counts: HashMap<BlockId, u32>,
    /// Prefix caching: block-granular radix tree (§5.1).
    /// Keys by block content, so partial/branching prefix sharing across requests works instead of the old.
    prefix_tree: RadixTree,
    /// SsmStatePool containing fixed-size state tensors for Mamba/SSM architectures (§5.1)
    ssm_states: HashMap<u32, Vec<f32>>,
    /// Checkpoint pool for recurrent/hybrid-attention models anchored at semantic boundaries.
    pub recurrent_checkpoints: RecurrentCheckpointPool,
    /// Message-boundary conversation checkpoint cache (`GRIM_ASTRUM_CONVERSATION_CKPT=1`).
    pub conversation_checkpoints: crate::conversation_checkpoint::ConversationCheckpointCache,
    /// Registry of semantic boundary token IDs (e.g. <think>, </tool_call>).
    pub anchor_registry: SemanticAnchorRegistry,
    /// Layout configuration: block-major switch tied to the rocm-aiter feature flag
    block_major_layout: bool,
    /// Block ids that recently had their refcount drop to zero - kept here for one
    /// cycle so the next `free` knows there might be data in the spill tier to return.
    recently_zero: VecDeque<BlockId>,
    /// Set of block IDs whose contents have been modified on the GPU tier
    /// and have not yet been synchronized/flushed to the host device mirror.
    dirty_blocks: HashSet<BlockId>,
    /// Device-resident KV mirror managing dual-tier host replication and watermark eviction.
    pub device_mirror: KvDeviceMirror,
    num_heads: usize,
    head_dim: usize,
    /// Target hardware device ordinal assigned to this pool (default 0).
    device_ordinal: usize,
    /// Optional Reference-Plus-Ring sliding window (R-SWA).
    pub seq_window: Option<SeqWindow>,
    /// Optional assigned layer index range [start_layer, end_layer) for pipeline parallelism.
    layer_range: Option<(usize, usize)>,
    compressor: Option<Arc<dyn KvCompressor>>,
    spill: Option<Arc<SharedSpillManager>>,
    /// Number of bytes per block (`BLOCK_SIZE * num_heads * head_dim * 4`).
    block_bytes: usize,
    /// WI-HYBRID: spill-path counters (demote/promote/reclaim).
    pub spill_telemetry: SpillTelemetry,
}

impl KvBlockPool {
    pub fn new(capacity: usize, num_heads: usize, head_dim: usize) -> Self {
        Self::new_on_device(capacity, num_heads, head_dim, 0)
    }

    /// Construct a new KV block pool pinned to a specific hardware device ordinal.
    pub fn new_on_device(
        capacity: usize,
        num_heads: usize,
        head_dim: usize,
        device_ordinal: usize,
    ) -> Self {
        let block_elem = BLOCK_SIZE * num_heads * head_dim;
        let mut blocks = Vec::with_capacity(capacity);
        let mut free_list = VecDeque::with_capacity(capacity);
        for i in 0..capacity {
            blocks.push(KvBlock {
                _id: i,
                key_data: vec![0.0; block_elem],
                value_data: vec![0.0; block_elem],
                layer_keys: Vec::new(),
                layer_values: Vec::new(),
                layer_packed: Vec::new(),
                num_tokens: 0,
                received: false,
                location: CacheTier::Gpu,
                clean_on_host: false,
            });
            free_list.push_back(i);
        }
        let block_major_layout = cfg!(feature = "rocm-aiter");
        let device_mirror = KvDeviceMirror::new(
            capacity,
            num_heads,
            head_dim,
            KvDeviceMirrorConfig::default(),
        );
        Self {
            blocks,
            free_list,
            layer_geoms: HashMap::new(),
            ref_counts: HashMap::new(),
            prefix_tree: RadixTree::new(BLOCK_SIZE),
            ssm_states: HashMap::new(),
            // T2 hybrid prefix reuse: each checkpoint carries the full device
            // GDN+conv state (~149 MB for the 27B's 48 recurrent layers), so the
            // pool is bounded at 4 by default (~0.6 GB). The old default of 64
            // would reserve ~9.5 GB of host memory for state that is only useful
            // with `GRIM_HYBRID_PREFIX=1`. `GRIM_HYBRID_PREFIX_POOL` overrides.
            recurrent_checkpoints: RecurrentCheckpointPool::new(
                std::env::var("GRIM_HYBRID_PREFIX_POOL")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .filter(|&v| v > 0)
                    .unwrap_or(4),
            ),
            conversation_checkpoints:
                crate::conversation_checkpoint::ConversationCheckpointCache::default(),
            anchor_registry: SemanticAnchorRegistry::new(vec![151644, 151645, 32000, 32001]),
            block_major_layout,
            recently_zero: VecDeque::new(),
            dirty_blocks: HashSet::new(),
            device_mirror,
            num_heads,
            head_dim,
            device_ordinal,
            seq_window: None,
            layer_range: None,
            compressor: None,
            spill: None,
            block_bytes: block_elem * std::mem::size_of::<f32>(),
            spill_telemetry: SpillTelemetry::default(),
        }
    }

    /// Pin this KV block pool to a specific pipeline stage layer range [start_layer, end_layer).
    pub fn with_layer_range(mut self, start_layer: usize, end_layer: usize) -> Self {
        self.layer_range = Some((start_layer, end_layer));
        self
    }

    /// Set a custom KV geometry for a specific layer.
    pub fn with_layer_geom(mut self, layer: usize, geom: LayerGeom) -> Self {
        self.layer_geoms.insert(layer, geom);
        self
    }

    /// Hardware device ordinal assigned to this pool.
    pub fn device_ordinal(&self) -> usize {
        self.device_ordinal
    }

    /// Pipeline stage layer range assigned to this pool, if any.
    pub fn layer_range(&self) -> Option<(usize, usize)> {
        self.layer_range
    }

    /// Check if this KV pool manages the specified transformer layer.
    pub fn owns_layer(&self, layer_idx: usize) -> bool {
        match self.layer_range {
            Some((start, end)) => layer_idx >= start && layer_idx < end,
            None => true,
        }
    }

    /// Attach a runtime KV compressor. The pool calls it during
    /// `free_with_tier` on every block whose refcount falls to zero.
    pub fn attach_compressor(&mut self, c: Arc<dyn KvCompressor>) {
        self.compressor = Some(c);
    }

    /// Attach a tiered spill manager (host-RAM and NVMe tiers).
    /// WI-HYBRID Phase 1: spill-path counters (demote/promote/reclaim).
    pub fn spill_telemetry(&self) -> SpillTelemetry {
        self.spill_telemetry
    }

    /// WI-HYBRID Layer 2 retention: pin the radix nodes mapped to `blocks`
    /// until `secs` seconds idle, so `evict_coldest_leaf`/`demote_cold_prefix`
    /// /reclaim skip them under pressure from *other* traffic. Advisory only:
    /// explicit `free`/`rollback` still reclaims pinned pages. Expired pins
    /// are swept here so the map cannot grow without bound.
    pub fn pin_blocks(&mut self, blocks: &[BlockId], secs: u64) {
        self.prefix_tree.sweep_expired_pins();
        self.prefix_tree.pin_blocks(blocks, secs);
    }

    /// True while `bid`'s radix node is pin-protected.
    pub fn is_block_pinned(&self, bid: BlockId) -> bool {
        self.prefix_tree.is_pinned(bid)
    }

    /// WI-HYBRID Layer 2 (admission accounting): blocks allocatable RIGHT NOW
    /// — free list, plus cold unreferenced leaves eviction could free, plus
    /// spilled unreferenced pages `reclaim_spilled_coldest` could return.
    /// Pinned blocks are excluded: they are exactly what admission must not
    /// count on.
    pub fn allocatable_blocks(&mut self) -> usize {
        self.prefix_tree.sweep_expired_pins();
        let evictable = self.prefix_tree.evictable_leaves();
        let spilled = self
            .blocks
            .iter()
            .enumerate()
            .filter(|(bid, b)| {
                b.location != CacheTier::Gpu
                    && !self.ref_counts.contains_key(bid)
                    && !self.prefix_tree.is_pinned(*bid)
            })
            .count();
        self.free_list.len() + evictable + spilled
    }

    /// WI-HYBRID Layer 2 (admission rescue): drop the `n` oldest pins so a
    /// session's demand can be satisfied. Returns how many were dropped.
    pub fn drop_oldest_pins(&mut self, n: usize) -> usize {
        self.prefix_tree.drop_oldest_pins(n)
    }

    pub fn attach_spill(&mut self, s: Arc<SharedSpillManager>) {
        self.spill = Some(s);
    }

    /// Access attached spill manager if present.
    pub fn spill(&self) -> Option<Arc<SharedSpillManager>> {
        self.spill.clone()
    }

    /// True if a spill manager is wired in (drives demote-before-drop).
    pub fn has_spill(&self) -> bool {
        self.spill.is_some()
    }

    /// Demote a physical block directly to host/NVMe tier.
    pub fn demote_block(&mut self, bid: BlockId) -> bool {
        self.demote_prefix_block(bid)
    }

    /// True if a compressor is wired in (drives in-place compress).
    pub fn has_compressor(&self) -> bool {
        self.compressor.is_some()
    }

    pub fn alloc(&mut self) -> Result<BlockId> {
        if self.free_list.is_empty() {
            // Pressure: reclaim a cold, unreferenced trie leaf before
            // declaring exhaustion.
            self.evict_cold();
        }
        if self.free_list.is_empty() {
            // WI-HYBRID Phase 1: last resort — a spilled block (HostRam/NvMe)
            // is authoritative in the spill tier, so its GPU page can serve a
            // fresh allocation. The prefix-tree mapping is pruned (no stale
            // attend/promote) and telemetry records the reclaim.
            self.reclaim_spilled_coldest();
        }
        let id = self
            .free_list
            .pop_front()
            .ok_or_else(|| Error::KvCache("block pool exhausted".into()))?;
        self.ref_counts.insert(id, 1);
        Ok(id)
    }

    /// Prefix caching (§5.1): look up how much of `tokens` can be reused from previously computed blocks.
    /// Returns the reused physical block ids and the number of leading tokens they cover.
    pub fn match_prefix(&self, tokens: &[u32]) -> (Vec<BlockId>, usize) {
        self.prefix_tree.match_prefix(tokens)
    }

    /// Match prefix and return the deepest valid recurrent checkpoint snapshot for hybrid models.
    pub fn match_prefix_with_recurrent(
        &mut self,
        tokens: &[u32],
    ) -> (Vec<BlockId>, usize, Option<Arc<RecurrentStateCheckpoint>>) {
        let (matched, count, state_id) = self.prefix_tree.match_prefix_with_anchor(tokens);
        let checkpoint = state_id.and_then(|id| self.recurrent_checkpoints.get_by_node(id));
        (matched, count, checkpoint)
    }

    /// Register newly computed `blocks` for `tokens` after a prefill completes.
    /// Shared prefix nodes are reused; diverging blocks become new tree nodes.
    pub fn insert_prefix(&mut self, tokens: &[u32], blocks: &[BlockId]) {
        self.prefix_tree.insert(tokens, blocks);
        self.prefix_tree.touch(tokens);
    }

    /// Register computed blocks and attach recurrent state snapshots at detected semantic anchors.
    pub fn insert_prefix_with_recurrent_state(
        &mut self,
        tokens: &[u32],
        blocks: &[BlockId],
        layer_states: Vec<RecurrentLayerState>,
    ) {
        self.insert_prefix_with_recurrent_state_at(tokens, blocks, layer_states, 0);
    }

    /// Layer 1.5: incremental registration. `blocks[..skip_blocks]` were
    /// already claimed/registered by this request — only the tail is inserted,
    /// hashing tokens at absolute offsets. Anchor checkpoint attachment uses
    /// the full absolute token sequence.
    pub fn insert_prefix_with_recurrent_state_at(
        &mut self,
        tokens: &[u32],
        blocks: &[BlockId],
        layer_states: Vec<RecurrentLayerState>,
        skip_blocks: usize,
    ) {
        self.prefix_tree.insert_at(tokens, blocks, skip_blocks);
        self.prefix_tree.touch(tokens);

        // Find semantic anchors in the prompt
        let anchors = self.anchor_registry.find_anchors(tokens);
        if let Some(&last_anchor_offset) = anchors.last() {
            // Find which block index covers this anchor
            let block_idx = (last_anchor_offset / BLOCK_SIZE).min(blocks.len().saturating_sub(1));
            if block_idx < blocks.len() {
                let target_block_id = blocks[block_idx];
                let _cp = self.recurrent_checkpoints.store_checkpoint(
                    target_block_id,
                    last_anchor_offset,
                    layer_states,
                );
                self.prefix_tree
                    .attach_recurrent_state(target_block_id, target_block_id);
            }
        }
    }

    /// Look up the checkpoint attached to a physical block (T2).
    ///
    /// The engine keys its request on the DEEPEST matched block, so this is the
    /// lookup that matters for admission: a checkpoint on an intermediate node
    /// must NOT be used to seed a deeper prefix, because its recurrent state is
    /// at the intermediate depth while the KV would be seeded deeper.
    pub fn checkpoint_for_block(
        &mut self,
        block_id: BlockId,
    ) -> Option<Arc<RecurrentStateCheckpoint>> {
        self.recurrent_checkpoints.get_by_node(block_id)
    }

    /// Register computed blocks and attach an opaque session snapshot (T2).
    ///
    /// `blocks[skip_blocks..]` were computed by THIS prefill pass, and `depth`
    /// is the number of tokens that pass leaves in the session. The snapshot is
    /// attached to the last newly-registered block — the node covering `depth`.
    ///
    /// A snapshot is only stored when `depth` is a multiple of [`BLOCK_SIZE`]:
    /// the KV seed on admission is block-aligned (`seed_prefix` sets
    /// `committed_tokens = blocks * BLOCK_SIZE`), so a checkpoint at a
    /// partial-block depth could never be paired with a matching KV seed. The
    /// engine rounds its prefill chunks under `GRIM_HYBRID_PREFIX=1` so the
    /// last full-block boundary is always a chunk end.
    pub fn insert_prefix_with_session_snapshot_at(
        &mut self,
        tokens: &[u32],
        blocks: &[BlockId],
        depth: usize,
        session_snapshot: Option<Box<dyn std::any::Any + Send>>,
        skip_blocks: usize,
    ) {
        debug_assert!(
            session_snapshot.is_none() || depth % BLOCK_SIZE == 0,
            "a recurrent snapshot must only be stored at a chunk-aligned depth"
        );
        self.prefix_tree.insert_at(tokens, blocks, skip_blocks);
        self.prefix_tree.touch(tokens);

        if depth == 0 || depth % BLOCK_SIZE != 0 {
            return;
        }
        if blocks.len() <= skip_blocks {
            return;
        }
        // `blocks` is the session's logical block table; the last entry covers
        // tokens [ (len-1)*B, depth ) and ends exactly at `depth` because the
        // depth is block-aligned.
        let target_block_id = match blocks.get(blocks.len() - 1) {
            Some(&b) => b,
            None => return,
        };
        let _cp = self.recurrent_checkpoints.store_session_checkpoint(
            target_block_id,
            depth,
            Vec::new(),
            session_snapshot,
        );
        self.prefix_tree
            .attach_recurrent_state(target_block_id, target_block_id);
    }

    /// Drop one sequence's reference to `blocks`, pruning unshared tree nodes (trie-leaf LRU walk-up).
    /// Call this when a sequence is fully released so eviction does not reclaim a still-referenced.
    pub fn remove_prefix(&mut self, blocks: &[BlockId]) {
        self.prefix_tree.remove(blocks);
    }

    /// Current tier residency of a physical block (Phase 2.3).
    pub fn block_location(&self, id: BlockId) -> CacheTier {
        self.blocks[id].location
    }

    /// Look up reusable prefix blocks for `tokens`, promoting any matched block that was demoted to host/NVMe back to GPU before returning it (Phase 2.2: the "cache hit but demoted" path).
    /// Returns the matched block ids, the number of matched tokens, and whether any promotion occurred.
    pub fn match_prefix_promoting(&mut self, tokens: &[u32]) -> (Vec<BlockId>, usize, bool) {
        let (matched, n) = self.prefix_tree.match_prefix(tokens);
        let mut promoted = false;
        for &bid in &matched {
            if self.blocks[bid].location != CacheTier::Gpu
                && self.promote_to_gpu(bid).ok().flatten().is_some()
            {
                promoted = true;
            }
        }
        (matched, n, promoted)
    }

    /// Demote a cached prefix block to the spill tier under memory pressure WITHOUT reclaiming it: the radix-tree entry is kept so a future request can still match it and promote it back, and the block is NOT returned to the free list (so its cached KV is never overwritten by a new alloc).
    /// The caller (`demote_cold_prefix`) only supplies blocks the radix tree reports as cold (tree refcount 0),.
    fn demote_prefix_block(&mut self, bid: BlockId) -> bool {
        let Some(spill) = self.spill.as_ref() else {
            return false;
        };
        let k = self.blocks[bid].key_data.clone();
        let v = self.blocks[bid].value_data.clone();
        if spill.demote_to_host(bid, k, v).is_err() {
            return false;
        }
        if spill.demote_to_nvme(bid).is_err() {
            self.blocks[bid].location = CacheTier::HostRam;
            return false;
        }
        self.blocks[bid].location = CacheTier::NvMe;
        self.spill_telemetry.demoted_blocks += 1;
        true
    }

    /// WI-HYBRID Phase 1: return a spilled (HostRam/NvMe), unreferenced block's
    /// GPU page to the free list. Safe because the spill tier holds the
    /// authoritative contents and the prefix-tree mapping is pruned — the bid
    /// can never be attended stale nor promoted onto a live owner. Used only
    /// when the free list AND cold eviction are exhausted.
    fn reclaim_spilled_coldest(&mut self) -> bool {
        for bid in 0..self.blocks.len() {
            if self.blocks[bid].location != CacheTier::Gpu
                && !self.ref_counts.contains_key(&bid)
                && !self.prefix_tree.is_pinned(bid)
            {
                self.prefix_tree.remove(&[bid]);
                self.blocks[bid].num_tokens = 0;
                self.blocks[bid].received = false;
                self.ref_counts.remove(&bid);
                self.dirty_blocks.remove(&bid);
                self.free_list.push_back(bid);
                self.spill_telemetry.reclaimed_for_alloc += 1;
                return true;
            }
        }
        false
    }

    /// Pressure hook (Phase 2.1): demote the coldest unreferenced prefix leaf to host/NVMe, keeping it cached.
    /// Returns the demoted block id, or `None` if there is no cold prefix to demote.
    pub fn demote_cold_prefix(&mut self) -> Option<BlockId> {
        let bid = self.prefix_tree.coldest_leaf()?;
        if self.demote_prefix_block(bid) {
            Some(bid)
        } else {
            None
        }
    }

    /// Convenience single-call prefix share (§5.1): match, allocate physical blocks for any non-matching tail, insert, and return all block ids plus the count of tokens that were reused.
    /// Used where the caller does not split match/prefill/insert (e.g.
    pub fn find_or_share_prefix_tokens(&mut self, tokens: &[u32]) -> Result<(Vec<BlockId>, usize)> {
        let (matched, matched_tokens) = self.prefix_tree.match_prefix(tokens);
        let total_blocks = tokens.len().div_ceil(BLOCK_SIZE);
        let mut all_blocks = matched.clone();
        for _ in matched.len()..total_blocks {
            let bid = self.alloc()?;
            all_blocks.push(bid);
        }
        for &bid in &matched {
            self.add_ref(bid);
        }
        self.insert_prefix(tokens, &all_blocks);
        Ok((all_blocks, matched_tokens))
    }

    /// Match prefix tokens returning matched blocks, full token count, and whether blending is available.
    pub fn match_prefix_blending(&self, tokens: &[u32]) -> (Vec<BlockId>, usize, bool) {
        self.prefix_tree.match_prefix_blending(tokens)
    }

    /// Prefix caching by decoded text (T2.4): match the incoming prompt's
    /// per-token byte pieces against cached blocks whose text was recorded,
    /// returning the deepest cached block boundary that is also an incoming
    /// token boundary. At most `max_incoming_tokens` incoming tokens are
    /// covered, so the caller can keep the last token for prefill.
    pub fn match_prefix_decoded(
        &self,
        incoming_pieces: &[&[u8]],
        max_incoming_tokens: usize,
    ) -> radix::DecodedPrefixMatch {
        self.prefix_tree
            .match_prefix_decoded(incoming_pieces, max_incoming_tokens)
    }

    /// Prefix caching by decoded text (T2.4): register `blocks` for `tokens`
    /// while recording each block's decoded text, so a later re-tokenized
    /// prompt can match by text. `block_decoded` is indexed like `blocks`;
    /// entries before `skip_blocks` are ignored.
    pub fn insert_prefix_decoded_at(
        &mut self,
        tokens: &[u32],
        block_decoded: &[Vec<u8>],
        blocks: &[BlockId],
        skip_blocks: usize,
    ) {
        self.prefix_tree
            .insert_at_decoded(tokens, Some(block_decoded), blocks, skip_blocks);
        self.prefix_tree.touch(tokens);
    }

    /// Attach decoded text to already-registered prefix blocks (T2.4),
    /// indexed like `blocks[first_block..]`. A block that already carries
    /// text keeps it.
    pub fn record_prefix_decoded(
        &mut self,
        tokens: &[u32],
        first_block: usize,
        blocks: &[BlockId],
        block_decoded: &[Vec<u8>],
    ) {
        self.prefix_tree
            .record_decoded(tokens, first_block, blocks, block_decoded);
    }

    /// Mutation hook (not for production): replace a cached block's recorded
    /// text with a lie.
    #[doc(hidden)]
    pub fn overwrite_prefix_decoded_for_test(&mut self, block_id: BlockId, decoded: Vec<u8>) {
        self.prefix_tree.overwrite_decoded(block_id, decoded);
    }

    /// Mutation hook (not for production): text match without the shared
    /// token-boundary rule, used to prove that rule is load-bearing.
    #[doc(hidden)]
    pub fn match_prefix_decoded_unbounded(
        &self,
        incoming_pieces: &[&[u8]],
    ) -> radix::DecodedPrefixMatch {
        self.prefix_tree
            .match_prefix_decoded_unbounded(incoming_pieces)
    }

    /// SSM State Pool management (§5.1): Retrieve a state vector by request ID.
    pub fn get_ssm_state(&self, request_id: u32) -> Option<&Vec<f32>> {
        self.ssm_states.get(&request_id)
    }

    /// SSM State Pool management (§5.1): Insert or update state vector.
    pub fn put_ssm_state(&mut self, request_id: u32, state: Vec<f32>) {
        self.ssm_states.insert(request_id, state);
    }

    /// Check if the physical layout is currently operating in block-major mode.
    pub fn is_block_major(&self) -> bool {
        self.block_major_layout
    }

    /// Free a block - refcount decrement. The pool consults the attached spill manager before zeroing; if a
    /// tier demotion succeeds, the block remains live in the spill tier and can be promoted back later.
    pub fn free(&mut self, id: BlockId) {
        self.free_with_tier(id, false).ok();
    }

    /// Free with optional force-demote: when `force_tier` is true, the pool actively demotes to host RAM even if the refcount is still positive (used when the caller is shedding pressure).
    /// Demotion is tried compressed first (compressor + spill attached), then raw.
    pub fn free_with_tier(&mut self, id: BlockId, force_tier: bool) -> Result<()> {
        if !self.ref_counts.contains_key(&id) && !force_tier {
            return Ok(());
        }
        if let Some(cnt) = self.ref_counts.get_mut(&id) {
            if *cnt > 1 && !force_tier {
                *cnt -= 1;
                return Ok(());
            }
            *cnt -= 1;
            if *cnt == 0 {
                self.ref_counts.remove(&id);
            }
        }
        // Demote-before-drop: spill manager routes to host RAM + NVMe.
        // (A tree-mapped block still demotes here — the spill tier IS the
        // retention mechanism; the prefix-tree entry survives demotion.)
        if let Some(spill) = self.spill.as_ref() {
            let mut demoted = false;
            // 0. Packed path (GRIM_PACKED_POOL=1): if block carries packed layers (WhiteCrow/NVFP4)
            let use_packed = std::env::var("GRIM_PACKED_POOL")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            if use_packed {
                if let Some(Some(LayerStorage::Packed { format, bytes })) = self.blocks[id].layer_packed.first() {
                    match spill.demote_packed(id, *format as u16, bytes.clone()) {
                        Ok(()) => {
                            if let Err(e) = spill.demote_packed_to_nvme(id) {
                                eprintln!(
                                    "[BlockPool] packed demote_to_nvme failed for block {id}: {e}"
                                );
                            }
                            demoted = true;
                        }
                        Err(e) => {
                            eprintln!("[BlockPool] packed demote_to_host failed for block {id}: {e}");
                        }
                    }
                }
            }
            // 1. Compressed path: the compressor's serialized block IS the spilled bytes
            // - closes the compression-to-spill loop instead of recording compression as metadata only.
            if !demoted {
                if let Some(_c) = self.compressor.as_ref() {
                    if let Ok(Some(compressed)) = self.compress_block(id) {
                        match spill.demote_compressed(id, compressed.to_bytes()) {
                            Ok(()) => {
                                if let Err(e) = spill.demote_compressed_to_nvme(id) {
                                    eprintln!(
                                        "[BlockPool] compressed demote_to_nvme failed for block {id} (host copy retained): {e}"
                                    );
                                }
                                demoted = true;
                            }
                            Err(e) => {
                                eprintln!(
                                    "[BlockPool] compressed demote_to_host failed for block {id}, falling back to raw: {e}"
                                );
                            }
                        }
                    }
                }
            }
            // 2. Raw f32 path (also the fallback when compression failed).
            if !demoted {
                let k = self.blocks[id].key_data.clone();
                let v = self.blocks[id].value_data.clone();
                match spill.demote_to_host(id, k, v) {
                    Ok(()) => {
                        if let Err(e) = spill.demote_to_nvme(id) {
                            eprintln!(
                                "[BlockPool] demote_to_nvme failed for block {id} (host copy retained): {e}"
                            );
                        }
                        demoted = true;
                    }
                    Err(e) => {
                        eprintln!(
                            "[BlockPool] demote_to_host failed for block {id}: {e} — releasing in place"
                        );
                    }
                }
            }
            if demoted {
                // Mark the block as demoted so promotion can be decided later
                // without re-querying the spill manager.
                self.blocks[id].location = CacheTier::HostRam;
                self.spill_telemetry.demoted_blocks += 1;
                self.recently_zero.push_back(id);
                // Do NOT push to free_list — the block is spilled, not available
                // for fresh allocation. Only promote_to_gpu can reclaim it.
            } else {
                // Both demotion paths failed: the block must stay reclaimable.
                // Exception: a radix-tree-mapped block is CACHED CONTENT —
                // zeroing + free-listing it would let a later alloc reuse the
                // same physical id while the tree still maps tokens to it,
                // corrupting any subsequent prefix match. Keep it resident and
                // let `evict_cold`/`demote_cold_prefix` reclaim it when cold.
                if self.prefix_tree.contains_block(id) {
                    return Ok(());
                }
                // Zero it in place and return it to the free list rather than stranding GPU.
                self.blocks[id].num_tokens = 0;
                self.blocks[id].received = false;
                self.blocks[id].key_data.fill(0.0);
                self.blocks[id].value_data.fill(0.0);
                self.blocks[id].location = CacheTier::Gpu;
                self.free_list.push_back(id);
            }
        } else {
            // No spill attached: a radix-tree-mapped block is CACHED CONTENT,
            // not garbage — keep it resident (see above).
            if self.prefix_tree.contains_block(id) {
                return Ok(());
            }
            // No spill attached: zero the in-place contents directly.
            self.blocks[id].num_tokens = 0;
            self.blocks[id].received = false;
            self.blocks[id].key_data.fill(0.0);
            self.blocks[id].value_data.fill(0.0);
            self.blocks[id].location = CacheTier::Gpu;
            self.free_list.push_back(id);
        }
        Ok(())
    }

    /// Promote a previously demoted block back to GPU resident.
    /// Compressed spill is decompressed back to f32 K/V first; raw spill is validated STRICTLY: the.
    pub fn promote_to_gpu(&mut self, id: BlockId) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        let Some(spill) = self.spill.as_ref() else {
            return Ok(None);
        };
        // Compressed spill first: decompress back to full f32 K/V.
        let (k, v) = match spill.retrieve_compressed(id)? {
            Some(blob) => {
                let compressor = self.compressor.as_ref().ok_or_else(|| {
                    Error::KvCache("compressed spill block found but no compressor attached".into())
                })?;
                let block = CompressedKvBlock::from_bytes(&blob)?;
                let (keys, values) =
                    compressor.dequantize_for_attention(&block, &CpuDevice::new(), Device::Cpu)?;
                (keys.to_vec_f32()?, values.to_vec_f32()?)
            }
            None => match spill.retrieve(id)? {
                Some((k, v)) => (k, v),
                None => return Ok(None),
            },
        };
        // Strict capacity validation - a mismatch is an error, not silent truncation (the pre-fix
        // `.min()` copies silently dropped cache rows when the spill geometry disagreed with the pool).
        let key_cap = self.blocks[id].key_data.len();
        let val_cap = self.blocks[id].value_data.len();
        if k.len() != key_cap || v.len() != val_cap {
            return Err(Error::KvCache(format!(
                "promote_to_gpu: spill geometry mismatch for block {id} \
                 (k {} vs {key_cap}, v {} vs {val_cap})",
                k.len(),
                v.len()
            )));
        }
        let elem = self.num_heads * self.head_dim;
        let n = (k.len() / elem).min(BLOCK_SIZE);
        self.blocks[id].key_data.copy_from_slice(&k);
        self.blocks[id].value_data.copy_from_slice(&v);
        self.blocks[id].num_tokens = n;
        self.blocks[id].received = true;
        self.blocks[id].clean_on_host = false;
        self.blocks[id].location = CacheTier::Gpu;
        self.spill_telemetry.promoted_blocks += 1;
        self.dirty_blocks.remove(&id);
        Ok(Some((k, v)))
    }

    /// Mark a block as dirty (GPU-modified and needing mirror synchronization).
    pub fn mark_dirty(&mut self, id: BlockId) {
        if id < self.blocks.len() {
            self.blocks[id].clean_on_host = false;
        self.dirty_blocks.insert(id);
        }
    }

    /// Check if a block has pending unsynchronized writes.
    pub fn is_dirty(&self, id: BlockId) -> bool {
        self.dirty_blocks.contains(&id)
    }

    /// Number of dirty blocks pending synchronization to the host device mirror.
    pub fn dirty_count(&self) -> usize {
        self.dirty_blocks.len()
    }

    /// Asynchronously flushes all dirty GPU blocks to the host mirror without
    /// deallocating GPU residency or stalling the decode stream.
    pub fn flush_dirty_to_host(&mut self) -> Result<usize> {
        let Some(spill) = self.spill.as_ref() else {
            let count = self.dirty_blocks.len();
            self.dirty_blocks.clear();
            return Ok(count);
        };

        let dirty_ids: Vec<BlockId> = self.dirty_blocks.drain().collect();
        let count = dirty_ids.len();
        for id in dirty_ids {
            if id < self.blocks.len() && self.blocks[id].location == CacheTier::Gpu {
                let k = self.blocks[id].key_data.clone();
                let v = self.blocks[id].value_data.clone();
                spill.demote_to_host(id, k, v)?;
            }
        }
        Ok(count)
    }

    /// Trie-leaf LRU eviction (Phase 1.6): reclaim the coldest childless tree leaf whose physical block is not actively referenced, freeing its contents (demote-to-host/NVMe if a spill manager is attached, otherwise in-place zero) and returning it to the free list.
    /// Returns `true` if a block was reclaimed.
    fn evict_cold(&mut self) -> bool {
        // WI (session-continuity step 2): detach the coldest leaf AND its
        // cascade-pruned ancestors. The old leaf-only return stranded the
        // ancestors' pages (detached from the tree but never freed) — one
        // leaked page per multi-block-prefix eviction, which is what
        // exhausted the pool in the session-pinning churn test.
        let chain = self.prefix_tree.evict_coldest_chain();
        let Some(&bid) = chain.first() else {
            return false;
        };
        // Never reclaim a block still attached to a live sequence.
        if self.ref_counts.get(&bid).copied().unwrap_or(0) > 0 {
            return false;
        }
        // Pruned ancestors: mapping gone, contents garbage — straight back
        // to the free list (telemetry counts them as evictions too).
        for &ancestor in chain[1..].iter() {
            self.blocks[ancestor].num_tokens = 0;
            self.blocks[ancestor].received = false;
            self.blocks[ancestor].key_data.fill(0.0);
            self.blocks[ancestor].value_data.fill(0.0);
            self.ref_counts.remove(&ancestor);
            self.free_list.push_back(ancestor);
            self.spill_telemetry.demoted_blocks += 1;
        }
        if let Some(spill) = self.spill.as_ref() {
            let mut demoted = false;
            // Compressed-first demotion (mirrors free_with_tier).
            if self.compressor.is_some() {
                if let Ok(Some(compressed)) = self.compress_block(bid) {
                    if spill.demote_compressed(bid, compressed.to_bytes()).is_ok() {
                        if let Err(e) = spill.demote_compressed_to_nvme(bid) {
                            eprintln!(
                                "[BlockPool] evict compressed demote_to_nvme failed for {bid} (host copy retained): {e}"
                            );
                        }
                        demoted = true;
                    }
                }
            }
            if !demoted {
                let k = self.blocks[bid].key_data.clone();
                let v = self.blocks[bid].value_data.clone();
                if spill.demote_to_host(bid, k, v).is_ok() {
                    if let Err(e) = spill.demote_to_nvme(bid) {
                        eprintln!(
                            "[BlockPool] evict demote_to_nvme failed for {bid} (host copy retained): {e}"
                        );
                    }
                    demoted = true;
                } else {
                    eprintln!(
                        "[BlockPool] evict demote_to_host failed for {bid} — releasing in place"
                    );
                }
            }
            if demoted {
                self.blocks[bid].location = CacheTier::HostRam;
                self.spill_telemetry.demoted_blocks += 1;
                self.recently_zero.push_back(bid);
                // Do NOT push to free_list — spilled blocks are not available for
                // fresh allocation. Only promote_to_gpu can reclaim them.
                self.ref_counts.remove(&bid);
                return true;
            }
            // Demotion failed: fall through to the in-place release below so the slot is
            // reclaimable instead of stranded in a fake spilled state with no valid backing storage.
        }
        self.blocks[bid].num_tokens = 0;
        self.blocks[bid].received = false;
        self.blocks[bid].key_data.fill(0.0);
        self.blocks[bid].value_data.fill(0.0);
        self.ref_counts.remove(&bid);
        self.free_list.push_back(bid);
        true
    }

    /// Compress the latest snapshot of `id` via the attached compressor and expose the [`CompressedKvBlock`].
    /// `None` if no compressor is attached or the block holds no tokens - the snapshot.
    pub fn compress_block(&self, id: BlockId) -> Result<Option<CompressedKvBlock>> {
        let c = match self.compressor.as_ref() {
            Some(c) => c,
            None => return Ok(None),
        };
        if self.blocks[id].num_tokens == 0 {
            return Ok(None);
        }
        let (k, v) = self.snapshot_block(id);
        c.compress(&k, &v).map(Some)
    }

    fn snapshot_block(&self, id: BlockId) -> (Tensor, Tensor) {
        let rows = self.blocks[id].num_tokens.clamp(1, BLOCK_SIZE);
        let elem = self.num_heads * self.head_dim;
        let shape = grim_tensor::Shape::new(vec![rows, self.num_heads, self.head_dim]);
        let k_tensor = grim_backend_cpu::cpu_tensor(
            self.blocks[id].key_data[..rows * elem].to_vec(),
            shape.clone(),
        );
        let v_tensor =
            grim_backend_cpu::cpu_tensor(self.blocks[id].value_data[..rows * elem].to_vec(), shape);
        (k_tensor, v_tensor)
    }

    /// Block size in bytes (used for telemetry on demotions).
    /// Total capacity of the KV block pool in blocks.
    pub fn capacity(&self) -> usize {
        self.blocks.len()
    }

    /// Number of blocks currently allocated and in use.
    pub fn used_count(&self) -> usize {
        self.blocks.len().saturating_sub(self.free_list.len())
    }

    /// Live pool refcount of `id` (0 = unreferenced; may still be
    /// radix-cached content — tree state is separate). Test/metrics aid for
    /// Layer 1.5 refcount accounting.
    pub fn block_ref_count(&self, id: BlockId) -> u32 {
        self.ref_counts.get(&id).copied().unwrap_or(0)
    }

    /// Size of a single block in bytes.
    pub fn block_bytes(&self) -> usize {
        self.block_bytes
    }

    /// Dynamically resize the block pool capacity at a scheduler safe point.
    pub fn resize_capacity(&mut self, new_capacity: usize) {
        let cur_cap = self.blocks.len();
        if new_capacity > cur_cap {
            let block_elem = BLOCK_SIZE * self.num_heads * self.head_dim;
            for i in cur_cap..new_capacity {
                self.blocks.push(KvBlock {
                    _id: i,
                    key_data: vec![0.0; block_elem],
                    value_data: vec![0.0; block_elem],
                    layer_keys: Vec::new(),
                    layer_values: Vec::new(),
                    layer_packed: Vec::new(),
                    num_tokens: 0,
                    received: false,
                    location: CacheTier::Gpu,
                    clean_on_host: false,
                });
                self.free_list.push_back(i);
            }
        } else if new_capacity < cur_cap {
            // Reclaim unreferenced blocks from the free list
            while self.blocks.len() > new_capacity {
                if let Some(pos) = self
                    .free_list
                    .iter()
                    .position(|&id| id == self.blocks.len() - 1)
                {
                    self.free_list.remove(pos);
                    self.blocks.pop();
                } else {
                    break;
                }
            }
        }
    }

    /// Take one reference to `id`. A first reference starts at 1 (the missing-
    /// entry case covers radix-cached blocks being re-adopted by `seed_prefix`).
    pub fn add_ref(&mut self, id: BlockId) {
        *self.ref_counts.entry(id).or_insert(0) += 1;
    }

    pub fn write_keys(&mut self, id: BlockId, keys: &[f32], num_tokens: usize) {
        let block = &mut self.blocks[id];
        let n = num_tokens.min(BLOCK_SIZE);
        let elem = self.num_heads * self.head_dim;
        let len = (n * elem).min(keys.len());
        block.key_data[..len].copy_from_slice(&keys[..len]);
        block.num_tokens = n;
        if len > 0 {
            block.received = true;
        }
        self.blocks[id].clean_on_host = false;
        self.dirty_blocks.insert(id);
    }

    pub fn write_values(&mut self, id: BlockId, values: &[f32]) {
        let block = &mut self.blocks[id];
        let n = block.num_tokens;
        let elem = self.num_heads * self.head_dim;
        let len = (n * elem).min(values.len());
        block.value_data[..len].copy_from_slice(&values[..len]);
        self.blocks[id].clean_on_host = false;
        self.dirty_blocks.insert(id);
    }

    pub fn try_write_layer_keys(
        &mut self,
        id: BlockId,
        layer: usize,
        keys: &[f32],
        num_tokens: usize,
    ) -> Result<()> {
        if id >= self.blocks.len() {
            return Err(Error::KvCache(format!(
                "write_layer_keys: block id {id} out of bounds (capacity {})",
                self.blocks.len()
            )));
        }
        let block_elem = self
            .layer_geoms
            .get(&layer)
            .map(|g| g.elem)
            .unwrap_or(BLOCK_SIZE * self.num_heads * self.head_dim);
        if keys.len() > block_elem {
            return Err(Error::KvCache(format!(
                "write_layer_keys: payload length {} exceeds block elem capacity {block_elem} for layer {layer}",
                keys.len()
            )));
        }
        if layer == 0 {
            let len = keys.len().min(block_elem);
            self.blocks[id].key_data[..len].copy_from_slice(&keys[..len]);
            self.blocks[id].num_tokens = num_tokens.min(BLOCK_SIZE);
            if len > 0 {
                self.blocks[id].received = true;
        self.blocks[id].clean_on_host = false;
            }
            self.blocks[id].clean_on_host = false;
        self.dirty_blocks.insert(id);
            return Ok(());
        }
        if self.blocks[id].layer_keys.len() <= layer {
            let old_len = self.blocks[id].layer_keys.len();
            self.blocks[id].layer_keys.reserve(layer + 1 - old_len);
            for i in old_len..=layer {
                if i == 0 {
                    self.blocks[id].layer_keys.push(Vec::new());
                } else {
                    let elem = self
                        .layer_geoms
                        .get(&i)
                        .map(|g| g.elem)
                        .unwrap_or(BLOCK_SIZE * self.num_heads * self.head_dim);
                    self.blocks[id].layer_keys.push(vec![0.0; elem]);
                }
            }
        }
        let len = keys.len().min(block_elem);
        self.blocks[id].layer_keys[layer][..len].copy_from_slice(&keys[..len]);
        self.blocks[id].clean_on_host = false;
        self.dirty_blocks.insert(id);
        Ok(())
    }

    pub fn write_layer_keys(&mut self, id: BlockId, layer: usize, keys: &[f32], num_tokens: usize) {
        let _ = self.try_write_layer_keys(id, layer, keys, num_tokens);
    }

    pub fn try_write_layer_values(
        &mut self,
        id: BlockId,
        layer: usize,
        values: &[f32],
    ) -> Result<()> {
        if id >= self.blocks.len() {
            return Err(Error::KvCache(format!(
                "write_layer_values: block id {id} out of bounds (capacity {})",
                self.blocks.len()
            )));
        }
        let block_elem = self
            .layer_geoms
            .get(&layer)
            .map(|g| g.elem)
            .unwrap_or(BLOCK_SIZE * self.num_heads * self.head_dim);
        if values.len() > block_elem {
            return Err(Error::KvCache(format!(
                "write_layer_values: payload length {} exceeds block elem capacity {block_elem} for layer {layer}",
                values.len()
            )));
        }
        if layer == 0 {
            let len = values.len().min(block_elem);
            self.blocks[id].value_data[..len].copy_from_slice(&values[..len]);
            self.blocks[id].clean_on_host = false;
        self.dirty_blocks.insert(id);
            return Ok(());
        }
        if self.blocks[id].layer_values.len() <= layer {
            let old_len = self.blocks[id].layer_values.len();
            self.blocks[id].layer_values.reserve(layer + 1 - old_len);
            for i in old_len..=layer {
                if i == 0 {
                    self.blocks[id].layer_values.push(Vec::new());
                } else {
                    let elem = self
                        .layer_geoms
                        .get(&i)
                        .map(|g| g.elem)
                        .unwrap_or(BLOCK_SIZE * self.num_heads * self.head_dim);
                    self.blocks[id].layer_values.push(vec![0.0; elem]);
                }
            }
        }
        let len = values.len().min(block_elem);
        self.blocks[id].layer_values[layer][..len].copy_from_slice(&values[..len]);
        self.blocks[id].clean_on_host = false;
        self.dirty_blocks.insert(id);
        Ok(())
    }

    pub fn write_layer_values(&mut self, id: BlockId, layer: usize, values: &[f32]) {
        let _ = self.try_write_layer_values(id, layer, values);
    }

    /// Write packed quantized bytes (WhiteCrow / NVFP4) for a layer into block `id`.
    /// Sizing reduces KV storage by up to 7x compared to dense f32.
    pub fn try_write_layer_packed(
        &mut self,
        id: BlockId,
        layer: usize,
        format: grim_tensor::PagedKvQuantFormat,
        bytes: Vec<u8>,
        num_tokens: usize,
    ) -> Result<()> {
        if id >= self.blocks.len() {
            return Err(Error::KvCache(format!(
                "write_layer_packed: block id {id} out of bounds (capacity {})",
                self.blocks.len()
            )));
        }
        if self.blocks[id].layer_packed.len() <= layer {
            let old_len = self.blocks[id].layer_packed.len();
            for _ in old_len..=layer {
                self.blocks[id].layer_packed.push(None);
            }
        }
        self.blocks[id].layer_packed[layer] = Some(LayerStorage::Packed { format, bytes });
        self.blocks[id].num_tokens = num_tokens.min(BLOCK_SIZE);
        self.blocks[id].received = true;
        self.blocks[id].clean_on_host = false;
        self.blocks[id].clean_on_host = false;
        self.dirty_blocks.insert(id);
        Ok(())
    }

    /// Read packed storage for a layer if available.
    pub fn read_layer_packed(&self, id: BlockId, layer: usize) -> Option<&LayerStorage> {
        if id >= self.blocks.len() {
            return None;
        }
        self.blocks[id].layer_packed.get(layer).and_then(|opt| opt.as_ref())
    }

    pub fn read_layer_keys(&self, id: BlockId, layer: usize) -> Option<&[f32]> {
        if id >= self.blocks.len() {
            return None;
        }
        if layer == 0 {
            return Some(&self.blocks[id].key_data);
        }
        if layer < self.blocks[id].layer_keys.len() {
            Some(&self.blocks[id].layer_keys[layer])
        } else {
            None
        }
    }

    pub fn read_layer_values(&self, id: BlockId, layer: usize) -> Option<&[f32]> {
        if id >= self.blocks.len() {
            return None;
        }
        if layer == 0 {
            return Some(&self.blocks[id].value_data);
        }
        if layer < self.blocks[id].layer_values.len() {
            Some(&self.blocks[id].layer_values[layer])
        } else {
            None
        }
    }

    pub fn num_layers(&self, id: BlockId) -> usize {
        if id >= self.blocks.len() {
            0
        } else {
            self.blocks[id].layer_keys.len().max(1)
        }
    }

    pub fn read_keys(&self, id: BlockId) -> &[f32] {
        &self.blocks[id].key_data
    }

    pub fn read_values(&self, id: BlockId) -> &[f32] {
        &self.blocks[id].value_data
    }

    /// Whether block `id` has received real KV data (via `write_keys` / `store_kv` / network ingestion).
    /// Replaces the fragile non-zero-content sniff: a genuinely all-zero KV block is valid data, not "not.
    pub fn block_is_received(&self, id: BlockId) -> bool {
        id < self.blocks.len() && self.blocks[id].received
    }

    /// Valid token count stored for block `id` (0 for out-of-range or never-written blocks).
    /// This is the value handoffs must preserve: deriving the count from the buffer length reports.
    pub fn block_num_tokens(&self, id: BlockId) -> Option<usize> {
        self.blocks
            .get(id)
            .filter(|b| b.received)
            .map(|b| b.num_tokens)
    }

    /// Explicitly set whether block `id` holds complete KV data; clearing the flag also resets `num_tokens` so the block reads as empty.
    /// NOTE (F8/F10 audit): an earlier comment described a disagg pull path that clears this flag.
    pub fn set_received(&mut self, id: BlockId, received: bool) {
        if let Some(b) = self.blocks.get_mut(id) {
            if !received {
                b.num_tokens = 0;
            }
            b.received = received;
        }
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Volume of pending demotion work - anything in `recently_zero` that hasn't yet been pushed to the spill manager by a free call.
    /// Mostly a telemetry hook: zero typically means the pool is caught up.
    pub fn pending_demote_count(&self) -> usize {
        self.recently_zero.len()
    }

    /// Collect the contents of `recently_zero` into a Vec for callers that want to drain the queue (e.g.
    /// a background tier-promotion thread).
    pub fn drain_demote_queue(&self) -> Vec<BlockId> {
        self.recently_zero.iter().copied().collect()
    }

    pub fn clear_demote_queue(&mut self) {
        self.recently_zero.clear();
    }

    /// Invalidate and clear all prefix tree nodes and reclaim unreferenced blocks.
    /// Returns the number of newly reclaimed blocks.
    pub fn reset_prefix_cache(&mut self) -> usize {
        let before_free = self.free_list.len();
        self.prefix_tree = RadixTree::new(BLOCK_SIZE);
        for (i, block) in self.blocks.iter_mut().enumerate() {
            let rc = self.ref_counts.get(&i).copied().unwrap_or(0);
            if rc == 0 && !self.free_list.contains(&i) {
                block.num_tokens = 0;
                block.received = false;
                self.free_list.push_back(i);
            }
        }
        self.recently_zero.clear();
        self.free_list.len().saturating_sub(before_free)
    }
}

/// Logical → physical block mapping for one sequence.
pub struct BlockTable {
    logical_to_physical: Vec<BlockId>,
    _pool_id: usize,
}

impl Default for BlockTable {
    fn default() -> Self {
        Self::new()
    }
}

impl BlockTable {
    pub fn new() -> Self {
        Self {
            logical_to_physical: Vec::new(),
            _pool_id: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.logical_to_physical.len()
    }

    pub fn is_empty(&self) -> bool {
        self.logical_to_physical.is_empty()
    }

    pub fn num_tokens(&self, pool: &KvBlockPool) -> usize {
        let mut total = 0usize;
        for &pid in &self.logical_to_physical {
            total += pool.blocks[pid].num_tokens;
        }
        total
    }

    pub fn physical_ids(&self) -> &[BlockId] {
        &self.logical_to_physical
    }

    pub fn push(&mut self, block_id: BlockId) {
        self.logical_to_physical.push(block_id);
    }

    /// Truncate the logical table to `len` blocks, returning every freed physical id to `pool`.
    /// `len` is a *block count* (this wraps `Vec<BlockId>::truncate`), not a token count - there is.
    pub fn truncate(&mut self, len: usize, pool: &mut KvBlockPool) {
        if len >= self.logical_to_physical.len() {
            return;
        }
        while self.logical_to_physical.len() > len {
            if let Some(pid) = self.logical_to_physical.pop() {
                pool.free_with_tier(pid, false).ok();
            }
        }
    }
}

/// A `KvCache` implementation backed by a shared `KvBlockPool`.
pub struct PagedKvCache {
    table: BlockTable,
    pool: Arc<Mutex<KvBlockPool>>,
    num_heads: usize,
    head_dim: usize,
    /// Physical block capacity of the backing pool (page tensors are sized
    /// `capacity * page_size * num_heads * head_dim` per layer).
    capacity: usize,
    /// Paged-attention page size (tokens per physical block).
    page_size: usize,
    /// Number of committed tokens in the sequence.
    committed_tokens: usize,
    /// Number of "tentative" (speculative-draft) tokens at the end.
    tentative_len: usize,
    /// Logical→physical block table as u32 physical ids (mirrors
    /// `table.logical_to_physical`), handed to the paged-attention kernel.
    block_table_u32: Vec<u32>,
    /// Per-layer physical K page tensors, laid out flat as
    /// `[capacity * page_size * num_kv_heads * head_dim]`.
    k_pages: Vec<Vec<f32>>,
    /// Per-layer physical V page tensors, same layout as `k_pages`.
    v_pages: Vec<Vec<f32>>,
    /// Per-layer token count so page offsets stay per-layer even though the
    /// block-table / `committed_tokens` counter is shared across layers.
    layer_committed_tokens: Vec<usize>,
    /// Owning device for this session. When ROCm, paged_kv_handles copies page slices to GPU once and returns
    /// RocmStorage tensors so the ROCm qkv_attention_paged kernel (which demands as_rocm inputs) doesn't panic on CPU-resident pages.
    device: Option<Device>,
    /// Backend device handle used for `from_cpu` when staging pages to GPU.
    backend: Option<Arc<dyn grim_tensor::BackendDevice>>,
    /// Per-layer full K/V GPU tensors (flat): `[capacity * page_size * num_kv_heads *
    /// head_dim]`, cached once per layer when first requested on a ROCm session.
    gpu_paged_k: Vec<Option<Arc<dyn grim_tensor::BackendStorage>>>,
    gpu_paged_v: Vec<Option<Arc<dyn grim_tensor::BackendStorage>>>,
    /// F10: dirty-block device KV mirror state (interior-mutable; the KvCache
    /// trait hands out `&self`).
    mirror_state: std::sync::Mutex<DeviceKvMirror>,
    /// WI-kv: cached device-resident block table (`BlockTableEntry` ABI), keyed on (len, first id, last id).
    /// Skips the per-layer-per-token H2D upload of the table in the paged-attention decode path.
    gpu_block_table: std::sync::Mutex<Option<GpuBlockTableCache>>,
    /// Layer 1.5: how many leading table blocks were seeded from the radix
    /// tree and still need their pool bytes staged into the session pages.
    /// Hydration is LAZY (per layer, on first append for that layer) because
    /// the real per-token stride is only known once a model tensor arrives —
    /// config-side geometry is wrong whenever the registered model's kv shape
    /// differs from `EngineConfig` defaults.
    seeded_blocks_pending: usize,
    /// Layers whose seeded prefix blocks have already been staged into pages.
    hydrated_layers: std::collections::HashSet<usize>,
}

/// Cached device block table + the fingerprint it was built from.
struct GpuBlockTableCache {
    fingerprint: (usize, u32, u32),
    storage: Arc<dyn grim_tensor::BackendStorage>,
}

/// F10: per-block device-resident K/V mirror.
/// Appended KV history is immutable, so each (layer, physical block) uploads to the device exactly.
pub type DeviceKvMirrorBlocks = HashMap<
    (usize, usize),
    (
        Arc<dyn grim_tensor::BackendStorage>,
        Arc<dyn grim_tensor::BackendStorage>,
    ),
>;

#[derive(Default)]
pub struct DeviceKvMirror {
    /// (layer, physical block) → device-resident (K, V) storage.
    pub blocks: DeviceKvMirrorBlocks,
    /// Blocks whose host pages changed since their last device upload.
    pub dirty: std::collections::BTreeSet<(usize, usize)>,
    /// Total host→device block uploads performed (ITL gate metric).
    pub total_uploads: u64,
    /// Distinct blocks ever uploaded.
    pub uploaded_elems: u64,
    /// F10: persistent full-layer K/V device buffers.
    /// Keyed by layer, shared into every returned Tensor - new K/V land via device-side region.
    pub k_full: HashMap<usize, Arc<dyn grim_tensor::BackendStorage>>,
    pub v_full: HashMap<usize, Arc<dyn grim_tensor::BackendStorage>>,
}

impl PagedKvCache {
    /// F10 ITL gate metrics: (total block uploads, distinct blocks uploaded,
    /// uploaded elements, pending dirty count).
    pub fn mirror_stats(&self) -> (u64, u64, u64, usize) {
        let m = self.mirror_state.lock().unwrap_or_else(|e| e.into_inner());
        let unique = m
            .blocks
            .keys()
            .copied()
            .collect::<std::collections::HashSet<_>>()
            .len();
        (
            m.total_uploads,
            unique as u64,
            m.uploaded_elems,
            m.dirty.len(),
        )
    }

    pub fn new(
        pool: Arc<Mutex<KvBlockPool>>,
        num_heads: usize,
        head_dim: usize,
        page_size_: usize,
    ) -> Self {
        let capacity = pool.lock().unwrap_or_else(|e| e.into_inner()).capacity();
        let page_size = if page_size_ == 0 {
            BLOCK_SIZE
        } else {
            page_size_
        };
        let np = capacity * page_size;
        let _elem_per_page = np * num_heads * head_dim;
        Self {
            table: BlockTable::new(),
            pool,
            num_heads,
            head_dim,
            capacity,
            page_size,
            committed_tokens: 0,
            tentative_len: 0,
            block_table_u32: Vec::new(),
            k_pages: Vec::new(),
            v_pages: Vec::new(),
            layer_committed_tokens: Vec::new(),
            device: None,
            backend: None,
            gpu_paged_k: Vec::new(),
            mirror_state: std::sync::Mutex::new(DeviceKvMirror::default()),
            gpu_block_table: std::sync::Mutex::new(None),
            gpu_paged_v: Vec::new(),
            seeded_blocks_pending: 0,
            hydrated_layers: std::collections::HashSet::new(),
        }
    }

    /// Layer 1.5: stage the seeded prefix blocks' K/V from the shared pool
    /// into the pages of `layer` (whose buffers have just been created with
    /// the model's real `stride`), then mark them dirty for device upload.
    /// Idempotent per layer; a no-op when no seed is pending.
    fn hydrate_seeded_layer_from_pool(&mut self, layer: usize, stride: usize) {
        if self.seeded_blocks_pending == 0 || !self.hydrated_layers.insert(layer) {
            return;
        }
        let block_elems = self.page_size * stride;
        let seeded: Vec<BlockId> =
            self.table.logical_to_physical[..self.seeded_blocks_pending].to_vec();
        let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        let mut m = self.mirror_state.lock().unwrap_or_else(|e| e.into_inner());
        for bid in seeded {
            let off = bid * block_elems;
            if let (Some(lk), Some(lv)) = (
                pool.read_layer_keys(bid, layer),
                pool.read_layer_values(bid, layer),
            ) {
                let k_len = lk.len().min(block_elems);
                let v_len = lv.len().min(block_elems);
                if off + k_len <= self.k_pages[layer].len() {
                    self.k_pages[layer][off..off + k_len].copy_from_slice(&lk[..k_len]);
                }
                if off + v_len <= self.v_pages[layer].len() {
                    self.v_pages[layer][off..off + v_len].copy_from_slice(&lv[..v_len]);
                }
            }
            m.dirty.insert((layer, bid));
        }
    }

    /// Create the per-layer page buffers up to `layer`, sized to the model's
    /// real `stride`. `seq` is the number of tokens the current append will
    /// write: a layer first seen after the leading layer has already counted
    /// this chunk must start its cursor `seq` earlier so it lands on the same
    /// first token. Factored out of `append_kv_layer` so `hydrate_seeded_prefix`
    /// can publish a seeded prefix without appending a token.
    fn ensure_layer_pages(&mut self, layer: usize, stride: usize, seq: usize) {
        let page_elems = self.capacity * self.page_size * stride;
        if self.k_pages.len() <= layer {
            // Layers created after a radix `seed_prefix` must start their write
            // cursor at the seeded prefix length, not at 0 — otherwise the
            // first append would overwrite the seeded prefix. `committed_tokens`
            // at this point counts every token the leading layer already
            // appended in this chunk (and, via `seed_prefix`, the seeded
            // prefix), so the seed offset for a fresh layer L is
            // `committed_tokens` for L==0 (this chunk not yet counted for it)
            // and `committed_tokens - seq` for L>0.
            for l in self.k_pages.len()..=layer {
                let init_cursor = if l == 0 {
                    self.committed_tokens
                } else {
                    self.committed_tokens.saturating_sub(seq)
                };
                self.k_pages.push(vec![0.0f32; page_elems]);
                self.v_pages.push(vec![0.0f32; page_elems]);
                self.layer_committed_tokens.push(init_cursor);
            }
        }
    }

    pub fn set_device(&mut self, device: Device, backend: Arc<dyn grim_tensor::BackendDevice>) {
        self.device = Some(device);
        self.backend = Some(backend);
        let n = self.k_pages.len().max(self.v_pages.len());
        self.gpu_paged_k.resize_with(n, || None);
        self.gpu_paged_v.resize_with(n, || None);
    }

    pub fn copy_pages_to_gpu(
        &self,
        layer: usize,
    ) -> Result<(
        Arc<dyn grim_tensor::BackendStorage>,
        Arc<dyn grim_tensor::BackendStorage>,
    )> {
        let dev = self
            .backend
            .as_ref()
            .ok_or_else(|| grim_core::error::Error::KvCache("no backend device set".into()))?;
        let stride = self.k_pages[layer].len() / (self.capacity * self.page_size);
        let dims = vec![self.capacity * self.page_size, stride];
        let k_storage =
            dev.from_cpu(&self.k_pages[layer], &Shape::new(dims.clone()), DType::F32)?;
        let v_storage = dev.from_cpu(&self.v_pages[layer], &Shape::new(dims), DType::F32)?;
        Ok((Arc::from(k_storage), Arc::from(v_storage)))
    }

    /// Return the number of active layers in this cache.
    pub fn num_layers(&self) -> usize {
        self.k_pages.len()
    }

    /// Valid token count stored in physical block `block_id` of the logical block table: every block is a full page except the tail, which carries the `committed_tokens` remainder.
    /// `None` when the id is outside the table.
    pub fn block_num_tokens(&self, block_id: usize) -> Option<usize> {
        let num_blocks = self.table.len();
        if block_id >= num_blocks {
            return None;
        }
        let full_blocks = self.committed_tokens / self.page_size;
        let tail = self.committed_tokens % self.page_size;
        if block_id < full_blocks {
            Some(self.page_size)
        } else if block_id == full_blocks {
            Some(if tail == 0 { self.page_size } else { tail })
        } else {
            Some(0)
        }
    }

    /// Extract key and value slices for a given layer and physical block ID.
    pub fn layer_block_slice(&self, layer: usize, block_id: usize) -> Option<(&[f32], &[f32])> {
        if layer >= self.k_pages.len() || layer >= self.v_pages.len() {
            return None;
        }
        let stride = self.k_pages[layer].len() / (self.capacity * self.page_size);
        let block_elems = self.page_size * stride;
        let start = block_id * block_elems;
        let end = start + block_elems;
        if end <= self.k_pages[layer].len() && end <= self.v_pages[layer].len() {
            Some((
                &self.k_pages[layer][start..end],
                &self.v_pages[layer][start..end],
            ))
        } else {
            None
        }
    }

    /// Extract mutable key and value slices for a given layer and physical block ID.
    pub fn layer_block_slice_mut(
        &mut self,
        layer: usize,
        block_id: usize,
    ) -> Option<(&mut [f32], &mut [f32])> {
        if layer >= self.k_pages.len() || layer >= self.v_pages.len() {
            return None;
        }
        let stride = self.k_pages[layer].len() / (self.capacity * self.page_size);
        let block_elems = self.page_size * stride;
        let start = block_id * block_elems;
        let end = start + block_elems;
        if end <= self.k_pages[layer].len() && end <= self.v_pages[layer].len() {
            Some((
                &mut self.k_pages[layer][start..end],
                &mut self.v_pages[layer][start..end],
            ))
        } else {
            None
        }
    }

    /// Access the underlying KvBlockPool mutex.
    pub fn pool(&self) -> &Arc<std::sync::Mutex<KvBlockPool>> {
        &self.pool
    }

    /// Access the logical-to-physical block table.
    pub fn block_table_ids(&self) -> &[BlockId] {
        &self.table.logical_to_physical
    }

    /// Paged-attention page size (tokens per physical block).
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    /// Check if any blocks in this sequence have been spilled to HostRam/NvMe;
    /// if so, re-promote them into GPU residency and copy contents back to pages.
    pub fn check_and_repromote_blocks(&mut self, _layer: usize, stride: usize) -> Result<()> {
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        let Some(spill) = pool.spill() else {
            return Ok(());
        };
        let (_, host_blocks) =
            grim_scheduler::plan_hybrid_attention_step(&self.table.logical_to_physical, &spill);
        if host_blocks.is_empty() {
            return Ok(());
        }
        let block_elems = self.page_size * stride;
        for bid in host_blocks {
            if let Some((k_data, v_data)) = pool.promote_to_gpu(bid)? {
                for l in 0..self.k_pages.len() {
                    let off = bid * block_elems;
                    if off + block_elems <= self.k_pages[l].len()
                        && off + block_elems <= self.v_pages[l].len()
                    {
                        if let (Some(lk), Some(lv)) =
                            (pool.read_layer_keys(bid, l), pool.read_layer_values(bid, l))
                        {
                            self.k_pages[l][off..off + lk.len().min(block_elems)]
                                .copy_from_slice(&lk[..lk.len().min(block_elems)]);
                            self.v_pages[l][off..off + lv.len().min(block_elems)]
                                .copy_from_slice(&lv[..lv.len().min(block_elems)]);
                        } else if l == 0 && k_data.len() >= block_elems {
                            self.k_pages[0][off..off + block_elems]
                                .copy_from_slice(&k_data[..block_elems]);
                            self.v_pages[0][off..off + block_elems]
                                .copy_from_slice(&v_data[..block_elems]);
                        }
                    }
                }
                let mut m = self.mirror_state.lock().unwrap_or_else(|e| e.into_inner());
                for l in 0..self.k_pages.len() {
                    m.dirty.insert((l, bid));
                }
            }
        }
        Ok(())
    }
}

impl KvCache for PagedKvCache {
    fn append_slot(&mut self) -> Result<()> {
        self.committed_tokens += 1;
        let req_blocks = self.committed_tokens.div_ceil(BLOCK_SIZE);
        if self.table.len() < req_blocks {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            let id = pool.alloc()?;
            self.table.push(id);
            self.block_table_u32.push(id as u32);
        }
        Ok(())
    }

    fn tentative_append(&mut self, n_tokens: usize) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        let total_tokens = self.committed_tokens + self.tentative_len + n_tokens;
        let req_blocks = total_tokens.div_ceil(BLOCK_SIZE);
        if self.table.len() < req_blocks {
            let needed = req_blocks - self.table.len();
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            for _ in 0..needed {
                let id = pool.alloc()?;
                self.table.push(id);
                self.block_table_u32.push(id as u32);
            }
        }
        self.tentative_len += n_tokens;
        Ok(())
    }

    fn commit(&mut self, accepted_tokens: usize) -> Result<()> {
        let accepted = accepted_tokens.min(self.tentative_len);
        self.committed_tokens += accepted;
        self.tentative_len = 0;
        let keep_blocks = if self.committed_tokens == 0 {
            0
        } else {
            self.committed_tokens.div_ceil(BLOCK_SIZE)
        };
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        while self.table.len() > keep_blocks {
            if let Some(pid) = self.table.logical_to_physical.pop() {
                pool.free_with_tier(pid, false).ok();
                self.block_table_u32.pop();
            } else {
                break;
            }
        }
        Ok(())
    }

    fn rollback_to(&mut self, len: usize) -> Result<()> {
        self.committed_tokens = self.committed_tokens.min(len);
        self.tentative_len = 0;
        let keep_blocks = if self.committed_tokens == 0 {
            0
        } else {
            self.committed_tokens.div_ceil(BLOCK_SIZE)
        };
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        while self.table.len() > keep_blocks {
            if let Some(pid) = self.table.logical_to_physical.pop() {
                pool.free_with_tier(pid, false).ok();
                self.block_table_u32.pop();
            } else {
                break;
            }
        }
        Ok(())
    }

    fn len(&self) -> usize {
        self.committed_tokens + self.tentative_len
    }

    fn current_k(&self) -> Result<Tensor> {
        let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        let mut k_data =
            Vec::with_capacity(self.table.len() * BLOCK_SIZE * self.num_heads * self.head_dim);
        for &id in &self.table.logical_to_physical {
            k_data.extend_from_slice(pool.read_keys(id));
        }
        let shape = grim_tensor::Shape::new(vec![
            self.table.len() * BLOCK_SIZE,
            self.num_heads,
            self.head_dim,
        ]);
        Ok(grim_backend_cpu::cpu_tensor(k_data, shape))
    }

    fn current_v(&self) -> Result<Tensor> {
        let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        let mut v_data =
            Vec::with_capacity(self.table.len() * BLOCK_SIZE * self.num_heads * self.head_dim);
        for &id in &self.table.logical_to_physical {
            v_data.extend_from_slice(pool.read_values(id));
        }
        let shape = grim_tensor::Shape::new(vec![
            self.table.len() * BLOCK_SIZE,
            self.num_heads,
            self.head_dim,
        ]);
        Ok(grim_backend_cpu::cpu_tensor(v_data, shape))
    }

    fn store_kv(&mut self, k: &Tensor, v: &Tensor) -> Result<()> {
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&id) = self.table.logical_to_physical.last() {
            let k_flat = k.to_vec_f32()?;
            let v_flat = v.to_vec_f32()?;
            pool.write_keys(id, &k_flat, k.shape().dims()[0]);
            pool.write_values(id, &v_flat);
        }
        Ok(())
    }

    fn has_paged_kv(&self) -> bool {
        true
    }

    fn append_kv_layer(&mut self, layer: usize, k: &Tensor, v: &Tensor) -> Result<()> {
        let k_flat = k.to_vec_f32()?;
        let v_flat = v.to_vec_f32()?;
        // Derive the per-token stride from the tensor's real shape rather than trusting the cache's configured head counts: the engine builds its `PagedKvCache` from `EngineConfig` defaults that may not match the registered model (e.g.
        // small_llama uses kvh=1, hd=16 while the default config is kvh=4, hd=128).
        let k_dims = k.shape().dims();
        // 3-D `[batch, seq, kvh*head_dim]` (post-RoPE K from the block, or prefill batch) vs 2-D `[seq, kvh*head_dim]` (single-token decode).
        // The batch dim is always 1 here; `seq` is dim 1 for 3-D and dim.
        let (seq, stride) = if k_dims.len() == 3 {
            (k_dims[1], k_dims[2])
        } else if k_dims.len() == 2 {
            (k_dims[0], k_dims[1])
        } else {
            (1, k_flat.len())
        };
        if stride == 0 || seq == 0 {
            return Ok(());
        }
        // Grow the per-layer page buffers lazily up to `layer`, sized to the
        // actual per-token stride so the flat layout matches the kernel.
        self.ensure_layer_pages(layer, stride, seq);
        // WI (session-continuity P2-1, step 1): ATOMIC block reservation.
        // The leading layer pre-allocates every block this append will need
        // BEFORE any write or cursor advance. A mid-loop alloc failure (pool
        // exhausted under pinned blocks + churn) used to abort the leading
        // layer with committed_tokens already advanced while the table stayed
        // short; the next layer's cursor then indexed past the table (the
        // len-2/index-2 crash). Now an alloc failure fails the whole append
        // up front, so layers can never desync.
        //
        // The growth is driven by the LEADING layer, not by layer 0: hybrid
        // models (Qwen35) have a recurrent layer 0 that never appends KV, so
        // gating on `layer == 0` would leave the block table empty forever.
        let req_blocks = (self.layer_committed_tokens[layer] + seq).div_ceil(BLOCK_SIZE);
        if self.table.len() < req_blocks {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            while self.table.len() < req_blocks {
                let id = pool.alloc()?;
                self.table.push(id);
                self.block_table_u32.push(id as u32);
            }
        }
        // Layer 1.5: lazily stage seeded prefix blocks' K/V into this layer's
        // pages — the model's real stride is only known now, at first contact.
        self.hydrate_seeded_layer_from_pool(layer, stride);
        for t in 0..seq {
            let pos = self.layer_committed_tokens[layer];
            let block_idx = pos / self.page_size;
            // Fail-closed: a short table here is a layer-desync bug, never a
            // recoverable state — error out instead of panicking mid-write.
            if block_idx >= self.table.len() {
                return Err(grim_core::error::Error::KvCache(format!(
                    "append_kv_layer: block_idx {block_idx} beyond table len {} (layer {layer}, pos {pos}, seq {seq}) — KV layer desync",
                    self.table.len()
                )));
            }
            let physical = self.table.logical_to_physical[block_idx];
            let slot = physical * self.page_size + (pos % self.page_size);
            let offset = slot * stride;
            let tok_start = t * stride;
            self.k_pages[layer][offset..offset + stride]
                .copy_from_slice(&k_flat[tok_start..tok_start + stride]);
            self.v_pages[layer][offset..offset + stride]
                .copy_from_slice(&v_flat[tok_start..tok_start + stride]);
            self.layer_committed_tokens[layer] += 1;
            // Advance the SHARED sequence counter exactly once per token. The
            // leading layer (whichever it is) moves it; every later layer sees
            // `layer_committed_tokens[layer] == committed_tokens` and leaves
            // it alone. `append_slot` remains for the `KvCache` trait / tests.
            if self.layer_committed_tokens[layer] > self.committed_tokens {
                self.committed_tokens = self.layer_committed_tokens[layer];
            }

            if let Ok(mut pool) = self.pool.lock() {
                let within_block = (pos % self.page_size) * stride;
                let elem = stride;
                let b_elem = BLOCK_SIZE * pool.num_heads * pool.head_dim;
                if layer > 0 {
                    if pool.blocks[physical].layer_keys.len() <= layer {
                        let old_len = pool.blocks[physical].layer_keys.len();
                        for i in old_len..=layer {
                            if i == 0 {
                                pool.blocks[physical].layer_keys.push(Vec::new());
                            } else {
                                pool.blocks[physical].layer_keys.push(vec![0.0; b_elem]);
                            }
                        }
                    }
                    if pool.blocks[physical].layer_values.len() <= layer {
                        let old_len = pool.blocks[physical].layer_values.len();
                        for i in old_len..=layer {
                            if i == 0 {
                                pool.blocks[physical].layer_values.push(Vec::new());
                            } else {
                                pool.blocks[physical].layer_values.push(vec![0.0; b_elem]);
                            }
                        }
                    }
                    let end = (within_block + elem).min(b_elem);
                    if within_block < b_elem {
                        pool.blocks[physical].layer_keys[layer][within_block..end]
                            .copy_from_slice(&k_flat[tok_start..tok_start + (end - within_block)]);
                        pool.blocks[physical].layer_values[layer][within_block..end]
                            .copy_from_slice(&v_flat[tok_start..tok_start + (end - within_block)]);
                    }
                }
                if layer == 0 && within_block < pool.blocks[physical].key_data.len() {
                    let k_end = (within_block + elem).min(pool.blocks[physical].key_data.len());
                    pool.blocks[physical].key_data[within_block..k_end]
                        .copy_from_slice(&k_flat[tok_start..tok_start + (k_end - within_block)]);
                    pool.blocks[physical].value_data[within_block..k_end]
                        .copy_from_slice(&v_flat[tok_start..tok_start + (k_end - within_block)]);
                    pool.blocks[physical].num_tokens = ((pos % self.page_size) + 1).min(BLOCK_SIZE);
                    pool.blocks[physical].received = true;
                }

                // Producer path: when GRIM_PACKED_POOL=1, quantize and store packed layer
                let use_packed = std::env::var("GRIM_PACKED_POOL")
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false);
                if use_packed {
                    let k_src: &[f32] = if layer == 0 {
                        &pool.blocks[physical].key_data
                    } else if layer < pool.blocks[physical].layer_keys.len() {
                        &pool.blocks[physical].layer_keys[layer]
                    } else {
                        &[]
                    };
                    if !k_src.is_empty() && k_src.len() % 128 == 0 {
                        // WhiteCrow native RDNA 3/4 format: unsigned 4-bit group-128
                        if let Ok((qw, sc, zr)) = grim_quant::quant_ostquant_w4_group128(k_src, 1, k_src.len()) {
                            let mut packed = Vec::with_capacity(qw.len() + sc.len() + zr.len() + 12);
                            packed.extend_from_slice(&(qw.len() as u32).to_le_bytes());
                            packed.extend_from_slice(&(sc.len() as u32).to_le_bytes());
                            packed.extend_from_slice(&(zr.len() as u32).to_le_bytes());
                            packed.extend_from_slice(&qw);
                            packed.extend_from_slice(&sc);
                            packed.extend_from_slice(&zr);
                            let nt = pool.blocks[physical].num_tokens;
                            let _ = pool.try_write_layer_packed(
                                physical,
                                layer,
                                grim_tensor::PagedKvQuantFormat::WhiteCrow,
                                packed,
                                nt,
                            );
                        }
                    } else if !k_src.is_empty() {
                        // Fallback to NVFP4 (16-elem sub-blocks) when not group-128 aligned
                        if let Ok(packed) = grim_quant::quant_nvfp4(k_src) {
                            let nt = pool.blocks[physical].num_tokens;
                            let _ = pool.try_write_layer_packed(
                                physical,
                                layer,
                                grim_tensor::PagedKvQuantFormat::NvFp4,
                                packed,
                                nt,
                            );
                        }
                    }
                }
            }

            // WI-perf (decode fast path): when the persistent full-layer device buffer already exists and this append is a single token (decode), push the K/V row device-to-device straight into it.
            // The device copy stays current without the host→device dirty-region upload in `paged_kv_handles`, so steady-state decode.
            let mut device_appended = false;
            if seq == 1 {
                let m = self.mirror_state.lock().unwrap_or_else(|e| e.into_inner());
                if let (Some(k_arc), Some(v_arc)) = (m.k_full.get(&layer), m.v_full.get(&layer)) {
                    let (k_arc, v_arc) = (k_arc.clone(), v_arc.clone());
                    drop(m);
                    if let Some(dev) = self.backend.as_ref() {
                        let ok_k = dev
                            .copy_slice_into(&*k_arc, k.storage().as_ref(), offset, stride)
                            .is_ok();
                        let ok_v = dev
                            .copy_slice_into(&*v_arc, v.storage().as_ref(), offset, stride)
                            .is_ok();
                        device_appended = ok_k && ok_v;
                        if device_appended {
                            // Count the D2D tail refresh as a block upload for the
                            // ITL gate stats (same semantics as the H2D dirty-region refresh it replaces).
                            let mut m = self.mirror_state.lock().unwrap_or_else(|e| e.into_inner());
                            m.total_uploads += 1;
                            m.uploaded_elems += (stride * 2) as u64;
                        }
                    }
                }
            }
            if !device_appended {
                // F10: mark the touched (layer, block) dirty.
                // Per-block device upload happens lazily in paged_kv_handles - once per block lifetime for sealed history,.
                let mut m = self.mirror_state.lock().unwrap_or_else(|e| e.into_inner());
                m.dirty.insert((layer, physical));
            }
        }

        // WI-HYBRID-ATTENTION-OFFLOAD (Phase 1 / Phase 2a):
        // Before attention executes on this layer's pages, verify all physical blocks
        // in the sequence table reside in GPU tier; if any spilled, re-promote them.
        self.check_and_repromote_blocks(layer, stride)?;

        Ok(())
    }

    fn block_table(&self) -> Option<&[u32]> {
        if self.block_table_u32.is_empty() {
            None
        } else {
            Some(&self.block_table_u32)
        }
    }

    fn block_table_gpu_handle(
        &self,
    ) -> Option<std::sync::Arc<dyn grim_tensor::backend::BackendStorage>> {
        let bt = self.block_table()?;
        let fingerprint = (
            bt.len(),
            bt.first().copied().unwrap_or(0),
            *bt.last().unwrap(),
        );
        let mut g = self
            .gpu_block_table
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(cached) = g.as_ref() {
            if cached.fingerprint == fingerprint {
                return Some(cached.storage.clone());
            }
        }
        // Rebuild: `BlockTableEntry { block_id: u32, page_size: u32 }` pairs,
        // same ABI as the kernel — see block.rs::paged_self_attention.
        let pairs: Vec<f32> = bt
            .iter()
            .flat_map(|&b| [f32::from_bits(b), f32::from_bits(self.page_size as u32)])
            .collect();
        let dev = self.backend.as_ref()?;
        let storage = dev
            .from_cpu(&pairs, &Shape::new(vec![pairs.len()]), DType::F32)
            .ok()?;
        let arc: Arc<dyn grim_tensor::backend::BackendStorage> = Arc::from(storage);
        *g = Some(GpuBlockTableCache {
            fingerprint,
            storage: arc.clone(),
        });
        Some(arc)
    }

    fn paged_kv_handles(&self, layer: usize) -> Option<(Tensor, Tensor, usize)> {
        if layer >= self.k_pages.len() {
            return None;
        }
        let stride = self.k_pages[layer].len() / (self.capacity * self.page_size);
        let dims = vec![self.capacity * self.page_size, stride];

        // F10: fast path — serve cached layer storage only when this layer
        // has no dirty blocks; otherwise fall through to restaging below.
        let layer_dirty = self
            .mirror_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .dirty
            .range((layer, 0)..(layer + 1, 0))
            .next()
            .is_some();
        if !layer_dirty {
            let m = self.mirror_state.lock().unwrap_or_else(|e| e.into_inner());
            if let (Some(dev_enum), Some(k_storage), Some(v_storage)) = (
                self.device.as_ref(),
                m.k_full.get(&layer),
                m.v_full.get(&layer),
            ) {
                return Some((
                    Tensor::new(
                        k_storage.clone(),
                        Shape::new(dims.clone()),
                        DType::F32,
                        grim_tensor::QuantProvenance::default(),
                        dev_enum.clone(),
                    ),
                    Tensor::new(
                        v_storage.clone(),
                        Shape::new(dims),
                        DType::F32,
                        grim_tensor::QuantProvenance::default(),
                        dev_enum.clone(),
                    ),
                    self.page_size,
                ));
            }
        } // F10: end !layer_dirty fast path

        if let (Some(dev), Some(dev_enum)) = (self.backend.as_ref(), self.device.as_ref()) {
            let mut m = self.mirror_state.lock().unwrap_or_else(|e| e.into_inner());
            let dirty_here: Vec<usize> = m
                .dirty
                .range((layer, 0)..(layer + 1, 0))
                .map(|&(_, b)| b)
                .collect();

            // F10: persistent full-layer device buffers.
            // First call uploads the whole layer once; later calls push ONLY dirty tail blocks into.
            let k_arc = match m.k_full.get(&layer) {
                Some(a) => a.clone(),
                None => {
                    let k_storage = dev
                        .from_cpu(&self.k_pages[layer], &Shape::new(dims.clone()), DType::F32)
                        .ok()?;
                    let a: Arc<dyn grim_tensor::BackendStorage> = Arc::from(k_storage);
                    m.k_full.insert(layer, a.clone());
                    a
                }
            };
            let v_arc = match m.v_full.get(&layer) {
                Some(a) => a.clone(),
                None => {
                    let v_storage = dev
                        .from_cpu(&self.v_pages[layer], &Shape::new(dims.clone()), DType::F32)
                        .ok()?;
                    let a: Arc<dyn grim_tensor::BackendStorage> = Arc::from(v_storage);
                    m.v_full.insert(layer, a.clone());
                    a
                }
            };

            let block_elems = self.page_size * stride;
            for &b in dirty_here.iter() {
                let off = b * block_elems;
                let k_slice: Vec<f32> = self.k_pages[layer][off..off + block_elems].to_vec();
                let v_slice: Vec<f32> = self.v_pages[layer][off..off + block_elems].to_vec();
                let small_shape = Shape::new(vec![self.page_size, stride]);
                if let (Ok(ks), Ok(vs)) = (
                    dev.from_cpu(&k_slice, &small_shape, DType::F32),
                    dev.from_cpu(&v_slice, &small_shape, DType::F32),
                ) {
                    let _ = dev.copy_slice_into(&*k_arc, ks.as_ref(), off, block_elems);
                    let _ = dev.copy_slice_into(&*v_arc, vs.as_ref(), off, block_elems);
                    m.blocks.insert((layer, b), (Arc::from(ks), Arc::from(vs)));
                    m.total_uploads += 1;
                    m.uploaded_elems += (block_elems * 2) as u64;
                }
            }
            for &b in dirty_here.iter() {
                m.dirty.remove(&(layer, b));
            }
            // Tiering-integrated eviction: drop mirror entries whose
            // physical block left the table (freed/demoted upstream).
            let live: std::collections::HashSet<usize> =
                self.table.physical_ids().iter().copied().collect();
            m.blocks.retain(|(l, b), _| *l != layer || live.contains(b));

            Some((
                Tensor::new(
                    k_arc,
                    Shape::new(dims.clone()),
                    DType::F32,
                    grim_tensor::QuantProvenance::default(),
                    dev_enum.clone(),
                ),
                Tensor::new(
                    v_arc,
                    Shape::new(dims),
                    DType::F32,
                    grim_tensor::QuantProvenance::default(),
                    dev_enum.clone(),
                ),
                self.page_size,
            ))
        } else {
            let k =
                grim_backend_cpu::cpu_tensor(self.k_pages[layer].clone(), Shape::new(dims.clone()));
            let v = grim_backend_cpu::cpu_tensor(self.v_pages[layer].clone(), Shape::new(dims));
            Some((k, v, self.page_size))
        }
    }

    fn seed_prefix(&mut self, blocks: &[usize]) {
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        for &b in blocks {
            pool.add_ref(b);
            self.table.push(b);
            self.block_table_u32.push(b as u32);
        }
        self.committed_tokens = self.table.len() * BLOCK_SIZE;
        // Layers that already exist (rare on a fresh cache) resume after the seed.
        for cursor in self.layer_committed_tokens.iter_mut() {
            *cursor = self.committed_tokens;
        }
        // The pool-side K/V bytes are staged lazily on each layer's first
        // append (`hydrate_seeded_layer_from_pool`), when the model's real
        // per-token stride is known.
        self.seeded_blocks_pending = blocks.len();
    }

    fn hydrate_seeded_prefix(&mut self, layer: usize, stride: usize) {
        if self.seeded_blocks_pending == 0 {
            return;
        }
        // Publish the seeded prefix into this layer's pages WITHOUT appending
        // a token: `seq = 0` makes every freshly created layer start its
        // cursor at the seed length, and `hydrate_seeded_layer_from_pool`
        // stages the pool bytes. Needed when a model keeps a private KV
        // representation (Qwen35's quantized arena) and must catch it up from
        // the shared pool before its first forward after a seed.
        self.ensure_layer_pages(layer, stride, 0);
        self.hydrate_seeded_layer_from_pool(layer, stride);
    }

    fn gather_kv_f32(&self, layer: usize, num_tokens: usize) -> Option<(Vec<f32>, Vec<f32>)> {
        if num_tokens == 0 {
            return Some((Vec::new(), Vec::new()));
        }
        let k_layer = self.k_pages.get(layer)?;
        let v_layer = self.v_pages.get(layer)?;
        if k_layer.is_empty() || v_layer.is_empty() {
            return None;
        }
        let stride = k_layer.len() / (self.capacity * self.page_size);
        if stride == 0 {
            return None;
        }
        let block_elems = self.page_size * stride;
        let n_blocks = num_tokens.div_ceil(self.page_size).min(self.table.len());
        let mut k = Vec::with_capacity(n_blocks * block_elems);
        let mut v = Vec::with_capacity(n_blocks * block_elems);
        for &pid in &self.table.logical_to_physical[..n_blocks] {
            let off = pid * block_elems;
            let end = (off + block_elems).min(k_layer.len());
            if off >= end {
                return None;
            }
            k.extend_from_slice(&k_layer[off..end]);
            v.extend_from_slice(&v_layer[off..end]);
        }
        k.truncate(num_tokens * stride);
        v.truncate(num_tokens * stride);
        Some((k, v))
    }

    fn prefix_physical_ids(&self) -> Vec<usize> {
        self.table.physical_ids().to_vec()
    }

    fn num_layers(&self) -> usize {
        self.k_pages.len()
    }

    fn layer_block_slice(&self, layer: usize, block_id: usize) -> Option<(&[f32], &[f32])> {
        PagedKvCache::layer_block_slice(self, layer, block_id)
    }
    fn layer_block_slice_mut(
        &mut self,
        layer: usize,
        block_id: usize,
    ) -> Option<(&mut [f32], &mut [f32])> {
        PagedKvCache::layer_block_slice_mut(self, layer, block_id)
    }

    fn block_num_tokens(&self, block_id: usize) -> Option<usize> {
        PagedKvCache::block_num_tokens(self, block_id)
    }

    fn write_layer_block(
        &mut self,
        layer: usize,
        block_id: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<()> {
        let stride = if layer < self.k_pages.len() && !self.k_pages[layer].is_empty() {
            self.k_pages[layer].len() / (self.capacity * self.page_size)
        } else {
            self.num_heads * self.head_dim
        };
        let page_elems = self.capacity * self.page_size * stride;
        if self.k_pages.len() <= layer {
            for _ in self.k_pages.len()..=layer {
                self.k_pages.push(vec![0.0f32; page_elems]);
                self.v_pages.push(vec![0.0f32; page_elems]);
                self.layer_committed_tokens.push(0);
            }
        }
        let block_elems = self.page_size * stride;
        let start = block_id * block_elems;
        let k_len = k.len().min(block_elems);
        let v_len = v.len().min(block_elems);
        if start + k_len <= self.k_pages[layer].len() {
            self.k_pages[layer][start..start + k_len].copy_from_slice(&k[..k_len]);
        }
        if start + v_len <= self.v_pages[layer].len() {
            self.v_pages[layer][start..start + v_len].copy_from_slice(&v[..v_len]);
        }
        Ok(())
    }
}

/// Subtype alias for [`TransportBlockId`] so callers can use the
/// canonical [`BlockId`] type from this crate without importing kvtransport directly.
pub type KvTransportId = TransportBlockId;

#[cfg(test)]
mod tests {
    use super::*;

    // ===========================================================================
    // WI-HYBRID-ATTENTION-OFFLOAD Phase 1 gates
    // =========================================================================

    fn fill_block(pool: &mut KvBlockPool, id: usize, tokens: usize) {
        let n = pool.blocks[id].key_data.len();
        pool.blocks[id].key_data = vec![0.25f32; n];
        pool.blocks[id].value_data = vec![0.75f32; n];
        pool.blocks[id].num_tokens = tokens;
        pool.blocks[id].received = true;
    }

    fn spill_pool(capacity: usize) -> (KvBlockPool, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "grim_spill_gate_{}_{}",
            std::process::id(),
            capacity
        ));
        let mgr = SharedSpillManager::new(dir.clone(), BLOCK_SIZE * 2 * 4).unwrap();
        let mut pool = KvBlockPool::new(capacity, 2, 4);
        pool.attach_spill(std::sync::Arc::new(mgr));
        (pool, dir)
    }

    /// Regression (WI-HYBRID gap 3): pool exhaustion WITH a spill manager must
    /// be rescued by reclaiming a spilled page. Before `reclaim_spilled_
    /// coldest`, `evict_cold` demoted instead of freeing, stranding the page:
    /// the fifth alloc errored "block pool exhausted" even though three blocks
    /// sat safely in HostRam.
    #[test]
    fn spill_rescues_pool_exhaustion() {
        let (mut pool, dir) = spill_pool(3);

        // Fill the pool with three live blocks, then release two as cold
        // prefix content (free_with_tier demotes them into the spill tier).
        let mut ids = Vec::new();
        for _i in 0..3 {
            let id = pool.alloc().unwrap();
            fill_block(&mut pool, id, 16);
            ids.push(id);
        }
        let prefix_tokens: Vec<u32> = (1000..1032).collect();
        pool.insert_prefix(&prefix_tokens, &ids[..2]);
        pool.free_with_tier(ids[0], false).unwrap();
        pool.free_with_tier(ids[1], false).unwrap();
        assert_eq!(pool.spill_telemetry().demoted_blocks, 2, "free must demote");

        // After the two frees the free list is EMPTY (spilled blocks are not
        // returned to it), so the 4th and 5th allocs each reclaim one spilled
        // page. The 6th alloc must then fail: the only remaining block is live
        // (refcount 1) and unevictable.
        let a = pool.alloc().unwrap();
        let b = pool.alloc().unwrap();
        assert_eq!(
            pool.spill_telemetry().reclaimed_for_alloc,
            2,
            "post-exhaustion allocs must reclaim spilled pages"
        );
        assert_ne!(a, b);
        let err = pool.alloc().unwrap_err();
        assert!(
            err.to_string().contains("exhausted"),
            "expected genuine exhaustion, got {err}"
        );

        // Protection contract for a reclaimed bid: it cannot be ROUTED to
        // (prefix-tree mapping pruned — a matching request recomputes) and no
        // live sequence references it (refcount 0 was the reclaim predicate).
        // An explicit stale-id promote_to_gpu would still read the spill
        // tier — that is a caller error, not a pool path.
        assert!(
            pool.match_prefix(&[1000, 1001]).1 == 0
                || pool.block_location(ids[0]) == CacheTier::Gpu,
            "pruned mapping must not route to a reclaimed bid while it is reused"
        );

        std::fs::remove_dir_all(dir).ok();
    }

    /// WI-HYBRID gap 2: demote/promote counters track the offload tier.
    #[test]
    fn spill_telemetry_counts_demote_and_promote() {
        let (mut pool, dir) = spill_pool(4);
        let id = pool.alloc().unwrap();
        fill_block(&mut pool, id, 16);
        pool.insert_prefix(&[5, 6], &[id]);
        pool.free_with_tier(id, false).unwrap();
        let t = pool.spill_telemetry();
        assert!(t.demoted_blocks >= 1, "demote must be counted");

        let restored = pool.promote_to_gpu(id).unwrap();
        assert!(restored.is_some(), "promote must restore spilled contents");
        let t = pool.spill_telemetry();
        assert!(t.promoted_blocks >= 1, "promote must be counted");
        std::fs::remove_dir_all(dir).ok();
    }

    /// WI-HYBRID gap 3 (throughput gate): spill-on vs plain-free append cost.
    /// Ignored by default — run explicitly with
    /// `GRIM_GPU_TEST=1 cargo test -p grim-memory -- --ignored`.
    #[test]
    #[ignore]
    fn spill_free_cycle_throughput_benchmark() {
        use std::time::Instant;
        const CYCLES: usize = 2000;
        let (mut pool_spill, dir) = spill_pool(64);
        let mut pool_plain = KvBlockPool::new(64, 2, 4);

        let t0 = Instant::now();
        for i in 0..CYCLES {
            let id = pool_plain.alloc().unwrap();
            fill_block(&mut pool_plain, id, 16);
            pool_plain.free(id);
            let _ = i;
        }
        let plain_us = t0.elapsed().as_micros();

        let t1 = Instant::now();
        for i in 0..CYCLES {
            let id = pool_spill.alloc().unwrap();
            fill_block(&mut pool_spill, id, 16);
            pool_spill.insert_prefix(&[(i % 256) as u32, i as u32], &[id]);
            pool_spill.free_with_tier(id, false).unwrap();
        }
        let spill_us = t1.elapsed().as_micros();

        eprintln!(
            "[spill-bench] plain free: {plain_us}µs / {CYCLES} cycles; spill demote cycle: {spill_us}µs / {CYCLES} cycles ({}x)",
            spill_us as f64 / plain_us.max(1) as f64
        );
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn test_kv_block_pool_telemetry_accessors() {
        let mut pool = KvBlockPool::new(10, 8, 128);
        assert_eq!(pool.capacity(), 10);
        assert_eq!(pool.used_count(), 0);
        assert!(pool.block_bytes() > 0);

        let id1 = pool.alloc().unwrap();
        assert_eq!(pool.used_count(), 1);

        pool.free(id1);
        assert_eq!(pool.used_count(), 0);
    }
    use grim_kvquant::{KvQuantConfig, LloydMaxCompressor};
    use std::sync::Arc;
    use tempfile::tempdir;

    #[test]
    fn pool_free_without_spill_drops_in_place() {
        let mut pool = KvBlockPool::new(4, 2, 4);
        let id = pool.alloc().unwrap();
        pool.free(id);
        // Without a spill manager, the block returns to the free list.
        assert_eq!(pool.free_list.len(), 4);
    }

    /// F3 regression: a partial (failed-layer) disagg fetch must clear the
    /// received bit so the block is re-fetched instead of attended stale.
    #[test]
    fn set_received_clears_partial_fetch_mark() {
        let mut pool = KvBlockPool::new(4, 2, 4);
        let id = pool.alloc().unwrap();
        // write_keys auto-marks received (layer-0 arrival).
        pool.write_keys(id, &vec![1.0f32; BLOCK_SIZE * 2 * 4], BLOCK_SIZE);
        assert!(pool.block_is_received(id));
        // A later layer failed: pull path clears the mark and token count.
        pool.set_received(id, false);
        assert!(!pool.block_is_received(id));
        // Recovery after a complete retry.
        pool.set_received(id, true);
        assert!(pool.block_is_received(id));
    }

    #[test]
    fn pool_free_with_spill_routes_to_host_nvme() {
        let dir = tempdir().unwrap();
        let block_elems = BLOCK_SIZE * 2 * 4; // matches pool's BLOCK_SIZE × num_heads × head_dim
        let spill =
            Arc::new(SharedSpillManager::new(dir.path().to_path_buf(), block_elems).unwrap());
        let mut pool = KvBlockPool::new(4, 2, 4);
        pool.attach_spill(spill.clone());
        let id = pool.alloc().unwrap();
        pool.write_keys(id, &vec![1.0f32; block_elems], BLOCK_SIZE);
        pool.write_values(id, &vec![2.0f32; block_elems]);
        pool.free(id);
        let tier = spill.get_tier(id);
        assert!(tier == Some(CacheTier::HostRam) || tier == Some(CacheTier::NvMe));
        assert!(spill.retrieve(id).unwrap().is_some());
    }

    #[test]
    fn pool_compressor_attached_records_metadata() {
        let dir = tempdir().unwrap();
        let spill = Arc::new(
            SharedSpillManager::new(dir.path().to_path_buf(), BLOCK_SIZE * 2 * 4).unwrap(),
        );
        let mut pool = KvBlockPool::new(2, 2, 4);
        pool.attach_spill(spill.clone());
        let compressor: Arc<dyn KvCompressor> =
            Arc::new(LloydMaxCompressor::new(KvQuantConfig::default()));
        pool.attach_compressor(compressor);

        let id = pool.alloc().unwrap();
        let block_elems = BLOCK_SIZE * 2 * 4;
        pool.write_keys(id, &vec![0.5f32; block_elems], BLOCK_SIZE);
        pool.write_values(id, &vec![0.1f32; block_elems]);
        let snap = pool.compress_block(id).unwrap();
        assert!(snap.is_some(), "compressor must produce a block");
        let compressed = snap.unwrap();
        assert_eq!(compressed.num_tokens, BLOCK_SIZE);
        pool.free(id);
        assert!(spill.get_tier(id).is_some());
    }

    #[test]
    fn pool_force_tier_promotes_host_blocks_back_to_gpu() {
        let dir = tempdir().unwrap();
        let block_elems = BLOCK_SIZE * 2 * 4;
        let spill =
            Arc::new(SharedSpillManager::new(dir.path().to_path_buf(), block_elems).unwrap());
        let mut pool = KvBlockPool::new(2, 2, 4);
        pool.attach_spill(spill.clone());
        let id = pool.alloc().unwrap();
        let k = vec![3.0f32; block_elems];
        let v = vec![4.0f32; block_elems];
        pool.write_keys(id, &k, BLOCK_SIZE);
        pool.write_values(id, &v);
        pool.free(id);
        assert!(spill.get_tier(id).is_some());
        let promoted = pool.promote_to_gpu(id).unwrap();
        assert!(promoted.is_some());
        let (k_out, v_out) = promoted.unwrap();
        assert_eq!(k_out, k);
        assert_eq!(v_out, v);
    }

    #[test]
    fn test_prefix_sharing_and_ssm_states() {
        let mut pool = KvBlockPool::new(4, 2, 4);
        let tokens: Vec<u32> = (0..48).collect(); // 3 blocks of 16 tokens

        let (ids1, reused1) = pool.find_or_share_prefix_tokens(&tokens).unwrap();
        let (ids2, reused2) = pool.find_or_share_prefix_tokens(&tokens).unwrap();
        assert_eq!(ids1, ids2); // Must share the same block IDs
        assert_eq!(reused1, 0); // first call computes everything
        assert_eq!(reused2, 48); // second call reuses the whole prefix
        assert_eq!(*pool.ref_counts.get(&ids1[0]).unwrap(), 2); // Ref count must be incremented

        pool.put_ssm_state(100, vec![1.0, 2.0, 3.0]);
        let state = pool.get_ssm_state(100).unwrap();
        assert_eq!(state, &vec![1.0, 2.0, 3.0]);

        if cfg!(feature = "rocm-aiter") {
            assert!(pool.is_block_major());
        } else {
            assert!(!pool.is_block_major());
        }
    }

    #[test]
    fn prefix_demoted_under_pressure_is_promoted_on_match() {
        // Phase 2: a cached prefix demoted to host/NVMe under pressure must be promoted
        // back (and its KV recovered, not recomputed) when a later request hits that prefix.
        let dir = tempdir().unwrap();
        let block_elems = BLOCK_SIZE * 2 * 4;
        let spill =
            Arc::new(SharedSpillManager::new(dir.path().to_path_buf(), block_elems).unwrap());
        let mut pool = KvBlockPool::new(8, 2, 4);
        pool.attach_spill(spill.clone());

        let tokens: Vec<u32> = (0..16).collect(); // single-block prefix
        let (blocks, _) = pool.find_or_share_prefix_tokens(&tokens).unwrap();
        let k0 = vec![1.0f32; block_elems];
        let v0 = vec![2.0f32; block_elems];
        pool.write_keys(blocks[0], &k0, BLOCK_SIZE);
        pool.write_values(blocks[0], &v0);

        // Release the sequence's reference: the prefix becomes a cold, cached
        // entry (refcount 0) but stays in the tree.
        pool.remove_prefix(&blocks);

        // Pressure: demote the coldest cached leaf to host/NVMe.
        let demoted = pool.demote_cold_prefix().expect("a cold prefix to demote");
        assert!(pool.block_location(demoted) != CacheTier::Gpu);

        // A later request hits the demoted prefix → promote back, recover KV.
        let (matched, n, promoted) = pool.match_prefix_promoting(&tokens);
        assert!(promoted, "demoted prefix must be promoted on match");
        assert_eq!(n, 16);
        assert_eq!(matched.len(), 1);
        assert_eq!(pool.read_keys(matched[0]), &k0[..]);
        assert_eq!(pool.read_values(matched[0]), &v0[..]);
    }

    #[test]
    fn block_table_truncate_returns_freed_ids_to_the_pool() {
        // P1-2 partial: BlockTable::truncate must return the freed physical ids to the pool's free list, not merely forget them.
        // The pre-fix body was `self.logical_to_physical.truncate(len)` (zero pool contact), so this test pins the fix and.
        let mut pool = KvBlockPool::new(4, 2, 4);
        assert_eq!(pool.free_list.len(), 4, "fresh pool has 4 free blocks");

        let mut table = BlockTable::new();
        for _ in 0..3 {
            let id = pool.alloc().unwrap();
            table.push(id);
        }
        assert_eq!(
            pool.free_list.len(),
            1,
            "three outstanding allocs leave one free block"
        );
        assert_eq!(table.len(), 3);

        table.truncate(0, &mut pool);

        assert_eq!(table.len(), 0, "table must be empty after truncate(0)");
        assert_eq!(
            pool.free_list.len(),
            4,
            "truncate must return all freed physical ids to the free list, \
             not just drop them on the floor (the original P1-2 leak)"
        );
    }

    #[test]
    fn block_table_truncate_partial_keeps_prefix_and_frees_tail() {
        // Partial truncate keeps the first `len` entries and returns only the tail ids to the pool.
        // With 4 free, alloc 3 (leaves 1 free), truncate to 1: exactly 2 ids must.
        let mut pool = KvBlockPool::new(4, 2, 4);
        let mut table = BlockTable::new();
        let mut pushed = Vec::new();
        for _ in 0..3 {
            let id = pool.alloc().unwrap();
            pushed.push(id);
            table.push(id);
        }
        assert_eq!(pool.free_list.len(), 1);

        table.truncate(1, &mut pool);

        assert_eq!(table.len(), 1, "prefix of one block must survive");
        assert_eq!(
            table.physical_ids()[0],
            pushed[0],
            "the surviving physical id must be the one that was pushed first"
        );
        assert_eq!(
            pool.free_list.len(),
            3,
            "exactly the two truncated tail ids return to the free list"
        );
    }

    #[test]
    fn test_paged_kv_cache_current_k_v() {
        let pool = Arc::new(Mutex::new(KvBlockPool::new(4, 2, 4)));
        let mut cache = PagedKvCache::new(pool.clone(), 2, 4, BLOCK_SIZE);

        // Append two blocks of slots (32 slots = 2 blocks of BLOCK_SIZE 16)
        for _ in 0..(2 * BLOCK_SIZE) {
            cache.append_slot().unwrap();
        }

        // Populate mock data into the pool for these physical blocks
        {
            let mut pool_g = pool.lock().unwrap_or_else(|e| e.into_inner());
            let block1_id = cache.table.logical_to_physical[0];
            let block2_id = cache.table.logical_to_physical[1];

            let block_elems = BLOCK_SIZE * 2 * 4;
            pool_g.write_keys(block1_id, &vec![1.0f32; block_elems], BLOCK_SIZE);
            pool_g.write_values(block1_id, &vec![2.0f32; block_elems]);
            pool_g.write_keys(block2_id, &vec![3.0f32; block_elems], BLOCK_SIZE);
            pool_g.write_values(block2_id, &vec![4.0f32; block_elems]);
        }

        // Retrieve current K and V.
        let k = cache.current_k().unwrap();
        let v = cache.current_v().unwrap();

        assert_eq!(k.shape().dims(), &[2 * BLOCK_SIZE, 2, 4]);
        assert_eq!(v.shape().dims(), &[2 * BLOCK_SIZE, 2, 4]);

        let k_data = k.to_vec_f32().unwrap();
        let v_data = v.to_vec_f32().unwrap();

        let block_elems = BLOCK_SIZE * 2 * 4;
        for i in 0..block_elems {
            assert_eq!(k_data[i], 1.0f32);
            assert_eq!(v_data[i], 2.0f32);
        }
        for i in block_elems..(2 * block_elems) {
            assert_eq!(k_data[i], 3.0f32);
            assert_eq!(v_data[i], 4.0f32);
        }
    }

    #[test]
    fn test_speculative_kv_rollback_units() {
        let pool = Arc::new(Mutex::new(KvBlockPool::new(10, 2, 4)));
        let mut cache = PagedKvCache::new(pool.clone(), 2, 4, BLOCK_SIZE);

        // 1. Append 16 committed slots (1 full block of 16 tokens)
        for _ in 0..16 {
            cache.append_slot().unwrap();
        }
        assert_eq!(cache.len(), 16);
        assert_eq!(cache.table.len(), 1);

        // 2. Tentatively append 5 tokens (requires 2nd block since 16+5=21 > 16)
        cache.tentative_append(5).unwrap();
        assert_eq!(cache.len(), 21);
        assert_eq!(cache.table.len(), 2);

        // 3. Commit 2 of 5 accepted tokens -> total 18 committed tokens -> requires 2 blocks
        cache.commit(2).unwrap();
        assert_eq!(cache.len(), 18);
        assert_eq!(cache.table.len(), 2);

        // 4. Rollback to 16 tokens -> 1 block retained, 1 block freed back to pool
        cache.rollback_to(16).unwrap();
        assert_eq!(cache.len(), 16);
        assert_eq!(cache.table.len(), 1);
    }

    /// Audit remediation: a failed demotion must NOT strand the block in a fake HostRam state - the block must fall back to the in-place release (zero + free list) so the slot stays reclaimable.
    /// The mismatched spill manager (wrong block_elems) makes every demote_to_host fail.
    #[test]
    fn failed_demotion_falls_back_to_in_place_release() {
        let dir = tempdir().unwrap();
        // Spill expects 256-elem blocks; the pool's blocks are
        // BLOCK_SIZE * 2 * 4 = 128 elems → every raw demotion errors.
        let spill = Arc::new(SharedSpillManager::new(dir.path().to_path_buf(), 256).unwrap());
        let mut pool = KvBlockPool::new(2, 2, 4);
        pool.attach_spill(spill.clone());
        let id = pool.alloc().unwrap();
        pool.write_keys(id, &vec![1.0f32; BLOCK_SIZE * 2 * 4], BLOCK_SIZE);
        pool.write_values(id, &vec![2.0f32; BLOCK_SIZE * 2 * 4]);
        pool.free(id);
        // Block must be back on the free list at Gpu tier, NOT stranded as
        // a HostRam block with no backing storage.
        assert_eq!(
            pool.free_list.len(),
            2,
            "failed demotion must return the slot"
        );
        assert_eq!(pool.block_location(id), CacheTier::Gpu);
        assert!(!pool.block_is_received(id));
    }

    /// Audit remediation: promote_to_gpu must ERROR on a spill-geometry
    /// mismatch, never silently truncate the cache via .min().
    #[test]
    fn promote_geometry_mismatch_is_an_error() {
        let dir = tempdir().unwrap();
        // Spill managed with the WRONG geometry (double the pool's elems): demote a
        // full-size raw block through the manager directly, then promote through the pool.
        let spill = Arc::new(
            SharedSpillManager::new(dir.path().to_path_buf(), BLOCK_SIZE * 2 * 8).unwrap(),
        );
        let mut pool = KvBlockPool::new(2, 2, 4);
        pool.attach_spill(spill.clone());
        let id = pool.alloc().unwrap();
        spill
            .demote_to_host(
                id,
                vec![1.0; BLOCK_SIZE * 2 * 8],
                vec![2.0; BLOCK_SIZE * 2 * 8],
            )
            .unwrap();
        let err = pool.promote_to_gpu(id).unwrap_err();
        assert!(
            err.to_string().contains("geometry mismatch"),
            "mismatch must be reported as an error: {err}"
        );
        // And the block contents were NOT partially overwritten.
        assert!(pool.read_keys(id).iter().all(|&v| v == 0.0));
    }

    /// Audit remediation: snapshot_block must compress the ACTUAL token
    /// count, never the padded BLOCK_SIZE shape.
    #[test]
    fn compress_block_uses_actual_num_tokens() {
        let mut pool = KvBlockPool::new(2, 2, 4);
        let compressor: Arc<dyn KvCompressor> =
            Arc::new(LloydMaxCompressor::new(KvQuantConfig::default()));
        pool.attach_compressor(compressor);
        let id = pool.alloc().unwrap();
        // Only 5 of 16 slots written.
        pool.write_keys(id, &[0.5f32; 5 * 2 * 4], 5);
        pool.write_values(id, &[0.25f32; 5 * 2 * 4]);
        let compressed = pool.compress_block(id).unwrap().unwrap();
        assert_eq!(
            compressed.num_tokens, 5,
            "snapshot must carry real tokens, not padding"
        );
        // Empty block compresses to None instead of quantizing zeros.
        let id2 = pool.alloc().unwrap();
        pool.write_keys(id2, &[], 0);
        assert!(pool.compress_block(id2).unwrap().is_none());
    }

    /// Audit remediation: the compression-to-spill loop must be CLOSED - freeing a block with compressor + spill attached stores
    /// the COMPRESSED bytes in the spill tier, and promote decompresses back to f32 K/V at the exact original geometry.
    #[test]
    fn compressor_spill_loop_is_closed_end_to_end() {
        let dir = tempdir().unwrap();
        let block_elems = BLOCK_SIZE * 2 * 4;
        let spill =
            Arc::new(SharedSpillManager::new(dir.path().to_path_buf(), block_elems).unwrap());
        let mut pool = KvBlockPool::new(4, 2, 4);
        pool.attach_spill(spill.clone());
        // Constant data compresses/decompresses EXACTLY under both quantizers (scale of a constant is the constant
        // itself), so the round trip is bit-tight and any scale/geometry bug fails the equality below.
        let k = vec![0.5f32; block_elems];
        let v = vec![-0.25f32; block_elems];
        pool.attach_compressor(Arc::new(LloydMaxCompressor::new(KvQuantConfig {
            key_bits: 3,
            value_bits: 4,
            group_size: 64,
            qk_compute_bits: 8,
        })));
        let id = pool.alloc().unwrap();
        pool.write_keys(id, &k, BLOCK_SIZE);
        pool.write_values(id, &v);

        // Free → the spilled bytes are the COMPRESSED blob (not raw f32).
        pool.free(id);
        assert!(spill.get_tier(id).is_some());
        let blob = spill
            .retrieve_compressed(id)
            .unwrap()
            .expect("spill must hold the compressed blob when a compressor is attached");
        let block = CompressedKvBlock::from_bytes(&blob).unwrap();
        assert_eq!(block.num_tokens, BLOCK_SIZE);
        // The raw f32 tier must NOT hold this block anymore.
        assert_eq!(spill.retrieve(id).unwrap(), None);

        // Promote → decompress back to f32 at the exact original geometry.
        // The dequantized result must be BIT-IDENTICAL to the compressor's own reference dequantization of the same.
        let compressor = LloydMaxCompressor::new(KvQuantConfig {
            key_bits: 3,
            value_bits: 4,
            group_size: 64,
            qk_compute_bits: 8,
        });
        let (k_ref, v_ref) = compressor
            .dequantize_for_attention(&block, &CpuDevice::new(), Device::Cpu)
            .unwrap();
        let promoted = pool
            .promote_to_gpu(id)
            .unwrap()
            .expect("compressed promote");
        assert_eq!(
            promoted.0,
            k_ref.to_vec_f32().unwrap(),
            "promoted keys must equal the reference dequantization"
        );
        assert_eq!(
            promoted.1,
            v_ref.to_vec_f32().unwrap(),
            "promoted values must equal the reference dequantization"
        );
        // And bounded lossiness vs the original: 3-bit keys (rotated) and
        // 4-bit values must reconstruct within the quantizer granularity.
        let max_k_err = promoted
            .0
            .iter()
            .zip(&k)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_v_err = promoted
            .1
            .iter()
            .zip(&v)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_k_err < 0.5, "key lossiness bounded, got {max_k_err}");
        assert!(
            max_v_err < 1e-4,
            "constant values must be exact, got {max_v_err}"
        );
        // The block now holds the DECOMPRESSED-COMPRESSED data: identical to the reference dequantization, lossy vs the original
        // by exactly the quantizer's granularity (keys rotated + 3-bit; constant values exact under asymmetric min/max quantization).
        assert_eq!(pool.read_keys(id), promoted.0.as_slice());
        assert_eq!(pool.read_values(id), promoted.1.as_slice());
        assert_eq!(pool.block_location(id), CacheTier::Gpu);
        assert!(pool.block_is_received(id));
        assert_eq!(pool.block_num_tokens(id), Some(BLOCK_SIZE));
    }

    /// WS-3B × WS-5: a compressor built from a NAMED PROFILE (the table the
    /// engine selects from `GRIM_KV_QUANT`) must close the same compress → spill
    /// → promote loop, and the demotion must be counted in the spill telemetry.
    ///
    /// This is the seam the engine's profile wiring actually exercises: without
    /// it, `named_profile` is only known to the env parser, not to the pool.
    #[test]
    fn named_profile_compressor_closes_spill_loop() {
        let dir = tempdir().unwrap();
        let block_elems = BLOCK_SIZE * 2 * 4;
        let spill =
            Arc::new(SharedSpillManager::new(dir.path().to_path_buf(), block_elems).unwrap());
        let mut pool = KvBlockPool::new(4, 2, 4);
        pool.attach_spill(spill.clone());

        let cfg = grim_kvquant::named_profile("text-shallow")
            .expect("text-shallow must resolve");
        assert_eq!((cfg.key_bits, cfg.value_bits, cfg.group_size), (8, 4, 64));
        let before = pool.spill_telemetry();
        pool.attach_compressor(Arc::new(LloydMaxCompressor::new(cfg)));

        let k = vec![0.5f32; block_elems];
        let v = vec![-0.25f32; block_elems];
        let id = pool.alloc().unwrap();
        pool.write_keys(id, &k, BLOCK_SIZE);
        pool.write_values(id, &v);

        pool.free(id);
        assert!(spill.get_tier(id).is_some(), "block must have left VRAM");
        let blob = spill
            .retrieve_compressed(id)
            .unwrap()
            .expect("spill must hold the compressed blob when a compressor is attached");
        let block = CompressedKvBlock::from_bytes(&blob).unwrap();
        assert_eq!(block.num_tokens, BLOCK_SIZE);

        // The demotion is counted, not just performed.
        let after = pool.spill_telemetry();
        assert!(
            after.demoted_blocks > before.demoted_blocks,
            "demoted_blocks must advance: {} -> {}",
            before.demoted_blocks,
            after.demoted_blocks
        );

        let compressor = LloydMaxCompressor::new(cfg);
        let (k_ref, _) = compressor
            .dequantize_for_attention(&block, &CpuDevice::new(), Device::Cpu)
            .unwrap();
        let promoted = pool
            .promote_to_gpu(id)
            .unwrap()
            .expect("compressed promote");
        assert_eq!(promoted.0, k_ref.to_vec_f32().unwrap());
        // 8-bit keys + 4-bit values on constant data must be near-exact.
        let max_err = promoted
            .0
            .iter()
            .zip(&k)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.5, "key lossiness bounded, got {max_err}");
    }

    #[test]
    fn test_dirty_block_mirror_tracking_and_flushing() {
        let mut pool = KvBlockPool::new(8, 2, 4);
        assert_eq!(pool.dirty_count(), 0);

        let b0 = pool.alloc().unwrap();
        let b1 = pool.alloc().unwrap();
        assert!(!pool.is_dirty(b0));
        assert!(!pool.is_dirty(b1));

        // Writing keys marks block as dirty
        let block_elems = BLOCK_SIZE * 2 * 4;
        pool.write_keys(b0, &vec![1.0f32; block_elems], BLOCK_SIZE);
        assert!(pool.is_dirty(b0));
        assert_eq!(pool.dirty_count(), 1);

        pool.write_values(b1, &vec![2.0f32; block_elems]);
        assert!(pool.is_dirty(b1));
        assert_eq!(pool.dirty_count(), 2);

        // Flushing dirty blocks synchronizes and clears dirty set
        let flushed = pool.flush_dirty_to_host().unwrap();
        assert_eq!(flushed, 2);
        assert_eq!(pool.dirty_count(), 0);
        assert!(!pool.is_dirty(b0));
        assert!(!pool.is_dirty(b1));
    }

    #[test]
    fn test_per_stage_kv_block_pool_on_device() {
        let pool = KvBlockPool::new_on_device(16, 4, 64, 1).with_layer_range(8, 16);
        assert_eq!(pool.device_ordinal(), 1);
        assert_eq!(pool.layer_range(), Some((8, 16)));
        assert!(!pool.owns_layer(7));
        assert!(pool.owns_layer(8));
        assert!(pool.owns_layer(15));
        assert!(!pool.owns_layer(16));
    }
}

#[cfg(test)]
mod f10_mirror_tests {
    use super::*;
    use grim_backend_cpu::CpuDevice;

    /// F10 ITL gate (deterministic proxy): with the dirty-block mirror, a decode/prefill sequence uploads each physical block exactly once plus refreshes limited to the ACTIVE tail block - never sealed history, and never the full layer per token.
    /// The hardware ITL measurement itself requires the gfx1036 runner (see plan.md F10c).
    #[test]
    fn itl_gate_dirty_block_mirror_uploads_each_block_once() {
        let pool = Arc::new(std::sync::Mutex::new(KvBlockPool::new(4, 2, 4)));
        let mut kv = PagedKvCache::new(pool, 2, 4, BLOCK_SIZE);
        kv.set_device(Device::Cpu, Arc::new(CpuDevice::new()));

        let stride = 2 * 4; // num_kv_heads * head_dim
        let append = |kv: &mut PagedKvCache, n: usize, tag: f32| {
            let data: Vec<f32> = (0..n * stride).map(|i| tag + i as f32 * 0.01).collect();
            let k = grim_backend_cpu::cpu_tensor(data.clone(), Shape::new(vec![n, stride]));
            let v = grim_backend_cpu::cpu_tensor(data, Shape::new(vec![n, stride]));
            kv.append_kv_layer(0, &k, &v).unwrap();
        };

        // Step 1: fill block 0 (16 tokens) → 1 upload.
        append(&mut kv, 16, 1.0);
        kv.paged_kv_handles(0).unwrap();
        let (up0, uniq0, _, _) = kv.mirror_stats();
        assert_eq!((up0, uniq0), (1, 1), "block 0 uploads exactly once");

        // Step 2: 4 tokens into block 1 → 1 upload (block 0 NOT re-uploaded).
        append(&mut kv, 4, 2.0);
        kv.paged_kv_handles(0).unwrap();
        let (up1, uniq1, _, _) = kv.mirror_stats();
        assert_eq!(
            (up1, uniq1),
            (2, 2),
            "block 1 uploads once; block 0 untouched"
        );

        // Steps 3-6: single-token decode appends into tail block 1 → only the
        // tail refreshes; sealed block 0 never re-uploads.
        for t in 0..4 {
            append(&mut kv, 1, 3.0 + t as f32);
            kv.paged_kv_handles(0).unwrap();
        }
        let (up, uniq, elems, dirty) = kv.mirror_stats();
        assert_eq!(uniq, 2, "only two distinct blocks exist");
        assert_eq!(up, 6, "2 initial + 4 tail refreshes");
        assert_eq!(dirty, 0, "no dirty blocks survive a staging call");

        // ITL gate: naive per-append FULL-LAYER staging would have uploaded 25 appends × capacity(4 blocks × 16
        // tokens) rows; the mirror moved 6 block uploads total - a ≥10× traffic reduction at this shape.
        let naive_uploads = 25u64 * 4;
        assert!(
            up * 4 < naive_uploads,
            "mirror uploads must beat naive full-layer staging (up={up})"
        );
        let _ = elems;
    }

    /// Layer 1.5 unit: `seed_prefix` must publish the seeded blocks in the
    /// device-visible u32 block table, advance every per-layer write cursor to
    /// the seeded length, and stage the pool's K/V bytes lazily on each
    /// layer's first append — WITH THE MODEL'S REAL STRIDE (regression: the
    /// engine-size (4 heads × 128 dim) config geometry must not leak into the
    /// consumer model's (2×4) page layout). A post-seed append must land
    /// AFTER the prefix, never overwrite it.
    #[test]
    fn seed_prefix_hydrates_pages_and_appends_resume_after_prefix() {
        const LAYERS: usize = 3;
        let pool = Arc::new(Mutex::new(KvBlockPool::new(8, 2, 4)));
        let tokens: Vec<u32> = (0..32u32).collect(); // exactly 2 full blocks

        // Producer request A: compute the prefix through the real append path.
        let mut a = PagedKvCache::new(pool.clone(), 2, 4, BLOCK_SIZE);
        for layer in 0..LAYERS {
            let k = grim_backend_cpu::cpu_tensor(
                (0..32 * 2 * 4)
                    .map(|i| (layer as f32) + (i as f32) * 0.001)
                    .collect::<Vec<f32>>(),
                Shape::new(vec![32, 2 * 4]),
            );
            let v = grim_backend_cpu::cpu_tensor(
                vec![layer as f32; 32 * 2 * 4],
                Shape::new(vec![32, 2 * 4]),
            );
            a.append_kv_layer(layer, &k, &v).unwrap();
        }
        let a_blocks = a.prefix_physical_ids();
        assert_eq!(a_blocks.len(), 2);
        {
            let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
            p.insert_prefix(&tokens, &a_blocks);
        }
        // Request A finishes: blocks release their pool ref, the tree entry
        // becomes a cold cached prefix (tree refcount returns to 0).
        a.rollback_to(0).unwrap();
        {
            let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
            p.remove_prefix(&a_blocks);
        }
        drop(a);

        // Request B: engine consumes the radix match. NOTE the deliberately
        // wrong config geometry (4×128, the EngineConfig default) — the
        // consumer's real stride (2×4) is learned at first append, and
        // hydration must use THAT, not the config.
        let (matched, matched_tokens, _promoted) = pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .match_prefix_promoting(&tokens);
        assert_eq!((matched.len(), matched_tokens), (2, 32));

        let mut b = PagedKvCache::new(pool.clone(), 4, 128, BLOCK_SIZE);
        b.seed_prefix(&matched);

        // Seeded table is visible to the attention path immediately.
        let seeded_ids: Vec<usize> = b
            .block_table()
            .unwrap()
            .iter()
            .map(|&x| x as usize)
            .collect();
        assert_eq!(seeded_ids, matched);
        assert_eq!(b.len(), 32);
        // Pool refcounts were taken for the seeded blocks.
        {
            let p = pool.lock().unwrap_or_else(|e| e.into_inner());
            for &bid in &matched {
                assert!(
                    p.block_ref_count(bid) >= 1,
                    "seeded block {bid} must be refcounted"
                );
            }
        }

        // Append the tail chunk. The first append per layer lazily stages the
        // seeded prefix with the TENSOR's stride, then writes after it.
        let tail =
            grim_backend_cpu::cpu_tensor(vec![9.0f32; 16 * 2 * 4], Shape::new(vec![16, 2 * 4]));
        let tail_v = tail.clone();
        for layer in 0..LAYERS {
            b.append_kv_layer(layer, &tail, &tail_v).unwrap();
        }
        assert_eq!(b.len(), 48);
        assert_eq!(b.table.len(), 3);

        // Hydrated prefix content is present per layer with the model's real
        // stride: producer K flat index for (token t, channel c) is t*8+c, so
        // block 1's first element is i=128 → layer + 0.128. And the seeded
        // block was NOT overwritten by the tail append (9.0).
        for layer in 0..LAYERS {
            let (k_slice, v_slice) = b.layer_block_slice(layer, matched[1]).unwrap();
            assert_eq!(v_slice, &vec![layer as f32; BLOCK_SIZE * 2 * 4][..]);
            assert_eq!(k_slice[0], layer as f32 + 0.128);
            let (k0, _) = b.layer_block_slice(layer, matched[0]).unwrap();
            assert_eq!(
                k0[0], layer as f32,
                "layer {layer} seeded block 0 was overwritten by the tail append"
            );
        }

        // gather_kv_f32 (the prefill-prefix attention feed) returns the
        // producer's rows followed by the appended tail, block-table ordered.
        let (k_all, v_all) = b.gather_kv_f32(1, 48).unwrap();
        let stride = 2 * 4;
        assert_eq!(k_all.len(), 48 * stride);
        assert_eq!(k_all[0], 1.0, "layer 1, first seeded row");
        assert_eq!(k_all[16 * stride..16 * stride + 1][0], 1.0 + 0.128);
        assert_eq!(k_all[32 * stride], 9.0, "tail row follows the prefix");
        assert_eq!(v_all[0], 1.0);
        assert_eq!(v_all[47 * stride], 9.0);

        // Finish: rollback returns every block (seeded + computed) to the pool.
        b.rollback_to(0).unwrap();
        {
            let p = pool.lock().unwrap_or_else(|e| e.into_inner());
            assert!(
                !p.ref_counts.values().any(|&c| c > 0),
                "all blocks must be unreferenced after rollback"
            );
        }
    }

    /// Regression: hydration with zero matched blocks / zero layers is a no-op
    /// that leaves the cache empty (engine calls it unconditionally after a
    /// zero-length match on the GRIM_RADIX-disabled path).
    #[test]
    fn hydrate_prefix_from_pool_is_noop_when_unseeded() {
        let pool = Arc::new(Mutex::new(KvBlockPool::new(4, 2, 4)));
        let mut cache = PagedKvCache::new(pool.clone(), 2, 4, BLOCK_SIZE);
        // Nothing seeded: a first append behaves exactly like a fresh cache.
        let k = grim_backend_cpu::cpu_tensor(vec![1.0f32; 16 * 2 * 4], Shape::new(vec![16, 2 * 4]));
        let v = k.clone();
        cache.append_kv_layer(0, &k, &v).unwrap();
        assert_eq!(cache.len(), 16);
        let (k_slice, _) = cache
            .layer_block_slice(0, cache.table.logical_to_physical[0])
            .unwrap();
        assert_eq!(k_slice[0], 1.0);
    }

    #[test]
    fn test_layer_zero_dedup_and_fail_loud() {
        let mut pool = KvBlockPool::new(4, 2, 4);
        let block_elem = BLOCK_SIZE * 2 * 4;

        // Writing to layer 1: layer 0 must not allocate full backing in layer_keys[0]
        let layer1_k = vec![1.5f32; block_elem];
        let layer1_v = vec![2.5f32; block_elem];
        pool.try_write_layer_keys(0, 1, &layer1_k, 16).unwrap();
        pool.try_write_layer_values(0, 1, &layer1_v).unwrap();

        assert_eq!(pool.blocks[0].layer_keys[0].capacity(), 0);
        assert_eq!(pool.blocks[0].layer_values[0].capacity(), 0);

        // Layer 0 reads route to key_data / value_data
        let layer0_k = vec![0.5f32; block_elem];
        pool.try_write_layer_keys(0, 0, &layer0_k, 16).unwrap();
        assert_eq!(pool.read_layer_keys(0, 0).unwrap(), &layer0_k[..]);
        assert_eq!(pool.read_layer_keys(0, 1).unwrap(), &layer1_k[..]);

        // Fail-loud: out of bounds block id
        assert!(pool.try_write_layer_keys(99, 0, &layer0_k, 16).is_err());
        assert!(pool.try_write_layer_values(99, 0, &layer1_v).is_err());

        // Fail-loud: oversized payload
        let oversized = vec![1.0f32; block_elem + 1];
        assert!(pool.try_write_layer_keys(0, 0, &oversized, 16).is_err());
        assert!(pool.try_write_layer_values(0, 1, &oversized).is_err());
    }

    #[test]
    fn test_packed_pool_whitecrow_and_nvfp4() {
        // Test WhiteCrow packed storage in KvBlockPool
        let mut pool = KvBlockPool::new(4, 8, 128); // 16 * 8 * 128 = 16384 elems (multiple of 128)
        let block_elem = BLOCK_SIZE * 8 * 128;
        let k_data = vec![0.5f32; block_elem];

        let (qw, sc, zr) = grim_quant::quant_ostquant_w4_group128(&k_data, 1, block_elem).unwrap();
        let mut packed = Vec::with_capacity(qw.len() + sc.len() + zr.len() + 12);
        packed.extend_from_slice(&(qw.len() as u32).to_le_bytes());
        packed.extend_from_slice(&(sc.len() as u32).to_le_bytes());
        packed.extend_from_slice(&(zr.len() as u32).to_le_bytes());
        packed.extend_from_slice(&qw);
        packed.extend_from_slice(&sc);
        packed.extend_from_slice(&zr);

        // Dense f32 bytes would be 16384 * 4 = 65,536 B
        // Packed WhiteCrow bytes is ~8,460 B (~7.7x reduction)
        let dense_bytes = block_elem * 4;
        let packed_bytes = packed.len();
        assert!(
            (dense_bytes as f32) / (packed_bytes as f32) > 7.0,
            "WhiteCrow should provide > 7x reduction (got {:.2}x)",
            (dense_bytes as f32) / (packed_bytes as f32)
        );

        pool.try_write_layer_packed(
            0,
            0,
            grim_tensor::PagedKvQuantFormat::WhiteCrow,
            packed.clone(),
            16,
        )
        .unwrap();

        match pool.read_layer_packed(0, 0) {
            Some(LayerStorage::Packed { format, bytes }) => {
                assert_eq!(*format, grim_tensor::PagedKvQuantFormat::WhiteCrow);
                assert_eq!(bytes, &packed);
            }
            other => panic!("expected WhiteCrow packed storage, got {other:?}"),
        }
    }
}


/// Runtime "reference + ring" sliding window (`R-SWA`, derived from Radiance `SeqWindow`).
/// Freezes prefill/multimodal tokens `[0, ring_pos)` in reference blocks `0..ref_blocks`
/// and recycles `ring_blocks = window.div_ceil(block_size)` blocks in place for all decode positions `>= ring_pos`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeqWindow {
    visible_lo: usize,
    window: usize,
    block_size: usize,
    ring_pos: usize,
    ring_blocks: usize,
}

impl SeqWindow {
    /// Construct a reference-plus-ring window for a sequence whose reference prefix ends at `visible_lo`.
    pub fn new(visible_lo: usize, window: usize, block_size: usize) -> Self {
        assert!(block_size > 0 && window > 0, "block_size and window must be > 0");
        let ring_pos = visible_lo.div_ceil(block_size) * block_size;
        let ring_blocks = window.div_ceil(block_size);
        Self {
            visible_lo,
            window,
            block_size,
            ring_pos,
            ring_blocks,
        }
    }

    /// Block-aligned token position where the ring begins.
    pub fn ring_pos(&self) -> usize {
        self.ring_pos
    }

    /// Number of blocks in the rotating decode ring.
    pub fn ring_blocks(&self) -> usize {
        self.ring_blocks
    }

    /// Total physical blocks required by this sequence (`ref_blocks + ring_blocks`).
    pub fn max_blocks_needed(&self) -> usize {
        (self.ring_pos / self.block_size) + self.ring_blocks
    }

    /// Map a monotonic token position `pos` (used for RoPE) to its logical block index.
    pub fn logical_block_for_pos(&self, pos: usize) -> usize {
        if pos < self.ring_pos {
            pos / self.block_size
        } else {
            let ref_blocks = self.ring_pos / self.block_size;
            let ring_offset = (pos - self.ring_pos) / self.block_size;
            ref_blocks + (ring_offset % self.ring_blocks)
        }
    }
}

impl KvBlockPool {
    /// Mark a block as having an up-to-date copy on host memory (`IdleTiers` copy-on-idle).
    /// Any subsequent write to this block automatically clears the flag.
    pub fn mark_block_clean_on_host(&mut self, id: BlockId) {
        if let Some(blk) = self.blocks.get_mut(id) {
            blk.clean_on_host = true;
        }
    }

    /// Returns `true` if the block's current contents are already mirrored on host memory.
    pub fn is_block_clean_on_host(&self, id: BlockId) -> bool {
        self.blocks
            .get(id)
            .map(|b| b.clean_on_host)
            .unwrap_or(false)
    }

    /// Save a conversation turn-boundary checkpoint (`GRIM_ASTRUM_CONVERSATION_CKPT=1`).
    pub fn save_conversation_turn_checkpoint(
        &mut self,
        prefix_tokens: Vec<u32>,
        recurrent_state_bytes: Vec<u8>,
        kv_block_ids: Vec<BlockId>,
    ) {
        if crate::conversation_checkpoint::conversation_ckpt_enabled() {
            self.conversation_checkpoints
                .save(prefix_tokens, recurrent_state_bytes, kv_block_ids);
        }
    }

    /// Restore the longest matching turn-boundary checkpoint if `GRIM_ASTRUM_CONVERSATION_CKPT=1`.
    pub fn restore_conversation_turn_checkpoint(
        &mut self,
        tokens: &[u32],
    ) -> Option<crate::conversation_checkpoint::RestoredState> {
        if !crate::conversation_checkpoint::conversation_ckpt_enabled() {
            return None;
        }
        self.conversation_checkpoints.restore_if_prefix_matches(tokens)
    }
}
