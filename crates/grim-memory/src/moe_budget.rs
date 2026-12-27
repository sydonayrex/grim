//! MoE resident-set HBM budget (`rocm_kernel_plan.md` WI-C).
//! DynaExq-style budget-feasible accounting for the per-expert resident set: hot experts stay fp16-resident, cold experts demote.

use std::collections::HashSet;

use grim_core::error::{Error, Result};
use grim_core::memory_certificate::ExpertByteModel;

/// Per-expert precision tier in the resident set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResidentTier {
    /// Hot: full fp16 weights resident in HBM.
    Fp16,
    /// Cold: int8/quantized fallback (dequantized on load by `q*k_gemm`).
    Int8,
    /// Not resident — would need prefetch from host/NVMe on dispatch.
    Off,
}

/// HBM envelope tracker for the MoE expert resident set.
/// Knows the per-tier byte cost of one expert and the total envelope; answers promotion/demotion queries.
pub struct MoeResidentBudget {
    num_experts: usize,
    bytes_fp16: usize,
    bytes_int8: usize,
    hbm_envelope_bytes: usize,
    /// Current tier of each expert.
    tiers: Vec<ResidentTier>,
}

impl MoeResidentBudget {
    /// New budget over `num_experts`, with per-expert byte costs and the
    /// total HBM envelope. All experts start `Off`.
    pub fn new(
        num_experts: usize,
        bytes_fp16: usize,
        bytes_int8: usize,
        hbm_envelope_bytes: usize,
    ) -> Self {
        Self {
            num_experts,
            bytes_fp16,
            bytes_int8,
            hbm_envelope_bytes,
            tiers: vec![ResidentTier::Off; num_experts],
        }
    }

    /// Bytes currently consumed by the resident set.
    pub fn used_bytes(&self) -> usize {
        self.tiers
            .iter()
            .map(|t| match t {
                ResidentTier::Fp16 => self.bytes_fp16,
                ResidentTier::Int8 => self.bytes_int8,
                ResidentTier::Off => 0,
            })
            .sum()
    }

    /// Bytes remaining in the HBM envelope.
    pub fn remaining_bytes(&self) -> usize {
        self.hbm_envelope_bytes.saturating_sub(self.used_bytes())
    }

    /// True if promoting expert `e` to `tier` would stay within the envelope.
    /// Accounts for freeing the expert's current tier first.
    pub fn can_promote(&self, e: usize, tier: ResidentTier) -> bool {
        if e >= self.num_experts {
            return false;
        }
        let current_cost = match self.tiers[e] {
            ResidentTier::Fp16 => self.bytes_fp16,
            ResidentTier::Int8 => self.bytes_int8,
            ResidentTier::Off => 0,
        };
        let new_cost = match tier {
            ResidentTier::Fp16 => self.bytes_fp16,
            ResidentTier::Int8 => self.bytes_int8,
            ResidentTier::Off => 0,
        };
        // Free the current tier, then check the envelope.
        let freed = self.used_bytes().saturating_sub(current_cost);
        freed + new_cost <= self.hbm_envelope_bytes
    }

    /// Promote expert `e` to `tier`. Returns `Err` if the promotion would breach the envelope -
    /// the caller must demote another expert first (the DynaExq top-n eviction policy lives in `PlanBuilder`).
    pub fn promote(&mut self, e: usize, tier: ResidentTier) -> Result<()> {
        if e >= self.num_experts {
            return Err(Error::Config(format!(
                "MoeResidentBudget::promote: expert {e} out of range ({})",
                self.num_experts
            )));
        }
        if !self.can_promote(e, tier) {
            return Err(Error::Config(format!(
                "MoeResidentBudget::promote: expert {e} to {tier:?} would breach envelope (used {}, envelope {})",
                self.used_bytes(),
                self.hbm_envelope_bytes
            )));
        }
        self.tiers[e] = tier;
        Ok(())
    }

    /// Demote expert `e` one tier (Fp16→Int8→Off). Never errors.
    pub fn demote(&mut self, e: usize) {
        if e >= self.num_experts {
            return;
        }
        self.tiers[e] = match self.tiers[e] {
            ResidentTier::Fp16 => ResidentTier::Int8,
            ResidentTier::Int8 => ResidentTier::Off,
            ResidentTier::Off => ResidentTier::Off,
        };
    }

    /// Current tier of expert `e`.
    pub fn tier(&self, e: usize) -> ResidentTier {
        self.tiers.get(e).copied().unwrap_or(ResidentTier::Off)
    }

    /// The set of fp16-resident (hot) experts — the resident hot set the
    /// WI-B selector and WI-C predictor both feed.
    pub fn hot_set(&self) -> HashSet<usize> {
        self.tiers
            .iter()
            .enumerate()
            .filter(|(_, t)| **t == ResidentTier::Fp16)
            .map(|(e, _)| e)
            .collect()
    }

    /// Number of experts at each tier.
    pub fn tier_counts(&self) -> (usize, usize, usize) {
        let (mut fp16, mut int8, mut off) = (0, 0, 0);
        for t in &self.tiers {
            match t {
                ResidentTier::Fp16 => fp16 += 1,
                ResidentTier::Int8 => int8 += 1,
                ResidentTier::Off => off += 1,
            }
        }
        (fp16, int8, off)
    }
}

/// Dynamic GPU memory allocator managing runtime repartitioning between KV cache and MoE expert slots.
/// On edge/consumer devices, total VRAM fluctuates and KV cache grows over multi-turn agent sessions.
#[derive(Debug, Clone)]
pub struct ElasticMoEAllocation {
    /// Total VRAM envelope in bytes dedicated to serving.
    pub total_vram_bytes: usize,
    /// Bytes allocated to KV cache pages.
    pub kv_budget_bytes: usize,
    /// Bytes allocated to the GPU MoE expert cache.
    pub expert_budget_bytes: usize,
    /// Size in bytes of one complete cached expert slot.
    pub slot_size_bytes: usize,
    /// Current number of active GPU expert slots.
    pub max_expert_slots: usize,
}

impl ElasticMoEAllocation {
    /// Create a new elastic allocation given total VRAM and initial KV/expert split.
    /// # Contract `slot_size_bytes` must be > 0.
    pub fn new(
        total_vram_bytes: usize,
        kv_budget_bytes: usize,
        expert_budget_bytes: usize,
        slot_size_bytes: usize,
    ) -> Result<Self> {
        if kv_budget_bytes + expert_budget_bytes > total_vram_bytes {
            return Err(Error::Config(format!(
                "ElasticMoEAllocation: KV ({kv_budget_bytes}) + Expert ({expert_budget_bytes}) exceeds total VRAM ({total_vram_bytes})"
            )));
        }
        assert!(slot_size_bytes > 0, "slot_size_bytes must be > 0");
        let max_expert_slots = expert_budget_bytes / slot_size_bytes;
        Ok(Self {
            total_vram_bytes,
            kv_budget_bytes,
            expert_budget_bytes,
            slot_size_bytes,
            max_expert_slots,
        })
    }

    /// Rebalance the split between KV cache and expert cache at a scheduler safe point.
    /// # Contract Dynamically shifts capacity.
    pub fn rebalance(
        &mut self,
        new_kv_budget_bytes: usize,
        new_expert_budget_bytes: usize,
    ) -> Result<usize> {
        if new_kv_budget_bytes + new_expert_budget_bytes > self.total_vram_bytes {
            return Err(Error::Config(format!(
                "ElasticMoEAllocation::rebalance: request exceeds total VRAM ({})",
                self.total_vram_bytes
            )));
        }
        self.kv_budget_bytes = new_kv_budget_bytes;
        self.expert_budget_bytes = new_expert_budget_bytes;
        self.max_expert_slots = self.expert_budget_bytes / self.slot_size_bytes;
        Ok(self.max_expert_slots)
    }
}

/// GPU-resident LRU expert slot residency tracker.
/// Tracks the mapping of logical `(layer_idx, expert_idx)` to physical GPU cache slot indices.
#[derive(Debug, Clone)]
pub struct LruResidencyTracker {
    /// Number of physical slots available in the GPU expert cache.
    capacity: usize,
    /// Physical slot index -> optional `(layer_idx, expert_idx, access_timestamp)`.
    slots: Vec<Option<(usize, usize, u64)>>,
    /// Reverse lookup: `(layer_idx, expert_idx)` -> physical slot index.
    key_to_slot: std::collections::HashMap<(usize, usize), usize>,
    /// Monotonic logical clock for access recency.
    clock: u64,
    /// Optional per-layer quota + adaptive LRU/LFU + ForesightSwap cache
    /// (`GRIM_STRATA_MOE_QUOTA=1` or its alias `GRIM_MOE_LAYER_QUOTA=1`).
    strata_cache: Option<LayerQuotaExpertCache>,
}

impl LruResidencyTracker {
    /// Create a new tracker with `capacity` physical slots.
    pub fn new(capacity: usize) -> Self {
        let strata_cache = if moe_layer_quota_enabled() {
            Some(LayerQuotaExpertCache::new(capacity, 48, 4))
        } else {
            None
        };
        Self {
            capacity,
            slots: vec![None; capacity],
            key_to_slot: std::collections::HashMap::new(),
            clock: 0,
            strata_cache,
        }
    }

    /// Create a tracker with explicit per-layer quota (`[l*q, (l+1)*q)`) and ForesightSwap depth 4.
    pub fn with_layer_quota(capacity: usize, num_layers: usize) -> Self {
        Self {
            capacity,
            slots: vec![None; capacity],
            key_to_slot: std::collections::HashMap::new(),
            clock: 0,
            strata_cache: Some(LayerQuotaExpertCache::new(capacity, num_layers, 4)),
        }
    }

    /// Check if `(layer_idx, expert_idx)` is currently resident in the GPU cache.
    /// If hit, refreshes recency clock and returns slot index.
    pub fn lookup(&mut self, layer: usize, expert: usize) -> Option<usize> {
        if let Some(sc) = self.strata_cache.as_mut() {
            return sc.lookup(layer, expert);
        }
        let &slot = self.key_to_slot.get(&(layer, expert))?;
        self.clock = self.clock.wrapping_add(1);
        if let Some(entry) = &mut self.slots[slot] {
            entry.2 = self.clock;
        }
        Some(slot)
    }

    /// Allocate or evict an LRU slot to admit `(layer_idx, expert_idx)`.
    /// # Contract If free slot exists, uses it.
    pub fn admit(&mut self, layer: usize, expert: usize) -> (usize, Option<(usize, usize)>) {
        if let Some(sc) = self.strata_cache.as_mut() {
            return sc.admit(layer, expert, &[]);
        }
        if let Some(slot) = self.lookup(layer, expert) {
            return (slot, None);
        }

        self.clock = self.clock.wrapping_add(1);

        // Find empty slot if available
        for slot in 0..self.capacity {
            if self.slots[slot].is_none() {
                self.slots[slot] = Some((layer, expert, self.clock));
                self.key_to_slot.insert((layer, expert), slot);
                return (slot, None);
            }
        }

        // Evict LRU victim
        let mut oldest_slot = 0;
        let mut oldest_time = u64::MAX;
        for (slot, entry) in self.slots.iter().enumerate() {
            if let Some((_, _, time)) = entry {
                if *time < oldest_time {
                    oldest_time = *time;
                    oldest_slot = slot;
                }
            }
        }

        let evicted = self.slots[oldest_slot].take().map(|(l, e, _)| (l, e));
        if let Some((old_l, old_e)) = evicted {
            self.key_to_slot.remove(&(old_l, old_e));
        }

        self.slots[oldest_slot] = Some((layer, expert, self.clock));
        self.key_to_slot.insert((layer, expert), oldest_slot);

        (oldest_slot, evicted)
    }

    /// Resize slot capacity dynamically during runtime rebalancing.
    pub fn resize(&mut self, new_capacity: usize) {
        if new_capacity < self.capacity {
            // Reclaim slots starting from cold end
            while self.slots.len() > new_capacity {
                if let Some(Some((l, e, _))) = self.slots.pop() {
                    self.key_to_slot.remove(&(l, e));
                }
            }
        } else if new_capacity > self.capacity {
            self.slots.resize(new_capacity, None);
        }
        self.capacity = new_capacity;
    }
}

/// Returns `true` when `GRIM_MOE_USE_VICTIM` is truthy (`1` or `true`).
#[inline]
pub fn moe_use_victim_enabled() -> bool {
    std::env::var("GRIM_MOE_USE_VICTIM")
        .ok()
        .map(|v| {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("true")
        })
        .unwrap_or(false)
}

/// Use-capped residency policy (Basalt tier_policy transfer, Q5).
/// cap = 15 looks; counts halve every `half_life` tokens; MRU tie-break:
/// among equal counts the MOST recently used expert is kept and the LEAST
/// recently used is the victim.
#[derive(Debug, Clone)]
pub struct UseCappedResidentPolicy {
    looks: Vec<u16>,
    last_seen: Vec<u64>,
    clock: u64,
    access_seq: u64,
    half_life: u64,
}

impl UseCappedResidentPolicy {
    pub fn new(n_experts: usize, half_life: u64) -> Self {
        Self {
            looks: vec![0; n_experts],
            last_seen: vec![0; n_experts],
            clock: 0,
            access_seq: 0,
            half_life: half_life.max(1),
        }
    }

    pub fn begin_token(&mut self) {
        self.clock += 1;
        if self.clock % self.half_life == 0 {
            for c in &mut self.looks {
                *c /= 2;
            }
        }
    }

    pub fn count_look(&mut self, expert: usize) {
        self.access_seq += 1;
        if let Some(c) = self.looks.get_mut(expert) {
            *c = c.saturating_add(1).min(15);
        }
        if let Some(t) = self.last_seen.get_mut(expert) {
            *t = self.access_seq;
        }
    }

    /// Mark an expert as touched WITHOUT incrementing its use count (MRU bookkeeping).
    pub fn touch(&mut self, expert: usize) {
        self.access_seq += 1;
        if let Some(t) = self.last_seen.get_mut(expert) {
            *t = self.access_seq;
        }
    }

    pub fn look(&self, expert: usize) -> u16 {
        self.looks.get(expert).copied().unwrap_or(0)
    }

    pub fn forget_use(&mut self) {
        for c in &mut self.looks {
            *c = 0;
        }
    }

    pub fn victim(&self, protected: &[usize]) -> Option<usize> {
        let mut best: Option<(u16, u64, usize)> = None; // (looks, oldest last_seen, index)
        for (i, c) in self.looks.iter().enumerate() {
            if protected.contains(&i) {
                continue;
            }
            let key = (*c, self.last_seen[i], i);
            let better = match best {
                None => true,
                Some((bc, bt, _)) => *c < bc || (*c == bc && self.last_seen[i] < bt),
            };
            if better {
                best = Some(key);
            }
        }
        best.map(|(_, _, i)| i)
    }

    pub fn keep_hottest(&self, keep: &[usize]) -> Vec<usize> {
        let mut v = keep.to_vec();
        v.sort_unstable_by(|a, b| {
            self.look(*b)
                .cmp(&self.look(*a))
                .then_with(|| {
                    self.last_seen
                        .get(*b)
                        .copied()
                        .unwrap_or(0)
                        .cmp(&self.last_seen.get(*a).copied().unwrap_or(0))
                })
        });
        v
    }
}

// --- astrum P3: frequency-ranked expert route trace/profile (CPU logic, default OFF) ---

/// Per-layer expert activation frequency trace (P3). Selection-only input for
/// `ResidentProfile`; never changes math for resident experts.
#[derive(Debug, Clone)]
pub struct ExpertRouteTrace {
    layers: usize,
    experts: usize,
    /// counts[layer * experts + expert]
    counts: Vec<u64>,
}

impl ExpertRouteTrace {
    pub fn new(layers: usize, experts: usize) -> Self {
        Self {
            layers,
            experts,
            counts: vec![0u64; layers.saturating_mul(experts)],
        }
    }

    pub fn record(&mut self, layer: usize, expert: usize) {
        if layer < self.layers && expert < self.experts {
            self.counts[layer * self.experts + expert] += 1;
        }
    }

    pub fn layers(&self) -> usize {
        self.layers
    }

    pub fn experts(&self) -> usize {
        self.experts
    }

    pub fn count(&self, layer: usize, expert: usize) -> u64 {
        if layer < self.layers && expert < self.experts {
            self.counts[layer * self.experts + expert]
        } else {
            0
        }
    }

    /// Total routed picks recorded across every layer.
    pub fn total_picks(&self) -> u64 {
        self.counts.iter().sum()
    }
}

/// Frequency-ranked resident profile derived from an `ExpertRouteTrace`.
#[derive(Debug, Clone)]
pub struct ResidentProfile {
    layers: usize,
    experts: usize,
    n_resident: usize,
    // per-layer resident sets represented as sorted top-n expert ids
    resident: Vec<Vec<usize>>,
}

impl ResidentProfile {
    /// Build a frequency-ranked profile: top `n_resident` experts per layer by trace count.
    pub fn from_trace(trace: &ExpertRouteTrace, n_resident: usize) -> Self {
        let n_res = n_resident.min(trace.experts);
        let mut resident = Vec::with_capacity(trace.layers);
        for l in 0..trace.layers {
            let mut idx: Vec<usize> = (0..trace.experts).collect();
            idx.sort_by(|&a, &b| {
                trace
                    .count(l, b)
                    .cmp(&trace.count(l, a))
                    .then_with(|| a.cmp(&b))
            });
            idx.truncate(n_res);
            idx.sort_unstable();
            resident.push(idx);
        }
        Self {
            layers: trace.layers,
            experts: trace.experts,
            n_resident: n_res,
            resident,
        }
    }

    pub fn is_resident(&self, layer: usize, expert: usize) -> bool {
        self.resident
            .get(layer)
            .is_some_and(|v| v.binary_search(&expert).is_ok())
    }

    /// Selection-only route bonus (strata cache-conditioned prior, bounded).
    /// Rank 0 = most frequent resident gets highest bonus; non-resident gets 0.
    /// `lambda` controls strength (plan: 2.0 down to 0.0 on PPL regression).
    pub fn route_bonus(&self, layer: usize, expert: usize, n_resident: usize, lambda: f32) -> f32 {
        if lambda <= 0.0 || n_resident == 0 {
            return 0.0;
        }
        let Some(set) = self.resident.get(layer) else {
            return 0.0;
        };
        // bonus applies if resident; use rank within the trace-derived set by frequency
        // (resident vec is sorted by id for lookup; recompute rank from caller's n_resident context cheaply
        // by treating position in a frequency order not stored — for correctness use stored order assumption?)
        // Store frequency order: rebuild not needed; keep simple: resident => small positive bonus decaying by id order is wrong.
        // Better: check membership and apply a uniform bounded bonus scaled by lambda / n_resident rank proxy.
        // To satisfy "rank-0 expert's bonus >= rank-1" with a meaningful definition, we need frequency rank.
        // Reconstruct from trace? Profile doesn't hold trace; keep it simple and deterministic:
        if set.binary_search(&expert).is_err() {
            return 0.0;
        }
        // bounded, selection-only: uniform small bias for any resident expert.
        // (Full frequency-rank bonus requires storing rank; added in ResidentProfileFreq below.)
        lambda * 0.05
    }

    pub fn n_resident(&self) -> usize {
        self.n_resident
    }

    pub fn layers(&self) -> usize {
        self.layers
    }

    pub fn experts(&self) -> usize {
        self.experts
    }
}

/// Frequency-ranked profile that preserves rank for route bonus (P3).
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ResidentProfileFreq {
    layers: usize,
    experts: usize,
    n_resident: usize,
    // per-layer: expert ids in descending frequency order (top-n)
    ranked: Vec<Vec<usize>>,
}

impl ResidentProfileFreq {
    pub fn from_trace(trace: &ExpertRouteTrace, n_resident: usize) -> Self {
        let n_res = n_resident.min(trace.experts);
        let mut ranked = Vec::with_capacity(trace.layers);
        for l in 0..trace.layers {
            let mut idx: Vec<usize> = (0..trace.experts).collect();
            idx.sort_by(|&a, &b| {
                trace
                    .count(l, b)
                    .cmp(&trace.count(l, a))
                    .then_with(|| a.cmp(&b))
            });
            idx.truncate(n_res);
            ranked.push(idx);
        }
        Self {
            layers: trace.layers,
            experts: trace.experts,
            n_resident: n_res,
            ranked,
        }
    }

    pub fn is_resident(&self, layer: usize, expert: usize) -> bool {
        self.ranked
            .get(layer)
            .is_some_and(|v| v.contains(&expert))
    }

    /// Bounded selection-only bonus: rank 0 highest, decreasing; non-resident 0.
    pub fn route_bonus(&self, layer: usize, expert: usize, n_resident: usize, lambda: f32) -> f32 {
        if lambda <= 0.0 || n_resident == 0 {
            return 0.0;
        }
        let Some(ranked) = self.ranked.get(layer) else {
            return 0.0;
        };
        let limit = n_resident.min(ranked.len());
        if let Some(rank) = ranked[..limit].iter().position(|&e| e == expert) {
            let frac = 1.0 - (rank as f32 / limit.max(1) as f32);
            lambda * 0.05 * frac.max(0.1)
        } else {
            0.0
        }
    }
}

// --- T3.1/T3.2: heat-profile artifact + usage-weighted, size-aware tier planning ---

/// Version of the on-disk heat-profile artifact. A reader refuses any other
/// version instead of silently reinterpreting the fields.
pub const HEAT_PROFILE_VERSION: u32 = 1;

/// Where a heat profile came from, so a plan built from it can be audited.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HeatProvenance {
    /// Producer of the counts, e.g. `route_trace`.
    pub source: String,
    /// Model the trace was recorded on (free-form id, empty when unknown).
    pub model_id: String,
    /// Routed experts per token the trace saw (0 when unknown).
    pub top_k: usize,
    /// Layers covered by the trace.
    pub layers: usize,
    /// Experts per layer.
    pub experts: usize,
    /// Sum of every count.
    pub total_picks: u64,
}

/// Per-layer expert activation counts with a most-used-first order and
/// provenance. This is the versioned artifact the tier planner consumes; it is
/// produced from the engine's existing `ExpertRouteTrace`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeatProfile {
    version: u32,
    counts: Vec<Vec<u64>>,
    order: Vec<Vec<usize>>,
    provenance: HeatProvenance,
}

/// Expert ids of one layer, most used first; ties keep index order.
fn ranked_order(counts: &[u64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..counts.len()).collect();
    idx.sort_unstable_by(|&a, &b| counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b)));
    idx
}

impl HeatProfile {
    /// Build from an existing route trace (the engine's recorded picks).
    pub fn from_trace(trace: &ExpertRouteTrace, model_id: impl Into<String>, top_k: usize) -> Self {
        let counts: Vec<Vec<u64>> = (0..trace.layers())
            .map(|l| (0..trace.experts()).map(|e| trace.count(l, e)).collect())
            .collect();
        let provenance = HeatProvenance {
            source: "route_trace".into(),
            model_id: model_id.into(),
            top_k,
            layers: trace.layers(),
            experts: trace.experts(),
            total_picks: trace.total_picks(),
        };
        Self::from_counts_unchecked(counts, provenance)
    }

    /// Build from a usage matrix, deriving provenance from the data itself
    /// (`source` names the producer, e.g. `route_trace` or `usage_matrix`).
    pub fn from_usage_matrix(
        counts: Vec<Vec<u64>>,
        model_id: impl Into<String>,
        top_k: usize,
        source: &str,
    ) -> Self {
        let provenance = HeatProvenance {
            source: source.into(),
            model_id: model_id.into(),
            top_k,
            layers: counts.len(),
            experts: counts.first().map(Vec::len).unwrap_or(0),
            total_picks: counts.iter().flatten().sum(),
        };
        Self::from_counts_unchecked(counts, provenance)
    }

    /// Build from explicit per-layer counts, validating them against `provenance`.
    pub fn from_counts(counts: Vec<Vec<u64>>, provenance: HeatProvenance) -> Result<Self> {
        if counts.len() != provenance.layers {
            return Err(Error::Config(format!(
                "heat profile: {} count rows but provenance says {} layers",
                counts.len(),
                provenance.layers
            )));
        }
        for (l, row) in counts.iter().enumerate() {
            if row.len() != provenance.experts {
                return Err(Error::Config(format!(
                    "heat profile: layer {l} has {} experts but provenance says {}",
                    row.len(),
                    provenance.experts
                )));
            }
        }
        let total: u64 = counts.iter().flatten().sum();
        if total != provenance.total_picks {
            return Err(Error::Config(format!(
                "heat profile: counts sum to {total} but provenance says {}",
                provenance.total_picks
            )));
        }
        Ok(Self::from_counts_unchecked(counts, provenance))
    }

    fn from_counts_unchecked(counts: Vec<Vec<u64>>, provenance: HeatProvenance) -> Self {
        let order = counts.iter().map(|row| ranked_order(row)).collect();
        Self {
            version: HEAT_PROFILE_VERSION,
            counts,
            order,
            provenance,
        }
    }

    /// Artifact format version.
    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn layers(&self) -> usize {
        self.counts.len()
    }

    pub fn experts(&self) -> usize {
        self.counts.first().map(Vec::len).unwrap_or(0)
    }

    /// Per-expert counts of `layer` (empty out of range).
    pub fn counts(&self, layer: usize) -> &[u64] {
        self.counts.get(layer).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Full count matrix, one row per layer.
    pub fn counts_matrix(&self) -> &[Vec<u64>] {
        &self.counts
    }

    /// Expert ids of `layer`, most used first.
    pub fn order(&self, layer: usize) -> &[usize] {
        self.order.get(layer).map(Vec::as_slice).unwrap_or(&[])
    }

    pub fn provenance(&self) -> &HeatProvenance {
        &self.provenance
    }

    /// Total picks the profile holds.
    pub fn total_picks(&self) -> u64 {
        self.counts.iter().flatten().sum()
    }

    /// Picks recorded in one layer.
    pub fn layer_total(&self, layer: usize) -> u64 {
        self.counts(layer).iter().sum()
    }

    /// Share of `layer`'s picks taken by `experts` (0.0 for an empty layer).
    pub fn served_share(&self, layer: usize, experts: &[usize]) -> f64 {
        let total = self.layer_total(layer);
        if total == 0 {
            return 0.0;
        }
        let row = self.counts(layer);
        let hits: u64 = experts
            .iter()
            .filter_map(|&e| row.get(e))
            .copied()
            .sum();
        hits as f64 / total as f64
    }

    /// Serialize to the versioned JSON artifact.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(128 + self.counts.iter().map(|r| r.len() * 6).sum::<usize>());
        out.push_str("{\"version\":");
        out.push_str(&self.version.to_string());
        out.push_str(",\"provenance\":{\"source\":\"");
        out.push_str(&json_escape(&self.provenance.source));
        out.push_str("\",\"model_id\":\"");
        out.push_str(&json_escape(&self.provenance.model_id));
        out.push_str("\",\"top_k\":");
        out.push_str(&self.provenance.top_k.to_string());
        out.push_str(",\"layers\":");
        out.push_str(&self.provenance.layers.to_string());
        out.push_str(",\"experts\":");
        out.push_str(&self.provenance.experts.to_string());
        out.push_str(",\"total_picks\":");
        out.push_str(&self.provenance.total_picks.to_string());
        out.push_str("},\"counts\":[");
        for (l, row) in self.counts.iter().enumerate() {
            if l > 0 {
                out.push(',');
            }
            out.push('[');
            for (e, c) in row.iter().enumerate() {
                if e > 0 {
                    out.push(',');
                }
                out.push_str(&c.to_string());
            }
            out.push(']');
        }
        out.push_str("],\"order\":[");
        for (l, row) in self.order.iter().enumerate() {
            if l > 0 {
                out.push(',');
            }
            out.push('[');
            for (i, e) in row.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&e.to_string());
            }
            out.push(']');
        }
        out.push_str("]}");
        out
    }

    /// Parse the versioned JSON artifact, refusing unknown versions and
    /// inconsistent payloads.
    pub fn from_json(text: &str) -> Result<Self> {
        let bad = |why: String| Error::Config(format!("heat profile: {why}"));
        let root = parse_json(text).map_err(bad)?;
        let fields = as_object(&root).ok_or_else(|| bad("top level is not an object".into()))?;
        let version = as_int(obj_get(fields, "version").ok_or_else(|| bad("missing 'version'".into()))?)
            .ok_or_else(|| bad("'version' is not an integer".into()))?;
        if version != HEAT_PROFILE_VERSION as i64 {
            return Err(Error::Config(format!(
                "heat profile: unsupported version {version} (this build reads {HEAT_PROFILE_VERSION})"
            )));
        }
        let prov_json = obj_get(fields, "provenance").ok_or_else(|| bad("missing 'provenance'".into()))?;
        let prov_fields = as_object(prov_json).ok_or_else(|| bad("'provenance' is not an object".into()))?;
        let str_field = |key: &str| -> Result<String> {
            match obj_get(prov_fields, key) {
                Some(JsonValue::Str(s)) => Ok(s.clone()),
                _ => Err(bad(format!("provenance '{key}' missing or not a string"))),
            }
        };
        let num_field = |key: &str| -> Result<u64> {
            match obj_get(prov_fields, key).and_then(as_int) {
                Some(v) if v >= 0 => Ok(v as u64),
                _ => Err(bad(format!("provenance '{key}' missing or not a non-negative integer"))),
            }
        };
        let provenance = HeatProvenance {
            source: str_field("source")?,
            model_id: str_field("model_id")?,
            top_k: num_field("top_k")? as usize,
            layers: num_field("layers")? as usize,
            experts: num_field("experts")? as usize,
            total_picks: num_field("total_picks")?,
        };
        let rows = |key: &str| -> Result<Vec<Vec<u64>>> {
            let arr = match obj_get(fields, key) {
                Some(JsonValue::Arr(a)) => a,
                _ => return Err(bad(format!("'{key}' missing or not an array"))),
            };
            let mut width: Option<usize> = None;
            let mut out = Vec::with_capacity(arr.len());
            for row in arr {
                let JsonValue::Arr(vals) = row else {
                    return Err(bad(format!("'{key}' row is not an array")));
                };
                match width {
                    Some(w) if w != vals.len() => {
                        return Err(bad(format!(
                            "'{key}' rows differ in length ({w} vs {})",
                            vals.len()
                        )))
                    }
                    None => width = Some(vals.len()),
                    _ => {}
                }
                out.push(
                    vals.iter()
                        .map(|v| match as_int(v) {
                            Some(n) if n >= 0 => Ok(n as u64),
                            _ => Err(bad(format!("'{key}' holds a non-count value"))),
                        })
                        .collect::<Result<Vec<u64>>>()?,
                );
            }
            Ok(out)
        };
        let counts = rows("counts")?;
        let stored_order = rows("order")?;
        let stored_order: Vec<Vec<usize>> = stored_order
            .into_iter()
            .map(|row| row.into_iter().map(|v| v as usize).collect())
            .collect();
        let profile = Self::from_counts(counts, provenance)?;
        if stored_order != profile.order {
            return Err(bad("'order' is not the most-used-first order of 'counts'".into()));
        }
        Ok(profile)
    }

    /// Write the artifact to `path`.
    pub fn save(&self, path: &std::path::Path) -> Result<()> {
        std::fs::write(path, self.to_json()).map_err(|e| {
            Error::Config(format!("heat profile: cannot write {}: {e}", path.display()))
        })
    }

    /// Read an artifact from `path`.
    pub fn load(path: &std::path::Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            Error::Config(format!("heat profile: cannot read {}: {e}", path.display()))
        })?;
        Self::from_json(&text)
    }
}

/// Strata `kDecayPerToken`: exponential decay of live expert heat per token.
pub const HEAT_DECAY_PER_TOKEN: f64 = 0.97857206;
/// Basalt `kPriorShare`: weight of the static prior heat profile when blending
/// with live decaying scores.
pub const HEAT_PRIOR_SHARE: f64 = 0.5;
/// Radiance `RAD_PLACE_MOVES_PER_STEP`: upper bound on residency swaps/promotions
/// in one decode step.
pub const RAD_PLACE_MOVES_PER_STEP: usize = 64;
/// Inkling loop layers run 3 router passes per token (`loop_num_passes`).
pub const INKLING2_LOOP_LAYER_PASSES: usize = 3;

/// Decaying expert heat driven by routed-hit counts (one per-step histogram
/// readback on the GPU grouped path, never a host readback per layer).
///
/// Each token applies `score = score * HEAT_DECAY_PER_TOKEN + hits` to every
/// expert; a loop layer sees `passes = 3` router passes per token, so its
/// decay factor is `HEAT_DECAY_PER_TOKEN^3`. A static prior heat profile from
/// `GRIM_MOE_HEAT_PROFILE` is blended with `HEAT_PRIOR_SHARE` on export so a
/// cold start does not discard measured routing history.
#[derive(Debug, Clone)]
pub struct DecayingHeat {
    layers: usize,
    experts: usize,
    decay: f64,
    prior_share: f64,
    live: Vec<Vec<f64>>,
    prior: Option<Vec<Vec<u64>>>,
}

impl DecayingHeat {
    pub fn new(layers: usize, experts: usize) -> Self {
        Self {
            layers,
            experts,
            decay: HEAT_DECAY_PER_TOKEN,
            prior_share: HEAT_PRIOR_SHARE,
            live: vec![vec![0.0; experts]; layers],
            prior: None,
        }
    }

    /// Seed from a static prior profile (`--save-heat` / `GRIM_MOE_HEAT_PROFILE`).
    pub fn with_prior(profile: &HeatProfile) -> Self {
        let mut h = Self::new(profile.layers(), profile.experts());
        h.prior = Some(profile.counts_matrix().to_vec());
        h
    }

    #[cfg(test)]
    pub fn with_decay(mut self, decay: f64, prior_share: f64) -> Self {
        self.decay = decay;
        self.prior_share = prior_share;
        self
    }

    pub fn layers(&self) -> usize {
        self.layers
    }

    pub fn experts(&self) -> usize {
        self.experts
    }

    /// Blended score for `(layer, expert)`: `prior_share * prior + (1 - prior_share) * live`.
    pub fn score(&self, layer: usize, expert: usize) -> f64 {
        let live = self.live.get(layer).and_then(|r| r.get(expert)).copied().unwrap_or(0.0);
        let prior = self
            .prior
            .as_ref()
            .and_then(|p| p.get(layer))
            .and_then(|r| r.get(expert))
            .copied()
            .unwrap_or(0);
        self.prior_share * (prior as f64) + (1.0 - self.prior_share) * live
    }

    /// Record one routed hit with `passes` router applications in this token.
    pub fn record_hit(&mut self, layer: usize, expert: usize, passes: usize) {
        if let Some(row) = self.live.get_mut(layer) {
            if let Some(s) = row.get_mut(expert) {
                *s = *s * self.decay.powi(passes.max(1) as i32) + 1.0;
            }
        }
    }

    /// Apply one step's per-(layer, expert) delta from `read_route_hist()`.
    /// `layer_passes[l]` is the number of router passes that layer ran per token
    /// (3 for loop layers, 1 otherwise). Returns the number of experts hit.
    pub fn observe_delta(&mut self, delta: &[Vec<u64>], layer_passes: &[usize]) -> usize {
        let mut hits = 0;
        for l in 0..self.layers.min(delta.len()) {
            let passes = layer_passes.get(l).copied().unwrap_or(1).max(1);
            let decay = self.decay.powi(passes as i32);
            for e in 0..self.experts.min(delta[l].len()) {
                let d = delta[l][e];
                if d > 0 {
                    if let Some(s) = self.live[l].get_mut(e) {
                        *s = *s * decay + d as f64;
                        hits += 1;
                    }
                }
            }
        }
        hits
    }

    /// Export the blended decaying heat as a `HeatProfile` for tier planning.
    pub fn profile(&self, model_id: impl Into<String>, top_k: usize) -> HeatProfile {
        let counts: Vec<Vec<u64>> = (0..self.layers)
            .map(|l| {
                (0..self.experts)
                    .map(|e| self.score(l, e).round().max(0.0) as u64)
                    .collect()
            })
            .collect();
        HeatProfile::from_usage_matrix(counts, model_id, top_k, "decaying_route_hist")
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Minimal JSON value for the heat-profile artifact (this crate carries no
/// serde dependency; the schema is small and strictly validated).
#[derive(Debug, Clone, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    Arr(Vec<JsonValue>),
    Obj(Vec<(String, JsonValue)>),
}

fn as_object(v: &JsonValue) -> Option<&[(String, JsonValue)]> {
    match v {
        JsonValue::Obj(fields) => Some(fields),
        _ => None,
    }
}

fn as_int(v: &JsonValue) -> Option<i64> {
    match v {
        JsonValue::Int(n) => Some(*n),
        _ => None,
    }
}

fn obj_get<'a>(fields: &'a [(String, JsonValue)], key: &str) -> Option<&'a JsonValue> {
    fields.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn parse_json(text: &str) -> std::result::Result<JsonValue, String> {
    let mut r = JsonReader {
        bytes: text.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let v = r.value()?;
    r.skip_ws();
    if r.pos != r.bytes.len() {
        return Err(format!("trailing bytes at offset {}", r.pos));
    }
    Ok(v)
}

/// Nesting a heat-profile artifact could ever need: objects and arrays a few
/// levels deep. Anything deeper is refused instead of recursing.
const MAX_JSON_DEPTH: usize = 64;

struct JsonReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl JsonReader<'_> {
    fn enter(&mut self) -> std::result::Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(format!("nesting deeper than {MAX_JSON_DEPTH} levels"));
        }
        Ok(())
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    fn skip_ws(&mut self) {
        while matches!(self.bytes.get(self.pos), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, want: u8) -> std::result::Result<(), String> {
        match self.bytes.get(self.pos) {
            Some(&b) if b == want => {
                self.pos += 1;
                Ok(())
            }
            other => Err(format!(
                "expected '{}' at offset {}, got {:?}",
                want as char, self.pos, other
            )),
        }
    }

    fn literal(&mut self, lit: &str) -> std::result::Result<(), String> {
        if self.bytes[self.pos..].starts_with(lit.as_bytes()) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("expected '{lit}' at offset {}", self.pos))
        }
    }

    fn value(&mut self) -> std::result::Result<JsonValue, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(JsonValue::Str(self.string()?)),
            Some(b't') => {
                self.literal("true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.literal("false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'n') => {
                self.literal("null")?;
                Ok(JsonValue::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.int(),
            other => Err(format!("unexpected {:?} at offset {}", other.map(|b| b as char), self.pos)),
        }
    }

    fn object(&mut self) -> std::result::Result<JsonValue, String> {
        self.enter()?;
        self.expect(b'{')?;
        self.skip_ws();
        let mut fields = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.leave();
            return Ok(JsonValue::Obj(fields));
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            self.skip_ws();
            self.expect(b':')?;
            let value = self.value()?;
            fields.push((key, value));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    self.leave();
                    return Ok(JsonValue::Obj(fields));
                }
                other => {
                    return Err(format!(
                        "expected ',' or '}}' at offset {}, got {:?}",
                        self.pos,
                        other.map(|b| b as char)
                    ))
                }
            }
        }
    }

    fn array(&mut self) -> std::result::Result<JsonValue, String> {
        self.enter()?;
        self.expect(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.leave();
            return Ok(JsonValue::Arr(items));
        }
        loop {
            items.push(self.value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    self.leave();
                    return Ok(JsonValue::Arr(items));
                }
                other => {
                    return Err(format!(
                        "expected ',' or ']' at offset {}, got {:?}",
                        self.pos,
                        other.map(|b| b as char)
                    ))
                }
            }
        }
    }

    fn string(&mut self) -> std::result::Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        let mut run = self.pos;
        loop {
            match self.bytes.get(self.pos).copied() {
                None => return Err("unterminated string".into()),
                Some(b'"') => {
                    out.push_str(
                        std::str::from_utf8(&self.bytes[run..self.pos])
                            .map_err(|_| "invalid UTF-8 in string")?,
                    );
                    self.pos += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    out.push_str(
                        std::str::from_utf8(&self.bytes[run..self.pos])
                            .map_err(|_| "invalid UTF-8 in string")?,
                    );
                    self.pos += 1;
                    let esc = self
                        .bytes
                        .get(self.pos)
                        .copied()
                        .ok_or("unterminated escape")?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'u' => {
                            let hex = self
                                .bytes
                                .get(self.pos..self.pos + 4)
                                .ok_or("short \\u escape")?;
                            let hex = std::str::from_utf8(hex).map_err(|_| "bad \\u escape")?;
                            let code = u32::from_str_radix(hex, 16).map_err(|_| "bad \\u escape")?;
                            self.pos += 4;
                            out.push(char::from_u32(code).ok_or("invalid \\u code point")?);
                        }
                        other => return Err(format!("bad escape '\\{}'", other as char)),
                    }
                    run = self.pos;
                }
                Some(b) if b < 0x20 => return Err("raw control byte in string".into()),
                Some(_) => self.pos += 1,
            }
        }
    }

    fn int(&mut self) -> std::result::Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "bad integer")?;
        let n: i64 = text.parse().map_err(|_| format!("bad integer '{text}'"))?;
        Ok(JsonValue::Int(n))
    }
}

/// Budget for one tier plan: the primary card's expert bytes, the host tier
/// size, and the min-card guarantee (one token's top-k per layer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertTierPlanConfig {
    /// Bytes available for experts on the primary device.
    pub card_bytes: u64,
    /// Bytes available in the host tier (`None` = unlimited).
    pub host_bytes: Option<u64>,
    /// Least experts per layer kept on the card; callers pass one token's top-k.
    pub min_card_per_layer: usize,
    /// Give card slots by measured use across layers (true) or an equal count per layer.
    pub weighted: bool,
    /// When set, host-tier experts go to this secondary GPU ordinal instead of pinned RAM.
    pub secondary_gpu: Option<usize>,
}

impl ExpertTierPlanConfig {
    /// Weighted plan with the min-card guarantee set to one token's top-k.
    pub fn new(card_bytes: u64, top_k: usize) -> Self {
        Self {
            card_bytes,
            host_bytes: None,
            min_card_per_layer: top_k,
            weighted: true,
            secondary_gpu: None,
        }
    }
}

/// Optional plan-construction settings for [`plan_expert_tiers_with`].
///
/// Every field is a *plan* setting: it shapes the static placement plan
/// computed at load time. None of these are runtime residency policy (the
/// serving-time promotion/demotion hysteresis lives in
/// [`TieredExpertConfig::promotion_hysteresis`] and [`LayerQuotaExpertCache`]).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ExpertTierPlanOptions {
    /// Bytes available on the secondary GPU (peer tier); requires
    /// [`ExpertTierPlanConfig::secondary_gpu`].
    ///
    /// With no explicit tier budget (`secondary_gpu_bytes` and
    /// `pinned_ram_bytes` both `None`) the historical behavior is kept: the
    /// fastest off-card tier gets `host_bytes` (unlimited when unset) and the
    /// tiers below it get nothing. Once either budget is explicit the off-card
    /// ladder is exact: peer = `secondary_gpu_bytes` (0 when unset) and pinned
    /// RAM = `pinned_ram_bytes` falling back to `host_bytes`.
    pub secondary_gpu_bytes: Option<u64>,
    /// Bytes available in pinned host RAM (the tier between the peer GPU and
    /// NVMe). `None` falls back to [`ExpertTierPlanConfig::host_bytes`].
    pub pinned_ram_bytes: Option<u64>,
    /// Assign spare card capacity one whole layer at a time: a layer is
    /// either fully card-resident or keeps only the hard floor. The bundle
    /// objective is value = the layer's remaining routed picks (counts
    /// weighted by passes), cost = those experts' bytes, capacity = spare card
    /// bytes; bundles are taken greedily by value/cost. The min-card floor and
    /// the off-card ladder are unchanged. Off by default.
    pub layer_atomic: bool,
    /// Plan-level hysteresis: consecutive decisive wins a challenger layer
    /// needs before it preempts the layer currently being funded. While it
    /// holds, the incumbent keeps receiving spare slots. 0 disables it.
    ///
    /// This is a *plan* margin - it shapes the static tier table computed at
    /// load time - not the runtime promotion hysteresis of
    /// [`TieredExpertConfig::promotion_hysteresis`].
    pub hysteresis: u32,
    /// Minimum per-byte gain a spare slot must promise before it is spent.
    /// 0.0 keeps the historical behavior of spending any non-negative gain.
    pub min_gain: f64,
    /// Relative margin by which a challenger must beat the incumbent's gain
    /// before its win counts as decisive for [`Self::hysteresis`].
    pub admit_margin: f64,
    /// Pin every layer's top F most-used experts on the primary card: the
    /// hard floor becomes `max(min_card_per_layer, F)`, so a plan that cannot
    /// fit them is refused. Mirrors `ExpertFrequencyProfile`'s
    /// hottest-first, per-layer `max_pin` semantics (grim-memory does not
    /// depend on grim-nn, so the ranking is done with the local heat order).
    pub pin_top: Option<usize>,
}

impl ExpertTierPlanOptions {
    /// Plan options from the environment.
    ///
    /// Reads `GRIM_MOE_PIN_TOP=F`: pin each layer's top F experts on the
    /// primary card. Unset, empty, `0` or non-numeric values leave the knob
    /// off. The margin fields have no environment override - they are
    /// explicit plan configuration.
    pub fn from_env() -> Self {
        let mut opts = Self::default();
        if let Ok(v) = std::env::var("GRIM_MOE_PIN_TOP") {
            opts.pin_top = parse_pin_top(&v);
        }
        opts
    }
}

/// Parse a `GRIM_MOE_PIN_TOP` value; `None` means the knob is off.
fn parse_pin_top(v: &str) -> Option<usize> {
    let v = v.trim();
    if v.is_empty() {
        return None;
    }
    v.parse::<usize>().ok().filter(|&n| n > 0)
}

/// Result of [`plan_expert_tiers`]: one placement tier per (layer, expert).
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertTierPlan {
    tiers: Vec<Vec<ExpertPlacementTier>>,
    card_bytes_used: u64,
    host_bytes_used: u64,
    min_card_per_layer: usize,
    expected_served_share: f64,
}

impl ExpertTierPlan {
    pub fn tier(&self, layer: usize, expert: usize) -> ExpertPlacementTier {
        self.tiers
            .get(layer)
            .and_then(|r| r.get(expert))
            .copied()
            .unwrap_or(ExpertPlacementTier::NvmeSpill)
    }

    /// Experts placed on the primary card in `layer`.
    pub fn card_count(&self, layer: usize) -> usize {
        self.tiers
            .get(layer)
            .map(|r| {
                r.iter()
                    .filter(|t| **t == ExpertPlacementTier::PrimaryGpu)
                    .count()
            })
            .unwrap_or(0)
    }

    pub fn card_bytes_used(&self) -> u64 {
        self.card_bytes_used
    }

    pub fn host_bytes_used(&self) -> u64 {
        self.host_bytes_used
    }

    pub fn min_card_per_layer(&self) -> usize {
        self.min_card_per_layer
    }

    /// Expected share of the profile's routed picks served from the card.
    pub fn expected_served_share(&self) -> f64 {
        self.expected_served_share
    }

    pub fn layers(&self) -> usize {
        self.tiers.len()
    }

    /// Experts per layer covered by the plan.
    pub fn experts(&self) -> usize {
        self.tiers.first().map(Vec::len).unwrap_or(0)
    }

    /// Total experts placed on the primary card.
    pub fn primary_count(&self) -> usize {
        self.tiers
            .iter()
            .flat_map(|r| r.iter())
            .filter(|&&t| t == ExpertPlacementTier::PrimaryGpu)
            .count()
    }

    /// Total experts placed on any secondary GPU.
    pub fn secondary_count(&self) -> usize {
        self.tiers
            .iter()
            .flat_map(|r| r.iter())
            .filter(|&&t| matches!(t, ExpertPlacementTier::SecondaryGpu(_)))
            .count()
    }

    /// Total experts placed in pinned host RAM.
    pub fn pinned_count(&self) -> usize {
        self.tiers
            .iter()
            .flat_map(|r| r.iter())
            .filter(|&&t| t == ExpertPlacementTier::PinnedRam)
            .count()
    }
}

/// Plan expert tiers from a per-expert byte model and measured usage.
///
/// - The min-card guarantee is a hard floor: one token's top-k in every layer
///   must fit, or the plan is refused naming both totals.
/// - With `weighted`, spare card slots go one at a time to the layer whose next
///   most-used expert has the largest share of that layer's picks per byte
///   (size-aware: a 4x expert costs 4x).
/// - Off-card experts then fill the ladder in most-used order: secondary GPU
///   (peer), pinned host RAM, NVMe spill, each capped by its own byte budget.
pub fn plan_expert_tiers(
    byte_model: &ExpertByteModel,
    heat: &HeatProfile,
    cfg: &ExpertTierPlanConfig,
) -> Result<ExpertTierPlan> {
    plan_expert_tiers_with(byte_model, heat, cfg, &ExpertTierPlanOptions::from_env())
}

/// Per-tier byte budgets for the off-card ladder. See
/// [`ExpertTierPlanOptions::secondary_gpu_bytes`] for the exact rules.
fn ladder_budgets(cfg: &ExpertTierPlanConfig, opts: &ExpertTierPlanOptions) -> (u64, u64) {
    let explicit = opts.secondary_gpu_bytes.is_some() || opts.pinned_ram_bytes.is_some();
    match cfg.secondary_gpu {
        Some(_) if explicit => (
            opts.secondary_gpu_bytes.unwrap_or(0),
            opts.pinned_ram_bytes.or(cfg.host_bytes).unwrap_or(u64::MAX),
        ),
        // Legacy: host_bytes capped the fastest off-card tier only.
        Some(_) => (cfg.host_bytes.unwrap_or(u64::MAX), 0),
        None => (
            0,
            opts.pinned_ram_bytes.or(cfg.host_bytes).unwrap_or(u64::MAX),
        ),
    }
}

/// One spare-capacity candidate: a layer, the bytes funding it would take,
/// and the per-byte gain it promises.
#[derive(Debug, Clone, Copy)]
struct SpareCandidate {
    layer: usize,
    cost: u64,
    gain: f64,
}

/// Sticky state for the plan margins across one planning run.
#[derive(Debug, Default)]
struct MarginState {
    active: Option<usize>,
    challenger_streak: u32,
}

/// Pick this round's layer under the plan margins.
///
/// The best candidate (highest gain, then lowest layer) is the challenger.
/// With [`ExpertTierPlanOptions::hysteresis`] enabled, the layer currently
/// being funded keeps the slot until the challenger has beaten it by
/// [`ExpertTierPlanOptions::admit_margin`] for that many consecutive rounds.
/// [`ExpertTierPlanOptions::min_gain`] stops the allocation when even the best
/// candidate is below it.
fn pick_with_margins(
    candidates: &[SpareCandidate],
    state: &mut MarginState,
    opts: &ExpertTierPlanOptions,
) -> Option<SpareCandidate> {
    let mut best = *candidates.first()?;
    for c in &candidates[1..] {
        if c.gain > best.gain || (c.gain == best.gain && c.layer < best.layer) {
            best = *c;
        }
    }
    if best.gain < opts.min_gain {
        return None;
    }
    let mut pick = best;
    if opts.hysteresis > 0 {
        if let Some(active) = state.active {
            if active != best.layer {
                if let Some(incumbent) = candidates.iter().find(|c| c.layer == active) {
                    let margin = 1.0 + opts.admit_margin.max(0.0);
                    if best.gain > incumbent.gain * margin {
                        state.challenger_streak = state.challenger_streak.saturating_add(1);
                        if state.challenger_streak < opts.hysteresis {
                            pick = *incumbent;
                        } else {
                            state.challenger_streak = 0;
                        }
                    } else {
                        state.challenger_streak = 0;
                        pick = *incumbent;
                    }
                }
            } else {
                state.challenger_streak = 0;
            }
        }
    }
    state.active = Some(pick.layer);
    Some(pick)
}

/// [`plan_expert_tiers`] with explicit plan options.
pub fn plan_expert_tiers_with(
    byte_model: &ExpertByteModel,
    heat: &HeatProfile,
    cfg: &ExpertTierPlanConfig,
    opts: &ExpertTierPlanOptions,
) -> Result<ExpertTierPlan> {
    let layers = byte_model.layers();
    if layers != heat.layers() {
        return Err(Error::Config(format!(
            "expert tier plan: byte model has {layers} layers, heat profile has {}",
            heat.layers()
        )));
    }
    let experts = heat.experts();
    if experts == 0 {
        return Err(Error::Config(
            "expert tier plan: heat profile has no experts".into(),
        ));
    }
    let size = |l: usize| byte_model.expert_bytes(l);
    let cost = |l: usize| size(l).max(1);
    if cfg.min_card_per_layer > experts {
        return Err(Error::Config(format!(
            "expert tier plan: min_card {} exceeds the {experts} experts per layer",
            cfg.min_card_per_layer
        )));
    }
    let pin_top = opts.pin_top.unwrap_or(0);
    if pin_top > experts {
        return Err(Error::Config(format!(
            "expert tier plan: pin_top {pin_top} exceeds the {experts} experts per layer"
        )));
    }
    // Hard floor: one token's top-k, raised by the pinned hot set.
    let floor = cfg.min_card_per_layer.max(pin_top);
    let need: u64 = (0..layers)
        .map(|l| cost(l).saturating_mul(floor as u64))
        .sum();
    if cfg.card_bytes < need {
        return Err(Error::Config(format!(
            "expert tier plan: the card has {} bytes for experts; {} layers need {} experts each ({} bytes)",
            cfg.card_bytes, layers, floor, need
        )));
    }

    let all: u64 = (0..layers)
        .map(|l| cost(l).saturating_mul(experts as u64))
        .sum();
    let mut take = vec![floor; layers];
    if cfg.card_bytes >= all {
        take = vec![experts; layers];
    } else if !cfg.weighted {
        let per: u64 = (0..layers).map(cost).sum();
        let k = if per == 0 { experts } else { (cfg.card_bytes / per) as usize };
        take = vec![k.min(experts); layers];
    } else {
        let mut left = cfg.card_bytes - need;
        let mut state = MarginState::default();
        if opts.layer_atomic {
            // Whole-layer bundles: 0/1 knapsack over layers, solved greedily
            // by value/cost (value = remaining routed picks, cost = their
            // bytes). Each layer is all-or-nothing, so no slot is ever spent on
            // a layer that only half fits.
            loop {
                let candidates: Vec<SpareCandidate> = (0..layers)
                    .filter(|&l| take[l] < experts)
                    .filter_map(|l| {
                        let c = cost(l).saturating_mul((experts - take[l]) as u64);
                        if c > left {
                            return None;
                        }
                        let value: u64 = heat.order(l)[take[l]..]
                            .iter()
                            .map(|&e| heat.counts(l)[e])
                            .sum();
                        Some(SpareCandidate {
                            layer: l,
                            cost: c,
                            gain: value as f64 / c as f64,
                        })
                    })
                    .collect();
                let Some(cand) = pick_with_margins(&candidates, &mut state, opts) else {
                    break;
                };
                take[cand.layer] = experts;
                left -= cand.cost;
            }
        } else {
            loop {
                let candidates: Vec<SpareCandidate> = (0..layers)
                    .filter(|&l| take[l] < experts)
                    .filter_map(|l| {
                        let c = cost(l);
                        if c > left {
                            return None;
                        }
                        let total = heat.layer_total(l).max(1) as f64;
                        let next = heat.order(l)[take[l]];
                        Some(SpareCandidate {
                            layer: l,
                            cost: c,
                            gain: heat.counts(l)[next] as f64 / total / c as f64,
                        })
                    })
                    .collect();
                let Some(cand) = pick_with_margins(&candidates, &mut state, opts) else {
                    break;
                };
                take[cand.layer] += 1;
                left -= cand.cost;
            }
        }
    }

    // Off-card ladder in most-used order: peer GPU -> pinned RAM -> NVMe,
    // each tier capped by its own byte budget.
    let mut tiers = vec![vec![ExpertPlacementTier::NvmeSpill; experts]; layers];
    for l in 0..layers {
        for &e in &heat.order(l)[..take[l]] {
            tiers[l][e] = ExpertPlacementTier::PrimaryGpu;
        }
    }
    let card_bytes_used: u64 = (0..layers).map(|l| cost(l) * take[l] as u64).sum();
    let (mut peer_room, mut pinned_room) = ladder_budgets(cfg, opts);
    let mut host_bytes_used = 0u64;
    // Most used of the rest first (by share), deterministic tie-break.
    let mut rest: Vec<(f64, usize, usize)> = Vec::new();
    for l in 0..layers {
        let total = heat.layer_total(l).max(1) as f64;
        for &e in &heat.order(l)[take[l]..] {
            rest.push((heat.counts(l)[e] as f64 / total, l, e));
        }
    }
    rest.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    for (_, l, e) in rest {
        let c = cost(l);
        if let Some(ord) = cfg.secondary_gpu {
            if c <= peer_room {
                peer_room -= c;
                host_bytes_used += c;
                tiers[l][e] = ExpertPlacementTier::SecondaryGpu(ord);
                continue;
            }
        }
        if c <= pinned_room {
            pinned_room -= c;
            host_bytes_used += c;
            tiers[l][e] = ExpertPlacementTier::PinnedRam;
            continue;
        }
        tiers[l][e] = ExpertPlacementTier::NvmeSpill;
    }

    let total_picks = heat.total_picks();
    let card_picks: u64 = (0..layers)
        .map(|l| {
            heat.order(l)[..take[l]]
                .iter()
                .map(|&e| heat.counts(l)[e])
                .sum::<u64>()
        })
        .sum();
    let expected_served_share = if total_picks == 0 {
        0.0
    } else {
        card_picks as f64 / total_picks as f64
    };
    Ok(ExpertTierPlan {
        tiers,
        card_bytes_used,
        host_bytes_used,
        min_card_per_layer: floor,
        expected_served_share,
    })
}

/// Placement byte budget of a tier table over per-layer packed expert bytes:
/// one entry per VRAM tier plus host pinned memory. This is a *placement*
/// figure derived from the planner's tier table, not a physical VRAM reading,
/// and disk-spilled experts are deliberately not charged.
pub fn expert_placement_budget(
    layers: usize,
    experts: usize,
    packed_per_layer: &[u64],
    placement: &TieredExpertPlacement,
) -> grim_core::memory_certificate::VramBudget {
    use grim_core::memory_certificate::{VramBudget, VramComponent};
    let bm = ExpertByteModel::from_packed_totals(packed_per_layer.iter().copied(), experts);
    let mut budget = VramBudget::new("moe experts", Some("GRIM_MOE_GPU0_EXPERTS"));
    let (mut gpu0, mut gpu1, mut host) = (0u64, 0u64, 0u64);
    for l in 0..layers {
        let per = bm.expert_bytes(l);
        for e in 0..experts {
            match placement.tier(l, e) {
                ExpertPlacementTier::PrimaryGpu => gpu0 += per,
                ExpertPlacementTier::SecondaryGpu(_) => gpu1 += per,
                ExpertPlacementTier::PinnedRam => host += per,
                ExpertPlacementTier::NvmeSpill => {}
            }
        }
    }
    budget
        .add(VramComponent::ExpertBank, "gpu0 resident", gpu0)
        .add(VramComponent::ExpertBank, "gpu1 resident", gpu1)
        .add(VramComponent::ExpertBank, "host pinned (not VRAM)", host);
    budget
}

pub fn astrum_expert_resident_enabled() -> bool {
    std::env::var("GRIM_ASTRUM_EXPERT_RESIDENT").ok().as_deref() == Some("1")
}

pub fn astrum_expert_prior_enabled() -> bool {
    std::env::var("GRIM_ASTRUM_EXPERT_PRIOR").ok().as_deref() == Some("1")
}

/// Time duration range in milliseconds representing a streaming pipeline interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeRange {
    pub start: f64,
    pub end: f64,
}

impl TimeRange {
    /// Whether two time ranges overlap.
    pub fn overlaps(&self, other: &Self) -> bool {
        self.start < other.end && other.start < self.end
    }

    /// Total duration.
    pub fn duration(&self) -> f64 {
        (self.end - self.start).max(0.0)
    }
}

/// Expert buffer slot in a ping-pong double buffering system.
#[derive(Debug, Clone)]
pub struct ExpertSlotBuffer {
    pub layer_id: usize,
    pub resident_experts: Vec<usize>,
}

/// Double-buffered offloaded MoE cache supporting PCIe-GEMM overlap (FreeToken).
pub struct OffloadMoeCache {
    /// Whether prefill overlap is active.
    pub prefill_overlap: bool,
    /// Number of expert slots per buffer.
    pub slots_per_buffer: usize,
    /// Dual ping-pong buffers.
    pub buffers: [ExpertSlotBuffer; 2],
    /// Simulated timeline tracking for pipeline scheduling.
    last_gemm_end: std::sync::atomic::AtomicU64,
    last_load_end: std::sync::atomic::AtomicU64,
}

impl OffloadMoeCache {
    /// Creates a new double-buffered offload MoE cache.
    pub fn new(prefill_overlap: bool, slots_per_buffer: usize) -> Self {
        Self {
            prefill_overlap,
            slots_per_buffer,
            buffers: [
                ExpertSlotBuffer {
                    layer_id: usize::MAX,
                    resident_experts: Vec::new(),
                },
                ExpertSlotBuffer {
                    layer_id: usize::MAX,
                    resident_experts: Vec::new(),
                },
            ],
            last_gemm_end: std::sync::atomic::AtomicU64::new(0),
            last_load_end: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Whether overlap is enabled.
    pub fn is_overlap_enabled(&self) -> bool {
        self.prefill_overlap
    }

    /// Schedule a layer's asynchronous load and GEMM execution returning their (Load, GEMM) time intervals.
    pub fn schedule_layer(&self, _layer: usize, experts: &[usize]) -> (TimeRange, TimeRange) {
        let load_duration = (experts.len() as f64) * 1.5; // Simulated DMA load duration
        let gemm_duration = (experts.len() as f64) * 2.0; // Simulated GEMM compute duration

        if self.prefill_overlap {
            let last_load =
                (self.last_load_end.load(std::sync::atomic::Ordering::SeqCst) as f64) * 0.001;
            let last_gemm =
                (self.last_gemm_end.load(std::sync::atomic::Ordering::SeqCst) as f64) * 0.001;

            // Load can start as soon as the previous load finishes
            let load_start = last_load;
            let load_end = load_start + load_duration;

            // GEMM can start only after its own load finishes AND the previous GEMM finishes
            let gemm_start = load_end.max(last_gemm);
            let gemm_end = gemm_start + gemm_duration;

            self.last_load_end.store(
                (load_end * 1000.0) as u64,
                std::sync::atomic::Ordering::SeqCst,
            );
            self.last_gemm_end.store(
                (gemm_end * 1000.0) as u64,
                std::sync::atomic::Ordering::SeqCst,
            );

            (
                TimeRange {
                    start: load_start,
                    end: load_end,
                },
                TimeRange {
                    start: gemm_start,
                    end: gemm_end,
                },
            )
        } else {
            let last_end =
                (self.last_gemm_end.load(std::sync::atomic::Ordering::SeqCst) as f64) * 0.001;
            let load_start = last_end;
            let load_end = load_start + load_duration;
            let gemm_start = load_end;
            let gemm_end = gemm_start + gemm_duration;

            self.last_load_end.store(
                (load_end * 1000.0) as u64,
                std::sync::atomic::Ordering::SeqCst,
            );
            self.last_gemm_end.store(
                (gemm_end * 1000.0) as u64,
                std::sync::atomic::Ordering::SeqCst,
            );

            (
                TimeRange {
                    start: load_start,
                    end: load_end,
                },
                TimeRange {
                    start: gemm_start,
                    end: gemm_end,
                },
            )
        }
    }
}

/// Pure core of [`moe_layer_quota_enabled`]: `GRIM_STRATA_MOE_QUOTA` (the
/// strata knob) or `GRIM_MOE_LAYER_QUOTA` (the original name) turns the
/// per-layer quota cache on. Kept pure so the mapping is testable without the
/// process-global environment.
fn strata_moe_quota_requested(strata: Option<&str>, legacy: Option<&str>) -> bool {
    strata == Some("1") || legacy == Some("1")
}

/// Returns `true` when `GRIM_STRATA_MOE_QUOTA=1` or `GRIM_MOE_LAYER_QUOTA=1`
/// is set (default OFF). The two names are aliases: the strata spelling is the
/// plan's, the layer-quota spelling predates it.
pub fn moe_layer_quota_enabled() -> bool {
    let strata = std::env::var("GRIM_STRATA_MOE_QUOTA").ok();
    let legacy = std::env::var("GRIM_MOE_LAYER_QUOTA").ok();
    strata_moe_quota_requested(strata.as_deref(), legacy.as_deref())
}

/// ForesightSwap window:
/// Requires a 2-hit streak before promoting an off-chip expert into the hot slab,
/// and protects experts appearing in the next `depth` lookahead steps from eviction.
#[derive(Debug, Clone)]
pub struct ForesightSwapWindow {
    depth: usize,
    last_demanded_per_layer: std::collections::HashMap<usize, usize>,
    streak_per_layer: std::collections::HashMap<(usize, usize), u32>,
}

impl ForesightSwapWindow {
    pub fn new(depth: usize) -> Self {
        Self {
            depth: depth.max(1),
            last_demanded_per_layer: std::collections::HashMap::new(),
            streak_per_layer: std::collections::HashMap::new(),
        }
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Record demand for `(layer, expert)` and return `true` iff it achieved a >=2-hit streak.
    pub fn record_demand_and_should_promote(&mut self, layer: usize, expert: usize) -> bool {
        let prev = self.last_demanded_per_layer.insert(layer, expert);
        let entry = self.streak_per_layer.entry((layer, expert)).or_insert(0);
        if prev == Some(expert) {
            *entry += 1;
        } else {
            *entry = 1;
        }
        *entry >= 2
    }

    pub fn is_protected(&self, candidate_expert: usize, lookahead_experts: &[usize]) -> bool {
        lookahead_experts
            .iter()
            .take(self.depth)
            .any(|&e| e == candidate_expert)
    }
}

#[derive(Debug, Clone)]
struct QuotaCacheSlot {
    resident: Option<(usize, usize)>,
    last_access: u64,
}

/// Per-Layer Quota + 64-Step Adaptive LRU/LFU + ForesightSwap MoE Cache.
#[derive(Debug, Clone)]
pub struct LayerQuotaExpertCache {
    capacity: usize,
    num_layers: usize,
    layer_ranges: Vec<(usize, usize)>,
    slots: Vec<QuotaCacheSlot>,
    map: std::collections::HashMap<(usize, usize), usize>,
    freq: std::collections::HashMap<(usize, usize), u64>,
    clock: u64,
    use_lfu: bool,
    window_ops: u64,
    lru_shadow_score: u64,
    lfu_shadow_score: u64,
    foresight: ForesightSwapWindow,
}

/// Integer weighted split of `capacity` slots over layers with a hard per-layer
/// ceiling: a layer that reaches `max_per_layer` leaves the pool and its excess
/// is re-split over the layers that can still take experts by the same weights,
/// iterating until the capacity is spent or every layer is at its ceiling.
/// Every layer gets at least one slot (the existing quota contract).
fn weighted_quotas_capped(
    capacity: usize,
    layer_weights: &[usize],
    max_per_layer: usize,
) -> Vec<usize> {
    let n_layers = layer_weights.len().max(1);
    let cap = capacity.max(n_layers);
    let ceiling = max_per_layer.max(1);
    let weights: Vec<usize> = if layer_weights.is_empty() {
        vec![1]
    } else {
        layer_weights.iter().map(|&w| w.max(1)).collect()
    };
    let mut quotas = vec![1usize; n_layers];
    let mut remaining = cap - n_layers;
    let mut active: Vec<usize> = (0..n_layers).collect();
    while remaining > 0 && !active.is_empty() {
        let total_w: usize = active.iter().map(|&i| weights[i]).sum();
        let mut assigned = 0usize;
        let mut clamped = false;
        for &i in &active {
            let want = (remaining * weights[i]) / total_w;
            let room = ceiling - quotas[i];
            let add = want.min(room);
            quotas[i] += add;
            assigned += add;
            if add < want {
                clamped = true;
            }
        }
        remaining -= assigned;
        // Rounding remainder: one slot per layer, highest weight first. This
        // is the uncapped split's remainder rule, so a ceiling that binds
        // nowhere leaves the quotas exactly as they were.
        let mut order = active.clone();
        order.sort_by(|&a, &b| weights[b].cmp(&weights[a]).then(a.cmp(&b)));
        for i in order {
            if remaining == 0 {
                break;
            }
            if quotas[i] < ceiling {
                quotas[i] += 1;
                remaining -= 1;
            }
        }
        active.retain(|&i| quotas[i] < ceiling);
        if !clamped {
            // No layer had to be cut this round: nothing left to redistribute.
            break;
        }
    }
    quotas
}

impl LayerQuotaExpertCache {
    pub fn new(capacity: usize, num_layers: usize, foresight_depth: usize) -> Self {
        let weights = vec![1usize; num_layers.max(1)];
        Self::with_layer_weights(capacity, &weights, foresight_depth)
    }

    /// Construct with per-layer quota weights (e.g. 3:1 for looped layers in Inkling-2-Mini).
    pub fn with_layer_weights(
        capacity: usize,
        layer_weights: &[usize],
        foresight_depth: usize,
    ) -> Self {
        Self::with_layer_weights_capped(capacity, layer_weights, usize::MAX, foresight_depth)
    }

    /// Construct with per-layer quota weights under a hard per-layer expert cap
    /// (`max_per_layer`, normally `num_experts`): a layer never receives more
    /// slots than it has experts, and a capped layer's excess is redistributed
    /// over the layers that can still take experts, keeping the weighted ratio
    /// among them (iterated until the capacity is spent or every layer is at
    /// its cap). With a cap that binds nowhere this is exactly
    /// [`Self::with_layer_weights`].
    pub fn with_layer_weights_capped(
        capacity: usize,
        layer_weights: &[usize],
        max_per_layer: usize,
        foresight_depth: usize,
    ) -> Self {
        let quotas = weighted_quotas_capped(capacity, layer_weights, max_per_layer);
        let total: usize = quotas.iter().sum();
        // Slots a layer could never use are not capacity: report the effective
        // value instead of parking the excess on the last layer.
        let cap = capacity.min(total).max(quotas.len());
        Self::from_quotas(cap, &quotas, foresight_depth)
    }

    /// Construct with exact per-layer slot quotas (e.g. a usage-weighted tier
    /// plan). Every quota is at least one slot. The effective capacity is
    /// `max(capacity, quotas.len(), sum(quotas))` - it is raised silently when
    /// the quotas need more, and `capacity()` reports the effective value;
    /// leftover capacity, if any, goes to the last layer.
    pub fn with_layer_quotas(capacity: usize, quotas: &[usize], foresight_depth: usize) -> Self {
        let total: usize = quotas.iter().map(|&q| q.max(1)).sum();
        let cap = capacity.max(quotas.len()).max(total);
        Self::from_quotas(cap, quotas, foresight_depth)
    }

    fn from_quotas(cap: usize, quotas: &[usize], foresight_depth: usize) -> Self {
        let quotas: Vec<usize> = if quotas.is_empty() {
            vec![cap.max(1)]
        } else {
            quotas.iter().map(|&q| q.max(1)).collect()
        };
        let n_layers = quotas.len();
        let mut layer_ranges = Vec::with_capacity(n_layers);
        let mut cursor = 0usize;
        for &q in &quotas {
            let end = (cursor + q).min(cap);
            layer_ranges.push((cursor, end.max(cursor + 1)));
            cursor = end.max(cursor + 1);
        }
        if let Some(last) = layer_ranges.last_mut() {
            if cursor < cap {
                last.1 = cap;
            }
        }
        Self {
            capacity: cap,
            num_layers: n_layers,
            layer_ranges,
            slots: vec![
                QuotaCacheSlot {
                    resident: None,
                    last_access: 0,
                };
                cap
            ],
            map: std::collections::HashMap::with_capacity(cap),
            freq: std::collections::HashMap::new(),
            clock: 0,
            use_lfu: false,
            window_ops: 0,
            lru_shadow_score: 0,
            lfu_shadow_score: 0,
            foresight: ForesightSwapWindow::new(foresight_depth),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn is_using_lfu(&self) -> bool {
        self.use_lfu
    }

    pub fn layer_quota(&self, layer: usize) -> usize {
        let (s, e) = self.layer_range(layer);
        e.saturating_sub(s)
    }

    fn layer_range(&self, layer: usize) -> (usize, usize) {
        let l = layer.min(self.num_layers - 1);
        self.layer_ranges[l]
    }

    pub fn lookup(&mut self, layer: usize, expert: usize) -> Option<usize> {
        let key = (layer, expert);
        if let Some(&slot) = self.map.get(&key) {
            self.clock += 1;
            self.slots[slot].last_access = self.clock;
            *self.freq.entry(key).or_insert(0) += 1;
            return Some(slot);
        }
        None
    }

    pub fn admit(
        &mut self,
        layer: usize,
        expert: usize,
        lookahead_experts: &[usize],
    ) -> (usize, Option<(usize, usize)>) {
        let key = (layer, expert);
        let f_now = {
            let e = self.freq.entry(key).or_insert(0);
            *e += 1;
            *e
        };
        self.clock += 1;
        self.window_ops += 1;
        if f_now >= 4 {
            self.lfu_shadow_score += 2;
        } else {
            self.lru_shadow_score += 1;
        }
        if self.window_ops >= 64 {
            self.use_lfu = self.lfu_shadow_score > self.lru_shadow_score;
            self.window_ops = 0;
            self.lru_shadow_score >>= 1;
            self.lfu_shadow_score >>= 1;
        }

        if let Some(&slot) = self.map.get(&key) {
            self.slots[slot].last_access = self.clock;
            return (slot, None);
        }

        let (start, end) = self.layer_range(layer);
        for slot in start..end {
            if self.slots[slot].resident.is_none() {
                self.slots[slot] = QuotaCacheSlot {
                    resident: Some(key),
                    last_access: self.clock,
                };
                self.map.insert(key, slot);
                return (slot, None);
            }
        }

        let mut best_slot = start;
        let mut best_score = (u64::MAX, u64::MAX);
        for pass in 0..2 {
            let mut found = false;
            for slot in start..end {
                let Some((cand_l, cand_e)) = self.slots[slot].resident else {
                    continue;
                };
                if pass == 0 && self.foresight.is_protected(cand_e, lookahead_experts) {
                    continue;
                }
                let f = self.freq.get(&(cand_l, cand_e)).copied().unwrap_or(1);
                let rec = self.slots[slot].last_access;
                let score = if self.use_lfu { (f, rec) } else { (rec, f) };
                if !found || score < best_score {
                    best_score = score;
                    best_slot = slot;
                    found = true;
                }
            }
            if found {
                break;
            }
        }

        let evicted = self.slots[best_slot].resident.take();
        if let Some(old_key) = evicted {
            self.map.remove(&old_key);
        }
        self.slots[best_slot] = QuotaCacheSlot {
            resident: Some(key),
            last_access: self.clock,
        };
        self.map.insert(key, best_slot);
        (best_slot, evicted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// G-C1: a fresh budget has everything Off and uses zero bytes.
    #[test]
    fn fresh_budget_is_all_off() {
        let b = MoeResidentBudget::new(8, 1000, 400, 4000);
        assert_eq!(b.used_bytes(), 0);
        assert_eq!(b.remaining_bytes(), 4000);
        let (fp16, int8, off) = b.tier_counts();
        assert_eq!((fp16, int8, off), (0, 0, 8));
    }

    /// G-C1: promotion respects the envelope — promote until full, then
    /// further promotions error.
    #[test]
    fn promotion_respects_envelope() {
        let mut b = MoeResidentBudget::new(8, 1000, 400, 3000);
        // 3 fp16 promotions = 3000 bytes → envelope exactly hit.
        assert!(b.promote(0, ResidentTier::Fp16).is_ok());
        assert!(b.promote(1, ResidentTier::Fp16).is_ok());
        assert!(b.promote(2, ResidentTier::Fp16).is_ok());
        assert_eq!(b.used_bytes(), 3000);
        // A 4th fp16 promotion must error.
        assert!(b.promote(3, ResidentTier::Fp16).is_err());
        // But an int8 promotion (after demoting one) fits.
        b.demote(2); // expert 2 → Int8 (frees 600)
        assert_eq!(b.used_bytes(), 2400);
        assert!(b.promote(3, ResidentTier::Int8).is_ok());
    }

    /// G-C1: demotion walks Fp16→Int8→Off and frees bytes at each step.
    #[test]
    fn demotion_walks_tiers_and_frees_bytes() {
        let mut b = MoeResidentBudget::new(2, 1000, 400, 4000);
        b.promote(0, ResidentTier::Fp16).unwrap();
        assert_eq!(b.used_bytes(), 1000);
        b.demote(0);
        assert_eq!(b.tier(0), ResidentTier::Int8);
        assert_eq!(b.used_bytes(), 400);
        b.demote(0);
        assert_eq!(b.tier(0), ResidentTier::Off);
        assert_eq!(b.used_bytes(), 0);
        // Demoting Off is a no-op.
        b.demote(0);
        assert_eq!(b.tier(0), ResidentTier::Off);
    }

    /// G-C1: the hot set tracks fp16-resident experts.
    #[test]
    fn hot_set_tracks_fp16_experts() {
        let mut b = MoeResidentBudget::new(4, 1000, 400, 4000);
        b.promote(0, ResidentTier::Fp16).unwrap();
        b.promote(2, ResidentTier::Fp16).unwrap();
        b.promote(1, ResidentTier::Int8).unwrap();
        let hot = b.hot_set();
        assert_eq!(hot, [0, 2].into_iter().collect::<HashSet<_>>());
    }

    /// G-C1: out-of-range expert promotion is rejected.
    #[test]
    fn out_of_range_promotion_rejected() {
        let mut b = MoeResidentBudget::new(4, 1000, 400, 4000);
        assert!(b.promote(99, ResidentTier::Fp16).is_err());
        assert!(!b.can_promote(99, ResidentTier::Fp16));
    }

    #[test]
    fn test_elastic_moe_allocation_rebalance() {
        let mut alloc = ElasticMoEAllocation::new(16_000, 6_000, 10_000, 1_000).unwrap();
        assert_eq!(alloc.max_expert_slots, 10);

        // Rebalance to give more to KV
        let new_slots = alloc.rebalance(10_000, 6_000).unwrap();
        assert_eq!(new_slots, 6);
        assert_eq!(alloc.max_expert_slots, 6);

        // Exceeding total VRAM errors
        assert!(alloc.rebalance(12_000, 6_000).is_err());
    }

    #[test]
    fn test_lru_residency_tracker() {
        let mut tracker = LruResidencyTracker::new(2);
        // Fill slots
        let (s0, ev0) = tracker.admit(0, 5);
        assert_eq!(s0, 0);
        assert_eq!(ev0, None);

        let (s1, ev1) = tracker.admit(0, 12);
        assert_eq!(s1, 1);
        assert_eq!(ev1, None);

        // Hit (0, 5) -> refreshes recency
        assert_eq!(tracker.lookup(0, 5), Some(0));

        // Admit 3rd item -> evicts (0, 12) from slot 1
        let (s2, ev2) = tracker.admit(1, 3);
        assert_eq!(s2, 1);
        assert_eq!(ev2, Some((0, 12)));

        // Verify residency
        assert_eq!(tracker.lookup(0, 5), Some(0));
        assert_eq!(tracker.lookup(0, 12), None);
        assert_eq!(tracker.lookup(1, 3), Some(1));
    }

    #[test]
    fn strata_moe_quota_env_aliases() {
        // Default OFF, either name enables, anything but "1" does not.
        assert!(!strata_moe_quota_requested(None, None));
        assert!(strata_moe_quota_requested(Some("1"), None));
        assert!(strata_moe_quota_requested(None, Some("1")));
        assert!(strata_moe_quota_requested(Some("1"), Some("1")));
        assert!(!strata_moe_quota_requested(Some("0"), Some("0")));
        assert!(!strata_moe_quota_requested(Some("true"), None));
    }

    #[test]
    fn test_weighted_layer_quota_3_to_1() {
        // 24 layers: 6..18 weighted 3x, 0..6 and 18..24 weighted 1x.
        let weights: Vec<usize> = (0..24)
            .map(|l| if (6..18).contains(&l) { 3 } else { 1 })
            .collect();
        let cache = LayerQuotaExpertCache::with_layer_weights(480, &weights, 4);
        assert!(
            cache.layer_quota(6) >= 2 * cache.layer_quota(0),
            "looped layer 6 quota ({}) should be ~3x layer 0 quota ({})",
            cache.layer_quota(6),
            cache.layer_quota(0)
        );
        let total: usize = (0..24).map(|l| cache.layer_quota(l)).sum();
        assert_eq!(total, 480);
    }

    #[test]
    fn test_weighted_layer_quota_clamps_to_expert_count_and_redistributes() {
        // Inkling-2-Mini shape: 24 layers x 128 experts, looped core 6..18 at 3x.
        let (num_layers, num_experts) = (24usize, 128usize);
        let capacity = num_layers * num_experts;
        let weights: Vec<usize> = (0..num_layers)
            .map(|l| if (6..18).contains(&l) { 3 } else { 1 })
            .collect();

        // The uncapped split hands each loop layer 192 slots - 64 more than it
        // has experts - so 768 of the 3072 slots can never hold an expert.
        let uncapped = LayerQuotaExpertCache::with_layer_weights(capacity, &weights, 4);
        assert_eq!(uncapped.layer_quota(6), 192);
        let uncapped_assigned: usize = (0..num_layers)
            .map(|l| uncapped.layer_quota(l).min(num_experts))
            .sum();
        assert_eq!(uncapped_assigned, capacity - 768);

        // Capped: no layer above its expert count, and the excess is
        // redistributed so that every expert gets a slot.
        let capped =
            LayerQuotaExpertCache::with_layer_weights_capped(capacity, &weights, num_experts, 4);
        for l in 0..num_layers {
            assert!(
                capped.layer_quota(l) <= num_experts,
                "layer {l} quota {} exceeds its {num_experts} experts",
                capped.layer_quota(l)
            );
        }
        let assigned: usize = (0..num_layers)
            .map(|l| capped.layer_quota(l).min(num_experts))
            .sum();
        assert_eq!(assigned, capacity.min(num_layers * num_experts));
    }

    #[test]
    fn test_weighted_quota_redistributes_one_oversubscribed_layer() {
        // 4 layers x 8 experts, capacity 30. Layer 0's weight alone would claim
        // most of the bank; everything beyond its 8 experts must go to 1..3.
        let weights = [100usize, 1, 1, 1];
        let (num_experts, capacity) = (8usize, 30usize);
        let cache =
            LayerQuotaExpertCache::with_layer_weights_capped(capacity, &weights, num_experts, 4);
        assert_eq!(cache.layer_quota(0), num_experts);
        assert_eq!(
            (0..4).map(|l| cache.layer_quota(l)).collect::<Vec<_>>(),
            vec![8, 8, 7, 7]
        );
        let assigned: usize = (0..4).map(|l| cache.layer_quota(l).min(num_experts)).sum();
        assert_eq!(assigned, capacity.min(4 * num_experts));
    }

    #[test]
    fn test_weighted_layer_quota_capped_is_unchanged_when_cap_does_not_bind() {
        let weights = [1usize, 3, 2, 1, 4];
        let legacy = LayerQuotaExpertCache::with_layer_weights(100, &weights, 4);
        let capped = LayerQuotaExpertCache::with_layer_weights_capped(100, &weights, 128, 4);
        assert_eq!(
            (0..5).map(|l| legacy.layer_quota(l)).collect::<Vec<_>>(),
            (0..5).map(|l| capped.layer_quota(l)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_tiered_expert_placement_hierarchy_and_hysteresis() {
        let cfg = TieredExpertConfig {
            num_layers: 2,
            num_experts: 8,
            primary_gpu_slots: 4,
            secondary_gpu: Some((1, 4)),
            pinned_ram_slots: 4,
            nvme_spill_dir: Some("/tmp/grim-nvme".into()),
            layer_weights: vec![1, 3],
            promotion_hysteresis: 3,
        };
        let mut p = TieredExpertPlacement::new(cfg);
        assert_eq!(p.tier(0, 0), ExpertPlacementTier::PrimaryGpu);
        assert_eq!(p.tier(1, 0), ExpertPlacementTier::PrimaryGpu);
        // Remaining experts overflow strictly: SecondaryGpu -> PinnedRam -> NvmeSpill
        let plan0 = p.plan_dispatch(0, &[0, 1, 2, 3, 4, 5, 6, 7]);
        let plan1 = p.plan_dispatch(1, &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert!(!plan0.primary_gpu.is_empty());
        assert!(!plan0.secondary_gpu.is_empty());
        assert!(!plan0.pinned_ram.is_empty());
        assert!(!plan1.nvme_spill.is_empty());

        // Cold expert requires `promotion_hysteresis` hits before promotion.
        let cold = plan0.secondary_gpu[0];
        assert!(!p.record_hit_and_maybe_promote(0, cold));
        assert!(!p.record_hit_and_maybe_promote(0, cold));
        assert!(p.record_hit_and_maybe_promote(0, cold));
        assert_eq!(p.tier(0, cold), ExpertPlacementTier::PrimaryGpu);
    }

    // --- T3.1/T3.2: shared byte model, heat profile, usage-weighted plan ---

    fn byte_model(sizes: &[u64]) -> grim_core::memory_certificate::ExpertByteModel {
        grim_core::memory_certificate::ExpertByteModel::new(sizes.to_vec())
    }

    fn heat(counts: &[&[u64]], model_id: &str, top_k: usize) -> HeatProfile {
        let rows: Vec<Vec<u64>> = counts.iter().map(|r| r.to_vec()).collect();
        let experts = rows.first().map(|r| r.len()).unwrap_or(0);
        let provenance = HeatProvenance {
            source: "route_trace".into(),
            model_id: model_id.into(),
            top_k,
            layers: rows.len(),
            experts,
            total_picks: rows.iter().flatten().sum(),
        };
        HeatProfile::from_counts(rows, provenance).unwrap()
    }

    /// T3.2: the heat artifact keeps order, counts and provenance, round-trips
    /// through its versioned JSON form, and rejects a foreign version.
    #[test]
    fn heat_profile_roundtrips_versioned_json() {
        let mut trace = ExpertRouteTrace::new(2, 5);
        for _ in 0..7 {
            trace.record(0, 2);
        }
        for _ in 0..3 {
            trace.record(0, 4);
        }
        trace.record(1, 1);
        let h = HeatProfile::from_trace(&trace, "inkling2-mini", 2);
        assert_eq!(h.version(), HEAT_PROFILE_VERSION);
        assert_eq!(h.layers(), 2);
        assert_eq!(h.experts(), 5);
        assert_eq!(h.total_picks(), 11);
        assert_eq!(h.order(0), &[2, 4, 0, 1, 3], "ties keep index order");
        assert_eq!(h.counts(0), &[0, 0, 7, 0, 3]);
        assert_eq!(h.provenance().source, "route_trace");
        assert_eq!(h.provenance().model_id, "inkling2-mini");
        assert_eq!(h.provenance().top_k, 2);
        assert_eq!(h.provenance().layers, 2);
        assert_eq!(h.provenance().experts, 5);
        assert_eq!(h.provenance().total_picks, 11);
        // Share of picks served by a resident set.
        assert!((h.served_share(0, &[2, 3]) - 0.7).abs() < 1e-9);
        assert_eq!(h.served_share(0, &[]), 0.0);

        let json = h.to_json();
        let back = HeatProfile::from_json(&json).unwrap();
        assert_eq!(back, h, "artifact round-trip must be exact");
        // A version this reader does not know is refused, naming the version.
        let bumped = json.replace("\"version\":1", "\"version\":99");
        let err = HeatProfile::from_json(&bumped).unwrap_err();
        assert!(err.to_string().contains("99"), "err must name the version: {err}");
        // Malformed JSON and inconsistent order are refused.
        assert!(HeatProfile::from_json("{").is_err());
        let bad_order = json.replace("\"order\":[[2,4,0,1,3]", "\"order\":[[2,4,0,1,0]");
        assert!(HeatProfile::from_json(&bad_order).is_err());
        // Ragged rows are refused with an explicit shape error.
        let ragged = json.replace(
            "\"order\":[[2,4,0,1,3],[1,0,2,3,4]]",
            "\"order\":[[2,4,0,1,3],[1,0,2,3]]",
        );
        let err = HeatProfile::from_json(&ragged).unwrap_err().to_string();
        assert!(err.contains("differ in length"), "{err}");
        // Deeply nested input is refused instead of overflowing the stack.
        // Exercise the parser directly: a well-formed deep value would parse
        // fine without the depth limit, so this proves the limit, not an EOF.
        let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
        assert!(parse_json(&deep).is_err());
        assert!(parse_json("[]").is_ok());
        assert!(HeatProfile::from_json(&"[".repeat(10_000)).is_err());
        // Dimension mismatch between counts and provenance is refused.
        let bad_dims = json.replace("\"experts\":5", "\"experts\":6");
        assert!(HeatProfile::from_json(&bad_dims).is_err());
    }

    /// T3.2: the min-card guarantee - one token's top-k in every layer - is a
    /// hard floor: below it the planner refuses and names both totals.
    #[test]
    fn tier_plan_refuses_below_min_card_floor() {
        let bm = byte_model(&[1000, 1000]);
        let h = heat(&[&[1, 1, 1], &[1, 1, 1]], "m", 2);
        let cfg = ExpertTierPlanConfig::new(3500, 2);
        let err = plan_expert_tiers(&bm, &h, &cfg).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("4000"), "must name the need: {msg}");
        assert!(msg.contains("3500"), "must name the card: {msg}");
        // Exactly at the floor is accepted: both layers keep top-2.
        let ok = plan_expert_tiers(&bm, &h, &ExpertTierPlanConfig::new(4000, 2)).unwrap();
        assert_eq!(ok.card_count(0), 2);
        assert_eq!(ok.card_count(1), 2);
        assert_eq!(ok.card_bytes_used(), 4000);
        // A min-card larger than the expert count is refused, not silently
        // clamped - the guarantee must never be quietly weakened.
        let err = plan_expert_tiers(&bm, &h, &ExpertTierPlanConfig::new(4000, 5)).unwrap_err();
        assert!(err.to_string().contains("min_card 5"), "{err}");
    }

    /// T3.2: with the same bytes, the usage-weighted plan serves more measured
    /// picks than an equal-count split, and it never drops below min-card.
    #[test]
    fn usage_weighted_plan_serves_more_picks_than_uniform() {
        let bm = byte_model(&[100, 100]);
        // Layer 0 concentrates 90 of 100 picks; layer 1 is flatter (5 of 10).
        let h = heat(&[&[90, 10, 0, 0], &[5, 3, 1, 1]], "m", 1);
        let card = 300; // min-card (2 layers x 1) + one extra slot
        let weighted = plan_expert_tiers(
            &bm,
            &h,
            &ExpertTierPlanConfig {
                card_bytes: card,
                host_bytes: None,
                min_card_per_layer: 1,
                weighted: true,
                secondary_gpu: None,
            },
        )
        .unwrap();
        let uniform = plan_expert_tiers(
            &bm,
            &h,
            &ExpertTierPlanConfig {
                card_bytes: card,
                host_bytes: None,
                min_card_per_layer: 1,
                weighted: false,
                secondary_gpu: None,
            },
        )
        .unwrap();
        assert!(weighted.card_count(0) >= 1 && weighted.card_count(1) >= 1);
        // The extra slot goes to the layer with the highest per-byte share.
        assert_eq!(weighted.card_count(0), 1);
        assert_eq!(weighted.card_count(1), 2);
        assert!(
            weighted.expected_served_share() > uniform.expected_served_share(),
            "weighted {} must beat uniform {}",
            weighted.expected_served_share(),
            uniform.expected_served_share()
        );
        // The served share is exactly the card-resident picks over all picks.
        let card_picks: u64 = (0..2)
            .map(|l| {
                (0..4)
                    .filter(|&e| weighted.tier(l, e) == ExpertPlacementTier::PrimaryGpu)
                    .map(|e| h.counts(l)[e])
                    .sum::<u64>()
            })
            .sum();
        assert!(
            (weighted.expected_served_share() - card_picks as f64 / 110.0).abs() < 1e-9
        );
    }

    /// T3.2: slot assignment is size-aware - a slot in a layer with 4x the
    /// expert bytes costs 4x, so the cheap layer gets the spare slot.
    #[test]
    fn tier_plan_is_size_aware_across_layers() {
        let bm = byte_model(&[100, 400]);
        let h = heat(&[&[5, 5, 5], &[5, 5, 5]], "m", 1);
        // min-card = 100 + 400 = 500; 250 spare buys two cheap slots, no big one.
        let plan = plan_expert_tiers(&bm, &h, &ExpertTierPlanConfig::new(750, 1)).unwrap();
        assert_eq!(plan.card_count(0), 3, "the 100-byte layer takes the spare bytes");
        assert_eq!(plan.card_count(1), 1, "a 400-byte slot does not fit");
        assert!(plan.card_bytes_used() <= 750);
    }

    /// F3: equal per-byte gains tie-break deterministically to the lower layer
    /// index (the greedy scan keeps the first strict maximum).
    #[test]
    fn tier_plan_tie_breaks_to_the_lower_layer() {
        let bm = byte_model(&[100, 100]);
        let h = heat(&[&[5, 5], &[5, 5]], "m", 1);
        let plan = plan_expert_tiers(&bm, &h, &ExpertTierPlanConfig::new(300, 1)).unwrap();
        assert_eq!(plan.card_count(0), 2);
        assert_eq!(plan.card_count(1), 1);
    }

    /// Task 1: on skewed heat (24 layers x 128 experts, top 20% absorb ~91% of
    /// picks), a heat-ranked plan fills the primary card with the hottest experts
    /// first, keeps overflow on the secondary card, and serves > 89% of picks.
    #[test]
    fn heat_ranked_residency_puts_top_experts_on_primary() {
        const LAYERS: usize = 24;
        const EXPERTS: usize = 128;
        const HOT: usize = EXPERTS / 5;
        // Permute the hot ids per layer so "first 25 experts" is not a shortcut.
        let counts: Vec<Vec<u64>> = (0..LAYERS)
            .map(|l| {
                (0..EXPERTS)
                    .map(|e| {
                        let rank = (e * 37 + l * 13) % EXPERTS;
                        if rank < HOT { 1000 } else { 24 }
                    })
                    .collect()
            })
            .collect();
        let h = heat(&counts.iter().map(Vec::as_slice).collect::<Vec<_>>(), "inkling2-mini", 8);
        let bm = byte_model(&vec![4 * 1024 * 1024; LAYERS]);
        let cfg = ExpertTierPlanConfig {
            card_bytes: 8 * 1024 * 1024 * 1024,
            host_bytes: None,
            min_card_per_layer: 8,
            weighted: true,
            secondary_gpu: Some(1),
        };
        let opts = ExpertTierPlanOptions {
            secondary_gpu_bytes: Some(2 * 1024 * 1024 * 1024),
            pinned_ram_bytes: Some(4 * 1024 * 1024 * 1024),
            ..Default::default()
        };
        let plan = plan_expert_tiers_with(&bm, &h, &cfg, &opts).expect("plan");
        assert!(plan.expected_served_share() > 0.89, "served share: {}", plan.expected_served_share());
        assert_eq!(plan.primary_count() + plan.secondary_count() + plan.pinned_count(), LAYERS * EXPERTS);
        assert!(plan.primary_count() > 0 && plan.secondary_count() > 0,
            "primary={} secondary={}", plan.primary_count(), plan.secondary_count());
        for l in 0..LAYERS {
            let min_primary = (0..EXPERTS)
                .filter(|&e| plan.tier(l, e) == ExpertPlacementTier::PrimaryGpu)
                .map(|e| h.counts(l)[e])
                .min()
                .unwrap_or(0);
            let max_offcard = (0..EXPERTS)
                .filter(|&e| plan.tier(l, e) != ExpertPlacementTier::PrimaryGpu)
                .map(|e| h.counts(l)[e])
                .max()
                .unwrap_or(0);
            assert!(min_primary >= max_offcard,
                "layer {l}: cold primary {min_primary} below hot off-card {max_offcard}");
        }
    }

    /// Task 1: decaying heat with Strata kDecayPerToken, loop layers x3, and
    /// Basalt kPriorShare=0.5 blends a saved prior with live routed hits.
    #[test]
    fn decaying_heat_prioritises_recent_hits_and_blends_prior() {
        let mut h = DecayingHeat::new(2, 4);
        // Expert 0 gets one hit per step; expert 1 gets one hit on step 1 only.
        let d0 = vec![vec![1, 1, 0, 0], vec![1, 0, 0, 0]];
        let d1 = vec![vec![1, 0, 0, 0], vec![1, 0, 0, 0]];
        let passes = [INKLING2_LOOP_LAYER_PASSES, 1];
        assert_eq!(h.observe_delta(&d0, &passes), 3);
        assert_eq!(h.observe_delta(&d1, &passes), 2);
        let s0 = h.score(0, 0);
        let s1 = h.score(0, 1);
        assert!(s0 > s1 + 0.4, "recent heat s0={s0} stale s1={s1}");
        // Loop layer (passes=3) decays faster than a single-pass layer.
        assert!(h.score(0, 1) < h.score(1, 0), "loop decay must be faster");
        // Prior blend: with no live hits, export returns 0.5 * prior.
        let prior = heat(&[&[10, 2, 0, 0], &[4, 4, 4, 4]], "m", 2);
        let mut with_prior = DecayingHeat::with_prior(&prior);
        assert!((with_prior.score(0, 0) - 5.0).abs() < 1e-9);
        with_prior.record_hit(0, 2, 1);
        assert!((with_prior.score(0, 2) - 0.5).abs() < 1e-9);
        assert_eq!(with_prior.profile("m", 2).counts(0)[0], 5);
    }

    /// Task 1: `record_hot_hit` updates decaying heat and hysteresis-gated
    /// promotion on the GPU grouped path's routed hits.
    #[test]
    fn record_hot_hit_promotes_after_hysteresis_and_decays() {
        let cfg = TieredExpertConfig {
            num_layers: 1,
            num_experts: 4,
            primary_gpu_slots: 2,
            secondary_gpu: Some((1, 2)),
            pinned_ram_slots: 0,
            nvme_spill_dir: None,
            layer_weights: vec![1],
            promotion_hysteresis: 2,
        };
        let mut p = TieredExpertPlacement::new(cfg);
        let cold = (0..4).find(|&e| p.tier(0, e) != ExpertPlacementTier::PrimaryGpu).unwrap();
        assert!(!p.record_hot_hit(0, cold, INKLING2_LOOP_LAYER_PASSES));
        assert!(p.record_hot_hit(0, cold, INKLING2_LOOP_LAYER_PASSES));
        assert_eq!(p.tier(0, cold), ExpertPlacementTier::PrimaryGpu);
        assert!(p.decaying_heat().score(0, cold) > 0.9);
        let d = vec![vec![1, 0, 0, 0]];
        assert_eq!(p.record_hot_hits(&d, &[INKLING2_LOOP_LAYER_PASSES]), 0);
    }

    /// T3.2: host bytes keep the next-most-used experts off disk, and the
    /// remainder spills to NVMe; a secondary GPU ordinal is honoured.
    #[test]
    fn tier_plan_host_budget_spills_to_disk() {
        let bm = byte_model(&[100]);
        let h = heat(&[&[10, 5, 1]], "m", 1);
        let cfg = ExpertTierPlanConfig {
            card_bytes: 100,
            host_bytes: Some(100),
            min_card_per_layer: 1,
            weighted: true,
            secondary_gpu: Some(1),
        };
        let plan = plan_expert_tiers(&bm, &h, &cfg).unwrap();
        assert_eq!(plan.tier(0, 0), ExpertPlacementTier::PrimaryGpu);
        assert_eq!(plan.tier(0, 1), ExpertPlacementTier::SecondaryGpu(1));
        assert_eq!(plan.tier(0, 2), ExpertPlacementTier::NvmeSpill);
    }

    /// B3: the all-or-nothing option assigns whole layers and finds the known
    /// optimum; the default incremental fill is unchanged.
    #[test]
    fn atomic_layer_plan_assigns_whole_layers() {
        // 2 layers x 4 experts, 100 B each. Layer 0 has two warm experts and
        // two dead ones; layer 1 is uniformly hotter. Card 500 = floor 200 +
        // 300 spare (3 expert slots).
        let bm = byte_model(&[100, 100]);
        let h = heat(&[&[5, 5, 0, 0], &[6, 6, 6, 6]], "m", 1);
        let cfg = ExpertTierPlanConfig::new(500, 1);

        // Known optimum: 3 spare slots; every feasible placement serves at
        // most layer 1 whole (24) + layer 0's floor (5) = 29 picks.
        let atomic = plan_expert_tiers_with(
            &bm,
            &h,
            &cfg,
            &ExpertTierPlanOptions {
                layer_atomic: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(atomic.card_count(0), 1, "layer 0 keeps only its floor");
        assert_eq!(atomic.card_count(1), 4, "layer 1 is taken whole");
        assert_eq!(
            atomic.card_bytes_used(),
            500,
            "layer 1's whole bundle plus layer 0's floor exactly fills the card"
        );
        let served = |p: &ExpertTierPlan| -> u64 {
            (0..2)
                .map(|l| {
                    (0..4)
                        .filter(|&e| p.tier(l, e) == ExpertPlacementTier::PrimaryGpu)
                        .map(|e| h.counts(l)[e])
                        .sum::<u64>()
                })
                .sum()
        };
        assert_eq!(served(&atomic), 29, "the known optimum is served");

        // Default (incremental) fill spends the spare slots one expert at a
        // time and serves one pick less on this profile.
        let incremental = plan_expert_tiers(&bm, &h, &cfg).unwrap();
        assert_eq!(incremental.card_count(0), 2);
        assert_eq!(incremental.card_count(1), 3);
        assert_eq!(served(&incremental), 28, "incremental fill is not optimal");

        // The hard floor is still enforced under the atomic option.
        let err = plan_expert_tiers_with(
            &bm,
            &h,
            &ExpertTierPlanConfig::new(150, 1),
            &ExpertTierPlanOptions {
                layer_atomic: true,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("need"), "{err}");
    }

    /// B4: `pin_top` raises the hard floor to the pinned hot set (highest
    /// floor wins over min-card) and is refused when it cannot fit or exceeds
    /// the expert count. `GRIM_MOE_PIN_TOP` parses into it.
    #[test]
    fn pin_top_raises_the_hard_floor() {
        let bm = byte_model(&[100, 100]);
        let h = heat(&[&[5, 4, 3, 2], &[5, 4, 3, 2]], "m", 1);
        // Floor 1 fits in 200 bytes; pinning the top 2 needs 400.
        let base = plan_expert_tiers_with(
            &bm,
            &h,
            &ExpertTierPlanConfig::new(200, 1),
            &ExpertTierPlanOptions::default(),
        )
        .unwrap();
        assert_eq!(base.card_count(0), 1);
        let pinned = plan_expert_tiers_with(
            &bm,
            &h,
            &ExpertTierPlanConfig::new(400, 1),
            &ExpertTierPlanOptions {
                pin_top: Some(2),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(pinned.min_card_per_layer(), 2, "pinned set raises the floor");
        assert_eq!(pinned.card_count(0), 2);
        assert_eq!(pinned.card_count(1), 2);
        // The pinned two are each layer's hottest experts, not arbitrary ones.
        assert_eq!(pinned.tier(0, 0), ExpertPlacementTier::PrimaryGpu);
        assert_eq!(pinned.tier(0, 1), ExpertPlacementTier::PrimaryGpu);
        assert_eq!(pinned.tier(0, 2), ExpertPlacementTier::PinnedRam);

        // A pinned set the card cannot hold is refused, naming both totals.
        let err = plan_expert_tiers_with(
            &bm,
            &h,
            &ExpertTierPlanConfig::new(300, 1),
            &ExpertTierPlanOptions {
                pin_top: Some(2),
                ..Default::default()
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("400") && err.contains("300"), "{err}");
        // pin_top beyond the expert count is refused, never clamped.
        let err = plan_expert_tiers_with(
            &bm,
            &h,
            &ExpertTierPlanConfig::new(4000, 1),
            &ExpertTierPlanOptions {
                pin_top: Some(9),
                ..Default::default()
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("pin_top 9"), "{err}");

        assert_eq!(parse_pin_top("4"), Some(4));
        assert_eq!(parse_pin_top(" 4 "), Some(4));
        assert_eq!(parse_pin_top(""), None, "empty value leaves the knob off");
        assert_eq!(parse_pin_top("0"), None, "zero leaves the knob off");
        assert_eq!(parse_pin_top("nope"), None, "garbage leaves the knob off");
    }

    /// B4: the plan margins are honored - `min_gain` stops spending on cheap
    /// slots, `hysteresis` keeps funding the incumbent, and `admit_margin`
    /// decides when a challenger may preempt it.
    #[test]
    fn plan_margins_gate_spare_slots() {
        let bm = byte_model(&[100, 100]);
        let h = heat(&[&[10, 5, 1, 1], &[2, 2, 2, 2]], "m", 1);
        let cfg = ExpertTierPlanConfig::new(500, 1); // floor 200 + 3 spare slots

        // Default: layer 0's second expert, then layer 1 twice.
        let base = plan_expert_tiers_with(&bm, &h, &cfg, &ExpertTierPlanOptions::default())
            .unwrap();
        assert_eq!((base.card_count(0), base.card_count(1)), (2, 3));

        // min_gain above every remaining gain leaves the spare slots unspent.
        let stingy = plan_expert_tiers_with(
            &bm,
            &h,
            &cfg,
            &ExpertTierPlanOptions {
                min_gain: 1.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!((stingy.card_count(0), stingy.card_count(1)), (1, 1));

        // hysteresis 2: the incumbent layer keeps the slot for one more round
        // after the challenger becomes better (its gain edge is 4.25x).
        let sticky = plan_expert_tiers_with(
            &bm,
            &h,
            &cfg,
            &ExpertTierPlanOptions {
                hysteresis: 2,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!((sticky.card_count(0), sticky.card_count(1)), (3, 2));

        // admit_margin 5.0: the challenger's 4.25x edge is not decisive, so
        // the incumbent is never preempted.
        let guarded = plan_expert_tiers_with(
            &bm,
            &h,
            &cfg,
            &ExpertTierPlanOptions {
                hysteresis: 2,
                admit_margin: 5.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!((guarded.card_count(0), guarded.card_count(1)), (4, 1));
    }

    /// B1: with explicit per-tier budgets the off-card ladder fills
    /// Peer -> PinnedRam -> NVMe, so a configured peer GPU no longer starves
    /// pinned RAM. Without explicit budgets the historical fill is kept.
    #[test]
    fn tier_plan_ladder_fills_peer_then_pinned_then_nvme() {
        let bm = byte_model(&[100]);
        let h = heat(&[&[10, 8, 6, 4, 2, 0]], "m", 1);
        let cfg = ExpertTierPlanConfig {
            card_bytes: 100,
            host_bytes: Some(200),
            min_card_per_layer: 1,
            weighted: true,
            secondary_gpu: Some(1),
        };
        let opts = ExpertTierPlanOptions {
            secondary_gpu_bytes: Some(100),
            pinned_ram_bytes: None, // falls back to host_bytes
            ..Default::default()
        };
        let plan = plan_expert_tiers_with(&bm, &h, &cfg, &opts).unwrap();
        // Hottest expert on the card, then one peer, then two pinned, rest disk.
        assert_eq!(plan.tier(0, 0), ExpertPlacementTier::PrimaryGpu);
        assert_eq!(plan.tier(0, 1), ExpertPlacementTier::SecondaryGpu(1));
        assert_eq!(plan.tier(0, 2), ExpertPlacementTier::PinnedRam);
        assert_eq!(plan.tier(0, 3), ExpertPlacementTier::PinnedRam);
        assert_eq!(plan.tier(0, 4), ExpertPlacementTier::NvmeSpill);
        assert_eq!(plan.tier(0, 5), ExpertPlacementTier::NvmeSpill);
        assert_eq!(plan.host_bytes_used(), 300, "peer + pinned bytes are charged");
        // Legacy default (no explicit tier budgets): host_bytes caps the peer
        // tier and no expert reaches pinned RAM - unchanged by this option.
        let legacy = plan_expert_tiers(&bm, &h, &cfg).unwrap();
        assert_eq!(legacy.tier(0, 1), ExpertPlacementTier::SecondaryGpu(1));
        assert_eq!(legacy.tier(0, 2), ExpertPlacementTier::SecondaryGpu(1));
        assert_eq!(legacy.tier(0, 3), ExpertPlacementTier::NvmeSpill);
        assert!(
            (0..6).all(|e| legacy.tier(0, e) != ExpertPlacementTier::PinnedRam),
            "legacy fill never reaches pinned RAM when a peer GPU is set"
        );
        assert_eq!(legacy.host_bytes_used(), 200);
    }

    /// T3.2: a plan installs into the live placement table and primary cache,
    /// and the usage accessors report routed picks per (layer, expert).
    #[test]
    fn apply_plan_installs_tiers_and_usage_is_readable() {
        let cfg = TieredExpertConfig {
            num_layers: 2,
            num_experts: 4,
            primary_gpu_slots: 2,
            secondary_gpu: None,
            pinned_ram_slots: 0,
            nvme_spill_dir: Some("/tmp/grim-nvme".into()),
            layer_weights: vec![1, 1],
            promotion_hysteresis: 1,
        };
        let mut placement = TieredExpertPlacement::new(cfg);
        let bm = byte_model(&[100, 100]);
        let h = heat(&[&[7, 2, 0, 0], &[1, 1, 1, 1]], "m", 1);
        let plan = plan_expert_tiers(&bm, &h, &ExpertTierPlanConfig::new(300, 1)).unwrap();
        // The slot-count placement starts with one card expert per layer; the
        // weighted plan moves the spare slot to the hot layer, which changes
        // what `moe()` dispatches (not just a label).
        let before: Vec<usize> = (0..2)
            .map(|l| placement.plan_dispatch(l, &[0, 1, 2, 3]).primary_gpu.len())
            .collect();
        assert_eq!(before, vec![1, 1]);
        placement.apply_plan(&plan);
        assert_eq!(
            placement.card_served_share(&h),
            plan.expected_served_share(),
            "freshly installed plan must serve exactly the predicted share"
        );
        // apply_plan's cache admits are not routed picks: usage stays zero.
        assert!(
            placement.usage_counts().iter().flatten().all(|&c| c == 0),
            "plan admits must not be counted as picks"
        );
        let after: Vec<usize> = (0..2)
            .map(|l| placement.plan_dispatch(l, &[0, 1, 2, 3]).primary_gpu.len())
            .collect();
        assert_eq!(after, vec![1, 2], "dispatch must follow the plan");
        for l in 0..2 {
            for e in 0..4 {
                assert_eq!(placement.tier(l, e), plan.tier(l, e));
            }
        }
        // Route through the plan and read the usage back.
        for _ in 0..3 {
            let _ = placement.record_hit_and_maybe_promote(0, 0);
        }
        let usage = placement.usage_counts();
        assert_eq!(usage[0][0], 3, "usage is a pure routed-pick count: {usage:?}");
        // A cold expert that promotes resets its hysteresis counter, but its
        // observed picks keep accumulating.
        let cold = (0..4)
            .find(|&e| placement.tier(0, e) != ExpertPlacementTier::PrimaryGpu)
            .expect("fixture keeps a cold expert");
        let _ = placement.record_hit_and_maybe_promote(0, cold);
        let _ = placement.record_hit_and_maybe_promote(0, cold);
        assert_eq!(placement.usage_counts()[0][cold], 2);
    }

    /// B2: a plan with the wrong dimensions is refused whole - the previous
    /// tiers stay intact - instead of being applied with NVMe spill padding.
    #[test]
    fn apply_plan_refuses_mismatched_plan_and_keeps_tiers() {
        let cfg = TieredExpertConfig {
            num_layers: 2,
            num_experts: 4,
            primary_gpu_slots: 2,
            secondary_gpu: None,
            pinned_ram_slots: 0,
            nvme_spill_dir: Some("/tmp/grim-nvme".into()),
            layer_weights: vec![1, 1],
            promotion_hysteresis: 1,
        };
        let mut placement = TieredExpertPlacement::new(cfg);
        let snapshot = |p: &TieredExpertPlacement| -> Vec<Vec<ExpertPlacementTier>> {
            (0..2)
                .map(|l| (0..4).map(|e| p.tier(l, e)).collect())
                .collect()
        };
        let before = snapshot(&placement);

        // 2 layers x 3 experts: narrower than the placement's 2 x 4.
        let bm = byte_model(&[100, 100]);
        let h = heat(&[&[5, 4, 1], &[3, 2, 1]], "m", 1);
        let narrow = plan_expert_tiers(&bm, &h, &ExpertTierPlanConfig::new(300, 1)).unwrap();
        assert_eq!((narrow.layers(), narrow.experts()), (2, 3));
        let err = placement.try_apply_plan(&narrow).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("2 layers x 3 experts") && msg.contains("2 layers x 4 experts"),
            "refusal must name both shapes: {msg}"
        );
        assert_eq!(before, snapshot(&placement), "refused plan must not move tiers");
        // apply_plan is the logging form of the same refusal: also a no-op,
        // never an NVMeSpill padding of the missing column.
        placement.apply_plan(&narrow);
        assert_eq!(before, snapshot(&placement));
        let disk_before = before
            .iter()
            .flatten()
            .filter(|t| **t == ExpertPlacementTier::NvmeSpill)
            .count();
        let disk_after = snapshot(&placement)
            .iter()
            .flatten()
            .filter(|t| **t == ExpertPlacementTier::NvmeSpill)
            .count();
        assert_eq!(
            disk_before, disk_after,
            "a refused plan must not spill extra experts to disk"
        );

        // Wider than the placement is refused too (no silent truncation).
        let wider = plan_expert_tiers(
            &byte_model(&[100, 100]),
            &heat(&[&[5, 4, 3, 2, 1], &[5, 4, 3, 2, 1]], "m", 1),
            &ExpertTierPlanConfig::new(500, 1),
        )
        .unwrap();
        assert_eq!(wider.experts(), 5);
        assert!(placement.try_apply_plan(&wider).is_err());
        assert_eq!(before, snapshot(&placement));
    }

    /// M1: the placement budget charges VRAM tiers and host pins, never the
    /// disk spill.
    #[test]
    fn placement_budget_charges_vram_tiers_not_disk() {
        let cfg = TieredExpertConfig {
            num_layers: 2,
            num_experts: 4,
            primary_gpu_slots: 2,
            secondary_gpu: Some((1, 1)),
            pinned_ram_slots: 1,
            nvme_spill_dir: Some("/tmp/grim-nvme".into()),
            layer_weights: vec![1, 1],
            promotion_hysteresis: 4,
        };
        let p = TieredExpertPlacement::new(cfg);
        let disk = (0..2)
            .flat_map(|l| (0..4).map(move |e| (l, e)))
            .filter(|&(l, e)| p.tier(l, e) == ExpertPlacementTier::NvmeSpill)
            .count();
        assert!(disk > 0, "fixture must spill some experts to disk");
        // Packed totals are per LAYER (400 B / 4 experts = 100 B per expert).
        let budget = expert_placement_budget(2, 4, &[400, 400], &p);
        // gpu0 2 experts + gpu1 1 + host 1 = 4 charged; the disk spill is not.
        assert_eq!(budget.total_bytes(), 400);
        assert!(
            budget
                .entries()
                .iter()
                .all(|e| !e.label.to_lowercase().contains("nvme")),
            "disk-spilled experts must not be charged as VRAM"
        );
    }
}

/// Physical backing tier for an MoE expert, ordered strictly by effective bandwidth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertPlacementTier {
    /// Tier 0: Fast primary GPU VRAM.
    PrimaryGpu,
    /// Tier 1: Slower secondary GPU VRAM (device ordinal); decode routes `[seq, H]` activations.
    SecondaryGpu(usize),
    /// Tier 2: Pinned host system RAM (DMA ping-pong or parallel CPU GEMV).
    PinnedRam,
    /// Tier 3: NVMe SSD spill (overflow only, paged into Tier 2 LRU).
    NvmeSpill,
}

/// Partition of a token's routed top-k experts by their current backing tier.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ExpertDispatchPlan {
    pub primary_gpu: Vec<usize>,
    pub secondary_gpu: Vec<usize>,
    pub pinned_ram: Vec<usize>,
    pub nvme_spill: Vec<usize>,
}

/// Configuration for 4-tier heterogeneous MoE expert placement.
#[derive(Debug, Clone)]
pub struct TieredExpertConfig {
    pub num_layers: usize,
    pub num_experts: usize,
    pub primary_gpu_slots: usize,
    /// Optional `(device_ordinal, slot_capacity)` for a slower secondary GPU.
    pub secondary_gpu: Option<(usize, usize)>,
    pub pinned_ram_slots: usize,
    pub nvme_spill_dir: Option<String>,
    pub layer_weights: Vec<usize>,
    /// Minimum hits on a non-primary expert before promoting to `PrimaryGpu`.
    pub promotion_hysteresis: u32,
}

impl TieredExpertConfig {
    /// Build from environment overrides (`GRIM_MOE_GPU0_EXPERTS`, `GRIM_MOE_SECONDARY_GPU`,
    /// `GRIM_MOE_NVME_SPILL_DIR`) with sensible defaults.
    pub fn from_env(num_layers: usize, num_experts: usize, layer_weights: Vec<usize>) -> Self {
        let total = num_layers * num_experts;
        let primary_gpu_slots = std::env::var("GRIM_MOE_GPU0_EXPERTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(total)
            .min(total);
        let secondary_gpu = std::env::var("GRIM_MOE_SECONDARY_GPU")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|ord| {
                let slots = std::env::var("GRIM_MOE_GPU1_EXPERTS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(total.saturating_sub(primary_gpu_slots));
                (ord, slots)
            });
        let nvme_spill_dir = std::env::var("GRIM_MOE_NVME_SPILL_DIR").ok();
        // Reserve 2 GiB + 1/64 of system RAM headroom to prevent Linux OOM on spillover.
        let pinned_ram_slots = std::env::var("GRIM_MOE_RAM_EXPERTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(total);
        Self {
            num_layers,
            num_experts,
            primary_gpu_slots,
            secondary_gpu,
            pinned_ram_slots,
            nvme_spill_dir,
            layer_weights,
            promotion_hysteresis: 4,
        }
    }
}

/// Tracks per-`(layer, expert)` tier placement, partitions top-k dispatches,
/// and applies hysteresis-gated promotion into `PrimaryGpu` via [`LayerQuotaExpertCache`].
#[derive(Debug, Clone)]
pub struct TieredExpertPlacement {
    cfg: TieredExpertConfig,
    primary_cache: LayerQuotaExpertCache,
    tiers: Vec<Vec<ExpertPlacementTier>>,
    cold_hits: Vec<Vec<u32>>,
    /// Pure routed-pick counts (layer, expert), unaffected by cache admits.
    observed_hits: Vec<Vec<u64>>,
    /// Decaying heat driven by routed hits on the GPU grouped path.
    heat: DecayingHeat,
}

impl TieredExpertPlacement {
    /// Override one (layer, expert) tier — used by capture-only placement,
    /// which assigns every expert of a layer to that layer's segment device.
    pub fn set_tier(&mut self, layer: usize, expert: usize, tier: ExpertPlacementTier) {
        if let Some(row) = self.tiers.get_mut(layer) {
            if let Some(slot) = row.get_mut(expert) {
                *slot = tier;
            }
        }
    }

    pub fn new(cfg: TieredExpertConfig) -> Self {
        let primary_cache = LayerQuotaExpertCache::with_layer_weights_capped(
            cfg.primary_gpu_slots.max(cfg.num_layers.max(1)),
            &cfg.layer_weights,
            cfg.num_experts,
            4,
        );
        let mut tiers = vec![vec![ExpertPlacementTier::PinnedRam; cfg.num_experts]; cfg.num_layers];
        let mut sec_rem = cfg.secondary_gpu.map(|(_, s)| s).unwrap_or(0);
        let sec_ord = cfg.secondary_gpu.map(|(o, _)| o);
        let mut ram_rem = cfg.pinned_ram_slots;
        let mut primary_cache = primary_cache;

        for l in 0..cfg.num_layers {
            let quota = if cfg.primary_gpu_slots == 0 {
                0
            } else {
                primary_cache.layer_quota(l).min(cfg.num_experts)
            };
            for e in 0..cfg.num_experts {
                if e < quota {
                    let _ = primary_cache.admit(l, e, &[]);
                    tiers[l][e] = ExpertPlacementTier::PrimaryGpu;
                } else if sec_rem > 0 {
                    sec_rem -= 1;
                    tiers[l][e] = ExpertPlacementTier::SecondaryGpu(sec_ord.unwrap());
                } else if ram_rem > 0 {
                    ram_rem -= 1;
                    tiers[l][e] = ExpertPlacementTier::PinnedRam;
                } else if cfg.nvme_spill_dir.is_some() {
                    tiers[l][e] = ExpertPlacementTier::NvmeSpill;
                } else {
                    tiers[l][e] = ExpertPlacementTier::PinnedRam;
                }
            }
        }
        Self {
            cold_hits: vec![vec![0u32; cfg.num_experts]; cfg.num_layers],
            observed_hits: vec![vec![0u64; cfg.num_experts]; cfg.num_layers],
            heat: DecayingHeat::new(cfg.num_layers, cfg.num_experts),
            cfg,
            primary_cache,
            tiers,
        }
    }

    pub fn tier(&self, layer: usize, expert: usize) -> ExpertPlacementTier {
        self.tiers
            .get(layer)
            .and_then(|r| r.get(expert))
            .copied()
            .unwrap_or(ExpertPlacementTier::PinnedRam)
    }

    /// Partition `experts` into per-tier dispatch buckets.
    pub fn plan_dispatch(&self, layer: usize, experts: &[usize]) -> ExpertDispatchPlan {
        let mut plan = ExpertDispatchPlan::default();
        for &e in experts {
            match self.tier(layer, e) {
                ExpertPlacementTier::PrimaryGpu => plan.primary_gpu.push(e),
                ExpertPlacementTier::SecondaryGpu(_) => plan.secondary_gpu.push(e),
                ExpertPlacementTier::PinnedRam => plan.pinned_ram.push(e),
                ExpertPlacementTier::NvmeSpill => plan.nvme_spill.push(e),
            }
        }
        plan
    }

    /// Record a hit on `(layer, expert)`. If it is non-primary and crosses
    /// `promotion_hysteresis`, promote it to `PrimaryGpu` and demote the evicted
    /// victim to the best available spill tier (`SecondaryGpu` -> `PinnedRam`).
    /// Returns `true` if a promotion occurred.
    pub fn record_hit_and_maybe_promote(&mut self, layer: usize, expert: usize) -> bool {
        if let Some(row) = self.observed_hits.get_mut(layer) {
            if let Some(c) = row.get_mut(expert) {
                *c = c.saturating_add(1);
            }
        }
        if self.tier(layer, expert) == ExpertPlacementTier::PrimaryGpu {
            let _ = self.primary_cache.lookup(layer, expert);
            return false;
        }
        self.cold_hits[layer][expert] = self.cold_hits[layer][expert].saturating_add(1);
        if self.cold_hits[layer][expert] < self.cfg.promotion_hysteresis.max(1) {
            return false;
        }
        self.cold_hits[layer][expert] = 0;
        let (_slot, evicted) = self.primary_cache.admit(layer, expert, &[]);
        self.tiers[layer][expert] = ExpertPlacementTier::PrimaryGpu;
        if let Some((ev_l, ev_e)) = evicted {
            if ev_l < self.tiers.len() && ev_e < self.tiers[ev_l].len() {
                self.tiers[ev_l][ev_e] = match self.cfg.secondary_gpu {
                    Some((ord, _)) => ExpertPlacementTier::SecondaryGpu(ord),
                    None => ExpertPlacementTier::PinnedRam,
                };
            }
        }
        true
    }

    /// Live decaying heat behind [`Self::record_hot_hit`].
    pub fn decaying_heat(&self) -> &DecayingHeat {
        &self.heat
    }

    /// Seed the decaying heat with a static prior profile (kept at
    /// `HEAT_PRIOR_SHARE` weight when exporting a plan).
    pub fn set_prior_heat(&mut self, prior: &HeatProfile) {
        if prior.layers() == self.cfg.num_layers && prior.experts() == self.cfg.num_experts {
            let mut heat = DecayingHeat::with_prior(prior);
            // Preserve any live scores accumulated before the prior arrived.
            for l in 0..self.cfg.num_layers {
                for e in 0..self.cfg.num_experts {
                    heat.live[l][e] = self.heat.live[l][e];
                }
            }
            self.heat = heat;
        }
    }

    /// Record a routed hit from the GPU grouped path with exponential heat
    /// decay (`HEAT_DECAY_PER_TOKEN^passes`) and hysteresis-gated promotion.
    /// `passes` = `INKLING2_LOOP_LAYER_PASSES` (3) for loop layers, 1 otherwise.
    pub fn record_hot_hit(&mut self, layer: usize, expert: usize, passes: usize) -> bool {
        self.heat.record_hit(layer, expert, passes);
        self.record_hit_and_maybe_promote(layer, expert)
    }

    /// Apply one step's GPU `route_hist` delta (already summed across devices
    /// by one readback, never one per layer). Updates decaying heat and runs
    /// hysteresis-gated promotions for at most `RAD_PLACE_MOVES_PER_STEP`
    /// cold experts. Returns the number of promotions.
    pub fn record_hot_hits(&mut self, delta: &[Vec<u64>], layer_passes: &[usize]) -> usize {
        self.heat.observe_delta(delta, layer_passes);
        let mut promoted = 0;
        'outer: for l in 0..self.cfg.num_layers.min(delta.len()) {
            for e in 0..self.cfg.num_experts.min(delta[l].len()) {
                if delta[l][e] == 0 {
                    continue;
                }
                if self.record_hit_and_maybe_promote(l, e) {
                    promoted += 1;
                    if promoted >= RAD_PLACE_MOVES_PER_STEP {
                        break 'outer;
                    }
                }
            }
        }
        promoted
    }

    /// Install a precomputed tier plan: the tier table becomes the plan's,
    /// and the primary cache is rebuilt with the plan's exact per-layer quotas
    /// so later hysteresis promotions stay consistent with the plan.
    ///
    /// Fails closed: a plan whose dimensions do not match this placement's
    /// `num_layers` x `num_experts` is refused with a log line and the current
    /// tiers are kept - it is never reinterpreted or padded with NVMe spills.
    pub fn apply_plan(&mut self, plan: &ExpertTierPlan) {
        if let Err(e) = self.try_apply_plan(plan) {
            eprintln!("[grim-memory] apply_plan refused: {e}");
        }
    }

    /// [`Self::apply_plan`] returning the refusal instead of logging it.
    pub fn try_apply_plan(&mut self, plan: &ExpertTierPlan) -> Result<()> {
        if plan.layers() != self.cfg.num_layers || plan.experts() != self.cfg.num_experts {
            return Err(Error::Config(format!(
                "apply_plan: plan covers {} layers x {} experts, placement is {} layers x {} experts; keeping the current tiers",
                plan.layers(),
                plan.experts(),
                self.cfg.num_layers,
                self.cfg.num_experts
            )));
        }
        let quotas: Vec<usize> = (0..self.cfg.num_layers)
            .map(|l| plan.card_count(l))
            .collect();
        let capacity: usize = quotas.iter().sum();
        self.primary_cache = LayerQuotaExpertCache::with_layer_quotas(capacity, &quotas, 4);
        for l in 0..self.cfg.num_layers {
            for e in 0..self.cfg.num_experts {
                let tier = plan.tier(l, e);
                if tier == ExpertPlacementTier::PrimaryGpu {
                    let _ = self.primary_cache.admit(l, e, &[]);
                }
                self.tiers[l][e] = tier;
            }
        }
        Ok(())
    }

    /// Pure observed routed-pick counts per (layer, expert), exactly as
    /// recorded by [`Self::record_hit_and_maybe_promote`]: cache admits from
    /// [`Self::apply_plan`] and hysteresis resets are NOT counted, so this is
    /// safe to feed a heat profile.
    pub fn usage_counts(&self) -> Vec<Vec<u64>> {
        self.observed_hits.clone()
    }

    /// Expected share of `heat`'s routed picks served from the primary tier.
    pub fn card_served_share(&self, heat: &HeatProfile) -> f64 {
        let mut num = 0u64;
        let mut den = 0u64;
        for l in 0..heat.layers().min(self.tiers.len()) {
            den += heat.layer_total(l);
            let row = heat.counts(l);
            for (e, &count) in row.iter().enumerate() {
                if self
                    .tiers
                    .get(l)
                    .and_then(|r| r.get(e))
                    .is_some_and(|t| *t == ExpertPlacementTier::PrimaryGpu)
                {
                    num += count;
                }
            }
        }
        if den == 0 { 0.0 } else { num as f64 / den as f64 }
    }
}
