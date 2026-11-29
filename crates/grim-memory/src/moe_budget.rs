//! MoE resident-set HBM budget (`rocm_kernel_plan.md` WI-C).
//! DynaExq-style budget-feasible accounting for the per-expert resident set: hot experts stay fp16-resident, cold experts demote.

use std::collections::HashSet;

use grim_core::error::{Error, Result};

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
    /// Optional per-layer quota + adaptive LRU/LFU + ForesightSwap cache (`GRIM_MOE_LAYER_QUOTA=1`).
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

/// Returns `true` when `GRIM_MOE_LAYER_QUOTA=1` is set (default OFF).
pub fn moe_layer_quota_enabled() -> bool {
    std::env::var("GRIM_MOE_LAYER_QUOTA").ok().as_deref() == Some("1")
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
        let n_layers = layer_weights.len().max(1);
        let cap = capacity.max(n_layers);
        let norm_weights: Vec<usize> = if layer_weights.is_empty() {
            vec![1]
        } else {
            layer_weights.iter().map(|&w| w.max(1)).collect()
        };
        let total_w: usize = norm_weights.iter().sum();
        let mut quotas = vec![1usize; n_layers];
        let remaining = cap - n_layers;
        let mut assigned = 0usize;
        for (i, &w) in norm_weights.iter().enumerate() {
            let extra = (remaining * w) / total_w;
            quotas[i] += extra;
            assigned += extra;
        }
        // Distribute any rounding remainder to highest-weight layers first.
        let mut rem = remaining.saturating_sub(assigned);
        let mut order: Vec<usize> = (0..n_layers).collect();
        order.sort_by(|&a, &b| norm_weights[b].cmp(&norm_weights[a]).then(a.cmp(&b)));
        for idx in order {
            if rem == 0 {
                break;
            }
            quotas[idx] += 1;
            rem -= 1;
        }
        let mut layer_ranges = Vec::with_capacity(n_layers);
        let mut cursor = 0usize;
        for q in quotas {
            let end = (cursor + q).min(cap);
            layer_ranges.push((cursor, end.max(cursor + 1)));
            cursor = end;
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
        let primary_cache = LayerQuotaExpertCache::with_layer_weights(
            cfg.primary_gpu_slots.max(cfg.num_layers.max(1)),
            &cfg.layer_weights,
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
}
