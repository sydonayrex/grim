//! Planner-wired certified residual oracle (Lane H, plan §6 C2 / HAD-A-KV).
//!
//! Contract: attend-where-it-lies, then merge. Every decode step is partitioned
//! by *cache tier* (from `SharedSpillManager::get_tier`) into resident blocks
//! (exact partial) and miss blocks (cool/cold tiers → certified moment-box
//! virtual partial); the two partials merge through the exact LSE merge in
//! fixed (tier, index) order. The box set comes from the plan — never from a
//! token-range heuristic.
//!
//! Host oracle only: gated behind `GRIM_TIERED_KV_HOST_ORACLE=1` (read per
//! call, no cached flag). CPU-only, deterministic, no GPU.

use grim_core::error::{Error, Result};

use crate::PagedKvCache;
use grim_kvquant::moment_box::{CertifiedAttention, MomentBox, MomentConfig, pack_moment_box};
use grim_kvtransport::{CacheTier, SharedSpillManager};

/// Environment gate for the host oracle.
pub const HAD_A_KV_ENV: &str = "GRIM_TIERED_KV_HOST_ORACLE";

/// Read the gate on every call (no `OnceLock`): tests and the ablation ladder
/// toggle it per run, and a cached flag would freeze the first observation.
pub fn had_a_kv_enabled() -> bool {
    match std::env::var(HAD_A_KV_ENV) {
        Ok(v) => v == "1" || v.eq_ignore_ascii_case("true"),
        Err(_) => false,
    }
}

// ── planner ───────────────────────────────────────────────────────────────────

/// Deterministic per-step residency plan: ascending logical block order,
/// partitioned by tier, fingerprinted with FNV-1a over the partition bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HadAttentionPlan {
    /// Physical block ids resident on the hot card (incl. never-spilled).
    pub resident_blocks: Vec<usize>,
    /// Physical block ids on cool/cold tiers (host RAM / NVMe) — these become
    /// certified moment boxes in the step.
    pub miss_blocks: Vec<usize>,
    /// Table position (logical index) of each entry in `resident_blocks`,
    /// parallel by index. Token counts must key off THIS, never the pid.
    pub resident_logical: Vec<usize>,
    /// Table position (logical index) of each entry in `miss_blocks`,
    /// parallel by index.
    pub miss_logical: Vec<usize>,
    /// FNV-1a hash over (marker, block id) pairs in ascending logical order.
    pub plan_hash: u64,
}

/// FNV-1a over the plan bytes. Hash convention NOTE (intentional divergence):
/// this is a HIT/MISS plan hash — (marker, logical index, FULL 8 pid bytes)
/// per block, in ascending logical order. `grim-scheduler`'s
/// `TieredAttentionPlan` hashes (tier, pid) instead: hit/miss plan vs
/// per-tier plan. Unification is deferred to the ladder wiring; callers must
/// not compare hashes across the two planners.
fn fnv1a64(bytes: &[u8]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = OFFSET;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(PRIME);
    }
    h
}

/// Residency decision for one block's observed tier. Peer-GPU blocks are
/// resident for the host oracle (their partial is computed D2D by Lane P's
/// peer path and merges downstream; the host never boxes them).
fn tier_is_resident(tier: Option<CacheTier>) -> bool {
    match tier {
        // Never spilled → still on the hot card.
        None => true,
        Some(CacheTier::Gpu) | Some(CacheTier::PeerGpu) => true,
        // Cool/cold tiers: contribute certified boxes, not gathers.
        Some(CacheTier::HostRam) | Some(CacheTier::NvMe) | Some(CacheTier::NvMeWeightStream) => {
            false
        }
    }
}

/// Partition the cache's blocks by tier in ascending logical order.
pub fn plan_attention_step(cache: &PagedKvCache, spill: &SharedSpillManager) -> HadAttentionPlan {
    let mut resident_blocks = Vec::new();
    let mut miss_blocks = Vec::new();
    let mut resident_logical = Vec::new();
    let mut miss_logical = Vec::new();
    let mut hash_bytes = Vec::new();
    for (logical, &pid) in cache.table.physical_ids().iter().enumerate() {
        let miss = !tier_is_resident(spill.get_tier(pid));
        if miss {
            miss_blocks.push(pid);
            miss_logical.push(logical);
        } else {
            resident_blocks.push(pid);
            resident_logical.push(logical);
        }
        // Marker byte distinguishes the partition without a second pass.
        hash_bytes.push(if miss { 1u8 } else { 0u8 });
        hash_bytes.extend_from_slice(&(logical as u64).to_le_bytes());
        hash_bytes.extend_from_slice(&(pid as u64).to_le_bytes());
    }
    HadAttentionPlan {
        resident_blocks,
        miss_blocks,
        resident_logical,
        miss_logical,
        plan_hash: fnv1a64(&hash_bytes),
    }
}

// ── certified step ────────────────────────────────────────────────────────────

/// Result of one certified decode step over a `PagedKvCache` layer.
#[derive(Debug, Clone, PartialEq)]
pub struct CertifiedStepOutput {
    /// Zero-drop step output (f32 view of the f64 merged partial).
    pub out: Vec<f32>,
    /// What naive cold-drop would have produced (exact over resident only).
    pub naive_out: Vec<f32>,
    /// `log Z` of the merged partial.
    pub log_z: f64,
    /// Certified output error bound `min(E_lin, E_sn)`.
    pub bound: f64,
    /// Plan fingerprint this step was wired to.
    pub plan_hash: u64,
    /// Physical block ids that contributed exact partials.
    pub resident_blocks: Vec<usize>,
    /// Physical block ids that contributed certified moment boxes.
    pub miss_blocks: Vec<usize>,
    /// Exact tokens summed over resident blocks.
    pub resident_tokens: usize,
    /// Boxed tokens summed over miss blocks.
    pub boxed_tokens: usize,
}

fn map_err(e: grim_kvquant::moment_box::MomentError) -> Error {
    Error::KvCache(format!("certified residual step: {e}"))
}

/// One certified attention step for `head` of `layer`, wired to the tier
/// plan. Resident blocks feed an exact f64 partial; every block in
/// `plan.miss_blocks` is packed into a certified moment box and contributes a
/// virtual partial; the partials merge exactly in fixed plan order.
pub fn certified_step(
    cache: &PagedKvCache,
    spill: &SharedSpillManager,
    layer: usize,
    head: usize,
    q: &[f32],
    softmax_scale: f64,
) -> Result<CertifiedStepOutput> {
    if !had_a_kv_enabled() {
        return Err(Error::KvCache(format!(
            "certified residual oracle is gated off (set {HAD_A_KV_ENV}=1)"
        )));
    }
    let ca = CertifiedAttention::new(q.len(), softmax_scale).map_err(map_err)?;
    let plan = plan_attention_step(cache, spill);

    let mut resident_k = Vec::new();
    let mut resident_v = Vec::new();
    let mut resident_tokens = 0usize;
    for (&logical, &pid) in plan.resident_logical.iter().zip(&plan.resident_blocks) {
        let (k, v) = block_head_rows(cache, layer, head, logical, pid, q.len())?;
        resident_tokens += k.len() / q.len();
        resident_k.extend_from_slice(&k);
        resident_v.extend_from_slice(&v);
    }

    let mut boxes = Vec::new();
    let mut boxed_tokens = 0usize;
    for (&logical, &pid) in plan.miss_logical.iter().zip(&plan.miss_blocks) {
        let (k, v) = block_head_rows(cache, layer, head, logical, pid, q.len())?;
        let n = k.len() / q.len();
        let cfg = MomentConfig { dim: q.len() };
        let b: MomentBox = pack_moment_box(&cfg, &k, &v).map_err(map_err)?;
        debug_assert_eq!(b.n_tok as usize, n);
        boxed_tokens += n;
        boxes.push(b);
    }

    let box_refs: Vec<&MomentBox> = boxes.iter().collect();
    let exact_resident = ca
        .exact_attention(q, &resident_k, &resident_v)
        .map_err(map_err)?;
    let certified = ca
        .certified_attention(q, &resident_k, &resident_v, &box_refs)
        .map_err(map_err)?;

    let bound = certified.error_bound();
    Ok(CertifiedStepOutput {
        out: certified.out,
        naive_out: exact_resident.out.iter().map(|x| *x as f32).collect(),
        log_z: certified.log_z,
        bound,
        plan_hash: plan.plan_hash,
        resident_blocks: plan.resident_blocks,
        miss_blocks: plan.miss_blocks,
        resident_tokens,
        boxed_tokens,
    })
}

/// Extract per-token rows for one head of one block, in fixed token order,
/// honoring the block's real token count (tail blocks). The token count comes
/// from the block's LOGICAL table position (`logical`) — `block_num_tokens`
/// indexes by table position while `layer_block_slice` indexes by physical
/// page offset, so the physical id (`pid`) is passed ONLY to the slice
/// accessor. A truncate + pool re-alloc gives a non-identity
/// logical_to_physical map; conflating the two silently reads another slot's
/// token count.
fn block_head_rows(
    cache: &PagedKvCache,
    layer: usize,
    head: usize,
    logical: usize,
    pid: usize,
    dim: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let (k_slice, v_slice) = cache
        .layer_block_slice(layer, pid)
        .ok_or_else(|| Error::KvCache(format!("no paged KV for layer {layer} block {pid}")))?;
    // Stride divisor is the cache's actual page size, not a hardcoded
    // BLOCK_SIZE (page size is a per-cache construction parameter).
    let stride = k_slice.len() / cache.page_size().max(1);
    if stride % dim != 0 || head * dim >= stride {
        return Err(Error::KvCache(format!(
            "block {pid} stride {stride} does not fit head {head} dim {dim}"
        )));
    }
    // Fail loud on a mismatch: a fallback default would certify the wrong
    // block contents silently.
    let n_tok = cache.block_num_tokens(logical).ok_or_else(|| {
        Error::KvCache(format!(
            "no token count for logical block {logical} (pid {pid})"
        ))
    })?;
    if n_tok == 0 || n_tok > cache.page_size() {
        return Err(Error::KvCache(format!(
            "logical block {logical} (pid {pid}) token count {n_tok} outside 1..={}",
            cache.page_size()
        )));
    }
    let mut k = Vec::with_capacity(n_tok * dim);
    let mut v = Vec::with_capacity(n_tok * dim);
    for t in 0..n_tok {
        let base = t * stride + head * dim;
        k.extend_from_slice(&k_slice[base..base + dim]);
        v.extend_from_slice(&v_slice[base..base + dim]);
    }
    Ok((k, v))
}
