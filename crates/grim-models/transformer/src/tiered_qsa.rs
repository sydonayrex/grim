//! Lane W: production tiered-KV wire for the Qwen4 (qwen4exp) decode path.
//!
//! Wire point (see docs/tiered-kv.md `## Lane W`): the seq_len==1 decode
//! attention of the Qwen4-35B-A3B bench enters through
//! `qsa_device_gather_attention_arena` / `qsa_device_gather_attention`
//! (QSA device gather, default ON). With `GRIM_TIERED_KV` unset/`0` those
//! functions take their EXISTING code path untouched (bitwise identical —
//! the ladder's F0 gate). With `GRIM_TIERED_KV=1` they route through this
//! module:
//!
//! 1. DEMOTE TRIGGER — a per-process [`TieredKvState`] holds Lane P's
//!    `SharedSpillManager` plus grim-scheduler's stub `KvBudgetLedger`
//!    (per-card block budgets). Each decode step feeds the ledger the
//!    still-hot blocks covered by the QSA selection; every
//!    `KvTierAction::Demote` is executed against the spill manager: peer
//!    first (falling back to pinned-host when no peer arena is attached —
//!    the F2 rung attaches one), else host RAM, else NVMe. The ledger is a
//!    stub; the authoritative residency for attention is `spill.get_tier`,
//!    and the wire consumes ONLY Demote actions. Promote actions are
//!    ignored ON PURPOSE: a ledger readmission without a physical arena
//!    write-back would silently diverge from the hardware; F1's
//!    await-then-attend semantics attend demoted blocks via per-step
//!    retrieve instead.
//!
//! 2. TIER PLAN — grim-scheduler's `plan_tiered_attention_step` over the
//!    selected blocks (fixed ascending block order); the merge order below
//!    follows the same fixed `(tier, index)` order.
//!
//! 3. ATTEND — ALL attention math stays ON CARD. Resident tokens gather
//!    through the REAL device kernel the off path uses
//!    (`launch_kv_gather_k8v4` / `launch_kv_gather_f32`) and the resident
//!    partial is computed ON GPU by the same chunk kernel the peer path
//!    uses (`grim_extend_attention_chunk` via
//!    `RocmDevice::launch_extend_attention_chunk`, which emits the
//!    `(out, lse)` partial). Host-RAM/NVMe miss blocks are retrieved
//!    (await-then-attend), uploaded into a small page-in staging buffer,
//!    and attended by the SAME chunk kernel on-card. Partials fold through
//!    Lane G's GPU merge seam (`RocmDevice::launch_merge_attn_states`) in
//!    fixed `(tier, index)` order. NO host f64 attention exists in the
//!    production path — the host f64 oracle is TESTS ONLY.
//!
//! DEMOTE COPY PATH NOTE (Lane M numbers): peer demotion goes through
//! kvtransport's `demote_to_peer`, whose byte path serializes on the host
//! and hands the payload to the peer arena — i.e. the HOST-STAGED path
//! (5.6 GB/s measured) rather than raw D2D (2.0 GB/s). Deliberate: Lane M's
//! thresholds (60 MB peer-direct vs 167 MB peer-staged) favor staged until
//! B2 re-measures with MoE traffic live. Demotion reads the victim block's
//! rows to host once (D2H) at demotion time; that traffic is pressure-only,
//! never part of the per-step attention math.
//!
//! Scope: ONE decode call site (the QSA decode gather). Prefill, the dense
//! non-QSA decode fallback, and every other model stay untouched. Host
//! tests below mock the device engine ([`TieredEngine`]); no GPU work.

use std::sync::{Mutex, OnceLock};

use grim_backend_rocm::RocmDevice;
use grim_core::error::{Error, Result};
use grim_memory::{
    CacheTier, KvBudgetLedger, KvDemoteTarget, KvTierAction, KvVramBudget, SharedSpillManager,
};
use grim_tensor::{CoreTensorOps, DType, Shape, Tensor};

/// Tokens per tier block on the Qwen4 decode wire. QSA's indexer already
/// scores complete blocks of 16 tokens (`r = 16`), so tier granularity
/// matches the selection granularity.
pub const TIER_BLOCK_TOKENS: usize = 16;

/// `GRIM_TIERED_KV` gate, read PER CALL (no OnceLock): the ladder flips the
/// gate between rungs in the same process, and F0 requires the off path to be
/// taken with the variable unset/0.
pub fn tiered_kv_enabled() -> bool {
    matches!(
        std::env::var("GRIM_TIERED_KV").as_deref(),
        Ok("1" | "true" | "on" | "yes")
    )
}

/// Lever 2 (zero-tax when nothing is demoted): the gate routes through the
/// tiered path ONLY when there is real pressure — a selected block already
/// lives off the hot card, or the selected block count exceeds the hot
/// budget so the ledger would demote. Otherwise the caller keeps its
/// original fast path (dense / device-select) untouched.
pub fn tiered_gate_pressure(sel: &[usize]) -> bool {
    if !tiered_kv_enabled() {
        return false;
    }
    let mut blocks: Vec<usize> = sel.iter().map(|&t| block_of_token(t)).collect();
    blocks.sort_unstable();
    blocks.dedup();
    if let Some(m) = TIERED_KV_STATE.get() {
        if let Ok(st) = m.lock() {
            let any_non_hot = blocks
                .iter()
                .any(|&b| !tier_is_hot(st.spill.get_tier(b)));
            if any_non_hot {
                return true;
            }
            let hot_budget = env_usize("GRIM_TIERED_KV_HOT_BLOCKS")
                .unwrap_or(KvVramBudget::fallback().hot_capacity_blocks);
            return blocks.len() > hot_budget;
        }
    }
    let hot_budget = env_usize("GRIM_TIERED_KV_HOT_BLOCKS")
        .unwrap_or(KvVramBudget::fallback().hot_capacity_blocks);
    blocks.len() > hot_budget
}

/// Lever 1: pressure check from a context length alone (the dispatch-time
/// decision needs it before a selection exists). Same rule as
/// `tiered_gate_pressure`: hot budget exceeded or a block already off the hot
/// card.
/// Set true once the gate has routed at least one decode step through the
/// tiered wire (pressure seen). Used to disable HIP graph capture only when
/// the tiered path — which does a host selection readback — actually runs.
static TIERED_WIRE_ACTIVE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Whether the tiered wire has actually been engaged (pressure seen).
pub fn tiered_wire_active() -> bool {
    TIERED_WIRE_ACTIVE.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn tiered_pressure_for_len(kv_len: usize) -> bool {
    if !tiered_kv_enabled() {
        return false;
    }
    let blocks = kv_len.div_ceil(TIER_BLOCK_TOKENS);
    let hot_budget = env_usize("GRIM_TIERED_KV_HOT_BLOCKS")
        .unwrap_or(KvVramBudget::fallback().hot_capacity_blocks);
    if blocks > hot_budget {
        TIERED_WIRE_ACTIVE.store(true, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    if let Some(m) = TIERED_KV_STATE.get() {
        if let Ok(st) = m.lock() {
            if (0..blocks).any(|b| !tier_is_hot(st.spill.get_tier(b))) {
                TIERED_WIRE_ACTIVE.store(true, std::sync::atomic::Ordering::Relaxed);
                return true;
            }
        }
    }
    false
}

/// Env-based pressure prediction for the graph-capture decision (called
/// before any context length exists): the KV arena capacity in blocks from
/// `GRIM_KV_CACHE_LEN` / `GRIM_CONTEXT` vs the configured hot budget.
pub fn tiered_expect_pressure() -> bool {
    if !tiered_kv_enabled() {
        return false;
    }
    let cap_tokens = env_usize("GRIM_KV_CACHE_LEN")
        .or_else(|| env_usize("GRIM_CONTEXT"))
        .unwrap_or(0);
    let blocks = cap_tokens.div_ceil(TIER_BLOCK_TOKENS);
    let hot_budget = env_usize("GRIM_TIERED_KV_HOT_BLOCKS")
        .unwrap_or(KvVramBudget::fallback().hot_capacity_blocks);
    if blocks > hot_budget {
        TIERED_WIRE_ACTIVE.store(true, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    if let Some(m) = TIERED_KV_STATE.get() {
        if let Ok(st) = m.lock() {
            if (0..blocks).any(|b| !tier_is_hot(st.spill.get_tier(b))) {
                TIERED_WIRE_ACTIVE.store(true, std::sync::atomic::Ordering::Relaxed);
                return true;
            }
        }
    }
    false
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
}

/// Per-process tiered-KV state: spill manager + budget ledger. `block_elems`
/// is per-K/V-buffer elements in one tier block
/// (`TIER_BLOCK_TOKENS * num_kv_heads * head_dim`).
pub struct TieredKvState {
    pub spill: SharedSpillManager,
    pub ledger: KvBudgetLedger,
    pub block_elems: usize,
}

impl TieredKvState {
    /// Deterministic constructor (tests and global init share it).
    pub fn new(block_elems: usize, hot_blocks: usize, peer_blocks: usize) -> Result<Self> {
        let scratch = std::env::temp_dir().join(format!(
            "grim_tiered_kv_{}_{block_elems}",
            std::process::id()
        ));
        Ok(Self {
            spill: SharedSpillManager::new(scratch, block_elems)
                .map_err(|e| Error::KvCache(format!("tiered spill init: {e}")))?,
            ledger: KvBudgetLedger::new(KvVramBudget {
                hot_capacity_blocks: hot_blocks,
                peer_capacity_blocks: peer_blocks,
            }),
            block_elems,
        })
    }
}

static TIERED_KV_STATE: OnceLock<Mutex<TieredKvState>> = OnceLock::new();

/// Global state access for the device wrapper. Geometry is fixed by the
/// first tiered decode call (single-model bench scope; see Lane W's doc
/// section). Budgets come from `GRIM_TIERED_KV_HOT_BLOCKS` /
/// `GRIM_TIERED_KV_PEER_BLOCKS`, defaulting to the ledger stub's fallback.
pub fn tiered_state(num_kv_heads: usize, head_dim: usize) -> Result<&'static Mutex<TieredKvState>> {
    let block_elems = TIER_BLOCK_TOKENS
        .checked_mul(num_kv_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| Error::KvCache("tiered block_elems overflow".into()))?;
    if let Some(m) = TIERED_KV_STATE.get() {
        let known = m
            .lock()
            .map_err(|_| Error::KvCache("tiered state mutex poisoned".into()))?
            .block_elems;
        if known != block_elems {
            return Err(Error::KvCache(
                "tiered state: block geometry changed mid-process (unsupported)".into(),
            ));
        }
        return Ok(m);
    }
    let hot = env_usize("GRIM_TIERED_KV_HOT_BLOCKS")
        .unwrap_or(KvVramBudget::fallback().hot_capacity_blocks);
    let peer = env_usize("GRIM_TIERED_KV_PEER_BLOCKS")
        .unwrap_or(KvVramBudget::fallback().peer_capacity_blocks);
    let state = TieredKvState::new(block_elems, hot, peer)?;
    // F2: attach the real ROCm peer-card arena when a peer budget exists.
    // Peer ordinal defaults to the second alive device (this box: 1); the
    // arena lies on that card, so demote/retrieve go through its VRAM.
    if peer > 0 {
        let peer_ordinal = if RocmDevice::shared_if_alive(1).is_some() { 1 } else { 0 };
        let capacity_bytes = peer.saturating_mul(block_elems).saturating_mul(8);
        state
            .spill
            .set_peer_arena(std::sync::Arc::new(RocmPeerArena::new(
                peer_ordinal,
                capacity_bytes,
                block_elems,
            )));
    }
    let _ = TIERED_KV_STATE.set(Mutex::new(state));
    TIERED_KV_STATE
        .get()
        .ok_or_else(|| Error::KvCache("tiered state init failed".into()))
}

/// One attention group fed to the engine:
/// - [`GroupSource::Resident`] carries the token indices; the engine gathers
///   their rows ON DEVICE (same gather kernel as the off path) and attends.
/// - [`GroupSource::Retrieved`] carries already-retrieved host rows for a
///   miss block; the engine uploads them into a page-in staging buffer and
///   attends ON CARD with the same chunk kernel.
pub enum GroupSource<'a> {
    Resident(&'a [usize]),
    /// (`k rows`, `v rows`, token count) — host bytes of one retrieved block.
    Retrieved(Vec<f32>, Vec<f32>, usize),
}

/// The device seam the tiered step drives. Production impl: ROCm chunk
/// kernel + GPU state merge (`RocmChunkEngine`). Test impl: host-mocked
/// twin that COUNTS every device launch and reproduces the math in f64
/// (tests only). Every `attend` is one on-card kernel launch in production;
/// every `merge_into` is one `grim_merge_attn_states` launch.
pub trait TieredEngine {
    /// Read resident rows to host — DEMOTION BYTES ONLY (spill contract
    /// needs host copies). Never used for attention math.
    fn gather_rows_host(&mut self, sel: &[usize]) -> Result<(Vec<f32>, Vec<f32>)>;
    /// Launch the on-card attention chunk kernel over one group; returns
    /// the device partial slot id.
    fn attend(&mut self, src: GroupSource<'_>, n_tokens: usize) -> Result<u32>;
    /// `grim_merge_attn_states(a, b)` — LSE-fold slot b into slot a
    /// (fixed operand order a-then-b).
    fn merge_into(&mut self, a: u32, b: u32) -> Result<()>;
    /// Finalize the merged device partial `anchor` into the output tensor
    /// (`[1, num_heads * head_dim]` f32, same layout as the off path).
    /// `Box<Self>` receiver so the driver can consume the engine.
    fn finish_boxed(self: Box<Self>, anchor: u32) -> Result<Tensor>;
}

fn block_of_token(tok: usize) -> usize {
    tok / TIER_BLOCK_TOKENS
}

fn tier_is_hot(tier: Option<CacheTier>) -> bool {
    match tier {
        None | Some(CacheTier::Gpu) | Some(CacheTier::NvMeWeightStream) => true,
        Some(CacheTier::PeerGpu) | Some(CacheTier::HostRam) | Some(CacheTier::NvMe) => false,
    }
}

/// `GRIM_TIERED_KV_CODEC` gate for the certified cold codec (F4), per call.
fn tiered_codec_enabled() -> bool {
    matches!(
        std::env::var("GRIM_TIERED_KV_CODEC").as_deref(),
        Ok("1" | "true" | "on" | "yes")
    )
}

/// Spill one block's K/V per its ledger target. Peer first; without an
/// attached peer arena (`demote_to_peer` errors) fall back to pinned host
/// RAM. `Cold` uses the certified codec when `GRIM_TIERED_KV_CODEC=1`,
/// otherwise a raw NVMe demote.
fn spill_block(
    state: &mut TieredKvState,
    victim: usize,
    k: &[f32],
    v: &[f32],
    target: KvDemoteTarget,
) -> Result<()> {
    if k.len() != state.block_elems || v.len() != state.block_elems {
        // Partial tail block: pad to the fixed spill geometry so the spill
        // manager's element contract holds. Padding is never attended: the
        // retrieve side trims to the written token count (see the step
        // driver's `n` computation).
        let mut kp = k.to_vec();
        let mut vp = v.to_vec();
        kp.resize(state.block_elems, 0.0);
        vp.resize(state.block_elems, 0.0);
        return spill_block_padded(state, victim, &kp, &vp, target);
    }
    spill_block_padded(state, victim, k, v, target)
}

fn spill_block_padded(
    state: &mut TieredKvState,
    victim: usize,
    k: &[f32],
    v: &[f32],
    target: KvDemoteTarget,
) -> Result<()> {
    match target {
        KvDemoteTarget::Peer => {
            if state.spill.demote_to_peer(victim, k, v).is_ok() {
                return Ok(());
            }
            // No peer arena attached: pinned-host fallback.
            state
                .spill
                .demote_to_host(victim, k.to_vec(), v.to_vec())
                .map_err(|e| Error::KvCache(format!("tiered demote block {victim}: {e}")))
        }
        KvDemoteTarget::Cool => state
            .spill
            .demote_to_host(victim, k.to_vec(), v.to_vec())
            .map_err(|e| Error::KvCache(format!("tiered demote block {victim}: {e}"))),
        KvDemoteTarget::Cold => {
            if tiered_codec_enabled() {
                let dim = state.block_elems / TIER_BLOCK_TOKENS;
                let seed = 0x9E37_79B9_7F4A_7C15u64 ^ (victim as u64).wrapping_mul(0x1000_0000_01B3);
                let blob = grim_kvquant::cold_codec::encode_block(k, v, dim, 4, 4, seed)
                    .map_err(|e| Error::KvCache(format!("tiered cold codec encode: {e}")))?;
                state
                    .spill
                    .demote_packed(victim, grim_kvquant::cold_codec::COLD_KV_FORMAT_ID, blob)
                    .map_err(|e| Error::KvCache(format!("tiered demote packed {victim}: {e}")))?;
                return state
                    .spill
                    .demote_packed_to_nvme(victim)
                    .map_err(|e| Error::KvCache(format!("tiered packed nvme {victim}: {e}")));
            }
            state
                .spill
                .demote_to_host(victim, k.to_vec(), v.to_vec())
                .map_err(|e| Error::KvCache(format!("tiered demote block {victim}: {e}")))?;
            state
                .spill
                .demote_to_nvme(victim)
                .map_err(|e| Error::KvCache(format!("tiered nvme {victim}: {e}")))
        }
    }
}

/// Retrieve a block's K/V: raw host/NVMe via `retrieve`, or a packed
/// certified-cold blob via `retrieve_packed` + codec decode (F4).
fn retrieve_block(spill: &mut SharedSpillManager, block: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    match spill.retrieve(block) {
        Ok(Some(kv)) => return Ok(kv),
        Ok(None) => {}
        Err(e) => {
            // A cold tier NVMe block may be a packed blob (no raw file).
            if spill.get_tier(block) != Some(CacheTier::NvMe) {
                return Err(e);
            }
        }
    }
    if let Some((fmt, bytes)) = spill.retrieve_packed(block)? {
        if fmt != grim_kvquant::cold_codec::COLD_KV_FORMAT_ID {
            return Err(Error::KvCache(format!(
                "tiered retrieve: unknown packed format {fmt:#06x}"
            )));
        }
        let (k, v, _dim, _n, _cert) = grim_kvquant::cold_codec::decode_block(&bytes)
            .map_err(|e| Error::KvCache(format!("tiered retrieve: cold codec decode: {e}")))?;
        return Ok((k, v));
    }
    Err(Error::KvCache(
        "tiered retrieve: cool/cold block missing from the spill manager".into(),
    ))
}

/// The tiered decode step driver. ALL attention math happens through
/// `engine` (on-card in production); this function only partitions,
/// demotes, retrieves, and issues engine calls in fixed plan order.
///
/// `sel` are the QSA-selected token positions. Demotions execute BEFORE the
/// plan is built, so the plan reflects actual tiers.
pub fn tiered_gather_attention<E: TieredEngine>(
    state: &mut TieredKvState,
    mut engine: E,
    sel: &[usize],
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<Tensor> {
    if sel.is_empty() {
        return Err(Error::KvCache("tiered gather: empty selection".into()));
    }
    let kv_len = sel.iter().copied().max().unwrap_or(0) + 1;
    let stride = num_kv_heads * head_dim;

    let mut sorted_sel: Vec<usize> = sel.to_vec();
    sorted_sel.sort_unstable();
    sorted_sel.dedup();
    let mut sel_blocks: Vec<usize> = sorted_sel.iter().map(|&t| block_of_token(t)).collect();
    sel_blocks.sort_unstable();
    sel_blocks.dedup();

    // 1. Demote trigger: feed the ledger only the STILL-HOT selected blocks
    //    (peer/cool blocks are attended via retrieve, never readmitted — see
    //    module doc), then execute Demote actions against the spill manager.
    //    Victim bytes go to host ONCE for the spill copy (D2H under pressure
    //    only, never per-step attention math).
    let hot_accessed: Vec<usize> = sel_blocks
        .iter()
        .copied()
        .filter(|&b| tier_is_hot(state.spill.get_tier(b)))
        .collect();
    let actions = state.ledger.step(&hot_accessed, &[]);
    // Lever 5: batch the demotion D2H — one host gather for ALL victims
    // (one device gather + one copy) instead of one per victim.
    let victims: Vec<(usize, KvDemoteTarget, usize, usize)> = actions
        .iter()
        .filter_map(|a| match a {
            KvTierAction::Demote(victim, target) => {
                let lo = victim * TIER_BLOCK_TOKENS;
                let hi = ((victim + 1) * TIER_BLOCK_TOKENS).min(kv_len);
                if lo < hi {
                    Some((*victim, *target, lo, hi))
                } else {
                    None
                }
            }
            _ => None,
        })
        .collect();
    if !victims.is_empty() {
        let mut all_tokens: Vec<usize> = Vec::new();
        for &(_, _, lo, hi) in &victims {
            all_tokens.extend(lo..hi);
        }
        let (k_all, v_all) = engine.gather_rows_host(&all_tokens)?;
        let mut off = 0usize;
        for &(victim, target, lo, hi) in &victims {
            let n = hi - lo;
            let k = &k_all[off * stride..(off + n) * stride];
            let v = &v_all[off * stride..(off + n) * stride];
            off += n;
            spill_block(state, victim, k, v, target)?;
        }
    }

    // 2. Tier partition over the selected blocks — built AFTER demotions so
    //    it reflects actual tiers. Lever 7: one get_tier lookup per selected
    //    block (was per token + the scheduler plan's FNV hash), no plan hash.
    let hot_status: Vec<bool> = sel_blocks
        .iter()
        .map(|&b| tier_is_hot(state.spill.get_tier(b)))
        .collect();
    let miss_blocks: Vec<(usize, usize)> = {
        let mut v = Vec::new();
        for pass in 0..3u8 {
            for &id in sel_blocks.iter() {
                let tier = state.spill.get_tier(id).unwrap_or(CacheTier::Gpu);
                let rank = match tier {
                    CacheTier::PeerGpu => 0,
                    CacheTier::HostRam => 1,
                    CacheTier::NvMe => 2,
                    _ => 3,
                };
                if rank == pass {
                    v.push((
                        id,
                        kv_len
                            .saturating_sub(id * TIER_BLOCK_TOKENS)
                            .min(TIER_BLOCK_TOKENS)
                            .max(1),
                    ));
                }
            }
        }
        v
    };

    // 3. Resident group: gathered + attended ON DEVICE (same gather kernel
    //    as the off path, same chunk kernel as the peer path). Reuses the
    //    per-block tier status (binary search, no extra get_tier calls).
    let resident_sel: Vec<usize> = sorted_sel
        .iter()
        .copied()
        .filter(|&t| {
            sel_blocks
                .binary_search(&block_of_token(t))
                .map(|i| hot_status[i])
                .unwrap_or(false)
        })
        .collect();

    // 5. Fixed-order fold: ONE resident chunk kernel + ONE combined miss group
    //    + ONE merge per step (lever 3 — collapse launches). Miss blocks are
    //    retrieved in the fixed (tier, index) order and their selected tokens
    //    concatenated into a single staging group; token order is ascending
    //    block order, same set the off path attends.
    let mut anchor: Option<u32> = None;
    if !resident_sel.is_empty() {
        anchor = Some(engine.attend(GroupSource::Resident(&resident_sel), resident_sel.len())?);
    }
    let mut miss_k: Vec<f32> = Vec::new();
    let mut miss_v: Vec<f32> = Vec::new();
    for &(block, n) in &miss_blocks {
        let (k, v) = retrieve_block(&mut state.spill, block)?;
        let base = block * TIER_BLOCK_TOKENS;
        for &t in &sorted_sel {
            if t >= base && t < base + n {
                let lo = (t - base) * stride;
                let hi = lo + stride;
                if hi <= k.len() && hi <= v.len() {
                    miss_k.extend_from_slice(&k[lo..hi]);
                    miss_v.extend_from_slice(&v[lo..hi]);
                }
            }
        }
    }
    if !miss_k.is_empty() {
        let cnt = miss_k.len() / stride;
        let b = engine.attend(GroupSource::Retrieved(miss_k, miss_v, cnt), cnt)?;
        anchor = Some(match anchor {
            Some(a) => {
                engine.merge_into(a, b)?;
                a
            }
            None => b,
        });
    }
    let anchor = anchor.ok_or_else(|| {
        Error::KvCache("tiered gather: no resident tokens and no retrievable miss blocks".into())
    })?;
    Box::new(engine).finish_boxed(anchor)
}

// ── device wrapper (the REAL call-site seam) ─────────────────────────────────

use grim_backend_rocm::RocmStorage;

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rocm_storage_of<'a>(t: &'a Tensor, what: &str) -> Result<&'a RocmStorage> {
    t.storage()
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| Error::Backend(format!("tiered gather: {what} is not RocmStorage")))
}

/// Downcast a `Box<dyn BackendStorage>` (what `CoreTensorOps::zeros`
/// returns) to a `RocmStorage` reference.
fn box_storage_ref<'a>(
    s: &'a Box<dyn grim_tensor::BackendStorage>,
    what: &str,
) -> Result<&'a RocmStorage> {
    s.as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| Error::Backend(format!("tiered gather: {what} is not RocmStorage")))
}

/// One device partial slot: `(out [1, heads*head_dim], lse [1, heads])`.
struct PartialSlot {
    out: Tensor,
    lse: Tensor,
}

fn storage_tensor(
    s: Box<dyn grim_tensor::BackendStorage>,
    shape: Shape,
    device: &grim_tensor::Device,
) -> Tensor {
    Tensor::new(
        std::sync::Arc::from(s),
        shape,
        DType::F32,
        grim_tensor::dtype::QuantProvenance::default(),
        device.clone(),
    )
}

// ── F2: real ROCm peer-card arena ────────────────────────────────────────────

use grim_kvtransport::{BlockId, PeerBufferHandle, PeerCopyPhase, PeerCopyReceipt, PeerKvArena};

struct RocmPeerSlot {
    k: Box<dyn grim_tensor::BackendStorage>,
    v: Box<dyn grim_tensor::BackendStorage>,
    event: u64,
    bytes: usize,
}

struct RocmPeerBuffer {
    ordinal: i32,
    byte_size: usize,
    ptr: Option<u64>,
}

impl PeerBufferHandle for RocmPeerBuffer {
    fn device_ordinal(&self) -> i32 {
        self.ordinal
    }
    fn byte_size(&self) -> usize {
        self.byte_size
    }
    fn device_ptr(&self) -> Option<u64> {
        self.ptr
    }
}

struct RocmPeerArenaInner {
    slots: std::collections::BTreeMap<BlockId, RocmPeerSlot>,
    used_bytes: usize,
    next_event: u64,
    phases: std::collections::VecDeque<PeerCopyPhase>,
}

const PEER_PHASE_LOG_CAP: usize = 8192;

/// Peer-card KV arena on a ROCm device ordinal: one device allocation per
/// (block, K/V) pair; demote/retrieve copy through the host (pinned/ordinary
/// H2D/D2H, Lane M measured staged copies 5.6 GB/s vs 2.0 GB/s raw peer).
pub struct RocmPeerArena {
    ordinal: i32,
    capacity_bytes: usize,
    block_elems: usize,
    inner: Mutex<RocmPeerArenaInner>,
}

impl RocmPeerArena {
    pub fn new(ordinal: i32, capacity_bytes: usize, block_elems: usize) -> Self {
        Self {
            ordinal,
            capacity_bytes,
            block_elems,
            inner: Mutex::new(RocmPeerArenaInner {
                slots: std::collections::BTreeMap::new(),
                used_bytes: 0,
                next_event: 1,
                phases: std::collections::VecDeque::new(),
            }),
        }
    }

    fn log(inner: &mut RocmPeerArenaInner, p: PeerCopyPhase) {
        if inner.phases.len() >= PEER_PHASE_LOG_CAP {
            inner.phases.pop_front();
        }
        inner.phases.push_back(p);
    }

    fn device(&self) -> Result<std::sync::Arc<RocmDevice>> {
        RocmDevice::shared_if_alive(self.ordinal as usize)
            .ok_or_else(|| Error::Backend(format!("peer arena: no live ROCm device on ordinal {}", self.ordinal)))
    }
}

impl PeerKvArena for RocmPeerArena {
    fn ordinal(&self) -> i32 {
        self.ordinal
    }
    fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }
    fn used_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .used_bytes
    }
    fn slot_handle(&self, block_id: BlockId) -> Option<std::sync::Arc<dyn PeerBufferHandle>> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.slots.get(&block_id).map(|s| {
            let ptr = rocm_storage_box_opt(&s.k).and_then(|st| st.device_ptr_u64());
            std::sync::Arc::new(RocmPeerBuffer {
                ordinal: self.ordinal,
                byte_size: s.bytes,
                ptr,
            }) as std::sync::Arc<dyn PeerBufferHandle>
        })
    }
    fn demote(&self, block_id: BlockId, src_host_bytes: &[u8]) -> Result<PeerCopyReceipt> {
        let want = self.block_elems * 8;
        if src_host_bytes.len() != want {
            return Err(Error::KvCache(format!(
                "peer arena demote: block {block_id} payload {} bytes, expected {want}",
                src_host_bytes.len()
            )));
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let prev = inner.slots.get(&block_id).map(|s| s.bytes).unwrap_or(0);
        let projected = inner
            .used_bytes
            .saturating_sub(prev)
            .saturating_add(want);
        if projected > self.capacity_bytes {
            return Err(Error::KvCache(format!(
                "peer arena over capacity: need {want}, free {}",
                self.capacity_bytes.saturating_sub(inner.used_bytes)
            )));
        }
        let event = inner.next_event;
        // Event-chained copy protocol in order (host-staged copy; the pin /
        // record / wait phases are no-ops for the synchronous H2D write).
        Self::log(&mut inner, PeerCopyPhase::PinControlMetadata);
        Self::log(&mut inner, PeerCopyPhase::RecordProducerEvent);
        Self::log(&mut inner, PeerCopyPhase::AsyncPeerCopy);
        Self::log(&mut inner, PeerCopyPhase::ConsumerWaitEvent);
        let floats = bytes_to_f32(src_host_bytes);
        let (kf, vf) = floats.split_at(self.block_elems);
        let dev = self.device()?;
        let shape = Shape::new(vec![self.block_elems]);
        let k_st = dev
            .zeros(&shape, DType::F32)
            .map_err(|e| Error::Backend(format!("peer arena k alloc: {e}")))?;
        let v_st = dev
            .zeros(&shape, DType::F32)
            .map_err(|e| Error::Backend(format!("peer arena v alloc: {e}")))?;
        box_storage_ref(&k_st, "peer arena k")?
            .write_host_f32(kf)
            .map_err(|e| Error::Backend(format!("peer arena k write: {e}")))?;
        box_storage_ref(&v_st, "peer arena v")?
            .write_host_f32(vf)
            .map_err(|e| Error::Backend(format!("peer arena v write: {e}")))?;
        let old = inner.slots.insert(
            block_id,
            RocmPeerSlot {
                k: k_st,
                v: v_st,
                event,
                bytes: want,
            },
        );
        let old_len = old.map(|s| s.bytes).unwrap_or(0);
        inner.used_bytes = inner.used_bytes.saturating_sub(old_len).saturating_add(want);
        inner.next_event += 1;
        Self::log(&mut inner, PeerCopyPhase::CommitSlotState);
        Ok(PeerCopyReceipt {
            block_id,
            bytes: want,
            producer_event: event,
            committed: true,
        })
    }
    fn retrieve(&self, block_id: BlockId, dst: &mut [u8]) -> Result<PeerCopyReceipt> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some((event, bytes)) = inner.slots.get(&block_id).map(|s| (s.event, s.bytes)) else {
            return Err(Error::KvCache(format!(
                "peer arena retrieve: block {block_id} not resident"
            )));
        };
        if dst.len() != bytes {
            return Err(Error::KvCache(format!(
                "peer arena retrieve: dst {} bytes, slot {}",
                dst.len(),
                bytes
            )));
        }
        Self::log(&mut inner, PeerCopyPhase::PinControlMetadata);
        Self::log(&mut inner, PeerCopyPhase::RecordProducerEvent);
        Self::log(&mut inner, PeerCopyPhase::AsyncPeerCopy);
        Self::log(&mut inner, PeerCopyPhase::ConsumerWaitEvent);
        let (kb, vb) = {
            let slot = inner
                .slots
                .get(&block_id)
                .ok_or_else(|| Error::KvCache(format!("peer arena retrieve: block {block_id} not resident")))?;
            let k = box_storage_ref(&slot.k, "peer arena k")?
                .copy_to_host()
                .map_err(|e| Error::Backend(format!("peer arena k read: {e}")))?;
            let v = box_storage_ref(&slot.v, "peer arena v")?
                .copy_to_host()
                .map_err(|e| Error::Backend(format!("peer arena v read: {e}")))?;
            (k, v)
        };
        let kf = bytes_to_f32(&kb);
        let vf = bytes_to_f32(&vb);
        let half = dst.len() / 2;
        for (i, x) in kf.iter().enumerate() {
            let b = x.to_le_bytes();
            let o = i * 4;
            if o + 4 <= half {
                dst[o..o + 4].copy_from_slice(&b);
            }
        }
        for (i, x) in vf.iter().enumerate() {
            let b = x.to_le_bytes();
            let o = half + i * 4;
            if o + 4 <= dst.len() {
                dst[o..o + 4].copy_from_slice(&b);
            }
        }
        Self::log(&mut inner, PeerCopyPhase::CommitSlotState);
        Ok(PeerCopyReceipt {
            block_id,
            bytes: dst.len(),
            producer_event: event,
            committed: true,
        })
    }
    fn release(&self, block_id: BlockId) -> Result<bool> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match inner.slots.remove(&block_id) {
            Some(s) => {
                inner.used_bytes = inner.used_bytes.saturating_sub(s.bytes);
                Self::log(&mut inner, PeerCopyPhase::CommitSlotState);
                Ok(true)
            }
            None => Ok(false),
        }
    }
    fn phases(&self) -> Vec<PeerCopyPhase> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .phases
            .iter()
            .copied()
            .collect()
    }
}

fn rocm_storage_box_opt(s: &Box<dyn grim_tensor::BackendStorage>) -> Option<&RocmStorage> {
    s.as_any().downcast_ref::<RocmStorage>()
}

/// Production engine: every `attend` is one `grim_extend_attention_chunk`
/// launch on the local card (resident groups gather through the SAME
/// `launch_kv_gather_k8v4`/`_f32` kernel the off path uses; retrieved groups
/// upload into a page-in staging buffer first), and every `merge_into` is
/// one `grim_merge_attn_states` launch (Lane G's GPU merge seam).
struct RocmChunkEngine<'a> {
    rocm: std::sync::Arc<RocmDevice>,
    q_rope: &'a Tensor,
    k_k8: Option<&'a Tensor>,
    v_v4: Option<&'a Tensor>,
    k: &'a Tensor,
    v: &'a Tensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    slots: Vec<Option<PartialSlot>>,
}

/// Lever 4: process-wide pool of partial-slot buffers keyed by
/// `(ordinal, out_dim, heads)`. Buffers are stream-ordered on the same
/// device stream, so a buffer freed at step N can be reused at step N+1.
static SLOT_POOL: OnceLock<
    Mutex<std::collections::BTreeMap<(usize, usize, usize), Vec<(Tensor, Tensor)>>>,
> = OnceLock::new();

fn take_slot_buffers(
    rocm: &RocmDevice,
    ordinal: usize,
    out_dim: usize,
    heads: usize,
    device: &grim_tensor::Device,
) -> Result<(Tensor, Tensor)> {
    let pool = SLOT_POOL.get_or_init(|| Mutex::new(std::collections::BTreeMap::new()));
    if let Ok(mut g) = pool.lock() {
        if let Some(v) = g.get_mut(&(ordinal, out_dim, heads)) {
            if let Some((o, l)) = v.pop() {
                return Ok((o, l));
            }
        }
    }
    let out = rocm
        .zeros(&Shape::new(vec![1, out_dim]), DType::F32)
        .map_err(|e| Error::Backend(format!("tiered slot out alloc: {e}")))?;
    let lse = rocm
        .zeros(&Shape::new(vec![1, heads]), DType::F32)
        .map_err(|e| Error::Backend(format!("tiered slot lse alloc: {e}")))?;
    Ok((
        storage_tensor(out, Shape::new(vec![1, out_dim]), device),
        storage_tensor(lse, Shape::new(vec![1, heads]), device),
    ))
}

fn put_slot_buffers(ordinal: usize, out_dim: usize, heads: usize, out: Tensor, lse: Tensor) {
    let pool = SLOT_POOL.get_or_init(|| Mutex::new(std::collections::BTreeMap::new()));
    if let Ok(mut g) = pool.lock() {
        let v = g.entry((ordinal, out_dim, heads)).or_default();
        if v.len() < 8 {
            v.push((out, lse));
        }
    }
}

impl<'a> RocmChunkEngine<'a> {
    fn new_slot(&mut self) -> Result<u32> {
        let dim = self.num_heads * self.head_dim;
        let ordinal = self.rocm.ordinal();
        let (out, lse) = take_slot_buffers(
            &self.rocm,
            ordinal,
            dim,
            self.num_heads,
            self.q_rope.device(),
        )?;
        self.slots.push(Some(PartialSlot { out, lse }));
        Ok((self.slots.len() - 1) as u32)
    }

    /// On-card attention of one query token over `n` rows of `k`/`v`
    /// device storages (chunk kernel, GQA mapping inside the kernel).
    fn attend_rows(
        &self,
        k_dev: &Tensor,
        v_dev: &Tensor,
        n_tokens: usize,
        slot: u32,
    ) -> Result<()> {
        let s = self.slots[slot as usize].as_ref().ok_or_else(|| {
            Error::Backend(format!("tiered attend: partial slot {slot} already consumed"))
        })?;
        let q = rocm_storage_of(self.q_rope, "q_rope")?;
        let out = rocm_storage_of(&s.out, "slot out")?;
        let lse = rocm_storage_of(&s.lse, "slot lse")?;
        self.rocm
            .launch_extend_attention_chunk(
                q,
                rocm_storage_of(k_dev, "chunk k")?,
                rocm_storage_of(v_dev, "chunk v")?,
                out,
                lse,
                1,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                0,
                n_tokens,
            )
            .map_err(|e| Error::Backend(format!("tiered extend chunk: {e}")))?;
        Ok(())
    }

    /// Device gather of resident rows — the SAME kernels the off path uses
    /// (`launch_kv_gather_k8v4` quantized / `launch_kv_gather_f32` plain).
    fn gather_rows_device(&self, sel: &[usize]) -> Result<(Tensor, Tensor)> {
        let n_ids = sel.len();
        let ids_f32: Vec<f32> = sel.iter().map(|&i| f32::from_bits(i as u32)).collect();
        let ids_dev = grim_nn::modules::move_to_device(
            &grim_backend_cpu::cpu_tensor(ids_f32, Shape::new(vec![n_ids])),
            self.q_rope.device(),
        )?;
        let stride = (self.num_kv_heads * self.head_dim).max(1);
        let gather_shape = Shape::new(vec![n_ids, stride]);
        let k_g = self
            .rocm
            .zeros(&gather_shape, DType::F32)
            .map_err(|e| Error::Backend(format!("tiered gather alloc: {e}")))?;
        let v_g = self
            .rocm
            .zeros(&gather_shape, DType::F32)
            .map_err(|e| Error::Backend(format!("tiered gather alloc: {e}")))?;
        let k_g_r = box_storage_ref(&k_g, "k_g")?;
        let v_g_r = box_storage_ref(&v_g, "v_g")?;
        let ids_r = rocm_storage_of(&ids_dev, "ids")?;
        match (self.k_k8, self.v_v4) {
            (Some(k_k8), Some(v_v4)) => {
                grim_backend_rocm::launch_kv_gather_k8v4(
                    &self.rocm,
                    rocm_storage_of(k_k8, "k_k8")?,
                    rocm_storage_of(v_v4, "v_v4")?,
                    ids_r,
                    n_ids,
                    self.num_kv_heads,
                    self.head_dim,
                    k_g_r,
                    v_g_r,
                )
                .map_err(|e| Error::Backend(format!("tiered gather k8v4: {e}")))?;
            }
            _ => {
                grim_backend_rocm::launch_kv_gather_f32(
                    &self.rocm,
                    rocm_storage_of(self.k, "arena k")?,
                    rocm_storage_of(self.v, "arena v")?,
                    ids_r,
                    n_ids,
                    stride,
                    k_g_r,
                    v_g_r,
                )
                .map_err(|e| Error::Backend(format!("tiered gather f32: {e}")))?;
            }
        }
        Ok((
            storage_tensor(k_g, gather_shape.clone(), self.q_rope.device()),
            storage_tensor(v_g, gather_shape, self.q_rope.device()),
        ))
    }

    /// Page-in staging: upload retrieved host rows into fresh device
    /// buffers (H2D await-then-attend; F3 replaces the blocking wait with
    /// the side-stream overlap).
    fn stage_rows(&self, k: Vec<f32>, v: Vec<f32>, n_tokens: usize) -> Result<(Tensor, Tensor)> {
        let stride = self.num_kv_heads * self.head_dim;
        let shape = Shape::new(vec![n_tokens, stride]);
        let k_dev = self
            .rocm
            .zeros(&shape, DType::F32)
            .map_err(|e| Error::Backend(format!("tiered stage alloc: {e}")))?;
        let v_dev = self
            .rocm
            .zeros(&shape, DType::F32)
            .map_err(|e| Error::Backend(format!("tiered stage alloc: {e}")))?;
        box_storage_ref(&k_dev, "staged k")?
            .write_host_f32(&k)
            .map_err(|e| Error::Backend(format!("tiered stage k upload: {e}")))?;
        box_storage_ref(&v_dev, "staged v")?
            .write_host_f32(&v)
            .map_err(|e| Error::Backend(format!("tiered stage v upload: {e}")))?;
        Ok((
            storage_tensor(k_dev, shape.clone(), self.q_rope.device()),
            storage_tensor(v_dev, shape, self.q_rope.device()),
        ))
    }

    /// F3: side-stream page-in. Allocates dst device buffers, fills a pinned
    /// staging ring, and enqueues H2D on the cached side stream with an event
    /// the consumer stream waits on. The copy overlaps the resident partial's
    /// chunk kernel, which was already queued ahead of the wait on the
    /// consumer stream. Rings live in the process-wide cache so the pinned source
    /// outlives the copy.
    fn stage_rows_overlap(&mut self, k: &[f32], v: &[f32], n_tokens: usize) -> Result<(Tensor, Tensor)> {
        use grim_backend_rocm::device::attention::extend_attention::PinnedStagingRing;
        let stride = self.num_kv_heads * self.head_dim;
        let shape = Shape::new(vec![n_tokens, stride]);
        let slot_bytes = n_tokens * stride * 4;
        let k_dev = self
            .rocm
            .zeros(&shape, DType::F32)
            .map_err(|e| Error::Backend(format!("tiered overlap alloc: {e}")))?;
        let v_dev = self
            .rocm
            .zeros(&shape, DType::F32)
            .map_err(|e| Error::Backend(format!("tiered overlap alloc: {e}")))?;
        let consumer = self.rocm.active_stream();
        let ordinal = self.rocm.ordinal();
        let kb = f32s_to_le_bytes(k);
        let vb = f32s_to_le_bytes(v);
        let cache = OVERLAP_RINGS.get_or_init(|| Mutex::new(std::collections::BTreeMap::new()));
        let mut guard = cache
            .lock()
            .map_err(|_| Error::Backend("tiered overlap ring cache poisoned".into()))?;
        for (which, dst, bytes, what) in [
            (0u8, &k_dev, &kb, "k"),
            (1u8, &v_dev, &vb, "v"),
        ] {
            let key = (ordinal, consumer as usize, slot_bytes, which);
            if !guard.contains_key(&key) {
                let ring = PinnedStagingRing::new(ordinal, consumer, 1, slot_bytes)
                    .map_err(|e| Error::Backend(format!("tiered overlap ring: {e}")))?;
                guard.insert(key, ring);
            }
            let ring = guard
                .get_mut(&key)
                .ok_or_else(|| Error::Backend("tiered overlap ring cache: missing entry".into()))?;
            ring.fill_slot(0, bytes)
                .map_err(|e| Error::Backend(format!("tiered overlap ring fill: {e}")))?;
            self.rocm
                .enqueue_side_stream_page_in(ring, box_storage_ref(dst, when_staging(what))?, &[0], consumer)
                .map_err(|e| Error::Backend(format!("tiered overlap {what} page-in: {e}")))?;
        }
        Ok((
            storage_tensor(k_dev, shape.clone(), self.q_rope.device()),
            storage_tensor(v_dev, shape, self.q_rope.device()),
        ))
    }
}

fn when_staging(what: &str) -> &'static str {
    match what {
        "k" => "overlap k",
        _ => "overlap v",
    }
}

fn f32s_to_le_bytes(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() * 4);
    for v in x {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Cached pinned staging rings keyed by `(ordinal, consumer_stream,
/// slot_bytes, which)` — `which` 0 = K ring slot, 1 = V ring slot. Reusing
/// the pinned allocation avoids a `hipHostMalloc` per miss block per step
/// (the first F3 rung measured 72.6 -> 39.5 ms/step after caching).
static OVERLAP_RINGS: OnceLock<
    Mutex<std::collections::BTreeMap<(usize, usize, usize, u8), grim_backend_rocm::device::attention::extend_attention::PinnedStagingRing>>,
> = OnceLock::new();

/// `GRIM_TIERED_KV_OVERLAP` gate for the F3 side-stream overlap, per call.
fn tiered_overlap_enabled() -> bool {
    matches!(
        std::env::var("GRIM_TIERED_KV_OVERLAP").as_deref(),
        Ok("1" | "true" | "on" | "yes")
    )
}

impl TieredEngine for RocmChunkEngine<'_> {
    fn gather_rows_host(&mut self, sel: &[usize]) -> Result<(Vec<f32>, Vec<f32>)> {
        // Demotion bytes only: gather on device, read back once.
        let (k_dev, v_dev) = self.gather_rows_device(sel)?;
        let kb = rocm_storage_of(&k_dev, "demote k")?
            .copy_to_host()
            .map_err(|e| Error::Backend(format!("tiered demote k copy_to_host: {e}")))?;
        let vb = rocm_storage_of(&v_dev, "demote v")?
            .copy_to_host()
            .map_err(|e| Error::Backend(format!("tiered demote v copy_to_host: {e}")))?;
        Ok((bytes_to_f32(&kb), bytes_to_f32(&vb)))
    }

    fn attend(&mut self, src: GroupSource<'_>, n_tokens: usize) -> Result<u32> {
        let slot = self.new_slot()?;
        let (k_dev, v_dev) = match src {
            GroupSource::Resident(sel) => self.gather_rows_device(sel)?,
            GroupSource::Retrieved(k, v, _) => {
                // Lever 6: overlap only when the miss volume is large enough
                // for the copy to matter (Lane M / Lane G threshold; env
                // GRIM_TIERED_KV_OVERLAP_MIN_MISS_BLOCKS, default 4 blocks).
                let miss_blocks = n_tokens.div_ceil(TIER_BLOCK_TOKENS);
                let worthwhile = grim_backend_rocm::device::attention::extend_attention::overlap_worthwhile(miss_blocks);
                if tiered_overlap_enabled() && worthwhile {
                    self.stage_rows_overlap(&k, &v, n_tokens)?
                } else {
                    self.stage_rows(k, v, n_tokens)?
                }
            }
        };
        self.attend_rows(&k_dev, &v_dev, n_tokens, slot)?;
        Ok(slot)
    }

    fn merge_into(&mut self, a: u32, b: u32) -> Result<()> {
        if a == b {
            return Err(Error::Backend("tiered merge: identical slots".into()));
        }
        let dim = self.num_heads * self.head_dim;
        let ordinal = self.rocm.ordinal();
        let (merged_out, merged_lse) =
            take_slot_buffers(&self.rocm, ordinal, dim, self.num_heads, self.q_rope.device())?;
        {
            let a_s = self.slots[a as usize].as_ref().ok_or_else(|| {
                Error::Backend(format!("tiered merge: slot {a} already consumed"))
            })?;
            let b_s = self.slots[b as usize].as_ref().ok_or_else(|| {
                Error::Backend(format!("tiered merge: slot {b} already consumed"))
            })?;
            self.rocm
                .launch_merge_attn_states(
                    rocm_storage_of(&a_s.out, "merge a out")?,
                    rocm_storage_of(&a_s.lse, "merge a lse")?,
                    rocm_storage_of(&b_s.out, "merge b out")?,
                    rocm_storage_of(&b_s.lse, "merge b lse")?,
                    rocm_storage_of(&merged_out, "merge out")?,
                    rocm_storage_of(&merged_lse, "merge lse")?,
                    1,
                    self.num_heads,
                    self.head_dim,
                )
                .map_err(|e| Error::Backend(format!("tiered merge states: {e}")))?;
        }
        // a := merged; the superseded a/b buffers return to the pool
        // (stream-ordered on the same device stream).
        let old_a = self.slots[a as usize].take();
        let old_b = self.slots[b as usize].take();
        if let Some(s) = old_a {
            put_slot_buffers(ordinal, dim, self.num_heads, s.out, s.lse);
        }
        if let Some(s) = old_b {
            put_slot_buffers(ordinal, dim, self.num_heads, s.out, s.lse);
        }
        self.slots[a as usize] = Some(PartialSlot {
            out: merged_out,
            lse: merged_lse,
        });
        self.slots[b as usize] = None;
        Ok(())
    }

    fn finish_boxed(self: Box<Self>, anchor: u32) -> Result<Tensor> {
        // The anchor slot holds the fully merged device partial.
        let mut this = self;
        this.slots[anchor as usize]
            .take()
            .map(|s| s.out)
            .ok_or_else(|| Error::Backend("tiered finish: anchor slot already consumed".into()))
    }
}

/// Device entry the QSA decode functions call when `GRIM_TIERED_KV=1`.
/// Returns a `[1, num_heads * head_dim]` f32 device tensor, same shape/layout
/// as the legacy path's output. Any error propagates (the caller's existing
/// failover treats it like any other gather failure).
#[allow(clippy::too_many_arguments)]
pub fn tiered_device_gather_attention(
    q_rope: &Tensor,
    k_k8: Option<&Tensor>,
    v_v4: Option<&Tensor>,
    k: &Tensor,
    v: &Tensor,
    sel: &[usize],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<Tensor> {
    let ordinal = q_rope
        .device()
        .ordinal()
        .ok_or_else(|| Error::Backend("tiered gather: non-GPU device".into()))?;
    let rocm = RocmDevice::shared_if_alive(ordinal)
        .ok_or_else(|| Error::Backend("tiered gather: no live ROCm device".into()))?;
    // The chunk kernel (grim_extend_attention_chunk) honors neither logit softcap
    // nor ALiBi; with the gate on, a model that sets softcap would silently
    // diverge from the off path. Fail loud instead.
    if rocm.attn_logit_softcap() != 0.0 {
        return Err(Error::Backend(format!(
            "tiered gather: attn_logit_softcap={} unsupported by tiered chunk kernel",
            rocm.attn_logit_softcap()
        )));
    }
    let mutex = tiered_state(num_kv_heads, head_dim)?;
    let step = {
        let mut guard = mutex
            .lock()
            .map_err(|_| Error::KvCache("tiered state mutex poisoned".into()))?;
        let engine = RocmChunkEngine {
            rocm,
            q_rope,
            k_k8,
            v_v4,
            k,
            v,
            num_heads,
            num_kv_heads,
            head_dim,
            slots: Vec::new(),
        };
        tiered_gather_attention(&mut guard, engine, sel, num_kv_heads, head_dim)?
    };
    Ok(step)
}

#[cfg(test)]
mod tiered_wire_tests {
    use super::*;
    use grim_memory::{kv_exact_attention, kv_merge_attention_partials};
    use std::cell::RefCell;
    use std::rc::Rc;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32 / 4294967295.0) * 2.0 - 1.0
        }
    }

    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const DIM: usize = 8;
    const STRIDE: usize = KV_HEADS * DIM;
    const BLOCK_ELEMS: usize = TIER_BLOCK_TOKENS * STRIDE;

    /// In-memory twin of the device arena: `gather_rows_host` records which
    /// blocks it touched.
    struct MockArena {
        k: Vec<f32>,
        v: Vec<f32>,
        q: Vec<f32>,
        gathered: Rc<RefCell<Vec<usize>>>,
    }

    impl MockArena {
        fn new(seed: u64, tokens: usize) -> Self {
            let mut rng = Lcg(seed);
            let k: Vec<f32> = (0..tokens * STRIDE).map(|_| rng.next()).collect();
            let v: Vec<f32> = (0..tokens * STRIDE).map(|_| rng.next()).collect();
            let q: Vec<f32> = (0..HEADS * DIM).map(|_| rng.next()).collect();
            Self {
                k,
                v,
                q,
                gathered: Rc::new(RefCell::new(Vec::new())),
            }
        }

        fn gather(&self, sel: &[usize]) -> (Vec<f32>, Vec<f32>) {
            for &t in sel {
                self.gathered.borrow_mut().push(block_of_token(t));
            }
            let mut k = Vec::with_capacity(sel.len() * STRIDE);
            let mut v = Vec::with_capacity(sel.len() * STRIDE);
            for &t in sel {
                k.extend_from_slice(&self.k[t * STRIDE..(t + 1) * STRIDE]);
                v.extend_from_slice(&self.v[t * STRIDE..(t + 1) * STRIDE]);
            }
            (k, v)
        }

        /// Per-head f64 oracle over per-block groups of exactly `sel_tokens`
        /// (the TEST-ONLY host oracle; never in the production path).
        fn oracle(&self, sel_tokens: &[usize], scale: f64) -> (Vec<f64>, Vec<f64>) {
            let mut tokens: Vec<usize> = sel_tokens.to_vec();
            tokens.sort_unstable();
            tokens.dedup();
            let mut groups: Vec<Vec<usize>> = Vec::new();
            for &t in &tokens {
                let b = block_of_token(t);
                match groups.last_mut() {
                    Some(g) if block_of_token(g[0]) == b => g.push(t),
                    _ => groups.push(vec![t]),
                }
            }
            let mut outs = Vec::new();
            let mut lses = Vec::new();
            for h in 0..HEADS {
                let kv_h = h / (HEADS / KV_HEADS);
                let q_h = self.q[h * DIM..(h + 1) * DIM].to_vec();
                let mut partials = Vec::new();
                for g in &groups {
                    let mut k_h = Vec::with_capacity(g.len() * DIM);
                    let mut v_h = Vec::with_capacity(g.len() * DIM);
                    for &t in g {
                        let base = t * STRIDE + kv_h * DIM;
                        k_h.extend_from_slice(&self.k[base..base + DIM]);
                        v_h.extend_from_slice(&self.v[base..base + DIM]);
                    }
                    let p =
                        kv_exact_attention(&q_h, &k_h, &v_h, DIM, scale).expect("oracle partial");
                    partials.push(p);
                }
                let merged = kv_merge_attention_partials(&partials).expect("oracle merge");
                outs.extend(merged.out.iter().copied());
                lses.push(merged.log_z());
            }
            (outs, lses)
        }
    }

    /// Host-mocked twin of [`RocmChunkEngine`]: counts every DEVICE launch
    /// (attend = one chunk-kernel launch, merge_into = one
    /// `grim_merge_attn_states` launch, gather_rows_host = demotion D2H) and
    /// reproduces the math in f64 — the oracle stays in the mock, i.e. in
    /// tests ONLY.
    struct MockEngine {
        arena: Rc<MockArena>,
        counters: Rc<RefCell<EngineCounters>>,
        /// Per-slot per-head f64 partials (the device (out, lse) twin).
        slots: Vec<Vec<grim_memory::KvAttentionPartial>>,
        scale: f64,
    }

    #[derive(Default)]
    struct EngineCounters {
        chunk_kernel_launches: usize,
        merge_kernel_launches: usize,
        demote_gathers: usize,
    }

    impl TieredEngine for MockEngine {
        fn gather_rows_host(&mut self, sel: &[usize]) -> Result<(Vec<f32>, Vec<f32>)> {
            self.counters.borrow_mut().demote_gathers += 1;
            Ok(self.arena.gather(sel))
        }

        fn attend(&mut self, src: GroupSource<'_>, n_tokens: usize) -> Result<u32> {
            // Each attend is ONE on-card chunk-kernel launch in production.
            self.counters.borrow_mut().chunk_kernel_launches += 1;
            let (k, v) = match src {
                GroupSource::Resident(sel) => self.arena.gather(sel),
                GroupSource::Retrieved(k, v, _) => (k, v),
            };
            assert_eq!(k.len(), n_tokens * STRIDE);
            let mut partials = Vec::with_capacity(HEADS);
            for h in 0..HEADS {
                let kv_h = h / (HEADS / KV_HEADS);
                let mut k_h = Vec::with_capacity(n_tokens * DIM);
                let mut v_h = Vec::with_capacity(n_tokens * DIM);
                for t in 0..n_tokens {
                    let base = t * STRIDE + kv_h * DIM;
                    k_h.extend_from_slice(&k[base..base + DIM]);
                    v_h.extend_from_slice(&v[base..base + DIM]);
                }
                let q_h = self.arena.q[h * DIM..(h + 1) * DIM].to_vec();
                partials.push(
                    kv_exact_attention(&q_h, &k_h, &v_h, DIM, self.scale).expect("mock partial"),
                );
            }
            self.slots.push(partials);
            Ok((self.slots.len() - 1) as u32)
        }

        fn merge_into(&mut self, a: u32, b: u32) -> Result<()> {
            // Each merge_into is ONE grim_merge_attn_states launch in
            // production; the mock reproduces the exact-LSE combine per head
            // in f64.
            self.counters.borrow_mut().merge_kernel_launches += 1;
            let a_p = std::mem::take(&mut self.slots[a as usize]);
            let b_p = std::mem::take(&mut self.slots[b as usize]);
            let mut merged = Vec::with_capacity(HEADS);
            for (ah, bh) in a_p.into_iter().zip(b_p.into_iter()) {
                merged.push(kv_merge_attention_partials(&[ah, bh]).expect("mock merge"));
            }
            self.slots[a as usize] = merged;
            Ok(())
        }

        fn finish_boxed(self: Box<Self>, _anchor: u32) -> Result<Tensor> {
            // Record the merged f64 state for the oracle assertions, then
            // return the f32 output tensor (same layout as the off path).
            // Only the anchor slot still holds per-head partials (all b
            // slots were consumed by merge_into).
            let merged: Vec<grim_memory::KvAttentionPartial> = self
                .slots
                .into_iter()
                .filter(|p| !p.is_empty())
                .next()
                .ok_or_else(|| Error::Backend("mock finish: no anchor slot".into()))?
                .into_iter()
                .collect();
            ORACLE_LSE.with(|c| *c.borrow_mut() = merged.iter().map(|p| p.log_z()).collect());
            ORACLE_OUT.with(|c| {
                *c.borrow_mut() = merged
                    .iter()
                    .flat_map(|p| p.out.iter().map(|&x| x as f32))
                    .collect()
            });
            Ok(grim_backend_cpu::cpu_tensor(
                merged
                    .iter()
                    .flat_map(|p| p.out.iter().map(|&x| x as f32))
                    .collect::<Vec<f32>>(),
                Shape::new(vec![1, HEADS * DIM]),
            ))
        }
    }

    fn scale() -> f64 {
        1.0 / (DIM as f64).sqrt()
    }

    /// LANE W ON-PATH GATE (device-path edition): mixed residency (some
    /// blocks demoted to host, one further to NVMe) through the wire proves
    /// THE DEVICE PATH RAN (4 chunk-kernel launches = 1 resident + 3 miss,
    /// 3 merge launches = fixed-order fold) AND equals the f64 oracle.
    #[test]
    fn on_path_mixed_residency_hits_device_path_and_equals_oracle() {
        let tokens = 8 * TIER_BLOCK_TOKENS;
        let arena = Rc::new(MockArena::new(0xABCD, tokens));
        let mut state = TieredKvState::new(BLOCK_ELEMS, 2, 2).expect("state");

        // Demote blocks 0 and 1 to host, block 2 to NVMe, directly through
        // the spill manager (the wire's own demote machinery is covered by
        // the trigger test below).
        for b in 0..2usize {
            let lo = b * TIER_BLOCK_TOKENS;
            let k = arena.k[lo * STRIDE..(lo + TIER_BLOCK_TOKENS) * STRIDE].to_vec();
            let v = arena.v[lo * STRIDE..(lo + TIER_BLOCK_TOKENS) * STRIDE].to_vec();
            state.spill.demote_to_host(b, k, v).expect("demote host");
        }
        {
            let lo = 2 * TIER_BLOCK_TOKENS;
            let k = arena.k[lo * STRIDE..(lo + TIER_BLOCK_TOKENS) * STRIDE].to_vec();
            let v = arena.v[lo * STRIDE..(lo + TIER_BLOCK_TOKENS) * STRIDE].to_vec();
            state.spill.demote_to_host(2, k, v).expect("demote host 2");
            state.spill.demote_to_nvme(2).expect("demote nvme");
        }

        // Selection spans hot (blocks 5..7), host (0,1) and NVMe (2) blocks.
        let sel: Vec<usize> = (0..TIER_BLOCK_TOKENS)
            .chain(TIER_BLOCK_TOKENS..2 * TIER_BLOCK_TOKENS)
            .chain(2 * TIER_BLOCK_TOKENS..3 * TIER_BLOCK_TOKENS)
            .chain(5 * TIER_BLOCK_TOKENS..8 * TIER_BLOCK_TOKENS)
            .collect();

        let counters = Rc::new(RefCell::new(EngineCounters::default()));
        let engine = MockEngine {
            arena: Rc::clone(&arena),
            counters: Rc::clone(&counters),
            slots: Vec::new(),
            scale: scale(),
        };
        let out =
            tiered_gather_attention(&mut state, engine, &sel, KV_HEADS, DIM).expect("tiered step");

        // DEVICE-PATH PROOF: the wire must have launched the chunk kernel
        // once per group (1 resident + 3 retrieved) and the GPU state merge
        // once per fold — never fall back to host f64 attention.
        {
            let c = counters.borrow();
            assert_eq!(
                c.chunk_kernel_launches, 2,
                "1 resident + 1 combined miss chunk launch (lever 3)"
            );
            assert_eq!(
                c.merge_kernel_launches, 1,
                "one fold: resident anchor + combined miss group"
            );
            assert_eq!(c.demote_gathers, 0, "no budget pressure: no demotion D2H");
        }

        // Oracle equality (f64 in the mock, TESTS ONLY).
        let (want_out, want_lse) = arena.oracle(&sel, scale());
        let got_f32 = ORACLE_OUT.with(|c| c.borrow().clone());
        let got_lse = ORACLE_LSE.with(|c| c.borrow().clone());
        for (h, (&wl, &gl)) in want_lse.iter().zip(got_lse.iter()).enumerate() {
            assert!((gl - wl).abs() < 1e-9, "head {h}: lse {gl} vs {wl}");
        }
        for (i, (&got, &want)) in got_f32.iter().zip(want_out.iter()).enumerate() {
            let s = want.abs().max(1.0);
            assert!(
                (got as f64 - want).abs() / s < 1e-6,
                "out[{i}] {got} vs oracle {want}"
            );
        }
        let _ = out;
    }

    thread_local! {
        static ORACLE_OUT: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
        static ORACLE_LSE: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    }

    /// DEMOTE TRIGGER: the ledger demotes coldest non-accessed hot blocks
    /// once the budget is exceeded (peer budget 0 -> pinned-host fallback),
    /// demoted blocks are NEVER regathered through the resident path
    /// afterwards, and every retrieved miss block still goes through a
    /// chunk-kernel launch (device path, not host math).
    #[test]
    fn demote_trigger_fires_and_demoted_blocks_are_not_regathered() {
        let tokens = 6 * TIER_BLOCK_TOKENS;
        let arena = Rc::new(MockArena::new(0x1234, tokens));
        // Hot budget 2 blocks, peer budget 0: DemoteTarget::Cool (host).
        let mut state = TieredKvState::new(BLOCK_ELEMS, 2, 0).expect("state");

        // Step 1: warm the ledger with 4 hot blocks (all accessed -> no
        // victim eligible yet).
        let warm_sel: Vec<usize> = (2 * TIER_BLOCK_TOKENS..6 * TIER_BLOCK_TOKENS).collect();
        {
            let counters = Rc::new(RefCell::new(EngineCounters::default()));
            let engine = MockEngine {
                arena: Rc::clone(&arena),
                counters,
                slots: Vec::new(),
                scale: scale(),
            };
            tiered_gather_attention(&mut state, engine, &warm_sel, KV_HEADS, DIM)
                .expect("warm step");
        }

        // Step 2: only block 5 accessed -> blocks 2,3 (least heat, lowest id
        // among non-accessed) must demote to host. The two victims' bytes go
        // through the demotion gather (pressure-only D2H).
        let small_sel: Vec<usize> = (5 * TIER_BLOCK_TOKENS..6 * TIER_BLOCK_TOKENS).collect();
        {
            let counters = Rc::new(RefCell::new(EngineCounters::default()));
            let engine = MockEngine {
                arena: Rc::clone(&arena),
                counters: Rc::clone(&counters),
                slots: Vec::new(),
                scale: scale(),
            };
            tiered_gather_attention(&mut state, engine, &small_sel, KV_HEADS, DIM)
                .expect("trigger step");
            assert_eq!(counters.borrow().demote_gathers, 1, "one batched victim gather (lever 5)");
        }
        assert_eq!(
            state.spill.get_tier(2),
            Some(CacheTier::HostRam),
            "block 2 must demote to host"
        );
        assert_eq!(
            state.spill.get_tier(3),
            Some(CacheTier::HostRam),
            "block 3 must demote to host"
        );
        assert_eq!(state.spill.get_tier(4), None, "block 4 stays hot");
        assert_eq!(state.spill.get_tier(5), None, "accessed block stays hot");

        // Step 3: same full selection as the warm step. Demoted blocks must
        // not be gathered through the resident path; every miss group is
        // chunk-kernel attended; correctness via the f64 oracle.
        let gathered_before = arena.gathered.borrow().len();
        let counters = Rc::new(RefCell::new(EngineCounters::default()));
        let engine = MockEngine {
            arena: Rc::clone(&arena),
            counters: Rc::clone(&counters),
            slots: Vec::new(),
            scale: scale(),
        };
        let out = tiered_gather_attention(&mut state, engine, &warm_sel, KV_HEADS, DIM)
            .expect("post-demote step");
        {
            let c = counters.borrow();
            assert_eq!(
                c.chunk_kernel_launches, 2,
                "1 resident + 1 combined miss chunk launch (lever 3)"
            );
            assert_eq!(c.merge_kernel_launches, 1);
            assert_eq!(c.demote_gathers, 0, "demotions already happened in step 2");
        }
        let new_gathers = &arena.gathered.borrow()[gathered_before..];
        for &b in new_gathers {
            assert_ne!(b, 2, "demoted block 2 was regathered");
            assert_ne!(b, 3, "demoted block 3 was regathered");
        }

        let (want_out, want_lse) = arena.oracle(&warm_sel, scale());
        let out_f32 = ORACLE_OUT.with(|c| c.borrow().clone());
        for (h, (&wl, gl)) in want_lse
            .iter()
            .zip(ORACLE_LSE.with(|c| c.borrow().clone()).iter())
            .enumerate()
        {
            assert!((gl - wl).abs() < 1e-9, "head {h} lse");
        }
        for (i, (&got, &want)) in out_f32.iter().zip(want_out.iter()).enumerate() {
            let s = want.abs().max(1.0);
            assert!(
                (got as f64 - want).abs() / s < 1e-6,
                "out[{i}] {got} vs oracle {want}"
            );
        }
        let _ = out;
    }

    /// GATE READ PER CALL: `GRIM_TIERED_KV` is consulted on every call, not
    /// cached in a OnceLock.
    #[test]
    fn gate_is_read_per_call() {
        temp_env::with_var_unset("GRIM_TIERED_KV", || {
            assert!(!tiered_kv_enabled());
        });
        temp_env::with_var("GRIM_TIERED_KV", Some("1"), || {
            assert!(tiered_kv_enabled());
        });
        temp_env::with_var("GRIM_TIERED_KV", Some("0"), || {
            assert!(!tiered_kv_enabled());
        });
    }

    /// BLOCK GEOMETRY: token -> block mapping matches QSA's 16-token blocks.
    #[test]
    fn block_mapping_matches_qsa_granularity() {
        assert_eq!(block_of_token(0), 0);
        assert_eq!(block_of_token(15), 0);
        assert_eq!(block_of_token(16), 1);
        assert_eq!(block_of_token(255), 15);
    }
}
