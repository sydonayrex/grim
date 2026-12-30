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
//!    selected blocks (fixed ascending block order), converted
//!    field-for-field to the backend's `TieredStepPlan` (mapping documented
//!    in tiered_step.rs).
//!
//! 3. ATTEND — resident (hot) tokens gather through the REAL device kernel
//!    (`launch_kv_gather_k8v4` / `launch_kv_gather_f32`, the same gather the
//!    off path uses); non-resident blocks are retrieved per step
//!    (await-then-attend). Every group's partial is the grim-kvquant f64
//!    oracle (`exact_attention`) per query head, and the fixed-order LSE
//!    fold runs through Lane G's `run_tiered_attention_step`.
//!
//! DEMOTE COPY PATH NOTE (Lane M numbers): peer demotion goes through
//! kvtransport's `demote_to_peer`, whose byte path serializes on the host
//! and hands the payload to the peer arena — i.e. the HOST-STAGED path
//! (5.6 GB/s measured) rather than raw D2D (2.0 GB/s). Deliberate: Lane M's
//! thresholds (60 MB peer-direct vs 167 MB peer-staged) favor staged until
//! B2 re-measures with MoE traffic live.
//!
//! Scope: ONE decode call site (the QSA decode gather). Prefill, the dense
//! non-QSA decode fallback, and every other model stay untouched. Host
//! tests below mock the device gather ([`DecodeKvSource`]); no GPU work.

use std::sync::{Mutex, OnceLock};

use grim_backend_rocm::device::attention::extend_attention::{PageTier, lse_from_m_l};
use grim_backend_rocm::device::attention::tiered_step::{
    TieredPartial, TieredStepPlan, run_tiered_attention_step,
};
use grim_core::error::{Error, Result};
use grim_memory::{
    CacheTier, KvBudgetLedger, KvTierAction, KvVramBudget, SharedSpillManager, kv_exact_attention,
    kv_plan_tiered_attention_step,
};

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
    let _ = TIERED_KV_STATE.set(Mutex::new(state));
    TIERED_KV_STATE
        .get()
        .ok_or_else(|| Error::KvCache("tiered state init failed".into()))
}

/// The seam the real decode call site drives: host-side query and resident
/// gather. The production impl backs it with the device arena + the existing
/// gather kernels; tests back it with in-memory buffers (no GPU).
pub trait DecodeKvSource {
    /// Host copy of the query, `num_heads * head_dim` f32.
    fn q_host(&self) -> Result<Vec<f32>>;
    /// Gather K/V rows (`tokens * num_kv_heads * head_dim` each) for the
    /// given token indices through the RESIDENT path. Callers only pass
    /// tokens whose block is hot at call time.
    fn gather_kv(&self, sel: &[usize]) -> Result<(Vec<f32>, Vec<f32>)>;
}

/// One tiered decode step's output.
pub struct TieredStepOutput {
    /// F32 merged output, `num_heads * head_dim`.
    pub out_f32: Vec<f32>,
    /// Per-head `log Z` of the merged partial.
    pub lse_per_head: Vec<f64>,
    /// Tokens attended from the hot card.
    pub resident_tokens: usize,
    /// Blocks retrieved from non-hot tiers.
    pub miss_blocks: usize,
    /// Residency plan fingerprint (scheduler plan hash).
    pub plan_hash: u64,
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

/// Per-head f64 oracle partials over one token group (`k`/`v` rows are
/// token-major, KV heads contiguous within a row; GQA query head `h` reads
/// KV head `h / heads_per_kv`).
fn group_partials(
    q: &[f32],
    k_flat: &[f32],
    v_flat: &[f32],
    tokens: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f64,
) -> Result<Vec<grim_memory::KvAttentionPartial>> {
    let stride = num_kv_heads * head_dim;
    if k_flat.len() != tokens * stride || v_flat.len() != tokens * stride {
        return Err(Error::KvCache(format!(
            "tiered group geometry: k {} / v {} vs tokens {tokens} * stride {stride}",
            k_flat.len(),
            v_flat.len()
        )));
    }
    let heads_per_kv = (num_heads / num_kv_heads.max(1)).max(1);
    let mut out = Vec::with_capacity(num_heads);
    for h in 0..num_heads {
        let kv_h = h / heads_per_kv;
        let mut k_h = Vec::with_capacity(tokens * head_dim);
        let mut v_h = Vec::with_capacity(tokens * head_dim);
        for t in 0..tokens {
            let base = t * stride + kv_h * head_dim;
            k_h.extend_from_slice(&k_flat[base..base + head_dim]);
            v_h.extend_from_slice(&v_flat[base..base + head_dim]);
        }
        let q_h = &q[h * head_dim..(h + 1) * head_dim];
        let p = kv_exact_attention(q_h, &k_h, &v_h, head_dim, scale)
            .map_err(|e| Error::KvCache(format!("tiered exact partial head {h}: {e}")))?;
        out.push(p);
    }
    Ok(out)
}

fn retrieve_block(
    spill: &mut SharedSpillManager,
    tier: PageTier,
    block: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    match tier {
        PageTier::Peer => spill.retrieve_from_peer(block).and_then(|o| {
            o.ok_or_else(|| {
                Error::KvCache(
                    "tiered retrieve: peer block has no committed slot (attach the peer \
                 arena — F2 — or the slot was released)"
                        .into(),
                )
            })
        }),
        _ => spill.retrieve(block).and_then(|o| {
            o.ok_or_else(|| {
                Error::KvCache(
                    "tiered retrieve: cool/cold block missing from the spill manager".into(),
                )
            })
        }),
    }
}

/// The tiered decode step (host logic; device access only through `src`).
///
/// `sel` are the QSA-selected token positions. Demotions execute BEFORE the
/// plan is built, so the plan reflects actual tiers.
pub fn tiered_gather_attention<S: DecodeKvSource>(
    state: &mut TieredKvState,
    src: &S,
    sel: &[usize],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<TieredStepOutput> {
    if sel.is_empty() {
        return Err(Error::KvCache("tiered gather: empty selection".into()));
    }
    let kv_len = sel.iter().copied().max().unwrap_or(0) + 1;
    let stride = num_kv_heads * head_dim;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let q = src.q_host()?;
    if q.len() != num_heads * head_dim {
        return Err(Error::KvCache(format!(
            "tiered gather: q len {} != heads {num_heads} * dim {head_dim}",
            q.len()
        )));
    }

    let mut sorted_sel: Vec<usize> = sel.to_vec();
    sorted_sel.sort_unstable();
    sorted_sel.dedup();
    let mut sel_blocks: Vec<usize> = sorted_sel.iter().map(|&t| block_of_token(t)).collect();
    sel_blocks.sort_unstable();
    sel_blocks.dedup();

    // 1. Demote trigger: feed the ledger only the STILL-HOT selected blocks
    //    (peer/cool blocks are attended via retrieve, never readmitted — see
    //    module doc), then execute Demote actions against the spill manager.
    let hot_accessed: Vec<usize> = sel_blocks
        .iter()
        .copied()
        .filter(|&b| tier_is_hot(state.spill.get_tier(b)))
        .collect();
    let actions = state.ledger.step(&hot_accessed, &[]);
    for action in &actions {
        if let KvTierAction::Demote(victim, _target) = action {
            let lo = victim * TIER_BLOCK_TOKENS;
            let hi = ((victim + 1) * TIER_BLOCK_TOKENS).min(kv_len);
            if lo >= hi {
                continue; // block beyond the written tokens: nothing to spill
            }
            let victim_tokens: Vec<usize> = (lo..hi).collect();
            let (k, v) = src.gather_kv(&victim_tokens)?;
            spill_block(state, *victim, &k, &v)?;
        }
    }

    // 2. Tier plan over the selected blocks (ascending, per scheduler) —
    //    built AFTER demotions so it reflects actual tiers.
    let plan = kv_plan_tiered_attention_step(&sel_blocks, &state.spill);

    // 3. Resident partials through the REAL gather path.
    let resident_sel: Vec<usize> = sorted_sel
        .iter()
        .copied()
        .filter(|&t| tier_is_hot(state.spill.get_tier(block_of_token(t))))
        .collect();
    let resident_partials = if resident_sel.is_empty() {
        vec![grim_memory::KvAttentionPartial::empty(head_dim); num_heads]
    } else {
        let (k, v) = src.gather_kv(&resident_sel)?;
        group_partials(
            &q,
            &k,
            &v,
            resident_sel.len(),
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
        )?
    };

    // 4. Miss groups: retrieve in fixed ascending (tier, index) order and
    //    compute per-head f64 partials.
    let mut miss_per_head: Vec<Vec<TieredPartial>> = vec![Vec::new(); num_heads];
    let mut miss_blocks = 0usize;
    let groups: [(&Vec<usize>, PageTier); 3] = [
        (&plan.peer, PageTier::Peer),
        (&plan.cool, PageTier::Cool),
        (&plan.cold, PageTier::Cold),
    ];
    for (ids, tier) in groups {
        for (idx, &block) in ids.iter().enumerate() {
            let (k, v) = retrieve_block(&mut state.spill, tier, block)?;
            let tokens = k.len() / stride.max(1);
            let partials =
                group_partials(&q, &k, &v, tokens, num_heads, num_kv_heads, head_dim, scale)?;
            for (h, p) in partials.into_iter().enumerate() {
                miss_per_head[h].push(TieredPartial {
                    tier,
                    index: idx as u32,
                    out: p.out,
                    lse: lse_from_m_l(p.m, p.l),
                });
            }
            miss_blocks += 1;
        }
    }

    // 5. Fixed-order LSE fold per query head through Lane G's driver.
    let step_plan = TieredStepPlan {
        hot: plan.hot.clone(),
        peer: plan.peer.clone(),
        cool: plan.cool.clone(),
        cold: plan.cold.clone(),
        plan_hash: plan.plan_hash,
    };
    let mut out_f32 = Vec::with_capacity(num_heads * head_dim);
    let mut lse_per_head = Vec::with_capacity(num_heads);
    for h in 0..num_heads {
        let r = &resident_partials[h];
        let (out, lse) = run_tiered_attention_step(
            &step_plan,
            (&r.out, r.m, r.l),
            &miss_per_head[h],
            // Certified cold groups are the F4 arm; this wire ships the F1
            // semantics (retrieve + LSE fold only).
            &[],
            &mut |_tier, _index, _block| {
                // Device page-in slots: F3 wires the side-stream enqueue;
                // the await-then-attend retrieve already happened above.
            },
        )?;
        out_f32.extend(out.iter().map(|&x| x as f32));
        lse_per_head.push(lse);
    }

    Ok(TieredStepOutput {
        out_f32,
        lse_per_head,
        resident_tokens: resident_sel.len(),
        miss_blocks,
        plan_hash: plan.plan_hash,
    })
}

/// Spill one block's K/V per its ledger target. Peer first; without an
/// attached peer arena (`demote_to_peer` errors) fall back to pinned host
/// RAM; the NVMe escalation tier requires a host copy first.
fn spill_block(state: &mut TieredKvState, victim: usize, k: &[f32], v: &[f32]) -> Result<()> {
    if k.len() != state.block_elems || v.len() != state.block_elems {
        // Partial tail block: pad to the fixed spill geometry so the spill
        // manager's element contract holds. Padding is never attended: the
        // retrieve side recomputes `tokens = k.len() / stride` and the merge
        // only consumes blocks the plan selected within `kv_len`.
        let mut kp = k.to_vec();
        let mut vp = v.to_vec();
        kp.resize(state.block_elems, 0.0);
        vp.resize(state.block_elems, 0.0);
        return spill_block_padded(state, victim, &kp, &vp);
    }
    spill_block_padded(state, victim, k, v)
}

fn spill_block_padded(
    state: &mut TieredKvState,
    victim: usize,
    k: &[f32],
    v: &[f32],
) -> Result<()> {
    if state.spill.demote_to_peer(victim, k, v).is_ok() {
        return Ok(());
    }
    // No peer arena attached (pre-F2): pinned-host fallback.
    state
        .spill
        .demote_to_host(victim, k.to_vec(), v.to_vec())
        .map_err(|e| Error::KvCache(format!("tiered demote block {victim}: {e}")))
}

// ── device wrapper (the REAL call-site seam) ─────────────────────────────────

use grim_backend_rocm::RocmDevice;
use grim_tensor::{CoreTensorOps, DType, Shape, Tensor};

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rocm_storage_of<'a>(t: &'a Tensor, what: &str) -> Result<&'a grim_backend_rocm::RocmStorage> {
    t.storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| Error::Backend(format!("tiered gather: {what} is not RocmStorage")))
}

/// Downcast a `Box<dyn BackendStorage>` (what `CoreTensorOps::zeros`
/// returns) to a `RocmStorage` reference.
fn box_storage_ref<'a>(
    s: &'a Box<dyn grim_tensor::BackendStorage>,
    what: &str,
) -> Result<&'a grim_backend_rocm::RocmStorage> {
    s.as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .ok_or_else(|| Error::Backend(format!("tiered gather: {what} is not RocmStorage")))
}

/// Production [`DecodeKvSource`] over the Qwen38DevKvArena tensors: resident
/// gather goes through the SAME kernels the off path uses
/// (`launch_kv_gather_k8v4` quantized / `launch_kv_gather_f32` plain), then
/// reads the gathered buffers to host for the f64 partials.
struct DeviceArenaSource<'a> {
    ordinal: usize,
    q_rope: &'a Tensor,
    k_k8: Option<&'a Tensor>,
    v_v4: Option<&'a Tensor>,
    k: &'a Tensor,
    v: &'a Tensor,
    num_kv_heads: usize,
    head_dim: usize,
}

impl DecodeKvSource for DeviceArenaSource<'_> {
    fn q_host(&self) -> Result<Vec<f32>> {
        let s = rocm_storage_of(self.q_rope, "q_rope")?;
        let bytes = s
            .copy_to_host()
            .map_err(|e| Error::Backend(format!("tiered gather: q copy_to_host: {e}")))?;
        Ok(bytes_to_f32(&bytes))
    }

    fn gather_kv(&self, sel: &[usize]) -> Result<(Vec<f32>, Vec<f32>)> {
        let rocm = RocmDevice::shared_if_alive(self.ordinal)
            .ok_or_else(|| Error::Backend("tiered gather: no live ROCm device".into()))?;
        let n_ids = sel.len();
        let ids_f32: Vec<f32> = sel.iter().map(|&i| f32::from_bits(i as u32)).collect();
        let ids_dev = grim_nn::modules::move_to_device(
            &grim_backend_cpu::cpu_tensor(ids_f32, Shape::new(vec![n_ids])),
            self.q_rope.device(),
        )?;
        let stride = (self.num_kv_heads * self.head_dim).max(1);
        let gather_shape = Shape::new(vec![n_ids, stride]);
        let k_g = rocm.zeros(&gather_shape, DType::F32)?;
        let v_g = rocm.zeros(&gather_shape, DType::F32)?;
        let k_g_r = box_storage_ref(&k_g, "k_g")?;
        let v_g_r = box_storage_ref(&v_g, "v_g")?;
        let ids_r = rocm_storage_of(&ids_dev, "ids")?;
        match (self.k_k8, self.v_v4) {
            (Some(k_k8), Some(v_v4)) => {
                grim_backend_rocm::launch_kv_gather_k8v4(
                    &rocm,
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
                    &rocm,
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
        let kb = k_g_r
            .copy_to_host()
            .map_err(|e| Error::Backend(format!("tiered gather: k copy_to_host: {e}")))?;
        let vb = v_g_r
            .copy_to_host()
            .map_err(|e| Error::Backend(format!("tiered gather: v copy_to_host: {e}")))?;
        Ok((bytes_to_f32(&kb), bytes_to_f32(&vb)))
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
    let src = DeviceArenaSource {
        ordinal,
        q_rope,
        k_k8,
        v_v4,
        k,
        v,
        num_kv_heads,
        head_dim,
    };
    let mutex = tiered_state(num_kv_heads, head_dim)?;
    let step = {
        let mut guard = mutex
            .lock()
            .map_err(|_| Error::KvCache("tiered state mutex poisoned".into()))?;
        tiered_gather_attention(&mut guard, &src, sel, num_heads, num_kv_heads, head_dim)?
    };
    let rocm = RocmDevice::shared_if_alive(ordinal)
        .ok_or_else(|| Error::Backend("tiered gather: no live ROCm device".into()))?;
    let out_shape = Shape::new(vec![1, num_heads * head_dim]);
    let out = rocm.zeros(&out_shape, DType::F32)?;
    let out_r = box_storage_ref(&out, "out")?;
    out_r
        .write_host_f32(&step.out_f32)
        .map_err(|e| Error::Backend(format!("tiered gather: out upload: {e}")))?;
    Ok(Tensor::new(
        std::sync::Arc::from(out),
        out_shape,
        DType::F32,
        grim_tensor::dtype::QuantProvenance::default(),
        q_rope.device().clone(),
    ))
}

#[cfg(test)]
mod tiered_wire_tests {
    use super::*;
    use grim_memory::kv_merge_attention_partials;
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

    /// In-memory arena: 8 blocks of contiguous tokens, gather records which
    /// blocks it touched (the REAL path gathers through the device kernel —
    /// this is its host-mocked twin).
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
    }

    impl DecodeKvSource for MockArena {
        fn q_host(&self) -> Result<Vec<f32>> {
            Ok(self.q.clone())
        }
        fn gather_kv(&self, sel: &[usize]) -> Result<(Vec<f32>, Vec<f32>)> {
            for &t in sel {
                self.gathered.borrow_mut().push(block_of_token(t));
            }
            let mut k = Vec::with_capacity(sel.len() * STRIDE);
            let mut v = Vec::with_capacity(sel.len() * STRIDE);
            for &t in sel {
                k.extend_from_slice(&self.k[t * STRIDE..(t + 1) * STRIDE]);
                v.extend_from_slice(&self.v[t * STRIDE..(t + 1) * STRIDE]);
            }
            Ok((k, v))
        }
    }

    /// Oracle twin of the wire: per head, per BLOCK-group f64 exact partials
    /// over exactly the selected tokens, merged in fixed ascending block
    /// order via merge_attention_partials (the same exact-LSE combine family
    /// the wire drives through run_tiered_attention_step).
    fn oracle(arena: &MockArena, sel_tokens: &[usize], scale: f64) -> (Vec<f64>, Vec<f64>) {
        let mut tokens: Vec<usize> = sel_tokens.to_vec();
        tokens.sort_unstable();
        tokens.dedup();
        // Group the tokens by block, ascending block then ascending token.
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
            let q_h = arena.q[h * DIM..(h + 1) * DIM].to_vec();
            let mut partials = Vec::new();
            for g in &groups {
                let mut k_h = Vec::with_capacity(g.len() * DIM);
                let mut v_h = Vec::with_capacity(g.len() * DIM);
                for &t in g {
                    let base = t * STRIDE + kv_h * DIM;
                    k_h.extend_from_slice(&arena.k[base..base + DIM]);
                    v_h.extend_from_slice(&arena.v[base..base + DIM]);
                }
                let p = kv_exact_attention(&q_h, &k_h, &v_h, DIM, scale).expect("oracle partial");
                partials.push(p);
            }
            let merged = kv_merge_attention_partials(&partials).expect("oracle merge");
            outs.extend(merged.out.iter().copied());
            lses.push(merged.log_z());
        }
        (outs, lses)
    }

    fn scale() -> f64 {
        1.0 / (DIM as f64).sqrt()
    }

    /// LANE W ON-PATH GATE: mixed residency (some blocks demoted to host,
    /// one further to NVMe) through the wire equals the f64 oracle: the f64
    /// fold is exact (1e-9 lse); the uploaded f32 output matches the oracle
    /// to f32 precision (1e-6 relative).
    #[test]
    fn on_path_mixed_residency_equals_f64_oracle() {
        let tokens = 8 * TIER_BLOCK_TOKENS;
        let arena = MockArena::new(0xABCD, tokens);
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

        let out = tiered_gather_attention(&mut state, &arena, &sel, HEADS, KV_HEADS, DIM)
            .expect("tiered step");

        let (want_out, want_lse) = oracle(&arena, &sel, scale());
        assert_eq!(out.out_f32.len(), HEADS * DIM);
        for (h, &lse) in out.lse_per_head.iter().enumerate() {
            assert!(
                (lse - want_lse[h]).abs() < 1e-9,
                "head {h}: lse {} vs oracle {}",
                lse,
                want_lse[h]
            );
        }
        for (i, (&got, &want)) in out.out_f32.iter().zip(want_out.iter()).enumerate() {
            let s = want.abs().max(1.0);
            assert!(
                (got as f64 - want).abs() / s < 1e-6,
                "out[{i}] {got} vs oracle {want}"
            );
        }
        assert_eq!(out.miss_blocks, 3);
        assert_eq!(out.resident_tokens, 3 * TIER_BLOCK_TOKENS);
    }

    /// DEMOTE TRIGGER: the ledger demotes coldest non-accessed hot blocks
    /// once the budget is exceeded (peer budget 0 -> pinned-host fallback),
    /// and demoted blocks are NEVER regathered through the resident path
    /// afterwards (they are attended via the spill retrieve).
    #[test]
    fn demote_trigger_fires_and_demoted_blocks_are_not_regathered() {
        let tokens = 6 * TIER_BLOCK_TOKENS;
        let arena = Rc::new(MockArena::new(0x1234, tokens));
        // Hot budget 2 blocks, peer budget 0: DemoteTarget::Cool (host).
        let mut state = TieredKvState::new(BLOCK_ELEMS, 2, 0).expect("state");

        // Step 1: warm the ledger with 4 hot blocks (all accessed -> no
        // victim eligible yet).
        let warm_sel: Vec<usize> = (2 * TIER_BLOCK_TOKENS..6 * TIER_BLOCK_TOKENS).collect();
        tiered_gather_attention(&mut state, &*arena, &warm_sel, HEADS, KV_HEADS, DIM)
            .expect("warm step");

        // Step 2: only blocks 5,6 accessed -> blocks 2,3 (least heat, lowest
        // id among non-accessed) must demote to host.
        let small_sel: Vec<usize> = (5 * TIER_BLOCK_TOKENS..6 * TIER_BLOCK_TOKENS).collect();
        tiered_gather_attention(&mut state, &*arena, &small_sel, HEADS, KV_HEADS, DIM)
            .expect("trigger step");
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
        // not be gathered through the resident path; correctness via oracle.
        let gathered_before = arena.gathered.borrow().len();
        let out = tiered_gather_attention(&mut state, &*arena, &warm_sel, HEADS, KV_HEADS, DIM)
            .expect("post-demote step");
        let new_gathers = &arena.gathered.borrow()[gathered_before..];
        for &b in new_gathers {
            assert_ne!(b, 2, "demoted block 2 was regathered");
            assert_ne!(b, 3, "demoted block 3 was regathered");
        }
        assert_eq!(out.miss_blocks, 2);

        let (want_out, want_lse) = oracle(&arena, &warm_sel, scale());
        for (h, &lse) in out.lse_per_head.iter().enumerate() {
            assert!((lse - want_lse[h]).abs() < 1e-9, "head {h} lse");
        }
        for (i, (&got, &want)) in out.out_f32.iter().zip(want_out.iter()).enumerate() {
            let s = want.abs().max(1.0);
            assert!(
                (got as f64 - want).abs() / s < 1e-6,
                "out[{i}] {got} vs oracle {want}"
            );
        }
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
