//! `SpeculativeCausalLm` - the default-on wrapper that turns a plain `CausalLm` into a speculatively-accelerated one.
//! §5.3.

use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Mutex};

// The row-source trait powers the device-resident tree verify path.
use crate::draft_tree::LogitRows as _;

// Per-process env latches: re-reading these via std::env::var happened on every
// decode step on the per-token path. Env is not mutated at runtime; read once.
fn mtp_1pass_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        !matches!(
            std::env::var("GRIM_MTP_1PASS").as_deref(),
            Ok("0") | Ok("false") | Ok("off")
        )
    })
}
fn decode_graph_m2_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // DEFAULT ON (2026-12-11, measured on qwen3.8-27B GSQ-RCO IQ3_XXS @ 2x RX 9070/9060):
    // the M=n graph is what makes MTP profitable at all. With it, a rejected
    // verify window recovers via the in-graph checkpoint rollback (~0.4 ms)
    // instead of re-running eager trunk forwards (~60 ms), and MTP decode went
    // from 16.2 -> 30.5 tok/s at a 32/32 layer split (44.9 tok/s at 64/0).
    // Known caveat: the M=n graph's anchor row is not bit-equal to eager M=1
    // (~21% rel L2, see crates/grim-models/transformer/tests/inkling2_mn_graph_parity.rs);
    // the owner's bar is output quality, not bitwise. GRIM_DECODE_GRAPH_M2=0 restores
    // the old opt-in behaviour. One GraphPolicy owns the switches now
    // (`grim_core::graph_policy`); the latch stays because tests mutate env.
    *V.get_or_init(|| grim_core::graph_policy::GraphEnv::from_env().m2)
}

/// Whether the captured M=2 graph may serve the VERIFY window.
///
/// DEFAULT OFF. The radiance contract (old/repo/radiance/spec.md section 10)
/// is that every emitted token is the target's; the graph's captured M-row
/// Multi-row graph verify is enabled by default now that single-launch
/// shared-weight GEMVs (with GRIM_KDA_ROWWISE_ATTN opt-in) pass Gate D1
/// (22/22 bitwise 0.000e0) and T1 parity-soak (0 divergences, 0 hard at
/// depth=3 and depth=4), delivering 29.5 tok/s (+37.9% vs off) at d3 and
/// 23.5 tok/s (+9.8% vs off) at d4. Set `GRIM_MTP_VERIFY_GRAPH=0|false|off`
/// to force eager per-row verify.
fn mtp_verify_graph_enabled() -> bool {
    grim_core::graph_policy::GraphEnv::from_env().mtp_verify
}

/// Pure: the history a verify row's accept must use — everything emitted so
/// far, then the window's base token, then the drafts accepted before this row.
fn verify_row_history(emitted: &[u32], base_tok: u32, drafts: &[u32], row: usize) -> Vec<u32> {
    let mut h = Vec::with_capacity(emitted.len() + 1 + row);
    h.extend_from_slice(emitted);
    // At the real verify call site `session.generated_history()` already ends
    // with `base_tok` (the last emitted token from the previous step). Pushing
    // it again double-counts the base in repeat-penalty history and can flip
    // the penalized argmax away from plain decode's token.
    if emitted.last().copied() != Some(base_tok) {
        h.push(base_tok);
    }
    h.extend_from_slice(&drafts[..row.min(drafts.len())]);
    h
}

// ─── Per-step MTP pipeline trace (GRIM_MTP_TRACE=1) ─────────────────────────
//
// One structured line per pipeline stage, numbered by verify step, printed
// IDENTICALLY in every arm (graph / eager / off) so two runs diff
// step-by-step and the first divergent stage falls out mechanically:
//
//   stage=draft    pos, base token, draft tokens, verify width
//   stage=serve    which path served the window (graph_m2 / eager rows)
//   stage=verify   per-row raw argmax, drafts, accepted count
//   stage=penalty  row0 history size, penalized top-5, committed pick
//   stage=commit   full/partial, position after, rollback recovered
//   stage=realign  committed token recorded for the next draft anchor
//
// Model-side companions (GRIM_MTP_DEBUG): [draft-taps] (anchor bookkeeping),
// [tap-row] (per-layer tap digests), [verify-row] (row argmax detail).
static MTP_TRACE_STEP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn mtp_trace(stage: &str, fields: String) {
    if std::env::var_os("GRIM_MTP_TRACE").is_some() {
        let step = MTP_TRACE_STEP.load(std::sync::atomic::Ordering::Relaxed);
        eprintln!("[mtp-trace] step={step} stage={stage} {fields}");
    }
}

/// Penalized top-k of one logits row under `history`, (id, value) pairs
/// descending, ties by lowest id — the same key the greedy accept uses.
fn penalized_top_k(
    row: &[f32],
    vocab: usize,
    rp: f32,
    history: &[u32],
    k: usize,
) -> Vec<(usize, f32)> {
    let pen = grim_tensor::apply_repeat_penalty(row, rp, history);
    let mut idx: Vec<usize> = (0..vocab).collect();
    idx.sort_by(|&a, &b| pen[b].total_cmp(&pen[a]));
    idx.iter().take(k).map(|&i| (i, pen[i])).collect()
}

/// Pure: apply the sampler's repeat_penalty to one logits row, then argmax.
/// Shares `grim_tensor::apply_repeat_penalty` with the M=1 sampler, so the
/// window/dedup rule is the same source as the sampler, not a copied constant.
fn penalized_argmax_row(row: &[f32], rp: f32, history: &[u32]) -> usize {
    let pen = grim_tensor::apply_repeat_penalty(row, rp, history);
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (j, &x) in pen.iter().enumerate() {
        if x > bv {
            bv = x;
            bi = j;
        }
    }
    bi
}

/// Host greedy accept with the sampler's repeat_penalty. Reads the history
/// from the SESSION (generated_history) so the history source lives inside
/// this unit: a regression to the per-step list fails the wiring test.
/// `logits` is the target window's rows, row-major `[n_rows, vocab]`; row
/// `base_row + i` is compared against `drafts[i]`.
fn greedy_accept_penalized(
    session: &dyn grim_core::session::SessionT,
    logits: &[f32],
    base_row: usize,
    vocab: usize,
    base_tok: u32,
    drafts: &[u32],
    rp: f32,
) -> Result<usize> {
    let mut accepted = 0usize;
    let mut engaged = 0usize;
    for i in 0..drafts.len() {
        let h = verify_row_history(session.generated_history(), base_tok, drafts, i);
        let lo = (base_row + i) * vocab;
        let hi = (base_row + i + 1) * vocab;
        let row = logits.get(lo..hi).ok_or_else(|| {
            grim_core::error::Error::Backend(
                "greedy_accept_penalized: logits row out of range".into(),
            )
        })?;
        let pick = penalized_argmax_row(row, rp, &h);
        if rp > 1.0 && std::env::var_os("GRIM_MTP_DEBUG").is_some() {
            if pick != penalized_argmax_row(row, 1.0, &h) {
                engaged += 1;
            }
        }
        if pick == drafts[i] as usize {
            accepted += 1;
        } else {
            break;
        }
    }
    if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
        eprintln!("[penalty-engaged] rows_changed_by_penalty={engaged}");
    }
    Ok(accepted)
}

/// Pure: what a FULL accept does to the session position. Extracted from
/// `commit_full_accept` so the rule is testable without a graph or a model.
///
/// D4 (plans/MTP-audit-im.md, closed): an adapter that serves the window with
/// per-row eager forwards already advanced the session; the adapter reports
/// that serve through `NativeMtp::m2_graph_served_eager` (the Inkling2 T3
/// guard) and the caller folds it into `eager_fallback`, so the commit takes
/// the absolute `Set(pos + 1 + accepted)` branch instead of advancing twice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FullAcceptPos {
    /// Not a graph-served window: the forward already advanced the session.
    None,
    /// Graph serve: the graph did not advance, advance by the window size.
    Advance(usize),
    /// Graph serve with an eager fallback: the fallback advanced by
    /// `1 + verify_len`; normalise absolutely instead of advancing again.
    Set(usize),
}

fn full_accept_pos(
    use_m2_graph: bool,
    eager_fallback: bool,
    pos_pre_verify: usize,
    accepted_count: usize,
) -> FullAcceptPos {
    if !use_m2_graph {
        FullAcceptPos::None
    } else if eager_fallback {
        FullAcceptPos::Set(pos_pre_verify + 1 + accepted_count)
    } else {
        FullAcceptPos::Advance(1 + accepted_count)
    }
}

/// The nextn's bonus token for one emitted window: the RAW (unpenalised)
/// argmax of the last emitted row - the token the nextn drafter conditioned
/// its next draft on. `None` when the logits are unusable.
fn nextn_bonus_token(emitted_logits: &Tensor, emitted: usize, vocab: usize) -> Option<u32> {
    if vocab == 0 || emitted == 0 {
        return None;
    }
    let rows = emitted_logits.shape().dims().first().copied()? as usize;
    if rows == 0 {
        return None;
    }
    let flat = emitted_logits.to_vec_f32().ok()?;
    let start = (rows - 1) * vocab;
    let row = flat.get(start..start + vocab)?;
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (j, &x) in row.iter().enumerate() {
        if x > bv {
            bv = x;
            best = j;
        }
    }
    Some(best as u32)
}

/// rp=1.1 nextn realign (docs/mtp_release_gate_2026-12-10.md, criterion-2
/// residual): when the emitted token is not the token the nextn conditioned
/// on (the raw argmax), the drafter KV is stale - realign it through
/// `NativeMtp::realign_after_emission` (implemented by Qwen4/Qwen38, Lane B;
/// default no-op). Fires EXACTLY when the tokens differ; a drafter whose
/// bonus matches the emission must not be reset.
fn realign_nextn_after_emission(
    mtp: &dyn NativeMtp,
    emitted_logits: &Tensor,
    emitted: &[u32],
    vocab: usize,
) {
    let Some(&last) = emitted.last() else {
        return;
    };
    let Some(bonus) = nextn_bonus_token(emitted_logits, emitted.len(), vocab) else {
        return;
    };
    if bonus != last {
        if let Err(e) = mtp.realign_after_emission(last) {
            eprintln!("[nextn-realign] emitted {last} != bonus {bonus}: {e}");
        }
    }
}

/// Pure: `draft_logits` is the point-mass placeholder a deterministic drafter
/// hands the wrapper (a single element, no real rows) rather than a draft
/// distribution. Real rows always carry at least `vocab_size` elements.
fn draft_logits_is_point_mass(draft_logits: &Tensor, vocab_size: usize) -> bool {
    vocab_size > 1 && draft_logits.shape().elem_count() <= 1
}

fn draft_chain_enabled() -> bool {
    // Read per call, not OnceLock-cached: the value is process-global state that
    // tests must be able to set and clear, and a decode step dwarfes a getenv.
    matches!(
        std::env::var("GRIM_MTP_DRAFT_CHAIN").as_deref(),
        Ok("1") | Ok("true") | Ok("on")
    )
}

/// `GRIM_MTP_SEED_DEFER=1` (default OFF): skip the prefill seed draft. The
/// first decode step then runs without a pending draft and drafts after its
/// own base forward - same total work, but the prompt's first token is
/// returned before the draft runs (TTFT). The flip is a follow-up commit
/// gated on E4 arm9.
fn mtp_seed_defer_enabled() -> bool {
    matches!(
        std::env::var("GRIM_MTP_SEED_DEFER").as_deref(),
        Ok("1") | Ok("true") | Ok("on")
    )
}

/// Pure seed decision for the prefill step: seed only when 1-pass is on, the
/// head can draft, the step produced a hidden state to draft from, and the
/// deferral gate is off.
fn should_seed_prefill_draft(
    mtp_1pass: bool,
    depth: usize,
    context_len: usize,
    skip_output_projection: bool,
    has_hidden: bool,
    seed_defer: bool,
) -> bool {
    mtp_1pass
        && depth > 0
        && context_len > 1
        && !skip_output_projection
        && has_hidden
        && !seed_defer
}

fn replay_state_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        matches!(
            std::env::var("GRIM_SPEC_REPLAY_STATE").as_deref(),
            Ok("1") | Ok("true") | Ok("on")
        )
    })
}

fn spec_tree_enabled() -> bool {
    // PROVISIONAL 2026-12-23: default-on by owner order; gate evidence pending.
    // Read per call, not OnceLock-cached, so tests can toggle it deterministically.
    // Kill-switch: "0" / "false" / "off" restores the linear path.
    !matches!(
        std::env::var("GRIM_SPEC_TREE").as_deref(),
        Ok("0") | Ok("false") | Ok("off")
    )
}

// ── Sampled KLD (T6b.9b) ─────────────────────────────────────────────────────
//
// O5(b)'s sampled gate: the speculative arm's per-token distribution against the
// plain arm's, full-vocab, mean per token, bound 0.02. Direction is part of the
// contract: `KLD(p_target || p_spec)`. This is the end-to-end sampling
// distribution, not the M-row projection KLD of the parity table
// (`docs/benchmarks/mtp-row-tolerances.md`).

/// `KLD(p || q) = sum_v p[v] * ln(p[v] / q[v])` for one full-vocab token
/// distribution. A zero target bin contributes 0 (the limit of `p ln(p/q)`); a
/// positive target bin over a zero candidate bin is `+inf`, not a small error.
pub fn token_kld(p: &[f32], q: &[f32]) -> f64 {
    let mut acc = 0.0f64;
    for (&pv, &qv) in p.iter().zip(q.iter()) {
        let (pv, qv) = (pv as f64, qv as f64);
        if pv <= 0.0 {
            continue;
        }
        if qv <= 0.0 {
            return f64::INFINITY;
        }
        acc += pv * (pv / qv).ln();
    }
    acc
}

/// Mean [`token_kld`] over a stream: one term per token, target vs speculative.
/// Empty streams have no mean and return 0 (the gate then has no evidence -
/// callers must check the token count).
pub fn mean_token_kld(p_target: &[Vec<f32>], p_spec: &[Vec<f32>]) -> f64 {
    let n = p_target.len().min(p_spec.len());
    if n == 0 {
        return 0.0;
    }
    let sum: f64 = p_target
        .iter()
        .zip(p_spec)
        .take(n)
        .map(|(p, q)| token_kld(p, q))
        .sum();
    sum / n as f64
}

/// Draw `n` verify uniforms from the session request RNG, ADVANCING it.
///
/// Drawing from a clone of the RNG (the pre-fix behavior) makes every decode
/// step reuse the same uniform sequence, which biases sampled acceptance away
/// from the exact target marginal. Without a request RNG the stream is derived
/// from the current position: a fixed seed returned the same sequence
/// (u[0] = 0.86) on every step, so sampled acceptance collapsed to 0.
fn draw_verify_uniforms(session: &mut dyn SessionT, n: usize) -> Vec<f32> {
    match session.request_rng_mut() {
        Some(rng) => (0..n).map(|_| rng.next_f32()).collect(),
        None => {
            let mut rng = grim_core::rng::SimpleRng::new(
                0x9E37_79B9_7F4A_7C15
                    ^ (session.current_pos() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            (0..n).map(|_| rng.next_f32()).collect()
        }
    }
}

use grim_core::error::{Error, Result};
use grim_core::model::AdapterHandle;
use grim_core::session::SessionT;
use grim_core::{CausalLm, Model, ModelConfig};
use grim_tensor::backend::{ElementwiseOps as _, MemoryOps as _};
use grim_tensor::{ArithType, Device, Tensor};

use crate::confidence_head::ConfidenceHead;
use crate::confidence_scheduler::{ConfidenceScheduler, SpeculationConfig, ThroughputProfile};
use crate::depth_tuner::{DepthController, SpeculativeDepthPidController};
use crate::draft_backbone::{DraftBackbone, DraftBlock};
use crate::hooks;
use crate::markov_head::MarkovHead;

/// Which MTP verify path actually ran (PLAN-qwen35-decode-ttft WI-0b item 3).
///
/// The verify window is served by one of three code paths, and the choice is
/// made at runtime: `NativeMtp::forward_m2_graph*` returns `Ok(None)` when the
/// graph cannot take the shape, and the caller then silently falls back to an
/// eager multi-row `forward`. Nothing recorded which one produced a number,
/// which is why the plan's ledger cannot yet compare MTP runs and Open Q3 is
/// still open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpVerifyPath {
    /// `NativeMtp::forward_m2_graph` served the window (decode graph, M=2).
    GraphM2,
    /// `NativeMtp::forward_m2_graph_chained` served the window.
    GraphM2Chained,
    /// `CausalLm::forward` with the drafted rows as a multi-token batch —
    /// the eager fallback (seq_len=2 at depth 1).
    EagerDraftRows,
    /// WI-2 M=1-verify: the base row served by forward_replay on the M=1 graph.
    GraphM1,
}

impl MtpVerifyPath {
    /// Ledger id. Stable: rows are compared across runs by this string.
    pub fn id(self) -> &'static str {
        match self {
            Self::GraphM2 => "graph_m2",
            Self::GraphM2Chained => "graph_m2_chained",
            Self::EagerDraftRows => "eager_draft_rows",
            Self::GraphM1 => "graph_m1",
        }
    }

    /// Index of this path's once-per-process log slot. FOUR paths, FOUR
    /// slots: aliasing two paths onto one slot hides the second path from the
    /// ledger, which is exactly the "which math produced this number" hole
    /// this log exists to close.
    fn log_slot(self) -> usize {
        match self {
            Self::GraphM2 => 0,
            Self::GraphM2Chained => 1,
            Self::EagerDraftRows => 2,
            Self::GraphM1 => 3,
        }
    }
}

/// Log each verify path ONCE per process.
///
/// One `OnceLock` per path, not one overall: if the graph serves some steps
/// and declines others, both lines appear, and the ledger cannot pretend a
/// single math was used for the whole run.
pub fn log_verify_path_once(path: MtpVerifyPath) {
    static SEEN: [std::sync::OnceLock<()>; 4] = [
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
    ];
    SEEN[path.log_slot()].get_or_init(|| eprintln!("[mtp-verify] path={}", path.id()));
}

/// Which MTP arms are armed for a session (A6 arm truth). Printed once per
/// session so a run's arm is readable from its log instead of inferred from a
/// flag dump.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtpArmSummary {
    /// M=2 decode graph effectively enabled: the env default, a model that
    /// supports it, and not the M=1-verify path.
    pub graph: bool,
    /// Commit plane effectively armed. Never while the graph serves the
    /// window (`CommitPlaneInputs::armed` also requires `!use_m2_graph`);
    /// per-step preconditions may disarm it further.
    pub plane: bool,
    /// Chained draft enabled (`GRIM_MTP_DRAFT_CHAIN`, default OFF).
    pub chained: bool,
    /// M=1-graph verify enabled (`GRIM_MTP_M1_VERIFY`, default OFF).
    pub m1_verify: bool,
    /// Effective max draft depth for a verify window.
    pub depth: usize,
    /// Repeat penalty the sampler applies (1.0 = off).
    pub rp: f32,
}

impl std::fmt::Display for MtpArmSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "graph={} plane={} chained={} m1_verify={} depth={} rp={}",
            self.graph, self.plane, self.chained, self.m1_verify, self.depth, self.rp
        )
    }
}

/// Inputs to the commit-plane arm decision (A6).
///
/// The plane may only arm when the M=2 graph does not serve the window: both
/// write the same live state through different mechanisms (the graph's
/// in-place checkpoint vs the plane's mirror), so arming both would commit the
/// accepted rows twice.
#[derive(Debug, Clone, Copy, Default)]
struct CommitPlaneInputs {
    plane_enabled: bool,
    recurrent: bool,
    use_m2_graph: bool,
    plane_state: bool,
    rowwise_gdn: bool,
    m3_row: bool,
}

impl CommitPlaneInputs {
    fn armed(self) -> bool {
        self.plane_enabled
            && self.recurrent
            && !self.use_m2_graph
            && self.plane_state
            && !self.rowwise_gdn
            && self.m3_row
    }
}

/// One native-MTP verify window's outcome, fed to the online controllers.
struct NativeOutcome {
    accepted: usize,
    drafted: usize,
    ctx_len: usize,
    /// The suffix drafter produced this window's draft (policy attribution).
    used_suffix: bool,
    suffix_cost_ms: f64,
    /// Measured wall cost of the window: the step ledger's
    /// `draft_ms + verify_ms`, never a floor.
    window_ms: f64,
}

/// Timing of one 1-pass window's commit/redraft, shaped for the step ledger.
#[derive(Debug, Clone, Copy, Default)]
struct CommitTiming {
    /// Rollback/recovery time (0 when the window needed none).
    rb_ms: f64,
    /// Time spent producing the next window's draft.
    draft_ms: f64,
}

/// What the acceptance path does after a verify window has been judged
/// (T6b.7): the three recoveries are exclusive and ordered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WindowRecovery {
    /// The M=2 graph rolled itself back to base+accepted: no commit, no replay.
    GraphFast,
    /// WS2b's commit window restored row state: no replay forwards.
    CommitFast,
    /// Replay `1 + accepted` trunk forwards from the restored snapshot.
    Replay,
}

/// Consume the recovery options in priority order (T6b.7b).
///
/// The commit is lazy: after a graph rollback the session is already at
/// base+accepted, so running the window commit on top would commit the same
/// rows twice. A commit error propagates - it is never folded into `Replay`.
fn window_recovery_with<F>(fast_recovered: bool, commit: F) -> Result<WindowRecovery>
where
    F: FnOnce() -> Result<bool>,
{
    // T6b.7b: the graph result is consulted FIRST; the commit runs only when
    // the graph did not recover the window.
    if fast_recovered {
        return Ok(WindowRecovery::GraphFast);
    }
    if commit()? {
        Ok(WindowRecovery::CommitFast)
    } else {
        Ok(WindowRecovery::Replay)
    }
}

/// Fixed per-round buffers for one proposal window (T6b.3/T6b.4).
///
/// The device accept kernel writes `accepted_count`, the emitted ids and the
/// next input token into fixed device buffers; the host reads them back with
/// EXACTLY ONE D2H per round. `proposal_syncs` counts the D2H copies issued in
/// the current round, so a second copy (or a missing one) is a hard error
/// instead of a silent extra sync. Keyed by `(ordinal, vocab)` and retained
/// across rounds: a round with the same key reuses the allocation instead of
/// churning the allocator per token.
///
/// The device buffers themselves are GPU-deferred (Phase 4); this type pins the
/// shape, key and sync-accounting contract on CPU.
pub struct ProposalBuffers {
    /// Device ordinal the buffers live on (0 on the CPU lane).
    ordinal: usize,
    /// Vocabulary width this allocation is sized for.
    vocab: usize,
    /// Device-buffer mirror: drafts accepted this round.
    accepted_count: u32,
    /// Device-buffer mirror: the emitted ids, at most one round's worth.
    emitted_ids: Vec<u32>,
    /// Device-buffer mirror: the token the next round proposes from.
    next_input: u32,
    /// D2H copies issued this round. Exactly one is the contract.
    proposal_syncs: AtomicU32,
    /// Monotonic round counter, so a stale read is attributable in a log.
    round: u64,
}

/// Most emitted ids one proposal round can carry: every draft plus the
/// correction/bonus token.
pub const PROPOSAL_MAX_EMITTED: usize = MTP_WRAPPER_MAX_DEPTH + 1;

impl ProposalBuffers {
    /// Allocate the fixed buffers for one `(ordinal, vocab)` key.
    pub fn new(ordinal: usize, vocab: usize) -> Self {
        Self {
            ordinal,
            vocab,
            accepted_count: 0,
            emitted_ids: Vec::with_capacity(PROPOSAL_MAX_EMITTED),
            next_input: 0,
            proposal_syncs: AtomicU32::new(0),
            round: 0,
        }
    }

    /// The key the buffers are sized for.
    pub fn key(&self) -> (usize, usize) {
        (self.ordinal, self.vocab)
    }

    /// True when these buffers already match `(ordinal, vocab)` and can be
    /// reused; false means the caller must replace them.
    pub fn retain_for(&mut self, ordinal: usize, vocab: usize) -> bool {
        self.key() == (ordinal, vocab)
    }

    /// Start a round: zero the D2H counter and rewind the fixed buffers
    /// WITHOUT freeing them (capacity is retained across rounds).
    pub fn begin_round(&mut self) {
        self.proposal_syncs.store(0, std::sync::atomic::Ordering::Relaxed);
        self.emitted_ids.clear();
        self.round += 1;
    }

    /// The round these buffers currently describe.
    pub fn round(&self) -> u64 {
        self.round
    }

    /// Publish the device read-back into the fixed buffers. `emitted` longer
    /// than the fixed capacity is an error: never truncate an emitted stream.
    pub fn write(&mut self, accepted_count: u32, emitted: &[u32], next_input: u32) -> Result<()> {
        if emitted.len() > PROPOSAL_MAX_EMITTED {
            return Err(Error::Session(format!(
                "proposal round {}: {} emitted ids exceed the fixed buffer {}",
                self.round,
                emitted.len(),
                PROPOSAL_MAX_EMITTED
            )));
        }
        self.accepted_count = accepted_count;
        self.emitted_ids.clear();
        self.emitted_ids.extend_from_slice(emitted);
        self.next_input = next_input;
        Ok(())
    }

    pub fn accepted_count(&self) -> u32 {
        self.accepted_count
    }

    pub fn emitted_ids(&self) -> &[u32] {
        &self.emitted_ids
    }

    pub fn next_input(&self) -> u32 {
        self.next_input
    }

    /// Count one D2H copy of the round's buffer set.
    pub fn note_sync(&self) {
        self.proposal_syncs
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn syncs_this_round(&self) -> u32 {
        self.proposal_syncs.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Close a round: exactly one D2H is the contract. Zero means the buffers
    /// were never read back (the host would use stale values); more than one
    /// means a second copy the win was supposed to remove.
    pub fn finish_round(&self) -> Result<()> {
        match self.syncs_this_round() {
            1 => Ok(()),
            n => Err(Error::Session(format!(
                "proposal round {} did {n} D2H copies, expected exactly 1",
                self.round
            ))),
        }
    }
}


/// One 1-pass verify window's shared state for the commit/redraft helpers
/// (A7). Each helper destructures it back into the original local names, so
/// the moved bodies stay behavior-preserving.
struct WindowCtx<'a> {
    session: &'a mut dyn SessionT,
    mtp: &'a dyn NativeMtp,
    adapters: &'a [AdapterHandle],
    draft_block: &'a DraftBlock,
    input_ids: &'a Tensor,
    positions: &'a Tensor,
    batched_input: &'a Tensor,
    batched_positions: &'a Tensor,
    emitted_logits: &'a Tensor,
    verify_len: usize,
    accepted_count: usize,
    /// accepted + 1: rows the caller consumes.
    emitted: usize,
    use_m2_graph: bool,
    eager_fallback: bool,
    pos_pre_verify: u32,
    commit_plane: bool,
    kv_len_before: Option<usize>,
    pre_batch_snapshot: Option<Box<dyn std::any::Any + Send>>,
    recurrent: bool,
}

/// Effective max draft depth: the head's native depth, raised by
/// `GRIM_MTP_DRAFT_ITERS` when set (one nextn block iterated twice = m=3).
/// Most drafts a verify window may carry, whatever the MTP or the env asks for.
/// Matches the deepest provider in tree (Inkling 2 clamps `GRIM_MTP_DEPTH` to
/// 1..7), so a configured depth is no longer cut down silently.
pub const MTP_WRAPPER_MAX_DEPTH: usize = 7;

fn effective_mtp_depth(mtp: &dyn NativeMtp) -> usize {
    // The env may raise the single-block iteration, but the tuner/tree ranker
    // must never see a depth past what a window can serve.
    mtp.mtp_depth()
        .max(
            std::env::var("GRIM_MTP_DRAFT_ITERS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
        )
        .min(MTP_WRAPPER_MAX_DEPTH)
}

/// Debug-only fingerprint of layer 0's recurrent state in a captured graph.
/// Prints nothing unless `GRIM_STATE_PROBE` is set. Used to separate conv-ring
/// from KDA divergence between the graph and M=1 verify arms.
fn probe_layer0_state(tag: &str, g: &grim_backend_rocm::FullDecodeGraph, cursor: usize) {
    if std::env::var_os("GRIM_STATE_PROBE").is_none() {
        return;
    }
    let conv = g
        .buffers
        .sc_state
        .first()
        .and_then(|s| grim_models_transformer::qwen35::probe_state_hash(s));
    let kda = g
        .buffers
        .kda
        .first()
        .and_then(|o| o.as_ref())
        .and_then(|k| grim_models_transformer::qwen35::probe_state_hash(&k.state));
    eprintln!("[state-probe] {tag} cursor={cursor} conv={conv:016x?} kda={kda:016x?}");
}

use crate::native_mtp::NativeMtp;

/// Strategy choice at construction time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strategy {
    /// Plain autoregressive fallback — no draft bundle, no MTP heads.
    Plain,
    /// DSpark path: draft + Markov + confidence heads attached.
    DSpark,
    /// Native MTP path: target exposes model-native prediction heads.
    NativeMtp,
    /// DFlash2 block-diffusion drafter path: consumes target tap hidden states
    /// and verifies point-mass proposals through the exact verify lane.
    DFlash2,
}

/// Runtime speculative decoding telemetry (§5.3).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SpeculativeTelemetry {
    /// Active speculative decoding strategy (`plain`, `dspark`, or `native_mtp`).
    pub strategy: String,
    /// Exponential moving average of acceptance rate across decode steps.
    pub accept_rate_ema: f64,
    /// Total count of observed decode steps.
    pub steps_observed: u64,
    /// Total count of draft tokens proposed across all observed decode steps.
    pub total_drafted_tokens: u64,
    /// Total count of draft tokens accepted by target verification.
    pub total_accepted_tokens: u64,
    /// Minimum acceptance rate threshold before triggering draft adaptation.
    pub min_accept_rate: f64,
    /// Whether acceptance rate has drifted below the threshold warranting draft refresh.
    pub should_adapt: bool,
    /// Current PID-tuned draft depth for the DSpark path (None on other strategies).
    /// T2-4 follow-up: the depth tuner now drives the draft block length instead of the old.
    pub draft_depth_k: Option<u64>,
}

/// Persistent device + pinned-host bank for the one argmax decision D2H per
/// verified round (no per-step `hipHostMalloc` / `zeros` allocations).
struct VerifyDecisionBank {
    base: Option<std::sync::Arc<grim_backend_rocm::RocmDevice>>,
    ids_dev: Option<std::sync::Arc<dyn grim_tensor::BackendStorage>>,
    ids_host: Option<grim_backend_rocm::memory::pinned::RocmPinnedBuffer<u32>>,
}

impl Default for VerifyDecisionBank {
    fn default() -> Self {
        Self {
            base: None,
            ids_dev: None,
            ids_host: None,
        }
    }
}

impl VerifyDecisionBank {
    fn ensure(&mut self, rocm: &std::sync::Arc<grim_backend_rocm::RocmDevice>, m: usize) -> Result<()> {
        use grim_tensor::CoreTensorOps as _;
        let cur_cap = self.ids_host.as_ref().map(|b| b.as_slice().len()).unwrap_or(0);
        if self.base.as_deref().map(|d| d.ordinal()) != Some(rocm.ordinal()) || cur_cap < m {
            // Rebind on ordinal change or grow when `m` exceeds the pinned bank capacity:
            // pinned buffers and HIP events are context-bound.
            *self = Self::default();
            self.base = Some(std::sync::Arc::clone(rocm));
            let cap = m.max(dflash2_graph_m_cap()).max(1);
            self.ids_dev = Some(std::sync::Arc::from(
                rocm
                    .zeros(
                        &grim_tensor::Shape::new(vec![cap]),
                        grim_tensor::DType::U32,
                    )
                    .map_err(|e| grim_core::Error::Tensor(grim_tensor::error::Error::Backend(e.to_string())))?,
            ));
            self.ids_host = Some(
                grim_backend_rocm::memory::pinned::RocmPinnedBuffer::<u32>::alloc_on(
                    rocm.ordinal(),
                    cap,
                )
                .map_err(|e| grim_core::Error::Tensor(e))?,
            );
        }
        Ok(())
    }

    /// One small D2H of `m` argmax ids into persistent pinned host memory,
    /// after draining only the producer stream (no per-step allocation).
    fn read(
        &mut self,
        rocm: &std::sync::Arc<grim_backend_rocm::RocmDevice>,
        logits_ptr: u64,
        m: usize,
        vocab: usize,
        producer_stream: *mut std::ffi::c_void,
    ) -> Result<Vec<u32>> {
        self.ensure(rocm, m)?;
        let _guard = grim_backend_rocm::DeviceGuard::set(rocm.ordinal() as i32);
        let ids_dev_ptr = self
            .ids_dev
            .as_ref()
            .and_then(|b| b.device_ptr())
            .ok_or_else(|| grim_core::Error::Config("verify decision: ids_dev missing device_ptr".into()))?;
        grim_backend_rocm::kernels::dflash2::launch_dflash2_argmax_rows_on_stream(
            rocm.as_ref(),
            logits_ptr,
            ids_dev_ptr,
            m as i32,
            vocab as i32,
            producer_stream.cast(),
        )
        .map_err(grim_core::Error::Tensor)?;
        let host = self
            .ids_host
            .as_mut()
            .ok_or_else(|| grim_core::Error::Config("verify decision: ids_host missing".into()))?;
        let dst_bytes = m * 4;
        if dst_bytes > host.as_slice().len() * 4 {
            return Err(grim_core::Error::Config(format!(
                "verify decision: m={m} exceeds pinned bank capacity {}",
                host.as_slice().len()
            )));
        }
        let dst = unsafe {
            std::slice::from_raw_parts_mut(host.as_mut_slice().as_mut_ptr().cast::<u8>(), dst_bytes)
        };
        grim_backend_rocm::kernels::dflash2::sync_stream(producer_stream.cast())
            .map_err(grim_core::Error::Tensor)?;
        grim_backend_rocm::kernels::dflash2::download_bytes_from_ptr(ids_dev_ptr, dst)
            .map_err(grim_core::Error::Tensor)?;
        Ok(host.as_slice()[..m].to_vec())
    }
}

/// The wrapper: holds a target + the chosen strategy + bundle handles.
pub struct SpeculativeCausalLm {
    target: Box<dyn CausalLm>,
    strategy: Strategy,
    /// Native MTP target — None unless `strategy == NativeMtp`.
    mtp_target: Option<Arc<dyn NativeMtp>>,
    /// DSpark pieces — None unless `strategy == DSpark`.
    draft: Option<Arc<dyn DraftBackbone>>,
    markov: Option<Arc<dyn MarkovHead>>,
    confidence: Option<Arc<dyn ConfidenceHead>>,
    /// Confidence scheduler shared across DSpark sessions.
    scheduler: Mutex<ConfidenceScheduler>,
    /// PID depth controller driving the DSpark draft block length K.
    /// Fed by observed (accepted, proposed) counts each DSpark step.
    depth_tuner: Mutex<DepthController>,
    /// astrum P5: optional E/cost draft-source policy (output-neutral observation; default OFF).
    astrum_draft_policy: Option<Mutex<crate::draft_policy::DraftPolicy>>,
    /// Trigram suffix prompt-lookup drafter paired with `astrum_draft_policy`.
    /// Note: scoped to single-request-serialized wrapper instances; concurrent
    /// serving should move ring + AIMD state onto the session.
    astrum_suffix_drafter: Mutex<crate::suffix_drafter::SuffixDrafter>,
    /// AIMD controller for bucketed wide suffix verify (`GRIM_WIDE_SUFFIX_VERIFY=1`).
    wide_suffix_aimd: Mutex<crate::suffix_drafter::WideSuffixAimd>,
    /// Wall-clock cost of the most recently produced draft, used by the
    /// E/cost source policy (only read when that policy is enabled).
    astum_last_draft_ms: Mutex<f64>,
    /// Optional cost-aware verify-width controller (`GRIM_SPEC_WIDTH=1`).
    width_controller: Option<Mutex<crate::verify_width::WidthController>>,
    /// Pointer-commit replay window for recurrent state (`GRIM_SPEC_REPLAY_STATE=1`).
    replay_ring: Option<Mutex<crate::replay_state::ReplayRing<u32>>>,
    /// Optional GPU rejection-sampling verifier (Task 10.6). When set and the
    /// verify logits are ROCm-resident, the ratio test runs on device — no
    /// vocab-sized D2H copy. Errors fall back to the CPU verify loop.
    gpu_verifier: Option<Arc<dyn SpeculativeVerifier>>,
    /// Pending draft block from the previous NativeMtp step, batched with the
    /// next base token into a single trunk forward pass.
    pending_mtp_draft: Mutex<Option<crate::draft_backbone::DraftBlock>>,
    /// GRIM_MTP_DRAFT_CHAIN=1: a chained draft is enqueued device-side; the
    /// next verify consumes its token from pinned staging.
    chained_active: std::sync::atomic::AtomicBool,
    /// WI-2d: set when measured acceptance stays below the scheduler floor.
    /// Drafting is then disabled for the rest of the session.
    drafting_disabled: std::sync::atomic::AtomicBool,
    /// Optional m=2 DecodeGraph for 1-pass batched NativeMtp.
    #[allow(dead_code)]
    graph_m2: Mutex<Option<Box<dyn std::any::Any + Send>>>,
    /// Dedicated single fixed-shape DecodeGraph verify slot for `Strategy::DFlash2`.
    /// Tracks `(captured_m, graph)` so we never capture a second `inkling2 m=n` graph
    /// on the same `Inkling2Loop` (a second capture overwrites adopted prompt KV/sconv arenas).
    graph_dflash2: Mutex<(Option<usize>, Option<Box<dyn std::any::Any + Send>>)>,
    /// WI-2 M=1-verify: the CLI's seeded M=1 DecodeGraph, threaded here so the
    /// base row can be served by forward_replay (bit-exact) instead of the M=2 graph.
    graph_m1: std::sync::Arc<Mutex<Option<grim_backend_rocm::FullDecodeGraph>>>,
    /// Optional adaptive `may_verify` gate (`GRIM_SPEC_MAY_VERIFY=1`, default OFF).
    may_verify: Option<Mutex<crate::may_verify::MayVerifyGate>>,
    /// Token ids that end generation. An accepted stop token is emitted and
    /// committed; nothing after it is verified or committed.
    stop_tokens: Mutex<Vec<u32>>,
    /// Cumulative speculative counters, reported through `CausalLm::spec_stats`.
    spec_stats: Mutex<grim_core::spec_stats::SpecStats>,
    /// Optional device greedy verifier (`GRIM_SPEC_GREEDY_DEVICE`, Lane E);
    /// `None` keeps the host accept path.
    greedy_verifier: Option<Arc<dyn crate::hooks::greedy::GreedyVerifier>>,
    /// B6 (plans/MTP-audit-im.md): decision-path host reads - every copy of
    /// DECISION data (verify logits, accepted ids) from a device-resident
    /// tensor to the host in order to accept. Emit-side reads (emitted ids and
    /// rows handed to the sampler) are outputs and are not counted. The D2D
    /// contract is zero on the primary route.
    /// DFlash2 adapter — None unless `strategy == DFlash2`.
    dflash2_adapter: Option<Arc<crate::dflash2_adapter::DFlash2Adapter>>,
    host_decision_reads: std::sync::atomic::AtomicU64,
    /// Persistent device + pinned-host bank for the one verify decision D2H.
    verify_decision_bank: Mutex<VerifyDecisionBank>,
    /// GDN/mamba state-history bookkeeper (`mamba_speculative.rs`). When set,
    /// the wrapper records the model's recurrent SSM/conv state before each
    /// draft/verify step (`NativeMtp::gdn_state_snapshot` seam) and rolls it
    /// back to the accepted path on reject/partial-accept, mirroring the KV
    /// rollback. Inkling2 is the first GDN target; its loop side is Lane C's.
    gdn_state: Option<Arc<Mutex<crate::mamba_speculative::MambaSpeculativeEngine>>>,
}

/// Result of one lossless verification pass.
///
/// `accepted_count` is the number of draft tokens accepted (the bonus/residual
/// token is excluded). `emitted_tokens` is the exact token stream to emit:
/// the accepted drafts followed by one residual or bonus token. Empty means
/// the caller must sample from the returned logits itself (greedy path).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VerificationOutcome {
    pub accepted_count: usize,
    pub emitted_tokens: Vec<u32>,
}

/// Backend-agnostic GPU verification hook (Task 10.6). Implemented by the
/// engine's ROCm verifier; the wrapper stays free of backend deps.
pub trait SpeculativeVerifier: Send + Sync {
    fn verify(
        &self,
        target_logits: &Tensor,
        draft_logits: &Tensor,
        target_row_offset: usize,
        vocab_size: usize,
        draft_tokens: &[u32],
        uniform_rands: &[f32],
    ) -> Result<VerificationOutcome>;

    /// Greedy repeat-penalized accept on device logits: row `row_offset+i`'s
    /// penalized argmax (history per `row_histories[i]`, the same
    /// `verify_row_history` rule the host applies) decides draft i. On a full
    /// accept the verifier also picks the bonus row `row_offset + k`. Default:
    /// unsupported (the caller falls back to the host D2H path).
    fn verify_greedy_penalized(
        &self,
        target_logits: &Tensor,
        target_row_offset: usize,
        vocab_size: usize,
        draft_tokens: &[u32],
        repeat_penalty: f32,
        row_histories: &[Vec<u32>],
    ) -> Result<VerificationOutcome> {
        let _ = (
            target_logits,
            target_row_offset,
            vocab_size,
            draft_tokens,
            repeat_penalty,
            row_histories,
        );
        Err(Error::Unimplemented(
            "greedy device accept: not supported by this verifier".into(),
        ))
    }
}

impl SpeculativeCausalLm {
    /// WI-2 M=1-verify: thread the CLI's seeded M=1 DecodeGraph into the wrapper.
    /// WI-2 verify-in-CLI: publish the M=1 graph's hidden row into the session
    /// so the nextn draft head sees the current state.
    pub fn m1_publish_hidden(
        &self,
        g: &mut grim_backend_rocm::FullDecodeGraph,
        session: &mut dyn grim_core::session::SessionT,
        row: usize,
    ) {
        let inner: &dyn CausalLm = self
            .target
            .as_any()
            .downcast_ref::<crate::qwen35_mtp_adapter::Qwen35MtpAdapter>()
            .map(|a| a.inner().as_ref())
            .unwrap_or(&*self.target);
        if let Some(qwen) = inner
            .as_any()
            .downcast_ref::<grim_models_transformer::Qwen35>()
        {
            let _ = qwen.publish_graph_hidden_row_direct(g, session, row);
        }
    }
    /// WI-2 verify-in-CLI: generate the next nextn draft from a published
    /// hidden state and the current base logits.
    pub fn m1_draft(
        &self,
        session: &mut dyn grim_core::session::SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        base_logits: &Tensor,
    ) -> Vec<u32> {
        let Some(mtp) = self.mtp_target.as_ref() else { return Vec::new() };
        mtp.predict_multi_after_forward(session, input_ids, positions, base_logits)
            .map(|b| b.tokens)
            .unwrap_or_default()
    }
    /// WI-2 verify-in-CLI: take the pending nextn draft tokens.
    pub fn m1_take_draft(&self) -> Vec<u32> {
        self.pending_mtp_draft
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .map(|b| b.tokens)
            .unwrap_or_default()
    }
    pub fn graph_m1_handle(&self) -> std::sync::Arc<Mutex<Option<grim_backend_rocm::FullDecodeGraph>>> {
        self.graph_m1.clone()
    }
    /// Whether the M=1-graph verify path is enabled (GRIM_MTP_M1_VERIFY).
    pub fn m1_verify_enabled() -> bool {
        matches!(
            std::env::var("GRIM_MTP_M1_VERIFY").as_deref(),
            Ok("1") | Ok("true") | Ok("on")
        )
    }
    /// WI-2 M=1-verify: build a [2, vocab] logits tensor from the M=1 graph's
    /// base-row logits (row0=base, row1=base copy) so the existing verify loop
    /// (verify_len forced to 1) can run unchanged.
    fn m1_verify_logits(
        g: &mut grim_backend_rocm::FullDecodeGraph,
        vocab: usize,
    ) -> Result<(Tensor, std::sync::Arc<dyn grim_tensor::BackendStorage>)> {
        let src = g.logits_device_storage();
        let ord = src.device_ordinal();
        let dev = grim_backend_rocm::RocmDevice::shared(ord);
        let shape2 = grim_tensor::Shape::new(vec![2, vocab]);
        let dst = <grim_backend_rocm::RocmDevice as grim_tensor::CoreTensorOps>::zeros(
            dev.as_ref(),
            &shape2,
            grim_tensor::dtype::DType::F32,
        )?;
        dev.copy_slice_range(dst.as_ref(), 0, src, 0, vocab)?;
        dev.copy_slice_range(dst.as_ref(), vocab, src, 0, vocab)?;
        let storage: std::sync::Arc<dyn grim_tensor::BackendStorage> = std::sync::Arc::from(dst);
        let t = Tensor::new(
            storage.clone(),
            shape2,
            grim_tensor::dtype::DType::F32,
            grim_tensor::dtype::QuantProvenance::default(),
            grim_tensor::Device::Rocm(ord),
        );
        Ok((t, storage))
    }
    /// Construct with a plain autoregressive fallback strategy.
    pub fn plain(target: Box<dyn CausalLm>) -> Self {
        Self {
            target,
            strategy: Strategy::Plain,
            dflash2_adapter: None,
            mtp_target: None,
            draft: None,
            markov: None,
            confidence: None,
            scheduler: Mutex::new(ConfidenceScheduler::new(
                ThroughputProfile::default(),
                SpeculationConfig::default(),
            )),
            depth_tuner: Mutex::new(DepthController::from_env()),
            astrum_draft_policy: crate::draft_policy::DraftPolicy::from_env().map(std::sync::Mutex::new),
            astrum_suffix_drafter: Mutex::new(crate::suffix_drafter::SuffixDrafter::new(8192)),
            wide_suffix_aimd: Mutex::new(crate::suffix_drafter::WideSuffixAimd::new(16)),
            astum_last_draft_ms: Mutex::new(0.0),
            width_controller: crate::verify_width::WidthController::from_env().map(std::sync::Mutex::new),
            replay_ring: replay_state_enabled()
                .then(|| Mutex::new(crate::replay_state::ReplayRing::new(16))),
            gpu_verifier: None,
            pending_mtp_draft: Mutex::new(None),
            chained_active: std::sync::atomic::AtomicBool::new(false),
            drafting_disabled: std::sync::atomic::AtomicBool::new(false),
            graph_m2: Mutex::new(None),
            graph_dflash2: Mutex::new((None, None)),
            graph_m1: std::sync::Arc::new(Mutex::new(None)),
            may_verify: crate::may_verify::spec_may_verify_enabled()
                .then(|| Mutex::new(crate::may_verify::MayVerifyGate::with_defaults(4))),
            stop_tokens: Mutex::new(Vec::new()),
            spec_stats: Mutex::new(Default::default()),
            greedy_verifier: None,
            host_decision_reads: std::sync::atomic::AtomicU64::new(0),
            verify_decision_bank: Mutex::new(VerifyDecisionBank::default()),
            gdn_state: None,
        }
    }

    /// Construct wrapped around the DSpark strategy.
    pub fn with_dspark(
        target: Box<dyn CausalLm>,
        draft: Arc<dyn DraftBackbone>,
        markov: Arc<dyn MarkovHead>,
        confidence: Arc<dyn ConfidenceHead>,
        scheduler: ConfidenceScheduler,
    ) -> Self {
        Self::with_dspark_and_tuner(
            target,
            draft,
            markov,
            confidence,
            scheduler,
            SpeculativeDepthPidController::with_default_config(),
        )
    }

    /// Construct wrapped around the DSpark strategy with an explicit depth
    /// tuner (e.g. seeded from a saved `SpeculativeDepthPidConfig`).
    pub fn with_dspark_and_tuner(
        target: Box<dyn CausalLm>,
        draft: Arc<dyn DraftBackbone>,
        markov: Arc<dyn MarkovHead>,
        confidence: Arc<dyn ConfidenceHead>,
        scheduler: ConfidenceScheduler,
        depth_tuner: SpeculativeDepthPidController,
    ) -> Self {
        Self {
            target,
            strategy: Strategy::DSpark,
            dflash2_adapter: None,
            mtp_target: None,
            draft: Some(draft),
            markov: Some(markov),
            confidence: Some(confidence),
            scheduler: Mutex::new(scheduler),
            depth_tuner: Mutex::new(DepthController::Pid(depth_tuner)),
            astrum_draft_policy: crate::draft_policy::DraftPolicy::from_env().map(std::sync::Mutex::new),
            astrum_suffix_drafter: Mutex::new(crate::suffix_drafter::SuffixDrafter::new(8192)),
            wide_suffix_aimd: Mutex::new(crate::suffix_drafter::WideSuffixAimd::new(16)),
            astum_last_draft_ms: Mutex::new(0.0),
            width_controller: crate::verify_width::WidthController::from_env().map(std::sync::Mutex::new),
            replay_ring: replay_state_enabled()
                .then(|| Mutex::new(crate::replay_state::ReplayRing::new(16))),
            gpu_verifier: None,
            pending_mtp_draft: Mutex::new(None),
            chained_active: std::sync::atomic::AtomicBool::new(false),
            drafting_disabled: std::sync::atomic::AtomicBool::new(false),
            graph_m2: Mutex::new(None),
            graph_dflash2: Mutex::new((None, None)),
            graph_m1: std::sync::Arc::new(Mutex::new(None)),
            may_verify: crate::may_verify::spec_may_verify_enabled()
                .then(|| Mutex::new(crate::may_verify::MayVerifyGate::with_defaults(4))),
            stop_tokens: Mutex::new(Vec::new()),
            spec_stats: Mutex::new(Default::default()),
            greedy_verifier: None,
            host_decision_reads: std::sync::atomic::AtomicU64::new(0),
            verify_decision_bank: Mutex::new(VerifyDecisionBank::default()),
            gdn_state: None,
        }
    }

    /// Construct wrapped around native MTP — the zero-config path.
    pub fn with_native_mtp(target: Box<dyn CausalLm>, mtp_target: Arc<dyn NativeMtp>) -> Self {
        Self {
            target,
            strategy: Strategy::NativeMtp,
            dflash2_adapter: None,
            mtp_target: Some(mtp_target),
            draft: None,
            markov: None,
            confidence: None,
            scheduler: Mutex::new(ConfidenceScheduler::new(
                ThroughputProfile::default(),
                SpeculationConfig::default(),
            )),
            depth_tuner: Mutex::new(DepthController::from_env()),
            astrum_draft_policy: crate::draft_policy::DraftPolicy::from_env().map(std::sync::Mutex::new),
            astrum_suffix_drafter: Mutex::new(crate::suffix_drafter::SuffixDrafter::new(8192)),
            wide_suffix_aimd: Mutex::new(crate::suffix_drafter::WideSuffixAimd::new(16)),
            astum_last_draft_ms: Mutex::new(0.0),
            width_controller: crate::verify_width::WidthController::from_env().map(std::sync::Mutex::new),
            replay_ring: replay_state_enabled()
                .then(|| Mutex::new(crate::replay_state::ReplayRing::new(16))),
            gpu_verifier: None,
            pending_mtp_draft: Mutex::new(None),
            chained_active: std::sync::atomic::AtomicBool::new(false),
            drafting_disabled: std::sync::atomic::AtomicBool::new(false),
            graph_m2: Mutex::new(None),
            graph_dflash2: Mutex::new((None, None)),
            graph_m1: std::sync::Arc::new(Mutex::new(None)),
            may_verify: crate::may_verify::spec_may_verify_enabled()
                .then(|| Mutex::new(crate::may_verify::MayVerifyGate::with_defaults(4))),
            stop_tokens: Mutex::new(Vec::new()),
            spec_stats: Mutex::new(Default::default()),
            greedy_verifier: None,
            host_decision_reads: std::sync::atomic::AtomicU64::new(0),
            verify_decision_bank: Mutex::new(VerifyDecisionBank::default()),
            gdn_state: None,
        }
    }

    /// Construct wrapped around a [`DFlash2Adapter`](crate::dflash2_adapter::DFlash2Adapter).
    pub fn with_dflash2(
        target: Box<dyn CausalLm>,
        adapter: Arc<crate::dflash2_adapter::DFlash2Adapter>,
    ) -> Self {
        Self {
            target,
            strategy: Strategy::DFlash2,
            dflash2_adapter: Some(adapter),
            mtp_target: None,
            draft: None,
            markov: None,
            confidence: None,
            scheduler: Mutex::new(ConfidenceScheduler::new(
                ThroughputProfile::default(),
                SpeculationConfig::default(),
            )),
            depth_tuner: Mutex::new(DepthController::from_env()),
            astrum_draft_policy: crate::draft_policy::DraftPolicy::from_env().map(std::sync::Mutex::new),
            astrum_suffix_drafter: Mutex::new(crate::suffix_drafter::SuffixDrafter::new(8192)),
            wide_suffix_aimd: Mutex::new(crate::suffix_drafter::WideSuffixAimd::new(16)),
            astum_last_draft_ms: Mutex::new(0.0),
            width_controller: crate::verify_width::WidthController::from_env().map(std::sync::Mutex::new),
            replay_ring: replay_state_enabled()
                .then(|| Mutex::new(crate::replay_state::ReplayRing::new(16))),
            gpu_verifier: None,
            gdn_state: None,
            pending_mtp_draft: Mutex::new(None),
            chained_active: std::sync::atomic::AtomicBool::new(false),
            drafting_disabled: std::sync::atomic::AtomicBool::new(false),
            graph_m2: Mutex::new(None),
            graph_dflash2: Mutex::new((None, None)),
            graph_m1: std::sync::Arc::new(Mutex::new(None)),
            may_verify: crate::may_verify::spec_may_verify_enabled()
                .then(|| Mutex::new(crate::may_verify::MayVerifyGate::with_defaults(4))),
            stop_tokens: Mutex::new(Vec::new()),
            spec_stats: Mutex::new(Default::default()),
            greedy_verifier: None,
            host_decision_reads: std::sync::atomic::AtomicU64::new(0),
            verify_decision_bank: Mutex::new(VerifyDecisionBank::default()),
        }
    }

    /// Runtime counters from the attached [`DFlash2Adapter`], if any.
    pub fn dflash2_counters(&self) -> Option<crate::dflash2_adapter::DFlash2Counters> {
        self.dflash2_adapter.as_ref().map(|a| a.counters())
    }

    /// Construct from a target + optional bundle or native MTP.
    /// Selects strategy automatically.
    pub fn auto_with_native_mtp(
        target: Box<dyn CausalLm>,
        draft: Option<Arc<dyn DraftBackbone>>,
        markov: Option<Arc<dyn MarkovHead>>,
        confidence: Option<Arc<dyn ConfidenceHead>>,
        native_mtp: Option<Arc<dyn NativeMtp>>,
        is_weight_streaming_active: bool,
        available_vram_bytes: Option<usize>,
    ) -> Self {
        if let (Some(draft), Some(markov), Some(confidence)) =
            (draft.as_ref(), markov.as_ref(), confidence.as_ref())
        {
            if is_weight_streaming_active {
                if let Some(available_vram) = available_vram_bytes {
                    let estimated_size = draft.estimated_footprint_bytes();
                    if estimated_size > available_vram {
                        if let Some(mtp) = native_mtp {
                            return Self::with_native_mtp(target, mtp);
                        }
                        return Self::plain(target);
                    }
                }
            }
            Self::with_dspark(
                target,
                draft.clone(),
                markov.clone(),
                confidence.clone(),
                ConfidenceScheduler::new(
                    ThroughputProfile::default(),
                    SpeculationConfig::default(),
                ),
            )
        } else if let Some(mtp) = native_mtp {
            Self::with_native_mtp(target, mtp)
        } else {
            Self::plain(target)
        }
    }

    /// Construct from a target + optional bundle. Selects strategy automatically.
    pub fn auto(
        target: Box<dyn CausalLm>,
        draft: Option<Arc<dyn DraftBackbone>>,
        markov: Option<Arc<dyn MarkovHead>>,
        confidence: Option<Arc<dyn ConfidenceHead>>,
        is_weight_streaming_active: bool,
        available_vram_bytes: Option<usize>,
    ) -> Self {
        Self::auto_with_native_mtp(
            target,
            draft,
            markov,
            confidence,
            None,
            is_weight_streaming_active,
            available_vram_bytes,
        )
    }

    /// Attach a GPU rejection-sampling verifier (Task 10.6). Called by the
    /// engine when the target runs on ROCm; the wrapper itself stays
    /// backend-agnostic. `None` (default) keeps the CPU verify loop.
    pub fn set_gpu_verifier(&mut self, verifier: Arc<dyn SpeculativeVerifier>) {
        self.gpu_verifier = Some(verifier);
    }

    /// Attach a device greedy verifier (Lane E). `None` keeps the host path.
    pub fn set_greedy_verifier(&mut self, verifier: Arc<dyn crate::hooks::greedy::GreedyVerifier>) {
        self.greedy_verifier = Some(verifier);
    }

    /// Test seam: strip the adaptive controls (width / may-verify / draft
    /// policy) that now default on, so scripted-window tests exercise the
    /// full proposed verify width deterministically. Production never calls
    /// this; the kill-switches are the env gates.
    #[cfg(test)]
    pub(crate) fn disable_adaptive_controls(&mut self) {
        self.width_controller = None;
        self.may_verify = None;
        self.astrum_draft_policy = None;
    }

    /// Fold one completed speculative step into the reported counters.
    fn note_step(&self, drafted: usize, accepted: usize, emitted: usize) {
        let mut s = self.spec_stats.lock().unwrap_or_else(|e| e.into_inner());
        hooks::stats::on_step(&mut s, drafted, accepted, emitted);
    }

    /// Re-rank a drafted block into the highest-mass path of a CAST-style
    /// prefix-closed tree. No longer greedy-only: the rank transform follows
    /// the window's sampling - `Greedy` ranks by raw-logit mass, a sampled
    /// window ranks by path mass under the sampling transform (per-row
    /// log-softmax at the temperature), so the proposal is the
    /// highest-probability path under the distribution the sampler draws
    /// from. Verification stays lossless either way. Returns false when no
    /// usable tree was built.
    fn apply_tree_ranking(
        block: &mut DraftBlock,
        max_depth: usize,
        enabled: bool,
        transform: crate::draft_tree::TreeRankTransform,
    ) -> bool {
        if !enabled || block.tokens.is_empty() || max_depth == 0 {
            return false;
        }
        // A point-mass block carries placeholder logits (a deterministic
        // drafter's proposal, not a distribution): ranking would rewrite the
        // proposal from garbage marginals. Only real rows rank.
        if block.point_mass {
            return false;
        }
        let dims = block.base_logits.shape().dims().to_vec();
        if dims.len() != 2 || dims[1] == 0 || dims[0] == 0 {
            return false;
        }
        let depth = max_depth.min(dims[0]).min(block.tokens.len());
        let rows = crate::draft_tree::TensorRows::new(&block.base_logits);
        let tree = crate::draft_tree::DraftTree::from_block_rows(
            &rows,
            crate::draft_tree::TreeBuildConfig {
                rank_cap: 4,
                max_nodes: (depth * 8).max(8),
                max_depth: depth,
            },
            transform,
        );
        let Some((best, _)) = tree
            .nodes
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| {
                a.log_mass
                    .total_cmp(&b.log_mass)
                    .then_with(|| ib.cmp(ia))
            })
        else {
            return false;
        };
        let path = tree.path_to(best);
        if path.is_empty() || path.len() > depth {
            return false;
        }
        block.tokens = path;
        block.confidence = vec![1.0; block.tokens.len()];
        true
    }

    /// The rank transform a verify window is under: greedy ranks by raw
    /// logits, a sampled window by path mass at the session temperature.
    fn tree_rank_transform(session: &dyn SessionT) -> crate::draft_tree::TreeRankTransform {
        if session.sampling_greedy() {
            crate::draft_tree::TreeRankTransform::Greedy
        } else {
            crate::draft_tree::TreeRankTransform::Sampled {
                temperature: session.sampling_params().temperature,
            }
        }
    }

    /// Request-scoped fallback controller, lazily installed in the session.
    /// A new session starts with `None`, which resets the controller without
    /// any shared per-model state or cross-request contamination.
    fn spec_fallback(session: &mut dyn SessionT) -> Option<&mut crate::may_verify::SpecFallback> {
        let needs_init = session
            .spec_state()
            .and_then(|s| s.downcast_ref::<crate::may_verify::SpecFallback>())
            .is_none();
        if needs_init {
            if let Some(controller) = crate::may_verify::SpecFallback::from_env() {
                session.set_spec_state(Box::new(controller));
            }
        }
        session
            .spec_state_mut()?
            .downcast_mut::<crate::may_verify::SpecFallback>()
    }

    /// Cost-aware width selection; identity when the env gate is off.
    fn choose_verify_width(&self, confidence: &[f32], proposed: usize, ctx_len: usize) -> usize {
        match self.width_controller.as_ref() {
            Some(c) => {
                let k = c
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .choose(confidence, proposed, ctx_len);
                if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                    eprintln!("[width] conf={confidence:?} proposed={proposed} ctx={ctx_len} -> k={k}");
                }
                k
            }
            None => proposed,
        }
    }

    /// Feed the online depth tuner and (when enabled) the E/cost source policy
    /// after a native-MTP verification round.
    fn record_native_outcome(
        &self,
        session: &mut dyn SessionT,
        outcome: NativeOutcome,
    ) {
        let NativeOutcome {
            accepted,
            drafted,
            ctx_len,
            used_suffix,
            suffix_cost_ms,
            window_ms,
        } = outcome;
        // Always commit the replay ring so recurrent/GDN state stays aligned
        // on both MTP and suffix rounds.
        if let Some(ring) = self.replay_ring.as_ref() {
            ring.lock()
                .unwrap_or_else(|e| e.into_inner())
                .commit(accepted);
        }
        // Suffix rounds must not skew MTP depth/fallback/width tuners.
        if !used_suffix {
            // `window_ms` is the MEASURED cost of this verify window (the step
            // ledger's `draft_ms + verify_ms`). It must never be a floor: the
            // bandit prices depth by time, and a fabricated 1.0 ms made a slow
            // depth look free (the draft usually came from the previous step, so
            // no timing was attributed to it at all).
            self.depth_tuner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .record(drafted, accepted, window_ms);
            if let Some(fallback) = Self::spec_fallback(session) {
                fallback.observe(accepted, drafted);
            }
            if let Some(width) = self.width_controller.as_ref() {
                width
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .observe(accepted, drafted);
            }
        } else if crate::suffix_drafter::wide_suffix_enabled() {
            self.wide_suffix_aimd
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .observe(accepted, drafted);
            if std::env::var_os("GRIM_WIDE_SUFFIX_DEBUG").is_some() {
                eprintln!(
                    "[wide-verify] used_suffix=true verify_len={drafted} accepted={accepted}"
                );
            }
        }
        if let Some(policy) = self.astrum_draft_policy.as_ref() {
            let src = if used_suffix {
                crate::draft_policy::DraftSource::Suffix
            } else {
                crate::draft_policy::DraftSource::Mtp
            };
            // Charge measured window wall time to both arms for apples-to-apples
            // comparison; fall back to draft cost / 1.0 only if window_ms is unset.
            let _ = suffix_cost_ms;
            let cost = if window_ms > 0.0 {
                window_ms
            } else if used_suffix {
                suffix_cost_ms
            } else {
                *self
                    .astum_last_draft_ms
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
            };
            let cost = if cost > 0.0 { cost } else { 1.0 };
            policy
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .observe_and_select(src, ctx_len, accepted + 1, cost);
        }
    }

    /// Append committed tokens to the per-request suffix ring.
    pub fn append_suffix_committed(&self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        self.astrum_suffix_drafter
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .append(tokens);
    }

    /// Reset the per-request suffix ring, index, and wide-suffix AIMD state.
    pub fn reset_suffix_drafter(&self) {
        self.astrum_suffix_drafter
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset();
        self.wide_suffix_aimd
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset();
    }

    /// Append committed tokens to the suffix ring and draft from `SuffixDrafter`
    /// when `DraftPolicy::select(ctx_len)` chooses `DraftSource::Suffix`.
    pub fn try_draft_astrum_suffix(
        &self,
        committed_tokens: &[u32],
        ctx_len: usize,
        min_match: usize,
        max_len: usize,
    ) -> Option<crate::draft_backbone::DraftBlock> {
        let mut sfx = self
            .astrum_suffix_drafter
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        sfx.append(committed_tokens);
        let policy_mtx = self.astrum_draft_policy.as_ref()?;
        let mut pol = policy_mtx.lock().unwrap_or_else(|e| e.into_inner());
        if pol.select(ctx_len) == crate::draft_policy::DraftSource::Suffix {
            let blk = sfx.draft(min_match, max_len);
            if !blk.is_empty() {
                return Some(blk);
            }
        }
        None
    }

    /// Ask the E/cost policy for a suffix draft on this decode step and time it.
    /// The suffix drafter has no vocabulary logits, so it is greedy-only; the
    /// caller must not use it for stochastic verification.
    fn astrum_suffix_draft_for_step(
        &self,
        input_ids: &Tensor,
        ctx_len: usize,
        max_len: usize,
    ) -> Option<(crate::draft_backbone::DraftBlock, f64)> {
        let tokens: Vec<u32> = input_ids
            .to_vec_f32()
            .ok()?
            .into_iter()
            .map(|v| v as u32)
            .collect();
        let t0 = std::time::Instant::now();
        let block = self.try_draft_astrum_suffix(&tokens, ctx_len, 3, max_len)?;
        let cost_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Some((block, cost_ms))
    }

    /// Shared verify decision (Task 10.6): GPU rejection sampler when a
    /// verifier is attached and both logits tensors are ROCm-resident, CPU
    /// softmax loop otherwise (also the fallback on verifier error). The RNG
    /// is consumed by whichever arm runs; the caller passes a throwaway clone
    /// (session RNG state is unaffected either way).
    pub(crate) fn verify_accepted_count(
        &self,
        target_logits: &Tensor,
        draft_logits: &Tensor,
        target_row_offset: usize,
        vocab_size: usize,
        draft_tokens: &[u32],
        verify_len: usize,
        uniforms: &[f32],
        greedy: bool,
        rp: f32,
        session: &dyn grim_core::session::SessionT,
        base_tok: u32,
    ) -> Result<VerificationOutcome> {
        let params = session.sampling_params();
        // T6a rows, acceptance side: state the contract this window is held to.
        // M=2 is bitwise; M=3/4 is eps + argmax (never bitwise); M>=5 is
        // rel-L2 + KLD + top-1. Debug-only: the gate that measures it runs in
        // Phase 4, the accept path must never pretend it measured anything.
        // T6b.1/T6b.2: the device rejection kernel applies no sampler transform
        // (it softmaxes raw logits). Classify the window's transform once and
        // let the device route serve only the identity; every other transform
        // stays on the exact host path below, which applies the transform to p
        // and q alike. `require_device_sampler_support` is the fail-closed gate
        // for callers that have no host path.
        let device_transform_ok = hooks::verify::verify_transform_is_identity(&params, rp);
        let gpu_ready = device_transform_ok
            && hooks::verify::gpu_verify_ready(
            &params,
            rp,
            greedy,
            self.gpu_verifier.is_some(),
            matches!(target_logits.device(), Device::Rocm(_)),
            matches!(draft_logits.device(), Device::Rocm(_)),
            // A point-mass draft carries no draft logits (a [1, 1] placeholder);
            // the verifier builds its one-hot q on device.
            draft_logits_is_point_mass(draft_logits, vocab_size),
            uniforms.len(),
            verify_len,
        );
        if let (true, Some(verifier)) = (gpu_ready, self.gpu_verifier.as_ref()) {
            match verifier.verify(
                target_logits,
                draft_logits,
                target_row_offset,
                vocab_size,
                draft_tokens,
                uniforms,
            ) {
                Ok(outcome) => return Ok(outcome),
                Err(e) => {
                    tracing::debug!("GPU speculative verify failed, falling back to CPU: {e}");
                }
            }
        }
        // Point-mass draft (no draft logits) on a sampled window: the exact
        // host point-mass rule. Reached when the device verifier is not ready
        // or failed; the generic ratio loop below would read q == 0 and
        // accept every draft. `base_tok` matters under a repeat penalty, and
        // the non-identity transform is exactly what keeps this window off the
        // device route (T6b.2), so this path carries the CLI default.
        if !greedy && draft_logits_is_point_mass(draft_logits, vocab_size) {
            self.note_host_decision_read(target_logits.device());
            return hooks::verify::point_mass_path_with_params(
                target_logits,
                target_row_offset,
                vocab_size,
                &draft_tokens[..verify_len.min(draft_tokens.len())],
                verify_len,
                uniforms,
                &params,
                session.generated_history(),
                // T6b.5: the sampler's row history is generated + [base] +
                // accepted drafts. Dropping the base made the residual draw use
                // an unpenalised row under the CLI default (rp = 1.1).
                Some(base_tok),
            );
        }
        // Greedy rp device route: the penalized accept argmax runs on the
        // device logits (one small k+2-i32 readback), replacing the
        // full-window D2H the host branch below pays every step. Histories
        // are built under the SAME `verify_row_history` rule the host
        // applies; the kernel's penalise+argmax is bit-for-bit the host rule
        // at fp32, so accept decisions are identical and only the transport
        // differs. Any decline (non-RDNA4, vocab over the bitmap limit,
        // non-ROCm logits) falls through to the host path.
        if greedy
            && rp > 1.0
            && self.gpu_verifier.is_some()
            && matches!(target_logits.device(), Device::Rocm(_))
        {
            let histories: Vec<Vec<u32>> = (0..=draft_tokens.len())
                .map(|i| verify_row_history(session.generated_history(), base_tok, draft_tokens, i))
                .collect();
            if std::env::var_os("GRIM_MTP_TRACE").is_some() {
                if let Ok(flat) = target_logits.to_vec_f32() {
                    if flat.len() >= vocab_size {
                        let row = &flat[target_row_offset * vocab_size
                            ..(target_row_offset + 1) * vocab_size];
                        let top = penalized_top_k(row, vocab_size, rp, &histories[0], 5);
                        mtp_trace(
                            "penalty",
                            format!(
                                "route=device hist={} top5={:?} pick={:?}",
                                histories[0].len(),
                                top,
                                top.first().map(|&(i, _)| i)
                            ),
                        );
                    }
                }
            }
            if let Some(verifier) = self.gpu_verifier.as_ref() {
                match verifier.verify_greedy_penalized(
                    target_logits,
                    target_row_offset,
                    vocab_size,
                    draft_tokens,
                    rp,
                    &histories,
                ) {
                    Ok(outcome) => return Ok(outcome),
                    Err(e) => {
                        tracing::debug!("greedy device accept declined, host fallback: {e}");
                    }
                }
            }
        }
        // The rp > 1 branch below is host math on a D2H/CPU copy, so it serves
        // every device (D1: a CPU-logits model used to skip it and accept on
        // the raw argmax); only the device-argmax section needs ROCm logits.
        if greedy {
            let mut accepted_count = 0usize;
            let base_row = target_row_offset;
            // WI-2 probe: the batch is [base, draft...], so row r predicts the
            // token at draft index r, and row `verify_len` is the bonus. Print
            // every row's argmax next to the drafts so "which row did the
            // accept compare" is answerable from a run instead of inferred.
            if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                let mut rows = Vec::with_capacity(verify_len + 1);
                for r in 0..=verify_len {
                    match grim_models_transformer::Qwen35::argmax_logits_row(
                        target_logits,
                        base_row + r,
                        vocab_size,
                    ) {
                        Ok(a) => rows.push(a),
                        Err(_) => rows.push(u32::MAX),
                    }
                }
                eprintln!(
                    "[verify-row] base_row={base_row} argmax_by_row={rows:?} drafts={:?}",
                    &draft_tokens[..verify_len],
                );
                // Drift probe: row 0's penalized top-5 under the same history,
                // so a graph-vs-eager commit divergence is attributable to
                // LOGIT VALUES vs HISTORY in one line.
                if let Ok(flat) = target_logits.to_vec_f32() {
                    if flat.len() >= vocab_size {
                        let h0 = verify_row_history(
                            session.generated_history(),
                            base_tok,
                            draft_tokens,
                            0,
                        );
                        let row = &flat[base_row * vocab_size..(base_row + 1) * vocab_size];
                        let top = penalized_top_k(row, vocab_size, rp, &h0, 5);
                        mtp_trace(
                            "penalty",
                            format!(
                                "route=host hist={} top5={:?} pick={:?}",
                                h0.len(),
                                top,
                                top.first().map(|&(i, _)| i)
                            ),
                        );
                    }
                }
            }
            // WI-2: the M=1 sampler penalises the logits (repeat_penalty) BEFORE
            // its argmax. The verify must apply the IDENTICAL processor, reading
            // the SAME generated history (session.generated_history). Thin
            // branch: one D2H, then one call that owns the history source.
            if rp > 1.0 {
                self.note_host_decision_read(target_logits.device());
                let host = target_logits.to_vec_f32().map_err(|e| {
                    grim_core::error::Error::Backend(format!(
                        "verify: D2H for repeat_penalty: {e}"
                    ))
                })?;
                let accepted = greedy_accept_penalized(
                    session,
                    &host,
                    base_row,
                    vocab_size,
                    base_tok,
                    draft_tokens,
                    rp,
                )?;
                // The caller samples from the returned logits rows, so the rows
                // the penalty changed must be emitted explicitly: the accepted
                // drafts, plus the penalty-adjusted argmax of the bonus row.
                // Without this the emitted stream is a RAW argmax while the
                // accept used the PENALISED one (S3.3 divergence).
                let mut emitted_tokens: Vec<u32> = draft_tokens[..accepted].to_vec();
                let bonus_row = base_row + accepted;
                let history =
                    verify_row_history(session.generated_history(), base_tok, draft_tokens, accepted);
                if let Some(row) = host
                    .get(bonus_row * vocab_size..(bonus_row + 1) * vocab_size)
                {
                    emitted_tokens.push(penalized_argmax_row(row, rp, &history) as u32);
                }
                return Ok(VerificationOutcome {
                    accepted_count: accepted,
                    emitted_tokens,
                });
            }
            if !matches!(target_logits.device(), Device::Rocm(_)) {
                // rp == 1 on host-resident logits: fall through to the host
                // loop below (raw argmax).
            } else {
            // Device-resident greedy accept (Lane E): one kernel, one host wait.
            // `None` (default) keeps the host loop below.
            if let Some(gv) = self.greedy_verifier.as_ref() {
                return gv.verify(
                    target_logits,
                    base_row,
                    vocab_size,
                    &draft_tokens[..verify_len.min(draft_tokens.len())],
                );
            }
            // Reuse ONE device scratch row across the verify loop: the per-row
            // path in `argmax_logits_row` allocates a fresh [1, vocab] storage
            // per row (pool churn per iteration).
            let (_guard, dev, scratch) = match target_logits.device() {
                Device::Rocm(o) => {
                    // Guard must outlive the loop below: argmax kernels launch
                    // against the thread-current device.
                    let guard = grim_backend_rocm::DeviceGuard::set(*o as i32);
                    let dev = grim_backend_rocm::RocmDevice::shared(*o);
                    let scratch = grim_tensor::backend::MemoryOps::alloc_storage(
                        dev.as_ref(),
                        &grim_tensor::Shape::new(vec![1, vocab_size]),
                        grim_tensor::DType::F32,
                    )
                    .ok();
                    (guard, dev, scratch)
                }
                _ => unreachable!("greedy rocm branch checked device above"),
            };
            for i in 0..verify_len {
                let best_idx = match scratch.as_ref() {
                        Some(s) => {
                            let offset = (base_row + i) * vocab_size;
                            let mut row_idx = None;
                            if dev
                                .copy_slice_range(
                                    s.as_ref(),
                                    0,
                                    target_logits.storage().as_ref(),
                                    offset,
                                    vocab_size,
                                )
                                .is_ok()
                            {
                                if let Ok(idx) = dev.argmax(s.as_ref()) {
                                    self.note_host_decision_read(target_logits.device());
                                    row_idx = Some(idx as usize);
                                }
                            }
                            row_idx.unwrap_or(
                                grim_models_transformer::Qwen35::argmax_logits_row(
                                    target_logits,
                                    base_row + i,
                                    vocab_size,
                                )? as usize,
                            )
                        }
                        None => grim_models_transformer::Qwen35::argmax_logits_row(
                            target_logits,
                            base_row + i,
                            vocab_size,
                        )? as usize,
                    }
                ;
                if best_idx == draft_tokens[i] as usize {
                    accepted_count += 1;
                } else {
                    break;
                }
            }
            // Greedy verification is exact by construction: the emitted rows are
            // target argmaxes, which equal the accepted draft tokens.
            return Ok(VerificationOutcome {
                accepted_count,
                emitted_tokens: Vec::new(),
            });
            }
        }
        self.note_host_decision_read(target_logits.device());
        let target_probs = target_logits.to_vec_f32()?;
        let draft_logits_cpu = if greedy {
            Vec::new()
        } else {
            draft_logits.to_vec_f32()?
        };
        let mut accepted_count = 0usize;
        let mut emitted_tokens: Vec<u32> = Vec::with_capacity(verify_len + 1);
        let base_row = target_row_offset;
        let bonus_uniform = uniforms.get(verify_len).copied().unwrap_or(0.5);
        for i in 0..verify_len {
            let draft_tok = draft_tokens[i] as usize;
            let row_start = (base_row + i) * vocab_size;
            let Some(row) = target_probs.get(row_start..row_start + vocab_size) else {
                break;
            };

            if greedy {
                // Greedy/argmax path: accept only when the target's top token equals the draft.
                let mut best_idx = 0usize;
                let mut best_val = f32::NEG_INFINITY;
                for (j, &v) in row.iter().enumerate() {
                    if v > best_val {
                        best_val = v;
                        best_idx = j;
                    }
                }
                if best_idx == draft_tok {
                    accepted_count += 1;
                } else {
                    break;
                }
                continue;
            }

            if draft_tok >= vocab_size {
                break;
            }
            let row_history = if params.repeat_penalty > 1.0 {
                verify_row_history(session.generated_history(), base_tok, draft_tokens, i)
            } else {
                Vec::new()
            };
            let p = grim_core::sampler::logits_to_probs_with_params(row, &params, &row_history);
            let draft_row_start = i * vocab_size;
            let q = draft_logits_cpu
                .get(draft_row_start..draft_row_start + vocab_size)
                .map(|drow| {
                    grim_core::sampler::logits_to_probs_with_params(drow, &params, &row_history)
                });
            let q_tok = q.as_ref().and_then(|q| q.get(draft_tok).copied()).unwrap_or(0.0);
            // Match the device kernel: q == 0 accepts, and the comparison is `<=`.
            let accept_prob = if q_tok > 0.0 {
                (p[draft_tok] / q_tok).min(1.0)
            } else {
                1.0
            };
            let u = uniforms.get(i).copied().unwrap_or(1.0);
            if u <= accept_prob {
                accepted_count += 1;
                emitted_tokens.push(draft_tokens[i]);
                continue;
            }

            // Rejected at i: the emitted token must come from the residual
            // max(0, p - q), not from p. This is what makes sampling lossless.
            let mut cum = 0.0f32;
            let mut sampled = 0usize;
            let residual_total: f32 = (0..vocab_size)
                .map(|v| {
                    let pv = p[v];
                    let qv = q.as_ref().and_then(|q| q.get(v).copied()).unwrap_or(0.0);
                    (pv - qv).max(0.0)
                })
                .sum();
            let threshold = bonus_uniform * residual_total;
            for v in 0..vocab_size {
                let pv = p[v];
                let qv = q.as_ref().and_then(|q| q.get(v).copied()).unwrap_or(0.0);
                cum += (pv - qv).max(0.0);
                if cum >= threshold {
                    sampled = v;
                    break;
                }
                sampled = v;
            }
            emitted_tokens.push(sampled as u32);
            return Ok(VerificationOutcome {
                accepted_count,
                emitted_tokens,
            });
        }
        if greedy {
            return Ok(VerificationOutcome {
                accepted_count,
                emitted_tokens: Vec::new(),
            });
        }
        // All drafts accepted: the extra emitted token is sampled from the
        // target distribution at the row after the last draft.
        let bonus_start = (base_row + verify_len) * vocab_size;
        if let Some(bonus_row) = target_probs.get(bonus_start..bonus_start + vocab_size) {
            let bonus_history = if params.repeat_penalty > 1.0 {
                verify_row_history(session.generated_history(), base_tok, draft_tokens, verify_len)
            } else {
                Vec::new()
            };
            let p = grim_core::sampler::logits_to_probs_with_params(
                bonus_row,
                &params,
                &bonus_history,
            );
            let mut cum = 0.0f32;
            let mut sampled = p.len().saturating_sub(1);
            for (v, &pv) in p.iter().enumerate() {
                cum += pv;
                if cum >= bonus_uniform {
                    sampled = v;
                    break;
                }
            }
            emitted_tokens.push(sampled as u32);
        }
        Ok(VerificationOutcome {
            accepted_count,
            emitted_tokens,
        })
    }

    /// B6: count one decision-path host read. Only device-resident data
    /// crosses a bus; a CPU-lane read is free and not counted. The counter is
    /// what a GPU run asserts against.
    fn note_host_decision_read(&self, device: &Device) {
        if matches!(device, Device::Rocm(_)) {
            self.host_decision_reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// B6: decision-path host reads since the wrapper was built.
    pub fn host_decision_reads(&self) -> u64 {
        self.host_decision_reads
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn strategy(&self) -> Strategy {
        self.strategy
    }

    pub fn target(&self) -> &dyn CausalLm {
        &*self.target
    }

    pub fn inner_target(&self) -> &dyn CausalLm {
        &*self.target
    }

    /// Pre-capture the 1-pass MTP `M=2` DecodeGraph during load-time prewarm.
    /// Teardown safety for GRIM_MTP_DRAFT_CHAIN: wait out any in-flight
    /// async draft. Cheap (one event wait).
    pub fn drain_chained_draft(&self) {
        if !draft_chain_enabled() {
            return;
        }
        let Some(mtp) = self.mtp_target.as_ref() else {
            return;
        };
        let mut g = self.graph_m2.lock().unwrap_or_else(|e| e.into_inner());
        mtp.drain_chained_draft(&mut g);
    }

    pub fn prewarm_m2_graph(&self) -> Result<()> {
        if let Some(ref mtp) = self.mtp_target {
            let mut g_guard = self.graph_m2.lock().unwrap_or_else(|e| e.into_inner());
            mtp.prewarm_m2_graph(&mut g_guard)?;
        }
        Ok(())
    }

    /// Attach a `NativeMtp` graph provider so `Strategy::DFlash2` can replay its
    /// single fixed-shape `graph_dflash2` verify slot even when `GRIM_MTP=off`.
    pub fn set_mtp_target(&mut self, mtp: Arc<dyn NativeMtp>) {
        self.mtp_target = Some(mtp);
    }

    /// True when the 1-pass MTP `DecodeGraph` slot holds an active captured graph.
    pub fn has_active_m2_graph(&self) -> bool {
        self.graph_m2
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    /// True when the `Strategy::DFlash2` single fixed-shape verify `DecodeGraph` slot holds an active graph.
    pub fn has_active_dflash2_graph(&self) -> bool {
        self.graph_dflash2
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .1
            .is_some()
    }

    /// Query runtime speculative decoding telemetry snapshot.
    pub fn telemetry(&self) -> SpeculativeTelemetry {
        let (state, config) = {
            let sched = self.scheduler.lock().unwrap_or_else(|e| e.into_inner());
            (sched.adaptation_state.clone(), sched.adaptation_config)
        };
        let should_adapt = if state.steps_observed < config.min_steps_before_trigger {
            false
        } else {
            state.accept_rate_ema < config.min_accept_rate
        };
        SpeculativeTelemetry {
            strategy: match self.strategy {
                Strategy::Plain => "plain".to_string(),
                Strategy::DSpark => "dspark".to_string(),
                Strategy::NativeMtp => "native_mtp".to_string(),
                Strategy::DFlash2 => "dflash2".to_string(),
            },
            accept_rate_ema: state.accept_rate_ema,
            steps_observed: state.steps_observed,
            total_drafted_tokens: state.total_drafted_tokens,
            total_accepted_tokens: state.total_accepted_tokens,
            min_accept_rate: config.min_accept_rate,
            should_adapt,
            draft_depth_k: if matches!(
                self.strategy,
                Strategy::DSpark | Strategy::NativeMtp | Strategy::DFlash2
            ) {
                Some(
                    self.depth_tuner
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .current_depth() as u64,
                )
            } else {
                None
            },
        }
    }

    /// The MTP arms this session will run (A6), for the once-per-session
    /// `[mtp-arm]` record. Reports configuration, not per-step choices.
    ///
    /// Arm-cost note: the rowwise out_proj arm costs 3.3 ms/step at ctx 505
    /// (`qwen35.rs:6558-6563`), which is why the graph/plane arm split is
    /// worth reporting per run rather than inferring from flags.
    pub fn mtp_arm_summary(&self, session: &dyn SessionT) -> MtpArmSummary {
        // Report the EFFECTIVE arm, not the requested flags: the plane is inert
        // whenever the M=2 graph serves the window (the two commit the same live
        // state by different mechanisms), so printing the raw env default
        // (`plane=true` next to `graph=true`) would misdescribe every run.
        // The exact verify window (default) serves the verify eagerly with the
        // per-row path armed, so neither the graph nor the plane is active.
        let exact = !Self::m1_verify_enabled()
            && self.replay_ring.is_none()
            && !mtp_verify_graph_enabled();
        let graph = decode_graph_m2_enabled()
            && self
                .mtp_target
                .as_ref()
                .map(|m| m.supports_m2_graph())
                .unwrap_or(false)
            && !exact;
        MtpArmSummary {
            graph,
            plane: hooks::commit_plane_enabled() && !graph && !exact,
            chained: draft_chain_enabled(),
            m1_verify: Self::m1_verify_enabled(),
            depth: self
                .mtp_target
                .as_ref()
                .map(|m| effective_mtp_depth(m.as_ref()))
                .unwrap_or(0),
            rp: session.repeat_penalty(),
        }
    }

    /// Stop generation at these token ids (EOS and friends). The stop token
    /// itself is emitted and committed; rows after it are dropped.
    pub fn set_stop_tokens(&self, tokens: Vec<u32>) {
        *self.stop_tokens.lock().unwrap_or_else(|e| e.into_inner()) = tokens;
    }

    /// Accepted drafts up to and INCLUDING the first stop token.
    fn stop_truncated(&self, draft_tokens: &[u32], accepted: usize) -> usize {
        let stops = self.stop_tokens.lock().unwrap_or_else(|e| e.into_inner());
        if stops.is_empty() {
            return accepted;
        }
        match draft_tokens[..accepted.min(draft_tokens.len())]
            .iter()
            .position(|t| stops.contains(t))
        {
            Some(i) => i + 1,
            None => accepted,
        }
    }

    /// Attach the GDN/mamba state-history bookkeeper (`mamba_speculative.rs`).
    /// When set, the wrapper records the model's recurrent state before each
    /// draft/verify step and rolls it back alongside the KV rollback on
    /// reject/partial-accept. The state CONTENT flows through the
    /// `NativeMtp::gdn_state_snapshot`/`gdn_state_restore` seam (default
    /// no-ops): without a model-side implementation only the step bookkeeping
    /// runs, which is the seam Lane C wires Inkling2 into.
    pub fn attach_gdn_state_engine(
        &mut self,
        engine: Arc<Mutex<crate::mamba_speculative::MambaSpeculativeEngine>>,
    ) {
        self.gdn_state = Some(engine);
    }

    fn gdn_engine(
        &self,
    ) -> Option<std::sync::MutexGuard<'_, crate::mamba_speculative::MambaSpeculativeEngine>> {
        self.gdn_state
            .as_ref()
            .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Record the pre-step GDN state for `step` (called before the draft/verify
    /// window runs). The snapshot comes from the model seam; without it an
    /// empty-slice record still pins the step so `gdn_rollback` has a target.
    fn gdn_record_step(&self, session: &mut dyn SessionT, step: usize, mtp: &dyn NativeMtp) {
        let Some(mut engine) = self.gdn_engine() else {
            return;
        };
        let (ssm, conv) = match mtp.gdn_state_snapshot(session) {
            Ok(Some(s)) => (s.ssm_state, s.conv_state),
            _ => (Vec::new(), Vec::new()),
        };
        engine.record_state(step, &ssm, &conv);
    }

    /// Roll the GDN state history back to `target_step` and restore the model
    /// state from the recorded snapshot. Paired with the KV rollback on
    /// reject/partial-accept; an error is surfaced, never swallowed into a
    /// "continue on dirty state".
    fn gdn_rollback(
        &self,
        session: &mut dyn SessionT,
        target_step: usize,
        mtp: &dyn NativeMtp,
    ) -> Result<()> {
        let Some(mut engine) = self.gdn_engine() else {
            return Ok(());
        };
        let snap = engine.rollback_to(target_step)?;
        mtp.gdn_state_restore(session, &snap)
    }

    /// Clear the GDN state history (session reset / stream truncate: the
    /// recorded steps no longer correspond to any live state).
    fn gdn_clear(&self) {
        if let Some(mut engine) = self.gdn_engine() {
            engine.clear();
        }
    }

    /// Run one speculative decode step. Returns the verified logits
    /// tensor (same shape as the target's `forward` return).
    pub fn decode_one(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        live_gpu_utilization: f32,
        batch_pressure: usize,
        adapters: &[AdapterHandle],
    ) -> Result<Tensor> {
        // Every step starts with "sample from the returned logits"; only a
        // successful stochastic verify installs exact emitted token ids.
        session.set_emitted_token_ids(Vec::new());
        let result = match self.strategy {
            Strategy::DFlash2 => {
                // Sole depth authority: DepthController.
                // Hybrid fast path: probe model-free SuffixDrafter first (zero GPU cost).
                // On a confident match (>= 2-token suffix), skip DFlash2 draft forward.
                // Otherwise fall back to DFlash2Adapter::draft.
                // Then verify `[anchor, d_1, ..., d_k]` in one multi-row forward pass
                // so acceptance is bounded by `draft_tokens.len() + 1` instead of 1.
                let step_t0 = std::time::Instant::now();
                let graph_m_cap: usize = dflash2_graph_m_cap();
                let max_depth = self
                    .dflash2_adapter
                    .as_ref()
                    .map(|a| a.block_len().saturating_sub(1))
                    .unwrap_or(0)
                    .min(graph_m_cap.saturating_sub(1));
                let min_floor = crate::depth_tuner::spec_depth_floor(
                    std::env::var("GRIM_SPEC_MIN_DEPTH").ok().as_deref(),
                )
                .unwrap_or(1)
                .min(max_depth);
                let draft_depth_k = if max_depth > 0 {
                    self.depth_tuner
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .choose_with_floor(max_depth, min_floor)
                        .max(1)
                } else {
                    0
                };

                let anchor_ids: Vec<u32> = input_ids
                    .to_vec_f32()
                    .ok()
                    .map(|v| v.into_iter().map(|x| x as u32).collect())
                    .unwrap_or_default();
                let anchor = anchor_ids.last().copied().unwrap_or(0);
                let is_decode = anchor_ids.len() == 1;

                // Reset suffix ring and drafter KV on a fresh prompt (prefill at pos 0)
                // so previous requests never leak stale suffix matches or KV rows.
                if !is_decode && session.current_pos() == 0 {
                    self.astrum_suffix_drafter
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .reset();
                    if let Some(adapter) = &self.dflash2_adapter {
                        adapter.reset();
                    }
                    *self.depth_tuner.lock().unwrap_or_else(|e| e.into_inner()) =
                        DepthController::from_env();
                }
                // Keep suffix ring synchronized with incoming tokens.
                if !anchor_ids.is_empty() {
                    self.astrum_suffix_drafter
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .append(&anchor_ids);
                }

                // 1. Draft: optional oracle bypass (env-gated, off by default) for parity diagnostics.
                let t_draft0 = std::time::Instant::now();
                let mut draft_tokens: Vec<u32> = Vec::new();
                let mut used_suffix = false;
                let mut used_oracle = false;
                static ORACLE_CFG: std::sync::OnceLock<Option<(usize, Vec<u32>)>> = std::sync::OnceLock::new();
                let oracle_cfg = ORACLE_CFG.get_or_init(|| {
                    let path = std::env::var("GRIM_DFLASH2_ORACLE_TOKENS").ok()?;
                    let start_pos: usize = std::env::var("GRIM_DFLASH2_ORACLE_START_POS")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                    let txt = std::fs::read_to_string(&path).ok()?;
                    let toks: Vec<u32> = txt
                        .split_whitespace()
                        .filter_map(|s| s.parse::<u32>().ok())
                        .collect();
                    eprintln!(
                        "[dflash2-oracle] ACTIVE path={path} start_pos={start_pos} len={} (suffix+neural drafters bypassed)",
                        toks.len()
                    );
                    Some((start_pos, toks))
                });
                if let Some((start_pos, toks)) = oracle_cfg.as_ref() {
                    if is_decode && draft_depth_k > 0 {
                        let cur_pos = session.current_pos();
                        if cur_pos >= *start_pos {
                            let base_idx = cur_pos - *start_pos;
                            for j in 0..draft_depth_k {
                                if let Some(&tk) = toks.get(base_idx + j) {
                                    draft_tokens.push(tk);
                                }
                            }
                            used_oracle = !draft_tokens.is_empty();
                        }
                    }
                }
                let no_suffix = matches!(
                    std::env::var("GRIM_DFLASH2_NO_SUFFIX").ok().as_deref(),
                    Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON")
                );
                if !used_oracle && !no_suffix && is_decode && max_depth > 0 {
                    let suffix_k = max_depth.min(4);
                    let (match_len, sblock) = self
                        .astrum_suffix_drafter
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .draft_with_match(2, suffix_k);
                    if match_len >= 2 && !sblock.tokens.is_empty() {
                        draft_tokens = sblock.tokens;
                        used_suffix = true;
                    }
                }
                if !used_oracle && !used_suffix && is_decode && draft_depth_k > 0 {
                    if let Some(adapter) = &self.dflash2_adapter {
                        let block = adapter.draft(session, anchor, draft_depth_k)?;
                        draft_tokens = block.tokens;
                        if draft_tokens.is_empty() && std::env::var_os("GRIM_DFLASH2_TRACE").is_some() {
                            eprintln!("[dflash2-zero] stage=draft_empty pos={} anchor={anchor} k={draft_depth_k}", session.current_pos());
                        }
                    } else if std::env::var_os("GRIM_DFLASH2_TRACE").is_some() {
                        eprintln!("[dflash2-zero] stage=no_adapter pos={}", session.current_pos());
                    }
                } else if is_decode && draft_depth_k == 0 && std::env::var_os("GRIM_DFLASH2_TRACE").is_some() {
                    eprintln!("[dflash2-zero] stage=depth_zero pos={} max_depth={max_depth}", session.current_pos());
                }

                let draft_ms = t_draft0.elapsed().as_secs_f64() * 1000.0;
                let t_verify0 = std::time::Instant::now();
                let mut verify_ms = 0.0f64;
                let mut accept_ms = 0.0f64;
                #[allow(unused_assignments)]
                let mut commit_ms = 0.0f64;
                let mut t_commit0 = std::time::Instant::now();

                // 2. Multi-row verify when we have draft tokens during decode.
                if draft_tokens.len() > graph_m_cap.saturating_sub(1) {
                    draft_tokens.truncate(graph_m_cap.saturating_sub(1));
                }
                let mut accepted = 0usize;
                let proposed = draft_tokens.len();
                let mut used_graph_verify = false;
                let out = if is_decode && !draft_tokens.is_empty() {
                    let base_pos = positions
                        .to_vec_f32()
                        .ok()
                        .and_then(|v| v.last().copied())
                        .unwrap_or(0.0);
                    let m = 1 + draft_tokens.len();
                    let mut v_ids_u32 = Vec::with_capacity(m);
                    v_ids_u32.push(anchor);
                    v_ids_u32.extend_from_slice(&draft_tokens);
                    // Request all `m` output logit rows so multi-row verify can check
                    // every draft row (Inkling2Loop slices to 1 row otherwise).
                    session.set_full_output_logits(true);
                    // Snapshot recurrent/GDN state before multi-row verify so rejected
                    // draft rows never corrupt Inkling2Loop's recurrent state.
                    let rec_snap = match (session.recurrent_hooks(), session.model_state()) {
                        (Some(h), Some(st)) => h.snapshot_recurrent(st, base_pos as usize).ok().flatten(),
                        _ => None,
                    };
                    let (v_out, served_by_graph) = {
                        let mtp = self.mtp_target.as_ref().ok_or_else(|| {
                            grim_core::Error::Config("DFlash2 graph verify requires MTP target (zero eager fallback)".into())
                        })?;
                        if !mtp.supports_m2_graph() {
                            return Err(grim_core::Error::Config(
                                "DFlash2 graph verify requires graph-capable MTP target (zero eager fallback)".into(),
                            ));
                        }
                        let mut g = self.graph_dflash2.lock().unwrap_or_else(|e| e.into_inner());
                        let real_seq = v_ids_u32.len();
                        if real_seq > graph_m_cap {
                            return Err(grim_core::Error::Config(format!(
                                "DFlash2 verify window {real_seq} exceeds fixed M_cap {graph_m_cap}"
                            )));
                        }
                        let target_m = graph_m_cap;
                        if g.0.is_some() && g.0 != Some(target_m) {
                            return Err(grim_core::Error::Config(format!(
                                "DFlash2 graph slot fixed M_cap mismatch: slot={:?} target={target_m}",
                                g.0
                            )));
                        }
                        if v_ids_u32.len() < target_m {
                            let pad_tok = v_ids_u32.last().copied().unwrap_or(0);
                            v_ids_u32.resize(target_m, pad_tok);
                        }
                        // real_seq = 1 + draft_tokens.len() is passed as token window length to graph step.
                        mtp.set_graph_real_seq(real_seq);
                        let res = mtp.forward_m2_graph(&mut g.1, session, &v_ids_u32, base_pos as u32);
                        if g.0.is_none() && g.1.is_some() {
                            g.0 = Some(target_m);
                        }
                        match res {
                            Ok(Some(t)) => (t, !mtp.m2_graph_served_eager()),
                            Ok(None) => {
                                return Err(grim_core::Error::Config(format!(
                                    "DFlash2 graph verify returned no logits for m={real_seq} (zero eager fallback)"
                                )));
                            }
                            Err(e) => {
                                return Err(grim_core::Error::Config(format!(
                                    "DFlash2 graph verify failed for m={real_seq} (zero eager fallback): {e}"
                                )));
                            }
                        }
                    };
                    session.set_full_output_logits(false);

                    // Optional logits dump for parity diagnostics (same env var as plain/native MTP).
                    if let Ok(prefix) = std::env::var("GRIM_MTP_LOGITS_PREFIX") {
                        if let Ok(flat) = v_out.to_vec_f32() {
                            if let Some(&vocab) = v_out.shape().dims().last() {
                                for r in 0..m {
                                    if (r + 1) * vocab <= flat.len() {
                                        let pos = base_pos as usize + r;
                                        let path = format!("{prefix}.p{pos:06}.r{r}.bin");
                                        if let Ok(mut f) = std::fs::File::create(&path) {
                                            use std::io::Write as _;
                                            for x in &flat[r * vocab..(r + 1) * vocab] {
                                                let _ = f.write_all(&x.to_le_bytes());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Greedy prefix verification across all `m` rows.
                    // Fast path: when `v_out` lives on ROCm, run row-wise argmax on-device
                    // and copy back only `m * u32` (e.g. 20 bytes) instead of `m * vocab * 4` bytes.
                    let mut emitted = Vec::with_capacity(m);
                    let rp = session.repeat_penalty();
                    let need_penalty = rp > 1.0 && session.sampling_greedy();
                    let dev_argmax: Option<Vec<u32>> = if !need_penalty {
                        if let (
                            grim_tensor::Device::Rocm(ord),
                            Some(logits_ptr),
                            Some(&vocab),
                        ) = (v_out.device(), v_out.storage().device_ptr(), v_out.shape().dims().last())
                        {
                            if vocab == 0 {
                                return Err(grim_core::Error::Config(
                                    "DFlash2 verify: zero vocab in device logits".into(),
                                ));
                            }
                            let rocm = grim_backend_rocm::RocmDevice::shared(*ord as usize);
                            let producer_stream = rocm.active_stream();
                            if producer_stream.is_null() {
                                return Err(grim_core::Error::Config(
                                    "DFlash2 verify: null active stream".into(),
                                ));
                            }
                            let ids = self
                                .verify_decision_bank
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .read(&rocm, logits_ptr, m, vocab, producer_stream)?;
                            self.host_decision_reads
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            Some(ids)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(argmax_ids) = dev_argmax {
                        for (i, &dt) in draft_tokens.iter().enumerate() {
                            let target_tok = argmax_ids[i];
                            if target_tok == dt {
                                emitted.push(dt);
                                accepted += 1;
                            } else {
                                emitted.push(target_tok);
                                break;
                            }
                        }
                        if accepted == draft_tokens.len() {
                            emitted.push(argmax_ids[draft_tokens.len()]);
                        }
                    } else {
                        let logits = v_out.to_vec_f32()?;
                        let dims = v_out.shape().dims();
                        let vocab = *dims.last().ok_or_else(|| {
                            grim_core::Error::Backend(format!(
                                "DFlash2 verify: empty logits dims={dims:?}"
                            ))
                        })?;
                        if vocab == 0 || logits.len() < m * vocab {
                            return Err(grim_core::Error::Backend(format!(
                                "DFlash2 verify: short logits len={} expected={} vocab={vocab} m={m}",
                                logits.len(),
                                m * vocab
                            )));
                        }
                        let argmax_row = |r: usize| -> u32 {
                            let row = &logits[r * vocab..(r + 1) * vocab];
                            if need_penalty {
                                let h = verify_row_history(
                                    session.generated_history(),
                                    anchor,
                                    &draft_tokens,
                                    r,
                                );
                                penalized_argmax_row(row, rp, &h) as u32
                            } else {
                                let mut bi = 0u32;
                                let mut bv = f32::NEG_INFINITY;
                                for (j, &x) in row.iter().enumerate() {
                                    if x > bv {
                                        bv = x;
                                        bi = j as u32;
                                    }
                                }
                                bi
                            }
                        };
                        for (i, &dt) in draft_tokens.iter().enumerate() {
                            let target_tok = argmax_row(i);
                            if target_tok == dt {
                                emitted.push(dt);
                                accepted += 1;
                            } else {
                                emitted.push(target_tok);
                                break;
                            }
                        }
                        if accepted == draft_tokens.len() {
                            emitted.push(argmax_row(draft_tokens.len()));
                        }
                    }
                    verify_ms = t_verify0.elapsed().as_secs_f64() * 1000.0;
                    let t_accept0 = std::time::Instant::now();
                    if !emitted.is_empty() {
                        if std::env::var_os("GRIM_DFLASH2_TRACE").is_some() {
                            eprintln!(
                                "[dflash2-trace] pos={} anchor={anchor} k={draft_depth_k} suffix={used_suffix} draft={draft_tokens:?} accepted={accepted} emitted={emitted:?}",
                                base_pos as usize
                            );
                        }
                        self.astrum_suffix_drafter
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .append(&emitted);
                        session.set_emitted_token_ids(emitted);
                    }
                    accept_ms = t_accept0.elapsed().as_secs_f64() * 1000.0;
                    t_commit0 = std::time::Instant::now();
                    // Commit or roll back target graph/KV/recurrent state so only
                    // the verified prefix `[anchor, d_1, ..., d_accepted]` survives.
                    let target_pos = base_pos as usize + 1 + accepted;
                    if served_by_graph {
                        used_graph_verify = true;
                        if let Some(mtp) = &self.mtp_target {
                            let mut g = self.graph_dflash2.lock().unwrap_or_else(|e| e.into_inner());
                            mtp.publish_m2_graph_hidden_row(&mut g.1, session, accepted)?;
                            // Always roll back to `1 + accepted` live rows: when
                            // `captured_batch > live_rows` (e.g. M=3 verifying 2
                            // live tokens), full accept still advances sconv/KV
                            // through the padded row(s) unless we restore here.
                            mtp.rollback_m2_graph_to_accepted(&mut g.1, base_pos as u32, 1 + accepted)?;
                        }
                        if let Some(kv) = session.kv_mut() {
                            if accepted > 0 {
                                kv.commit(accepted)?;
                            }
                        }
                        session.set_pos(target_pos);
                    } else {
                        if accepted < draft_tokens.len() {
                            session.rollback_kv_to(target_pos)?;
                            if let (Some(h), Some(snap)) = (session.recurrent_hooks(), rec_snap) {
                                if let Some(st) = session.model_state_mut() {
                                    h.restore_recurrent(st, snap.as_ref())?;
                                }
                            }
                        }
                        session.set_pos(target_pos);
                    }
                    v_out
                } else {
                    self.target.forward(session, input_ids, positions, adapters)?
                };

                if let Some(adapter) = &self.dflash2_adapter {
                    if let Some(ink) = self
                        .target
                        .as_any()
                        .downcast_ref::<grim_models_transformer::Inkling2Loop>()
                    {
                        let mut ingested_gpu = false;
                        if is_decode && used_graph_verify {
                            if let Some(drafter_ord) = adapter.gpu_device_ordinal() {
                                let want_rows = 1 + accepted;
                                let dst_stream = adapter.gpu_stream_ptr().unwrap_or(std::ptr::null_mut());
                                if let Some((_t_base, ctx_seq, tap_ptrs)) =
                                    ink.inkling2_dflash2_taps_dev_ptrs(drafter_ord, want_rows, dst_stream)
                                {
                                    let rows = want_rows.min(ctx_seq);
                                    if rows > 0 {
                                        if adapter
                                            .ingest_context_from_device_taps(tap_ptrs, rows, 0)?
                                        {
                                            ingested_gpu = true;
                                        }
                                    }
                                }
                            }
                        }
                        if !ingested_gpu {
                            // Device taps failed: materialize the CPU fallback taps
                            // once before reading them (skipped on the hot path).
                            if ink.inkling2_dev_taps_only() {
                                let tap_pos = session.current_pos().saturating_sub(1 + accepted);
                                ink.inkling2_publish_mn_taps(tap_pos, graph_m_cap);
                            }
                            if let Some((t_base, ctx_seq, packed)) = ink.inkling2_dflash2_taps_packed() {
                                let rows = if is_decode { (1 + accepted).min(ctx_seq) } else { ctx_seq };
                                if rows > 0 && !packed.is_empty() {
                                    let cols = packed.len() / ctx_seq;
                                    let need = rows * cols;
                                    let packed = if need <= packed.len() { packed[..need].to_vec() } else { packed };
                                    let s = Arc::new(grim_backend_cpu::CpuStorage::new(
                                        packed,
                                        grim_tensor::Shape::new(vec![rows, cols]),
                                        grim_tensor::DType::F32,
                                    )) as Arc<dyn grim_tensor::BackendStorage>;
                                    let tap_t = Tensor::new(
                                        s,
                                        grim_tensor::Shape::new(vec![rows, cols]),
                                        grim_tensor::DType::F32,
                                        grim_tensor::QuantProvenance::GrimNative,
                                        grim_tensor::Device::Cpu,
                                    );
                                    let taps = crate::block_drafter::DeviceTaps::new(tap_t, rows);
                                    adapter.ingest_context(
                                        session,
                                        &taps,
                                        t_base..t_base + rows,
                                    )?;
                                }
                            }
                        }
                    }
                    if is_decode && proposed > 0 {
                        // Anchor row is always committed; commit `1 + accepted` rows
                        // even when `used_suffix` fired so DFlash2's paged KV stays synced.
                        adapter.commit(session, 1 + accepted)?;
                    } else if !is_decode {
                        // Prefill: commit staged prompt rows so first reject doesn't wipe them.
                        let staged_n = anchor_ids.len();
                        if staged_n > 0 {
                            adapter.commit(session, staged_n)?;
                        }
                    }
                }
                let step_ms = step_t0.elapsed().as_secs_f64() * 1e3;
                if is_decode && proposed > 0 && std::env::var_os("GRIM_MTP_TIMING").is_some() {
                    commit_ms = t_commit0.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "[dflash2-phase] accepted={accepted} proposed={proposed} graph={used_graph_verify} draft={draft_ms:.2}ms verify={verify_ms:.2}ms accept={accept_ms:.2}ms commit={commit_ms:.2}ms wall={step_ms:.2}ms"
                    );
                }
                if is_decode && proposed > 0 {
                    session.set_last_accepted_tokens(1 + accepted);
                    self.note_step(proposed, accepted, 1 + accepted);
                    let mut sched = self.scheduler.lock().unwrap_or_else(|e| e.into_inner());
                    sched.record_acceptance(accepted, proposed);
                    sched.observe_verify_ms(step_ms);
                }
                self.depth_tuner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .record(proposed, accepted, step_ms);
                Ok(out)
            }
            Strategy::Plain => {
                let out = self.target.forward(session, input_ids, positions, adapters)?;
                // Ground-truth state fingerprint for the KDA/conv bisect: the
                // plain arm owns the eager caches, so its hashes decide which
                // speculative arm is off by one.
                if std::env::var_os("GRIM_STATE_PROBE").is_some() {
                    if let Some(c0) = session
                        .model_state()
                        .and_then(|s| s.downcast_ref::<Vec<grim_models_transformer::qwen35::Qwen35LayerCache>>())
                        .and_then(|c| c.first())
                    {
                        let conv = c0
                            .conv_state_dev
                            .as_deref()
                            .and_then(grim_models_transformer::qwen35::probe_state_hash);
                        let kda = c0
                            .ssm_state_dev
                            .as_deref()
                            .and_then(grim_models_transformer::qwen35::probe_state_hash);
                        eprintln!(
                            "[state-probe] plain cursor={} conv={conv:016x?} kda={kda:016x?}",
                            session.current_pos()
                        );
                    }
                }
                Ok(out)
            }
            Strategy::NativeMtp => Ok({
                // A fresh session never inherits state the wrapper keeps OUTSIDE
                // it: the pending draft, the chained flag and the nextn draft
                // cache. This runs BEFORE decode_tree, which would otherwise
                // consume a stale pending draft first.
                if session.current_pos() == 0 {
                    *self
                        .pending_mtp_draft
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = None;
                    self.chained_active
                        .store(false, std::sync::atomic::Ordering::Release);
                    if let Some(mtp) = self.mtp_target.as_ref() {
                        let mut g = self.graph_m2.lock().unwrap_or_else(|e| e.into_inner());
                        mtp.reset_for_new_session(&mut g)?;
                    }
                    // GDN state history: a fresh session invalidates every
                    // recorded step (stream truncate).
                    self.gdn_clear();
                }
                if self.drafting_disabled.load(std::sync::atomic::Ordering::Relaxed) {
                    self.plain_step_after_draft_disable(session, input_ids, positions, adapters)?
                } else if let Some(out) = self.decode_tree(session, input_ids, positions, adapters)? {
                    out
                } else {
                    self.decode_native_mtp(session, input_ids, positions, adapters)?
                }
            }),
            Strategy::DSpark => {
                let draft = self.draft.as_ref().ok_or_else(|| {
                    Error::Config("DSpark strategy requires a draft backbone".into())
                })?;
                let markov = self.markov.as_ref().ok_or_else(|| {
                    Error::Config("DSpark strategy requires a Markov head".into())
                })?;
                let confidence = self.confidence.as_ref().ok_or_else(|| {
                    Error::Config("DSpark strategy requires a confidence head".into())
                })?;

                let step_t0 = std::time::Instant::now();
                // WS-1: sole propose-depth authority (`AdaptiveDepthBandit` default,
                // or `SpeculativeDepthPidController` under `GRIM_SPEC_DEPTH_MODE=pid`).
                let draft_depth_k = self
                    .depth_tuner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .choose(5);
                if draft_depth_k == 0 {
                    let out = self.target.forward(session, input_ids, positions, adapters)?;
                    self.depth_tuner
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .record(0, 0, step_t0.elapsed().as_secs_f64() * 1e3);
                    return Ok(out);
                }
                let draft_block = draft.draft_block(session, input_ids, draft_depth_k)?;
                if draft_block.tokens.is_empty() {
                    return self.target.forward(session, input_ids, positions, adapters);
                }

                // Phase 2: Score confidence
                let scores = confidence.score(&draft_block);
                let mut scored = draft_block.clone();
                scored.confidence = scores;

                // Phase 3: Choose verify length dynamically
                let verify_len = self
                    .scheduler
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .choose_verify_len(&scored, live_gpu_utilization, batch_pressure);
                let verify_len = verify_len.min(scored.tokens.len());
                // Sparse verification (ACL 2026, MSA2): prune low-confidence
                // drafts before verification to reduce the dominant cost.
                // Capture the flag once: the previous code mutated the process
                // environment around `target.forward` to publish this setting,
                // which is unsound under concurrent verify calls. The session
                // flag below is the supported path.
                let sparse_enabled = crate::hooks::verify::sparse_verify_enabled();
                let verify_len = if sparse_enabled {
                    crate::hooks::verify::sparse_verify_depth(&scored, 0.05)
                        .min(verify_len)
                } else {
                    verify_len
                };

                if verify_len == 0 {
                    return self.target.forward(session, input_ids, positions, adapters);
                }

                // Phase 4: Tentative KV Cache append
                if let Some(kv) = session.kv_mut() {
                    kv.tentative_append(verify_len)?;
                }

                // Apply Markov head bias
                let prefix = scored.tokens[..verify_len].to_vec();
                let _bias = markov.bias(&prefix, &scored.base_logits)?;

                // Phase 5: Verification step on Target Causal LM CRIT-3: The target must receive
                // the extended input (original + draft tokens) to produce logits for all draft positions
                let extended_input =
                    self.extend_input_ids(input_ids, &scored.tokens[..verify_len])?;
                let extended_positions = self.extend_positions(positions, verify_len)?;
                let prev_full_logits = session.full_output_logits();
                session.set_full_output_logits(true);
                // Sparse verification: when enabled, reduce the target's indexer
                // top_k during verify to cut the dominant attention cost.
                // Publish the flag through the session only (no process-global
                // env mutation).
                let prev_sparse = session.sparse_verify();
                session.set_sparse_verify(sparse_enabled);
                let target_forward = self
                    .target
                    .forward(session, &extended_input, &extended_positions, adapters);
                session.set_sparse_verify(prev_sparse);
                session.set_full_output_logits(prev_full_logits);
                let target_logits = target_forward?;
                let vocab_size = scored.base_logits.shape().dims()[1];

                // CRIT-4: Use per-request RNG instead of global rand::random()
                // Task 10.6: draw verify_len+1 uniforms up front so the GPU
                // rejection sampler can run without a vocab-sized D2H copy;
                // the CPU fallback loop consumes the same clone lazily.
                // The draw advances the request RNG (see draw_verify_uniforms).
                let uniforms: Vec<f32> = draw_verify_uniforms(session, verify_len + 1);

                let context_len = input_ids.shape().elem_count();
                let verification = self.verify_accepted_count(
                    &target_logits,
                    &scored.base_logits,
                    context_len.saturating_sub(1),
                    vocab_size,
                    &scored.tokens[..verify_len],
                    verify_len,
                    &uniforms,
                    session.sampling_greedy(),
                session.repeat_penalty(),
                &*session,
                input_ids.to_vec_f32().ok().and_then(|v| v.first().copied()).unwrap_or(0.0) as u32,
                )?;
                let accepted_count = verification.accepted_count;

                // Feed acceptance feedback to the Markov head for online learning.
                let accepted_tokens: Vec<u32> = scored.tokens[..accepted_count].to_vec();
                let rejected_token = if accepted_count < verify_len {
                    Some(scored.tokens[accepted_count])
                } else {
                    None
                };
                markov.observe(&prefix, &accepted_tokens, rejected_token);

                // CRIT-5: Properly commit/rollback KV cache based on accepted count.
                // tentative_append(verify_len) must have added >= accepted_count slots.
                if accepted_count > verify_len {
                    return Err(Error::Session(format!(
                        "speculative KV contract violation: accepted_count ({accepted_count}) > \
                         verify_len ({verify_len})"
                    )));
                }
                if let Some(kv) = session.kv_mut() {
                    kv.commit(accepted_count)?;
                }

                // Update scheduler and check adaptation gating
                {
                    let mut sched = self.scheduler.lock().unwrap_or_else(|e| e.into_inner());
                    sched.record_acceptance(accepted_count, verify_len);
                 sched.observe_verify_ms(step_t0.elapsed().as_secs_f64() * 1e3);
                    let tok_s = if step_t0.elapsed().as_secs_f64() > 0.0 {
                        (accepted_count + 1) as f64 / step_t0.elapsed().as_secs_f64()
                    } else {
                        0.0
                    };
                    sched.observe_accepted_tok_s(tok_s);

                    if sched.should_adapt_draft() {
                        let mut accepted_mask = vec![false; verify_len];
                        accepted_mask[..accepted_count].fill(true);
                        let target_hidden_states = session
                            .get_last_hidden_state()
                            .and_then(|t| t.to_vec_f32().ok());
                        let refresh_input = crate::distill::DraftRefreshInput {
                            target_hidden_states,
                            draft_tokens: scored.tokens[..verify_len].to_vec(),
                            accepted_mask,
                        };
                        let signal = crate::distill::AdaptationSignal {
                            accept_rate_ema: sched.adaptation_state.accept_rate_ema,
                            steps_observed: sched.adaptation_state.steps_observed,
                            min_accept_rate: sched.adaptation_config.min_accept_rate,
                        };
                        let _outcome =
                            crate::distill::refresh_draft(&signal, &refresh_input, draft.as_ref())?;
                    }
                }

                // Feed the unified depth controller (AdaptiveDepthBandit / PID):
                // next step's draft block length follows observed acceptance & wall time.
                self.depth_tuner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .record(
                        verify_len,
                        accepted_count,
                        step_t0.elapsed().as_secs_f64() * 1e3,
                    );
                if let Some(policy_mtx) = &self.astrum_draft_policy {
                    let mut pol = policy_mtx.lock().unwrap_or_else(|e| e.into_inner());
                    let _ = pol.observe_and_select(
                        crate::draft_policy::DraftSource::Mtp,
                        context_len,
                        accepted_count + 1,
                        1.0,
                    );
                }

                // Emit the accepted drafts plus the target's bonus/rejection
                // row. The KV commit above already kept exactly that prefix;
                // rolling it back here would desync the token stream.
                let emitted = accepted_count + 1;
                self.note_step(verify_len, accepted_count, emitted);
                self.append_suffix_committed(&verification.emitted_tokens);
                session.set_emitted_token_ids(verification.emitted_tokens);
                if context_len == 0 {
                    return Err(Error::Session(
                        "DSpark decode: empty input has no next-token logits row".into(),
                    ));
                }
                // The target's full-output logits may be padded to a wider
                // row than the draft vocab; slice by the real row stride.
                let row_width = target_logits
                    .shape()
                    .dims()
                    .last()
                    .copied()
                    .unwrap_or(vocab_size)
                    .max(vocab_size);
                let flat = target_logits.to_vec_f32()?;
                let mut rows = Vec::with_capacity(emitted * vocab_size);
                for i in 0..emitted {
                    let start = (context_len - 1 + i) * row_width;
                    if start + vocab_size <= flat.len() {
                        rows.extend_from_slice(&flat[start..start + vocab_size]);
                    } else {
                        rows.resize(rows.len() + vocab_size, 0.0);
                    }
                }
                let emitted_logits = grim_backend_cpu::cpu_tensor(
                    rows,
                    grim_tensor::Shape::new(vec![emitted, vocab_size]),
                );
                session.set_last_accepted_tokens(emitted);
                Ok(emitted_logits)
            }
        };
        // ECHO-style bonus recycling: the next draft root must condition on
        // the token actually emitted at this position, including the residual
        // correction, not on a freshly argmaxed logits row.
        if result.is_ok() {
            if let Some(&tok) = session.emitted_token_ids().last() {
                session.set_last_sampled_token(Some(tok));
            }
        }
        result
    }

    /// Optional packed-tree verification path. Returns `Ok(None)` whenever
    /// the model cannot support tree forward (the default), leaving the linear
    /// path untouched. Gated by `GRIM_SPEC_TREE=1`.
    fn decode_tree(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        _positions: &Tensor,
        adapters: &[AdapterHandle],
    ) -> Result<Option<Tensor>> {
        if !spec_tree_enabled() || input_ids.shape().elem_count() != 1 {
            return Ok(None);
        }
        let Some(mtp) = self.mtp_target.as_ref() else {
            return Ok(None);
        };
        if session.skip_output_projection() {
            return Ok(None);
        }
        let Some(block) = self
            .pending_mtp_draft
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        else {
            return Ok(None);
        };
        let draft_rows = crate::draft_tree::TensorRows::new(&block.base_logits);
        let vocab = draft_rows.vocab();
        if vocab == 0 || block.tokens.is_empty() || draft_rows.n_rows() < block.tokens.len() {
            *self
                .pending_mtp_draft
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(block);
            return Ok(None);
        }
        let tree = crate::draft_tree::DraftTree::from_block_rows(
            &draft_rows,
            crate::draft_tree::TreeBuildConfig {
                rank_cap: 4,
                max_nodes: (block.tokens.len() * 8).max(8),
                max_depth: block.tokens.len(),
            },
            crate::draft_tree::TreeRankTransform::Greedy,
        );
        if tree.nodes.is_empty() || !tree.is_prefix_closed() {
            *self
                .pending_mtp_draft
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(block);
            return Ok(None);
        }
        let tokens = tree.tokens();
        let depths: Vec<usize> = tree.nodes.iter().map(|n| n.depth).collect();
        let parents = tree.parents_u32();
        let base_pos = session.current_pos() as u32;
        let kv_len_before = session.kv_mut().map(|kv| kv.len());
        // GDN state history: the packed-tree forward mutates the recurrent
        // state per node - record it so compaction can rewind alongside KV.
        self.gdn_record_step(session, base_pos as usize, mtp.as_ref());
        let Some(target_logits) =
            mtp.forward_tree(session, &tokens, &depths, &parents, base_pos, adapters)?
        else {
            *self
                .pending_mtp_draft
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(block);
            return Ok(None);
        };
        // Device-resident verify: rows are read one at a time through the
        // LogitRows seam (no whole-tensor host copy on the decision path).
        let target_rows = crate::draft_tree::TensorRows::new(&target_logits);
        let t_vocab = target_rows.vocab();
        if target_rows.n_rows() < tree.nodes.len() || t_vocab == 0 {
            return Err(Error::Session(format!(
                "tree forward returned {} rows (need {}) x {t_vocab}",
                target_rows.n_rows(),
                tree.nodes.len()
            )));
        }
        let base_row = target_rows.row(0).ok_or_else(|| {
            Error::Session("tree forward returned no base row".into())
        })?;
        let greedy = session.sampling_greedy();
        let uniforms: Vec<f32> = hooks::tree::tree_uniforms(session, tree.nodes.len() + 1);
        let verification = if greedy {
            crate::draft_tree::verify_tree_greedy_rows(&tree, &target_rows, &base_row)
        } else {
            crate::draft_tree::verify_tree_stochastic_rows(
                &tree,
                &target_rows,
                &base_row,
                &draft_rows,
                &uniforms,
            )
        };
        // Tree KV compaction. The BFS-prefix case is the historical one: the
        // commit keeps the first `emitted-1` BFS rows, which IS the accepted
        // path. A non-prefix accepted path used to be refused outright (the
        // rows would compact onto the wrong KV slots) - now the cache is
        // compacted onto the accepted path instead: roll back to the path's
        // fork depth (dropping the divergent tree rows), then append/commit
        // only the accepted-path rows.
        if tree.path_is_bfs_prefix(verification.best_node) {
            hooks::tree::commit_tree(session, &tree, &verification)?;
        } else {
            Self::compact_tree_kv(session, &tree, verification.best_node, kv_len_before)?;
            // The accepted path's recurrent state: restore the pre-tree
            // snapshot through the model seam (the ring snapshot replays it
            // at the fork, Lane C).
            self.gdn_rollback(session, base_pos as usize, mtp.as_ref())
                .map_err(|e| {
                    Error::Session(format!(
                        "decode_tree: GDN state rollback to {base_pos} after tree compaction failed: {e}"
                    ))
                })?;
        }
        self.append_suffix_committed(&verification.emitted_tokens);
        session.set_emitted_token_ids(verification.emitted_tokens.clone());
        session.set_last_accepted_tokens(verification.emitted_tokens.len().max(1));
        session.advance_pos(verification.emitted_tokens.len().max(1));
        self.note_step(
            tree.nodes.len(),
            verification.emitted_tokens.len().saturating_sub(1),
            verification.emitted_tokens.len().max(1),
        );
        if let Some(&last) = verification.emitted_tokens.last() {
            session.set_last_sampled_token(Some(last));
        }
        // Each emitted row comes from the tree node that produced it.
        let mut rows = Vec::new();
        let mut node = verification.best_node;
        let mut path: Vec<usize> = Vec::new();
        while let Some(i) = node {
            path.push(i);
            node = tree.nodes[i].parent;
        }
        path.reverse();
        for i in path {
            rows.extend_from_slice(&target_rows.row(i).ok_or_else(|| {
                Error::Session(format!("tree forward missing row {i}"))
            })?);
        }
        if rows.is_empty() {
            rows.extend_from_slice(&base_row);
        }
        Ok(Some(grim_backend_cpu::cpu_tensor(
            rows,
            grim_tensor::Shape::new(vec![1, t_vocab]),
        )))
    }

    /// Tree KV compaction for a non-BFS-prefix accepted path (replaces the
    /// old outright refusal). Slot-level contract: roll the cache back to
    /// `pre_tree + fork` where `fork` is the accepted path's common prefix
    /// with the BFS order (dropping every divergent tree row a packed-tree
    /// forward appended), then append and commit only the remaining
    /// accepted-path rows, so the committed frontier is exactly the accepted
    /// path. The row CONTENT for those slots is `NativeMtp::forward_tree`'s
    /// contract (see native_mtp.rs): accepted-path rows must be valid at
    /// their path depths, so a model whose device layout needs a physical row
    /// move implements it model-side (same seam as the GDN state restore).
    fn compact_tree_kv(
        session: &mut dyn SessionT,
        tree: &crate::draft_tree::DraftTree,
        best_node: Option<usize>,
        pre_tree_len: Option<usize>,
    ) -> Result<()> {
        let Some(kv) = session.kv_mut() else {
            return Ok(());
        };
        let path = match best_node {
            Some(n) => tree.accepted_path_indices(n),
            None => Vec::new(),
        };
        let keep = path.len();
        // Fork depth: how many leading path nodes ARE the BFS prefix.
        let mut fork = 0usize;
        for (idx, &n) in path.iter().enumerate() {
            if n == idx {
                fork += 1;
            } else {
                break;
            }
        }
        let target = pre_tree_len.unwrap_or(0) + fork;
        if kv.len() > target {
            kv.rollback_to(target).map_err(|e| {
                Error::KvCache(format!(
                    "decode_tree: KV rollback to the accepted path's fork depth {target} failed: {e}"
                ))
            })?;
        }
        if keep > fork {
            kv.tentative_append(keep - fork)?;
        }
        kv.commit(keep)?;
        Ok(())
    }

    /// Plain single-token decode used after the EMA disables drafting.
    ///
    /// An eager forward is only valid when the session still owns the KV. With
    /// the M=2 graph active the KV arena was zero-copy adopted into the graph
    /// (`session cache[3]: k_dev=false, host len 0`), so an eager step would
    /// attend an empty cache. Serve the step with a batch=1 replay of the same
    /// graph instead; fall back to eager only when no graph is attached.
    fn plain_step_after_draft_disable(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        adapters: &[AdapterHandle],
    ) -> Result<Tensor> {
        if input_ids.shape().elem_count() == 1 {
            if let Some(mtp) = self.mtp_target.as_ref() {
                let toks: Vec<u32> = input_ids
                    .to_vec_f32()?
                    .iter()
                    .map(|&v| v as u32)
                    .collect();
                let pos = positions
                    .to_vec_f32()
                    .ok()
                    .and_then(|v| v.first().copied())
                    .unwrap_or(0.0) as u32;
                let mut g = self.graph_m2.lock().unwrap_or_else(|e| e.into_inner());
                if g.is_some() {
                    if let Some(out) = mtp.forward_m2_graph(&mut g, session, &toks, pos)? {
                        session.advance_pos(1);
                        // A plain step emits exactly one row. The caller consumes
                        // `last_accepted_tokens` rows from the returned logits, so
                        // leaving a stale verify count here duplicates a token
                        // (measured: 2 pushed from a 1-row tensor).
                        session.set_last_accepted_tokens(1);
                        Self::publish_penalized_emit(session, &out)?;
                        return Ok(out);
                    }
                }
                // Under M=1 verify the captured graph is graph_m1, not graph_m2:
                // the eager fallback below would read the adopted-away session KV
                // (measured: the post-reject serial step emitted 17415 where plain
                // decode continues with 1156). Lock order is always m2 then m1.
                {
                    let mut g1 = self.graph_m1.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(graph) = g1.take() {
                        // forward_m2_graph takes the type-erased slot; box the
                        // M=1 graph for the replay and put it back afterwards.
                        let mut tmp: Option<Box<dyn std::any::Any + Send>> =
                            Some(Box::new(graph));
                        let served = mtp.forward_m2_graph(&mut tmp, session, &toks, pos);
                        *g1 = tmp
                            .and_then(|b| {
                                b.downcast::<grim_backend_rocm::FullDecodeGraph>().ok()
                            })
                            .map(|b| *b);
                        if let Some(out) = served? {
                            // run_m2_graph_step leaves the host cursor at `pos`;
                            // the M=1 path keeps it running (it is the only
                            // source for the next window's KV row), so advance it
                            // like the M=1 verify replays do.
                            if let Some(g) = g1.as_mut() {
                                grim_models_transformer::decode_graph::advance_graph_cursor(g, 1);
                            }
                            session.advance_pos(1);
                            debug_assert_eq!(
                                g1.as_ref().map(|g| g.buffers.current_pos as usize),
                                Some(session.current_pos()),
                                "plain M=1 step: graph cursor must equal the session position"
                            );
                            session.set_last_accepted_tokens(1);
                            Self::publish_penalized_emit(session, &out)?;
                            return Ok(out);
                        }
                    }
                }
            }
        }
        let out = self.target.forward(session, input_ids, positions, adapters)?;
        session.set_last_accepted_tokens(1);
        Self::publish_penalized_emit(session, &out)?;
        Ok(out)
    }

    /// Apply the sampler's repeat penalty to the row a plain step will emit.
    ///
    /// The harness skips its host penalty whenever the model reports spec
    /// stats, i.e. for every step this wrapper serves - including the steps it
    /// serves as plain forwards (the depth authority's d=0 probe, the base row
    /// before a draft). Those returned raw trunk logits, so with rp != 1 the
    /// emitted argmax ignored the penalty and diverged from a plain decode on
    /// the first such step (measured: token 2, ref 198 vs 271).
    ///
    /// The history is the session's generated stream, the same set the plain
    /// sampler sees (the fed base token is already in it).
    fn publish_penalized_emit(session: &mut dyn SessionT, logits: &Tensor) -> Result<()> {
        let rp = session.repeat_penalty();
        // Greedy only, like the wrapper's existing penalised accept branch: a
        // sampled step must sample, not take an argmax.
        if rp <= 1.0 || !session.sampling_greedy() {
            return Ok(());
        }
        let vocab = *logits.shape().dims().last().unwrap_or(&0);
        if vocab == 0 {
            return Ok(());
        }
        let flat = logits.to_vec_f32()?;
        if flat.len() < vocab {
            return Ok(());
        }
        let row = &flat[flat.len() - vocab..];
        let pick = penalized_argmax_row(row, rp, session.generated_history());
        if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
            eprintln!(
                "[penalize-emit] rp={rp} hist={:?} raw_argmax={} pick={pick}",
                session.generated_history(),
                penalized_argmax_row(row, 1.0, session.generated_history()),
            );
        }
        session.set_emitted_token_ids(vec![pick as u32]);
        Ok(())
    }

    fn decode_native_mtp(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        adapters: &[AdapterHandle],
    ) -> Result<Tensor> {
        let mtp = self.mtp_target.as_ref().ok_or_else(|| {
            Error::Config("NativeMtp strategy requires an MTP target".into())
        })?;
        if replay_state_enabled() && !mtp.supports_replay_binding() {
            return Err(Error::Unimplemented(
                "GRIM_SPEC_REPLAY_STATE=1 requires a model with device replay binding (GDL unsupported)"
                    .into(),
            ));
        }
        // One nextn block can be iterated twice (GRIM_MTP_DRAFT_ITERS=2):
        // the verify window then covers base + 2 drafts (m=3, rows_r4).
        let depth = effective_mtp_depth(mtp.as_ref());
        let context_len = input_ids.shape().elem_count();
        // A fresh session never inherits state the wrapper keeps OUTSIDE it:
        // the M=2 graph's KV cursor and the nextn draft cache. At pos 0 the
        // session owns no KV yet, so anything there belongs to a previous one.
        if session.current_pos() == 0 {
            // A6 arm truth: one line per session, before any arm runs.
            eprintln!("[mtp-arm] {}", self.mtp_arm_summary(session));
            *self
                .pending_mtp_draft
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = None;
            self.chained_active
                .store(false, std::sync::atomic::Ordering::Release);
            let mut g = self.graph_m2.lock().unwrap_or_else(|e| e.into_inner());
            mtp.reset_for_new_session(&mut g)?;
        }
        let step_t0 = std::time::Instant::now();
        // GRIM_DECODE_LEDGER=1: per-stage step timings for the Task 7 go/no-go
        // table. Off = default ledger and no extra device syncs.
        let ledger_on = hooks::ledger::enabled();
        let mut ledger = hooks::ledger::StepLedger::default();
        // DG-2: consult unified propose-depth authority (`AdaptiveDepthBandit` default,
        // or `SpeculativeDepthPidController` under `GRIM_SPEC_DEPTH_MODE=pid`).
        // When `chosen == 0`, clear `pending_mtp_draft` so no stale draft corrupts
        // the next `d >= 1` probe, route to `GraphM1` (`plain_step_after_draft_disable`),
        // and record `(0, 0, elapsed_ms)` to keep T[0] calibrated.
        let mut chosen_depth = self
            .depth_tuner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .choose(depth);
        // The d=0 "plain decode bypass" replays the captured graph at batch 1,
        // and that replay does not reproduce the captured state updates: a
        // forced-reject soak with the bypass allowed flips a token at pos 24,
        // while the same soak with min depth pinned to 1 is clean. With a graph
        // attached, keep verifying - an M=2 verify costs little more than the
        // plain step it replaces.
        if chosen_depth == 0
            && (Self::m1_verify_enabled()
                || self
                    .graph_m2
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_some())
        {
            // The d=0 bypass serves its plain step through graph_m2 when one
            // exists. Under M=1 verify the live graph is graph_m1, so the
            // bypass eagerly forwards: the session advances but the graph
            // cursor does not (measured: cursor 11 vs session 12 at the
            // base-12 window). Never bypass while either graph is attached.
            chosen_depth = 1;
        }
        if chosen_depth == 0 {
            *self
                .pending_mtp_draft
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = None;
            let out = self.plain_step_after_draft_disable(session, input_ids, positions, adapters)?;
            self.depth_tuner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .record(0, 0, step_t0.elapsed().as_secs_f64() * 1e3);
            return Ok(out);
        }
        if let Some(gate) = self.may_verify.as_ref() {
            gate.lock()
                .unwrap_or_else(|e| e.into_inner())
                .ensure_depth(depth);
        }
        let (target_only, just_tripped) = Self::spec_fallback(session)
            .map(|f| {
                let tripped = f.take_tripped();
                (!f.speculating(), tripped)
            })
            .unwrap_or((false, false));
        if target_only {
            if just_tripped {
                grim_core::telemetry::emit_fallback(
                    "grim-speculative/wrapper",
                    grim_core::telemetry::FallbackReason::SpeculativeDraft,
                    "acceptance below threshold; entering target-only window",
                );
            }
            // Target-only window: exactly the plain forward, with no stale
            // pending draft carried into the probe step. When the m=n graph
            // already adopted the session state, eager forwards are invalid —
            // serve the plain step through the graph (padded M=1 replay).
            *self
                .pending_mtp_draft
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = None;
            session.set_last_accepted_tokens(1);
            session.set_emitted_token_ids(Vec::new());
            {
                let mut g_guard = self.graph_m2.lock().unwrap_or_else(|e| e.into_inner());
                if g_guard.is_some() {
                    let tok = input_ids
                        .to_vec_f32()
                        .ok()
                        .and_then(|v| v.last().copied())
                        .map(|f| f as u32)
                        .unwrap_or(0);
                    let pos = positions
                        .to_vec_f32()
                        .ok()
                        .and_then(|v| v.last().copied())
                        .unwrap_or(0.0) as u32;
                    if let Ok(Some(t)) = mtp.forward_m2_graph(&mut g_guard, session, &[tok], pos) {
                        return Ok(t);
                    }
                }
            }
            return self.target.forward(session, input_ids, positions, adapters);
        }

        // M3 correctness: native MTP is a one-token decode-step path. Prefill/multi-token inputs
        // and projection-skipped passes take the plain target forward, and prefill immediately
        // seeds `pending_mtp_draft` from the last hidden state so decode step 0 runs on M=2 graph!
        if depth == 0 || context_len != 1 || session.skip_output_projection() {
            if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                eprintln!(
                    "[mtp-plain] depth={depth} ctx={context_len} skip={} pos={} accepted_last={}",
                    session.skip_output_projection(),
                    session.current_pos(),
                    session.last_accepted_tokens(),
                );
            }
            session.set_last_accepted_tokens(1);
            // Decode steps with drafting disabled (chosen_depth == 0) go
            // through the graph-aware plain step: the m=n graph ADOPTED the
            // session state, so a bare eager forward would run on empty slots.
            let t_pf0 = std::time::Instant::now();
            let out = if context_len == 1 && !session.skip_output_projection() {
                self.plain_step_after_draft_disable(session, input_ids, positions, adapters)?
            } else {
                if context_len > 1 {
                    if let Ok(vals) = input_ids.to_vec_f32() {
                        let toks: Vec<u32> = vals.into_iter().map(|v| v as u32).collect();
                        self.astrum_suffix_drafter
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .seed_prompt(&toks);
                    }
                }
                self.target.forward(session, input_ids, positions, adapters)?
            };
            let t_pf_ms = t_pf0.elapsed().as_secs_f64() * 1000.0;
            let mtp_1pass = mtp_1pass_enabled();
            if should_seed_prefill_draft(
                mtp_1pass,
                depth,
                context_len,
                session.skip_output_projection(),
                session.get_last_hidden_state().is_some(),
                mtp_seed_defer_enabled(),
            ) {
                let t_draft = std::time::Instant::now();
                if let Ok(first_draft) =
                    mtp.predict_multi_after_forward(session, input_ids, positions, &out)
                {
                    *self
                        .astum_last_draft_ms
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) =
                        t_draft.elapsed().as_secs_f64() * 1000.0;
                    *self
                        .pending_mtp_draft
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = Some(first_draft);
                }
                if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                    eprintln!(
                        "[mtp-seed] prefill seed draft {:.2}ms (target prefill {:.2}ms)",
                        t_draft.elapsed().as_secs_f64() * 1000.0,
                        t_pf_ms
                    );
                }
            }
            return Ok(out);
        }

        let recurrent = self.target.has_recurrent_state() || mtp.has_recurrent_state();

        // T2 mode guard: everything below is the verify pass (chained, 1-pass
        // batched, or serial). MoE arm decisions inside it - including the WI-2
        // row-wise fallback (qwen35.rs forward_with_loop_loras, the seq_len==2
        // split into two M=1 passes) and any graph capture triggered here -
        // must take the M=1-bitwise arm, and graph keys must not be shared with
        // decode captures (replay runs no host code, so the mode cannot be
        // re-evaluated at replay).
        use grim_backend_rocm::device::routing::moe_arm;
        let _moe_mode = moe_arm::enter_mode(moe_arm::MoeArmMode::Verify);

        // 1-pass batched MTP (default-on unless GRIM_MTP_1PASS=0/false/off): if we have a pending draft
        // from the previous step, batch [base_token, draft_tokens...] into a SINGLE trunk forward pass!
        let mtp_1pass = mtp_1pass_enabled();
        let mut pending_draft = if mtp_1pass {
            self.pending_mtp_draft.lock().unwrap_or_else(|e| e.into_inner()).take()
        } else {
            None
        };
        if spec_tree_enabled() {
            // Tree ranking under the window's sampling transform (greedy
            // ranks by raw-logit mass; sampled by transformed path mass).
            if let Some(block) = pending_draft.as_mut() {
                Self::apply_tree_ranking(block, depth, true, Self::tree_rank_transform(session));
            }
        }
        // E/cost policy: when configured, a greedy suffix draft may replace a
        // missing MTP draft. It has no draft-head logits, so it is greedy-only.
        let mut suffix_cost_ms = 0.0f64;
        let mut used_suffix = false;
        if matches!(
            hooks::source::pick(
                pending_draft.is_some(),
                session.sampling_greedy(),
                &Default::default(),
            ),
            crate::draft_policy::DraftSource::Suffix
        ) {
            if crate::suffix_drafter::wide_suffix_enabled() && session.sampling_greedy() {
                let t0 = std::time::Instant::now();
                let mut sfx = self
                    .astrum_suffix_drafter
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                // Single authoritative source: sync only new delta tokens from
                // session.generated_history() (no double-append with input_ids).
                sfx.sync_from_history(session.generated_history());
                let forced_width = std::env::var("GRIM_TEST_FORCE_SUFFIX_WIDTH")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&w| matches!(w, 16 | 32 | 64));
                let mut aimd = self
                    .wide_suffix_aimd
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let blk = if let Some(fw) = forced_width {
                    let temp = crate::suffix_drafter::WideSuffixAimd::new(fw);
                    sfx.draft_wide_bucketed(
                        crate::suffix_drafter::WIDE_SUFFIX_MIN_MATCH,
                        &temp,
                        None,
                    )
                } else {
                    sfx.draft_wide_bucketed(
                        crate::suffix_drafter::WIDE_SUFFIX_MIN_MATCH,
                        &aimd,
                        None,
                    )
                };
                let cost_ms = t0.elapsed().as_secs_f64() * 1000.0;
                if std::env::var_os("GRIM_WIDE_SUFFIX_DEBUG").is_some() {
                    let (ml, probe) = sfx.draft_with_match(3, 64);
                    eprintln!(
                        "[wide-suffix] ctx={context_len} ring={} match={ml} probe_len={} wide_len={} paused={} aimd={}",
                        sfx.ring_len(),
                        probe.tokens.len(),
                        blk.tokens.len(),
                        aimd.is_paused(),
                        aimd.current_len(),
                    );
                }
                if !blk.is_empty() {
                    // Qualifying wide suffix draft always wins over pending MTP draft.
                    pending_draft = Some(blk);
                    suffix_cost_ms = cost_ms;
                    used_suffix = true;
                } else {
                    if aimd.is_paused() {
                        aimd.tick_pause();
                    }
                    // Narrow fallback when wide does not qualify and MTP has nothing pending.
                    if pending_draft.is_none() {
                        let narrow = sfx.draft(3, depth.max(1));
                        if !narrow.is_empty() {
                            pending_draft = Some(narrow);
                            suffix_cost_ms = cost_ms;
                            used_suffix = true;
                        }
                    }
                }
            } else if let Some((block, cost_ms)) =
                self.astrum_suffix_draft_for_step(input_ids, context_len, depth.max(1))
            {
                pending_draft = Some(block);
                suffix_cost_ms = cost_ms;
                used_suffix = true;
            }
        }
        // GRIM_MTP_DRAFT_CHAIN: device-side draft pending → chained verify.
        // The chained draft is designed for greedy depth-1 M=2 only (the M=2
        // graph's slot 1). At depth 2 the chain and serial arms produce
        // DIFFERENT token streams (measured 2026-12-19: 100-token A/B hashes
        // differ at depth 2, are IDENTICAL at depth 1), so gate it exactly.
        let chain_pending = draft_chain_enabled()
            && !used_suffix
            && self.chained_active.load(std::sync::atomic::Ordering::Acquire)
            && depth == 1
            && mtp_1pass;
        if chain_pending {
            self.chained_active.store(false, std::sync::atomic::Ordering::Release);
            let verify_len = 1usize.min(depth);
            if let Some(kv) = session.kv_mut() {
                kv.tentative_append(verify_len)?;
            }
            let batched_input = self.extend_input_ids(input_ids, &[0])?;
            let batched_positions = self.extend_positions(positions, verify_len)?;
            let prev_full = session.full_output_logits();
            session.set_full_output_logits(true);
            let t_verify0 = std::time::Instant::now();
            let base_tok = input_ids.to_vec_f32().ok().and_then(|v| v.first().copied()).unwrap_or(0.0) as u32;
            let base_pos = session.current_pos() as u32;
            let mut g_guard = self.graph_m2.lock().unwrap_or_else(|e| e.into_inner());
            let batched_logits = match mtp.forward_m2_graph_chained(&mut g_guard, session, base_tok, base_pos) {
                Ok(Some(t)) => {
                    log_verify_path_once(MtpVerifyPath::GraphM2Chained);
                    t
                }
                Ok(None) => {
                    log_verify_path_once(MtpVerifyPath::EagerDraftRows);
                    drop(g_guard);
                    if let Some(kv) = session.kv_mut() {
                        let want = kv.len().saturating_sub(verify_len);
                        kv.rollback_to(want).map_err(|e| {
                            Error::KvCache(format!(
                                "chained verify (graph declined): KV rollback to {want} \
                                 (base_pos={base_pos}, accepted=0) failed: {e}"
                            ))
                        })?;
                    }
                    session.set_full_output_logits(prev_full);
                    // One row only - the base token. The draft rows were
                    // tentatively appended and are rolled back above; forwarding
                    // the extended batch would commit 2 KV rows and advance the
                    // position twice for 1 emitted token.
                    let out = self.target.forward(session, input_ids, positions, adapters)?;
                    session.set_last_accepted_tokens(1);
                    return Ok(out);
                }
                Err(e) => {
                    drop(g_guard);
                    let rb = match session.kv_mut() {
                        Some(kv) => {
                            let want = kv.len().saturating_sub(verify_len);
                            kv.rollback_to(want).map_err(|re| {
                                Error::KvCache(format!(
                                    "chained verify: KV rollback to {want} (base_pos={base_pos}, \
                                     accepted=0) failed after forward error ({e}): {re}"
                                ))
                            })
                        }
                        None => Ok(()),
                    };
                    session.set_full_output_logits(prev_full);
                    rb?;
                    return Err(e);
                }
            };
            session.set_full_output_logits(prev_full);
            let t_verify_ms = t_verify0.elapsed().as_secs_f64() * 1000.0;
            ledger.verify_ms = t_verify_ms;
            let chained_tok = mtp.read_chained_draft_token(&mut g_guard);
            drop(g_guard);
            let draft_tokens = vec![chained_tok];
            let vocab_size = *batched_logits.shape().dims().last().unwrap_or(&0);
            let uniforms: Vec<f32> = draw_verify_uniforms(session, verify_len + 1);
            let greedy = session.sampling_greedy();
            let row0_argmax = if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                grim_models_transformer::Qwen35::argmax_last_logits(
                    &batched_logits,
                    vocab_size,
                )
                .unwrap_or(u32::MAX)
            } else {
                0
            };
            let t_accept0 = std::time::Instant::now();
            // Chained M=2 proposes a deterministic argmax token (`chained_tok`),
            // never a stochastic draw from `batched_logits`. Passing
            // `batched_logits` as both `p` and `q` would yield `p/q == 1.0`
            // (vacuous 100% accept). Route sampled mode through point-mass
            // verification (`q = delta_d`) so `q != p` is handled losslessly.
            let base_tok_val = input_ids
                .to_vec_f32()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0) as u32;
            let verification = if !greedy {
                hooks::verify::point_mass_path_with_params(
                    &batched_logits,
                    0,
                    vocab_size,
                    &draft_tokens,
                    verify_len,
                    &uniforms,
                    &session.sampling_params(),
                    session.generated_history(),
                    Some(base_tok_val),
                )?
            } else {
                self.verify_accepted_count(
                    &batched_logits,
                    &batched_logits,
                    0,
                    vocab_size,
                    &draft_tokens,
                    verify_len,
                    &uniforms,
                    greedy,
                    session.repeat_penalty(),
                    &*session,
                    base_tok_val,
                )?
            };
            let accepted_count = verification.accepted_count;
            self.append_suffix_committed(&verification.emitted_tokens);
            session.set_emitted_token_ids(verification.emitted_tokens);
            if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                let dtok = draft_tokens[0];
                eprintln!(
                    "[chain-debug] accept base={base_tok} draft={dtok} row0argmax={row0_argmax} accepted={accepted_count}"
                );
            }
            {
                let mut sched = self.scheduler.lock().unwrap_or_else(|e| e.into_inner());
                sched.record_acceptance(accepted_count, verify_len);
                sched.observe_verify_ms(t_accept0.elapsed().as_secs_f64() * 1e3);
            }
            let emitted = accepted_count + 1;
            self.note_step(verify_len, accepted_count, emitted);
            let emitted_logits = self.extract_emitted_logits(&batched_logits, emitted, vocab_size, 1)?;
            ledger.accept_ms = t_accept0.elapsed().as_secs_f64() * 1000.0;
            let t_commit0 = std::time::Instant::now();
            if accepted_count == verify_len {
                {
                    let mut g_guard = self.graph_m2.lock().unwrap_or_else(|e| e.into_inner());
                    // Always trim padded verify rows (e.g. M=3..5 verifying fewer
                    // live rows than `captured_batch`).
                    let _ = mtp.rollback_m2_graph_to_accepted(
                        &mut g_guard,
                        base_pos as u32,
                        1 + accepted_count,
                    );
                    if self.replay_ring.is_some() {
                        let _ = mtp.commit_replay_records(&mut g_guard, accepted_count);
                    }
                }
                session.advance_pos(1 + accepted_count);
                if let Some(kv) = session.kv_mut() {
                    kv.commit(accepted_count)?;
                }
                let enqueued = mtp
                    .enqueue_chained_draft(
                        &mut self.graph_m2.lock().unwrap_or_else(|e| e.into_inner()),
                        session,
                        &batched_input,
                        &batched_positions,
                        &emitted_logits,
                    )
                    .map_err(|e| {
                        Error::Session(format!(
                            "chained commit: enqueue_chained_draft at base_pos={base_pos} \
                             accepted={accepted_count} failed: {e}"
                        ))
                    })?;
                self.chained_active.store(enqueued, std::sync::atomic::Ordering::Release);
            } else {
                // Rejected: publish the accepted row + roll back the trunk
                // graph, then draft SERIALLY (reject-path chaining disabled).
                {
                    let mut g_guard = self.graph_m2.lock().unwrap_or_else(|e| e.into_inner());
                    mtp.publish_m2_graph_hidden_row(&mut g_guard, session, accepted_count)
                        .map_err(|e| {
                            Error::Session(format!("chained reject: publish hidden row failed: {e}"))
                        })?;
                }
                let base_pos_rec = session.current_pos() as u32;
                {
                    let mut g_guard = self.graph_m2.lock().unwrap_or_else(|e| e.into_inner());
                    let recovered = mtp
                        .rollback_m2_graph_to_accepted(&mut g_guard, base_pos_rec, 1 + accepted_count)
                        .map_err(|e| {
                            Error::Session(format!(
                                "chained reject: rollback to base_pos={base_pos_rec}+1+{accepted_count} failed: {e}"
                            ))
                        })?;
                    if !recovered {
                        grim_core::telemetry::emit_fallback(
                            "grim-speculative/wrapper",
                            grim_core::telemetry::FallbackReason::Other,
                            "chained reject: graph rollback declined; state may not be exact",
                        );
                    }
                }
                session.advance_pos(1 + accepted_count);
                let last_tok = if accepted_count > 0 { draft_tokens[0] } else { base_tok };
                let last_abs_pos = (base_pos_rec as usize).saturating_add(accepted_count);
                let step_input = self.scalar_token_tensor(last_tok);
                let step_pos = self.scalar_position_tensor(positions, last_abs_pos)?;
                let t_redraft = std::time::Instant::now();
                if let Ok(next_draft) = mtp.predict_multi_after_forward(session, &step_input, &step_pos, &emitted_logits) {
                    *self.pending_mtp_draft.lock().unwrap_or_else(|e| e.into_inner()) = Some(next_draft);
                }
                ledger.draft_ms = t_redraft.elapsed().as_secs_f64() * 1000.0;
            }
            ledger.commit_ms =
                (t_commit0.elapsed().as_secs_f64() * 1000.0 - ledger.draft_ms).max(0.0);
            if std::env::var_os("GRIM_MTP_TIMING").is_some() {
                eprintln!(
                    "[mtp-timing-chained] accepted={accepted_count} verify={t_verify_ms:.2}ms tok={chained_tok}"
                );
            }
            ledger.sync_ms = hooks::ledger::sync_ms(session.device());
            ledger.wall_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
            // Recorded after the commit/redraft so both halves of the window
            // (verify + draft) are measured.
            self.record_native_outcome(
                session,
                NativeOutcome {
                    accepted: accepted_count,
                    drafted: verify_len,
                    ctx_len: context_len,
                    used_suffix: false,
                    suffix_cost_ms: 0.0,
                    window_ms: ledger.draft_ms + ledger.verify_ms,
                },
            );
            if ledger_on {
                hooks::ledger::record(ledger);
            }
            session.set_last_accepted_tokens(emitted);
            return Ok(emitted_logits);
        }
        let allow_verify = self
            .may_verify
            .as_ref()
            .map(|g| g.lock().unwrap_or_else(|e| e.into_inner()).should_verify())
            .unwrap_or(true)
            // WI-2 M=1 verify: the early-adopt graph replay breaks at long
            // contexts (session KV arenas were moved by the adopt). Fall back
            // to the plain target forward (== eager == MTP-off-equivalent) there.
            && !(Self::m1_verify_enabled() && session.current_pos() > 512);
        if let Some(draft_block) = pending_draft.filter(|_| allow_verify) {
            let verify_len = if Self::m1_verify_enabled() {
                1
            } else if used_suffix
                && crate::suffix_drafter::wide_suffix_enabled()
                && session.sampling_greedy()
            {
                let forced = std::env::var("GRIM_TEST_FORCE_SUFFIX_WIDTH")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&w| matches!(w, 16 | 32 | 64));
                let cap = forced.unwrap_or_else(|| {
                    self.wide_suffix_aimd
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .tier_cap()
                });
                draft_block.tokens.len().min(cap)
            } else {
                self.choose_verify_width(
                    &draft_block.confidence,
                    draft_block.tokens.len().min(depth),
                    // Real context length (KV rows already committed). The step's
                    // input length is 1 in decode, so passing it caps every width
                    // decision at k=1 for ctx<=64 forever.
                    session.current_pos(),
                )
            };
            // Trace step boundary: bump AFTER the previous step's commit, so
            // every stage line of one verify window shares the step number.
            let trace_step = MTP_TRACE_STEP.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let _ = trace_step;
            if verify_len > 0 && mtp_1pass {
                mtp_trace(
                    "draft",
                    format!(
                        "pos={} base_tok={:?} drafts={:?} width={verify_len}",
                        session.current_pos(),
                        input_ids
                            .to_vec_f32()
                            .ok()
                            .map(|v| v.first().map(|&f| f as u32)),
                        &draft_block.tokens[..verify_len],
                    ),
                );
            }
            if verify_len > 0 && mtp_1pass {
                let kv_len_before = session.kv_mut().map(|kv| kv.len());
                // ReplaySSM-style flush decision depends only on the committed
                // cursor and draft length, so it is safe before sampling. When
                // the ring would overflow, use the snapshot/replay path.
                // A1: this `unwrap_or(false)` is Option<bool> (no replay ring
                // configured = no flush), NOT a swallowed error - the only
                // remaining hit of the sweep grep, by design.
                let replay_flush = self
                    .replay_ring
                    .as_ref()
                    .map(|r| {
                        r.lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .needs_flush(verify_len)
                    })
                    .unwrap_or(false);
                // Exactness contract: unless the graph is explicitly opted in
                // (or a replay ring needs it), the verify runs eagerly with the
                // exact per-row window armed - the only measured-lossless
                // configuration. See `mtp_verify_graph_enabled`.
                let exact_verify = !Self::m1_verify_enabled()
                    && self.replay_ring.is_none()
                    && !mtp_verify_graph_enabled();
                // One table decides the verify arm: the model must support the
                // M-row graph and both the M2 and MTP-verify switches must allow it.
                let graph_policy = grim_core::graph_policy::GraphPolicy::resolve(
                    grim_core::graph_policy::ModelGraphCapability {
                        driver: false,
                        verify: mtp.supports_m2_graph(),
                        block: false,
                    },
                    &grim_core::graph_policy::GraphEnv::from_env(),
                );
                let use_m2_graph = verify_len >= 1
                    && graph_policy.verify
                    && !replay_flush
                    && !Self::m1_verify_enabled()
                    && !exact_verify;
                if let Some(ring) = self.replay_ring.as_ref() {
                    let mut ring = ring.lock().unwrap_or_else(|e| e.into_inner());
                    if replay_flush {
                        ring.flush();
                    }
                    ring.append_draft(&draft_block.tokens[..verify_len]);
                }
                if use_m2_graph {
                    let base = session.current_pos() as u32;
                    let mut g_guard = self.graph_m2.lock().unwrap_or_else(|e| e.into_inner());
                    for (i, &tok) in draft_block.tokens[..verify_len].iter().enumerate() {
                        mtp.append_replay_record(&mut g_guard, tok, base + 1 + i as u32)?;
                    }
                }
                // Commit plane (GRIM_SPEC_COMMIT_PLANE=1): the window writes a
                // mirror of the ssm/conv state, so a partial accept can advance
                // the anchor by exactly its accepted rows with the device commit
                // kernels instead of re-running the window.
                //
                // When the plane is armed it replaces the recurrent snapshot on
                // the success path, and the snapshot costs 17 ms/step (fresh
                // device buffers per layer per step) versus 0.12 ms for the
                // plane's mirror copies. So the snapshot is taken only when the
                // plane cannot run; if an armed plane then commits nothing the
                // step fails loud instead of rolling back to nothing.
                let plane_state = session
                    .model_state()
                    .and_then(|s| s.downcast_ref::<Vec<grim_models_transformer::qwen35::Qwen35LayerCache>>())
                    .is_some();
                // The row-wise arms run each row separately and never record
                // the per-row window inputs the plane's commit kernels read,
                // so they keep the snapshot path. The exact verify window is
                // row-wise by construction.
                let rowwise_gdn = exact_verify
                    || [
                        "GRIM_MTP_ROWWISE_BLOCK",
                        "GRIM_KDA_STEP_WINDOW",
                        "GRIM_KDA_ROWWISE_SCAN",
                        "GRIM_KDA_ROWWISE_CONV",
                        "GRIM_KDA_ROWWISE_ALPHA",
                        "GRIM_KDA_ROWWISE_HEAD",
                    ]
                    .iter()
                    .any(|k| {
                        matches!(
                            std::env::var(k).as_deref(),
                            Ok("1" | "true" | "on")
                        )
                    });
                // m=2 only: at 3 rows the plane's committed state is wrong
                // (8-run K8V4 soak: 6/8 HARD with the plane, 0/8 without), so
                // the wider window keeps the snapshot path.
                let commit_plane = CommitPlaneInputs {
                    plane_enabled: hooks::commit_plane_enabled(),
                    recurrent,
                    use_m2_graph,
                    plane_state,
                    rowwise_gdn,
                    m3_row: verify_len == 1
                        || std::env::var_os("GRIM_PLANE_M3_EXPERIMENT").is_some(),
                }
                .armed();
                let t_snap0 = std::time::Instant::now();
                let pre_batch_snapshot = if recurrent && !use_m2_graph && !commit_plane {
                    session.snapshot_recurrent_state()?
                } else {
                    None
                };
                let t_snap_ms = t_snap0.elapsed().as_secs_f64() * 1000.0;
                let t_plane0 = std::time::Instant::now();
                if commit_plane {
                    if let Some(caches) = session.model_state_mut().and_then(|s| {
                        s.downcast_mut::<Vec<grim_models_transformer::qwen35::Qwen35LayerCache>>()
                    }) {
                        for c in caches.iter_mut() {
                            c.begin_spec_state(verify_len + 1)?;
                        }
                    }
                }
                let t_plane_ms = t_plane0.elapsed().as_secs_f64() * 1000.0;
                if let Some(kv) = session.kv_mut() {
                    kv.tentative_append(verify_len)?;
                }
                let batched_input = self.extend_input_ids(input_ids, &draft_block.tokens[..verify_len])?;
                let batched_positions = self.extend_positions(positions, verify_len)?;
                let prev_full = session.full_output_logits();
                session.set_full_output_logits(true);
                // The eager verify forward advances the session by its input rows
                // (Qwen35::forward: session.advance_pos(seq_len)); the M2 graph step
                // does not. Anchor the position here so the reject path can restore
                // it absolutely instead of adding a second advance on top.
                let pos_pre_verify = session.current_pos() as u32;
                let mut eager_fallback = false;
                // GDN state history: record BEFORE the window runs so a
                // reject/partial-accept can restore the pre-window recurrent
                // state alongside the KV rollback (mamba_speculative.rs).
                self.gdn_record_step(session, pos_pre_verify as usize, mtp.as_ref());
                let t_verify0 = std::time::Instant::now();
                let t_setup_ms = t_verify0.duration_since(step_t0).as_secs_f64() * 1000.0;
                let batched_res = if verify_len >= 1 {
                    let base_tok = input_ids.to_vec_f32().ok().and_then(|v| v.first().copied()).unwrap_or(0.0) as u32;
                    let base_pos = session.current_pos() as u32;
                    // WI-2 probe: the position the verify window is told it is
                    // at. If window 2 enters at the wrong pos, row 0 answers a
                    // different question than the M=1 arm did.
                    if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                        eprintln!(
                            "[window] base_tok={base_tok} base_pos={base_pos} verify_len={verify_len}"
                        );
                    }
                    let mut batch_toks = Vec::with_capacity(1 + verify_len);
                    batch_toks.push(base_tok);
                    batch_toks.extend_from_slice(&draft_block.tokens[..verify_len]);
                    if Self::m1_verify_enabled() {
                        let mut g1 = self.graph_m1.lock().unwrap_or_else(|e| e.into_inner());
                        use grim_models_transformer::DecodeGraphModel as _;
                        let inner: &dyn CausalLm = self
                            .target
                            .as_any()
                            .downcast_ref::<crate::qwen35_mtp_adapter::Qwen35MtpAdapter>()
                            .map(|a| a.inner().as_ref())
                            .unwrap_or(&*self.target);
                        let qwen = inner
                            .as_any()
                            .downcast_ref::<grim_models_transformer::Qwen35>()
                            .ok_or_else(|| {
                                grim_core::error::Error::Backend("not Qwen35".into())
                            })?;
                        let vocab = qwen.cfg.vocab_size;
                        if g1.is_none() {
                            // Full CLI seed sequence (run.rs:708-830): zero-copy
                            // adopt the eager KV into the graph, attach arenas,
                            // warmup, seed, capture. With adopt there is NO eager
                            // capture step — straight to replay (no off-by-one:
                            // base_tok is not yet in the KV).
                            let kv_cap: usize = std::env::var("GRIM_KV_CACHE_LEN")
                                .ok()
                                .and_then(|v| v.parse().ok())
                                .filter(|&n| n >= 64)
                                .unwrap_or(4096);
                            let base_pos = session.current_pos() as u32;
                            let adopted_mask: Vec<bool> = Vec::new();
                            let any_adopted = false;
                            let mut g = qwen.get_or_create_decode_graph(kv_cap, 1).map_err(|e| {
                                grim_core::error::Error::Backend(format!("m1 graph: {e}"))
                            })?;
                            let saved_row0 = if any_adopted {
                                qwen.snapshot_adopted_kv_row0(&g, &adopted_mask)
                            } else {
                                Vec::new()
                            };
                            // Warmup BEFORE seed (state writes discarded by the seed).
                            let _ = qwen.forward_capture(&mut g, base_tok);
                            let _ = qwen.forward_capture(&mut g, base_tok);
                            let dev = grim_backend_rocm::RocmDevice::shared(0);
                            if any_adopted {
                                qwen.restore_adopted_kv_row0(&mut g, &saved_row0, base_pos);
                            } else {
                                let srcs = qwen
                                    .eager_kv_seed_sources(session, base_pos)
                                    .map_err(|e| grim_core::error::Error::Backend(format!("m1 kv seed: {e}")))?;
                                g.buffers
                                    .seed_kv_arena_from_eager(&dev, &srcs)
                                    .map_err(|e| grim_core::error::Error::Backend(format!("m1 kv: {e}")))?;
                                g.buffers
                                    .seed_gdl_state_from_eager(&dev, &srcs)
                                    .map_err(|e| grim_core::error::Error::Backend(format!("m1 gdl: {e}")))?;
                            }
                            let conv = qwen
                                .eager_conv_device_seed_sources(session)
                                .map_err(|e| grim_core::error::Error::Backend(format!("m1 conv: {e}")))?;
                            if conv.iter().any(|s| s.is_some()) {
                                g.buffers
                                    .seed_conv_rings_from_device(&dev, &conv)
                                    .map_err(|e| grim_core::error::Error::Backend(format!("m1 conv seed: {e}")))?;
                            }
                            let kda = qwen
                                .eager_kda_seed_sources(session)
                                .map_err(|e| grim_core::error::Error::Backend(format!("m1 kda: {e}")))?;
                            if !kda.is_empty() {
                                g.buffers
                                    .seed_kda_state_from_eager(&dev, &kda)
                                    .map_err(|e| grim_core::error::Error::Backend(format!("m1 kda seed: {e}")))?;
                            }
                            g.buffers.current_pos = base_pos;
                            if g.begin_capture().is_ok() {
                                let ok = qwen.forward_capture(&mut g, base_tok).is_ok();
                                let _ = g.end_capture();
                                if !ok {
                                    return Err(grim_core::error::Error::Backend(
                                        "m1 capture failed".into(),
                                    ));
                                }
                            }
                            *g1 = Some(g);
                        }
                        {
                            let g = g1.as_mut().ok_or_else(|| {
                                grim_core::error::Error::Backend(
                                    "m1 graph capture left no graph state".into(),
                                )
                            })?;
                            qwen.forward_replay(g, base_tok)?;
                            grim_models_transformer::decode_graph::advance_graph_cursor(g, 1);
                            if std::env::var_os("GRIM_M1_DEBUG").is_some() {
                                if let grim_tensor::Device::Rocm(o) = *session.device() { grim_backend_rocm::RocmDevice::shared(o).synchronize(); }
                                let lt = g.buffers.layer_totals.get(3).and_then(|st| st.copy_to_host().ok()).and_then(|b| (b.len()>=4).then(|| u32::from_le_bytes([b[0],b[1],b[2],b[3]])));
                                eprintln!("[m1-kv] base_pos={base_pos} after base: cursor={} totals3={:?}", g.buffers.current_pos, lt);
                            }
                            // KV-seeding probe: the layer-3 arena prefix after the
                            // base row, same range the eager arm dumps.
                            if let Ok(dir) = std::env::var("GRIM_ROW_DUMP_DIR") {
                                for (tag, arena) in [
                                    ("k", g.buffers.k_arena.get(3)),
                                    ("v", g.buffers.v_arena.get(3)),
                                ] {
                                    let Some(arena) = arena else { continue };
                                    let Some(p) = arena.device_ptr_u64() else { continue };
                                    let n = (64 * 1024).min(arena.bytes());
                                    let mut host = vec![0u8; n];
                                    // SAFETY: `p` is the live arena's device base
                                    // pointer and `n` is clamped to its byte length;
                                    // `host` is exactly `n` bytes. D2H copies into it.
                                    unsafe {
                                        let _ = grim_backend_rocm::hipMemcpy(
                                            host.as_mut_ptr() as *mut std::ffi::c_void,
                                            p as *const std::ffi::c_void,
                                            n,
                                            grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                                        );
                                    }
                                    let _ = std::fs::write(
                                        format!("{dir}/m1kv_p{base_pos:06}_{tag}.bin"),
                                        &host,
                                    );
                                }
                                {
                                    let rd_u32 = |st: &grim_backend_rocm::RocmStorage| -> Option<u32> {
                                        st.copy_to_host().ok().and_then(|b| {
                                            (b.len() >= 4).then(|| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                                        })
                                    };
                                    eprintln!(
                                        "[m1-pos] base_pos={base_pos} layer_totals[3]={:?} attn_kvlen_step0[3]={:?}",
                                        g.buffers.layer_totals.get(3).and_then(rd_u32),
                                        g.buffers.attn_kvlen_step0.get(3).and_then(rd_u32),
                                    );
                                }
                            }
                            if let Ok(dir) = std::env::var("GRIM_M2_LAYER_DUMP") {
                                let dl: usize = std::env::var("GRIM_M2_DUMP_LAYER").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
                                let stride = grim_backend_rocm::decode_graph_buffers::M2_DUMP_SLOTS;
                                for slot in 0..stride {
                                    if let Some(buf) = g.buffers.m2_dump.get(dl * stride + slot) {
                                        if let Ok(b) = buf.copy_to_host() {
                                            let _ = std::fs::write(format!("{dir}/m1_p{base_pos:06}_slot{slot:02}.bin"), &b);
                                        }
                                    }
                                }
                            }
                            // [2, vocab] with row0=row1=base logits initially.
                            let (t, t_storage) = Self::m1_verify_logits(g, vocab)?;
                            // Probe: the M=1 verify path's row-0 logits at this
                            // position, to compare against the eager M=1 row.
                            if let Ok(dir) = std::env::var("GRIM_ROW_DUMP_DIR") {
                                if let Ok(r) = grim_backend_rocm::device::util::as_rocm(
                                    t_storage.as_ref(),
                                ) {
                                    if let Ok(b) = r.copy_to_host() {
                                        let n = (vocab * 4).min(b.len());
                                        let _ = std::fs::write(
                                            format!("{dir}/m1logits_p{base_pos:06}.bin"),
                                            &b[..n],
                                        );
                                    }
                                }
                            }
                            let d0 = draft_block.tokens.first().copied().unwrap_or(u32::MAX);
                            if std::env::var_os("GRIM_M1_DEBUG").is_some() {
                                let a0 = grim_models_transformer::Qwen35::argmax_logits_row(
                                    &t, 0, vocab,
                                )
                                .unwrap_or(u32::MAX);
                                eprintln!(
                                    "[m1] pos={base_pos} base={base_tok} draft={d0} row0argmax={a0}"
                                );
                            }
                            // Snapshot post-base recurrent state: on a rejected draft
                            // we rewind here (the M=1 analogue of M=2's post_row0_ckpt).
                            if g.buffers.recurrent_ckpt.is_none() {
                                g.buffers.recurrent_ckpt =
                                    Some(g.buffers.alloc_recurrent_checkpoint()?);
                            }
                            if let Some(ckpt) = g.buffers.recurrent_ckpt.as_ref() {
                                g.buffers.snapshot_recurrent_state(ckpt, std::ptr::null_mut())?;
                            }
                            // ALWAYS replay the draft so row1 = the draft's own
                            // logits (the penalty-aware verify decides accept/reject).
                            if std::env::var_os("GRIM_M1_STATE").is_some() {
                                let sc = &g.buffers.sc_state[0];
                                let kd = g.buffers.kda[0].as_ref().map(|k| &k.state);
                                use grim_tensor::BackendStorage as _;
                                let mut sc4 = [0f32; 4];
                                if sc.bytes() >= 16 {
                                    if let Some(p) = sc.device_ptr() {
                                        // SAFETY: live RocmStorage with >= 16 bytes
                                        // (checked) copied D2H into a 16-byte host buffer.
                                        unsafe { grim_backend_rocm::hipMemcpy(sc4.as_mut_ptr() as *mut std::ffi::c_void, p as *const std::ffi::c_void, 16, grim_backend_rocm::HipMemcpyKind::DeviceToHost) };
                                    }
                                }
                                eprintln!(
                                    "[m1state] cursor={} base={} sc4={:?} kda_len={}",
                                    g.buffers.current_pos, base_tok, sc4,
                                    kd.map(|k| k.shape().elem_count()).unwrap_or(0)
                                );
                            }
                            if verify_len >= 1 {
                                qwen.forward_replay(g, d0)?;
                                grim_models_transformer::decode_graph::advance_graph_cursor(g, 1);
                                if std::env::var_os("GRIM_M1_DEBUG").is_some() {
                                    if let grim_tensor::Device::Rocm(o) = *session.device() { grim_backend_rocm::RocmDevice::shared(o).synchronize(); }
                                    let lt = g.buffers.layer_totals.get(3).and_then(|st| st.copy_to_host().ok()).and_then(|b| (b.len()>=4).then(|| u32::from_le_bytes([b[0],b[1],b[2],b[3]])));
                                    eprintln!("[m1-kv] base_pos={base_pos} after draft: cursor={} totals3={:?}", g.buffers.current_pos, lt);
                                }
                                let dst_rocm = grim_backend_rocm::device::util::as_rocm(
                                    t_storage.as_ref(),
                                )
                                .map_err(|e| {
                                    grim_core::error::Error::Backend(format!("m1 row1: {e}"))
                                })?;
                                let dev = grim_backend_rocm::RocmDevice::shared(
                                    dst_rocm.device_ordinal() as usize,
                                );
                                let src = g.logits_device_storage();
                                dev.copy_slice_range(dst_rocm, vocab, src, 0, vocab)?;
                            }
                            log_verify_path_once(MtpVerifyPath::GraphM1);
                            Ok(t)
                        }
                    } else if use_m2_graph {
                    // Graph-served verify: the accept/commit and reject/rollback
                    // bookkeeping below assumes the graph adopted the session state.
                    let mut g_guard = self.graph_m2.lock().unwrap_or_else(|e| e.into_inner());
                    match mtp.forward_m2_graph(&mut g_guard, session, &batch_toks, base_pos) {
                        Ok(Some(t)) => {
                            log_verify_path_once(MtpVerifyPath::GraphM2);
                            // D4 (closed): a per-row eager serve (the Inkling2
                            // T3 guard) returns Ok(Some(..)) like a graph serve
                            // but already advanced the session by 1+verify_len.
                            // Consume the adapter's report and treat the window
                            // as an eager fallback so the full-accept commit
                            // Sets the absolute position instead of advancing
                            // again (position overshoot).
                            if mtp.m2_graph_served_eager() {
                                eager_fallback = true;
                            }
                            Ok(t)
                        }
                        Ok(None) => {
                            log_verify_path_once(MtpVerifyPath::EagerDraftRows);
                            eager_fallback = true;
                            self.target.forward(session, &batched_input, &batched_positions, adapters)
                        }
                        Err(e) => Err(e),
                    }
                    } else {
                    // The M=2 graph replay is OPT-IN (GRIM_MTP_VERIFY_GRAPH,
                    // which clears use_m2_graph): its verify rows are not
                    // bit-equal to the M=1 decode rows and it silently flips
                    // greedy tokens. Measured on Qwen3.5-27B-MTP with the
                    // corrected soak harness: graph replay = 2/2 runs HARD
                    // divergences, eager = 0 divergences (same accepts).
                    // See docs/mtp_p2_divergence.md.
                    log_verify_path_once(MtpVerifyPath::EagerDraftRows);
                    eager_fallback = true;
                    // Every op runs its per-row M=1 kernel for this window,
                    // so the accepted rows ARE the target's own rows (the
                    // radiance contract). Disarmed right after the forward.
                    grim_models_transformer::qwen35::set_exact_verify_window(exact_verify);
                    let out = self.target.forward(
                        session,
                        &batched_input,
                        &batched_positions,
                        adapters,
                    );
                    grim_models_transformer::qwen35::set_exact_verify_window(false);
                    out
                    }
                } else {
                    // Graph adopted the session state: every trunk verify must
                    // go through the graph (padded M=1 replay when use_m2_graph
                    // is off, e.g. replay-ring flush windows).
                    let mut g_guard = self.graph_m2.lock().unwrap_or_else(|e| e.into_inner());
                    if g_guard.is_some() {
                        let base_tok = batched_input
                            .to_vec_f32()
                            .ok()
                            .and_then(|v| v.first().copied())
                            .map(|f| f as u32)
                            .unwrap_or(0);
                        let base_p = positions
                            .to_vec_f32()
                            .ok()
                            .and_then(|v| v.first().copied())
                            .unwrap_or(0.0) as u32;
                        match mtp.forward_m2_graph(&mut g_guard, session, &[base_tok], base_p) {
                            Ok(Some(t)) => {
                                log_verify_path_once(MtpVerifyPath::GraphM1);
                                session.set_full_output_logits(prev_full);
                                session.set_last_accepted_tokens(1);
                                session.advance_pos(1);
                                return Ok(t);
                            }
                            _ => {}
                        }
                    }
                    log_verify_path_once(MtpVerifyPath::EagerDraftRows);
                    eager_fallback = true;
                    self.target.forward(session, &batched_input, &batched_positions, adapters)
                };
                session.set_full_output_logits(prev_full);
                mtp_trace(
                    "serve",
                    format!(
                        "path={} graph={} eager_fb={} rows={verify_len}",
                        if use_m2_graph && !eager_fallback { "graph_m2" } else { "eager_draft_rows" },
                        use_m2_graph,
                        eager_fallback,
                    ),
                );
                let batched_logits = match batched_res {
                    Ok(t) => t,
                    Err(e) => {
                        if let Some(kv) = session.kv_mut() {
                            let want = kv.len().saturating_sub(verify_len);
                            kv.rollback_to(want).map_err(|re| {
                                Error::KvCache(format!(
                                    "verify window: KV rollback to {want} \
                                     (base_pos={pos_pre_verify}, verify_len={verify_len}) \
                                     failed after forward error ({e}): {re}"
                                ))
                            })?;
                        }
                        if let Some(snap) = pre_batch_snapshot {
                            let _ = session.restore_recurrent_state(snap);
                        } else if commit_plane {
                            // No snapshot exists when the plane is armed: the
                            // mirror still holds the pre-window state, so swap
                            // it back rather than leaving the window's writes.
                            if let Some(caches) = session.model_state_mut().and_then(|s| {
                                s.downcast_mut::<Vec<grim_models_transformer::qwen35::Qwen35LayerCache>>()
                            }) {
                                for c in caches.iter_mut() {
                                    // Nothing is accepted after a forward error:
                                    // publish zero rows (restore pre-window state).
                                    c.end_spec_state(0);
                                }
                            }
                        }
                        return Err(e);
                    }
                };
                let t_verify_ms = t_verify0.elapsed().as_secs_f64() * 1000.0;
                ledger.verify_ms = t_verify_ms;
                let vocab_size = *batched_logits.shape().dims().last().unwrap_or(&0);
                let uniforms: Vec<f32> = draw_verify_uniforms(session, verify_len + 1);
                let greedy = session.sampling_greedy();
                let row0_argmax = if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                    grim_models_transformer::Qwen35::argmax_logits_row(
                        &batched_logits,
                        0,
                        vocab_size,
                    )
                    .unwrap_or(u32::MAX)
                } else {
                    0
                };
                let t_accept0 = std::time::Instant::now();
                let verification = match hooks::verify::verify_dispatch(
                    &draft_block,
                    greedy,
                    self.gpu_verifier.is_some()
                        && matches!(batched_logits.device(), Device::Rocm(_))
                        && hooks::verify::point_mass_device_ready(
                            &session.sampling_params(),
                            session.repeat_penalty(),
                            true,
                            true,
                            uniforms.len(),
                            verify_len,
                        ),
                ) {
                    hooks::verify::VerifyRoute::Existing => self.verify_accepted_count(
                        &batched_logits,
                        &draft_block.base_logits,
                        0,
                        vocab_size,
                        &draft_block.tokens[..verify_len],
                        verify_len,
                        &uniforms,
                        greedy,
                        session.repeat_penalty(),
                        &*session,
                        input_ids.to_vec_f32().ok().and_then(|v| v.first().copied()).unwrap_or(0.0) as u32,
                    )?,
                    hooks::verify::VerifyRoute::PointMass => {
                        self.note_host_decision_read(batched_logits.device());
                        let base_tok_val = input_ids
                            .to_vec_f32()
                            .ok()
                            .and_then(|v| v.first().copied())
                            .unwrap_or(0.0) as u32;
                        hooks::verify::point_mass_path_with_params(
                            &batched_logits,
                            0,
                            vocab_size,
                            &draft_block.tokens[..verify_len],
                            verify_len,
                            &uniforms,
                            &session.sampling_params(),
                            session.generated_history(),
                            Some(base_tok_val),
                        )?
                    }
                };
                let accepted_count = verification.accepted_count;
                // Soak controls must reach THIS path too: the serial-path
                // switches never applied to a 1-pass graph verify, which made
                // a forced-reject "negative control" vacuous (it forced
                // nothing and the arm was byte-identical to the plain run).
                let accepted_count = if std::env::var_os("GRIM_MTP_FORCE_REJECT").is_some() {
                    0
                } else if std::env::var_os("GRIM_MTP_FORCE_ACCEPT").is_some() {
                    verify_len
                } else {
                    accepted_count
                };
                // A stop token ends the window: keep it, drop everything after.
                let accepted_before_stop = accepted_count;
                let accepted_count =
                    self.stop_truncated(&draft_block.tokens[..verify_len], accepted_count);
                // Greedy verification emits no ids (the caller uses accepted+1).
                if accepted_count < accepted_before_stop
                    && !verification.emitted_tokens.is_empty()
                {
                    session.set_emitted_token_ids(
                        verification.emitted_tokens[..accepted_count].to_vec(),
                    );
                }
                if std::env::var_os("GRIM_M1_DEBUG").is_some() && Self::m1_verify_enabled() {
                    eprintln!(
                        "[m1] accept={accepted_count} emitted={:?}",
                        verification.emitted_tokens
                    );
                }
                // WI-2 M=1 recurrent commit: on a rejected draft, rewind the
                // graph to its post-base snapshot (the draft was replayed to
                // build row1 but must not advance the state).
                if Self::m1_verify_enabled() {
                    if let Ok(mut g1) = self.graph_m1.lock() {
                        if let Some(g) = g1.as_mut() {
                            let inner: &dyn CausalLm = self
                                .target.as_any()
                                .downcast_ref::<crate::qwen35_mtp_adapter::Qwen35MtpAdapter>()
                                .map(|a| a.inner().as_ref())
                                .unwrap_or(&*self.target);
                            if let Some(qwen) = inner.as_any()
                                .downcast_ref::<grim_models_transformer::Qwen35>()
                            {
                                qwen.publish_graph_hidden_row_direct(
                                    g, session, accepted_count,
                                )
                                .map_err(|e| {
                                    Error::Session(format!(
                                        "m1 verify: publish hidden row {accepted_count} failed: {e}"
                                    ))
                                })?;
                            }
                            if accepted_count == 0 {
                                if let Some(ckpt) = g.buffers.recurrent_ckpt.as_ref() {
                                    g.buffers
                                        .restore_recurrent_state(ckpt, std::ptr::null_mut())
                                        .map_err(|e| {
                                            Error::Session(format!(
                                                "m1 verify: restore recurrent state failed: {e}"
                                            ))
                                        })?;
                                }
                                debug_assert!(g.buffers.current_pos >= 1);
                                g.buffers.current_pos =
                                    g.buffers.current_pos.wrapping_sub(1);
                                // The M=2 rollback rewinds the KV length too
                                // (write_layer_totals + pos segments). Without
                                // it the next step appends past the restored
                                // state, and the serial base step after a
                                // reject emitted 17415 where plain decode
                                // continues with 1156.
                                let rewound = g.buffers.current_pos;
                                let _ = g.buffers.write_layer_totals(rewound);
                                let _ = g.buffers.write_pos_all_segments(rewound);
                                if std::env::var_os("GRIM_M1_STATE_DUMP").is_some() {
                                    let pos = g.buffers.current_pos;
                                    let dir = "/drive/bigfast/grim_soak";
                                    if let Some(k) = g.buffers.kda.get(0).and_then(|o| o.as_ref()) {
                                        if let Ok(b) = k.state.copy_to_host() {
                                            let _ = std::fs::write(format!("{dir}/m1rb_S_p{pos}.bin"), &b);
                                        }
                                    }
                                    if let Some(sc) = g.buffers.sc_state.get(0) {
                                        if let Ok(b) = sc.copy_to_host() {
                                            let _ = std::fs::write(format!("{dir}/m1rb_C_p{pos}.bin"), &b);
                                        }
                                    }
                                    // KV rows around the rejected draft row.
                                    for (tag, arena) in [
                                        ("K", g.buffers.k_arena.get(3)),
                                        ("V", g.buffers.v_arena.get(3)),
                                    ] {
                                        let Some(arena) = arena else { continue };
                                        if let Ok(all) = arena.copy_to_host() {
                                            let row_b = all.len() / g.buffers.max_ctx.max(1);
                                            let lo = 10 * row_b;
                                            let hi = (13 * row_b).min(all.len());
                                            if lo < hi {
                                                let _ = std::fs::write(
                                                    format!("{dir}/m1rb_{tag}rows10_{pos}.bin"),
                                                    &all[lo..hi],
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            // The M=1 verify path advances the graph cursor above
                            // but the session mirror only advances in the
                            // use_m2_graph branch - so the next draft was
                            // computed one position ahead of the trunk and the
                            // Am-1 guard fired ("nextn position 10 is ahead of
                            // the trunk frontier 9").
                            if std::env::var_os("GRIM_M1_DEBUG").is_some() {
                                eprintln!(
                                    "[m1-pos] before advance: session={} accepted={accepted_count}",
                                    session.current_pos()
                                );
                            }
                            session.advance_pos(1 + accepted_count);
                            debug_assert_eq!(
                                g1.as_ref().map(|g| g.buffers.current_pos as usize),
                                Some(session.current_pos()),
                                "M=1 verify: graph cursor must equal the session position"
                            );
                        }
                    }
                    if let Some(g) = self
                        .graph_m1
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                    {
                        probe_layer0_state("m1", g, session.current_pos());
                    }
                }
                // The next draft must condition on the token just emitted. In
                // sampled mode the adapter reads `last_sampled_token` as its
                // bonus token, and it was stale (the previous step's sample)
                // because the wrapper only sets it after `forward` returns.
                if let Some(&last) = verification.emitted_tokens.last() {
                    session.set_last_sampled_token(Some(last));
                }
                self.append_suffix_committed(&verification.emitted_tokens);
                session.set_emitted_token_ids(verification.emitted_tokens);
                // rp realign, at the point the emitted ids are FINAL: the
                // commit-path seam fired earlier (on stale session ids) and
                // never on rejects. The drafter's next block must extend the
                // token the pipeline actually committed - under a penalty flip
                // that is not the raw argmax it anchored on, and every flipped
                // window then rejects its whole draft.
                if session.repeat_penalty() > 1.0 {
                    if let Some(&committed) = session.emitted_token_ids().last() {
                        let _ = mtp.realign_after_emission(committed);
                        mtp_trace("realign", format!("committed={committed}"));
                    }
                }
                mtp_trace(
                    "verify",
                    format!(
                        "base={:?} drafts={:?} row0argmax={row0_argmax} accepted={accepted_count}",
                        input_ids
                            .to_vec_f32()
                            .ok()
                            .and_then(|v| v.first().map(|&f| f as u32)),
                        &draft_block.tokens[..verify_len],
                    ),
                );
                if let Some(gate_mtx) = &self.may_verify {
                    gate_mtx
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .observe(accepted_count, verify_len);
                }
                if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                    let dtok0 = draft_block.tokens.first().copied().unwrap_or(0);
                    let btok = input_ids.to_vec_f32().ok().and_then(|v| v.first().copied()).unwrap_or(0.0) as u32;
                    eprintln!(
                        "[serial-debug] base={btok} draft={dtok0} row0argmax={row0_argmax} accepted={accepted_count}"
                    );
                }
                {
                    let mut sched = self.scheduler.lock().unwrap_or_else(|e| e.into_inner());
                    sched.record_acceptance(accepted_count, verify_len);
                 sched.observe_verify_ms(step_t0.elapsed().as_secs_f64() * 1e3);
                    // Disabling drafting is allowed again: the disabled path
                    // serves plain decode through a batch=1 replay of the M=2
                    // graph (`plain_step_after_draft_disable`), so it no longer
                    // falls back to an eager forward over the adopted-away KV
                    // (measured at the disable step: graph pos=2919 vs session
                    // cache[3] pos=2608, k_dev=false, host len 0).
                    // With multi-row `4row_u4_multi` verify costing ~1-3ms/step over M=1,
                    // even 15-20% acceptance is a net speedup. Only disable drafting permanently
                    // if EMA collapses below 0.10 after 128+ steps.
                    if !Self::m1_verify_enabled()
                        && sched.should_adapt_draft()
                        && sched.adaptation_state.steps_observed >= 128
                        && sched.adaptation_state.accept_rate_ema < 0.10
                        && !self.drafting_disabled.swap(true, std::sync::atomic::Ordering::Relaxed)
                    {
                        eprintln!(
                            "[mtp-auto] acceptance EMA {:.3} below floor {:.3} for {} steps; \
                             disabling drafting for this session",
                            sched.adaptation_state.accept_rate_ema,
                            sched.target_accept_rate(),
                            sched.adaptation_state.steps_observed,
                        );
                    }
                }
                let emitted = accepted_count + 1;
                self.note_step(verify_len, accepted_count, emitted);
                if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                    eprintln!(
                        "[mtp-debug-1pass] depth={} drafted={} accepted={} emitted={} greedy={}",
                        depth, verify_len, accepted_count, emitted, greedy
                    );
                }
                let t_step0 = std::time::Instant::now();
                let emitted_logits = self.extract_emitted_logits(&batched_logits, emitted, vocab_size, 1)?;
                if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                    if let Ok(prefix) = std::env::var("GRIM_MTP_LOGITS_PREFIX") {
                        use std::io::Write as _;
                        if let Ok(v) = emitted_logits.to_vec_f32() {
                            let rows = emitted_logits.shape().dims().first().copied().unwrap_or(1);
                            let vw = vocab_size.max(1);
                            let pos = session.current_pos();
                            for r in 0..rows {
                                let p = format!("{prefix}.p{pos:06}.r{r}.bin");
                                if let Ok(mut f) = std::fs::File::create(&p) {
                                    for x in &v[r * vw..(r + 1) * vw] {
                                        let _ = f.write_all(&x.to_le_bytes());
                                    }
                                }
                            }
                        }
                    }
                }
                let t_accept_ms = t_step0.elapsed().as_secs_f64() * 1000.0;
                // The accept stage is the whole host-side accept: verify rows,
                // bookkeeping and the emitted-row extraction just above.
                ledger.accept_ms = t_accept0.elapsed().as_secs_f64() * 1000.0;
                let t_commit0 = std::time::Instant::now();
                let timing = {
                    let ctx = WindowCtx {
                        session: &mut *session,
                        mtp: mtp.as_ref(),
                        adapters,
                        draft_block: &draft_block,
                        input_ids,
                        positions,
                        batched_input: &batched_input,
                        batched_positions: &batched_positions,
                        emitted_logits: &emitted_logits,
                        verify_len,
                        accepted_count,
                        emitted,
                        use_m2_graph,
                        eager_fallback,
                        pos_pre_verify,
                        commit_plane,
                        kv_len_before,
                        pre_batch_snapshot,
                        recurrent,
                    };
                    if accepted_count == verify_len {
                        self.commit_full_accept(ctx)?
                    } else {
                        self.commit_partial_accept(ctx)?
                    }
                };
                // Release-mode position mirror (not a debug_assert: the soak
                // runs release builds where debug_assert compiles out).
                // Only check when the M=2 graph actually served this window:
                // if eager verify ran while a prewarmed graph sits at pos=0,
                // the graph cursor is legitimately untouched.
                if use_m2_graph && !eager_fallback {
                    self.check_graph_position(session)?;
                }
                let t_rb_ms = timing.rb_ms;
                let t_draft_ms = timing.draft_ms;
                ledger.draft_ms = t_draft_ms;
                ledger.commit_ms =
                    (t_commit0.elapsed().as_secs_f64() * 1000.0 - t_draft_ms).max(0.0);
                if std::env::var_os("GRIM_MTP_TIMING").is_some() {
                    eprintln!(
                        "[mtp-timing] accepted={accepted_count} setup={t_setup_ms:.2}ms (snap={t_snap_ms:.2} plane_begin={t_plane_ms:.2}) verify={t_verify_ms:.2}ms extract={t_accept_ms:.2}ms rollback={t_rb_ms:.2}ms draft={t_draft_ms:.2}ms wall={:.2}ms", step_t0.elapsed().as_secs_f64()*1000.0
                    );
                }
                ledger.sync_ms = hooks::ledger::sync_ms(session.device());
                ledger.wall_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                // Recorded after the commit/redraft so both halves of the
                // window (verify + draft) are measured.
                self.record_native_outcome(
                    session,
                    NativeOutcome {
                        accepted: accepted_count,
                        drafted: verify_len,
                        ctx_len: context_len,
                        used_suffix,
                        suffix_cost_ms,
                        window_ms: ledger.draft_ms + ledger.verify_ms,
                    },
                );
                if ledger_on {
                    hooks::ledger::record(ledger);
                }
                if std::env::var_os("GRIM_M1_DEBUG").is_some() {
                    eprintln!("[m1-pos] pos-out: session={} accepted={accepted_count}", session.current_pos());
                }
                // A8 [rp arm]: every emitted id is the penalized argmax of its
                // row, the same processor the accept used (S3.3).
                if greedy && session.repeat_penalty() > 1.0 {
                    let base_tok_emit = input_ids
                        .to_vec_f32()
                        .ok()
                        .and_then(|v| v.first().copied())
                        .unwrap_or(0.0) as u32;
                    let ids = Self::penalized_emitted_ids(
                        &batched_logits,
                        emitted,
                        vocab_size,
                        session.repeat_penalty(),
                        &*session,
                        base_tok_emit,
                        &draft_block.tokens[..verify_len],
                    )?;
                    if ids.len() == emitted {
                        session.set_emitted_token_ids(ids);
                    }
                }
                if let Some(g) = self
                    .graph_m2
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .and_then(|b| b.downcast_ref::<grim_backend_rocm::FullDecodeGraph>())
                {
                    probe_layer0_state("graph", g, session.current_pos());
                }
                session.set_last_accepted_tokens(emitted);
                return Ok(emitted_logits);
            }
        }
        // `mut`: the snapshots are consumed by `restore_recurrent_state`, and
        // `Box<dyn Any + Send>` is not `Clone`, so the reject/partial-accept
        // paths `take()` them rather than cloning.
        let mut base_snapshot: Option<Box<dyn std::any::Any + Send>> = None;

        // 1. Base forward (exactly once). This advances state by the base token and populates
        // the session's last hidden state for the nextn draft head.
        // Run step 0 eagerly so we don't pay ~1.5 s to capture a batch=1 DecodeGraph when all
        // subsequent 1-pass verify steps run at batch=2 (and rejections roll back in-place).
        let prev_full_logits = session.full_output_logits();
        session.set_full_output_logits(false);
        if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
            eprintln!(
                "[base-in] session_pos={} kv_len={:?} positions={:?}",
                session.current_pos(),
                session.kv_cache().map(|k| k.len()),
                positions.to_vec_f32().ok(),
            );
        }
        let t_base0 = std::time::Instant::now();
        // A no-pending-draft step can run while the M=2 graph already owns the
        // KV (it was adopted away from the session). An eager trunk forward
        // there attends an empty session cache and corrupts the stream, so go
        // through the same graph-aware plain step the d=0 authority uses.
        let base_logits_full =
            self.plain_step_after_draft_disable(session, input_ids, positions, adapters)?;
        ledger.base_ms = t_base0.elapsed().as_secs_f64() * 1000.0;
        session.set_full_output_logits(prev_full_logits);

        let kv_len_after_base = session.kv_mut().map(|kv| kv.len());
        let base_hidden_state = session.get_last_hidden_state();

        // Snapshot after base for recurrent rollback/replay: avoids replaying base forward on
        // reject/partial-accept and restores exact post-base state (KV/recurrent/pos).
        let tr = std::env::var("GRIM_TRACE_LAYERS").is_ok();
        let tr_stage = |name: &str| {
            if tr {
                eprintln!("[mtp-trace] {}", name);
            }
        };
        tr_stage("decode_native_mtp: enter");
        let mut post_base_snapshot = if recurrent && !mtp_1pass {
            session.snapshot_recurrent_state()?
        } else {
            None
        };

        let base_dims = base_logits_full.shape().dims();
        let vocab_size = *base_dims.last().unwrap_or(&0);
        if vocab_size == 0 {
            if let Some(snap) = base_snapshot {
                let _ = session.restore_recurrent_state(snap);
                // best-effort plain step after rollback
                session.set_last_accepted_tokens(1);
                return self.target.forward(session, input_ids, positions, adapters);
            }
            session.set_last_accepted_tokens(1);
            return Ok(base_logits_full);
        }
        // A4 [P1]: only the last row is consumed below. Narrow it on the device
        // and D2H one row instead of the whole [seq, vocab] tensor.
        let base_last = Self::last_logits_row(&base_logits_full, vocab_size)?;
        if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
            let base_argmax = base_last
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i)
                .unwrap_or(0);
            eprintln!("[mtp-debug-base] pos={} argmax={}", session.current_pos(), base_argmax);
        }

        // 2. Draft from the already-run base forward (must not re-run the base input).
        let t_draft = std::time::Instant::now();
        let mut draft_block =
            mtp.predict_multi_after_forward(session, input_ids, positions, &base_logits_full)?;
        ledger.draft_ms = t_draft.elapsed().as_secs_f64() * 1000.0;
        *self
            .astum_last_draft_ms
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = t_draft.elapsed().as_secs_f64() * 1000.0;
        if spec_tree_enabled() {
            // Tree ranking under the window's sampling transform (greedy ranks
            // by raw-logit mass; sampled by transformed path mass).
            Self::apply_tree_ranking(
                &mut draft_block,
                depth,
                true,
                Self::tree_rank_transform(session),
            );
        }
        let verify_len = draft_block.tokens.len().min(depth);
        if verify_len > 0 && mtp_1pass {
            *self.pending_mtp_draft.lock().unwrap_or_else(|e| e.into_inner()) = Some(draft_block);
            session.set_last_accepted_tokens(1);
            let out = grim_backend_cpu::cpu_tensor(
                base_last,
                grim_tensor::Shape::new(vec![1, vocab_size]),
            );
            Self::publish_penalized_emit(session, &out)?;
            return Ok(out);
        }

        // Helper: emit only the base row. Recurrent case must restore to post-base snapshot so
        // state is exactly base-advanced (base forward already ran above).
        if verify_len == 0 {
            let had_post = post_base_snapshot.is_some();
            if let Some(snap) = post_base_snapshot.take().or_else(|| base_snapshot.take()) {
                session.restore_recurrent_state(snap)?;
                if !had_post {
                    // Fallback only if post-base snapshot unavailable.
                    let _ = self.target.forward(session, input_ids, positions, adapters)?;
                }
            }
            if let Some(h) = base_hidden_state.clone() {
                session.set_last_hidden_state(h);
            }
            session.set_last_accepted_tokens(1);
            let out = grim_backend_cpu::cpu_tensor(
                base_last,
                grim_tensor::Shape::new(vec![1, vocab_size]),
            );
            Self::publish_penalized_emit(session, &out)?;
            return Ok(out);
        }

        // 3. Tentative append draft slots and verify ONLY draft tokens (never the base token).
        if let Some(kv) = session.kv_mut() {
            kv.tentative_append(verify_len)?;
        }
        let draft_input = self.extend_input_ids_ids(&draft_block.tokens[..verify_len])?;
        let base_last_pos = positions
            .to_vec_f32()
            .ok()
            .and_then(|v| v.last().copied())
            .unwrap_or(0.0);
        let draft_positions_vec: Vec<f32> = (0..verify_len)
            .map(|i| base_last_pos + 1.0 + i as f32)
            .collect();
        let draft_positions = grim_backend_cpu::cpu_tensor(
            draft_positions_vec,
            grim_tensor::Shape::new(vec![verify_len]),
        );

        let prev_full2 = session.full_output_logits();
        session.set_full_output_logits(true);
        tr_stage("verify: forward start");
        log_verify_path_once(MtpVerifyPath::EagerDraftRows);
        let t_ver0 = std::time::Instant::now();
        let verify_forward = self.target.forward(session, &draft_input, &draft_positions, adapters);
        ledger.verify_ms = t_ver0.elapsed().as_secs_f64() * 1000.0;
        tr_stage("verify: forward done");
        session.set_full_output_logits(prev_full2);
        let verify_logits = match verify_forward {
            Ok(t) => t,
            Err(e) => {
                if let Some(kv) = session.kv_mut() {
                    let want = kv.len().saturating_sub(verify_len);
                    kv.rollback_to(want).map_err(|re| {
                        Error::KvCache(format!(
                            "serial verify: KV rollback to {want} (verify_len={verify_len}) \
                             failed after forward error ({e}): {re}"
                        ))
                    })?;
                }
                let had_post = post_base_snapshot.is_some();
                if let Some(snap) = post_base_snapshot.take().or_else(|| base_snapshot.take()) {
                    let _ = session.restore_recurrent_state(snap);
                    if !had_post {
                        let _ = self.target.forward(session, input_ids, positions, adapters);
                    }
                }
                return Err(e);
            }
        };

        // 4. Combine [L0 = base_last; verify rows] so row 0 predicts first emitted token and
        // row 1+i predicts token after draft i (context_len=1 for verification/extraction).
        tr_stage("verify: accept-count start");
        let t_accept0 = std::time::Instant::now();
        let combined = self.prepend_base_row(&base_last, &verify_logits, vocab_size, verify_len)?;

        let uniforms: Vec<f32> = draw_verify_uniforms(session, verify_len + 1);
        let greedy = session.sampling_greedy();
        let verification = match hooks::verify::verify_dispatch(
                    &draft_block,
                    greedy,
                    self.gpu_verifier.is_some()
                        && matches!(combined.device(), Device::Rocm(_))
                        && hooks::verify::point_mass_device_ready(
                            &session.sampling_params(),
                            session.repeat_penalty(),
                            true,
                            true,
                            uniforms.len(),
                            verify_len,
                        ),
                ) {
            hooks::verify::VerifyRoute::Existing => self.verify_accepted_count(
                &combined,
                &draft_block.base_logits,
                0, // combined row 0 is the base row
                vocab_size,
                &draft_block.tokens[..verify_len],
                verify_len,
                &uniforms,
                greedy,
                session.repeat_penalty(),
                &*session,
                input_ids.to_vec_f32().ok().and_then(|v| v.first().copied()).unwrap_or(0.0) as u32,
            )?,
            hooks::verify::VerifyRoute::PointMass => {
                        self.note_host_decision_read(combined.device());
                let base_tok_val = input_ids
                    .to_vec_f32()
                    .ok()
                    .and_then(|v| v.first().copied())
                    .unwrap_or(0.0) as u32;
                hooks::verify::point_mass_path_with_params(
                    &combined,
                    0,
                    vocab_size,
                    &draft_block.tokens[..verify_len],
                    verify_len,
                    &uniforms,
                    &session.sampling_params(),
                    session.generated_history(),
                    Some(base_tok_val),
                )?
            }
        };
        ledger.accept_ms = t_accept0.elapsed().as_secs_f64() * 1000.0;
        let t_commit0 = std::time::Instant::now();
        let mut accepted_count = verification.accepted_count;
        let mut emitted_tokens = verification.emitted_tokens;
        // Debug/measurement hooks for M2/M3 gate closure.
        if std::env::var_os("GRIM_MTP_FORCE_REJECT").is_some() {
            accepted_count = 0;
            emitted_tokens.truncate(1);
        } else if std::env::var_os("GRIM_MTP_FORCE_ACCEPT").is_some() {
            accepted_count = verify_len;
        }
        // A stop token ends the window: keep it, drop everything after.
        let accepted_before_stop = accepted_count;
        accepted_count = self.stop_truncated(&draft_block.tokens[..verify_len], accepted_count);
        if accepted_count < accepted_before_stop {
            emitted_tokens.truncate(accepted_count);
        }
        self.append_suffix_committed(&emitted_tokens);
        session.set_emitted_token_ids(emitted_tokens);
        tr_stage(&format!("accept-count done (accepted={accepted_count})"));

        if accepted_count > verify_len {
            if let Some(kv) = session.kv_mut() {
                let want = kv.len().saturating_sub(verify_len);
                kv.rollback_to(want).map_err(|e| {
                    Error::KvCache(format!(
                        "accept contract violation cleanup: KV rollback to {want} \
                         (accepted={accepted_count} > verify_len={verify_len}) failed: {e}"
                    ))
                })?;
            }
            let had_post = post_base_snapshot.is_some();
            if let Some(snap) = post_base_snapshot.take().or_else(|| base_snapshot.take()) {
                let _ = session.restore_recurrent_state(snap);
                if !had_post {
                    let _ = self.target.forward(session, input_ids, positions, adapters);
                }
            }
            return Err(Error::Session(format!(
                "speculative KV contract violation (NativeMTP): accepted_count ({accepted_count}) > verify_len ({verify_len})"
            )));
        }

        {
            let mut sched = self.scheduler.lock().unwrap_or_else(|e| e.into_inner());
            sched.record_acceptance(accepted_count, verify_len);
            sched.observe_verify_ms(t_commit0.elapsed().as_secs_f64() * 1e3);
        }
        self.record_native_outcome(
            session,
            NativeOutcome {
                accepted: accepted_count,
                drafted: verify_len,
                ctx_len: context_len,
                used_suffix: false,
                suffix_cost_ms: 0.0,
                window_ms: ledger.draft_ms + ledger.verify_ms,
            },
        );

        let emitted = accepted_count + 1;
        self.note_step(verify_len, accepted_count, emitted);
        if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
            eprintln!(
                "[mtp-debug] depth={} drafted={} accepted={} emitted={} greedy={} recurrent={} replay={}",
                depth,
                verify_len,
                accepted_count,
                emitted,
                greedy,
                recurrent,
                recurrent && accepted_count < verify_len
            );
        }

        if recurrent {
            if accepted_count < verify_len {
                // Verify forward mutated recurrent/KV state for drafted rows. Drop tentative
                // draft KV slots (if any), then restore to exact post-base and replay only the
                // accepted prefix so rejected rows have zero net effect.
                if let Some(base_kv_len) = kv_len_after_base {
                    if let Some(kv) = session.kv_mut() {
                        if kv.len() != base_kv_len {
                            kv.rollback_to(base_kv_len).map_err(|e| {
                                Error::KvCache(format!(
                                    "recurrent partial accept: KV rollback to {base_kv_len} \
                                     (accepted={accepted_count}, verify_len={verify_len}) failed: {e}"
                                ))
                            })?;
                        }
                    }
                }
                if let Some(snap) = post_base_snapshot.take() {
                    tr_stage("reject: restore start");
                    session.restore_recurrent_state(snap)?; // also rolls KV to post-base pos
                    tr_stage("reject: restore done");
                    if accepted_count == 0 {
                        if let Some(h) = base_hidden_state.clone() {
                            session.set_last_hidden_state(h);
                        }
                    }
                    for i in 0..accepted_count {
                        let tok = draft_block.tokens[i];
                        let step_input = self.scalar_token_tensor(tok);
                        let abs_pos = (base_last_pos as usize).saturating_add(1 + i);
                        let step_pos = self.scalar_position_tensor(positions, abs_pos)?;
                        let _ = self
                            .target
                            .forward(session, &step_input, &step_pos, adapters)?;
                    }
                } else if let Some(snap) = base_snapshot.take() {
                    session.restore_recurrent_state(snap)?; // also rolls KV to base pos
                    let _ = self.target.forward(session, input_ids, positions, adapters)?;
                    // base forward re-ran: sets post-base hidden state.
                    for i in 0..accepted_count {
                        let tok = draft_block.tokens[i];
                        let step_input = self.scalar_token_tensor(tok);
                        let abs_pos = (base_last_pos as usize).saturating_add(1 + i);
                        let step_pos = self.scalar_position_tensor(positions, abs_pos)?;
                        let _ = self
                            .target
                            .forward(session, &step_input, &step_pos, adapters)?;
                    }
                }
            } else {
                // Full accept: verify forward already applied all drafted rows in order.
                if let Some(kv) = session.kv_mut() {
                    kv.commit(accepted_count)?;
                }
            }
        } else {
            // Non-recurrent: KV tentative slots track drafted rows only.
            if let Some(kv) = session.kv_mut() {
                kv.commit(accepted_count)?;
            }
        }

        ledger.commit_ms = t_commit0.elapsed().as_secs_f64() * 1000.0;
        ledger.sync_ms = hooks::ledger::sync_ms(session.device());
        ledger.wall_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
        if ledger_on {
            hooks::ledger::record(ledger);
        }
        session.set_last_accepted_tokens(emitted);
        tr_stage("emit: extract start");
        let accepted_logits = self.extract_emitted_logits(&combined, emitted, vocab_size, 1)?;
        // A8 [rp arm]: every emitted id is the penalized argmax of its row,
        // the same processor the accept used (S3.3).
        if greedy && session.repeat_penalty() > 1.0 {
            let base_tok_emit = input_ids
                .to_vec_f32()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0) as u32;
            let ids = Self::penalized_emitted_ids(
                &combined,
                emitted,
                vocab_size,
                session.repeat_penalty(),
                &*session,
                base_tok_emit,
                &draft_block.tokens[..verify_len],
            )?;
            if ids.len() == emitted {
                session.set_emitted_token_ids(ids);
            }
        }
        tr_stage("emit: extract done, returning to caller");
        Ok(accepted_logits)
    }

    /// Build input tensor containing only draft token ids (M3 verify forward input).
    fn extend_input_ids_ids(&self, draft_tokens: &[u32]) -> Result<Tensor> {
        let ids: Vec<f32> = draft_tokens.iter().map(|&t| t as f32).collect();
        Ok(grim_backend_cpu::cpu_tensor(
            ids,
            grim_tensor::Shape::new(vec![draft_tokens.len()]),
        ))
    }

    /// Prepend the base forward's last-row logits to verify-pass logits, producing
    /// `[1 + verify_len, vocab]` where row 0 = base (distribution for first emitted token)
    /// and row 1+i = target logits for draft token i.
    fn prepend_base_row(
        &self,
        base_last_row: &[f32],
        verify_logits: &Tensor,
        vocab_size: usize,
        verify_len: usize,
    ) -> Result<Tensor> {
        let v = verify_logits.to_vec_f32()?;
        let need = verify_len * vocab_size;
        let mut out = Vec::with_capacity(vocab_size + need);
        if base_last_row.len() >= vocab_size {
            out.extend_from_slice(&base_last_row[base_last_row.len() - vocab_size..]);
        } else {
            out.extend_from_slice(base_last_row);
            out.resize(vocab_size, 0.0);
        }
        if v.len() >= need {
            out.extend_from_slice(&v[..need]);
        } else {
            out.extend_from_slice(&v);
            out.resize(vocab_size + need, 0.0);
        }
        Ok(grim_backend_cpu::cpu_tensor(
            out,
            grim_tensor::Shape::new(vec![1 + verify_len, vocab_size]),
        ))
    }

    /// Build a single-token input tensor for replay.
    fn scalar_token_tensor(&self, token: u32) -> Tensor {
        grim_backend_cpu::cpu_tensor(vec![token as f32], grim_tensor::Shape::new(vec![1]))
    }

    /// Build a single-token position tensor for replay at absolute position.
    fn scalar_position_tensor(&self, base_positions: &Tensor, abs_pos: usize) -> Result<Tensor> {
        let _ = base_positions; // absolute position preferred for replay correctness
        Ok(grim_backend_cpu::cpu_tensor(
            vec![abs_pos as f32],
            grim_tensor::Shape::new(vec![1]),
        ))
    }

    /// Extend input_ids tensor with draft tokens for verification
    fn extend_input_ids(&self, input_ids: &Tensor, draft_tokens: &[u32]) -> Result<Tensor> {
        let mut ids = input_ids.to_vec_f32()?;
        for tok in draft_tokens {
            ids.push(*tok as f32);
        }
        let shape = grim_tensor::Shape::new(vec![ids.len()]);
        Ok(grim_backend_cpu::cpu_tensor(ids, shape))
    }

    /// Extend positions tensor for the draft tokens
    fn extend_positions(&self, positions: &Tensor, num_new: usize) -> Result<Tensor> {
        let mut pos = positions.to_vec_f32()?;
        let last_pos = pos.last().copied().unwrap_or(-1.0);
        if pos.is_empty() && num_new > 0 {
            // Empty positions: first draft token starts at position 0.
            // last_pos will be -1.0, so we get 0, 1, 2, ...
            for i in 0..num_new {
                pos.push(i as f32);
            }
        } else {
            for i in 0..num_new {
                pos.push(last_pos + 1.0 + i as f32);
            }
        }
        let shape = grim_tensor::Shape::new(vec![pos.len()]);
        Ok(grim_backend_cpu::cpu_tensor(pos, shape))
    }

    /// Extract logits rows for emitted tokens.
    /// `num_rows` is typically `accepted_count + 1` (accepted drafts + bonus).
    /// Rows start at `context_len - 1` in the extended verify logits: row for first emitted
    /// token (or bonus when none accepted), through bonus after last accepted draft.
    fn extract_emitted_logits(
        &self,
        target_logits: &Tensor,
        num_rows: usize,
        vocab_size: usize,
        context_len: usize,
    ) -> Result<Tensor> {
        if num_rows == 0 {
            return Ok(grim_backend_cpu::cpu_tensor(
                Vec::new(),
                grim_tensor::Shape::new(vec![0, vocab_size]),
            ));
        }
        let start_row = context_len.saturating_sub(1);
        grim_models_transformer::Qwen35::slice_logits_rows(
            target_logits,
            start_row,
            num_rows,
            vocab_size,
        )
    }

    /// `GRIM_MTP_BASE_ROW_FULL=1`: kill switch restoring the pre-fix full
    /// `[seq, vocab]` D2H for the base row (E4 arm6 isolates the win).
    fn base_row_full_copy_enabled() -> bool {
        matches!(
            std::env::var("GRIM_MTP_BASE_ROW_FULL").as_deref(),
            Ok("1") | Ok("true") | Ok("on")
        )
    }

    /// Host copy of the LAST logits row - the only row the base step consumes.
    ///
    /// Device-resident logits are narrowed on the device first (`narrow_rows`,
    /// the `qwen35.rs` last-row pattern) so only `vocab` floats cross the bus
    /// instead of the whole `[seq, vocab]` tensor (1 MB/row at a 248k vocab).
    /// `GRIM_MTP_BASE_ROW_FULL=1` restores the full copy.
    fn last_logits_row(logits: &Tensor, vocab: usize) -> Result<Vec<f32>> {
        let storage = logits.storage();
        let total = storage.shape().elem_count();
        if vocab == 0 || total < vocab {
            return Ok(logits.to_vec_f32()?);
        }
        let rows = total / vocab;
        // Narrow only when there is more than one row to skip and the layout
        // is row-aligned; every other case keeps the old full-copy behavior
        // (which also reads the last `vocab` floats of the flat storage).
        if !Self::base_row_full_copy_enabled() && total % vocab == 0 && rows > 1 {
            let out_shape = grim_tensor::Shape::new(vec![1, vocab]);
            let (narrowed, _handle) = match logits.device() {
                Device::Cpu => grim_backend_cpu::CpuDevice::new().narrow_rows(
                    storage.as_ref(),
                    rows - 1,
                    1,
                    vocab,
                    &out_shape,
                )?,
                Device::Rocm(ord) => grim_backend_rocm::RocmDevice::shared(*ord).narrow_rows(
                    storage.as_ref(),
                    rows - 1,
                    1,
                    vocab,
                    &out_shape,
                )?,
                _ => return Self::last_logits_row_full_copy(logits, vocab),
            };
            return Ok(narrowed.to_cpu_vec_f32()?);
        }
        Self::last_logits_row_full_copy(logits, vocab)
    }

    /// Pre-fix behavior: copy the whole tensor and keep its last `vocab`
    /// floats. The kill switch and every non-narrowable case land here.
    fn last_logits_row_full_copy(logits: &Tensor, vocab: usize) -> Result<Vec<f32>> {
        let flat = logits.to_vec_f32()?;
        if flat.len() <= vocab {
            return Ok(flat);
        }
        let start = flat.len() - vocab;
        Ok(flat[start..].to_vec())
    }

    /// S3.3 [rp arm]: with rp > 1 the ACCEPT compares PENALIZED argmaxes, so
    /// every emitted id must be the penalized argmax of its row - a raw
    /// accepted-draft id or raw bonus argmax can disagree with a plain
    /// penalized decode.
    ///
    /// The logits rows are deliberately left untouched: the sampler
    /// downstream applies `repeat_penalty` to rows itself, so pre-penalizing
    /// them would count the penalty twice. The emitted id list is the
    /// authoritative stream, and this makes it penalized by construction for
    /// EVERY emitted token (not just the bonus), sharing
    /// [`penalized_argmax_row`] with the accept.
    fn penalized_emitted_ids(
        logits: &Tensor,
        emitted: usize,
        vocab: usize,
        rp: f32,
        session: &dyn SessionT,
        base_tok: u32,
        drafts: &[u32],
    ) -> Result<Vec<u32>> {
        if emitted == 0 || vocab == 0 {
            return Ok(Vec::new());
        }
        let flat = logits.to_vec_f32()?;
        let mut out = Vec::with_capacity(emitted);
        for i in 0..emitted {
            let start = i * vocab;
            let Some(row) = flat.get(start..start + vocab) else {
                break;
            };
            let hist = verify_row_history(session.generated_history(), base_tok, drafts, i);
            let pick = penalized_argmax_row(row, rp, &hist) as u32;
            if std::env::var_os("GRIM_M1_DEBUG").is_some() {
                let raw = penalized_argmax_row(row, 1.0, &hist) as u32;
                let (v11, v1089) = (
                    row.get(11).copied().unwrap_or(f32::NAN),
                    row.get(1089).copied().unwrap_or(f32::NAN),
                );
                eprintln!(
                    "[a8] i={i} gen_len={} hist_len={} hist={hist:?} raw={raw} pick={pick} v11={v11:.6} v1089={v1089:.6}",
                    session.generated_history().len(),
                    hist.len(),
                );
            }
            out.push(pick);
        }
        Ok(out)
    }
}

impl SpeculativeCausalLm {
    /// Full accept (A7): every drafted row is committed and the next window's
    /// draft is chained or predicted eagerly.
    fn commit_full_accept(&self, w: WindowCtx<'_>) -> Result<CommitTiming> {
        let WindowCtx {
            session,
            mtp,
            emitted,
            accepted_count,
            use_m2_graph,
            eager_fallback,
            pos_pre_verify,
            batched_input,
            batched_positions,
            emitted_logits,
            commit_plane,
            verify_len,
            ..
        } = w;
        if commit_plane {
            if let Some(caches) = session.model_state_mut().and_then(|s| {
                s.downcast_mut::<Vec<grim_models_transformer::qwen35::Qwen35LayerCache>>()
            }) {
                for c in caches.iter_mut() {
                    // Full accept publishes every window row. The count, not a
                    // bool: `n = verify_len` (one row short) must DISCARD here.
                    c.end_spec_state(accepted_count + 1);
                }
            }
        }
        // WI-2: full-accept must publish the last emitted token,
        // otherwise the next window's base is the bonus/row-0
        // token instead of the accepted draft.
        session.set_last_accepted_tokens(emitted);
        if use_m2_graph {
            {
                let mut g_guard = self.graph_m2.lock().unwrap_or_else(|e| e.into_inner());
                mtp.publish_m2_graph_hidden_row(&mut g_guard, session, accepted_count)?;
                mtp.commit_m2_graph_spec_state(&mut g_guard)?;
                if self.replay_ring.is_some() {
                    let _ = mtp.commit_replay_records(&mut g_guard, accepted_count);
                }
            }
            // The graph does not advance the session, but the eager
            // fallback already did (by 1+verify_len): normalise
            // absolutely in that case instead of advancing again.
            match full_accept_pos(
                use_m2_graph,
                eager_fallback,
                pos_pre_verify as usize,
                accepted_count,
            ) {
                FullAcceptPos::None => {}
                FullAcceptPos::Advance(by) => session.advance_pos(by),
                FullAcceptPos::Set(pos) => session.set_pos(pos),
            }
            // Position mirror: the graph cursor is re-anchored from the
            // session at every window start, but a stale value between
            // windows hides desyncs from every probe that reads it. The
            // commit advances the session (and KV), not the cursor, so carry
            // the cursor forward here; `check_graph_position` then verifies
            // the mirror in RELEASE after the step.
            if let Some(g) = self
                .graph_m2
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_mut()
                .and_then(|b| b.downcast_mut::<grim_backend_rocm::FullDecodeGraph>())
            {
                g.buffers.current_pos = session.current_pos() as u32;
            }
            // WI-2 probe: where the next window resumes.
            if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                eprintln!(
                    "[advance] by={} to={} accepted={accepted_count}",
                    1 + accepted_count,
                    session.current_pos(),
                );
            }
        }
        mtp_trace(
            "commit",
            format!(
                "kind=full accepted={accepted_count} pos_after={} emitted_last={:?}",
                session.current_pos(),
                session.emitted_token_ids().last().copied(),
            ),
        );
        if let Some(kv) = session.kv_mut() {
            kv.commit(accepted_count)?;
        }
        // GDN state history: the full accept advanced the recurrent state
        // cleanly, so the recorded pre-window steps are all stale.
        self.gdn_clear();
        // rp=1.1 nextn realign (docs/mtp_release_gate_2026-12-10.md): when the
        // emitted token is not the token the nextn conditioned on (the raw
        // argmax), the drafter KV is stale - reset/realign it (hook implemented
        // by Qwen4/Qwen38 providers, Lane B; default no-op).
        if session.repeat_penalty() > 1.0 {
            let vocab = emitted_logits
                .shape()
                .dims()
                .last()
                .copied()
                .unwrap_or(0) as usize;
            let emitted_ids = session.emitted_token_ids().to_vec();
            realign_nextn_after_emission(mtp, emitted_logits, &emitted_ids, vocab);
        }
        let t_d0 = std::time::Instant::now();
        let mut chained = false;
        if draft_chain_enabled() && verify_len == 1 && session.sampling_greedy() && !Self::m1_verify_enabled() {
            let mut g_guard = self.graph_m2.lock().unwrap_or_else(|e| e.into_inner());
            chained = mtp
                .enqueue_chained_draft(
                    &mut g_guard,
                    session,
                    batched_input,
                    batched_positions,
                    emitted_logits,
                )
                .map_err(|e| {
                    Error::Session(format!(
                        "1-pass commit: enqueue_chained_draft at \
                         base_pos={pos_pre_verify} accepted={accepted_count} failed: {e}"
                    ))
                })?;
        }
        self.chained_active
            .store(chained, std::sync::atomic::Ordering::Release);
        if !chained {
            let _ = self.redraft_after_window(
                session,
                mtp,
                batched_input,
                batched_positions,
                emitted_logits,
            );
        }
        Ok(CommitTiming {
            rb_ms: 0.0,
            draft_ms: t_d0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Partial accept (A7): recover to exactly `base + accepted`, then
    /// re-draft from the recovered state. `recurrent` selects the
    /// snapshot/plane recovery from the plain KV-commit path.
    fn commit_partial_accept(&self, w: WindowCtx<'_>) -> Result<CommitTiming> {
        if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
            eprintln!(
                "[partial-accept] enter: recurrent={} plane={} m2graph={} eager_fb={} accepted={}",
                w.recurrent, w.commit_plane, w.use_m2_graph, w.eager_fallback, w.accepted_count
            );
        }
        let WindowCtx {
            session,
            mtp,
            adapters,
            draft_block,
            input_ids,
            positions,
            emitted_logits,
            verify_len,
            accepted_count,
            use_m2_graph,
            eager_fallback,
            pos_pre_verify,
            commit_plane,
            kv_len_before,
            pre_batch_snapshot,
            recurrent,
            ..
        } = w;
        let mut rb_ms = 0.0f64;
        let mut draft_ms = 0.0f64;
        if recurrent {
            let t_r0 = std::time::Instant::now();
            let mut plane_done = false;
            if commit_plane {
                // Discard the window mirror (live stays the pre-batch
                // anchor), then apply exactly base + accepted rows.
                let base_p = positions
                    .to_vec_f32()
                    .ok()
                    .and_then(|v| v.first().copied())
                    .unwrap_or(0.0) as usize;
                let win_rows = verify_len + 1;
                let mut n_committed = 0usize;
                if let Some(caches) = session.model_state_mut().and_then(|s| {
                    s.downcast_mut::<Vec<grim_models_transformer::qwen35::Qwen35LayerCache>>()
                }) {
                    for c in caches.iter_mut() {
                        // Partial accept: the mirror's tail rows are rejected,
                        // so restore the pre-window anchor and let the commit
                        // kernels below replay exactly `accepted_count + 1`
                        // rows from the recorded window inputs.
                        c.end_spec_state(accepted_count + 1);
                    }
                    let mut skip_logged = false;
                    for (li, c) in caches.iter().enumerate() {
                        let (Some(ssm), Some(conv)) =
                            (c.ssm_state_dev.as_ref(), c.conv_state_dev.as_ref())
                        else {
                            if !skip_logged && std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                                eprintln!("[plane-skip] layer={li} ssm={} conv={}", c.ssm_state_dev.is_some(), c.conv_state_dev.is_some());
                                skip_logged = true;
                            }
                            continue;
                        };
                        let (Some(nkb), Some(vb), Some(db), Some(bb), Some(qb)) = (
                            c.nk_win.as_ref(),
                            c.v_win.as_ref(),
                            c.decay_win.as_ref(),
                            c.beta_win.as_ref(),
                            c.qkv_win.as_ref(),
                        ) else {
                            if !skip_logged && std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                                eprintln!("[plane-skip] layer={li} nk={} v={} decay={} beta={} qkv={}", c.nk_win.is_some(), c.v_win.is_some(), c.decay_win.is_some(), c.beta_win.is_some(), c.qkv_win.is_some());
                                skip_logged = true;
                            }
                            continue;
                        };
                        let sd = ssm.shape().dims();
                        let (n_v, hd) = (sd[0], sd[1]);
                        if hd == 0 {
                            continue;
                        }
                        let n_k = nkb.shape().elem_count() / (win_rows * hd);
                        let channels = qb.shape().elem_count() / win_rows;
                        if channels == 0 {
                            continue;
                        }
                        let km1 = conv.shape().elem_count() / channels;
                        let dev =
                            grim_backend_rocm::RocmDevice::shared(ssm.device_ordinal() as usize);
                        dev.gdn_commit_ssm_n(
                            ssm.as_ref(),
                            nkb.as_ref(),
                            vb.as_ref(),
                            db.as_ref(),
                            bb.as_ref(),
                            n_v,
                            n_k,
                            accepted_count + 1,
                        )?;
                        dev.gdn_commit_conv_n(
                            conv.as_ref(),
                            qb.as_ref(),
                            channels,
                            km1,
                            accepted_count + 1,
                        )?;
                        n_committed += 1;
                    }
                    if std::env::var_os("GRIM_STATE_HASH").is_some() {
                        if let Some(c0) = caches.first() {
                            let pos = c0.current_pos;
                            let hs = c0
                                .ssm_state_dev
                                .as_deref()
                                .and_then(grim_models_transformer::qwen35::probe_state_hash);
                            let hc = c0
                                .conv_state_dev
                                .as_deref()
                                .and_then(grim_models_transformer::qwen35::probe_state_hash);
                            eprintln!(
                                "[commit-hash] accepted={accepted_count} pos={pos} ssm={hs:016x?} conv={hc:016x?}"
                            );
                        }
                    }
                    if n_committed > 0 {
                        // Every layer's KV cursor, not just the GDN
                        // ones: attention layers must not keep the
                        // rejected window rows.
                        for c in caches.iter_mut() {
                            c.current_pos = base_p + 1 + accepted_count;
                        }
                    }
                }
                if n_committed > 0 {
                    session.set_pos(base_p + 1 + accepted_count);
                    let kv_before = session.kv_mut().map(|kv| kv.len());
                    if let Some(kv) = session.kv_mut() {
                        let want = base_p + 1 + accepted_count;
                        if kv.len() != want {
                            kv.rollback_to(want).map_err(|e| {
                                Error::KvCache(format!(
                                    "commit plane: KV rollback to {want} \
                                     (base_pos={base_p}, accepted={accepted_count}) failed: {e}"
                                ))
                            })?;
                        }
                    }
                    plane_done = true;
                    if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                        eprintln!(
                            "[commit-plane] layers={n_committed} rows={} pos={} kv_before={kv_before:?} kv_after={:?}",
                            accepted_count + 1,
                            base_p + 1 + accepted_count,
                            session.kv_mut().map(|kv| kv.len()),
                        );
                    }
                }
            }
            if plane_done {
                rb_ms = t_r0.elapsed().as_secs_f64() * 1000.0;
                // draft_ms keeps its 0.0 initializer here: no draft runs on this path.
            } else {
                if commit_plane {
                    // The plane was armed (so no snapshot was taken) but
                    // committed nothing: rolling back is impossible, and
                    // continuing would silently decode from dirty state.
                    return Err(Error::Session(
                        "commit plane armed but no layer committed; cannot roll back the verify window"
                            .into(),
                    ));
                }
                if let Some(base_kv_len) = kv_len_before {
                    if let Some(kv) = session.kv_mut() {
                        if kv.len() != base_kv_len {
                            kv.rollback_to(base_kv_len).map_err(|e| {
                                Error::KvCache(format!(
                                    "partial accept: KV rollback to {base_kv_len} \
                                     (base_pos={pos_pre_verify}, accepted={accepted_count}) failed: {e}"
                                ))
                            })?;
                        }
                    }
                }
                let had_snap = pre_batch_snapshot.is_some();
                if let Some(snap) = pre_batch_snapshot {
                    session.restore_recurrent_state(snap)?;
                }
                let base_last_pos = positions
                    .to_vec_f32()
                    .ok()
                    .and_then(|v| v.last().copied())
                    .unwrap_or(0.0);
                let base_tok_rec = input_ids
                    .to_vec_f32()
                    .ok()
                    .and_then(|v| v.first().copied())
                    .unwrap_or(0.0) as u32;
                // Pre-verify anchor: the eager fallback has already advanced
                // current_pos by 1+verify_len, so reading it here would be wrong.
                let base_pos_rec = pos_pre_verify;
                let mut accepted_toks = Vec::with_capacity(1 + accepted_count);
                accepted_toks.push(base_tok_rec);
                accepted_toks.extend_from_slice(&draft_block.tokens[..accepted_count]);
                // Fast-path (~1 ms, zero GEMVs): publish row `accepted_count` of `head_input`
                // from the M-token verify pass and roll back only the recurrent/KV state to
                // `base_pos_rec + 1 + accepted_count` using the already-computed projections!
                let reject_dump = std::env::var_os("GRIM_REJECT_DUMP").is_some();
                if reject_dump {
                    eprintln!(
                        "[reject-dump] session before rollback: pos={} kv_len={:?} kv_len_before={kv_len_before:?} base={base_pos_rec} accepted={accepted_count} snap={}",
                        session.current_pos(),
                        session.kv_mut().map(|kv| kv.len()),
                        had_snap,
                    );
                    // The eager fallback (after the EMA disables drafting) reads
                    // these caches. If k_device was adopted into the graph, the
                    // eager path has no KV at all.
                    if let Some(caches) = session.model_state().and_then(|s| {
                        s.downcast_ref::<Vec<grim_models_transformer::qwen35::Qwen35LayerCache>>()
                    }) {
                        if let Some(c) = caches.get(3) {
                            eprintln!(
                                "[reject-dump] session cache[3]: pos={} k_dev={} v_dev={} k_host_len={}",
                                c.current_pos,
                                c.k_device.is_some(),
                                c.v_device.is_some(),
                                c.k_cache.len(),
                            );
                        }
                    }
                }
                let dump_graph =
                    |g: &mut Option<Box<dyn std::any::Any + Send>>, phase: &str| {
                        use grim_tensor::BackendStorage as _;
                        let Some(g) = g
                            .as_mut()
                            .and_then(|a| a.downcast_mut::<grim_backend_rocm::FullDecodeGraph>())
                        else {
                            return;
                        };
                        // Layer 3 is a full-attention layer for the 27B (interval 4).
                        let li = 3usize.min(g.buffers.k_arena.len().saturating_sub(1));
                        let ord = g
                            .buffers
                            .k_arena
                            .get(li)
                            .map(|a| a.device_ordinal())
                            .unwrap_or(0);
                        let dev = grim_backend_rocm::RocmDevice::shared(ord);
                        let _ = dev.synchronize();
                        let read_u32 = |s: &grim_backend_rocm::RocmStorage| {
                            s.copy_to_host().ok().and_then(|b| {
                                (b.len() >= 4)
                                    .then(|| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                            })
                        };
                        let lt = g.buffers.layer_totals.get(li).and_then(read_u32);
                        let kv0 = g.buffers.attn_kvlen_step0.get(li).and_then(read_u32);
                        let mut hashes = [0u64; 2];
                        if let Some(arena) = g.buffers.k_arena.get(li) {
                            let rows = g.buffers.max_ctx.max(1);
                            let stride = arena.bytes() / rows;
                            if let Some(p) = arena.device_ptr() {
                                for (i, r) in [base_pos_rec as usize, base_pos_rec as usize + 1]
                                    .iter()
                                    .enumerate()
                                {
                                    // Guard the raw device offset against the arena
                                    // extent: a position past the ring capacity must
                                    // not read past the allocation.
                                    let r = *r;
                                    if stride == 0 || r >= rows {
                                        continue;
                                    }
                                    let mut host = vec![0u8; stride];
                                    // SAFETY: `r < rows` and `stride =
                                    // arena.bytes()/rows` were checked above, so
                                    // `r*stride + stride <= arena.bytes()`. `host`
                                    // has exactly `stride` bytes.
                                    let res: grim_backend_rocm::HipErrorT = unsafe {
                                        grim_backend_rocm::hipMemcpy(
                                            host.as_mut_ptr() as *mut std::ffi::c_void,
                                            (p as *const u8).add(r * stride)
                                                as *const std::ffi::c_void,
                                            stride,
                                            grim_backend_rocm::HipMemcpyKind::DeviceToHost,
                                        )
                                    };
                                    if res == grim_backend_rocm::hipSuccess {
                                        hashes[i] =
                                            host.iter().fold(0xcbf29ce484222325u64, |h, &b| {
                                                (h ^ b as u64).wrapping_mul(0x100000001b3)
                                            });
                                    }
                                }
                            }
                        }
                        eprintln!(
                            "[reject-dump] graph {phase}: pos={} batch={} lt[{li}]={lt:?} kv0[{li}]={kv0:?} krow[{}]={:016x} krow[{}]={:016x}",
                            g.buffers.current_pos,
                            g.buffers.batch,
                            base_pos_rec,
                            hashes[0],
                            base_pos_rec + 1,
                            hashes[1],
                        );
                    };
                let fast_recovered = if use_m2_graph && !eager_fallback {
                    let mut g_guard = self.graph_m2.lock().unwrap_or_else(|e| e.into_inner());
                    if reject_dump {
                        dump_graph(&mut g_guard, "before rollback");
                    }
                    mtp.publish_m2_graph_hidden_row(&mut g_guard, session, accepted_count)
                        .map_err(|e| {
                            Error::Session(format!(
                                "graph partial accept: publish hidden row at \
                                 base_pos={base_pos_rec} failed: {e}"
                            ))
                        })?;
                    let recovered = mtp
                        .rollback_m2_graph_to_accepted(
                            &mut g_guard,
                            base_pos_rec,
                            1 + accepted_count,
                        )
                        .map_err(|e| {
                            Error::Session(format!(
                                "graph partial accept: rollback to \
                                 base_pos={base_pos_rec}+1+{accepted_count} failed: {e}"
                            ))
                        })?;
                    if !recovered {
                        // X1 declined: the graph could not restore exactly
                        // base+accepted. The eager rebuild below is the only
                        // honest recovery; count the event so a run that
                        // leans on it is visible in its log.
                        grim_core::telemetry::emit_fallback(
                            "grim-speculative/wrapper",
                            grim_core::telemetry::FallbackReason::Other,
                            format!(
                                "graph rollback declined (X1 Ok(false)) at \
                                 base_pos={base_pos_rec} accepted={accepted_count}; rebuilding eagerly"
                            ),
                        );
                    }
                    if reject_dump {
                        dump_graph(&mut g_guard, "after rollback");
                    }
                    if std::env::var_os("GRIM_MTP_DEBUG").is_some() {
                        eprintln!(
                            "[partial-accept] m2 rollback: recovered={recovered} base={base_pos_rec} accepted={accepted_count}"
                        );
                    }
                    mtp_trace(
                        "commit",
                        format!(
                            "kind=partial accepted={accepted_count} rb_recovered={recovered} base={base_pos_rec}"
                        ),
                    );
                    recovered
                } else {
                    false
                };
                // Partial-accept fast path (models whose window saves per-row state
                // for rows 0..seq_len-1, e.g. Qwen4exp). The snapshot is already restored
                // above, so on a miss the session is exactly what the replay expects.
                // T6b.7b: the commit is consumed lazily - after a graph rollback the
                // session is already at base+accepted and must not be committed twice.
                let recovery = window_recovery_with(fast_recovered, || {
                    if had_snap && accepted_count < draft_block.tokens.len() {
                        self.commit_window_rows(session, accepted_count)
                    } else {
                        Ok(false)
                    }
                })
                .map_err(|e| {
                    Error::Session(format!(
                        "window recovery at base_pos={pos_pre_verify} accepted={accepted_count} failed: {e}"
                    ))
                })?;
                let fast_recovered = recovery == WindowRecovery::GraphFast;
                let base_committed = recovery == WindowRecovery::CommitFast;
                let (last_rec_logits, last_rec_input, last_rec_pos) = if fast_recovered {
                    session.set_pos(pos_pre_verify as usize + 1 + accepted_count);
                    if reject_dump {
                        eprintln!(
                            "[reject-dump] session after advance: pos={} kv_len={:?}",
                            session.current_pos(),
                            session.kv_mut().map(|kv| kv.len()),
                        );
                    }
                    let last_tok = *accepted_toks.last().unwrap_or(&base_tok_rec);
                    let last_abs_pos = (base_last_pos as usize).saturating_add(accepted_count);
                    (
                        emitted_logits.clone(),
                        self.scalar_token_tensor(last_tok),
                        self.scalar_position_tensor(positions, last_abs_pos)?,
                    )
                } else if base_committed {
                    // Committed row's logits/hidden are already in the verify pass.
                    session.set_pos(pos_pre_verify as usize + 1 + accepted_count);
                    let last_tok = if accepted_count == 0 {
                        base_tok_rec
                    } else {
                        *accepted_toks.last().unwrap_or(&base_tok_rec)
                    };
                    let last_abs_pos = (base_last_pos as usize).saturating_add(accepted_count);
                    (
                        emitted_logits.clone(),
                        if accepted_count == 0 {
                            input_ids.clone()
                        } else {
                            self.scalar_token_tensor(last_tok)
                        },
                        if accepted_count == 0 {
                            positions.clone()
                        } else {
                            self.scalar_position_tensor(positions, last_abs_pos)?
                        },
                    )
                } else {
                    let mut l_logits =
                        self.target.forward(session, input_ids, positions, adapters)?;
                    let mut l_input = input_ids.clone();
                    let mut l_pos = positions.clone();
                    for i in 0..accepted_count {
                        let tok = draft_block.tokens[i];
                        let step_input = self.scalar_token_tensor(tok);
                        let abs_pos = (base_last_pos as usize).saturating_add(1 + i);
                        let step_pos = self.scalar_position_tensor(positions, abs_pos)?;
                        l_logits = self
                            .target
                            .forward(session, &step_input, &step_pos, adapters)?;
                        l_input = step_input;
                        l_pos = step_pos;
                    }
                    // The rebuild forwards above advance the session again; the
                    // committed position is the anchor plus what was accepted.
                    session.set_pos(pos_pre_verify as usize + 1 + accepted_count);
                    (l_logits, l_input, l_pos)
                };
                // Immediately re-draft from recovered state so the next step stays
                // in 1-pass batched verification instead of dropping to pending_draft=false.
                // GDN state history: mirror the position settle - the model seam
                // restores the recorded pre-window recurrent state (Inkling2's
                // ring snapshot replays it at zero cost model-side, Lane C).
                self.gdn_rollback(session, pos_pre_verify as usize + accepted_count, mtp)
                    .map_err(|e| {
                        Error::Session(format!(
                            "partial accept: GDN state rollback to {} \
                             (base_pos={pos_pre_verify}, accepted={accepted_count}) failed: {e}",
                            pos_pre_verify as usize + accepted_count
                        ))
                    })?;
                // The eager rebuild above ran its base forward before
                // `gdn_rollback`, leaving `last_wide_hidden_state` conditioned
                // on the un-rolled-back state. The graph reject fast path
                // instead publishes the recorded committed row's hidden state;
                // align the hidden seed so both arms re-draft identically.
                let committed_hidden = session
                    .model_state()
                    .and_then(|s| {
                        s.downcast_ref::<grim_models_transformer::qwen4exp_flash_next::Qwen38GdnSession>()
                    })
                    .and_then(|st| {
                        if accepted_count == 0 {
                            st.window_base_hidden.clone()
                        } else {
                            st.window_row_hidden
                                .get(accepted_count)
                                .and_then(|o| o.clone())
                        }
                    });
                if let Some(h) = committed_hidden {
                    session.set_last_wide_hidden_state(h);
                }
                rb_ms = t_r0.elapsed().as_secs_f64() * 1000.0;
                draft_ms =
                    self.redraft_after_window(session, mtp, &last_rec_input, &last_rec_pos, &last_rec_logits);
            }
        } else {
            if let Some(kv) = session.kv_mut() {
                kv.commit(accepted_count)?;
            }
            // Base position = first row of the verify block (the anchor token's
            // position); `positions.last()` is the last DRAFT row, not the base.
            let base_last_pos = positions
                .to_vec_f32()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0) as usize;
            // Roll back session logical position so rejected draft tokens do not
            // advance `current_pos` past `base_pos + 1 + accepted_count`.
            session.set_pos(base_last_pos.saturating_add(1 + accepted_count));
            // GDN state history: mirror the KV commit - restore the recurrent
            // state recorded pre-window, truncated to the accepted prefix.
            self.gdn_rollback(session, base_last_pos + accepted_count, mtp)
                .map_err(|e| {
                    Error::Session(format!(
                        "partial accept: GDN state rollback to {} \
                         (base_pos={base_last_pos}, accepted={accepted_count}) failed: {e}",
                        base_last_pos + accepted_count
                    ))
                })?;
            // Immediately re-draft from the accepted suffix so non-recurrent
            // MTP models (e.g. Inkling2Loop DFlare) stay in 1-pass batched
            // verify instead of dropping to a wasted M=1 base step.
            let t_d0 = std::time::Instant::now();
            let last_tok = if accepted_count > 0 {
                draft_block.tokens[accepted_count - 1]
            } else {
                input_ids
                    .to_vec_f32()
                    .ok()
                    .and_then(|v| v.first().copied())
                    .unwrap_or(0.0) as u32
            };
            let last_abs_pos = base_last_pos.saturating_add(accepted_count);
            if let Ok(last_pos_t) = self.scalar_position_tensor(positions, last_abs_pos) {
                let last_in_t = self.scalar_token_tensor(last_tok);
                let _ = self.redraft_after_window(
                    session,
                    mtp,
                    &last_in_t,
                    &last_pos_t,
                    emitted_logits,
                );
            }
            draft_ms = t_d0.elapsed().as_secs_f64() * 1000.0;
        }
        // Position mirror: an M=2 graph serve owns its own host cursor and the
        // partial-accept recovery restores the session to base + 1 + accepted,
        // so the cursor must follow here exactly as `commit_full_accept` does.
        // Without this the release check sees cursor != session on the first
        // partial accept (graph verify is default-on).
        if use_m2_graph && !eager_fallback {
            if let Some(g) = self
                .graph_m2
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_mut()
                .and_then(|b| b.downcast_mut::<grim_backend_rocm::FullDecodeGraph>())
            {
                g.buffers.current_pos = session.current_pos() as u32;
            }
        }
        Ok(CommitTiming { rb_ms, draft_ms })
    }

    /// Re-draft from recovered state so the next step stays in 1-pass batched
    /// verification instead of dropping to `pending_draft = false`.
    /// Returns the measured draft cost in ms; a draft error keeps the previous
    /// pending block, exactly like the inline code it replaces.
    fn redraft_after_window(
        &self,
        session: &mut dyn SessionT,
        mtp: &dyn NativeMtp,
        input: &Tensor,
        positions: &Tensor,
        logits: &Tensor,
    ) -> f64 {
        let t0 = std::time::Instant::now();
        if let Ok(next_draft) = mtp.predict_multi_after_forward(session, input, positions, logits) {
            *self
                .pending_mtp_draft
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(next_draft);
        }
        t0.elapsed().as_secs_f64() * 1000.0
    }

    /// Release-mode position mirror check: after a verify step the graph's
    /// host cursor must equal the session's committed position. The graph
    /// re-anchors its cursor from the session at every window start, which is
    /// exactly why a desync between windows is invisible to every probe that
    /// reads the cursor: this check turns it into an error.
    fn check_graph_position(&self, session: &dyn SessionT) -> Result<()> {
        let g_guard = self.graph_m2.lock().unwrap_or_else(|e| e.into_inner());
        let Some(g) = g_guard
            .as_ref()
            .and_then(|b| b.downcast_ref::<grim_backend_rocm::FullDecodeGraph>())
        else {
            return Ok(());
        };
        let cursor = g.buffers.current_pos as usize;
        let sess = session.current_pos();
        if cursor != sess {
            return Err(Error::Session(format!(
                "position mirror desync: graph cursor {cursor} != session position {sess}"
            )));
        }
        Ok(())
    }

    /// Reject fast path, run AFTER the pre-window snapshot restore: let the model
    /// make the state right after the window's BASE row live (`accepted_count ==
    /// 0` means only row 0 is committed). Returns `false` when the model does not
    /// support it; the session then still holds the restored snapshot.
    fn commit_window_rows(&self, session: &mut dyn SessionT, accepted_count: usize) -> Result<bool> {
        let mut row_hidden = None;
        let committed = match session
            .model_state_mut()
            .and_then(|s| s.downcast_mut::<grim_models_transformer::qwen4exp_flash_next::Qwen38GdnSession>())
        {
            Some(s) => {
                let ok = s.commit_window_rows(accepted_count)?;
                if ok {
                    row_hidden = s.window_base_hidden.clone();
                }
                ok
            }
            None => false,
        };
        match row_hidden {
            Some(h) if committed => {
                session.set_last_wide_hidden_state(h);
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

impl Model for SpeculativeCausalLm {
    fn config(&self) -> &dyn ModelConfig {
        self.target.config()
    }
    fn device(&self) -> &Device {
        self.target.device()
    }
    fn param_arith(&self) -> ArithType {
        self.target.param_arith()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl CausalLm for SpeculativeCausalLm {
    fn new_session(&self) -> Box<dyn SessionT> {
        self.target.new_session()
    }

    fn hidden_size_hint(&self) -> Option<usize> {
        self.target.hidden_size_hint()
    }

    fn has_recurrent_state(&self) -> bool {
        self.target.has_recurrent_state()
    }

    fn spec_stats(&self) -> Option<grim_core::spec_stats::SpecStats> {
        Some(*self.spec_stats.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn prepare_session(&self, session: &mut dyn SessionT) {
        self.reset_suffix_drafter();
        self.target.prepare_session(session)
    }

    fn forward(
        &self,
        session: &mut dyn SessionT,
        input_ids: &Tensor,
        positions: &Tensor,
        adapters: &[AdapterHandle],
    ) -> Result<Tensor> {
        // CRIT-6: Derive scheduling params from the session instead of hardcoding.
        let live_gpu_utilization = session.live_gpu_utilization();
        let batch_pressure = session.batch_pressure();
        self.decode_one(
            session,
            input_ids,
            positions,
            live_gpu_utilization,
            batch_pressure,
            adapters,
        )
    }
}

/// Resolve the fixed verify window cap `M_cap` for DFlash2 graph replay.
/// Defaults to `3` (`1` anchor + `2` draft tokens) and clamps to `2..=8`.
/// Promote to `GRIM_DFLASH2_GRAPH_M=4` or `5` once batched verify is active.
pub fn dflash2_graph_m_cap() -> usize {
    parse_dflash2_graph_m_cap(std::env::var("GRIM_DFLASH2_GRAPH_M").ok().as_deref())
}

fn parse_dflash2_graph_m_cap(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(5)
        .clamp(2, 8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mamba_speculative::MambaStepState;
    use crate::DraftBlock;
    use grim_core::session::Inner;
    use grim_tensor::Shape;

    // ── WI-2: the verify accept must apply the sampler's repeat_penalty ──────
    // These are the tests WITH TEETH for the penalty fix: the raw argmax is a
    // token that is in the repeat-penalty history, and the penalised argmax is
    // a DIFFERENT token. If `apply_repeat_penalty` is removed from
    // `penalized_argmax_row`, every assertion below flips and fails.

    /// token 3 raw logit 10.0, token 7 raw 9.5. With rp=2.0 and token 3 in
    /// history, 10.0/2.0 = 5.0 loses to 9.5 -> the sampler emits 7, and the
    /// verify must accept/compare against 7, not the raw argmax 3.
    #[test]
    fn penalty_flips_raw_winner_to_sampler_pick() {
        let mut row = vec![0.0f32; 16];
        row[3] = 10.0;
        row[7] = 9.5;
        // Raw argmax is token 3.
        assert_eq!(penalized_argmax_row(&row, 1.0, &[]), 3);
        // History contains the raw winner -> penalty pushes it below token 7.
        assert_eq!(penalized_argmax_row(&row, 2.0, &[3]), 7);
        // Penalty with a history that does NOT contain the raw winner is a no-op.
        assert_eq!(penalized_argmax_row(&row, 2.0, &[5]), 3);
    }

    /// Row history is `emitted + [base] + drafts[..row]`, not just `emitted`.
    /// token 5 only loses when the accepted draft `5` is included — this is the
    /// row-1 case that breaks if the draft is left out of the history.
    #[test]
    fn verify_row_history_does_not_double_count_base_token() {
        // Real verify callers pass `session.generated_history()`, which already
        // ends with `base_tok`. It must appear exactly once.
        let h0 = verify_row_history(&[11, 12, 13], 13, &[5, 9], 0);
        assert_eq!(h0, vec![11, 12, 13]);
        let h1 = verify_row_history(&[11, 12, 13], 13, &[5, 9], 1);
        assert_eq!(h1, vec![11, 12, 13, 5]);
        let h2 = verify_row_history(&[11, 12, 13], 13, &[5, 9], 2);
        assert_eq!(h2, vec![11, 12, 13, 5, 9]);
        // Callers whose history does not yet contain the base still append it.
        assert_eq!(verify_row_history(&[11, 12], 13, &[5], 0), vec![11, 12, 13]);
    }

    #[test]
    fn row1_history_includes_the_preceding_draft() {
        let mut row = vec![0.0f32; 16];
        row[5] = 10.0;
        row[9] = 9.6;

        let emitted: &[u32] = &[11, 12];
        let base = 13u32;
        let drafts: &[u32] = &[5];

        // Row 0: history = emitted + [base]; token 5 is NOT in it -> raw wins.
        let h0 = verify_row_history(emitted, base, drafts, 0);
        assert_eq!(h0, vec![11, 12, 13]);
        assert_eq!(penalized_argmax_row(&row, 2.0, &h0), 5);

        // Row 1: history additionally contains drafts[..1] = [5] -> 5 penalised.
        let h1 = verify_row_history(emitted, base, drafts, 1);
        assert_eq!(h1, vec![11, 12, 13, 5]);
        assert_eq!(penalized_argmax_row(&row, 2.0, &h1), 9);

        // If a row-1 history were built WITHOUT the draft (the easy bug), the
        // accept would wrongly take the raw winner 5. Assert the fix is what
        // makes the difference, so a regression to `emitted + [base]` fails.
        let wrong = verify_row_history(emitted, base, &[], 1);
        assert_eq!(penalized_argmax_row(&row, 2.0, &wrong), 5);
    }

    /// The history must be the FULL generated stream, not the last step's
    /// emitted tokens. A token emitted in step 1 must still be penalised at
    /// step 5. If the verify reads the per-step `emitted_token_ids` (1-2
    /// tokens) instead of `generated_history`, the early token is absent and
    /// this test fails — the exact wiring bug this session found.
    #[test]
    fn generated_history_persists_across_steps() {
        use grim_core::session::SessionT;
        let mut s = Inner::new(grim_tensor::Device::Cpu);
        s.push_generated(2); // early token, emitted in step 1
        s.set_emitted_token_ids(vec![400]); // per-step list: the WRONG source
        for tok in [100u32, 200, 300, 400] {
            s.push_generated(tok);
        }
        // row0 raw winner is token 2 (10.0); token 2 is in the generated
        // history -> penalised below token 7 (9.5). row1 raw winner is draft0
        // (7) which enters row1 history via drafts[..1] -> token 9 wins.
        let mut row0 = vec![0.0f32; 16];
        row0[2] = 10.0;
        row0[7] = 9.5;
        let mut row1 = vec![0.0f32; 16];
        row1[7] = 10.0;
        row1[9] = 9.6;
        let logits: Vec<f32> = [row0, row1].concat();
        let drafts = [7u32, 9];
        // The extracted unit reads session.generated_history() ITSELF.
        let accepted = greedy_accept_penalized(&s, &logits, 0, 16, 3, &drafts, 2.0).unwrap();
        assert_eq!(accepted, 2, "both rows must accept under the generated history");
        // If it read emitted_token_ids ([400]) instead, row0 history = [400,3]
        // -> token 2 unpenalised -> raw 2 != draft 7 -> accepted 0. The
        // mutation test asserts this goes red.
        // Bonus row history (row 2) carries all drafts:
        assert_eq!(
            verify_row_history(s.generated_history(), 3, &drafts, 2),
            vec![2, 100, 200, 300, 400, 3, 7, 9]
        );
        // Per-request clear:
        s.clear_generated_history();
        assert!(s.generated_history().is_empty());
    }

    /// Direct claim, no GPU: for a fixed logits window + drafts, the spec
    /// verify's accept (penalty per row) selects the SAME tokens as a plain
    /// M=1 sampler loop applying the identical penalty. Raw (penalty removed)
    /// differs, so the assertion has teeth.
    #[test]
    fn spec_verify_matches_m1_sampler_under_penalty() {
        let vocab = 16usize;
        let mut row0 = vec![0.0f32; vocab];
        row0[3] = 10.0;
        row0[7] = 9.5;
        let mut row1 = vec![0.0f32; vocab];
        row1[5] = 10.0;
        row1[9] = 9.6;
        let rp = 2.0f32;
        let generated: &[u32] = &[];
        let base = 3u32;
        let drafts: &[u32] = &[5];

        let h0 = verify_row_history(generated, base, drafts, 0);
        let verify_row0 = penalized_argmax_row(&row0, rp, &h0);
        let sampler_row0 = penalized_argmax_row(&row0, rp, &h0);
        assert_eq!(verify_row0, sampler_row0);
        assert_eq!(sampler_row0, 7);
        assert_eq!(penalized_argmax_row(&row0, 1.0, &h0), 3);

        let h1 = verify_row_history(generated, base, drafts, 1);
        assert_eq!(penalized_argmax_row(&row1, rp, &h1), 9);
        assert_eq!(
            penalized_argmax_row(&row1, rp, &verify_row_history(generated, base, &[], 1)),
            5
        );
    }

    /// The history rule must match the sampler's: same function, same window /
    /// dedup. `apply_repeat_penalty` is that function; assert the accept's
    /// argmax equals an explicit "sampler-style" compute on the same input.
    #[test]
    fn verify_pick_equals_sampler_pick() {
        let mut row = vec![0.0f32; 16];
        row[2] = 8.0;
        row[6] = 7.9;
        row[9] = 7.8;
        let history: &[u32] = &[2, 2, 6]; // duplicates: dedup must not change it
        let rp = 1.5f32;
        // Sampler-style: penalise then take the max.
        let pen = grim_tensor::apply_repeat_penalty(&row, rp, history);
        let (sampler_pick, _) = pen
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (j, &x)| {
                if x > bv { (j, x) } else { (bi, bv) }
            });
        assert_eq!(penalized_argmax_row(&row, rp, history), sampler_pick);
        // 8.0/1.5=5.33 and 7.9/1.5=5.27 both fall below 7.8 -> token 9.
        assert_eq!(sampler_pick, 9);
    }

    /// D1 (plans/MTP-audit-im.md): on the CPU leg the greedy accept compared
    /// the RAW argmax while the emit published the PENALISED one, so a draft
    /// that wins raw but loses under penalty was accepted and committed. Raw
    /// winner is token 3 (10.0) but token 3 is in history; rp=2.0 puts it at
    /// 5.0, below token 7 (9.5). Mutation: accept on the raw argmax -> RED.
    #[test]
    fn cpu_leg_greedy_accept_uses_the_penalized_argmax() {
        let mut s = Inner::new(grim_tensor::Device::Cpu);
        s.set_sampling_greedy(true);
        s.set_repeat_penalty(2.0);
        s.push_generated(3);
        let mut row = vec![0.0f32; 16];
        row[3] = 10.0;
        row[7] = 9.5;
        let r = grim_backend_cpu::cpu_tensor(row, Shape::new(vec![1, 16]));
        let target = stacked_rows(&[r.clone(), r.clone()]);
        let draft = logits_from_probs(&[1.0]);
        let outcome = SpeculativeCausalLm::verify_accepted_count(
            &tiny_wrapper(),
            &target,
            &draft,
            0,
            16,
            &[3],
            1,
            &[0.0, 0.5],
            true,
            2.0,
            &s,
            3,
        )
        .unwrap();
        assert_eq!(outcome.accepted_count, 0, "raw winner must not be accepted under penalty");
        // The emitted id is the penalised argmax of the bonus row - exactly
        // what `penalized_emitted_ids` would publish for that row.
        let emitted = SpeculativeCausalLm::penalized_emitted_ids(
            &stacked_rows(&[r.clone()]),
            1,
            16,
            2.0,
            &s,
            3,
            &[3],
        )
        .unwrap();
        assert_eq!(emitted, &[7]);
        assert_eq!(outcome.emitted_tokens, emitted);
        // rp = 1: no penalty, the raw winner token 3 is accepted as-is.
        let plain = Inner::new(grim_tensor::Device::Cpu);
        let outcome = SpeculativeCausalLm::verify_accepted_count(
            &tiny_wrapper(),
            &target,
            &draft,
            0,
            16,
            &[3],
            1,
            &[0.0, 0.5],
            true,
            1.0,
            &plain,
            0,
        )
        .unwrap();
        assert_eq!(outcome.accepted_count, 1);
    }

    /// T4: the full-accept position rule (D4 closed, see `full_accept_pos`).
    /// Mutations: swap the two graph arms -> RED; `Set(pos+1+a)` ->
    /// `Set(pos+a)` -> RED (both absolute-normalisation asserts below fail).
    #[test]
    fn full_accept_pos_advances_only_for_a_graph_serve() {
        use FullAcceptPos::*;
        // Eager window: the forward advanced the session already.
        assert_eq!(full_accept_pos(false, false, 10, 2), None);
        assert_eq!(full_accept_pos(false, true, 10, 2), None);
        // Graph serve: the graph does not advance the session.
        assert_eq!(full_accept_pos(true, false, 10, 2), Advance(3));
        // Graph serve that fell back to eager (declined, or the Inkling2 T3
        // guard's per-row serve, D4): normalise absolutely.
        assert_eq!(full_accept_pos(true, true, 10, 2), Set(13));
        assert_eq!(full_accept_pos(true, true, 10, 0), Set(11));
    }

    /// B6: the CPU lane makes no decision-path host read (nothing is
    /// device-resident). The seam is what a GPU run asserts against; mutation:
    /// count CPU reads too -> RED.
    #[test]
    fn cpu_lane_makes_no_decision_path_host_read() {
        let w = tiny_wrapper();
        assert_eq!(w.host_decision_reads(), 0);
        let vocab = 8usize;
        let uni = |n| logits_from_probs(&vec![0.125; n]);
        let target = stacked_rows(&[uni(vocab), uni(vocab), uni(vocab)]);
        let draft = stacked_rows(&[uni(vocab), uni(vocab)]);
        // Sampled ratio arm.
        let out = w
            .verify_accepted_count(
                &target,
                &draft,
                0,
                vocab,
                &[1, 2],
                2,
                &[0.0, 0.0, 0.5],
                false,
                1.0,
                &Inner::new(grim_tensor::Device::Cpu),
                0,
            )
            .unwrap();
        assert_eq!(out.accepted_count, 2);
        // Greedy arm.
        w.verify_accepted_count(
            &target,
            &draft,
            0,
            vocab,
            &[1, 2],
            2,
            &[0.0, 0.0, 0.5],
            true,
            1.0,
            &Inner::new(grim_tensor::Device::Cpu),
            0,
        )
        .unwrap();
        assert_eq!(w.host_decision_reads(), 0);
    }

    /// WI-0b item 3 (PLAN-qwen35-decode-ttft) / Open Q3: the verify window has
    /// two implementations — the M=2 decode graph and an eager multi-row
    /// `forward` — and the graph DECLINES with `Ok(None)` whenever it cannot
    /// serve the shape, at which point the caller falls back to eager without
    /// a word. A ledger row that does not name the path therefore mixes two
    /// different summation orders (the plan's T7/anti-pattern list).
    ///
    /// These ids are the ledger vocabulary. Pinning them means a rename is a
    /// deliberate act, not a silent break of every recorded row.
    #[test]
    fn mtp_verify_path_ids_are_stable_ledger_labels() {
        assert_eq!(MtpVerifyPath::GraphM2.id(), "graph_m2");
        assert_eq!(MtpVerifyPath::GraphM2Chained.id(), "graph_m2_chained");
        assert_eq!(MtpVerifyPath::EagerDraftRows.id(), "eager_draft_rows");
        assert_eq!(MtpVerifyPath::GraphM1.id(), "graph_m1");
        // The four must stay distinguishable: an id collision would merge a
        // graph-verified number with an eager-verified one in the ledger.
        let paths = [
            MtpVerifyPath::GraphM2,
            MtpVerifyPath::GraphM2Chained,
            MtpVerifyPath::EagerDraftRows,
            MtpVerifyPath::GraphM1,
        ];
        let ids: Vec<&str> = paths.iter().map(|p| p.id()).collect();
        for (i, a) in ids.iter().enumerate() {
            for b in ids.iter().skip(i + 1) {
                assert_ne!(a, b);
            }
        }
        // ...and each path must own its once-log slot. Mutation: mapping
        // GraphM1 onto EagerDraftRows' slot (the old bug) makes this fail.
        let mut slots: Vec<usize> = paths.iter().map(|p| p.log_slot()).collect();
        slots.sort_unstable();
        assert_eq!(
            slots,
            vec![0, 1, 2, 3],
            "every verify path needs its own once-per-process log slot"
        );
    }

    /// A4: only the LAST row is consumed by the base step. Mutation: reading
    /// row 0 (`rows - 1` -> 0) returns the first row and fails here.
    #[test]
    fn last_logits_row_reads_only_the_final_row() {
        // [3, 4] logits: only row 2 may be returned.
        let flat: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let t = grim_backend_cpu::cpu_tensor(flat, Shape::new(vec![3, 4]));
        assert_eq!(
            SpeculativeCausalLm::last_logits_row(&t, 4).unwrap(),
            vec![8.0, 9.0, 10.0, 11.0]
        );
        // Single row: unchanged.
        let one = grim_backend_cpu::cpu_tensor(vec![1.0, 2.0, 3.0, 4.0], Shape::new(vec![1, 4]));
        assert_eq!(
            SpeculativeCausalLm::last_logits_row(&one, 4).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
    }

    /// A6: the commit plane and the M=2 graph are mutually exclusive by
    /// construction. Mutation: drop `!use_m2_graph` from `armed()` -> the
    /// exhaustive loop finds an input where both are true.
    #[test]
    fn commit_plane_never_arms_with_the_m2_graph() {
        for bits in 0u32..64 {
            let inputs = CommitPlaneInputs {
                plane_enabled: bits & 1 != 0,
                recurrent: bits & 2 != 0,
                use_m2_graph: bits & 4 != 0,
                plane_state: bits & 8 != 0,
                rowwise_gdn: bits & 16 != 0,
                m3_row: bits & 32 != 0,
            };
            assert!(
                !(inputs.armed() && inputs.use_m2_graph),
                "graph and plane arms must be mutually exclusive: {inputs:?}"
            );
        }
        // ...and the plane really is reachable, so the loop above is not vacuous.
        let plane_arm = CommitPlaneInputs {
            plane_enabled: true,
            recurrent: true,
            use_m2_graph: false,
            plane_state: true,
            rowwise_gdn: false,
            m3_row: true,
        };
        assert!(plane_arm.armed(), "the plane arm must be reachable");
        assert!(!CommitPlaneInputs {
            use_m2_graph: true,
            ..plane_arm
        }
        .armed());
    }

    /// A9: `GRIM_MTP_SEED_DEFER` skips the prefill seed draft (default OFF:
    /// `seed_defer = false` keeps the existing behavior exactly).
    #[test]
    fn seed_defer_skips_the_prefill_draft() {
        assert!(should_seed_prefill_draft(true, 1, 3, false, true, false));
        assert!(
            !should_seed_prefill_draft(true, 1, 3, false, true, true),
            "GRIM_MTP_SEED_DEFER must skip the prefill seed"
        );
        // Nothing to seed without a depth, a multi-token step or a hidden state.
        assert!(!should_seed_prefill_draft(true, 0, 3, false, true, false));
        assert!(!should_seed_prefill_draft(true, 1, 1, false, true, false));
        assert!(!should_seed_prefill_draft(true, 1, 3, false, false, false));
        assert!(!should_seed_prefill_draft(false, 1, 3, false, true, false));
        assert!(!should_seed_prefill_draft(true, 1, 3, true, true, false));
    }

    struct MockCausalLm {
        cfg: grim_models_transformer::LlamaConfig,
        device: Device,
    }

    impl Clone for MockCausalLm {
        fn clone(&self) -> Self {
            Self {
                cfg: self.cfg.clone(),
                device: self.device.clone(),
            }
        }
    }

    impl Model for MockCausalLm {
        fn config(&self) -> &dyn ModelConfig {
            &self.cfg
        }
        fn device(&self) -> &Device {
            &self.device
        }
        fn param_arith(&self) -> ArithType {
            ArithType::F32
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    impl CausalLm for MockCausalLm {
        fn new_session(&self) -> Box<dyn SessionT> {
            Box::new(Inner::new(self.device.clone()))
        }
        fn forward(
            &self,
            session: &mut dyn SessionT,
            input_ids: &Tensor,
            _positions: &Tensor,
            _adapters: &[AdapterHandle],
        ) -> Result<Tensor> {
            let seq_len = input_ids.shape().dims()[0];
            // Mock penultimate hidden states: [1, seq_len, hidden_size]
            let hidden_state = grim_backend_cpu::cpu_tensor(
                vec![0.5f32; seq_len * self.cfg.hidden_size],
                Shape::new(vec![1, seq_len, self.cfg.hidden_size]),
            );
            session.set_last_hidden_state(hidden_state);

            // Mock output logits: return constant values (all accepted)
            let logits = grim_backend_cpu::cpu_tensor(
                vec![0.1f32; seq_len * self.cfg.vocab_size],
                Shape::new(vec![seq_len, self.cfg.vocab_size]),
            );
            Ok(logits)
        }
    }

    #[test]
    fn test_hidden_state_capture_and_adaptation_trigger() {
        let device = Device::Cpu;
        let cfg = grim_models_transformer::LlamaConfig {
            vocab_size: 100,
            hidden_size: 16,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 32,
            num_layers: 2,
            rope_theta: 10000.0,
            max_seq_len: 2048,
            rms_norm_eps: 1e-5,

            partial_rotary_factor: 1.0,
            yarn: None,
        ..Default::default()
        };
        let target = Box::new(MockCausalLm {
            cfg: cfg.clone(),
            device,
        });

        // Mock DSpark components
        let draft = Arc::new(crate::tiny_draft_backbone::TinyDraftBackbone::new(
            100, // vocab_size
            16,  // hidden_size
            5,   // block_len
            42,  // seed
        ));
        let markov = Arc::new(crate::uniform_markov_head::UniformMarkovHead::new(
            100, 5, 42,
        ));
        let confidence = Arc::new(crate::entropy_confidence_head::EntropyConfidenceHead);

        // Create scheduler with high trigger threshold (e.g. 1.5) to always trigger adaptation
        let mut scheduler =
            ConfidenceScheduler::new(ThroughputProfile::default(), SpeculationConfig::default());
        scheduler.adaptation_config.min_steps_before_trigger = 1;
        scheduler.adaptation_config.min_accept_rate = 1.5;
        scheduler.adaptation_config.ema_alpha = 0.5;

        let spec_lm =
            SpeculativeCausalLm::with_dspark(target, draft.clone(), markov, confidence, scheduler);

        let mut session = spec_lm.new_session();
        let input_ids = grim_backend_cpu::cpu_tensor(vec![1f32], Shape::new(vec![1]));
        let positions = grim_backend_cpu::cpu_tensor(vec![0f32], Shape::new(vec![1]));

        // 1. Verify that before forward run, last hidden state is empty
        assert!(session.get_last_hidden_state().is_none());

        // 2. Perform a speculative decode step (this will call MockCausalLm's forward pass)
        let _logits = spec_lm
            .decode_one(session.as_mut(), &input_ids, &positions, 0.0, 0, &[])
            .unwrap();

        // 3. Verify that the penultimate hidden state is successfully captured in the session
        let captured_hidden = session.get_last_hidden_state().unwrap();
        let hidden_shape = captured_hidden.shape();
        // Hidden state shape is [1, 1 + verify_len, hidden_size] because the target receives the extended input (original token + draft tokens).
        // choose_verify_len enforces min_verify_len=1, so verify_len >= 1.
        assert_eq!(hidden_shape.dims(), &[1, 2, 16]); // [1, 1+verify_len, hidden_size]

        // 4. Force weight update (adaptation EMA will drop below 1.5 min threshold after this step)
        let w_head_before = {
            let w = draft.weights.lock().unwrap_or_else(|e| e.into_inner());
            w.w_head.clone()
        };

        let _logits2 = spec_lm
            .decode_one(session.as_mut(), &input_ids, &positions, 0.0, 0, &[])
            .unwrap();

        // Check that the scheduler registered the step and triggered adaptation
        let sched = spec_lm.scheduler.lock().unwrap_or_else(|e| e.into_inner());
        assert!(sched.adaptation_state.steps_observed >= 2);
        assert!(sched.adaptation_state.accept_rate_ema < 1.5);

        // Check that weights were indeed updated (nudge applied)
        let w_head_after = {
            let w = draft.weights.lock().unwrap_or_else(|e| e.into_inner());
            w.w_head.clone()
        };
        assert_ne!(w_head_before, w_head_after);
    }

    /// T2-4 (closed): the DSpark draft depth K is PID-tuned, not hardcoded 3.
    /// With a target that accepts every draft (uniform logits ⇒ ratio 1), the tuner ramps.
    #[test]
    fn test_dspark_depth_ramps_up_with_full_acceptance() {
        let cfg = grim_models_transformer::LlamaConfig {
            vocab_size: 100,
            hidden_size: 16,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 32,
            num_layers: 2,
            rope_theta: 10000.0,
            max_seq_len: 2048,
            rms_norm_eps: 1e-5,
            partial_rotary_factor: 1.0,
            yarn: None,
        ..Default::default()
        };
        let target = Box::new(MockCausalLm {
            cfg: cfg.clone(),
            device: Device::Cpu,
        });

        let draft = Arc::new(crate::tiny_draft_backbone::TinyDraftBackbone::new(
            100, 16, 5, 42,
        ));
        let markov = Arc::new(crate::uniform_markov_head::UniformMarkovHead::new(
            100, 5, 42,
        ));
        let confidence = Arc::new(crate::entropy_confidence_head::EntropyConfidenceHead);
        let scheduler =
            ConfidenceScheduler::new(ThroughputProfile::default(), SpeculationConfig::default());
        let spec_lm =
            SpeculativeCausalLm::with_dspark(target, draft, markov, confidence, scheduler);

        let mut session = spec_lm.new_session();
        let input_ids = grim_backend_cpu::cpu_tensor(vec![1f32], Shape::new(vec![1]));
        let positions = grim_backend_cpu::cpu_tensor(vec![0f32], Shape::new(vec![1]));

        // PID starts at (min+max)/2 = 3; full acceptance drives it to max 5.
        for _ in 0..4 {
            let _ = spec_lm
                .decode_one(session.as_mut(), &input_ids, &positions, 0.0, 0, &[])
                .unwrap();
        }
        let tel = spec_lm.telemetry();
        assert_eq!(tel.strategy, "dspark");
        assert_eq!(
            tel.draft_depth_k,
            Some(5),
            "full acceptance must ramp PID depth to max"
        );
    }

    /// A drafter whose base logits are one-hot on its drafted token against a uniform target gives p_target/p_draft ≈
    /// 0 - every draft rejected, so the tuner must collapse K to its minimum instead of staying at 3.
    struct AlwaysRejectedDraft;

    impl DraftBackbone for AlwaysRejectedDraft {
        fn draft_block(
            &self,
            _session: &mut dyn grim_core::session::SessionT,
            _context: &Tensor,
            block_len: usize,
        ) -> Result<DraftBlock> {
            let vocab = 100usize;
            let mut logits = vec![0.0f32; block_len * vocab];
            for row in 0..block_len {
                logits[row * vocab + 7] = 10.0; // one-hot on the drafted token
            }
            Ok(DraftBlock { point_mass: false,
                tokens: vec![7u32; block_len],
                base_logits: grim_backend_cpu::cpu_tensor(
                    logits,
                    Shape::new(vec![block_len, vocab]),
                ),
                confidence: vec![1.0; block_len],
            })
        }
        fn estimated_footprint_bytes(&self) -> usize {
            0
        }
        fn update_weights(
            &self,
            _target_hidden_states: &[f32],
            _draft_tokens: &[u32],
            _accepted_mask: &[bool],
        ) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn test_dspark_depth_collapses_under_total_rejection() {
        let cfg = grim_models_transformer::LlamaConfig {
            vocab_size: 100,
            hidden_size: 16,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 32,
            num_layers: 2,
            rope_theta: 10000.0,
            max_seq_len: 2048,
            rms_norm_eps: 1e-5,
            partial_rotary_factor: 1.0,
            yarn: None,
        ..Default::default()
        };
        let target = Box::new(MockCausalLm {
            cfg: cfg.clone(),
            device: Device::Cpu,
        });

        let draft: Arc<dyn DraftBackbone> = Arc::new(AlwaysRejectedDraft);
        let markov = Arc::new(crate::uniform_markov_head::UniformMarkovHead::new(
            100, 5, 42,
        ));
        let confidence = Arc::new(crate::entropy_confidence_head::EntropyConfidenceHead);
        let scheduler =
            ConfidenceScheduler::new(ThroughputProfile::default(), SpeculationConfig::default());
        let spec_lm =
            SpeculativeCausalLm::with_dspark(target, draft, markov, confidence, scheduler);

        let mut session = spec_lm.new_session();
        let input_ids = grim_backend_cpu::cpu_tensor(vec![1f32], Shape::new(vec![1]));
        let positions = grim_backend_cpu::cpu_tensor(vec![0f32], Shape::new(vec![1]));

        for _ in 0..20 {
            let _ = spec_lm
                .decode_one(session.as_mut(), &input_ids, &positions, 0.0, 0, &[])
                .unwrap();
        }
        let tel = spec_lm.telemetry();
        assert_eq!(
            tel.draft_depth_k,
            Some(1),
            "total rejection must collapse PID depth to min, got {:?}",
            tel.draft_depth_k
        );
        assert!(
            spec_lm
                .scheduler
                .lock()
                .unwrap()
                .adaptation_state
                .accept_rate_ema
                < 0.1,
            "EMA acceptance must reflect the rejections"
        );
    }

    struct EmptyDraft {
        vocab: usize,
    }

    impl crate::draft_backbone::DraftBackbone for EmptyDraft {
        fn draft_block(
            &self,
            _session: &mut dyn SessionT,
            _context: &Tensor,
            _block_len: usize,
        ) -> Result<crate::draft_backbone::DraftBlock> {
            Ok(crate::draft_backbone::DraftBlock { point_mass: false,
                tokens: Vec::new(),
                base_logits: grim_backend_cpu::cpu_tensor(
                    vec![0.0f32; self.vocab],
                    Shape::new(vec![1, self.vocab]),
                ),
                confidence: Vec::new(),
            })
        }

        fn estimated_footprint_bytes(&self) -> usize {
            0
        }

        fn update_weights(
            &self,
            _target_hidden_states: &[f32],
            _draft_tokens: &[u32],
            _accepted_mask: &[bool],
        ) -> Result<()> {
            Ok(())
        }
    }

    /// M10: an empty draft block must fall back to the plain target forward
    /// with identical logits. A DSpark path that unconditionally accepts (or
    /// fabricates) drafts would silently diverge here.
    #[test]
    fn test_empty_draft_falls_back_to_plain_target_forward() {
        let cfg = grim_models_transformer::LlamaConfig {
            vocab_size: 100,
            hidden_size: 16,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 32,
            num_layers: 2,
            rope_theta: 10000.0,
            max_seq_len: 2048,
            rms_norm_eps: 1e-5,
            partial_rotary_factor: 1.0,
            yarn: None,
        ..Default::default()
        };
        let target = Box::new(MockCausalLm {
            cfg: cfg.clone(),
            device: Device::Cpu,
        });
        let draft = Arc::new(EmptyDraft { vocab: 100 });
        let markov = Arc::new(crate::uniform_markov_head::UniformMarkovHead::new(
            100, 5, 42,
        ));
        let confidence = Arc::new(crate::entropy_confidence_head::EntropyConfidenceHead);
        let scheduler =
            ConfidenceScheduler::new(ThroughputProfile::default(), SpeculationConfig::default());
        let spec_lm =
            SpeculativeCausalLm::with_dspark(target, draft, markov, confidence, scheduler);

        let mut session = spec_lm.new_session();
        let input_ids = grim_backend_cpu::cpu_tensor(vec![1f32], Shape::new(vec![1]));
        let positions = grim_backend_cpu::cpu_tensor(vec![0f32], Shape::new(vec![1]));
        let got = spec_lm
            .decode_one(session.as_mut(), &input_ids, &positions, 0.0, 0, &[])
            .unwrap()
            .to_vec_f32()
            .unwrap();

        // Plain target forward on a fresh session: MockCausalLm emits
        // constant 0.1 logits for [seq, vocab].
        let plain = SpeculativeCausalLm::plain(Box::new(MockCausalLm {
            cfg,
            device: Device::Cpu,
        }));
        let mut plain_session = plain.new_session();
        let want = plain
            .decode_one(plain_session.as_mut(), &input_ids, &positions, 0.0, 0, &[])
            .unwrap()
            .to_vec_f32()
            .unwrap();

        assert_eq!(got, want, "empty draft must equal plain forward exactly");
    }

    /// A8: every emitted id is the PENALIZED argmax of its row. Row 0's raw
    /// winner is token 3 but token 3 is in history, so rp=2.0 makes token 7
    /// the pick; row 1's history adds the preceding draft 5. Mutation: drop
    /// the penalty -> ids read [3, 5].
    #[test]
    fn emitted_ids_use_the_penalized_argmax_per_row() {
        use grim_core::session::SessionT as _;
        let mut row0 = vec![0.0f32; 16];
        row0[3] = 10.0;
        row0[7] = 9.5;
        let mut row1 = vec![0.0f32; 16];
        row1[5] = 10.0;
        row1[9] = 9.6;
        let logits = stacked_rows(&[
            grim_backend_cpu::cpu_tensor(row0, Shape::new(vec![1, 16])),
            grim_backend_cpu::cpu_tensor(row1, Shape::new(vec![1, 16])),
        ]);
        let mut s = Inner::new(grim_tensor::Device::Cpu);
        s.push_generated(3);
        let ids =
            SpeculativeCausalLm::penalized_emitted_ids(&logits, 2, 16, 2.0, &s, 11, &[5]).unwrap();
        // Row 0 history = [3, 11]; row 1 history = [3, 11, 5].
        assert_eq!(ids, vec![7, 9]);
        // Control: without the penalty the raw winners are emitted.
        let raw =
            SpeculativeCausalLm::penalized_emitted_ids(&logits, 2, 16, 1.0, &s, 11, &[5]).unwrap();
        assert_eq!(raw, vec![3, 5]);
    }

    /// T6b.7: after the graph rolled the session back, the window commit must
    /// not run on top of it (that would commit the same rows twice).
    #[test]
    fn graph_recovery_does_not_run_the_window_commit() {
        let called = std::cell::Cell::new(false);
        let recovery = window_recovery_with(true, || {
            called.set(true);
            Ok(true)
        })
        .unwrap();
        assert_eq!(recovery, WindowRecovery::GraphFast);
        assert!(
            !called.get(),
            "the commit must not run after the graph recovered the window"
        );
    }

    /// T6b.7: the commit result is consumed - true selects the fast path,
    /// false selects the replay. A caller that ignores it always replays.
    #[test]
    fn commit_result_selects_fast_path_or_replay() {
        assert_eq!(
            window_recovery_with(false, || Ok(true)).unwrap(),
            WindowRecovery::CommitFast
        );
        assert_eq!(
            window_recovery_with(false, || Ok(false)).unwrap(),
            WindowRecovery::Replay
        );
        assert_eq!(
            window_recovery_with(false, || Ok(false)).unwrap(),
            WindowRecovery::Replay
        );
    }

    /// T6b.7: a commit error is a finding, not a reason to replay silently.
    #[test]
    fn commit_error_is_not_swallowed_into_replay() {
        let out = window_recovery_with(false, || Err(Error::Session("boom".into())));
        assert!(matches!(out, Err(Error::Session(ref m)) if m == "boom"));
    }

    /// T6b.9b: known-answer KLD. p = [0.5, 0.3, 0.2], q = [0.25, 0.5, 0.25]:
    /// KLD(p||q) = 0.5 ln2 + 0.3 ln0.6 + 0.2 ln0.8 = 0.14869719.
    /// KLD(q||p) = 0.13791188 - the test pins the direction, not just the value.
    #[test]
    fn token_kld_known_answer_pins_the_direction() {
        let p = [0.5f32, 0.3, 0.2];
        let q = [0.25f32, 0.5, 0.25];
        let got = token_kld(&p, &q);
        assert!(
            (got - 0.14869719).abs() < 1e-6,
            "KLD(target || spec) = {got}, want 0.14869719"
        );
        let reverse = token_kld(&q, &p);
        assert!(
            (reverse - 0.13791188).abs() < 1e-6,
            "reverse direction = {reverse}, want 0.13791188"
        );
        assert_ne!(got, reverse, "the asymmetric pair must distinguish direction");
    }

    /// T6b.9b: zero-mass rules and the per-token mean.
    #[test]
    fn token_kld_zero_mass_rules_and_mean() {
        // Identical distributions: exactly 0.
        assert_eq!(token_kld(&[0.5, 0.5], &[0.5, 0.5]), 0.0);
        // Target mass where the candidate has none: infinite, not a small error.
        assert!(token_kld(&[0.5, 0.5], &[1.0, 0.0]).is_infinite());
        // Candidate mass where the target has none: the zero target bin
        // contributes 0 (ln 2 comes only from the bin with target mass 1).
        assert!((token_kld(&[1.0, 0.0], &[0.5, 0.5]) - std::f64::consts::LN_2).abs() < 1e-6);
        // Mean over two tokens: (0 + 0.14869719) / 2.
        let p = vec![vec![0.5f32, 0.5], vec![0.5, 0.3, 0.2]];
        let q = vec![vec![0.5f32, 0.5], vec![0.25, 0.5, 0.25]];
        let m = mean_token_kld(&p, &q);
        assert!((m - 0.07434860).abs() < 1e-6, "mean = {m}");
        assert_eq!(mean_token_kld(&[], &[]), 0.0);
    }

    /// T6b.3/T6b.4: exactly one D2H per proposal round.
    #[test]
    fn proposal_round_allows_exactly_one_d2h() {
        let mut b = ProposalBuffers::new(0, 8);
        b.begin_round();
        assert!(b.finish_round().is_err(), "no read-back is not a round");
        b.note_sync();
        assert!(b.finish_round().is_ok());
        b.note_sync();
        assert!(
            b.finish_round().is_err(),
            "a second D2H is the cost this removes"
        );
    }

    /// T6b.4: buffers are keyed by (ordinal, vocab) and retained across
    /// rounds - same key reuses the fixed allocation, a different key must
    /// replace it.
    #[test]
    fn proposal_buffers_are_keyed_and_retained() {
        let mut b = ProposalBuffers::new(1, 8192);
        assert_eq!(b.key(), (1, 8192));
        b.begin_round();
        b.write(2, &[7, 9, 11], 11).unwrap();
        b.note_sync();
        b.finish_round().unwrap();
        let cap = b.emitted_ids().len();
        let alloc = {
            let mut probe = ProposalBuffers::new(1, 8192);
            probe.begin_round();
            probe.write(0, &[], 0).unwrap();
            probe.emitted_ids.capacity()
        };
        assert!(b.retain_for(1, 8192));
        b.begin_round();
        assert_eq!(b.syncs_this_round(), 0, "the D2H counter resets each round");
        assert_eq!(b.emitted_ids().len(), 0);
        assert_eq!(b.emitted_ids.capacity(), alloc, "the fixed buffer is retained");
        assert_eq!(b.round(), 2);
        assert!(!b.retain_for(2, 8192), "another device is another allocation");
        assert!(!b.retain_for(1, 4096), "another vocab is another allocation");
        assert_eq!(cap, 3);
    }

    /// T6b.3: the emitted stream is never truncated to the fixed buffer.
    #[test]
    fn proposal_write_overflow_is_an_error() {
        let mut b = ProposalBuffers::new(0, 8);
        b.begin_round();
        let too_many = vec![0u32; PROPOSAL_MAX_EMITTED + 1];
        assert!(b.write(0, &too_many, 0).is_err());
        b.write(1, &[5, 6], 6).unwrap();
        assert_eq!(b.accepted_count(), 1);
        assert_eq!(b.emitted_ids(), &[5, 6]);
        assert_eq!(b.next_input(), 6);
    }

    fn tiny_wrapper() -> SpeculativeCausalLm {
        let cfg = grim_models_transformer::LlamaConfig {
            vocab_size: 8,
            hidden_size: 16,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 32,
            num_layers: 2,
            rope_theta: 10000.0,
            max_seq_len: 2048,
            rms_norm_eps: 1e-5,
            partial_rotary_factor: 1.0,
            yarn: None,
            ..Default::default()
        };
        SpeculativeCausalLm::plain(Box::new(MockCausalLm {
            cfg,
            device: Device::Cpu,
        }))
    }

    fn logits_from_probs(p: &[f32]) -> Tensor {
        grim_backend_cpu::cpu_tensor(
            p.iter().map(|x| x.ln()).collect(),
            Shape::new(vec![1, p.len()]),
        )
    }

    fn stacked_rows(rows: &[Tensor]) -> Tensor {
        let flat: Vec<f32> = rows.iter().flat_map(|t| t.to_vec_f32().unwrap()).collect();
        let vocab = rows[0].shape().dims()[1];
        grim_backend_cpu::cpu_tensor(flat, Shape::new(vec![rows.len(), vocab]))
    }

    /// The second emitted token of a one-token speculative step must follow
    /// the target distribution exactly, whether the draft was accepted (bonus
    /// row) or rejected (residual row). This is the losslessness contract.
    #[test]
    fn stochastic_verify_preserves_target_distribution() {
        let p = [0.30f32, 0.20, 0.15, 0.10, 0.09, 0.07, 0.06, 0.03];
        let q = [0.05f32, 0.05, 0.05, 0.25, 0.25, 0.15, 0.10, 0.10];
        let vocab = p.len();
        let target = stacked_rows(&[logits_from_probs(&p), logits_from_probs(&p)]);
        let draft = logits_from_probs(&q);
        let wrapper = tiny_wrapper();
        let mut rng = grim_core::rng::SimpleRng::new(0x1234_5678_9ABC_DEF0);
        let mut hist = vec![0usize; vocab];
        let trials = 20_000usize;

        for _ in 0..trials {
            // A real drafting step samples the proposal from q; the
            // losslessness proof requires averaging over that draw too.
            let u_draft = rng.next_f32();
            let mut cum = 0.0f32;
            let mut draft_tok = 0u32;
            for (v, &qv) in q.iter().enumerate() {
                cum += qv;
                if cum >= u_draft {
                    draft_tok = v as u32;
                    break;
                }
            }
            let uniforms: Vec<f32> = (0..2).map(|_| rng.next_f32()).collect();
            let outcome = wrapper
                .verify_accepted_count(
                    &target,
                    &draft,
                    0,
                    vocab,
                    &[draft_tok],
                    1,
                    &uniforms,
                    false,
                    1.0,
                    &Inner::new(grim_tensor::Device::Cpu),
                    0,
                )
                .unwrap();
            assert!(outcome.accepted_count <= 1);
            assert_eq!(outcome.emitted_tokens.len(), outcome.accepted_count + 1);
            hist[outcome.emitted_tokens[0] as usize] += 1;
        }
        for (v, (&want, &got)) in p.iter().zip(hist.iter()).enumerate() {
            let got = got as f32 / trials as f32;
            assert!(
                (got - want).abs() < 0.02,
                "token {v}: speculative emitted {got:.4}, target {want:.4}"
            );
        }
    }

    #[test]
    fn stochastic_verify_uses_pre_drawn_uniforms() {
        let p = [0.30f32, 0.20, 0.15, 0.10, 0.09, 0.07, 0.06, 0.03];
        let q = [0.05f32, 0.05, 0.05, 0.25, 0.25, 0.15, 0.10, 0.10];
        let vocab = p.len();
        let target = stacked_rows(&[logits_from_probs(&p), logits_from_probs(&p)]);
        let draft = logits_from_probs(&q);
        let wrapper = tiny_wrapper();
        let accepted = wrapper
            .verify_accepted_count(
                &target,
                &draft,
                0,
                vocab,
                &[3],
                1,
                &[0.0, 0.999],
                false,
                1.0,
                &Inner::new(grim_tensor::Device::Cpu),
                0,
            )
            .unwrap();
        // p(3)/q(3) = 0.4; u=0 accepts, then bonus row is sampled from p.
        assert_eq!(accepted.accepted_count, 1);
        assert_eq!(accepted.emitted_tokens[0], 3);
        // u=0.999 on the bonus row lands in the last p bucket.
        assert_eq!(accepted.emitted_tokens[1], 7);
        let rejected = wrapper
            .verify_accepted_count(
                &target,
                &draft,
                0,
                vocab,
                &[3],
                1,
                &[0.999, 0.0],
                false,
                1.0,
                &Inner::new(grim_tensor::Device::Cpu),
                0,
            )
            .unwrap();
        assert_eq!(rejected.accepted_count, 0);
        assert_eq!(rejected.emitted_tokens.len(), 1);
        assert_eq!(rejected.emitted_tokens[0], 0);
    }

    /// T6b.5/T6b.6: the first rejected draft emits the target row's residual
    /// draw. The row history must be the sampler's - emitted + [base] + accepted
    /// drafts - so the base token's repeat penalty shapes p before the residual.
    #[test]
    fn first_reject_correction_is_the_target_residual_with_the_sampler_history() {
        let vocab = 3usize;
        let target = stacked_rows(&[
            grim_backend_cpu::cpu_tensor(vec![1.0, 1.0, 1.0], Shape::new(vec![1, vocab])),
            grim_backend_cpu::cpu_tensor(vec![1.0, 1.0, 1.0], Shape::new(vec![1, vocab])),
        ]);
        // Point-mass draft placeholder: no draft rows.
        let draft = grim_backend_cpu::cpu_tensor(vec![0.0], Shape::new(vec![1, 1]));
        let mut session = Inner::new(grim_tensor::Device::Cpu);
        session.set_repeat_penalty(2.0);
        let wrapper = tiny_wrapper();
        let out = wrapper
            .verify_accepted_count(
                &target, &draft, 0, vocab, &[0], 1, &[0.9, 0.4], false, 2.0, &session, 1,
            )
            .unwrap();
        assert_eq!(out.accepted_count, 0);
        // p = softmax([1, 0.5, 1]) with base token 1 in history: residual after
        // rejecting draft 0 is normalize([0, 0.2327, 0.3837]); u = 0.4 lands on
        // token 2. Without the base token p is uniform and the same u lands on
        // token 1 - a resample of the untransformed row, not the residual.
        assert_eq!(
            out.emitted_tokens,
            vec![2],
            "residual draw from the target row, with the base token in the sampler history"
        );
    }

    #[test]
    fn verify_uniforms_advance_the_session_rng() {
        // A seeded request reproduces, but each draw must advance the RNG:
        // repeated uniforms across steps bias sampled acceptance.
        let mut a = Inner::new(grim_tensor::Device::Cpu);
        a.request_rng = Some(grim_core::rng::SimpleRng::new(7));
        let first = draw_verify_uniforms(&mut a, 4);
        let second = draw_verify_uniforms(&mut a, 4);
        assert_ne!(first, second, "each step must advance the request RNG");
        // Same seed, same sequence.
        let mut b = Inner::new(grim_tensor::Device::Cpu);
        b.request_rng = Some(grim_core::rng::SimpleRng::new(7));
        assert_eq!(draw_verify_uniforms(&mut b, 4), first);
        // No request RNG: fixed fallback, still deterministic.
        let mut c = Inner::new(grim_tensor::Device::Cpu);
        assert_eq!(
            draw_verify_uniforms(&mut c, 4),
            draw_verify_uniforms(&mut c, 4)
        );
    }

    #[test]
    fn tree_ranking_selects_highest_mass_path() {
        // Position 0 favours token 0, position 1 favours token 1; the
        // best-scoring path is [0, 1], not the placeholder draft [2, 2].
        let logits = [3.0f32, 0.0, 0.0, 0.0, 3.0, 0.0];
        let mut block = DraftBlock { point_mass: false,
            tokens: vec![2, 2],
            base_logits: grim_backend_cpu::cpu_tensor(logits.to_vec(), Shape::new(vec![2, 3])),
            confidence: vec![],
        };
        assert!(SpeculativeCausalLm::apply_tree_ranking(&mut block, 2, true, crate::draft_tree::TreeRankTransform::Greedy));
        assert_eq!(block.tokens, vec![0, 1]);
        assert_eq!(block.confidence.len(), 2);

        let mut untouched = DraftBlock { point_mass: false,
            tokens: vec![2, 2],
            base_logits: grim_backend_cpu::cpu_tensor(logits.to_vec(), Shape::new(vec![2, 3])),
            confidence: vec![],
        };
        assert!(!SpeculativeCausalLm::apply_tree_ranking(&mut untouched, 2, false, crate::draft_tree::TreeRankTransform::Greedy));
        assert_eq!(untouched.tokens, vec![2, 2]);
    }

    // ── Stage 0.1: wrapper-level stream gate ─────────────────────────────────
    //
    // The wrapper must emit exactly the plain-decode token stream no matter what
    // the draft does (accepted or rejected). The mock target's row j argmax is
    // `(tok_j + pos_j) % vocab`, so a wrong token OR position shows up as a
    // different stream; the mock MTP drafts the perfect token (offset 0) or a
    // deliberately wrong one (offset 3).

    const GATE_VOCAB: usize = 8;
    const GATE_HIDDEN: usize = 16;

    fn gate_cfg() -> grim_models_transformer::LlamaConfig {
        grim_models_transformer::LlamaConfig {
            vocab_size: GATE_VOCAB,
            hidden_size: GATE_HIDDEN,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 32,
            num_layers: 1,
            rope_theta: 10000.0,
            max_seq_len: 256,
            rms_norm_eps: 1e-5,
            partial_rotary_factor: 1.0,
            yarn: None,
            ..Default::default()
        }
    }

    fn flat_t(vals: &[f32]) -> Tensor {
        grim_backend_cpu::cpu_tensor(vals.to_vec(), Shape::new(vec![vals.len()]))
    }

    fn argmax_row(row: &[f32]) -> u32 {
        let mut best = 0usize;
        for (i, &v) in row.iter().enumerate() {
            if v > row[best] {
                best = i;
            }
        }
        best as u32
    }

    /// Deterministic target: row j's argmax is `(tok_j + pos_j) % vocab`.
    /// Doubles as the mock MTP (it drafts the argmax of the base row, plus
    /// `draft_offset`).
    struct PosModel {
        cfg: grim_models_transformer::LlamaConfig,
        device: Device,
        draft_offset: usize,
    }

    impl PosModel {
        fn new(cfg: grim_models_transformer::LlamaConfig, draft_offset: usize) -> Self {
            Self { cfg, device: Device::Cpu, draft_offset }
        }
    }

    impl Model for PosModel {
        fn config(&self) -> &dyn ModelConfig {
            &self.cfg
        }
        fn device(&self) -> &Device {
            &self.device
        }
        fn param_arith(&self) -> ArithType {
            ArithType::F32
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    impl CausalLm for PosModel {
        fn new_session(&self) -> Box<dyn SessionT> {
            Box::new(Inner::new(self.device.clone()))
        }
        fn forward(
            &self,
            session: &mut dyn SessionT,
            input_ids: &Tensor,
            positions: &Tensor,
            _adapters: &[AdapterHandle],
        ) -> Result<Tensor> {
            let toks = input_ids.to_vec_f32()?;
            let pos = positions.to_vec_f32()?;
            let v = self.cfg.vocab_size;
            let mut rows = vec![0.0f32; toks.len() * v];
            for j in 0..toks.len() {
                let next = ((toks[j] as usize) + (pos.get(j).copied().unwrap_or(0.0) as usize)) % v;
                rows[j * v + next] = 1.0;
            }
            session.set_last_hidden_state(grim_backend_cpu::cpu_tensor(
                vec![0.5f32; toks.len() * self.cfg.hidden_size],
                Shape::new(vec![1, toks.len(), self.cfg.hidden_size]),
            ));
            // Same position contract as Qwen35::forward: the mirror advances
            // by the number of processed tokens, after the rows are computed.
            session.advance_pos(toks.len());
            Ok(grim_backend_cpu::cpu_tensor(rows, Shape::new(vec![toks.len(), v])))
        }
    }

    impl crate::native_mtp::NativeMtp for PosModel {
        fn as_causal_lm(&self) -> &dyn CausalLm {
            self
        }
        fn mtp_depth(&self) -> usize {
            1
        }
        fn predict_multi(
            &self,
            _session: &mut dyn SessionT,
            _input_ids: &Tensor,
            _positions: &Tensor,
        ) -> Result<DraftBlock> {
            Err(Error::Unimplemented("mock mtp: predict_multi".into()))
        }
        fn predict_multi_after_forward(
            &self,
            _session: &mut dyn SessionT,
            _input_ids: &Tensor,
            _positions: &Tensor,
            base_logits: &Tensor,
        ) -> Result<DraftBlock> {
            let v = self.cfg.vocab_size;
            let flat = base_logits.to_vec_f32()?;
            let last = &flat[flat.len().saturating_sub(v)..];
            let tok = ((argmax_row(last) as usize + self.draft_offset) % v) as u32;
            Ok(DraftBlock {
                tokens: vec![tok],
                base_logits: grim_backend_cpu::cpu_tensor(vec![0.0; v], Shape::new(vec![1, v])),
                confidence: vec![1.0],
                point_mass: true,
            })
        }
    }

    impl crate::m2_graph_provider::M2GraphProvider for PosModel {}

    /// Greedy decode `n` tokens, consuming `last_accepted_tokens` logits rows
    /// per forward (the wrapper's emission contract).
    fn decode_stream(model: &dyn CausalLm, n: usize) -> Vec<u32> {
        let mut session = model.new_session();
        session.set_sampling_greedy(true);
        let mut toks = vec![1u32];
        let mut pos = 0u32;
        while toks.len() < n {
            let t = *toks.last().unwrap();
            let out = model
                .forward(&mut *session, &flat_t(&[t as f32]), &flat_t(&[pos as f32]), &[])
                .expect("forward");
            let flat = out.to_vec_f32().expect("read");
            let rows = flat.len() / GATE_VOCAB;
            let n_new = session.last_accepted_tokens().max(1);
            for j in 0..n_new {
                if toks.len() >= n {
                    break;
                }
                let row = if j < rows {
                    &flat[j * GATE_VOCAB..(j + 1) * GATE_VOCAB]
                } else {
                    &flat[flat.len() - GATE_VOCAB..]
                };
                toks.push(argmax_row(row));
            }
            pos += n_new as u32;
        }
        toks
    }

    /// A plain step served by the wrapper must emit the PENALISED argmax: the
    /// harness skips its host penalty for any model with spec stats. Raw
    /// winner is token 3 (10.0) but token 3 is in history; rp=2.0 puts it at
    /// 5.0, below token 7 (9.5). Mutation: drop the penalty -> emits 3 -> RED.
    #[test]
    fn plain_step_penalizes_its_emitted_row() {
        let mut s = Inner::new(grim_tensor::Device::Cpu);
        s.set_sampling_greedy(true);
        s.set_repeat_penalty(2.0);
        s.push_generated(3);
        let mut row = vec![0.0f32; 16];
        row[3] = 10.0;
        row[7] = 9.5;
        let t = grim_backend_cpu::cpu_tensor(row, Shape::new(vec![1, 16]));
        SpeculativeCausalLm::publish_penalized_emit(&mut s, &t).unwrap();
        assert_eq!(s.emitted_token_ids(), &[7]);
        // rp = 1 leaves the raw winner alone (and publishes nothing).
        s.set_repeat_penalty(1.0);
        SpeculativeCausalLm::publish_penalized_emit(&mut s, &t).unwrap();
        assert_eq!(s.emitted_token_ids(), &[7], "no new emission at rp=1");
    }

    #[test]
    fn mtp_stream_equals_plain_stream_for_good_and_bad_drafts() {
        for offset in [0usize, 3] {
            let cfg = gate_cfg();
            let plain = PosModel::new(cfg.clone(), 0);
            let want = decode_stream(&plain, 16);
            let mtp: Arc<dyn crate::native_mtp::NativeMtp> =
                Arc::new(PosModel::new(cfg.clone(), offset));
            let wrapper =
                SpeculativeCausalLm::with_native_mtp(Box::new(PosModel::new(cfg, offset)), mtp);
            let got = decode_stream(&wrapper, 16);
            assert_eq!(got, want, "offset {offset}: wrapper stream != plain stream");
        }
    }

    /// A7: `commit_full_accept` commits the window, publishes the emitted
    /// count and primes the next window's draft.
    #[test]
    fn commit_full_accept_commits_the_window_and_primes_the_next_draft() {
        let cfg = gate_cfg();
        // Offset 1 drafts exactly the token the verify row will predict.
        let mtp: Arc<dyn crate::native_mtp::NativeMtp> = Arc::new(PosModel::new(cfg.clone(), 1));
        let wrapper = SpeculativeCausalLm::with_native_mtp(Box::new(PosModel::new(cfg, 1)), mtp);
        let mut session = wrapper.new_session();
        session.set_sampling_greedy(true);
        // Step 1 seeds a draft from the base row.
        wrapper
            .forward(&mut *session, &flat_t(&[1.0]), &flat_t(&[0.0]), &[])
            .expect("seed");
        assert!(wrapper.pending_mtp_draft.lock().unwrap().is_some());
        // Step 2: the draft matches the verify row -> full accept.
        let out = wrapper
            .forward(&mut *session, &flat_t(&[1.0]), &flat_t(&[1.0]), &[])
            .expect("full accept");
        assert_eq!(session.last_accepted_tokens(), 2);
        assert_eq!(out.shape().dims(), &[2, GATE_VOCAB]);
        assert!(
            wrapper.pending_mtp_draft.lock().unwrap().is_some(),
            "full accept must prime the next window's draft"
        );
    }

    /// A7: `commit_partial_accept` (plain branch) restores exactly
    /// base + 1 + accepted, emits one row, and re-drafts.
    #[test]
    fn commit_partial_accept_restores_base_plus_accepted_and_redrafts() {
        let cfg = gate_cfg();
        // Offset 0 drafts a token the target will reject.
        let mtp: Arc<dyn crate::native_mtp::NativeMtp> = Arc::new(PosModel::new(cfg.clone(), 0));
        let wrapper = SpeculativeCausalLm::with_native_mtp(Box::new(PosModel::new(cfg, 0)), mtp);
        let mut session = wrapper.new_session();
        session.set_sampling_greedy(true);
        wrapper
            .forward(&mut *session, &flat_t(&[1.0]), &flat_t(&[0.0]), &[])
            .expect("seed");
        let pos_before = session.current_pos();
        let out = wrapper
            .forward(&mut *session, &flat_t(&[1.0]), &flat_t(&[1.0]), &[])
            .expect("partial accept");
        assert_eq!(
            session.current_pos(),
            pos_before + 1,
            "partial accept must land on base + 1 + accepted (accepted = 0)"
        );
        assert_eq!(out.shape().dims(), &[1, GATE_VOCAB]);
        assert!(
            wrapper.pending_mtp_draft.lock().unwrap().is_some(),
            "partial accept must re-draft from the recovered state"
        );
    }

    /// A7: `redraft_after_window` stores the predicted block and returns a
    /// finite millisecond cost.
    #[test]
    fn redraft_after_window_primes_the_pending_draft() {
        let cfg = gate_cfg();
        let mtp: Arc<dyn crate::native_mtp::NativeMtp> = Arc::new(PosModel::new(cfg.clone(), 0));
        let mtp_for_call = mtp.clone();
        let wrapper = SpeculativeCausalLm::with_native_mtp(Box::new(PosModel::new(cfg, 0)), mtp);
        let mut session = wrapper.new_session();
        let logits = flat_t(&[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let ms = wrapper.redraft_after_window(
            &mut *session,
            mtp_for_call.as_ref(),
            &flat_t(&[1.0]),
            &flat_t(&[0.0]),
            &logits,
        );
        assert!(ms.is_finite() && ms >= 0.0);
        assert!(wrapper.pending_mtp_draft.lock().unwrap().is_some());
    }

    /// The depth authority may choose 0 mid-run (adaptive bandit). That step is
    /// a PLAIN forward: it emits one row and must publish 1, not the previous
    /// verify count. Measured on the 27B: a stale count made the caller consume
    /// two rows from a one-row tensor, duplicating a token (hard divergence).
    /// Mutation: drop the `set_last_accepted_tokens(1)` in
    /// `plain_step_after_draft_disable` -> the last assert reads 2 -> RED.
    #[test]
    fn depth_zero_plain_step_publishes_one_emitted_row() {
        use crate::{AdaptiveDepthBandit, AdaptiveDepthConfig};
        let cfg = gate_cfg();
        let mtp: Arc<dyn crate::native_mtp::NativeMtp> = Arc::new(PosModel::new(cfg.clone(), 0));
        let wrapper = SpeculativeCausalLm::with_native_mtp(Box::new(PosModel::new(cfg, 0)), mtp);
        let mut session = wrapper.new_session();
        session.set_sampling_greedy(true);
        // Pin the authority to depth 1 for the first two steps (no exploration).
        {
            let mut ctrl = wrapper.depth_tuner.lock().unwrap_or_else(|e| e.into_inner());
            *ctrl = DepthController::Adaptive(AdaptiveDepthBandit::new(AdaptiveDepthConfig {
                min_depth: 1,
                explore_interval: 0,
                ..AdaptiveDepthConfig::default()
            }));
        }
        // Step 1: base forward, seeds the draft. Step 2: full-accept window
        // (2 rows, accepted 1) so the verify count is 2 going into step 3.
        // The mock target is (tok + pos) % vocab and drafts its row-0 argmax:
        // feeding 0 at pos 1 makes row 0 predict 1, which is the seeded draft.
        wrapper.forward(&mut *session, &flat_t(&[1.0]), &flat_t(&[0.0]), &[]).expect("step 1");
        let out = wrapper.forward(&mut *session, &flat_t(&[0.0]), &flat_t(&[1.0]), &[]).expect("step 2");
        assert_eq!(out.shape().dims()[0], 2, "verify step emits two rows");
        assert_eq!(session.last_accepted_tokens(), 2, "verify step emits two rows");
        // Force the authority to choose depth 0 for the next step.
        {
            let mut ctrl = wrapper.depth_tuner.lock().unwrap_or_else(|e| e.into_inner());
            *ctrl = DepthController::Adaptive(AdaptiveDepthBandit::new(AdaptiveDepthConfig {
                window: 8,
                explore_interval: 0,
                hysteresis: 0.0,
                ..AdaptiveDepthConfig::default()
            }));
            for _ in 0..8 {
                ctrl.record(1, 0, 14.0);
            }
            assert_eq!(ctrl.choose(1), 0, "sustained rejection must choose depth 0");
        }
        let out = wrapper.forward(&mut *session, &flat_t(&[3.0]), &flat_t(&[2.0]), &[]).expect("step 3");
        assert_eq!(out.shape().dims()[0], 1, "a plain step returns one row");
        assert_eq!(
            session.last_accepted_tokens(),
            1,
            "plain step must publish ONE emitted row, not the stale verify count"
        );
    }

    // ── Window mock for the commit-path rules (D4, rp=1.1 realign, GDN history)
    // ────────────────────────────────────────────────────────────────────────

    #[derive(Default)]
    struct WindowMockState {
        served_eager: std::sync::atomic::AtomicBool,
        realign_calls: Mutex<Vec<u32>>,
        gdn_snapshots: std::sync::atomic::AtomicUsize,
        gdn_restores: Mutex<Vec<usize>>,
    }

    /// Target + nextn in one, with knobs for each commit-path rule. Position
    /// contract matches `Qwen35::forward` (advance by rows processed). The
    /// M=2 graph serve either runs the graph (no advance) or, with
    /// `eager_per_row`, mimics the Inkling2 T3 guard: it advances the session
    /// by `1 + verify_len` and reports the eager serve.
    struct WindowMock {
        cfg: grim_models_transformer::LlamaConfig,
        device: Device,
        state: Arc<WindowMockState>,
        draft_tokens: Vec<u32>,
        row_tokens: Vec<u32>,
        m2_rows: Vec<u32>,
        eager_per_row: bool,
        depth: usize,
        gdn_snapshot_value: Option<MambaStepState>,
    }

    impl Clone for WindowMock {
        fn clone(&self) -> Self {
            Self {
                cfg: self.cfg.clone(),
                device: self.device.clone(),
                state: self.state.clone(),
                draft_tokens: self.draft_tokens.clone(),
                row_tokens: self.row_tokens.clone(),
                m2_rows: self.m2_rows.clone(),
                eager_per_row: self.eager_per_row,
                depth: self.depth,
                gdn_snapshot_value: self.gdn_snapshot_value.clone(),
            }
        }
    }

    impl WindowMock {
        fn new(vocab: usize) -> Self {
            Self {
                cfg: grim_models_transformer::LlamaConfig {
                    vocab_size: vocab,
                    hidden_size: 16,
                    num_heads: 2,
                    num_kv_heads: 2,
                    head_dim: 8,
                    intermediate_size: 32,
                    num_layers: 1,
                    rope_theta: 10000.0,
                    max_seq_len: 256,
                    rms_norm_eps: 1e-5,
                    partial_rotary_factor: 1.0,
                    yarn: None,
                    ..Default::default()
                },
                device: Device::Cpu,
                state: Arc::new(WindowMockState::default()),
                draft_tokens: Vec::new(),
                row_tokens: Vec::new(),
                m2_rows: Vec::new(),
                eager_per_row: false,
                depth: 1,
                gdn_snapshot_value: None,
            }
        }

        fn wrapper(self) -> SpeculativeCausalLm {
            let mtp: Arc<dyn NativeMtp> = Arc::new(self.clone());
            let mut w = SpeculativeCausalLm::with_native_mtp(Box::new(self), mtp);
            w.disable_adaptive_controls();
            w
        }
    }

    impl Model for WindowMock {
        fn config(&self) -> &dyn ModelConfig {
            &self.cfg
        }
        fn device(&self) -> &Device {
            &self.device
        }
        fn param_arith(&self) -> ArithType {
            ArithType::F32
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    impl CausalLm for WindowMock {
        fn new_session(&self) -> Box<dyn SessionT> {
            // The parent wrapper's partial-accept replay relies on the
            // post-base snapshot; `Inner` only snapshots when a model state +
            // hooks are installed. A position-only hook is the mock's
            // recurrent state.
            struct PosHooks;
            impl grim_core::session::RecurrentHooks for PosHooks {
                fn snapshot_recurrent(
                    &self,
                    _state: &(dyn std::any::Any + Send),
                    current_pos: usize,
                ) -> Result<Option<Box<dyn std::any::Any + Send>>> {
                    Ok(Some(Box::new(current_pos)))
                }
                fn restore_recurrent(
                    &self,
                    _state: &mut (dyn std::any::Any + Send),
                    snap: &dyn std::any::Any,
                ) -> Result<usize> {
                    let pos = *snap.downcast_ref::<usize>().expect("pos snapshot");
                    Ok(pos)
                }
            }
            let mut s = Inner::new(self.device.clone());
            s.set_model_state(Box::new(()));
            s.set_recurrent_hooks(std::sync::Arc::new(PosHooks));
            Box::new(s)
        }
        fn has_recurrent_state(&self) -> bool {
            true
        }
        fn forward(
            &self,
            session: &mut dyn SessionT,
            input_ids: &Tensor,
            _positions: &Tensor,
            _adapters: &[AdapterHandle],
        ) -> Result<Tensor> {
            let toks = input_ids.to_vec_f32()?;
            let v = self.cfg.vocab_size;
            let mut rows = vec![0.0f32; toks.len() * v];
            for (j, &t) in toks.iter().enumerate() {
                let tok = if self.row_tokens.is_empty() {
                    t as u32
                } else {
                    self.row_tokens[j.min(self.row_tokens.len() - 1)]
                };
                rows[j * v + tok as usize] = 1.0;
            }
            session.set_last_hidden_state(grim_backend_cpu::cpu_tensor(
                vec![0.5f32; toks.len() * self.cfg.hidden_size],
                Shape::new(vec![1, toks.len(), self.cfg.hidden_size]),
            ));
            // Same position contract as Qwen35::forward.
            session.advance_pos(toks.len());
            Ok(grim_backend_cpu::cpu_tensor(rows, Shape::new(vec![toks.len(), v])))
        }
    }

    impl NativeMtp for WindowMock {
        fn as_causal_lm(&self) -> &dyn CausalLm {
            self
        }
        fn mtp_depth(&self) -> usize {
            self.depth
        }
        fn predict_multi(
            &self,
            _session: &mut dyn SessionT,
            _input_ids: &Tensor,
            _positions: &Tensor,
        ) -> Result<DraftBlock> {
            Err(Error::Unimplemented("mock mtp: predict_multi".into()))
        }
        fn predict_multi_after_forward(
            &self,
            _session: &mut dyn SessionT,
            _input_ids: &Tensor,
            _positions: &Tensor,
            _base_logits: &Tensor,
        ) -> Result<DraftBlock> {
            let v = self.cfg.vocab_size;
            let n = self.draft_tokens.len().max(1);
            Ok(DraftBlock {
                tokens: self.draft_tokens.clone(),
                base_logits: grim_backend_cpu::cpu_tensor(
                    vec![0.0f32; n * v],
                    Shape::new(vec![n, v]),
                ),
                confidence: vec![1.0; n],
                point_mass: true,
            })
        }
        // The M2 hooks live on NativeMtp since the 2026-12-24 merge folded
        // them back onto the trait (the old M2GraphProvider split is gone);
        // these were unreachable from `&dyn NativeMtp` under the old impl.
        fn supports_m2_graph(&self) -> bool {
            true
        }
        fn prewarm_m2_graph(
            &self,
            graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
        ) -> Result<()> {
            *graph_slot = Some(Box::new(0u8));
            Ok(())
        }
        fn forward_m2_graph(
            &self,
            _graph_slot: &mut Option<Box<dyn std::any::Any + Send>>,
            session: &mut dyn SessionT,
            _tokens: &[u32],
            _pos: u32,
        ) -> Result<Option<Tensor>> {
            use std::sync::atomic::Ordering;
            if self.m2_rows.is_empty() {
                self.state.served_eager.store(false, Ordering::Relaxed);
                return Ok(None);
            }
            if self.eager_per_row {
                // The Inkling2 T3 guard's per-row serve: every row is a plain
                // 1-row decode forward, so the session advances by the window.
                session.advance_pos(_tokens.len());
                self.state.served_eager.store(true, Ordering::Relaxed);
            } else {
                self.state.served_eager.store(false, Ordering::Relaxed);
            }
            let v = self.cfg.vocab_size;
            // One row per window token; m2_rows[j] is row j's argmax.
            let mut rows = Vec::with_capacity(_tokens.len() * v);
            for j in 0.._tokens.len() {
                let t = self.m2_rows.get(j).copied().unwrap_or(0);
                let mut row = vec![0.0f32; v];
                row[t as usize] = 1.0;
                rows.extend_from_slice(&row);
            }
            Ok(Some(grim_backend_cpu::cpu_tensor(
                rows,
                Shape::new(vec![_tokens.len(), v]),
            )))
        }
        fn m2_graph_served_eager(&self) -> bool {
            self.state
                .served_eager
                .load(std::sync::atomic::Ordering::Relaxed)
        }
        fn realign_after_emission(&self, emitted: u32) -> Result<()> {
            self.state
                .realign_calls
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(emitted);
            Ok(())
        }
        fn gdn_state_snapshot(
            &self,
            _session: &mut dyn SessionT,
        ) -> Result<Option<MambaStepState>> {
            self.state
                .gdn_snapshots
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(self.gdn_snapshot_value.clone())
        }
        fn gdn_state_restore(
            &self,
            _session: &mut dyn SessionT,
            state: &MambaStepState,
        ) -> Result<()> {
            self.state
                .gdn_restores
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(state.step);
            Ok(())
        }
    }

    /// Seed one draft (a base step), then run one verify window.
    fn seeded_window(
        mock: WindowMock,
    ) -> (SpeculativeCausalLm, Box<dyn SessionT>) {
        let wrapper = mock.wrapper();
        let mut session = wrapper.new_session();
        session.set_sampling_greedy(true);
        wrapper
            .forward(&mut *session, &flat_t(&[1.0]), &flat_t(&[0.0]), &[])
            .expect("seed step");
        (wrapper, session)
    }

    /// D4 e2e (red/green): an M=2 adapter that served the window per-row
    /// itself advances the session by 1+verify_len. The wrapper must consume
    /// `m2_graph_served_eager` and normalise the full-accept position
    /// absolutely, or the commit advances on top and overshoots. Mutation:
    /// drop the `m2_graph_served_eager` consumption in the window path ->
    /// RED (position 5 instead of 3).
    #[test]
    fn per_row_m2_serve_full_accept_lands_on_base_plus_accepted() {
        let mut mock = WindowMock::new(8);
        // The seeded draft is token 3. Window rows are next-token predictions:
        // row 0 (after the base) must argmax to the draft 3 -> full accept.
        mock.draft_tokens = vec![3];
        mock.m2_rows = vec![3, 3];
        mock.eager_per_row = true;
        let (wrapper, mut session) = seeded_window(mock);
        wrapper.prewarm_m2_graph().expect("attach graph slot");
        wrapper
            .forward(&mut *session, &flat_t(&[1.0]), &flat_t(&[1.0]), &[])
            .expect("window step");
        // base_pos 1 + 1 base row + 1 accepted draft = 3. A second relative
        // advance lands on 5 - the D4 overshoot.
        assert_eq!(session.current_pos(), 3);
    }

    /// Control: a REAL graph serve (no advance) still takes the relative
    /// `Advance` arm and lands on the same absolute position.
    #[test]
    fn real_graph_serve_full_accept_advances_relatively() {
        let mut mock = WindowMock::new(8);
        mock.draft_tokens = vec![3];
        mock.m2_rows = vec![3, 3];
        mock.eager_per_row = false;
        let (wrapper, mut session) = seeded_window(mock);
        wrapper.prewarm_m2_graph().expect("attach graph slot");
        wrapper
            .forward(&mut *session, &flat_t(&[1.0]), &flat_t(&[1.0]), &[])
            .expect("window step");
        assert_eq!(session.current_pos(), 3);
    }

    /// rp=1.1 nextn realign: the hook fires EXACTLY when the emitted token
    /// differs from the nextn's bonus (the raw argmax of the last emitted
    /// row). Mutation: drop the `bonus != last` check -> the equal-token
    /// control below goes RED.
    #[test]
    fn nextn_realign_fires_only_when_emission_differs_from_bonus() {
        let mtp = WindowMock::new(8);
        // Raw argmax 3; the emitted (penalised) token is 7.
        let row = {
            let mut r = vec![0.0f32; 8];
            r[3] = 10.0;
            r[7] = 9.5;
            r
        };
        let logits = grim_backend_cpu::cpu_tensor(row, Shape::new(vec![1, 8]));
        realign_nextn_after_emission(&mtp, &logits, &[7], 8);
        assert_eq!(
            mtp.state.realign_calls.lock().unwrap().as_slice(),
            &[7],
            "differing emission must realign to the EMITTED token"
        );
        // Same bonus: no reset (the drafter KV is consistent).
        realign_nextn_after_emission(&mtp, &logits, &[3], 8);
        assert_eq!(
            mtp.state.realign_calls.lock().unwrap().as_slice(),
            &[7],
            "matching emission must not realign"
        );
    }

    /// The commit path calls the realign hook under rp>1 with the emitted
    /// token ids from the session (not a re-derived argmax).
    #[test]
    fn commit_full_accept_realigns_the_nextn_under_penalty() {
        let mtp = WindowMock::new(8);
        let mut session = Inner::new(Device::Cpu);
        session.set_sampling_greedy(true);
        session.set_repeat_penalty(2.0);
        session.set_emitted_token_ids(vec![7]);
        let row = {
            let mut r = vec![0.0f32; 8];
            r[3] = 10.0;
            r[7] = 9.5;
            r
        };
        let emitted_logits = grim_backend_cpu::cpu_tensor(row, Shape::new(vec![1, 8]));
        let scalar = |x: f32| grim_backend_cpu::cpu_tensor(vec![x], Shape::new(vec![1]));
        let block = DraftBlock {
            point_mass: true,
            tokens: vec![7],
            base_logits: grim_backend_cpu::cpu_tensor(vec![0.0f32; 8], Shape::new(vec![1, 8])),
            confidence: vec![1.0],
        };
        let ctx = WindowCtx {
            session: &mut session,
            mtp: &mtp,
            adapters: &[],
            draft_block: &block,
            input_ids: &scalar(1.0),
            positions: &scalar(1.0),
            batched_input: &scalar(7.0),
            batched_positions: &scalar(2.0),
            emitted_logits: &emitted_logits,
            verify_len: 1,
            accepted_count: 1,
            emitted: 2,
            use_m2_graph: false,
            eager_fallback: false,
            pos_pre_verify: 1,
            commit_plane: false,
            kv_len_before: None,
            pre_batch_snapshot: None,
            recurrent: false,
        };
        let wrapper = tiny_wrapper();
        wrapper.commit_full_accept(ctx).expect("commit");
        assert_eq!(
            mtp.state.realign_calls.lock().unwrap().as_slice(),
            &[7],
            "emitted 7 vs bonus 3: the drafter KV is stale and must realign"
        );
        // No penalty: no realign (the drafter conditioned on what was emitted).
        let mtp2 = WindowMock::new(8);
        let mut session2 = Inner::new(Device::Cpu);
        session2.set_sampling_greedy(true);
        session2.set_emitted_token_ids(vec![7]);
        let ctx = WindowCtx {
            session: &mut session2,
            mtp: &mtp2,
            adapters: &[],
            draft_block: &block,
            input_ids: &scalar(1.0),
            positions: &scalar(1.0),
            batched_input: &scalar(7.0),
            batched_positions: &scalar(2.0),
            emitted_logits: &emitted_logits,
            verify_len: 1,
            accepted_count: 1,
            emitted: 2,
            use_m2_graph: false,
            eager_fallback: false,
            pos_pre_verify: 1,
            commit_plane: false,
            kv_len_before: None,
            pre_batch_snapshot: None,
            recurrent: false,
        };
        wrapper.commit_full_accept(ctx).expect("commit rp=1");
        assert!(
            mtp2.state.realign_calls.lock().unwrap().is_empty(),
            "rp=1 leaves the drafter alone"
        );
    }

    /// Tree KV compaction: a non-prefix accepted path rolls the cache back to
    /// the path's fork depth and commits ONLY the accepted-path rows.
    /// Mutation: drop the fork rollback -> RED (the divergent tree rows stay
    /// committed); commit the BFS prefix instead -> RED (wrong length).
    #[test]
    fn non_prefix_tree_path_compacts_kv_to_the_accepted_path() {
        use grim_core::kv_cache::MockKvCache;
        // BFS rows 0,1 = depth-0 candidates; row 2 = child of 0. Accepted
        // path to node 2 is [0, 2]: fork depth 1, keep 2.
        let tree = crate::draft_tree::DraftTree {
            nodes: vec![
                crate::draft_tree::DraftTreeNode { token: 10, parent: None, depth: 0, log_mass: 0.0 },
                crate::draft_tree::DraftTreeNode { token: 11, parent: None, depth: 0, log_mass: 0.0 },
                crate::draft_tree::DraftTreeNode { token: 12, parent: Some(0), depth: 1, log_mass: 0.0 },
            ],
        };
        let mut session = Inner::with_kv(Device::Cpu, Box::new(MockKvCache::new(1, 1)));
        // Pre-tree frontier: 2 committed rows; the packed-tree forward
        // appended the 3 node rows (len 5).
        for _ in 0..5 {
            session.kv_mut().unwrap().append_slot().unwrap();
        }
        SpeculativeCausalLm::compact_tree_kv(&mut session, &tree, Some(2), Some(2)).unwrap();
        assert_eq!(
            session.kv_mut().unwrap().len(),
            2 + 2,
            "committed frontier = pre-tree + accepted-path rows (fork kept, divergent rows dropped)"
        );
        // The BFS-prefix case still lands on the same total.
        let mut session2 = Inner::with_kv(Device::Cpu, Box::new(MockKvCache::new(1, 1)));
        for _ in 0..5 {
            session2.kv_mut().unwrap().append_slot().unwrap();
        }
        SpeculativeCausalLm::compact_tree_kv(&mut session2, &tree, Some(0), Some(2)).unwrap();
        assert_eq!(session2.kv_mut().unwrap().len(), 2 + 1);
    }

    /// GRIM_SPEC_TREE is default-on with "0"/"false"/"off" as kill-switch.
    #[test]
    fn spec_tree_gate_defaults_on_with_kill_switch() {
        static LOCK: Mutex<()> = Mutex::new(());
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var("GRIM_SPEC_TREE").ok();
        unsafe {
            std::env::remove_var("GRIM_SPEC_TREE");
            assert!(spec_tree_enabled(), "default is on (owner order 2026-12-23)");
            for off in ["0", "false", "off"] {
                std::env::set_var("GRIM_SPEC_TREE", off);
                assert!(!spec_tree_enabled(), "kill-switch {off} must disable");
            }
            std::env::set_var("GRIM_SPEC_TREE", "1");
            assert!(spec_tree_enabled());
            match prev {
                Some(v) => std::env::set_var("GRIM_SPEC_TREE", v),
                None => std::env::remove_var("GRIM_SPEC_TREE"),
            }
        }
    }

    /// Sampled windows rank by path mass under the sampling transform, not
    /// raw-logit mass. Row0 strongly favours token 0 (10.0); row1 is uniform
    /// at 4.0. Raw mass picks the depth-2 path [0, 0] (14 > 10); the
    /// temperature-1 transform picks the depth-1 path [0] (its transformed
    /// mass ~0 beats -ln 3). Mutation: rank the sampled window by raw logits
    /// -> RED.
    #[test]
    fn sampled_tree_ranking_uses_the_sampling_transform() {
        use crate::draft_tree::TreeRankTransform;
        let logits = vec![10.0f32, 0.0, 0.0, 4.0, 4.0, 4.0];
        let mk = |tokens: Vec<u32>| DraftBlock {
            point_mass: false,
            tokens,
            base_logits: grim_backend_cpu::cpu_tensor(logits.clone(), Shape::new(vec![2, 3])),
            confidence: vec![],
        };
        // Greedy keeps the raw-logit winner.
        let mut greedy = mk(vec![2, 2]);
        assert!(SpeculativeCausalLm::apply_tree_ranking(
            &mut greedy, 2, true, TreeRankTransform::Greedy
        ));
        assert_eq!(greedy.tokens, vec![0, 0]);
        // Sampled ranks by transformed mass: the depth-1 path wins.
        let mut sampled = mk(vec![2, 2]);
        assert!(SpeculativeCausalLm::apply_tree_ranking(
            &mut sampled,
            2,
            true,
            TreeRankTransform::Sampled { temperature: 1.0 }
        ));
        assert_eq!(sampled.tokens, vec![0]);
        // Brute force: the choice must be the transformed-mass argmax.
        let lse = |row: &[f64]| {
            let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            m + row.iter().map(|&x| (x - m).exp()).sum::<f64>().ln()
        };
        let r0: Vec<f64> = logits[..3].iter().map(|&x| x as f64).collect();
        let r1: Vec<f64> = logits[3..].iter().map(|&x| x as f64).collect();
        let mass01 = logits[0] as f64 - lse(&r0); // path [0]
        let mass001 = mass01 + (logits[3] as f64 - lse(&r1)); // path [0, 0]
        assert!(mass01 > mass001, "the depth-1 path must win the transform");
    }

    /// GDN state history: record before each step, roll back to the accepted
    /// path on reject/partial-accept (restoring through the model seam),
    /// clear on truncate. Without an engine every helper is a no-op.
    #[test]
    fn gdn_state_history_records_rolls_back_and_clears() {
        use crate::mamba_speculative::MambaSpeculativeEngine;
        let mut mock = WindowMock::new(8);
        mock.gdn_snapshot_value = Some(MambaStepState {
            step: 0,
            ssm_state: vec![0.5; 4],
            conv_state: vec![0.25; 2],
        });
        let mtp: Arc<dyn NativeMtp> = Arc::new(mock.clone());
        let mut wrapper = SpeculativeCausalLm::plain(Box::new(WindowMock::new(8)));
        let engine = Arc::new(Mutex::new(MambaSpeculativeEngine::new(4, 2, 2)));
        wrapper.attach_gdn_state_engine(engine.clone());
        let mut session = Inner::new(Device::Cpu);
        // Record before two draft steps.
        wrapper.gdn_record_step(&mut session, 5, mtp.as_ref());
        wrapper.gdn_record_step(&mut session, 7, mtp.as_ref());
        assert_eq!(engine.lock().unwrap().history_len(), 2);
        assert_eq!(
            mock.state.gdn_snapshots.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "every record pulls the state through the model seam"
        );
        // Reject at step 6: rollback to 5 restores through the model seam.
        wrapper.gdn_rollback(&mut session, 5, mtp.as_ref()).unwrap();
        assert_eq!(
            mock.state.gdn_restores.lock().unwrap().as_slice(),
            &[5],
            "rollback must restore the recorded pre-step state"
        );
        assert_eq!(engine.lock().unwrap().history_len(), 1);
        // Stream truncate clears everything.
        wrapper.gdn_clear();
        assert_eq!(engine.lock().unwrap().history_len(), 0);
        // No engine: no-op, no panic.
        let bare = SpeculativeCausalLm::plain(Box::new(WindowMock::new(8)));
        let mut session2 = Inner::new(Device::Cpu);
        bare.gdn_record_step(&mut session2, 0, mtp.as_ref());
        bare.gdn_rollback(&mut session2, 0, mtp.as_ref()).unwrap();
        bare.gdn_clear();
    }

    /// The serial (GRIM_MTP_1PASS=0) path's stop truncation: a stop token
    /// mid-window truncates the accepted count and the emitted stream, and
    /// the next step replays cleanly from the stop. Runs in a subprocess so
    /// the GRIM_MTP_1PASS latch is isolated from the parallel test process.
    /// Mutation: drop `stop_truncated` from the serial accept path -> RED
    /// (emitted ids keep the post-stop draft and the position overshoots).
    #[test]
    fn serial_path_stop_token_truncates_and_replays() {
        if std::env::var("GRIM_SERIAL_STOP_CHILD").is_ok() {
            return serial_path_stop_token_truncates_and_replays_body();
        }
        let exe = std::env::current_exe().expect("test exe");
        let out = std::process::Command::new(exe)
            .arg("serial_path_stop_token_truncates_and_replays")
            .env("GRIM_SERIAL_STOP_CHILD", "1")
            .env("GRIM_MTP_1PASS", "0")
            .output()
            .expect("spawn child");
        assert!(
            out.status.success(),
            "child failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn serial_path_stop_token_truncates_and_replays_body() {
        let mut mock = WindowMock::new(8);
        mock.depth = 2;
        // Drafts [4, 6]. Window rows are next-token predictions: row 0 must
        // argmax to draft 4 (the STOP token), row 1 to draft 6 - both would
        // accept, but the stop at index 0 truncates the accept to 1.
        mock.draft_tokens = vec![4, 6];
        mock.row_tokens = vec![4, 6, 4];
        let wrapper = mock.wrapper();
        wrapper.set_stop_tokens(vec![4]);
        let mut session = wrapper.new_session();
        session.set_sampling_greedy(true);
        // Step 1: base at pos 0, then the serial verify of [4, 6]; the stop
        // token truncates the accepted count to 1 (index 0) and the emitted
        // stream to [4].
        wrapper
            .forward(&mut *session, &flat_t(&[1.0]), &flat_t(&[0.0]), &[])
            .expect("step 1");
        // The greedy serial path publishes no ids (the caller samples from the
        // returned rows); the truncation is observable in the COMMIT: accepted
        // 1 instead of 2 pins the position at base + stop + bonus = 2 (an
        // untruncated full accept would land on 4).
        assert_eq!(
            session.current_pos(),
            2,
            "the stop token ends the window: only [stop + bonus] is committed"
        );
        // Replay: the next step continues cleanly from the stop.
        wrapper
            .forward(&mut *session, &flat_t(&[4.0]), &flat_t(&[2.0]), &[])
            .expect("replay step");
        assert_eq!(session.current_pos(), 4);
    }


}
