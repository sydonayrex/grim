//! Continuous-batching request scheduler, chunked prefill tracking, and latency-aware admission control.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use grim_core::DeterminismMode;

pub mod readiness_dispatch;
pub mod self_tuning;

pub use readiness_dispatch::{
    MicrobatchTask, ReadinessDispatcher, ReadySet, ScheduleHint, TaskKind,
};
pub use self_tuning::{SelfTuningController, TunableKnob};

/// Real KV-memory pressure source (§5.2): reports current KV pool occupancy in `[0.0, 1.0]`.
/// The engine wires this to the live `KvBlockPool`; tests supply synthetic values.
pub trait KvPressureSource: Send + Sync {
    fn kv_occupancy(&self) -> f32;
}

/// Adapts a shared KV block pool into a [`KvPressureSource`] via an occupancy closure (e.g.
/// `used_count() / capacity()` over the pool guard).
pub struct PoolKvPressure {
    occupancy: Box<dyn Fn() -> f32 + Send + Sync>,
}

impl PoolKvPressure {
    pub fn new(f: impl Fn() -> f32 + Send + Sync + 'static) -> Self {
        Self {
            occupancy: Box::new(f),
        }
    }
}

impl KvPressureSource for PoolKvPressure {
    fn kv_occupancy(&self) -> f32 {
        (self.occupancy)().clamp(0.0, 1.0)
    }
}

/// KV occupancy above which the scheduler treats memory as under real
/// pressure regardless of token arithmetic (default 0.9).
pub const KV_PRESSURE_THRESHOLD: f32 = 0.9;

/// Readiness-driven dispatch tuning constant (RRFP idea).
/// Decode tasks are submitted with high priority so the dispatcher arbitrates them ahead of contending.
const READINESS_DECODE_PRIORITY: i32 = 100;

/// Exact text bytes each prompt token decodes to, stored flat with offsets.
///
/// `piece(i)` is token `i`'s bytes; the offsets are the token-boundary byte
/// positions of the prompt (boundary `i` = cumulative length of the first `i`
/// tokens), which is exactly what text-prefix alignment needs. One
/// allocation per request instead of a `Vec<Vec<u8>>`.
///
/// Cloned per inference step alongside the id vector; if profiling ever shows
/// the copy matters, wrap it in `Arc` at the call sites rather than changing
/// the layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenBytes {
    bytes: Vec<u8>,
    /// `tokens + 1` entries, starting at 0 and ending at `bytes.len()`.
    offsets: Vec<usize>,
}

impl TokenBytes {
    /// Empty carrier: zero tokens, one boundary at offset 0.
    pub fn new() -> Self {
        Self {
            bytes: Vec::new(),
            offsets: vec![0],
        }
    }

    /// Build from one byte piece per token, preserving order.
    pub fn from_pieces(pieces: impl IntoIterator<Item = Vec<u8>>) -> Self {
        let mut out = Self::new();
        for piece in pieces {
            out.push(&piece);
        }
        out
    }

    /// Append the next token's bytes.
    pub fn push(&mut self, piece: &[u8]) {
        self.bytes.extend_from_slice(piece);
        self.offsets.push(self.bytes.len());
    }

    /// Number of tokens carried.
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Token `i`'s bytes, or `None` when `i` is out of range.
    pub fn piece(&self, i: usize) -> Option<&[u8]> {
        let start = *self.offsets.get(i)?;
        let end = *self.offsets.get(i + 1)?;
        self.bytes.get(start..end)
    }

    /// Every token's bytes in order.
    pub fn pieces(&self) -> impl Iterator<Item = &[u8]> {
        (0..self.len()).map(|i| self.piece(i).unwrap_or(&[]))
    }

    /// The concatenated bytes (the prompt text as encode saw it).
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Byte offset at token boundary `i` (`i == len()` is the end), or `None`
    /// when `i` is out of range. Boundary 0 is always 0.
    pub fn boundary(&self, i: usize) -> Option<usize> {
        self.offsets.get(i).copied()
    }

    /// True when `offset` is one of this prompt's token boundaries.
    pub fn is_boundary(&self, offset: usize) -> bool {
        self.offsets.binary_search(&offset).is_ok()
    }
}

/// Records how a prompt was rewritten by text-prefix alignment (T2.4).
///
/// After alignment `input_ids` is `cached_ids[..cached_tokens] ++
/// incoming[incoming_tokens..]`: the cached half keeps the KV blocks that are
/// being reused, the incoming half keeps the text that still needs prefill.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TextAlignment {
    /// Cached tokens spliced in front (a multiple of the block size).
    pub cached_tokens: usize,
    /// Incoming tokens whose text the cached half covers.
    pub incoming_tokens: usize,
}

/// A request in the scheduler system.
#[derive(Debug, Clone, Default)]
pub struct Request {
    pub id: u64,
    pub prompt_tokens: usize,
    /// Maximum number of tokens this request may generate, used by admission
    /// guards that reserve KV capacity before selecting a device.
    pub max_new_tokens: usize,
    /// Output budget the caller still intends to generate, reserved by the
    /// text-alignment context guard only. Kept separate from
    /// `max_new_tokens` so enabling alignment never changes admission
    /// accounting for ordinary traffic.
    pub generation_reserve: usize,
    /// Scheduling priority. One policy governs both consumers: admission ordering (higher priority first,
    /// arrival order breaking ties) and preemption victim selection (lowest priority, earliest-arrived first).
    pub priority: i32,
    /// Tokens consumed so far in the current prefill pass (chunked prefill tracking).
    pub consumed_tokens: usize,
    /// Target model id for multi-model setups. None defaults to the first registered model.
    pub model_id: Option<String>,
    /// Adapter ids this request uses for LoRA/batch fusion.
    pub adapter_ids: Vec<u32>,
    /// Actual input token IDs for the prompt. If provided,
    /// these are used instead of synthetic position indices during prefill.
    pub input_ids: Option<Vec<u32>>,
    /// Exact text bytes per input token (T2.4 text-match alignment): 1:1
    /// with `input_ids` when the request is built. After a text alignment
    /// rewrites `input_ids`, the carrier keeps its ORIGINAL prompt length and
    /// the head entries no longer describe the cached ids spliced in front -
    /// `text_alignment` is the mapping that makes the tail indexable. `None`
    /// means the caller supplied no text provenance and only the token-id path
    /// may be used.
    pub token_bytes: Option<TokenBytes>,
    /// Set when admission rewrote `input_ids` by text-prefix alignment
    /// (T2.4): the prompt now starts with `cached_tokens` cached ids covering
    /// `incoming_tokens` of the original prompt. Used by prefill registration
    /// to index `token_bytes` correctly across the seam.
    pub text_alignment: Option<TextAlignment>,
    /// WI-HYBRID Layer 2 (session identity): optional client-supplied session
    /// tag. Drives (a) decode-graph slot affinity and (b) block pinning so the
    /// radix LRU doesn't reclaim the session's cached prefix between turns.
    /// `None` degrades to exactly the Layer 1.5 behavior.
    pub session: Option<String>,
    /// HW-1: token offsets where `user` or `tool` turns begin (for MsgStart checkpointing).
    pub turn_boundaries: Vec<usize>,
}

impl Request {
    /// True when `prompt_tokens` agrees with the carried `input_ids`. This is
    /// the one invariant every prompt-rewriting step (text alignment, prompt
    /// compression, chunked prefill) must preserve: the engine sizes its work
    /// from `prompt_tokens` but runs the ids.
    pub fn prompt_ids_agree(&self) -> bool {
        match &self.input_ids {
            Some(ids) => ids.len() == self.prompt_tokens,
            None => true,
        }
    }
}

/// Admission decision for an incoming request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmissionDecision {
    Admit,
    Defer,
}

/// Batch token backlog: sum of remaining prefill tokens for waiting requests
/// plus unprocessed chunked-prefill tokens.
#[derive(Debug, Default, Clone)]
pub struct BatchTokenBacklog {
    pub total: usize,
}

/// Latency-aware admission controller (§5.2).
pub struct AdmissionController {
    pub target_ttft_ms: u64,
    pub target_itl_ms: u64,
    throughput_estimate: Mutex<f64>,
}

impl AdmissionController {
    pub fn new(target_ttft_ms: u64, target_itl_ms: u64) -> Self {
        Self {
            target_ttft_ms,
            target_itl_ms,
            throughput_estimate: Mutex::new(1000.0),
        }
    }

    pub fn predict_ttft(&self, prompt_tokens: usize, batch_token_backlog: usize) -> Duration {
        let total = batch_token_backlog + prompt_tokens;
        let rate = *self
            .throughput_estimate
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        Duration::from_secs_f64(total as f64 / rate.max(1.0))
    }

    pub fn admit(&self, request: &Request, backlog: &BatchTokenBacklog) -> AdmissionDecision {
        // The backlog is computed over the waiting queue, which still contains
        // this request, so adding its prompt again double-counts it. A request
        // that is alone in the queue can never be deferred usefully - nothing
        // else can run in its place - so admitting it is the only livelock-free
        // answer.
        let backlog_excl_self = backlog.total.saturating_sub(request.prompt_tokens);
        if backlog_excl_self == 0 {
            return AdmissionDecision::Admit;
        }
        let solo_predicted = self.predict_ttft(request.prompt_tokens, 0);
        if backlog.total <= request.prompt_tokens
            && solo_predicted.as_millis() as u64 > self.target_ttft_ms
        {
            println!(
                "[AdmissionController] Solo-prompt livelock bypass: admitting oversized request {}",
                request.id
            );
            return AdmissionDecision::Admit;
        }

        if self.target_ttft_ms == 0 {
            return AdmissionDecision::Admit;
        }

        let predicted = self.predict_ttft(request.prompt_tokens, backlog_excl_self);

        // ITL (Inter-Token Latency) check (§5.2): verify expected decode latency does not exceed target limit
        let rate = *self
            .throughput_estimate
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let expected_itl_ms = if rate > 0.0 {
            (1000.0 / rate) as u64
        } else {
            0
        };
        if self.target_itl_ms > 0 && expected_itl_ms > self.target_itl_ms {
            println!(
                "[AdmissionController] Deferring request {} due to ITL constraint violation (expected {}ms > target {}ms)",
                request.id, expected_itl_ms, self.target_itl_ms
            );
            return AdmissionDecision::Defer;
        }

        if predicted.as_millis() as u64 <= self.target_ttft_ms {
            AdmissionDecision::Admit
        } else {
            AdmissionDecision::Defer
        }
    }

    pub fn observe_prefill(&self, prompt_tokens: usize, wall_duration: Duration) {
        let secs = wall_duration.as_secs_f64();
        if secs <= 0.0 || prompt_tokens == 0 {
            return;
        }
        let measured_tps = prompt_tokens as f64 / secs;
        if !measured_tps.is_finite() || measured_tps <= 0.0 {
            return;
        }
        const EMA_ALPHA: f64 = 0.3;
        let mut est = self
            .throughput_estimate
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !est.is_finite() || *est <= 0.0 {
            *est = measured_tps;
        } else {
            *est = *est * (1.0 - EMA_ALPHA) + measured_tps * EMA_ALPHA;
        }
    }

    pub fn throughput_estimate(&self) -> f64 {
        *self
            .throughput_estimate
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }
}

/// The scheduler: manages waiting/running/swapped/paused queues per §5.2.
pub struct Scheduler {
    pub waiting: VecDeque<Request>,
    pub running: Vec<Request>,
    pub swapped: VecDeque<Request>,
    pub paused: VecDeque<Request>, // §5.2.1 — explicitly paused, KV retained
    pub max_batched_tokens: usize,
    pub max_num_seqs: usize,
    /// Tuned by [`SelfTuningController::chunked_prefill_size`](crate::self_tuning::KnobKind::ChunkedPrefillSize) (§5.7): how many tokens from any one prompt are drained per schedule pass.
    /// Drives prefill-vs-decode TTFT balance.
    pub chunked_prefill_size: usize,
    /// T2 (hybrid prefix reuse): when non-zero, every prefill pass is rounded
    /// down to a multiple of this many tokens so the pass ends on a block
    /// boundary. The engine sets this to `grim_memory::BLOCK_SIZE` under
    /// `GRIM_HYBRID_PREFIX=1`; 0 (the default) keeps the old unaligned chunks.
    /// A recurrent-state checkpoint can only be paired with a block-aligned KV
    /// seed, so an unaligned pass end would never be reusable.
    pub prefill_block_align: usize,
    pub admission: AdmissionController,
    pub determinism_mode: DeterminismMode,
    /// Cumulative admission events since scheduler creation.
    /// A request counts once on first admission; a preempted request that is swapped back in.
    admitted_total: usize,
    /// Live KV occupancy source wired by the engine (see [`Scheduler::set_kv_pressure`]).
    /// `None` = legacy token-arithmetic-only pressure.
    kv_pressure: Option<Arc<dyn KvPressureSource>>,
    /// Readiness-driven dispatcher (RRFP idea): under pressure, arbitrates decode (always ready) vs prefill (ready only if budget fits) instead of the fixed prefill-first order.
    /// `None` keeps the legacy fixed-order path.
    readiness: Option<ReadinessDispatcher>,
}

/// Why readiness-driven dispatch matters here.
/// The legacy `schedule()` admits prefill chunks up to the token budget, then returns decode IDs.
const _READINESS_DOC: () = ();

/// Contiguous segment of sequences sharing a LoRA adapter ID.
/// Advisory summary of one `schedule()` call - execution plans row-level segments via [`LoraRowSegment::plan_for_rows`] from the.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoraSegment {
    /// Primary adapter ID (0 = base model, > 0 = fine-tuned adapter).
    pub adapter_id: u32,
    /// Starting sequence offset within the batch.
    pub seq_start: usize,
    /// Number of sequences in this segment.
    pub seq_count: usize,
    /// Sequence IDs belonging to this segment.
    pub seq_ids: Vec<u64>,
}

/// Contiguous segment of *batch rows* sharing one LoRA adapter, for fused multi-LoRA kernel execution (S-LoRA/Punica style) over a stacked `[rows, dim]` matrix.
/// Unlike [`LoraSegment`] (sequence-level, advisory), row segments are the execution contract: `row_start`/`row_count` index packed rows directly,.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoraRowSegment {
    /// Adapter applied to every row in this segment (0 = base model, no delta).
    pub adapter_id: u32,
    /// First row of the segment within the stacked matrix.
    pub row_start: usize,
    /// Number of consecutive rows in the segment.
    pub row_count: usize,
}

impl LoraRowSegment {
    /// Plan contiguous row segments from per-row primary adapter ids.
    /// Rows are consumed in the given order; equal adapter ids adjacent in that order coalesce.
    pub fn plan_for_rows(row_adapters: &[u32]) -> Vec<Self> {
        let mut segments: Vec<Self> = Vec::new();
        for (row, &adapter_id) in row_adapters.iter().enumerate() {
            match segments.last_mut() {
                Some(seg) if seg.adapter_id == adapter_id => seg.row_count += 1,
                _ => segments.push(Self {
                    adapter_id,
                    row_start: row,
                    row_count: 1,
                }),
            }
        }
        segments
    }
}

/// Result of one `schedule()` call — the engine uses this to run the batch.
#[derive(Debug, Default)]
pub struct SchedulerOutput {
    pub prefill_ids: Vec<u64>,
    pub decode_ids: Vec<u64>,
    pub preempted_ids: Vec<u64>,
    /// Advisory grouping of running sequence IDs by primary LoRA adapter ID (0 = base model).
    /// Nothing in the execution path is required to consume this: fused batched LoRA dispatch plans.
    pub adapter_batches: std::collections::HashMap<u32, Vec<u64>>,
    /// Contiguous sequence-level segment descriptors (advisory, same contract
    /// as `adapter_batches`).
    pub lora_segments: Vec<LoraSegment>,
}

/// Read-only queue counts for status and observability surfaces.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SchedulerSnapshot {
    pub active_requests: usize,
    pub waiting_requests: usize,
    /// Cumulative admissions since scheduler creation (`Scheduler:: admitted_total`) -
    /// matches the `grim_scheduler_admitted_requests` counter semantics on the serve surface.
    pub admitted_requests: usize,
    pub paused_requests: usize,
}

impl SchedulerOutput {
    pub fn is_empty(&self) -> bool {
        self.prefill_ids.is_empty() && self.decode_ids.is_empty()
    }
}

impl Scheduler {
    /// Return queue counts without exposing the scheduler's collections to
    /// status consumers.
    pub fn snapshot(&self) -> SchedulerSnapshot {
        SchedulerSnapshot {
            active_requests: self.running.len(),
            waiting_requests: self.waiting.len(),
            admitted_requests: self.admitted_total,
            paused_requests: self.paused.len(),
        }
    }

    pub fn new(
        max_batched_tokens: usize,
        max_num_seqs: usize,
        admission: AdmissionController,
    ) -> Self {
        Self {
            waiting: VecDeque::new(),
            running: Vec::new(),
            swapped: VecDeque::new(),
            paused: VecDeque::new(),
            max_batched_tokens,
            max_num_seqs,
            chunked_prefill_size: 512,
            prefill_block_align: 0,
            admission,
            determinism_mode: DeterminismMode::Relaxed,
            admitted_total: 0,
            kv_pressure: None,
            readiness: None,
        }
    }

    /// Enable readiness-driven dispatch (RRFP idea).
    /// When set, `schedule()` uses the [`ReadinessDispatcher`] to arbitrate decode-before-prefill under pressure instead of the legacy.
    pub fn set_readiness_dispatch(&mut self, dispatcher: Option<ReadinessDispatcher>) {
        self.readiness = dispatcher;
    }

    /// Wire a live KV occupancy source (§5.2): when occupancy exceeds [`KV_PRESSURE_THRESHOLD`], the scheduler enters memory pressure regardless
    /// of token arithmetic - preemption and chunked draining then react to actual pool exhaustion, not just prompt-token sums.
    pub fn set_kv_pressure(&mut self, source: Arc<dyn KvPressureSource>) {
        self.kv_pressure = Some(source);
    }

    /// Current effective pressure signal: `true` when token arithmetic OR
    /// wired KV occupancy indicates pressure.
    fn kv_memory_pressure(&self) -> bool {
        self.kv_pressure
            .as_ref()
            .map(|s| s.kv_occupancy() >= KV_PRESSURE_THRESHOLD)
            .unwrap_or(false)
    }

    pub fn enqueue(&mut self, request: Request) {
        self.waiting.push_back(request);
    }

    pub fn compute_token_backlog(&self) -> BatchTokenBacklog {
        let mut total = 0usize;
        for r in &self.waiting {
            total += r.prompt_tokens;
        }
        BatchTokenBacklog { total }
    }

    /// Called once per engine tick. Decides what runs this step.
    pub fn chunk_offsets(&self) -> std::collections::HashMap<u64, (usize, usize)> {
        self.running
            .iter()
            .chain(self.waiting.iter())
            .filter(|r| r.consumed_tokens > 0 && r.consumed_tokens < r.prompt_tokens)
            .map(|r| (r.id, (r.consumed_tokens, r.prompt_tokens)))
            .collect()
    }

    pub fn schedule(&mut self) -> SchedulerOutput {
        if self.determinism_mode == DeterminismMode::Strict {
            // Sort waiting queue deterministically by request ID
            let mut temp: Vec<Request> = self.waiting.drain(..).collect();
            temp.sort_by_key(|r| r.id);
            self.waiting = temp.into();

            // Sort running list deterministically by request ID
            self.running.sort_by_key(|r| r.id);
        } else {
            // Admission policy (see `Request::priority`): higher priority first, arrival order breaking ties (stable sort).
            // Checked before sorting so the common already-ordered case stays allocation-free.
            let has_inversion = (1..self.waiting.len())
                .any(|i| self.waiting[i - 1].priority < self.waiting[i].priority);
            if has_inversion {
                let mut temp: Vec<Request> = self.waiting.drain(..).collect();
                temp.sort_by_key(|r| std::cmp::Reverse(r.priority));
                self.waiting = temp.into();
            }
        }

        let backlog = self.compute_token_backlog();
        let total_running_tokens: usize = self
            .running
            .iter()
            .map(|r| r.prompt_tokens.saturating_sub(r.consumed_tokens))
            .sum();
        let pressure_active = backlog.total > self.max_batched_tokens
            || self.waiting.len() > 10
            || total_running_tokens > self.max_batched_tokens
            || self.kv_memory_pressure();

        // Swap-in (§5.2): once pressure lifts, preempted requests re-enter admission from the FRONT of `waiting` (older than new arrivals).
        // `consumed_tokens` is preserved across the swap, so chunked prefill resumes at the true offset, and.
        if !pressure_active {
            let mut swap_back = Vec::new();
            while let Some(r) = self.swapped.pop_front() {
                let already_tracked = self.waiting.iter().any(|w| w.id == r.id)
                    || self.running.iter().any(|w| w.id == r.id);
                if !already_tracked {
                    swap_back.push(r);
                }
            }
            for r in swap_back.into_iter().rev() {
                self.waiting.push_front(r);
            }
        }

        // 0. Admission control: defer requests that would bust the TTFT budget.
        let mut admitted = VecDeque::new();
        while let Some(r) = self.waiting.pop_front() {
            if self.admission.admit(&r, &backlog) == AdmissionDecision::Admit {
                admitted.push_back(r);
            } else {
                self.waiting.push_back(r);
                break;
            }
        }

        let mut output = SchedulerOutput::default();

        // Preemption check (§5.2): swap the lowest-priority, earliest-arrived running sequence to `swapped` under token pressure.
        // Victims return via the swap-in path above once pressure lifts (see `Request::priority` for the single.
        if pressure_active
            && total_running_tokens > self.max_batched_tokens
            && !self.running.is_empty()
        {
            // Sort running sequences by priority ascending (lowest first;
            // stable sort keeps earliest-arrived first within a priority).
            self.running.sort_by_key(|r| r.priority);
            let preempted = self.running.remove(0);
            output.preempted_ids.push(preempted.id);
            println!(
                "[Scheduler] Preemption: Swapping request {} to host queue (priority {})",
                preempted.id, preempted.priority
            );
            self.swapped.push_back(preempted);
        }

        // 1. Admit from admitted queue up to budget.
        let mut total_prefill = 0usize;
        let current_running = self.running.len();

        // Readiness-driven decode-first interleaving (RRFP idea).
        // The engine runs all admitted prefills before any decode this tick, so under pressure a.
        let defer_prefill_this_tick = if self.readiness.is_some() && pressure_active {
            let decode_ready: Vec<&Request> = self
                .running
                .iter()
                .filter(|r| r.consumed_tokens >= r.prompt_tokens)
                .collect();
            if decode_ready.is_empty() {
                false
            } else if let Some(ref readiness) = self.readiness {
                // Submit one ready-decode task per decode-eligible request,
                // keyed by request id so they don't collide in the ready set.
                for r in &decode_ready {
                    readiness.submit_task(
                        r.id,
                        r.id,
                        TaskKind::ForwardDecode,
                        READINESS_DECODE_PRIORITY,
                        0,
                    );
                }
                // Arbitration: decode (no dependencies) always wins over a
                // contending prefill, so a decode task is returned.
                readiness
                    .arbitrate()
                    .map(|t| t.kind == TaskKind::ForwardDecode)
                    .unwrap_or(false)
            } else {
                false
            }
        } else {
            false
        };
        let decode_deferred_prefill = defer_prefill_this_tick;

        while let Some(r) = admitted.pop_front() {
            if current_running + output.prefill_ids.len() >= self.max_num_seqs {
                self.waiting.push_back(r);
                continue;
            }

            // Honor the decode-first arbitration: when decode won, defer new
            // prefill admission to next tick so decode runs this tick.
            if decode_deferred_prefill {
                self.waiting.push_back(r);
                continue;
            }
            // Chunked prefill (Sarathi-Serve style, §5.2): drain tokens up to chunked_prefill_size only under load.
            // Chunks operate on the REMAINING unconsumed tokens - F9 (audit): the previous code assigned `consumed_tokens.
            let remaining_before = r.prompt_tokens.saturating_sub(r.consumed_tokens);
            if remaining_before == 0 {
                // Fully prefilled before leaving the batch (a swap-in): no prefill work remains, so it
                // re-enters `running` directly and becomes decode-eligible this pass instead of paying a zero-token prefill pass.
                match self.running.iter().position(|e| e.id == r.id) {
                    Some(pos) => self.running[pos] = r,
                    None => {
                        self.admitted_total += 1;
                        self.running.push(r);
                    }
                }
                continue;
            }
            let chunk_size = if pressure_active {
                remaining_before.min(self.chunked_prefill_size)
            } else {
                remaining_before
            };
            // T2: round the pass down to a block boundary (see
            // `prefill_block_align`). The leftover partial-block tail stays for
            // the next pass, which is exactly what makes the pass end a depth
            // the recurrent checkpoint can be paired with. A chunk that is
            // already smaller than the block size is left alone — it is the
            // final tail by construction.
            //
            // When the prompt length is itself a block multiple, the last pass
            // would otherwise end at the prompt end, but the admission seed is
            // capped at `len - 1` and rounds down — so the reusable depth is
            // one block earlier (`len - B`). Leaving that last block for a
            // final pass creates the boundary the checkpoint needs.
            let chunk_size = if self.prefill_block_align > 0 {
                let b = self.prefill_block_align;
                if chunk_size == remaining_before
                    && remaining_before > b
                    && remaining_before % b == 0
                {
                    remaining_before - b
                } else {
                    let aligned = chunk_size - (chunk_size % b);
                    if aligned > 0 { aligned } else { chunk_size }
                }
            } else {
                chunk_size
            };
            if total_prefill + chunk_size > self.max_batched_tokens {
                self.waiting.push_back(r);
                break;
            }

            total_prefill += chunk_size;
            let new_consumed = r.consumed_tokens + chunk_size;
            let remaining_tokens = r.prompt_tokens.saturating_sub(new_consumed);
            output.prefill_ids.push(r.id);
            let mut running_req = r.clone();
            running_req.consumed_tokens = new_consumed;
            // One running entry per request: a chunked request re-enters through `waiting` every pass, and pushing a fresh copy each time accumulated duplicates (a 3-pass prefill left 3 entries, tripling that request's decode work every tick and letting preemption swap one copy while another kept running).
            // Replace the prior entry instead of appending.
            match self.running.iter().position(|e| e.id == r.id) {
                Some(pos) => self.running[pos] = running_req,
                None => {
                    self.admitted_total += 1;
                    self.running.push(running_req);
                }
            }

            if pressure_active {
                // Return all other admitted requests back to the front of the waiting queue
                while let Some(leftover) = admitted.pop_back() {
                    self.waiting.push_back(leftover);
                }
                if remaining_tokens > 0 {
                    let mut remainder_req = r.clone();
                    remainder_req.consumed_tokens = new_consumed;
                    self.waiting.push_back(remainder_req);
                }
                break;
            } else if remaining_tokens > 0 {
                let mut remainder_req = r.clone();
                remainder_req.consumed_tokens = new_consumed;
                self.waiting.push_back(remainder_req);
            }
        }

        // 2. Return decode IDs for already-running sequences.
        for r in &self.running {
            if !output.prefill_ids.contains(&r.id) && r.consumed_tokens >= r.prompt_tokens {
                output.decode_ids.push(r.id);
            }
        }

        // 3. Batched LoRA sub-batching grouping (§4.5 requirements)
        // Group running sequences by actual adapter properties to optimize fused kernel pipelines
        let mut adapter_batches: std::collections::HashMap<u32, Vec<u64>> =
            std::collections::HashMap::new();
        for r in &self.running {
            let primary_adapter = r.adapter_ids.first().copied().unwrap_or(0);
            adapter_batches
                .entry(primary_adapter)
                .or_default()
                .push(r.id);
        }

        // Build deterministic contiguous segments for fused Multi-LoRA kernel execution
        let mut sorted_adapters: Vec<u32> = adapter_batches.keys().copied().collect();
        sorted_adapters.sort_unstable();

        let mut lora_segments = Vec::new();
        let mut seq_offset = 0;
        for adapter_id in sorted_adapters {
            if let Some(seq_ids) = adapter_batches.get(&adapter_id) {
                let count = seq_ids.len();
                lora_segments.push(LoraSegment {
                    adapter_id,
                    seq_start: seq_offset,
                    seq_count: count,
                    seq_ids: seq_ids.clone(),
                });
                seq_offset += count;
            }
        }

        output.adapter_batches = adapter_batches;
        output.lora_segments = lora_segments;

        output
    }

    /// Called after a sequence completes.
    pub fn finish(&mut self, id: u64) {
        self.running.retain(|r| r.id != id);
        self.swapped.retain(|r| r.id != id);
        self.paused.retain(|r| r.id != id);
    }

    /// Pause a running request - moves it to `paused` queue, keeping its KV state alive (ref-counted, per §5.4).
    /// The request will not be selected for the running batch until `resume` is called.
    pub fn pause(&mut self, id: u64) -> bool {
        if let Some(pos) = self.running.iter().position(|r| r.id == id) {
            let r = self.running.remove(pos);
            self.paused.push_back(r);
            return true;
        }
        false
    }

    /// Resume a paused request — moves it back to running. O(1), KV
    /// blocks stay alive since the request was never evicted.
    pub fn resume(&mut self, id: u64) -> bool {
        if let Some(pos) = self.paused.iter().position(|r| r.id == id) {
            if let Some(r) = self.paused.remove(pos) {
                self.running.push(r);
                return true;
            }
        }
        false
    }

    /// Returns true if the request is currently paused.
    pub fn is_paused(&self, id: u64) -> bool {
        self.paused.iter().any(|r| r.id == id)
    }
}

// WI 3.4.1 / 3.4.5 - Hybrid CPU/GPU attention offload (APEX-style).
// The *decision* of how to partition a sequence's KV blocks between GPU and CPU for.

/// Partition a sequence's physical block list into device-resident and host-offloaded halves, based on each block's current `CacheTier`.
/// Per WI 3.4.1: for a given decode step, once some KV blocks are on the.
pub fn plan_hybrid_attention_step(
    physical_ids: &[grim_kvtransport::BlockId],
    spill: &grim_kvtransport::SharedSpillManager,
) -> (
    Vec<grim_kvtransport::BlockId>,
    Vec<grim_kvtransport::BlockId>,
) {
    use grim_kvtransport::CacheTier;

    let mut device_blocks = Vec::new();
    let mut host_blocks = Vec::new();
    for &id in physical_ids {
        match spill.get_tier(id) {
            // Offloaded tiers → host side.
            Some(CacheTier::HostRam) | Some(CacheTier::NvMe) => host_blocks.push(id),
            // GPU-resident (explicit Gpu, NvMeWeightStream, or None for fresh
            // alloc) → device side.
            Some(CacheTier::Gpu) | Some(CacheTier::NvMeWeightStream) | None => {
                device_blocks.push(id)
            }
            // Peer-GPU resident (D2D partial pass on the far card, tiered-KV
            // plan §3/§4) → device side.
            Some(CacheTier::PeerGpu) => device_blocks.push(id),
        }
    }
    (device_blocks, host_blocks)
}

// ── Tiered-KV residency planning (Lane P / B3) ───────────────────────────────
//
// `plan_hybrid_attention_step` stays as the back-compat two-bucket seam; the
// tiered path below returns per-tier groups in FIXED ascending block order so
// the downstream exact-LSE merge is deterministic (no HashMap iteration
// anywhere in the plan path).

/// Per-tier attention plan for one decode step. Groups are in fixed ascending
/// block order; `plan_hash` is FNV-1a over the (tier, block-id) stream, so the
/// same input always yields the same plan AND the same hash.
///
/// NOTE on plan-hash conventions: this is a PER-TIER residency plan hash (full
/// 64-bit block ids mixed with a tier tag). It is intentionally a DIFFERENT
/// plan type from grim-memory's `moment_residual` plan hash, which hashes a
/// hit/miss plan keyed by (logical index, pid). The two hashes must never be
/// compared or conflated by the ladder — each is only ever compared against
/// hashes of its own plan type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TieredAttentionPlan {
    /// Hot tier: KV on the compute card (or fresh/weight-stream allocs).
    pub hot: Vec<grim_kvtransport::BlockId>,
    /// Warm/peer tier: KV resident on the secondary GPU, attended D2D.
    pub peer: Vec<grim_kvtransport::BlockId>,
    /// Cool tier: pinned host RAM.
    pub cool: Vec<grim_kvtransport::BlockId>,
    /// Cold tier: NVMe.
    pub cold: Vec<grim_kvtransport::BlockId>,
    /// FNV-1a 64-bit hash over the ordered (tier, block-id) stream.
    pub plan_hash: u64,
}

impl TieredAttentionPlan {
    fn group_hash(&self) -> u64 {
        const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
        fn mix(mut h: u64, tier: u8, id: grim_kvtransport::BlockId) -> u64 {
            // Mix ALL 8 bytes of the block id (previously only the low 32
            // bits collided for ids differing above bit 32).
            let id64 = id as u64;
            for b in [
                tier,
                id64 as u8,
                (id64 >> 8) as u8,
                (id64 >> 16) as u8,
                (id64 >> 24) as u8,
                (id64 >> 32) as u8,
                (id64 >> 40) as u8,
                (id64 >> 48) as u8,
                (id64 >> 56) as u8,
            ] {
                h ^= b as u64;
                h = h.wrapping_mul(FNV_PRIME);
            }
            h
        }
        let mut h = FNV_OFFSET;
        for &id in &self.hot {
            h = mix(h, 0, id);
        }
        for &id in &self.peer {
            h = mix(h, 1, id);
        }
        for &id in &self.cool {
            h = mix(h, 2, id);
        }
        for &id in &self.cold {
            h = mix(h, 3, id);
        }
        h
    }
}

/// Per-tier plan for a decode step, with groups in fixed ascending block order
/// (deterministic, no HashMap iteration) and a stable plan hash. Unknown tiers
/// (`None` for fresh allocs) and weight-stream blocks count as hot.
pub fn plan_tiered_attention_step(
    physical_ids: &[grim_kvtransport::BlockId],
    spill: &grim_kvtransport::SharedSpillManager,
) -> TieredAttentionPlan {
    use grim_kvtransport::CacheTier;

    // Fixed ascending order: deterministic regardless of caller's input order.
    let mut ids: Vec<grim_kvtransport::BlockId> = physical_ids.to_vec();
    ids.sort_unstable();
    let mut plan = TieredAttentionPlan {
        hot: Vec::new(),
        peer: Vec::new(),
        cool: Vec::new(),
        cold: Vec::new(),
        plan_hash: 0,
    };
    for id in ids {
        match spill.get_tier(id) {
            Some(CacheTier::PeerGpu) => plan.peer.push(id),
            Some(CacheTier::HostRam) => plan.cool.push(id),
            Some(CacheTier::NvMe) => plan.cold.push(id),
            // Hot tier: explicit Gpu, fresh allocs, weight-stream blocks.
            Some(CacheTier::Gpu) | Some(CacheTier::NvMeWeightStream) | None => plan.hot.push(id),
        }
    }
    plan.plan_hash = plan.group_hash();
    plan
}

// ── KV VRAM budget + heat ledger (two per-card budgets, one ledger) ──────────
//
// NOTE (Lane P report): NO pre-existing VRAM budget/heat-ledger type for KV
// residency existed in grim-memory or grim-scheduler (`moe_budget` covers MoE
// expert tiers, not KV). This is the minimal deterministic in-crate stub so
// Lane G/F can attach the real ledger later; every decision is a pure function
// of (budget, block heat, lookahead).

/// Per-card KV residency budgets (tiered-KV plan §3: two per-card budgets, one
/// ledger — NOT a global LRU).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvVramBudget {
    /// Blocks allowed on the hot (compute) card's KV segment.
    pub hot_capacity_blocks: usize,
    /// Blocks allowed in the peer card's KV arena.
    pub peer_capacity_blocks: usize,
}

impl Default for KvVramBudget {
    fn default() -> Self {
        Self {
            hot_capacity_blocks: 4096,
            peer_capacity_blocks: 4096,
        }
    }
}

impl KvVramBudget {
    /// Constant fallback used before Lane M's A2 peer-BW probe publishes arena
    /// sizing defaults (plan B3 dependency note).
    pub fn fallback() -> Self {
        Self::default()
    }
}

/// One residency action emitted by the ledger for a step. Deterministic:
/// victims and promotees are chosen by (ascending heat, ascending block id).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TierAction {
    /// Block stays where it is.
    Stay(grim_kvtransport::BlockId),
    /// Demote a hot-resident block (budget exceeded): to the peer card first,
    /// else cool, else cold.
    Demote(grim_kvtransport::BlockId, DemoteTarget),
    /// Promote a block up one tier (hot budget freed / one-step lookahead).
    Promote(grim_kvtransport::BlockId, DemoteTarget),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DemoteTarget {
    /// Peer GPU card (D2D).
    Peer,
    /// Pinned host RAM.
    Cool,
    /// NVMe — pressure escalation: emitted only when BOTH the peer arena and
    /// the cool (pinned host) pool are at capacity. The stub sizes the cool
    /// pool as `hot_capacity_blocks` (the host pool is provisioned like the
    /// hot card's KV segment); the real ledger (Lane G/F) replaces this.
    Cold,
}

/// Deterministic KV budget ledger: two per-card budgets + per-block heat.
/// Decisions are pure functions of (budget, block heat, lookahead).
#[derive(Debug, Clone)]
pub struct KvBudgetLedger {
    budget: KvVramBudget,
    /// Per-block access heat (BTreeMap: ascending iteration).
    heat: std::collections::BTreeMap<grim_kvtransport::BlockId, u32>,
    hot_resident: std::collections::BTreeSet<grim_kvtransport::BlockId>,
    peer_resident: std::collections::BTreeSet<grim_kvtransport::BlockId>,
    /// Bookkeeping for the cool (pinned host) tier; bounded by
    /// `hot_capacity_blocks` in this stub (see [`DemoteTarget::Cold`]).
    cool_resident: std::collections::BTreeSet<grim_kvtransport::BlockId>,
}

impl KvBudgetLedger {
    pub fn new(budget: KvVramBudget) -> Self {
        Self {
            budget,
            heat: std::collections::BTreeMap::new(),
            hot_resident: std::collections::BTreeSet::new(),
            peer_resident: std::collections::BTreeSet::new(),
            cool_resident: std::collections::BTreeSet::new(),
        }
    }

    pub fn budget(&self) -> &KvVramBudget {
        &self.budget
    }

    pub fn heat_of(&self, block_id: grim_kvtransport::BlockId) -> u32 {
        self.heat.get(&block_id).copied().unwrap_or(0)
    }

    pub fn hot_resident_count(&self) -> usize {
        self.hot_resident.len()
    }

    pub fn peer_resident_count(&self) -> usize {
        self.peer_resident.len()
    }

    pub fn cool_resident_count(&self) -> usize {
        self.cool_resident.len()
    }

    pub fn is_peer_resident(&self, block_id: grim_kvtransport::BlockId) -> bool {
        self.peer_resident.contains(&block_id)
    }

    /// Release blocks whose sequence finished / KV was freed. Frees hot-card
    /// budget so the next `step` can promote peer-resident blocks back
    /// (tiered-KV plan §3: promotion on free / one-step lookahead). Heat is
    /// retained — a freed block that returns keeps its history.
    pub fn release(&mut self, ids: &[grim_kvtransport::BlockId]) {
        for id in ids {
            self.hot_resident.remove(id);
            self.peer_resident.remove(id);
            self.cool_resident.remove(id);
        }
    }

    /// One ledger step: `accessed` blocks get heat +1 and are (re)admitted to
    /// the hot card; `lookahead` blocks are predicted needed next step.
    /// Returns the residency actions in deterministic order:
    ///   1. Demotions — while the hot card is over budget, the least-hot
    ///      hot-resident block not accessed or lookahead-marked this step
    ///      (tie-break: lowest block id) demotes to peer if the peer budget has
    ///      room, else to cool if the cool pool has room, else to cold
    ///      (pressure escalation).
    ///   2. Re-admission promotions — an accessed block that WAS peer-resident
    ///      physically moved tiers, so a `TierAction::Promote` is emitted for
    ///      it: the caller must run a D2D promote or the ledger's view and the
    ///      hardware's residency silently diverge.
    ///   3. Budget promotions — while the hot card has free budget, the hottest
    ///      peer-resident block promotes back to hot (lookahead-marked blocks
    ///      first; one tier per step; tie-break: lowest block id).
    pub fn step(
        &mut self,
        accessed: &[grim_kvtransport::BlockId],
        lookahead: &[grim_kvtransport::BlockId],
    ) -> Vec<TierAction> {
        // Heat accounting for accessed blocks (ascending id order).
        let mut accessed_ids: Vec<grim_kvtransport::BlockId> = accessed.to_vec();
        accessed_ids.sort_unstable();
        accessed_ids.dedup();
        // Blocks that were peer-resident and are re-admitted to hot this step:
        // a physical D2D promote is required, so a Promote action MUST be
        // emitted (previously the ledger silently moved them, diverging from
        // the hardware).
        let mut readmitted_from_peer: Vec<grim_kvtransport::BlockId> = Vec::new();
        for id in &accessed_ids {
            *self.heat.entry(*id).or_insert(0) += 1;
            if self.peer_resident.remove(id) {
                readmitted_from_peer.push(*id);
            }
            self.hot_resident.insert(*id);
        }
        let lookahead_set: std::collections::BTreeSet<grim_kvtransport::BlockId> =
            lookahead.iter().copied().collect();

        let mut actions = Vec::new();

        // 1. Demote while the hot card is over budget.
        while self.hot_resident.len() > self.budget.hot_capacity_blocks {
            let Some(victim) = self.demote_victim(&accessed_ids, &lookahead_set) else {
                break; // everything hot is hot-right-now: keep (deterministic no-op)
            };
            let target = if self.peer_resident.len() < self.budget.peer_capacity_blocks {
                DemoteTarget::Peer
            } else if self.cool_resident.len() < self.budget.hot_capacity_blocks {
                DemoteTarget::Cool
            } else {
                // Peer AND cool at capacity: escalate to cold (NVMe).
                DemoteTarget::Cold
            };
            self.hot_resident.remove(&victim);
            match target {
                DemoteTarget::Peer => {
                    self.cool_resident.remove(&victim);
                    self.peer_resident.insert(victim);
                }
                DemoteTarget::Cool => {
                    self.cool_resident.insert(victim);
                }
                DemoteTarget::Cold => {
                    self.cool_resident.remove(&victim);
                }
            }
            // Cool/cold targets are bookkeeping-only in this stub — Lane G/F
            // attach the real spill path here.
            actions.push(TierAction::Demote(victim, target));
        }

        // 2. Re-admission promotions (physical tier moves for accessed blocks).
        for id in readmitted_from_peer {
            actions.push(TierAction::Promote(id, DemoteTarget::Peer));
        }

        // 3. Promote while the hot card has free budget (free / one-step
        //    lookahead). Prefer lookahead-marked, then highest heat.
        while self.hot_resident.len() < self.budget.hot_capacity_blocks
            && !self.peer_resident.is_empty()
        {
            let Some(promotee) = self.promote_candidate(&lookahead_set) else {
                break;
            };
            self.peer_resident.remove(&promotee);
            self.hot_resident.insert(promotee);
            actions.push(TierAction::Promote(promotee, DemoteTarget::Peer));
        }

        // Blocks untouched this step Stay (explicit, for plan consumers).
        for &id in &accessed_ids {
            actions.push(TierAction::Stay(id));
        }
        actions
    }

    /// Deterministic demotion victim: least heat, lowest id, excluding blocks
    /// accessed or lookahead-marked this step.
    fn demote_victim(
        &self,
        accessed: &[grim_kvtransport::BlockId],
        lookahead: &std::collections::BTreeSet<grim_kvtransport::BlockId>,
    ) -> Option<grim_kvtransport::BlockId> {
        self.hot_resident
            .iter()
            .filter(|id| !accessed.contains(id) && !lookahead.contains(id))
            .copied()
            .min_by_key(|id| (self.heat_of(*id), *id))
    }

    /// Deterministic promotion candidate: hottest peer-resident block,
    /// lookahead-marked first, tie-break lowest id.
    fn promote_candidate(
        &self,
        lookahead: &std::collections::BTreeSet<grim_kvtransport::BlockId>,
    ) -> Option<grim_kvtransport::BlockId> {
        self.peer_resident.iter().copied().min_by_key(|id| {
            (
                !lookahead.contains(id),
                std::cmp::Reverse(self.heat_of(*id)),
                *id,
            )
        })
    }
}

#[cfg(test)]
mod hybrid_tests {
    use super::*;

    fn make_spill() -> grim_kvtransport::SharedSpillManager {
        let dir = std::env::temp_dir().join(format!(
            "grim_hybrid_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        grim_kvtransport::SharedSpillManager::new(dir, 64).unwrap()
    }

    #[test]
    fn all_gpu_resident_blocks_go_to_device_partition() {
        let spill = make_spill();
        // No demotions: all blocks are None (GPU-resident).
        let ids = vec![0usize, 1, 2, 3];
        let (device, host) = plan_hybrid_attention_step(&ids, &spill);
        assert_eq!(device, ids);
        assert!(host.is_empty());
    }

    #[test]
    fn demoted_blocks_go_to_host_partition() {
        let spill = make_spill();
        // Demote blocks 1 and 3 to HostRam.
        spill
            .demote_to_host(1, vec![0.0; 64], vec![0.0; 64])
            .unwrap();
        spill
            .demote_to_host(3, vec![0.0; 64], vec![0.0; 64])
            .unwrap();
        let ids = vec![0usize, 1, 2, 3];
        let (device, host) = plan_hybrid_attention_step(&ids, &spill);
        assert_eq!(device, vec![0, 2], "GPU-resident blocks");
        assert_eq!(host, vec![1, 3], "offloaded blocks");
    }

    #[test]
    fn empty_block_list_returns_empty_partitions() {
        let spill = make_spill();
        let (device, host) = plan_hybrid_attention_step(&[], &spill);
        assert!(device.is_empty());
        assert!(host.is_empty());
    }

    #[test]
    fn mixed_nvme_and_hostram_all_go_to_host() {
        let spill = make_spill();
        spill
            .demote_to_host(0, vec![0.0; 64], vec![0.0; 64])
            .unwrap();
        spill
            .demote_to_host(1, vec![0.0; 64], vec![0.0; 64])
            .unwrap();
        spill.demote_to_nvme(1).unwrap(); // block 1 → NvMe
        // block 0 stays HostRam, block 1 → NvMe, block 2 is GPU-resident.
        let ids = vec![0usize, 1, 2];
        let (device, host) = plan_hybrid_attention_step(&ids, &spill);
        assert_eq!(device, vec![2]);
        assert_eq!(host, vec![0, 1]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admit_under_load() {
        let ctrl = AdmissionController::new(2000, 100);
        let backlog = BatchTokenBacklog { total: 0 };
        let req = Request {
            id: 1,
            prompt_tokens: 100,
            priority: 0,
            consumed_tokens: 0,
            ..Default::default()
        };
        assert_eq!(ctrl.admit(&req, &backlog), AdmissionDecision::Admit);
    }

    #[test]
    fn schedule_basic() {
        let ctrl = AdmissionController::new(2000, 100);
        let mut sched = Scheduler::new(4096, 8, ctrl);
        sched.enqueue(Request {
            id: 1,
            prompt_tokens: 128,
            priority: 0,
            consumed_tokens: 0,
            ..Default::default()
        });
        sched.enqueue(Request {
            id: 2,
            prompt_tokens: 256,
            priority: 0,
            consumed_tokens: 0,
            ..Default::default()
        });
        let out = sched.schedule();
        assert_eq!(out.prefill_ids.len(), 2);
    }

    #[test]
    fn scheduler_budget_limit() {
        let ctrl = AdmissionController::new(0, 0);
        let mut sched = Scheduler::new(128, 2, ctrl);
        sched.enqueue(Request {
            id: 1,
            prompt_tokens: 128,
            priority: 0,
            consumed_tokens: 0,
            ..Default::default()
        });
        sched.enqueue(Request {
            id: 2,
            prompt_tokens: 128,
            priority: 0,
            consumed_tokens: 0,
            ..Default::default()
        });
        let out = sched.schedule();
        assert_eq!(out.prefill_ids.len(), 1);
        let out2 = sched.schedule();
        assert_eq!(out2.prefill_ids.len(), 1);
    }

    #[test]
    fn pause_and_resume_moves_request() {
        let ctrl = AdmissionController::new(0, 0);
        let mut sched = Scheduler::new(4096, 8, ctrl);
        sched.enqueue(Request {
            id: 1,
            prompt_tokens: 128,
            priority: 0,
            consumed_tokens: 0,
            ..Default::default()
        });
        let _ = sched.schedule();
        assert_eq!(sched.running.len(), 1);
        assert_eq!(sched.paused.len(), 0);

        assert!(sched.pause(1));
        assert_eq!(sched.running.len(), 0);
        assert_eq!(sched.paused.len(), 1);
        assert!(sched.is_paused(1));

        assert!(sched.resume(1));
        assert_eq!(sched.running.len(), 1);
        assert_eq!(sched.paused.len(), 0);
        assert!(!sched.is_paused(1));
    }

    #[test]
    fn pause_unknown_request_is_noop() {
        let ctrl = AdmissionController::new(0, 0);
        let mut sched = Scheduler::new(4096, 8, ctrl);
        assert!(!sched.pause(42));
        assert!(!sched.resume(42));
        assert!(!sched.is_paused(42));
    }

    #[test]
    fn paused_requests_are_not_rescheduled() {
        let ctrl = AdmissionController::new(0, 0);
        let mut sched = Scheduler::new(4096, 8, ctrl);
        sched.enqueue(Request {
            id: 1,
            prompt_tokens: 128,
            priority: 0,
            consumed_tokens: 0,
            ..Default::default()
        });
        let _ = sched.schedule();
        assert_eq!(sched.running.len(), 1);

        sched.pause(1);
        let out = sched.schedule();
        assert!(out.decode_ids.is_empty(), "paused request must not run");
        assert_eq!(sched.paused.len(), 1);
    }

    #[test]
    fn test_strict_queue_sorting() {
        let ctrl = AdmissionController::new(0, 0);
        let mut sched = Scheduler::new(4096, 8, ctrl);
        sched.determinism_mode = DeterminismMode::Strict;

        // Enqueue requests out of ID order
        sched.enqueue(Request {
            id: 3,
            prompt_tokens: 128,
            priority: 0,
            consumed_tokens: 0,
            ..Default::default()
        });
        sched.enqueue(Request {
            id: 1,
            prompt_tokens: 128,
            priority: 0,
            consumed_tokens: 0,
            ..Default::default()
        });
        sched.enqueue(Request {
            id: 2,
            prompt_tokens: 128,
            priority: 0,
            consumed_tokens: 0,
            ..Default::default()
        });

        let out = sched.schedule();
        // They should be admitted in order: 1, 2, 3
        assert_eq!(out.prefill_ids, vec![1, 2, 3]);
    }

    #[test]
    fn test_scheduler_solo_prompt_floor_check() {
        // Target TTFT = 50ms, throughput rate = 1000 tokens/sec
        // Oversized single request = 100 tokens -> predicted TTFT = 100ms
        let ctrl = AdmissionController::new(50, 0);
        // Force throughput estimate to 100.0 so 100 tokens = 1000ms > 50ms target
        *ctrl
            .throughput_estimate
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = 100.0;

        let mut sched = Scheduler::new(4096, 8, ctrl);
        sched.enqueue(Request {
            id: 1,
            prompt_tokens: 100,
            priority: 0,
            consumed_tokens: 0,
            ..Default::default()
        });
        let out = sched.schedule();
        // Livelock floor bypass: should still admit it since backlog is empty
        assert_eq!(out.prefill_ids, vec![1]);
    }

    #[test]
    fn solo_request_over_ttft_target_is_admitted() {
        // A lone waiting request must never be deferred: the backlog includes
        // the request itself, so predicting prompt + backlog double-counts it
        // (1005 tok at 1000 tok/s = 2.01 s > the 2 s target) and deferring
        // forever is a livelock.
        let ctrl = AdmissionController::new(2000, 0);
        let mut sched = Scheduler::new(4096, 8, ctrl);
        sched.enqueue(Request {
            id: 1,
            prompt_tokens: 1005,
            priority: 0,
            consumed_tokens: 0,
            ..Default::default()
        });
        let out = sched.schedule();
        assert_eq!(out.prefill_ids, vec![1]);
    }

    #[test]
    fn test_chunked_prefill_draining() {
        let ctrl = AdmissionController::new(0, 0);
        let mut sched = Scheduler::new(4096, 8, ctrl);
        sched.chunked_prefill_size = 50;

        // Enqueue multiple items to active pressure (pressure_active = true)
        for i in 0..15 {
            sched.enqueue(Request {
                id: i,
                prompt_tokens: 120,
                priority: 0,
                consumed_tokens: 0,
                ..Default::default()
            });
        }
        let out = sched.schedule();
        // First schedule pass: should consume 50 tokens of request 0, return ID, request stays in queue
        assert_eq!(out.prefill_ids, vec![0]);
        // Request 0 has 120 total tokens; 50 consumed, 70 remaining
        let req0_waiting = sched
            .waiting
            .iter()
            .find(|r| r.id == 0)
            .expect("request 0 in waiting");
        assert_eq!(req0_waiting.consumed_tokens, 50);
        assert_eq!(req0_waiting.prompt_tokens, 120);
    }

    /// F9 (audit): consumed_tokens must ACCUMULATE across scheduling passes, not reset to the current chunk's size.
    /// A 120-token prompt under pressure with chunk size 50 drains 50 → 100 → 120.
    #[test]
    fn test_chunked_prefill_accumulates_across_passes() {
        let ctrl = AdmissionController::new(0, 0);
        // Small max_batched_tokens so backlog alone (120 > 100) keeps pressure_active on every pass - with
        // one request in the queue the remainder is always the head of `waiting` next pass.
        let mut sched = Scheduler::new(100, 8, ctrl);
        sched.chunked_prefill_size = 50;

        sched.enqueue(Request {
            id: 7,
            prompt_tokens: 120,
            ..Default::default()
        });

        // Pass 1: chunk of 50.
        let out1 = sched.schedule();
        assert_eq!(out1.prefill_ids, vec![7]);
        let r = sched
            .waiting
            .iter()
            .find(|r| r.id == 7)
            .expect("remainder after pass 1");
        assert_eq!(r.consumed_tokens, 50, "pass 1 must consume 50");

        // Pass 2: next 50 → cumulative 100, NOT a reset to 50.
        let out2 = sched.schedule();
        assert_eq!(out2.prefill_ids, vec![7]);
        let r = sched
            .waiting
            .iter()
            .find(|r| r.id == 7)
            .expect("remainder after pass 2");
        assert_eq!(r.consumed_tokens, 100, "pass 2 must accumulate to 100");

        // Pass 3: final 20 → cumulative 120; no remainder left in waiting.
        let out3 = sched.schedule();
        assert_eq!(out3.prefill_ids, vec![7]);
        assert!(
            !sched.waiting.iter().any(|r| r.id == 7),
            "fully-consumed request must not return to waiting"
        );
        // One running entry per request (dedup across chunk passes), and
        // once fully consumed the request becomes decode-eligible.
        let copies = sched.running.iter().filter(|r| r.id == 7).count();
        assert_eq!(
            copies, 1,
            "chunk passes must replace, not accumulate, running entries"
        );
        let running = sched
            .running
            .iter()
            .find(|r| r.id == 7)
            .expect("request 7 in running after final chunk");
        assert_eq!(running.consumed_tokens, 120);
        let out4 = sched.schedule();
        assert_eq!(out4.decode_ids, vec![7], "fully-prefilled request decodes");
    }

    /// VPP drain-window packing: the multi-rank VPP coordinator interleaves two requests' prefill chunks, so it needs each in-flight request's chunk progress without reaching into scheduler collections.
    /// `chunk_offsets` reports id -> (consumed_tokens, prompt_tokens) for every request that still has prefill work outstanding.
    #[test]
    fn test_chunk_offsets_expose_drain_progress() {
        let ctrl = AdmissionController::new(0, 0);
        let mut sched = Scheduler::new(100, 8, ctrl);
        sched.chunked_prefill_size = 50;

        sched.enqueue(Request {
            id: 7,
            prompt_tokens: 120,
            ..Default::default()
        });

        assert!(
            sched.chunk_offsets().is_empty(),
            "no prefill outstanding before the first pass"
        );

        let _ = sched.schedule();
        assert_eq!(
            sched.chunk_offsets().get(&7),
            Some(&(50, 120)),
            "pass 1 consumed 50 of 120"
        );

        let _ = sched.schedule();
        assert_eq!(
            sched.chunk_offsets().get(&7),
            Some(&(100, 120)),
            "pass 2 accumulates to 100"
        );

        let _ = sched.schedule();
        assert!(
            !sched.chunk_offsets().contains_key(&7),
            "fully drained request has no outstanding chunk work"
        );
    }

    /// Decode-mid-prefill exclusion: a request whose prompt is only partly consumed (its remainder is still in `waiting`) must NOT appear in `decode_ids` - the engine would run a decode step against an incomplete KV and feed a prompt token as if it were generated.
    /// A fully-consumed request decodes normally.
    #[test]
    fn test_decode_excludes_partially_prefilled_requests() {
        let ctrl = AdmissionController::new(0, 0);
        let mut sched = Scheduler::new(100, 8, ctrl);
        sched.chunked_prefill_size = 50;

        // Mid-prefill request (chunked) + a fully-prefilled one.
        sched.enqueue(Request {
            id: 1,
            prompt_tokens: 120,
            ..Default::default()
        });
        let out1 = sched.schedule();
        assert_eq!(out1.prefill_ids, vec![1]);
        assert!(out1.decode_ids.is_empty());

        // Enqueue request 2. Note queue order: under pressure the leftover admissions return to `waiting` BEFORE the
        // processed request's remainder, so the order below is [remainder(1), 2] and after the next pass [2, remainder(1)].
        sched.enqueue(Request {
            id: 2,
            prompt_tokens: 40,
            ..Default::default()
        });

        // Pass 2 drains request 1's next chunk (50 → 100 consumed).
        // While any part of its prompt is unconsumed it must NOT decode - the pre-fix.
        let out2 = sched.schedule();
        assert_eq!(out2.prefill_ids, vec![1]);
        assert!(
            out2.decode_ids.is_empty(),
            "mid-prefill request must not decode (got {:?})",
            out2.decode_ids
        );

        // Pass 3 prefills request 2 in one pass. Request 1 is STILL mid-prefill (100/120) and
        // stays excluded even though another runnable request exists; request 2 was just prefilled this pass.
        let out3 = sched.schedule();
        assert_eq!(out3.prefill_ids, vec![2]);
        assert!(out3.decode_ids.is_empty());

        // Pass 4 completes request 1's prompt; request 2 now decodes.
        let out4 = sched.schedule();
        assert_eq!(out4.prefill_ids, vec![1]);
        assert_eq!(out4.decode_ids, vec![2]);

        // Both complete: both decode.
        let out5 = sched.schedule();
        assert_eq!(out5.decode_ids, vec![1, 2]);
    }
    #[test]
    fn test_scheduler_preemption() {
        let ctrl = AdmissionController::new(0, 0);
        let mut sched = Scheduler::new(100, 8, ctrl);

        sched.running.push(Request {
            id: 1,
            prompt_tokens: 60,
            priority: 2,
            consumed_tokens: 0,
            ..Default::default()
        });
        sched.running.push(Request {
            id: 2,
            prompt_tokens: 60,
            priority: 1,
            consumed_tokens: 0,
            ..Default::default()
        }); // Lowest priority

        let out = sched.schedule();
        // Total active tokens (120) > max (100) -> lowest priority (id=2) preempted
        assert_eq!(out.preempted_ids, vec![2]);
        assert_eq!(sched.swapped[0].id, 2);
    }

    /// Swap-in round trip: a preempted request must re-enter the batch once pressure lifts - `swapped` may not be a terminal
    /// state (before the swap-in path existed, `finish()` was the only remover, so preemption stranded the request until it was aborted).
    #[test]
    fn test_preempted_request_reenters_after_pressure_lifts() {
        let ctrl = AdmissionController::new(0, 0);
        let mut sched = Scheduler::new(100, 8, ctrl);

        // Preempted mid-decode: prompt fully consumed, KV state warm.
        sched.swapped.push_back(Request {
            id: 2,
            prompt_tokens: 60,
            priority: 1,
            consumed_tokens: 60,
            ..Default::default()
        });

        // No pressure (waiting empty, running idle) → swap-in this pass.
        let out = sched.schedule();
        assert!(
            sched.swapped.is_empty(),
            "swapped must drain once pressure lifts"
        );
        assert!(
            sched.running.iter().any(|r| r.id == 2),
            "swap-in must re-enter running"
        );
        // Fully-prefilled swap-in skips the prefill pass and decodes.
        assert!(
            out.decode_ids.contains(&2),
            "fully-prefilled swap-in decodes without a 0-token prefill pass"
        );
    }

    /// A preempted request whose chunked-prefill remainder is still in `waiting` must not be duplicated by the
    /// swap-in: the remainder copy is the live one, and keeping both would schedule the id twice.
    #[test]
    fn test_swap_in_dedups_against_live_remainder() {
        let ctrl = AdmissionController::new(0, 0);
        let mut sched = Scheduler::new(4096, 8, ctrl);

        sched.swapped.push_back(Request {
            id: 5,
            prompt_tokens: 120,
            consumed_tokens: 50,
            ..Default::default()
        });
        sched.waiting.push_back(Request {
            id: 5,
            prompt_tokens: 120,
            consumed_tokens: 50,
            ..Default::default()
        });

        let out = sched.schedule();
        let prefilled = out.prefill_ids.iter().filter(|&&id| id == 5).count();
        assert_eq!(prefilled, 1, "request 5 must be scheduled at most once");
    }

    /// Under pressure, `swapped` holds; only when the pressure signal lifts
    /// do swapped requests come back.
    #[test]
    fn test_swapped_holds_until_pressure_lifts() {
        let ctrl = AdmissionController::new(0, 0);
        let mut sched = Scheduler::new(100, 8, ctrl);

        sched.swapped.push_back(Request {
            id: 9,
            prompt_tokens: 500,
            consumed_tokens: 500,
            ..Default::default()
        });
        // Backlog 600 > max_batched_tokens 100 → pressure active.
        sched.enqueue(Request {
            id: 10,
            prompt_tokens: 600,
            ..Default::default()
        });

        let _ = sched.schedule();
        assert_eq!(sched.swapped.len(), 1, "pressure active → swap-in holds");

        // Drain the backlog → pressure lifts → swap-in fires.
        sched.waiting.clear();
        let out = sched.schedule();
        assert!(sched.swapped.is_empty());
        assert!(
            out.decode_ids.contains(&9),
            "swap-in decodes after re-entry"
        );
    }

    /// `admitted_requests` is a real cumulative counter, not a hardcoded 0: first admission
    /// counts once, chunked re-passes don't recount, swap-in re-entry counts as a fresh admission.
    #[test]
    fn test_snapshot_admitted_requests_counts_admissions() {
        let ctrl = AdmissionController::new(0, 0);
        let mut sched = Scheduler::new(4096, 8, ctrl);
        assert_eq!(sched.snapshot().admitted_requests, 0);

        sched.enqueue(Request {
            id: 1,
            prompt_tokens: 128,
            ..Default::default()
        });
        sched.enqueue(Request {
            id: 2,
            prompt_tokens: 128,
            ..Default::default()
        });
        let _ = sched.schedule();
        assert_eq!(sched.snapshot().admitted_requests, 2);

        // Chunked re-admission of an already-running request must not
        // inflate the counter (one running entry per request is replaced).
        let out = sched.schedule();
        let _ = out;
        assert_eq!(sched.snapshot().admitted_requests, 2);

        // Swap-in re-entry is a fresh admission event.
        sched.swapped.push_back(Request {
            id: 3,
            prompt_tokens: 64,
            consumed_tokens: 64,
            ..Default::default()
        });
        let _ = sched.schedule();
        assert_eq!(sched.snapshot().admitted_requests, 3);
    }

    /// Single priority policy: admission order is priority-descending with arrival order breaking ties (stable), while victim selection evicts the lowest priority.
    /// High-priority work is admitted before older low-priority work.
    #[test]
    fn test_priority_orders_admission_arrival_breaks_ties() {
        let ctrl = AdmissionController::new(0, 0);
        let mut sched = Scheduler::new(4096, 8, ctrl);

        // Arrival order 1(p0), 2(p5), 3(p0).
        for (id, priority) in [(1u64, 0i32), (2, 5), (3, 0)] {
            sched.enqueue(Request {
                id,
                prompt_tokens: 128,
                priority,
                ..Default::default()
            });
        }
        let out = sched.schedule();
        assert_eq!(
            out.prefill_ids,
            vec![2, 1, 3],
            "priority 5 first; arrival order 1-before-3 within priority 0"
        );
    }

    struct FixedKvPressure(f32);
    impl KvPressureSource for FixedKvPressure {
        fn kv_occupancy(&self) -> f32 {
            self.0
        }
    }

    /// A wired KV source above [`KV_PRESSURE_THRESHOLD`] puts the scheduler under memory pressure even with a small token backlog: chunked draining engages.
    /// Below the threshold (or unwired), the same request prefills in a single pass.
    #[test]
    fn test_kv_memory_pressure_drives_scheduling() {
        // 120-token prompt, chunk 50, huge token budget → token arithmetic
        // says no pressure; only the KV signal can force chunked draining.
        let ctrl = AdmissionController::new(0, 0);
        let mut sched = Scheduler::new(4096, 8, ctrl);
        sched.chunked_prefill_size = 50;
        sched.set_kv_pressure(Arc::new(FixedKvPressure(0.95)));
        sched.enqueue(Request {
            id: 1,
            prompt_tokens: 120,
            ..Default::default()
        });

        let out = sched.schedule();
        assert_eq!(out.prefill_ids, vec![1]);
        let remainder = sched
            .waiting
            .iter()
            .find(|r| r.id == 1)
            .expect("KV pressure must chunk-drain: remainder stays in waiting");
        assert_eq!(
            remainder.consumed_tokens, 50,
            "first chunk = 50 despite tiny backlog — KV occupancy drives pressure"
        );
    }

    #[test]
    fn test_low_kv_occupancy_keeps_legacy_pressure_only() {
        let ctrl = AdmissionController::new(0, 0);
        let mut sched = Scheduler::new(4096, 8, ctrl);
        sched.set_kv_pressure(Arc::new(FixedKvPressure(0.1)));
        sched.enqueue(Request {
            id: 1,
            prompt_tokens: 120,
            ..Default::default()
        });
        let out = sched.schedule();
        assert_eq!(out.prefill_ids, vec![1], "fully prefilled in one pass");
        assert!(
            sched.waiting.iter().all(|r| r.id != 1),
            "no remainder without pressure"
        );
    }

    #[test]
    fn test_schedule_adapter_batches_grouping() {
        let ctrl = AdmissionController::new(1000, 1000);
        let mut sched = Scheduler::new(4096, 8, ctrl);

        sched.running.push(Request {
            id: 10,
            prompt_tokens: 10,
            adapter_ids: vec![101],
            ..Default::default()
        });
        sched.running.push(Request {
            id: 20,
            prompt_tokens: 10,
            adapter_ids: vec![101],
            ..Default::default()
        });
        sched.running.push(Request {
            id: 30,
            prompt_tokens: 10,
            adapter_ids: vec![202],
            ..Default::default()
        });
        sched.running.push(Request {
            id: 40,
            prompt_tokens: 10,
            adapter_ids: Vec::new(),
            ..Default::default()
        });

        let out = sched.schedule();
        assert_eq!(out.adapter_batches.get(&101), Some(&vec![10, 20]));
        assert_eq!(out.adapter_batches.get(&202), Some(&vec![30]));
        assert_eq!(out.adapter_batches.get(&0), Some(&vec![40]));

        // Verify contiguous segment layout (0, 101, 202)
        assert_eq!(out.lora_segments.len(), 3);
        assert_eq!(
            out.lora_segments[0],
            LoraSegment {
                adapter_id: 0,
                seq_start: 0,
                seq_count: 1,
                seq_ids: vec![40],
            }
        );
        assert_eq!(
            out.lora_segments[1],
            LoraSegment {
                adapter_id: 101,
                seq_start: 1,
                seq_count: 2,
                seq_ids: vec![10, 20],
            }
        );
        assert_eq!(
            out.lora_segments[2],
            LoraSegment {
                adapter_id: 202,
                seq_start: 3,
                seq_count: 1,
                seq_ids: vec![30],
            }
        );
    }

    #[test]
    fn test_lora_row_segment_planning() {
        // Empty batch -> no segments.
        assert!(LoraRowSegment::plan_for_rows(&[]).is_empty());

        // Adjacent equal ids coalesce; every id change opens a new segment.
        let segs = LoraRowSegment::plan_for_rows(&[7, 7, 0, 0, 0, 9]);
        assert_eq!(
            segs,
            vec![
                LoraRowSegment {
                    adapter_id: 7,
                    row_start: 0,
                    row_count: 2
                },
                LoraRowSegment {
                    adapter_id: 0,
                    row_start: 2,
                    row_count: 3
                },
                LoraRowSegment {
                    adapter_id: 9,
                    row_start: 5,
                    row_count: 1
                },
            ]
        );

        // Single base-only batch: one passthrough segment covering all rows.
        assert_eq!(
            LoraRowSegment::plan_for_rows(&[0, 0]),
            vec![LoraRowSegment {
                adapter_id: 0,
                row_start: 0,
                row_count: 2
            }]
        );
    }

    /// R1 validation: with the readiness dispatcher enabled, a decode-eligible running request wins arbitration over a contending new prefill under pressure, so the prefill is deferred to protect ITL (RRFP decode-first interleaving).
    /// Without the dispatcher, the prefill is admitted greedily.
    #[test]
    fn test_readiness_dispatch_defers_prefill_under_pressure() {
        use crate::readiness_dispatch::ReadinessDispatcher;

        let make_sched = |with_readiness: bool| -> Scheduler {
            let ctrl = AdmissionController::new(1000, 1000);
            let mut sched = Scheduler::new(64, 8, ctrl);
            if with_readiness {
                sched.set_readiness_dispatch(Some(ReadinessDispatcher::new(0, None)));
            }
            sched.max_batched_tokens = 64;
            sched.chunked_prefill_size = 32;
            // One decode-eligible running request (fully prefilled).
            sched.running.push(Request {
                id: 1,
                prompt_tokens: 16,
                consumed_tokens: 16,
                ..Default::default()
            });
            // A new large prefill waiting to be admitted.
            sched.waiting.push_back(Request {
                id: 2,
                prompt_tokens: 100,
                ..Default::default()
            });
            sched
        };

        // Without readiness dispatch: prefill is admitted greedily (legacy).
        {
            let mut sched = make_sched(false);
            let out = sched.schedule();
            assert!(
                out.prefill_ids.contains(&2),
                "legacy path should admit the prefill"
            );
            assert!(out.decode_ids.contains(&1), "decode should be returned");
        }

        // With readiness dispatch + pressure: decode wins arbitration, prefill
        // is deferred to protect ITL.
        {
            let mut sched = make_sched(true);
            // Force pressure so the decode-first gate is active: backlog from the
            // waiting request exceeds the token budget.
            let out = sched.schedule();
            assert!(
                out.decode_ids.contains(&1),
                "decode-eligible request must be returned"
            );
            assert!(
                !out.prefill_ids.contains(&2),
                "prefill must be deferred when decode won arbitration under pressure"
            );
        }
    }
}

#[cfg(test)]
mod token_bytes_tests {
    use super::TokenBytes;

    /// Offsets partition the flat buffer exactly: every piece is contiguous,
    /// in order, and the boundaries are the cumulative byte lengths.
    #[test]
    fn pieces_are_contiguous_and_boundaries_are_cumulative() {
        let tb = TokenBytes::from_pieces(vec![b"Hello".to_vec(), b" wor".to_vec(), b"ld".to_vec()]);
        assert_eq!(tb.len(), 3);
        assert_eq!(tb.bytes(), b"Hello world");
        assert_eq!(tb.piece(0), Some(b"Hello".as_slice()));
        assert_eq!(tb.piece(1), Some(b" wor".as_slice()));
        assert_eq!(tb.piece(2), Some(b"ld".as_slice()));
        assert_eq!(tb.piece(3), None);
        assert_eq!(
            (0..=3).map(|i| tb.boundary(i)).collect::<Vec<_>>(),
            vec![Some(0), Some(5), Some(9), Some(11)]
        );
        assert_eq!(
            tb.pieces().collect::<Vec<_>>(),
            vec![b"Hello".as_slice(), b" wor".as_slice(), b"ld".as_slice()]
        );
    }

    /// Boundary queries distinguish real token seams from interior offsets.
    #[test]
    fn is_boundary_only_accepts_token_seams() {
        let tb = TokenBytes::from_pieces(vec![b"ab".to_vec(), b"cd".to_vec()]);
        assert!(tb.is_boundary(0));
        assert!(tb.is_boundary(2));
        assert!(tb.is_boundary(4));
        assert!(!tb.is_boundary(1));
        assert!(!tb.is_boundary(3));
        assert!(!tb.is_boundary(5));
    }

    /// Empty pieces are real tokens: they keep their offset entry so the
    /// carrier stays 1:1 with `input_ids`.
    #[test]
    fn empty_pieces_keep_one_entry_per_token() {
        let tb = TokenBytes::from_pieces(vec![Vec::new(), b"x".to_vec(), Vec::new()]);
        assert_eq!(tb.len(), 3);
        assert_eq!(tb.piece(0), Some(b"".as_slice()));
        assert_eq!(tb.piece(1), Some(b"x".as_slice()));
        assert_eq!(tb.piece(2), Some(b"".as_slice()));
        assert_eq!(tb.boundary(3), Some(1));
    }
}
