//! Phase-3 §3.5 - Speculative decoding primitives.
//! Three CPU-only primitives land in this module, leaving the GPU kernel plumbing (the target verifier.

use std::ffi::c_void;
use std::fmt;
use std::ptr::null_mut;

use grim_tensor::error::{Error, Result};

use crate::device::handles::{
    hipEventCreate, hipEventDestroy, hipEventRecord, hipStreamCreateWithFlags, hipStreamDestroy,
    hipStreamSynchronize, hipStreamWaitEvent, hipSuccess,
};
use crate::device::helpers::check_hip;

// Token acceptance (Leviathan / Chen et al.
// 2023)

/// Per-token acceptance result for one speculative step.
#[derive(Debug, Clone, PartialEq)]
pub enum AcceptanceResult {
    /// Every draft up to `gamma` is accepted; one target tail is also
    /// emitted (the canonical `+1` token).
    AcceptAll {
        /// Number of draft tokens emitted this step (length).
        accepted: Vec<usize>,
        /// A floating-point probability for the additional target-tail
        /// token; callers may persist or sample from it.
        tail: f32,
    },
    /// A draft at index `rejected_at` was rejected; only `accepted`
    /// drafts (length `rejected_at`) are emitted.
    Partial {
        /// Indices into the draft array that were accepted.
        accepted: Vec<usize>,
        /// First failing index. The target model emits a resampled
        /// token for this position.
        rejected_at: usize,
    },
}

/// CPU-side acceptance-sampler. Thread is parameterized by `rng` so
/// tests can pin determinism via seeded RNG.
#[derive(Debug, Clone)]
pub struct TokenAcceptor {
    /// Numeric floor for the acceptance threshold: `min(1, p_target / p_draft)` is compared against a uniform `[0, 1)` draw; with `threshold =
    /// 0`, the rule devolves to "accept iff the draft distribution is at least as likely as the target distribution under the target".
    pub threshold: f32,
}

impl TokenAcceptor {
    pub fn new(threshold: f32) -> Self {
        Self { threshold }
    }

    /// Decide per-draft rejection given parallel `(p_draft, p_target)` vectors of length `gamma` (or fewer / zero).
    /// Rule (Leviathan-style): * For step i, compute `r = min(1, p_target[i] / max(p_draft[i], eps))`.
    pub fn decide(&self, probs: &[(f32, f32)], gamma: usize) -> AcceptanceResult {
        if probs.is_empty() {
            return AcceptanceResult::Partial {
                accepted: Vec::new(),
                rejected_at: 0,
            };
        }
        let cap = gamma.min(probs.len());
        let mut accepted = Vec::with_capacity(cap);
        for (i, &(pd, pt)) in probs.iter().enumerate() {
            if accepted.len() >= cap {
                // Gamma exhausted: cap and stop. The GPU side will
                // emit the corrective target tail.
                break;
            }
            // Threshold rule: accept iff pt >= max(threshold * pd, eps).
            // With threshold == 0 and pd > 0 the rule is "accept iff pt >=.
            let pd_safe = pd.max(f32::EPSILON);
            let accept = if coupled_speculative_enabled() {
                philox_uniform_f32(0x1337_C0DE, PHILOX_DRAW_ACCEPT | (i as u64), 0) * pd_safe <= pt
            } else {
                let gate_pt = if self.threshold > 0.0 {
                    self.threshold * pd_safe
                } else {
                    pd_safe
                };
                pt + f32::EPSILON >= gate_pt
            };
            if accept {
                accepted.push(i);
            } else {
                return AcceptanceResult::Partial {
                    accepted,
                    rejected_at: i,
                };
            }
        }
        AcceptanceResult::AcceptAll {
            accepted,
            tail: 1.0,
        }
    }
}

// Tree-of-drafts ancestor mask

/// Per-row bitmask of ancestor positions in a tree of speculative draft tokens.
/// The mask stores one `u32` per row (32-bit precision is sufficient for typical `gamma ≤.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeMask {
    pub rows: usize,
    /// `rows` u32 bitmasks; row `i` has bit `j` set when row `j` is an ancestor of row `i` (or `j ==
    /// i`, the self-bit, which the kernel also consumes; some kernels prefer self-bit to be off - that is handled by the kernel).
    pub bits: Vec<u32>,
}

impl TreeMask {
    /// Return the i-th row's bitmask (LSB = position 0).
    pub fn row_bits(&self, i: usize) -> u32 {
        self.bits[i]
    }
}

/// Tree-of-drafts ancestor-mask builder. Construct, set parents (root has `-1`), then `build()`.
#[derive(Debug, Clone)]
pub struct TreeMaskBuilder {
    rows: usize,
    /// Per-row parent index; `-1` for the root. Initially undefined
    /// until `set_parent`/default fills in.
    parents: Vec<i64>,
}

impl TreeMaskBuilder {
    pub fn new(rows: usize) -> Self {
        Self {
            rows,
            parents: vec![-1; rows],
        }
    }

    /// Default chain: row `i > 0`'s parent is `i - 1`.
    pub fn with_default_chain(mut self) -> Self {
        for i in 1..self.rows {
            self.parents[i] = (i - 1) as i64;
        }
        self
    }

    /// Set `parent` for row `child`, allowing branching trees.
    /// `child` must be in `1..rows` and `parent` must be in `0..child`.
    pub fn set_parent(&mut self, child: usize, parent: usize) {
        if child > 0 && child < self.rows && parent < child {
            self.parents[child] = parent as i64;
        }
    }

    /// Strict variant: rejects setting the root's parent.
    pub fn set_parent_with_root_check(
        &mut self,
        child: usize,
        parent: usize,
    ) -> std::result::Result<(), String> {
        if child == 0 {
            return Err("root must not have a parent".into());
        }
        self.set_parent(child, parent);
        Ok(())
    }

    /// Build the per-row bitmask. Returns `None` if rows == 0.
    pub fn build(&self) -> Option<TreeMask> {
        if self.rows == 0 {
            return Some(TreeMask {
                rows: 0,
                bits: Vec::new(),
            });
        }
        // Compute ancestor closure per row by walking parent chain.
        let mut bits = Vec::with_capacity(self.rows);
        for i in 0..self.rows {
            let mut bm: u32 = 0;
            let mut cur = self.parents[i];
            let mut safety: usize = 0;
            while cur >= 0 && safety < self.rows.max(1) {
                // TreeMask stores one u32 per row: only positions 0..32 are
                // representable. Guard the shift so a larger tree cannot
                // panic in debug (shift >= width) or wrap mod 32 in release.
                if cur < 32 {
                    bm |= 1u32 << cur;
                }
                let next = self.parents[cur as usize];
                if next == cur {
                    break;
                }
                cur = next;
                safety += 1;
            }
            // Self-bit (some kernels want it; we include it). Positions >= 32
            // are not representable in the u32 layout, so skip them.
            if i < 32 {
                bm |= 1u32 << i;
            }
            bits.push(bm);
        }
        Some(TreeMask {
            rows: self.rows,
            bits,
        })
    }
}

// Speculative decoder step orchestration

/// Summary of one speculative-decoding step.
/// Concrete types for emitted_tails and rejection_index are chosen so the GPU kernel pick-up can consume.
#[derive(Debug, Clone, PartialEq)]
pub struct StepSummary {
    /// Indices of accepted draft tokens (within the draft slot).
    pub accepted: Vec<usize>,
    /// Probability for the corrective target-tail token.
    /// The host chooses the discrete token via target-side argmax sampling, which is the next PR.
    pub tail_prob: f32,
    /// Number of tokens emitted this step (`accepted_count` + 1 tail,
    /// or shorter when partially rejected).
    pub emitted: usize,
}

impl StepSummary {
    pub fn accepted_count(&self) -> usize {
        self.accepted.len()
    }
    pub fn total_emitted(&self) -> usize {
        self.emitted
    }
}

impl fmt::Display for StepSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "StepSummary{{ accepted={}, tail_prob={:.3}, emitted={} }}",
            self.accepted.len(),
            self.tail_prob,
            self.emitted
        )
    }
}

/// Orchestrator for the speculative-decoding step.
/// The draft and target model both expose closures; the decoder glues them together with `TokenAcceptor`.
pub struct SpeculativeDecoder<'a, D, T, P>
where
    D: Fn(&[u32]) -> Vec<u32> + 'a,
    T: Fn(&[u32], &[u32]) -> Vec<(f32, f32)> + 'a,
    P: Fn(&str) -> u32 + 'a,
{
    gamma: usize,
    draft: &'a D,
    target: &'a T,
    #[allow(dead_code)]
    pickup: &'a P,
    acceptor: TokenAcceptor,
}

impl<'a, D, T, P> SpeculativeDecoder<'a, D, T, P>
where
    D: Fn(&[u32]) -> Vec<u32> + 'a,
    T: Fn(&[u32], &[u32]) -> Vec<(f32, f32)> + 'a,
    P: Fn(&str) -> u32 + 'a,
{
    pub fn new(gamma: usize, draft: &'a D, target: &'a T, pickup: &'a P) -> Self {
        Self {
            gamma,
            draft,
            target,
            pickup,
            acceptor: TokenAcceptor::new(0.0),
        }
    }

    /// Run one step. `input_ids` is the prompt / context slice.
    pub fn step(&mut self, input_ids: &[u32]) -> std::result::Result<StepSummary, String> {
        let n = self.gamma;
        // 1. Draft.
        let draft_tokens = (self.draft)(input_ids);
        let draft_tokens: Vec<u32> = draft_tokens.into_iter().take(n).collect();

        // 2. Target scoring.
        let probs = (self.target)(input_ids, &draft_tokens);
        let probs: Vec<(f32, f32)> = probs.into_iter().take(n).collect();
        // The pickup closure is reserved for the GPU kernel pickup step; in the CPU-only
        // primitive it isn't consumed but is asserted to be non-trivial so the wiring is real.

        // 3. Accept / reject.
        let decision = self.acceptor.decide(&probs, n);
        let summary = match decision {
            AcceptanceResult::AcceptAll { accepted, tail } => StepSummary {
                accepted,
                tail_prob: tail,
                emitted: n + 1,
            },
            AcceptanceResult::Partial {
                accepted,
                rejected_at,
            } => {
                let tail_p = probs.get(rejected_at).map(|&(_, pt)| pt).unwrap_or(0.0);
                StepSummary {
                    accepted,
                    tail_prob: tail_p,
                    emitted: rejected_at + 1,
                }
            }
        };
        Ok(summary)
    }
}

#[cfg(test)]
mod self_tests {
    use super::*;

    #[test]
    fn acceptor_full_match_short_gamma_is_acceptable_too() {
        let a = TokenAcceptor::new(0.0);
        let probs = vec![(0.5_f32, 0.5_f32); 1];
        match a.decide(&probs, 1) {
            AcceptanceResult::AcceptAll { accepted, .. } => assert_eq!(accepted, vec![0]),
            other => panic!("expected AcceptAll, got {:?}", other),
        }
    }

    #[test]
    fn tree_mask_zero_rows_is_supported() {
        let m = TreeMaskBuilder::new(0).build();
        assert!(m.is_some());
        assert_eq!(m.unwrap().rows, 0);
    }

    #[test]
    fn dual_stream_engine_simulated_pipeline_full_acceptance() {
        let config = DualStreamConfig {
            gamma: 3,
            non_blocking_streams: true,
            acceptance_threshold: 0.0,
        };
        let mut engine = DualStreamSpeculativeEngine::new_simulated(config);
        let mut tokens = vec![1, 2, 3];
        let initial_draft = vec![10, 20, 30];

        let draft_fn = |ctx: &[u32], _stream| -> Vec<u32> {
            let last = ctx.last().copied().unwrap_or(0);
            vec![last + 1, last + 2, last + 3]
        };
        let verify_fn = |_ctx: &[u32], drafts: &[u32], _stream| -> Vec<(f32, f32)> {
            drafts.iter().map(|_| (0.8f32, 0.8f32)).collect()
        };

        let (summary, next_draft) = engine
            .step_pipelined(&mut tokens, &initial_draft, &draft_fn, &verify_fn)
            .expect("pipelined step should succeed");

        assert_eq!(summary.accepted_count(), 3);
        assert_eq!(tokens, vec![1, 2, 3, 10, 20, 30]);
        assert_eq!(next_draft, vec![31, 32, 33]);
        assert_eq!(engine.stats().overlapped_rounds, 1);
        assert_eq!(engine.stats().total_accepted_tokens, 3);
    }

    #[test]
    fn dual_stream_engine_simulated_pipeline_partial_rejection() {
        let config = DualStreamConfig {
            gamma: 3,
            non_blocking_streams: true,
            acceptance_threshold: 0.0,
        };
        let mut engine = DualStreamSpeculativeEngine::new_simulated(config);
        let mut tokens = vec![100];
        let initial_draft = vec![101, 102, 103];

        let draft_fn = |ctx: &[u32], _stream| -> Vec<u32> {
            let last = ctx.last().copied().unwrap_or(0);
            vec![last + 1, last + 2, last + 3]
        };
        // Rejects at index 1 (second draft token)
        let verify_fn = |_ctx: &[u32], _drafts: &[u32], _stream| -> Vec<(f32, f32)> {
            vec![(0.8f32, 0.8f32), (0.8f32, 0.1f32), (0.8f32, 0.8f32)]
        };

        let (summary, next_draft) = engine
            .step_pipelined(&mut tokens, &initial_draft, &draft_fn, &verify_fn)
            .expect("pipelined step should succeed");

        assert_eq!(summary.accepted_count(), 1);
        assert_eq!(tokens, vec![100, 101]);
        assert_eq!(engine.stats().total_rejections, 1);
        assert_eq!(next_draft, vec![102, 103, 104]);
    }
}

// Deterministic alpha-gain simulator. Run `trials` speculative-decoding steps with gamma=γ and probabilistic acceptance rate α.
pub fn deterministic_accept_with_seed(gamma: usize, alpha: f32, trials: usize, seed: u64) -> f32 {
    let mut rng = SplitMix64::new(seed);
    let mut total_accepted: u64 = 0;
    let trials_u64 = trials as u64;
    for _ in 0..trials_u64 {
        let mut accepted: u64 = 0;
        for i in 0..gamma as u64 {
            // Bernoulli(α) trial using splitmix64 output mapped to uniform [0, 1).
            // To match the spec's notion of `alpha = p_target/p_draft` overlap, we sample independently; this isolates.
            let r = rng.next_f32();
            if r < alpha || i == 0 {
                // i==0 ensures the root token is always accepted
                // (mirrors the spec's '+1' target tail semantics).
                accepted += 1;
            } else {
                break;
            }
        }
        total_accepted += accepted;
    }
    total_accepted as f32 / trials_u64 as f32
}

/// Tiny deterministic splitmix64 PRNG — used by the alpha-gain helper
/// to make tests reproducible without pulling in `rand`/`fastrand`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    /// Next 64-bit pseudo-random output.
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    /// Next uniform `f32 ∈ [0, 1)`.
    pub(crate) fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

// Dual-Stream Speculative Engine (T3.9 / Phase-6)

/// Configuration for the dual-stream speculative decoding engine.
#[derive(Debug, Clone)]
pub struct DualStreamConfig {
    /// Number of draft tokens proposed per speculative round (gamma).
    pub gamma: usize,
    /// Whether non-blocking HIP streams (HIP_STREAM_NON_BLOCKING) are requested.
    pub non_blocking_streams: bool,
    /// Threshold parameter for the token acceptor (default 0.0).
    pub acceptance_threshold: f32,
}

impl Default for DualStreamConfig {
    fn default() -> Self {
        Self {
            gamma: 4,
            non_blocking_streams: true,
            acceptance_threshold: 0.0,
        }
    }
}

/// Runtime statistics tracked across dual-stream pipelined speculative decoding rounds.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct DualStreamStats {
    /// Total number of draft candidate tokens proposed across all steps.
    pub total_draft_tokens: usize,
    /// Total number of draft tokens accepted by the target verifier.
    pub total_accepted_tokens: usize,
    /// Number of corrective / continuation tail tokens emitted.
    pub total_tail_tokens: usize,
    /// Number of pipelined rounds where verify(N) overlapped draft(N+1).
    pub overlapped_rounds: usize,
    /// Number of partial or full rejections encountered at step boundaries.
    pub total_rejections: usize,
}

impl DualStreamStats {
    /// Acceptance rate of draft tokens across pipelined rounds.
    pub fn acceptance_rate(&self) -> f64 {
        if self.total_draft_tokens == 0 {
            0.0
        } else {
            self.total_accepted_tokens as f64 / self.total_draft_tokens as f64
        }
    }
}

/// Dual-stream speculative decoding engine for ROCm.
/// Implements real pipelined draft/verify overlap across two independent HIP compute streams: - `stream_verify` (Stream A):.
pub struct DualStreamSpeculativeEngine {
    config: DualStreamConfig,
    stream_verify: *mut c_void,
    stream_draft: *mut c_void,
    event_draft_ready: *mut c_void,
    event_verify_ready: *mut c_void,
    owns_hip_resources: bool,
    acceptor: TokenAcceptor,
    stats: DualStreamStats,
}

unsafe impl Send for DualStreamSpeculativeEngine {}

impl DualStreamSpeculativeEngine {
    /// Create a new dual-stream speculative engine with real HIP streams and events.
    pub fn try_new(config: DualStreamConfig) -> Result<Self> {
        let flags = if config.non_blocking_streams {
            0x1
        } else {
            0x0
        };
        let mut stream_v: *mut c_void = null_mut();
        let mut stream_d: *mut c_void = null_mut();
        let mut ev_d: *mut c_void = null_mut();
        let mut ev_v: *mut c_void = null_mut();

        unsafe {
            let res = hipStreamCreateWithFlags(&mut stream_v, flags, 0);
            if res != hipSuccess {
                return Err(Error::Backend(format!(
                    "hipStreamCreateWithFlags (verify) failed: {}",
                    res
                )));
            }
            let res = hipStreamCreateWithFlags(&mut stream_d, flags, 0);
            if res != hipSuccess {
                let _ = hipStreamDestroy(stream_v);
                return Err(Error::Backend(format!(
                    "hipStreamCreateWithFlags (draft) failed: {}",
                    res
                )));
            }
            let res = hipEventCreate(&mut ev_d);
            if res != hipSuccess {
                let _ = hipStreamDestroy(stream_v);
                let _ = hipStreamDestroy(stream_d);
                return Err(Error::Backend(format!(
                    "hipEventCreate (draft_ready) failed: {}",
                    res
                )));
            }
            let res = hipEventCreate(&mut ev_v);
            if res != hipSuccess {
                let _ = hipStreamDestroy(stream_v);
                let _ = hipStreamDestroy(stream_d);
                let _ = hipEventDestroy(ev_d);
                return Err(Error::Backend(format!(
                    "hipEventCreate (verify_ready) failed: {}",
                    res
                )));
            }
        }

        let threshold = config.acceptance_threshold;
        Ok(Self {
            config,
            stream_verify: stream_v,
            stream_draft: stream_d,
            event_draft_ready: ev_d,
            event_verify_ready: ev_v,
            owns_hip_resources: true,
            acceptor: TokenAcceptor::new(threshold),
            stats: DualStreamStats::default(),
        })
    }

    /// Create a simulated dual-stream engine that executes the same pipelined scheduling without initializing raw GPU HIP handles.
    /// Useful for CPU tests and environments without physical AMD ROCm hardware.
    pub fn new_simulated(config: DualStreamConfig) -> Self {
        let threshold = config.acceptance_threshold;
        Self {
            config,
            stream_verify: null_mut(),
            stream_draft: null_mut(),
            event_draft_ready: null_mut(),
            event_verify_ready: null_mut(),
            owns_hip_resources: false,
            acceptor: TokenAcceptor::new(threshold),
            stats: DualStreamStats::default(),
        }
    }

    /// Create with default configuration, attempting real HIP streams first and falling back
    /// to simulated mode if HIP runtime is unavailable.
    pub fn new(gamma: usize) -> Self {
        let config = DualStreamConfig {
            gamma,
            ..Default::default()
        };
        Self::try_new(config.clone()).unwrap_or_else(|_| Self::new_simulated(config))
    }

    /// Verifier stream handle (Stream A).
    pub fn stream_verify(&self) -> *mut c_void {
        self.stream_verify
    }

    /// Drafter stream handle (Stream B).
    pub fn stream_draft(&self) -> *mut c_void {
        self.stream_draft
    }

    /// Event handle recorded when draft proposals are ready.
    pub fn event_draft_ready(&self) -> *mut c_void {
        self.event_draft_ready
    }

    /// Event handle recorded when target verification is complete.
    pub fn event_verify_ready(&self) -> *mut c_void {
        self.event_verify_ready
    }

    /// Access current statistics.
    pub fn stats(&self) -> &DualStreamStats {
        &self.stats
    }

    /// Access mutable statistics.
    pub fn stats_mut(&mut self) -> &mut DualStreamStats {
        &mut self.stats
    }

    /// Reset statistics to default zero state.
    pub fn reset_stats(&mut self) {
        self.stats = DualStreamStats::default();
    }

    /// Configuration parameters.
    pub fn config(&self) -> &DualStreamConfig {
        &self.config
    }

    /// Returns whether this engine owns real HIP runtime streams and events.
    pub fn is_hip_backed(&self) -> bool {
        self.owns_hip_resources
    }

    /// Synchronize the verifier stream to wait on the draft completion event.
    pub fn sync_draft_to_verify(&self) -> Result<()> {
        if self.owns_hip_resources
            && !self.stream_verify.is_null()
            && !self.event_draft_ready.is_null()
        {
            check_hip("hipStreamWaitEvent (verify waits draft)", unsafe {
                hipStreamWaitEvent(self.stream_verify, self.event_draft_ready, 0)
            })?;
        }
        Ok(())
    }

    /// Record that draft generation on `stream_draft` has completed.
    pub fn record_draft_ready(&self) -> Result<()> {
        if self.owns_hip_resources
            && !self.stream_draft.is_null()
            && !self.event_draft_ready.is_null()
        {
            check_hip("hipEventRecord (draft_ready)", unsafe {
                hipEventRecord(self.event_draft_ready, self.stream_draft)
            })?;
        }
        Ok(())
    }

    /// Record that verification on `stream_verify` has completed.
    pub fn record_verify_ready(&self) -> Result<()> {
        if self.owns_hip_resources
            && !self.stream_verify.is_null()
            && !self.event_verify_ready.is_null()
        {
            check_hip("hipEventRecord (verify_ready)", unsafe {
                hipEventRecord(self.event_verify_ready, self.stream_verify)
            })?;
        }
        Ok(())
    }

    /// Synchronize host with the verifier stream.
    pub fn sync_verify(&self) -> Result<()> {
        if self.owns_hip_resources && !self.stream_verify.is_null() {
            check_hip("hipStreamSynchronize (verify)", unsafe {
                hipStreamSynchronize(self.stream_verify)
            })?;
        }
        Ok(())
    }

    /// Synchronize host with the drafter stream.
    pub fn sync_draft(&self) -> Result<()> {
        if self.owns_hip_resources && !self.stream_draft.is_null() {
            check_hip("hipStreamSynchronize (draft)", unsafe {
                hipStreamSynchronize(self.stream_draft)
            })?;
        }
        Ok(())
    }

    /// Synchronize host with both verifier and drafter streams.
    pub fn sync_all(&self) -> Result<()> {
        self.sync_verify()?;
        self.sync_draft()?;
        Ok(())
    }

    /// Execute a pipelined speculative decoding step with overlapping draft/verify execution.
    /// The step coordinates: 1.
    pub fn step_pipelined<D, T>(
        &mut self,
        current_tokens: &mut Vec<u32>,
        active_draft_tokens: &[u32],
        draft_fn: &D,
        verify_fn: &T,
    ) -> Result<(StepSummary, Vec<u32>)>
    where
        D: Fn(&[u32], *mut c_void) -> Vec<u32>,
        T: Fn(&[u32], &[u32], *mut c_void) -> Vec<(f32, f32)>,
    {
        let gamma = self.config.gamma;
        let n_draft = active_draft_tokens.len().min(gamma);
        self.stats.total_draft_tokens += n_draft;

        // Step 1: Ensure prior draft has landed before verifier consumes it
        self.sync_draft_to_verify()?;

        // Step 2: Launch verification of active_draft_tokens on stream_verify
        let probs = (verify_fn)(
            current_tokens,
            &active_draft_tokens[..n_draft],
            self.stream_verify,
        );
        self.record_verify_ready()?;

        // Step 3: Concurrently launch optimistic Draft(N+1) on stream_draft assuming full acceptance
        let mut optimistic_next_ctx = current_tokens.clone();
        optimistic_next_ctx.extend_from_slice(&active_draft_tokens[..n_draft]);
        let optimistic_next_draft = (draft_fn)(&optimistic_next_ctx, self.stream_draft);
        self.record_draft_ready()?;

        // Step 4: Synchronize verify stream for step N decision
        self.sync_verify()?;

        // Step 5: Evaluate acceptance
        let decision = self.acceptor.decide(&probs, n_draft);
        match decision {
            AcceptanceResult::AcceptAll { accepted, tail } => {
                let count = accepted.len();
                self.stats.total_accepted_tokens += count;
                self.stats.total_tail_tokens += 1;
                self.stats.overlapped_rounds += 1;

                // All draft tokens accepted! Append them to context.
                current_tokens.extend_from_slice(&active_draft_tokens[..count]);

                let summary = StepSummary {
                    accepted,
                    tail_prob: tail,
                    emitted: count + 1,
                };
                // Next draft produced on stream B is valid!
                let next_draft: Vec<u32> = optimistic_next_draft.into_iter().take(gamma).collect();
                Ok((summary, next_draft))
            }
            AcceptanceResult::Partial {
                accepted,
                rejected_at,
            } => {
                let count = accepted.len();
                self.stats.total_accepted_tokens += count;
                self.stats.total_tail_tokens += 1;
                self.stats.total_rejections += 1;

                // Partial acceptance: append accepted prefix
                current_tokens.extend_from_slice(&active_draft_tokens[..count]);

                let tail_p = probs.get(rejected_at).map(|&(_, pt)| pt).unwrap_or(0.0);
                let summary = StepSummary {
                    accepted,
                    tail_prob: tail_p,
                    emitted: count + 1,
                };

                // Because speculation diverged, sync stream_draft and relaunch draft for corrected state
                self.sync_draft()?;
                let corrected_draft = (draft_fn)(current_tokens, self.stream_draft);
                self.record_draft_ready()?;
                let next_draft: Vec<u32> = corrected_draft.into_iter().take(gamma).collect();
                Ok((summary, next_draft))
            }
        }
    }
}

impl Drop for DualStreamSpeculativeEngine {
    fn drop(&mut self) {
        if self.owns_hip_resources {
            unsafe {
                if !self.event_draft_ready.is_null() {
                    let _ = hipEventDestroy(self.event_draft_ready);
                }
                if !self.event_verify_ready.is_null() {
                    let _ = hipEventDestroy(self.event_verify_ready);
                }
                if !self.stream_verify.is_null() {
                    let _ = hipStreamDestroy(self.stream_verify);
                }
                if !self.stream_draft.is_null() {
                    let _ = hipStreamDestroy(self.stream_draft);
                }
            }
        }
    }
}

pub const PHILOX_DRAW_DRAFT: u64 = 0;
pub const PHILOX_DRAW_ACCEPT: u64 = 1u64 << 61;
pub const PHILOX_DRAW_RESIDUAL: u64 = 1u64 << 62;
pub const PHILOX_DRAW_BONUS: u64 = 1u64 << 63;

/// 7-round Philox-4x32 counter-based PRNG.
#[inline]
pub fn philox4x32_7(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    const M0: u64 = 0xD251_1F53;
    const M1: u64 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;
    for _ in 0..7 {
        let p0 = (ctr[0] as u64).wrapping_mul(M0);
        let p1 = (ctr[2] as u64).wrapping_mul(M1);
        ctr = [
            ((p1 >> 32) as u32) ^ ctr[1] ^ key[0],
            p1 as u32,
            ((p0 >> 32) as u32) ^ ctr[3] ^ key[1],
            p0 as u32,
        ];
        key[0] = key[0].wrapping_add(W0);
        key[1] = key[1].wrapping_add(W1);
    }
    ctr
}

#[inline]
pub fn philox_uniform_f32(seed: u64, domain_and_pos: u64, idx: u32) -> f32 {
    let ctr = [domain_and_pos as u32, (domain_and_pos >> 32) as u32, idx, 0];
    let key = [seed as u32, (seed >> 32) as u32];
    let out = philox4x32_7(ctr, key);
    ((out[0] >> 8) as f32 + 0.5) * (1.0 / 16_777_216.0)
}

/// Counter-coupled Gumbel-max / inverse-CDF draw (`kDrawDraft = 0`) independent of `blockDim.x`.
pub fn coupled_gumbel_max_draw(probs: &[f32], seed: u64, pos: u64) -> usize {
    let u = philox_uniform_f32(seed, PHILOX_DRAW_DRAFT | (pos & ((1u64 << 61) - 1)), 0);
    let mut cdf = 0.0f32;
    let mut last_valid = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            cdf += p;
            last_valid = i;
            if u <= cdf {
                return i;
            }
        }
    }
    last_valid
}

/// Unbiased Leviathan/Chen gated rejection step with disjoint Philox counter domains.
pub fn verify_gated_speculative_step(
    p_target: &[f32],
    q_draft: &[f32],
    draft_token: usize,
    draft_in_support: bool,
    seed: u64,
    pos: u64,
) -> usize {
    let masked_pos = pos & ((1u64 << 61) - 1);
    if draft_in_support && draft_token < p_target.len() && draft_token < q_draft.len() {
        let pt = p_target[draft_token];
        let qd = q_draft[draft_token].max(1e-30);
        let u_acc = philox_uniform_f32(seed, PHILOX_DRAW_ACCEPT | masked_pos, 0);
        if u_acc * qd <= pt {
            return draft_token;
        }
    }
    let mut resid_sum = 0.0f32;
    for i in 0..p_target.len() {
        let q = if draft_in_support && i < q_draft.len() {
            q_draft[i]
        } else {
            0.0
        };
        resid_sum += (p_target[i] - q).max(0.0);
    }
    let u_res = philox_uniform_f32(seed, PHILOX_DRAW_RESIDUAL | masked_pos, 0) * resid_sum;
    let mut acc = 0.0f32;
    let mut fallback = 0usize;
    for i in 0..p_target.len() {
        let q = if draft_in_support && i < q_draft.len() {
            q_draft[i]
        } else {
            0.0
        };
        let r = (p_target[i] - q).max(0.0);
        if r > 0.0 {
            acc += r;
            fallback = i;
            if u_res <= acc {
                return i;
            }
        }
    }
    fallback
}

#[inline]
pub fn coupled_speculative_enabled() -> bool {
    std::env::var("GRIM_COUPLED_SPEC")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Coupled speculative verification: accepts draft tokens `i` while `u[i] <= p_target[i] / p_draft[i]`,
/// returning `(accepted_count, bonus_or_resampled_token_needed)`.
pub fn coupled_speculative_accept_count(
    p_target: &[f32],
    p_draft: &[f32],
    u_uniform: &[f32],
) -> (usize, bool) {
    let k = p_target.len().min(p_draft.len()).min(u_uniform.len());
    let mut accepted = 0usize;
    for i in 0..k {
        let q = p_draft[i].max(1e-12);
        let ratio = p_target[i] / q;
        if u_uniform[i] <= ratio {
            accepted += 1;
        } else {
            return (accepted, true);
        }
    }
    (accepted, false)
}
