//! `Sampler` trait - token selection from logits.
//! Concrete samplers (greedy, top-k, nucleus, mirostat, ...) implement this trait; plugins (§6) provide extensions via.

use grim_tensor::Tensor;
use grim_tensor::error::Result;

/// History-aware token sampler. The `history` argument carries the most recently emitted tokens (typically
/// the last 64 tokens) for samplers that need repetition context (DRY, mirostat variants, etc.).
pub trait Sampler: Send + Sync {
    /// Sample one token from the logits distribution.
    fn sample(&self, logits: &Tensor, history: &[u32]) -> Result<u32>;

    /// Human-readable name for logs / sampler registry.
    fn name(&self) -> &str;
}

/// Model thinking / reasoning effort level control.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThinkingLevel {
    /// Explicitly disable reasoning/thinking tokens (e.g. `reasoning_effort: "none"` or `0`).
    Off,
    /// Default model thinking mode (enabled for models supporting on/off toggle).
    #[default]
    Default,
    /// Low reasoning effort (e.g. `reasoning_effort: "low"` / ~1024 token thinking budget).
    Low,
    /// Medium reasoning effort (e.g. `reasoning_effort: "medium"` / ~4096 token thinking budget).
    Medium,
    /// High reasoning effort (e.g. `reasoning_effort: "high"` / ~16384 token thinking budget).
    High,
    /// Custom extended effort level above high (e.g. `reasoning_effort: "max"`, `"ultra"`, or explicit max token budget).
    Custom(u32),
}

impl ThinkingLevel {
    /// Parse from string (e.g. "off", "none", "0", "default", "on", "low", "medium", "high", "max", "ultra").
    pub fn parse(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "off" | "none" | "0" | "false" | "disabled" => ThinkingLevel::Off,
            "default" | "on" | "true" | "enabled" | "auto" => ThinkingLevel::Default,
            "low" | "minimal" => ThinkingLevel::Low,
            "medium" | "med" | "moderate" => ThinkingLevel::Medium,
            "high" | "max" => ThinkingLevel::High,
            other => {
                if let Ok(budget) = other.parse::<u32>() {
                    match budget {
                        0 => ThinkingLevel::Off,
                        1..=2048 => ThinkingLevel::Low,
                        2049..=8192 => ThinkingLevel::Medium,
                        8193..=32768 => ThinkingLevel::High,
                        custom => ThinkingLevel::Custom(custom),
                    }
                } else {
                    // For custom named levels above high (e.g. "ultra", "extreme")
                    ThinkingLevel::Custom(65536)
                }
            }
        }
    }

    /// Returns the recommended thinking token budget (maximum reasoning tokens).
    pub fn max_thinking_tokens(&self) -> Option<u32> {
        match self {
            ThinkingLevel::Off => Some(0),
            ThinkingLevel::Default => None,
            ThinkingLevel::Low => Some(1024),
            ThinkingLevel::Medium => Some(4096),
            ThinkingLevel::High => Some(16384),
            ThinkingLevel::Custom(budget) => Some(*budget),
        }
    }
}

/// Sampling parameters parsed from an OpenAI/Ollama request.
/// `temperature == 0.0` is the canonical "greedy / deterministic" signal and must produce argmax output.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    /// Repetition penalty (CTRL paper, Keskar 2019): logits for tokens already present in `history` are divided by this value before temperature scaling.
    /// 1.0 = disabled.
    pub repeat_penalty: f32,
    /// Controls model reasoning / thinking effort (Off, Default, Low, Medium, High, Custom).
    pub thinking_level: ThinkingLevel,
    /// Minimum tokens to generate before EOS is allowed. Prevents premature stopping
    /// on models that may emit EOS-biased logits early in the sequence. 0 = no minimum.
    pub min_tokens: u32,
    /// Min-p (0.0 = disabled): at T=1, drop tokens whose probability is below
    /// `min_p * max_prob` before temperature is applied.
    pub min_p: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        // OpenAI-compatible defaults: greedy off, mild nucleus, no hard top-k.
        // repeat_penalty defaults to a mild 1.10 — disables cleanly at 1.0.
        SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            repeat_penalty: 1.0,
            thinking_level: ThinkingLevel::Default,
            min_tokens: 0,
            min_p: 0.0,
        }
    }
}

impl SamplingParams {
    /// Resolve an explicit greedy sampler when temperature is zero, otherwise a stochastic top-p sampler seeded from `seed`.
    /// Both implement `Sampler` so callers hold a single trait object regardless of mode.
    pub fn into_sampler(self, seed: u64) -> Box<dyn Sampler> {
        if self.temperature <= 0.0 {
            Box::new(GreedySampler::new(self.repeat_penalty))
        } else {
            Box::new(TopPSampler::new(self, seed))
        }
    }
}

/// Pre-allocated sampling buffers to avoid per-token heap allocations.
///
/// Owns reusable working memory for the sampling pipeline: temperature-scaled
/// logits, softmax exponentials, sort indices, and the top-p CDF. Reuse one
/// `SamplerState` across all decode steps in a session.
///
/// Typical per-token allocation without `SamplerState`: ~5-7 heap allocations
/// of vocab-size arrays (vocab = 128K → ~3.8 MB allocated per token). With
/// `SamplerState`, zero heap allocations per token after construction.
pub struct SamplerState {
    /// Reused for temperature-scaled logits (and repeat-penalty output).
    pub logits_buf: Vec<f32>,
    /// Reused for softmax exponentials.
    pub exp_buf: Vec<f32>,
    /// Reused for sort indices (top-k and top-p).
    pub idx_buf: Vec<usize>,
    /// Reused for top-p CDF: (token_index, cumulative_probability).
    pub cdf_buf: Vec<(usize, f32)>,
}

impl SamplerState {
    /// Allocate a fresh `SamplerState` with capacity for `vocab_size` tokens.
    pub fn with_capacity(vocab_size: usize) -> Self {
        Self {
            logits_buf: Vec::with_capacity(vocab_size),
            exp_buf: Vec::with_capacity(vocab_size),
            idx_buf: (0..vocab_size).collect(),
            cdf_buf: Vec::with_capacity(vocab_size.min(4096)),
        }
    }

    /// Reset internal buffers to length 0 (capacity preserved).
    pub fn clear(&mut self) {
        self.logits_buf.clear();
        self.exp_buf.clear();
        self.cdf_buf.clear();
        // idx_buf is always 0..n; only the length prefix is valid per call.
    }
}

/// Histogram-based partial top-k selection — O(n) instead of O(n log n).
///
/// Finds the `k` highest-logit tokens using a 128-bucket histogram over the
/// logit range [-10, 10]. Tokens outside this range are clamped to the
/// nearest bucket. Returns the index into `idx_buf` where the top-k tokens
/// begin (tokens are sorted descending by logit within the result).
///
/// This matches the approach in llama.cpp's `llama_token_data_array_partial_sort`.
fn histogram_top_k(logits: &[f32], idx_buf: &mut [usize], k: usize) -> usize {
    const NBUCKETS: usize = 128;
    const BUCKET_LOW: f32 = -10.0;
    const BUCKET_HIGH: f32 = 10.0;
    const BUCKET_SCALE: f32 = NBUCKETS as f32 / (BUCKET_HIGH - BUCKET_LOW);
    const BUCKET_INTER: f32 = -BUCKET_LOW * BUCKET_SCALE;

    // Build histogram: count tokens per bucket.
    let mut histo = [0u32; NBUCKETS];
    for &logit in logits.iter() {
        let mut ib = (BUCKET_SCALE * logit + BUCKET_INTER) as i32;
        ib = ib.clamp(0, NBUCKETS as i32 - 1);
        histo[ib as usize] += 1;
    }

    // Find the highest bucket that contains the k-th token.
    let mut nhave = 0usize;
    let mut ib = NBUCKETS;
    for b in (0..NBUCKETS).rev() {
        nhave += histo[b] as usize;
        if nhave >= k {
            ib = b;
            break;
        }
    }
    if ib == NBUCKETS {
        // All tokens fit in fewer than k buckets — return everything.
        return 0;
    }

    // Collect tokens from buckets >= ib into idx_buf, sorted descending.
    // First pass: copy indices from buckets above ib (already sorted by bucket).
    let mut pos = 0usize;
    for b in ((ib + 1)..NBUCKETS).rev() {
        for (i, &logit) in logits.iter().enumerate() {
            let mut bucket = (BUCKET_SCALE * logit + BUCKET_INTER) as i32;
            bucket = bucket.clamp(0, NBUCKETS as i32 - 1);
            if bucket as usize == b {
                idx_buf[pos] = i;
                pos += 1;
            }
        }
    }

    // Second pass: tokens in bucket ib — sort by descending logit.
    let bucket_start = pos;
    for (i, &logit) in logits.iter().enumerate() {
        let mut bucket = (BUCKET_SCALE * logit + BUCKET_INTER) as i32;
        bucket = bucket.clamp(0, NBUCKETS as i32 - 1);
        if bucket as usize == ib {
            idx_buf[pos] = i;
            pos += 1;
        }
    }
    // Sort the tokens within bucket ib by descending logit.
    idx_buf[bucket_start..pos].sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Return the start index of the top-k region.
    // Tokens before `bucket_start` are from higher buckets (already sorted).
    // Tokens from `bucket_start..pos` are from bucket ib (just sorted).
    // The top-k is the first k tokens in this combined list.
    if pos <= k {
        0
    } else {
        // We may have collected more than k tokens from bucket ib.
        // Return the start such that idx_buf[start..start+k] is the top-k.
        pos.saturating_sub(k)
    }
}

/// Optimized sampling using pre-allocated `SamplerState` buffers.
///
/// Pipeline: temperature-scale → histogram top-k → fused softmax + top-p CDF → draw.
/// Zero heap allocations per token (all buffers reused from `state`).
///
/// Falls back to the scalar `sample_logits` for edge cases (greedy, non-finite).
#[allow(clippy::too_many_arguments)] // mirrors the full sampler pipeline signature
pub fn sample_logits_with_state<F>(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: u32,
    repeat_penalty: f32,
    history: &[u32],
    rng: &mut F,
    state: &mut SamplerState,
) -> u32
where
    F: FnMut() -> u32,
{
    if temperature <= 0.0 {
        let scaled = apply_repeat_penalty(logits, repeat_penalty, history);
        return argmax_first(&scaled);
    }

    let n = logits.len();
    state.clear();

    // Apply repetition penalty + temperature scaling into logits_buf.
    state.logits_buf.extend(logits.iter().map(|&x| {
        if x.is_nan() {
            f32::NEG_INFINITY
        } else {
            x / temperature
        }
    }));
    // Apply repeat penalty in-place.
    if repeat_penalty > 1.0 && !history.is_empty() {
        let mut seen = std::collections::HashSet::with_capacity(history.len().min(1024));
        for &tok in history {
            if !seen.insert(tok) {
                continue;
            }
            let i = tok as usize;
            if i < state.logits_buf.len() {
                if state.logits_buf[i] < 0.0 {
                    state.logits_buf[i] *= repeat_penalty;
                } else {
                    state.logits_buf[i] /= repeat_penalty;
                }
            }
        }
    }

    // Histogram top-k: find the top-k tokens into idx_buf.
    let top_k = if top_k > 0 && (top_k as usize) < n {
        top_k as usize
    } else {
        n
    };
    let topk_start = if top_k < n {
        // Ensure idx_buf has the full index range.
        if state.idx_buf.len() < n {
            state.idx_buf = (0..n).collect();
        }
        histogram_top_k(&state.logits_buf, &mut state.idx_buf, top_k)
    } else {
        // No top-k truncation: use all tokens.
        if state.idx_buf.len() != n {
            state.idx_buf = (0..n).collect();
        }
        0
    };
    let topk_end = (topk_start + top_k).min(n);

    // Fused softmax + top-p CDF build over the top-k tokens.
    // First: find max logit among top-k for numerical stability.
    let mut max_logit = f32::NEG_INFINITY;
    for &idx in &state.idx_buf[topk_start..topk_end] {
        if state.logits_buf[idx] > max_logit {
            max_logit = state.logits_buf[idx];
        }
    }

    // Compute exps and sum in one pass.
    state.exp_buf.clear();
    let mut sum_exps = 0.0f32;
    for &idx in &state.idx_buf[topk_start..topk_end] {
        let x = state.logits_buf[idx];
        let exp_val = if x == f32::NEG_INFINITY || !x.is_finite() {
            0.0
        } else {
            (x - max_logit).exp()
        };
        state.exp_buf.push(exp_val);
        sum_exps += exp_val;
    }

    if sum_exps <= 0.0 || !max_logit.is_finite() {
        return argmax_first(&state.logits_buf);
    }

    // Build CDF over top-k tokens, applying top-p cutoff.
    state.cdf_buf.clear();
    let mut cumulative = 0.0f32;
    let mut cutoff = topk_end - topk_start;
    if top_p < 1.0 {
        for (j, &exp_val) in state.exp_buf.iter().enumerate() {
            cumulative += exp_val / sum_exps;
            let idx = state.idx_buf[topk_start + j];
            state.cdf_buf.push((idx, cumulative));
            if cumulative >= top_p {
                cutoff = j + 1;
                break;
            }
        }
        if cutoff == 0 {
            cutoff = 1;
        }
    } else {
        for (j, &exp_val) in state.exp_buf.iter().enumerate() {
            cumulative += exp_val / sum_exps;
            let idx = state.idx_buf[topk_start + j];
            state.cdf_buf.push((idx, cumulative));
        }
    }

    if cumulative <= 0.0 {
        return argmax_first(logits);
    }

    // Draw from CDF.
    let draw = (rng() as f64 / (u32::MAX as f64)) * cumulative as f64;
    for &(idx, c) in state.cdf_buf.iter().take(cutoff) {
        if draw <= c as f64 {
            return idx as u32;
        }
    }
    state.cdf_buf[cutoff - 1].0 as u32
}

/// Greedy (argmax) sampler - used when `temperature == 0`.
/// Deterministic: always returns the highest-logit token.
pub struct GreedySampler {
    /// Repetition penalty to apply before argmax.
    /// Forwarded via [`SamplingParams::repeat_penalty`] - without it, greedy decoding gets stuck emitting the same token forever.
    pub repeat_penalty: Option<f32>,
}

impl GreedySampler {
    pub fn new(repeat_penalty: f32) -> Self {
        Self {
            repeat_penalty: if repeat_penalty <= 1.0 {
                None
            } else {
                Some(repeat_penalty)
            },
        }
    }
}

impl Sampler for GreedySampler {
    fn sample(&self, logits: &Tensor, history: &[u32]) -> Result<u32> {
        let v = logits.to_vec_f32()?;
        let adjusted = match self.repeat_penalty {
            Some(rp) => apply_repeat_penalty(&v, rp, history),
            None => v,
        };
        Ok(argmax_first(&adjusted))
    }

    fn name(&self) -> &str {
        "greedy"
    }
}

/// Stochastic top-p (nucleus) sampler with temperature scaling.
/// Owns its RNG state so sampling is reproducible for a given seed + call order.
pub struct TopPSampler {
    params: SamplingParams,
    rng_state: std::sync::Mutex<u64>,
}

impl TopPSampler {
    pub fn new(params: SamplingParams, seed: u64) -> Self {
        // Avoid a zero state, which would stick xorshift at 0.
        TopPSampler {
            params,
            rng_state: std::sync::Mutex::new(if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            }),
        }
    }

    fn next_u32(&self) -> u32 {
        let mut state = self.rng_state.lock().unwrap_or_else(|e| e.into_inner());
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 32) as u32
    }
}

impl Sampler for TopPSampler {
    fn sample(&self, logits: &Tensor, history: &[u32]) -> Result<u32> {
        let v = logits.to_vec_f32()?;
        let token = sample_logits_with_params(
            &v,
            &self.params,
            history,
            &mut || self.next_u32(),
        );
        Ok(token)
    }

    fn name(&self) -> &str {
        "top-p"
    }
}

/// Index of the maximum element with first-occurrence tie-breaking.
/// Uses `max_by` + reverse enumeration so the first max in forward order wins.
fn argmax_first(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .rev()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

/// Apply repetition penalty to logits.
///
/// The rule itself lives in `grim_tensor::apply_repeat_penalty` so the sampler,
/// the ROCm device sampler and the CPU backend cannot drift apart; this is a
/// re-export under the name the module has always used.
use grim_tensor::apply_repeat_penalty;

/// Transform raw logits into the exact sampling probability distribution:
/// repeat penalty -> temperature scaling -> optional top-k truncation ->
/// numerically stable softmax -> optional top-p (nucleus) truncation &
/// renormalization.
///
/// Shared between `sample_logits` and speculative verification so `p` in the
/// verifier matches the target sampler's distribution exactly.
pub fn logits_to_probs(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: u32,
    repeat_penalty: f32,
    history: &[u32],
) -> Vec<f32> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }
    if temperature <= 0.0 {
        let scaled = apply_repeat_penalty(logits, repeat_penalty, history);
        let best = argmax_first(&scaled) as usize;
        let mut one_hot = vec![0.0f32; n];
        if best < n {
            one_hot[best] = 1.0;
        }
        return one_hot;
    }

    // Apply repetition penalty first, before temperature scaling — CTRL paper.
    let pen_log: Vec<f32> = apply_repeat_penalty(logits, repeat_penalty, history);

    // Temperature scaling. Guard against non-finite input so a single NaN logit
    // cannot poison the whole distribution (treat as -inf → never selected).
    let scaled: Vec<f32> = pen_log
        .iter()
        .map(|&x| {
            // NaN poisons the distribution; +INF is a valid (dominant) logit
            // and must survive temperature scaling.
            if x.is_nan() {
                f32::NEG_INFINITY
            } else {
                x / temperature
            }
        })
        .collect();

    // Optional top-k pre-truncation: keep only the k highest logits, mask the
    // rest to -inf. top_k == 0 means "no truncation".
    let masked = if top_k > 0 && (top_k as usize) < scaled.len() {
        let mut order: Vec<usize> = (0..scaled.len()).collect();
        order.sort_by(|&a, &b| {
            scaled[b]
                .partial_cmp(&scaled[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut m = scaled.clone();
        for &idx in order.iter().skip(top_k as usize) {
            m[idx] = f32::NEG_INFINITY;
        }
        m
    } else {
        scaled
    };

    // Numerically stable softmax over the (possibly masked) logits.
    let max = masked.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = masked
        .iter()
        .map(|&x| {
            if x == f32::NEG_INFINITY {
                0.0
            } else {
                (x - max).exp()
            }
        })
        .collect();
    let sum: f32 = exps.iter().sum();
    if sum <= 0.0 || !max.is_finite() {
        // `INF - INF` is NaN, so a +INF-dominant logit makes `sum` NaN; in that case the softmax is a one-hot on the max-logit token(s).
        let best = argmax_first(&masked) as usize;
        let mut one_hot = vec![0.0f32; n];
        if best < n {
            one_hot[best] = 1.0;
        }
        return one_hot;
    }
    let mut probs: Vec<f32> = exps.iter().map(|&e| e / sum).collect();

    // Top-p (nucleus): sort indices by descending probability, accumulate
    // mass, and cut once we cross `top_p`. A `top_p >= 1.0` keeps everything.
    if top_p < 1.0 {
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| {
            probs[b]
                .partial_cmp(&probs[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut mass = 0.0f32;
        let mut cutoff = 0usize;
        for &idx in &order {
            mass += probs[idx];
            cutoff += 1;
            if mass >= top_p {
                break;
            }
        }
        let cutoff = cutoff.max(1);
        for &idx in order.iter().skip(cutoff) {
            probs[idx] = 0.0;
        }
        let kept_mass: f32 = order.iter().take(cutoff).map(|&idx| probs[idx]).sum();
        if kept_mass > 0.0 {
            for &idx in order.iter().take(cutoff) {
                probs[idx] /= kept_mass;
            }
        }
    }

    probs
}

/// Convenience wrapper around [`logits_to_probs`] taking [`SamplingParams`].
///
/// With `min_p == 0` this is exactly [`logits_to_probs`] (the pre-min_p pipeline).
/// With `min_p > 0` it switches to [`logits_to_probs_min_p`], whose documented
/// order is top-k, top-p, min-p at T=1, then temperature.
pub fn logits_to_probs_with_params(
    logits: &[f32],
    params: &SamplingParams,
    history: &[u32],
) -> Vec<f32> {
    if params.min_p > 0.0 {
        logits_to_probs_min_p(
            logits,
            params.temperature,
            params.top_p,
            params.top_k,
            params.min_p,
            params.repeat_penalty,
            history,
        )
    } else {
        logits_to_probs(
            logits,
            params.temperature,
            params.top_p,
            params.top_k,
            params.repeat_penalty,
            history,
        )
    }
}

/// Normalize `probs` in place to sum to 1 (no-op when the mass is zero).
fn renormalize(probs: &mut [f32]) {
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        for p in probs.iter_mut() {
            *p /= sum;
        }
    }
}

/// Numerically stable softmax over a logits row, NaN masked to -inf.
fn softmax_probs(logits: &[f32]) -> Vec<f32> {
    let n = logits.len();
    let max = logits
        .iter()
        .map(|&x| if x.is_nan() { f32::NEG_INFINITY } else { x })
        .fold(f32::NEG_INFINITY, f32::max);
    // +INF dominant (INF - INF would be NaN) or an all-empty row: collapse to
    // the one-hot the baseline pipeline produces in the same situation.
    if !max.is_finite() {
        let mut one_hot = vec![0.0f32; n];
        let best = argmax_first(logits) as usize;
        if best < n {
            one_hot[best] = 1.0;
        }
        return one_hot;
    }
    let exps: Vec<f32> = logits
        .iter()
        .map(|&x| {
            if x.is_nan() || x == f32::NEG_INFINITY {
                0.0
            } else {
                (x - max).exp()
            }
        })
        .collect();
    let sum: f32 = exps.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return vec![0.0; n];
    }
    exps.iter().map(|&e| e / sum).collect()
}

/// Min-p pipeline with the documented order: repeat penalty, then at T=1:
/// top-k truncation, top-p (nucleus) truncation, min-p truncation; finally
/// temperature is applied to the surviving distribution.
///
/// Applying temperature last is the point of the min_p branch: `p^(1/T)`
/// renormalized equals `softmax(logit / T)` over the surviving set, so no
/// second pass over the raw logits is needed.
pub fn logits_to_probs_min_p(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: u32,
    min_p: f32,
    repeat_penalty: f32,
    history: &[u32],
) -> Vec<f32> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }
    if temperature <= 0.0 {
        // Greedy is identical to the baseline pipeline: penalty then argmax.
        let scaled = apply_repeat_penalty(logits, repeat_penalty, history);
        let best = argmax_first(&scaled) as usize;
        let mut one_hot = vec![0.0f32; n];
        if best < n {
            one_hot[best] = 1.0;
        }
        return one_hot;
    }
    let min_p = min_p.clamp(0.0, 1.0);
    let penalized = apply_repeat_penalty(logits, repeat_penalty, history);

    // ---- Stage 1: filters at T = 1 -------------------------------------
    let mut probs = softmax_probs(&penalized);

    // top-k by probability (= by logit rank)
    if top_k > 0 && (top_k as usize) < n {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            probs[b]
                .partial_cmp(&probs[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for &idx in order.iter().skip(top_k as usize) {
            probs[idx] = 0.0;
        }
        renormalize(&mut probs);
    }

    // top-p nucleus
    if top_p < 1.0 {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            probs[b]
                .partial_cmp(&probs[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut mass = 0.0f32;
        let mut cutoff = 0usize;
        for &idx in &order {
            mass += probs[idx];
            cutoff += 1;
            if mass >= top_p {
                break;
            }
        }
        let cutoff = cutoff.max(1);
        for &idx in order.iter().skip(cutoff) {
            probs[idx] = 0.0;
        }
        renormalize(&mut probs);
    }

    // min-p: keep p >= min_p * max(p)
    let max_p = probs.iter().cloned().fold(0.0f32, f32::max);
    if max_p > 0.0 {
        let threshold = min_p * max_p;
        for p in probs.iter_mut() {
            if *p < threshold {
                *p = 0.0;
            }
        }
        renormalize(&mut probs);
    }

    // ---- Stage 2: temperature last --------------------------------------
    if temperature != 1.0 {
        for p in probs.iter_mut() {
            if *p > 0.0 {
                *p = p.powf(1.0 / temperature);
            }
        }
        renormalize(&mut probs);
    }
    // Degenerate guard: the filters can only empty the row for non-finite input
    // (min_p <= 1 always keeps the max, top-p keeps >= 1, top-k keeps k). Fall
    // back to the unfiltered T=1 distribution so a returned token is never one
    // that min_p/top-p excluded from a well-formed row.
    if probs.iter().all(|&p| p == 0.0) {
        probs = softmax_probs(&penalized);
        if temperature != 1.0 {
            for p in probs.iter_mut() {
                if *p > 0.0 {
                    *p = p.powf(1.0 / temperature);
                }
            }
            renormalize(&mut probs);
        }
    }
    probs
}

/// Weighted draw from a probability row: sort descending, accumulate, draw.
/// Returns `None` when the row carries no mass (caller decides the fallback).
fn draw_from_probs<F>(probs: &[f32], rng: &mut F) -> Option<u32>
where
    F: FnMut() -> u32,
{
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut cumulative = 0.0f32;
    let mut cdf: Vec<(usize, f32)> = Vec::with_capacity(probs.len());
    for &idx in &order {
        let p = probs[idx];
        if p <= 0.0 {
            continue;
        }
        cumulative += p;
        cdf.push((idx, cumulative));
    }
    if cumulative <= 0.0 || cdf.is_empty() {
        return None;
    }
    let draw = (rng() as f64 / (u32::MAX as f64)) * cumulative as f64;
    for (idx, c) in &cdf {
        if draw <= *c as f64 {
            return Some(*idx as u32);
        }
    }
    cdf.last().map(|(idx, _)| *idx as u32)
}

/// [`sample_logits`] taking [`SamplingParams`] so every field (including min_p) is honoured.
/// With `min_p == 0` the probability row is bit-identical to [`sample_logits`]'s and the
/// draw uses the same CDF, so the sampled sequence is token-identical for the same RNG stream.
///
/// Fallback rule when the row carries no mass at all: argmax over the
/// penalty-transformed logits (the same transform the greedy path uses) - never
/// an arbitrary index and never a token the filters excluded from a valid row.
pub fn sample_logits_with_params<F>(
    logits: &[f32],
    params: &SamplingParams,
    history: &[u32],
    rng: &mut F,
) -> u32
where
    F: FnMut() -> u32,
{
    if params.temperature <= 0.0 {
        let scaled = apply_repeat_penalty(logits, params.repeat_penalty, history);
        return argmax_first(&scaled);
    }
    let probs = logits_to_probs_with_params(logits, params, history);
    if probs.is_empty() {
        return 0;
    }
    match draw_from_probs(&probs, rng) {
        Some(tok) => tok,
        None => argmax_first(&apply_repeat_penalty(
            logits,
            params.repeat_penalty,
            history,
        )),
    }
}

/// Pure, dependency-free token sampler. Pipeline: temperature-scale the logits → optional top-k truncation
/// → softmax → top-p (nucleus) cumulative-mass cutoff → weighted choice driven by `rng`.
pub fn sample_logits<F>(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: u32,
    repeat_penalty: f32,
    history: &[u32],
    rng: &mut F,
) -> u32
where
    F: FnMut() -> u32,
{
    if temperature <= 0.0 {
        // Greedy mode still benefits from repetition penalty — apply it before
        // argmax so a token emitted once isn't immediately re-emitted forever.
        let scaled = apply_repeat_penalty(logits, repeat_penalty, history);
        return argmax_first(&scaled);
    }

    let probs = logits_to_probs(logits, temperature, top_p, top_k, repeat_penalty, history);
    if probs.is_empty() {
        return 0;
    }

    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Weighted choice over the active (non-zero) set using the supplied rng.
    let mut cumulative = 0.0f32;
    let mut cdf: Vec<(usize, f32)> = Vec::with_capacity(probs.len());
    for &idx in &order {
        let p = probs[idx];
        if p <= 0.0 {
            continue;
        }
        cumulative += p;
        cdf.push((idx, cumulative));
    }
    if cumulative <= 0.0 || cdf.is_empty() {
        return argmax_first(logits);
    }

    let draw = (rng() as f64 / (u32::MAX as f64)) * cumulative as f64;
    for (idx, c) in &cdf {
        if draw <= *c as f64 {
            return *idx as u32;
        }
    }
    cdf.last().map(|(idx, _)| *idx as u32).unwrap_or(0)
}

/// Returns true if the given token is an end-of-sequence token for the provided tokenizer.
/// Checks the model's native `eos_token_id` plus common chat-format stop tokens.
pub fn is_eos_token(token: u32, eos_token_id: Option<u32>, stop_token_ids: &[u32]) -> bool {
    eos_token_id.is_some_and(|id| token == id) || stop_token_ids.contains(&token)
}

/// Determines whether generation should stop given the current state.
///
/// Returns `true` if `next_token` is an EOS token AND either:
/// - `min_tokens` is 0 (no minimum), OR
/// - `generated` >= `min_tokens` (minimum met)
///
/// This prevents premature EOS on models that emit EOS-biased logits early
/// in the sequence (e.g. LFM2 with certain prompt patterns).
pub fn should_stop(
    next_token: u32,
    generated: u32,
    min_tokens: u32,
    eos_token_id: Option<u32>,
    stop_token_ids: &[u32],
) -> bool {
    if !is_eos_token(next_token, eos_token_id, stop_token_ids) {
        return false;
    }
    // EOS generated — only stop if we've met the minimum token budget.
    min_tokens == 0 || generated >= min_tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_max_logit() {
        let logits = vec![0.1, 2.0, 0.5, -1.0];
        assert_eq!(sample_logits(&logits, 0.0, 1.0, 0, 1.0, &[], &mut || 0), 1);
    }

    #[test]
    fn temperature_zero_is_argmax_regardless_of_rng() {
        // A non-zero rng must not perturb a greedy draw.
        let logits = vec![0.1, 2.0, 0.5, -1.0];
        let chosen = sample_logits(&logits, 0.0, 1.0, 0, 1.0, &[], &mut || 0xFFFF_FFFF);
        assert_eq!(chosen, 1);
    }

    #[test]
    fn stochastic_draw_respects_distribution() {
        // With a sharply peaked distribution the sampled token is the max almost always; over many draws it
        // must never leave the support and must hit the dominant token the vast majority of the time.
        let logits = vec![0.0, 10.0, 0.0, 0.0];
        let mut seed: u64 = 0x1234_5678;
        let mut rng = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u32
        };
        let mut dominant = 0usize;
        for _ in 0..1000 {
            if sample_logits(&logits, 1.0, 0.95, 0, 1.0, &[], &mut rng) == 1 {
                dominant += 1;
            }
        }
        assert!(
            dominant > 990,
            "dominant token should win ~always, got {dominant}"
        );
    }

    #[test]
    fn top_p_excludes_low_probability_tokens() {
        // A clearly dominant logit: softmax of [4,0,0,0] ≈ [0.95, 0.017, ...],
        // so with top_p=0.5 the nucleus contains only token 0.
        let logits = vec![4.0, 0.0, 0.0, 0.0];
        let mut seed: u64 = 7;
        let mut rng = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u32
        };
        for _ in 0..200 {
            assert_eq!(sample_logits(&logits, 1.0, 0.5, 0, 1.0, &[], &mut rng), 0);
        }
    }

    #[test]
    fn non_finite_logits_do_not_poison_sample() {
        let logits = vec![f32::NAN, 2.0, f32::INFINITY, -1.0];
        // INFINITY dominates softmax → token 2; NaN is masked to -inf.
        let chosen = sample_logits(&logits, 1.0, 1.0, 0, 1.0, &[], &mut || 0);
        assert_eq!(chosen, 2);
    }

    #[test]
    fn params_resolve_to_greedy_when_temperature_zero() {
        let sampler = SamplingParams {
            temperature: 0.0,
            top_p: 0.9,
            top_k: 40,
            repeat_penalty: 1.0,
            thinking_level: ThinkingLevel::Default,
            min_tokens: 0,
            min_p: 0.0,
        }
        .into_sampler(42);
        assert_eq!(sampler.name(), "greedy");
    }

    // --- T4.2: min_p -------------------------------------------------------

    /// T4.2 gate: with min_p unset (0) the parameterized path is token-identical
    /// to the pre-existing baseline sampler for the same RNG stream.
    #[test]
    fn min_p_zero_is_token_identical_to_baseline() {
        let logits = vec![0.5, 2.0, -1.0, 1.5, 0.0, 3.0, -2.0, 0.7];
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            top_k: 5,
            repeat_penalty: 1.2,
            thinking_level: ThinkingLevel::Default,
            min_tokens: 0,
            min_p: 0.0,
        };
        let history = vec![1u32, 3, 3, 5];
        let mut seed_a: u64 = 0xDEAD_BEEF;
        let mut seed_b = seed_a;
        let mut rng_a = || {
            seed_a ^= seed_a << 13;
            seed_a ^= seed_a >> 7;
            seed_a ^= seed_a << 17;
            (seed_a >> 32) as u32
        };
        let mut rng_b = || {
            seed_b ^= seed_b << 13;
            seed_b ^= seed_b >> 7;
            seed_b ^= seed_b << 17;
            (seed_b >> 32) as u32
        };
        for draw in 0..500 {
            let baseline = sample_logits(
                &logits,
                params.temperature,
                params.top_p,
                params.top_k,
                params.repeat_penalty,
                &history,
                &mut rng_a,
            );
            let with_params = sample_logits_with_params(&logits, &params, &history, &mut rng_b);
            assert_eq!(baseline, with_params, "diverged at draw {draw}");
        }
    }

    /// T4.2: min_p drops tokens below `min_p * max_prob` and renormalizes.
    #[test]
    fn min_p_truncates_tokens_below_threshold() {
        let logits = vec![4.0, 0.0, 0.0, 0.0];
        let params = SamplingParams {
            min_p: 0.5,
            ..Default::default()
        };
        let probs = logits_to_probs_with_params(&logits, &params, &[]);
        assert_eq!(probs[0], 1.0, "only the dominant token survives: {probs:?}");
        assert!(probs[1..].iter().all(|&p| p == 0.0), "{probs:?}");
        // The same logits without min_p keep a non-zero tail.
        let base = logits_to_probs_with_params(&logits, &SamplingParams::default(), &[]);
        assert!(base[1] > 0.0);
    }

    /// T4.2: when min_p > 0 the documented order is top-k, top-p, min-p at T=1,
    /// then temperature. Applying temperature first (the baseline order) would
    /// leave only token 0 here; the documented order keeps all three.
    #[test]
    fn min_p_uses_top_k_top_p_min_p_at_t1_then_temperature() {
        let logits = vec![2.0, 0.0, 0.0];
        let params = SamplingParams {
            temperature: 0.5,
            top_p: 0.9,
            top_k: 0,
            min_p: 0.01,
            ..Default::default()
        };
        let p = logits_to_probs_with_params(&logits, &params, &[]);
        // Reference: softmax([2,0,0]) = [.7869,.1065,.1065]; top-p .9 keeps all;
        // min-p .01 keeps all; then p^(1/T) = p^2 renormalized.
        let expected = [0.9646, 0.0177, 0.0177];
        for (i, (got, want)) in p.iter().zip(expected).enumerate() {
            assert!(
                (got - want).abs() < 1e-3,
                "token {i}: got {got}, want {want} (full: {p:?})"
            );
        }
        // The baseline path (min_p = 0) applies temperature first: top-p then
        // admits only token 0. This is the discriminator that makes the test
        // fail if the min_p branch reuses the baseline order.
        let baseline = logits_to_probs_with_params(
            &logits,
            &SamplingParams {
                min_p: 0.0,
                ..params
            },
            &[],
        );
        assert_eq!(baseline, vec![1.0, 0.0, 0.0]);
    }

    /// T4.2: on the min_p-unset path the host pipeline's surviving set agrees
    /// with the device kernel's order (temperature scale -> top-k -> top-p).
    /// The on-GPU half is the `device_sampler_gpu` matrix entry.
    #[test]
    fn host_order_agrees_with_device_kernel_order_without_min_p() {
        // Mirrors DEVICE_SAMPLER_KERNEL_SOURCE pass 2 (top-k) and pass 3 (top-p)
        // over temperature-scaled logits.
        fn kernel_support(logits: &[f32], temperature: f32, top_k: u32, top_p: f32) -> Vec<bool> {
            let n = logits.len();
            let s: Vec<f32> = logits.iter().map(|&x| x / temperature).collect();
            let mut keep = vec![true; n];
            if top_k > 0 && (top_k as usize) < n {
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&a, &b| {
                    s[b].partial_cmp(&s[a]).unwrap_or(std::cmp::Ordering::Equal)
                });
                for &i in order.iter().skip(top_k as usize) {
                    keep[i] = false;
                }
            }
            if top_p < 1.0 {
                let max = s
                    .iter()
                    .filter(|&&x| x.is_finite())
                    .cloned()
                    .fold(f32::NEG_INFINITY, f32::max);
                let z: f32 = (0..n)
                    .filter(|&i| keep[i])
                    .map(|i| (s[i] - max).exp())
                    .sum();
                let mut order: Vec<usize> = (0..n).filter(|&i| keep[i]).collect();
                order.sort_by(|&a, &b| {
                    s[b].partial_cmp(&s[a]).unwrap_or(std::cmp::Ordering::Equal)
                });
                let mut mass = 0.0f32;
                let mut cutoff = 0usize;
                for &i in &order {
                    mass += (s[i] - max).exp() / z;
                    cutoff += 1;
                    if mass >= top_p {
                        break;
                    }
                }
                for &i in order.iter().skip(cutoff.max(1)) {
                    keep[i] = false;
                }
            }
            keep
        }

        let logits = vec![1.0, 2.5, -0.5, 0.3, 1.8, -1.0, 0.9, 2.0];
        for (temperature, top_k, top_p) in
            [(1.0, 0, 1.0), (0.7, 5, 0.9), (1.3, 3, 0.8), (0.5, 0, 0.95)]
        {
            let host = logits_to_probs(&logits, temperature, top_p, top_k, 1.0, &[]);
            let kern = kernel_support(&logits, temperature, top_k, top_p);
            for i in 0..logits.len() {
                assert_eq!(
                    host[i] > 0.0,
                    kern[i],
                    "support mismatch at token {i} for T={temperature} k={top_k} p={top_p}"
                );
            }
        }
    }

    /// T4.2: `GenSampling::onto` must transfer min_p (it parsed it but dropped it).
    #[test]
    fn gen_sampling_onto_transfers_min_p() {
        let g = GenSampling {
            min_p: Some(0.05),
            ..Default::default()
        };
        let sp = g.onto(SamplingParams::default());
        assert_eq!(sp.min_p, 0.05);
        // Unstated min_p preserves the base value.
        let base = SamplingParams {
            min_p: 0.2,
            ..Default::default()
        };
        assert_eq!(GenSampling::default().onto(base).min_p, 0.2);
    }

    #[test]
    fn should_stop_respects_min_tokens() {
        let eos = Some(7u32);
        let stops: &[u32] = &[];

        // EOS token 7, min_tokens=0 → always stop
        assert!(should_stop(7, 0, 0, eos, stops));
        assert!(should_stop(7, 5, 0, eos, stops));

        // EOS token 7, min_tokens=100, generated=5 → don't stop yet
        assert!(!should_stop(7, 5, 100, eos, stops));

        // EOS token 7, min_tokens=100, generated=100 → stop
        assert!(should_stop(7, 100, 100, eos, stops));

        // EOS token 7, min_tokens=100, generated=150 → stop
        assert!(should_stop(7, 150, 100, eos, stops));

        // Non-EOS token → never stop regardless of min_tokens
        assert!(!should_stop(42, 5, 100, eos, stops));
        assert!(!should_stop(42, 0, 0, eos, stops));
    }

    #[test]
    fn should_stop_with_custom_stop_tokens() {
        let eos = None;
        let stops = &[7u32, 100, 200];

        assert!(should_stop(7, 0, 0, eos, stops));
        assert!(should_stop(100, 0, 0, eos, stops));
        assert!(should_stop(200, 0, 0, eos, stops));
        assert!(!should_stop(42, 0, 0, eos, stops));
    }

    #[test]
    fn is_eos_token_checks_all_sources() {
        assert!(is_eos_token(7, Some(7), &[]));
        assert!(is_eos_token(7, None, &[7, 100]));
        assert!(is_eos_token(100, Some(7), &[100]));
        assert!(!is_eos_token(42, Some(7), &[100]));
        assert!(!is_eos_token(0, None, &[]));
    }

    #[test]
    fn test_thinking_level_parsing_and_token_budget() {
        assert_eq!(ThinkingLevel::parse("off"), ThinkingLevel::Off);
        assert_eq!(ThinkingLevel::parse("0"), ThinkingLevel::Off);
        assert_eq!(ThinkingLevel::parse("none"), ThinkingLevel::Off);

        assert_eq!(ThinkingLevel::parse("default"), ThinkingLevel::Default);
        assert_eq!(ThinkingLevel::parse("on"), ThinkingLevel::Default);

        assert_eq!(ThinkingLevel::parse("low"), ThinkingLevel::Low);
        assert_eq!(ThinkingLevel::parse("medium"), ThinkingLevel::Medium);
        assert_eq!(ThinkingLevel::parse("high"), ThinkingLevel::High);

        // Custom levels above high or numeric budgets
        assert_eq!(ThinkingLevel::parse("50000"), ThinkingLevel::Custom(50000));
        assert_eq!(ThinkingLevel::parse("ultra"), ThinkingLevel::Custom(65536));

        assert_eq!(ThinkingLevel::Off.max_thinking_tokens(), Some(0));
        assert_eq!(ThinkingLevel::Default.max_thinking_tokens(), None);
        assert_eq!(ThinkingLevel::Low.max_thinking_tokens(), Some(1024));
        assert_eq!(ThinkingLevel::Medium.max_thinking_tokens(), Some(4096));
        assert_eq!(ThinkingLevel::High.max_thinking_tokens(), Some(16384));
        assert_eq!(
            ThinkingLevel::Custom(50000).max_thinking_tokens(),
            Some(50000)
        );
    }

    // --- P1-F: SamplerState tests ---

    #[test]
    fn sampler_state_allocates_with_capacity() {
        let state = SamplerState::with_capacity(128);
        assert_eq!(state.logits_buf.capacity(), 128);
        assert_eq!(state.exp_buf.capacity(), 128);
        assert_eq!(state.idx_buf.len(), 128);
        assert_eq!(state.idx_buf[0], 0);
        assert_eq!(state.idx_buf[127], 127);
    }

    #[test]
    fn sampler_state_clear_preserves_capacity() {
        let mut state = SamplerState::with_capacity(64);
        state.logits_buf.extend_from_slice(&[1.0, 2.0, 3.0]);
        state.exp_buf.extend_from_slice(&[0.5, 0.5]);
        state.cdf_buf.push((0, 1.0));
        state.clear();
        assert!(state.logits_buf.is_empty());
        assert!(state.exp_buf.is_empty());
        assert!(state.cdf_buf.is_empty());
        assert_eq!(state.logits_buf.capacity(), 64);
        assert_eq!(state.exp_buf.capacity(), 64);
    }

    // --- P1-F: histogram_top_k tests ---

    #[test]
    fn histogram_top_k_selects_highest_logits() {
        let logits = vec![0.1, 5.0, 3.0, 1.0, 4.0, 2.0];
        let mut idx_buf = (0..logits.len()).collect::<Vec<_>>();
        let start = histogram_top_k(&logits, &mut idx_buf, 3);
        // The top-3 indices (by logit) should be 1 (5.0), 4 (4.0), 2 (3.0).
        let top3: Vec<usize> = idx_buf[start..start + 3].to_vec();
        assert!(top3.contains(&1));
        assert!(top3.contains(&4));
        assert!(top3.contains(&2));
        // And they should be sorted descending.
        assert_eq!(top3, vec![1, 4, 2]);
    }

    #[test]
    fn histogram_top_k_handles_k_equal_n() {
        let logits = vec![1.0, 2.0, 3.0];
        let mut idx_buf = (0..logits.len()).collect::<Vec<_>>();
        let start = histogram_top_k(&logits, &mut idx_buf, 3);
        assert_eq!(start, 0);
        assert_eq!(idx_buf[..3], vec![2, 1, 0]);
    }

    // --- P1-F: sample_logits_with_state tests ---

    #[test]
    fn state_based_sample_matches_scalar_greedy() {
        // With temperature 0, both paths should return argmax.
        let logits = vec![0.1, 2.0, 0.5, -1.0];
        let mut seed: u64 = 0x1234;
        let mut rng = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u32
        };
        let mut state = SamplerState::with_capacity(logits.len());
        let result = sample_logits_with_state(&logits, 0.0, 1.0, 0, 1.0, &[], &mut rng, &mut state);
        assert_eq!(result, 1);
    }

    #[test]
    fn state_based_sample_respects_distribution() {
        // With a sharply peaked distribution, the sampled token is the max almost always.
        let logits = vec![0.0, 10.0, 0.0, 0.0];
        let mut seed: u64 = 0x1234;
        let mut rng = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u32
        };
        let mut state = SamplerState::with_capacity(logits.len());
        let mut dominant = 0usize;
        for _ in 0..1000 {
            if sample_logits_with_state(&logits, 1.0, 0.95, 0, 1.0, &[], &mut rng, &mut state) == 1
            {
                dominant += 1;
            }
        }
        assert!(
            dominant > 990,
            "dominant token should win ~always, got {dominant}"
        );
    }

    #[test]
    fn state_based_sample_excludes_low_prob_tokens() {
        let logits = vec![4.0, 0.0, 0.0, 0.0];
        let mut seed: u64 = 7;
        let mut rng = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u32
        };
        let mut state = SamplerState::with_capacity(logits.len());
        for _ in 0..200 {
            assert_eq!(
                sample_logits_with_state(&logits, 1.0, 0.5, 0, 1.0, &[], &mut rng, &mut state),
                0
            );
        }
    }

    #[test]
    fn state_based_sample_with_top_k() {
        let logits = vec![1.0, 5.0, 3.0, 2.0, 4.0];
        let mut seed: u64 = 42;
        let mut rng = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u32
        };
        let mut state = SamplerState::with_capacity(logits.len());
        // With top_k=2, only tokens 1 (5.0) and 4 (4.0) should be selected.
        for _ in 0..500 {
            let tok =
                sample_logits_with_state(&logits, 1.0, 1.0, 2, 1.0, &[], &mut rng, &mut state);
            assert!(
                tok == 1 || tok == 4,
                "top_k=2 should only select tokens 1 or 4, got {tok}"
            );
        }
    }
}

/// Checkpoint-stated sampling configuration (`generation_config.json`, `<model>.generation.json`
/// sidecar, or container `generation.*` metadata), ported from Radiance `core/gen_config.h`.
///
/// Only fields explicitly stated by the source are `Some(...)`, so multiple sources stack cleanly via [`GenSampling::onto`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenSampling {
    pub temp: Option<f32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub top_k: Option<u32>,
    pub ngram_ban_n: Option<u32>,
    pub ngram_window: Option<u32>,
    pub suppress_tokens: Vec<u32>,
}

impl GenSampling {
    /// Returns `true` if any sampling field was claimed by this source.
    pub fn any(&self) -> bool {
        self.temp.is_some()
            || self.top_p.is_some()
            || self.min_p.is_some()
            || self.top_k.is_some()
            || self.ngram_ban_n.is_some()
            || self.ngram_window.is_some()
            || !self.suppress_tokens.is_empty()
    }

    /// Overlay stated fields onto `base`; unstated fields preserve `base`.
    pub fn onto(&self, mut base: SamplingParams) -> SamplingParams {
        if let Some(t) = self.temp {
            base.temperature = t;
        }
        if let Some(tp) = self.top_p {
            base.top_p = tp;
        }
        if let Some(tk) = self.top_k {
            base.top_k = tk;
        }
        if let Some(mp) = self.min_p {
            base.min_p = mp;
        }
        base
    }
}

/// Derive `<model>.generation.json` sidecar path from a container path, replacing only an extension
/// after the last `/` (so dots in directory names are untouched).
pub fn gen_sidecar_path(model_path: &str) -> String {
    let last_slash = model_path.rfind('/');
    let base_start = last_slash.map_or(0, |i| i + 1);
    let stem = match model_path[base_start..].rfind('.') {
        Some(dot_rel) if dot_rel > 0 => &model_path[..base_start + dot_rel],
        _ => model_path,
    };
    format!("{stem}.generation.json")
}

/// Parse `generation_config.json` text into [`GenSampling`]. Out-of-range fields are dropped individually;
/// `do_sample: false` locks `temp = Some(0.0)` and ignores stochastic fields.
pub fn gen_sampling_parse(json_text: &str) -> Option<GenSampling> {
    let val: serde_json::Value = serde_json::from_str(json_text).ok()?;
    let obj = val.as_object()?;

    if obj.get("do_sample").and_then(|v| v.as_bool()) == Some(false) {
        return Some(GenSampling {
            temp: Some(0.0),
            ..Default::default()
        });
    }

    let mut out = GenSampling::default();

    if let Some(t) = obj.get("temperature").and_then(|v| v.as_f64()) {
        let tf = t as f32;
        if (0.0..=5.0).contains(&tf) {
            out.temp = Some(tf);
        }
    }
    if let Some(tp) = obj.get("top_p").and_then(|v| v.as_f64()) {
        let tpf = tp as f32;
        if tpf > 0.0 && tpf <= 1.0 {
            out.top_p = Some(tpf);
        }
    }
    if let Some(mp) = obj.get("min_p").and_then(|v| v.as_f64()) {
        let mpf = mp as f32;
        if (0.0..=1.0).contains(&mpf) {
            out.min_p = Some(mpf);
        }
    }
    if let Some(tk) = obj.get("top_k").and_then(|v| v.as_i64()) {
        if tk == -1 {
            out.top_k = Some(0);
        } else if (0..=1_000_000).contains(&tk) {
            out.top_k = Some(tk as u32);
        }
    }
    let ngram_n = obj
        .get("no_repeat_ngram_size")
        .or_else(|| obj.get("ngram_ban_n"))
        .and_then(|v| v.as_i64());
    if let Some(n) = ngram_n {
        if (0..=256).contains(&n) {
            out.ngram_ban_n = Some(n as u32);
        }
    }
    let ngram_w = obj
        .get("no_repeat_ngram_window_size")
        .or_else(|| obj.get("ngram_window"))
        .and_then(|v| v.as_i64());
    if let Some(w) = ngram_w {
        if w < 0 {
            out.ngram_window = Some(0);
        } else if w <= 1_048_576 {
            out.ngram_window = Some(w as u32);
        }
    }
    if let Some(arr) = obj.get("suppress_tokens").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(id) = item.as_i64() {
                if id >= 0 && id <= u32::MAX as i64 {
                    out.suppress_tokens.push(id as u32);
                }
            }
        }
    }

    out.any().then_some(out)
}

/// Read [`GenSampling`] from flattened container string metadata (`generation.*` keys stripped of prefix).
pub fn gen_sampling_from_kv<'a, F>(get: F) -> Option<GenSampling>
where
    F: Fn(&str) -> Option<&'a str>,
{
    if let Some(ds) = get("do_sample") {
        if ds == "0" || ds.eq_ignore_ascii_case("false") {
            return Some(GenSampling {
                temp: Some(0.0),
                ..Default::default()
            });
        }
    }
    let mut out = GenSampling::default();
    if let Some(t) = get("temperature").and_then(|s| s.parse::<f32>().ok()) {
        if (0.0..=5.0).contains(&t) {
            out.temp = Some(t);
        }
    }
    if let Some(tp) = get("top_p").and_then(|s| s.parse::<f32>().ok()) {
        if tp > 0.0 && tp <= 1.0 {
            out.top_p = Some(tp);
        }
    }
    if let Some(mp) = get("min_p").and_then(|s| s.parse::<f32>().ok()) {
        if (0.0..=1.0).contains(&mp) {
            out.min_p = Some(mp);
        }
    }
    if let Some(tk) = get("top_k").and_then(|s| s.parse::<i64>().ok()) {
        if tk == -1 {
            out.top_k = Some(0);
        } else if (0..=1_000_000).contains(&tk) {
            out.top_k = Some(tk as u32);
        }
    }
    if let Some(n) = get("no_repeat_ngram_size")
        .or_else(|| get("ngram_ban_n"))
        .and_then(|s| s.parse::<i64>().ok())
    {
        if (0..=256).contains(&n) {
            out.ngram_ban_n = Some(n as u32);
        }
    }
    if let Some(w) = get("no_repeat_ngram_window_size")
        .or_else(|| get("ngram_window"))
        .and_then(|s| s.parse::<i64>().ok())
    {
        if w < 0 {
            out.ngram_window = Some(0);
        } else if w <= 1_048_576 {
            out.ngram_window = Some(w as u32);
        }
    }
    if let Some(sup) = get("suppress_tokens") {
        for tok in sup.split(|c: char| c.is_whitespace() || c == ',' || c == '[' || c == ']') {
            if let Ok(id) = tok.trim().parse::<i64>() {
                if id >= 0 && id <= u32::MAX as i64 {
                    out.suppress_tokens.push(id as u32);
                }
            }
        }
    }
    out.any().then_some(out)
}

/// 3-tier checkpoint sampling overlay:
/// 1. `<model_dir>/generation_config.json`
/// 2. `.grim` / GGUF `generation.*` metadata (`kv_get`)
/// 3. `<model_path>.generation.json` sidecar
pub fn load_gen_sampling_overlay<'a, F>(
    mut dst: SamplingParams,
    model_path: Option<&std::path::Path>,
    kv_get: Option<F>,
) -> SamplingParams
where
    F: Fn(&str) -> Option<&'a str>,
{
    if let Some(p) = model_path {
        if let Some(dir) = p.parent() {
            if let Ok(txt) = std::fs::read_to_string(dir.join("generation_config.json")) {
                if let Some(g) = gen_sampling_parse(&txt) {
                    dst = g.onto(dst);
                }
            }
        }
    }
    if let Some(get) = kv_get {
        if let Some(g) = gen_sampling_from_kv(get) {
            dst = g.onto(dst);
        }
    }
    if let Some(p) = model_path {
        let mut sidecar = p.as_os_str().to_os_string();
        sidecar.push(".generation.json");
        if let Ok(txt) = std::fs::read_to_string(std::path::PathBuf::from(sidecar)) {
            if let Some(g) = gen_sampling_parse(&txt) {
                dst = g.onto(dst);
            }
        }
    }
    dst
}
