//! `grim bench --mode decode` - greedy decode benchmark with speculative metrics.
//!
//! One report per prompt: TTFT (prefill -> first token), decode tok/s, per-step
//! wall percentiles and the wrapper's `SpecStats` delta over the run. The token
//! hash pins losslessness: MTP off vs on must print the same `output_sha256`.
//!
//! This module is deliberately self-contained (no `crate::` references to other
//! binary modules) so `tests/bench_decode_report.rs` can include it by path
//! without touching the library root. The integration test exercises only part
//! of it, hence the file-level dead-code allowance.
#![allow(dead_code)]

use std::time::Instant;

use grim_core::error::{Error, Result};
use grim_core::model::CausalLm;
use grim_core::spec_stats::SpecStats;
use grim_tensor::{CoreTensorOps as _, Device, Shape, Tensor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Number of draft positions `SpecStats` tracks (matches `[u64; 8]`).
pub const ACCEPT_POSITIONS: usize = 8;

/// Serializable mirror of `grim_speculative::hooks::ledger::LedgerSummary`
/// (grim-speculative stays serde-free for these types).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Default)]
pub struct LedgerReport {
    pub steps: usize,
    pub wall_ms_mean: f64,
    pub verify_ms_mean: f64,
    pub covered_frac_p50: f64,
    pub base_pct: f64,
    pub draft_pct: f64,
    pub verify_pct: f64,
    pub accept_pct: f64,
    pub commit_pct: f64,
    pub sync_pct: f64,
}

impl LedgerReport {
    pub fn from_summary(s: &grim_speculative::hooks::ledger::LedgerSummary) -> Self {
        Self {
            steps: s.steps,
            wall_ms_mean: s.wall_ms_mean,
            verify_ms_mean: s.verify_ms_mean,
            covered_frac_p50: s.covered_frac_p50,
            base_pct: s.base_pct,
            draft_pct: s.draft_pct,
            verify_pct: s.verify_pct,
            accept_pct: s.accept_pct,
            commit_pct: s.commit_pct,
            sync_pct: s.sync_pct,
        }
    }
}

/// One prompt's decode-bench result. JSON is the baseline artifact format.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DecodeBenchReport {
    pub model: String,
    pub mtp_mode: String,
    pub depth: usize,
    pub ctx_tokens: usize,
    pub new_tokens: usize,
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
    pub step_ms_p50: f64,
    pub step_ms_p95: f64,
    pub mean_accepted_per_step: Option<f64>,
    pub accept_rate_at: Vec<f64>,
    pub output_sha256: String,
    /// Per-step ledger aggregate; present only when `GRIM_DECODE_LEDGER=1`
    /// recorded steps (needs the wrapper call sites from
    /// `docs/mtp_interface_requests.md`). Absent in older baseline JSON too.
    #[serde(default)]
    pub ledger: Option<LedgerReport>,
}

impl DecodeBenchReport {
    /// sha256 hex of the little-endian u32 bytes of the emitted tokens.
    pub fn hash_tokens(tokens: &[u32]) -> String {
        let mut hasher = Sha256::new();
        for t in tokens {
            hasher.update(t.to_le_bytes());
        }
        format!("{:x}", hasher.finalize())
    }

    /// Canned report for the CPU tests (no model needed).
    pub fn for_test(tokens: Vec<u32>) -> Self {
        Self {
            model: "test".into(),
            mtp_mode: "off".into(),
            depth: 0,
            ctx_tokens: 3,
            new_tokens: tokens.len(),
            ttft_ms: 1.0,
            decode_tok_s: 2.0,
            step_ms_p50: 1.0,
            step_ms_p95: 1.0,
            mean_accepted_per_step: None,
            accept_rate_at: vec![0.0; ACCEPT_POSITIONS],
            output_sha256: Self::hash_tokens(&tokens),
            ledger: None,
        }
    }
}

/// Nearest-rank p50/p95 of the sample set. Empty -> `(0.0, 0.0)`, so a
/// single-token run never divides by zero or reports NaN.
pub fn percentiles(mut v: Vec<f64>) -> (f64, f64) {
    if v.is_empty() {
        return (0.0, 0.0);
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let pick = |p: f64| -> f64 {
        let idx = (((v.len() as f64) * p) as usize).clamp(1, v.len()) - 1;
        v[idx]
    };
    (pick(0.50), pick(0.95))
}

/// Argmax over the last `width`-sized row of a flat logits buffer. Ties keep the
/// first (lowest) index, matching a strict-`>` scan. Empty input -> token 0.
pub fn argmax_last_row(flat: &[f32], width: usize) -> u32 {
    if flat.is_empty() || width == 0 {
        return 0;
    }
    let start = flat.len().saturating_sub(width);
    let row = &flat[start..];
    let mut best = 0usize;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as u32
}

/// Launches performed since the run's baseline snapshot: the shared device
/// counter is monotonic, so a saturating subtraction is the delta, and a
/// counter reset mid-run reports 0 instead of wrapping.
pub fn launch_delta(shared: usize, initial: usize) -> usize {
    shared.saturating_sub(initial)
}

/// One run's launch/throughput report - the per-run JSON object and, appended
/// one line at a time, the JSONL the O-gate runner (`scripts/gate.py`) reads.
/// Every field is part of the gate contract: an arm is only comparable when
/// the binary, commit and tree state that produced it travel with the numbers.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LaunchReport {
    /// Measurement arm label (e.g. `plain`, `mtp`, `baseline`).
    pub arm: String,
    /// Model identity (file name or config name).
    pub model: String,
    pub prompt_tokens: usize,
    pub decode_tokens: usize,
    pub steps: u64,
    /// Kernel + GEMM launches this run enqueued (shared counter delta).
    pub total_launches: usize,
    /// `active` / `eager` / `inactive` / `n/a`.
    pub graph: String,
    /// Why the graph did not serve, when known.
    pub graph_reason: Option<String>,
    pub tok_per_s: f64,
    pub ttft_ms: f64,
    pub prefill_tok_per_s: f64,
    /// Peak sampled device memory (hipMemGetInfo, total - min free).
    pub peak_vram_mb: u64,
    pub binary_sha: String,
    pub commit: String,
    pub dirty: bool,
    /// D12 attribution of the measured spans; present only with
    /// `GRIM_PHASE_TRACE` set (diagnostic, never an adoption signal).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phases: Option<PhaseAttribution>,
}

impl LaunchReport {
    /// Canned report for the CPU tests (no model, no device).
    pub fn for_test() -> Self {
        Self {
            arm: "test".into(),
            model: "test".into(),
            prompt_tokens: 3,
            decode_tokens: 5,
            steps: 5,
            total_launches: 0,
            graph: "n/a".into(),
            graph_reason: Some("test".into()),
            tok_per_s: 2.0,
            ttft_ms: 1.0,
            prefill_tok_per_s: 3000.0,
            peak_vram_mb: 0,
            binary_sha: "test".into(),
            commit: "test".into(),
            dirty: false,
            phases: None,
        }
    }

    /// Fill `total_launches` from the shared counter and its baseline snapshot.
    pub fn with_launches(mut self, shared: usize, initial: usize) -> Self {
        self.total_launches = launch_delta(shared, initial);
        self
    }

    /// The JSONL line for this run (no trailing newline).
    pub fn to_jsonl_line(&self) -> Result<String> {
        serde_json::to_string(self)
            .map_err(|e| Error::Config(format!("launch report: serialize: {e}")))
    }
}

/// Append one report as a single JSON line. The 5-repeat artifact is JSONL,
/// not a pretty JSON array, so gate.py can stream repeats and a partial file
/// still parses line by line.
pub fn append_report_jsonl(path: &std::path::Path, report: &LaunchReport) -> Result<()> {
    use std::io::Write as _;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| Error::Config(format!("launch report: open '{}': {e}", path.display())))?;
    writeln!(f, "{}", report.to_jsonl_line()?)
        .map_err(|e| Error::Config(format!("launch report: append '{}': {e}", path.display())))
}

/// Write one report as pretty JSON (the per-run object, overwritten).
pub fn write_report_json(path: &std::path::Path, report: &LaunchReport) -> Result<()> {
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| Error::Config(format!("launch report: serialize: {e}")))?;
    std::fs::write(path, json)
        .map_err(|e| Error::Config(format!("launch report: write '{}': {e}", path.display())))
}

/// sha256 of the running executable, so a report is tied to the exact binary
/// that produced it (a rebuild between arms otherwise silently mixes them).
/// A failure is reported in the field, never as a clean-looking empty string.
pub fn binary_sha256() -> String {
    let read = std::env::current_exe().and_then(std::fs::read);
    match read {
        Ok(bytes) => {
            let mut hasher = Sha256::new();
            hasher.update(&bytes);
            format!("{:x}", hasher.finalize())
        }
        Err(e) => format!("unavailable: {e}"),
    }
}

/// `(commit, dirty)` of the working tree that produced this binary. When git
/// cannot answer, the report says `unknown` and dirty=true: unknown provenance
/// must never look clean.
pub fn git_commit_and_dirty() -> (String, bool) {
    let git = |args: &[&str]| -> Option<std::process::Output> {
        std::process::Command::new("git")
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
    };
    let commit = git(&["rev-parse", "HEAD"])
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string());
    let dirty = git(&["status", "--porcelain"])
        .map(|o| !o.stdout.is_empty())
        .unwrap_or(true);
    (commit, dirty)
}

/// Peak VRAM tracker: total device bytes minus the minimum free bytes seen.
/// Samples are taken at prefill end, every 16 decode steps and after decode;
/// the last sample alone is not the peak because free memory rebounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramSampler {
    total_bytes: u64,
    min_free_bytes: u64,
    samples: u64,
}

/// Decode-step cadence for VRAM samples (step 0 is the prefill-end sample).
pub const VRAM_SAMPLE_EVERY_STEPS: u64 = 16;

impl VramSampler {
    /// First sample: the caller passes total and currently-free bytes.
    pub fn new(total_bytes: u64, free_bytes: u64) -> Self {
        Self {
            total_bytes,
            min_free_bytes: free_bytes,
            samples: 1,
        }
    }

    pub fn sample(&mut self, free_bytes: u64) {
        self.min_free_bytes = self.min_free_bytes.min(free_bytes);
        self.samples += 1;
    }

    pub fn peak_bytes(&self) -> u64 {
        self.total_bytes.saturating_sub(self.min_free_bytes)
    }

    pub fn peak_mb(&self) -> u64 {
        self.peak_bytes() / (1024 * 1024)
    }

    pub fn samples(&self) -> u64 {
        self.samples
    }

    pub fn should_sample(step: u64) -> bool {
        step % VRAM_SAMPLE_EVERY_STEPS == 0
    }
}

/// One span of a run's wall clock, as reported by `GRIM_PHASE_TRACE` (D12).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Tokenize,
    Queue,
    Prefill,
    FirstSample,
    Decode,
    Other,
}

/// Per-phase microsecond attribution. `total_us` is conserved: every input
/// span lands in exactly one field, so a phase cannot silently vanish.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PhaseAttribution {
    pub tokenize_us: u64,
    pub queue_us: u64,
    pub prefill_us: u64,
    pub first_sample_us: u64,
    pub decode_us: u64,
    pub other_us: u64,
}

impl PhaseAttribution {
    pub fn total_us(&self) -> u64 {
        self.tokenize_us
            + self.queue_us
            + self.prefill_us
            + self.first_sample_us
            + self.decode_us
            + self.other_us
    }

    /// TTFT as attributable work: prefill plus the first sample (D2H + argmax).
    pub fn ttft_us(&self) -> u64 {
        self.prefill_us + self.first_sample_us
    }
}

/// Fold a labelled trace into per-phase totals. Pure: the same trace always
/// gives the same attribution, which is what makes it testable on CPU.
pub fn attribute_phases(trace: &[(Phase, u64)]) -> PhaseAttribution {
    let mut a = PhaseAttribution::default();
    for &(phase, us) in trace {
        match phase {
            Phase::Tokenize => a.tokenize_us += us,
            Phase::Queue => a.queue_us += us,
            Phase::Prefill => a.prefill_us += us,
            Phase::FirstSample => a.first_sample_us += us,
            Phase::Decode => a.decode_us += us,
            Phase::Other => a.other_us += us,
        }
    }
    a
}

fn mtp_mode_label() -> String {
    std::env::var("GRIM_MTP").unwrap_or_else(|_| "off".into())
}

fn mtp_depth_label(mode: &str) -> usize {
    if let Ok(v) = std::env::var("GRIM_MTP_DEPTH") {
        if let Ok(n) = v.parse() {
            return n;
        }
    }
    if mode == "off" || mode.is_empty() {
        0
    } else {
        1
    }
}

/// Prefill chunk size for this harness: `GRIM_PREFILL_CHUNK_SIZE`, else 4096.
/// The module is included by path in a test, so it does not depend on `run`'s
/// VRAM-aware chooser; a long-prompt run passes the env explicitly.
fn prefill_chunk() -> usize {
    std::env::var("GRIM_PREFILL_CHUNK_SIZE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|n| n.max(16))
        .unwrap_or(4096)
}

/// Builds a `[1, len]` f32 token/position tensor the way `run.rs` does: host
/// storage tagged with the model's device so the backend can stage it.
fn ids_tensor(ids: &[u32], device: &Device) -> Result<Tensor> {
    let data: Vec<f32> = ids.iter().map(|&t| t as f32).collect();
    let shape = Shape::new(vec![1, ids.len()]);
    let storage = grim_backend_cpu::CpuDevice::new().from_cpu(
        &data,
        &shape,
        grim_tensor::dtype::DType::F32,
    )?;
    Ok(Tensor::new(
        std::sync::Arc::from(storage),
        shape,
        grim_tensor::dtype::DType::F32,
        grim_tensor::dtype::QuantProvenance::default(),
        device.clone(),
    ))
}

/// Step-edge barrier. Reading the logits to host already drains the queue for
/// every kernel feeding the output; on ROCm also synchronize explicitly so
/// side-stream work is charged to the step, not to the next one.
fn sync_step_edge(device: &Device) {
    #[cfg(feature = "rocm")]
    if let Device::Rocm(ord) = device {
        grim_backend_rocm::RocmDevice::shared(*ord).synchronize();
    }
    let _ = device;
}

/// Per-prompt `SpecStats` delta. The wrapper's counters are cumulative for the
/// whole model instance, so each report subtracts the snapshot taken before its
/// prompt. Returns `(mean_accepted_per_step, accept_rate_at)`.
fn stats_delta(before: &SpecStats, after: &SpecStats) -> (Option<f64>, Vec<f64>) {
    let steps = after.steps.saturating_sub(before.steps);
    let accepted = after.accepted.saturating_sub(before.accepted);
    let mean = if steps > 0 {
        Some(accepted as f64 / steps as f64)
    } else {
        None
    };
    let mut rates = Vec::with_capacity(after.drafted_at.len());
    for pos in 0..after.drafted_at.len() {
        let drafted = after.drafted_at[pos].saturating_sub(before.drafted_at[pos]);
        let accepted = after.accepted_at[pos].saturating_sub(before.accepted_at[pos]);
        rates.push(if drafted > 0 {
            accepted as f64 / drafted as f64
        } else {
            0.0
        });
    }
    (mean, rates)
}

/// TOKENS per second, not forwards per second: a speculative forward emits
/// `last_accepted_tokens` tokens, so counting forwards under-reports MTP
/// (1 forward = 1 token only for plain decode).
pub fn tokens_per_sec(generated: usize, step_secs: f64) -> f64 {
    if step_secs > 0.0 {
        generated as f64 / step_secs
    } else {
        0.0
    }
}

/// Greedy decode `max_new` tokens for each prompt and report per-prompt timings
/// plus the spec-stats delta. `max_new == 0` returns a zero report without
/// touching the model.
pub fn run_decode_bench(
    model: &dyn CausalLm,
    prompt_ids: &[Vec<u32>],
    max_new: usize,
    temperature: Option<f32>,
) -> Result<Vec<DecodeBenchReport>> {
    let mtp_mode = mtp_mode_label();
    let depth = mtp_depth_label(&mtp_mode);
    let mut reports = Vec::with_capacity(prompt_ids.len());
    for prompt in prompt_ids {
        if prompt.is_empty() {
            return Err(Error::Config("decode bench: empty prompt".into()));
        }
        if max_new == 0 {
            reports.push(DecodeBenchReport {
                model: model.config().name().to_string(),
                mtp_mode: mtp_mode.clone(),
                depth,
                ctx_tokens: prompt.len(),
                new_tokens: 0,
                ttft_ms: 0.0,
                decode_tok_s: 0.0,
                step_ms_p50: 0.0,
                step_ms_p95: 0.0,
                mean_accepted_per_step: None,
                accept_rate_at: Vec::new(),
                output_sha256: DecodeBenchReport::hash_tokens(&[]),
                ledger: None,
            });
            continue;
        }
        // Drop any steps recorded before this call so the delta below is this
        // prompt's work only.
        let _ = grim_speculative::hooks::ledger::drain();

        let stats_before = model.spec_stats().unwrap_or_default();
        let mut session = model.new_session();
        let sampled = matches!(temperature, Some(t) if t > 0.0);
        session.set_sampling_greedy(!sampled);
        // Host sampler for the plain arm (the wrapper samples internally).
        let mut host_rng = grim_core::rng::SimpleRng::new(0x5EED_5A12);
        let sample = |row: &[f32], rng: &mut grim_core::rng::SimpleRng| -> u32 {
            let t = temperature.unwrap_or(1.0);
            let mx = row.iter().cloned().fold(f32::MIN, f32::max);
            let exps: Vec<f32> = row.iter().map(|x| ((x - mx) / t).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let u = rng.next_f32() * sum;
            let mut cum = 0.0f32;
            for (i, &e) in exps.iter().enumerate() {
                cum += e;
                if cum >= u {
                    return i as u32;
                }
            }
            (exps.len().saturating_sub(1)) as u32
        };

        // Prefill: prompt -> logits for the whole prompt, last row = first token.
        // Chunked so a long prompt does not OOM on prefill intermediates (one
        // 32k chunk asked for an 806 MB workspace the 16 GB cards do not have
        // spare). Self-contained on purpose: tests include this module by path.
        let t0 = Instant::now();
        let chunk = prefill_chunk();
        let logits = if prompt.len() > chunk {
            let mut final_out = None;
            let mut start = 0usize;
            while start < prompt.len() {
                let end = (start + chunk).min(prompt.len());
                let is_last = end == prompt.len();
                session.set_skip_output_projection(!is_last);
                let sub: Vec<u32> = prompt[start..end].to_vec();
                let sub_pos: Vec<u32> = (start..end).map(|i| i as u32).collect();
                let inp = ids_tensor(&sub, model.device())?;
                let pos = ids_tensor(&sub_pos, model.device())?;
                let out = model.forward(&mut *session, &inp, &pos, &[])?;
                if is_last {
                    final_out = Some(out);
                }
                start = end;
            }
            final_out.expect("at least one chunk was processed")
        } else {
            let inp = ids_tensor(prompt, model.device())?;
            let positions: Vec<u32> = (0..prompt.len() as u32).collect();
            let pos = ids_tensor(&positions, model.device())?;
            model.forward(&mut *session, &inp, &pos, &[])?
        };
        let t_fwd = t0.elapsed().as_secs_f64() * 1000.0;
        let flat = logits.to_vec_f32()?; // D2H read = prefill barrier
        if std::env::var_os("GRIM_MTP_TIMING").is_some() {
            eprintln!(
                "[ttft-split] forward_call={t_fwd:.2}ms d2h_wait={:.2}ms",
                t0.elapsed().as_secs_f64() * 1000.0 - t_fwd
            );
        }
        sync_step_edge(model.device());
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let vocab = logits
            .shape()
            .dims()
            .last()
            .copied()
            .unwrap_or(flat.len())
            .max(1);
        let mut out = vec![argmax_last_row(&flat, vocab)];

        // Decode: consume the full emitted stream (the speculative path emits
        // accepted+1 tokens per forward) until max_new tokens exist.
        let mut step_ms = Vec::with_capacity(max_new.saturating_sub(1));
        let mut pos_next = prompt.len() as u32;
        while out.len() < max_new {
            let tok = *out.last().unwrap();
            let inp = ids_tensor(&[tok], model.device())?;
            let pos = ids_tensor(&[pos_next], model.device())?;
            let t0 = Instant::now();
            let logits = model.forward(&mut *session, &inp, &pos, &[])?;
            let flat = logits.to_vec_f32()?; // step-edge barrier
            sync_step_edge(model.device());
            step_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            // The speculative wrapper emits accepted+1 tokens per forward.
            // Greedy leaves emitted_token_ids empty on purpose: the caller
            // consumes `last_accepted_tokens` argmax rows from the logits.
            let emitted = session.emitted_token_ids().to_vec();
            let n_new = if emitted.is_empty() {
                session.last_accepted_tokens().max(1)
            } else {
                emitted.len()
            };
            let rows = if vocab > 0 { flat.len() / vocab } else { 1 };
            for j in 0..n_new {
                let row = if j < rows {
                    &flat[j * vocab..(j + 1) * vocab]
                } else {
                    &flat[flat.len().saturating_sub(vocab)..]
                };
                let tok = match emitted.get(j).copied() {
                    Some(t) => t,
                    None if sampled => sample(row, &mut host_rng),
                    None => argmax_last_row(row, vocab),
                };
                out.push(tok);
            }
            pos_next += n_new as u32;
        }
        out.truncate(max_new);

        let stats_after = model.spec_stats().unwrap_or_default();
        let (mean_accepted_per_step, accept_rate_at) = if model.spec_stats().is_some() {
            stats_delta(&stats_before, &stats_after)
        } else {
            (None, Vec::new())
        };
        let step_secs: f64 = step_ms.iter().sum::<f64>() / 1000.0;
        let decode_tok_s = tokens_per_sec(out.len().saturating_sub(1), step_secs);
        let (step_ms_p50, step_ms_p95) = percentiles(step_ms);
        let ledger = grim_speculative::hooks::ledger::LedgerSummary::from_samples(
            &grim_speculative::hooks::ledger::drain(),
        )
        .map(|s| LedgerReport::from_summary(&s));
        reports.push(DecodeBenchReport {
            model: model.config().name().to_string(),
            mtp_mode: mtp_mode.clone(),
            depth,
            ctx_tokens: prompt.len(),
            new_tokens: out.len(),
            ttft_ms,
            decode_tok_s,
            step_ms_p50,
            step_ms_p95,
            mean_accepted_per_step,
            accept_rate_at,
            output_sha256: DecodeBenchReport::hash_tokens(&out),
            ledger,
        });
    }
    if grim_backend_rocm::device::aql::aql_submit_enabled() {
        let (dispatches, fallbacks) = grim_backend_rocm::device::aql::aql_counters();
        let (packets, batches, max_batch) =
            grim_backend_rocm::device::aql::bridge::batch_stats();
        eprintln!(
            "[aql] native dispatches={dispatches} fallbacks={fallbacks} \
             batches={batches} max_batch={max_batch} packets={packets}"
        );
    }
    Ok(reports)
}

#[cfg(test)]
mod launch_report_tests {
    use super::*;

    /// The launch total is a DELTA of the process-wide counter against the
    /// run's baseline snapshot. A fresh `RocmDevice::new(ord)` has its own
    /// zeroed counter, so the delta against it was always the whole count and
    /// the printed total was 0; the shared instance is the one kernels
    /// increment.
    #[test]
    fn launch_delta_is_shared_minus_initial() {
        assert_eq!(launch_delta(100, 40), 60);
        assert_eq!(launch_delta(0, 0), 0);
        // A counter reset mid-run never underflows the delta.
        assert_eq!(launch_delta(40, 100), 0);
    }

    /// The report's `total_launches` field is exactly that delta - the number
    /// an arm is compared on - not a raw counter.
    #[test]
    fn report_field_carries_the_launch_delta() {
        let report = LaunchReport::for_test().with_launches(1_234, 1_174);
        assert_eq!(report.total_launches, 60);
        let j = serde_json::to_value(&report).unwrap();
        assert_eq!(j["total_launches"], 60);
    }

    /// Every field the O-gates read is in the JSON, under its exact name. A
    /// missing field would make gate.py silently skip a gate.
    #[test]
    fn schema_pins_every_gate_field() {
        let j = serde_json::to_value(LaunchReport::for_test()).unwrap();
        let obj = j.as_object().unwrap();
        for key in [
            "arm",
            "model",
            "prompt_tokens",
            "decode_tokens",
            "steps",
            "total_launches",
            "graph",
            "graph_reason",
            "tok_per_s",
            "ttft_ms",
            "prefill_tok_per_s",
            "peak_vram_mb",
            "binary_sha",
            "commit",
            "dirty",
        ] {
            assert!(obj.contains_key(key), "report is missing `{key}`");
        }
        assert_eq!(obj.len(), 15, "unplanned report field: {obj:?}");
    }

    /// The 5 repeats are one JSON object per line: two pretty JSON reports in
    /// one file cannot be parsed back into a median.
    #[test]
    fn repeats_append_one_json_object_per_line() {
        let path = std::env::temp_dir().join(format!(
            "grim-launch-report-{}-{}.jsonl",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_file(&path);
        let tps = [40.0, 42.0, 41.0, 43.0, 41.5];
        for (i, v) in tps.iter().enumerate() {
            let mut r = LaunchReport::for_test();
            r.tok_per_s = *v;
            r.steps = i as u64;
            append_report_jsonl(&path, &r).unwrap();
        }
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 5, "one line per repeat");
        let parsed: Vec<LaunchReport> = lines
            .iter()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let mut sorted: Vec<f64> = parsed.iter().map(|r| r.tok_per_s).collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(sorted[2], 41.5, "median of the 5 repeats");
        let _ = std::fs::remove_file(&path);
    }

    /// Peak VRAM is total minus the minimum free bytes seen, sampled at
    /// prefill end, every 16 decode steps and after decode - never the last
    /// sample alone (free memory can rebound after a spike).
    #[test]
    fn vram_sampler_tracks_the_minimum_free_and_cadence() {
        let mib = 1024 * 1024;
        // 8 MiB total, sampled at prefill end with 5 MiB free.
        let mut s = VramSampler::new(8 * mib, 5 * mib);
        assert_eq!(s.peak_mb(), 3);
        // A deeper dip is kept...
        s.sample(4 * mib);
        assert_eq!(s.peak_mb(), 4);
        // ...and a rebound does not shrink the peak.
        s.sample(7 * mib);
        assert_eq!(s.peak_mb(), 4);
        assert_eq!(s.samples(), 3);
        // Every 16th decode step is sampled (0 is the prefill-end sample).
        assert!(VramSampler::should_sample(0));
        assert!(VramSampler::should_sample(16));
        assert!(VramSampler::should_sample(32));
        assert!(!VramSampler::should_sample(15));
        assert!(!VramSampler::should_sample(17));
    }

    /// D12: a synthetic trace attributes every microsecond to exactly one
    /// phase, and tokenize / queue / prefill / first sample / decode stay
    /// separate - O4's TTFT is prefill + first sample, not one opaque number.
    #[test]
    fn phase_attribution_splits_a_synthetic_trace() {
        let trace = [
            (Phase::Tokenize, 120u64),
            (Phase::Queue, 80),
            (Phase::Prefill, 4_000),
            (Phase::FirstSample, 25),
            (Phase::Decode, 1_000),
            (Phase::Decode, 1_200),
        ];
        let a = attribute_phases(&trace);
        assert_eq!(a.tokenize_us, 120);
        assert_eq!(a.queue_us, 80);
        assert_eq!(a.prefill_us, 4_000);
        assert_eq!(a.first_sample_us, 25);
        assert_eq!(a.decode_us, 2_200);
        assert_eq!(a.other_us, 0);
        // Nothing is lost or double counted.
        assert_eq!(a.total_us(), trace.iter().map(|(_, us)| us).sum::<u64>());
        assert_eq!(a.ttft_us(), 4_025, "prefill + first sample");
    }

    /// An unlabelled span is conserved in `other_us` rather than dropped.
    #[test]
    fn phase_attribution_never_drops_time() {
        let a = attribute_phases(&[(Phase::Prefill, 10), (Phase::Other, 7)]);
        assert_eq!(a.prefill_us, 10);
        assert_eq!(a.other_us, 7);
        assert_eq!(a.total_us(), 17);
    }
}

#[cfg(test)]
mod tok_rate_tests {
    use super::tokens_per_sec;

    /// A forward that emits two tokens must report twice the forward rate.
    #[test]
    fn token_rate_counts_tokens_not_forwards() {
        // 10 forwards in 1 s, 2 tokens each = 20 tokens/s (not 10).
        assert!((tokens_per_sec(20, 1.0) - 20.0).abs() < 1e-12);
        // Plain decode: 1 token per forward.
        assert!((tokens_per_sec(10, 1.0) - 10.0).abs() < 1e-12);
        assert_eq!(tokens_per_sec(5, 0.0), 0.0);
    }
}
