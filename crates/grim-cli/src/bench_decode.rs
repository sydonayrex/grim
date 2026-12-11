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
    Ok(reports)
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
