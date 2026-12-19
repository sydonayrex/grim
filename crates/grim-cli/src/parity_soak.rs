//! Greedy lossless soak: compare MTP-on decode against an MTP-off reference
//! trace and classify every divergence (`NearTie` = numeric row variance,
//! `Hard` = state/rollback bug).
//!
//! `GRIM_MTP` is read when the model loads, so a real 27B soak runs as two
//! processes: one `--write-reference` run with `GRIM_MTP=off`, then one
//! `--reference` run with `GRIM_MTP=on` (see `docs/mtp_p2_divergence.md`).
//!
//! Self-contained (no `crate::` references to other binary modules) so
//! `tests/parity_soak_classify.rs` can include it by path.

#![allow(dead_code)]

use std::io::Write;

use grim_core::error::{Error, Result};
use grim_core::model::CausalLm;
use grim_core::session::SessionT;
use serde::{Deserialize, Serialize};

/// One MTP-vs-reference mismatch.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Divergence {
    pub run: usize,
    pub token_index: usize,
    pub pos: usize,
    pub ref_token: u32,
    pub mtp_token: u32,
    pub ref_top2_margin: f32,
    pub accepted_last: usize,
    pub kv_len: usize,
}

impl Divergence {
    /// Canned mismatch for the CPU classifier tests.
    pub fn for_test() -> Self {
        Self {
            run: 0,
            token_index: 1,
            pos: 3,
            ref_token: 2,
            mtp_token: 9,
            ref_top2_margin: 0.01,
            accepted_last: 1,
            kv_len: 4,
        }
    }
}

/// Why the two arms picked different tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DivergenceClass {
    /// The reference top-1/top-2 margin was below epsilon: both tokens were
    /// numerically plausible -> row-variance territory (Tasks 3/4).
    NearTie,
    /// A confident reference pick differs: state/rollback bug (bisect first).
    Hard,
}

/// `NearTie` iff the reference margin is strictly below `margin_eps`.
pub fn classify(d: &Divergence, margin_eps: f32) -> DivergenceClass {
    if d.ref_top2_margin < margin_eps {
        DivergenceClass::NearTie
    } else {
        DivergenceClass::Hard
    }
}

/// First index where the streams differ; a candidate shorter than the
/// reference diverges at its own length. A longer candidate is not flagged
/// (the common prefix matched).
pub fn first_divergence(reference: &[u32], candidate: &[u32]) -> Option<usize> {
    let n = reference.len().min(candidate.len());
    for i in 0..n {
        if reference[i] != candidate[i] {
            return Some(i);
        }
    }
    if candidate.len() < reference.len() {
        Some(candidate.len())
    } else {
        None
    }
}

/// Top-1 minus top-2 of a logits row. Degenerate rows (empty/single) -> 0.0.
pub fn top2_margin(row: &[f32]) -> f32 {
    let mut top = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    for &v in row {
        if v > top {
            second = top;
            top = v;
        } else if v > second {
            second = v;
        }
    }
    if second == f32::NEG_INFINITY {
        0.0
    } else {
        top - second
    }
}

/// In-place llama.cpp-style repetition penalty over the tokens seen so far:
/// positive logits divide by `penalty`, non-positive ones multiply.
pub fn apply_repeat_penalty(row: &mut [f32], history: &[u32], penalty: f32) {
    // Delegate to the production rule. The local loop used to penalize once
    // per OCCURRENCE, while the sampler (grim_tensor::apply_repeat_penalty)
    // penalizes each unique token once - with a token repeated 3x the reference
    // was divided by 1.1^3 instead of 1.1, so the rp soak compared against a
    // decode grim never produces.
    let out = grim_tensor::apply_repeat_penalty(row, penalty, history);
    row.copy_from_slice(&out);
}

/// One arm's greedy stream plus the per-token context the divergence record
/// needs. `accepted_at_token` / `kv_len_at_token` are indexed like `tokens`;
/// entry 0 is the prefill (0 accepted, prompt in KV).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Trace {
    pub tokens: Vec<u32>,
    pub margins: Vec<f32>,
    pub accepted_at_token: Vec<usize>,
    pub kv_len_at_token: Vec<usize>,
}

/// Plain-arm record persisted to JSONL so the MTP-on process can replay it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ReferenceRun {
    pub run: usize,
    pub prompt: Vec<u32>,
    pub tokens: Vec<u32>,
    pub margins: Vec<f32>,
}

/// Knobs shared by both arms.
#[derive(Debug, Clone, Copy)]
pub struct SoakConfig {
    pub max_new: usize,
    pub margin_eps: f32,
    pub stop_at_eos: Option<u32>,
    pub repeat_penalty: Option<f32>,
    /// Sampling temperature. `None`/0 keeps greedy (the parity arms). A
    /// positive value runs the model non-greedy: the plain arm samples on the
    /// host from softmax(row/T) with a fixed seed, and the wrapper arm samples
    /// internally (it needs GRIM_MTP_SAMPLED=1 to draft). Sampled arms are
    /// INFORMATIONAL for parity - the two arms consume different RNG streams.
    pub temperature: Option<f32>,
}

impl Default for SoakConfig {
    fn default() -> Self {
        Self {
            max_new: 256,
            margin_eps: 0.05,
            stop_at_eos: None,
            repeat_penalty: None,
            temperature: None,
        }
    }
}

/// `ids` as an f32 `[1, len]` tensor on `device` (local copy: this file must
/// stay self-contained so `tests/parity_soak_classify.rs` can include it).
fn ids_tensor(ids: &[u32], device: &grim_tensor::Device) -> Result<grim_tensor::Tensor> {
    let data: Vec<f32> = ids.iter().map(|&t| t as f32).collect();
    use grim_tensor::backend::CoreTensorOps as _;
    let shape = grim_tensor::Shape::new(vec![1, ids.len()]);
    let storage = grim_backend_cpu::CpuDevice::new().from_cpu(
        &data,
        &shape,
        grim_tensor::dtype::DType::F32,
    )?;
    Ok(grim_tensor::Tensor::new(
        std::sync::Arc::from(storage),
        shape,
        grim_tensor::dtype::DType::F32,
        grim_tensor::dtype::QuantProvenance::default(),
        device.clone(),
    ))
}

/// Prefill `prompt` in fixed 4096-token chunks (the same idea as `run`'s
/// VRAM-aware chunking, with a conservative constant), returning the logits of
/// the last chunk. Only the last chunk runs the output projection.
fn prefill_chunked(
    model: &dyn CausalLm,
    session: &mut dyn SessionT,
    prompt: &[u32],
) -> Result<grim_tensor::Tensor> {
    const CHUNK: usize = 4096;
    let mut final_out = None;
    let mut start = 0usize;
    while start < prompt.len() {
        let end = (start + CHUNK).min(prompt.len());
        let is_last = end == prompt.len();
        session.set_skip_output_projection(!is_last);
        let sub = &prompt[start..end];
        let sub_pos: Vec<u32> = (start..end).map(|i| i as u32).collect();
        let inp = ids_tensor(sub, model.device())?;
        let pos = ids_tensor(&sub_pos, model.device())?;
        let out = model.forward(session, &inp, &pos, &[])?;
        if is_last {
            final_out = Some(out);
        }
        start = end;
    }
    final_out.ok_or_else(|| Error::Config("empty prefill".into()))
}

/// Aggregate over a soak.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SoakSummary {
    pub runs: usize,
    pub divergences: usize,
    pub near_tie: usize,
    pub hard: usize,
}

impl SoakSummary {
    /// The plan's summary line.
    pub fn line(&self) -> String {
        format!(
            "runs={} divergences={} near_tie={} hard={}",
            self.runs, self.divergences, self.near_tie, self.hard
        )
    }
}


fn last_row(flat: &[f32], width: usize) -> &[f32] {
    if width == 0 || flat.is_empty() {
        return &[];
    }
    &flat[flat.len().saturating_sub(width)..]
}

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as u32
}

/// Greedy decode `cfg.max_new` tokens and record margins/step context.
///
/// Repeat penalty: the host applies it to the logits for plain models (there is
/// no sampler here). A speculative wrapper already applies the session's
/// penalty inside verify, so for it we only install the session fields
/// (`set_repeat_penalty` + `push_generated`) and do not penalize twice.
pub fn greedy_trace(model: &dyn CausalLm, prompt: &[u32], cfg: &SoakConfig) -> Result<Trace> {
    if prompt.is_empty() {
        return Err(Error::Config("parity soak: empty prompt".into()));
    }
    if cfg.max_new == 0 {
        return Ok(Trace::default());
    }
    let mut session = model.new_session();
    let sampled = matches!(cfg.temperature, Some(t) if t > 0.0);
    session.set_sampling_greedy(!sampled);
    // Host sampler for the plain arm (the wrapper samples internally).
    let mut host_rng = grim_core::rng::SimpleRng::new(0x5EED_5A11);
    let sample = |row: &[f32], rng: &mut grim_core::rng::SimpleRng| -> u32 {
        let t = cfg.temperature.unwrap_or(1.0);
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
    if let Some(rp) = cfg.repeat_penalty {
        session.set_repeat_penalty(rp);
    }
    // The soak's own sampler applies the penalty. `model.spec_stats()` cannot
    // suppress it: every soak model is wrapped in `SpeculativeCausalLm`, whose
    // spec_stats is always Some, so the old condition silently left the MTP-off
    // REFERENCE unpenalized while the MTP-on arm applied rp - comparing two
    // different decoders. The candidate's rows are only used for margins when it
    // emits pre-penalized ids, so applying it there is harmless.
    let host_penalty = cfg.repeat_penalty.is_some();
    let mut history: Vec<u32> = Vec::new();
    let mut trace = Trace::default();

    // Chunked like `run`: a 32k prompt in one forward asked for an 806 MB
    // attention workspace the 16 GB cards do not have spare.
    let logits = prefill_chunked(model, &mut *session, prompt)?;
    let flat = logits.to_vec_f32()?;
    let vocab = logits
        .shape()
        .dims()
        .last()
        .copied()
        .unwrap_or(flat.len())
        .max(1);
    let mut row = last_row(&flat, vocab).to_vec();
    if host_penalty {
        apply_repeat_penalty(&mut row, &history, cfg.repeat_penalty.unwrap());
    }
    let tok = if sampled { sample(&row, &mut host_rng) } else { argmax(&row) };
    trace.margins.push(top2_margin(&row));
    trace.tokens.push(tok);
    trace.accepted_at_token.push(0);
    trace.kv_len_at_token.push(session.current_pos());
    session.push_generated(tok);
    history.push(tok);
    if Some(tok) == cfg.stop_at_eos {
        return Ok(trace);
    }

    // Teacher-forcing for M-row vs M=1 row bisects: feed these tokens one at a
    // time instead of the model's own, so both arms process identical inputs.
    let forced: Vec<u32> = std::env::var("GRIM_SOAK_FORCE_TOKENS")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_default();
    let mut pos_next = prompt.len() as u32;
    while trace.tokens.len() < cfg.max_new {
        let last = forced
            // tokens[0] is the prefill token, never fed through this loop.
            .get(trace.tokens.len().saturating_sub(1))
            .copied()
            .unwrap_or_else(|| *trace.tokens.last().unwrap());
        let inp = ids_tensor(&[last], model.device())?;
        let pos = ids_tensor(&[pos_next], model.device())?;
        let logits = model.forward(&mut *session, &inp, &pos, &[])?;
        let flat = logits.to_vec_f32()?;
        // The speculative path emits MORE THAN ONE token per forward
        // (accepted drafts + bonus). Greedy leaves emitted_token_ids empty on
        // purpose: consume `last_accepted_tokens` argmax rows from the logits.
        // Keeping only one argmax per forward shifts the stream.
        let emitted = session.emitted_token_ids().to_vec();
        let accepted = session.last_accepted_tokens();
        let kv_len = session.current_pos();
        let rows = if vocab > 0 { flat.len() / vocab } else { 0 };
        let n_new = if emitted.is_empty() {
            accepted.max(1)
        } else {
            emitted.len()
        };
        for j in 0..n_new {
            if trace.tokens.len() >= cfg.max_new {
                break;
            }
            let mut row = if j < rows {
                flat[j * vocab..(j + 1) * vocab].to_vec()
            } else {
                last_row(&flat, vocab).to_vec()
            };
            if host_penalty {
                apply_repeat_penalty(&mut row, &history, cfg.repeat_penalty.unwrap());
            }
            let tok = if !emitted.is_empty() {
                emitted[j]
            } else if sampled {
                sample(&row, &mut host_rng)
            } else {
                argmax(&row)
            };
            if std::env::var_os("SOAK_DEBUG").is_some() {
                let nan = row.iter().filter(|v| !v.is_finite()).count();
                // The sampler's own pick from this (already penalized) row and
                // history. When the wrapper supplied emitted ids, a mismatch
                // means the wrapper's emission disagrees with a plain penalized
                // decode of the same row - the rp-arm failure mode.
                let san_pick = argmax(&row);
                eprintln!(
                    "[soak] fed={last} pos={} n_new={n_new} rows={rows} accepted={accepted} emitted={emitted:?} hist_len={} hist={history:?} push={tok} san_pick={san_pick} v11={:.6} v1089={:.6} rp={} nonfinite={nan} row[:4]={:?}",
                    pos_next.saturating_sub(n_new as u32),
                    history.len(),
                    row.get(11).copied().unwrap_or(f32::NAN),
                    row.get(1089).copied().unwrap_or(f32::NAN),
                    session.repeat_penalty(),
                    &row[..4.min(row.len())]
                );
            }
            trace.margins.push(top2_margin(&row));
            trace.tokens.push(tok);
            trace.accepted_at_token.push(accepted);
            trace.kv_len_at_token.push(kv_len);
            session.push_generated(tok);
            history.push(tok);
            if Some(tok) == cfg.stop_at_eos {
                return Ok(trace);
            }
        }
        // The forward consumed `n_new` tokens: the next base token is the
        // last emitted one, at position base + n_new.
        pos_next += n_new as u32;
    }
    Ok(trace)
}

/// Compare one reference run against the candidate's trace of the same prompt.
pub fn divergence_of(reference: &ReferenceRun, candidate: &Trace) -> Option<Divergence> {
    let i = first_divergence(&reference.tokens, &candidate.tokens)?;
    Some(Divergence {
        run: reference.run,
        token_index: i,
        pos: reference.prompt.len() + i,
        ref_token: reference.tokens.get(i).copied().unwrap_or(u32::MAX),
        mtp_token: candidate.tokens.get(i).copied().unwrap_or(u32::MAX),
        ref_top2_margin: reference.margins.get(i).copied().unwrap_or(0.0),
        accepted_last: candidate.accepted_at_token.get(i).copied().unwrap_or(0),
        kv_len: candidate
            .kv_len_at_token
            .get(i)
            .copied()
            .unwrap_or(reference.prompt.len()),
    })
}

/// Run the reference arm `runs` times, cycling through `prompts`.
pub fn collect_references(
    model: &dyn CausalLm,
    prompts: &[Vec<u32>],
    runs: usize,
    cfg: &SoakConfig,
) -> Result<Vec<ReferenceRun>> {
    if prompts.is_empty() {
        return Err(Error::Config("parity soak: no prompts".into()));
    }
    let mut out = Vec::with_capacity(runs);
    for run in 0..runs {
        let prompt = &prompts[run % prompts.len()];
        let t = greedy_trace(model, prompt, cfg)?;
        out.push(ReferenceRun {
            run,
            prompt: prompt.clone(),
            tokens: t.tokens,
            margins: t.margins,
        });
    }
    Ok(out)
}

/// Run the candidate arm on every reference prompt; write one JSON line per
/// divergence to `out` and keep going.
pub fn compare_references(
    candidate: &dyn CausalLm,
    refs: &[ReferenceRun],
    cfg: &SoakConfig,
    out: &mut dyn Write,
) -> Result<SoakSummary> {
    let mut summary = SoakSummary::default();
    for r in refs {
        let t = greedy_trace(candidate, &r.prompt, cfg)?;
        if let Some(d) = divergence_of(r, &t) {
            match classify(&d, cfg.margin_eps) {
                DivergenceClass::NearTie => summary.near_tie += 1,
                DivergenceClass::Hard => summary.hard += 1,
            }
            let line = serde_json::to_string(&d)
                .map_err(|e| Error::Config(format!("parity soak: serialize divergence: {e}")))?;
            writeln!(out, "{line}")
                .map_err(|e| Error::Config(format!("parity soak: write divergence: {e}")))?;
            summary.divergences += 1;
        }
        summary.runs += 1;
    }
    Ok(summary)
}

/// Both arms in one process (same model instance twice when the caller passes
/// the same model). Meaningful for plain models; a real MTP soak needs the
/// two-process `--write-reference` / `--reference` flow.
pub fn run_parity_soak(
    reference: &dyn CausalLm,
    candidate: &dyn CausalLm,
    prompts: &[Vec<u32>],
    cfg: &SoakConfig,
    out: &mut dyn Write,
) -> Result<SoakSummary> {
    let refs = collect_references(reference, prompts, prompts.len(), cfg)?;
    compare_references(candidate, &refs, cfg, out)
}

/// Append-only JSONL writer for the reference arm.
pub fn write_references(path: &str, refs: &[ReferenceRun]) -> Result<()> {
    let mut f = std::fs::File::create(path)
        .map_err(|e| Error::Config(format!("parity soak: create '{path}': {e}")))?;
    for r in refs {
        let line = serde_json::to_string(r)
            .map_err(|e| Error::Config(format!("parity soak: serialize reference: {e}")))?;
        writeln!(f, "{line}")
            .map_err(|e| Error::Config(format!("parity soak: write '{path}': {e}")))?;
    }
    Ok(())
}

/// Read the reference JSONL written by an `GRIM_MTP=off` run.
pub fn read_references(path: &str) -> Result<Vec<ReferenceRun>> {
    let s = std::fs::read_to_string(path)
        .map_err(|e| Error::Config(format!("parity soak: read '{path}': {e}")))?;
    s.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            serde_json::from_str(l).map_err(|e| {
                Error::Config(format!(
                    "parity soak: parse reference line in '{path}': {e}"
                ))
            })
        })
        .collect()
}
