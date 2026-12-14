//! MTP-on vs MTP-off greedy equivalence gate: whole token streams.
//!
//! The existing row-equivalence gate
//! (`crates/grim-models/transformer/tests/mtp_greedy_equivalence_synth.rs`)
//! compares individual verify rows. This gate compares complete GREEDY token
//! STREAMS through the MTP wrapper on the real probe checkpoint:
//!
//!   plain arm: the trunk (`arc_model`) driven one token at a time, no drafting
//!   spec arm:  `SpeculativeCausalLm` with native MTP drafting + verify
//!
//! Both arms are greedy, share the same prompt and positions, and each arm
//! consumes its OWN previously emitted token. The MTP wrapper may return
//! several logits rows per step (accepted draft rows + the bonus row); their
//! argmaxes are flattened in row order. The two streams are then compared
//! token by token.
//!
//! Greedy MTP MUST be token-identical to MTP-off: this is the p2-targeting
//! gate (see the p2 divergence note on `qwen35_mtp_mode`). A first divergence
//! is reported with the step, the position in the stream, both tokens and the
//! top logits of both rows.
//!
//! Uses the real probe checkpoint (`qwen38-27b-probe8-mtp.gguf`): the synth
//! weight provider has no nextn tensors, so the MTP wrapper cannot be built
//! on a synth Qwen35.
//!
//! Environment adaptations for a single 16 GB card (numerics unchanged):
//! `GRIM_DECODE_GRAPH_M2=0` (the M=2 verify graph does not fit beside the 27B
//! probe) and `GRIM_ROCM_MANAGED_FALLBACK=allow` (eager decode scratch outgrows
//! device VRAM). On this probe the nextn draft head proposes token 0 and is
//! always rejected by the target, so the compared stream exercises the
//! draft/verify/REJECT path; telemetry is printed and a non-zero drafted count
//! is asserted so the gate cannot pass vacuously.
//!
//! Run: GRIM_GPU_TEST=1 flock /tmp/grim-gpu.lock cargo test -p grim-engine \
//!        --release --test mtp_on_off_greedy_probe -- --nocapture

use std::sync::Arc;

use grim_core::model::{AdapterHandle, CausalLm};
use grim_speculative::{Qwen35MtpAdapter, SpeculativeCausalLm};
use grim_tensor::{Device, Shape};

const PROBE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/qwen38-27b/qwen38-27b-probe8-mtp.gguf"
);

/// Decode steps per arm (the task requires >= 16; the 16 GB card caps this).
const STEPS: usize = 16;

/// Same CLI prompt ids as `window_decode_parity.rs` / `cli_decode_parity`
/// ("Explain how a transistor ...").
const PROMPT: [u32; 20] = [
    248045, 1156, 198, 814, 20139, 1204, 264, 94562, 4138, 303, 1330, 41228, 25, 248046, 198, 248045,
    17313, 198, 248068, 198,
];

/// One emitted token plus the full logits row it came from.
struct Emitted {
    token: u32,
    step: usize,
    row: usize,
    logits: Vec<f32>,
}

/// Argmax with the same semantics as `Qwen35::argmax_logits_row`'s host
/// fallback: first index wins ties, NaN never wins.
fn argmax(row: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

/// Top-k `(token, logit)` pairs, descending.
fn top_k(row: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..row.len()).collect();
    idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
    idx.truncate(k);
    idx.into_iter().map(|i| (i, row[i])).collect()
}

fn fmt_top(row: &[f32], k: usize) -> String {
    top_k(row, k)
        .into_iter()
        .map(|(i, v)| format!("{i}:{v:.4}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn tok_tensor(tok: u32) -> grim_tensor::Tensor {
    grim_backend_cpu::cpu_tensor(vec![tok as f32], Shape::new(vec![1, 1]))
}

fn pos_tensor(pos: usize) -> grim_tensor::Tensor {
    grim_backend_cpu::cpu_tensor(vec![pos as f32], Shape::new(vec![1, 1]))
}

/// Device-0 VRAM headroom, so an OOM is attributable to a phase from the log.
fn vram(tag: &str) {
    let (free, total) = grim_backend_rocm::vram_info(0);
    eprintln!(
        "[mtp-on-off] vram {tag}: free={:.2} GB / {:.2} GB",
        free as f64 / 1e9,
        total as f64 / 1e9
    );
}

static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn greedy_mtp_stream_matches_plain_stream() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var("GRIM_GPU_TEST").is_err() {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1");
        return;
    }
    if !std::path::Path::new(PROBE).exists() {
        eprintln!("[SKIP] no probe8-mtp checkpoint at {PROBE}");
        return;
    }
    // The probe carries nextn tensors; the KV arena is bounded for this short
    // run. Single test in this binary, so the process-wide env is safe.
    //
    // GRIM_DECODE_GRAPH_M2=0: the M=2 verify graph does not fit next to the 27B probe
    // on a 16 GB card (measured: graph pool alloc leaves 0.00 GB free and the
    // capture guard aborts). This is the CLI's documented opt-out; the eager
    // verify path snapshots/restores the recurrent state itself, so the stream
    // comparison is unaffected in meaning.
    unsafe {
        std::env::set_var("GRIM_MTP", "on");
        std::env::set_var("GRIM_KV_CACHE_LEN", "1024");
        std::env::set_var("GRIM_DECODE_GRAPH_M2", "0");
        // 16 GB card shared with the rest of the stack: the eager decode path's
        // scratch outgrows device VRAM over ~16 steps, so overflow goes to
        // host-backed managed memory (a documented knob; contents/numerics are
        // unchanged, only placement).
        std::env::set_var("GRIM_ROCM_MANAGED_FALLBACK", "allow");
    }
    let device = Device::Rocm(0);
    let model = grim_engine::model_loader::load_model_from_gguf(PROBE, device)
        .expect("load probe8-mtp");
    vram("after load");

    // Exactly the wrapper construction from run.rs (Qwen35 native MTP arm).
    let arc_model: Arc<dyn CausalLm> = Arc::from(model);
    let adapter = Arc::new(Qwen35MtpAdapter::new(arc_model.clone()));
    let wrapped = SpeculativeCausalLm::with_native_mtp(
        Box::new(Qwen35MtpAdapter::new(arc_model.clone())),
        adapter,
    );

    // ── shared prefill ────────────────────────────────────────────────────
    let prefill_ids = grim_backend_cpu::cpu_tensor(
        PROMPT.iter().map(|&t| t as f32).collect(),
        Shape::new(vec![1, PROMPT.len()]),
    );
    let prefill_pos = grim_backend_cpu::cpu_tensor(
        (0..PROMPT.len()).map(|i| i as f32).collect(),
        Shape::new(vec![1, PROMPT.len()]),
    );

    let mut plain_sess = arc_model.new_session();
    plain_sess.set_sampling_greedy(true);
    let plain_prefill = arc_model
        .forward(plain_sess.as_mut(), &prefill_ids, &prefill_pos, &[] as &[AdapterHandle])
        .expect("plain prefill")
        .to_vec_f32()
        .expect("plain prefill readback");

    let mut spec_sess = wrapped.new_session();
    spec_sess.set_sampling_greedy(true);
    let spec_prefill = wrapped
        .forward(spec_sess.as_mut(), &prefill_ids, &prefill_pos, &[] as &[AdapterHandle])
        .expect("spec prefill")
        .to_vec_f32()
        .expect("spec prefill readback");

    let plain_vocab = plain_prefill.len();
    let spec_vocab = spec_prefill.len();
    assert_eq!(plain_vocab, spec_vocab, "both arms must see the same vocabulary");
    let vocab = plain_vocab;
    vram("after spec prefill");
    let prefill_tok = argmax(&plain_prefill[plain_vocab - vocab..]) as u32;
    let spec_prefill_tok = argmax(&spec_prefill[spec_prefill.len() - vocab..]) as u32;
    assert_eq!(
        prefill_tok, spec_prefill_tok,
        "prefill argmax must agree (same trunk forward)"
    );
    eprintln!(
        "[mtp-on-off] prefill: {} prompt tokens, next token = {prefill_tok} \
         (pos={})",
        PROMPT.len(),
        plain_sess.current_pos(),
    );

    // ── plain arm: one row per step, each step consumes its own last token ─
    let mut plain: Vec<Emitted> = Vec::new();
    let mut plain_tok = prefill_tok;
    for step in 0..STEPS {
        let pos = plain_sess.current_pos();
        let out = arc_model
            .forward(plain_sess.as_mut(), &tok_tensor(plain_tok), &pos_tensor(pos), &[] as &[AdapterHandle])
            .expect("plain decode")
            .to_vec_f32()
            .expect("plain decode readback");
        assert_eq!(out.len(), vocab, "plain decode returns one row");
        let tok = argmax(&out) as u32;
        plain.push(Emitted { token: tok, step, row: 0, logits: out });
        plain_tok = tok;
    }
    // The plain session's KV/scratch is no longer needed: release it (and the
    // allocator's cached blocks) before the spec arm so both arms fit on one
    // 16 GB card. The emitted rows above are host copies.
    vram("after plain arm");
    drop(plain_sess);
    grim_backend_rocm::RocmDevice::shared(0)
        .allocator_handle()
        .empty_cache();
    vram("after plain release");

    // ── spec arm: flatten the wrapper's rows (accepted drafts + bonus) ────
    let mut spec: Vec<Emitted> = Vec::new();
    let mut spec_tok = prefill_tok;
    let mut multi_row_steps = 0usize;
    for step in 0..STEPS {
        let pos = spec_sess.current_pos();
        let out = wrapped
            .forward(spec_sess.as_mut(), &tok_tensor(spec_tok), &pos_tensor(pos), &[] as &[AdapterHandle])
            .expect("spec decode")
            .to_vec_f32()
            .expect("spec decode readback");
        assert_eq!(out.len() % vocab, 0, "spec rows are whole logits rows");
        let rows = out.len() / vocab;
        assert!(rows >= 1, "the wrapper always emits at least the base row");
        if rows > 1 {
            multi_row_steps += 1;
        }
        let mut last = spec_tok;
        for r in 0..rows {
            let row = &out[r * vocab..(r + 1) * vocab];
            let tok = argmax(row) as u32;
            spec.push(Emitted { token: tok, step, row: r, logits: row.to_vec() });
            last = tok;
        }
        spec_tok = last;
    }

    let plain_stream: Vec<u32> = plain.iter().map(|e| e.token).collect();
    let spec_stream: Vec<u32> = spec.iter().map(|e| e.token).collect();
    let tel = wrapped.telemetry();
    eprintln!(
        "[mtp-on-off] telemetry: accept_rate_ema={:.3} steps={} drafted={} accepted={} \
         multi_row_steps={multi_row_steps}",
        tel.accept_rate_ema,
        tel.steps_observed,
        tel.total_drafted_tokens,
        tel.total_accepted_tokens
    );
    // Non-vacuity: a wrapper that never drafts would make both arms the same
    // plain decode and the equivalence below meaningless.
    assert!(
        tel.total_drafted_tokens > 0,
        "the MTP wrapper never verified a draft; the gate would compare the plain path to itself"
    );
    eprintln!("[mtp-on-off] plain stream ({} tokens): {:?}", plain_stream.len(), plain_stream);
    eprintln!("[mtp-on-off] spec  stream ({} tokens): {:?}", spec_stream.len(), spec_stream);

    // Informational: how far apart the two arms' logits rows are at the same
    // stream position (tokens can agree while the rows drift).
    let (mut worst_d, mut worst_at) = (0.0f32, 0usize);
    for (i, (p, s)) in plain.iter().zip(spec.iter()).enumerate() {
        let d = p
            .logits
            .iter()
            .zip(&s.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if d > worst_d {
            worst_d = d;
            worst_at = i;
        }
    }
    eprintln!(
        "[mtp-on-off] logits: worst max|d| = {worst_d:.3e} at stream position {worst_at} \
         (plain top1 {}, spec top1 {})",
        plain.get(worst_at).map(|e| e.token).unwrap_or(u32::MAX),
        spec.get(worst_at).map(|e| e.token).unwrap_or(u32::MAX),
    );

    assert!(
        spec_stream.len() >= plain_stream.len(),
        "each spec step emits at least one token, so the spec stream cannot be shorter"
    );
    let compared = plain_stream.len();
    let mut divergence: Option<usize> = None;
    for i in 0..compared {
        if plain_stream[i] != spec_stream[i] {
            divergence = Some(i);
            break;
        }
    }
    match divergence {
        None => {
            eprintln!(
                "[mtp-on-off] PASS: streams equal for {compared} tokens \
                 ({STEPS} plain steps, {STEPS} spec steps, {} spec tokens)",
                spec_stream.len()
            );
        }
        Some(i) => {
            let p = &plain[i];
            let s = &spec[i];
            eprintln!(
                "[mtp-on-off] DIVERGENCE at stream position {i}: plain={} (step {} row {}) \
                 spec={} (step {} row {})",
                p.token, p.step, p.row, s.token, s.step, s.row
            );
            let lo = i.saturating_sub(2);
            let hi = (i + 3).min(compared);
            for (j, token) in plain_stream.iter().enumerate().take(hi).skip(lo) {
                let spec_tok = spec_stream.get(j).copied().unwrap_or(u32::MAX);
                eprintln!(
                    "[mtp-on-off]   pos {j}: plain={token} spec={spec_tok}{}",
                    if j == i { "  <-- first divergence" } else { "" }
                );
            }
            eprintln!(
                "[mtp-on-off]   plain row: top8 [{}], logit(spec token {}) = {}",
                fmt_top(&p.logits, 8),
                s.token,
                p.logits.get(s.token as usize).copied().unwrap_or(f32::NAN)
            );
            eprintln!(
                "[mtp-on-off]   spec  row: top8 [{}], logit(plain token {}) = {}",
                fmt_top(&s.logits, 8),
                p.token,
                s.logits.get(p.token as usize).copied().unwrap_or(f32::NAN)
            );
        }
    }
    assert_eq!(
        plain_stream,
        spec_stream[..compared],
        "greedy MTP stream must be token-identical to MTP-off (p2-targeting gate)"
    );
}


/// T2a: a forced-accept step must return the whole verify window as contiguous
/// rows (accepted draft rows + the bonus row), in order, with row 0 unchanged -
/// and it must book the position for what it accepted.
///
/// NOT asserted: row i argmax == drafts[i]. Forced accept overrides the count,
/// so on a probe whose draft is always rejected that would be false even when
/// the code is right (judge finding).
#[test]
fn forced_accept_flattens_the_full_window() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var("GRIM_GPU_TEST").is_err() {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1");
        return;
    }
    if !std::path::Path::new(PROBE).exists() {
        eprintln!("[SKIP] no probe8-mtp checkpoint");
        return;
    }
    unsafe {
        std::env::set_var("GRIM_MTP", "on");
        std::env::set_var("GRIM_KV_CACHE_LEN", "1024");
        std::env::set_var("GRIM_DECODE_GRAPH_M2", "0");
        std::env::set_var("GRIM_ROCM_MANAGED_FALLBACK", "allow");
    }
    let device = Device::Rocm(0);
    let model = grim_engine::model_loader::load_model_from_gguf(PROBE, device).expect("load probe8-mtp");
    let arc_model: Arc<dyn CausalLm> = Arc::from(model);
    let adapter = Arc::new(Qwen35MtpAdapter::new(arc_model.clone()));
    let wrapped = SpeculativeCausalLm::with_native_mtp(
        Box::new(Qwen35MtpAdapter::new(arc_model.clone())),
        adapter,
    );

    let prefill_ids = grim_backend_cpu::cpu_tensor(
        PROMPT.iter().map(|&t| t as f32).collect(),
        Shape::new(vec![1, PROMPT.len()]),
    );
    let prefill_pos = grim_backend_cpu::cpu_tensor(
        (0..PROMPT.len()).map(|i| i as f32).collect(),
        Shape::new(vec![1, PROMPT.len()]),
    );

    // Both arms see an identical prefix; only the force flag differs.
    let run = |force: bool| -> (Vec<f32>, usize, usize, usize) {
        let mut s = wrapped.new_session();
        s.set_sampling_greedy(true);
        let _ = wrapped
            .forward(s.as_mut(), &prefill_ids, &prefill_pos, &[] as &[AdapterHandle])
            .expect("prefill");
        let pos = s.current_pos();
        let kv = s.kv_mut().map(|kv| kv.len()).unwrap_or(0);
        if force {
            unsafe { std::env::set_var("GRIM_MTP_FORCE_ACCEPT", "1"); }
        }
        let out = wrapped
            .forward(s.as_mut(), &tok_tensor(1156), &pos_tensor(pos), &[] as &[AdapterHandle])
            .expect("step")
            .to_vec_f32()
            .expect("readback");
        unsafe { std::env::remove_var("GRIM_MTP_FORCE_ACCEPT"); }
        let pos_delta = s.current_pos() - pos;
        let kv_delta = s.kv_mut().map(|kv| kv.len()).unwrap_or(0) - kv;
        (out, pos_delta, s.last_accepted_tokens(), kv_delta)
    };

    let (no_force, _, _, _) = run(false);
    let (forced, pos_after, accepted, kv_after) = run(true);
    let vocab = no_force.len();
    assert_eq!(forced.len() % vocab, 0);
    let rows = forced.len() / vocab;
    eprintln!(
        "[forced-accept] no_force_rows={} forced_rows={rows} accepted={accepted} pos_advance={}",
        no_force.len() / vocab,
        pos_after
    );
    // depth 2 -> verify_len 2 -> 3 rows (2 accepted + bonus).
    assert_eq!(rows, 3, "forced accept must return verify_len+1 contiguous rows");
    assert_eq!(accepted, 3, "last_accepted_tokens is emitted = accepted+1");
    let d = no_force
        .iter()
        .zip(&forced[..vocab])
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(d <= 1e-2, "row 0 changed under forced accept (max|d| {d:.3e})");
    assert_eq!(pos_after, 3, "a full window advances 1+accepted = 3");
    // KV length is not exposed by a device-KV session (kv_mut is None), so the
    // committed-row contract is asserted in the fake gate, not here.
    let _ = kv_after;

    // T4: the same forced window, but the draft token is a stop token. It is
    // kept and committed; the row after it is not.
    wrapped.set_stop_tokens(vec![0]);
    let (_stopped, pos_stop, acc_stop, _kv_stop) = run(true);
    wrapped.set_stop_tokens(Vec::new());
    eprintln!(
        "[stop-window] pos_delta={pos_stop} accepted={acc_stop} (full: {pos_after}/{accepted})"
    );
    assert_eq!(acc_stop, 2, "stop token accepted -> emitted 2");
    assert_eq!(pos_stop, 2, "position stops after the stop row");
}

/// Synthetic accept/reject state-invariance soak (16 steps alternating
/// `GRIM_MTP_FORCE_ACCEPT`). Proves position/state invariants and finiteness
/// across both accept-flatten and reject-rollback paths.
#[test]
#[ignore = "requires GRIM_GPU_TEST=1 and probe8-mtp on disk"]
fn mtp_synthetic_accept_reject_soak() {
    if std::env::var("GRIM_GPU_TEST").is_err() || !std::path::Path::new(PROBE).exists() {
        eprintln!("[SKIP] needs GRIM_GPU_TEST=1 and the probe8-mtp checkpoint");
        return;
    }
    unsafe {
        std::env::set_var("GRIM_MTP", "on");
    }
    let device = Device::Rocm(0);
    let model = grim_engine::model_loader::load_model_from_gguf(PROBE, device).expect("load probe8-mtp");
    let arc_model: Arc<dyn CausalLm> = Arc::from(model);
    let adapter = Arc::new(Qwen35MtpAdapter::new(arc_model.clone()));
    let wrapped = SpeculativeCausalLm::with_native_mtp(
        Box::new(Qwen35MtpAdapter::new(arc_model)),
        adapter,
    );

    let prefill_ids = grim_backend_cpu::cpu_tensor(
        PROMPT.iter().map(|&t| t as f32).collect(),
        Shape::new(vec![1, PROMPT.len()]),
    );
    let prefill_pos = grim_backend_cpu::cpu_tensor(
        (0..PROMPT.len()).map(|i| i as f32).collect(),
        Shape::new(vec![1, PROMPT.len()]),
    );

    let mut s = wrapped.new_session();
    s.set_sampling_greedy(true);
    let _ = wrapped
        .forward(s.as_mut(), &prefill_ids, &prefill_pos, &[] as &[AdapterHandle])
        .expect("prefill");

    let mut next_tok: u32 = 1156;
    let mut forced_accepts = 0usize;
    let mut forced_rejects = 0usize;
    let mut emitted_tokens: Vec<u32> = Vec::new();

    for step in 0..16usize {
        let force = step % 2 == 0;
        let pos_before = s.current_pos();
        if force {
            unsafe { std::env::set_var("GRIM_MTP_FORCE_ACCEPT", "1"); }
        } else {
            unsafe { std::env::remove_var("GRIM_MTP_FORCE_ACCEPT"); }
        }
        let out = wrapped
            .forward(s.as_mut(), &tok_tensor(next_tok), &pos_tensor(pos_before), &[] as &[AdapterHandle])
            .expect("soak step")
            .to_vec_f32()
            .expect("readback");
        unsafe { std::env::remove_var("GRIM_MTP_FORCE_ACCEPT"); }

        assert!(out.iter().all(|v| v.is_finite()), "step {step}: non-finite logit");
        let emitted = s.last_accepted_tokens();
        let pos_after = s.current_pos();
        assert_eq!(
            pos_after,
            pos_before + emitted,
            "step {step} (force={force}): pos mismatch"
        );
        if force && step > 0 {
            assert!(emitted > 1, "step {step}: force-accept must accept >0 drafts");
            forced_accepts += emitted - 1;
        } else if !force {
            assert_eq!(emitted, 1, "step {step}: reject path must emit 1 token");
            forced_rejects += 1;
        }
        let vocab = out.len() / emitted.max(1);
        let last_row = &out[out.len() - vocab..];
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in last_row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        next_tok = best_i as u32;
        emitted_tokens.push(next_tok);
    }

    assert!(forced_accepts > 0, "soak must exercise accepted drafts");
    assert!(forced_rejects > 0, "soak must exercise rejected drafts");
    eprintln!(
        "[soak] 16 steps clean: forced_accepts={forced_accepts} forced_rejects={forced_rejects} final_pos={} unique_toks={}",
        s.current_pos(),
        emitted_tokens.iter().collect::<std::collections::HashSet<_>>().len()
    );
}
