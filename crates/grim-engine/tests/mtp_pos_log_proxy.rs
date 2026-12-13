//! T6: real-model pos_log behavioral proxy.
//!
//! After a REJECTED draft, the next MTP step must behave exactly like a fresh
//! session at the committed prefix. The nextn cache is a position log that is
//! truncated to the committed prefix before every draft; if the truncation is
//! wrong, the next draft is built from stale rows and diverges.
//!
//! The proxy is observable through the public API:
//!   plain arm: the trunk adapter, no drafting: prefill, t, t2
//!   spec arm:  the MTP wrapper: prefill, t with a FORCED reject, then t2
//! and then:
//!   - the t2 logits of both arms are bitwise equal (trunk state is clean), and
//!   - the nextn position log stays strictly increasing: a truncation that
//!     keeps the row equal to the bonus position leaves a stale KV row that is
//!     never dropped again.
//!
//! Greedy decode and the serial verify path are required: the native MTP draft
//! is greedy-only, and the per-row path books positions through `set_pos` so a
//! reject restores exactly the committed prefix. The nextn prefill backfill is
//! off so the position log is written only by the draft path (with it on, the
//! 3-row verify batch appends positions too and the log legitimately repeats).
//!
//! Run: GRIM_GPU_TEST=1 cargo test -p grim-engine --release \
//!        --test mtp_pos_log_proxy -- --nocapture

use std::sync::Arc;

use grim_core::model::{AdapterHandle, CausalLm};
use grim_speculative::{Qwen35MtpAdapter, SpeculativeCausalLm};
use grim_tensor::Device;

const PROBE: &str = "/drive/bigfast/grim/models/qwen38-27b/qwen38-27b-probe8-mtp.gguf";

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

#[test]
fn next_step_after_reject_matches_fresh_prefix() {
    if std::env::var("GRIM_GPU_TEST").is_err() {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1");
        return;
    }
    if !std::path::Path::new(PROBE).exists() {
        eprintln!("[SKIP] no probe8-mtp checkpoint");
        return;
    }
    // MTP on (the probe carries nextn), arena bounded for this short run.
    unsafe {
        std::env::set_var("GRIM_MTP", "on");
        std::env::set_var("GRIM_KV_CACHE_LEN", "1024");
        // Serial (non 1-pass) verify: the per-row path books positions through
        // set_pos, so the trunk state after a reject is exactly the committed
        // prefix. The 1-pass path reuses the graph and is exercised elsewhere.
        std::env::set_var("GRIM_MTP_1PASS", "0");
        std::env::set_var("GRIM_MTP_NEXTN_BACKFILL", "0");
    }
    let device = Device::Rocm(0);
    let model = grim_engine::model_loader::load_model_from_gguf(PROBE, device.clone())
        .expect("load probe8-mtp");
    let arc: Arc<dyn CausalLm> = Arc::from(model);
    let adapter = Arc::new(Qwen35MtpAdapter::new(arc.clone()));
    let wrapped = SpeculativeCausalLm::with_native_mtp(Box::new(Qwen35MtpAdapter::new(arc.clone())), adapter);

    let prompt: Vec<u32> = vec![248045, 1156, 198, 814, 20139, 1204, 264, 94562];
    let (t, t2) = (1156u32, 198u32);
    let mk = |v: f32| grim_backend_cpu::cpu_tensor(vec![v], grim_tensor::Shape::new(vec![1]));

    // Plain arm: trunk adapter only, no drafting.
    let mut plain = arc.new_session();
    for (p, &tok) in prompt.iter().enumerate() {
        let _ = arc.forward(plain.as_mut(), &mk(tok as f32), &mk(p as f32), &[] as &[AdapterHandle]).expect("prefill");
    }
    let _ = arc.forward(plain.as_mut(), &mk(t as f32), &mk(prompt.len() as f32), &[] as &[AdapterHandle]).expect("t");
    let b2 = arc
        .forward(plain.as_mut(), &mk(t2 as f32), &mk((prompt.len() + 1) as f32), &[] as &[AdapterHandle])
        .expect("t2")
        .to_vec_f32()
        .expect("readback");

    // Spec arm: same trunk through the MTP wrapper.
    let mut spec = wrapped.new_session();
    // Greedy decode: the native MTP draft path is greedy-only (a sampled
    // proposal has no lossless rejection rule yet), so without this the
    // wrapper drafts nothing and the whole proxy is vacuous.
    spec.set_sampling_greedy(true);
    for (p, &tok) in prompt.iter().enumerate() {
        let _ = wrapped.forward(spec.as_mut(), &mk(tok as f32), &mk(p as f32), &[] as &[AdapterHandle]).expect("prefill");
    }
    // The t step verifies the seeded draft and is FORCED to reject it, so the
    // committed prefix is exactly prompt + t.
    unsafe { std::env::set_var("GRIM_MTP_FORCE_REJECT", "1"); }
    let _ = wrapped.forward(spec.as_mut(), &mk(t as f32), &mk(prompt.len() as f32), &[] as &[AdapterHandle]).expect("t reject");
    unsafe { std::env::remove_var("GRIM_MTP_FORCE_REJECT"); }
    let a2 = wrapped
        .forward(spec.as_mut(), &mk(t2 as f32), &mk((prompt.len() + 1) as f32), &[] as &[AdapterHandle])
        .expect("t2 spec")
        .to_vec_f32()
        .expect("readback");
    let emitted = spec.emitted_token_ids().to_vec();
    let accepted = spec.last_accepted_tokens();

    let vocab = b2.len();
    let a_first = &a2[..vocab.min(a2.len())];
    let bitwise = a_first.iter().zip(&b2).all(|(x, y)| x.to_bits() == y.to_bits());
    let d = a_first.iter().zip(&b2).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    eprintln!(
        "[pos-log-proxy] t2: last_accepted_tokens={accepted} emitted={emitted:?} bitwise_first_row={bitwise} \
         max|d|={d:.3e} plain_argmax={} spec_first_argmax={}",
        argmax(&b2),
        argmax(a_first)
    );
    assert_eq!(
        argmax(a_first),
        argmax(&b2),
        "the first row after a reject must match a fresh prefix"
    );
    assert!(bitwise, "t2 first row is not bitwise equal to the plain arm (max|d| {d:.3e})");
    // Greedy verification emits no ids (the caller uses accepted+1 and the
    // logits) - pinned here on the real model, not just in the decision unit.
    assert!(emitted.is_empty(), "greedy verify must not emit ids, got {emitted:?}");

    // THE PROXY: the nextn block keeps the position log of the KV rows it has
    // written, and every draft truncates it back to the committed prefix. A
    // truncation that keeps the row EQUAL to the bonus position (off-by-one)
    // leaves a stale row that is never dropped again: the log stops being
    // strictly increasing and the cache cursor stays one row ahead forever.
    // Read the live cache through the public model state.
    let nextn_pos = |label: &str| {
        let qwen = arc
            .as_any()
            .downcast_ref::<grim_models_transformer::Qwen35>()
            .expect("spec arm runs on Qwen35");
        let nextn = qwen.nextn.as_ref().expect("nextn block loaded");
        let guard = nextn.cache.lock().unwrap_or_else(|e| e.into_inner());
        let (cache, log) = &*guard;
        let cache_pos = cache.as_ref().map(|c| c.current_pos).unwrap_or(0);
        eprintln!(
            "[pos-log-proxy] {label}: cache_pos={cache_pos} log_len={} tail={:?}",
            log.len(),
            &log[log.len().saturating_sub(8)..]
        );
        assert!(
            log.windows(2).all(|w| w[0] < w[1]),
            "{label}: nextn position log is not strictly increasing - a row at or past \
             the bonus position survived truncation: {log:?}"
        );
    };
    nextn_pos("t2");
}
