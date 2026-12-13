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
//!   - the first token the spec arm emits at t2 is the plain arm's greedy pick
//!     (the next draft was correct, i.e. it started from the committed prefix).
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
        "[pos-log-proxy] t2: accepted={accepted} emitted={emitted:?} bitwise_first_row={bitwise} \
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
    // THE PROXY: the draft at t2 was built after the forced reject. If the
    // nextn position log had not been truncated to the committed prefix, the
    // draft would start from stale rows and be rejected (accepted == 0).
    assert!(
        accepted >= 1,
        "the first draft after a reject was rejected: the nextn cache did not \
         return to the committed prefix"
    );
}
