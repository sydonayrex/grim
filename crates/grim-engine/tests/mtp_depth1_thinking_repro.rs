//! T5b: depth-1 thinking-prompt loop - INVESTIGATION harness.
//!
//! `qwen35.rs:3793-3807` documents that native MTP depth 1 "loops on thinking
//! prompts (pre-existing defect)"; the depth-2 default only avoids it. This
//! harness runs the probe at `GRIM_MTP_DEPTH=1` on a thinking-style prompt for
//! a bounded number of steps and reports the repeated cycle, so the mechanism
//! is visible in one command.
//!
//! It asserts nothing about the loop itself (it is an investigation, not a
//! pass-gate): it always terminates. If the cycle turns out to be a wrapper
//! stop/accept defect it becomes a normal gate.
//!
//! Run: GRIM_GPU_TEST=1 flock /tmp/grim-gpu.lock cargo test -p grim-engine \
//!        --release --test mtp_depth1_thinking_repro -- --ignored --nocapture

use std::sync::Arc;

use grim_core::model::{AdapterHandle, CausalLm};
use grim_speculative::{Qwen35MtpAdapter, SpeculativeCausalLm};
use grim_tensor::Device;

const PROBE: &str = "/drive/bigfast/grim/models/qwen38-27b/qwen38-27b-probe8-mtp.gguf";
const MAX_STEPS: usize = 64;

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// Shortest period p such that the tail repeats, if any (p <= 8, >= 3 repeats).
fn cycle_period(tokens: &[u32]) -> Option<usize> {
    for p in 1..=8usize {
        if tokens.len() >= 3 * p {
            let tail = &tokens[tokens.len() - 3 * p..];
            if (0..3 * p).all(|i| tail[i] == tail[i % p]) {
                return Some(p);
            }
        }
    }
    None
}

#[test]
#[ignore = "investigation: depth-1 thinking loop; run explicitly with GRIM_GPU_TEST=1"]
fn mtp_depth1_thinking_repro() {
    if std::env::var("GRIM_GPU_TEST").is_err() || !std::path::Path::new(PROBE).exists() {
        eprintln!("[SKIP] needs GRIM_GPU_TEST=1 and the probe8-mtp checkpoint");
        return;
    }
    unsafe {
        std::env::set_var("GRIM_MTP", "on");
        std::env::set_var("GRIM_MTP_DEPTH", "1");
        std::env::set_var("GRIM_KV_CACHE_LEN", "1024");
        std::env::set_var("GRIM_DECODE_GRAPH_M2", "0");
        std::env::set_var("GRIM_ROCM_MANAGED_FALLBACK", "allow");
    }
    let device = Device::Rocm(0);
    let model = grim_engine::model_loader::load_model_from_gguf(PROBE, device).expect("load probe8-mtp");
    let arc_model: Arc<dyn CausalLm> = Arc::from(model);
    let adapter = Arc::new(Qwen35MtpAdapter::new(arc_model.clone()));
    let wrapped = SpeculativeCausalLm::with_native_mtp(Box::new(Qwen35MtpAdapter::new(arc_model)), adapter);

    // ChatML thinking prompt: the assistant turn opens a reasoning span.
    let prompt: Vec<u32> = vec![
        248045, 1156, 198, 814, 20139, 1204, 264, 94562, 4138, 303, 1330, 41228, 25, 248046, 198,
        248045, 17313, 198,
    ];
    let mk = |v: &[f32]| grim_backend_cpu::cpu_tensor(v.to_vec(), grim_tensor::Shape::new(vec![1, v.len()]));
    let mut sess = wrapped.new_session();
    sess.set_sampling_greedy(true);
    let pre_ids = mk(&prompt.iter().map(|&x| x as f32).collect::<Vec<_>>());
    let pre_pos = mk(&(0..prompt.len()).map(|i| i as f32).collect::<Vec<_>>());
    let mut out = wrapped.forward(sess.as_mut(), &pre_ids, &pre_pos, &[] as &[AdapterHandle]).expect("prefill");

    let mut tokens: Vec<u32> = Vec::new();
    let vocab = 248320usize;
    for step in 0..MAX_STEPS {
        let flat = out.to_vec_f32().expect("readback");
        let rows = flat.len() / vocab;
        let tok = argmax(&flat[(rows - 1) * vocab..]) as u32;
        tokens.push(tok);
        let pos = sess.current_pos();
        out = wrapped
            .forward(sess.as_mut(), &mk(&[tok as f32]), &mk(&[pos as f32]), &[] as &[AdapterHandle])
            .expect("step");
        if let Some(p) = cycle_period(&tokens) {
            eprintln!("[thinking-repro] cycle period {p} at step {step}: tail {:?}", &tokens[tokens.len() - 3 * p..]);
            break;
        }
    }
    eprintln!("[thinking-repro] tokens ({}) = {tokens:?}", tokens.len());
    eprintln!("[thinking-repro] terminal cycle: {:?}", cycle_period(&tokens));
}
