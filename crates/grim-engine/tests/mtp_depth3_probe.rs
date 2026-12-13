//! T5a: MTP depth 3 on the real probe checkpoint.
//!
//! The depth-2 default is the only depth with a gate; depth 3 was historically
//! lossy (eager fallback) or faulting, and the graph-side batch>2 commit was
//! later relaxed without a test. This gate runs 8 greedy steps at
//! `GRIM_MTP_DEPTH=3` on the eager path (the M=2 graph does not fit beside the
//! probe on 16 GB) and asserts, per step:
//!   - no device fault (the run completes),
//!   - the returned rows == accepted + 1 (contiguous verify rows + bonus),
//!   - the T1 position invariant: pos advances by 1 + accepted.
//!
//! Run: GRIM_GPU_TEST=1 flock /tmp/grim-gpu.lock cargo test -p grim-engine \
//!        --release --test mtp_depth3_probe -- --nocapture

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
fn depth_three_runs_and_keeps_the_window_invariant() {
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
        std::env::set_var("GRIM_MTP_DEPTH", "3");
        std::env::set_var("GRIM_KV_CACHE_LEN", "1024");
        std::env::set_var("GRIM_DECODE_GRAPH_M2", "0");
        std::env::set_var("GRIM_ROCM_MANAGED_FALLBACK", "allow");
    }
    let device = Device::Rocm(0);
    let model = grim_engine::model_loader::load_model_from_gguf(PROBE, device).expect("load probe8-mtp");
    let arc_model: Arc<dyn CausalLm> = Arc::from(model);
    let adapter = Arc::new(Qwen35MtpAdapter::new(arc_model.clone()));
    let wrapped = SpeculativeCausalLm::with_native_mtp(
        Box::new(Qwen35MtpAdapter::new(arc_model)),
        adapter,
    );

    let prompt: Vec<u32> = vec![248045, 1156, 198, 814, 20139, 1204, 264, 94562];
    let mk = |v: &[f32]| grim_backend_cpu::cpu_tensor(v.to_vec(), grim_tensor::Shape::new(vec![1, v.len()]));
    let mut sess = wrapped.new_session();
    sess.set_sampling_greedy(true);
    let pre_ids = mk(&prompt.iter().map(|&x| x as f32).collect::<Vec<_>>());
    let pre_pos = mk(&(0..prompt.len()).map(|i| i as f32).collect::<Vec<_>>());
    let _ = wrapped.forward(sess.as_mut(), &pre_ids, &pre_pos, &[] as &[AdapterHandle]).expect("prefill");

    let mut tok = 1156u32;
    let mut multi = 0usize;
    for step in 0..8 {
        let pos = sess.current_pos();
        let out = wrapped
            .forward(sess.as_mut(), &mk(&[tok as f32]), &mk(&[pos as f32]), &[] as &[AdapterHandle])
            .expect("depth-3 step (no fault)")
            .to_vec_f32()
            .expect("readback");
        let accepted = sess.last_accepted_tokens().saturating_sub(1);
        let rows = out.len() / 248320;
        assert_eq!(rows, accepted + 1, "step {step}: rows must be accepted+1");
        assert_eq!(
            sess.current_pos(),
            pos + 1 + accepted,
            "step {step}: position invariant"
        );
        if rows > 1 {
            multi += 1;
        }
        tok = argmax(&out[(rows - 1) * 248320..]) as u32;
        eprintln!("[depth3] step {step}: rows={rows} accepted={accepted}");
    }
    eprintln!("[depth3] 8 steps clean, multi-row steps={multi}");
}
