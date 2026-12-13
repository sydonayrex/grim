//! T1 real arm: after a REJECTED verify window the session position must be
//! exactly where plain decode would be - base + 1 + accepted.
//!
//! With the M2 graph declined (GRIM_DECODE_GRAPH_M2=0) the verify forward runs
//! eagerly, and `Qwen35::forward` advances the session by its input rows
//! (qwen35.rs:5601). The wrapper must not advance a second time on top of that.
//! Before the fix the reject path ended at base+2+verify_len instead of base+1.
//!
//! Run: GRIM_GPU_TEST=1 flock /tmp/grim-gpu.lock cargo test -p grim-engine \
//!        --release --test mtp_1pass_position_probe -- --nocapture

use std::sync::Arc;

use grim_core::model::{AdapterHandle, CausalLm};
use grim_speculative::{Qwen35MtpAdapter, SpeculativeCausalLm};
use grim_tensor::Device;

const PROBE: &str = "/drive/bigfast/grim/models/qwen38-27b/qwen38-27b-probe8-mtp.gguf";

#[test]
fn one_pass_reject_position_matches_plain() {
    if std::env::var("GRIM_GPU_TEST").is_err() {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1");
        return;
    }
    if !std::path::Path::new(PROBE).exists() {
        eprintln!("[SKIP] no probe8-mtp checkpoint");
        return;
    }
    // Eager verify: the M2 graph does not fit beside probe8 on 16 GB.
    unsafe {
        std::env::set_var("GRIM_MTP", "on");
        std::env::set_var("GRIM_KV_CACHE_LEN", "1024");
        std::env::set_var("GRIM_DECODE_GRAPH_M2", "0");
        std::env::set_var("GRIM_ROCM_MANAGED_FALLBACK", "allow");
    }
    let device = Device::Rocm(0);
    let model = grim_engine::model_loader::load_model_from_gguf(PROBE, device)
        .expect("load probe8-mtp");
    let arc_model: Arc<dyn CausalLm> = Arc::from(model);
    let adapter = Arc::new(Qwen35MtpAdapter::new(arc_model.clone()));
    let wrapped = SpeculativeCausalLm::with_native_mtp(
        Box::new(Qwen35MtpAdapter::new(arc_model.clone())),
        adapter,
    );

    let prompt: Vec<u32> = vec![248045, 1156, 198, 814, 20139, 1204, 264, 94562];
    let t = 1156u32;
    let mk = |v: &[f32]| grim_backend_cpu::cpu_tensor(v.to_vec(), grim_tensor::Shape::new(vec![1, v.len()]));

    // Plain arm: prefill + one decode step.
    let mut plain = arc_model.new_session();
    plain.set_sampling_greedy(true);
    let pre_ids = mk(&prompt.iter().map(|&x| x as f32).collect::<Vec<_>>());
    let pre_pos = mk(&(0..prompt.len()).map(|i| i as f32).collect::<Vec<_>>());
    let _ = arc_model.forward(plain.as_mut(), &pre_ids, &pre_pos, &[] as &[AdapterHandle]).expect("plain prefill");
    let _ = arc_model
        .forward(plain.as_mut(), &mk(&[t as f32]), &mk(&[prompt.len() as f32]), &[] as &[AdapterHandle])
        .expect("plain step");
    let plain_pos = plain.current_pos();

    // Spec arm: same prefill, then a verify forced to reject.
    let mut spec = wrapped.new_session();
    spec.set_sampling_greedy(true);
    let _ = wrapped.forward(spec.as_mut(), &pre_ids, &pre_pos, &[] as &[AdapterHandle]).expect("spec prefill");
    unsafe { std::env::set_var("GRIM_MTP_FORCE_REJECT", "1"); }
    let _ = wrapped
        .forward(spec.as_mut(), &mk(&[t as f32]), &mk(&[prompt.len() as f32]), &[] as &[AdapterHandle])
        .expect("spec reject step");
    unsafe { std::env::remove_var("GRIM_MTP_FORCE_REJECT"); }
    let spec_pos = spec.current_pos();
    let accepted = spec.last_accepted_tokens().saturating_sub(1);

    eprintln!(
        "[1pass-pos] plain_pos={plain_pos} spec_pos={spec_pos} accepted={accepted} \
         (expected spec == plain = {plain_pos})"
    );
    assert_eq!(accepted, 0, "the forced reject must accept nothing");
    assert_eq!(
        spec_pos, plain_pos,
        "after a rejected window the session must sit where plain decode would"
    );
}
