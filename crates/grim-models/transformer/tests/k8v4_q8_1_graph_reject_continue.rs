//! T6: after a REJECTED verify window, continuing decode must be bitwise the
//! same as if the draft had never been seen - for the K8V4 and Q8_1 KV formats.
//!
//! Both arms go through the SAME decode-graph path (batch=2 window then
//! batch=1 steps), so the comparison is graph-vs-graph and a difference is a
//! state/rollback error, not kernel reduction order.
//!
//!   control: prefill, batch=1 step(t1), batch=1 step(t2)
//!   spec:    prefill, batch=2 step([t1, bogus]), rollback to accepted=1,
//!            batch=1 step(t2)
//!   assert:  spec t2 output is bitwise equal to control t2 output.
//!
//! One KV format per process (the arena format is process-global):
//!   GRIM_GPU_TEST=1 KVQ_FMT=k8v4 cargo test -p grim-models-transformer \
//!     --release --test k8v4_q8_1_graph_reject_continue -- --nocapture
//!   then again with KVQ_FMT=q8_1.

use grim_core::model::{AdapterHandle, CausalLm};
use grim_models_transformer::qwen35::Qwen35;
use grim_nn::WeightSource;

include!("common/qwen35_synth.rs");

#[test]
fn reject_then_continue_is_bitwise() {
    let Some((device, dev)) = gpu_device() else {
        eprintln!("skipping: GPU test gate off");
        return;
    };
    let fmt = std::env::var("KVQ_FMT").unwrap_or_else(|_| "k8v4".to_string());
    unsafe {
        std::env::set_var("GRIM_KV_ARENA", &fmt);
        std::env::set_var("GRIM_DECODE_GRAPH_M2", "1");
        std::env::set_var("GRIM_KV_CACHE_LEN", "1024");
    }

    let provider = synth_weights_hybrid(4, 2);
    let ws = WeightSource::root(&provider, device.clone());
    let mut cfg = tiny_cfg();
    cfg.num_layers = 4;
    cfg.full_attention_interval = 2;
    cfg.max_seq_len = 512;
    let vocab = cfg.vocab_size;
    let model = Qwen35::load(device.clone(), &ws, cfg).expect("load tiny hybrid qwen35");

    let prefill: [u32; 3] = [3, 7, 11];
    let (t1, bogus, t2) = (17u32, 23u32, 29u32);

    let prefill_session = |model: &Qwen35| {
        let mut s = model.new_session();
        for (p, &tok) in prefill.iter().enumerate() {
            let ids = dev_tensor(dev.as_ref(), &device, &[tok as f32]);
            let pos = dev_tensor(dev.as_ref(), &device, &[p as f32]);
            let _ = CausalLm::forward(model, s.as_mut(), &ids, &pos, &[] as &[AdapterHandle])
                .expect("prefill");
        }
        s
    };
    let base = prefill.len() as u32;

    // Control: two plain batch=1 graph steps.
    let mut ctrl_sess = prefill_session(&model);
    let mut ctrl_slot = None;
    let step1 = |model: &Qwen35, slot: &mut Option<Box<dyn std::any::Any + Send>>, s: &mut dyn grim_core::session::SessionT, tok: u32, pos: u32| {
        model
            .run_m2_graph_step(slot, s, &[tok], pos)
            .expect("graph step")
            .expect("Some(tensor)")
            .to_vec_f32()
            .expect("readback")
    };
    let ctrl_t1 = step1(&model, &mut ctrl_slot, ctrl_sess.as_mut(), t1, base);
    assert_eq!(ctrl_t1.len(), vocab);
    let ctrl_t2 = step1(&model, &mut ctrl_slot, ctrl_sess.as_mut(), t2, base + 1);

    // Spec: batch=2 window [t1, bogus], roll back to the accepted prefix (1),
    // then the same t2 step.
    let mut spec_sess = prefill_session(&model);
    let mut spec_slot = None;
    let win = model
        .run_m2_graph_step(&mut spec_slot, spec_sess.as_mut(), &[t1, bogus], base)
        .expect("window step")
        .expect("Some(tensor)")
        .to_vec_f32()
        .expect("window readback");
    assert_eq!(win.len(), 2 * vocab);
    model
        .rollback_graph_to_accepted(&mut spec_slot, base + 1, 1)
        .expect("rollback to accepted");
    // Contract X1: on a live graph slot the checked variant must report that
    // state WAS restored (the unchecked call above already did the restore;
    // this pins the bool a speculative caller branches on). Mutation: return
    // `Ok(false)`/`Ok(true)` unconditionally from the checked variant and this
    // assert (or the empty-slot test) goes red.
    let restored = model
        .rollback_graph_to_accepted_checked(&mut spec_slot, base + 1, 1)
        .expect("checked rollback to accepted");
    assert!(restored, "a captured graph slot must report true");
    let spec_t2 = step1(&model, &mut spec_slot, spec_sess.as_mut(), t2, base + 1);

    let d = ctrl_t2
        .iter()
        .zip(&spec_t2)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let bitwise = ctrl_t2.iter().zip(&spec_t2).all(|(a, b)| a.to_bits() == b.to_bits());
    let argmax = |v: &[f32]| {
        let mut best = 0usize;
        for (i, &x) in v.iter().enumerate() {
            if x > v[best] {
                best = i;
            }
        }
        best
    };
    eprintln!(
        "[reject-continue] fmt={fmt} t2: bitwise={bitwise} max|d|={d:.3e} argmax ctrl={} spec={}",
        argmax(&ctrl_t2),
        argmax(&spec_t2)
    );
    assert_eq!(
        argmax(&ctrl_t2),
        argmax(&spec_t2),
        "fmt={fmt}: a rejected window changed the next token"
    );
    assert!(
        bitwise,
        "fmt={fmt}: continuing after a reject is not bitwise (max|d| {d:.3e})"
    );
}
