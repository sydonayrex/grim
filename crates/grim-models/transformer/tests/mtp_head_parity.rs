//! T5: LM head parity between a verify window and plain M=1 decode.
//!
//! `rowwise_op_enabled("head", seq_len)` is hard-gated to `seq_len == 2`
//! (qwen35.rs:6254), so the rowwise head only exists at m=2; at m=3 the batched
//! head runs and the source documents a ~4e-3 per-logit difference, "enough to
//! flip a greedy argmax on a near-tie". This gate measures both:
//!   m=2 (rowwise head): row r logits vs the r-th M=1 forward
//!   m=3 (batched head): same comparison, expected to be bounded, not bitwise
//! and reports bitwise equality, max|d| and argmax flips with the M=1 top-2
//! margin. Assertion: max|d| <= 1e-2 (the documented model-logit bound) and
//! zero flips where the margin exceeds 0.5.
//!
//! Run: GRIM_GPU_TEST=1 cargo test -p grim-models-transformer \
//!        --release --test mtp_head_parity -- --nocapture

use grim_core::model::{AdapterHandle, CausalLm};
use grim_models_transformer::qwen35::Qwen35;
use grim_nn::WeightSource;

include!("common/qwen35_synth.rs");

fn margin(row: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &v in row {
        if v > a {
            b = a;
            a = v;
        } else if v > b {
            b = v;
        }
    }
    if a.is_finite() && b.is_finite() { a - b } else { 0.0 }
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

#[test]
fn head_rows_match_single_row_decode() {
    let Some((device, dev)) = gpu_device() else {
        eprintln!("skipping: GPU test gate off");
        return;
    };
    // The master switch enables the rowwise head (and the other rowwise ops)
    // for seq_len == 2 only.
    unsafe {
        std::env::set_var("GRIM_KDA_STEP_WINDOW", "1");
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

    let prefill: [u32; 4] = [3, 7, 11, 5];
    let mut s = model.new_session();
    for (p, &tok) in prefill.iter().enumerate() {
        let ids = dev_tensor(dev.as_ref(), &device, &[tok as f32]);
        let pos = dev_tensor(dev.as_ref(), &device, &[p as f32]);
        let _ = CausalLm::forward(&model, s.as_mut(), &ids, &pos, &[] as &[AdapterHandle])
            .expect("prefill");
    }

    // Sequential M=1 rows (the sampler path).
    let toks: [u32; 3] = [17, 24, 31];
    let mut seq_rows = Vec::new();
    for (i, &tok) in toks.iter().enumerate() {
        let ids = dev_tensor(dev.as_ref(), &device, &[tok as f32]);
        let pos = dev_tensor(dev.as_ref(), &device, &[(prefill.len() + i) as f32]);
        seq_rows.push(
            CausalLm::forward(&model, s.as_mut(), &ids, &pos, &[] as &[AdapterHandle])
                .expect("seq step")
                .to_vec_f32()
                .expect("seq readback"),
        );
    }

    for m in [2usize, 3] {
        // Replay the same prefix into a fresh session, then one m-row window.
        let mut w = model.new_session();
        for (p, &tok) in prefill.iter().enumerate() {
            let ids = dev_tensor(dev.as_ref(), &device, &[tok as f32]);
            let pos = dev_tensor(dev.as_ref(), &device, &[p as f32]);
            let _ = CausalLm::forward(&model, w.as_mut(), &ids, &pos, &[] as &[AdapterHandle])
                .expect("prefill");
        }
        let ids = dev_tensor(
            dev.as_ref(),
            &device,
            &toks.iter().take(m).map(|&t| t as f32).collect::<Vec<_>>(),
        );
        let pos = dev_tensor(
            dev.as_ref(),
            &device,
            &(0..m).map(|i| (prefill.len() + i) as f32).collect::<Vec<_>>(),
        );
        w.set_full_output_logits(true);
        let win = CausalLm::forward(&model, w.as_mut(), &ids, &pos, &[] as &[AdapterHandle])
            .expect("window")
            .to_vec_f32()
            .expect("window readback");
        assert_eq!(win.len(), m * vocab);

        let rowwise = m == 2; // the only m the rowwise head exists at
        for r in 0..m {
            let a = &seq_rows[r];
            let b = &win[r * vocab..(r + 1) * vocab];
            let d = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let bw = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            let mg = margin(a);
            let flip = argmax(a) != argmax(b);
            eprintln!(
                "[head] m={m} (rowwise={rowwise}) row={r}: bitwise={bw} max|d|={d:.3e} \
                 margin={mg:.3} flip={flip}"
            );
            assert!(d <= 1e-2, "m={m} row={r}: head max|d| {d:.3e} exceeds the documented 1e-2 bound");
            assert!(!(flip && mg > 0.5), "m={m} row={r}: argmax flipped at margin {mg:.3}");
        }
    }
}
