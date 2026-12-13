//! T4: the verify-window row must equal the plain M=1 decode row it replaces.
//!
//! The MTP gate is greedy equivalence: for the same state and tokens, row r of
//! an m-row forward (the verify window) must match the r-th sequential M=1
//! forward. A mismatch here is exactly the "divergence" class - the draft is
//! verified against rows the plain decode would never produce.
//!
//! Reported per (m, row): max|d|, bitwise equality, argmax, and the M=1 top-2
//! margin so a flip can be bucketed as near-tie or hard. The hard gate is the
//! one recorded in plans/mtp: ZERO flips where the margin exceeds 0.5.
//!
//! Run: GRIM_GPU_TEST=1 cargo test -p grim-models-transformer \
//!        --release --test mtp_greedy_equivalence_synth -- --nocapture

use grim_core::model::{AdapterHandle, CausalLm};
use grim_models_transformer::qwen35::Qwen35;
use grim_nn::WeightSource;

include!("common/qwen35_synth.rs");

/// Top-2 margin of a logits row (0 when the row is constant).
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
    if a.is_finite() && b.is_finite() {
        a - b
    } else {
        0.0
    }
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
fn verify_window_rows_match_sequential_decode_synth() {
    let Some((device, dev)) = gpu_device() else {
        eprintln!("skipping: GPU test gate off");
        return;
    };

    // Bound each session's KV arena: this test uses at most 8 positions, and
    // unbounded arenas accumulate across the per-arm sessions until the card
    // limit. Both arms see the same setting, so the comparison is unaffected.
    unsafe {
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

    let mut hard_flips = 0usize;
    let mut near_flips = 0usize;
    let mut total_rows = 0usize;
    let mut bitwise_rows = 0usize;
    let mut worst = 0.0f32;

    // One set per process: each arm's KV arena outlives its session, so a
    // multi-set sweep exhausts the card. KVQ_T4_SET selects the set.
    let only: u32 = std::env::var("KVQ_T4_SET").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    for set in only..only + 1u32 {
        let toks: Vec<u32> = (0..4u32).map(|i| (17 + i * 7 + set * 3) as u32).collect();
        for m in [2usize, 3, 4] {
            // Sequential M=1 arm.
            let mut s_seq = prefill_session(&model);
            let mut seq_rows = Vec::with_capacity(m);
            for (i, &tok) in toks.iter().take(m).enumerate() {
                let ids = dev_tensor(dev.as_ref(), &device, &[tok as f32]);
                let pos = dev_tensor(dev.as_ref(), &device, &[(prefill.len() + i) as f32]);
                seq_rows.push(
                    CausalLm::forward(&model, s_seq.as_mut(), &ids, &pos, &[] as &[AdapterHandle])
                        .expect("seq step")
                        .to_vec_f32()
                        .expect("seq readback"),
                );
            }

            // One m-row arm from the same state.
            let mut s_win = prefill_session(&model);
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
            // The verify window needs every row, not just the last one.
            s_win.set_full_output_logits(true);
            let win = CausalLm::forward(&model, s_win.as_mut(), &ids, &pos, &[] as &[AdapterHandle])
                .expect("window forward")
                .to_vec_f32()
                .expect("window readback");
            assert_eq!(win.len(), m * vocab, "window returns one row per token");

            for r in 0..m {
                let a = &seq_rows[r];
                let b = &win[r * vocab..(r + 1) * vocab];
                let d = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                worst = worst.max(d);
                let bw = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
                if bw {
                    bitwise_rows += 1;
                }
                total_rows += 1;
                let mg = margin(a);
                if argmax(a) != argmax(b) {
                    if mg > 0.5 {
                        hard_flips += 1;
                    } else {
                        near_flips += 1;
                    }
                    eprintln!(
                        "[row] set={set} m={m} row={r}: FLIP margin={mg:.3} max|d|={d:.3e} \
                         seq_argmax={} win_argmax={}",
                        argmax(a),
                        argmax(b)
                    );
                } else {
                    eprintln!(
                        "[row] set={set} m={m} row={r}: ok margin={mg:.3} max|d|={d:.3e} bitwise={bw}"
                    );
                }
            }
            // Each arm opens a fresh session with its own KV arena. Drop them
            // FIRST, then hand the pooled VRAM back, or the process climbs to
            // the card limit while the sessions are still alive.
            drop(s_seq);
            drop(s_win);
            dev.empty_cache();
        }
    }
    eprintln!(
        "[summary] rows={total_rows} bitwise={bitwise_rows} hard_flips(margin>0.5)={hard_flips} \
         near_flips={near_flips} worst|d|={worst:.3e}"
    );
    assert_eq!(hard_flips, 0, "a verify row flipped the argmax where the M=1 margin exceeds 0.5");
}
