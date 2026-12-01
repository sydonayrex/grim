//! D_m2: teacher-forced M=1 vs M=2 logits per position (grim only).
//!
//! For each prompt: prefill, generate a greedy M=1 reference sequence, and at
//! every position run the M=2 verify window `[t-1, t]` from a snapshot of the
//! same state. Row 1 of the window (the bonus row, predicting the token after
//! `t`) is compared against the M=1 logits at `t+1`. This is the losslessness
//! question without sampling or cross-arm alignment: same tokens, same state.
//!
//! Pass criteria (declared BEFORE running):
//!   - ZERO flips where the M=1 top-2 gap > 0.5.
//!   - Flip rate < 5% where the gap < 0.1.
//!   - Row 0 and row 1 reported separately.
//!   - Windows that follow a reject (row0 argmax != draft) are included.
//!
//! Run: GRIM_GPU_TEST=1 cargo test --release -p grim-models-transformer \
//!      --test d_m2_teacher_forced -- --ignored --nocapture

use grim_tensor::{Device, Tensor};

const N_TOKENS: usize = 48;

fn mk(vals: &[f32], len: usize) -> Tensor {
    grim_backend_cpu::cpu_tensor(vals.to_vec(), grim_tensor::Shape::new(vec![1, len]))
}

fn argmax(row: &[f32]) -> (usize, f32) {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in row.iter().enumerate() {
        if x > bv {
            bv = x;
            bi = i;
        }
    }
    (bi, bv)
}

fn gap(row: &[f32]) -> f32 {
    let mut a = f32::NEG_INFINITY;
    let mut b = f32::NEG_INFINITY;
    for &x in row {
        if x > a {
            b = a;
            a = x;
        } else if x > b {
            b = x;
        }
    }
    a - b
}

// Gap bucket: 0 = >0.5 (must be 0 flips), 1 = 0.1..=0.5, 2 = <0.1 (budget).
fn bkt(g: f32) -> usize {
    if g > 0.5 {
        0
    } else if g >= 0.1 {
        1
    } else {
        2
    }
}

/// Held-out prompts (TEXT, tokenized via the model tokenizer) — none used for
/// diagnosis. Written into the repo before running so they can't be picked
/// after seeing results. Selected with GRIM_D_M2_PROMPTS=heldout.
///
/// 1. repetitive (exercises the repeat-penalty path)
/// 2. long (>= 3000 tokens)
/// 3. code: multi-file refactor
/// 4. code: tool-call / JSON-schema output
/// 5. plain prose
fn heldout_prompts(tok: &grim_format::tokenizer::GgufTokenizer) -> Vec<Vec<u32>> {
    // 1. repetitive
    let repetitive = tok.encode(&"the the ".repeat(48));
    // 2. long: repeat a paragraph's ids until >= 3000 tokens
    let para = tok.encode(
        "The quick brown fox jumps over the lazy dog. \
         Distributed systems must reason about partial failure, \
         replication lag, and the difference between at-least-once \
         and exactly-once delivery. ",
    );
    let mut long = Vec::new();
    while long.len() < 3000 {
        long.extend_from_slice(&para);
    }
    // 3. code: multi-file refactor
    let code_refactor = tok.encode(
        "Refactor this Rust workspace: move the tensor trait from \
         crates/grim-tensor/src/lib.rs into a new module \
         crates/grim-tensor/src/backend.rs, update every `use` in \
         crates/grim-backend-rocm and crates/grim-backend-cpu, keep the \
         public re-export so downstream crates compile unchanged, and \
         add a unit test that asserts the trait object is still Send + Sync.",
    );
    // 4. code: tool-call / JSON-schema output
    let tool_call = tok.encode(
        "Call the tool `search_repositories` with arguments matching this \
         JSON schema: {\"query\": string, \"language\": enum [\"rust\", \
         \"python\", \"go\"], \"limit\": integer, \"include_forks\": \
         boolean}. Return only the JSON object, no prose, no markdown \
         fences. After the tool result, summarize the top three \
         repositories by star count in one sentence each.",
    );
    // 5. plain prose
    let prose = tok.encode(
        "Explain why the sky is blue to a curious twelve-year-old, in \
         three short paragraphs, using an analogy they can picture, and \
         end with one surprising fact about sunsets.",
    );
    let v = vec![repetitive, long, code_refactor, tool_call, prose];
    eprintln!(
        "[d_m2] held-out prompt token lens: {:?}",
        v.iter().map(|p| p.len()).collect::<Vec<_>>()
    );
    v
}

#[ignore = "needs the 27B + ROCm; run with GRIM_GPU_TEST=1"]
#[test]
fn d_m2_teacher_forced() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let model_path = std::env::var("GRIM_PROBE_MODEL").unwrap_or_else(|_| {
        "/drive/bigfast/grim/models/qwen38-27b/Qwen3.8-27B-Q4_K_M.gguf".to_string()
    });
    if !std::path::Path::new(&model_path).exists() {
        eprintln!("skipping: no model");
        return Ok(());
    }
    let model = grim_engine::model_loader::load_model_from_gguf(&model_path, Device::Rocm(0))
        .map_err(|e| format!("load: {e}"))?;
    let vocab = 248320usize;

    let prompts: Vec<Vec<u32>> = if std::env::var("GRIM_D_M2_PROMPTS").as_deref() == Ok("heldout") {
        let f = std::fs::File::open(&model_path).map_err(|e| format!("open gguf: {e}"))?;
        let gg = grim_format::gguf::read_gguf(std::io::BufReader::new(f))
            .map_err(|e| format!("read gguf: {e}"))?;
        let tok = grim_format::tokenizer::GgufTokenizer::from_metadata(&gg.metadata)
            .map_err(|e| format!("tokenizer: {e}"))?;
        heldout_prompts(&tok)
    } else {
        vec![
            vec![248045, 1156, 198, 814, 20139, 1204, 264, 94562, 4138, 303, 1330, 41228, 25, 248046, 198, 248045, 17313, 198, 248068, 198],
            vec![248045, 1156, 198, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 248046, 198], // repetitive
            vec![248045, 1156, 198, 814, 20139, 1204, 264, 94562, 4138, 303, 1330, 41228, 25, 248046, 198, 248045, 17313, 198, 248068, 198, 814, 20139, 1204, 264, 94562, 4138, 303, 1330, 41228, 25, 248046, 198], // longer
            vec![248045, 1156, 198, 4138, 303, 1330, 41228, 25, 248046, 198],
            vec![248045, 1156, 198, 814, 20139, 1204, 264, 94562, 4138, 303, 1330, 41228, 25, 248046, 198, 248045, 17313, 198, 248068, 198, 11, 11, 11, 11, 11, 248046, 198],
        ]
    };

    // Targeted per-layer residual dump for the bisect: GRIM_D_M2_DUMP_AT="pi:pos"
    // sets GRIM_LAYERS_DUMP_DIR only around the M=1 step and M=2 window at that
    // (prompt, position), so the per-layer residuals can be diffed. Test-only.
    let dump_target: Option<(usize, usize)> = std::env::var("GRIM_D_M2_DUMP_AT")
        .ok()
        .and_then(|s| {
            let mut it = s.split(':');
            Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
        });
    let dump_base = std::env::var("GRIM_D_M2_DUMP_BASE")
        .unwrap_or_else(|_| "/tmp/d_m2_bisect".to_string());

    let mut n = 0usize; // row0 positions
    let mut n1 = 0usize; // row1 positions (accepted prev)
    let mut n1_acc = 0usize; // row1 after an accept
    let mut n1_rej = 0usize; // row1 after a reject
    let mut excluded = 0usize; // row1 behind a rejected draft (discarded)
    let mut row0_flips = 0usize;
    let mut row1_flips = 0usize;
    // Flip tallies split by the M=1 top-2 gap bucket (criteria are gap-scoped).
    // Buckets: gt_0.5 (must be 0), 0.1..=0.5 (reported), lt_0.1 (budget <5%).
    let mut r0_bkt = [0usize; 3]; // [>0.5, 0.1..0.5, <0.1] flip counts
    let mut r1_bkt = [0usize; 3];
    let mut r0_nbkt = [0usize; 3]; // positions in each bucket
    let mut r1_nbkt = [0usize; 3];
    let mut prev_row1: Vec<f32> = Vec::new();
    let mut prev_accepted = true;
    let mut prev_after_reject = false;
    // Per-row diff samples for max/mean/median and the per-position curve.
    let mut row0_diffs: Vec<(usize, f32)> = Vec::new(); // (pos, max|Δ|)
    let mut row1_diffs: Vec<(usize, f32)> = Vec::new();
    let mut row0_all: Vec<f32> = Vec::new();
    let mut row1_all: Vec<f32> = Vec::new();

    for (pi, prompt) in prompts.iter().enumerate() {
        let mut sess = model.new_session();
        let pos: Vec<f32> = (0..prompt.len()).map(|i| i as f32).collect();
        let input = mk(&prompt.iter().map(|&v| v as f32).collect::<Vec<_>>(), prompt.len());
        let pos_t = mk(&pos, pos.len());
        let _ = model.forward(sess.as_mut(), &input, &pos_t, &[]).map_err(|e| format!("prefill: {e}"))?;
        prev_row1.clear();

        let mut toks: Vec<u32> = Vec::new();
        let mut m1_logits: Vec<Vec<f32>> = Vec::new();
        let mut cur_tok = 271u32;
        let mut cur_pos = prompt.len();

        for t in 0..N_TOKENS - 1 {
            // Two snapshots at position t (each restore consumes one).
            let snap_a = sess.snapshot_recurrent_state().map_err(|e| format!("snap_a: {e}"))?.ok_or("no snap_a")?;
            let snap_b = sess.snapshot_recurrent_state().map_err(|e| format!("snap_b: {e}"))?.ok_or("no snap_b")?;
            // M=1 step at t.
            let t_in = mk(&[cur_tok as f32], 1);
            let p_in = mk(&[cur_pos as f32], 1);
            let hit = dump_target == Some((pi, cur_pos));
            if hit {
                unsafe { std::env::set_var("GRIM_LAYERS_DUMP_DIR", format!("{dump_base}/m1")) };
            }
            let l1 = model.forward(sess.as_mut(), &t_in, &p_in, &[]).map_err(|e| format!("m1: {e}"))?;
            if hit {
                unsafe { std::env::remove_var("GRIM_LAYERS_DUMP_DIR") };
            }
            let v1 = l1.to_vec_f32().map_err(|e| format!("m1 read: {e}"))?;
            let row1 = v1[v1.len() - vocab..].to_vec();
            let (next_tok, _) = argmax(&row1);
            m1_logits.push(row1);
            toks.push(cur_tok);
            // M=2 window [cur_tok, next_tok] from position t.
            sess.restore_recurrent_state(snap_a).map_err(|e| format!("restore a: {e}"))?;
            let win = mk(&[cur_tok as f32, next_tok as f32], 2);
            let wp = mk(&[cur_pos as f32, (cur_pos + 1) as f32], 2);
            sess.set_full_output_logits(true);
            if hit {
                unsafe { std::env::set_var("GRIM_LAYERS_DUMP_DIR", format!("{dump_base}/v2")) };
            }
            let lw = model.forward(sess.as_mut(), &win, &wp, &[]).map_err(|e| format!("m2: {e}"))?;
            if hit {
                unsafe { std::env::remove_var("GRIM_LAYERS_DUMP_DIR") };
            }
            sess.set_full_output_logits(false);
            let vw = lw.to_vec_f32().map_err(|e| format!("m2 read: {e}"))?;
            let w_row0 = vw[vw.len() - 2 * vocab..vw.len() - vocab].to_vec();
            let w_row1 = vw[vw.len() - vocab..].to_vec();
            // Restore to t, then advance to t+1 for the next iteration.
            sess.restore_recurrent_state(snap_b).map_err(|e| format!("restore b: {e}"))?;
            let _ = model.forward(sess.as_mut(), &t_in, &p_in, &[]).map_err(|e| format!("m1 adv: {e}"))?;

            // row0 vs M1[t] (row0 = base, always kept).
            let (a0, _) = argmax(&w_row0);
            let (e0, _) = argmax(&m1_logits[t]);
            let g0 = gap(&m1_logits[t]);
            let b0 = bkt(g0);
            r0_nbkt[b0] += 1;
            if a0 != e0 {
                row0_flips += 1;
                r0_bkt[b0] += 1;
                let da0 = (w_row0[a0] - m1_logits[t][a0]).abs();
                let de0 = (w_row0[e0] - m1_logits[t][e0]).abs();
                eprintln!(
                    "[d_m2] ROW0 FLIP prompt={pi} pos={} gap={g0:.4} row0_tok={a0} m1_tok={e0} |d_row0|={da0:.4e} |d_m1|={de0:.4e}",
                    cur_pos
                );
            }
            let d0: f32 = w_row0.iter().zip(m1_logits[t].iter()).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
            n += 1;
            row0_diffs.push((cur_pos, d0));
            row0_all.push(d0);
            // accepted = row0 argmax == the draft (next_tok). A window behind a
            // rejected draft is DISCARDED in production, so its row1 is excluded.
            let accepted = a0 == next_tok as usize;
            let after_reject = !prev_accepted;

            cur_tok = next_tok as u32;
            cur_pos += 1;

            // Compare the PREVIOUS window's row1 vs THIS M1[t] (same position),
            // ONLY when the previous window was accepted (production keeps it).
            if t > 0 && prev_accepted {
                let (a1, _) = argmax(&prev_row1);
                let (e1, _) = argmax(&m1_logits[t]);
                let g1 = gap(&m1_logits[t]);
                let b1 = bkt(g1);
                r1_nbkt[b1] += 1;
                if a1 != e1 {
                    row1_flips += 1;
                    r1_bkt[b1] += 1;
                    let da1 = (prev_row1[a1] - m1_logits[t][a1]).abs();
                    let de1 = (prev_row1[e1] - m1_logits[t][e1]).abs();
                    eprintln!(
                        "[d_m2] ROW1 FLIP prompt={pi} pos={} gap={g1:.4} row1_tok={a1} m1_tok={e1} |d_row1|={da1:.4e} |d_m1|={de1:.4e} after_reject={prev_after_reject}",
                        cur_pos - 1
                    );
                    if g1 > 0.5 {
                        eprintln!(
                            "[d_m2] FLIP >0.5: row1 gap={g1:.4} after_reject={prev_after_reject} pos={}",
                            cur_pos - 1
                        );
                    }
                }
                let d1: f32 = prev_row1.iter().zip(m1_logits[t].iter()).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
                n1 += 1;
                row1_diffs.push((cur_pos - 1, d1));
                row1_all.push(d1);
                if prev_after_reject {
                    n1_rej += 1;
                } else {
                    n1_acc += 1;
                }
            } else if t > 0 {
                excluded += 1; // previous window rejected -> row1 discarded
            }
            prev_row1 = w_row1;
            prev_accepted = accepted;
            prev_after_reject = after_reject;
        }
    }

    let stat = |v: &[f32]| -> (f32, f32, f32) {
        if v.is_empty() { return (0.0, 0.0, 0.0); }
        let max = v.iter().cloned().fold(0.0f32, f32::max);
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let med = s[s.len() / 2];
        (max, mean, med)
    };
    let (r0max, r0mean, r0med) = stat(&row0_all);
    let (r1max, r1mean, r1med) = stat(&row1_all);
    eprintln!("[d_m2] ROW0 n={n} max={r0max:.4e} mean={r0mean:.4e} median={r0med:.4e} flips={row0_flips}");
    eprintln!("[d_m2] ROW1 n={n1} (after-accept={n1_acc}, after-reject={n1_rej}) excluded={excluded} max={r1max:.4e} mean={r1mean:.4e} median={r1med:.4e} flips={row1_flips}");
    // Gap-bucketed flips: [>0.5, 0.1..0.5, <0.1] as flips/positions.
    eprintln!("[d_m2] ROW0 buckets >0.5={}/{} 0.1-0.5={}/{} <0.1={}/{}", r0_bkt[0], r0_nbkt[0], r0_bkt[1], r0_nbkt[1], r0_bkt[2], r0_nbkt[2]);
    eprintln!("[d_m2] ROW1 buckets >0.5={}/{} 0.1-0.5={}/{} <0.1={}/{}", r1_bkt[0], r1_nbkt[0], r1_bkt[1], r1_nbkt[1], r1_bkt[2], r1_nbkt[2]);
    // Per-position max|Δlogit| curve (drift check): growing => accumulation.
    eprintln!("[d_m2] ROW0 curve (pos:max): {:?}", row0_diffs.iter().map(|(p, d)| (*p, (*d * 1000.0).round() / 1000.0)).collect::<Vec<_>>());
    eprintln!("[d_m2] ROW1 curve (pos:max): {:?}", row1_diffs.iter().map(|(p, d)| (*p, (*d * 1000.0).round() / 1000.0)).collect::<Vec<_>>());
    Ok(())
}