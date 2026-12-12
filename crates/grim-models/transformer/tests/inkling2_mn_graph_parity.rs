//! Inkling2Loop M=n verify decode-graph parity gate.
//!
//! The MTP verify path (`inkling2_run_mn_graph_step`) replays a captured
//! seq=N trunk graph and its logits decide which draft rows are accepted.
//! Until this file existed, NO gate compared that graph against eager math
//! (only the M=1 driver graph had one) — a wrong verify graph would silently
//! accept or reject the wrong rows.
//!
//! Method, mirroring `inkling2_decode_graph_parity.rs`: one session runs the
//! windows eagerly as the reference; a second session runs the graph step on
//! the same windows (first call captures, later calls replay). Each window is
//! compared on relative L2, absolute max, non-finite count and per-row argmax.
//! A shorter second window exercises the pad-to-captured-batch path.
//!
//! Real checkpoint, gated: GRIM_GPU_TEST=1 GRIM_INKLING2_GRAPH=1.

use grim_core::model::CausalLm;
use grim_models_transformer::inkling2_loop::Inkling2Loop;
use grim_models_transformer::Inkling2LoopConfig;
use grim_nn::WeightSource;
use grim_tensor::{Device, Shape, Tensor};

/// Load the PRODUCTION .grim (grouped expert banks). The safetensors load
/// routes the MoE through per-expert D2H router dispatch, which the capture
/// walk refuses ("not capture-safe; grouped banks required") — a graph gate
/// over the safetensors layout would test a path production never runs.
fn load_model(device: Device) -> std::result::Result<Inkling2Loop, Box<dyn std::error::Error>> {
    let model_dir = std::path::Path::new("/drive/bigfast/grim/models/Inkling2mini");
    let grim_path = model_dir.join("Inkling-2-Mini-GSQ-RCO.grim");
    let provider = grim_format::GrimProvider::open(grim_path.to_str().unwrap())?;
    let ws = WeightSource::root(&provider, device.clone());
    let raw = std::fs::read_to_string(model_dir.join("config.json"))?;
    let v: serde_json::Value = serde_json::from_str(&raw)?;
    let cfg = Inkling2LoopConfig::from_hf(&v);
    Ok(Inkling2Loop::load(device, &ws, cfg)?)
}

fn ids_tensor(ids: &[u32]) -> Tensor {
    grim_backend_cpu::cpu_tensor(
        ids.iter().map(|&i| i as f32).collect(),
        Shape::new(vec![ids.len()]),
    )
}

fn pos_tensor(start: usize, n: usize) -> Tensor {
    grim_backend_cpu::cpu_tensor(
        (start..start + n).map(|i| i as f32).collect(),
        Shape::new(vec![n]),
    )
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn rel_diff(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return f64::INFINITY;
    }
    let na: f64 = a.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
    let d: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| ((*x as f64) - (*y as f64)) * ((*x as f64) - (*y as f64)))
        .sum::<f64>()
        .sqrt();
    d / (na.max(nb) + 1e-9)
}

/// Keep only the first row of a `[rows, vocab]` logits tensor.
fn first_row(t: &Tensor, vocab: usize) -> Tensor {
    let v = t.to_vec_f32().expect("first_row read");
    grim_backend_cpu::cpu_tensor(v[..vocab].to_vec(), Shape::new(vec![1, vocab]))
}

/// Keep only the last row of a `[rows, vocab]` logits tensor.
fn last_row(t: &Tensor, vocab: usize) -> Tensor {
    let v = t.to_vec_f32().expect("last_row read");
    let rows = (v.len() / vocab.max(1)).max(1);
    grim_backend_cpu::cpu_tensor(
        v[(rows - 1) * vocab..].to_vec(),
        Shape::new(vec![1, vocab]),
    )
}

/// Compare graph logits against the eager reference.
/// FAIL-LOUD: non-finite counts as failure directly (f32::max folds NaN to 0),
/// and the argmax check prints the top-2 margin so a near-tie flip is
/// classified rather than hidden.
fn check_window(
    tag: &str,
    got: &Tensor,
    want: &[f32],
    vocab: usize,
) -> std::result::Result<(), String> {
    let g = got.to_vec_f32().map_err(|e| format!("{tag}: graph read: {e}"))?;
    let w: Vec<f32> = want.to_vec();
    let rows = w.len() / vocab.max(1);
    if g.len() != w.len() {
        return Err(format!("{tag}: len mismatch graph {} vs eager {}", g.len(), w.len()));
    }
    let bad = g.iter().filter(|v| !v.is_finite()).count()
        + w.iter().filter(|v| !v.is_finite()).count();
    let max_abs = g
        .iter()
        .zip(&w)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let rel = rel_diff(&g, &w);
    let mut argmax_bad = 0usize;
    let mut worst_margin = f32::INFINITY;
    for r in 0..rows {
        let gr = &g[r * vocab..(r + 1) * vocab];
        let wr = &w[r * vocab..(r + 1) * vocab];
        let (ga, wa) = (argmax(gr), argmax(wr));
        if ga != wa {
            argmax_bad += 1;
            // top-2 margin of the eager row: is this a near-tie or a real flip?
            let mut s: Vec<f32> = wr.to_vec();
            s.sort_by(|a, b| b.total_cmp(a));
            let margin = s.first().copied().unwrap_or(0.0) - s.get(1).copied().unwrap_or(0.0);
            worst_margin = worst_margin.min(margin);
            eprintln!("[mn-gate] {tag} row {r}: ARGMAX FLIP graph={ga} eager={wa} eager margin={margin:.4}");
        }
    }
    eprintln!(
        "[mn-gate] {tag}: rows={rows} rel={rel:.3e} max_abs={max_abs:.4} nonfinite={bad} argmax_bad={argmax_bad}"
    );
    if bad > 0 {
        return Err(format!("{tag}: {bad} non-finite values"));
    }
    if rel > 5e-2 {
        return Err(format!("{tag}: rel L2 {rel:.3e} exceeds 5e-2"));
    }
    if argmax_bad > 0 {
        return Err(format!(
            "{tag}: {argmax_bad} row argmax flips (worst eager top-2 margin {worst_margin:.4})"
        ));
    }
    Ok(())
}

#[test]
#[ignore]
fn inkling2_mn_graph_matches_eager_verify() -> std::result::Result<(), Box<dyn std::error::Error>> {
    if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1")
        || std::env::var("GRIM_INKLING2_GRAPH").as_deref() != Ok("1")
    {
        eprintln!("[skipped: set GRIM_GPU_TEST=1 GRIM_INKLING2_GRAPH=1]");
        return Ok(());
    }
    // Default f32 arena (capture requires it when the arena moves), but let a
    // caller override to bisect which attention path carries a defect.
    if std::env::var("GRIM_KV_ARENA").is_err() {
        unsafe { std::env::set_var("GRIM_KV_ARENA", "f32") };
    }
    unsafe { std::env::set_var("GRIM_KV_CACHE_LEN", "512") };
    unsafe { std::env::set_var("GRIM_INKLING2_CAPTURE_PLACEMENT", "1") };
    let device = Device::Rocm(0);
    let model = load_model(device.clone())?;
    let vocab = model.cfg.unpadded_vocab_size;

    let prompt: Vec<u32> = vec![
        371, 151451, 149879, 151194, 149884, 149917, 151451, 149879, 151194, 149884, 149917,
        151451, 149879, 151194, 149884, 149917, 151451, 149879, 151194, 149884,
    ];
    // Window 1: full captured batch (4 rows). Window 2: shorter (2 rows) at a
    // later position -> exercises the pad-to-captured-batch replay path.
    let w1: Vec<u32> = vec![152717, 149917, 371, 151451];
    let w2: Vec<u32> = vec![149879, 149884];
    let p1 = prompt.len();
    let p2 = p1 + w1.len();

    // --- Eager reference session ---
    // CausalLm::forward returns only the LAST row's logits for a multi-row
    // input, so feed the rows one at a time: row i of the graph must equal the
    // eager forward at position p+i after rows 0..i were appended.
    let mut sess_b = CausalLm::new_session(&model);
    let _ = CausalLm::forward(&model, &mut *sess_b, &ids_tensor(&prompt), &pos_tensor(0, prompt.len()), &[])
        .expect("B prefill");
    // Reference = the eager MULTI-ROW forward of the same window, whose LAST
    // row is the identical computation the graph captures (the eager forward
    // returns only that row). Comparing whole windows against a per-row chain
    // mixes kernel shapes, so the strict check is last-row vs last-row.
    let eager1_multi = CausalLm::forward(&model, &mut *sess_b, &ids_tensor(&w1), &pos_tensor(p1, w1.len()), &[])
        .expect("B window 1 multi")
        .to_vec_f32()
        .expect("B w1 multi logits");
    let eager2_multi = CausalLm::forward(&model, &mut *sess_b, &ids_tensor(&w2), &pos_tensor(p2, w2.len()), &[])
        .expect("B window 2 multi")
        .to_vec_f32()
        .expect("B w2 multi logits");
    drop(sess_b);
    // Row-0 discriminator on its own session: graph row 0 is the anchor, a
    // plain single-row position with no draft rows in its causal past. If row
    // 0 already diverges, the defect is in the base path or the scalar
    // bookkeeping; if only later rows diverge, it is the multi-row mask.
    let mut sess_r = CausalLm::new_session(&model);
    let _ = CausalLm::forward(&model, &mut *sess_r, &ids_tensor(&prompt), &pos_tensor(0, prompt.len()), &[])
        .expect("R prefill");
    let eager_row0 = CausalLm::forward(&model, &mut *sess_r, &ids_tensor(&w1[..1]), &pos_tensor(p1, 1), &[])
        .expect("R row0")
        .to_vec_f32()
        .expect("R row0 logits");
    drop(sess_r);

    // --- Graph session: prefill, then capture+replay the same windows ---
    let mut sess_a = CausalLm::new_session(&model);
    let _ = CausalLm::forward(&model, &mut *sess_a, &ids_tensor(&prompt), &pos_tensor(0, prompt.len()), &[])
        .expect("A prefill");
    let mut slot: Option<Box<dyn std::any::Any + Send>> = None;

    sess_a.set_pos(p1);
    let g1 = model
        .inkling2_run_mn_graph_step(&mut *sess_a, &mut slot, &w1, p1 as u32)
        .map_err(|e| format!("graph window 1 (capture): {e}"))?;
    check_window("w1 row 0 (anchor)", &first_row(&g1, vocab), &eager_row0, vocab)?;
    check_window("w1 (captured batch, last row)", &last_row(&g1, vocab), &eager1_multi, vocab)?;

    sess_a.set_pos(p2);
    let g2 = model
        .inkling2_run_mn_graph_step(&mut *sess_a, &mut slot, &w2, p2 as u32)
        .map_err(|e| format!("graph window 2 (padded replay): {e}"))?;
    check_window("w2 (padded replay, last row)", &last_row(&g2, vocab), &eager2_multi, vocab)?;

    eprintln!("[mn-gate] PASS: verify graph matches eager on 2 windows (capture + padded replay)");
    Ok(())
}

/// seq=1 discriminator: is the M=n machinery exact when the window is a
/// single row? The M=1 driver graph has a green parity gate, so a RED result
/// here isolates the M=n attach/scalar path from intra-block handling.
#[test]
#[ignore]
fn inkling2_mn_graph_seq1_matches_eager() -> std::result::Result<(), Box<dyn std::error::Error>> {
    if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1")
        || std::env::var("GRIM_INKLING2_GRAPH").as_deref() != Ok("1")
    {
        eprintln!("[skipped: set GRIM_GPU_TEST=1 GRIM_INKLING2_GRAPH=1]");
        return Ok(());
    }
    // Default f32 arena (capture requires it when the arena moves), but let a
    // caller override to bisect which attention path carries a defect.
    if std::env::var("GRIM_KV_ARENA").is_err() {
        unsafe { std::env::set_var("GRIM_KV_ARENA", "f32") };
    }
    unsafe { std::env::set_var("GRIM_KV_CACHE_LEN", "512") };
    unsafe { std::env::set_var("GRIM_INKLING2_CAPTURE_PLACEMENT", "1") };
    let device = Device::Rocm(0);
    let model = load_model(device.clone())?;
    let vocab = model.cfg.unpadded_vocab_size;
    let prompt: Vec<u32> = vec![
        371, 151451, 149879, 151194, 149884, 149917, 151451, 149879, 151194, 149884, 149917,
        151451, 149879, 151194, 149884, 149917, 151451, 149879, 151194, 149884,
    ];
    let tok = 152717u32;
    let p1 = prompt.len();

    let mut sess_b = CausalLm::new_session(&model);
    let _ = CausalLm::forward(&model, &mut *sess_b, &ids_tensor(&prompt), &pos_tensor(0, prompt.len()), &[])
        .expect("B prefill");
    let eager = CausalLm::forward(&model, &mut *sess_b, &ids_tensor(&[tok]), &pos_tensor(p1, 1), &[])
        .expect("B seq1")
        .to_vec_f32()
        .expect("B seq1 logits");
    drop(sess_b);

    let mut sess_a = CausalLm::new_session(&model);
    let _ = CausalLm::forward(&model, &mut *sess_a, &ids_tensor(&prompt), &pos_tensor(0, prompt.len()), &[])
        .expect("A prefill");
    let mut slot: Option<Box<dyn std::any::Any + Send>> = None;
    sess_a.set_pos(p1);
    let g = model
        .inkling2_run_mn_graph_step(&mut *sess_a, &mut slot, &[tok], p1 as u32)
        .map_err(|e| format!("seq1 graph: {e}"))?;
    check_window("seq1 (captured batch 1)", &first_row(&g, vocab), &eager, vocab)?;
    eprintln!("[mn-gate] PASS: seq=1 M=n machinery matches eager");
    Ok(())
}

/// seq=2 discriminator: batch 1 is bit-exact and batch 4 is ~21% off, so the
/// smallest failing width decides the class:
/// - seq=2 red at row 0 -> the defect is in intra-block handling itself
///   (any second row poisons the anchor);
/// - seq=2 green -> the defect appears at wider tiles (4/8 rows), pointing
///   at a tile-width-dependent kernel.
#[test]
#[ignore]
fn inkling2_mn_graph_seq2_matches_eager() -> std::result::Result<(), Box<dyn std::error::Error>> {
    if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1")
        || std::env::var("GRIM_INKLING2_GRAPH").as_deref() != Ok("1")
    {
        eprintln!("[skipped: set GRIM_GPU_TEST=1 GRIM_INKLING2_GRAPH=1]");
        return Ok(());
    }
    // Default f32 arena (capture requires it when the arena moves), but let a
    // caller override to bisect which attention path carries a defect.
    if std::env::var("GRIM_KV_ARENA").is_err() {
        unsafe { std::env::set_var("GRIM_KV_ARENA", "f32") };
    }
    unsafe { std::env::set_var("GRIM_KV_CACHE_LEN", "512") };
    unsafe { std::env::set_var("GRIM_INKLING2_CAPTURE_PLACEMENT", "1") };
    let device = Device::Rocm(0);
    let model = load_model(device.clone())?;
    let vocab = model.cfg.unpadded_vocab_size;
    let prompt: Vec<u32> = vec![
        371, 151451, 149879, 151194, 149884, 149917, 151451, 149879, 151194, 149884, 149917,
        151451, 149879, 151194, 149884, 149917, 151451, 149879, 151194, 149884,
    ];
    // Mask-leak probe: MN_OUTLIER=1 replaces the SECOND row with a token whose
    // K/V is far from the first's. Row 0's outputs must not move if the anchor
    // masks block rows correctly; a large move means the anchor attends row 1.
    let anchor: u32 = std::env::var("MN_ANCHOR")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(152717);
    let w: Vec<u32> = if std::env::var("MN_OUTLIER").as_deref() == Ok("1") {
        vec![anchor, 13]
    } else {
        vec![anchor, 149917]
    };
    let p1 = prompt.len();

    // Eager references: multi-row last row, and row 0 as a standalone m=1 call.
    let mut sess_b = CausalLm::new_session(&model);
    let _ = CausalLm::forward(&model, &mut *sess_b, &ids_tensor(&prompt), &pos_tensor(0, prompt.len()), &[])
        .expect("B prefill");
    let eager_last = CausalLm::forward(&model, &mut *sess_b, &ids_tensor(&w), &pos_tensor(p1, w.len()), &[])
        .expect("B multi")
        .to_vec_f32()
        .expect("B multi logits");
    drop(sess_b);
    let mut sess_r = CausalLm::new_session(&model);
    let _ = CausalLm::forward(&model, &mut *sess_r, &ids_tensor(&prompt), &pos_tensor(0, prompt.len()), &[])
        .expect("R prefill");
    let eager_row0 = CausalLm::forward(&model, &mut *sess_r, &ids_tensor(&w[..1]), &pos_tensor(p1, 1), &[])
        .expect("R row0")
        .to_vec_f32()
        .expect("R row0 logits");
    drop(sess_r);

    // Probe runs (arena-row dumps) only need the eager references.
    if std::env::var("MN_EAGER_ONLY").as_deref() == Ok("1") {
        eprintln!("[mn-gate] MN_EAGER_ONLY=1: skipping the graph phase");
        return Ok(());
    }

    let mut sess_a = CausalLm::new_session(&model);
    let _ = CausalLm::forward(&model, &mut *sess_a, &ids_tensor(&prompt), &pos_tensor(0, prompt.len()), &[])
        .expect("A prefill");
    let mut slot: Option<Box<dyn std::any::Any + Send>> = None;
    sess_a.set_pos(p1);
    let g = model
        .inkling2_run_mn_graph_step(&mut *sess_a, &mut slot, &w, p1 as u32)
        .map_err(|e| format!("seq2 graph: {e}"))?;
    let rows = g.to_vec_f32()?;
    let g_row0 = grim_backend_cpu::cpu_tensor(
        rows[..vocab].to_vec(),
        Shape::new(vec![1, vocab]),
    );
    // Last row FIRST: it attends the whole block anyway, so it isolates
    // "graph math is right" from "anchor sees rows it should not".
    check_window("seq2 last row", &last_row(&g, vocab), &eager_last, vocab)?;
    check_window("seq2 row0 (anchor)", &g_row0, &eager_row0, vocab)?;
    eprintln!("[mn-gate] PASS: seq=2 matches eager on both rows");
    Ok(())
}

/// Real-shape LM-head window test: the graph tail unembeds `m=seq` rows while
/// the single-row reference is `m=1`. This loads ONLY the production unembed
/// weight from the .grim (3-bit, [201024, 2304]) and checks whether row 0 of an
/// m=4 call is bitwise equal to a standalone m=1 call - the exact question the
/// synthetic n=256 gate cannot answer.
#[test]
#[ignore]
fn inkling2_head_real_shape_row0_bitwise() -> std::result::Result<(), Box<dyn std::error::Error>> {
    if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1") {
        eprintln!("[skipped: set GRIM_GPU_TEST=1]");
        return Ok(());
    }
    use grim_tensor::{CoreTensorOps, QuantFormat, QuantOps};
    let device = Device::Rocm(0);
    let provider =
        grim_format::GrimProvider::open("/drive/bigfast/grim/models/Inkling2mini/Inkling-2-Mini-GSQ-RCO.grim")?;
    let ws = WeightSource::root(&provider, device.clone());
    let w = ws.get([201024usize, 2304usize], "model.llm.unembed.weight")?;
    let n = 201024usize;
    let k = 2304usize;
    let dev = grim_backend_rocm::RocmDevice::shared(0);
    let mut seed = 0x4EADu64;
    let rnd = |s: &mut u64| {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let row0: Vec<f32> = (0..k).map(|_| rnd(&mut seed)).collect();
    let rows4: Vec<f32> = (0..4 * k).map(|_| rnd(&mut seed)).collect();
    let run = |x: &[f32], m: usize| -> Vec<f32> {
        let a = CoreTensorOps::from_cpu(&dev, x, &Shape::new(vec![m, k]), grim_tensor::DType::F32)
            .expect("act upload");
        let (o, h) = dev
            .quantized_matmul(a.as_ref(), w.storage().as_ref(), &[], QuantFormat::Q3K, &Shape::new(vec![m, n]))
            .expect("head matmul");
        h.synchronize().expect("sync");
        o.to_cpu_vec_f32().expect("d2h")
    };
    let single = run(&row0, 1);
    let multi = run(&rows4, 4);
    let md = single.iter().zip(&multi[..n]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let bad = single.iter().zip(&multi[..n]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    eprintln!("[head-real] m=4 row0 vs m=1: max|d| = {md:.3e}, non-bitwise elems = {bad}/{n}");
    assert!(bad == 0, "real-shape head row0 is NOT bitwise ({bad} elems, max {md})");
    Ok(())
}
