//! A4 gate: the Inkling MTP verify guard serves a multi-row window one row at
//! a time while multi-row is refused, and every row equals the 1-row decode
//! chain. The multi-row path is not bitwise decode-equivalent (m-dependent
//! GEMM arms seed ulp differences the model amplifies to O(1e-1)), so this is
//! the production-correctness gate for the verify fallback.
//!
//! Real checkpoint, gated: GRIM_GPU_TEST=1. Asserts instead of skipping: a
//! vacuous green is the failure mode this gate exists to avoid.

use std::sync::Arc;

use grim_core::model::CausalLm;
use grim_models_transformer::decode_graph::inkling2_multi_row_verify_refused;
use grim_models_transformer::inkling2_loop::Inkling2Loop;
use grim_models_transformer::Inkling2LoopConfig;
use grim_nn::WeightSource;
use grim_speculative::native_mtp::NativeMtp;
use grim_speculative::Inkling2MtpGraphAdapter;
use grim_tensor::{Device, Shape, Tensor};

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
    grim_backend_cpu::cpu_tensor(ids.iter().map(|&i| i as f32).collect(), Shape::new(vec![ids.len()]))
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

#[test]
#[ignore]
fn guarded_verify_window_matches_chain() -> std::result::Result<(), Box<dyn std::error::Error>> {
    assert_eq!(
        std::env::var("GRIM_GPU_TEST").as_deref(),
        Ok("1"),
        "set GRIM_GPU_TEST=1 to run this GPU gate"
    );
    if std::env::var("GRIM_KV_ARENA").is_err() {
        unsafe { std::env::set_var("GRIM_KV_ARENA", "f32") };
    }
    unsafe { std::env::set_var("GRIM_KV_CACHE_LEN", "512") };
    // The guard is the default path; the gate asserts that, not an env flip.
    assert!(
        inkling2_multi_row_verify_refused(),
        "the guard gate must run in the refused (default) state"
    );
    let device = Device::Rocm(0);
    let model = load_model(device.clone())?;
    let vocab = model.cfg.unpadded_vocab_size;
    let model = Arc::new(model);
    let adapter = Inkling2MtpGraphAdapter::new(model.clone());

    let prompt: Vec<u32> = vec![
        371, 151451, 149879, 151194, 149884, 149917, 151451, 149879, 151194, 149884, 149917,
        151451, 149879, 151194, 149884, 149917, 151451, 149879, 151194, 149884,
    ];
    let w2: Vec<u32> = vec![152717, 149917];
    let p1 = prompt.len();

    // Chain reference: one plain 1-row forward per row in its own session.
    let mut s_ref = model.new_session();
    let m: &Inkling2Loop = &model;
    let _ = CausalLm::forward(m, &mut *s_ref, &ids_tensor(&prompt), &pos_tensor(0, prompt.len()), &[])
        .expect("ref prefill");
    let mut chain_rows: Vec<Vec<f32>> = Vec::new();
    for r in 0..w2.len() {
        let t = CausalLm::forward(m, &mut *s_ref, &ids_tensor(&w2[r..=r]), &pos_tensor(p1 + r, 1), &[])
            .expect("ref row")
            .to_vec_f32()
            .expect("ref logits");
        chain_rows.push(t);
    }
    drop(s_ref);

    // Guarded arm: the adapter's verify window in a fresh session.
    let mut sess = model.new_session();
    let _ = CausalLm::forward(m, &mut *sess, &ids_tensor(&prompt), &pos_tensor(0, prompt.len()), &[])
        .expect("guard prefill");
    let mut slot: Option<Box<dyn std::any::Any + Send>> = None;
    let t = adapter
        .forward_m2_graph(&mut slot, &mut *sess, &w2, p1 as u32)
        .map_err(|e| format!("guarded verify: {e}"))?
        .ok_or("guarded verify returned None")?;
    let rows = t.to_vec_f32()?;
    assert_eq!(
        rows.len(),
        w2.len() * vocab,
        "guarded verify must return every row of the window"
    );

    let mut worst = 0.0f64;
    for r in 0..w2.len() {
        let got = &rows[r * vocab..(r + 1) * vocab];
        let want = &chain_rows[r][..vocab];
        let nf = got.iter().filter(|v| !v.is_finite()).count();
        assert_eq!(nf, 0, "row {r}: {nf} non-finite logits");
        let rel = rel_diff(got, want);
        let (ga, wa) = (argmax(got), argmax(want));
        eprintln!("[guard-gate] row {r}: rel={rel:.3e} argmax guarded={ga} chain={wa}");
        assert_eq!(ga, wa, "row {r}: argmax flip");
        assert!(rel <= 5e-2, "row {r}: rel {rel:.3e} exceeds 5e-2");
        worst = worst.max(rel);
    }
    eprintln!("[guard-gate] PASS: worst row rel {worst:.3e} over {} rows", w2.len());
    Ok(())
}
