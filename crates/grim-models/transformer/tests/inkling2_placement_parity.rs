//! Inkling2Loop capture-placement parity audit.
//!
//! Placement changes the weights at load time (dense stack aliased and
//! quantized to Q8_0, embedding to Q6_K, experts re-tiered per segment), so the
//! two arms cannot share one process: run this test once per arm and compare
//! the printed per-step lines.
//!
//!   HIP_VISIBLE_DEVICES=1 HSA_COREDUMP_PATTERN=/dev/null \
//!   GRIM_GPU_TEST=1 GRIM_INKLING2_GRAPH=1 GRIM_INKLING2_CAPTURE_PLACEMENT=0 \
//!   cargo test -p grim-models-transformer --test inkling2_placement_parity -- --ignored --nocapture
//!
//! and again with `GRIM_INKLING2_CAPTURE_PLACEMENT=1`. Each step prints the
//! greedy token, the top-2 logits and their margin (nats), so a divergence is
//! classified near-tie (margin <= 0.02) or hard, and the token-id stream shows
//! the first divergent step. Eager only: this audits the weight/placement
//! numerics, not the capture machinery (that is the driver-graph bench arm).

use grim_core::model::CausalLm;
use grim_models_transformer::inkling2_loop::{
    INKLING2_ONECARD_KV_CAP, Inkling2Loop, Inkling2Residency, inkling2_onecard_kv_cap_applies,
    onecard_expert_fit_check, parse_residency,
};
use grim_models_transformer::Inkling2LoopConfig;
use grim_nn::WeightSource;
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

/// Task 1: residency selector defaults to onecard, accepts hybrid/flat, and
/// fails loudly on unknown values. Onecard bounds the Inkling-2-Mini KV arena
/// so decode-graph capture keeps headroom on a single 16 GB card.
#[test]
fn residency_selector_defaults_to_onecard_and_bounds_kv() {
    assert_eq!(parse_residency(None).unwrap(), Inkling2Residency::Onecard);
    assert_eq!(parse_residency(Some("onecard")).unwrap(), Inkling2Residency::Onecard);
    assert_eq!(parse_residency(Some("hybrid")).unwrap(), Inkling2Residency::Hybrid);
    assert_eq!(parse_residency(Some("flat")).unwrap(), Inkling2Residency::Flat);
    assert_eq!(parse_residency(Some(" HyBrId ")).unwrap(), Inkling2Residency::Hybrid);
    assert_eq!(parse_residency(Some("FLAT")).unwrap(), Inkling2Residency::Flat);
    assert_eq!(parse_residency(Some("Onecard")).unwrap(), Inkling2Residency::Onecard);
    assert!(parse_residency(Some("two-card")).is_err());
    assert_eq!(INKLING2_ONECARD_KV_CAP, 2048);
    // Path check is pure; keep it independent of ambient env by checking both
    // model-name outcomes only when onecard is active.
    if parse_residency(std::env::var("GRIM_INKLING2_RESIDENCY").ok().as_deref()).unwrap()
        == Inkling2Residency::Onecard
    {
        assert!(inkling2_onecard_kv_cap_applies(
            "models/Inkling2mini/Inkling-2-Mini-GSQ-RCO.grim"
        ));
        assert!(!inkling2_onecard_kv_cap_applies("models/Qwen4/model.grim"));
    }
}

/// Onecard residency must refuse a checkpoint whose measured expert banks
/// exceed gpu0 free VRAM, with holder diagnostics instead of silent host spill.
#[test]
fn onecard_expert_fit_check_fails_loudly_on_misfit() {
    let total = 16 * 1024 * 1024 * 1024u64;
    let per_layer = 512 * 1024 * 1024u64;
    let layers = 24usize;
    // 24 * 512 MiB * 1.10 = 13.2 GiB needed.
    assert!(onecard_expert_fit_check(0, layers, per_layer, 14 * 1024 * 1024 * 1024, total, &[]).is_ok());
    let err = onecard_expert_fit_check(0, layers, per_layer, 8 * 1024 * 1024 * 1024, total, &[])
        .expect_err("larger checkpoint must not fit on one card");
    let msg = err.to_string();
    assert!(msg.contains("onecard residency"), "{msg}");
    assert!(msg.contains("needed") && msg.contains("free"), "{msg}");
}

/// Top-2 entries of a row: (id, logit) each, best first.
fn top2(row: &[f32]) -> ((u32, f32), (u32, f32)) {
    let mut best = (0u32, f32::NEG_INFINITY);
    let mut second = (0u32, f32::NEG_INFINITY);
    for (i, &x) in row.iter().enumerate() {
        if x > best.1 {
            second = best;
            best = (i as u32, x);
        } else if x > second.1 {
            second = (i as u32, x);
        }
    }
    (best, second)
}

#[test]
#[ignore]
fn inkling2_placement_eager_decode_parity() -> std::result::Result<(), Box<dyn std::error::Error>> {
    if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1")
        || std::env::var("GRIM_INKLING2_GRAPH").as_deref() != Ok("1")
    {
        eprintln!("[skipped: set GRIM_GPU_TEST=1 GRIM_INKLING2_GRAPH=1]");
        return Ok(());
    }
    let arm = std::env::var("GRIM_INKLING2_CAPTURE_PLACEMENT").unwrap_or_else(|_| "0".into());
    if std::env::var("GRIM_KV_ARENA").is_err() {
        unsafe { std::env::set_var("GRIM_KV_ARENA", "f32") };
    }
    unsafe {
        std::env::set_var(
            "GRIM_KV_CACHE_LEN",
            std::env::var("GRIM_PARITY_CTX").unwrap_or_else(|_| "512".into()),
        )
    };
    let device = Device::Rocm(0);
    let model = load_model(device)?;
    let vocab = model.cfg.unpadded_vocab_size;

    // Fixed prompt, same ids on both arms.
    let prompt: Vec<u32> = vec![
        371, 151451, 149879, 151194, 149884, 149917, 151451, 149879, 151194, 149884, 149917,
        151451, 149879, 151194, 149884, 149917, 151451, 149879, 151194, 149884, 149917, 371,
        151451, 149879, 151194, 149884, 149917, 151451, 149879, 151194, 149884, 149917,
    ];
    let mut sess = model.new_session();
    let prefill = model
        .forward(&mut *sess, &ids_tensor(&prompt), &pos_tensor(0, prompt.len()), &[])?
        .to_vec_f32()?;
    let row = &prefill[prefill.len() - vocab..];
    let ((mut next, t1), (r2, t2)) = top2(row);
    println!(
        "[placement-parity] arm={arm} prefill top1={t1:.6} top2={t2:.6} margin={:.6} tok={next} runner={r2}",
        t1 - t2
    );

    let mut pos = prompt.len();
    let mut ids = Vec::new();
    let steps: usize = std::env::var("GRIM_PARITY_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    for step in 0..steps {
        let logits = model
            .forward(&mut *sess, &ids_tensor(&[next]), &pos_tensor(pos, 1), &[])?
            .to_vec_f32()?;
        let row = &logits[logits.len() - vocab..];
        let ((tok, t1), (r2, t2)) = top2(row);
        println!(
            "[placement-parity] arm={arm} step={step} tok={tok} top1={t1:.6} top2={t2:.6} margin={:.6} runner={r2}",
            t1 - t2
        );
        ids.push(tok);
        next = tok;
        pos += 1;
    }
    println!("[placement-parity] arm={arm} ids={ids:?}");
    Ok(())
}
