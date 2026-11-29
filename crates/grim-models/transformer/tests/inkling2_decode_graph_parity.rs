//! Inkling2Loop decode-graph capture parity gate: eager prefill -> capture ->
//! N replays vs an independent eager decode of the same tokens. Mirrors
//! lfm2_graph_capture.rs::g4_graph_gqa_matches_eager. Real checkpoint,
//! `GRIM_GPU_TEST=1` + `GRIM_INKLING2_GRAPH=1` gated.

use grim_models_transformer::inkling2_loop::Inkling2Loop;
use grim_models_transformer::{DecodeGraphModel, Inkling2LoopConfig};
use grim_core::model::CausalLm;
use grim_nn::WeightSource;
use grim_tensor::{Device, Shape, Tensor};

fn load_model(device: Device) -> std::result::Result<Inkling2Loop, Box<dyn std::error::Error>> {
    let ws_root = std::path::Path::new(
        "/drive/bigfast/grim/models/Inkling2mini/model-00001-of-00001.safetensors",
    )
    .to_path_buf();
    let provider = grim_format::tprov::SafetensorsProvider::open(ws_root.to_str().unwrap())?;
    let ws = WeightSource::root(&provider, device.clone());
    let raw = std::fs::read_to_string(ws_root.parent().unwrap().join("config.json"))?;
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

fn pos_tensor(n: usize) -> Tensor {
    grim_backend_cpu::cpu_tensor(
        (0..n).map(|i| i as f32).collect(),
        Shape::new(vec![n]),
    )
}

#[test]
#[ignore]
fn inkling2_graph_replay_matches_eager() -> std::result::Result<(), Box<dyn std::error::Error>> {
    if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1")
        || std::env::var("GRIM_INKLING2_GRAPH").as_deref() != Ok("1")
    {
        eprintln!("[skipped: set GRIM_GPU_TEST=1 GRIM_INKLING2_GRAPH=1]");
        return Ok(());
    }
    unsafe { std::env::set_var("GRIM_KV_ARENA", "f32") };
    unsafe { std::env::set_var("GRIM_KV_CACHE_LEN", "512") };
    // Two-GPU segmented capture: loop layers on GPU1, balanced expert split.
    // `GRIM_MOE_SECONDARY_GPU=off` would put every expert on GPU0 and OOM the
    // 16 GiB card at load (the real CLI-under-placement path splits).
    unsafe { std::env::set_var("GRIM_INKLING2_CAPTURE_PLACEMENT", "1") };
    let device = Device::Rocm(0);
    let model = load_model(device.clone())?;

    let prompt: Vec<u32> = vec![
        371, 151451, 149879, 151194, 149884, 149917, 151451, 149879, 151194, 149884, 149917,
        151451, 149879, 151194, 149884, 149917, 151451, 149879, 151194, 149884,
    ];
    let n_replay = 5usize;
    let kv_cap = 512usize;

    // --- Session B: independent eager decode (reference), prefill + N steps ---
    let vram = |tag: &str| {
        for d in 0..2 {
            let (free_b, _q, total_b) = grim_backend_rocm::vram_info_detailed(d);
            if total_b > 0 {
                eprintln!(
                    "[gate] vram {tag} gpu{d}: free {:.0} MiB / total {:.0} MiB",
                    free_b as f64 / 1048576.0,
                    total_b as f64 / 1048576.0
                );
            }
        }
    };
    vram("after load");
    let mut sess_b = grim_core::model::CausalLm::new_session(&model);
    let logits0 = CausalLm::forward(&model, &mut *sess_b, &ids_tensor(&prompt), &pos_tensor(prompt.len()), &[])
        .expect("B prefill");
    let l0 = logits0.to_vec_f32().expect("B logits");
    let mut ref_logits: Vec<Vec<f32>> = Vec::new();
    let mut ref_argmax: Vec<u32> = Vec::new();
    let mut next = argmax(&l0);
    ref_logits.push(l0);
    ref_argmax.push(next);
    for step in 0..n_replay {
        let tok = next;
        let lg = CausalLm::forward(&model,
                &mut *sess_b,
                &ids_tensor(&[tok]),
                &pos_tensor(vec![prompt.len() as u32 + step as u32].len()),
                &[],
            )
            .expect("B decode");
        let l = lg.to_vec_f32().expect("B logits");
        next = argmax(&l);
        ref_logits.push(l);
        ref_argmax.push(next);
    }

    vram("after B decode");
    // --- Session A: eager prefill, then capture + replay the same tokens ---
    // GPU0 is nearly full after load; drop session B so its arena blocks
    // return to the caching allocator's pool for session A to reuse.
    drop(sess_b);
    let mut sess_a = grim_core::model::CausalLm::new_session(&model);
    let eager0 = CausalLm::forward(&model, &mut *sess_a, &ids_tensor(&prompt), &pos_tensor(prompt.len()), &[])
        .expect("A prefill");
    // sanity: the two sessions must agree at prefill
    let e0 = eager0.to_vec_f32().expect("A logits");
    let rel0 = rel_diff(&e0, &ref_logits[0]);
    eprintln!("[gate] prefill A-vs-B rel diff = {rel0:.3e}");
    assert!(rel0 < 5e-2, "sessions diverge at prefill: {rel0}");

    model
        .inkling2_attach_graph(&mut *sess_a, kv_cap)
        .expect("attach");
    let mut g = model.get_or_create_decode_graph(kv_cap, 1).expect("graph");

    // Two driver-style warmups (executed; state restored inside), then capture.
    let warm_tok = ref_argmax[0];
    model
        .inkling2_forward_capture_step(&mut g, warm_tok, true)
        .expect("warmup 1");
    model
        .inkling2_forward_capture_step(&mut g, warm_tok, true)
        .expect("warmup 2");
    g.begin_capture().expect("begin_capture");
    model
        .inkling2_forward_capture_step(&mut g, warm_tok, false)
        .expect("capture");
    g.end_capture().expect("end_capture");
    assert!(g.is_captured, "graph not captured");

    // Replay: position bookkeeping mirrors the driver (current_pos = valid rows).
    g.buffers.current_pos = prompt.len() as u32;
    let mut graph_argmax: Vec<u32> = Vec::new();
    for step in 0..n_replay {
        let tok = if step == 0 { ref_argmax[0] } else { graph_argmax[step - 1] };
        model
            .inkling2_write_replay_scalars(&mut g)
            .expect("scalars");
        // token staging happens inside forward_replay
        model.forward_replay(&mut g, tok).expect("replay");
        g.buffers.current_pos += 1;
        let flat = g.read_logits_f32().expect("graph logits");
        graph_argmax.push(argmax(&flat));
        let r = ref_logits.get(step + 1).cloned().unwrap_or_default();
        if !r.is_empty() {
            let d = rel_diff(&flat, &r);
            eprintln!("[gate] replay step {step}: rel diff vs eager = {d:.3e} argmax graph={} eager={}", graph_argmax[step], ref_argmax[step + 1]);
            assert!(d < 5e-2, "graph vs eager rel diff {d:.3e} at step {step}");
        }
    }
    for (i, (&ga, &ra)) in graph_argmax.iter().zip(ref_argmax[1..].iter()).enumerate() {
        assert_eq!(ga, ra, "argmax mismatch at replay step {i}: graph {ga} vs eager {ra}");
    }
    eprintln!("[gate] PASS: {n_replay} replayed tokens match eager argmax + logits");
    Ok(())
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
