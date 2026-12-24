//! Temporary debug harness (scratch) for grim_spec_transform_probs.
use grim_backend_rocm::device::spec_greedy::{
    launch_spec_probs_argmax, launch_spec_verify_transform, SpecVerifyTransformParams,
};
use grim_backend_rocm::device::util::{as_rocm, require_gpu_device};
use grim_backend_rocm::{CoreTensorOps, Shape};
use grim_core::sampler::logits_to_probs_with_params;
use grim_core::sampler::SamplingParams;
use grim_tensor::backend::BackendStorage;
use grim_tensor::DType;

#[test]
fn scratch_debug_softmax() {
    let Some(dev) = require_gpu_device() else {
        return;
    };
    let vocab = 16usize;
    let rows = 2usize;
    let mut flat: Vec<f32> = (0..vocab).map(|i| (i as f32) * 0.25 - 2.0).collect();
    flat.extend((0..vocab).map(|_| 1.0f32)); // constant row
    let hist: Vec<Vec<u32>> = vec![vec![], vec![]];
    let hist_refs: Vec<&[u32]> = hist.iter().map(|h| h.as_slice()).collect();
    let storage = dev
        .from_cpu(&flat, &Shape::new(vec![rows, vocab]), DType::F32)
        .expect("upload");
    let lst = as_rocm(storage.as_ref()).expect("rocm");
    let probs_dev = launch_spec_verify_transform(
        &dev,
        lst,
        0,
        rows,
        vocab,
        &hist_refs,
        &SpecVerifyTransformParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
        },
    )
    .expect("transform");
    let d = probs_dev.to_cpu_vec_f32().expect("readback");
    let params = SamplingParams {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        repeat_penalty: 1.0,
        min_p: 0.0,
        ..SamplingParams::default()
    };
    for r in 0..rows {
        let row = &flat[r * vocab..(r + 1) * vocab];
        let host = logits_to_probs_with_params(row, &params, &hist[r]);
        println!("-- row {r}");
        let mut maxd = 0.0f32;
        for v in 0..vocab {
            println!(
                "v={v:3} logit={:7.2} dev={:.7} host={:.7} d={:.2e}",
                row[v],
                d[r * vocab + v],
                host[v],
                (d[r * vocab + v] - host[v]).abs()
            );
            maxd = maxd.max((d[r * vocab + v] - host[v]).abs());
        }
        println!("maxd={maxd:e}");
    }
    let am = launch_spec_probs_argmax(&dev, &probs_dev, rows, vocab).expect("argmax");
    println!("argmax={am:?}");

    // top-k + temperature cases.
    for &(t, k) in &[(0.5f32, 5u32), (0.7, 5), (0.5, 8)] {
        let probs = launch_spec_verify_transform(
            &dev,
            lst,
            0,
            rows,
            vocab,
            &hist_refs,
            &SpecVerifyTransformParams {
                temperature: t,
                top_k: k,
                top_p: 1.0,
                min_p: 0.0,
                repeat_penalty: 1.0,
            },
        )
        .expect("transform");
        let d = probs.to_cpu_vec_f32().expect("readback");
        let params = SamplingParams {
            temperature: t,
            top_p: 1.0,
            top_k: k,
            repeat_penalty: 1.0,
            min_p: 0.0,
            ..SamplingParams::default()
        };
        for r in 0..rows {
            let row = &flat[r * vocab..(r + 1) * vocab];
            let host = logits_to_probs_with_params(row, &params, &hist[r]);
            let mut maxd = 0.0f32;
            let mut bad = 0usize;
            for v in 0..vocab {
                let diff = (d[r * vocab + v] - host[v]).abs();
                maxd = maxd.max(diff);
                if diff > 1e-5 {
                    bad += 1;
                    if bad <= 6 {
                        println!(
                            "t={t} k={k} r={r} v={v:3} logit={:7.2} dev={:.7} host={:.7}",
                            row[v],
                            d[r * vocab + v],
                            host[v]
                        );
                    }
                }
            }
            println!("t={t} k={k} r={r} maxd={maxd:e} bad={bad}");
        }
    }
}
