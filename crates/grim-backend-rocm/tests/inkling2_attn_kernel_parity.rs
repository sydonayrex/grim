//! Standalone repro/parity gate for `grim_qkv_attention_wmma_inkling2_f16`
//! (kernels/qkv_attention.rs) — the Inkling-2-Mini full-attention kernel.
//!
//! Isolates the kernel from the CLI/engine: tiny synthetic inputs, CPU f32
//! oracle, ablations over rel-bias and sinks, window 0 (full) vs 1024 (sliding).
//! Device-gated: `GRIM_GPU_TEST=1`.

use grim_backend_rocm::RocmDevice;
use grim_tensor::{DType, Shape, Tensor};

fn f32s(v: &[f32], shape: &[usize]) -> Tensor {
    grim_backend_cpu::cpu_tensor(v.to_vec(), Shape::new(shape.to_vec()))
}

fn f16s(v: &[f32], shape: &[usize]) -> Tensor {
    use grim_tensor::CoreTensorOps;
    let shape = Shape::new(shape.to_vec());
    let storage = grim_backend_cpu::CpuDevice::new()
        .from_cpu(v, &shape, DType::F16)
        .unwrap();
    Tensor::new(
        std::sync::Arc::from(storage),
        shape,
        DType::F16,
        grim_tensor::QuantProvenance::default(),
        grim_tensor::Device::Cpu,
    )
}

/// CPU eager oracle: causal GQA attention with optional rel bias + sinks.
/// q [seq, nh, hd], k/v [seq, nkv, hd], rel_q [seq, nh, d_rel],
/// rel_proj_t [extent, d_rel], sinks [seq, nh].
fn oracle(
    q: &[f32], k: &[f32], v: &[f32], rel_q: Option<&[f32]>, rel_proj_t: Option<&[f32]>,
    sinks: Option<&[f32]>, nh: usize, nkv: usize, hd: usize, seq: usize,
    window: Option<usize>, d_rel: usize, extent: usize,
) -> Vec<f32> {
    let groups = nh / nkv;
    let scale = (hd as f32).sqrt().recip();
    let mut out = vec![0.0f32; seq * nh * hd];
    for s in 0..seq {
        for h in 0..nh {
            let kvh = h / groups;
            let mut best = f32::NEG_INFINITY;
            let mut logits = Vec::with_capacity(s + 1);
            for t in 0..=s {
                let d = s - t;
                if let Some(w) = window {
                    if d >= w {
                        logits.push(f32::NEG_INFINITY);
                        continue;
                    }
                }
                let mut z = scale
                    * q[(s * nh + h) * hd..(s * nh + h + 1) * hd]
                        .iter()
                        .zip(k[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd].iter())
                        .map(|(a, b)| a * b)
                        .sum::<f32>();
                if let (Some(rq), Some(rp)) = (rel_q, rel_proj_t) {
                    if d < extent {
                        let row = &rq[(s * nh + h) * d_rel..(s * nh + h + 1) * d_rel];
                        z += (0..d_rel)
                            .map(|dd| row[dd] * rp[d * d_rel + dd])
                            .sum::<f32>();
                    }
                }
                if z > best {
                    best = z;
                }
                logits.push(z);
            }
            let sk = sinks.map(|sk_v| sk_v[s * nh + h]);
            if let Some(sk) = sk {
                if sk > best {
                    best = sk;
                }
            }
            let mut den = sk.map(|s| (s - best).exp()).unwrap_or(0.0);
            let exps: Vec<f32> = logits
                .iter()
                .map(|z| if *z == f32::NEG_INFINITY { 0.0 } else { (*z - best).exp() })
                .collect();
            for e in &exps {
                den += e;
            }
            for (t, e) in exps.iter().enumerate() {
                for d in 0..hd {
                    out[(s * nh + h) * hd + d] += e / den * v[(t * nkv + kvh) * hd + d];
                }
            }
        }
    }
    out
}

fn run_case(label: &str, window: Option<usize>, use_rel: bool, use_sinks: bool) {
    let dev = match RocmDevice::try_new(0) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[skipped: no ROCm device: {e:?}]");
            return;
        }
    };
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[skipped: GRIM_GPU_TEST not set]");
        return;
    }
    let seq = 20usize;
    let nh = 24usize;
    let nkv = 8usize;
    let hd = 128usize;
    let d_rel = 16usize;
    let extent = 1024usize;
    // deterministic pseudo-random inputs
    let mk = |n: usize, seed: u32| -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(7);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s >> 8) as f32 / 8_388_608.0 - 1.0) * 0.1
            })
            .collect()
    };
    let q = mk(seq * nh * hd, 1);
    let k = mk(seq * nkv * hd, 2);
    let v = mk(seq * nkv * hd, 3);
    let rel_q = mk(seq * nh * d_rel, 4);
    let rel_proj_t = mk(extent * d_rel, 5);
    let sinks = mk(seq * nh, 6);

    let q_t = f32s(&q, &[seq, nh, hd]);
    let k_t = f16s(&k, &[seq, nkv * hd]);
    let v_t = f16s(&v, &[seq, nkv * hd]);
    let rq_t = f32s(&rel_q, &[seq, nh, d_rel]);
    let rp_t = f32s(&rel_proj_t, &[extent, d_rel]);
    let sk_t = f32s(&sinks, &[seq, nh]);

    let qd = grim_nn::modules::move_to_device(&q_t, &grim_tensor::Device::Rocm(0)).unwrap();
    let kd = grim_nn::modules::move_to_device(&k_t, &grim_tensor::Device::Rocm(0)).unwrap();
    let vd = grim_nn::modules::move_to_device(&v_t, &grim_tensor::Device::Rocm(0)).unwrap();
    let rqd = grim_nn::modules::move_to_device(&rq_t, &grim_tensor::Device::Rocm(0)).unwrap();
    let rpd = grim_nn::modules::move_to_device(&rp_t, &grim_tensor::Device::Rocm(0)).unwrap();
    let skd = grim_nn::modules::move_to_device(&sk_t, &grim_tensor::Device::Rocm(0)).unwrap();

    let (out, _) = dev
        .qkv_attention_inkling2_f16(
            qd.storage().as_ref(),
            kd.storage().as_ref(),
            vd.storage().as_ref(),
            use_rel.then(|| rqd.storage().as_ref()),
            use_rel.then(|| rpd.storage().as_ref()),
            use_sinks.then(|| skd.storage().as_ref()),
            nkv,
            seq,
            0,
            window,
            d_rel,
            extent,
            &Shape::new(vec![seq, nh, hd]),
        )
        .unwrap();
    dev.synchronize();
    let got = out.to_cpu_vec_f32().unwrap();
    let expect = oracle(
        &q, &k, &v,
        use_rel.then_some(rel_q.as_slice()),
        use_rel.then_some(rel_proj_t.as_slice()),
        use_sinks.then_some(sinks.as_slice()),
        nh, nkv, hd, seq, window, d_rel, extent,
    );
    let max = got
        .iter()
        .zip(&expect)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let rms = expect.iter().map(|x| x * x).sum::<f32>().sqrt();
    eprintln!("[{label}] maxdiff={max:.3e} (expect rms {rms:.3e})");
    assert!(max < 5e-3, "{label}: kernel diverged from CPU oracle: {max}");
}

#[test]
fn wmma_inkling2_f16_full_rel_sinks() {
    run_case("full+rel+sinks", None, true, true);
}

#[test]
fn wmma_inkling2_f16_full_no_rel_no_sinks() {
    run_case("full bare", None, false, false);
}

#[test]
fn wmma_inkling2_f16_sliding_rel_sinks() {
    run_case("sliding+rel+sinks", Some(1024), true, true);
}

#[test]
fn wmma_inkling2_f16_sliding_bare() {
    run_case("sliding bare", Some(1024), false, false);
}