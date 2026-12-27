//! Minimal GPU parity gate for `grim_inkling2_attn_f32_devlen`: device-side
//! kv_len/cache_offset variant used by segmented decode-graph capture.
//! CPU f32 oracle, tiny shapes, device-gated (`GRIM_GPU_TEST=1`).

use grim_backend_rocm::RocmDevice;
use grim_tensor::CoreTensorOps;
use grim_tensor::{DType, Shape, Tensor};

fn f32s(v: &[f32], shape: &[usize]) -> Tensor {
    grim_backend_cpu::cpu_tensor(v.to_vec(), Shape::new(shape.to_vec()))
}

fn to_dev(t: &Tensor, dev: &RocmDevice) -> Tensor {
    grim_nn::modules::move_to_device(t, &grim_tensor::Device::Rocm(dev.ordinal())).unwrap()
}

fn oracle(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rel_q: Option<&[f32]>,
    rel_proj_t: Option<&[f32]>,
    sinks: Option<&[f32]>,
    nh: usize,
    nkv: usize,
    hd: usize,
    seq: usize,
    kv_len: usize,
    cache_offset: usize,
    window: Option<usize>,
    d_rel: usize,
    extent: usize,
) -> Vec<f32> {
    let groups = nh / nkv;
    let scale = (hd as f32).sqrt().recip();
    let mut out = vec![0.0f32; seq * nh * hd];
    for s in 0..seq {
        for h in 0..nh {
            let kvh = h / groups;
            let mut logits = Vec::with_capacity(kv_len + 1);
            let mut best = f32::NEG_INFINITY;
            for t in 0..kv_len {
                let d = (cache_offset + s) as i64 - t as i64;
                let z = if d < 0 || window.map(|w| d >= w as i64).unwrap_or(false) {
                    f32::NEG_INFINITY
                } else {
                    let mut z = scale
                        * q[(s * nh + h) * hd..(s * nh + h + 1) * hd]
                            .iter()
                            .zip(k[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd].iter())
                            .map(|(a, b)| a * b)
                            .sum::<f32>();
                    if let (Some(rq), Some(rp)) = (rel_q, rel_proj_t) {
                        if (d as usize) < extent {
                            let row = &rq[(s * nh + h) * d_rel..(s * nh + h + 1) * d_rel];
                            z += (0..d_rel)
                                .map(|dd| row[dd] * rp[d as usize * d_rel + dd])
                                .sum::<f32>();
                        }
                    }
                    z
                };
                best = best.max(z);
                logits.push(z);
            }
            let sk = sinks.map(|sk| sk[s * nh + h]);
            if let Some(sk) = sk {
                best = best.max(sk);
            }
            let mut den = sk.map(|s| (s - best).exp()).unwrap_or(0.0);
            let exps: Vec<f32> = logits
                .iter()
                .map(|z| {
                    if *z == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (z - best).exp()
                    }
                })
                .collect();
            den += exps.iter().sum::<f32>();
            for (t, e) in exps.iter().enumerate() {
                for dd in 0..hd {
                    out[(s * nh + h) * hd + dd] += e / den * v[(t * nkv + kvh) * hd + dd];
                }
            }
        }
    }
    out
}

#[test]
fn devlen_kernel_matches_cpu_oracle() {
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

    let (seq, nh, nkv, hd, d_rel, extent, kv_len, cache_offset) = (
        2usize, 4usize, 2usize, 8usize, 4usize, 8usize, 5usize, 3usize,
    );
    let mk = |n: usize, seed: u32| -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(7);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s >> 8) as f32 / 8_388_608.0 - 1.0) * 0.2
            })
            .collect()
    };
    let q = mk(seq * nh * hd, 1);
    let k = mk(kv_len * nkv * hd, 2);
    let v = mk(kv_len * nkv * hd, 3);
    let rq = mk(seq * nh * d_rel, 4);
    let rp = mk(extent * d_rel, 5);
    let sinks = mk(seq * nh, 6);
    // device scalars: [kv_len, cache_offset] as f32 bits of i32
    let mut scalars = vec![0u8; 8];
    scalars[0..4].copy_from_slice(&(kv_len as i32).to_le_bytes());
    scalars[4..8].copy_from_slice(&(cache_offset as i32).to_le_bytes());

    let qd = to_dev(&f32s(&q, &[seq, nh, hd]), &dev);
    let kd = to_dev(&f32s(&k, &[kv_len, nkv * hd]), &dev);
    let vd = to_dev(&f32s(&v, &[kv_len, nkv * hd]), &dev);
    let rqd = to_dev(&f32s(&rq, &[seq, nh, d_rel]), &dev);
    let rpd = to_dev(&f32s(&rp, &[extent, d_rel]), &dev);
    let skd = to_dev(&f32s(&sinks, &[seq, nh]), &dev);
    use grim_tensor::MemoryOps;
    let sd_bytes = dev
        .from_cpu_bytes(&scalars, &Shape::new(vec![8]), DType::U8)
        .unwrap();
    let sd = Tensor::new(
        std::sync::Arc::from(sd_bytes),
        Shape::new(vec![8]),
        DType::U8,
        grim_tensor::QuantProvenance::default(),
        grim_tensor::Device::Rocm(dev.ordinal()),
    );
    let mut out = dev
        .zeros(&Shape::new(vec![seq, nh * hd]), DType::F32)
        .unwrap();
    dev.qkv_attention_inkling2_f32_devlen(
        qd.storage().as_ref(),
        kd.storage().as_ref(),
        vd.storage().as_ref(),
        Some(rqd.storage().as_ref()),
        Some(rpd.storage().as_ref()),
        Some(skd.storage().as_ref()),
        grim_tensor::BackendStorage::device_ptr(sd.storage().as_ref()).unwrap(),
        out.as_mut(),
        nkv,
        kv_len,
        Some(4),
        d_rel,
        extent,
        &Shape::new(vec![seq, nh, hd]),
    )
    .unwrap();
    dev.synchronize();
    let got = grim_tensor::BackendStorage::to_cpu_vec_f32(out.as_ref()).unwrap();
    let want = oracle(
        &q,
        &k,
        &v,
        Some(&rq),
        Some(&rp),
        Some(&sinks),
        nh,
        nkv,
        hd,
        seq,
        kv_len,
        cache_offset,
        Some(4),
        d_rel,
        extent,
    );
    let max = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[devlen-gate] maxdiff={max:.3e}");
    assert!(max < 5e-3, "devlen kernel diverged: {max}");
}

/// Real-model geometry gate: 24 heads / 8 KV heads / 128 head_dim, kv_len 21
/// at cache_offset 20, d_rel 16, rel extent 1024 and a sliding window of 1024.
/// Tiny-shape parity (above) does not prove the wave/wavefront behaviour at
/// blockDim 128 with a non-trivial KV prefix.
#[test]
fn devlen_kernel_real_geometry_matches_cpu_oracle() {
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

    let (seq, nh, nkv, hd, d_rel, extent, kv_len, cache_offset, window) = (
        1usize,
        24usize,
        8usize,
        128usize,
        16usize,
        1024usize,
        21usize,
        20usize,
        Some(1024usize),
    );
    let mk = |n: usize, seed: u32| -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(11);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s >> 8) as f32 / 8_388_608.0 - 1.0) * 0.05
            })
            .collect()
    };
    let q = mk(seq * nh * hd, 1);
    let k = mk(kv_len * nkv * hd, 2);
    let v = mk(kv_len * nkv * hd, 3);
    let rq = mk(seq * nh * d_rel, 4);
    let rp = mk(extent * d_rel, 5);
    let sinks = mk(seq * nh, 6);
    let mut scalars = vec![0u8; 8];
    scalars[0..4].copy_from_slice(&(kv_len as i32).to_le_bytes());
    scalars[4..8].copy_from_slice(&(cache_offset as i32).to_le_bytes());

    let qd = to_dev(&f32s(&q, &[seq, nh, hd]), &dev);
    let kd = to_dev(&f32s(&k, &[kv_len, nkv * hd]), &dev);
    let vd = to_dev(&f32s(&v, &[kv_len, nkv * hd]), &dev);
    let rqd = to_dev(&f32s(&rq, &[seq, nh, d_rel]), &dev);
    let rpd = to_dev(&f32s(&rp, &[extent, d_rel]), &dev);
    let skd = to_dev(&f32s(&sinks, &[seq, nh]), &dev);
    use grim_tensor::MemoryOps;
    let sd_bytes = dev
        .from_cpu_bytes(&scalars, &Shape::new(vec![8]), DType::U8)
        .unwrap();
    let sd = Tensor::new(
        std::sync::Arc::from(sd_bytes),
        Shape::new(vec![8]),
        DType::U8,
        grim_tensor::QuantProvenance::default(),
        grim_tensor::Device::Rocm(dev.ordinal()),
    );
    let mut out = dev
        .zeros(&Shape::new(vec![seq, nh * hd]), DType::F32)
        .unwrap();
    dev.qkv_attention_inkling2_f32_devlen(
        qd.storage().as_ref(),
        kd.storage().as_ref(),
        vd.storage().as_ref(),
        Some(rqd.storage().as_ref()),
        Some(rpd.storage().as_ref()),
        Some(skd.storage().as_ref()),
        grim_tensor::BackendStorage::device_ptr(sd.storage().as_ref()).unwrap(),
        out.as_mut(),
        nkv,
        512,
        window,
        d_rel,
        extent,
        &Shape::new(vec![seq, nh, hd]),
    )
    .unwrap();
    dev.synchronize();
    let got = grim_tensor::BackendStorage::to_cpu_vec_f32(out.as_ref()).unwrap();
    let want = oracle(
        &q,
        &k,
        &v,
        Some(&rq),
        Some(&rp),
        Some(&sinks),
        nh,
        nkv,
        hd,
        seq,
        kv_len,
        cache_offset,
        window,
        d_rel,
        extent,
    );
    let max = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[devlen-real] maxdiff={max:.3e}");
    assert!(max < 5e-3, "devlen kernel diverged at real geometry: {max}");
}

/// Bounds gate for the device-indexed KV append: the decode graph bakes kernel
/// ARGUMENTS at capture time, so an append whose destination row is a host
/// constant always writes the capture-time row. The graph path therefore
/// appends at a DEVICE-side row (`scalars[1]` = cache_offset). This gate pins
/// the row semantics: rows `[row, row+seq)` of the arena become the source
/// rows, everything else stays untouched.
#[test]
fn kv_append_devidx_lands_at_device_row() {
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

    let (cap, seq, stride, row) = (8usize, 2usize, 6usize, 3usize);
    let mut s = 12345u32;
    let mut rnd = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s >> 8) as f32 / 8_388_608.0) * 0.5
            })
            .collect()
    };
    let k_src = rnd(seq * stride);
    let v_src = rnd(seq * stride);
    let zero = vec![0.0f32; cap * stride];

    let kd_src = to_dev(&f32s(&k_src, &[seq, stride]), &dev);
    let vd_src = to_dev(&f32s(&v_src, &[seq, stride]), &dev);
    let kd = to_dev(&f32s(&zero, &[cap, stride]), &dev);
    let vd = to_dev(&f32s(&zero, &[cap, stride]), &dev);

    // scalars: [0]=kv_len (unused here), [1]=destination row
    let mut scalars = vec![0u8; 8];
    scalars[0..4].copy_from_slice(&((row + seq) as i32).to_le_bytes());
    scalars[4..8].copy_from_slice(&(row as i32).to_le_bytes());
    use grim_tensor::MemoryOps;
    let sd_bytes = dev
        .from_cpu_bytes(&scalars, &Shape::new(vec![8]), DType::U8)
        .unwrap();
    let sd = Tensor::new(
        std::sync::Arc::from(sd_bytes),
        Shape::new(vec![8]),
        DType::U8,
        grim_tensor::QuantProvenance::default(),
        grim_tensor::Device::Rocm(dev.ordinal()),
    );

    grim_backend_rocm::kernels::qkv_attention::launch_kv_append_f32_devidx(
        &dev,
        kd_src.storage().as_ref(),
        vd_src.storage().as_ref(),
        kd.storage().as_ref(),
        vd.storage().as_ref(),
        grim_tensor::BackendStorage::device_ptr(sd.storage().as_ref()).unwrap(),
        cap,
        stride,
        seq,
    )
    .expect("append launch");
    dev.synchronize();

    let k_got = grim_tensor::BackendStorage::to_cpu_vec_f32(kd.storage().as_ref()).unwrap();
    let v_got = grim_tensor::BackendStorage::to_cpu_vec_f32(vd.storage().as_ref()).unwrap();
    for r in 0..cap {
        for c in 0..stride {
            let (want_k, want_v) = if r >= row && r < row + seq {
                (k_src[(r - row) * stride + c], v_src[(r - row) * stride + c])
            } else {
                (0.0f32, 0.0f32)
            };
            assert!(
                (k_got[r * stride + c] - want_k).abs() < 1e-6,
                "k row {r} col {c}: got {} want {want_k}",
                k_got[r * stride + c]
            );
            assert!(
                (v_got[r * stride + c] - want_v).abs() < 1e-6,
                "v row {r} col {c}: got {} want {want_v}",
                v_got[r * stride + c]
            );
        }
    }
    eprintln!(
        "[kv-append-gate] rows [{row},{}) landed from device scalars, other rows untouched",
        row + seq
    );
}
