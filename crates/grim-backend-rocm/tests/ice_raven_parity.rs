//! IceRaven parity: the persistent, pair-count-adaptive dispatch must produce
//! bitwise the same `pair_out` as the WhiteRaven MoE kernel it forks, for every
//! pair count and for both adaptive wave choices.
//!
//! RUN (GPU):
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 \
//!   cargo test --release -p grim-backend-rocm --test ice_raven_parity -- --nocapture

use grim_backend_rocm::device::util::gpu_test_lock;
use grim_backend_rocm::{BackendStorage, MemoryOps, RocmDevice, as_rocm};
use grim_tensor::Shape;
use grim_tensor::dtype::{ArithType, DType, Storage as DTypeStorage};

fn upload(dev: &RocmDevice, bytes: &[u8], arith: ArithType, shape: Shape) -> Box<dyn BackendStorage> {
    dev.from_cpu_bytes(
        bytes,
        &shape,
        DType {
            arith,
            storage: DTypeStorage::Native,
        },
    )
    .expect("upload")
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

/// Deterministic pseudo-random bytes that stay finite E4M3 codes (exp != 0xF).
fn e4m3_codes(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 16) as u8) & 0x7E
        })
        .collect()
}

#[test]
fn ice_raven_is_bitwise_equal_to_whiteraven_moe() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    }
    let _lock = gpu_test_lock();
    let dev = RocmDevice::shared(0);
    let (hidden, inter, n_exp) = (64usize, 32usize, 4usize);
    // gate/up blob per expert: [inter/16][hidden/16] tiles of 256 B.
    let gu_stride = (inter / 16) * (hidden / 16) * 256;
    // down blob per expert: [hidden/16][inter/16] tiles.
    let d_stride = (hidden / 16) * (inter / 16) * 256;
    let gate = upload(&dev, &e4m3_codes(gu_stride * n_exp, 7), ArithType::U8, Shape::new(vec![gu_stride * n_exp]));
    let up = upload(&dev, &e4m3_codes(gu_stride * n_exp, 11), ArithType::U8, Shape::new(vec![gu_stride * n_exp]));
    let down = upload(&dev, &e4m3_codes(d_stride * n_exp, 13), ArithType::U8, Shape::new(vec![d_stride * n_exp]));

    for &(rows, k) in &[(3usize, 2usize), (64, 8)] {
        let pairs = rows * k;
        let act: Vec<f32> = (0..rows * hidden).map(|i| ((i % 29) as f32 - 14.0) * 0.031).collect();
        let act = upload(&dev, &f32_bytes(&act), ArithType::F32, Shape::new(vec![rows, hidden]));
        let toks: Vec<u32> = (0..pairs).map(|i| (i % rows) as u32).collect();
        let exps: Vec<u32> = (0..pairs).map(|i| (i % n_exp) as u32).collect();
        let wts: Vec<f32> = (0..pairs).map(|i| 0.5 + 0.01 * i as f32).collect();
        let tok = upload(&dev, &u32_bytes(&toks), ArithType::U32, Shape::new(vec![pairs]));
        let exp = upload(&dev, &u32_bytes(&exps), ArithType::U32, Shape::new(vec![pairs]));
        let w = upload(&dev, &f32_bytes(&wts), ArithType::F32, Shape::new(vec![pairs]));
        let base = upload(&dev, &f32_bytes(&vec![0.0; pairs * hidden]), ArithType::F32, Shape::new(vec![pairs, hidden]));
        let ice = upload(&dev, &f32_bytes(&vec![0.0; pairs * hidden]), ArithType::F32, Shape::new(vec![pairs, hidden]));

        dev.moe_fused_dispatch_whiteraven_into(
            as_rocm(act.as_ref()).expect("rocm"), as_rocm(gate.as_ref()).expect("rocm"), as_rocm(up.as_ref()).expect("rocm"), as_rocm(down.as_ref()).expect("rocm"),
            as_rocm(tok.as_ref()).expect("rocm"), as_rocm(exp.as_ref()).expect("rocm"), as_rocm(w.as_ref()).expect("rocm"),
            pairs, as_rocm(base.as_ref()).expect("rocm"), hidden, inter, gu_stride as u64, d_stride as u64,
        )
        .expect("whiteraven moe");
        dev.launch_ice_raven_moe_dispatch(
            as_rocm(act.as_ref()).expect("rocm"), as_rocm(gate.as_ref()).expect("rocm"), as_rocm(up.as_ref()).expect("rocm"), as_rocm(down.as_ref()).expect("rocm"),
            as_rocm(tok.as_ref()).expect("rocm"), as_rocm(exp.as_ref()).expect("rocm"), as_rocm(w.as_ref()).expect("rocm"),
            pairs, as_rocm(ice.as_ref()).expect("rocm"), hidden, inter, gu_stride as u64, d_stride as u64,
        )
        .expect("ice raven moe");
        dev.synchronize();

        let b = as_rocm(base.as_ref()).expect("rocm").copy_to_host().expect("base out");
        let i = as_rocm(ice.as_ref()).expect("rocm").copy_to_host().expect("ice out");
        let b: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect();
        let i: Vec<f32> = i.chunks_exact(4).map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert_eq!(b.len(), pairs * hidden);
        let mut mism = 0usize;
        for (x, y) in b.iter().zip(i.iter()) {
            if x.to_bits() != y.to_bits() {
                mism += 1;
            }
        }
        let waves = grim_backend_rocm::kernels::ice_raven::ice_raven_waves(pairs);
        eprintln!("[ice-raven] pairs={pairs} waves={waves} mismatches={mism}");
        assert_eq!(mism, 0, "IceRaven must be bitwise equal to WhiteRaven MoE at {pairs} pairs");
    }
}

/// Pair-count sweep: the persistent/adaptive kernel against the per-pair base it
/// forks. Same blobs, same routing, warm launches, min of the timed samples.
///
/// RUN (GPU): GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 \
///   cargo test --release -p grim-backend-rocm --test ice_raven_parity -- --ignored --nocapture
#[test]
#[ignore]
fn ice_raven_vs_whiteraven_pair_count_bench() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    }
    let _lock = gpu_test_lock();
    let dev = RocmDevice::shared(0);
    let (hidden, inter, n_exp, k) = (2048usize, 512usize, 256usize, 8usize);
    let gu_stride = (inter / 16) * (hidden / 16) * 256;
    let d_stride = (hidden / 16) * (inter / 16) * 256;
    let gate = upload(&dev, &e4m3_codes(gu_stride * n_exp, 7), ArithType::U8, Shape::new(vec![gu_stride * n_exp]));
    let up = upload(&dev, &e4m3_codes(gu_stride * n_exp, 11), ArithType::U8, Shape::new(vec![gu_stride * n_exp]));
    let down = upload(&dev, &e4m3_codes(d_stride * n_exp, 13), ArithType::U8, Shape::new(vec![d_stride * n_exp]));
    for &pairs in &[8usize, 64, 512, 2048, 8192] {
        let rows = pairs / k;
        let act: Vec<f32> = (0..rows * hidden).map(|i| ((i % 29) as f32 - 14.0) * 0.031).collect();
        let act = upload(&dev, &f32_bytes(&act), ArithType::F32, Shape::new(vec![rows, hidden]));
        let toks: Vec<u32> = (0..pairs).map(|i| (i / k) as u32).collect();
        let exps: Vec<u32> = (0..pairs).map(|i| ((i / k) * 7 % n_exp) as u32).collect();
        let wts: Vec<f32> = vec![1.0; pairs];
        let tok = upload(&dev, &u32_bytes(&toks), ArithType::U32, Shape::new(vec![pairs]));
        let exp = upload(&dev, &u32_bytes(&exps), ArithType::U32, Shape::new(vec![pairs]));
        let w = upload(&dev, &f32_bytes(&wts), ArithType::F32, Shape::new(vec![pairs]));
        let out = upload(&dev, &f32_bytes(&vec![0.0; pairs * hidden]), ArithType::F32, Shape::new(vec![pairs, hidden]));
        let run_base = || {
            dev.moe_fused_dispatch_whiteraven_into(
                as_rocm(act.as_ref()).expect("rocm"), as_rocm(gate.as_ref()).expect("rocm"),
                as_rocm(up.as_ref()).expect("rocm"), as_rocm(down.as_ref()).expect("rocm"),
                as_rocm(tok.as_ref()).expect("rocm"), as_rocm(exp.as_ref()).expect("rocm"),
                as_rocm(w.as_ref()).expect("rocm"), pairs, as_rocm(out.as_ref()).expect("rocm"),
                hidden, inter, gu_stride as u64, d_stride as u64,
            ).expect("base");
        };
        let run_ice = || {
            dev.launch_ice_raven_moe_dispatch(
                as_rocm(act.as_ref()).expect("rocm"), as_rocm(gate.as_ref()).expect("rocm"),
                as_rocm(up.as_ref()).expect("rocm"), as_rocm(down.as_ref()).expect("rocm"),
                as_rocm(tok.as_ref()).expect("rocm"), as_rocm(exp.as_ref()).expect("rocm"),
                as_rocm(w.as_ref()).expect("rocm"), pairs, as_rocm(out.as_ref()).expect("rocm"),
                hidden, inter, gu_stride as u64, d_stride as u64,
            ).expect("ice");
        };
        let iters = if pairs > 2048 { 5 } else { 20 };
        run_base();
        run_ice();
        dev.synchronize();
        let mut best_base = f64::MAX;
        let mut best_ice = f64::MAX;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            for _ in 0..iters {
                run_base();
            }
            dev.synchronize();
            best_base = best_base.min(t.elapsed().as_secs_f64() * 1e6 / iters as f64);
            let t = std::time::Instant::now();
            for _ in 0..iters {
                run_ice();
            }
            dev.synchronize();
            best_ice = best_ice.min(t.elapsed().as_secs_f64() * 1e6 / iters as f64);
        }
        let waves = grim_backend_rocm::kernels::ice_raven::ice_raven_waves(pairs);
        eprintln!(
            "[ice-bench] pairs={pairs:<5} waves={waves} base={best_base:9.1} us ice={best_ice:9.1} us ratio={:.3}",
            best_base / best_ice
        );
    }
}
