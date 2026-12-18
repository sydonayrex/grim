//! IQ prefill route bakeoff: the LDS-tiled fused GEMM (64x16 scalar tile)
//! against dequant-to-F16 + F16 WMMA GEMM, the route K-quants already take.
//!
//! Same N/K as the other IQ benches (N=16384 K=4096) over the prefill M
//! ladder. The F16 route rounds weights to half, so the outputs are compared
//! by max relative difference, not bitwise; the timing is the decision.
//!
//! RUN (GPU):
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 \
//!   cargo test --release -p grim-backend-rocm --test iq2_prefill_wmma_route -- --nocapture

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

fn lcg(n: usize, seed: u64) -> Vec<u8> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as u8
        })
        .collect()
}

fn bank(fmt: &str, n_cols: usize, k: usize, seed: u64) -> Vec<u8> {
    let bb = if fmt == "iq2xs" { 74usize } else { 80usize };
    let blocks = k / 256;
    let mut b = lcg(n_cols * blocks * bb, seed);
    for blkk in b.chunks_exact_mut(bb) {
        blkk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
    }
    b
}

#[test]
fn iq2_prefill_route_bakeoff() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    }
    let _lock = gpu_test_lock();
    let dev = RocmDevice::try_new(0).expect("device 0");
    let (k, n) = (4096usize, 16384usize);
    for fmt in ["iq2xs", "iq2xxs"] {
        let b_st = upload(&dev, &bank(fmt, n, k, 11), ArithType::U8, Shape::new(vec![n * k]));
        let b_r = as_rocm(b_st.as_ref()).expect("rocm");
        for &m in &[33usize, 64, 128, 256] {
            let a: Vec<f32> = (0..m * k).map(|i| ((i % 37) as f32 - 18.0) * 0.017).collect();
            let a_st = upload(&dev, &f32_bytes(&a), ArithType::F32, Shape::new(vec![m, k]));
            let a_r = as_rocm(a_st.as_ref()).expect("rocm");
            let out_t = upload(&dev, &vec![0u8; m * n * 4], ArithType::F32, Shape::new(vec![m * n]));
            let out_w = upload(&dev, &vec![0u8; m * n * 4], ArithType::F32, Shape::new(vec![m * n]));
            let out_p = upload(&dev, &vec![0u8; m * n * 4], ArithType::F32, Shape::new(vec![m * n]));
            let o_t = as_rocm(out_t.as_ref()).expect("rocm");
            let o_w = as_rocm(out_w.as_ref()).expect("rocm");
            let o_p = as_rocm(out_p.as_ref()).expect("rocm");

            let tile_kernel = format!("grim_fused_dequant_gemm_{fmt}_ldstile");
            dev.launch_fused_dequant_gemm_iq_ldstile_for_ab(&tile_kernel, a_r, b_r, None, o_t, m, n, k)
                .expect("tiled fused");
            dev.launch_iq_prefill_dequant_f16_gemm_for_ab(a_r, b_r, o_w, m, n, k, fmt)
                .expect("dequant + f16 wmma");
            dev.synchronize();
            let tv = o_t.copy_to_host().expect("read tile");
            let wv = o_w.copy_to_host().expect("read wmma");
            // max_rel is meaningless here: a dot product of random signed
            // operands has near-zero outputs where any rounding blows up the
            // ratio. Use relative L2 (energy) and max abs against the RMS.
            let (mut num, mut den, mut max_abs, mut rms) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let mut finite = true;
            let count = tv.len() / 4;
            for (x, y) in tv.chunks_exact(4).zip(wv.chunks_exact(4)) {
                let xf = f32::from_ne_bytes([x[0], x[1], x[2], x[3]]) as f64;
                let yf = f32::from_ne_bytes([y[0], y[1], y[2], y[3]]) as f64;
                if !xf.is_finite() || !yf.is_finite() {
                    finite = false;
                }
                num += (xf - yf) * (xf - yf);
                den += xf * xf;
                max_abs = max_abs.max((xf - yf).abs());
                rms += xf * xf;
            }
            let rel_l2 = (num / den.max(1e-30)).sqrt();
            let rms = (rms / count as f64).sqrt();

            let mut best_t = f64::MAX;
            let mut best_w = f64::MAX;
            let mut best_p = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                dev.launch_fused_dequant_gemm_iq_ldstile_for_ab(&tile_kernel, a_r, b_r, None, o_t, m, n, k).expect("tiled");
                dev.synchronize();
                best_t = best_t.min(t.elapsed().as_secs_f64() * 1e6);
                let t = std::time::Instant::now();
                dev.launch_iq_prefill_dequant_f16_gemm_for_ab(a_r, b_r, o_w, m, n, k, fmt).expect("f16 route");
                dev.synchronize();
                best_w = best_w.min(t.elapsed().as_secs_f64() * 1e6);
                let t = std::time::Instant::now();
                if fmt == "iq2xs" {
                    dev.launch_fused_dequant_gemm_iq2xs_stock_for_ab(a_r, b_r, o_p, m, n, k).expect("prod");
                } else {
                    dev.launch_fused_dequant_gemm_iq2xxs_stock_for_ab(a_r, b_r, o_p, m, n, k).expect("prod");
                }
                dev.synchronize();
                best_p = best_p.min(t.elapsed().as_secs_f64() * 1e6);
            }
            let flops = 2.0 * m as f64 * n as f64 * k as f64;
            eprintln!(
                "[iq2pref] {fmt:<6} m={m:<4} tiled={best_t:9.1} us ({:.2} TF/s)  deq+f16wmma={best_w:9.1} us ({:.2} TF/s)  prod={best_p:9.1} us  ratio={:.2} rel_l2={rel_l2:.2e} max_abs={max_abs:.2e} rms={rms:.2e} finite={finite}",
                flops / best_t / 1e6,
                flops / best_w / 1e6,
                best_t / best_w
            );
        }
    }
}
