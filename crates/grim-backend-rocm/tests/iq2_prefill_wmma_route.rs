//! IQ prefill route bakeoff: the current production kernel for each format
//! against dequant-to-F16 + F16 WMMA GEMM, the route K-quants already take.
//!
//! Same N/K as the other IQ benches (N=16384 K=4096) over the prefill M
//! ladder. The F16 route rounds weights to half, so each cell is gated on
//! relative L2 error (energy), not bitwise equality; the timing decides.
//!
//! RUN (GPU):
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 \
//!   cargo test --release -p grim-backend-rocm --test iq2_prefill_wmma_route -- --nocapture

use grim_backend_rocm::device::util::gpu_test_lock;
use grim_backend_rocm::{BackendStorage, MemoryOps, RocmDevice, as_rocm};
use grim_tensor::Shape;
use grim_tensor::dtype::{ArithType, DType, Storage as DTypeStorage};

fn upload(
    dev: &RocmDevice,
    bytes: &[u8],
    arith: ArithType,
    shape: Shape,
) -> Box<dyn BackendStorage> {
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
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u8
        })
        .collect()
}

/// (elements per block, bytes per block) of the device weight layout.
fn block_shape(fmt: &str) -> (usize, usize) {
    match fmt {
        "iq2xs" => (256, 74),
        "iq2xxs" => (256, 80),
        "iq4nl" => (32, 18),
        "iq4xs" => (256, 136),
        "iq3s" => (256, 110),
        "iq2s" => (256, 82),
        "iq3xxs" => (256, 98),
        other => panic!("unknown format {other}"),
    }
}

/// The kernel production ran for this format before the F16 route, and
/// whether it is an `_ldstile` instantiation (different launcher).
fn baseline(fmt: &str) -> (&'static str, bool) {
    match fmt {
        "iq2xs" => ("grim_fused_dequant_gemm_iq2xs_ldstile", true),
        "iq2xxs" => ("grim_fused_dequant_gemm_iq2xxs_ldstile", true),
        "iq4nl" => ("grim_fused_dequant_gemm_iq4nl_v2", false),
        "iq4xs" => ("grim_fused_dequant_gemm_iq4xs_grouped", false),
        "iq3s" => ("grim_fused_dequant_gemm_iq3s_grouped", false),
        "iq2s" => ("grim_fused_dequant_gemm_iq2s_ldstile", true),
        "iq3xxs" => ("grim_fused_dequant_gemm_iq3xxs_ldstile", true),
        other => panic!("unknown format {other}"),
    }
}

fn bank(fmt: &str, n_cols: usize, k: usize, seed: u64) -> Vec<u8> {
    let (blk, bb) = block_shape(fmt);
    let blocks = k / blk;
    let mut b = lcg(n_cols * blocks * bb, seed);
    for blkk in b.chunks_exact_mut(bb) {
        blkk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
    }
    b
}

#[test]
fn iq_prefill_route_bakeoff() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    }
    let _lock = gpu_test_lock();
    let dev = RocmDevice::try_new(0).expect("device 0");
    let (k, n) = (4096usize, 16384usize);
    for fmt in [
        "iq2xs", "iq2xxs", "iq4nl", "iq4xs", "iq3s", "iq2s", "iq3xxs",
    ] {
        let b_st = upload(
            &dev,
            &bank(fmt, n, k, 11),
            ArithType::U8,
            Shape::new(vec![n * k]),
        );
        let b_r = as_rocm(b_st.as_ref()).expect("rocm");
        let (base_kernel, base_is_tile) = baseline(fmt);
        for &m in &[33usize, 64, 128, 256] {
            let a: Vec<f32> = (0..m * k)
                .map(|i| ((i % 37) as f32 - 18.0) * 0.017)
                .collect();
            let a_st = upload(&dev, &f32_bytes(&a), ArithType::F32, Shape::new(vec![m, k]));
            let a_r = as_rocm(a_st.as_ref()).expect("rocm");
            let out_t = upload(
                &dev,
                &vec![0u8; m * n * 4],
                ArithType::F32,
                Shape::new(vec![m * n]),
            );
            let out_w = upload(
                &dev,
                &vec![0u8; m * n * 4],
                ArithType::F32,
                Shape::new(vec![m * n]),
            );
            let o_t = as_rocm(out_t.as_ref()).expect("rocm");
            let o_w = as_rocm(out_w.as_ref()).expect("rocm");

            let run_base = |o| {
                if base_is_tile {
                    dev.launch_fused_dequant_gemm_iq_ldstile_for_ab(
                        base_kernel,
                        a_r,
                        b_r,
                        None,
                        o,
                        m,
                        n,
                        k,
                    )
                } else {
                    dev.launch_fused_deq_gemm_simple_block_for_ab(
                        base_kernel,
                        a_r,
                        b_r,
                        o,
                        m,
                        n,
                        k,
                        256,
                    )
                }
            };
            run_base(o_t).expect("baseline");
            dev.launch_iq_prefill_dequant_f16_gemm_for_ab(a_r, b_r, o_w, m, n, k, fmt)
                .expect("dequant + f16 wmma");
            dev.synchronize();
            let tv = o_t.copy_to_host().expect("read base");
            let wv = o_w.copy_to_host().expect("read wmma");
            // max_rel is meaningless on a cancellation-heavy dot product;
            // relative L2 (energy) is the scale-free error measure.
            let (mut num, mut den) = (0.0f64, 0.0f64);
            let mut finite = true;
            for (x, y) in tv.chunks_exact(4).zip(wv.chunks_exact(4)) {
                let xf = f32::from_ne_bytes([x[0], x[1], x[2], x[3]]) as f64;
                let yf = f32::from_ne_bytes([y[0], y[1], y[2], y[3]]) as f64;
                if !xf.is_finite() || !yf.is_finite() {
                    finite = false;
                }
                num += (xf - yf) * (xf - yf);
                den += xf * xf;
            }
            let rel_l2 = (num / den.max(1e-30)).sqrt();

            let mut best_t = f64::MAX;
            let mut best_w = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                run_base(o_t).expect("baseline");
                dev.synchronize();
                best_t = best_t.min(t.elapsed().as_secs_f64() * 1e6);
                let t = std::time::Instant::now();
                dev.launch_iq_prefill_dequant_f16_gemm_for_ab(a_r, b_r, o_w, m, n, k, fmt)
                    .expect("f16 route");
                dev.synchronize();
                best_w = best_w.min(t.elapsed().as_secs_f64() * 1e6);
            }
            let flops = 2.0 * m as f64 * n as f64 * k as f64;
            eprintln!(
                "[iqpref] {fmt:<6} m={m:<4} base={best_t:9.1} us ({:.2} TF/s)  deq+f16wmma={best_w:9.1} us ({:.2} TF/s)  ratio={:.2} rel_l2={rel_l2:.2e} finite={finite}",
                flops / best_t / 1e6,
                flops / best_w / 1e6,
                best_t / best_w
            );
            assert!(finite, "{fmt} m={m}: non-finite output in the F16 route");
            assert!(
                rel_l2 < 1e-3,
                "{fmt} m={m}: F16 route rel L2 {rel_l2:.2e} exceeds the F16 rounding bound"
            );
        }
    }
}
