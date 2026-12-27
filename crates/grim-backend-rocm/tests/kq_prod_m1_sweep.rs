//! K-quant production-entry sweep at M=1 (decode), N=16384 K=4096.
//!
//! Times what the model actually launches for each K scheme (the `_for_ab`
//! wrappers are pass-throughs to the production dispatchers, including the
//! tiled lookup) and reports weight-read GB/s, so the worst-off-roofline
//! default is picked from the production route, not a generic kernel.
//!
//! RUN (GPU):
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 \
//!   cargo test --release -p grim-backend-rocm --test kq_prod_m1_sweep -- --nocapture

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

#[test]
fn kq_prod_m1_sweep() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    }
    let _lock = gpu_test_lock();
    let dev = RocmDevice::try_new(0).expect("device 0");
    let (k, n) = (4096usize, 16384usize);
    for &m in &[1usize, 2, 8, 64, 256] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i % 37) as f32 - 18.0) * 0.017)
            .collect();
        let a_st = upload(&dev, &f32_bytes(&a), ArithType::F32, Shape::new(vec![m, k]));
        let out = upload(
            &dev,
            &vec![0u8; m * n * 4],
            ArithType::F32,
            Shape::new(vec![m * n]),
        );
        let a_r = as_rocm(a_st.as_ref()).expect("rocm");
        let o_r = as_rocm(out.as_ref()).expect("rocm");

        for &(tag, blk) in &[
            ("q2k", 84usize),
            ("q3k", 110),
            ("q4k", 144),
            ("q5k", 176),
            ("q6k", 210),
        ] {
            let mut b = lcg(n * (k / 256) * blk, 11);
            for blkk in b.chunks_exact_mut(blk) {
                blkk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
            }
            let b_st = upload(&dev, &b, ArithType::U8, Shape::new(vec![n * k]));
            let b_r = as_rocm(b_st.as_ref()).expect("rocm");
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                match tag {
                    "q2k" => dev.launch_fused_dequant_gemm_q2k_for_ab(a_r, b_r, o_r, m, n, k),
                    "q3k" => dev.launch_fused_dequant_gemm_q3k_for_ab(a_r, b_r, o_r, m, n, k),
                    "q4k" => dev.launch_fused_dequant_gemm_q4k_for_ab(a_r, b_r, o_r, m, n, k),
                    "q5k" => dev.launch_fused_dequant_gemm_q5k_for_ab(a_r, b_r, o_r, m, n, k),
                    "q6k" => dev.launch_fused_dequant_gemm_q6k_for_ab(a_r, b_r, o_r, m, n, k),
                    _ => unreachable!(),
                }
                .expect("launch");
                dev.synchronize();
                best = best.min(t.elapsed().as_secs_f64() * 1e6);
            }
            let w_bytes = (n * (k / 256) * blk) as f64;
            let flops = 2.0 * m as f64 * n as f64 * k as f64;
            eprintln!(
                "[kq] m={m:<4} {tag:<4} {best:9.1} us  {:.1} GB/s  {:.3} TF/s",
                w_bytes / best / 1e3,
                flops / best / 1e6
            );
        }

        // Q8_0 has no pub launcher; drive its production kernel by name (cols=1).
        let blk = 34usize;
        let mut b = lcg(n * (k / 32) * blk, 11);
        for blkk in b.chunks_exact_mut(blk) {
            blkk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
        }
        let b_st = upload(&dev, &b, ArithType::U8, Shape::new(vec![n * k]));
        let b_r = as_rocm(b_st.as_ref()).expect("rocm");
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            dev.launch_fused_deq_gemm_simple_block_for_ab(
                "grim_fused_dequant_gemm_q8_0",
                a_r,
                b_r,
                o_r,
                m,
                n,
                k,
                256,
            )
            .expect("q8_0");
            dev.synchronize();
            best = best.min(t.elapsed().as_secs_f64() * 1e6);
        }
        let w_bytes = (n * (k / 32) * blk) as f64;
        let flops = 2.0 * m as f64 * n as f64 * k as f64;
        eprintln!(
            "[kq] m={m:<4} q8_0 {best:9.1} us  {:.1} GB/s  {:.3} TF/s",
            w_bytes / best / 1e3,
            flops / best / 1e6
        );
    }
}
