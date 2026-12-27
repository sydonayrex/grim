//! Tile-shape bakeoff for the IQ2_XS/IQ2_XXS LDS-tiled prefill GEMM.
//!
//! Production always launches the 64x16 `_ldstile` instantiation; the file
//! registers 128x16, 64x32, 64x64, K-outer 64x32/64x64 and register-blocked
//! 2x2/4x4 variants for each. This times every variant through the real
//! launcher at the prefill M ladder, checks each against the production tile
//! kernel bitwise, and prints TF/s so the winner can be wired.
//!
//! RUN (GPU):
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 \
//!   cargo test --release -p grim-backend-rocm --test iq2_tile_bakeoff -- --nocapture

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

fn bank(fmt: &str, n_cols: usize, k: usize, seed: u64) -> Vec<u8> {
    let (blk, bb) = if fmt == "iq2xs" {
        (256usize, 74usize)
    } else {
        (256usize, 80usize)
    };
    let blocks = k / blk;
    let mut b = lcg(n_cols * blocks * bb, seed);
    for blkk in b.chunks_exact_mut(bb) {
        blkk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
    }
    b
}

fn variants(fmt: &str) -> Vec<String> {
    let base = format!("grim_fused_dequant_gemm_{fmt}_ldstile");
    let mut v = vec![base.clone()];
    for suffix in [
        "_t128x16",
        "_t64x32",
        "_t64x64",
        "_kouter_t64x32",
        "_kouter_t64x64",
        "_rc2x2",
        "_rc4x4",
    ] {
        v.push(format!("{base}{suffix}"));
    }
    v
}

#[test]
fn iq2_tile_shape_bakeoff() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    }
    let _lock = gpu_test_lock();
    let dev = RocmDevice::try_new(0).expect("device 0");
    let (k, n) = (4096usize, 16384usize);
    for fmt in ["iq2xs", "iq2xxs"] {
        let b_st = upload(
            &dev,
            &bank(fmt, n, k, 11),
            ArithType::U8,
            Shape::new(vec![n * k]),
        );
        let b_r = as_rocm(b_st.as_ref()).expect("rocm");
        for &m in &[8usize, 16, 64, 128, 256] {
            let a: Vec<f32> = (0..m * k)
                .map(|i| ((i % 37) as f32 - 18.0) * 0.017)
                .collect();
            let a_st = upload(&dev, &f32_bytes(&a), ArithType::F32, Shape::new(vec![m, k]));
            let a_r = as_rocm(a_st.as_ref()).expect("rocm");
            let out_ref = upload(
                &dev,
                &vec![0u8; m * n * 4],
                ArithType::F32,
                Shape::new(vec![m * n]),
            );
            let out_var = upload(
                &dev,
                &vec![0u8; m * n * 4],
                ArithType::F32,
                Shape::new(vec![m * n]),
            );
            let o_ref = as_rocm(out_ref.as_ref()).expect("rocm");
            let o_var = as_rocm(out_var.as_ref()).expect("rocm");
            let names = variants(fmt);
            dev.launch_fused_dequant_gemm_iq_ldstile_for_ab(
                &names[0], a_r, b_r, None, o_ref, m, n, k,
            )
            .expect("base tile");
            dev.synchronize();
            let ref_out = o_ref.copy_to_host().expect("read ref");
            let flops = 2.0 * m as f64 * n as f64 * k as f64;
            for name in &names {
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let t = std::time::Instant::now();
                    dev.launch_fused_dequant_gemm_iq_ldstile_for_ab(
                        name, a_r, b_r, None, o_var, m, n, k,
                    )
                    .expect("variant tile");
                    dev.synchronize();
                    best = best.min(t.elapsed().as_secs_f64() * 1e6);
                }
                let got = o_var.copy_to_host().expect("read var");
                let mut mism = 0usize;
                for (x, y) in ref_out.chunks_exact(4).zip(got.chunks_exact(4)) {
                    if x != y {
                        mism += 1;
                    }
                }
                let short = name.rsplit("_ldstile").next().unwrap_or("");
                eprintln!(
                    "[iq2tile] {fmt:<6} m={m:<4} {short:<16} {best:9.1} us  {:.2} TF/s  mism={mism}",
                    flops / best / 1e6
                );
            }
        }
    }
}
