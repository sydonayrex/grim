//! Can the LDS-staged IQ2_XS kernel (`grim_dot4_iq2xs_q81_gemv_rows_r2`, which
//! preloads the 512-entry codebook into shared memory) serve M=1, where the
//! production kernel `grim_dot4_iq2xs_q81_gemv` reads the codebook from global
//! memory? The L0 sweep put IQ2_XS at ~58 GB/s at M=1 (9% of the DRAM peak).
//!
//! Gate: BITWISE equal output at M=1, then a same-session paired A/B.
//!
//! RUN (GPU):
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 \
//!   cargo test --release -p grim-backend-rocm --test iq2xs_rows_r2_at_m1 -- --nocapture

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
fn rows_r2_at_m1_is_bitwise_equal_and_bench() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    }
    let _lock = gpu_test_lock();
    let dev = RocmDevice::try_new(0).expect("device 0");
    let (k, n, m) = (4096usize, 16384usize, 1usize);
    let a = upload(
        &dev,
        &lcg(m * k / 32 * 36, 7),
        ArithType::U8,
        Shape::new(vec![m * k]),
    );
    let b = upload(
        &dev,
        &lcg(n * k / 256 * 74, 11),
        ArithType::U8,
        Shape::new(vec![n * k]),
    );
    let out_m1 = upload(
        &dev,
        &vec![0u8; m * n * 4],
        ArithType::F32,
        Shape::new(vec![m * n]),
    );
    let out_r2 = upload(
        &dev,
        &vec![0u8; m * n * 4],
        ArithType::F32,
        Shape::new(vec![m * n]),
    );
    let (a_r, b_r) = (
        as_rocm(a.as_ref()).expect("rocm"),
        as_rocm(b.as_ref()).expect("rocm"),
    );
    let o1 = as_rocm(out_m1.as_ref()).expect("rocm");
    let o2 = as_rocm(out_r2.as_ref()).expect("rocm");

    dev.launch_dot4_iq2xs_q81_gemv_for_ab(a_r, b_r, o1, m, n, k)
        .expect("m1 kernel");
    dev.launch_dot4_iq2xs_q81_gemv_rows_r2_for_ab(a_r, b_r, o2, m, n, k)
        .expect("rows_r2 kernel");
    dev.synchronize();
    let v1 = o1.copy_to_host().expect("read m1");
    let v2 = o2.copy_to_host().expect("read r2");
    let mut mism = 0usize;
    for (x, y) in v1.chunks_exact(4).zip(v2.chunks_exact(4)) {
        if x != y {
            mism += 1;
        }
    }
    eprintln!("[iq2xs-m1] mismatches={mism} of {}", n);
    assert_eq!(
        mism, 0,
        "rows_r2 must be bitwise equal to the M=1 kernel at M=1"
    );

    let mut best_m1 = f64::MAX;
    let mut best_r2 = f64::MAX;
    for _ in 0..5 {
        let t = std::time::Instant::now();
        for _ in 0..20 {
            dev.launch_dot4_iq2xs_q81_gemv_for_ab(a_r, b_r, o1, m, n, k)
                .expect("m1");
        }
        dev.synchronize();
        best_m1 = best_m1.min(t.elapsed().as_secs_f64() * 1e6 / 20.0);
        let t = std::time::Instant::now();
        for _ in 0..20 {
            dev.launch_dot4_iq2xs_q81_gemv_rows_r2_for_ab(a_r, b_r, o2, m, n, k)
                .expect("r2");
        }
        dev.synchronize();
        best_r2 = best_r2.min(t.elapsed().as_secs_f64() * 1e6 / 20.0);
    }
    let w_bytes = (n * k / 256 * 74) as f64;
    eprintln!(
        "[iq2xs-m1-ab] m1={best_m1:9.1} us ({:.1} GB/s)  rows_r2={best_r2:9.1} us ({:.1} GB/s)  ratio={:.2}",
        w_bytes / best_m1 / 1e3,
        w_bytes / best_r2 / 1e3,
        best_m1 / best_r2
    );
}
