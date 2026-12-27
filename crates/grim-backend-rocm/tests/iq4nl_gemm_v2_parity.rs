//! IQ4_NL fused-dequant GEMM v2 parity and A/B against the production kernel.
//!
//! v2 only hoists work (per-block scale, one qs byte read per two elements, the
//! codebook in LDS); the accumulation order and arithmetic are the original's,
//! so every output element must be BITWISE equal.
//!
//! RUN (GPU):
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 \
//!   cargo test --release -p grim-backend-rocm --test iq4nl_gemm_v2_parity -- --nocapture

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

/// IQ4_NL bank bytes with a pinned small f16 scale header (0x2400 = 2^-6)
/// so both kernels decode finite values.
fn iq4nl_bank(n_cols: usize, k: usize, seed: u64) -> Vec<u8> {
    let blocks = k / 32;
    let mut b = lcg(n_cols * blocks * 18, seed);
    for blk in b.chunks_exact_mut(18) {
        blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
    }
    b
}

#[test]
fn iq4nl_gemm_v2_is_bitwise_equal() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    }
    let _lock = gpu_test_lock();
    let dev = RocmDevice::try_new(0).expect("device 0");
    let k = 512usize;
    for &(m, n) in &[(1usize, 64usize), (8, 64), (64, 256)] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i % 37) as f32 - 18.0) * 0.017)
            .collect();
        let a_st = upload(&dev, &f32_bytes(&a), ArithType::F32, Shape::new(vec![m, k]));
        let b_st = upload(
            &dev,
            &iq4nl_bank(n, k, 11),
            ArithType::U8,
            Shape::new(vec![n * k]),
        );
        let out_old = upload(
            &dev,
            &vec![0u8; m * n * 4],
            ArithType::F32,
            Shape::new(vec![m * n]),
        );
        let out_new = upload(
            &dev,
            &vec![0u8; m * n * 4],
            ArithType::F32,
            Shape::new(vec![m * n]),
        );
        dev.launch_fused_deq_gemm_simple_block_for_ab(
            "grim_fused_dequant_gemm_iq4nl",
            as_rocm(a_st.as_ref()).expect("rocm"),
            as_rocm(b_st.as_ref()).expect("rocm"),
            as_rocm(out_old.as_ref()).expect("rocm"),
            m,
            n,
            k,
            256,
        )
        .expect("original kernel");
        dev.launch_fused_deq_gemm_simple_block_for_ab(
            "grim_fused_dequant_gemm_iq4nl_v2",
            as_rocm(a_st.as_ref()).expect("rocm"),
            as_rocm(b_st.as_ref()).expect("rocm"),
            as_rocm(out_new.as_ref()).expect("rocm"),
            m,
            n,
            k,
            256,
        )
        .expect("v2 kernel");
        dev.synchronize();
        let old = as_rocm(out_old.as_ref())
            .expect("rocm")
            .copy_to_host()
            .expect("read old");
        let new = as_rocm(out_new.as_ref())
            .expect("rocm")
            .copy_to_host()
            .expect("read new");
        let mut mism = 0usize;
        for (x, y) in old.chunks_exact(4).zip(new.chunks_exact(4)) {
            if x != y {
                mism += 1;
            }
        }
        eprintln!("[iq4nl-gemm-v2] m={m} n={n} k={k} mismatches={mism}");
        assert_eq!(mism, 0, "v2 must be bitwise equal at m={m} n={n}");
    }
}

/// Same-session paired A/B, min of 5 samples, N=16384 K=4096.
#[test]
#[ignore]
fn iq4nl_gemm_v2_vs_original_bench() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    }
    let _lock = gpu_test_lock();
    let dev = RocmDevice::try_new(0).expect("device 0");
    let (k, n) = (4096usize, 16384usize);
    let b_st = upload(
        &dev,
        &iq4nl_bank(n, k, 11),
        ArithType::U8,
        Shape::new(vec![n * k]),
    );
    for &m in &[1usize, 8, 64, 256] {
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
        let (a_r, b_r, o_r) = (
            as_rocm(a_st.as_ref()).expect("rocm"),
            as_rocm(b_st.as_ref()).expect("rocm"),
            as_rocm(out.as_ref()).expect("rocm"),
        );
        let mut best_old = f64::MAX;
        let mut best_new = f64::MAX;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            dev.launch_fused_deq_gemm_simple_block_for_ab(
                "grim_fused_dequant_gemm_iq4nl",
                a_r,
                b_r,
                o_r,
                m,
                n,
                k,
                256,
            )
            .expect("old");
            dev.synchronize();
            best_old = best_old.min(t.elapsed().as_secs_f64() * 1e6);
            let t = std::time::Instant::now();
            dev.launch_fused_deq_gemm_simple_block_for_ab(
                "grim_fused_dequant_gemm_iq4nl_v2",
                a_r,
                b_r,
                o_r,
                m,
                n,
                k,
                256,
            )
            .expect("v2");
            dev.synchronize();
            best_new = best_new.min(t.elapsed().as_secs_f64() * 1e6);
        }
        let flops = 2.0 * m as f64 * n as f64 * k as f64;
        eprintln!(
            "[iq4nl-gemm-ab] m={m:<4} old={best_old:10.1} us ({:.2} TF/s)  v2={best_new:10.1} us ({:.2} TF/s)  ratio={:.2}",
            flops / best_old / 1e6,
            flops / best_new / 1e6,
            best_old / best_new
        );
    }
}
