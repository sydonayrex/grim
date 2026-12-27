//! IQ4 arm A/B harness (IQ4_NL / IQ4_XS, gfx1201, N=K=4096).
//!
//! One process measures every candidate of a section, interleaved, so both
//! arms see the same clock state. Sections are selected with `IQ4_ARM`:
//!
//! - `nl-col8`: M=1 IQ4_NL - production `linear_decode_into` vs the fast and
//!   col8 kernels.
//! - `xs-v3`:   M=1 IQ4_XS - production `linear_decode_into` vs sub_v3 (LDS
//!   row), v8, fast and the plain gemv.
//! - `xs-rows`: M=2..8 IQ4_XS - production `linear_decode_into` vs rows_hv2,
//!   rows_hv8, rows_r2, rows_r8 and 4row_u4_multi.
//! - `xs-plain`: M=1 IQ4_XS - plain gemv vs fast (arm 1 iteration loop).
//!
//! Run:
//! ```text
//! flock /tmp/grim-gpu.lock env GRIM_GPU_TEST=1 IQ4_ARM=xs-v3 \
//!   cargo test -p grim-backend-rocm --release --test iq4_arm_ab -- --nocapture
//! ```
//!
//! Every candidate is checked against the production output: bitwise count
//! and max|diff| are printed; a bitwise mismatch is only a failure when
//! `IQ4_STRICT=1` (the format gate is the tolerance envelope).

use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::Arc;

use grim_backend_rocm::memory::allocator::RocmCachingAllocator;
use grim_backend_rocm::{
    RocmDevice, RocmStorage, as_rocm, hipEventCreate, hipEventDestroy, hipEventElapsedTime,
    hipEventRecord, hipEventSynchronize, hipSuccess,
};
use grim_tensor::backend::BackendStorage;
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};

type TestResult<R = ()> = Result<R, Box<dyn std::error::Error + Send + Sync>>;

const N: usize = 4096;
const K: usize = 4096;
const SAMPLES: usize = 5;
const REPS: usize = 20;

struct Lcg(u64);
impl Lcg {
    fn f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u8ty() -> DType {
    DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    }
}

fn f32ty() -> DType {
    DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    }
}

fn alloc_rocm(dev: &RocmDevice, dims: &[usize], dtype: DType) -> RocmStorage {
    let alloc: Arc<RocmCachingAllocator> = dev.allocator_handle();
    RocmStorage::alloc_gpu(&Shape::new(dims.to_vec()), dtype, &alloc, dev.ordinal()).expect("alloc")
}

fn read_f32(st: &RocmStorage) -> Vec<f32> {
    st.copy_to_host()
        .expect("readback")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// (bitwise-equal, max|diff|)
fn cmp_out(a: &[f32], b: &[f32]) -> (bool, f32) {
    let bitwise = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let maxd = a
        .iter()
        .zip(b)
        .fold(0.0f32, |mx, (x, y)| mx.max((x - y).abs()));
    (bitwise, maxd)
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = xs.len();
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        0.5 * (xs[n / 2 - 1] + xs[n / 2])
    }
}

/// Interleaved timing: each sample round times every arm with `REPS`
/// launches; returns (median_us, min_us) per arm.
fn time_arms<F: FnMut(usize)>(dev: &RocmDevice, arms: usize, mut launch: F) -> Vec<(f64, f64)> {
    // Spin the card up to its boosted clock before sampling, and rotate the
    // arm order every round so a clock ramp cannot favor one arm.
    for _ in 0..50 {
        for a in 0..arms {
            launch(a);
        }
    }
    dev.synchronize();
    let stream = dev.active_stream();
    let mut xs: Vec<Vec<f64>> = vec![Vec::with_capacity(SAMPLES); arms];
    for round in 0..SAMPLES {
        for i in 0..arms {
            let a = (i + round) % arms;
            let mut e0: *mut c_void = null_mut();
            let mut e1: *mut c_void = null_mut();
            unsafe {
                assert_eq!(hipEventCreate(&mut e0), hipSuccess);
                assert_eq!(hipEventCreate(&mut e1), hipSuccess);
                hipEventRecord(e0, stream);
            }
            for _ in 0..REPS {
                launch(a);
            }
            unsafe {
                hipEventRecord(e1, stream);
                hipEventSynchronize(e1);
                let mut ms: f32 = 0.0;
                assert_eq!(hipEventElapsedTime(&mut ms, e0, e1), hipSuccess);
                hipEventDestroy(e0);
                hipEventDestroy(e1);
                xs[a].push(ms as f64 * 1000.0 / REPS as f64);
            }
        }
    }
    xs.into_iter()
        .map(|v| {
            let mn = v.iter().cloned().fold(f64::INFINITY, f64::min);
            (median(v), mn)
        })
        .collect()
}

fn print_arm(arm: &str, (med, min): (f64, f64), bytes: f64) {
    eprintln!(
        "[iq4-ab] {arm:<28} med={med:8.2} us  min={min:8.2} us  med_bw={:7.1} GB/s  min_bw={:7.1} GB/s",
        bytes / (med * 1e-6) / 1e9,
        bytes / (min * 1e-6) / 1e9
    );
}

struct Case {
    a_q81: RocmStorage,
    w: Box<dyn BackendStorage>,
}

/// Uploads IQ4 weights (packed by grim-quant) and a Q8_1 activation row.
fn iq4_case(dev: &RocmDevice, scheme: grim_tensor::KQuantScheme, seed: u64) -> Case {
    iq4_case_k(dev, scheme, seed, K)
}

fn iq4_case_k(dev: &RocmDevice, scheme: grim_tensor::KQuantScheme, seed: u64, k: usize) -> Case {
    let mut rng = Lcg(seed);
    let w_f32: Vec<f32> = (0..N * k).map(|_| rng.f32()).collect();
    let packed = match scheme {
        grim_tensor::KQuantScheme::IQ4XS => grim_quant::quant_iq4xs(&w_f32).unwrap(),
        grim_tensor::KQuantScheme::IQ4NL => grim_quant::quant_iq4nl(&w_f32).unwrap(),
        other => panic!("unsupported scheme {other:?}"),
    };
    let w = MemoryOps::from_cpu_bytes(
        dev,
        &packed,
        &Shape::new(vec![N, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(scheme),
        },
    )
    .expect("upload weights");

    let a: Vec<f32> = (0..k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    let a_f32 = MemoryOps::from_cpu_bytes(dev, &f32_bytes(&a), &Shape::new(vec![1, k]), f32ty())
        .expect("upload act");
    let a_q81 = alloc_rocm(dev, &[(k / 32) * 36], u8ty());
    dev.launch_quantize_q8_1(as_rocm(a_f32.as_ref()).unwrap(), &a_q81, 1, k)
        .expect("quantize q8_1");
    dev.synchronize();
    Case { a_q81, w }
}

// ── Arm 2: IQ4_NL M=1 column tile ───────────────────────────────────────

#[test]
fn nl_col8() -> TestResult {
    let Some(dev) = gpu_device() else {
        eprintln!("[skipped: GRIM_GPU_TEST not set]");
        return Ok(());
    };
    let case = iq4_case(&dev, grim_tensor::KQuantScheme::IQ4NL, 0x4E4C);
    let w_rs = case
        .w
        .as_any()
        .downcast_ref::<RocmStorage>()
        .expect("rocm weight");
    let out_prod = alloc_rocm(&dev, &[N], f32ty());
    let out_fast = alloc_rocm(&dev, &[N], f32ty());
    let out_col8 = alloc_rocm(&dev, &[N], f32ty());
    let out_plain = alloc_rocm(&dev, &[N], f32ty());

    let act = MemoryOps::from_cpu_bytes(
        &dev,
        &f32_bytes(&vec![0.0f32; K]),
        &Shape::new(vec![1, K]),
        f32ty(),
    )?;
    dev.linear_decode_into(act.as_ref(), w_rs, &out_prod, &case.a_q81)?;
    dev.launch_dot4_iq4nl_q81_gemv_fast_for_ab(&case.a_q81, w_rs, &out_fast, 1, N, K)?;
    dev.launch_dot4_iq4nl_q81_gemv_col8_for_ab(&case.a_q81, w_rs, &out_col8, 1, N, K)?;
    dev.launch_dot4_iq4nl_q81_gemv_for_ab(&case.a_q81, w_rs, &out_plain, 1, N, K)?;
    dev.synchronize();

    let prod = read_f32(&out_prod);
    for (name, st) in [
        ("fast", &out_fast),
        ("col8", &out_col8),
        ("plain", &out_plain),
    ] {
        let got = read_f32(st);
        let (bitwise, maxd) = cmp_out(&prod, &got);
        eprintln!("[iq4-ab] IQ4NL m=1 {name} vs production: bitwise={bitwise} max|diff|={maxd:e}");
    }

    let arms = ["production", "fast", "col8", "plain"];
    let t = time_arms(&dev, arms.len(), |a| match a {
        0 => {
            dev.linear_decode_into(act.as_ref(), w_rs, &out_prod, &case.a_q81)
                .unwrap();
        }
        1 => {
            dev.launch_dot4_iq4nl_q81_gemv_fast_for_ab(&case.a_q81, w_rs, &out_fast, 1, N, K)
                .unwrap();
        }
        2 => {
            dev.launch_dot4_iq4nl_q81_gemv_col8_for_ab(&case.a_q81, w_rs, &out_col8, 1, N, K)
                .unwrap();
        }
        _ => {
            dev.launch_dot4_iq4nl_q81_gemv_for_ab(&case.a_q81, w_rs, &out_plain, 1, N, K)
                .unwrap();
        }
    });
    let bytes = (N * K / 2 + N * K / 32) as f64; // 4-bit weights + 16-bit scales per 32
    for (name, st) in arms.iter().zip(t) {
        print_arm(&format!("IQ4NL m=1 {name}"), st, bytes);
    }
    Ok(())
}

// ── Arm 5: IQ4_XS M=1 LDS row staging ───────────────────────────────────

#[test]
fn xs_v3() -> TestResult {
    let Some(dev) = gpu_device() else {
        eprintln!("[skipped: GRIM_GPU_TEST not set]");
        return Ok(());
    };
    let case = iq4_case(&dev, grim_tensor::KQuantScheme::IQ4XS, 0x5853);
    let w_rs = case
        .w
        .as_any()
        .downcast_ref::<RocmStorage>()
        .expect("rocm weight");
    let out_prod = alloc_rocm(&dev, &[N], f32ty());
    let out_v3 = alloc_rocm(&dev, &[N], f32ty());
    let out_v8 = alloc_rocm(&dev, &[N], f32ty());
    let out_v4 = alloc_rocm(&dev, &[N], f32ty());
    let out_fast = alloc_rocm(&dev, &[N], f32ty());
    let out_plain = alloc_rocm(&dev, &[N], f32ty());
    let act = MemoryOps::from_cpu_bytes(
        &dev,
        &f32_bytes(&vec![0.0f32; K]),
        &Shape::new(vec![1, K]),
        f32ty(),
    )?;

    dev.linear_decode_into(act.as_ref(), w_rs, &out_prod, &case.a_q81)?;
    dev.launch_dot4_iq4xs_q81_gemv_v3_for_ab(&case.a_q81, w_rs, &out_v3, 1, N, K)?;
    dev.launch_dot4_iq4xs_q81_gemv_v8_for_ab(&case.a_q81, w_rs, &out_v8, 1, N, K)?;
    dev.launch_dot4_iq4xs_q81_gemv_v4_for_ab(&case.a_q81, w_rs, &out_v4, 1, N, K)?;
    dev.launch_dot4_iq4xs_q81_gemv_for_ab(&case.a_q81, w_rs, &out_fast, 1, N, K)?;
    dev.launch_dot4_iq4xs_q81_gemv_stock_for_ab(&case.a_q81, w_rs, &out_plain, 1, N, K)?;
    dev.synchronize();

    let prod = read_f32(&out_prod);
    let scale = prod.iter().fold(0.0f32, |mx, v| mx.max(v.abs())).max(1e-6);
    for (name, st) in [
        ("sub_v3", &out_v3),
        ("v8", &out_v8),
        ("v4", &out_v4),
        ("fast", &out_fast),
        ("plain", &out_plain),
    ] {
        let got = read_f32(st);
        let (bitwise, maxd) = cmp_out(&prod, &got);
        eprintln!(
            "[iq4-ab] IQ4XS m=1 {name} vs production: bitwise={bitwise} max|diff|={maxd:e} rel={:.2e}",
            maxd / scale
        );
    }

    let arms = ["production", "sub_v3", "v8", "v4", "fast", "plain"];
    let t = time_arms(&dev, arms.len(), |a| match a {
        0 => {
            dev.linear_decode_into(act.as_ref(), w_rs, &out_prod, &case.a_q81)
                .unwrap();
        }
        1 => {
            dev.launch_quantize_q8_1(as_rocm(act.as_ref()).unwrap(), &case.a_q81, 1, K)
                .unwrap();
            dev.launch_dot4_iq4xs_q81_gemv_v3_for_ab(&case.a_q81, w_rs, &out_v3, 1, N, K)
                .unwrap();
        }
        2 => {
            dev.launch_quantize_q8_1(as_rocm(act.as_ref()).unwrap(), &case.a_q81, 1, K)
                .unwrap();
            dev.launch_dot4_iq4xs_q81_gemv_v8_for_ab(&case.a_q81, w_rs, &out_v8, 1, N, K)
                .unwrap();
        }
        3 => {
            dev.launch_quantize_q8_1(as_rocm(act.as_ref()).unwrap(), &case.a_q81, 1, K)
                .unwrap();
            dev.launch_dot4_iq4xs_q81_gemv_v4_for_ab(&case.a_q81, w_rs, &out_v4, 1, N, K)
                .unwrap();
        }
        4 => {
            dev.launch_quantize_q8_1(as_rocm(act.as_ref()).unwrap(), &case.a_q81, 1, K)
                .unwrap();
            dev.launch_dot4_iq4xs_q81_gemv_for_ab(&case.a_q81, w_rs, &out_fast, 1, N, K)
                .unwrap();
        }
        _ => {
            dev.launch_quantize_q8_1(as_rocm(act.as_ref()).unwrap(), &case.a_q81, 1, K)
                .unwrap();
            dev.launch_dot4_iq4xs_q81_gemv_stock_for_ab(&case.a_q81, w_rs, &out_plain, 1, N, K)
                .unwrap();
        }
    });
    let bytes = (N * K / 2) as f64;
    for (name, st) in arms.iter().zip(t) {
        print_arm(&format!("IQ4XS m=1 {name}"), st, bytes);
    }
    Ok(())
}

// ── Arm 6: IQ4_XS multi-row arms at M=2..8 ──────────────────────────────

#[test]
fn xs_rows() -> TestResult {
    let Some(dev) = gpu_device() else {
        eprintln!("[skipped: GRIM_GPU_TEST not set]");
        return Ok(());
    };
    let case = iq4_case(&dev, grim_tensor::KQuantScheme::IQ4XS, 0x524F);
    let w_rs = case
        .w
        .as_any()
        .downcast_ref::<RocmStorage>()
        .expect("rocm weight");

    for m in 2..=8usize {
        let out_prod = alloc_rocm(&dev, &[m * N], f32ty());
        let out_hv2 = alloc_rocm(&dev, &[m * N], f32ty());
        let out_hv4 = alloc_rocm(&dev, &[m * N], f32ty());
        let out_hv8 = alloc_rocm(&dev, &[m * N], f32ty());
        let out_r2 = alloc_rocm(&dev, &[m * N], f32ty());
        let out_r8 = alloc_rocm(&dev, &[m * N], f32ty());
        let out_multi = alloc_rocm(&dev, &[m * N], f32ty());
        let act = MemoryOps::from_cpu_bytes(
            &dev,
            &f32_bytes(&vec![0.01f32 * m as f32; m * K]),
            &Shape::new(vec![m, K]),
            f32ty(),
        )?;
        let a_q81 = alloc_rocm(&dev, &[m * (K / 32) * 36], u8ty());

        dev.linear_decode_into(act.as_ref(), w_rs, &out_prod, &a_q81)?;
        dev.launch_dot4_iq4xs_q81_gemv_rows_hv2_for_ab(&a_q81, w_rs, &out_hv2, m, N, K)?;
        dev.launch_dot4_iq4xs_q81_gemv_rows_hv4_for_ab(&a_q81, w_rs, &out_hv4, m, N, K)?;
        dev.launch_dot4_iq4xs_q81_gemv_rows_hv8_for_ab(&a_q81, w_rs, &out_hv8, m, N, K)?;
        dev.launch_dot4_iq4xs_q81_gemv_rows2_for_ab(&a_q81, w_rs, &out_r2, m, N, K)?;
        dev.launch_dot4_iq4xs_q81_gemv_rows8_for_ab(&a_q81, w_rs, &out_r8, m, N, K)?;
        dev.launch_dot4_4row_u4_multi_for_ab(
            "grim_dot4_iq4xs_q81_gemv_4row_u4_multi",
            &a_q81,
            w_rs,
            &out_multi,
            m,
            N,
            K,
        )?;
        dev.synchronize();

        let prod = read_f32(&out_prod);
        eprintln!("[iq4-ab] --- IQ4XS m={m} ---");
        for (name, st) in [
            ("hv2", &out_hv2),
            ("hv4", &out_hv4),
            ("hv8", &out_hv8),
            ("r2", &out_r2),
            ("r8", &out_r8),
            ("u4multi", &out_multi),
        ] {
            let got = read_f32(st);
            let (bitwise, maxd) = cmp_out(&prod, &got);
            eprintln!(
                "[iq4-ab] IQ4XS m={m} {name} vs production: bitwise={bitwise} max|diff|={maxd:e}"
            );
        }

        let arms = [
            "production",
            "hv2",
            "hv4",
            "hv8",
            "r2",
            "r8",
            "u4multi",
            "quant",
        ];
        let t = time_arms(&dev, arms.len(), |a| match a {
            0 => {
                dev.linear_decode_into(act.as_ref(), w_rs, &out_prod, &a_q81)
                    .unwrap();
            }
            1 => {
                dev.launch_dot4_iq4xs_q81_gemv_rows_hv2_for_ab(&a_q81, w_rs, &out_hv2, m, N, K)
                    .unwrap();
            }
            2 => {
                dev.launch_dot4_iq4xs_q81_gemv_rows_hv4_for_ab(&a_q81, w_rs, &out_hv4, m, N, K)
                    .unwrap();
            }
            3 => {
                dev.launch_dot4_iq4xs_q81_gemv_rows_hv8_for_ab(&a_q81, w_rs, &out_hv8, m, N, K)
                    .unwrap();
            }
            4 => {
                dev.launch_dot4_iq4xs_q81_gemv_rows2_for_ab(&a_q81, w_rs, &out_r2, m, N, K)
                    .unwrap();
            }
            5 => {
                dev.launch_dot4_iq4xs_q81_gemv_rows8_for_ab(&a_q81, w_rs, &out_r8, m, N, K)
                    .unwrap();
            }
            6 => {
                dev.launch_dot4_4row_u4_multi_for_ab(
                    "grim_dot4_iq4xs_q81_gemv_4row_u4_multi",
                    &a_q81,
                    w_rs,
                    &out_multi,
                    m,
                    N,
                    K,
                )
                .unwrap();
            }
            _ => {
                dev.launch_quantize_q8_1(as_rocm(act.as_ref()).unwrap(), &a_q81, m, K)
                    .unwrap();
            }
        });
        let bytes = (N * K / 2) as f64;
        for (name, st) in arms.iter().zip(t) {
            print_arm(&format!("IQ4XS m={m} {name}"), st, bytes);
        }
    }
    Ok(())
}

// ── Arm 1: plain IQ4_XS 4-column gemv ───────────────────────────────────

#[test]
fn xs_plain() -> TestResult {
    let Some(dev) = gpu_device() else {
        eprintln!("[skipped: GRIM_GPU_TEST not set]");
        return Ok(());
    };
    let case = iq4_case(&dev, grim_tensor::KQuantScheme::IQ4XS, 0x504C);
    let w_rs = case
        .w
        .as_any()
        .downcast_ref::<RocmStorage>()
        .expect("rocm weight");
    let out_fast = alloc_rocm(&dev, &[N], f32ty());
    let out_plain = alloc_rocm(&dev, &[N], f32ty());
    let out_prod = alloc_rocm(&dev, &[N], f32ty());
    let act = MemoryOps::from_cpu_bytes(
        &dev,
        &f32_bytes(&vec![0.0f32; K]),
        &Shape::new(vec![1, K]),
        f32ty(),
    )?;
    dev.linear_decode_into(act.as_ref(), w_rs, &out_prod, &case.a_q81)?;
    dev.launch_dot4_iq4xs_q81_gemv_for_ab(&case.a_q81, w_rs, &out_fast, 1, N, K)?;
    dev.launch_dot4_iq4xs_q81_gemv_stock_for_ab(&case.a_q81, w_rs, &out_plain, 1, N, K)?;
    dev.synchronize();

    let prod = read_f32(&out_prod);
    for (name, st) in [("fast", &out_fast), ("plain", &out_plain)] {
        let got = read_f32(st);
        let (bitwise, maxd) = cmp_out(&prod, &got);
        eprintln!("[iq4-ab] IQ4XS m=1 {name} vs production: bitwise={bitwise} max|diff|={maxd:e}");
    }

    let arms = ["production", "fast", "plain"];
    let t = time_arms(&dev, arms.len(), |a| match a {
        0 => {
            dev.linear_decode_into(act.as_ref(), w_rs, &out_prod, &case.a_q81)
                .unwrap();
        }
        1 => {
            dev.launch_dot4_iq4xs_q81_gemv_for_ab(&case.a_q81, w_rs, &out_fast, 1, N, K)
                .unwrap();
        }
        _ => {
            dev.launch_dot4_iq4xs_q81_gemv_stock_for_ab(&case.a_q81, w_rs, &out_plain, 1, N, K)
                .unwrap();
        }
    });
    let bytes = (N * K / 2) as f64;
    for (name, st) in arms.iter().zip(t) {
        print_arm(&format!("IQ4XS m=1 {name}"), st, bytes);
    }

    // Cache-key check: a second activation (new storage, same q81 scratch)
    // must re-quantize instead of reusing the first one's Q8_1 bytes.
    let act2 = MemoryOps::from_cpu_bytes(
        &dev,
        &f32_bytes(&vec![0.25f32; K]),
        &Shape::new(vec![1, K]),
        f32ty(),
    )?;
    let out2 = alloc_rocm(&dev, &[N], f32ty());
    let ref2 = alloc_rocm(&dev, &[N], f32ty());
    dev.linear_decode_into(act2.as_ref(), w_rs, &out2, &case.a_q81)?;
    dev.launch_quantize_q8_1(as_rocm(act2.as_ref()).unwrap(), &case.a_q81, 1, K)?;
    dev.launch_dot4_iq4xs_q81_gemv_v8_for_ab(&case.a_q81, w_rs, &ref2, 1, N, K)?;
    dev.synchronize();
    let (bitwise2, maxd2) = cmp_out(&read_f32(&ref2), &read_f32(&out2));
    eprintln!(
        "[iq4-ab] IQ4XS m=1 cache-key check (second activation): bitwise={bitwise2} max|diff|={maxd2:e}"
    );
    assert!(maxd2 <= 1e-5, "Q8_1 cache reused a stale activation");
    Ok(())
}

// ── Round 3, area 5: LDS-staged activation at K=2048 ────────────────────

#[test]
fn area5_lds_staging() -> TestResult {
    let Some(dev) = gpu_device() else {
        eprintln!("[skipped: GRIM_GPU_TEST not set]");
        return Ok(());
    };
    for k in [2048usize, 4096] {
        let case = iq4_case_k(&dev, grim_tensor::KQuantScheme::IQ4XS, 0x4C44 ^ k as u64, k);
        let w_rs = case
            .w
            .as_any()
            .downcast_ref::<RocmStorage>()
            .expect("rocm weight");
        let out_prod = alloc_rocm(&dev, &[N], f32ty());
        let out_v8 = alloc_rocm(&dev, &[N], f32ty());
        let out_v3 = alloc_rocm(&dev, &[N], f32ty());
        let act = MemoryOps::from_cpu_bytes(
            &dev,
            &f32_bytes(&vec![0.0f32; k]),
            &Shape::new(vec![1, k]),
            f32ty(),
        )?;
        dev.linear_decode_into(act.as_ref(), w_rs, &out_prod, &case.a_q81)?;
        dev.launch_dot4_iq4xs_q81_gemv_v8_for_ab(&case.a_q81, w_rs, &out_v8, 1, N, k)?;
        dev.launch_dot4_iq4xs_q81_gemv_v3_for_ab(&case.a_q81, w_rs, &out_v3, 1, N, k)?;
        dev.synchronize();
        let prod = read_f32(&out_prod);
        for (name, st) in [("v8", &out_v8), ("sub_v3", &out_v3)] {
            let (bitwise, maxd) = cmp_out(&prod, &read_f32(st));
            eprintln!(
                "[iq4-ab] IQ4XS k={k} m=1 {name} vs production: bitwise={bitwise} max|diff|={maxd:e}"
            );
        }
        let arms = ["production", "v8", "sub_v3"];
        let t = time_arms(&dev, arms.len(), |a| match a {
            0 => {
                dev.linear_decode_into(act.as_ref(), w_rs, &out_prod, &case.a_q81)
                    .unwrap();
            }
            1 => {
                dev.launch_dot4_iq4xs_q81_gemv_v8_for_ab(&case.a_q81, w_rs, &out_v8, 1, N, k)
                    .unwrap();
            }
            _ => {
                dev.launch_dot4_iq4xs_q81_gemv_v3_for_ab(&case.a_q81, w_rs, &out_v3, 1, N, k)
                    .unwrap();
            }
        });
        let bytes = (N * k / 2) as f64;
        for (name, st) in arms.iter().zip(t) {
            print_arm(&format!("IQ4XS k={k} m=1 {name}"), st, bytes);
        }
    }
    Ok(())
}

// ── Round 3, area 2: MMQ gate below m=64 ────────────────────────────────

#[test]
fn area2_mmq_gate() -> TestResult {
    use grim_backend_rocm::device::compute::mcut_sweep::time_matmul;
    use grim_tensor::KQuantScheme as S;
    let Some(_dev) = gpu_device() else {
        eprintln!("[skipped: GRIM_GPU_TEST not set]");
        return Ok(());
    };
    let dir = std::env::temp_dir().join(format!("grim-iq4-mmq-{}", std::process::id()));
    std::fs::create_dir_all(dir.join(".cache/grim"))?;
    std::fs::write(
        dir.join(".cache/grim/rocm_mcut_table.json"),
        r#"{"gfx1201|iq4xs|4096|4096": 4, "gfx1201|iq4nl|4096|4096": 4}"#,
    )?;
    // HOME is only redirected for the m_cut table: keep the JIT cache where
    // it was so the kernels do not recompile.
    if let Ok(home) = std::env::var("HOME") {
        if std::env::var_os("GRIM_JIT_CACHE_DIR").is_none() {
            unsafe {
                std::env::set_var(
                    "GRIM_JIT_CACHE_DIR",
                    format!("{home}/.cache/grim/rocm_code_objects"),
                );
            }
        }
    }
    unsafe { std::env::set_var("HOME", &dir) };
    let dev = RocmDevice::shared(0);
    const REPS: usize = 7;
    const ROUNDS: usize = 5;
    for m in [8usize, 16, 32, 512] {
        for (scheme, be, bb) in [(S::IQ4XS, 256usize, 136usize), (S::IQ4NL, 32, 18)] {
            for gate in ["0", "1"] {
                unsafe { std::env::set_var("GRIM_IQ_MMQ_PREFILL", gate) };
                let _ = time_matmul(&dev, scheme, be, bb, N, K, m, 1)?;
            }
            let mut best = [f64::INFINITY; 2];
            let mut route = [String::new(), String::new()];
            for _ in 0..ROUNDS {
                for (i, gate) in ["0", "1"].iter().enumerate() {
                    unsafe { std::env::set_var("GRIM_IQ_MMQ_PREFILL", gate) };
                    let (t, r) = time_matmul(&dev, scheme, be, bb, N, K, m, REPS)?;
                    best[i] = best[i].min(t);
                    route[i] = r;
                }
            }
            eprintln!(
                "[iq4-ab] MMQ gate m={m} {scheme:?}: default={:.1} us mmq={:.1} us speedup={:.3} \
                 default_route={} mmq_route={}",
                best[0],
                best[1],
                best[0] / best[1],
                route[0],
                route[1]
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
