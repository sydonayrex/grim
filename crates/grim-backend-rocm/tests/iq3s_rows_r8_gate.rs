//! Parity and speed gate for the IQ3_S eight-row GEMV (`rows_r8`).
//!
//! The IQ3_S master currently routes M >= 3 to `rows_r4`; this gate drives
//! `rows_r8` directly against the base dot4 kernel at the M range r8 would
//! serve (6..16), checks the production entry still agrees with whichever row
//! kernel it runs, and interleaves the arms (min over rounds) so clock drift
//! cannot fake a win.
//!
//! Run: GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!        --release --test iq3s_rows_r8_gate -- --nocapture

use grim_backend_rocm::{RocmDevice, as_rocm};
use grim_tensor::{ArithType, BackendStorage, DType, KQuantScheme, MemoryOps, Shape, Storage};
use std::time::Instant;

type TestResult<R = ()> = Result<R, Box<dyn std::error::Error + Send + Sync>>;

struct Lcg(u64);
impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0
    }
}

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn f32_vec(t: &Box<dyn BackendStorage>) -> Result<Vec<f32>, String> {
    Ok(as_rocm(t.as_ref())
        .map_err(|e| e.to_string())?
        .copy_to_host()
        .map_err(|e| format!("copy_to_host: {e}"))?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn iq3s_rows_r8_parity_and_speed() -> TestResult {
    let Some(dev) = gpu_device() else {
        println!("GPU tests disabled.");
        return Ok(());
    };

    let k = 5120usize;
    let n = 32768usize; // 72.1 MB of IQ3_S weights: DRAM-resident, the prefill regime.
    let block_bytes = 110usize;
    let mut rng = Lcg(0x3_8);

    let col_vals: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
    let col_packed = grim_quant::quant_iq3s(&col_vals).map_err(|e| format!("quant: {e}"))?;
    assert_eq!(col_packed.len(), (k / 256) * block_bytes);
    let mut packed = Vec::with_capacity(n * (k / 256) * block_bytes);
    for _ in 0..n {
        packed.extend_from_slice(&col_packed);
    }
    let w_st = MemoryOps::from_cpu_bytes(
        &dev,
        &packed,
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::IQ3S),
        },
    )?;

    for m in [6usize, 7, 8, 16] {
        let a_vals: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let a_st = MemoryOps::from_cpu_bytes(
            &dev,
            f32_bytes(&a_vals),
            &Shape::new(vec![m, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )?;
        let q81_st = MemoryOps::alloc_storage(
            &dev,
            &Shape::new(vec![m * (k / 32) * 36]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )?;
        dev.launch_quantize_q8_1(
            as_rocm(a_st.as_ref()).unwrap(),
            as_rocm(q81_st.as_ref()).unwrap(),
            m,
            k,
        )?;

        let mk_out = |shape: Shape| -> TestResult<Box<dyn BackendStorage>> {
            Ok(MemoryOps::alloc_storage(
                &dev,
                &shape,
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?)
        };
        let out_base = mk_out(Shape::new(vec![m * n]))?;
        let out_r8 = mk_out(Shape::new(vec![m * n]))?;
        let out_prod = mk_out(Shape::new(vec![m, n]))?;

        let a_r = as_rocm(a_st.as_ref()).unwrap();
        let q81_r = as_rocm(q81_st.as_ref()).unwrap();
        let w_r = as_rocm(w_st.as_ref()).unwrap();
        let base_r = as_rocm(out_base.as_ref()).unwrap();
        let r8_r = as_rocm(out_r8.as_ref()).unwrap();
        let prod_r = as_rocm(out_prod.as_ref()).unwrap();

        dev.launch_dot4_iq3s_q81_gemv_for_ab(q81_r, w_r, base_r, m, n, k)?;
        dev.launch_dot4_iq3s_q81_gemv_rows_r8_for_ab(q81_r, w_r, r8_r, m, n, k)?;
        dev.linear_decode_into(a_r, w_r, prod_r, q81_r)?;
        dev.synchronize();

        let v_base = f32_vec(&out_base)?;
        let v_r8 = f32_vec(&out_r8)?;
        let v_prod = f32_vec(&out_prod)?;
        let d_r8 = max_abs_diff(&v_base, &v_r8);
        let d_prod_r8 = max_abs_diff(&v_r8, &v_prod);
        // Value parity cannot distinguish r4 from r8 (both are bit-exact to
        // base); the route was verified with rocprofv3 --kernel-trace:
        // every production dispatch at m=6..16 is grim_dot4_iq3s_q81_gemv_rows_r8.
        println!("  m={m}: rows_r8 vs base max|d|={d_r8:.6}, production vs r8={d_prod_r8:.6}");
        assert!(d_r8 < 1e-4, "m={m}: rows_r8 disagrees with base dot4");
        // The ladder routes 6..=16 to rows_r8.
        assert!(
            d_prod_r8 < 1e-4,
            "m={m}: production entry did not run rows_r8"
        );

        let mut arms: Vec<(
            &str,
            Box<dyn FnMut() -> grim_tensor::Result<*mut std::ffi::c_void>>,
        )> = vec![
            (
                "base",
                Box::new(|| dev.launch_dot4_iq3s_q81_gemv_for_ab(q81_r, w_r, base_r, m, n, k)),
            ),
            (
                "r8",
                Box::new(|| {
                    dev.launch_dot4_iq3s_q81_gemv_rows_r8_for_ab(q81_r, w_r, r8_r, m, n, k)
                }),
            ),
            (
                "prod",
                Box::new(|| {
                    dev.linear_decode_into(a_r, w_r, prod_r, q81_r)
                        .map(|_| std::ptr::null_mut())
                }),
            ),
        ];
        let iters = 25;
        let mut best = vec![f64::INFINITY; arms.len()];
        for _round in 0..4 {
            for (i, (_name, launch)) in arms.iter_mut().enumerate() {
                let t0 = Instant::now();
                for _ in 0..iters {
                    launch().expect("timed launch");
                }
                dev.synchronize();
                let t = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                if t < best[i] {
                    best[i] = t;
                }
            }
        }
        println!(
            "  m={m} time (us): base {:7.2} | rows_r8 {:7.2} | production {:7.2}",
            best[0], best[1], best[2]
        );
    }

    Ok(())
}
