//! WI-2: Q6_K `ssm_out` GEMV — M=1 (single-row, run per row) vs M=2 (r2).
//!
//! The layer-1 GDN `ssm_out` is Q6_K [6144, 5120]. The M=1 decode path uses
//! `grim_dot4_q6k_q81_gemv` (single row); the M=2 verify uses the r2 kernel.
//! This microbench runs both on the SAME Q6_K bytes + Q8_1 activations and
//! compares row 1 of the r2 result against the M=1 row-1 result. A nonzero
//! diff names the r2 reduction-order difference (the layer-1 seed).
//!
//! Run: GRIM_GPU_TEST=1 cargo test --release -p grim-backend-rocm \
//!      --test q6k_ssm_out_r2_parity -- --nocapture --test-threads=1

use grim_backend_rocm::{RocmDevice, as_rocm};
use grim_tensor::{ArithType, BackendStorage, DType, MemoryOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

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

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn f32_vec(t: &Box<dyn BackendStorage>) -> Result<Vec<f32>, String> {
    let b = as_rocm(t.as_ref())
        .map_err(|e| e.to_string())?
        .copy_to_host()
        .map_err(|e| format!("copy: {e}"))?;
    Ok(b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

const Q6K_ROW_BYTES_PER_256: usize = 210;

fn run(k: usize, n: usize) -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    assert_eq!(k % 256, 0);
    let row_bytes = (k / 256) * Q6K_ROW_BYTES_PER_256;
    let mut rng = Lcg(0x6B6B_0002 ^ (k as u64) ^ ((n as u64) << 32));
    // 2 activation rows.
    let a: Vec<f32> = (0..2 * k).map(|_| rng.next_f32()).collect();
    let b: Vec<f32> = (0..n * k).map(|_| rng.next_f32()).collect();
    let f32ty = DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    let u8ty = DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    };
    // Q6_K weights (real packed bytes).
    let mut bq = vec![0u8; n * row_bytes];
    for col in 0..n {
        let packed =
            grim_quant::quant_q6k(&b[col * k..(col + 1) * k]).map_err(|e| format!("quant: {e}"))?;
        bq[col * row_bytes..(col + 1) * row_bytes].copy_from_slice(&packed);
    }
    let b_st = MemoryOps::from_cpu_bytes(&dev, &bq, &Shape::new(vec![bq.len()]), u8ty.clone())
        .map_err(|e| format!("b h2d: {e}"))?;
    let b_r = as_rocm(b_st.as_ref()).unwrap();
    // Q8_1 activations for 2 rows.
    let q81_bytes = (k / 32) * 36 * 2;
    let act_st = MemoryOps::alloc_storage(&dev, &Shape::new(vec![q81_bytes]), u8ty.clone())
        .map_err(|e| format!("act alloc: {e}"))?;
    let a_st =
        MemoryOps::from_cpu_bytes(&dev, &f32_bytes(&a), &Shape::new(vec![2, k]), f32ty.clone())
            .map_err(|e| format!("a h2d: {e}"))?;
    let a_r = as_rocm(a_st.as_ref()).unwrap();
    let act_r = as_rocm(act_st.as_ref()).unwrap();
    dev.launch_quantize_q8_1(a_r, act_r, 2, k)
        .map_err(|e| format!("quant q81: {e}"))?;
    dev.synchronize();

    let out2 = MemoryOps::alloc_storage(&dev, &Shape::new(vec![2, n]), f32ty.clone())
        .map_err(|e| format!("out2: {e}"))?;
    let o2 = as_rocm(out2.as_ref()).unwrap();
    dev.launch_dot4_q6k_q81_gemv_rows_r2_for_ab(act_r, b_r, o2, 2, n, k)
        .map_err(|e| format!("r2: {e}"))?;
    dev.synchronize();
    let v2 = f32_vec(&out2)?;

    // M=1: run the single-row kernel on each row's Q8_1 codes.
    let mut v1 = vec![0.0f32; 2 * n];
    for t in 0..2 {
        let sub = (k / 32) * 36;
        let act1 = MemoryOps::alloc_storage(&dev, &Shape::new(vec![sub]), u8ty.clone())
            .map_err(|e| format!("act1: {e}"))?;
        // copy row t's q81 codes
        let src = as_rocm(act_st.as_ref()).unwrap();
        let dst = as_rocm(act1.as_ref()).unwrap();
        unsafe {
            grim_backend_rocm::hipMemcpyAsync(
                dst.device_ptr_u64().unwrap() as *mut std::ffi::c_void,
                (src.device_ptr_u64().unwrap() + (t * sub) as u64) as *const std::ffi::c_void,
                sub,
                grim_backend_rocm::HipMemcpyKind::DeviceToDevice,
                grim_backend_rocm::RocmDevice::shared(dev.ordinal()).active_stream(),
            );
        }
        dev.synchronize();
        let out1 = MemoryOps::alloc_storage(&dev, &Shape::new(vec![1, n]), f32ty.clone())
            .map_err(|e| format!("out1: {e}"))?;
        let o1 = as_rocm(out1.as_ref()).unwrap();
        let a1 = as_rocm(act1.as_ref()).unwrap();
        dev.launch_dot4_q6k_q81_gemv_for_ab(a1, b_r, o1, 1, n, k)
            .map_err(|e| format!("single: {e}"))?;
        dev.synchronize();
        let vv = f32_vec(&out1)?;
        v1[t * n..(t + 1) * n].copy_from_slice(&vv);
    }

    let d0 = v2[..n]
        .iter()
        .zip(v1[..n].iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let d1 = v2[n..]
        .iter()
        .zip(v1[n..].iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    eprintln!("q6k ssm_out k={k} n={n}: row0 max|diff|={d0:.4e}  row1 max|diff|={d1:.4e}");
    Ok(())
}

#[test]
fn q6k_ssm_out_r2_vs_single() -> Result<(), String> {
    // ssm_out shape [6144, 5120] (27B GDN out_proj).
    run(5120, 6144)?;
    Ok(())
}
