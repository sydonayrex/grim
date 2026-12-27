//! WI-2: Q4_K linear GEMV — M=1 (single-row) vs M=2 verify (r2, r4).
//!
//! The 27B Q4_K_M linears (gate_up, down, attn_out, qkv) are Q4_K. The M=1 decode
//! path uses `grim_dot4_q4k_q81_gemv` (single row); the M=2 verify uses the r2/r4
//! kernels. This runs M=1 and r2/r4 on the SAME Q4_K bytes + Q8_1 activations and
//! reports row1 max|Δ| — the reduction-order difference (a real seed, not a bug).
//!
//! Run: GRIM_GPU_TEST=1 cargo test --release -p grim-backend-rocm \
//!      --test q4k_linear_r2_r4_parity -- --nocapture --test-threads=1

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

const Q4K_ROW_BYTES_PER_256: usize = 144;

fn run(r: usize, k: usize, n: usize) -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    assert_eq!(k % 256, 0);
    let row_bytes = (k / 256) * Q4K_ROW_BYTES_PER_256;
    let mut rng = Lcg(0x4B34_0003 ^ (k as u64) ^ ((n as u64) << 32) ^ ((r as u64) << 48));
    let a: Vec<f32> = (0..r * k).map(|_| rng.next_f32()).collect();
    let b: Vec<f32> = (0..n * k).map(|_| rng.next_f32()).collect();
    let f32ty = DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    let u8ty = DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    };
    let mut bq = vec![0u8; n * row_bytes];
    for col in 0..n {
        let packed =
            grim_quant::quant_q4k(&b[col * k..(col + 1) * k]).map_err(|e| format!("quant: {e}"))?;
        bq[col * row_bytes..(col + 1) * row_bytes].copy_from_slice(&packed);
    }
    let b_st = MemoryOps::from_cpu_bytes(&dev, &bq, &Shape::new(vec![bq.len()]), u8ty.clone())
        .map_err(|e| format!("b h2d: {e}"))?;
    let b_r = as_rocm(b_st.as_ref()).unwrap();
    let q81_bytes = (k / 32) * 36 * r;
    let act_st = MemoryOps::alloc_storage(&dev, &Shape::new(vec![q81_bytes]), u8ty.clone())
        .map_err(|e| format!("act alloc: {e}"))?;
    let a_st =
        MemoryOps::from_cpu_bytes(&dev, &f32_bytes(&a), &Shape::new(vec![r, k]), f32ty.clone())
            .map_err(|e| format!("a h2d: {e}"))?;
    let a_r = as_rocm(a_st.as_ref()).unwrap();
    let act_r = as_rocm(act_st.as_ref()).unwrap();
    dev.launch_quantize_q8_1(a_r, act_r, r, k)
        .map_err(|e| format!("quant q81: {e}"))?;
    dev.synchronize();

    // r2 / r4 (batched verify)
    let r2 = {
        let out = MemoryOps::alloc_storage(&dev, &Shape::new(vec![r, n]), f32ty.clone())
            .map_err(|e| format!("o: {e}"))?;
        let o = as_rocm(out.as_ref()).unwrap();
        dev.launch_dot4_q4k_q81_gemv_rows_r2_for_ab(act_r, b_r, o, r, n, k)
            .map_err(|e| format!("r2: {e}"))?;
        dev.synchronize();
        f32_vec(&out)?
    };
    let r4 = {
        let out = MemoryOps::alloc_storage(&dev, &Shape::new(vec![r, n]), f32ty.clone())
            .map_err(|e| format!("o: {e}"))?;
        let o = as_rocm(out.as_ref()).unwrap();
        dev.launch_dot4_q4k_q81_gemv_rows_r4_for_ab(act_r, b_r, o, r, n, k)
            .map_err(|e| format!("r4: {e}"))?;
        dev.synchronize();
        f32_vec(&out)?
    };
    // M=1: single-row kernel per row
    let sub = (k / 32) * 36;
    let mut v1 = vec![0.0f32; r * n];
    for t in 0..r {
        let act1 = MemoryOps::alloc_storage(&dev, &Shape::new(vec![sub]), u8ty.clone())
            .map_err(|e| format!("act1: {e}"))?;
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
        dev.launch_dot4_q4k_q81_gemv_for_ab(a1, b_r, o1, 1, n, k)
            .map_err(|e| format!("single: {e}"))?;
        dev.synchronize();
        let vv = f32_vec(&out1)?;
        v1[t * n..(t + 1) * n].copy_from_slice(&vv);
    }

    let d2 = r2[n..]
        .iter()
        .zip(v1[n..].iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let d4 = r4[n..]
        .iter()
        .zip(v1[n..].iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "q4k r={r} k={k} n={n}: row1 max|diff| r2={d2:.4e} r4={d4:.4e}  (reduction-order; M=1 is the rowwise reference)"
    );
    // GATE: Q4_K r2/r4 must be bit-identical to the M=1 kernel (measured 0.0 on 27B
    // shapes). A nonzero diff means a Q4_K verify-kernel regression. The sibling
    // q6k_ssm_out_r2_parity test is the teeth: it reports a NONZERO diff, proving this
    // harness detects reduction-order divergence.
    assert_eq!(d2, 0.0, "q4k r2 row1 diff {d2:e} (k={k} n={n})");
    assert_eq!(d4, 0.0, "q4k r4 row1 diff {d4:e} (k={k} n={n})");
    Ok(())
}

#[test]
fn q4k_gate_up_r2_r4_vs_single() -> Result<(), String> {
    // gate_up [17408, 5120]
    run(2, 5120, 17408)
}

#[test]
fn q4k_down_r2_r4_vs_single() -> Result<(), String> {
    // down [5120, 17408]
    run(2, 17408, 5120)
}
