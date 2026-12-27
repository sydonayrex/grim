//! Family bandwidth sweep beyond GEMV: RMSNorm and attention at the M ladder.
//! Each (family, M) is its own `#[test]` so a GPU fault on one cell only kills
//! that cell; run cells individually for fault isolation.
//!
//! Working sets exceed the 4MB L2 so DRAM bandwidth is measured.
//! GB/s = total bytes moved / time; TFLOPS = 2*flops / time.
//!
//! Run: HIP_VISIBLE_DEVICES=1 GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm
//!      --test bw_sweep_families --release -- --nocapture --test-threads=1

#![allow(unnameable_test_items, dead_code, unused_variables, unused_imports)]

use grim_backend_rocm::{RocmDevice, as_rocm};
use grim_tensor::{
    ArithType, AttentionOps, BackendStorage, CoreTensorOps, DType, MemoryOps, QuantOps, Shape,
    Storage,
};
use std::time::Instant;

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

fn time_ms(dev: &RocmDevice, reps: usize, mut f: impl FnMut()) -> f64 {
    dev.synchronize();
    let t0 = Instant::now();
    for _ in 0..reps {
        f();
    }
    dev.synchronize();
    t0.elapsed().as_secs_f64() * 1e3 / reps as f64
}

fn h2d_f32(dev: &RocmDevice, v: &[f32], shape: &Shape) -> Result<Box<dyn BackendStorage>, String> {
    MemoryOps::from_cpu_bytes(
        dev,
        f32_bytes(v),
        shape,
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .map_err(|e| format!("h2d f32: {e}"))
}

fn reps_of(m: usize) -> usize {
    if m >= 256 {
        3
    } else if m >= 64 {
        5
    } else {
        10
    }
}

/// RMSNorm: y = x * rsqrt(mean(x^2)+eps) * w over [m, h].
fn run_rmsnorm(dev: &RocmDevice, m: usize) -> Result<(), String> {
    const H: usize = 4096;
    let mut rng = Lcg(0x5EED ^ m as u64);
    let x: Vec<f32> = (0..m * H).map(|_| rng.next_f32()).collect();
    let w = vec![1.0f32; H];
    let x_st = h2d_f32(dev, &x, &Shape::new(vec![m, H]))?;
    let w_st = h2d_f32(dev, &w, &Shape::new(vec![H]))?;
    let out_shape = Shape::new(vec![m, H]);
    // warm
    let (_o, _h) = dev
        .rms_norm(x_st.as_ref(), w_st.as_ref(), 1e-6, &out_shape)
        .map_err(|e| format!("rms_norm m={m}: {e}"))?;
    let ms = time_ms(dev, reps_of(m), || {
        let (o, _h) = dev
            .rms_norm(x_st.as_ref(), w_st.as_ref(), 1e-6, &out_shape)
            .expect("rms_norm");
        std::mem::drop(o);
    });
    let bytes = (m * H * 4 * 2 + H * 4) as f64; // read x + write y + read w
    let gb = bytes / (ms * 1e-3) / 1e9;
    println!(
        "SWEEP rmsnorm m={m:<4} {:.3}ms {:.0}GB/s {:.1}TF ratio={:.2}",
        ms,
        gb,
        (2.0 * (m * H) as f64) / (ms * 1e-3) / 1e12,
        gb / 306.0
    );
    Ok(())
}

/// Attention: q [m, nh*hd], k/v [kv_seq, nkv*hd], GQA.
fn run_attn(dev: &RocmDevice, m: usize) -> Result<(), String> {
    const HD: usize = 128;
    const NH: usize = 32;
    const NKV: usize = 8;
    const KV: usize = 2048;
    let mut rng = Lcg(0xA77 ^ m as u64);
    let q: Vec<f32> = (0..m * NH * HD).map(|_| rng.next_f32()).collect();
    let k: Vec<f32> = (0..KV * NKV * HD).map(|_| rng.next_f32()).collect();
    let v: Vec<f32> = (0..KV * NKV * HD).map(|_| rng.next_f32()).collect();
    let q_st = h2d_f32(dev, &q, &Shape::new(vec![m, NH * HD]))?;
    let k_st = h2d_f32(dev, &k, &Shape::new(vec![KV, NKV * HD]))?;
    let v_st = h2d_f32(dev, &v, &Shape::new(vec![KV, NKV * HD]))?;
    let out_shape = Shape::new(vec![m, NH * HD]);
    let (_o, _h) = dev
        .qkv_attention(
            q_st.as_ref(),
            k_st.as_ref(),
            v_st.as_ref(),
            NKV,
            KV,
            0,
            None,
            &out_shape,
            None,
            None,
        )
        .map_err(|e| format!("qkv_attention m={m}: {e}"))?;
    let ms = time_ms(dev, reps_of(m), || {
        let (o, _h) = dev
            .qkv_attention(
                q_st.as_ref(),
                k_st.as_ref(),
                v_st.as_ref(),
                NKV,
                KV,
                0,
                None,
                &out_shape,
                None,
                None,
            )
            .expect("qkv_attention");
        std::mem::drop(o);
    });
    let bytes = (m * NH * HD * 4 * 2 + KV * NKV * HD * 4 * 2) as f64;
    let gb = bytes / (ms * 1e-3) / 1e9;
    // flops: QK^T + softmax*V over kv_seq, per head
    let flops = 2.0 * 2.0 * (m * NH * KV * HD) as f64;
    println!(
        "SWEEP attn    m={m:<4} {:.3}ms {:.0}GB/s {:.1}TF ratio={:.2}",
        ms,
        gb,
        flops / (ms * 1e-3) / 1e12,
        gb / 306.0
    );
    Ok(())
}

/// Quantize: x [m*h] f32 -> Q8_0.
fn run_quant(dev: &RocmDevice, m: usize) -> Result<(), String> {
    const H: usize = 4096;
    let mut rng = Lcg(0x1234 ^ m as u64);
    let x: Vec<f32> = (0..m * H).map(|_| rng.next_f32()).collect();
    let x_st = h2d_f32(dev, &x, &Shape::new(vec![m * H]))?;
    let _o = dev
        .quantize(x_st.as_ref(), grim_tensor::QuantFormat::Q8_0)
        .map_err(|e| format!("quantize m={m}: {e}"))?;
    let ms = time_ms(dev, reps_of(m), || {
        let o = dev
            .quantize(x_st.as_ref(), grim_tensor::QuantFormat::Q8_0)
            .expect("quantize");
        std::mem::drop(o);
    });
    let bytes = (m * H * 4 + m * H * 34 / 32) as f64;
    let gb = bytes / (ms * 1e-3) / 1e9;
    println!(
        "SWEEP quant m={m:<4} {:.3}ms {:.0}GB/s {:.1}TF ratio={:.2}",
        ms,
        gb,
        0.0,
        gb / 306.0
    );
    Ok(())
}

/// Dense f32 GEMM: [m, 4096] x [4096, 4096].
fn run_gemm(dev: &RocmDevice, m: usize) -> Result<(), String> {
    const K: usize = 4096;
    const N: usize = 4096;
    let mut rng = Lcg(0xBEEF ^ m as u64);
    let a: Vec<f32> = (0..m * K).map(|_| rng.next_f32()).collect();
    let b: Vec<f32> = (0..K * N).map(|_| rng.next_f32()).collect();
    let a_st = h2d_f32(dev, &a, &Shape::new(vec![m, K]))?;
    let b_st = h2d_f32(dev, &b, &Shape::new(vec![K, N]))?;
    let out_shape = Shape::new(vec![m, N]);
    let (_o, _h) = dev
        .matmul(a_st.as_ref(), b_st.as_ref(), &out_shape)
        .map_err(|e| format!("matmul m={m}: {e}"))?;
    let ms = time_ms(dev, reps_of(m), || {
        let (o, _h) = dev
            .matmul(a_st.as_ref(), b_st.as_ref(), &out_shape)
            .expect("matmul");
        std::mem::drop(o);
    });
    let bytes = (m * K * 4 + K * N * 4 + m * N * 4) as f64;
    let gb = bytes / (ms * 1e-3) / 1e9;
    let flops = 2.0 * (m * N * K) as f64;
    println!(
        "SWEEP gemm  m={m:<4} {:.3}ms {:.0}GB/s {:.1}TF ratio={:.2}",
        ms,
        gb,
        flops / (ms * 1e-3) / 1e12,
        gb / 306.0
    );
    Ok(())
}

macro_rules! fam_cell {
    ($name:ident, $fun:ident, $m:expr) => {
        #[test]
        fn $name() -> Result<(), String> {
            let Some(dev) = gpu_device() else {
                eprintln!(
                    "SWEEP SKIP {} m={}: GRIM_GPU_TEST unset",
                    stringify!($name),
                    $m
                );
                return Ok(());
            };
            $fun(&dev, $m)
        }
    };
}

fam_cell!(rmsnorm_m1, run_rmsnorm, 1);
fam_cell!(rmsnorm_m2, run_rmsnorm, 2);
fam_cell!(rmsnorm_m3, run_rmsnorm, 3);
fam_cell!(rmsnorm_m4, run_rmsnorm, 4);
fam_cell!(rmsnorm_m8, run_rmsnorm, 8);
fam_cell!(rmsnorm_m64, run_rmsnorm, 64);
fam_cell!(rmsnorm_m256, run_rmsnorm, 256);
fam_cell!(rmsnorm_m512, run_rmsnorm, 512);

fam_cell!(attn_m1, run_attn, 1);
fam_cell!(attn_m2, run_attn, 2);
fam_cell!(attn_m3, run_attn, 3);
fam_cell!(attn_m4, run_attn, 4);
fam_cell!(attn_m8, run_attn, 8);
fam_cell!(attn_m64, run_attn, 64);
fam_cell!(attn_m256, run_attn, 256);
fam_cell!(attn_m512, run_attn, 512);

fam_cell!(quant_m1, run_quant, 1);
fam_cell!(quant_m2, run_quant, 2);
fam_cell!(quant_m3, run_quant, 3);
fam_cell!(quant_m4, run_quant, 4);
fam_cell!(quant_m8, run_quant, 8);
fam_cell!(quant_m64, run_quant, 64);
fam_cell!(quant_m256, run_quant, 256);
fam_cell!(quant_m512, run_quant, 512);

fam_cell!(gemm_m1, run_gemm, 1);
fam_cell!(gemm_m2, run_gemm, 2);
fam_cell!(gemm_m3, run_gemm, 3);
fam_cell!(gemm_m4, run_gemm, 4);
fam_cell!(gemm_m8, run_gemm, 8);
fam_cell!(gemm_m64, run_gemm, 64);
fam_cell!(gemm_m256, run_gemm, 256);
fam_cell!(gemm_m512, run_gemm, 512);
