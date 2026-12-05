//! GPU parity for the F16 TN WMMA GEMM (`grim_wmma_f16_tn_128x128x32`) called
//! DIRECTLY, bypassing the shape-dependent dispatch: it is the template the
//! BF16 mirror was built from and has no other validation in the repo.
//!
//! Gated on `GRIM_GPU_TEST=1`.

use grim_backend_rocm::as_rocm;
use grim_backend_rocm::RocmDevice;
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};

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

/// f32 -> f16 bits (round to nearest even).
fn f32_to_f16(v: f32) -> [u8; 2] {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x7fffff;
    if exp == 255 {
        return (sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 }).to_le_bytes();
    }
    let mut e = exp - 127 + 15;
    if e >= 31 {
        return (sign | 0x7c00).to_le_bytes();
    }
    if e <= 0 {
        return sign.to_le_bytes();
    }
    let mut m = (mant >> 13) as u16;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) != 0) {
        m += 1;
        if m == 0x800 {
            m = 0;
            e += 1;
            if e >= 31 {
                return (sign | 0x7c00).to_le_bytes();
            }
        }
    }
    (sign | ((e as u16) << 10) | m).to_le_bytes()
}

fn f16_to_f32(b: [u8; 2]) -> f32 {
    let bits = (b[0] as u16) | ((b[1] as u16) << 8);
    let s = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0f32 };
    let e = ((bits >> 10) & 0x1f) as i32;
    let m = (bits & 0x3ff) as f32;
    s * if e == 0 {
        m / 1024.0 * 2f32.powi(-14)
    } else {
        (1.0 + m / 1024.0) * 2f32.powi(e - 15)
    }
}

fn run_case(m: usize, n: usize, k: usize, seed: u64) -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let mut rng = Lcg(seed);
    let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
    let b: Vec<f32> = (0..n * k).map(|_| rng.next_f32()).collect();
    let a_h: Vec<u8> = a.iter().flat_map(|&v| f32_to_f16(v)).collect();
    let b_h: Vec<u8> = b.iter().flat_map(|&v| f32_to_f16(v)).collect();
    let a_dec: Vec<f32> = a_h.chunks_exact(2).map(|c| f16_to_f32([c[0], c[1]])).collect();
    let b_dec: Vec<f32> = b_h.chunks_exact(2).map(|c| f16_to_f32([c[0], c[1]])).collect();

    let f16ty = DType {
        arith: ArithType::F16,
        storage: Storage::Native,
    };
    let f32ty = DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    let a_st = MemoryOps::from_cpu_bytes(&dev, &a_h, &Shape::new(vec![m, k]), f16ty.clone())
        .map_err(|e| format!("a h2d: {e}"))?;
    let b_st = MemoryOps::from_cpu_bytes(&dev, &b_h, &Shape::new(vec![n, k]), f16ty)
        .map_err(|e| format!("b h2d: {e}"))?;
    let out_st = MemoryOps::alloc_storage(&dev, &Shape::new(vec![m, n]), f32ty)
        .map_err(|e| format!("out alloc: {e}"))?;

    dev.launch_wmma_f16_tn_128x128x32(
        as_rocm(a_st.as_ref()).unwrap(),
        as_rocm(b_st.as_ref()).unwrap(),
        as_rocm(out_st.as_ref()).unwrap(),
        m,
        n,
        k,
    )
    .map_err(|e| format!("launch: {e}"))?;
    dev.synchronize();
    let got: Vec<f32> = as_rocm(out_st.as_ref())
        .unwrap()
        .copy_to_host()
        .map_err(|e| format!("read: {e}"))?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let mut want_all = Vec::with_capacity(m * n);
    for i in 0..m {
        for j in 0..n {
            let want: f64 = (0..k)
                .map(|kk| a_dec[i * k + kk] as f64 * b_dec[j * k + kk] as f64)
                .sum();
            want_all.push(want as f32);
        }
    }
    let mut gs = got.clone();
    let mut ws = want_all.clone();
    gs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ws.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let perm = gs
        .iter()
        .zip(ws.iter())
        .all(|(g, w)| (g - w).abs() <= 1e-3 * w.abs().max(1.0));
    let mut worst = 0.0f64;
    for (g, want) in got.iter().zip(want_all.iter()) {
        worst = worst.max((*g as f64 - *want as f64).abs() / (*want as f64).abs().max(1e-4));
    }
    println!(
        "f16 tn gemm m={m} n={n} k={k}: worst rel err {worst:.3e} permutation={perm} got0={} want0={}",
        got[0], want_all[0]
    );
    assert!(worst <= 2e-3, "F16 GEMM m={m} n={n} k={k}: worst rel err {worst:.3e}");
    Ok(())
}

#[test]
fn f16_tn_gemm_matches_f64_oracle() -> Result<(), String> {
    for (m, n, k) in [
        (128usize, 128usize, 64usize),
        (16, 16, 16),
        (129, 130, 33),
    ] {
        run_case(m, n, k, 0xF16 + (m * n * k) as u64)?;
    }
    Ok(())
}
