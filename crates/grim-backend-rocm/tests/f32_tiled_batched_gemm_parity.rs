//! GPU parity for the dense F32 tiled GEMM (`grim_f32_tiled_batched_gemm_64x64x16`):
//! arbitrary M/N/K tails and strided-batched addressing against an f64 oracle.
//!
//! Gated on `GRIM_GPU_TEST=1` like every other ROCm parity test.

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

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn run_case(m: usize, n: usize, k: usize, batch: usize, seed: u64, tile128: bool, emu: bool) -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let mut rng = Lcg(seed);
    let a: Vec<f32> = (0..batch * m * k).map(|_| rng.next_f32()).collect();
    let b: Vec<f32> = (0..batch * n * k).map(|_| rng.next_f32()).collect();
    let f32ty = DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    let a_st = MemoryOps::from_cpu_bytes(&dev, f32_bytes(&a), &Shape::new(vec![a.len()]), f32ty.clone())
        .map_err(|e| format!("a h2d: {e}"))?;
    let b_st = MemoryOps::from_cpu_bytes(&dev, f32_bytes(&b), &Shape::new(vec![b.len()]), f32ty.clone())
        .map_err(|e| format!("b h2d: {e}"))?;
    let out_st = MemoryOps::alloc_storage(&dev, &Shape::new(vec![batch * m * n]), f32ty)
        .map_err(|e| format!("out alloc: {e}"))?;

    // SAFETY: single-threaded test; no other thread reads the environment.
    unsafe {
        if tile128 {
            std::env::set_var("GRIM_F32_TILE128", "1")
        } else {
            std::env::remove_var("GRIM_F32_TILE128")
        }
    }
    if emu {
        dev.launch_f32_bf16x3_wmma(
            as_rocm(a_st.as_ref()).unwrap(),
            as_rocm(b_st.as_ref()).unwrap(),
            as_rocm(out_st.as_ref()).unwrap(),
            m,
            n,
            k,
        )
        .map_err(|e| format!("emu launch: {e}"))?;
    } else {
        dev.launch_f32_tiled_batched_gemm(
            as_rocm(a_st.as_ref()).unwrap(),
            as_rocm(b_st.as_ref()).unwrap(),
            as_rocm(out_st.as_ref()).unwrap(),
            m,
            n,
            k,
            batch,
            (m * k) as i64,
            (n * k) as i64,
            (m * n) as i64,
        )
        .map_err(|e| format!("launch: {e}"))?;
    }
    dev.synchronize();

    let got: Vec<f32> = as_rocm(out_st.as_ref())
        .unwrap()
        .copy_to_host()
        .map_err(|e| format!("read: {e}"))?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let mut worst = 0.0f64;
    for z in 0..batch {
        for i in 0..m {
            for j in 0..n {
                let want: f64 = (0..k)
                    .map(|kk| {
                        a[z * m * k + i * k + kk] as f64 * b[z * n * k + j * k + kk] as f64
                    })
                    .sum();
                let g = got[z * m * n + i * n + j] as f64;
                worst = worst.max((g - want).abs() / want.abs().max(1e-6));
            }
        }
    }
    // SAFETY: single-threaded test; no other thread reads the environment.
    unsafe { std::env::remove_var("GRIM_F32_TILE128") };
    println!(
        "f32 tiled gemm m={m} n={n} k={k} batch={batch} tile128={tile128} emu={emu}: worst rel err {worst:.3e}"
    );
    // The hi/lo BF16 emulation is approximate by construction (dropped lo*lo
    // term, ~2^-16 per product); the exact SIMT kernels keep the 1e-4 bar.
    let tol = 1e-4; // emu measured 5.4e-6 worst; same bar for all variants
    assert!(worst <= tol, "F32 GEMM m={m} n={n} k={k}: worst rel err {worst:.3e}");
    Ok(())
}

#[test]
fn f32_tiled_batched_gemm_matches_f64_oracle() -> Result<(), String> {
    for (m, n, k, batch) in [
        (64usize, 64usize, 16usize, 1usize),
        (3, 5, 7, 1),
        (65, 70, 33, 1),
        (16, 16, 128, 2),
        (130, 64, 17, 1),
    ] {
        for (tile128, emu) in [(false, false), (true, false), (false, true)] {
            // The emulated kernel is 128x128-tiled and single-batch only.
            if emu && (batch != 1 || m == 0) {
                continue;
            }
            run_case(m, n, k, batch, 0xF32 + (m * n * k) as u64, tile128, emu)?;
        }
    }
    Ok(())
}
