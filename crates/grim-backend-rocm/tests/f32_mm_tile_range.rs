//! Does the existing custom F32 MM kernel (`grim_fp32_mm_tile`, no rocBLAS)
//! beat the reference GEMM beyond the `m <= 32` window the dispatch uses?
//! Recorded, not asserted: extending the window is a promotion decision.
//!
//! Gated on `GRIM_GPU_TEST=1`.

use grim_backend_rocm::{as_rocm, RocmDevice};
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

fn time_ms(dev: &RocmDevice, reps: usize, mut f: impl FnMut()) -> f64 {
    dev.synchronize();
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        f();
    }
    dev.synchronize();
    t0.elapsed().as_secs_f64() * 1000.0 / reps as f64
}

#[test]
fn fp32_mm_tile_vs_reference_across_m() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let mut rng = Lcg(0xF32);
    let k = 4096usize;
    let n = 4096usize;
    let a: Vec<f32> = (0..1024 * k).map(|_| rng.next_f32()).collect();
    let b: Vec<f32> = (0..n * k).map(|_| rng.next_f32()).collect();
    let f32ty = DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    let bytes = |v: &[f32]| unsafe {
        std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4).to_vec()
    };
    let a_full = MemoryOps::from_cpu_bytes(&dev, &bytes(&a), &Shape::new(vec![1024, k]), f32ty.clone())
        .map_err(|e| format!("a h2d: {e}"))?;
    let b_st = MemoryOps::from_cpu_bytes(&dev, &bytes(&b), &Shape::new(vec![n, k]), f32ty.clone())
        .map_err(|e| format!("b h2d: {e}"))?;
    for m in [32usize, 64, 128, 256, 512, 1024] {
        // Row slice of the big activation buffer.
        let a_st = MemoryOps::from_cpu_bytes(
            &dev,
            &bytes(&a[..m * k]),
            &Shape::new(vec![m, k]),
            f32ty.clone(),
        )
        .map_err(|e| format!("a{m} h2d: {e}"))?;
        let out_st = MemoryOps::alloc_storage(&dev, &Shape::new(vec![m, n]), f32ty.clone())
            .map_err(|e| format!("out: {e}"))?;
        let a_r = as_rocm(a_st.as_ref()).unwrap();
        let b_r = as_rocm(b_st.as_ref()).unwrap();
        let o_r = as_rocm(out_st.as_ref()).unwrap();
        dev.launch_fp32_mm_tile_for_ab(a_r, b_r, o_r, m, n, k)
            .map_err(|e| format!("warmup tile: {e}"))?;
        dev.synchronize();
        let tile_ms = time_ms(&dev, 3, || {
            dev.launch_fp32_mm_tile_for_ab(a_r, b_r, o_r, m, n, k)
                .expect("tile");
        });
        // 8x8 register tile (128x64 block), then the 8x4 one (64x64 block).
        // SAFETY: single-threaded test; no other thread reads the environment.
        unsafe { std::env::set_var("GRIM_F32_TILE128", "1") };
        dev.launch_f32_tiled_batched_gemm(a_r, b_r, o_r, m, n, k, 1, 0, 0, 0)
            .map_err(|e| format!("warmup t128: {e}"))?;
        dev.synchronize();
        let t128_ms = time_ms(&dev, 3, || {
            dev.launch_f32_tiled_batched_gemm(a_r, b_r, o_r, m, n, k, 1, 0, 0, 0)
                .expect("t128");
        });
        // SAFETY: single-threaded test; no other thread reads the environment.
        unsafe { std::env::remove_var("GRIM_F32_TILE128") };
        dev.launch_f32_tiled_batched_gemm(a_r, b_r, o_r, m, n, k, 1, 0, 0, 0)
            .map_err(|e| format!("warmup t64: {e}"))?;
        // BF16 hi/lo emulation (128x128 tile).
        dev.launch_f32_bf16x3_wmma(a_r, b_r, o_r, m, n, k)
            .map_err(|e| format!("warmup emu: {e}"))?;
        dev.synchronize();
        let emu_ms = time_ms(&dev, 3, || {
            dev.launch_f32_bf16x3_wmma(a_r, b_r, o_r, m, n, k)
                .expect("emu");
        });
        dev.synchronize();
        let t64_ms = time_ms(&dev, 3, || {
            dev.launch_f32_tiled_batched_gemm(a_r, b_r, o_r, m, n, k, 1, 0, 0, 0)
                .expect("t64");
        });
        dev.matmul_into(a_r, b_r, o_r)
            .map_err(|e| format!("warmup default: {e}"))?;
        dev.synchronize();
        let default_ms = time_ms(&dev, 3, || {
            dev.matmul_into(a_r, b_r, o_r).expect("default");
        });
        let _ = &a_full;
        let tf = |ms: f64| 2.0 * (m * n * k) as f64 / (ms * 1e-3) / 1e12;
        println!(
            "[f32-range] m={m:<5} n={n} k={k}: default {default_ms:>8.3} ms ({:.1} TF) | mm_tile {tile_ms:>8.3} ms ({:.1} TF) r={:.2} | tiled64 {t64_ms:>8.3} ms r={:.2} | tiled128 {t128_ms:>8.3} ms r={:.2} | bf16x3 {emu_ms:>8.3} ms ({:.1} TF) r={:.2}",
            tf(default_ms),
            tf(tile_ms),
            default_ms / tile_ms,
            default_ms / t64_ms,
            default_ms / t128_ms,
            tf(emu_ms),
            default_ms / emu_ms
        );
    }
    Ok(())
}
