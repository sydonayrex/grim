//! GPU parity for the gfx12 BF16 TN WMMA GEMM (`grim_wmma_bf16_tn_128x128x32`),
//! routed from `matmul_into` under `GRIM_BF16_WMMA` (default on).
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

/// f32 -> bf16 bits (round to nearest even), returned as the 2-byte pair.
fn f32_to_bf16(v: f32) -> [u8; 2] {
    let x = v.to_bits();
    let mut hi = (x >> 16) as u16;
    let rem = x & 0xFFFF;
    if rem > 0x8000 || (rem == 0x8000 && (hi & 1) != 0) {
        hi = hi.wrapping_add(1);
    }
    hi.to_le_bytes()
}

fn bf16_to_f32(b: [u8; 2]) -> f32 {
    f32::from_bits(((b[1] as u32) << 24) | ((b[0] as u32) << 16))
}

fn run_case(m: usize, n: usize, k: usize, seed: u64, direct: bool) -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let mut rng = Lcg(seed);
    let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
    let b: Vec<f32> = (0..n * k).map(|_| rng.next_f32()).collect();
    let a_bf: Vec<u8> = a.iter().flat_map(|&v| f32_to_bf16(v)).collect();
    let b_bf: Vec<u8> = b.iter().flat_map(|&v| f32_to_bf16(v)).collect();
    let a_dec: Vec<f32> = a_bf
        .chunks_exact(2)
        .map(|c| bf16_to_f32([c[0], c[1]]))
        .collect();
    let b_dec: Vec<f32> = b_bf
        .chunks_exact(2)
        .map(|c| bf16_to_f32([c[0], c[1]]))
        .collect();

    let bf16ty = DType {
        arith: ArithType::BF16,
        storage: Storage::Native,
    };
    let f32ty = DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    let a_st = MemoryOps::from_cpu_bytes(&dev, &a_bf, &Shape::new(vec![m, k]), bf16ty.clone())
        .map_err(|e| format!("a h2d: {e}"))?;
    let b_st = MemoryOps::from_cpu_bytes(&dev, &b_bf, &Shape::new(vec![n, k]), bf16ty)
        .map_err(|e| format!("b h2d: {e}"))?;
    let out_st = MemoryOps::alloc_storage(&dev, &Shape::new(vec![m, n]), f32ty)
        .map_err(|e| format!("out alloc: {e}"))?;

    if direct {
        dev.launch_wmma_bf16_tn_128x128x32(
            as_rocm(a_st.as_ref()).unwrap(),
            as_rocm(b_st.as_ref()).unwrap(),
            as_rocm(out_st.as_ref()).unwrap(),
            m,
            n,
            k,
        )
        .map_err(|e| format!("launch: {e}"))?;
    } else {
        dev.matmul_into(
            as_rocm(a_st.as_ref()).unwrap(),
            as_rocm(b_st.as_ref()).unwrap(),
            as_rocm(out_st.as_ref()).unwrap(),
        )
        .map_err(|e| format!("matmul_into: {e}"))?;
    }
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
    // Diagnostic: is the output a permutation of the true products (layout
    // bug) or genuinely different numbers (operand bug)?
    let mut gs = got.clone();
    let mut ws = want_all.clone();
    gs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ws.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let perm = gs.iter().zip(ws.iter()).all(|(g, w)| (g - w).abs() <= 1e-3 * w.abs().max(1.0));
    eprintln!("[bf16] multiset-match (pure permutation) = {perm}");
    if m == 16 && n == 16 {
        for i in 0..16usize {
            let g = got[i];
            let hit = want_all
                .iter()
                .position(|w| (*w - g).abs() <= 1e-3 * w.abs().max(1.0));
            eprintln!("[bf16] got[{i}]={g:.5} -> want index {hit:?}");
        }
    }
    let mut worst = 0.0f64;
    for (g, want) in got.iter().zip(want_all.iter()) {
        worst = worst.max((*g as f64 - *want as f64).abs() / (*want as f64).abs().max(1e-4));
    }
    println!(
        "bf16 tn gemm m={m} n={n} k={k}: worst rel err {worst:.3e} got0={} want0~={}",
        got.first().copied().unwrap_or(f32::NAN),
        (0..k).map(|kk| a_dec[kk] as f64 * b_dec[kk] as f64).sum::<f64>()
    );
    assert!(worst <= 2e-3, "BF16 GEMM m={m} n={n} k={k}: worst rel err {worst:.3e}");
    Ok(())
}

#[test]
fn bf16_tn_gemm_kernel_matches_f64_oracle() -> Result<(), String> {
    // Direct launcher: covers K tails the dispatch route does not serve.
    for (m, n, k) in [
        (16usize, 16usize, 16usize),
        (128, 128, 64),
        (1, 128, 32),
        (129, 130, 33),
        (64, 192, 96),
    ] {
        run_case(m, n, k, 0xBF16 + (m * n * k) as u64, true)?;
    }
    Ok(())
}

/// The dispatch route (`GRIM_BF16_WMMA=1`) must reach the same kernel for the
/// shapes it claims, ahead of the legacy WMMA block.
#[test]
fn bf16_tn_gemm_route_matches_f64_oracle() -> Result<(), String> {
    // Shapes that reach the route (large shapes may be taken earlier by the
    // split-K rocBLAS branch, which is a different, pre-existing path).
    for (m, n, k) in [(64usize, 192usize, 96usize), (32, 256, 128)] {
        run_case(m, n, k, 0xBF17 + (m * n * k) as u64, false)?;
    }
    Ok(())
}

/// Recorded (not asserted) throughput of the BF16 WMMA route vs the default
/// path, so promotion can be decided on numbers.
#[test]
fn bf16_route_throughput() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let (m, n, k) = (128usize, 4096usize, 4096usize);
    let mut rng = Lcg(0xBEEF);
    let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
    let b: Vec<f32> = (0..n * k).map(|_| rng.next_f32()).collect();
    let a_bf: Vec<u8> = a.iter().flat_map(|&v| f32_to_bf16(v)).collect();
    let b_bf: Vec<u8> = b.iter().flat_map(|&v| f32_to_bf16(v)).collect();
    let bf16ty = DType { arith: ArithType::BF16, storage: Storage::Native };
    let f32ty = DType { arith: ArithType::F32, storage: Storage::Native };
    let a_st = MemoryOps::from_cpu_bytes(&dev, &a_bf, &Shape::new(vec![m, k]), bf16ty.clone())
        .map_err(|e| format!("a h2d: {e}"))?;
    let b_st = MemoryOps::from_cpu_bytes(&dev, &b_bf, &Shape::new(vec![n, k]), bf16ty)
        .map_err(|e| format!("b h2d: {e}"))?;
    let out_st = MemoryOps::alloc_storage(&dev, &Shape::new(vec![m, n]), f32ty)
        .map_err(|e| format!("out alloc: {e}"))?;
    let time = |dev: &RocmDevice| {
        dev.synchronize();
        let t0 = std::time::Instant::now();
        for _ in 0..3 {
            dev.matmul_into(
                as_rocm(a_st.as_ref()).unwrap(),
                as_rocm(b_st.as_ref()).unwrap(),
                as_rocm(out_st.as_ref()).unwrap(),
            )
            .expect("matmul");
        }
        dev.synchronize();
        t0.elapsed().as_secs_f64() * 1000.0 / 3.0
    };
    // Default path (route explicitly off).
    // SAFETY: single-threaded test; no other thread reads the environment.
    unsafe { std::env::set_var("GRIM_BF16_WMMA", "0") };
    time(&dev); // warmup (JIT)
    let default_ms = time(&dev);
    // WMMA route (default; set explicitly so the arm is unambiguous).
    // SAFETY: single-threaded test; no other thread reads the environment.
    unsafe { std::env::set_var("GRIM_BF16_WMMA", "1") };
    time(&dev);
    let route_ms = time(&dev);
    // SAFETY: single-threaded test; no other thread reads the environment.
    unsafe { std::env::remove_var("GRIM_BF16_WMMA") };
    let tf = |ms: f64| 2.0 * (m * n * k) as f64 / (ms * 1e-3) / 1e12;
    println!(
        "[bf16-bench] m={m} n={n} k={k}: default {default_ms:.3} ms ({:.1} TF) | route {route_ms:.3} ms ({:.1} TF) | ratio {:.3}",
        tf(default_ms),
        tf(route_ms),
        default_ms / route_ms
    );
    Ok(())
}
