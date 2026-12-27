//! Mid-M crossover measurement for the Q4_K dispatch (m = 64..128).
//!
//! QUESTION: at m in {64, 80, 96, 112, 128} the Q4_K dispatch on gfx1201 takes
//! the dequant+rocBLAS f16 branch (`m >= 64 && k % 256 == 0`), which precedes
//! the WMMA big-tile branch (`m >= 33 && n % 128 == 0`). The earlier spike
//! (`u4lane_midm_spike.rs`) measured rocBLAS as the SLOWEST arm at m=64 on both
//! shapes. Where is the crossover, and does the ordering deserve to change?
//!
//! METHOD (same harness as `u4lane_midm_spike.rs`)
//! - Synthetic Q4_K weights for [4096, 5120] and [5120, 17408], packed with
//!   `grim_quant::quant_q4k` from a deterministic pseudo-random stream with
//!   per-row amplitude variation, so the block scales vary like a real tensor.
//! - Arms, each timed with a device sync around one launch, 3 warmups + 25
//!   iterations, median reported:
//!       rocBLAS f16   via `quantized_matmul` dispatch, route-checked from the
//!                     kernel route counters (`grim_dequant_q4k_f16` means the
//!                     dequant+rocBLAS branch ran). This launcher is
//!                     `pub(crate)`, so dispatch is the only public entry.
//!       big64x128     `launch_wmma_big64x128_q4k_a16_for_ab` (production a16)
//!       dot4 q81      `launch_quantize_q8_1` + `launch_dot4_q4k_q81_gemv_for_ab`
//! - Accuracy: each arm's output against a CPU f64-accumulated reference built
//!   from the exact Q4_K dequantization (`grim_quant::dequant_q4k`). rel_L2 =
//!   ||arm - ref|| / ||ref|| and cosine. Numbers only, no pass/fail.
//!
//! GB/s is effective weight bandwidth using the resident Q4_K weight bytes
//! (4.5 bpw). The rocBLAS arm additionally materializes the weight as f16, so
//! its effective number is optimistic -- compare microseconds for that arm.
//!
//! RUN (GPU required):
//!   GRIM_RUN_GPU_TEST=1 cargo test --release -p grim-backend-rocm \
//!     --test midm_crossover -- --ignored --nocapture --test-threads=1
//!
//! VERDICT (measured 2026-12-03, gfx1201 RX 9070 XT; medians in us, both runs
//! agreed on the ordering, absolute values drift ~8% with clocks):
//!
//!   [4096,5120]  m   rocBLAS   big64x128   dot4 q81
//!                64      732         591        351
//!                80      812         629        389
//!                96      814         634        422
//!               112      823         611        476
//!               128      619         637        590
//!   [5120,17408] m   rocBLAS   big64x128   dot4 q81
//!                64     2982        2007       1510
//!                80     3223        2068       1658
//!                96     3245        2068       2225
//!               112     3271        2072       2421
//!               128     2549        2175       2569
//!
//! - big64x128 beats rocBLAS at m = 64..112 on BOTH shapes; at m=128 the
//!   shapes disagree (rocBLAS wins on [4096,5120], big64x128 on
//!   [5120,17408]). The dispatch now puts big64x128 first for m = 64..112
//!   (`quant/mod.rs`, Q4_K arm) and leaves m >= 128 with rocBLAS.
//! - dot4 q81 is the fastest arm at m = 64..112 on both shapes, but it costs
//!   17x accuracy (rel_L2 5.1e-3 vs 2.9e-4, cosine 0.999987 vs 1.0) and its
//!   edge is gone by m=112 on [5120,17408] (2421 vs big64x128's 2072). It is
//!   NOT reordered to: the existing Q4_K gates (0.15 parity; dot4 GEMV 2e-2
//!   at M=1) would admit 5e-3, but they were established at m <= 63 / tiny
//!   shapes, and the speed edge does not survive to the top of this range.
//! - After the reorder the rocBLAS cell at m = 64..112 reports "dispatch left
//!   the rocBLAS branch": its launcher is `pub(crate)`, so dispatch is the
//!   only public entry, and the table above is from before the reorder.

use std::time::Instant;

use grim_backend_rocm::{RocmDevice, as_rocm, require_gpu_device};
use grim_tensor::{
    ArithType, BackendStorage, CoreTensorOps, DType, KQuantScheme, MemoryOps, QuantFormat,
    QuantOps, Shape, Storage,
};

const ITERS: usize = 25;
const WARMUP: usize = 3;

const MS: [usize; 5] = [64, 80, 96, 112, 128];

fn gpu_device() -> Option<RocmDevice> {
    require_gpu_device()
}

/// Deterministic LCG, so every run sees the same weights and activations.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 32) as u32;
        (u as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    /// Approximate gaussian: sum of four uniforms, scaled to unit-ish variance.
    fn next_gauss(&mut self) -> f32 {
        (0..4).map(|_| self.next_f32()).sum::<f32>() * 0.5
    }
}

/// Weight-like stream: gaussian with per-row amplitude variation, which is
/// what makes Q4_K block scales (d/dmin) vary across a real tensor.
fn synth_weights(n: usize, k: usize) -> Vec<f32> {
    let mut rng = Lcg::new(0x9E37_79B9_7F4A_7C15 ^ ((n as u64) << 32) ^ k as u64);
    let mut w = Vec::with_capacity(n * k);
    for row in 0..n {
        let row_scale = 0.01 + 0.05 * ((row % 17) as f32 / 16.0);
        for _ in 0..k {
            w.push(rng.next_gauss() * row_scale);
        }
    }
    w
}

/// Activation-like stream: gaussian with row-dependent amplitude.
fn synth_act(m: usize, k: usize) -> Vec<f32> {
    let mut rng = Lcg::new(0xA5A5_5A5A_1234_5678 ^ ((m as u64) << 16) ^ k as u64);
    let mut a = Vec::with_capacity(m * k);
    for row in 0..m {
        let row_scale = 0.5 + (row % 5) as f32 * 0.5;
        for _ in 0..k {
            a.push(rng.next_gauss() * row_scale);
        }
    }
    a
}

/// C[m, n] = A[m, k] @ W[n, k]^T, f64 accumulation, one thread per row chunk.
fn cpu_ref_matmul(a: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    let threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(m);
    let rows_per = m.div_ceil(threads);
    std::thread::scope(|scope| {
        for (ci, chunk) in out.chunks_mut(rows_per * n).enumerate() {
            let r0 = ci * rows_per;
            let rows = chunk.len() / n;
            let a_chunk = &a[r0 * k..(r0 + rows) * k];
            scope.spawn(move || {
                for ri in 0..rows {
                    let row = &a_chunk[ri * k..(ri + 1) * k];
                    let dst = &mut chunk[ri * n..(ri + 1) * n];
                    for (col, d) in dst.iter_mut().enumerate() {
                        let wrow = &w[col * k..(col + 1) * k];
                        let mut acc = 0.0f64;
                        for i in 0..k {
                            acc += row[i] as f64 * wrow[i] as f64;
                        }
                        *d = acc as f32;
                    }
                }
            });
        }
    });
    out
}

struct Accuracy {
    rel_l2: f64,
    cosine: f64,
}

fn accuracy(got: &[f32], want: &[f32]) -> Accuracy {
    let mut err = 0.0f64;
    let mut den = 0.0f64;
    let mut dot = 0.0f64;
    let mut gn = 0.0f64;
    let mut wn = 0.0f64;
    for (&g, &w) in got.iter().zip(want) {
        let gd = g as f64;
        let wd = w as f64;
        err += (gd - wd) * (gd - wd);
        den += wd * wd;
        dot += gd * wd;
        gn += gd * gd;
        wn += wd * wd;
    }
    Accuracy {
        rel_l2: (err / den.max(1e-30)).sqrt(),
        cosine: dot / (gn.sqrt() * wn.sqrt()).max(1e-30),
    }
}

/// Median of `ITERS` launches, each bracketed by a device sync.
fn time_median_us(dev: &RocmDevice, mut launch: impl FnMut()) -> f64 {
    for _ in 0..WARMUP {
        launch();
    }
    dev.synchronize();
    let mut samples = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let t = Instant::now();
        launch();
        dev.synchronize();
        samples.push(t.elapsed().as_secs_f64() * 1e6);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn read_f32(s: &dyn BackendStorage) -> Vec<f32> {
    s.to_cpu_vec_f32().expect("read back f32 output")
}

fn report(
    shape: (usize, usize),
    m: usize,
    arm: &str,
    us: f64,
    bytes: f64,
    got: &[f32],
    want: &[f32],
) {
    let acc = accuracy(got, want);
    let gbs = bytes / (us * 1e-6) / 1e9;
    eprintln!(
        "{:>10} {m:>3} {arm:<16} {us:>10.1} {gbs:>8.1} {:>10.2e} {:>10.6}",
        format!("{}x{}", shape.0, shape.1),
        acc.rel_l2,
        acc.cosine
    );
}

fn f32_dtype() -> DType {
    DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    }
}

fn routes_observed() -> Vec<String> {
    grim_backend_rocm::kernel_route_snapshot()
        .into_iter()
        .filter(|(_, c)| *c > 0)
        .map(|(name, c)| format!("{name}={c}"))
        .collect()
}

fn run_shape(dev: &RocmDevice, n: usize, k: usize) {
    let shape = (n, k);
    eprintln!("\n=== Q4_K weight [{n}, {k}] ===");

    let w_host = synth_weights(n, k);
    let packed = grim_quant::quant_q4k(&w_host).expect("quant_q4k");
    let w_deq = grim_quant::dequant_q4k(&packed, n * k).expect("dequant_q4k");

    let f32ty = f32_dtype();
    let u8ty = DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    };
    let q4kty = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q4K),
    };

    let b_dev = MemoryOps::from_cpu_bytes(dev, &packed, &Shape::new(vec![n * k]), q4kty)
        .expect("upload Q4_K weight");
    let b = as_rocm(b_dev.as_ref()).expect("b is rocm");

    let q4k_bytes = (n * k / 256 * 144) as f64;

    eprintln!(
        "{:>10} {:>3} {:<16} {:>10} {:>8} {:>10} {:>10}",
        "shape", "m", "arm", "median_us", "GB/s", "rel_L2", "cosine"
    );

    for m in MS {
        let a_host = synth_act(m, k);
        let a_dev = CoreTensorOps::from_cpu(dev, &a_host, &Shape::new(vec![m, k]), f32ty.clone())
            .expect("upload A");
        let a = as_rocm(a_dev.as_ref()).expect("a is rocm");
        let want = cpu_ref_matmul(&a_host, &w_deq, m, n, k);
        let out_shape = Shape::new(vec![m, n]);

        // (a) rocBLAS f16 arm, reachable only through the dispatch. Route-check
        // that the dequant+rocBLAS branch actually ran before reporting.
        grim_backend_rocm::reset_kernel_route_counters();
        let mut last: Option<Box<dyn BackendStorage>> = None;
        let roc_us = time_median_us(dev, || {
            let (out_s, handle) = dev
                .quantized_matmul(
                    a_dev.as_ref(),
                    b_dev.as_ref(),
                    &[],
                    QuantFormat::Q4K,
                    &out_shape,
                )
                .expect("quantized_matmul");
            handle.synchronize().expect("dispatch sync");
            last = Some(out_s);
        });
        let got = last
            .expect("dispatch produced an output")
            .to_cpu_vec_f32()
            .expect("readback");
        let routes = routes_observed();
        let took_rocblas = routes
            .iter()
            .any(|r| r.starts_with("grim_dequant_q4k_f16="));
        if took_rocblas {
            report(shape, m, "rocBLAS f16", roc_us, q4k_bytes, &got, &want);
        } else {
            eprintln!(
                "{:>10} {m:>3} {:<16} {roc_us:>10.1} {:>8} {:>10} {:>10} (dispatch left the rocBLAS branch)",
                format!("{}x{}", n, k),
                "rocBLAS f16",
                "-",
                "-",
                "-"
            );
        }
        eprintln!(
            "{:>10} {m:>3} {:<16} routes observed: {}",
            format!("{}x{}", n, k),
            "dispatch route",
            if routes.is_empty() {
                "(none recorded)".to_string()
            } else {
                routes.join(", ")
            }
        );

        // (b) 64x128 big-tile Q4_K WMMA, production a16 shape.
        let out_big = MemoryOps::alloc_storage(dev, &out_shape, f32ty.clone()).expect("alloc out");
        let ob = as_rocm(out_big.as_ref()).expect("out rocm");
        let big_us = time_median_us(dev, || {
            dev.launch_wmma_big64x128_q4k_a16_for_ab(a, b, ob, m, n, k)
                .expect("big64x128");
        });
        report(
            shape,
            m,
            "big64x128",
            big_us,
            q4k_bytes,
            &read_f32(out_big.as_ref()),
            &want,
        );

        // (c) dot4 Q4_K x Q8_1 path.
        let q81_bytes = (k / 32) * 36 * m;
        let act = MemoryOps::alloc_storage(dev, &Shape::new(vec![q81_bytes]), u8ty.clone())
            .expect("alloc q81");
        let act_r = as_rocm(act.as_ref()).expect("q81 rocm");
        let out_dot4 = MemoryOps::alloc_storage(dev, &out_shape, f32ty.clone()).expect("alloc out");
        let o4 = as_rocm(out_dot4.as_ref()).expect("out rocm");
        let dot4_us = time_median_us(dev, || {
            dev.launch_quantize_q8_1(a, act_r, m, k)
                .expect("q81 quantize");
            dev.launch_dot4_q4k_q81_gemv_for_ab(act_r, b, o4, m, n, k)
                .expect("dot4 q81");
        });
        report(
            shape,
            m,
            "dot4 q81",
            dot4_us,
            q4k_bytes,
            &read_f32(out_dot4.as_ref()),
            &want,
        );
    }
}

#[test]
#[ignore = "GPU measurement: run with GRIM_RUN_GPU_TEST=1 cargo test --release -p grim-backend-rocm --test midm_crossover -- --ignored --nocapture --test-threads=1"]
fn midm_crossover() {
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 and a ROCm device");
        return;
    };
    for (n, k) in [(4096usize, 5120usize), (5120, 17408)] {
        run_shape(&dev, n, k);
    }
}
