//! Measurement spike: u4-lane / V_DOT8 W4A4 vs the Q4_K arms at mid-M.
//!
//! QUESTION: the u4-lane W4A4 route is wired only for m <= 4
//! (`try_u4_lane_decode`). Does it beat the Q4_K arms the dispatch really
//! picks at m = 8, 16, 32, 64?
//!
//! METHOD
//! - Synthetic Q4_K weights for [4096, 5120] and [5120, 17408], packed with
//!   `grim_quant::quant_q4k` from a deterministic pseudo-random stream with
//!   per-row amplitude variation, so the block scales vary like a real tensor.
//! - u4 lanes come from the production Q4_K converter
//!   (`u4_lane_weights` -> `requant_kquant_to_whitecrow`: exact Q4_K dequant,
//!   then `quant_ostquant_w4_group128`). CityCrow's `repack_to_u4_lanes`
//!   accepts only GsqRco3p5 in this tree and refuses Q4_K; this test records
//!   that refusal rather than pretending otherwise.
//! - Arms, each timed with a device sync around one launch, 3 warmups + 25
//!   iterations, median reported:
//!       u4 (qact+dot8)  `launch_w4a4_ostquant_gemv`: activation u4 quant + GEMV
//!       u4 (dot8 only)  `launch_dot8_w4a4_gemv` on pre-quantized activations
//!       q4k big64x128   `launch_wmma_big64x128_q4k_a16_for_ab` (production a16 shape)
//!       q4k dot4 q81    `launch_quantize_q8_1` + `launch_dot4_q4k_q81_gemv_for_ab`
//!                       (routes internally: rows_r4 at m=8, mmq iu8 at m>=16 on gfx12)
//!       q4k dispatch    `quantized_matmul`, i.e. what the real dispatch picks:
//!                       dot4 variants at m <= 63, dequant+rocBLAS f16 at m >= 64
//! - Accuracy: each arm's output against a CPU f64-accumulated reference
//!   built from the exact Q4_K dequantization (`grim_quant::dequant_q4k`).
//!   rel_L2 = ||arm - ref|| / ||ref|| and cosine. Numbers only, no pass/fail.
//!
//! GB/s is effective weight bandwidth using the resident weight bytes
//! (4.5 bpw for Q4_K, 4.0 bpw + group scales for u4 lanes). The rocBLAS-f16
//! dispatch arm additionally materializes the weight as f16, so its effective
//! number is optimistic; compare microseconds for that arm.
//!
//! RUN (GPU required):
//!   GRIM_RUN_GPU_TEST=1 cargo test --release -p grim-backend-rocm \
//!     --test u4lane_midm_spike -- --ignored --nocapture --test-threads=1
//!
//! VERDICT: DO NOT WIRE as a default (measured 2026-12-03, gfx1201 RX 9070 XT).
//! The u4 path is the FASTEST arm at every measured m on both shapes:
//!   [5120,17408] m=8/16/32/64: u4 120/210/379/729 us vs 216/421/549/3718 us
//!   for the arm the Q4_K dispatch really picks, and vs 265/482/657/1527 us
//!   for dot4q81 and 1468/1537/1788/2096 us for big64x128.
//! But it pays rel_L2 1.4e-1 (cosine 0.990) against the exact Q4_K dequant
//! reference, where the Q4_K arms measure 5.1e-3 (dot4 q81, cosine 0.999987),
//! 2.9e-4 (big64x128) and 2.9e-4 (rocBLAS f16). That is ~28x the dot4 error
//! and ~500x the WMMA error -- a W4A4 format limit, not a kernel bug. The
//! speed edge also erodes with m (at [4096,5120] m=32: 135 vs 142 us, 5%)
//! because dot8 is a per-row GEMV that re-reads the weight per row while the
//! Q4_K arms share it across rows. Wire only behind an explicit opt-in
//! switch, if at all; the Q4_K arms are the better default.
//!
//! Side observation (not acted on -- dispatch is out of scope here): at m=64
//! the dispatch picks dequant+rocBLAS f16, which is the SLOWEST arm measured
//! (725 us / 3718 us) -- slower than both big64x128 (599/2096) and dot4q81
//! (354/1527) on the same shapes.

use std::time::Instant;

use grim_backend_rocm::{as_rocm, require_gpu_device, RocmDevice};
use grim_tensor::{
    ArithType, BackendStorage, CoreTensorOps, DType, KQuantScheme, MemoryOps, QuantFormat, QuantOps,
    Shape, Storage,
};

const ITERS: usize = 25;
const WARMUP: usize = 3;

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

fn report(shape: (usize, usize), m: usize, arm: &str, us: f64, bytes: f64, got: &[f32], want: &[f32]) {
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
    let u32ty = DType {
        arith: ArithType::U32,
        storage: Storage::Native,
    };
    let q4kty = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q4K),
    };

    // Shape is the ELEMENT count: `requant_kquant_to_whitecrow` checks
    // expected_bytes(elem_count) == w.bytes, and for Q4_K that is
    // ceil(n*k/256)*144 == packed.len().
    let b_dev = MemoryOps::from_cpu_bytes(dev, &packed, &Shape::new(vec![n * k]), q4kty)
        .expect("upload Q4_K weight");
    let b = as_rocm(b_dev.as_ref()).expect("b is rocm");

    // CityCrow's repack is GsqRco3p5-only in this tree. Record its answer for
    // a Q4_K tensor instead of silently switching formats.
    match grim_quant::citycrow::repack_to_u4_lanes(&packed, n, k, KQuantScheme::Q4K) {
        Ok(_) => eprintln!("[u4] citycrow repack accepted Q4_K (unexpected in this tree)"),
        Err(e) => eprintln!("[u4] citycrow repack_to_u4_lanes(Q4_K) refused: {e}"),
    }

    let t_conv = Instant::now();
    let lanes = dev
        .u4_lane_weights(b, n, k, KQuantScheme::Q4K)
        .expect("Q4_K -> u4 lane conversion");
    eprintln!("[u4] lane conversion: {:.1} ms (one-time, excluded from timings)",
        t_conv.elapsed().as_secs_f64() * 1e3);
    let qw = lanes.qweight_rocm().expect("lanes qweight");
    let sc = lanes.scales_rocm().expect("lanes scales");
    let zr = lanes.zeros_rocm().expect("lanes zeros");

    let q4k_bytes = (n * k / 256 * 144) as f64;
    let u4_bytes = (n * k / 2 + n * (k / 128) * 3) as f64;

    eprintln!(
        "{:>10} {:>3} {:<16} {:>10} {:>8} {:>10} {:>10}",
        "shape", "m", "arm", "median_us", "GB/s", "rel_L2", "cosine"
    );

    for m in [8usize, 16, 32, 64] {
        let a_host = synth_act(m, k);
        let a_dev = CoreTensorOps::from_cpu(dev, &a_host, &Shape::new(vec![m, k]), f32ty.clone())
            .expect("upload A");
        let a = as_rocm(a_dev.as_ref()).expect("a is rocm");
        let want = cpu_ref_matmul(&a_host, &w_deq, m, n, k);
        let out_shape = Shape::new(vec![m, n]);

        // (a) u4 full path: activation quantization + dot8 GEMV.
        let out_u4 = MemoryOps::alloc_storage(dev, &out_shape, f32ty.clone()).expect("alloc out");
        let o_u4 = as_rocm(out_u4.as_ref()).expect("out rocm");
        let u4_us = time_median_us(dev, || {
            dev.launch_w4a4_ostquant_gemv(a, qw, sc, zr, o_u4, m, n, k)
                .expect("u4 qact+gemv");
        });
        report(shape, m, "u4 qact+dot8", u4_us, u4_bytes, &read_f32(out_u4.as_ref()), &want);

        // (a2) dot8 GEMV alone, on activations quantized once up front.
        let n_groups = k / 128;
        let codes = MemoryOps::alloc_storage(dev, &Shape::new(vec![m * n_groups * 16]), u32ty.clone())
            .expect("alloc codes");
        let ascales = MemoryOps::alloc_storage(dev, &Shape::new(vec![m * n_groups]), f32ty.clone())
            .expect("alloc scales");
        let asums = MemoryOps::alloc_storage(dev, &Shape::new(vec![m * n_groups]), u32ty.clone())
            .expect("alloc sums");
        let c = as_rocm(codes.as_ref()).expect("codes rocm");
        let s = as_rocm(ascales.as_ref()).expect("scales rocm");
        let u = as_rocm(asums.as_ref()).expect("sums rocm");
        dev.launch_quantize_u4_group128(a, c, s, u, m, k)
            .expect("quantize u4 activations");
        let out_dot8 = MemoryOps::alloc_storage(dev, &out_shape, f32ty.clone()).expect("alloc out");
        let o8 = as_rocm(out_dot8.as_ref()).expect("out rocm");
        let dot8_us = time_median_us(dev, || {
            dev.launch_dot8_w4a4_gemv(c, s, u, qw, sc, zr, o8, m, n, k)
                .expect("dot8 gemv");
        });
        report(shape, m, "u4 dot8 only", dot8_us, u4_bytes, &read_f32(out_dot8.as_ref()), &want);

        // (b) 64x128 big-tile Q4_K WMMA, production a16 shape.
        let out_big = MemoryOps::alloc_storage(dev, &out_shape, f32ty.clone()).expect("alloc out");
        let ob = as_rocm(out_big.as_ref()).expect("out rocm");
        let big_us = time_median_us(dev, || {
            dev.launch_wmma_big64x128_q4k_a16_for_ab(a, b, ob, m, n, k)
                .expect("big64x128");
        });
        report(shape, m, "q4k big64x128", big_us, q4k_bytes, &read_f32(out_big.as_ref()), &want);

        // (d) dot4 Q4_K x Q8_1 path the dispatch takes at m <= 63.
        let q81_bytes = (k / 32) * 36 * m;
        let act = MemoryOps::alloc_storage(dev, &Shape::new(vec![q81_bytes]), u8ty.clone())
            .expect("alloc q81");
        let act_r = as_rocm(act.as_ref()).expect("q81 rocm");
        let out_dot4 = MemoryOps::alloc_storage(dev, &out_shape, f32ty.clone()).expect("alloc out");
        let o4 = as_rocm(out_dot4.as_ref()).expect("out rocm");
        let dot4_us = time_median_us(dev, || {
            dev.launch_quantize_q8_1(a, act_r, m, k).expect("q81 quantize");
            dev.launch_dot4_q4k_q81_gemv_for_ab(act_r, b, o4, m, n, k)
                .expect("dot4 q81");
        });
        report(shape, m, "q4k dot4q81", dot4_us, q4k_bytes, &read_f32(out_dot4.as_ref()), &want);

        // (e) the real dispatch: record what it routes to, then time it.
        grim_backend_rocm::reset_kernel_route_counters();
        let mut last: Option<Box<dyn BackendStorage>> = None;
        let disp_us = time_median_us(dev, || {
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
        let got = last.expect("dispatch produced an output").to_cpu_vec_f32().expect("readback");
        report(shape, m, "q4k dispatch", disp_us, q4k_bytes, &got, &want);
        let routes: Vec<String> = grim_backend_rocm::kernel_route_snapshot()
            .into_iter()
            .filter(|(_, c)| *c > 0)
            .map(|(name, c)| format!("{name}={c}"))
            .collect();
        eprintln!(
            "{:>10} {m:>3} {:<16} routes observed: {}",
            format!("{}x{}", n, k),
            "dispatch route",
            if routes.is_empty() { "(none recorded)".to_string() } else { routes.join(", ") }
        );
    }
}

#[test]
#[ignore = "GPU measurement spike: run with GRIM_RUN_GPU_TEST=1 cargo test --release -p grim-backend-rocm --test u4lane_midm_spike -- --ignored --nocapture --test-threads=1"]
fn u4lane_midm_spike() {
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 and a ROCm device");
        return;
    };
    for (n, k) in [(4096usize, 5120usize), (5120, 17408)] {
        run_shape(&dev, n, k);
    }
}
