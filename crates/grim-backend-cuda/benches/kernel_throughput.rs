//! GPU micro-benchmarks for the CUDA backend's kernels.
//!
//! Run: `cargo bench -p grim-backend-cuda --bench kernel_throughput [-- <filter>]`
//!
//! GPU-gated like the device tests: with no CUDA device the binary prints a
//! skip line and exits successfully. Each case warms up, then reports the
//! median wall time of `ITERS` fully-synchronized launches (so launch latency
//! is included, matching how the engine consumes the handle) and, for
//! memory-bound cases, the effective GB/s.

use std::time::Instant;

use grim_backend_cuda::{CoreTensorOps, CudaDevice, DType, Shape};

const WARMUP: usize = 5;
const ITERS: usize = 20;

fn bench_device() -> Option<CudaDevice> {
    unsafe { std::env::set_var("GRIM_CUDA_ORDINAL_OVERRIDE", "0") };
    CudaDevice::probe().ok()?.into_iter().next()
}

/// Median of `ITERS` timed runs after `WARMUP` untimed ones.
fn median_secs<F: FnMut()>(mut f: F) -> f64 {
    for _ in 0..WARMUP {
        f();
    }
    let mut samples = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let t = Instant::now();
        f();
        samples.push(t.elapsed().as_secs_f64());
    }
    samples.sort_by(|a, b| a.partial_cmp(b).expect("timing is finite"));
    samples[samples.len() / 2]
}

fn report(name: &str, secs: f64, bytes: Option<usize>, flops: Option<u64>) {
    let bw = match bytes {
        Some(b) if secs > 0.0 => format!(" {:>8.1} GB/s", b as f64 / secs / 1e9),
        _ => String::new(),
    };
    let fl = match flops {
        Some(f) if secs > 0.0 => format!(" {:>9.1} GFLOP/s", f as f64 / secs / 1e9),
        _ => String::new(),
    };
    println!("{name:<34} {:>9.3} ms{bw}{fl}", secs * 1e3);
}

/// Ramps the GPU clocks before any case is timed: otherwise the first case in
/// the process measures 5-10x slower than the same case later on.
fn warm_gpu(dev: &CudaDevice) {
    let shape = Shape::new(vec![8 * 1024 * 1024]);
    let a = dev
        .from_cpu(&vec![1.0f32; shape.elem_count()], &shape, DType::F32)
        .expect("warm a");
    let b = dev
        .from_cpu(&vec![2.0f32; shape.elem_count()], &shape, DType::F32)
        .expect("warm b");
    for _ in 0..20 {
        let (_o, h) = dev.add(a.as_ref(), b.as_ref(), &shape).expect("warm add");
        h.synchronize().expect("warm sync");
    }
}

fn main() {
    let Some(dev) = bench_device() else {
        eprintln!("no CUDA device; skipping kernel_throughput");
        return;
    };
    warm_gpu(&dev);
    // `cargo bench -- <filter>` passes `--bench` first; take the first
    // non-flag argument as an optional case-name substring.
    let filter = std::env::args()
        .skip(1)
        .find(|a| !a.starts_with('-'))
        .unwrap_or_default();
    let want = |name: &str| filter.is_empty() || name.contains(&filter);

    // 16 Mi elements = 64 MiB per f32 tensor; override with GRIM_BENCH_N.
    let n: usize = std::env::var("GRIM_BENCH_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16 * 1024 * 1024);
    let shape = Shape::new(vec![n]);
    let data: Vec<f32> = (0..n).map(|i| (i as f32 * 1e-6).sin()).collect();
    let a = dev.from_cpu(&data, &shape, DType::F32).expect("upload a");
    let b = dev.from_cpu(&data, &shape, DType::F32).expect("upload b");

    if want("add") {
        let secs = median_secs(|| {
            let (_o, h) = dev.add(a.as_ref(), b.as_ref(), &shape).expect("add");
            h.synchronize().expect("sync add");
        });
        report(&format!("add [{n} f32]"), secs, Some(3 * n * 4), Some(n as u64));
    }

    if want("silu_mul") {
        let secs = median_secs(|| {
            let (_o, h) = dev
                .silu_mul(a.as_ref(), b.as_ref(), &shape)
                .expect("silu_mul");
            h.synchronize().expect("sync silu_mul");
        });
        report(&format!("silu_mul [{n} f32]"), secs, Some(3 * n * 4), None);
    }

    if want("rms_norm") {
        let rows = 4096;
        let cols = n / rows;
        let ns = Shape::new(vec![rows, cols]);
        let w = dev
            .from_cpu(&vec![1.0f32; cols], &Shape::new(vec![cols]), DType::F32)
            .expect("upload w");
        let secs = median_secs(|| {
            let (_o, h) = dev.rms_norm(a.as_ref(), w.as_ref(), 1e-6, &ns).expect("rms");
            h.synchronize().expect("sync rms");
        });
        report(&format!("rms_norm [{rows}x{cols}]"), secs, Some(2 * n * 4), Some((3 * n) as u64));
    }

    if want("softmax") {
        let rows = 4096;
        let cols = n / rows;
        let ns = Shape::new(vec![rows, cols]);
        let secs = median_secs(|| {
            let (_o, h) = dev.softmax(a.as_ref(), &ns).expect("softmax");
            h.synchronize().expect("sync softmax");
        });
        report(&format!("softmax [{rows}x{cols}]"), secs, Some(2 * n * 4), Some((4 * n) as u64));
    }

    if want("qkv_attention") {
        // One decode token, 32 heads of 128, 2048 cached KV positions, GQA 4:1.
        let (heads, kv_heads, hd, kv_len) = (32usize, 8usize, 128usize, 2048usize);
        let q = dev
            .from_cpu(&vec![0.01f32; heads * hd], &Shape::new(vec![1, heads, hd]), DType::F32)
            .expect("upload q");
        let k = dev
            .from_cpu(
                &vec![0.01f32; kv_len * kv_heads * hd],
                &Shape::new(vec![kv_len, kv_heads, hd]),
                DType::F32,
            )
            .expect("upload k");
        let v = dev
            .from_cpu(
                &vec![0.01f32; kv_len * kv_heads * hd],
                &Shape::new(vec![kv_len, kv_heads, hd]),
                DType::F32,
            )
            .expect("upload v");
        let out = Shape::new(vec![1, heads * hd]);
        let secs = median_secs(|| {
            let (_o, h) = dev
                .qkv_attention(q.as_ref(), k.as_ref(), v.as_ref(), kv_heads, kv_len, kv_len as u32 - 1, None, &out, None, None)
                .expect("qkv");
            h.synchronize().expect("sync qkv");
        });
        report("qkv_attention decode [32h, kv 2048]", secs, None, Some((4 * heads * hd * kv_len) as u64));
    }

    if want("moe_dispatch") {
        // 8 experts, 8 routed pairs, hidden = inter = 1024 (serial per-pair kernel).
        let (hidden, inter, experts, pairs) = (1024usize, 1024usize, 8usize, 8usize);
        let batch = pairs;
        let x = dev
            .from_cpu(&vec![0.01f32; batch * hidden], &Shape::new(vec![batch, hidden]), DType::F32)
            .expect("moe x");
        let gw = dev
            .from_cpu(
                &vec![0.01f32; experts * inter * hidden],
                &Shape::new(vec![experts * inter * hidden]),
                DType::F32,
            )
            .expect("moe gate");
        let uw = dev
            .from_cpu(
                &vec![0.01f32; experts * inter * hidden],
                &Shape::new(vec![experts * inter * hidden]),
                DType::F32,
            )
            .expect("moe up");
        let dw = dev
            .from_cpu(
                &vec![0.01f32; experts * hidden * inter],
                &Shape::new(vec![experts * hidden * inter]),
                DType::F32,
            )
            .expect("moe down");
        let tok_bytes: Vec<u8> = (0..pairs)
            .flat_map(|i| ((i % batch) as u32).to_le_bytes())
            .collect();
        let exp_bytes: Vec<u8> = (0..pairs)
            .flat_map(|i| ((i % experts) as u32).to_le_bytes())
            .collect();
        let wt_bytes: Vec<u8> = (0..pairs).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        let mk = |bytes: &[u8], label: &str| {
            grim_backend_cuda::CudaStorage::copy_from_host_raw_bytes(
                bytes,
                &Shape::new(vec![pairs]),
                DType::F32,
                dev.ordinal(),
            )
            .unwrap_or_else(|e| panic!("moe {label}: {e}"))
        };
        let tok = mk(&tok_bytes, "tok");
        let exp = mk(&exp_bytes, "exp");
        let wt = mk(&wt_bytes, "wt");
        let out = Shape::new(vec![batch, hidden]);
        let secs = median_secs(|| {
            let (_o, h) = dev
                .moe_fused_dispatch(
                    x.as_ref(),
                    gw.as_ref(),
                    uw.as_ref(),
                    dw.as_ref(),
                    &tok,
                    &exp,
                    &wt,
                    &out,
                    hidden as u32,
                    inter as u32,
                    experts as u32,
                    batch as u32,
                    1.0,
                )
                .expect("moe");
            h.synchronize().expect("sync moe");
        });
        report("moe_dispatch [8 pairs, 8 exp, 1k]", secs, None, Some((2 * 3 * pairs * hidden * inter) as u64));
    }

    if want("q8_0_gemm") {
        use grim_tensor::dtype::{ArithType, KQuantScheme, Storage};
        use grim_tensor::{MemoryOps, QuantOps};
        let m: usize = std::env::var("GRIM_BENCH_M")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8);
        let (k, n) = (4096usize, 4096usize);
        let a = dev
            .from_cpu(&vec![0.01f32; m * k], &Shape::new(vec![m, k]), DType::F32)
            .expect("a");
        let b_src: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.013).cos()).collect();
        let b_packed = grim_quant::quant_q80(&b_src).expect("quant_q80");
        let b = dev
            .from_cpu_bytes(
                &b_packed,
                &Shape::new(vec![k, n]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::KQuant(KQuantScheme::Q80),
                },
            )
            .expect("b");
        let out = Shape::new(vec![m, n]);
        let secs = median_secs(|| {
            let (_o, h) = dev
                .fused_quant_gemm(a.as_ref(), b.as_ref(), grim_tensor::QuantFormat::Q8_0, &out)
                .expect("q8_0 gemm");
            h.synchronize().expect("sync q8_0");
        });
        report(&format!("q8_0 fused gemm [{m}x{n}x{k}]"), secs, Some(b_packed.len()), Some((2 * m * n * k) as u64));
    }

    if want("matmul") {
        // Dense f32 compute probe through cuBLAS SGEMM: 2048^3 MACs.
        let (m, n, k) = (2048usize, 2048usize, 2048usize);
        let a = dev
            .from_cpu(&vec![0.01f32; m * k], &Shape::new(vec![m, k]), DType::F32)
            .expect("mm a");
        let b = dev
            .from_cpu(&vec![0.01f32; n * k], &Shape::new(vec![n, k]), DType::F32)
            .expect("mm b");
        let out = Shape::new(vec![m, n]);
        let secs = median_secs(|| {
            let (_o, h) = dev.matmul(a.as_ref(), b.as_ref(), &out).expect("matmul");
            h.synchronize().expect("sync matmul");
        });
        report(
            &format!("matmul f32 [{m}x{n}x{k}]"),
            secs,
            None,
            Some(2 * (m * n * k) as u64),
        );
    }
}
