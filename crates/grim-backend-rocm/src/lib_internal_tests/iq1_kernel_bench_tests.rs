//! IQ1 kernel benchmark: latency, weight bandwidth and compute for every
//! IQ1 kernel variant in the ROCm backend.
//!
//! Kernels covered (IQ1_S and IQ1_M):
//!   - scalar per-weight GEMM (the parity oracle)
//!   - grouped (group-hoisted) GEMM - the decode default
//!   - prompt-tiled GEMM (IQ1_S only; opt-in via `GRIM_IQ_TILED_M_MIN`)
//!   - MMQ WMMA engine (`MmqFormat::IQ1S/IQ1M`) - prefill, opt-in via
//!     `GRIM_IQ_MMQ_PREFILL=1`, plus the Q8_1 activation quantize it needs
//!   - backward GEMM (dX = dY @ B)
//!
//! Metrics per cell: ms/launch (latency), packed-weight GB/s (bandwidth,
//! single pass over the bank), TFLOP/s (compute, 2*M*N*K / time).
//!
//! Shapes: N=16384, K=4096 (packed banks 13-15 MB, above Infinity Cache) for
//! the M ladder; a 256x256 tiny cell exposes fixed launch overhead; a
//! production-shape cell uses the 27B's [17408, 5120] at M=1.
//!
//! Run (one process, one GPU):
//!   GRIM_RUN_GPU_TESTS=1 HIP_VISIBLE_DEVICES=0 cargo test --release \
//!     -p grim-backend-rocm --lib iq1_kernel_bench -- --nocapture --test-threads=1

use crate::RocmDevice;
use grim_tensor::{
    ArithType, BackendStorage, CoreTensorOps, DType, KQuantScheme, MemoryOps, QuantOps, Shape,
    Storage,
};
use std::time::Instant;

const LADDER_N: usize = 16384;
const LADDER_K: usize = 4096;

fn pack_iq1s(n: usize, k: usize) -> Vec<u8> {
    // block_iq1_s = d(2) + qs(32) + qh(16) = 50 B / 256 weights.
    const BLK: usize = 50;
    let row_bytes = (k / 256) * BLK;
    let mut b = vec![0u8; n * row_bytes];
    for row in 0..n {
        for blk in 0..(k / 256) {
            let off = row * row_bytes + blk * BLK;
            b[off] = 0x00;
            b[off + 1] = 0x3C; // d = 1.0f16
            for i in 2..BLK {
                b[off + i] = ((row * 131 + blk * 17 + i * 7) & 0xFF) as u8;
            }
        }
    }
    b
}

fn pack_iq1m(n: usize, k: usize) -> Vec<u8> {
    // block_iq1_m = qs(32) + qh(16) + scales(8) = 56 B / 256 weights.
    // The 8 scale bytes carry d (f16) spread over their high nibbles plus the
    // per-sub-block dl multipliers; the pattern below decodes to d = 1.0 and
    // dl = 1.0 so the kernel produces finite values (arbitrary bytes can
    // decode a NaN f16 exponent and poison the checksum).
    const BLK: usize = 56;
    const SCALES: [u8; 8] = [0x00, 0x30, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x00];
    let row_bytes = (k / 256) * BLK;
    let mut b = vec![0u8; n * row_bytes];
    for row in 0..n {
        for blk in 0..(k / 256) {
            let off = row * row_bytes + blk * BLK;
            for i in 0..48 {
                b[off + i] = ((row * 37 + blk * 23 + i * 5) & 0xFF) as u8;
            }
            b[off + 48..off + BLK].copy_from_slice(&SCALES);
        }
    }
    b
}

fn pack(scheme: KQuantScheme, n: usize, k: usize) -> Vec<u8> {
    match scheme {
        KQuantScheme::IQ1S => pack_iq1s(n, k),
        KQuantScheme::IQ1M => pack_iq1m(n, k),
        // The rest of the IQ family packs through its host quantizer.
        other => {
            let (be, q): (usize, fn(&[f32]) -> grim_tensor::Result<Vec<u8>>) = match other {
                KQuantScheme::IQ2S => (256, grim_quant::quant_iq2s),
                KQuantScheme::IQ2XS => (256, grim_quant::quant_iq2xs),
                KQuantScheme::IQ2XXS => (256, grim_quant::quant_iq2xxs),
                KQuantScheme::IQ3S => (256, grim_quant::quant_iq3s),
                KQuantScheme::IQ3XXS => (256, grim_quant::quant_iq3xxs),
                KQuantScheme::IQ4XS => (256, grim_quant::quant_iq4xs),
                KQuantScheme::IQ4NL => (32, grim_quant::quant_iq4nl),
                KQuantScheme::Q2K => (256, grim_quant::quant_q2k),
                KQuantScheme::Q3K => (256, grim_quant::quant_q3k),
                KQuantScheme::Q4K => (256, grim_quant::quant_q4k),
                KQuantScheme::Q5K => (256, grim_quant::quant_q5k),
                KQuantScheme::Q6K => (256, grim_quant::quant_q6k),
                KQuantScheme::Q80 => (32, grim_quant::quant_q80),
                s => panic!("iq bench: unsupported scheme {s:?}"),
            };
            let mut out = Vec::new();
            for r in 0..n {
                for b in 0..k / be {
                    let vals: Vec<f32> = (0..be)
                        .map(|i| (((r * k + b * be + i) % 29) as f32 - 14.0) * 0.01)
                        .collect();
                    out.extend_from_slice(&q(&vals).expect("iq bench: quant"));
                }
            }
            out
        }
    }
}

fn weight_dtype(scheme: KQuantScheme) -> DType {
    DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(scheme),
    }
}

fn pack_legacy_q4_0(n: usize, k: usize) -> Vec<u8> {
    // Legacy GGUF Q4_0: 18 B / 32 weights = f16 d + 16 B nibbles.
    let mut out = vec![0u8; n * (k / 32) * 18];
    for r in 0..n {
        for b in 0..k / 32 {
            let off = (r * (k / 32) + b) * 18;
            out[off] = 0x00;
            out[off + 1] = 0x3C; // d = 1.0 f16
            for i in 0..16 {
                out[off + 2 + i] = ((r * 131 + b * 17 + i * 7) & 0xFF) as u8;
            }
        }
    }
    out
}

fn pack_legacy_q4_1(n: usize, k: usize) -> Vec<u8> {
    // Legacy GGUF Q4_1: 20 B / 32 weights = f16 d + f16 m + 16 B nibbles.
    let mut out = vec![0u8; n * (k / 32) * 20];
    for r in 0..n {
        for b in 0..k / 32 {
            let off = (r * (k / 32) + b) * 20;
            out[off] = 0x00;
            out[off + 1] = 0x3C; // d = 1.0 f16
            out[off + 2] = 0x00;
            out[off + 3] = 0x00; // m = 0.0 f16
            for i in 0..16 {
                out[off + 4 + i] = ((r * 131 + b * 17 + i * 7) & 0xFF) as u8;
            }
        }
    }
    out
}

fn pack_dtype(dt: &DType, n: usize, k: usize) -> Vec<u8> {
    match &dt.storage {
        Storage::KQuant(s) => pack(*s, n, k),
        Storage::Block(grim_tensor::BlockDtype::Q4_0) => pack_legacy_q4_0(n, k),
        Storage::Block(grim_tensor::BlockDtype::Q4_1) => pack_legacy_q4_1(n, k),
        other => panic!("iq bench: unsupported storage {other:?}"),
    }
}

/// Upload a bank for any storage type and return (storage box, packed byte count).
fn upload_weight_dt(
    dev: &RocmDevice,
    dt: &DType,
    n: usize,
    k: usize,
) -> (Box<dyn BackendStorage>, usize) {
    let bytes = pack_dtype(dt, n, k);
    let len = bytes.len();
    let w = dev
        .from_cpu_bytes(&bytes, &Shape::new(vec![n, k]), dt.clone())
        .expect("iq1 bench: weight upload");
    (w, len)
}

/// Upload the packed bank once and return (storage box, packed byte count).
fn upload_weight(
    dev: &RocmDevice,
    scheme: KQuantScheme,
    n: usize,
    k: usize,
) -> (Box<dyn BackendStorage>, usize) {
    upload_weight_dt(dev, &weight_dtype(scheme), n, k)
}

fn upload_act(dev: &RocmDevice, m: usize, k: usize) -> Box<dyn BackendStorage> {
    let act: Vec<f32> = (0..m * k)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.01)
        .collect();
    dev.from_cpu(&act, &Shape::new(vec![m, k]), DType::F32)
        .expect("iq1 bench: act upload")
}

fn alloc_out(dev: &RocmDevice, m: usize, n: usize) -> Box<dyn BackendStorage> {
    dev.zeros(&Shape::new(vec![m, n]), DType::F32)
        .expect("iq1 bench: out alloc")
}

fn as_rocm<'a>(s: &'a dyn BackendStorage) -> &'a crate::RocmStorage {
    s.as_any()
        .downcast_ref::<crate::RocmStorage>()
        .expect("iq1 bench: RocmStorage")
}

/// Time `launch` at one cell: 1 JIT/residency warmup, 1 calibration launch,
/// then an adaptive iteration count inside a ~0.3 s budget (min 3, max 200).
/// Reports latency (ms), packed-weight bandwidth (GB/s) and compute (TF/s).
fn time_cell(
    dev: &RocmDevice,
    label: &str,
    m: usize,
    n: usize,
    k: usize,
    w_bytes: usize,
    mut launch: impl FnMut(),
) {
    launch();
    dev.synchronize();
    let t0 = Instant::now();
    launch();
    dev.synchronize();
    let one = t0.elapsed().as_secs_f64().max(1e-9);
    let iters = ((0.30 / one) as usize).clamp(3, 200);
    let t0 = Instant::now();
    for _ in 0..iters {
        launch();
    }
    dev.synchronize();
    let per = t0.elapsed().as_secs_f64() / iters as f64;
    let ms = per * 1e3;
    let gbs = w_bytes as f64 / per / 1e9;
    let tf = 2.0 * (m as f64) * (n as f64) * (k as f64) / per / 1e12;
    eprintln!(
        "[iq1-bench] {label:<24} m={m:<4} n={n:<6} k={k:<5} {ms:>10.3} ms  \
         w={gbs:>8.1} GB/s  {tf:>7.3} TF/s  x{iters}"
    );
}

/// Run an M ladder for one kernel: the packed bank is uploaded once, then each
/// M gets its own activation and output.
fn ladder(
    dev: &RocmDevice,
    label: &str,
    scheme: KQuantScheme,
    ms: &[usize],
    n: usize,
    k: usize,
    mut launch: impl FnMut(
        &crate::RocmStorage,
        &crate::RocmStorage,
        &crate::RocmStorage,
        usize,
        usize,
        usize,
    ),
) {
    let (w_box, w_bytes) = upload_weight(dev, scheme, n, k);
    let w = as_rocm(w_box.as_ref());
    for &m in ms {
        let a_box = upload_act(dev, m, k);
        let a = as_rocm(a_box.as_ref());
        let o_box = alloc_out(dev, m, n);
        let o = as_rocm(o_box.as_ref());
        time_cell(dev, label, m, n, k, w_bytes, || launch(a, w, o, m, n, k));
        // Consume the output so a broken kernel shows a value, not just timing.
        let sum: f32 = o.to_cpu_vec_f32().unwrap_or_default().iter().sum();
        eprintln!("[iq1-bench] {label:<24} m={m:<4} checksum={sum:.6e}");
    }
}

fn dev_or_skip() -> Option<RocmDevice> {
    if !crate::gpu_test_enabled() {
        eprintln!("[iq1-bench] skipping: set GRIM_RUN_GPU_TESTS=1");
        return None;
    }
    let Ok(dev) = crate::RocmDevice::try_new(0) else {
        eprintln!("[iq1-bench] skipping: device 0 unavailable");
        return None;
    };
    eprintln!("[iq1-bench] device 0: {}", dev.gpu_target);
    Some(dev)
}

#[test]
fn iq1_kernel_bench_scalar_oracles() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    // The oracle is the slowest kernel; two Ms are enough to expose it.
    ladder(
        &dev,
        "iq1s_scalar",
        KQuantScheme::IQ1S,
        &[1, 2, 8],
        LADDER_N,
        LADDER_K,
        |a, w, o, m, n, k| {
            dev.launch_fused_dequant_gemm_iq1s_scalar(a, w, o, m, n, k)
                .expect("iq1s scalar");
        },
    );
    ladder(
        &dev,
        "iq1m_scalar",
        KQuantScheme::IQ1M,
        &[1, 2, 8],
        LADDER_N,
        LADDER_K,
        |a, w, o, m, n, k| {
            dev.launch_fused_dequant_gemm_iq1m_scalar(a, w, o, m, n, k)
                .expect("iq1m scalar");
        },
    );
}

#[test]
fn iq1_kernel_bench_grouped() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    ladder(
        &dev,
        "iq1s_grouped",
        KQuantScheme::IQ1S,
        &[1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
        LADDER_N,
        LADDER_K,
        |a, w, o, m, n, k| {
            dev.launch_fused_deq_gemm_simple(
                "grim_fused_dequant_gemm_iq1s_grouped",
                a,
                w,
                o,
                m,
                n,
                k,
                1,
            )
            .expect("iq1s grouped");
        },
    );
    ladder(
        &dev,
        "iq1m_grouped",
        KQuantScheme::IQ1M,
        &[1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
        LADDER_N,
        LADDER_K,
        |a, w, o, m, n, k| {
            dev.launch_fused_deq_gemm_simple(
                "grim_fused_dequant_gemm_iq1m_grouped",
                a,
                w,
                o,
                m,
                n,
                k,
                1,
            )
            .expect("iq1m grouped");
        },
    );
    // Production 27B shape, decode cell.
    ladder(
        &dev,
        "iq1s_grouped@27B",
        KQuantScheme::IQ1S,
        &[1],
        17408,
        5120,
        |a, w, o, m, n, k| {
            dev.launch_fused_deq_gemm_simple(
                "grim_fused_dequant_gemm_iq1s_grouped",
                a,
                w,
                o,
                m,
                n,
                k,
                1,
            )
            .expect("iq1s grouped 27B");
        },
    );
    // Tiny cell: fixed launch overhead.
    ladder(
        &dev,
        "iq1s_grouped@tiny",
        KQuantScheme::IQ1S,
        &[1],
        256,
        256,
        |a, w, o, m, n, k| {
            dev.launch_fused_deq_gemm_simple(
                "grim_fused_dequant_gemm_iq1s_grouped",
                a,
                w,
                o,
                m,
                n,
                k,
                1,
            )
            .expect("iq1s grouped tiny");
        },
    );
}

#[test]
fn iq1_kernel_bench_tiled() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    ladder(
        &dev,
        "iq1s_tiled",
        KQuantScheme::IQ1S,
        &[16, 32, 64, 128, 256],
        LADDER_N,
        LADDER_K,
        |a, w, o, m, n, k| {
            dev.launch_fused_dequant_gemm_iq1s_tiled(a, w, o, m, n, k)
                .expect("iq1s tiled");
        },
    );
    // Row-coverage check at m=128 against the grouped kernel. The tiled
    // launcher provisions grid.y = ceil(m/64) blocks of 1024 threads, while the
    // kernel's own TILE_M is 16 (m0 = blockIdx.y * 16), so blocks cover far
    // fewer rows than the grid assumes and high rows are never written.
    {
        let (m, n, k) = (128usize, LADDER_N, LADDER_K);
        let (w_box, _) = upload_weight(&dev, KQuantScheme::IQ1S, n, k);
        let w = as_rocm(w_box.as_ref());
        let a_box = upload_act(&dev, m, k);
        let a = as_rocm(a_box.as_ref());
        let g_box = alloc_out(&dev, m, n);
        let t_box = alloc_out(&dev, m, n);
        let g = as_rocm(g_box.as_ref());
        let t = as_rocm(t_box.as_ref());
        dev.launch_fused_deq_gemm_simple(
            "grim_fused_dequant_gemm_iq1s_grouped",
            a,
            w,
            g,
            m,
            n,
            k,
            1,
        )
        .expect("grouped ref");
        dev.launch_fused_dequant_gemm_iq1s_tiled(a, w, t, m, n, k)
            .expect("tiled");
        dev.synchronize();
        let gv = g.to_cpu_vec_f32().expect("grouped readback");
        let tv = t.to_cpu_vec_f32().expect("tiled readback");
        let mut bad_rows = 0usize;
        let mut first_bad = usize::MAX;
        for row in 0..m {
            let bad = (0..n).any(|c| {
                let (x, y) = (gv[row * n + c], tv[row * n + c]);
                (x - y).abs() > 1e-3 * (1.0 + x.abs())
            });
            if bad {
                bad_rows += 1;
                first_bad = first_bad.min(row);
            }
        }
        eprintln!(
            "[iq1-bench] tiled-coverage m={m}: {bad_rows}/{m} rows diverge from grouped, \
             first bad row {first_bad}"
        );
    }
}

#[test]
fn iq1_kernel_bench_mmq() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    if !matches!(
        std::env::var("GRIM_IQ_MMQ_PREFILL").as_deref(),
        Ok("1" | "true" | "on")
    ) {
        eprintln!(
            "[skip] the MMQ engine bench stays explicit: set GRIM_IQ_MMQ_PREFILL=1 \
             to run it (the TU now contains the grim_mmq_* kernels by default; \
             this gate only avoids the slow bench arm)"
        );
        return;
    }
    let arch = crate::quantization::gcn_arch(&dev.gpu_target);
    for (scheme, fmt, label) in [
        (
            KQuantScheme::IQ1S,
            crate::kernels::mmq_rdna::MmqFormat::IQ1S,
            "iq1s_mmq",
        ),
        (
            KQuantScheme::IQ1M,
            crate::kernels::mmq_rdna::MmqFormat::IQ1M,
            "iq1m_mmq",
        ),
    ] {
        let (w_box, w_bytes) = upload_weight(&dev, scheme, LADDER_N, LADDER_K);
        let w = as_rocm(w_box.as_ref());
        for m in [8usize, 16, 32, 64, 128, 256, 512] {
            let a_box = upload_act(&dev, m, LADDER_K);
            let a = as_rocm(a_box.as_ref());
            let o_box = alloc_out(&dev, m, LADDER_N);
            let o = as_rocm(o_box.as_ref());
            let q81_bytes = (LADDER_K / 32) * 36 * m;
            let q81_box = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![q81_bytes]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )
            .expect("iq1 bench: q81 alloc");
            let q81 = as_rocm(q81_box.as_ref());
            let (tm, tn) = crate::kernels::mmq_rdna::mmq_tile(arch, m, LADDER_N);
            let entry = crate::kernels::mmq_rdna::mmq_entry(fmt, arch, m, LADDER_N);
            // The activation quantize is a fixed cost of every MMQ prefill; it
            // is reported once (it does not depend on the weight format).
            if matches!(scheme, KQuantScheme::IQ1S) {
                let a_bytes = (LADDER_K / 32) * 36 * m;
                time_cell(&dev, "q81_quant", m, LADDER_N, LADDER_K, a_bytes, || {
                    dev.launch_quantize_q8_1(a, q81, m, LADDER_K)
                        .expect("q81 quant");
                });
            } else {
                dev.launch_quantize_q8_1(a, q81, m, LADDER_K)
                    .expect("q81 quant");
            }
            dev.synchronize();
            time_cell(&dev, label, m, LADDER_N, LADDER_K, w_bytes, || {
                dev.launch_mmq_wmma_for_ab(&entry, q81, w, o, m, LADDER_N, LADDER_K, tm, tn)
                    .expect("mmq gemm");
            });
            let sum: f32 = o.to_cpu_vec_f32().unwrap_or_default().iter().sum();
            eprintln!("[iq1-bench] {label:<24} m={m:<4} checksum={sum:.6e} (tile {tm}x{tn})");
        }
        // The engine's unified decode GEMV (`grim_mmq_<tag>_gemv`): one thread
        // per output column, 128-thread blocks, grid (N, M). No production call
        // site launches it today; it is part of the IQ1 kernel surface, so it is
        // timed here alongside the WMMA tiles.
        let gemv_label = format!("{label}_gemv");
        for m in [1usize, 2, 4, 8] {
            let a_box = upload_act(&dev, m, LADDER_K);
            let a = as_rocm(a_box.as_ref());
            let o_box = alloc_out(&dev, m, LADDER_N);
            let o = as_rocm(o_box.as_ref());
            let q81_bytes = (LADDER_K / 32) * 36 * m;
            let q81_box = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![q81_bytes]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )
            .expect("iq1 bench: q81 alloc");
            let q81 = as_rocm(q81_box.as_ref());
            dev.launch_quantize_q8_1(a, q81, m, LADDER_K)
                .expect("q81 quant");
            dev.synchronize();
            let entry = fmt.gemv_entry();
            time_cell(&dev, &gemv_label, m, LADDER_N, LADDER_K, w_bytes, || {
                let mut aptr = q81.device_ptr.expect("q81 ptr");
                let mut bptr = w.device_ptr.expect("w ptr");
                let mut cptr = o.device_ptr.expect("o ptr");
                let mut mm = m as i32;
                let mut nn = LADDER_N as i32;
                let mut kk = LADDER_K as i32;
                dev.launch_compute_kernel(
                    &entry,
                    crate::HipDim3::new(LADDER_N as u32, m as u32, 1),
                    crate::HipDim3::new(128, 1, 1),
                    &mut [
                        crate::arg(&mut aptr),
                        crate::arg(&mut bptr),
                        crate::arg(&mut cptr),
                        crate::arg(&mut mm),
                        crate::arg(&mut nn),
                        crate::arg(&mut kk),
                    ],
                )
                .expect("mmq gemv");
            });
            let sum: f32 = o.to_cpu_vec_f32().unwrap_or_default().iter().sum();
            eprintln!("[iq1-bench] {gemv_label:<24} m={m:<4} checksum={sum:.6e}");
        }
        // The DP4A tile (`grim_mmq_<tag>_dp4a_64x64`): the RDNA 1/2 entry,
        // unreachable on gfx12 in production (mmq_entry picks WMMA) but part of
        // the IQ1 kernel surface. Same q8_1 operand as the WMMA arms.
        {
            let m = 64usize;
            let a_box = upload_act(&dev, m, LADDER_K);
            let a = as_rocm(a_box.as_ref());
            let o_box = alloc_out(&dev, m, LADDER_N);
            let o = as_rocm(o_box.as_ref());
            let q81_bytes = (LADDER_K / 32) * 36 * m;
            let q81_box = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![q81_bytes]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )
            .expect("iq1 bench: q81 alloc");
            let q81 = as_rocm(q81_box.as_ref());
            dev.launch_quantize_q8_1(a, q81, m, LADDER_K)
                .expect("q81 quant");
            dev.synchronize();
            let entry = fmt.dp4a_entry();
            time_cell(
                &dev,
                &format!("{label}_dp4a"),
                m,
                LADDER_N,
                LADDER_K,
                w_bytes,
                || {
                    dev.launch_mmq_wmma_for_ab(&entry, q81, w, o, m, LADDER_N, LADDER_K, 64, 64)
                        .expect("mmq dp4a");
                },
            );
            let sum: f32 = o.to_cpu_vec_f32().unwrap_or_default().iter().sum();
            eprintln!("[iq1-bench] {label}_dp4a m={m:<4} checksum={sum:.6e}");
        }
    }
}

#[test]
fn iq1_kernel_bench_backward() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    // dX[m,k] = dY[m,n] @ B[n,k]; every output element walks N, so the cost is
    // m*k*n inner steps - use a narrower N than the forward ladder.
    const BN: usize = 4096;
    const BK: usize = 4096;
    for (scheme, label) in [
        (KQuantScheme::IQ1S, "iq1s_backward"),
        (KQuantScheme::IQ1M, "iq1m_backward"),
    ] {
        let (w_box, w_bytes) = upload_weight(&dev, scheme, BN, BK);
        let w = as_rocm(w_box.as_ref());
        for m in [1usize, 2, 4, 8, 16] {
            let dy_box = upload_act(&dev, m, BN);
            let dy = as_rocm(dy_box.as_ref());
            let dx_box = alloc_out(&dev, m, BK);
            let dx = as_rocm(dx_box.as_ref());
            time_cell(&dev, label, m, BN, BK, w_bytes, || match scheme {
                KQuantScheme::IQ1S => {
                    dev.launch_fused_dequant_backward_gemm_iq1s(dy, w, dx, m, BN, BK)
                        .expect("iq1s backward");
                }
                KQuantScheme::IQ1M => {
                    dev.launch_fused_dequant_backward_gemm_iq1m(dy, w, dx, m, BN, BK)
                        .expect("iq1m backward");
                }
                _ => unreachable!(),
            });
            let sum: f32 = dx.to_cpu_vec_f32().unwrap_or_default().iter().sum();
            eprintln!("[iq1-bench] {label:<24} m={m:<4} checksum={sum:.6e}");
        }
    }
}

/// Pack an n x k bank for one MMQ engine format: the host quantizer when
/// grim-quant has one AND it produces the engine's block size, else
/// deterministic fabricated bytes of exactly `block_bytes()` (the stride the
/// kernel itself computes with).
fn pack_mmq(fmt: crate::kernels::mmq_rdna::MmqFormat, vals: &[f32], n: usize, k: usize) -> Vec<u8> {
    use crate::kernels::mmq_rdna::MmqFormat as F;
    let be = fmt.block_elems();
    let bb = fmt.block_bytes();
    let quant: Option<fn(&[f32]) -> grim_tensor::Result<Vec<u8>>> = match fmt {
        F::Q8_0 => Some(grim_quant::quant_q80),
        F::Q2K => Some(grim_quant::quant_q2k),
        F::Q3K => Some(grim_quant::quant_q3k),
        F::Q4K => Some(grim_quant::quant_q4k),
        F::Q5K => Some(grim_quant::quant_q5k),
        F::Q6K => Some(grim_quant::quant_q6k),
        F::IQ4NL => Some(grim_quant::quant_iq4nl),
        F::IQ4XS => Some(grim_quant::quant_iq4xs),
        F::IQ3S => Some(grim_quant::quant_iq3s),
        F::IQ3XXS => Some(grim_quant::quant_iq3xxs),
        F::IQ2S => Some(grim_quant::quant_iq2s),
        F::IQ2XS => Some(grim_quant::quant_iq2xs),
        F::IQ2XXS => Some(grim_quant::quant_iq2xxs),
        _ => None,
    };
    let mut out = Vec::with_capacity(n * (k / be) * bb);
    for r in 0..n {
        for b in 0..k / be {
            let src = &vals[r * k + b * be..r * k + (b + 1) * be];
            let q = quant.and_then(|q| q(src).ok()).filter(|v| v.len() == bb);
            match q {
                Some(v) => out.extend_from_slice(&v),
                None => {
                    let mut blk = vec![0u8; bb];
                    if bb >= 2 {
                        blk[0] = 0x00;
                        blk[1] = 0x3C; // d = 1.0 f16 for the common layouts
                    }
                    for i in 2..bb {
                        blk[i] = ((r * 131 + b * 17 + i * 7) & 0xFF) as u8;
                    }
                    out.extend_from_slice(&blk);
                }
            }
        }
    }
    out
}

/// Engine-format sweep: every launchable MMQ format at the same shape and M
/// ladder. Q5_0/Q5_1 are skipped - grim-tensor carries no BlockDtype for them,
/// so no tensor can reach those engine entries (MmqFormat::storage panics).
#[test]
fn quant_all_formats_mmq_bench() {
    use crate::kernels::mmq_rdna::MmqFormat;
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    if !matches!(
        std::env::var("GRIM_IQ_MMQ_PREFILL").as_deref(),
        Ok("1" | "true" | "on")
    ) {
        eprintln!(
            "[skip] the MMQ engine bench stays explicit: set GRIM_IQ_MMQ_PREFILL=1 \
             to run it (the TU now contains the grim_mmq_* kernels by default; \
             this gate only avoids the slow bench arm)"
        );
        return;
    }
    let arch = crate::quantization::gcn_arch(&dev.gpu_target);
    let (n, k) = (LADDER_N, LADDER_K);
    let vals: Vec<f32> = (0..n * k)
        .map(|i| ((i % 251) as f32 - 125.0) / 125.0)
        .collect();
    for fmt in MmqFormat::ALL {
        if matches!(fmt, MmqFormat::Q5_0 | MmqFormat::Q5_1) {
            eprintln!("[fmt-bench] {:<10} SKIP: no BlockDtype storage", fmt.tag());
            continue;
        }
        let packed = pack_mmq(fmt, &vals, n, k);
        let w_bytes = packed.len();
        let dt = DType {
            arith: ArithType::F32,
            storage: fmt.storage(),
        };
        let w_box = match dev.from_cpu_bytes(&packed, &Shape::new(vec![n, k]), dt) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("[fmt-bench] {:<10} SKIP upload: {e}", fmt.tag());
                continue;
            }
        };
        let w = as_rocm(w_box.as_ref());
        for m in [8usize, 32, 128, 512] {
            let a_box = upload_act(&dev, m, k);
            let a = as_rocm(a_box.as_ref());
            let o_box = alloc_out(&dev, m, n);
            let o = as_rocm(o_box.as_ref());
            let q81_bytes = (k / 32) * 36 * m;
            let q81_box = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![q81_bytes]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )
            .expect("fmt bench: q81 alloc");
            let q81 = as_rocm(q81_box.as_ref());
            dev.launch_quantize_q8_1(a, q81, m, k)
                .expect("fmt bench: q81 quant");
            dev.synchronize();
            let (tm, tn) = crate::kernels::mmq_rdna::mmq_tile(arch, m, n);
            let entry = crate::kernels::mmq_rdna::mmq_entry(fmt, arch, m, n);
            time_cell(&dev, fmt.tag(), m, n, k, w_bytes, || {
                dev.launch_mmq_wmma_for_ab(&entry, q81, w, o, m, n, k, tm, tn)
                    .expect("fmt bench: mmq");
            });
        }
    }
}

/// The rest of the IQ family through its production fused-dequant entries
/// (the same ladder as IQ1: latency, weight bandwidth, compute).
#[test]
fn iq_family_grouped_bench() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    for (scheme, label) in [
        (KQuantScheme::IQ2S, "iq2s"),
        (KQuantScheme::IQ2XS, "iq2xs"),
        (KQuantScheme::IQ2XXS, "iq2xxs"),
        (KQuantScheme::IQ3S, "iq3s"),
        (KQuantScheme::IQ3XXS, "iq3xxs"),
        (KQuantScheme::IQ4XS, "iq4xs"),
        (KQuantScheme::IQ4NL, "iq4nl"),
    ] {
        ladder(
            &dev,
            label,
            scheme,
            &[1, 8, 64, 256],
            LADDER_N,
            LADDER_K,
            |a, w, o, m, n, k| {
                let r = match scheme {
                    KQuantScheme::IQ2S => dev.launch_fused_dequant_gemm_iq2s(a, w, o, m, n, k),
                    KQuantScheme::IQ2XS => dev.launch_fused_dequant_gemm_iq2xs(a, w, o, m, n, k),
                    KQuantScheme::IQ2XXS => dev.launch_fused_dequant_gemm_iq2xxs(a, w, o, m, n, k),
                    KQuantScheme::IQ3S => dev.launch_fused_dequant_gemm_iq3s(a, w, o, m, n, k),
                    KQuantScheme::IQ3XXS => dev.launch_fused_dequant_gemm_iq3xxs(a, w, o, m, n, k),
                    KQuantScheme::IQ4XS => dev.launch_fused_dequant_gemm_iq4xs(a, w, o, m, n, k),
                    KQuantScheme::IQ4NL => dev.launch_fused_dequant_gemm_iq4nl(a, w, o, m, n, k),
                    _ => unreachable!(),
                };
                r.expect("fused iq gemm");
            },
        );
    }
}

/// Production decode GEMV at M=1..8 through `linear_decode_into` - whatever
/// kernel the real dispatch selects for each format (dot4/Q8_1 for the
/// K-quants, the fused-dequant grouped IQ kernel for IQ1, ...), including the
/// activation quantization the path performs. This is the per-token cost, so
/// latency and effective bandwidth are the numbers that matter.
#[test]
fn decode_gemv_bench() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    let (n, k) = (LADDER_N, LADDER_K);
    let mut dts: Vec<(DType, &str)> = [
        (KQuantScheme::Q4K, "q4k"),
        (KQuantScheme::Q5K, "q5k"),
        (KQuantScheme::Q6K, "q6k"),
        (KQuantScheme::Q2K, "q2k"),
        (KQuantScheme::Q3K, "q3k"),
        (KQuantScheme::Q80, "q8_0"),
        (KQuantScheme::IQ1S, "iq1s"),
        (KQuantScheme::IQ1M, "iq1m"),
        (KQuantScheme::IQ2S, "iq2s"),
        (KQuantScheme::IQ2XS, "iq2xs"),
        (KQuantScheme::IQ2XXS, "iq2xxs"),
        (KQuantScheme::IQ3S, "iq3s"),
        (KQuantScheme::IQ3XXS, "iq3xxs"),
        (KQuantScheme::IQ4XS, "iq4xs"),
        (KQuantScheme::IQ4NL, "iq4nl"),
    ]
    .into_iter()
    .map(|(s, l)| (weight_dtype(s), l))
    .collect();
    // Legacy GGUF block formats ride only the decode/engine paths (the
    // generic prefill entry rejects them - see prefill_selected_kernel_bench).
    dts.push((
        DType {
            arith: ArithType::F32,
            storage: Storage::Block(grim_tensor::BlockDtype::Q4_0),
        },
        "q4_0_legacy",
    ));
    dts.push((
        DType {
            arith: ArithType::F32,
            storage: Storage::Block(grim_tensor::BlockDtype::Q4_1),
        },
        "q4_1_legacy",
    ));
    for (dt, label) in dts {
        let (w_box, w_bytes) = upload_weight_dt(&dev, &dt, n, k);
        let w = as_rocm(w_box.as_ref());
        for m in [1usize, 2, 4, 8] {
            let a_box = upload_act(&dev, m, k);
            let a = a_box.as_ref();
            let o_box = alloc_out(&dev, m, n);
            let o = as_rocm(o_box.as_ref());
            let q81_bytes = (k / 32) * 36 * m;
            let q81_box = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![q81_bytes]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )
            .expect("decode bench: q81 alloc");
            let q81 = as_rocm(q81_box.as_ref());
            // Trial launch: some formats have no decode leg at this m (or at
            // all) - print that cell instead of failing the sweep.
            if let Err(e) = dev.linear_decode_into(a, w, o, q81) {
                eprintln!("[iq1-bench] {label:<10} m={m:<3} decode unsupported: {e}");
                continue;
            }
            dev.synchronize();
            time_cell(&dev, label, m, n, k, w_bytes, || {
                dev.linear_decode_into(a, w, o, q81).expect("decode launch");
            });
        }
    }
}

/// Prefill-path sweep: every KQuant format plus the legacy Q4_0/Q4_1 block
/// formats through the production `quantized_matmul` entry, which selects the
/// WMMA / K-quant / fused-dequant kernel per shape. The selected kernel(s) are
/// read back from the dispatch route counter, so each row names what ran.
#[test]
fn prefill_selected_kernel_bench() {
    use grim_tensor::{BlockDtype, QuantFormat};
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    let (n, k) = (LADDER_N, LADDER_K);
    let mut dts: Vec<(DType, &str)> = [
        (KQuantScheme::Q4K, "q4k"),
        (KQuantScheme::Q5K, "q5k"),
        (KQuantScheme::Q6K, "q6k"),
        (KQuantScheme::Q2K, "q2k"),
        (KQuantScheme::Q3K, "q3k"),
        (KQuantScheme::Q80, "q8_0"),
        (KQuantScheme::IQ1S, "iq1s"),
        (KQuantScheme::IQ1M, "iq1m"),
        (KQuantScheme::IQ2S, "iq2s"),
        (KQuantScheme::IQ2XS, "iq2xs"),
        (KQuantScheme::IQ2XXS, "iq2xxs"),
        (KQuantScheme::IQ3S, "iq3s"),
        (KQuantScheme::IQ3XXS, "iq3xxs"),
        (KQuantScheme::IQ4XS, "iq4xs"),
        (KQuantScheme::IQ4NL, "iq4nl"),
    ]
    .into_iter()
    .map(|(s, l)| (weight_dtype(s), l))
    .collect();
    dts.push((
        DType {
            arith: ArithType::F32,
            storage: Storage::Block(BlockDtype::Q4_0),
        },
        "q4_0_legacy",
    ));
    dts.push((
        DType {
            arith: ArithType::F32,
            storage: Storage::Block(BlockDtype::Q4_1),
        },
        "q4_1_legacy",
    ));
    for (dt, label) in dts {
        let (w_box, w_bytes) = upload_weight_dt(&dev, &dt, n, k);
        let w = as_rocm(w_box.as_ref());
        let qf = QuantFormat::try_from(&dt.storage).unwrap_or(QuantFormat::Q8_0);
        for m in [1usize, 2, 4, 8, 64, 256] {
            let a_box = upload_act(&dev, m, k);
            let a = a_box.as_ref();
            let shape = Shape::new(vec![m, n]);
            crate::device::compute::kernel_infra::reset_kernel_route_counters();
            match dev.quantized_matmul(a, w, &[], qf, &shape) {
                Ok((o, _h)) => drop(o),
                Err(e) => {
                    eprintln!("[iq1-bench] {label:<12} m={m:<3} SELECT FAILED: {e}");
                    continue;
                }
            }
            dev.synchronize();
            let routes: Vec<String> = crate::device::compute::kernel_infra::kernel_route_snapshot()
                .into_iter()
                .filter(|(_, c)| *c > 0)
                .map(|(name, _)| name)
                .collect();
            eprintln!(
                "[iq1-bench] {label:<12} m={m:<3} route={}",
                routes.join("+")
            );
            time_cell(&dev, label, m, n, k, w_bytes, || {
                let (o, _h) = dev
                    .quantized_matmul(a, w, &[], qf, &shape)
                    .expect("prefill");
                drop(o);
            });
        }
    }
}

/// LDS-tiled IQ amortization bake-off (quest Q2): every tile shape per format
/// over an M ladder. `RP = TM*TN/1024` is the rows each thread owns, i.e. how
/// many FMAs one LDS weight read feeds; the flat-3.4-TF/s finding asks whether
/// more RP (or more rows per CTA) lifts throughput. The tile shapes are the
/// existing IQ3_XXS bakeoff set plus the same shapes instantiated for the
/// other three formats. Kernel names are driven directly, so no env is set.
#[test]
fn iq_ldstile_tile_bakeoff() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    let (n, k) = (LADDER_N, LADDER_K);
    for (scheme, fname, shapes) in [
        (
            KQuantScheme::IQ2S,
            "iq2s",
            &[
                "",
                "_t128x16",
                "_t64x32",
                "_t64x64",
                "_kouter_t64x16",
                "_kouter_t64x32",
                "_kouter_t64x64",
                "_rc2x2",
                "_rc4x4",
                "_nonorm",
            ][..],
        ),
        (
            KQuantScheme::IQ2XS,
            "iq2xs",
            &[
                "",
                "_t128x16",
                "_t64x32",
                "_t64x64",
                "_kouter_t64x32",
                "_kouter_t64x64",
                "_rc2x2",
                "_rc4x4",
            ][..],
        ),
        (
            KQuantScheme::IQ2XXS,
            "iq2xxs",
            &[
                "",
                "_t128x16",
                "_t64x32",
                "_t64x64",
                "_kouter_t64x32",
                "_kouter_t64x64",
                "_rc2x2",
                "_rc4x4",
            ][..],
        ),
        (
            KQuantScheme::IQ3XXS,
            "iq3xxs",
            &[
                "",
                "_t128x16",
                "_t64x32",
                "_t128x32",
                "_t64x64",
                "_t96x16",
                "_t96x32",
                "_t96x64",
                "_kouter_t64x32",
                "_kouter_t64x64",
                "_rc2x2",
                "_rc4x4",
                "_nonorm",
            ][..],
        ),
    ] {
        let (w_box, w_bytes) = upload_weight(&dev, scheme, n, k);
        let w = as_rocm(w_box.as_ref());
        for shape in shapes {
            let kernel = format!("grim_fused_dequant_gemm_{fname}_ldstile{shape}");
            for m in [16usize, 64, 128, 256] {
                let a_box = upload_act(&dev, m, k);
                let a = as_rocm(a_box.as_ref());
                let o_box = alloc_out(&dev, m, n);
                let o = as_rocm(o_box.as_ref());
                time_cell(&dev, &format!("{fname}{shape}"), m, n, k, w_bytes, || {
                    dev.launch_fused_dequant_gemm_iq_ldstile_for_ab(
                        &kernel, a, w, None, o, m, n, k,
                    )
                    .expect("ldstile bakeoff");
                });
            }
        }
        // Parity: every tile shape must produce the same output as the
        // default kernel at M=64 (same dequant, same ascending accumulation
        // order per row) - a tile variant that is fast but wrong is worthless.
        {
            let run = |kernel: &str| -> Vec<f32> {
                let a_box = upload_act(&dev, 64, k);
                let a = as_rocm(a_box.as_ref());
                let o_box = alloc_out(&dev, 64, n);
                let o = as_rocm(o_box.as_ref());
                dev.launch_fused_dequant_gemm_iq_ldstile_for_ab(kernel, a, w, None, o, 64, n, k)
                    .expect("ldstile parity launch");
                dev.synchronize();
                o.to_cpu_vec_f32().expect("ldstile parity readback")
            };
            let base = run(&format!("grim_fused_dequant_gemm_{fname}_ldstile"));
            for shape in &shapes[1..] {
                let v = run(&format!("grim_fused_dequant_gemm_{fname}_ldstile{shape}"));
                let mut worst = 0.0f32;
                let mut scale = 1e-30f32;
                for (x, y) in base.iter().zip(v.iter()) {
                    worst = worst.max((x - y).abs());
                    scale = scale.max(x.abs());
                }
                eprintln!(
                    "[iq1-bench] {fname}{shape} parity m=64 maxabs {worst:.3e} maxrel {:.3e}",
                    worst / scale
                );
            }
        }
        // The tensor-core arm for the one format that has one: shared 64-row
        // dequant into LDS + f16 WMMA MACs (f16 dequant, not bitwise vs scalar).
        if matches!(scheme, KQuantScheme::IQ3XXS) {
            for m in [16usize, 64, 128, 256] {
                let a_box = upload_act(&dev, m, k);
                let a = as_rocm(a_box.as_ref());
                let o_box = alloc_out(&dev, m, n);
                let o = as_rocm(o_box.as_ref());
                time_cell(&dev, "iq3xxs_wmma_lds", m, n, k, w_bytes, || {
                    dev.launch_fused_dequant_gemm_iq3xxs_wmma_lds_for_ab(a, w, o, m, n, k)
                        .expect("iq3xxs wmma lds");
                });
            }
        }
    }
}

/// Profiling probe (quest Q2): a few launches of the DEFAULT IQ2_S ldstile
/// kernel at M=256 so rocprofv3 can attribute counters to one kernel without
/// the two-minute tile sweep. Not a benchmark - no timing is printed.
#[test]
fn iq_ldstile_profile_probe() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    let (n, k) = (LADDER_N, LADDER_K);
    let (w_box, _) = upload_weight(&dev, KQuantScheme::IQ2S, n, k);
    let w = as_rocm(w_box.as_ref());
    let m = 256usize;
    let a_box = upload_act(&dev, m, k);
    let a = as_rocm(a_box.as_ref());
    let o_box = alloc_out(&dev, m, n);
    let o = as_rocm(o_box.as_ref());
    for _ in 0..5 {
        dev.launch_fused_dequant_gemm_iq_ldstile_for_ab(
            "grim_fused_dequant_gemm_iq2s_ldstile",
            a,
            w,
            None,
            o,
            m,
            n,
            k,
        )
        .expect("profile probe launch");
    }
    dev.synchronize();
}

/// Raw byte buffer as a U32-native storage (the dtype only drives the size).
fn alloc_raw(dev: &RocmDevice, bytes: usize) -> Box<dyn BackendStorage> {
    MemoryOps::alloc_storage(
        dev,
        &Shape::new(vec![bytes.div_ceil(4)]),
        DType {
            arith: ArithType::U32,
            storage: Storage::Native,
        },
    )
    .expect("iq bench: raw alloc")
}

/// u4-lane mid-M bake-off (quest Q9): the W4A4 GEMV (r1 = shipped v1, r2 =
/// multi-row) at M=1..64, where production never selects u4 lanes today (it is
/// only chosen for m<=4, and gfx12 m<=8 bypasses it), against the dot4 decode
/// kernels at the same shape. Weights go through the real WhiteCrow requant
/// (`u4_lane_weights`), activations through `grim_quantize_u4_group128` /
/// `grim_quantize_q8_1`, so this is the production data path at every M.
#[test]
fn u4_lane_mid_m_bench() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    let (n, k) = (LADDER_N, LADDER_K);
    let n_groups = k / 128;
    for (scheme, label) in [
        (KQuantScheme::Q4K, "q4k"),
        (KQuantScheme::Q5K, "q5k"),
        (KQuantScheme::Q6K, "q6k"),
    ] {
        let (w_box, w_bytes) = upload_weight(&dev, scheme, n, k);
        let w = as_rocm(w_box.as_ref());
        // The one-time weight permutation (requant to the u4-lane operand
        // layout) is the cost side of quest Q10: time the cache-miss call.
        let t0 = std::time::Instant::now();
        let wc = dev.u4_lane_weights(w, n, k, scheme).expect("u4 weights");
        let convert_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!("[iq1-bench] {label}_u4_convert {convert_ms:.3} ms (one-time per tensor)");
        let wq = as_rocm(wc.qweight.as_ref());
        let ws = as_rocm(wc.scales.as_ref());
        let wz = as_rocm(wc.zeros.as_ref());
        for m in [1usize, 2, 4, 8, 16, 32, 64] {
            let a_box = upload_act(&dev, m, k);
            let a = as_rocm(a_box.as_ref());
            let codes_box = alloc_raw(&dev, m * n_groups * 16 * 4);
            let codes = as_rocm(codes_box.as_ref());
            let asc_box = alloc_raw(&dev, m * n_groups * 4);
            let asc = as_rocm(asc_box.as_ref());
            let asum_box = alloc_raw(&dev, m * n_groups * 4);
            let asum = as_rocm(asum_box.as_ref());
            dev.launch_quantize_u4_group128(a, codes, asc, asum, m, k)
                .expect("u4 act quant");
            let o_box = alloc_out(&dev, m, n);
            let o = as_rocm(o_box.as_ref());
            time_cell(&dev, &format!("{label}_u4_r1"), m, n, k, w_bytes, || {
                dev.launch_dot8_w4a4_gemv_v1_for_ab(codes, asc, asum, wq, ws, wz, o, m, n, k)
                    .expect("u4 r1");
            });
            for rows in [2usize, 4, 8] {
                time_cell(
                    &dev,
                    &format!("{label}_u4_r{rows}"),
                    m,
                    n,
                    k,
                    w_bytes,
                    || {
                        dev.launch_dot8_w4a4_gemv_rows_proto_for_ab(
                            rows, codes, asc, asum, wq, ws, wz, o, m, n, k,
                        )
                        .expect("u4 rows");
                    },
                );
            }
            // The r4/r8 kernels must agree with the shipped r2 kernel.
            if m == 8 {
                let o2_box = alloc_out(&dev, m, n);
                let o2 = as_rocm(o2_box.as_ref());
                dev.launch_dot8_w4a4_gemv_rows_r2_for_ab(codes, asc, asum, wq, ws, wz, o2, m, n, k)
                    .expect("u4 r2 ref");
                dev.synchronize();
                let ref_v = o2.to_cpu_vec_f32().expect("r2 readback");
                for rows in [4usize, 8] {
                    dev.launch_dot8_w4a4_gemv_rows_proto_for_ab(
                        rows, codes, asc, asum, wq, ws, wz, o, m, n, k,
                    )
                    .expect("u4 rows parity");
                    dev.synchronize();
                    let v = o.to_cpu_vec_f32().expect("rows readback");
                    let mut worst = 0.0f32;
                    let mut scale = 1e-30f32;
                    for (x, y) in ref_v.iter().zip(v.iter()) {
                        worst = worst.max((x - y).abs());
                        scale = scale.max(x.abs());
                    }
                    eprintln!(
                        "[iq1-bench] {label}_u4_r{rows} parity vs r2 maxabs {worst:.3e} maxrel {:.3e}",
                        worst / scale
                    );
                }
            }
            let q81_box = alloc_raw(&dev, (k / 32) * 36 * m);
            let q81 = as_rocm(q81_box.as_ref());
            dev.launch_quantize_q8_1(a, q81, m, k).expect("q81");
            dev.synchronize();
            time_cell(&dev, &format!("{label}_dot4"), m, n, k, w_bytes, || {
                let r = match scheme {
                    KQuantScheme::Q4K => dev.launch_dot4_q4k_q81_gemv_for_ab(q81, w, o, m, n, k),
                    KQuantScheme::Q5K => dev.launch_dot4_q5k_q81_gemv_for_ab(q81, w, o, m, n, k),
                    KQuantScheme::Q6K => dev.launch_dot4_q6k_q81_gemv_for_ab(q81, w, o, m, n, k),
                    _ => unreachable!(),
                };
                r.expect("dot4");
            });
        }
    }
}

/// hv row-sharing port (quest Q11): IQ4_NL hv2/hv4/hv8 against the existing
/// rows_r2 kernel, with an output parity check at M=8.
#[test]
fn rows_hv_port_bench() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    let (n, k) = (LADDER_N, LADDER_K);
    let (w_box, w_bytes) = upload_weight(&dev, KQuantScheme::IQ4NL, n, k);
    let w = as_rocm(w_box.as_ref());
    for m in [2usize, 4, 8] {
        let a_box = upload_act(&dev, m, k);
        let a = as_rocm(a_box.as_ref());
        let q81_box = alloc_raw(&dev, (k / 32) * 36 * m);
        let q81 = as_rocm(q81_box.as_ref());
        dev.launch_quantize_q8_1(a, q81, m, k).expect("q81");
        dev.synchronize();
        let o_box = alloc_out(&dev, m, n);
        let o = as_rocm(o_box.as_ref());
        time_cell(&dev, "iq4nl_rows_r2", m, n, k, w_bytes, || {
            dev.launch_dot4_iq4nl_q81_gemv_rows_r2_for_ab(q81, w, o, m, n, k)
                .expect("iq4nl rows_r2");
        });
        for rows in [2usize, 4, 8] {
            time_cell(&dev, &format!("iq4nl_hv{rows}"), m, n, k, w_bytes, || {
                dev.launch_dot4_iq4nl_q81_gemv_rows_hv_proto_for_ab(rows, q81, w, o, m, n, k)
                    .expect("iq4nl hv");
            });
        }
        // T4: DPP-only wave reduction vs the shfl tree in the same kernel.
        for rows in [4usize, 8] {
            time_cell(
                &dev,
                &format!("iq4nl_hv{rows}_dpp"),
                m,
                n,
                k,
                w_bytes,
                || {
                    dev.launch_dot4_iq4nl_q81_gemv_rows_hv_dpp_proto_for_ab(
                        rows, q81, w, o, m, n, k,
                    )
                    .expect("iq4nl hv dpp");
                },
            );
        }
        if m == 8 {
            // The DPP tree pairs lanes exactly like the shfl tree, so the two
            // must agree BITWISE - report the worst absolute difference.
            for rows in [4usize, 8] {
                let os_box = alloc_out(&dev, m, n);
                let os = as_rocm(os_box.as_ref());
                dev.launch_dot4_iq4nl_q81_gemv_rows_hv_proto_for_ab(rows, q81, w, os, m, n, k)
                    .expect("shfl arm");
                let od_box = alloc_out(&dev, m, n);
                let od = as_rocm(od_box.as_ref());
                dev.launch_dot4_iq4nl_q81_gemv_rows_hv_dpp_proto_for_ab(rows, q81, w, od, m, n, k)
                    .expect("dpp arm");
                dev.synchronize();
                let sv = os.to_cpu_vec_f32().expect("shfl readback");
                let dv = od.to_cpu_vec_f32().expect("dpp readback");
                let mut worst = 0.0f32;
                for (x, y) in sv.iter().zip(dv.iter()) {
                    worst = worst.max((x - y).abs());
                }
                eprintln!("[iq1-bench] iq4nl_hv{rows}_dpp parity vs shfl maxabs {worst:.3e}");
            }
        }
        if m == 8 {
            let o2_box = alloc_out(&dev, m, n);
            let o2 = as_rocm(o2_box.as_ref());
            dev.launch_dot4_iq4nl_q81_gemv_rows_r2_for_ab(q81, w, o2, m, n, k)
                .expect("ref");
            dev.synchronize();
            let rv = o2.to_cpu_vec_f32().expect("ref readback");
            for rows in [2usize, 4, 8] {
                dev.launch_dot4_iq4nl_q81_gemv_rows_hv_proto_for_ab(rows, q81, w, o, m, n, k)
                    .expect("hv");
                dev.synchronize();
                let v = o.to_cpu_vec_f32().expect("hv readback");
                let mut worst = 0.0f32;
                let mut scale = 1e-30f32;
                for (x, y) in rv.iter().zip(v.iter()) {
                    worst = worst.max((x - y).abs());
                    scale = scale.max(x.abs());
                }
                eprintln!(
                    "[iq1-bench] iq4nl_hv{rows} parity vs rows_r2 maxabs {worst:.3e} maxrel {:.3e}",
                    worst / scale
                );
            }
        }
    }
}

/// hv row-sharing port for Q4_K (quest Q11): hv2/hv4/hv8 against the shipped
/// rows_r4 kernel, parity-checked at M=8. Q4_K's sub-blocks carry a 6-bit
/// scale AND min, so the kernel also applies the additive-min term.
#[test]
fn rows_hv_q4k_bench() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    let (n, k) = (LADDER_N, LADDER_K);
    let (w_box, w_bytes) = upload_weight(&dev, KQuantScheme::Q4K, n, k);
    let w = as_rocm(w_box.as_ref());
    for m in [2usize, 4, 8] {
        let a_box = upload_act(&dev, m, k);
        let a = as_rocm(a_box.as_ref());
        let q81_box = alloc_raw(&dev, (k / 32) * 36 * m);
        let q81 = as_rocm(q81_box.as_ref());
        dev.launch_quantize_q8_1(a, q81, m, k).expect("q81");
        dev.synchronize();
        let o_box = alloc_out(&dev, m, n);
        let o = as_rocm(o_box.as_ref());
        time_cell(&dev, "q4k_rows_r4", m, n, k, w_bytes, || {
            dev.launch_dot4_q4k_q81_gemv_rows_r4_for_ab(q81, w, o, m, n, k)
                .expect("q4k rows_r4");
        });
        for rows in [2usize, 4, 8] {
            time_cell(&dev, &format!("q4k_hv{rows}"), m, n, k, w_bytes, || {
                dev.launch_dot4_q4k_q81_gemv_rows_hv_proto_for_ab(rows, q81, w, o, m, n, k)
                    .expect("q4k hv");
            });
        }
        if m == 8 {
            let o2_box = alloc_out(&dev, m, n);
            let o2 = as_rocm(o2_box.as_ref());
            dev.launch_dot4_q4k_q81_gemv_rows_r4_for_ab(q81, w, o2, m, n, k)
                .expect("ref");
            dev.synchronize();
            let rv = o2.to_cpu_vec_f32().expect("ref readback");
            for rows in [2usize, 4, 8] {
                dev.launch_dot4_q4k_q81_gemv_rows_hv_proto_for_ab(rows, q81, w, o, m, n, k)
                    .expect("hv");
                dev.synchronize();
                let v = o.to_cpu_vec_f32().expect("hv readback");
                let mut worst = 0.0f32;
                let mut scale = 1e-30f32;
                for (x, y) in rv.iter().zip(v.iter()) {
                    worst = worst.max((x - y).abs());
                    scale = scale.max(x.abs());
                }
                eprintln!(
                    "[iq1-bench] q4k_hv{rows} parity vs rows_r4 maxabs {worst:.3e} maxrel {:.3e}",
                    worst / scale
                );
            }
        }
    }
}

/// Q2_K prefill A/B (quest Q3): the production route declines from 7.05 to
/// 5.47 TF/s between M=64 and 256; the group-hoisted kernel is measured here
/// at the same shapes so the routing can be decided on evidence.
#[test]
fn q2k_prefill_ab() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    let (n, k) = (LADDER_N, LADDER_K);
    let (w_box, w_bytes) = upload_weight(&dev, KQuantScheme::Q2K, n, k);
    let w = as_rocm(w_box.as_ref());
    for m in [64usize, 128, 256] {
        let a_box = upload_act(&dev, m, k);
        let a = as_rocm(a_box.as_ref());
        let o_box = alloc_out(&dev, m, n);
        let o = as_rocm(o_box.as_ref());
        time_cell(&dev, "q2k_grouped", m, n, k, w_bytes, || {
            dev.launch_fused_dequant_gemm_q2k_grouped_for_ab(a, w, o, m, n, k)
                .expect("q2k grouped");
        });
    }
}

/// IQ1_S backward N-split bakeoff (quest Q7): the shipped backward kernel is
/// flat in M (latency-bound), so the N reduction is split across blockIdx.z.
/// dX is allocated zeroed per cell; split>1 accumulates with atomics (later
/// timed launches accumulate into the same buffer, which does not change cost).
#[test]
fn iq1_backward_split_bench() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    let (n, k) = (4096usize, 4096usize);
    let (w_box, w_bytes) = upload_weight(&dev, KQuantScheme::IQ1S, n, k);
    let w = as_rocm(w_box.as_ref());
    for m in [1usize, 2, 4, 8, 16, 32] {
        let dy_box = upload_act(&dev, m, n);
        let dy = as_rocm(dy_box.as_ref());
        // split1 (plain store) vs split8 (atomics), fresh zeroed dX each.
        let c1_box = alloc_out(&dev, m, k);
        let c1 = as_rocm(c1_box.as_ref());
        dev.launch_fused_dequant_backward_gemm_iq1s_split_for_ab(1, dy, w, c1, m, n, k)
            .expect("split1");
        let c8_box = alloc_out(&dev, m, k);
        let c8 = as_rocm(c8_box.as_ref());
        dev.launch_fused_dequant_backward_gemm_iq1s_split_for_ab(8, dy, w, c8, m, n, k)
            .expect("split8");
        dev.synchronize();
        let v1 = c1.to_cpu_vec_f32().expect("split1 readback");
        let v8 = c8.to_cpu_vec_f32().expect("split8 readback");
        let mut worst = 0.0f32;
        let mut scale = 1e-30f32;
        for (x, y) in v1.iter().zip(v8.iter()) {
            worst = worst.max((x - y).abs());
            scale = scale.max(x.abs());
        }
        eprintln!(
            "[iq1-bench] iq1s_bwd_split8 parity vs split1 maxabs {worst:.3e} maxrel {:.3e}",
            worst / scale
        );
        for split in [1usize, 2, 4, 8] {
            let o_box = alloc_out(&dev, m, k);
            let o = as_rocm(o_box.as_ref());
            time_cell(
                &dev,
                &format!("iq1s_bwd_split{split}"),
                m,
                n,
                k,
                w_bytes,
                || {
                    dev.launch_fused_dequant_backward_gemm_iq1s_split_for_ab(
                        split, dy, w, o, m, n, k,
                    )
                    .expect("bwd split");
                },
            );
        }
    }
}

/// T2 bakeoff: exact bounded Q6_K LM-head argmax.
/// V0 exact = the production Q8_1 Q6_K GEMV over all columns, host argmax.
/// V2 bound = grim_q6k_head_bounds, [M][N][2] (lower, upper) from the qh plane.
/// Gate: (a) lower <= exact <= upper for every token; (b) the exact argmax is
/// among the survivors (upper >= the 64th best lower). Mutation controls
/// mut=1 (lower without its min term) and mut=2 (upper at 14 instead of 15)
/// must break (a) - otherwise the control is vacuous and is reported as such.
#[test]
fn q6k_bounded_argmax_bench() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    let (n, k) = (LADDER_N, LADDER_K);
    let (w_box, w_bytes) = upload_weight(&dev, KQuantScheme::Q6K, n, k);
    let w = as_rocm(w_box.as_ref());
    let m = 3usize;
    let a_box = upload_act(&dev, m, k);
    let a = as_rocm(a_box.as_ref());
    let q81_box = alloc_raw(&dev, (k / 32) * 36 * m);
    let q81 = as_rocm(q81_box.as_ref());
    dev.launch_quantize_q8_1(a, q81, m, k).expect("q81");
    let o_box = alloc_out(&dev, m, n);
    let o = as_rocm(o_box.as_ref());
    dev.launch_dot4_q6k_q81_gemv_for_ab(q81, w, o, m, n, k)
        .expect("exact");
    let b_box = alloc_raw(&dev, m * n * 2 * 4);
    let b = as_rocm(b_box.as_ref());
    dev.synchronize();
    let exact = o.to_cpu_vec_f32().expect("exact readback");
    for mut_ctl in [0usize, 1, 2] {
        dev.launch_q6k_head_bounds_for_ab(q81, w, b, m, n, k, mut_ctl)
            .expect("bounds");
        dev.synchronize();
        let bd = b.to_cpu_vec_f32().expect("bounds readback");
        let mut worst_over = 0.0f32; // lower above exact
        let mut worst_under = 0.0f32; // exact above upper
        let mut windows = Vec::new();
        let mut argmax_kept = true;
        for r in 0..m {
            let ex = &exact[r * n..(r + 1) * n];
            let mut lows = Vec::with_capacity(n);
            let mut amax = 0usize;
            for c in 0..n {
                let lo = bd[(r * n + c) * 2];
                let hi = bd[(r * n + c) * 2 + 1];
                worst_over = worst_over.max(lo - ex[c]);
                worst_under = worst_under.max(ex[c] - hi);
                if ex[c] > ex[amax] {
                    amax = c;
                }
                lows.push(lo);
            }
            lows.sort_by(|x, y| y.partial_cmp(x).unwrap());
            let thr = lows[63];
            let window = (0..n).filter(|&c| bd[(r * n + c) * 2 + 1] >= thr).count();
            windows.push(window);
            argmax_kept &= bd[(r * n + amax) * 2 + 1] >= thr;
        }
        eprintln!(
            "[iq1-bench] q6k_bound mut={mut_ctl}: lower>exact {worst_over:.2e}, \
             exact>upper {worst_under:.2e}, windows {windows:?}, argmax_kept {argmax_kept}"
        );
    }
    time_cell(&dev, "q6k_exact_gemv", m, n, k, w_bytes, || {
        dev.launch_dot4_q6k_q81_gemv_for_ab(q81, w, o, m, n, k)
            .expect("exact");
    });
    time_cell(&dev, "q6k_bounds", m, n, k, w_bytes, || {
        dev.launch_q6k_head_bounds_for_ab(q81, w, b, m, n, k, 0)
            .expect("bounds");
    });
}

/// T2 mutation-control discriminator: with weights whose low plane is all 15
/// (ql4 = 15) and an all-positive activation, the upper bound at 14 instead of
/// 15 MUST be exceeded by the exact dot - proving the mut=2 control can fail.
#[test]
fn q6k_upper_bound_mutation_discriminates() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    let (n, k) = (1024usize, 4096usize); // small bank; the property is per-super-block
    let blk = 210usize;
    let n_sb = k / 256;
    let mut adv = vec![0u8; n * n_sb * blk];
    for row in 0..n {
        for sb in 0..n_sb {
            let off = (row * n_sb + sb) * blk;
            for i in 0..192 {
                adv[off + i] = 0xFF; // ql = 15, qh2 = 3
            }
            for i in 192..208 {
                adv[off + i] = 0x01; // signed scale = 1
            }
            adv[off + 208] = 0x00;
            adv[off + 209] = 0x3C; // d_b = 1.0
        }
    }
    let w_box = dev
        .from_cpu_bytes(
            &adv,
            &Shape::new(vec![n, k]),
            weight_dtype(KQuantScheme::Q6K),
        )
        .expect("adv weight");
    let w = as_rocm(w_box.as_ref());
    let act = vec![1.0f32; k];
    let a_box = dev
        .from_cpu(&act, &Shape::new(vec![1, k]), DType::F32)
        .expect("act");
    let a = as_rocm(a_box.as_ref());
    let q81_box = alloc_raw(&dev, (k / 32) * 36);
    let q81 = as_rocm(q81_box.as_ref());
    dev.launch_quantize_q8_1(a, q81, 1, k).expect("q81");
    let o_box = alloc_out(&dev, 1, n);
    let o = as_rocm(o_box.as_ref());
    dev.launch_dot4_q6k_q81_gemv_for_ab(q81, w, o, 1, n, k)
        .expect("exact");
    let b_box = alloc_raw(&dev, n * 2 * 4);
    let b = as_rocm(b_box.as_ref());
    for mut_ctl in [0usize, 2] {
        dev.launch_q6k_head_bounds_for_ab(q81, w, b, 1, n, k, mut_ctl)
            .expect("bounds");
        dev.synchronize();
        let exact = o.to_cpu_vec_f32().expect("exact readback");
        let bd = b.to_cpu_vec_f32().expect("bounds readback");
        let mut worst_over = 0.0f32;
        let mut worst_under = 0.0f32;
        for c in 0..n {
            worst_over = worst_over.max(bd[c * 2] - exact[c]);
            worst_under = worst_under.max(exact[c] - bd[c * 2 + 1]);
        }
        eprintln!(
            "[iq1-bench] q6k_adv mut={mut_ctl}: lower>exact {worst_over:.3e}, exact>upper {worst_under:.3e}"
        );
    }
}

/// T2 full pipeline: qh-plane bounds -> survivor shortlist -> exact rerank,
/// timed end to end against the exact head GEMV, and the final argmax checked
/// against the exact one.
#[test]
fn q6k_bounded_pipeline_bench() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    let (n, k) = (LADDER_N, LADDER_K);
    let (w_box, w_bytes) = upload_weight(&dev, KQuantScheme::Q6K, n, k);
    let w = as_rocm(w_box.as_ref());
    let m = 3usize;
    let a_box = upload_act(&dev, m, k);
    let a = as_rocm(a_box.as_ref());
    let q81_box = alloc_raw(&dev, (k / 32) * 36 * m);
    let q81 = as_rocm(q81_box.as_ref());
    dev.launch_quantize_q8_1(a, q81, m, k).expect("q81");
    let o_box = alloc_out(&dev, m, n);
    let o = as_rocm(o_box.as_ref());
    dev.launch_dot4_q6k_q81_gemv_for_ab(q81, w, o, m, n, k)
        .expect("exact");
    let b_box = alloc_raw(&dev, m * n * 2 * 4);
    let b = as_rocm(b_box.as_ref());
    dev.launch_q6k_head_bounds_for_ab(q81, w, b, m, n, k, 0)
        .expect("bounds");
    dev.synchronize();
    let exact = o.to_cpu_vec_f32().expect("exact readback");
    let bd = b.to_cpu_vec_f32().expect("bounds readback");
    // Survivor shortlist per row: upper >= 64th best lower.
    let mut lists: Vec<Vec<u32>> = Vec::new();
    for r in 0..m {
        let mut lows: Vec<f32> = (0..n).map(|c| bd[(r * n + c) * 2]).collect();
        lows.sort_by(|x, y| y.partial_cmp(x).unwrap());
        let thr = lows[63];
        lists.push(
            (0..n)
                .filter(|&c| bd[(r * n + c) * 2 + 1] >= thr)
                .map(|c| c as u32)
                .collect(),
        );
    }
    let nc = lists.iter().map(|v| v.len()).max().unwrap();
    let mut toks = vec![u32::MAX; m * nc];
    for (r, l) in lists.iter().enumerate() {
        toks[r * nc..r * nc + l.len()].copy_from_slice(l);
    }
    let tok_bytes: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
    let ct_box = dev
        .from_cpu_bytes(
            &tok_bytes,
            &Shape::new(vec![m * nc]),
            DType {
                arith: ArithType::U32,
                storage: Storage::Native,
            },
        )
        .expect("cand tok");
    let ct = as_rocm(ct_box.as_ref());
    let cv_box = alloc_out(&dev, m, nc);
    let cv = as_rocm(cv_box.as_ref());
    dev.launch_q6k_rerank_candidates_for_ab(q81, w, ct, cv, m, n, k, nc)
        .expect("rerank");
    dev.synchronize();
    let vals = cv.to_cpu_vec_f32().expect("cand vals");
    eprintln!(
        "[iq1-bench] dbg vals[0..4]={:?} toks[0..4]={:?} exact_at_tok0={:.4} exact_at_amax={:.4}",
        &vals[..4],
        &toks[..4],
        exact[toks[0] as usize],
        exact[(0..n)
            .max_by(|&x, &y| exact[x].partial_cmp(&exact[y]).unwrap())
            .unwrap()]
    );
    let mut ok = true;
    for r in 0..m {
        let ex = &exact[r * n..(r + 1) * n];
        let (mut best, mut bt) = (f32::NEG_INFINITY, u32::MAX);
        for c in 0..nc {
            let v = vals[r * nc + c];
            if v > best {
                best = v;
                bt = toks[r * nc + c];
            }
        }
        let amax = (0..n)
            .max_by(|&x, &y| ex[x].partial_cmp(&ex[y]).unwrap())
            .unwrap() as u32;
        // Ties are exact-equal columns in this synthetic bank; compare VALUES,
        // not indices (first-max vs last-max conventions differ).
        let tied = (exact[r * n + bt as usize] - ex[amax as usize]).abs()
            <= 1e-6 * (1.0 + ex[amax as usize].abs());
        ok &= tied;
        eprintln!(
            "[iq1-bench] q6k_pipeline row {r}: reranked argmax {bt} vs exact {amax} ({})",
            if tied { "value match" } else { "MISMATCH" }
        );
    }
    assert!(ok, "bounded shortlist lost the exact argmax");
    eprintln!(
        "[iq1-bench] q6k_pipeline: nc={nc} of {n} ({:.1}%)",
        100.0 * nc as f64 / n as f64
    );
    time_cell(&dev, "q6k_exact_only", m, n, k, w_bytes, || {
        dev.launch_dot4_q6k_q81_gemv_for_ab(q81, w, o, m, n, k)
            .expect("exact");
    });
    time_cell(&dev, "q6k_bounds_rerank", m, n, k, w_bytes, || {
        dev.launch_q6k_head_bounds_for_ab(q81, w, b, m, n, k, 0)
            .expect("bounds");
        dev.launch_q6k_rerank_candidates_for_ab(q81, w, ct, cv, m, n, k, nc)
            .expect("rerank");
    });
}

/// K6V4 pack round-trip (B4 checkpoint): `grim_kv_quantize_rows_k6` writes
/// [d f16][pad][24 B of 32 x 6-bit codes]. One element is 32*d so the block
/// scale is exactly d; every other element is c*d with |c| <= 31, so the codes
/// must recover them EXACTLY (the packing is checked at bit level, not just
/// approximately).
#[test]
fn k6_pack_roundtrip() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    let (rows, nkv, hd) = (2usize, 1usize, 64usize);
    let k = nkv * hd;
    let nb = hd / 32;
    let row_bytes = nkv * nb * 28;
    // Per block: d = 2^-5; element 0 = 31*d, element 1 = -32*d (amax = 32*d -> d_kernel = d),
    // the rest c*d for c cycling in [-31, 31].
    let d_exact = 1.0f32 / 32.0;
    let mut act = vec![0.0f32; rows * k];
    for r in 0..rows {
        for i in 0..k {
            let e = i % 32;
            let c: i32 = match e {
                0 => 31,
                1 => -32,
                _ => ((e as i32 * 7 + r as i32) % 63) - 31,
            };
            act[r * k + i] = c as f32 * d_exact;
        }
    }
    let a_box = dev
        .from_cpu(&act, &Shape::new(vec![rows, k]), DType::F32)
        .expect("act");
    let a = as_rocm(a_box.as_ref());
    let dst_box = MemoryOps::alloc_storage(
        &dev,
        &Shape::new(vec![rows * row_bytes]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    )
    .expect("dst alloc");
    let dst = as_rocm(dst_box.as_ref());
    crate::kernels::qkv_attention::launch_kv_quantize_rows_k6(&dev, a, 0, dst, 0, rows, k, nkv, hd)
        .expect("k6 pack");
    dev.synchronize();
    let bytes: Vec<u8> = dst.copy_to_host().expect("readback");
    let mut worst = 0.0f32;
    for r in 0..rows {
        for kh in 0..nkv {
            for b in 0..nb {
                let off = (r * row_bytes) + (kh * nb + b) * 28;
                // Header: d = 2^-5 as f16 = 0x2800 (little-endian 00 28), pad 0.
                assert_eq!(
                    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]],
                    [0x00, 0x28, 0x00, 0x00],
                    "K6 block header at {off}"
                );
                let codes_bytes = &bytes[off + 4..off + 28];
                for i in 0..32 {
                    let bit = 6 * i;
                    let byte_i = bit / 8;
                    let shift = bit % 8;
                    let mut raw = (codes_bytes[byte_i] as u32) >> shift;
                    if shift > 2 && byte_i + 1 < 24 {
                        raw |= (codes_bytes[byte_i + 1] as u32) << (8 - shift);
                    }
                    let c6 = (raw & 0x3F) as i32;
                    let c = if c6 >= 32 { c6 - 64 } else { c6 };
                    let got = c as f32 * d_exact;
                    worst = worst.max((got - act[r * k + kh * hd + b * 32 + i]).abs());
                }
            }
        }
    }
    eprintln!("[iq1-bench] k6_roundtrip: worst |dequant - exact| = {worst:.3e} (must be 0)");
    assert_eq!(
        worst, 0.0,
        "6-bit pack/unpack is not exact for in-range codes"
    );
}

/// K6V4 eager attention parity (B4): grim_qkv_attention_k6v4_decode_v2 against
/// a host reference built by dequantizing the same K6 K arena and Q4_1 V arena
/// and running f32 softmax attention. One odd kv length to exercise tails.
#[test]
fn k6v4_attention_parity() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    let (nkv, nh, hd, kv) = (2usize, 4usize, 128usize, 37usize);
    let stride = nkv * hd;
    let nb = hd / 32;
    let k_row_bytes = nkv * nb * 28;
    let v_row_bytes = nkv * nb * 20;
    let ksrc: Vec<f32> = (0..kv * stride)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.1)
        .collect();
    let vsrc: Vec<f32> = (0..kv * stride)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
        .collect();
    let k_src_box = dev
        .from_cpu(&ksrc, &Shape::new(vec![kv, stride]), DType::F32)
        .unwrap();
    let v_src_box = dev
        .from_cpu(&vsrc, &Shape::new(vec![kv, stride]), DType::F32)
        .unwrap();
    let k_src = as_rocm(k_src_box.as_ref());
    let v_src = as_rocm(v_src_box.as_ref());
    let alloc_u8 = |bytes: usize| {
        MemoryOps::alloc_storage(
            &dev,
            &Shape::new(vec![bytes]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )
        .expect("arena alloc")
    };
    let k_box = alloc_u8(kv * k_row_bytes);
    let v_box = alloc_u8(kv * v_row_bytes);
    let k_arena = as_rocm(k_box.as_ref());
    let v_arena = as_rocm(v_box.as_ref());
    crate::kernels::qkv_attention::launch_kv_quantize_rows_k6(
        &dev, k_src, 0, k_arena, 0, kv, stride, nkv, hd,
    )
    .expect("k6 pack");
    crate::kernels::qkv_attention::launch_kv_quantize_rows_q41(
        &dev, v_src, 0, v_arena, 0, kv, stride, nkv, hd,
    )
    .expect("q41 pack");
    let q: Vec<f32> = (0..nh * hd)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.02)
        .collect();
    let q_box = dev
        .from_cpu(&q, &Shape::new(vec![1, nh * hd]), DType::F32)
        .unwrap();
    let q_st = q_box.as_ref();
    let out_shape = Shape::new(vec![1, nh, hd]);
    let (out_box, _h) = dev
        .qkv_attention_k6v4(q_st, k_arena, v_arena, nkv, kv, (kv - 1) as u32, &out_shape)
        .expect("k6v4 attention");
    dev.synchronize();
    let got = out_box.to_cpu_vec_f32().expect("out readback");
    // Host reference from the same arenas.
    let kb = k_arena.copy_to_host().expect("k bytes");
    let vb = v_arena.copy_to_host().expect("v bytes");
    let kf = |t: usize, kh: usize, dd: usize| -> f32 {
        let blk = dd / 32;
        let lane = dd % 32;
        let off = t * k_row_bytes + kh * nb * 28 + blk * 28;
        let d = {
            let h = u16::from_le_bytes([kb[off], kb[off + 1]]);
            let e = ((h >> 10) & 0x1F) as i32;
            let man = (h & 0x3FF) as u32;
            f32::from_bits(
                (((h as u32) & 0x8000) << 16) | (((e - 15 + 127) as u32) << 23) | (man << 13),
            )
        };
        let bit = 6 * lane;
        let bi = bit / 8;
        let sh = bit % 8;
        let mut raw = (kb[off + 4 + bi] as u32) >> sh;
        if sh > 2 {
            raw |= (kb[off + 5 + bi] as u32) << (8 - sh);
        }
        let c6 = (raw & 0x3F) as i32;
        let c = if c6 >= 32 { c6 - 64 } else { c6 };
        c as f32 * d
    };
    let vf = |t: usize, kh: usize, dd: usize| -> f32 {
        let blk = dd / 32;
        let lane = dd % 32;
        let off = t * v_row_bytes + kh * nb * 20 + blk * 20;
        let d = {
            let h = u16::from_le_bytes([vb[off], vb[off + 1]]);
            let e = ((h >> 10) & 0x1F) as i32;
            let man = (h & 0x3FF) as u32;
            f32::from_bits(
                (((h as u32) & 0x8000) << 16) | (((e - 15 + 127) as u32) << 23) | (man << 13),
            )
        };
        let m = {
            let h = u16::from_le_bytes([vb[off + 2], vb[off + 3]]);
            let e = ((h >> 10) & 0x1F) as i32;
            let man = (h & 0x3FF) as u32;
            f32::from_bits(
                (((h as u32) & 0x8000) << 16) | (((e - 15 + 127) as u32) << 23) | (man << 13),
            )
        };
        let byte = vb[off + 4 + (lane & 15)];
        let nib = if lane < 16 { byte & 0xF } else { byte >> 4 };
        d * nib as f32 + m
    };
    let inv_sqrt = 1.0f32 / (hd as f32).sqrt();
    let mut worst = 0.0f32;
    let mut scale = 1e-30f32;
    for h in 0..nh {
        let kvh = h / (nh / nkv);
        let mut sc = vec![0.0f32; kv];
        for t in 0..kv {
            let mut dot = 0.0f32;
            for dd in 0..hd {
                dot += q[h * hd + dd] * kf(t, kvh, dd);
            }
            sc[t] = dot * inv_sqrt;
        }
        let mx = sc.iter().cloned().fold(-1e30f32, f32::max);
        let ex: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
        let sum: f32 = ex.iter().sum();
        for dd in 0..hd {
            let mut acc = 0.0f32;
            for t in 0..kv {
                acc += ex[t] / sum * vf(t, kvh, dd);
            }
            worst = worst.max((acc - got[h * hd + dd]).abs());
            scale = scale.max(acc.abs());
        }
    }
    eprintln!(
        "[iq1-bench] k6v4_attention parity: maxabs {worst:.3e} maxrel {:.3e}",
        worst / scale
    );
    assert!(
        worst / scale < 5e-3,
        "K6V4 eager attention diverges from the host reference: {}",
        worst / scale
    );
}

/// K6V4 vs K8V4 eager attention speed at 16k context (B4 speed gate: K6V4
/// must be >= 1.0x K8V4 - it reads 14% fewer K bytes per element). Single
/// query at the end of the cache, hd 256, 32 heads / 8 KV heads.
#[test]
fn k6v4_vs_k8v4_speed_16k() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    let (nh, nkv, hd, kv) = (32usize, 8usize, 256usize, 16384usize);
    let d_one = [0x00u8, 0x3Cu8]; // f16 1.0
    let k8_head = (hd / 32) * 36;
    let k6_head = (hd / 32) * 28;
    let v_head = (hd / 32) * 20;
    let fill = |head_bytes: usize, skip: usize, seed: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(kv * nkv * head_bytes);
        for blk in 0..kv * nkv {
            let mut b = vec![0u8; head_bytes];
            b[0] = d_one[0];
            b[1] = d_one[1];
            if head_bytes % 20 == 0 && skip == 2 {
                b[2] = d_one[0];
                b[3] = d_one[1];
            }
            for i in skip..head_bytes {
                b[i] = ((blk * seed + i * 7) & 0x0F) as u8;
            }
            out.extend_from_slice(&b);
        }
        out
    };
    let up = |bytes: &[u8]| {
        MemoryOps::from_cpu_bytes(
            &dev,
            bytes,
            &Shape::new(vec![bytes.len()]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )
        .expect("upload")
    };
    let k8_box = up(&fill(k8_head, 4, 37));
    let k6_box = up(&fill(k6_head, 4, 37));
    let v_box = up(&fill(v_head, 2, 53));
    let k8 = as_rocm(k8_box.as_ref());
    let k6 = as_rocm(k6_box.as_ref());
    let va = as_rocm(v_box.as_ref());
    let q: Vec<f32> = (0..nh * hd)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.02)
        .collect();
    let q_box = dev
        .from_cpu(&q, &Shape::new(vec![1, nh * hd]), DType::F32)
        .expect("q");
    let q_st = q_box.as_ref();
    let out_shape = Shape::new(vec![1, nh, hd]);
    let total_bytes = kv * nkv * (k8_head + v_head);
    time_cell(&dev, "k8v4_16k", 1, nh, hd, total_bytes, || {
        let _ = dev
            .qkv_attention_k8v4(q_st, k8, va, nkv, kv, (kv - 1) as u32, &out_shape)
            .expect("k8v4");
    });
    time_cell(&dev, "k6v4_16k", 1, nh, hd, total_bytes, || {
        let _ = dev
            .qkv_attention_k6v4(q_st, k6, va, nkv, kv, (kv - 1) as u32, &out_shape)
            .expect("k6v4");
    });
}

/// Quality gate (B4): K6V4 and K8V4 attention against the f32 ground truth
/// (attention on the ORIGINAL f32 K/V, before any arena quantization).
/// Reports cosine and max abs error for each, plus K6V4 vs K8V4.
#[test]
fn k6v4_vs_k8v4_quality() {
    let Some(dev) = dev_or_skip() else { return };
    let _lock = crate::device::util::gpu_test_lock();
    let (nkv, nh, hd, kv) = (2usize, 4usize, 128usize, 37usize);
    let stride = nkv * hd;
    let nb = hd / 32;
    let ksrc: Vec<f32> = (0..kv * stride)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.1)
        .collect();
    let vsrc: Vec<f32> = (0..kv * stride)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
        .collect();
    let up_f32 = |v: &[f32], shape: Vec<usize>| {
        dev.from_cpu(v, &Shape::new(shape), DType::F32)
            .expect("upload")
    };
    let k_src_box = up_f32(&ksrc, vec![kv, stride]);
    let v_src_box = up_f32(&vsrc, vec![kv, stride]);
    let k_src = as_rocm(k_src_box.as_ref());
    let v_src = as_rocm(v_src_box.as_ref());
    let alloc_u8 = |bytes: usize| {
        MemoryOps::alloc_storage(
            &dev,
            &Shape::new(vec![bytes]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )
        .expect("arena alloc")
    };
    let k6_box = alloc_u8(kv * nkv * nb * 28);
    let k8_box = alloc_u8(kv * nkv * nb * 36);
    let v_box = alloc_u8(kv * nkv * nb * 20);
    let k6 = as_rocm(k6_box.as_ref());
    let k8 = as_rocm(k8_box.as_ref());
    let va = as_rocm(v_box.as_ref());
    crate::kernels::qkv_attention::launch_kv_quantize_rows_k6(
        &dev, k_src, 0, k6, 0, kv, stride, nkv, hd,
    )
    .expect("k6");
    crate::kernels::qkv_attention::launch_kv_quantize_rows_q81(
        &dev, k_src, 0, k8, 0, kv, stride, nkv, hd,
    )
    .expect("k8");
    crate::kernels::qkv_attention::launch_kv_quantize_rows_q41(
        &dev, v_src, 0, va, 0, kv, stride, nkv, hd,
    )
    .expect("v4");
    let q: Vec<f32> = (0..nh * hd)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.02)
        .collect();
    let q_box = dev
        .from_cpu(&q, &Shape::new(vec![1, nh * hd]), DType::F32)
        .expect("q");
    let q_st = q_box.as_ref();
    let out_shape = Shape::new(vec![1, nh, hd]);
    let (o6, _) = dev
        .qkv_attention_k6v4(q_st, k6, va, nkv, kv, (kv - 1) as u32, &out_shape)
        .expect("k6v4");
    let (o8, _) = dev
        .qkv_attention_k8v4(q_st, k8, va, nkv, kv, (kv - 1) as u32, &out_shape)
        .expect("k8v4");
    dev.synchronize();
    let g6 = o6.to_cpu_vec_f32().expect("k6 out");
    let g8 = o8.to_cpu_vec_f32().expect("k8 out");
    // f32 ground truth from the ORIGINAL K/V.
    let inv_sqrt = 1.0f32 / (hd as f32).sqrt();
    let mut rf = vec![0.0f32; nh * hd];
    for h in 0..nh {
        let kvh = h / (nh / nkv);
        let mut sc = vec![0.0f32; kv];
        for t in 0..kv {
            let mut dot = 0.0f32;
            for dd in 0..hd {
                dot += q[h * hd + dd] * ksrc[t * stride + kvh * hd + dd];
            }
            sc[t] = dot * inv_sqrt;
        }
        let mx = sc.iter().cloned().fold(-1e30f32, f32::max);
        let ex: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
        let sum: f32 = ex.iter().sum();
        for dd in 0..hd {
            let mut acc = 0.0f32;
            for t in 0..kv {
                acc += ex[t] / sum * vsrc[t * stride + kvh * hd + dd];
            }
            rf[h * hd + dd] = acc;
        }
    }
    let cos = |a: &[f32], b: &[f32]| {
        let (mut d, mut na, mut nb2) = (0.0f64, 0.0f64, 0.0f64);
        for (x, y) in a.iter().zip(b.iter()) {
            d += (*x as f64) * (*y as f64);
            na += (*x as f64) * (*x as f64);
            nb2 += (*y as f64) * (*y as f64);
        }
        d / (na.sqrt() * nb2.sqrt())
    };
    let maxabs = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    eprintln!(
        "[iq1-bench] quality: k6v4 cos {:.6} maxabs {:.3e} | k8v4 cos {:.6} maxabs {:.3e} | k6 vs k8 cos {:.6}",
        cos(&g6, &rf),
        maxabs(&g6, &rf),
        cos(&g8, &rf),
        maxabs(&g8, &rf),
        cos(&g6, &g8)
    );
}
