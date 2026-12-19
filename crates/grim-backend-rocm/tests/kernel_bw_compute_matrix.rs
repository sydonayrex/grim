//! Bandwidth (M=1 decode GEMV) and compute (M=512 prefill GEMM) of every
//! quant format family that has a public ROCm launcher, plus the non-quant
//! reference points.
//!
//! This is the harness behind `docs/benchmarks/2026-12-19-kernel-bw-compute.md`.
//!
//! Method
//! ------
//! - Weights are the checkpoint's own bytes: grim-quant's llama.cpp-faithful
//!   encoders, packed on the CPU, uploaded as
//!   `DType { arith: F32, storage: KQuant(scheme) }`.
//! - M=1 goes through the production decode entry `linear_decode_into`
//!   (includes the Q8_1 activation prequant launch exactly as inference pays
//!   it). M=512 goes through the production prefill entry
//!   `quantized_matmul`.
//! - One cell = `samples` HIP-event samples of `reps` launches each. Reported:
//!   min, median, max and the spread max/min (absolute numbers swing ~2x with
//!   DVFS, so the spread is part of the measurement, not noise to hide).
//! - Correctness sanity per cell: the output must be finite and non-zero. For
//!   M=1 the caller-owned output is poisoned with 0xFF first, so a kernel that
//!   did not run leaves the sentinel and fails the check. For M=512 the output
//!   allocation is owned by the backend call, so only finite/non-zero is
//!   checked.
//!
//! RUN
//! ---
//! ```text
//! flock /tmp/grim-gpu.lock env GRIM_RUN_GPU_TEST=1 \
//!   cargo test -p grim-backend-rocm --release --test kernel_bw_compute_matrix \
//!   -- --ignored --nocapture
//! ```
//! Knobs:
//! - `GRIM_KBC_ONLY=Q4K,IQ4XS` restrict the format list.
//! - `GRIM_KBC_SKIP_M1=1` measure only the M=512 GEMM (for the
//!   `GRIM_IQ_MMQ_PREFILL=1` pass, which must be set at process start).
//! - `GRIM_KBC_SHAPES=nk` extra `N:K` pairs, e.g. `4096:14336,14336:4096`.
//! - `GRIM_KBC_REPS_M1`, `GRIM_KBC_REPS_M512` override the per-sample repeats.

#![allow(dead_code)]

use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::Arc;

use grim_backend_rocm::device::util::{gpu_test_enabled, gpu_test_lock};
use grim_backend_rocm::memory::allocator::RocmCachingAllocator;
use grim_backend_rocm::{
    hipEventCreate, hipEventDestroy, hipEventElapsedTime, hipEventRecord, hipEventSynchronize,
    hipMemset, hipSuccess, RocmDevice, RocmStorage,
};
use grim_tensor::backend::BackendStorage;
use grim_tensor::{
    ArithType, CoreTensorOps, DType, KQuantScheme, MemoryOps, QuantFormat, QuantOps, Shape, Storage,
};

// ── Timing ──────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug)]
struct Stats {
    min_us: f64,
    med_us: f64,
    max_us: f64,
}

impl Stats {
    fn spread(&self) -> f64 {
        if self.min_us > 0.0 {
            self.max_us / self.min_us
        } else {
            f64::NAN
        }
    }
}

fn summarize(mut xs: Vec<f64>) -> Stats {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = xs.len();
    Stats {
        min_us: xs[0],
        med_us: if n % 2 == 1 {
            xs[n / 2]
        } else {
            0.5 * (xs[n / 2 - 1] + xs[n / 2])
        },
        max_us: xs[n - 1],
    }
}

/// HIP-event timing of `reps` launches per sample, as in the rdna4 suite.
fn time_launch(
    dev: &RocmDevice,
    warmup: usize,
    samples: usize,
    reps: usize,
    mut f: impl FnMut(),
) -> Stats {
    for _ in 0..warmup {
        f();
    }
    dev.synchronize();
    let stream = dev.active_stream();
    let mut xs = Vec::with_capacity(samples);
    for _ in 0..samples {
        let mut e0: *mut c_void = null_mut();
        let mut e1: *mut c_void = null_mut();
        unsafe {
            assert_eq!(hipEventCreate(&mut e0), hipSuccess, "hipEventCreate");
            assert_eq!(hipEventCreate(&mut e1), hipSuccess, "hipEventCreate");
            hipEventRecord(e0, stream);
        }
        for _ in 0..reps {
            f();
        }
        unsafe {
            hipEventRecord(e1, stream);
            hipEventSynchronize(e1);
            let mut ms: f32 = 0.0;
            let st = hipEventElapsedTime(&mut ms, e0, e1);
            hipEventDestroy(e0);
            hipEventDestroy(e1);
            assert_eq!(st, hipSuccess, "hipEventElapsedTime");
            xs.push(ms as f64 * 1000.0 / reps as f64);
        }
    }
    summarize(xs)
}

// ── Format table ────────────────────────────────────────────────────────

struct Case {
    name: &'static str,
    scheme: KQuantScheme,
    qformat: QuantFormat,
}

/// Formats that have BOTH a GEMV arm in `linear_decode_into` and a GEMM arm in
/// `quantized_matmul`, and a grim-quant encoder to build real bytes.
/// IQ1_S / IQ1_M have both dispatch arms but no encoder (dequant-only in
/// grim-quant), so they cannot be measured from synthetic weights here.
const CASES: &[Case] = &[
    Case {
        name: "Q2K",
        scheme: KQuantScheme::Q2K,
        qformat: QuantFormat::Q2K,
    },
    Case {
        name: "Q3K",
        scheme: KQuantScheme::Q3K,
        qformat: QuantFormat::Q3K,
    },
    Case {
        name: "Q4K",
        scheme: KQuantScheme::Q4K,
        qformat: QuantFormat::Q4K,
    },
    Case {
        name: "Q5K",
        scheme: KQuantScheme::Q5K,
        qformat: QuantFormat::Q5K,
    },
    Case {
        name: "Q6K",
        scheme: KQuantScheme::Q6K,
        qformat: QuantFormat::Q6K,
    },
    Case {
        name: "Q80",
        scheme: KQuantScheme::Q80,
        qformat: QuantFormat::Q8_0,
    },
    Case {
        name: "IQ2S",
        scheme: KQuantScheme::IQ2S,
        qformat: QuantFormat::Iq2S,
    },
    Case {
        name: "IQ2XS",
        scheme: KQuantScheme::IQ2XS,
        qformat: QuantFormat::Iq2Xs,
    },
    Case {
        name: "IQ2XXS",
        scheme: KQuantScheme::IQ2XXS,
        qformat: QuantFormat::Iq2Xxs,
    },
    Case {
        name: "IQ3S",
        scheme: KQuantScheme::IQ3S,
        qformat: QuantFormat::Iq3S,
    },
    Case {
        name: "IQ3XXS",
        scheme: KQuantScheme::IQ3XXS,
        qformat: QuantFormat::Iq3Xxs,
    },
    Case {
        name: "IQ4NL",
        scheme: KQuantScheme::IQ4NL,
        qformat: QuantFormat::Iq4Nl,
    },
    Case {
        name: "IQ4XS",
        scheme: KQuantScheme::IQ4XS,
        qformat: QuantFormat::Iq4Xs,
    },
    Case {
        name: "GSQRCO",
        scheme: KQuantScheme::GsqRco3p5,
        qformat: QuantFormat::GsqRco3p5,
    },
    Case {
        name: "Q2_0",
        scheme: KQuantScheme::Q2_0,
        qformat: QuantFormat::Q2_0,
    },
];

fn pack(scheme: KQuantScheme, vals: &[f32]) -> Result<Vec<u8>, String> {
    let q = |r: grim_tensor::Result<Vec<u8>>| r.map_err(|e| e.to_string());
    match scheme {
        KQuantScheme::Q2K => q(grim_quant::quant_q2k(vals)),
        KQuantScheme::Q3K => q(grim_quant::quant_q3k(vals)),
        KQuantScheme::Q4K => q(grim_quant::quant_q4k(vals)),
        KQuantScheme::Q5K => q(grim_quant::quant_q5k(vals)),
        KQuantScheme::Q6K => q(grim_quant::quant_q6k(vals)),
        KQuantScheme::Q80 => q(grim_quant::quant_q80(vals)),
        KQuantScheme::IQ2S => q(grim_quant::quant_iq2s(vals)),
        KQuantScheme::IQ2XS => q(grim_quant::quant_iq2xs(vals)),
        KQuantScheme::IQ2XXS => q(grim_quant::quant_iq2xxs(vals)),
        KQuantScheme::IQ3S => q(grim_quant::quant_iq3s(vals)),
        KQuantScheme::IQ3XXS => q(grim_quant::quant_iq3xxs(vals)),
        KQuantScheme::IQ4NL => q(grim_quant::quant_iq4nl(vals)),
        KQuantScheme::IQ4XS => q(grim_quant::quant_iq4xs(vals)),
        KQuantScheme::GsqRco3p5 => {
            // 18 B per 64 weights; the block writer ORs codes into `out`.
            let mut out = vec![0u8; vals.len() / 64 * 18];
            grim_quant::quantize_gsq_rco_3p5_block(vals, &mut out).map_err(|e| e.to_string())?;
            Ok(out)
        }
        KQuantScheme::Q2_0 => {
            let mut out = vec![0u8; vals.len() / 64 * 18];
            grim_quant::quantize_q2_0_block(vals, &mut out).map_err(|e| e.to_string())?;
            Ok(out)
        }
        other => Err(format!("no grim-quant encoder for {other:?}")),
    }
}

fn wbytes_per_k(scheme: KQuantScheme, k: usize, n: usize, packed_len: usize) -> f64 {
    let _ = (scheme, k);
    packed_len as f64 / n as f64
}

fn rng_vals(count: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    };
    (0..count)
        .map(|_| ((next() & 0xffff) as f32 / 32768.0) - 1.0)
        .collect()
}

fn alloc_rocm(dev: &RocmDevice, dims: &[usize], dtype: DType) -> RocmStorage {
    let alloc: Arc<RocmCachingAllocator> = dev.allocator_handle();
    RocmStorage::alloc_gpu(&Shape::new(dims.to_vec()), dtype, &alloc, dev.ordinal()).expect("alloc")
}

fn u8_native() -> DType {
    DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    }
}

fn check_out_finite_nonzero(v: &[f32], what: &str) {
    assert!(
        v.iter().all(|x| x.is_finite()),
        "{what}: output has non-finite values"
    );
    assert!(v.iter().any(|&x| x != 0.0), "{what}: output is all zero");
}

// ── One format ─────────────────────────────────────────────────────────

struct Cfg {
    n: usize,
    k: usize,
    m_prefill: usize,
    reps_m1: usize,
    reps_m512: usize,
    samples: usize,
    skip_m1: bool,
}

fn measure_format(dev: &RocmDevice, case: &Case, cfg: &Cfg) {
    let (n, k) = (cfg.n, cfg.k);
    let tag = case.name;
    let vals = rng_vals(n * k, 0x9E37 + n as u64 * 31 + k as u64 * 7);
    let t0 = std::time::Instant::now();
    let packed = match pack(case.scheme, &vals) {
        Ok(p) => p,
        Err(e) => {
            eprintln!(
                "KBC fmt={tag} N={n} K={k} NO_ENTRY pack failed: {}",
                e.replace('\n', " ")
            );
            return;
        }
    };
    let pack_s = t0.elapsed().as_secs_f64();
    let row_bytes = wbytes_per_k(case.scheme, k, n, packed.len());
    let wb = packed.len() as f64;
    let w_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(case.scheme),
    };
    let w_st = MemoryOps::from_cpu_bytes(dev, &packed, &Shape::new(vec![n, k]), w_dtype)
        .expect("upload weights");
    let w_rs = w_st
        .as_any()
        .downcast_ref::<RocmStorage>()
        .expect("rocm weight");

    // ── M=1: decode GEMV ────────────────────────────────────────────
    if !cfg.skip_m1 {
        let act: Vec<f32> = (0..k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
        let act_st = CoreTensorOps::from_cpu(dev, &act, &Shape::new(vec![1, k]), DType::F32)
            .expect("upload act");
        let q81 = alloc_rocm(dev, &[(k / 32) * 36], u8_native());
        let out = alloc_rocm(dev, &[n], DType::F32);
        // Poison so a kernel that did not run leaves the sentinel.
        unsafe {
            assert_eq!(
                hipMemset(
                    out.device_ptr_u64().expect("out ptr") as *mut c_void,
                    0xFF,
                    n * 4
                ),
                hipSuccess,
                "poison"
            );
        }
        match dev.linear_decode_into(act_st.as_ref(), w_rs, &out, &q81) {
            Ok(_) => {
                let ov = out.to_cpu_vec_f32().expect("readback m1");
                check_out_finite_nonzero(&ov, &format!("{tag} M=1"));
                let st = time_launch(dev, 3, cfg.samples, cfg.reps_m1, || {
                    dev.linear_decode_into(act_st.as_ref(), w_rs, &out, &q81)
                        .expect("linear_decode_into");
                });
                let gbps = |t: f64| wb / (t * 1e-6) / 1e9;
                let gflops = |t: f64| 2.0 * (n * k) as f64 / (t * 1e-6) / 1e9;
                eprintln!(
                    "KBC fmt={tag} N={n} K={k} M=1 wbytes={wb:.0} row_bytes={row_bytes:.1} pack_s={pack_s:.2} \
                     min_us={:.2} med_us={:.2} max_us={:.2} spread={:.2} \
                     GBps_med={:.1} GBps_min={:.1} GFLOPs_med={:.1} GFLOPs_min={:.1}",
                    st.min_us,
                    st.med_us,
                    st.max_us,
                    st.spread(),
                    gbps(st.med_us),
                    gbps(st.min_us),
                    gflops(st.med_us),
                    gflops(st.min_us),
                );
            }
            Err(e) => {
                eprintln!(
                    "KBC fmt={tag} N={n} K={k} M=1 ERROR {}",
                    e.to_string().replace('\n', " ")
                );
            }
        }
    }

    // ── M=512: prefill GEMM ─────────────────────────────────────────
    let m = cfg.m_prefill;
    let a_host = vec![0.01f32; m * k];
    let a_st = CoreTensorOps::from_cpu(dev, &a_host, &Shape::new(vec![m, k]), DType::F32)
        .expect("upload a");
    let out_shape = Shape::new(vec![m, n]);
    let first = dev.quantized_matmul(a_st.as_ref(), w_rs, &[], case.qformat, &out_shape);
    match first {
        Ok((out, _h)) => {
            let ov = out
                .as_any()
                .downcast_ref::<RocmStorage>()
                .expect("rocm out")
                .to_cpu_vec_f32()
                .expect("readback m512");
            check_out_finite_nonzero(&ov, &format!("{tag} M={m}"));
            drop(out);
            let st = time_launch(dev, 2, cfg.samples, cfg.reps_m512, || {
                let (o, _h) = dev
                    .quantized_matmul(a_st.as_ref(), w_rs, &[], case.qformat, &out_shape)
                    .expect("quantized_matmul");
                std::mem::drop(o);
            });
            let flops = 2.0 * (m * n * k) as f64;
            let tflops = |t: f64| flops / (t * 1e-6) / 1e12;
            // Effective arithmetic intensity of the GEMM cell.
            let ai = flops / wb;
            eprintln!(
                "KBC fmt={tag} N={n} K={k} M={m} min_us={:.1} med_us={:.1} max_us={:.1} spread={:.2} \
                 TFLOPs_med={:.2} TFLOPs_min={:.2} AI_flop_per_wbyte={ai:.1}",
                st.min_us,
                st.med_us,
                st.max_us,
                st.spread(),
                tflops(st.med_us),
                tflops(st.min_us),
            );
        }
        Err(e) => {
            eprintln!(
                "KBC fmt={tag} N={n} K={k} M={m} ERROR {}",
                e.to_string().replace('\n', " ")
            );
        }
    }
    dev.synchronize();
    drop(w_st);
}

// ── Non-quant reference: f16 tiled WMMA GEMM at M=512 ───────────────────

fn upload_f16(dev: &RocmDevice, data: &[f32], dims: &[usize]) -> Box<dyn BackendStorage> {
    let bytes: Vec<u8> = data
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_bits().to_ne_bytes())
        .collect();
    dev.from_cpu_bytes(
        &bytes,
        &Shape::new(dims.to_vec()),
        DType {
            arith: ArithType::F16,
            storage: Storage::Native,
        },
    )
    .expect("f16 upload")
}

fn measure_f16_wmma(dev: &RocmDevice, cfg: &Cfg) {
    let (n, k, m) = (cfg.n, cfg.k, cfg.m_prefill);
    let a_f16 = upload_f16(dev, &vec![0.5f32; m * k], &[m, k]);
    let b_f16 = upload_f16(dev, &vec![0.5f32; n * k], &[n, k]);
    let o_f16 = upload_f16(dev, &vec![0.0f32; m * n], &[m, n]);
    let (a_rs, b_rs, o_rs) = (
        grim_backend_rocm::as_rocm(&*a_f16).expect("rocm"),
        grim_backend_rocm::as_rocm(&*b_f16).expect("rocm"),
        grim_backend_rocm::as_rocm(&*o_f16).expect("rocm"),
    );
    if let Err(e) = dev.launch_wmma_gemm_b_transposed(a_rs, b_rs, o_rs, m, n, k) {
        eprintln!(
            "KBC fmt=F16_WMMA N={n} K={k} M={m} ERROR {}",
            e.to_string().replace('\n', " ")
        );
        return;
    }
    let st = time_launch(dev, 2, cfg.samples, cfg.reps_m512, || {
        dev.launch_wmma_gemm_b_transposed(a_rs, b_rs, o_rs, m, n, k)
            .expect("wmma tiled");
    });
    let ov = o_rs.to_cpu_vec_f32().expect("wmma readback");
    assert!(ov.iter().any(|&x| x != 0.0), "tiled WMMA output all zero");
    let flops = 2.0 * (m * n * k) as f64;
    let wb = 2.0 * (n * k) as f64; // f16 weight bytes
    eprintln!(
        "KBC fmt=F16_WMMA N={n} K={k} M={m} wbytes={wb:.0} min_us={:.1} med_us={:.1} max_us={:.1} spread={:.2} \
         TFLOPs_med={:.2} TFLOPs_min={:.2} AI_flop_per_wbyte={:.1}",
        st.min_us,
        st.med_us,
        st.max_us,
        st.spread(),
        flops / (st.med_us * 1e-6) / 1e12,
        flops / (st.min_us * 1e-6) / 1e12,
        flops / wb,
    );
}

/// Dense f32 GEMM at M=512 through the generic matmul (rocBLAS) - the
/// unquantized compute reference the quant GEMMs are judged against.
fn measure_f32_dense(dev: &RocmDevice, cfg: &Cfg) {
    let (n, k, m) = (cfg.n, cfg.k, cfg.m_prefill);
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
    let b: Vec<f32> = (0..k * n).map(|i| ((i % 11) as f32 - 5.0) * 0.01).collect();
    let a_st = CoreTensorOps::from_cpu(dev, &a, &Shape::new(vec![m, k]), DType::F32).expect("a");
    let b_st = CoreTensorOps::from_cpu(dev, &b, &Shape::new(vec![k, n]), DType::F32).expect("b");
    let out_shape = Shape::new(vec![m, n]);
    let (_o, _h) = dev
        .matmul(a_st.as_ref(), b_st.as_ref(), &out_shape)
        .expect("matmul");
    let st = time_launch(dev, 2, cfg.samples, cfg.reps_m512, || {
        let (o, _h) = dev
            .matmul(a_st.as_ref(), b_st.as_ref(), &out_shape)
            .expect("matmul");
        std::mem::drop(o);
    });
    let flops = 2.0 * (m * n * k) as f64;
    eprintln!(
        "KBC fmt=F32_DENSE N={n} K={k} M={m} wbytes={} min_us={:.1} med_us={:.1} max_us={:.1} spread={:.2} \
         TFLOPs_med={:.2} TFLOPs_min={:.2}",
        k * n * 4,
        st.min_us,
        st.med_us,
        st.max_us,
        st.spread(),
        flops / (st.med_us * 1e-6) / 1e12,
        flops / (st.min_us * 1e-6) / 1e12,
    );
}

// ── Test entry ─────────────────────────────────────────────────────────

#[test]
#[ignore = "device-gated: run with GRIM_RUN_GPU_TEST=1"]
fn kernel_bw_compute_matrix() {
    if !gpu_test_enabled() {
        eprintln!("[kbc] skipping: set GRIM_RUN_GPU_TEST=1");
        return;
    }
    let _lock = gpu_test_lock();
    let dev = RocmDevice::try_new(0).expect("RocmDevice::try_new(0)");
    eprintln!("[kbc] arch={} ordinal={}", dev.gcn_arch(), dev.ordinal());

    let n: usize = std::env::var("GRIM_KBC_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let k: usize = std::env::var("GRIM_KBC_K")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let cfg = Cfg {
        n,
        k,
        m_prefill: 512,
        reps_m1: std::env::var("GRIM_KBC_REPS_M1")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(20),
        reps_m512: std::env::var("GRIM_KBC_REPS_M512")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3),
        samples: 5,
        skip_m1: std::env::var("GRIM_KBC_SKIP_M1").as_deref() == Ok("1"),
    };
    let only: Option<Vec<String>> = std::env::var("GRIM_KBC_ONLY").ok().map(|v| {
        v.split(',')
            .map(|x| x.trim().to_ascii_uppercase())
            .collect()
    });
    let exclude: Vec<String> = std::env::var("GRIM_KBC_EXCLUDE")
        .map(|v| {
            v.split(',')
                .map(|x| x.trim().to_ascii_uppercase())
                .collect()
        })
        .unwrap_or_default();
    let want = |name: &str| {
        !exclude.iter().any(|x| x == name)
            && match &only {
                Some(list) => list.iter().any(|x| x == name),
                None => true,
            }
    };
    let do_refs = only.is_none();

    if do_refs {
        measure_f32_dense(&dev, &cfg);
        measure_f16_wmma(&dev, &cfg);
    }
    for case in CASES {
        if !want(case.name) {
            continue;
        }
        eprintln!("[kbc] === {} (N={n} K={k}) ===", case.name);
        measure_format(&dev, case, &cfg);
    }
}
