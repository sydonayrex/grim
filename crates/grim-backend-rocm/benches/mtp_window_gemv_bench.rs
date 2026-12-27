//! MTP window GEMV microbench: what does an m-row verify window cost versus
//! one m=1 decode step, per real GEMV shape and quant type?
//!
//! Task 8 go/no-go (plans/mtp/lane-D-window-gemv.md step 4): for every shape
//! the model actually runs through the GEMV dispatch, print
//! `t(m=2) / t(m=1)` for the current dispatch, and (once the branch exists)
//! for `GRIM_MTP_WINDOW_SHARED=1`. If the current ratio is <= 1.15 on shapes
//! covering >= 80% of GEMV bytes, the shared-read kernel is *not needed*.
//!
//! The 27B Qwen3.5 GGUF is not on this machine, so the case table below is
//! the dense GEMV weight list of the available Xing4.0-29B-A4B-IQ3_M-MTP
//! (`/drive/bigfast/xing40_allq2k.gguf`), read with
//! `cargo run -p grim-format --example list_tensors -- <gguf>`. Rerun the
//! enumeration for the 27B (same command) and replace the table when it lands.
//! MoE expert tensors (the byte majority of that model) are excluded: they
//! route through the grouped MoE GEMM, not `dot_gemv`.
//!
//! Each case is timed through the production eager dispatch
//! (`quantized_matmul`, including the Q8_1 activation prequant, cached across
//! the timed reps exactly as in decode), with the weight packed by grim-quant's
//! own encoder for that format.
//!
//! Arms are selected by env at process start (the dispatch caches several of
//! them in `OnceLock`s):
//!   (default)                  current dispatch
//!   GRIM_MTP_WINDOW_SHARED=1   shared weight-read window kernel (Task 8)
//!   GRIM_MTP_WINDOW_MULTI=1    existing `_multi` arm (not bitwise, opt-in)
//!
//! RUN:
//!   flock /tmp/grim-gpu.lock env GRIM_GPU_TEST=1 \
//!     CARGO_TARGET_DIR=/drive/bigfast/grim/.worktrees/target \
//!     cargo test -p grim-backend-rocm --bench mtp_window_gemv_bench -- --nocapture
//! Repeat with GRIM_MTP_WINDOW_SHARED=1 / GRIM_MTP_WINDOW_MULTI=1 for other arms.

use std::time::Instant;

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_tensor::{
    ArithType, CoreTensorOps, DType, MemoryOps, QuantFormat, QuantOps, Shape, Storage,
};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn rand_f32(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (((*seed >> 33) as u32) as f32 / u32::MAX as f32) * 2.0 - 1.0
}

/// Pack `rows` x `k` f32 into `qfmt` with grim-quant's own encoder.
fn pack(qfmt: QuantFormat, w: &[f32]) -> Vec<u8> {
    match qfmt {
        QuantFormat::Q4K => grim_quant::quant_q4k(w).expect("q4k"),
        QuantFormat::Q5K => grim_quant::quant_q5k(w).expect("q5k"),
        QuantFormat::Q6K => grim_quant::quant_q6k(w).expect("q6k"),
        QuantFormat::Iq4Xs => grim_quant::quant_iq4xs(w).expect("iq4xs"),
        QuantFormat::Iq3S => grim_quant::quant_iq3s(w).expect("iq3s"),
        QuantFormat::Iq4Nl => grim_quant::quant_iq4nl(w).expect("iq4nl"),
        other => panic!("no packer wired for {other:?}"),
    }
}

/// One production GEMV case: weight is [n rows, k cols] in `qfmt`.
struct Case {
    label: &'static str,
    qfmt: QuantFormat,
    k: usize,
    n: usize,
    /// How many tensors of this exact shape the model has (for byte coverage).
    multiplicity: u64,
}

/// Dense 2-D GEMV weights of Xing4.0-29B-A4B (per-layer shapes x layer count).
/// Shapes are (k, n): dims in the GGUF are [k, n] (ne0 = k).
fn cases() -> Vec<Case> {
    // 27B Qwen3.5 dense 2-D GEMV weights (Qwen3.5-27B-MTP-Q4_K_M), enumerated
    // from the GGUF: shape = (k, n), multiplicity = layer count. Q4_K is 71% of
    // the GEMV bytes, Q6_K 28%, Q5_K (ssm_out) 6.5%.
    vec![
        Case {
            label: "ffn_gate",
            qfmt: QuantFormat::Q4K,
            k: 5120,
            n: 17408,
            multiplicity: 65,
        },
        Case {
            label: "ffn_up",
            qfmt: QuantFormat::Q4K,
            k: 5120,
            n: 17408,
            multiplicity: 65,
        },
        Case {
            label: "ffn_down",
            qfmt: QuantFormat::Q6K,
            k: 17408,
            n: 5120,
            multiplicity: 33,
        },
        Case {
            label: "ffn_down",
            qfmt: QuantFormat::Q4K,
            k: 17408,
            n: 5120,
            multiplicity: 32,
        },
        Case {
            label: "lm_head",
            qfmt: QuantFormat::Q6K,
            k: 5120,
            n: 248320,
            multiplicity: 1,
        },
        Case {
            label: "ssm_out",
            qfmt: QuantFormat::Q5K,
            k: 6144,
            n: 5120,
            multiplicity: 48,
        },
        Case {
            label: "attn_qkv",
            qfmt: QuantFormat::Q6K,
            k: 5120,
            n: 10240,
            multiplicity: 24,
        },
        Case {
            label: "attn_qkv",
            qfmt: QuantFormat::Q4K,
            k: 5120,
            n: 10240,
            multiplicity: 24,
        },
        Case {
            label: "attn_gate",
            qfmt: QuantFormat::Q4K,
            k: 5120,
            n: 6144,
            multiplicity: 48,
        },
        Case {
            label: "attn_q",
            qfmt: QuantFormat::Q4K,
            k: 5120,
            n: 12288,
            multiplicity: 17,
        },
        Case {
            label: "attn_output",
            qfmt: QuantFormat::Q4K,
            k: 6144,
            n: 5120,
            multiplicity: 17,
        },
        Case {
            label: "attn_k",
            qfmt: QuantFormat::Q4K,
            k: 5120,
            n: 1024,
            multiplicity: 17,
        },
        Case {
            label: "attn_v",
            qfmt: QuantFormat::Q6K,
            k: 5120,
            n: 1024,
            multiplicity: 9,
        },
        // Synthetic body shapes (multiplicity 0, not in the coverage sum):
        // keep the shared branch observable for formats the 27B lacks.
        Case {
            label: "q6k_body(synthetic)",
            qfmt: QuantFormat::Q6K,
            k: 3584,
            n: 3584,
            multiplicity: 0,
        },
        Case {
            label: "iq4xs_body(synthetic)",
            qfmt: QuantFormat::Iq4Xs,
            k: 3584,
            n: 3584,
            multiplicity: 0,
        },
    ]
}

/// Amortized per-call wall time: enqueue `reps` calls back-to-back, keep every
/// output alive (dropping one early could free its buffer under a queued
/// kernel), sync once at the end.
fn time_calls(
    dev: &RocmDevice,
    b_dev: &dyn grim_tensor::BackendStorage,
    a_dev: &dyn grim_tensor::BackendStorage,
    qfmt: QuantFormat,
    m: usize,
    n: usize,
    reps: usize,
) -> f64 {
    let out_shape = Shape::new(vec![m, n]);
    let mut keep = Vec::with_capacity(reps);
    let t0 = Instant::now();
    for _ in 0..reps {
        let (o, h) = dev
            .quantized_matmul(a_dev, b_dev, &[], qfmt, &out_shape)
            .expect("quantized_matmul");
        keep.push((o, h));
    }
    keep.last()
        .expect("reps > 0")
        .1
        .synchronize()
        .expect("sync");
    // The KQuant GEMV arms return a ReadyHandle (no-op synchronize), so the
    // handle alone would time enqueue only. hipDeviceSynchronize is the
    // honest drain; it is what the D2H copy in production forces anyway.
    dev.synchronize();
    let dt = t0.elapsed().as_secs_f64() / reps as f64;
    drop(keep);
    dt
}

fn arm_name() -> &'static str {
    let on = |v: &str| matches!(std::env::var(v).as_deref(), Ok("1" | "true" | "on"));
    if on("GRIM_MTP_WINDOW_SHARED") {
        "shared"
    } else if on("GRIM_MTP_WINDOW_MULTI") {
        "multi"
    } else {
        "current"
    }
}

#[test]
fn mtp_window_gemv_ratios() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU (GRIM_GPU_TEST=1)");
        return;
    };
    let arm = arm_name();
    eprintln!("[arm] {arm} (gpu_target={})", dev.gpu_target_str());
    let mut seed = 0x5EED_0001u64;

    let mut covered_bytes = 0u64;
    let mut covered_total = 0u64;
    let mut covered_le115 = 0u64;
    let mut weighted_num = 0f64;

    for c in cases() {
        let (k, n, qfmt) = (c.k, c.n, c.qfmt);
        let b_bytes = if k % 256 == 0 {
            // Weight tile: 64 rows quantized from random data, repeated to n
            // rows. Repeating whole rows keeps every block scale a real
            // packed value.
            let tile_rows = 64usize;
            let w: Vec<f32> = (0..tile_rows * k)
                .map(|_| rand_f32(&mut seed) * 0.1)
                .collect();
            let tile = pack(qfmt, &w);
            let row_bytes = tile.len() / tile_rows;
            assert_eq!(tile.len(), tile_rows * row_bytes);
            let mut b = Vec::with_capacity(row_bytes * n);
            for _ in 0..n / tile_rows {
                b.extend_from_slice(&tile);
            }
            b.extend_from_slice(&tile[..row_bytes * (n % tile_rows)]);
            b
        } else {
            // Not super-block aligned per row: the packer has no per-row
            // stride to repeat, so pack the whole matrix in one go.
            let w: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed) * 0.1).collect();
            pack(qfmt, &w)
        };

        let w_bytes = b_bytes.len() as u64;
        let q_dtype = DType {
            arith: ArithType::F32,
            storage: Storage::from(qfmt),
        };
        let b_dev =
            MemoryOps::from_cpu_bytes(&dev, &b_bytes, &Shape::new(vec![b_bytes.len()]), q_dtype)
                .expect("upload weight");

        let rows: Vec<f32> = (0..2 * k).map(|_| rand_f32(&mut seed)).collect();
        let a1 = CoreTensorOps::from_cpu(&dev, &rows[..k], &Shape::new(vec![1, k]), DType::F32)
            .expect("a1");
        let a2 =
            CoreTensorOps::from_cpu(&dev, &rows, &Shape::new(vec![2, k]), DType::F32).expect("a2");

        // Warmup (also fills the Q8_1 act cache for each m).
        for (a, m) in [(&a1, 1usize), (&a2, 2)] {
            let (o, h) = dev
                .quantized_matmul(
                    a.as_ref(),
                    b_dev.as_ref(),
                    &[],
                    qfmt,
                    &Shape::new(vec![m, n]),
                )
                .expect("warmup");
            h.synchronize().expect("sync");
            drop(o);
        }
        dev.synchronize();

        let t1_once = time_calls(&dev, b_dev.as_ref(), a1.as_ref(), qfmt, 1, n, 1);
        // ~30 ms of work per arm, capped so the kept outputs stay < 128 MB.
        let out_bytes = (n * 4) as f64;
        let reps = ((0.03 / t1_once.max(1e-9)) as usize)
            .clamp(3, 200)
            .min((128e6 / out_bytes) as usize);
        // Interleaved best-of-3: alternating the m=1 and m=2 batches keeps
        // DVFS drift from loading onto one arm (a sequential m=1-then-m=2
        // run swung unchanged kernels by +-20%). Min per arm is the least
        // noisy estimate; the GPU is flock-serialized.
        let (mut t1, mut t2) = (f64::INFINITY, f64::INFINITY);
        for _ in 0..3 {
            t1 = t1.min(time_calls(
                &dev,
                b_dev.as_ref(),
                a1.as_ref(),
                qfmt,
                1,
                n,
                reps,
            ));
            t2 = t2.min(time_calls(
                &dev,
                b_dev.as_ref(),
                a2.as_ref(),
                qfmt,
                2,
                n,
                reps,
            ));
        }
        let ratio = t2 / t1;

        eprintln!(
            "[{arm}] {:<24} {:<6} k={:<6} n={:<7} m1={:>9.1}us m2={:>9.1}us ratio={ratio:.3}",
            c.label,
            format!("{qfmt:?}"),
            k,
            n,
            t1 * 1e6,
            t2 * 1e6,
        );

        if c.multiplicity > 0 {
            let bytes = w_bytes * c.multiplicity;
            covered_bytes += bytes;
            covered_total += bytes;
            weighted_num += ratio * bytes as f64;
            if ratio <= 1.15 {
                covered_le115 += bytes;
            }
        }
    }

    eprintln!(
        "[summary arm={arm}] byte-weighted m2/m1 ratio = {:.3}; bytes with ratio <= 1.15: {:.1}%",
        weighted_num / covered_total as f64,
        100.0 * covered_le115 as f64 / covered_total as f64
    );
    eprintln!(
        "[summary arm={arm}] covered GEMV bytes = {covered_bytes} ({:.2} GiB)",
        covered_bytes as f64 / (1u64 << 30) as f64
    );
}

/// The real 27B LM head (Q6_K, n=248320, k=5120) at m=1,2,4,8: which eager
/// dispatch arm runs and what it costs. The head IS the answer token, so its
/// errors are not diluted over layers; the gate keeps n >= 65536 out of the
/// dot4 block at m > 1, so m=2..8 land on the 16-row WMMA tile while m=1 runs
/// the f32act GEMV. This bench decides whether that routing needs changing
/// (plan Stage 1.1).
#[test]
fn lm_head_27b_m_sweep() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU (GRIM_GPU_TEST=1)");
        return;
    };
    let arm = arm_name();
    eprintln!("[arm] {arm} (gpu_target={})", dev.gpu_target_str());
    let mut seed = 0x5EED_0002u64;
    let (k, n, qfmt) = (5120usize, 248320usize, QuantFormat::Q6K);

    // Weight: 64 real rows packed once, repeated to n rows.
    let tile_rows = 64usize;
    let w: Vec<f32> = (0..tile_rows * k)
        .map(|_| rand_f32(&mut seed) * 0.1)
        .collect();
    let tile = pack(qfmt, &w);
    let row_bytes = tile.len() / tile_rows;
    let mut b = Vec::with_capacity(row_bytes * n);
    for _ in 0..n / tile_rows {
        b.extend_from_slice(&tile);
    }
    b.extend_from_slice(&tile[..row_bytes * (n % tile_rows)]);
    let q_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::from(qfmt),
    };
    let b_dev = MemoryOps::from_cpu_bytes(&dev, &b, &Shape::new(vec![b.len()]), q_dtype)
        .expect("upload head");

    let a_rows: Vec<f32> = (0..8 * k).map(|_| rand_f32(&mut seed)).collect();
    let f32_dt = || DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    let u8_dt = || DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    };
    let b_st = grim_backend_rocm::as_rocm(b_dev.as_ref()).expect("head weights on rocm");
    let mut t1 = f64::INFINITY;
    let mut results = Vec::new();
    for m in [1usize, 2, 4, 8] {
        // Drive the real Q8_1 decode entry: the model prequantizes every
        // activation to Q8_1 and calls this dispatch, so timing
        // `quantized_matmul` on f32 activations would measure the f32act
        // kernel instead (and never the multi-row forms under test).
        let a_f32 = MemoryOps::from_cpu_bytes(
            &dev,
            &a_rows[..m * k]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
            &Shape::new(vec![m, k]),
            f32_dt(),
        )
        .expect("a");
        let a_q81 = MemoryOps::from_cpu_bytes(
            &dev,
            &vec![0u8; m * (k / 32) * 36],
            &Shape::new(vec![m, k]),
            u8_dt(),
        )
        .expect("a81");
        let a_f32_st = grim_backend_rocm::as_rocm(&*a_f32).expect("a rocm");
        let a_st = grim_backend_rocm::as_rocm(&*a_q81).expect("a81 rocm");
        dev.launch_quantize_q8_1(a_f32_st, a_st, m, k)
            .expect("quantize act");
        let y = MemoryOps::from_cpu_bytes(
            &dev,
            &vec![0u8; m * n * 4],
            &Shape::new(vec![m, n]),
            f32_dt(),
        )
        .expect("y");
        let y_st = grim_backend_rocm::as_rocm(&*y).expect("y rocm");
        // Warmup (JIT + act caches for this m).
        dev.launch_dot4_q6k_q81_gemv(a_st, b_st, y_st, m, n, k)
            .expect("warm");
        dev.synchronize();
        let time = |reps: usize| -> f64 {
            dev.synchronize();
            let t0 = Instant::now();
            for _ in 0..reps {
                dev.launch_dot4_q6k_q81_gemv(a_st, b_st, y_st, m, n, k)
                    .expect("gemv");
            }
            dev.synchronize();
            t0.elapsed().as_secs_f64() / reps as f64
        };
        let t_once = time(1);
        let reps = ((0.03 / t_once.max(1e-9)) as usize)
            .clamp(3, 200)
            .min((128e6 / (n * 4) as f64) as usize);
        let mut t = f64::INFINITY;
        for _ in 0..3 {
            t = t.min(time(reps));
        }
        if m == 1 {
            t1 = t;
        }
        results.push((m, t));
    }
    for (m, t) in results {
        eprintln!(
            "[head27b] {arm} m={m} {:>9.1}us ratio_vs_m1={:.3}",
            t * 1e6,
            t / t1
        );
    }
}
