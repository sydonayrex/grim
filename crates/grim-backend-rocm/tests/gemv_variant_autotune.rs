//! Measures the GEMV variants for IQ2*/IQ1*/Q3_K across M and writes the
//! `GemvTable` JSON (and, opt-in, the M_cut table via `record_m_cut`).
//!
//! This is the harness behind `GRIM_ASTRUM_GEMV_TABLE`: it never changes a
//! default by itself. Run with `GRIM_GPU_TEST=1` and
//! `GRIM_ASTRUM_GEMV_TABLE_OUT=/path/table.json`; inspect the printed
//! speedups, then point `GRIM_ASTRUM_GEMV_TABLE` at the file to apply it.
//!
//! Weights are synthesized (random block bytes with a small finite fp16
//! scale): no local checkpoint carries these formats, and the variant choice
//! depends on shapes and kernel structure, not on weight values.

use grim_backend_rocm::as_rocm;
use grim_backend_rocm::device::compute::gemv_dispatch_table::{
    GemvKey, GemvTable, GemvVariant,
};
use grim_backend_rocm::kernels::mmq_rdna::MmqFormat;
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
    fn next_u8(&mut self) -> u8 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u8
    }
}

/// Warmup, then the MEDIAN of `samples` device-synchronized timings.
///
/// Median, not mean: a single hiccup (another test, a clock change) must not
/// move the variant choice. Warmup: the first launch pays lazy driver work.
fn time_median_ms(dev: &RocmDevice, mut f: impl FnMut()) -> f64 {
    f();
    dev.synchronize();
    let mut samples = Vec::with_capacity(7);
    for _ in 0..7 {
        let t0 = std::time::Instant::now();
        f();
        dev.synchronize();
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

/// Waves a launch puts on the device, and how much of the machine that fills.
///
/// The strata sizing rule (`128 / (gx * gy)` blocks desired) generalizes to:
/// a variant that leaves most CUs idle cannot be trusted to be "the fastest
/// kernel" - it may just be measuring a different occupancy regime.
fn occupancy(dev: &RocmDevice, grid: (u32, u32), block_threads: u32) -> (u32, f64) {
    let waves = ((grid.0 * grid.1) as f64 * (block_threads as f64 / 32.0)).ceil() as u32;
    let cus = dev.cached_hardware_spec().cu_count.max(1);
    (waves, waves as f64 / cus as f64)
}

/// A format under test: tag, block geometry, and how to launch each variant.
struct FormatCase {
    tag: &'static str,
    block_elems: usize,
    block_bytes: usize,
    scale_offsets: &'static [usize],
    launch: fn(&RocmDevice, &grim_backend_rocm::RocmStorage, &grim_backend_rocm::RocmStorage, &grim_backend_rocm::RocmStorage, usize, usize, usize, Variant) -> Result<(), String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Variant {
    Plain,
    RowsR2,
    Mmq,
    /// The production default for IQ1: the fused-dequant grouped GEMM.
    Fused,
    /// PQ2_0's f32-activation GEMV twin (`GRIM_PQ2_F32ACT`).
    F32Act,
}

type LaunchFn = fn(
    &RocmDevice,
    &grim_backend_rocm::RocmStorage,
    &grim_backend_rocm::RocmStorage,
    &grim_backend_rocm::RocmStorage,
    usize,
    usize,
    usize,
) -> grim_tensor::Result<*mut std::ffi::c_void>;

/// Shared variant body for the formats with a base and a rows_r2 launcher.
#[allow(clippy::too_many_arguments)]
fn dispatch(
    dev: &RocmDevice,
    mmqf: MmqFormat,
    plain: LaunchFn,
    r2: Option<LaunchFn>,
    a: &grim_backend_rocm::RocmStorage,
    b: &grim_backend_rocm::RocmStorage,
    o: &grim_backend_rocm::RocmStorage,
    m: usize,
    n: usize,
    k: usize,
    v: Variant,
) -> Result<(), String> {
    match v {
        Variant::Plain => plain(dev, a, b, o, m, n, k).map(|_| ()).map_err(|e| e.to_string()),
        Variant::RowsR2 => match r2 {
            Some(f) => f(dev, a, b, o, m, n, k).map(|_| ()).map_err(|e| e.to_string()),
            None => Err("no rows_r2".into()),
        },
        Variant::Mmq => dev
            .launch_mmq_rdna(mmqf, a, b, o, m, n, k)
            .map(|_| ())
            .map_err(|e| e.to_string()),
        Variant::Fused | Variant::F32Act => Err("n/a".into()),
    }
}

fn fmt_cases() -> Vec<FormatCase> {
    use grim_backend_rocm::kernels::mmq_rdna::MmqFormat;
    fn mmq_launch(
        fmt: MmqFormat,
        dev: &RocmDevice,
        a: &grim_backend_rocm::RocmStorage,
        b: &grim_backend_rocm::RocmStorage,
        o: &grim_backend_rocm::RocmStorage,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        dev.launch_mmq_rdna(fmt, a, b, o, m, n, k)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
    vec![
        FormatCase {
            tag: "iq2xxs",
            block_elems: 256,
            block_bytes: 66,
            scale_offsets: &[0],
            launch: |d, a, b, o, m, n, k, v| match v {
                Variant::Plain => d.launch_dot4_iq2xxs_q81_gemv_for_ab(a, b, o, m, n, k).map(|_| ()).map_err(|e| e.to_string()),
                Variant::RowsR2 => d.launch_dot4_iq2xxs_q81_gemv_rows_r2_for_ab(a, b, o, m, n, k).map(|_| ()).map_err(|e| e.to_string()),
                Variant::Mmq => mmq_launch(MmqFormat::IQ2XXS, d, a, b, o, m, n, k),
                Variant::Fused | Variant::F32Act => Err("n/a".into()),
            },
        },
        FormatCase {
            tag: "iq2xs",
            block_elems: 256,
            block_bytes: 74,
            scale_offsets: &[0],
            launch: |d, a, b, o, m, n, k, v| match v {
                Variant::Plain => d.launch_dot4_iq2xs_q81_gemv_for_ab(a, b, o, m, n, k).map(|_| ()).map_err(|e| e.to_string()),
                Variant::RowsR2 => d.launch_dot4_iq2xs_q81_gemv_rows_r2_for_ab(a, b, o, m, n, k).map(|_| ()).map_err(|e| e.to_string()),
                Variant::Mmq => mmq_launch(MmqFormat::IQ2XS, d, a, b, o, m, n, k),
                Variant::Fused | Variant::F32Act => Err("n/a".into()),
            },
        },
        FormatCase {
            tag: "iq2s",
            block_elems: 256,
            block_bytes: 82,
            scale_offsets: &[0],
            launch: |d, a, b, o, m, n, k, v| match v {
                Variant::Plain => d.launch_dot4_iq2s_q81_gemv_for_ab(a, b, o, m, n, k).map(|_| ()).map_err(|e| e.to_string()),
                // No rows_r2 for IQ2_S: measured 0.93-0.96x, reverted.
                Variant::RowsR2 => Err("no rows_r2 for iq2s".into()),
                Variant::Mmq => mmq_launch(MmqFormat::IQ2S, d, a, b, o, m, n, k),
                Variant::Fused | Variant::F32Act => Err("n/a".into()),
            },
        },
        FormatCase {
            tag: "iq1s",
            block_elems: 256,
            block_bytes: 50,
            scale_offsets: &[0],
            launch: |d, a, b, o, m, n, k, v| match v {
                Variant::Plain => d.launch_dot4_iq1s_q81_gemv_for_ab(a, b, o, m, n, k).map(|_| ()).map_err(|e| e.to_string()),
                Variant::RowsR2 => d.launch_dot4_iq1s_q81_gemv_rows_r2_for_ab(a, b, o, m, n, k).map(|_| ()).map_err(|e| e.to_string()),
                Variant::Mmq => mmq_launch(MmqFormat::IQ1S, d, a, b, o, m, n, k),
                Variant::Fused => d.launch_fused_dequant_gemm_iq1s(a, b, o, m, n, k).map(|_| ()).map_err(|e| e.to_string()),
                Variant::F32Act => Err("n/a".into()),
            },
        },
        FormatCase {
            tag: "iq1m",
            block_elems: 256,
            block_bytes: 56,
            scale_offsets: &[48],
            launch: |d, a, b, o, m, n, k, v| match v {
                Variant::Plain => d.launch_dot4_iq1m_q81_gemv_for_ab(a, b, o, m, n, k).map(|_| ()).map_err(|e| e.to_string()),
                Variant::RowsR2 => d.launch_dot4_iq1m_q81_gemv_rows_r2_for_ab(a, b, o, m, n, k).map(|_| ()).map_err(|e| e.to_string()),
                Variant::Mmq => mmq_launch(MmqFormat::IQ1M, d, a, b, o, m, n, k),
                Variant::Fused => d.launch_fused_dequant_gemm_iq1m(a, b, o, m, n, k).map(|_| ()).map_err(|e| e.to_string()),
                Variant::F32Act => Err("n/a".into()),
            },
        },
        FormatCase {
            tag: "q2k",
            block_elems: 256, block_bytes: 84, scale_offsets: &[80, 82],
            launch: |d,a,b,o,m,n,k,v| dispatch(d, MmqFormat::Q2K, RocmDevice::launch_dot4_q2k_q81_gemv_for_ab, Some(RocmDevice::launch_dot4_q2k_q81_gemv_rows_r2_for_ab), a,b,o,m,n,k,v),
        },
        FormatCase {
            tag: "q4k",
            block_elems: 256, block_bytes: 144, scale_offsets: &[0, 2],
            launch: |d,a,b,o,m,n,k,v| dispatch(d, MmqFormat::Q4K, RocmDevice::launch_dot4_q4k_q81_gemv_for_ab, Some(RocmDevice::launch_dot4_q4k_q81_gemv_rows_r2_for_ab), a,b,o,m,n,k,v),
        },
        FormatCase {
            tag: "q5k",
            block_elems: 256, block_bytes: 176, scale_offsets: &[0, 2],
            launch: |d,a,b,o,m,n,k,v| dispatch(d, MmqFormat::Q5K, RocmDevice::launch_dot4_q5k_q81_gemv_for_ab, Some(RocmDevice::launch_dot4_q5k_q81_gemv_rows_r2_for_ab), a,b,o,m,n,k,v),
        },
        FormatCase {
            tag: "q6k",
            block_elems: 256, block_bytes: 210, scale_offsets: &[208],
            launch: |d,a,b,o,m,n,k,v| dispatch(d, MmqFormat::Q6K, RocmDevice::launch_dot4_q6k_q81_gemv_for_ab, Some(RocmDevice::launch_dot4_q6k_q81_gemv_rows_r2_for_ab), a,b,o,m,n,k,v),
        },
        FormatCase {
            tag: "iq4nl",
            block_elems: 32, block_bytes: 18, scale_offsets: &[0],
            launch: |d,a,b,o,m,n,k,v| dispatch(d, MmqFormat::IQ4NL, RocmDevice::launch_dot4_iq4nl_q81_gemv_for_ab, Some(RocmDevice::launch_dot4_iq4nl_q81_gemv_rows_r2_for_ab), a,b,o,m,n,k,v),
        },
        FormatCase {
            tag: "iq4xs",
            block_elems: 256, block_bytes: 136, scale_offsets: &[0],
            launch: |d,a,b,o,m,n,k,v| dispatch(d, MmqFormat::IQ4XS, RocmDevice::launch_dot4_iq4xs_q81_gemv_for_ab, Some(RocmDevice::launch_dot4_iq4xs_q81_gemv_rows2_for_ab), a,b,o,m,n,k,v),
        },
        FormatCase {
            tag: "iq3s",
            block_elems: 256, block_bytes: 110, scale_offsets: &[0],
            launch: |d,a,b,o,m,n,k,v| dispatch(d, MmqFormat::IQ3S, RocmDevice::launch_dot4_iq3s_q81_gemv_for_ab, Some(RocmDevice::launch_dot4_iq3s_q81_gemv_rows_r2_for_ab), a,b,o,m,n,k,v),
        },
        FormatCase {
            tag: "iq3xxs",
            block_elems: 256, block_bytes: 98, scale_offsets: &[0],
            launch: |d,a,b,o,m,n,k,v| dispatch(d, MmqFormat::IQ3XXS, RocmDevice::launch_dot4_iq3xxs_q81_gemv_for_ab, Some(RocmDevice::launch_dot4_iq3xxs_q81_gemv_rows_r2_for_ab), a,b,o,m,n,k,v),
        },
        FormatCase {
            tag: "pq2_0",
            block_elems: 128, block_bytes: 34, scale_offsets: &[0],
            launch: |d,a,b,o,m,n,k,v| match v {
                Variant::Plain => d.launch_dot4_pq2_0_q80_gemv(a,b,o,m,n,k).map(|_| ()).map_err(|e| e.to_string()),
                Variant::F32Act => d.launch_dot4_pq2_0_f32act_gemv(a,b,o,m,n,k).map(|_| ()).map_err(|e| e.to_string()),
                Variant::Mmq => d.launch_mmq_rdna(MmqFormat::Pq2_0, a,b,o,m,n,k).map(|_| ()).map_err(|e| e.to_string()),
                _ => Err("n/a".into()),
            },
        },
        FormatCase {
            tag: "q3k",
            block_elems: 256,
            block_bytes: 110,
            scale_offsets: &[108],
            launch: |d, a, b, o, m, n, k, v| match v {
                Variant::Plain => d.launch_dot4_q3k_q81_gemv(a, b, o, m, n, k).map(|_| ()).map_err(|e| e.to_string()),
                // The Q3_K master picks rows_r2_vec itself at m == 2; it has no
                // multi-row variant beyond that, so only M=2 is comparable.
                Variant::RowsR2 if m == 2 => d.launch_dot4_q3k_q81_gemv(a, b, o, 2, n, k).map(|_| ()).map_err(|e| e.to_string()),
                Variant::RowsR2 => Err("no rows_r2 beyond M=2".into()),
                Variant::Mmq => mmq_launch(MmqFormat::Q3K, d, a, b, o, m, n, k),
                Variant::Fused | Variant::F32Act => Err("n/a".into()),
            },
        },
    ]
}

fn pack_synth(case: &FormatCase, n: usize, k: usize, rng: &mut Lcg) -> Vec<u8> {
    let blocks = k / case.block_elems;
    let row_bytes = blocks * case.block_bytes;
    let mut out = vec![0u8; n * row_bytes];
    for row in 0..n {
        for blk in 0..blocks {
            let off = row * row_bytes + blk * case.block_bytes;
            for b in &mut out[off..off + case.block_bytes] {
                *b = rng.next_u8();
            }
            // small finite fp16 scales (2^-6) at the header offsets
            for &so in case.scale_offsets {
                out[off + so..off + so + 2].copy_from_slice(&0x2400u16.to_le_bytes());
            }
        }
    }
    out
}

#[test]
fn autotune_gemv_variants() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let n = 4096usize;
    let k = 4096usize;
    let mut rng = Lcg(0xA57);
    let mut entries: Vec<(GemvKey, GemvVariant, f64)> = Vec::new();
    let arch = dev.gcn_arch().to_string();

    for case in fmt_cases() {
        let packed = pack_synth(&case, n, k, &mut rng);
        let b_st = MemoryOps::from_cpu_bytes(
            &dev,
            &packed,
            &Shape::new(vec![n, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )
        .map_err(|e| format!("{} weight h2d: {e}", case.tag))?;
        let b_r = as_rocm(b_st.as_ref()).unwrap();
        for m in [1usize, 2, 4, 8, 16, 32, 64] {
            let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
            let a_st = MemoryOps::from_cpu_bytes(
                &dev,
                unsafe { std::slice::from_raw_parts(a.as_ptr() as *const u8, a.len() * 4) },
                &Shape::new(vec![m, k]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )
            .map_err(|e| format!("act h2d: {e}"))?;
            let a_r = as_rocm(a_st.as_ref()).unwrap();
            let q81_len = m * (k / 32) * 36;
            let q81_st = MemoryOps::from_cpu_bytes(
                &dev,
                &vec![0u8; q81_len],
                &Shape::new(vec![q81_len]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )
            .map_err(|e| format!("q81: {e}"))?;
            dev.launch_quantize_q8_1(a_r, as_rocm(q81_st.as_ref()).unwrap(), m, k)
                .map_err(|e| format!("quantize: {e}"))?;
            dev.synchronize();
            let q_r = as_rocm(q81_st.as_ref()).unwrap();
            let out_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m, n]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )
            .map_err(|e| format!("out: {e}"))?;
            let o_r = as_rocm(out_st.as_ref()).unwrap();

            let mut best = (Variant::Plain, f64::INFINITY);
            for v in [Variant::Plain, Variant::RowsR2, Variant::Mmq, Variant::Fused, Variant::F32Act] {
                let launch = || {
                    (case.launch)(&dev, q_r, b_r, o_r, m, n, k, v)
                };
                // Occupancy context for the row (strata-style capacity rule):
                // a variant that leaves most CUs idle is a different regime.
                let (grid, thr) = match v {
                    Variant::Plain | Variant::Fused => {
                        (((n as u32).div_ceil(4), m as u32), 32u32)
                    }
                    Variant::RowsR2 => {
                        (((n as u32).div_ceil(4), (m as u32).div_ceil(2)), 32u32)
                    }
                    Variant::F32Act => {
                        (((n as u32).div_ceil(4), m as u32), 32u32)
                    }
                    Variant::Mmq => {
                        if m >= 256 && n >= 128 {
                            (((n as u32).div_ceil(128), (m as u32).div_ceil(128)), 256u32)
                        } else if n >= 128 {
                            (((n as u32).div_ceil(128), (m as u32).div_ceil(64)), 256u32)
                        } else {
                            (((n as u32).div_ceil(64), (m as u32).div_ceil(64)), 128u32)
                        }
                    }
                };
                let (waves, fill) = occupancy(&dev, grid, thr);
                let _ = waves;
                if let Err(e) = launch() {
                    println!("[autotune] {:<6} m={m:<3} {v:?}: skip ({e})", case.tag);
                    continue;
                }
                dev.synchronize();
                let ms = time_median_ms(&dev, || launch().expect("variant"));
                println!(
                    "[autotune] {:<6} m={m:<3} {v:?}: {ms:.4} ms (occupancy {fill:.1}x CU)",
                    case.tag
                );
                if ms < best.1 {
                    best = (v, ms);
                }
            }
            if best.1.is_finite() {
                let plain_ms = {
                    // plain baseline for the speedup figure
                    let launch = || (case.launch)(&dev, q_r, b_r, o_r, m, n, k, Variant::Plain);
                    if launch().is_ok() {
                        dev.synchronize();
                        time_median_ms(&dev, || launch().expect("plain"))
                    } else {
                        best.1
                    }
                };
                let variant = match best.0 {
                    Variant::Plain => GemvVariant::Plain,
                    Variant::RowsR2 => GemvVariant::RowsR2,
                    Variant::Mmq => GemvVariant::Mmq,
                    // The fused path is the production default: nothing to record.
                    Variant::Fused => continue,
                    // The f32-act GEMV is a runtime env switch, not a book variant.
                    Variant::F32Act => GemvVariant::Plain,
                };
                let speedup = plain_ms / best.1;
                // 5% noise floor: below it the variants are a tie and the
                // default heuristic stays.
                if speedup >= 1.05 && variant != GemvVariant::Plain {
                    entries.push((GemvKey::new(case.tag, &arch, m as u32, n), variant, speedup));
                }
            }
        }
    }

    let table = GemvTable::from_entries(&arch, entries.clone());
    for (key, variant, speedup) in &entries {
        println!(
            "[autotune] winner {:<6} m={:<3} {:?} ({speedup:.2}x vs plain)",
            key.quant, key.tokens, variant
        );
    }
    if let Ok(path) = std::env::var("GRIM_ASTRUM_GEMV_TABLE_OUT") {
        table.save_json(&path).map_err(|e| format!("save table: {e}"))?;
        println!("[autotune] table written to {path}");
    } else {
        println!("[autotune] GRIM_ASTRUM_GEMV_TABLE_OUT unset: table not persisted");
    }
    Ok(())
}

/// Opt-in M_cut sweep (plan §2.3) for EVERY engine format: times the engine
/// GEMV against MMQ per M and records the crossover through `record_m_cut`.
/// Run with `GRIM_AUTOTUNE_MCUT=1`; set HOME to a scratch dir to inspect the
/// table without touching the real cache.
#[test]
fn autotune_m_cut() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    if std::env::var("GRIM_AUTOTUNE_MCUT").as_deref() != Ok("1") {
        eprintln!("SKIP: GRIM_AUTOTUNE_MCUT != 1");
        return Ok(());
    }
    let (n, k) = (4096usize, 4096usize);
    let mut rng = Lcg(0x4C07);
    let dummy: fn(
        &RocmDevice,
        &grim_backend_rocm::RocmStorage,
        &grim_backend_rocm::RocmStorage,
        &grim_backend_rocm::RocmStorage,
        usize,
        usize,
        usize,
        Variant,
    ) -> Result<(), String> = |_, _, _, _, _, _, _, _| Err("n/a".into());
    for fmt in MmqFormat::ALL {
        // Same synthetic packing as the variant harness; the values only feed
        // timing, and correctness of these bytes is covered by the oracle.
        let case = FormatCase {
            tag: fmt.tag(),
            block_elems: fmt.block_elems(),
            block_bytes: fmt.block_bytes(),
            scale_offsets: if fmt == MmqFormat::IQ1M { &[48] } else { &[0] },
            launch: dummy,
        };
        let packed = pack_synth(&case, n, k, &mut rng);
        let b_st = MemoryOps::from_cpu_bytes(
            &dev,
            &packed,
            &Shape::new(vec![n, k]),
            DType {
                arith: ArithType::F32,
                storage: fmt.storage(),
            },
        )
        .map_err(|e| format!("{} weight h2d: {e}", fmt.tag()))?;
        let b_r = as_rocm(b_st.as_ref()).unwrap();
        let mut crossover = None;
        let mut prev_gemv = f64::INFINITY;
        for m in [2usize, 4, 8, 16] {
            let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
            let a_st = MemoryOps::from_cpu_bytes(
                &dev,
                unsafe { std::slice::from_raw_parts(a.as_ptr() as *const u8, a.len() * 4) },
                &Shape::new(vec![m, k]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )
            .map_err(|e| format!("act: {e}"))?;
            let a_r = as_rocm(a_st.as_ref()).unwrap();
            let q81_len = m * (k / 32) * 36;
            let q81_st = MemoryOps::from_cpu_bytes(
                &dev,
                &vec![0u8; q81_len],
                &Shape::new(vec![q81_len]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )
            .map_err(|e| format!("q81: {e}"))?;
            let q_r = as_rocm(q81_st.as_ref()).unwrap();
            let out_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m, n]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )
            .map_err(|e| format!("out: {e}"))?;
            let o_r = as_rocm(out_st.as_ref()).unwrap();
            dev.launch_quantize_q8_1(a_r, q_r, m, k)
                .map_err(|e| format!("quantize: {e}"))?;
            dev.synchronize();
            if dev.launch_gemv_rdna(fmt, q_r, b_r, o_r, m, n, k).is_err()
                || dev.launch_mmq_rdna(fmt, q_r, b_r, o_r, m, n, k).is_err()
            {
                continue;
            }
            dev.synchronize();
            let gemv_ms = time_median_ms(&dev, || {
                dev.launch_gemv_rdna(fmt, q_r, b_r, o_r, m, n, k).expect("gemv");
            });
            let mmq_ms = time_median_ms(&dev, || {
                dev.launch_mmq_rdna(fmt, q_r, b_r, o_r, m, n, k).expect("mmq");
            });
            println!("[mcut] {:<7} m={m:<3}: gemv {gemv_ms:>8.4} ms | mmq {mmq_ms:>8.4} ms", fmt.tag());
            if crossover.is_none() && mmq_ms < gemv_ms && prev_gemv.is_finite() {
                crossover = Some(m - 1);
            }
            prev_gemv = gemv_ms;
        }
        if let Some(m_cut) = crossover {
            grim_backend_rocm::kernels::mmq_rdna::record_m_cut(dev.gpu_target_str(), fmt, n, k, m_cut)
                .map_err(|e| format!("record_m_cut: {e}"))?;
            println!("[mcut] {:<7} recorded M_cut={m_cut}", fmt.tag());
        }
    }
    Ok(())
}
