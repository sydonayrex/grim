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

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::as_rocm;
use grim_backend_rocm::device::compute::gemv_dispatch_table::{GemvKey, GemvTable, GemvVariant};
use grim_backend_rocm::device::occupancy::{
    HwOccupancyModel, KernelResources, Residency, residency,
};
use grim_backend_rocm::kernels::mmq_rdna::{MmqFormat, mmq_entry};
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

/// Comma-separated env list, or `None` when unset/empty.
fn env_list(var: &str) -> Option<Vec<String>> {
    let list: Vec<String> = std::env::var(var)
        .ok()?
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    (!list.is_empty()).then_some(list)
}

/// True when `tag` passes an optional format filter
/// (`GRIM_AUTOTUNE_FORMATS=q4k,iq1s`). One hipRTC compile per kernel entry is
/// expensive, so a run should target only the kernels under test.
fn format_selected(tag: &str, only: Option<&Vec<String>>) -> bool {
    only.is_none_or(|only| only.iter().any(|t| t == tag))
}

/// M values to sweep: `GRIM_AUTOTUNE_M=1,2,8`, else the full decode window.
fn m_values() -> Vec<usize> {
    env_list("GRIM_AUTOTUNE_M")
        .map(|v| v.iter().filter_map(|s| s.parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 2, 4, 8, 16, 32, 64])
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

/// Nearest-rank percentile of an ASCENDING slice: index `ceil(p/100 * n) - 1`
/// (nearest-rank, no interpolation).
fn nearest_rank(sorted: &[f64], p: u32) -> f64 {
    assert!(!sorted.is_empty());
    let idx = ((sorted.len() as u64 * p as u64).div_ceil(100) as usize).saturating_sub(1);
    sorted[idx.min(sorted.len() - 1)]
}

/// Interleaved timing statistics for one arm.
#[derive(Debug, Clone, Copy)]
struct ArmStats {
    p50_ms: f64,
    p90_ms: f64,
    /// `(p90 - p50) / p50` in parts per million: the stability metric.
    spread_ppm: u64,
}

impl ArmStats {
    fn from_samples(mut samples: Vec<f64>) -> Self {
        assert!(!samples.is_empty());
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50_ms = nearest_rank(&samples, 50);
        let p90_ms = nearest_rank(&samples, 90);
        let spread_ppm =
            (((p90_ms - p50_ms).max(0.0) / p50_ms.max(f64::MIN_POSITIVE)) * 1e6) as u64;
        Self {
            p50_ms,
            p90_ms,
            spread_ppm,
        }
    }
}

/// Stop rule and noise policy for [`time_interleaved`].
struct AbConfig {
    min_rounds: u32,
    max_rounds: u32,
    /// Accept the run when every arm's p90-to-p50 spread is at most this.
    stable_ppm: u64,
    /// Minimum duration of one sample; launches are batched up to it.
    target_sample_ms: f64,
}

impl Default for AbConfig {
    fn default() -> Self {
        Self {
            min_rounds: 9,
            max_rounds: 31,
            stable_ppm: 100_000,
            target_sample_ms: 0.2,
        }
    }
}

/// One interleaved comparison.
struct AbOutcome {
    stats: Vec<ArmStats>,
    /// False when the spread never fell under the threshold by `max_rounds`.
    stable: bool,
    rounds: u32,
    /// Fastest arm by p50, and the next one.
    winner: usize,
    runner_up: usize,
    /// `runner_up.p50 / winner.p50` (the winner's speedup over second place).
    ratio: f64,
}

/// Round-robin interleaved timing with a p90/p50 stability stop rule.
///
/// Every round runs each arm once in a rotated order, so slow drift (clocks,
/// other tenants) hits all arms equally instead of whichever arm happened to
/// run later. One sample is `launches_per_sample` launches, sized from one
/// calibration launch per arm so a sample lasts at least
/// `cfg.target_sample_ms`: a ~50 us GEMV timed through a synchronized launch
/// is mostly launch/sync noise otherwise.
fn time_interleaved(
    dev: &RocmDevice,
    arms: &mut [(&str, Box<dyn FnMut() + '_>)],
    cfg: &AbConfig,
) -> AbOutcome {
    assert!(!arms.is_empty());
    let mut launches_per_sample = 1u32;
    for (_, f) in arms.iter_mut() {
        f();
        dev.synchronize();
        let t0 = std::time::Instant::now();
        f();
        dev.synchronize();
        let one_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let need = (cfg.target_sample_ms / one_ms.max(1e-6)).ceil() as u32;
        launches_per_sample = launches_per_sample.max(need.clamp(1, 4096));
    }
    let mut samples: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
    let mut rounds = 0u32;
    let mut stable = false;
    while rounds < cfg.max_rounds {
        for step in 0..arms.len() {
            let idx = (step + rounds as usize) % arms.len();
            let (_, f) = &mut arms[idx];
            let t0 = std::time::Instant::now();
            for _ in 0..launches_per_sample {
                f();
            }
            dev.synchronize();
            samples[idx].push(t0.elapsed().as_secs_f64() * 1000.0 / launches_per_sample as f64);
        }
        rounds += 1;
        if rounds >= cfg.min_rounds {
            let stats: Vec<ArmStats> = samples
                .iter()
                .map(|s| ArmStats::from_samples(s.clone()))
                .collect();
            if stats.iter().all(|s| s.spread_ppm <= cfg.stable_ppm) {
                stable = true;
                break;
            }
        }
    }
    let stats: Vec<ArmStats> = samples.into_iter().map(ArmStats::from_samples).collect();
    let mut order: Vec<usize> = (0..arms.len()).collect();
    order.sort_by(|&a, &b| stats[a].p50_ms.total_cmp(&stats[b].p50_ms));
    let winner = order[0];
    let runner_up = *order.get(1).unwrap_or(&order[0]);
    let ratio = stats[runner_up].p50_ms / stats[winner].p50_ms;
    AbOutcome {
        stats,
        stable,
        rounds,
        winner,
        runner_up,
        ratio,
    }
}

/// Waves a launch puts on the device and, when the arch has a calibrated
/// residency model and the runtime kernel attributes are known, the predicted
/// residency: fill, limiting resource and distance to the next occupancy
/// cliff.
///
/// `attributes` is `(VGPRs per thread, LDS bytes, max threads)` of the launched
/// kernel (`RocmDevice::kernel_resource_attributes`) - the values HIP's own
/// occupancy calculation uses.
fn occupancy(
    dev: &RocmDevice,
    grid: (u32, u32),
    block_threads: u32,
    r: Option<Residency>,
) -> String {
    let hw = dev.occupancy_hw();
    let total_waves = grid.0 * grid.1 * block_threads.div_ceil(hw.wave());
    let cus = hw.cu_count.unwrap_or(1).max(1);
    let mut report = format!(
        "{total_waves} waves ({:.1}/CU)",
        total_waves as f64 / cus as f64
    );
    let Some(r) = r else {
        return report;
    };
    report.push_str(&format!(
        "; residency {:.0}% {:?}-limited, next cliff in {:?} units",
        r.fill * 100.0,
        r.limiting,
        r.next_cliff_units
    ));
    report
}

/// Model residency for a launched kernel, when the arch has a model and the
/// runtime attributes are known.
fn model_residency(
    dev: &RocmDevice,
    block_threads: u32,
    attributes: Option<(u32, u32, u32)>,
) -> Option<Residency> {
    let (regs, lds, _) = attributes?;
    let model = HwOccupancyModel::for_arch(dev.gcn_arch())?;
    Some(residency(
        &model,
        &dev.occupancy_hw(),
        KernelResources {
            vgprs_per_thread: regs,
            lds_bytes: lds,
            threads: block_threads,
            barriers: 1,
        },
    ))
}

/// A format under test: tag, block geometry, and how to launch each variant.
struct FormatCase {
    tag: &'static str,
    block_elems: usize,
    block_bytes: usize,
    scale_offsets: &'static [usize],
    launch: fn(
        &RocmDevice,
        &grim_backend_rocm::RocmStorage,
        &grim_backend_rocm::RocmStorage,
        &grim_backend_rocm::RocmStorage,
        usize,
        usize,
        usize,
        Variant,
    ) -> Result<(), String>,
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

fn variant_name(v: Variant) -> &'static str {
    match v {
        Variant::Plain => "plain",
        Variant::RowsR2 => "rows_r2",
        Variant::Mmq => "mmq",
        Variant::Fused => "fused",
        Variant::F32Act => "f32act",
    }
}

/// Launch geometry for one variant's occupancy context.
///
/// The MMQ arm asks the production entry selector (`mmq_entry`) and reads the
/// tile back from its name, the same contract `launch_mmq_rdna` uses - the
/// harness cannot disagree with what the launcher does.
fn launch_geometry(
    v: Variant,
    m: usize,
    n: usize,
    mmq_fmt: Option<MmqFormat>,
    arch: &str,
) -> ((u32, u32), u32) {
    match v {
        Variant::Plain | Variant::Fused => (((n as u32).div_ceil(4), m as u32), 32u32),
        Variant::RowsR2 => (((n as u32).div_ceil(4), (m as u32).div_ceil(2)), 32u32),
        Variant::F32Act => (((n as u32).div_ceil(4), m as u32), 32u32),
        Variant::Mmq => {
            let entry = mmq_fmt
                .map(|f| mmq_entry(f, grim_backend_rocm::gcn_arch(arch), m, n))
                .unwrap_or_default();
            if entry.ends_with("_wmma_128x128") {
                (((n as u32).div_ceil(128), (m as u32).div_ceil(128)), 256u32)
            } else if entry.ends_with("_wmma_64x128") {
                (((n as u32).div_ceil(128), (m as u32).div_ceil(64)), 256u32)
            } else {
                (((n as u32).div_ceil(64), (m as u32).div_ceil(64)), 128u32)
            }
        }
    }
}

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
        Variant::Plain => plain(dev, a, b, o, m, n, k)
            .map(|_| ())
            .map_err(|e| e.to_string()),
        Variant::RowsR2 => match r2 {
            Some(f) => f(dev, a, b, o, m, n, k)
                .map(|_| ())
                .map_err(|e| e.to_string()),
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
                Variant::Plain => d
                    .launch_dot4_iq2xxs_q81_gemv_for_ab(a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
                Variant::RowsR2 => d
                    .launch_dot4_iq2xxs_q81_gemv_rows_r2_for_ab(a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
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
                Variant::Plain => d
                    .launch_dot4_iq2xs_q81_gemv_for_ab(a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
                Variant::RowsR2 => d
                    .launch_dot4_iq2xs_q81_gemv_rows_r2_for_ab(a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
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
                Variant::Plain => d
                    .launch_dot4_iq2s_q81_gemv_for_ab(a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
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
                Variant::Plain => d
                    .launch_dot4_iq1s_q81_gemv_for_ab(a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
                Variant::RowsR2 => d
                    .launch_dot4_iq1s_q81_gemv_rows_r2_for_ab(a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
                Variant::Mmq => mmq_launch(MmqFormat::IQ1S, d, a, b, o, m, n, k),
                Variant::Fused => d
                    .launch_fused_dequant_gemm_iq1s(a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
                Variant::F32Act => Err("n/a".into()),
            },
        },
        FormatCase {
            tag: "iq1m",
            block_elems: 256,
            block_bytes: 56,
            scale_offsets: &[48],
            launch: |d, a, b, o, m, n, k, v| match v {
                Variant::Plain => d
                    .launch_dot4_iq1m_q81_gemv_for_ab(a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
                Variant::RowsR2 => d
                    .launch_dot4_iq1m_q81_gemv_rows_r2_for_ab(a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
                Variant::Mmq => mmq_launch(MmqFormat::IQ1M, d, a, b, o, m, n, k),
                Variant::Fused => d
                    .launch_fused_dequant_gemm_iq1m(a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
                Variant::F32Act => Err("n/a".into()),
            },
        },
        FormatCase {
            tag: "q2k",
            block_elems: 256,
            block_bytes: 84,
            scale_offsets: &[80, 82],
            launch: |d, a, b, o, m, n, k, v| {
                dispatch(
                    d,
                    MmqFormat::Q2K,
                    RocmDevice::launch_dot4_q2k_q81_gemv_for_ab,
                    Some(RocmDevice::launch_dot4_q2k_q81_gemv_rows_r2_for_ab),
                    a,
                    b,
                    o,
                    m,
                    n,
                    k,
                    v,
                )
            },
        },
        FormatCase {
            tag: "q4k",
            block_elems: 256,
            block_bytes: 144,
            scale_offsets: &[0, 2],
            launch: |d, a, b, o, m, n, k, v| {
                dispatch(
                    d,
                    MmqFormat::Q4K,
                    RocmDevice::launch_dot4_q4k_q81_gemv_for_ab,
                    Some(RocmDevice::launch_dot4_q4k_q81_gemv_rows_r2_for_ab),
                    a,
                    b,
                    o,
                    m,
                    n,
                    k,
                    v,
                )
            },
        },
        FormatCase {
            tag: "q5k",
            block_elems: 256,
            block_bytes: 176,
            scale_offsets: &[0, 2],
            launch: |d, a, b, o, m, n, k, v| {
                dispatch(
                    d,
                    MmqFormat::Q5K,
                    RocmDevice::launch_dot4_q5k_q81_gemv_for_ab,
                    Some(RocmDevice::launch_dot4_q5k_q81_gemv_rows_r2_for_ab),
                    a,
                    b,
                    o,
                    m,
                    n,
                    k,
                    v,
                )
            },
        },
        FormatCase {
            tag: "q6k",
            block_elems: 256,
            block_bytes: 210,
            scale_offsets: &[208],
            launch: |d, a, b, o, m, n, k, v| {
                dispatch(
                    d,
                    MmqFormat::Q6K,
                    RocmDevice::launch_dot4_q6k_q81_gemv_for_ab,
                    Some(RocmDevice::launch_dot4_q6k_q81_gemv_rows_r2_for_ab),
                    a,
                    b,
                    o,
                    m,
                    n,
                    k,
                    v,
                )
            },
        },
        FormatCase {
            tag: "iq4nl",
            block_elems: 32,
            block_bytes: 18,
            scale_offsets: &[0],
            launch: |d, a, b, o, m, n, k, v| {
                dispatch(
                    d,
                    MmqFormat::IQ4NL,
                    RocmDevice::launch_dot4_iq4nl_q81_gemv_for_ab,
                    Some(RocmDevice::launch_dot4_iq4nl_q81_gemv_rows_r2_for_ab),
                    a,
                    b,
                    o,
                    m,
                    n,
                    k,
                    v,
                )
            },
        },
        FormatCase {
            tag: "iq4xs",
            block_elems: 256,
            block_bytes: 136,
            scale_offsets: &[0],
            launch: |d, a, b, o, m, n, k, v| {
                dispatch(
                    d,
                    MmqFormat::IQ4XS,
                    RocmDevice::launch_dot4_iq4xs_q81_gemv_for_ab,
                    Some(RocmDevice::launch_dot4_iq4xs_q81_gemv_rows2_for_ab),
                    a,
                    b,
                    o,
                    m,
                    n,
                    k,
                    v,
                )
            },
        },
        FormatCase {
            tag: "iq3s",
            block_elems: 256,
            block_bytes: 110,
            scale_offsets: &[0],
            launch: |d, a, b, o, m, n, k, v| {
                dispatch(
                    d,
                    MmqFormat::IQ3S,
                    RocmDevice::launch_dot4_iq3s_q81_gemv_for_ab,
                    Some(RocmDevice::launch_dot4_iq3s_q81_gemv_rows_r2_for_ab),
                    a,
                    b,
                    o,
                    m,
                    n,
                    k,
                    v,
                )
            },
        },
        FormatCase {
            tag: "iq3xxs",
            block_elems: 256,
            block_bytes: 98,
            scale_offsets: &[0],
            launch: |d, a, b, o, m, n, k, v| {
                dispatch(
                    d,
                    MmqFormat::IQ3XXS,
                    RocmDevice::launch_dot4_iq3xxs_q81_gemv_for_ab,
                    Some(RocmDevice::launch_dot4_iq3xxs_q81_gemv_rows_r2_for_ab),
                    a,
                    b,
                    o,
                    m,
                    n,
                    k,
                    v,
                )
            },
        },
        FormatCase {
            tag: "pq2_0",
            block_elems: 128,
            block_bytes: 34,
            scale_offsets: &[0],
            launch: |d, a, b, o, m, n, k, v| match v {
                Variant::Plain => d
                    .launch_dot4_pq2_0_q80_gemv(a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
                Variant::F32Act => d
                    .launch_dot4_pq2_0_f32act_gemv(a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
                Variant::Mmq => d
                    .launch_mmq_rdna(MmqFormat::Pq2_0, a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
                _ => Err("n/a".into()),
            },
        },
        FormatCase {
            tag: "q2_0",
            block_elems: 64,
            block_bytes: 18,
            scale_offsets: &[0],
            launch: |d, a, b, o, m, n, k, v| match v {
                Variant::Plain => d
                    .launch_dot4_q2_0_q80_gemv(a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
                Variant::Mmq => d
                    .launch_mmq_rdna(MmqFormat::Q2_0, a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
                _ => Err("n/a".into()),
            },
        },
        FormatCase {
            tag: "gsq_rco_3p5",
            block_elems: 64,
            block_bytes: 18,
            scale_offsets: &[0],
            launch: |d, a, b, o, m, n, k, v| match v {
                Variant::Plain => d
                    .launch_gemv_rdna(MmqFormat::GsqRco3p5, a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
                Variant::Mmq => d
                    .launch_mmq_rdna(MmqFormat::GsqRco3p5, a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
                _ => Err("n/a".into()),
            },
        },
        FormatCase {
            tag: "q3k",
            block_elems: 256,
            block_bytes: 110,
            scale_offsets: &[108],
            launch: |d, a, b, o, m, n, k, v| match v {
                Variant::Plain => d
                    .launch_dot4_q3k_q81_gemv(a, b, o, m, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
                // The Q3_K master picks rows_r2_vec itself at m == 2; it has no
                // multi-row variant beyond that, so only M=2 is comparable.
                Variant::RowsR2 if m == 2 => d
                    .launch_dot4_q3k_q81_gemv(a, b, o, 2, n, k)
                    .map(|_| ())
                    .map_err(|e| e.to_string()),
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
    // One hipRTC compile per kernel entry is expensive: a run should target
    // only the kernels under test (`GRIM_AUTOTUNE_FORMATS`, `GRIM_AUTOTUNE_M`).
    let only_formats = env_list("GRIM_AUTOTUNE_FORMATS");
    let m_values = m_values();

    for case in fmt_cases() {
        if !format_selected(case.tag, only_formats.as_ref()) {
            continue;
        }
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
        // Occupancy context for the MMQ arm: the production tile selector's
        // entry; its runtime attributes are read after the launch resolves it.
        let mmq_fmt = MmqFormat::ALL.iter().copied().find(|f| f.tag() == case.tag);
        for m in m_values.iter().copied() {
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

            // Validate each variant once; keep the ones that launch.
            let mut supported: Vec<Variant> = Vec::new();
            for v in [
                Variant::Plain,
                Variant::RowsR2,
                Variant::Mmq,
                Variant::Fused,
                Variant::F32Act,
            ] {
                if (case.launch)(&dev, q_r, b_r, o_r, m, n, k, v).is_ok() {
                    supported.push(v);
                } else {
                    println!("[autotune] {:<6} m={m:<3} {v:?}: skip", case.tag);
                }
            }
            dev.synchronize();
            if supported.is_empty() {
                continue;
            }
            // All supported arms in ONE interleaved run: the winner and the
            // runner-up come from the same samples.
            let launch_fn = case.launch;
            let dev_ref = &dev;
            let mut arms: Vec<(&str, Box<dyn FnMut() + '_>)> = supported
                .iter()
                .map(|&v| {
                    // `move` so `v` outlives the map call; `dev_ref` keeps the
                    // device borrowed instead of moved.
                    let launch =
                        move || launch_fn(dev_ref, q_r, b_r, o_r, m, n, k, v).expect("variant");
                    (variant_name(v), Box::new(launch) as Box<dyn FnMut() + '_>)
                })
                .collect();
            let outcome = time_interleaved(&dev, &mut arms, &AbConfig::default());
            let mut winner_residency: Option<Residency> = None;
            for (i, v) in supported.iter().enumerate() {
                let s = outcome.stats[i];
                let (grid, thr) = launch_geometry(*v, m, n, mmq_fmt, &arch);
                let attributes = match (*v, mmq_fmt) {
                    (Variant::Mmq, Some(f)) => {
                        let entry = mmq_entry(f, grim_backend_rocm::gcn_arch(dev.gcn_arch()), m, n);
                        dev.kernel_resource_attributes(&entry)
                    }
                    _ => None,
                };
                let r = model_residency(&dev, thr, attributes);
                if i == outcome.winner {
                    winner_residency = r;
                }
                let occ = occupancy(&dev, grid, thr, r);
                println!(
                    "[autotune] {:<6} m={m:<3} {v:?}: {:.4} ms (p90 {:.4}, spread {} ppm, occupancy {occ})",
                    case.tag, s.p50_ms, s.p90_ms, s.spread_ppm
                );
            }
            println!(
                "[autotune] {:<6} m={m:<3}: winner {:?} over {:?} by {:.2}x (stable={})",
                case.tag,
                supported[outcome.winner],
                supported[outcome.runner_up],
                outcome.ratio,
                outcome.stable
            );
            let variant = match supported[outcome.winner] {
                Variant::Plain => GemvVariant::Plain,
                Variant::RowsR2 => GemvVariant::RowsR2,
                Variant::Mmq => GemvVariant::Mmq,
                // The fused path is the production default: nothing to record.
                Variant::Fused => continue,
                // The f32-act GEMV is a runtime env switch, not a book variant.
                Variant::F32Act => GemvVariant::Plain,
            };
            let plain_idx = supported.iter().position(|&v| v == Variant::Plain);
            let speedup_vs_plain =
                plain_idx.map(|p| outcome.stats[p].p50_ms / outcome.stats[outcome.winner].p50_ms);
            // Record only a STABLE comparison where the winner beats the
            // runner-up, and Plain, by the 5% noise floor. An unstable run is
            // never a promotion.
            if outcome.stable
                && outcome.ratio >= 1.05
                && speedup_vs_plain.is_none_or(|s| s >= 1.05)
                && variant != GemvVariant::Plain
            {
                // Key the entry on the winner's occupancy class too, when the
                // model could classify it (only the MMQ arm has runtime
                // attributes).
                let mut key =
                    GemvKey::new(case.tag, &arch, m as u32, n).with_k_blocks(k, case.block_elems);
                if let Some(r) = winner_residency.as_ref() {
                    key = key.with_residency(r);
                }
                entries.push((key, variant, speedup_vs_plain.unwrap_or(outcome.ratio)));
            } else if !outcome.stable {
                println!(
                    "[autotune] {:<6} m={m:<3}: UNSTABLE after {} rounds, no entry",
                    case.tag, outcome.rounds
                );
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
        table
            .save_json(&path)
            .map_err(|e| format!("save table: {e}"))?;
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
        if !format_selected(
            fmt.tag(),
            env_list("GRIM_AUTOTUNE_FORMATS").as_ref(),
        ) {
            continue;
        }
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
            // Interleaved GEMV-vs-MMQ: the crossover needs a stable run in
            // which MMQ wins by the 5% noise floor, not one strict `<`.
            let mut arms: Vec<(&str, Box<dyn FnMut() + '_>)> = vec![
                (
                    "gemv",
                    Box::new(|| {
                        dev.launch_gemv_rdna(fmt, q_r, b_r, o_r, m, n, k)
                            .expect("gemv");
                    }),
                ),
                (
                    "mmq",
                    Box::new(|| {
                        dev.launch_mmq_rdna(fmt, q_r, b_r, o_r, m, n, k)
                            .expect("mmq");
                    }),
                ),
            ];
            let outcome = time_interleaved(&dev, &mut arms, &AbConfig::default());
            let (gemv_ms, mmq_ms) = (outcome.stats[0].p50_ms, outcome.stats[1].p50_ms);
            println!(
                "[mcut] {:<7} m={m:<3}: gemv {gemv_ms:>8.4} ms | mmq {mmq_ms:>8.4} ms (stable={}, spread {} / {} ppm)",
                fmt.tag(),
                outcome.stable,
                outcome.stats[0].spread_ppm,
                outcome.stats[1].spread_ppm
            );
            // `m - 1` keeps the historical crossover convention.
            if crossover.is_none()
                && outcome.stable
                && outcome.winner == 1
                && outcome.ratio >= 1.05
                && prev_gemv.is_finite()
            {
                crossover = Some(m - 1);
            }
            prev_gemv = gemv_ms;
        }
        if let Some(m_cut) = crossover {
            grim_backend_rocm::kernels::mmq_rdna::record_m_cut(
                dev.gpu_target_str(),
                fmt,
                n,
                k,
                m_cut,
            )
            .map_err(|e| format!("record_m_cut: {e}"))?;
            println!("[mcut] {:<7} recorded M_cut={m_cut}", fmt.tag());
        }
    }
    Ok(())
}
