//! Shared measurement discipline for autotune sweeps.
//!
//! Wall clock around `synchronize` is host-starved for the 6-100 us kernels this
//! backend tunes: the measured interval includes the host's enqueue gaps. These
//! helpers measure with HIP events around a BATCH of launches instead - once
//! the queue is deeper than the GPU's drain time, the event interval is device
//! time - and decide with a stability rule plus a tie band instead of a single
//! median.
//!
//! The p90/p50 stability rule and nearest-rank percentiles follow the reference
//! benchmark discipline used elsewhere in this backend: keep sampling until the
//! spread is small, and never treat an unstable comparison as a result.

use grim_tensor::error::{Error, Result};

use crate::device::roc_device::RocmDevice;
use crate::device::handles::{
    hipEventCreate, hipEventDestroy, hipEventElapsedTime, hipEventRecord, hipEventSynchronize,
    hipSuccess,
};

use std::ptr::null_mut;

/// Nearest-rank percentile of an ASCENDING slice: index `ceil(p/100 * n) - 1`
/// (no interpolation).
pub fn nearest_rank(sorted: &[f64], p: u32) -> f64 {
    assert!(!sorted.is_empty());
    let idx = ((sorted.len() as u64 * p as u64).div_ceil(100) as usize).saturating_sub(1);
    sorted[idx.min(sorted.len() - 1)]
}

/// Interleaved timing statistics for one arm.
#[derive(Debug, Clone, Copy)]
pub struct ArmStats {
    pub p50_ms: f64,
    pub p90_ms: f64,
    /// `(p90 - p50) / p50` in parts per million.
    pub spread_ppm: u64,
}

impl ArmStats {
    /// Statistics over the per-sample durations (ms).
    pub fn from_samples(mut samples: Vec<f64>) -> Self {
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

/// Stop rule, noise policy and adoption policy for [`time_interleaved`].
#[derive(Debug, Clone, Copy)]
pub struct AbConfig {
    pub min_rounds: u32,
    pub max_rounds: u32,
    /// Accept the run when every arm's p90-to-p50 spread is at most this.
    pub stable_ppm: u64,
    /// Relative margin a winner must clear before it is adopted; results inside
    /// the band are ties and keep the default.
    pub tie_band: f64,
    /// Minimum duration of one sample; launches are batched up to it.
    pub target_sample_ms: f64,
}

impl Default for AbConfig {
    fn default() -> Self {
        Self {
            min_rounds: 9,
            max_rounds: 31,
            stable_ppm: 100_000,
            tie_band: 0.02,
            target_sample_ms: 0.2,
        }
    }
}

/// One interleaved comparison.
#[derive(Debug, Clone)]
pub struct AbOutcome {
    pub stats: Vec<ArmStats>,
    /// False when the spread never fell under the threshold by `max_rounds`.
    pub stable: bool,
    pub rounds: u32,
    /// Fastest arm by p50, and the next one.
    pub winner: usize,
    pub runner_up: usize,
    /// `runner_up.p50 / winner.p50` (the winner's speedup over second place).
    pub ratio: f64,
}

impl AbOutcome {
    /// The arm to adopt: only a STABLE comparison whose winner clears the tie
    /// band. `None` keeps the default.
    pub fn adopt(&self, cfg: &AbConfig) -> Option<usize> {
        (self.stable && self.ratio >= 1.0 + cfg.tie_band).then_some(self.winner)
    }
}

/// Device time of `reps` launches of `f`, measured with HIP events around the
/// whole batch (ms per launch).
///
/// Batching is what makes the event interval device time: the host enqueues all
/// reps while the GPU is still draining the first ones, so the interval is not
/// host-starved. A single-launch measurement would need an artificial GPU
/// backlog; a batch gets the same effect from real work.
pub fn time_batched_ms(dev: &RocmDevice, reps: usize, mut f: impl FnMut()) -> Result<f64> {
    assert!(reps > 0);
    let stream = dev.active_stream();
    let mut start: *mut std::ffi::c_void = null_mut();
    let mut stop: *mut std::ffi::c_void = null_mut();
    unsafe {
        if hipEventCreate(&mut start) != hipSuccess || hipEventCreate(&mut stop) != hipSuccess {
            let _ = hipEventDestroy(start);
            return Err(Error::Backend("bench: event creation failed".into()));
        }
        let _ = hipEventRecord(start, stream);
    }
    for _ in 0..reps {
        f();
    }
    let mut ms: f32 = 0.0;
    let status = unsafe {
        let rec = hipEventRecord(stop, stream);
        let sync = hipEventSynchronize(stop);
        if rec == hipSuccess && sync == hipSuccess {
            hipEventElapsedTime(&mut ms, start, stop)
        } else {
            -1
        }
    };
    unsafe {
        let _ = hipEventDestroy(start);
        let _ = hipEventDestroy(stop);
    }
    if status != hipSuccess || ms <= 0.0 {
        return Err(Error::Backend("bench: event timing failed".into()));
    }
    Ok(ms as f64 / reps as f64)
}

/// Round-robin interleaved timing with a p90/p50 stability stop rule.
///
/// Every round runs each arm once in a rotated order, so slow drift (clocks,
/// other tenants) hits all arms equally instead of whichever arm happened to
/// run later. One sample is `launches_per_sample` launches, sized from one
/// calibration launch per arm so a sample lasts at least
/// `cfg.target_sample_ms`.
pub fn time_interleaved(
    dev: &RocmDevice,
    arms: &mut [(&str, Box<dyn FnMut() + '_>)],
    cfg: &AbConfig,
) -> Result<AbOutcome> {
    assert!(!arms.is_empty());
    let mut launches_per_sample = 1usize;
    for (_, f) in arms.iter_mut() {
        let one_ms = time_batched_ms(dev, 1, &mut *f)?;
        let need = (cfg.target_sample_ms / one_ms.max(1e-6)).ceil() as usize;
        launches_per_sample = launches_per_sample.max(need.clamp(1, 4096));
    }
    let mut samples: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
    let mut rounds = 0u32;
    let mut stable = false;
    while rounds < cfg.max_rounds {
        for step in 0..arms.len() {
            let idx = (step + rounds as usize) % arms.len();
            let (_, f) = &mut arms[idx];
            samples[idx].push(time_batched_ms(dev, launches_per_sample, &mut **f)?);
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
    Ok(AbOutcome {
        stats,
        stable,
        rounds,
        winner,
        runner_up,
        ratio,
    })
}

/// Poison `out`, run `launch` once, and return the F32 output - requiring it
/// to be finite.
///
/// A candidate that merely launches must not win: the NaN poison (0xffffffff)
/// means an unwritten buffer or a garbage computation is rejected here, and a
/// previous winner's values can never be mistaken for this candidate's.
pub fn preflight_f32(
    dev: &RocmDevice,
    out: &crate::memory::storage::RocmStorage,
    launch: impl FnOnce() -> Result<()>,
) -> Result<Vec<f32>> {
    if out.dtype.arith != grim_tensor::ArithType::F32 {
        return Err(Error::Backend(format!(
            "bench::preflight_f32: output must be F32, got {:?}",
            out.dtype
        )));
    }
    let ptr = out
        .device_ptr
        .ok_or_else(|| Error::Backend("bench::preflight_f32: no device ptr".into()))?;
    let _dev_guard = crate::device::util::DeviceGuard::set(dev.ordinal as i32);
    // 0xffffffff is a NaN in f32 (and in f16).
    let status = unsafe { crate::device::handles::hipMemset(ptr as *mut std::ffi::c_void, 0xff, out.bytes) };
    if status != hipSuccess {
        return Err(Error::Backend("bench::preflight_f32: poison failed".into()));
    }
    launch()?;
    dev.synchronize();
    let raw = out.copy_to_host()?;
    let values: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if let Some(bad) = values.iter().position(|v| !v.is_finite()) {
        return Err(Error::Backend(format!(
            "bench::preflight_f32: candidate produced non-finite output at index {bad} ({})",
            values[bad]
        )));
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank_matches_the_definition() {
        let v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        assert_eq!(nearest_rank(&v, 50), 5.0);
        assert_eq!(nearest_rank(&v, 90), 9.0);
        assert_eq!(nearest_rank(&v, 100), 10.0);
        assert_eq!(nearest_rank(&[7.0], 90), 7.0);
    }

    #[test]
    fn arm_stats_spread_is_p90_over_p50() {
        // 9 samples: p90 is the max, p50 the upper median.
        let s = ArmStats::from_samples(vec![10.0, 10.0, 10.0, 10.0, 10.0, 11.0, 11.0, 11.0, 12.0]);
        assert_eq!(s.p50_ms, 10.0);
        assert_eq!(s.p90_ms, 12.0);
        assert_eq!(s.spread_ppm, 200_000);
    }

    #[test]
    fn adopt_requires_stability_and_the_tie_band() {
        let cfg = AbConfig::default();
        let mut o = AbOutcome {
            stats: vec![],
            stable: true,
            rounds: 9,
            winner: 0,
            runner_up: 1,
            ratio: 1.01,
        };
        // 1% win is inside the 2% tie band: keep the default.
        assert_eq!(o.adopt(&cfg), None);
        o.ratio = 1.03;
        assert_eq!(o.adopt(&cfg), Some(0));
        // An unstable run is never adopted regardless of margin.
        o.stable = false;
        assert_eq!(o.adopt(&cfg), None);
    }
}
