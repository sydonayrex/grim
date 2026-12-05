//! Analytic AMDGPU residency model: how many waves a kernel can keep resident
//! per SIMD from its VGPR, LDS, thread and barrier footprint.
//!
//! The algorithms mirror a reference AMDGPU occupancy model (`_wave_limit` /
//! `_pressure_cliffs` in its generated occupancy tables, and the residency
//! evaluation in `loom/.../planning/occupancy.c`), but the hardware constants
//! are treated as HYPOTHESES: they are taken from that reference model here and must
//! reproduce HIP's own answer (`hipModuleOccupancyMaxActiveBlocksPerMultiprocessor`)
//! in the calibration test before anything keys a decision on them.
//!
//! No allocation is granule-rounded by accident: a wave that uses 97 VGPRs
//! allocates the 120-register granule, and that cliff is exactly the feedback
//! the MMQ tile choice was missing.

use crate::device::hardware_spec::HardwareSpec;

/// Per-processor hardware limits used by the residency calculation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HwOccupancyModel {
    /// VGPR pool per SIMD, in wave32 VGPR units.
    pub vgpr_pool_per_simd: u32,
    /// VGPR allocation granularity (a wave's VGPRs round up to this).
    pub vgpr_granule: u32,
    /// Hardware cap on resident waves per SIMD.
    pub max_waves_per_simd: u32,
    /// LDS bytes per processor (CU).
    pub lds_bytes_per_processor: u32,
    /// LDS allocation granularity.
    pub lds_granule: u32,
    /// Barrier slots per processor.
    pub max_barrier_workgroups: u32,
    /// SIMDs per processor.
    pub simd_per_processor: u32,
}

impl HwOccupancyModel {
    /// RDNA4 (gfx1200/gfx1201), wave32.
    ///
    /// Provenance: the reference AMDGPU occupancy model's RDNA rows supply the pool sizes (1536
    /// VGPR/SIMD, 16 waves/SIMD, 4 SIMD, 128 KiB LDS, 1 KiB LDS granule, 32
    /// barriers). AMD's public RDNA4 documentation independently states 192 KB
    /// of VGPRs per SIMD (= 1536 wave32 units), a 16-wave/SIMD cap, and that
    /// SGPRs never limit occupancy. The LDS figure is confirmed by the device's
    /// measured occupancy curve (small-block residency caps at exactly
    /// `128 KiB / rounded LDS`). The VGPR granule is CALIBRATED: with the reference model's 24
    /// a 98-VGPR kernel predicts 12 workgroups per processor while HIP reports
    /// 14; the 8-register granule (98 -> 104, 1536/104 = 14) matches.
    ///
    /// The model is NOT exact everywhere: HIP's answer is non-monotone in the
    /// reported VGPR count (Q3_K 64x64: 84 VGPRs -> 14 blocks, IQ2_XS: 91 ->
    /// 16), so HIP accounts for a per-kernel resource the module API does not
    /// expose. The calibration test asserts feasibility and rank agreement
    /// only; exact occupancy decisions use HIP directly.
    pub const RDNA4: Self = Self {
        vgpr_pool_per_simd: 1536,
        vgpr_granule: 8,
        max_waves_per_simd: 16,
        lds_bytes_per_processor: 128 * 1024,
        lds_granule: 1024,
        max_barrier_workgroups: 32,
        simd_per_processor: 4,
    };

    /// The model for `arch`, or `None` when this architecture has no
    /// calibrated row yet. Callers keep their existing heuristics on `None`
    /// rather than running on invented constants.
    pub fn for_arch(arch: &str) -> Option<Self> {
        if arch.starts_with("gfx12") {
            Some(Self::RDNA4)
        } else {
            None
        }
    }
}

/// Cheap, capture-safe hardware snapshot for the residency model.
///
/// Every field is an `Option`: a failed query is recorded as absent instead of
/// being replaced by a plausible default, so a caller can tell "the runtime
/// said 64 KiB" from "the runtime did not answer".
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OccupancyHw {
    pub wavefront_size: Option<u32>,
    pub max_shared_mem_per_block: Option<u32>,
    pub max_threads_per_block: Option<u32>,
    pub cu_count: Option<u32>,
}

impl OccupancyHw {
    /// Build the snapshot from cheap device attributes only - no throughput
    /// benchmarking - so it is safe to construct before HIP graph capture.
    pub fn from_probe(ordinal: usize) -> Self {
        use crate::device::handles::{
            HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        };
        use crate::device::probe;
        Self {
            wavefront_size: Some(probe::wavefront_size(ordinal)),
            max_shared_mem_per_block: probe::try_device_attribute(
                ordinal,
                probe::HIP_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
            ),
            max_threads_per_block: probe::try_device_attribute(
                ordinal,
                HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            ),
            cu_count: probe::try_device_attribute(
                ordinal,
                HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            ),
        }
    }

    /// Wavefront size, defaulting to the RDNA value when unrecorded.
    pub fn wave(&self) -> u32 {
        self.wavefront_size.unwrap_or(32)
    }
}

impl From<&HardwareSpec> for OccupancyHw {
    fn from(spec: &HardwareSpec) -> Self {
        Self {
            wavefront_size: Some(spec.wavefront_size),
            max_shared_mem_per_block: Some(spec.max_shared_mem_per_block),
            max_threads_per_block: Some(spec.max_threads_per_block),
            cu_count: Some(spec.cu_count),
        }
    }
}

/// A kernel's resource footprint, in the units the model consumes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KernelResources {
    /// VGPRs per thread (from code-object metadata when available).
    pub vgprs_per_thread: u32,
    /// Static LDS bytes per workgroup.
    pub lds_bytes: u32,
    /// Threads per workgroup.
    pub threads: u32,
    /// Barrier slots the workgroup consumes (0 without a barrier).
    pub barriers: u32,
}

/// What limited residency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Limit {
    Vgpr,
    Lds,
    Threads,
    Barriers,
    /// The hardware's waves-per-SIMD cap, not a pool.
    Waves,
}

/// Residency of one workgroup shape on one processor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Residency {
    /// Resident waves per SIMD.
    pub waves_per_simd: u32,
    /// Resident workgroups per processor (CU).
    pub blocks_per_processor: u32,
    /// `waves_per_simd / max_waves_per_simd`, in `[0, 1]`.
    pub fill: f64,
    pub limiting: Limit,
    /// Additional allocation units of the limiting resource before occupancy
    /// drops one tier (VGPR units or LDS bytes). `None` when no drop is
    /// reachable or residency is already zero.
    pub next_cliff_units: Option<u32>,
}

/// Round `value` up to `multiple` (no-op for 0 or a <= 1 multiple).
pub fn round_up(value: u32, multiple: u32) -> u32 {
    if value == 0 || multiple <= 1 {
        return value;
    }
    value.div_ceil(multiple) * multiple
}

/// Waves per SIMD an allocation of `units` supports (`_wave_limit` in the reference model).
pub fn wave_limit(model: &HwOccupancyModel, units: u32) -> u32 {
    let rounded = round_up(units.max(1), model.vgpr_granule);
    (model.vgpr_pool_per_simd / rounded).min(model.max_waves_per_simd)
}

/// Units at which the wave limit drops below `waves` (the next occupancy
/// cliff), as an absolute rounded allocation.
fn next_cliff_units(pool: u32, granule: u32, waves: u32) -> Option<u32> {
    if waves == 0 || waves == 1 {
        return None;
    }
    let first_lower = pool / waves + 1;
    Some(round_up(first_lower.max(1), granule))
}

/// Residency of `res` on `hw` under `model`.
pub fn residency(model: &HwOccupancyModel, hw: &OccupancyHw, res: KernelResources) -> Residency {
    let wave = hw.wave();
    let waves_per_block = res.threads.max(1).div_ceil(wave).max(1);

    // VGPR: the register class allocates per WAVE; wave64 uses two wave32
    // units per thread register.
    let vgpr_units = res.vgprs_per_thread.saturating_mul(wave / 32).max(1);
    let vgpr_waves = wave_limit(model, vgpr_units);
    let vgpr_blocks = (vgpr_waves * model.simd_per_processor) / waves_per_block;

    // LDS: zero means "no static LDS" and cannot bind.
    let lds_rounded = round_up(res.lds_bytes, model.lds_granule);
    let lds_blocks = if lds_rounded == 0 {
        u32::MAX
    } else {
        model.lds_bytes_per_processor / lds_rounded
    };

    let barrier_blocks = if res.barriers == 0 {
        u32::MAX
    } else {
        model.max_barrier_workgroups / res.barriers
    };

    let threads_per_processor = model.max_waves_per_simd * model.simd_per_processor * wave;
    let thread_blocks = threads_per_processor / res.threads.max(1);

    let blocks = vgpr_blocks
        .min(lds_blocks)
        .min(barrier_blocks)
        .min(thread_blocks);
    let waves_per_simd = (blocks * waves_per_block)
        .div_ceil(model.simd_per_processor)
        .min(vgpr_waves);

    // Attribute the limit: the smallest block budget wins. Ties go to the
    // most concrete resource, in the order threads (a block must fit whole),
    // VGPR, LDS, barriers - the thread cap and the hardware wave cap are the
    // same resource expressed per block, and a tied VGPR pool is reported as
    // the wave cap when the hardware maximum, not the pool, bound.
    let limiting = if blocks == thread_blocks {
        Limit::Threads
    } else if blocks == vgpr_blocks {
        if vgpr_waves == model.max_waves_per_simd
            && model.vgpr_pool_per_simd / round_up(vgpr_units, model.vgpr_granule)
                > model.max_waves_per_simd
        {
            Limit::Waves
        } else {
            Limit::Vgpr
        }
    } else if blocks == lds_blocks {
        Limit::Lds
    } else {
        Limit::Barriers
    };

    let next = match limiting {
        Limit::Vgpr => next_cliff_units(model.vgpr_pool_per_simd, model.vgpr_granule, vgpr_waves)
            .map(|abs| abs.saturating_sub(round_up(vgpr_units, model.vgpr_granule))),
        Limit::Lds => {
            next_cliff_units(model.lds_bytes_per_processor, model.lds_granule, lds_blocks)
                .map(|abs| abs.saturating_sub(lds_rounded))
        }
        _ => None,
    };

    Residency {
        waves_per_simd,
        blocks_per_processor: blocks,
        fill: waves_per_simd as f64 / model.max_waves_per_simd as f64,
        limiting,
        next_cliff_units: next,
    }
}

/// Coarse occupancy class for table keys: 0 = under a quarter of the machine,
/// 1 = under three quarters, 2 = otherwise. Small on purpose - a class is a
/// context, not a measurement.
pub fn occupancy_class(r: &Residency) -> u32 {
    if r.fill < 0.25 {
        0
    } else if r.fill < 0.75 {
        1
    } else {
        2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HW: OccupancyHw = OccupancyHw {
        wavefront_size: Some(32),
        max_shared_mem_per_block: Some(64 * 1024),
        max_threads_per_block: Some(1024),
        cu_count: Some(32),
    };

    fn res(vgprs: u32, lds: u32, threads: u32, barriers: u32) -> KernelResources {
        KernelResources {
            vgprs_per_thread: vgprs,
            lds_bytes: lds,
            threads,
            barriers,
        }
    }

    #[test]
    fn vgpr_granules_round_up_not_down() {
        let m = HwOccupancyModel::RDNA4;
        // Below the granule: one granule is allocated.
        assert_eq!(wave_limit(&m, 1), 16);
        assert_eq!(wave_limit(&m, 7), 16);
        assert_eq!(wave_limit(&m, 8), 16);
        // 1536/16 = 96 exactly allows the full 16 waves; 97 rounds to 104 and
        // drops to 14 - the cliff that matters for the MMQ kernels.
        assert_eq!(wave_limit(&m, 96), 16);
        assert_eq!(wave_limit(&m, 97), 14);
        assert_eq!(wave_limit(&m, 104), 14);
        assert_eq!(wave_limit(&m, 105), 13);
        assert_eq!(wave_limit(&m, 120), 12);
        assert_eq!(wave_limit(&m, 121), 12);
        assert_eq!(wave_limit(&m, 144), 10);
        assert_eq!(wave_limit(&m, 145), 10);
    }

    #[test]
    fn lds_granule_and_binding() {
        let m = HwOccupancyModel::RDNA4;
        // A 64x64 Q4_0 block: 5632 B rounds to 6144, 128 KiB / 6144 = 21.
        let r = residency(&m, &HW, res(120, 5632, 128, 0));
        assert_eq!(r.blocks_per_processor, 12, "VGPR is the binding resource");
        assert_eq!(r.limiting, Limit::Vgpr);
        // Inflate LDS past 128 KiB: it becomes binding and residency is 0.
        let r = residency(&m, &HW, res(120, 200 * 1024, 128, 0));
        assert_eq!(r.blocks_per_processor, 0);
        assert_eq!(r.waves_per_simd, 0);
    }

    #[test]
    fn threads_and_barriers_can_bind() {
        let m = HwOccupancyModel::RDNA4;
        // 1024-thread block = 32 waves: two blocks exceed the 2048-thread CU.
        let r = residency(&m, &HW, res(24, 0, 1024, 0));
        assert_eq!(r.blocks_per_processor, 2);
        assert_eq!(r.limiting, Limit::Threads);
        // 33 barrier-consuming workgroups cannot share a 32-slot CU.
        let r = residency(&m, &HW, res(24, 0, 32, 33));
        assert_eq!(r.blocks_per_processor, 0);
        // Zero resources is the full machine, not a division by zero.
        let r = residency(&m, &HW, res(0, 0, 0, 0));
        assert_eq!(r.waves_per_simd, 16);
        assert_eq!(r.fill, 1.0);
    }

    #[test]
    fn next_cliff_reports_units_until_the_next_tier() {
        let m = HwOccupancyModel::RDNA4;
        // At 120 units the limit is 12 waves; 129 rounds to 136 -> 11 waves,
        // so the cliff is 16 units away (120 -> 136).
        let r = residency(&m, &HW, res(120, 0, 128, 0));
        assert_eq!(r.limiting, Limit::Vgpr);
        assert_eq!(r.next_cliff_units, Some(16));
        // At the hardware cap there is no VGPR cliff to report. The cap is
        // reported as Threads or Waves - on RDNA4 they are the same resource
        // (16 waves/SIMD x 4 SIMD x 32 lanes = the 2048-thread CU).
        let r = residency(&m, &HW, res(24, 0, 128, 0));
        assert!(matches!(r.limiting, Limit::Threads | Limit::Waves));
        assert_eq!(r.next_cliff_units, None);
    }

    #[test]
    fn residency_is_total_and_monotonic_in_allocation() {
        let m = HwOccupancyModel::RDNA4;
        let mut prev = u32::MAX;
        // More VGPRs can never increase residency.
        for vgpr in 0..=2048u32 {
            let r = residency(&m, &HW, res(vgpr, 5632, 128, 1));
            assert!(r.waves_per_simd <= prev, "vgpr={vgpr} not monotonic");
            prev = r.waves_per_simd;
        }
        // More LDS can never increase it either.
        let mut prev = u32::MAX;
        for kb in 0..=300u32 {
            let r = residency(&m, &HW, res(64, kb * 1024, 128, 1));
            assert!(r.waves_per_simd <= prev, "lds={kb}KiB not monotonic");
            prev = r.waves_per_simd;
        }
    }
}
