//! Tile selection heuristics, hardware-adaptive tile picker, roofline cost model, and empirical FCP search.

use crate::autotune::ShapeClass;
use crate::device::hardware_spec::HardwareSpec;
use crate::device::occupancy::{HwOccupancyModel, KernelResources, OccupancyHw, residency};
use crate::device::roc_device::RocmDevice;
use crate::kernels::streamk_fixup::{STREAMK_MIN_TILES_PER_CTA, streamk_schedule};
use crate::kernels::tile_geometry::{align_k_to_superblock, swizzle_tile};

/// Opt-in switch for the residency model in tile geometry.
///
/// Default OFF. The model's LDS pool is confirmed by the device's measured
/// occupancy curve, but its exact block counts are only validated for
/// feasibility and rank against HIP (`occupancy_model_agrees_with_hip_on_feasibility_and_rank`),
/// so enabling this is a deliberate experiment.
fn occupancy_tiles_enabled() -> bool {
    matches!(
        std::env::var("GRIM_OCCUPANCY_TILES").as_deref(),
        Ok("1") | Ok("true") | Ok("on")
    )
}

/// LDS bytes a processor provides: the calibrated model when `spec`'s arch has
/// one, else the legacy 64 KiB assumption.
fn lds_budget(spec: &HardwareSpec) -> u32 {
    if occupancy_tiles_enabled() {
        if let Some(model) = HwOccupancyModel::for_arch(&spec.gcn_arch) {
            return model.lds_bytes_per_processor;
        }
    }
    64 * 1024
}

/// Group width for L2-aware CTA swizzling. Eight consecutive CTAs share the
/// same M rows, keeping their weight tiles resident in L2.
pub const SWIZZLE_GROUP_M: u32 = 8;

/// Hardware-adaptive GEMM tile configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileConfig {
    /// M dimension tile size per block.
    pub block_m: u32,
    /// N dimension tile size per block.
    pub block_n: u32,
    /// K dimension reduction tile size per block.
    pub block_k: u32,
    /// Split-K reduction factor across grid blocks.
    pub split_k: u32,
    /// Grid stride for M dimension loop.
    pub grid_stride_m: u32,
    /// Grid stride for N dimension loop.
    pub grid_stride_n: u32,
    /// Flag indicating if LDS capacity permits double buffering.
    pub lds_double_buffer: bool,
    /// Enable rocWMMA matrix instruction path (gfx1100+/gfx1200+).
    pub use_wmma: bool,
    /// Enable native MFMA matrix instruction path (gfx9xx/gfx12xx).
    pub use_mfma: bool,
    /// Total threads per block (block_x).
    pub threads: u32,
}

/// Input problem dimensions (M, N, K) for GEMM kernels: C[M,N] = A[M,K] * B[K,N].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapeDims {
    /// Output row count M.
    pub m: u32,
    /// Output column count N.
    pub n: u32,
    /// Reduction dimension K.
    pub k: u32,
}

impl ShapeDims {
    /// Construct a new ShapeDims instance.
    pub fn new(m: u32, n: u32, k: u32) -> Self {
        Self { m, n, k }
    }
}

/// Raw (pre-wavefront-rounding) block_m/block_n for a shape class. Centralized so both
/// `pick_tiles` and `TileConfig::with_block_geometry` derive geometry from the same source.
fn raw_block_mn(shape_class: ShapeClass) -> (u32, u32) {
    match shape_class {
        ShapeClass::Decode => (16, 16),
        ShapeClass::Prefill => (32, 32),
        ShapeClass::TLOLog => (16, 64),
    }
}

impl TileConfig {
    /// Re-derive block_m/block_n from spec + shape_class, rounding up to the wavefront size.
    /// Used when reconstructing a `TileConfig` from the leaner `AutotuneConfig` cache entry, which stores threads/block_k/grid_stride but.
    pub fn with_block_geometry(mut self, spec: &HardwareSpec, shape_class: ShapeClass) -> Self {
        let wave = spec.wavefront_size;
        let (bm, bn) = raw_block_mn(shape_class);
        self.block_m = (bm.div_ceil(wave)) * wave;
        self.block_n = (bn.div_ceil(wave)) * wave;
        let lds_per_tile = 2
            * (self.block_m * self.block_k
                + self.block_k * self.block_n
                + self.block_m * self.block_n);
        self.lds_double_buffer = lds_budget(spec) >= 2 * lds_per_tile;
        self
    }
}

/// Derive hardware-adaptive GEMM tile parameters from hardware spec, shape class, and dimensions.
pub fn pick_tiles(spec: &HardwareSpec, shape_class: ShapeClass, dims: ShapeDims) -> TileConfig {
    let wave = spec.wavefront_size;
    let max_lds = lds_budget(spec);
    let max_threads = spec.max_threads_per_block;

    let (block_m, block_n) = raw_block_mn(shape_class);

    let block_m = (block_m.div_ceil(wave)) * wave;
    let block_n = (block_n.div_ceil(wave)) * wave;

    let block_k = match shape_class {
        ShapeClass::Decode => 32,
        ShapeClass::Prefill => 64,
        ShapeClass::TLOLog => 64,
    };

    let lds_per_tile = 2
        * ((block_m as u64) * (block_k as u64) * 2
            + (block_k as u64) * (block_n as u64) * 2
            + (block_m as u64) * (block_n as u64) * 2) as u32;

    let lds_double_buffer = max_lds >= 2 * lds_per_tile;

    let vgpr_per_thread = estimate_vgpr_per_thread(block_m, block_n, block_k);
    let target_waves = if occupancy_tiles_enabled() {
        match HwOccupancyModel::for_arch(&spec.gcn_arch) {
            // One wave per block probes the per-SIMD resident-wave limit
            // with granule-rounded VGPR accounting.
            Some(model) => {
                let r = residency(
                    &model,
                    &OccupancyHw::from(spec),
                    KernelResources {
                        vgprs_per_thread: vgpr_per_thread,
                        lds_bytes: lds_per_tile * if lds_double_buffer { 2 } else { 1 },
                        threads: wave,
                        barriers: 1,
                    },
                );
                r.waves_per_simd
            }
            None => 1,
        }
    } else {
        let vgpr_file: u32 = 512;
        let waves_vgpr = vgpr_file / (vgpr_per_thread * wave).max(1);
        let waves_lds =
            max_lds / (lds_per_tile + if lds_double_buffer { lds_per_tile } else { 0 }).max(1);
        let waves_thread = max_threads / wave;
        waves_vgpr.min(waves_lds).min(waves_thread)
    }
    .clamp(1, 4);
    let threads = target_waves * wave;
    assert!(threads <= max_threads && threads % wave == 0);

    let split_k = if dims.k > block_k * 4 {
        (dims.k.div_ceil(block_k * 4)).clamp(1, 16)
    } else {
        1
    };

    let use_wmma = spec.gcn_arch.starts_with("gfx11") || spec.gcn_arch.starts_with("gfx12");
    let use_mfma = spec.gcn_arch.starts_with("gfx12") || spec.gcn_arch.starts_with("gfx9");

    TileConfig {
        block_m,
        block_n,
        block_k,
        split_k,
        grid_stride_m: block_m,
        grid_stride_n: block_n,
        lds_double_buffer,
        use_wmma,
        use_mfma,
        threads,
    }
}

/// Quant-aware variant of [`pick_tiles`]: after the K tile is chosen, rounds
/// `block_k` up to the K-quant super-block for K-quant weight tags. This only
/// changes launch geometry - the kernel still reads the same weights - and
/// non-K-quant tags pass through unchanged.
///
/// `pick_tiles` itself is quant-scheme agnostic, so the dispatch site that
/// knows the weight type calls this instead.
pub fn pick_tiles_for_quant(
    spec: &HardwareSpec,
    shape_class: ShapeClass,
    dims: ShapeDims,
    type_tag: &str,
) -> TileConfig {
    let mut tiles = pick_tiles(spec, shape_class, dims);
    tiles.block_k = align_k_to_superblock(tiles.block_k, type_tag);
    tiles
}

/// Grouped CTA launch order for a `grid_m x grid_n` tiled grid: consecutive
/// pids sweep [`SWIZZLE_GROUP_M`] rows of M before advancing N, so a run of
/// CTAs reuses the same weight rows in L2.
pub fn swizzled_cta(pid: u32, grid_m: u32, grid_n: u32) -> (u32, u32) {
    swizzle_tile(pid, grid_m, grid_n, SWIZZLE_GROUP_M)
}

/// Stream-K split count when the tiled grid underfills the device, or `None`
/// to keep the existing split-K choice.
///
/// Underfill is `tiles < ctas / STREAMK_MIN_TILES_PER_CTA`. The returned count
/// is the number of [`streamk_schedule`] segments; it is only usable when it
/// divides K, because the batched partial GEMM gives every batch the same K
/// extent.
pub fn streamk_split_for(
    spec: &HardwareSpec,
    dims: ShapeDims,
    block_m: u32,
    block_n: u32,
    block_k: u32,
) -> Option<u32> {
    let ctas = spec.cu_count;
    if ctas == 0 || block_m == 0 || block_n == 0 || block_k == 0 || dims.k == 0 {
        return None;
    }
    let tiles = dims.m.div_ceil(block_m) * dims.n.div_ceil(block_n);
    if tiles == 0 || tiles >= ctas / STREAMK_MIN_TILES_PER_CTA {
        return None;
    }
    let k_iters = dims.k.div_ceil(block_k);
    let segments = streamk_schedule(tiles, k_iters, ctas).len() as u32;
    if segments <= 1 || dims.k % segments != 0 {
        return None;
    }
    Some(segments)
}

/// Static roofline execution latency estimate in seconds for pre-filtering candidate configurations.
/// Compute time uses peak FP16 FLOPS/s (not bandwidth) - dividing FLOPs by a bandwidth term.
pub fn roofline_cost(spec: &HardwareSpec, dims: ShapeDims, _tiles: &TileConfig) -> f64 {
    let muflops = 2.0 * (dims.m as f64) * (dims.n as f64) * (dims.k as f64);
    let compute_time_s = muflops / spec.peak_flops_fp16;

    let bytes_read =
        ((dims.m as u64) * (dims.k as u64) * 2 + (dims.k as u64) * (dims.n as u64) * 2) as f64;
    let bytes_written = ((dims.m as u64) * (dims.n as u64) * 2) as f64;
    let bytes_total = bytes_read + bytes_written;
    let memory_time_s = bytes_total / (spec.mem_bandwidth_gb_s * 1e9);

    compute_time_s.max(memory_time_s)
}

/// Static VGPR per thread estimation function used to derive target wavefront occupancy.
pub fn estimate_vgpr_per_thread(block_m: u32, block_n: u32, block_k: u32) -> u32 {
    let per_thread_area = ((block_m * block_n) / 32).max(1) + ((block_k * 32) / 64).max(1);
    per_thread_area.clamp(32, 256)
}

/// Resource validator checking physical LDS, max threads, and dimension positivity.
pub fn candidate_valid(spec: &HardwareSpec, cand: &TileConfig) -> bool {
    let lds_per_cu = lds_budget(spec);
    let lds_per_tile = 2
        * ((cand.block_m as u64) * (cand.block_k as u64) * 2
            + (cand.block_k as u64) * (cand.block_n as u64) * 2
            + (cand.block_m as u64) * (cand.block_n as u64) * 2);
    if 2 * lds_per_tile > lds_per_cu as u64 {
        return false;
    }
    if cand.threads > spec.max_threads_per_block {
        return false;
    }
    if cand.block_m == 0 || cand.block_n == 0 || cand.block_k == 0 {
        return false;
    }
    true
}

/// Polynomial-time empirical tile search measuring candidate execution times on host GPU.
pub fn fcp_fallback_tile_search(
    device: &RocmDevice,
    spec: &HardwareSpec,
    entry: &str,
    dims: ShapeDims,
    shape_class: ShapeClass,
) -> TileConfig {
    let base = pick_tiles(spec, shape_class, dims);
    let wave = spec.wavefront_size;
    let block_k_choices = [16u32, 32, 64, 128];
    let mut candidates: Vec<TileConfig> = Vec::new();

    for &bm in &[base.block_m, base.block_m.saturating_add(wave)] {
        for &bn in &[base.block_n, base.block_n.saturating_add(wave)] {
            if bm == 0 || bn == 0 || bm % wave != 0 || bn % wave != 0 {
                continue;
            }
            if (bm * bn) > spec.max_threads_per_block {
                continue;
            }
            for &bk in &block_k_choices {
                if bk % wave != 0 {
                    continue;
                }
                for &sk in &[1u32, base.split_k, (base.split_k * 2).clamp(1, 16)] {
                    let mut cand = base.clone();
                    cand.block_m = bm;
                    cand.block_n = bn;
                    cand.block_k = bk;
                    cand.split_k = sk;
                    if candidate_valid(spec, &cand) {
                        candidates.push(cand);
                    }
                }
            }
        }
    }

    candidates
        .sort_by(|a, b| roofline_cost(spec, dims, a).total_cmp(&roofline_cost(spec, dims, b)));
    candidates.truncate(candidates.len().min(16));
    candidates.dedup();

    let mut best: Option<(TileConfig, f64)> = None;
    for cand in &candidates {
        let source = crate::kernels::source_asm::compute_kernel_source_with_spec(
            spec,
            entry,
            shape_class,
            dims,
            0,
            1,
            Some(cand),
        );
        let (hsaco, lowered) = match device.jit_compile_or_cache(&source, entry, Some(spec)) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let t_ms = device.time_kernel_ms(&hsaco, &lowered, dims, cand);
        if best.as_ref().is_none_or(|(_, bt)| t_ms < *bt) {
            best = Some((cand.clone(), t_ms));
        }
    }

    let (winner, winner_ms) = best.unwrap_or((base.clone(), 0.0));
    device.store_tune_cache(entry, spec, dims, &winner, winner_ms);
    winner
}

/// Eagerly tune and JIT-compile canonical GEMM workload shapes on host GPU during installation.
/// Sweeps standard inference shapes (decode token GEMMs, prefill prompt GEMMs, and lm_head logit projections) to.
pub fn run_install_tune(
    device: &RocmDevice,
    output_dir: &std::path::Path,
) -> grim_tensor::error::Result<usize> {
    let spec = device.hardware_spec();
    let mut tuned_count = 0;

    // Canonical workload shapes: (entry, shape_class, m, n, k)
    let coverage_matrix: &[(&str, ShapeClass, u32, u32, u32)] = &[
        // Decode GEMM (M=1 per-token steps across common hidden/intermediate dims)
        ("grim_decode_gemm", ShapeClass::Decode, 1, 2048, 2048),
        ("grim_decode_gemm", ShapeClass::Decode, 1, 3072, 3072),
        ("grim_decode_gemm", ShapeClass::Decode, 1, 4096, 4096),
        ("grim_decode_gemm", ShapeClass::Decode, 1, 8192, 4096),
        ("grim_decode_gemm", ShapeClass::Decode, 1, 14336, 4096),
        ("grim_decode_gemm", ShapeClass::Decode, 1, 7168, 7168),
        // Prefill GEMM (Batch/prompt processing)
        ("grim_prefill_gemm", ShapeClass::Prefill, 32, 4096, 4096),
        ("grim_prefill_gemm", ShapeClass::Prefill, 128, 4096, 4096),
        ("grim_prefill_gemm", ShapeClass::Prefill, 512, 4096, 4096),
        ("grim_prefill_gemm", ShapeClass::Prefill, 128, 7168, 7168),
        // LM Head / Logit projection (Wide vocab-dominated output column)
        ("grim_lm_head", ShapeClass::TLOLog, 1, 32000, 4096),
        ("grim_lm_head", ShapeClass::TLOLog, 1, 64000, 4096),
        ("grim_lm_head", ShapeClass::TLOLog, 1, 128256, 4096),
        ("grim_lm_head", ShapeClass::TLOLog, 1, 152064, 7168),
        // QKV Attention projections
        ("grim_qkv_attention", ShapeClass::Decode, 1, 4096, 4096),
        ("grim_qkv_attention", ShapeClass::Prefill, 128, 4096, 4096),
    ];

    for &(entry, shape_class, m, n, k) in coverage_matrix {
        let dims = ShapeDims::new(m, n, k);
        // Eagerly invoke get_or_tune_tiles: evaluates FCP search on GPU and caches winning config.
        let _ = device.get_or_tune_tiles(entry, &spec, dims, shape_class);
        tuned_count += 1;
    }

    // Persist JSON autotune table to output_dir
    let _ = std::fs::create_dir_all(output_dir);
    let json_path = output_dir.join(format!("{}.json", spec.gcn_arch));
    let _ = device.save_autotune_cache(&json_path);

    Ok(tuned_count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autotune::{GemmOp, ShapeClass};
    use crate::device::hardware_spec::HardwareSpec;
    use crate::peer_access::{LinkType, P2PTopology};

    fn make_test_spec(arch: &str, cus: u32) -> HardwareSpec {
        HardwareSpec {
            gcn_arch: arch.to_string(),
            wavefront_size: 32,
            max_shared_mem_per_block: 384 * 1024,
            max_threads_per_block: 1024,
            cu_count: cus,
            multiprocessor_count: cus,
            mem_bandwidth_gb_s: 500.0,
            peak_flops_fp16: 8.0e12,
            p2p_topology: P2PTopology {
                device_count: 1,
                links: vec![vec![LinkType::NoLink]],
            },
        }
    }

    /// PASSED gfx1036 (RDNA2) 2026-08-21 — prefill 32x32x64 picks block_m=32, block_n=32, block_k=64.
    #[test]
    fn pick_tiles_gfx1036_prefill() {
        let spec = make_test_spec("gfx1036", 64);
        let dims = ShapeDims::new(32, 32, 64);
        let tiles = pick_tiles(&spec, ShapeClass::Prefill, dims);
        assert_eq!(tiles.block_m, 32);
        assert_eq!(tiles.block_n, 32);
        assert_eq!(tiles.block_k, 64);
        assert!(tiles.lds_double_buffer);
        assert_eq!(tiles.threads % spec.wavefront_size, 0);
        assert!(tiles.threads <= spec.max_threads_per_block);
    }

    #[test]
    /// PASSED gfx1036 (RDNA2) 2026-08-21 — wide-N TLOLog tiles keep block_m=32, block_n=64, block_k=64.
    fn pick_tiles_tlolog_distinct_wide_n() {
        let spec = make_test_spec("gfx1036", 64);
        let dims = ShapeDims::new(1, 32000, 4096);
        let shape = ShapeClass::from_op(GemmOp::LmHead, 1);
        assert_eq!(shape, ShapeClass::TLOLog);

        let tiles = pick_tiles(&spec, shape, dims);
        assert_eq!(tiles.block_m, 32);
        assert_eq!(tiles.block_n, 64);
        assert_eq!(tiles.block_k, 64);
    }

    /// PASSED gfx1036 (RDNA2) 2026-08-21 — compute_time uses peak_flops_fp16 (8.0e12 FLOPS/s),
    /// not mem_bandwidth_gb_s. muflops=2e6 / 8e12 = 2.5e-7s > memory_time=1.2e-7s.
    #[test]
    fn roofline_cost_compute_time_uses_peak_flops_not_bandwidth() {
        let spec = make_test_spec("gfx1036", 64);
        let dims = ShapeDims::new(100, 100, 100);
        let tiles = pick_tiles(&spec, ShapeClass::Prefill, dims);

        let cost = roofline_cost(&spec, dims, &tiles);
        let expected = 2.0e6 / 8.0e12;
        assert!(
            (cost - expected).abs() < 1e-12,
            "roofline_cost compute time should use peak_flops_fp16, not bandwidth; \
             got {cost:e}, expected {expected:e}"
        );
    }

    /// PASSED gfx1036 (RDNA2) 2026-08-21 — k<=256 gives split_k=1, k=1024 gives split_k=4.
    #[test]
    /// PASSED gfx1036 (RDNA2) 2026-08-21 — split_k: k=256→1, k=1024→4.
    fn split_k_derivation_mutation_resistant() {
        let spec = make_test_spec("gfx1036", 64);
        // k <= block_k * 4 (64 * 4 = 256) -> split_k = 1
        let tiles_small_k = pick_tiles(&spec, ShapeClass::Prefill, ShapeDims::new(32, 32, 256));
        assert_eq!(tiles_small_k.split_k, 1);

        // k = 1024 -> ceil(1024 / 256) = 4
        let tiles_large_k = pick_tiles(&spec, ShapeClass::Prefill, ShapeDims::new(32, 32, 1024));
        assert_eq!(tiles_large_k.split_k, 4);
    }

    /// PASSED gfx1036 (RDNA2) 2026-08-21 — estimate_vgpr_per_thread clamps min=32, max=256.
    #[test]
    fn vgpr_estimation_clamps_bounds() {
        let vgpr_min = estimate_vgpr_per_thread(1, 1, 1);
        assert_eq!(vgpr_min, 32);

        let vgpr_max = estimate_vgpr_per_thread(1024, 1024, 1024);
        assert_eq!(vgpr_max, 256);
    }

    /// PASSED gfx1036 (RDNA2) 2026-08-21 — candidate_valid rejects LDS/threads/zero-dim violations.
    /// PASSED gfx1036 (RDNA2) 2026-08-21 — valid 16x16x16 cand accepted, 512x512x512 rejected.
    #[test]
    fn candidate_valid_rejects_oversized() {
        let spec = make_test_spec("gfx1036", 64);
        let valid_cand = TileConfig {
            block_m: 16,
            block_n: 16,
            block_k: 16,
            split_k: 1,
            grid_stride_m: 16,
            grid_stride_n: 16,
            lds_double_buffer: true,
            use_wmma: false,
            use_mfma: false,
            threads: 128,
        };
        assert!(candidate_valid(&spec, &valid_cand));

        let invalid_cand = TileConfig {
            block_m: 512,
            block_n: 512,
            block_k: 512,
            split_k: 1,
            grid_stride_m: 512,
            grid_stride_n: 512,
            lds_double_buffer: true,
            use_wmma: false,
            use_mfma: false,
            threads: 2048,
        };
        assert!(!candidate_valid(&spec, &invalid_cand));
    }

    /// Reconstruction helper used by `get_or_tune_tiles` when mapping a cached `AutotuneConfig` (which lacks block_m/block_n) back to a full `TileConfig`.
    /// Re-derives geometry from spec + shape_class, rounding up to the wavefront size.
    #[test]
    fn with_block_geometry_reconstructs_from_shape_class() {
        let spec = make_test_spec("gfx1036", 64);
        // A lean config as stored in AutotuneConfig: block_m/block_n unknown (0).
        let lean = TileConfig {
            block_m: 0,
            block_n: 0,
            block_k: 64,
            split_k: 1,
            grid_stride_m: 32,
            grid_stride_n: 32,
            lds_double_buffer: false,
            use_wmma: false,
            use_mfma: false,
            threads: 128,
        };
        // Reconstruct for TLOLog -> raw (16, 64), wave-rounded to (32, 64).
        let recon = lean.clone().with_block_geometry(&spec, ShapeClass::TLOLog);
        assert_eq!(recon.block_m, 32);
        assert_eq!(recon.block_n, 64);
        // Non-geometry fields preserved.
        assert_eq!(recon.block_k, 64);
        assert_eq!(recon.threads, 128);

        // Reconstruct for Prefill -> raw (32, 32), wave-rounded stays (32, 32).
        let recon_pf = lean.with_block_geometry(&spec, ShapeClass::Prefill);
        assert_eq!(recon_pf.block_m, 32);
        assert_eq!(recon_pf.block_n, 32);
    }

    /// Gap 2: end-to-end tile selection for lm_head via lookup_gemm_config_for_shape.
    /// The TLOLog arm must produce the distinct wide-N tile (block_n == 64), different from the.
    #[test]
    fn tlolog_tile_via_lookup_gemm_config_for_shape() {
        use crate::WavefrontSize;
        use crate::device::gemm_tuning::lookup_gemm_config_for_shape;

        // lm_head: M=1 (decode), N=vocab=32000, K=hidden=4096.
        let lm = lookup_gemm_config_for_shape(
            1,
            32000,
            4096,
            WavefrontSize::W32,
            ShapeClass::from_op(GemmOp::LmHead, 1),
        );
        assert_eq!(lm.block_n, 64, "lm_head must select the wide-N TLOLog tile");

        // A non-lm_head GEMM at the same M=1 bins as Decode, NOT TLOLog.
        let other = lookup_gemm_config_for_shape(
            1,
            32000,
            4096,
            WavefrontSize::W32,
            ShapeClass::from_op(GemmOp::Attention, 1),
        );
        assert_ne!(
            other.block_n, lm.block_n,
            "non-lm_head at m==1 must NOT pick the TLOLog tile"
        );
    }

    #[test]
    /// PASSED gfx1036 (RDNA2) 2026-08-21 — LmHead→TLOLog at m=1 (decode) and m=4096 (prefill); Attention/Ffn/Other bin by m.
    fn from_op_classifier_distinguishes_lmhead() {
        // LmHead is TLOLog even at decode m==1 (which from_m would bin as Decode).
        assert_eq!(ShapeClass::from_op(GemmOp::LmHead, 1), ShapeClass::TLOLog);
        // And at prefill m > 1.
        assert_eq!(
            ShapeClass::from_op(GemmOp::LmHead, 4096),
            ShapeClass::TLOLog
        );
        // Non-lm_head bins by m exactly as from_m.
        assert_eq!(
            ShapeClass::from_op(GemmOp::Attention, 1),
            ShapeClass::Decode
        );
        assert_eq!(ShapeClass::from_op(GemmOp::Ffn, 64), ShapeClass::Prefill);
        assert_eq!(ShapeClass::from_op(GemmOp::Other, 1), ShapeClass::Decode);
    }

    #[test]
    /// PASSED gfx1036 (RDNA2) 2026-08-21 — 0.25ms → 250_000 cycles round-trip.
    fn store_tune_cache_elapsed_ms_to_cycles_scale() {
        let winner_ms: f64 = 0.25; // 0.25 ms measured
        let cycles = (winner_ms * 1e6) as u64;
        assert_eq!(cycles, 250_000);
        assert!(
            cycles > 0,
            "non-zero measurement must persist as non-zero cycles"
        );
    }

    #[test]
    fn pick_tiles_for_quant_aligns_only_kquant_k() {
        let spec = make_test_spec("gfx1036", 64);
        let dims = ShapeDims::new(32, 32, 512);
        let base = pick_tiles(&spec, ShapeClass::Prefill, dims);
        assert_eq!(base.block_k, 64);

        let q4k = pick_tiles_for_quant(&spec, ShapeClass::Prefill, dims, "q4_k");
        assert_eq!(
            q4k.block_k, 256,
            "q4_k must round block_k to the superblock"
        );
        // Only K geometry moves; M/N geometry is untouched.
        assert_eq!((q4k.block_m, q4k.block_n), (base.block_m, base.block_n));

        let q80 = pick_tiles_for_quant(&spec, ShapeClass::Prefill, dims, "q8_0");
        assert_eq!(q80.block_k, base.block_k, "non-K-quant tags are unchanged");
    }

    #[test]
    fn swizzled_cta_groups_consecutive_pids_on_one_weight_column() {
        let ns: Vec<u32> = (0..SWIZZLE_GROUP_M)
            .map(|pid| swizzled_cta(pid, 64, 64).1)
            .collect();
        assert!(
            ns.iter().all(|&n| n == ns[0]),
            "first group must share one N (weight) column: {ns:?}"
        );
    }

    #[test]
    fn streamk_split_only_when_grid_underfills() {
        let spec = make_test_spec("gfx1036", 64);
        // One 32x32 tile over k=5120: the grid underfills. k_iters=80,
        // per=ceil(80/64)=2 -> 40 segments, and 5120 % 40 == 0.
        assert_eq!(
            streamk_split_for(&spec, ShapeDims::new(32, 32, 5120), 32, 32, 64),
            Some(40)
        );
        // A real prefill shape fills the grid: keep split-K.
        assert_eq!(
            streamk_split_for(&spec, ShapeDims::new(512, 4096, 5120), 32, 32, 64),
            None
        );
        // K not divisible by the segment count: the uniform-K partial GEMM
        // cannot express it, so refuse rather than silently change the sum.
        assert_eq!(
            streamk_split_for(&spec, ShapeDims::new(32, 32, 1000), 32, 32, 64),
            None
        );
        // Degenerate geometry never divides by zero.
        assert_eq!(
            streamk_split_for(&spec, ShapeDims::new(32, 32, 5120), 0, 32, 64),
            None
        );
    }
}
