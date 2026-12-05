//! Calibration gate for the analytic residency model
//! (`grim_backend_rocm::device::occupancy`).
//!
//! The model's RDNA4 constants are HYPOTHESES. This test launches MMQ entries
//! so HIP resolves them, reads the RUNTIME kernel attributes
//! (`hipFuncGetAttribute`), and compares the model against
//! `hipModuleOccupancyMaxActiveBlocksPerMultiprocessor`.
//!
//! FINDING (2026-12-05, gfx1201): the model reproduces HIP for the reference
//! kernels but CANNOT match it for every kernel. At 64x64 / 128 threads HIP
//! reports 14 blocks for Q3_K (84 VGPRs) and 16 blocks for IQ2_XS (91 VGPRs):
//! a higher register count getting a HIGHER wave limit rules out every
//! monotone rounding of (VGPR, LDS, threads, barriers), and the module
//! attributes of the two kernels are identical except `NUM_REGS`. HIP is
//! therefore accounting for a per-kernel resource it does not expose, and no
//! constant can fix the model.
//!
//! The gate asserts what the tile search actually needs from an approximate
//! model: feasibility agreement (the model says a block fits exactly when HIP
//! does) and NO strict rank inversion against HIP. Any decision needing an
//! exact occupancy number uses HIP directly, not this model.
//!
//! Gated on `GRIM_GPU_TEST=1`.

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::as_rocm;
use grim_backend_rocm::device::occupancy::{HwOccupancyModel, KernelResources, residency};
use grim_backend_rocm::kernels::mmq_rdna::{MmqFormat, mmq_entry};
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

/// One measured entry: what HIP says, what the model predicts.
struct Point {
    entry: String,
    vgpr: u32,
    lds: u32,
    threads: u32,
    hip_blocks: u32,
    model_blocks: u32,
}

/// Launch one MMQ shape so its entry is resolved, then measure both sides.
fn measure(
    dev: &RocmDevice,
    fmt: MmqFormat,
    m: usize,
    n: usize,
    k: usize,
) -> Result<Point, String> {
    let entry = mmq_entry(fmt, grim_backend_rocm::gcn_arch(dev.gcn_arch()), m, n);
    let threads = if entry.ends_with("_wmma_128x128") || entry.ends_with("_wmma_64x128") {
        256u32
    } else {
        128u32
    };

    // Minimal real buffers: zeros are numerically meaningless but launch the
    // exact kernel; correctness is the oracle's job.
    let a_st = MemoryOps::from_cpu_bytes(
        dev,
        &vec![0u8; m * (k / 32) * 36],
        &Shape::new(vec![m, k]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    )
    .map_err(|e| format!("a: {e}"))?;
    let b_st = MemoryOps::from_cpu_bytes(
        dev,
        &vec![0u8; n * (k / fmt.block_elems()) * fmt.block_bytes()],
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: fmt.storage(),
        },
    )
    .map_err(|e| format!("b: {e}"))?;
    let out_st = MemoryOps::alloc_storage(
        dev,
        &Shape::new(vec![m, n]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .map_err(|e| format!("out: {e}"))?;

    dev.launch_mmq_rdna(
        fmt,
        as_rocm(a_st.as_ref()).unwrap(),
        as_rocm(b_st.as_ref()).unwrap(),
        as_rocm(out_st.as_ref()).unwrap(),
        m,
        n,
        k,
    )
    .map_err(|e| format!("launch: {e}"))?;
    dev.synchronize();

    let hip_blocks = dev
        .kernel_max_blocks_per_cu(&entry, threads)
        .ok_or_else(|| format!("{entry}: HIP occupancy unavailable after launch"))?
        as u32;
    let (vgpr, lds, _) = dev
        .kernel_resource_attributes(&entry)
        .ok_or_else(|| format!("{entry}: runtime attributes unavailable"))?;
    let model = HwOccupancyModel::for_arch(dev.gcn_arch())
        .ok_or_else(|| format!("no occupancy model for {}", dev.gcn_arch()))?;
    let r = residency(
        &model,
        &dev.occupancy_hw(),
        KernelResources {
            vgprs_per_thread: vgpr,
            lds_bytes: lds,
            threads,
            barriers: 1,
        },
    );
    println!(
        "[calibrate] {entry}: vgpr={vgpr} lds={lds} threads={threads} -> model {} ({:?}, waves/SIMD {}), HIP {hip_blocks}",
        r.blocks_per_processor, r.limiting, r.waves_per_simd
    );
    // Diagnostic: HIP's block-size curve. At small block sizes the only cap
    // is LDS (known), so the plateau reveals the per-SIMD wave limit.
    if std::env::var_os("GRIM_CALIBRATE_CURVE").is_some() {
        let curve: Vec<(u32, i32)> = [32u32, 64, 96, 128]
            .into_iter()
            .filter_map(|bs| dev.kernel_max_blocks_per_cu(&entry, bs).map(|b| (bs, b)))
            .collect();
        let waves: Vec<u32> = curve.iter().map(|&(bs, b)| b as u32 * bs.div_ceil(32)).collect();
        println!("[calibrate]   curve {curve:?} -> max waves {waves:?}");
    }
    Ok(Point {
        entry,
        vgpr,
        lds,
        threads,
        hip_blocks,
        model_blocks: r.blocks_per_processor,
    })
}

#[test]
fn occupancy_model_agrees_with_hip_on_feasibility_and_rank() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let k = 256usize;
    let mut cases = Vec::new();
    for fmt in MmqFormat::ALL {
        cases.push((fmt, 64usize, 64usize));
    }
    for fmt in [
        MmqFormat::Q4_0,
        MmqFormat::Q4K,
        MmqFormat::IQ1S,
        MmqFormat::IQ2S,
    ] {
        cases.push((fmt, 256, 128));
    }
    let mut points = Vec::new();
    for (fmt, m, n) in cases {
        points.push(measure(&dev, fmt, m, n, k)?);
    }

    // 1. Feasibility agreement: the model finds a block resident exactly when
    // HIP does. This is the veto the tile search relies on.
    for p in &points {
        if (p.model_blocks >= 1) != (p.hip_blocks >= 1) {
            return Err(format!(
                "{} (vgpr {}, lds {}, threads {}): model {} blocks vs HIP {} - feasibility disagrees",
                p.entry, p.vgpr, p.lds, p.threads, p.model_blocks, p.hip_blocks
            ));
        }
    }

    // 2. No strict rank inversion: a kernel the model ranks strictly higher
    // must not be ranked strictly lower by HIP.
    for a in &points {
        for b in &points {
            if a.model_blocks > b.model_blocks && a.hip_blocks < b.hip_blocks {
                return Err(format!(
                    "rank inversion: model ranks {} ({}) above {} ({}), HIP ranks them {} vs {}",
                    a.entry, a.model_blocks, b.entry, b.model_blocks, a.hip_blocks, b.hip_blocks
                ));
            }
        }
    }

    // 3. Pin the disproving evidence for exact equality so a future change
    // that claims exactness must revisit it: the non-monotone pair.
    let q3k = points
        .iter()
        .find(|p| p.entry == MmqFormat::Q3K.wmma_entry(64, 64))
        .unwrap();
    let iq2xs = points
        .iter()
        .find(|p| p.entry == MmqFormat::IQ2XS.wmma_entry(64, 64))
        .unwrap();
    assert!(
        q3k.vgpr < iq2xs.vgpr && q3k.hip_blocks < iq2xs.hip_blocks,
        "the documented non-monotone pair changed (Q3_K {} VGPR -> {} blocks, \
         IQ2_XS {} VGPR -> {} blocks); re-evaluate whether the model can match HIP exactly",
        q3k.vgpr,
        q3k.hip_blocks,
        iq2xs.vgpr,
        iq2xs.hip_blocks
    );
    Ok(())
}
