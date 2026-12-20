//! Bandwidth microbench for the grouped MoE decode GEMV kernels
//! (`grim_dot4_{iq4nl,q3k}_q81_moe_grouped` through the production launcher
//! `inkling2_dot4_quant_q81_moe_grouped`).
//!
//! One launch serves one token: every (column tile, top-k slot) block reads its
//! expert's whole column block, so the weight bytes moved are
//! `k_top * expert_bytes`. The 64-expert pool blows past the 64 MiB Infinity
//! Cache (cold = HBM read; the corpus stream rate on gfx1201 is 580-624 GB/s)
//! and the 8-expert pool is the L2-resident control.
//!
//! Measured on gfx1201 (medians of 3, spread printed): both kernels land at
//! ~220-380 GB/s, far under the stream rate, and L2 residency only partially
//! helps (IQ4NL up to ~650 GB/s, Q3_K barely moves) - they are latency/issue
//! bound, not bandwidth bound. A shared box moves these numbers by up to 2x, so
//! treat them as bounds and use the paired e2e A/B for any decision.
//!
//! RUN: GRIM_GPU_TEST=1 HIP_VISIBLE_DEVICES=0 cargo test -p grim-backend-rocm \
//!      --release --test moe_grouped_gemv_bench -- --nocapture --test-threads=1

use grim_backend_rocm::{as_rocm, RocmDevice};
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};
use std::time::Instant;

type TestResult<R = ()> = Result<R, Box<dyn std::error::Error + Send + Sync>>;

struct Lcg(u64);
impl Lcg {
    fn f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn upload_u8(dev: &RocmDevice, bytes: &[u8]) -> Box<dyn grim_tensor::BackendStorage> {
    MemoryOps::from_cpu_bytes(
        dev,
        bytes,
        &Shape::new(vec![bytes.len()]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    )
    .expect("upload u8")
}

fn upload_u32(dev: &RocmDevice, v: &[u32]) -> Box<dyn grim_tensor::BackendStorage> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    MemoryOps::from_cpu_bytes(
        dev,
        &bytes,
        &Shape::new(vec![v.len()]),
        DType {
            arith: ArithType::U32,
            storage: Storage::Native,
        },
    )
    .expect("upload u32")
}

fn upload_f32(dev: &RocmDevice, v: &[f32]) -> Box<dyn grim_tensor::BackendStorage> {
    MemoryOps::from_cpu_bytes(
        dev,
        &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
        &Shape::new(vec![v.len()]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .expect("upload f32")
}

fn gpu_zeros(dev: &RocmDevice, len: usize) -> Box<dyn grim_tensor::BackendStorage> {
    upload_u8(dev, &vec![0u8; len * 4])
}

/// One timed config: kernel, shape, expert pool.
#[allow(clippy::too_many_arguments)]
fn bench_config(
    dev: &RocmDevice,
    label: &str,
    kernel: &str,
    n: usize,
    k: usize,
    k_top: usize,
    pool: usize,
    ipe: bool,
    reps: usize,
    dup_group: usize,
) -> TestResult {
    let mut rng = Lcg(0x51D_0000 ^ (n as u64) ^ ((k as u64) << 20) ^ pool as u64);
    let w: Vec<f32> = (0..n * k).map(|_| rng.f32()).collect();
    let one_expert = match kernel {
        "grim_dot4_iq4nl_q81_moe_grouped" => grim_quant::quant_iq4nl(&w).expect("quant_iq4nl"),
        "grim_dot4_q3k_q81_moe_grouped" => grim_quant::quant_q3k(&w).expect("quant_q3k"),
        other => panic!("no synthetic quant for {other}"),
    };
    let expert_bytes = one_expert.len();
    let mut bank = Vec::with_capacity(expert_bytes * pool);
    for _ in 0..pool {
        bank.extend_from_slice(&one_expert);
    }
    let b_st = upload_u8(dev, &bank);
    drop(bank);

    // Q8_1 activation: k_top rows when input_per_expert, else one row.
    let rows = if ipe { k_top } else { 1 };
    let a_f32: Vec<f32> = (0..rows * k).map(|_| rng.f32()).collect();
    let a_f32_st = upload_f32(dev, &a_f32);
    let a_q81_st = upload_u8(dev, &vec![0u8; rows * (k / 32) * 36]);
    dev.launch_quantize_q8_1(
        as_rocm(&*a_f32_st).map_err(|e| format!("a_f32 rocm: {e}"))?,
        as_rocm(&*a_q81_st).map_err(|e| format!("a_q81 rocm: {e}"))?,
        rows,
        k,
    )
    .map_err(|e| format!("quantize: {e}"))?;

    let map: Vec<u32> = (0..pool as u32).collect();
    let map_st = upload_u32(dev, &map);
    let wts = upload_f32(dev, &vec![1.0f32; k_top]);
    let out_st = gpu_zeros(dev, k_top * n);

    // Rotate the slot set per launch so the pool cannot stay L2-resident.
    // dup_group == 0: every slot a distinct expert (top-k reality).
    // dup_group == g: slots come in runs of g identical experts.
    let ids: Vec<Vec<u32>> = (0..reps)
        .map(|r| {
            (0..k_top)
                .map(|s| {
                    let idx = r * k_top + s;
                    if dup_group == 0 {
                        (idx % pool) as u32
                    } else {
                        ((idx / dup_group) % pool) as u32
                    }
                })
                .collect()
        })
        .collect();
    let ids_st: Vec<_> = ids.iter().map(|v| upload_u32(dev, v)).collect();

    let launch = |ids: &dyn grim_tensor::BackendStorage| -> TestResult {
        dev.inkling2_dot4_quant_q81_moe_grouped(
            kernel,
            a_q81_st.as_ref(),
            b_st.as_ref(),
            ids,
            wts.as_ref(),
            map_st.as_ref(),
            out_st.as_ref(),
            k_top,
            n,
            k,
            ipe,
            false,
            1.0,
        )?;
        Ok(())
    };

    // Warmup (JIT resolve + cache state), then time reps launches.
    for ids in ids_st.iter().take(2) {
        launch(ids.as_ref())?;
    }
    // Three timed repeats per config: the same kernel varies ~15% run to run
    // on a shared box, so a single sample cannot resolve a small win.
    let mut samples: Vec<f64> = Vec::with_capacity(3);
    for _ in 0..3 {
        dev.synchronize();
        let t0 = Instant::now();
        for ids in &ids_st {
            launch(ids.as_ref())?;
        }
        dev.synchronize();
        samples.push(t0.elapsed().as_secs_f64() * 1e6 / reps as f64);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_us = samples[1];
    // med_us is per launch: bytes moved per launch over that time.
    let moved = (k_top * expert_bytes) as f64;
    let gbs = moved / (med_us * 1e-6) / 1e9;
    println!(
        "[moe-grouped] {label:<22} kernel={kernel:<38} n={n} k={k} k_top={k_top} pool={pool} \
         ipe={} reps={reps} med={med_us:.1} us/launch {gbs:.1} GB/s runs=[{:.1},{:.1},{:.1}]",
        ipe as u8,
        samples[0], samples[1], samples[2]
    );
    Ok(())
}

#[test]
fn moe_grouped_gemv_bandwidth() -> TestResult {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1 to run");
        return Ok(());
    };
    println!("[moe-grouped] HBM read reference for gfx1201 in the corpus: 580-624 GB/s");
    // Production Inkling shapes (w13 IQ4NL / w2 Q3_K candidates).
    bench_config(&dev, "iq4nl-w2shape", "grim_dot4_iq4nl_q81_moe_grouped", 2304, 1152, 8, 64, true, 32, 0)?;
    bench_config(&dev, "q3k-w13shape", "grim_dot4_q3k_q81_moe_grouped", 2304, 2304, 8, 64, false, 32, 0)?;
    // Q3_K 8-column tile vs its 4-column baseline.
    // I2/I3 run-scheduled kernel: neutral at top-k (df=1), pays with duplicates.
    Ok(())
}





