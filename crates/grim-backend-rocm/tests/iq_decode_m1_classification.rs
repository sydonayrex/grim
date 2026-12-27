//! m=1 IQ decode classification: bandwidth-bound vs issue-bound, and the
//! per-CTA fixed cost that a flat L2-vs-DRAM curve cannot see.
//!
//! Every probe drives the PRODUCTION entry (`linear_decode_into`) at m=1, so
//! the kernel measured is the one the model runs. All arms are timed
//! ROUND-ROBIN (min per arm over rounds): a later arm measured alone compares a
//! different clock state, which is exactly the confound that makes a
//! sequential N sweep look like "small N is slower per MB".
//!
//! 1. L2 vs DRAM: same kernel, same instructions, only the working set
//!    changes (N sweep at K=5120). Flat us/MB => not bandwidth-bound.
//! 2. Per-CTA fixed cost: at K=256 (weight work near zero) compare N=4 (one
//!    CTA) with N=big (N/4 CTAs). The N-scaling slope is the per-CTA cost
//!    (table preload + barrier + CTA setup); the N=4 point is the launch
//!    floor. Varying N at production K cannot separate these - every term
//!    scales with CTA count - which is why this probe uses K=256.
//! 3. Achieved GB/s against the card peak, with IQ2_S as the near-peak
//!    control.
//!
//! Run: GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!        --release --test iq_decode_m1_classification -- --nocapture

use grim_backend_rocm::{RocmDevice, as_rocm};
use grim_tensor::{ArithType, BackendStorage, DType, KQuantScheme, MemoryOps, Shape, Storage};
use std::time::Instant;

type TestResult<R = ()> = Result<R, Box<dyn std::error::Error + Send + Sync>>;

/// RX 9070 XT (gfx1201) spec peak, GDDR6 20 Gbps x 256-bit. Approximate.
const PEAK_GBPS: f64 = 644.6;

struct Lcg(u64);
impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0
    }
}

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

/// One launchable production arm plus its weight-byte count.
struct Arm {
    w: Box<dyn BackendStorage>,
    a: Box<dyn BackendStorage>,
    q81: Box<dyn BackendStorage>,
    out: Box<dyn BackendStorage>,
    bytes: f64,
}

fn make_arm(
    dev: &RocmDevice,
    col_packed: &[u8],
    n: usize,
    k: usize,
    scheme: KQuantScheme,
    rng: &mut Lcg,
) -> TestResult<Arm> {
    let mut packed = Vec::with_capacity(col_packed.len() * n);
    for _ in 0..n {
        packed.extend_from_slice(col_packed);
    }
    let w = MemoryOps::from_cpu_bytes(
        dev,
        &packed,
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(scheme),
        },
    )?;
    let a_vals: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
    let a = MemoryOps::from_cpu_bytes(
        dev,
        unsafe { std::slice::from_raw_parts(a_vals.as_ptr() as *const u8, a_vals.len() * 4) },
        &Shape::new(vec![1, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )?;
    let q81 = MemoryOps::alloc_storage(
        dev,
        &Shape::new(vec![(k / 32) * 36]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    )?;
    dev.launch_quantize_q8_1(as_rocm(a.as_ref())?, as_rocm(q81.as_ref())?, 1, k)?;
    let out = MemoryOps::alloc_storage(
        dev,
        &Shape::new(vec![1, n]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )?;
    Ok(Arm {
        w,
        a,
        q81,
        out,
        bytes: (n * col_packed.len()) as f64,
    })
}

fn launch(dev: &RocmDevice, arm: &Arm) -> grim_tensor::Result<()> {
    dev.linear_decode_into(
        as_rocm(arm.a.as_ref()).unwrap(),
        as_rocm(arm.w.as_ref()).unwrap(),
        as_rocm(arm.out.as_ref()).unwrap(),
        as_rocm(arm.q81.as_ref()).unwrap(),
    )
    .map(|_| ())
}

/// Round-robin over arms, min per arm. Returns us per launch.
///
/// `burn` launches of the last arm ramp the clocks first: a cold card swings a
/// short burst by >1.5x, and a per-MB comparison between a 7 MB and a 250 MB
/// arm is exactly where that bias would fake a verdict.
fn interleaved(dev: &RocmDevice, arms: &[Arm], iters: usize, rounds: usize) -> Vec<f64> {
    for arm in arms {
        for _ in 0..5 {
            launch(dev, arm).expect("warmup launch");
        }
    }
    if let Some(last) = arms.last() {
        for _ in 0..100 {
            launch(dev, last).expect("burn launch");
        }
    }
    dev.synchronize();
    let mut best = vec![f64::INFINITY; arms.len()];
    for _ in 0..rounds {
        for (i, arm) in arms.iter().enumerate() {
            let t0 = Instant::now();
            for _ in 0..iters {
                launch(dev, arm).expect("timed launch");
            }
            dev.synchronize();
            let t = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            best[i] = best[i].min(t);
        }
    }
    best
}

#[test]
fn iq_decode_m1_classification() -> TestResult {
    let Some(dev) = gpu_device() else {
        println!("GPU tests disabled.");
        return Ok(());
    };

    let k = 5120usize;
    // (name, scheme, quant fn, block bytes, production N ~ 64 MB)
    let formats: [(
        &str,
        KQuantScheme,
        fn(&[f32]) -> grim_tensor::Result<Vec<u8>>,
        usize,
        usize,
    ); 3] = [
        (
            "IQ2_S",
            KQuantScheme::IQ2S,
            grim_quant::quant_iq2s,
            82,
            39424,
        ),
        (
            "IQ2_XXS",
            KQuantScheme::IQ2XXS,
            grim_quant::quant_iq2xxs,
            66,
            48640,
        ),
        (
            "IQ3_S",
            KQuantScheme::IQ3S,
            grim_quant::quant_iq3s,
            110,
            28672,
        ),
    ];

    for (name, scheme, quant, block_bytes, big_n) in formats {
        let mut rng = Lcg(0xC1A55 + block_bytes as u64);
        let col_vals: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
        let col_packed = quant(&col_vals).map_err(|e| format!("quant: {e}"))?;
        assert_eq!(col_packed.len(), (k / 256) * block_bytes);

        println!("\n=== {name}: m=1 production decode, K={k} ===");

        // 1. L2 vs DRAM: N sweep at fixed K, all arms interleaved. The last arm
        // is 2x the production tensor so it genuinely exceeds the 64 MB
        // Infinity Cache instead of sitting right at its edge - 2x is enough
        // and halves the footprint on this shared box.
        let ns = [4096usize, 16384, big_n, big_n * 2];
        let arms: Vec<Arm> = ns
            .iter()
            .map(|&n| make_arm(&dev, &col_packed, n, k, scheme, &mut rng))
            .collect::<TestResult<_>>()?;
        let ts = interleaved(&dev, &arms, 50, 4);
        let mut per_mb = Vec::new();
        for ((n, arm), t) in ns.iter().zip(&arms).zip(&ts) {
            let mb = arm.bytes / 1e6;
            let gbps = mb / t * 1e3;
            per_mb.push(t / mb);
            println!(
                "  N={n:5} ({mb:5.1} MB): {t:7.2} us | {gbps:6.1} GB/s ({:4.1}% peak) | {:.3} us/MB",
                gbps / PEAK_GBPS * 100.0,
                t / mb
            );
        }
        let ratio = per_mb[1] / per_mb[3]; // 36 MB (fits) vs 2x production (~128 MB)
        println!(
            "  L2(16k)-vs-DRAM us/MB ratio = {ratio:.3} => {}",
            if ratio < 0.9 {
                "L2 clearly faster: bandwidth-bound"
            } else if ratio < 1.1 {
                "FLAT: not bandwidth-bound (issue/latency)"
            } else {
                "small-N worse per MB: overhead-dominated, inconclusive"
            }
        );

        // 2. Per-CTA fixed cost: K=256, one CTA vs N/4 CTAs, interleaved.
        let k_small = 256usize;
        let col_small_vals: Vec<f32> = (0..k_small).map(|_| rng.next_f32()).collect();
        let col_small = quant(&col_small_vals).map_err(|e| format!("quant: {e}"))?;
        let probe: Vec<Arm> = [4usize, big_n]
            .iter()
            .map(|&n| make_arm(&dev, &col_small, n, k_small, scheme, &mut rng))
            .collect::<TestResult<_>>()?;
        let tp = interleaved(&dev, &probe, 50, 4);
        let (t_one, t_many) = (tp[0], tp[1]);
        let ctas = (big_n / 4) as f64;
        let per_cta_ns = (t_many - t_one) / (ctas - 1.0) * 1000.0;
        println!(
            "  K=256 probe: 1 CTA {t_one:6.2} us (launch floor) | {:.0} CTAs {t_many:7.2} us | \
             per-CTA {per_cta_ns:5.1} ns | aggregate CTA cost at K={k}: {:5.1}% of {:.2} us",
            ctas,
            per_cta_ns * ctas / 1000.0 / ts[2] * 100.0,
            ts[2]
        );
    }

    Ok(())
}
