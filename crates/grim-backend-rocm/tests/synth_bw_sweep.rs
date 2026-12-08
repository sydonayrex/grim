//! Per-cell bandwidth/compute sweep: every quant GEMV family × M ladder.
//! Each (fmt, M) is its own `#[test]` so a GPU fault on one cell only kills
//! that cell's binary; `cargo test` continues with the rest.
//!
//! Shapes: K=4096, N=16384 (packed weights 36-72MB per format — above the
//! 32MB Infinity Cache so DRAM bandwidth is measured, not cache reuse).
//! M ∈ {1,2,4,8,64,256,512}. Families timed per (fmt, M):
//!   - default path (`quantized_matmul`, MMQ env off)
//!   - forced MMQ (`GRIM_MMQ=all`)
//!   - synth G1/G2 (Q4_K/IQ4_XS only)
//! Reports ms/iter, GB/s (packed bytes / time), TFLOPS (2*M*N*K / time).
//! Outputs are consumed (sync) to prevent elimination.
//!
//! Run: HIP_VISIBLE_DEVICES=1 GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm
//!      --test synth_bw_sweep -- --nocapture --test-threads=1

#![allow(unnameable_test_items, dead_code, unused_variables, unused_imports)]

use grim_backend_rocm::{as_rocm, RocmDevice};
use grim_tensor::{
    ArithType, BackendStorage, BlockDtype, DType, KQuantScheme, MemoryOps, QuantFormat, QuantOps,
    Shape, Storage,
};
use std::io::Write;
use std::time::Instant;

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
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn time_ms(dev: &RocmDevice, reps: usize, mut f: impl FnMut()) -> f64 {
    dev.synchronize();
    let t0 = Instant::now();
    for _ in 0..reps {
        f();
    }
    dev.synchronize();
    t0.elapsed().as_secs_f64() * 1e3 / reps as f64
}

// Round-to-nearest-even f32 -> f16 bits (mmq bench precedent).
fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let mant = x & 0x7fffff;
    let exp = ((x >> 23) & 0xff) as i32;
    if exp == 255 {
        return (sign as u16) | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return (sign as u16) | 0x7c00;
    }
    if e <= 0 {
        return sign as u16;
    }
    let mut m16 = mant >> 13;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (m16 & 1) == 1) {
        m16 += 1;
    }
    if m16 == 0x800 {
        let e2 = e + 1;
        if e2 >= 31 {
            return (sign as u16) | 0x7c00;
        }
        return (sign as u16) | (((e2 as u16) << 10) & 0x7c00);
    }
    (sign as u16) | (((e as u16) << 10) & 0x7c00) | (m16 as u16)
}

fn h2d_f32(dev: &RocmDevice, v: &[f32]) -> Result<Box<dyn BackendStorage>, String> {
    MemoryOps::from_cpu_bytes(
        dev,
        f32_bytes(v),
        &Shape::new(vec![v.len()]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .map_err(|e| format!("h2d f32: {e}"))
}

fn alloc_f32(dev: &RocmDevice, n: usize) -> Result<Box<dyn BackendStorage>, String> {
    MemoryOps::alloc_storage(
        dev,
        &Shape::new(vec![n]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .map_err(|e| format!("alloc f32: {e}"))
}

/// Pack n×k weights for one format; returns (per-block bytes, packed bytes).
fn pack_rows(
    name: &str,
    w: &[f32],
    n: usize,
    k: usize,
    _rng: &mut Lcg,
) -> Result<(usize, Vec<u8>, DType), String> {
    let (blk, packed): (usize, Vec<u8>) = match name {
        "q4_0" => {
            let mut out = vec![0u8; n * (k / 32) * 18];
            for r in 0..n {
                for b in 0..k / 32 {
                    let base = r * k + b * 32;
                    let d16 = f32_to_f16(0.01f32);
                    let off = (r * (k / 32) + b) * 18;
                    out[off..off + 2].copy_from_slice(&d16.to_le_bytes());
                    for j in 0..16 {
                        let q0 = ((w[base + j] * 100.0) as i32).clamp(0, 15) as u8;
                        let q1 = ((w[base + 16 + j] * 100.0) as i32).clamp(0, 15) as u8;
                        out[off + 2 + j] = q0 | (q1 << 4);
                    }
                }
            }
            (18, out)
        }
        "q8_0" => {
            let mut out = vec![0u8; n * (k / 32) * 34];
            for r in 0..n {
                for b in 0..k / 32 {
                    let enc = grim_quant::quant_q80(&w[r * k + b * 32..r * k + (b + 1) * 32])
                        .map_err(|e| format!("quant_q80: {e}"))?;
                    let off = (r * (k / 32) + b) * 34;
                    out[off..off + 34].copy_from_slice(&enc);
                }
            }
            (34, out)
        }
        "q4k" | "q5k" | "q6k" | "iq4xs" | "iq2xs" | "q2k" | "q3k" | "iq3xxs" | "iq3s"
        | "iq4nl" => {
            let quant: fn(&[f32]) -> grim_tensor::Result<Vec<u8>> = match name {
                "q4k" => grim_quant::quant_q4k,
                "q5k" => grim_quant::quant_q5k,
                "q6k" => grim_quant::quant_q6k,
                "iq4xs" => grim_quant::quant_iq4xs,
                "iq2xs" => grim_quant::quant_iq2xs,
                "q2k" => grim_quant::quant_q2k,
                "iq3xxs" => grim_quant::quant_iq3xxs,
                "iq3s" => grim_quant::quant_iq3s,
                // IQ4_NL is a 32-weight block (18 B) format; quant_iq4nl accepts
                // any multiple of 32, so feeding it the same 256-weight slice
                // yields 8 blocks = 144 B per 256 weights, matching the
                // mmq/requant `blk_per_256 = 144` assumption.
                "iq4nl" => grim_quant::quant_iq4nl,
                _ => grim_quant::quant_q3k,
            };
            let mut all = Vec::new();
            let mut rb = 0usize;
            for r in 0..n {
                for bv in 0..k / 256 {
                    let p = quant(&w[r * k + bv * 256..r * k + (bv + 1) * 256])
                        .map_err(|e| format!("quant {name}: {e}"))?;
                    rb = p.len();
                    all.extend_from_slice(&p);
                }
            }
            (rb, all)
        }
        other => panic!("unknown fmt {other}"),
    };
    let storage = match name {
        "q4k" => Storage::KQuant(KQuantScheme::Q4K),
        "q5k" => Storage::KQuant(KQuantScheme::Q5K),
        "q6k" => Storage::KQuant(KQuantScheme::Q6K),
        "iq4xs" => Storage::KQuant(KQuantScheme::IQ4XS),
        "iq2xs" => Storage::KQuant(KQuantScheme::IQ2XS),
        "q2k" => Storage::KQuant(KQuantScheme::Q2K),
        "q3k" => Storage::KQuant(KQuantScheme::Q3K),
        "iq3xxs" => Storage::KQuant(KQuantScheme::IQ3XXS),
        "iq3s" => Storage::KQuant(KQuantScheme::IQ3S),
        "iq4nl" => Storage::KQuant(KQuantScheme::IQ4NL),
        "q8_0" => Storage::KQuant(KQuantScheme::Q80),
        "q4_0" => Storage::Block(BlockDtype::Q4_0),
        other => panic!("unknown fmt {other}"),
    };
    Ok((blk, packed, DType { arith: ArithType::F32, storage }))
}

fn qf_for(name: &str) -> Option<QuantFormat> {
    Some(match name {
        "q4k" => QuantFormat::Q4K,
        "q5k" => QuantFormat::Q5K,
        "q6k" => QuantFormat::Q6K,
        "iq4xs" => QuantFormat::Iq4Xs,
        "iq2xs" => QuantFormat::Iq2Xs,
        "q2k" => QuantFormat::Q2K,
        "q3k" => QuantFormat::Q3K,
        "iq3xxs" => QuantFormat::Iq3Xxs,
        "iq3s" => QuantFormat::Iq3S,
        "iq4nl" => QuantFormat::Iq4Nl,
        "q8_0" => QuantFormat::Q8_0,
        "q4_0" => return None,
        other => panic!("unknown fmt {other}"),
    })
}

/// Run one (fmt, m) cell: default + forced MMQ (+ synth for q4k/iq4xs).
/// Never panics — kernel failures are printed, not fatal, so one bad cell
/// cannot kill the sweep binary.
#[allow(dead_code)]
fn run_cell(
    dev: &RocmDevice,
    name: &str,
    m: usize,
    acts: &[f32],
    packed: &[u8],
    wdtype: DType,
) -> Result<(), String> {
    eprintln!("RUN_CELL RUNNING: {} m={} packed_len={}", name, m, packed.len());
    let _ = std::fs::write(
        "/tmp/run_cell_ran.txt",
        format!("RUN_CELL RUNNING: {} m={}\n", name, m),
    );
    let (n, k) = (16384usize, 4096usize);
    let wbytes = packed.len() as f64;
    let w_st = MemoryOps::from_cpu_bytes(dev, packed, &Shape::new(vec![n, k]), wdtype)
        .map_err(|e| format!("{name} weight h2d: {e}"))?;
    let qf = qf_for(name).unwrap_or(QuantFormat::Q8_0);
    // Production callers pass 2-D [m, k] activations. A 1-D [m*k] buffer makes
    // `quantized_matmul`'s k-derivation (`a.shape().dims().last()`)
    // return m*k: at m=1 that equals k by coincidence (all m=1 cells stay
    // valid), but at m>=2 every downstream kernel reads out of bounds and
    // page-faults — which first presented as "m=2 is broken in every dispatch
    // arm". Upload with the real [m, k] shape.
    let aw_st = MemoryOps::from_cpu_bytes(
        dev,
        f32_bytes(acts),
        &Shape::new(vec![m, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .map_err(|e| format!("{name} act h2d: {e}"))?;
    let aw = as_rocm(aw_st.as_ref()).unwrap();
    let bw = as_rocm(w_st.as_ref()).unwrap();
    let tf = |ms: f64| 2.0 * (m * n * k) as f64 / (ms * 1e-3) / 1e12;
    let gb = |ms: f64| wbytes / (ms * 1e-3) / 1e9;

    let run_def = |dev: &RocmDevice| -> Result<(), String> {
        dev.quantized_matmul(aw, bw, &[], qf, &Shape::new(vec![m, n]))
            .map(|(o, _h)| drop(o))
            .map_err(|e| format!("{e}"))
    };
    let def_ms = match run_def(dev) {
        Ok(()) => Some(time_ms(dev, reps_of(m), || run_def(dev).expect("def"))),
        Err(e) => {
            eprintln!("SWEEP {name} m={m}: default failed ({e})");
            None
        }
    };
    unsafe { std::env::set_var("GRIM_MMQ", "all") };
    let mmq_ms = match run_def(dev) {
        Ok(()) => Some(time_ms(dev, reps_of(m), || run_def(dev).expect("mmq"))),
        Err(e) => {
            eprintln!("SWEEP {name} m={m}: mmq failed ({e})");
            None
        }
    };
    unsafe { std::env::remove_var("GRIM_MMQ") };
    match (def_ms, mmq_ms) {
        (Some(d), Some(q)) => println!(
            "SWEEP {name:<6} m={m:<4} w={wbytes:.1}MB default {:.3}ms {:.0}GB/s {:.1}TF | mmq {:.3}ms {:.0}GB/s {:.1}TF",
            d,
            gb(d),
            tf(d),
            q,
            gb(q),
            tf(q)
        ),
        (Some(d), None) => println!(
            "SWEEP {name:<6} m={m:<4} w={wbytes:.1}MB default {:.3}ms {:.0}GB/s {:.1}TF | mmq FAILED",
            d,
            gb(d),
            tf(d)
        ),
        (None, Some(q)) => println!(
            "SWEEP {name:<6} m={m:<4} w={wbytes:.1}MB default FAILED | mmq {:.3}ms {:.0}GB/s {:.1}TF",
            q,
            gb(q),
            tf(q)
        ),
        (None, None) => println!(
            "SWEEP {name:<6} m={m:<4} w={wbytes:.1}MB BOTH FAILED{}",
            wbytes / 1048576.0,
        ),
    }
    // synth paths (f32 acts; q4k/iq4xs only)
    if name == "q4k" || name == "iq4xs" {
        let mp = m.div_ceil(4) * 4;
        let mut apad = vec![0f32; mp * k];
        apad[..acts.len()].copy_from_slice(acts);
        let ap_st = h2d_f32(dev, &apad)?;
        let o_st = alloc_f32(dev, mp * n)?;
        let a_r = as_rocm(ap_st.as_ref()).unwrap();
        let o_r = as_rocm(o_st.as_ref()).unwrap();
        let kern = if name == "q4k" {
            "grim_synth_g1_q4k_gemv"
        } else {
            "grim_synth_g1_iq4xs_gemv"
        };
        let run_synth = |dev: &RocmDevice, kern: &str| -> Result<f64, String> {
            dev.launch_synth_g1_gemv(a_r, bw, o_r, mp, n, k, kern)
                .map(|_| ())
                .map_err(|e| format!("synth {kern}: {e}"))?;
            Ok(time_ms(dev, reps_of(m), || {
                dev.launch_synth_g1_gemv(a_r, bw, o_r, mp, n, k, kern)
                    .expect("synth launch");
            }))
        };
        match run_synth(dev, kern) {
            Ok(ms) => println!(
                "SWEEP {name:<6} m={m:<4} synthG1 {:.3}ms {:.0}GB/s {:.1}TF",
                ms,
                gb(ms),
                tf(ms)
            ),
            Err(e) => println!("SWEEP {name:<6} m={m:<4} synthG1 FAILED ({e})"),
        }
        if name == "q4k" {
            let run_synth2 = |dev: &RocmDevice| -> Result<f64, String> {
                dev.launch_synth_g1_gemv(a_r, bw, o_r, mp, n, k, "grim_synth_g2_q4k_gemv_dpp")
                    .map(|_| ())
                    .map_err(|e| format!("synth2: {e}"))?;
                Ok(time_ms(dev, reps_of(m), || {
                    dev.launch_synth_g1_gemv(
                        a_r,
                        bw,
                        o_r,
                        mp,
                        n,
                        k,
                        "grim_synth_g2_q4k_gemv_dpp",
                    )
                    .expect("synth2 launch");
                }))
            };
            match run_synth2(dev) {
                Ok(ms) => println!(
                    "SWEEP {name:<6} m={m:<4} synthG2dpp {:.3}ms {:.0}GB/s {:.1}TF",
                    ms,
                    gb(ms),
                    tf(ms)
                ),
                Err(e) => println!("SWEEP {name:<6} m={m:<4} synthG2dpp FAILED ({e})"),
            }
        }
    }
    Ok(())
}

fn reps_of(m: usize) -> usize {
    if m >= 256 {
        3
    } else if m >= 64 {
        5
    } else {
        10
    }
}

macro_rules! cell {
    ($name:ident, $fmt:expr, $m:expr) => {{
        // Expands to an invoked block, NOT a nested fn: the previous form
        // defined (and never called) an inner test fn, so all 63 cells
        // "passed" in 0.00s without executing any GPU work (vacuous green).
        let Some(dev) = gpu_device() else {
            // Loud skip marker so a skipped cell is visible in the artifacts.
            let _ = std::fs::write(
                format!("/tmp/sweep_skip_{}_{}.txt", stringify!($name), stringify!($m)),
                format!(
                    "SKIP: GRIM_GPU_TEST unset, name={} m={}\n",
                    stringify!($name),
                    stringify!($m)
                ),
            );
            eprintln!(
                "SWEEP SKIP {} m={}: GRIM_GPU_TEST unset",
                stringify!($name),
                stringify!($m)
            );
            return Ok(());
        };
        let (n, k) = (16384usize, 4096usize);
        let mut rng = Lcg(0x5EED ^ ($fmt.len() as u64) ^ ($m as u64));
        let acts: Vec<f32> = (0..$m * k).map(|_| rng.next_f32()).collect();
        let w: Vec<f32> = (0..n * k).map(|_| rng.next_f32() * 0.5).collect();
        let (_blk, packed, wdtype) = pack_rows($fmt, &w, n, k, &mut rng)?;
        run_cell(&dev, $fmt, $m, &acts, &packed, wdtype)
    }};
}

#[test]
fn sweep_q4_0_m1() -> Result<(), String> {
    cell!(q4_0_m1, "q4_0", 1)
}
#[test]
fn sweep_q4_0_m2() -> Result<(), String> {
    cell!(q4_0_m2, "q4_0", 2)
}
#[test]
fn sweep_q4_0_m4() -> Result<(), String> {
    cell!(q4_0_m4, "q4_0", 4)
}
#[test]
fn sweep_q4_0_m8() -> Result<(), String> {
    cell!(q4_0_m8, "q4_0", 8)
}
#[test]
fn sweep_q4_0_m64() -> Result<(), String> {
    cell!(q4_0_m64, "q4_0", 64)
}
#[test]
fn sweep_q4_0_m256() -> Result<(), String> {
    cell!(q4_0_m256, "q4_0", 256)
}
#[test]
fn sweep_q4_0_m512() -> Result<(), String> {
    cell!(q4_0_m512, "q4_0", 512)
}
#[test]
fn sweep_q8_0_m1() -> Result<(), String> {
    cell!(q8_0_m1, "q8_0", 1)
}
#[test]
fn sweep_q8_0_m2() -> Result<(), String> {
    cell!(q8_0_m2, "q8_0", 2)
}
#[test]
fn sweep_q8_0_m4() -> Result<(), String> {
    cell!(q8_0_m4, "q8_0", 4)
}
#[test]
fn sweep_q8_0_m8() -> Result<(), String> {
    cell!(q8_0_m8, "q8_0", 8)
}
#[test]
fn sweep_q8_0_m64() -> Result<(), String> {
    cell!(q8_0_m64, "q8_0", 64)
}
#[test]
fn sweep_q8_0_m256() -> Result<(), String> {
    cell!(q8_0_m256, "q8_0", 256)
}
#[test]
fn sweep_q8_0_m512() -> Result<(), String> {
    cell!(q8_0_m512, "q8_0", 512)
}
#[test]
fn sweep_q4k_m1() -> Result<(), String> {
    cell!(q4k_m1, "q4k", 1)
}
#[test]
fn sweep_q4k_m2() -> Result<(), String> {
    cell!(q4k_m2, "q4k", 2)
}
#[test]
fn sweep_q4k_m4() -> Result<(), String> {
    cell!(q4k_m4, "q4k", 4)
}
#[test]
fn sweep_q4k_m8() -> Result<(), String> {
    cell!(q4k_m8, "q4k", 8)
}
#[test]
fn sweep_q4k_m64() -> Result<(), String> {
    cell!(q4k_m64, "q4k", 64)
}
#[test]
fn sweep_q4k_m256() -> Result<(), String> {
    cell!(q4k_m256, "q4k", 256)
}
#[test]
fn sweep_q4k_m512() -> Result<(), String> {
    cell!(q4k_m512, "q4k", 512)
}
#[test]
fn sweep_q5k_m1() -> Result<(), String> {
    cell!(q5k_m1, "q5k", 1)
}
#[test]
fn sweep_q5k_m2() -> Result<(), String> {
    cell!(q5k_m2, "q5k", 2)
}
#[test]
fn sweep_q5k_m4() -> Result<(), String> {
    cell!(q5k_m4, "q5k", 4)
}
#[test]
fn sweep_q5k_m8() -> Result<(), String> {
    cell!(q5k_m8, "q5k", 8)
}
#[test]
fn sweep_q5k_m64() -> Result<(), String> {
    cell!(q5k_m64, "q5k", 64)
}
#[test]
fn sweep_q5k_m256() -> Result<(), String> {
    cell!(q5k_m256, "q5k", 256)
}
#[test]
fn sweep_q5k_m512() -> Result<(), String> {
    cell!(q5k_m512, "q5k", 512)
}
#[test]
fn sweep_q6k_m1() -> Result<(), String> {
    cell!(q6k_m1, "q6k", 1)
}
#[test]
fn sweep_q6k_m2() -> Result<(), String> {
    cell!(q6k_m2, "q6k", 2)
}
#[test]
fn sweep_q6k_m4() -> Result<(), String> {
    cell!(q6k_m4, "q6k", 4)
}
#[test]
fn sweep_q6k_m8() -> Result<(), String> {
    cell!(q6k_m8, "q6k", 8)
}
#[test]
fn sweep_q6k_m64() -> Result<(), String> {
    cell!(q6k_m64, "q6k", 64)
}
#[test]
fn sweep_q6k_m256() -> Result<(), String> {
    cell!(q6k_m256, "q6k", 256)
}
#[test]
fn sweep_q6k_m512() -> Result<(), String> {
    cell!(q6k_m512, "q6k", 512)
}
#[test]
fn sweep_q2k_m1() -> Result<(), String> {
    cell!(q2k_m1, "q2k", 1)
}
#[test]
fn sweep_q2k_m2() -> Result<(), String> {
    cell!(q2k_m2, "q2k", 2)
}
#[test]
fn sweep_q2k_m4() -> Result<(), String> {
    cell!(q2k_m4, "q2k", 4)
}
#[test]
fn sweep_q2k_m8() -> Result<(), String> {
    cell!(q2k_m8, "q2k", 8)
}
#[test]
fn sweep_q2k_m64() -> Result<(), String> {
    cell!(q2k_m64, "q2k", 64)
}
#[test]
fn sweep_q2k_m256() -> Result<(), String> {
    cell!(q2k_m256, "q2k", 256)
}
#[test]
fn sweep_q2k_m512() -> Result<(), String> {
    cell!(q2k_m512, "q2k", 512)
}
#[test]
fn sweep_q3k_m1() -> Result<(), String> {
    cell!(q3k_m1, "q3k", 1)
}
#[test]
fn sweep_q3k_m2() -> Result<(), String> {
    cell!(q3k_m2, "q3k", 2)
}
#[test]
fn sweep_q3k_m4() -> Result<(), String> {
    cell!(q3k_m4, "q3k", 4)
}
#[test]
fn sweep_q3k_m8() -> Result<(), String> {
    cell!(q3k_m8, "q3k", 8)
}
#[test]
fn sweep_q3k_m64() -> Result<(), String> {
    cell!(q3k_m64, "q3k", 64)
}
#[test]
fn sweep_q3k_m256() -> Result<(), String> {
    cell!(q3k_m256, "q3k", 256)
}
#[test]
fn sweep_q3k_m512() -> Result<(), String> {
    cell!(q3k_m512, "q3k", 512)
}
#[test]
fn sweep_iq4xs_m1() -> Result<(), String> {
    cell!(iq4xs_m1, "iq4xs", 1)
}
#[test]
fn sweep_iq4xs_m2() -> Result<(), String> {
    cell!(iq4xs_m2, "iq4xs", 2)
}
#[test]
fn sweep_iq4xs_m4() -> Result<(), String> {
    cell!(iq4xs_m4, "iq4xs", 4)
}
#[test]
fn sweep_iq4xs_m8() -> Result<(), String> {
    cell!(iq4xs_m8, "iq4xs", 8)
}
#[test]
fn sweep_iq4xs_m64() -> Result<(), String> {
    cell!(iq4xs_m64, "iq4xs", 64)
}
#[test]
fn sweep_iq4xs_m256() -> Result<(), String> {
    cell!(iq4xs_m256, "iq4xs", 256)
}
#[test]
fn sweep_iq4xs_m512() -> Result<(), String> {
    cell!(iq4xs_m512, "iq4xs", 512)
}
#[test]
fn sweep_iq2xs_m1() -> Result<(), String> {
    cell!(iq2xs_m1, "iq2xs", 1)
}
#[test]
fn sweep_iq2xs_m2() -> Result<(), String> {
    cell!(iq2xs_m2, "iq2xs", 2)
}
#[test]
fn sweep_iq2xs_m4() -> Result<(), String> {
    cell!(iq2xs_m4, "iq2xs", 4)
}
#[test]
fn sweep_iq2xs_m8() -> Result<(), String> {
    cell!(iq2xs_m8, "iq2xs", 8)
}
#[test]
fn sweep_iq2xs_m64() -> Result<(), String> {
    cell!(iq2xs_m64, "iq2xs", 64)
}
#[test]
fn sweep_iq2xs_m256() -> Result<(), String> {
    cell!(iq2xs_m256, "iq2xs", 256)
}
#[test]
fn sweep_iq2xs_m512() -> Result<(), String> {
    cell!(iq2xs_m512, "iq2xs", 512)
}

// ---- Depth=3 cells (MTP verify window of 3 tokens => M=3) ----
// One per format so a fault isolates to a single cell. M=3 pads to Mp=4.
#[test]
fn sweep_q4_0_m3() -> Result<(), String> {
    cell!(q4_0_m3, "q4_0", 3)
}
#[test]
fn sweep_q8_0_m3() -> Result<(), String> {
    cell!(q8_0_m3, "q8_0", 3)
}
#[test]
fn sweep_q4k_m3() -> Result<(), String> {
    cell!(q4k_m3, "q4k", 3)
}
#[test]
fn sweep_q5k_m3() -> Result<(), String> {
    cell!(q5k_m3, "q5k", 3)
}
#[test]
fn sweep_q6k_m3() -> Result<(), String> {
    cell!(q6k_m3, "q6k", 3)
}
#[test]
fn sweep_q2k_m3() -> Result<(), String> {
    cell!(q2k_m3, "q2k", 3)
}
#[test]
fn sweep_q3k_m3() -> Result<(), String> {
    cell!(q3k_m3, "q3k", 3)
}
#[test]
fn sweep_iq4xs_m3() -> Result<(), String> {
    cell!(iq4xs_m3, "iq4xs", 3)
}
#[test]
fn sweep_iq2xs_m3() -> Result<(), String> {
    cell!(iq2xs_m3, "iq2xs", 3)
}

// ---- IQ3 family + IQ4_NL cells (real 3-bit formats; IQ3_XS is a llama.cpp
// file-type recipe over IQ3_S/IQ3_XXS blocks, not a distinct block format, so
// these two cover it) ----
#[test]
fn sweep_iq3xxs_m1() -> Result<(), String> {
    cell!(iq3xxs_m1, "iq3xxs", 1)
}
#[test]
fn sweep_iq3xxs_m2() -> Result<(), String> {
    cell!(iq3xxs_m2, "iq3xxs", 2)
}
#[test]
fn sweep_iq3xxs_m3() -> Result<(), String> {
    cell!(iq3xxs_m3, "iq3xxs", 3)
}
#[test]
fn sweep_iq3xxs_m4() -> Result<(), String> {
    cell!(iq3xxs_m4, "iq3xxs", 4)
}
#[test]
fn sweep_iq3xxs_m8() -> Result<(), String> {
    cell!(iq3xxs_m8, "iq3xxs", 8)
}
#[test]
fn sweep_iq3xxs_m64() -> Result<(), String> {
    cell!(iq3xxs_m64, "iq3xxs", 64)
}
#[test]
fn sweep_iq3xxs_m256() -> Result<(), String> {
    cell!(iq3xxs_m256, "iq3xxs", 256)
}
#[test]
fn sweep_iq3xxs_m512() -> Result<(), String> {
    cell!(iq3xxs_m512, "iq3xxs", 512)
}
#[test]
fn sweep_iq3s_m1() -> Result<(), String> {
    cell!(iq3s_m1, "iq3s", 1)
}
#[test]
fn sweep_iq3s_m2() -> Result<(), String> {
    cell!(iq3s_m2, "iq3s", 2)
}
#[test]
fn sweep_iq3s_m3() -> Result<(), String> {
    cell!(iq3s_m3, "iq3s", 3)
}
#[test]
fn sweep_iq3s_m4() -> Result<(), String> {
    cell!(iq3s_m4, "iq3s", 4)
}
#[test]
fn sweep_iq3s_m8() -> Result<(), String> {
    cell!(iq3s_m8, "iq3s", 8)
}
#[test]
fn sweep_iq3s_m64() -> Result<(), String> {
    cell!(iq3s_m64, "iq3s", 64)
}
#[test]
fn sweep_iq3s_m256() -> Result<(), String> {
    cell!(iq3s_m256, "iq3s", 256)
}
#[test]
fn sweep_iq3s_m512() -> Result<(), String> {
    cell!(iq3s_m512, "iq3s", 512)
}
#[test]
fn sweep_iq4nl_m1() -> Result<(), String> {
    cell!(iq4nl_m1, "iq4nl", 1)
}
#[test]
fn sweep_iq4nl_m2() -> Result<(), String> {
    cell!(iq4nl_m2, "iq4nl", 2)
}
#[test]
fn sweep_iq4nl_m3() -> Result<(), String> {
    cell!(iq4nl_m3, "iq4nl", 3)
}
#[test]
fn sweep_iq4nl_m4() -> Result<(), String> {
    cell!(iq4nl_m4, "iq4nl", 4)
}
#[test]
fn sweep_iq4nl_m8() -> Result<(), String> {
    cell!(iq4nl_m8, "iq4nl", 8)
}
#[test]
fn sweep_iq4nl_m64() -> Result<(), String> {
    cell!(iq4nl_m64, "iq4nl", 64)
}
#[test]
fn sweep_iq4nl_m256() -> Result<(), String> {
    cell!(iq4nl_m256, "iq4nl", 256)
}
#[test]
fn sweep_iq4nl_m512() -> Result<(), String> {
    cell!(iq4nl_m512, "iq4nl", 512)
}
