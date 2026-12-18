#![cfg(feature = "rocm")]
//! Zero-LDS register-direct WMMA m16n64 MMQ family: bitwise parity against
//! the LDS MMQ engine kernel plus a same-session benchmark at decode shapes.
//!
//! Both arms are compiled standalone through `launch_from_source` so the test
//! never depends on the aggregate JIT unit (and never on unrelated kernels):
//! - the m16n64 arm is the slice of `kernels::dot_gemv::KERNEL_SOURCE` between
//!   the M16N64_FAMILY markers,
//! - the LDS reference arm is `mmq_rdna::mmq_bench_source` for the same format
//!   at the engine's production decode tile (32x64).
//!
//! Parity is BITWISE: the m16n64 kernel must reproduce the LDS kernel's f32
//! epilogue exactly (same scale application, same min/zero term, same K
//! accumulation order), so the comparison is on f32 bit patterns.
//!
//! Run:
//!   flock /tmp/grim-gpu-bench.lock -c \
//!     'GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!        --test wmma_m16n64_family -- --nocapture --test-threads=1'

#[path = "common/mod.rs"]
mod common;

use grim_backend_rocm::kernels::mmq_rdna::{MmqFormat, mmq_bench_source};
use grim_backend_rocm::{HipDim3, RocmDevice, as_rocm};
use grim_tensor::{ArithType, BackendStorage, DType, KQuantScheme, MemoryOps, Shape, Storage};
use std::ffi::c_void;

type TestResult<R = ()> = Result<R, Box<dyn std::error::Error + Send + Sync>>;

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

/// Host Q8_1 packing (36 B per 32 codes: f16 d, f16 sum, 32 i8 codes). The
/// kernels only consume the bytes, so the gate does not depend on the device
/// quantizer (and therefore on the aggregate JIT unit).
fn make_q81(a: &[f32], m: usize, k: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(m * (k / 32) * 36);
    for r in 0..m {
        for b in 0..(k / 32) {
            let x = &a[r * k + b * 32..][..32];
            let amax = x.iter().fold(0f32, |acc, v| acc.max(v.abs()));
            let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
            let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
            let mut codes = [0i8; 32];
            let mut s = 0i32;
            for i in 0..32 {
                let q = (x[i] * inv).round().clamp(-127.0, 127.0) as i8;
                codes[i] = q;
                s += q as i32;
            }
            out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            out.extend_from_slice(&half::f16::from_f32(s as f32).to_le_bytes());
            out.extend(codes.iter().map(|&c| c as u8));
        }
    }
    out
}

fn f32_vec(t: &Box<dyn BackendStorage>) -> Result<Vec<f32>, String> {
    Ok(as_rocm(t.as_ref())
        .map_err(|e| e.to_string())?
        .copy_to_host()
        .map_err(|e| format!("copy_to_host: {e}"))?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn quantize(tag: &str, vals: &[f32]) -> Result<Vec<u8>, String> {
    let r = match tag {
        "q6k" => grim_quant::quant_q6k(vals),
        "q3k" => grim_quant::quant_q3k(vals),
        "q2k" => grim_quant::quant_q2k(vals),
        "iq3xxs" => grim_quant::quant_iq3xxs(vals),
        "iq3s" => grim_quant::quant_iq3s(vals),
        other => return Err(format!("no host quantizer for {other}")),
    };
    r.map_err(|e| format!("quant {tag}: {e}"))
}

/// The IQ3_S host quantizer never sets the qh high index bit on random data
/// (measured: all 8 qh bytes zero over 20 blocks), so the gate forces it:
/// without this the 9th grid-index bit is not exercised at all.
fn force_high_index_bits(tag: &str, packed: &mut [u8]) {
    if tag == "iq3s" {
        for blk in packed.chunks_exact_mut(110) {
            for i in 0..8 {
                blk[66 + i] |= 0xA5;
            }
        }
    }
}

/// The m16n64 family slice of the production kernel source. The markers keep
/// the slice self-contained (shared prelude + Q8_1 macros only), so it is the
/// shipped text that gets gated, not a copy.
fn family_source() -> &'static str {
    let src = grim_backend_rocm::kernels::dot_gemv::KERNEL_SOURCE;
    let begin = src
        .find("// M16N64_FAMILY_BEGIN")
        .unwrap_or_else(|| panic!("M16N64_FAMILY_BEGIN marker missing"));
    let end = src
        .find("// M16N64_FAMILY_END")
        .unwrap_or_else(|| panic!("M16N64_FAMILY_END marker missing"));
    &src[begin..end]
}

/// IQ codebook constants the family's unpack needs, emitted from the host
/// tables (the same text the aggregate TU gets from its IQ source). Emitted
/// unconditionally: one standalone source carries every kernel of the family
/// slice, so every constant any of them references must be present.
fn tables_source() -> String {
    use grim_quant::iq_tables as t;
    let mut s = String::new();
    s.push_str(&format!(
        "__constant__ unsigned int IQ3S_GRID[{}] = {{\n",
        t::IQ3S_GRID.len()
    ));
    for v in t::IQ3S_GRID.iter() {
        s.push_str(&format!("0x{v:08x}u,"));
    }
    s.push_str("\n};\n");
    s
}

fn dev_prelude() -> &'static str {
    grim_backend_rocm::kernels::shared_device_fns::KERNEL_SOURCE
}

/// Source for the LDS MMQ engine arm (32x64 tile) of one format.
/// `mmq_bench_source` already carries the shared device prelude.
fn lds_source(fmt: MmqFormat) -> String {
    format!(
        "{}\n{}",
        tables_source(),
        mmq_bench_source(&[fmt], &[(32, 64)])
    )
}

/// Source for the register-direct m16n64 arm.
fn m16n64_source() -> String {
    format!(
        "#define GRIM_Q8_1_BLOCK_SIZE 32\n#define GRIM_Q8_1_BYTES 36\n{}\n{}\n{}",
        dev_prelude(),
        tables_source(),
        family_source()
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_src(
    dev: &RocmDevice,
    src: &str,
    entry: &str,
    grid: (u32, u32),
    act: &grim_backend_rocm::RocmStorage,
    wq: &grim_backend_rocm::RocmStorage,
    out: &grim_backend_rocm::RocmStorage,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), String> {
    let mut aptr = act.device_ptr_u64().ok_or("act has no device ptr")?;
    let mut bptr = wq.device_ptr_u64().ok_or("weights have no device ptr")?;
    let mut cptr = out.device_ptr_u64().ok_or("output has no device ptr")?;
    let mut mm = m as i32;
    let mut nn = n as i32;
    let mut kk = k as i32;
    let mut args = [
        &mut aptr as *mut u64 as *mut c_void,
        &mut bptr as *mut u64 as *mut c_void,
        &mut cptr as *mut u64 as *mut c_void,
        &mut mm as *mut i32 as *mut c_void,
        &mut nn as *mut i32 as *mut c_void,
        &mut kk as *mut i32 as *mut c_void,
    ];
    dev.launch_from_source(
        src,
        entry,
        HipDim3::new(grid.0, grid.1, 1),
        HipDim3::new(128, 1, 1),
        &mut args,
    )
    .map(|_| ())
    .map_err(|e| e.to_string())
}

struct Case {
    tag: &'static str,
    scheme: KQuantScheme,
    fmt: MmqFormat,
    m16n64: &'static str,
    /// Grid order of the m16n64 kernel: true = M tile fastest (blockIdx.x).
    m_first: bool,
}

/// One row per format whose m16n64 kernel has landed.
const CASES: &[Case] = &[
    Case {
        tag: "q6k",
        scheme: KQuantScheme::Q6K,
        fmt: MmqFormat::Q6K,
        m16n64: "grim_mmq_q6k_q81_wmma_iu8_m16n64",
        m_first: true,
    },
    Case {
        tag: "q3k",
        scheme: KQuantScheme::Q3K,
        fmt: MmqFormat::Q3K,
        m16n64: "grim_mmq_q3k_q81_wmma_iu8_m16n64",
        m_first: true,
    },
    // IQ3_XXS was implemented and gate-tested on 2026-12-17: bitwise parity
    // held and it beat the LDS 32x64 kernel 1.37-1.92x at three shapes, but
    // m=27/N=17408 measured 0.95x (and 0.92x in an earlier session): at m=27
    // the 16-row tile re-reads all weights for the second M tile while the
    // 32-row LDS tile does not. Reverted per the >=5% gate; a 32-row variant
    // would recover it.
    // Q2_K was implemented and gate-tested on 2026-12-17: bitwise parity held,
    // but the bench lost the >=5% gate (m16n64 vs LDS 32x64: 1.23x / 1.11x at
    // N=5120, 0.88x / 0.42x at N=17408). Q2_K's unpack is cheap, so the kernel
    // is pure weight traffic, and a 16-row tile re-reads all weights per extra
    // M tile (m=27 -> two). Reverted; do not re-add without a 32-row tile.
    Case {
        tag: "iq3s",
        scheme: KQuantScheme::IQ3S,
        fmt: MmqFormat::IQ3S,
        m16n64: "grim_mmq_iq3s_q81_wmma_iu8_m16n64",
        m_first: true,
    },
];

/// Decode shapes from the latency plan: two M values x two projection Ns.
const SHAPES: &[(usize, usize, usize)] = &[
    (16, 5120, 5120),
    (27, 5120, 5120),
    (16, 17408, 5120),
    (27, 17408, 5120),
];

#[test]
fn iq_codebook_bytes_are_nonzero() {
    // grim_m16_sign_apply negates a code byte as (g ^ 0xFF) + 1; a zero code
    // byte would carry into the neighbouring byte of the packed dword.
    for (name, vals) in [
        ("IQ3XXS_GRID", &grim_quant::iq_tables::IQ3XXS_GRID[..]),
        ("IQ3S_GRID", &grim_quant::iq_tables::IQ3S_GRID[..]),
    ] {
        for v in vals {
            for b in v.to_le_bytes() {
                assert_ne!(
                    b, 0,
                    "{name} has a zero code byte: the sign-apply SWAR would carry"
                );
            }
        }
    }
}

#[test]
fn m16n64_bitwise_parity_and_bench() -> TestResult {
    let Some(dev) = gpu_device() else {
        println!("GPU tests disabled.");
        return Ok(());
    };
    let mut rng = Lcg(0x5EED_1234);

    for case in CASES {
        let tag = case.tag;
        let lds_entry = format!("grim_mmq_{tag}_wmma_32x64");
        let src_lds = lds_source(case.fmt);
        let src_new = m16n64_source();
        for &(m, n, k) in SHAPES {
            let w_f32: Vec<f32> = (0..n * k).map(|_| rng.next_f32()).collect();
            let mut packed = quantize(tag, &w_f32)?;
            force_high_index_bits(tag, &mut packed);
            let w_st = MemoryOps::from_cpu_bytes(
                &dev,
                &packed,
                &Shape::new(vec![n, k]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::KQuant(case.scheme),
                },
            )?;

            let a_vals: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
            let q81_host = make_q81(&a_vals, m, k);
            let q81_len = q81_host.len();
            let q81_st = MemoryOps::from_cpu_bytes(
                &dev,
                &q81_host,
                &Shape::new(vec![q81_len]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )?;
            let alloc_out = || {
                MemoryOps::alloc_storage(
                    &dev,
                    &Shape::new(vec![m * n]),
                    DType {
                        arith: ArithType::F32,
                        storage: Storage::Native,
                    },
                )
            };
            let out_ref = alloc_out()?;
            let out_new = alloc_out()?;
            let (act, wq, o_ref, o_new) = (
                as_rocm(q81_st.as_ref()).unwrap(),
                as_rocm(w_st.as_ref()).unwrap(),
                as_rocm(out_ref.as_ref()).unwrap(),
                as_rocm(out_new.as_ref()).unwrap(),
            );
            let lds_grid = ((n as u32).div_ceil(64), (m as u32).div_ceil(32));
            let new_grid = if case.m_first {
                ((m as u32).div_ceil(16), (n as u32).div_ceil(64))
            } else {
                ((n as u32).div_ceil(64), (m as u32).div_ceil(16))
            };
            let run_lds = || {
                launch_src(
                    &dev, &src_lds, &lds_entry, lds_grid, act, wq, o_ref, m, n, k,
                )
            };
            let run_new = || {
                launch_src(
                    &dev,
                    &src_new,
                    case.m16n64,
                    new_grid,
                    act,
                    wq,
                    o_new,
                    m,
                    n,
                    k,
                )
            };

            // Warm both arms (first launch pays the hipRTC compile).
            run_lds()?;
            run_new()?;
            dev.synchronize();

            // Parity: bitwise over the whole [m, n] output.
            run_lds()?;
            run_new()?;
            dev.synchronize();
            let r = f32_vec(&out_ref)?;
            let v = f32_vec(&out_new)?;
            let mut n_diff = 0usize;
            let mut max_abs = 0.0f32;
            for (a, b) in r.iter().zip(v.iter()) {
                if a.to_bits() != b.to_bits() {
                    n_diff += 1;
                    max_abs = max_abs.max((a - b).abs());
                }
            }
            assert_eq!(
                n_diff,
                0,
                "{tag} m={m} n={n} k={k}: {n_diff}/{} values differ bitwise (max |diff| {max_abs:e})",
                r.len()
            );

            // Bench: min-of-samples protocol (docs/benchmarks.md).
            let t_lds = common::time_min_us_default(|| run_lds().unwrap(), || dev.synchronize());
            let t_new = common::time_min_us_default(|| run_new().unwrap(), || dev.synchronize());
            let working_set = packed.len() + q81_len + m * n * 4;
            println!(
                "[{tag}] m={m:2} n={n:5} k={k} ws={:.1}MB | lds_32x64={:.1}us m16n64={:.1}us ratio={:.3}x",
                working_set as f64 / 1e6,
                t_lds,
                t_new,
                t_lds / t_new
            );
        }
    }
    Ok(())
}
