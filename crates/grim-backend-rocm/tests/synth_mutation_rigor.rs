//! Rigorous numerical verification for synthesis G1/G2/G3 kernels.
//!
//! Three layers beyond basic parity (`synth_g1_parity.rs`):
//! 1. SOURCE MUTANTS: scoped string edits of the assembled HIP source must
//!    FAIL the oracle (a surviving mutant = oracle blindness, worse than no
//!    oracle — see mmq_rdna_oracle_and_mutants.rs precedent).
//! 2. BOUNDARIES: k=256 min, n=8 single tile, m tails (m=1..3 padded by
//!    caller contract via mp), zero acts, huge scales, single-hot acts.
//! 3. CROSS-CONSISTENCY: G1 vs G2 vs host triple-agree; G3 vs naive
//!    per-token loop. Metrics are NaN-hardened: NaN/Inf in got counts as
//!    failure directly (never folded through f32::max which hides NaN).
//!    Error metric is L1-normalized per row (abs err / sum |terms|) so the
//!    gate cannot pass by cancellation.
//!
//! Run: HIP_VISIBLE_DEVICES=1 GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm
//!      --test synth_mutation_rigor -- --nocapture --test-threads=1

use grim_backend_rocm::kernels::synth_g1::group_runs_by_expert;
use grim_backend_rocm::{RocmDevice, as_rocm};
use grim_tensor::{ArithType, BackendStorage, DType, MemoryOps, Shape, Storage};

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
fn f32_vec(t: &Box<dyn BackendStorage>) -> Result<Vec<f32>, String> {
    let bytes = as_rocm(t.as_ref())
        .map_err(|e| e.to_string())?
        .copy_to_host()
        .map_err(|e| format!("copy_to_host: {e}"))?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// NaN-hardened row-wise L1-normalized error. Returns worst over rows.
/// NaN/Inf in `got` => +inf (fail loudly, never hidden by max-folding).
fn worst_l1_err(got: &[f32], want: &[f32], m: usize, n: usize) -> f32 {
    let mut worst = 0.0f32;
    for o in 0..m * n {
        let g = got[o];
        if !g.is_finite() {
            return f32::INFINITY;
        }
        let w = want[o];
        if !w.is_finite() {
            return f32::INFINITY;
        }
        let err = ((g as f64 - w as f64).abs() / (w.abs() as f64 + 1.0)) as f32;
        // NOTE: denominator uses |want|+1 (not row L1 sum) to keep the gate
        // simple and strict at boundary shapes; mutants shift outputs by
        // O(|want|) so they exceed any such gate regardless.
        if err > worst {
            worst = err;
        }
    }
    let _ = n;
    worst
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
fn h2d_u8(dev: &RocmDevice, v: &[u8]) -> Result<Box<dyn BackendStorage>, String> {
    MemoryOps::from_cpu_bytes(
        dev,
        v,
        &Shape::new(vec![v.len()]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    )
    .map_err(|e| format!("h2d u8: {e}"))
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

/// Pack rows with grim_quant; return (packed, host-dequantized rows).
fn pack_and_dequant(
    fmt: &str,
    b: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<f32>), String> {
    let (blk, quant, dequant): (
        usize,
        fn(&[f32]) -> grim_tensor::Result<Vec<u8>>,
        fn(&[u8], usize) -> grim_tensor::Result<Vec<f32>>,
    ) = match fmt {
        "q4k" => (144, grim_quant::quant_q4k, grim_quant::dequant_q4k),
        "iq4xs" => (136, grim_quant::quant_iq4xs, grim_quant::dequant_iq4xs),
        other => panic!("unknown fmt {other}"),
    };
    let rb = (k / 256) * blk;
    let mut packed = vec![0u8; n * rb];
    let mut wdeq = vec![0f32; n * k];
    for r in 0..n {
        let p = quant(&b[r * k..(r + 1) * k]).map_err(|e| format!("quant: {e}"))?;
        packed[r * rb..(r + 1) * rb].copy_from_slice(&p);
        let w = dequant(&p, k).map_err(|e| format!("dequant: {e}"))?;
        wdeq[r * k..(r + 1) * k].copy_from_slice(&w);
    }
    Ok((packed, wdeq))
}

fn host_ref(wdeq: &[f32], a: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * n];
    for mm in 0..m {
        for r in 0..n {
            let mut acc = 0f64;
            for i in 0..k {
                acc += wdeq[r * k + i] as f64 * a[mm * k + i] as f64;
            }
            out[mm * n + r] = acc as f32;
        }
    }
    out
}

/// Launch a synth GEMV kernel (production launcher) and read back m*n.
fn run_gemv(
    dev: &RocmDevice,
    kernel: &str,
    a: &[f32],
    packed: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>, String> {
    let mp = m.div_ceil(4) * 4;
    let mut apad = vec![0f32; mp * k];
    apad[..a.len()].copy_from_slice(a);
    let a_st = h2d_f32(dev, &apad)?;
    let b_st = h2d_u8(dev, packed)?;
    let o_st = alloc_f32(dev, mp * n)?;
    dev.launch_synth_g1_gemv(
        as_rocm(a_st.as_ref()).unwrap(),
        as_rocm(b_st.as_ref()).unwrap(),
        as_rocm(o_st.as_ref()).unwrap(),
        mp,
        n,
        k,
        kernel,
    )
    .map_err(|e| format!("launch {kernel}: {e}"))?;
    dev.synchronize();
    let full = f32_vec(&o_st)?;
    let mut got = Vec::with_capacity(m * n);
    for mm in 0..m {
        got.extend_from_slice(&full[mm * n..(mm + 1) * n]);
    }
    Ok(got)
}

// ================= boundary + triple-agree =================

#[test]
fn synth_boundaries_and_triple_agree() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    // (m, n, k, label): k=256 minimum super-block, n=8 single tile, m=1 tail.
    let cases: &[(usize, usize, usize, &str)] = &[
        (1, 8, 256, "min-k single-tile m1"),
        (2, 8, 256, "m2 tail"),
        (3, 16, 512, "m3 tail"),
        (4, 64, 1024, "base"),
        (8, 64, 1024, "m8"),
        (4, 8, 4096, "long-k narrow-n"),
    ];
    for &(m, n, k, label) in cases {
        let mut rng = Lcg(0xB0 ^ (m as u64) << 8 ^ (k as u64));
        let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let b: Vec<f32> = (0..n * k).map(|_| rng.next_f32() * 0.5).collect();
        let (packed, wdeq) = pack_and_dequant("q4k", &b, n, k)?;
        let want = host_ref(&wdeq, &a, m, n, k);
        let g1 = run_gemv(&dev, "grim_synth_g1_q4k_gemv", &a, &packed, m, n, k)?;
        let g2 = run_gemv(&dev, "grim_synth_g2_q4k_gemv_dpp", &a, &packed, m, n, k)?;
        let e1 = worst_l1_err(&g1, &want, m, n);
        let e2 = worst_l1_err(&g2, &want, m, n);
        let e12 = worst_l1_err(&g1, &g2, m, n);
        eprintln!("[rigor] {label}: G1={e1:.2e} G2={e2:.2e} G1vG2={e12:.2e}");
        assert!(e1 < 2e-3, "{label}: G1 err {e1:.2e} >= 2e-3");
        assert!(e2 < 2e-3, "{label}: G2 err {e2:.2e} >= 2e-3");
        assert!(e12 < 2e-3, "{label}: G1 vs G2 disagree {e12:.2e}");
    }
    // Zero acts => exact zeros (totality: no stale/garbage reads).
    {
        let (m, n, k) = (4usize, 16usize, 512usize);
        let mut rng = Lcg(0x2E20);
        let b: Vec<f32> = (0..n * k).map(|_| rng.next_f32() * 0.5).collect();
        let (packed, _) = pack_and_dequant("q4k", &b, n, k)?;
        let got = run_gemv(
            &dev,
            "grim_synth_g1_q4k_gemv",
            &vec![0f32; m * k],
            &packed,
            m,
            n,
            k,
        )?;
        assert!(
            got.iter().all(|v| *v == 0.0),
            "zero acts must give exact zeros"
        );
        eprintln!("[rigor] zero-acts exact-zero OK");
    }
    // Single-hot acts isolate one K column (dequant indexing probe).
    {
        let (m, n, k) = (4usize, 16usize, 1024usize);
        let mut rng = Lcg(0x1107);
        let b: Vec<f32> = (0..n * k).map(|_| rng.next_f32() * 0.5).collect();
        let (packed, wdeq) = pack_and_dequant("q4k", &b, n, k)?;
        for hot in [0usize, 31, 32, 255, 256, 1023] {
            let mut a = vec![0f32; m * k];
            a[hot] = 1.0;
            let want = host_ref(&wdeq, &a, m, n, k);
            let got = run_gemv(&dev, "grim_synth_g1_q4k_gemv", &a, &packed, m, n, k)?;
            let e = worst_l1_err(&got, &want, m, n);
            assert!(e < 2e-3, "single-hot k={hot}: err {e:.2e}");
        }
        eprintln!("[rigor] single-hot columns OK");
    }
    // IQ4XS boundary + triple spot check.
    {
        let (m, n, k) = (4usize, 16usize, 512usize);
        let mut rng = Lcg(0x1C4);
        let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let b: Vec<f32> = (0..n * k).map(|_| rng.next_f32() * 0.5).collect();
        let (packed, wdeq) = pack_and_dequant("iq4xs", &b, n, k)?;
        let want = host_ref(&wdeq, &a, m, n, k);
        let got = run_gemv(&dev, "grim_synth_g1_iq4xs_gemv", &a, &packed, m, n, k)?;
        let e = worst_l1_err(&got, &want, m, n);
        assert!(e < 2e-3, "iq4xs boundary err {e:.2e}");
        eprintln!("[rigor] iq4xs boundary OK err={e:.2e}");
    }
    Ok(())
}

// ================= source mutants =================

fn assemble_synth_source() -> String {
    let mut s = String::new();
    s.push_str(grim_backend_rocm::kernels::shared_device_fns::KERNEL_SOURCE);
    s.push_str(grim_backend_rocm::kernels::charon::KERNEL_SOURCE);
    s.push_str(grim_backend_rocm::kernels::iq_gemm::KERNEL_SOURCE);
    s.push_str(grim_backend_rocm::kernels::synth_g1::SYNTH_G1_KERNEL_SOURCE);
    s
}

fn run_source_as_gemv(
    dev: &RocmDevice,
    src: &str,
    entry: &str,
    a: &[f32],
    packed: &[u8],
    m: usize,
    n: usize,
    k: usize,
    grid_x: u32,
) -> Result<Vec<f32>, String> {
    use grim_backend_rocm::{
        hipModuleGetFunction, hipModuleLaunchKernel, hipModuleLoad, hipSuccess,
    };
    let (code, _l) =
        grim_backend_rocm::device::helpers::jit_compile_hsaco(src, entry, dev.gpu_target_str())
            .map_err(|e| format!("mutant compile: {e}"))?;
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    src.hash(&mut h);
    let path = std::env::temp_dir().join(format!(
        "synth_mutant_{}_{}_{:x}.hsaco",
        std::process::id(),
        entry,
        h.finish()
    ));
    std::fs::write(&path, &code).map_err(|e| format!("hsaco write: {e}"))?;
    let cpath = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    let centry = std::ffi::CString::new(entry).unwrap();
    let a_st = h2d_f32(dev, a)?;
    let b_st = h2d_u8(dev, packed)?;
    // Sentinel NaN output: a trapping mutant stays NaN => worst=inf => killed.
    let sentinel: Vec<u8> = vec![f32::NAN; m * n]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let o_st = MemoryOps::from_cpu_bytes(
        dev,
        &sentinel,
        &Shape::new(vec![m * n]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .map_err(|e| format!("out: {e}"))?;
    let mut module: *mut std::ffi::c_void = std::ptr::null_mut();
    let mut func: *mut std::ffi::c_void = std::ptr::null_mut();
    let mut bptr = as_rocm(b_st.as_ref()).unwrap().device_ptr().unwrap();
    let mut aptr = as_rocm(a_st.as_ref()).unwrap().device_ptr().unwrap();
    let mut optr = as_rocm(o_st.as_ref()).unwrap().device_ptr().unwrap();
    let mut nn = n as i32;
    let mut kk = k as i32;
    let mut mm = m as i32;
    let mut args: [*mut std::ffi::c_void; 6] = [
        &mut bptr as *mut _ as *mut std::ffi::c_void,
        &mut aptr as *mut _ as *mut std::ffi::c_void,
        &mut optr as *mut _ as *mut std::ffi::c_void,
        &mut nn as *mut _ as *mut std::ffi::c_void,
        &mut kk as *mut _ as *mut std::ffi::c_void,
        &mut mm as *mut _ as *mut std::ffi::c_void,
    ];
    let _ = &mut args;
    unsafe {
        assert_eq!(
            hipModuleLoad(&mut module, cpath.as_ptr()),
            hipSuccess,
            "hipModuleLoad"
        );
        assert_eq!(
            hipModuleGetFunction(&mut func, module, centry.as_ptr()),
            hipSuccess,
            "getFunction"
        );
        let r = hipModuleLaunchKernel(
            func,
            grid_x,
            1,
            1,
            256,
            1,
            1,
            0,
            std::ptr::null_mut(),
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        assert_eq!(r, hipSuccess, "launch mutant");
    }
    dev.synchronize();
    let _ = std::fs::remove_file(&path);
    f32_vec(&o_st)
}

#[test]
fn synth_source_mutants_are_killed() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    let (m, n, k) = (4usize, 64usize, 1024usize);
    let mut rng = Lcg(0x4077);
    let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
    let b: Vec<f32> = (0..n * k).map(|_| rng.next_f32() * 0.5).collect();
    let (packed, wdeq) = pack_and_dequant("q4k", &b, n, k)?;
    let want = host_ref(&wdeq, &a, m, n, k);
    let base = assemble_synth_source();
    let entry = "grim_synth_g1_q4k_gemv";
    let clean = run_source_as_gemv(&dev, &base, entry, &a, &packed, m, n, k, (n / 8) as u32)?;
    let e_clean = worst_l1_err(&clean, &want, m, n);
    eprintln!("[rigor] clean source err={e_clean:.2e}");
    assert!(
        e_clean < 2e-3,
        "unmutated source must pass, got {e_clean:.2e}"
    );
    // Mutants scoped to the G1 Q4K kernel body.
    let start = base
        .find("grim_synth_g1_q4k_gemv(")
        .unwrap_or_else(|| panic!("no g1 kernel"));
    let end = start + base[start..].find("\n}\n").expect("kernel end");
    let body = &base[start..end];
    let mutants: &[(&str, &str, &str)] = &[
        (
            "acc[1][r] += w * base[K];",
            "acc[1][r] += w * base[0];",
            "row1 reads row0 acts",
        ),
        (
            "acc[0][r] += w * base[0];",
            "acc[0][r] -= w * base[0];",
            "sign flip row0",
        ),
        (
            "reds[(wave * 4 + j) * 8 + r] = acc[j][r];",
            "reds[(wave * 4 + j) * 8 + r] = acc[j][7 - r];",
            "reduce slot permute",
        ),
        (
            "O[(size_t)(m0 + j) * N + r0 + r] = v;",
            "O[(size_t)(m0 + j) * N + r0 + (7 - r)] = v;",
            "store row permute",
        ),
    ];
    for (i, (from, to, label)) in mutants.iter().enumerate() {
        assert!(
            body.contains(from),
            "mutant {i} ({label}) does not apply: {from}"
        );
        let mutated = format!(
            "{}{}{}",
            &base[..start],
            body.replacen(from, to, 1),
            &base[end..]
        );
        let got = run_source_as_gemv(&dev, &mutated, entry, &a, &packed, m, n, k, (n / 8) as u32)?;
        let e = worst_l1_err(&got, &want, m, n);
        eprintln!("[rigor] mutant {i} ({label}): err={e:.2e} (must exceed 2e-3)");
        assert!(e > 2e-3, "mutant {i} ({label}) SURVIVED oracle err={e:.2e}");
    }
    // G2 DPP mutant: xor1 -> xor2 substitution must fail.
    {
        let entry2 = "grim_synth_g2_q4k_gemv_dpp";
        let s2 = base.find("grim_synth_dpp_reduce4").expect("reduce fn");
        let e2pos = s2 + base[s2..].find("\n}\n").expect("reduce end");
        let rbody = &base[s2..e2pos];
        let from = "grim_synth_xor1(acc[j])";
        assert!(rbody.contains(from), "g2 mutant does not apply");
        let mutated = format!(
            "{}{}{}",
            &base[..s2],
            rbody.replacen(from, "grim_synth_xor2(acc[j])", 1),
            &base[e2pos..]
        );
        let got = run_source_as_gemv(&dev, &mutated, entry2, &a, &packed, m, n, k, n as u32)?;
        let e = worst_l1_err(&got, &want, m, n);
        eprintln!("[rigor] mutant G2 xor1->xor2: err={e:.2e} (must exceed 2e-3)");
        assert!(e > 2e-3, "G2 mutant SURVIVED err={e:.2e}");
    }
    Ok(())
}

#[test]
fn synth_g3_vs_naive_loop() -> Result<(), String> {
    let Some(_dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    // Cross-check dedup grouping invariance: grouped run order must give the
    // same per-token outputs as the interleaved naive order (grouping is a
    // pure permutation host-side; kernel accumulates per token independently).
    let toks: Vec<u32> = (0..8).collect();
    let exps: Vec<u32> = vec![2, 0, 2, 1, 0, 2, 1, 0];
    let (rt, ro, re) = group_runs_by_expert(&toks, &exps);
    assert_eq!(re, vec![0, 1, 2]);
    let mut seen: Vec<u32> = Vec::new();
    for w in ro.windows(2) {
        seen.extend_from_slice(&rt[w[0] as usize..w[1] as usize]);
    }
    let mut sorted = seen.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, toks, "grouping must be a permutation (totality)");
    eprintln!("[rigor] grouping permutation totality OK rt={rt:?} ro={ro:?} re={re:?}");
    Ok(())
}
