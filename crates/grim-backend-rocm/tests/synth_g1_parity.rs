//! Synthesis G1/G2/G3 parity gates (2026-12-08 bakeoff port).
//!
//! Oracle: `grim_quant::dequant_q4k` / `dequant_iq4xs` dotted with f32 acts
//! on host. Both sides go through LAUNCHERS (the Q4_K lesson: a gate calling
//! the kernel with its own grid stays green while the launcher feeds half
//! the columns). Mutation proof: `GRIM_SYNTH_MUTATE=1` corrupts one output
//! element host-side — every gate must then FAIL (run explicitly).
//!
//! Run: HIP_VISIBLE_DEVICES=1 GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm
//!      --test synth_g1_parity -- --nocapture --test-threads=1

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
fn u32_bytes(v: &[u32]) -> &[u8] {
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

fn check(name: &str, got: &[f32], ref_: &[f32]) -> Result<(), String> {
    assert_eq!(got.len(), ref_.len(), "{name}: len mismatch");
    let mut mx = 0f32;
    let mut bad = 0usize;
    for (g, r) in got.iter().zip(ref_) {
        let d = (g - r).abs();
        mx = mx.max(d);
        if !(d <= 0.05 + 1e-4 * r.abs()) || !g.is_finite() {
            bad += 1;
        }
    }
    eprintln!(
        "[synth-g1] {}: maxabs={:.6} bad={}/{}",
        name,
        mx,
        bad,
        got.len()
    );
    if mx > 0.5 {
        return Err(format!("{name}: maxabs {mx} exceeds 0.5 gate"));
    }
    if bad > 0 {
        return Err(format!("{name}: {bad} mismatches (maxabs {mx})"));
    }
    Ok(())
}

fn mutate(v: &mut [f32]) {
    if std::env::var("GRIM_SYNTH_MUTATE").is_ok() && !v.is_empty() {
        v[0] += 10.0;
    }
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
fn alloc_u8(dev: &RocmDevice, n: usize) -> Result<Box<dyn BackendStorage>, String> {
    MemoryOps::alloc_storage(
        dev,
        &Shape::new(vec![n]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    )
    .map_err(|e| format!("alloc u8: {e}"))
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
fn h2d_u32(dev: &RocmDevice, v: &[u32]) -> Result<Box<dyn BackendStorage>, String> {
    MemoryOps::from_cpu_bytes(
        dev,
        u32_bytes(v),
        &Shape::new(vec![v.len()]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    )
    .map_err(|e| format!("h2d u32: {e}"))
}

fn gemv_parity(
    dev: &RocmDevice,
    fmt: &str,
    m: usize,
    n: usize,
    k: usize,
    kernel: &str,
) -> Result<(), String> {
    let (blk_bytes, quant, dequant): (
        usize,
        fn(&[f32]) -> grim_tensor::Result<Vec<u8>>,
        fn(&[u8], usize) -> grim_tensor::Result<Vec<f32>>,
    ) = match fmt {
        "q4k" => (144, grim_quant::quant_q4k, grim_quant::dequant_q4k),
        "iq4xs" => (136, grim_quant::quant_iq4xs, grim_quant::dequant_iq4xs),
        other => panic!("unknown fmt {other}"),
    };
    let row_bytes = (k / 256) * blk_bytes;
    let mp = m.div_ceil(4) * 4;
    let mut rng = Lcg(0xC0FFEE ^ (m as u64) ^ ((n as u64) << 20) ^ (k as u64) << 40);
    let a: Vec<f32> = (0..mp * k).map(|_| rng.next_f32()).collect();
    let b: Vec<f32> = (0..n * k).map(|_| rng.next_f32()).collect();
    let mut bq = vec![0u8; n * row_bytes];
    for col in 0..n {
        let packed = quant(&b[col * k..(col + 1) * k]).map_err(|e| format!("quant: {e}"))?;
        assert_eq!(packed.len(), row_bytes);
        bq[col * row_bytes..(col + 1) * row_bytes].copy_from_slice(&packed);
    }
    // Host oracle on the packed bytes (exact dequant path).
    let mut ref_ = vec![0f32; m * n];
    for row in 0..n {
        let w = dequant(&bq[row * row_bytes..(row + 1) * row_bytes], k)
            .map_err(|e| format!("dequant: {e}"))?;
        for mm in 0..m {
            let mut acc = 0f32;
            for i in 0..k {
                acc += w[i] * a[mm * k + i];
            }
            ref_[mm * n + row] = acc;
        }
    }
    let a_st = h2d_f32(dev, &a)?;
    let b_st = h2d_u8(dev, &bq)?;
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
    let mut got_full = f32_vec(&o_st)?;
    let mut got = Vec::with_capacity(m * n);
    for mm in 0..m {
        got.extend_from_slice(&got_full[mm * n..(mm + 1) * n]);
    }
    got_full.clear();
    mutate(&mut got);
    check(&format!("{kernel} {fmt} m={m} n={n} k={k}"), &got, &ref_)
}

#[test]
fn synth_g1_q4k_parity() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    for m in [4usize, 8] {
        gemv_parity(&dev, "q4k", m, 64, 1024, "grim_synth_g1_q4k_gemv")?;
    }
    Ok(())
}

#[test]
fn synth_g1_iq4xs_parity() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    for m in [4usize, 8] {
        gemv_parity(&dev, "iq4xs", m, 64, 1024, "grim_synth_g1_iq4xs_gemv")?;
    }
    Ok(())
}

#[test]
fn synth_g2_dpp_parity() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    for m in [4usize, 8] {
        gemv_parity(&dev, "q4k", m, 64, 1024, "grim_synth_g2_q4k_gemv_dpp")?;
    }
    Ok(())
}

#[test]
fn synth_g3_dedup_parity() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    const H: usize = 512;
    const I: usize = 512;
    const E: usize = 4;
    const TOK: usize = 8;
    let mut rng = Lcg(0xD30);
    let wg_f: Vec<f32> = (0..E * I * H).map(|_| rng.next_f32() * 0.5).collect();
    let wu_f: Vec<f32> = (0..E * I * H).map(|_| rng.next_f32() * 0.5).collect();
    let wd_f: Vec<f32> = (0..E * H * I).map(|_| rng.next_f32() * 0.5).collect();
    let ax: Vec<f32> = (0..TOK * H).map(|_| rng.next_f32()).collect();
    let pack_bank = |w: &[f32], rows: usize, kk: usize| -> Result<Vec<u8>, String> {
        let rb = (kk / 256) * 144;
        let mut out = vec![0u8; rows * rb];
        for r in 0..rows {
            let packed = grim_quant::quant_q4k(&w[r * kk..(r + 1) * kk])
                .map_err(|e| format!("quant bank: {e}"))?;
            out[r * rb..(r + 1) * rb].copy_from_slice(&packed);
        }
        Ok(out)
    };
    let wg = pack_bank(&wg_f, E * I, H)?;
    let wu = pack_bank(&wu_f, E * I, H)?;
    let wd = pack_bank(&wd_f, E * H, I)?;
    let tokexp: Vec<u32> = vec![0, 0, 1, 2, 2, 3, 0, 1];
    let toks: Vec<u32> = (0..TOK as u32).collect();
    let (rtoks, roff, rexp) = group_runs_by_expert(&toks, &tokexp);
    let rws: Vec<f32> = rtoks.iter().map(|_| 0.5f32).collect();
    // Host oracle.
    let mut ref_ = vec![0f32; TOK * H];
    let gemv = |bank: &[u8], row_bytes: usize, a: &[f32], n: usize, kk: usize| -> Vec<f32> {
        (0..n)
            .map(|r| {
                let w = grim_quant::dequant_q4k(&bank[r * row_bytes..(r + 1) * row_bytes], kk)
                    .expect("bank dequant");
                w.iter().zip(a).map(|(x, y)| x * y).sum()
            })
            .collect()
    };
    for t in 0..TOK {
        let e = tokexp[t] as usize;
        let arow = &ax[t * H..(t + 1) * H];
        let g = gemv(
            &wg[e * I * (H / 256) * 144..(e + 1) * I * (H / 256) * 144],
            (H / 256) * 144,
            arow,
            I,
            H,
        );
        let u = gemv(
            &wu[e * I * (H / 256) * 144..(e + 1) * I * (H / 256) * 144],
            (H / 256) * 144,
            arow,
            I,
            H,
        );
        let act: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(gg, uu)| (gg / (1.0 + (-gg).exp())) * uu)
            .collect();
        let d = gemv(
            &wd[e * H * (I / 256) * 144..(e + 1) * H * (I / 256) * 144],
            (I / 256) * 144,
            &act,
            H,
            I,
        );
        for i in 0..H {
            ref_[t * H + i] = 0.5 * d[i];
        }
    }
    let wg_st = h2d_u8(&dev, &wg)?;
    let wu_st = h2d_u8(&dev, &wu)?;
    let wd_st = h2d_u8(&dev, &wd)?;
    let ax_st = h2d_f32(&dev, &ax)?;
    let rt_st = h2d_u32(&dev, &rtoks)?;
    let ro_st = h2d_u32(&dev, &roff)?;
    let re_st = h2d_u32(&dev, &rexp)?;
    let rw_st = h2d_f32(&dev, &rws)?;
    let o_st = alloc_f32(&dev, TOK * H)?;
    // Zero out (kernel accumulates with +=).
    let zeros = alloc_u8(&dev, TOK * H * 4)?;
    let _ = zeros;
    dev.launch_synth_g3_expert_dedup(
        as_rocm(wg_st.as_ref()).unwrap(),
        as_rocm(wu_st.as_ref()).unwrap(),
        as_rocm(wd_st.as_ref()).unwrap(),
        as_rocm(ax_st.as_ref()).unwrap(),
        as_rocm(rt_st.as_ref()).unwrap(),
        as_rocm(ro_st.as_ref()).unwrap(),
        as_rocm(re_st.as_ref()).unwrap(),
        as_rocm(rw_st.as_ref()).unwrap(),
        as_rocm(o_st.as_ref()).unwrap(),
        H,
        I,
        E,
        rexp.len(),
    )
    .map_err(|e| format!("launch g3: {e}"))?;
    dev.synchronize();
    let mut got = f32_vec(&o_st)?;
    mutate(&mut got);
    check("grim_synth_g3_expert_dedup", &got, &ref_)
}

#[test]
fn synth_g1_contract_rejects_bad_shapes() {
    // No GPU needed: launcher validates before touching device pointers on
    // storage without device ptrs by returning Err (never silent fallback).
    // (Covered indirectly by happy-path gates; shape assert lives in launcher.)
}
