//! M=3 attention window gate: one M=3 `qkv_attention` must equal three M=1
//! calls row-by-row. Row r of the M=3 call is causally at position co+r, so its
//! reference is the M=1 call with `cache_offset = co+r` and q row r.
//!
//! Run: HIP_VISIBLE_DEVICES=1 GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm
//!      --test attn_m3_window_parity --release -- --nocapture

#![allow(unused_imports)]

use grim_backend_rocm::RocmDevice;
use grim_tensor::{ArithType, AttentionOps, BackendStorage, DType, MemoryOps, Shape, Storage};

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

fn h2d(dev: &RocmDevice, v: &[f32], shape: &Shape) -> Result<Box<dyn BackendStorage>, String> {
    let bytes = unsafe {
        std::slice::from_raw_parts(
            v.as_ptr() as *const u8,
            v.len() * std::mem::size_of::<f32>(),
        )
    };
    MemoryOps::from_cpu_bytes(
        dev,
        bytes,
        shape,
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .map_err(|e| format!("h2d: {e}"))
}

/// Round-to-nearest-even f32 -> f16 bits (so K/V can be uploaded as an f16
/// arena, which is what routes attention to the split-K kernels under test).
fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let mant = x & 0x7fffff;
    let exp = ((x >> 23) & 0xff) as i32;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        return sign;
    }
    let mut m16 = mant >> 13;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (m16 & 1) == 1) {
        m16 += 1;
    }
    if m16 == 0x800 {
        let e2 = e + 1;
        if e2 >= 31 {
            return sign | 0x7c00;
        }
        return sign | (((e2 as u16) << 10) & 0x7c00);
    }
    sign | (((e as u16) << 10) & 0x7c00) | (m16 as u16)
}

fn h2d_f16(dev: &RocmDevice, v: &[f32], shape: &Shape) -> Result<Box<dyn BackendStorage>, String> {
    let bits: Vec<u16> = v.iter().map(|&x| f32_to_f16(x)).collect();
    let bytes = unsafe {
        std::slice::from_raw_parts(
            bits.as_ptr() as *const u8,
            bits.len() * std::mem::size_of::<u16>(),
        )
    };
    MemoryOps::from_cpu_bytes(
        dev,
        bytes,
        shape,
        DType {
            arith: ArithType::F16,
            storage: Storage::Native,
        },
    )
    .map_err(|e| format!("h2d f16: {e}"))
}

fn run_case(seq: usize) -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    let (nh, nkv, hd) = (8usize, 2usize, 128usize);
    let kv = 64usize;
    let co = (kv - seq) as u32;
    let mut rng = Lcg(0xA773 ^ seq as u64);
    let q: Vec<f32> = (0..seq * nh * hd).map(|_| rng.next_f32()).collect();
    let k: Vec<f32> = (0..kv * nkv * hd).map(|_| rng.next_f32()).collect();
    let v: Vec<f32> = (0..kv * nkv * hd).map(|_| rng.next_f32()).collect();

    let q_st = h2d(&dev, &q, &Shape::new(vec![seq, nh * hd]))?;
    let k_st = h2d_f16(&dev, &k, &Shape::new(vec![kv, nkv * hd]))?;
    let v_st = h2d_f16(&dev, &v, &Shape::new(vec![kv, nkv * hd]))?;
    let out_shape = Shape::new(vec![seq, nh * hd]);
    let (o, h) = dev
        .qkv_attention(
            q_st.as_ref(),
            k_st.as_ref(),
            v_st.as_ref(),
            nkv,
            kv,
            co,
            None,
            &out_shape,
            None,
            None,
        )
        .map_err(|e| format!("m={seq} launch: {e}"))?;
    h.synchronize().map_err(|e| format!("sync: {e}"))?;
    let got = o.to_cpu_vec_f32().map_err(|e| format!("d2h: {e}"))?;

    let mut worst = 0f32;
    for r in 0..seq {
        let qr: Vec<f32> = q[r * nh * hd..(r + 1) * nh * hd].to_vec();
        let qr_st = h2d(&dev, &qr, &Shape::new(vec![1, nh * hd]))?;
        let out1 = Shape::new(vec![1, nh * hd]);
        let (o1, h1) = dev
            .qkv_attention(
                qr_st.as_ref(),
                k_st.as_ref(),
                v_st.as_ref(),
                nkv,
                co as usize + r + 1,
                co + r as u32,
                None,
                &out1,
                None,
                None,
            )
            .map_err(|e| format!("m=1 row {r} launch: {e}"))?;
        h1.synchronize().map_err(|e| format!("sync1: {e}"))?;
        let refr = o1.to_cpu_vec_f32().map_err(|e| format!("d2h1: {e}"))?;
        for i in 0..nh * hd {
            let d = (got[r * nh * hd + i] - refr[i]).abs() / refr[i].abs().max(1e-3);
            worst = worst.max(d);
        }
    }
    // Non-vacuous: the reference must not be all-zero.
    let nz = got.iter().filter(|x| x.abs() > 0.0).count();
    assert!(
        nz > 0,
        "M={seq} output is all zero - the gate would be vacuous"
    );
    // Tight f16-KV gate: with causal kv_len = co + r + 1 on the M=1 reference,
    // real split-K vs M=1 error is ~4e-7..6e-7 across M=2..4. (The previous
    // 5e-2 tolerance hid a test bug that passed full `kv` to the M=1 reference,
    // letting row 0 attend to future KV rows.)
    const TOL: f32 = 1e-5;
    println!("attn M={seq} vs {seq}x M=1: worst rel {worst:.3e} (tol {TOL:.1e})");
    assert!(
        worst <= TOL,
        "M={seq} attention differs from {seq}x M=1 by {worst:.3e} (> {TOL:.1e})"
    );

    // Negative-control mutant: perturb row 0's causal kv_len by +1 (attending
    // to one future KV row) and prove the gate catches it.
    let q0: Vec<f32> = q[..nh * hd].to_vec();
    let q0_st = h2d(&dev, &q0, &Shape::new(vec![1, nh * hd]))?;
    let out1 = Shape::new(vec![1, nh * hd]);
    let (o_mut, h_mut) = dev
        .qkv_attention(
            q0_st.as_ref(),
            k_st.as_ref(),
            v_st.as_ref(),
            nkv,
            co as usize + 2,
            co + 1,
            None,
            &out1,
            None,
            None,
        )
        .map_err(|e| format!("mutant m=1 row 0 launch: {e}"))?;
    h_mut.synchronize().map_err(|e| format!("sync mut: {e}"))?;
    let mut_ref = o_mut.to_cpu_vec_f32().map_err(|e| format!("d2h mut: {e}"))?;
    let mut mut_worst = 0.0f32;
    for i in 0..nh * hd {
        let d = (got[i] - mut_ref[i]).abs() / mut_ref[i].abs().max(1e-3);
        mut_worst = mut_worst.max(d);
    }
    println!(
        "attn M={seq} mutant (row0 kv_len+1): worst rel {mut_worst:.3e} (must > {TOL:.1e} and > {worst:.3e})"
    );
    assert!(
        mut_worst > TOL && mut_worst > worst * 2.0,
        "negative-control mutant (row0 kv_len+1) was not caught: mut={mut_worst:.3e} ref={worst:.3e} tol={TOL:.1e}"
    );
    Ok(())
}

#[test]
fn attn_m2_matches_2x_m1() -> Result<(), String> {
    run_case(2)
}

#[test]
fn attn_m3_matches_3x_m1() -> Result<(), String> {
    run_case(3)
}

#[test]
fn attn_m4_matches_4x_m1() -> Result<(), String> {
    run_case(4)
}
