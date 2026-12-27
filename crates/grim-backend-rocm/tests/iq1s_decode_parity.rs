//! Golden CPU-vs-GPU oracle test for `grim_dot4_iq1s_q81_moe_grouped_bank`.
//!
//! Constructs deterministic IQ1_S super-blocks (`N=16`, `K=256`, 50 bytes/sb),
//! computes the exact CPU dot-product reference using `grim_quant::IQ1S_GRID`,
//! quantizes the activation to Q8_1 on GPU, launches the grouped-bank kernel
//! via `inkling2_dot4_quant_q81_moe_grouped` with `k_top=1`, and asserts
//! close numerical agreement.

#![cfg(feature = "rocm")]

use grim_backend_rocm::{CoreTensorOps, MemoryOps, RocmDevice};
use grim_quant::IQ1S_GRID;
use grim_tensor::{DType, Shape};

const QK_K: usize = 256;
const IQ1S_SB_BYTES: usize = 50; // 2 (f16 d) + 32 (qs) + 16 (qh)
const IQ1S_DELTA: f32 = 0.125;

fn f32_to_f16_bits(v: f32) -> u16 {
    half::f16::from_f32(v).to_bits()
}

fn f16_bits_to_f32(b: u16) -> f32 {
    half::f16::from_bits(b).to_f32()
}

/// CPU golden oracle for a single IQ1_S super-block (256 weights, 50 bytes).
fn dequant_iq1s_sb(sb: &[u8], out: &mut [f32; QK_K]) {
    let d_bits = u16::from_le_bytes([sb[0], sb[1]]);
    let d = f16_bits_to_f32(d_bits);
    let qs = &sb[2..34];
    let qh_bytes = &sb[34..50];
    for ib in 0..8 {
        let qh = u16::from_le_bytes([qh_bytes[2 * ib], qh_bytes[2 * ib + 1]]);
        let dl = d * ((2 * ((qh >> 12) & 7) + 1) as f32);
        let delta = if (qh & 0x8000) != 0 {
            -IQ1S_DELTA
        } else {
            IQ1S_DELTA
        };
        for l in 0..4 {
            let gi = (qs[4 * ib + l] as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
            let gv = IQ1S_GRID[gi];
            let base = 32 * ib + 8 * l;
            for j in 0..8 {
                let g = ((gv >> (8 * j)) & 0xFF) as i8;
                out[base + j] = dl * (g as f32 + delta);
            }
        }
    }
}

fn make_iq1s_matrix(n: usize, k: usize) -> Vec<u8> {
    assert_eq!(k % QK_K, 0);
    let n_sb = k / QK_K;
    let mut data = vec![0u8; n * n_sb * IQ1S_SB_BYTES];
    let mut seed: u32 = 0x1234_5678;
    let mut next_u32 = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for r in 0..n {
        for s in 0..n_sb {
            let off = (r * n_sb + s) * IQ1S_SB_BYTES;
            let scale = 0.05 + ((next_u32() & 0xFF) as f32) / 512.0;
            let db = f32_to_f16_bits(scale).to_le_bytes();
            data[off] = db[0];
            data[off + 1] = db[1];
            for i in 0..32 {
                data[off + 2 + i] = (next_u32() & 0xFF) as u8;
            }
            for i in 0..16 {
                data[off + 34 + i] = (next_u32() & 0xFF) as u8;
            }
        }
    }
    data
}

#[test]
fn iq1s_grouped_bank_matches_cpu_oracle() {
    let rocm = RocmDevice::shared(0);
    let n = 16usize;
    let k = 256usize;
    let n_sb = k / QK_K;
    let w_bytes = make_iq1s_matrix(n, k);

    let x_f32: Vec<f32> = (0..k).map(|i| ((i as f32 * 0.13).sin()) * 1.5).collect();

    // CPU golden reference (using exact IQ1_S dequant).
    let mut y_ref = vec![0.0f32; n];
    let mut w_sb = [0.0f32; QK_K];
    for r in 0..n {
        let mut acc = 0.0f32;
        for s in 0..n_sb {
            let off = (r * n_sb + s) * IQ1S_SB_BYTES;
            dequant_iq1s_sb(&w_bytes[off..off + IQ1S_SB_BYTES], &mut w_sb);
            for j in 0..QK_K {
                acc += w_sb[j] * x_f32[s * QK_K + j];
            }
        }
        y_ref[r] = acc;
    }

    // Upload weights, activation, ids/weights/map, output buffer via public APIs.
    let w_dev = rocm
        .from_cpu_bytes(&w_bytes, &Shape::new(vec![w_bytes.len()]), DType::U8)
        .expect("upload w_dev");
    let x_dev = rocm
        .from_cpu(&x_f32, &Shape::new(vec![1, k]), DType::F32)
        .expect("upload x_dev");
    let a_q8 = rocm
        .inkling2_quantize_q8_1(x_dev.as_ref(), 1, k)
        .expect("quantize_q8_1");
    let ids_dev = rocm
        .from_cpu_bytes(&0i32.to_le_bytes(), &Shape::new(vec![1]), DType::U32)
        .expect("upload ids");
    let wts_dev = rocm
        .from_cpu(&[1.0f32], &Shape::new(vec![1]), DType::F32)
        .expect("upload wts");
    let map_dev = rocm
        .from_cpu_bytes(&0i32.to_le_bytes(), &Shape::new(vec![1]), DType::U32)
        .expect("upload map");
    let out_dev = rocm
        .zeros(&Shape::new(vec![1, n]), DType::F32)
        .expect("alloc out");

    rocm.inkling2_dot4_quant_q81_moe_grouped(
        "grim_dot4_iq1s_q81_moe_grouped_bank",
        a_q8.as_ref(),
        w_dev.as_ref(),
        ids_dev.as_ref(),
        wts_dev.as_ref(),
        map_dev.as_ref(),
        out_dev.as_ref(),
        1,
        n,
        k,
        false,
        false,
        1.0f32,
    )
    .expect("launch grim_dot4_iq1s_q81_moe_grouped_bank");
    rocm.synchronize();

    let y_gpu = out_dev.to_cpu_vec_f32().expect("readback out");
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for r in 0..n {
        let abs = (y_gpu[r] - y_ref[r]).abs();
        let rel = abs / y_ref[r].abs().max(1e-3);
        max_abs = max_abs.max(abs);
        max_rel = max_rel.max(rel);
    }
    eprintln!(
        "[iq1s_oracle] max_abs={max_abs:.6e} max_rel={max_rel:.6e} y_ref[0]={:.4} y_gpu[0]={:.4}",
        y_ref[0], y_gpu[0]
    );
    assert!(
        max_rel < 0.05,
        "IQ1_S grouped bank diverged from CPU oracle: max_abs={max_abs} max_rel={max_rel} ref={y_ref:?} gpu={y_gpu:?}"
    );
}
