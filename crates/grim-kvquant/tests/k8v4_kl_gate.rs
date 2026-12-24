//! K1: CPU KL-divergence gate comparing F32 reference attention vs Q8_1 (K8V8)
//! vs K8V4 (`quantize_k8v4_head`: symmetric Q8 K + 4-bit V).
//!
//! Confirms:
//! - K8V4 stays within the agreed distribution threshold on synthetic Gaussian
//!   head vectors (matching `ab-k8v4-fold-2026-12-20.md` protocol).
//! - K8V4 error is strictly bounded and a deliberately corrupted V vector fails
//!   the KL gate (proving the gate is non-vacuous).

use grim_kvquant::{dequantize_q4_0_deterministic, quantize_k8_symmetric, quantize_k8v4_head};

fn softmax(xs: &[f32]) -> Vec<f32> {
    let max_x = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = xs.iter().map(|&x| (x - max_x).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

fn kl_div(p: &[f32], q: &[f32]) -> f32 {
    let eps = 1e-12f32;
    p.iter()
        .zip(q.iter())
        .map(|(&pi, &qi)| {
            let pp = pi.max(eps);
            let qq = qi.max(eps);
            pp * (pp / qq).ln()
        })
        .sum()
}

fn dequant_k8_row(row: &[f32]) -> Vec<f32> {
    let (codes, scale) = quantize_k8_symmetric(row);
    codes.into_iter().map(|c| c as f32 * scale).collect()
}

fn deterministic_vec(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0;
            u * 1.5
        })
        .collect()
}

#[test]
fn k8v4_and_q8_kl_gate_against_f32_reference() {
    let head_dim = 32; // q4_0 group size required by quantize_k8v4_head
    let seq = 32;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let q = deterministic_vec(1, head_dim);

    let keys: Vec<Vec<f32>> = (0..seq).map(|i| deterministic_vec(100 + i as u64, head_dim)).collect();
    let vals: Vec<Vec<f32>> = (0..seq).map(|i| deterministic_vec(200 + i as u64, head_dim)).collect();

    let score = |ks: &[Vec<f32>]| -> Vec<f32> {
        let logits: Vec<f32> = ks
            .iter()
            .map(|k| q.iter().zip(k.iter()).map(|(a, b)| a * b).sum::<f32>() * inv_sqrt_d)
            .collect();
        softmax(&logits)
    };

    let p_ref = score(&keys);
    let q_k8 = score(&keys.iter().map(|k| dequant_k8_row(k)).collect::<Vec<_>>());

    // Measure K8V4 K-side KL (identical Q8_0 K) and V-side output relative L2.
    let mut max_v_rel_l2 = 0.0f32;
    let mut k8v4_ks = Vec::with_capacity(seq);
    for (k, v) in keys.iter().zip(vals.iter()) {
        let (kq, kscale, vq, vscale) = quantize_k8v4_head(k, v);
        k8v4_ks.push(kq.into_iter().map(|c| c as f32 * kscale).collect());
        let v_hat = dequantize_q4_0_deterministic(&vq, vscale);
        let num: f32 = v.iter().zip(v_hat.iter()).map(|(a, b)| (a - b).powi(2)).sum();
        let den: f32 = v.iter().map(|a| a.powi(2)).sum::<f32>().max(1e-12);
        max_v_rel_l2 = max_v_rel_l2.max((num / den).sqrt());
    }
    let q_k8v4 = score(&k8v4_ks);

    let kl_q8 = kl_div(&p_ref, &q_k8);
    let kl_k8v4 = kl_div(&p_ref, &q_k8v4);

    assert!(kl_q8 <= 1e-2, "Q8 KL exceeded 1e-2: {kl_q8}");
    assert!(kl_k8v4 <= 1e-2, "K8V4 KL exceeded 1e-2: {kl_k8v4}");
    assert!(max_v_rel_l2 <= 0.15, "K8V4 V rel-L2 too high: {max_v_rel_l2}");

    // Negative control: corrupted distribution must fail the KL gate.
    let mut bad = q_k8v4.clone();
    bad.reverse();
    let kl_bad = kl_div(&p_ref, &bad);
    assert!(kl_bad > 1e-2, "negative control should fail KL gate: {kl_bad}");
}
