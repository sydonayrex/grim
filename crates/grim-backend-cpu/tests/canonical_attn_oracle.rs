//! Golden oracle & bit-identity tests for openset P1.2 canonical 1024-key chunked attention.

use grim_backend_cpu::canonical_attn::{canonical_attn_batch, canonical_attn_row};

fn naive_f64_oracle(q: &[f32], k: &[f32], v: &[f32], n_keys: usize, dk: usize, dv: usize, scale: f32) -> Vec<f32> {
    let mut scores = vec![0.0f64; n_keys];
    let mut max_s = f64::NEG_INFINITY;
    for pos in 0..n_keys {
        let mut dot = 0.0f64;
        for d in 0..dk {
            dot += (q[d] as f64) * (k[pos * dk + d] as f64);
        }
        let s = dot * (scale as f64);
        scores[pos] = s;
        if s > max_s {
            max_s = s;
        }
    }
    let mut sum_p = 0.0f64;
    let mut out = vec![0.0f64; dv];
    for pos in 0..n_keys {
        let p = (scores[pos] - max_s).exp();
        sum_p += p;
        for d in 0..dv {
            out[d] += p * (v[pos * dv + d] as f64);
        }
    }
    out.into_iter().map(|x| (x / sum_p) as f32).collect()
}

#[test]
fn golden_oracle_f64_parity_and_0_ulp_batch_vs_decode_identity() {
    let dk = 16;
    let dv = 16;
    let m = 4;
    let scale = 1.0 / (dk as f32).sqrt();

    let mut s: u64 = 0x5EED_1024_0000_0001;
    let mut next_f32 = || -> f32 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (((s & 0xFFFF) as f32) / 32768.0) - 1.0
    };

    for n_keys in [37usize, 1024, 2100] {
        let q: Vec<f32> = (0..(m * dk)).map(|_| next_f32()).collect();
        let k: Vec<f32> = (0..(n_keys * dk)).map(|_| next_f32()).collect();
        let v: Vec<f32> = (0..(n_keys * dv)).map(|_| next_f32()).collect();

        let batched = canonical_attn_batch(&q, &k, &v, m, n_keys, dk, dv, scale);
        for r in 0..m {
            let single = canonical_attn_row(&q[r * dk..(r + 1) * dk], &k, &v, n_keys, dk, dv, scale);
            let slice = &batched[r * dv..(r + 1) * dv];
            // 0 ULP bit-identical!
            for d in 0..dv {
                assert_eq!(
                    slice[d].to_bits(),
                    single[d].to_bits(),
                    "0-ULP mismatch at n_keys={n_keys} row={r} d={d}"
                );
            }
            // Matches independent f64 scalar golden oracle.
            let oracle = naive_f64_oracle(&q[r * dk..(r + 1) * dk], &k, &v, n_keys, dk, dv, scale);
            for d in 0..dv {
                assert!(
                    (single[d] - oracle[d]).abs() < 1e-5,
                    "oracle diff at n_keys={n_keys} row={r} d={d}: got={} oracle={}",
                    single[d],
                    oracle[d]
                );
            }
        }
    }
}
