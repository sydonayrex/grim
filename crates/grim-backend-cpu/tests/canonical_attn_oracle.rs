//! Golden oracle & bit-identity tests for canonical 1024-key chunked attention.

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

#[test]
fn mutation_kill_empty_keys_and_extreme_score_shift_across_chunks() {
    let dk = 4;
    let dv = 4;
    let q = [1.0f32; 4];
    // n_keys == 0 -> all zeros, no NaN/Inf.
    let empty = canonical_attn_row(&q, &[], &[], 0, dk, dv, 0.5);
    assert_eq!(empty, vec![0.0f32; dv]);

    // 1025 keys: chunk 0 has scores ~ -100, chunk 1 (pos 1024) has score ~ +100.
    // Kills missing `m_new` shift in `merge_chunk_partials` (would overflow exp(+100) to Inf/NaN).
    let n_keys = 1025;
    let mut k = vec![-25.0f32; n_keys * dk];
    let mut v = vec![0.0f32; n_keys * dv];
    for d in 0..dk {
        k[1024 * dk + d] = 25.0;
    }
    for d in 0..dv {
        v[1024 * dv + d] = 7.5;
    }
    let out = canonical_attn_row(&q, &k, &v, n_keys, dk, dv, 1.0);
    for d in 0..dv {
        assert!(out[d].is_finite() && (out[d] - 7.5).abs() < 1e-4, "got {}", out[d]);
    }
}

#[test]
fn hw3_cpu_device_strict_qkv_attention_0_ulp_causal_prefill_vs_decode_and_gqa_kill() {
    use grim_backend_cpu::{CpuDevice, CpuStorage};
    use grim_tensor::{AttentionOps, DType, Shape};

    unsafe { std::env::set_var("GRIM_DETERMINISM", "strict") };
    let dev = CpuDevice::new();
    let num_heads = 4;
    let num_kv_heads = 2; // GQA group = 2 (kills h % n_kv tiled bug)
    let head_dim = 8;
    let seq_len = 6;
    let kv_seq_len = 6;

    let mut s: u64 = 0x5EED_3333_0000_0001;
    let mut next_f32 = || -> f32 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (((s & 0xFFFF) as f32) / 32768.0) - 1.0
    };
    let q_data: Vec<f32> = (0..(seq_len * num_heads * head_dim)).map(|_| next_f32()).collect();
    let k_data: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim)).map(|_| next_f32()).collect();
    let v_data: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim)).map(|_| next_f32()).collect();

    let q_st = CpuStorage::new(q_data.clone(), Shape::new(vec![seq_len, num_heads, head_dim]), DType::F32);
    let k_st = CpuStorage::new(k_data.clone(), Shape::new(vec![kv_seq_len, num_kv_heads, head_dim]), DType::F32);
    let v_st = CpuStorage::new(v_data.clone(), Shape::new(vec![kv_seq_len, num_kv_heads, head_dim]), DType::F32);

    let (prefill_out, _) = dev
        .qkv_attention(
            &q_st,
            &k_st,
            &v_st,
            num_kv_heads,
            kv_seq_len,
            0,
            None,
            &Shape::new(vec![seq_len, num_heads, head_dim]),
            None,
            None,
        )
        .expect("strict causal prefill");
    let prefill_vec = prefill_out.to_cpu_vec_f32().expect("to_vec");

    // Compare every prefill row r against single-token decode at kv_seq_len = r + 1: MUST be 0-ULP!
    for r in 0..seq_len {
        let q1 = CpuStorage::new(
            q_data[r * num_heads * head_dim..(r + 1) * num_heads * head_dim].to_vec(),
            Shape::new(vec![1, num_heads, head_dim]),
            DType::F32,
        );
        let (dec_out, _) = dev
            .qkv_attention(
                &q1,
                &k_st,
                &v_st,
                num_kv_heads,
                r + 1,
                r as u32,
                None,
                &Shape::new(vec![1, num_heads, head_dim]),
                None,
                None,
            )
            .expect("strict decode");
        let dec_vec = dec_out.to_cpu_vec_f32().expect("to_vec");
        let pre_slice = &prefill_vec[r * num_heads * head_dim..(r + 1) * num_heads * head_dim];
        for i in 0..dec_vec.len() {
            assert_eq!(
                pre_slice[i].to_bits(),
                dec_vec[i].to_bits(),
                "0-ULP mismatch at row={r} elem={i}"
            );
        }
    }
    // The flat arena contract (2-D out_shape, packed K/V) must take the same
    // canonical path bit-for-bit.
    let q_flat = CpuStorage::new(q_data.clone(), Shape::new(vec![seq_len, num_heads * head_dim]), DType::F32);
    let k_flat = CpuStorage::new(k_data.clone(), Shape::new(vec![kv_seq_len, num_kv_heads * head_dim]), DType::F32);
    let v_flat = CpuStorage::new(v_data.clone(), Shape::new(vec![kv_seq_len, num_kv_heads * head_dim]), DType::F32);
    let (flat_out, _) = dev
        .qkv_attention(
            &q_flat, &k_flat, &v_flat, num_kv_heads, kv_seq_len, 0, None,
            &Shape::new(vec![seq_len, num_heads * head_dim]), None, None,
        )
        .expect("flat arena under strict");
    let flat_vec = flat_out.to_cpu_vec_f32().expect("to_vec");
    for i in 0..prefill_vec.len() {
        assert_eq!(
            prefill_vec[i].to_bits(),
            flat_vec[i].to_bits(),
            "flat arena must match the 3-D contract bit-for-bit at {i}"
        );
    }
    unsafe { std::env::remove_var("GRIM_DETERMINISM") };
}
