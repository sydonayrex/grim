use super::common::*;

#[cfg(test)]
mod tests {
    use super::*;
    use grim_tensor::dtype::{ArithType, DType, Storage as DTypeStorage};
    use grim_tensor::{AttentionOps, CoreTensorOps, MemoryOps, RopeConfig, Shape};

    /// Deterministic pseudo-random f32 values in [-0.5, 0.5).
    fn pseudo_random(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 9) as f32 / 8_388_608.0) - 0.5
            })
            .collect()
    }

    fn assert_close(label: &str, actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        let mut worst = 0.0f32;
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = (a - e).abs();
            worst = worst.max(diff);
            assert!(
                diff <= tol,
                "{label}[{i}]: got {a}, want {e} (|diff| = {diff} > {tol})"
            );
        }
        println!("{label}: max abs delta = {worst:e} (tol {tol})");
    }

    #[test]
    fn test_cuda_qkv_attention_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let num_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 64;
        let steps = 3;
        let kv_len = 5;
        let cache_offset = 2;

        let q: Vec<f32> = (0..steps * num_heads * head_dim)
            .map(|i| (i as f32 * 0.01).sin())
            .collect();
        let k: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.02).cos())
            .collect();
        let v: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.03).sin())
            .collect();

        let q_shape = Shape::new(vec![steps, num_heads, head_dim]);
        let kv_shape = Shape::new(vec![kv_len, num_kv_heads, head_dim]);
        let out_shape = Shape::new(vec![steps, num_heads * head_dim]);

        let q_s = dev.from_cpu(&q, &q_shape, DType::F32).unwrap();
        let k_s = dev.from_cpu(&k, &kv_shape, DType::F32).unwrap();
        let v_s = dev.from_cpu(&v, &kv_shape, DType::F32).unwrap();

        let (out_s, _) = dev
            .qkv_attention(
                q_s.as_ref(),
                k_s.as_ref(),
                v_s.as_ref(),
                num_kv_heads,
                kv_len,
                cache_offset,
                None,
                &out_shape,
                None,
                None,
            )
            .unwrap();

        let actual = out_s.to_cpu_vec_f32().unwrap();

        // CPU reference calculation:
        let scale = 1.0 / (head_dim as f32).sqrt();
        let kv_stride = num_kv_heads * head_dim;
        for t in 0..steps {
            for h in 0..num_heads {
                let kvh = (h * num_kv_heads) / num_heads;
                let causal_limit = cache_offset as usize + t;
                let mut scores = Vec::new();
                for t2 in 0..=causal_limit.min(kv_len - 1) {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q[t * num_heads * head_dim + h * head_dim + d]
                            * k[t2 * kv_stride + kvh * head_dim + d];
                    }
                    scores.push(dot * scale);
                }
                let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let sum: f32 = scores.iter().map(|s| (s - mx).exp()).sum();
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for (i, s) in scores.iter().enumerate() {
                        acc += ((s - mx).exp() / sum) * v[i * kv_stride + kvh * head_dim + d];
                    }
                    let idx = t * num_heads * head_dim + h * head_dim + d;
                    assert!(
                        (actual[idx] - acc).abs() < 1e-4,
                        "Mismatch at t={t}, h={h}, d={d}: got {}, want {}",
                        actual[idx],
                        acc
                    );
                }
            }
        }
    }

    /// Tree-mask ancestry exactly as the kernel walks it: a node attends to
    /// itself, its parent chain, and everything below `cache_offset`.
    fn tree_is_ancestor(j: usize, i: usize, parents: &[u32]) -> bool {
        if j == i {
            return true;
        }
        let mut curr = i;
        while curr > 0 {
            curr = parents[curr] as usize;
            if curr == j {
                return true;
            }
        }
        false
    }

    /// `tree_attention` vs naive masked attention for a 3-node draft tree
    /// (root, sibling, grandchild) over a 5-token cached prefix, batch of 2.
    #[test]
    fn test_cuda_tree_attention_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (batch, heads, kv_heads, head_dim) = (2usize, 4usize, 2usize, 32usize);
        let cache_offset = 5usize;
        // Node 0 is the root; 1 is a child of 0; 2 is a child of 1.
        let parents: [u32; 3] = [0, 0, 1];
        let tree_len = parents.len();
        let kv_seq_len = cache_offset + tree_len;

        let q = pseudo_random(batch * tree_len * heads * head_dim, 0x71);
        let k = pseudo_random(batch * kv_seq_len * kv_heads * head_dim, 0x72);
        let v = pseudo_random(batch * kv_seq_len * kv_heads * head_dim, 0x73);
        let parents_bytes: Vec<u8> = parents.iter().flat_map(|p| p.to_le_bytes()).collect();

        let q_s = dev
            .from_cpu(
                &q,
                &Shape::new(vec![batch, tree_len, heads, head_dim]),
                DType::F32,
            )
            .unwrap();
        let k_s = dev
            .from_cpu(
                &k,
                &Shape::new(vec![batch, kv_seq_len, kv_heads, head_dim]),
                DType::F32,
            )
            .unwrap();
        let v_s = dev
            .from_cpu(
                &v,
                &Shape::new(vec![batch, kv_seq_len, kv_heads, head_dim]),
                DType::F32,
            )
            .unwrap();
        let p_s = dev
            .from_cpu_bytes(&parents_bytes, &Shape::new(vec![tree_len]), DType::U32)
            .unwrap();

        let out_shape = Shape::new(vec![batch, tree_len, heads, head_dim]);
        let (out, h) = dev
            .tree_attention(
                q_s.as_ref(),
                k_s.as_ref(),
                v_s.as_ref(),
                p_s.as_ref(),
                kv_heads,
                kv_seq_len,
                cache_offset as u32,
                &out_shape,
            )
            .unwrap();
        h.synchronize().unwrap();
        let got = out.to_cpu_vec_f32().unwrap();

        // Independent naive reference in f64.
        let scale = 1.0f64 / (head_dim as f64).sqrt();
        let mut want = vec![0.0f32; batch * tree_len * heads * head_dim];
        for bi in 0..batch {
            for i in 0..tree_len {
                for hh in 0..heads {
                    let kvh = hh * kv_heads / heads;
                    let attended: Vec<usize> = (0..kv_seq_len)
                        .filter(|&j| {
                            j < cache_offset || tree_is_ancestor(j - cache_offset, i, &parents)
                        })
                        .collect();
                    let mut scores = Vec::with_capacity(attended.len());
                    for &j in &attended {
                        let mut dot = 0.0f64;
                        for d in 0..head_dim {
                            dot += q[((bi * tree_len + i) * heads + hh) * head_dim + d] as f64
                                * k[((bi * kv_seq_len + j) * kv_heads + kvh) * head_dim + d] as f64;
                        }
                        scores.push(dot * scale);
                    }
                    let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let sum: f64 = exps.iter().sum();
                    for d in 0..head_dim {
                        let mut acc = 0.0f64;
                        for (t, &j) in attended.iter().enumerate() {
                            acc += exps[t] / sum
                                * v[((bi * kv_seq_len + j) * kv_heads + kvh) * head_dim + d] as f64;
                        }
                        want[((bi * tree_len + i) * heads + hh) * head_dim + d] = acc as f32;
                    }
                }
            }
        }
        assert_close("tree_attention", &got, &want, 1e-4);
    }

    /// Direct host transcription of the decode kernel's no-W_UV contract:
    /// latent-space softmax attention over packed `[seq, rank + rope_d]` rows.
    #[allow(clippy::too_many_arguments)]
    fn ref_mla_decode(
        q_nope: &[f32],
        q_pe: &[f32],
        packed_kv: &[f32],
        num_heads: usize,
        rank: usize,
        rope_d: usize,
        seq_len: usize,
        inv_sqrt_d: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; num_heads * rank];
        for h in 0..num_heads {
            let mut scores = Vec::with_capacity(seq_len);
            for j in 0..seq_len {
                let base = j * (rank + rope_d);
                let mut dot = 0.0f64;
                for d in 0..rank {
                    dot += (q_nope[h * rank + d] * packed_kv[base + d]) as f64;
                }
                for d in 0..rope_d {
                    dot += (q_pe[h * rope_d + d] * packed_kv[base + rank + d]) as f64;
                }
                scores.push(dot as f32 * inv_sqrt_d);
            }
            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for d in 0..rank {
                let mut acc = 0.0f64;
                for (j, e) in exps.iter().enumerate() {
                    acc += (*e as f64) * packed_kv[j * (rank + rope_d) + d] as f64;
                }
                out[h * rank + d] = (acc / sum as f64) as f32;
            }
        }
        out
    }

    /// `mla_absorbed_decode_scaled` honours the caller's scale (a non-default
    /// denominator), the default `mla_absorbed_decode` uses 1/sqrt(rank+rope),
    /// and the W_UV projection path matches its host definition.
    #[test]
    fn test_cuda_mla_absorbed_decode_scaled_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (num_heads, rank, rope_d, seq_len) = (2usize, 32usize, 16usize, 64usize);
        let q_nope = pseudo_random(num_heads * rank, 11);
        let q_pe = pseudo_random(num_heads * rope_d, 23);
        let packed_kv = pseudo_random(seq_len * (rank + rope_d), 37);

        let q_nope_t = dev
            .from_cpu(&q_nope, &Shape::new(vec![num_heads, rank]), DType::F32)
            .unwrap();
        let q_pe_t = dev
            .from_cpu(&q_pe, &Shape::new(vec![num_heads, rope_d]), DType::F32)
            .unwrap();
        let kv_t = dev
            .from_cpu(
                &packed_kv,
                &Shape::new(vec![seq_len, rank + rope_d]),
                DType::F32,
            )
            .unwrap();

        // 1. Scaled path with a non-default denominator: 1/sqrt(rank), not
        //    1/sqrt(rank + rope).
        let inv_sqrt_d = 1.0f32 / (rank as f32).sqrt();
        let out = dev
            .zeros(&Shape::new(vec![num_heads, rank]), DType::F32)
            .unwrap();
        dev.mla_absorbed_decode_scaled(
            q_nope_t.as_ref(),
            q_pe_t.as_ref(),
            kv_t.as_ref(),
            None,
            out.as_ref(),
            num_heads,
            rank,
            rope_d,
            rank,
            seq_len,
            0,
            0,
            inv_sqrt_d,
        )
        .unwrap()
        .synchronize()
        .unwrap();
        let got = out.to_cpu_vec_f32().unwrap();
        let want = ref_mla_decode(
            &q_nope, &q_pe, &packed_kv, num_heads, rank, rope_d, seq_len, inv_sqrt_d,
        );
        assert_close("mla_absorbed_decode_scaled", &got, &want, 1e-4);

        // 2. Unscaled entry point equals the kernel default 1/sqrt(rank + rope).
        let out_def = dev
            .zeros(&Shape::new(vec![num_heads, rank]), DType::F32)
            .unwrap();
        dev.mla_absorbed_decode(
            q_nope_t.as_ref(),
            q_pe_t.as_ref(),
            kv_t.as_ref(),
            None,
            out_def.as_ref(),
            num_heads,
            rank,
            rope_d,
            rank,
            seq_len,
            0,
            0,
        )
        .unwrap()
        .synchronize()
        .unwrap();
        let default_scale = 1.0f32 / ((rank + rope_d) as f32).sqrt();
        let want_def = ref_mla_decode(
            &q_nope,
            &q_pe,
            &packed_kv,
            num_heads,
            rank,
            rope_d,
            seq_len,
            default_scale,
        );
        assert_close(
            "mla_absorbed_decode(default scale)",
            &out_def.to_cpu_vec_f32().unwrap(),
            &want_def,
            1e-4,
        );

        // 3. W_UV projection: out[h, v] = sum_c w_uv[h, v, c] * latent[h, c].
        let v_head_dim = 16usize;
        let w_uv = pseudo_random(num_heads * v_head_dim * rank, 41);
        let w_uv_t = dev
            .from_cpu(
                &w_uv,
                &Shape::new(vec![num_heads, v_head_dim, rank]),
                DType::F32,
            )
            .unwrap();
        let proj = dev
            .zeros(&Shape::new(vec![num_heads, v_head_dim]), DType::F32)
            .unwrap();
        dev.mla_absorbed_decode_scaled(
            q_nope_t.as_ref(),
            q_pe_t.as_ref(),
            kv_t.as_ref(),
            Some(w_uv_t.as_ref()),
            proj.as_ref(),
            num_heads,
            rank,
            rope_d,
            v_head_dim,
            seq_len,
            0,
            v_head_dim * rank,
            inv_sqrt_d,
        )
        .unwrap()
        .synchronize()
        .unwrap();
        let got_proj = proj.to_cpu_vec_f32().unwrap();
        let mut want_proj = vec![0.0f32; num_heads * v_head_dim];
        for h in 0..num_heads {
            for vv in 0..v_head_dim {
                let mut acc = 0.0f64;
                for c in 0..rank {
                    acc += w_uv[h * v_head_dim * rank + vv * rank + c] as f64
                        * want[h * rank + c] as f64;
                }
                want_proj[h * v_head_dim + vv] = acc as f32;
            }
        }
        assert_close(
            "mla_absorbed_decode_scaled(W_UV)",
            &got_proj,
            &want_proj,
            1e-4,
        );
    }

    /// `mla_absorbed_prefill` vs a direct host implementation of its definition
    /// across query-block/cache geometries, including warm-cache causality.
    #[test]
    fn test_cuda_mla_absorbed_prefill_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };

        // (q_len, num_heads, rank, rope_d, q_abs_offset, kv_len)
        let cases: [(usize, usize, usize, usize, usize, usize); 4] = [
            (5, 4, 128, 16, 4, 9),  // warm cache: queries sit mid-cache
            (1, 8, 64, 8, 6, 7),    // single query against a warm cache
            (3, 2, 256, 32, 0, 11), // query block shorter than the cache
            (2, 2, 512, 64, 0, 2),  // two items per thread at rank 512
        ];

        for (case, &(q_len, num_heads, rank, rope_d, q_abs_offset, kv_len)) in
            cases.iter().enumerate()
        {
            let q_absorbed = pseudo_random(q_len * num_heads * rank, 11 + case as u32);
            let q_rope = pseudo_random(q_len * num_heads * rope_d, 23 + case as u32);
            let kv_cache = pseudo_random(kv_len * (rank + rope_d), 37 + case as u32);
            let inv_sqrt_d = 1.0f32 / ((rank + rope_d) as f32).sqrt();

            let qa = dev
                .from_cpu(
                    &q_absorbed,
                    &Shape::new(vec![q_len, num_heads, rank]),
                    DType::F32,
                )
                .unwrap();
            let qr = dev
                .from_cpu(
                    &q_rope,
                    &Shape::new(vec![q_len, num_heads, rope_d]),
                    DType::F32,
                )
                .unwrap();
            let kv = dev
                .from_cpu(
                    &kv_cache,
                    &Shape::new(vec![kv_len, rank + rope_d]),
                    DType::F32,
                )
                .unwrap();
            let out = dev
                .zeros(&Shape::new(vec![q_len, num_heads, rank]), DType::F32)
                .unwrap();

            dev.mla_absorbed_prefill(
                qa.as_ref(),
                qr.as_ref(),
                kv.as_ref(),
                out.as_ref(),
                q_len,
                num_heads,
                rank,
                rope_d,
                q_abs_offset,
                kv_len,
                inv_sqrt_d,
            )
            .unwrap()
            .synchronize()
            .unwrap();
            let got = out.to_cpu_vec_f32().unwrap();

            // Independent naive reference (f64 softmax over the causal range).
            let mut want = vec![0.0f32; q_len * num_heads * rank];
            for qi in 0..q_len {
                for h in 0..num_heads {
                    let qh = qi * num_heads + h;
                    let last = (q_abs_offset + qi + 1).min(kv_len);
                    let mut scores = Vec::with_capacity(last);
                    for j in 0..last {
                        let base = j * (rank + rope_d);
                        let mut dot = 0.0f64;
                        for c in 0..rank {
                            dot += q_absorbed[qh * rank + c] as f64 * kv_cache[base + c] as f64;
                        }
                        for r in 0..rope_d {
                            dot +=
                                q_rope[qh * rope_d + r] as f64 * kv_cache[base + rank + r] as f64;
                        }
                        scores.push(dot as f32 * inv_sqrt_d);
                    }
                    let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for c in 0..rank {
                        let mut acc = 0.0f64;
                        for (j, e) in exps.iter().enumerate() {
                            acc += (*e as f64) * kv_cache[j * (rank + rope_d) + c] as f64;
                        }
                        want[qh * rank + c] = (acc / sum as f64) as f32;
                    }
                }
            }
            assert_close(
                &format!(
                    "mla_absorbed_prefill q_len={q_len} heads={num_heads} rank={rank} off={q_abs_offset} kv={kv_len}"
                ),
                &got,
                &want,
                1e-4,
            );
        }
    }

    /// `rerope` un-rotates from the old positions and re-rotates to the new
    /// ones, matching a direct host reference for both pairing conventions.
    #[test]
    fn test_cuda_rerope_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (b, s, d) = (2usize, 3usize, 8usize);
        let base = 10000.0f32;
        let half = d / 2;
        let old_pos = vec![0u32, 1, 2];
        let new_pos = vec![3u32, 5, 9];
        let k = pseudo_random(b * s * d, 0x5A);
        let shape = Shape::new(vec![b, s, d]);

        for interleaved in [true, false] {
            let cfg = RopeConfig {
                interleaved,
                ..RopeConfig::new(d, base)
            };
            let k_s = dev.from_cpu(&k, &shape, DType::F32).unwrap();
            let (out, h) = dev
                .rerope(k_s.as_ref(), &old_pos, &new_pos, &cfg, &shape)
                .unwrap();
            h.synchronize().unwrap();
            let got = out.to_cpu_vec_f32().unwrap();

            // Independent f64 transcription: inverse rotate at old, forward
            // rotate at new.
            let mut want = k.clone();
            for bi in 0..b {
                for si in 0..s {
                    let p_old = old_pos[si] as f64;
                    let p_new = new_pos[si] as f64;
                    let base_idx = (bi * s + si) * d;
                    for i in 0..half {
                        let freq = 1.0 / (base as f64).powf((2 * i) as f64 / d as f64);
                        let old_cos = (p_old * freq).cos();
                        let old_sin = (p_old * freq).sin();
                        let new_cos = (p_new * freq).cos();
                        let new_sin = (p_new * freq).sin();
                        let (a1, a2) = if interleaved {
                            (base_idx + 2 * i, base_idx + 2 * i + 1)
                        } else {
                            (base_idx + i, base_idx + half + i)
                        };
                        let k1 = k[a1] as f64;
                        let k2 = k[a2] as f64;
                        let k1_orig = k1 * old_cos + k2 * old_sin;
                        let k2_orig = -k1 * old_sin + k2 * old_cos;
                        want[a1] = (k1_orig * new_cos - k2_orig * new_sin) as f32;
                        want[a2] = (k2_orig * new_cos + k1_orig * new_sin) as f32;
                    }
                }
            }
            assert_close(
                &format!("rerope(interleaved={interleaved})"),
                &got,
                &want,
                2e-5,
            );
        }
    }

    // ── Quantized-KV attention parity (CP-10) ────────────────────────────

    fn u8_dtype() -> DType {
        DType {
            arith: ArithType::U8,
            storage: DTypeStorage::Native,
        }
    }

    /// Symmetric per-(row, kv_head) quantizer for a packed code width, plus an
    /// independent decode of the bytes it wrote. Returns
    /// (packed bytes, per-(row, head) scales, dequantized values).
    fn quant_pack_rows(
        x: &[f32],
        rows: usize,
        kv_heads: usize,
        head_dim: usize,
        bits: u32,
    ) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
        let level = ((1u32 << (bits - 1)) - 1) as f32; // 127 / 7 / 1
        let per_byte = (8 / bits) as usize;
        let bias = match bits {
            8 => 128i32,
            4 => 7,
            2 => 1,
            _ => unreachable!("packed width must be 8, 4 or 2"),
        };
        let n = x.len();
        assert_eq!(n, rows * kv_heads * head_dim);

        let mut scales = vec![0.0f32; rows * kv_heads];
        let mut stored = vec![0i32; n];
        for r in 0..rows {
            for kh in 0..kv_heads {
                let base = (r * kv_heads + kh) * head_dim;
                let amax = x[base..base + head_dim]
                    .iter()
                    .fold(0.0f32, |m, v| m.max(v.abs()));
                let scale = if amax > 0.0 { amax / level } else { 1.0 };
                scales[r * kv_heads + kh] = scale;
                for d in 0..head_dim {
                    let qv = (x[base + d] / scale).round().clamp(-level, level) as i32;
                    stored[base + d] = qv + bias;
                }
            }
        }

        let mut bytes = vec![0u8; n / per_byte];
        for (i, &c) in stored.iter().enumerate() {
            bytes[i / per_byte] |= (c as u8) << ((i % per_byte) * bits as usize);
        }

        // Decode from the written bytes, not from the intermediate codes.
        let mut deq = vec![0.0f32; n];
        for r in 0..rows {
            for kh in 0..kv_heads {
                let sc = scales[r * kv_heads + kh];
                let base = (r * kv_heads + kh) * head_dim;
                for d in 0..head_dim {
                    let i = base + d;
                    let raw = ((bytes[i / per_byte] as u32) >> ((i % per_byte) * bits as usize))
                        & ((1u32 << bits) - 1);
                    let centered = raw as f32 - bias as f32;
                    let val = match bits {
                        8 => centered / 127.0,
                        4 => centered / 7.0,
                        _ => centered,
                    };
                    deq[i] = val * sc;
                }
            }
        }
        (bytes, scales, deq)
    }

    /// Naive GQA attention in f64 over host-dequantized K/V. `abs_step` is
    /// how the absolute query position advances per query row (1 for the
    /// dense-prefill contract, 0 for the paged decode contract).
    #[allow(clippy::too_many_arguments)]
    fn naive_attention(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        steps: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        kv_len: usize,
        cache_offset: usize,
        abs_step: usize,
        window: Option<usize>,
    ) -> Vec<f32> {
        let scale = 1.0 / (head_dim as f64).sqrt();
        let group = heads / kv_heads;
        let mut out = vec![0.0f32; steps * heads * head_dim];
        for t in 0..steps {
            let abs_i = cache_offset + t * abs_step;
            let hi = (abs_i + 1).min(kv_len);
            let lo = match window {
                None => 0,
                Some(w) => abs_i.saturating_sub(w.saturating_sub(1)),
            };
            for h in 0..heads {
                let kvh = h / group;
                let mut scores = Vec::new();
                for j in lo..hi {
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += q[(t * heads + h) * head_dim + d] as f64
                            * k[(j * kv_heads + kvh) * head_dim + d] as f64;
                    }
                    scores.push(dot * scale);
                }
                if scores.is_empty() {
                    continue; // kernel leaves the row zero for an empty range
                }
                let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for d in 0..head_dim {
                    let mut acc = 0.0f64;
                    for (idx, j) in (lo..hi).enumerate() {
                        acc += exps[idx] / sum * v[(j * kv_heads + kvh) * head_dim + d] as f64;
                    }
                    out[(t * heads + h) * head_dim + d] = acc as f32;
                }
            }
        }
        out
    }

    /// GQA (4 query heads over 2 KV heads) in two geometries: a 3-token query
    /// against a warm cache (the causal mask is non-trivial), and a decode
    /// step with a sliding window (where the window lower bound is exact).
    fn check_packed_kv_variant(
        dev: &crate::device::cuda_device::CudaDevice,
        variant: &str,
        k_bits: u32,
        v_bits: u32,
    ) {
        for (steps, kv_len, cache_offset, window) in [
            (3usize, 17usize, 9u32, None),
            (1usize, 13usize, 11u32, Some(5usize)),
        ] {
            let (heads, kv_heads, head_dim) = (4usize, 2usize, 64usize);

            let q = pseudo_random(steps * heads * head_dim, 0x11);
            let k = pseudo_random(kv_len * kv_heads * head_dim, 0x12);
            let v = pseudo_random(kv_len * kv_heads * head_dim, 0x13);
            let (k_bytes, k_scales, k_deq) =
                quant_pack_rows(&k, kv_len, kv_heads, head_dim, k_bits);
            let (v_bytes, v_scales, v_deq) =
                quant_pack_rows(&v, kv_len, kv_heads, head_dim, v_bits);

            let q_s = dev
                .from_cpu(&q, &Shape::new(vec![steps, heads, head_dim]), DType::F32)
                .unwrap();
            let k_s = dev
                .from_cpu_bytes(
                    &k_bytes,
                    &Shape::new(vec![kv_len, kv_heads, head_dim]),
                    u8_dtype(),
                )
                .unwrap();
            let ks_s = dev
                .from_cpu(&k_scales, &Shape::new(vec![kv_len, kv_heads]), DType::F32)
                .unwrap();
            let v_s = dev
                .from_cpu_bytes(
                    &v_bytes,
                    &Shape::new(vec![kv_len, kv_heads, head_dim]),
                    u8_dtype(),
                )
                .unwrap();
            let vs_s = dev
                .from_cpu(&v_scales, &Shape::new(vec![kv_len, kv_heads]), DType::F32)
                .unwrap();
            let out_shape = Shape::new(vec![steps, heads * head_dim]);

            let args = (
                q_s.as_ref(),
                k_s.as_ref(),
                ks_s.as_ref(),
                v_s.as_ref(),
                vs_s.as_ref(),
                kv_heads,
                kv_len,
                cache_offset,
                window,
                &out_shape,
            );
            let (out, _h) = match variant {
                "i8" => dev.qkv_attention_i8(
                    args.0, args.1, args.2, args.3, args.4, args.5, args.6, args.7, args.8, args.9,
                ),
                "i4" => dev.qkv_attention_i4(
                    args.0, args.1, args.2, args.3, args.4, args.5, args.6, args.7, args.8, args.9,
                ),
                "i2v4" => dev.qkv_attention_i2v4(
                    args.0, args.1, args.2, args.3, args.4, args.5, args.6, args.7, args.8, args.9,
                ),
                other => panic!("unknown packed variant {other}"),
            }
            .unwrap();
            let got = out.to_cpu_vec_f32().unwrap();
            let want = naive_attention(
                &q,
                &k_deq,
                &v_deq,
                steps,
                heads,
                kv_heads,
                head_dim,
                kv_len,
                cache_offset as usize,
                1,
                window,
            );
            assert_close(
                &format!("qkv_attention_{variant} steps={steps} window={window:?}"),
                &got,
                &want,
                1e-4,
            );
        }
    }

    #[test]
    fn test_cuda_qkv_attention_i8_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        check_packed_kv_variant(&dev, "i8", 8, 8);
    }

    #[test]
    fn test_cuda_qkv_attention_i4_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        check_packed_kv_variant(&dev, "i4", 4, 4);
    }

    #[test]
    fn test_cuda_qkv_attention_i2v4_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        check_packed_kv_variant(&dev, "i2v4", 2, 4);
    }

    /// WhiteCrow arena: the KV is quantized with `grim_quant::quant_whitecrow`
    /// and the reference dequantizes the same bytes with
    /// `grim_quant::dequant_whitecrow` before naive attention.
    #[test]
    fn test_cuda_qkv_attention_whitecrow_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (steps, heads, kv_heads, head_dim, kv_len) =
            (3usize, 4usize, 2usize, 128usize, 13usize);
        let cache_offset = 7u32;

        let q = pseudo_random(steps * heads * head_dim, 0x21);
        let k = pseudo_random(kv_len * kv_heads * head_dim, 0x22);
        let v = pseudo_random(kv_len * kv_heads * head_dim, 0x23);
        let k_bytes = grim_quant::quant_whitecrow(&k).unwrap();
        let k_deq = grim_quant::dequant_whitecrow(&k_bytes, k.len()).unwrap();
        let v_bytes = grim_quant::quant_whitecrow(&v).unwrap();
        let v_deq = grim_quant::dequant_whitecrow(&v_bytes, v.len()).unwrap();

        let q_s = dev
            .from_cpu(&q, &Shape::new(vec![steps, heads, head_dim]), DType::F32)
            .unwrap();
        let blocks_per_head = head_dim / 128;
        let k_s = dev
            .from_cpu_bytes(
                &k_bytes,
                &Shape::new(vec![kv_len, kv_heads, blocks_per_head * 67]),
                u8_dtype(),
            )
            .unwrap();
        let v_s = dev
            .from_cpu_bytes(
                &v_bytes,
                &Shape::new(vec![kv_len, kv_heads, blocks_per_head * 67]),
                u8_dtype(),
            )
            .unwrap();
        let out_shape = Shape::new(vec![steps, heads, head_dim]);
        // (WhiteCrow requires the 3-D spelling: its arena byte axis cannot
        // yield head_dim.)

        let (out, _h) = dev
            .qkv_attention_whitecrow(
                q_s.as_ref(),
                k_s.as_ref(),
                v_s.as_ref(),
                kv_heads,
                kv_len,
                cache_offset,
                None,
                &out_shape,
            )
            .unwrap();
        let got = out.to_cpu_vec_f32().unwrap();
        let want = naive_attention(
            &q,
            &k_deq,
            &v_deq,
            steps,
            heads,
            kv_heads,
            head_dim,
            kv_len,
            cache_offset as usize,
            1,
            None,
        );
        assert_close("qkv_attention_whitecrow", &got, &want, 1e-4);
    }

    /// Paged quantized KV: a permuted block table makes the page indirection
    /// observable, and each format is checked against the host dequant of the
    /// same arena bytes (grim_quant where it has a decoder).
    #[test]
    fn test_cuda_qkv_attention_paged_quant_parity() {
        use grim_tensor::PagedKvQuantFormat;

        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (batch, heads, kv_heads, head_dim) = (2usize, 4usize, 2usize, 64usize);
        let (page_size, max_blocks) = (4usize, 5usize);
        let kv_seq_len = 18usize;
        let cache_offset = 12u32;
        let arena_rows = max_blocks * page_size;
        let kv_dim = kv_heads * head_dim;

        // Non-identity page map: logical page p lives in physical block
        // block_of_page[p], so a kernel that ignored the table reads wrong rows.
        let block_of_page = [3usize, 0, 4, 2, 1];
        let phys_row = |p: usize| block_of_page[p / page_size] * page_size + (p % page_size);

        let q = pseudo_random(batch * heads * head_dim, 0x31);
        let k_arena = pseudo_random(arena_rows * kv_dim, 0x32);
        let v_arena = pseudo_random(arena_rows * kv_dim, 0x33);

        // Block table: (block_id, page_size) u32 pairs, one row per batch.
        let mut table: Vec<u32> = Vec::new();
        for _ in 0..batch {
            for p in 0..max_blocks {
                table.push(block_of_page[p] as u32);
                table.push(page_size as u32);
            }
        }
        let table_bytes: Vec<u8> = table.iter().flat_map(|w| w.to_le_bytes()).collect();
        let table_s = dev
            .from_cpu_bytes(
                &table_bytes,
                &Shape::new(vec![table.len()]),
                DType {
                    arith: ArithType::U32,
                    storage: DTypeStorage::Native,
                },
            )
            .unwrap();
        let q_s = dev
            .from_cpu(&q, &Shape::new(vec![batch, heads, head_dim]), DType::F32)
            .unwrap();

        let cases = [
            ("int8", PagedKvQuantFormat::Int8, 0.05f32),
            ("fp8_e4m3", PagedKvQuantFormat::Fp8E4M3, 1.0),
            ("whitecrow", PagedKvQuantFormat::WhiteCrow, 1.0),
        ];
        for (label, fmt, scale) in cases {
            let (k_codes, k_deq, v_codes, v_deq) = match fmt {
                PagedKvQuantFormat::Int8 => {
                    let kc: Vec<u8> = k_arena
                        .iter()
                        .map(|&x| ((x / scale).round().clamp(-128.0, 127.0) as i32 as i8) as u8)
                        .collect();
                    let kd: Vec<f32> = kc.iter().map(|&c| (c as i8) as f32 * scale).collect();
                    let vc: Vec<u8> = v_arena
                        .iter()
                        .map(|&x| ((x / scale).round().clamp(-128.0, 127.0) as i32 as i8) as u8)
                        .collect();
                    let vd: Vec<f32> = vc.iter().map(|&c| (c as i8) as f32 * scale).collect();
                    (kc, kd, vc, vd)
                }
                PagedKvQuantFormat::Fp8E4M3 => {
                    let kc: Vec<u8> = k_arena
                        .iter()
                        .map(|&x| grim_quant::f32_to_fp8_e4m3(x))
                        .collect();
                    let kd: Vec<f32> = kc.iter().map(|&c| grim_quant::fp8_e4m3_to_f32(c)).collect();
                    let vc: Vec<u8> = v_arena
                        .iter()
                        .map(|&x| grim_quant::f32_to_fp8_e4m3(x))
                        .collect();
                    let vd: Vec<f32> = vc.iter().map(|&c| grim_quant::fp8_e4m3_to_f32(c)).collect();
                    (kc, kd, vc, vd)
                }
                PagedKvQuantFormat::WhiteCrow => {
                    let kc = grim_quant::quant_whitecrow(&k_arena).unwrap();
                    let kd = grim_quant::dequant_whitecrow(&kc, k_arena.len()).unwrap();
                    let vc = grim_quant::quant_whitecrow(&v_arena).unwrap();
                    let vd = grim_quant::dequant_whitecrow(&vc, v_arena.len()).unwrap();
                    (kc, kd, vc, vd)
                }
                other => panic!("no host oracle for {other:?}"),
            };

            let k_s = dev
                .from_cpu_bytes(&k_codes, &Shape::new(vec![k_codes.len()]), u8_dtype())
                .unwrap();
            let v_s = dev
                .from_cpu_bytes(&v_codes, &Shape::new(vec![v_codes.len()]), u8_dtype())
                .unwrap();
            let out_shape = Shape::new(vec![batch, heads, head_dim]);
            let (out, _h) = dev
                .qkv_attention_paged_quant(
                    q_s.as_ref(),
                    table_s.as_ref(),
                    k_s.as_ref(),
                    v_s.as_ref(),
                    kv_heads,
                    max_blocks,
                    page_size,
                    kv_seq_len,
                    cache_offset,
                    &out_shape,
                    fmt,
                    scale,
                    scale,
                )
                .unwrap();
            let got = out.to_cpu_vec_f32().unwrap();

            // Logical row j reads physical row phys_row(j) of the arena.
            let mut k_log = vec![0.0f32; kv_seq_len * kv_dim];
            let mut v_log = vec![0.0f32; kv_seq_len * kv_dim];
            for j in 0..kv_seq_len {
                let src = phys_row(j) * kv_dim;
                k_log[j * kv_dim..(j + 1) * kv_dim].copy_from_slice(&k_deq[src..src + kv_dim]);
                v_log[j * kv_dim..(j + 1) * kv_dim].copy_from_slice(&v_deq[src..src + kv_dim]);
            }
            // Paged decode: every batch row is a query at the same absolute
            // position (abs_step = 0).
            let want = naive_attention(
                &q,
                &k_log,
                &v_log,
                batch,
                heads,
                kv_heads,
                head_dim,
                kv_seq_len,
                cache_offset as usize,
                0,
                None,
            );
            assert_close(
                &format!("qkv_attention_paged_quant({label})"),
                &got,
                &want,
                1e-4,
            );
        }
    }

    /// CM-5: prefill-shaped dense attention (seq=128, GQA 4/2, hd=64) must
    /// match the f64 host reference. This is a characterization test: the
    /// scalar kernel passes it today, and the FP16 tensor-core path must keep
    /// passing it at the same tolerance.
    #[test]
    fn test_cuda_qkv_attention_mma_prefill_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (steps, num_heads, num_kv_heads, head_dim) = (128usize, 4usize, 2usize, 64usize);
        let kv_len = 130usize;
        let cache_offset = 2usize;

        let q: Vec<f32> = (0..steps * num_heads * head_dim)
            .map(|i| (i as f32 * 0.01).sin())
            .collect();
        let k: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.02).cos())
            .collect();
        let v: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.03).sin())
            .collect();

        let q_s = dev
            .from_cpu(&q, &Shape::new(vec![steps, num_heads, head_dim]), DType::F32)
            .unwrap();
        let k_s = dev
            .from_cpu(&k, &Shape::new(vec![kv_len, num_kv_heads, head_dim]), DType::F32)
            .unwrap();
        let v_s = dev
            .from_cpu(&v, &Shape::new(vec![kv_len, num_kv_heads, head_dim]), DType::F32)
            .unwrap();
        let out_shape = Shape::new(vec![steps, num_heads * head_dim]);

        for window in [None, Some(40usize)] {
            let (out_s, h) = dev
                .qkv_attention(
                    q_s.as_ref(),
                    k_s.as_ref(),
                    v_s.as_ref(),
                    num_kv_heads,
                    kv_len,
                    cache_offset as u32,
                    window,
                    &out_shape,
                    None,
                    None,
                )
                .unwrap();
            h.synchronize().unwrap();
            let got = out_s.to_cpu_vec_f32().unwrap();
            let want = naive_attention(
                &q, &k, &v, steps, num_heads, num_kv_heads, head_dim, kv_len, cache_offset, 1,
                window,
            );
            let (mut worst, mut worst_i) = (0.0f32, 0usize);
            for (i, (a, e)) in got.iter().zip(want.iter()).enumerate() {
                let d = (a - e).abs();
                if d > worst {
                    worst = d;
                    worst_i = i;
                }
            }
            println!(
                "qkv_attention_mma_prefill window={window:?}: max abs delta = {worst:e} at {worst_i}"
            );
            assert_close(
                &format!("qkv_attention_mma_prefill window={window:?}"),
                &got,
                &want,
                1e-4,
            );
        }
    }

    /// CM-5 prefill timing gate (opt-in):
    /// `cargo test -p grim-backend-cuda --lib -- --ignored test_cuda_qkv_attention_prefill_timing`
    /// `GRIM_CUDA_ATTN_MMA=0/1` forces the scalar / tensor-core path. RED before
    /// the MMA path exists (the override is ignored, both runs are scalar),
    /// GREEN once the tensor-core path is really faster.
    #[test]
    #[ignore]
    fn test_cuda_qkv_attention_prefill_timing() {
        use std::time::Instant;

        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (seq, num_heads, num_kv_heads, head_dim) = (512usize, 4usize, 2usize, 64usize);
        let kv_len = seq;
        let q: Vec<f32> = (0..seq * num_heads * head_dim)
            .map(|i| (i as f32 * 0.01).sin())
            .collect();
        let k: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.02).cos())
            .collect();
        let v: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.03).sin())
            .collect();
        let q_s = dev
            .from_cpu(&q, &Shape::new(vec![seq, num_heads, head_dim]), DType::F32)
            .unwrap();
        let k_s = dev
            .from_cpu(&k, &Shape::new(vec![kv_len, num_kv_heads, head_dim]), DType::F32)
            .unwrap();
        let v_s = dev
            .from_cpu(&v, &Shape::new(vec![kv_len, num_kv_heads, head_dim]), DType::F32)
            .unwrap();
        let out_shape = Shape::new(vec![seq, num_heads * head_dim]);

        let time = |force: &str| -> f64 {
            unsafe { std::env::set_var("GRIM_CUDA_ATTN_MMA", force) };
            for _ in 0..3 {
                let _ = dev
                    .qkv_attention(
                        q_s.as_ref(), k_s.as_ref(), v_s.as_ref(), num_kv_heads, kv_len, 0,
                        None, &out_shape, None, None,
                    )
                    .unwrap();
            }
            let mut best = f64::INFINITY;
            for _ in 0..10 {
                let t = Instant::now();
                let (_, h) = dev
                    .qkv_attention(
                        q_s.as_ref(), k_s.as_ref(), v_s.as_ref(), num_kv_heads, kv_len, 0,
                        None, &out_shape, None, None,
                    )
                    .unwrap();
                h.synchronize().unwrap();
                best = best.min(t.elapsed().as_secs_f64());
            }
            best
        };
        let scalar = time("0");
        let mma = time("1");
        unsafe { std::env::remove_var("GRIM_CUDA_ATTN_MMA") };
        println!(
            "prefill seq={seq} heads={num_heads} kv_heads={num_kv_heads} hd={head_dim}: \
             scalar {:.3} ms, mma {:.3} ms, speedup {:.2}x",
            scalar * 1e3,
            mma * 1e3,
            scalar / mma
        );
        assert!(
            mma * 1.2 <= scalar,
            "FP16 MMA path is not faster: scalar {:.3} ms vs mma {:.3} ms",
            scalar * 1e3,
            mma * 1e3
        );
    }
}
