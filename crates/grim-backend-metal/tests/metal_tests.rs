//! Parity tests for the Metal backend dispatch methods.
//!
//! On Apple these exercise the GPU fast-path via MSL kernels.
//! On non-Apple platforms the CPU fallback is exercised, which keeps
//! the suite green in headless CI environments without an Apple GPU.

use grim_backend_metal::MetalDevice;
use grim_tensor::dtype::{ArithType, DType, FloatPackScheme, KQuantScheme, QuantFormat, Storage};
use grim_tensor::{AutogradOps, BackendStorage, CollectiveOps, CoreTensorOps, MemoryOps, Shape};
use grim_tensor::{ScytheLink, ScythePlacement};

#[test]
fn test_metal_embedding_backward_scatter_add() {
    let dev = MetalDevice::new(0).unwrap();
    // 3 tokens, hidden = 2.
    let g = dev
        .from_cpu(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            &Shape::new(vec![3, 2]),
            DType::F32,
        )
        .unwrap();
    let ids = [0u32, 2, 0];
    let (dw, handle) = dev.embedding_backward(g.as_ref(), &ids, 4, 2).unwrap();
    handle.synchronize().unwrap();
    assert_eq!(dw.shape().dims(), &[4, 2]);
    // Row 0 accumulates tokens 0 and 2: (1,2)+(5,6) = (6,8); row 2: (3,4).
    assert_eq!(
        dw.to_cpu_vec_f32().unwrap(),
        vec![6.0, 8.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0]
    );
}

#[test]
fn test_metal_all_reduce_parity() {
    let dev = MetalDevice::new(0).unwrap();

    let shape = Shape::new(vec![8]);
    let inputs_data = [
        [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        [0.5f32, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        [10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
    ];
    let storages: Vec<Box<dyn BackendStorage>> = inputs_data
        .iter()
        .map(|v| dev.from_cpu(&v[..], &shape, DType::F32).unwrap())
        .collect();
    let refs: Vec<&dyn BackendStorage> = storages.iter().map(|s| s.as_ref()).collect();

    let (out, handle) = dev.all_reduce(&refs, "sum").unwrap();
    handle.synchronize().unwrap();
    let result = out.to_cpu_vec_f32().unwrap();

    let expected: Vec<f32> = (0..8)
        .map(|i| inputs_data.iter().map(|v| v[i]).sum::<f32>())
        .collect();
    assert_eq!(result.len(), expected.len());
    for (r, e) in result.iter().zip(expected.iter()) {
        assert!((r - e).abs() < 1e-5, "all_reduce mismatch: {} != {}", r, e);
    }
}

#[test]
fn test_metal_all_reduce_single_input_parity() {
    let dev = MetalDevice::new(0).unwrap();

    let shape = Shape::new(vec![4]);
    let data = vec![1.0f32, 2.0, 3.0, 4.0];
    let storage = dev.from_cpu(&data, &shape, DType::F32).unwrap();
    let refs: Vec<&dyn BackendStorage> = vec![storage.as_ref()];

    let (out, handle) = dev.all_reduce(&refs, "sum").unwrap();
    handle.synchronize().unwrap();
    let result = out.to_cpu_vec_f32().unwrap();

    for (r, e) in result.iter().zip(data.iter()) {
        assert!(
            (r - e).abs() < 1e-5,
            "all_reduce single mismatch: {} != {}",
            r,
            e
        );
    }
}

#[test]
fn test_metal_comm_fuse_reduce_parity() {
    let dev = MetalDevice::new(0).unwrap();

    let m = 2usize;
    let a_data = vec![1.0f32, 2.0, 3.0, 4.0]; // [2, 2]
    let b_data = vec![10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0]; // [2, 3]
    let shape_a = Shape::new(vec![m, 2]);
    let shape_b = Shape::new(vec![m, 3]);

    let a = dev.from_cpu(&a_data, &shape_a, DType::F32).unwrap();
    let b = dev.from_cpu(&b_data, &shape_b, DType::F32).unwrap();

    let placement = ScythePlacement {
        ranks: vec![0, 1],
        partition: vec![0.5, 0.5],
        routes: vec![ScytheLink::Host; 4],
    };
    let partials: Vec<(&dyn BackendStorage, &ScythePlacement)> =
        vec![(a.as_ref(), &placement), (b.as_ref(), &placement)];

    let out = dev.comm_fuse_reduce(&partials).unwrap();
    let result = out.to_cpu_vec_f32().unwrap();

    // Column-concat: [[1, 2, 10, 20, 30], [3, 4, 40, 50, 60]]
    let expected = vec![1.0f32, 2.0, 10.0, 20.0, 30.0, 3.0, 4.0, 40.0, 50.0, 60.0];
    assert_eq!(result.len(), expected.len());
    for (r, e) in result.iter().zip(expected.iter()) {
        assert!((r - e).abs() < 1e-5, "comm_fuse mismatch: {} != {}", r, e);
    }
}

/// Fused grouped MoE dispatch parity (WI-M5).
///
/// 2 experts, 2 tokens, top-1 routing, hidden=4, inter=3, rsf=0.5. The
/// router arrays are f32-backed (Metal has no integer storage in this crate)
/// and the shader casts them back to `int`. On Apple this exercises the MSL
/// kernel; elsewhere it exercises the verified CPU fallback that the GPU path
/// must match exactly.
#[test]
fn test_metal_moe_fused_dispatch_parity() {
    let dev = MetalDevice::new(0).unwrap();

    let hidden: u32 = 4;
    let inter: u32 = 3;
    let num_experts: u32 = 2;
    let batch: u32 = 2;
    let rsf: f32 = 0.5;

    // Token hidden states.
    let x_data: Vec<f32> = vec![
        1.0, 2.0, 3.0, 4.0, // token 0
        5.0, 6.0, 7.0, 8.0, // token 1
    ];

    // Expert gate/up/down weights: [num_experts, inter*hidden] / [hidden*inter].
    let mut gate_flat = Vec::new();
    let mut up_flat = Vec::new();
    let mut down_flat = Vec::new();
    let mut w = 0.1f32;
    for _ in 0..(num_experts as usize * inter as usize * hidden as usize) {
        gate_flat.push(w);
        up_flat.push(w + 0.05);
        w += 0.01;
    }
    w = 0.2f32;
    for _ in 0..(num_experts as usize * hidden as usize * inter as usize) {
        down_flat.push(w);
        w += 0.02;
    }

    // Routing: token 0 -> expert 1, token 1 -> expert 0 (top-1). f32-backed.
    let rtok: Vec<f32> = vec![0.0, 1.0];
    let rexp: Vec<f32> = vec![1.0, 0.0];
    let rw: Vec<f32> = vec![1.0, 1.0];

    let x = dev
        .from_cpu(
            &x_data,
            &Shape::new(vec![batch as usize * hidden as usize]),
            DType::F32,
        )
        .unwrap();
    let gate = dev
        .from_cpu(
            &gate_flat,
            &Shape::new(vec![
                num_experts as usize * inter as usize * hidden as usize,
            ]),
            DType::F32,
        )
        .unwrap();
    let up = dev
        .from_cpu(
            &up_flat,
            &Shape::new(vec![
                num_experts as usize * inter as usize * hidden as usize,
            ]),
            DType::F32,
        )
        .unwrap();
    let down = dev
        .from_cpu(
            &down_flat,
            &Shape::new(vec![
                num_experts as usize * hidden as usize * inter as usize,
            ]),
            DType::F32,
        )
        .unwrap();
    let tok = dev
        .from_cpu(&rtok, &Shape::new(vec![2]), DType::F32)
        .unwrap();
    let exp = dev
        .from_cpu(&rexp, &Shape::new(vec![2]), DType::F32)
        .unwrap();
    let rw_s = dev.from_cpu(&rw, &Shape::new(vec![2]), DType::F32).unwrap();

    let out_shape = Shape::new(vec![batch as usize, hidden as usize]);
    let (out, handle) = dev
        .moe_fused_dispatch(
            x.as_ref(),
            gate.as_ref(),
            up.as_ref(),
            down.as_ref(),
            tok.as_ref(),
            exp.as_ref(),
            rw_s.as_ref(),
            &out_shape,
            hidden,
            inter,
            num_experts,
            batch,
            rsf,
        )
        .unwrap();
    handle.synchronize().unwrap();
    let result = out.to_cpu_vec_f32().unwrap();

    // Reference (matches the MSL kernel / CPU fallback exactly).
    let hidden_us = hidden as usize;
    let inter_us = inter as usize;
    let batch_us = batch as usize;
    let xv = &x_data;
    let mut expected = vec![0.0f32; batch_us * hidden_us];
    for tok_i in 0..batch_us {
        let x_base = tok_i * hidden_us;
        for p in 0..2 {
            if rtok[p] as usize != tok_i {
                continue;
            }
            let exp_id = rexp[p] as usize;
            let weight = rw[p];
            let gw_base = exp_id * inter_us * hidden_us;
            let uw_base = exp_id * inter_us * hidden_us;
            let dw_base = exp_id * hidden_us * inter_us;
            for h in 0..hidden_us {
                let mut dn = 0.0f32;
                for i in 0..inter_us {
                    let mut g = 0.0f32;
                    let mut u = 0.0f32;
                    for j in 0..hidden_us {
                        let xvj = xv[x_base + j];
                        g += gate_flat[gw_base + i * hidden_us + j] * xvj;
                        u += up_flat[uw_base + i * hidden_us + j] * xvj;
                    }
                    let a = (g / (1.0f32 + (-g).exp())) * u;
                    dn += down_flat[dw_base + h * inter_us + i] * a;
                }
                expected[tok_i * hidden_us + h] += rsf * weight * dn;
            }
        }
    }

    assert_eq!(result.len(), expected.len());
    for (r, e) in result.iter().zip(expected.iter()) {
        assert!((r - e).abs() < 1e-3, "moe mismatch: {} != {}", r, e);
    }
}

#[test]
fn test_metal_transpose_2d_roundtrip() {
    let dev = MetalDevice::new(0).unwrap();
    let x = dev
        .from_cpu(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &Shape::new(vec![2, 3]), DType::F32)
        .unwrap();
    let (out, handle) = dev
        .transpose_2d(x.as_ref(), 2, 3, &Shape::new(vec![3, 2]))
        .unwrap();
    handle.synchronize().unwrap();
    assert_eq!(
        out.to_cpu_vec_f32().unwrap(),
        vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
}

#[test]
fn test_metal_mla_q_kv_norm_split() {
    use grim_tensor::AttentionOps;
    let dev = MetalDevice::new(0).unwrap();
    let (seq, qk_nope, qk_rope, v_dim) = (2usize, 2usize, 1usize, 2usize);
    let q_dim = qk_nope + qk_rope;
    let kv_dim = qk_rope + v_dim;
    let q_data: Vec<f32> = (1..=6).map(|v| v as f32).collect();
    let kv_data: Vec<f32> = (7..=12).map(|v| v as f32).collect();
    let q = dev.from_cpu(&q_data, &Shape::new(vec![seq, q_dim]), DType::F32).unwrap();
    let kv = dev.from_cpu(&kv_data, &Shape::new(vec![seq, kv_dim]), DType::F32).unwrap();
    let qw = dev.from_cpu(&vec![1.0; q_dim], &Shape::new(vec![q_dim]), DType::F32).unwrap();
    let kvw = dev.from_cpu(&vec![1.0; kv_dim], &Shape::new(vec![kv_dim]), DType::F32).unwrap();
    let eps = 1e-5f32;

    let (q_nope, q_rope, k_rope, v, handle) = dev
        .mla_q_kv_norm_split(
            q.as_ref(), kv.as_ref(), qw.as_ref(), kvw.as_ref(),
            qk_nope, qk_rope, v_dim, eps,
        )
        .unwrap();
    handle.synchronize().unwrap();

    let norm = |x: &[f32], row_len: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(x.len());
        for r in x.chunks(row_len) {
            let rms = (r.iter().map(|v| v * v).sum::<f32>() / row_len as f32 + eps).sqrt();
            out.extend(r.iter().map(|v| v / rms));
        }
        out
    };
    let qn = norm(&q_data, q_dim);
    let kvn = norm(&kv_data, kv_dim);

    let mut want = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for s in 0..seq {
        let qr = &qn[s * q_dim..(s + 1) * q_dim];
        let kr = &kvn[s * kv_dim..(s + 1) * kv_dim];
        want[0].extend_from_slice(&qr[..qk_nope]);
        want[1].extend_from_slice(&qr[qk_nope..]);
        want[2].extend_from_slice(&kr[..qk_rope]);
        want[3].extend_from_slice(&kr[qk_rope..]);
    }
    let got = [
        q_nope.to_cpu_vec_f32().unwrap(),
        q_rope.to_cpu_vec_f32().unwrap(),
        k_rope.to_cpu_vec_f32().unwrap(),
        v.to_cpu_vec_f32().unwrap(),
    ];
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g.len(), w.len(), "output {i} length");
        for (j, (a, b)) in g.iter().zip(w.iter()).enumerate() {
            assert!((a - b).abs() < 1e-4, "output {i}[{j}]: got {a} want {b}");
        }
    }
}

#[test]
fn test_metal_mla_absorbed_decode() {
    use grim_tensor::AttentionOps;
    let dev = MetalDevice::new(0).unwrap();
    let (heads, r, rope, seq) = (2usize, 4usize, 2usize, 3usize);
    let d_total = r + rope;
    let q_abs_data: Vec<f32> = (0..heads * r).map(|i| (i as f32) * 0.3 - 0.5).collect();
    let q_rope_data: Vec<f32> = (0..heads * rope).map(|i| 0.7 - (i as f32) * 0.2).collect();
    let kv_data: Vec<f32> = (0..seq * d_total).map(|i| ((i as f32) * 0.11).sin()).collect();

    let q_abs = dev.from_cpu(&q_abs_data, &Shape::new(vec![heads, r]), DType::F32).unwrap();
    let q_rope = dev.from_cpu(&q_rope_data, &Shape::new(vec![heads, rope]), DType::F32).unwrap();
    let kv = dev.from_cpu(&kv_data, &Shape::new(vec![seq, d_total]), DType::F32).unwrap();
    let out = dev.zeros(&Shape::new(vec![heads, r]), DType::F32).unwrap();

    let handle = dev
        .mla_absorbed_decode(
            q_abs.as_ref(), q_rope.as_ref(), kv.as_ref(), None, out.as_ref(),
            heads, r, rope, r, seq, 0, 0,
        )
        .unwrap();
    handle.synchronize().unwrap();

    // Host reference, mirroring the documented decode.
    let scale = 1.0f32 / (d_total as f32).sqrt();
    let mut want = vec![0.0f32; heads * r];
    for h in 0..heads {
        let qa = &q_abs_data[h * r..(h + 1) * r];
        let qr = &q_rope_data[h * rope..(h + 1) * rope];
        let mut scores = vec![0.0f32; seq];
        let mut mx = f32::NEG_INFINITY;
        for t in 0..seq {
            let slot = &kv_data[t * d_total..(t + 1) * d_total];
            let mut dot = 0.0f32;
            for i in 0..r {
                dot += qa[i] * slot[i];
            }
            for i in 0..rope {
                dot += qr[i] * slot[r + i];
            }
            scores[t] = dot * scale;
            mx = mx.max(scores[t]);
        }
        let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
        let inv: f32 = 1.0 / exps.iter().sum::<f32>();
        for t in 0..seq {
            let w = exps[t] * inv;
            for i in 0..r {
                want[h * r + i] += w * kv_data[t * d_total + i];
            }
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_packed_readback_dequantizes() {
    let dev = MetalDevice::new(0).unwrap();
    let read_back = |storage: Storage, bytes: &[u8]| {
        dev.from_cpu_bytes(
            bytes,
            &Shape::new(vec![bytes.len()]),
            DType {
                arith: ArithType::F32,
                storage,
            },
        )
        .unwrap()
        .to_cpu_vec_f32()
        .unwrap()
    };

    // IQ codebooks (previously fell through to a raw f32 reinterpretation).
    let bytes: Vec<u8> = (0..2 * 136).map(|i| (i * 7 % 256) as u8).collect();
    assert_eq!(
        read_back(Storage::KQuant(KQuantScheme::IQ4XS), &bytes),
        grim_quant::dequant_iq4xs(&bytes, 512).unwrap()
    );

    // K-quants.
    let bytes: Vec<u8> = (0..2 * 210).map(|i| (i * 7 % 256) as u8).collect();
    assert_eq!(
        read_back(Storage::KQuant(KQuantScheme::Q6K), &bytes),
        grim_quant::dequant_q6k(&bytes, 512).unwrap()
    );
}

#[test]
fn test_metal_add_scalar() {
    use grim_tensor::ElementwiseOps;
    let dev = MetalDevice::new(0).unwrap();
    let x = dev
        .from_cpu(&[1.0, -2.0, 3.5], &Shape::new(vec![3]), DType::F32)
        .unwrap();
    let (out, handle) = dev.add_scalar(x.as_ref(), 0.5, &Shape::new(vec![3])).unwrap();
    handle.synchronize().unwrap();
    assert_eq!(out.to_cpu_vec_f32().unwrap(), vec![1.5, -1.5, 4.0]);
}

#[test]
fn test_metal_repeat_penalty_and_greedy_sampling() {
    use grim_tensor::SamplingOps;
    let dev = MetalDevice::new(0).unwrap();

    let logits = dev
        .from_cpu(&[10.0, 9.0, 1.0], &Shape::new(vec![3]), DType::F32)
        .unwrap();
    // Token 0 appears twice in history but must be penalized once: 10/2 = 5,
    // so token 1 wins. The logits buffer is modified in place.
    let tok = dev
        .sample_on_device_with_penalty(logits.as_ref(), 0.0, 1.0, 0, 42, 2.0, &[0, 0])
        .unwrap();
    assert_eq!(tok, 1);
    assert_eq!(logits.to_cpu_vec_f32().unwrap(), vec![5.0, 9.0, 1.0]);

    // Greedy without a penalty uses the device argmax.
    let logits2 = dev
        .from_cpu(&[1.0, 4.0, 2.0], &Shape::new(vec![3]), DType::F32)
        .unwrap();
    let tok2 = dev
        .sample_on_device_with_penalty(logits2.as_ref(), 0.0, 1.0, 0, 1, 1.0, &[])
        .unwrap();
    assert_eq!(tok2, 1);

    // Stochastic draws still go through the shared trait implementation.
    let tok3 = dev.sample_on_device(logits2.as_ref(), 1.0, 1.0, 0, 7).unwrap();
    assert!(tok3 < 3);
}

#[test]
fn test_metal_stochastic_sampling() {
    use grim_tensor::SamplingOps;
    let dev = MetalDevice::new(0).unwrap();

    // A peaked distribution always returns the peak.
    let peaked = dev
        .from_cpu(&[100.0, 0.0, 0.0], &Shape::new(vec![3]), DType::F32)
        .unwrap();
    for seed in 0..8 {
        assert_eq!(
            dev.sample_on_device(peaked.as_ref(), 1.0, 1.0, 0, seed).unwrap(),
            0
        );
    }

    // top_k = 2 excludes the third token, and both survivors are reachable.
    let logits = dev
        .from_cpu(&[2.0, 1.0, -5.0], &Shape::new(vec![3]), DType::F32)
        .unwrap();
    let mut seen = std::collections::HashSet::new();
    for seed in 0..64 {
        let t = dev.sample_on_device(logits.as_ref(), 1.0, 1.0, 2, seed).unwrap();
        assert!(t < 2, "top_k=2 returned {t}");
        seen.insert(t);
    }
    assert!(seen.contains(&0) && seen.contains(&1), "expected both top tokens, got {seen:?}");
}

#[test]
fn test_metal_speculative_rejection_sample() {
    use grim_tensor::SamplingOps;
    let dev = MetalDevice::new(0).unwrap();
    let u32s = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|t| t.to_le_bytes()).collect() };
    let read_u32 = |s: &dyn BackendStorage| -> Vec<u32> {
        s.to_cpu_vec_f32().unwrap().iter().map(|v| v.to_bits()).collect()
    };

    // All drafts accepted -> bonus token from the last target row.
    let target = dev
        .from_cpu(
            &[0.5, 0.3, 0.2, 0.1, 0.8, 0.1, 0.2, 0.3, 0.5],
            &Shape::new(vec![1, 3, 3]),
            DType::F32,
        )
        .unwrap();
    let draft = dev
        .from_cpu(&[0.4, 0.4, 0.2, 0.2, 0.6, 0.2], &Shape::new(vec![1, 2, 3]), DType::F32)
        .unwrap();
    let tokens = dev
        .from_cpu_bytes(&u32s(&[0, 1]), &Shape::new(vec![1, 2]), DType::U32)
        .unwrap();
    let rands = dev
        .from_cpu(&[0.5, 0.5, 0.0], &Shape::new(vec![1, 3]), DType::F32)
        .unwrap();
    let acc_tok = dev.zeros(&Shape::new(vec![1, 3]), DType::U32).unwrap();
    let acc_len = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();
    dev.speculative_rejection_sample(
        target.as_ref(), draft.as_ref(), tokens.as_ref(), rands.as_ref(),
        acc_tok.as_ref(), acc_len.as_ref(), 1, 2, 3,
    )
    .unwrap();
    assert_eq!(read_u32(acc_len.as_ref()), vec![3]);
    assert_eq!(read_u32(acc_tok.as_ref()), vec![0, 1, 0]);

    // First draft rejected (r > p/q) -> residual sample picks token 2.
    let target = dev
        .from_cpu(&[0.4, 0.1, 0.5, 0.0, 0.0, 1.0], &Shape::new(vec![1, 2, 3]), DType::F32)
        .unwrap();
    let draft = dev
        .from_cpu(&[0.5, 0.2, 0.3], &Shape::new(vec![1, 1, 3]), DType::F32)
        .unwrap();
    let tokens = dev
        .from_cpu_bytes(&u32s(&[1]), &Shape::new(vec![1, 1]), DType::U32)
        .unwrap();
    let rands = dev
        .from_cpu(&[0.9, 0.5], &Shape::new(vec![1, 2]), DType::F32)
        .unwrap();
    let acc_tok = dev.zeros(&Shape::new(vec![1, 2]), DType::U32).unwrap();
    let acc_len = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();
    dev.speculative_rejection_sample(
        target.as_ref(), draft.as_ref(), tokens.as_ref(), rands.as_ref(),
        acc_tok.as_ref(), acc_len.as_ref(), 1, 1, 3,
    )
    .unwrap();
    assert_eq!(read_u32(acc_len.as_ref()), vec![1]);
    assert_eq!(read_u32(acc_tok.as_ref())[0], 2);
}

#[test]
fn test_metal_speculative_tree_verify() {
    use grim_tensor::SamplingOps;
    let dev = MetalDevice::new(0).unwrap();
    let u32s = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|t| t.to_le_bytes()).collect() };
    let read_u32 = |s: &dyn BackendStorage| -> Vec<u32> {
        s.to_cpu_vec_f32().unwrap().iter().map(|v| v.to_bits()).collect()
    };

    // Path 0 matches both argmax steps (1 then 0); path 1 fails at step 0.
    let paths = dev
        .from_cpu_bytes(&u32s(&[1, 0, 0, 0]), &Shape::new(vec![2, 2]), DType::U32)
        .unwrap();
    let lens = dev
        .from_cpu_bytes(&u32s(&[2, 2]), &Shape::new(vec![2]), DType::U32)
        .unwrap();
    let logits = dev
        .from_cpu(&[0.1, 0.9, 0.8, 0.2], &Shape::new(vec![2, 2]), DType::F32)
        .unwrap();
    let best_idx = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();
    let best_len = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();
    dev.speculative_tree_verify(
        paths.as_ref(), logits.as_ref(), lens.as_ref(),
        best_idx.as_ref(), best_len.as_ref(), 2, 2, 2,
    )
    .unwrap();
    assert_eq!(read_u32(best_idx.as_ref()), vec![0]);
    assert_eq!(read_u32(best_len.as_ref()), vec![2]);
}

#[test]
fn test_metal_broadcast_bias_and_row_scale() {
    use grim_tensor::{ElementwiseOps, FusionOps};
    let dev = MetalDevice::new(0).unwrap();

    let bias = dev
        .from_cpu(&[1.0, 2.0], &Shape::new(vec![2]), DType::F32)
        .unwrap();
    let (bb, h) = dev
        .broadcast_bias(bias.as_ref(), 2, 2, &Shape::new(vec![2, 2]))
        .unwrap();
    h.synchronize().unwrap();
    assert_eq!(bb.to_cpu_vec_f32().unwrap(), vec![1.0, 2.0, 1.0, 2.0]);

    let x = dev
        .from_cpu(&[1.0, 2.0, 3.0, 4.0], &Shape::new(vec![2, 2]), DType::F32)
        .unwrap();
    let scale = dev
        .from_cpu(&[2.0, 3.0], &Shape::new(vec![2]), DType::F32)
        .unwrap();
    let (rs, h) = dev
        .row_scale(x.as_ref(), scale.as_ref(), 2, 2, &Shape::new(vec![2, 2]))
        .unwrap();
    h.synchronize().unwrap();
    assert_eq!(rs.to_cpu_vec_f32().unwrap(), vec![2.0, 4.0, 9.0, 12.0]);
}

#[test]
fn test_metal_rms_norm_inplace() {
    let dev = MetalDevice::new(0).unwrap();
    let x = dev
        .from_cpu(&[1.0, 2.0, 3.0, 4.0], &Shape::new(vec![2, 2]), DType::F32)
        .unwrap();
    let w = dev
        .from_cpu(&[1.0, 1.0], &Shape::new(vec![2]), DType::F32)
        .unwrap();
    let eps = 1e-5f32;
    let handle = dev
        .rms_norm_inplace(x.as_ref(), w.as_ref(), eps, &Shape::new(vec![2, 2]))
        .unwrap();
    handle.synchronize().unwrap();

    let got = x.to_cpu_vec_f32().unwrap();
    let r0 = (2.5f32 + eps).sqrt();
    let r1 = (12.5f32 + eps).sqrt();
    let want = [1.0 / r0, 2.0 / r0, 3.0 / r1, 4.0 / r1];
    for (g, w) in got.iter().zip(want.iter()) {
        assert!((g - w).abs() < 1e-6, "got {g} want {w}");
    }
}

#[test]
fn test_metal_scale_bias_epilogue() {
    use grim_tensor::FusionOps;
    let dev = MetalDevice::new(0).unwrap();
    let out = dev
        .from_cpu(&[1.0, 2.0, 3.0, 4.0], &Shape::new(vec![2, 2]), DType::F32)
        .unwrap();
    let a = dev
        .from_cpu(&[2.0, 3.0], &Shape::new(vec![2]), DType::F32)
        .unwrap();
    let b = dev
        .from_cpu(&[0.5, 2.0], &Shape::new(vec![2]), DType::F32)
        .unwrap();
    let bias = dev
        .from_cpu(&[10.0, 20.0], &Shape::new(vec![2]), DType::F32)
        .unwrap();

    let handle = dev
        .scale_bias_epilogue(out.as_ref(), Some(a.as_ref()), Some(b.as_ref()), Some(bias.as_ref()), 2, 2)
        .unwrap();
    handle.synchronize().unwrap();
    assert_eq!(out.to_cpu_vec_f32().unwrap(), vec![11.0, 28.0, 14.5, 44.0]);

    // Optional inputs omitted: only the bias applies.
    let out2 = dev
        .from_cpu(&[1.0, 1.0], &Shape::new(vec![1, 2]), DType::F32)
        .unwrap();
    let handle = dev
        .scale_bias_epilogue(out2.as_ref(), None, None, Some(bias.as_ref()), 1, 2)
        .unwrap();
    handle.synchronize().unwrap();
    assert_eq!(out2.to_cpu_vec_f32().unwrap(), vec![11.0, 21.0]);
}

#[test]
fn test_metal_gather_rows_into() {
    let dev = MetalDevice::new(0).unwrap();
    let src = dev
        .from_cpu(
            &[10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0],
            &Shape::new(vec![4, 2]),
            DType::F32,
        )
        .unwrap();
    let dst = dev.zeros(&Shape::new(vec![3, 2]), DType::F32).unwrap();
    dev.gather_rows_into(dst.as_ref(), 1, src.as_ref(), &[3, 0], 2)
        .unwrap();
    assert_eq!(
        dst.to_cpu_vec_f32().unwrap(),
        vec![0.0, 0.0, 40.0, 41.0, 10.0, 11.0]
    );

    // Out-of-range source rows are an error, never a clamp.
    assert!(dev
        .gather_rows_into(dst.as_ref(), 0, src.as_ref(), &[9], 2)
        .is_err());
}

#[test]
fn test_metal_lora_accumulate() {
    use grim_tensor::AutogradOps;
    let dev = MetalDevice::new(0).unwrap();
    let x = dev
        .from_cpu(&[1.0, 2.0, 3.0, 0.0, 1.0, 0.0], &Shape::new(vec![2, 3]), DType::F32)
        .unwrap();
    let a = dev
        .from_cpu(&[1.0, 0.0, 0.0, 0.0, 1.0, 1.0], &Shape::new(vec![2, 3]), DType::F32)
        .unwrap();
    let b = dev
        .from_cpu(&[1.0, 1.0, 2.0, 0.0], &Shape::new(vec![2, 2]), DType::F32)
        .unwrap();
    let base = dev
        .from_cpu(&[1.0, 1.0, 2.0, 2.0], &Shape::new(vec![2, 2]), DType::F32)
        .unwrap();
    let (out, h) = dev
        .lora_accumulate(base.as_ref(), x.as_ref(), a.as_ref(), b.as_ref(), 0.5, &Shape::new(vec![2, 2]))
        .unwrap();
    h.synchronize().unwrap();
    // h = [[1, 5], [0, 1]]; out = base + 0.5 * h @ B^T.
    assert_eq!(out.to_cpu_vec_f32().unwrap(), vec![4.0, 2.0, 2.5, 2.0]);
}

#[test]
fn test_metal_optimizer_steps_write_back() {
    use grim_tensor::OptimizerOps;
    let dev = MetalDevice::new(0).unwrap();

    // AdamW: p must be updated in place (it previously was not).
    let p = dev.from_cpu(&[1.0, 2.0], &Shape::new(vec![2]), DType::F32).unwrap();
    let g = dev.from_cpu(&[0.5, -1.0], &Shape::new(vec![2]), DType::F32).unwrap();
    let m = dev.zeros(&Shape::new(vec![2]), DType::F32).unwrap();
    let v = dev.zeros(&Shape::new(vec![2]), DType::F32).unwrap();
    let h = dev
        .fused_adamw_step(p.as_ref(), g.as_ref(), m.as_ref(), v.as_ref(), 0.1, 0.9, 0.999, 1e-8, 0.0, 1.0, 1.0, 2)
        .unwrap();
    h.synchronize().unwrap();
    let pv = p.to_cpu_vec_f32().unwrap();
    // m = (1-b1)g, v = (1-b2)g^2 on the first step.
    let want0 = 1.0 - 0.1 * (0.05f32 / (0.00025f32.sqrt() + 1e-8));
    let want1 = 2.0 - 0.1 * (-0.1f32 / (0.001f32.sqrt() + 1e-8));
    assert!((pv[0] - want0).abs() < 1e-5, "adamw p[0] = {}", pv[0]);
    assert!((pv[1] - want1).abs() < 1e-5, "adamw p[1] = {}", pv[1]);
    assert!((m.to_cpu_vec_f32().unwrap()[0] - 0.05).abs() < 1e-6);

    // Lion.
    let p = dev.from_cpu(&[1.0], &Shape::new(vec![1]), DType::F32).unwrap();
    let g = dev.from_cpu(&[0.5], &Shape::new(vec![1]), DType::F32).unwrap();
    let ea = dev.zeros(&Shape::new(vec![1]), DType::F32).unwrap();
    let h = dev
        .fused_lion_step(p.as_ref(), g.as_ref(), ea.as_ref(), 0.1, 0.9, 0.999, 0.0, 1)
        .unwrap();
    h.synchronize().unwrap();
    assert!((p.to_cpu_vec_f32().unwrap()[0] - 0.9).abs() < 1e-6);
    assert!((ea.to_cpu_vec_f32().unwrap()[0] - 0.0005).abs() < 1e-7);

    // MADAM with gamma = 0 is an Adam step; with gamma > 0 the step shrinks.
    let run = |gamma: f32| {
        let p = dev.from_cpu(&[1.0], &Shape::new(vec![1]), DType::F32).unwrap();
        let g = dev.from_cpu(&[0.5], &Shape::new(vec![1]), DType::F32).unwrap();
        let m = dev.zeros(&Shape::new(vec![1]), DType::F32).unwrap();
        let v = dev.zeros(&Shape::new(vec![1]), DType::F32).unwrap();
        let h = dev
            .fused_madam_step(p.as_ref(), g.as_ref(), m.as_ref(), v.as_ref(), 0.1, 0.9, 0.999, 1e-8, gamma, 0.0, 1.0, 1.0, 1)
            .unwrap();
        h.synchronize().unwrap();
        p.to_cpu_vec_f32().unwrap()[0]
    };
    let plain = run(0.0);
    let damped = run(1.0);
    let adam_step = 1.0 - 0.1 * (0.05f32 / (0.00025f32.sqrt() + 1e-8));
    assert!((plain - adam_step).abs() < 1e-5, "madam gamma=0 -> {plain}");
    assert!(damped > plain, "magnitude damping must shrink the step: {damped} vs {plain}");
}

#[test]
fn test_metal_rerope_matches_repositioned_rope() {
    use grim_tensor::{AttentionOps, RopeConfig};
    let dev = MetalDevice::new(0).unwrap();
    let (b, s, d) = (1usize, 2usize, 4usize);
    let x: Vec<f32> = (0..b * s * d).map(|i| (i as f32) * 0.3 - 1.0).collect();
    let old_pos = [1u32, 2u32];
    let new_pos = [3u32, 1u32];
    let cfg = RopeConfig::new(d, 10000.0);

    // Interleaved forward RoPE at the given positions (CPU reference).
    let rope_forward = |pos: &[u32]| -> Vec<f32> {
        let mut out = x.clone();
        for si in 0..s {
            for i in 0..d / 2 {
                let freq = 1.0f32 / 10000f32.powf((2 * i) as f32 / d as f32);
                let (sn, cs) = (pos[si] as f32 * freq).sin_cos();
                let i0 = si * d + 2 * i;
                let i1 = i0 + 1;
                let (x0, x1) = (x[i0], x[i1]);
                out[i0] = x0 * cs - x1 * sn;
                out[i1] = x0 * sn + x1 * cs;
            }
        }
        out
    };

    let k_data = rope_forward(&old_pos);
    let k = dev
        .from_cpu(&k_data, &Shape::new(vec![b, s, d]), DType::F32)
        .unwrap();
    let (out, handle) = dev
        .rerope(k.as_ref(), &old_pos, &new_pos, &cfg, &Shape::new(vec![b, s, d]))
        .unwrap();
    handle.synchronize().unwrap();

    let got = out.to_cpu_vec_f32().unwrap();
    let want = rope_forward(&new_pos);
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "i={i}: got {g} want {w}");
    }
}

#[test]
fn test_metal_mla_absorbed_prefill_causal() {
    use grim_tensor::AttentionOps;
    let dev = MetalDevice::new(0).unwrap();
    let (q_len, heads, r, rope, kv_len, offset) = (2usize, 1usize, 4usize, 1usize, 4usize, 2usize);
    let d_total = r + rope;
    let kv_data: Vec<f32> = (0..kv_len * d_total).map(|i| ((i as f32) * 0.13).sin()).collect();
    let qa_data: Vec<f32> = (0..q_len * heads * r).map(|i| (i as f32) * 0.2 - 0.6).collect();
    let qr_data: Vec<f32> = (0..q_len * heads * rope).map(|i| 0.4 - (i as f32) * 0.1).collect();
    let inv = 1.0f32 / (d_total as f32).sqrt();

    let qa = dev.from_cpu(&qa_data, &Shape::new(vec![q_len, heads, r]), DType::F32).unwrap();
    let qr = dev.from_cpu(&qr_data, &Shape::new(vec![q_len, heads, rope]), DType::F32).unwrap();
    let kv = dev.from_cpu(&kv_data, &Shape::new(vec![kv_len, d_total]), DType::F32).unwrap();
    let out = dev.zeros(&Shape::new(vec![q_len, heads, r]), DType::F32).unwrap();
    let h = dev
        .mla_absorbed_prefill(qa.as_ref(), qr.as_ref(), kv.as_ref(), out.as_ref(), q_len, heads, r, rope, offset, kv_len, inv)
        .unwrap();
    h.synchronize().unwrap();

    let mut want = vec![0.0f32; q_len * heads * r];
    for qi in 0..q_len {
        let limit = (offset + qi + 1).min(kv_len);
        let mut scores = Vec::new();
        for t in 0..limit {
            let mut dot = 0.0f32;
            for i in 0..r {
                dot += qa_data[(qi * heads) * r + i] * kv_data[t * d_total + i];
            }
            dot += qr_data[qi * heads] * kv_data[t * d_total + r];
            scores.push(dot * inv);
        }
        let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for (t, e) in exps.iter().enumerate() {
            for i in 0..r {
                want[qi * r + i] += (e / sum) * kv_data[t * d_total + i];
            }
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_qkv_attention_alibi() {
    use grim_tensor::AttentionOps;
    let dev = MetalDevice::new(0).unwrap();
    let (seq, heads, kv_heads, hd, kv_seq) = (2usize, 2usize, 1usize, 2usize, 2usize);
    let q_data: Vec<f32> = (0..seq * heads * hd).map(|i| (i as f32) * 0.3 - 0.5).collect();
    let k_data: Vec<f32> = (0..kv_seq * kv_heads * hd).map(|i| (i as f32) * 0.2 + 0.1).collect();
    let v_data: Vec<f32> = (0..kv_seq * kv_heads * hd).map(|i| 1.0 - (i as f32) * 0.1).collect();
    let slopes = [0.5f32, 0.25];
    let q = dev.from_cpu(&q_data, &Shape::new(vec![seq, heads, hd]), DType::F32).unwrap();
    let k = dev.from_cpu(&k_data, &Shape::new(vec![kv_seq, kv_heads, hd]), DType::F32).unwrap();
    let v = dev.from_cpu(&v_data, &Shape::new(vec![kv_seq, kv_heads, hd]), DType::F32).unwrap();
    let sl = dev.from_cpu(&slopes, &Shape::new(vec![heads]), DType::F32).unwrap();
    let (out, handle) = dev
        .qkv_attention_alibi(q.as_ref(), k.as_ref(), v.as_ref(), kv_heads, kv_seq, 0, None, sl.as_ref(), &Shape::new(vec![seq, heads, hd]))
        .unwrap();
    handle.synchronize().unwrap();

    let inv = 1.0f32 / (hd as f32).sqrt();
    let mut want = vec![0.0f32; seq * heads * hd];
    for i in 0..seq {
        for h in 0..heads {
            let hi = (i + 1).min(kv_seq);
            let mut scores = Vec::new();
            for t in 0..hi {
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q_data[(i * heads + h) * hd + d] * k_data[t * hd + d];
                }
                scores.push(dot * inv + slopes[h] * (t as f32 - i as f32));
            }
            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (t, e) in exps.iter().enumerate() {
                for d in 0..hd {
                    want[(i * heads + h) * hd + d] += (e / sum) * v_data[t * hd + d];
                }
            }
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_mla_absorbed_decode_scaled() {
    use grim_tensor::AttentionOps;
    let dev = MetalDevice::new(0).unwrap();
    let (heads, r, rope, seq) = (2usize, 4usize, 2usize, 3usize);
    let d_total = r + rope;
    let q_abs_data: Vec<f32> = (0..heads * r).map(|i| (i as f32) * 0.3 - 0.5).collect();
    let q_rope_data: Vec<f32> = (0..heads * rope).map(|i| 0.7 - (i as f32) * 0.2).collect();
    let kv_data: Vec<f32> = (0..seq * d_total).map(|i| ((i as f32) * 0.11).sin()).collect();

    let q_abs = dev.from_cpu(&q_abs_data, &Shape::new(vec![heads, r]), DType::F32).unwrap();
    let q_rope = dev.from_cpu(&q_rope_data, &Shape::new(vec![heads, rope]), DType::F32).unwrap();
    let kv = dev.from_cpu(&kv_data, &Shape::new(vec![seq, d_total]), DType::F32).unwrap();

    for scale in [1.0f32 / (d_total as f32).sqrt(), 0.5] {
        let out = dev.zeros(&Shape::new(vec![heads, r]), DType::F32).unwrap();
        let h = dev
            .mla_absorbed_decode_scaled(
                q_abs.as_ref(), q_rope.as_ref(), kv.as_ref(), None, out.as_ref(),
                heads, r, rope, r, seq, 0, 0, scale,
            )
            .unwrap();
        h.synchronize().unwrap();

        let mut want = vec![0.0f32; heads * r];
        for h_i in 0..heads {
            let qa = &q_abs_data[h_i * r..(h_i + 1) * r];
            let qr = &q_rope_data[h_i * rope..(h_i + 1) * rope];
            let mut scores = vec![0.0f32; seq];
            let mut mx = f32::NEG_INFINITY;
            for t in 0..seq {
                let slot = &kv_data[t * d_total..(t + 1) * d_total];
                let mut dot = 0.0f32;
                for i in 0..r { dot += qa[i] * slot[i]; }
                for i in 0..rope { dot += qr[i] * slot[r + i]; }
                scores[t] = dot * scale;
                mx = mx.max(scores[t]);
            }
            let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
            let inv: f32 = 1.0 / exps.iter().sum::<f32>();
            for (t, e) in exps.iter().enumerate() {
                for i in 0..r { want[h_i * r + i] += e * inv * kv_data[t * d_total + i]; }
            }
        }
        let got = out.to_cpu_vec_f32().unwrap();
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!((g - w).abs() < 1e-4, "scale {scale} out[{i}]: got {g} want {w}");
        }
    }
}

#[test]
fn test_metal_qkv_attention_i8() {
    use grim_tensor::AttentionOps;
    let dev = MetalDevice::new(0).unwrap();
    let (seq, heads, kv_heads, hd, kv_seq) = (2usize, 2usize, 1usize, 2usize, 2usize);
    let q_data: Vec<f32> = (0..seq * heads * hd).map(|i| (i as f32) * 0.3 - 0.5).collect();
    let k_codes: Vec<u8> = (0..kv_seq * kv_heads * hd).map(|i| (i * 37 + 100) as u8).collect();
    let v_codes: Vec<u8> = (0..kv_seq * kv_heads * hd).map(|i| (i * 53 + 60) as u8).collect();
    let k_scales: Vec<f32> = (0..kv_seq * kv_heads).map(|i| 0.1 + i as f32 * 0.05).collect();
    let v_scales: Vec<f32> = (0..kv_seq * kv_heads).map(|i| 0.2 - i as f32 * 0.05).collect();

    let q = dev.from_cpu(&q_data, &Shape::new(vec![seq, heads, hd]), DType::F32).unwrap();
    let u8_dtype = DType { arith: ArithType::U8, storage: Storage::Native };
    let kc = dev.from_cpu_bytes(&k_codes, &Shape::new(vec![k_codes.len()]), u8_dtype.clone()).unwrap();
    let vc = dev.from_cpu_bytes(&v_codes, &Shape::new(vec![v_codes.len()]), u8_dtype).unwrap();
    let ks = dev.from_cpu(&k_scales, &Shape::new(vec![k_scales.len()]), DType::F32).unwrap();
    let vs = dev.from_cpu(&v_scales, &Shape::new(vec![v_scales.len()]), DType::F32).unwrap();

    let (out, handle) = dev
        .qkv_attention_i8(q.as_ref(), kc.as_ref(), ks.as_ref(), vc.as_ref(), vs.as_ref(), kv_heads, kv_seq, 0, None, &Shape::new(vec![seq, heads, hd]))
        .unwrap();
    handle.synchronize().unwrap();

    let inv = 1.0f32 / (hd as f32).sqrt();
    let dec = |c: u8, sc: f32| ((c as f32) - 128.0) / 127.0 * sc;
    let mut want = vec![0.0f32; seq * heads * hd];
    for i in 0..seq {
        for h in 0..heads {
            let hi = (i + 1).min(kv_seq);
            let mut scores = Vec::new();
            for t in 0..hi {
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q_data[(i * heads + h) * hd + d] * dec(k_codes[t * hd + d], k_scales[t]);
                }
                scores.push(dot * inv);
            }
            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (t, e) in exps.iter().enumerate() {
                for d in 0..hd {
                    want[(i * heads + h) * hd + d] += (e / sum) * dec(v_codes[t * hd + d], v_scales[t]);
                }
            }
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_qkv_attention_i4() {
    use grim_tensor::AttentionOps;
    let dev = MetalDevice::new(0).unwrap();
    let (seq, heads, kv_heads, hd, kv_seq) = (2usize, 2usize, 1usize, 2usize, 2usize);
    let n_kv = kv_seq * kv_heads * hd;
    let code = |e: usize| -> u8 { ((e * 3 + 5) & 0xF) as u8 };
    let pack = |f: &dyn Fn(usize) -> u8, n: usize| -> Vec<u8> {
        let v: Vec<u8> = (0..n).map(f).collect();
        v.chunks(2)
            .map(|c| if c.len() == 2 { c[0] | (c[1] << 4) } else { c[0] })
            .collect()
    };
    let vcode = |e: usize| -> u8 { ((e * 7 + 1) & 0xF) as u8 };
    let k_codes = pack(&code, n_kv);
    let v_codes = pack(&vcode, n_kv);
    let k_scales: Vec<f32> = (0..kv_seq * kv_heads).map(|i| 0.1 + i as f32 * 0.05).collect();
    let v_scales: Vec<f32> = (0..kv_seq * kv_heads).map(|i| 0.2 - i as f32 * 0.05).collect();
    let q_data: Vec<f32> = (0..seq * heads * hd).map(|i| (i as f32) * 0.3 - 0.5).collect();

    let q = dev.from_cpu(&q_data, &Shape::new(vec![seq, heads, hd]), DType::F32).unwrap();
    let u8_dtype = DType { arith: ArithType::U8, storage: Storage::Native };
    let kc = dev.from_cpu_bytes(&k_codes, &Shape::new(vec![k_codes.len()]), u8_dtype.clone()).unwrap();
    let vc = dev.from_cpu_bytes(&v_codes, &Shape::new(vec![v_codes.len()]), u8_dtype).unwrap();
    let ks = dev.from_cpu(&k_scales, &Shape::new(vec![k_scales.len()]), DType::F32).unwrap();
    let vs = dev.from_cpu(&v_scales, &Shape::new(vec![v_scales.len()]), DType::F32).unwrap();

    let (out, handle) = dev
        .qkv_attention_i4(q.as_ref(), kc.as_ref(), ks.as_ref(), vc.as_ref(), vs.as_ref(), kv_heads, kv_seq, 0, None, &Shape::new(vec![seq, heads, hd]))
        .unwrap();
    handle.synchronize().unwrap();

    let inv = 1.0f32 / (hd as f32).sqrt();
    let dec = |c: u8, sc: f32| ((c as f32) - 7.0) / 7.0 * sc;
    let mut want = vec![0.0f32; seq * heads * hd];
    for i in 0..seq {
        for h in 0..heads {
            let hi = (i + 1).min(kv_seq);
            let mut scores = Vec::new();
            for t in 0..hi {
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q_data[(i * heads + h) * hd + d] * dec(code(t * hd + d), k_scales[t]);
                }
                scores.push(dot * inv);
            }
            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (t, e) in exps.iter().enumerate() {
                for d in 0..hd {
                    want[(i * heads + h) * hd + d] += (e / sum) * dec(vcode(t * hd + d), v_scales[t]);
                }
            }
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_qkv_attention_i2v4() {
    use grim_tensor::AttentionOps;
    let dev = MetalDevice::new(0).unwrap();
    let (seq, heads, kv_heads, hd, kv_seq) = (2usize, 2usize, 1usize, 4usize, 2usize);
    let n_kv = kv_seq * kv_heads * hd;
    let code = |e: usize| -> u8 { ((e * 3 + 5) & 0xF) as u8 };
    let pack2 = |f: &dyn Fn(usize) -> u8, n: usize| -> Vec<u8> {
        let v: Vec<u8> = (0..n).map(f).collect();
        v.chunks(4)
            .map(|c| {
                let mut b = 0u8;
                for (i, &x) in c.iter().enumerate() {
                    b |= x << (2 * i);
                }
                b
            })
            .collect()
    };
    let pack = |f: &dyn Fn(usize) -> u8, n: usize| -> Vec<u8> {
        let v: Vec<u8> = (0..n).map(f).collect();
        v.chunks(2)
            .map(|c| if c.len() == 2 { c[0] | (c[1] << 4) } else { c[0] })
            .collect()
    };
    let vcode = |e: usize| -> u8 { ((e * 7 + 1) & 0xF) as u8 };
    let code2 = |e: usize| -> u8 { code(e) & 0x3 };
    let k_codes = pack2(&code2, n_kv);
    let v_codes = pack(&vcode, n_kv);
    let k_scales: Vec<f32> = (0..kv_seq * kv_heads).map(|i| 0.1 + i as f32 * 0.05).collect();
    let v_scales: Vec<f32> = (0..kv_seq * kv_heads).map(|i| 0.2 - i as f32 * 0.05).collect();
    let q_data: Vec<f32> = (0..seq * heads * hd).map(|i| (i as f32) * 0.3 - 0.5).collect();

    let q = dev.from_cpu(&q_data, &Shape::new(vec![seq, heads, hd]), DType::F32).unwrap();
    let u8_dtype = DType { arith: ArithType::U8, storage: Storage::Native };
    let kc = dev.from_cpu_bytes(&k_codes, &Shape::new(vec![k_codes.len()]), u8_dtype.clone()).unwrap();
    let vc = dev.from_cpu_bytes(&v_codes, &Shape::new(vec![v_codes.len()]), u8_dtype).unwrap();
    let ks = dev.from_cpu(&k_scales, &Shape::new(vec![k_scales.len()]), DType::F32).unwrap();
    let vs = dev.from_cpu(&v_scales, &Shape::new(vec![v_scales.len()]), DType::F32).unwrap();

    let (out, handle) = dev
        .qkv_attention_i2v4(q.as_ref(), kc.as_ref(), ks.as_ref(), vc.as_ref(), vs.as_ref(), kv_heads, kv_seq, 0, None, &Shape::new(vec![seq, heads, hd]))
        .unwrap();
    handle.synchronize().unwrap();

    let inv = 1.0f32 / (hd as f32).sqrt();
    let dec = |c: u8, sc: f32| ((c as f32) - 7.0) / 7.0 * sc;
    let mut want = vec![0.0f32; seq * heads * hd];
    for i in 0..seq {
        for h in 0..heads {
            let hi = (i + 1).min(kv_seq);
            let mut scores = Vec::new();
            for t in 0..hi {
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q_data[(i * heads + h) * hd + d] * ((code2(t * hd + d) as f32) - 1.0) * k_scales[t];
                }
                scores.push(dot * inv);
            }
            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (t, e) in exps.iter().enumerate() {
                for d in 0..hd {
                    want[(i * heads + h) * hd + d] += (e / sum) * dec(vcode(t * hd + d), v_scales[t]);
                }
            }
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_qkv_attention_paged_quant_int8() {
    use grim_tensor::{AttentionOps, PagedKvQuantFormat};
    let dev = MetalDevice::new(0).unwrap();
    let (page_size, max_blocks, kv_seq, kv_heads, heads, hd) = (2usize, 2usize, 3usize, 1usize, 1usize, 2usize);
    let k_scale = 0.5f32;
    let v_scale = 0.25f32;

    let k_codes: [i8; 8] = [10, -5, 1, 2, -3, 4, 7, -8];
    let v_codes: [i8; 8] = [1, 2, -3, 4, 5, -6, 7, 8];
    let ku: Vec<u8> = k_codes.iter().map(|&c| c as u8).collect();
    let vu: Vec<u8> = v_codes.iter().map(|&c| c as u8).collect();
    let table: Vec<u8> = [0u32, 1].iter().flat_map(|b| b.to_le_bytes()).collect();
    let u8_dtype = DType { arith: ArithType::U8, storage: Storage::Native };

    let q = dev.from_cpu(&[1.0, 2.0], &Shape::new(vec![1, heads, hd]), DType::F32).unwrap();
    let bt = dev.from_cpu_bytes(&table, &Shape::new(vec![2]), u8_dtype.clone()).unwrap();
    let kp = dev.from_cpu_bytes(&ku, &Shape::new(vec![ku.len()]), u8_dtype.clone()).unwrap();
    let vp = dev.from_cpu_bytes(&vu, &Shape::new(vec![vu.len()]), u8_dtype).unwrap();

    let (out, handle) = dev
        .qkv_attention_paged_quant(
            q.as_ref(), bt.as_ref(), kp.as_ref(), vp.as_ref(), kv_heads, max_blocks,
            page_size, kv_seq, 0, &Shape::new(vec![1, heads, hd]),
            PagedKvQuantFormat::Int8, k_scale, v_scale,
        )
        .unwrap();
    handle.synchronize().unwrap();

    let inv = 1.0f32 / (hd as f32).sqrt();
    let mut scores = Vec::new();
    for j in 0..kv_seq {
        let phys = [0usize, 1][j / page_size];
        let entry = (phys * page_size + j % page_size) * hd;
        let mut dot = 0.0f32;
        for d in 0..hd {
            dot += [1.0f32, 2.0][d] * (k_codes[entry + d] as f32) * k_scale;
        }
        scores.push(dot * inv);
    }
    let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut want = vec![0.0f32; hd];
    for (j, e) in exps.iter().enumerate() {
        let phys = [0usize, 1][j / page_size];
        let entry = (phys * page_size + j % page_size) * hd;
        for d in 0..hd {
            want[d] += (e / sum) * (v_codes[entry + d] as f32) * v_scale;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_qkv_attention_whitecrow() {
    use grim_tensor::AttentionOps;
    let dev = MetalDevice::new(0).unwrap();
    let (seq, heads, kv_heads, hd, kv_seq) = (1usize, 1usize, 1usize, 128usize, 1usize);
    let zero = 1u8;
    let build = |mul: u8| -> Vec<u8> {
        let mut b = vec![0u8; 67];
        for j in 0..64 {
            let n0 = ((j * 2 % 8) as u8 + mul) % 8 + 1;
            let n1 = ((j * 2 + 1) % 8) as u8 + mul % 2 + 1;
            b[j] = (n0 & 0x0F) | ((n1 & 0x0F) << 4);
        }
        b[64] = 0x80; // bf16 1.0 = 0x3F80
        b[65] = 0x3F;
        b[66] = zero;
        b
    };
    let k_codes = build(0);
    let v_codes = build(3);
    let u8_dtype = DType { arith: ArithType::U8, storage: Storage::Native };
    let q = dev.from_cpu(&vec![1.0f32; hd], &Shape::new(vec![1, heads, hd]), DType::F32).unwrap();
    let ka = dev.from_cpu_bytes(&k_codes, &Shape::new(vec![k_codes.len()]), u8_dtype.clone()).unwrap();
    let va = dev.from_cpu_bytes(&v_codes, &Shape::new(vec![v_codes.len()]), u8_dtype).unwrap();

    let (out, handle) = dev
        .qkv_attention_whitecrow(q.as_ref(), ka.as_ref(), va.as_ref(), kv_heads, kv_seq, 0, None, &Shape::new(vec![seq, heads, hd]))
        .unwrap();
    handle.synchronize().unwrap();

    // Single query over a single key: softmax is 1, so out = dequant(v).
    let want: Vec<f32> = (0..hd)
        .map(|d| {
            let byte = v_codes[d >> 1];
            let nib = if d % 2 == 0 { byte & 0x0F } else { (byte >> 4) & 0x0F };
            1.0f32 * ((nib as i32) - zero as i32) as f32
        })
        .collect();
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-5, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_qkv_attention_paged_quant_fp8_e5m2() {
    use grim_tensor::{AttentionOps, PagedKvQuantFormat};
    let dev = MetalDevice::new(0).unwrap();
    let (page_size, max_blocks, kv_seq, kv_heads, heads, hd) = (2usize, 2usize, 3usize, 1usize, 1usize, 2usize);
    let k_scale = 0.5f32;
    let v_scale = 2.0f32;

    // Normal E4M3 values only (no NaN/subnormal edge cases).
    let k_fp8: [u8; 8] = [0x3C, 0x40, 0x34, 0xBC, 0x38, 0x30, 0x3C, 0x40];
    let v_fp8: [u8; 8] = [0x40, 0x34, 0x3C, 0xBC, 0x30, 0x38, 0x40, 0x3C];
    let table: Vec<u8> = [0u32, 1].iter().flat_map(|b| b.to_le_bytes()).collect();
    let u8_dtype = DType { arith: ArithType::U8, storage: Storage::Native };

    let q = dev.from_cpu(&[1.0, 2.0], &Shape::new(vec![1, heads, hd]), DType::F32).unwrap();
    let bt = dev.from_cpu_bytes(&table, &Shape::new(vec![2]), u8_dtype.clone()).unwrap();
    let kp = dev.from_cpu_bytes(&k_fp8, &Shape::new(vec![8]), u8_dtype.clone()).unwrap();
    let vp = dev.from_cpu_bytes(&v_fp8, &Shape::new(vec![8]), u8_dtype).unwrap();

    let (out, handle) = dev
        .qkv_attention_paged_quant(
            q.as_ref(), bt.as_ref(), kp.as_ref(), vp.as_ref(), kv_heads, max_blocks,
            page_size, kv_seq, 0, &Shape::new(vec![1, heads, hd]),
            PagedKvQuantFormat::Fp8E5M2, k_scale, v_scale,
        )
        .unwrap();
    handle.synchronize().unwrap();

    let e5m2 = |c: u8| -> f32 {
        let sign = if c & 0x80 != 0 { -1.0f32 } else { 1.0 };
        let exp = ((c >> 2) & 0x1F) as i32;
        let mant = (c & 0x03) as f32;
        if exp == 0 { sign * mant / 4.0 * 2.0f32.powi(-14) } else { sign * (1.0 + mant / 4.0) * 2.0f32.powi(exp - 15) }
    };
    let inv = 1.0f32 / (hd as f32).sqrt();
    let mut scores = Vec::new();
    for j in 0..kv_seq {
        let phys = [0usize, 1][j / page_size];
        let entry = (phys * page_size + j % page_size) * hd;
        let mut dot = 0.0f32;
        for d in 0..hd {
            dot += [1.0f32, 2.0][d] * e5m2(k_fp8[entry + d]) * k_scale;
        }
        scores.push(dot * inv);
    }
    let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut want = vec![0.0f32; hd];
    for (j, e) in exps.iter().enumerate() {
        let phys = [0usize, 1][j / page_size];
        let entry = (phys * page_size + j % page_size) * hd;
        for d in 0..hd {
            want[d] += (e / sum) * e5m2(v_fp8[entry + d]) * v_scale;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_qkv_attention_paged_quant_fp8_e4m3() {
    use grim_tensor::{AttentionOps, PagedKvQuantFormat};
    let dev = MetalDevice::new(0).unwrap();
    let (page_size, max_blocks, kv_seq, kv_heads, heads, hd) = (2usize, 2usize, 3usize, 1usize, 1usize, 2usize);
    let k_scale = 0.5f32;
    let v_scale = 2.0f32;

    // Normal E4M3 values only (no NaN/subnormal edge cases).
    let k_fp8: [u8; 8] = [0x38, 0x40, 0x30, 0xB8, 0x3C, 0x20, 0x38, 0x40];
    let v_fp8: [u8; 8] = [0x40, 0x30, 0x38, 0xB8, 0x20, 0x3C, 0x40, 0x38];
    let table: Vec<u8> = [0u32, 1].iter().flat_map(|b| b.to_le_bytes()).collect();
    let u8_dtype = DType { arith: ArithType::U8, storage: Storage::Native };

    let q = dev.from_cpu(&[1.0, 2.0], &Shape::new(vec![1, heads, hd]), DType::F32).unwrap();
    let bt = dev.from_cpu_bytes(&table, &Shape::new(vec![2]), u8_dtype.clone()).unwrap();
    let kp = dev.from_cpu_bytes(&k_fp8, &Shape::new(vec![8]), u8_dtype.clone()).unwrap();
    let vp = dev.from_cpu_bytes(&v_fp8, &Shape::new(vec![8]), u8_dtype).unwrap();

    let (out, handle) = dev
        .qkv_attention_paged_quant(
            q.as_ref(), bt.as_ref(), kp.as_ref(), vp.as_ref(), kv_heads, max_blocks,
            page_size, kv_seq, 0, &Shape::new(vec![1, heads, hd]),
            PagedKvQuantFormat::Fp8E4M3, k_scale, v_scale,
        )
        .unwrap();
    handle.synchronize().unwrap();

    let e4m3 = |c: u8| -> f32 {
        let sign = if c & 0x80 != 0 { -1.0f32 } else { 1.0 };
        let exp = ((c >> 3) & 0x0F) as i32;
        let mant = (c & 0x07) as f32;
        if exp == 0 { sign * mant * 2.0f32.powi(-9) } else { sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7) }
    };
    let inv = 1.0f32 / (hd as f32).sqrt();
    let mut scores = Vec::new();
    for j in 0..kv_seq {
        let phys = [0usize, 1][j / page_size];
        let entry = (phys * page_size + j % page_size) * hd;
        let mut dot = 0.0f32;
        for d in 0..hd {
            dot += [1.0f32, 2.0][d] * e4m3(k_fp8[entry + d]) * k_scale;
        }
        scores.push(dot * inv);
    }
    let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut want = vec![0.0f32; hd];
    for (j, e) in exps.iter().enumerate() {
        let phys = [0usize, 1][j / page_size];
        let entry = (phys * page_size + j % page_size) * hd;
        for d in 0..hd {
            want[d] += (e / sum) * e4m3(v_fp8[entry + d]) * v_scale;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_qkv_attention_paged_quant_int4() {
    use grim_tensor::{AttentionOps, PagedKvQuantFormat};
    let dev = MetalDevice::new(0).unwrap();
    let (page_size, max_blocks, kv_seq, kv_heads, heads, hd) = (2usize, 2usize, 3usize, 1usize, 1usize, 2usize);
    let k_scale = 0.5f32;
    let v_scale = 0.25f32;

    let k_codes: [i8; 8] = [1, -2, 3, -4, 5, -6, 7, -8];
    let v_codes: [i8; 8] = [-1, 2, -3, 4, -5, 6, -7, 8];
    let ku: Vec<u8> = k_codes.chunks(2).map(|c| ((c[0] as u8) & 0xF) | (((c[1] as u8) & 0xF) << 4)).collect();
    let vu: Vec<u8> = v_codes.chunks(2).map(|c| ((c[0] as u8) & 0xF) | (((c[1] as u8) & 0xF) << 4)).collect();
    let table: Vec<u8> = [0u32, 1].iter().flat_map(|b| b.to_le_bytes()).collect();
    let u8_dtype = DType { arith: ArithType::U8, storage: Storage::Native };

    let q = dev.from_cpu(&[1.0, 2.0], &Shape::new(vec![1, heads, hd]), DType::F32).unwrap();
    let bt = dev.from_cpu_bytes(&table, &Shape::new(vec![2]), u8_dtype.clone()).unwrap();
    let kp = dev.from_cpu_bytes(&ku, &Shape::new(vec![ku.len()]), u8_dtype.clone()).unwrap();
    let vp = dev.from_cpu_bytes(&vu, &Shape::new(vec![vu.len()]), u8_dtype).unwrap();

    let (out, handle) = dev
        .qkv_attention_paged_quant(
            q.as_ref(), bt.as_ref(), kp.as_ref(), vp.as_ref(), kv_heads, max_blocks,
            page_size, kv_seq, 0, &Shape::new(vec![1, heads, hd]),
            PagedKvQuantFormat::Int4, k_scale, v_scale,
        )
        .unwrap();
    handle.synchronize().unwrap();

    let inv = 1.0f32 / (hd as f32).sqrt();
    let mut scores = Vec::new();
    for j in 0..kv_seq {
        let phys = [0usize, 1][j / page_size];
        let entry = (phys * page_size + j % page_size) * hd;
        let mut dot = 0.0f32;
        for d in 0..hd {
            dot += [1.0f32, 2.0][d] * (k_codes[entry + d] as f32) * k_scale;
        }
        scores.push(dot * inv);
    }
    let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut want = vec![0.0f32; hd];
    for (j, e) in exps.iter().enumerate() {
        let phys = [0usize, 1][j / page_size];
        let entry = (phys * page_size + j % page_size) * hd;
        for d in 0..hd {
            want[d] += (e / sum) * (v_codes[entry + d] as f32) * v_scale;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_qkv_attention_paged_quant_fp4() {
    use grim_tensor::{AttentionOps, PagedKvQuantFormat};
    let dev = MetalDevice::new(0).unwrap();
    let (page_size, max_blocks, kv_seq, kv_heads, heads, hd) = (2usize, 2usize, 3usize, 1usize, 1usize, 2usize);
    let k_scale = 0.5f32;
    let v_scale = 0.25f32;

    let k_codes: [i8; 8] = [1, -2, 3, -4, 5, -6, 7, -8];
    let v_codes: [i8; 8] = [-1, 2, -3, 4, -5, 6, -7, 8];
    let ku: Vec<u8> = k_codes.chunks(2).map(|c| ((c[0] as u8) & 0xF) | (((c[1] as u8) & 0xF) << 4)).collect();
    let vu: Vec<u8> = v_codes.chunks(2).map(|c| ((c[0] as u8) & 0xF) | (((c[1] as u8) & 0xF) << 4)).collect();
    let table: Vec<u8> = [0u32, 1].iter().flat_map(|b| b.to_le_bytes()).collect();
    let u8_dtype = DType { arith: ArithType::U8, storage: Storage::Native };

    let q = dev.from_cpu(&[1.0, 2.0], &Shape::new(vec![1, heads, hd]), DType::F32).unwrap();
    let bt = dev.from_cpu_bytes(&table, &Shape::new(vec![2]), u8_dtype.clone()).unwrap();
    let kp = dev.from_cpu_bytes(&ku, &Shape::new(vec![ku.len()]), u8_dtype.clone()).unwrap();
    let vp = dev.from_cpu_bytes(&vu, &Shape::new(vec![vu.len()]), u8_dtype).unwrap();

    let (out, handle) = dev
        .qkv_attention_paged_quant(
            q.as_ref(), bt.as_ref(), kp.as_ref(), vp.as_ref(), kv_heads, max_blocks,
            page_size, kv_seq, 0, &Shape::new(vec![1, heads, hd]),
            PagedKvQuantFormat::Fp4E2M1, k_scale, v_scale,
        )
        .unwrap();
    handle.synchronize().unwrap();

    let e2m1 = |n: i8| -> f32 {
        let mag = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(n as usize) & 0x7];
        if n < 0 { -mag } else { mag }
    };
    let inv = 1.0f32 / (hd as f32).sqrt();
    let mut scores = Vec::new();
    for j in 0..kv_seq {
        let phys = [0usize, 1][j / page_size];
        let entry = (phys * page_size + j % page_size) * hd;
        let mut dot = 0.0f32;
        for d in 0..hd {
            dot += [1.0f32, 2.0][d] * e2m1(k_codes[entry + d]) * k_scale;
        }
        scores.push(dot * inv);
    }
    let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut want = vec![0.0f32; hd];
    for (j, e) in exps.iter().enumerate() {
        let phys = [0usize, 1][j / page_size];
        let entry = (phys * page_size + j % page_size) * hd;
        for d in 0..hd {
            want[d] += (e / sum) * e2m1(v_codes[entry + d]) * v_scale;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}


#[test]
fn test_metal_paged_mxfp4_decode_single() {
    use grim_tensor::{AttentionOps, PagedKvQuantFormat};
    let dev = MetalDevice::new(0).unwrap();
    // One slot, one head, head_dim = 1: out[0] is exactly dequant(v[0]).
    let v_bytes: [u8; 17] = std::array::from_fn(|j| if j == 0 { 127 } else { ((j * 5 + 1) & 0xFF) as u8 });
    let k_bytes: [u8; 17] = std::array::from_fn(|j| if j == 0 { 127 } else { ((j * 3 + 2) & 0xFF) as u8 });
    let table: Vec<u8> = 0u32.to_le_bytes().to_vec();
    let u8_dtype = DType { arith: ArithType::U8, storage: Storage::Native };
    let q = dev.from_cpu(&[1.0], &Shape::new(vec![1, 1, 1]), DType::F32).unwrap();
    let bt = dev.from_cpu_bytes(&table, &Shape::new(vec![1]), u8_dtype.clone()).unwrap();
    let kp = dev.from_cpu_bytes(&k_bytes, &Shape::new(vec![17]), u8_dtype.clone()).unwrap();
    let vp = dev.from_cpu_bytes(&v_bytes, &Shape::new(vec![17]), u8_dtype).unwrap();
    let v_scale = 0.25f32;

    let (out, handle) = dev
        .qkv_attention_paged_quant(
            q.as_ref(), bt.as_ref(), kp.as_ref(), vp.as_ref(), 1, 1, 1, 1, 0,
            &Shape::new(vec![1, 1, 1]), PagedKvQuantFormat::MxFp4, 0.5, v_scale,
        )
        .unwrap();
    handle.synchronize().unwrap();

    let nib = (v_bytes[1] & 0x0F) as i32;
    let mag = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(nib & 7) as usize];
    let want = (if nib & 8 != 0 { -mag } else { mag }) * v_scale;
    let got = out.to_cpu_vec_f32().unwrap()[0];
    assert!((got - want).abs() < 1e-5, "got {got} want {want}");
}

#[test]
fn test_metal_paged_mxfp8_decode_single() {
    use grim_tensor::{AttentionOps, PagedKvQuantFormat};
    let dev = MetalDevice::new(0).unwrap();
    // One slot, one head, head_dim = 1: out[0] is exactly dequant(v[0]).
    let v_bytes: [u8; 33] = std::array::from_fn(|j| if j == 0 { 127 } else { ((j * 11 + 5) & 0xFF) as u8 });
    let k_bytes: [u8; 33] = std::array::from_fn(|j| if j == 0 { 127 } else { ((j * 7 + 3) & 0xFF) as u8 });
    let table: Vec<u8> = 0u32.to_le_bytes().to_vec();
    let u8_dtype = DType { arith: ArithType::U8, storage: Storage::Native };
    let q = dev.from_cpu(&[1.0], &Shape::new(vec![1, 1, 1]), DType::F32).unwrap();
    let bt = dev.from_cpu_bytes(&table, &Shape::new(vec![1]), u8_dtype.clone()).unwrap();
    let kp = dev.from_cpu_bytes(&k_bytes, &Shape::new(vec![33]), u8_dtype.clone()).unwrap();
    let vp = dev.from_cpu_bytes(&v_bytes, &Shape::new(vec![33]), u8_dtype).unwrap();
    let v_scale = 0.25f32;

    let (out, handle) = dev
        .qkv_attention_paged_quant(
            q.as_ref(), bt.as_ref(), kp.as_ref(), vp.as_ref(), 1, 1, 1, 1, 0,
            &Shape::new(vec![1, 1, 1]), PagedKvQuantFormat::MxFp8, 0.5, v_scale,
        )
        .unwrap();
    handle.synchronize().unwrap();

    let code = v_bytes[1];
    let sign = if code & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((code >> 3) & 0x0F) as i32;
    let mant = (code & 0x07) as f32;
    let e4m3 = if exp == 0 {
        sign * mant * 2.0f32.powi(-9)
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    };
    let want = e4m3 * v_scale;
    let got = out.to_cpu_vec_f32().unwrap()[0];
    assert!((got - want).abs() < 1e-5, "got {got} want {want}");
}

#[test]
fn test_metal_paged_nvfp4_decode_single() {
    use grim_tensor::{AttentionOps, PagedKvQuantFormat};
    let dev = MetalDevice::new(0).unwrap();
    // One slot, one head, head_dim = 1: out[0] is exactly dequant(v[0]).
    let v_bytes: [u8; 9] = [0x40, 0x0A, 0x30, 0x55, 0x1B, 0x70, 0x02, 0x62, 0x47];
    let k_bytes: [u8; 9] = [0x38, 0x03, 0x51, 0x2A, 0x60, 0x0C, 0x44, 0x11, 0x77];
    let table: Vec<u8> = 0u32.to_le_bytes().to_vec();
    let u8_dtype = DType { arith: ArithType::U8, storage: Storage::Native };
    let q = dev.from_cpu(&[1.0], &Shape::new(vec![1, 1, 1]), DType::F32).unwrap();
    let bt = dev.from_cpu_bytes(&table, &Shape::new(vec![1]), u8_dtype.clone()).unwrap();
    let kp = dev.from_cpu_bytes(&k_bytes, &Shape::new(vec![9]), u8_dtype.clone()).unwrap();
    let vp = dev.from_cpu_bytes(&v_bytes, &Shape::new(vec![9]), u8_dtype).unwrap();

    let (out, handle) = dev
        .qkv_attention_paged_quant(
            q.as_ref(), bt.as_ref(), kp.as_ref(), vp.as_ref(), 1, 1, 1, 1, 0,
            &Shape::new(vec![1, 1, 1]), PagedKvQuantFormat::NvFp4, 1.0, 1.0,
        )
        .unwrap();
    handle.synchronize().unwrap();

    let e4m3 = |c: u8| -> f32 {
        let sign = if c & 0x80 != 0 { -1.0f32 } else { 1.0 };
        let exp = ((c >> 3) & 0x0F) as i32;
        let mant = (c & 0x07) as f32;
        if exp == 0 { sign * mant * 2.0f32.powi(-9) } else { sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7) }
    };
    let e2m1 = |n: i32| -> f32 {
        let mag = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(n & 7) as usize];
        if n & 8 != 0 { -mag } else { mag }
    };
    let nib = (v_bytes[1] & 0x0F) as i32;
    let want = e2m1(nib) * e4m3(v_bytes[0]);
    let got = out.to_cpu_vec_f32().unwrap()[0];
    assert!((got - want).abs() < 1e-5, "got {got} want {want}");
}

#[test]
fn test_metal_paged_nutfp4_decode_single() {
    use grim_tensor::{AttentionOps, PagedKvQuantFormat};
    let dev = MetalDevice::new(0).unwrap();
    let u8_dtype = DType { arith: ArithType::U8, storage: Storage::Native };
    let table: Vec<u8> = 0u32.to_le_bytes().to_vec();
    let bt = dev.from_cpu_bytes(&table, &Shape::new(vec![1]), u8_dtype.clone()).unwrap();
    let q = dev.from_cpu(&[1.0], &Shape::new(vec![1, 1, 1]), DType::F32).unwrap();

    // (scale byte, code byte, expected value); single KV slot -> out = dequant(v).
    let cases = [
        (0x80u8, 0x03u8, 1.5f32 * 2.0f32), // regular E2M1 nibble 3 at block scale 2
        (0x81u8, 0x00u8, 2.5f32 * 2.0f32), // special magnitude selected by sel = 1
        (0x83u8, 0x00u8, -2.5f32 * 2.0f32), // sel = 3 -> negative special
    ];
    for (scale_byte, code_byte, want) in cases {
        let v_bytes: [u8; 9] = [scale_byte, code_byte, 0, 0, 0, 0, 0, 0, 0];
        let k_bytes: [u8; 9] = [0x80, 0x02, 0, 0, 0, 0, 0, 0, 0];
        let kp = dev.from_cpu_bytes(&k_bytes, &Shape::new(vec![9]), u8_dtype.clone()).unwrap();
        let vp = dev.from_cpu_bytes(&v_bytes, &Shape::new(vec![9]), u8_dtype.clone()).unwrap();
        let (out, handle) = dev
            .qkv_attention_paged_quant(
                q.as_ref(), bt.as_ref(), kp.as_ref(), vp.as_ref(), 1, 1, 1, 1, 0,
                &Shape::new(vec![1, 1, 1]), PagedKvQuantFormat::NutFp4, 1.0, 1.0,
            )
            .unwrap();
        handle.synchronize().unwrap();
        let got = out.to_cpu_vec_f32().unwrap()[0];
        assert!((got - want).abs() < 1e-5, "scale {scale_byte:#x} code {code_byte:#x}: got {got} want {want}");
    }
}

#[test]
fn test_metal_moe_align_block_size() {
    let dev = MetalDevice::new(0).unwrap();
    let (num_tokens, topk, num_experts, block) = (3usize, 2usize, 2usize, 2usize);
    let padded = 8usize;
    let ids: [u32; 6] = [0, 1, 0, 1, 1, 0];
    let weights: [f32; 6] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    let u32_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let u32_dtype = DType { arith: ArithType::U32, storage: Storage::Native };

    let topk_ids = dev.from_cpu_bytes(&u32_bytes(&ids), &Shape::new(vec![6]), u32_dtype.clone()).unwrap();
    let topk_weights = dev.from_cpu(&weights, &Shape::new(vec![6]), DType::F32).unwrap();
    let sorted_token_ids = dev.zeros(&Shape::new(vec![padded]), DType::U32).unwrap();
    let sorted_expert_ids = dev.zeros(&Shape::new(vec![padded]), DType::U32).unwrap();
    let sorted_weights = dev.zeros(&Shape::new(vec![padded]), DType::F32).unwrap();
    let counts = dev.zeros(&Shape::new(vec![num_experts]), DType::U32).unwrap();
    let post = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();

    let h = dev
        .moe_align_block_size(
            topk_ids.as_ref(), topk_weights.as_ref(), sorted_token_ids.as_ref(),
            sorted_expert_ids.as_ref(), sorted_weights.as_ref(), counts.as_ref(),
            post.as_ref(), num_tokens, topk, num_experts, block,
        )
        .unwrap();
    h.synchronize().unwrap();

    let read_u32 = |s: &dyn BackendStorage| -> Vec<u32> {
        s.to_cpu_vec_f32().unwrap().iter().map(|v| v.to_bits()).collect()
    };
    assert_eq!(read_u32(post.as_ref()), vec![padded as u32]);
    // Expert 0 owns pairs 0,2,5 (tokens 0,1,2); expert 1 owns 1,3,4.
    assert_eq!(
        read_u32(sorted_token_ids.as_ref())[..padded],
        [0, 1, 2, num_tokens as u32, 0, 1, 2, num_tokens as u32]
    );
    assert_eq!(
        read_u32(sorted_expert_ids.as_ref())[..padded],
        [0, 0, 0, 0, 1, 1, 1, 1]
    );
    let w = sorted_weights.to_cpu_vec_f32().unwrap();
    assert_eq!(&w[..3], &[0.1, 0.3, 0.6]);
    assert_eq!(&w[4..7], &[0.2, 0.4, 0.5]);
}

#[test]
fn test_metal_moe_grouped_matches_fused() {
    let dev = MetalDevice::new(0).unwrap();
    let (batch, hidden, inter, experts) = (2u32, 2u32, 2u32, 2u32);
    let x_data = [1.0f32, 2.0, 3.0, 4.0];
    let gate: Vec<f32> = (0..(experts * inter * hidden) as usize).map(|i| 0.1 + i as f32 * 0.01).collect();
    let up: Vec<f32> = (0..(experts * inter * hidden) as usize).map(|i| 0.2 + i as f32 * 0.02).collect();
    let down: Vec<f32> = (0..(experts * hidden * inter) as usize).map(|i| 0.3 + i as f32 * 0.03).collect();
    let tok = [0.0f32, 1.0];
    let exp = [1.0f32, 0.0];
    let wts = [1.0f32, 1.0];
    let shape = |n: usize| Shape::new(vec![n]);

    let x = dev.from_cpu(&x_data, &shape(4), DType::F32).unwrap();
    let gw = dev.from_cpu(&gate, &shape(gate.len()), DType::F32).unwrap();
    let uw = dev.from_cpu(&up, &shape(up.len()), DType::F32).unwrap();
    let dw = dev.from_cpu(&down, &shape(down.len()), DType::F32).unwrap();
    let t = dev.from_cpu(&tok, &shape(2), DType::F32).unwrap();
    let e = dev.from_cpu(&exp, &shape(2), DType::F32).unwrap();
    let w = dev.from_cpu(&wts, &shape(2), DType::F32).unwrap();

    let (out_fused, h) = dev
        .moe_fused_dispatch(x.as_ref(), gw.as_ref(), uw.as_ref(), dw.as_ref(), t.as_ref(), e.as_ref(), w.as_ref(), &Shape::new(vec![batch as usize, hidden as usize]), hidden, inter, experts, batch, 0.5)
        .unwrap();
    h.synchronize().unwrap();

    // Same routing, expressed as the aligned sorted layout (topk = 1).
    let u32_dtype = DType { arith: ArithType::U32, storage: Storage::Native };
    let ids: Vec<u8> = exp.iter().flat_map(|v| (*v as u32).to_le_bytes()).collect();
    let topk_ids = dev.from_cpu_bytes(&ids, &shape(2), u32_dtype.clone()).unwrap();
    let padded = 2usize;
    let s_tok = dev.zeros(&shape(padded), DType::U32).unwrap();
    let s_exp = dev.zeros(&shape(padded), DType::U32).unwrap();
    let s_w = dev.zeros(&shape(padded), DType::F32).unwrap();
    let counts = dev.zeros(&shape(experts as usize), DType::U32).unwrap();
    let post = dev.zeros(&shape(1), DType::U32).unwrap();
    let h = dev
        .moe_align_block_size(topk_ids.as_ref(), w.as_ref(), s_tok.as_ref(), s_exp.as_ref(), s_w.as_ref(), counts.as_ref(), post.as_ref(), 2, 1, experts as usize, 1)
        .unwrap();
    h.synchronize().unwrap();

    let (out_grouped, h) = dev
        .moe_fused_grouped(x.as_ref(), gw.as_ref(), uw.as_ref(), dw.as_ref(), s_tok.as_ref(), s_exp.as_ref(), s_w.as_ref(), &Shape::new(vec![batch as usize, hidden as usize]), hidden, inter, experts, batch, 0.5)
        .unwrap();
    h.synchronize().unwrap();

    let a = out_fused.to_cpu_vec_f32().unwrap();
    let b = out_grouped.to_cpu_vec_f32().unwrap();
    for (i, (f, g)) in a.iter().zip(b.iter()).enumerate() {
        assert!((f - g).abs() < 1e-4, "out[{i}]: fused {f} grouped {g}");
    }
}

#[test]
fn test_metal_moe_backward_dx() {
    let dev = MetalDevice::new(0).unwrap();
    let (batch, hidden, inter, experts) = (2u32, 2u32, 2u32, 2u32);
    let x_data = [1.0f32, 2.0, 3.0, 4.0];
    let gate: Vec<f32> = (0..(experts * inter * hidden) as usize).map(|i| 0.1 + i as f32 * 0.01).collect();
    let up: Vec<f32> = (0..(experts * inter * hidden) as usize).map(|i| 0.2 + i as f32 * 0.02).collect();
    let down: Vec<f32> = (0..(experts * hidden * inter) as usize).map(|i| 0.3 + i as f32 * 0.03).collect();
    let tok = [0.0f32, 1.0];
    let exp = [1.0f32, 0.0];
    let wts = [1.0f32, 1.0];
    let dout_data = [1.0f32, 1.0, 1.0, 1.0];
    let rsf = 0.5f32;
    let shape = |n: usize| Shape::new(vec![n]);

    let x = dev.from_cpu(&x_data, &shape(4), DType::F32).unwrap();
    let gw = dev.from_cpu(&gate, &shape(gate.len()), DType::F32).unwrap();
    let uw = dev.from_cpu(&up, &shape(up.len()), DType::F32).unwrap();
    let dw = dev.from_cpu(&down, &shape(down.len()), DType::F32).unwrap();
    let t = dev.from_cpu(&tok, &shape(2), DType::F32).unwrap();
    let e = dev.from_cpu(&exp, &shape(2), DType::F32).unwrap();
    let w = dev.from_cpu(&wts, &shape(2), DType::F32).unwrap();
    let do_ = dev.from_cpu(&dout_data, &shape(4), DType::F32).unwrap();

    let (dx, h) = dev
        .moe_backward_dx(x.as_ref(), gw.as_ref(), uw.as_ref(), dw.as_ref(), t.as_ref(), e.as_ref(), w.as_ref(), do_.as_ref(), &Shape::new(vec![batch as usize, hidden as usize]), hidden, inter, batch, rsf)
        .unwrap();
    h.synchronize().unwrap();

    let hu = hidden as usize;
    let iu = inter as usize;
    let mut want = vec![0.0f32; (batch * hidden) as usize];
    for tok_i in 0..batch as usize {
        for j in 0..hu {
            let mut acc = 0.0f32;
            for p in 0..2usize {
                if tok[p] as usize != tok_i { continue; }
                let exp_id = exp[p] as usize;
                let w = rsf * wts[p];
                let gb = exp_id * iu * hu;
                let db = exp_id * hu * iu;
                for h_i in 0..hu {
                    let dh = dout_data[tok_i * hu + h_i] * w;
                    for i in 0..iu {
                        let mut g = 0.0f32;
                        let mut u = 0.0f32;
                        for tt in 0..hu {
                            let xv = x_data[tok_i * hu + tt];
                            g += gate[gb + i * hu + tt] * xv;
                            u += up[gb + i * hu + tt] * xv;
                        }
                        let sig = 1.0 / (1.0 + (-g).exp());
                        let silu = g * sig;
                        let dsilu = sig * (1.0 + g * (1.0 - sig));
                        let da = dh * down[db + h_i * iu + i];
                        acc += da * (dsilu * u * gate[gb + i * hu + j] + silu * up[gb + i * hu + j]);
                    }
                }
            }
            want[tok_i * hu + j] = acc;
        }
    }
    let got = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "dx[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_moe_backward_dw() {
    let dev = MetalDevice::new(0).unwrap();
    let (hidden, inter, experts, batch) = (1u32, 1u32, 1u32, 1u32);
    let x_data = [2.0f32];
    let gate = [1.5f32];
    let up = [0.5f32];
    let down = [2.0f32];
    let tok = [0.0f32];
    let exp = [0.0f32];
    let wts = [1.0f32];
    let dout = [1.0f32];
    let rsf = 1.0f32;
    let one = |v: &[f32]| dev.from_cpu(v, &Shape::new(vec![v.len()]), DType::F32).unwrap();

    let x = one(&x_data);
    let gw = one(&gate);
    let uw = one(&up);
    let dw = one(&down);
    let t = one(&tok);
    let e = one(&exp);
    let w = one(&wts);
    let do_ = one(&dout);

    let (d_gate, d_up, d_down, h) = dev
        .moe_backward_dw(x.as_ref(), gw.as_ref(), uw.as_ref(), dw.as_ref(), t.as_ref(), e.as_ref(), w.as_ref(), do_.as_ref(), hidden, inter, experts, batch, rsf)
        .unwrap();
    h.synchronize().unwrap();

    let g = gate[0] * x_data[0];
    let u = up[0] * x_data[0];
    let sig = 1.0 / (1.0 + (-g).exp());
    let silu = g * sig;
    let dsilu = sig * (1.0 + g * (1.0 - sig));
    let w = rsf * wts[0] * dout[0];
    let want_down = w * silu * u;
    let da = w * down[0];
    let want_gate = da * dsilu * u * x_data[0];
    let want_up = da * silu * x_data[0];

    let got_down = d_down.to_cpu_vec_f32().unwrap()[0];
    let got_gate = d_gate.to_cpu_vec_f32().unwrap()[0];
    let got_up = d_up.to_cpu_vec_f32().unwrap()[0];
    assert!((got_down - want_down).abs() < 1e-5, "d_down {got_down} vs {want_down}");
    assert!((got_gate - want_gate).abs() < 1e-5, "d_gate {got_gate} vs {want_gate}");
    assert!((got_up - want_up).abs() < 1e-5, "d_up {got_up} vs {want_up}");
}

#[test]
fn test_metal_fused_dequant_gemm_mxfp8() {
    use grim_tensor::QuantOps;
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 64usize);
    let groups = k.div_ceil(32);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();

    // MXFP8 B: per column row, `groups` x (E8M0 exponent + 32 E4M3 codes).
    let mut b_bytes = Vec::with_capacity(n * groups * 33);
    let mut b_codes = vec![vec![0u8; k]; n];
    let mut b_exps = vec![vec![0u8; groups]; n];
    for col in 0..n {
        for grp in 0..groups {
            let exp = 124u8 + ((col + grp) % 4) as u8;
            b_exps[col][grp] = exp;
            b_bytes.push(exp);
            for ig in 0..32 {
                let code = ((col * 31 + grp * 17 + ig * 5 + 3) % 0x70) as u8;
                b_codes[col][grp * 32 + ig] = code;
                b_bytes.push(code);
            }
        }
    }
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::FloatPack(FloatPackScheme::MxFp8) },
        )
        .unwrap();

    let (out, h) = dev
        .quantized_matmul(a.as_ref(), b.as_ref(), &[], QuantFormat::Q8_0, &Shape::new(vec![m, n]))
        .unwrap();
    h.synchronize().unwrap();

    let e4m3 = |c: u8| -> f32 {
        let sign = if c & 0x80 != 0 { -1.0f32 } else { 1.0 };
        let exp = ((c >> 3) & 0x0F) as i32;
        let mant = (c & 0x07) as f32;
        if exp == 0 { sign * mant * 2.0f32.powi(-9) } else { sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7) }
    };
    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                let grp = ki / 32;
                let blk_scale = 2.0f32.powi(b_exps[col][grp] as i32 - 127);
                acc += a_data[i * k + ki] * e4m3(b_codes[col][ki]) * blk_scale;
            }
            want[i * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_short_conv1d_causal_step() {
    use grim_tensor::RecurrentOps;
    let dev = MetalDevice::new(0).unwrap();
    let (batch, channels, ks) = (2usize, 2usize, 3usize);
    let x_data = [1.0f32, 2.0, 3.0, 4.0];
    let w_data = [0.5f32, 1.0, 2.0, -1.0, 0.25, 1.5];
    let bias_data = [0.1f32, -0.2];
    let state_data = [0.2f32, 0.4, -0.3, 0.6, 0.1, -0.5, 0.7, 0.9];

    let x = dev.from_cpu(&x_data, &Shape::new(vec![batch, channels]), DType::F32).unwrap();
    let w = dev.from_cpu(&w_data, &Shape::new(vec![channels, ks]), DType::F32).unwrap();
    let bias = dev.from_cpu(&bias_data, &Shape::new(vec![channels]), DType::F32).unwrap();
    let state = dev.from_cpu(&state_data, &Shape::new(vec![batch, channels, ks - 1]), DType::F32).unwrap();

    let (out, h) = dev
        .short_conv1d_causal_step(x.as_ref(), w.as_ref(), Some(bias.as_ref()), state.as_ref(), &Shape::new(vec![batch, channels]))
        .unwrap();
    h.synchronize().unwrap();

    let mut want = vec![0.0f32; batch * channels];
    let mut want_state = state_data;
    for b in 0..batch {
        for c in 0..channels {
            let idx = b * channels + c;
            let so = (b * channels + c) * (ks - 1);
            want[idx] = x_data[idx] * w_data[c * ks + ks - 1] + bias_data[c];
            for k in 0..ks - 1 {
                want[idx] += want_state[so + k] * w_data[c * ks + k];
            }
            for k in 0..ks - 2 {
                want_state[so + k] = want_state[so + k + 1];
            }
            want_state[so + ks - 2] = x_data[idx];
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-5, "out[{i}]: got {g} want {w}");
    }
    let got_state = state.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got_state.iter().zip(want_state.iter()).enumerate() {
        assert!((g - w).abs() < 1e-6, "state[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_kda_gated_delta_rule_step() {
    use grim_tensor::RecurrentOps;
    let dev = MetalDevice::new(0).unwrap();
    let (d_k, d_v) = (2usize, 2usize);
    let q_data = [1.0f32, 2.0];
    let k_data = [0.5f32, -1.0];
    let v_data = [3.0f32, 4.0];
    let beta_data = [0.5f32];
    let gate_data = [-1.0f32];
    let s0 = [1.0f32, 2.0, 3.0, 4.0];

    let q = dev.from_cpu(&q_data, &Shape::new(vec![d_k]), DType::F32).unwrap();
    let k = dev.from_cpu(&k_data, &Shape::new(vec![d_k]), DType::F32).unwrap();
    let v = dev.from_cpu(&v_data, &Shape::new(vec![d_v]), DType::F32).unwrap();
    let beta = dev.from_cpu(&beta_data, &Shape::new(vec![1]), DType::F32).unwrap();
    let gate = dev.from_cpu(&gate_data, &Shape::new(vec![1]), DType::F32).unwrap();
    let state = dev.from_cpu(&s0, &Shape::new(vec![d_v, d_k]), DType::F32).unwrap();

    let (out, h) = dev
        .kda_gated_delta_rule_step(q.as_ref(), k.as_ref(), v.as_ref(), beta.as_ref(), gate.as_ref(), state.as_ref(), d_k, d_v, &Shape::new(vec![d_v]))
        .unwrap();
    h.synchronize().unwrap();

    let decay = (-1.0f32).exp();
    let mut want_state = s0;
    let mut want_out = vec![0.0f32; d_v];
    for row in 0..d_v {
        let mut pred = 0.0f32;
        for col in 0..d_k {
            pred += k_data[col] * want_state[row * d_k + col];
        }
        let delta = beta_data[0] * (v_data[row] - pred);
        let mut y = 0.0f32;
        for col in 0..d_k {
            let ns = decay * want_state[row * d_k + col] + k_data[col] * delta;
            want_state[row * d_k + col] = ns;
            y += q_data[col] * ns;
        }
        want_out[row] = y;
    }

    let got_out = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got_out.iter().zip(want_out.iter()).enumerate() {
        assert!((g - w).abs() < 1e-5, "out[{i}]: got {g} want {w}");
    }
    let got_state = state.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got_state.iter().zip(want_state.iter()).enumerate() {
        assert!((g - w).abs() < 1e-5, "state[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_gemm_nvfp4() {
    use grim_tensor::QuantOps;
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 32usize);
    let subs = k.div_ceil(16);
    let e4m3 = |c: u8| -> f32 {
        let sign = if c & 0x80 != 0 { -1.0f32 } else { 1.0 };
        let exp = ((c >> 3) & 0x0F) as i32;
        let mant = (c & 0x07) as f32;
        if exp == 0 { sign * mant * 2.0f32.powi(-9) } else { sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7) }
    };
    let e2m1 = |c: i32| -> f32 { [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize] };
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();

    let mut b_bytes = Vec::new();
    let mut codes = vec![vec![0i32; k]; n];
    let mut scales = vec![vec![0f32; subs]; n];
    for col in 0..n {
        for sub in 0..subs {
            let sc = 0x38 + (((col + sub) % 4) as u8) * 2;
            b_bytes.push(sc);
            scales[col][sub] = e4m3(sc);
            for j in 0..8 {
                let lo = (((col * 13 + sub * 7 + j * 3) % 8) as u8) & 0x7;
                let hi = (((col * 5 + sub * 11 + j * 9) % 8) as u8) & 0x7;
                b_bytes.push(lo | (hi << 4));
                codes[col][sub * 16 + j * 2] = lo as i32;
                codes[col][sub * 16 + j * 2 + 1] = hi as i32;
            }
        }
    }
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev
        .from_cpu_bytes(&b_bytes, &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::FloatPack(FloatPackScheme::NvFp4) })
        .unwrap();
    let (out, h) = dev
        .quantized_matmul(a.as_ref(), b.as_ref(), &[], QuantFormat::Q8_0, &Shape::new(vec![m, n]))
        .unwrap();
    h.synchronize().unwrap();

    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                acc += a_data[i * k + ki] * e2m1(codes[col][ki]) * scales[col][ki / 16];
            }
            want[i * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_kda_gated_delta_rule_batched() {
    use grim_tensor::RecurrentOps;
    let dev = MetalDevice::new(0).unwrap();
    let (nv, nk, hd) = (2usize, 2usize, 2usize);
    let key_dim = nk * hd;
    let conv: Vec<f32> = (0..2 * key_dim + nv * hd)
        .map(|i| (i as f32) * 0.15 - 0.9)
        .collect();
    let alpha = [0.2f32, -0.1];
    let beta = [0.7f32, -0.4];
    let dt_bias = [0.1f32, 0.3];
    let ssm_a = [-0.5f32, -0.8];
    let norm_w = [1.0f32, 0.5];
    let s0: Vec<f32> = (0..nv * hd * hd).map(|i| (i as f32) * 0.1 - 0.3).collect();
    let eps = 1e-5f32;
    let one = |v: &[f32]| dev.from_cpu(v, &Shape::new(vec![v.len()]), DType::F32).unwrap();

    let co = one(&conv);
    let al = one(&alpha);
    let be = one(&beta);
    let dt = one(&dt_bias);
    let sa = one(&ssm_a);
    let nw = one(&norm_w);
    let st = one(&s0);

    let (out, h) = dev
        .kda_gated_delta_rule_batched(co.as_ref(), al.as_ref(), be.as_ref(), dt.as_ref(), sa.as_ref(), nw.as_ref(), None, st.as_ref(), nv, nk, hd, eps, &Shape::new(vec![nv, hd]))
        .unwrap();
    h.synchronize().unwrap();

    // Host reference following the recorded spec.
    let mut want_state = s0.clone();
    let mut want = vec![0.0f32; nv * hd];
    for h_i in 0..nv {
        let kh = h_i % nk;
        let q_raw = &conv[kh * hd..kh * hd + hd];
        let k_raw = &conv[key_dim + kh * hd..key_dim + kh * hd + hd];
        let v_raw = &conv[2 * key_dim + h_i * hd..2 * key_dim + h_i * hd + hd];
        let gate = ((alpha[h_i] + dt_bias[h_i]).exp() + 1.0).ln() * ssm_a[h_i];
        let decay = gate.exp();
        let beta_val = 1.0 / (1.0 + (-beta[h_i]).exp());
        let ss_q: f32 = q_raw.iter().map(|v| v * v).sum();
        let ss_k: f32 = k_raw.iter().map(|v| v * v).sum();
        let inv_q = 1.0 / ss_q.max(eps).sqrt();
        let inv_k = 1.0 / ss_k.max(eps).sqrt();
        let mut acc = vec![0.0f32; hd];
        for j in 0..hd {
            let so = (h_i * hd + j) * hd;
            let pred: f32 = (0..hd).map(|i| k_raw[i] * inv_k * (decay * want_state[so + i])).sum();
            let vv = v_raw[j];
            let silu_v = vv / (1.0 + (-vv).exp());
            let delta = beta_val * (silu_v - pred);
            let mut a = 0.0f32;
            for i in 0..hd {
                let ns = decay * want_state[so + i] + k_raw[i] * inv_k * delta;
                want_state[so + i] = ns;
                a += q_raw[i] * inv_q * ns;
            }
            acc[j] = a / (hd as f32).sqrt();
        }
        let ss: f32 = acc.iter().map(|v| v * v).sum();
        let inv_rms = 1.0 / (ss / hd as f32 + eps).sqrt();
        for j in 0..hd {
            want[h_i * hd + j] = acc[j] * inv_rms * norm_w[j];
        }
    }

    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
    let got_state = st.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got_state.iter().zip(want_state.iter()).enumerate() {
        assert!((g - w).abs() < 1e-5, "state[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_kda_gated_delta_rule_scan() {
    use grim_tensor::RecurrentOps;
    let dev = MetalDevice::new(0).unwrap();
    let (seq, nv, nk, hd) = (2usize, 2usize, 2usize, 2usize);
    let conv_dim = 2 * nk * hd + nv * hd;
    let conv: Vec<f32> = (0..seq * conv_dim).map(|i| (i as f32) * 0.07 - 0.8).collect();
    let alpha: Vec<f32> = (0..seq * nv).map(|i| (i as f32) * 0.1 - 0.2).collect();
    let beta: Vec<f32> = (0..seq * nv).map(|i| 0.3 - (i as f32) * 0.2).collect();
    let dt_bias = [0.1f32, 0.3];
    let ssm_a = [-0.5f32, -0.8];
    let norm_w = [1.0f32, 0.5];
    let s0: Vec<f32> = (0..nv * hd * hd).map(|i| (i as f32) * 0.1 - 0.3).collect();
    let eps = 1e-5f32;
    let one = |v: &[f32]| dev.from_cpu(v, &Shape::new(vec![v.len()]), DType::F32).unwrap();

    let conv_s = one(&conv);
    let alpha_s = one(&alpha);
    let beta_s = one(&beta);
    let dt_s = one(&dt_bias);
    let ssm_s = one(&ssm_a);
    let nw_s = one(&norm_w);
    let state = one(&s0);

    let (scan_out, h) = dev
        .kda_gated_delta_rule_scan(conv_s.as_ref(), alpha_s.as_ref(), beta_s.as_ref(), dt_s.as_ref(), ssm_s.as_ref(), nw_s.as_ref(), None, state.as_ref(), seq, nv, nk, hd, eps, &Shape::new(vec![seq, nv, hd]))
        .unwrap();
    h.synchronize().unwrap();
    let scan_state = state.to_cpu_vec_f32().unwrap();
    let scan_vals = scan_out.to_cpu_vec_f32().unwrap();

    // Reference: the verified batched step replayed on the same state.
    let state2 = one(&s0);
    let mut want = Vec::new();
    for t in 0..seq {
        let conv_t = one(&conv[t * conv_dim..(t + 1) * conv_dim]);
        let alpha_t = one(&alpha[t * nv..(t + 1) * nv]);
        let beta_t = one(&beta[t * nv..(t + 1) * nv]);
        let (o, h) = dev
            .kda_gated_delta_rule_batched(conv_t.as_ref(), alpha_t.as_ref(), beta_t.as_ref(), dt_s.as_ref(), ssm_s.as_ref(), nw_s.as_ref(), None, state2.as_ref(), nv, nk, hd, eps, &Shape::new(vec![nv, hd]))
            .unwrap();
        h.synchronize().unwrap();
        want.extend(o.to_cpu_vec_f32().unwrap());
    }
    let want_state = state2.to_cpu_vec_f32().unwrap();

    for (i, (g, w)) in scan_vals.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-5, "out[{i}]: scan {g} vs batched {w}");
    }
    for (i, (g, w)) in scan_state.iter().zip(want_state.iter()).enumerate() {
        assert!((g - w).abs() < 1e-5, "state[{i}]: scan {g} vs batched {w}");
    }
}

#[test]
fn test_metal_fused_dequant_gemm_nutfp4() {
    use grim_tensor::QuantOps;
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 32usize);
    let subs = k.div_ceil(16);
    let e2m1 = |c: i32| -> f32 { [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize] };
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();

    let mut b_bytes = Vec::new();
    let mut codes = vec![vec![0i32; k]; n];
    let mut scales = vec![vec![0f32; subs]; n];
    for col in 0..n {
        for sub in 0..subs {
            let sc = ((33 + ((col + sub) % 3)) as u8) << 2;
            b_bytes.push(sc);
            scales[col][sub] = 2.0f32.powi(((sc >> 2) as i32) - 31);
            for j in 0..8 {
                let lo = (((col * 13 + sub * 7 + j * 3) % 7) + 1) as u8;
                let hi = (((col * 5 + sub * 11 + j * 9) % 7) + 1) as u8;
                b_bytes.push(lo | (hi << 4));
                codes[col][sub * 16 + j * 2] = lo as i32;
                codes[col][sub * 16 + j * 2 + 1] = hi as i32;
            }
        }
    }
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev
        .from_cpu_bytes(&b_bytes, &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::FloatPack(FloatPackScheme::NutFp4) })
        .unwrap();
    let (out, h) = dev
        .quantized_matmul(a.as_ref(), b.as_ref(), &[], QuantFormat::Q8_0, &Shape::new(vec![m, n]))
        .unwrap();
    h.synchronize().unwrap();

    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                acc += a_data[i * k + ki] * e2m1(codes[col][ki]) * scales[col][ki / 16];
            }
            want[i * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_decode_gemm_f16() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 2usize);
    let a_data = [0.5f32, 1.0, 2.0, -0.5];
    let b_data = [1.0f32, 0.25, -1.5, 2.0];
    let f16_bytes = |v: &[f32]| -> Vec<u8> {
        v.iter().flat_map(|x| half::f16::from_f32(*x).to_bits().to_le_bytes()).collect()
    };
    let f16_dtype = DType { arith: ArithType::F16, storage: Storage::Native };
    let a = dev.from_cpu_bytes(&f16_bytes(&a_data), &Shape::new(vec![m, k]), f16_dtype.clone()).unwrap();
    let b = dev.from_cpu_bytes(&f16_bytes(&b_data), &Shape::new(vec![n, k]), f16_dtype).unwrap();

    let (out, h) = dev.decode_gemm_f16(a.as_ref(), b.as_ref(), &Shape::new(vec![m, n])).unwrap();
    h.synchronize().unwrap();

    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += a_data[i * k + kk] * b_data[j * k + kk];
            }
            want[i * n + j] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-6, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_w8a8_fp8_gemm() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 4usize);
    // Normal E4M3 codes: 0x38=1.0, 0x3C=1.5, 0x40=2.0, 0x30=0.5, 0xB8=-1.0, 0x34=0.25.
    let a_codes: [u8; 8] = [0x38, 0x3C, 0x40, 0x30, 0xB8, 0x34, 0x38, 0x40];
    let b_codes: [u8; 8] = [0x30, 0x38, 0xB8, 0x40, 0x3C, 0x40, 0x34, 0x38];
    let (a_scale, b_scale) = (0.5f32, 2.0f32);
    let dec = |c: u8| -> f32 {
        let sign = if c & 0x80 != 0 { -1.0f32 } else { 1.0 };
        let exp = ((c >> 3) & 0x0F) as i32;
        let mant = (c & 0x07) as f32;
        if exp == 0 { sign * mant * 2.0f32.powi(-9) } else { sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7) }
    };
    let fp8_dtype = DType { arith: ArithType::F32, storage: Storage::FloatPack(FloatPackScheme::Fp8) };
    let a = dev.from_cpu_bytes(&a_codes, &Shape::new(vec![m, k]), fp8_dtype.clone()).unwrap();
    let b = dev.from_cpu_bytes(&b_codes, &Shape::new(vec![n, k]), fp8_dtype).unwrap();

    let (out, h) = dev
        .w8a8_fp8_gemm(a.as_ref(), b.as_ref(), &Shape::new(vec![m, n]), a_scale, b_scale)
        .unwrap();
    h.synchronize().unwrap();

    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += dec(a_codes[i * k + kk]) * dec(b_codes[j * k + kk]);
            }
            want[i * n + j] = acc * a_scale * b_scale;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-5, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_moe_wmma_gate_up() {
    let dev = MetalDevice::new(0).unwrap();
    let (batch, hidden, inter, experts) = (2usize, 8usize, 8usize, 2usize);
    let x_data: Vec<f32> = (0..batch * hidden).map(|i| (i as f32) * 0.1 - 0.5).collect();
    let gate: Vec<f32> = (0..experts * inter * hidden).map(|i| (i as f32) * 0.01 - 0.2).collect();
    let up: Vec<f32> = (0..experts * inter * hidden).map(|i| (i as f32) * 0.02 - 0.1).collect();
    let tok = [0.0f32, 1.0];
    let exp = [1.0f32, 0.0];
    let shape = |n: usize| Shape::new(vec![n]);
    let x = dev.from_cpu(&x_data, &shape(batch * hidden), DType::F32).unwrap();
    let gw = dev.from_cpu(&gate, &shape(gate.len()), DType::F32).unwrap();
    let uw = dev.from_cpu(&up, &shape(up.len()), DType::F32).unwrap();
    let t = dev.from_cpu(&tok, &shape(2), DType::F32).unwrap();
    let e = dev.from_cpu(&exp, &shape(2), DType::F32).unwrap();

    let (act, h) = dev
        .moe_wmma_gate_up(x.as_ref(), gw.as_ref(), uw.as_ref(), t.as_ref(), e.as_ref(), hidden as u32, inter as u32)
        .unwrap();
    h.synchronize().unwrap();
    let got = act.to_cpu_vec_f32().unwrap();

    for pair in 0..2 {
        let tk = tok[pair] as usize;
        let ex = exp[pair] as usize;
        for i in 0..inter {
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            for j in 0..hidden {
                let xv = x_data[tk * hidden + j];
                g += gate[(ex * inter + i) * hidden + j] * xv;
                u += up[(ex * inter + i) * hidden + j] * xv;
            }
            let want = (g / (1.0 + (-g).exp())) * u;
            let idx = pair * inter + i;
            assert!((got[idx] - want).abs() < 1e-4, "act[{idx}]: got {} want {want}", got[idx]);
        }
    }
}

#[test]
fn test_metal_moe_wmma_gate_up_down_matches_fused() {
    let dev = MetalDevice::new(0).unwrap();
    let (batch, hidden, inter, experts) = (2usize, 8usize, 8usize, 2usize);
    let x_data: Vec<f32> = (0..batch * hidden).map(|i| (i as f32) * 0.1 - 0.5).collect();
    let gate: Vec<f32> = (0..experts * inter * hidden).map(|i| (i as f32) * 0.01 - 0.2).collect();
    let up: Vec<f32> = (0..experts * inter * hidden).map(|i| (i as f32) * 0.02 - 0.1).collect();
    let down: Vec<f32> = (0..experts * hidden * inter).map(|i| (i as f32) * 0.03 - 0.3).collect();
    let tok = [0.0f32, 1.0];
    let exp = [1.0f32, 0.0];
    let wts = [1.0f32, 1.0];
    let rsf = 0.5f32;
    let shape = |n: usize| Shape::new(vec![n]);
    let x = dev.from_cpu(&x_data, &shape(batch * hidden), DType::F32).unwrap();
    let gw = dev.from_cpu(&gate, &shape(gate.len()), DType::F32).unwrap();
    let uw = dev.from_cpu(&up, &shape(up.len()), DType::F32).unwrap();
    let dw = dev.from_cpu(&down, &shape(down.len()), DType::F32).unwrap();
    let t = dev.from_cpu(&tok, &shape(2), DType::F32).unwrap();
    let e = dev.from_cpu(&exp, &shape(2), DType::F32).unwrap();
    let w = dev.from_cpu(&wts, &shape(2), DType::F32).unwrap();
    let out_shape = Shape::new(vec![batch, hidden]);

    let (out_ref, h) = dev
        .moe_fused_dispatch(x.as_ref(), gw.as_ref(), uw.as_ref(), dw.as_ref(), t.as_ref(), e.as_ref(), w.as_ref(), &out_shape, hidden as u32, inter as u32, experts as u32, batch as u32, rsf)
        .unwrap();
    h.synchronize().unwrap();

    let (act, h) = dev
        .moe_wmma_gate_up(x.as_ref(), gw.as_ref(), uw.as_ref(), t.as_ref(), e.as_ref(), hidden as u32, inter as u32)
        .unwrap();
    h.synchronize().unwrap();
    let (out_wmma, h) = dev
        .moe_wmma_down(act.as_ref(), dw.as_ref(), t.as_ref(), e.as_ref(), w.as_ref(), batch, hidden as u32, inter as u32, rsf)
        .unwrap();
    h.synchronize().unwrap();

    let a = out_ref.to_cpu_vec_f32().unwrap();
    let b = out_wmma.to_cpu_vec_f32().unwrap();
    for (i, (r, g)) in a.iter().zip(b.iter()).enumerate() {
        assert!((r - g).abs() < 1e-4, "out[{i}]: fused {r} wmma {g}");
    }
}

#[test]
fn test_metal_w8a8_int8_gemm() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 4usize);
    let a_codes: [i8; 8] = [1, -2, 3, 4, -5, 6, -7, 8];
    let b_codes: [i8; 8] = [-1, 2, -3, 4, 5, -6, 7, -8];
    let (a_scale, b_scale) = (0.5f32, 2.0f32);
    let au: Vec<u8> = a_codes.iter().map(|&c| c as u8).collect();
    let bu: Vec<u8> = b_codes.iter().map(|&c| c as u8).collect();
    let u8_dtype = DType { arith: ArithType::U8, storage: Storage::Native };
    let a = dev.from_cpu_bytes(&au, &Shape::new(vec![m, k]), u8_dtype.clone()).unwrap();
    let b = dev.from_cpu_bytes(&bu, &Shape::new(vec![n, k]), u8_dtype).unwrap();

    let (out, h) = dev
        .w8a8_int8_gemm(a.as_ref(), b.as_ref(), &Shape::new(vec![m, n]), a_scale, b_scale)
        .unwrap();
    h.synchronize().unwrap();

    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += (a_codes[i * k + kk] as f32) * (b_codes[j * k + kk] as f32);
            }
            want[i * n + j] = acc * a_scale * b_scale;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-5, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_log_softmax_vjp() {
    use grim_tensor::AutogradOps;
    let dev = MetalDevice::new(0).unwrap();
    let (seq, vocab) = (2usize, 3usize);
    let logits_data = [0.0f32, 1.0, 2.0, 0.5, -0.5, 0.0];
    let targets = [2u32, 99];
    let ignore = 99u32;
    let dl = 1.5f32;
    let logits = dev.from_cpu(&logits_data, &Shape::new(vec![seq, vocab]), DType::F32).unwrap();
    let t = dev
        .from_cpu_bytes(
            &targets.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>(),
            &Shape::new(vec![seq]),
            DType { arith: ArithType::U32, storage: Storage::Native },
        )
        .unwrap();

    let (dx, h) = dev
        .log_softmax_vjp(logits.as_ref(), t.as_ref(), dl, ignore, vocab, seq)
        .unwrap();
    h.synchronize().unwrap();

    let mut want = vec![0.0f32; seq * vocab];
    for row in 0..seq {
        if targets[row] == ignore {
            continue;
        }
        let rl = &logits_data[row * vocab..(row + 1) * vocab];
        let mx = rl.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = rl.iter().map(|l| (l - mx).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for v in 0..vocab {
            let p = exps[v] / sum;
            let one = if v == targets[row] as usize { 1.0 } else { 0.0 };
            want[row * vocab + v] = dl * (p - one);
        }
    }
    let got = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-5, "dx[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_selective_scan_backward() {
    use grim_tensor::RecurrentOps;
    let dev = MetalDevice::new(0).unwrap();
    let (batch, d_inner, d_state, bi) = (2usize, 2usize, 3usize, 1i32);
    let a_data: Vec<f32> = (0..d_inner * d_state).map(|i| (i as f32) * 0.1 - 0.2).collect();
    let b_data: Vec<f32> = (0..d_inner * d_state).map(|i| 0.5 - (i as f32) * 0.05).collect();
    let d_data = [0.3f32, -0.4];
    let dy_data: Vec<f32> = (0..batch * d_inner).map(|i| (i as f32) * 0.2 - 0.1).collect();
    let one = |v: &[f32], n: usize| dev.from_cpu(v, &Shape::new(vec![n]), DType::F32).unwrap();
    let a = one(&a_data, a_data.len());
    let b = one(&b_data, b_data.len());
    let d = one(&d_data, d_inner);
    let dy = one(&dy_data, dy_data.len());
    let x = dev.zeros(&Shape::new(vec![batch, d_inner]), DType::F32).unwrap();
    let d_x_shape = Shape::new(vec![batch, d_inner]);
    let d_h_shape = Shape::new(vec![batch, d_inner, d_state]);

    let (dx, dh, h) = dev
        .selective_scan_backward(a.as_ref(), b.as_ref(), d.as_ref(), dy.as_ref(), x.as_ref(), bi, d_inner as i32, d_state as i32, &d_x_shape, &d_h_shape)
        .unwrap();
    h.synchronize().unwrap();

    let mut want_dx = vec![0.0f32; batch * d_inner];
    let mut want_dh = vec![0.0f32; batch * d_inner * d_state];
    for n in 0..d_inner {
        let dy_n = dy_data[bi as usize * d_inner + n];
        let mut dx_val = d_data[n] * dy_n;
        for s in 0..d_state {
            let a_val = a_data[n * d_state + s];
            let b_val = b_data[n * d_state + s];
            want_dh[(bi as usize * d_inner + n) * d_state + s] = a_val * dy_n;
            dx_val += b_val * dy_n;
        }
        want_dx[bi as usize * d_inner + n] = dx_val;
    }
    let got_dx = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got_dx.iter().zip(want_dx.iter()).enumerate() {
        assert!((g - w).abs() < 1e-6, "dx[{i}]: got {g} want {w}");
    }
    let got_dh = dh.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got_dh.iter().zip(want_dh.iter()).enumerate() {
        assert!((g - w).abs() < 1e-6, "dh[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_scythe_persistent_ring() {
    let dev = MetalDevice::new(0).unwrap();
    let (capacity, n_tasks) = (4u32, 3u32);
    // Slots are 64 bytes each; all nop descriptors start pending (status 0).
    let slots = vec![0u8; (capacity * 64) as usize];
    let u32_dtype = DType { arith: ArithType::U32, storage: Storage::Native };
    // Shape in u32 elements so readback covers exactly the allocated bytes.
    let slots_s = dev
        .from_cpu_bytes(&slots, &Shape::new(vec![slots.len() / 4]), u32_dtype.clone())
        .unwrap();
    let head = dev
        .from_cpu_bytes(&n_tasks.to_le_bytes(), &Shape::new(vec![1]), u32_dtype.clone())
        .unwrap();
    let tail = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();
    let stop = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();

    let handle = dev
        .launch_scythe_persistent_dispatch(
            slots_s.as_ref(), capacity, tail.as_ref(), head.as_ref(), stop.as_ref(), n_tasks, 0,
        )
        .unwrap();
    handle.synchronize().unwrap();

    let words = slots_s.to_cpu_vec_f32().unwrap();
    let tail_val = tail.to_cpu_vec_f32().unwrap()[0].to_bits();
    assert_eq!(tail_val, n_tasks, "tail must advance over every task");
    for t in 0..n_tasks as usize {
        // status lives at byte offset t*64 + 48 -> u32 index t*16 + 12.
        assert_eq!(words[t * 16 + 12].to_bits(), 2, "slot {t} not complete");
    }
}

#[test]
fn test_metal_scythe_persistent_ops() {
    use grim_backend_metal::MetalStorage;
    let dev = MetalDevice::new(0).unwrap();
    let a_data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]; // [2,4]
    let w_data = [1.0f32, 0.5, 1.5, 2.0];
    let b_data: Vec<f32> = (0..4 * 3).map(|i| (i as f32) * 0.1 - 0.5).collect(); // [4,3]
    let a = dev.from_cpu(&a_data, &Shape::new(vec![2, 4]), DType::F32).unwrap();
    let w = dev.from_cpu(&w_data, &Shape::new(vec![4]), DType::F32).unwrap();
    let b = dev.from_cpu(&b_data, &Shape::new(vec![4, 3]), DType::F32).unwrap();
    let norm_out = dev.zeros(&Shape::new(vec![2, 4]), DType::F32).unwrap();
    let gemm_out = dev.zeros(&Shape::new(vec![2, 3]), DType::F32).unwrap();

    let ptr = |s: &dyn BackendStorage| -> u64 {
        s.as_any()
            .downcast_ref::<MetalStorage>()
            .unwrap()
            .device_ptr_u64()
            .unwrap()
    };
    let mut slots = vec![0u8; 2 * 64];
    let mut put = |slot: usize, opcode: u32, m: u32, n: u32, k: u32, ip: u64, wp: u64, op: u64| {
        let o = slot * 64;
        slots[o..o + 4].copy_from_slice(&opcode.to_le_bytes());
        slots[o + 4..o + 8].copy_from_slice(&m.to_le_bytes());
        slots[o + 8..o + 12].copy_from_slice(&n.to_le_bytes());
        slots[o + 12..o + 16].copy_from_slice(&k.to_le_bytes());
        slots[o + 16..o + 24].copy_from_slice(&ip.to_le_bytes());
        slots[o + 24..o + 32].copy_from_slice(&wp.to_le_bytes());
        slots[o + 32..o + 40].copy_from_slice(&op.to_le_bytes());
    };
    put(0, 4, 2, 0, 4, ptr(a.as_ref()), ptr(w.as_ref()), ptr(norm_out.as_ref()));
    put(1, 1, 2, 3, 4, ptr(norm_out.as_ref()), ptr(b.as_ref()), ptr(gemm_out.as_ref()));

    let u32_dtype = DType { arith: ArithType::U32, storage: Storage::Native };
    let slots_s = dev
        .from_cpu_bytes(&slots, &Shape::new(vec![slots.len() / 4]), u32_dtype.clone())
        .unwrap();
    let head = dev
        .from_cpu_bytes(&2u32.to_le_bytes(), &Shape::new(vec![1]), u32_dtype.clone())
        .unwrap();
    let tail = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();
    let stop = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();
    let handle = dev
        .launch_scythe_persistent_dispatch(slots_s.as_ref(), 2, tail.as_ref(), head.as_ref(), stop.as_ref(), 2, 0)
        .unwrap();
    handle.synchronize().unwrap();

    // Host reference: RMSNorm then C = A_norm @ B.
    let mut norm = vec![0.0f32; 8];
    for r in 0..2 {
        let row = &a_data[r * 4..(r + 1) * 4];
        let rms = (row.iter().map(|v| v * v).sum::<f32>() / 4.0 + 1e-5).sqrt();
        for c in 0..4 {
            norm[r * 4 + c] = row[c] / rms * w_data[c];
        }
    }
    let got_norm = norm_out.to_cpu_vec_f32().unwrap();
    for (i, (g, e)) in got_norm.iter().zip(norm.iter()).enumerate() {
        assert!((g - e).abs() < 1e-5, "norm[{i}]: got {g} want {e}");
    }
    let mut want = vec![0.0f32; 6];
    for r in 0..2 {
        for c in 0..3 {
            let mut acc = 0.0f32;
            for kk in 0..4 {
                acc += norm[r * 4 + kk] * b_data[kk * 3 + c];
            }
            want[r * 3 + c] = acc;
        }
    }
    let got = gemm_out.to_cpu_vec_f32().unwrap();
    for (i, (g, e)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - e).abs() < 1e-5, "gemm[{i}]: got {g} want {e}");
    }
}

#[test]
fn test_metal_scythe_persistent_add_arm() {
    use grim_backend_metal::MetalStorage;
    let dev = MetalDevice::new(0).unwrap();
    let a_data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b_data = [0.5f32, -0.5, 1.5, -1.5, 2.5, -2.5];
    let a = dev.from_cpu(&a_data, &Shape::new(vec![2, 3]), DType::F32).unwrap();
    let b = dev.from_cpu(&b_data, &Shape::new(vec![2, 3]), DType::F32).unwrap();
    let c = dev.zeros(&Shape::new(vec![2, 3]), DType::F32).unwrap();
    let ptr = |s: &dyn BackendStorage| -> u64 {
        s.as_any().downcast_ref::<MetalStorage>().unwrap().device_ptr_u64().unwrap()
    };
    let mut slots = vec![0u8; 64];
    slots[0..4].copy_from_slice(&7u32.to_le_bytes());
    slots[4..8].copy_from_slice(&2u32.to_le_bytes());
    slots[8..12].copy_from_slice(&3u32.to_le_bytes());
    slots[16..24].copy_from_slice(&ptr(a.as_ref()).to_le_bytes());
    slots[24..32].copy_from_slice(&ptr(b.as_ref()).to_le_bytes());
    slots[32..40].copy_from_slice(&ptr(c.as_ref()).to_le_bytes());

    let u32_dtype = DType { arith: ArithType::U32, storage: Storage::Native };
    let slots_s = dev.from_cpu_bytes(&slots, &Shape::new(vec![slots.len() / 4]), u32_dtype.clone()).unwrap();
    let head = dev.from_cpu_bytes(&1u32.to_le_bytes(), &Shape::new(vec![1]), u32_dtype.clone()).unwrap();
    let tail = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();
    let stop = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();
    let handle = dev
        .launch_scythe_persistent_dispatch(slots_s.as_ref(), 1, tail.as_ref(), head.as_ref(), stop.as_ref(), 1, 0)
        .unwrap();
    handle.synchronize().unwrap();

    let got = c.to_cpu_vec_f32().unwrap();
    for i in 0..6 {
        assert!((got[i] - (a_data[i] + b_data[i])).abs() < 1e-6, "c[{i}] = {}", got[i]);
    }
}

#[test]
fn test_metal_scythe_persistent_commfuse_arm() {
    use grim_backend_metal::MetalStorage;
    let dev = MetalDevice::new(0).unwrap();
    let src_data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let src = dev.from_cpu(&src_data, &Shape::new(vec![2, 3]), DType::F32).unwrap();
    let local = dev.zeros(&Shape::new(vec![2, 3]), DType::F32).unwrap();
    let peer = dev.zeros(&Shape::new(vec![2, 3]), DType::F32).unwrap();
    let ptr = |s: &dyn BackendStorage| -> u64 {
        s.as_any().downcast_ref::<MetalStorage>().unwrap().device_ptr_u64().unwrap()
    };
    let mut slots = vec![0u8; 64];
    slots[0..4].copy_from_slice(&5u32.to_le_bytes());
    slots[4..8].copy_from_slice(&2u32.to_le_bytes());
    slots[12..16].copy_from_slice(&3u32.to_le_bytes());
    slots[16..24].copy_from_slice(&ptr(src.as_ref()).to_le_bytes());
    slots[32..40].copy_from_slice(&ptr(local.as_ref()).to_le_bytes());
    slots[40..48].copy_from_slice(&ptr(peer.as_ref()).to_le_bytes());

    let u32_dtype = DType { arith: ArithType::U32, storage: Storage::Native };
    let slots_s = dev.from_cpu_bytes(&slots, &Shape::new(vec![slots.len() / 4]), u32_dtype.clone()).unwrap();
    let head = dev.from_cpu_bytes(&1u32.to_le_bytes(), &Shape::new(vec![1]), u32_dtype.clone()).unwrap();
    let tail = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();
    let stop = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();
    let handle = dev
        .launch_scythe_persistent_dispatch(slots_s.as_ref(), 1, tail.as_ref(), head.as_ref(), stop.as_ref(), 1, 0)
        .unwrap();
    handle.synchronize().unwrap();

    assert_eq!(local.to_cpu_vec_f32().unwrap(), src_data.to_vec());
    assert_eq!(peer.to_cpu_vec_f32().unwrap(), src_data.to_vec());
}

#[test]
fn test_metal_scythe_persistent_attention_arm() {
    use grim_backend_metal::MetalStorage;
    let dev = MetalDevice::new(0).unwrap();
    let (seq, heads, hd) = (2usize, 1usize, 2usize);
    let q_data = [1.0f32, 0.5, -0.5, 2.0];
    let k_data = [0.5f32, 1.0, -1.0, 0.25];
    let v_data = [2.0f32, -1.0, 0.5, 3.0];
    let shape = Shape::new(vec![seq, heads, hd]);
    let q = dev.from_cpu(&q_data, &shape, DType::F32).unwrap();
    let k = dev.from_cpu(&k_data, &shape, DType::F32).unwrap();
    let v = dev.from_cpu(&v_data, &shape, DType::F32).unwrap();
    let out = dev.zeros(&shape, DType::F32).unwrap();

    let ptr = |s: &dyn BackendStorage| -> u64 {
        s.as_any().downcast_ref::<MetalStorage>().unwrap().device_ptr_u64().unwrap()
    };
    let mut slots = vec![0u8; 64];
    slots[0..4].copy_from_slice(&3u32.to_le_bytes());
    slots[4..8].copy_from_slice(&(seq as u32).to_le_bytes());
    slots[8..12].copy_from_slice(&(heads as u32).to_le_bytes());
    slots[12..16].copy_from_slice(&(hd as u32).to_le_bytes());
    slots[16..24].copy_from_slice(&ptr(q.as_ref()).to_le_bytes());
    slots[24..32].copy_from_slice(&ptr(k.as_ref()).to_le_bytes());
    slots[32..40].copy_from_slice(&ptr(out.as_ref()).to_le_bytes());
    slots[40..48].copy_from_slice(&ptr(v.as_ref()).to_le_bytes());

    let u32_dtype = DType { arith: ArithType::U32, storage: Storage::Native };
    let slots_s = dev.from_cpu_bytes(&slots, &Shape::new(vec![slots.len() / 4]), u32_dtype.clone()).unwrap();
    let head = dev.from_cpu_bytes(&1u32.to_le_bytes(), &Shape::new(vec![1]), u32_dtype.clone()).unwrap();
    let tail = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();
    let stop = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();
    let handle = dev
        .launch_scythe_persistent_dispatch(slots_s.as_ref(), 1, tail.as_ref(), head.as_ref(), stop.as_ref(), 1, 0)
        .unwrap();
    handle.synchronize().unwrap();

    let inv = 1.0f32 / (hd as f32).sqrt();
    let mut want = vec![0.0f32; seq * heads * hd];
    for i in 0..seq {
        for h in 0..heads {
            let mut scores = Vec::new();
            for j in 0..=i {
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q_data[(i * heads + h) * hd + d] * k_data[(j * heads + h) * hd + d];
                }
                scores.push(dot * inv);
            }
            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (j, e) in exps.iter().enumerate() {
                for d in 0..hd {
                    want[(i * heads + h) * hd + d] += (e / sum) * v_data[(j * heads + h) * hd + d];
                }
            }
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-5, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_scythe_persistent_moe_arm() {
    use grim_backend_metal::MetalStorage;
    let dev = MetalDevice::new(0).unwrap();
    let (hidden, inter, experts, num_tokens, top_k) = (2usize, 2usize, 2usize, 2usize, 1usize);
    let rsf = 0.5f32;
    let x_data = [1.0f32, 2.0, 3.0, 4.0];
    let gate: Vec<f32> = (0..experts * inter * hidden).map(|i| 0.1 + i as f32 * 0.01).collect();
    let up: Vec<f32> = (0..experts * inter * hidden).map(|i| 0.2 + i as f32 * 0.02).collect();
    let down: Vec<f32> = (0..experts * hidden * inter).map(|i| 0.3 + i as f32 * 0.03).collect();
    let tok_ids = [0u32, 1];
    let exp_ids = [1u32, 0];
    let wts = [1.0f32, 1.0];

    let sh = |n: usize| Shape::new(vec![n]);
    let x = dev.from_cpu(&x_data, &sh(4), DType::F32).unwrap();
    let gw = dev.from_cpu(&gate, &sh(gate.len()), DType::F32).unwrap();
    let uw = dev.from_cpu(&up, &sh(up.len()), DType::F32).unwrap();
    let dw = dev.from_cpu(&down, &sh(down.len()), DType::F32).unwrap();
    let u32_dtype = DType { arith: ArithType::U32, storage: Storage::Native };
    let tok_s = dev.from_cpu_bytes(&tok_ids.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>(), &sh(2), u32_dtype.clone()).unwrap();
    let exp_s = dev.from_cpu_bytes(&exp_ids.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>(), &sh(2), u32_dtype.clone()).unwrap();
    let wts_s = dev.from_cpu(&wts, &sh(2), DType::F32).unwrap();
    let out = dev.zeros(&Shape::new(vec![num_tokens, hidden]), DType::F32).unwrap();

    let ptr = |s: &dyn BackendStorage| -> u64 {
        s.as_any().downcast_ref::<MetalStorage>().unwrap().device_ptr_u64().unwrap()
    };
    // MoETaskDescriptor: 96 bytes (u32 fields, then u64 pointers).
    let mut md = vec![0u8; 96];
    let put_u32 = |md: &mut Vec<u8>, off: usize, v: u32| md[off..off + 4].copy_from_slice(&v.to_le_bytes());
    let put_u64 = |md: &mut Vec<u8>, off: usize, v: u64| md[off..off + 8].copy_from_slice(&v.to_le_bytes());
    put_u32(&mut md, 0, hidden as u32);
    put_u32(&mut md, 4, inter as u32);
    put_u32(&mut md, 8, num_tokens as u32);
    put_u32(&mut md, 12, 1);
    put_u32(&mut md, 16, experts as u32);
    put_u32(&mut md, 20, top_k as u32);
    put_u32(&mut md, 24, 0); // FP32
    md[28..32].copy_from_slice(&rsf.to_le_bytes());
    put_u64(&mut md, 32, ptr(gw.as_ref()));
    put_u64(&mut md, 40, ptr(uw.as_ref()));
    put_u64(&mut md, 48, ptr(dw.as_ref()));
    put_u64(&mut md, 56, ptr(tok_s.as_ref()));
    put_u64(&mut md, 64, ptr(exp_s.as_ref()));
    put_u64(&mut md, 72, ptr(wts_s.as_ref()));
    let md_s = dev.from_cpu_bytes(&md, &sh(96 / 4), u32_dtype.clone()).unwrap();

    let mut slots = vec![0u8; 64];
    slots[0..4].copy_from_slice(&6u32.to_le_bytes());
    slots[16..24].copy_from_slice(&ptr(x.as_ref()).to_le_bytes());
    slots[24..32].copy_from_slice(&ptr(md_s.as_ref()).to_le_bytes());
    slots[32..40].copy_from_slice(&ptr(out.as_ref()).to_le_bytes());
    let slots_s = dev.from_cpu_bytes(&slots, &sh(16), u32_dtype.clone()).unwrap();
    let head = dev.from_cpu_bytes(&1u32.to_le_bytes(), &sh(1), u32_dtype.clone()).unwrap();
    let tail = dev.zeros(&sh(1), DType::U32).unwrap();
    let stop = dev.zeros(&sh(1), DType::U32).unwrap();
    let handle = dev
        .launch_scythe_persistent_dispatch(slots_s.as_ref(), 1, tail.as_ref(), head.as_ref(), stop.as_ref(), 1, 0)
        .unwrap();
    handle.synchronize().unwrap();

    // Host reference (same math as the fused dispatch).
    let mut want = vec![0.0f32; num_tokens * hidden];
    for tok in 0..num_tokens {
        for p in 0..num_tokens * top_k {
            if tok_ids[p] as usize != tok { continue; }
            let ex = exp_ids[p] as usize;
            let w = rsf * wts[p];
            for hh in 0..hidden {
                let mut dn = 0.0f32;
                for i in 0..inter {
                    let mut g = 0.0f32;
                    let mut u = 0.0f32;
                    for j in 0..hidden {
                        let xv = x_data[tok * hidden + j];
                        g += gate[ex * inter * hidden + i * hidden + j] * xv;
                        u += up[ex * inter * hidden + i * hidden + j] * xv;
                    }
                    let aa = (g / (1.0 + (-g).exp())) * u;
                    dn += down[ex * hidden * inter + hh * inter + i] * aa;
                }
                want[tok * hidden + hh] += w * dn;
            }
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_nvfp4_gemv() {
    let dev = MetalDevice::new(0).unwrap();
    let (n, k) = (2usize, 32usize);
    let subs = k / 16;
    let a_data: Vec<f32> = (0..k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let mut b_bytes = Vec::new();
    let mut codes = vec![vec![0i32; k]; n];
    let mut scales = vec![vec![0f32; subs]; n];
    for col in 0..n {
        for sub in 0..subs {
            let sc = 0x38 + (((col + sub) % 4) as u8) * 2;
            b_bytes.push(sc);
            for j in 0..8 {
                let lo = (((col * 13 + sub * 7 + j * 3) % 8) as u8) & 0x7;
                let hi = (((col * 5 + sub * 11 + j * 9) % 8) as u8) & 0x7;
                b_bytes.push(lo | (hi << 4));
                codes[col][sub * 16 + j * 2] = lo as i32;
                codes[col][sub * 16 + j * 2 + 1] = hi as i32;
            }
            let c = sc;
            let sign = if c & 0x80 != 0 { -1.0f32 } else { 1.0 };
            let e = ((c >> 3) & 0x0F) as i32;
            let mt = (c & 0x07) as f32;
            scales[col][sub] = if e == 0 { sign * mt * 2.0f32.powi(-9) } else { sign * (1.0 + mt / 8.0) * 2.0f32.powi(e - 7) };
        }
    }
    let a = dev.from_cpu(&a_data, &Shape::new(vec![k]), DType::F32).unwrap();
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::FloatPack(FloatPackScheme::NvFp4) },
        )
        .unwrap();
    let (out, h) = dev.nvfp4_gemv(a.as_ref(), b.as_ref(), &Shape::new(vec![n])).unwrap();
    h.synchronize().unwrap();

    let e2m1 = |c: i32| -> f32 { [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize] };
    let got = out.to_cpu_vec_f32().unwrap();
    for col in 0..n {
        let mut want = 0.0f32;
        for ki in 0..k {
            want += a_data[ki] * e2m1(codes[col][ki]) * scales[col][ki / 16];
        }
        assert!((got[col] - want).abs() < 1e-3 * want.abs().max(1.0), "col {col}: got {} want {want}", got[col]);
    }
}

#[test]
fn test_metal_nutfp4_gemv() {
    let dev = MetalDevice::new(0).unwrap();
    let (n, k) = (2usize, 32usize);
    let subs = k / 16;
    let a_data: Vec<f32> = (0..k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let mut b_bytes = Vec::new();
    let mut codes = vec![vec![0i32; k]; n];
    let mut scales = vec![vec![0f32; subs]; n];
    for col in 0..n {
        for sub in 0..subs {
            let sc = ((33 + ((col + sub) % 3)) as u8) << 2;
            b_bytes.push(sc);
            for j in 0..8 {
                let lo = (((col * 13 + sub * 7 + j * 3) % 7) + 1) as u8;
                let hi = (((col * 5 + sub * 11 + j * 9) % 7) + 1) as u8;
                b_bytes.push(lo | (hi << 4));
                codes[col][sub * 16 + j * 2] = lo as i32;
                codes[col][sub * 16 + j * 2 + 1] = hi as i32;
            }
            scales[col][sub] = 2.0f32.powi(((sc >> 2) as i32) - 31);
        }
    }
    let a = dev.from_cpu(&a_data, &Shape::new(vec![k]), DType::F32).unwrap();
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::FloatPack(FloatPackScheme::NutFp4) },
        )
        .unwrap();
    let (out, h) = dev.nutfp4_gemv(a.as_ref(), b.as_ref(), &Shape::new(vec![n])).unwrap();
    h.synchronize().unwrap();

    let e2m1 = |c: i32| -> f32 { [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize] };
    let got = out.to_cpu_vec_f32().unwrap();
    for col in 0..n {
        let mut want = 0.0f32;
        for ki in 0..k {
            want += a_data[ki] * e2m1(codes[col][ki]) * scales[col][ki / 16];
        }
        assert!((got[col] - want).abs() < 1e-3 * want.abs().max(1.0), "col {col}: got {} want {want}", got[col]);
    }
}

#[test]
fn test_metal_qk_norm_rope() {
    let dev = MetalDevice::new(0).unwrap();
    let (tokens, q_heads, kv_heads, hd, rotary) = (1usize, 1usize, 1usize, 4usize, 4usize);
    let theta = 10000.0f32;
    let eps = 1e-5f32;
    let q_data = [1.0f32, 2.0, 3.0, 4.0];
    let k_data = [-1.0f32, 0.5, 2.0, -3.0];
    let gamma = [1.0f32, 0.5, 1.5, 2.0];
    let pos = [1.0f32];

    let q = dev.from_cpu(&q_data, &Shape::new(vec![tokens, q_heads, hd]), DType::F32).unwrap();
    let k = dev.from_cpu(&k_data, &Shape::new(vec![tokens, kv_heads, hd]), DType::F32).unwrap();
    let gq = dev.from_cpu(&gamma, &Shape::new(vec![hd]), DType::F32).unwrap();
    let gk = dev.from_cpu(&gamma, &Shape::new(vec![hd]), DType::F32).unwrap();
    let positions = dev.from_cpu(&pos, &Shape::new(vec![tokens]), DType::F32).unwrap();

    let handle = dev
        .qk_norm_rope(q.as_ref(), k.as_ref(), gq.as_ref(), gk.as_ref(), positions.as_ref(), q_heads, kv_heads, hd, rotary, theta, eps, true)
        .unwrap();
    handle.synchronize().unwrap();

    let reference = |data: &[f32]| -> Vec<f32> {
        let ss: f32 = data.iter().map(|v| v * v).sum();
        let rms = (ss / hd as f32 + eps).sqrt();
        let mut out: Vec<f32> = data.iter().enumerate().map(|(i, v)| v / rms * gamma[i]).collect();
        for i in 0..rotary / 2 {
            let freq = 1.0 / theta.powf((2 * i) as f32 / rotary as f32);
            let (sn, cs) = (pos[0] * freq).sin_cos();
            let (x0, x1) = (out[2 * i], out[2 * i + 1]);
            out[2 * i] = x0 * cs - x1 * sn;
            out[2 * i + 1] = x0 * sn + x1 * cs;
        }
        out
    };
    for (got, want) in [
        (q.to_cpu_vec_f32().unwrap(), reference(&q_data)),
        (k.to_cpu_vec_f32().unwrap(), reference(&k_data)),
    ] {
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!((g - w).abs() < 1e-5, "[{i}]: got {g} want {w}");
        }
    }
}

#[test]
fn test_metal_fused_quant_gemm_q8_0() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 32usize);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32) * 0.2 - 1.0).collect();
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev.from_cpu(&b_data, &Shape::new(vec![n, k]), DType::F32).unwrap();

    let (out, h) = dev
        .fused_quant_gemm_q8_0(a.as_ref(), b.as_ref(), &Shape::new(vec![m, n]))
        .unwrap();
    h.synchronize().unwrap();

    // Reference: the backend's own Q8_0 quantizer, dequantized, then A @ W^T.
    let (packed, qh) = dev.quantize_on_device(b.as_ref(), QuantFormat::Q8_0).unwrap();
    qh.synchronize().unwrap();
    let w = packed.to_cpu_vec_f32().unwrap();
    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                acc += a_data[i * k + ki] * w[col * k + ki];
            }
            want[i * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4 * w.abs().max(1.0), "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_quant_gemm_mxfp4() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 32usize);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32) * 0.2 - 1.0).collect();
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev.from_cpu(&b_data, &Shape::new(vec![n, k]), DType::F32).unwrap();

    let (out, h) = dev
        .fused_quant_gemm_mxfp4(a.as_ref(), b.as_ref(), &Shape::new(vec![m, n]))
        .unwrap();
    h.synchronize().unwrap();

    let (packed, qh) = dev.quantize_on_device(b.as_ref(), QuantFormat::Fp4Block16).unwrap();
    qh.synchronize().unwrap();
    let w = packed.to_cpu_vec_f32().unwrap();
    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                acc += a_data[i * k + ki] * w[col * k + ki];
            }
            want[i * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_rwkv_time_mix_device() {
    use grim_tensor::RecurrentOps;
    let dev = MetalDevice::new(0).unwrap();
    let (batch, dim, seq) = (1usize, 2usize, 3usize);
    let w_data = [0.5f32, -0.2];
    let k_data: Vec<f32> = (0..seq * dim).map(|i| 0.5 + i as f32 * 0.1).collect();
    let v_data: Vec<f32> = (0..seq * dim).map(|i| 1.0 - i as f32 * 0.15).collect();
    let g_data: Vec<f32> = (0..seq * dim).map(|i| (i as f32) * 0.4 - 0.5).collect();
    let n = seq * dim;
    let one = |v: &[f32], len: usize| dev.from_cpu(v, &Shape::new(vec![len]), DType::F32).unwrap();
    let w = one(&w_data, dim);
    let k = one(&k_data, n);
    let v = one(&v_data, n);
    let g = one(&g_data, n);
    let x = dev.zeros(&Shape::new(vec![batch, seq, dim]), DType::F32).unwrap();

    let (out, h) = dev
        .rwkv_time_mix(x.as_ref(), w.as_ref(), k.as_ref(), v.as_ref(), g.as_ref(), batch, dim, seq, &Shape::new(vec![batch, seq, dim]))
        .unwrap();
    h.synchronize().unwrap();

    let mut want = vec![0.0f32; n];
    for d in 0..dim {
        let (mut aa, mut bb) = (0.0f32, 0.0f32);
        let et = w_data[d].exp();
        for t in 0..seq {
            let idx = t * dim + d;
            let num = et * aa + k_data[idx] * v_data[idx];
            let den = et * bb + k_data[idx];
            let wkv = if den.abs() > 1e-6 { num / den } else { 0.0 };
            want[idx] = (1.0 / (1.0 + (-g_data[idx]).exp())) * wkv;
            aa = num;
            bb = den;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-5, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_rwkv_channel_mix_device() {
    use grim_tensor::RecurrentOps;
    let dev = MetalDevice::new(0).unwrap();
    let (batch, dim) = (1usize, 4usize);
    let x_data = [0.5f32, -1.0, 0.0, 2.0];
    let k_data = [1.0f32, -2.0, 0.5, -0.5];
    let r_data = [0.0f32, 1.0, -1.0, 2.0];
    let v_data = [2.0f32, 0.5, -1.5, 1.0];
    let one = |v: &[f32]| dev.from_cpu(v, &Shape::new(vec![v.len()]), DType::F32).unwrap();
    let x = one(&x_data);
    let k = one(&k_data);
    let r = one(&r_data);
    let v = one(&v_data);

    let (out, h) = dev
        .rwkv_channel_mix(x.as_ref(), k.as_ref(), r.as_ref(), v.as_ref(), batch, dim, &Shape::new(vec![dim]))
        .unwrap();
    h.synchronize().unwrap();

    let got = out.to_cpu_vec_f32().unwrap();
    for i in 0..dim {
        let sig = 1.0f32 / (1.0f32 + (-r_data[i]).exp());
        let relu = k_data[i].max(0.0f32);
        let want = sig * relu * relu * v_data[i];
        assert!((got[i] - want).abs() < 1e-6, "out[{i}]: got {} want {want}", got[i]);
    }
}

#[test]
fn test_metal_reshape_and_cache_preshuffled() {
    let dev = MetalDevice::new(0).unwrap();
    let (num_tokens, num_heads, head_dim, block_size) = (1usize, 1usize, 4usize, 4usize);
    let key = [1.0f32, 2.0, 3.0, 4.0];
    let value = [5.0f32, 6.0, 7.0, 8.0];
    let slot = 2i32;
    let k_cache = dev.zeros(&Shape::new(vec![1, 1, 1, 4, 4]), DType::F32).unwrap();
    let v_cache = dev.zeros(&Shape::new(vec![1, 1, 1, 4, 4]), DType::F32).unwrap();
    let sm = dev
        .from_cpu_bytes(
            &slot.to_le_bytes(),
            &Shape::new(vec![1]),
            DType { arith: ArithType::U32, storage: Storage::Native },
        )
        .unwrap();
    let k = dev.from_cpu(&key, &Shape::new(vec![1, 1, 4]), DType::F32).unwrap();
    let v = dev.from_cpu(&value, &Shape::new(vec![1, 1, 4]), DType::F32).unwrap();

    let h = dev
        .reshape_and_cache_preshuffled(k.as_ref(), v.as_ref(), k_cache.as_ref(), v_cache.as_ref(), sm.as_ref(), num_tokens, num_heads, head_dim, block_size)
        .unwrap();
    h.synchronize().unwrap();

    let kc = k_cache.to_cpu_vec_f32().unwrap();
    let vc = v_cache.to_cpu_vec_f32().unwrap();
    for d in 0..head_dim {
        // K: slot 2 -> position (boff 2) of the 4-wide inner vector.
        assert_eq!(kc[8 + d], key[d], "k_cache[{d}]");
        // V: token slot 2 -> (bo4 = 0, bom4 = 2) within each head-dim row.
        assert_eq!(vc[d * 4 + 2], value[d], "v_cache[{d}]");
    }
}

#[test]
fn test_metal_preshuffled_paged_attention() {
    let dev = MetalDevice::new(0).unwrap();
    let (num_tokens, num_heads, hd, block_size, max_blocks) = (3usize, 1usize, 4usize, 4usize, 1usize);
    let key_data: Vec<f32> = (0..num_tokens * hd).map(|i| (i as f32) * 0.3 - 1.0).collect();
    let value_data: Vec<f32> = (0..num_tokens * hd).map(|i| 1.0 - (i as f32) * 0.2).collect();
    let q_data = [1.0f32, 0.5, -0.5, 2.0];
    let slots: [i32; 3] = [0, 1, 2];

    let key = dev.from_cpu(&key_data, &Shape::new(vec![num_tokens, num_heads, hd]), DType::F32).unwrap();
    let value = dev.from_cpu(&value_data, &Shape::new(vec![num_tokens, num_heads, hd]), DType::F32).unwrap();
    let k_cache = dev.zeros(&Shape::new(vec![1, num_heads, hd / 4, block_size, 4]), DType::F32).unwrap();
    let v_cache = dev.zeros(&Shape::new(vec![1, num_heads, block_size / 4, hd, 4]), DType::F32).unwrap();
    let sm = dev
        .from_cpu_bytes(&slots.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>(), &Shape::new(vec![3]), DType { arith: ArithType::U32, storage: Storage::Native })
        .unwrap();
    let h = dev
        .reshape_and_cache_preshuffled(key.as_ref(), value.as_ref(), k_cache.as_ref(), v_cache.as_ref(), sm.as_ref(), num_tokens, num_heads, hd, block_size)
        .unwrap();
    h.synchronize().unwrap();

    let q = dev.from_cpu(&q_data, &Shape::new(vec![1, num_heads, hd]), DType::F32).unwrap();
    let bt = dev
        .from_cpu_bytes(&0i32.to_le_bytes(), &Shape::new(vec![1]), DType { arith: ArithType::U32, storage: Storage::Native })
        .unwrap();
    let cl = dev
        .from_cpu_bytes(&3i32.to_le_bytes(), &Shape::new(vec![1]), DType { arith: ArithType::U32, storage: Storage::Native })
        .unwrap();
    let (out, handle) = dev
        .preshuffled_paged_attention(q.as_ref(), k_cache.as_ref(), v_cache.as_ref(), bt.as_ref(), cl.as_ref(), 1, num_heads, hd, block_size, max_blocks)
        .unwrap();
    handle.synchronize().unwrap();

    let inv = 1.0f32 / (hd as f32).sqrt();
    let mut scores = Vec::new();
    for t in 0..num_tokens {
        let mut dot = 0.0f32;
        for d in 0..hd {
            dot += q_data[d] * key_data[t * hd + d];
        }
        scores.push(dot * inv);
    }
    let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut want = vec![0.0f32; hd];
    for (t, e) in exps.iter().enumerate() {
        for d in 0..hd {
            want[d] += (e / sum) * value_data[t * hd + d];
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-5, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_gelu_tanh_mul() {
    let dev = MetalDevice::new(0).unwrap();
    let x_data = [-2.0f32, -0.5, 0.0, 0.7, 3.0];
    let y_data = [1.0f32, 2.0, -1.0, 0.5, -2.0];
    let n = x_data.len();
    let x = dev.from_cpu(&x_data, &Shape::new(vec![n]), DType::F32).unwrap();
    let y = dev.from_cpu(&y_data, &Shape::new(vec![n]), DType::F32).unwrap();
    let (out, h) = dev.gelu_tanh_mul(x.as_ref(), y.as_ref(), &Shape::new(vec![n])).unwrap();
    h.synchronize().unwrap();

    let got = out.to_cpu_vec_f32().unwrap();
    for i in 0..n {
        let v = x_data[i];
        let g = 0.5 * v * (1.0 + (0.7978845608f32 * (v + 0.044715 * v * v * v)).tanh());
        let want = g * y_data[i];
        assert!((got[i] - want).abs() < 1e-6, "out[{i}]: got {} want {want}", got[i]);
    }
}

#[test]
fn test_metal_fused_quant_gemm_q4_k() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 256usize);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32) * 0.2 - 1.0).collect();
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev.from_cpu(&b_data, &Shape::new(vec![n, k]), DType::F32).unwrap();

    let (out, h) = dev.fused_quant_gemm_q4_k(a.as_ref(), b.as_ref(), &Shape::new(vec![m, n])).unwrap();
    h.synchronize().unwrap();

    // Oracle: the backend quantizer, dequantized by the CPU Q4_K reference.
    let (packed, qh) = dev.quantize_on_device(b.as_ref(), QuantFormat::Q4K).unwrap();
    qh.synchronize().unwrap();
    let w = packed.to_cpu_vec_f32().unwrap();
    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                acc += a_data[i * k + ki] * w[col * k + ki];
            }
            want[i * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_quant_gemm_fp8() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 32usize);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32) * 0.2 - 1.0).collect();
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev.from_cpu(&b_data, &Shape::new(vec![n, k]), DType::F32).unwrap();

    let (out, h) = dev.fused_quant_gemm_fp8(a.as_ref(), b.as_ref(), &Shape::new(vec![m, n])).unwrap();
    h.synchronize().unwrap();

    // Oracle: the backend quantizer (header-prefixed), read back as f32.
    let (packed, qh) = dev.quantize_on_device(b.as_ref(), QuantFormat::Fp8).unwrap();
    qh.synchronize().unwrap();
    let w = packed.to_cpu_vec_f32().unwrap();
    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                acc += a_data[i * k + ki] * w[col * k + ki];
            }
            want[i * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_quant_gemm_iq4nl() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 32usize);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32) * 0.2 - 1.0).collect();
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev.from_cpu(&b_data, &Shape::new(vec![n, k]), DType::F32).unwrap();
    let (out, h) = dev.fused_quant_gemm_iq4nl(a.as_ref(), b.as_ref(), &Shape::new(vec![m, n])).unwrap();
    h.synchronize().unwrap();

    const KV: [f32; 16] = [
        -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0,
    ];
    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for blk in 0..k / 32 {
                let vals = &b_data[col * k + blk * 32..col * k + blk * 32 + 32];
                let amax = vals.iter().fold(0.0f32, |mx, v| mx.max(v.abs()));
                let d = amax / 127.0;
                for (j, bv) in vals.iter().enumerate() {
                    let mut best = 0;
                    let mut best_err = f32::MAX;
                    for (c, code) in KV.iter().enumerate() {
                        let err = (bv - d * code).abs();
                        if err < best_err {
                            best_err = err;
                            best = c;
                        }
                    }
                    acc += a_data[i * k + blk * 32 + j] * d * KV[best];
                }
            }
            want[i * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_quant_gemm_nutcracker() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 32usize);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32) * 0.2 - 1.0).collect();
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev.from_cpu(&b_data, &Shape::new(vec![n, k]), DType::F32).unwrap();
    let (out, h) = dev.fused_quant_gemm_nutcracker(a.as_ref(), b.as_ref(), &Shape::new(vec![m, n])).unwrap();
    h.synchronize().unwrap();

    let e2m1 = |c: i32| -> f32 {
        let mag = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize];
        if c & 8 != 0 { -mag } else { mag }
    };
    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for sub in 0..k / 16 {
                let vals = &b_data[col * k + sub * 16..col * k + sub * 16 + 16];
                let amax = vals.iter().fold(0.0f32, |mx, v| mx.max(v.abs()));
                let exp6 = if amax > 0.0 {
                    ((amax / 6.0).log2().ceil() as i32 + 31).clamp(0, 63)
                } else { 0 };
                let bs = 2.0f32.powi(exp6 - 31);
                for (j, bv) in vals.iter().enumerate() {
                    let av = bv.abs() / bs.max(1e-30);
                    let mut best = 1usize;
                    let mut best_err = f32::MAX;
                    for c in 1..8usize {
                        let err = (av - e2m1(c as i32)).abs();
                        if err < best_err { best_err = err; best = c; }
                    }
                    let code = best as i32 | if *bv < 0.0 { 8 } else { 0 };
                    acc += a_data[i * k + sub * 16 + j] * e2m1(code) * bs;
                }
            }
            want[i * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_kda_head_norm_gate() {
    let dev = MetalDevice::new(0).unwrap();
    let (heads, hd) = (2usize, 4usize);
    let acc_data = [1.0f32, -2.0, 3.0, 0.5, -1.0, 1.5, 0.0, 2.5];
    let nw = [1.0f32, 0.5, 1.5, 2.0];
    let z_data = [0.5f32, -1.0, 2.0, 0.0, -0.5, 1.0, -2.0, 3.0];
    let eps = 1e-5f32;
    let acc = dev.from_cpu(&acc_data, &Shape::new(vec![heads, hd]), DType::F32).unwrap();
    let nw_s = dev.from_cpu(&nw, &Shape::new(vec![hd]), DType::F32).unwrap();
    let z_s = dev.from_cpu(&z_data, &Shape::new(vec![heads, hd]), DType::F32).unwrap();

    let check = |z: Option<&dyn BackendStorage>, with_z: bool| {
        let (out, h) = dev
            .kda_head_norm_gate_impl(acc.as_ref(), nw_s.as_ref(), z, heads, hd, eps)
            .unwrap();
        h.synchronize().unwrap();
        let got = out.to_cpu_vec_f32().unwrap();
        for hh in 0..heads {
            let row = &acc_data[hh * hd..(hh + 1) * hd];
            let ss: f32 = row.iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss / hd as f32 + eps).sqrt();
            for i in 0..hd {
                let g = if with_z {
                    let zv = z_data[hh * hd + i];
                    zv / (1.0 + (-zv).exp())
                } else {
                    1.0
                };
                let want = row[i] * inv * nw[i] * g;
                let idx = hh * hd + i;
                assert!((got[idx] - want).abs() < 1e-5, "out[{idx}]: got {} want {want}", got[idx]);
            }
        }
    };
    check(None, false);
    check(Some(z_s.as_ref()), true);
}

#[test]
fn test_metal_fused_quant_gemm_q6_k() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 256usize);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32) * 0.2 - 1.0).collect();
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev.from_cpu(&b_data, &Shape::new(vec![n, k]), DType::F32).unwrap();
    let (out, h) = dev.fused_quant_gemm_q6_k(a.as_ref(), b.as_ref(), &Shape::new(vec![m, n])).unwrap();
    h.synchronize().unwrap();

    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for col in 0..n {
            let base = col * k;
            let mut acc = 0.0f32;
            for sb in 0..k / 256 {
                let sb_base = base + sb * 256;
                let mut amax16 = [0.0f32; 16];
                let mut max_amax = 0.0f32;
                for si in 0..16 {
                    let am = (0..16).fold(0.0f32, |mx, j| mx.max(b_data[sb_base + si * 16 + j].abs()));
                    amax16[si] = am;
                    max_amax = max_amax.max(am);
                }
                let d = max_amax / (127.0 * 31.0);
                for si in 0..16 {
                    let sc = if d > 0.0 { ((amax16[si] / (d * 31.0)).round() as i32).clamp(1, 127) } else { 1 };
                    let dsc = d * sc as f32;
                    for j in 0..16 {
                        let v = b_data[sb_base + si * 16 + j];
                        let q = if dsc > 0.0 { ((v / dsc).round() as i32 + 32).clamp(0, 63) } else { 32 };
                        acc += a_data[i * k + sb * 256 + si * 16 + j] * dsc * (q - 32) as f32;
                    }
                }
            }
            want[i * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_quant_gemm_q5_k() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 256usize);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32) * 0.2 - 1.0).collect();
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev.from_cpu(&b_data, &Shape::new(vec![n, k]), DType::F32).unwrap();
    let (out, h) = dev.fused_quant_gemm_q5_k(a.as_ref(), b.as_ref(), &Shape::new(vec![m, n])).unwrap();
    h.synchronize().unwrap();

    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for col in 0..n {
            let base = col * k;
            let mut acc = 0.0f32;
            for sb in 0..k / 256 {
                let sbase = base + sb * 256;
                let mut mn = [0.0f32; 8];
                let mut mx = [0.0f32; 8];
                for si in 0..8 {
                    let vals = &b_data[sbase + si * 32..sbase + si * 32 + 32];
                    mn[si] = vals.iter().cloned().fold(f32::INFINITY, f32::min);
                    mx[si] = vals.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                }
                let di: Vec<f32> = (0..8).map(|si| (mx[si] - mn[si]) / 31.0).collect();
                let mi: Vec<f32> = (0..8).map(|si| -mn[si]).collect();
                let max_d = di.iter().cloned().fold(0.0f32, f32::max);
                let max_m = mi.iter().cloned().fold(0.0f32, f32::max);
                let d = max_d / 63.0;
                let dmin = max_m / 63.0;
                for si in 0..8 {
                    let sc = if d > 0.0 { ((di[si] / d).round() as i32).clamp(0, 63) } else { 0 };
                    let ms = if dmin > 0.0 { ((mi[si] / dmin).round() as i32).clamp(0, 63) } else { 0 };
                    let de = d * sc as f32;
                    let me = dmin * ms as f32;
                    for j in 0..32 {
                        let v = b_data[sbase + si * 32 + j];
                        let q = if de > 0.0 { ((v + me) / de).round() as i32 } else { 0 };
                        let q = q.clamp(0, 31);
                        acc += a_data[i * k + sb * 256 + si * 32 + j] * (de * q as f32 - me);
                    }
                }
            }
            want[i * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_quant_gemm_iq4xs() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 256usize);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32) * 0.2 - 1.0).collect();
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev.from_cpu(&b_data, &Shape::new(vec![n, k]), DType::F32).unwrap();
    let (out, h) = dev.fused_quant_gemm_iq4xs(a.as_ref(), b.as_ref(), &Shape::new(vec![m, n])).unwrap();
    h.synchronize().unwrap();

    const KV: [f32; 16] = [
        -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0,
    ];
    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for col in 0..n {
            let base = col * k;
            let mut acc = 0.0f32;
            for sb in 0..k / 256 {
                let sbase = base + sb * 256;
                let mut amax32 = [0.0f32; 8];
                let mut max_a = 0.0f32;
                for si in 0..8 {
                    let am = (0..32).fold(0.0f32, |mx, j| mx.max(b_data[sbase + si * 32 + j].abs()));
                    amax32[si] = am;
                    max_a = max_a.max(am);
                }
                let d = max_a / (31.0 * 127.0);
                for si in 0..8 {
                    let ls = if d > 0.0 {
                        ((amax32[si] / (d * 127.0)).round() as i32 + 32).clamp(33, 63)
                    } else {
                        33
                    };
                    let dl = d * (ls - 32) as f32;
                    for j in 0..32 {
                        let v = b_data[sbase + si * 32 + j];
                        let sv = if dl > 0.0 { v / dl } else { 0.0 };
                        let mut best = 0usize;
                        let mut best_err = f32::MAX;
                        for (c, code) in KV.iter().enumerate() {
                            let err = (sv - code).abs();
                            if err < best_err {
                                best_err = err;
                                best = c;
                            }
                        }
                        acc += a_data[i * k + sb * 256 + si * 32 + j] * dl * KV[best];
                    }
                }
            }
            want[i * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_tanh() {
    let dev = MetalDevice::new(0).unwrap();
    let data = [-2.0f32, -0.5, 0.0, 0.75, 3.0];
    let x = dev.from_cpu(&data, &Shape::new(vec![data.len()]), DType::F32).unwrap();
    let (out, h) = dev.tanh_op(x.as_ref(), &Shape::new(vec![data.len()])).unwrap();
    h.synchronize().unwrap();
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, v) in data.iter().enumerate() {
        assert!((got[i] - v.tanh()).abs() < 1e-6, "out[{i}]: got {} want {}", got[i], v.tanh());
    }
}

#[test]
fn test_metal_fused_quant_gemm_q8_0_packed() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 32usize);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let scales = [2.0f32, 0.5];
    let codes: Vec<Vec<i8>> = (0..n)
        .map(|c| (0..k).map(|j| ((c * 7 + j * 3) % 19) as i8 - 9).collect())
        .collect();
    let mut b_bytes = Vec::new();
    for c in 0..n {
        b_bytes.extend_from_slice(&half::f16::from_f32(scales[c]).to_bits().to_le_bytes());
        b_bytes.extend(codes[c].iter().map(|&q| q as u8));
    }
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev
        .from_cpu_bytes(&b_bytes, &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::KQuant(KQuantScheme::Q80) })
        .unwrap();
    let (out, h) = dev
        .fused_quant_gemm_q8_0_packed(a.as_ref(), b.as_ref(), &Shape::new(vec![m, n]), 8)
        .unwrap();
    h.synchronize().unwrap();

    let got = out.to_cpu_vec_f32().unwrap();
    for i in 0..m {
        for c in 0..n {
            let mut want = 0.0f32;
            for j in 0..k {
                want += a_data[i * k + j] * (codes[c][j] as f32) * scales[c];
            }
            let idx = i * n + c;
            assert!((got[idx] - want).abs() < 1e-4, "out[{idx}]: got {} want {want}", got[idx]);
        }
    }
}

#[test]
fn test_metal_neutral_scythe_worker() {
    use grim_tensor::scythe::ScytheRingWorker;
    let dev = MetalDevice::new(0).unwrap();
    let u32_dtype = DType { arith: ArithType::U32, storage: Storage::Native };
    // Four 64-byte descriptor slots, all nop/pending.
    let slots = dev.zeros(&Shape::new(vec![64]), DType::U32).unwrap();
    let head = dev
        .from_cpu_bytes(&1u32.to_le_bytes(), &Shape::new(vec![1]), u32_dtype.clone())
        .unwrap();
    let tail = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();
    let stop = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();

    let worker = ScytheRingWorker::new(slots, 4, head, tail, stop);
    let handle = worker.launch_bounded(&dev, 1).unwrap();
    handle.synchronize().unwrap();

    assert_eq!(worker.tail().to_cpu_vec_f32().unwrap()[0].to_bits(), 1);
}

#[test]
fn test_metal_neutral_scythe_enqueue() {
    use grim_backend_metal::MetalStorage;
    use grim_tensor::scythe::{ScytheRingWorker, ScytheTaskDescriptor};
    let dev = MetalDevice::new(0).unwrap();
    let slots = dev.zeros(&Shape::new(vec![64]), DType::U32).unwrap(); // 4 x 64B slots
    let head = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();
    let tail = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();
    let stop = dev.zeros(&Shape::new(vec![1]), DType::U32).unwrap();
    let worker = ScytheRingWorker::new(slots, 4, head, tail, stop);

    let slots_io = worker.slots().as_any().downcast_ref::<MetalStorage>().unwrap();
    let head_io = worker.head().as_any().downcast_ref::<MetalStorage>().unwrap();
    let desc = ScytheTaskDescriptor::default(); // opcode 0 (nop), status pending
    assert_eq!(worker.enqueue(&desc, slots_io, head_io).unwrap(), 0);
    assert_eq!(worker.head().to_cpu_vec_f32().unwrap()[0].to_bits(), 1);

    let handle = worker.launch_bounded(&dev, 1).unwrap();
    handle.synchronize().unwrap();
    assert_eq!(worker.tail().to_cpu_vec_f32().unwrap()[0].to_bits(), 1);
}

#[test]
fn test_metal_paged_mxfp4_multi_slot() {
    use grim_tensor::{AttentionOps, PagedKvQuantFormat};
    let dev = MetalDevice::new(0).unwrap();
    let (page_size, max_blocks, kv_seq, kv_heads, heads, hd) =
        (2usize, 2usize, 3usize, 1usize, 1usize, 2usize);
    let (k_scale, v_scale) = (0.5f32, 0.25f32);
    let k_codes: [u8; 16] = std::array::from_fn(|j| ((j * 5 + 3) & 0xFF) as u8);
    let v_codes: [u8; 16] = std::array::from_fn(|j| ((j * 7 + 1) & 0xFF) as u8);
    let k_bytes: Vec<u8> = std::iter::once(127u8).chain(k_codes).collect();
    let v_bytes: Vec<u8> = std::iter::once(127u8).chain(v_codes).collect();
    let table: Vec<u8> = [0u32, 1].iter().flat_map(|b| b.to_le_bytes()).collect();
    let u8_dtype = DType { arith: ArithType::U8, storage: Storage::Native };

    let q_data = [1.0f32, 2.0];
    let q = dev.from_cpu(&q_data, &Shape::new(vec![1, heads, hd]), DType::F32).unwrap();
    let bt = dev.from_cpu_bytes(&table, &Shape::new(vec![2]), u8_dtype.clone()).unwrap();
    let kp = dev.from_cpu_bytes(&k_bytes, &Shape::new(vec![17]), u8_dtype.clone()).unwrap();
    let vp = dev.from_cpu_bytes(&v_bytes, &Shape::new(vec![17]), u8_dtype).unwrap();

    let (out, handle) = dev
        .qkv_attention_paged_quant(
            q.as_ref(), bt.as_ref(), kp.as_ref(), vp.as_ref(), kv_heads, max_blocks,
            page_size, kv_seq, 0, &Shape::new(vec![1, heads, hd]),
            PagedKvQuantFormat::MxFp4, k_scale, v_scale,
        )
        .unwrap();
    handle.synchronize().unwrap();

    // Reference decode: element e uses group e/32 (all one group here).
    let dec = |codes: &[u8], e: usize| -> f32 {
        let cb = codes[(e % 32) / 2];
        let nib = if e % 2 == 0 { (cb & 0x0F) as i32 } else { (cb >> 4) as i32 };
        let mag = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(nib & 7) as usize];
        if nib & 8 != 0 { -mag } else { mag }
    };
    let inv = 1.0f32 / (hd as f32).sqrt();
    let mut scores = Vec::new();
    for j in 0..kv_seq {
        let phys = [0usize, 1][j / page_size];
        let entry = (phys * page_size + j % page_size) * hd;
        let mut dot = 0.0f32;
        for d in 0..hd {
            dot += q_data[d] * dec(&k_codes, entry + d) * k_scale;
        }
        scores.push(dot * inv);
    }
    let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut want = vec![0.0f32; hd];
    for (j, e) in exps.iter().enumerate() {
        let phys = [0usize, 1][j / page_size];
        let entry = (phys * page_size + j % page_size) * hd;
        for d in 0..hd {
            want[d] += (e / sum) * dec(&v_codes, entry + d) * v_scale;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-5, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_quant_gemm_mxfp8() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 32usize);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32) * 0.2 - 1.0).collect();
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev.from_cpu(&b_data, &Shape::new(vec![n, k]), DType::F32).unwrap();

    let (out, h) = dev.fused_quant_gemm_mxfp8(a.as_ref(), b.as_ref(), &Shape::new(vec![m, n])).unwrap();
    h.synchronize().unwrap();

    let (packed, qh) = dev.quantize_on_device(b.as_ref(), QuantFormat::Fp8Block16).unwrap();
    qh.synchronize().unwrap();
    let w = packed.to_cpu_vec_f32().unwrap();
    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                acc += a_data[i * k + ki] * w[col * k + ki];
            }
            want[i * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_quant_gemm_nvfp4() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 32usize);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32) * 0.2 - 1.0).collect();
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev.from_cpu(&b_data, &Shape::new(vec![n, k]), DType::F32).unwrap();

    let (out, h) = dev.fused_quant_gemm_nvfp4(a.as_ref(), b.as_ref(), &Shape::new(vec![m, n])).unwrap();
    h.synchronize().unwrap();

    let e2m1 = |c: i32| -> f32 {
        let mag = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize];
        if c & 8 != 0 { -mag } else { mag }
    };
    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for sub in 0..k / 16 {
                let vals = &b_data[col * k + sub * 16..col * k + sub * 16 + 16];
                let amax = vals.iter().fold(0.0f32, |mx, v| mx.max(v.abs()));
                let e = if amax > 0.0 { ((amax / 6.0).log2().ceil() as i32).clamp(-6, 8) } else { 0 };
                let scale = 2.0f32.powi(e);
                for (j, bv) in vals.iter().enumerate() {
                    let av = bv.abs() / scale.max(1e-30);
                    let mut best = 0usize;
                    let mut best_err = f32::MAX;
                    for c in 0..8usize {
                        let err = (av - e2m1(c as i32)).abs();
                        if err < best_err { best_err = err; best = c; }
                    }
                    let code = best as i32 | if *bv < 0.0 { 8 } else { 0 };
                    acc += a_data[i * k + sub * 16 + j] * e2m1(code) * scale;
                }
            }
            want[i * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "out[{i}]: got {g} want {w}");
    }
}
