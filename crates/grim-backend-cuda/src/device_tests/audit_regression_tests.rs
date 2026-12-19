//! Regression tests for the CUDA backend correctness audit
//! (plans/plan-cuda-blue.md): handle/stream contract, input validation, and
//! per-query attention masking.

use super::common::*;

#[cfg(test)]
mod tests {
    use super::*;
    use grim_tensor::dtype::DType;
    use grim_tensor::{
        AttentionOps, AutogradOps, BackendStorage, CoreTensorOps, GraphCaptureOps, OptimizerOps,
        QuantFormat, QuantOps, Shape,
    };

    fn f32_storage(
        dev: &crate::device::cuda_device::CudaDevice,
        data: &[f32],
        dims: Vec<usize>,
    ) -> Box<dyn BackendStorage> {
        dev.from_cpu(data, &Shape::new(dims), DType::F32).unwrap()
    }

    /// Single-head attention reference; `range(query)` gives the inclusive
    /// [lo, hi] key range that query attends.
    fn reference_attention(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq: usize,
        d: usize,
        range: impl Fn(usize) -> (usize, usize),
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; seq * d];
        let scale = 1.0 / (d as f32).sqrt();
        for i in 0..seq {
            let (lo, hi) = range(i);
            let mut scores = Vec::with_capacity(hi + 1 - lo);
            for j in lo..=hi {
                let mut dot = 0.0;
                for t in 0..d {
                    dot += q[i * d + t] * k[j * d + t];
                }
                scores.push(dot * scale);
            }
            let mx = scores.iter().cloned().fold(f32::MIN, f32::max);
            let mut sum = 0.0;
            for s in scores.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            for (idx, j) in (lo..=hi).enumerate() {
                for t in 0..d {
                    out[i * d + t] += scores[idx] / sum * v[j * d + t];
                }
            }
        }
        out
    }

    fn assert_close(label: &str, actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "{label}[{i}]: got {a}, want {e} (tol {tol})"
            );
        }
    }

    /// A launch handle must not claim completion before the work is done, and
    /// `synchronize` must be a real wait (CB-0.1/CB-0.2, M1/M2).
    #[test]
    fn test_cuda_matmul_handle_tracks_stream() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let a = f32_storage(&dev, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]);
        let b = f32_storage(&dev, &[1.0, 0.0, 0.0, 1.0, 2.0, 3.0], vec![3, 2]);
        let out_shape = Shape::new(vec![3, 3]);
        let (c, h) = dev.matmul(a.as_ref(), b.as_ref(), &out_shape).unwrap();
        h.synchronize().unwrap();
        assert!(h.is_ready(), "handle ready after synchronize");
        let got = c.to_cpu_vec_f32().unwrap();
        let want = [1.0, 2.0, 8.0, 3.0, 4.0, 18.0, 5.0, 6.0, 28.0];
        assert_close("matmul", &got, &want, 1e-5);
    }

    /// Empty work is a no-op, not a zero-sized grid launch (CB-5.1, L2).
    #[test]
    fn test_cuda_add_empty_shape_is_noop() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let empty = f32_storage(&dev, &[], vec![0]);
        let (out, h) = dev
            .add(empty.as_ref(), empty.as_ref(), &Shape::new(vec![0]))
            .unwrap();
        assert!(h.is_ready());
        assert!(out.to_cpu_vec_f32().unwrap().is_empty());
    }

    /// Out-of-range token ids and a short output used to reach the unchecked
    /// kernel (H2, CB-4.1).
    #[test]
    fn test_cuda_embedding_rejects_oob_token_and_short_out() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let table = f32_storage(&dev, &[0.0; 8], vec![2, 4]);
        assert!(
            dev.embedding(table.as_ref(), &[5], &Shape::new(vec![1, 4]))
                .is_err(),
            "token past the table must be rejected"
        );
        assert!(
            dev.embedding(table.as_ref(), &[0, 1], &Shape::new(vec![1, 4]))
                .is_err(),
            "out smaller than indices x dim must be rejected"
        );
        let (emb, h) = dev
            .embedding(table.as_ref(), &[], &Shape::new(vec![0, 4]))
            .unwrap();
        assert!(h.is_ready());
        assert_eq!(emb.shape().elem_count(), 0);
    }

    /// `total` past the operand length used to be trusted (M8, CB-4.2).
    #[test]
    fn test_cuda_optimizer_rejects_total_past_storage() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let p = f32_storage(&dev, &[1.0; 4], vec![4]);
        let g = f32_storage(&dev, &[0.1; 4], vec![4]);
        let m = f32_storage(&dev, &[0.0; 4], vec![4]);
        let v = f32_storage(&dev, &[0.0; 4], vec![4]);
        assert!(
            dev.fused_adamw_step(
                p.as_ref(),
                g.as_ref(),
                m.as_ref(),
                v.as_ref(),
                0.1,
                0.9,
                0.99,
                1e-8,
                0.0,
                0.1,
                0.1,
                8,
            )
            .is_err(),
            "total larger than the operand must be rejected"
        );
    }

    /// x's trailing dim must match the weight row length (M9, CB-4.3).
    #[test]
    fn test_cuda_rmsnorm_backward_rejects_trailing_dim_mismatch() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let x = f32_storage(&dev, &[1.0; 16], vec![2, 8]);
        let w = f32_storage(&dev, &[1.0; 4], vec![4]);
        let g = f32_storage(&dev, &[1.0; 16], vec![2, 8]);
        assert!(
            dev.rmsnorm_backward(
                x.as_ref(),
                w.as_ref(),
                g.as_ref(),
                1e-6,
                &Shape::new(vec![2, 8]),
                &Shape::new(vec![4]),
            )
            .is_err(),
            "trailing dim 8 with weight length 4 must be rejected"
        );
    }

    /// `quantized_matmul` indexed dims before checking rank (M12, CB-4.6).
    #[test]
    fn test_cuda_quantized_matmul_rejects_rank1_a() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let one_d = f32_storage(&dev, &[1.0, 2.0], vec![2]);
        let b = f32_storage(&dev, &[0.0; 8], vec![2, 4]);
        assert!(
            dev.quantized_matmul(
                one_d.as_ref(),
                b.as_ref(),
                &[],
                QuantFormat::Q4K,
                &Shape::new(vec![1, 2]),
            )
            .is_err(),
            "1-D a must be rejected, not indexed"
        );
    }

    /// The K-quant fused path must reject a B buffer shorter than the packed
    /// layout it is about to decode (M12, CB-4.6).
    #[test]
    fn test_cuda_quantized_matmul_rejects_short_b() {
        use grim_tensor::dtype::Storage as DTypeStorage;
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let a = f32_storage(&dev, &[1.0; 256], vec![1, 256]);
        // Q4K needs 144 B per 256 weights; 100 B is short.
        let b = upload_packed(
            &dev,
            &[0u8; 100],
            &Shape::new(vec![1, 256]),
            DTypeStorage::KQuant(grim_tensor::KQuantScheme::Q4K),
        );
        assert!(
            dev.quantized_matmul(
                a.as_ref(),
                b.as_ref(),
                &[],
                QuantFormat::Q4K,
                &Shape::new(vec![1, 1]),
            )
            .is_err(),
            "short packed B must be rejected before launch"
        );
    }

    /// Host-staged staging (malloc/memcpy/sync) is illegal in a capture; the
    /// op must say so instead of corrupting the capture (CB-2.1, M4).
    #[test]
    fn test_cuda_host_staged_ops_reject_capture() {
        let Some(base) = dequant_test_device() else {
            return;
        };
        let Ok(dev) = crate::device::cuda_device::CudaDevice::with_private_stream(base.ordinal())
        else {
            return;
        };
        let table = f32_storage(&dev, &[0.0; 8], vec![2, 4]);
        let key = "audit_capture_reject";
        dev.begin_graph_capture(key).expect("begin capture");
        let res = dev.embedding(table.as_ref(), &[0], &Shape::new(vec![1, 4]));
        let _ = dev.end_graph_capture(key);
        assert!(
            matches!(res, Err(crate::Error::Unimplemented(_))),
            "embedding during capture must be Unimplemented"
        );
    }

    /// Cross-attention is non-causal: every query attends the whole KV range
    /// (H1, CB-3.1).
    #[test]
    fn test_cuda_cross_attention_attends_all_kv() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (seq, kv, d) = (2usize, 3usize, 4usize);
        let q: Vec<f32> = (0..seq * d).map(|i| (i as f32 * 0.7).sin()).collect();
        let k: Vec<f32> = (0..kv * d).map(|i| (i as f32 * 0.3).cos()).collect();
        let v: Vec<f32> = (0..kv * d).map(|i| (i as f32 * 0.5).sin()).collect();
        let q_s = f32_storage(&dev, &q, vec![seq, d]);
        let k_s = f32_storage(&dev, &k, vec![kv, d]);
        let v_s = f32_storage(&dev, &v, vec![kv, d]);
        let out_shape = Shape::new(vec![seq, d]);
        let (out, h) = dev
            .cross_attention(q_s.as_ref(), k_s.as_ref(), v_s.as_ref(), 1, d, seq, kv, &out_shape)
            .unwrap();
        h.synchronize().unwrap();
        let got = out.to_cpu_vec_f32().unwrap();
        let want = reference_attention(&q, &k, &v, seq, d, |_| (0, kv - 1));
        assert_close("cross_attention", &got, &want, 1e-5);
    }

    /// Sliding-window masking is per query row, not per launch (M3, CB-3.2).
    #[test]
    fn test_cuda_qkv_attention_window_is_per_query() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (seq, d, window) = (3usize, 4usize, 2usize);
        let q: Vec<f32> = (0..seq * d).map(|i| (i as f32 * 0.9).sin()).collect();
        let k: Vec<f32> = (0..seq * d).map(|i| (i as f32 * 0.4).cos()).collect();
        let v: Vec<f32> = (0..seq * d).map(|i| (i as f32 * 0.6).sin()).collect();
        let q_s = f32_storage(&dev, &q, vec![seq, d]);
        let k_s = f32_storage(&dev, &k, vec![seq, d]);
        let v_s = f32_storage(&dev, &v, vec![seq, d]);
        let out_shape = Shape::new(vec![seq, d]);
        let (out, h) = dev
            .qkv_attention(
                q_s.as_ref(),
                k_s.as_ref(),
                v_s.as_ref(),
                1,
                seq,
                0,
                Some(window),
                &out_shape,
                None,
                None,
            )
            .unwrap();
        h.synchronize().unwrap();
        let got = out.to_cpu_vec_f32().unwrap();
        let want = reference_attention(&q, &k, &v, seq, d, |i| {
            ((i + 1).saturating_sub(window), i)
        });
        assert_close("windowed prefill", &got, &want, 1e-5);
    }
}
