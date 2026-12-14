//! GPU parity tests for `AutogradOps` on `CudaDevice`.
//!
//! Every oracle below is an independent CPU implementation written from the
//! documented op contract: closed-form derivatives where they exist, an
//! explicit Jacobian-vector product for softmax, and a finite-difference check
//! for RoPE. None of them calls the CUDA kernels, so a passing test means the
//! kernels agree with the math, not with themselves.

use super::common::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::cuda_device::CudaDevice;
    use crate::memory::storage::CudaStorage;
    use grim_tensor::dtype::DType;
    use grim_tensor::{AutogradOps, BackendStorage, CoreTensorOps, Shape};

    /// Deterministic pseudo-random f32 values in [-1, 1).
    fn pseudo_random(seed: u64, n: usize) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0
            })
            .collect()
    }

    fn upload(dev: &CudaDevice, data: &[f32], dims: &[usize]) -> Box<dyn BackendStorage> {
        dev.from_cpu(data, &Shape::new(dims.to_vec()), DType::F32)
            .expect("upload F32 storage")
    }

    fn upload_u32(dev: &CudaDevice, values: &[u32]) -> Box<dyn BackendStorage> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Box::new(
            CudaStorage::copy_from_host_raw_bytes(
                &bytes,
                &Shape::new(vec![values.len()]),
                DType::U32,
                dev.ordinal,
            )
            .expect("upload U32 storage"),
        )
    }

    fn read(s: &dyn BackendStorage) -> Vec<f32> {
        s.to_cpu_vec_f32().expect("read back F32 storage")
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

    // ─── RMSNorm backward ────────────────────────────────────────────

    /// Closed form: with `rms = sqrt(mean(x^2) + eps)`,
    /// `dx_i = w_i/rms * g_i - x_i * sum_j(g_j w_j x_j) / (row_len * rms^3)` and
    /// `dw_i = sum_rows g_i * x_i / rms`.
    #[test]
    fn test_rmsnorm_backward_matches_cpu_reference() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (rows, row_len) = (5usize, 7usize);
        let eps = 1e-6f32;
        let x = pseudo_random(1, rows * row_len);
        let w = pseudo_random(2, row_len);
        let g = pseudo_random(3, rows * row_len);

        let x_s = upload(&dev, &x, &[rows, row_len]);
        let w_s = upload(&dev, &w, &[row_len]);
        let g_s = upload(&dev, &g, &[rows, row_len]);
        let x_shape = Shape::new(vec![rows, row_len]);
        let w_shape = Shape::new(vec![row_len]);
        let (dx_s, dw_s, handle) = dev
            .rmsnorm_backward(
                x_s.as_ref(),
                w_s.as_ref(),
                g_s.as_ref(),
                eps,
                &x_shape,
                &w_shape,
            )
            .expect("rmsnorm_backward");
        handle.synchronize().expect("sync");
        let dx = read(dx_s.as_ref());
        let dw = read(dw_s.as_ref());

        let mut want_dx = vec![0.0f32; rows * row_len];
        let mut want_dw = vec![0.0f32; row_len];
        for r in 0..rows {
            let base = r * row_len;
            let ss: f32 = (0..row_len).map(|i| x[base + i] * x[base + i]).sum();
            let rms = (ss / row_len as f32 + eps).sqrt();
            let rms_inv = 1.0 / rms;
            let sum_g_w_x: f32 = (0..row_len).map(|i| g[base + i] * w[i] * x[base + i]).sum();
            let scale_sub = (sum_g_w_x / row_len as f32) * rms_inv * rms_inv * rms_inv;
            for i in 0..row_len {
                want_dx[base + i] = (w[i] * rms_inv) * g[base + i] - x[base + i] * scale_sub;
                want_dw[i] += g[base + i] * (x[base + i] * rms_inv);
            }
        }
        assert_close("rmsnorm dx", &dx, &want_dx, 1e-5);
        assert_close("rmsnorm dw", &dw, &want_dw, 1e-5);
    }

    // ─── RoPE backward ───────────────────────────────────────────────

    /// Finite differences of the forward rotation
    /// `y0 = x0 c - x1 s`, `y1 = x0 s + x1 c` against `loss = sum(g * y)`.
    /// The forward map is linear, so central differences are exact up to
    /// floating-point rounding and the check is independent of the backward
    /// formula.
    #[test]
    fn test_rope_backward_matches_finite_difference() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (tokens, heads, half) = (3usize, 2usize, 4usize);
        let head_dim = half * 2;
        let total = tokens * heads * head_dim;
        let g = pseudo_random(10, total);
        let cos = pseudo_random(11, half);
        let sin = pseudo_random(12, half);

        let g_s = upload(&dev, &g, &[tokens, heads, head_dim]);
        let cos_s = upload(&dev, &cos, &[half]);
        let sin_s = upload(&dev, &sin, &[half]);
        let out_shape = Shape::new(vec![tokens, heads, head_dim]);
        let (dx_s, handle) = dev
            .rope_backward(g_s.as_ref(), cos_s.as_ref(), sin_s.as_ref(), &out_shape)
            .expect("rope_backward");
        handle.synchronize().expect("sync");
        let dx = read(dx_s.as_ref());

        let forward = |x: &[f32]| -> Vec<f32> {
            let mut y = x.to_vec();
            for t in 0..tokens * heads {
                let off = t * head_dim;
                for i in 0..half {
                    let (x0, x1) = (x[off + i], x[off + half + i]);
                    let (c, s) = (cos[i], sin[i]);
                    y[off + i] = x0 * c - x1 * s;
                    y[off + half + i] = x0 * s + x1 * c;
                }
            }
            y
        };
        let loss =
            |x: &[f32]| -> f32 { forward(x).iter().zip(g.iter()).map(|(y, gv)| y * gv).sum() };
        let h = 1e-2f32;
        let mut want = vec![0.0f32; total];
        for j in 0..total {
            let mut xp = vec![0.0f32; total];
            let mut xm = vec![0.0f32; total];
            xp[j] = h;
            xm[j] = -h;
            want[j] = (loss(&xp) - loss(&xm)) / (2.0 * h);
        }
        assert_close("rope dx", &dx, &want, 1e-3);
    }

    // ─── Softmax backward ───────────────────────────────────────────

    /// Explicit Jacobian-vector product of the forward softmax:
    /// `dx_i = sum_j g_j * J[j, i]` with `J[j, i] = s_j * (delta_ji - s_i)`.
    /// Written from the forward map, not from the simplified `s*(g - <g,s>)`
    /// form the kernel uses.
    #[test]
    fn test_softmax_backward_matches_cpu_reference() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (rows, row_len) = (4usize, 9usize);
        let logits = pseudo_random(20, rows * row_len);
        let g = pseudo_random(21, rows * row_len);

        // Forward softmax (independent implementation) is the `softmax_out` input.
        let mut s = vec![0.0f32; logits.len()];
        for r in 0..rows {
            let row = &logits[r * row_len..(r + 1) * row_len];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for i in 0..row_len {
                s[r * row_len + i] = exps[i] / sum;
            }
        }

        let g_s = upload(&dev, &g, &[rows, row_len]);
        let s_s = upload(&dev, &s, &[rows, row_len]);
        let out_shape = Shape::new(vec![rows, row_len]);
        let (dx_s, handle) = dev
            .softmax_backward(g_s.as_ref(), s_s.as_ref(), &out_shape)
            .expect("softmax_backward");
        handle.synchronize().expect("sync");
        let dx = read(dx_s.as_ref());

        let mut want = vec![0.0f32; rows * row_len];
        for r in 0..rows {
            let grow = &g[r * row_len..(r + 1) * row_len];
            let srow = &s[r * row_len..(r + 1) * row_len];
            for i in 0..row_len {
                let mut acc = 0.0f32;
                for j in 0..row_len {
                    let jac = srow[j] * ((if i == j { 1.0 } else { 0.0 }) - srow[i]);
                    acc += grow[j] * jac;
                }
                want[r * row_len + i] = acc;
            }
        }
        assert_close("softmax dx", &dx, &want, 1e-6);
    }

    // ─── Embedding backward ─────────────────────────────────────────

    /// Scatter-add reference, with repeated token ids so the atomic
    /// accumulation path is exercised (every duplicate must contribute).
    #[test]
    fn test_embedding_backward_matches_cpu_reference() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (vocab, hidden) = (5usize, 3usize);
        let ids: Vec<u32> = vec![2, 0, 2, 3, 0, 2];
        let grad = pseudo_random(30, ids.len() * hidden);

        let grad_s = upload(&dev, &grad, &[ids.len(), hidden]);
        let (dw_s, handle) = dev
            .embedding_backward(grad_s.as_ref(), &ids, vocab, hidden)
            .expect("embedding_backward");
        handle.synchronize().expect("sync");
        let dw = read(dw_s.as_ref());

        let mut want = vec![0.0f32; vocab * hidden];
        for (t, &tok) in ids.iter().enumerate() {
            for d in 0..hidden {
                want[tok as usize * hidden + d] += grad[t * hidden + d];
            }
        }
        assert_close("embedding dweight", &dw, &want, 1e-6);
    }

    // ─── log-softmax VJP ─────────────────────────────────────────────

    fn log_softmax_ref(
        logits: &[f32],
        targets: &[u32],
        d_loss: f32,
        ignore_index: u32,
        vocab: usize,
        seq_len: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; seq_len * vocab];
        for row in 0..seq_len {
            let t = targets[row];
            if t == ignore_index || (t as usize) >= vocab {
                continue;
            }
            let row_logits = &logits[row * vocab..(row + 1) * vocab];
            let max = row_logits.iter().copied().fold(f32::MIN, f32::max);
            let exps: Vec<f32> = row_logits.iter().map(|v| (v - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for v in 0..vocab {
                let delta = if v == t as usize { 1.0 } else { 0.0 };
                out[row * vocab + v] = d_loss * (delta - exps[v] * inv);
            }
        }
        out
    }

    #[test]
    fn test_log_softmax_vjp_matches_cpu_reference() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (seq_len, vocab) = (4usize, 33usize);
        // Mixed-sign logits with a large-magnitude row (max-reduction stability).
        let logits: Vec<f32> = (0..seq_len * vocab)
            .map(|i| ((i % 13) as f32 * 0.37 - 2.22) + ((i / vocab) as f32) * 3.1)
            .collect();
        let targets: Vec<u32> = vec![0, 7, 32, 16];
        let (d_loss, ignore_index) = (0.73f32, 999u32);

        let logits_s = upload(&dev, &logits, &[seq_len, vocab]);
        let targets_s = upload_u32(&dev, &targets);
        let (grad_s, handle) = dev
            .log_softmax_vjp(
                logits_s.as_ref(),
                targets_s.as_ref(),
                d_loss,
                ignore_index,
                vocab,
                seq_len,
            )
            .expect("log_softmax_vjp");
        handle.synchronize().expect("sync");
        let got = read(grad_s.as_ref());
        let want = log_softmax_ref(&logits, &targets, d_loss, ignore_index, vocab, seq_len);
        assert_close("log_softmax_vjp", &got, &want, 1e-4);
    }

    /// Rows whose target is `ignore_index` or out of range must be exactly zero.
    #[test]
    fn test_log_softmax_vjp_ignored_rows_are_zero() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (seq_len, vocab) = (4usize, 17usize);
        let logits: Vec<f32> = (0..seq_len * vocab)
            .map(|i| ((i % 7) as f32 * 0.53) - 1.59)
            .collect();
        // Row 0: ignore_index; row 1: out-of-range target; row 2: valid; row 3: ignore.
        let targets: Vec<u32> = vec![999, 17, 5, 999];
        let ignore_index = 999u32;

        let logits_s = upload(&dev, &logits, &[seq_len, vocab]);
        let targets_s = upload_u32(&dev, &targets);
        let (grad_s, handle) = dev
            .log_softmax_vjp(
                logits_s.as_ref(),
                targets_s.as_ref(),
                1.0,
                ignore_index,
                vocab,
                seq_len,
            )
            .expect("log_softmax_vjp");
        handle.synchronize().expect("sync");
        let got = read(grad_s.as_ref());

        for row in [0usize, 1, 3] {
            for v in 0..vocab {
                assert_eq!(
                    got[row * vocab + v],
                    0.0,
                    "ignored row {row}[{v}] must be zero, got {}",
                    got[row * vocab + v]
                );
            }
        }
        let want = log_softmax_ref(&logits, &targets, 1.0, ignore_index, vocab, seq_len);
        assert_close("log_softmax_vjp ignored", &got, &want, 1e-4);
    }

    // ─── LoRA accumulate ────────────────────────────────────────────

    /// Naive triple-loop reference: `out[b, o] = base[b, o] + scale * sum_r
    /// (sum_k x[b, k] A[r, k]) B[o, r]`.
    #[test]
    fn test_lora_accumulate_matches_cpu_reference() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (batch, in_features, rank, out_features) = (3usize, 6usize, 2usize, 4usize);
        let scale = 0.5f32;
        let x = pseudo_random(40, batch * in_features);
        let a = pseudo_random(41, rank * in_features);
        let b = pseudo_random(42, out_features * rank);
        let base = pseudo_random(43, batch * out_features);

        let x_s = upload(&dev, &x, &[batch, in_features]);
        let a_s = upload(&dev, &a, &[rank, in_features]);
        let b_s = upload(&dev, &b, &[out_features, rank]);
        let base_s = upload(&dev, &base, &[batch, out_features]);
        let out_shape = Shape::new(vec![batch, out_features]);
        let (out_s, handle) = dev
            .lora_accumulate(
                base_s.as_ref(),
                x_s.as_ref(),
                a_s.as_ref(),
                b_s.as_ref(),
                scale,
                &out_shape,
            )
            .expect("lora_accumulate");
        handle.synchronize().expect("sync");
        let out = read(out_s.as_ref());

        let mut want = vec![0.0f32; batch * out_features];
        for bi in 0..batch {
            for o in 0..out_features {
                let mut acc = 0.0f32;
                for r in 0..rank {
                    let h: f32 = (0..in_features)
                        .map(|k| x[bi * in_features + k] * a[r * in_features + k])
                        .sum();
                    acc += h * b[o * rank + r];
                }
                want[bi * out_features + o] = base[bi * out_features + o] + scale * acc;
            }
        }
        assert_close("lora_accumulate", &out, &want, 1e-5);
    }

    #[test]
    fn test_lora_accumulate_rejects_mismatched_rank() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let x_s = upload(&dev, &[1.0, 2.0], &[1, 2]);
        let a_s = upload(&dev, &[1.0, 1.0, 1.0, 1.0], &[2, 2]);
        let b_s = upload(&dev, &[1.0, 1.0, 1.0], &[1, 3]);
        let base_s = upload(&dev, &[0.0], &[1, 1]);
        let err = match dev.lora_accumulate(
            base_s.as_ref(),
            x_s.as_ref(),
            a_s.as_ref(),
            b_s.as_ref(),
            1.0,
            &Shape::new(vec![1, 1]),
        ) {
            Ok(_) => panic!("rank mismatch must be rejected"),
            Err(e) => e,
        };
        assert!(
            format!("{err}").contains("rank"),
            "error should name the rank mismatch, got: {err}"
        );
    }
}
