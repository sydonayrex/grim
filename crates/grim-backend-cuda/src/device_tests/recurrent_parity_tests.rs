//! GPU parity tests for `RecurrentOps` on `CudaDevice`.
//!
//! Every oracle below is an independent CPU implementation written from the
//! documented recurrence (the trait docs and the published update equations).
//! None of them calls the CUDA implementation or its former CPU fallback, so a
//! passing test means the kernel agrees with the math, not with itself.
//! `selective_scan_backward` is checked by finite differences.

use super::common::*;

#[cfg(test)]
mod tests {
    use super::*;
    use grim_tensor::dtype::DType;
    use grim_tensor::{BackendStorage, CoreTensorOps, RecurrentOps, Shape};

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

    fn upload(dev: &crate::device::cuda_device::CudaDevice, data: &[f32], dims: &[usize]) -> Box<dyn BackendStorage> {
        dev.from_cpu(data, &Shape::new(dims.to_vec()), DType::F32)
            .expect("upload F32 storage")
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

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    fn softplus(x: f32) -> f32 {
        if x > 20.0 {
            x
        } else if x < -20.0 {
            x.exp()
        } else {
            x.exp().ln_1p()
        }
    }

    /// L2 normalisation with the GDN epsilon: v / sqrt(sum(v^2) + eps).
    fn l2_normalize(v: &[f32], eps: f32) -> Vec<f32> {
        let ss: f32 = v.iter().map(|x| x * x).sum();
        let den = (ss + eps).sqrt();
        v.iter()
            .map(|x| if den > 0.0 { x / den } else { *x })
            .collect()
    }

    // ─── KDA batched decode ───────────────────────────────────────────

    /// One token of the gated delta rule, per value head, exactly as the
    /// published update describes it: decay the state, predict with the
    /// normalised key, correct with beta*(v - pred), then project with the
    /// normalised query. The head tail is the gated RMS norm.
    #[allow(clippy::too_many_arguments)]
    fn kda_batched_oracle(
        conv: &[f32],
        alpha: &[f32],
        beta: &[f32],
        dt_bias: &[f32],
        ssm_a: &[f32],
        norm_w: &[f32],
        z: Option<&[f32]>,
        state: &mut [f32],
        num_v: usize,
        num_k: usize,
        head_dim: usize,
        eps: f32,
    ) -> Vec<f32> {
        let key_dim = num_k * head_dim;
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; num_v * head_dim];
        for h in 0..num_v {
            let kh = h % num_k;
            let q_raw = &conv[kh * head_dim..(kh + 1) * head_dim];
            let k_raw = &conv[key_dim + kh * head_dim..key_dim + (kh + 1) * head_dim];
            let v_raw = &conv[2 * key_dim + h * head_dim..2 * key_dim + (h + 1) * head_dim];

            let q_s: Vec<f32> = q_raw.iter().map(|&x| silu(x)).collect();
            let k_s: Vec<f32> = k_raw.iter().map(|&x| silu(x)).collect();
            let v_s: Vec<f32> = v_raw.iter().map(|&x| silu(x)).collect();
            let q_n = l2_normalize(&q_s, eps);
            let k_n = l2_normalize(&k_s, eps);

            let gate = softplus(alpha[h] + dt_bias[h]) * ssm_a[h];
            let decay = gate.exp();
            let beta_val = 1.0 / (1.0 + (-beta[h]).exp());

            let s_head = &mut state[h * head_dim * head_dim..(h + 1) * head_dim * head_dim];
            let mut acc = vec![0.0f32; head_dim];
            for j in 0..head_dim {
                let row = &mut s_head[j * head_dim..(j + 1) * head_dim];
                let pred: f32 = k_n
                    .iter()
                    .zip(row.iter())
                    .map(|(k, s)| k * (decay * s))
                    .sum();
                let delta = beta_val * (v_s[j] - pred);
                let mut a = 0.0f32;
                for i in 0..head_dim {
                    let s = decay * row[i] + k_n[i] * delta;
                    row[i] = s;
                    a += q_n[i] * s;
                }
                acc[j] = a * inv_sqrt_d;
            }
            let ss: f32 = acc.iter().map(|a| a * a).sum();
            let inv_rms = 1.0 / (ss / head_dim as f32 + eps).sqrt();
            for i in 0..head_dim {
                let g = match z {
                    Some(zz) => silu(zz[h * head_dim + i]),
                    None => 1.0,
                };
                out[h * head_dim + i] = acc[i] * inv_rms * norm_w[i] * g;
            }
        }
        out
    }

    fn run_kda_batched_case(with_z: bool) {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (num_v, num_k, head_dim, eps) = (4usize, 2usize, 8usize, 1e-5f32);
        let key_dim = num_k * head_dim;
        let value_dim = num_v * head_dim;
        let conv_dim = 2 * key_dim + value_dim;

        let conv = pseudo_random(11, conv_dim);
        let alpha = pseudo_random(12, num_v);
        let beta = pseudo_random(13, num_v);
        let dt_bias = pseudo_random(14, num_v);
        // Negative ssm_a keeps the decay below one, as in a real checkpoint.
        let ssm_a: Vec<f32> = pseudo_random(15, num_v).iter().map(|x| -x.abs() - 0.5).collect();
        let norm_w: Vec<f32> = pseudo_random(16, head_dim).iter().map(|x| x + 1.5).collect();
        let z = pseudo_random(17, value_dim);
        let state0: Vec<f32> = pseudo_random(18, num_v * head_dim * head_dim)
            .iter()
            .map(|x| x * 0.1)
            .collect();

        let conv_s = upload(&dev, &conv, &[conv_dim]);
        let alpha_s = upload(&dev, &alpha, &[num_v]);
        let beta_s = upload(&dev, &beta, &[num_v]);
        let db_s = upload(&dev, &dt_bias, &[num_v]);
        let sa_s = upload(&dev, &ssm_a, &[num_v]);
        let nw_s = upload(&dev, &norm_w, &[head_dim]);
        let z_s = upload(&dev, &z, &[value_dim]);
        let state_s = upload(&dev, &state0, &[num_v, head_dim, head_dim]);
        let out_shape = Shape::new(vec![num_v, head_dim]);

        let (out_s, handle) = dev
            .kda_gated_delta_rule_batched(
                conv_s.as_ref(),
                alpha_s.as_ref(),
                beta_s.as_ref(),
                db_s.as_ref(),
                sa_s.as_ref(),
                nw_s.as_ref(),
                if with_z { Some(z_s.as_ref()) } else { None },
                state_s.as_ref(),
                num_v,
                num_k,
                head_dim,
                eps,
                &out_shape,
            )
            .expect("kda batched launch");
        handle.synchronize().expect("kda batched sync");

        let mut expected_state = state0.clone();
        let expected_out = kda_batched_oracle(
            &conv,
            &alpha,
            &beta,
            &dt_bias,
            &ssm_a,
            &norm_w,
            if with_z { Some(&z) } else { None },
            &mut expected_state,
            num_v,
            num_k,
            head_dim,
            eps,
        );

        assert_close("kda_batched out", &read(out_s.as_ref()), &expected_out, 1e-5);
        assert_close(
            "kda_batched state",
            &read(state_s.as_ref()),
            &expected_state,
            1e-5,
        );
    }

    #[test]
    fn test_cuda_kda_gated_delta_rule_batched_parity() {
        run_kda_batched_case(true);
        run_kda_batched_case(false);
    }

    // ─── Mamba selective scan ────────────────────────────────────────

    /// Single decode step: h[n][s] = a[n][s]*h[n][s] + dt[n]*x[n]*b[n][s],
    /// y[n] = c[n]*sum_s h[n][s] + dt[n]*x[n] (the trait passes `d` as both
    /// the dt bias and the D bypass). State is updated in place.
    #[allow(clippy::too_many_arguments)]
    fn selective_scan_oracle(
        x: &[f32],
        a: &[f32],
        b: &[f32],
        c: &[f32],
        d: &[f32],
        state: &mut [f32],
        batch: usize,
        d_state: usize,
        d_inner: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; batch * d_inner];
        for bi in 0..batch {
            for n in 0..d_inner {
                let row = bi * d_inner + n;
                let h_row = &mut state[row * d_state..(row + 1) * d_state];
                let mut y = 0.0f32;
                for s in 0..d_state {
                    let h_new = a[n * d_state + s] * h_row[s]
                        + d[n] * x[bi * d_inner + n] * b[n * d_state + s];
                    h_row[s] = h_new;
                    y += c[n] * h_new;
                }
                out[bi * d_inner + n] = y + d[n] * x[bi * d_inner + n];
            }
        }
        out
    }

    fn run_selective_scan_case(batch: usize, d_state: usize, d_inner: usize, seed: u64) {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let n = batch * d_inner;
        let x = pseudo_random(seed, n);
        // a is used as given: a pre-computed decay factor.
        let a: Vec<f32> = pseudo_random(seed + 1, d_inner * d_state)
            .iter()
            .map(|v| 0.5 + 0.4 * v)
            .collect();
        let b = pseudo_random(seed + 2, d_inner * d_state);
        let c = pseudo_random(seed + 3, d_inner);
        let d = pseudo_random(seed + 4, d_inner);
        let state0 = pseudo_random(seed + 5, n * d_state);

        let x_s = upload(&dev, &x, &[batch, d_inner]);
        let a_s = upload(&dev, &a, &[d_inner, d_state]);
        let b_s = upload(&dev, &b, &[d_inner, d_state]);
        let c_s = upload(&dev, &c, &[d_inner]);
        let d_s = upload(&dev, &d, &[d_inner]);
        let state_s = upload(&dev, &state0, &[batch, d_inner, d_state]);
        let out_shape = Shape::new(vec![batch, d_inner]);

        let (out_s, handle) = dev
            .selective_scan(
                x_s.as_ref(),
                a_s.as_ref(),
                b_s.as_ref(),
                c_s.as_ref(),
                d_s.as_ref(),
                state_s.as_ref(),
                batch,
                d_state,
                d_inner,
                1,
                &out_shape,
            )
            .expect("selective_scan launch");
        handle.synchronize().expect("selective_scan sync");

        let mut expected_state = state0.clone();
        let expected = selective_scan_oracle(
            &x,
            &a,
            &b,
            &c,
            &d,
            &mut expected_state,
            batch,
            d_state,
            d_inner,
        );
        assert_close(
            &format!("selective_scan[b={batch},ns={d_state},di={d_inner}] out"),
            &read(out_s.as_ref()),
            &expected,
            1e-5,
        );
        assert_close(
            &format!("selective_scan[b={batch},ns={d_state},di={d_inner}] state"),
            &read(state_s.as_ref()),
            &expected_state,
            1e-5,
        );
    }

    #[test]
    fn test_cuda_selective_scan_parity() {
        // Small d_state: the LDS tile fits in the 48 KB static cap.
        run_selective_scan_case(2, 8, 5, 100);
        // d_state * 256 threads * 4 B = 64 KB: exercises the
        // cuFuncSetAttribute opt-in for dynamic shared memory (CP-0.2).
        run_selective_scan_case(1, 64, 3, 200);
    }

    /// Headed decode step: per-head decay/dt, shared B/C, per-head bypass.
    #[allow(clippy::too_many_arguments)]
    fn selective_scan_headed_oracle(
        x: &[f32],
        dt: &[f32],
        a: &[f32],
        b: &[f32],
        c: &[f32],
        d: &[f32],
        state: &mut [f32],
        n_heads: usize,
        d_state: usize,
        head_dim_ssm: usize,
    ) -> Vec<f32> {
        let d_inner = n_heads * head_dim_ssm;
        let mut out = vec![0.0f32; d_inner];
        for n in 0..d_inner {
            let h = n / head_dim_ssm;
            let dt_h = dt[h];
            let decay = (dt_h * a[h]).exp();
            let row = &mut state[n * d_state..(n + 1) * d_state];
            let mut y = 0.0f32;
            for s in 0..d_state {
                let h_new = decay * row[s] + b[s] * x[n] * dt_h;
                row[s] = h_new;
                y += c[s] * h_new;
            }
            out[n] = y + d[h] * x[n] * dt_h;
        }
        out
    }

    fn run_selective_scan_headed_case(
        n_heads: usize,
        d_state: usize,
        head_dim_ssm: usize,
        seed: u64,
    ) {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let d_inner = n_heads * head_dim_ssm;
        let x = pseudo_random(seed, d_inner);
        let dt = pseudo_random(seed + 1, n_heads);
        let a: Vec<f32> = pseudo_random(seed + 2, n_heads)
            .iter()
            .map(|v| -0.5 - v.abs())
            .collect();
        let b = pseudo_random(seed + 3, d_state);
        let c = pseudo_random(seed + 4, d_state);
        let d = pseudo_random(seed + 5, n_heads);
        let state0 = pseudo_random(seed + 6, d_inner * d_state);

        let x_s = upload(&dev, &x, &[d_inner]);
        let dt_s = upload(&dev, &dt, &[n_heads]);
        let a_s = upload(&dev, &a, &[n_heads]);
        let b_s = upload(&dev, &b, &[d_state]);
        let c_s = upload(&dev, &c, &[d_state]);
        let d_s = upload(&dev, &d, &[n_heads]);
        let state_s = upload(&dev, &state0, &[d_inner, d_state]);
        let out_shape = Shape::new(vec![d_inner]);

        let (out_s, handle) = dev
            .selective_scan_headed(
                x_s.as_ref(),
                dt_s.as_ref(),
                a_s.as_ref(),
                b_s.as_ref(),
                c_s.as_ref(),
                d_s.as_ref(),
                state_s.as_ref(),
                n_heads,
                d_state,
                head_dim_ssm,
                &out_shape,
            )
            .expect("selective_scan_headed launch");
        handle.synchronize().expect("selective_scan_headed sync");

        let mut expected_state = state0.clone();
        let expected = selective_scan_headed_oracle(
            &x,
            &dt,
            &a,
            &b,
            &c,
            &d,
            &mut expected_state,
            n_heads,
            d_state,
            head_dim_ssm,
        );
        assert_close(
            &format!("selective_scan_headed[nh={n_heads},ns={d_state},hd={head_dim_ssm}] out"),
            &read(out_s.as_ref()),
            &expected,
            1e-5,
        );
        assert_close(
            &format!("selective_scan_headed[nh={n_heads},ns={d_state},hd={head_dim_ssm}] state"),
            &read(state_s.as_ref()),
            &expected_state,
            1e-5,
        );
    }

    #[test]
    fn test_cuda_selective_scan_headed_parity() {
        run_selective_scan_headed_case(2, 8, 4, 300);
        // d_state * 256 threads * 4 B = 64 KB of dynamic LDS.
        run_selective_scan_headed_case(2, 64, 2, 400);
    }

    // ─── Selective scan backward ─────────────────────────────────────

    /// The scalar adjoint whose gradient the backward kernel returns:
    /// f(x, h) = sum_n dy[n] * (D[n]*x[n] + x[n]*sum_s b[n,s] + sum_s a[n,s]*h[n,s]).
    /// The trait carries no C or dt, so this is the exact contract the CPU and
    /// ROCm kernels implement; finite differences below check the kernel
    /// against it rather than against a hand-derived formula.
    fn backward_scalar_fn(
        x: &[f64],
        h: &[f64],
        a: &[f64],
        b: &[f64],
        d: &[f64],
        dy: &[f64],
        d_inner: usize,
        d_state: usize,
    ) -> f64 {
        let mut f = 0.0f64;
        for n in 0..d_inner {
            let mut h_term = 0.0f64;
            for s in 0..d_state {
                h_term += a[n * d_state + s] * h[n * d_state + s];
            }
            let b_sum: f64 = (0..d_state).map(|s| b[n * d_state + s]).sum();
            f += dy[n] * (d[n] * x[n] + x[n] * b_sum + h_term);
        }
        f
    }

    #[test]
    fn test_cuda_selective_scan_backward_gradcheck() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        // batch_index is 0, so the kernel works on one [d_inner, d_state] row set.
        let (d_inner, d_state) = (4usize, 3usize);
        let x = pseudo_random(500, d_inner);
        let a_log = pseudo_random(501, d_inner * d_state);
        let b = pseudo_random(502, d_inner * d_state);
        let d = pseudo_random(503, d_inner);
        let dy = pseudo_random(504, d_inner);
        let h_prev = pseudo_random(505, d_inner * d_state);

        let a_s = upload(&dev, &a_log, &[d_inner, d_state]);
        let b_s = upload(&dev, &b, &[d_inner, d_state]);
        let d_s = upload(&dev, &d, &[d_inner]);
        let dy_s = upload(&dev, &dy, &[1, d_inner]);
        let x_s = upload(&dev, &x, &[1, d_inner]);
        let dx_shape = Shape::new(vec![1, d_inner]);
        let dh_shape = Shape::new(vec![1, d_inner, d_state]);

        let (dx_s, dh_s, handle) = dev
            .selective_scan_backward(
                a_s.as_ref(),
                b_s.as_ref(),
                d_s.as_ref(),
                dy_s.as_ref(),
                x_s.as_ref(),
                0,
                d_inner as i32,
                d_state as i32,
                &dx_shape,
                &dh_shape,
            )
            .expect("selective_scan_backward launch");
        handle.synchronize().expect("selective_scan_backward sync");

        // Central differences on the f64 image of the f32 inputs.
        let (x64, a64, b64, d64, dy64, h64): (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) = (
            x.iter().map(|&v| v as f64).collect(),
            a_log.iter().map(|&v| v as f64).collect(),
            b.iter().map(|&v| v as f64).collect(),
            d.iter().map(|&v| v as f64).collect(),
            dy.iter().map(|&v| v as f64).collect(),
            h_prev.iter().map(|&v| v as f64).collect(),
        );
        let step = 1e-3f64;
        let mut num_dx = vec![0.0f64; d_inner];
        for n in 0..d_inner {
            let mut xp = x64.clone();
            let mut xm = x64.clone();
            xp[n] += step;
            xm[n] -= step;
            num_dx[n] = (backward_scalar_fn(&xp, &h64, &a64, &b64, &d64, &dy64, d_inner, d_state)
                - backward_scalar_fn(&xm, &h64, &a64, &b64, &d64, &dy64, d_inner, d_state))
                / (2.0 * step);
        }
        let mut num_dh = vec![0.0f64; d_inner * d_state];
        for i in 0..d_inner * d_state {
            let mut hp = h64.clone();
            let mut hm = h64.clone();
            hp[i] += step;
            hm[i] -= step;
            num_dh[i] = (backward_scalar_fn(&x64, &hp, &a64, &b64, &d64, &dy64, d_inner, d_state)
                - backward_scalar_fn(&x64, &hm, &a64, &b64, &d64, &dy64, d_inner, d_state))
                / (2.0 * step);
        }

        let dx = read(dx_s.as_ref());
        let dh = read(dh_s.as_ref());
        for n in 0..d_inner {
            assert!(
                (dx[n] as f64 - num_dx[n]).abs() < 5e-3,
                "dx[{n}]: kernel {} vs numeric {}",
                dx[n],
                num_dx[n]
            );
        }
        for i in 0..d_inner * d_state {
            assert!(
                (dh[i] as f64 - num_dh[i]).abs() < 5e-3,
                "dh_prev[{i}]: kernel {} vs numeric {}",
                dh[i],
                num_dh[i]
            );
        }
    }

    // ─── RWKV time-mix / channel-mix ─────────────────────────────────

    /// out[(b,t,d)] = state_t * sigmoid(g), state_t = w[d]*state_{t-1} + k*v.
    fn rwkv_time_mix_oracle(
        w: &[f32],
        k: &[f32],
        v: &[f32],
        g: &[f32],
        batch: usize,
        dim: usize,
        seq_len: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; batch * seq_len * dim];
        for b in 0..batch {
            for d in 0..dim {
                let mut state = 0.0f32;
                for t in 0..seq_len {
                    let idx = (b * seq_len + t) * dim + d;
                    state = w[d] * state + k[idx] * v[idx];
                    out[idx] = state * (1.0 / (1.0 + (-g[idx]).exp()));
                }
            }
        }
        out
    }

    #[test]
    fn test_cuda_rwkv_time_mix_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (batch, dim, seq_len) = (2usize, 4usize, 5usize);
        let n = batch * dim * seq_len;
        let x = pseudo_random(600, n);
        let w: Vec<f32> = pseudo_random(601, dim).iter().map(|v| 0.9 + 0.05 * v).collect();
        let k = pseudo_random(602, n);
        let v = pseudo_random(603, n);
        let g = pseudo_random(604, n);

        let x_s = upload(&dev, &x, &[batch, seq_len, dim]);
        let w_s = upload(&dev, &w, &[dim]);
        let k_s = upload(&dev, &k, &[batch, seq_len, dim]);
        let v_s = upload(&dev, &v, &[batch, seq_len, dim]);
        let g_s = upload(&dev, &g, &[batch, seq_len, dim]);
        let out_shape = Shape::new(vec![batch, seq_len, dim]);

        let (out_s, handle) = dev
            .rwkv_time_mix(
                x_s.as_ref(),
                w_s.as_ref(),
                k_s.as_ref(),
                v_s.as_ref(),
                g_s.as_ref(),
                batch,
                dim,
                seq_len,
                &out_shape,
            )
            .expect("rwkv_time_mix launch");
        handle.synchronize().expect("rwkv_time_mix sync");

        let expected = rwkv_time_mix_oracle(&w, &k, &v, &g, batch, dim, seq_len);
        assert_close("rwkv_time_mix", &read(out_s.as_ref()), &expected, 1e-6);
    }

    /// out[i] = sigmoid(r[i]) * relu(k[i])^2 * v[i].
    fn rwkv_channel_mix_oracle(
        _x: &[f32],
        k: &[f32],
        r: &[f32],
        v: &[f32],
    ) -> Vec<f32> {
        (0..k.len())
            .map(|i| {
                let sig_r = 1.0 / (1.0 + (-r[i]).exp());
                let relu_k = k[i].max(0.0);
                sig_r * relu_k * relu_k * v[i]
            })
            .collect()
    }

    #[test]
    fn test_cuda_rwkv_channel_mix_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (batch, dim) = (2usize, 4usize);
        let n = batch * dim;
        let x = pseudo_random(700, n);
        // Positive keys so relu(k) is non-trivial (pseudo_random is [-1, 0)).
        let k: Vec<f32> = pseudo_random(701, n).iter().map(|v| -v).collect();
        let r = pseudo_random(702, n);
        let v = pseudo_random(703, n);

        let x_s = upload(&dev, &x, &[batch, dim]);
        let k_s = upload(&dev, &k, &[batch, dim]);
        let r_s = upload(&dev, &r, &[batch, dim]);
        let v_s = upload(&dev, &v, &[batch, dim]);
        let out_shape = Shape::new(vec![batch, dim]);

        let (out_s, handle) = dev
            .rwkv_channel_mix(
                x_s.as_ref(),
                k_s.as_ref(),
                r_s.as_ref(),
                v_s.as_ref(),
                batch,
                dim,
                &out_shape,
            )
            .expect("rwkv_channel_mix launch");
        handle.synchronize().expect("rwkv_channel_mix sync");

        let expected = rwkv_channel_mix_oracle(&x, &k, &r, &v);
        assert_close("rwkv_channel_mix", &read(out_s.as_ref()), &expected, 1e-6);
    }

    // ─── Delta rule decode ───────────────────────────────────────────

    /// Per head: Sk[i] = sum_j S[i,j]*k[j]; delta[i] = beta*(v[i]-Sk[i]);
    /// S[i,j] += delta[i]*k[j]; o[i] = sum_j q[j]*S[i,j].
    /// S is [num_heads, d_v, d_k] and is updated in place.
    fn delta_rule_decode_oracle(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        beta: f32,
        state: &mut [f32],
        d_k: usize,
        d_v: usize,
        num_heads: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; num_heads * d_v];
        for head in 0..num_heads {
            let state_base = head * d_k * d_v;
            let qk_base = head * d_k;
            let v_base = head * d_v;
            for i in 0..d_v {
                let row = &mut state[state_base + i * d_k..state_base + (i + 1) * d_k];
                let sk: f32 = row
                    .iter()
                    .zip(k[qk_base..qk_base + d_k].iter())
                    .map(|(s, kk)| s * kk)
                    .sum();
                let delta_v = beta * (v[v_base + i] - sk);
                for j in 0..d_k {
                    row[j] += delta_v * k[qk_base + j];
                }
                let acc: f32 = row
                    .iter()
                    .zip(q[qk_base..qk_base + d_k].iter())
                    .map(|(s, qq)| s * qq)
                    .sum();
                out[v_base + i] = acc;
            }
        }
        out
    }

    #[test]
    fn test_cuda_delta_rule_decode_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (num_heads, d_k, d_v) = (2usize, 4usize, 3usize);
        let beta = 0.6f32;
        let q = pseudo_random(800, num_heads * d_k);
        let k = pseudo_random(801, num_heads * d_k);
        let v = pseudo_random(802, num_heads * d_v);
        let state0 = pseudo_random(803, num_heads * d_k * d_v);

        let q_s = upload(&dev, &q, &[num_heads * d_k]);
        let k_s = upload(&dev, &k, &[num_heads * d_k]);
        let v_s = upload(&dev, &v, &[num_heads * d_v]);
        let state_s = upload(&dev, &state0, &[num_heads, d_v, d_k]);
        let out_shape = Shape::new(vec![num_heads * d_v]);

        let (out_s, handle) = dev
            .delta_rule_decode(
                q_s.as_ref(),
                k_s.as_ref(),
                v_s.as_ref(),
                beta,
                state_s.as_ref(),
                d_k,
                d_v,
                num_heads,
                &out_shape,
            )
            .expect("delta_rule_decode launch");
        handle.synchronize().expect("delta_rule_decode sync");

        let mut expected_state = state0.clone();
        let expected =
            delta_rule_decode_oracle(&q, &k, &v, beta, &mut expected_state, d_k, d_v, num_heads);
        assert_close("delta_rule_decode out", &read(out_s.as_ref()), &expected, 1e-6);
        assert_close(
            "delta_rule_decode state",
            &read(state_s.as_ref()),
            &expected_state,
            1e-6,
        );
    }

    // ─── RWKV WKV recurrence ────────────────────────────────────────

    /// Per channel: ww = tf+k; p = max(pp,k); e1 = exp(pp-p); e2 = exp(ww-p);
    /// num = e1*aa + e2*v; den = e1*bb + e2; out = sigmoid(r)*num/den;
    /// aa, bb, pp = num, den, p+td.
    fn rwkv_wkv_oracle(
        k: &[f32],
        v: &[f32],
        r: &[f32],
        time_first: &[f32],
        time_decay: &[f32],
        aa: &mut [f32],
        bb: &mut [f32],
        pp: &mut [f32],
        dim: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; dim];
        for i in 0..dim {
            let ww = time_first[i] + k[i];
            let p = pp[i].max(k[i]);
            let e1 = (pp[i] - p).exp();
            let e2 = (ww - p).exp();
            let num = e1 * aa[i] + e2 * v[i];
            let den = e1 * bb[i] + e2;
            let sig_r = 1.0 / (1.0 + (-r[i]).exp());
            out[i] = sig_r * if den != 0.0 { num / den } else { 0.0 };
            aa[i] = num;
            bb[i] = den;
            pp[i] = p + time_decay[i];
        }
        out
    }

    #[test]
    fn test_cuda_rwkv_wkv_recurrence_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let dim = 6usize;
        let k = pseudo_random(900, dim);
        let v = pseudo_random(901, dim);
        let r = pseudo_random(902, dim);
        let time_first = pseudo_random(903, dim);
        let time_decay: Vec<f32> = pseudo_random(904, dim).iter().map(|x| x - 1.5).collect();
        let aa0 = pseudo_random(905, dim);
        let bb0: Vec<f32> = pseudo_random(906, dim).iter().map(|x| x + 1.5).collect();
        let pp0: Vec<f32> = pseudo_random(907, dim).iter().map(|x| x - 1.0).collect();

        let k_s = upload(&dev, &k, &[dim]);
        let v_s = upload(&dev, &v, &[dim]);
        let r_s = upload(&dev, &r, &[dim]);
        let tf_s = upload(&dev, &time_first, &[dim]);
        let td_s = upload(&dev, &time_decay, &[dim]);
        let aa_s = upload(&dev, &aa0, &[dim]);
        let bb_s = upload(&dev, &bb0, &[dim]);
        let pp_s = upload(&dev, &pp0, &[dim]);
        let out_shape = Shape::new(vec![dim]);

        let (out_s, handle) = dev
            .rwkv_wkv_recurrence(
                k_s.as_ref(),
                v_s.as_ref(),
                r_s.as_ref(),
                tf_s.as_ref(),
                td_s.as_ref(),
                aa_s.as_ref(),
                bb_s.as_ref(),
                pp_s.as_ref(),
                dim,
                &out_shape,
            )
            .expect("rwkv_wkv_recurrence launch");
        handle.synchronize().expect("rwkv_wkv sync");

        let (mut aa, mut bb, mut pp) = (aa0.clone(), bb0.clone(), pp0.clone());
        let expected = rwkv_wkv_oracle(&k, &v, &r, &time_first, &time_decay, &mut aa, &mut bb, &mut pp, dim);
        assert_close("rwkv_wkv out", &read(out_s.as_ref()), &expected, 1e-6);
        assert_close("rwkv_wkv state_aa", &read(aa_s.as_ref()), &aa, 1e-6);
        assert_close("rwkv_wkv state_bb", &read(bb_s.as_ref()), &bb, 1e-6);
        assert_close("rwkv_wkv state_pp", &read(pp_s.as_ref()), &pp, 1e-6);
    }

    // ─── RWKV channel-mix full ──────────────────────────────────────

    /// k_mix = mk*x + (1-mk)*xx; r_mix = mr*x + (1-mr)*xx;
    /// out = sigmoid(r_mix) * relu(k_mix); xx = x.
    fn rwkv_channel_mix_full_oracle(
        x: &[f32],
        mix_k: &[f32],
        mix_r: &[f32],
        ffn_xx: &mut [f32],
        dim: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; dim];
        for i in 0..dim {
            let k_mix = mix_k[i] * x[i] + (1.0 - mix_k[i]) * ffn_xx[i];
            let r_mix = mix_r[i] * x[i] + (1.0 - mix_r[i]) * ffn_xx[i];
            let sig_r = 1.0 / (1.0 + (-r_mix).exp());
            out[i] = sig_r * k_mix.max(0.0);
            ffn_xx[i] = x[i];
        }
        out
    }

    #[test]
    fn test_cuda_rwkv_channel_mix_full_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let dim = 6usize;
        let x = pseudo_random(1000, dim);
        let mix_k = pseudo_random(1001, dim);
        let mix_r = pseudo_random(1002, dim);
        let xx0 = pseudo_random(1003, dim);

        let x_s = upload(&dev, &x, &[dim]);
        let mk_s = upload(&dev, &mix_k, &[dim]);
        let mr_s = upload(&dev, &mix_r, &[dim]);
        let xx_s = upload(&dev, &xx0, &[dim]);
        let out_shape = Shape::new(vec![dim]);

        let (out_s, handle) = dev
            .rwkv_channel_mix_full(
                x_s.as_ref(),
                mk_s.as_ref(),
                mr_s.as_ref(),
                xx_s.as_ref(),
                dim,
                &out_shape,
            )
            .expect("rwkv_channel_mix_full launch");
        handle.synchronize().expect("rwkv_cm_full sync");

        let mut expected_xx = xx0.clone();
        let expected = rwkv_channel_mix_full_oracle(&x, &mix_k, &mix_r, &mut expected_xx, dim);
        assert_close("rwkv_channel_mix_full out", &read(out_s.as_ref()), &expected, 1e-6);
        assert_close(
            "rwkv_channel_mix_full ffn_xx",
            &read(xx_s.as_ref()),
            &expected_xx,
            1e-6,
        );
    }

    // ─── KDA prefill scan ───────────────────────────────────────────

    /// A prefill scan must equal the decode-step loop run token by token on
    /// the same state, which is the plan's CP-4.5 acceptance criterion. The
    /// two paths share the delta-rule row update but reduce the L2/RMS norms
    /// differently (serial per thread vs block tree), so the comparison is a
    /// tolerance, not bit equality.
    #[test]
    fn test_cuda_kda_gated_delta_rule_scan_matches_decode_loop() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (seq_len, num_v, num_k, head_dim, eps) = (4usize, 2usize, 2usize, 8usize, 1e-5f32);
        let key_dim = num_k * head_dim;
        let value_dim = num_v * head_dim;
        let conv_dim = 2 * key_dim + value_dim;

        let conv = pseudo_random(1100, seq_len * conv_dim);
        let alpha = pseudo_random(1101, seq_len * num_v);
        let beta = pseudo_random(1102, seq_len * num_v);
        let dt_bias = pseudo_random(1103, num_v);
        let ssm_a: Vec<f32> = pseudo_random(1104, num_v).iter().map(|x| -x.abs() - 0.5).collect();
        let norm_w = pseudo_random(1105, head_dim);
        let z = pseudo_random(1106, seq_len * value_dim);
        let state0 = pseudo_random(1107, num_v * head_dim * head_dim)
            .iter()
            .map(|x| x * 0.1)
            .collect::<Vec<f32>>();

        // Reference: the decode-step loop, each launch on its own token slice.
        let db_s_loop = upload(&dev, &dt_bias, &[num_v]);
        let sa_s_loop = upload(&dev, &ssm_a, &[num_v]);
        let nw_s_loop = upload(&dev, &norm_w, &[head_dim]);
        let head_shape = Shape::new(vec![num_v, head_dim]);
        let loop_state = upload(&dev, &state0, &[num_v, head_dim, head_dim]);
        let mut loop_out = Vec::with_capacity(seq_len * value_dim);
        for t in 0..seq_len {
            let conv_t = upload(&dev, &conv[t * conv_dim..(t + 1) * conv_dim], &[conv_dim]);
            let alpha_t = upload(&dev, &alpha[t * num_v..(t + 1) * num_v], &[num_v]);
            let beta_t = upload(&dev, &beta[t * num_v..(t + 1) * num_v], &[num_v]);
            let z_t = upload(&dev, &z[t * value_dim..(t + 1) * value_dim], &[value_dim]);
            let (out_t, handle) = dev
                .kda_gated_delta_rule_batched(
                    conv_t.as_ref(),
                    alpha_t.as_ref(),
                    beta_t.as_ref(),
                    db_s_loop.as_ref(),
                    sa_s_loop.as_ref(),
                    nw_s_loop.as_ref(),
                    Some(z_t.as_ref()),
                    loop_state.as_ref(),
                    num_v,
                    num_k,
                    head_dim,
                    eps,
                    &head_shape,
                )
                .expect("decode step launch");
            handle.synchronize().expect("decode step sync");
            loop_out.extend_from_slice(&read(out_t.as_ref()));
        }

        // Scan: one launch for the whole sequence.
        let conv_s = upload(&dev, &conv, &[seq_len, conv_dim]);
        let alpha_s = upload(&dev, &alpha, &[seq_len, num_v]);
        let beta_s = upload(&dev, &beta, &[seq_len, num_v]);
        let db_s = upload(&dev, &dt_bias, &[num_v]);
        let sa_s = upload(&dev, &ssm_a, &[num_v]);
        let nw_s = upload(&dev, &norm_w, &[head_dim]);
        let z_s = upload(&dev, &z, &[seq_len, value_dim]);
        let scan_state = upload(&dev, &state0, &[num_v, head_dim, head_dim]);
        let out_shape = Shape::new(vec![seq_len, value_dim]);

        let (out_s, handle) = dev
            .kda_gated_delta_rule_scan(
                conv_s.as_ref(),
                alpha_s.as_ref(),
                beta_s.as_ref(),
                db_s.as_ref(),
                sa_s.as_ref(),
                nw_s.as_ref(),
                Some(z_s.as_ref()),
                scan_state.as_ref(),
                seq_len,
                num_v,
                num_k,
                head_dim,
                eps,
                &out_shape,
            )
            .expect("kda scan launch");
        handle.synchronize().expect("kda scan sync");

        assert_close("kda_scan out vs decode loop", &read(out_s.as_ref()), &loop_out, 1e-4);
        assert_close(
            "kda_scan state vs decode loop",
            &read(scan_state.as_ref()),
            &read(loop_state.as_ref()),
            1e-4,
        );
    }
}
