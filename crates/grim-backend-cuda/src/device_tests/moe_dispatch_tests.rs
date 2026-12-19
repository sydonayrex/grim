use super::common::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::storage::CudaStorage;
    use grim_tensor::dtype::DType;
    use grim_tensor::{CoreTensorOps, Shape};

    #[test]
    fn test_cuda_moe_fused_dispatch_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };

        let hidden: usize = 4;
        let inter: usize = 3;
        let num_experts: usize = 2;
        let batch: usize = 2;
        let rsf: f32 = 0.5;

        // activations [batch, hidden]
        let x_data: Vec<f32> = (0..batch * hidden).map(|i| i as f32 * 0.1).collect();
        let x = dev
            .from_cpu(&x_data, &Shape::new(vec![batch, hidden]), DType::F32)
            .unwrap();

        // per-expert gate/up [inter, hidden], down [hidden, inter]
        let mk = |e: usize, sign: f32| -> Vec<f32> {
            let mut v = vec![0.0f32; inter * hidden];
            for i in 0..inter {
                for h in 0..hidden {
                    v[i * hidden + h] =
                        sign * (1.0 + (i as f32) * 0.1 + (h as f32) * 0.01 + e as f32);
                }
            }
            v
        };
        let gate_flat: Vec<f32> = (0..num_experts).flat_map(|e| mk(e, 1.0)).collect();
        let up_flat: Vec<f32> = (0..num_experts).flat_map(|e| mk(e, 1.0)).collect();
        let down_flat: Vec<f32> = (0..num_experts)
            .flat_map(|e| {
                let mut v = vec![0.0f32; hidden * inter];
                for h in 0..hidden {
                    for i in 0..inter {
                        v[h * inter + i] = 1.0 + (h as f32) * 0.05 + (i as f32) * 0.02 + e as f32;
                    }
                }
                v
            })
            .collect();

        // top-1 routing: token0 -> expert0, token1 -> expert1
        let rtok = [0u32, 1u32];
        let rexp = [0u32, 1u32];
        let rw = [1.0f32, 1.0f32];
        let num_pairs = rtok.len();

        let gate_buf = dev
            .from_cpu(
                &gate_flat,
                &Shape::new(vec![num_experts * inter * hidden]),
                DType::F32,
            )
            .unwrap();
        let up_buf = dev
            .from_cpu(
                &up_flat,
                &Shape::new(vec![num_experts * inter * hidden]),
                DType::F32,
            )
            .unwrap();
        let down_buf = dev
            .from_cpu(
                &down_flat,
                &Shape::new(vec![num_experts * hidden * inter]),
                DType::F32,
            )
            .unwrap();
        let rtok_bytes: Vec<u8> = rtok.iter().flat_map(|v| v.to_le_bytes()).collect();
        let rexp_bytes: Vec<u8> = rexp.iter().flat_map(|v| v.to_le_bytes()).collect();
        let rw_bytes: Vec<u8> = rw.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tok_buf = Box::new(
            CudaStorage::copy_from_host_raw_bytes(
                &rtok_bytes,
                &Shape::new(vec![num_pairs]),
                DType::F32,
                0,
            )
            .unwrap(),
        );
        let exp_buf = Box::new(
            CudaStorage::copy_from_host_raw_bytes(
                &rexp_bytes,
                &Shape::new(vec![num_pairs]),
                DType::F32,
                0,
            )
            .unwrap(),
        );
        let w_buf = Box::new(
            CudaStorage::copy_from_host_raw_bytes(
                &rw_bytes,
                &Shape::new(vec![num_pairs]),
                DType::F32,
                0,
            )
            .unwrap(),
        );

        let out_shape = Shape::new(vec![batch, hidden]);
        let (out, _h) = dev
            .moe_fused_dispatch(
                &*x,
                &*gate_buf,
                &*up_buf,
                &*down_buf,
                &*tok_buf,
                &*exp_buf,
                &*w_buf,
                &out_shape,
                hidden as u32,
                inter as u32,
                num_experts as u32,
                batch as u32,
                rsf,
            )
            .unwrap();
        let res = out.to_cpu_vec_f32().unwrap();

        // CPU reference
        let silu = |a: f32| a / (1.0 + (-a).exp());
        let dot = |w: &[f32], xx: &[f32]| -> f32 { (0..w.len()).map(|i| w[i] * xx[i]).sum() };
        for t in 0..batch {
            let e = rexp[t] as usize;
            let xt = &x_data[t * hidden..(t + 1) * hidden];
            let gw = &gate_flat[e * inter * hidden..(e + 1) * inter * hidden];
            let uw = &up_flat[e * inter * hidden..(e + 1) * inter * hidden];
            let dw = &down_flat[e * hidden * inter..(e + 1) * hidden * inter];
            let mut routed = vec![0.0f32; hidden];
            for h in 0..hidden {
                let mut acc = 0.0f32;
                for i in 0..inter {
                    let g = dot(&gw[i * hidden..i * hidden + hidden], xt);
                    let u = dot(&uw[i * hidden..i * hidden + hidden], xt);
                    acc += dw[h * inter + i] * (silu(g) * u);
                }
                routed[h] = rsf * acc;
            }
            for h in 0..hidden {
                let got = res[t * hidden + h];
                let tol = routed[h].abs().max(1.0) * 1e-3 + 1e-3;
                assert!(
                    (got - routed[h]).abs() < tol,
                    "moe tok{} dim{}: gpu {} vs ref {} (tol {})",
                    t,
                    h,
                    got,
                    routed[h],
                    tol
                );
            }
        }
    }

    /// Deterministic fixture for the fused MoE dispatch: router pairs plus the
    /// activation/expert tensors they index, with a host reference that mirrors
    /// the kernel's validated-pair accumulation.
    struct MoeCase {
        hidden: usize,
        inter: usize,
        num_experts: usize,
        batch: usize,
        rtok: Vec<u32>,
        rexp: Vec<u32>,
        rw: Vec<f32>,
        rsf: f32,
        x: Vec<f32>,
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
    }

    impl MoeCase {
        #[allow(clippy::too_many_arguments)]
        fn new(
            hidden: usize,
            inter: usize,
            num_experts: usize,
            batch: usize,
            rtok: Vec<u32>,
            rexp: Vec<u32>,
            rw: Vec<f32>,
            rsf: f32,
        ) -> Self {
            let x: Vec<f32> = (0..batch * hidden)
                .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
                .collect();
            let gate: Vec<f32> = (0..num_experts * inter * hidden)
                .map(|i| (((i * 7) % 17) as f32 - 8.0) * 0.05)
                .collect();
            let up: Vec<f32> = (0..num_experts * inter * hidden)
                .map(|i| (((i * 5) % 13) as f32 - 6.0) * 0.05)
                .collect();
            let down: Vec<f32> = (0..num_experts * hidden * inter)
                .map(|i| (((i * 3) % 19) as f32 - 9.0) * 0.05)
                .collect();
            Self {
                hidden,
                inter,
                num_experts,
                batch,
                rtok,
                rexp,
                rw,
                rsf,
                x,
                gate,
                up,
                down,
            }
        }

        fn dispatch(&self, dev: &crate::device::cuda_device::CudaDevice) -> Vec<f32> {
            let x = dev
                .from_cpu(
                    &self.x,
                    &Shape::new(vec![self.batch, self.hidden]),
                    DType::F32,
                )
                .unwrap();
            let gate = dev
                .from_cpu(&self.gate, &Shape::new(vec![self.gate.len()]), DType::F32)
                .unwrap();
            let up = dev
                .from_cpu(&self.up, &Shape::new(vec![self.up.len()]), DType::F32)
                .unwrap();
            let down = dev
                .from_cpu(&self.down, &Shape::new(vec![self.down.len()]), DType::F32)
                .unwrap();
            let router = |bytes: Vec<u8>| {
                Box::new(
                    CudaStorage::copy_from_host_raw_bytes(
                        &bytes,
                        &Shape::new(vec![self.rtok.len()]),
                        DType::U32,
                        dev.ordinal(),
                    )
                    .unwrap(),
                )
            };
            let tok_bytes: Vec<u8> = self.rtok.iter().flat_map(|v| v.to_le_bytes()).collect();
            let exp_bytes: Vec<u8> = self.rexp.iter().flat_map(|v| v.to_le_bytes()).collect();
            let w_bytes: Vec<u8> = self.rw.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (tok, exp, wt) = (router(tok_bytes), router(exp_bytes), router(w_bytes));
            let (out, h) = dev
                .moe_fused_dispatch(
                    x.as_ref(),
                    gate.as_ref(),
                    up.as_ref(),
                    down.as_ref(),
                    &*tok,
                    &*exp,
                    &*wt,
                    &Shape::new(vec![self.batch, self.hidden]),
                    self.hidden as u32,
                    self.inter as u32,
                    self.num_experts as u32,
                    self.batch as u32,
                    self.rsf,
                )
                .unwrap();
            h.synchronize().unwrap();
            out.to_cpu_vec_f32().unwrap()
        }

        fn reference(&self) -> Vec<f32> {
            let silu = |a: f32| a / (1.0 + (-a).exp());
            let mut out = vec![0.0f32; self.batch * self.hidden];
            for p in 0..self.rtok.len() {
                let t = self.rtok[p] as usize;
                let e = self.rexp[p] as usize;
                if t >= self.batch || e >= self.num_experts {
                    continue;
                }
                let xt = &self.x[t * self.hidden..(t + 1) * self.hidden];
                let gw =
                    &self.gate[e * self.inter * self.hidden..(e + 1) * self.inter * self.hidden];
                let uw = &self.up[e * self.inter * self.hidden..(e + 1) * self.inter * self.hidden];
                let dw =
                    &self.down[e * self.hidden * self.inter..(e + 1) * self.hidden * self.inter];
                for h in 0..self.hidden {
                    let mut acc = 0.0f32;
                    for i in 0..self.inter {
                        let g: f32 = (0..self.hidden)
                            .map(|k| gw[i * self.hidden + k] * xt[k])
                            .sum();
                        let u: f32 = (0..self.hidden)
                            .map(|k| uw[i * self.hidden + k] * xt[k])
                            .sum();
                        acc += dw[h * self.inter + i] * (silu(g) * u);
                    }
                    out[t * self.hidden + h] += self.rsf * self.rw[p] * acc;
                }
            }
            out
        }

        fn assert_matches_reference(&self, got: &[f32]) {
            let want = self.reference();
            assert_eq!(got.len(), want.len());
            for (idx, (g, r)) in got.iter().zip(&want).enumerate() {
                let tol = r.abs().max(1.0) * 1e-3 + 1e-3;
                assert!(
                    (g - r).abs() < tol,
                    "moe idx {idx}: gpu {g} vs ref {r} (tol {tol})"
                );
            }
        }
    }

    /// Empty router buffers return a zeroed output without launching a
    /// zero-sized grid (a zero grid fails cuLaunchKernel, so `Ok` proves the
    /// early return fired).
    #[test]
    fn test_cuda_moe_fused_dispatch_empty_pairs_is_noop() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (batch, hidden) = (2usize, 4usize);
        let x = dev
            .from_cpu(&[0.1f32; 8], &Shape::new(vec![batch, hidden]), DType::F32)
            .unwrap();
        let one = dev
            .from_cpu(&[1.0f32], &Shape::new(vec![1]), DType::F32)
            .unwrap();
        // Zero-length router buffers: real allocations holding 0 elements.
        let empty = || {
            Box::new(
                CudaStorage::alloc_gpu_bytes(&Shape::new(vec![0]), DType::F32, 4, dev.ordinal())
                    .expect("alloc empty router buffer"),
            )
        };
        let (tok, exp, wt) = (empty(), empty(), empty());
        let (out, h) = dev
            .moe_fused_dispatch(
                x.as_ref(),
                one.as_ref(),
                one.as_ref(),
                one.as_ref(),
                &*tok,
                &*exp,
                &*wt,
                &Shape::new(vec![batch, hidden]),
                hidden as u32,
                4,
                2,
                batch as u32,
                1.0,
            )
            .expect("empty dispatch");
        h.synchronize().unwrap();
        assert!(h.is_ready());
        assert_eq!(
            out.to_cpu_vec_f32().unwrap(),
            vec![0.0f32; batch * hidden],
            "empty dispatch must leave the zeroed output untouched"
        );
    }

    /// An out-of-range expert id is skipped: that pair writes nothing, other
    /// pairs still compute, and nothing crashes.
    #[test]
    fn test_cuda_moe_fused_dispatch_skips_out_of_range_expert() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let case = MoeCase::new(
            8,
            4,
            2,
            2,
            vec![0, 1],
            vec![0, 7], // pair 1 routes to a nonexistent expert
            vec![1.0, 1.0],
            1.0,
        );
        let got = case.dispatch(&dev);
        case.assert_matches_reference(&got);
        assert!(
            got[8..16].iter().all(|v| *v == 0.0),
            "invalid pair wrote to its token row: {:?}",
            &got[8..16]
        );
    }

    /// Multi-threaded block path parity on larger fixtures: hidden=64 (two
    /// warps of work), inter=32, plus a ragged shape that is not a multiple of
    /// the 256-thread block or the warp size.
    #[test]
    fn test_cuda_moe_fused_dispatch_parallel_block_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        for (hidden, inter, num_experts, batch) in
            [(64usize, 32usize, 3usize, 3usize), (70, 33, 2, 2)]
        {
            // Duplicate tokens accumulate across pairs: token 0 gets pairs 0+2.
            let case = MoeCase::new(
                hidden,
                inter,
                num_experts,
                batch,
                vec![0, (batch - 1) as u32, 0, 1],
                vec![0, (num_experts - 1) as u32, 1, 1],
                vec![1.0, 0.5, 2.0, 1.5],
                0.5,
            );
            let got = case.dispatch(&dev);
            case.assert_matches_reference(&got);
        }
    }
}
