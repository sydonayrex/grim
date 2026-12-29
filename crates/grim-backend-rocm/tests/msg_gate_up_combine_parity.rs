//! GPU parity tests for Lever E: `grim_inkling2_msg_gate_up_combine` and
//! `grim_inkling2_l2_clip_pair`.

use grim_backend_rocm::RocmDevice;
use grim_tensor::{CoreTensorOps, DType, Shape};

#[test]
fn test_msg_gate_up_combine_parity() {
    let dev = RocmDevice::shared(0);
    let mut seed = 0xE1_E2_E3_E4u64;
    let mut rnd = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as u32) as f32 / (u32::MAX as f32) * 2.0 - 1.0
    };

    let dim = 2304usize;
    for &(seq, rank) in &[(1, 32), (3, 32), (4, 64)] {
        let h: Vec<f32> = (0..seq * dim).map(|_| rnd()).collect();
        let m: Vec<f32> = (0..seq * dim).map(|_| rnd()).collect();
        let g: Vec<f32> = (0..seq * rank).map(|_| rnd() * 0.5).collect();
        let fw: Vec<f32> = (0..dim * rank).map(|_| rnd() * 0.25).collect();
        let aw: Vec<f32> = (0..dim * rank).map(|_| rnd() * 0.25).collect();

        let h_d = dev.from_cpu(&h, &Shape::new(vec![seq, dim]), DType::F32).unwrap();
        let m_d = dev.from_cpu(&m, &Shape::new(vec![seq, dim]), DType::F32).unwrap();
        let g_d = dev.from_cpu(&g, &Shape::new(vec![seq, rank]), DType::F32).unwrap();
        let fw_d = dev.from_cpu(&fw, &Shape::new(vec![dim, rank]), DType::F32).unwrap();
        let aw_d = dev.from_cpu(&aw, &Shape::new(vec![dim, rank]), DType::F32).unwrap();

        // CPU reference (exact formula from `grim_inkling2_msg_gate_combine`)
        let mut ref_out = vec![0.0f32; seq * dim];
        for s in 0..seq {
            for d in 0..dim {
                let mut f = 0.0f32;
                let mut a = 0.0f32;
                for r in 0..rank {
                    let gr = g[s * rank + r];
                    f = gr.mul_add(fw[d * rank + r], f);
                    a = gr.mul_add(aw[d * rank + r], a);
                }
                let idx = s * dim + d;
                ref_out[idx] = (1.0 - f.tanh()) * h[idx] + a.tanh() * m[idx];
            }
        }

        let (got_d, _) = dev
            .inkling2_msg_gate_up_combine(h_d.as_ref(), m_d.as_ref(), g_d.as_ref(), fw_d.as_ref(), aw_d.as_ref(), seq, dim, rank)
            .unwrap();
        dev.synchronize();
        let got = got_d.to_cpu_vec_f32().unwrap();
        let max_abs = ref_out.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("[msg_gate_up_combine] seq={seq} rank={rank}: max_abs={max_abs:.3e}");
        assert!(max_abs <= 1e-5, "seq={seq} rank={rank}: max_abs={max_abs:.3e} > 1e-5");
    }
}

#[test]
fn test_l2_clip_pair_bitwise_parity() {
    let dev = RocmDevice::shared(0);
    let mut seed = 0xE5_E6_E7_E8u64;
    let mut rnd = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as u32) as f32 / (u32::MAX as f32) * 8.0 - 4.0
    };

    let seq = 4usize;
    let nq = 24usize;
    let q_dim = 128usize;
    let wr_dim = 64usize;

    let q: Vec<f32> = (0..seq * nq * q_dim).map(|_| rnd()).collect();
    let qs: Vec<f32> = (0..nq * q_dim).map(|_| 0.5 + rnd().abs() * 0.25).collect();
    let wr: Vec<f32> = (0..seq * nq * wr_dim).map(|_| rnd()).collect();
    let ws: Vec<f32> = (0..nq * wr_dim).map(|_| 0.5 + rnd().abs() * 0.25).collect();
    let ps: Vec<f32> = (0..seq).map(|i| 1.0 + i as f32 * 0.05).collect();

    let q_ref = dev.from_cpu(&q, &Shape::new(vec![seq, nq, q_dim]), DType::F32).unwrap();
    let q_fus = dev.from_cpu(&q, &Shape::new(vec![seq, nq, q_dim]), DType::F32).unwrap();
    let qs_d = dev.from_cpu(&qs, &Shape::new(vec![nq, q_dim]), DType::F32).unwrap();
    let wr_ref = dev.from_cpu(&wr, &Shape::new(vec![seq, nq, wr_dim]), DType::F32).unwrap();
    let wr_fus = dev.from_cpu(&wr, &Shape::new(vec![seq, nq, wr_dim]), DType::F32).unwrap();
    let ws_d = dev.from_cpu(&ws, &Shape::new(vec![nq, wr_dim]), DType::F32).unwrap();
    let ps_d = dev.from_cpu(&ps, &Shape::new(vec![seq]), DType::F32).unwrap();

    dev.inkling2_l2_clip_inplace(q_ref.as_ref(), Some(qs_d.as_ref()), Some(ps_d.as_ref()), 22.627_417, seq, nq, q_dim).unwrap();
    dev.inkling2_l2_clip_inplace(wr_ref.as_ref(), Some(ws_d.as_ref()), Some(ps_d.as_ref()), 8.0, seq, nq, wr_dim).unwrap();
    dev.inkling2_l2_clip_pair_inplace(
        q_fus.as_ref(), Some(qs_d.as_ref()), 22.627_417, q_dim,
        wr_fus.as_ref(), Some(ws_d.as_ref()), 8.0, wr_dim,
        Some(ps_d.as_ref()), seq, nq,
    ).unwrap();
    dev.synchronize();

    let q_max = q_ref.to_cpu_vec_f32().unwrap().iter().zip(q_fus.to_cpu_vec_f32().unwrap()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let wr_max = wr_ref.to_cpu_vec_f32().unwrap().iter().zip(wr_fus.to_cpu_vec_f32().unwrap()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("[l2_clip_pair] q_max={q_max:.3e} wr_max={wr_max:.3e}");
    assert_eq!(q_max, 0.0, "q mismatch");
    assert_eq!(wr_max, 0.0, "wr mismatch");
}
