//! GPU parity test for GhostRaven symmetric KV4 append + attention kernels.
//! Run with: `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test neutrino_kv4_parity -- --nocapture`

use grim_backend_rocm::kernels::ghost_raven::{
    launch_ghost_raven_attn_kv4_devlen_on_stream, launch_ghost_raven_kv4_append_devlen_on_stream,
};
use grim_backend_rocm::RocmDevice;
use grim_tensor::{CoreTensorOps, DType, MemoryOps, Shape};

fn cpu_kv4_quant_dequant(src: &[f32], n_kv_heads: usize, head_dim: usize, seq: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    let nblk = head_dim / 32;
    for t in 0..seq {
        for h in 0..n_kv_heads {
            for blk in 0..nblk {
                let off = (t * n_kv_heads + h) * head_dim + blk * 32;
                let mut amax = 0.0f32;
                for i in 0..32 {
                    amax = amax.max(src[off + i].abs());
                }
                let scale = if amax > 0.0 { amax / 7.0 } else { 0.0 };
                let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                for i in 0..32 {
                    let q = (src[off + i] * inv).round().clamp(-7.0, 7.0);
                    out[off + i] = q * scale;
                }
            }
        }
    }
    out
}

fn cpu_attn_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    kv_len: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; seq * n_q_heads * head_dim];
    let group = n_q_heads / n_kv_heads;
    for t in 0..seq {
        for hq in 0..n_q_heads {
            let hkv = hq / group;
            let q_off = (t * n_q_heads + hq) * head_dim;
            let max_pos = kv_len - seq + t + 1;
            let mut scores = vec![0.0f32; max_pos];
            let mut m = f32::NEG_INFINITY;
            for pos in 0..max_pos {
                let k_off = (pos * n_kv_heads + hkv) * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[q_off + d] * k[k_off + d];
                }
                let sc = dot * scale;
                scores[pos] = sc;
                if sc > m {
                    m = sc;
                }
            }
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - m).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            for pos in 0..max_pos {
                let p = scores[pos] * inv;
                let v_off = (pos * n_kv_heads + hkv) * head_dim;
                for d in 0..head_dim {
                    out[q_off + d] += p * v[v_off + d];
                }
            }
        }
    }
    out
}

#[test]
fn ghost_raven_kv4_append_and_attn_parity() {
    if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1") {
        eprintln!("skipping GPU test (set GRIM_GPU_TEST=1)");
        return;
    }
    let dev = RocmDevice::shared(0);
    let seq = 2usize;
    let kv_len = 8usize;
    let n_q_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let nblk = head_dim / 32;
    let attn_scale = 1.0f32 / (head_dim as f32).sqrt();

    let q: Vec<f32> = (0..(seq * n_q_heads * head_dim))
        .map(|i| ((i % 19) as f32 - 9.0) * 0.08)
        .collect();
    let k: Vec<f32> = (0..(kv_len * n_kv_heads * head_dim))
        .map(|i| ((i % 17) as f32 - 8.0) * 0.09)
        .collect();
    let v: Vec<f32> = (0..(kv_len * n_kv_heads * head_dim))
        .map(|i| ((i % 23) as f32 - 11.0) * 0.07)
        .collect();

    let k_dq = cpu_kv4_quant_dequant(&k, n_kv_heads, head_dim, kv_len);
    let v_dq = cpu_kv4_quant_dequant(&v, n_kv_heads, head_dim, kv_len);
    let cpu_out = cpu_attn_ref(&q, &k_dq, &v_dq, seq, kv_len, n_q_heads, n_kv_heads, head_dim, attn_scale);

    let q_dev = dev.from_cpu(&q, &Shape::new(vec![seq, n_q_heads, head_dim]), DType::F32).unwrap();
    let k_dev = dev.from_cpu(&k, &Shape::new(vec![kv_len, n_kv_heads, head_dim]), DType::F32).unwrap();
    let v_dev = dev.from_cpu(&v, &Shape::new(vec![kv_len, n_kv_heads, head_dim]), DType::F32).unwrap();
    let kv_bytes = kv_len * n_kv_heads * nblk * 20;
    let k_kv4 = dev.zeros(&Shape::new(vec![kv_bytes]), DType::U8).unwrap();
    let v_kv4 = dev.zeros(&Shape::new(vec![kv_bytes]), DType::U8).unwrap();
    let zero_i32 = dev.from_cpu_bytes(&0i32.to_le_bytes(), &Shape::new(vec![4]), DType::U8).unwrap();
    let len_i32 = dev.from_cpu_bytes(&(kv_len as i32).to_le_bytes(), &Shape::new(vec![4]), DType::U8).unwrap();
    let out_dev = dev.zeros(&Shape::new(vec![seq, n_q_heads, head_dim]), DType::F32).unwrap();

    let stream = dev.active_stream().cast();
    launch_ghost_raven_kv4_append_devlen_on_stream(
        &dev,
        k_dev.device_ptr().unwrap(),
        k_kv4.device_ptr().unwrap(),
        zero_i32.device_ptr().unwrap(),
        kv_len as i32,
        n_kv_heads as i32,
        head_dim as i32,
        stream,
    )
    .expect("kv4 append k");
    launch_ghost_raven_kv4_append_devlen_on_stream(
        &dev,
        v_dev.device_ptr().unwrap(),
        v_kv4.device_ptr().unwrap(),
        zero_i32.device_ptr().unwrap(),
        kv_len as i32,
        n_kv_heads as i32,
        head_dim as i32,
        stream,
    )
    .expect("kv4 append v");
    launch_ghost_raven_attn_kv4_devlen_on_stream(
        &dev,
        q_dev.device_ptr().unwrap(),
        k_kv4.device_ptr().unwrap(),
        v_kv4.device_ptr().unwrap(),
        len_i32.device_ptr().unwrap(),
        out_dev.device_ptr().unwrap(),
        seq as i32,
        n_q_heads as i32,
        n_kv_heads as i32,
        head_dim as i32,
        attn_scale,
        0,
        0,
        0,
        0,
        0,
        0,
        stream,
    )
    .expect("kv4 attn");
    dev.synchronize();

    let gpu_out = out_dev.to_cpu_vec_f32().expect("readback");
    let mut max_abs = 0.0f32;
    for (i, (&c, &g)) in cpu_out.iter().zip(gpu_out.iter()).enumerate() {
        let d = (c - g).abs();
        if d > max_abs {
            max_abs = d;
        }
        assert!(g.is_finite(), "non-finite gpu output at {i}");
        assert!(d < 1e-4, "mismatch at {i}: cpu={c} gpu={g} diff={d}");
    }
    println!("[neutrino_kv4_parity] PASS seq={seq} kv_len={kv_len} nq={n_q_heads} nkv={n_kv_heads} hd={head_dim} max_abs={max_abs:.6e}");
}
