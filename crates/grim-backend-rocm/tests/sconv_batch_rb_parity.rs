//! GPU parity test: fused sconv snapshot + `grim_inkling2_sconv_restore_batch`
//! vs legacy separate snapshot + per-row `copyBuffer` restore.

use grim_backend_rocm::device::attention::SconvRestoreDesc;
use grim_backend_rocm::RocmDevice;
use grim_tensor::{CoreTensorOps, DType, MemoryOps, Shape};

#[test]
fn test_sconv_fused_snap_and_restore_batch_bitwise() {
    let dev = RocmDevice::shared(0);
    let mut seed = 0xD4_D4_D4_D4u64;
    let mut rnd = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as u32) as f32 / (u32::MAX as f32) * 2.0 - 1.0
    };

    let seq = 4usize;
    let n_heads = 4usize;
    let hd = 64usize;
    let dim = n_heads * hd;
    let k = 4usize;
    let hist = k - 1;

    for prev_len in [0usize, 1, 2, 3] {
        let x: Vec<f32> = (0..seq * dim).map(|_| rnd()).collect();
        let w: Vec<f32> = (0..k * dim).map(|_| rnd() * 0.25).collect();
        let ring0: Vec<f32> = (0..hist * dim).map(|_| rnd()).collect();

        let x_d = dev.from_cpu(&x, &Shape::new(vec![seq, dim]), DType::F32).unwrap();
        let w_d = dev.from_cpu(&w, &Shape::new(vec![k, dim]), DType::F32).unwrap();
        let ring_ref = dev.from_cpu(&ring0, &Shape::new(vec![hist, dim]), DType::F32).unwrap();
        let ring_fus = dev.from_cpu(&ring0, &Shape::new(vec![hist, dim]), DType::F32).unwrap();

        let snap_ref = dev.zeros(&Shape::new(vec![hist, dim]), DType::F32).unwrap();
        let rec_ref = dev.zeros(&Shape::new(vec![seq, dim]), DType::F32).unwrap();
        let snap_fus = dev.zeros(&Shape::new(vec![hist, dim]), DType::F32).unwrap();
        let rec_fus = dev.zeros(&Shape::new(vec![seq, dim]), DType::F32).unwrap();

        // Legacy save
        dev.copy_bytes_into(snap_ref.as_ref(), 0, ring_ref.as_ref(), 0, hist * dim * 4).unwrap();
        dev.copy_bytes_into(rec_ref.as_ref(), 0, x_d.as_ref(), 0, seq * dim * 4).unwrap();

        // Legacy sconv
        let (out_ref, _) = dev
            .inkling2_sconv_static_devseq(x_d.as_ref(), w_d.as_ref(), ring_ref.as_ref(), seq, dim, k, prev_len, 0)
            .unwrap();
        // Fused snap sconv
        let (out_fus, _) = dev
            .inkling2_sconv_static_devseq_snap(
                x_d.as_ref(),
                w_d.as_ref(),
                ring_fus.as_ref(),
                seq,
                dim,
                k,
                prev_len,
                0,
                snap_fus.device_ptr().unwrap(),
                rec_fus.device_ptr().unwrap(),
            )
            .unwrap();
        dev.synchronize();

        assert_eq!(out_ref.to_cpu_vec_f32().unwrap(), out_fus.to_cpu_vec_f32().unwrap(), "out mismatch prev_len={prev_len}");
        assert_eq!(ring_ref.to_cpu_vec_f32().unwrap(), ring_fus.to_cpu_vec_f32().unwrap(), "ring post mismatch prev_len={prev_len}");
        assert_eq!(snap_ref.to_cpu_vec_f32().unwrap(), snap_fus.to_cpu_vec_f32().unwrap(), "snap mismatch prev_len={prev_len}");
        assert_eq!(rec_ref.to_cpu_vec_f32().unwrap(), rec_fus.to_cpu_vec_f32().unwrap(), "rec mismatch prev_len={prev_len}");

        // Restore across keep = 1..=4
        for keep in 1..=seq {
            let new_len = (prev_len + keep).min(hist);
            let row_b = dim * 4;
            for lag in 0..new_len {
                let t = keep as isize - new_len as isize + lag as isize;
                if t < 0 {
                    let sr = (prev_len as isize + t).max(0) as usize;
                    dev.copy_bytes_into(ring_ref.as_ref(), lag * row_b, snap_ref.as_ref(), sr * row_b, row_b).unwrap();
                } else {
                    let sr = (t as usize).min(seq - 1);
                    dev.copy_bytes_into(ring_ref.as_ref(), lag * row_b, rec_ref.as_ref(), sr * row_b, row_b).unwrap();
                }
            }
            let desc = SconvRestoreDesc {
                ring: ring_fus.device_ptr().unwrap(),
                snap: snap_fus.device_ptr().unwrap(),
                rec: rec_fus.device_ptr().unwrap(),
                dim: dim as i32,
                hist: hist as i32,
                old_len: prev_len as i32,
                rec_seq: seq as i32,
                _pad: 0,
            };
            dev.inkling2_sconv_restore_batch(&[desc], keep).unwrap();
            dev.synchronize();
            let a = ring_ref.to_cpu_vec_f32().unwrap();
            let b = ring_fus.to_cpu_vec_f32().unwrap();
            assert_eq!(a[..new_len * dim], b[..new_len * dim], "restore mismatch prev_len={prev_len} keep={keep}");
        }
    }
    eprintln!("[sconv_batch_rb] all prev_len=0..3 keep=1..4 BITWISE EXACT (0.000e0)");
}
