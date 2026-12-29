//! Real-tensor parity check: `r4fast` vs `i8_dot4` across ALL 128 experts of blk.0.

use grim_backend_rocm::kernels::ghost_raven::{
    launch_ghost_raven_neutrino_rot_t_tb_i8_on_stream,
    launch_ghost_raven_tb_group_slots_on_stream,
    launch_ghost_raven_tb_moe_grouped_i8_dot4_on_stream,
    launch_ghost_raven_tb_moe_grouped_i8_dot4_r4fast_on_stream,
};
use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_format::tprov::GgufProvider;
use grim_models_transformer::neutrino2_loader::load_neutrino_tb_bank;
use grim_nn::WeightSource;
use grim_tensor::dtype::{DType, Storage};
use grim_tensor::shape::Shape;
use std::path::Path;

#[test]
fn test_real_blk0_r4fast_vs_i8_dot4() {
    let model = Path::new("/drive/bigfast/grim/models/neutrino/neutrino-2-packed.gguf");
    if !model.exists() {
        eprintln!("[SKIP] model not found");
        return;
    }
    let dev = RocmDevice::shared(0);
    let provider = GgufProvider::open(model.to_str().unwrap()).expect("open gguf");
    let ws = WeightSource::root(&provider, grim_tensor::Device::Rocm(0));

    let cb_raw = ws.get_raw_packed("trellis_codebook").expect("codebook");
    let cb_dev = RocmStorage::copy_from_host_raw_bytes(
        &cb_raw.bytes,
        &Shape::new(vec![1024]),
        DType { arith: grim_tensor::dtype::ArithType::F32, storage: Storage::Native },
        &dev.allocator_handle(),
        0,
    ).expect("upload cb");

    for layer_idx in 0..24usize {
    let bank = load_neutrino_tb_bank(&ws, layer_idx, 0, 2304, 2304, 2304, 1152).expect("load tb bank");
    let mut seed = 0x1234_5678u64 ^ (layer_idx as u64);
    let mut rnd = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((seed >> 33) as u32) as f32 / (u32::MAX as f32) * 2.0 - 1.0) * 0.5
    };

    for (side, is_down, rows, cols, q_dim, a_per_token) in [
        ("gu", false, 2304usize, 2304usize, 9usize, 1i32),
        ("dn", true, 2304usize, 1152usize, 9usize, 0i32),
    ] {
        // Test all 128 experts in batches of 32 (seq=4, k_top=8 => 4 batches, with duplicates).
        for batch in 0..4usize {
            let total_k = 32usize;
            let k_top = 8usize;
            let n_x_rows = if a_per_token == 1 { 4 } else { 32 };
            let x: Vec<f32> = (0..n_x_rows * cols).map(|_| rnd()).collect();
            let x_dev = RocmStorage::copy_from_host(&x, &Shape::new(vec![n_x_rows, cols]), DType::F32, &dev.allocator_handle(), 0).unwrap();
            // Include duplicates so count ranges across 1..8 (and >8 chunks).
            let eids: Vec<f32> = (0..32)
                .map(|k| f32::from_bits(((batch * 32 + (k % 6) * 5) % 128) as u32))
                .collect();
            let eid_dev = RocmStorage::copy_from_host(&eids, &Shape::new(vec![total_k]), DType::F32, &dev.allocator_handle(), 0).unwrap();

            let ge = RocmStorage::alloc_gpu(&Shape::new(vec![total_k]), DType::F32, &dev.allocator_handle(), 0).unwrap();
            let gc = RocmStorage::alloc_gpu(&Shape::new(vec![total_k]), DType::F32, &dev.allocator_handle(), 0).unwrap();
            let gs = RocmStorage::alloc_gpu(&Shape::new(vec![total_k * 8]), DType::F32, &dev.allocator_handle(), 0).unwrap();
            let gn = RocmStorage::alloc_gpu(&Shape::new(vec![1]), DType::F32, &dev.allocator_handle(), 0).unwrap();
            let i8 = RocmStorage::alloc_gpu(&Shape::new(vec![(n_x_rows * cols) / 4]), DType::F32, &dev.allocator_handle(), 0).unwrap();
            let sc = RocmStorage::alloc_gpu(&Shape::new(vec![n_x_rows * (cols / 576)]), DType::F32, &dev.allocator_handle(), 0).unwrap();
            let o1 = RocmStorage::alloc_gpu(&Shape::new(vec![total_k * rows]), DType::F32, &dev.allocator_handle(), 0).unwrap();
            let o2 = RocmStorage::alloc_gpu(&Shape::new(vec![total_k * rows]), DType::F32, &dev.allocator_handle(), 0).unwrap();

            let (tb_d, tb_i, tb_s, rs, rq) = if is_down {
                (&bank.dn_tb_data, &bank.dn_tb_index, &bank.dn_tb_scale, &bank.dn_rot_sign_dev, &bank.dn_rot_q_dev)
            } else {
                (&bank.gu_tb_data, &bank.gu_tb_index, &bank.gu_tb_scale, &bank.gu_rot_sign_dev, &bank.gu_rot_q_dev)
            };

            let st = dev.active_stream().cast();
            launch_ghost_raven_tb_group_slots_on_stream(&dev, eid_dev.device_ptr_u64().unwrap(), ge.device_ptr_u64().unwrap(), gc.device_ptr_u64().unwrap(), gs.device_ptr_u64().unwrap(), gn.device_ptr_u64().unwrap(), total_k as i32, 128, st).unwrap();
            launch_ghost_raven_neutrino_rot_t_tb_i8_on_stream(&dev, x_dev.device_ptr_u64().unwrap(), rs.device_ptr().unwrap(), rq.device_ptr().unwrap(), i8.device_ptr_u64().unwrap(), sc.device_ptr_u64().unwrap(), n_x_rows as i32, cols as i32, q_dim as i32, st).unwrap();
            launch_ghost_raven_tb_moe_grouped_i8_dot4_on_stream(&dev, i8.device_ptr_u64().unwrap(), sc.device_ptr_u64().unwrap(), tb_d.device_ptr().unwrap(), tb_i.device_ptr().unwrap(), tb_s.device_ptr().unwrap(), cb_dev.device_ptr_u64().unwrap(), ge.device_ptr_u64().unwrap(), gc.device_ptr_u64().unwrap(), gs.device_ptr_u64().unwrap(), gn.device_ptr_u64().unwrap(), o1.device_ptr_u64().unwrap(), k_top as i32, total_k as i32, rows as i32, cols as i32, a_per_token, st).unwrap();
            launch_ghost_raven_tb_moe_grouped_i8_dot4_r4fast_on_stream(&dev, i8.device_ptr_u64().unwrap(), sc.device_ptr_u64().unwrap(), tb_d.device_ptr().unwrap(), tb_i.device_ptr().unwrap(), tb_s.device_ptr().unwrap(), cb_dev.device_ptr_u64().unwrap(), ge.device_ptr_u64().unwrap(), gc.device_ptr_u64().unwrap(), gs.device_ptr_u64().unwrap(), gn.device_ptr_u64().unwrap(), o2.device_ptr_u64().unwrap(), k_top as i32, total_k as i32, rows as i32, cols as i32, a_per_token, st).unwrap();
            dev.synchronize();

            let b1 = o1.copy_to_host().unwrap();
            let b2 = o2.copy_to_host().unwrap();
            let v1: Vec<f32> = b1.chunks_exact(4).map(|c| f32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
            let v2: Vec<f32> = b2.chunks_exact(4).map(|c| f32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
            let max_d = v1.iter().zip(&v2).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
            if max_d > 0.0 {
                let (idx, _) = v1.iter().zip(&v2).enumerate().max_by(|a, b| (a.1.0 - a.1.1).abs().partial_cmp(&(b.1.0 - b.1.1).abs()).unwrap()).unwrap();
                let slot = idx / rows;
                let r = idx % rows;
                eprintln!("DIFF layer={layer_idx} side={side} batch={batch} expert={} slot={slot} r={r}: i8={} r4fast={} diff={max_d:.4e}", batch * 32 + slot, v1[idx], v2[idx]);
                panic!("r4fast differs from i8_dot4!");
            }
        }
        eprintln!("REAL blk.{layer_idx} {side}: all 128 experts BITWISE EQUAL (0.000e0)!");
    }
    }
}
