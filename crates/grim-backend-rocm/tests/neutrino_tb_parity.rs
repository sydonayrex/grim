//! GPU parity test for `grim_ghost_raven_tb_moe_grouped` (Neutrino-2 trellis MoE GEMV).
//! Run with: `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test neutrino_tb_parity -- --nocapture`

use grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_tb_moe_grouped_on_stream;
use grim_backend_rocm::RocmDevice;
use grim_tensor::{CoreTensorOps, DType, MemoryOps, Shape};

fn tb_scramble(state: u16) -> u16 {
    let mut m = state;
    m ^= m >> 8;
    m = m.wrapping_mul(0x88B5);
    m ^= m >> 7;
    m = m.wrapping_mul(0xDB2D);
    m ^= m >> 9;
    m
}

fn cpu_tb_ref(
    a_rot: &[f32],
    tb_data: &[u32],
    tb_index: &[i32],
    tb_scale: &[f32],
    codebook: &[u32],
    expert_ids: &[u32],
    k_top: usize,
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; k_top * rows];
    let tiles_per_row = cols / 576;
    for k_idx in 0..k_top {
        let e = expert_ids[k_idx] as usize;
        let word_off = tb_index[e * 2] as usize;
        let rate = tb_index[e * 2 + 1] as usize;
        let wpt = match rate {
            4 => 18,
            5 => 23,
            6 => 27,
            7 => 32,
            8 => 36,
            _ => panic!("bad rate {rate}"),
        };
        let total_bits = 144 * rate;
        let is_odd = (rate & 1) != 0;
        for r in 0..rows {
            let row_group = r / 32;
            let row_in_group = r % 32;
            let group_stride = 32 * tiles_per_row * wpt;
            let tile_group_base = word_off + row_group * group_stride;
            let sc = tb_scale[e * rows + r];
            let mut acc = 0.0f32;
            for t in 0..tiles_per_row {
                let t_base = tile_group_base + t * wpt * 32 + row_in_group;
                let a_off = k_idx * cols + t * 576;
                for step in 0..144 {
                    let end_bit = (step + 1) * rate;
                    let mut state = 0u16;
                    for b in 0..16 {
                        let pos = (end_bit + total_bits - 16 + b) % total_bits;
                        let byte_pos = pos >> 3;
                        let bit_in_byte = 7 - (pos & 7);
                        let (w_idx, b_in_w) = if is_odd {
                            let adj = byte_pos + 2;
                            (adj >> 2, 3 - (adj & 3))
                        } else {
                            (byte_pos >> 2, 3 - (byte_pos & 3))
                        };
                        let w = tb_data[t_base + w_idx * 32];
                        let byte_val = (w >> (b_in_w * 8)) & 0xFF;
                        state = (state << 1) | (((byte_val >> bit_in_byte) & 1) as u16);
                    }
                    let m = tb_scramble(state);
                    let packed = codebook[(m & 0x03FF) as usize];
                    let rot = ((m >> 14) & 3) as usize;
                    let signs = (m >> 10) & 0x0F;
                    for i in 0..4 {
                        let lane_b = (i + rot) & 3;
                        let raw = ((packed >> (lane_b * 8)) & 0xFF) as i8 as f32;
                        let wv = if ((signs >> i) & 1) != 0 { -raw } else { raw };
                        acc = wv.mul_add(a_rot[a_off + step * 4 + i], acc);
                    }
                }
            }
            out[k_idx * rows + r] = acc * sc;
        }
    }
    out
}

#[test]
fn ghost_raven_tb_moe_grouped_parity() {
    if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1") {
        eprintln!("skipping GPU test (set GRIM_GPU_TEST=1)");
        return;
    }
    let dev = RocmDevice::shared(0);
    let k_top = 2usize;
    let rows = 32usize;
    let cols = 576usize;
    let rate = 4i32;
    let wpt = 18usize;

    let codebook: Vec<u32> = (0..1024u32)
        .map(|i| {
            let b0 = ((i * 3) as i8).clamp(-60, 60) as u8;
            let b1 = (-(i as i32)).clamp(-60, 60) as i8 as u8;
            let b2 = ((i + 7) as i8).clamp(-60, 60) as u8;
            let b3 = ((i * 5) as i8).clamp(-60, 60) as u8;
            u32::from_le_bytes([b0, b1, b2, b3])
        })
        .collect();
    let tb_data: Vec<u32> = (0..(32 * wpt))
        .map(|i| (i as u32).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A)
        .collect();
    let tb_index: Vec<i32> = vec![0, rate, 0, rate];
    let tb_scale: Vec<f32> = (0..(2 * rows)).map(|i| (1.0 / 36.0) * (1.0 + (i % 5) as f32 * 0.1)).collect();
    let expert_ids: Vec<u32> = vec![0, 1];
    let a_rot: Vec<f32> = (0..(k_top * cols))
        .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
        .collect();

    let cpu = cpu_tb_ref(&a_rot, &tb_data, &tb_index, &tb_scale, &codebook, &expert_ids, k_top, rows, cols);

    let a_dev = dev.from_cpu(&a_rot, &Shape::new(vec![k_top, cols]), DType::F32).unwrap();
    let td_bytes: Vec<u8> = tb_data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let td_dev = dev.from_cpu_bytes(&td_bytes, &Shape::new(vec![td_bytes.len()]), DType::U8).unwrap();
    let ti_bytes: Vec<u8> = tb_index.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ti_dev = dev.from_cpu_bytes(&ti_bytes, &Shape::new(vec![ti_bytes.len()]), DType::U8).unwrap();
    let ts_dev = dev.from_cpu(&tb_scale, &Shape::new(vec![2, rows]), DType::F32).unwrap();
    let cb_bytes: Vec<u8> = codebook.iter().flat_map(|v| v.to_le_bytes()).collect();
    let cb_dev = dev.from_cpu_bytes(&cb_bytes, &Shape::new(vec![cb_bytes.len()]), DType::U8).unwrap();
    let eid_bytes: Vec<u8> = expert_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let eid_dev = dev.from_cpu_bytes(&eid_bytes, &Shape::new(vec![eid_bytes.len()]), DType::U8).unwrap();
    let out_dev = dev.zeros(&Shape::new(vec![k_top, rows]), DType::F32).unwrap();

    launch_ghost_raven_tb_moe_grouped_on_stream(
        &dev,
        a_dev.device_ptr().unwrap(),
        td_dev.device_ptr().unwrap(),
        ti_dev.device_ptr().unwrap(),
        ts_dev.device_ptr().unwrap(),
        cb_dev.device_ptr().unwrap(),
        eid_dev.device_ptr().unwrap(),
        out_dev.device_ptr().unwrap(),
        k_top as i32,
        rows as i32,
        cols as i32,
        dev.active_stream().cast(),
    )
    .expect("launch tb moe grouped");
    dev.synchronize();

    let gpu = out_dev.to_cpu_vec_f32().expect("readback");
    let mut max_abs = 0.0f32;
    for (i, (&c, &g)) in cpu.iter().zip(gpu.iter()).enumerate() {
        let d = (c - g).abs();
        if d > max_abs {
            max_abs = d;
        }
        assert!(d < 1e-4, "mismatch at {i}: cpu={c} gpu={g} diff={d}");
    }
    println!("[neutrino_tb_parity] PASS k_top={k_top} rows={rows} cols={cols} max_abs={max_abs:.6e}");
}
