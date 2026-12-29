//! CPU-vs-GPU parity test for `grim_ghost_raven_nf_gemv_f32` against
//! `grim_quant::neutrino::decode_nf_data_block`.
//!
//! RUN: GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!      --features rocm --test ghost_raven_nf_gemv_parity -- --nocapture

use grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_nf_gemv_f32_on_stream;
use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_quant::neutrino::{decode_nf_data_block, NfTable};
use grim_tensor::{DType, Shape};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

#[test]
fn test_ghost_raven_nf_gemv_f32_parity() {
    let Some(dev) = gpu_device() else { return };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    // Build a deterministic NfTable with 1347 entries:
    // bits=3: base=0, factor=1344
    // bits=4: base=64, factor=1345
    // bits=5: base=320, factor=1346
    let mut entries = vec![0u32; 1347];
    for i in 0..8 {
        entries[i] = ((i as i8) - 4) as u8 as u32;
    }
    entries[1344] = 0.25f32.to_bits();
    for i in 0..16 {
        entries[64 + i] = ((i as i8) - 8) as u8 as u32;
    }
    entries[1345] = 0.125f32.to_bits();
    for i in 0..32 {
        entries[320 + i] = ((i as i8) - 16) as u8 as u32;
    }
    entries[1346] = 0.0625f32.to_bits();

    let mut nf_table_bytes = Vec::with_capacity(entries.len() * 4);
    for &w in &entries {
        nf_table_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let nf_table = NfTable::from_le_bytes(&nf_table_bytes).expect("NfTable::from_le_bytes");

    let entries_f32: Vec<f32> = entries.iter().map(|&w| f32::from_bits(w)).collect();
    let nf_table_dev = RocmStorage::copy_from_host(
        &entries_f32,
        &Shape::new(vec![entries.len()]),
        DType::F32,
        &dev.allocator_handle(),
        dev.ordinal(),
    )
    .expect("upload nf_table");

    let f32_to_f16_bits = |x: f32| -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 31) & 1) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x3FF;
        if exp <= 0 {
            sign << 15
        } else if exp >= 31 {
            (sign << 15) | (0x1F << 10)
        } else {
            (sign << 15) | ((exp as u16) << 10) | (mant as u16)
        }
    };

    for bits in [3u32, 4u32, 5u32] {
        let rows = 96usize; // 3 row blocks (3 * 32)
        let cols = 128usize; // 2 groups of 64
        let group_size = 64usize;
        let n_row_blocks = rows / 32;
        let n_groups = cols / group_size;
        let words_per_block = 16 + group_size * bits as usize;

        let mut w_words = vec![0u32; n_row_blocks * n_groups * words_per_block];
        let mut seed = 0x1234_5678u32 ^ bits.wrapping_mul(0x9E37_79B9);
        let mut next_u32 = || -> u32 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };

        for rb in 0..n_row_blocks {
            for gb in 0..n_groups {
                let base = (rb * n_groups + gb) * words_per_block;
                for i in 0..16 {
                    let s0 = 0.05 + ((next_u32() % 100) as f32) * 0.01;
                    let s1 = 0.05 + ((next_u32() % 100) as f32) * 0.01;
                    w_words[base + i] =
                        (f32_to_f16_bits(s0) as u32) | ((f32_to_f16_bits(s1) as u32) << 16);
                }
                for i in 16..words_per_block {
                    w_words[base + i] = next_u32();
                }
            }
        }

        // Decode reference weight matrix on CPU using decode_nf_data_block
        let mut w_ref = vec![0.0f32; rows * cols];
        let mut blk_buf = vec![0.0f32; 32 * group_size];
        for rb in 0..n_row_blocks {
            for gb in 0..n_groups {
                let base = (rb * n_groups + gb) * words_per_block;
                decode_nf_data_block(
                    &w_words[base..base + words_per_block],
                    &nf_table,
                    group_size,
                    bits,
                    &mut blk_buf,
                )
                .expect("decode_nf_data_block");
                for r in 0..32 {
                    let dst = (rb * 32 + r) * cols + gb * group_size;
                    let src = r * group_size;
                    w_ref[dst..dst + group_size].copy_from_slice(&blk_buf[src..src + group_size]);
                }
            }
        }

        let w_f32: Vec<f32> = w_words.iter().map(|&w| f32::from_bits(w)).collect();
        let w_dev = RocmStorage::copy_from_host(
            &w_f32,
            &Shape::new(vec![w_words.len()]),
            DType::F32,
            &dev.allocator_handle(),
            dev.ordinal(),
        )
        .expect("upload w");

        for seq in [1usize, 3usize] {
            let mut x = vec![0.0f32; seq * cols];
            for v in &mut x {
                *v = ((next_u32() % 2000) as f32 - 1000.0) * 0.002;
            }
            let x_dev = RocmStorage::copy_from_host(
                &x,
                &Shape::new(vec![seq, cols]),
                DType::F32,
                &dev.allocator_handle(),
                dev.ordinal(),
            )
            .expect("upload x");
            let y_dev = RocmStorage::copy_from_host(
                &vec![0.0f32; seq * rows],
                &Shape::new(vec![seq, rows]),
                DType::F32,
                &dev.allocator_handle(),
                dev.ordinal(),
            )
            .expect("alloc y");

            launch_ghost_raven_nf_gemv_f32_on_stream(
                &dev,
                w_dev.device_ptr_u64().expect("w ptr"),
                nf_table_dev.device_ptr_u64().expect("nf_table ptr"),
                x_dev.device_ptr_u64().expect("x ptr"),
                y_dev.device_ptr_u64().expect("y ptr"),
                rows as i32,
                cols as i32,
                bits as i32,
                group_size as i32,
                seq as i32,
                std::ptr::null_mut(),
            )
            .expect("launch_ghost_raven_nf_gemv_f32_on_stream");
            dev.synchronize();

            let y_gpu_bytes = y_dev.copy_to_host().expect("download y");
            let y_gpu: Vec<f32> = y_gpu_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut max_abs = 0.0f32;
            for s in 0..seq {
                for r in 0..rows {
                    let mut ref_acc = 0.0f32;
                    for c in 0..cols {
                        ref_acc += w_ref[r * cols + c] * x[s * cols + c];
                    }
                    let diff = (y_gpu[s * rows + r] - ref_acc).abs();
                    if diff > max_abs {
                        max_abs = diff;
                    }
                }
            }
            eprintln!("bits={bits} seq={seq} max_abs={max_abs:.3e}");
            assert!(
                max_abs < 1e-4,
                "parity failed for bits={bits} seq={seq}: max_abs={max_abs}"
            );
        }
    }
}

#[test]
fn test_ghost_raven_nf_gemv_i8_dot4_parity() {
    use grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_nf_gemv_i8_dot4_on_stream;
    let Some(dev) = gpu_device() else { return };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    let mut entries = vec![0u32; 1347];
    for i in 0..8 {
        entries[i] = ((i as i8) - 4) as u8 as u32;
    }
    entries[1344] = 0.25f32.to_bits();
    for i in 0..16 {
        entries[64 + i] = ((i as i8) - 8) as u8 as u32;
    }
    entries[1345] = 0.125f32.to_bits();
    for i in 0..32 {
        entries[320 + i] = ((i as i8) - 16) as u8 as u32;
    }
    entries[1346] = 0.0625f32.to_bits();

    let mut nf_table_bytes = Vec::with_capacity(entries.len() * 4);
    for &w in &entries {
        nf_table_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let nf_table = NfTable::from_le_bytes(&nf_table_bytes).expect("NfTable::from_le_bytes");
    let entries_f32: Vec<f32> = entries.iter().map(|&w| f32::from_bits(w)).collect();
    let nf_table_dev = RocmStorage::copy_from_host(
        &entries_f32,
        &Shape::new(vec![entries.len()]),
        DType::F32,
        &dev.allocator_handle(),
        dev.ordinal(),
    )
    .expect("upload nf_table");

    let f32_to_f16_bits = |x: f32| -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 31) & 1) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x3FF;
        if exp <= 0 {
            sign << 15
        } else if exp >= 31 {
            (sign << 15) | (0x1F << 10)
        } else {
            (sign << 15) | ((exp as u16) << 10) | (mant as u16)
        }
    };

    for bits in [3u32, 4u32, 5u32] {
        let rows = 96usize;
        let cols = 128usize;
        let group_size = 64usize;
        let n_row_blocks = rows / 32;
        let n_groups = cols / group_size;
        let words_per_block = 16 + group_size * bits as usize;

        let mut w_words = vec![0u32; n_row_blocks * n_groups * words_per_block];
        let mut seed = 0x9988_7766u32 ^ bits.wrapping_mul(0x9E37_79B9);
        let mut next_u32 = || -> u32 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };

        for rb in 0..n_row_blocks {
            for gb in 0..n_groups {
                let base = (rb * n_groups + gb) * words_per_block;
                for i in 0..16 {
                    let s0 = 0.05 + ((next_u32() % 100) as f32) * 0.01;
                    let s1 = 0.05 + ((next_u32() % 100) as f32) * 0.01;
                    w_words[base + i] =
                        (f32_to_f16_bits(s0) as u32) | ((f32_to_f16_bits(s1) as u32) << 16);
                }
                for i in 16..words_per_block {
                    w_words[base + i] = next_u32();
                }
            }
        }

        let mut w_ref = vec![0.0f32; rows * cols];
        let mut blk_buf = vec![0.0f32; 32 * group_size];
        for rb in 0..n_row_blocks {
            for gb in 0..n_groups {
                let base = (rb * n_groups + gb) * words_per_block;
                decode_nf_data_block(
                    &w_words[base..base + words_per_block],
                    &nf_table,
                    group_size,
                    bits,
                    &mut blk_buf,
                )
                .expect("decode_nf_data_block");
                for r in 0..32 {
                    let dst = (rb * 32 + r) * cols + gb * group_size;
                    let src = r * group_size;
                    w_ref[dst..dst + group_size].copy_from_slice(&blk_buf[src..src + group_size]);
                }
            }
        }

        let w_f32: Vec<f32> = w_words.iter().map(|&w| f32::from_bits(w)).collect();
        let w_dev = RocmStorage::copy_from_host(
            &w_f32,
            &Shape::new(vec![w_words.len()]),
            DType::F32,
            &dev.allocator_handle(),
            dev.ordinal(),
        )
        .expect("upload w");

        for seq in [1usize, 3usize] {
            let mut x = vec![0.0f32; seq * cols];
            for v in &mut x {
                *v = ((next_u32() % 2000) as f32 - 1000.0) * 0.002;
            }
            let n_xblk = cols / 64;
            let mut x_i8 = vec![0i8; seq * cols];
            let mut x_sc = vec![0.0f32; seq * n_xblk];
            for s in 0..seq {
                for b in 0..n_xblk {
                    let off = s * cols + b * 64;
                    let amax = x[off..off + 64].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let sc = amax / 127.0;
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    x_sc[s * n_xblk + b] = sc;
                    for i in 0..64 {
                        x_i8[off + i] = (x[off + i] * inv).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
            let x_i8_f32: Vec<f32> = x_i8
                .chunks_exact(4)
                .map(|c| {
                    f32::from_bits(u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]))
                })
                .collect();
            let x_i8_dev = RocmStorage::copy_from_host(
                &x_i8_f32,
                &Shape::new(vec![x_i8_f32.len()]),
                DType::F32,
                &dev.allocator_handle(),
                dev.ordinal(),
            )
            .expect("upload x_i8");
            let x_sc_dev = RocmStorage::copy_from_host(
                &x_sc,
                &Shape::new(vec![x_sc.len()]),
                DType::F32,
                &dev.allocator_handle(),
                dev.ordinal(),
            )
            .expect("upload x_sc");
            let y_dev = RocmStorage::copy_from_host(
                &vec![0.0f32; seq * rows],
                &Shape::new(vec![seq, rows]),
                DType::F32,
                &dev.allocator_handle(),
                dev.ordinal(),
            )
            .expect("alloc y");

            launch_ghost_raven_nf_gemv_i8_dot4_on_stream(
                &dev,
                w_dev.device_ptr_u64().expect("w ptr"),
                nf_table_dev.device_ptr_u64().expect("nf_table ptr"),
                x_i8_dev.device_ptr_u64().expect("x_i8 ptr"),
                x_sc_dev.device_ptr_u64().expect("x_sc ptr"),
                y_dev.device_ptr_u64().expect("y ptr"),
                rows as i32,
                cols as i32,
                bits as i32,
                group_size as i32,
                seq as i32,
                std::ptr::null_mut(),
            )
            .expect("launch_ghost_raven_nf_gemv_i8_dot4_on_stream");
            dev.synchronize();

            let y_bytes = y_dev.copy_to_host().expect("download y");
            let y_gpu: Vec<f32> = y_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            let mut max_abs = 0.0f32;
            for s in 0..seq {
                for r in 0..rows {
                    let mut ref_acc = 0.0f32;
                    for c in 0..cols {
                        ref_acc += w_ref[r * cols + c] * x[s * cols + c];
                    }
                    let diff = (y_gpu[s * rows + r] - ref_acc).abs();
                    if diff > max_abs {
                        max_abs = diff;
                    }
                }
            }
            eprintln!("i8_dot4 bits={bits} seq={seq} max_abs={max_abs:.3e}");
            assert!(
                max_abs < 0.25,
                "i8_dot4 parity failed for bits={bits} seq={seq}: max_abs={max_abs}"
            );
        }
    }
}
