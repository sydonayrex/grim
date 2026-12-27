//! KVQ Lloyd arena append: the pack-rows launcher must write each
//! (token row, kv head) block at exactly its arena offset across successive
//! appends, and an append must never touch bytes outside its own rows.
//!
//! The arena is shared by K and V, so one launch is tested here and the
//! qwen35 wiring calls it twice with the same offsets.
//!
//! Run: GRIM_GPU_TEST=1 HIP_VISIBLE_DEVICES=0 cargo test -p grim-backend-rocm \
//!      --test kvq_arena_append -- --nocapture --test-threads=1

use grim_backend_rocm::{RocmDevice, as_rocm};
use grim_kvquant::kvq_lloyd::{KvqBits, block_bytes_for_dim, dequantize_row_d, quantize_row_d};
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

struct Lcg(u64);
impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0
    }
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

#[test]
fn kvq_pack_rows_appends_at_offsets_and_leaves_neighbours_alone()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };

    let nkv = 2usize;
    let rows = 6usize;

    for head_dim in [64usize, 128, 256] {
        let stride = nkv * head_dim;
        for fmt in [KvqBits::Kv4, KvqBits::Kv5, KvqBits::Kv6] {
            let bs = block_bytes_for_dim(head_dim, fmt);
            let mut rng = Lcg(0xA5A5 ^ (head_dim as u64) ^ (fmt.bits() as u64));
            let src_vals: Vec<f32> = (0..rows * stride).map(|_| rng.next_f32()).collect();

            let src = MemoryOps::from_cpu_bytes(
                &dev,
                f32_bytes(&src_vals),
                &Shape::new(vec![rows, stride]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            let arena = MemoryOps::from_cpu_bytes(
                &dev,
                &vec![0xFFu8; rows * nkv * bs],
                &Shape::new(vec![rows * nkv * bs]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )?;
            let src_r = as_rocm(src.as_ref()).unwrap();
            let arena_r = as_rocm(arena.as_ref()).unwrap();

            // Append 1: token rows 0..2. Append 2: token rows 2..6.
            grim_backend_rocm::kernels::kv_lloyd_attention::launch_kvq_lloyd_pack_rows(
                &dev,
                src_r,
                0,
                arena_r,
                0,
                2,
                stride,
                nkv,
                head_dim,
                fmt.bits(),
            )?;
            grim_backend_rocm::kernels::kv_lloyd_attention::launch_kvq_lloyd_pack_rows(
                &dev,
                src_r,
                2 * stride,
                arena_r,
                2 * nkv * bs,
                4,
                stride,
                nkv,
                head_dim,
                fmt.bits(),
            )?;
            dev.synchronize();
            let got = as_rocm(arena.as_ref()).unwrap().copy_to_host()?;

            // Every (row, head) block decodes to the host pack of the same input.
            for row in 0..rows {
                for head in 0..nkv {
                    let off = (row * nkv + head) * bs;
                    let g = dequantize_row_d(&got[off..off + bs], head_dim, fmt);
                    let want_bytes = quantize_row_d(
                        &src_vals[row * stride + head * head_dim..][..head_dim],
                        fmt,
                    );
                    let w = dequantize_row_d(&want_bytes, head_dim, fmt);
                    let md = g
                        .iter()
                        .zip(w.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        md < 2e-3,
                        "hd={head_dim} {fmt:?} row={row} head={head}: max|d|={md}"
                    );
                }
            }

            // Re-appending one row is a bitwise no-op and touches nothing else:
            // that is the append window guarantee speculative truncation relies on.
            grim_backend_rocm::kernels::kv_lloyd_attention::launch_kvq_lloyd_pack_rows(
                &dev,
                src_r,
                stride,
                arena_r,
                nkv * bs,
                1,
                stride,
                nkv,
                head_dim,
                fmt.bits(),
            )?;
            dev.synchronize();
            let after = as_rocm(arena.as_ref()).unwrap().copy_to_host()?;
            assert_eq!(
                got, after,
                "hd={head_dim} {fmt:?}: a single-row re-append changed bytes outside its row \
                 (or was not deterministic)"
            );
        }
    }
    Ok(())
}
