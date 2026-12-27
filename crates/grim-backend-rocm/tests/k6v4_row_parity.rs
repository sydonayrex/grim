//! k6v4 multi-row parity: `grid.z` used to be hardcoded to 1, so every query
//! row past the first 12 slots was silently dropped. The launcher has no
//! second implementation to compare against, so the oracle is the kernel's own
//! causal contract:
//!
//!   row r of an m-row launch == a 1-row launch of the same Q row with
//!   total = kv_seq_len - (m - 1 - r)
//!
//! (row r sits at the last m positions of the cache and attends everything
//! before it). Both sides run the same split-K reduction and combine, so the
//! comparison is bitwise; a dropped row shows up as zeros or as another row's
//! data.
//!
//! Run: GRIM_GPU_TEST=1 HIP_VISIBLE_DEVICES=0 cargo test -p grim-backend-rocm \
//!      --test k6v4_row_parity -- --nocapture --test-threads=1

use grim_backend_rocm::{RocmDevice, as_rocm};
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

#[test]
fn k6v4_multi_row_rows_match_single_row_launches()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    let (num_heads, num_kv_heads) = (4usize, 2usize);
    for head_dim in [64usize, 128, 256] {
        let kv_seq_len = 64usize;

        // K/V arena bytes: arbitrary but deterministic. Every arm reads the same
        // bytes, so the layout only has to be large enough, not semantically right.
        let k_head = (head_dim / 32) * 28; // K6V4: 28 B per 32 values
        let v_head = (head_dim / 32) * 20;
        // Well-formed blocks: a finite fp16 scale in the first two bytes (raw
        // 0xFF bytes would be a NaN fp16 scale), small code bytes after.
        let d_one = half::f16::from_f32(1.0).to_bits().to_le_bytes();
        let mut k_host = Vec::with_capacity(kv_seq_len * num_kv_heads * k_head);
        let mut v_host = Vec::with_capacity(kv_seq_len * num_kv_heads * v_head);
        for blk in 0..kv_seq_len * num_kv_heads {
            let mut kb = vec![0u8; k_head];
            kb[0] = d_one[0];
            kb[1] = d_one[1];
            for (i, b) in kb.iter_mut().enumerate().skip(4) {
                *b = ((blk * 37 + i * 11) & 0x0F) as u8;
            }
            k_host.extend_from_slice(&kb);
            let mut vb = vec![0u8; v_head];
            vb[0] = d_one[0];
            vb[1] = d_one[1];
            for (i, b) in vb.iter_mut().enumerate().skip(2) {
                *b = ((blk * 53 + i * 7) & 0x0F) as u8;
            }
            v_host.extend_from_slice(&vb);
        }
        let k_st = MemoryOps::from_cpu_bytes(
            &dev,
            &k_host,
            &Shape::new(vec![k_host.len()]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )?;
        let v_st = MemoryOps::from_cpu_bytes(
            &dev,
            &v_host,
            &Shape::new(vec![v_host.len()]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )?;

        // One launch of the production launcher; returns the combined output.
        let call = |q_host: &[f32], total: usize, rows: usize| -> Result<Vec<f32>, String> {
            let q_st = MemoryOps::from_cpu_bytes(
                &dev,
                f32_bytes(q_host),
                &Shape::new(vec![rows, num_heads * head_dim]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )
            .map_err(|e| e.to_string())?;
            let out_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![rows * num_heads * head_dim]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )
            .map_err(|e| e.to_string())?;
            // split_k = 64 inside the launcher; partial scratch is split_k * total_h.
            let n_part = 64 * rows * num_heads;
            let omm_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![n_part]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )
            .map_err(|e| e.to_string())?;
            let oss_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![n_part]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )
            .map_err(|e| e.to_string())?;
            // The kernel forms total = total_dev + steps: total_dev is the cached
            // prefix and steps is how many rows this launch adds.
            let tot_host = [(total - rows) as u32];
            let tot_st = MemoryOps::from_cpu_bytes(
                &dev,
                unsafe { std::slice::from_raw_parts(tot_host.as_ptr() as *const u8, 4) },
                &Shape::new(vec![1]),
                DType {
                    arith: ArithType::U32,
                    storage: Storage::Native,
                },
            )
            .map_err(|e| e.to_string())?;
            let h = grim_backend_rocm::kernels::qkv_attention::launch_qkv_attention_dev_batch_k6v4(
                &dev,
                as_rocm(q_st.as_ref()).unwrap(),
                as_rocm(k_st.as_ref()).unwrap(),
                as_rocm(v_st.as_ref()).unwrap(),
                as_rocm(out_st.as_ref()).unwrap(),
                as_rocm(omm_st.as_ref()).unwrap(),
                as_rocm(oss_st.as_ref()).unwrap(),
                as_rocm(tot_st.as_ref()).unwrap(),
                num_heads as u32,
                num_kv_heads as u32,
                head_dim as u32,
                rows as u32,
                rows as u32,
                1.0 / (head_dim as f32).sqrt(),
            )
            .map_err(|e| e.to_string())?;
            let _ = h;
            dev.synchronize();
            let out = as_rocm(out_st.as_ref())
                .unwrap()
                .copy_to_host()
                .map_err(|e| e.to_string())?;
            Ok(out
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        };

        // Bit patterns, not float equality: the synthetic codes can drive a few
        // elements to NaN, and NaN == NaN is false under `==` but true bitwise.
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let w = num_heads * head_dim;
        // Every verify width the decode path can use, not just one.
        for m in [2usize, 3, 4, 8] {
            let q_all: Vec<f32> = (0..m * num_heads * head_dim)
                .map(|i| (i as f32 * 0.017).sin())
                .collect();
            let multi = call(&q_all, kv_seq_len, m)?;
            let multi_bits = bits(&multi);
            let nonzero = multi_bits.iter().filter(|b| **b != 0).count();
            eprintln!(
                "[k6v4] m={m} len={} nonzero={nonzero} nonfinite={}",
                multi.len(),
                multi.iter().filter(|v| !v.is_finite()).count()
            );
            assert!(nonzero > 0, "m={m}: k6v4 output is all zeros");
            for r in 0..m {
                let q_row = &q_all[r * w..(r + 1) * w];
                let total = kv_seq_len - (m - 1 - r);
                let single = call(q_row, total, 1)?;
                assert_eq!(
                    &multi_bits[r * w..(r + 1) * w],
                    &bits(&single)[..],
                    "m={m} row {r} must equal a 1-row launch at total={total} (bitwise)"
                );
            }
        }
    }
    Ok(())
}
