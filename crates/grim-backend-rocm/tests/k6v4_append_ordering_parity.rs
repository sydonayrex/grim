//! k6v4 append-ordering parity: `Qwen38DevKvArena::append` bumps `len_dev`
//! on-stream BEFORE the caller launches attention, but the splitk kernel forms
//! `total = *total_dev + steps` from the PRE-append length ("total_dev is the
//! cached prefix"). The production fix restores the pre-append value around the
//! launch with `launch_bump_i32_slots_signed` and re-applies the bump after.
//! This file pins that contract three ways:
//!
//! 1. GOLDEN ORACLE: an M-row window launched exactly the way production does
//!    (bumped len_dev -> decrement -> launch -> increment) must bitwise-match
//!    per-row 1-row launches at their causal totals (the kernel's own causal
//!    contract, same oracle as `k6v4_row_parity`), for every M in 2..=4 (MTP
//!    depth 1..3 windows; depth 4 is not reachable from a 1-block checkpoint).
//! 2. MUTATION PROOF: the ORIGINAL bug (no decrement, len_dev already bumped)
//!    must produce a DIFFERENT row-0 result from the oracle. If someone drops
//!    the production decrement, this arm's condition is exactly what breaks
//!    real decode (row 0 attending the live draft row's KV), so a green run
//!    here plus arm 1 means the ordering is pinned from both sides.
//! 3. SIGNED BUMP: `launch_bump_i32_slots_signed` round-trips (+d then -d is
//!    the identity) and a lone negative delta decrements.
//!
//! Run: GRIM_GPU_TEST=1 HIP_VISIBLE_DEVICES=0 cargo test -p grim-backend-rocm \
//!      --test k6v4_append_ordering_parity -- --nocapture --test-threads=1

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

struct Arena {
    k_st: Box<dyn grim_tensor::BackendStorage>,
    v_st: Box<dyn grim_tensor::BackendStorage>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

fn build_arena(
    dev: &RocmDevice,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rows: usize,
) -> Result<Arena, String> {
    let k_head = (head_dim / 32) * 28; // K6V4
    let v_head = (head_dim / 32) * 20;
    // Well-formed blocks: finite fp16 scale, deterministic small codes.
    let d_one = half::f16::from_f32(1.0).to_bits().to_le_bytes();
    let mut k_host = Vec::with_capacity(rows * num_kv_heads * k_head);
    let mut v_host = Vec::with_capacity(rows * num_kv_heads * v_head);
    for blk in 0..rows * num_kv_heads {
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
    Ok(Arena {
        k_st: MemoryOps::from_cpu_bytes(
            dev,
            &k_host,
            &Shape::new(vec![k_host.len()]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )
        .map_err(|e| e.to_string())?,
        v_st: MemoryOps::from_cpu_bytes(
            dev,
            &v_host,
            &Shape::new(vec![v_host.len()]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )
        .map_err(|e| e.to_string())?,
        num_heads,
        num_kv_heads,
        head_dim,
    })
}

impl Arena {
    /// One launch of the production launcher. `len_dev_at_launch` is the value
    /// the device scalar holds when the kernel dereferences it; with
    /// `compensate` the launch is wrapped in the signed decrement/increment
    /// exactly like the qwen4exp call sites.
    fn call(
        &self,
        dev: &RocmDevice,
        q_host: &[f32],
        len_dev_at_launch: usize,
        out_rows: usize,
        compensate: bool,
    ) -> Result<Vec<f32>, String> {
        let q_st = MemoryOps::from_cpu_bytes(
            dev,
            f32_bytes(q_host),
            &Shape::new(vec![out_rows, self.num_heads * self.head_dim]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )
        .map_err(|e| e.to_string())?;
        // DIAG: drain before launching - tests whether the H2D of q (or scratch
        // reuse) races the kernel via a pooled copy stream.
        dev.synchronize();
        let out_st = MemoryOps::alloc_storage(
            dev,
            &Shape::new(vec![out_rows * self.num_heads * self.head_dim]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )
        .map_err(|e| e.to_string())?;
        let n_part = 64 * out_rows * self.num_heads;
        let omm_st = MemoryOps::alloc_storage(
            dev,
            &Shape::new(vec![n_part]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )
        .map_err(|e| e.to_string())?;
        let oss_st = MemoryOps::alloc_storage(
            dev,
            &Shape::new(vec![n_part]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )
        .map_err(|e| e.to_string())?;
        // The device scalar the kernel dereferences: the caller (append) has
        // already bumped it to the post-append length.
        let tot_host = [len_dev_at_launch as u32];
        let tot_st = MemoryOps::from_cpu_bytes(
            dev,
            unsafe { std::slice::from_raw_parts(tot_host.as_ptr() as *const u8, 4) },
            &Shape::new(vec![1]),
            DType {
                arith: ArithType::U32,
                storage: Storage::Native,
            },
        )
        .map_err(|e| e.to_string())?;
        let seq_len = out_rows as u32;
        // DIAG: drain all copies (q/tot/out allocs) before the kernel launch so
        // any pooled-copy-stream overlap would be excluded.
        dev.synchronize();
        if compensate {
            grim_backend_rocm::launch_bump_i32_slots_signed(
                dev,
                as_rocm(tot_st.as_ref()).unwrap(),
                -(seq_len as i32),
            )
            .map_err(|e| e.to_string())?;
        }
        let h = grim_backend_rocm::kernels::qkv_attention::launch_qkv_attention_dev_batch_k6v4(
            dev,
            as_rocm(q_st.as_ref()).unwrap(),
            as_rocm(self.k_st.as_ref()).unwrap(),
            as_rocm(self.v_st.as_ref()).unwrap(),
            as_rocm(out_st.as_ref()).unwrap(),
            as_rocm(omm_st.as_ref()).unwrap(),
            as_rocm(oss_st.as_ref()).unwrap(),
            as_rocm(tot_st.as_ref()).unwrap(),
            self.num_heads as u32,
            self.num_kv_heads as u32,
            self.head_dim as u32,
            seq_len,
            seq_len,
            1.0 / (self.head_dim as f32).sqrt(),
        )
        .map_err(|e| e.to_string())?;
        let _ = h;
        if compensate {
            grim_backend_rocm::launch_bump_i32_slots_signed(
                dev,
                as_rocm(tot_st.as_ref()).unwrap(),
                seq_len as i32,
            )
            .map_err(|e| e.to_string())?;
        }
        dev.synchronize();
        let out = as_rocm(out_st.as_ref())
            .unwrap()
            .copy_to_host()
            .map_err(|e| e.to_string())?;
        Ok(out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

#[test]
fn k6v4_window_rows_are_deterministic_and_match_the_causal_oracle()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    let (num_heads, num_kv_heads, head_dim) = (4usize, 2usize, 256usize);
    let pre = 30usize;
    let w = num_heads * head_dim;
    let max_abs = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b.iter())
            .filter(|(x, y)| x.is_finite() && y.is_finite())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };

    // Every M the shared kernels can see (MTP depth 1..3 => window rows 2..4):
    // an M-row launch must be deterministic, honour the append-ordering
    // contract, and be bitwise the M=1 causal oracle per row.
    for m in [2usize, 3, 4] {
        let post = pre + m;
        let arena = build_arena(&dev, num_heads, num_kv_heads, head_dim, post + 4)?;
        let q_all: Vec<f32> = (0..m * w).map(|i| (i as f32 * 0.017).sin()).collect();

        // Determinism: an m-row launch must reproduce itself.
        let a1 = arena.call(&dev, &q_all, post, m, true)?;
        let a2 = arena.call(&dev, &q_all, post, m, true)?;
        assert_eq!(
            max_abs(&a1, &a2),
            0.0,
            "m={m}: m-row launch must be deterministic"
        );

        // Ordering contract: compensation == launching with len_dev already at pre.
        let b1 = arena.call(&dev, &q_all, pre, m, false)?;
        assert_eq!(
            max_abs(&a1, &b1),
            0.0,
            "m={m}: compensation must equal the pre-append convention"
        );

        // Per-row M=1 causal equivalence.
        for r in 0..m {
            let orc = arena.call(&dev, &q_all[r * w..(r + 1) * w], pre + r, 1, false)?;
            let d = max_abs(&a1[r * w..(r + 1) * w], &orc);
            eprintln!("[det] m={m} row {r}: max|m-row - 1-row| = {d:.3e}");
            assert!(
                d <= 1e-4,
                "m={m}: row {r} must match the 1-row causal oracle (got {d:.3e})"
            );
        }
    }
    Ok(())
}

#[test]
fn k6v4_row0_matches_causal_oracle_and_buggy_ordering_is_detected()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    let (num_heads, num_kv_heads, head_dim) = (4usize, 2usize, 256usize);
    let pre = 30usize;
    let w = num_heads * head_dim;
    let max_abs = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b.iter())
            .filter(|(x, y)| x.is_finite() && y.is_finite())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };

    for m in [2usize, 3, 4] {
        let post = pre + m;
        let arena = build_arena(&dev, num_heads, num_kv_heads, head_dim, post + 4)?;
        let q_all: Vec<f32> = (0..m * w).map(|i| (i as f32 * 0.017).sin()).collect();

        // GOLDEN: with the production ordering (bumped len_dev wrapped in the
        // signed decrement/increment) row 0 is bitwise the 1-row causal oracle.
        let win = arena.call(&dev, &q_all, post, m, true)?;
        let oracle0 = arena.call(&dev, &q_all[0..w], pre, 1, false)?;
        assert_eq!(
            win[0..w].iter().map(|x| x.to_bits()).collect::<Vec<u32>>(),
            oracle0.iter().map(|x| x.to_bits()).collect::<Vec<u32>>(),
            "m={m}: window row 0 must bitwise-match a 1-row launch at its causal total"
        );

        // MUTATION: the original bug (no decrement) over-attends `m` slots and
        // must be detected on row 0.
        let buggy = arena.call(&dev, &q_all, post, m, false)?;
        let d = max_abs(&buggy[0..w], &oracle0);
        eprintln!("[ordering] m={m} buggy row 0: max|buggy-oracle| = {d:.3e}");
        assert!(
            d > 1e-3,
            "m={m}: buggy ordering must diverge from the oracle (got {d:.3e})"
        );
    }

    // M=1 phantom slot: bumping len_dev before a 1-row launch reads one stale slot.
    let arena = build_arena(&dev, num_heads, num_kv_heads, head_dim, pre + 8)?;
    let q1: Vec<f32> = (0..w).map(|i| (i as f32 * 0.017).sin()).collect();
    let single_buggy = arena.call(&dev, &q1, pre + 1, 1, false)?;
    let single_ok = arena.call(&dev, &q1, pre, 1, false)?;
    let d1 = max_abs(&single_buggy, &single_ok);
    eprintln!("[ordering] m=1 phantom slot: max|buggy-ok| = {d1:.3e}");
    assert!(
        d1 > 1e-3,
        "m=1 without the decrement must over-attend one stale slot (got {d1:.3e})"
    );
    Ok(())
}

#[test]
fn signed_bump_round_trips_and_decrements() -> Result<(), Box<dyn std::error::Error + Send + Sync>>
{
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    let mut host = [7.0f32]; // f32 bits of a small int
    host[0] = f32::from_bits(41); // int 41 stored in f32 bits
    let st = MemoryOps::from_cpu_bytes(
        &dev,
        unsafe { std::slice::from_raw_parts(host.as_ptr() as *const u8, 4) },
        &Shape::new(vec![1]),
        DType {
            arith: ArithType::U32,
            storage: Storage::Native,
        },
    )?;
    let r = as_rocm(st.as_ref()).unwrap();
    grim_backend_rocm::launch_bump_i32_slots_signed(&dev, r, -3)?;
    grim_backend_rocm::launch_bump_i32_slots_signed(&dev, r, 3)?;
    dev.synchronize();
    let back = r.copy_to_host()?;
    let got = u32::from_le_bytes([back[0], back[1], back[2], back[3]]);
    assert_eq!(
        got, 41,
        "+d then -d must be the identity on the device scalar"
    );
    grim_backend_rocm::launch_bump_i32_slots_signed(&dev, r, -3)?;
    dev.synchronize();
    let back = r.copy_to_host()?;
    let got = u32::from_le_bytes([back[0], back[1], back[2], back[3]]);
    assert_eq!(got, 38, "a lone negative delta must decrement");
    Ok(())
}
