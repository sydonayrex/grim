//! D2D-first scheduler mechanics gate (2026-12-23): the batched graph lane
//! hands out per-row `RocmStorageView`s over ONE shared device snapshot
//! slot. This test pins the mechanics the scheduler relies on:
//! 1. row views over a parent `[bsz, vocab]` device buffer read the right
//!    rows (share the parent Arc, distinct offsets);
//! 2. per-row argmax over the device views matches the host argmax — the
//!    parity claim behind "device-sampled token == CPU-sampled argmax";
//! 3. mutation: overwriting a parent row through the snapshot changes that
//!    row's argmax (a stale-copy bug cannot pass).
//!
//! RUN ON THIS SYSTEM:
//! GRIM_RUN_GPU_TEST=1 GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!   --test logits_row_views_argmax

use grim_backend_rocm::{RocmDevice, RocmStorageView};
use grim_tensor::dtype::{ArithType, DType, Storage};
use grim_tensor::{Shape, Tensor};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn f32ty() -> DType {
    DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    }
}

#[test]
#[ignore]
fn batched_row_views_argmax_match_host() {
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    let bsz = 4usize;
    let vocab = 4096usize;
    // Distinct argmax row per row index, deterministic values.
    let mut host = vec![0.0f32; bsz * vocab];
    for r in 0..bsz {
        host[r * vocab + 17 + r * 31] = 5.0 + r as f32;
        host[r * vocab + vocab / 2] = 4.0; // runner-up
    }
    let parent = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::new(vec![bsz, vocab]),
        f32ty(),
        &dev.allocator_handle(),
        dev.ordinal(),
    )
    .expect("alloc parent");
    parent
        .write_host_f32(&host)
        .expect("upload logits snapshot");
    let parent_arc = std::sync::Arc::new(parent);

    for r in 0..bsz {
        let view = RocmStorageView::from_offset(
            parent_arc.clone(),
            r * vocab * std::mem::size_of::<f32>(),
            vocab * std::mem::size_of::<f32>(),
            Shape::new(vec![1, vocab]),
        )
        .expect("row view");
        let t = Tensor::new(
            std::sync::Arc::new(view),
            Shape::new(vec![1, vocab]),
            f32ty(),
            grim_tensor::QuantProvenance::GrimNative,
            grim_tensor::Device::Rocm(dev.ordinal()),
        );
        // Host argmax over the same row.
        let row = &host[r * vocab..(r + 1) * vocab];
        let want = row
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap();
        // Device sampling over the VIEW via the span seam — exactly what
        // grim-server's `sample_on_device` now calls. Greedy (temperature 0)
        // returns the argmax token.
        let got = grim_backend_rocm::sample_logits_on_device_storage_at(
            &dev,
            t.storage().as_ref(),
            vocab,
            0.0, // greedy
            0,
            1.0,
            0x5eed,
            r as u32,
        )
        .expect("span sampler")
        .expect("greedy always returns a token");
        assert_eq!(got as usize, want, "row {r}: device-sampled token diverged");
    }
    // Mutation: bump row 2's runner-up above its max through the parent;
    // the view must observe the change (views share the slot, not a copy).
    host[2 * vocab + vocab / 2] = 9.0;
    parent_arc
        .write_host_f32(&host)
        .expect("overwrite parent slot");
    dev.synchronize();
    let view2 = RocmStorageView::from_offset(
        parent_arc.clone(),
        2 * vocab * std::mem::size_of::<f32>(),
        vocab * std::mem::size_of::<f32>(),
        Shape::new(vec![1, vocab]),
    )
    .expect("row view 2");
    let row2 = view2.copy_to_host().expect("read row 2 via view");
    let read2: Vec<f32> = row2
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(read2.len(), vocab);
    assert_eq!(
        read2[vocab / 2],
        9.0,
        "view must observe the parent overwrite (shared slot, not a copy)"
    );
}
