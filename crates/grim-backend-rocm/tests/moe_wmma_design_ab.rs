//! Design fork benchmark for an in-kernel WMMA MoE grouped kernel.
//!
//! The activated intermediate `act[inter x tokens]` is too large for LDS, so
//! two designs are possible:
//!   A) act stays in LDS with bounded token tiles, and each block owning a
//!      slice of hidden rows RECOMPUTES gate/up for its j chunk. The gate/up
//!      GEMM is paid `hidden / (warps * 16)` times.
//!   B) act goes to scratch (global), written once and re-read by the down
//!      phase.
//! Rather than write two full kernels first, this measures their dominant
//! terms with the real GEMM dispatch: one gate/up GEMM, one down GEMM, and
//! the act round-trip, then reports both variants' modeled time.
//!
//! Gated on `GRIM_GPU_TEST=1`; prints the table.

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::as_rocm;
use grim_backend_rocm::device::compute::bench::time_batched_ms;
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

#[test]
fn wmma_moe_design_fork_bench() -> Result<(), String> {
    use grim_backend_rocm::autotune::GemmOp;
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let f32ty = DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    // One 16-token expert tile at a standard MoE size.
    let (tokens, hidden, inter) = (16usize, 4096usize, 4096usize);
    let alloc = |shape: Vec<usize>| {
        MemoryOps::alloc_storage(&dev, &Shape::new(shape), f32ty.clone())
            .expect("alloc")
    };
    let act = alloc(vec![tokens, hidden]);
    let gw = alloc(vec![inter, hidden]);
    let uw = alloc(vec![inter, hidden]);
    let mid = alloc(vec![tokens, inter]);
    let dw = alloc(vec![hidden, inter]);
    let out = alloc(vec![tokens, hidden]);
    let copy_dst = alloc(vec![tokens, inter]);
    let mid_r = as_rocm(mid.as_ref()).unwrap();
    let out_r = as_rocm(out.as_ref()).unwrap();
    let (src_r, dst_r) = (
        as_rocm(mid.as_ref()).unwrap(),
        as_rocm(copy_dst.as_ref()).unwrap(),
    );

    // Warm up every route so no JIT/module load lands in the timed window.
    dev.matmul_op_into(act.as_ref(), gw.as_ref(), mid_r, GemmOp::Ffn)
        .expect("warm gate");
    dev.matmul_op_into(act.as_ref(), uw.as_ref(), mid_r, GemmOp::Ffn)
        .expect("warm up");
    dev.matmul_op_into(mid.as_ref(), dw.as_ref(), out_r, GemmOp::Ffn)
        .expect("warm down");
    dev.copy_bytes_into(dst_r, 0, src_r, 0, tokens * inter * 4)
        .expect("warm copy");
    dev.synchronize();

    let gate_up_ms = time_batched_ms(&dev, 20, || {
        dev.matmul_op_into(act.as_ref(), gw.as_ref(), mid_r, GemmOp::Ffn)
            .expect("gate");
        dev.matmul_op_into(act.as_ref(), uw.as_ref(), mid_r, GemmOp::Ffn)
            .expect("up");
    })
    .map_err(|e| e.to_string())?;
    let down_ms = time_batched_ms(&dev, 20, || {
        dev.matmul_op_into(mid.as_ref(), dw.as_ref(), out_r, GemmOp::Ffn)
            .expect("down");
    })
    .map_err(|e| e.to_string())?;
    // The act round-trip: inter x tokens x 4 B, written and read once.
    let act_bytes = tokens * inter * 4;
    let copy_ms = time_batched_ms(&dev, 20, || {
        dev.copy_bytes_into(dst_r, 0, src_r, 0, act_bytes)
            .expect("copy");
    })
    .map_err(|e| e.to_string())?;

    println!("[fork] gate/up {gate_up_ms:.4} ms | down {down_ms:.4} ms | act copy {copy_ms:.4} ms ({act_bytes} B)");
    println!("[fork] variant B (act in scratch) = gate/up + copy*2 + down");
    for warps in [2usize, 4, 8] {
        let recompute = hidden / (warps * 16);
        let a_ms = gate_up_ms * recompute as f64 + down_ms;
        // down_ms already reads act from global, so B adds only the write.
    let b_ms = gate_up_ms + copy_ms + down_ms;
        println!(
            "[fork] warps={warps}: A (LDS + recompute x{recompute}) {a_ms:.4} ms | B (scratch) {b_ms:.4} ms | B/A {:.3}x",
            b_ms / a_ms
        );
    }
    Ok(())
}
