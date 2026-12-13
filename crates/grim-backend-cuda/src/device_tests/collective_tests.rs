//! CP-8 collective tests: `all_reduce` and `comm_fuse_reduce` on `CudaDevice`.
//!
//! Environment limitation: this host has a single GPU, so a real multi-rank
//! NCCL loopback cannot run (NCCL rejects two ranks bound to the same device).
//! Coverage is therefore: world_size = 1 identity, single-rank NCCL (only with
//! the `nccl` feature), and the host-staged fan-in with two simulated buffers
//! (including a two-rank exchange through the shared host-staging ring).

use super::common::dequant_test_device;
use crate::device::cuda_device::CudaDevice;
use crate::device::parallel_comm::{CommBackendType, HostStagingRing, ParallelCommunicator};
use crate::memory::storage::CudaStorage;
use grim_tensor::backend::{CollectiveOps, ScytheLink, ScythePlacement};
use grim_tensor::dtype::DType;
use grim_tensor::{BackendStorage, CoreTensorOps, MemoryOps, Shape};
use std::sync::Arc;

/// A device that is not shared through the pooled-device table, so a
/// communicator attached by one test cannot leak into tests running in
/// parallel.
fn isolated_device() -> Option<CudaDevice> {
    let base = dequant_test_device()?;
    CudaDevice::with_private_stream(base.ordinal).ok()
}

fn as_cuda_storage(s: &dyn BackendStorage) -> &CudaStorage {
    s.as_any()
        .downcast_ref::<CudaStorage>()
        .expect("expected CudaStorage")
}

fn assert_close(label: &str, actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{label}[{i}]: got {a}, want {e} (|diff| = {} > {tol})",
            (a - e).abs()
        );
    }
}

#[test]
fn test_cuda_all_reduce_world_size_one_identity() {
    let Some(dev) = isolated_device() else {
        return;
    };
    let shape = Shape::new(vec![2, 3]);
    let data = vec![1.5f32, -2.0, 0.25, 7.0, -0.5, 3.25];
    let x = dev.from_cpu(&data, &shape, DType::F32).unwrap();

    // No communicator attached: world_size = 1, the reduce is a no-op but the
    // buffer contents still come back through the output.
    let (out, h) = dev.all_reduce(&[x.as_ref()], "sum").unwrap();
    h.synchronize().unwrap();
    assert_eq!(out.shape().dims(), &[2, 3]);
    assert_eq!(out.to_cpu_vec_f32().unwrap(), data);

    // The identity path still validates its inputs.
    assert!(dev.all_reduce(&[], "sum").is_err(), "empty input list");
    assert!(
        dev.all_reduce(&[x.as_ref()], "max").is_err(),
        "unsupported op"
    );
    let flat = dev
        .from_cpu(&vec![0.0f32; 6], &Shape::new(vec![6]), DType::F32)
        .unwrap();
    assert!(
        dev.all_reduce(&[x.as_ref(), flat.as_ref()], "sum").is_err(),
        "shape mismatch between inputs"
    );

    // F16 payloads are preserved bit-exactly on the identity path.
    let f16_bits: [u16; 4] = [0x0000, 0x3C00, 0x4000, 0xC000];
    let f16_bytes: Vec<u8> = f16_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let f16 = dev
        .from_cpu_bytes(&f16_bytes, &Shape::new(vec![4]), DType::F16)
        .unwrap();
    let (out16, h) = dev.all_reduce(&[f16.as_ref()], "sum").unwrap();
    h.synchronize().unwrap();
    assert_eq!(
        as_cuda_storage(out16.as_ref())
            .copy_to_host_raw_bytes()
            .unwrap(),
        f16_bytes
    );
}

#[test]
fn test_cuda_all_reduce_host_staged_sums_two_buffers() {
    let Some(dev) = isolated_device() else {
        return;
    };
    let shape = Shape::new(vec![4]);
    let a_data = vec![1.0f32, -2.0, 3.5, 0.0];
    let b_data = vec![0.5f32, 2.0, -1.5, 4.0];
    let a = dev.from_cpu(&a_data, &shape, DType::F32).unwrap();
    let b = dev.from_cpu(&b_data, &shape, DType::F32).unwrap();

    // No communicator: the fan-in of the two shards is host-staged (D2H, sum
    // in f32, H2D) and the rank reduce is a no-op.
    let (out, h) = dev.all_reduce(&[a.as_ref(), b.as_ref()], "sum").unwrap();
    h.synchronize().unwrap();
    let want: Vec<f32> = a_data
        .iter()
        .zip(b_data.iter())
        .map(|(x, y)| x + y)
        .collect();
    assert_close(
        "all_reduce two buffers",
        &out.to_cpu_vec_f32().unwrap(),
        &want,
        0.0,
    );

    // F16 shards are widened for the sum and narrowed back on upload.
    let f16_one = half::f16::from_f32(1.5).to_bits().to_le_bytes();
    let f16_two = half::f16::from_f32(2.25).to_bits().to_le_bytes();
    let f16_half = half::f16::from_f32(0.5).to_bits().to_le_bytes();
    let f16_quarter = half::f16::from_f32(0.25).to_bits().to_le_bytes();
    let mut x16_bytes = Vec::new();
    x16_bytes.extend_from_slice(&f16_one);
    x16_bytes.extend_from_slice(&f16_two);
    let mut y16_bytes = Vec::new();
    y16_bytes.extend_from_slice(&f16_half);
    y16_bytes.extend_from_slice(&f16_quarter);
    let x16 = dev
        .from_cpu_bytes(&x16_bytes, &Shape::new(vec![2]), DType::F16)
        .unwrap();
    let y16 = dev
        .from_cpu_bytes(&y16_bytes, &Shape::new(vec![2]), DType::F16)
        .unwrap();
    let (sum16, h) = dev
        .all_reduce(&[x16.as_ref(), y16.as_ref()], "sum")
        .unwrap();
    h.synchronize().unwrap();
    let raw16 = as_cuda_storage(sum16.as_ref())
        .copy_to_host_raw_bytes()
        .unwrap();
    let want16: Vec<u8> = [2.0f32, 2.5]
        .iter()
        .flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
        .collect();
    assert_eq!(raw16, want16, "F16 host-staged sum");
}

/// Simulates a second rank through the shared host-staging ring: rank 1's slot
/// is pre-published, so a single rank-0 `all_reduce` call must sum both shards.
/// This is a host-level exchange, not a multi-rank GPU loopback.
#[test]
fn test_cuda_all_reduce_host_staging_ring_simulates_rank() {
    let Some(dev) = isolated_device() else {
        return;
    };
    let ring = Arc::new(HostStagingRing::new(2));
    ring.buffer(1)
        .lock()
        .unwrap()
        .extend_from_slice(&[10.0, 20.0, 30.0, 40.0]);
    let comm = Arc::new(
        ParallelCommunicator::with_shared_staging(0, 2, vec![dev.ordinal, dev.ordinal], ring)
            .unwrap(),
    );
    assert_eq!(comm.backend, CommBackendType::SharedHostStaging);
    dev.set_parallel_comm(Some(comm));

    let data = vec![1.0f32, 2.0, 3.0, 4.0];
    let x = dev
        .from_cpu(&data, &Shape::new(vec![4]), DType::F32)
        .unwrap();
    let (out, h) = dev.all_reduce(&[x.as_ref()], "sum").unwrap();
    h.synchronize().unwrap();
    assert_eq!(out.to_cpu_vec_f32().unwrap(), vec![11.0, 22.0, 33.0, 44.0]);

    dev.set_parallel_comm(None);
}

#[test]
fn test_cuda_comm_fuse_reduce_matches_unfused_composition() {
    let Some(dev) = isolated_device() else {
        return;
    };
    // Two rank shards of a [2, 5] output: rank 0 owns columns 0..2, rank 1 2..5.
    let m = 2usize;
    let n_total = 5usize;
    let p0 = vec![1.0f32, 2.0, 3.0, 4.0];
    let p1 = vec![5.0f32, 6.0, 7.0, 8.0, 9.0, 10.0];
    let s0 = dev
        .from_cpu(&p0, &Shape::new(vec![m, 2]), DType::F32)
        .unwrap();
    let s1 = dev
        .from_cpu(&p1, &Shape::new(vec![m, 3]), DType::F32)
        .unwrap();
    let placement = ScythePlacement {
        ranks: vec![0, 1],
        partition: vec![0.5, 0.5],
        routes: vec![ScytheLink::Host; 4],
    };

    let got = dev
        .comm_fuse_reduce(&[(s0.as_ref(), &placement), (s1.as_ref(), &placement)])
        .unwrap();
    assert_eq!(got.shape().dims(), &[m, n_total]);
    let got_host = got.to_cpu_vec_f32().unwrap();

    // Independent CPU reference: column-disjoint assembly.
    let mut want = vec![0.0f32; m * n_total];
    for row in 0..m {
        for col in 0..2 {
            want[row * n_total + col] = p0[row * 2 + col];
        }
        for col in 0..3 {
            want[row * n_total + 2 + col] = p1[row * 3 + col];
        }
    }
    assert_close("comm_fuse assembly", &got_host, &want, 0.0);

    // Unfused composition: assemble on device, then all_reduce (world_size 1).
    let assembled = dev
        .from_cpu(&want, &Shape::new(vec![m, n_total]), DType::F32)
        .unwrap();
    let (unfused, h) = dev.all_reduce(&[assembled.as_ref()], "sum").unwrap();
    h.synchronize().unwrap();
    assert_close(
        "comm_fuse vs unfused",
        &got_host,
        &unfused.to_cpu_vec_f32().unwrap(),
        0.0,
    );

    // Malformed partial sets are rejected.
    assert!(dev.comm_fuse_reduce(&[]).is_err());
    let vector = dev.from_cpu(&p0, &Shape::new(vec![4]), DType::F32).unwrap();
    assert!(
        dev.comm_fuse_reduce(&[(vector.as_ref(), &placement)])
            .is_err(),
        "non-2-D partial"
    );
    let row_mismatch = dev
        .from_cpu(&p1, &Shape::new(vec![3, 2]), DType::F32)
        .unwrap();
    assert!(
        dev.comm_fuse_reduce(&[
            (s0.as_ref(), &placement),
            (row_mismatch.as_ref(), &placement)
        ])
        .is_err(),
        "row-count mismatch"
    );
}

/// Single-rank NCCL: proves the NCCL binding end to end (`ncclGetUniqueId`,
/// `ncclCommInitRank`, `ncclAllReduce`) on the one available GPU. Multi-rank
/// NCCL loopback cannot run here because NCCL rejects duplicate devices.
#[cfg(feature = "nccl")]
#[test]
fn test_cuda_all_reduce_single_rank_nccl() {
    let Some(dev) = isolated_device() else {
        return;
    };
    let id = match crate::nccl::UniqueId::new() {
        Ok(id) => id,
        Err(e) => {
            eprintln!("skipping single-rank NCCL test: {e}");
            return;
        }
    };
    let comm = match crate::nccl::CudaComm::new(1, id, 0) {
        Ok(comm) => comm,
        Err(e) => {
            eprintln!("skipping single-rank NCCL test: {e}");
            return;
        }
    };
    let parallel =
        Arc::new(ParallelCommunicator::with_nccl(0, 1, vec![dev.ordinal], Arc::new(comm)).unwrap());
    assert_eq!(parallel.backend, CommBackendType::Nccl);
    dev.set_parallel_comm(Some(parallel));

    let shape = Shape::new(vec![8]);
    let data: Vec<f32> = (0..8).map(|i| i as f32 - 4.0).collect();
    let x = dev.from_cpu(&data, &shape, DType::F32).unwrap();
    let (out, h) = dev.all_reduce(&[x.as_ref()], "sum").unwrap();
    h.synchronize().unwrap();
    assert_eq!(
        out.to_cpu_vec_f32().unwrap(),
        data,
        "world_size = 1 NCCL all-reduce must be an identity"
    );

    dev.set_parallel_comm(None);
}
