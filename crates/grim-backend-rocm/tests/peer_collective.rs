//! 2-device gate for the in-process peer collective
//! (`grim_backend_rocm::peer_collective`).
//!
//! Both ranks run concurrently in threads, exactly as the training worker
//! dispatches them, and every rank checks the reduced buffer bitwise against
//! a host oracle that replicates the primitive's f32 rounding.

use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_tensor::backend::BackendStorage;
use grim_tensor::{CoreTensorOps, DType, Shape};

fn gpu_device(ordinal: usize) -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    std::panic::catch_unwind(|| RocmDevice::try_new(ordinal).expect("RocmDevice::try_new")).ok()
}

fn f32_from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Exact weighted 2-rank all-reduce over peer memory, bitwise vs the host
/// oracle on BOTH ranks, for a long buffer, a single element and a [1, 0]
/// weighting.
#[test]
#[ignore]
fn peer_allreduce_weighted_matches_host_oracle_bitwise() {
    let Some(dev_a) = gpu_device(0) else {
        eprintln!("[SKIP] no GPU 0");
        return;
    };
    let Some(dev_b) = gpu_device(1) else {
        eprintln!("[SKIP] no GPU 1");
        return;
    };
    if dev_a.ordinal() == dev_b.ordinal() {
        eprintln!("[SKIP] same device, need 2 GPUs");
        return;
    }
    let devices = [dev_a, dev_b];

    for (n, weights) in [
        (1000usize, [0.75f32, 0.25f32]),
        (1usize, [0.5f32, 0.5f32]),
        (37usize, [1.0f32, 0.0f32]),
    ] {
        // Per-rank gradients with distinct deterministic patterns.
        let grads: Vec<Vec<f32>> = (0..2)
            .map(|rank| {
                (0..n)
                    .map(|i| ((i * 37 + rank * 11) % 101) as f32 * 0.01 - 0.5)
                    .collect()
            })
            .collect();
        let shape = Shape::new(vec![n]);
        let storages: Vec<Box<dyn BackendStorage>> = (0..2)
            .map(|rank| {
                devices[rank]
                    .from_cpu(&grads[rank], &shape, DType::F32)
                    .expect("upload gradient")
            })
            .collect();
        let mut scratches: Vec<Box<dyn BackendStorage>> = (0..2)
            .map(|rank| {
                devices[rank]
                    .from_cpu(&vec![0.0f32; n], &shape, DType::F32)
                    .expect("allocate scratch")
            })
            .collect();

        let barrier = std::sync::Barrier::new(2);
        let results: Vec<Vec<f32>> = std::thread::scope(|scope| {
            let handles: Vec<_> = storages
                .iter()
                .zip(scratches.iter_mut())
                .enumerate()
                .map(|(rank, (storage, scratch_box))| {
                    let barrier = &barrier;
                    let dev = &devices[rank];
                    let peer_box = &storages[1 - rank];
                    scope.spawn(move || {
                        let local = storage
                            .as_ref()
                            .as_any()
                            .downcast_ref::<RocmStorage>()
                            .expect("local storage");
                        let peer = peer_box
                            .as_ref()
                            .as_any()
                            .downcast_ref::<RocmStorage>()
                            .expect("peer storage");
                        let scratch = scratch_box
                            .as_any_mut()
                            .expect("scratch any")
                            .downcast_mut::<RocmStorage>()
                            .expect("scratch storage");
                        // The local grad must be fully written before any read.
                        dev.synchronize();
                        barrier.wait();
                        let out = grim_backend_rocm::peer_collective::all_reduce_weighted_2rank(
                            dev,
                            local,
                            peer,
                            scratch,
                            weights[rank],
                            weights[1 - rank],
                        )
                        .expect("peer all-reduce");
                        dev.synchronize();
                        f32_from_bytes(&out.copy_to_host().expect("read back"))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("rank thread"))
                .collect()
        });

        // Host oracle: exactly two f32 multiplies and one f32 add, the same
        // rounding sequence the primitive performs.
        let expected: Vec<f32> = (0..n)
            .map(|i| {
                let t0 = weights[0] * grads[0][i];
                let t1 = weights[1] * grads[1][i];
                t0 + t1
            })
            .collect();
        for (rank, got) in results.iter().enumerate() {
            assert_eq!(got.len(), expected.len(), "n={n} rank {rank}");
            for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "n={n} rank {rank} idx {i}: got {g} want {e}"
                );
            }
        }
        eprintln!("[peer-collective] n={n} weights={weights:?} bitwise exact on both ranks");
    }
}
