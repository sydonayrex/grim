//! Device arena bookkeeping for the Qwen4 KV cache: layout selection, packed
//! growth, and host/device length agreement across runs.
//!
//! The split-K attention kernel reads its KV bound from `len_dev` (`total =
//! *total_dev + steps`), so a host length that disagrees with `len_dev` - or a
//! packed arena that did not grow when the host thought it had - is exactly the
//! class that turns into an out-of-bounds read instead of a wrong number.
//!
//! RUN: GRIM_GPU_TEST=1 cargo test -p grim-models-transformer \
//!      --test qwen4_arena_kv_window -- --nocapture

use grim_backend_cpu::cpu_tensor;
use grim_models_transformer::qwen4exp_flash_next::Qwen38DevKvArena;
use grim_tensor::{Device, Shape};

const N_KV: usize = 2;
const HEAD_DIM: usize = 256;
const ROW_DIM: usize = N_KV * HEAD_DIM;

fn gpu() -> bool {
    grim_backend_rocm::gpu_test_enabled()
}

/// The packed-layout tests assume the default layout; the `GRIM_QSA_KV_F32`
/// debug override deliberately selects the dense one.
fn packed() -> bool {
    matches!(
        std::env::var("GRIM_QSA_KV_F32").as_deref(),
        Err(_) | Ok("0" | "false" | "off")
    )
}

fn dev_tensor(dev: &Device, rows: usize, val: f32) -> grim_tensor::Tensor {
    grim_nn::modules::move_to_device(
        &cpu_tensor(vec![val; rows * ROW_DIM], Shape::new(vec![rows, ROW_DIM])),
        dev,
    )
    .expect("move to device")
}

/// The arena length the attention kernels read: `len_dev` is an f32-typed
/// tensor holding i32 bits, so read raw bytes, not `to_vec_f32`.
fn dev_len(arena: &Qwen38DevKvArena) -> i32 {
    let r = arena
        .len_dev
        .storage()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .expect("len_dev is RocmStorage");
    let b = r.copy_to_host().expect("len_dev D2H");
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[test]
fn k8v4_arena_is_896_bytes_per_token() {
    if !gpu() || !packed() {
        eprintln!("[SKIP] requires GPU and the default packed layout");
        return;
    }
    let dev = Device::Rocm(0);
    let arena = Qwen38DevKvArena::new_empty(&dev, ROW_DIM, N_KV, HEAD_DIM).expect("arena");
    assert!(arena.k_k8.is_some(), "256-wide head selects K8V4");
    // K: n_kv * (hd/32) * 36 + V: n_kv * (hd/32) * 20 = 896 at Qwen4 geometry.
    let kk = arena.k_k8.as_ref().expect("packed k");
    let vv = arena.v_v4.as_ref().expect("packed v");
    assert_eq!((kk.shape().elem_count() + vv.shape().elem_count()) / arena.cap, 896);
    assert_eq!(kk.shape().elem_count(), arena.cap * N_KV * (HEAD_DIM / 32) * 36);
    assert_eq!(vv.shape().elem_count(), arena.cap * N_KV * (HEAD_DIM / 32) * 20);
}

#[test]
fn packed_growth_keeps_the_k8v4_layout_and_the_device_length() {
    if !gpu() || !packed() {
        eprintln!("[SKIP] requires GPU and the default packed layout");
        return;
    }
    let dev = Device::Rocm(0);
    let rocm = grim_backend_rocm::RocmDevice::shared(0);
    let mut arena = Qwen38DevKvArena::new_empty(&dev, ROW_DIM, N_KV, HEAD_DIM).expect("arena");
    let cap0 = arena.cap;
    let rows = cap0 + 1;
    let k = dev_tensor(&dev, rows, 0.25);
    arena
        .append(&k, &k, rows)
        .expect("append past the initial cap");
    rocm.synchronize();
    assert!(arena.cap > cap0, "append past cap must grow the arena");
    assert_eq!(arena.len, rows);
    assert_eq!(dev_len(&arena), rows as i32, "len_dev must follow the host length");
    let kk = arena.k_k8.as_ref().expect("still K8V4 after growth");
    let vv = arena.v_v4.as_ref().expect("still K8V4 after growth");
    assert_eq!(kk.shape().elem_count(), arena.cap * N_KV * (HEAD_DIM / 32) * 36);
    assert_eq!(vv.shape().elem_count(), arena.cap * N_KV * (HEAD_DIM / 32) * 20);
}

/// Two requests in one process: the second arena must start at zero instead of
/// inheriting the first run's device length (which would make the split-K
/// kernel read rows the second arena never wrote).
#[test]
fn multi_run_arena_starts_from_zero() {
    if !gpu() {
        eprintln!("[SKIP] requires GPU");
        return;
    }
    let dev = Device::Rocm(0);
    let rocm = grim_backend_rocm::RocmDevice::shared(0);
    {
        let mut a = Qwen38DevKvArena::new_empty(&dev, ROW_DIM, N_KV, HEAD_DIM).expect("arena");
        for i in 1..=3 {
            let k = dev_tensor(&dev, 1, i as f32);
            a.append(&k, &k, 1).expect("append");
            assert_eq!(a.len, i);
            assert_eq!(dev_len(&a), i as i32, "host/device length diverge after append");
        }
        rocm.synchronize();
    }
    let mut b = Qwen38DevKvArena::new_empty(&dev, ROW_DIM, N_KV, HEAD_DIM).expect("arena");
    assert_eq!(b.len, 0, "fresh arena inherits a host length");
    let k = dev_tensor(&dev, 1, 9.0);
    b.append(&k, &k, 1).expect("append");
    rocm.synchronize();
    assert_eq!(b.len, 1);
    assert_eq!(dev_len(&b), 1, "second run inherits a stale device length");
}
