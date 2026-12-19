//! Spec-state mirror gate (GRIM_SPEC_COMMIT_PLANE plumbing).
//!
//! A verify window runs against a mirror of the live ssm/conv state. A
//! rejected window must leave the live state bit-identical; a fully accepted
//! one must publish exactly the window's rows into it.

include!("common/qwen35_synth.rs");

use grim_models_transformer::qwen35::Qwen35LayerCache;
use grim_tensor::backend::MemoryOps as _;

fn read_f32(s: &dyn grim_tensor::BackendStorage) -> Vec<f32> {
    let r = grim_backend_rocm::device::util::as_rocm(s).expect("rocm storage");
    r.copy_to_host()
        .expect("d2h")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn cpu_state(v: &[f32]) -> Box<dyn grim_tensor::BackendStorage> {
    Box::new(grim_backend_cpu::CpuStorage::new(
        v.to_vec(),
        Shape::new(vec![v.len()]),
        DType::F32,
    ))
}

fn read_state(s: &dyn grim_tensor::BackendStorage) -> Vec<f32> {
    s.to_cpu_vec_f32().expect("host read")
}

/// Count-driven publication, CPU-only, through the real API: `begin` copies
/// live into the mirror and swaps it in, the window writes every row, and
/// `end` publishes the mirror only when the accepted count covers the window.
/// A partial count (and the `n = verify_len` mutation, one row short of
/// `verify_len + 1`) must restore the untouched pre-window state so the
/// caller can replay exactly the accepted rows from the window inputs.
#[test]
fn publication_is_count_driven_by_the_accepted_rows() {
    let cfg = tiny_cfg();
    let cpu = grim_backend_cpu::CpuDevice::new();
    let live = [1.0f32, 2.0, 3.0, 4.0];
    let window = [9.0f32, 8.0, 7.0, 6.0];

    // One m=3 window (base + 2 drafts).
    let run = |n_accept: usize| -> Vec<f32> {
        let mut c = Qwen35LayerCache::new(&cfg);
        c.ssm_state_dev = Some(cpu_state(&live));
        c.ssm_state_spec = Some(cpu_state(&[0.0; 4]));
        c.begin_spec_state(3).expect("begin");
        // The window's rows land in the mirror (the device writes these in a
        // real run; here the CPU backend stands in for it).
        let win = cpu_state(&window);
        cpu.copy_slice_range(
            c.ssm_state_dev.as_deref().unwrap(),
            0,
            win.as_ref(),
            0,
            4,
        )
        .expect("window write");
        c.end_spec_state(n_accept);
        read_state(c.ssm_state_dev.as_deref().unwrap())
    };
    // Mutation guard: `n = verify_len` (2) is one row short of the window.
    assert_eq!(run(2), live, "a count short of the window must not publish");
    assert_eq!(run(3), window, "the full window count publishes the mirror");
}

/// No open window: `end_spec_state` must be a no-op, never a swap that
/// resurrects the mirror a previous window already discarded.
#[test]
fn end_without_an_open_window_is_a_noop() {
    let cfg = tiny_cfg();
    let live = [1.0f32, 2.0, 3.0, 4.0];
    let mirror = [9.0f32, 8.0, 7.0, 6.0];
    let mut c = Qwen35LayerCache::new(&cfg);
    c.ssm_state_dev = Some(cpu_state(&live));
    c.ssm_state_spec = Some(cpu_state(&mirror));
    c.end_spec_state(0);
    assert_eq!(
        read_state(c.ssm_state_dev.as_deref().unwrap()),
        live,
        "no open window -> the live state is untouched"
    );
    assert_eq!(
        read_state(c.ssm_state_spec.as_deref().unwrap()),
        mirror,
        "no open window -> no swap"
    );
}

/// A window left open by an error must not poison the next window: `begin`
/// restores the untouched pre-window state before mirroring it, instead of
/// copying the abandoned mirror's rejected rows into live.
#[test]
fn begin_after_an_abandoned_window_restores_live_state() {
    let cfg = tiny_cfg();
    let cpu = grim_backend_cpu::CpuDevice::new();
    let live = [1.0f32, 2.0, 3.0, 4.0];
    let window = [9.0f32, 8.0, 7.0, 6.0];
    let mut c = Qwen35LayerCache::new(&cfg);
    c.ssm_state_dev = Some(cpu_state(&live));
    c.ssm_state_spec = Some(cpu_state(&[0.0; 4]));
    c.begin_spec_state(3).expect("begin");
    // The window writes the mirror, then an error returns before `end`.
    let win = cpu_state(&window);
    cpu.copy_slice_range(c.ssm_state_dev.as_deref().unwrap(), 0, win.as_ref(), 0, 4)
        .expect("window write");
    // The next window starts from the pre-window live state, not the mirror.
    c.begin_spec_state(3).expect("begin 2");
    assert_eq!(
        read_state(c.ssm_state_dev.as_deref().unwrap()),
        live,
        "the abandoned mirror must not be copied over live"
    );
}

#[test]
fn spec_state_discard_is_invisible_and_publish_keeps_rows() {
    let Some((device, dev)) = gpu_device() else {
        return;
    };
    let cfg = tiny_cfg();
    let mut c = Qwen35LayerCache::new(&cfg);
    let shape = Shape::new(vec![8]);
    let live_v: Vec<f32> = (1..=8).map(|v| v as f32).collect();
    let win_v: Vec<f32> = (9..=16).map(|v| v as f32).collect();
    let live = CoreTensorOps::from_cpu(&*dev, &live_v, &shape, DType::F32).expect("live");
    let win = CoreTensorOps::from_cpu(&*dev, &win_v, &shape, DType::F32).expect("win");
    c.ssm_state_dev = Some(live.into());
    let dev0 = grim_backend_rocm::RocmDevice::shared(0);

    // Window 1: the mirror is seeded from live, the "window" writes it, then
    // the window is REJECTED.
    c.begin_spec_state(1).expect("begin");
    assert_eq!(
        read_f32(c.ssm_state_dev.as_ref().expect("spec pointed").as_ref()),
        live_v,
        "mirror must start as a copy of live"
    );
    dev0.copy_slice_range(
        c.ssm_state_dev.as_ref().unwrap().as_ref(),
        0,
        win.as_ref(),
        0,
        8,
    )
    .expect("window write");
    c.end_spec_state(0);
    assert_eq!(
        read_f32(c.ssm_state_dev.as_ref().unwrap().as_ref()),
        live_v,
        "a rejected window must leave live state untouched"
    );

    // Window 2: same, but fully ACCEPTED - the window's rows become live.
    c.begin_spec_state(1).expect("begin 2");
    dev0.copy_slice_range(
        c.ssm_state_dev.as_ref().unwrap().as_ref(),
        0,
        win.as_ref(),
        0,
        8,
    )
    .expect("window write 2");
    c.end_spec_state(1);
    assert_eq!(
        read_f32(c.ssm_state_dev.as_ref().unwrap().as_ref()),
        win_v,
        "an accepted window must publish its rows"
    );
    let _ = device;
}
