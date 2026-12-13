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
    c.begin_spec_state().expect("begin");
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
    c.end_spec_state(false);
    assert_eq!(
        read_f32(c.ssm_state_dev.as_ref().unwrap().as_ref()),
        live_v,
        "a rejected window must leave live state untouched"
    );

    // Window 2: same, but fully ACCEPTED - the window's rows become live.
    c.begin_spec_state().expect("begin 2");
    dev0.copy_slice_range(
        c.ssm_state_dev.as_ref().unwrap().as_ref(),
        0,
        win.as_ref(),
        0,
        8,
    )
    .expect("window write 2");
    c.end_spec_state(true);
    assert_eq!(
        read_f32(c.ssm_state_dev.as_ref().unwrap().as_ref()),
        win_v,
        "an accepted window must publish its rows"
    );
    let _ = device;
}
