//! B1 (plans/MTP-audit-im.md): a deterministic (point-mass) draft carries no
//! draft logits, so sampled windows were pinned to the host point-mass route
//! and copied the whole target window to the host. The route now may send
//! them to the device verifier, but only when the device is ready: the
//! kernel applies NO sampler transform, so any active transform (the CLI
//! default is T=0.7, rp=1.1) must keep the exact host path.

use grim_backend_cpu::cpu_tensor;
use grim_core::sampler::SamplingParams;
use grim_speculative::draft_backbone::DraftBlock;
use grim_speculative::hooks::verify::{gpu_verify_ready, verify_dispatch, VerifyRoute};
use grim_tensor::Shape;

fn point_mass_block() -> DraftBlock {
    DraftBlock {
        tokens: vec![1],
        base_logits: cpu_tensor(vec![0.0], Shape::new(vec![1, 1])),
        confidence: vec![1.0],
        point_mass: true,
    }
}

#[test]
fn point_mass_goes_to_the_device_only_when_sampled_and_ready() {
    let block = point_mass_block();
    assert_eq!(verify_dispatch(&block, false, false), VerifyRoute::PointMass);
    assert_eq!(
        verify_dispatch(&block, false, true),
        VerifyRoute::Existing,
        "device ready: the device verifier serves the window"
    );
    assert_eq!(
        verify_dispatch(&block, true, true),
        VerifyRoute::Existing,
        "greedy is the argmax path, device or not"
    );
    let chain = DraftBlock {
        point_mass: false,
        ..point_mass_block()
    };
    assert_eq!(verify_dispatch(&chain, false, true), VerifyRoute::Existing);
}

#[test]
fn point_mass_needs_no_draft_logits_on_device_but_needs_everything_else() {
    let id = SamplingParams::default();
    // (params, rp, greedy, has_verifier, target_on_device, draft_on_device,
    //  draft_point_mass, uniforms, verify_len)
    let ready = |p: &SamplingParams, rp, g, v, t, d, pm, u| {
        gpu_verify_ready(p, rp, g, v, t, d, pm, u, 1)
    };
    assert!(
        ready(&id, 1.0, false, true, true, false, true, 2),
        "point mass: q is one-hot, built on device - no draft logits needed"
    );
    assert!(
        ready(&id, 1.0, false, true, true, true, false, 2),
        "a real draft distribution on device is fine too"
    );
    assert!(
        !ready(&id, 1.0, false, true, true, false, false, 2),
        "no draft logits and not point mass: nothing to build q from"
    );
    assert!(!ready(&id, 1.0, false, true, false, false, true, 2), "target on host");
    assert!(!ready(&id, 1.0, false, false, true, false, true, 2), "no verifier");
    assert!(!ready(&id, 1.0, true, true, true, false, true, 2), "greedy");
    assert!(!ready(&id, 1.0, false, true, true, false, true, 1), "uniforms short");
    assert!(
        !ready(
            &SamplingParams {
                temperature: 0.7,
                ..SamplingParams::default()
            },
            1.0,
            false,
            true,
            true,
            false,
            true,
            2
        ),
        "temperature: the kernel would sample the wrong distribution"
    );
    assert!(
        !ready(&id, 1.1, false, true, true, false, true, 2),
        "repeat penalty: the kernel would sample the wrong distribution"
    );
}
