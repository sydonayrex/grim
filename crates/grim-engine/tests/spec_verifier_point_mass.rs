//! B1 (plans/MTP-audit-im.md): the device verifier must serve a point-mass
//! (deterministic) draft that carries NO draft logits: q = one-hot(d), built
//! on device. With q one-hot the rejection kernel is exactly the host
//! point-mass rule.
//!
//! GPU-verified 2026-12-23 (passed on the ROCm box; previously `#[ignore]`d
//! while GPU-unverified). The GPU half runs when `GRIM_GPU_TEST=1`:
//! GRIM_GPU_TEST=1 cargo test -p grim-engine --test spec_verifier_point_mass

use std::sync::Arc;

use grim_engine::RocmSpeculativeVerifier;
use grim_speculative::hooks::verify::point_mass_verify;
use grim_speculative::SpeculativeVerifier;
use grim_tensor::{CoreTensorOps, DType, Shape, Tensor};

fn gpu_enabled() -> bool {
    std::env::var("GRIM_GPU_TEST").map(|v| v == "1").unwrap_or(false)
}

#[test]
fn point_mass_q_rows_are_one_hot_per_draft() {
    assert_eq!(
        grim_engine::point_mass_q_rows(&[2, 0], 4),
        vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    );
    assert!(grim_engine::point_mass_q_rows(&[], 4).is_empty());
    // A draft id outside the vocab leaves its row all-zero (the kernel then
    // treats q == 0 as always-accept, same as the host rule).
    assert_eq!(
        grim_engine::point_mass_q_rows(&[9], 4),
        vec![0.0; 4]
    );
}

#[test]
fn spec_verifier_point_mass_matches_host_rule() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    if !gpu_enabled() {
        return Ok(());
    }
    use grim_backend_rocm::device::roc_device::RocmDevice;
    let dev = RocmDevice::try_new(0)?;
    let vocab = 256usize;
    let k = 3usize;
    let softmax = |row: &[f32]| -> Vec<f32> {
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<f32> = row.iter().map(|l| (l - max).exp()).collect();
        let sum: f32 = exp.iter().sum();
        exp.iter().map(|e| e / sum).collect()
    };

    // The point-mass placeholder the adapter hands the wrapper.
    let placeholder = Tensor::new(
        Arc::new(grim_backend_cpu::CpuStorage::new(
            vec![0.0f32],
            Shape::new(vec![1, 1]),
            DType::F32,
        )) as Arc<dyn grim_tensor::BackendStorage>,
        Shape::new(vec![1, 1]),
        DType::F32,
        grim_tensor::dtype::QuantProvenance::default(),
        grim_tensor::Device::Cpu,
    );

    let mut state = 0x9E3779B97F4A7C15u64;
    let mut rand = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f32 / (1u64 << 53) as f32
    };
    let mut target = Vec::with_capacity((k + 1) * vocab);
    for _ in 0..(k + 1) * vocab {
        target.push(rand() * 8.0 - 4.0);
    }
    let draft_tokens: Vec<u32> = (0..k).map(|i| ((i * 97 + 5) % vocab) as u32).collect();
    let uniforms: Vec<f32> = (0..=k).map(|_| rand()).collect();

    // Case A: every draft token is the overwhelming favourite -> all accepted,
    // bonus from row k. Case B: first draft impossible -> reject at row 0.
    // Case C: second draft impossible -> reject at row 1.
    let mut case_a = target.clone();
    for i in 0..k {
        case_a[i * vocab + draft_tokens[i] as usize] = 60.0;
    }
    let mut case_b = target.clone();
    case_b[draft_tokens[0] as usize] = -60.0;
    let mut case_c = case_a.clone();
    case_c[vocab + draft_tokens[1] as usize] = -60.0;

    let host_rule = |t: &[f32]| -> (usize, Vec<u32>) {
        let p_rows: Vec<Vec<f32>> = (0..=k).map(|r| softmax(&t[r * vocab..(r + 1) * vocab])).collect();
        point_mass_verify(&p_rows, &draft_tokens, &uniforms)
    };
    let expected = [host_rule(&case_a), host_rule(&case_b), host_rule(&case_c)];
    assert_eq!(expected[0].0, k, "case A must accept everything");
    assert_eq!(expected[1].0, 0, "case B must reject at row 0");
    assert_eq!(expected[2].0, 1, "case C must reject at row 1");

    for (name, t, want) in [("A", &case_a, &expected[0]), ("B", &case_b, &expected[1]), ("C", &case_c, &expected[2])] {
        let storage = CoreTensorOps::from_cpu(&dev, t, &Shape::new(vec![k + 1, vocab]), DType::F32)?;
        let target_t = Tensor::new(
            Arc::from(storage),
            Shape::new(vec![k + 1, vocab]),
            DType::F32,
            grim_tensor::dtype::QuantProvenance::default(),
            grim_tensor::Device::Rocm(0),
        );
        let got = RocmSpeculativeVerifier.verify(
            &target_t,
            &placeholder,
            0,
            vocab,
            &draft_tokens,
            &uniforms,
        )?;
        assert_eq!((got.accepted_count, got.emitted_tokens.clone()), (want.0, want.1.clone()), "case {name}");
    }
    Ok(())
}
