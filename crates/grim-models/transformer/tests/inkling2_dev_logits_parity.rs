//! B4 (plans/MTP-audit-im.md): with `GRIM_INKLING2_DEVLOGITS=1` the Inkling 2
//! forward hands the caller device-resident logits instead of a host copy, so
//! the accept decision can run on the device. The two paths must be the SAME
//! numbers: the device tensor, read back once, equals the host copy bitwise.
//!
//! Real checkpoint, gated.
//!
//! GPU-verified 2026-12-23 (passed on the ROCm box; previously `#[ignore]`d
//! while GPU-unverified). The GPU half runs when `GRIM_GPU_TEST=1`:
//! GRIM_GPU_TEST=1 cargo test -p grim-models-transformer \
//!   --test inkling2_dev_logits_parity

use grim_core::model::CausalLm;
use grim_models_transformer::inkling2_loop::{inkling2_logits_stay_on_device, Inkling2Loop};
use grim_models_transformer::Inkling2LoopConfig;
use grim_nn::WeightSource;
use grim_tensor::{Device, Shape, Tensor};

fn ids_tensor(ids: &[u32]) -> Tensor {
    grim_backend_cpu::cpu_tensor(
        ids.iter().map(|&i| i as f32).collect(),
        Shape::new(vec![ids.len()]),
    )
}

fn pos_tensor(start: usize, n: usize) -> Tensor {
    grim_backend_cpu::cpu_tensor(
        (start..start + n).map(|i| i as f32).collect(),
        Shape::new(vec![n]),
    )
}

#[test]
fn dev_logits_kill_switch() {
    // The env is process-global; only assert the "unset means on" half here
    // (PROVISIONAL 2026-12-23: default-on by owner order) without touching
    // the environment of parallel tests.
    if std::env::var_os("GRIM_INKLING2_DEVLOGITS").is_none() {
        assert!(inkling2_logits_stay_on_device());
    }
}

#[test]
fn device_resident_logits_equal_the_host_copy() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1") {
        return Ok(());
    }
    let model_dir = std::path::Path::new("/drive/bigfast/grim/models/Inkling2mini");
    let grim_path = model_dir.join("Inkling-2-Mini-GSQ-RCO.grim");
    let provider = grim_format::GrimProvider::open(grim_path.to_str().unwrap())?;
    let ws = WeightSource::root(&provider, Device::Rocm(0));
    let cfg = Inkling2LoopConfig::from_hf(&serde_json::from_str(&std::fs::read_to_string(
        model_dir.join("config.json"),
    )?)?);
    let model = Inkling2Loop::load(Device::Rocm(0), &ws, cfg)?;
    let ids = [11u32, 2173, 5952, 9822, 30, 2757, 1462];

    let run = |flag: bool| -> Result<(Tensor, Vec<f32>), Box<dyn std::error::Error + Send + Sync>> {
        // SAFETY: no other thread reads this variable while it is toggled;
        // the gated test runs alone under `--ignored`.
        // PROVISIONAL 2026-12-23: the gate is default-on as a kill-switch, so
        // the host-copy arm is the explicit `0`, not the unset env.
        unsafe {
            if flag {
                std::env::set_var("GRIM_INKLING2_DEVLOGITS", "1");
            } else {
                std::env::set_var("GRIM_INKLING2_DEVLOGITS", "0");
            }
        }
        let mut sess = model.new_session();
        let out = model.forward(sess.as_mut(), &ids_tensor(&ids), &pos_tensor(0, ids.len()), &[])?;
        let host = out.to_vec_f32()?;
        Ok((out, host))
    };

    let (host_t, host_v) = run(false)?;
    assert!(matches!(host_t.device(), Device::Cpu), "default path returns a host tensor");
    let (dev_t, dev_v) = run(true)?;
    assert!(
        matches!(dev_t.device(), Device::Rocm(_)),
        "opt-in path must not copy the logits to host"
    );
    assert_eq!(dev_t.shape().dims(), host_t.shape().dims());
    assert_eq!(dev_v, host_v, "device-resident logits must equal the host copy bitwise");
    unsafe { std::env::remove_var("GRIM_INKLING2_DEVLOGITS") };
    Ok(())
}
