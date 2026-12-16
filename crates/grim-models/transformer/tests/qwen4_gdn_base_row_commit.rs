//! MTP reject fast path (`Qwen38GdnSession::commit_window_base_row`): after a
//! 2-row verify window, committing the BASE row must leave the recurrent state
//! bit-equal to running that row alone as a single decode step - so the seq=1
//! replay forward can be skipped without changing a single bit of trunk state.
//!
//! RUN: GRIM_GPU_TEST=1 cargo test -p grim-models-transformer \
//!      --test qwen4_gdn_base_row_commit -- --nocapture

use grim_backend_cpu::cpu_tensor;
use grim_models_transformer::qwen4exp_flash_next::Qwen38GdnSession;
use grim_models_transformer::qwen4exp_gdn_device::{
    gdn_sequence_on_device, Qwen38GdnDeviceCache,
};
use grim_tensor::{Device, Shape, Tensor};

fn lcg_signed(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((s >> 33) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_vec_f32().expect("d2h").iter().map(|v| v.to_bits()).collect()
}

fn dummy_hidden() -> Tensor {
    cpu_tensor(vec![0.0f32; 8], Shape::new(vec![1, 8]))
}

#[test]
fn window_then_base_row_commit_is_bitwise_the_single_step() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GPU");
        return;
    }
    let dev = Device::Rocm(0);
    let (n_v, n_k, hd, taps) = (32usize, 16usize, 128usize, 4usize);
    let conv_dim = (n_k * 2 + n_v) * hd;
    let val_dim = n_v * hd;
    let up = |v: Vec<f32>, n: usize| grim_nn::modules::move_to_device(&cpu_tensor(v, Shape::new(vec![n])), &dev);
    let conv_w = grim_nn::modules::move_to_device(
        &cpu_tensor(lcg_signed(7, conv_dim * taps, 0.2), Shape::new(vec![conv_dim, taps])),
        &dev,
    )
    .expect("conv_w");
    let dt_bias = up(lcg_signed(11, n_v, 0.3), n_v).expect("dt");
    let ssm_a = up(lcg_signed(13, n_v, 0.3), n_v).expect("a");
    let norm_w = up(lcg_signed(17, hd, 0.3), hd).expect("norm");
    let eps = 1e-6f32;

    let row = |seed: u64| {
        (
            lcg_signed(seed, conv_dim, 0.3),
            lcg_signed(seed + 1, n_v, 0.4),
            lcg_signed(seed + 2, n_v, 0.4),
            lcg_signed(seed + 3, val_dim, 0.4),
        )
    };
    let (q0, a0, b0, g0) = row(100);
    let (q1, a1, b1, g1) = row(200);

    // Arm 1: the 2-row window (base row 0, speculative row 1), then commit row 0.
    let mut win = Qwen38GdnDeviceCache::new(&dev, conv_dim, taps, n_v, hd).expect("cache");
    gdn_sequence_on_device(
        &up([q0.clone(), q1].concat(), 2 * conv_dim).expect("qkv"),
        &conv_w,
        &up([a0.clone(), a1].concat(), 2 * n_v).expect("alpha"),
        &up([b0.clone(), b1].concat(), 2 * n_v).expect("beta"),
        &dt_bias,
        &ssm_a,
        &norm_w,
        &up([g0.clone(), g1].concat(), 2 * val_dim).expect("gate"),
        eps,
        n_v,
        n_k,
        hd,
        2,
        &mut win,
    )
    .expect("window");
    // Arm 2: the base row alone, exactly as the replay forward would run it.
    let mut solo = Qwen38GdnDeviceCache::new(&dev, conv_dim, taps, n_v, hd).expect("cache");
    gdn_sequence_on_device(
        &up(q0, conv_dim).expect("qkv"),
        &conv_w,
        &up(a0, n_v).expect("alpha"),
        &up(b0, n_v).expect("beta"),
        &dt_bias,
        &ssm_a,
        &norm_w,
        &up(g0, val_dim).expect("gate"),
        eps,
        n_v,
        n_k,
        hd,
        1,
        &mut solo,
    )
    .expect("solo");
    grim_backend_rocm::RocmDevice::shared(0).synchronize();

    // The window advanced past the base row: its live state is NOT the answer.
    let (w_conv, w_ssm) = (bits(&win.conv_state), bits(&win.ssm_state));
    let (s_conv, s_ssm) = (bits(&solo.conv_state), bits(&solo.ssm_state));
    assert!(
        w_conv != s_conv || w_ssm != s_ssm,
        "fixture is vacuous: the speculative row did not change the state"
    );

    let mut session = Qwen38GdnSession::default();
    session.device_caches = vec![Some(win)];
    session.window_base_hidden = Some(dummy_hidden());
    assert!(
        session.commit_window_base_row().expect("commit"),
        "commit_window_base_row declined a fully device-resident window"
    );
    grim_backend_rocm::RocmDevice::shared(0).synchronize();
    let dc = session.device_caches[0].as_ref().expect("cache");
    let c_conv = bits(&dc.conv_state);
    let c_ssm = bits(&dc.ssm_state);
    let nd = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(x, y)| x != y).count();
    assert_eq!(nd(&c_conv, &s_conv), 0, "committed conv_state != single-step conv_state (bitwise)");
    assert_eq!(nd(&c_ssm, &s_ssm), 0, "committed ssm_state != single-step ssm_state (bitwise)");
}

#[test]
fn commit_declines_without_a_saved_window() {
    // No window recorded (touched-flags empty while arenas exist) or no base
    // hidden: the caller must fall back to restore + replay, never half-commit.
    let mut session = Qwen38GdnSession::default();
    assert!(!session.commit_window_base_row().expect("commit"), "no device caches => decline");
}
