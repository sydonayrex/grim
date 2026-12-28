//! TDD tests for Q3 (`GRIM_GDN_DEVICE=1`): device GDN decode step vs host oracle.

use std::sync::Mutex;
use std::time::Instant;

use grim_backend_cpu::cpu_tensor;
use grim_core::error::Result as GrimResult;
use grim_tensor::{Device, Shape};

use grim_models_transformer::qwen4exp_gdn::{
    gated_delta_net_forward, GdnParams, KdaHeadPairing, Qwen38GdnCache,
};
use grim_models_transformer::qwen4exp_gdn_device::{
    gdn_decode_step_on_device, gdn_device_enabled, gdn_sequence_on_device, Qwen38GdnDeviceCache,
};

#[path = "common/gdn_device_exp.rs"]
mod gdn_device_exp;
use gdn_device_exp::{host_grim_rms_norm, host_kda_step, portable_sigmoid};

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvGuard {
    key: &'static str,
    prev: Option<String>,
}

impl EnvGuard {
    fn set(key: &'static str, val: &str) -> Self {
        let prev = std::env::var(key).ok();
        unsafe { std::env::set_var(key, val) };
        Self { key, prev }
    }
    fn unset(key: &'static str) -> Self {
        let prev = std::env::var(key).ok();
        unsafe { std::env::remove_var(key) };
        Self { key, prev }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        unsafe {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

fn lcg_signed(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
        out.push(u * scale);
    }
    out
}

#[test]
fn env_flag_defaults_on_and_ignores_the_dead_grim_gdn_device_flag() {
    // `gdn_device_enabled()` reads only `GdnDebugFlags::force_host`
    // (GRIM_GDN_DEBUG=force_host); GRIM_GDN_DEVICE is dead - nothing reads it.
    // GdnDebugFlags is a OnceLock, so the force_host arm cannot be observed in
    // the same process as the default; it needs a fresh process (no test sets
    // it today).
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    {
        let _e = EnvGuard::unset("GRIM_GDN_DEVICE");
        assert!(gdn_device_enabled());
    }
    for v in ["0", "false", ""] {
        let _e = EnvGuard::set("GRIM_GDN_DEVICE", v);
        assert!(gdn_device_enabled(), "GRIM_GDN_DEVICE={v} must not disable device GDN");
    }
}

/// M-row parity at the GDN sequence entry: the m=2..3 per-step band must be
/// bitwise equal to m sequential M=1 calls; m>=4 uses the chunked scan and is
/// held to a numeric tolerance. A fresh cache per arm (Tensor clones share
/// storage, so cloning a cache would cross-contaminate the arms).
#[ignore = "ROCm Qwen4 GDN sequence M-row parity (m=2..4 vs sequential M=1)"]
#[test]
fn gdn_sequence_rows_match_sequential_m1() -> GrimResult<()> {
    let dev = Device::Rocm(0);
    let n_v_heads = 32usize;
    let n_k_heads = 16usize;
    let head_dim = 128usize;
    let key_dim = n_k_heads * head_dim;
    let val_dim = n_v_heads * head_dim;
    let conv_dim = 2 * key_dim + val_dim;
    let taps = 4usize;
    let eps = 1e-6f32;

    let conv_w_dev = grim_nn::modules::move_to_device(
        &cpu_tensor(lcg_signed(11, conv_dim * taps, 0.2), Shape::new(vec![conv_dim, taps])),
        &dev,
    )?;
    let dt_bias_dev = grim_nn::modules::move_to_device(
        &cpu_tensor(lcg_signed(22, n_v_heads, 0.3), Shape::new(vec![n_v_heads])),
        &dev,
    )?;
    let ssm_a_dev = grim_nn::modules::move_to_device(
        &cpu_tensor(
            lcg_signed(33, n_v_heads, 0.25)
                .into_iter()
                .map(|v| -v.abs() - 0.1)
                .collect::<Vec<_>>(),
            Shape::new(vec![n_v_heads]),
        ),
        &dev,
    )?;
    let norm_w_dev = grim_nn::modules::move_to_device(
        &cpu_tensor(
            lcg_signed(44, head_dim, 0.5)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
            Shape::new(vec![head_dim]),
        ),
        &dev,
    )?;

    for m in [2usize, 3, 4] {
        let qkv_rows: Vec<Vec<f32>> =
            (0..m).map(|t| lcg_signed(1000 + t as u64, conv_dim, 0.3)).collect();
        let alpha_rows: Vec<Vec<f32>> =
            (0..m).map(|t| lcg_signed(2000 + t as u64, n_v_heads, 0.4)).collect();
        let beta_rows: Vec<Vec<f32>> =
            (0..m).map(|t| lcg_signed(3000 + t as u64, n_v_heads, 0.4)).collect();
        let gate_rows: Vec<Vec<f32>> =
            (0..m).map(|t| lcg_signed(4000 + t as u64, val_dim, 0.4)).collect();

        // Sequential M=1 arm.
        let mut seq_cache = Qwen38GdnDeviceCache::new(&dev, conv_dim, taps, n_v_heads, head_dim)?;
        let mut seq_out: Vec<f32> = Vec::new();
        for t in 0..m {
            let qkv = grim_nn::modules::move_to_device(
                &cpu_tensor(qkv_rows[t].clone(), Shape::new(vec![1, conv_dim])),
                &dev,
            )?;
            let alpha = grim_nn::modules::move_to_device(
                &cpu_tensor(alpha_rows[t].clone(), Shape::new(vec![1, n_v_heads])),
                &dev,
            )?;
            let beta = grim_nn::modules::move_to_device(
                &cpu_tensor(beta_rows[t].clone(), Shape::new(vec![1, n_v_heads])),
                &dev,
            )?;
            let gate = grim_nn::modules::move_to_device(
                &cpu_tensor(gate_rows[t].clone(), Shape::new(vec![1, val_dim])),
                &dev,
            )?;
            let o = gdn_sequence_on_device(
                &qkv, &conv_w_dev, &alpha, &beta, &dt_bias_dev, &ssm_a_dev, &norm_w_dev,
                &gate, eps, n_v_heads, n_k_heads, head_dim, 1, &mut seq_cache,
            )?;
            seq_out.extend(o.to_vec_f32()?);
        }

        // Single M-row arm.
        let mut row_cache = Qwen38GdnDeviceCache::new(&dev, conv_dim, taps, n_v_heads, head_dim)?;
        let qkv = grim_nn::modules::move_to_device(
            &cpu_tensor(qkv_rows.concat(), Shape::new(vec![m, conv_dim])),
            &dev,
        )?;
        let alpha = grim_nn::modules::move_to_device(
            &cpu_tensor(alpha_rows.concat(), Shape::new(vec![m, n_v_heads])),
            &dev,
        )?;
        let beta = grim_nn::modules::move_to_device(
            &cpu_tensor(beta_rows.concat(), Shape::new(vec![m, n_v_heads])),
            &dev,
        )?;
        let gate = grim_nn::modules::move_to_device(
            &cpu_tensor(gate_rows.concat(), Shape::new(vec![m, val_dim])),
            &dev,
        )?;
        let got = gdn_sequence_on_device(
            &qkv, &conv_w_dev, &alpha, &beta, &dt_bias_dev, &ssm_a_dev, &norm_w_dev, &gate,
            eps, n_v_heads, n_k_heads, head_dim, m, &mut row_cache,
        )?
        .to_vec_f32()?;

        let maxd = got
            .iter()
            .zip(seq_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let amax = seq_out.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let rel = maxd / amax.max(1e-6);
        eprintln!(
            "[gdn-mrow] m={m} max_abs_diff={maxd:.3e} amax={amax:.3e} rel={rel:.3e}"
        );
        if m <= 3 {
            assert_eq!(maxd, 0.0, "m={m}: per-step band must be bitwise vs sequential M=1");
        } else {
            // m>=4 runs the chunked WMMA scan: a different reduction order,
            // so the gate is relative, not bitwise.
            assert!(rel <= 1e-2, "m={m}: chunked scan rel drift {rel} (abs {maxd})");
        }
    }
    Ok(())
}

#[ignore = "ROCm Card 1 GDN device step oracle parity (1-step & 10-step drift) + 36-layer A/B"]
#[test]
fn gdn_device_step_matches_host_oracle_1step_and_10step_drift() -> GrimResult<()> {
    let dev = Device::Rocm(0);
    let n_v_heads = 48usize;
    let n_k_heads = 16usize;
    let head_dim = 128usize;
    let key_dim = n_k_heads * head_dim;
    let val_dim = n_v_heads * head_dim;
    let conv_dim = 2 * key_dim + val_dim; // 10240
    let taps = 4usize;
    let eps = 1e-6f32;

    let conv_w_vec = lcg_signed(11, conv_dim * taps, 0.2);
    let dt_bias_vec = lcg_signed(22, n_v_heads, 0.3);
    let ssm_a_vec: Vec<f32> = lcg_signed(33, n_v_heads, 0.25)
        .into_iter()
        .map(|v| -v.abs() - 0.1)
        .collect();
    let norm_w_vec = lcg_signed(44, head_dim, 0.5)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect::<Vec<_>>();

    let conv_w_cpu = cpu_tensor(conv_w_vec.clone(), Shape::new(vec![conv_dim, taps]));
    let conv_w_dev = grim_nn::modules::move_to_device(&conv_w_cpu, &dev)?;
    let dt_bias_dev = grim_nn::modules::move_to_device(
        &cpu_tensor(dt_bias_vec.clone(), Shape::new(vec![n_v_heads])),
        &dev,
    )?;
    let ssm_a_dev = grim_nn::modules::move_to_device(
        &cpu_tensor(ssm_a_vec.clone(), Shape::new(vec![n_v_heads])),
        &dev,
    )?;
    let norm_w_dev = grim_nn::modules::move_to_device(
        &cpu_tensor(norm_w_vec.clone(), Shape::new(vec![head_dim])),
        &dev,
    )?;

    let mut host_cache = Qwen38GdnCache::new(n_v_heads, head_dim, head_dim, taps, conv_dim);
    let mut dev_cache = Qwen38GdnDeviceCache::new(&dev, conv_dim, taps, n_v_heads, head_dim)?;

    let mut max_step_out_diff = 0.0f32;
    let mut max_step_state_diff = 0.0f32;

    for step in 0..10usize {
        let qkv_vec = lcg_signed(100 + step as u64, conv_dim, 0.3);
        let alpha_vec = lcg_signed(200 + step as u64, n_v_heads, 0.4);
        let beta_vec = lcg_signed(300 + step as u64, n_v_heads, 0.4);
        let gate_vec = lcg_signed(400 + step as u64, val_dim, 0.4);

        // Host oracle (exact qwen4exp_flash_next.rs GDN path)
        let need = (taps - 1) * conv_dim;
        let mut state_t = cpu_tensor(
            host_cache.conv_state[..need].to_vec(),
            Shape::new(vec![1, taps - 1, conv_dim]),
        );
        let qkv_b1 = cpu_tensor(qkv_vec.clone(), Shape::new(vec![1, 1, conv_dim]));
        let conv_out =
            grim_nn::modules::short_conv1d(&qkv_b1, &conv_w_cpu, None, Some(&mut state_t))?
                .to_vec_f32()?;
        let hist = state_t.to_vec_f32()?;
        host_cache.conv_state[..need].copy_from_slice(&hist[..need]);
        let conv_mix: Vec<f32> = conv_out.iter().map(|v| v / (1.0 + (-v).exp())).collect();

        let mut gdn_out = vec![0.0f32; val_dim];
        gated_delta_net_forward(
            &GdnParams {
                conv_mix: &conv_mix,
                alpha: &alpha_vec,
                beta: &beta_vec,
                a: &ssm_a_vec,
                dt_bias: &dt_bias_vec,
                norm: &norm_w_vec,
                eps,
                n_v_heads,
                n_k_heads,
                head_dim,
                conv_dim,
                seq_len: 1,
                pairing: KdaHeadPairing::Interleaved,
            },
            &mut host_cache,
            &mut gdn_out,
        )?;
        let host_gated: Vec<f32> = gdn_out
            .iter()
            .zip(gate_vec.iter())
            .map(|(g, s)| g / (1.0 + (-s).exp()))
            .collect();

        // Device step
        let qkv_dev = grim_nn::modules::move_to_device(
            &cpu_tensor(qkv_vec, Shape::new(vec![1, conv_dim])),
            &dev,
        )?;
        let alpha_dev = grim_nn::modules::move_to_device(
            &cpu_tensor(alpha_vec, Shape::new(vec![1, n_v_heads])),
            &dev,
        )?;
        let beta_dev = grim_nn::modules::move_to_device(
            &cpu_tensor(beta_vec, Shape::new(vec![1, n_v_heads])),
            &dev,
        )?;
        let gate_dev = grim_nn::modules::move_to_device(
            &cpu_tensor(gate_vec, Shape::new(vec![1, val_dim])),
            &dev,
        )?;

        let dev_out_t = gdn_decode_step_on_device(
            &qkv_dev,
            &conv_w_dev,
            &alpha_dev,
            &beta_dev,
            &dt_bias_dev,
            &ssm_a_dev,
            &norm_w_dev,
            &gate_dev,
            eps,
            n_v_heads,
            n_k_heads,
            head_dim,
            &mut dev_cache,
        )?;
        grim_backend_rocm::RocmDevice::shared(0).synchronize();
        let dev_gated = dev_out_t.to_vec_f32()?;
        let dev_ssm = dev_cache.ssm_state.to_vec_f32()?;
        let dev_conv = dev_cache.conv_state.to_vec_f32()?;

        let out_diff = dev_gated
            .iter()
            .zip(host_gated.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let state_diff = dev_ssm
            .iter()
            .zip(host_cache.ssm_state.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let conv_diff = dev_conv
            .iter()
            .zip(host_cache.conv_state.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        max_step_out_diff = max_step_out_diff.max(out_diff);
        max_step_state_diff = max_step_state_diff.max(state_diff);
        assert!(
            out_diff < 1e-5,
            "step {step} output diff={out_diff:.6e} >= 1e-5"
        );
        assert!(
            state_diff < 1e-5,
            "step {step} ssm_state diff={state_diff:.6e} >= 1e-5"
        );
        assert!(
            conv_diff < 1e-5,
            "step {step} conv_state diff={conv_diff:.6e} >= 1e-5"
        );
    }
    eprintln!(
        "[Q3-PARITY] 10-step Flash-Next GDN (48x128): max_out_diff={max_step_out_diff:.6e}, max_state_diff={max_step_state_diff:.6e}"
    );

    // 3-run A/B timing of 36 GDN layers (Flash-Next decode has 36 GDN layers)
    let qkv_dev = grim_nn::modules::move_to_device(
        &cpu_tensor(lcg_signed(901, conv_dim, 0.2), Shape::new(vec![1, conv_dim])),
        &dev,
    )?;
    let alpha_dev = grim_nn::modules::move_to_device(
        &cpu_tensor(lcg_signed(902, n_v_heads, 0.2), Shape::new(vec![1, n_v_heads])),
        &dev,
    )?;
    let beta_dev = grim_nn::modules::move_to_device(
        &cpu_tensor(lcg_signed(903, n_v_heads, 0.2), Shape::new(vec![1, n_v_heads])),
        &dev,
    )?;
    let gate_dev = grim_nn::modules::move_to_device(
        &cpu_tensor(lcg_signed(904, val_dim, 0.2), Shape::new(vec![1, val_dim])),
        &dev,
    )?;

    let median3 = |mut v: Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };

    let mut dev_runs = Vec::with_capacity(3);
    for _ in 0..3 {
        let t0 = Instant::now();
        for _ in 0..36 {
            let _ = gdn_decode_step_on_device(
                &qkv_dev,
                &conv_w_dev,
                &alpha_dev,
                &beta_dev,
                &dt_bias_dev,
                &ssm_a_dev,
                &norm_w_dev,
                &gate_dev,
                eps,
                n_v_heads,
                n_k_heads,
                head_dim,
                &mut dev_cache,
            )?;
        }
        grim_backend_rocm::RocmDevice::shared(0).synchronize();
        dev_runs.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    let mut host_runs = Vec::with_capacity(3);
    for _ in 0..3 {
        let t0 = Instant::now();
        for _ in 0..36 {
            let qkv_h = qkv_dev.to_vec_f32()?;
            let need = (taps - 1) * conv_dim;
            let mut state_t = cpu_tensor(
                host_cache.conv_state[..need].to_vec(),
                Shape::new(vec![1, taps - 1, conv_dim]),
            );
            let qkv_b1 = cpu_tensor(qkv_h, Shape::new(vec![1, 1, conv_dim]));
            let conv_out =
                grim_nn::modules::short_conv1d(&qkv_b1, &conv_w_cpu, None, Some(&mut state_t))?
                    .to_vec_f32()?;
            let hist = state_t.to_vec_f32()?;
            host_cache.conv_state[..need].copy_from_slice(&hist[..need]);
            let conv_mix: Vec<f32> = conv_out.iter().map(|v| v / (1.0 + (-v).exp())).collect();
            let alpha_h = alpha_dev.to_vec_f32()?;
            let beta_h = beta_dev.to_vec_f32()?;
            let mut gdn_out = vec![0.0f32; val_dim];
            gated_delta_net_forward(
                &GdnParams {
                    conv_mix: &conv_mix,
                    alpha: &alpha_h,
                    beta: &beta_h,
                    a: &ssm_a_vec,
                    dt_bias: &dt_bias_vec,
                    norm: &norm_w_vec,
                    eps,
                    n_v_heads,
                    n_k_heads,
                    head_dim,
                    conv_dim,
                    seq_len: 1,
                    pairing: KdaHeadPairing::Interleaved,
                },
                &mut host_cache,
                &mut gdn_out,
            )?;
            let gate_h = gate_dev.to_vec_f32()?;
            let gated: Vec<f32> = gdn_out
                .iter()
                .zip(gate_h.iter())
                .map(|(g, s)| g / (1.0 + (-s).exp()))
                .collect();
            let _ = grim_nn::modules::move_to_device(
                &cpu_tensor(gated, Shape::new(vec![1, val_dim])),
                &dev,
            )?;
        }
        grim_backend_rocm::RocmDevice::shared(0).synchronize();
        host_runs.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    eprintln!(
        "[Q3-BENCH] 36-layer GDN host_runs={host_runs:?} ms (median={:.3} ms), dev_runs={dev_runs:?} ms (median={:.3} ms)",
        median3(host_runs.clone()),
        median3(dev_runs.clone())
    );
    Ok(())
}

/// Qwen4 full GDN geometry: 48 value heads, 16 key heads, head_dim 128.
#[test]
fn gdn_production_geometry_pins_conv_dim() {
    let (n_v_heads, n_k_heads, head_dim) = (48usize, 16usize, 128usize);
    let conv_dim = 2 * (n_k_heads * head_dim) + n_v_heads * head_dim;
    assert_eq!(conv_dim, 10240);
    assert_eq!(
        Qwen38GdnCache::new(n_v_heads, head_dim, head_dim, 4, conv_dim)
            .ssm_state
            .len(),
        n_v_heads * head_dim * head_dim
    );
}

/// Bitwise GDN step parity at the real Qwen4 width (conv_dim = 10240), for
/// a 3-row `gdn_sequence_on_device` band AND sequential decode steps.
///
/// Unlike the 1e-5 drift gate above, this asserts `f32::to_bits()` equality on
/// both the output and `ssm_state`; no epsilon is permitted. `#[ignore]`d so
/// non-GPU `cargo test` passes while GPU tests remain deferred by the owner.
#[ignore = "requires GRIM_GPU_TEST=1 and a ROCm device at ordinal 0"]
#[test]
fn gdn_device_step_matches_host_oracle_bitwise_at_production_width() -> GrimResult<()> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return Ok(());
    }
    let Some(rocm) = grim_backend_rocm::RocmDevice::try_new(0).ok() else {
        return Ok(());
    };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    let dev = Device::Rocm(0);
    let (n_v_heads, n_k_heads, head_dim, taps, eps) = (48usize, 16usize, 128usize, 4usize, 1e-6f32);
    let key_dim = n_k_heads * head_dim;
    let val_dim = n_v_heads * head_dim;
    let conv_dim = 2 * key_dim + val_dim;
    let seq = 3usize;

    let conv_w_vec = lcg_signed(11, conv_dim * taps, 0.2);
    let dt_bias_vec = lcg_signed(22, n_v_heads, 0.3);
    let ssm_a_vec: Vec<f32> = lcg_signed(33, n_v_heads, 0.25)
        .into_iter()
        .map(|v| -v.abs() - 0.1)
        .collect();
    let norm_w_vec: Vec<f32> = lcg_signed(44, head_dim, 0.5)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let x = lcg_signed(0x77, seq * conv_dim, 0.3);
    let alpha = lcg_signed(0x88, seq * n_v_heads, 0.4);
    let beta = lcg_signed(0x99, seq * n_v_heads, 0.4);
    let gate = lcg_signed(0xaa, seq * val_dim, 0.4);

    let conv_w_cpu = cpu_tensor(conv_w_vec.clone(), Shape::new(vec![conv_dim, taps]));
    let conv_w_dev = grim_nn::modules::move_to_device(&conv_w_cpu, &dev)?;
    let dt_bias_dev = grim_nn::modules::move_to_device(
        &cpu_tensor(dt_bias_vec.clone(), Shape::new(vec![n_v_heads])),
        &dev,
    )?;
    let ssm_a_dev = grim_nn::modules::move_to_device(
        &cpu_tensor(ssm_a_vec.clone(), Shape::new(vec![n_v_heads])),
        &dev,
    )?;
    let norm_w_dev = grim_nn::modules::move_to_device(
        &cpu_tensor(norm_w_vec.clone(), Shape::new(vec![head_dim])),
        &dev,
    )?;
    let up = |v: &[f32], shape: Vec<usize>| {
        grim_nn::modules::move_to_device(&cpu_tensor(v.to_vec(), Shape::new(shape)), &dev)
    };
    let qkv_dev = up(&x, vec![seq, conv_dim])?;
    let alpha_dev = up(&alpha, vec![seq, n_v_heads])?;
    let beta_dev = up(&beta, vec![seq, n_v_heads])?;
    let gate_dev = up(&gate, vec![seq, val_dim])?;

    // Bitwise device twin of the ROCm GDN chain (see qwen4_kernel_parity.rs):
    // `short_conv1d` -> `grim_kda_gated_delta_rule_batched` -> `grim_rms_norm`
    // -> `grim_sigmoid` -> `grim_mul`. Legacy `gated_delta_net_forward` uses a
    // different norm convention and libm/FMA order, so it cannot be a bitwise
    // oracle for the device path.
    let need = (taps - 1) * conv_dim;
    let mut host_ssm = vec![0.0f32; n_v_heads * head_dim * head_dim];
    let mut host_conv_state = vec![0.0f32; need];
    let mut host_out = Vec::with_capacity(seq * val_dim);
    for t in 0..seq {
        let mut state_t = cpu_tensor(
            host_conv_state.clone(),
            Shape::new(vec![1, taps - 1, conv_dim]),
        );
        let qkv_b1 = cpu_tensor(
            x[t * conv_dim..(t + 1) * conv_dim].to_vec(),
            Shape::new(vec![1, 1, conv_dim]),
        );
        let conv_out =
            grim_nn::modules::short_conv1d(&qkv_b1, &conv_w_cpu, None, Some(&mut state_t))?
                .to_vec_f32()?;
        host_conv_state.copy_from_slice(&state_t.to_vec_f32()?[..need]);
        let mut acc = vec![0.0f32; val_dim];
        host_kda_step(
            &conv_out,
            &alpha[t * n_v_heads..(t + 1) * n_v_heads],
            &beta[t * n_v_heads..(t + 1) * n_v_heads],
            &dt_bias_vec,
            &ssm_a_vec,
            &mut host_ssm,
            &mut acc,
            n_v_heads,
            n_k_heads,
            head_dim,
            eps * head_dim as f32,
        );
        let normed = host_grim_rms_norm(&acc, &norm_w_vec, n_v_heads, head_dim, eps);
        for i in 0..val_dim {
            let s = gate[t * val_dim + i];
            host_out.push(normed[i] * portable_sigmoid(s));
        }
    }

    let mut dev_cache = Qwen38GdnDeviceCache::new(&dev, conv_dim, taps, n_v_heads, head_dim)?;
    let got = gdn_sequence_on_device(
        &qkv_dev,
        &conv_w_dev,
        &alpha_dev,
        &beta_dev,
        &dt_bias_dev,
        &ssm_a_dev,
        &norm_w_dev,
        &gate_dev,
        eps,
        n_v_heads,
        n_k_heads,
        head_dim,
        seq,
        &mut dev_cache,
    )?
    .to_vec_f32()?;
    rocm.synchronize();
    assert_eq!(got.len(), host_out.len());
    let out_mismatches = got
        .iter()
        .zip(&host_out)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        out_mismatches, 0,
        "production-width GDN output has {out_mismatches}/{} non-bitwise elements",
        host_out.len()
    );
    let ssm = dev_cache.ssm_state.to_vec_f32()?;
    let ssm_mismatches = ssm
        .iter()
        .zip(&host_ssm)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        ssm_mismatches, 0,
        "production-width GDN ssm_state has {ssm_mismatches}/{} non-bitwise elements",
        host_ssm.len()
    );
    let conv = dev_cache.conv_state.to_vec_f32()?;
    let conv_mismatches = conv
        .iter()
        .zip(&host_conv_state)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        conv_mismatches, 0,
        "production-width GDN conv_state has {conv_mismatches}/{} non-bitwise elements",
        host_conv_state.len()
    );

    // Sequential decode-step arm: `seq` calls to `gdn_decode_step_on_device`.
    let mut step_cache = Qwen38GdnDeviceCache::new(&dev, conv_dim, taps, n_v_heads, head_dim)?;
    let mut step_out = Vec::with_capacity(seq * val_dim);
    for t in 0..seq {
        let qkv = up(&x[t * conv_dim..(t + 1) * conv_dim], vec![1, conv_dim])?;
        let a = up(&alpha[t * n_v_heads..(t + 1) * n_v_heads], vec![1, n_v_heads])?;
        let b = up(&beta[t * n_v_heads..(t + 1) * n_v_heads], vec![1, n_v_heads])?;
        let g = up(&gate[t * val_dim..(t + 1) * val_dim], vec![1, val_dim])?;
        let o = gdn_decode_step_on_device(
            &qkv,
            &conv_w_dev,
            &a,
            &b,
            &dt_bias_dev,
            &ssm_a_dev,
            &norm_w_dev,
            &g,
            eps,
            n_v_heads,
            n_k_heads,
            head_dim,
            &mut step_cache,
        )?
        .to_vec_f32()?;
        step_out.extend_from_slice(&o);
    }
    rocm.synchronize();
    assert_eq!(step_out.len(), host_out.len());
    let step_mismatches = step_out
        .iter()
        .zip(&host_out)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        step_mismatches, 0,
        "production-width GDN step has {step_mismatches}/{} non-bitwise elements",
        host_out.len()
    );
    Ok(())
}
