//! Route assertion for the first small-M policy site: the Q8_0 decode GEMV
//! used to read a `OnceLock` (`DOT_GEMV_CFG`); it now reads the installed
//! policy handle, so `format.dot4 = false` must route away from the dot4
//! kernel and `true` must route to it.

use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_backend_rocm::{
    RocmDevice, RocmStorage, kernel_route_snapshot, reset_kernel_route_counters,
};
use grim_core::small_m::{
    ModelFlavor, MtpWindowMode, SmallMPolicy, SmallMPolicyCell, with_small_m_policy,
};
use grim_tensor::dtype::{ArithType, DType, KQuantScheme, Storage};
use grim_tensor::{QuantOps, Shape};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    RocmDevice::try_new(0).ok()
}

fn q8_0_dtype() -> DType {
    DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q80),
    }
}

fn q8_0_bytes(n: usize, k: usize) -> Vec<u8> {
    assert_eq!(k % 32, 0);
    let nb = k / 32;
    let mut out = vec![0u8; n * nb * 34];
    for col in 0..n {
        for b in 0..nb {
            let off = (col * nb + b) * 34;
            let vals: Vec<f32> = (0..32)
                .map(|i| (((col * 31 + b * 17 + i * 7) % 23) as f32 - 11.0) * 0.05)
                .collect();
            let amax = vals.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            out[off..off + 2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
            for (i, v) in vals.iter().enumerate() {
                let q = (v / d).round().clamp(-127.0, 127.0) as i8;
                out[off + 2 + i] = q as u8;
            }
        }
    }
    out
}

#[test]
fn dot4_route_follows_small_m_policy() {
    let Some(dev) = gpu_device() else { return };
    let _lock = take_gpu_test_lock_logged();
    // The policy must be the only input to this decision.
    unsafe {
        std::env::remove_var("GRIM_DOT_GEMV");
        std::env::remove_var("GRIM_DOT_GEMV_LEGACY");
    }

    let (n, k) = (256usize, 256usize);
    let alloc = dev.allocator_handle();
    let ord = 0;
    let w_bytes = q8_0_bytes(n, k);
    let w = RocmStorage::copy_from_host_raw_bytes(
        &w_bytes,
        &Shape::new(vec![n, k]),
        q8_0_dtype(),
        &alloc,
        ord,
    )
    .unwrap();
    let a_host: Vec<f32> = (0..k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    let a = RocmStorage::copy_from_host(&a_host, &Shape::new(vec![1, k]), DType::F32, &alloc, ord)
        .unwrap();

    let run = |dot4: bool| -> Vec<String> {
        let mut p = SmallMPolicy::seed(ModelFlavor::Qwen4);
        p.format.dot4 = dot4;
        let handle = std::sync::Arc::new(SmallMPolicyCell::new(p));
        reset_kernel_route_counters();
        with_small_m_policy(&handle, || {
            let out = dev
                .quantized_matmul(
                    &a,
                    &w,
                    &[],
                    grim_tensor::QuantFormat::Q8_0,
                    &Shape::new(vec![1, n]),
                )
                .unwrap();
            let _ = out;
        });
        dev.synchronize();
        kernel_route_snapshot()
            .into_iter()
            .map(|(k, _)| k)
            .collect()
    };

    let on = run(true);
    let off = run(false);
    assert!(
        on.iter().any(|k| k.contains("dot4_q80")),
        "dot4=true must route to a dot4 Q8_0 kernel, got {on:?}"
    );
    assert!(
        !off.iter().any(|k| k.contains("dot4_q80")),
        "dot4=false must never route to a dot4 Q8_0 kernel, got {off:?}"
    );
    assert!(
        off.iter().any(|k| k.contains("q80") || k.contains("wmma")),
        "dot4=false must still route to a Q8_0 kernel, got {off:?}"
    );
    eprintln!("[small-m-policy-route] dot4 on={on:?} off={off:?}");
}

const Q4K_SB_ELEMS: usize = 256;
const Q4K_SB_BYTES: usize = 144;

fn make_q4k_bytes(n: usize, k: usize) -> Vec<u8> {
    assert_eq!(k % Q4K_SB_ELEMS, 0);
    let n_sb = k / Q4K_SB_ELEMS;
    let mut buf = vec![0u8; n * n_sb * Q4K_SB_BYTES];
    for col in 0..n {
        for sb in 0..n_sb {
            let off = (col * n_sb + sb) * Q4K_SB_BYTES;
            let d = 0.03 + 0.01 * ((col + sb) % 5) as f32;
            let dmin = 0.01 + 0.005 * ((col * 3 + sb) % 4) as f32;
            buf[off..off + 2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
            buf[off + 2..off + 4].copy_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
            for i in 0..12 {
                buf[off + 4 + i] =
                    ((col.wrapping_mul(3) + sb.wrapping_mul(5) + i * 7 + 1) & 0xFF) as u8;
            }
            for i in 0..128 {
                let lo = ((col * 3 + sb * 5 + i * 11) & 0x0F) as u8;
                let hi = ((col * 5 + sb * 3 + i * 13) & 0x0F) as u8;
                buf[off + 16 + i] = lo | (hi << 4);
            }
        }
    }
    buf
}

#[test]
fn exact_route_follows_small_m_policy() {
    let Some(dev) = gpu_device() else { return };
    let _lock = take_gpu_test_lock_logged();
    unsafe {
        std::env::remove_var("GRIM_DECODE_EXACT_GEMV");
        std::env::remove_var("GRIM_DOT_GEMV");
    }

    let (n, k) = (256usize, 256usize);
    let alloc = dev.allocator_handle();
    let ord = 0;
    let w_bytes = make_q4k_bytes(n, k);
    let w = RocmStorage::copy_from_host_raw_bytes(
        &w_bytes,
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q4K),
        },
        &alloc,
        ord,
    )
    .unwrap();
    let a_host: Vec<f32> = (0..k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let a = RocmStorage::copy_from_host(&a_host, &Shape::new(vec![1, k]), DType::F32, &alloc, ord)
        .unwrap();

    let run = |exact: bool| -> Vec<String> {
        let mut p = SmallMPolicy::seed(ModelFlavor::Qwen4);
        p.format.exact_decode_gemv = exact;
        let handle = std::sync::Arc::new(SmallMPolicyCell::new(p));
        reset_kernel_route_counters();
        with_small_m_policy(&handle, || {
            let _ = dev
                .quantized_matmul(
                    &a,
                    &w,
                    &[],
                    grim_tensor::QuantFormat::Q4K,
                    &Shape::new(vec![1, n]),
                )
                .unwrap();
        });
        dev.synchronize();
        kernel_route_snapshot()
            .into_iter()
            .map(|(k, _)| k)
            .collect()
    };

    let on = run(true);
    let off = run(false);
    assert!(
        off.iter().any(|k| k.contains("dot4_q4k")),
        "exact=false must route to a dot4 Q4_K kernel, got {off:?}"
    );
    assert!(
        !on.iter().any(|k| k.contains("dot4_q4k")),
        "exact=true must never route to a dot4 Q4_K kernel, got {on:?}"
    );
    assert!(
        on.iter().any(|k| k.contains("q4k")),
        "exact=true must still route to a Q4_K kernel, got {on:?}"
    );
    assert_ne!(on, off, "exact must change the route");
    eprintln!("[small-m-policy-route] exact on={on:?} off={off:?}");
}

#[test]
fn rows_route_follows_small_m_policy() {
    let Some(dev) = gpu_device() else { return };
    let _lock = take_gpu_test_lock_logged();
    unsafe { std::env::remove_var("GRIM_Q4K_ROWS_R2") };

    let (n, k) = (256usize, 256usize);
    let m = 2usize;
    let alloc = dev.allocator_handle();
    let ord = 0;
    let w = RocmStorage::copy_from_host_raw_bytes(
        &make_q4k_bytes(n, k),
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q4K),
        },
        &alloc,
        ord,
    )
    .unwrap();
    let a_host: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let a = RocmStorage::copy_from_host(&a_host, &Shape::new(vec![m, k]), DType::F32, &alloc, ord)
        .unwrap();

    let run = |r2_min: u8| -> Vec<String> {
        let mut p = SmallMPolicy::seed(ModelFlavor::Qwen4);
        p.format.rows_r2_min_m = r2_min;
        let handle = std::sync::Arc::new(SmallMPolicyCell::new(p));
        reset_kernel_route_counters();
        with_small_m_policy(&handle, || {
            let _ = dev
                .quantized_matmul(
                    &a,
                    &w,
                    &[],
                    grim_tensor::QuantFormat::Q4K,
                    &Shape::new(vec![m, n]),
                )
                .unwrap();
        });
        dev.synchronize();
        kernel_route_snapshot()
            .into_iter()
            .map(|(k, _)| k)
            .collect()
    };

    let on = run(2);
    let off = run(u8::MAX);
    assert!(
        on.iter().any(|k| k.contains("rows_r2")),
        "rows_r2_min_m=2 must route to rows_r2, got {on:?}"
    );
    assert!(
        !off.iter().any(|k| k.contains("rows_r2")),
        "rows_r2_min_m=MAX must never route to rows_r2, got {off:?}"
    );
    assert!(
        off.iter().any(|k| k.contains("q4k")),
        "rows off must still use a Q4_K kernel, got {off:?}"
    );
    eprintln!("[small-m-policy-route] rows on={on:?} off={off:?}");
}

#[test]
fn mtp_window_mode_follows_small_m_policy() {
    let Some(dev) = gpu_device() else { return };
    let _lock = take_gpu_test_lock_logged();
    unsafe {
        std::env::remove_var("GRIM_MTP_WINDOW_SHARED");
        std::env::remove_var("GRIM_MTP_WINDOW_MULTI");
        std::env::remove_var("GRIM_Q4K_WINDOW_ROWS");
    }

    let (n, k) = (256usize, 256usize);
    let m = 2usize;
    let alloc = dev.allocator_handle();
    let ord = 0;
    let w = RocmStorage::copy_from_host_raw_bytes(
        &make_q4k_bytes(n, k),
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q4K),
        },
        &alloc,
        ord,
    )
    .unwrap();
    let a_host: Vec<f32> = (0..m * k).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
    let a = RocmStorage::copy_from_host(&a_host, &Shape::new(vec![m, k]), DType::F32, &alloc, ord)
        .unwrap();

    let run = |mode: MtpWindowMode| -> Vec<String> {
        let mut p = SmallMPolicy::seed(ModelFlavor::Qwen4);
        p.family.mtp_window_mode = mode;
        let handle = std::sync::Arc::new(SmallMPolicyCell::new(p));
        reset_kernel_route_counters();
        with_small_m_policy(&handle, || {
            let _ = dev
                .quantized_matmul(
                    &a,
                    &w,
                    &[],
                    grim_tensor::QuantFormat::Q4K,
                    &Shape::new(vec![m, n]),
                )
                .unwrap();
        });
        dev.synchronize();
        kernel_route_snapshot()
            .into_iter()
            .map(|(k, _)| k)
            .collect()
    };

    let shared = run(MtpWindowMode::Shared);
    let rowwise = run(MtpWindowMode::Rowwise);
    assert!(
        shared.iter().any(|k| k.contains("4row_u4_multi")),
        "Shared must route to the multi-row window, got {shared:?}"
    );
    assert!(
        !rowwise.iter().any(|k| k.contains("4row_u4_multi")),
        "Rowwise must never route to the multi-row window, got {rowwise:?}"
    );
    assert!(
        rowwise.iter().any(|k| k.contains("rows_r2")),
        "Rowwise must fall to the bitwise rows_r2 arm, got {rowwise:?}"
    );
    eprintln!("[small-m-policy-route] window shared={shared:?} rowwise={rowwise:?}");
}

fn make_act(dev: &RocmDevice, m: usize, k: usize) -> RocmStorage {
    let alloc = dev.allocator_handle();
    let host: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    RocmStorage::copy_from_host(&host, &Shape::new(vec![m, k]), DType::F32, &alloc, 0).unwrap()
}

/// Arbitrary in-bounds weight bytes: the window decision is shape/flag only.
fn make_weight(
    dev: &RocmDevice,
    n: usize,
    k: usize,
    bytes_per_256: usize,
    scheme: KQuantScheme,
) -> RocmStorage {
    let alloc = dev.allocator_handle();
    let bytes: Vec<u8> = (0..n * (k / 256) * bytes_per_256)
        .map(|i| ((i * 37 + 11) & 0xFF) as u8)
        .collect();
    RocmStorage::copy_from_host_raw_bytes(
        &bytes,
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(scheme),
        },
        &alloc,
        0,
    )
    .unwrap()
}

fn window_route(
    dev: &RocmDevice,
    a: &RocmStorage,
    w: &RocmStorage,
    fmt: grim_tensor::QuantFormat,
    rows: usize,
    n: usize,
    mode: MtpWindowMode,
) -> Vec<String> {
    let mut p = SmallMPolicy::seed(ModelFlavor::Qwen4);
    p.family.mtp_window_mode = mode;
    let handle = std::sync::Arc::new(SmallMPolicyCell::new(p));
    reset_kernel_route_counters();
    with_small_m_policy(&handle, || {
        let _ = dev
            .quantized_matmul(a, w, &[], fmt, &Shape::new(vec![rows, n]))
            .unwrap();
    });
    dev.synchronize();
    kernel_route_snapshot()
        .into_iter()
        .map(|(k, _)| k)
        .collect()
}

fn route_with_policy(
    dev: &RocmDevice,
    a: &RocmStorage,
    w: &RocmStorage,
    fmt: grim_tensor::QuantFormat,
    rows: usize,
    n: usize,
    policy: SmallMPolicy,
) -> Vec<String> {
    let handle = std::sync::Arc::new(SmallMPolicyCell::new(policy));
    reset_kernel_route_counters();
    with_small_m_policy(&handle, || {
        let _ = dev
            .quantized_matmul(a, w, &[], fmt, &Shape::new(vec![rows, n]))
            .unwrap();
    });
    dev.synchronize();
    kernel_route_snapshot()
        .into_iter()
        .map(|(k, _)| k)
        .collect()
}

/// Golden route table: every touched site must select TODAY's default route
/// from each flavor's SEED policy (no overrides). A seed change that alters a
/// default route turns this red.
#[test]
fn seeded_policy_selects_todays_default_route_per_flavor() {
    let Some(dev) = gpu_device() else { return };
    let _lock = take_gpu_test_lock_logged();
    unsafe {
        for v in [
            "GRIM_DOT_GEMV",
            "GRIM_DOT_GEMV_LEGACY",
            "GRIM_DECODE_EXACT_GEMV",
            "GRIM_MTP_WINDOW_MULTI",
            "GRIM_MTP_WINDOW_SHARED",
            "GRIM_Q4K_ROWS_R2",
            "GRIM_Q5K_WINDOW_ROWS",
            "GRIM_QSA_KV_F32",
        ] {
            std::env::remove_var(v);
        }
    }
    let (n, k) = (256usize, 256usize);
    let w_q80 = RocmStorage::copy_from_host_raw_bytes(
        &q8_0_bytes(n, k),
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q80),
        },
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    let w_q4k = make_weight(&dev, n, k, 144, KQuantScheme::Q4K);
    let w_q5k = make_weight(&dev, n, k, 176, KQuantScheme::Q5K);
    let w_iq4xs = make_weight(&dev, n, k, 136, KQuantScheme::IQ4XS);
    let a1 = make_act(&dev, 1, k);
    let a2 = make_act(&dev, 2, k);
    let a4 = make_act(&dev, 4, k);

    for flavor in ModelFlavor::ALL {
        let seed = SmallMPolicy::seed(flavor);
        let r = route_with_policy(
            &dev,
            &a1,
            &w_q80,
            grim_tensor::QuantFormat::Q8_0,
            1,
            n,
            seed,
        );
        assert!(
            r.iter().any(|s| s.contains("dot4_q80_f32act_gemv_v2")),
            "{flavor} Q8_0 m=1 default changed: {r:?}"
        );
        let r = route_with_policy(&dev, &a2, &w_q4k, grim_tensor::QuantFormat::Q4K, 2, n, seed);
        assert!(
            r.iter().any(|s| s.contains("rows_r2")),
            "{flavor} Q4_K m=2 default changed: {r:?}"
        );
        let r = route_with_policy(&dev, &a4, &w_q5k, grim_tensor::QuantFormat::Q5K, 4, n, seed);
        assert!(
            r.iter().any(|s| s.contains("q5k") && s.contains("4row_u4")),
            "{flavor} Q5_K m=4 default changed: {r:?}"
        );
        let r = route_with_policy(
            &dev,
            &a4,
            &w_iq4xs,
            grim_tensor::QuantFormat::Iq4Xs,
            4,
            n,
            seed,
        );
        assert!(
            r.iter()
                .any(|s| s.contains("iq4xs") && s.contains("rows_hv4")),
            "{flavor} IQ4_XS m=4 default changed: {r:?}"
        );
        eprintln!("[small-m-policy-route] golden {flavor}: all four sites match today's defaults");
    }
}

#[test]
fn device_policy_install_clear_lifetime() {
    let Some(dev) = gpu_device() else { return };
    let _lock = take_gpu_test_lock_logged();
    assert!(
        dev.small_m_policy().is_none(),
        "starts uninstalled (phase one)"
    );
    let a = std::sync::Arc::new(SmallMPolicyCell::new(SmallMPolicy::seed(
        ModelFlavor::Qwen4,
    )));
    dev.install_small_m_policy(a);
    assert_eq!(
        dev.small_m_policy().unwrap().read().flavor,
        ModelFlavor::Qwen4
    );
    // Installing another family replaces the process-level slot; handle-scoped
    // reads still use their own handle (thread-local stack).
    let b = std::sync::Arc::new(SmallMPolicyCell::new(SmallMPolicy::seed(
        ModelFlavor::Inkling2Mini,
    )));
    dev.install_small_m_policy(b);
    assert_eq!(
        dev.small_m_policy().unwrap().read().flavor,
        ModelFlavor::Inkling2Mini
    );
    // Eviction/unload returns the device to phase one (arch seed reads).
    dev.clear_small_m_policy();
    assert!(dev.small_m_policy().is_none());
}

#[test]
fn q5k_window_follows_small_m_policy() {
    let Some(dev) = gpu_device() else { return };
    let _lock = take_gpu_test_lock_logged();
    unsafe {
        std::env::remove_var("GRIM_MTP_WINDOW_MULTI");
        std::env::remove_var("GRIM_MTP_WINDOW_SHARED");
        std::env::remove_var("GRIM_Q5K_WINDOW_ROWS");
    }
    let (n, k, m) = (256usize, 256usize, 4usize);
    let a = make_act(&dev, m, k);
    let w = make_weight(&dev, n, k, 176, KQuantScheme::Q5K);

    let multi = window_route(
        &dev,
        &a,
        &w,
        grim_tensor::QuantFormat::Q5K,
        m,
        n,
        MtpWindowMode::Multi,
    );
    let rowwise = window_route(
        &dev,
        &a,
        &w,
        grim_tensor::QuantFormat::Q5K,
        m,
        n,
        MtpWindowMode::Rowwise,
    );

    assert_ne!(multi, rowwise, "window mode must change the Q5_K route");
    assert!(
        rowwise
            .iter()
            .any(|k| k.contains("q5k") && k.contains("4row_u4")),
        "Rowwise must take the Q5_K window arm, got {rowwise:?}"
    );
    assert!(
        !multi
            .iter()
            .any(|k| k.contains("q5k") && k.contains("4row_u4")),
        "Multi must skip the Q5_K window arm, got {multi:?}"
    );
    eprintln!("[small-m-policy-route] q5k multi={multi:?} rowwise={rowwise:?}");
}

#[test]
fn iq4xs_window_shared_follows_small_m_policy() {
    let Some(dev) = gpu_device() else { return };
    let _lock = take_gpu_test_lock_logged();
    unsafe {
        std::env::remove_var("GRIM_MTP_WINDOW_MULTI");
        std::env::remove_var("GRIM_MTP_WINDOW_SHARED");
    }
    let (n, k, m) = (256usize, 256usize, 4usize);
    let a = make_act(&dev, m, k);
    let w = make_weight(&dev, n, k, 136, KQuantScheme::IQ4XS);

    let shared = window_route(
        &dev,
        &a,
        &w,
        grim_tensor::QuantFormat::Iq4Xs,
        m,
        n,
        MtpWindowMode::Shared,
    );
    let rowwise = window_route(
        &dev,
        &a,
        &w,
        grim_tensor::QuantFormat::Iq4Xs,
        m,
        n,
        MtpWindowMode::Rowwise,
    );

    assert_ne!(
        shared, rowwise,
        "shared window must change the IQ4_XS route"
    );
    assert!(
        shared
            .iter()
            .any(|k| k.contains("iq4xs") && k.contains("4row_u4_multi")),
        "Shared must take the IQ4_XS shared window, got {shared:?}"
    );
    eprintln!("[small-m-policy-route] iq4xs shared={shared:?} rowwise={rowwise:?}");
}
