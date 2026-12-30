//! Module root: the `AttentionOps` trait impl plus bare-impl launchers grouped
//! by kernel family (RoPE, flash decode, paged attention).

mod attention_ops;
/// Lane G tiered-KV seam (plan §4): peer partial merge (B2), overlap
/// execution (D2), certified residual epilogue (E2).
pub mod extend_attention;
pub mod fa_config;
mod flash_decode;
mod paged_attention;
/// Lane G: peer arena → storage bridge + D2D-primary peer hops (B2 fixes).
pub mod peer_arena_bridge;
mod rope;
/// Lane G D2: tiered attention step driver.
pub mod tiered_step;

#[allow(unused_imports)] // flat public API surface: `device::attention::<method>`
pub use attention_ops::*;
#[allow(unused_imports)]
pub use flash_decode::*;
#[allow(unused_imports)]
pub use paged_attention::*;
#[allow(unused_imports)]
pub use rope::*;

#[cfg(test)]
mod attention_dispatch_selection_tests {
    use crate::as_rocm;
    use crate::device::roc_device::RocmDevice;
    use grim_tensor::Shape;
    use grim_tensor::backend::BackendStorage;

    fn gpu_device() -> Option<RocmDevice> {
        if !crate::gpu_test_enabled() {
            eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
            return None;
        }
        std::panic::catch_unwind(|| RocmDevice::try_new(0).expect("RocmDevice::try_new")).ok()
    }

    #[test]
    fn flash_decode_min_kv_env_override() {
        let Some(dev) = gpu_device() else { return };
        // SAFETY: tests run single-threaded w.r.t. this env var (no other test reads it concurrently).
        unsafe { std::env::set_var("GRIM_FLASH_DECODE_MIN_KV", "77") };
        assert_eq!(dev.flash_decode_min_kv(), 77);
        unsafe { std::env::remove_var("GRIM_FLASH_DECODE_MIN_KV") };
    }

    #[test]
    fn flash_decode_min_kv_arch_default() {
        let Some(dev) = gpu_device() else { return };
        let expected = if dev.is_rdna34 { 256 } else { 512 };
        assert_eq!(dev.flash_decode_min_kv(), expected);
    }

    #[test]
    fn flash_decode_split_count_static_heuristic() {
        use grim_tensor::{CoreTensorOps, DType};
        let Some(dev) = gpu_device() else { return };
        // GRIM_ATTENTION_AUTOTUNE unset -> pure heuristic; the storages are
        // never dereferenced on this path, so 1-element buffers suffice.
        let mk = || -> Box<dyn BackendStorage> {
            CoreTensorOps::from_cpu(&dev, &[0.0f32], &Shape::new(vec![1]), DType::F32)
                .expect("from_cpu")
        };
        let (qb, kb, vb, ob) = (mk(), mk(), mk(), mk());
        let q = as_rocm(qb.as_ref()).expect("rocm storage");
        let k = as_rocm(kb.as_ref()).expect("rocm storage");
        let v = as_rocm(vb.as_ref()).expect("rocm storage");
        let o = as_rocm(ob.as_ref()).expect("rocm storage");
        let split = |kv: usize| dev.flash_decode_split_count(q, k, v, o, 8, 8, 64, kv);
        assert_eq!(split(100), 2, "kv_len=100 -> clamp(0,2,64)=2");
        assert_eq!(split(1024), 4, "kv_len=1024 -> 1024/256 = 4");
        assert_eq!(split(1 << 20), 64, "kv_len=1M -> clamp saturates at 64");
    }

    #[test]
    fn deterministic_flag_ignores_autotune_cache() {
        use grim_tensor::{CoreTensorOps, DType};
        let Some(dev) = gpu_device() else { return };
        // Seed the autotune cache with a split count that is NOT the static
        // heuristic for kv_len=777 (777/256 = 3). Key params are distinct from
        // the heuristic test's (8, 64) so this entry cannot disturb it.
        let arch: &'static str = Box::leak(dev.gpu_target_str().to_string().into_boxed_str());
        let key = crate::autotune::KernelKey {
            kernel: "grim_flash_decode",
            gpu_arch: arch,
            m: 5,
            n: 32,
            k: crate::device::attention::bucket_kv_len(777),
        };
        let cfg = crate::autotune::AutotuneConfig {
            block_dim: 256,
            tile_kv: 7,
            grid_stride: 1,
            cycles_per_invocation: 0,
            spec_gamma: 4,
            spec_acceptance_threshold: 0.6,
            spec_alpha: 0.0,
            split_k: 0,
            arm: 0,
        };
        dev.autotuner
            .write()
            .expect("autotuner lock")
            .record(key, cfg)
            .expect("seed autotune cache");
        let mk = || -> Box<dyn BackendStorage> {
            CoreTensorOps::from_cpu(&dev, &[0.0f32], &Shape::new(vec![1]), DType::F32)
                .expect("from_cpu")
        };
        let (qb, kb, vb, ob) = (mk(), mk(), mk(), mk());
        let q = as_rocm(qb.as_ref()).expect("rocm storage");
        let k = as_rocm(kb.as_ref()).expect("rocm storage");
        let v = as_rocm(vb.as_ref()).expect("rocm storage");
        let o = as_rocm(ob.as_ref()).expect("rocm storage");
        // SAFETY: no other test in this binary reads GRIM_ATTN_DETERMINISTIC.
        unsafe { std::env::set_var("GRIM_ATTN_DETERMINISTIC", "1") };
        let split = dev.flash_decode_split_count(q, k, v, o, 5, 8, 32, 777);
        unsafe { std::env::remove_var("GRIM_ATTN_DETERMINISTIC") };
        assert_eq!(
            split, 3,
            "GRIM_ATTN_DETERMINISTIC must return the static heuristic, not the cached 7"
        );
    }

    #[test]
    fn mtp_mode_forces_deterministic_split() {
        use crate::device::attention::attn_deterministic_from;
        assert!(!attn_deterministic_from(None, None));
        assert!(!attn_deterministic_from(Some("0"), Some("off")));
        assert!(attn_deterministic_from(Some("1"), None));
        assert!(attn_deterministic_from(Some("true"), None));
        assert!(attn_deterministic_from(None, Some("auto")));
        assert!(attn_deterministic_from(None, Some("on")));
        assert!(attn_deterministic_from(Some("0"), Some("on")));
    }

    #[test]
    fn autotune_attention_block_dim_gated_off() {
        let Some(dev) = gpu_device() else { return };
        let key = crate::autotune::KernelKey {
            kernel: "grim_flash_decode",
            gpu_arch: "gfxTest",
            m: 8,
            n: 64,
            k: 8192,
        };
        let mut called = 0;
        let r = dev.autotune_attention_block_dim(key, 128, 8192, 4096, |_| {
            called += 1;
            Ok(())
        });
        assert!(r.is_none(), "autotune disabled -> no sweep");
        assert_eq!(called, 0, "launch closure must not run when gated off");
    }

    #[test]
    fn autotune_attention_block_dim_kv_below_min() {
        let Some(dev) = gpu_device() else { return };
        let key = crate::autotune::KernelKey {
            kernel: "grim_flash_decode",
            gpu_arch: "gfxTest",
            m: 8,
            n: 64,
            k: 128,
        };
        let mut called = 0;
        let r = dev.autotune_attention_block_dim(key, 128, 128, 4096, |_| {
            called += 1;
            Ok(())
        });
        assert!(r.is_none(), "kv below min_kv_len -> no sweep");
        assert_eq!(called, 0);
    }
}

#[cfg(test)]
mod arena_attention_row_tests {
    use crate::device::roc_device::RocmDevice;
    use grim_tensor::backend::BackendStorage;
    use grim_tensor::{CoreTensorOps, DType, Shape};

    fn gpu_device() -> Option<RocmDevice> {
        if !crate::gpu_test_enabled() {
            eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
            return None;
        }
        std::panic::catch_unwind(|| RocmDevice::try_new(0).expect("RocmDevice::try_new")).ok()
    }

    fn f32_buf(dev: &RocmDevice, data: &[f32], shape: Vec<usize>) -> Box<dyn BackendStorage> {
        CoreTensorOps::from_cpu(dev, data, &Shape::new(shape), DType::F32).expect("from_cpu f32")
    }

    fn zeros(dev: &RocmDevice, shape: Vec<usize>) -> Box<dyn BackendStorage> {
        CoreTensorOps::zeros(dev, &Shape::new(shape), DType::F32).expect("zeros f32")
    }

    /// Row `i` of an M=2 batched arena-attention launch must be bit-equal to a
    /// plain M=1 launch at the same KV length: query 0 of a window over
    /// `[past, past+1]` may only see KV `[0..=past]`, exactly the M=1 range.
    /// This is the kernel-level check for "row 0 reads row 1's slot" / an
    /// off-by-one in the causal mask.
    #[test]
    fn dev_batch_attention_m2_rows_match_m1_launches() {
        use crate::kernels::qkv_attention::{KvRingPolicy, launch_qkv_attention_dev_batch};
        let Some(dev) = gpu_device() else { return };
        let (nh, nkv, hd) = (4usize, 2usize, 64usize);
        let past = 300usize;
        let total_rows = past + 2;
        let stride = total_rows * nkv * hd;
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();

        let q_host: Vec<f32> = (0..2 * nh * hd)
            .map(|i| ((i * 13 + 5) as f32 * 0.01).sin())
            .collect();
        let k_host: Vec<f32> = (0..stride)
            .map(|i| ((i * 7 + 1) as f32 * 0.003).cos())
            .collect();
        let v_host: Vec<f32> = (0..stride)
            .map(|i| ((i * 11 + 2) as f32 * 0.002).sin())
            .collect();

        let q = f32_buf(&dev, &q_host, vec![2, nh * hd]);
        let k = f32_buf(&dev, &k_host, vec![total_rows, nkv * hd]);
        let v = f32_buf(&dev, &v_host, vec![total_rows, nkv * hd]);
        let dummy = zeros(&dev, vec![1]);

        // `layer_totals` is an f32-typed storage holding an i32 bit pattern
        // (the graph writes it with a bump-i32 node), so write the pattern.
        let total = f32_buf(&dev, &[f32::from_bits(past as u32)], vec![1]);
        let out = zeros(&dev, vec![2, nh * hd]);
        let mx = zeros(&dev, vec![2, nh]);
        let sm = zeros(&dev, vec![2, nh]);
        launch_qkv_attention_dev_batch(
            &dev,
            q.as_ref(),
            k.as_ref(),
            v.as_ref(),
            out.as_ref(),
            mx.as_ref(),
            sm.as_ref(),
            total.as_ref(),
            nh as u32,
            nkv as u32,
            hd as u32,
            2,
            2,
            inv_sqrt_d,
            0,
            0.0,
            dummy.as_ref(),
            0,
            0,
            dummy.as_ref(),
            0,
            1,
            stride,
            KvRingPolicy::UNLIMITED,
        )
        .expect("M=2 launch");
        dev.synchronize();
        let win = out.to_cpu_vec_f32().expect("read M=2 out");
        assert_eq!(win.len(), 2 * nh * hd);

        let run_ref = |row: usize, past_rows: usize| -> Vec<f32> {
            let qr = f32_buf(
                &dev,
                &q_host[row * nh * hd..(row + 1) * nh * hd],
                vec![1, nh * hd],
            );
            let outr = zeros(&dev, vec![1, nh * hd]);
            let tot = f32_buf(&dev, &[f32::from_bits(past_rows as u32)], vec![1]);
            launch_qkv_attention_dev_batch(
                &dev,
                qr.as_ref(),
                k.as_ref(),
                v.as_ref(),
                outr.as_ref(),
                mx.as_ref(),
                sm.as_ref(),
                tot.as_ref(),
                nh as u32,
                nkv as u32,
                hd as u32,
                1,
                1,
                inv_sqrt_d,
                0,
                0.0,
                dummy.as_ref(),
                0,
                0,
                dummy.as_ref(),
                0,
                1,
                stride,
                KvRingPolicy::UNLIMITED,
            )
            .expect("M=1 launch");
            dev.synchronize();
            outr.to_cpu_vec_f32().expect("read M=1 out")
        };
        for row in 0..2 {
            let r = run_ref(row, past + row);
            let w = &win[row * nh * hd..(row + 1) * nh * hd];
            let ndiff = w
                .iter()
                .zip(&r)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let max_abs = w
                .iter()
                .zip(&r)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "[arena-row] row {row}: ndiff={ndiff}/{} max_abs={max_abs:.6e}",
                w.len()
            );
            assert_eq!(
                w.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                r.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "M=2 row {row} != M=1 launch at kv_len {}",
                past + row + 1
            );
        }
    }
}
