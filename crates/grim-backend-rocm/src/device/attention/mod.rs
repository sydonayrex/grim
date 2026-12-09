//! Module root: the `AttentionOps` trait impl plus bare-impl launchers grouped
//! by kernel family (RoPE, flash decode, paged attention).

mod attention_ops;
pub mod fa_config;
mod flash_decode;
mod paged_attention;
mod rope;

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
        };
        dev.autotuner
            .lock()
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
