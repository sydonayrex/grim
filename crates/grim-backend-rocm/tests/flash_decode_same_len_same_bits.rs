//! Same KV length must give the same FlashDecoding bits regardless of what
//! the autotune cache holds for the KV bucket.
//!
//! The autotune key is `(num_heads, head_dim, bucket_kv_len)`, not the exact KV
//! length, so a split count recorded at one length is served at another. An
//! MTP verify-window row must be bit-equal to the same row run as plain M=1
//! decode, which requires the split count (and the stage-2 merge order) to be
//! a pure function of the KV length: `GRIM_ATTN_DETERMINISTIC=1`.
//!
//! One test per binary on purpose: the flag is cached for the process and the
//! autotune cache is loaded from the cwd at device creation, so this test owns
//! both.

use grim_backend_rocm::AttentionOps;
use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::autotune::{AutotuneConfig, Autotuner, KernelKey};
use grim_tensor::backend::BackendStorage;
use grim_tensor::{CoreTensorOps, Shape, dtype::DType};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn h2d(dev: &RocmDevice, data: &[f32], shape: &Shape) -> Box<dyn BackendStorage> {
    CoreTensorOps::from_cpu(dev, data, shape, DType::F32).expect("from_cpu")
}

#[test]
fn flash_decode_same_len_same_bits_across_autotune_state() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1 to run");
        return;
    }

    let (nh, nkv, hd, kv) = (4usize, 2usize, 64usize, 777usize);
    // 777 / 256 = 3; the bucket is next_power_of_two(777) = 1024.
    let heuristic = (kv / 256).clamp(2, 64);
    let cached_split = 7usize;
    assert_ne!(cached_split, heuristic, "the seeded split must differ");

    // Seed a fake autotune cache in a private cwd: the device loads
    // `.autotune_cache/{gpu_target}.json` from the cwd at creation, and
    // `flash_decode_split_count` would serve this entry for kv=777 without
    // the deterministic flag.
    let arch = grim_backend_rocm::device::util::detect_gpu_arch(0);
    let arch_static: &'static str = Box::leak(arch.clone().into_boxed_str());
    let tmp = std::env::temp_dir().join(format!("grim-flash-det-{}", std::process::id()));
    let cache_dir = tmp.join(".autotune_cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");
    let mut tuner = Autotuner::for_device(0, arch_static);
    tuner
        .record(
            KernelKey {
                kernel: "grim_flash_decode",
                gpu_arch: arch_static,
                m: nh,
                n: hd,
                k: 1024,
            },
            AutotuneConfig {
                block_dim: 256,
                tile_kv: cached_split as u32,
                grid_stride: 1,
                cycles_per_invocation: 0,
                spec_gamma: 4,
                spec_acceptance_threshold: 0.6,
                spec_alpha: 0.0,
                split_k: 0,
                arm: 0,
            },
        )
        .expect("seed autotune entry");
    tuner
        .save_to_file(&cache_dir.join(format!("{arch}.json")))
        .expect("write autotune cache");

    let prev_cwd = std::env::current_dir().expect("cwd");
    std::env::set_current_dir(&tmp).expect("chdir to seeded cache");
    // SAFETY: this binary has one test; the flag is set before the first
    // split-count read in the process.
    unsafe { std::env::set_var("GRIM_ATTN_DETERMINISTIC", "1") };

    let result = std::panic::catch_unwind(|| {
        let Some(dev) = grim_backend_rocm::require_gpu_device() else {
            eprintln!("[SKIP] no GPU");
            return;
        };

        let q: Vec<f32> = (0..nh * hd)
            .map(|i| ((i * 13 + 5) as f32 * 0.01).sin())
            .collect();
        let k: Vec<f32> = (0..kv * nkv * hd)
            .map(|i| ((i * 7 + 1) as f32 * 0.003).cos())
            .collect();
        let v: Vec<f32> = (0..kv * nkv * hd)
            .map(|i| ((i * 11 + 2) as f32 * 0.002).sin())
            .collect();
        let q_st = h2d(&dev, &q, &Shape::new(vec![1, nh * hd]));
        let k_st = h2d(&dev, &k, &Shape::new(vec![kv, nkv * hd]));
        let v_st = h2d(&dev, &v, &Shape::new(vec![kv, nkv * hd]));
        let out_shape = Shape::new(vec![1, nh * hd]);

        // The production entry point that consults the split heuristic.
        let (o, h) = dev
            .qkv_attention(
                q_st.as_ref(),
                k_st.as_ref(),
                v_st.as_ref(),
                nkv,
                kv,
                0,
                None,
                &out_shape,
                None,
                None,
            )
            .expect("qkv_attention launch");
        h.synchronize().expect("sync op");
        let op_bits = bits(&o.to_cpu_vec_f32().expect("op readback"));

        // References through the SAME kernel with explicit split counts.
        let run = |splits: usize| -> Vec<u32> {
            let out = CoreTensorOps::zeros(&dev, &out_shape, DType::F32).expect("out zeros");
            let out_s =
                grim_backend_rocm::device::util::as_rocm(out.as_ref()).expect("rocm out storage");
            dev.launch_flash_decode(
                grim_backend_rocm::device::util::as_rocm(q_st.as_ref()).expect("q"),
                grim_backend_rocm::device::util::as_rocm(k_st.as_ref()).expect("k"),
                grim_backend_rocm::device::util::as_rocm(v_st.as_ref()).expect("v"),
                out_s,
                nh,
                nkv,
                hd,
                kv,
                splits,
            )
            .expect("launch_flash_decode");
            dev.synchronize();
            bits(&out.to_cpu_vec_f32().expect("ref readback"))
        };
        let ref_heuristic = run(heuristic);
        let ref_cached = run(cached_split);

        assert_eq!(
            op_bits, ref_heuristic,
            "GRIM_ATTN_DETERMINISTIC=1 must use the heuristic split {heuristic}, \
             not the autotune-cached {cached_split}"
        );
        if ref_heuristic != ref_cached {
            assert_ne!(
                op_bits, ref_cached,
                "op output matches the cached-split reference - the cache was served"
            );
        } else {
            eprintln!(
                "[flash-det] splits {heuristic} and {cached_split} happen to give identical \
                 bits; the cache-state discriminant is vacuous for this input"
            );
        }
    });

    std::env::set_current_dir(&prev_cwd).expect("restore cwd");
    // SAFETY: see above; keep the process clean for any rerun in-process.
    unsafe { std::env::remove_var("GRIM_ATTN_DETERMINISTIC") };
    let _ = std::fs::remove_dir_all(&tmp);
    if let Err(e) = result {
        std::panic::resume_unwind(e);
    }
}
