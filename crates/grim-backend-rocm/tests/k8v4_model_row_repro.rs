//! Reproduce the model-level K8V4 attention row difference at the kernel
//! level: identical q row, identical KV arena bytes and identical KV-length
//! scalar to the first verify window, then compare the split-K launch's row 0
//! against BOTH the eager M=1 pre-gate row and the decode graph's slot-7 row.
//!
//! Run: HIP_VISIBLE_DEVICES=1 GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!      --test k8v4_model_row_repro --release -- --ignored --nocapture

use grim_backend_rocm::RocmDevice;
use grim_tensor::{ArithType, CoreTensorOps, DType, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn f32ty() -> DType {
    DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    }
}
fn u8ty() -> DType {
    DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    }
}

fn read_f32(p: &str) -> Result<Vec<f32>, String> {
    let b = std::fs::read(p).map_err(|e| format!("{p}: {e}"))?;
    Ok(b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

#[test]
#[ignore = "device-gated: run with GRIM_GPU_TEST=1"]
fn splitk_reproduces_model_attention_row() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::MemoryOps as _;

    let e_dir = std::env::var("REPRO_EAGER_DIR").unwrap_or_else(|_| "/tmp/aep".into());
    let g_dir = std::env::var("REPRO_GRAPH_DIR").unwrap_or_else(|_| "/tmp/g16".into());
    let q = read_f32(&format!("{e_dir}/grim_attn_p000008_q_rope.bin"))?;
    let eager_pre = read_f32(&format!("{e_dir}/grim_attn_p000008_attn_pre_gate.bin"))?;
    let graph_slot = read_f32(&format!("{g_dir}/p000008_m2slot07.bin"))?;
    let k_bytes =
        std::fs::read(format!("{e_dir}/grim_kv_p000008_k.bin")).map_err(|e| e.to_string())?;
    let v_bytes =
        std::fs::read(format!("{e_dir}/grim_kv_p000008_v.bin")).map_err(|e| e.to_string())?;

    let (nh, nkv, hd) = (24usize, 4usize, 256usize);
    let n_q = nh * hd;
    assert_eq!(q.len(), n_q, "q row dump must be nh*hd f32");
    let past = 8u32;
    let steps = 3usize;

    let k_st = dev
        .from_cpu_bytes(&k_bytes, &Shape::from_slice(&[k_bytes.len()]), u8ty())
        .map_err(|e| e.to_string())?;
    let v_st = dev
        .from_cpu_bytes(&v_bytes, &Shape::from_slice(&[v_bytes.len()]), u8ty())
        .map_err(|e| e.to_string())?;
    let q_st = dev
        .from_cpu(&q, &Shape::from_slice(&[1, n_q]), f32ty())
        .map_err(|e| e.to_string())?;
    let out = dev
        .zeros(&Shape::from_slice(&[steps, n_q]), f32ty())
        .map_err(|e| e.to_string())?;
    let om = dev
        .zeros(&Shape::from_slice(&[steps, nh]), f32ty())
        .map_err(|e| e.to_string())?;
    let os = dev
        .zeros(&Shape::from_slice(&[steps, nh]), f32ty())
        .map_err(|e| e.to_string())?;
    let tot = dev
        .from_cpu(
            &[f32::from_bits(past as i32 as u32)],
            &Shape::from_slice(&[1]),
            f32ty(),
        )
        .map_err(|e| e.to_string())?;
    let _ = grim_backend_rocm::launch_qkv_attention_dev_batch_k8v4(
        &dev,
        q_st.as_ref(),
        k_st.as_ref(),
        v_st.as_ref(),
        out.as_ref(),
        om.as_ref(),
        os.as_ref(),
        tot.as_ref(),
        nh as u32,
        nkv as u32,
        hd as u32,
        steps as u32,
        steps as u32,
        1.0 / (hd as f32).sqrt(),
    )
    .map_err(|e| format!("splitk launch: {e}"))?;
    dev.synchronize();
    let got = out.to_cpu_vec_f32().map_err(|e| e.to_string())?;

    let report = |name: &str, a: &[f32], b: &[f32]| {
        let n = a.len().min(b.len());
        let md = (0..n).fold(0f32, |mx, i| mx.max((a[i] - b[i]).abs()));
        let top2 = |v: &[f32]| {
            let mut idx: Vec<usize> = (0..v.len()).collect();
            idx.sort_by(|&i, &j| v[j].total_cmp(&v[i]));
            (idx[0], v[idx[0]], idx[1], v[idx[1]])
        };
        let (ai, av, ai2, av2) = top2(&a[..n]);
        let (bi, bv, bi2, bv2) = top2(&b[..n]);
        eprintln!(
            "[repro] {name}: max {md:.4e} | splitk top2 [{ai}:{av:.3}] [{ai2}:{av2:.3}] | ref top2 [{bi}:{bv:.3}] [{bi2}:{bv2:.3}]"
        );
    };
    report("row0 vs eager pre-gate", &got[..n_q], &eager_pre);
    report("row0 vs graph slot7", &got[..n_q], &graph_slot[..n_q]);
    Ok(())
}
