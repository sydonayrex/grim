//! Real-tensor GPU-vs-CPU parity sweep over ALL 24 layers × 6 attention projections
//! (`144` tensors) in `models/neutrino/neutrino-2-packed.gguf`.
//!
//! RUN: GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test -p grim-models-transformer \
//!      --test neutrino2_nf_real_parity -- --nocapture

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use grim_backend_rocm::RocmStorage;
use grim_format::tprov::GgufProvider;
use grim_models_transformer::neutrino2_loader::{
    decode_nf_matrix, dispatch_neutrino_nf_gemv, dispatch_neutrino_nf_rot_t,
    load_neutrino_f32, load_neutrino_nf_linear, upload_nf_table,
};
use grim_nn::WeightSource;
use grim_quant::neutrino::NfTable;
use grim_tensor::{CoreTensorOps, DType, Device, QuantProvenance, Shape, Tensor};

#[test]
fn test_neutrino2_nf_real_all_layers_parity() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let Some(rocm) = grim_backend_rocm::require_gpu_device() else {
        return;
    };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    let path = Path::new("/drive/bigfast/grim/models/neutrino/neutrino-2-packed.gguf");
    if !path.exists() {
        eprintln!("skipping: {} not found", path.display());
        return;
    }
    let provider = GgufProvider::open(path.to_str().unwrap()).expect("open neutrino-2-packed.gguf");
    let ws = WeightSource::root(&provider, Device::Rocm(0));

    let nf_raw = ws.get_raw_packed("nf_table").expect("nf_table");
    let nf_table = NfTable::from_le_bytes(&nf_raw.bytes).expect("NfTable::from_le_bytes");
    let nf_table_dev = upload_nf_table(&ws, 0).expect("upload_nf_table");

    let mut seed = 0xCAFE_BABEu32;
    let mut next_f32 = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        ((seed % 2000) as f32 - 1000.0) * 0.002
    };

    let projs = ["attn_q", "attn_k", "attn_v", "attn_gate", "attn_rel", "attn_output"];
    let mut seen_cfg: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut worst_abs = 0.0f32;
    let mut worst_name = String::new();
    let mut failures = 0usize;
    let mut checked = 0usize;

    for li in 0..24usize {
        let q_rot_sign = load_neutrino_f32(&ws, &format!("blk.{li}.attn_q.nf_rot_sign")).unwrap();
        let q_rot_q = load_neutrino_f32(&ws, &format!("blk.{li}.attn_q.nf_rot_q")).unwrap();
        let q_qdim = (q_rot_q.len() as f64).sqrt().round() as usize;

        let o_rot_sign = load_neutrino_f32(&ws, &format!("blk.{li}.attn_output.nf_rot_sign")).unwrap();
        let o_rot_q = load_neutrino_f32(&ws, &format!("blk.{li}.attn_output.nf_rot_q")).unwrap();
        let o_qdim = (o_rot_q.len() as f64).sqrt().round() as usize;

        for proj in projs {
            let base = format!("blk.{li}.{proj}");
            let data_name = format!("{base}.nf_data");
            let meta = ws.meta(&data_name).expect(&data_name);
            let rows = meta.shape[0] * 32;
            let (cols, rot_sign, rot_q, q_dim) = if proj == "attn_output" {
                (3072usize, &o_rot_sign[..], &o_rot_q[..], o_qdim)
            } else {
                (2304usize, &q_rot_sign[..], &q_rot_q[..], q_qdim)
            };

            let nf_lin = load_neutrino_nf_linear(&ws, &base, rows, cols, rot_sign, rot_q, q_dim, 0)
                .expect("load_neutrino_nf_linear");
            seen_cfg.insert((nf_lin.bits, nf_lin.group_size));

            let w_cpu = decode_nf_matrix(
                &ws,
                &base,
                &nf_table,
                rows,
                cols,
                nf_lin.bits,
                nf_lin.group_size,
                rot_sign,
                rot_q,
                q_dim,
            )
            .expect("decode_nf_matrix");

            let x: Vec<f32> = (0..cols).map(|_| next_f32()).collect();
            let x_st = RocmStorage::copy_from_host(
                &x,
                &Shape::new(vec![1, cols]),
                DType::F32,
                &rocm.allocator_handle(),
                rocm.ordinal(),
            )
            .expect("upload x");
            let x_tensor = Tensor::new(
                Arc::new(x_st),
                Shape::new(vec![1, cols]),
                DType::F32,
                QuantProvenance::default(),
                Device::Rocm(0),
            );

            let x_rot = rocm
                .zeros(&Shape::new(vec![1, cols]), DType::F32)
                .expect("alloc x_rot");
            dispatch_neutrino_nf_rot_t(&rocm, &nf_lin, x_tensor.storage().as_ref(), x_rot.as_ref(), 1)
                .expect("dispatch_neutrino_nf_rot_t");

            let out_st = rocm
                .zeros(&Shape::new(vec![1, rows]), DType::F32)
                .expect("alloc out");
            dispatch_neutrino_nf_gemv(
                &rocm,
                &nf_lin,
                nf_table_dev.as_ref(),
                x_rot.as_ref(),
                out_st.as_ref(),
                1,
            )
            .expect("dispatch_neutrino_nf_gemv");

            if let (Some(a_lin), Some(b_lin)) = (&nf_lin.corr_a_lin, &nf_lin.corr_b_lin) {
                let mid = b_lin.forward(&x_tensor).expect("corr_b forward");
                let corr = a_lin.forward(&mid).expect("corr_a forward");
                rocm.inkling2_add_inplace(out_st.as_ref(), corr.storage().as_ref(), rows)
                    .expect("add_inplace corr");
            }
            rocm.synchronize();

            let y_bytes = out_st
                .as_any()
                .downcast_ref::<RocmStorage>()
                .expect("RocmStorage")
                .copy_to_host()
                .expect("download y");
            let y_gpu: Vec<f32> = y_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            let mut max_abs = 0.0f32;
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += w_cpu[r * cols + c] * x[c];
                }
                let diff = (y_gpu[r] - acc).abs();
                if diff > max_abs {
                    max_abs = diff;
                }
            }
            checked += 1;
            if max_abs > worst_abs {
                worst_abs = max_abs;
                worst_name = format!("{base} (bits={}, gs={}, corr_rank={})", nf_lin.bits, nf_lin.group_size, nf_lin.corr_rank);
            }
            if max_abs > 1e-3 {
                failures += 1;
                eprintln!(
                    "FAIL {base} (bits={}, gs={}, rows={rows}, cols={cols}, corr_rank={}): max_abs={max_abs:.4e}",
                    nf_lin.bits, nf_lin.group_size, nf_lin.corr_rank
                );
            }
        }
    }
    eprintln!(
        "checked={checked} failures={failures} seen_cfg={seen_cfg:?} worst={worst_name} max_abs={worst_abs:.4e}"
    );
    assert_eq!(failures, 0, "{failures}/{checked} tensors failed parity");
}
