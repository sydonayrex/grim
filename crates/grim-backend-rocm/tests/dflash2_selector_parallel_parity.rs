//! Parity + launch-geometry guard for the parallel DFlash2 selector/top16 kernels.
//!
//! Run: `GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!      --test dflash2_selector_parallel_parity`

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::kernels::dflash2::{
    DFLASH2_HIP_SRC, launch_dflash2_select_on_stream, launch_dflash2_topk16_rows_on_stream,
};
use grim_tensor::{CoreTensorOps, DType, MemoryOps, Shape};

const TOPK: usize = 16;
const RANK: usize = 256;
const SOFTCAP: f32 = 30.0;

fn cpu_reference(
    cand: &[u32],
    unary: &[f32],
    hp: &[f32],
    prev_cb: &[f32],
    next_cb: &[f32],
    anchor: u32,
    steps: usize,
) -> (Vec<u32>, Vec<f32>) {
    let mut out_tokens = vec![0u32; steps];
    let mut out_conf = vec![0.0f32; steps];
    let mut prev_tok = anchor;
    for s in 0..steps {
        let hp_row = &hp[s * RANK..(s + 1) * RANK];
        let prev_row = &prev_cb[prev_tok as usize * RANK..(prev_tok as usize + 1) * RANK];
        let mut best_tok = cand[s * TOPK];
        let mut best_score = -1e30f32;
        let mut max_s = -1e30f32;
        for k in 0..TOPK {
            let tok = cand[s * TOPK + k] as usize;
            let next_row = &next_cb[tok * RANK..(tok + 1) * RANK];
            let mut edge = 0.0f32;
            for r in 0..RANK {
                edge += prev_row[r] * next_row[r] * hp_row[r];
            }
            let score = unary[s * TOPK + k] + edge;
            if score > max_s {
                max_s = score;
            }
            if score > best_score {
                best_score = score;
                best_tok = tok as u32;
            }
        }
        let mut sum_e = 0.0f32;
        for k in 0..TOPK {
            let tok = cand[s * TOPK + k] as usize;
            let next_row = &next_cb[tok * RANK..(tok + 1) * RANK];
            let mut edge = 0.0f32;
            for r in 0..RANK {
                edge += prev_row[r] * next_row[r] * hp_row[r];
            }
            sum_e += (unary[s * TOPK + k] + edge - max_s).exp();
        }
        let mut lse = max_s + sum_e.ln();
        if SOFTCAP > 0.0 {
            lse = SOFTCAP * (lse / SOFTCAP).tanh();
        }
        out_tokens[s] = best_tok;
        out_conf[s] = lse;
        prev_tok = best_tok;
    }
    (out_tokens, out_conf)
}

fn synthetic_inputs(
    max_steps: usize,
    max_m: usize,
) -> (Vec<u32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, u32) {
    let vocab = max_m * max_steps * TOPK + 16;
    let mut cand = Vec::with_capacity(max_steps * TOPK);
    let mut unary = Vec::with_capacity(max_steps * TOPK);
    for s in 0..max_steps {
        for k in 0..TOPK {
            let id = ((s * 37 + k * 13 + 3) % vocab) as u32 + 1;
            cand.push(id);
            // Well-separated deterministic scores; index 0 gets a small edge bonus
            // so the greedy walk stays deterministic across summation orders.
            unary.push(0.4 * k as f32 + 0.02 * (s as f32));
        }
    }
    let hp: Vec<f32> = (0..max_steps * RANK)
        .map(|i| 0.5 + 0.01 * ((i * 7) % 29) as f32)
        .collect();
    let cb: Vec<f32> = (0..vocab * RANK)
        .map(|i| 0.25 + 0.03 * ((i * 11) % 31) as f32)
        .collect();
    (cand, unary, hp, cb.clone(), cb, 7)
}

pub fn assert_selector_parity(max_m: usize, max_steps: usize, conf_tol: f32) {
    let dev = RocmDevice::new(0);
    let stream = dev
        .create_non_blocking_stream()
        .expect("create stream")
        .cast::<grim_hip_sys::ihipStream_t>();
    let (cand, unary, hp, prev_cb, next_cb, anchor) = synthetic_inputs(max_steps, max_m);
    let vocab = prev_cb.len() / RANK;

    let d_cand = MemoryOps::from_cpu_bytes(
        &dev,
        &cand
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<u8>>(),
        &Shape::new(vec![cand.len()]),
        DType::U32,
    )
    .unwrap();
    let d_unary =
        CoreTensorOps::from_cpu(&dev, &unary, &Shape::new(vec![unary.len()]), DType::F32).unwrap();
    let d_hp = CoreTensorOps::from_cpu(&dev, &hp, &Shape::new(vec![hp.len()]), DType::F32).unwrap();
    let d_prev =
        CoreTensorOps::from_cpu(&dev, &prev_cb, &Shape::new(vec![prev_cb.len()]), DType::F32)
            .unwrap();
    let d_next =
        CoreTensorOps::from_cpu(&dev, &next_cb, &Shape::new(vec![next_cb.len()]), DType::F32)
            .unwrap();
    let d_anchor = MemoryOps::from_cpu_bytes(
        &dev,
        &anchor.to_le_bytes(),
        &Shape::new(vec![1]),
        DType::U32,
    )
    .unwrap();

    for m in 2..=max_m {
        for steps in 1..=max_steps {
            let d_out = MemoryOps::from_cpu_bytes(
                &dev,
                &vec![0u8; steps * 4],
                &Shape::new(vec![steps]),
                DType::U32,
            )
            .unwrap();
            let d_conf = CoreTensorOps::from_cpu(
                &dev,
                &vec![0.0f32; steps],
                &Shape::new(vec![steps]),
                DType::F32,
            )
            .unwrap();
            launch_dflash2_select_on_stream(
                &dev,
                d_cand.device_ptr().unwrap(),
                d_unary.device_ptr().unwrap(),
                d_hp.device_ptr().unwrap(),
                d_prev.device_ptr().unwrap(),
                d_next.device_ptr().unwrap(),
                d_out.device_ptr().unwrap(),
                d_conf.device_ptr().unwrap(),
                d_anchor.device_ptr().unwrap(),
                steps as i32,
                TOPK as i32,
                RANK as i32,
                SOFTCAP,
                stream,
            )
            .expect("launch grim_dflash2_select_f32");
            unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
            let got_ids = d_out.to_cpu_vec_u32().expect("read ids");
            let _ = vocab;
            let got_conf = d_conf.to_cpu_vec_f32().expect("read conf");
            let (want_ids, want_conf) =
                cpu_reference(&cand, &unary, &hp, &prev_cb, &next_cb, anchor, steps);
            assert_eq!(
                got_ids, want_ids,
                "selector ids mismatch m={m} steps={steps}"
            );
            for s in 0..steps {
                assert!(
                    (got_conf[s] - want_conf[s]).abs() <= conf_tol,
                    "selector conf mismatch m={m} steps={steps} s={s}: got={} want={}",
                    got_conf[s],
                    want_conf[s]
                );
            }
        }
    }
    unsafe { grim_hip_sys::hipStreamDestroy(stream) };
}

fn dflash2_kernel_source() -> String {
    std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/kernels/dflash2.rs"
    ))
    .unwrap()
}

#[test]
fn parallel_selector_is_warp_parallel() {
    let src = dflash2_kernel_source();
    let launch = src[src.find("pub fn launch_dflash2_select_on_stream").unwrap()..].to_string();
    let launch = &launch[..launch
        .find("/// Launch `grim_dflash2_slot_rope_f32`")
        .unwrap()];
    assert!(
        launch.contains("HipDim3::new(512, 1, 1)"),
        "grim_dflash2_select_f32 must launch 16 warps (512 threads) for topk=16 rank=256"
    );
    assert!(
        DFLASH2_HIP_SRC.contains("sh_edge[16][32]"),
        "parallel selector needs a per-candidate warp reduction table"
    );
}

#[test]
fn parallel_top16_merge_is_two_phase() {
    let src = dflash2_kernel_source();
    assert!(
        src.contains("grim_dflash2_topk16_merge_f32"),
        "parallel top16 merge kernel missing"
    );
}

#[test]
fn parallel_selector_matches_serial_reference() {
    if std::env::var("GRIM_GPU_TEST").is_err() && std::env::var("GRIM_RUN_GPU_TEST").is_err() {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1 to run");
        return;
    }
    assert_selector_parity(5, 7, 1e-5);
}

#[test]
fn parallel_top16_merge_matches_serial_reference() {
    if std::env::var("GRIM_GPU_TEST").is_err() && std::env::var("GRIM_RUN_GPU_TEST").is_err() {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1 to run");
        return;
    }
    let dev = RocmDevice::new(0);
    let stream = dev
        .create_non_blocking_stream()
        .expect("create stream")
        .cast::<grim_hip_sys::ihipStream_t>();
    let rows = 3usize;
    let valid_vocab = 1024usize;
    let row_stride = 1024usize;
    let k = 16usize;
    let mut logits = vec![0.0f32; rows * row_stride];
    for r in 0..rows {
        for j in 0..valid_vocab {
            logits[r * row_stride + j] = ((j * 17 + r * 31) % 977) as f32 * 0.01;
        }
    }
    let d_logits = CoreTensorOps::from_cpu(
        &dev,
        &logits,
        &Shape::new(vec![rows * row_stride]),
        DType::F32,
    )
    .unwrap();
    let d_ids = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; rows * k * 4],
        &Shape::new(vec![rows * k]),
        DType::U32,
    )
    .unwrap();
    let d_vals = CoreTensorOps::from_cpu(
        &dev,
        &vec![0.0f32; rows * k],
        &Shape::new(vec![rows * k]),
        DType::F32,
    )
    .unwrap();
    launch_dflash2_topk16_rows_on_stream(
        &dev,
        d_logits.device_ptr().unwrap(),
        d_ids.device_ptr().unwrap(),
        d_vals.device_ptr().unwrap(),
        rows as i32,
        row_stride as i32,
        valid_vocab as i32,
        k as i32,
        stream,
    )
    .expect("topk16");
    unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
    let got_ids = d_ids.to_cpu_vec_u32().expect("read ids");
    let got_vals = d_vals.to_cpu_vec_f32().expect("read vals");
    for r in 0..rows {
        let mut pairs: Vec<(f32, u32)> = (0..valid_vocab)
            .map(|j| (logits[r * row_stride + j], j as u32))
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for i in 0..k {
            assert_eq!(got_ids[r * k + i], pairs[i].1, "id r={r} i={i}");
            assert!(
                (got_vals[r * k + i] - pairs[i].0).abs() <= 1e-5,
                "val r={r} i={i}"
            );
        }
    }
    unsafe { grim_hip_sys::hipStreamDestroy(stream) };
}
