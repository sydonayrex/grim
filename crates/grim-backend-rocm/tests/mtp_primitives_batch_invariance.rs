//! T3 primitive gates: the argmax tie/NaN contract, and row-batch invariance
//! for RMS norm, fused add-RMS norm and softmax.
//!
//! The argmax contract is MTP-relevant: the draft head and the bonus token are
//! chosen by argmax, while the M=1 greedy sampler picks the LOWEST index on a
//! tie. A backend argmax that returns the last index makes MTP accept a token
//! the M=1 path would never emit - a divergence with no kernel bug behind it.
//! Contract: ties -> lowest index; NaN is never selected (like -inf).
//!
//! Run: GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!        --test mtp_primitives_batch_invariance -- --test-threads=1

use grim_backend_cpu::CpuDevice;
use grim_backend_rocm::{CoreTensorOps, RocmDevice};
use grim_core::sampler::{GreedySampler, Sampler};
use grim_tensor::backend::ElementwiseOps as _;
use grim_tensor::{DType, Shape};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GPU");
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn bit_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn rand_f32(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0
}

/// The contract every argmax must follow: lowest index on ties, NaN skipped
/// (all-NaN falls back to 0).
fn contract_argmax(v: &[f32]) -> u32 {
    let mut best: Option<(usize, f32)> = None;
    for (i, &x) in v.iter().enumerate() {
        if x.is_nan() {
            continue;
        }
        match best {
            Some((_, bv)) if x <= bv => {}
            _ => best = Some((i, x)),
        }
    }
    best.map(|(i, _)| i as u32).unwrap_or(0)
}

#[test]
fn argmax_tie_and_nan_contract() {
    let tied = [1.0f32, 5.0, 1.0, 5.0, 5.0, 0.0];
    let expect = contract_argmax(&tied);
    assert_eq!(expect, 1);

    // Host sampler: the M=1 generation contract.
    let t = grim_backend_cpu::cpu_tensor(tied.to_vec(), Shape::new(vec![1, tied.len()]));
    let picked = GreedySampler::new(1.0).sample(&t, &[]).expect("sampler");
    assert_eq!(picked, expect, "sampler must pick the lowest tied index");

    // CPU backend argmax.
    let cpu = CpuDevice::new();
    let cst = CoreTensorOps::from_cpu(&cpu, &tied, &Shape::new(vec![tied.len()]), DType::F32)
        .expect("cpu upload");
    assert_eq!(
        cpu.argmax(cst.as_ref()).expect("cpu argmax"),
        expect,
        "CPU argmax must follow the sampler's tie-break"
    );

    // NaN is never selected (like -inf); all-NaN falls back to index 0.
    let with_nan = [f32::NAN, 3.0, f32::NAN, 2.0];
    assert_eq!(contract_argmax(&with_nan), 1);
    let nst = CoreTensorOps::from_cpu(
        &cpu,
        &with_nan,
        &Shape::new(vec![with_nan.len()]),
        DType::F32,
    )
    .expect("cpu upload");
    assert_eq!(
        cpu.argmax(nst.as_ref()).expect("cpu argmax"),
        1,
        "NaN must never be selected"
    );

    if let Some(dev) = gpu_device() {
        let gst = CoreTensorOps::from_cpu(&dev, &tied, &Shape::new(vec![tied.len()]), DType::F32)
            .expect("gpu upload");
        assert_eq!(
            dev.argmax(gst.as_ref()).expect("gpu argmax"),
            expect,
            "GPU argmax must follow the sampler's tie-break"
        );
        let gnst = CoreTensorOps::from_cpu(
            &dev,
            &with_nan,
            &Shape::new(vec![with_nan.len()]),
            DType::F32,
        )
        .expect("gpu upload");
        assert_eq!(
            dev.argmax(gnst.as_ref()).expect("gpu argmax"),
            1,
            "GPU NaN must never be selected"
        );
    }
}

#[test]
fn rms_norm_rows_bitwise_match_single_row() {
    let Some(dev) = gpu_device() else { return };
    for row_len in [128usize, 256, 5120] {
        let mut seed = 0xAB00u64 + row_len as u64;
        let w: Vec<f32> = (0..row_len)
            .map(|_| 1.0 + rand_f32(&mut seed) * 0.1)
            .collect();
        let w_dev =
            CoreTensorOps::from_cpu(&dev, &w, &Shape::new(vec![row_len]), DType::F32).expect("w");
        let single = |row: &[f32]| -> Vec<f32> {
            let x = CoreTensorOps::from_cpu(&dev, row, &Shape::new(vec![1, row_len]), DType::F32)
                .expect("x");
            let (s, h) = CoreTensorOps::rms_norm(
                &dev,
                x.as_ref(),
                w_dev.as_ref(),
                1e-6,
                &Shape::new(vec![1, row_len]),
            )
            .expect("rms 1 row");
            h.synchronize().expect("sync");
            s.to_cpu_vec_f32().expect("d2h")
        };
        for rows in [2usize, 3, 4, 8] {
            let data: Vec<f32> = (0..rows * row_len).map(|_| rand_f32(&mut seed)).collect();
            let mut want = Vec::new();
            for r in 0..rows {
                want.extend(single(&data[r * row_len..(r + 1) * row_len]));
            }
            let x =
                CoreTensorOps::from_cpu(&dev, &data, &Shape::new(vec![rows, row_len]), DType::F32)
                    .expect("x");
            let (s, h) = CoreTensorOps::rms_norm(
                &dev,
                x.as_ref(),
                w_dev.as_ref(),
                1e-6,
                &Shape::new(vec![rows, row_len]),
            )
            .expect("rms n rows");
            h.synchronize().expect("sync");
            let got = s.to_cpu_vec_f32().expect("d2h");
            let d = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!(
                "[rms] row_len={row_len} rows={rows}: bitwise={} (max {d:.3e})",
                bit_equal(&want, &got)
            );
            assert!(
                bit_equal(&want, &got),
                "rms_norm rows={rows} row_len={row_len} != per-row (max {d:.3e})"
            );
        }
    }
}

#[test]
fn fused_add_rms_norm_rows_bitwise_match_single_row() {
    let Some(dev) = gpu_device() else { return };
    let row_len = 5120usize;
    let mut seed = 0xF00Du64;
    let w: Vec<f32> = (0..row_len)
        .map(|_| 1.0 + rand_f32(&mut seed) * 0.1)
        .collect();
    let w_dev =
        CoreTensorOps::from_cpu(&dev, &w, &Shape::new(vec![row_len]), DType::F32).expect("w");
    let single = |x_row: &[f32], res_row: &[f32]| -> Vec<f32> {
        let x = CoreTensorOps::from_cpu(&dev, x_row, &Shape::new(vec![1, row_len]), DType::F32)
            .expect("x");
        let r = CoreTensorOps::from_cpu(&dev, res_row, &Shape::new(vec![1, row_len]), DType::F32)
            .expect("r");
        let (y, _r, h) = dev
            .fused_add_rms_norm(
                x.as_ref(),
                r.as_ref(),
                w_dev.as_ref(),
                1e-6,
                &Shape::new(vec![1, row_len]),
            )
            .expect("fused 1 row");
        h.synchronize().expect("sync");
        y.to_cpu_vec_f32().expect("d2h")
    };
    for rows in [2usize, 3, 4] {
        let x: Vec<f32> = (0..rows * row_len).map(|_| rand_f32(&mut seed)).collect();
        let r: Vec<f32> = (0..rows * row_len).map(|_| rand_f32(&mut seed)).collect();
        let mut want = Vec::new();
        for i in 0..rows {
            want.extend(single(
                &x[i * row_len..(i + 1) * row_len],
                &r[i * row_len..(i + 1) * row_len],
            ));
        }
        let xd = CoreTensorOps::from_cpu(&dev, &x, &Shape::new(vec![rows, row_len]), DType::F32)
            .expect("x");
        let rd = CoreTensorOps::from_cpu(&dev, &r, &Shape::new(vec![rows, row_len]), DType::F32)
            .expect("r");
        let (y, _res, h) = dev
            .fused_add_rms_norm(
                xd.as_ref(),
                rd.as_ref(),
                w_dev.as_ref(),
                1e-6,
                &Shape::new(vec![rows, row_len]),
            )
            .expect("fused n rows");
        h.synchronize().expect("sync");
        let got = y.to_cpu_vec_f32().expect("d2h");
        assert!(
            bit_equal(&want, &got),
            "fused_add_rms_norm rows={rows} != per-row"
        );
    }
}

#[test]
fn softmax_rows_bitwise_match_single_row() {
    let Some(dev) = gpu_device() else { return };
    for row_len in [128usize, 5120] {
        let mut seed = 0x5E00u64 + row_len as u64;
        let single = |row: &[f32]| -> Vec<f32> {
            let x = CoreTensorOps::from_cpu(&dev, row, &Shape::new(vec![1, row_len]), DType::F32)
                .expect("x");
            let (s, h) = dev
                .softmax(x.as_ref(), &Shape::new(vec![1, row_len]))
                .expect("softmax 1 row");
            h.synchronize().expect("sync");
            s.to_cpu_vec_f32().expect("d2h")
        };
        for rows in [2usize, 3, 4] {
            let data: Vec<f32> = (0..rows * row_len).map(|_| rand_f32(&mut seed)).collect();
            let mut want = Vec::new();
            for r in 0..rows {
                want.extend(single(&data[r * row_len..(r + 1) * row_len]));
            }
            let x =
                CoreTensorOps::from_cpu(&dev, &data, &Shape::new(vec![rows, row_len]), DType::F32)
                    .expect("x");
            let (s, h) = dev
                .softmax(x.as_ref(), &Shape::new(vec![rows, row_len]))
                .expect("softmax n rows");
            h.synchronize().expect("sync");
            let got = s.to_cpu_vec_f32().expect("d2h");
            assert!(
                bit_equal(&want, &got),
                "softmax rows={rows} row_len={row_len} != per-row"
            );
        }
    }
}

/// The BATCHED argmax kernel (`grim_sample_logits_argmax`, launched by
/// `RocmDevice::launch_sample_logits_argmax_batch`) must follow the same
/// contract as `contract_argmax`. `argmax_tie_and_nan_contract` above only
/// covers `dev.argmax` (the single-row stage1/stage2 path), and
/// `device_sampler_gpu` has no tie/NaN case, so this kernel was ungated.
///
/// Four rows, one case each, with the expectation stated up front:
/// - cross-thread tie (index 3 in tid 3 vs index 258 in tid 2): the tree keeps
///   the lower tid on a tie, so this is expected to FAIL (kernel 258, contract 3)
///   until the tree compares indices.
/// - finite row whose max is below the kernel's -1e30 accumulator init:
///   expected to FAIL (kernel 0, contract 17) until the init is -INFINITY with
///   a sentinel index.
/// - all -inf row: expected to PASS - `contract_argmax` also returns 0 here
///   (the first non-NaN value becomes best), so this is a regression case.
/// - NaN mixed into a row: expected to PASS - `val > local_max` is false for
///   NaN, so it is never selected.
#[test]
fn batched_argmax_matches_the_row_contract() {
    use grim_backend_rocm::{BackendStorage, HipMemcpyKind, as_rocm, hipMemcpy, hipSuccess};
    use grim_tensor::dtype::{ArithType, Storage as DTypeStorage};

    let Some(dev) = gpu_device() else { return };
    let _lock = grim_backend_rocm::device::util::gpu_test_lock();

    let vocab = 1024usize;
    let mut rows: Vec<Vec<f32>> = Vec::new();
    // 1) cross-thread tie: with a 256-thread block, tid = index % 256.
    let mut r = vec![0.0f32; vocab];
    r[3] = 5.0;
    r[258] = 5.0;
    rows.push(r);
    // 2) max below -1e30 (finite): f32 can represent the gap at this magnitude.
    let mut r = vec![-2e30f32; vocab];
    r[17] = -1.5e30;
    rows.push(r);
    // 3) all -inf: regression case (contract returns 0 too).
    rows.push(vec![f32::NEG_INFINITY; vocab]);
    // 4) NaN mixed in: must never be selected.
    let mut r = vec![0.5f32; vocab];
    r[0] = f32::NAN;
    r[100] = f32::NAN;
    r[900] = 0.9;
    rows.push(r);

    let batch = rows.len();
    let flat: Vec<f32> = rows.concat();
    let logits = dev
        .zeros(&Shape::new(vec![batch, vocab]), DType::F32)
        .expect("logits");
    let out = dev
        .zeros(
            &Shape::new(vec![batch]),
            DType {
                arith: ArithType::U32,
                storage: DTypeStorage::Native,
            },
        )
        .expect("out");
    let logits_rs = as_rocm(&*logits).expect("rocm");
    let out_rs = as_rocm(&*out).expect("rocm");
    let lp = logits_rs.device_ptr_u64().expect("logits ptr");
    unsafe {
        assert_eq!(
            hipMemcpy(
                lp as *mut std::ffi::c_void,
                flat.as_ptr() as *const std::ffi::c_void,
                batch * vocab * 4,
                HipMemcpyKind::HostToDevice
            ),
            hipSuccess
        );
    }
    dev.launch_sample_logits_argmax_batch(logits_rs, out_rs, batch, vocab)
        .expect("batched argmax");
    dev.synchronize();
    let got = out_rs.to_cpu_vec_u32().expect("readback");

    let mut mismatches: Vec<String> = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let want = contract_argmax(row);
        eprintln!("[argmax-batch] case {i}: kernel={} contract={want}", got[i]);
        if got[i] != want {
            mismatches.push(format!("case {i}: kernel {} vs contract {want}", got[i]));
        }
    }
    assert!(
        mismatches.is_empty(),
        "batched argmax violates the row contract:\n  {}",
        mismatches.join("\n  ")
    );
}
