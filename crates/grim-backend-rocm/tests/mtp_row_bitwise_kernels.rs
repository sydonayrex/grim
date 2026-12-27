//! Lane D: kernel-level row-bitwise gates for the opt-in MTP M-row arms.
//!
//! Each gate compares an M-row launch against the same rows run one at a time
//! through the M=1 entry, BITWISE (no tolerance): the MTP verify window commits
//! state from M-row launches, so a one-ulp difference from the M=1 row
//! compounds across steps (`docs/mtp_p2_divergence.md`, Findings 1-2).
//!
//! - `q80_mrow_shared_gemv_bitwise_matches_m1` covers D1
//!   (`GRIM_MTP_MROW_GEMV`): the shared-read M-row Q8_0 GEMV reads each weight
//!   block once for all rows and must still reproduce the M=1 accumulator
//!   order per row. It drives the production `quantized_matmul` entry, so the
//!   env gate itself is covered.
//! - `flash_decode_mrows_per_row_kvlen_bitwise_matches_m1` covers D2
//!   (`GRIM_MTP_MROW_ATTN_KVLEN`): the M-row flash-decode stage-2 merge folds
//!   only the splits that belong to each row's own KV length, so each row
//!   equals a single-row FlashDecoding launch at that row's position.
//!
//! RUN: GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!      --test mtp_row_bitwise_kernels -- --nocapture

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_tensor::{CoreTensorOps, DType, MemoryOps, QuantFormat, QuantOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1 to run");
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn bit_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn ndiff(a: &[f32], b: &[f32]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn rand_f32(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (((*seed >> 33) as u32) as f32 / u32::MAX as f32) * 2.0 - 1.0
}

/// D1: shared-read M-row Q8_0 GEMV vs row-by-row M=1 launches, bitwise.
///
/// Both sides go through the production `quantized_matmul` entry: the M=1
/// reference with the arm off, the M-row candidate with `GRIM_MTP_MROW_GEMV=1`
/// (so the gate is not vacuous - it asserts the arm's own kernel). The shared
/// kernel reads each weight block once for all rows; the per-row accumulator
/// order must still be the M=1 kernel's.
#[test]
fn q80_mrow_shared_gemv_bitwise_matches_m1() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        return;
    };

    let n = 256usize;
    let k = 512usize;
    let q8 = QuantFormat::Q8_0;
    let mut seed = 0xD1_D1_D1u64;
    let w_f32: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed)).collect();
    let w_bytes = grim_quant::quant_q80(&w_f32).expect("quant_q80");
    let w_dev = MemoryOps::from_cpu_bytes(
        &dev,
        &w_bytes,
        &Shape::new(vec![w_bytes.len()]),
        DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::from(q8),
        },
    )
    .expect("upload Q8_0 weights");

    let run = |act: &[f32], rows: usize| -> Vec<f32> {
        let a_dev = CoreTensorOps::from_cpu(&dev, act, &Shape::new(vec![rows, k]), DType::F32)
            .expect("upload act");
        let (c, h) = dev
            .quantized_matmul(
                a_dev.as_ref(),
                w_dev.as_ref(),
                &[],
                q8,
                &Shape::new(vec![rows, n]),
            )
            .expect("quantized_matmul");
        h.synchronize().expect("sync");
        c.to_cpu_vec_f32().expect("readback")
    };

    for m in [2usize, 4] {
        let acts: Vec<f32> = (0..m * k).map(|_| rand_f32(&mut seed)).collect();

        let mut solo = Vec::with_capacity(m);
        for r in 0..m {
            solo.push(run(&acts[r * k..(r + 1) * k], 1));
        }

        let check_rows = |label: &str, rows: &[f32]| {
            for r in 0..m {
                let got = &rows[r * n..(r + 1) * n];
                let want = &solo[r];
                eprintln!(
                    "[q80-mrow] {label} m={m} row={r}: ndiff={}/{} max_abs={:.3e}",
                    ndiff(got, want),
                    n,
                    max_abs(got, want)
                );
                assert!(
                    bit_equal(got, want),
                    "{label}: m={m} row {r} is not bitwise equal to the M=1 launch \
                     (ndiff={}, max_abs={:.3e})",
                    ndiff(got, want),
                    max_abs(got, want)
                );
            }
        };

        // Direct kernel arm: proves the shared-read kernel itself, independent
        // of any dispatch decision.
        let a_dev = CoreTensorOps::from_cpu(&dev, &acts, &Shape::new(vec![m, k]), DType::F32)
            .expect("upload m-row act");
        let o_dev =
            CoreTensorOps::zeros(&dev, &Shape::new(vec![m, n]), DType::F32).expect("out zeros");
        let a_s = grim_backend_rocm::device::util::as_rocm(a_dev.as_ref()).expect("a rocm");
        let w_s = grim_backend_rocm::device::util::as_rocm(w_dev.as_ref()).expect("w rocm");
        let o_s = grim_backend_rocm::device::util::as_rocm(o_dev.as_ref()).expect("o rocm");
        dev.launch_dot4_q80_f32act_gemv_mrow_for_ab(a_s, w_s, o_s, m, n, k)
            .expect("m-row shared gemv");
        dev.synchronize();
        check_rows("kernel", &o_dev.to_cpu_vec_f32().expect("m-row readback"));

        // Dispatch arm: the env gate in `quantized_matmul` must route to the
        // same kernel (a wrong route shows up as a bit difference).
        // SAFETY: this binary's other test never reads this variable; the arm
        // is set around the launch and removed before any assertion.
        unsafe { std::env::set_var("GRIM_MTP_MROW_GEMV", "1") };
        let routed = run(&acts, m);
        unsafe { std::env::remove_var("GRIM_MTP_MROW_GEMV") };
        check_rows("env", &routed);
    }
}

/// D2: M-row flash-decode with per-row KV length vs single-row FlashDecoding.
///
/// rows=2 at kv_seq_len=768 straddles the split heuristic's boundary: row 0's
/// own length is 767 (2 splits) while row 1's is 768 (3 splits). The per-row arm
/// (driven through `GRIM_MTP_MROW_ATTN_KVLEN=1`) must be bitwise equal to one
/// M=1 launch per row; the shared-length arm is the negative control (row 0's
/// range is divided 3 ways instead of 2, so its merge order differs and the
/// gate can fail).
#[test]
fn flash_decode_mrows_per_row_kvlen_bitwise_matches_m1() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        return;
    };

    let num_heads = 8usize;
    let num_kv_heads = 2usize;
    let head_dim = 64usize;
    let rows = 2usize;
    let kv_seq_len = 768usize;

    let mut seed = 0xD2_D2_D2u64;
    let q_data: Vec<f32> = (0..rows * num_heads * head_dim)
        .map(|_| rand_f32(&mut seed))
        .collect();
    let k_data: Vec<f32> = (0..kv_seq_len * num_kv_heads * head_dim)
        .map(|_| rand_f32(&mut seed))
        .collect();
    let v_data: Vec<f32> = (0..kv_seq_len * num_kv_heads * head_dim)
        .map(|_| rand_f32(&mut seed))
        .collect();

    let k_dev = CoreTensorOps::from_cpu(
        &dev,
        &k_data,
        &Shape::new(vec![kv_seq_len, num_kv_heads, head_dim]),
        DType::F32,
    )
    .expect("upload k");
    let v_dev = CoreTensorOps::from_cpu(
        &dev,
        &v_data,
        &Shape::new(vec![kv_seq_len, num_kv_heads, head_dim]),
        DType::F32,
    )
    .expect("upload v");
    let k_s = grim_backend_rocm::device::util::as_rocm(k_dev.as_ref()).expect("k rocm");
    let v_s = grim_backend_rocm::device::util::as_rocm(v_dev.as_ref()).expect("v rocm");

    // Row r of the window is at absolute position kv_seq_len - rows + r, so its
    // own KV length is kv_seq_len - rows + r + 1 - the same causal bound the
    // kernels derive.
    let row_kv = |r: usize| kv_seq_len - rows + r + 1;
    let heuristic = |kv: usize| (kv / 256).clamp(2, 64);

    let mut solo: Vec<Vec<f32>> = Vec::with_capacity(rows);
    for r in 0..rows {
        let kv_r = row_kv(r);
        let q_dev = CoreTensorOps::from_cpu(
            &dev,
            &q_data[r * num_heads * head_dim..(r + 1) * num_heads * head_dim],
            &Shape::new(vec![1, num_heads, head_dim]),
            DType::F32,
        )
        .expect("upload q row");
        let out_dev =
            CoreTensorOps::zeros(&dev, &Shape::new(vec![1, num_heads, head_dim]), DType::F32)
                .expect("out zeros");
        let q_s = grim_backend_rocm::device::util::as_rocm(q_dev.as_ref()).expect("q rocm");
        let o_s = grim_backend_rocm::device::util::as_rocm(out_dev.as_ref()).expect("o rocm");
        dev.launch_flash_decode(
            q_s,
            k_s,
            v_s,
            o_s,
            num_heads,
            num_kv_heads,
            head_dim,
            kv_r,
            heuristic(kv_r),
        )
        .expect("single-row flash decode");
        dev.synchronize();
        solo.push(out_dev.to_cpu_vec_f32().expect("m=1 readback"));
    }

    let run_mrows = |per_row: Option<bool>| -> Vec<f32> {
        let q_dev = CoreTensorOps::from_cpu(
            &dev,
            &q_data,
            &Shape::new(vec![rows, num_heads, head_dim]),
            DType::F32,
        )
        .expect("upload q rows");
        let out_dev = CoreTensorOps::zeros(
            &dev,
            &Shape::new(vec![rows, num_heads, head_dim]),
            DType::F32,
        )
        .expect("out zeros");
        let q_s = grim_backend_rocm::device::util::as_rocm(q_dev.as_ref()).expect("q rocm");
        let o_s = grim_backend_rocm::device::util::as_rocm(out_dev.as_ref()).expect("o rocm");
        match per_row {
            Some(per_row) => dev
                .launch_flash_decode_mrows_for_ab(
                    q_s,
                    k_s,
                    v_s,
                    o_s,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    kv_seq_len,
                    rows,
                    per_row,
                )
                .expect("m-row flash decode"),
            None => {
                // SAFETY: only this test reads the variable; it is set around
                // the launch and removed immediately after.
                unsafe { std::env::set_var("GRIM_MTP_MROW_ATTN_KVLEN", "1") };
                let res = dev.launch_flash_decode_mrows(
                    q_s,
                    k_s,
                    v_s,
                    o_s,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    kv_seq_len,
                    rows,
                );
                unsafe { std::env::remove_var("GRIM_MTP_MROW_ATTN_KVLEN") };
                res.expect("m-row flash decode (env arm)")
            }
        };
        dev.synchronize();
        out_dev.to_cpu_vec_f32().expect("m-row readback")
    };

    // Per-row arm through the env gate.
    let per_row_out = run_mrows(None);
    for r in 0..rows {
        let got = &per_row_out[r * num_heads * head_dim..(r + 1) * num_heads * head_dim];
        let want = &solo[r];
        eprintln!(
            "[fd-mrows] per_row row={r} kv={}: ndiff={}/{} max_abs={:.3e}",
            row_kv(r),
            ndiff(got, want),
            num_heads * head_dim,
            max_abs(got, want)
        );
        assert!(
            bit_equal(got, want),
            "per_row row {r} (kv {}) is not bitwise equal to the single-row \
             FlashDecoding launch (ndiff={}, max_abs={:.3e})",
            row_kv(r),
            ndiff(got, want),
            max_abs(got, want)
        );
    }

    // Negative control: with the window-wide split count, row 0's range is
    // divided 3 ways instead of its own 2, so its merge order cannot match the
    // M=1 launch. If this ever matches bitwise the arm is not discriminating
    // and the test shape must change.
    let shared_out = run_mrows(Some(false));
    let row0 = &shared_out[..num_heads * head_dim];
    eprintln!(
        "[fd-mrows] shared row0 kv={}: ndiff={}/{} max_abs={:.3e}",
        row_kv(0),
        ndiff(row0, &solo[0]),
        num_heads * head_dim,
        max_abs(row0, &solo[0])
    );
    assert!(
        heuristic(row_kv(0)) != heuristic(kv_seq_len),
        "test shape does not straddle a split boundary (kv {kv_seq_len})"
    );
    assert!(
        !bit_equal(row0, &solo[0]),
        "shared-length row 0 unexpectedly matches M=1 bitwise - the arm would \
         not discriminate at this shape"
    );
}
