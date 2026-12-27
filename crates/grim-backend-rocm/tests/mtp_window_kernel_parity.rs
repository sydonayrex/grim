//! MTP verify-window support: is a 2-row GEMV bitwise-identical to two
//! 1-row GEMVs through the EAGER dispatch (`quantized_matmul`)?
//!
//! The MTP accept path commits state from a seq_len==2 verify forward; plain
//! decode is seq_len==1 per step. Greedy `auto` vs `off` byte-identity
//! requires each M=2 projection to equal the two corresponding M=1
//! projections bitwise. This test calls the production eager dispatch at
//! M=1 (row A alone, row B alone) and at M=2 ([A; B]) on identical weights
//! and compares rows BITWISE — no tolerance.
//!
//! Also checks the activation quantizer `grim_quantize_q8_1` for
//! row-independence at m=2 (its output feeds the dot4 GEMVs).
//!
//! RUN: GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!      --test mtp_window_kernel_parity -- --nocapture

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_tensor::{
    ArithType, CoreTensorOps, DType, MemoryOps, QuantFormat, QuantOps, RecurrentOps, Shape, Storage,
};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn bit_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn rand_f32(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (((*seed >> 33) as u32) as f32 / u32::MAX as f32) * 2.0 - 1.0
}

/// One GEMM case: quantize `w` (n rows of k) with `quant`, run eager
/// `quantized_matmul` at M=1 for row a, row b, and at M=2 for [a;b].
/// Returns (row_a_m1, row_b_m1, row_a_m2, row_b_m2).
fn run_case(
    dev: &RocmDevice,
    label: &str,
    qfmt: QuantFormat,
    b_bytes: &[u8],
    a_row: &[f32],
    b_row: &[f32],
    n: usize,
    k: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let q_dtype = DType {
        arith: grim_tensor::ArithType::F32,
        storage: Storage::from(qfmt),
    };
    let b_dev = MemoryOps::from_cpu_bytes(dev, b_bytes, &Shape::new(vec![b_bytes.len()]), q_dtype)
        .expect("upload weights");

    let one = |row: &[f32]| -> Vec<f32> {
        let a_dev = CoreTensorOps::from_cpu(dev, row, &Shape::new(vec![1, k]), DType::F32)
            .expect("upload act");
        let (c, handle) = dev
            .quantized_matmul(
                a_dev.as_ref(),
                b_dev.as_ref(),
                &[],
                qfmt,
                &Shape::new(vec![1, n]),
            )
            .expect("m=1 matmul");
        handle.synchronize().expect("sync");
        c.to_cpu_vec_f32().expect("d2h")
    };

    let (a0, b0) = (one(a_row), one(b_row));

    let mut both = a_row.to_vec();
    both.extend_from_slice(b_row);
    let a_dev =
        CoreTensorOps::from_cpu(dev, &both, &Shape::new(vec![2, k]), DType::F32).expect("upload 2");
    let (c, handle) = dev
        .quantized_matmul(
            a_dev.as_ref(),
            b_dev.as_ref(),
            &[],
            qfmt,
            &Shape::new(vec![2, n]),
        )
        .expect("m=2 matmul");
    handle.synchronize().expect("sync");
    let c = c.to_cpu_vec_f32().expect("d2h");
    let (c_a, c_b) = (c[..n].to_vec(), c[n..].to_vec());

    let eq_a = bit_equal(&a0, &c_a);
    let eq_b = bit_equal(&b0, &c_b);
    let d_a = a0
        .iter()
        .zip(&c_a)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    let d_b = b0
        .iter()
        .zip(&c_b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    eprintln!(
        "[{label}] m=2 rows bitwise vs m=1: rowA={eq_a} (max {d_a:.3e}) rowB={eq_b} (max {d_b:.3e})"
    );
    (a0, b0, c_a, c_b)
}

#[test]
fn m_equals_two_bitwise_matches_two_single_rows() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let n = 256usize;
    let k = 512usize;
    let mut seed = 0xC0FFEEu64;
    let a_row: Vec<f32> = (0..k).map(|_| rand_f32(&mut seed)).collect();
    let b_row: Vec<f32> = (0..k).map(|_| rand_f32(&mut seed)).collect();
    let b_f32: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed)).collect();

    let q4k = grim_quant::quant_q4k(&b_f32).expect("q4k");
    let (a0, _, c_a, _) = run_case(&dev, "q4k", QuantFormat::Q4K, &q4k, &a_row, &b_row, n, k);
    assert!(bit_equal(&a0, &c_a), "Q4K m=2 rowA != m=1");

    let q5k = grim_quant::quant_q5k(&b_f32).expect("q5k");
    let (a0, _, c_a, _) = run_case(&dev, "q5k", QuantFormat::Q5K, &q5k, &a_row, &b_row, n, k);
    assert!(bit_equal(&a0, &c_a), "Q5K m=2 rowA != m=1");

    // Q8_0: the dense-projection format of the Inkling2 trunk, and the next
    // family the component bisect named (L4 projection jump from a 3e-8
    // input: q8_1 activation quantization is a step function, so any
    // pre-quantization ulp difference can become ~1e-2 in the dot product).
    // Q3_K: the LM-head format of the Inkling2 .grim (unembed is bpw=3). The
    // graph tail unembeds m=seq rows while a single-row call is the reference,
    // so this is the head member of the multi-row bitwise class.
    let q3k = grim_quant::quant_q3k(&b_f32).expect("q3k");
    let (a0, _, c_a, _) = run_case(&dev, "q3k", QuantFormat::Q3K, &q3k, &a_row, &b_row, n, k);
    assert!(bit_equal(&a0, &c_a), "Q3_K m=2 rowA != m=1");

    let q8 = grim_quant::quant_q80(&b_f32).expect("q8_0");
    let (a0, _, c_a, _) = run_case(&dev, "q8_0", QuantFormat::Q8_0, &q8, &a_row, &b_row, n, k);
    assert!(bit_equal(&a0, &c_a), "Q8_0 m=2 rowA != m=1");

    // IQ4XS m=1 (dot4-q81) vs per-row dequant ORACLE, at several k. Isolates
    // kernel brokenness from act quantization: if m=1 matches the oracle
    // computed with the QUANTIZED act, the dot4 kernel is fine and the act
    // quantizer is the problem; if m=1 is off from both oracles, the kernel
    // mis-computes. (2026-11-12: real-weight probe found m=1 3-7x off the
    // exact-dequant oracle at k=5120/17408 on gfx1201.)
    for kk in [256usize, 1024, 5120] {
        let nn = 256usize;
        let w_f32: Vec<f32> = (0..nn * kk).map(|_| rand_f32(&mut seed)).collect();
        let iq4 = grim_quant::quant_iq4xs(&w_f32).expect("iq4xs");
        let row_bytes = iq4.len() / nn;
        let act: Vec<f32> = (0..kk).map(|_| rand_f32(&mut seed)).collect();
        let a_dev =
            CoreTensorOps::from_cpu(&dev, &act, &Shape::new(vec![1, kk]), DType::F32).expect("act");
        let w_dev = MemoryOps::from_cpu_bytes(
            &dev,
            &iq4,
            &Shape::new(vec![iq4.len()]),
            DType {
                arith: grim_tensor::ArithType::F32,
                storage: Storage::KQuant(grim_tensor::KQuantScheme::IQ4XS),
            },
        )
        .expect("w");
        let (o1, h1) = dev
            .quantized_matmul(
                a_dev.as_ref(),
                w_dev.as_ref(),
                &[],
                QuantFormat::Iq4Xs,
                &Shape::new(vec![1, nn]),
            )
            .expect("m1");
        h1.synchronize().expect("sync");
        let got = o1.to_cpu_vec_f32().expect("d2h");
        let mut worst_exact = 0f32;
        let mut worst_col = 0usize;
        for col in 0..nn {
            let w_row = grim_quant::dequant_iq4xs(&iq4[col * row_bytes..(col + 1) * row_bytes], kk)
                .expect("deq");
            let oracle: f32 = act.iter().zip(&w_row).map(|(x, y)| x * y).sum();
            let rel = ((got[col] - oracle).abs()) / oracle.abs().max(1e-3);
            if rel > worst_exact {
                worst_exact = rel;
                worst_col = col;
            }
        }
        eprintln!(
            "[iq4xs-oracle] synthetic k={kk}: m=1 dot4-q81 worst rel vs exact-dequant oracle = {worst_exact:.3e} (col {worst_col})"
        );
        assert!(
            worst_exact < 5e-2,
            "IQ4XS m=1 dot4 route mis-computes vs oracle at k={kk}: {worst_exact:.3e}"
        );
    }
}

/// One M-row GEMM case: run eager `quantized_matmul` at M=1 for each row and
/// once at M=m for all rows. Returns (per-row M=1 results, M=m rows).
fn run_case_m(
    dev: &RocmDevice,
    label: &str,
    qfmt: QuantFormat,
    b_bytes: &[u8],
    a_rows: &[Vec<f32>],
    n: usize,
    k: usize,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let q_dtype = DType {
        arith: grim_tensor::ArithType::F32,
        storage: Storage::from(qfmt),
    };
    let b_dev = MemoryOps::from_cpu_bytes(dev, b_bytes, &Shape::new(vec![b_bytes.len()]), q_dtype)
        .expect("upload weights");
    let m = a_rows.len();
    let solo: Vec<Vec<f32>> = a_rows
        .iter()
        .map(|row| {
            let a_dev = CoreTensorOps::from_cpu(dev, row, &Shape::new(vec![1, k]), DType::F32)
                .expect("upload act");
            let (c, handle) = dev
                .quantized_matmul(
                    a_dev.as_ref(),
                    b_dev.as_ref(),
                    &[],
                    qfmt,
                    &Shape::new(vec![1, n]),
                )
                .expect("m=1 matmul");
            handle.synchronize().expect("sync");
            c.to_cpu_vec_f32().expect("d2h")
        })
        .collect();
    let mut all = Vec::with_capacity(m * k);
    for r in a_rows {
        all.extend_from_slice(r);
    }
    let a_dev = CoreTensorOps::from_cpu(dev, &all, &Shape::new(vec![m, k]), DType::F32)
        .expect("upload m rows");
    let (c, handle) = dev
        .quantized_matmul(
            a_dev.as_ref(),
            b_dev.as_ref(),
            &[],
            qfmt,
            &Shape::new(vec![m, n]),
        )
        .expect("m rows matmul");
    handle.synchronize().expect("sync");
    let c = c.to_cpu_vec_f32().expect("d2h");
    let batched: Vec<Vec<f32>> = (0..m).map(|r| c[r * n..(r + 1) * n].to_vec()).collect();
    for r in 0..m {
        let d = solo[r]
            .iter()
            .zip(&batched[r])
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "[{label}] m={m} row{r} bitwise vs m=1: {} (max {d:.3e})",
            bit_equal(&solo[r], &batched[r])
        );
    }
    (solo, batched)
}

/// The 3-row window is the depth-2 production verify shape. Every row is
/// asserted, not just row A: at m=3 the dispatch switches from `rows_r2` to
/// `rows_r4`/`hv4` (or stays on the per-row kernel for IQ2_S), and a kernel
/// that silently leaves a row with the previous launch's output must fail
/// HERE, naming the quant and the row.
#[test]
fn m_equals_three_bitwise_matches_every_single_row() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let n = 256usize;
    let k = 512usize;
    let mut seed = 0xBEEF5u64;
    let a_rows: Vec<Vec<f32>> = (0..3)
        .map(|_| (0..k).map(|_| rand_f32(&mut seed)).collect())
        .collect();
    let b_f32: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed)).collect();
    let cases: Vec<(&str, QuantFormat, Vec<u8>)> = vec![
        (
            "q4k",
            QuantFormat::Q4K,
            grim_quant::quant_q4k(&b_f32).expect("q4k"),
        ),
        (
            "q5k",
            QuantFormat::Q5K,
            grim_quant::quant_q5k(&b_f32).expect("q5k"),
        ),
        (
            "q6k",
            QuantFormat::Q6K,
            grim_quant::quant_q6k(&b_f32).expect("q6k"),
        ),
        (
            "q3k",
            QuantFormat::Q3K,
            grim_quant::quant_q3k(&b_f32).expect("q3k"),
        ),
        (
            "q8_0",
            QuantFormat::Q8_0,
            grim_quant::quant_q80(&b_f32).expect("q8_0"),
        ),
    ];
    for (label, qfmt, bytes) in cases {
        let (solo, batched) = run_case_m(&dev, label, qfmt, &bytes, &a_rows, n, k);
        for r in 0..a_rows.len() {
            assert!(
                bit_equal(&solo[r], &batched[r]),
                "{label} m=3 row{r} is not bitwise equal to the same row at m=1"
            );
        }
    }
}

/// Production `ssm_out` geometry: Qwen3.5-27B `blk.*.ssm_out.weight` is
/// `[6144, 5120]` in GGUF order (in=6144, out=5120) and stored Q5_K. The
/// all-f32 synthetic model behind the strict row gate never exercises these
/// K-quant M-row arms, so this is the gate that can actually refute them.
#[test]
fn mtp_ssm_out_shapes_m_rows_bitwise() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let n = 5120usize;
    let k = 6144usize;
    let mut seed = 0x55A0u64;
    let a_rows: Vec<Vec<f32>> = (0..3)
        .map(|_| (0..k).map(|_| rand_f32(&mut seed)).collect())
        .collect();
    let b_f32: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed)).collect();
    let cases: Vec<(&str, QuantFormat, Vec<u8>)> = vec![
        (
            "ssm_q4k",
            QuantFormat::Q4K,
            grim_quant::quant_q4k(&b_f32).expect("q4k"),
        ),
        (
            "ssm_q5k",
            QuantFormat::Q5K,
            grim_quant::quant_q5k(&b_f32).expect("q5k"),
        ),
        (
            "ssm_q6k",
            QuantFormat::Q6K,
            grim_quant::quant_q6k(&b_f32).expect("q6k"),
        ),
        (
            "ssm_q8_0",
            QuantFormat::Q8_0,
            grim_quant::quant_q80(&b_f32).expect("q8_0"),
        ),
    ];
    for (label, qfmt, bytes) in cases {
        let (a0, b0, c_a, c_b) = run_case(&dev, label, qfmt, &bytes, &a_rows[0], &a_rows[1], n, k);
        assert!(bit_equal(&a0, &c_a), "{label} m=2 rowA != m=1");
        assert!(bit_equal(&b0, &c_b), "{label} m=2 rowB != m=1");
        let (solo, batched) = run_case_m(&dev, label, qfmt, &bytes, &a_rows, n, k);
        for r in 0..a_rows.len() {
            assert!(
                bit_equal(&solo[r], &batched[r]),
                "{label} m=3 row{r} != m=1"
            );
        }
    }
}

#[test]
fn quantize_q8_1_is_row_independent() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let k = 512usize;
    let mut seed = 0xBEEFu64;
    let a_row: Vec<f32> = (0..k).map(|_| rand_f32(&mut seed)).collect();
    let b_row: Vec<f32> = (0..k).map(|_| rand_f32(&mut seed)).collect();

    let q81_bytes = |m: usize| (k / 32) * 36 * m;
    let q_dev = |m: usize| {
        MemoryOps::from_cpu_bytes(
            &dev,
            &vec![0u8; q81_bytes(m)],
            &Shape::new(vec![q81_bytes(m)]),
            DType {
                arith: grim_tensor::ArithType::U8,
                storage: Storage::Native,
            },
        )
        .expect("q81 buf")
    };

    let both = [a_row.clone(), b_row.clone()].concat();
    let src = CoreTensorOps::from_cpu(&dev, &both, &Shape::new(vec![2, k]), DType::F32)
        .expect("upload 2");
    let src_a = CoreTensorOps::from_cpu(&dev, &a_row, &Shape::new(vec![1, k]), DType::F32)
        .expect("upload a");
    let src_b = CoreTensorOps::from_cpu(&dev, &b_row, &Shape::new(vec![1, k]), DType::F32)
        .expect("upload b");

    let out2 = q_dev(2);
    let out_a = q_dev(1);
    let out_b = q_dev(1);
    let st2 = grim_backend_rocm::device::util::as_rocm(out2.as_ref()).expect("rocm out2");
    let st_a = grim_backend_rocm::device::util::as_rocm(out_a.as_ref()).expect("rocm outa");
    let st_b = grim_backend_rocm::device::util::as_rocm(out_b.as_ref()).expect("rocm outb");
    let s2 = grim_backend_rocm::device::util::as_rocm(src.as_ref()).expect("rocm src2");
    let s_a = grim_backend_rocm::device::util::as_rocm(src_a.as_ref()).expect("rocm srca");
    let s_b = grim_backend_rocm::device::util::as_rocm(src_b.as_ref()).expect("rocm srcb");
    dev.launch_quantize_q8_1(s2, st2, 2, k).expect("q2");
    dev.launch_quantize_q8_1(s_a, st_a, 1, k).expect("qa");
    dev.launch_quantize_q8_1(s_b, st_b, 1, k).expect("qb");
    dev.synchronize();

    let o2 = st2.copy_to_host().expect("d2h 2");
    let oa = st_a.copy_to_host().expect("d2h a");
    let ob = st_b.copy_to_host().expect("d2h b");
    let row_bytes = (k / 32) * 36;
    let r0 = &o2[..row_bytes];
    let r1 = &o2[row_bytes..2 * row_bytes];
    eprintln!(
        "[q81] row0 vs m=1 rowA: {}  row1 vs m=1 rowB: {}",
        r0 == &oa[..],
        r1 == &ob[..]
    );
    assert_eq!(r0, &oa[..], "quantize_q8_1 m=2 row0 != m=1");
    assert_eq!(r1, &ob[..], "quantize_q8_1 m=2 row1 != m=1");
}

#[test]
fn rms_norm_batch_two_row_bitwise_matches_batch_one() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let dim = 5120usize;
    let mut seed = 0xABCDu64;
    let a_row: Vec<f32> = (0..dim).map(|_| rand_f32(&mut seed)).collect();
    let b_row: Vec<f32> = (0..dim).map(|_| rand_f32(&mut seed)).collect();
    let w: Vec<f32> = (0..dim).map(|_| 1.0 + rand_f32(&mut seed) * 0.1).collect();

    let w_dev = CoreTensorOps::from_cpu(&dev, &w, &Shape::new(vec![dim]), DType::F32).expect("w");

    let one = |row: &[f32]| -> Vec<f32> {
        let x =
            CoreTensorOps::from_cpu(&dev, row, &Shape::new(vec![1, dim]), DType::F32).expect("x");
        let (s, h) = CoreTensorOps::rms_norm(
            &dev,
            x.as_ref(),
            w_dev.as_ref(),
            1e-6,
            &Shape::new(vec![1, dim]),
        )
        .expect("rms m=1");
        h.synchronize().expect("sync");
        s.to_cpu_vec_f32().expect("d2h")
    };
    let (a0, b0) = (one(&a_row), one(&b_row));

    let both = [a_row.clone(), b_row.clone()].concat();
    let x =
        CoreTensorOps::from_cpu(&dev, &both, &Shape::new(vec![2, dim]), DType::F32).expect("x2");
    let (s, h) = CoreTensorOps::rms_norm(
        &dev,
        x.as_ref(),
        w_dev.as_ref(),
        1e-6,
        &Shape::new(vec![2, dim]),
    )
    .expect("rms m=2");
    h.synchronize().expect("sync");
    let c = s.to_cpu_vec_f32().expect("d2h");
    let (c_a, c_b) = (c[..dim].to_vec(), c[dim..].to_vec());

    let eq_a = bit_equal(&a0, &c_a);
    let eq_b = bit_equal(&b0, &c_b);
    let d_a = a0
        .iter()
        .zip(&c_a)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    let d_b = b0
        .iter()
        .zip(&c_b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    eprintln!(
        "[rms] batch=2 rows bitwise vs batch=1: rowA={eq_a} (max {d_a:.3e}) rowB={eq_b} (max {d_b:.3e})"
    );
    assert!(eq_a, "rms_norm batch=2 rowA != batch=1 (max {d_a:.3e})");
    assert!(eq_b, "rms_norm batch=2 rowB != batch=1 (max {d_b:.3e})");
}

#[test]
fn q6k_m_equals_two_bitwise_matches_two_single_rows() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let n = 256usize;
    let k = 512usize;
    let mut seed = 0x6789u64;
    let a_row: Vec<f32> = (0..k).map(|_| rand_f32(&mut seed)).collect();
    let b_row: Vec<f32> = (0..k).map(|_| rand_f32(&mut seed)).collect();
    let b_f32: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed)).collect();
    let q6k = grim_quant::quant_q6k(&b_f32).expect("q6k");
    let (a0, _, c_a, _) = run_case(&dev, "q6k", QuantFormat::Q6K, &q6k, &a_row, &b_row, n, k);
    assert!(bit_equal(&a0, &c_a), "Q6K m=2 rowA != m=1");
}

/// Q4_K at m=2 must be bitwise per row, also through the 2-row specialization
/// (`grim_dot4_q4k_q81_gemv_2row_u4`).
/// Run `m` rows solo and as one window, print/return per-row bitwise equality.
fn run_case_m_bitwise(
    dev: &RocmDevice,
    label: &str,
    qfmt: QuantFormat,
    b_bytes: &[u8],
    acts: &[Vec<f32>],
    n: usize,
    k: usize,
) -> Vec<bool> {
    let q_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::from(qfmt),
    };
    let b_dev = MemoryOps::from_cpu_bytes(dev, b_bytes, &Shape::new(vec![b_bytes.len()]), q_dtype)
        .expect("upload weights");
    let mut solo = Vec::new();
    for row in acts {
        let a_dev = CoreTensorOps::from_cpu(dev, row, &Shape::new(vec![1, k]), DType::F32)
            .expect("upload act");
        let (c, h) = dev
            .quantized_matmul(
                a_dev.as_ref(),
                b_dev.as_ref(),
                &[],
                qfmt,
                &Shape::new(vec![1, n]),
            )
            .expect("m=1");
        h.synchronize().expect("sync");
        solo.push(c.to_cpu_vec_f32().expect("d2h"));
    }
    let flat: Vec<f32> = acts.iter().flat_map(|r| r.iter().copied()).collect();
    let m = acts.len();
    let a_dev =
        CoreTensorOps::from_cpu(dev, &flat, &Shape::new(vec![m, k]), DType::F32).expect("upload m");
    let (c, h) = dev
        .quantized_matmul(
            a_dev.as_ref(),
            b_dev.as_ref(),
            &[],
            qfmt,
            &Shape::new(vec![m, n]),
        )
        .expect("m-row");
    h.synchronize().expect("sync");
    let win = c.to_cpu_vec_f32().expect("d2h");
    let mut eq = Vec::new();
    for r in 0..m {
        let same = bit_equal(&win[r * n..(r + 1) * n], &solo[r]);
        let d = win[r * n..(r + 1) * n]
            .iter()
            .zip(&solo[r])
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        eprintln!("[{label}] m={m} row {r}: bitwise={same} (max {d:.3e})");
        eq.push(same);
    }
    eq
}

#[test]
fn q4k_rows_r4_bitwise_matches_four_single_rows() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let (n, k) = (256usize, 512usize);
    let mut seed = 0x4243u64;
    let acts: Vec<Vec<f32>> = (0..4)
        .map(|_| (0..k).map(|_| rand_f32(&mut seed)).collect())
        .collect();
    let b_f32: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed)).collect();
    let q4k = grim_quant::quant_q4k(&b_f32).expect("q4k");
    unsafe { std::env::set_var("GRIM_Q4K_WINDOW_ROWS", "1") };
    let eq = run_case_m_bitwise(&dev, "q4k_rows_r4", QuantFormat::Q4K, &q4k, &acts, n, k);
    unsafe { std::env::remove_var("GRIM_Q4K_WINDOW_ROWS") };
    assert!(
        eq.iter().all(|&e| e),
        "Q4_K rows_r4 m=4 rows not bitwise: {eq:?}"
    );
}

#[test]
fn q4k_m_equals_two_bitwise_matches_two_single_rows() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let n = 256usize;
    let k = 512usize;
    let mut seed = 0x4242u64;
    let a_row: Vec<f32> = (0..k).map(|_| rand_f32(&mut seed)).collect();
    let b_row: Vec<f32> = (0..k).map(|_| rand_f32(&mut seed)).collect();
    let b_f32: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed)).collect();
    let q4k = grim_quant::quant_q4k(&b_f32).expect("q4k");
    let (a0, b0, c_a, c_b) = run_case(&dev, "q4k", QuantFormat::Q4K, &q4k, &a_row, &b_row, n, k);
    assert!(bit_equal(&a0, &c_a), "Q4K m=2 rowA != m=1");
    assert!(bit_equal(&b0, &c_b), "Q4K m=2 rowB != m=1");

    // ... and at the head shape (n in the head band, k = 5120, m = 2), where
    // the head's 1.04 GB is read once for both rows instead of twice.
    let (nh, kh) = (65536usize, 5120usize);
    let bh_f32: Vec<f32> = (0..nh * kh).map(|_| rand_f32(&mut seed)).collect();
    let q4k_h = grim_quant::quant_q4k(&bh_f32).expect("q4k head");
    let ah: Vec<f32> = (0..kh).map(|_| rand_f32(&mut seed)).collect();
    let bh: Vec<f32> = (0..kh).map(|_| rand_f32(&mut seed)).collect();
    unsafe { std::env::set_var("GRIM_Q4K_WINDOW_ROWS", "1") };
    let (a0h, b0h, c_ah, c_bh) = run_case(
        &dev,
        "q4k_head_rows",
        QuantFormat::Q4K,
        &q4k_h,
        &ah,
        &bh,
        nh,
        kh,
    );
    unsafe { std::env::remove_var("GRIM_Q4K_WINDOW_ROWS") };
    assert!(bit_equal(&a0h, &c_ah), "Q4K head rows_r2 m=2 rowA != m=1");
    assert!(bit_equal(&b0h, &c_bh), "Q4K head rows_r2 m=2 rowB != m=1");

    // The rows_r2 bakeoff route must meet the same bar. Its float tail is
    // now the m=1 tree (`d_a*(d*(float)sc)*pos - sum_a*(dmin*m)`), not the
    // old pre-associated `(d*sc)*(pos*d_a)`, so it should reproduce the m=1
    // rows bit for bit while sharing the weight read.
    unsafe { std::env::set_var("GRIM_Q4K_WINDOW_ROWS", "1") };
    let (a0r, b0r, c_ar, c_br) = run_case(
        &dev,
        "q4k_rows",
        QuantFormat::Q4K,
        &q4k,
        &a_row,
        &b_row,
        n,
        k,
    );
    unsafe { std::env::remove_var("GRIM_Q4K_WINDOW_ROWS") };
    assert!(bit_equal(&a0r, &c_ar), "Q4K rows_r2 m=2 rowA != m=1");
    assert!(bit_equal(&b0r, &c_br), "Q4K rows_r2 m=2 rowB != m=1");
}

/// The LM head (n >= 65536) must enter the same bitwise per-row window at
/// m=2 as the body does. Regression for the dispatch gate that used to send
/// m>1 head rows to the 16-row WMMA tile (measured 9.8-10x an m=1 head at the
/// 27B head shape, benches/mtp_window_gemv_bench.rs::lm_head_27b_m_sweep).
#[test]
fn q6k_head_m_equals_two_bitwise_matches_two_single_rows() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    // n = 65536 is the smallest LM-head width (kquant_dot4_ok_for is n < 65536);
    // k = 5120 is the 27B head's inner dim.
    let n = 65536usize;
    let k = 5120usize;
    let mut seed = 0x678Au64;
    let a_row: Vec<f32> = (0..k).map(|_| rand_f32(&mut seed)).collect();
    let b_row: Vec<f32> = (0..k).map(|_| rand_f32(&mut seed)).collect();
    let b_f32: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed)).collect();
    let q6k = grim_quant::quant_q6k(&b_f32).expect("q6k");
    let (a0, b0, c_a, c_b) = run_case(
        &dev,
        "q6k_head",
        QuantFormat::Q6K,
        &q6k,
        &a_row,
        &b_row,
        n,
        k,
    );
    assert!(bit_equal(&a0, &c_a), "Q6K head m=2 rowA != m=1");
    assert!(bit_equal(&b0, &c_b), "Q6K head m=2 rowB != m=1");
}

#[test]
fn f32_matmul_batch_two_bitwise_matches_batch_one() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let n = 512usize;
    let k = 512usize;
    let mut seed = 0xF00Du64;
    let a_row: Vec<f32> = (0..k).map(|_| rand_f32(&mut seed)).collect();
    let b_row: Vec<f32> = (0..k).map(|_| rand_f32(&mut seed)).collect();
    let w: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed)).collect();
    let w_dev = CoreTensorOps::from_cpu(&dev, &w, &Shape::new(vec![n, k]), DType::F32).expect("w");

    let one = |row: &[f32]| -> Vec<f32> {
        let a = CoreTensorOps::from_cpu(&dev, row, &Shape::new(vec![1, k]), DType::F32).expect("a");
        let (s, h) = dev
            .matmul(a.as_ref(), w_dev.as_ref(), &Shape::new(vec![1, n]))
            .expect("mm1");
        h.synchronize().expect("sync");
        s.to_cpu_vec_f32().expect("d2h")
    };
    let (a0, b0) = (one(&a_row), one(&b_row));

    let both = [a_row.clone(), b_row.clone()].concat();
    let a = CoreTensorOps::from_cpu(&dev, &both, &Shape::new(vec![2, k]), DType::F32).expect("a2");
    let (s, h) = dev
        .matmul(a.as_ref(), w_dev.as_ref(), &Shape::new(vec![2, n]))
        .expect("mm2");
    h.synchronize().expect("sync");
    let c = s.to_cpu_vec_f32().expect("d2h");
    let (c_a, c_b) = (c[..n].to_vec(), c[n..].to_vec());

    let eq_a = bit_equal(&a0, &c_a);
    let eq_b = bit_equal(&b0, &c_b);
    let d_a = a0
        .iter()
        .zip(&c_a)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    eprintln!("[f32-mm] batch=2 rows bitwise vs batch=1: rowA={eq_a} (max {d_a:.3e}) rowB={eq_b}");
    assert!(eq_a && eq_b, "f32 matmul batch=2 != batch=1");
}

#[test]
fn conv1d_causal_seq_two_matches_two_single_steps() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    // conv_dim channels, taps=4
    let conv_dim = 64usize;
    let taps = 4usize;
    let mut seed = 0xCAFEu64;
    let a_tok: Vec<f32> = (0..conv_dim).map(|_| rand_f32(&mut seed)).collect();
    let b_tok: Vec<f32> = (0..conv_dim).map(|_| rand_f32(&mut seed)).collect();
    let w: Vec<f32> = (0..conv_dim * taps).map(|_| rand_f32(&mut seed)).collect();
    let w_dev = CoreTensorOps::from_cpu(&dev, &w, &Shape::new(vec![conv_dim, taps]), DType::F32)
        .expect("w");

    let state_shape = Shape::new(vec![1, taps - 1, conv_dim]);

    // Reference: two seq_len==1 calls with a carried ring.
    let st0 = CoreTensorOps::from_cpu(
        &dev,
        &vec![0.0f32; (taps - 1) * conv_dim],
        &state_shape,
        DType::F32,
    )
    .expect("st0");
    let (o_a, h) = dev
        .short_conv1d_causal_step(
            a_tok_dev(&dev, &a_tok).as_ref(),
            w_dev.as_ref(),
            None,
            st0.as_ref(),
            &Shape::new(vec![1, conv_dim]),
        )
        .expect("conv a");
    h.synchronize().expect("sync");
    // Ring after step A is inside st0 (in place) — read it back for step B.
    let st1 = st0.to_cpu_vec_f32().expect("d2h ring");
    let st1_dev = CoreTensorOps::from_cpu(&dev, &st1, &state_shape, DType::F32).expect("st1");
    let (o_b, h) = dev
        .short_conv1d_causal_step(
            a_tok_dev(&dev, &b_tok).as_ref(),
            w_dev.as_ref(),
            None,
            st1_dev.as_ref(),
            &Shape::new(vec![1, conv_dim]),
        )
        .expect("conv b");
    h.synchronize().expect("sync");
    let b0 = o_b.to_cpu_vec_f32().expect("d2h b");
    let a0 = o_a.to_cpu_vec_f32().expect("d2h a");

    // Window: one seq_len==2 call on a fresh ring.
    let st2 = CoreTensorOps::from_cpu(
        &dev,
        &vec![0.0f32; (taps - 1) * conv_dim],
        &state_shape,
        DType::F32,
    )
    .expect("st2");
    let both = [a_tok.clone(), b_tok.clone()].concat();
    let x2 = CoreTensorOps::from_cpu(&dev, &both, &Shape::new(vec![2, conv_dim]), DType::F32)
        .expect("x2");
    let (c, h) = dev
        .short_conv1d_causal_step(
            x2.as_ref(),
            w_dev.as_ref(),
            None,
            st2.as_ref(),
            &Shape::new(vec![2, conv_dim]),
        )
        .expect("conv 2");
    h.synchronize().expect("sync");
    let c = c.to_cpu_vec_f32().expect("d2h c");
    let (c_a, c_b) = (c[..conv_dim].to_vec(), c[conv_dim..].to_vec());

    let eq_a = bit_equal(&a0, &c_a);
    let eq_b = bit_equal(&b0, &c_b);
    let d_a = a0
        .iter()
        .zip(&c_a)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    let d_b = b0
        .iter()
        .zip(&c_b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    eprintln!(
        "[conv1d] seq=2 rows bitwise vs 2x seq=1: rowA={eq_a} (max {d_a:.3e}) rowB={eq_b} (max {d_b:.3e})"
    );
    assert!(eq_a && eq_b, "short_conv1d seq=2 != 2x seq=1");
}

fn a_tok_dev(dev: &RocmDevice, row: &[f32]) -> Box<dyn grim_tensor::BackendStorage> {
    CoreTensorOps::from_cpu(dev, row, &Shape::new(vec![1, row.len()]), DType::F32).expect("tok")
}

/// Short-conv trunk kernel: a 2-row call must equal two 1-row calls bitwise
/// (outputs AND the updated ring state). This is the sconv member of the
/// verify-window family: q8_1 quantization downstream turns any 1-ulp
/// difference into ~1e-2, so the window needs every kernel bitwise.
#[test]
fn sconv_static_seq_two_matches_two_single_steps() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let dim = 64usize;
    let k = 4usize;
    let hist = k - 1;
    let mut seed = 0x5C0Fu64;
    let x: Vec<f32> = (0..2 * dim).map(|_| rand_f32(&mut seed)).collect();
    let w: Vec<f32> = (0..k * dim).map(|_| rand_f32(&mut seed)).collect();
    let state0: Vec<f32> = (0..hist * dim).map(|_| rand_f32(&mut seed)).collect();

    let f32ty = DType {
        arith: grim_tensor::ArithType::F32,
        storage: Storage::Native,
    };
    let up = |v: &[f32]| {
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        MemoryOps::from_cpu_bytes(&dev, bytes, &Shape::new(vec![v.len()]), f32ty.clone())
            .expect("upload")
    };
    let x_dev = up(&x);
    let w_dev = up(&w);

    // One 2-row call.
    let st2 = up(&state0);
    let (out2, h2) = dev
        .inkling2_sconv_static(
            x_dev.as_ref(),
            w_dev.as_ref(),
            st2.as_ref(),
            2,
            dim,
            k,
            hist,
        )
        .expect("sconv seq=2");
    h2.synchronize().expect("sync");
    let o2 = out2.to_cpu_vec_f32().expect("out2 d2h");
    let s2 = st2.to_cpu_vec_f32().expect("state2 d2h");

    // Two 1-row calls from the same initial state.
    let st1 = up(&state0);
    let row0 = up(&x[..dim]);
    let row1 = up(&x[dim..]);
    let (o1a, h1a) = dev
        .inkling2_sconv_static(row0.as_ref(), w_dev.as_ref(), st1.as_ref(), 1, dim, k, hist)
        .expect("sconv row0");
    h1a.synchronize().expect("sync");
    let (o1b, h1b) = dev
        .inkling2_sconv_static(row1.as_ref(), w_dev.as_ref(), st1.as_ref(), 1, dim, k, hist)
        .expect("sconv row1");
    h1b.synchronize().expect("sync");
    let a = o1a.to_cpu_vec_f32().expect("o1a d2h");
    let b = o1b.to_cpu_vec_f32().expect("o1b d2h");
    let s1 = st1.to_cpu_vec_f32().expect("state1 d2h");

    let md = |x: &[f32], y: &[f32]| {
        x.iter()
            .zip(y)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
    };
    let d_row0 = md(&o2[..dim], &a);
    let d_row1 = md(&o2[dim..], &b);
    let d_state = md(&s2, &s1);
    eprintln!("[sconv] seq=2 vs 2x seq=1: row0={d_row0:.3e} row1={d_row1:.3e} state={d_state:.3e}");
    assert!(
        bit_equal(&o2[..dim], &a),
        "sconv row0 not bitwise ({d_row0})"
    );
    assert!(
        bit_equal(&o2[dim..], &b),
        "sconv row1 not bitwise ({d_row1})"
    );
    assert!(
        bit_equal(&s2, &s1),
        "sconv ring state not bitwise ({d_state})"
    );
}

/// Block-attention (attention-residual pooling) trunk kernel: row 0 of a
/// 2-row call must equal a 1-row call on the same row-0 states bitwise.
#[test]
fn block_attn_seq_two_row0_matches_seq_one() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let (n_blocks, nq, dim) = (3usize, 2usize, 64usize);
    let eps = 1e-6f32;
    let mut seed = 0xB10Cu64;
    let states2: Vec<f32> = (0..n_blocks * 2 * dim)
        .map(|_| rand_f32(&mut seed))
        .collect();
    let cur2: Vec<f32> = (0..2 * dim).map(|_| rand_f32(&mut seed)).collect();
    let queries: Vec<f32> = (0..nq * dim).map(|_| rand_f32(&mut seed)).collect();

    let f32ty = DType {
        arith: grim_tensor::ArithType::F32,
        storage: Storage::Native,
    };
    let up = |v: &[f32]| {
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        MemoryOps::from_cpu_bytes(&dev, bytes, &Shape::new(vec![v.len()]), f32ty.clone())
            .expect("upload")
    };
    let st2 = up(&states2);
    let cu2 = up(&cur2);
    let q = up(&queries);
    let (out2, h2) = dev
        .inkling2_block_attn(
            Some(st2.as_ref()),
            cu2.as_ref(),
            q.as_ref(),
            n_blocks,
            nq,
            2,
            dim,
            eps,
        )
        .expect("block_attn seq=2");
    h2.synchronize().expect("sync");
    let o2 = out2.to_cpu_vec_f32().expect("out2 d2h");

    // Row-0 view of the same data, as a 1-row call.
    let states1: Vec<f32> = (0..n_blocks)
        .flat_map(|b| states2[b * 2 * dim..b * 2 * dim + dim].to_vec())
        .collect();
    let st1 = up(&states1);
    let cu1 = up(&cur2[..dim]);
    let (out1, h1) = dev
        .inkling2_block_attn(
            Some(st1.as_ref()),
            cu1.as_ref(),
            q.as_ref(),
            n_blocks,
            nq,
            1,
            dim,
            eps,
        )
        .expect("block_attn seq=1");
    h1.synchronize().expect("sync");
    let o1 = out1.to_cpu_vec_f32().expect("out1 d2h");

    // Output layout is [nq, seq, dim] (kernel: out + (q*seq + s)*dim), so
    // row 0 of query q lives at (q*2 + 0)*dim in the 2-row call and q*dim in
    // the 1-row call.
    let md = |x: &[f32], y: &[f32]| {
        x.iter()
            .zip(y)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
    };
    let row0 = |o: &[f32], seq: usize| -> Vec<f32> {
        (0..nq)
            .flat_map(|q| o[(q * seq) * dim..(q * seq + 1) * dim].to_vec())
            .collect()
    };
    let g0 = row0(&o2, 2);
    let e0 = row0(&o1, 1);
    let d0 = md(&g0, &e0);
    eprintln!("[blockattn] row0 seq=2 vs seq=1: max|d| = {d0:.3e}");
    assert!(bit_equal(&g0, &e0), "block_attn row0 not bitwise ({d0})");
}

/// Router trunk kernel: row 0 of a 2-row sigmoid-top-k must be bitwise equal
/// (ids AND weights) to a 1-row call on the same row. The router's top-k is a
/// discrete choice, so any difference here flips experts outright.
#[test]
fn router_seq_two_row0_matches_seq_one() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let (n_exp, k_top) = (128usize, 8usize);
    let route_scale = 8.0f32;
    let mut seed = 0x7070u64;
    let r: Vec<f32> = (0..2 * n_exp).map(|_| rand_f32(&mut seed)).collect();
    let bias: Vec<f32> = (0..n_exp).map(|_| rand_f32(&mut seed)).collect();
    let f32ty = DType {
        arith: grim_tensor::ArithType::F32,
        storage: Storage::Native,
    };
    let up = |v: &[f32]| {
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        MemoryOps::from_cpu_bytes(&dev, bytes, &Shape::new(vec![v.len()]), f32ty.clone())
            .expect("upload")
    };
    let b = up(&bias);
    let r2 = up(&r);
    let (ids2, wts2, h2) = dev
        .inkling2_sigmoid_topk_router(r2.as_ref(), Some(b.as_ref()), 2, n_exp, k_top, route_scale)
        .expect("router seq=2");
    h2.synchronize().expect("sync");
    let r1 = up(&r[..n_exp]);
    let (ids1, wts1, h1) = dev
        .inkling2_sigmoid_topk_router(r1.as_ref(), Some(b.as_ref()), 1, n_exp, k_top, route_scale)
        .expect("router seq=1");
    h1.synchronize().expect("sync");
    let i2 = ids2.to_cpu_vec_u32().expect("ids2");
    let i1 = ids1.to_cpu_vec_u32().expect("ids1");
    let w2 = wts2.to_cpu_vec_f32().expect("wts2");
    let w1 = wts1.to_cpu_vec_f32().expect("wts1");
    eprintln!(
        "[router] row0 ids seq=2 {:?} vs seq=1 {:?}",
        &i2[..k_top],
        &i1[..k_top]
    );
    assert_eq!(&i2[..k_top], &i1[..k_top], "router row0 ids differ");
    assert!(
        bit_equal(&w2[..k_top], &w1),
        "router row0 weights not bitwise"
    );
}

/// f32 trunk attention: row 0 of a 2-row window must equal a 1-row call
/// bitwise when the arena's extra row is a wild outlier. This is the kernel the
/// component bisect left as the last unverified family for the M=n anchor.
#[test]
fn f32_attention_seq_two_row0_matches_seq_one() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let (nq, nkv, hd) = (24usize, 8usize, 128usize);
    let ctx = 20usize;
    let kv_len = ctx + 2;
    let d_rel = 16usize;
    let extent = 1024usize;
    let mut seed = 0xA77Eu64;
    let q: Vec<f32> = (0..2 * nq * hd).map(|_| rand_f32(&mut seed)).collect();
    // Row 20 = "anchor's own KV"; row 21 = outlier so a leak is unmistakable.
    let mut k: Vec<f32> = (0..(ctx + 1) * nkv * hd)
        .map(|_| rand_f32(&mut seed))
        .collect();
    let mut v: Vec<f32> = (0..(ctx + 1) * nkv * hd)
        .map(|_| rand_f32(&mut seed))
        .collect();
    k.extend((0..nkv * hd).map(|_| 50.0f32));
    v.extend((0..nkv * hd).map(|_| 50.0f32));
    let rel_q: Vec<f32> = (0..2 * nq * d_rel).map(|_| rand_f32(&mut seed)).collect();
    let rel_proj: Vec<f32> = (0..extent * d_rel).map(|_| rand_f32(&mut seed)).collect();
    let sinks: Vec<f32> = (0..2 * nq).map(|_| rand_f32(&mut seed)).collect();
    let f32ty = DType {
        arith: grim_tensor::ArithType::F32,
        storage: Storage::Native,
    };
    let up = |v: &[f32]| {
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        MemoryOps::from_cpu_bytes(&dev, bytes, &Shape::new(vec![v.len()]), f32ty.clone())
            .expect("upload")
    };
    let q_dev = up(&q);
    let k_dev = up(&k);
    let v_dev = up(&v);
    let rq_dev = up(&rel_q);
    let rp_dev = up(&rel_proj);
    let sk_dev = up(&sinks);

    // seq=2: rows 0,1 at positions ctx, ctx+1; arena holds ctx+2 rows.
    let (o2, h2) = dev
        .qkv_attention_inkling2_f32(
            q_dev.as_ref(),
            k_dev.as_ref(),
            v_dev.as_ref(),
            Some(rq_dev.as_ref()),
            Some(rp_dev.as_ref()),
            Some(sk_dev.as_ref()),
            nkv,
            kv_len,
            ctx as u32,
            None,
            d_rel,
            extent,
            &Shape::new(vec![2, nq, hd]),
        )
        .expect("attn seq=2");
    h2.synchronize().expect("sync");
    let o2v = o2.to_cpu_vec_f32().expect("o2");

    // seq=1: same row 0, arena length ctx+1 (the outlier row is simply absent).
    let (o1, h1) = dev
        .qkv_attention_inkling2_f32(
            q_dev.as_ref(),
            k_dev.as_ref(),
            v_dev.as_ref(),
            Some(rq_dev.as_ref()),
            Some(rp_dev.as_ref()),
            Some(sk_dev.as_ref()),
            nkv,
            ctx + 1,
            ctx as u32,
            None,
            d_rel,
            extent,
            &Shape::new(vec![1, nq, hd]),
        )
        .expect("attn seq=1");
    h1.synchronize().expect("sync");
    let o1v = o1.to_cpu_vec_f32().expect("o1");

    let row0 = &o2v[..nq * hd];
    let md = row0
        .iter()
        .zip(&o1v)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    eprintln!("[f32attn] row0 seq=2 (arena+outlier) vs seq=1: max|d| = {md:.3e}");
    assert!(
        bit_equal(row0, &o1v),
        "f32 attention row0 not bitwise ({md})"
    );
}

// ── M-window shared weight-read arm (Task 8) ─────────────────────────────────

/// Pack `w` (n rows of k) with grim-quant's own encoder for `qfmt`.
fn pack_weights(qfmt: QuantFormat, w: &[f32]) -> Vec<u8> {
    match qfmt {
        QuantFormat::Q4K => grim_quant::quant_q4k(w).expect("q4k"),
        QuantFormat::Q5K => grim_quant::quant_q5k(w).expect("q5k"),
        QuantFormat::Q6K => grim_quant::quant_q6k(w).expect("q6k"),
        QuantFormat::Iq4Xs => grim_quant::quant_iq4xs(w).expect("iq4xs"),
        QuantFormat::Iq3S => grim_quant::quant_iq3s(w).expect("iq3s"),
        other => panic!("no packer wired for {other:?}"),
    }
}

/// Run one m-row window call and the same m rows as m separate 1-row calls.
/// Returns (window rows concatenated, per-row solo results).
fn run_window_vs_solo(
    dev: &RocmDevice,
    qfmt: QuantFormat,
    m: usize,
    n: usize,
    k: usize,
) -> (Vec<f32>, Vec<Vec<f32>>) {
    let mut seed = 0x51D0u64;
    let b_f32: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed)).collect();
    let b_bytes = pack_weights(qfmt, &b_f32);
    let q_dtype = DType {
        arith: grim_tensor::ArithType::F32,
        storage: Storage::from(qfmt),
    };
    let b_dev = MemoryOps::from_cpu_bytes(dev, &b_bytes, &Shape::new(vec![b_bytes.len()]), q_dtype)
        .expect("upload weights");

    let acts: Vec<f32> = (0..m * k).map(|_| rand_f32(&mut seed)).collect();

    let mut solo = Vec::with_capacity(m);
    for r in 0..m {
        let a = CoreTensorOps::from_cpu(
            dev,
            &acts[r * k..(r + 1) * k],
            &Shape::new(vec![1, k]),
            DType::F32,
        )
        .expect("upload 1-row act");
        let (c, h) = dev
            .quantized_matmul(
                a.as_ref(),
                b_dev.as_ref(),
                &[],
                qfmt,
                &Shape::new(vec![1, n]),
            )
            .expect("m=1 matmul");
        h.synchronize().expect("sync");
        solo.push(c.to_cpu_vec_f32().expect("d2h"));
    }

    let a = CoreTensorOps::from_cpu(dev, &acts, &Shape::new(vec![m, k]), DType::F32)
        .expect("upload m-row act");
    let (c, h) = dev
        .quantized_matmul(
            a.as_ref(),
            b_dev.as_ref(),
            &[],
            qfmt,
            &Shape::new(vec![m, n]),
        )
        .expect("m-row matmul");
    h.synchronize().expect("sync");
    let win = c.to_cpu_vec_f32().expect("d2h");
    (win, solo)
}

/// GRIM_MTP_WINDOW_SHARED=1 must serve the M-window with the weight-shared
/// kernels AND every window row must be bit-equal to the same row as a plain
/// M=1 decode. Q5_K is deliberately absent: its `_multi` kernel rounds
/// differently (max 1.5e-5 under GRIM_MTP_WINDOW_MULTI=1), so the shared flag
/// must never select it.
#[test]
fn window_shared_rows_bitwise_equal_m1() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let (n, k) = (256usize, 512usize);
    // (format, kernel entry the shared branch must select)
    let cases = [
        (QuantFormat::Q4K, "grim_dot4_q4k_q81_gemv_4row_u4_multi"),
        (QuantFormat::Q6K, "grim_dot4_q6k_q81_gemv_4row_u4_multi"),
        (QuantFormat::Iq4Xs, "grim_dot4_iq4xs_q81_gemv_4row_u4_multi"),
    ];
    // Read per launch by the dispatch (same as GRIM_MTP_WINDOW_MULTI), so
    // toggling it here is visible. GPU-test bodies are serialized by the lock.
    unsafe { std::env::set_var("GRIM_MTP_WINDOW_SHARED", "1") };
    for (qfmt, entry) in cases {
        for &m in &[2usize, 3, 4, 8] {
            // Warm the JIT/function cache so the route counter sees the entry.
            let _ = run_window_vs_solo(&dev, qfmt, m, n, k);
            grim_backend_rocm::reset_kernel_route_counters();
            let (win, solo) = run_window_vs_solo(&dev, qfmt, m, n, k);
            for r in 0..m {
                assert!(
                    bit_equal(&win[r * n..(r + 1) * n], &solo[r]),
                    "{qfmt:?} m={m} row {r}: shared window row != M=1"
                );
            }
            let routes = grim_backend_rocm::kernel_route_snapshot();
            assert!(
                routes.iter().any(|(e, c)| e == entry && *c > 0),
                "{qfmt:?} m={m}: shared branch did not select {entry}; routes={routes:?}"
            );
        }
    }
    unsafe { std::env::remove_var("GRIM_MTP_WINDOW_SHARED") };
}

/// The lm head is the shape where sharing decides 2x (m2/m1 = 1.99
/// measured). This drives the REAL Q8_1 dispatch entry at n=65536, k=5120,
/// m=2 in both forms and requires the rows to be bitwise equal:
/// `quantized_matmul` with f32 activations routes to the f32act kernel, so it
/// cannot attest this path.
#[test]
fn window_shared_head_q81_rows_bitwise_equal_m1() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let (n, k, m) = (65536usize, 5120usize, 2usize);
    let mut seed = 0x678Au64;
    let w: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed)).collect();
    let w_q6k = grim_quant::quant_q6k(&w).expect("q6k");
    let a: Vec<f32> = (0..m * k).map(|_| rand_f32(&mut seed)).collect();

    let f32_dt = || DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    let u8_dt = || DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    };
    let a_t = MemoryOps::from_cpu_bytes(
        &dev,
        &a.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        &Shape::new(vec![m, k]),
        f32_dt(),
    )
    .expect("upload act");
    let a_q81_t = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; m * (k / 32) * 36],
        &Shape::new(vec![m, k]),
        u8_dt(),
    )
    .expect("alloc q81");
    let a_f32_st = grim_backend_rocm::as_rocm(&*a_t).unwrap();
    let a_st = grim_backend_rocm::as_rocm(&*a_q81_t).unwrap();
    dev.launch_quantize_q8_1(a_f32_st, a_st, m, k)
        .expect("quantize act");

    let w_t = MemoryOps::from_cpu_bytes(&dev, &w_q6k, &Shape::new(vec![n, k]), u8_dt())
        .expect("upload w");
    let w_st = grim_backend_rocm::as_rocm(&*w_t).unwrap();
    let y_t = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; m * n * 4],
        &Shape::new(vec![m, n]),
        f32_dt(),
    )
    .expect("alloc y");
    let y_st = grim_backend_rocm::as_rocm(&*y_t).unwrap();

    let run = |path: &str, y: &grim_backend_rocm::RocmStorage| -> Vec<f32> {
        unsafe { std::env::set_var("GRIM_Q6K_HEAD_PATH", path) };
        dev.launch_dot4_q6k_q81_gemv(a_st, w_st, y, m, n, k)
            .expect("gemv");
        dev.synchronize();
        unsafe { std::env::remove_var("GRIM_Q6K_HEAD_PATH") };
        y.copy_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    // Warm JIT on the per-row form, then measure both forms.
    let _ = run("rowwise", y_st);
    let rowwise = run("rowwise", y_st);
    let shared = run("shared", y_st);
    for r in 0..m {
        assert!(
            bit_equal(&rowwise[r * n..(r + 1) * n], &shared[r * n..(r + 1) * n]),
            "Q6K head m=2 row {r}: shared form != per-row form"
        );
    }
}

/// The head emission chain (shared GEMV + fused candidate merge) must return
/// exactly the host argmax of the same rows - ids AND values - so a caller can
/// skip the vocabulary-wide D2H. Ties keep the lower id on both sides.
#[test]
fn head_argmax_chain_matches_host_argmax() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let (n, k, m) = (4096usize, 5120usize, 3usize);
    let mut seed = 0x1234u64;
    let w: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed)).collect();
    let w_q6k = grim_quant::quant_q6k(&w).expect("q6k");
    let a: Vec<f32> = (0..m * k).map(|_| rand_f32(&mut seed)).collect();

    let f32_dt = || DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    let u8_dt = || DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    };
    let a_t = MemoryOps::from_cpu_bytes(
        &dev,
        &a.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        &Shape::new(vec![m, k]),
        f32_dt(),
    )
    .expect("upload act");
    let a_q81_t = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; m * (k / 32) * 36],
        &Shape::new(vec![m, k]),
        u8_dt(),
    )
    .expect("alloc q81");
    let a_f32_st = grim_backend_rocm::as_rocm(&*a_t).unwrap();
    let a_st = grim_backend_rocm::as_rocm(&*a_q81_t).unwrap();
    dev.launch_quantize_q8_1(a_f32_st, a_st, m, k)
        .expect("quantize act");

    let w_t = MemoryOps::from_cpu_bytes(&dev, &w_q6k, &Shape::new(vec![n, k]), u8_dt())
        .expect("upload w");
    let w_st = grim_backend_rocm::as_rocm(&*w_t).unwrap();
    let y_t = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; m * n * 4],
        &Shape::new(vec![m, n]),
        f32_dt(),
    )
    .expect("alloc y");
    let y_st = grim_backend_rocm::as_rocm(&*y_t).unwrap();
    let n_blocks = n.div_ceil(4);
    let cand_t = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; m * n_blocks * 8],
        &Shape::new(vec![m, n_blocks]),
        u8_dt(),
    )
    .expect("alloc cand");
    let cand_st = grim_backend_rocm::as_rocm(&*cand_t).unwrap();
    let bval_t = MemoryOps::from_cpu_bytes(&dev, &vec![0u8; m * 4], &Shape::new(vec![m]), f32_dt())
        .expect("alloc bval");
    let bval_st = grim_backend_rocm::as_rocm(&*bval_t).unwrap();
    let btok_t = MemoryOps::from_cpu_bytes(&dev, &vec![0u8; m * 4], &Shape::new(vec![m]), u8_dt())
        .expect("alloc btok");
    let btok_st = grim_backend_rocm::as_rocm(&*btok_t).unwrap();

    // Reference rows: the per-row form through the same Q8_1 entry.
    unsafe { std::env::set_var("GRIM_Q6K_HEAD_PATH", "rowwise") };
    dev.launch_dot4_q6k_q81_gemv(a_st, w_st, y_st, m, n, k)
        .expect("rowwise gemv");
    dev.synchronize();
    unsafe { std::env::remove_var("GRIM_Q6K_HEAD_PATH") };
    let rows: Vec<f32> = y_st
        .copy_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    dev.launch_q6k_head_argmax_for_ab(a_st, w_st, y_st, cand_st, bval_st, btok_st, m, n, k)
        .expect("head argmax chain");
    dev.synchronize();
    let toks: Vec<u32> = btok_st
        .copy_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let vals: Vec<f32> = bval_st
        .copy_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for r in 0..m {
        let row = &rows[r * n..(r + 1) * n];
        let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
        for (i, &v) in row.iter().enumerate() {
            if v > bv {
                bv = v;
                bi = i;
            }
        }
        assert_eq!(toks[r] as usize, bi, "row {r}: chain argmax != host argmax");
        assert_eq!(
            vals[r].to_bits(),
            bv.to_bits(),
            "row {r}: chain value {} != host {}",
            vals[r],
            bv
        );
    }
}

/// Stage 1/2 of the screened head:
/// - the exact rerank of a candidate is BITWISE the m=1 GEMV's value for that
///   (row, token) (same lane mapping and expression);
/// - the qh-plane proxy's top-1 recall against the exact argmax is measured
///   and printed (it is a screen, never an emitted logit).
#[test]
fn head_proxy_and_exact_rerank() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let (n, k, m) = (4096usize, 5120usize, 3usize);
    let mut seed = 0x9876u64;
    let w: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed)).collect();
    let w_q6k = grim_quant::quant_q6k(&w).expect("q6k");
    let a: Vec<f32> = (0..m * k).map(|_| rand_f32(&mut seed)).collect();
    let f32_dt = || DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    let u8_dt = || DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    };
    let a_t = MemoryOps::from_cpu_bytes(
        &dev,
        &a.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        &Shape::new(vec![m, k]),
        f32_dt(),
    )
    .expect("act");
    let a_q81_t = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; m * (k / 32) * 36],
        &Shape::new(vec![m, k]),
        u8_dt(),
    )
    .expect("q81");
    let a_f32_st = grim_backend_rocm::as_rocm(&*a_t).unwrap();
    let a_st = grim_backend_rocm::as_rocm(&*a_q81_t).unwrap();
    dev.launch_quantize_q8_1(a_f32_st, a_st, m, k)
        .expect("quantize");
    let w_t = MemoryOps::from_cpu_bytes(&dev, &w_q6k, &Shape::new(vec![n, k]), u8_dt()).expect("w");
    let w_st = grim_backend_rocm::as_rocm(&*w_t).unwrap();
    let y_t = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; m * n * 4],
        &Shape::new(vec![m, n]),
        f32_dt(),
    )
    .expect("rows");
    let y_st = grim_backend_rocm::as_rocm(&*y_t).unwrap();
    let px_t = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; m * n * 4],
        &Shape::new(vec![m, n]),
        f32_dt(),
    )
    .expect("rows");
    let px_st = grim_backend_rocm::as_rocm(&*px_t).unwrap();
    let read = |st: &grim_backend_rocm::RocmStorage| -> Vec<f32> {
        st.copy_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    // Exact rows: the per-row form through the real Q8_1 entry.
    unsafe { std::env::set_var("GRIM_Q6K_HEAD_PATH", "rowwise") };
    dev.launch_dot4_q6k_q81_gemv(a_st, w_st, y_st, m, n, k)
        .expect("exact");
    dev.synchronize();
    unsafe { std::env::remove_var("GRIM_Q6K_HEAD_PATH") };
    let rows = read(y_st);
    // Proxy rows.
    dev.launch_dot4_4row_u4_multi_for_ab("grim_q6k_head_proxy", a_st, w_st, px_st, m, n, k)
        .expect("proxy");
    dev.synchronize();
    let proxy = read(px_st);

    let argmax = |row: &[f32]| -> usize {
        let mut bi = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > bv {
                bv = v;
                bi = i;
            }
        }
        bi
    };
    let mut hits = 0usize;
    for r in 0..m {
        let er = &rows[r * n..(r + 1) * n];
        let pr = &proxy[r * n..(r + 1) * n];
        if argmax(er) == argmax(pr) {
            hits += 1;
        }
    }
    eprintln!("[proxy] top-1 recall {hits}/{m}");

    // Exact rerank: candidates = the exact argmax plus two random tokens per
    // row. Every reranked value must be bitwise the exact row's value.
    let mut toks: Vec<u32> = Vec::new();
    for r in 0..m {
        toks.push(argmax(&rows[r * n..(r + 1) * n]) as u32);
        toks.push(((r * 7919 + 13) % n) as u32);
        toks.push(((r * 104729 + 7) % n) as u32);
    }
    let n_cand = 3usize;
    let tok_t = MemoryOps::from_cpu_bytes(
        &dev,
        &toks
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect::<Vec<u8>>(),
        &Shape::new(vec![m, n_cand]),
        u8_dt(),
    )
    .expect("tok");
    let tok_st = grim_backend_rocm::as_rocm(&*tok_t).unwrap();
    let val_t = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; m * n_cand * 4],
        &Shape::new(vec![m, n_cand]),
        f32_dt(),
    )
    .expect("vals");
    let val_st = grim_backend_rocm::as_rocm(&*val_t).unwrap();
    dev.launch_q6k_rerank_candidates_for_ab(a_st, w_st, tok_st, val_st, m, n, k, n_cand)
        .expect("rerank");
    dev.synchronize();
    let vals = read(val_st);
    for r in 0..m {
        for c in 0..n_cand {
            let tok = toks[r * n_cand + c] as usize;
            let want = rows[r * n + tok];
            let got = vals[r * n_cand + c];
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "row {r} cand {c} (token {tok}): rerank {got} != exact {want}"
            );
        }
    }
}

/// The default m>=2 ladders of the model's dominant dtypes must also be
/// bit-equal to M=1, or the MTP window is already lossy before any
/// shared-read work: IQ3_S `rows_r2`/`rows_r4`, IQ4_XS `rows_hv2`/`hv4`/`hv8`.
/// Not gated by a flag: this is the default path.
#[test]
fn default_window_rows_bitwise_matches_m1() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let (n, k) = (256usize, 512usize);
    for qfmt in [QuantFormat::Iq3S, QuantFormat::Iq4Xs] {
        for &m in &[2usize, 3, 4, 8] {
            let (win, solo) = run_window_vs_solo(&dev, qfmt, m, n, k);
            for r in 0..m {
                assert!(
                    bit_equal(&win[r * n..(r + 1) * n], &solo[r]),
                    "{qfmt:?} m={m} row {r}: default rows ladder != M=1"
                );
            }
        }
    }
}

/// The batch short-conv scan (used by GDN prefill for seq_len >= 4) must be
/// BITWISE the per-token step kernel for every row AND for the final ring
/// state - the prefill path can then drop its per-token conv loop and two row
/// copies per token without changing a bit.
#[test]
fn conv1d_batch_scan_bitwise_matches_single_steps() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let (conv_dim, taps, seq) = (256usize, 4usize, 16usize);
    let mut seed = 0xC0FFEEu64;
    let x: Vec<f32> = (0..seq * conv_dim).map(|_| rand_f32(&mut seed)).collect();
    let w: Vec<f32> = (0..conv_dim * taps).map(|_| rand_f32(&mut seed)).collect();
    let w_dev = CoreTensorOps::from_cpu(&dev, &w, &Shape::new(vec![conv_dim, taps]), DType::F32)
        .expect("w");
    let state_shape = Shape::new(vec![1, taps - 1, conv_dim]);

    // Reference: seq single-token calls with the carried ring.
    let mut st = CoreTensorOps::from_cpu(
        &dev,
        &vec![0.0f32; (taps - 1) * conv_dim],
        &state_shape,
        DType::F32,
    )
    .expect("st");
    let mut ref_out = Vec::with_capacity(seq * conv_dim);
    for t in 0..seq {
        let row = a_tok_dev(&dev, &x[t * conv_dim..(t + 1) * conv_dim]);
        let (o, h) = dev
            .short_conv1d_causal_step(
                row.as_ref(),
                w_dev.as_ref(),
                None,
                st.as_ref(),
                &Shape::new(vec![1, conv_dim]),
            )
            .expect("conv step");
        h.synchronize().expect("sync");
        ref_out.extend_from_slice(&o.to_cpu_vec_f32().expect("d2h out"));
        st = CoreTensorOps::from_cpu(
            &dev,
            &st.to_cpu_vec_f32().expect("d2h ring"),
            &state_shape,
            DType::F32,
        )
        .expect("st next");
    }
    let ref_state = st.to_cpu_vec_f32().expect("d2h final ring");

    // One batched call (the scan kernel).
    let st2 = CoreTensorOps::from_cpu(
        &dev,
        &vec![0.0f32; (taps - 1) * conv_dim],
        &state_shape,
        DType::F32,
    )
    .expect("st2");
    let x_dev =
        CoreTensorOps::from_cpu(&dev, &x, &Shape::new(vec![seq, conv_dim]), DType::F32).expect("x");
    let (o, h) = dev
        .short_conv1d_causal_step(
            x_dev.as_ref(),
            w_dev.as_ref(),
            None,
            st2.as_ref(),
            &Shape::new(vec![seq, conv_dim]),
        )
        .expect("conv batch");
    h.synchronize().expect("sync");
    let batch_out = o.to_cpu_vec_f32().expect("d2h batch");
    let batch_state = st2.to_cpu_vec_f32().expect("d2h batch ring");

    let nd = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    };
    let md = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    };
    eprintln!(
        "[conv1d-scan] seq={seq} outputs {} diffs (max {:.3e}), ring state {} diffs (max {:.3e})",
        nd(&batch_out, &ref_out),
        md(&batch_out, &ref_out),
        nd(&batch_state, &ref_state),
        md(&batch_state, &ref_state)
    );
    assert_eq!(
        nd(&batch_out, &ref_out),
        0,
        "scan outputs != single steps (bitwise)"
    );
    assert_eq!(
        nd(&batch_state, &ref_state),
        0,
        "scan ring state != single steps (bitwise)"
    );
}

/// Depth-4 (M=5) IQ3_XXS single-pass 5-row GEMV (`rows_r5`) must be bitwise
/// equal to 5 sequential M=1 GEMVs on every row `0..5`.
#[test]
fn iq3xxs_m5_rows_r5_bitwise_matches_m1() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let (n, k, m) = (256usize, 512usize, 5usize);
    let mut seed = 0x51C3_0005u64;
    let a_rows: Vec<Vec<f32>> = (0..m)
        .map(|_| (0..k).map(|_| rand_f32(&mut seed)).collect())
        .collect();
    let b_f32: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed)).collect();
    let iq3xxs = grim_quant::quant_iq3xxs(&b_f32).expect("iq3xxs");
    let (solo, batched) = run_case_m(
        &dev,
        "iq3xxs_r5",
        QuantFormat::Iq3Xxs,
        &iq3xxs,
        &a_rows,
        n,
        k,
    );
    for r in 0..m {
        assert!(
            bit_equal(&solo[r], &batched[r]),
            "IQ3_XXS m=5 row {r} (rows_r5) is not bitwise equal to m=1"
        );
    }
}
