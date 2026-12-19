//! GSQ-RCO-3.5 M=1 SIGSEGV contract gate: the `W4A4OstQuant` arm of
//! `linear_decode_into` must route through `launch_w4a4_ostquant_gemv_blob`
//! (length-prefixed blob segment offsets, full 10-argument v5 signature) and
//! agree with the `dequant_ostquant_w4a4` CPU oracle.
//!
//! The pre-fix arm passed 8 arguments to `grim_dot8_w4a4_gemv_v5` (10 params)
//! and the blob base as `B_qweight`; the blob has an 8-byte length prefix and
//! three segments, so the kernel read the scales/zeros regions as codes and
//! uninitialized registers as `B_scales`/`B_zeros` -> SIGSEGV at M=1.
//!
//! RUN ON THIS SYSTEM:
//! `GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm --test dot4_w4a4_decode_parity`

use grim_backend_rocm::{CoreTensorOps, MemoryOps, RocmDevice};
use grim_tensor::Shape;
use grim_tensor::dtype::{ArithType, DType, OstQuantConfig, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

/// Host replica of `grim_quantize_u4_group128` (kernels/dot_gemv.rs): signed
/// symmetric nibbles in [-8, 7], `d = max|v| / 7`, `q = round(v / d)`.
fn host_aq(a: &[f32], k: usize) -> Vec<f32> {
    let ng = k / 128;
    let mut out = vec![0.0f32; a.len()];
    for g in 0..ng {
        let grp = &a[g * 128..g * 128 + 128];
        let mx = grp.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let inv = if mx > 1e-9 { 7.0 / mx } else { 0.0 };
        for (i, &v) in grp.iter().enumerate() {
            let q = (v * inv).round().clamp(-8.0, 7.0);
            out[g * 128 + i] = (mx / 7.0) * q;
        }
    }
    out
}

fn matvec(x: &[f32], wt: &[f32], in_n: usize, out_n: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; out_n];
    for (o, yv) in y.iter_mut().enumerate() {
        let mut s = 0.0f64;
        for (i, xv) in x.iter().enumerate() {
            s += (*xv as f64) * (wt[o * in_n + i] as f64);
        }
        *yv = s as f32;
    }
    y
}

fn max_diff(want: &[f32], got: &[f32]) -> f32 {
    assert_eq!(want.len(), got.len(), "length mismatch");
    let mut worst = 0.0f32;
    for (i, (w, g)) in want.iter().zip(got.iter()).enumerate() {
        let d = (w - g).abs();
        if !d.is_finite() {
            panic!("non-finite difference at {i}: want={w} got={g}");
        }
        worst = worst.max(d);
    }
    worst
}

/// `[u64 qw_len][qweight][u64 sc_len][scales][u64 zr_len][zeros]` - the
/// resident blob layout `ostquant_segment_offsets` validates.
fn pack_ostquant_blob(qw: &[u8], sc: &[u8], zr: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + qw.len() + sc.len() + zr.len());
    out.extend_from_slice(&(qw.len() as u64).to_le_bytes());
    out.extend_from_slice(qw);
    out.extend_from_slice(&(sc.len() as u64).to_le_bytes());
    out.extend_from_slice(sc);
    out.extend_from_slice(&(zr.len() as u64).to_le_bytes());
    out.extend_from_slice(zr);
    out
}

fn w4a4_dtype(group_size: usize) -> DType {
    DType {
        arith: ArithType::BF16,
        storage: Storage::W4A4OstQuant(OstQuantConfig { group_size }),
    }
}

#[test]
fn w4a4_ostquant_decode_into_matches_dequant_oracle() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };

    let (n, k) = (32usize, 512usize); // k = 4 x 128 groups
    let mut seed = 0x5EED_1234u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let w: Vec<f32> = (0..n * k).map(|_| rand() * 0.3).collect();
    let a: Vec<f32> = (0..k).map(|_| rand() * 0.5).collect();

    // Host segments exactly as the resident blob carries them.
    let (qw, sc, zr) = grim_quant::quant_ostquant_w4_group128(&w, n, k).expect("host encode");
    let blob = pack_ostquant_blob(&qw, &sc, &zr);

    let w_dev = dev
        .from_cpu_bytes(&blob, &Shape::new(vec![n, k]), w4a4_dtype(128))
        .expect("w4a4 blob upload");
    let a_dev = dev
        .from_cpu(&a, &Shape::new(vec![1, k]), DType::F32)
        .expect("a upload");
    let out_dev =
        CoreTensorOps::zeros(&dev, &Shape::new(vec![1, n]), DType::F32).expect("out alloc");
    // The W4A4 arm never consumes act_q81; a correctly sized Q8_1 scratch is
    // handed in so the call shape matches the decode contract.
    let q81_dev =
        CoreTensorOps::zeros(&dev, &Shape::new(vec![(k / 32) * 36]), DType::U8).expect("q81 alloc");

    let w_s = grim_backend_rocm::as_rocm(w_dev.as_ref()).expect("w rocm");
    let out_s = grim_backend_rocm::as_rocm(out_dev.as_ref()).expect("out rocm");
    let q81_s = grim_backend_rocm::as_rocm(q81_dev.as_ref()).expect("q81 rocm");

    dev.linear_decode_into(a_dev.as_ref(), w_s, out_s, q81_s)
        .expect("linear_decode_into W4A4OstQuant");
    dev.synchronize();

    let got = out_dev.to_cpu_vec_f32().expect("out d2h");

    // Oracle: same activation quantization the kernel sees, weights decoded by
    // grim_quant's reference WhiteCrow reader.
    let w_lane =
        grim_quant::dequant_ostquant_w4a4(&qw, &sc, &zr, &[n, k], 128).expect("host lane dequant");
    let want = matvec(&host_aq(&a, k), &w_lane, k, n);
    let diff = max_diff(&want, &got);
    let amax = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    eprintln!("[w4a4-decode-parity] n={n} k={k} amax={amax:.4} max_diff={diff:.3e}");
    assert!(
        diff < 1e-4 * amax.max(1.0),
        "W4A4 decode GEMV disagrees with dequant_ostquant_w4a4 oracle: \
         max_diff={diff:.3e} (amax={amax:.4})"
    );
}

#[test]
fn w4a4_ostquant_decode_into_rejects_non_128_group_size() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };

    // The v5 kernel hardcodes K/128 activation groups; a 64-group blob would
    // silently pair the wrong scale/zero with each code group.
    let (n, k) = (16usize, 256usize);
    let w: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
    let a: Vec<f32> = (0..k).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let (qw, sc, zr) = grim_quant::quant_ostquant_w4_group128(&w, n, k).expect("host encode");
    let blob = pack_ostquant_blob(&qw, &sc, &zr);

    let w_dev = dev
        .from_cpu_bytes(&blob, &Shape::new(vec![n, k]), w4a4_dtype(64))
        .expect("w4a4 blob upload");
    let a_dev = dev
        .from_cpu(&a, &Shape::new(vec![1, k]), DType::F32)
        .expect("a upload");
    let out_dev =
        CoreTensorOps::zeros(&dev, &Shape::new(vec![1, n]), DType::F32).expect("out alloc");
    let q81_dev =
        CoreTensorOps::zeros(&dev, &Shape::new(vec![(k / 32) * 36]), DType::U8).expect("q81 alloc");

    let w_s = grim_backend_rocm::as_rocm(w_dev.as_ref()).expect("w rocm");
    let out_s = grim_backend_rocm::as_rocm(out_dev.as_ref()).expect("out rocm");
    let q81_s = grim_backend_rocm::as_rocm(q81_dev.as_ref()).expect("q81 rocm");

    let err = dev
        .linear_decode_into(a_dev.as_ref(), w_s, out_s, q81_s)
        .err()
        .expect("group_size 64 must be rejected");
    let msg = err.to_string();
    eprintln!("[w4a4-decode-parity] group64 rejected: {msg}");
    assert!(
        msg.contains("group_size 128"),
        "rejection must name the 128-group requirement, got: {msg}"
    );
}
