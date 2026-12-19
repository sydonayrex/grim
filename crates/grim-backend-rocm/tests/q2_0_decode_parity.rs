//! Q2_0 decode-arm contract gate.
//!
//! `linear_decode_into` must serve `KQuant(Q2_0)` through the wave32
//! `grim_dot4_q2_0_q80_gemv` kernel (the same one eager's `quantized_matmul`
//! uses) and must NEVER write Q8_0 blocks (34 B / 32 weights) into the shared
//! `act_q81` scratch, which is the Q8_1 buffer (36 B / 32) that sibling
//! consumers trust whenever `q81_ready` is set.
//!
//! The same clobber shipped in the PQ2_0 arm; both are pinned here against
//! their `dequant_*` CPU oracles with a deliberately wrong Q8_1 payload.
//!
//! RUN ON THIS SYSTEM:
//! `GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm --test q2_0_decode_parity`

use grim_backend_rocm::{CoreTensorOps, MemoryOps, RocmDevice};
use grim_tensor::Shape;
use grim_tensor::dtype::{ArithType, BlockDtype, DType, KQuantScheme, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

/// Host replica of `grim_quant_q8_0` (kernels/quant_standalone.rs): per
/// Host replica of `float_to_fp16_device` (kernels/quant_standalone.rs):
/// mantissa TRUNCATED to 10 bits, no round-to-nearest.
fn f16_trunc(v: f32) -> f32 {
    if v == 0.0 {
        return 0.0;
    }
    let u = v.to_bits();
    let sign = (u >> 31) & 1;
    let exp = ((u >> 23) & 0xFF) as i32 - 127;
    let mant = u & 0x7F_FFFF;
    if exp > 15 {
        return half::f16::from_bits(((sign << 15) | (31 << 10)) as u16).to_f32();
    }
    if exp < -14 {
        return half::f16::from_bits((sign << 15) as u16).to_f32();
    }
    let h = ((sign << 15) | (((exp + 15) as u32) << 10) | (mant >> 13)) as u16;
    half::f16::from_bits(h).to_f32()
}

/// 32-block `d = amax / 127`, `q = round(v / d)` clamped to [-128, 127], and
/// the scale stored as f16 (which is what the kernel dequantizes with).
fn host_q8_0(a: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; a.len()];
    for (blk, chunk) in a.chunks(32).enumerate() {
        let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let d16 = f16_trunc(d);
        for (i, &v) in chunk.iter().enumerate() {
            let q = (v * id).round().clamp(-128.0, 127.0);
            out[blk * 32 + i] = q * d16;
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

fn assert_close(want: &[f32], got: &[f32], what: &str) {
    assert_eq!(want.len(), got.len(), "{what}: length mismatch");
    let amax = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let bound = 1e-4 * amax.max(1.0);
    let mut worst = (0usize, 0.0f32);
    for (i, (w, g)) in want.iter().zip(got.iter()).enumerate() {
        let d = (w - g).abs();
        assert!(
            d.is_finite(),
            "{what}: non-finite at {i} (want={w} got={g})"
        );
        if d > worst.1 {
            worst = (i, d);
        }
    }
    eprintln!(
        "[{what}] amax={amax:.4} worst_diff={:.3e} at {}",
        worst.1, worst.0
    );
    assert!(
        worst.1 <= bound,
        "{what}: worst diff {:.3e} at {} exceeds {:.3e}",
        worst.1,
        worst.0,
        bound
    );
}

/// A Q8_1 payload that is deliberately WRONG for the activation under test:
/// if any arm reuses `act_q81` while `q81_ready` is true, the output is
/// garbage instead of the oracle.
fn wrong_q81_payload(m: usize, k: usize) -> Vec<u8> {
    let blocks = m * (k / 32);
    let mut v = Vec::with_capacity(blocks * 36);
    let d = half::f16::from_f32(1234.5).to_bits();
    let s = half::f16::from_f32(-77.0).to_bits();
    for b in 0..blocks {
        v.extend_from_slice(&d.to_le_bytes());
        v.extend_from_slice(&s.to_le_bytes());
        for i in 0..32 {
            v.push(((b * 31 + i * 7) % 255) as u8);
        }
    }
    v
}

fn upload_q81<'a>(
    dev: &RocmDevice,
    bytes: &[u8],
    keep: &'a mut Option<Box<dyn grim_tensor::backend::BackendStorage>>,
) -> &'a grim_backend_rocm::RocmStorage {
    *keep = Some(
        dev.from_cpu_bytes(bytes, &Shape::new(vec![bytes.len()]), DType::U8)
            .expect("q81 upload"),
    );
    grim_backend_rocm::as_rocm(keep.as_ref().expect("just stored").as_ref()).expect("q81 rocm")
}

fn run_decode(
    dev: &RocmDevice,
    a: &grim_backend_rocm::RocmStorage,
    w: &grim_backend_rocm::RocmStorage,
    out: &grim_backend_rocm::RocmStorage,
    q81: &grim_backend_rocm::RocmStorage,
    q81_ready: bool,
) {
    dev.linear_decode_into_prequant(a, w, out, q81, q81_ready, false)
        .expect("linear_decode_into_prequant");
    dev.synchronize();
}

#[test]
fn q2_0_decode_into_matches_dequant_oracle_and_ignores_stale_q81() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };

    let (n, k) = (32usize, 512usize); // k = 8 Q2_0 blocks = 16 Q8_0 blocks
    let mut seed = 0x0BAD_F00Du64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let w: Vec<f32> = (0..n * k).map(|_| rand() * 3.0 + 0.7).collect();
    let a: Vec<f32> = (0..k).map(|_| rand() * 0.5).collect();

    let mut packed = vec![0u8; (n * k / 64) * 18];
    grim_quant::quantize_q2_0_block(&w, &mut packed).expect("Q2_0 packing");

    let w_dev = dev
        .from_cpu_bytes(
            &packed,
            &Shape::new(vec![n, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(KQuantScheme::Q2_0),
            },
        )
        .expect("q2_0 weight upload");
    let a_dev = dev
        .from_cpu(&a, &Shape::new(vec![1, k]), DType::F32)
        .expect("a upload");
    let out_dev =
        CoreTensorOps::zeros(&dev, &Shape::new(vec![1, n]), DType::F32).expect("out alloc");

    let w_s = grim_backend_rocm::as_rocm(w_dev.as_ref()).expect("w rocm");
    let a_s = grim_backend_rocm::as_rocm(a_dev.as_ref()).expect("a rocm");
    let out_s = grim_backend_rocm::as_rocm(out_dev.as_ref()).expect("out rocm");

    // Oracle: dequant_q2_0 weights against the SAME q8_0 activation the
    // kernel quantizes internally.
    let w_deq = grim_quant::dequant_q2_0(&packed, n * k).expect("host Q2_0 dequant");
    let want = matvec(&host_q8_0(&a), &w_deq, k, n);

    // 1. Cold q81 scratch.
    let q81_zero =
        CoreTensorOps::zeros(&dev, &Shape::new(vec![(k / 32) * 36]), DType::U8).expect("q81 alloc");
    let q81_zero_s = grim_backend_rocm::as_rocm(q81_zero.as_ref()).expect("q81 rocm");
    run_decode(&dev, a_s, w_s, out_s, q81_zero_s, false);
    let got = out_dev.to_cpu_vec_f32().expect("out d2h");
    assert_close(&want, &got, "q2_0 cold q81");

    // 2. q81_ready = true with a deliberately WRONG Q8_1 payload: the arm must
    //    not read it (dedicated Q8_0 scratch) and must not overwrite it.
    let wrong = wrong_q81_payload(1, k);
    let mut q81_keep = None;
    let q81_wrong_s = upload_q81(&dev, &wrong, &mut q81_keep);
    let out_dev2 =
        CoreTensorOps::zeros(&dev, &Shape::new(vec![1, n]), DType::F32).expect("out2 alloc");
    let out2_s = grim_backend_rocm::as_rocm(out_dev2.as_ref()).expect("out2 rocm");
    run_decode(&dev, a_s, w_s, out2_s, q81_wrong_s, true);
    let got2 = out_dev2.to_cpu_vec_f32().expect("out2 d2h");
    assert_close(&want, &got2, "q2_0 stale-q81");
    let after = q81_wrong_s.copy_to_host().expect("q81 d2h");
    assert_eq!(
        after, wrong,
        "Q2_0 decode must not write into the shared Q8_1 act_q81 scratch"
    );
}

#[test]
fn pq2_0_decode_into_matches_dequant_oracle_and_preserves_q81() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };

    let (n, k) = (32usize, 512usize); // 4 PQ2_0 blocks per row
    let mut seed = 0x1234_5678u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let a: Vec<f32> = (0..k).map(|_| rand() * 0.5).collect();

    // [f16 delta][32 bytes of 2-bit codes] per 128-weight block.
    let mut packed = Vec::with_capacity(n * (k / 128) * 34);
    for _ in 0..n {
        for _ in 0..k / 128 {
            let delta = half::f16::from_f32(0.25);
            packed.extend_from_slice(&delta.to_bits().to_le_bytes());
            for _ in 0..32 {
                let mut byte = 0u8;
                for i in 0..4 {
                    let r = rand();
                    let code: u8 = if r < -0.3 {
                        0
                    } else if r < 0.2 {
                        1
                    } else if r < 0.7 {
                        2
                    } else {
                        3
                    };
                    byte |= (code & 3) << (i * 2);
                }
                packed.push(byte);
            }
        }
    }

    let w_dev = dev
        .from_cpu_bytes(
            &packed,
            &Shape::new(vec![n, k]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Block(BlockDtype::Pq2_0),
            },
        )
        .expect("pq2_0 weight upload");
    let a_dev = dev
        .from_cpu(&a, &Shape::new(vec![1, k]), DType::F32)
        .expect("a upload");
    let out_dev =
        CoreTensorOps::zeros(&dev, &Shape::new(vec![1, n]), DType::F32).expect("out alloc");

    let w_s = grim_backend_rocm::as_rocm(w_dev.as_ref()).expect("w rocm");
    let a_s = grim_backend_rocm::as_rocm(a_dev.as_ref()).expect("a rocm");
    let out_s = grim_backend_rocm::as_rocm(out_dev.as_ref()).expect("out rocm");

    let w_deq = grim_quant::dequant_pq2_0(&packed, n * k).expect("host PQ2_0 dequant");
    let want = matvec(&host_q8_0(&a), &w_deq, k, n);

    let wrong = wrong_q81_payload(1, k);
    let mut q81_keep = None;
    let q81_wrong_s = upload_q81(&dev, &wrong, &mut q81_keep);
    run_decode(&dev, a_s, w_s, out_s, q81_wrong_s, true);
    let got = out_dev.to_cpu_vec_f32().expect("out d2h");
    assert_close(&want, &got, "pq2_0 stale-q81");
    let after = q81_wrong_s.copy_to_host().expect("q81 d2h");
    assert_eq!(
        after, wrong,
        "PQ2_0 decode must not write into the shared Q8_1 act_q81 scratch"
    );
}
