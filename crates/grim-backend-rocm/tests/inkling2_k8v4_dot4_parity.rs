//! Parity + A/B for the packed-int8 (dot4) Inkling2 K8V4 split-K decode kernel
//! (`grim_qkv_attention_inkling2_splitk_k8v4_dot4`, gated by
//! `GRIM_INKLING2_K8V4_DOT4=1`) against the scalar f32 arm.
//!
//! The dot4 arm quantizes Q to int8 per 32-block, so it is NOT bitwise-equal to
//! the f32 arm: the gate is a near-tie tolerance (rel-L2 eps declared below),
//! provisional pending owner ratification. The test also asserts the two arms
//! DIFFER (a vacuous green would mean the dot4 path was never taken).
//!
//! RUN: GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --release \
//!      --test inkling2_k8v4_dot4_parity -- --ignored --nocapture --test-threads=1
use grim_backend_rocm::device::roc_device::RocmDevice;
use grim_tensor::dtype::{ArithType, DType, Storage};
use grim_tensor::{CoreTensorOps, MemoryOps, Shape};

type TestResult<R = ()> = Result<R, Box<dyn std::error::Error + Send + Sync>>;

/// Near-tie tolerance (provisional, pending owner ratification): the dot4 arm
/// rounds Q to int8, so ~1/254 per-element relative error is expected.
const REL_L2_EPS: f64 = 3.0e-2;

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

struct Lcg(u64);
impl Lcg {
    fn f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.0 >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
    fn u8(&mut self) -> u8 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 33) as u8
    }
    fn u16(&mut self) -> u16 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 33) as u16
    }
}

/// A finite f16 bit pattern with the biased exponent in `[exp_lo, exp_hi]`, so
/// the block scales/offsets vary like real Q8_1/Q4_1 headers instead of being
/// all-ones (with unit scales the dot arm's scale mapping is never exercised).
fn f16_bits(rng: &mut Lcg, exp_lo: u16, exp_hi: u16, signed: bool) -> u16 {
    let exp = exp_lo + (rng.u16() % (exp_hi - exp_lo + 1));
    let man = rng.u16() & 0x3FF;
    let sign = if signed && (rng.u16() & 1) == 1 {
        0x8000
    } else {
        0
    };
    sign | (exp << 10) | man
}

/// Build a K8V4 K arena (Q8_1 blocks: [f16 d][f16 0][32 int8]) and a Q4_1 V
/// arena ([f16 d][f16 m][16 packed nibbles]) with finite scales.
fn build_arenas(rows: usize, nkv: usize, hd: usize, rng: &mut Lcg) -> (Vec<u8>, Vec<u8>) {
    let nblk = hd / 32;
    let k_row = nkv * nblk * 36;
    let v_row = nkv * nblk * 20;
    let mut k_bytes = vec![0u8; rows * k_row];
    let mut v_bytes = vec![0u8; rows * v_row];
    for r in 0..rows {
        for kh in 0..nkv {
            for blk in 0..nblk {
                let kb = r * k_row + kh * nblk * 36 + blk * 36;
                // Q8_1 header: a varying positive f16 scale, zero offset.
                // Exponents 5..11 => d ~ 2^-10 .. 2^-4, the real range.
                let kd = f16_bits(rng, 5, 11, false).to_le_bytes();
                k_bytes[kb..kb + 2].copy_from_slice(&kd);
                k_bytes[kb + 2..kb + 4].fill(0);
                for e in 0..32 {
                    k_bytes[kb + 4 + e] = rng.u8();
                }
                let vb = r * v_row + kh * nblk * 20 + blk * 20;
                // Q4_1 header: varying positive f16 scale and a signed f16
                // min (exponents 10..14 => |m| ~ 2^-5 .. 2^-1).
                let vd = f16_bits(rng, 5, 11, false).to_le_bytes();
                let vm = f16_bits(rng, 10, 14, true).to_le_bytes();
                v_bytes[vb..vb + 2].copy_from_slice(&vd);
                v_bytes[vb + 2..vb + 4].copy_from_slice(&vm);
                for e in 0..16 {
                    v_bytes[vb + 4 + e] = rng.u8();
                }
            }
        }
    }
    (k_bytes, v_bytes)
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        num += ((x - y) as f64) * ((x - y) as f64);
        den += (*y as f64) * (*y as f64);
    }
    if den == 0.0 { 0.0 } else { (num / den).sqrt() }
}

#[test]
#[ignore = "needs a ROCm device; run with GRIM_GPU_TEST=1"]
fn inkling2_k8v4_dot4_arm_matches_scalar_within_eps() -> TestResult {
    let dev = match gpu_device() {
        Some(d) => d,
        None => return Ok(()),
    };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    let (nh, nkv, hd) = (16_usize, 4_usize, 128_usize);
    let kv = 512_usize;
    let seq = 4_usize;
    let cache_offset = (kv - seq) as u32;

    let mut rng = Lcg(0xD07_4);
    let (k_bytes, v_bytes) = build_arenas(kv, nkv, hd, &mut rng);
    let k = MemoryOps::from_cpu_bytes(&dev, &k_bytes, &Shape::new(vec![k_bytes.len()]), u8ty())?;
    let v = MemoryOps::from_cpu_bytes(&dev, &v_bytes, &Shape::new(vec![v_bytes.len()]), u8ty())?;
    let q_host: Vec<f32> = (0..seq * nh * hd).map(|_| rng.f32()).collect();
    let q = CoreTensorOps::from_cpu(&dev, &q_host, &Shape::new(vec![seq, nh, hd]), f32ty())?;
    let out_shape = Shape::new(vec![seq, nh, hd]);

    unsafe { std::env::set_var("GRIM_INKLING2_K8V4_DOT4", "0") };
    let (out_scalar, _) = dev.qkv_attention_inkling2_k8v4(
        q.as_ref(),
        k.as_ref(),
        v.as_ref(),
        None,
        None,
        None,
        nkv,
        kv,
        cache_offset,
        0,
        0,
        &out_shape,
    )?;
    unsafe { std::env::set_var("GRIM_INKLING2_K8V4_DOT4", "1") };
    let (out_dot4, _) = dev.qkv_attention_inkling2_k8v4(
        q.as_ref(),
        k.as_ref(),
        v.as_ref(),
        None,
        None,
        None,
        nkv,
        kv,
        cache_offset,
        0,
        0,
        &out_shape,
    )?;
    unsafe { std::env::remove_var("GRIM_INKLING2_K8V4_DOT4") };

    let a = out_scalar.to_cpu_vec_f32()?;
    let b = out_dot4.to_cpu_vec_f32()?;
    assert_eq!(a.len(), b.len());
    assert!(
        a.iter().all(|x| x.is_finite()),
        "scalar arm produced non-finite output"
    );
    assert!(
        b.iter().all(|x| x.is_finite()),
        "dot4 arm produced non-finite output"
    );

    let max_abs = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let eps = rel_l2(&b, &a);
    eprintln!("[dot4] rel_L2={eps:.6e} max_abs={max_abs:.6e} eps={REL_L2_EPS}");

    // Non-vacuous: the arms must actually differ (dot4 quantizes Q).
    assert!(
        max_abs > 0.0,
        "arms are identical - the dot4 path was not taken (vacuous green)"
    );
    // Near-tie gate.
    assert!(
        eps <= REL_L2_EPS,
        "dot4 vs scalar rel_L2 {eps:.6e} exceeds eps {REL_L2_EPS}"
    );
    Ok(())
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[allow(clippy::too_many_arguments)]
fn time_arm(
    dev: &RocmDevice,
    q: &dyn grim_tensor::BackendStorage,
    k: &dyn grim_tensor::BackendStorage,
    v: &dyn grim_tensor::BackendStorage,
    nkv: usize,
    kv: usize,
    cache_offset: u32,
    out_shape: &Shape,
    flag: &str,
    iters: usize,
) -> f64 {
    unsafe { std::env::set_var("GRIM_INKLING2_K8V4_DOT4", flag) };
    for _ in 0..5 {
        let _ = dev.qkv_attention_inkling2_k8v4(
            q,
            k,
            v,
            None,
            None,
            None,
            nkv,
            kv,
            cache_offset,
            0,
            0,
            out_shape,
        );
    }
    dev.synchronize();
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = std::time::Instant::now();
        let _ = dev.qkv_attention_inkling2_k8v4(
            q,
            k,
            v,
            None,
            None,
            None,
            nkv,
            kv,
            cache_offset,
            0,
            0,
            out_shape,
        );
        dev.synchronize();
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    median(samples)
}

/// Paired A/B: scalar vs dot4 at a long-context decode shape. Same-session
/// ratio only; arms are interleaved across rounds so drift hits both equally.
#[test]
#[ignore = "needs a ROCm device; run with GRIM_GPU_TEST=1"]
fn inkling2_k8v4_dot4_ab() -> TestResult {
    let dev = match gpu_device() {
        Some(d) => d,
        None => return Ok(()),
    };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    let (nh, nkv, hd) = (16_usize, 4_usize, 128_usize);
    let kv = 8192_usize;
    let seq = 4_usize;
    let cache_offset = (kv - seq) as u32;

    let mut rng = Lcg(0xD07_8);
    let (k_bytes, v_bytes) = build_arenas(kv, nkv, hd, &mut rng);
    let k = MemoryOps::from_cpu_bytes(&dev, &k_bytes, &Shape::new(vec![k_bytes.len()]), u8ty())?;
    let v = MemoryOps::from_cpu_bytes(&dev, &v_bytes, &Shape::new(vec![v_bytes.len()]), u8ty())?;
    let q_host: Vec<f32> = (0..seq * nh * hd).map(|_| rng.f32()).collect();
    let q = CoreTensorOps::from_cpu(&dev, &q_host, &Shape::new(vec![seq, nh, hd]), f32ty())?;
    let out_shape = Shape::new(vec![seq, nh, hd]);

    let mut scalar = Vec::new();
    let mut dot4 = Vec::new();
    for _ in 0..3 {
        scalar.push(time_arm(
            &dev,
            q.as_ref(),
            k.as_ref(),
            v.as_ref(),
            nkv,
            kv,
            cache_offset,
            &out_shape,
            "0",
            20,
        ));
        dot4.push(time_arm(
            &dev,
            q.as_ref(),
            k.as_ref(),
            v.as_ref(),
            nkv,
            kv,
            cache_offset,
            &out_shape,
            "1",
            20,
        ));
    }
    unsafe { std::env::remove_var("GRIM_INKLING2_K8V4_DOT4") };
    let ts = median(scalar);
    let td = median(dot4);
    eprintln!(
        "[dot4-ab] kv={kv} scalar={ts:.4} ms  dot4={td:.4} ms  speedup={:.3}x",
        ts / td
    );
    Ok(())
}
