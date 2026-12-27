//! Golden oracle for the f16 mirror fused into the Q8_1 activation quantizer.
//!
//! The mirror is the activation written back as f16 from the value the
//! quantizer already holds in registers. It must equal a plain f32->f16 cast
//! of the same input, elementwise.
//!
//! The q8_1 payload (32 int8 codes plus the f16 scale/sum header) must be
//! BITWISE unchanged by the fusion. The GPU test checks that two ways:
//!   1. against the host reference below, which is the kernel algorithm
//!      transcribed (sequential max, sequential sum, same rounding order);
//!   2. against [`Q81_BASELINE_HASH`], recorded from the PRE-change kernel.
//! A change that "looks equivalent" but moves one code or one scale bit fails
//! both.
//!
//! Device-free: the host reference runs on every `cargo test`.
//! Device-gated: the GPU tests are `#[ignore]`d and need `GRIM_GPU_TEST=1`
//! plus a ROCm device (`-- --ignored`).

#![cfg(target_os = "linux")]

use grim_backend_rocm::RocmStorage;
use grim_backend_rocm::device::roc_device::RocmDevice;
use grim_tensor::backend::BackendStorage;
use grim_tensor::dtype::{ArithType, DType, Storage};
use grim_tensor::{CoreTensorOps, Shape};

const M: usize = 2;
const K: usize = 256;
const BLOCK: usize = 32;
const Q81_BYTES: usize = 36;
const N_BLOCKS: usize = K / BLOCK;

/// FNV-1a 64-bit over the raw q8_1 bytes. No extra dependency, and any single
/// bit flip changes the digest.
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Deterministic fixture with the edge blocks the quantizer special-cases:
/// an all-zero block (scale 0, every code 0), a block whose amax is below the
/// 1e-9 guard (also scale 0), a block of large alternating values (codes at
/// the clamp), and ordinary signed values everywhere else.
fn fixture() -> Vec<f32> {
    let mut x = vec![0.0f32; M * K];
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((i as f32) * 0.37).sin() * 13.5 + (((i % 7) as f32) - 3.0) * 0.25;
    }
    // Row 0 block 0: all zeros -> amax 0 -> scale 0, codes 0.
    for v in &mut x[0..BLOCK] {
        *v = 0.0;
    }
    // Row 1 block 0: amax under the 1e-9 guard -> scale 0, codes 0.
    for v in &mut x[K..K + BLOCK] {
        *v = 1e-12;
    }
    // Row 1 block 1: large alternating values -> codes at +/-127.
    for (j, v) in x[K + BLOCK..K + 2 * BLOCK].iter_mut().enumerate() {
        *v = if j % 2 == 0 { 300.0 } else { -300.0 };
    }
    // A few exact zeros sprinkled in an otherwise ordinary block so a code of
    // 0 is exercised outside the all-zero block.
    x[3 * BLOCK + 5] = 0.0;
    x[3 * BLOCK + 17] = -0.0;
    x
}

/// Host transcription of `grim_quantize_q8_1`: per 32-element block,
/// `d = amax / 127` (0 when amax <= 1e-9), `q = round(x / d)` clamped to
/// [-127, 127], a SEQUENTIAL f32 sum of the clamped codes, then the f16
/// scale/sum header written little-endian before the 32 int8 codes.
fn host_q8_1(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(M * N_BLOCKS * Q81_BYTES);
    for row in 0..M {
        for blk in 0..N_BLOCKS {
            let s = &x[row * K + blk * BLOCK..row * K + (blk + 1) * BLOCK];
            let amax = s.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let d = if amax > 1e-9 { amax / 127.0 } else { 0.0 };
            let mut codes = [0i8; BLOCK];
            let mut fsum = 0.0f32;
            for (i, &v) in s.iter().enumerate() {
                let mut q = if d > 0.0 { (v / d).round() } else { 0.0 };
                if q > 127.0 {
                    q = 127.0;
                }
                if q < -127.0 {
                    q = -127.0;
                }
                codes[i] = q as i8;
                fsum += q;
            }
            let d_finite = if d > 65504.0 { 65504.0 } else { d };
            let s_val = fsum * d;
            let s_finite = if s_val > 65504.0 {
                65504.0
            } else if s_val < -65504.0 {
                -65504.0
            } else {
                s_val
            };
            out.extend_from_slice(&half::f16::from_f32(d_finite).to_bits().to_le_bytes());
            out.extend_from_slice(&half::f16::from_f32(s_finite).to_bits().to_le_bytes());
            out.extend(codes.iter().map(|&c| c as u8));
        }
    }
    out
}

#[test]
fn host_reference_round_trips_the_blocks() {
    let x = fixture();
    let q = host_q8_1(&x);
    assert_eq!(q.len(), M * N_BLOCKS * Q81_BYTES);

    // The all-zero block stores scale 0 and 32 zero codes.
    assert_eq!(&q[0..2], &0u16.to_le_bytes());
    assert!(q[4..36].iter().all(|&c| c == 0));
    // The sub-guard block is also scale 0.
    let sub = N_BLOCKS * Q81_BYTES;
    assert_eq!(&q[sub..sub + 2], &0u16.to_le_bytes());

    // A block with a non-zero scale must have at least one non-zero code.
    let ordinary = 3 * Q81_BYTES;
    assert_ne!(&q[ordinary..ordinary + 2], &0u16.to_le_bytes());
    assert!(
        q[ordinary + 4..ordinary + Q81_BYTES]
            .iter()
            .any(|&c| c != 0)
    );

    // Every code is inside the int8 range the dot4 consumers assume.
    for chunk in q.chunks_exact(Q81_BYTES) {
        for &c in &chunk[4..] {
            assert!((c as i8) >= -127);
        }
    }
}

#[test]
fn host_f16_mirror_is_a_plain_cast() {
    let x = fixture();
    for &v in &x {
        let mirror = half::f16::from_f32(v);
        assert_eq!(mirror.to_f32(), f32::from(mirror));
        if v.is_finite() && v.abs() < 65504.0 {
            // The mirror is the value itself, not the q8 round trip.
            assert!((mirror.to_f32() - v).abs() <= v.abs() * 2f32.powi(-10) + 2f32.powi(-24));
        }
    }
    // The fixture really does contain values whose f16 cast is lossy, so the
    // mirror test above is not vacuous.
    assert!(x.iter().any(|&v| half::f16::from_f32(v).to_f32() != v));
}

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn upload_f32(dev: &RocmDevice, data: &[f32], shape: &[usize]) -> Box<dyn BackendStorage> {
    CoreTensorOps::from_cpu(dev, data, &Shape::from_slice(shape), DType::F32).expect("upload f32")
}

fn zero_bytes(dev: &RocmDevice, n: usize, arith: ArithType) -> Box<dyn BackendStorage> {
    dev.zeros(
        &Shape::new(vec![n]),
        DType {
            arith,
            storage: Storage::Native,
        },
    )
    .expect("alloc")
}

fn rocm(t: &dyn BackendStorage) -> &RocmStorage {
    t.as_any()
        .downcast_ref::<RocmStorage>()
        .expect("RocmStorage")
}

/// Recorded from the PRE-change `grim_quantize_q8_1` on the fixture above.
/// Any change to the q8_1 codes, the scale or the sum bits moves this hash.
const Q81_BASELINE_HASH: u64 = 0x5aec_b329_9206_c8e1;

#[test]
#[ignore = "GPU-tier: run with --ignored and GRIM_GPU_TEST=1"]
fn gpu_q81_matches_host_and_recorded_baseline() {
    let dev = match gpu_device() {
        Some(d) => d,
        None => {
            eprintln!("[SKIP] set GRIM_GPU_TEST=1 and provide a ROCm device");
            return;
        }
    };
    let x = fixture();
    let a = upload_f32(&dev, &x, &[M, K]);
    let q81 = zero_bytes(&dev, M * N_BLOCKS * Q81_BYTES, ArithType::U8);
    dev.launch_quantize_q8_1(rocm(a.as_ref()), rocm(q81.as_ref()), M, K)
        .expect("quantize_q8_1");
    dev.synchronize();
    let got = rocm(q81.as_ref()).copy_to_host().expect("read q8_1");
    let host = host_q8_1(&x);

    let got_hash = fnv1a64(&got);
    eprintln!("[q8mir] gpu q8_1 hash = {got_hash:#018x}");
    assert_eq!(
        got, host,
        "GPU q8_1 payload must equal the host reference bitwise"
    );
    assert_eq!(
        got_hash, Q81_BASELINE_HASH,
        "GPU q8_1 payload moved from the recorded pre-change baseline"
    );
}

/// One launch each of the 4-argument entry, the f16 entry with a null mirror,
/// and the f16 entry with a real mirror, all on the same activation.
struct QuantRun {
    baseline: Vec<u8>,
    null_mirror: Vec<u8>,
    with_mirror: Vec<u8>,
    mirror_f32: Vec<f32>,
}

fn run_quantizer(dev: &RocmDevice, x: &[f32]) -> QuantRun {
    let a = upload_f32(dev, x, &[M, K]);
    let q_base = zero_bytes(dev, M * N_BLOCKS * Q81_BYTES, ArithType::U8);
    let q_null = zero_bytes(dev, M * N_BLOCKS * Q81_BYTES, ArithType::U8);
    let q_mir = zero_bytes(dev, M * N_BLOCKS * Q81_BYTES, ArithType::U8);
    let mirror = zero_bytes(dev, M * K, ArithType::F16);

    dev.launch_quantize_q8_1(rocm(a.as_ref()), rocm(q_base.as_ref()), M, K)
        .expect("4-arg quantize_q8_1");
    dev.launch_quantize_q8_1_f16(rocm(a.as_ref()), rocm(q_null.as_ref()), None, M, K)
        .expect("null mirror");
    dev.launch_quantize_q8_1_f16(
        rocm(a.as_ref()),
        rocm(q_mir.as_ref()),
        Some(rocm(mirror.as_ref())),
        M,
        K,
    )
    .expect("f16 mirror");
    dev.synchronize();

    QuantRun {
        baseline: rocm(q_base.as_ref()).copy_to_host().expect("read baseline"),
        null_mirror: rocm(q_null.as_ref()).copy_to_host().expect("read null"),
        with_mirror: rocm(q_mir.as_ref()).copy_to_host().expect("read mirror"),
        mirror_f32: mirror.to_cpu_vec_f32().expect("read f16 mirror"),
    }
}

fn want_mirror(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect()
}

#[test]
#[ignore = "GPU-tier: run with --ignored and GRIM_GPU_TEST=1"]
fn gpu_mirror_matches_host_and_q81_is_unchanged() {
    let dev = match gpu_device() {
        Some(d) => d,
        None => {
            eprintln!("[SKIP] set GRIM_GPU_TEST=1 and provide a ROCm device");
            return;
        }
    };
    let x = fixture();
    let run = run_quantizer(&dev, &x);
    assert_eq!(
        run.with_mirror, run.baseline,
        "a non-null mirror moved the q8_1 codes/scale/sum: the epilogue must not touch them"
    );
    assert_eq!(
        fnv1a64(&run.with_mirror),
        Q81_BASELINE_HASH,
        "mirror launch q8_1 payload moved from the recorded pre-change baseline"
    );
    assert_eq!(
        run.mirror_f32,
        want_mirror(&x),
        "f16 mirror must be a plain f32->f16 cast of the activation"
    );
}

#[test]
#[ignore = "GPU-tier: run with --ignored and GRIM_GPU_TEST=1"]
fn null_dst_is_a_no_op() {
    let dev = match gpu_device() {
        Some(d) => d,
        None => {
            eprintln!("[SKIP] set GRIM_GPU_TEST=1 and provide a ROCm device");
            return;
        }
    };
    let run = run_quantizer(&dev, &fixture());
    assert_eq!(
        run.null_mirror, run.baseline,
        "dst_f16 = null must be byte-identical to the 4-argument entry"
    );
    assert_eq!(fnv1a64(&run.null_mirror), Q81_BASELINE_HASH);
}

/// M-Q8MIR-01: storing the q8 code instead of the f16 value makes this fail.
/// Proven by the sed mutation in the task record; the assertion is the same
/// one `gpu_mirror_matches_host_and_q81_is_unchanged` makes on the mirror.
#[test]
#[ignore = "GPU-tier: run with --ignored and GRIM_GPU_TEST=1"]
fn mutation_q8mir_01_mirror_value_is_detected() {
    let dev = match gpu_device() {
        Some(d) => d,
        None => {
            eprintln!("[SKIP] set GRIM_GPU_TEST=1 and provide a ROCm device");
            return;
        }
    };
    let x = fixture();
    let run = run_quantizer(&dev, &x);
    let want = want_mirror(&x);
    assert_eq!(run.mirror_f32.len(), want.len());
    for (i, (got, w)) in run.mirror_f32.iter().zip(&want).enumerate() {
        assert_eq!(got, w, "mirror[{i}] is not the f16 cast of the activation");
    }
}
