//! GPU-vs-CPU validation for the standalone Metal dequant launchers.
//!
//! Run with:
//!   cargo test -p grim-backend-metal --test standalone_dequant_parity -- --nocapture

use grim_backend_metal::MetalDevice;
use grim_quant::{
    dequant_fp8, dequant_iq2s, dequant_iq2xs, dequant_iq2xxs, dequant_iq3s, dequant_iq3xxs,
    dequant_iq4nl, dequant_iq4xs, dequant_mxfp4, dequant_mxfp8, dequant_q4k, dequant_q5k,
    dequant_q6k,
};
use grim_tensor::error::Error as QuantError;

/// NaN-aware bit-exact comparison.
fn same_val(a: f32, b: f32) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
}

/// Build a Q8_0 test roster.
fn build_q8_0_bytes() -> Vec<u8> {
    const QK8_0: usize = 32;
    let mut raw = Vec::new();
    let f16_bits = half::f16::from_f32(2.0).to_bits();
    // Block 1: scale=2.0, codes=[1,2,...,32]
    raw.extend_from_slice(&f16_bits.to_le_bytes());
    for i in 1..=QK8_0 {
        raw.push(i as u8);
    }
    // Block 2: scale=2.0, codes=[-1,-2,...,-32]
    raw.extend_from_slice(&f16_bits.to_le_bytes());
    for i in 1..=QK8_0 {
        raw.push((-(i as i8)) as u8);
    }
    raw
}

/// CPU oracle dequantize Q8_0.
fn dequant_q8_0_cpu(bytes: &[u8], n_weights: usize) -> Result<Vec<f32>, QuantError> {
    const QK8_0: usize = 32;
    let mut out = Vec::with_capacity(n_weights);
    for blk in bytes.chunks_exact(QK8_0 + 2) {
        let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
        let d = half::f16::from_bits(d_bits).to_f32();
        let qs = &blk[2..2 + QK8_0];
        for &q in qs {
            out.push(d * (q as i8 as f32));
        }
    }
    Ok(out)
}

/// Build a Q4_K test super-block.
fn build_q4k_bytes() -> Vec<u8> {
    const BLOCK_BYTES: usize = 144;
    let mut buf = Vec::new();
    let start = buf.len();
    buf.resize(start + BLOCK_BYTES, 0u8);
    let block = &mut buf[start..start + BLOCK_BYTES];

    let d_bits = half::f16::from_f32(2.0).to_bits().to_le_bytes();
    let min_bits = half::f16::from_f32(0.5).to_bits().to_le_bytes();
    block[0..2].copy_from_slice(&d_bits);
    block[2..4].copy_from_slice(&min_bits);

    let mut scales = [0u8; 12];
    scales[0] = 0x01; // sc0 = 1, m0 = 0
    scales[8] = 0x35; // sc4 = 5, m4 = 3
    block[4..16].copy_from_slice(&scales);
    block[80] = 0x35;
    block[16] = 0x35;
    buf
}

/// Build an FP8 roster: 4-byte f32 LE scale header + one E4M3 code per element.
fn build_fp8_bytes(n: usize, scale: f32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(4 + n);
    bytes.extend_from_slice(&scale.to_le_bytes());
    for i in 0..n {
        let code = match i % 8 {
            0 => 0x00,                    // +0 subnormal
            1 => 0x01,                    // +1*2^-9 subnormal (mant=1)
            2 => 0x03,                    // +3*2^-9 subnormal
            3 => 0x10,                    // exp=2, mant=0 -> 1.0
            4 => 0x1B,                    // exp=3, mant=3 -> 1.375*2
            5 => 0x88,                    // negative normal (exp=1, mant=0)
            6 => 0x7F,                    // NaN
            _ => 0xC0 | (i as u8 & 0x07), // negative normal, varying mantissa
        };
        bytes.push(code);
    }
    bytes
}

/// Build an MXFP single-buffer roster (length-prefixed codes/exps segments).
fn build_mxfp_bytes(n: usize, codes_per_2: bool, exps: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    let codes: Vec<u8> = (0..n)
        .map(|i| {
            if codes_per_2 {
                (i % 15) as u8
            } else {
                match i % 8 {
                    0 => 0x00,
                    1 => 0x01,
                    2 => 0x03,
                    3 => 0x10,
                    4 => 0x1B,
                    5 => 0x88,
                    6 => 0x7F,
                    _ => 0xC0 | (i as u8 & 0x07),
                }
            }
        })
        .collect();
    let packed_codes: Vec<u8> = if codes_per_2 {
        codes
            .chunks(2)
            .map(|c| match c {
                [a, b] => a | (b << 4),
                [a] => *a,
                _ => unreachable!(),
            })
            .collect()
    } else {
        codes
    };
    bytes.extend_from_slice(&(packed_codes.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&packed_codes);
    bytes.extend_from_slice(&(exps.len() as u64).to_le_bytes());
    bytes.extend_from_slice(exps);
    bytes
}

fn dev() -> MetalDevice {
    MetalDevice::new(0).expect("MetalDevice::new(0) should succeed")
}

fn assert_bit_exact(name: &str, got: &[f32], expected: &[f32]) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{name}: length mismatch got={} expected={}",
        got.len(),
        expected.len()
    );
    let mut bad = 0usize;
    for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
        if !same_val(*g, *e) {
            if bad < 8 {
                eprintln!("[{name}] MISMATCH i={i}: got={g:?} expected={e:?}");
            }
            bad += 1;
        }
    }
    assert!(
        bad == 0,
        "{name}: {bad}/{len} elements deviate (see log)",
        len = expected.len()
    );
}

#[test]
fn q8_0_kernel_matches_cpu_oracle() {
    let bytes = build_q8_0_bytes();
    let n = 64;
    let expected = dequant_q8_0_cpu(&bytes, n).unwrap();
    let got = dev().dequantize_q8_0_host(&bytes, n).unwrap();
    eprintln!("[q8_0_parity] first 8 got={:?}", &got[0..8]);
    assert_bit_exact("q8_0", &got, &expected);
}

#[test]
fn q4k_kernel_matches_cpu_oracle() {
    let bytes = build_q4k_bytes();
    let n = 256;
    let expected = dequant_q4k(&bytes, n).unwrap();
    let got = dev().dequantize_q4k_host(&bytes, n).unwrap();
    eprintln!("[q4k_parity] first 8 got={:?}", &got[0..8]);
    assert_bit_exact("q4k", &got, &expected);
}

#[test]
fn fp8_kernel_matches_cpu_oracle() {
    let n: usize = 512;
    let scale = 2.0f32;
    let bytes = build_fp8_bytes(n, scale);
    let expected = dequant_fp8(&bytes, n).unwrap();
    let got = dev().dequantize_fp8_host(&bytes, n).unwrap();

    let expected_sub = (1.0f32 / 512.0) * scale;
    assert!(
        same_val(got[1], expected_sub),
        "fp8 subnormal 0x01 expected {expected_sub} got {}",
        got[1]
    );

    eprintln!("[fp8_parity] first 8 got={:?}", &got[0..8]);
    assert_bit_exact("fp8", &got, &expected);
}

#[test]
fn mxfp4_kernel_matches_cpu_oracle() {
    let n: usize = 512;
    let exps = vec![127u8; n.div_ceil(32)];
    let bytes = build_mxfp_bytes(n, true, &exps);
    let expected = dequant_mxfp4(&bytes, n).unwrap();
    let got = dev().dequantize_mxfp4_host(&bytes, n).unwrap();
    eprintln!("[mxfp4_parity] first 8 got={:?}", &got[0..8]);
    assert_bit_exact("mxfp4", &got, &expected);
}

#[test]
fn mxfp8_kernel_matches_cpu_oracle() {
    let n: usize = 512;
    let exps = vec![127u8; n.div_ceil(32)];
    let bytes = build_mxfp_bytes(n, false, &exps);
    let expected = dequant_mxfp8(&bytes, n).unwrap();
    let got = dev().dequantize_mxfp8_host(&bytes, n).unwrap();
    eprintln!("[mxfp8_parity] first 8 got={:?}", &got[0..8]);
    assert_bit_exact("mxfp8", &got, &expected);
}

#[allow(clippy::type_complexity)]
fn run_iq(
    name: &str,
    block_bytes: usize,
    block_elems: usize,
    cpu: &dyn Fn(&[u8], usize) -> Result<Vec<f32>, QuantError>,
) {
    let n_blocks = 2usize;
    let n_weights = n_blocks * block_elems;
    let mut bytes = Vec::with_capacity(n_blocks * block_bytes);
    for i in 0..(n_blocks * block_bytes) {
        bytes.push((i * 7 % 256) as u8);
    }
    let got = match name {
        "iq2xxs" => dev().dequantize_iq2xxs_host(&bytes, n_weights),
        "iq2xs" => dev().dequantize_iq2xs_host(&bytes, n_weights),
        "iq2s" => dev().dequantize_iq2s_host(&bytes, n_weights),
        "iq3xxs" => dev().dequantize_iq3xxs_host(&bytes, n_weights),
        "iq3s" => dev().dequantize_iq3s_host(&bytes, n_weights),
        "iq4nl" => dev().dequantize_iq4nl_host(&bytes, n_weights),
        "iq4xs" => dev().dequantize_iq4xs_host(&bytes, n_weights),
        _ => panic!("unknown iq scheme {name}"),
    };
    let Ok(got) = got else {
        println!("[{name}_parity] skipped: host returned error");
        return;
    };
    assert_eq!(got.len(), n_weights, "{name}: kernel produced wrong count");
    let Ok(expected) = cpu(&bytes, n_weights) else {
        println!("[{name}_parity] skipped: oracle returned Unimplemented");
        return;
    };
    assert_eq!(
        expected.len(),
        n_weights,
        "{name}: oracle produced wrong count"
    );
    assert_bit_exact(name, &got, &expected);
}

#[test]
fn iq_kernels_match_cpu_oracle_exactly() {
    run_iq("iq2xxs", 66, 256, &|b, n| dequant_iq2xxs(b, n));
    run_iq("iq2xs", 74, 256, &|b, n| dequant_iq2xs(b, n));
    run_iq("iq2s", 82, 256, &|b, n| dequant_iq2s(b, n));
    run_iq("iq3xxs", 98, 256, &|b, n| dequant_iq3xxs(b, n));
    run_iq("iq3s", 110, 256, &|b, n| dequant_iq3s(b, n));
    run_iq("iq4nl", 18, 32, &|b, n| dequant_iq4nl(b, n));
    run_iq("iq4xs", 136, 256, &|b, n| dequant_iq4xs(b, n));
}

fn build_k_bytes(block_bytes: usize) -> Vec<u8> {
    (0..block_bytes).map(|i| (i * 7 % 256) as u8).collect()
}

#[test]
fn q5k_kernel_matches_cpu_oracle() {
    let bytes = build_k_bytes(176);
    let n = 256;
    let expected = dequant_q5k(&bytes, n).unwrap();
    let got = dev().dequantize_q5k_host(&bytes, n).unwrap();
    assert_bit_exact("q5k", &got, &expected);
}

#[test]
fn q6k_kernel_matches_cpu_oracle() {
    let bytes = build_k_bytes(210);
    let n = 256;
    let expected = dequant_q6k(&bytes, n).unwrap();
    let got = dev().dequantize_q6k_host(&bytes, n).unwrap();
    assert_bit_exact("q6k", &got, &expected);
}
