//! `quant_iq1s` vs llama.cpp's OWN `quantize_iq1_s`, byte-exact on the packed
//! block bytes.
//!
//! The oracle is not a transcription: `tools/gen_iq1s_oracle.py` assembles a C
//! program from llama.cpp's actual sources -- `iq2xs_init_impl` (which carries
//! the 2048-entry 1-bit grid and builds the code->grid map and the three-level
//! neighbour lists the quantizer searches), `iq1_find_best_neighbour2`,
//! `quantize_row_iq1_s_impl`, `quantize_iq1_s` and the fp16 helpers -- and
//! compiles it with cc. No expected byte was written by hand, so this cannot
//! pass by agreeing with a misreading of the reference.
//!
//! Byte-exact, not tolerance-based: the encoder is a deterministic sequence of
//! f32 operations and integer searches, so any disagreement is a defect rather
//! than accumulated rounding. There is no tolerance fallback.
//!
//! Skips LOUDLY if the oracle binary is absent -- never silently.

use std::io::Write;
use std::process::{Command, Stdio};

const ORACLE: &str = "/tmp/iq1s_oracle/quant_oracle";
const BLOCK_BYTES: usize = 50;

/// Run llama.cpp's `quantize_iq1_s` on `xs` with the given `quant_weights`.
fn oracle_bytes(xs: &[f32], qw: &[f32]) -> Vec<u8> {
    if !std::path::Path::new(ORACLE).exists() {
        panic!(
            "oracle missing at {ORACLE}. It is llama.cpp's own quantize_iq1_s, compiled \
             from old/repo/. Build it with crates/grim-quant/tools/gen_iq1s_oracle.py; \
             this gate must not pass without it."
        );
    }
    let mut input = Vec::with_capacity(8 * xs.len());
    for &v in xs.iter().chain(qw.iter()) {
        input.extend_from_slice(&v.to_le_bytes());
    }
    let mut child = Command::new(ORACLE)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn quant oracle");
    child
        .stdin
        .as_mut()
        .expect("oracle stdin")
        .write_all(&input)
        .expect("write to oracle");
    let out = child.wait_with_output().expect("run oracle");
    assert!(out.status.success(), "oracle exited {:?}", out.status);
    out.stdout
}

/// Deterministic test data: `x` mixes magnitudes (one block in three is all
/// zeros, exercising both the GROUP_MAX_EPS_IQ1_S skip and the max_scale == 0
/// block path) and `qw` is strictly positive, like an imatrix importance.
fn test_vectors(n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut s: u32 = 0x1234_5679 ^ (n as u32);
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    };
    let xs: Vec<f32> = (0..n)
        .map(|i| {
            let v = (next() & 0xffff) as f32 / 65535.0 - 0.5;
            if (i / 256) % 3 == 1 { 0.0 } else { v }
        })
        .collect();
    let qw: Vec<f32> = (0..n)
        .map(|_| 0.05 + (next() & 0xffff) as f32 / 65535.0)
        .collect();
    (xs, qw)
}

fn assert_byte_exact(got: &[u8], want: &[u8]) {
    assert_eq!(got.len(), want.len(), "quant_iq1s byte count");
    if let Some(i) = got.iter().zip(want.iter()).position(|(g, w)| g != w) {
        panic!(
            "quant_iq1s disagrees with llama.cpp at byte {i} (block {}, offset {}): \
             ours {:#04x}, reference {:#04x}",
            i / BLOCK_BYTES,
            i % BLOCK_BYTES,
            got[i],
            want[i]
        );
    }
}

#[test]
fn quant_iq1s_is_byte_exact_vs_llama_cpp_with_importance() {
    for n_blocks in [1usize, 3, 8, 17] {
        let n = n_blocks * 256;
        let (xs, qw) = test_vectors(n);
        let want = oracle_bytes(&xs, &qw);
        assert_eq!(want.len(), n_blocks * BLOCK_BYTES, "oracle byte count");
        let got = grim_quant::quant_iq1s_weighted(&xs, Some(&qw)).expect("quant_iq1s");
        assert_byte_exact(&got, &want);
        eprintln!("[iq1s-oracle] {n_blocks} blocks with importance: byte-exact");
    }
}

/// Without an importance vector grim synthesizes `0.25*sigma2 + x^2` per block
/// (the same proxy its IQ2_S encoder uses). The oracle gets exactly those
/// weights, so the byte comparison still isolates the encoder search.
#[test]
fn quant_iq1s_is_byte_exact_vs_llama_cpp_without_importance() {
    for n_blocks in [1usize, 3, 8, 17] {
        let n = n_blocks * 256;
        let (xs, _) = test_vectors(n);
        let mut qw = Vec::with_capacity(n);
        for xbl in xs.chunks_exact(256) {
            let mut sumx2 = 0.0f32;
            for &v in xbl {
                sumx2 += v * v;
            }
            let sigma2 = 2.0f32 * sumx2 / 256.0;
            qw.extend(xbl.iter().map(|&v| 0.25f32 * sigma2 + v * v));
        }
        let want = oracle_bytes(&xs, &qw);
        let got = grim_quant::quant_iq1s(&xs).expect("quant_iq1s");
        assert_byte_exact(&got, &want);
        eprintln!("[iq1s-oracle] {n_blocks} blocks without importance: byte-exact");
    }
}

/// Gate 1: the encoder's output is valid input to grim's own IQ1_S decoder and
/// reconstructs a smooth signal within the format's expected quality.
#[test]
fn quant_iq1s_round_trips_through_dequant_iq1s() {
    let n = 4096;
    let xs: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f32;
            0.7 * (0.013 * t).sin() + 0.3 * (0.11 * t).cos() + 0.02 * (0.7 * t).sin()
        })
        .collect();
    let packed = grim_quant::quant_iq1s(&xs).expect("quant_iq1s");
    assert_eq!(packed.len(), n / 256 * BLOCK_BYTES);
    let dq = grim_quant::dequant_iq1s(&packed, n).expect("dequant_iq1s");
    assert_eq!(dq.len(), n);

    let mut err2 = 0.0f64;
    let mut sig2 = 0.0f64;
    let mut dot = 0.0f64;
    let mut got2 = 0.0f64;
    for (&x, &y) in xs.iter().zip(dq.iter()) {
        err2 += ((x - y) as f64) * ((x - y) as f64);
        sig2 += (x as f64) * (x as f64);
        dot += (x as f64) * (y as f64);
        got2 += (y as f64) * (y as f64);
    }
    let rel = (err2 / sig2).sqrt();
    let cosine = dot / (sig2.sqrt() * got2.sqrt());
    eprintln!("[iq1s-roundtrip] n={n} rel_l2={rel:.4} cosine={cosine:.5}");
    // IQ1_S is a ~1.75 bpw format: measured rel L2 0.330 / cosine 0.962 on
    // this signal, and llama.cpp's own decoder reproduces exactly the same
    // error from these bytes (byte-identical decode), so the bounds below sit
    // just above the format's actual quality rather than at a nicer number.
    assert!(
        rel < 0.36,
        "relative L2 error {rel:.4} exceeds IQ1_S quality"
    );
    assert!(cosine > 0.95, "cosine {cosine:.5} exceeds IQ1_S quality");
}

#[test]
fn quant_iq1s_rejects_non_multiple_of_256() {
    assert!(grim_quant::quant_iq1s(&[0.0; 255]).is_err());
    assert!(grim_quant::quant_iq1s(&[0.0; 100]).is_err());
    assert!(
        grim_quant::quant_iq1s_weighted(&[0.0; 256], Some(&[1.0; 128])).is_err(),
        "importance length must match the data"
    );
    assert!(grim_quant::quant_iq1s(&[]).expect("empty input").is_empty());
}

/// The public rewrite dispatch reaches the IQ1_S encoder (both with and
/// without a plan importance vector) and its output decodes.
#[test]
fn rewrite_dispatch_encodes_iq1s() {
    let xs: Vec<f32> = (0..512).map(|i| (i as f32 * 0.01).sin()).collect();
    let importance: Vec<f32> = (0..512).map(|i| 0.1 + (i % 7) as f32).collect();
    for imp in [None, Some(importance)] {
        let plan = grim_quant::TensorRewritePlan {
            target: grim_quant::QuantFormat::Iq1S,
            shape: vec![2, 256],
            importance: imp,
            curvature: None,
        };
        let out = grim_quant::rewrite_tensor_data(&xs, &plan).expect("rewrite to IQ1_S");
        assert_eq!(out.target, grim_quant::QuantFormat::Iq1S);
        assert_eq!(out.bytes.len(), 2 * 50);
        let dq = grim_quant::dequant_iq1s(&out.bytes, 512).expect("decode");
        assert_eq!(dq.len(), 512);
    }
}
