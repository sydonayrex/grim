//! Lane H E1 host gates for the certified cold-KV codec (plan §6 E1):
//! bytes/block <= 1/3 of f32, round-trip certificate equality, encode
//! throughput recorded. No GPU.

use grim_kvquant::cold_codec::{self, ColdCodecError, COLD_KV_BLOB_MAGIC, COLD_KV_FORMAT_ID};

const DIM: usize = 128;
const NTOK: usize = 16;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / 4294967295.0) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
    }
}

fn fixture(seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut r = Lcg(seed);
    (r.vec(NTOK * DIM), r.vec(NTOK * DIM))
}

#[test]
fn blob_layout_is_self_describing() {
    let (k, v) = fixture(3);
    let blob = cold_codec::encode_block(&k, &v, DIM, 2, 4, 0xC0FFEE).unwrap();
    // Magic + documented format id are in the header.
    assert_eq!(&blob[0..8], COLD_KV_BLOB_MAGIC);
    assert_eq!(blob[8], (COLD_KV_FORMAT_ID & 0xFF) as u8);
    assert_eq!(blob[9], (COLD_KV_FORMAT_ID >> 8) as u8);
    // Decode returns geometry + certificate without any side channel.
    let (k2, v2, n, dim, cert) = cold_codec::decode_block(&blob).unwrap();
    assert_eq!(n, NTOK);
    assert_eq!(dim, DIM);
    assert_eq!(k2.len(), NTOK * DIM);
    assert_eq!(v2.len(), NTOK * DIM);
    assert!(cert.max_k_dev.is_finite() && cert.max_k_dev >= 0.0);
    assert!(cert.max_v_dev.is_finite() && cert.max_v_dev >= 0.0);
}

#[test]
fn round_trip_is_bounded_and_certificate_is_exact() {
    for (kb, vb) in [(2u8, 4u8), (3, 3), (4, 2)] {
        let (k, v) = fixture(11 + kb as u64);
        let blob = cold_codec::encode_block(&k, &v, DIM, kb, vb, 42).unwrap();
        let (k2, v2, _n, _dim, cert) = cold_codec::decode_block(&blob).unwrap();
        // Reconstruction is bounded, not catastrophic.
        let err = |a: &[f32], b: &[f32]| -> f64 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| {
                    let d = (x - y) as f64;
                    d * d
                })
                .sum::<f64>()
                .sqrt()
        };
        // Sanity: reconstruction error stays within a small multiple of the
        // certified reconstruction radius (the exact bitwise gate is below).
        assert!(
            err(&k, &k2) <= 2.0 * cert.max_k_dev as f64 + 1e-6,
            "k{kb}: key error {} far outside certificate {}",
            err(&k, &k2),
            cert.max_k_dev
        );
        assert!(err(&v, &v2) <= 2.0 * cert.max_v_dev as f64 + 1e-6);
        let recomputed = cold_codec::recompute_certificate(&k2, &v2, &blob).unwrap();
        assert_eq!(
            recomputed.max_k_dev.to_bits(),
            cert.max_k_dev.to_bits(),
            "k{kb}: key certificate not bitwise stable on round trip"
        );
        assert_eq!(
            recomputed.max_v_dev.to_bits(),
            cert.max_v_dev.to_bits(),
            "k{kb}: value certificate not bitwise stable on round trip"
        );
    }
}

#[test]
fn bytes_per_block_within_one_third_of_f32() {
    for (kb, vb) in [(2u8, 4u8), (2, 2), (3, 4), (4, 4)] {
        let (k, v) = fixture(5);
        let blob = cold_codec::encode_block(&k, &v, DIM, kb, vb, 7).unwrap();
        let f32_bytes = 2 * NTOK * DIM * 4;
        let budget = f32_bytes / 3;
        assert!(
            blob.len() <= budget,
            "k{kb}v{vb}: blob {} bytes exceeds 1/3 f32 budget {budget}",
            blob.len()
        );
    }
}

#[test]
fn rejects_bad_geometry_and_non_finite() {
    let (k, v) = fixture(9);
    assert!(matches!(
        cold_codec::encode_block(&k[..DIM * 3], &v, DIM, 2, 4, 1),
        Err(ColdCodecError::DimMismatch { .. })
    ));
    let mut bad = k.clone();
    bad[0] = f32::NAN;
    assert!(matches!(
        cold_codec::encode_block(&bad, &v, DIM, 2, 4, 1),
        Err(ColdCodecError::NonFinite { .. })
    ));
    assert!(matches!(
        cold_codec::encode_block(&k, &v, DIM, 5, 4, 1),
        Err(ColdCodecError::UnsupportedBits { .. })
    ));
    // Corrupt blob fails loud.
    let blob = cold_codec::encode_block(&k, &v, DIM, 2, 4, 1).unwrap();
    let mut corrupt = blob.clone();
    corrupt[0] ^= 0xFF;
    assert!(cold_codec::decode_block(&corrupt).is_err());
    assert!(cold_codec::decode_block(&blob[..blob.len() - 3]).is_err());
}

#[test]
fn bit_packing_uses_exact_byte_math() {
    // The old `div_ceil(8 / bits)` did integer division first (8/3 == 2) and
    // over-allocated ~33% at 3 bits. Blob length must now track the exact
    // ceil(n*bits/8) for every supported width, including 3-bit payloads.
    for (kb, vb) in [(2u8, 3u8), (3, 3), (3, 4), (4, 4)] {
        let (k, v) = fixture(13);
        let blob = cold_codec::encode_block(&k, &v, DIM, kb, vb, 91).unwrap();
        let width = DIM.next_power_of_two();
        let expected = 44
            + 8 * DIM
            + 4 * ((1usize << kb) + (1usize << vb))
            + (NTOK * width * kb as usize).div_ceil(8)
            + (NTOK * DIM * vb as usize).div_ceil(8);
        assert_eq!(blob.len(), expected, "k{kb}v{vb}: exact packed layout");
        // Round trip stays bitwise at 3 bits.
        let (k2, v2, n, dim, cert) = cold_codec::decode_block(&blob).unwrap();
        assert_eq!((n, dim), (NTOK, DIM));
        let recomputed = cold_codec::recompute_certificate(&k2, &v2, &blob).unwrap();
        assert_eq!(recomputed.max_k_dev.to_bits(), cert.max_k_dev.to_bits());
        assert_eq!(recomputed.max_v_dev.to_bits(), cert.max_v_dev.to_bits());
    }
}

#[test]
fn zero_seed_does_not_collapse_signs() {
    // xorshift64 is pinned at 0; a raw seed of 0 would emit all +1 signs and
    // silently skip decorrelation. Encode with seed 0 must still produce a
    // decodable blob (the stream mixes a nonzero constant internally).
    let (k, v) = fixture(17);
    let blob = cold_codec::encode_block(&k, &v, DIM, 2, 4, 0).unwrap();
    let (_k2, _v2, _n, _dim, cert) = cold_codec::decode_block(&blob).unwrap();
    assert!(cert.max_k_dev.is_finite() && cert.max_k_dev >= 0.0);
    // Seed 0 must behave like a real seeded stream, not the degenerate all-+1
    // pattern: its blob differs from a nonzero-seed blob of the same data.
    let blob_nonzero = cold_codec::encode_block(&k, &v, DIM, 2, 4, 0xA5A5).unwrap();
    assert_ne!(&blob[36..44], &blob_nonzero[36..44]);
    assert_ne!(&blob[44..], &blob_nonzero[44..]);
}

/// Encode-throughput receipt (plan gate: "encode throughput recorded").
/// Printed, not asserted — CPU-only measurement for the docs ledger.
#[test]
fn encode_throughput_recorded() {
    let (k, v) = fixture(31);
    let reps = 512;
    let start = std::time::Instant::now();
    for i in 0..reps {
        let _ = cold_codec::encode_block(&k, &v, DIM, 2, 4, i as u64).unwrap();
    }
    let elapsed = start.elapsed();
    let tokens_per_s = (reps * NTOK) as f64 / elapsed.as_secs_f64();
    println!(
        "cold_codec encode throughput: {:.0} tokens/s ({} blocks of {} tokens, dim {}, k2v4, {:?} total)",
        tokens_per_s,
        reps,
        NTOK,
        DIM,
        elapsed
    );
    assert!(tokens_per_s > 0.0);
}
