//! Golden oracle & mutation-killing tests for openset P1.1 `KV4`/`KV5`/`KV6`
//! Hadamard + Lloyd-Max KV row quantizer.

use grim_kvquant::kvq_lloyd::{
    KVQ_BLOCK_ELEMS, KvqBits, dequantize_block, fwht_256, quantize_block,
};

#[test]
fn golden_oracle_block_sizes_and_fwht_involution() {
    assert_eq!(KvqBits::Kv4.block_bytes(), 132);
    assert_eq!(KvqBits::Kv5.block_bytes(), 164);
    assert_eq!(KvqBits::Kv6.block_bytes(), 196);

    let mut x = [0.0f32; KVQ_BLOCK_ELEMS];
    for i in 0..KVQ_BLOCK_ELEMS {
        x[i] = ((i as f32) * 0.13).sin() * 3.0;
    }
    let orig = x;
    fwht_256(&mut x);
    fwht_256(&mut x);
    for i in 0..KVQ_BLOCK_ELEMS {
        assert!((x[i] - orig[i]).abs() < 1e-5, "FWHT involution failed at {i}");
    }
}

#[test]
fn golden_oracle_relative_mse_strictly_decreases_kv4_to_kv5_to_kv6() {
    // Deterministic heavy-outlier vector (channel 7 has 50x spike -> FWHT spreads it!).
    let mut x = [0.0f32; KVQ_BLOCK_ELEMS];
    let mut s: u64 = 0x5EED_4560_0000_0001;
    for v in &mut x {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *v = (((s & 0xFFFF) as f32) / 32768.0) - 1.0;
    }
    x[7] = 50.0;

    let energy: f32 = x.iter().map(|v| v * v).sum();
    let rel_mse = |fmt: KvqBits| -> f32 {
        let blk = quantize_block(&x, fmt);
        let rec = dequantize_block(&blk, fmt);
        let err: f32 = x.iter().zip(rec.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
        err / energy
    };

    let m4 = rel_mse(KvqBits::Kv4);
    let m5 = rel_mse(KvqBits::Kv5);
    let m6 = rel_mse(KvqBits::Kv6);
    assert!(m4 < 0.02, "KV4 rel_mse too high: {m4}");
    assert!(m5 < 0.005, "KV5 rel_mse too high: {m5}");
    assert!(m6 < 0.0015, "KV6 rel_mse too high: {m6}");
    assert!(m6 < m5 && m5 < m4, "strict ordering failed: m6={m6} m5={m5} m4={m4}");
}

#[test]
fn mutation_kill_all_zeros_and_sign_bit_byte_boundary() {
    let zeros = [0.0f32; KVQ_BLOCK_ELEMS];
    for fmt in [KvqBits::Kv4, KvqBits::Kv5, KvqBits::Kv6] {
        let blk = quantize_block(&zeros, fmt);
        let rec = dequantize_block(&blk, fmt);
        assert!(rec.iter().all(|&v| v == 0.0 && v.is_finite()));
    }
    // Alternating signs test bit-packing across byte boundaries in 5-bit and 6-bit modes.
    let mut alt = [0.0f32; KVQ_BLOCK_ELEMS];
    for i in 0..KVQ_BLOCK_ELEMS {
        alt[i] = if i % 2 == 0 { 1.0 } else { -1.0 };
    }
    for fmt in [KvqBits::Kv5, KvqBits::Kv6] {
        let blk = quantize_block(&alt, fmt);
        let rec = dequantize_block(&blk, fmt);
        for i in 0..KVQ_BLOCK_ELEMS {
            assert_eq!(rec[i].signum(), alt[i].signum(), "sign flipped at {i} for {fmt:?}");
        }
    }
}
