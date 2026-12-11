//! PLE n-gram constants derived the way the HF reference derives them.
//!
//! The n-gram table's per-head vocab sizes, their offsets and the hash
//! multipliers are NOT stored in `config.json`; HF computes them at load time
//! from `ngram_vocab_size_base`, `ngram_size`, `heads_per_ngram`, the token
//! vocab and `seed`. Porting that derivation exactly lets the safetensors path
//! reproduce the same table geometry the GGUF stores in metadata - and the
//! tests below cross-check the derived values against the shipped GGUFs.

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

/// HF `_splitmix64`.
pub fn splitmix64(value: u64) -> u64 {
    let mut v = value.wrapping_add(SPLITMIX_GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(SPLITMIX_M1);
    v = (v ^ (v >> 27)).wrapping_mul(SPLITMIX_M2);
    v ^ (v >> 31)
}

/// HF `_build_layer_multipliers`: one odd 64-bit multiplier per n-gram order.
pub fn build_layer_multipliers(
    unigram_vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: u64,
) -> Vec<u64> {
    let max_long: u64 = (1u64 << 63) - 1;
    let multiplier_max = max_long / (unigram_vocab_size.max(1) as u64);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
    (0..ngram_size)
        .map(|index| {
            let value =
                base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index as u64 + 1));
            2 * (splitmix64(value) % half_bound) + 1
        })
        .collect()
}

/// HF `_is_prime`.
pub fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value % 2 == 0 {
        return value == 2;
    }
    let mut d = 3u64;
    while d * d <= value {
        if value % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

/// HF `_find_nth_prime_after`.
pub fn find_nth_prime_after(start: u64, count: usize) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

/// Per-head table widths: the n-th prime after `ngram_vocab_size_base - 1`.
///
/// `ple_layer_index` ordinals the heads across PLE layers, as HF does
/// (`global_head_idx = ple_layer_index * n_heads + head_idx`).
pub fn head_vocab_sizes(
    ngram_vocab_size_base: u64,
    n_heads: usize,
    ple_layer_index: usize,
) -> Vec<u64> {
    (0..n_heads)
        .map(|i| {
            find_nth_prime_after(
                ngram_vocab_size_base.saturating_sub(1),
                ple_layer_index * n_heads + i + 1,
            )
        })
        .collect()
}

/// Running offsets of [`head_vocab_sizes`] in the shared table.
pub fn head_offsets(sizes: &[u64]) -> Vec<u64> {
    let mut off = 0u64;
    sizes
        .iter()
        .map(|s| {
            let at = off;
            off += s;
            at
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix_matches_hf() {
        // First outputs of HF's `_splitmix64` for 0..3 (the generator's own
        // published constants), so a port error cannot hide.
        let first: Vec<u64> = (0..3).map(splitmix64).collect();
        // Recomputed by the reference implementation in the installed
        // transformers package: python3 -c "from transformers.models.qwen4_moe
        // .modeling_qwen4_moe import _splitmix64; print([_splitmix64(i) for i in
        // range(3)])"
        assert_eq!(
            first,
            vec![
                0xE220_A839_7B1D_CDAF,
                0x910A_2DEC_8902_5CC1,
                0x9758_35DE_1C97_56CE
            ]
        );
    }

    #[test]
    fn multipliers_match_the_shipped_ggufs() {
        // Both Qwen3.8-Flash-Next and Qwen4-35B-A3B declare
        // [23703573157769, 20109073645365, 8052911324071] in their GGUF.
        assert_eq!(
            build_layer_multipliers(248_320, 3, 0, 1234),
            vec![23703573157769, 20109073645365, 8052911324071]
        );
    }

    #[test]
    fn head_vocab_sizes_match_the_shipped_ggufs() {
        // Qwen4-35B-A3B: base 10M, 16 heads. The head ranges sum to
        // 160003086 and the table is PADDED to a 512 multiple = 160003584 rows
        // (`make_ngram_vocab_size_divisible_by`), which is the tensor's width
        // in the GGUF.
        let sizes = head_vocab_sizes(10_000_000, 16, 0);
        assert_eq!(sizes[0], 10_000_019);
        assert_eq!(sizes[1], 10_000_079);
        assert_eq!(sizes.iter().sum::<u64>(), 160_003_086);
        assert_eq!((sizes.iter().sum::<u64>()).div_ceil(512) * 512, 160_003_584);
        let offs = head_offsets(&sizes);
        assert_eq!(offs[0], 0);
        assert_eq!(offs[1], sizes[0]);

        // Qwen3.8-Flash-Next: base 20M, 16 heads; 320001446 padded to 320001536.
        let old = head_vocab_sizes(20_000_000, 16, 0);
        assert_eq!(old[0], 20_000_003);
        assert_eq!(old[1], 20_000_023);
        assert_eq!(old.iter().sum::<u64>(), 320_001_446);
        assert_eq!((old.iter().sum::<u64>()).div_ceil(512) * 512, 320_001_536);
    }

    #[test]
    fn head_ordinals_shift_with_the_ple_layer() {
        // HF indexes heads globally: layer 1 starts at head n_heads.
        let a = head_vocab_sizes(10_000_000, 16, 0);
        let b = head_vocab_sizes(10_000_000, 16, 1);
        assert_eq!(b[0], find_nth_prime_after(9_999_999, 17));
        assert_ne!(a[0], b[0]);
    }

    #[test]
    fn primes_are_correct_at_the_edges() {
        assert!(!is_prime(0));
        assert!(!is_prime(1));
        assert!(is_prime(2));
        assert!(!is_prime(9));
        assert_eq!(find_nth_prime_after(1, 1), 2);
        assert_eq!(find_nth_prime_after(1, 2), 3);
    }
}
