//! TDD tests for WS-3a: Per-model `ModelEnvFingerprint` (Conflict #1),
//! read-only FS sandbox auto-disable (Conflict #4), v2 header, FlashState
//! cost-aware eviction, and `DivergenceSignatureRing`.

use grim_memory::{
    CheckpointKind, ConversationCheckpointCache, DiskPrefixStore, DivergenceSignatureRing,
    ModelEnvFingerprint, PrefixCheckpoint, PrefixCheckpointMeta, PrefixKvDtype,
};
use std::path::Path;

#[test]
fn cost_aware_eviction_keeps_long_signature_over_short_recent() {
    let mut cache = ConversationCheckpointCache::new(2);
    // Insert a high-value 200-token Signature checkpoint and a 150-token MsgStart checkpoint.
    cache.save_with_kind(
        (0..200).collect(),
        vec![1u8; 8],
        vec![0, 1],
        CheckpointKind::Signature,
    );
    cache.save_with_kind(
        (0..150).collect(),
        vec![2u8; 8],
        vec![2, 3],
        CheckpointKind::MsgStart,
    );
    // Attempt to insert a tiny 10-token Other checkpoint: must NOT evict either high-value entry.
    cache.save_with_kind(
        (0..10).collect(),
        vec![3u8; 8],
        vec![4],
        CheckpointKind::Other,
    );
    assert_eq!(cache.len(), 2);
    let restored = cache.restore_if_prefix_matches(&(0..250).collect::<Vec<u32>>());
    assert!(restored.is_some());
    assert_eq!(restored.unwrap().key.len(), 200);
}

#[test]
fn divergence_ring_learns_tail_rewrite_and_splits() {
    let mut ring = DivergenceSignatureRing::new(4, 4);
    // Prompt 1: prefix [1..20] + "<system-reminder>" [900, 901, 902, 903] + tail [50, 51]
    let mut p1: Vec<u32> = (1..=20).collect();
    p1.extend_from_slice(&[900, 901, 902, 903, 50, 51]);

    // Prompt 2: same prefix [1..20] + new tool turn [70, 71] + re-appended "<system-reminder>" [900, 901, 902, 903] + [52]
    let mut p2: Vec<u32> = (1..=20).collect();
    p2.extend_from_slice(&[70, 71, 900, 901, 902, 903, 52]);

    ring.observe_prompt_pair(&p1, &p2);
    let splits = ring.find_split_points(&p2);
    assert_eq!(
        splits,
        vec![22],
        "must split right before last occurrence of learned 4-token divergence signature"
    );
}

#[test]
fn env_hash_invalidates_on_model_or_flag_change() {
    let h1 = ModelEnvFingerprint::compute(None, PrefixKvDtype::F16, 1, false, "preset_a");
    let h2 = ModelEnvFingerprint::compute(None, PrefixKvDtype::Int8, 1, false, "preset_a");
    let h3 = ModelEnvFingerprint::compute(None, PrefixKvDtype::F16, 1, true, "preset_a");
    let h4 = ModelEnvFingerprint::compute(None, PrefixKvDtype::F16, 1, false, "preset_b");
    assert_ne!(h1, h2);
    assert_ne!(h1, h3);
    assert_ne!(h1, h4);
}

#[test]
fn disk_prefix_store_v2_roundtrip_and_env_hash_mismatch_unlinks() {
    let dir = std::env::temp_dir().join(format!(
        "grim_ws3a_v2_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let store = DiskPrefixStore::open_or_disable(&dir, 16 * 1024 * 1024)
        .expect("writable temp dir must open");

    let env_a = ModelEnvFingerprint::compute(None, PrefixKvDtype::F16, 1, false, "a");
    let env_b = ModelEnvFingerprint::compute(None, PrefixKvDtype::F16, 1, true, "a");

    let ckpt = PrefixCheckpoint {
        meta: PrefixCheckpointMeta {
            model_fingerprint: 0xDEAD_BEEF,
            env_hash: env_a,
            kv_dtype: PrefixKvDtype::F16,
            prefix_len: 32,
            num_attn_layers: 2,
            num_gdn_layers: 0,
        },
        kv_bytes: vec![42u8; 64],
        recurrent_bytes: vec![7u8; 16],
    };
    store.save(0x1234, &ckpt).expect("save v2");

    // Matching env_hash loads cleanly.
    let loaded = store
        .load_with_env(0xDEAD_BEEF, env_a, 0x1234)
        .expect("load matching env");
    assert_eq!(loaded, Some(ckpt));

    // Mismatched env_hash unlinks stale file and returns Ok(None).
    let miss = store
        .load_with_env(0xDEAD_BEEF, env_b, 0x1234)
        .expect("load mismatched env");
    assert_eq!(miss, None);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn readonly_dir_auto_disables_disk_prefix_store() {
    // Non-creatable path under /proc is always read-only on Linux.
    let ro = Path::new("/proc/grim_ro_sandbox_probe_dir");
    let store = DiskPrefixStore::open_or_disable(ro, 1024 * 1024);
    assert!(
        store.is_none(),
        "read-only sandbox path must auto-disable DiskPrefixStore without panicking"
    );
}

#[test]
fn seeded_property_cache_cap_and_split_invariants_over_1000_trials() {
    let mut cache = ConversationCheckpointCache::new(4);
    let mut ring = DivergenceSignatureRing::new(4, 4);
    let mut state: u64 = 0x5EED_3A00_0000_0003;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    for _ in 0..1_000 {
        let len = ((next_u64() % 64) + 8) as usize;
        let toks: Vec<u32> = (0..len).map(|i| (i as u32) ^ (next_u64() as u32 & 7)).collect();
        let kind = match next_u64() % 5 {
            0 => CheckpointKind::Other,
            1 => CheckpointKind::MsgStart,
            2 => CheckpointKind::EndUbatch,
            3 => CheckpointKind::End4,
            _ => CheckpointKind::Signature,
        };
        cache.save_with_kind(toks.clone(), vec![0u8; 4], vec![], kind);
        assert!(cache.len() <= 4, "cache exceeded capacity");

        let splits = ring.find_split_points(&toks);
        for w in splits.windows(2) {
            assert!(w[0] < w[1], "splits must be strictly ascending");
        }
        for &pos in &splits {
            assert!(pos > 0 && pos < toks.len(), "split out of bounds");
        }
    }
}
