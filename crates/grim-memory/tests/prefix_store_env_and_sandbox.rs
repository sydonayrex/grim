//! TDD tests for WS-3a: Per-model `ModelEnvFingerprint` (Conflict #1),
//! read-only FS sandbox auto-disable (Conflict #4), v2 header, FlashState
//! cost-aware eviction, and `DivergenceSignatureRing`.

use grim_core::kv_cache::KvCache;
use grim_memory::{
    hash_tokens_u64, CheckpointKind, ConversationCheckpointCache, DiskPrefixStore,
    DivergenceSignatureRing, KvBlockPool, ModelEnvFingerprint, PagedKvCache, PrefixCheckpoint,
    PrefixCheckpointMeta, PrefixKvDtype, BLOCK_SIZE,
};
use grim_memory::prefix_store::{
    cumulative_block_hashes, install_block_chain, install_prefix_kv, PrefixBlockRecord,
    PrefixCheckpointV3, PrefixKvGeometry, PrefixLoadExpectation,
};
use std::path::Path;
use std::sync::{Arc, Mutex};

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
    let ring = DivergenceSignatureRing::new(4, 4);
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

// ===========================================================================
// T2.1: truthful v3 metadata, per-layer/block payload, real restore
// ===========================================================================

const T_LAYERS: usize = 3;
const T_HEADS: usize = 2;
const T_HEAD_DIM: usize = 8;
const T_STRIDE: usize = T_HEADS * T_HEAD_DIM;

fn t2_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "grim_t21_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// Bytes held by EVERY payload file in the prefix dir (both tiers), i.e. what
/// a turn actually wrote to disk.
fn t2_payload_bytes(dir: &std::path::Path) -> u64 {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| {
            let p = e.ok()?.path();
            match p.extension().and_then(|x| x.to_str()) {
                Some("grimkv") | Some("grimblk") => p.metadata().ok().map(|m| m.len()),
                _ => None,
            }
        })
        .sum()
}

fn t2_make_cache(pool: &Arc<Mutex<KvBlockPool>>) -> PagedKvCache {
    PagedKvCache::new(pool.clone(), T_HEADS, T_HEAD_DIM, BLOCK_SIZE)
}

/// Append `n` tokens starting at `start`, deterministic and distinct per
/// (token, layer, element) so any misplaced/shifted KV is caught.
fn t2_append(cache: &mut PagedKvCache, start: usize, n: usize) {
    for layer in 0..T_LAYERS {
        let mut k = Vec::with_capacity(n * T_STRIDE);
        let mut v = Vec::with_capacity(n * T_STRIDE);
        for t in start..start + n {
            for i in 0..T_STRIDE {
                k.push((t * 1000 + layer * 100 + i) as f32);
                v.push(-((t * 1000 + layer * 100 + i) as f32));
            }
        }
        let kt = grim_backend_cpu::cpu_tensor(k, grim_tensor::Shape::new(vec![n, T_STRIDE]));
        let vt = grim_backend_cpu::cpu_tensor(v, grim_tensor::Shape::new(vec![n, T_STRIDE]));
        cache.append_kv_layer(layer, &kt, &vt).expect("append");
    }
}

/// Build a v3 checkpoint for the first `prefix_blocks` blocks of `cache`.
fn t2_checkpoint(cache: &PagedKvCache, prefix_blocks: usize, model_fp: u64, env: u64) -> PrefixCheckpointV3 {
    let table: Vec<usize> = cache.block_table_ids()[..prefix_blocks].to_vec();
    let mut kv = Vec::new();
    for layer in 0..T_LAYERS {
        for &bid in &table {
            let (k, v) = cache.layer_block_slice(layer, bid).expect("slice");
            kv.extend_from_slice(k);
            kv.extend_from_slice(v);
        }
    }
    let prefix_len = prefix_blocks * BLOCK_SIZE;
    PrefixCheckpointV3 {
        meta: PrefixCheckpointMeta {
            model_fingerprint: model_fp,
            env_hash: env,
            kv_dtype: PrefixKvDtype::F32,
            prefix_len,
            num_attn_layers: T_LAYERS as u32,
            num_gdn_layers: 0,
        },
        geometry: PrefixKvGeometry {
            num_layers: T_LAYERS as u32,
            page_size: BLOCK_SIZE as u32,
            stride: T_STRIDE as u32,
            num_blocks: prefix_blocks as u32,
            tail_valid_tokens: 0,
        },
        kv,
        recurrent_bytes: Vec::new(),
    }
}

#[test]
fn v3_roundtrip_is_truthful_and_rejects_dishonest_metadata() {
    let dir = t2_dir("v3_roundtrip");
    let store = DiskPrefixStore::new(&dir, 16 * 1024 * 1024).unwrap();
    let pool = Arc::new(Mutex::new(KvBlockPool::new(32, T_HEADS, T_HEAD_DIM)));
    let mut cache = t2_make_cache(&pool);
    t2_append(&mut cache, 0, BLOCK_SIZE * 2);
    let env = ModelEnvFingerprint::compute(None, PrefixKvDtype::F32, 1, false, "t21");
    let ckpt = t2_checkpoint(&cache, 2, 0xF00D, env);
    let th = hash_tokens_u64(&[1, 2, 3, 4]);
    store.save_v3(th, &ckpt).expect("save v3");

    let expect = PrefixLoadExpectation::matching_geometry(
        PrefixKvDtype::F32,
        T_LAYERS as u32,
        BLOCK_SIZE as u32,
        T_STRIDE as u32,
    );
    let loaded = store.load_v3(0xF00D, env, th, &expect).unwrap().expect("load");
    assert_eq!(loaded, ckpt);
    // Per-(layer, block) parser sees exactly the bytes that were saved.
    for layer in 0..T_LAYERS {
        for block in 0..2usize {
            let (k, v) = loaded.block_kv(layer, block).expect("block");
            let (ok, ov) = cache.layer_block_slice(layer, cache.block_table_ids()[block]).unwrap();
            assert_eq!(k, ok, "layer {layer} block {block} K");
            assert_eq!(v, ov, "layer {layer} block {block} V");
        }
    }
    assert!(loaded.block_kv(T_LAYERS, 0).is_none());

    // Dishonest metadata is rejected at the write boundary.
    let mut lie = ckpt.clone();
    lie.meta.kv_dtype = PrefixKvDtype::F16; // payload is f32
    assert!(store.save_v3(th, &lie).is_err(), "f32 payload labelled F16 must be rejected");
    let mut lie = ckpt.clone();
    lie.geometry.num_blocks = 3; // payload still holds 2 blocks
    assert!(store.save_v3(th, &lie).is_err(), "geometry/payload mismatch must be rejected");
    let mut lie = ckpt.clone();
    lie.meta.prefix_len += 1; // tail not accounted
    assert!(store.save_v3(th, &lie).is_err(), "prefix_len/geometry mismatch must be rejected");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3_dtype_and_geometry_mismatch_fail_closed() {
    let dir = t2_dir("v3_mismatch");
    let store = DiskPrefixStore::new(&dir, 16 * 1024 * 1024).unwrap();
    let pool = Arc::new(Mutex::new(KvBlockPool::new(32, T_HEADS, T_HEAD_DIM)));
    let mut cache = t2_make_cache(&pool);
    t2_append(&mut cache, 0, BLOCK_SIZE * 2);
    let env = ModelEnvFingerprint::compute(None, PrefixKvDtype::F32, 1, false, "t21");
    let ckpt = t2_checkpoint(&cache, 2, 0xF00D, env);
    let th = hash_tokens_u64(&[9, 9, 9]);
    store.save_v3(th, &ckpt).unwrap();

    let ok = PrefixLoadExpectation::new(PrefixKvDtype::F32);
    assert!(store.load_v3(0xF00D, env, th, &ok).unwrap().is_some());
    // Wrong dtype: fail closed, never install f32 bytes as another dtype.
    assert!(store
        .load_v3(0xF00D, env, th, &PrefixLoadExpectation::new(PrefixKvDtype::F16))
        .unwrap()
        .is_none());
    for wrong in [
        PrefixLoadExpectation { num_layers: Some(T_LAYERS as u32 + 1), ..ok },
        PrefixLoadExpectation { page_size: Some(BLOCK_SIZE as u32 / 2), ..ok },
        PrefixLoadExpectation { stride: Some(T_STRIDE as u32 + 1), ..ok },
        PrefixLoadExpectation { max_prefix_tokens: Some(BLOCK_SIZE * 2 - 1), ..ok },
    ] {
        assert!(
            store.load_v3(0xF00D, env, th, &wrong).unwrap().is_none(),
            "geometry mismatch must fail closed: {wrong:?}"
        );
    }
    // Wrong env: fail closed, and the other environment's record is untouched
    // (the env hash is part of the file name).
    let path = store.checkpoint_path_v3(0xF00D, env, th);
    assert!(store.load_v3(0xF00D, env ^ 1, th, &ok).unwrap().is_none());
    assert!(path.exists(), "another environment's checkpoint must never be unlinked");

    // A record whose payload is shorter than its geometry claims is corrupt:
    // fail closed and unlink rather than installing a half prefix.
    store.save_v3(th, &ckpt).unwrap();
    let mut raw = std::fs::read(&path).unwrap();
    raw.truncate(raw.len() - 4);
    std::fs::write(&path, &raw).unwrap();
    assert!(store.load_v3(0xF00D, env, th, &ok).unwrap().is_none());
    assert!(!path.exists(), "truncated payload must be unlinked");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn restart_resume_restores_kv_and_continuation_matches_fresh_prefill() {
    let dir = t2_dir("restart");
    let store = DiskPrefixStore::new(&dir, 64 * 1024 * 1024).unwrap();
    let model_fp = 0xABCD_1234;
    let env = ModelEnvFingerprint::compute(None, PrefixKvDtype::F32, 1, false, "t21");

    // Session A: 40 tokens (2 full blocks + 8-token tail), checkpoint the 2
    // block-aligned prefix.
    let pool_a = Arc::new(Mutex::new(KvBlockPool::new(32, T_HEADS, T_HEAD_DIM)));
    let mut cache_a = t2_make_cache(&pool_a);
    t2_append(&mut cache_a, 0, 40);
    let fresh_full: Vec<(Vec<f32>, Vec<f32>)> =
        (0..T_LAYERS).map(|l| cache_a.gather_kv_f32(l, 40).unwrap()).collect();
    let ckpt = t2_checkpoint(&cache_a, 2, model_fp, env);
    let prompt: Vec<u32> = (0..32).collect();
    let th = hash_tokens_u64(&prompt);
    store.save_v3(th, &ckpt).unwrap();

    // "Restart": a brand-new pool and cache with no KV at all.
    let pool_b = Arc::new(Mutex::new(KvBlockPool::new(32, T_HEADS, T_HEAD_DIM)));
    let mut cache_b = t2_make_cache(&pool_b);
    let expect = PrefixLoadExpectation::matching_geometry(
        PrefixKvDtype::F32,
        T_LAYERS as u32,
        BLOCK_SIZE as u32,
        T_STRIDE as u32,
    );
    let loaded = store.load_v3(model_fp, env, th, &expect).unwrap().expect("resume hit");
    let restored = {
        let hydrate: Vec<(usize, usize)> = (0..T_LAYERS).map(|l| (l, T_STRIDE)).collect();
        install_prefix_kv(&loaded, &mut cache_b, &pool_b, &hydrate, usize::MAX).expect("install")
    };
    assert_eq!(restored, 32, "restore is block-aligned");
    assert_eq!(cache_b.block_table_ids().len(), 2, "block table allocated");
    for l in 0..T_LAYERS {
        let (k, v) = cache_b.gather_kv_f32(l, 32).unwrap();
        assert_eq!(k, fresh_full[l].0[..32 * T_STRIDE], "layer {l} restored K differs from prefill");
        assert_eq!(v, fresh_full[l].1[..32 * T_STRIDE], "layer {l} restored V differs from prefill");
    }

    // Continue both: the resumed session must produce byte-identical KV to
    // the never-restarted one (same KV + same position => same tokens).
    t2_append(&mut cache_b, 32, 8);
    for l in 0..T_LAYERS {
        let (k, v) = cache_b.gather_kv_f32(l, 40).unwrap();
        assert_eq!((k, v), fresh_full[l], "layer {l} continuation diverged after resume");
    }

    // The prefill cap is honoured: restoring at most one block leaves a token
    // for the model to run (otherwise the final logits would not exist).
    let pool_c = Arc::new(Mutex::new(KvBlockPool::new(32, T_HEADS, T_HEAD_DIM)));
    let mut cache_c = t2_make_cache(&pool_c);
    let capped = install_prefix_kv(&loaded, &mut cache_c, &pool_c, &[], BLOCK_SIZE).expect("install");
    assert_eq!(capped, BLOCK_SIZE, "install must respect max_tokens");
    assert_eq!(cache_c.block_table_ids().len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

// ===========================================================================
// T2.2: content-addressed blocks + background writes
// ===========================================================================

#[test]
fn content_addressed_chain_writes_only_new_blocks_on_continuation() {
    let dir = t2_dir("chain");
    let store = DiskPrefixStore::new(&dir, 64 * 1024 * 1024).unwrap();
    let (model_fp, env) = (0x1234u64, 0x5678u64);
    let page = BLOCK_SIZE;
    let tokens: Vec<u32> = (0..(6 * page) as u32).collect();
    let pool = Arc::new(Mutex::new(KvBlockPool::new(32, T_HEADS, T_HEAD_DIM)));
    let mut cache = t2_make_cache(&pool);
    t2_append(&mut cache, 0, 6 * page);
    let hashes = cumulative_block_hashes(&tokens, page);
    assert_eq!(hashes.len(), 6);
    // Cumulative hashes agree with the whole-prefix hash used by the exact-hash tier.
    assert_eq!(hashes[2], hash_tokens_u64(&tokens[..3 * page]));
    let record = |b: usize| {
        PrefixBlockRecord::from_kv_block(
            &cache,
            cache.block_table_ids()[b],
            page,
            T_LAYERS,
            0,
        )
        .expect("block record")
    };

    // Turn 1: first sight of this prefix family -> exact checkpoint + 4 blocks.
    let chain4: Vec<(u64, PrefixBlockRecord)> = (0..4).map(|b| (hashes[b], record(b))).collect();
    let exact4 = PrefixCheckpointV3::from_chain(&chain4, model_fp, env, 4 * page, 0).unwrap();
    assert!(store.should_write_exact(model_fp, env, &hashes[..4]));
    store.save_v3(hash_tokens_u64(&tokens[..4 * page]), &exact4).unwrap();
    assert_eq!(store.save_chain(model_fp, env, &chain4).unwrap(), (4, 0));
    let bytes_turn1 = t2_payload_bytes(&dir);

    // Turn 2: continuation to 6 blocks. The exact full-prompt checkpoint is
    // NOT rewritten (the chain covers the prefix family) and only the 2 new
    // blocks are written - counting EVERY payload file, not just .grimblk.
    assert!(!store.should_write_exact(model_fp, env, &hashes[..6]));
    let chain6: Vec<(u64, PrefixBlockRecord)> = (0..6).map(|b| (hashes[b], record(b))).collect();
    assert_eq!(store.save_chain(model_fp, env, &chain6).unwrap(), (2, 4));
    let bytes_turn2 = t2_payload_bytes(&dir) - bytes_turn1;
    assert!(
        bytes_turn2 > 0 && bytes_turn2 < bytes_turn1,
        "continuation bytes must drop: turn1={bytes_turn1} turn2={bytes_turn2}"
    );
    let two_blocks: u64 = (4..6)
        .map(|b| {
            std::fs::metadata(store.block_path(model_fp, env, hashes[b]))
                .unwrap()
                .len()
        })
        .sum();
    assert_eq!(bytes_turn2, two_blocks, "turn 2 writes exactly the new blocks");
    let block_files = std::fs::read_dir(&dir)
        .unwrap()
        .filter(|e| {
            e.as_ref().unwrap().path().extension().and_then(|x| x.to_str()) == Some("grimblk")
        })
        .count();
    assert_eq!(block_files, 6, "one file per unique block, no duplicates");

    // Load returns the whole chain in order, byte-equal.
    let expect = PrefixLoadExpectation::matching_geometry(
        PrefixKvDtype::F32,
        T_LAYERS as u32,
        page as u32,
        T_STRIDE as u32,
    );
    let loaded = store.load_chain(model_fp, env, &hashes, &expect).unwrap();
    assert_eq!(loaded.len(), 6);
    assert_eq!(loaded[3], record(3));
    // Wrong dtype/geometry fails closed per block.
    assert!(store
        .load_chain(model_fp, env, &hashes, &PrefixLoadExpectation::new(PrefixKvDtype::F16))
        .unwrap()
        .is_empty());
    let wrong_stride = PrefixLoadExpectation { stride: Some(T_STRIDE as u32 + 1), ..expect };
    assert!(store.load_chain(model_fp, env, &hashes, &wrong_stride).unwrap().is_empty());
    // A missing first block yields an empty chain, never a partial one.
    std::fs::remove_file(store.block_path(model_fp, env, hashes[0])).unwrap();
    assert!(store.load_chain(model_fp, env, &hashes, &expect).unwrap().is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn background_writes_complete_and_chain_installs_like_exact_checkpoint() {
    let dir = t2_dir("bg");
    let store = DiskPrefixStore::new(&dir, 64 * 1024 * 1024).unwrap();
    let model_fp = 0xF00D;
    let env = ModelEnvFingerprint::compute(None, PrefixKvDtype::F32, 1, false, "t21");

    let pool_a = Arc::new(Mutex::new(KvBlockPool::new(32, T_HEADS, T_HEAD_DIM)));
    let mut cache_a = t2_make_cache(&pool_a);
    t2_append(&mut cache_a, 0, 2 * BLOCK_SIZE);
    let ckpt = t2_checkpoint(&cache_a, 2, model_fp, env);
    let th = hash_tokens_u64(&[1, 2, 3]);

    // A save never runs on the caller's thread.
    assert!(store.save_v3_async(th, ckpt.clone()).accepted(), "background save accepted");
    store.flush_background_writes();
    let expect = PrefixLoadExpectation::matching_geometry(
        PrefixKvDtype::F32,
        T_LAYERS as u32,
        BLOCK_SIZE as u32,
        T_STRIDE as u32,
    );
    assert_eq!(store.load_v3(model_fp, env, th, &expect).unwrap(), Some(ckpt));

    // Chain write through the same writer, then install into a fresh cache.
    let tokens: Vec<u32> = (0..(2 * BLOCK_SIZE) as u32).collect();
    let hashes = cumulative_block_hashes(&tokens, BLOCK_SIZE);
    let chain: Vec<(u64, PrefixBlockRecord)> = (0..2)
        .map(|b| {
            (
                hashes[b],
                PrefixBlockRecord::from_kv_block(
                    &cache_a,
                    cache_a.block_table_ids()[b],
                    BLOCK_SIZE,
                    T_LAYERS,
                    0,
                )
                .unwrap(),
            )
        })
        .collect();
    assert!(store.save_chain_async(model_fp, env, None, chain).accepted());
    store.flush_background_writes();

    let pool_b = Arc::new(Mutex::new(KvBlockPool::new(32, T_HEADS, T_HEAD_DIM)));
    let mut cache_b = t2_make_cache(&pool_b);
    let chain = store.load_chain(model_fp, env, &hashes, &expect).unwrap();
    let hydrate: Vec<(usize, usize)> = (0..T_LAYERS).map(|l| (l, T_STRIDE)).collect();
    let restored = install_block_chain(&chain, &mut cache_b, &pool_b, &hydrate, usize::MAX).unwrap();
    assert_eq!(restored, 2 * BLOCK_SIZE);
    for l in 0..T_LAYERS {
        let (k, v) = cache_b.gather_kv_f32(l, 2 * BLOCK_SIZE).unwrap();
        let (ka, va) = cache_a.gather_kv_f32(l, 2 * BLOCK_SIZE).unwrap();
        assert_eq!(k, ka, "layer {l} chain-installed K differs");
        assert_eq!(v, va, "layer {l} chain-installed V differs");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v3_tail_is_recorded_not_restored_and_recurrent_bytes_fail_closed() {
    let dir = t2_dir("tail");
    let store = DiskPrefixStore::new(&dir, 16 * 1024 * 1024).unwrap();
    let pool = Arc::new(Mutex::new(KvBlockPool::new(32, T_HEADS, T_HEAD_DIM)));
    let mut cache = t2_make_cache(&pool);
    t2_append(&mut cache, 0, 2 * BLOCK_SIZE);
    let env = ModelEnvFingerprint::compute(None, PrefixKvDtype::F32, 1, false, "t21");
    let mut ckpt = t2_checkpoint(&cache, 2, 0xF00D, env);
    // 40-token prompt: 2 full blocks + 8-token tail.
    ckpt.meta.prefix_len = 2 * BLOCK_SIZE + 8;
    ckpt.geometry.tail_valid_tokens = 8;
    let th = hash_tokens_u64(&[7, 7]);
    store.save_v3(th, &ckpt).expect("tail checkpoint saves");
    let expect = PrefixLoadExpectation::matching_geometry(
        PrefixKvDtype::F32,
        T_LAYERS as u32,
        BLOCK_SIZE as u32,
        T_STRIDE as u32,
    );
    let loaded = store.load_v3(0xF00D, env, th, &expect).unwrap().expect("load");
    assert_eq!(loaded.geometry.tail_valid_tokens, 8, "tail is recorded truthfully");
    let pool2 = Arc::new(Mutex::new(KvBlockPool::new(32, T_HEADS, T_HEAD_DIM)));
    let mut cache2 = t2_make_cache(&pool2);
    let restored = install_prefix_kv(&loaded, &mut cache2, &pool2, &[], usize::MAX).unwrap();
    assert_eq!(restored, 2 * BLOCK_SIZE, "tail is re-prefilled, never claimed");

    // This tier restores paged KV only: a record that claims recurrent state
    // must be refused, not installed as if the recurrence were restored.
    let mut gdn = ckpt.clone();
    gdn.meta.num_gdn_layers = 2;
    gdn.recurrent_bytes = vec![1u8; 8];
    assert!(!gdn.validate(), "recurrent bytes must fail validation");
    assert!(store.save_v3(th, &gdn).is_err(), "recurrent bytes must not be persisted as KV-only");
    let _ = std::fs::remove_dir_all(&dir);
}
