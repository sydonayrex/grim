//! L3 (moe-placement-adoption plan): hybrid-free prefix-cache TTFT gate.
//!
//! Real checkpoint, real engine, one GPU:
//! `models/Llama-3.2-1B-Instruct-Q4_1.gguf` - plain GQA (16 all-attention
//! layers, 8 KV heads, head_dim 64, no GDN/conv/MTP state), so the paged KV is
//! the complete model state and a radix prefix seed is sound without a
//! recurrent checkpoint.
//!
//! Geometry: ctx 1024, prefix 512 (32 blocks), 16 gated continuation positions
//! (513-528, 1-indexed) = the 16 rows a warm request computes after seeding.
//!
//! What this harness proves, in order:
//! 1. **validate()** - a checkpoint captured from the live session at depth
//!    512 (F32 KV pages, 16 attention layers, 0 recurrent layers) is accepted,
//!    survives a `DiskPrefixStore` save/load, and is still accepted.
//! 2. **Reuse** - 4 requests repeat the 512-token prefix; the pool is populated
//!    by a first request and admission is enabled; each of the 4 warm requests
//!    must report exactly 512 reused tokens.
//! 3. **Exactness** - the 16 gated rows are compared warm vs cold. The
//!    declared criterion: bitwise equality, or (fallback) per position
//!    KL(cold||warm) <= 1e-2 AND max-abs <= 1e-2 * max|cold| AND no HARD top-1
//!    flip. A top-1 flip whose cold top-1/top-2 margin is below that row's
//!    cross-arm max-abs is a near-tie (the house MTP convention) and is
//!    reported separately, never hidden: the strict top-1 count is printed
//!    too. The CPU logit oracle (`tests/radix_prefix_reuse.rs`) stays bitwise.
//!    An attribution probe repeats the tail with a chunked 512+16 cold prefill
//!    so both arms run M=16 and the reuse path can be judged bitwise.
//! 4. **Acceptance** - median warm TTFT must be at least 20% below median cold
//!    TTFT, with the noise floor max(1%, 3x MAD) recorded.
//!
//! Run (one GPU owner at a time):
//! `flock /tmp/grim-gpu.lock env GRIM_GPU_TEST=1 HIP_VISIBLE_DEVICES=0 \
//!  CARGO_TARGET_DIR=/drive/bigfast/grim/target \
//!  cargo test -p grim-engine --test prefix_ttft_gpu -- --nocapture --test-threads=1`

use std::path::Path;
use std::time::Instant;

use grim_engine::model_loader::load_model_from_gguf;
use grim_engine::{Engine, EngineConfig};
use grim_memory::{
    hash_tokens_u64, DiskPrefixStore, ModelEnvFingerprint, PrefixCheckpoint, PrefixCheckpointMeta,
    PrefixKvDtype, BLOCK_SIZE,
};
use grim_scheduler::Request;
use grim_tensor::Device;

/// The L3 tuple model: plain GQA, F32 paged KV, no recurrent layers.
const MODEL_REL: &str = "models/Llama-3.2-1B-Instruct-Q4_1.gguf";
/// Geometry from the plan: ctx 1024, prefix 512, 16 gated continuation rows.
const CTX: usize = 1024;
const PREFIX_LEN: usize = 512;
const CONT_LEN: usize = 16;
const PROMPT_LEN: usize = PREFIX_LEN + CONT_LEN;
/// First gated continuation row (0-indexed) of a full 528-token prefill.
const GATED: std::ops::Range<usize> = PREFIX_LEN..PREFIX_LEN + CONT_LEN;
/// Llama-3.2-1B geometry (GGUF metadata: head_count_kv=8, key_length=64).
const KV_HEADS: usize = 8;
const HEAD_DIM: usize = 64;
/// Requests measured per arm (the plan's 4 repeated-prefix requests).
const REQUESTS: usize = 4;
/// Pool blocks: two 33-block cached prefixes + one live 33-block request + slack,
/// so the attribution probe cannot evict the main prefix.
const POOL_BLOCKS: usize = 256;
/// Declared-a-priori fallback exactness bands (see the module doc).
const KL_MAX: f64 = 1e-2;
const REL_ABS_MAX: f32 = 1e-2;

fn workspace_path(rel: &str) -> std::path::PathBuf {
    let p = Path::new(rel);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");
    root.join(rel)
}

fn scratch_dir() -> std::path::PathBuf {
    std::env::var("GRIM_SCRATCH_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("l3-prefix-ttft-{}", std::process::id()))
}

/// Deterministic in-vocabulary tokens (ids below the 128256 vocab, above the
/// special-token range so no chat control id is involved).
fn tokens(seed: u64, len: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (1000 + (s % 120_000)) as u32
        })
        .collect()
}

fn prompt(prefix: &[u32], cont: &[u32]) -> Vec<u32> {
    let mut p = prefix.to_vec();
    p.extend_from_slice(cont);
    p
}

struct PrefillSample {
    logits: Vec<f32>,
    ttft_ms: f64,
    wall_ms: f64,
}

fn prefill_once(engine: &mut Engine, id: u64, prompt: Vec<u32>) -> PrefillSample {
    let prompt_len = prompt.len();
    engine.clear_latency_trace();
    engine
        .enqueue_request(Request {
            id,
            prompt_tokens: prompt_len,
            input_ids: Some(prompt),
            max_new_tokens: 0,
            ..Default::default()
        })
        .expect("enqueue");
    let t0 = Instant::now();
    engine.tick().expect("prefill tick");
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let logits = engine
        .last_outcome(id)
        .expect("prefill outcome")
        .logits
        .as_ref()
        .expect("prefill logits")
        .to_vec_f32()
        .expect("logits d2h");
    let ttft_ms = engine.last_ttft_ms().expect("engine recorded TTFT");
    PrefillSample {
        logits,
        ttft_ms,
        wall_ms,
    }
}

/// Pin both prefill knobs to `value`: no chunking beyond it, no self-tuning drift.
fn pin_knobs(engine: &mut Engine, value: usize) {
    for knob in [
        &mut engine.self_tuning_controller.max_batched_tokens,
        &mut engine.self_tuning_controller.chunked_prefill_size,
    ] {
        knob.floor = value as f64;
        knob.ceiling = value as f64;
        knob.current = value as f64;
    }
    engine.scheduler.max_batched_tokens = value;
    engine.scheduler.chunked_prefill_size = value;
}

/// Prefill across as many ticks as the scheduler chunks it into; returns the
/// LAST pass's logits (the tail pass). Used only by the attribution probe.
fn prefill_chunked(engine: &mut Engine, id: u64, prompt: Vec<u32>) -> PrefillSample {
    let prompt_len = prompt.len();
    engine.clear_latency_trace();
    engine
        .enqueue_request(Request {
            id,
            prompt_tokens: prompt_len,
            input_ids: Some(prompt),
            max_new_tokens: 0,
            ..Default::default()
        })
        .expect("enqueue");
    let t0 = Instant::now();
    let mut logits = Vec::new();
    for _ in 0..8 {
        engine.tick().expect("chunked tick");
        if let Some(outcome) = engine.last_outcome(id) {
            if let Some(l) = &outcome.logits {
                logits = l.to_vec_f32().expect("logits d2h");
            }
        }
        if engine.prefill_progress.get(&id).copied().unwrap_or(0) >= prompt_len {
            break;
        }
    }
    PrefillSample {
        logits,
        ttft_ms: engine.last_ttft_ms().unwrap_or(0.0),
        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

fn mad(v: &[f64]) -> f64 {
    let m = median(v);
    let devs: Vec<f64> = v.iter().map(|x| (x - m).abs()).collect();
    median(&devs)
}

/// A top-1 disagreement with the margins that explain it.
struct Flip {
    row: usize,
    cold_top1: usize,
    cold_margin: f32,
    warm_top1: usize,
    warm_margin: f32,
    row_abs: f32,
}

/// Per-position KL(cold||warm), top-1 agreement and max-abs, over `rows` rows.
struct RowDiff {
    worst_kl: f64,
    top1_agree: usize,
    worst_abs: f32,
    worst_rel: f32,
    bitwise: bool,
    flips: Vec<Flip>,
}

fn top1(row: &[f32]) -> (usize, f32, f32) {
    let mut best = (0usize, f32::NEG_INFINITY);
    let mut second = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best.1 {
            second = best.1;
            best = (i, v);
        } else if v > second {
            second = v;
        }
    }
    (best.0, best.1, best.1 - second)
}

fn is_near_tie(f: &Flip) -> bool {
    f.cold_margin < f.row_abs
}

fn diff_rows(cold: &[f32], warm: &[f32], rows: usize, vocab: usize) -> RowDiff {
    assert_eq!(cold.len(), rows * vocab);
    assert_eq!(warm.len(), rows * vocab);
    let mut d = RowDiff {
        worst_kl: 0.0,
        top1_agree: 0,
        worst_abs: 0.0,
        worst_rel: 0.0,
        bitwise: true,
        flips: Vec::new(),
    };
    for r in 0..rows {
        let c = &cold[r * vocab..(r + 1) * vocab];
        let w = &warm[r * vocab..(r + 1) * vocab];
        if c != w {
            d.bitwise = false;
        }
        let c_max = c.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let w_max = w.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let (mut c_sum, mut w_sum) = (0.0f64, 0.0f64);
        for &x in c {
            c_sum += ((x - c_max) as f64).exp();
        }
        for &x in w {
            w_sum += ((x - w_max) as f64).exp();
        }
        let mut kl = 0.0f64;
        let mut row_abs = 0.0f32;
        for (&cx, &wx) in c.iter().zip(w.iter()) {
            let p = ((cx - c_max) as f64).exp() / c_sum;
            let q = ((wx - w_max) as f64).exp() / w_sum;
            if p > 0.0 && q > 0.0 {
                kl += p * (p / q).ln();
            }
            let abs = (cx - wx).abs();
            row_abs = row_abs.max(abs);
            if abs > d.worst_abs {
                d.worst_abs = abs;
            }
            let rel = abs / c_max.abs().max(1e-6);
            if rel > d.worst_rel {
                d.worst_rel = rel;
            }
        }
        d.worst_kl = d.worst_kl.max(kl);
        let (c_arg, _, c_margin) = top1(c);
        let (w_arg, _, w_margin) = top1(w);
        if c_arg == w_arg {
            d.top1_agree += 1;
        } else {
            d.flips.push(Flip {
                row: r,
                cold_top1: c_arg,
                cold_margin: c_margin,
                warm_top1: w_arg,
                warm_margin: w_margin,
                row_abs,
            });
        }
    }
    d
}

#[test]
fn prefix_ttft_gpu_gate() {
    if std::env::var("GRIM_GPU_TEST")
        .map(|v| v != "1")
        .unwrap_or(true)
    {
        eprintln!("[test-skip] set GRIM_GPU_TEST=1 to run the L3 prefix-TTFT GPU gate");
        return;
    }
    let model_path = workspace_path(MODEL_REL);
    if !model_path.exists() {
        eprintln!("[test-skip] {} not present", model_path.display());
        return;
    }
    let model_path = model_path.to_string_lossy().into_owned();

    // ── Engine: real checkpoint on one GPU, geometry matching the model.
    let device = Device::Rocm(0);
    let model = load_model_from_gguf(&model_path, device.clone())
        .expect("load Llama-3.2-1B-Instruct-Q4_1");
    let mut engine = Engine::new(EngineConfig {
        max_batched_tokens: CTX,
        max_num_seqs: 8,
        block_pool_capacity: POOL_BLOCKS,
        num_kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        ..Default::default()
    });
    engine.register_model("llama", model);
    // Pin the self-tuning knobs: one prefill pass per prompt, no chunking.
    for knob in [
        &mut engine.self_tuning_controller.max_batched_tokens,
        &mut engine.self_tuning_controller.chunked_prefill_size,
    ] {
        knob.floor = CTX as f64;
        knob.ceiling = CTX as f64;
        knob.current = CTX as f64;
    }
    assert_eq!(
        engine.scheduler.admission.target_ttft_ms,
        engine.config.target_ttft_ms,
        "admission must be enabled on the measured engine"
    );
    assert!(engine.radix_enabled, "prefix admission must be enabled");

    let prefix = tokens(0xA11CE, PREFIX_LEN);
    let conts: Vec<Vec<u32>> = (0..REQUESTS as u64)
        .map(|i| tokens(0xB0B + i, CONT_LEN))
        .collect();

    // ── 1. Populate the pool and capture the depth-512 checkpoint.
    let populate = prefill_once(&mut engine, 1, prompt(&prefix, &conts[0]));
    assert_eq!(
        populate.logits.len(),
        PROMPT_LEN * 128_256,
        "the populate request must prefill all {PROMPT_LEN} tokens in one pass"
    );
    assert_eq!(
        engine.radix_cache_telemetry(),
        (1, 0, 0),
        "populate: one lookup, no hit yet"
    );

    let model_fp: u64 = 0x11AA_22BB_33CC_44DD;
    let env_hash = ModelEnvFingerprint::compute(
        Some(Path::new(&model_path)),
        PrefixKvDtype::F32,
        0,
        false,
        "l3-prefix-ttft",
    );
    let checkpoint = {
        let session = engine.sessions.get(&1).expect("populate session");
        let kv = session.kv_cache().expect("paged KV session");
        let table = session.block_table().expect("block table");
        let seeded_blocks = PREFIX_LEN / BLOCK_SIZE;
        assert!(table.len() >= seeded_blocks, "session must hold the prefix");
        let mut kv_bytes = Vec::new();
        for layer in 0..kv.num_layers() {
            for &b in &table[..seeded_blocks] {
                let (k, v) = kv
                    .layer_block_slice(layer, b as usize)
                    .expect("layer block slice");
                for &x in k.iter().chain(v.iter()) {
                    kv_bytes.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        PrefixCheckpoint {
            meta: PrefixCheckpointMeta {
                model_fingerprint: model_fp,
                env_hash,
                kv_dtype: PrefixKvDtype::F32,
                prefix_len: PREFIX_LEN,
                num_attn_layers: kv.num_layers() as u32,
                num_gdn_layers: 0,
            },
            kv_bytes,
            recurrent_bytes: Vec::new(),
        }
    };
    // THE validate() PROOF: the real Llama checkpoint is accepted.
    checkpoint
        .validate()
        .unwrap_or_else(|r| panic!("validate() rejected the Llama checkpoint: {r}"));
    eprintln!(
        "[l3] validate(): ACCEPT (kv_dtype={:?}, attn_layers={}, gdn_layers={}, kv_bytes={})",
        checkpoint.meta.kv_dtype,
        checkpoint.meta.num_attn_layers,
        checkpoint.meta.num_gdn_layers,
        checkpoint.kv_bytes.len()
    );

    // … and it still holds after a disk roundtrip.
    let dir = scratch_dir();
    let _ = std::fs::remove_dir_all(&dir);
    let store = DiskPrefixStore::open_or_disable(&dir, 256 * 1024 * 1024).expect("prefix store");
    let token_hash = hash_tokens_u64(&prefix);
    let t_restore = Instant::now();
    store.save(token_hash, &checkpoint).expect("save checkpoint");
    let reloaded = store
        .load_with_env(model_fp, env_hash, token_hash)
        .expect("load checkpoint")
        .expect("checkpoint present");
    let restore_ms = t_restore.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(reloaded.kv_bytes, checkpoint.kv_bytes, "bytes must roundtrip");
    reloaded
        .validate()
        .unwrap_or_else(|r| panic!("validate() rejected the reloaded checkpoint: {r}"));
    eprintln!("[l3] validate(): ACCEPT after disk roundtrip ({restore_ms:.1} ms)");
    engine.finish_request(1);

    // ── 2. Warmups (untimed): stabilise clocks, lazy allocations and the
    // prefix-seed path before either arm is measured.
    engine.radix_enabled = false;
    prefill_once(&mut engine, 50, prompt(&prefix, &conts[0]));
    engine.finish_request(50);
    engine.radix_enabled = true;
    prefill_once(&mut engine, 51, prompt(&prefix, &conts[0]));
    engine.finish_request(51);

    // ── 3. Paired arms, alternating: cold (cache not consulted) then warm
    // (prefix admitted from the pool) on the SAME prompt.
    let mut cold = Vec::new();
    let mut warm = Vec::new();
    let hits_before = engine.radix_cache_telemetry();
    for (i, cont) in conts.iter().enumerate() {
        engine.radix_enabled = false;
        let c = prefill_once(&mut engine, 100 + i as u64, prompt(&prefix, cont));
        assert_eq!(c.logits.len(), PROMPT_LEN * 128_256);
        engine.finish_request(100 + i as u64);

        engine.radix_enabled = true;
        let w = prefill_once(&mut engine, 200 + i as u64, prompt(&prefix, cont));
        let (_, hits, reused) = engine.radix_cache_telemetry();
        assert_eq!(
            hits,
            hits_before.1 + i as u64 + 1,
            "request {i} must consume the prefix"
        );
        assert_eq!(
            reused,
            hits_before.2 + ((i as u64 + 1) * PREFIX_LEN as u64),
            "request {i} must reuse exactly {PREFIX_LEN} tokens"
        );
        // The warm pass computes only the 16 continuation rows.
        assert_eq!(w.logits.len(), CONT_LEN * 128_256, "warm pass must be 16 rows");
        engine.finish_request(200 + i as u64);
        cold.push(c);
        warm.push(w);
    }

    // ── 4. Repeatability: the same prompt twice per arm. A run-to-run flip
    // here would mean exactness is limited by the engine, not by prefix reuse.
    engine.radix_enabled = false;
    let cold_rep = prefill_once(&mut engine, 150, prompt(&prefix, &conts[0]));
    engine.finish_request(150);
    engine.radix_enabled = true;
    let warm_rep = prefill_once(&mut engine, 250, prompt(&prefix, &conts[0]));
    engine.finish_request(250);
    let cold_repeat_bitwise =
        cold_rep.logits == cold[0].logits;
    let warm_repeat_bitwise =
        warm_rep.logits == warm[0].logits;
    eprintln!(
        "[l3] repeatability: cold_bitwise={cold_repeat_bitwise} warm_bitwise={warm_repeat_bitwise}"
    );

    // ── 5. Exactness of the 16 gated rows, warm vs cold.
    let vocab = 128_256;
    let mut all_exact = true;
    let mut all_bitwise = true;
    for (i, (c, w)) in cold.iter().zip(warm.iter()).enumerate() {
        let cold_rows = &c.logits[GATED.start * vocab..GATED.end * vocab];
        let d = diff_rows(cold_rows, &w.logits, CONT_LEN, vocab);
        // A top-1 flip is a NEAR-TIE when the cold top-1/top-2 gap is smaller
        // than that row's cross-arm max-abs: the ranking difference is below
        // the numerical difference that produced it. House MTP soak gates
        // count near-ties separately from hard divergences for the same
        // reason; the strict count is printed either way.
        let hard_flips = d.flips.iter().filter(|f| f.cold_margin >= f.row_abs).count();
        let exact = d.bitwise
            || (d.worst_kl <= KL_MAX && d.worst_rel <= REL_ABS_MAX && hard_flips == 0);
        all_bitwise &= d.bitwise;
        all_exact &= exact;
        eprintln!(
            "[l3] pair {i}: bitwise={} worst_kl={:.3e} top1={}/{} near_ties={} hard_flips={} max_abs={:.3e} rel={:.3e} exact={}",
            d.bitwise,
            d.worst_kl,
            d.top1_agree,
            CONT_LEN,
            d.flips.len() - hard_flips,
            hard_flips,
            d.worst_abs,
            d.worst_rel,
            exact
        );
        for flip in &d.flips {
            eprintln!(
                "[l3]   top1 flip at gated row {}: cold {}(margin {:.3e}) warm {}(margin {:.3e}) row max_abs={:.3e} near_tie={}",
                flip.row,
                flip.cold_top1,
                flip.cold_margin,
                flip.warm_top1,
                flip.warm_margin,
                flip.row_abs,
                is_near_tie(flip)
            );
        }
    }

    // ── 5b. Attribution probe: is the residual difference the 16-row kernel
    // shape, or the seeded KV itself? Re-run with a chunked 512+16 prefill so
    // the COLD tail pass also has M=16 (and the populate's first pass M=512):
    // if the warm tail matches that cold tail bitwise, prefix reuse is exact
    // and the single-pass residual is M-shape dispatch noise.
    let prefix2 = tokens(0xF00D, PREFIX_LEN);
    let cont2 = tokens(0xCAFE, CONT_LEN);
    pin_knobs(&mut engine, 512);
    engine.radix_enabled = true;
    prefill_chunked(&mut engine, 300, prompt(&prefix2, &cont2));
    engine.finish_request(300);
    engine.radix_enabled = false;
    let probe_cold = prefill_chunked(&mut engine, 301, prompt(&prefix2, &cont2));
    engine.finish_request(301);
    engine.radix_enabled = true;
    let probe_warm = prefill_chunked(&mut engine, 302, prompt(&prefix2, &cont2));
    engine.finish_request(302);
    pin_knobs(&mut engine, CTX);
    assert_eq!(probe_cold.logits.len(), CONT_LEN * 128_256);
    assert_eq!(probe_warm.logits.len(), CONT_LEN * 128_256);
    let probe = diff_rows(&probe_cold.logits, &probe_warm.logits, CONT_LEN, vocab);
    eprintln!(
        "[l3] probe (M=16 tail both arms): bitwise={} worst_kl={:.3e} top1={}/{} max_abs={:.3e} rel={:.3e}",
        probe.bitwise, probe.worst_kl, probe.top1_agree, CONT_LEN, probe.worst_abs, probe.worst_rel
    );

    // ── 6. TTFT acceptance: warm >= 20% below cold, beyond max(1%, 3xMAD).
    let cold_ms: Vec<f64> = cold.iter().map(|s| s.ttft_ms).collect();
    let warm_ms: Vec<f64> = warm.iter().map(|s| s.ttft_ms).collect();
    let cold_med = median(&cold_ms);
    let warm_med = median(&warm_ms);
    let noise_ms = (0.01 * cold_med).max(3.0 * mad(&cold_ms));
    let drop = (cold_med - warm_med) / cold_med;
    let (_, hits, reused) = engine.radix_cache_telemetry();
    let (lookups, _, _) = engine.radix_cache_telemetry();
    let (used_bytes, total_bytes, used_blocks, total_blocks) = engine.kv_cache_telemetry();
    eprintln!(
        "[l3] TTFT cold_med={cold_med:.2} ms warm_med={warm_med:.2} ms drop={:.1}% noise_floor={noise_ms:.2} ms",
        drop * 100.0
    );
    eprintln!("[l3] cold={cold_ms:?} warm={warm_ms:?}");
    eprintln!(
        "[l3] diagnostics: hit_rate={:.2} ({hits}/{lookups} requests, {reused} tokens) pool_occupancy={:.3} ({used_blocks}/{total_blocks} blocks, {} / {} B) restore_ms={restore_ms:.2}",
        hits as f64 / lookups.max(1) as f64,
        used_blocks as f64 / total_blocks.max(1) as f64,
        used_bytes,
        total_bytes,
    );
    eprintln!(
        "[l3] warm wall_ms={:?} cold wall_ms={:?}",
        warm.iter().map(|s| s.wall_ms).collect::<Vec<_>>(),
        cold.iter().map(|s| s.wall_ms).collect::<Vec<_>>()
    );

    assert!(
        all_exact,
        "the 16 gated rows must match warm vs cold (bitwise, or the declared KL/top-1/max-abs bands); bitwise={all_bitwise}"
    );
    assert!(
        drop >= 0.20,
        "warm TTFT must be >=20% below cold: cold_med={cold_med:.2} ms warm_med={warm_med:.2} ms drop={:.1}%",
        drop * 100.0
    );
    assert!(
        cold_med - warm_med > noise_ms,
        "TTFT gain {:.2} ms must exceed the noise floor {noise_ms:.2} ms",
        cold_med - warm_med
    );

    let _ = std::fs::remove_dir_all(&dir);
}
