//! End-to-end forward smoke test on the real Qwen4-35B-A3B checkpoint.
//!
//! Loads four real layers (GDN + full attention), the tokenizer from the GGUF,
//! and the 21.76 GB n-gram/PLE table (offloaded, never materialized), then runs
//! a short prefill and one decode step. This is the first integration gate that
//! exercises embedding -> PLE -> HC streams -> GDN/QSA -> MoE -> head on real
//! weights; it asserts the logits are finite and the greedy token is in range,
//! not numerical parity (that comes from the HF-reference oracle).

use std::path::Path;

use grim_core::hyperparams::MetadataLookup;
use grim_core::model::CausalLm;
use grim_format::tprov::SplitGgufProvider;
use grim_models_transformer::qwen4exp_flash_next::{Qwen38FlashNext, Qwen38FlashNextConfig};
use grim_nn::WeightSource;
use grim_tensor::{Device, Shape};

const MAIN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../models/Qwen4MoE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
);

struct ProviderLookup<'a>(&'a SplitGgufProvider);

impl MetadataLookup for ProviderLookup<'_> {
    fn get_str(&self, key: &str) -> Option<String> {
        self.0.metadata(key)?.as_str().map(|s| s.to_string())
    }
    fn get_u32(&self, key: &str) -> Option<u32> {
        self.0.metadata(key)?.as_u32()
    }
    fn get_f32(&self, key: &str) -> Option<f32> {
        self.0.metadata(key)?.as_f32()
    }
    fn get_array_len(&self, key: &str) -> Option<usize> {
        self.0.metadata(key)?.as_array().map(|a| a.len())
    }
    fn get_u32_array(&self, key: &str) -> Option<Vec<u32>> {
        self.0.metadata(key)?.as_u32_array()
    }
    fn get_i32_array(&self, key: &str) -> Option<Vec<i32>> {
        self.0.metadata(key)?.as_i32_array()
    }
    fn get_u64_array(&self, key: &str) -> Option<Vec<u64>> {
        let arr = self.0.metadata(key)?.as_array()?;
        arr.iter()
            .map(|v| match v {
                grim_format::gguf::GgufValue::Uint64(x) => Some(*x),
                grim_format::gguf::GgufValue::Uint32(x) => Some(*x as u64),
                _ => None,
            })
            .collect()
    }
    fn get_bool_array(&self, key: &str) -> Option<Vec<bool>> {
        let arr = self.0.metadata(key)?.as_array()?;
        arr.iter().map(|v| v.as_bool()).collect()
    }
}

#[test]
fn qwen4moe_forward_runs_end_to_end_on_real_layers() {
    if !Path::new(MAIN).exists() {
        eprintln!("skipping: Qwen4MoE checkpoint not present");
        return;
    }
    let provider = SplitGgufProvider::open(MAIN).expect("open split checkpoint");
    let lookup = ProviderLookup(&provider);
    let mut cfg = Qwen38FlashNextConfig::from_qwen4exp_metadata(&lookup);
    cfg.num_layers = 4;

    let tok = provider.tokenizer().expect("tokenizer from GGUF");
    let prompt_ids = tok.encode("Hello");
    assert!(!prompt_ids.is_empty());

    let ws = WeightSource::root(&provider, Device::Cpu);
    let model = Qwen38FlashNext::load(Device::Cpu, &ws, cfg).expect("real layers must load");
    let mut session = model.new_session();

    // Prefill the prompt in one pass.
    let ids = grim_backend_cpu::cpu_tensor(
        prompt_ids.iter().map(|t| *t as f32).collect(),
        Shape::new(vec![prompt_ids.len()]),
    );
    let pos = grim_backend_cpu::cpu_tensor(
        (0..prompt_ids.len()).map(|i| i as f32).collect(),
        Shape::new(vec![prompt_ids.len()]),
    );
    let logits = model
        .forward(session.as_mut(), &ids, &pos, &[])
        .expect("prefill forward");
    let vocab = logits.shape().dims()[logits.shape().dims().len() - 1];
    let vals = logits.to_vec_f32().expect("logits to host");
    assert!(
        vals.iter().all(|v| v.is_finite()),
        "prefill logits must be finite"
    );
    assert_eq!(vals.len() % vocab, 0);
    let last = &vals[vals.len() - vocab..];
    let argmax = last
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap();
    assert!(argmax < 248_320, "greedy token {argmax} out of vocab");

    // One decode step continues the recurrent state.
    let next = argmax as u32;
    let ids = grim_backend_cpu::cpu_tensor(vec![next as f32], Shape::new(vec![1]));
    let pos = grim_backend_cpu::cpu_tensor(
        vec![prompt_ids.len() as f32],
        Shape::new(vec![1]),
    );
    let logits = model
        .forward(session.as_mut(), &ids, &pos, &[])
        .expect("decode forward");
    let vals = logits.to_vec_f32().expect("decode logits to host");
    assert!(
        vals.iter().all(|v| v.is_finite()),
        "decode logits must be finite"
    );
}

/// Full-depth greedy generation on the real checkpoint. Slow on CPU, so
/// ignored by default; run with `--ignored --nocapture` to read the sample.
#[test]
#[ignore = "full 40-layer CPU generation takes minutes"]
fn qwen4moe_full_depth_greedy_generates_text() {
    if !Path::new(MAIN).exists() {
        eprintln!("skipping: Qwen4MoE checkpoint not present");
        return;
    }
    let provider = SplitGgufProvider::open(MAIN).expect("open split checkpoint");
    let lookup = ProviderLookup(&provider);
    let cfg = Qwen38FlashNextConfig::from_qwen4exp_metadata(&lookup);
    let tok = provider.tokenizer().expect("tokenizer from GGUF");
    let ws = WeightSource::root(&provider, Device::Cpu);
    let model = Qwen38FlashNext::load(Device::Cpu, &ws, cfg).expect("full model must load");
    let mut session = model.new_session();

    let prompt = "The capital of France is";
    let mut ids: Vec<u32> = tok.encode(prompt);
    let mut out_ids: Vec<u32> = Vec::new();
    let mut logits = model
        .forward(
            session.as_mut(),
            &grim_backend_cpu::cpu_tensor(
                ids.iter().map(|t| *t as f32).collect(),
                Shape::new(vec![ids.len()]),
            ),
            &grim_backend_cpu::cpu_tensor(
                (0..ids.len()).map(|i| i as f32).collect(),
                Shape::new(vec![ids.len()]),
            ),
            &[],
        )
        .expect("prefill");
    let vocab = logits.shape().dims()[logits.shape().dims().len() - 1];
    for step in 0..12 {
        let v = logits.to_vec_f32().expect("logits");
        let last = &v[v.len() - vocab..];
        let next = last
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap();
        out_ids.push(next);
        ids.push(next);
        let pos = ids.len() - 1;
        logits = model
            .forward(
                session.as_mut(),
                &grim_backend_cpu::cpu_tensor(vec![next as f32], Shape::new(vec![1])),
                &grim_backend_cpu::cpu_tensor(vec![pos as f32], Shape::new(vec![1])),
                &[],
            )
            .expect("decode");
        eprintln!("[gen {step}] id={next} text={:?}", tok.decode(&out_ids));
    }
    let text = tok.decode(&out_ids);
    eprintln!("[full-depth generation] {prompt} -> {text:?}");
    assert!(!text.trim().is_empty(), "generation produced no text");
}

/// The vision tower's real output spliced into the real text model.
///
/// This is the vision-to-text seam: a 32x32 image encoded by the mmproj tower
/// becomes one 2048-wide row, which replaces the `<|image_pad|>` token in the
/// text embeddings. The forward must run and must differ from the same prompt
/// with the image token left as an ordinary vocabulary embedding.
#[test]
fn qwen4moe_image_embedding_splice_changes_the_forward() {
    if !Path::new(MAIN).exists() {
        eprintln!("skipping: Qwen4MoE checkpoint not present");
        return;
    }
    let Some(mmproj) = Qwen38FlashNext::discover_mmproj(MAIN) else {
        // Distinguish "no mmproj beside the checkpoint" from "discovery
        // regressed": if the file exists, returning None is a failure.
        // Same predicate discovery uses: a file that really declares
        // general.type = mmproj. A stray or corrupt file named mmproj-*.gguf
        // is correctly skipped and must not fail this test.
        let any_mmproj = std::fs::read_dir(Path::new(MAIN).parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .any(|e| Qwen38FlashNext::is_mmproj_candidate(&e.path()));
        assert!(!any_mmproj, "an mmproj GGUF exists but discovery did not find it");
        eprintln!("skipping: no sibling mmproj GGUF");
        return;
    };
    let provider = SplitGgufProvider::open(MAIN).expect("open split checkpoint");
    let lookup = ProviderLookup(&provider);
    let mut cfg = Qwen38FlashNextConfig::from_qwen4exp_metadata(&lookup);
    cfg.num_layers = 4;
    let image_token_id = cfg
        .ple_image_token_id
        .expect("checkpoint declares an image token id");
    let hidden = cfg.hidden_size;
    let tok = provider.tokenizer().expect("tokenizer from GGUF");

    let ws = WeightSource::root(&provider, Device::Cpu);
    let mut model =
        Qwen38FlashNext::load(Device::Cpu, &ws, cfg.clone()).expect("real layers must load");
    // Pair the separate mmproj artifact with the text checkpoint.
    model
        .attach_vision(mmproj.to_str().unwrap())
        .expect("attach the vision tower");
    assert!(model.vision.is_some(), "tower attached");

    // Full chain: decoded RGB -> smart resize -> normalize -> tower -> rows.
    // A 32x32 image with a 32x32 pixel floor stays one merged token.
    let rgb = grim_models_vision::qwen4_preprocess::RgbImage {
        data: (0..32 * 32 * 3).map(|i| (i % 251) as u8).collect(),
        height: 32,
        width: 32,
    };
    let (image_emb, geom) = model
        .encode_image(&rgb, 32 * 32, 16_777_216)
        .expect("encode image");
    assert_eq!(geom.tokens, 1, "32x32 image is one merged token");
    assert_eq!(image_emb.len(), hidden, "tower projects into the text width");

    let mut ids = tok.encode("Hello");
    ids.push(image_token_id);
    ids.extend(tok.encode(" world"));
    let ids_t = grim_backend_cpu::cpu_tensor(
        ids.iter().map(|t| *t as f32).collect(),
        Shape::new(vec![ids.len()]),
    );
    let pos_t = grim_backend_cpu::cpu_tensor(
        (0..ids.len()).map(|i| i as f32).collect(),
        Shape::new(vec![ids.len()]),
    );

    let mut s_img = model.new_session();
    let with_img = model
        .forward_with_image_embeds(s_img.as_mut(), &ids_t, &pos_t, &[], &[image_emb])
        .expect("spliced forward")
        .to_vec_f32()
        .expect("logits");

    let mut s_txt = model.new_session();
    let without = model
        .forward(s_txt.as_mut(), &ids_t, &pos_t, &[])
        .expect("plain forward")
        .to_vec_f32()
        .expect("logits");

    assert!(with_img.iter().all(|v| v.is_finite()));
    let max_diff = with_img
        .iter()
        .zip(without.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-4,
        "the spliced image row must change the forward (max diff {max_diff})"
    );
}

/// The MTP draft head loads from the real `blk.40` + `nextn.*` tensors.
///
/// Reference: vLLM `qwen4_exp/amd/mtp.py`; the fusion is
/// `e = fc_embedding(enorm(embed))`, `hn = fc_hidden(hnorm(wide))`,
/// `x = e + hn` per stream.
#[test]
fn qwen4moe_mtp_head_loads_and_fuses() {
    use grim_models_transformer::qwen4_mtp::Qwen4MtpHead;
    use grim_nn::TensorParallelConfig;

    if !Path::new(MAIN).exists() {
        eprintln!("skipping: Qwen4MoE checkpoint not present");
        return;
    }
    let provider = SplitGgufProvider::open(MAIN).expect("open split checkpoint");
    let lookup = ProviderLookup(&provider);
    let cfg = Qwen38FlashNextConfig::from_qwen4exp_metadata(&lookup);
    assert_eq!(cfg.mtp_layer_index(), Some(40));

    let ws = WeightSource::root(&provider, Device::Cpu);
    let head = Qwen4MtpHead::load(&ws, &cfg, TensorParallelConfig::default())
        .expect("MTP head loads from blk.40 + nextn.*");
    assert_eq!(head.hc_count, cfg.hc_count);
    assert_eq!(head.hidden_size, cfg.hidden_size);

    // Fusion runs and lands one hidden-wide row per HC stream.
    let tok_emb = grim_nn::Linear::load_shape(
        &ws.scoped("token_embd"),
        [cfg.hidden_size, cfg.vocab_size],
    )
    .expect("token embedding");
    let ids = [5u32, 9, 3];
    let embed = grim_nn::modules::embedding_gather_on_device(
        &tok_emb.weight,
        &ids,
        ids.len(),
        cfg.hidden_size,
    )
    .expect("embedding gather");
    let wide = grim_backend_cpu::cpu_tensor(
        vec![0.1f32; 3 * cfg.hc_count * cfg.hidden_size],
        Shape::new(vec![3, cfg.hc_count * cfg.hidden_size]),
    );
    let fused = head.fuse(&embed, &wide).expect("fusion");
    assert_eq!(
        fused.shape().dims(),
        &[3, cfg.hc_count * cfg.hidden_size]
    );
    assert!(fused.to_vec_f32().unwrap().iter().all(|v| v.is_finite()));

    // One full draft step: fuse -> blk.40 layer -> hc_head mixer split.
    let mut gdn_cache = grim_models_transformer::qwen4exp_gdn::Qwen38GdnCache::default();
    let mut qsa_keys = Vec::new();
    let mut kv_k = Vec::new();
    let mut kv_v = Vec::new();
    let pos: Vec<u32> = (0..3).collect();
    let (sample, multi) = head
        .draft_step(
            &embed,
            &wide,
            &pos,
            &cfg,
            &mut gdn_cache,
            &mut qsa_keys,
            &mut kv_k,
            &mut kv_v,
            None,
        )
        .expect("draft step");
    assert_eq!(sample.shape().dims(), &[3, cfg.hidden_size]);
    assert_eq!(
        multi.shape().dims(),
        &[3, cfg.hc_count * cfg.hidden_size]
    );
    assert!(sample
        .to_vec_f32()
        .unwrap()
        .iter()
        .all(|v| v.is_finite()));
}

/// The MTP draft runs through the `MtpDepthProvider` adapter and keeps its
/// own K/V history in a dedicated session slot.
#[test]
fn qwen4moe_mtp_provider_drafts_a_token() {
    use grim_core::session::{Session, SessionT};
    use grim_models_transformer::native_mtp::MtpDepthProvider;
    use grim_models_transformer::qwen4_mtp::Qwen4MtpProvider;
    use grim_nn::TensorParallelConfig;

    if !Path::new(MAIN).exists() {
        eprintln!("skipping: Qwen4MoE checkpoint not present");
        return;
    }
    let provider = SplitGgufProvider::open(MAIN).expect("open split checkpoint");
    let lookup = ProviderLookup(&provider);
    let cfg = Qwen38FlashNextConfig::from_qwen4exp_metadata(&lookup);
    let ws = WeightSource::root(&provider, Device::Cpu);

    // A cheap trunk stand-in: the provider only delegates to it. PLE is
    // cleared first - `random` would materialize the whole n-gram table in f32.
    let base = std::sync::Arc::new(Qwen38FlashNext::random(Device::Cpu, {
        let mut c = cfg.clone();
        c.ngram_vocab_size = None;
        c.ngram_dim = None;
        c
    }));
    let _ = base.new_session();

    // PROVISIONAL 2026-12-23: default-on by owner order; gate evidence pending.
    // The draft gate is now a KILL SWITCH: default ON, `GRIM_FLASH_MTP=0` disables.
    let draft_unset = temp_env::with_var_unset("GRIM_FLASH_MTP", || {
        Qwen4MtpProvider::maybe_load(&ws, &cfg, TensorParallelConfig::default(), base.clone())
    })
    .expect("MTP provider loads")
    .expect("the gate defaults ON: unset loads the draft path");
    drop(draft_unset);
    let disabled = temp_env::with_var("GRIM_FLASH_MTP", Some("0"), || {
        Qwen4MtpProvider::maybe_load(&ws, &cfg, TensorParallelConfig::default(), base.clone())
    })
    .expect("MTP provider loads");
    assert!(
        disabled.is_none(),
        "GRIM_FLASH_MTP=0 must disable the draft path"
    );
    let draft = temp_env::with_var("GRIM_FLASH_MTP", Some("1"), || {
        Qwen4MtpProvider::maybe_load(&ws, &cfg, TensorParallelConfig::default(), base)
    })
    .expect("MTP provider loads")
    .expect("the flag keeps the draft path enabled");

    // `MtpProviderAdapter` requires exactly this trait combination.
    fn assert_spec_path<M>(_m: &M)
    where
        M: grim_core::model::CausalLm
            + grim_models_transformer::native_mtp::MtpDepthProvider
            + 'static,
    {
    }
    assert_spec_path(&draft);
    // Delegation is real, not just a bound: the provider serves a session.
    let _ = draft.new_session();
    assert_eq!(draft.mtp_depth(), 2.min(grim_models_transformer::native_mtp::MTP_MAX_DRAFT_DEPTH));

    let mut session = Session::new(Device::Cpu);
    let wide = grim_backend_cpu::cpu_tensor(
        vec![0.05f32; cfg.hc_count * cfg.hidden_size],
        Shape::new(vec![1, cfg.hc_count * cfg.hidden_size]),
    );
    session.set_last_wide_hidden_state(wide);
    let base = grim_backend_cpu::cpu_tensor(
        vec![0.0f32; cfg.vocab_size],
        Shape::new(vec![cfg.vocab_size]),
    );
    let tok = draft
        .predict_mtp_tokens_after_forward(&mut session, &base)
        .expect("draft step");
    assert_eq!(tok.len(), 1);
    assert!((tok[0] as usize) < cfg.vocab_size);

    // The draft layer's K/V history lives in the slot after the trunk.
    let state = session.model_state_mut().expect("draft state stored");
    let st = state
        .downcast_mut::<grim_models_transformer::qwen4exp_flash_next::Qwen38GdnSession>()
        .expect("Qwen4 session state");
    assert_eq!(st.kv_k.len(), cfg.num_layers + 1);
    assert!(!st.kv_k[cfg.num_layers].is_empty(), "draft KV history advanced");
}

/// B2/T8 GPU gate (`#[ignore]`d for CPU-only runs): the Qwen4 MTP draft on a
/// ROCm-resident trunk must keep the wide hidden and the fused draft input on
/// the device - zero counted host copies (`QWEN4_MTP_DRAFT_HOST_COPIES`) - and
/// the eager `rollback_draft_slot_to_accepted` must shrink the draft slot back
/// to the mark. Compile-checked without a GPU; RUN in the next GPU pass.
#[test]
#[ignore = "requires the Qwen4MoE checkpoint on a live ROCm device"]
fn qwen4_mtp_draft_on_device_makes_no_host_copy() {
    use grim_core::session::{Session, SessionT};
    use grim_models_transformer::native_mtp::MtpDepthProvider;
    use grim_models_transformer::qwen4_mtp::{
        Qwen4MtpProvider, QWEN4_MTP_DRAFT_HOST_COPIES,
    };
    use grim_nn::TensorParallelConfig;
    use std::sync::atomic::Ordering::Relaxed;

    if !Path::new(MAIN).exists() {
        eprintln!("skipping: Qwen4MoE checkpoint not present");
        return;
    }
    let provider = SplitGgufProvider::open(MAIN).expect("open split checkpoint");
    let lookup = ProviderLookup(&provider);
    let cfg = Qwen38FlashNextConfig::from_qwen4exp_metadata(&lookup);
    let ws = WeightSource::root(&provider, Device::Rocm(0));
    let base = std::sync::Arc::new(Qwen38FlashNext::random(Device::Rocm(0), {
        let mut c = cfg.clone();
        c.ngram_vocab_size = None;
        c.ngram_dim = None;
        c
    }));
    let _ = base.new_session();
    let draft = Qwen4MtpProvider::load(&ws, &cfg, TensorParallelConfig::default(), base)
        .expect("MTP provider loads on the device");

    let before = QWEN4_MTP_DRAFT_HOST_COPIES.load(Relaxed);
    let mut session = Session::new(Device::Rocm(0));
    let wide_dev = grim_nn::modules::move_to_device(
        &grim_backend_cpu::cpu_tensor(
            vec![0.05f32; cfg.hc_count * cfg.hidden_size],
            Shape::new(vec![1, cfg.hc_count * cfg.hidden_size]),
        ),
        &Device::Rocm(0),
    )
    .expect("wide hidden on device");
    session.set_last_wide_hidden_state(wide_dev);
    let base_logits = grim_nn::modules::move_to_device(
        &grim_backend_cpu::cpu_tensor(
            vec![0.0f32; cfg.vocab_size],
            Shape::new(vec![cfg.vocab_size]),
        ),
        &Device::Rocm(0),
    )
    .expect("base logits on device");
    let _tok = draft
        .predict_mtp_tokens_after_forward(&mut session, &base_logits)
        .expect("draft step on device");
    let after = QWEN4_MTP_DRAFT_HOST_COPIES.load(Relaxed);
    assert_eq!(
        after, before,
        "the device draft route must not round-trip the wide hidden or the fused input"
    );

    // Eager rollback: a rejected window (0 accepted) restores the slot to the
    // mark; the ghost rows the lazy path used to leave are gone immediately.
    let base_pos = session.current_pos() as u32;
    let rolled = draft
        .rollback_draft_slot_to_accepted(&mut session, base_pos, 0)
        .expect("rollback");
    assert!(rolled, "a rejected draft must restore the slot eagerly");
    let st = session
        .model_state_mut()
        .expect("draft state stored")
        .downcast_mut::<grim_models_transformer::qwen4exp_flash_next::Qwen38GdnSession>()
        .expect("Qwen4 session state");
    assert!(
        st.draft_slot_mark.is_none(),
        "the mark is consumed by the eager rollback"
    );
}
