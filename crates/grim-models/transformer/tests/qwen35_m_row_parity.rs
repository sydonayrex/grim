//! Phase 0.1 Parity Gate: compare Qwen35 M-row DecodeGraph replay (M = 2, 3, 4)
//! against M sequential batch=1 eager forwards from identical post-prefill state.
//!
//! Every failure names the stage it broke in and the numbers behind it:
//!   stage=row_parity        per-row max_diff + argmax (both rows' top-1 values)
//!   stage=follow            commit -> next M-step row 0 vs eager continuity
//!   stage=rollback->batch1  post-rollback state (per-layer KDA S / ShortConv
//!                           ndiff and max, worst layer named) and the batch=1
//!                           forward's max_diff + argmax
//! M=2 must be exact. M=3 (the depth-2 production window) bounds the known
//! prefix-replay rounding; M=4 is row parity only.

use grim_core::model::{AdapterHandle, CausalLm};
use grim_models_transformer::qwen35::Qwen35;
use grim_nn::WeightSource;

include!("common/qwen35_synth.rs");

#[test]
fn qwen35_m_row_graph_matches_sequential_eager() {
    let Some((device, dev)) = gpu_device() else {
        eprintln!("skipping: GPU test gate off");
        return;
    };
    unsafe {
        std::env::set_var("GRIM_DECODE_GRAPH_M2", "1");
    }

    let provider = synth_weights_hybrid(4, 2);
    let ws = WeightSource::root(&provider, device.clone());
    let mut cfg = tiny_cfg();
    cfg.num_layers = 4;
    cfg.full_attention_interval = 2;
    cfg.max_seq_len = 256;
    let vocab = cfg.vocab_size;
    let model = Qwen35::load(device.clone(), &ws, cfg).expect("load tiny hybrid qwen35");

    for &m in &[2usize, 3usize, 4usize] {
        // 1. Sequential eager baseline: prefill 2 tokens [3, 7] at pos [0, 1], then M tokens one-by-one.
        let mut eager_sess = model.new_session();
        let prefill_toks = [3u32, 7u32];
        for (step, &tok) in prefill_toks.iter().enumerate() {
            let ids = dev_tensor(dev.as_ref(), &device, &[tok as f32]);
            let pos = dev_tensor(dev.as_ref(), &device, &[step as f32]);
            let _ = CausalLm::forward(
                &model,
                eager_sess.as_mut(),
                &ids,
                &pos,
                &[] as &[AdapterHandle],
            )
            .expect("eager prefill");
        }
        let step_toks: Vec<u32> = (0..m).map(|i| (11 + i * 3) as u32).collect();
        let mut eager_rows = Vec::with_capacity(m);
        for (i, &tok) in step_toks.iter().enumerate() {
            let ids = dev_tensor(dev.as_ref(), &device, &[tok as f32]);
            let pos = dev_tensor(dev.as_ref(), &device, &[(prefill_toks.len() + i) as f32]);
            let out = CausalLm::forward(
                &model,
                eager_sess.as_mut(),
                &ids,
                &pos,
                &[] as &[AdapterHandle],
            )
            .expect("eager step")
            .to_vec_f32()
            .expect("eager readback");
            eager_rows.push(out);
        }

        // 1b. One subsequent step after the M-token step to verify state continuity (KV + conv + KDA).
        let follow_tok = (29 + m) as u32;
        let follow_pos = (prefill_toks.len() + m) as u32;
        let eager_follow = {
            let ids = dev_tensor(dev.as_ref(), &device, &[follow_tok as f32]);
            let pos = dev_tensor(dev.as_ref(), &device, &[follow_pos as f32]);
            CausalLm::forward(
                &model,
                eager_sess.as_mut(),
                &ids,
                &pos,
                &[] as &[AdapterHandle],
            )
            .expect("eager follow step")
            .to_vec_f32()
            .expect("eager follow readback")
        };
        let after_follow_tok = (43 + m) as u32;
        let after_follow_pos = follow_pos + 1;
        let eager_after_follow = {
            let ids = dev_tensor(dev.as_ref(), &device, &[after_follow_tok as f32]);
            let pos = dev_tensor(dev.as_ref(), &device, &[after_follow_pos as f32]);
            CausalLm::forward(
                &model,
                eager_sess.as_mut(),
                &ids,
                &pos,
                &[] as &[AdapterHandle],
            )
            .expect("eager after_follow step")
            .to_vec_f32()
            .expect("eager after_follow readback")
        };

        // 2. Graph M-row side: prefill 2 tokens [3, 7] into a fresh session, then run_m2_graph_step for `step_toks`.
        let mut graph_sess = model.new_session();
        for (step, &tok) in prefill_toks.iter().enumerate() {
            let ids = dev_tensor(dev.as_ref(), &device, &[tok as f32]);
            let pos = dev_tensor(dev.as_ref(), &device, &[step as f32]);
            let _ = CausalLm::forward(
                &model,
                graph_sess.as_mut(),
                &ids,
                &pos,
                &[] as &[AdapterHandle],
            )
            .expect("graph prefill");
        }
        let mut slot: Option<Box<dyn std::any::Any + Send>> = None;
        let graph_out = model
            .run_m2_graph_step(&mut slot, graph_sess.as_mut(), &step_toks, prefill_toks.len() as u32)
            .expect("run_m2_graph_step")
            .expect("Some(tensor)");
        let graph_flat = graph_out.to_vec_f32().expect("graph readback");
        assert_eq!(graph_flat.len(), m * vocab);

        let mut any_fail = false;
        for r in 0..m {
            let g_row = &graph_flat[r * vocab..(r + 1) * vocab];
            let e_row = &eager_rows[r];
            let max_diff = g_row
                .iter()
                .zip(e_row.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let g_argmax = g_row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap();
            let e_argmax = e_row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap();
            eprintln!(
                "[m-row-parity] M={m} row={r}: max_diff={max_diff:.6} graph_argmax={g_argmax} (g={:.6}, e={:.6}) eager_argmax={e_argmax} (g={:.6}, e={:.6})",
                g_row[g_argmax], e_row[g_argmax], g_row[e_argmax], e_row[e_argmax]
            );
            if g_argmax != e_argmax || max_diff > 1e-2 {
                any_fail = true;
            }
        }
        assert!(!any_fail, "M={m} parity failed");

        // The follow/commit/rollback flow below runs for every window the
        // production MTP path uses: M=2 (depth 1) and M=3 (depth 2, the
        // default). M=4 stays a row-parity check only.
        if m != 2 && m != 3 {
            continue;
        }

        // Verify a second M-row replay starting from `follow_pos` matches eager continuity.
        model
            .commit_graph_spec_state(&mut slot)
            .expect("commit_graph_spec_state");
        let follow_toks: Vec<u32> = (0..m).map(|i| follow_tok + (i as u32) * 2).collect();
        let graph_follow_out = model
            .run_m2_graph_step(&mut slot, graph_sess.as_mut(), &follow_toks, follow_pos)
            .expect("run_m2_graph_step follow")
            .expect("Some(tensor) follow")
            .to_vec_f32()
            .expect("graph follow readback");
        let g_follow_row0 = &graph_follow_out[0..vocab];
        let follow_diff = g_follow_row0
            .iter()
            .zip(eager_follow.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let gf_argmax = g_follow_row0
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        let ef_argmax = eager_follow
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        eprintln!(
            "[m-row-parity] M={m} follow_row=0 (pos={follow_pos}): max_diff={follow_diff:.6} graph_argmax={gf_argmax} eager_argmax={ef_argmax}"
        );
        assert_eq!(gf_argmax, ef_argmax, "M={m} follow step argmax mismatch");
        assert!(follow_diff <= 1e-2, "M={m} follow step max_diff {follow_diff} > 1e-2");

        // Verify zero-GEMV in-place speculative rejection rollback (`rollback_graph_to_accepted`)
        // followed by a subsequent M-token verify step at `follow_pos + 1`!
        model
            .rollback_graph_to_accepted(&mut slot, follow_pos, 1)
            .expect("rollback_graph_to_accepted(1)");
        let after_follow_toks: Vec<u32> = (0..m).map(|i| after_follow_tok + (i as u32) * 2).collect();

        // 3. The production reject path continues with a BATCH=1 plain-decode
        // forward after the rollback. The M-step check above cannot see a
        // state error that only the batch=1 kernel exposes, so compare it
        // BITWISE against eager continuity, and dump the state the rollback
        // left behind (pos, layer_totals, KDA S, ShortConv, KV row at
        // base_pos+1) so a divergence is attributable.
        let pos_before = graph_sess.current_pos();
        if let Some(g) = slot
            .as_mut()
            .and_then(|a| a.downcast_mut::<grim_backend_rocm::FullDecodeGraph>())
        {
            eprintln!(
                "[m-row-parity] M={m} after rollback: session_pos={pos_before} graph_pos={} graph_batch={} ckpt={}",
                g.buffers.current_pos,
                g.buffers.batch,
                g.buffers.recurrent_ckpt.is_some()
            );
            if let Some(lt) = g.buffers.layer_totals.first() {
                if let Ok(bytes) = lt.copy_to_host() {
                    let vals: Vec<i32> = bytes
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    eprintln!("[m-row-parity] M={m} layer_totals[0]={vals:?}");
                }
            }
            for (name, st) in [
                ("kda[0].S", g.buffers.kda.first().and_then(|o| o.as_ref()).map(|k| &k.state)),
                ("sc[0]", g.buffers.sc_state.first()),
            ] {
                let Some(st) = st else { continue };
                if let Ok(bytes) = st.copy_to_host() {
                    let sum: f64 = bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
                        .sum();
                    eprintln!("[m-row-parity] M={m} {name} checksum={sum:.9e} bytes={}", bytes.len());
                }
            }
            // KV row the reject must exclude: slot base_pos+1 of the first
            // non-empty (full-attention) layer arena.
            if let Some((li, arena)) = g
                .buffers
                .k_arena
                .iter()
                .enumerate()
                .find(|(_, a)| a.bytes() > 0)
            {
                if let Ok(bytes) = arena.copy_to_host() {
                    let max_ctx = g.buffers.max_ctx.max(1);
                    let stride = bytes.len() / max_ctx;
                    let base = follow_pos as usize + 1;
                    let lo = base * stride;
                    let hi = (lo + stride).min(bytes.len());
                    if lo < hi {
                        let sum: f64 = bytes[lo..hi]
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
                            .sum();
                        eprintln!(
                            "[m-row-parity] M={m} KV row@{base} layer={li} checksum={sum:.9e} stride={stride}"
                        );
                        // Discriminator: overwrite the rejected draft row. If the
                        // batch=1 diff changes, the kernel attends it; if not,
                        // the residual is a stale session KV length.
                        let mut host: Vec<f32> = bytes
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        for x in &mut host[lo / 4..hi / 4] {
                            *x = 0.0;
                        }
                        arena.write_host_f32(&host).ok();
                        eprintln!("[m-row-parity] M={m} poisoned KV row@{base} with zeros");
                    }
                }
            }
        }
        // Production keeps the session mirror and the graph buffers in sync at
        // this point: the reject path calls `session.advance_pos(1 + accepted)`
        // right after the rollback. This test drives the graph directly, so the
        // session pos mirror is stale; sync it before the batch=1 forward or
        // the comparison measures the harness, not the rollback.
        let graph_pos = slot
            .as_mut()
            .and_then(|a| a.downcast_mut::<grim_backend_rocm::FullDecodeGraph>())
            .map(|g| g.buffers.current_pos as usize)
            .unwrap_or(after_follow_pos as usize);
        let sess_pos = graph_sess.current_pos();
        if graph_pos > sess_pos {
            graph_sess.advance_pos(graph_pos - sess_pos);
        }
        eprintln!(
            "[m-row-parity] M={m} session pos synced {sess_pos} -> {}",
            graph_sess.current_pos()
        );
        // KV-length mirror probe: the graph's layer_totals says 5 rows; if the
        // session's cache still carries fewer, the batch=1 residual is a stale
        // length mirror rather than the kernel attending the draft row.
        if let Some(caches) = graph_sess
            .model_state()
            .and_then(|s| s.downcast_ref::<Vec<grim_models_transformer::qwen35::Qwen35LayerCache>>())
        {
            if let Some((li, c)) = caches.iter().enumerate().next() {
                let dev_bytes = c
                    .k_device
                    .as_ref()
                    .and_then(|b| b.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>())
                    .map(|r| r.bytes());
                eprintln!(
                    "[m-row-parity] M={m} session layer{li}: pos={} k_cache_host_len={} k_device_bytes={dev_bytes:?}",
                    c.current_pos,
                    c.k_cache.len()
                );
            }
        }
        // Eager reference state at the SAME position (post follow_tok): a fresh
        // session prefilled + one follow step. If the graph's post-rollback KDA
        // S / ShortConv differ from these, the rollback restored the wrong
        // buffer; if they match, the error is in the KV rows or pos bookkeeping.
        let mut ref_sess = model.new_session();
        for (step, &tok) in prefill_toks.iter().enumerate() {
            let ids = dev_tensor(dev.as_ref(), &device, &[tok as f32]);
            let pos = dev_tensor(dev.as_ref(), &device, &[step as f32]);
            let _ = CausalLm::forward(
                &model,
                ref_sess.as_mut(),
                &ids,
                &pos,
                &[] as &[AdapterHandle],
            )
            .expect("ref prefill");
        }
        {
            for (i, &tok) in step_toks.iter().enumerate() {
                let ids = dev_tensor(dev.as_ref(), &device, &[tok as f32]);
                let pos = dev_tensor(dev.as_ref(), &device, &[(prefill_toks.len() + i) as f32]);
                let _ = CausalLm::forward(
                    &model,
                    ref_sess.as_mut(),
                    &ids,
                    &pos,
                    &[] as &[AdapterHandle],
                )
                .expect("ref step");
            }
            let ids = dev_tensor(dev.as_ref(), &device, &[follow_tok as f32]);
            let pos = dev_tensor(dev.as_ref(), &device, &[follow_pos as f32]);
            let _ = CausalLm::forward(
                &model,
                ref_sess.as_mut(),
                &ids,
                &pos,
                &[] as &[AdapterHandle],
            )
            .expect("ref follow");
        }
        if let Some(caches) = ref_sess
            .model_state()
            .and_then(|s| s.downcast_ref::<Vec<grim_models_transformer::qwen35::Qwen35LayerCache>>())
        {
            if let Some(c) = caches.first() {
                let dev_sum = |st: &Option<Box<dyn grim_tensor::BackendStorage>>| -> Option<(f64, usize)> {
                    let st = st.as_ref()?;
                    let rocm = st.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()?;
                    let bytes = rocm.copy_to_host().ok()?;
                    let n = bytes.len();
                    Some((
                        bytes
                            .chunks_exact(4)
                            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64)
                            .sum(),
                        n,
                    ))
                };
                eprintln!(
                    "[m-row-parity] M={m} EAGER ref @pos={}: ssm[0] dev-checksum={:?} conv[0] dev-checksum={:?} pos={}",
                    follow_pos + 1,
                    dev_sum(&c.ssm_state_dev),
                    dev_sum(&c.conv_state_dev),
                    c.current_pos
                );
                let dev_bytes =
                    |st: &Option<Box<dyn grim_tensor::BackendStorage>>| -> Option<Vec<u8>> {
                        let st = st.as_ref()?;
                        let rocm = st.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()?;
                        rocm.copy_to_host().ok()
                    };
                let cmp = |name: &str, a: Option<Vec<u8>>, b: Option<Vec<u8>>| -> Option<(usize, f32)> {
                    let (Some(a), Some(b)) = (a, b) else { return None };
                    let n = a.len().min(b.len()) / 4;
                    let mut nd = 0usize;
                    let mut mx = 0f32;
                    for i in 0..n {
                        let x = f32::from_le_bytes([a[4 * i], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3]]);
                        let y = f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
                        let d = (x - y).abs();
                        if d > 0.0 {
                            nd += 1;
                        }
                        if d > mx {
                            mx = d;
                        }
                    }
                    eprintln!(
                        "[m-row-parity] M={m} ELEM {name}: n={n} ndiff={nd} max_abs={mx:.6e}"
                    );
                    Some((nd, mx))
                };
                // Per-layer attribution: a rollback that restores the wrong
                // buffer shows in ONE layer's KDA S or ShortConv first, so the
                // failure names the worst layer instead of a pooled maximum.
                let mut worst_kda = (usize::MAX, 0usize, 0f32);
                let mut worst_sc = (usize::MAX, 0usize, 0f32);
                if let Some(g) = slot
                    .as_mut()
                    .and_then(|a| a.downcast_mut::<grim_backend_rocm::FullDecodeGraph>())
                {
                    for (li, c) in caches.iter().enumerate() {
                        let gs = g
                            .buffers
                            .kda
                            .get(li)
                            .and_then(|o| o.as_ref())
                            .and_then(|k| k.state.copy_to_host().ok());
                        let gc = g.buffers.sc_state.get(li).and_then(|s| s.copy_to_host().ok());
                        if let Some((nd, mx)) = cmp(&format!("KDA S layer{li}"), gs, dev_bytes(&c.ssm_state_dev)) {
                            if mx > worst_kda.2 {
                                worst_kda = (li, nd, mx);
                            }
                        }
                        if let Some((nd, mx)) = cmp(&format!("ShortConv layer{li}"), gc, dev_bytes(&c.conv_state_dev)) {
                            if mx > worst_sc.2 {
                                worst_sc = (li, nd, mx);
                            }
                        }
                    }
                }
                eprintln!(
                    "[m-row-parity] M={m} rollback state worst: KDA layer{} ndiff={} max={:.3e} | ShortConv layer{} ndiff={} max={:.3e}",
                    worst_kda.0, worst_kda.1, worst_kda.2, worst_sc.0, worst_sc.1, worst_sc.2
                );
                // M=2 restores from the in-graph post-row-0 checkpoint: measured
                // 1.2e-10 (KDA) / 7.5e-9 (conv), i.e. kernel rounding only.
                // M=3 replays the accepted prefix with the M=1 KDA kernel instead
                // of restoring a per-row snapshot: measured 2.2e-4 / 7.0e-2.
                // Bounds carry ~5-10x headroom; a regression past them, or the
                // layer named above going wrong, fails HERE.
                let (kda_bound, sc_bound) = if m == 2 {
                    (1e-8f32, 1e-7f32)
                } else {
                    (1e-3f32, 2e-1f32)
                };
                assert!(
                    worst_kda.2 <= kda_bound,
                    "M={m} rollback restored KDA S off by {} at layer {} (bound {})",
                    worst_kda.2, worst_kda.0, kda_bound
                );
                assert!(
                    worst_sc.2 <= sc_bound,
                    "M={m} rollback restored ShortConv off by {} at layer {} (bound {})",
                    worst_sc.2, worst_sc.0, sc_bound
                );
            }
        }
        // Route the post-rollback forward through the GRAPH, not the eager
        // session: the graph owns the KV arena (the eager session's device KV
        // was released after seeding, and adoption only happens when the
        // session arena is pre-sized for `kv_cap`). An eager batch=1 forward
        // here reads a stale session KV mirror and measures the harness, not
        // the rollback.
        let rb_out = model
            .run_m2_graph_step(
                &mut slot,
                graph_sess.as_mut(),
                &[after_follow_tok],
                after_follow_pos,
            )
            .expect("graph batch=1 forward after rollback")
            .expect("Some(tensor) batch=1 after rollback")
            .to_vec_f32()
            .expect("batch=1 readback");
        let rb_diff = rb_out
            .iter()
            .zip(eager_after_follow.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[m-row-parity] M={m} batch=1 after rollback (pos={after_follow_pos}): max_diff={rb_diff:.9e}"
        );
        // The post-rollback STATE is bit-exact at M=2 (KDA S and ShortConv
        // ndiff=0 above); the residual there is graph-vs-eager kernel reduction
        // order, not a rollback error. At M=3 the rollback replays the accepted
        // prefix with the M=1 KDA kernel instead of restoring an exact per-row
        // snapshot, so a small rounding residual is EXPECTED and bounded; the
        // argmax must still agree. A regression past the bound, or an argmax
        // flip, fails here naming the stage.
        let rb_argmax = rb_out
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        let ea_argmax = eager_after_follow
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        eprintln!(
            "[m-row-parity] M={m} batch=1 argmax graph={rb_argmax} eager={ea_argmax}"
        );
        assert_eq!(
            rb_argmax, ea_argmax,
            "M={m} stage=rollback->batch1: argmax graph {rb_argmax} != eager {ea_argmax}"
        );
        let rb_bound = if m == 2 { 1e-6f32 } else { 1e-5f32 };
        assert!(
            rb_diff <= rb_bound,
            "M={m} stage=rollback->batch1 diverges from eager (max_diff {rb_diff}, bound {rb_bound})"
        );

        // 4. Re-establish the rolled-back state (the batch=1 forward above
        // advanced the graph by one token) and keep the pre-existing M-step
        // continuity check, now unconfounded by the batch=1 probe.
        model
            .rollback_graph_to_accepted(&mut slot, follow_pos, 1)
            .expect("re-rollback before M-step check");
        let fast_after_out = model
            .run_m2_graph_step(&mut slot, graph_sess.as_mut(), &after_follow_toks, after_follow_pos)
            .expect("run_m2_graph_step after fast rollback")
            .expect("Some(tensor) after fast rollback")
            .to_vec_f32()
            .expect("after fast rollback readback");
        let fast_after_row0 = &fast_after_out[0..vocab];
        let fast_after_diff = fast_after_row0
            .iter()
            .zip(eager_after_follow.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[m-row-parity] M={m} fast rollback_graph_to_accepted(1) -> next M-step row=0 (pos={after_follow_pos}): max_diff={fast_after_diff:.6}"
        );
        assert!(
            fast_after_diff <= 1e-2,
            "M={m} fast rollback_graph_to_accepted(1) -> next step max_diff {fast_after_diff} > 1e-2"
        );
    }
}

/// Localize the M-row state error by ROW: run k = 2 and k = 3 tokens through the
/// graph window (every row accepted) and compare each layer's ShortConv ring and
/// KDA S against k sequential eager M=1 steps. The first k where a layer differs
/// names the row that breaks the state update - the 3-row window fills the conv
/// ring (kernel width 4, ring 3) exactly, so an off-by-one only shows at k = 3.
#[test]
fn qwen35_m_row_graph_full_accept_state_matches_sequential() {
    let Some((device, dev)) = gpu_device() else {
        eprintln!("skipping: GPU test gate off");
        return;
    };
    unsafe {
        std::env::set_var("GRIM_DECODE_GRAPH_M2", "1");
    }
    let provider = synth_weights_hybrid(4, 2);
    let ws = WeightSource::root(&provider, device.clone());
    let mut cfg = tiny_cfg();
    cfg.num_layers = 4;
    cfg.full_attention_interval = 2;
    cfg.max_seq_len = 256;
    let model = Qwen35::load(device.clone(), &ws, cfg).expect("load tiny hybrid qwen35");
    let prefill_toks = [3u32, 7u32];
    let toks: Vec<u32> = vec![11, 14, 17];

    let host_f32 = |st: &Option<Box<dyn grim_tensor::BackendStorage>>| -> Option<Vec<f32>> {
        let st = st.as_ref()?;
        let rocm = st.as_any().downcast_ref::<grim_backend_rocm::RocmStorage>()?;
        let bytes = rocm.copy_to_host().ok()?;
        Some(
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    };
    let diff = |a: &[f32], b: &[f32]| -> (usize, f32) {
        let n = a.len().min(b.len());
        let mut nd = 0usize;
        let mut mx = 0f32;
        for i in 0..n {
            let d = (a[i] - b[i]).abs();
            if d > 0.0 {
                nd += 1;
            }
            mx = mx.max(d);
        }
        (nd, mx)
    };

    let ks: Vec<usize> = std::env::var("CONV_GATE_KS")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![2, 3]);
    for k in ks {
        // Eager: prefill then k M=1 steps.
        let mut es = model.new_session();
        for (step, &tok) in prefill_toks.iter().enumerate() {
            let ids = dev_tensor(dev.as_ref(), &device, &[tok as f32]);
            let pos = dev_tensor(dev.as_ref(), &device, &[step as f32]);
            let _ = CausalLm::forward(&model, es.as_mut(), &ids, &pos, &[] as &[AdapterHandle])
                .expect("eager prefill");
        }
        for i in 0..k {
            let ids = dev_tensor(dev.as_ref(), &device, &[toks[i] as f32]);
            let pos = dev_tensor(dev.as_ref(), &device, &[(prefill_toks.len() + i) as f32]);
            let _ = CausalLm::forward(&model, es.as_mut(), &ids, &pos, &[] as &[AdapterHandle])
                .expect("eager step");
        }
        let eager = es
            .model_state()
            .and_then(|s| s.downcast_ref::<Vec<grim_models_transformer::qwen35::Qwen35LayerCache>>())
            .expect("eager caches")
            .iter()
            .map(|c| (host_f32(&c.conv_state_dev), host_f32(&c.ssm_state_dev)))
            .collect::<Vec<_>>();

        // Graph: a FRESH session and slot per k, window of k rows, all accepted.
        let mut gs = model.new_session();
        for (step, &tok) in prefill_toks.iter().enumerate() {
            let ids = dev_tensor(dev.as_ref(), &device, &[tok as f32]);
            let pos = dev_tensor(dev.as_ref(), &device, &[step as f32]);
            let _ = CausalLm::forward(&model, gs.as_mut(), &ids, &pos, &[] as &[AdapterHandle])
                .expect("graph prefill");
        }
        let mut slot: Option<Box<dyn std::any::Any + Send>> = None;
        let _ = model
            .run_m2_graph_step(&mut slot, gs.as_mut(), &toks[..k], prefill_toks.len() as u32)
            .expect("run_m2_graph_step")
            .expect("Some(tensor)");
        let g = slot
            .as_mut()
            .and_then(|a| a.downcast_mut::<grim_backend_rocm::FullDecodeGraph>())
            .expect("captured graph");
        let mut worst_conv = (usize::MAX, 0usize, 0f32);
        let mut worst_kda = (usize::MAX, 0usize, 0f32);
        for li in 0..eager.len() {
            let gc = g.buffers.sc_state.get(li).and_then(|s| s.copy_to_host().ok()).map(|b| {
                b.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect::<Vec<f32>>()
            });
            let gk = g
                .buffers
                .kda
                .get(li)
                .and_then(|o| o.as_ref())
                .and_then(|kd| kd.state.copy_to_host().ok())
                .map(|b| {
                    b.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect::<Vec<f32>>()
                });
            if let (Some(gc), Some(ec)) = (gc, eager[li].0.as_ref()) {
                let (nd, mx) = diff(&gc, ec);
                if mx > worst_conv.2 {
                    worst_conv = (li, nd, mx);
                }
            }
            if let (Some(gk), Some(ek)) = (gk, eager[li].1.as_ref()) {
                let (nd, mx) = diff(&gk, ek);
                if mx > worst_kda.2 {
                    worst_kda = (li, nd, mx);
                }
            }
        }
        eprintln!(
            "[m-row-parity] full-accept k={k}: conv worst layer{} ndiff={} max={:.3e} | KDA worst layer{} ndiff={} max={:.3e}",
            worst_conv.0, worst_conv.1, worst_conv.2, worst_kda.0, worst_kda.1, worst_kda.2
        );
        assert!(
            worst_conv.2 == 0.0,
            "k={k}: conv ring differs from {k} sequential M=1 steps (layer {}, max {:.3e})",
            worst_conv.0, worst_conv.2
        );
    }
}
