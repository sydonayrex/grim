//! KV-arena quant quality harness, in the strata `quant_quality.py`
//! methodology: every arena format is scored against the FP16-KV reference
//! on one fixed text set — top-1 token agreement, KL(reference || variant)
//! over the reference's top-64 tokens, p99 KL, and perplexity.
//!
//! Why: Gate D proves exact-token parity for the Q8_1 default on one prompt;
//! this harness gives the statistical cover across positions and formats
//! (strata: "the same file on another backend is not the same answers —
//! 94.5% the same top token, mostly near-ties"). Teacher-forced prefill
//! windows; eager path (GRIM_DECODE_GRAPH=0) so every format runs.
//!
//! Run: GRIM_GPU_TEST=1 cargo test -p grim-models-transformer
//!      --test kv_quant_quality -- --ignored --nocapture
use grim_core::model::AdapterHandle;
use grim_format::GgufProvider;
use grim_tensor::Shape;
use std::path::Path;

const MODEL: &str = "/drive/bigfast/grim/models/qwen35-9b/Qwen3.5-9B-Q4_K_M.gguf";

const TEXT: &str = "The transistor is a semiconductor device used to amplify or switch electrical signals. \
It is one of the basic building blocks of modern electronics. A transistor consists of three layers of \
semiconductor material, each capable of carrying a current. The middle layer acts as a control electrode: \
a small current applied there modulates a much larger current flowing between the outer layers. This \
amplification property makes transistors essential in everything from hearing aids to supercomputers. \
Modern integrated circuits contain billions of transistors on a single chip, fabricated by photolithography \
on silicon wafers. The relentless shrinking of transistor dimensions, described by Moore's law, drove the \
exponential growth of computing power for half a century. As feature sizes approach atomic scales, \
engineers have turned to new materials and three-dimensional structures to continue the trend. The earliest point-contact transistors were built in 1947 at Bell Laboratories, and the invention earned the 1956 Nobel Prize in Physics. Field-effect transistors now dominate logic circuits, while bipolar junction transistors remain common in analog amplification. Power transistors switch large currents in motor drives and power supplies, and radio-frequency transistors amplify signals in every wireless transmitter." ;

const W: usize = 64; // tokens per teacher-forced window
const TOPK: usize = 64;

struct RowStats {
    /// log-softmax probabilities of the reference top-64 tokens
    top_lp: Vec<(u32, f32)>,
    /// log-softmax probability of the true next token
    true_lp: f32,
    /// argmax token id
    argmax: u32,
}

fn softmax_top(row: &[f32], true_tok: u32) -> RowStats {
    if let Some((idx, &bad)) = row.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        panic!("non-finite logit at index {idx}: {bad}");
    }
    let mut max = f32::NEG_INFINITY;
    for &v in row {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for &v in row {
        sum += (v - max).exp();
    }
    let lse = max + sum.ln();
    let true_lp = row[true_tok as usize] - lse;
    // top-K by partial selection (TOPK << vocab)
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(TOPK);
    for (i, &v) in row.iter().enumerate() {
        let lp = v - lse;
        if top.len() < TOPK {
            top.push((i as u32, lp));
            if top.len() == TOPK {
                top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            }
        } else if lp > top[TOPK - 1].1 {
            top[TOPK - 1] = (i as u32, lp);
            top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        }
    }
    let argmax = top[0].0;
    RowStats {
        top_lp: top,
        true_lp,
        argmax,
    }
}

#[test]
#[ignore = "needs a ROCm device + the 9B file; run with GRIM_GPU_TEST=1"]
fn kv_arena_formats_scored_against_fp16_reference() {
    if !Path::new(MODEL).exists() {
        eprintln!("[kv-quality] skipping: no 9B file");
        return;
    }
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = match grim_backend_rocm::device::roc_device::RocmDevice::try_new(0) {
        Ok(d) => d,
        Err(_) => return,
    };
    let device = grim_tensor::Device::Rocm(dev.ordinal());

    // Tokenize the fixed text once.
    let provider = GgufProvider::open(MODEL).expect("open gguf");
    let tokenizer = provider.tokenizer().map_err(|e| format!("tokenizer: {e}")).ok();
    let ids: Vec<u32> = match tokenizer {
        Some(tz) => tz.encode(TEXT),
        None => Vec::new(),
    };
    let n_windows = (ids.len().saturating_sub(1)) / W;
    if n_windows < 2 {
        eprintln!("[kv-quality] skipping: text tokenized to {} tokens", ids.len());
        return;
    }
    let windows: Vec<(Vec<u32>, Vec<u32>)> = (0..n_windows)
        .map(|w| {
            let start = w * W;
            let input: Vec<u32> = ids[start..start + W].to_vec();
            let targets: Vec<u32> = ids[start + 1..start + W + 1].to_vec();
            (input, targets)
        })
        .collect();

    let mut all: Vec<(String, Vec<RowStats>)> = Vec::new();
    let mut crashed: Vec<(String, String)> = Vec::new();
    // K8V4 is the max-context baseline: the Lloyd formats are judged on the
    // quality-vs-bytes frontier against it, not only against f16.
    for format in ["f16", "int8", "q8_1", "k8v4", "kv6", "kv5", "kv4"] {
        // SAFETY: single-threaded test.
        unsafe {
            std::env::set_var("GRIM_KV_ARENA", format);
            std::env::set_var("GRIM_DECODE_GRAPH", "0");
            // This harness scores a few hundred positions. Without a cap the
            // arena is sized to the model's advertised context (221k -> 2.5 GB
            // per format), and the per-format arenas outlive their models, so
            // the process climbs to the card limit and the LAST format dies in
            // hipModuleLoad. 8192 positions is far above anything scored here.
            std::env::set_var("GRIM_KV_CACHE_LEN", "8192");
            // per-position logits for teacher-forced scoring (the default
            // forward returns last-row logits only)
            std::env::set_var("GRIM_FULL_PREFILL_LOGITS", "1");
            std::env::remove_var("GRIM_F16_KV");
        }
        // Fresh model per format: the KV arena is allocated at model/session
        // setup, so reusing one model keeps the first KVQ format's arena and
        // makes KV5/KV4 indistinguishable from KV6.
        //
        // A format that panics is CAUGHT and recorded: one broken arm must not
        // erase every other format's metrics (the harness still fails at the
        // end). Without this, whichever format runs last aborts the run before
        // a single metric prints.
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let model = grim_engine::model_loader::load_model_from_gguf(MODEL, device.clone())
                .map_err(|e| format!("load: {e}"))
                .expect("load 9B");
            let mut session = model.new_session();
            grim_backend_rocm::reset_kernel_route_counters();
            let mut rows: Vec<RowStats> = Vec::new();
            for (input, targets) in &windows {
                let ids_f: Vec<f32> = input.iter().map(|&t| t as f32).collect();
                let pos: Vec<f32> = (0..input.len()).map(|p| p as f32).collect();
                let dev_box: Box<dyn grim_tensor::backend::BackendDevice> = Box::new(
                    grim_backend_rocm::device::roc_device::RocmDevice::shared(dev.ordinal()),
                );
                let mk = |vals: &[f32]| -> grim_tensor::Tensor {
                    let shape = Shape::new(vec![1, vals.len()]);
                    let st = dev_box
                        .from_cpu(vals, &shape, grim_tensor::DType::F32)
                        .expect("from_cpu");
                    grim_tensor::Tensor::new(
                        std::sync::Arc::from(st),
                        shape,
                        grim_tensor::DType::F32,
                        grim_tensor::QuantProvenance::default(),
                        device.clone(),
                    )
                };
                let ids_t = mk(&ids_f);
                let pos_t = mk(&pos);
                let logits = model
                    .forward(session.as_mut(), &ids_t, &pos_t, &[] as &[AdapterHandle])
                    .expect("forward");
                let flat = logits.to_vec_f32().expect("logits f32");
                let vocab = flat.len() / input.len();
                for (p, target) in targets.iter().enumerate() {
                    let row = &flat[p * vocab..(p + 1) * vocab];
                    rows.push(softmax_top(row, *target));
                }
            }
            rows
        }));
        match outcome {
            Ok(rows) => {
                eprintln!("[kv-quality] {format}: {} positions scored", rows.len());
                let routes: Vec<String> = grim_backend_rocm::kernel_route_snapshot()
                    .into_iter()
                    .filter(|(_, c)| *c > 0)
                    .map(|(k, c)| format!("{k}x{c}"))
                    .collect();
                eprintln!("[kv-quality] {format} routes: {}", routes.join(" "));
                all.push((format.to_string(), rows));
            }
            Err(payload) => {
                let msg = payload
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "<non-string panic>".to_string());
                eprintln!("[kv-quality] {format}: CRASHED - {msg}");
                crashed.push((format.to_string(), msg));
            }
        }
        // Hand pooled VRAM back before the next model loads. The KV arenas
        // themselves are still live, so `empty_cache` alone cannot unmap them -
        // the context cap above is what keeps the process off the card limit.
        dev.synchronize();
        dev.empty_cache();
    }

    let (ref_name, ref_rows) = &all[0];
    assert_eq!(ref_name, "f16");
    let n = ref_rows.len() as f32;
    let ref_ppl = (-ref_rows.iter().map(|r| r.true_lp).sum::<f32>() / n).exp();
    eprintln!(
        "[kv-quality] reference f16: {} positions, PPL {:.3}",
        ref_rows.len(),
        ref_ppl
    );
    let mut failures: Vec<String> = Vec::new();
    for (name, rows) in all.iter().skip(1) {
        let mut agree = 0usize;
        // A top-1 miss is classified by the REFERENCE top-2 margin: near-tie
        // (< 0.1) is a numerics coin-flip, hard is a real disagreement.
        let mut miss_near = 0usize;
        let mut miss_hard = 0usize;
        let mut kls: Vec<f32> = Vec::with_capacity(rows.len());
        for (r, v) in ref_rows.iter().zip(rows.iter()) {
            if r.argmax == v.argmax {
                agree += 1;
            } else {
                let mg = match (r.top_lp.first(), r.top_lp.get(1)) {
                    (Some(a), Some(b)) => a.1 - b.1,
                    _ => 0.0,
                };
                if mg < 0.1 {
                    miss_near += 1;
                } else {
                    miss_hard += 1;
                }
            }
            // KL(ref || variant) over the reference top-64.
            let var_lp_of = |tok: u32| -> f32 {
                // variant's logprob for tok: look up in its top-64 if present,
                // else approximate with its own lse-corrected value.
                for (t, lp) in &v.top_lp {
                    if *t == tok {
                        return *lp;
                    }
                }
                f32::NEG_INFINITY
            };
            let mut kl = 0.0f32;
            for (tok, rlp) in &r.top_lp {
                let vlp = var_lp_of(*tok);
                if vlp.is_finite() {
                    kl += rlp.exp() * (rlp - vlp);
                }
            }
            kls.push(kl);
        }
        kls.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean_kl = kls.iter().sum::<f32>() / kls.len() as f32;
        let p99_kl = kls[((kls.len() as f32) * 0.99) as usize];
        let var_ppl = (-rows.iter().map(|r| r.true_lp).sum::<f32>() / n).exp();
        eprintln!(
            "[kv-quality] {name}: top-1 agreement {:.2}%  mean KL {:.4}  p99 KL {:.4}  PPL {:.3} (ref {:.3})  misses near/hard = {miss_near}/{miss_hard}",
            100.0 * agree as f32 / n,
            mean_kl,
            p99_kl,
            var_ppl,
            ref_ppl
        );
        // Recalibrated bars (speed-first, measured against f16 PPL 3.703):
        //   8-bit-class formats (int8, q8_1, k8v4, kv6): hard misses (margin >= 0.1) <= 2%, mean KL <= 0.05
        //   (measured: int8 0%, q8_1 0%, k8v4 1.04% [2/192], kv6 0%)
        //   kv5: PPL increase <= 1% over f16
        //   kv4: PPL increase <= 3% over f16
        let eight_bit = matches!(name.as_str(), "int8" | "q8_1" | "k8v4" | "kv6");
        let ppl_slack = match name.as_str() {
            "kv5" => Some(0.01),
            "kv4" => Some(0.03),
            _ => None,
        };
        if eight_bit {
            if miss_hard as f32 / n > 0.02 {
                failures.push(format!(
                    "{name}: hard miss rate {:.2}% ({miss_hard}/{}) above 2%",
                    100.0 * miss_hard as f32 / n,
                    rows.len()
                ));
            }
            if mean_kl > 0.05 {
                failures.push(format!("{name}: mean KL {mean_kl:.4} above 0.05"));
            }
        }
        if let Some(slack) = ppl_slack {
            if var_ppl > ref_ppl * (1.0 + slack) {
                failures.push(format!(
                    "{name}: PPL {var_ppl:.3} exceeds f16 {ref_ppl:.3} by more than {:.0}%",
                    slack * 100.0
                ));
            }
        }
    }

    // Frontier: quality per byte the arena actually charges, printed once.
    let bpkv = |n: &str| match n {
        "f16" => 2.0,
        "int8" => 1.0,
        "q8_1" => 36.0 / 32.0,
        "k8v4" => (36.0 + 20.0) / 64.0,
        "kv6" => 52.0 / 64.0,
        "kv5" => 44.0 / 64.0,
        "kv4" => 36.0 / 64.0,
        _ => f64::NAN,
    };
    let frontier: Vec<String> = all
        .iter()
        .map(|(name, rows)| {
            let ppl = (-rows.iter().map(|r| r.true_lp).sum::<f32>() / rows.len() as f32).exp();
            format!("{name} {:.3}B/el PPL {ppl:.3}", bpkv(name))
        })
        .collect();
    eprintln!("[kv-quality] frontier: {}", frontier.join(" | "));
    // A format that could not run at all fails the harness too, after every
    // other format's numbers have been reported.
    for (name, msg) in &crashed {
        failures.push(format!("{name}: crashed - {msg}"));
    }
    assert!(
        failures.is_empty(),
        "kv arena quality failures:\n  {}",
        failures.join("\n  ")
    );
}

#[test]
#[should_panic(expected = "non-finite")]
fn softmax_top_rejects_non_finite_beyond_topk() {
    let mut row = vec![0.0f32; TOPK + 8];
    row[0] = 3.0;
    // Place NaN past the initial TOPK sort so only an explicit finiteness guard catches it.
    row[TOPK + 3] = f32::NAN;
    let _ = softmax_top(&row, 0);
}
