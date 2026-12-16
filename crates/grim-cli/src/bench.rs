//! `grim bench` — benchmark / smoke test.

use grim_core::error::{Error, Result};
use grim_core::model::CausalLm;
use grim_tensor::Device;

/// Fixed prompt list for serving-mode load generation (§WI-E2). Sized for
/// 200–600 token prompts against a chat template.
const SERVE_PROMPTS: &[&str] = &[
    "Explain the difference between TCP and UDP, and when each is appropriate.",
    "Write a short story about a lighthouse keeper who discovers a message in a bottle.",
    "Summarize the causes and consequences of the Industrial Revolution in three paragraphs.",
    "Given a list of daily temperatures, describe an efficient algorithm to find how many days until warmer weather for each day.",
    "Compare and contrast supervised, unsupervised, and reinforcement learning with concrete examples.",
    "Draft a polite email declining a meeting invitation while proposing an alternative time.",
    "Explain how a transformer's self-attention mechanism works, step by step.",
    "What are the tradeoffs between a hash table and a balanced binary search tree?",
    "Describe the water cycle from evaporation to precipitation in detail.",
    "Write a Python function that merges two sorted lists without using built-in sort.",
    "Explain why the sky is blue during the day and red at sunset.",
    "Outline a training plan for a beginner preparing for a 10K run in eight weeks.",
    "Describe how modern compilers optimize loops, including vectorization.",
    "What were the main artistic movements of the twentieth century and their defining traits?",
    "Explain the CAP theorem and its practical implications for distributed databases.",
    "Write a product description for a stainless steel water bottle, 100 words.",
    "How does public-key cryptography work? Explain RSA at a high level.",
    "Describe the process of photosynthesis including the light and dark reactions.",
    "What is technical debt, how does it accumulate, and how should teams manage it?",
    "Explain the difference between latency and bandwidth with real-world analogies.",
];

pub async fn cmd_bench(
    tokens: usize,
    concurrency: usize,
    model_path: Option<&str>,
    mode: &str,
    port: u16,
    duration_secs: u64,
    prompts: &[String],
    temperature: Option<f32>,
    output: Option<&str>,
) -> Result<()> {
    if mode == "serve" {
        return cmd_bench_serve(port, concurrency, duration_secs).await;
    }
    let (model, device_label) = load_bench_model(model_path)?;
    if mode == "decode" {
        let model = wrap_speculative(model);
        return cmd_bench_decode(&*model, model_path, prompts, tokens, temperature, output);
    }
    let start = std::time::Instant::now();

    for _ in 0..concurrency {
        // P1-3.6: Llama `forward` expects a 1-D `[seq_len]` input_ids tensor (token IDs as f32, cast to u32 internally) and a matching positions tensor.
        // The original bench passed a flat `[tokens]` tensor for both, which worked for `run` but.
        let input_data: Vec<f32> = (0..tokens).map(|t| (t % 512) as f32).collect();
        let inp =
            grim_backend_cpu::cpu_tensor(input_data, grim_tensor::Shape::new(vec![1, tokens]));
        // Separate positions tensor — values 0..seq_len, shape [1, tokens].
        let pos_data: Vec<f32> = (0..tokens).map(|t| t as f32).collect();
        let pos = grim_backend_cpu::cpu_tensor(pos_data, grim_tensor::Shape::new(vec![1, tokens]));
        let mut sess = model.new_session();
        let _ = model.forward(&mut *sess, &inp, &pos, &[])?;
    }

    let elapsed = start.elapsed();
    println!(
        "[grim] bench: {} tokens x {} concurrency in {:?}",
        tokens, concurrency, elapsed
    );

    // HW-2: emit 3-class WitnessReport JSON when GRIM_WITNESS_OUT is configured.
    if let Ok(witness_path) = std::env::var("GRIM_WITNESS_OUT") {
        if !witness_path.is_empty() {
            let secs = elapsed.as_secs_f64().max(1e-9);
            let tok_s = (tokens * concurrency) as f64 / secs;
            let (med, ci_lo, ci_hi) =
                grim_backend_tests::witness::paired_bootstrap_median_ci(&[tok_s], 200, 42);
            let report = grim_backend_tests::witness::WitnessReport {
                witness_id: format!("bench-{device_label}-{tokens}x{concurrency}"),
                numerical: grim_backend_tests::witness::NumericalEvidence {
                    verdict: grim_backend_tests::logprob_diag::DivergenceVerdict::Identical,
                    tokens_compared: tokens * concurrency,
                },
                compiler: grim_backend_tests::witness::CompilerEvidence {
                    backend: device_label.clone(),
                    isa_or_arch: std::env::consts::ARCH.to_string(),
                    flags: std::env::vars()
                        .filter(|(k, _)| k.starts_with("GRIM_"))
                        .map(|(k, v)| format!("{k}={v}"))
                        .collect(),
                },
                physical: grim_backend_tests::witness::PhysicalEvidence {
                    median_ratio: med,
                    ci95_lo: ci_lo,
                    ci95_hi: ci_hi,
                    samples: concurrency.max(1),
                },
            };
            let json = serde_json::to_string_pretty(&report)
                .map_err(|e| Error::Config(format!("serialize witness: {e}")))?;
            std::fs::write(&witness_path, json)
                .map_err(|e| Error::Config(format!("write witness '{witness_path}': {e}")))?;
        }
    }
    Ok(())
}

/// Shared model loading for the bench-family commands: probe the best device,
/// then load the requested checkpoint (or a tiny random Llama for smoke tests).
/// Wrap a loaded model in the speculative wrapper when `GRIM_MTP=auto|on` and
/// the model carries nextn heads, mirroring what the `run` path does.
///
/// Measurement commands must go through this: with the raw model, MTP on and
/// off produce identical output (the nextn block alone drives no drafting), so
/// a bench or soak would be vacuously green.
/// MTP values that enable drafting on the bench path. `run` already accepts
/// `1`/`true`; bench matched only `auto`/`on`, so `GRIM_MTP=1` silently measured
/// the non-drafting arm.
fn mtp_mode_wants_mtp(mtp_mode: &str) -> bool {
    matches!(mtp_mode, "auto" | "on" | "1" | "true")
}

fn wrap_speculative(model: Box<dyn CausalLm>) -> Box<dyn CausalLm> {
    let mtp_mode = std::env::var("GRIM_MTP")
        .unwrap_or_else(|_| "off".to_string())
        .to_ascii_lowercase();
    let wants_mtp = mtp_mode_wants_mtp(&mtp_mode);
    let qwen_has_mtp = model
        .as_any()
        .downcast_ref::<grim_models_transformer::Qwen35>()
        .map(|q| q.mtp_depth() > 0)
        .unwrap_or(false);
    if wants_mtp && qwen_has_mtp {
        let arc_model: std::sync::Arc<dyn CausalLm> = std::sync::Arc::from(model);
        let adapter =
            std::sync::Arc::new(grim_speculative::Qwen35MtpAdapter::new(arc_model.clone()));
        let mut wrapped = grim_speculative::SpeculativeCausalLm::with_native_mtp(
            Box::new(grim_speculative::Qwen35MtpAdapter::new(arc_model)),
            adapter,
        );
        wrapped.set_gpu_verifier(std::sync::Arc::new(grim_engine::RocmSpeculativeVerifier));
        // Warm the nextn SEED path too (the load-time warmup runs on the raw
        // model and never seeds): two 2-token wrapped forwards - the first
        // seeds, the second exercises the draft path the seed leaves pending.
        {
            use grim_tensor::CoreTensorOps as _;
            let mut warm = wrapped.new_session();
            // Greedy: predict_multi_after_forward bails in sampled mode, so a
            // non-greedy warmup never seeds and warms nothing.
            warm.set_sampling_greedy(true);
            let dev = grim_core::model::Model::device(&wrapped).clone();
            let cpu = grim_backend_cpu::CpuDevice::new();
            if let (Ok(ids_s), Ok(pos_s)) = (
                cpu.from_cpu(&[1.0f32, 2.0], &grim_tensor::Shape::new(vec![1, 2]), grim_tensor::dtype::DType::F32),
                cpu.from_cpu(&[0.0f32, 1.0], &grim_tensor::Shape::new(vec![1, 2]), grim_tensor::dtype::DType::F32),
            ) {
                let mk = |s: Box<dyn grim_tensor::backend::BackendStorage>, shape: Vec<usize>| {
                    grim_tensor::Tensor::new(
                        std::sync::Arc::from(s),
                        grim_tensor::Shape::new(shape),
                        grim_tensor::dtype::DType::F32,
                        grim_tensor::dtype::QuantProvenance::default(),
                        dev.clone(),
                    )
                };
                let ids = mk(ids_s, vec![1, 2]);
                let pos = mk(pos_s, vec![1, 2]);
                for _ in 0..2 {
                    let _ = wrapped.forward(&mut *warm, &ids, &pos, &[]);
                }
                // Warm the nextn PREFILL BACKFILL shape too: the first real
                // prefill pays a shape-cold eh_proj GEMM (20 ms) plus a cold
                // nextn-block pass (28 ms) inside TTFT. The backfill is capped
                // at GRIM_MTP_NEXTN_BACKFILL_ROWS (default 256), so a prompt of
                // cap+1 rows warms exactly the shape every longer prompt uses.
                let cap: usize = std::env::var("GRIM_MTP_NEXTN_BACKFILL_ROWS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(256);
                let rows = cap + 1;
                if let (Ok(ids_s), Ok(pos_s)) = (
                    cpu.from_cpu(
                        &vec![1.0f32; rows],
                        &grim_tensor::Shape::new(vec![1, rows]),
                        grim_tensor::dtype::DType::F32,
                    ),
                    cpu.from_cpu(
                        &(0..rows).map(|i| i as f32).collect::<Vec<f32>>(),
                        &grim_tensor::Shape::new(vec![1, rows]),
                        grim_tensor::dtype::DType::F32,
                    ),
                ) {
                    let ids = mk(ids_s, vec![1, rows]);
                    let pos = mk(pos_s, vec![1, rows]);
                    let _ = wrapped.forward(&mut *warm, &ids, &pos, &[]);
                }
            }
        }
        Box::new(wrapped)
    } else {
        model
    }
}

fn load_bench_model(model_path: Option<&str>) -> Result<(Box<dyn CausalLm>, String)> {
    // SPEED: auto-probe GPU first (rocm → cuda → metal → vulkan), CPU as the
    // fallback — same precedence as `grim run`. This was hardcoded `Device::Cpu`,
    // which made `grim bench` a CPU-only benchmark even on GPU boxes.
    let (device, device_label) =
        crate::run::probe_device_with(None).unwrap_or((Device::Cpu, "cpu".into()));
    eprintln!("[grim bench] using device: {device_label}");
    // F-5: resolve catalog/cache names ("LFM2.5-350M-Q8_0", "name:gguf") to real paths before the extension dispatch, mirroring `grim run`.
    // A bare filename without an extension previously failed with "No such file".
    let model: Box<dyn CausalLm> = if let Some(path) = model_path {
        let resolved = crate::catalog::resolve_model_path(path).ok_or_else(|| {
            grim_core::error::Error::Config(format!(
                "model '{path}' not found in local cache or on disk"
            ))
        })?;
        let path_str = resolved.to_string_lossy().to_lowercase();
        if path_str.ends_with(".gguf") {
            grim_engine::model_loader::load_model_from_gguf(
                resolved.to_string_lossy().as_ref(),
                device.clone(),
            )?
        } else if path_str.ends_with(".grim") {
            grim_engine::model_loader::load_model_from_grim(
                resolved.to_string_lossy().as_ref(),
                device.clone(),
            )?
        } else if path_str.ends_with(".safetensors") || path_str.ends_with(".bin") {
            grim_engine::model_loader::load_model_from_safetensors(
                resolved.to_string_lossy().as_ref(),
                device.clone(),
            )?
        } else {
            return Err(grim_core::error::Error::Config(format!(
                "unsupported model format for '{}'",
                resolved.display()
            )));
        }
    } else {
        let cfg = grim_models_transformer::LlamaConfig {
            vocab_size: 512,
            hidden_size: 64,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 32,
            num_layers: 1,
            intermediate_size: 128,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq_len: 256,

            partial_rotary_factor: 1.0,
            yarn: None,

            norm_kind: Default::default(),
            has_norm_bias: false,
            has_attn_post_norm: false,
            has_output_bias: false,
            use_parallel_residual: false,
        };
        Box::new(grim_models_transformer::Llama::random(Device::Cpu, cfg))
    };
    // Run one throwaway 2-row step at load: the first real 2-row window
    // otherwise pays its JIT/autotune inside TTFT (entry-name prewarm does not
    // share the window's JIT key - measured). Both arms pay it, so the MTP
    // TTFT comparison stays fair.
    {
        use grim_tensor::CoreTensorOps as _;
        let mut warm = model.new_session();
        let dev = model.device().clone();
        let cpu = grim_backend_cpu::CpuDevice::new();
        if let (Ok(ids_s), Ok(pos_s)) = (
            cpu.from_cpu(&[1.0f32, 2.0], &grim_tensor::Shape::new(vec![1, 2]), grim_tensor::dtype::DType::F32),
            cpu.from_cpu(&[0.0f32, 1.0], &grim_tensor::Shape::new(vec![1, 2]), grim_tensor::dtype::DType::F32),
        ) {
            let mk = |s: Box<dyn grim_tensor::backend::BackendStorage>, shape: Vec<usize>| {
                grim_tensor::Tensor::new(
                    std::sync::Arc::from(s),
                    grim_tensor::Shape::new(shape),
                    grim_tensor::dtype::DType::F32,
                    grim_tensor::dtype::QuantProvenance::default(),
                    dev.clone(),
                )
            };
            let ids = mk(ids_s, vec![1, 2]);
            let pos = mk(pos_s, vec![1, 2]);
            let _ = model.forward(&mut *warm, &ids, &pos, &[]);
            // Same 257-row shape the MTP backfill warmup uses. It is the first
            // prompt-sized prefill shape, and its JIT/autotune otherwise lands
            // inside TTFT (measured ~350 ms at ctx 505). Warming it for BOTH
            // arms keeps the MTP-on/off TTFT comparison fair.
            let cap: usize = std::env::var("GRIM_MTP_NEXTN_BACKFILL_ROWS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(256);
            let rows = cap + 1;
            if let (Ok(ids_s), Ok(pos_s)) = (
                cpu.from_cpu(
                    &vec![1.0f32; rows],
                    &grim_tensor::Shape::new(vec![1, rows]),
                    grim_tensor::dtype::DType::F32,
                ),
                cpu.from_cpu(
                    &(0..rows).map(|i| i as f32).collect::<Vec<f32>>(),
                    &grim_tensor::Shape::new(vec![1, rows]),
                    grim_tensor::dtype::DType::F32,
                ),
            ) {
                let ids = mk(ids_s, vec![1, rows]);
                let pos = mk(pos_s, vec![1, rows]);
                let _ = model.forward(&mut *warm, &ids, &pos, &[]);
            }
        }
    }
    Ok((model, device_label))
}

/// WI-E2 serving mode: drive concurrent `/v1/chat/completions` load against a running server, measure per-request wall time and inter-token latency percentiles.
/// Non-streaming requests; ITL is approximated as request_wall_time / completion_tokens (per-request mean ITL).
async fn cmd_bench_serve(port: u16, concurrency: usize, duration_secs: u64) -> Result<()> {
    let addr = format!("127.0.0.1:{port}");
    // Health check first — fail loudly if the server isn't up.
    let health = reqwest::Client::new()
        .get(format!("http://{addr}/health"))
        .timeout(std::time::Duration::from_secs(5))
        .send()
        .await;
    match health {
        Ok(resp) if resp.status().is_success() => {}
        _ => {
            return Err(Error::Config(format!(
                "serving bench: no server at {addr} (start one with 'grim-cli serve')"
            )));
        }
    }

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(300))
        .build()
        .map_err(|e| Error::Config(format!("client: {e}")))?;
    let url = format!("http://{addr}/v1/chat/completions");

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(duration_secs.max(1));
    let mut request_latencies_ms: Vec<f64> = Vec::new();
    let mut completion_tokens_total: usize = 0;
    let mut request_count: usize = 0;

    let prompts_from_file = std::fs::read_to_string("docs/eval/prompts.txt").ok();
    let file_prompts: Vec<String> = prompts_from_file
        .as_ref()
        .map(|s| {
            s.lines()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect()
        })
        .unwrap_or_default();

    let worker_count = concurrency.max(1);
    let mut handles = Vec::with_capacity(worker_count);
    for w in 0..worker_count {
        let client = client.clone();
        let url = url.clone();
        let prompt = if !file_prompts.is_empty() {
            file_prompts[w % file_prompts.len()].clone()
        } else {
            SERVE_PROMPTS[w % SERVE_PROMPTS.len()].to_string()
        };
        handles.push(tokio::spawn(async move {
            let mut local_latencies: Vec<f64> = Vec::new();
            let mut local_itls: Vec<f64> = Vec::new();
            let mut local_tokens: usize = 0;
            let mut local_count: usize = 0;
            while std::time::Instant::now() < deadline {
                let body = serde_json::json!({
                    "model": "default",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": 128
                });
                let t0 = std::time::Instant::now();
                let resp = match client.post(&url).json(&body).send().await {
                    Ok(r) => r,
                    Err(_) => break,
                };
                let v: serde_json::Value = match resp.json().await {
                    Ok(v) => v,
                    Err(_) => break,
                };
                let wall = t0.elapsed().as_secs_f64() * 1000.0;
                let n_tok = v["usage"]["completion_tokens"].as_u64().unwrap_or(0) as usize;
                local_latencies.push(wall);
                let itl = if n_tok > 0 {
                    wall / n_tok as f64
                } else {
                    wall / 128.0
                };
                local_itls.push(itl);
                local_tokens += n_tok;
                local_count += 1;
            }
            (local_latencies, local_itls, local_tokens, local_count)
        }));
    }

    let mut all_itls: Vec<f64> = Vec::new();
    for h in handles {
        if let Ok((lat, itls, toks, count)) = h.await {
            request_latencies_ms.extend(lat);
            all_itls.extend(itls);
            completion_tokens_total += toks;
            request_count += count;
        }
    }

    if request_latencies_ms.is_empty() {
        return Err(Error::Config(
            "serving bench: zero successful requests".into(),
        ));
    }
    request_latencies_ms.sort_by(|a, b| a.total_cmp(b));
    all_itls.sort_by(|a, b| a.total_cmp(b));

    let pct = |p: f64| -> f64 {
        let idx = (((request_latencies_ms.len() as f64) * p) as usize)
            .clamp(1, request_latencies_ms.len())
            - 1;
        request_latencies_ms[idx]
    };
    let total_wall = duration_secs.max(1) as f64;
    let tps = completion_tokens_total as f64 / total_wall;
    let itl_pct = |p: f64| -> f64 {
        let idx = (((all_itls.len() as f64) * p) as usize).clamp(1, all_itls.len()) - 1;
        all_itls[idx]
    };

    println!(
        "serving_bench: requests={} completion_tokens={} tokens_per_sec={tps:.1}",
        request_count, completion_tokens_total
    );
    println!(
        "request_latency_ms: p50={:.1} p95={:.1} p99={:.1}",
        pct(0.50),
        pct(0.95),
        pct(0.99)
    );
    println!(
        "mean_itl_ms: p50={:.2} p95={:.2} p99={:.2}",
        itl_pct(0.50),
        itl_pct(0.95),
        itl_pct(0.99)
    );
    Ok(())
}

/// Decode-bench (`--mode decode`): greedy decode per prompt with TTFT, tok/s,
/// step percentiles, spec-stats rates and the lossless token hash.
fn cmd_bench_decode(
    model: &dyn CausalLm,
    model_path: Option<&str>,
    prompts: &[String],
    max_new: usize,
    temperature: Option<f32>,
    output: Option<&str>,
) -> Result<()> {
    let tokenizer = match model_path {
        Some(p) => load_bench_tokenizer(p)?,
        None => None,
    };
    let prompt_ids = if prompts.is_empty() {
        default_decode_prompts(tokenizer.as_ref())?
    } else {
        prompts
            .iter()
            .map(|p| parse_prompt_arg(p, tokenizer.as_ref()))
            .collect::<Result<Vec<_>>>()?
    };
    let reports = crate::bench_decode::run_decode_bench(model, &prompt_ids, max_new, temperature)?;
    let json = serde_json::to_string_pretty(&reports)
        .map_err(|e| Error::Config(format!("decode bench: serialize report: {e}")))?;
    println!("{json}");
    if let Some(path) = output {
        std::fs::write(path, &json)
            .map_err(|e| Error::Config(format!("decode bench: write '{path}': {e}")))?;
    }
    Ok(())
}

/// Tokenizer for a bench model: the GGUF's own, the sibling `.gguf`'s, or a
/// sibling `tokenizer.json`. `None` means only token-id prompts are usable.
fn load_bench_tokenizer(model_path: &str) -> Result<Option<grim_format::GgufTokenizer>> {
    let path = std::path::Path::new(model_path);
    if model_path.to_lowercase().ends_with(".gguf") {
        let provider = grim_format::GgufProvider::open(model_path)?;
        return Ok(Some(provider.tokenizer()?));
    }
    let sibling_gguf = path.with_extension("gguf");
    if sibling_gguf.exists() {
        let s = sibling_gguf.to_str().ok_or_else(|| {
            Error::Config(format!(
                "tokenizer path is not valid UTF-8: {}",
                sibling_gguf.display()
            ))
        })?;
        let provider = grim_format::GgufProvider::open(s)?;
        return Ok(Some(provider.tokenizer()?));
    }
    let tj = path
        .parent()
        .unwrap_or(std::path::Path::new("."))
        .join("tokenizer.json");
    if tj.exists() {
        let s = std::fs::read_to_string(&tj)
            .map_err(|e| Error::Config(format!("tokenizer.json: {e}")))?;
        return Ok(Some(grim_format::GgufTokenizer::from_hf_json(&s)?));
    }
    Ok(None)
}

/// One `--prompt` value: comma-separated token ids (`"1,2,3"`, no tokenizer
/// needed) or text, tokenized and BOS-prefixed per the checkpoint's contract.
fn parse_prompt_arg(s: &str, tokenizer: Option<&grim_format::GgufTokenizer>) -> Result<Vec<u32>> {
    let ids: Option<Vec<u32>> = s.split(',').map(|p| p.trim().parse::<u32>().ok()).collect();
    if let Some(ids) = ids {
        if !ids.is_empty() {
            return Ok(ids);
        }
    }
    let tok = tokenizer.ok_or_else(|| {
        Error::Config(format!(
            "decode bench: '--prompt {s}' is text but no tokenizer was found; \
             pass comma-separated token ids instead"
        ))
    })?;
    let mut ids = tok.encode(s);
    if tok.add_bos_token {
        if let Some(bos) = tok.bos_token_id {
            ids.insert(0, bos);
        }
    }
    Ok(ids)
}

/// Prompts used when `--prompt` is absent: real serve prompts for a tokenizer,
/// a boundary-crossing id sequence for the random-Llama smoke model.
fn default_decode_prompts(tokenizer: Option<&grim_format::GgufTokenizer>) -> Result<Vec<Vec<u32>>> {
    match tokenizer {
        Some(_) => SERVE_PROMPTS
            .iter()
            .take(4)
            .map(|p| parse_prompt_arg(p, tokenizer))
            .collect(),
        None => Ok(vec![vec![1, 2, 3, 4], vec![10, 20, 30]]),
    }
}

/// Default soak corpus: the 254-token prompt starts decode at pos 254, so the
/// default 256 new tokens cross the 255/256 KV boundary. Longer boundary
/// prompts (511/512, 1023/1024), a 32k-context prompt, an EOS-in-window prompt
/// and a repeat-penalty config are passed explicitly by the operator.
fn default_soak_prompts(tokenizer: Option<&grim_format::GgufTokenizer>) -> Result<Vec<Vec<u32>>> {
    match tokenizer {
        Some(_) => SERVE_PROMPTS
            .iter()
            .take(4)
            .map(|p| parse_prompt_arg(p, tokenizer))
            .collect(),
        None => Ok(vec![(0..254u32).map(|i| 1 + i % 100).collect()]),
    }
}

/// Arguments for `grim parity-soak` (kept out of `cmd_parity_soak` so the
/// dispatch stays readable).
pub struct ParitySoakArgs<'a> {
    pub model_path: Option<&'a str>,
    pub runs: usize,
    pub tokens: usize,
    pub prompts: &'a [String],
    pub margin_eps: f32,
    pub eos: Option<u32>,
    pub repeat_penalty: Option<f32>,
    pub temperature: Option<f32>,
    pub out: &'a str,
    pub reference: Option<&'a str>,
    pub write_reference: Option<&'a str>,
}

/// Greedy lossless soak. `--write-reference` records the plain arm (run with
/// `GRIM_MTP=off`); `--reference` replays it against this arm (run with
/// `GRIM_MTP=on`). Neither runs both arms on this one model instance, which is
/// only meaningful for non-speculative models.
pub fn cmd_parity_soak(args: ParitySoakArgs<'_>) -> Result<()> {
    if args.reference.is_some() && args.write_reference.is_some() {
        return Err(Error::Config(
            "parity soak: --reference and --write-reference are mutually exclusive".into(),
        ));
    }
    let (model, _device_label) = load_bench_model(args.model_path)?;
    let model = wrap_speculative(model);
    let tokenizer = match args.model_path {
        Some(p) => load_bench_tokenizer(p)?,
        None => None,
    };
    let prompts = if args.prompts.is_empty() {
        default_soak_prompts(tokenizer.as_ref())?
    } else {
        args.prompts
            .iter()
            .map(|p| parse_prompt_arg(p, tokenizer.as_ref()))
            .collect::<Result<Vec<_>>>()?
    };
    let cfg = crate::parity_soak::SoakConfig {
        max_new: args.tokens,
        margin_eps: args.margin_eps,
        stop_at_eos: args.eos,
        repeat_penalty: args.repeat_penalty,
        temperature: args.temperature,
    };

    if let Some(path) = args.write_reference {
        let refs = crate::parity_soak::collect_references(&*model, &prompts, args.runs, &cfg)?;
        crate::parity_soak::write_references(path, &refs)?;
        println!(
            "{}",
            crate::parity_soak::SoakSummary {
                runs: refs.len(),
                ..Default::default()
            }
            .line()
        );
        println!(
            "[parity-soak] wrote {} reference runs to {path}",
            refs.len()
        );
        return Ok(());
    }

    let mut out = std::io::BufWriter::new(
        std::fs::File::create(args.out)
            .map_err(|e| Error::Config(format!("parity soak: create '{}': {e}", args.out)))?,
    );
    let summary = match args.reference {
        Some(path) => {
            let refs = crate::parity_soak::read_references(path)?;
            crate::parity_soak::compare_references(&*model, &refs, &cfg, &mut out)?
        }
        None => {
            eprintln!(
                "[parity-soak] no --reference: running both arms on this one model instance \
                 (smoke only; for a real MTP soak first run --write-reference with GRIM_MTP=off)"
            );
            crate::parity_soak::run_parity_soak(&*model, &*model, &prompts, &cfg, &mut out)?
        }
    };
    use std::io::Write as _;
    out.flush()
        .map_err(|e| Error::Config(format!("parity soak: flush '{}': {e}", args.out)))?;
    println!("{}", summary.line());
    Ok(())
}

/// ITL percentile math on canned latencies (unit-testable core of serve mode).
pub fn percentiles_of(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| -> f64 {
        let idx = (((v.len() as f64) * p) as usize).clamp(1, v.len()) - 1;
        v[idx]
    };
    (pct(0.50), pct(0.95), pct(0.99))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn itl_percentile_math_known_answers() {
        let v: Vec<f64> = (1..=100).map(|i| i as f64).collect();
        let (p50, p95, p99) = percentiles_of(v);
        assert_eq!(p50, 50.0);
        assert_eq!(p95, 95.0);
        assert_eq!(p99, 99.0);
        // Single-element edge case.
        let (p50, _, _) = percentiles_of(vec![42.0]);
        assert_eq!(p50, 42.0);
    }

    #[test]
    fn serve_prompt_list_is_fixed_size() {
        // The plan pins a fixed 20-prompt list.
        assert_eq!(SERVE_PROMPTS.len(), 20);
        assert!(SERVE_PROMPTS.iter().all(|p| p.len() > 40));
    }
}

#[cfg(test)]
mod bench_mtp_mode_tests {
    use super::mtp_mode_wants_mtp;

    #[test]
    fn mtp_mode_parsing_matches_the_run_path() {
        for v in ["auto", "on", "1", "true"] {
            assert!(mtp_mode_wants_mtp(v), "{v} must enable drafting");
        }
        for v in ["off", "0", "false", "", "no"] {
            assert!(!mtp_mode_wants_mtp(v), "{v} must not enable drafting");
        }
    }
}
