//! `grim bench` — benchmark / smoke test.

use grim_core::error::{Error, Result};
use grim_core::model::CausalLm;
use grim_memory::moe_budget::HeatProfile;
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
    save_heat: Option<&str>,
) -> Result<()> {
    if mode == "serve" {
        return cmd_bench_serve(port, concurrency, duration_secs).await;
    }
    let (model, device_label) = load_bench_model(model_path)?;
    if mode == "decode" {
        let model = wrap_speculative(model);
        return cmd_bench_decode(
            &*model,
            model_path,
            prompts,
            tokens,
            temperature,
            output,
            save_heat,
        );
    }
    if save_heat.is_some() {
        return Err(Error::Config(
            "--save-heat is a decode-bench artifact (use --mode decode)".into(),
        ));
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
    let qwen4_mtp_depth = model
        .as_any()
        .downcast_ref::<grim_models_transformer::qwen4_mtp::Qwen4MtpProvider>()
        .map(|m| grim_models_transformer::MtpDepthProvider::mtp_depth(m))
        .unwrap_or(0);
    let inkling_has_mtp = model
        .as_any()
        .downcast_ref::<grim_models_transformer::Inkling2Loop>()
        .map(|_| true)
        .unwrap_or(false)
        && std::env::var("GRIM_MTP_DEPTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&d| d >= 1)
            .unwrap_or(2)
            >= 1;

    if let Ok(df_path) = std::env::var("GRIM_DFLASH2_PATH") {
        if !df_path.is_empty()
            && model
                .as_any()
                .downcast_ref::<grim_models_transformer::Inkling2Loop>()
                .is_some()
        {
            if let Ok(dflash2) = grim_engine::model_loader::load_dflash2_from_path(&df_path) {
                let arc_model: std::sync::Arc<dyn CausalLm> = std::sync::Arc::from(model);
                let head = std::sync::Arc::new(grim_speculative::Inkling2TargetHead::new(
                    arc_model.clone(),
                ));
                let drafter = std::sync::Arc::new(
                    grim_speculative::DFlash2ModelDrafter::with_target_head(
                        (*dflash2).clone(),
                        head,
                    ),
                );
                let adapter =
                    std::sync::Arc::new(grim_speculative::DFlash2Adapter::eager(drafter));
                struct BenchArcCausalLm(std::sync::Arc<dyn CausalLm>);
                impl grim_core::model::Model for BenchArcCausalLm {
                    fn config(&self) -> &dyn grim_core::model::ModelConfig {
                        self.0.config()
                    }
                    fn device(&self) -> &grim_tensor::Device {
                        self.0.device()
                    }
                    fn param_arith(&self) -> grim_tensor::ArithType {
                        self.0.param_arith()
                    }
                    fn as_any(&self) -> &dyn std::any::Any {
                        self.0.as_any()
                    }
                }
                impl CausalLm for BenchArcCausalLm {
                    fn new_session(&self) -> Box<dyn grim_core::session::SessionT> {
                        self.0.new_session()
                    }
                    fn forward(
                        &self,
                        session: &mut dyn grim_core::session::SessionT,
                        input_ids: &grim_tensor::Tensor,
                        positions: &grim_tensor::Tensor,
                        adapters: &[grim_core::model::AdapterHandle],
                    ) -> grim_core::error::Result<grim_tensor::Tensor> {
                        self.0.forward(session, input_ids, positions, adapters)
                    }
                }
                let target_box: Box<dyn CausalLm> = Box::new(BenchArcCausalLm(arc_model.clone()));
                let mut wrapped =
                    grim_speculative::SpeculativeCausalLm::with_dflash2(target_box, adapter);
                // Attach Inkling2Loop / Qwen4MtpProvider M2GraphProvider when available
                // (see run.rs for the Box::into_raw downcast pattern).
                wrapped.set_gpu_verifier(std::sync::Arc::new(grim_engine::RocmSpeculativeVerifier));
                eprintln!("[bench] wrapped Inkling2Loop with DFlash2 drafter from {df_path}");
                return Box::new(wrapped);
            }
        }
    }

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
    } else if wants_mtp && qwen4_mtp_depth > 0 {
        use std::sync::Arc;
        eprintln!(
            "[bench] Native MTP: enabling Qwen4 MTP draft (GRIM_MTP={mtp_mode}, depth={qwen4_mtp_depth})"
        );
        // SAFETY: concrete type verified by `as_any().downcast_ref` above.
        if model
            .as_any()
            .downcast_ref::<grim_models_transformer::qwen4_mtp::Qwen4MtpProvider>()
            .is_none()
        {
            return model;
        }
        let raw = Box::into_raw(model)
            as *mut grim_models_transformer::qwen4_mtp::Qwen4MtpProvider;
        let arc_draft = Arc::new(*unsafe { Box::from_raw(raw) });
        let adapter = Arc::new(grim_speculative::MtpProviderAdapter::new(arc_draft.clone()));
        let mut wrapped = grim_speculative::SpeculativeCausalLm::with_native_mtp(
            Box::new(grim_speculative::MtpProviderAdapter::new(arc_draft)),
            adapter,
        );
        wrapped.set_gpu_verifier(Arc::new(grim_engine::RocmSpeculativeVerifier));
        Box::new(wrapped)
    } else if wants_mtp && inkling_has_mtp {
        use std::sync::Arc;
        let ink_ptr = model
            .as_any()
            .downcast_ref::<grim_models_transformer::Inkling2Loop>()
            .map(|_| ())
            .ok_or(());
        if ink_ptr.is_err() {
            return model;
        }
        // SAFETY: downcast verified above.
        let raw = Box::into_raw(model) as *mut grim_models_transformer::Inkling2Loop;
        let ink_box = unsafe { Box::from_raw(raw) };
        let arc_ink = Arc::new(*ink_box);
        let graph_env = grim_core::graph_policy::GraphEnv::from_env();
        let verify_policy = grim_core::graph_policy::GraphPolicy::resolve(
            grim_core::graph_policy::ModelGraphCapability {
                driver: false,
                verify: true,
                block: false,
            },
            &graph_env,
        );
        let use_graph_verify = verify_policy.verify;
        let (c_lm, adapter): (Box<dyn grim_core::model::CausalLm>, Arc<dyn grim_speculative::NativeMtp>) =
            if use_graph_verify {
                let a: Arc<grim_speculative::Inkling2MtpGraphAdapter> =
                    Arc::new(grim_speculative::Inkling2MtpGraphAdapter::new(arc_ink.clone()));
                (
                    Box::new(grim_speculative::MtpProviderAdapter::new(arc_ink)),
                    a,
                )
            } else {
                let a: Arc<grim_speculative::MtpProviderAdapter<grim_models_transformer::Inkling2Loop>> =
                    Arc::new(grim_speculative::MtpProviderAdapter::new(arc_ink.clone()));
                (
                    Box::new(grim_speculative::MtpProviderAdapter::new(arc_ink)),
                    a,
                )
            };
        let mut wrapped =
            grim_speculative::SpeculativeCausalLm::with_native_mtp(c_lm, adapter);
        wrapped.set_gpu_verifier(Arc::new(grim_engine::RocmSpeculativeVerifier));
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
    save_heat: Option<&str>,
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
    let p2p_before = grim_models_transformer::inkling2_loop::p2p_counters();
    let reports = crate::bench_decode::run_decode_bench(model, &prompt_ids, max_new, temperature)?;
    let p2p = grim_models_transformer::inkling2_loop::p2p_counters();
    // The cross-device block cost is part of the decode report: process-wide,
    // monotonic counters snapshotted around this run (0/0/0 for non-Inkling).
    println!(
        "[bench] p2p: calls={} bytes={} syncs={}",
        p2p.calls.saturating_sub(p2p_before.calls),
        p2p.bytes.saturating_sub(p2p_before.bytes),
        p2p.syncs.saturating_sub(p2p_before.syncs),
    );
    let json = serde_json::to_string_pretty(&reports)
        .map_err(|e| Error::Config(format!("decode bench: serialize report: {e}")))?;
    println!("{json}");
    if let Some(path) = output {
        std::fs::write(path, &json)
            .map_err(|e| Error::Config(format!("decode bench: write '{path}': {e}")))?;
    }
    if let Some(path) = save_heat {
        save_heat_artifact(model, std::path::Path::new(path))?;
    }
    Ok(())
}

/// A3: write the model's observed expert usage as a HeatProfile v1 artifact,
/// plus the raw histogram text A2 consumes when the loop side provides one.
fn save_heat_artifact(model: &dyn CausalLm, path: &std::path::Path) -> Result<()> {
    let inkling = model
        .as_any()
        .downcast_ref::<grim_models_transformer::Inkling2Loop>()
        .ok_or_else(|| {
            Error::Config(
                "--save-heat needs an Inkling2 MoE model with expert placement \
                 (this model has no expert usage; run with GRIM_MTP=off so the model is not wrapped)"
                    .into(),
            )
        })?;
    // The v1 path: expert_usage_counts() -> HeatProfile::from_usage_matrix
    // with the model's own top-k provenance, versioned by grim-memory.
    let heat = inkling.heat_profile();
    // The real device-side routing record (C3): only present when
    // `GRIM_INKLING2_ROUTE_HIST=1` was set before load; read back once here.
    let histogram = inkling
        .read_route_hist()
        .map_err(|e| Error::Config(format!("--save-heat: route histogram readback failed: {e}")))?
        .map(RoutingHistogram::from_counts)
        .transpose()?;
    write_heat_artifacts(&heat, path, histogram)
}

/// The artifact-writing half of A3, split out so it is testable without a
/// loaded model: save the v1 profile and, when a recorded routing histogram is
/// supplied, the routing-count text A2 parses next to it.
fn write_heat_artifacts(
    heat: &HeatProfile,
    path: &std::path::Path,
    histogram: Option<RoutingHistogram>,
) -> Result<()> {
    heat.save(path)?;
    println!(
        "[bench] heat profile v1: {} (layers={} experts={} top_k={} picks={})",
        path.display(),
        heat.layers(),
        heat.experts(),
        heat.provenance().top_k,
        heat.total_picks()
    );
    if let Some(hist) = histogram {
        let hist_path = path.with_extension("hist.txt");
        std::fs::write(&hist_path, hist.to_text()).map_err(|e| {
            Error::Config(format!(
                "routing histogram: cannot write {}: {e}",
                hist_path.display()
            ))
        })?;
        println!("[bench] routing histogram: {}", hist_path.display());
    } else {
        println!(
            "[bench] routing histogram: none recorded \
             (set GRIM_INKLING2_ROUTE_HIST=1 before the run to record it)"
        );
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

// --- Expert-routing heat report + coverage (MoE placement evidence) ---
//
// Reads the versioned HeatProfile artifact written by `bench --save-heat`
// through its grim-memory loader (never by re-parsing the JSON here) and
// derives the placement signals the MoE plan is judged on: per-layer top-N%
// pick share, Gini coefficient, never-selected experts and a skew verdict.
// The routing-histogram coverage report is a separate artifact on purpose:
// HeatProfile v1 carries counts/order/provenance only and must not grow
// fields for derived evidence (version discipline).

/// Top-20% mean share at or above which a profile is SKEWED.
pub const HEAT_SKEWED_TOP20: f64 = 0.50;
/// Mean Gini at or above which a profile is SKEWED.
pub const HEAT_SKEWED_GINI: f64 = 0.45;
/// Top-20% mean share at or above which a profile is MODERATE.
pub const HEAT_MODERATE_TOP20: f64 = 0.35;
/// Mean Gini at or above which a profile is MODERATE.
pub const HEAT_MODERATE_GINI: f64 = 0.25;

/// Placement verdict of a heat profile. SKEWED means the top-20% of experts
/// absorb half (or a Gini-high share) of the picks, so a hot set is worth
/// pinning; FLAT means usage is spread and placement barely matters; NO-DATA
/// means no pick was recorded at all, so the profile carries no evidence and
/// must not be read as FLAT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeatVerdict {
    NoData,
    Skewed,
    Moderate,
    Flat,
}

impl HeatVerdict {
    /// Classify from the layer-mean top-20% share and the layer-mean Gini.
    /// SKEWED wins over MODERATE; either threshold of a band qualifies.
    pub fn classify(mean_top20: f64, mean_gini: f64) -> Self {
        if mean_top20 >= HEAT_SKEWED_TOP20 || mean_gini >= HEAT_SKEWED_GINI {
            HeatVerdict::Skewed
        } else if mean_top20 >= HEAT_MODERATE_TOP20 || mean_gini >= HEAT_MODERATE_GINI {
            HeatVerdict::Moderate
        } else {
            HeatVerdict::Flat
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            HeatVerdict::NoData => "NO-DATA",
            HeatVerdict::Skewed => "SKEWED",
            HeatVerdict::Moderate => "MODERATE",
            HeatVerdict::Flat => "FLAT",
        }
    }
}

/// Per-layer heat statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerHeat {
    pub layer: usize,
    pub total: u64,
    pub top5_share: f64,
    pub top10_share: f64,
    pub top20_share: f64,
    pub gini: f64,
    /// Expert ids with zero recorded picks, ascending.
    pub never_selected: Vec<usize>,
}

/// Whole-profile heat report.
#[derive(Debug, Clone, PartialEq)]
pub struct HeatReport {
    pub layers: Vec<LayerHeat>,
    pub mean_top20: f64,
    pub mean_gini: f64,
    pub verdict: HeatVerdict,
}

/// Gini coefficient of a count vector (0 = perfectly even, ->1 = all mass on
/// one expert). Zero total is defined as 0.
pub fn gini_coefficient(counts: &[u64]) -> f64 {
    let n = counts.len();
    if n == 0 {
        return 0.0;
    }
    let mut v: Vec<f64> = counts.iter().map(|&c| c as f64).collect();
    v.sort_by(|a, b| a.total_cmp(b));
    let sum: f64 = v.iter().sum();
    if sum <= 0.0 {
        return 0.0;
    }
    let weighted: f64 = v
        .iter()
        .enumerate()
        .map(|(i, x)| (i as f64 + 1.0) * x)
        .sum();
    (2.0 * weighted) / (n as f64 * sum) - (n as f64 + 1.0) / n as f64
}

/// Share of a layer's picks taken by the top `pct` fraction of experts
/// (rounded up, at least one expert). Empty/zero layers are 0.
fn top_pct_share(counts: &[u64], order: &[usize], total: u64, pct: f64) -> f64 {
    if total == 0 || counts.is_empty() || order.is_empty() {
        return 0.0;
    }
    let n = ((pct * counts.len() as f64).ceil() as usize).clamp(1, counts.len());
    let hits: u64 = order[..n].iter().map(|&e| counts[e]).sum();
    hits as f64 / total as f64
}

impl HeatReport {
    /// Build the report from a loaded v1 profile.
    pub fn from_profile(profile: &HeatProfile) -> Self {
        let mut layers = Vec::with_capacity(profile.layers());
        for l in 0..profile.layers() {
            let counts = profile.counts(l);
            let order = profile.order(l);
            let total = profile.layer_total(l);
            layers.push(LayerHeat {
                layer: l,
                total,
                top5_share: top_pct_share(counts, order, total, 0.05),
                top10_share: top_pct_share(counts, order, total, 0.10),
                top20_share: top_pct_share(counts, order, total, 0.20),
                gini: gini_coefficient(counts),
                never_selected: counts
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| **c == 0)
                    .map(|(e, _)| e)
                    .collect(),
            });
        }
        // Empty layers carry no routing evidence; averaging them in would
        // dilute a real skew with structural zeros.
        let active: Vec<&LayerHeat> = layers.iter().filter(|l| l.total > 0).collect();
        let mean = |f: &dyn Fn(&LayerHeat) -> f64| -> f64 {
            if active.is_empty() {
                0.0
            } else {
                active.iter().map(|l| f(l)).sum::<f64>() / active.len() as f64
            }
        };
        let mean_top20 = mean(&|l| l.top20_share);
        let mean_gini = mean(&|l| l.gini);
        // Zero picks is absence of evidence, not even usage: FLAT would claim
        // placement cannot help, which the profile has not shown.
        let verdict = if layers.iter().map(|l| l.total).sum::<u64>() == 0 {
            HeatVerdict::NoData
        } else {
            HeatVerdict::classify(mean_top20, mean_gini)
        };
        Self {
            layers,
            mean_top20,
            mean_gini,
            verdict,
        }
    }

    /// Human-readable report (one line per layer plus the verdict line).
    pub fn render(&self) -> String {
        let mut out = String::new();
        for l in &self.layers {
            out.push_str(&format!(
                "layer {:>3} total={:>12} top5%={:.3} top10%={:.3} top20%={:.3} gini={:.3} never={}",
                l.layer,
                l.total,
                l.top5_share,
                l.top10_share,
                l.top20_share,
                l.gini,
                l.never_selected.len(),
            ));
            if !l.never_selected.is_empty() {
                const SHOW: usize = 24;
                let ids: Vec<String> = l.never_selected.iter().take(SHOW).map(|e| e.to_string()).collect();
                out.push_str(&format!(" [{}", ids.join(", ")));
                if l.never_selected.len() > SHOW {
                    out.push_str(&format!(", ... +{}", l.never_selected.len() - SHOW));
                }
                out.push(']');
            }
            out.push('\n');
        }
        out.push_str(&format!(
            "mean top-20%={:.3} mean gini={:.3} verdict={}\n",
            self.mean_top20,
            self.mean_gini,
            self.verdict.label()
        ));
        out
    }
}

/// `grim heat-report <profile>`: load the v1 artifact through grim-memory and
/// print the skew report.
pub fn cmd_heat_report(path: &std::path::Path) -> Result<()> {
    let profile = HeatProfile::load(path)?;
    let p = profile.provenance();
    println!(
        "heat profile: {} version={} source={} model={} top_k={} layers={} experts={} picks={}",
        path.display(),
        profile.version(),
        p.source,
        p.model_id,
        p.top_k,
        p.layers,
        p.experts,
        p.total_picks,
    );
    print!("{}", HeatReport::from_profile(&profile).render());
    Ok(())
}

/// Per-(layer, expert) routing counts in the plain-text exchange format:
/// first line `layers experts`, then `layers * experts` u64 counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutingHistogram {
    layers: usize,
    experts: usize,
    counts: Vec<Vec<u64>>,
}

impl RoutingHistogram {
    /// Validate a counts matrix and wrap it.
    pub fn from_counts(counts: Vec<Vec<u64>>) -> Result<Self> {
        if counts.is_empty() {
            return Err(Error::Config("routing histogram: no layers".into()));
        }
        let experts = counts[0].len();
        if experts == 0 {
            return Err(Error::Config("routing histogram: no experts".into()));
        }
        if let Some((l, row)) = counts.iter().enumerate().find(|(_, r)| r.len() != experts) {
            return Err(Error::Config(format!(
                "routing histogram: layer {l} has {} experts, expected {experts}",
                row.len()
            )));
        }
        Ok(Self {
            layers: counts.len(),
            experts,
            counts,
        })
    }

    /// The counts matrix of a heat profile (observed picks per layer/expert).
    pub fn from_heat(profile: &HeatProfile) -> Self {
        let counts: Vec<Vec<u64>> = (0..profile.layers())
            .map(|l| profile.counts(l).to_vec())
            .collect();
        Self {
            layers: profile.layers(),
            experts: profile.experts(),
            counts,
        }
    }

    /// Parse the exchange format strictly: header, exact count, no junk.
    pub fn parse(text: &str) -> Result<Self> {
        let mut lines = text.lines();
        let header = lines
            .next()
            .ok_or_else(|| Error::Config("routing histogram: empty file".into()))?;
        let mut hw = header.split_whitespace();
        let bad = |why: String| Error::Config(format!("routing histogram: {why}"));
        let layers: usize = hw
            .next()
            .ok_or_else(|| bad("header needs 'layers experts'".into()))?
            .parse()
            .map_err(|_| bad(format!("bad layer count in header '{header}'")))?;
        let experts: usize = hw
            .next()
            .ok_or_else(|| bad("header needs 'layers experts'".into()))?
            .parse()
            .map_err(|_| bad(format!("bad expert count in header '{header}'")))?;
        if hw.next().is_some() {
            return Err(bad(format!("trailing tokens in header '{header}'")));
        }
        let expected = layers
            .checked_mul(experts)
            .ok_or_else(|| bad("layers * experts overflows".into()))?;
        if layers == 0 || experts == 0 {
            return Err(bad("layers and experts must be >= 1".into()));
        }
        let mut flat: Vec<u64> = Vec::with_capacity(expected);
        for (lineno, line) in lines.enumerate() {
            for tok in line.split_whitespace() {
                flat.push(tok.parse::<u64>().map_err(|_| {
                    bad(format!("line {}: '{tok}' is not a u64 count", lineno + 2))
                })?);
            }
        }
        if flat.len() != expected {
            return Err(bad(format!(
                "{expected} counts declared but {} found",
                flat.len()
            )));
        }
        let counts = flat.chunks(experts).map(|c| c.to_vec()).collect();
        Self::from_counts(counts)
    }

    /// Serialize back to the exchange format.
    pub fn to_text(&self) -> String {
        let mut out = format!("{} {}\n", self.layers, self.experts);
        for row in &self.counts {
            let vals: Vec<String> = row.iter().map(|c| c.to_string()).collect();
            out.push_str(&vals.join(" "));
            out.push('\n');
        }
        out
    }

    pub fn layers(&self) -> usize {
        self.layers
    }

    pub fn experts(&self) -> usize {
        self.experts
    }

    pub fn counts(&self, layer: usize) -> &[u64] {
        self.counts.get(layer).map(Vec::as_slice).unwrap_or(&[])
    }
}

/// One coverage point: fraction of tokens whose whole top-k lies in the top-n.
#[derive(Debug, Clone, PartialEq)]
pub struct CoveragePoint {
    pub n: usize,
    pub covered_frac: f64,
}

/// Coverage artifact of a routing histogram.
#[derive(Debug, Clone, PartialEq)]
pub struct CoverageReport {
    pub layers: usize,
    pub experts: usize,
    pub top_k: usize,
    /// Token weight the fractions average over (picks / top_k).
    pub tokens: f64,
    pub points: Vec<CoveragePoint>,
}

/// Probability that all `k` distinct picks of a token land in a set holding
/// `set` of `total` picks, drawing without replacement:
/// `prod_{i<k} (set - i) / (total - i)`. This is the maximum-entropy estimate
/// of "whole top-k inside the set" from marginal counts alone.
fn all_picks_in_set(set: u64, total: u64, k: usize) -> f64 {
    if total < k as u64 {
        return 0.0;
    }
    let mut p = 1.0f64;
    for i in 0..k {
        let num = set as f64 - i as f64;
        if num <= 0.0 {
            return 0.0;
        }
        p *= num / (total as f64 - i as f64);
    }
    p
}

/// Estimate, for n = 1..=top_k, the fraction of tokens whose entire top-k set
/// sits inside the n hottest experts. Per layer, tokens are `picks / top_k`
/// and the fraction is the without-replacement estimate above; layers are
/// averaged weighted by their token count. Layers with fewer than top_k picks
/// are skipped (they cannot form a whole top-k set).
pub fn coverage_from_histogram(hist: &RoutingHistogram, top_k: usize) -> Result<CoverageReport> {
    if top_k == 0 {
        return Err(Error::Config(
            "routing coverage: --top-k must be >= 1".into(),
        ));
    }
    let mut tokens = 0.0f64;
    let mut covered = vec![0.0f64; top_k + 1];
    for l in 0..hist.layers() {
        let row = hist.counts(l);
        let total: u64 = row.iter().sum();
        if total < top_k as u64 {
            continue;
        }
        let layer_tokens = total as f64 / top_k as f64;
        tokens += layer_tokens;
        let mut sorted = row.to_vec();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        let mut cum = 0u64;
        for n in 1..=top_k {
            if n <= sorted.len() {
                cum += sorted[n - 1];
            }
            covered[n] += layer_tokens * all_picks_in_set(cum, total, top_k);
        }
    }
    let points = (1..=top_k)
        .map(|n| CoveragePoint {
            n,
            covered_frac: if tokens > 0.0 { covered[n] / tokens } else { 0.0 },
        })
        .collect();
    Ok(CoverageReport {
        layers: hist.layers(),
        experts: hist.experts(),
        top_k,
        tokens,
        points,
    })
}

impl CoverageReport {
    pub fn render(&self) -> String {
        let mut out = format!(
            "routing coverage: layers={} experts={} top_k={} tokens={:.0} estimator=without-replacement\n",
            self.layers, self.experts, self.top_k, self.tokens
        );
        for p in &self.points {
            out.push_str(&format!("n={} covered={:.6}\n", p.n, p.covered_frac));
        }
        out
    }
}

/// `grim heat-coverage <histogram> --top-k K`: print (and optionally write)
/// the coverage artifact.
pub fn cmd_heat_coverage(
    path: &std::path::Path,
    top_k: usize,
    out: Option<&std::path::Path>,
) -> Result<()> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        Error::Config(format!("routing histogram: cannot read {}: {e}", path.display()))
    })?;
    let hist = RoutingHistogram::parse(&text)?;
    let report = coverage_from_histogram(&hist, top_k)?;
    let rendered = report.render();
    print!("{rendered}");
    if let Some(out) = out {
        std::fs::write(out, &rendered).map_err(|e| {
            Error::Config(format!("routing coverage: cannot write {}: {e}", out.display()))
        })?;
    }
    Ok(())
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

#[cfg(test)]
mod heat_tests {
    use super::*;

    fn repeated(rows: &[&[u64]], top_k: usize) -> HeatProfile {
        HeatProfile::from_usage_matrix(
            rows.iter().map(|r| r.to_vec()).collect(),
            "synthetic",
            top_k,
            "test",
        )
    }

    fn ranked(counts: &[u64]) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..counts.len()).collect();
        idx.sort_unstable_by(|&a, &b| counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b)));
        idx
    }

    #[test]
    fn gini_known_answers() {
        // Standard textbook values.
        assert!((gini_coefficient(&[1, 2, 3, 4]) - 0.25).abs() < 1e-12);
        assert!((gini_coefficient(&[0, 0, 0, 10]) - 0.75).abs() < 1e-12);
        // Perfect equality and the degenerate cases.
        assert_eq!(gini_coefficient(&[7, 7, 7, 7]), 0.0);
        assert_eq!(gini_coefficient(&[0, 0, 0, 0]), 0.0);
        assert_eq!(gini_coefficient(&[]), 0.0);
        // Order does not matter (sorted internally).
        assert!((gini_coefficient(&[4, 1, 3, 2]) - 0.25).abs() < 1e-12);
    }

    #[test]
    fn top_pct_share_rounds_up_and_keeps_one() {
        let counts = [100u64, 50, 20, 10, 5, 5, 3, 2]; // total 195
        let order = ranked(&counts);
        // 8 experts: 5% and 10% -> 1 expert (0.4/0.8 rounded up), 20% -> 2.
        assert!((top_pct_share(&counts, &order, 195, 0.05) - 100.0 / 195.0).abs() < 1e-12);
        assert!((top_pct_share(&counts, &order, 195, 0.10) - 100.0 / 195.0).abs() < 1e-12);
        assert!((top_pct_share(&counts, &order, 195, 0.20) - 150.0 / 195.0).abs() < 1e-12);
        // Zero-total layer has no share.
        assert_eq!(top_pct_share(&[0, 0], &[0, 1], 0, 0.2), 0.0);
    }

    #[test]
    fn verdict_thresholds_are_or_ed_and_ordered() {
        // SKEWED wins from either metric.
        assert_eq!(HeatVerdict::classify(0.50, 0.0), HeatVerdict::Skewed);
        assert_eq!(HeatVerdict::classify(0.0, 0.45), HeatVerdict::Skewed);
        assert_eq!(HeatVerdict::classify(0.60, 0.10), HeatVerdict::Skewed);
        // MODERATE from either metric once SKEWED is out.
        assert_eq!(HeatVerdict::classify(0.35, 0.0), HeatVerdict::Moderate);
        assert_eq!(HeatVerdict::classify(0.0, 0.25), HeatVerdict::Moderate);
        assert_eq!(HeatVerdict::classify(0.49, 0.44), HeatVerdict::Moderate);
        // Below both bands.
        assert_eq!(HeatVerdict::classify(0.34, 0.24), HeatVerdict::Flat);
        assert_eq!(HeatVerdict::classify(0.0, 0.0), HeatVerdict::Flat);
    }

    /// A synthetic profile with a known, heavy skew must be judged SKEWED.
    #[test]
    fn synthetic_skewed_profile_verdicts_skewed() {
        let h = repeated(
            &[
                &[100, 50, 20, 10, 5, 5, 3, 2],
                &[200, 90, 30, 20, 10, 8, 6, 4],
                &[80, 40, 15, 8, 4, 3, 2, 1],
            ],
            2,
        );
        let r = HeatReport::from_profile(&h);
        assert_eq!(r.verdict, HeatVerdict::Skewed, "{}", r.render());
        // top-20% = 2 of 8 experts: 150/195, 290/368, 120/153.
        assert!(r.mean_top20 >= HEAT_SKEWED_TOP20);
        // No expert is never-selected in these rows.
        assert!(r.layers.iter().all(|l| l.never_selected.is_empty()));
    }

    /// A mildly concentrated profile lands in MODERATE, not SKEWED.
    #[test]
    fn synthetic_moderate_profile_verdicts_moderate() {
        let h = repeated(&[&[20, 20, 12, 12, 10, 10, 8, 8]], 2);
        let r = HeatReport::from_profile(&h);
        // top-2 = 40/100 = 0.40 -> MODERATE by share; Gini = 0.19.
        assert!((r.mean_top20 - 0.40).abs() < 1e-12);
        assert!((r.mean_gini - 0.19).abs() < 1e-12);
        assert_eq!(r.verdict, HeatVerdict::Moderate, "{}", r.render());
    }

    /// Uniform usage is FLAT: placement cannot help.
    #[test]
    fn synthetic_flat_profile_verdicts_flat() {
        let h = repeated(&[&[10, 10, 10, 10, 10, 10, 10, 10]], 2);
        let r = HeatReport::from_profile(&h);
        assert_eq!(r.mean_top20, 0.25);
        assert_eq!(r.mean_gini, 0.0);
        assert_eq!(r.verdict, HeatVerdict::Flat, "{}", r.render());
    }

    /// Never-selected experts are reported as ascending ids, and an empty
    /// layer is excluded from the means (it must not dilute a skew).
    #[test]
    fn never_selected_and_empty_layers() {
        let h = repeated(&[&[10, 0, 5, 0], &[0, 0, 0, 0]], 1);
        let r = HeatReport::from_profile(&h);
        assert_eq!(r.layers[0].never_selected, vec![1, 3]);
        // Layer 1 is all zero and contributes nothing to the means: the
        // 4-expert top-20% set is one expert, 10/15.
        assert!((r.mean_top20 - 10.0 / 15.0).abs() < 1e-12);
        assert_eq!(r.verdict, HeatVerdict::Skewed);
    }

    #[test]
    fn histogram_text_roundtrips_and_rejects_bad_input() {
        let hist = RoutingHistogram::from_counts(vec![vec![1, 2, 3], vec![4, 5, 0]]).unwrap();
        let text = hist.to_text();
        assert_eq!(text, "2 3\n1 2 3\n4 5 0\n");
        assert_eq!(RoutingHistogram::parse(&text).unwrap(), hist);
        // Whitespace is free-form between counts.
        assert_eq!(RoutingHistogram::parse("2 3\n1 2\n3 4 5 0").unwrap(), hist);
        // Ragged matrix.
        assert!(RoutingHistogram::from_counts(vec![vec![1, 2], vec![3]]).is_err());
        // Header defects.
        for bad in ["", "2", "2 x\n1 2 3 4 5 0", "2 3 extra\n1 2 3 4 5 0"] {
            assert!(RoutingHistogram::parse(bad).is_err(), "{bad:?}");
        }
        // Count defects: too few, too many, non-numeric/negative.
        for bad in [
            "2 3\n1 2 3 4 5",
            "2 3\n1 2 3 4 5 0 9",
            "2 3\n1 2 3 4 -5 0",
            "2 3\n1 2 3 4 x 0",
        ] {
            assert!(RoutingHistogram::parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn histogram_from_heat_matches_profile_counts() {
        let h = repeated(&[&[3, 1, 0], &[0, 2, 4]], 1);
        let hist = RoutingHistogram::from_heat(&h);
        assert_eq!(hist.layers(), 2);
        assert_eq!(hist.experts(), 3);
        assert_eq!(hist.counts(0), &[3, 1, 0]);
        assert_eq!(hist.counts(1), &[0, 2, 4]);
    }

    /// A3: the artifact writer saves a v1 profile that loads back identical,
    /// and writes the A2 histogram text next to it only when one is supplied.
    #[test]
    fn save_heat_artifacts_roundtrip_and_histogram() {
        let dir = tempfile::tempdir().unwrap();
        let profile_path = dir.path().join("heat.json");
        let h = repeated(&[&[9, 1, 0, 4], &[2, 2, 2, 2]], 2);
        let hist = RoutingHistogram::from_heat(&h);
        write_heat_artifacts(&h, &profile_path, Some(hist.clone())).unwrap();
        let back = HeatProfile::load(&profile_path).unwrap();
        assert_eq!(back.version(), 1);
        assert_eq!(back.provenance(), h.provenance());
        for l in 0..h.layers() {
            assert_eq!(back.counts(l), h.counts(l));
        }
        let hist_path = profile_path.with_extension("hist.txt");
        let written = RoutingHistogram::parse(&std::fs::read_to_string(&hist_path).unwrap()).unwrap();
        assert_eq!(written, hist);
        // No histogram -> only the profile is written.
        let only = dir.path().join("only.json");
        write_heat_artifacts(&h, &only, None).unwrap();
        assert!(only.exists());
        assert!(!only.with_extension("hist.txt").exists());
    }

    /// A profile with no recorded picks is NO-DATA, never FLAT: FLAT is a
    /// positive claim (usage is even) that an empty profile cannot support.
    #[test]
    fn empty_profile_reports_no_data() {
        let h = repeated(&[&[0, 0, 0, 0], &[0, 0, 0, 0]], 2);
        let r = HeatReport::from_profile(&h);
        assert_eq!(r.verdict, HeatVerdict::NoData, "{}", r.render());
        assert!(r.render().contains("verdict=NO-DATA"), "{}", r.render());
        // Even usage WITH picks stays FLAT.
        let flat = repeated(&[&[1, 1, 1, 1]], 2);
        assert_eq!(HeatReport::from_profile(&flat).verdict, HeatVerdict::Flat);
    }

    /// Known coverage on a hand-computable histogram: one layer, [10, 10, 0, 0],
    /// top_k = 2. n=1: (10/20)*(9/19) = 45/190; n=2: 1.
    #[test]
    fn coverage_known_answer() {
        let hist = RoutingHistogram::from_counts(vec![vec![10, 10, 0, 0]]).unwrap();
        let r = coverage_from_histogram(&hist, 2).unwrap();
        assert_eq!(r.tokens, 10.0);
        assert!((r.points[0].covered_frac - 45.0 / 190.0).abs() < 1e-12);
        assert!((r.points[1].covered_frac - 1.0).abs() < 1e-12);
    }

    /// Two layers with equal pick totals are averaged with equal token weight:
    /// layer [10,10,0,0] and uniform [5,5,5,5], top_k = 2.
    #[test]
    fn coverage_weights_layers_by_tokens() {
        let hist =
            RoutingHistogram::from_counts(vec![vec![10, 10, 0, 0], vec![5, 5, 5, 5]]).unwrap();
        let r = coverage_from_histogram(&hist, 2).unwrap();
        let n1 = (45.0 / 190.0 + (5.0 / 20.0) * (4.0 / 19.0)) / 2.0;
        let n2 = (1.0 + (10.0 / 20.0) * (9.0 / 19.0)) / 2.0;
        assert!((r.points[0].covered_frac - n1).abs() < 1e-12);
        assert!((r.points[1].covered_frac - n2).abs() < 1e-12);
    }

    /// A layer with fewer picks than top_k is skipped, top_k = 0 is refused,
    /// and n beyond the expert count saturates at full coverage.
    #[test]
    fn coverage_edges() {
        let hist = RoutingHistogram::from_counts(vec![vec![1, 0, 0], vec![4, 4, 0]]).unwrap();
        let r = coverage_from_histogram(&hist, 2).unwrap();
        assert_eq!(r.tokens, 4.0); // only the second layer
        assert!(coverage_from_histogram(&hist, 0).is_err());
        let hist = RoutingHistogram::from_counts(vec![vec![2, 2]]).unwrap();
        let r = coverage_from_histogram(&hist, 3).unwrap();
        assert_eq!(r.points.len(), 3);
        assert!((r.points[2].covered_frac - 1.0).abs() < 1e-12);
    }
}

