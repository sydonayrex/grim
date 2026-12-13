//! Integration tests for the local-first training dashboard backend.
//!
//! Covers discovery (models/datasets), training-job state machine, ROCm
//! device probe, and the axum HTTP routes that the React UI consumes.

use std::collections::HashMap;
use std::path::Path;

use grim_format::gguf::{GGUF_MAGIC, GGUF_VERSION, GgufFile, GgufTensorInfo, GgufValue};
use grim_garage::discovery::{
    ModelEntry, discover_convertible_models, discover_datasets, discover_models,
};
use grim_garage::jobs::{JobId, JobRegistry, JobStatus, RankMetric, TrainingJob};
use grim_garage::rocm::{RocmDeviceInfo, probe_rocm_devices};
use tempfile::tempdir;
use tower::ServiceExt;

/// Env is process-global and the convergence test toggles `GRIM_FUSED_CE`, so every
/// test that runs the training worker takes this lock.
static WORKER_ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn write_minimal_gguf(path: &Path, tensor_name: &str, payload_bytes: Vec<u8>) {
    let tensor = GgufTensorInfo {
        name: tensor_name.to_string(),
        dims: vec![1u64],
        offset: 0,
        size_bytes: payload_bytes.len() as u64,
        dtype: grim_format::gguf::GgufDType::F32,
    };
    let gguf = GgufFile {
        version: GGUF_VERSION,
        tensor_count: 1,
        metadata: HashMap::from([(
            "general.architecture".to_string(),
            GgufValue::String("llama".to_string()),
        )]),
        tensors: vec![tensor],
        data_start: 0,
    };

    // Direct write using GGUF header spec — matches the discovery reader.
    use std::io::Write;
    let mut buf: Vec<u8> = Vec::new();
    buf.write_all(&GGUF_MAGIC.to_le_bytes()).unwrap();
    buf.write_all(&gguf.version.to_le_bytes()).unwrap();
    buf.write_all(&(gguf.tensor_count as u64).to_le_bytes())
        .unwrap();
    buf.write_all(&(gguf.metadata.len() as u64).to_le_bytes())
        .unwrap();

    for (k, v) in &gguf.metadata {
        let kb = k.as_bytes();
        buf.write_all(&(kb.len() as u64).to_le_bytes()).unwrap();
        buf.write_all(kb).unwrap();
        if let GgufValue::String(s) = v {
            buf.write_all(&8u32.to_le_bytes()).unwrap();
            let sb = s.as_bytes();
            buf.write_all(&(sb.len() as u64).to_le_bytes()).unwrap();
            buf.write_all(sb).unwrap();
        }
    }

    for t in &gguf.tensors {
        let nb = t.name.as_bytes();
        buf.write_all(&(nb.len() as u64).to_le_bytes()).unwrap();
        buf.write_all(nb).unwrap();
        buf.write_all(&(t.dims.len() as u32).to_le_bytes()).unwrap();
        for d in &t.dims {
            buf.write_all(&d.to_le_bytes()).unwrap();
        }
        let dtype_tag: u32 = match t.dtype {
            grim_format::gguf::GgufDType::F32 => 6,
            grim_format::gguf::GgufDType::F16 => 5,
            grim_format::gguf::GgufDType::Q4K => 12,
            grim_format::gguf::GgufDType::Q5K => 13,
            grim_format::gguf::GgufDType::Q6K => 14,
            grim_format::gguf::GgufDType::Q8_0 => 8,
            _ => 6,
        };
        buf.write_all(&dtype_tag.to_le_bytes()).unwrap();
        buf.write_all(&t.offset.to_le_bytes()).unwrap();
    }

    // Align data region to 32 bytes.
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    buf.extend_from_slice(&payload_bytes);

    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&buf).unwrap();
}

/// Write a complete tiny Llama GGUF (vocab=64, hidden=16, heads=4, kv=4,
/// head_dim=4, layers=1, ffn=32) that `GgufProvider::open` can read and the
/// SFT worker can actually run real forward steps against. Every tensor that
/// the head loaders and `LlamaBlock::load` ask for is present with the exact
/// expected shape (`WeightSource::get` compares raw shape to expected shape;
/// GGUF stores dims reversed, so we write `shape.reverse()`). Linear weights
/// are GGUF-native `[out, in]` row-major, matching `Linear::load(ws, in, out)`
/// which calls `get([out, in])`: `wq/wk/wv` = `[hidden, n_heads*head_dim]`,
/// `wo` = `[n_heads*head_dim, hidden]`, `w_gate/w_up` = `[ffn, hidden]`,
/// `w_down` = `[hidden, ffn]`, `token_embd`/`output` = `[vocab, hidden]`.
fn write_tiny_llama_gguf(path: &Path) {
    write_tiny_llama_gguf_layers(path, 1)
}

/// Same fixture with `layers` decoder blocks, for gates that need more than
/// one layer (LISA freeze/unfreeze never freezes anything on a 1-layer model).
fn write_tiny_llama_gguf_layers(path: &Path, layers: u64) {
    write_tiny_llama_gguf_scaled(path, layers, 1.0)
}

/// Same fixture with every weight fill scaled by `scale`; a teacher built with
/// `scale != 1.0` is a genuinely different model (an identical teacher makes
/// distillation's KL exactly zero, which trains nothing).
fn write_tiny_llama_gguf_scaled(path: &Path, layers: u64, scale: f32) {
    use grim_format::gguf::GgufValue;

    const VOCAB: u64 = 64;
    const HIDDEN: u64 = 16;
    const HEADS: u64 = 4;
    const KV_HEADS: u64 = 4;
    const HEAD_DIM: u64 = 4;
    const FFN: u64 = 32;

    let metadata: HashMap<String, GgufValue> = HashMap::from([
        (
            "general.architecture".into(),
            GgufValue::String("llama".into()),
        ),
        (
            "tokenizer.ggml.vocab_size".into(),
            GgufValue::Uint32(VOCAB as u32),
        ),
        (
            // A real (tiny) vocabulary so text encodes to distinct ids instead
            // of every character collapsing to the unknown token.
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array(
                {
                    let mut chars: Vec<char> = vec![' '];
                    chars.extend('a'..='z');
                    chars.extend('0'..='9');
                    chars.extend([
                        '.', ',', '!', '?', ':', ';', '"', '\'', '(', ')', '[', ']', '{', '}',
                        '-', '_', '/', '\\', '|', '=', '+', '*', '&', '^', '%', '$', '#',
                    ]);
                    assert_eq!(chars.len(), VOCAB as usize);
                    chars
                }
                .into_iter()
                .map(|c| GgufValue::String(c.to_string()))
                .collect(),
            ),
        ),
        (
            "llama.embedding_length".into(),
            GgufValue::Uint32(HIDDEN as u32),
        ),
        ("llama.block_count".into(), GgufValue::Uint32(layers as u32)),
        (
            "llama.attention.head_count".into(),
            GgufValue::Uint32(HEADS as u32),
        ),
        (
            "llama.attention.head_count_kv".into(),
            GgufValue::Uint32(KV_HEADS as u32),
        ),
        (
            "llama.attention.key_length".into(),
            GgufValue::Uint32(HEAD_DIM as u32),
        ),
        (
            "llama.feed_forward_length".into(),
            GgufValue::Uint32(FFN as u32),
        ),
        ("llama.context_length".into(), GgufValue::Uint32(128)),
        (
            "llama.attention.layer_norm_rms_eps".into(),
            GgufValue::Float32(1e-5),
        ),
        ("llama.rope.freq_base".into(), GgufValue::Float32(10000.0)),
    ]);

    // (name, row-major dims, fill value). Dims are reversed when written.
    // Non-trivial magnitudes: with tiny constant fills the LoRA delta lands below
    // one f32 ULP of the loss, which makes convergence assertions vacuous.
    let mut tensors: Vec<(String, Vec<u64>, f32)> = vec![
        ("token_embd.weight".into(), vec![VOCAB, HIDDEN], 0.1 * scale),
        ("output_norm.weight".into(), vec![HIDDEN], 1.0),
        ("output.weight".into(), vec![VOCAB, HIDDEN], 0.1 * scale),
    ];
    for layer in 0..layers {
        // Per-layer fill variation: identical layers would hide a mode that
        // updates the wrong layer.
        let fill = (0.1 + 0.01 * layer as f32) * scale;
        tensors.push((format!("layers.{layer}.attn_norm.weight"), vec![HIDDEN], 1.0));
        tensors.push((
            format!("layers.{layer}.attn.wq.weight"),
            vec![HIDDEN, HEADS * HEAD_DIM],
            fill,
        ));
        tensors.push((
            format!("layers.{layer}.attn.wk.weight"),
            vec![HIDDEN, KV_HEADS * HEAD_DIM],
            fill,
        ));
        tensors.push((
            format!("layers.{layer}.attn.wv.weight"),
            vec![HIDDEN, KV_HEADS * HEAD_DIM],
            fill,
        ));
        tensors.push((
            format!("layers.{layer}.attn.wo.weight"),
            vec![HEADS * HEAD_DIM, HIDDEN],
            fill,
        ));
        tensors.push((format!("layers.{layer}.ffn_norm.weight"), vec![HIDDEN], 1.0));
        tensors.push((
            format!("layers.{layer}.ffn.w_gate.weight"),
            vec![FFN, HIDDEN],
            fill,
        ));
        tensors.push((
            format!("layers.{layer}.ffn.w_up.weight"),
            vec![FFN, HIDDEN],
            fill,
        ));
        tensors.push((
            format!("layers.{layer}.ffn.w_down.weight"),
            vec![HIDDEN, FFN],
            fill,
        ));
    }

    let align32 = |n: u64| (n + 31) & !31;

    use std::io::Write;
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(metadata.len() as u64).to_le_bytes());

    for (k, v) in &metadata {
        let kb = k.as_bytes();
        buf.extend_from_slice(&(kb.len() as u64).to_le_bytes());
        buf.extend_from_slice(kb);
        match v {
            GgufValue::String(s) => {
                buf.extend_from_slice(&8u32.to_le_bytes());
                let sb = s.as_bytes();
                buf.extend_from_slice(&(sb.len() as u64).to_le_bytes());
                buf.extend_from_slice(sb);
            }
            GgufValue::Uint32(u) => {
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&u.to_le_bytes());
            }
            GgufValue::Float32(f) => {
                buf.extend_from_slice(&6u32.to_le_bytes());
                buf.extend_from_slice(&f.to_le_bytes());
            }
            GgufValue::Array(items) => {
                buf.extend_from_slice(&9u32.to_le_bytes());
                // Element type follows the array tag; the fixture only needs
                // string arrays (the tokenizer vocabulary).
                buf.extend_from_slice(&8u32.to_le_bytes());
                buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for item in items {
                    match item {
                        GgufValue::String(s) => {
                            let sb = s.as_bytes();
                            buf.extend_from_slice(&(sb.len() as u64).to_le_bytes());
                            buf.extend_from_slice(sb);
                        }
                        other => panic!("unsupported array element in fixture: {other:?}"),
                    }
                }
            }
            _ => panic!("unsupported metadata value in tiny-llama fixture"),
        }
    }

    // Data region is aligned to 32 and tensor offsets are relative to it.
    let infos_size: u64 = tensors
        .iter()
        .map(|(name, dims, _)| 8 + name.len() as u64 + 4 + 8 * dims.len() as u64 + 4 + 8)
        .sum();
    let data_start = align32(buf.len() as u64 + infos_size);

    let mut cursor = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut sizes = Vec::with_capacity(tensors.len());
    for (_, dims, _) in &tensors {
        let bytes = dims.iter().product::<u64>() * 4; // F32
        cursor = align32(cursor);
        offsets.push(cursor);
        sizes.push(bytes);
        cursor += bytes;
    }

    for ((name, dims, _), &offset) in tensors.iter().zip(&offsets) {
        let nb = name.as_bytes();
        buf.extend_from_slice(&(nb.len() as u64).to_le_bytes());
        buf.extend_from_slice(nb);
        let disk_dims: Vec<u64> = dims.iter().rev().copied().collect();
        buf.extend_from_slice(&(disk_dims.len() as u32).to_le_bytes());
        for d in &disk_dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes()); // GGUF dtype tag: F32
        buf.extend_from_slice(&offset.to_le_bytes());
    }

    while (buf.len() as u64) < data_start {
        buf.push(0);
    }

    for ((_, _, fill), (&offset, &bytes)) in tensors.iter().zip(offsets.iter().zip(&sizes)) {
        assert_eq!(
            buf.len() as u64,
            data_start + offset,
            "tensor layout mismatch"
        );
        for i in 0..bytes / 4 {
            // Deterministic per-element variation: a constant fill makes every
            // vocabulary row identical and pins the loss at ln(vocab), which
            // would make any convergence assertion vacuous.
            let v = fill * (0.5 + (((i * 37 + 11) % 101) as f32) / 100.0);
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&buf).unwrap();
}

// ----- discover_models -----

#[test]
fn discover_convertible_models_finds_gguf_in_directory() {
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny.gguf");
    write_minimal_gguf(&model_path, "blk.0.w", vec![0u8; 16]);

    let models = discover_convertible_models(dir.path()).expect("discover");
    assert_eq!(models.len(), 1);
    let m = &models[0];
    assert_eq!(m.id, "tiny.gguf");
    assert_eq!(m.format, "gguf");
    assert!(!m.is_grim);
}

#[test]
fn discover_models_finds_grim_extension_and_marks_is_grim() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("model.grim");
    write_minimal_gguf(&path, "w", vec![0u8; 16]);
    // Rename to look like .grim so the extension filter matches.
    let grim_path = dir.path().join("model.grim");
    std::fs::rename(&path, &grim_path).unwrap();

    let models = discover_models(dir.path()).expect("discover");
    assert_eq!(models.len(), 1);
    let m = &models[0];
    assert_eq!(m.format, "grim");
    assert!(m.is_grim);
}

#[test]
fn discover_models_ignores_non_model_files() {
    let dir = tempdir().unwrap();
    std::fs::write(dir.path().join("readme.txt"), b"hello").unwrap();
    std::fs::create_dir(dir.path().join("not_a_model")).unwrap();
    std::fs::write(dir.path().join("not_a_model").join("weights.bin"), b"\x00").unwrap();

    let models = discover_models(dir.path()).expect("discover");
    assert!(models.is_empty());
}

#[test]
fn discover_models_returns_empty_for_missing_directory() {
    let result = discover_models(Path::new("/does-not-exist/gracefully")).unwrap();
    assert!(result.is_empty());
}

#[test]
fn model_entry_round_trips_id_and_format() {
    let entry = ModelEntry::new("a.gguf", "/tmp/a.gguf", "gguf", false);
    assert_eq!(entry.id, "a.gguf");
    assert_eq!(entry.format, "gguf");
    assert!(!entry.is_grim);
}

// ----- discover_datasets -----

#[test]
fn discover_datasets_finds_jsonl_files() {
    let dir = tempdir().unwrap();
    std::fs::write(dir.path().join("train.jsonl"), "{}\n").unwrap();
    std::fs::write(dir.path().join("eval.jsonl"), "{}\n").unwrap();
    std::fs::write(dir.path().join("notes.txt"), "ignore me").unwrap();

    let datasets = discover_datasets(dir.path()).expect("discover");
    assert_eq!(datasets.len(), 2);
    let names: Vec<&str> = datasets.iter().map(|d| d.id.as_str()).collect();
    assert!(names.contains(&"train.jsonl"));
    assert!(names.contains(&"eval.jsonl"));
}

#[test]
fn discover_datasets_finds_parquet_files() {
    let dir = tempdir().unwrap();
    std::fs::write(dir.path().join("dataset.parquet"), b"PAR1").unwrap();
    let datasets = discover_datasets(dir.path()).expect("discover");
    assert_eq!(datasets.len(), 1);
    assert_eq!(datasets[0].id, "dataset.parquet");
}

#[test]
fn discover_datasets_empty_when_dir_missing() {
    let datasets = discover_datasets(Path::new("/no/such/dir")).unwrap();
    assert!(datasets.is_empty());
}

// ----- JobRegistry & TrainingJob -----

#[tokio::test]
async fn job_registry_starts_empty() {
    let reg = JobRegistry::new();
    assert_eq!(reg.list().await.len(), 0);
}

#[tokio::test]
async fn job_registry_creates_and_lists_pending_job() {
    let reg = JobRegistry::new();
    let id: JobId = reg
        .create(TrainingJob {
            model_path: "/tmp/model.gguf".into(),
            dataset_path: "/tmp/data.jsonl".into(),
            training_mode: grim_garage::jobs::TrainingMode::Lora,
            lora_rank: 16,
            learning_rate: 2e-5,
            epochs: 1,
            rocm_fusion_rmsnorm_matmul: true,
            rocm_fusion_qkv_attention: false,
            ..Default::default()
        })
        .await
        .expect("create");
    let list = reg.list().await;
    assert_eq!(list.len(), 1);
    let job = reg.get(&id).await.expect("get");
    assert_eq!(job.status, JobStatus::Pending);
    assert_eq!(job.model_path, "/tmp/model.gguf");
}

#[tokio::test]
async fn job_registry_rejects_duplicate_id_returns_err() {
    let reg = JobRegistry::new();
    let job = TrainingJob {
        model_path: "/m.gguf".into(),
        dataset_path: "/d.jsonl".into(),
        training_mode: grim_garage::jobs::TrainingMode::Bf16Full,
        lora_rank: 8,
        learning_rate: 1e-5,
        epochs: 1,
        rocm_fusion_rmsnorm_matmul: false,
        rocm_fusion_qkv_attention: false,
        ..Default::default()
    };
    let id = reg.create(job.clone()).await.unwrap();
    let err = reg
        .insert_with_id(id, job)
        .await
        .expect_err("duplicate rejected");
    let _ = err;
}

#[test]
fn job_status_transitions_pending_to_running_to_completed() {
    let mut job = TrainingJob {
        model_path: "/m.gguf".into(),
        dataset_path: "/d.jsonl".into(),
        training_mode: grim_garage::jobs::TrainingMode::QLoRA,
        lora_rank: 32,
        learning_rate: 5e-5,
        epochs: 3,
        rocm_fusion_rmsnorm_matmul: true,
        rocm_fusion_qkv_attention: true,
        ..Default::default()
    };
    assert_eq!(job.status, JobStatus::Pending);
    job.status = JobStatus::Running;
    assert_eq!(job.status, JobStatus::Running);
    job.status = JobStatus::Completed;
    assert_eq!(job.status, JobStatus::Completed);
}

#[test]
fn job_metrics_append_and_read_back() {
    let mut job = TrainingJob {
        model_path: "/m.gguf".into(),
        dataset_path: "/d.jsonl".into(),
        training_mode: grim_garage::jobs::TrainingMode::Lora,
        lora_rank: 8,
        learning_rate: 2e-5,
        epochs: 1,
        rocm_fusion_rmsnorm_matmul: false,
        rocm_fusion_qkv_attention: false,
        ..Default::default()
    };
    job.push_metric(0, 2.31, 1024);
    job.push_metric(1, 1.98, 2048);
    assert_eq!(job.metrics.len(), 2);
    assert_eq!(job.metrics[0].step, 0);
    assert!((job.metrics[0].loss - 2.31).abs() < 1e-6);
    assert_eq!(job.metrics[0].tokens, 1024);
}

#[test]
fn job_status_round_trips_cancelled_through_serde_lowercase() {
    // Verify the wire-rename: serialized as lowercase "cancelled" for
    // parity with `status_label`/`JobSummary.status`.
    let s = serde_json::to_string(&JobStatus::Cancelled).expect("serialize");
    assert_eq!(s, "\"cancelled\"");
    let back: JobStatus = serde_json::from_str("\"cancelled\"").expect("deserialize");
    assert_eq!(back, JobStatus::Cancelled);
}

// PASSED: 2026-08-20 on gfx1036 (ROCm)
#[tokio::test]
async fn cancel_signals_worker_and_status_transitions_to_cancelled() {
    use std::sync::Arc;
    use std::time::Duration;

    // Env is process-global and the convergence test toggles GRIM_FUSED_CE.
    let _env = WORKER_ENV_LOCK.lock().await;

    // H1: cancelling a running worker must (a) stop the worker's loop, and
    // (b) leave the terminal status as `Cancelled` — never resurrected to
    // `Completed` by the still-running worker's natural-completion path.
    // SFT modes open the real base model, so provide a readable tiny Llama GGUF.
    // A per-test tempdir keeps parallel test binaries from sharing fixture files.
    let dir = tempdir().unwrap();
    let model_file = dir.path().join("cancel-test.gguf");
    write_tiny_llama_gguf(&model_file);
    let dataset_file = dir.path().join("cancel-test.jsonl");
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&dataset_file).expect("create test dataset");
        for i in 0..150 {
            writeln!(
                f,
                "{{\"text\": \"sample prompt and output text number {}\"}}",
                i
            )
            .unwrap();
        }
    }

    let reg = Arc::new(JobRegistry::new());
    let id = reg
        .create(TrainingJob {
            model_path: model_file.to_string_lossy().to_string(),
            dataset_path: dataset_file.to_string_lossy().to_string(),
            training_mode: grim_garage::jobs::TrainingMode::Lora,
            lora_rank: 8,
            learning_rate: 2e-5,
            epochs: 10, // 100 steps @ ~10ms ≈ 1s — long enough for cancel to land mid-loop
            ..Default::default()
        })
        .await
        .expect("create");

    // Run the worker so it transitions to Running + samples step 0.
    let reg_clone = Arc::clone(&reg);
    let worker_id = id.clone();
    tokio::spawn(async move {
        grim_garage::jobs::run_training_worker(reg_clone, worker_id).await;
    });

    // Wait for the worker to actually enter its loop (poll until status is
    // Running with at least one metric) so we don't race the autograd
    // init. Bounded — gives up to ~400 ms.
    for _ in 0..40 {
        if let Some(j) = reg.get(&id).await {
            if j.status == JobStatus::Running && !j.metrics.is_empty() {
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    // Fire cancellation via the atomic surface the HTTP `cancel_job` route
    // uses (`request_cancel`).
    let observed_status = reg.request_cancel(&id).await.expect("request_cancel");
    assert_eq!(observed_status, JobStatus::Cancelled);

    // Allow the worker's `select!` loop to observe the token and return.
    tokio::time::sleep(Duration::from_millis(60)).await;

    let snapshot = reg.get(&id).await.expect("job survives");
    assert_eq!(
        snapshot.status,
        JobStatus::Cancelled,
        "expected Cancelled, got {:?} (worker resurrect bug)",
        snapshot.status
    );
    // A cancelled job records the metrics emitted before the cancel; it
    // must NOT have reached the full 100 steps a 10-epoch run would emit.
    assert!(
        snapshot.metrics.len() < 100,
        "worker emitted {} metrics after cancel — ran to completion",
        snapshot.metrics.len()
    );
    // Sanity: at least one metric landed before the cancel (the worker
    // had clearly entered the loop).
    assert!(
        !snapshot.metrics.is_empty(),
        "worker never emitted a metric before cancel — did it start?"
    );
}

#[tokio::test]
async fn cancel_on_missing_job_returns_not_found() {
    use grim_garage::jobs::JobError;
    let reg = JobRegistry::new();
    let bogus = JobId("does-not-exist".into());
    match reg.cancel(&bogus).await {
        Err(JobError::NotFound(id)) => assert_eq!(id, "does-not-exist"),
        other => panic!("cancel: expected NotFound, got {other:?}"),
    }
    // The atomic surface used by the HTTP route must agree.
    match reg.request_cancel(&bogus).await {
        Err(JobError::NotFound(id)) => assert_eq!(id, "does-not-exist"),
        other => panic!("request_cancel: expected NotFound, got {other:?}"),
    }
}

#[tokio::test]
async fn update_status_and_broadcast_emits_terminal_completed_event() {
    use std::sync::Arc;

    // H3: a Completed/Cancelled/Failed transition must broadcast a
    // terminal `MetricStreamEvent` so SSE clients learn about it without
    // having to poll `/api/train/status`. The broadcast channel's sender
    // lives forever (held in the registry), so without this broadcast the
    // stream would never terminate on the happy path.
    let reg = Arc::new(JobRegistry::new());
    let id = reg
        .create(TrainingJob {
            model_path: "/tmp/broadcast-test.gguf".into(),
            dataset_path: "/tmp/broadcast-test.jsonl".into(),
            training_mode: grim_garage::jobs::TrainingMode::Lora,
            epochs: 1,
            ..Default::default()
        })
        .await
        .expect("create");

    // Subscribe FIRST so we observe the broadcast. A consumer subscribed
    // to the live metrics stream will receive the metric events plus the
    // terminal one (and the SSE handler keys off this terminal status).
    let mut rx = reg.subscribe_metrics();
    // Push one synthetic metric so a real terminal metric is read back.
    reg.append_metric(
        &id,
        grim_garage::jobs::Metric {
            step: 0,
            loss: 2.3,
            tokens: 512,
            grad_norm: 0.0,
            lr: 0.0,
            vram_used_mb: 0,
            samples_per_sec: 0.0,
            eval_loss: None,
        },
    )
    .await
    .expect("append");
    // Drain the per-step event; the next one must be the terminal.
    let _step0 = rx.recv().await.expect("recv step 0");
    reg.update_status_and_broadcast(&id, JobStatus::Completed)
        .await
        .expect("broadcast completed");
    let terminal = rx.recv().await.expect("recv terminal");
    assert_eq!(terminal.job_id, id.0);
    assert_eq!(terminal.status, JobStatus::Completed);
    // Terminal event carries the last recorded metric (step 0) — clients
    // can render the final loss curve point from the event alone.
    assert_eq!(terminal.metric.step, 0);
}

#[test]
fn roc_mdevice_info_serializes_name_fields() {
    let info = RocmDeviceInfo {
        ordinal: 0,
        name: "AMD Radeon RX 7900 XTX".into(),
        vendor: "AMD".into(),
        backend: "ROCm".into(),
        is_rocm_compliant: true,
        gcn_arch: "gfx1100".into(),
        vram_bytes: 16 * 1024 * 1024 * 1024,
        vram_used_bytes: 1024 * 1024 * 1024,
        wavefront_size: 32,
        wmma_supported: true,
        mfma_supported: false,
        xnack_enabled: false,
        compute_units: 84,
        max_threads_per_block: 1024,
        gpu_busy_percent: 25,
    };
    assert_eq!(info.ordinal, 0);
    assert_eq!(info.wavefront_size, 32);
    let _serde = serde_json::to_string(&info).expect("serialize");
}

// ----- M1: path traversal validation in start_training -----

/// Helper that mirrors the validation the start_training route must
/// perform before accepting a `model_path` / `dataset_path` field. The
/// helper intentionally lives at module scope (not inlined inside the
/// handler) so we can unit-test it without spinning up an axum router.
fn validate_job_path(value: &str) -> std::result::Result<(), String> {
    if value.contains("..") || value.contains('/') || value.contains('\\') {
        Err(format!(
            "invalid path: {value:?} contains traversal or separator"
        ))
    } else {
        Ok(())
    }
}

#[test]
fn path_traversal_validator_rejects_dotdot_in_model_path() {
    assert!(validate_job_path("../etc/cron.d/x").is_err());
    assert!(validate_job_path("/absolute/path").is_err());
    assert!(validate_job_path("normal.gguf").is_ok());
    assert!(validate_job_path("a\\b\\c.gguf").is_err());
}

#[tokio::test]
async fn start_training_route_rejects_path_traversal_in_model_path() {
    // M1: an `../` segment in model_path or dataset_path must be returned
    // as 400 BAD_REQUEST — never reach the registry or the worker. Pre-fix
    // the route accepts any string and the worker's sidecar write would
    // create directories under arbitrary attacker-controlled paths.
    use grim_garage::routes;
    use tower::ServiceExt;

    let state = routes::new_app_state();
    let app = routes::build_router(state);
    let body = serde_json::json!({
        "model_path": "../etc/cron.d/x",
        "dataset_path": "/data/safe.jsonl",
        "training_mode": "Lora"
    })
    .to_string();
    let resp = app
        .oneshot(
            axum::http::Request::builder()
                .method(axum::http::Method::POST)
                .uri("/api/train/start")
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        resp.status(),
        axum::http::StatusCode::BAD_REQUEST,
        "start_training must reject traversal in model_path"
    );
}

#[tokio::test]
async fn start_training_route_rejects_path_traversal_in_dataset_path() {
    // M1 symmetric: same defense on dataset_path.
    let state = grim_garage::routes::new_app_state();
    let app = grim_garage::routes::build_router(state);
    let body = serde_json::json!({
        "model_path": "/safe/model.gguf",
        "dataset_path": "../share/secrets.jsonl",
        "training_mode": "Lora"
    })
    .to_string();
    let resp = app
        .oneshot(
            axum::http::Request::builder()
                .method(axum::http::Method::POST)
                .uri("/api/train/start")
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        resp.status(),
        axum::http::StatusCode::BAD_REQUEST,
        "start_training must reject traversal in dataset_path"
    );
}

// ----- L5: ghost JobSummary defense -----

#[tokio::test]
async fn list_jobs_filters_out_empty_model_path_rows() {
    // L5: a job that ended up with an empty `model_path` (e.g. through a
    // pre-M1 race window or a future code path bypassing path validation)
    // must not be surfaced as a ghost card. The route layer filters empty
    // rows out post-snapshot. Hand-inject two jobs, one with model_path
    // empty, and assert only the well-formed one enters the response.
    let state = grim_garage::routes::new_app_state();
    let reg = &state.registry;
    let real_id = reg
        .create(TrainingJob {
            model_path: "real.gguf".into(),
            dataset_path: "data.jsonl".into(),
            training_mode: grim_garage::jobs::TrainingMode::Lora,
            ..Default::default()
        })
        .await
        .expect("create real");
    let ghost_id = reg
        .create(TrainingJob {
            model_path: String::new(),
            dataset_path: "data.jsonl".into(),
            training_mode: grim_garage::jobs::TrainingMode::Lora,
            ..Default::default()
        })
        .await
        .expect("create ghost");

    // Hand-mutate the ghost to match almost-real paths but with empty
    // model_path — the route filter keys on the post-M1 invariants
    // (non-empty model_path AND non-empty dataset_path).
    let app = grim_garage::routes::build_router(state.clone());
    let resp = app
        .oneshot(
            axum::http::Request::builder()
                .uri("/api/train/jobs")
                .body(axum::body::Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), axum::http::StatusCode::OK);
    let body_bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
    let jobs = body
        .get("jobs")
        .and_then(|j| j.as_array())
        .expect("jobs array");
    let ids: Vec<&str> = jobs
        .iter()
        .map(|j| j.get("job_id").and_then(|v| v.as_str()).unwrap_or_default())
        .collect();
    assert!(ids.contains(&real_id.0.as_str()), "real job missing");
    assert!(
        !ids.contains(&ghost_id.0.as_str()),
        "ghost (empty model_path) leaked into response: {ids:?}"
    );
}

#[tokio::test]
async fn job_registry_snapshot_is_consistent_under_concurrent_eviction() {
    // L5 race: with the OLD `list() + get()` two-step pattern, an
    // eviction between the two calls left a "ghost" placeholder in the
    // route response. The new `JobRegistry::snapshot` returns the full
    // `(id, status, TrainingJob)` triple under one read lock, so there is
    // no longer a window where an id appears in list() but vanishes
    // before get(). Verify the snapshot is internally consistent: every
    // returned id maps to the very TrainingJob that produced its status.
    use std::collections::HashSet;
    use std::sync::Arc;
    let reg = Arc::new(JobRegistry::new());
    for i in 0..16 {
        reg.create(TrainingJob {
            model_path: format!("m{i}.gguf"),
            dataset_path: format!("d{i}.jsonl"),
            training_mode: grim_garage::jobs::TrainingMode::Lora,
            lora_rank: 16,
            learning_rate: 2e-5,
            epochs: 1,
            ..Default::default()
        })
        .await
        .expect("create");
    }
    let snap = reg.snapshot().await;
    // Pin a specific expected count — if the snapshot ever drifts to a
    // partial list (regression of the L5 race), this fails. We don't
    // assert an id/job substring match because UUIDs are random and
    // independent of insertion content.
    assert_eq!(snap.len(), 16, "snapshot should enumerate all created jobs");
    let mut seen: HashSet<String> = HashSet::new();
    for (id, _status, job) in &snap {
        assert!(
            !job.model_path.is_empty(),
            "snapshot returned a job with empty path: id={}",
            id.0
        );
        seen.insert(id.0.clone());
    }
    assert_eq!(seen.len(), 16, "all snapshot ids must be unique");
}

#[tokio::test]
async fn rank_metrics_are_retained_in_job_snapshots() {
    let reg = JobRegistry::new();
    let id = reg.create(TrainingJob::default()).await.expect("create");
    reg.append_rank_metrics(
        &id,
        [RankMetric {
            step: 7,
            rank: 1,
            device_ordinal: 3,
            loss: 0.25,
            weight_share: 0.4,
            adapter_checksum: 0xfeed,
            step_time_ms: 12.5,
        }],
    )
    .await
    .expect("append rank metric");
    let snapshot = reg.snapshot().await;
    assert_eq!(snapshot[0].2.rank_metrics.len(), 1);
    let metric = &snapshot[0].2.rank_metrics[0];
    assert_eq!(metric.step, 7);
    assert_eq!(metric.rank, 1);
    assert_eq!(metric.device_ordinal, 3);
    assert_eq!(metric.adapter_checksum, 0xfeed);
    assert_eq!(metric.step_time_ms, 12.5);
}

#[test]
fn probe_rocm_devices_returns_vec_even_when_no_gpu() {
    // Probe does not require a real GPU; must return a Vec (possibly empty)
    // rather than panicking.
    let devs: Vec<RocmDeviceInfo> = probe_rocm_devices();
    // The result is either empty (no ROCm runtime) or populated from real HIP.
    for d in &devs {
        assert!(d.ordinal <= 64);
    }
}

// PASSED: 2026-08-20 on gfx1036 (ROCm)
#[tokio::test]
async fn test_garage_worker_soul_eater_mode() {
    use std::io::Write;
    use std::sync::Arc;

    // Env is process-global and the convergence test toggles GRIM_FUSED_CE.
    let _env = WORKER_ENV_LOCK.lock().await;

    // Per-test tempdir: fixed /tmp fixture names collide across parallel binaries.
    let dir = tempdir().unwrap();
    let dataset_file = dir.path().join("soul-eater-test.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_file).expect("create test dataset");
        for i in 0..10 {
            writeln!(f, "{{\"text\": \"soul eater test prompt {}\"}}", i).unwrap();
        }
    }
    let model_file = dir.path().join("soul-eater-test.gguf");
    write_tiny_llama_gguf(&model_file);

    let reg = Arc::new(JobRegistry::new());
    let id = reg
        .create(TrainingJob {
            model_path: model_file.to_string_lossy().to_string(),
            dataset_path: dataset_file.to_string_lossy().to_string(),
            training_mode: grim_garage::jobs::TrainingMode::SoulEater,
            lora_rank: 8,
            learning_rate: 1e-3,
            epochs: 1,
            ..Default::default()
        })
        .await
        .expect("create job");

    grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;
    let job = reg.get(&id).await.expect("get job");
    assert_eq!(job.status, JobStatus::Completed);
}

/// P0.1 gate: the SFT worker must actually move adapter weights and reduce the loss,
/// on the default CPU path AND with the fused linear-CE path forced on.
///
/// Before the tail-gradient fix this fails: the CE seed is placed on a leaf id
/// (no tape entry produces it), so backward visits zero entries, LoRA B stays
/// all-zero and the loss does not move.
#[tokio::test]
async fn sft_worker_updates_adapter_and_reduces_loss_on_both_ce_paths() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();

    for fused in [false, true] {
        // SAFETY: serialized by WORKER_ENV_LOCK; no other worker test reads this var.
        unsafe {
            if fused {
                std::env::set_var("GRIM_FUSED_CE", "1");
            } else {
                std::env::set_var("GRIM_FUSED_CE", "0");
            }
        }

        let model_path = dir.path().join(format!("tiny-{fused}.gguf"));
        write_tiny_llama_gguf(&model_path);
        let dataset_path = dir.path().join(format!("data-{fused}.jsonl"));
        {
            let mut f = std::fs::File::create(&dataset_path).unwrap();
            for i in 0..20 {
                writeln!(f, "{{\"text\": \"grim training probe {i} with a few words\"}}").unwrap();
            }
        }

        let reg = Arc::new(JobRegistry::new());
        let id = reg
            .create(TrainingJob {
                model_path: model_path.to_string_lossy().to_string(),
                dataset_path: dataset_path.to_string_lossy().to_string(),
                training_mode: grim_garage::jobs::TrainingMode::Lora,
                lora_rank: 4,
                learning_rate: 0.1,
                epochs: 1,
                ..Default::default()
            })
            .await
            .expect("create job");

        grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;

        let job = reg.get(&id).await.expect("get job");
        assert_eq!(job.status, JobStatus::Completed, "fused={fused}");
        assert!(job.metrics.len() >= 2, "fused={fused}: no metrics");
        let first = job.metrics.first().unwrap().loss as f32;
        let last = job.metrics.last().unwrap().loss as f32;
        assert!(
            last < first,
            "fused={fused}: loss did not decrease ({first} -> {last})"
        );
    }

    // SAFETY: still under WORKER_ENV_LOCK.
    unsafe { std::env::remove_var("GRIM_FUSED_CE") };
}

/// P0.2 gate: with accumulation the worker must keep gradients across micro-batches,
/// report the window mean (not 0), step once per window, and flush a trailing window.
///
/// Before the fix this fails: `zero_grads` ran at the top of every micro-step, the SFT
/// arm never incremented the loss accumulator (reported 0), and a partial trailing
/// window was discarded.
#[tokio::test]
async fn sft_worker_accumulates_and_flushes_trailing_window() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-accum.gguf");
    write_tiny_llama_gguf(&model_path);
    let dataset_path = dir.path().join("data-accum.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        // An odd line count makes the final accumulation window partial.
        for i in 0..21 {
            writeln!(f, "{{\"text\": \"accumulation probe {i} more words here\"}}").unwrap();
        }
    }

    let reg = Arc::new(JobRegistry::new());
    let id = reg
        .create(TrainingJob {
            model_path: model_path.to_string_lossy().to_string(),
            dataset_path: dataset_path.to_string_lossy().to_string(),
            training_mode: grim_garage::jobs::TrainingMode::Lora,
            lora_rank: 4,
            learning_rate: 0.1,
            epochs: 1,
            accumulation_steps: 2,
            ..Default::default()
        })
        .await
        .expect("create job");

    grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;

    let job = reg.get(&id).await.expect("get job");
    assert_eq!(job.status, JobStatus::Completed);
    assert!(job.metrics.len() >= 4, "too few metrics");
    // Every reported loss is the mean over a real window: non-zero and finite.
    for m in &job.metrics {
        assert!(m.loss.is_finite() && m.loss > 0.0, "bad loss {}", m.loss);
    }
    let first = job.metrics.first().unwrap().loss as f32;
    let last = job.metrics.last().unwrap().loss as f32;
    assert!(last < first, "loss did not decrease ({first} -> {last})");

    // One optimizer step per full window, plus at most one for the trailing partial
    // window. Metric step ids are the post-step counter, so they must be monotonic.
    let state =
        grim_format::train::TrainState::read(&format!("{}.train", model_path.display()))
            .unwrap()
            .expect("sidecar written");
    let last_step = job.metrics.last().unwrap().step;
    assert!(state.step > 0, "no optimizer step recorded");
    assert!(
        state.step >= last_step && state.step <= last_step + 1,
        "step bookkeeping: sidecar {} vs last metric {}",
        state.step,
        last_step
    );
    assert!(
        job.metrics.windows(2).all(|w| w[0].step <= w[1].step),
        "metric step ids must not go backwards"
    );
    assert!(
        job.metrics.iter().map(|m| m.step).collect::<std::collections::HashSet<_>>().len() >= 2,
        "expected at least two optimizer steps"
    );
}

/// P0.6 gate: `epochs > 1` must repeat the dataset (the loader used to be single-pass,
/// so extra epochs only inflated the step budget and then ended early).
#[tokio::test]
async fn sft_worker_repeats_dataset_across_epochs() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-epochs.gguf");
    write_tiny_llama_gguf(&model_path);
    let dataset_path = dir.path().join("data-epochs.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        for i in 0..10 {
            writeln!(f, "{{\"text\": \"epoch probe {i} some words\"}}").unwrap();
        }
    }

    let run = |epochs: u32| {
        let reg = Arc::new(JobRegistry::new());
        let model_path = model_path.clone();
        let dataset_path = dataset_path.clone();
        async move {
            let id = reg
                .create(TrainingJob {
                    model_path: model_path.to_string_lossy().to_string(),
                    dataset_path: dataset_path.to_string_lossy().to_string(),
                    training_mode: grim_garage::jobs::TrainingMode::Lora,
                    lora_rank: 4,
                    learning_rate: 0.05,
                    epochs,
                    shuffle: false,
                    ..Default::default()
                })
                .await
                .expect("create job");
            grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;
            let job = reg.get(&id).await.expect("get job");
            assert_eq!(job.status, JobStatus::Completed);
            job.metrics.len()
        }
    };

    let one = run(1).await;
    let two = run(2).await;
    assert!(one > 0, "epochs=1 produced no steps");
    assert!(
        two > one,
        "epochs=2 must run more steps than epochs=1 ({two} vs {one})"
    );
}

/// Phase 2 (RsLora) gate: the mode must change the math, not just the label.
/// Same data, seed and (no) shuffle for both runs, so a label-only mode would
/// produce a bit-identical loss trajectory.
#[tokio::test]
async fn sft_worker_rslora_changes_the_loss_trajectory() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-rslora.gguf");
    write_tiny_llama_gguf(&model_path);
    let dataset_path = dir.path().join("data-rslora.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        for i in 0..20 {
            writeln!(f, "{{\"text\": \"rslora probe {i} some words\"}}").unwrap();
        }
    }

    let run = |mode: grim_garage::jobs::TrainingMode| {
        let model_path = model_path.clone();
        let dataset_path = dataset_path.clone();
        async move {
            let reg = Arc::new(JobRegistry::new());
            let id = reg
                .create(TrainingJob {
                    model_path: model_path.to_string_lossy().to_string(),
                    dataset_path: dataset_path.to_string_lossy().to_string(),
                    training_mode: mode,
                    lora_rank: 4,
                    learning_rate: 0.05,
                    epochs: 1,
                    shuffle: false,
                    seed: Some(0),
                    ..Default::default()
                })
                .await
                .expect("create job");
            grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;
            let job = reg.get(&id).await.expect("get job");
            assert_eq!(job.status, JobStatus::Completed, "{mode:?}");
            job.metrics.iter().map(|m| m.loss).collect::<Vec<_>>()
        }
    };

    let lora = run(grim_garage::jobs::TrainingMode::Lora).await;
    let rslora = run(grim_garage::jobs::TrainingMode::RsLora).await;
    assert!(!lora.is_empty() && !rslora.is_empty());
    assert!(lora.last().unwrap() < lora.first().unwrap());
    assert!(rslora.last().unwrap() < rslora.first().unwrap());
    assert_ne!(
        lora.last().unwrap().to_bits(),
        rslora.last().unwrap().to_bits(),
        "RsLoRA must change the math, not just the label"
    );
}

/// Phase 2 (OmniGrad) gate: the router must actually transform gradients.
/// A 0.5 per-layer LR has to produce a different trajectory than plain LoRA.
#[tokio::test]
async fn sft_worker_omnigrad_routes_gradients() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-omni.gguf");
    write_tiny_llama_gguf(&model_path);
    let dataset_path = dir.path().join("data-omni.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        for i in 0..20 {
            writeln!(f, "{{\"text\": \"omnigrad probe {i} some words\"}}").unwrap();
        }
    }

    let run = |mode: grim_garage::jobs::TrainingMode, scale: f32, phase_steps: u32| {
        let model_path = model_path.clone();
        let dataset_path = dataset_path.clone();
        async move {
            let reg = Arc::new(JobRegistry::new());
            let id = reg
                .create(TrainingJob {
                    model_path: model_path.to_string_lossy().to_string(),
                    dataset_path: dataset_path.to_string_lossy().to_string(),
                    training_mode: mode,
                    lora_rank: 4,
                    learning_rate: 0.05,
                    epochs: 1,
                    shuffle: false,
                    seed: Some(0),
                    mode_options: grim_garage::jobs::ModeOptions {
                        omnigrad_layer_lr_scale: scale,
                        omnigrad_phase_steps: phase_steps,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .await
                .expect("create job");
            grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;
            let job = reg.get(&id).await.expect("get job");
            assert_eq!(job.status, JobStatus::Completed, "{mode:?}");
            job.metrics.iter().map(|m| m.loss).collect::<Vec<_>>()
        }
    };

    let lora = run(grim_garage::jobs::TrainingMode::Lora, 1.0, 0).await;
    // Phase gate opens partway through: the first micro-steps get zeroed grads,
    // so the trajectory must differ from plain LoRA.
    let omni = run(grim_garage::jobs::TrainingMode::OmniGrad, 0.5, 3).await;
    assert!(!lora.is_empty() && !omni.is_empty());
    assert!(omni.last().unwrap() < omni.first().unwrap());
    assert_ne!(
        lora.last().unwrap().to_bits(),
        omni.last().unwrap().to_bits(),
        "OmniGrad must transform gradients, not just relabel the mode"
    );
}

/// Phase 2 (OmniloPrune) gate: at the warmup boundary the registry is rebuilt
/// with an allocated rank (budget 8 vs base rank 4), so the trajectory must
/// differ from plain LoRA and still converge.
#[tokio::test]
async fn sft_worker_omnilo_prune_reallocates() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-omnilo.gguf");
    write_tiny_llama_gguf(&model_path);
    let dataset_path = dir.path().join("data-omnilo.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        for i in 0..20 {
            writeln!(f, "{{\"text\": \"omnilo probe {i} some words\"}}").unwrap();
        }
    }

    let run = |mode: grim_garage::jobs::TrainingMode, budget: u32| {
        let model_path = model_path.clone();
        let dataset_path = dataset_path.clone();
        async move {
            let reg = Arc::new(JobRegistry::new());
            let id = reg
                .create(TrainingJob {
                    model_path: model_path.to_string_lossy().to_string(),
                    dataset_path: dataset_path.to_string_lossy().to_string(),
                    training_mode: mode,
                    lora_rank: 4,
                    learning_rate: 0.05,
                    epochs: 1,
                    shuffle: false,
                    seed: Some(0),
                    mode_options: grim_garage::jobs::ModeOptions {
                        omnilo_rank_budget: budget,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .await
                .expect("create job");
            grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;
            let job = reg.get(&id).await.expect("get job");
            assert_eq!(job.status, JobStatus::Completed, "{mode:?}");
            job.metrics.iter().map(|m| m.loss).collect::<Vec<_>>()
        }
    };

    let lora = run(grim_garage::jobs::TrainingMode::Lora, 0).await;
    let omnilo = run(grim_garage::jobs::TrainingMode::OmniloPrune, 8).await;
    assert!(!lora.is_empty() && !omnilo.is_empty());
    assert!(omnilo.last().unwrap() < omnilo.first().unwrap());
    assert_ne!(
        lora.last().unwrap().to_bits(),
        omnilo.last().unwrap().to_bits(),
        "OmniloPrune must reallocate ranks, not just relabel the mode"
    );
}

/// Phase 2 gate for the two pre-existing special modes: SoulEater forces
/// spectral init + Muon, SpectralQLoRA forces Muon. Both must produce a
/// different trajectory than plain LoRA under identical data/seed/order.
#[tokio::test]
async fn sft_worker_soul_eater_and_spectral_change_trajectories() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-special.gguf");
    write_tiny_llama_gguf(&model_path);
    let dataset_path = dir.path().join("data-special.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        for i in 0..20 {
            writeln!(f, "{{\"text\": \"special mode probe {i} some words\"}}").unwrap();
        }
    }

    let run = |mode: grim_garage::jobs::TrainingMode| {
        let model_path = model_path.clone();
        let dataset_path = dataset_path.clone();
        async move {
            let reg = Arc::new(JobRegistry::new());
            let id = reg
                .create(TrainingJob {
                    model_path: model_path.to_string_lossy().to_string(),
                    dataset_path: dataset_path.to_string_lossy().to_string(),
                    training_mode: mode,
                    lora_rank: 4,
                    learning_rate: 0.05,
                    epochs: 1,
                    shuffle: false,
                    seed: Some(0),
                    ..Default::default()
                })
                .await
                .expect("create job");
            grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;
            let job = reg.get(&id).await.expect("get job");
            assert_eq!(job.status, JobStatus::Completed, "{mode:?}");
            job.metrics.last().expect("metrics").loss.to_bits()
        }
    };

    let lora = run(grim_garage::jobs::TrainingMode::Lora).await;
    let soul = run(grim_garage::jobs::TrainingMode::SoulEater).await;
    let spectral = run(grim_garage::jobs::TrainingMode::SpectralQLoRA).await;
    assert_ne!(lora, soul, "SoulEater must change the math");
    assert_ne!(lora, spectral, "SpectralQLoRA must change the math");
    assert_ne!(soul, spectral, "the two special modes must differ");
}

/// Phase 3 (TurboFinetune) gate: the LISA freeze/unfreeze schedule on a
/// 3-layer model must change the trajectory vs plain LoRA under identical
/// data/seed/order, and the run must complete.
#[tokio::test]
async fn sft_worker_turbo_finetune_lisa_changes_trajectory() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-turbo.gguf");
    write_tiny_llama_gguf_layers(&model_path, 3);
    let dataset_path = dir.path().join("data-turbo.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        for i in 0..20 {
            writeln!(f, "{{\"text\": \"turbo lisa probe {i} some words\"}}").unwrap();
        }
    }

    let run = |mode: grim_garage::jobs::TrainingMode, lisa_interval: u32| {
        let model_path = model_path.clone();
        let dataset_path = dataset_path.clone();
        async move {
            let reg = Arc::new(JobRegistry::new());
            let id = reg
                .create(TrainingJob {
                    model_path: model_path.to_string_lossy().to_string(),
                    dataset_path: dataset_path.to_string_lossy().to_string(),
                    training_mode: mode,
                    lora_rank: 4,
                    learning_rate: 0.05,
                    epochs: 1,
                    shuffle: false,
                    seed: Some(0),
                    mode_options: grim_garage::jobs::ModeOptions {
                        lisa_interval,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .await
                .expect("create job");
            grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;
            let job = reg.get(&id).await.expect("get job");
            assert_eq!(job.status, JobStatus::Completed, "{mode:?}");
            job.metrics.last().expect("metrics").loss.to_bits()
        }
    };

    let lora = run(grim_garage::jobs::TrainingMode::Lora, 1).await;
    let turbo = run(grim_garage::jobs::TrainingMode::TurboFinetune, 1).await;
    assert_ne!(lora, turbo, "LISA freeze/unfreeze must change the math");
}

/// Phase 3 (CompressDistill) gate: the teacher forward and the temperature-
/// scaled KL run end to end through the worker, the loss decreases, and the
/// trajectory differs from plain cross-entropy LoRA under identical data.
#[tokio::test]
async fn sft_worker_compress_distill_trains_against_teacher() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-distill.gguf");
    write_tiny_llama_gguf(&model_path);
    // A genuinely different teacher: same architecture, different weights.
    let teacher_path = dir.path().join("tiny-distill-teacher.gguf");
    write_tiny_llama_gguf_scaled(&teacher_path, 1, 1.5);
    let dataset_path = dir.path().join("data-distill.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        for i in 0..20 {
            writeln!(f, "{{\"text\": \"distill probe {i} some words\"}}").unwrap();
        }
    }

    let run = |mode: grim_garage::jobs::TrainingMode| {
        let model_path = model_path.clone();
        let teacher_path = teacher_path.clone();
        let dataset_path = dataset_path.clone();
        async move {
            let reg = Arc::new(JobRegistry::new());
            let id = reg
                .create(TrainingJob {
                    model_path: model_path.to_string_lossy().to_string(),
                    dataset_path: dataset_path.to_string_lossy().to_string(),
                    training_mode: mode,
                    lora_rank: 4,
                    learning_rate: 0.05,
                    epochs: 1,
                    shuffle: false,
                    seed: Some(0),
                    mode_options: grim_garage::jobs::ModeOptions {
                        teacher_model_path: Some(teacher_path.to_string_lossy().to_string()),
                        distill_temperature: 2.0,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .await
                .expect("create job");
            grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;
            let job = reg.get(&id).await.expect("get job");
            assert_eq!(job.status, JobStatus::Completed, "{mode:?}");
            assert!(job.metrics.len() >= 2, "no metrics for {mode:?}");
            let first = job.metrics.first().unwrap().loss as f32;
            let last = job.metrics.last().unwrap().loss as f32;
            assert!(last < first, "{mode:?} loss did not decrease ({first} -> {last})");
            last.to_bits()
        }
    };

    let lora = run(grim_garage::jobs::TrainingMode::Lora).await;
    let distill = run(grim_garage::jobs::TrainingMode::CompressDistill).await;
    assert_ne!(lora, distill, "distillation must change the math");
}

/// Phase 3 (GRPO) gate: `grpo_group_size` must actually group - the advantage
/// normalization spans group/2 pairs, so the very first update differs between
/// group sizes 2 and 4 on identical data (same init, same order).
#[tokio::test]
async fn grpo_worker_groups_advantages_by_group_size() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-grpo.gguf");
    write_tiny_llama_gguf(&model_path);
    let dataset_path = dir.path().join("data-grpo.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        for i in 0..20 {
            writeln!(
                f,
                "{{\"prompt\": \"grpo probe {i}\", \"chosen\": \"grpo chosen answer {i} good words\", \"rejected\": \"grpo rejected answer {i} bad words\"}}"
            )
            .unwrap();
        }
    }

    let run = |group_size: u32| {
        let model_path = model_path.clone();
        let dataset_path = dataset_path.clone();
        async move {
            let reg = Arc::new(JobRegistry::new());
            let id = reg
                .create(TrainingJob {
                    model_path: model_path.to_string_lossy().to_string(),
                    dataset_path: dataset_path.to_string_lossy().to_string(),
                    training_mode: grim_garage::jobs::TrainingMode::Grpo,
                    lora_rank: 4,
                    learning_rate: 0.02,
                    epochs: 1,
                    shuffle: false,
                    seed: Some(0),
                    mode_options: grim_garage::jobs::ModeOptions {
                        grpo_group_size: group_size,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .await
                .expect("create job");
            grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;
            let job = reg.get(&id).await.expect("get job");
            assert_eq!(job.status, JobStatus::Completed, "group {group_size}");
            assert!(job.metrics.len() >= 2, "no metrics for group {group_size}");
            job.metrics.first().unwrap().loss.to_bits()
        }
    };

    let g2 = run(2).await;
    let g4 = run(4).await;
    assert_ne!(g2, g4, "group size must change the advantage baseline");
}

/// Phase 4 (KvOmni) gate: KV-activation QAT must change the forward (loss
/// differs from plain LoRA) and a coarser KV-OMNI profile must quantize
/// differently (text-deep k4v2 vs text-shallow k8v4).
#[tokio::test]
async fn sft_worker_kv_omni_quantizes_activations() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-kvomni.gguf");
    write_tiny_llama_gguf(&model_path);
    let dataset_path = dir.path().join("data-kvomni.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        for i in 0..20 {
            writeln!(f, "{{\"text\": \"kv omni probe {i} some words\"}}").unwrap();
        }
    }

    let run = |mode: grim_garage::jobs::TrainingMode, profile: Option<&'static str>| {
        let model_path = model_path.clone();
        let dataset_path = dataset_path.clone();
        async move {
            let reg = Arc::new(JobRegistry::new());
            let id = reg
                .create(TrainingJob {
                    model_path: model_path.to_string_lossy().to_string(),
                    dataset_path: dataset_path.to_string_lossy().to_string(),
                    training_mode: mode,
                    lora_rank: 4,
                    learning_rate: 0.05,
                    epochs: 1,
                    shuffle: false,
                    seed: Some(0),
                    mode_options: grim_garage::jobs::ModeOptions {
                        kv_omni_profile: profile.map(str::to_string),
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .await
                .expect("create job");
            grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;
            let job = reg.get(&id).await.expect("get job");
            assert_eq!(job.status, JobStatus::Completed, "{mode:?} {profile:?}");
            job.metrics.last().expect("metrics").loss.to_bits()
        }
    };

    let lora = run(grim_garage::jobs::TrainingMode::Lora, None).await;
    let shallow = run(grim_garage::jobs::TrainingMode::KvOmni, Some("text-shallow")).await;
    let deep = run(grim_garage::jobs::TrainingMode::KvOmni, Some("text-deep")).await;
    assert_ne!(lora, shallow, "KV QAT must change the forward");
    assert_ne!(shallow, deep, "a coarser KV profile must quantize differently");
}

/// Phase 4 (ContrastOmni) gate: the differentiable InfoNCE over the hidden
/// states runs end to end and the loss decreases (its exact gradient is
/// finite-difference gated in grim-autograd).
#[tokio::test]
async fn sft_worker_contrast_omni_trains() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-contrast.gguf");
    write_tiny_llama_gguf(&model_path);
    let dataset_path = dir.path().join("data-contrast.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        for i in 0..20 {
            writeln!(f, "{{\"text\": \"contrast omni probe {i} some words\"}}").unwrap();
        }
    }

    let reg = Arc::new(JobRegistry::new());
    let id = reg
        .create(TrainingJob {
            model_path: model_path.to_string_lossy().to_string(),
            dataset_path: dataset_path.to_string_lossy().to_string(),
            training_mode: grim_garage::jobs::TrainingMode::ContrastOmni,
            lora_rank: 4,
            learning_rate: 0.05,
            epochs: 1,
            shuffle: false,
            ..Default::default()
        })
        .await
        .expect("create job");

    grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;

    let job = reg.get(&id).await.expect("get job");
    assert_eq!(job.status, JobStatus::Completed);
    assert!(job.metrics.len() >= 2, "no metrics");
    let first = job.metrics.first().unwrap().loss as f32;
    let last = job.metrics.last().unwrap().loss as f32;
    assert!(last < first, "loss did not decrease ({first} -> {last})");
}

/// Phase 3 (Scythe1) gate: the U/V/Sigma structural adapter runs end to end
/// through the worker and the loss decreases (aux params are stepped).
#[tokio::test]
async fn sft_worker_scythe1_mode_trains() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-scythe1.gguf");
    write_tiny_llama_gguf(&model_path);
    let dataset_path = dir.path().join("data-scythe1.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        for i in 0..20 {
            writeln!(f, "{{\"text\": \"scythe one probe {i} some words\"}}").unwrap();
        }
    }

    let reg = Arc::new(JobRegistry::new());
    let id = reg
        .create(TrainingJob {
            model_path: model_path.to_string_lossy().to_string(),
            dataset_path: dataset_path.to_string_lossy().to_string(),
            training_mode: grim_garage::jobs::TrainingMode::Scythe1,
            lora_rank: 4,
            learning_rate: 0.05,
            epochs: 1,
            shuffle: false,
            ..Default::default()
        })
        .await
        .expect("create job");

    grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;

    let job = reg.get(&id).await.expect("get job");
    assert_eq!(job.status, JobStatus::Completed);
    assert!(job.metrics.len() >= 2, "no metrics");
    let first = job.metrics.first().unwrap().loss as f32;
    let last = job.metrics.last().unwrap().loss as f32;
    assert!(last < first, "loss did not decrease ({first} -> {last})");
}

/// Phase 3 (DoRA) gate: the weight-decomposed forward runs end to end and the
/// loss decreases (magnitude params are stepped in the aux namespace).
#[tokio::test]
async fn sft_worker_dora_mode_trains() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-dora.gguf");
    write_tiny_llama_gguf(&model_path);
    let dataset_path = dir.path().join("data-dora.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        for i in 0..20 {
            writeln!(f, "{{\"text\": \"dora probe {i} some words\"}}").unwrap();
        }
    }

    let reg = Arc::new(JobRegistry::new());
    let id = reg
        .create(TrainingJob {
            model_path: model_path.to_string_lossy().to_string(),
            dataset_path: dataset_path.to_string_lossy().to_string(),
            training_mode: grim_garage::jobs::TrainingMode::Dora,
            lora_rank: 4,
            learning_rate: 0.05,
            epochs: 1,
            shuffle: false,
            ..Default::default()
        })
        .await
        .expect("create job");

    grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;

    let job = reg.get(&id).await.expect("get job");
    assert_eq!(job.status, JobStatus::Completed);
    assert!(job.metrics.len() >= 2, "no metrics");
    let first = job.metrics.first().unwrap().loss as f32;
    let last = job.metrics.last().unwrap().loss as f32;
    assert!(last < first, "loss did not decrease ({first} -> {last})");
}
/// aligned) instead of slicing rows, so the step no longer errors on a
/// target/length mismatch and the loss decreases.
#[tokio::test]
async fn sft_worker_token_prune_masks_and_trains() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-prune.gguf");
    write_tiny_llama_gguf(&model_path);
    let dataset_path = dir.path().join("data-prune.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        for i in 0..20 {
            writeln!(f, "{{\"text\": \"token prune probe {i} some words\"}}").unwrap();
        }
    }

    let reg = Arc::new(JobRegistry::new());
    let id = reg
        .create(TrainingJob {
            model_path: model_path.to_string_lossy().to_string(),
            dataset_path: dataset_path.to_string_lossy().to_string(),
            training_mode: grim_garage::jobs::TrainingMode::TokenPrune,
            lora_rank: 4,
            learning_rate: 0.05,
            epochs: 1,
            shuffle: false,
            ..Default::default()
        })
        .await
        .expect("create job");

    grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;

    let job = reg.get(&id).await.expect("get job");
    assert_eq!(job.status, JobStatus::Completed);
    assert!(job.metrics.len() >= 2, "no metrics");
    let first = job.metrics.first().unwrap().loss as f32;
    let last = job.metrics.last().unwrap().loss as f32;
    assert!(last < first, "loss did not decrease ({first} -> {last})");
}

/// Phase 2 (Bf16Full) gate: full-parameter training must write the stepped base
/// weights back into the cached blocks (the optimizer used to update zero-init
/// shadow copies the forward never read), so the loss decreases.
/// Coverage: attention + MLP projections. lm_head base and embeddings stay
/// frozen (documented; the registry has no Embedding/Norm points).
#[tokio::test]
async fn sft_worker_bf16_full_trains_base_weights() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-full.gguf");
    write_tiny_llama_gguf(&model_path);
    let dataset_path = dir.path().join("data-full.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        for i in 0..20 {
            writeln!(f, "{{\"text\": \"full param probe {i} some words\"}}").unwrap();
        }
    }

    let reg = Arc::new(JobRegistry::new());
    let id = reg
        .create(TrainingJob {
            model_path: model_path.to_string_lossy().to_string(),
            dataset_path: dataset_path.to_string_lossy().to_string(),
            training_mode: grim_garage::jobs::TrainingMode::Bf16Full,
            lora_rank: 4,
            learning_rate: 0.01,
            epochs: 1,
            shuffle: false,
            ..Default::default()
        })
        .await
        .expect("create job");

    grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;

    let job = reg.get(&id).await.expect("get job");
    assert_eq!(job.status, JobStatus::Completed);
    assert!(job.metrics.len() >= 2, "no metrics");
    let first = job.metrics.first().unwrap().loss as f32;
    let last = job.metrics.last().unwrap().loss as f32;
    assert!(last < first, "loss did not decrease ({first} -> {last})");
}
#[tokio::test]
async fn sft_worker_loftq_mode_trains() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-loftq.gguf");
    write_tiny_llama_gguf(&model_path);
    let dataset_path = dir.path().join("data-loftq.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        for i in 0..20 {
            writeln!(f, "{{\"text\": \"loftq probe {i} some words\"}}").unwrap();
        }
    }

    let reg = Arc::new(JobRegistry::new());
    let id = reg
        .create(TrainingJob {
            model_path: model_path.to_string_lossy().to_string(),
            dataset_path: dataset_path.to_string_lossy().to_string(),
            training_mode: grim_garage::jobs::TrainingMode::LoftQ,
            lora_rank: 4,
            learning_rate: 0.05,
            epochs: 1,
            shuffle: false,
            ..Default::default()
        })
        .await
        .expect("create job");

    grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;

    let job = reg.get(&id).await.expect("get job");
    assert_eq!(job.status, JobStatus::Completed);
    assert!(job.metrics.len() >= 2, "no metrics");
    let first = job.metrics.first().unwrap().loss as f32;
    let last = job.metrics.last().unwrap().loss as f32;
    assert!(last < first, "loss did not decrease ({first} -> {last})");
}

/// Phase 5: a paused worker stops stepping and finishes after resume.
#[tokio::test]
async fn worker_pauses_and_resumes_mid_run() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-pause.gguf");
    write_tiny_llama_gguf(&model_path);
    let dataset_path = dir.path().join("data-pause.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        for i in 0..20 {
            writeln!(f, "{{\"text\": \"pause probe {i} some words\"}}").unwrap();
        }
    }

    let reg = Arc::new(JobRegistry::new());
    let id = reg
        .create(TrainingJob {
            model_path: model_path.to_string_lossy().to_string(),
            dataset_path: dataset_path.to_string_lossy().to_string(),
            training_mode: grim_garage::jobs::TrainingMode::Lora,
            lora_rank: 4,
            learning_rate: 0.05,
            epochs: 1,
            shuffle: false,
            ..Default::default()
        })
        .await
        .expect("create job");

    let worker = tokio::spawn({
        let reg = reg.clone();
        let id = id.clone();
        async move { grim_garage::jobs::run_training_worker(reg, id).await }
    });

    // Pause immediately: the worker must hold at (or just after) the first step.
    assert_eq!(
        reg.request_pause(&id).await.unwrap(),
        JobStatus::Paused
    );
    let metrics_at_pause = reg.get(&id).await.unwrap().metrics.len();
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    let metrics_while_paused = reg.get(&id).await.unwrap().metrics.len();
    assert!(
        metrics_while_paused <= metrics_at_pause + 1,
        "worker kept stepping while paused ({} -> {})",
        metrics_at_pause,
        metrics_while_paused
    );
    assert_eq!(reg.get(&id).await.unwrap().status, JobStatus::Paused);

    assert_eq!(
        reg.request_resume(&id).await.unwrap(),
        JobStatus::Running
    );
    tokio::time::timeout(std::time::Duration::from_secs(120), worker)
        .await
        .expect("worker did not finish after resume")
        .unwrap();
    assert_eq!(reg.get(&id).await.unwrap().status, JobStatus::Completed);
}

/// Phase 6 gate: the job seed reaches the LoRA init (same seed reproduces,
/// another seed diverges), warmup reshapes the LR schedule, and the closing
/// metric carries a finite eval loss from a no-grad forward.
#[tokio::test]
async fn worker_seed_init_warmup_and_eval_metric() {
    use std::io::Write;
    use std::sync::Arc;

    let _env = WORKER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-seed.gguf");
    write_tiny_llama_gguf(&model_path);
    let dataset_path = dir.path().join("data-seed.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        for i in 0..20 {
            writeln!(f, "{{\"text\": \"seed probe {i} some words\"}}").unwrap();
        }
    }

    let run = |seed: u64, warmup_steps: u32| {
        let model_path = model_path.clone();
        let dataset_path = dataset_path.clone();
        async move {
            let reg = Arc::new(JobRegistry::new());
            let id = reg
                .create(TrainingJob {
                    model_path: model_path.to_string_lossy().to_string(),
                    dataset_path: dataset_path.to_string_lossy().to_string(),
                    training_mode: grim_garage::jobs::TrainingMode::Lora,
                    lora_rank: 4,
                    learning_rate: 0.05,
                    epochs: 1,
                    shuffle: false,
                    seed: Some(seed),
                    warmup_steps,
                    ..Default::default()
                })
                .await
                .expect("create job");
            grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;
            let job = reg.get(&id).await.expect("get job");
            assert_eq!(job.status, JobStatus::Completed, "seed {seed} warmup {warmup_steps}");
            let last = job.metrics.last().expect("metrics");
            let eval = last
                .eval_loss
                .expect("the closing metric must carry an eval loss");
            assert!(eval.is_finite(), "eval loss must be finite, got {eval}");
            (last.loss.to_bits(), eval.to_bits())
        }
    };

    let a = run(7, 0).await;
    let b = run(7, 0).await;
    let c = run(8, 0).await;
    let d = run(7, 5).await;
    assert_eq!(a, b, "the same seed must reproduce the run");
    assert_ne!(a, c, "the seed must reach the LoRA init");
    assert_ne!(a, d, "warmup must change the LR schedule");
}

/// Peer-collective gate: a 2-rank SFT job over HIP peer copies completes,
/// and the peer path actually ran. Runs only on a 2-GPU host (like the
/// hardware-gated backend tests); the per-step rank adapter checksum assert
/// inside the worker proves both ranks applied the identical reduced gradient.
/// Serializes tests that set process-global environment variables.
static PEER_ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Peer-collective gate: a 2-rank SFT job over HIP peer copies completes,
/// and the peer path actually ran. Runs only on a 2-GPU host; the per-step
/// rank adapter checksum assert inside the worker proves both ranks applied
/// the identical reduced gradient.
#[tokio::test]
#[ignore]
async fn worker_peer_collective_2rank() {
    use std::io::Write;
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    if grim_backend_rocm::enumerate_devices().unwrap_or(0) < 2 {
        eprintln!("[SKIP] need 2 GPUs");
        return;
    }
    let _env = WORKER_ENV_LOCK.lock().await;
    let _env = PEER_ENV_LOCK.lock().await;
    let dir = tempdir().unwrap();
    let model_path = dir.path().join("tiny-peer.gguf");
    write_tiny_llama_gguf(&model_path);
    let dataset_path = dir.path().join("data-peer.jsonl");
    {
        let mut f = std::fs::File::create(&dataset_path).unwrap();
        // Long lines: the rank loaders stream 64-token sequences, so short
        // lines would exhaust a rank before the scheduled steps finish.
        for i in 0..40 {
            writeln!(
                f,
                "{{\"text\": \"peer collective probe {i} with enough words to fill a whole sequence and then some more words after that so the token stream never runs dry before the last scheduled step\"}}"
            )
            .unwrap();
        }
    }

    // SAFETY: serialized by WORKER_ENV_LOCK; no other worker test reads this var.
    // SAFETY: serialized by PEER_ENV_LOCK; no other test reads this var.
    unsafe { std::env::set_var("GRIM_COLLECTIVE", "peer"); }
    let before = grim_garage::jobs::PEER_COLLECTIVE_STEPS.load(Ordering::Relaxed);

    let reg = Arc::new(JobRegistry::new());
    let id = reg
        .create(TrainingJob {
            model_path: model_path.to_string_lossy().to_string(),
            dataset_path: dataset_path.to_string_lossy().to_string(),
            training_mode: grim_garage::jobs::TrainingMode::Lora,
            lora_rank: 4,
            learning_rate: 0.05,
            epochs: 1,
            shuffle: false,
            num_gpus: 2,
            batch_size: 2,
            preferred_backend: Some("rocm".into()),
            ..Default::default()
        })
        .await
        .expect("create job");

    grim_garage::jobs::run_training_worker(reg.clone(), id.clone()).await;
    // SAFETY: under WORKER_ENV_LOCK, as above.
    // SAFETY: under PEER_ENV_LOCK, as above.
    unsafe { std::env::remove_var("GRIM_COLLECTIVE"); }

    let job = reg.get(&id).await.expect("get job");
    assert_eq!(job.status, JobStatus::Completed, "peer collective job failed");
    assert!(job.metrics.len() >= 2, "no metrics");
    let after = grim_garage::jobs::PEER_COLLECTIVE_STEPS.load(Ordering::Relaxed);
    assert!(after > before, "the peer collective must have run ({before} -> {after})");
}
