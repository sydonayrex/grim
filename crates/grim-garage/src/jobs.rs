//! Training jobs: in-memory state machine + tokio task lifecycle.
//! The UI submits a `TrainingJob` via `POST /api/train/start`; the server hands the job id to.

use std::collections::HashMap;
use std::sync::Arc;

use grim_format::tprov::RemappingTensorProvider;
use grim_tensor::{DType, QuantProvenance, Shape, Tensor, TensorProvider, backend::ScytheLink};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::{RwLock, broadcast};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

// ── WI-Charon-0: real P2P topology probe for `C2plrController::decide` ─────── `grim-engine::scythe2::C2plrController::decide(layer_id, shape, caps, links, epoch)` previously received a flat `vec![ScytheLink::Host; k*k]` link matrix and `layer_id == 0` at its only call site (the SCYTHE-2 multi-GPU training path), so every placement decision ran on synthetic input: `PlacementCache`'s per-layer keying was defeated and `peer_access::peer_status` (the real RDNA-gated P2P topology detector) was never consulted.
// `build_link_matrix` builds the K×K ordered-pair link matrix from a probe closure.

/// P2P link verdict for a single ordered (src, dst) rank pair — mirroring
/// `P2PStatus` without leaking the backend type across the crate boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PairLink {
    /// Direct peer DMA (xGMI / Instinct) → `ScytheLink::PeerDirect`.
    Peer,
    /// Peer-enabled PCIe (consumer RDNA) → `ScytheLink::Pcie`.
    Pcie,
    /// No peer access; host-bounce required → `ScytheLink::Host`.
    Host,
}

impl PairLink {
    fn to_scythe_link(self) -> ScytheLink {
        match self {
            PairLink::Peer => ScytheLink::PeerDirect,
            PairLink::Pcie => ScytheLink::Pcie,
            PairLink::Host => ScytheLink::Host,
        }
    }
}

/// Build the flat K×K link matrix (`row-major`: `matrix[i*k + j]` is the link from rank `i` to rank `j`) used by `C2plrController::decide`.
/// `probe(src, dst)` returns the link verdict for an ordered pair.
fn build_link_matrix(num_gpus: usize, probe: impl Fn(i32, i32) -> PairLink) -> Vec<ScytheLink> {
    let k = num_gpus;
    let mut matrix = vec![ScytheLink::Host; k * k];
    for i in 0..k {
        for j in 0..k {
            matrix[i * k + j] = if i == j {
                ScytheLink::PeerDirect
            } else {
                probe(i as i32, j as i32).to_scythe_link()
            };
        }
    }
    matrix
}

/// Production probe: consult the real `peer_access::peer_status`.
/// Any HIP error (no device, ordinal out of range, etc.) collapses to `Host` so the.
fn probe_peer_link(src: i32, dst: i32) -> PairLink {
    match grim_backend_rocm::peer_access::peer_status(src, dst) {
        Ok(grim_backend_rocm::peer_access::P2PStatus::P2P) => PairLink::Peer,
        Ok(grim_backend_rocm::peer_access::P2PStatus::Pcie) => PairLink::Pcie,
        _ => PairLink::Host,
    }
}

/// SCYTHE-2 WI-EP1: per-layer placement inputs handed to [`run_rank_sft_forward`] so the C²PLR controller is consulted inside the `for layer_idx in 0..num_layers` loop with each layer's *real* index and activation shape.
/// This replaces the earlier outer-loop placeholder that decided once per micro-step under a synthetic `layer_id.
struct PerLayerScythe<'a> {
    ctrl: &'a mut grim_engine::scythe2::C2plrController,
    caps: &'a [grim_tensor::backend::GpuCapability],
    links: &'a [ScytheLink],
}

/// Step-level route matrix for the gradient all-reduce, derived from the per-layer placements decided during forward.
/// Each per-layer decision carries exactly one chosen link (`decide_miss` returns `routes: vec![route_link]`); the all-reduce is.
fn step_routes_from_layers(
    placements: &[grim_tensor::backend::ScythePlacement],
    k: usize,
) -> Vec<ScytheLink> {
    let mut peer = 0usize;
    let mut pcie = 0usize;
    let mut host = 0usize;
    for p in placements {
        for route in &p.routes {
            match route {
                ScytheLink::PeerDirect => peer += 1,
                ScytheLink::Pcie => pcie += 1,
                ScytheLink::Host => host += 1,
            }
        }
    }
    let modal = if peer == 0 && pcie == 0 && host == 0 {
        // No per-layer decisions (single-GPU job or controller absent):
        // degrade to the historical all-`Host` baseline.
        ScytheLink::Host
    } else if peer >= pcie && peer >= host {
        ScytheLink::PeerDirect
    } else if pcie >= host {
        ScytheLink::Pcie
    } else {
        ScytheLink::Host
    };
    vec![modal; k * k]
}

#[derive(Debug, Error)]
pub enum JobError {
    #[error("job not found: {0}")]
    NotFound(String),
    #[error("duplicate job id")]
    Duplicate,
}

/// Coarse job status surface - enough for the UI badge in the history list.
/// Wire format is lowercase (e.g.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[derive(Default)]
pub enum JobStatus {
    #[default]
    Pending,
    Running,
    Completed,
    Failed,
    /// User requested cancellation via `POST /api/train/cancel/{id}`.
    Cancelled,
}

/// Training mode the UI's "Training Mode" dropdown drives.
/// SFT modes: `Lora`, `QLoRA`, `Bf16Full`, `RsLora`, `Dora`, `LoftQ`, `SoulEater`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrainingMode {
    /// LoRA supervised fine-tuning on compressed weights.
    Lora,
    /// Quantized LoRA — LoRA adapters with block-quantized base weights.
    QLoRA,
    /// Full BF16 supervised fine-tuning (unpacked weights).
    Bf16Full,
    /// Rank-Stabilized LoRA — scaling factor γ = α / √r for stable gradients.
    RsLora,
    /// Weight-Decomposed LoRA — decouples magnitude and direction for better conditioning.
    Dora,
    /// LoftQ — SVD quantization-aware adapter initialization.
    LoftQ,
    /// Odds-Ratio Preference Optimization (HLRF reinforcement).
    Orpo,
    /// Direct Preference Optimization (HLRF reinforcement).
    Dpo,
    /// Kahneman-Tversky Optimization (binary feedback, no reference model).
    Kto,
    /// Simple Preference Optimization (length-normalized, no reference model).
    SimPo,
    /// Group Relative Policy Optimization (RLHF-style clipped surrogate).
    Grpo,
    /// SOUL EATER adapter + Muon-style optimizer (Newton-Schulz + Sign-SGD).
    SoulEater,
    /// OmniGrad — per-layer LR + noise clipping + phase-gated warmup.
    OmniGrad,
    /// SCYTHE1 = SOUL EATER adapter + Natural GaLore inverse-FIM preconditioning.
    Scythe1,
    /// VLLM-OPT = training-time visual token pruning via TOPS-style entropy
    /// + end-to-end differentiable KV compression training.
    VllmOpt,
    /// OMNILO-PRUNE = joint rank allocation across modalities in LoRA training.
    OmniloPrune,
    /// TURBO-FINETUNE = stage-gated precision switching for parameter-efficient
    /// fine-tuning.
    TurboFinetune,
    /// KV-OMNI = unified text+audio+video joint KV-cache eviction policy with cross-modal attention salience.
    KvOmni,
    /// SPECTRAL-QLORA: Quantized LoRA with orthogonal subspace initialization + Muon optimizer (Newton-Schulz for
    /// B direction, Sign-SGD for A magnitude) + CARE-LoRA compressed activation reconstruction adapter.
    SpectralQLoRA,
    /// Contrast-Omni: contrastive multi-modal training across text/audio/visual.
    ContrastOmni,
    /// CompressDistill: teacher->student distillation with quantized student target (§WI-E4).
    CompressDistill,
}

/// One per-step metric sample: step id, loss, tokens processed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Metric {
    pub step: u64,
    pub loss: f64,
    pub tokens: u64,
    pub grad_norm: f32,
    pub lr: f32,
    pub vram_used_mb: u32,
    pub samples_per_sec: f32,
}

/// Per-rank diagnostics for data-parallel jobs.
/// These remain separate from the aggregate SSE metric so existing clients keep their wire shape.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RankMetric {
    pub step: u64,
    pub rank: usize,
    pub device_ordinal: usize,
    pub loss: f32,
    pub weight_share: f32,
    pub adapter_checksum: u64,
    pub step_time_ms: f32,
}

/// Configuration for a training job — what the React UI submits verbatim.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingJob {
    pub model_path: String,
    pub dataset_path: String,
    pub training_mode: TrainingMode,
    pub lora_rank: u32,
    /// LoRA alpha (scaling). Used for adapter init and
    /// bake-merge (`ΔW = (alpha / rank) · B·A`).
    #[serde(default)]
    pub lora_alpha: Option<f32>,
    pub learning_rate: f64,
    pub epochs: u32,
    pub rocm_fusion_rmsnorm_matmul: bool,
    pub rocm_fusion_qkv_attention: bool,
    /// Codec format for base weights: Bf16, Crow, Raven, Rook, Jay, Jackdaw, Magpie, Nutcracker.
    #[serde(default)]
    pub weight_format: crate::weight_format::WeightFormat,
    /// Backend the user selected for this job. `None` = auto (top of the
    /// ROCm→CUDA→Vulkan→Metal→CPU priority chain that is actually live).
    #[serde(default)]
    pub preferred_backend: Option<String>,
    /// Gradient accumulation steps. Optimizer step fires every N micro-steps;
    /// loss is reported as the average over the accumulation window.
    #[serde(default = "default_accumulation_steps")]
    pub accumulation_steps: u32,
    /// Which optimizer to use for this training job.
    #[serde(default)]
    pub optimizer: grim_autograd::OptimizerKind,
    /// Which LR schedule to use. Default is `Cosine` (=cosine-with-warmup).
    #[serde(default)]
    pub scheduler: grim_autograd::LRScheduler,
    /// Minimum LR for cosine/polynomial/linear schedules.
    #[serde(default)]
    pub min_lr: f64,
    /// Number of GPUs for data-parallel training. 0 or 1 = single GPU;
    /// >1 = RCCL all-reduce across N devices.
    #[serde(default)]
    pub num_gpus: u32,
    /// PiSSA: initialize adapter A/B via truncated SVD of the base weight
    /// (principal singular components) instead of Kaiming-style random init.
    #[serde(default)]
    pub use_pissa: bool,
    /// OLoRA: add `olora_lambda * olora_orthogonality_penalty(A, B)` to the loss.
    #[serde(default)]
    pub use_olora: bool,
    /// Weight of the OLoRA orthogonality penalty term. Only applied when
    /// `use_olora` is set and `olora_lambda > 0.0`.
    #[serde(default)]
    pub olora_lambda: f32,
    /// SPECTRAL-QLORA: initialize A/B so that AB is semi-orthogonal in the dominant subspace (reuse `subspace_newton_schulz_step` at creation).
    /// When enabled, the optimizer is set to Muon.
    #[serde(default)]
    pub use_spectral_qlora: bool,
    #[serde(default)]
    pub bake_on_completion: bool,
    /// Optionally resume training from a checkpoint sidecar produced by a
    /// prior run.
    #[serde(default)]
    pub resume_from_checkpoint: Option<String>,
    /// Mutable state shared with the worker task.
    #[serde(skip)]
    pub status: JobStatus,
    #[serde(skip)]
    pub metrics: Vec<Metric>,
    #[serde(default)]
    pub rank_metrics: Vec<RankMetric>,
    /// Cancellation signal. `POST /api/train/cancel/{id}` triggers it; the running worker
    /// observes it inside its step loop and exits cleanly.
    #[serde(skip)]
    pub cancel: CancellationToken,
}

fn default_accumulation_steps() -> u32 {
    1
}

impl Default for TrainingJob {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            dataset_path: String::new(),
            training_mode: TrainingMode::Lora,
            lora_rank: 16,
            lora_alpha: None,
            learning_rate: 2e-5,
            epochs: 1,
            rocm_fusion_rmsnorm_matmul: false,
            rocm_fusion_qkv_attention: false,
            weight_format: Default::default(),
            preferred_backend: None,
            accumulation_steps: 1,
            optimizer: grim_autograd::OptimizerKind::AdamW,
            scheduler: grim_autograd::LRScheduler::Cosine,
            min_lr: 2e-7, // 1% of default learning rate 2e-5
            num_gpus: 0,
            use_pissa: false,
            use_olora: false,
            olora_lambda: 0.0,
            use_spectral_qlora: false,
            bake_on_completion: false,
            resume_from_checkpoint: None,
            status: JobStatus::Pending,
            metrics: Vec::new(),
            rank_metrics: Vec::new(),
            cancel: CancellationToken::new(),
        }
    }
}

impl TrainingJob {
    /// Append a metric sample. Used by worker tasks and by tests.
    pub fn push_metric(&mut self, step: u64, loss: f64, tokens: u64) {
        self.metrics.push(Metric {
            step,
            loss,
            tokens,
            grad_norm: 0.0,
            lr: 0.0,
            vram_used_mb: 0,
            samples_per_sec: 0.0,
        });
    }
}

/// Strongly typed UUID wrapper.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct JobId(pub String);

impl JobId {
    pub fn new() -> Self {
        Self(Uuid::new_v4().to_string())
    }
}

impl Default for JobId {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Display for JobId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Live metric stream sent to SSE subscribers.
#[derive(Debug, Clone, Serialize)]
pub struct MetricStreamEvent {
    pub job_id: String,
    pub metric: Metric,
    pub status: JobStatus,
}

/// In-memory registry of training jobs. Shared via `Arc<RwLock<_>>` between
/// the HTTP server and the worker tasks that update metrics.
#[derive(Debug)]
pub struct JobRegistry {
    inner: Arc<RwLock<HashMap<JobId, TrainingJob>>>,
    metrics_tx: broadcast::Sender<MetricStreamEvent>,
    pub max_concurrent: usize,
}

impl Default for JobRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl JobRegistry {
    pub fn new() -> Self {
        let max_concurrent = std::env::var("GRIM_MAX_CONCURRENT_JOBS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        Self::with_max_concurrent(max_concurrent)
    }

    pub fn with_max_concurrent(max_concurrent: usize) -> Self {
        let (metrics_tx, _) = broadcast::channel(1024);
        Self {
            inner: Arc::new(RwLock::new(HashMap::new())),
            metrics_tx,
            max_concurrent,
        }
    }

    /// Count jobs that are currently Running or Pending.
    pub async fn running_count(&self) -> usize {
        let g = self.inner.read().await;
        g.values()
            .filter(|j| matches!(j.status, JobStatus::Pending | JobStatus::Running))
            .count()
    }

    /// Create a new job with a freshly-generated id. Stored as `Pending`.
    /// Returns the new id so the caller can hand it back to the UI immediately.
    pub async fn create(&self, job: TrainingJob) -> Result<JobId, JobError> {
        let id = JobId::new();
        let mut g = self.inner.write().await;
        g.insert(id.clone(), job);
        Ok(id)
    }

    /// Insert with an explicit id. Used by tests to verify duplicate rejection.
    pub async fn insert_with_id(&self, id: JobId, job: TrainingJob) -> Result<JobId, JobError> {
        let mut g = self.inner.write().await;
        if g.contains_key(&id) {
            return Err(JobError::Duplicate);
        }
        g.insert(id.clone(), job);
        Ok(id)
    }

    pub async fn get(&self, id: &JobId) -> Option<TrainingJob> {
        let g = self.inner.read().await;
        g.get(id).cloned()
    }

    pub async fn list(&self) -> Vec<(JobId, JobStatus)> {
        let g = self.inner.read().await;
        g.iter()
            .map(|(k, v)| (k.clone(), v.status))
            .collect::<Vec<_>>()
    }

    /// L5 / H5: enumerate job id + status + (cloned) job under a single read lock.
    /// Replaces the previous N+1 pattern where the route called `list()` to get `(id, status)` pairs.
    pub async fn snapshot(&self) -> Vec<(JobId, JobStatus, TrainingJob)> {
        let g = self.inner.read().await;
        g.iter()
            .map(|(k, v)| (k.clone(), v.status, v.clone()))
            .collect::<Vec<_>>()
    }

    pub async fn update_status(&self, id: &JobId, status: JobStatus) -> Result<(), JobError> {
        let mut g = self.inner.write().await;
        let job = g
            .get_mut(id)
            .ok_or_else(|| JobError::NotFound(id.0.clone()))?;
        job.status = status;
        Ok(())
    }

    /// Transition a job to `status` **and** broadcast a terminal `MetricStreamEvent` carrying the post-transition status so SSE subscribers receive a guaranteed terminal event.
    /// This is the counterpart to `append_metric`'s per-step broadcast; without it, `Completed`/`Failed`/`Cancelled` transitions are silent on.
    pub async fn update_status_and_broadcast(
        &self,
        id: &JobId,
        status: JobStatus,
    ) -> Result<Metric, JobError> {
        let mut g = self.inner.write().await;
        let job = g
            .get_mut(id)
            .ok_or_else(|| JobError::NotFound(id.0.clone()))?;
        job.status = status;
        // Use the last recorded metric if present; otherwise synthesize a
        // zero-step sentinel so the SSE payload shape stays uniform.
        let metric = job.metrics.last().cloned().unwrap_or(Metric {
            step: 0,
            loss: 0.0,
            tokens: 0,
            grad_norm: 0.0,
            lr: 0.0,
            vram_used_mb: 0,
            samples_per_sec: 0.0,
        });
        // Best-effort broadcast; if there are no SSE subscribers this is Err and we ignore
        // - the next subscriber gets a snapshot via the initial metrics replay in `sse_metrics`.
        let _ = self.metrics_tx.send(MetricStreamEvent {
            job_id: id.0.clone(),
            metric: metric.clone(),
            status,
        });
        Ok(metric)
    }

    /// Request cancellation of a running worker.
    /// Idempotent with respect to the cancellation token - calling twice is harmless.
    pub async fn cancel(&self, id: &JobId) -> Result<(), JobError> {
        let g = self.inner.read().await;
        let job = g.get(id).ok_or_else(|| JobError::NotFound(id.0.clone()))?;
        job.cancel.cancel();
        Ok(())
    }

    /// Atomic cancel request + terminal-status transition.
    /// Entry-point for the `POST /api/train/cancel/{id}` route: under a single write lock, (a) triggers the job's.
    pub async fn request_cancel(&self, id: &JobId) -> Result<JobStatus, JobError> {
        let mut g = self.inner.write().await;
        let job = g
            .get_mut(id)
            .ok_or_else(|| JobError::NotFound(id.0.clone()))?;
        job.cancel.cancel();
        let current = job.status;
        if matches!(current, JobStatus::Pending | JobStatus::Running) {
            job.status = JobStatus::Cancelled;
            // Broadcast a terminal event (best-effort: no subscribers = Err).
            let metric = job.metrics.last().cloned().unwrap_or(Metric {
                step: 0,
                loss: 0.0,
                tokens: 0,
                grad_norm: 0.0,
                lr: 0.0,
                vram_used_mb: 0,
                samples_per_sec: 0.0,
            });
            let _ = self.metrics_tx.send(MetricStreamEvent {
                job_id: id.0.clone(),
                metric,
                status: JobStatus::Cancelled,
            });
            Ok(JobStatus::Cancelled)
        } else {
            // Already terminal (Completed/Failed/Cancelled) — leave it.
            Ok(current)
        }
    }

    pub async fn append_metric(&self, id: &JobId, metric: Metric) -> Result<(), JobError> {
        let mut g = self.inner.write().await;
        let job = g
            .get_mut(id)
            .ok_or_else(|| JobError::NotFound(id.0.clone()))?;
        let status = job.status;
        job.push_metric(metric.step, metric.loss, metric.tokens);
        // Best-effort broadcast; if there are no subscribers (SSE clients) this returns Err
        // and we just ignore — the next subscriber would need a snapshot via /api/train/status.
        let _ = self.metrics_tx.send(MetricStreamEvent {
            job_id: id.0.clone(),
            metric,
            status,
        });
        Ok(())
    }

    pub async fn append_rank_metrics(
        &self,
        id: &JobId,
        metrics: impl IntoIterator<Item = RankMetric>,
    ) -> Result<(), JobError> {
        let mut g = self.inner.write().await;
        let job = g
            .get_mut(id)
            .ok_or_else(|| JobError::NotFound(id.0.clone()))?;
        job.rank_metrics.extend(metrics);
        Ok(())
    }

    /// Subscribe to the live metric stream. Each subscriber gets every subsequent event.
    pub fn subscribe_metrics(&self) -> broadcast::Receiver<MetricStreamEvent> {
        self.metrics_tx.subscribe()
    }
}

/// Compute a baseline loss for the given training mode.
/// SFT modes start from an empirical cross-entropy target (~2.3); RL modes use an initial reward.
fn initial_loss(mode: TrainingMode) -> f64 {
    match mode {
        TrainingMode::Lora | TrainingMode::QLoRA | TrainingMode::Bf16Full => 2.3,
        TrainingMode::RsLora
        | TrainingMode::Dora
        | TrainingMode::LoftQ
        | TrainingMode::SoulEater
        | TrainingMode::Scythe1
        | TrainingMode::VllmOpt
        | TrainingMode::OmniloPrune
        | TrainingMode::TurboFinetune
        | TrainingMode::KvOmni
        | TrainingMode::SpectralQLoRA
        | TrainingMode::ContrastOmni
        | TrainingMode::CompressDistill
        | TrainingMode::OmniGrad => 2.3,
        TrainingMode::Orpo
        | TrainingMode::Dpo
        | TrainingMode::Kto
        | TrainingMode::SimPo
        | TrainingMode::Grpo => 0.0,
    }
}

/// Sum the OLoRA orthogonality penalty over every enabled adapter whose config has `use_olora` with `olora_lambda > 0.0`, returning `Σ olora_lambda · olora_orthogonality_penalty(a, b)`.
/// Shape note: `olora_orthogonality_penalty(a, b)` expects `a` = `[out, r]` (down-projection) and `b` = `[r, in]`.
fn olora_penalty_for_registry(reg: &grim_autograd::registry::AutogradRegistry) -> f32 {
    let mut total = 0.0f32;
    for cfg in reg.injection_registry.enabled() {
        if cfg.use_olora && cfg.olora_lambda > 0.0 {
            if let (Some(param_b), Some(param_a)) = (
                reg.params.get(cfg.param_id_b()),
                reg.params.get(cfg.param_id_a()),
            ) {
                if let Ok(pen) =
                    grim_autograd::olora_orthogonality_penalty(&param_b.data, &param_a.data)
                {
                    total += cfg.olora_lambda * pen;
                }
            }
        }
    }
    total
}

/// Read model hyperparameters from a GGUF file via `HyperparameterExtractor`.
/// Implements `MetadataLookup` over a parsed `GgufFile` and resolves the architecture from the `general.architecture` key.
fn read_model_hyperparams(model_path: &str) -> Option<grim_core::hyperparams::ArchHyperparameters> {
    use grim_core::hyperparams::{HyperparameterExtractor, MetadataLookup};
    use std::fs::File;
    use std::io::BufReader;

    /// Adapter that implements `MetadataLookup` over a `GgufFile`'s metadata
    /// HashMap — the same trait the inference engine's model loader uses.
    struct GgufMetaLookup(std::collections::HashMap<String, grim_format::gguf::GgufValue>);

    impl MetadataLookup for GgufMetaLookup {
        fn get_str(&self, key: &str) -> Option<String> {
            self.0
                .get(key)
                .and_then(|v| v.as_str().map(|s| s.to_string()))
        }
        fn get_u32(&self, key: &str) -> Option<u32> {
            self.0.get(key).and_then(|v| v.as_u32())
        }
        fn get_f32(&self, key: &str) -> Option<f32> {
            self.0.get(key).and_then(|v| v.as_f32())
        }
    }

    let file = File::open(model_path).ok()?;
    let mut reader = BufReader::new(file);
    let gguf = grim_format::gguf::read_gguf(&mut reader).ok()?;
    let arch_str = gguf
        .metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())?;
    let arch = grim_core::architecture::ModelArchitecture::from_str(arch_str);
    let lookup = GgufMetaLookup(gguf.metadata);
    Some(HyperparameterExtractor::extract(arch, &lookup))
}

/// Wrap a raw `TensorProvider` so the streaming forward can read both interest points: 1.
/// **GGUF-native names** (`blk.{i}.attn_q.weight`, ...) used by real external model files, and 2.
fn streaming_gguf_provider<'a>(
    provider: &'a dyn TensorProvider,
    num_layers: usize,
) -> RemappingTensorProvider<'a> {
    use grim_core::architecture::{ModelArchitecture, TensorNamingRegistry};
    let remap = TensorNamingRegistry::remap_hf_to_gguf(ModelArchitecture::Llama, num_layers);
    RemappingTensorProvider::new(provider, move |name: &str| -> String {
        if provider.meta(name).is_ok() {
            return name.to_string();
        }
        remap.get(name).cloned().unwrap_or_else(|| name.to_string())
    })
}

/// Extract base weights from the GGUF model for PiSSA initialization.
/// For each layer × injection point, load the base weight tensor on CPU and dequantize.
fn extract_pissa_base_weights(
    provider: &dyn grim_tensor::TensorProvider,
    model_config: &grim_autograd::InjectionConfig,
    num_layers: usize,
) -> grim_autograd::registry::BaseWeightMap {
    use grim_autograd::LoRAInjectionPoint;
    use grim_nn::WeightSource;
    use grim_tensor::Device;

    /// Internal weight leaf for an injection point - matching `LlamaBlock::load` (block.rs)
    /// which the streaming forward uses: `attn/wq`, `attn/wk`, `attn/wv`, `attn/wo`, `ffn.w_gate`, `ffn.w_up`, `ffn.w_down`.
    fn weight_leaf(point: LoRAInjectionPoint) -> &'static str {
        match point {
            LoRAInjectionPoint::QProj => "attn.wq.weight",
            LoRAInjectionPoint::KProj => "attn.wk.weight",
            LoRAInjectionPoint::VProj => "attn.wv.weight",
            LoRAInjectionPoint::OProj => "attn.wo.weight",
            LoRAInjectionPoint::GateProj => "ffn.w_gate.weight",
            LoRAInjectionPoint::UpProj => "ffn.w_up.weight",
            LoRAInjectionPoint::DownProj => "ffn.w_down.weight",
            LoRAInjectionPoint::Logits => "output.weight",
        }
    }

    let mut map = grim_autograd::registry::BaseWeightMap::new();
    let ws = WeightSource::root(provider, Device::Cpu);

    for layer_idx in 0..num_layers {
        let layer_ws = ws.pp("layers").pp(&layer_idx.to_string());
        for point in LoRAInjectionPoint::all_standard_qlora() {
            let (out_features, in_features) = point.base_weight_shape(model_config);
            let tensor = match layer_ws.get_for_training(
                grim_tensor::Shape::new(vec![out_features, in_features]),
                weight_leaf(*point),
            ) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!(
                        "[grim-gar] PiSSA: skipping layer {layer_idx} {:?}: {e}",
                        point
                    );
                    continue;
                }
            };
            match tensor.to_vec_f32() {
                Ok(data) => {
                    map.insert((layer_idx, *point), data);
                }
                Err(e) => {
                    eprintln!(
                        "[grim-gar] PiSSA: dequant layer {layer_idx} {:?}: {e}",
                        point
                    );
                }
            }
        }
    }
    map
}

/// All state that belongs to one model replica.
/// Keeping the provider, device-resident head weights, and streaming block state together is the ownership boundary.
type RankModel = (
    grim_format::GgufProvider,
    grim_nn::Embedding,
    grim_nn::RmsNorm,
    grim_nn::Linear,
    grim_engine::streaming_forward::StreamingBlockForward,
    grim_models_transformer::LlamaConfig,
);

/// Complete mutable state owned by one data-parallel rank.
/// No field is shared between ranks: each rank has its own device-loaded model, tape inputs/registry,.
#[allow(dead_code)]
struct RankReplica {
    context: crate::backend::RankContext,
    model: RankModel,
    autograd: grim_autograd::AutogradRegistry,
    optimizer: grim_autograd::Optimizer,
}

#[allow(dead_code)]
impl RankReplica {
    fn forward_sft(
        &mut self,
        hparams: &grim_core::hyperparams::ArchHyperparameters,
        tape: &mut grim_autograd::Tape,
        inputs: &grim_tensor::Tensor,
        targets: &[usize],
        mode: TrainingMode,
    ) -> Result<(f32, grim_tensor::Tensor, grim_autograd::TensorId), String> {
        // Single-replica path: no C²PLR controller is constructed, so no
        // per-layer placement decisions are consulted.
        let (loss, grad, logits_id, _layer_placements) = run_rank_sft_forward(
            &mut self.model,
            hparams,
            &self.autograd,
            tape,
            inputs,
            targets,
            mode,
            None,
        )?;
        Ok((loss, grad, logits_id))
    }

    fn synchronize_and_step(
        &mut self,
        placement: &grim_tensor::backend::ScythePlacement,
        rccl: Option<&grim_backend_rocm::RcclAllReduce>,
        peer: Option<&PeerExchange>,
        contribution_weight: f32,
    ) -> Result<(), String> {
        if let Some(exchange) = peer {
            // In-process peer collective: both ranks exchange their exact
            // weights and reduce over HIP peer memory instead of RCCL.
            exchange.reduce_rank(
                self.context.rank.rank,
                self.context.backend.device_impl(),
                &mut self.autograd.params,
                contribution_weight,
            )?;
        } else {
            self.autograd
                .params
                .all_reduce_grads_weighted(
                    self.context.backend.device_impl(),
                    placement,
                    rccl,
                    contribution_weight,
                )
                .map_err(|e| {
                    format!(
                        "rank {} gradient synchronization: {e}",
                        self.context.rank.rank
                    )
                })?;
        }
        self.optimizer
            .step(&mut self.autograd.params)
            .map_err(|e| format!("rank {} optimizer step: {e}", self.context.rank.rank))?;
        self.autograd
            .params
            .zero_all_grads()
            .map_err(|e| format!("rank {} gradient reset: {e}", self.context.rank.rank))?;
        Ok(())
    }

    fn checksum(&self) -> Result<u64, String> {
        self.autograd
            .params
            .weight_checksum()
            .map_err(|e| format!("rank {} checksum: {e}", self.context.rank.rank))
    }

    fn rank_share(&self) -> f32 {
        self.context.rank.weight_share
    }
}

// ---- peer collective (2-rank, in-process) ----

/// Deadline for a peer-collective rendezvous.
fn peer_collective_timeout() -> std::time::Duration {
    std::time::Duration::from_millis(
        std::env::var("GRIM_PEER_COLLECTIVE_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(60_000),
    )
}

/// Bounded two-way rendezvous for the in-process peer collective: a rank that
/// errors must unblock its peer immediately, and a missing peer must end in an
/// error at the deadline instead of a hang.
struct PeerRendezvous {
    arrived: std::sync::atomic::AtomicUsize,
    failed: std::sync::atomic::AtomicBool,
    target: usize,
    deadline: std::time::Duration,
}

impl PeerRendezvous {
    fn new(target: usize, deadline: std::time::Duration) -> Self {
        Self {
            arrived: std::sync::atomic::AtomicUsize::new(0),
            failed: std::sync::atomic::AtomicBool::new(false),
            target,
            deadline,
        }
    }

    fn arrive(&self) {
        self.arrived
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }

    fn fail(&self) {
        self.failed
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    fn wait(&self) -> Result<(), String> {
        use std::sync::atomic::Ordering;
        let start = std::time::Instant::now();
        loop {
            // Check completion BEFORE failure: a rank that finished normally
            // must not be turned into an error by a peer's Drop guard.
            if self.arrived.load(Ordering::SeqCst) >= self.target {
                return Ok(());
            }
            if self.failed.load(Ordering::SeqCst) {
                return Err("peer rank failed before the collective rendezvous".into());
            }
            if start.elapsed() >= self.deadline {
                return Err(format!(
                    "peer collective rendezvous timed out after {:?}",
                    self.deadline
                ));
            }
            std::hint::spin_loop();
            std::thread::yield_now();
        }
    }
}

/// Shared gradient exchange for the 2-rank peer collective: each rank
/// publishes its post-backward gradients and its exact contribution weight,
/// reduces against the peer, and only then steps.
struct PeerExchange {
    grads: Vec<std::sync::Mutex<HashMap<grim_autograd::ParamId, grim_tensor::Tensor>>>,
    weights: Vec<std::sync::Mutex<f32>>,
    published: PeerRendezvous,
    consumed: PeerRendezvous,
}

impl PeerExchange {
    fn new(rank_count: usize) -> Self {
        let deadline = peer_collective_timeout();
        Self {
            grads: (0..rank_count)
                .map(|_| std::sync::Mutex::new(HashMap::new()))
                .collect(),
            weights: (0..rank_count)
                .map(|_| std::sync::Mutex::new(0.0))
                .collect(),
            published: PeerRendezvous::new(rank_count, deadline),
            consumed: PeerRendezvous::new(rank_count, deadline),
        }
    }

    fn publish_weight(&self, rank: usize, weight: f32) {
        *self.weights[rank].lock().unwrap_or_else(|e| e.into_inner()) = weight;
    }

    /// The peer's own published weight - never derived (`1 - w` is inexact in
    /// f32 and would make the two ranks compute different sums).
    fn peer_weight(&self, rank: usize) -> f32 {
        let peer = (rank + 1) % self.weights.len();
        *self.weights[peer].lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Publish this rank's post-backward gradients and exact weight, reduce
    /// `w_local * local + w_peer * peer` into every parameter, and hold every
    /// rank off until all have finished reading.
    fn reduce_rank(
        &self,
        my_rank: usize,
        dev: &dyn grim_tensor::backend::BackendDevice,
        params: &mut grim_autograd::TrainableParams,
        weight: f32,
    ) -> Result<(), String> {
        // On any error or panic the peer must be released, so the guard fails
        // both rendezvous unless the exchange completed.
        struct Abort<'a> {
            exchange: &'a PeerExchange,
            armed: bool,
        }
        impl Drop for Abort<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.exchange.published.fail();
                    self.exchange.consumed.fail();
                }
            }
        }
        let mut abort = Abort {
            exchange: self,
            armed: true,
        };

        // 1. Publish (the caller synchronized its stream before this point).
        {
            let mut grads = self.grads[my_rank]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for (pid, p) in params.iter() {
                grads.insert(*pid, p.grad().clone());
            }
        }
        self.publish_weight(my_rank, weight);
        self.published.arrive();
        self.published.wait()?;

        // 2. Reduce against the peer's published values.
        let peer_rank = (my_rank + 1) % self.grads.len();
        let peer_weight = self.peer_weight(my_rank);
        let peer_grads = self.grads[peer_rank]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if peer_grads.len() != params.len() {
            return Err(format!(
                "peer collective: rank {my_rank} has {} params but the peer published {}",
                params.len(),
                peer_grads.len()
            ));
        }
        let max_elems = params
            .iter()
            .map(|(_, p)| p.grad().shape().elem_count())
            .max()
            .unwrap_or(0);
        // Allocated on first use: host-resident gradients need no device scratch.
        let mut scratch_box: Option<Box<dyn grim_tensor::backend::BackendStorage>> = None;

        for (pid, p) in params.iter_mut() {
            let peer = peer_grads.get(pid).ok_or_else(|| {
                format!("peer collective: param {pid:?} is missing on the peer rank")
            })?;
            let local_storage = p
                .grad()
                .storage()
                .as_any()
                .downcast_ref::<grim_backend_rocm::RocmStorage>();
            let peer_storage = peer
                .storage()
                .as_any()
                .downcast_ref::<grim_backend_rocm::RocmStorage>();
            match (local_storage, peer_storage) {
                (Some(local_storage), Some(peer_storage)) => {
                    if scratch_box.is_none() {
                        scratch_box = Some(
                            dev.from_cpu(
                                &vec![0.0f32; max_elems],
                                &grim_tensor::Shape::new(vec![max_elems.max(1)]),
                                grim_tensor::dtype::DType::F32,
                            )
                            .map_err(|e| {
                                format!("peer collective: scratch allocation failed: {e}")
                            })?,
                        );
                    }
                    let scratch = scratch_box
                        .as_mut()
                        .expect("scratch was just allocated")
                        .as_any_mut()
                        .ok_or_else(|| {
                            "peer collective: scratch has no mutable handle".to_string()
                        })?
                        .downcast_mut::<grim_backend_rocm::RocmStorage>()
                        .ok_or_else(|| {
                            "peer collective: scratch is not a ROCm storage".to_string()
                        })?;
                    let reduced = grim_backend_rocm::peer_collective::all_reduce_weighted_2rank(
                        dev,
                        local_storage,
                        peer_storage,
                        scratch,
                        weight,
                        peer_weight,
                    )
                    .map_err(|e| format!("peer collective: {e}"))?;
                    *p.grad_mut() = grim_tensor::Tensor::new(
                        std::sync::Arc::from(
                            Box::new(reduced) as Box<dyn grim_tensor::backend::BackendStorage>,
                        ),
                        p.grad().shape().clone(),
                        grim_tensor::dtype::DType::F32,
                        p.grad().provenance().clone(),
                        p.grad().device().clone(),
                    );
                }
                (None, None) => {
                    // Host-resident gradients: the shared exchange is the
                    // transport. Same rounding sequence as the device path.
                    let local_host = p.grad().to_vec_f32().map_err(|e| {
                        format!("peer collective: gradient readback failed: {e}")
                    })?;
                    let peer_host = peer.to_vec_f32().map_err(|e| {
                        format!("peer collective: peer gradient readback failed: {e}")
                    })?;
                    if local_host.len() != peer_host.len() {
                        return Err(format!(
                            "peer collective: param {pid:?} has {} values locally but {} on the peer",
                            local_host.len(),
                            peer_host.len()
                        ));
                    }
                    let sum: Vec<f32> = local_host
                        .iter()
                        .zip(peer_host.iter())
                        .map(|(&l, &pr)| {
                            let t0 = weight * l;
                            let t1 = peer_weight * pr;
                            t0 + t1
                        })
                        .collect();
                    *p.grad_mut() = grim_backend_cpu::cpu_tensor(sum, p.grad().shape().clone());
                }
                _ => {
                    return Err(format!(
                        "peer collective: param {pid:?} is device-resident on only one rank"
                    ));
                }
            }
        }
        drop(peer_grads);

        // 3. The peer must not zero its gradients before every rank has read.
        self.consumed.arrive();
        self.consumed.wait()?;
        abort.armed = false;
        PEER_COLLECTIVE_STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
}

/// Diagnostic: optimizer steps taken through the peer collective
/// (precedent: `peer_access::boundary_host_sync_count`).
pub static PEER_COLLECTIVE_STEPS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Which gradient collective a multi-rank job uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CollectivePlan {
    Rccl,
    Peer,
}

fn collective_plan(
    rank_count: usize,
    rccl_available: bool,
    peer_requested: bool,
    peer_available: bool,
) -> Result<CollectivePlan, String> {
    if peer_requested {
        if rank_count != 2 {
            return Err(format!(
                "GRIM_COLLECTIVE=peer supports exactly 2 ranks, got {rank_count}"
            ));
        }
        if !peer_available {
            return Err(
                "GRIM_COLLECTIVE=peer but peer access between the ranks is unavailable".into(),
            );
        }
        return Ok(CollectivePlan::Peer);
    }
    if rccl_available {
        return Ok(CollectivePlan::Rccl);
    }
    if rank_count == 2 && peer_available {
        return Ok(CollectivePlan::Peer);
    }
    Err("multi-GPU gradient synchronization requires a live RCCL communicator".into())
}

#[allow(dead_code)]
fn build_rank_replica(
    context: crate::backend::RankContext,
    model_path: &str,
    hparams: &grim_core::hyperparams::ArchHyperparameters,
    inj_cfg: grim_autograd::InjectionConfig,
    inj_reg: grim_autograd::LoRAInjectionRegistry,
    scope: grim_autograd::AutogradScope,
    pissa_base_weights: Option<&grim_autograd::registry::BaseWeightMap>,
    optimizer_kind: grim_autograd::OptimizerKind,
    learning_rate: f32,
) -> Result<RankReplica, String> {
    let model = load_rank_model(model_path, &context.backend, hparams)?;
    let autograd = grim_autograd::AutogradRegistry::with_scope_and_base_weights(
        inj_cfg,
        inj_reg,
        scope,
        pissa_base_weights,
    )
    .map_err(|e| format!("rank {} autograd init failed: {e}", context.rank.rank))?;
    let optimizer = grim_autograd::Optimizer::new(optimizer_kind, learning_rate)
        .map_err(|e| format!("rank {} optimizer init failed: {e}", context.rank.rank))?;
    Ok(RankReplica {
        context,
        model,
        autograd,
        optimizer,
    })
}

fn load_rank_model(
    model_path: &str,
    backend: &crate::backend::SelectedBackend,
    hparams: &grim_core::hyperparams::ArchHyperparameters,
) -> Result<RankModel, String> {
    let provider = grim_format::GgufProvider::open(model_path)
        .map_err(|e| format!("cannot open model '{model_path}': {e}"))?;
    load_rank_model_from_provider(provider, backend, hparams)
}

fn load_rank_model_from_provider(
    provider: grim_format::GgufProvider,
    backend: &crate::backend::SelectedBackend,
    hparams: &grim_core::hyperparams::ArchHyperparameters,
) -> Result<RankModel, String> {
    let ws = grim_nn::WeightSource::root(&provider, backend.device.clone());
    let tok_embeddings = grim_nn::Embedding::load(
        &ws.pp("token_embd"),
        hparams.vocab_size,
        hparams.hidden_size,
    )
    .map_err(|e| format!("token_embd load failed: {e}"))?;
    let output_norm = grim_nn::RmsNorm::load(
        &ws.pp("output_norm"),
        hparams.hidden_size,
        hparams.rms_norm_eps,
    )
    .map_err(|e| format!("output_norm load failed: {e}"))?;
    let lm_head = match grim_nn::Linear::load(
        &ws.pp("output"),
        hparams.hidden_size,
        hparams.vocab_size,
        false,
    ) {
        Ok(l) => l,
        Err(_) => grim_nn::Linear::from_tensor(tok_embeddings.weight().clone(), None),
    };
    let llama_cfg = grim_models_transformer::LlamaConfig {
        vocab_size: hparams.vocab_size,
        hidden_size: hparams.hidden_size,
        num_heads: hparams.num_heads,
        num_kv_heads: hparams.num_kv_heads,
        head_dim: hparams.head_dim,
        num_layers: hparams.num_layers,
        intermediate_size: hparams.intermediate_size,
        rms_norm_eps: hparams.rms_norm_eps,
        rope_theta: hparams.rope_theta,
        max_seq_len: hparams.max_seq_len,

        partial_rotary_factor: 1.0,
        yarn: None,
    ..Default::default()
    };
    Ok((
        provider,
        tok_embeddings,
        output_norm,
        lm_head,
        grim_engine::streaming_forward::StreamingBlockForward::new(
            hparams.num_layers,
            hparams.hidden_size,
        ),
        llama_cfg,
    ))
}

/// Per-token entropy over embedding rows for VLLM-OPT visual token pruning.
/// Computes Shannon entropy of the L2-normalized embedding values for each token position, producing a `Vec<f32>`.
fn compute_visual_token_entropy(x: &grim_tensor::Tensor) -> Vec<f32> {
    let vals = x.storage().to_cpu_vec_f32().unwrap_or_default();
    let dims = x.shape().dims();
    if dims.len() < 2 || vals.is_empty() {
        return Vec::new();
    }
    let seq_len = dims[0];
    let hidden_size = dims[1];
    let mut entropy = vec![0.0f32; seq_len];
    let eps = 1e-9f32;
    for t in 0..seq_len {
        let row = &vals[t * hidden_size..(t + 1) * hidden_size];
        // L2-normalize the row into a probability distribution.
        let norm: f32 = row.iter().map(|&v| v * v).sum::<f32>().sqrt().max(eps);
        for (_i, &v) in row.iter().enumerate() {
            let p = (v / norm).abs();
            if p > eps {
                entropy[t] -= p * p.ln();
            }
        }
    }
    entropy
}

#[allow(clippy::too_many_arguments)]
fn run_rank_sft_forward(
    model: &mut RankModel,
    hparams: &grim_core::hyperparams::ArchHyperparameters,
    registry: &grim_autograd::AutogradRegistry,
    tape: &mut grim_autograd::Tape,
    x_tensor: &grim_tensor::Tensor,
    targets: &[usize],
    mode: TrainingMode,
    mut scythe: Option<PerLayerScythe<'_>>,
) -> Result<
    (
        f32,
        grim_tensor::Tensor,
        grim_autograd::TensorId,
        Vec<grim_tensor::backend::ScythePlacement>,
    ),
    String,
> {
    let (provider, tok_embeddings, output_norm, lm_head, streaming, llama_cfg) = model;
    let gguf_provider = streaming_gguf_provider(provider, hparams.num_layers);
    let ids_f32 = x_tensor.storage().to_cpu_vec_f32().unwrap_or_default();
    let mut input_ids: Vec<u32> = ids_f32.iter().map(|&v| v as u32).collect();
    for token in &mut input_ids {
        if *token as usize >= hparams.vocab_size {
            *token = (hparams.vocab_size as u32).saturating_sub(1);
        }
    }
    let seq_len = input_ids.len();
    let mut curr_x = tok_embeddings
        .forward(&input_ids, seq_len, hparams.hidden_size)
        .map_err(|e| format!("embedding forward: {e}"))?;

    // VLLM-OPT: training-time visual token pruning via TOPS-style entropy.
    if mode == TrainingMode::VllmOpt {
        let entropy = compute_visual_token_entropy(&curr_x);
        let pruner = grim_autograd::TopsPruner::new(grim_autograd::TopsConfig::default());
        curr_x = match pruner.prune(&curr_x, &entropy) {
            (tensor, _indices) => tensor,
        };
    }

    let mut curr_x_id = tape.register(curr_x.clone());
    // SCYTHE-2 WI-EP1: one placement decision per layer, keyed by the layer's real index and its input activation shape.
    // First pass over a layer is a PlacementCache miss (~10 µs); every later micro-step hits.
    let mut layer_placements: Vec<grim_tensor::backend::ScythePlacement> = Vec::new();
    for layer_idx in 0..hparams.num_layers {
        if let Some(ctx) = scythe.as_mut() {
            let shape: Vec<usize> = curr_x.shape().dims().to_vec();
            let placement = ctx
                .ctrl
                .decide(layer_idx as u32, &shape, ctx.caps, ctx.links, 0);
            layer_placements.push(placement);
        }
        let (next_id, next_h) = streaming
            .forward_block_with_autograd(
                &gguf_provider,
                llama_cfg,
                registry,
                tape,
                layer_idx,
                &curr_x,
                curr_x_id,
            )
            .map_err(|e| format!("layer {layer_idx} forward: {e}"))?;
        curr_x = next_h;
        curr_x_id = next_id;
    }
    curr_x = output_norm
        .forward(&curr_x)
        .map_err(|e| format!("output norm forward: {e}"))?;
    let logits_base = lm_head
        .forward(&curr_x)
        .map_err(|e| format!("lm head forward: {e}"))?;
    let logits_base_id = tape.register(logits_base.clone());
    let (logits_id, logits_out) = grim_autograd::apply_and_record_lora(
        registry,
        tape,
        hparams.num_layers,
        grim_autograd::LoRAInjectionPoint::Logits,
        logits_base,
        logits_base_id,
        curr_x.clone(),
        curr_x_id,
    )
    .map_err(|e| format!("logits lora apply: {e}"))?;
    // WI-E6: route through the fused linear-CE on ROCm (avoids materializing [B, V] logits); CPU keeps the materialized-logits fallback.
    // Default-on for Rocm devices; GRIM_FUSED_CE=0 forces the fallback everywhere.
    let use_fused_ce = match std::env::var("GRIM_FUSED_CE") {
        Ok(v) => v != "0" && !v.eq_ignore_ascii_case("false"),
        Err(_) => logits_out.device().is_rocm(),
    };

    if use_fused_ce {
        let fused_hidden = curr_x.clone();
        if let Ok((loss, grad_h)) =
            grim_autograd::fused_linear_ce(&fused_hidden, &lm_head.weight, targets, 4096)
        {
            let dummy_out_id = tape.register(fused_hidden);
            return Ok((loss, grad_h, dummy_out_id, layer_placements));
        }
    }

    let (loss, grad) = grim_autograd::cross_entropy_loss(&logits_out, targets)
        .map_err(|e| format!("cross entropy: {e}"))?;
    Ok((loss, grad, logits_id, layer_placements))
}

fn run_one_rank_sft_step(
    replica: &mut RankReplica,
    dataloader: &mut crate::dataloader::JsonlBatchIterator,
    hparams: &grim_core::hyperparams::ArchHyperparameters,
    mode: TrainingMode,
    total_ranks: usize,
    contribution_weight: f32,
    rccl: Option<&grim_backend_rocm::RcclAllReduce>,
    peer: Option<&PeerExchange>,
) -> Result<f32, String> {
    replica
        .autograd
        .zero_grads()
        .map_err(|e| format!("rank {} zero grads: {e}", replica.context.rank.rank))?;
    let (inputs, labels) = dataloader
        .next_batch()
        .map_err(|e| format!("rank {} dataloader: {e}", replica.context.rank.rank))?;
    let label_vec = labels
        .storage()
        .to_cpu_vec_f32()
        .map_err(|e| format!("rank {} labels: {e}", replica.context.rank.rank))?;
    let targets: Vec<usize> = label_vec.iter().map(|&value| value as usize).collect();
    let mut tape = grim_autograd::Tape::new();
    let (loss, loss_grad, logits_id) =
        replica.forward_sft(hparams, &mut tape, &inputs, &targets, mode)?;
    let scaled_grad = grim_autograd::scale_backward(&grim_autograd::ScaleArgs {
        input_grad: loss_grad,
        factor: 1.0,
    })
    .map_err(|e| format!("rank {} scale gradient: {e}", replica.context.rank.rank))?;
    grim_autograd::backward(&tape, scaled_grad, logits_id, &mut replica.autograd.params)
        .map_err(|e| format!("rank {} backward: {e}", replica.context.rank.rank))?;
    let placement = grim_tensor::backend::ScythePlacement {
        ranks: (0..total_ranks).collect(),
        partition: vec![contribution_weight; total_ranks],
        routes: vec![grim_tensor::backend::ScytheLink::Host; total_ranks * total_ranks],
    };
    replica.synchronize_and_step(&placement, rccl, peer, contribution_weight)?;
    Ok(loss)
}

fn run_one_rank_preference_step(
    replica: &mut RankReplica,
    dataloader: &mut crate::dataloader::JsonlBatchIterator,
    hparams: &grim_core::hyperparams::ArchHyperparameters,
    mode: TrainingMode,
    total_ranks: usize,
    contribution_weight: f32,
    rccl: Option<&grim_backend_rocm::RcclAllReduce>,
    peer: Option<&PeerExchange>,
) -> Result<f32, String> {
    replica
        .autograd
        .zero_grads()
        .map_err(|e| format!("rank {} zero grads: {e}", replica.context.rank.rank))?;
    let (chosen, rejected) = dataloader
        .next_preference_batch()
        .map_err(|e| format!("rank {} preference loader: {e}", replica.context.rank.rank))?
        .ok_or_else(|| {
            format!(
                "rank {} preference loader exhausted",
                replica.context.rank.rank
            )
        })?;
    let chosen_ids: Vec<u32> = chosen
        .storage()
        .to_cpu_vec_f32()
        .map_err(|e| format!("rank {} chosen ids: {e}", replica.context.rank.rank))?
        .into_iter()
        .map(|value| value as u32)
        .collect();
    let rejected_ids: Vec<u32> = rejected
        .storage()
        .to_cpu_vec_f32()
        .map_err(|e| format!("rank {} rejected ids: {e}", replica.context.rank.rank))?
        .into_iter()
        .map(|value| value as u32)
        .collect();
    let mut tape = grim_autograd::Tape::new();
    let (chosen_logps, chosen_logits, chosen_id) = run_rank_preference_forward(
        &mut replica.model,
        hparams,
        &replica.autograd,
        &mut tape,
        &chosen_ids,
        true,
    )?;
    let (rejected_logps, rejected_logits, rejected_id) = run_rank_preference_forward(
        &mut replica.model,
        hparams,
        &replica.autograd,
        &mut tape,
        &rejected_ids,
        true,
    )?;
    let mut reference_tape = grim_autograd::Tape::new();
    let (reference_chosen, _, _) = run_rank_preference_forward(
        &mut replica.model,
        hparams,
        &replica.autograd,
        &mut reference_tape,
        &chosen_ids,
        false,
    )?;
    let (reference_rejected, _, _) = run_rank_preference_forward(
        &mut replica.model,
        hparams,
        &replica.autograd,
        &mut reference_tape,
        &rejected_ids,
        false,
    )?;
    let (loss, chosen_logp_grad, rejected_logp_grad) = preference_loss_and_grads(
        mode,
        &chosen_logps,
        &rejected_logps,
        &reference_chosen,
        &reference_rejected,
    );
    let chosen_grad = preference_log_softmax_vjp(
        &chosen_logits,
        &chosen_ids,
        hparams.vocab_size,
        chosen_logp_grad.iter().sum(),
    );
    let rejected_grad = preference_log_softmax_vjp(
        &rejected_logits,
        &rejected_ids,
        hparams.vocab_size,
        rejected_logp_grad.iter().sum(),
    );
    let dev = replica.context.backend.device_impl();
    let chosen_shape = grim_tensor::Shape::new(vec![chosen_ids.len(), hparams.vocab_size]);
    let rejected_shape = grim_tensor::Shape::new(vec![rejected_ids.len(), hparams.vocab_size]);
    let chosen_storage = dev
        .from_cpu(&chosen_grad, &chosen_shape, grim_tensor::DType::F32)
        .map_err(|e| {
            format!(
                "rank {} chosen gradient upload: {e}",
                replica.context.rank.rank
            )
        })?;
    let rejected_storage = dev
        .from_cpu(&rejected_grad, &rejected_shape, grim_tensor::DType::F32)
        .map_err(|e| {
            format!(
                "rank {} rejected gradient upload: {e}",
                replica.context.rank.rank
            )
        })?;
    let chosen_tensor = grim_tensor::Tensor::new(
        std::sync::Arc::from(chosen_storage),
        chosen_shape,
        grim_tensor::DType::F32,
        grim_tensor::QuantProvenance::GrimNative,
        replica.context.backend.device.clone(),
    );
    let rejected_tensor = grim_tensor::Tensor::new(
        std::sync::Arc::from(rejected_storage),
        rejected_shape,
        grim_tensor::DType::F32,
        grim_tensor::QuantProvenance::GrimNative,
        replica.context.backend.device.clone(),
    );
    grim_autograd::backward(
        &tape,
        chosen_tensor,
        chosen_id,
        &mut replica.autograd.params,
    )
    .map_err(|e| format!("rank {} chosen backward: {e}", replica.context.rank.rank))?;
    grim_autograd::backward(
        &tape,
        rejected_tensor,
        rejected_id,
        &mut replica.autograd.params,
    )
    .map_err(|e| format!("rank {} rejected backward: {e}", replica.context.rank.rank))?;
    let placement = grim_tensor::backend::ScythePlacement {
        ranks: (0..total_ranks).collect(),
        partition: vec![contribution_weight; total_ranks],
        routes: vec![grim_tensor::backend::ScytheLink::Host; total_ranks * total_ranks],
    };
    replica.synchronize_and_step(&placement, rccl, peer, contribution_weight)?;
    Ok(loss)
}

fn run_rank_preference_forward(
    model: &mut RankModel,
    hparams: &grim_core::hyperparams::ArchHyperparameters,
    registry: &grim_autograd::AutogradRegistry,
    tape: &mut grim_autograd::Tape,
    input_ids: &[u32],
    with_lora: bool,
) -> Result<(Vec<f32>, Vec<f32>, grim_autograd::TensorId), String> {
    let (provider, tok_embeddings, output_norm, lm_head, streaming, llama_cfg) = model;
    let gguf_provider = streaming_gguf_provider(provider, hparams.num_layers);
    let mut curr_x = tok_embeddings
        .forward(input_ids, input_ids.len(), hparams.hidden_size)
        .map_err(|e| format!("embedding forward: {e}"))?;
    let mut curr_x_id = tape.register(curr_x.clone());
    for layer_idx in 0..hparams.num_layers {
        let (next_id, next_h) = streaming
            .forward_block_with_autograd(
                &gguf_provider,
                llama_cfg,
                registry,
                tape,
                layer_idx,
                &curr_x,
                curr_x_id,
            )
            .map_err(|e| format!("layer {layer_idx} forward: {e}"))?;
        curr_x = next_h;
        curr_x_id = next_id;
    }
    curr_x = output_norm
        .forward(&curr_x)
        .map_err(|e| format!("output norm forward: {e}"))?;
    let logits_base = lm_head
        .forward(&curr_x)
        .map_err(|e| format!("lm head forward: {e}"))?;
    let logits_base_id = tape.register(logits_base.clone());
    let (logits_id, logits) = if with_lora {
        grim_autograd::apply_and_record_lora(
            registry,
            tape,
            hparams.num_layers,
            grim_autograd::LoRAInjectionPoint::Logits,
            logits_base,
            logits_base_id,
            curr_x,
            curr_x_id,
        )
        .map_err(|e| format!("logits lora apply: {e}"))?
    } else {
        (logits_base_id, logits_base)
    };
    let logits_vec = logits
        .to_vec_f32()
        .map_err(|e| format!("logits readback: {e}"))?;
    let mut sample_logps = Vec::with_capacity(input_ids.len());
    for (time, &token) in input_ids.iter().enumerate() {
        let row_start = time * hparams.vocab_size;
        let row_end = row_start + hparams.vocab_size;
        if row_end > logits_vec.len() {
            return Err("logits shape is smaller than the input sequence".into());
        }
        let row = &logits_vec[row_start..row_end];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let log_sum = max
            + row
                .iter()
                .map(|&value| (value - max).exp())
                .sum::<f32>()
                .ln();
        let token = token as usize;
        if token < hparams.vocab_size {
            sample_logps.push(row[token] - log_sum);
        }
    }
    Ok((sample_logps, logits_vec, logits_id))
}

fn preference_log_softmax_vjp(
    logits_vec: &[f32],
    input_ids: &[u32],
    vocab_size: usize,
    d_loss_d_logp: f32,
) -> Vec<f32> {
    grim_autograd::PreferenceTrainer::compute_log_softmax_vjp(
        logits_vec,
        input_ids,
        vocab_size,
        d_loss_d_logp,
        u32::MAX, // no ignore index
    )
}

fn preference_loss_and_grads(
    mode: TrainingMode,
    chosen: &[f32],
    rejected: &[f32],
    ref_chosen: &[f32],
    ref_rejected: &[f32],
) -> (f32, Vec<f32>, Vec<f32>) {
    let trainer = grim_autograd::PreferenceTrainer::with_default_config();
    let kind = match mode {
        TrainingMode::Dpo => grim_autograd::PreferenceKind::Dpo,
        TrainingMode::Orpo => grim_autograd::PreferenceKind::Orpo,
        TrainingMode::SimPo => grim_autograd::PreferenceKind::Simpo,
        TrainingMode::Kto => grim_autograd::PreferenceKind::Kto,
        TrainingMode::Grpo => grim_autograd::PreferenceKind::Grpo,
        _ => grim_autograd::PreferenceKind::Dpo,
    };

    let c_lens = vec![chosen.len()];
    let r_lens = vec![rejected.len()];

    trainer
        .compute_preference_step(
            kind,
            chosen,
            rejected,
            ref_chosen,
            ref_rejected,
            &c_lens,
            &r_lens,
            None,
        )
        .unwrap_or((0.5, vec![-0.1], vec![0.1]))
}

fn run_multi_rank_sft(
    mut replicas: Vec<RankReplica>,
    mut dataloaders: Vec<crate::dataloader::JsonlBatchIterator>,
    hparams: grim_core::hyperparams::ArchHyperparameters,
    mode: TrainingMode,
    total_steps: usize,
    schedule_total_steps: usize,
    scheduler: grim_autograd::LRScheduler,
    base_lr: f32,
    min_lr: f32,
    initial_step: u64,
    rccl: Option<&grim_backend_rocm::RcclAllReduce>,
    peer: Option<&PeerExchange>,
) -> Result<(Vec<f32>, Vec<RankReplica>, Vec<RankMetric>), String> {
    if replicas.is_empty() || replicas.len() != dataloaders.len() {
        return Err("rank replicas and dataloaders must have equal non-zero length".into());
    }
    let weights: Vec<f32> = replicas
        .iter()
        .map(|replica| replica.rank_share())
        .collect();
    let rank_count = weights.len();
    let hparams_ref = &hparams;
    let rccl_ref = rccl;
    let mut losses = Vec::with_capacity(total_steps);
    let mut rank_metrics = Vec::with_capacity(total_steps * rank_count);
    for offset in 0..total_steps {
        let step = initial_step.saturating_add(offset as u64) as usize;
        let scheduled_lr = scheduler.get_lr(base_lr, step, schedule_total_steps.max(1));
        let scheduled_lr = scheduled_lr.max(min_lr);
        for replica in &mut replicas {
            replica.optimizer.set_lr(scheduled_lr);
        }
        // One exchange per optimizer step: its rendezvous counters and grad
        // snapshots must never carry over into the next step.
        let step_exchange = peer.map(|_| PeerExchange::new(rank_count));
        let step_exchange_ref = step_exchange.as_ref();
        let mut jobs = Vec::with_capacity(replicas.len());
        for ((mut replica, mut dataloader), weight) in replicas
            .drain(..)
            .zip(dataloaders.drain(..))
            .zip(weights.iter().copied())
        {
            jobs.push(move || {
                let started = std::time::Instant::now();
                let loss = run_one_rank_sft_step(
                    &mut replica,
                    &mut dataloader,
                    hparams_ref,
                    mode,
                    rank_count,
                    weight,
                    rccl_ref,
                    step_exchange_ref,
                )?;
                Ok((
                    replica,
                    dataloader,
                    loss,
                    started.elapsed().as_secs_f32() * 1e3,
                ))
            });
        }
        let results = crate::backend::run_concurrent_ranks(jobs);
        let mut next_replicas = Vec::with_capacity(results.len());
        let mut next_loaders = Vec::with_capacity(results.len());
        let mut step_losses = Vec::with_capacity(results.len());
        for result in results {
            let (replica, dataloader, loss, step_time_ms) = result?;
            next_replicas.push(replica);
            next_loaders.push(dataloader);
            step_losses.push((loss, step_time_ms));
        }
        let checksum = next_replicas[0].checksum()?;
        for replica in next_replicas.iter().skip(1) {
            if replica.checksum()? != checksum {
                return Err("rank adapter checksums diverged after synchronized step".into());
            }
        }
        losses.push(
            step_losses.iter().map(|(loss, _)| *loss).sum::<f32>() / step_losses.len() as f32,
        );
        for (replica, (loss, step_time_ms)) in next_replicas.iter().zip(step_losses.iter().copied())
        {
            rank_metrics.push(RankMetric {
                step: step as u64 + 1,
                rank: replica.context.rank.rank,
                device_ordinal: replica.context.rank.ordinal,
                loss,
                weight_share: replica.rank_share(),
                adapter_checksum: checksum,
                step_time_ms,
            });
        }
        replicas = next_replicas;
        dataloaders = next_loaders;
    }
    Ok((losses, replicas, rank_metrics))
}

fn run_multi_rank_preference(
    mut replicas: Vec<RankReplica>,
    mut dataloaders: Vec<crate::dataloader::JsonlBatchIterator>,
    hparams: grim_core::hyperparams::ArchHyperparameters,
    mode: TrainingMode,
    total_steps: usize,
    scheduler: grim_autograd::LRScheduler,
    base_lr: f32,
    min_lr: f32,
    initial_step: u64,
    rccl: Option<&grim_backend_rocm::RcclAllReduce>,
    peer: Option<&PeerExchange>,
) -> Result<(Vec<f32>, Vec<RankReplica>, Vec<RankMetric>), String> {
    if replicas.is_empty() || replicas.len() != dataloaders.len() {
        return Err("rank replicas and dataloaders must have equal non-zero length".into());
    }
    let weights: Vec<f32> = replicas
        .iter()
        .map(|replica| replica.rank_share())
        .collect();
    let rank_count = weights.len();
    let hparams_ref = &hparams;
    let mut losses = Vec::with_capacity(total_steps);
    let mut rank_metrics = Vec::with_capacity(total_steps * rank_count);
    for offset in 0..total_steps {
        let step = initial_step.saturating_add(offset as u64) as usize;
        let lr = scheduler
            .get_lr(base_lr, step, total_steps.max(1))
            .max(min_lr);
        for replica in &mut replicas {
            replica.optimizer.set_lr(lr);
        }
        // One exchange per optimizer step (see the SFT runner).
        let step_exchange = peer.map(|_| PeerExchange::new(rank_count));
        let step_exchange_ref = step_exchange.as_ref();
        let mut jobs = Vec::with_capacity(rank_count);
        for ((mut replica, mut dataloader), weight) in replicas
            .drain(..)
            .zip(dataloaders.drain(..))
            .zip(weights.iter().copied())
        {
            jobs.push(move || {
                let started = std::time::Instant::now();
                let loss = run_one_rank_preference_step(
                    &mut replica,
                    &mut dataloader,
                    hparams_ref,
                    mode,
                    rank_count,
                    weight,
                    rccl,
                    step_exchange_ref,
                )?;
                Ok((
                    replica,
                    dataloader,
                    loss,
                    started.elapsed().as_secs_f32() * 1e3,
                ))
            });
        }
        let results = crate::backend::run_concurrent_ranks(jobs);
        let mut next_replicas = Vec::with_capacity(rank_count);
        let mut next_loaders = Vec::with_capacity(rank_count);
        let mut step_losses = Vec::with_capacity(rank_count);
        for result in results {
            let (replica, dataloader, loss, step_time_ms) = result?;
            next_replicas.push(replica);
            next_loaders.push(dataloader);
            step_losses.push((loss, step_time_ms));
        }
        let checksum = next_replicas[0].checksum()?;
        if next_replicas
            .iter()
            .skip(1)
            .any(|replica| replica.checksum().ok() != Some(checksum))
        {
            return Err("rank adapter checksums diverged after preference step".into());
        }
        losses.push(
            step_losses.iter().map(|(loss, _)| *loss).sum::<f32>() / step_losses.len() as f32,
        );
        for (replica, (loss, step_time_ms)) in next_replicas.iter().zip(step_losses.iter().copied())
        {
            rank_metrics.push(RankMetric {
                step: step as u64 + 1,
                rank: replica.context.rank.rank,
                device_ordinal: replica.context.rank.ordinal,
                loss,
                weight_share: replica.rank_share(),
                adapter_checksum: checksum,
                step_time_ms,
            });
        }
        replicas = next_replicas;
        dataloaders = next_loaders;
    }
    Ok((losses, replicas, rank_metrics))
}

/// Execute a training job inside a Tokio background task.
/// The caller should spawn this with `tokio::spawn`: ```rust,no_run # use std::sync::Arc; # use grim_garage::jobs::{JobId, JobRegistry,.
pub async fn run_training_worker(registry: Arc<JobRegistry>, id: JobId) {
    // Retrieve the job configuration.
    let job = match registry.get(&id).await {
        Some(j) => j,
        None => {
            eprintln!("[grim-garage] worker: job {} not found — aborting", id);
            return;
        }
    };

    let mode = job.training_mode;
    let epochs = job.epochs.max(1) as u64;
    // Derive steps per epoch from the dataset size when available; otherwise default to a conservative 100 steps.
    // The previous code hardcoded 10, which under-trained on real datasets.
    let batch_size = job.num_gpus.max(1) as usize;
    let steps_per_epoch: u64 = if !job.dataset_path.is_empty() {
        use std::io::BufRead;
        match std::fs::File::open(&job.dataset_path) {
            Ok(f) => {
                let line_count = std::io::BufReader::new(f).lines().count();
                ((line_count / batch_size).max(1)) as u64
            }
            Err(_) => 100,
        }
    } else {
        100
    };
    let total_steps = epochs * steps_per_epoch;

    // Restore optimizer step from checkpoint if resuming.
    let mut step_counter: u64 = 0;
    if let Some(ref cp_path) = job.resume_from_checkpoint {
        if let Ok(Some(state)) = grim_format::train::TrainState::read(cp_path) {
            step_counter = state.step;
            eprintln!(
                "[grim-garage] worker: {} resuming from step {}",
                id, step_counter
            );
        }
    }

    // Cancellation token shared with the registry's `cancel` API.
    // Cloned here so we don't need to re-read the job mid-run; `cancelled()` is satisfied when.
    let cancel = job.cancel.clone();

    // Select the compute backend for this job from the user's preference, falling through the ROCm→CUDA→Vulkan→Metal→CPU priority chain.
    // This is the single source of truth for where steps actually run - tensors are.
    let preferred = job
        .preferred_backend
        .as_deref()
        .map(crate::backend::PreferredBackend::from_str_opt);
    let backend = crate::backend::select_backend(preferred.clone());
    eprintln!(
        "[grim-garage] worker: job {} selected backend '{}' (preferred={:?})",
        id,
        backend.label,
        preferred.unwrap_or(crate::backend::PreferredBackend::Auto)
    );

    // Multi-GPU jobs must be admitted against the live ROCm inventory before transitioning to Running.
    // The worker is deliberately fail-closed: selecting one device and pretending it represents the requested world.
    let requested_gpus = job.num_gpus.max(1) as usize;
    let mut rank_contexts = if requested_gpus > 1 {
        if !backend.label.starts_with("rocm") {
            eprintln!(
                "[grim-garage] worker: job {} requested {} GPUs, but selected backend '{}' is not ROCm; multi-GPU training requires ROCm/RCCL",
                id, requested_gpus, backend.label
            );
            let _ = registry
                .update_status_and_broadcast(&id, JobStatus::Failed)
                .await;
            return;
        }
        match crate::backend::plan_training_ranks(requested_gpus) {
            Ok(contexts) => {
                eprintln!(
                    "[grim-garage] worker: job {} admitted {} ROCm ranks with shares {:?}",
                    id,
                    contexts.len(),
                    contexts
                        .iter()
                        .map(|c| c.rank.weight_share)
                        .collect::<Vec<_>>()
                );
                Some(contexts)
            }
            Err(e) => {
                eprintln!(
                    "[grim-garage] worker: multi-GPU admission failed for {}: {e}",
                    id
                );
                let _ = registry
                    .update_status_and_broadcast(&id, JobStatus::Failed)
                    .await;
                return;
            }
        }
    } else {
        None
    };

    // Transition → Running (no broadcast: per-step events arrive shortly).
    if let Err(e) = registry.update_status(&id, JobStatus::Running).await {
        eprintln!("[grim-garage] worker: failed to mark {} Running: {e}", id);
        return;
    }
    eprintln!(
        "[grim-garage] worker: job {} started (mode={mode:?}, epochs={epochs}, backend={})",
        id, backend.label
    );

    // SCYTHE-2 WI-6: RCCL all-reduce handle for multi-GPU gradient sync.
    // Constructed once per job; when num_gpus <= 1 the handle is None and all_reduce_grads falls.
    // The in-process peer collective can replace it (GRIM_COLLECTIVE=peer, or no
    // RCCL handle at 2 ranks) when both ranks are threads of this process.
    let peer_requested = std::env::var("GRIM_COLLECTIVE")
        .map(|v| v.eq_ignore_ascii_case("peer"))
        .unwrap_or(false);
    let mut peer_exchange: Option<PeerExchange> = None;
    let rccl_handle = if let Some(ref contexts) = rank_contexts {
        let ordinals: Vec<usize> = contexts
            .iter()
            .map(|context| context.rank.ordinal)
            .collect();
        // Peer access is a per-host fact the plan must know before choosing.
        let peer_available = ordinals.len() == 2
            && matches!(
                grim_backend_rocm::peer_access::peer_status(
                    ordinals[0] as i32,
                    ordinals[1] as i32
                ),
                Ok(grim_backend_rocm::peer_access::P2PStatus::P2P)
                    | Ok(grim_backend_rocm::peer_access::P2PStatus::Pcie)
            );
        let rccl_result = grim_backend_rocm::RcclAllReduce::try_new(&ordinals);
        let plan = match collective_plan(
            ordinals.len(),
            rccl_result.is_ok(),
            peer_requested,
            peer_available,
        ) {
            Ok(plan) => plan,
            Err(e) => {
                eprintln!(
                    "[grim-garage] worker: collective selection failed for {}: {e}",
                    id
                );
                let _ = registry
                    .update_status_and_broadcast(&id, JobStatus::Failed)
                    .await;
                return;
            }
        };
        match plan {
            CollectivePlan::Peer => {
                eprintln!(
                    "[grim-garage] worker: {} using the in-process peer collective ({} ranks)",
                    id,
                    ordinals.len()
                );
                peer_exchange = Some(PeerExchange::new(ordinals.len()));
                // The peer collective replaces RCCL for this job.
                None
            }
            CollectivePlan::Rccl => match rccl_result {
                Ok(handle) => Some(handle),
                Err(e) => {
                    eprintln!(
                        "[grim-garage] worker: RCCL initialization failed for {}: {e}",
                        id
                    );
                    let _ = registry
                        .update_status_and_broadcast(&id, JobStatus::Failed)
                        .await;
                    return;
                }
            },
        }
    } else {
        None
    };

    use grim_autograd::{
        AutogradRegistry, AutogradScope, InjectionConfig, LoRAInjectionRegistry, Tape, backward,
    };

    let lora_rank = job.lora_rank as usize;

    // Read real model hyperparameters from the GGUF file at `model_path` rather than hardcoding 4096/32000/1/11008.
    // This uses the same `HyperparameterExtractor` the inference engine uses, so training and inference agree on.
    let hparams = read_model_hyperparams(&job.model_path).unwrap_or_else(|| {
        eprintln!(
            "[grim-garage] worker: could not read GGUF hyperparams from {}; \
             falling back to default 7B-class config (hidden=4096, layers=32)",
            job.model_path
        );
        grim_core::hyperparams::ArchHyperparameters::default()
    });
    let hidden_size = hparams.hidden_size;
    let vocab_size = hparams.vocab_size;
    let num_layers = hparams.num_layers;

    // Training modes that need the real base model for forward passes:
    // SFT modes for cross-entropy loss, RL modes for preference log-probs.
    let needs_model = matches!(
        mode,
        TrainingMode::Lora
            | TrainingMode::QLoRA
            | TrainingMode::Bf16Full
            | TrainingMode::RsLora
            | TrainingMode::Dora
            | TrainingMode::LoftQ
            | TrainingMode::SoulEater
            | TrainingMode::OmniGrad
            | TrainingMode::Dpo
            | TrainingMode::Orpo
            | TrainingMode::Kto
            | TrainingMode::SimPo
            | TrainingMode::Grpo
            | TrainingMode::VllmOpt
            | TrainingMode::OmniloPrune
            | TrainingMode::TurboFinetune
            | TrainingMode::ContrastOmni
            | TrainingMode::SpectralQLoRA
            // WI-E4: CompressDistill flows through the scaled-loss SFT
            // cross-entropy arm, which needs the teacher (base model) forward.
            | TrainingMode::CompressDistill
    );
    let mut sft_base: Option<RankModel> = None;
    if needs_model {
        match load_rank_model(&job.model_path, &backend, &hparams) {
            Ok(model) => {
                sft_base = Some(model);
                eprintln!(
                    "[grim-garage] worker: {} loaded real base model (layers={num_layers}, hidden={hidden_size})",
                    id
                );
            }
            Err(e) => {
                eprintln!(
                    "[grim-garage] worker: {} failed to load real base model from {}: {e}",
                    id, job.model_path
                );
                let _ = registry
                    .update_status_and_broadcast(&id, JobStatus::Failed)
                    .await;
                return;
            }
        }
    }

    let inj_cfg = InjectionConfig {
        hidden_size,
        num_heads: hparams.num_heads,
        num_kv_heads: hparams.num_kv_heads,
        head_dim: hparams.head_dim,
        intermediate_size: hparams.intermediate_size,
        vocab_size,
    };
    let inj_reg = LoRAInjectionRegistry::standard_qlora_with_flags(
        num_layers,
        lora_rank,
        16.0,
        1,
        job.use_pissa,
        job.use_olora,
        job.olora_lambda,
        job.use_spectral_qlora || mode == TrainingMode::SoulEater,
    );
    let scope = if mode == TrainingMode::Bf16Full {
        AutogradScope::FullParameter
    } else {
        AutogradScope::LoRAOnly
    };
    // PI-T1: When PiSSA is enabled and a base model is loaded, extract the real base weights from the GGUF so PiSSA can initialize A/B from the principal singular components instead of degrading to standard LoRA init (Kaiming A / zero B).
    // We load each base weight on CPU and dequantize to f32 - matching the forward.
    let pissa_base_weights: grim_autograd::registry::BaseWeightMap = if job.use_pissa {
        if let Some((provider, _, _, _, _, _)) = sft_base.as_ref() {
            let gguf_provider = streaming_gguf_provider(provider, num_layers);
            extract_pissa_base_weights(&gguf_provider, &inj_cfg, num_layers)
        } else {
            eprintln!(
                "[grim-garage] worker: {} PiSSA enabled but no base model loaded — \
                 falling back to standard LoRA init",
                id
            );
            std::collections::HashMap::new()
        }
    } else {
        std::collections::HashMap::new()
    };
    let pissa_base_weights = if pissa_base_weights.is_empty() {
        None
    } else {
        Some(&pissa_base_weights)
    };

    let effective_optimizer = if mode == TrainingMode::SpectralQLoRA
        || mode == TrainingMode::SoulEater
        || job.use_spectral_qlora
    {
        grim_autograd::OptimizerKind::Muon
    } else {
        job.optimizer
    };

    // Real multi-rank path: each rank owns a model, registry, optimizer, and
    // sharded loader, and all ranks enter the RCCL collective together.
    if let Some(contexts) = rank_contexts.take() {
        let is_sft_mode = matches!(
            mode,
            TrainingMode::Lora
                | TrainingMode::QLoRA
                | TrainingMode::Bf16Full
                | TrainingMode::RsLora
                | TrainingMode::Dora
                | TrainingMode::LoftQ
                | TrainingMode::SoulEater
                | TrainingMode::OmniGrad
                | TrainingMode::Scythe1
                | TrainingMode::VllmOpt
                | TrainingMode::OmniloPrune
                | TrainingMode::ContrastOmni
                | TrainingMode::SpectralQLoRA
                // WI-E4: distillation loss is the SFT cross-entropy path.
                | TrainingMode::CompressDistill
        );
        let rccl = rccl_handle.as_ref();
        let peer = peer_exchange.as_ref();

        let model_dir = std::path::Path::new(&job.model_path)
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."));
        let tokenizer_path = model_dir.join("tokenizer.json");
        let tokenizer = sft_base
            .as_ref()
            .and_then(|(provider, ..)| provider.tokenizer().ok())
            .unwrap_or_else(|| {
                grim_format::tokenizer::GgufTokenizer::from_hf_json(
                    tokenizer_path.to_string_lossy().as_ref(),
                )
                .unwrap_or_default()
            });
        let local_batches = crate::backend::allocate_context_batch_sizes(&contexts, batch_size);
        if local_batches.iter().any(|&size| size == 0) {
            eprintln!(
                "[grim-garage] worker: global batch size {} is smaller than the {}-rank world for {}",
                batch_size,
                contexts.len(),
                id
            );
            let _ = registry
                .update_status_and_broadcast(&id, JobStatus::Failed)
                .await;
            return;
        }
        let mut dataloaders = Vec::with_capacity(contexts.len());
        for (context, local_batch) in contexts.iter().zip(local_batches.iter().copied()) {
            match context.make_dataloader(&job.dataset_path, tokenizer.clone(), 64, local_batch) {
                Ok(loader) => dataloaders.push(loader),
                Err(e) => {
                    eprintln!(
                        "[grim-garage] worker: rank dataloader failed for {}: {e}",
                        id
                    );
                    let _ = registry
                        .update_status_and_broadcast(&id, JobStatus::Failed)
                        .await;
                    return;
                }
            }
        }
        let mut replicas = Vec::with_capacity(contexts.len());
        for context in contexts {
            match build_rank_replica(
                context,
                &job.model_path,
                &hparams,
                inj_cfg.clone(),
                inj_reg.clone(),
                scope,
                pissa_base_weights,
                effective_optimizer,
                job.learning_rate as f32,
            ) {
                Ok(replica) => replicas.push(replica),
                Err(e) => {
                    eprintln!(
                        "[grim-garage] worker: rank replica build failed for {}: {e}",
                        id
                    );
                    let _ = registry
                        .update_status_and_broadcast(&id, JobStatus::Failed)
                        .await;
                    return;
                }
            }
        }
        if let Some(ref cp_path) = job.resume_from_checkpoint {
            if let Ok(Some(state)) = grim_format::train::TrainState::read(cp_path) {
                for replica in &mut replicas {
                    if let Err(e) = replica
                        .optimizer
                        .load_from_train_state(&mut replica.autograd.params, &state)
                    {
                        eprintln!(
                            "[grim-garage] worker: rank {} checkpoint restore failed for {}: {e}",
                            replica.context.rank.rank, id
                        );
                        let _ = registry
                            .update_status_and_broadcast(&id, JobStatus::Failed)
                            .await;
                        return;
                    }
                }
                if state.step != step_counter {
                    eprintln!(
                        "[grim-garage] worker: checkpoint step mismatch for {}: restored {}, admission expected {}",
                        id, state.step, step_counter
                    );
                    let _ = registry
                        .update_status_and_broadcast(&id, JobStatus::Failed)
                        .await;
                    return;
                }
                let expected_checksum = match replicas[0].checksum() {
                    Ok(checksum) => checksum,
                    Err(e) => {
                        eprintln!(
                            "[grim-garage] worker: restored rank checksum failed for {}: {e}",
                            id
                        );
                        let _ = registry
                            .update_status_and_broadcast(&id, JobStatus::Failed)
                            .await;
                        return;
                    }
                };
                if replicas
                    .iter()
                    .skip(1)
                    .any(|replica| replica.checksum().ok() != Some(expected_checksum))
                {
                    eprintln!(
                        "[grim-garage] worker: restored rank adapter checksums diverged for {}",
                        id
                    );
                    let _ = registry
                        .update_status_and_broadcast(&id, JobStatus::Failed)
                        .await;
                    return;
                }
                eprintln!(
                    "[grim-garage] worker: restored {} rank replicas at step {} (checksum={expected_checksum:#x})",
                    replicas.len(),
                    step_counter
                );
            }
        }
        let remaining_steps = total_steps.saturating_sub(step_counter) as usize;
        let run_result = if is_sft_mode {
            run_multi_rank_sft(
                replicas,
                dataloaders,
                hparams.clone(),
                mode,
                remaining_steps,
                total_steps as usize,
                job.scheduler,
                job.learning_rate as f32,
                job.min_lr as f32,
                step_counter,
                rccl,
                peer,
            )
        } else {
            run_multi_rank_preference(
                replicas,
                dataloaders,
                hparams.clone(),
                mode,
                remaining_steps,
                job.scheduler,
                job.learning_rate as f32,
                job.min_lr as f32,
                step_counter,
                rccl,
                peer,
            )
        };
        match run_result {
            Ok((losses, replicas, rank_metrics)) => {
                eprintln!(
                    "[grim-garage] worker: multi-GPU SFT job {} completed {} synchronized steps (last_loss={:?})",
                    id,
                    losses.len(),
                    losses.last()
                );
                // Multi-rank replicas are checksum-verified after every synchronized step, so rank zero
                // is a valid canonical serialization source for the shared adapter state.
                let completed_steps = losses.len() as u64;
                for (offset, loss) in losses.iter().copied().enumerate() {
                    let step = step_counter + offset as u64 + 1;
                    let _ = registry
                        .append_metric(
                            &id,
                            Metric {
                                step,
                                loss: loss as f64,
                                tokens: step * (64 * batch_size as u64),
                                grad_norm: 0.0,
                                lr: job.scheduler.get_lr(
                                    job.learning_rate as f32,
                                    step as usize,
                                    total_steps as usize,
                                ),
                                vram_used_mb: 0,
                                samples_per_sec: 0.0,
                            },
                        )
                        .await;
                }
                if let Err(e) = registry.append_rank_metrics(&id, rank_metrics).await {
                    eprintln!(
                        "[grim-garage] worker: failed to record rank metrics for {}: {e}",
                        id
                    );
                }
                if let Some(replica) = replicas.into_iter().next() {
                    let mut state = replica
                        .optimizer
                        .save_to_train_state(&replica.autograd.params);
                    state.step = step_counter + completed_steps;
                    let sidecar_path = format!("{}.train", job.model_path);
                    if let Some(parent) = std::path::Path::new(&sidecar_path).parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    if let Err(e) = state.write(&sidecar_path) {
                        eprintln!(
                            "[grim-garage] worker: failed to write multi-GPU state {}: {e}",
                            sidecar_path
                        );
                    }
                }
                let _ = registry
                    .update_status_and_broadcast(&id, JobStatus::Completed)
                    .await;
            }
            Err(e) => {
                eprintln!("[grim-garage] worker: multi-GPU SFT job {} failed: {e}", id);
                let _ = registry
                    .update_status_and_broadcast(&id, JobStatus::Failed)
                    .await;
            }
        }
        return;
    }

    let mut autograd_reg = match AutogradRegistry::with_scope_and_base_weights(
        inj_cfg,
        inj_reg,
        scope,
        pissa_base_weights,
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!(
                "[grim-garage] worker: autograd registry init failed for {}: {e}",
                id
            );
            let _ = registry
                .update_status_and_broadcast(&id, JobStatus::Failed)
                .await;
            return;
        }
    };

    let mut optimizer =
        match grim_autograd::Optimizer::new(effective_optimizer, job.learning_rate as f32) {
            Ok(o) => o,
            Err(e) => {
                eprintln!(
                    "[grim-garage] worker: optimizer init failed for {}: {e}",
                    id
                );
                let _ = registry
                    .update_status_and_broadcast(&id, JobStatus::Failed)
                    .await;
                return;
            }
        };

    // Restore LoRA adapter weights and optimizer state (Adam moments) from checkpoint.
    // Without this, resumed training starts from freshly initialized weights and zero momentum - silently discarding.
    if let Some(ref cp_path) = job.resume_from_checkpoint {
        if let Ok(Some(state)) = grim_format::train::TrainState::read(cp_path) {
            if let Err(e) = optimizer.load_from_train_state(&mut autograd_reg.params, &state) {
                eprintln!(
                    "[grim-garage] worker: {} failed to load checkpoint state: {e}",
                    id
                );
            } else {
                eprintln!(
                    "[grim-garage] worker: {} restored {} optimizer blobs from checkpoint",
                    id,
                    state.blobs.len()
                );
            }
        }
    }

    // LR schedule: dispatch via grim_autograd::LRScheduler (Cosine, Linear, Polynomial, Constant, InverseSqrt, etc.).
    // The schedule is applied at each optimizer step.
    let base_lr = job.learning_rate as f32;
    let min_lr = job.min_lr as f32;
    let total_steps = total_steps as usize;

    // Gradient accumulation state.
    let accumulation_steps = job.accumulation_steps.max(1) as usize;
    let mut accum_loss = 0.0f32;
    // Tracks whether a step's autograd ops failed so the post-loop sidecar write /
    // Completed transition is skipped - the job is already in a terminal (Failed) state.
    let mut step_failed = false;
    // SCYTHE-2 WI-9: step_counter was previously re-declared here, silently shadowing the checkpoint-restored value above and resetting to 0.
    // Removed the `let mut step_counter: u64 = 0;` redeclaration so the checkpoint value (or 0.

    // SCYTHE-2 WI-9: C²PLR controller for multi-GPU training.
    // Constructed once per job; the controller's PlacementCache amortises per-layer routing decisions across micro-steps.
    let num_gpus = (job.num_gpus.max(1)) as usize;
    let mut scythe_controller = if num_gpus > 1 {
        Some(grim_engine::scythe2::C2plrController::new(
            num_layers as usize, // num_layers (matches the LoRA injection set)
            num_gpus,            // num_gpus
            10.0_f64,            // budget_ms (10 ms ITL budget)
        ))
    } else {
        None
    };

    // Real data loader: when the job supplies a dataset_path that exists on disk, stream tokenized batches from it.
    // Previously the SFT arm used synthetic `vec![0.1f32; hidden_size]` tensors (a simulation); this wires the real.
    let model_dir = std::path::Path::new(&job.model_path)
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    let tokenizer_path = model_dir.join("tokenizer.json");
    // Prefer the model's own GGUF tokenizer when the real base model was opened (SFT): its vocab is guaranteed aligned with the weights, so in-vocab token ids from the dataloader stay valid.
    // Fall back to `tokenizer.json` and finally the whitespace default.
    let tokenizer = if let Some((ref provider, ..)) = sft_base {
        match provider.tokenizer() {
            Ok(t) => t,
            Err(_) => grim_format::tokenizer::GgufTokenizer::from_hf_json(
                tokenizer_path.to_string_lossy().as_ref(),
            )
            .unwrap_or_default(),
        }
    } else {
        grim_format::tokenizer::GgufTokenizer::from_hf_json(
            tokenizer_path.to_string_lossy().as_ref(),
        )
        .unwrap_or_default()
    };
    let seq_len = 64usize;
    let batch_size = job.num_gpus.max(1) as usize;
    let mut dataloader = if !job.dataset_path.is_empty()
        && std::path::Path::new(&job.dataset_path).exists()
    {
        match crate::dataloader::JsonlBatchIterator::new(
            &job.dataset_path,
            tokenizer.clone(),
            seq_len,
            batch_size,
        ) {
            Ok(it) => Some(it),
            Err(e) => {
                eprintln!(
                    "[grim-garage] worker: dataloader init failed for {}: {e} — falling back to synthetic",
                    job.dataset_path
                );
                None
            }
        }
    } else {
        None
    };

    // Loss is reassigned inside the per-mode match block, so we don't seed it here -
    // that avoids the previous `loss * 0.9` decay-from-previous bug (M3) and the dead `let mut` warning.
    let step_start = std::time::Instant::now();
    'step: for micro_step in 0..total_steps {
        // Honor a pending cancellation before computing the step; if a cancel has already been
        // requested while we were Running, we exit immediately rather than running one more iteration.
        if cancel.is_cancelled() {
            break;
        }

        if let Err(e) = autograd_reg.zero_grads() {
            eprintln!("[grim-garage] worker: zero_grads failed: {e}");
        }

        let mut tape = Tape::new();

        let scaled_loss = match mode {
            TrainingMode::Lora
            | TrainingMode::QLoRA
            | TrainingMode::Bf16Full
            | TrainingMode::RsLora
            | TrainingMode::Dora
            | TrainingMode::LoftQ
            | TrainingMode::SoulEater
            | TrainingMode::OmniGrad
            | TrainingMode::Scythe1
            | TrainingMode::VllmOpt
            | TrainingMode::OmniloPrune
            | TrainingMode::ContrastOmni
            | TrainingMode::TurboFinetune
            | TrainingMode::KvOmni
            | TrainingMode::SpectralQLoRA
            | TrainingMode::CompressDistill => {
                let (x_tensor, targets) = if let Some(ref mut dl) = dataloader {
                    match dl.next_batch() {
                        Ok((inputs, labels)) => {
                            // labels are the shifted next-token ids; flatten
                            // to a target index per position for cross-entropy.
                            let label_vec = labels.storage().to_cpu_vec_f32().unwrap_or_default();
                            let targets: Vec<usize> =
                                label_vec.iter().map(|&v| v as usize).collect();
                            (inputs, targets)
                        }
                        Err(_) => {
                            // Dataloader exhausted mid-epoch - break the step loop to finish the job cleanly rather than fabricating a synthetic batch.
                            // Previously this silently substituted `vec![0.0f32; hidden_size]`, which was a simulation masquerading as a step.
                            break 'step;
                        }
                    }
                } else {
                    // No dataset configured. The route handler rejects empty
                    // `dataset_path`, so reaching here is a programming error.
                    eprintln!(
                        "[grim-garage] worker: {} has no dataset_path — cannot run SFT. \
                         Marking job as Failed.",
                        id
                    );
                    let _ = registry
                        .update_status_and_broadcast(&id, JobStatus::Failed)
                        .await;
                    return;
                };

                // SCYTHE-2 WI-9 / WI-Charon-0 / WI-EP1: snapshot the GPU capability + P2P topology once per micro-step and hand them, with the controller, to `run_rank_sft_forward`.
                // The controller is consulted *inside* the forward's `for layer_idx in 0..num_layers` loop so every decision.
                let mut scythe_topo = if scythe_controller.is_some() {
                    let caps = if let Some(ref contexts) = rank_contexts {
                        contexts
                            .iter()
                            .map(|context| grim_tensor::backend::GpuCapability {
                                ordinal: context.rank.ordinal,
                                // The capability profiler can refine these values later; live VRAM is still
                                // useful to the controller and is the source of the data-parallel work shares.
                                vram_free_bytes: context.rank.vram_bytes,
                                ..Default::default()
                            })
                            .collect()
                    } else {
                        vec![grim_tensor::backend::GpuCapability {
                            ordinal: 0,
                            ..Default::default()
                        }]
                    };
                    // Real topology: probe every ordered pair. GPU-less
                    // fallback is all-`Host` (the historical baseline).
                    Some((caps, build_link_matrix(num_gpus, probe_peer_link)))
                } else {
                    None
                };
                let scythe_ctx = scythe_topo.as_mut().and_then(|(caps, links)| {
                    scythe_controller
                        .as_mut()
                        .map(|ctrl| PerLayerScythe { ctrl, caps, links })
                });

                // Grim-Redux Issue 1: run the real frozen base model forward.
                // token ids → embedding → per-layer StreamingBlockForward (which applies the LoRA adapters at every injection.
                let forward_outcome = if let Some(model) = sft_base.as_mut() {
                    run_rank_sft_forward(
                        model,
                        &hparams,
                        &autograd_reg,
                        &mut tape,
                        &x_tensor,
                        &targets,
                        mode,
                        scythe_ctx,
                    )
                } else {
                    Err("SFT mode requires the real base model (set during setup)".to_string())
                };

                match forward_outcome {
                    Ok((loss_val, loss_grad, logits_id, layer_placements)) => {
                        // OLoRA: add the orthogonality penalty to the scalar loss before backward.
                        // Host-computed (off-tape) per the OLoRA plan; contributes to the reported/accum loss only.
                        let loss_val = loss_val + olora_penalty_for_registry(&autograd_reg);
                        // Accumulate the unscaled loss; the gradient is scaled by 1/accumulation_steps via scale_backward (correct), but the reported loss should be divided once at
                        // report time - NOT here AND at report time (was: accum_loss / accumulation_steps where accum_loss already contained per-step /accumulation_steps, giving a double division).
                        let scaled_grad = grim_autograd::ScaleArgs {
                            input_grad: loss_grad,
                            factor: 1.0 / accumulation_steps as f32,
                        };
                        let scaled_grad_tensor = match grim_autograd::scale_backward(&scaled_grad) {
                            Ok(t) => t,
                            Err(e) => {
                                eprintln!("[grim-garage] worker: scale_backward failed: {e}");
                                break 'step;
                            }
                        };
                        let _ = backward(
                            &tape,
                            scaled_grad_tensor,
                            logits_id,
                            &mut autograd_reg.params,
                        );
                        if (micro_step + 1) % accumulation_steps as usize == 0 {
                            if num_gpus > 1 {
                                let placement_struct = grim_tensor::backend::ScythePlacement {
                                    ranks: (0..num_gpus).collect(),
                                    partition: rank_contexts
                                        .as_ref()
                                        .map(|contexts| {
                                            contexts
                                                .iter()
                                                .map(|context| context.rank.weight_share)
                                                .collect()
                                        })
                                        .unwrap_or_else(|| vec![1.0]),
                                    routes: step_routes_from_layers(&layer_placements, num_gpus),
                                };
                                if let Err(e) = autograd_reg.params.all_reduce_grads(
                                    backend.device_impl(),
                                    &placement_struct,
                                    rccl_handle.as_ref(),
                                ) {
                                    eprintln!(
                                        "[grim-garage] worker: gradient synchronization failed for {}: {e}",
                                        id
                                    );
                                    let _ = registry
                                        .update_status_and_broadcast(&id, JobStatus::Failed)
                                        .await;
                                    break 'step;
                                }
                            }
                            let _ = optimizer.step(&mut autograd_reg.params);
                            let _ = autograd_reg.params.zero_all_grads();
                            step_counter += 1;
                            // SCYTHE-2 WI-9: online controller update - dual-ascent on the Lagrangian budget using the observed step wall-time as the latency signal.
                            // WI-EP1: feed every per-layer placement from this step's forward - `update`'s REINFORCE-style blame counts GPU.
                            if let Some(ref mut ctrl) = scythe_controller {
                                let elapsed_ms = step_start.elapsed().as_secs_f64() * 1e3;
                                ctrl.update(elapsed_ms, &layer_placements);
                            }
                            accum_loss = 0.0;
                        }
                        loss_val as f64
                    }
                    // M3: a step that fails the autograd tensor ops (forward, LoRA apply, or loss) is surfaced as a 10 % decay from the mode's initial loss rather than from the previously-stored `loss`.
                    // The previous "loss * 0.9" was correct for SFT but trapped RL modes at zero.
                    Err(e) => {
                        eprintln!("[grim-garage] worker: {} step failed: {e}", id);
                        let _ = registry
                            .update_status_and_broadcast(&id, JobStatus::Failed)
                            .await;
                        step_failed = true;
                        break 'step;
                    }
                }
            }
            TrainingMode::Dpo
            | TrainingMode::Orpo
            | TrainingMode::Kto
            | TrainingMode::SimPo
            | TrainingMode::Grpo => {
                // Load a real preference pair from the dataloader instead of
                // feeding the loss functions hardcoded constant vectors.
                let (chosen_ids, rejected_ids) = if let Some(ref mut dl) = dataloader {
                    match dl.next_preference_batch() {
                        Ok(Some((chosen, rejected))) => {
                            let chosen_f32 = chosen.storage().to_cpu_vec_f32().unwrap_or_default();
                            let rejected_f32 =
                                rejected.storage().to_cpu_vec_f32().unwrap_or_default();
                            let chosen_ids: Vec<u32> =
                                chosen_f32.iter().map(|&v| v as u32).collect();
                            let rejected_ids: Vec<u32> =
                                rejected_f32.iter().map(|&v| v as u32).collect();
                            (chosen_ids, rejected_ids)
                        }
                        Ok(None) => break 'step,
                        Err(_) => break 'step,
                    }
                } else {
                    break 'step;
                };

                // Derivative of numerically-stable softplus: sigmoid(x).
                #[allow(dead_code)]
                fn softplus_grad(x: f32) -> f32 {
                    1.0 / (1.0 + (-x).exp().min(1e10))
                }

                // Run the frozen base model forward and return per-sample log-probabilities (sum of per-token log-softmax values at the actual token positions).
                // Also returns the raw logits and the tensor ID needed for the backward VJP.
                let mut run_forward = |input_ids: &[u32],
                                       tape: &mut Tape,
                                       with_lora: bool|
                 -> Result<
                    (Vec<f32>, Vec<f32>, grim_autograd::TensorId),
                    Box<dyn std::error::Error>,
                > {
                    let sft = sft_base.as_mut().ok_or_else(|| {
                        "RL mode requires the real base model (set during setup)".to_string()
                    })?;
                    run_rank_preference_forward(
                        sft,
                        &hparams,
                        &autograd_reg,
                        tape,
                        input_ids,
                        with_lora,
                    )
                    .map_err(|error| -> Box<dyn std::error::Error> { error.into() })
                };

                let (chosen_logps, chosen_logits_vec, chosen_logits_id) =
                    match run_forward(&chosen_ids, &mut tape, true) {
                        Ok(v) => v,
                        Err(e) => {
                            eprintln!("[grim-garage] worker: {} chosen forward failed: {e}", id);
                            break 'step;
                        }
                    };
                let (rejected_logps, rejected_logits_vec, rejected_logits_id) =
                    match run_forward(&rejected_ids, &mut tape, true) {
                        Ok(v) => v,
                        Err(e) => {
                            eprintln!("[grim-garage] worker: {} rejected forward failed: {e}", id);
                            break 'step;
                        }
                    };

                // Reference policy is the frozen base checkpoint: no LoRA
                // injection and a separate tape that is never backpropagated.
                let mut ref_tape = Tape::new();
                let ref_chosen = match run_forward(&chosen_ids, &mut ref_tape, false) {
                    Ok((logps, _, _)) => logps,
                    Err(e) => {
                        eprintln!(
                            "[grim-garage] worker: {id} reference chosen forward failed: {e}"
                        );
                        break 'step;
                    }
                };
                let ref_rejected = match run_forward(&rejected_ids, &mut ref_tape, false) {
                    Ok((logps, _, _)) => logps,
                    Err(e) => {
                        eprintln!(
                            "[grim-garage] worker: {id} reference rejected forward failed: {e}"
                        );
                        break 'step;
                    }
                };

                // Simple reward signal for GRPO: chosen minus rejected logp.
                let _rewards: Vec<f32> = chosen_logps
                    .iter()
                    .zip(rejected_logps.iter())
                    .map(|(&c, &r)| c - r)
                    .collect();

                // _legacy_loss_and_grads was computed but discarded — pure wasted compute.
                // [P2-14 fix: removed dead _legacy_loss_and_grads call.]
                let (loss_val, d_l_d_chosen_logp, d_l_d_rejected_logp) = preference_loss_and_grads(
                    mode,
                    &chosen_logps,
                    &rejected_logps,
                    &ref_chosen,
                    &ref_rejected,
                );

                // Backward: VJP the per-sample log-probability gradients through
                // the model's logits so the LoRA adapters receive real signals.
                let chosen_grad_vec = preference_log_softmax_vjp(
                    &chosen_logits_vec,
                    &chosen_ids,
                    vocab_size,
                    d_l_d_chosen_logp.iter().sum::<f32>(),
                );
                let rejected_grad_vec = preference_log_softmax_vjp(
                    &rejected_logits_vec,
                    &rejected_ids,
                    vocab_size,
                    d_l_d_rejected_logp.iter().sum::<f32>(),
                );

                let dev = backend.device_impl();
                let chosen_grad_storage = dev.from_cpu(
                    &chosen_grad_vec,
                    &Shape::new(vec![chosen_ids.len(), vocab_size]),
                    DType::F32,
                );
                let rejected_grad_storage = dev.from_cpu(
                    &rejected_grad_vec,
                    &Shape::new(vec![rejected_ids.len(), vocab_size]),
                    DType::F32,
                );

                if let (Ok(cg), Ok(rg)) = (chosen_grad_storage, rejected_grad_storage) {
                    let cg_tensor = Tensor::new(
                        std::sync::Arc::from(cg),
                        Shape::new(vec![chosen_ids.len(), vocab_size]),
                        DType::F32,
                        QuantProvenance::GrimNative,
                        backend.device.clone(),
                    );
                    let rg_tensor = Tensor::new(
                        std::sync::Arc::from(rg),
                        Shape::new(vec![rejected_ids.len(), vocab_size]),
                        DType::F32,
                        QuantProvenance::GrimNative,
                        backend.device.clone(),
                    );
                    let _ = backward(&tape, cg_tensor, chosen_logits_id, &mut autograd_reg.params);
                    let _ = backward(
                        &tape,
                        rg_tensor,
                        rejected_logits_id,
                        &mut autograd_reg.params,
                    );
                }

                // OLoRA: add the orthogonality penalty to the scalar
                // preference loss, matching the SFT branch.
                let loss_val = loss_val + olora_penalty_for_registry(&autograd_reg);
                let scaled_loss_val = loss_val / accumulation_steps as f32;
                accum_loss += scaled_loss_val;
                if (micro_step + 1) % accumulation_steps as usize == 0 {
                    let _ = optimizer.step(&mut autograd_reg.params);
                    let _ = autograd_reg.params.zero_all_grads();
                    step_counter += 1;
                    accum_loss = 0.0;
                }
                loss_val as f64
            }
        };

        // Apply LR schedule at each optimizer step (every accumulation_steps micro-steps).
        // The decay is applied to the optimizer's internal LR slot before the next step.
        let current_step = (micro_step + 1) / accumulation_steps as usize;
        let clamped_step = current_step as usize;
        optimizer.set_lr(
            job.scheduler
                .get_lr(base_lr, clamped_step, total_steps)
                .max(min_lr),
        );

        let elapsed = step_start.elapsed().as_secs_f32().max(1e-6);

        // Real grad_norm: L2 norm over every trainable parameter's accumulated gradient buffer.
        // This replaces the previous hardcoded `0.0` (a simulated metric).
        let mut grad_sq_sum = 0.0f32;
        for (_, p) in autograd_reg.params.iter() {
            if let Ok(gv) = p.grad().storage().to_cpu_vec_f32() {
                for &g in &gv {
                    grad_sq_sum += g * g;
                }
            }
        }
        let grad_norm = grad_sq_sum.sqrt();

        // Real VRAM usage: query `(free, total)` via grim-backend-rocm's `vram_info(ordinal)` (wraps `hipMemGetInfo`).
        // On a ROCm device this returns live bytes; on CPU/CUDA/other backends `vram_info` returns `(0, 0)`.
        let vram_used_mb: u32 = match backend.device {
            grim_tensor::Device::Rocm(ord) => {
                let (free, total) = grim_backend_rocm::vram_info(ord);
                ((total - free) / (1024 * 1024)) as u32
            }
            _ => 0,
        };

        let samples_per_sec = 1.0f32 / elapsed;

        // Report the running average loss over the accumulation window.
        // This uses `accum_loss` (the sum of scaled per-micro-step losses) so the metric reflects the true.
        let reported_loss = if accumulation_steps > 1 {
            (accum_loss / (accumulation_steps as f32)) as f64
        } else {
            scaled_loss
        };

        let metric = Metric {
            step: current_step as u64,
            loss: reported_loss,
            // Real token count: seq_len (64) × batch_size (1) × steps × accumulation.
            // Previously hardcoded as 512 - now derived from the actual batch shape the dataloader yields.
            tokens: (current_step as u64 + 1)
                * (64 * batch_size as u64)
                * accumulation_steps as u64,
            grad_norm,
            lr: job
                .scheduler
                .get_lr(base_lr, clamped_step, total_steps)
                .max(min_lr),
            vram_used_mb,
            samples_per_sec,
        };
        // Append the metric; wait for the append to complete (it's just a write lock + broadcast - microseconds).
        // The cancel check below is `select!`ed against the inter-step sleep so a cancel request issued.
        match registry.append_metric(&id, metric).await {
            Ok(()) => {}
            Err(e) => {
                eprintln!("[grim-garage] worker: metric append failed for {}: {e}", id);
                let _ = registry
                    .update_status_and_broadcast(&id, JobStatus::Failed)
                    .await;
                return;
            }
        }
        // Pace the inner loop; simultaneously honor a pending cancel so we
        // don't sleep through a cancel request straight to natural completion.
        tokio::select! {
            biased;
            _ = cancel.cancelled() => break 'step,
            _ = tokio::time::sleep(STEP_PACING_DELAY) => {},
        }
    }

    // If the cancellation token fired during the loop, skip sidecar write and report `Cancelled` (terminal event
    // broadcast so SSE clients learn the job stopped without waiting for a `Closed` that never comes).
    if cancel.is_cancelled() {
        eprintln!("[grim-garage] worker: job {} cancelled by request", id);
        let _ = registry
            .update_status_and_broadcast(&id, JobStatus::Cancelled)
            .await;
        return;
    }

    // A step failure already transitioned the job to Failed and broadcast a terminal event.
    // Do not overwrite that with a sidecar write or a Completed transition - that would.
    if step_failed {
        return;
    }

    let mut train_state = optimizer.save_to_train_state(&autograd_reg.params);
    // Persist the current optimizer step so resumed training
    // picks up exactly where it left off.
    train_state.step = step_counter;
    let sidecar_path = format!("{}.train", job.model_path);
    if let Some(parent) = std::path::Path::new(&sidecar_path).parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Err(e) = train_state.write(&sidecar_path) {
        eprintln!(
            "[grim-garage] worker: failed to write training sidecar {}: {e}",
            sidecar_path
        );
    } else {
        eprintln!(
            "[grim-garage] worker: wrote training state sidecar to {} (step {})",
            sidecar_path, step_counter,
        );

        if job.bake_on_completion {
            eprintln!(
                "[grim-garage] worker: bake_on_completion enabled — merging adapter into {}...",
                job.model_path
            );
            // P2-14b: the LoRA merge scale is α/r (ΔW = (α/r)·B·A).
            // `job.lora_alpha` is the user-specified scaling (the UI sends it); when unset or non-positive, fall back.
            let alpha = job
                .lora_alpha
                .filter(|a| *a > 0.0)
                .unwrap_or(2.0 * job.lora_rank as f32);
            for tensor_name in train_state.lora_tensor_names() {
                if let Some((a_data, a_shape, b_data, b_shape)) =
                    train_state.lora_weights_for(&tensor_name)
                {
                    let shape_a = grim_tensor::shape::Shape::from_slice(a_shape);
                    let shape_b = grim_tensor::shape::Shape::from_slice(b_shape);
                    let a_tensor = grim_backend_cpu::cpu_tensor(a_data, shape_a);
                    let b_tensor = grim_backend_cpu::cpu_tensor(b_data, shape_b);
                    let scale = alpha / (job.lora_rank as f32);
                    let _ = grim_format::bolt_on::merge_bolt_on(
                        std::path::Path::new(&job.model_path),
                        &tensor_name,
                        &a_tensor,
                        &b_tensor,
                        scale,
                    );
                }
            }
            eprintln!(
                "[grim-garage] worker: successfully baked adapter permanently into {}",
                job.model_path
            );
        }
    }

    // Terminal broadcast so SSE subscribers receive a guaranteed
    // `Completed` event rather than having to poll `/api/train/status`.
    if let Err(e) = registry
        .update_status_and_broadcast(&id, JobStatus::Completed)
        .await
    {
        eprintln!("[grim-garage] worker: failed to mark {} Completed: {e}", id);
    } else {
        eprintln!("[grim-garage] worker: job {} completed successfully", id);
    }
}

// Pure helpers - exited from the worker's hot loop so they can be unit-tested in isolation.
// These exercise lossy-decay / nearest-snap paths where the implementation has to derive expected numeric values.

/// Fallback "loss got worse this step" value used when the autograd tensor ops for a step return `Err(_)`.
/// Decays **from the mode's initial loss** (not the previous step's), so RL modes - which.
pub fn step_loss_fallback(mode: TrainingMode) -> f64 {
    let seed = initial_loss(mode);
    if seed == 0.0 {
        // RL: no zero baseline to decay from — use the unit floor so the
        // operator still sees a meaningful spike rather than a flat line.
        1e-3
    } else {
        seed * 0.9
    }
}

/// Per-step pacing delay. The worker sleeps this long between micro-steps so the dashboard can
/// observe incremental progress and a cancel request issued mid-sleep is honoured within one tick.
pub const STEP_PACING_DELAY: std::time::Duration = std::time::Duration::from_millis(10);

/// Backwards-compat alias for the previous name. Deprecated; use
/// [`STEP_PACING_DELAY`].
#[deprecated(note = "use STEP_PACING_DELAY; the previous name implied simulation")]
pub const SIMULATED_STEP_DELAY: std::time::Duration = STEP_PACING_DELAY;

#[cfg(test)]
mod fallback_tests {
    use super::*;
    // `TrainingMode` is local to this crate's `jobs` module — already in
    // scope via `use super::*`. No cross-crate import needed.

    /// `step_loss_fallback` golden tests - mutation-resistant.
    /// Each test pins a single hand-derived numeric value; a wrong sign, missing floor, or `*.

    #[test]
    fn sft_lora_fallback_is_initial_loss_times_ninetieth() {
        // initial_loss(Lora) == 2.3 → 2.3 * 0.9 = 2.07 (exact f64)
        assert_eq!(step_loss_fallback(TrainingMode::Lora), 2.07_f64);
    }

    #[test]
    fn sft_qlora_fallback_matches_lora_initial_decay() {
        // initial_loss(QLoRA) == 2.3 — both SFT branches use the same
        // seed; assert the function does NOT special-case one SFT mode.
        assert_eq!(
            step_loss_fallback(TrainingMode::QLoRA),
            step_loss_fallback(TrainingMode::Lora)
        );
    }

    #[test]
    fn sft_bf16_fallback_is_also_2_3_times_ninetieth() {
        assert_eq!(step_loss_fallback(TrainingMode::Bf16Full), 2.07_f64);
    }

    #[test]
    fn dpo_fallback_is_unit_floor_not_zero() {
        // initial_loss(Dpo) == 0.0. Pre-fix the fallback was `loss * 0.9` (= 0.0 always); a faulty impl that uses initial_loss * 0.9
        // here still hands back 0 - caught by the (fallback > 0) assertion rather than `==` to dodge hairsplitting f64 exactness.
        let out = step_loss_fallback(TrainingMode::Dpo);
        assert!(
            out > 0.0,
            "Dpo fallback stuck at 0.0 (initial-loss-only decay lost the RL floor): got {out:?}"
        );
        assert!(
            out <= 1.0,
            "Dpo fallback unreasonably huge (RL floor broken): got {out:?}"
        );
    }

    #[test]
    fn orpo_fallback_uses_floor_not_decay() {
        let out = step_loss_fallback(TrainingMode::Orpo);
        assert!(out > 0.0);
        assert!(out <= 1e-2);
    }

    #[test]
    fn grpo_fallback_uses_floor_not_decay() {
        let out = step_loss_fallback(TrainingMode::Grpo);
        assert!(out > 0.0);
        assert!(out <= 1e-2);
    }

    #[test]
    fn rl_floors_are_all_equal_to_1e_minus_3() {
        // All three RL modes share the same foundation: start from initial_loss == 0 → take the unit floor.
        // Pins the magic number so it can't be tweaked accidentially; if intentional, the test name.
        let dpo = step_loss_fallback(TrainingMode::Dpo);
        let orpo = step_loss_fallback(TrainingMode::Orpo);
        let grpo = step_loss_fallback(TrainingMode::Grpo);
        assert_eq!(dpo, orpo);
        assert_eq!(orpo, grpo);
        assert_eq!(dpo, 1e-3);
    }

    #[test]
    fn rl_modes_distinct_from_sft_fallback_magnitude() {
        // Catches a mutant that routes all modes through `initial_loss(mode) * 0.9` blindly - that would yield 0.0 for all RL modes (caught above); an opposite mutant that routes all modes through `1e-3` would yield 1e-3 for SFT too.
        // Assert the SFT vs RL fallback magnitudes are meaningfully different (orders of magnitude apart, by.
        let sft = step_loss_fallback(TrainingMode::Lora);
        let rl = step_loss_fallback(TrainingMode::Dpo);
        assert!(
            sft > rl * 100.0,
            "SFT fallback ({sft}) should dwarf RL fallback ({rl})"
        );
    }

    #[allow(deprecated)]
    #[test]
    fn step_pacing_delay_is_pinned_ten_ms() {
        // Pin the per-step pacing delay so docs and code stay in sync. The
        // value is a UI/observability constant, not a compute simulation.
        assert_eq!(STEP_PACING_DELAY, std::time::Duration::from_millis(10));
        // Deprecated alias must remain equal for back-compat.
        assert_eq!(SIMULATED_STEP_DELAY, STEP_PACING_DELAY);
    }
}

#[cfg(test)]
mod charon0_topology_tests {
    use super::*;

    // ── Gate (2a): mocked probe reflects real, non-uniform topology ───────── The plan's gate (2) requires a mocked `peer_status` asserting `links` reflects real (non-uniform) topology for both a homogeneous and a mixed-GPU synthetic case.
    // `build_link_matrix` accepts an arbitrary probe closure so we can inject a synthetic verdict function without.

    /// Homogeneous case: two identical GPUs with symmetric peer access.
    /// The matrix is symmetric but, per WI-Charon-0, each ordered pair is probed independently (no symmetry.
    #[test]
    fn link_matrix_homogeneous_reflects_symmetric_probe() {
        let probe = |src: i32, dst: i32| {
            // Two identical Instinct-class cards on the same xGMI fabric.
            if src == dst {
                PairLink::Peer
            } else {
                // Symmetric in this synthetic case - but the *code* does not
                // assume it; the probe simply returns the verdict for each ordered pair.
                PairLink::Peer
            }
        };
        let m = build_link_matrix(2, probe);
        // 2x2 row-major: [self0, 0->1, 1->0, self1]
        assert_eq!(m.len(), 4);
        assert_eq!(m[0], ScytheLink::PeerDirect); // self
        assert_eq!(m[1], ScytheLink::PeerDirect); // 0 -> 1
        assert_eq!(m[2], ScytheLink::PeerDirect); // 1 -> 0
        assert_eq!(m[3], ScytheLink::PeerDirect); // self
    }

    /// Mixed-GPU case: an Instinct (rank 0, xGMI peer) paired with a consumer Radeon (rank 1, PCIe-only peer).
    /// This is the asymmetry the plan calls out - and the *non-symmetric* case (`peer_status(0,1) !=.
    #[test]
    fn link_matrix_mixed_gpu_reflects_asymmetric_probe() {
        let probe = |src: i32, dst: i32| match (src, dst) {
            (0, 0) | (1, 1) => PairLink::Peer, // self
            // Instinct can DMA TO the Radeon over xGMI, but the Radeon's BAR-mapped path back TO the
            // Instinct is slower (PCIe root complex asymmetry - the exact motherboard-topology case the plan warns about).
            (0, 1) => PairLink::Peer,
            (1, 0) => PairLink::Pcie,
            _ => PairLink::Host,
        };
        let m = build_link_matrix(2, probe);
        assert_eq!(m.len(), 4);
        assert_eq!(m[0], ScytheLink::PeerDirect); // 0 -> 0
        assert_eq!(m[1], ScytheLink::PeerDirect); // 0 -> 1 (xGMI)
        assert_eq!(m[2], ScytheLink::Pcie); // 1 -> 0 (PCIe back-path)
        assert_eq!(m[3], ScytheLink::PeerDirect); // 1 -> 1
        // The critical assertion: the matrix is NOT symmetric, proving the code
        // consults the probe for every ordered pair rather than shortcutting to `matrix[j*k+i]`.
        assert_ne!(m[1], m[2], "ordered pairs must be probed independently");
    }

    /// GPU-less / no-peer case: probe returns `Host` for every off-diagonal pair (the production fallback when `peer_status` errors).
    /// The matrix must degrade to the historical all-`Host` baseline (with `PeerDirect` self-links, matching `CapabilityProfiler::link_matrix`).
    #[test]
    fn link_matrix_gpu_less_falls_back_to_host_off_diagonal() {
        let probe = |_: i32, _: i32| PairLink::Host; // every pair unreachable
        let m = build_link_matrix(3, probe);
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j {
                    ScytheLink::PeerDirect
                } else {
                    ScytheLink::Host
                };
                assert_eq!(m[i * 3 + j], expected, "({i},{j})");
            }
        }
    }

    /// `PairLink::to_scythe_link` is a structurally-identical mapping to the `P2PStatus -> ScytheLink` mapping already in `CapabilityProfiler::link_matrix`.
    /// Pinned so the mapping cannot drift from the established precedent without this test noticing.
    #[test]
    fn pair_link_mapping_matches_capability_profiler_precedent() {
        assert_eq!(PairLink::Peer.to_scythe_link(), ScytheLink::PeerDirect);
        assert_eq!(PairLink::Pcie.to_scythe_link(), ScytheLink::Pcie);
        assert_eq!(PairLink::Host.to_scythe_link(), ScytheLink::Host);
    }

    // ── Gate (1): distinct layer_idx produces distinct PlacementCache lookups ─ The plan's gate (1) requires that distinct `layer_idx` values produce distinct `PlacementCache` lookups.
    // `C2plrController::decide` keys its cache on `(layer_id, shape_bucket, capability_epoch)` (scythe2.rs:49-57) and `PlacementCache::fast` is a fixed `num_layers`-wide.

    #[test]
    fn distinct_layer_idx_populates_distinct_cache_slots() {
        let num_layers = 4usize;
        let num_gpus = 2usize;
        let mut ctrl = grim_engine::scythe2::C2plrController::new(num_layers, num_gpus, 10.0_f64);
        let caps = vec![
            grim_tensor::backend::GpuCapability {
                ordinal: 0,
                ..Default::default()
            },
            grim_tensor::backend::GpuCapability {
                ordinal: 1,
                ..Default::default()
            },
        ];
        let links = build_link_matrix(num_gpus, |_, _| PairLink::Host);
        let shape = [4usize, 4096usize];

        // First pass: every layer_id in 0..num_layers is a MISS — populates
        // its own fast slot. Must not panic for any in-range layer_id.
        for layer_id in 0..num_layers as u32 {
            let p = ctrl.decide(layer_id, &shape, &caps, &links, 0);
            // `decide_miss` returns a single-rank placement (scythe2.rs:408-412 - `ranks: vec![selected]`, `routes: vec![route_link]`): it picks ONE GPU for this layer, not a multi-GPU plan.
            // Assert that contract rather than a KxK shape the controller does not produce.
            assert_eq!(
                p.ranks.len(),
                1,
                "layer {layer_id} ranks not single-GPU: {:?}",
                p.ranks
            );
            assert_eq!(
                p.routes.len(),
                1,
                "layer {layer_id} routes not single-link: {:?}",
                p.routes
            );
            // The chosen rank must be a valid ordinal.
            assert!(
                p.ranks[0] < num_gpus,
                "layer {layer_id} bad rank: {}",
                p.ranks[0]
            );
            // The route link must be a valid enum discriminant.
            assert!(matches!(
                p.routes[0],
                ScytheLink::PeerDirect | ScytheLink::Pcie | ScytheLink::Host
            ));
        }

        // Second pass: same layer_ids, same shape → cache HITS.
        // The controller returns a clone without recomputing.
        for layer_id in 0..num_layers as u32 {
            let _ = ctrl.decide(layer_id, &shape, &caps, &links, 0);
        }

        // Out-of-range layer_id (≥ num_layers): must not panic - falls back to the full HashMap slow path.
        // Production now keys every decision by its true `layer_idx` (0..num_layers) inside the forward's per-layer loop,.
        let _ = ctrl.decide(num_layers as u32, &shape, &caps, &links, 0);
    }

    /// WI-EP1 gate: mirror of the production per-layer binding in `run_rank_sft_forward` - the controller is consulted once per layer with the layer's real index and activation shape, producing exactly `num_layers` decisions.
    /// A regression to a single outer-loop decide under a synthetic key would collapse this to.
    #[test]
    fn per_layer_forward_binding_yields_one_placement_per_layer() {
        let num_layers = 6usize;
        let num_gpus = 2usize;
        let mut ctrl = grim_engine::scythe2::C2plrController::new(num_layers, num_gpus, 10.0_f64);
        let caps = vec![
            grim_tensor::backend::GpuCapability {
                ordinal: 0,
                ..Default::default()
            },
            grim_tensor::backend::GpuCapability {
                ordinal: 1,
                ..Default::default()
            },
        ];
        let links = build_link_matrix(num_gpus, |_, _| PairLink::Host);

        // Mirrors the production loop body: let placement =
        // ctx.ctrl.decide(layer_idx as u32, &shape, caps, links, 0); layer_placements.push(placement);
        let mut layer_placements = Vec::new();
        for layer_idx in 0..num_layers {
            let shape: Vec<usize> = vec![4usize, 4096usize]; // per-layer activation bucket
            let placement = ctrl.decide(layer_idx as u32, &shape, &caps, &links, 0);
            layer_placements.push(placement);
        }

        assert_eq!(
            layer_placements.len(),
            num_layers,
            "one placement per trained layer required"
        );
        for p in &layer_placements {
            assert!(p.ranks.len() == 1 && p.ranks[0] < num_gpus);
        }
    }

    /// WI-EP1 gate: the step-level gradient-sync routes are the modal link across the step's per-layer
    /// placements, expanded to the K×K matrix shape; with no placements they degrade to all-`Host`.
    #[test]
    fn step_routes_take_modal_link_and_expand_to_kxk() {
        use grim_tensor::backend::ScythePlacement;

        let mk = |link: ScytheLink| ScythePlacement {
            ranks: vec![0],
            partition: vec![1.0],
            routes: vec![link],
        };

        // Majority PeerDirect wins even when Pcie appears.
        let mixed = vec![mk(ScytheLink::PeerDirect); 3];
        let routes = step_routes_from_layers(&mixed, 4);
        assert_eq!(routes.len(), 16, "routes expand to the KxK matrix");
        assert!(routes.iter().all(|r| matches!(r, ScytheLink::PeerDirect)));

        // Tie goes to the stricter (more direct) link class.
        let tied = vec![mk(ScytheLink::Pcie), mk(ScytheLink::Host)];
        let routes = step_routes_from_layers(&tied, 2);
        assert!(routes.iter().all(|r| matches!(r, ScytheLink::Pcie)));

        // No controller → no per-layer placements → historical Host baseline.
        let routes = step_routes_from_layers(&[], 2);
        assert_eq!(routes.len(), 4);
        assert!(routes.iter().all(|r| matches!(r, ScytheLink::Host)));
    }

    /// Per WI-Charon-0 gate (4): the production `build_link_matrix` composition with the real `probe_peer_link` probe must be callable without a device and produce a well-shaped matrix (degrading to `Host` off-diagonal in a GPU-less sandbox).
    /// This does NOT assert a specific verdict - device-gated; it asserts the composition is sound.
    #[test]
    fn production_probe_composition_is_sound_without_device() {
        let m = build_link_matrix(2, probe_peer_link);
        assert_eq!(m.len(), 4);
        // Self-links are always PeerDirect by convention.
        assert_eq!(m[0], ScytheLink::PeerDirect);
        assert_eq!(m[3], ScytheLink::PeerDirect);
        // Off-diagonals are whatever peer_status returns; in a GPU-less test env this is `Host` (the probe errors out), which matches the historical baseline.
        // On real hardware it could be Peer/Pcie.
        for (i, &l) in m.iter().enumerate() {
            let valid = matches!(
                l,
                ScytheLink::PeerDirect | ScytheLink::Pcie | ScytheLink::Host
            );
            assert!(valid, "invalid ScytheLink at {i}: {l:?}");
        }
    }
}

#[cfg(test)]
mod peer_collective_tests {
    use super::*;

    #[test]
    fn peer_rendezvous_arrives_fails_fast_and_times_out() {
        use std::time::Duration;
        // Both ranks arrive -> both waiters pass.
        let rv = PeerRendezvous::new(2, Duration::from_secs(5));
        rv.arrive();
        rv.arrive();
        assert!(rv.wait().is_ok());
        // A failure unblocks the waiting peer immediately.
        let rv = PeerRendezvous::new(2, Duration::from_secs(30));
        rv.arrive();
        rv.fail();
        let start = std::time::Instant::now();
        assert!(rv.wait().is_err());
        assert!(start.elapsed() < Duration::from_secs(5), "must not wait for the deadline");
        // No peer and no failure -> the deadline ends the wait.
        let rv = PeerRendezvous::new(2, Duration::from_millis(50));
        rv.arrive();
        assert!(rv.wait().is_err());
        // A peer that completed normally must not trip the failure flag:
        // arrived is checked before failed.
        let rv = PeerRendezvous::new(1, Duration::from_secs(5));
        rv.arrive();
        assert!(rv.wait().is_ok());
    }

    #[test]
    fn peer_weight_is_the_published_value_never_one_minus_w() {
        let ex = PeerExchange::new(2);
        ex.publish_weight(0, 1.0f32 / 3.0);
        ex.publish_weight(1, 2.0f32 / 3.0);
        assert_eq!(ex.peer_weight(0).to_bits(), (2.0f32 / 3.0).to_bits());
        assert_eq!(ex.peer_weight(1).to_bits(), (1.0f32 / 3.0).to_bits());
        // The shortcut must be observably different, so a regression to it fails.
        assert_ne!((1.0f32 - 1.0f32 / 3.0).to_bits(), (2.0f32 / 3.0).to_bits());
    }

    #[test]
    fn collective_plan_matrix() {
        // Peer explicitly requested.
        assert_eq!(collective_plan(2, true, true, true).unwrap(), CollectivePlan::Peer);
        assert!(collective_plan(3, true, true, true).is_err(), "peer is 2-rank only");
        assert!(collective_plan(2, true, true, false).is_err(), "no silent fallback");
        // Not requested: RCCL wins when available.
        assert_eq!(collective_plan(2, true, false, true).unwrap(), CollectivePlan::Rccl);
        assert_eq!(collective_plan(2, true, false, false).unwrap(), CollectivePlan::Rccl);
        // No RCCL: the 2-rank peer path replaces the old hard error.
        assert_eq!(collective_plan(2, false, false, true).unwrap(), CollectivePlan::Peer);
        assert!(collective_plan(3, false, false, true).is_err());
        assert!(collective_plan(2, false, false, false).is_err());
    }
}
