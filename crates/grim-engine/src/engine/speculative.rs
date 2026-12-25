//! Speculative decoding model registration and telemetry.

use crate::*;

impl Engine {
    /// Runtime speculative decoding telemetry for a specific model, or the first loaded model if `model_id` is None.
    /// Returns `None` if no model is loaded.
    pub fn speculative_telemetry(
        &self,
        model_id: Option<&str>,
    ) -> Option<grim_speculative::SpeculativeTelemetry> {
        let model = match model_id {
            Some(id) => self.models.get(id)?,
            None => self.models.values().next()?,
        };
        Some(model.model.telemetry())
    }

    /// Total count of speculative draft tokens accepted since engine startup.
    pub fn accepted_tokens_total(&self) -> u64 {
        self.accepted_tokens_total
    }

    /// WI-E2: speculative-decoding acceptance rate — accepted / generated.
    /// Returns None when no tokens have been generated yet.
    pub fn acceptance_rate(&self) -> Option<f64> {
        if self.total_tokens_generated == 0 {
            return None;
        }
        Some(self.accepted_tokens_total as f64 / self.total_tokens_generated as f64)
    }

    pub(crate) fn register_speculative(
        &mut self,
        id: &str,
        model: Box<dyn CausalLm>,
        draft: Option<Arc<dyn DraftBackbone>>,
        markov: Option<Arc<dyn MarkovHead>>,
        confidence: Option<Arc<dyn ConfidenceHead>>,
        settings: &EngineSettings,
    ) {
        // T3.4b: the caller passes the settings bundle resolved once at
        // startup; registration never re-reads the process environment.
        let is_weight_streaming_active = settings.weight_streaming;
        let available_vram = settings.available_vram;

        let dev = model.device().clone();
        // WI-INF2: one SCYTHE-2 controller per loaded model, sized by the model's real transformer depth
        // (the `Engine::new` value was a placeholder - no model is known at construction time).
        if let Some(num_layers) = model.num_layers_hint() {
            if let Some(ctrl) = self.scythe_ctrl.as_mut() {
                let num_gpus = ctrl.num_gpus();
                *ctrl = crate::scythe2::C2plrController::new(num_layers, num_gpus, ctrl.budget_ms);
            }
        }
        // Preserve the model's own modality hint (audio enc-dec, TTS, VC, vocoder, diffusion…) so serving-layer routing sees the truth.
        // Hardcoding TextInTextOut misreported every non-text model that registered through this path, including the audio models.
        let modality = model.config().modality();
        // R4 - capture the model's hyperparameters (when reportable) before `model` is moved into the
        // speculative wrapper, so the admission gate can re-certify each request's footprint against *current* free memory.
        let arch_hyperparams = model.arch_hyperparams();
        let mut wrapped = SpeculativeCausalLm::auto(
            model,
            draft,
            markov,
            confidence,
            is_weight_streaming_active,
            available_vram,
        );
        // Task 10.6: attach the GPU rejection-sampling verifier — the
        // wrapper falls back to the CPU loop for non-ROCm targets.
        wrapped.set_gpu_verifier(std::sync::Arc::new(RocmSpeculativeVerifier));
        // Lane E Task 9: opt-in device-resident greedy accept.
        install_greedy_verifier(&mut wrapped, &dev);
        let config: Box<dyn ModelConfig> = Box::new(grim_core::config::GenericModelConfig {
            name: id.to_string(),
            modality,
        });

        self.models.insert(
            id.to_string(),
            LoadedModel {
                model: Box::new(wrapped),
                config,
                device: dev,
                tp_config: self.tp_config(),
                arch_hyperparams,
                small_m_policy: None,
            },
        );
    }

    /// Register a native multi-token prediction model wrapped in `LlamaMtpAdapter`.
    /// Backward-compatible convenience for LlamaMtp-specific call sites.
    pub fn register_native_mtp_model(
        &mut self,
        id: &str,
        model: Arc<grim_models_transformer::LlamaMtp>,
    ) {
        let adapter = grim_speculative::LlamaMtpAdapter::new(model.clone());
        let mtp_arc: Arc<dyn grim_speculative::NativeMtp> = Arc::new(adapter);
        self.register_native_mtp_arc(
            id,
            Box::new(grim_speculative::LlamaMtpAdapter::new(model)),
            mtp_arc,
        );
    }

    /// M3: register any model implementing `NativeMtp` (generic path).
    pub fn register_native_mtp_arc(
        &mut self,
        id: &str,
        target: Box<dyn CausalLm>,
        mtp: Arc<dyn grim_speculative::NativeMtp>,
    ) {
        let dev = grim_core::Model::device(target.as_ref()).clone();
        let modality = grim_core::Model::config(target.as_ref()).modality();
        let arch_hyperparams = target.arch_hyperparams();
        let mut wrapped = SpeculativeCausalLm::with_native_mtp(target, mtp);
        // Task 10.6: GPU rejection-sampling verifier (CPU fallback for non-ROCm).
        wrapped.set_gpu_verifier(std::sync::Arc::new(RocmSpeculativeVerifier));
        // Lane E Task 9: opt-in device-resident greedy accept.
        install_greedy_verifier(&mut wrapped, &dev);
        let config: Box<dyn ModelConfig> = Box::new(grim_core::config::GenericModelConfig {
            name: id.to_string(),
            modality,
        });
        self.models.insert(
            id.to_string(),
            LoadedModel {
                model: Box::new(wrapped),
                config,
                device: dev,
                tp_config: self.tp_config(),
                arch_hyperparams,
                small_m_policy: None,
            },
        );
    }

    /// PROVISIONAL 2026-12-23: default-on by owner order; gate evidence pending.
    /// Detect an in-model native MTP provider (Qwen35 nextn, Qwen38FlashNext,
    /// Qwen4, Inkling2) and register the model through the speculative
    /// wrapper instead of the plain one. Kill-switch: `GRIM_MTP=off|0|false`
    /// keeps the plain registration. Returns true when the speculative
    /// wrapper was installed.
    ///
    /// Note: stop-token arming is a tokenizer concern; callers that have one
    /// should arm it on the wrapper after registration (the CLI path does).
    pub fn register_native_mtp_if_capable(
        &mut self,
        id: &str,
        model: Box<dyn CausalLm>,
    ) -> std::result::Result<(), Box<dyn CausalLm>> {
        let enabled = match std::env::var("GRIM_MTP") {
            Ok(v) => {
                let v = v.trim().to_ascii_lowercase();
                !(v == "off" || v == "0" || v == "false")
            }
            Err(_) => true,
        };
        if !enabled {
            return Err(model);
        }
        use grim_models_transformer::MtpDepthProvider;
        let any = model.as_any();
        let qwen35_mtp = any
            .downcast_ref::<grim_models_transformer::Qwen35>()
            .map(|q| q.has_mtp())
            .unwrap_or(false)
            && std::env::var("GRIM_SCORE_MTP_EVAL").as_deref() != Ok("1");
        let flash_depth = any
            .downcast_ref::<grim_models_transformer::Qwen38FlashNextMtp>()
            .map(|m| MtpDepthProvider::mtp_depth(m))
            .unwrap_or(0);
        let qwen4_depth = any
            .downcast_ref::<grim_models_transformer::qwen4_mtp::Qwen4MtpProvider>()
            .map(|m| MtpDepthProvider::mtp_depth(m))
            .unwrap_or(0);
        let inkling_depth = any
            .downcast_ref::<grim_models_transformer::Inkling2Loop>()
            .map(|m| MtpDepthProvider::mtp_depth(m))
            .unwrap_or(0);
        let which = if qwen35_mtp {
            Some("qwen35-nextn")
        } else if flash_depth > 0 {
            Some("qwen38-flash-next")
        } else if qwen4_depth > 0 {
            Some("qwen4-mtp")
        } else if inkling_depth > 0 {
            Some("inkling2-mtp")
        } else {
            None
        };
        let Some(which) = which else {
            return Err(model);
        };
        eprintln!("[grim-engine] native MTP: wrapping '{id}' via {which}");
        if qwen35_mtp {
            let arc: Arc<dyn CausalLm> = Arc::from(model);
            let adapter = Arc::new(grim_speculative::Qwen35MtpAdapter::new(arc.clone()));
            self.register_native_mtp_arc(
                id,
                Box::new(grim_speculative::Qwen35MtpAdapter::new(arc)),
                adapter,
            );
        } else if flash_depth > 0 {
            // Detection already confirmed the concrete type, so the downcast
            // cannot fail; hand the model back unchanged if it ever does.
            let arc_flash = Arc::new(
                *model
                    .into_any()
                    .downcast::<grim_models_transformer::Qwen38FlashNextMtp>()
                    .map_err(|any| {
                        *any.downcast::<Box<dyn CausalLm>>()
                            .expect("detected model type")
                    })?,
            );
            let adapter = Arc::new(grim_speculative::MtpProviderAdapter::new(arc_flash.clone()));
            self.register_native_mtp_arc(
                id,
                Box::new(grim_speculative::MtpProviderAdapter::new(arc_flash)),
                adapter,
            );
        } else if qwen4_depth > 0 {
            let arc_draft = Arc::new(
                *model
                    .into_any()
                    .downcast::<grim_models_transformer::qwen4_mtp::Qwen4MtpProvider>()
                    .map_err(|any| {
                        *any.downcast::<Box<dyn CausalLm>>()
                            .expect("detected model type")
                    })?,
            );
            let adapter = Arc::new(grim_speculative::MtpProviderAdapter::new(arc_draft.clone()));
            self.register_native_mtp_arc(
                id,
                Box::new(grim_speculative::MtpProviderAdapter::new(arc_draft)),
                adapter,
            );
        } else {
            let arc_model = Arc::new(
                *model
                    .into_any()
                    .downcast::<grim_models_transformer::Inkling2Loop>()
                    .map_err(|any| {
                        *any.downcast::<Box<dyn CausalLm>>()
                            .expect("detected model type")
                    })?,
            );
            let adapter =
                Arc::new(grim_speculative::MtpProviderAdapter::new(arc_model.clone()));
            self.register_native_mtp_arc(
                id,
                Box::new(grim_speculative::MtpProviderAdapter::new(arc_model)),
                adapter,
            );
        }
        Ok(())
    }

    /// Register a DFlash2 block-diffusion drafter coupled with a base model.
    pub fn register_dflash2_model(
        &mut self,
        id: &str,
        base_model: Box<dyn CausalLm>,
        adapter: Arc<grim_speculative::DFlash2Adapter>,
    ) {
        let dev = base_model.device().clone();
        let modality = base_model.config().modality();
        let hyper = base_model.arch_hyperparams();
        let (target_box, mtp_opt): (
            Box<dyn CausalLm>,
            Option<Arc<dyn grim_speculative::NativeMtp>>,
        ) = if base_model
            .as_any()
            .downcast_ref::<grim_models_transformer::Inkling2Loop>()
            .is_some()
        {
            let raw = Box::into_raw(base_model) as *mut grim_models_transformer::Inkling2Loop;
            let arc_ink = Arc::new(*unsafe { Box::from_raw(raw) });
            let mtp: Arc<dyn grim_speculative::NativeMtp> = Arc::new(
                grim_speculative::Inkling2MtpGraphAdapter::new(arc_ink.clone()),
            );
            (Box::new(grim_speculative::MtpProviderAdapter::new(arc_ink)), Some(mtp))
        } else if base_model
            .as_any()
            .downcast_ref::<grim_models_transformer::qwen4_mtp::Qwen4MtpProvider>()
            .is_some()
        {
            let raw = Box::into_raw(base_model)
                as *mut grim_models_transformer::qwen4_mtp::Qwen4MtpProvider;
            let arc_q4 = Arc::new(*unsafe { Box::from_raw(raw) });
            let mtp: Arc<dyn grim_speculative::NativeMtp> = Arc::new(
                grim_speculative::MtpProviderAdapter::new(arc_q4.clone()),
            );
            (Box::new(grim_speculative::MtpProviderAdapter::new(arc_q4)), Some(mtp))
        } else {
            (base_model, None)
        };
        let mut wrapped = grim_speculative::SpeculativeCausalLm::with_dflash2(
            target_box, adapter,
        );
        if let Some(mtp) = mtp_opt {
            wrapped.set_mtp_target(mtp);
        }
        let wrapped = Box::new(wrapped);
        self.models.insert(
            id.to_string(),
            LoadedModel {
                model: wrapped,
                config: Box::new(grim_core::config::GenericModelConfig {
                    name: id.to_string(),
                    modality,
                }),
                device: dev,
                tp_config: self.tp_config(),
                arch_hyperparams: hyper,
                small_m_policy: None,
            },
        );
    }

    /// Register an EAGLE3 speculative drafter model coupled with a base model.
    pub fn register_eagle3_model(
        &mut self,
        id: &str,
        base_model: Box<dyn CausalLm>,
        eagle3_model: Arc<grim_models_transformer::Eagle3>,
    ) {
        let drafter = Arc::new(grim_speculative::Eagle3Drafter::new(eagle3_model));
        // Registration reads the startup-resolved knobs, never the process
        // environment; clone the bundle to release the `self.config` borrow
        // before the `&mut self` call.
        let settings = self.config.settings.clone();
        self.register_speculative(id, base_model, Some(drafter), None, None, &settings);
    }

    /// Load base model and optional draft model / lookahead, registering them into the engine.
    pub fn load_and_register_speculative(
        &mut self,
        id: &str,
        base_path: &str,
        draft_path: Option<&str>,
        _lookahead: bool,
    ) -> Result<()> {
        let base_model = crate::model_loader::load_from_path(base_path)?;
        if let Some(d_path) = draft_path {
            let dev = base_model.device().clone();
            if let Ok(dflash2) = crate::model_loader::load_dflash2_from_path(d_path) {
                tracing::info!(
                    "Loaded DFlash2 drafter from {d_path} (layers={}, hidden={}, vocab={}, tensors={})",
                    dflash2.cfg.num_layers,
                    dflash2.cfg.hidden_size,
                    dflash2.cfg.vocab_size,
                    dflash2.verified_tensor_count
                );
                let arc_model: Arc<dyn CausalLm> = Arc::from(base_model);
                let drafter = if arc_model
                    .as_any()
                    .downcast_ref::<grim_models_transformer::Inkling2Loop>()
                    .is_some()
                {
                    let head = Arc::new(grim_speculative::Inkling2TargetHead::new(
                        arc_model.clone(),
                    ));
                    Arc::new(grim_speculative::DFlash2ModelDrafter::with_target_head(
                        (*dflash2).clone(),
                        head,
                    ))
                } else {
                    Arc::new(grim_speculative::DFlash2ModelDrafter::new((*dflash2).clone()))
                };
                let adapter = Arc::new(grim_speculative::DFlash2Adapter::eager(drafter));
                struct ArcCausalLm(Arc<dyn CausalLm>);
                impl grim_core::model::Model for ArcCausalLm {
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
                impl CausalLm for ArcCausalLm {
                    fn new_session(&self) -> Box<dyn grim_core::session::SessionT> {
                        self.0.new_session()
                    }
                    fn forward(
                        &self,
                        session: &mut dyn grim_core::session::SessionT,
                        input_ids: &grim_tensor::Tensor,
                        positions: &grim_tensor::Tensor,
                        adapters: &[grim_core::model::AdapterHandle],
                    ) -> Result<grim_tensor::Tensor> {
                        self.0.forward(session, input_ids, positions, adapters)
                    }
                }
                let target_box: Box<dyn CausalLm> = Box::new(ArcCausalLm(arc_model));
                self.register_dflash2_model(id, target_box, adapter);
                return Ok(());
            }
            if let Ok(eagle3) = crate::model_loader::load_eagle3_from_path(d_path, dev.clone()) {
                self.register_eagle3_model(id, base_model, eagle3);
            } else {
                // Generic draft file: the draft backbone is a TinyDraftBackbone
                // sized from the BASE model's hyperparameters (the draft file's
                // own weights are not 1:1 reusable as a backbone yet).
                let _ = crate::model_loader::load_from_path(d_path)?;
                let hyper = base_model.arch_hyperparams();
                let dims = hyper
                    .as_ref()
                    .map(|h| (h.vocab_size, h.hidden_size))
                    .unwrap_or((128256, 2048));
                let drafter = Arc::new(grim_speculative::TinyDraftBackbone::new(
                    dims.0, dims.1, 4, 42,
                ));
                let modality = base_model.config().modality();
                let wrapped = Self::build_dspark_model(base_model, drafter);
                self.models.insert(
                    id.to_string(),
                    LoadedModel {
                        model: wrapped,
                        config: Box::new(grim_core::config::GenericModelConfig {
                            name: id.to_string(),
                            modality,
                        }),
                        device: dev,
                        tp_config: self.tp_config(),
                        arch_hyperparams: hyper,
                        small_m_policy: None,
                    },
                );
            }
        } else {
            self.register_model(id, base_model);
        }
        Ok(())
    }
}

// ===== Task 10.6: GPU rejection-sampling verifier (ROCm) =====
//
// Implements `grim_speculative::SpeculativeVerifier` with the device-side
// `grim_speculative_rejection_sample` kernel: row slices are narrowed D2D,
// softmaxed on device, and only the tiny accepted_lens/accepted_tokens words
// cross back to host — no vocab-sized D2H copy in the verify path.

pub struct RocmSpeculativeVerifier;

/// Pure: the draft probability rows for a point-mass (deterministic) draft,
/// `q = one-hot(d)` per row. Host oracle for the device build below.
pub fn point_mass_q_rows(draft_tokens: &[u32], vocab_size: usize) -> Vec<f32> {
    let mut q = vec![0.0f32; draft_tokens.len() * vocab_size];
    for (i, &t) in draft_tokens.iter().enumerate() {
        if let Some(slot) = q.get_mut(i * vocab_size + t as usize) {
            *slot = 1.0;
        }
    }
    q
}

/// True when `draft_logits` is the point-mass placeholder (no real rows).
fn draft_is_point_mass(draft_logits: &grim_tensor::Tensor, vocab_size: usize) -> bool {
    vocab_size > 1 && draft_logits.shape().elem_count() <= 1
}

impl grim_speculative::speculative_wrapper::SpeculativeVerifier for RocmSpeculativeVerifier {
    fn verify(
        &self,
        target_logits: &grim_tensor::Tensor,
        draft_logits: &grim_tensor::Tensor,
        target_row_offset: usize,
        vocab_size: usize,
        draft_tokens: &[u32],
        uniform_rands: &[f32],
    ) -> Result<grim_speculative::speculative_wrapper::VerificationOutcome> {
        use grim_tensor::backend::{CoreTensorOps, ElementwiseOps, MemoryOps};
        use grim_tensor::{DType, Shape};

        let ordinal = match target_logits.device() {
            grim_tensor::Device::Rocm(o) => *o as usize,
            other => {
                return Err(grim_core::error::Error::Backend(format!(
                    "spec verify: non-ROCm target {other:?}"
                )));
            }
        };
        let dev = grim_backend_rocm::device::roc_device::RocmDevice::try_new(ordinal)?;
        let k = draft_tokens.len();
        if k == 0 {
            return Ok(Default::default());
        }

        // Kernel ABI: target_probs [K+1, vocab] (row K = bonus row), draft_probs
        // [K, vocab], draft_tokens int32 bytes, uniforms [K+1], accepted out
        // [K+1]/[1]. `target_row_offset` is the first target row corresponding
        // to a draft token (base row + 1), so the bonus row is offset + k.
        let t_rows = dev
            .narrow_rows(
                target_logits.storage().as_ref(),
                target_row_offset,
                k,
                vocab_size,
                &Shape::new(vec![k, vocab_size]),
            )?
            .0;
        let t_probs = dev
            .softmax(t_rows.as_ref(), &Shape::new(vec![k, vocab_size]))?
            .0;
        let mut t_buf = dev.alloc_storage(&Shape::new(vec![k + 1, vocab_size]), DType::F32)?;
        dev.write_rows(t_buf.as_mut(), 0, t_probs.as_ref(), k, vocab_size)?;
        // Row k must be a real target distribution: the kernel samples the
        // bonus token from it when every draft is accepted. Allocating the
        // buffer does not zero it.
        let bonus_row = dev
            .narrow_rows(
                target_logits.storage().as_ref(),
                target_row_offset + k,
                1,
                vocab_size,
                &Shape::new(vec![1, vocab_size]),
            )?
            .0;
        let bonus_probs = dev
            .softmax(bonus_row.as_ref(), &Shape::new(vec![1, vocab_size]))?
            .0;
        dev.write_rows(t_buf.as_mut(), k, bonus_probs.as_ref(), 1, vocab_size)?;

        // A point-mass draft carries no draft logits: q = one-hot(d), built on
        // device (zeroed buffer + one 1.0 per row) and used AS probabilities,
        // never softmaxed. With q one-hot the rejection kernel is exactly the
        // point-mass rule: accept iff the device draw lands on the draft token,
        // residual = p minus the draft column, bonus from row k.
        // GPU-unverified as of 2026-12-20; the ignored test
        // `spec_verifier_point_mass_matches_host_rule` is its parity gate.
        let d_probs = if draft_is_point_mass(draft_logits, vocab_size) {
            let q = dev.zeros(&Shape::new(vec![k, vocab_size]), DType::F32)?;
            let q_rocm = grim_backend_rocm::device::util::as_rocm(q.as_ref())?;
            let q_ref: &grim_backend_rocm::RocmStorage = q_rocm;
            for (i, &t) in draft_tokens.iter().enumerate() {
                dev.write_f32_scalar_at(q_ref, i * vocab_size + t as usize, 1.0)?;
            }
            q
        } else {
            let d_rows = dev
                .narrow_rows(
                    draft_logits.storage().as_ref(),
                    0,
                    k,
                    vocab_size,
                    &Shape::new(vec![k, vocab_size]),
                )?
                .0;
            dev.softmax(d_rows.as_ref(), &Shape::new(vec![k, vocab_size]))?
                .0
        };

        // draft_tokens as raw i32 bytes (kernel dereferences `const int*` —
        // f32 bit patterns would be garbage).
        let dt_bytes: Vec<u8> = draft_tokens
            .iter()
            .flat_map(|&t| (t as i32).to_le_bytes())
            .collect();
        let dt = grim_backend_rocm::MemoryOps::from_cpu_bytes(
            &dev,
            &dt_bytes,
            &Shape::new(vec![k]),
            DType::U8,
        )?;
        let ur = <grim_backend_rocm::device::roc_device::RocmDevice as CoreTensorOps>::from_cpu(
            &dev,
            uniform_rands,
            &Shape::new(vec![uniform_rands.len()]),
            DType::F32,
        )?;
        let tp_s = grim_backend_rocm::device::util::as_rocm(t_buf.as_ref())?;
        let dp_s = grim_backend_rocm::device::util::as_rocm(d_probs.as_ref())?;
        let dt_s = grim_backend_rocm::device::util::as_rocm(dt.as_ref())?;
        let ur_s = grim_backend_rocm::device::util::as_rocm(ur.as_ref())?;

        if !accept_legacy_enabled() {
            // Packed ABI (WS1): [accepted_len, id0, ...] per row, read back in
            // exactly one D2H. The launcher synchronizes the stream first.
            let words = grim_backend_rocm::device::device_serve::PackedAccept::row_stride(k);
            let packed_out = dev.alloc_storage(&Shape::new(vec![words]), DType::U32)?;
            let packed_s = grim_backend_rocm::device::util::as_rocm(packed_out.as_ref())?;
            let packed = dev.launch_speculative_rejection_sample_packed(
                tp_s, dp_s, dt_s, ur_s, packed_s, 1, k, vocab_size,
            )?;
            let row = packed.into_iter().next().ok_or_else(|| {
                grim_core::error::Error::Backend(
                    "spec verify: packed accept returned no rows".into(),
                )
            })?;
            return Ok(outcome_from_packed_accept(&row, k));
        }

        // Legacy two-read path (GRIM_SPEC_ACCEPT_LEGACY=1): kept so the packed
        // ABI can be A/B'd on GPU without a rebuild.
        let at = dev.alloc_storage(&Shape::new(vec![k + 1]), DType::F32)?;
        let al = dev.alloc_storage(&Shape::new(vec![1]), DType::F32)?;
        let at_s = grim_backend_rocm::device::util::as_rocm(at.as_ref())?;
        let al_s = grim_backend_rocm::device::util::as_rocm(al.as_ref())?;

        dev.launch_speculative_rejection_sample(
            tp_s, dp_s, dt_s, ur_s, at_s, al_s, 1, k, vocab_size,
        )?;
        dev.synchronize();

        // accepted_lens holds the kernel's count: all-accepted = K drafts +
        // bonus (K+1); rejected at j = j drafts + 1 residual (j+1). The
        // wrapper's contract counts DRAFT acceptances only, so subtract the
        // trailing sampled token. `at` contains the exact emitted ids,
        // including the residual/bonus token that used to be discarded.
        let lens = al.to_cpu_vec_f32()?;
        let accepted_len = lens
            .first()
            .map(|v| v.to_bits() as usize)
            .unwrap_or(0)
            .min(k + 1);
        let accepted_count = accepted_len.saturating_sub(1).min(k);
        let emitted_tokens = if accepted_len == 0 {
            Vec::new()
        } else {
            at.to_cpu_vec_f32()?
                .into_iter()
                .take(accepted_len)
                .map(|v| v.to_bits())
                .collect()
        };
        Ok(grim_speculative::speculative_wrapper::VerificationOutcome {
            accepted_count,
            emitted_tokens,
        })
    }

    /// Greedy repeat-penalized accept straight on the target logits (the
    /// wrapper's host path pays a full `[k+1, vocab]` D2H per step; this route
    /// reads back k+2 i32s). The kernel's penalise+argmax is bit-for-bit the
    /// host `greedy_accept_penalized` rule at fp32 (unique-id history dedup,
    /// `x<0 ? x*p : x/p`, ties -> lowest index, NaN never selected), so the
    /// accept decisions are identical and only the transport differs. On a
    /// full accept a second one-row launch picks the bonus row
    /// `row_offset + k` under its own history, matching the host's emitted
    /// stream shape exactly.
    fn verify_greedy_penalized(
        &self,
        target_logits: &grim_tensor::Tensor,
        target_row_offset: usize,
        vocab_size: usize,
        draft_tokens: &[u32],
        repeat_penalty: f32,
        row_histories: &[Vec<u32>],
    ) -> Result<grim_speculative::speculative_wrapper::VerificationOutcome> {
        let ordinal = match target_logits.device() {
            grim_tensor::Device::Rocm(o) => *o as usize,
            other => {
                return Err(grim_core::error::Error::Backend(format!(
                    "greedy accept: non-ROCm target {other:?}"
                )));
            }
        };
        // Shared singleton: try_new would stand up a fresh device handle per
        // step (measured ~50ms/step on the greedy route before this swap).
        let dev = grim_backend_rocm::RocmDevice::shared(ordinal);
        let k = draft_tokens.len();
        if k == 0 {
            return Ok(Default::default());
        }
        if row_histories.len() < k {
            return Err(grim_core::error::Error::Backend(format!(
                "greedy accept: {} histories for {k} rows",
                row_histories.len()
            )));
        }
        let logits_s = grim_backend_rocm::device::util::as_rocm(target_logits.storage().as_ref())?;
        let refs: Vec<&[u32]> = row_histories.iter().map(|h| h.as_slice()).collect();
        let (accepted, mut emitted) = grim_backend_rocm::device::spec_greedy::launch_spec_greedy_accept_penalized(
            &dev, logits_s, target_row_offset, vocab_size, draft_tokens, repeat_penalty,
            &refs[..k],
        )?;
        if accepted == k {
            // Full accept: the host path appends the bonus row's penalized
            // argmax (row `row_offset + k`, history including every draft).
            let bonus_hist = &refs[k.min(row_histories.len() - 1)..];
            let ( _, pick) = grim_backend_rocm::device::spec_greedy::launch_spec_greedy_accept_penalized(
                &dev, logits_s, target_row_offset + k, vocab_size, &[0u32], repeat_penalty,
                bonus_hist,
            )?;
            if let Some(p) = pick.first() {
                emitted.push(*p);
            }
        }
        Ok(grim_speculative::speculative_wrapper::VerificationOutcome {
            accepted_count: accepted,
            emitted_tokens: emitted,
        })
    }
}

/// Engine-side readout of one packed accept row (WS1 packed ABI).
///
/// The kernel's `accepted_len` counts the whole emitted stream: accepted
/// drafts plus the residual/bonus token. The wrapper's contract counts DRAFT
/// acceptances only, so the trailing token is subtracted here - the same
/// derivation the two-read path applied to `al`/`at`.
pub fn outcome_from_packed_accept(
    packed: &grim_backend_rocm::device::device_serve::PackedAccept,
    k: usize,
) -> grim_speculative::speculative_wrapper::VerificationOutcome {
    // The launcher already rejects an out-of-range accepted_len; the clamp
    // keeps the engine's own bound if a future caller hands it a raw row.
    let accepted_len = (packed.accepted_len as usize).min(k + 1);
    grim_speculative::speculative_wrapper::VerificationOutcome {
        accepted_count: accepted_len.saturating_sub(1).min(k),
        emitted_tokens: packed
            .emitted_ids
            .iter()
            .copied()
            .take(accepted_len)
            .collect(),
    }
}

/// `GRIM_SPEC_ACCEPT_LEGACY=1` keeps the old two-read accept path
/// (`al.to_cpu_vec_f32()` + `at.to_cpu_vec_f32()`). Default OFF: the packed
/// kernel returns count and ids in one D2H. No silent fallback - a packed
/// launcher error propagates.
fn accept_legacy_enabled() -> bool {
    accept_legacy_from(std::env::var("GRIM_SPEC_ACCEPT_LEGACY").ok().as_deref())
}

/// Pure form of the legacy-readback switch, testable without the environment.
fn accept_legacy_from(value: Option<&str>) -> bool {
    matches!(value, Some("1" | "true" | "on"))
}

// ===== Lane E Task 9: device-resident greedy accept (ROCm) =====
//
// Implements `hooks::greedy::GreedyVerifier` with `grim_spec_greedy_accept`:
// one workgroup per verify row does the argmax and prefix accept on device,
// and the host waits once (an event behind the async D2H of the result
// words). Installed only when `GRIM_SPEC_GREEDY_DEVICE` opts in AND the
// target is RDNA4; otherwise the wrapper's host greedy loop stays in charge.

pub struct RocmGreedyVerifier;

impl grim_speculative::hooks::greedy::GreedyVerifier for RocmGreedyVerifier {
    fn verify(
        &self,
        target_logits: &grim_tensor::Tensor,
        target_row_offset: usize,
        vocab: usize,
        draft: &[u32],
    ) -> Result<grim_speculative::speculative_wrapper::VerificationOutcome> {
        let ordinal = match target_logits.device() {
            grim_tensor::Device::Rocm(o) => *o as usize,
            other => {
                return Err(grim_core::error::Error::Backend(format!(
                    "greedy device verify: non-ROCm target {other:?}"
                )));
            }
        };
        let dev = grim_backend_rocm::device::roc_device::RocmDevice::shared(ordinal);
        let storage = grim_backend_rocm::device::util::as_rocm(target_logits.storage().as_ref())?;
        let (accepted_count, _emitted) =
            grim_backend_rocm::device::spec_greedy::launch_spec_greedy_accept(
                &dev,
                storage,
                target_row_offset,
                vocab,
                draft,
            )?;
        Ok(grim_speculative::speculative_wrapper::VerificationOutcome {
            accepted_count,
            // The host greedy branch emits no ids (the MTP caller derives the
            // emitted rows from accepted_count); keep that contract identical.
            emitted_tokens: Vec::new(),
        })
    }
}

/// Install the device greedy verifier when the opt-in flag is set and the
/// target device is RDNA4 (the kernel is wave32/gfx12). Default: not
/// installed, so behavior with flags unset is unchanged.
fn install_greedy_verifier(wrapped: &mut SpeculativeCausalLm, dev: &grim_tensor::Device) {
    if !grim_speculative::hooks::greedy::device_greedy_enabled() {
        return;
    }
    let rdna4 = match dev {
        grim_tensor::Device::Rocm(o) => {
            grim_backend_rocm::device::roc_device::RocmDevice::shared_if_alive(*o as usize)
                .map(|d| d.gpu_target_str().starts_with("gfx12"))
                .unwrap_or(false)
        }
        _ => false,
    };
    if rdna4 {
        wrapped.set_greedy_verifier(std::sync::Arc::new(RocmGreedyVerifier));
    }
}

#[cfg(test)]
mod packed_accept_tests {
    use super::*;
    use grim_backend_rocm::device::device_serve::PackedAccept;

    fn packed(accepted_len: u32, ids: &[u32]) -> PackedAccept {
        PackedAccept {
            accepted_len,
            emitted_ids: ids.to_vec(),
        }
    }

    /// k = 3 drafts: the kernel's accepted_len counts the emitted stream
    /// (accepted drafts + the residual/bonus token); the wrapper counts drafts.
    #[test]
    fn packed_accept_derives_the_draft_count_and_emitted_ids() {
        let out = outcome_from_packed_accept(&packed(4, &[5, 6, 7, 8]), 3);
        assert_eq!(out.accepted_count, 3);
        assert_eq!(out.emitted_tokens, vec![5, 6, 7, 8]);
        let out = outcome_from_packed_accept(&packed(1, &[9]), 3);
        assert_eq!(
            out.accepted_count, 0,
            "first draft rejected: no draft accepted"
        );
        assert_eq!(
            out.emitted_tokens,
            vec![9],
            "the correction token is emitted"
        );
        let out = outcome_from_packed_accept(&packed(0, &[]), 3);
        assert_eq!(out.accepted_count, 0);
        assert!(out.emitted_tokens.is_empty());
    }

    /// A row that over-reports is bounded by the window, never trusted: the
    /// launcher validates the readback, and the engine keeps its own bound.
    #[test]
    fn packed_accept_is_bounded_by_the_window() {
        let out = outcome_from_packed_accept(&packed(9, &[1, 2, 3, 4, 5]), 3);
        assert_eq!(out.accepted_count, 3);
        assert_eq!(out.emitted_tokens, vec![1, 2, 3, 4], "at most k + 1 ids");
    }

    /// The legacy two-read path is opt-in only; anything else uses the packed
    /// ABI (so an unset env can never silently bring the second D2H back).
    #[test]
    fn legacy_readback_is_default_off() {
        assert!(!accept_legacy_from(None));
        assert!(!accept_legacy_from(Some("0")));
        assert!(!accept_legacy_from(Some("false")));
        assert!(!accept_legacy_from(Some("off")));
        assert!(accept_legacy_from(Some("1")));
        assert!(accept_legacy_from(Some("true")));
        assert!(accept_legacy_from(Some("on")));
    }
}
