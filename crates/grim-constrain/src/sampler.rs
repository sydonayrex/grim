//! WI-3a/3b: constrained sampler wrapping any `grim_core::sampler::Sampler`.
//! `ConstrainedSampler<S>` delegates to an inner sampler but masks logits before delegating, so the generated tokens.

use std::sync::{Arc, Mutex};

use grim_core::sampler::Sampler;
use grim_tensor::Tensor;
use grim_tensor::error::Result;

use crate::json_fsm::{JsonState, TokenMaskCache, apply_mask};
use crate::schema::{JsonSchemaCompilerError, JsonSchemaConstraint, compile_json_schema};

/// WI-3: the constraint mode a `ConstrainedSampler` is enforcing.
#[derive(Debug, Clone)]
pub enum Constraint {
    /// `response_format: {"type": "json_object"}` — syntactically valid JSON.
    JsonObject,
    /// `response_format: {"type": "json_schema", "json_schema": {...}}` —
    /// output conforming to a JSON Schema.
    JsonSchema(JsonSchemaConstraint),
}

impl Constraint {
    pub fn json_object() -> Self {
        Constraint::JsonObject
    }

    pub fn json_schema(
        schema: serde_json::Value,
    ) -> std::result::Result<Self, JsonSchemaCompilerError> {
        compile_json_schema(schema).map(Constraint::JsonSchema)
    }
}

/// WI-3a/3b: a `Sampler` that wraps an inner sampler and constrains its output to a grammar/schema.
/// The inner sampler is held as a trait object (`Arc<dyn Sampler>`) so this composes with.
pub struct ConstrainedSampler {
    inner: std::sync::Arc<dyn Sampler>,
    constraint: Constraint,
    /// JSON-mode FSM state (used for `JsonObject`; ignored for `JsonSchema`).
    /// The full pushdown automaton from `json_fsm`; was the shallow bracket-counter before implodsion.md WP0.
    fsm: Arc<Mutex<JsonState>>,
    /// Per-FSM-state token-validity cache (WI-3c). Keys on `JsonState`.
    cache: Arc<Mutex<TokenMaskCache>>,
    /// Accumulated output text, used by the JSON-schema validator.
    output: Arc<Mutex<String>>,
    /// Optional vocabulary. When present, `compute_mask` simulates each token through the FSM and masks
    /// invalid ones - this is the path that makes the constraint actually bite.
    vocab: Option<std::sync::Arc<[String]>>,
}

impl ConstrainedSampler {
    pub fn new(inner: std::sync::Arc<dyn Sampler>, constraint: Constraint) -> Self {
        Self {
            inner,
            constraint,
            fsm: Arc::new(Mutex::new(JsonState::default())),
            cache: Arc::new(Mutex::new(TokenMaskCache::new())),
            output: Arc::new(Mutex::new(String::new())),
            vocab: None,
        }
    }

    /// Attach a vocabulary so per-token FSM masking takes effect.
    /// The server sets this from the loaded tokenizer's token strings at sampler-construction time.
    pub fn with_vocab(mut self, vocab: std::sync::Arc<[String]>) -> Self {
        self.vocab = Some(vocab);
        self
    }

    pub fn inner(&self) -> &std::sync::Arc<dyn Sampler> {
        &self.inner
    }

    pub fn constraint(&self) -> &Constraint {
        &self.constraint
    }
}

impl Sampler for ConstrainedSampler {
    fn sample(&self, logits: &Tensor, history: &[u32]) -> Result<u32> {
        let vocab_size = logits.shape().dims().last().copied().unwrap_or(0);
        let mask = self.compute_mask(vocab_size)?;
        let mut v = logits.to_vec_f32()?;
        apply_mask(&mut v, &mask)?;
        // Rebuild a CPU tensor from the masked logits and delegate.
        // The inner sampler's sampling policy (temperature/top-p) still applies within the masked set.
        let masked = grim_backend_cpu::cpu_tensor(v, logits.shape().clone());
        let token_id = self.inner.sample(&masked, history)?;
        self.feed_sampled_token_id(token_id);
        Ok(token_id)
    }

    fn name(&self) -> &str {
        "constrained"
    }
}

impl ConstrainedSampler {
    /// Record a sampled token's text so the FSM/schema state advances.
    /// Call this after every `sample()` to keep the constraint state in sync with the emitted.
    pub fn feed_sampled_token(&self, token_text: &str) {
        if let Ok(mut out) = self.output.lock() {
            out.push_str(token_text);
        }
        if let Ok(mut fsm) = self.fsm.lock() {
            let _ = fsm.feed_token(token_text);
        }
    }

    /// Record a sampled token by its ID, decoding via the stored vocabulary.
    /// This is the convenience path for the server: after `sample()` returns a token ID, the.
    pub fn feed_sampled_token_id(&self, token_id: u32) {
        if let Some(vocab) = &self.vocab {
            if let Some(text) = vocab.get(token_id as usize) {
                self.feed_sampled_token(text);
            } else {
                tracing::warn!(
                    "ConstrainedSampler: token_id {} exceeds attached vocab size {}",
                    token_id,
                    vocab.len()
                );
            }
        } else {
            tracing::warn!(
                "ConstrainedSampler: feed_sampled_token_id called without attached vocab"
            );
        }
    }

    /// Compute the validity mask for the current FSM/schema state.
    /// With a vocabulary attached, this simulates each token through the FSM and masks the ones.
    ///
    /// T4.3 loud-failure contract: a missing vocabulary, a mask that does not cover the whole
    /// logits row, or a mask that admits no token are all hard errors - never a silent
    /// unconstrained (or partially constrained) fallback.
    fn compute_mask(&self, vocab_size: usize) -> Result<Vec<bool>> {
        let vocab = self.vocab.as_ref().ok_or_else(|| {
            grim_tensor::error::Error::Backend(
                "constrained sampler requires an attached vocabulary; none was provided".into(),
            )
        })?;
        let (mask, fsm_done) = match &self.constraint {
            Constraint::JsonObject => {
                let fsm = self.fsm.lock().unwrap_or_else(|e| e.into_inner());
                let done = fsm.is_done();
                let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
                (cache.mask_for(fsm.clone(), vocab).to_vec(), done)
            }
            Constraint::JsonSchema(comp) => {
                let fsm = self.fsm.lock().unwrap_or_else(|e| e.into_inner());
                let done = fsm.is_done();
                let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
                // 1. Fast O(1) state-cached PDA mask eliminates structurally invalid tokens
                let base_mask = cache.mask_for(fsm.clone(), vocab);
                let output = self.output.lock().unwrap_or_else(|e| e.into_inner());

                // 2. Query schema validity mask.
                let all_valid: Arc<[bool]> = vec![true; vocab_size].into();
                let schema_mask = if comp.inside_string_fast_path(&output) {
                    &all_valid
                } else {
                    &comp.mask_for(vocab, &output)
                };
                let mut mask = Vec::with_capacity(vocab_size);
                for (&struct_ok, &schema_ok) in base_mask.iter().zip(schema_mask.iter()) {
                    mask.push(struct_ok && schema_ok);
                }
                (mask, done)
            }
        };
        if mask.len() != vocab_size {
            return Err(grim_tensor::error::Error::Shape(format!(
                "constrained sampler mask length {} does not cover the {vocab_size}-wide logits row \
                 (vocabulary has {} tokens); refusing to pad unconstrained positions",
                mask.len(),
                vocab.len()
            )));
        }
        if !mask.iter().any(|&m| m) {
            if fsm_done {
                // The constrained document is complete: there is nothing left to
                // enforce, so release the mask (EOS/stop closes the stream). This
                // is a satisfied constraint, not an unsatisfiable one.
                return Ok(vec![true; vocab_size]);
            }
            return Err(grim_tensor::error::Error::Backend(
                "constrained sampler: the allowed token set is empty at this generation step; \
                 the constraint can no longer be satisfied"
                    .into(),
            ));
        }
        Ok(mask)
    }

    /// Return deterministic lookahead string if the current FSM/schema state only permits a single literal continuation.
    /// Consumed by the server's jump-forward-lite (F6): when the constrained mask admits the literal, the sampler.
    pub fn lookahead_literal(&self) -> Option<String> {
        // FSM-level singletons (JSON-object mode): forced colon, literal tails.
        {
            let fsm = self.fsm.lock().unwrap_or_else(|e| e.into_inner());
            match fsm.mode {
                crate::json_fsm::Mode::ExpectColon => return Some(": ".to_string()),
                crate::json_fsm::Mode::LitTrue(1) => return Some("rue".to_string()),
                crate::json_fsm::Mode::LitFalse(1) => return Some("alse".to_string()),
                crate::json_fsm::Mode::LitNull(1) => return Some("ull".to_string()),
                _ => {}
            }
        }
        // Schema-level singletons: forced key names, single-enum values.
        if let Constraint::JsonSchema(comp) = &self.constraint {
            if let Ok(out) = self.output.lock() {
                return comp.lookahead_jump_forward(&out);
            }
        }
        None
    }
}

/// WI-3a helper: build a `ConstrainedSampler` with JSON-object mode.
pub fn constrained_json_object(inner: std::sync::Arc<dyn Sampler>) -> ConstrainedSampler {
    ConstrainedSampler::new(inner, Constraint::JsonObject)
}

#[cfg(test)]
mod tests {
    use super::*;
    use grim_core::sampler::GreedySampler;

    #[test]
    fn test_constrained_sampler_name() {
        let inner = std::sync::Arc::new(GreedySampler::new(1.0)) as std::sync::Arc<dyn Sampler>;
        let s = constrained_json_object(inner);
        assert_eq!(s.name(), "constrained");
    }

    #[test]
    fn test_constraint_json_schema_rejects_unsupported() {
        let err = Constraint::json_schema(serde_json::json!({"format": "email"})).unwrap_err();
        assert!(err.to_string().contains("unsupported"), "got: {}", err);
    }

    #[test]
    fn test_feed_sampled_token_id_advances_fsm() {
        let inner = std::sync::Arc::new(GreedySampler::new(1.0)) as std::sync::Arc<dyn Sampler>;
        let vocab: std::sync::Arc<[String]> = std::sync::Arc::from(vec![
            "{".to_string(),
            "\"a\"".to_string(),
            ":".to_string(),
            "1".to_string(),
            ",".to_string(),
            "}".to_string(),
        ]);
        let cs = constrained_json_object(inner).with_vocab(vocab.clone());

        // Validate that the FSM starts at Root by checking the first mask
        // allows `{` but not `}`.
        let fsm = cs.fsm.lock().unwrap_or_else(|e| e.into_inner());
        let mask = fsm.valid_tokens(&vocab);
        assert!(mask[0], "token `{{` should be valid at root");
        assert!(!mask[5], "token `}}` should be invalid at root");
        drop(fsm);

        // Simulate sampling token 0 (`{`), feed it.
        cs.feed_sampled_token_id(0);
        // Now `}` (token 5) should be valid.
        let fsm = cs.fsm.lock().unwrap_or_else(|e| e.into_inner());
        let mask = fsm.valid_tokens(&vocab);
        assert!(mask[5], "token `}}` should be valid after `{{`");
        drop(fsm);
    }

    // --- T4.3: loud constraint failure ---------------------------------------

    fn greedy() -> std::sync::Arc<dyn Sampler> {
        std::sync::Arc::new(GreedySampler::new(1.0)) as std::sync::Arc<dyn Sampler>
    }

    fn six_logits() -> Tensor {
        grim_backend_cpu::cpu_tensor(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            grim_tensor::Shape::new(vec![1, 6]),
        )
    }

    /// T4.3: no attached vocabulary is a hard error - never an unconstrained mask.
    #[test]
    fn test_t43_sample_without_vocab_is_error() {
        let cs = constrained_json_object(greedy());
        let err = cs.sample(&six_logits(), &[]).unwrap_err();
        assert!(
            err.to_string().contains("vocabulary"),
            "error must name the missing vocabulary, got: {err}"
        );
    }

    /// T4.3: a mask that does not cover the full logits row must error, not be padded with `true`.
    #[test]
    fn test_t43_short_mask_is_error_not_padded() {
        let vocab: std::sync::Arc<[String]> = std::sync::Arc::from(vec![
            "{".to_string(),
            "}".to_string(),
            "\"k\"".to_string(),
            ":".to_string(),
            "1".to_string(),
            ",".to_string(),
        ]);
        let cs = constrained_json_object(greedy()).with_vocab(vocab);
        // 10 logits but only 6 vocab entries: today the mask is padded with `true`,
        // letting 4 unconstrained positions through.
        let logits = grim_backend_cpu::cpu_tensor(
            vec![1.0; 10],
            grim_tensor::Shape::new(vec![1, 10]),
        );
        let err = cs.sample(&logits, &[]).unwrap_err();
        assert!(
            err.to_string().contains("mask"),
            "error must name the mask/vocab mismatch, got: {err}"
        );
    }

    /// T4.3: when the constraint admits no token at all, sampling must fail loudly
    /// instead of falling through to an arbitrary token from the inner sampler.
    #[test]
    fn test_t43_empty_allowed_set_is_error() {
        // At the JSON root `}` can never start a value, so the allowed set is empty.
        let vocab: std::sync::Arc<[String]> =
            std::sync::Arc::from(vec!["}".to_string(), "]".to_string()]);
        let cs = constrained_json_object(greedy()).with_vocab(vocab);
        let logits = grim_backend_cpu::cpu_tensor(
            vec![1.0, 2.0],
            grim_tensor::Shape::new(vec![1, 2]),
        );
        let err = cs.sample(&logits, &[]).unwrap_err();
        assert!(
            err.to_string().contains("empty"),
            "error must say the allowed set is empty, got: {err}"
        );
    }

    /// T4.3: a *satisfied* constraint (FSM Done) is not an error - the document is
    /// complete, so the mask releases instead of failing (EOS/stop closes the stream).
    #[test]
    fn test_t43_completed_constraint_releases_instead_of_erroring() {
        let vocab: std::sync::Arc<[String]> =
            std::sync::Arc::from(vec!["{".to_string(), "}".to_string()]);
        let cs = constrained_json_object(greedy()).with_vocab(vocab);
        let logits = grim_backend_cpu::cpu_tensor(
            vec![1.0, 2.0],
            grim_tensor::Shape::new(vec![1, 2]),
        );
        // `{` opens the object (greedy picks index 1 `}`? no: `}` invalid at root).
        assert_eq!(cs.sample(&logits, &[]).unwrap(), 0);
        // `}` completes the document.
        assert_eq!(cs.sample(&logits, &[]).unwrap(), 1);
        // The FSM is Done: the allowed set is empty but that must not error.
        cs.sample(&logits, &[])
            .expect("a completed constraint must release, not fail");
    }
}
