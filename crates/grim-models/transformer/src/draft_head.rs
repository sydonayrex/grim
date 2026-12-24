//! Shared restricted-vocabulary draft head logits projection (Cards C0, T2).
//!
//! Extracted from `qwen35.rs` so Qwen3.5 and Qwen4 MTP draft steps share one
//! restricted-vocab projection path backed by a preallocated per-(device,
//! stream, k, full_vocab) workspace (zero device allocations after first use).

use grim_nn::modules::Linear;
use grim_tensor::Tensor;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Read `GRIM_MTP_DRAFT_VOCAB` once per process (0 = disabled, full vocab).
#[inline]
pub fn draft_vocab_env() -> usize {
    static DRAFT_VOCAB: OnceLock<usize> = OnceLock::new();
    *DRAFT_VOCAB.get_or_init(|| {
        std::env::var("GRIM_MTP_DRAFT_VOCAB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0)
    })
}

/// Optional runtime tier override set by `grim-speculative::DraftVocabTiers`
/// when `GRIM_MTP_VOCAB_TIERS=1` (0 = unset). Explicit `GRIM_MTP_DRAFT_VOCAB`
/// env override always wins.
static TIER_VOCAB_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
pub fn set_tier_vocab_override(rows: usize) {
    TIER_VOCAB_OVERRIDE.store(rows, std::sync::atomic::Ordering::Relaxed);
}

/// Effective draft-vocab row count: explicit `GRIM_MTP_DRAFT_VOCAB` always
/// wins over any runtime tier override.
#[inline]
pub fn effective_draft_vocab_rows() -> usize {
    let explicit = draft_vocab_env();
    if explicit > 0 {
        return explicit;
    }
    TIER_VOCAB_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Key identifying an isolated draft-head buffer pair (never shared across
/// devices or streams).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WorkspaceKey {
    pub device_ordinal: usize,
    pub stream_id: usize,
    pub k: usize,
    pub full_vocab_rows: usize,
}

/// Generic allocation counter/cache so CPU unit tests prove zero reallocations
/// per draft step after the first.
#[derive(Debug, Default)]
pub struct DraftHeadAllocTracker<T> {
    slots: HashMap<WorkspaceKey, T>,
    allocations: u64,
}

impl<T> DraftHeadAllocTracker<T> {
    pub fn new() -> Self {
        Self {
            slots: HashMap::new(),
            allocations: 0,
        }
    }

    pub fn allocations(&self) -> u64 {
        self.allocations
    }

    /// Return the cached entry for `key`, allocating exactly once via `init` on miss.
    pub fn get_or_alloc<E, F>(&mut self, key: WorkspaceKey, init: F) -> Result<&T, E>
    where
        F: FnOnce() -> Result<T, E>,
    {
        if !self.slots.contains_key(&key) {
            let v = init()?;
            self.allocations += 1;
            self.slots.insert(key, v);
        }
        Ok(self.slots.get(&key).expect("just inserted"))
    }
}

struct DraftHeadBuffers {
    act_q81: grim_backend_rocm::RocmStorage,
    /// Sized for `full_vocab_rows` F32 logits so adaptive tiers (D1) reuse it without realloc.
    out_logits: Arc<grim_backend_rocm::RocmStorage>,
}

fn workspace() -> &'static Mutex<DraftHeadAllocTracker<DraftHeadBuffers>> {
    static WS: OnceLock<Mutex<DraftHeadAllocTracker<DraftHeadBuffers>>> = OnceLock::new();
    WS.get_or_init(|| Mutex::new(DraftHeadAllocTracker::new()))
}

/// Total device buffer pair allocations performed by the shared draft-head workspace.
pub fn workspace_allocations() -> u64 {
    workspace().lock().unwrap_or_else(|e| e.into_inner()).allocations()
}

/// Run the restricted-vocabulary draft LM head for `draft_vocab_n` rows when
/// the activation and output weight are both ROCm tensors on the same device
/// and the weight dtype is supported (`Q6K` or `IQ4XS`).
///
/// Emits a `FallbackReason::SpeculativeDraft` event (when `GRIM_FALLBACK_LOG=1`)
/// if the activation and weight are on different GPUs so T1 catches cross-GPU
/// fallback instead of failing silently.
///
/// Returns `Some(logits)` with shape `[1, draft_vocab_n]` on success, or
/// `None` when the caller should fall back to its full-vocab head path.
pub fn draft_head_logits(normed: &Tensor, output_head: &Linear) -> Option<Tensor> {
    draft_head_logits_n(normed, output_head, effective_draft_vocab_rows())
}

/// Like [`draft_head_logits`], with an explicit row count `draft_vocab_n`.
pub fn draft_head_logits_n(
    normed: &Tensor,
    output_head: &Linear,
    draft_vocab_n: usize,
) -> Option<Tensor> {
    if draft_vocab_n == 0 {
        return None;
    }
    let w_dims = output_head.weight.shape().dims();
    if w_dims.len() != 2 || draft_vocab_n >= w_dims[0] || w_dims[1] % 256 != 0 {
        return None;
    }
    let full_vocab_rows = w_dims[0];
    let k = w_dims[1];
    let (Ok(x_r), Ok(w_r)) = (
        grim_backend_rocm::as_rocm(normed.storage().as_ref()),
        grim_backend_rocm::as_rocm(output_head.weight.storage().as_ref()),
    ) else {
        return None;
    };
    let is_q6k = matches!(
        output_head.weight.dtype().storage,
        grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::Q6K)
    );
    let is_iq4xs = matches!(
        output_head.weight.dtype().storage,
        grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::IQ4XS)
    );
    if !(is_q6k || is_iq4xs) {
        return None;
    }
    if x_r.device_ordinal() != w_r.device_ordinal() {
        grim_core::emit_fallback(
            "grim-models-transformer/draft_head",
            grim_core::FallbackReason::SpeculativeDraft,
            format!(
                "restricted_draft_vocab=OFF(cross_device_head: act=rocm:{} weight=rocm:{})",
                x_r.device_ordinal(),
                w_r.device_ordinal()
            ),
        );
        return None;
    }
    let ord = w_r.device_ordinal();
    let dev = grim_backend_rocm::RocmDevice::shared(ord);
    let q8_bytes = (k / 32) * 36;
    let key = WorkspaceKey {
        device_ordinal: ord,
        stream_id: dev.active_stream() as usize,
        k,
        full_vocab_rows,
    };
    let mut guard = workspace().lock().unwrap_or_else(|e| e.into_inner());
    let bufs = guard
        .get_or_alloc(key, || {
            let act_q81 = grim_backend_rocm::RocmStorage::alloc_gpu(
                &grim_tensor::Shape::new(vec![q8_bytes]),
                grim_tensor::DType::U8,
                &dev.allocator_handle(),
                ord,
            )?;
            let out_logits = grim_backend_rocm::RocmStorage::alloc_gpu(
                &grim_tensor::Shape::new(vec![1, full_vocab_rows]),
                grim_tensor::DType::F32,
                &dev.allocator_handle(),
                ord,
            )?;
            Ok::<_, grim_tensor::Error>(DraftHeadBuffers {
                act_q81,
                out_logits: Arc::new(out_logits),
            })
        })
        .ok()?;
    let launched = dev.launch_quantize_q8_1(x_r, &bufs.act_q81, 1, k).is_ok()
        && if is_q6k {
            dev.launch_dot4_q6k_q81_gemv_sub_v4(
                &bufs.act_q81,
                w_r,
                bufs.out_logits.as_ref(),
                1,
                draft_vocab_n,
                k,
            )
            .is_ok()
        } else {
            dev.launch_dot4_iq4xs_q81_gemv_for_ab(
                &bufs.act_q81,
                w_r,
                bufs.out_logits.as_ref(),
                1,
                draft_vocab_n,
                k,
            )
            .is_ok()
        };
    if !launched {
        return None;
    }
    Some(Tensor::new(
        Arc::clone(&bufs.out_logits) as Arc<dyn grim_tensor::BackendStorage>,
        grim_tensor::Shape::new(vec![1, draft_vocab_n]),
        grim_tensor::DType::F32,
        normed.provenance().clone(),
        output_head.weight.device().clone(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_allocates_once_per_key_zero_after_first() {
        let mut tracker: DraftHeadAllocTracker<usize> = DraftHeadAllocTracker::new();
        let k0 = WorkspaceKey {
            device_ordinal: 0,
            stream_id: 0,
            k: 4096,
            full_vocab_rows: 151_936,
        };
        assert_eq!(tracker.allocations(), 0);
        assert_eq!(*tracker.get_or_alloc(k0, || Ok::<_, ()>(1)).unwrap(), 1);
        assert_eq!(tracker.allocations(), 1);
        // Repeated draft steps reuse the same buffer -> zero new allocations.
        for _ in 0..16 {
            assert_eq!(*tracker.get_or_alloc(k0, || Ok::<_, ()>(99)).unwrap(), 1);
        }
        assert_eq!(tracker.allocations(), 1);
        // Different device gets its own isolated buffer (never shared across GPUs).
        let k1 = WorkspaceKey {
            device_ordinal: 1,
            ..k0
        };
        assert_eq!(*tracker.get_or_alloc(k1, || Ok::<_, ()>(2)).unwrap(), 2);
        assert_eq!(tracker.allocations(), 2);
    }

    #[test]
    fn workspace_isolates_streams() {
        let mut tracker: DraftHeadAllocTracker<usize> = DraftHeadAllocTracker::new();
        let s0 = WorkspaceKey {
            device_ordinal: 0,
            stream_id: 0,
            k: 4096,
            full_vocab_rows: 248_000,
        };
        let s1 = WorkspaceKey {
            stream_id: 1,
            ..s0
        };
        tracker.get_or_alloc(s0, || Ok::<_, ()>(10)).unwrap();
        tracker.get_or_alloc(s1, || Ok::<_, ()>(20)).unwrap();
        assert_eq!(tracker.allocations(), 2);
    }
}
