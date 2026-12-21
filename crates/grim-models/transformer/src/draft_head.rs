//! Shared restricted-vocabulary draft head logits projection (Card C0).
//!
//! Extracted from `qwen35.rs` with zero behavior change so Qwen3.5 and Qwen4
//! MTP draft steps can share one restricted-vocab projection path.

use grim_nn::modules::Linear;
use grim_tensor::Tensor;

/// Read `GRIM_MTP_DRAFT_VOCAB` once per process (0 = disabled, full vocab).
#[inline]
pub fn draft_vocab_env() -> usize {
    static DRAFT_VOCAB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *DRAFT_VOCAB.get_or_init(|| {
        std::env::var("GRIM_MTP_DRAFT_VOCAB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0)
    })
}

/// Run the restricted-vocabulary draft LM head for `draft_vocab_n` rows when
/// the activation and output weight are both ROCm tensors on the same device
/// and the weight dtype is supported (`Q6K` or `IQ4XS`).
///
/// Returns `Some(logits)` with shape `[1, draft_vocab_n]` on success, or
/// `None` when the caller should fall back to its full-vocab head path.
pub fn draft_head_logits(normed: &Tensor, output_head: &Linear) -> Option<Tensor> {
    draft_head_logits_n(normed, output_head, draft_vocab_env())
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
    if !(is_q6k || is_iq4xs) || x_r.device_ordinal() != w_r.device_ordinal() {
        return None;
    }
    let ord = w_r.device_ordinal();
    let dev = grim_backend_rocm::RocmDevice::shared(ord);
    let q8_bytes = (k / 32) * 36;
    let (Ok(act_q81), Ok(out_r)) = (
        grim_backend_rocm::RocmStorage::alloc_gpu(
            &grim_tensor::Shape::new(vec![q8_bytes]),
            grim_tensor::DType::U8,
            &dev.allocator_handle(),
            ord,
        ),
        grim_backend_rocm::RocmStorage::alloc_gpu(
            &grim_tensor::Shape::new(vec![1, draft_vocab_n]),
            grim_tensor::DType::F32,
            &dev.allocator_handle(),
            ord,
        ),
    ) else {
        return None;
    };
    let launched = dev.launch_quantize_q8_1(x_r, &act_q81, 1, k).is_ok()
        && if is_q6k {
            dev.launch_dot4_q6k_q81_gemv_sub_v4(&act_q81, w_r, &out_r, 1, draft_vocab_n, k)
                .is_ok()
        } else {
            dev.launch_dot4_iq4xs_q81_gemv_for_ab(&act_q81, w_r, &out_r, 1, draft_vocab_n, k)
                .is_ok()
        };
    if !launched {
        return None;
    }
    Some(Tensor::new(
        std::sync::Arc::new(out_r),
        grim_tensor::Shape::new(vec![1, draft_vocab_n]),
        grim_tensor::DType::F32,
        normed.provenance().clone(),
        output_head.weight.device().clone(),
    ))
}
