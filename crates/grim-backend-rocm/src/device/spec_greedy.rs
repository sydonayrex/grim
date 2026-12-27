//! Lane E Task 9: device-resident greedy accept for MTP verify.
//!
//! One launch of `grim_spec_greedy_accept`: one workgroup per verify row does
//! the argmax (wave32 reduction, ties -> lowest index, NaN as -inf), the last
//! workgroup resolves the accepted prefix on device, and the host reads the
//! result words back with one async copy behind one event - a single host wait
//! for the whole step instead of a per-row round trip.

use std::cell::RefCell;
use std::ffi::c_void;

use grim_tensor::Shape;
use grim_tensor::dtype::DType;
use grim_tensor::error::Error;

use crate::device::util::DeviceGuard;
use crate::memory::pinned::RocmPinnedBuffer;
use crate::memory::storage::RocmStorage;
use crate::{
    HipDim3, HipMemcpyKind, Result, RocmDevice, arg, check_hip, dev_ptr, hipEventCreate,
    hipEventDestroy, hipEventRecord, hipEventSynchronize, hipMemcpyAsync,
};

/// Result words: `out[0]` accepted prefix len, `out[1]` workgroup completion
/// counter (0 between launches), `out[2 + i]` row argmax / emitted ids.
const HEADER_WORDS: usize = 2;

/// Per-thread scratch: device result words, their pinned host mirror, and the
/// completion event. Reused across steps; grown on demand.
struct SpecGreedyState {
    out: RocmStorage,
    pinned: RocmPinnedBuffer<i32>,
    event: *mut c_void,
    capacity: usize,
}

impl Drop for SpecGreedyState {
    fn drop(&mut self) {
        if !self.event.is_null() {
            // The stream is fully drained by the event wait before we get
            // here (the only launch path always waits), so destroying the
            // event cannot race an in-flight record.
            unsafe {
                let _ = hipEventDestroy(self.event);
            }
        }
    }
}

thread_local! {
    static STATE: RefCell<Option<SpecGreedyState>> = const { RefCell::new(None) };
}

fn with_state<T>(
    device: &RocmDevice,
    words: usize,
    f: impl FnOnce(&mut SpecGreedyState) -> Result<T>,
) -> Result<T> {
    STATE.with(|cell| {
        let mut slot = cell.borrow_mut();
        let too_small = slot.as_ref().map(|s| s.capacity < words).unwrap_or(true);
        if too_small {
            *slot = None;
            let capacity = words.max(16).next_power_of_two();
            let out = RocmStorage::alloc_gpu(
                &Shape::new(vec![capacity]),
                DType::U32,
                &device.allocator,
                device.ordinal,
            )?;
            // The completion counter must start at zero. The kernel leaves it
            // at zero after every launch, so this init happens once.
            out.write_host_f32(&vec![0.0f32; capacity])?;
            let pinned = RocmPinnedBuffer::<i32>::alloc_on(device.ordinal, capacity)?;
            let mut event: *mut c_void = std::ptr::null_mut();
            check_hip("spec_greedy hipEventCreate", unsafe {
                hipEventCreate(&mut event)
            })?;
            *slot = Some(SpecGreedyState {
                out,
                pinned,
                event,
                capacity,
            });
        }
        let state = slot.as_mut().expect("state just ensured");
        f(state)
    })
}

/// Device greedy accept of a verify window.
///
/// `logits` holds at least `(row_offset + draft.len()) * vocab` f32 elements;
/// row `row_offset + i` is compared against `draft[i]`. Returns
/// `(accepted prefix len, emitted ids)` where the emitted ids are the accepted
/// drafts plus the correcting argmax when a row rejects. Mirrors the host
/// `greedy_accept_penalized` at `repeat_penalty == 1.0`.
pub fn launch_spec_greedy_accept(
    device: &RocmDevice,
    logits: &RocmStorage,
    row_offset: usize,
    vocab: usize,
    draft: &[u32],
) -> Result<(usize, Vec<u32>)> {
    let k = draft.len();
    if k == 0 {
        return Ok((0, Vec::new()));
    }
    if vocab == 0 {
        return Err(Error::Backend("spec_greedy: vocab must be non-zero".into()));
    }
    // RDNA4-only: the reduction is written for a wave32 workgroup. Other
    // archs keep the host accept loop (the engine refuses to install this).
    if !device.gpu_target_str().starts_with("gfx12") {
        return Err(Error::Backend(format!(
            "spec_greedy: kernel is RDNA4-only (gpu target {})",
            device.gpu_target_str()
        )));
    }
    let base = logits.device_ptr_checked()?;
    let elems = logits.bytes() / std::mem::size_of::<f32>();
    let end = (row_offset + k)
        .checked_mul(vocab)
        .ok_or_else(|| Error::Backend("spec_greedy: row window overflows".into()))?;
    if end > elems {
        return Err(Error::Backend(format!(
            "spec_greedy: rows {}..{} of vocab {vocab} exceed logits [{elems}]",
            row_offset,
            row_offset + k
        )));
    }

    let words = k + HEADER_WORDS;
    with_state(device, words, |state| {
        let stream = device.active_stream();
        let _guard = DeviceGuard::set(device.ordinal as i32);

        // Draft ids: one tiny H2D ordered on the same stream as the kernel.
        let draft_words: Vec<f32> = draft.iter().map(|&t| f32::from_bits(t)).collect();
        let draft_dev = RocmStorage::alloc_gpu(
            &Shape::new(vec![k]),
            DType::U32,
            &device.allocator,
            device.ordinal,
        )?;
        draft_dev.write_host_f32_async(&draft_words, stream)?;

        let mut logits_ptr = base + (row_offset * vocab * std::mem::size_of::<f32>()) as u64;
        let mut draft_ptr = dev_ptr(&draft_dev)?;
        let mut out_ptr = dev_ptr(&state.out)?;
        let mut kk = k as i32;
        let mut vv = vocab as i32;
        let stream = device.launch_compute_kernel(
            "grim_spec_greedy_accept",
            HipDim3::new(k as u32, 1, 1),
            // One wave per row: wave32 on gfx12.
            HipDim3::new(32, 1, 1),
            &mut [
                arg(&mut logits_ptr),
                arg(&mut draft_ptr),
                arg(&mut out_ptr),
                arg(&mut kk),
                arg(&mut vv),
            ],
        )?;

        // ONE host wait: async D2H of the result words, then wait on the event
        // recorded behind it. Nothing else blocks.
        let bytes = words * std::mem::size_of::<i32>();
        check_hip("spec_greedy D2H", unsafe {
            hipMemcpyAsync(
                state.pinned.as_mut_ptr() as *mut c_void,
                out_ptr as *const c_void,
                bytes,
                HipMemcpyKind::DeviceToHost,
                stream,
            )
        })?;
        check_hip("spec_greedy event record", unsafe {
            hipEventRecord(state.event, stream)
        })?;
        check_hip("spec_greedy event sync", unsafe {
            hipEventSynchronize(state.event)
        })?;

        let host = &state.pinned.as_slice()[..words];
        let accepted = (host[0].max(0) as usize).min(k);
        let emitted_len = if accepted < k { accepted + 1 } else { accepted };
        let emitted: Vec<u32> = host[HEADER_WORDS..HEADER_WORDS + emitted_len]
            .iter()
            .map(|&w| w as u32)
            .collect();
        Ok((accepted, emitted))
    })
}

// ── rp > 1.0 penalised device accept + verify sampling transforms ─────────

/// Host mirror of the kernel's IEEE-monotone float -> u32 key (the same
/// mapping `grim_spec_f32_key` applies in HIP). -0.0 must be canonicalized to
/// +0.0 by the caller (the kernel loader does); this pure fn is pinned by the
/// CPU tests in tests/spec_sampling_transforms.rs so the kernel mapping and
/// the host float ordering can never drift apart silently.
pub fn spec_f32_sortable_key(f: f32) -> u32 {
    let u = f.to_bits();
    if u & 0x8000_0000 != 0 {
        !u
    } else {
        u | 0x8000_0000
    }
}

/// First-occurrence dedup, the host mirror of `apply_repeat_penalty`'s
/// HashSet: a token repeated in the history is penalised exactly once.
pub fn dedup_first_occurrence(history: &[u32]) -> Vec<u32> {
    let mut seen = std::collections::HashSet::with_capacity(history.len().min(1024));
    history
        .iter()
        .copied()
        .filter(|t| seen.insert(*t))
        .collect()
}

/// Per-row UNIQUE history ids in CSR layout (`offsets` has `rows + 1` entries).
fn build_history_csr(row_histories: &[&[u32]]) -> (Vec<u32>, Vec<i32>) {
    let mut ids = Vec::new();
    let mut offsets = Vec::with_capacity(row_histories.len() + 1);
    offsets.push(0i32);
    for h in row_histories {
        ids.extend(dedup_first_occurrence(h));
        offsets.push(ids.len() as i32);
    }
    (ids, offsets)
}

fn upload_u32_words(device: &RocmDevice, words: &[u32]) -> Result<RocmStorage> {
    let storage = RocmStorage::alloc_gpu(
        &Shape::new(vec![words.len().max(1)]),
        DType::U32,
        &device.allocator,
        device.ordinal,
    )?;
    let as_f32: Vec<f32> = words.iter().map(|&w| f32::from_bits(w)).collect();
    storage.write_host_f32(&as_f32)?;
    Ok(storage)
}

/// Sampling parameters for the device verify transform (the subset of
/// `grim_core::sampler::SamplingParams` the verify chain consumes, plus the
/// sampler-side repeat penalty).
#[derive(Clone, Copy, Debug)]
pub struct SpecVerifyTransformParams {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
}

/// Transform `rows` verify-window logits rows (row `row_offset + i` of
/// `logits`) into probability rows the existing device rejection samplers
/// (`RocmDevice::launch_speculative_rejection_sample[_packed]`) consume
/// unchanged. `row_histories[i]` is the row's history (session history +
/// base token + accepted drafts, whatever the caller's exact rule is); the
/// launcher dedups each row first-occurrence, mirroring the host penalty.
///
/// The transform kernel is arch-agnostic (fixed 256-thread block, shared-
/// memory tree reductions, no atomics); the RDNA4-only gate lives on the
/// greedy-accept kernels, which use a wave-size-aware shuffle reduction.
pub fn launch_spec_verify_transform(
    device: &RocmDevice,
    logits: &RocmStorage,
    row_offset: usize,
    rows: usize,
    vocab: usize,
    row_histories: &[&[u32]],
    params: &SpecVerifyTransformParams,
) -> Result<RocmStorage> {
    if rows == 0 || vocab == 0 {
        return Err(Error::Backend("spec_transform: empty rows/vocab".into()));
    }
    if row_histories.len() != rows {
        return Err(Error::Backend(format!(
            "spec_transform: {} row histories for {rows} rows",
            row_histories.len()
        )));
    }
    let elems = logits.bytes() / std::mem::size_of::<f32>();
    let end = (row_offset + rows)
        .checked_mul(vocab)
        .ok_or_else(|| Error::Backend("spec_transform: row window overflows".into()))?;
    if end > elems {
        return Err(Error::Backend(format!(
            "spec_transform: rows {}..{} of vocab {vocab} exceed logits [{elems}]",
            row_offset,
            row_offset + rows
        )));
    }

    let min_p = params.min_p.clamp(0.0, 1.0);
    let min_p_mode = if min_p > 0.0 { 1 } else { 0 };
    // rp <= 1.0 is the identity on the host; pass no history and penalty 1.
    let (ids, offsets) = if params.repeat_penalty > 1.0 {
        build_history_csr(row_histories)
    } else {
        (Vec::new(), vec![0i32; rows + 1])
    };
    let hist_dev = upload_u32_words(device, &ids)?;
    let offs_words: Vec<u32> = offsets.iter().map(|&o| o as u32).collect();
    let offs_dev = upload_u32_words(device, &offs_words)?;

    let n = rows * vocab;
    let probs = RocmStorage::alloc_gpu(
        &Shape::new(vec![n]),
        DType::F32,
        &device.allocator,
        device.ordinal,
    )?;
    let scratch = RocmStorage::alloc_gpu(
        &Shape::new(vec![n]),
        DType::F32,
        &device.allocator,
        device.ordinal,
    )?;
    let keep = RocmStorage::alloc_gpu(
        &Shape::new(vec![n]),
        DType::U32,
        &device.allocator,
        device.ordinal,
    )?;

    let _guard = DeviceGuard::set(device.ordinal as i32);
    let mut logits_ptr =
        logits.device_ptr_checked()? + (row_offset * vocab * std::mem::size_of::<f32>()) as u64;
    let mut probs_ptr = dev_ptr(&probs)?;
    let mut scratch_ptr = dev_ptr(&scratch)?;
    let mut keep_ptr = dev_ptr(&keep)?;
    let mut hist_ptr = dev_ptr(&hist_dev)?;
    let mut offs_ptr = dev_ptr(&offs_dev)?;
    let mut penalty = if params.repeat_penalty > 1.0 {
        params.repeat_penalty
    } else {
        1.0
    };
    let mut temperature = params.temperature;
    let mut top_k = params.top_k as i32;
    let mut top_p = params.top_p;
    let mut min_p_v = min_p;
    let mut mode = min_p_mode;
    let mut nrows = rows as i32;
    let mut vv = vocab as i32;
    let stream = device.launch_compute_kernel(
        "grim_spec_transform_probs",
        HipDim3::new(rows as u32, 1, 1),
        HipDim3::new(256, 1, 1),
        &mut [
            arg(&mut logits_ptr),
            arg(&mut probs_ptr),
            arg(&mut scratch_ptr),
            arg(&mut keep_ptr),
            arg(&mut hist_ptr),
            arg(&mut offs_ptr),
            arg(&mut penalty),
            arg(&mut temperature),
            arg(&mut top_k),
            arg(&mut top_p),
            arg(&mut min_p_v),
            arg(&mut mode),
            arg(&mut nrows),
            arg(&mut vv),
        ],
    )?;
    check_hip("spec_transform sync", unsafe {
        crate::hipStreamSynchronize(stream)
    })?;
    Ok(probs)
}

/// Device greedy accept with the sampler's repeat penalty (rp > 1.0): the
/// accepting/correcting argmax of every row runs over the penalty-biased
/// logits, matching the host `greedy_accept_penalized` BIT-FOR-BIT at fp32
/// (same `x < 0 ? x*p : x/p` rule on unique history ids, applied before the
/// strict-> argmax with lowest-index ties and NaN never selected).
/// `row_histories[i]` is row i's history per the caller's exact rule; the
/// launcher dedups first-occurrence like the host. RDNA4-only, same gating
/// as [`launch_spec_greedy_accept`].
pub fn launch_spec_greedy_accept_penalized(
    device: &RocmDevice,
    logits: &RocmStorage,
    row_offset: usize,
    vocab: usize,
    draft: &[u32],
    repeat_penalty: f32,
    row_histories: &[&[u32]],
) -> Result<(usize, Vec<u32>)> {
    let k = draft.len();
    if k == 0 {
        return Ok((0, Vec::new()));
    }
    if vocab == 0 {
        return Err(Error::Backend("spec_greedy: vocab must be non-zero".into()));
    }
    // Shared-memory bitmap: 8192 words of 32 bits cover vocab <= 262144.
    if vocab > 32 * 8192 {
        return Err(Error::Backend(format!(
            "spec_greedy_penalized: vocab {vocab} exceeds the bitmap limit 262144"
        )));
    }
    if row_histories.len() != k {
        return Err(Error::Backend(format!(
            "spec_greedy_penalized: {} row histories for {k} rows",
            row_histories.len()
        )));
    }
    if !device.gpu_target_str().starts_with("gfx12") {
        return Err(Error::Backend(format!(
            "spec_greedy_penalized: kernel is RDNA4-only (gpu target {})",
            device.gpu_target_str()
        )));
    }
    let base = logits.device_ptr_checked()?;
    let elems = logits.bytes() / std::mem::size_of::<f32>();
    let end = (row_offset + k)
        .checked_mul(vocab)
        .ok_or_else(|| Error::Backend("spec_greedy: row window overflows".into()))?;
    if end > elems {
        return Err(Error::Backend(format!(
            "spec_greedy: rows {}..{} of vocab {vocab} exceed logits [{elems}]",
            row_offset,
            row_offset + k
        )));
    }

    // rp <= 1.0 or empty histories: the penalty is the identity; an empty CSR
    // makes the kernel bit-identical to the unpenalised accept.
    let (ids, offsets) = if repeat_penalty > 1.0 {
        build_history_csr(row_histories)
    } else {
        (Vec::new(), vec![0i32; k + 1])
    };
    let hist_dev = upload_u32_words(device, &ids)?;
    let offs_words: Vec<u32> = offsets.iter().map(|&o| o as u32).collect();
    let offs_dev = upload_u32_words(device, &offs_words)?;

    let words = k + HEADER_WORDS;
    with_state(device, words, |state| {
        let stream = device.active_stream();
        let _guard = DeviceGuard::set(device.ordinal as i32);

        let draft_words: Vec<f32> = draft.iter().map(|&t| f32::from_bits(t)).collect();
        let draft_dev = RocmStorage::alloc_gpu(
            &Shape::new(vec![k]),
            DType::U32,
            &device.allocator,
            device.ordinal,
        )?;
        draft_dev.write_host_f32_async(&draft_words, stream)?;

        let mut logits_ptr = base + (row_offset * vocab * std::mem::size_of::<f32>()) as u64;
        let mut draft_ptr = dev_ptr(&draft_dev)?;
        let mut out_ptr = dev_ptr(&state.out)?;
        let mut hist_ptr = dev_ptr(&hist_dev)?;
        let mut offs_ptr = dev_ptr(&offs_dev)?;
        let mut pen = if repeat_penalty > 1.0 {
            repeat_penalty
        } else {
            1.0
        };
        let mut kk = k as i32;
        let mut vv = vocab as i32;
        let stream = device.launch_compute_kernel(
            "grim_spec_greedy_accept_penalized",
            HipDim3::new(k as u32, 1, 1),
            HipDim3::new(32, 1, 1),
            &mut [
                arg(&mut logits_ptr),
                arg(&mut draft_ptr),
                arg(&mut out_ptr),
                arg(&mut hist_ptr),
                arg(&mut offs_ptr),
                arg(&mut pen),
                arg(&mut kk),
                arg(&mut vv),
            ],
        )?;

        let bytes = words * std::mem::size_of::<i32>();
        check_hip("spec_greedy D2H", unsafe {
            hipMemcpyAsync(
                state.pinned.as_mut_ptr() as *mut std::ffi::c_void,
                out_ptr as *const std::ffi::c_void,
                bytes,
                HipMemcpyKind::DeviceToHost,
                stream,
            )
        })?;
        check_hip("spec_greedy event record", unsafe {
            hipEventRecord(state.event, stream)
        })?;
        check_hip("spec_greedy event sync", unsafe {
            hipEventSynchronize(state.event)
        })?;

        let host = &state.pinned.as_slice()[..words];
        let accepted = (host[0].max(0) as usize).min(k);
        let emitted_len = if accepted < k { accepted + 1 } else { accepted };
        let emitted: Vec<u32> = host[HEADER_WORDS..HEADER_WORDS + emitted_len]
            .iter()
            .map(|&w| w as u32)
            .collect();
        Ok((accepted, emitted))
    })
}

/// Argmax (ties -> lowest index) over device-resident probability rows,
/// the greedy / point-mass token read out of a transformed verify window.
/// Returns `rows` token ids.
pub fn launch_spec_probs_argmax(
    device: &RocmDevice,
    probs: &RocmStorage,
    rows: usize,
    vocab: usize,
) -> Result<Vec<u32>> {
    if rows == 0 || vocab == 0 {
        return Err(Error::Backend("spec_probs_argmax: empty rows/vocab".into()));
    }
    let elems = probs.bytes() / std::mem::size_of::<f32>();
    if rows * vocab > elems {
        return Err(Error::Backend(format!(
            "spec_probs_argmax: {rows}x{vocab} exceeds probs [{elems}]"
        )));
    }
    let out = RocmStorage::alloc_gpu(
        &Shape::new(vec![rows.max(1)]),
        DType::U32,
        &device.allocator,
        device.ordinal,
    )?;
    let _guard = DeviceGuard::set(device.ordinal as i32);
    let mut probs_ptr = probs.device_ptr_checked()?;
    let mut out_ptr = dev_ptr(&out)?;
    let mut nrows = rows as i32;
    let mut vv = vocab as i32;
    let stream = device.launch_compute_kernel(
        "grim_sample_logits_argmax",
        HipDim3::new(rows as u32, 1, 1),
        HipDim3::new(256, 1, 1),
        &mut [
            arg(&mut probs_ptr),
            arg(&mut out_ptr),
            arg(&mut nrows),
            arg(&mut vv),
        ],
    )?;
    check_hip("spec_probs_argmax sync", unsafe {
        crate::hipStreamSynchronize(stream)
    })?;
    let words = grim_tensor::BackendStorage::to_cpu_vec_u32(&out)?;
    Ok(words[..rows].to_vec())
}
