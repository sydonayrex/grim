//! Lane E Task 9: device-resident greedy accept for MTP verify.
//!
//! One launch of `grim_spec_greedy_accept`: one workgroup per verify row does
//! the argmax (wave32 reduction, ties -> lowest index, NaN as -inf), the last
//! workgroup resolves the accepted prefix on device, and the host reads the
//! result words back with one async copy behind one event - a single host wait
//! for the whole step instead of a per-row round trip.

use std::cell::RefCell;
use std::ffi::c_void;

use grim_tensor::error::Error;
use grim_tensor::dtype::DType;
use grim_tensor::Shape;

use crate::device::util::DeviceGuard;
use crate::memory::pinned::RocmPinnedBuffer;
use crate::memory::storage::RocmStorage;
use crate::{
    arg, check_hip, dev_ptr, hipEventCreate, hipEventDestroy, hipEventRecord, hipEventSynchronize,
    hipMemcpyAsync, HipDim3, HipMemcpyKind, Result, RocmDevice,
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
        let too_small = slot
            .as_ref()
            .map(|s| s.capacity < words)
            .unwrap_or(true);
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
        return Err(Error::Backend(
            "spec_greedy: vocab must be non-zero".into(),
        ));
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
