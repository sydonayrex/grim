//! Lane G: peer arena → storage bridge + D2D-primary peer hops.
//!
//! B2 cross-review fix 1: `merge_peer_partial_decode` consumes peer KV through
//! Lane P's `PeerKvArena` contract. The bridge lives on the BACKEND side (this
//! crate); `grim-kvtransport` is never modified. Design: a RocmStorage-like
//! NON-OWNING view (`alias: true` — Drop never frees) constructed from the
//! committed slot's `(device_ptr VA, ordinal, byte_size)`, following the
//! existing `RocmStorage::non_owning_alias` idiom. Views are built only from
//! COMMITTED slots: `PeerCopyPhase::CommitSlotState` must precede use, the
//! caller passes the receipt's `committed` flag and it is checked here (hard
//! error on `false`), and `slot_handle` is only consulted through
//! [`PeerKvViewSource`], whose contract returns `Some` only for committed
//! slots.
//!
//! `grim-kvtransport` is a dev-dependency of this crate, so the adapter from
//! `dyn PeerKvArena` to the local [`PeerKvViewSource`] seam is `#[cfg(test)]`.
//! Promoting it to a production adapter requires kvtransport to become a real
//! dependency (a Cargo change outside this lane) — until then the host tests
//! exercise the full path through the cfg(test) adapter, and the core view
//! construction is production code usable by any real backend implementing
//! the tiny [`PeerKvViewSource`] seam.

use std::ffi::c_void;
use std::sync::Arc;

use grim_tensor::error::{Error, Result};

use crate::memory::storage::RocmStorage;
use crate::{RocmCachingAllocator, Shape, dtype_f32};

/// What the bridge needs to know about one peer slot. Deliberately narrower
/// than `PeerBufferHandle` so real backends can implement it without
/// depending on grim-kvtransport.
pub struct PeerSlotView {
    /// Device ordinal the slot lives on (peer card).
    pub device_ordinal: i32,
    /// Slot capacity in bytes.
    pub byte_size: usize,
    /// Device VA of the slot, when the backend exposes one.
    pub device_ptr: Option<u64>,
    /// True only once `CommitSlotState` has been observed for the slot.
    pub committed: bool,
}

/// Minimal seam the bridge reads peer slots through. Implementors: a real HIP
/// peer arena backend, or (cfg(test)) the adapter over Lane P's
/// `PeerKvArena`.
pub trait PeerKvViewSource {
    /// Ordinal of the peer card this source fronts.
    fn ordinal(&self) -> i32;
    /// View of the slot backing `block_id`, `None` when no committed slot
    /// exists (per the kvtransport contract, `slot_handle` is only `Some` for
    /// committed slots).
    fn slot_view(&self, block_id: usize) -> Option<PeerSlotView>;
}

/// Bridge: build a non-owning `RocmStorage` view over a COMMITTED peer slot.
///
/// `receipt_committed` must be the `PeerCopyReceipt.committed` flag from the
/// copy that filled the slot; `false` is a hard error (the tier must never
/// attend over uncommitted bytes). `allocator` is only carried for struct
/// validity — the view is `alias: true`, so Drop NEVER frees the peer's
/// memory back through the local allocator.
pub fn peer_kv_storage_view<S: PeerKvViewSource>(
    src: &S,
    block_id: usize,
    receipt_committed: bool,
    allocator: &Arc<RocmCachingAllocator>,
) -> Result<RocmStorage> {
    if !receipt_committed {
        return Err(Error::Backend(format!(
            "peer_kv_storage_view: block {block_id} used before commit \
             (PeerCopyPhase::CommitSlotState must precede use)"
        )));
    }
    let slot = src.slot_view(block_id).ok_or_else(|| {
        Error::Backend(format!(
            "peer_kv_storage_view: no committed slot for block {block_id}"
        ))
    })?;
    if !slot.committed {
        return Err(Error::Backend(format!(
            "peer_kv_storage_view: slot for block {block_id} is not committed"
        )));
    }
    if slot.device_ordinal != src.ordinal() {
        return Err(Error::Backend(format!(
            "peer_kv_storage_view: slot ordinal {} != arena ordinal {}",
            slot.device_ordinal,
            src.ordinal()
        )));
    }
    if slot.byte_size == 0 || slot.byte_size % 4 != 0 {
        return Err(Error::Backend(format!(
            "peer_kv_storage_view: slot byte size {} is not a non-zero f32 multiple",
            slot.byte_size
        )));
    }
    let va = slot.device_ptr.ok_or_else(|| {
        Error::Backend(format!(
            "peer_kv_storage_view: block {block_id} exposes no device VA \
             (host-mocked arenas are vector-backed and cannot back a real view)"
        ))
    })?;
    // Non-owning view: alias = true means Drop leaves the peer's allocation
    // alone (RocmStorage::non_owning_alias idiom, built from the raw triple
    // (device_ptr, ordinal, byte_size) per the bridge design).
    Ok(RocmStorage {
        uid: 0, // non-owning views carry no ledger identity of their own
        device_ptr: Some(va),
        bytes: slot.byte_size,
        shape: Shape::new(vec![slot.byte_size / 4]),
        dtype: dtype_f32(),
        provenance: crate::QuantProvenance::GrimNative,
        ordinal: slot.device_ordinal as usize,
        allocator: Arc::clone(allocator),
        managed: false,
        alias: true,
        released: std::sync::atomic::AtomicBool::new(false),
    })
}

/// D2D-primary peer hop (cross-review fix 2). DEFAULT: direct peer copy
/// (`hipMemcpyPeerAsync` via `peer_access::p2p_memcpy_async`, no host
/// staging) — plan rule "D2D primary path (no host staging in the peer-GPU
/// hot path)". Opt OUT via `GRIM_TIERED_KV_PEER_HOST_BOUNCE=1`, which
/// re-enables the host-bounce path (`peer_access::copy_boundary_ordered`).
///
/// NOTE (follow-up, peer_access.rs is outside Lane G's ownership):
/// `copy_boundary_ordered`'s own default remains `force_host_bounce = true`
/// for its other callers, and its `BOUNDARY_PINNED` global staging buffer is
/// process-global rather than keyed by `(ordinal, stream)`. Keying that
/// staging buffer is a peer_access.rs follow-up; Lane G's D2D default no
/// longer touches it on the peer hot path — only the explicit
/// `GRIM_TIERED_KV_PEER_HOST_BOUNCE=1` fallback does.
pub fn peer_hop_boundary(
    src: &RocmStorage,
    dst: &RocmStorage,
    src_stream: *mut c_void,
    dst_stream: *mut c_void,
    ev: *mut c_void,
) -> Result<()> {
    let bounce = std::env::var("GRIM_TIERED_KV_PEER_HOST_BOUNCE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if bounce {
        // Host-bounce fallback (opt-in). See the BOUNDARY_PINNED note above.
        return crate::peer_access::copy_boundary_ordered(src, dst, src_stream, dst_stream, ev);
    }
    // D2D primary: peer copy on the source stream, event-chained onto the
    // consumer stream. Same shape as peer_access.rs's D2D branch.
    let (src_dev, dst_dev) = (src.device_ordinal() as i32, dst.device_ordinal() as i32);
    let s = src.device_ptr_checked()?;
    let d = dst.device_ptr_checked()?;
    let bytes = src.bytes().min(dst.bytes());
    {
        let _guard = crate::device::util::DeviceGuard::set(src_dev);
        crate::peer_access::p2p_memcpy_async(
            d as *mut c_void,
            dst_dev,
            s as *const c_void,
            src_dev,
            bytes,
            src_stream,
        )?;
        // SAFETY: ev created via hipEventCreate by the caller; src_stream valid.
        let st = unsafe { crate::hipEventRecord(ev, src_stream) };
        if st != crate::hipSuccess {
            return Err(Error::Backend(format!(
                "peer_hop_boundary: hipEventRecord failed: {st}"
            )));
        }
    }
    {
        let _guard = crate::device::util::DeviceGuard::set(dst_dev);
        // SAFETY: ev/dst_stream valid handles.
        let st = unsafe { crate::hipStreamWaitEvent(dst_stream, ev, 0) };
        if st != crate::hipSuccess {
            return Err(Error::Backend(format!(
                "peer_hop_boundary: hipStreamWaitEvent failed: {st}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
pub mod bridge_tests {
    use super::*;
    use grim_kvtransport::{HostMockPeerArena, PeerCopyPhase, PeerKvArena};

    /// Test-local arena exposing a real device VA (what a HIP backend does).
    struct FakeVaArena {
        ordinal: i32,
        slots: std::sync::Mutex<std::collections::HashMap<usize, (u64, usize)>>,
    }
    impl FakeVaArena {
        fn new(ordinal: i32) -> Self {
            Self {
                ordinal,
                slots: std::sync::Mutex::new(std::collections::HashMap::new()),
            }
        }
        fn insert(&self, block: usize, va: u64, bytes: usize) {
            self.slots.lock().unwrap().insert(block, (va, bytes));
        }
    }
    struct FakeHandle {
        ordinal: i32,
        byte_size: usize,
        va: u64,
    }
    impl grim_kvtransport::PeerBufferHandle for FakeHandle {
        fn device_ordinal(&self) -> i32 {
            self.ordinal
        }
        fn byte_size(&self) -> usize {
            self.byte_size
        }
        fn device_ptr(&self) -> Option<u64> {
            Some(self.va)
        }
    }
    impl PeerKvArena for FakeVaArena {
        fn ordinal(&self) -> i32 {
            self.ordinal
        }
        fn capacity_bytes(&self) -> usize {
            1 << 20
        }
        fn used_bytes(&self) -> usize {
            0
        }
        fn slot_handle(
            &self,
            block_id: usize,
        ) -> Option<std::sync::Arc<dyn grim_kvtransport::PeerBufferHandle>> {
            self.slots
                .lock()
                .unwrap()
                .get(&block_id)
                .map(|&(va, bytes)| {
                    std::sync::Arc::new(FakeHandle {
                        ordinal: self.ordinal,
                        byte_size: bytes,
                        va,
                    }) as std::sync::Arc<dyn grim_kvtransport::PeerBufferHandle>
                })
        }
        fn demote(
            &self,
            _b: usize,
            _s: &[u8],
        ) -> grim_core::error::Result<grim_kvtransport::PeerCopyReceipt> {
            Err(grim_core::error::Error::Backend("unused".into()))
        }
        fn retrieve(
            &self,
            _b: usize,
            _d: &mut [u8],
        ) -> grim_core::error::Result<grim_kvtransport::PeerCopyReceipt> {
            Err(grim_core::error::Error::Backend("unused".into()))
        }
        fn release(&self, _b: usize) -> grim_core::error::Result<bool> {
            Ok(false)
        }
        fn phases(&self) -> Vec<PeerCopyPhase> {
            Vec::new()
        }
    }

    /// Adapter over `dyn PeerKvArena` (cfg(test) until kvtransport becomes a
    /// real dependency of this crate — see module doc).
    struct PeerArenaSource<'a> {
        arena: &'a dyn PeerKvArena,
    }
    impl PeerKvViewSource for PeerArenaSource<'_> {
        fn ordinal(&self) -> i32 {
            self.arena.ordinal()
        }
        fn slot_view(&self, block_id: usize) -> Option<PeerSlotView> {
            let h = self.arena.slot_handle(block_id)?;
            Some(PeerSlotView {
                device_ordinal: h.device_ordinal(),
                byte_size: h.byte_size(),
                device_ptr: h.device_ptr(),
                committed: true, // slot_handle is Some only for committed slots
            })
        }
    }

    fn test_allocator() -> Arc<RocmCachingAllocator> {
        // The view is alias:true — the allocator is only carried for struct
        // validity and is never used to free the peer's memory.
        super::tests_support::host_test_allocator()
    }

    /// FIX 1 gate: bridge over a VA-backed arena produces a usable,
    /// non-owning storage view (VA, ordinal, bytes, alias semantics).
    #[test]
    fn bridge_builds_usable_view_from_committed_va_slot() {
        let arena = FakeVaArena::new(1);
        let va: u64 = 0x0000_1234_5678_9000;
        let bytes = 64 * 4 * 4; // 64 f32s, 4-byte aligned
        arena.insert(42usize, va, bytes);
        let src = PeerArenaSource { arena: &arena };
        let alloc = test_allocator();
        let view = peer_kv_storage_view(&src, 42usize, true, &alloc)
            .unwrap_or_else(|e| panic!("bridge view: {e}"));
        assert_eq!(view.device_ptr_u64(), Some(va));
        assert_eq!(view.device_ordinal(), 1);
        assert_eq!(view.bytes(), bytes);
        assert_eq!(view.shape_metadata().elem_count(), bytes / 4);
        // Non-owning alias semantics.
        let alias = view.non_owning_alias();
        assert_eq!(alias.device_ptr_u64(), Some(va));
        // The view is launchable: the extend-attention launcher reads exactly
        // this triple (`device_ptr`, ordinal via the owning device, bytes).
        assert!(view.device_ptr_is_valid());
    }

    /// FIX 1 gate: uncommitted receipts are refused (hard error).
    #[test]
    fn bridge_refuses_uncommitted_slots() {
        let arena = FakeVaArena::new(1);
        arena.insert(7usize, 0xdead_0000, 256);
        let src = PeerArenaSource { arena: &arena };
        let alloc = test_allocator();
        // Receipt not committed -> refuse even though the slot exists.
        let err = peer_kv_storage_view(&src, 7usize, false, &alloc).unwrap_err();
        assert!(
            format!("{err}").contains("CommitSlotState"),
            "error must name the commit-phase rule: {err}"
        );
        // Missing slot -> refuse.
        assert!(peer_kv_storage_view(&src, 99usize, true, &alloc).is_err());
    }

    /// FIX 1 gate over P's own mock: `HostMockPeerArena` committed slots
    /// carry no VA (vector-backed), so the bridge refuses loudly instead of
    /// handing back a null view — the documented host-mock behavior; a real
    /// backend returns VAs and passes the first gate.
    #[test]
    fn bridge_refuses_valess_host_mock_slots() {
        let arena = HostMockPeerArena::new(1, 1 << 20);
        arena
            .demote(3usize, &vec![0u8; 512])
            .unwrap_or_else(|e| panic!("demote: {e}"));
        let phases = arena.phases();
        assert_eq!(
            phases.last(),
            Some(&PeerCopyPhase::CommitSlotState),
            "CommitSlotState must precede use"
        );
        let src = PeerArenaSource { arena: &arena };
        let alloc = test_allocator();
        let err = peer_kv_storage_view(&src, 3usize, true, &alloc).unwrap_err();
        assert!(format!("{err}").contains("no device VA"), "{err}");
    }
}

/// Host test allocator: construction happens through a real RocmDevice on
/// GPU boxes; on GPU-less boxes the caching allocator itself can be built
/// without a device (it is a host free-list). Kept in a support module so
/// both bridge tests and the step driver tests share it.
#[cfg(test)]
pub(crate) mod tests_support {
    use crate::RocmCachingAllocator;
    use std::sync::Arc;
    pub fn host_test_allocator() -> Arc<RocmCachingAllocator> {
        // SAFETY-side note: RocmCachingAllocator::new does not touch the GPU
        // (bucketed host free-list); ordinal 0 is only metadata here.
        Arc::new(RocmCachingAllocator::new(0, 1 << 20))
    }
}
