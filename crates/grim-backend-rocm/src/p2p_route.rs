//! Phase-3 §3.8 - P2P routing + host-staging primitives.
//! This module is the typed *decision + staging* surface.

use std::ffi::c_void;

use grim_tensor::error::{Error, Result};

use crate::peer_access::P2PStatus;

/// Typed verdict for how to execute one inter-device memcpy.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum RouteLink {
    /// Use `hipMemcpyPeerAsync` directly (or `hipMemcpyAsync` D2D
    /// across devices when peer isn't requested).
    PeerDirect,
    /// Bounce through a single `HostStagingBuffer` — D2H to host
    /// pinned, then H2D to the destination.
    HostBounce,
}

impl Default for RouteLink {
    /// Default to defensive host bounce. Until
    /// `to_route_link(...)` runs we don't trust the link.
    fn default() -> Self {
        RouteLink::HostBounce
    }
}

/// Decide how to route a memcpy across two devices.
/// `pcie_threshold_bytes` is the inclusive upper bound on size under `P2PStatus::Pcie` - transfers up to and.
pub const fn to_route_link(status: P2PStatus, bytes: u64, pcie_threshold_bytes: u64) -> RouteLink {
    match status {
        // Native peer DMA (xGMI class): always PeerDirect.
        P2PStatus::P2P => RouteLink::PeerDirect,
        // Peer access denied or unreachable: always HostBounce.
        P2PStatus::Host => RouteLink::HostBounce,
        // Peer enabled but on PCIe. The decision is bytes vs threshold.
        P2PStatus::Pcie => {
            if bytes <= pcie_threshold_bytes {
                RouteLink::PeerDirect
            } else {
                RouteLink::HostBounce
            }
        }
    }
}

/// Pinned host allocation for the host-bounce path.
/// Allocated via `hipHostMalloc` on a running ROCm box; on a GPU-less box the constructor returns.
#[derive(Debug)]
pub struct HostStagingBuffer {
    ptr: *mut c_void,
    size: usize,
}

// SAFETY: see the struct-level safety documentation above.
unsafe impl Send for HostStagingBuffer {}
unsafe impl Sync for HostStagingBuffer {}

impl HostStagingBuffer {
    /// Allocate `size` bytes of pinned host memory.
    /// Returns `Err` if the runtime refuses the size (zero-byte or out-of-quota) or if the runtime.
    pub fn new(size: usize) -> Result<Self> {
        Self::with_flags(size, 0)
    }

    /// Allocate `size` bytes of pinned host memory with explicit flags (e.g. `hipHostMallocPortable = 0x1`).
    pub fn with_flags(size: usize, flags: u32) -> Result<Self> {
        if size == 0 {
            return Err(Error::Backend(
                "HostStagingBuffer::new: size must be > 0".into(),
            ));
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // HIP_GUARD_EXEMPT: hipHostMalloc allocates pinned host memory only — no device
        // context is touched and the result does not depend on the thread's current device.
        crate::device::helpers::check_hip("hipHostMalloc", unsafe {
            hipHostMalloc(&mut ptr, size, flags)
        })?;
        Ok(Self { ptr, size })
    }

    /// Allocate only if `route` is `HostBounce`.
    /// Returns `None` when the caller asked for `PeerDirect` (no staging needed) or when the runtime.
    pub fn for_route(route: RouteLink, size: usize) -> Option<Self> {
        match route {
            RouteLink::HostBounce => Self::new(size).ok(),
            RouteLink::PeerDirect => None,
        }
    }

    /// Backing site as a `*mut c_void` for `hipMemcpyAsync` / `hipMemcpyDtoHAsync`.
    /// `Null` only if allocation failed (in which case the `Result` was already returned from `new`).
    pub fn as_device_ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// Allocated size in bytes (the rounded-up capacity; matches
    /// the size passed to `hipHostMalloc`).
    pub fn size(&self) -> usize {
        self.size
    }

    /// Host-side mutable view of the staging buffer. Bounded by
    /// `self.size`. `None` if `self.ptr` is null.
    pub fn bytes_mut(&mut self) -> Option<&mut [u8]> {
        if self.ptr.is_null() {
            return None;
        }
        // SAFETY: `self.ptr` is a valid `hipHostMalloc`-aligned block sized `self.size`.
        // The lifetime is `&mut self`-bound, so we don't leak aliasing.
        unsafe {
            Some(std::slice::from_raw_parts_mut(
                self.ptr as *mut u8,
                self.size,
            ))
        }
    }

    /// Host-side immutable view of the staging buffer.
    pub fn bytes(&self) -> Option<&[u8]> {
        if self.ptr.is_null() {
            return None;
        }
        unsafe { Some(std::slice::from_raw_parts(self.ptr as *const u8, self.size)) }
    }
}

impl Drop for HostStagingBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // Free via the same FFI the allocation used.
            // `hipHostFree` tolerates being called with a `*mut c_void` returned by `hipHostMalloc`; the runtime handles the.
            let _ = unsafe { hipHostFree(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

// HIP symbols we call directly. The crate root's `hipHostMalloc` already
// declares this; we shadow locally to keep the module self-contained.
use crate::{HipMemcpyKind, hipHostFree, hipHostMalloc, hipMemcpyAsync};

/// Performs inter-device copy routing either via direct peer copies or host bounce staging.
/// Host-bounce staging buffers are cached per stream: a D2H+H2D pair is enqueued on `stream`, so.
pub fn copy_route(
    src_device: i32,
    dst_device: i32,
    src_ptr: *const c_void,
    dst_ptr: *mut c_void,
    len: usize,
    route: RouteLink,
    stream: *mut c_void,
) -> Result<()> {
    // Same-device: a plain stream-ordered DtoD async copy. `hipMemcpyPeerAsync`
    // is NOT captured into a HIP graph (it executes once and vanishes), so the
    // peer path silently no-ops on every replay; `hipMemcpyAsync(DeviceToDevice)`
    // becomes a memcpy node.
    if src_device == dst_device {
        let _guard = crate::device::util::DeviceGuard::set(src_device);
        return crate::device::helpers::check_hip("copy_route: same-device D2D", unsafe {
            hipMemcpyAsync(dst_ptr, src_ptr, len, HipMemcpyKind::DeviceToDevice, stream)
        });
    }
    match route {
        RouteLink::PeerDirect => {
            if crate::rccl::p2p_memcpy_async(dst_ptr, dst_device, src_ptr, src_device, len, stream)
                .is_err()
            {
                let staging = take_staging(stream, len, src_device)?;
                {
                    let _leg = crate::device::util::DeviceGuard::set(src_device);
                    crate::device::helpers::check_hip("copy_route: D2H fallback", unsafe {
                        hipMemcpyAsync(
                            staging.as_device_ptr(),
                            src_ptr,
                            len,
                            HipMemcpyKind::DeviceToHost,
                            stream,
                        )
                    })?;
                }
                {
                    let _leg = crate::device::util::DeviceGuard::set(dst_device);
                    crate::device::helpers::check_hip("copy_route: H2D fallback", unsafe {
                        hipMemcpyAsync(
                            dst_ptr,
                            staging.as_device_ptr(),
                            len,
                            HipMemcpyKind::HostToDevice,
                            stream,
                        )
                    })?;
                }
            }
        }
        RouteLink::HostBounce => {
            static HOST_BOUNCE_FALLBACKS: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0);
            HOST_BOUNCE_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let staging = take_staging(stream, len, src_device)?;
            // P1-3: plain `hipMemcpyAsync` executes against the calling thread's CURRENT device, but each leg dereferences a pointer owned by a specific device: the D2H leg reads `src_ptr` (src_device), the H2D leg writes `dst_ptr` (dst_device).
            // Pin each leg to its pointer's owner or the leg silently no-ops / faults on.
            {
                let _leg = crate::device::util::DeviceGuard::set(src_device);
                crate::device::helpers::check_hip("copy_route: D2H copy to staging", unsafe {
                    hipMemcpyAsync(
                        staging.as_device_ptr(),
                        src_ptr,
                        len,
                        HipMemcpyKind::DeviceToHost,
                        stream,
                    )
                })?;
            }
            {
                let _leg = crate::device::util::DeviceGuard::set(dst_device);
                crate::device::helpers::check_hip("copy_route: H2D copy from staging", unsafe {
                    hipMemcpyAsync(
                        dst_ptr,
                        staging.as_device_ptr(),
                        len,
                        HipMemcpyKind::HostToDevice,
                        stream,
                    )
                })?;
            }
        }
    }
    Ok(())
}

/// Cached pinned staging buffer, reused across host-bounce copies on one stream.
/// `None` until the first bounce; grown when a larger transfer arrives.
struct StagingCache {
    /// Source ordinal the pinned buffer was allocated under — pinned host
    /// memory is context-bound on this stack (scythe2/GRAVE fault class), so
    /// a bounce routed from a different source must not reuse the buffer.
    ordinal: i32,
    stream: *mut c_void,
    buf: HostStagingBuffer,
}
// SAFETY: see the struct-level safety documentation above.
unsafe impl Send for StagingCache {}
unsafe impl Sync for StagingCache {}

static STAGING_CACHE: std::sync::Mutex<Option<StagingCache>> = std::sync::Mutex::new(None);

/// Staging memory pinned for the duration of one bounce.
/// Holds the cache lock so a concurrent regrow cannot free the buffer mid-enqueue; the lock.
struct StagingGuard<'a> {
    _lock: std::sync::MutexGuard<'a, Option<StagingCache>>,
    _one_shot: Option<HostStagingBuffer>,
    ptr: *mut c_void,
}

impl StagingGuard<'_> {
    fn as_device_ptr(&self) -> *mut c_void {
        self.ptr
    }
}

/// Obtain staging memory for a bounce on `stream`: the cached buffer when the stream matches
/// and capacity suffices, a regrown replacement when a bigger same-stream transfer arrives, otherwise a one-shot allocation.
fn take_staging(stream: *mut c_void, len: usize, ordinal: i32) -> Result<StagingGuard<'static>> {
    let mut guard = STAGING_CACHE
        .lock()
        .map_err(|_| Error::Backend("staging cache mutex poisoned".into()))?;
    let reuse_cached = guard
        .as_ref()
        .is_some_and(|c| c.stream == stream && c.ordinal == ordinal && c.buf.size() >= len);
    if reuse_cached {
        let cached = guard
            .as_ref()
            .ok_or_else(|| Error::Backend("p2p staging guard is None".into()))?;
        // SAFETY: the lock is held for the whole lease, so the buffer cannot be
        // swapped out or freed underneath us; same-stream reuse is additionally queue-ordered by `stream` itself.
        let ptr = unsafe { std::ptr::NonNull::new_unchecked(cached.buf.as_device_ptr()) }.as_ptr();
        return Ok(StagingGuard {
            _lock: guard,
            _one_shot: None,
            ptr,
        });
    }
    // GRAVE/task-0.3 device-guard discipline: hipHostMalloc is a raw seam —
    // pin the allocating context to the bounce's source device (scythe2
    // lesson: unpinned pinned-memory allocs land on a foreign context and
    // page-fault on the later D2H/H2D legs).
    let fresh = {
        let _alloc_guard = crate::device::util::DeviceGuard::set(ordinal);
        HostStagingBuffer::new(len)?
    };
    let ptr = fresh.as_device_ptr();
    let same_ordinal = guard.as_ref().is_some_and(|c| c.ordinal == ordinal);
    let same_stream_grow = same_ordinal
        && guard
            .as_ref()
            .is_some_and(|c| c.stream == stream && c.buf.size() < len);
    if same_stream_grow || guard.is_none() || !same_ordinal {
        // First use, or a larger transfer / different source ordinal: (re)seed
        // the cache so subsequent bounces reuse this allocation.
        *guard = Some(StagingCache {
            ordinal,
            stream,
            buf: fresh,
        });
        Ok(StagingGuard {
            _lock: guard,
            _one_shot: None,
            ptr,
        })
    } else {
        // Different stream: one-shot buffer, freed when the leases drops.
        // The enqueued D2H+H2D pair completes before the free only because the caller's stream drains; callers.
        Ok(StagingGuard {
            _lock: guard,
            _one_shot: Some(fresh),
            ptr,
        })
    }
}

#[cfg(test)]
mod self_tests {
    use super::*;

    #[test]
    fn to_route_link_classification_is_total() {
        // Every (status, bytes, threshold) combination yields exactly
        // one valid `RouteLink`; the qualifier functions are derivable.
        let cases: &[((P2PStatus, u64, u64), RouteLink)] = &[
            ((P2PStatus::P2P, 0, 0), RouteLink::PeerDirect),
            ((P2PStatus::P2P, 1024, 0), RouteLink::PeerDirect),
            ((P2PStatus::Host, 0, 0), RouteLink::HostBounce),
            ((P2PStatus::Host, 1024, u64::MAX), RouteLink::HostBounce),
            ((P2PStatus::Pcie, 0, u64::MAX), RouteLink::PeerDirect),
            ((P2PStatus::Pcie, 1024, u64::MAX), RouteLink::PeerDirect),
            ((P2PStatus::Pcie, 1024, 1023), RouteLink::HostBounce),
            ((P2PStatus::Pcie, 1024, 1024), RouteLink::PeerDirect),
        ];
        for (inp, want) in cases.iter().copied() {
            assert_eq!(to_route_link(inp.0, inp.1, inp.2), want, "case {:?}", inp);
        }
    }
}
