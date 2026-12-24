//! In-process 2-rank collectives over HIP peer memory.
//!
//! RCCL is the primary multi-GPU collective, but it can be unusable on a host
//! (a defective collective kernel), while plain HIP peer copies still work.
//! These collectives reduce directly over peer-accessible device memory, with
//! the participating ranks rendezvousing on the host (they are threads of one
//! process): no flags, IPC handles or graph capture are needed, because the
//! peer copy is synchronous on the local stream before any arithmetic.
//!
//! Reference design: radiance's `r4d_ar_oneshot_2rank_exact.hip` (push + flag
//! handshake + push check + parity slots). Those exist for its graph-captured,
//! cross-process, overlapping launches; the host-driven grim training loop
//! needs none of them.

use grim_tensor::backend::BackendDevice;
use grim_tensor::error::{Error, Result};

/// Exact weighted 2-rank all-reduce: returns `w_local * local + w_peer * peer`
/// as a new storage on the local device, reading `peer` over peer access.
///
/// Both ranks must call this with the mirrored arguments (`w_local`/`w_peer`
/// swapped), after synchronizing their own streams. The result is bit-identical
/// on both ranks for finite values: each element is two f32 multiplies and one
/// f32 add, and IEEE addition of two operands is commutative. (NaN payloads may
/// differ; with `w = [1, 0]` a `-0.0` local element becomes `+0.0`.)
///
/// `scratch` must be local-device memory of at least `local.bytes()`; it is
/// used to receive the peer's data and is left with unspecified contents.
pub fn all_reduce_weighted_2rank(
    dev: &dyn BackendDevice,
    local: &crate::RocmStorage,
    peer: &crate::RocmStorage,
    scratch: &mut crate::RocmStorage,
    w_local: f32,
    w_peer: f32,
) -> Result<crate::RocmStorage> {
    if !w_local.is_finite() || !w_peer.is_finite() {
        return Err(Error::Backend(
            "all_reduce_weighted_2rank: weights must be finite".into(),
        ));
    }
    if local.dtype.arith != grim_tensor::ArithType::F32
        || peer.dtype.arith != grim_tensor::ArithType::F32
    {
        return Err(Error::Backend(
            "all_reduce_weighted_2rank: only F32 buffers are supported".into(),
        ));
    }
    if local.shape != peer.shape {
        return Err(Error::Backend(format!(
            "all_reduce_weighted_2rank: shape mismatch {:?} vs {:?}",
            local.shape.dims(),
            peer.shape.dims()
        )));
    }
    let bytes = local.bytes();
    if scratch.bytes() < bytes {
        return Err(Error::Backend(format!(
            "all_reduce_weighted_2rank: scratch holds {} bytes, need {bytes}",
            scratch.bytes()
        )));
    }
    let local_ord = local.device_ordinal();
    let peer_ord = peer.device_ordinal();
    if local_ord == peer_ord {
        return Err(Error::Backend(
            "all_reduce_weighted_2rank: the two buffers must live on different devices".into(),
        ));
    }
    match crate::peer_access::peer_status(local_ord as i32, peer_ord as i32)? {
        crate::peer_access::P2PStatus::Host => {
            return Err(Error::Backend(format!(
                "all_reduce_weighted_2rank: no peer access from device {local_ord} to {peer_ord}"
            )));
        }
        _ => {
            crate::peer_access::enable_peer_access(local_ord as i32, peer_ord as i32)?;
        }
    }

    let peer_ptr = peer.device_ptr_u64().ok_or_else(|| {
        Error::Backend("all_reduce_weighted_2rank: peer has no device ptr".into())
    })?;
    let scratch_ptr = scratch.device_ptr_u64().ok_or_else(|| {
        Error::Backend("all_reduce_weighted_2rank: scratch has no device ptr".into())
    })?;

    let _guard = crate::device::util::DeviceGuard::set(local_ord as i32);
    // The peer's buffer into local scratch. Synchronous before any arithmetic,
    // so no flag/push-check handshake is needed: there is no data-vs-flag race.
    crate::peer_access::p2p_memcpy_async(
        scratch_ptr as *mut std::ffi::c_void,
        local_ord as i32,
        peer_ptr as *const std::ffi::c_void,
        peer_ord as i32,
        bytes,
        std::ptr::null_mut(),
    )?;
    let sync = unsafe { crate::hipStreamSynchronize(std::ptr::null_mut()) };
    if sync != crate::hipSuccess {
        return Err(Error::Backend(format!(
            "all_reduce_weighted_2rank: peer copy sync failed with status {sync}"
        )));
    }

    let shape = &local.shape;
    let (peer_scaled, h1) = dev.mul_scalar(scratch, w_peer, shape)?;
    h1.synchronize()?;
    let (local_scaled, h2) = dev.mul_scalar(local, w_local, shape)?;
    h2.synchronize()?;
    let (sum, h3) = dev.add(local_scaled.as_ref(), peer_scaled.as_ref(), shape)?;
    h3.synchronize()?;

    let sum = sum
        .into_any()
        .downcast::<crate::RocmStorage>()
        .map_err(|_| {
            Error::Backend("all_reduce_weighted_2rank: result is not ROCm storage".into())
        })?;
    Ok(*sum)
}
