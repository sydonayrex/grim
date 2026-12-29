//! Lane G tiered-KV attention seam (plan §4: split partial + exact LSE merge).
//!
//! One primitive: every KV tier contributes an attention partial state
//! `(out, lse)`; a single exact LSE combine (`grim_merge_attn_states`,
//! `kernels/extend_attention.rs`) produces the step output. This module owns
//! the Lane G side of that contract:
//!
//! - B2: peer-side partial decode — the EXISTING `grim_extend_attention_chunk`
//!   kernel family runs on the peer device ordinal against peer-resident KV
//!   (no new kernel math), the small `(dim + 2)` partial is copied back D2D
//!   (event-chained, `hipMemcpyPeerAsync`-style, never the KV bytes; RCCL is
//!   broken on this box), and the partial merges through
//!   [`RocmDevice::launch_merge_attn_states`].
//! - D2 / E2 live further down this file (overlap execution, certified
//!   residual epilogue).
//!
//! Determinism rules (docs/e3-split-kv-determinism-audit.md): fixed-order
//! merges (partial A then partial B, the kernel's operand order), no atomics,
//! scratch keyed by `(device_ordinal, stream)` — never module-global device
//! counters.
//!
//! GPU discipline (plan GPU-TEST DISCIPLINE): all live GPU validation is
//! deferred to the Phase F ablation ladder. Tests in this file are host-only
//! (host-mocked peer arena + f64 oracles + hipRTC compile checks).

use std::ffi::c_void;

use grim_tensor::error::{Error, Result};

use crate::device::roc_device::RocmDevice;
use crate::memory::storage::RocmStorage;
use crate::{Shape, dtype_f32};

/// Per-head peer partial layout: `dim` output floats + 1 LSE float + 1 pad
/// float (plan §4 "small `(dim+2)` partial" — the pad keeps the per-head
/// stride even for the D2D copy; the pad slot is always written as zero).
pub const PEER_PARTIAL_PAD: usize = 2;

/// Total f32s per head in the wire partial: `dim + PEER_PARTIAL_PAD`.
pub fn peer_partial_floats_per_head(head_dim: usize) -> usize {
    head_dim + PEER_PARTIAL_PAD
}

/// Pack one head's partial into the `(dim + 2)` wire layout: `[out(dim), lse, 0]`.
pub fn pack_peer_partial(out: &[f32], lse: f32, head_dim: usize) -> Vec<f32> {
    assert_eq!(
        out.len(),
        head_dim,
        "pack_peer_partial: out must be dim long"
    );
    let mut buf = Vec::with_capacity(peer_partial_floats_per_head(head_dim));
    buf.extend_from_slice(out);
    buf.push(lse);
    buf.push(0.0);
    buf
}

/// Unpack one head's partial from the `(dim + 2)` wire layout. Returns
/// `(out, lse)`; the pad slot is ignored.
pub fn unpack_peer_partial(buf: &[f32], head_dim: usize) -> Result<(Vec<f32>, f32)> {
    let need = peer_partial_floats_per_head(head_dim);
    if buf.len() != need {
        return Err(Error::Backend(format!(
            "unpack_peer_partial: buffer len {} != dim+2 ({need})",
            buf.len()
        )));
    }
    Ok((buf[..head_dim].to_vec(), buf[head_dim]))
}

/// Host f64 mirror of `grim_merge_attn_states` (`kernels/extend_attention.rs`):
/// exact LSE combine of partial A then partial B in fixed operand order, no
/// atomics, empty states (`lse <= -1e19`) are the merge identity. Used by the
/// host-mocked tests as the merge under test and by D2's fixed-order fold.
pub fn merge_two_partials_f64(
    out_a: &[f64],
    lse_a: f64,
    out_b: &[f64],
    lse_b: f64,
) -> Result<(Vec<f64>, f64)> {
    if out_a.len() != out_b.len() {
        return Err(Error::Backend(format!(
            "merge_two_partials_f64: dim mismatch {} vs {}",
            out_a.len(),
            out_b.len()
        )));
    }
    let dim = out_a.len();
    let max_lse = lse_a.max(lse_b);
    if max_lse <= -1e19 {
        return Ok((vec![0.0; dim], -1e20));
    }
    let w_a = (lse_a - max_lse).exp();
    let w_b = (lse_b - max_lse).exp();
    let sum_w = w_a + w_b;
    let mut out = Vec::with_capacity(dim);
    for i in 0..dim {
        let v = (out_a[i] * w_a + out_b[i] * w_b) / sum_w;
        if !v.is_finite() {
            return Err(Error::Backend(format!(
                "merge_two_partials_f64: non-finite output element {i} = {v}"
            )));
        }
        out.push(v);
    }
    let lse = max_lse + sum_w.ln();
    if !lse.is_finite() {
        return Err(Error::Backend(
            "merge_two_partials_f64: non-finite lse".into(),
        ));
    }
    Ok((out, lse))
}

/// LSE view of a partial: `lse = m + ln(l)` for the `(out, m, l)` triple the
/// f64 oracles use (`grim_kvquant::moment_box::AttentionPartial::log_z`).
pub fn lse_from_m_l(m: f64, l: f64) -> f64 {
    if m == f64::NEG_INFINITY || l == 0.0 {
        -1e20
    } else {
        m + l.ln()
    }
}

impl RocmDevice {
    /// B2: one tiered decode step where one KV group lives on the peer card.
    ///
    /// Order of operations (all copies event-chained, RCCL-free):
    /// 1. D2D the small query `[1, num_heads, head_dim]` hot-card → peer
    ///    (bytes = heads*dim, never KV-sized).
    /// 2. Under the peer `DeviceGuard`, launch the EXISTING
    ///    `grim_extend_attention_chunk` kernel on the peer device ordinal
    ///    against the peer-resident KV (same kernel family as the resident
    ///    path — no new kernel math).
    /// 3. D2D the small peer partial back hot-card → local staging.
    /// 4. Merge resident partial (A) with peer partial (B) via the existing
    ///    `grim_merge_attn_states` launcher — fixed operand order.
    ///
    /// Host-mocked tests cover the packing, merge math, and arena protocol;
    /// live D2D validation is the Phase F ladder (rung F2).
    #[allow(clippy::too_many_arguments)]
    pub fn merge_peer_partial_decode(
        &self,
        peer: &RocmDevice,
        q: &RocmStorage,
        peer_k: &RocmStorage,
        peer_v: &RocmStorage,
        kv_len_peer: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        resident_out: &RocmStorage,
        resident_lse: &RocmStorage,
        merged_out: &RocmStorage,
        merged_lse: &RocmStorage,
    ) -> Result<()> {
        if peer.ordinal == self.ordinal {
            return Err(Error::Backend(
                "merge_peer_partial_decode: peer ordinal equals local ordinal".into(),
            ));
        }
        let ev = Self::create_event("merge_peer_partial_decode")?;

        // 1. Query hop hot -> peer (small, event-chained).
        {
            let peer_q = RocmStorage::alloc_gpu(
                &Shape::new(vec![1usize, num_heads, head_dim]),
                dtype_f32(),
                &peer.allocator,
                peer.ordinal,
            )?;
            crate::peer_access::copy_boundary_ordered(
                q,
                &peer_q,
                self.active_stream(),
                peer.active_stream(),
                ev,
            )?;

            // 2. Peer-side decode: same kernel family as the resident path,
            //    launched on the peer device (DeviceGuard inside the peer's
            //    launch path pins the ordinal; kernel objects are per-arch,
            //    keyed by the peer's `gpu_target`).
            let peer_partial_out = RocmStorage::alloc_gpu(
                &Shape::new(vec![1usize, num_heads, head_dim]),
                dtype_f32(),
                &peer.allocator,
                peer.ordinal,
            )?;
            let peer_partial_lse = RocmStorage::alloc_gpu(
                &Shape::new(vec![1usize, num_heads]),
                dtype_f32(),
                &peer.allocator,
                peer.ordinal,
            )?;
            peer.launch_extend_attention_chunk(
                &peer_q,
                peer_k,
                peer_v,
                &peer_partial_out,
                &peer_partial_lse,
                1,
                num_heads,
                num_kv_heads,
                head_dim,
                0,
                kv_len_peer,
            )?;

            // 3. Partial hop peer -> hot. The wire layout is the small
            //    `(dim + 2)`-per-head partial (out + lse + pad); staging
            //    buffers live on the local card, copied back one per stream
            //    boundary through the same event chain.
            let local_partial_out = RocmStorage::alloc_gpu(
                &Shape::new(vec![1usize, num_heads, head_dim]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?;
            let local_partial_lse = RocmStorage::alloc_gpu(
                &Shape::new(vec![1usize, num_heads]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?;
            crate::peer_access::copy_boundary_ordered(
                &peer_partial_out,
                &local_partial_out,
                peer.active_stream(),
                self.active_stream(),
                ev,
            )?;
            crate::peer_access::copy_boundary_ordered(
                &peer_partial_lse,
                &local_partial_lse,
                peer.active_stream(),
                self.active_stream(),
                ev,
            )?;

            // 4. Fixed-order LSE merge on the hot card.
            self.launch_merge_attn_states(
                resident_out,
                resident_lse,
                &local_partial_out,
                &local_partial_lse,
                merged_out,
                merged_lse,
                1,
                num_heads,
                head_dim,
            )?;
        }
        // SAFETY: ev was created via hipEventCreate above and every enqueued
        // wait has been submitted before this destroy.
        unsafe {
            crate::hipEventDestroy(ev);
        }
        Ok(())
    }

    fn create_event(what: &str) -> Result<*mut c_void> {
        let mut ev: *mut c_void = std::ptr::null_mut();
        // SAFETY: pointer to a local handle; hipEventCreate writes it or fails.
        let status = unsafe { crate::hipEventCreate(&mut ev) };
        if status != crate::hipSuccess {
            return Err(Error::Backend(format!(
                "{what}: hipEventCreate failed: {status}"
            )));
        }
        Ok(ev)
    }
}

#[cfg(test)]
mod peer_partial_tests {
    use super::*;
    use crate::kernels::extend_attention::KERNEL_SOURCE;
    use grim_kvquant::moment_box::{AttentionPartial, exact_attention, merge_attention_partials};
    use grim_kvtransport::{HostMockPeerArena, PeerCopyPhase, PeerKvArena};

    /// Deterministic LCG in [-1, 1). No external deps.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32 / 4294967295.0) * 2.0 - 1.0
        }
        fn vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.next()).collect()
        }
    }

    const DIM: usize = 64;

    fn unwrap_in_test<T>(r: Result<T>) -> T {
        match r {
            Ok(v) => v,
            Err(e) => panic!("host seam call failed: {e}"),
        }
    }

    /// Fixture: two partials over disjoint token sets, computed by Lane H's
    /// f64 oracle (`grim_kvquant::moment_box::exact_attention`).
    fn two_partials() -> (AttentionPartial, AttentionPartial, Vec<f32>) {
        let mut rng = Lcg(0xC0FFEE);
        let q = rng.vec(DIM);
        let k1 = rng.vec(3 * DIM);
        let v1 = rng.vec(3 * DIM);
        let k2 = rng.vec(5 * DIM);
        let v2 = rng.vec(5 * DIM);
        let p1 = exact_attention(&q, &k1, &v1, DIM, 1.0 / (DIM as f64).sqrt())
            .unwrap_or_else(|e| panic!("exact_attention p1: {e}"));
        let p2 = exact_attention(&q, &k2, &v2, DIM, 1.0 / (DIM as f64).sqrt())
            .unwrap_or_else(|e| panic!("exact_attention p2: {e}"));
        (p1, p2, q)
    }

    /// B2 host gate: the `(dim+2)` wire partial packs/unpacks losslessly and
    /// the host f64 merge mirror is non-empty and exact vs Lane H's f64
    /// oracle (`merge_attention_partials`) on generated fixtures. Two gates:
    /// - merge-math gate (f64 end to end): 1e-12 vs the oracle — the LSE
    ///   combine itself is exact;
    /// - wire gate (f32 `(dim+2)` packing, as the D2D copy carries it):
    ///   f32 partial precision (~1e-6), which is what the GPU merge consumes.
    #[test]
    fn peer_partial_pack_and_merge_exact_vs_f64_oracle() {
        let (p1, p2, _q) = two_partials();

        // Merge-math gate: f64 partials straight into the merge mirror.
        let (merged_f64, lse_f64) = unwrap_in_test(merge_two_partials_f64(
            &p1.out,
            lse_from_m_l(p1.m, p1.l),
            &p2.out,
            lse_from_m_l(p2.m, p2.l),
        ));
        assert!(lse_f64 > -1e19, "merge collapsed to empty: {lse_f64}");
        assert!(
            merged_f64.iter().any(|&x| x != 0.0),
            "merge produced all-zero output"
        );
        let oracle = merge_attention_partials(&[p1.clone(), p2.clone()])
            .unwrap_or_else(|e| panic!("oracle merge: {e}"));
        assert_eq!(oracle.out.len(), merged_f64.len());
        for (i, (&got, &want)) in merged_f64.iter().zip(oracle.out.iter()).enumerate() {
            let scale = want.abs().max(1.0);
            assert!(
                (got - want).abs() / scale < 1e-12,
                "f64 merged out[{i}] {got} vs oracle {want}"
            );
        }
        assert!(
            (lse_f64 - oracle.log_z()).abs() < 1e-9,
            "f64 merged lse {lse_f64} vs oracle {}",
            oracle.log_z()
        );

        // Wire gate: f32 `(dim+2)` packing, as the D2D copy would see.
        let buf1 = pack_peer_partial(
            &p1.out.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            lse_from_m_l(p1.m, p1.l) as f32,
            DIM,
        );
        let buf2 = pack_peer_partial(
            &p2.out.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            lse_from_m_l(p2.m, p2.l) as f32,
            DIM,
        );
        assert_eq!(buf1.len(), peer_partial_floats_per_head(DIM));
        assert_eq!(buf1[DIM + 1], 0.0, "pad slot must be zero");
        let (out1_f32, lse1_f32) = unwrap_in_test(unpack_peer_partial(&buf1, DIM));
        let (out2_f32, lse2_f32) = unwrap_in_test(unpack_peer_partial(&buf2, DIM));
        let (merged, merged_lse) = unwrap_in_test(merge_two_partials_f64(
            &out1_f32.iter().map(|&x| x as f64).collect::<Vec<_>>(),
            lse1_f32 as f64,
            &out2_f32.iter().map(|&x| x as f64).collect::<Vec<_>>(),
            lse2_f32 as f64,
        ));
        assert!(
            merged_lse > -1e19,
            "wire merge collapsed to empty: {merged_lse}"
        );
        assert!(
            merged.iter().any(|&x| x != 0.0),
            "wire merge produced all-zero output"
        );
        for (i, (&got, &want)) in merged.iter().zip(oracle.out.iter()).enumerate() {
            let scale = want.abs().max(1.0);
            assert!(
                (got - want).abs() / scale < 1e-6,
                "f32-wire merged out[{i}] {got} vs oracle {want}"
            );
        }
    }

    /// B2 host-mock gate: the peer arena protocol carries a `(dim+2)` partial
    /// intact, in P's five-phase event-chained order, and the merged state
    /// against a peer-resident partial is non-empty and exact vs the oracle.
    #[test]
    fn host_mock_peer_arena_carries_partial_and_merge_matches_oracle() {
        let (p1, p2, _q) = two_partials();
        let arena = HostMockPeerArena::new(1, 1 << 20);

        // "Peer-resident" partial p2: demote its wire bytes to the arena.
        let wire = pack_peer_partial(
            &p2.out.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            lse_from_m_l(p2.m, p2.l) as f32,
            DIM,
        );
        let wire_bytes: Vec<u8> = wire.iter().flat_map(|f| f.to_le_bytes()).collect();
        arena
            .demote(7usize, &wire_bytes)
            .unwrap_or_else(|e| panic!("arena demote: {e}"));

        // Retrieve back through the arena (the D2D stand-in) and unpack.
        let mut back = vec![0u8; wire_bytes.len()];
        let receipt = arena
            .retrieve(7usize, &mut back)
            .unwrap_or_else(|e| panic!("arena retrieve: {e}"));
        assert!(receipt.committed);
        let back_f32: Vec<f32> = back
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let (peer_out, peer_lse) = unwrap_in_test(unpack_peer_partial(&back_f32, DIM));

        // The arena round trip is lossless.
        let want_wire = pack_peer_partial(
            &p2.out.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            lse_from_m_l(p2.m, p2.l) as f32,
            DIM,
        );
        assert_eq!(back_f32, want_wire);

        // Merge resident (p1) with the arena-carried peer partial (p2).
        let (merged, merged_lse) = unwrap_in_test(merge_two_partials_f64(
            &p1.out.iter().map(|&x| x as f64).collect::<Vec<_>>(),
            lse_from_m_l(p1.m, p1.l),
            &peer_out.iter().map(|&x| x as f64).collect::<Vec<_>>(),
            peer_lse as f64,
        ));
        assert!(merged_lse > -1e19, "merge collapsed to empty");
        let oracle = merge_attention_partials(&[p1.clone(), p2.clone()])
            .unwrap_or_else(|e| panic!("oracle merge: {e}"));
        for (i, (&got, &want)) in merged.iter().zip(oracle.out.iter()).enumerate() {
            let scale = want.abs().max(1.0);
            assert!(
                (got - want).abs() / scale < 1e-6,
                "merged out[{i}] {got} vs oracle {want}"
            );
        }

        // Protocol: the full five-phase event-chained order ran, in order.
        let phases = arena.phases();
        let find = |p: PeerCopyPhase, from: usize| phases[from..].iter().position(|&x| x == p);
        let mut cursor = 0;
        for phase in [
            PeerCopyPhase::PinControlMetadata,
            PeerCopyPhase::RecordProducerEvent,
            PeerCopyPhase::AsyncPeerCopy,
            PeerCopyPhase::ConsumerWaitEvent,
            PeerCopyPhase::CommitSlotState,
        ] {
            let pos = find(phase, cursor).unwrap_or_else(|| panic!("phase {phase:?} missing"));
            cursor += pos;
        }
    }

    /// B2 compile gate (plan risk 2): the attention kernel family used by the
    /// peer-partial path must hipRTC-compile for BOTH gfx1200 (bench card)
    /// and gfx1201 (peer card). Host-only: hipRTC needs no device. If the
    /// gfx1201 compile fails this test FAILS — a STOP condition per the plan,
    /// never a silent gfx1200-only ship.
    #[test]
    fn attention_kernel_family_compiles_gfx1200_and_gfx1201() {
        for arch in ["gfx1200", "gfx1201"] {
            for entry in ["grim_extend_attention_chunk", "grim_merge_attn_states"] {
                let compiled =
                    crate::device::helpers::jit_compile_hsaco(KERNEL_SOURCE, entry, arch);
                match compiled {
                    Ok((code, _)) => {
                        assert!(!code.is_empty(), "{arch}: empty code object for {entry}");
                        println!("compile-check ok: {entry} on {arch} ({} bytes)", code.len());
                    }
                    Err(e) => panic!("COMPILE CHECK FAILED: {entry} on {arch}: {e}"),
                }
            }
        }
    }
}
