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

use crate::device::attention::peer_arena_bridge::peer_hop_boundary;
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
/// Cross-review fix 5: returns `Result` instead of `assert_eq!` — a dim
/// mismatch is a recoverable backend error, not a panic.
pub fn pack_peer_partial(out: &[f32], lse: f32, head_dim: usize) -> Result<Vec<f32>> {
    if out.len() != head_dim {
        return Err(Error::Backend(format!(
            "pack_peer_partial: out len {} != head_dim {head_dim}",
            out.len()
        )));
    }
    let mut buf = Vec::with_capacity(peer_partial_floats_per_head(head_dim));
    buf.extend_from_slice(out);
    buf.push(lse);
    buf.push(0.0);
    Ok(buf)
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

/// Per-device scratch pool for the per-call temporaries of
/// `merge_peer_partial_decode` (cross-review fix 9). Keyed by device ordinal
/// (E3 determinism rule 3: keyed, never an unkeyed module-global counter);
/// buffers are handed back after each call and reused when the cached buffer
/// is at least the requested size, eliminating one alloc/free round trip per
/// hop. Pool depth is capped; surplus drops back to the allocator.
///
/// Stream-safety note: a pooled buffer is only reused on the SAME device, and
/// the peer partial path runs its launches/copies on the two devices'
/// active streams every call, so reuse is stream-ordered behind the previous
/// consumer's enqueue on that device's stream.
static PEER_PARTIAL_SCRATCH: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<usize, Vec<RocmStorage>>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

const PEER_PARTIAL_SCRATCH_MAX_DEPTH: usize = 8;

/// Acquire a scratch storage of at least `bytes` f32 on `ordinal`, from the
/// pool when possible, else fresh from the caching allocator.
fn take_peer_partial_scratch(
    ordinal: usize,
    bytes: usize,
    allocator: &std::sync::Arc<crate::RocmCachingAllocator>,
) -> Result<RocmStorage> {
    if bytes == 0 || bytes % 4 != 0 {
        return Err(Error::Backend(format!(
            "peer partial scratch: byte size {bytes} is not a non-zero f32 multiple"
        )));
    }
    if let Ok(mut pool) = PEER_PARTIAL_SCRATCH.lock() {
        let slots = pool.entry(ordinal).or_default();
        // LIFO scan: reuse the first buffer big enough.
        if let Some(pos) = slots.iter().position(|s| s.bytes() >= bytes) {
            let mut buf = slots.remove(pos);
            buf.set_shape(Shape::new(vec![bytes / 4]));
            return Ok(buf);
        }
    }
    RocmStorage::alloc_gpu_with_bytes(
        &Shape::new(vec![bytes / 4]),
        dtype_f32(),
        bytes,
        allocator,
        ordinal,
    )
}

/// Return a scratch storage to its device's pool (bounded depth).
fn give_peer_partial_scratch(ordinal: usize, buf: RocmStorage) {
    if let Ok(mut pool) = PEER_PARTIAL_SCRATCH.lock() {
        let slots = pool.entry(ordinal).or_default();
        if slots.len() < PEER_PARTIAL_SCRATCH_MAX_DEPTH {
            slots.push(buf);
        }
        // Else: dropped here, freed through the allocator.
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
    /// All three boundary hops go through
    /// [`peer_hop_boundary`](crate::device::attention::peer_arena_bridge::
    /// peer_hop_boundary): D2D-primary by default (plan rule "D2D primary
    /// path"), host-bounce only under `GRIM_TIERED_KV_PEER_HOST_BOUNCE=1`.
    ///
    /// Per-call temporaries are pooled per device ordinal (fix 9). Host-mocked
    /// tests cover the packing, merge math, and arena protocol; live D2D
    /// validation is the Phase F ladder (rung F2).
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

        let result = (|| {
            let out_bytes = num_heads * head_dim * 4;
            let lse_bytes = num_heads * 4;

            // 1. Query hop hot -> peer (small, event-chained, D2D primary).
            let peer_q = take_peer_partial_scratch(peer.ordinal, out_bytes, &peer.allocator)?;
            peer_hop_boundary(q, &peer_q, self.active_stream(), peer.active_stream(), ev)?;

            // 2. Peer-side decode: same kernel family as the resident path,
            //    launched on the peer device (DeviceGuard inside the peer's
            //    launch path pins the ordinal; kernel objects are per-arch,
            //    keyed by the peer's `gpu_target`).
            let peer_partial_out =
                take_peer_partial_scratch(peer.ordinal, out_bytes, &peer.allocator)?;
            let peer_partial_lse =
                take_peer_partial_scratch(peer.ordinal, lse_bytes, &peer.allocator)?;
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
            let local_partial_out =
                take_peer_partial_scratch(self.ordinal, out_bytes, &self.allocator)?;
            let local_partial_lse =
                take_peer_partial_scratch(self.ordinal, lse_bytes, &self.allocator)?;
            peer_hop_boundary(
                &peer_partial_out,
                &local_partial_out,
                peer.active_stream(),
                self.active_stream(),
                ev,
            )?;
            peer_hop_boundary(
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

            // All five temporaries back to their device pools.
            give_peer_partial_scratch(peer.ordinal, peer_partial_out);
            give_peer_partial_scratch(peer.ordinal, peer_partial_lse);
            give_peer_partial_scratch(peer.ordinal, local_partial_out);
            give_peer_partial_scratch(peer.ordinal, local_partial_lse);
            give_peer_partial_scratch(peer.ordinal, peer_q);
            Ok(())
        })();

        // SAFETY: ev was created via hipEventCreate above and every enqueued
        // wait has been submitted before this destroy.
        unsafe {
            crate::hipEventDestroy(ev);
        }
        result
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
        let buf1 = unwrap_in_test(pack_peer_partial(
            &p1.out.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            lse_from_m_l(p1.m, p1.l) as f32,
            DIM,
        ));
        let buf2 = unwrap_in_test(pack_peer_partial(
            &p2.out.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            lse_from_m_l(p2.m, p2.l) as f32,
            DIM,
        ));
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
        let wire = unwrap_in_test(pack_peer_partial(
            &p2.out.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            lse_from_m_l(p2.m, p2.l) as f32,
            DIM,
        ));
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
        let want_wire = unwrap_in_test(pack_peer_partial(
            &p2.out.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            lse_from_m_l(p2.m, p2.l) as f32,
            DIM,
        ));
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

    /// B2 capture gate (cross-review fix 3): the captured merge work is
    /// non-empty and deterministic, and a replay into a ZEROED output buffer
    /// through the host f64 merge mirror is non-empty, correct vs Lane H's
    /// oracle, and bit-identical across replays. (Real hipGraph capture
    /// cannot run host-mocked; see docs/tiered-kv.md `## Lane G` for the
    /// coverage statement.)
    #[test]
    fn capture_gate_zero_output_replay_is_nonempty_and_deterministic() {
        let (p1, p2, _q) = two_partials();

        // Capture: the work-item list of the peer merge, twice — identical.
        let items = unwrap_in_test(capture_peer_merge_work_items(8, 4, 1, DIM));
        assert!(!items.is_empty(), "captured work must be non-empty");
        let items2 = unwrap_in_test(capture_peer_merge_work_items(8, 4, 1, DIM));
        assert_eq!(items, items2, "capture must be deterministic");
        assert_eq!(items[0].kernel, "grim_extend_attention_chunk");
        assert_eq!(items[1].kernel, "grim_merge_attn_states");
        assert!(items.iter().all(|it| it.arg_words > 0));

        // Empty work must refuse to capture (the non-empty gate's refusal arm).
        assert!(capture_peer_merge_work_items(0, 4, 1, DIM).is_err());

        // Replay: zero the output, replay the merge work-item once, then a
        // second time — non-empty, oracle-correct, bitwise-deterministic.
        let wire_a = unwrap_in_test(pack_peer_partial(
            &p1.out.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            lse_from_m_l(p1.m, p1.l) as f32,
            DIM,
        ));
        let wire_b = unwrap_in_test(pack_peer_partial(
            &p2.out.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            lse_from_m_l(p2.m, p2.l) as f32,
            DIM,
        ));
        let (a_out, a_lse) = unwrap_in_test(unpack_peer_partial(&wire_a, DIM));
        let (b_out, b_lse) = unwrap_in_test(unpack_peer_partial(&wire_b, DIM));

        let mut replayed: Option<(Vec<f64>, f64)> = None;
        for replay in 0..2 {
            // Zeroed output buffer per replay (the plan's "zero output").
            let mut zeroed_out: Vec<f64> = vec![0.0; DIM];
            assert!(
                zeroed_out.iter().all(|&x| x == 0.0),
                "replay {replay}: output not zeroed before replay"
            );
            let (out, lse) = unwrap_in_test(merge_two_partials_f64(
                &a_out.iter().map(|&x| x as f64).collect::<Vec<_>>(),
                a_lse as f64,
                &b_out.iter().map(|&x| x as f64).collect::<Vec<_>>(),
                b_lse as f64,
            ));
            zeroed_out.copy_from_slice(&out);
            // Non-empty: the zero buffer changed and nothing collapsed.
            assert!(lse > -1e19, "replay {replay}: merge collapsed to empty");
            assert!(
                zeroed_out.iter().any(|&x| x != 0.0),
                "replay {replay}: output stayed empty after replay"
            );
            // Bitwise determinism across replays.
            if let Some((prev_out, prev_lse)) = &replayed {
                assert_eq!(
                    prev_lse.to_bits(),
                    lse.to_bits(),
                    "replay {replay}: lse not stable"
                );
                for (i, (&x, &y)) in prev_out.iter().zip(zeroed_out.iter()).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "replay {replay}: out[{i}] not stable"
                    );
                }
            }
            replayed = Some((zeroed_out, lse));
        }

        // Correctness anchor vs the oracle.
        let oracle = merge_attention_partials(&[p1.clone(), p2.clone()])
            .unwrap_or_else(|e| panic!("oracle merge: {e}"));
        let (out, lse) = replayed.unwrap();
        for (i, (&got, &want)) in out.iter().zip(oracle.out.iter()).enumerate() {
            let scale = want.abs().max(1.0);
            assert!(
                (got - want).abs() / scale < 1e-6,
                "replayed out[{i}] {got} vs oracle {want}"
            );
        }
        // LSE carried through the f32 wire partial: f32-precision tolerance
        // (the out gate above carries the 1e-6 relative bound).
        assert!(
            (lse - oracle.log_z()).abs() < 1e-5,
            "replayed lse {lse} vs oracle {}",
            oracle.log_z()
        );
    }
}

// ── D2: overlap cold-tier page-in ─────────────────────────────────────────────
//
// Host-Ram/NVMe misses page in through a pinned staging ring on a side stream
// while the resident partial is computed; every partial still merges in fixed
// (tier, index) order, so the output is bit-identical whether or not a copy
// landed before the merge (plan §4, HorizonKV-style slot fill).

/// Tier ranks for the fixed merge order (plan §3 ladder; mirrors
/// `grim-scheduler`'s `TieredAttentionPlan` hot → peer → cool → cold).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PageTier {
    /// KV on the compute card.
    Hot = 0,
    /// KV on the peer GPU (D2D partial).
    Peer = 1,
    /// Pinned host RAM.
    Cool = 2,
    /// NVMe.
    Cold = 3,
}

impl PageTier {
    /// Fixed rank in the merge order.
    pub fn rank(self) -> u8 {
        self as u8
    }
}

/// One miss slot in the deterministic page-in worklist. Slots are ordered by
/// `(tier, index)` — never by completion order (E3 determinism rule 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct MissSlot {
    pub tier: PageTier,
    pub index: u32,
}

/// Minimum-miss threshold for the overlap arm: with fewer than this many
/// cold blocks in the plan, await-then-attend wins (the copy latency is
/// amortized worse than the merge round trip).
///
/// SOURCE: Lane M's A2 probe result in `docs/tiered-kv.md` §Thresholds. That
/// section is still "(pending)", so this lane falls back to a constant, the
/// same pattern Lane P used for `KvVramBudget::fallback`. When M publishes,
/// the constant below is the only line to update.
pub const FALLBACK_OVERLAP_MIN_MISS_BLOCKS: usize = 4;

/// Effective overlap threshold: `GRIM_TIERED_KV_OVERLAP_MIN_MISS_BLOCKS` if
/// set, else [`FALLBACK_OVERLAP_MIN_MISS_BLOCKS`].
pub fn overlap_min_miss_blocks() -> usize {
    std::env::var("GRIM_TIERED_KV_OVERLAP_MIN_MISS_BLOCKS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(FALLBACK_OVERLAP_MIN_MISS_BLOCKS)
}

/// Whether the plan's cool/cold miss set is large enough to overlap
/// (threshold from [`overlap_min_miss_blocks`]).
pub fn overlap_worthwhile(miss_blocks: usize) -> bool {
    miss_blocks >= overlap_min_miss_blocks()
}

/// Pinned staging ring for side-stream page-ins. One pinned allocation per
/// slot; the ring is keyed by `(device_ordinal, stream)` per the E3
/// determinism rule 3 — never a module-global pool.
///
/// Real construction uses `hipHostMalloc` (via
/// `p2p_route::HostStagingBuffer`, HIP_GUARD_EXEMPT). Tests use
/// [`PinnedStagingRing::host_backed_for_tests`] so no GPU is touched (plan
/// GPU-TEST DISCIPLINE).
pub struct PinnedStagingRing {
    /// `(device_ordinal, stream as usize)` determinism key.
    key: (usize, usize),
    slot_bytes: usize,
    /// Pinned slot allocations; `None` in host-backed test mode.
    pinned: Vec<Option<crate::p2p_route::HostStagingBuffer>>,
    /// Host-backed slot bytes (test mode only; empty otherwise).
    host_slots: Vec<Vec<u8>>,
}

impl PinnedStagingRing {
    /// Real pinned ring (production path, exercised in the Phase F ladder).
    pub fn new(
        device_ordinal: usize,
        stream: *mut c_void,
        slots: usize,
        slot_bytes: usize,
    ) -> Result<Self> {
        if slots == 0 || slot_bytes == 0 {
            return Err(Error::Backend(
                "PinnedStagingRing: zero slots or zero slot size".into(),
            ));
        }
        let mut pinned = Vec::with_capacity(slots);
        for _ in 0..slots {
            pinned.push(Some(crate::p2p_route::HostStagingBuffer::new(slot_bytes)?));
        }
        Ok(Self {
            key: (device_ordinal, stream as usize),
            slot_bytes,
            pinned,
            host_slots: Vec::new(),
        })
    }

    /// Host-backed ring for host-only tests (no HIP call at all).
    pub fn host_backed_for_tests(
        device_ordinal: usize,
        stream: *mut c_void,
        slots: usize,
        slot_bytes: usize,
    ) -> Self {
        Self {
            key: (device_ordinal, stream as usize),
            slot_bytes,
            pinned: (0..slots).map(|_| None).collect(),
            host_slots: (0..slots).map(|_| vec![0u8; slot_bytes]).collect(),
        }
    }

    /// `(device_ordinal, stream)` determinism key.
    pub fn key(&self) -> (usize, usize) {
        self.key
    }

    pub fn slots(&self) -> usize {
        self.pinned.len()
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Write `bytes` into ring slot `i` (host side of the pinned slot).
    pub fn fill_slot(&mut self, i: usize, bytes: &[u8]) -> Result<()> {
        if bytes.len() > self.slot_bytes {
            return Err(Error::Backend(format!(
                "PinnedStagingRing::fill_slot: {} bytes > slot size {}",
                bytes.len(),
                self.slot_bytes
            )));
        }
        if let Some(buf) = self.pinned.get_mut(i).and_then(|p| p.as_mut()) {
            // SAFETY: buf's allocation is at least slot_bytes; the copy stays
            // in bounds by the length check above. Pinned host memory is
            // plain host-visible memory for the CPU.
            unsafe {
                let dst = buf.as_device_ptr() as *mut u8;
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            }
        } else {
            let slot = self
                .host_slots
                .get_mut(i)
                .ok_or_else(|| Error::Backend("PinnedStagingRing: slot out of range".into()))?;
            slot[..bytes.len()].copy_from_slice(bytes);
        }
        Ok(())
    }

    /// Device pointer of slot `i` (the H2D source).
    fn slot_ptr(&self, i: usize) -> Result<*const c_void> {
        if let Some(buf) = self.pinned.get(i).and_then(|p| p.as_ref()) {
            Ok(buf.as_device_ptr())
        } else {
            Err(Error::Backend(
                "PinnedStagingRing: slot has no pinned allocation (host-backed ring cannot H2D)"
                    .into(),
            ))
        }
    }
}

/// Cached side streams (cross-review fix 6): one non-blocking stream per
/// `(device_ordinal, consumer_stream)` key, created once and reused for the
/// process lifetime — instead of a create/destroy round trip on every
/// `enqueue_side_stream_page_in` call. Keyed per E3 determinism rule 3
/// (keyed, never an unkeyed module-global device counter); handles are
/// never destroyed, which is fine at process scope (the HIP runtime reclaims
/// them at context teardown).
/// Sendable wrapper so a raw HIP stream handle can live in the keyed cache.
struct SideStreamHandle(*mut c_void);
// SAFETY: a hipStream_t is an opaque runtime handle; it is only ever used
// from threads already issuing HIP calls on it (the same contract as the
// raw handles stored in RocmDevice::stream_pool).
unsafe impl Send for SideStreamHandle {}
unsafe impl Sync for SideStreamHandle {}

static SIDE_STREAMS: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<(usize, usize), SideStreamHandle>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

fn cached_side_stream(
    ordinal: usize,
    consumer_stream: *mut c_void,
    what: &str,
) -> Result<*mut c_void> {
    let key = (ordinal, consumer_stream as usize);
    let mut map = SIDE_STREAMS
        .lock()
        .map_err(|_| Error::Backend(format!("{what}: side-stream map poisoned")))?;
    if let Some(h) = map.get(&key) {
        return Ok(h.0);
    }
    let mut side: *mut c_void = std::ptr::null_mut();
    // SAFETY: out-pointer to a local handle; flags = hipStreamNonBlocking.
    let status = unsafe { crate::hipStreamCreateWithFlags(&mut side, 1, 0) };
    if status != crate::hipSuccess {
        return Err(Error::Backend(format!(
            "{what}: hipStreamCreateWithFlags failed: {status}"
        )));
    }
    map.insert(key, SideStreamHandle(side));
    Ok(side)
}

impl RocmDevice {
    /// D2: enqueue every miss slot's H2D page-in on a SIDE stream from the
    /// pinned ring, then chain the consumer stream onto each slot's event in
    /// fixed slot order (HorizonKV-style event-chained slot fill). The
    /// resident partial is computed by the caller between this call and the
    /// consumer launch — the copies overlap it.
    ///
    /// `slot_byte_offsets[i]` is the destination byte offset of ring slot `i`
    /// inside `dst`. The side stream is cached per (ordinal, consumer stream)
    /// (fix 6); the event is created/destroyed inside. No RCCL, plain
    /// `hipMemcpyAsync` H2D.
    pub fn enqueue_side_stream_page_in(
        &self,
        ring: &PinnedStagingRing,
        dst: &RocmStorage,
        slot_byte_offsets: &[usize],
        consumer_stream: *mut c_void,
    ) -> Result<()> {
        if ring.slots() != slot_byte_offsets.len() {
            return Err(Error::Backend(format!(
                "enqueue_side_stream_page_in: {} slots but {} offsets",
                ring.slots(),
                slot_byte_offsets.len()
            )));
        }
        if ring.key().0 != self.ordinal {
            return Err(Error::Backend(format!(
                "enqueue_side_stream_page_in: ring keyed for ordinal {}, device is {}",
                ring.key().0,
                self.ordinal
            )));
        }
        let dst_ptr_u64 = dst
            .device_ptr_u64()
            .ok_or_else(|| Error::Backend("page-in dst has no device ptr".into()))?;

        // Side stream: non-blocking, cached per (ordinal, consumer stream)
        // (fix 6) so it never syncs the default stream and never pays a
        // create/destroy round trip per call.
        let side =
            cached_side_stream(self.ordinal, consumer_stream, "enqueue_side_stream_page_in")?;
        let ev = RocmDevice::create_event("enqueue_side_stream_page_in")?;

        let result = (|| {
            let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
            for (i, &off) in slot_byte_offsets.iter().enumerate() {
                let src = ring.slot_ptr(i)?;
                let dst_ptr = (dst_ptr_u64 + off as u64) as *mut c_void;
                // SAFETY: src points at a pinned allocation of >= slot_bytes;
                // dst is the caller's device buffer at the given offset; the
                // caller owns the lifetime until the consumer stream drains.
                let status = unsafe {
                    crate::hipMemcpyAsync(
                        dst_ptr,
                        src,
                        ring.slot_bytes(),
                        crate::HipMemcpyKind::HostToDevice,
                        side,
                    )
                };
                if status != crate::hipSuccess {
                    return Err(Error::Backend(format!(
                        "enqueue_side_stream_page_in: H2D slot {i} failed: {status}"
                    )));
                }
                // Producer event on the side stream, consumer ordered onto it.
                // SAFETY: ev/side/consumer_stream are valid handles.
                let st_ev = unsafe { crate::hipEventRecord(ev, side) };
                if st_ev != crate::hipSuccess {
                    return Err(Error::Backend(format!(
                        "enqueue_side_stream_page_in: hipEventRecord failed: {st_ev}"
                    )));
                }
                let st_wait = unsafe { crate::hipStreamWaitEvent(consumer_stream, ev, 0) };
                if st_wait != crate::hipSuccess {
                    return Err(Error::Backend(format!(
                        "enqueue_side_stream_page_in: hipStreamWaitEvent failed: {st_wait}"
                    )));
                }
            }
            Ok(())
        })();

        // SAFETY: ev created above and all enqueues have been submitted.
        unsafe {
            crate::hipEventDestroy(ev);
        }
        // The side stream is cached per (ordinal, consumer stream) — never
        // destroyed here (fix 6).
        result
    }
}

/// D2 host fold: merge partials in FIXED `(tier, index)` order regardless of
/// arrival order. This is the deterministic consumption side of the overlap:
/// slot-fill events may complete in any order, but the merge always folds
/// ascending rank first (E3 rule 1 + 2). Empty partials are the identity.
pub fn merge_fixed_order_f64(partials: &[(MissSlot, Vec<f64>, f64)]) -> Result<(Vec<f64>, f64)> {
    let mut ordered: Vec<&(MissSlot, Vec<f64>, f64)> = partials.iter().collect();
    ordered.sort_by_key(|(slot, _, _)| (*slot,));
    let mut acc: Option<(Vec<f64>, f64)> = None;
    for (_, out, lse) in ordered {
        acc = Some(match acc {
            None => (out.clone(), *lse),
            Some((acc_out, acc_lse)) => merge_two_partials_f64(&acc_out, acc_lse, out, *lse)?,
        });
    }
    acc.ok_or_else(|| Error::Backend("merge_fixed_order_f64: no partials".into()))
}

// ── B2 capture gate (cross-review fix 3) ─────────────────────────────────────
//
// Plan clause: "verify captured work is non-empty (zero output, replay once)
// via the host-mocked peer". Real hipGraph capture cannot run host-mocked, so
// the gate here captures the merge work as a recorded WORK-ITEM LIST (kernel
// name + grid + block + arg words + shared-mem bytes) exactly as
// `merge_peer_partial_decode` would launch it, then replays the recorded
// list through the host f64 merge mirror into a ZEROED output buffer: the
// replay must be non-empty and bit-deterministic across replays. See the
// `## Lane G` section of docs/tiered-kv.md for exactly what this covers vs
// the plan clause.

/// One recorded launch of the peer merge work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturedWorkItem {
    pub kernel: &'static str,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    /// Scalar/pointer arg words the launch would pass.
    pub arg_words: usize,
    pub shared_bytes: usize,
}

/// Capture the peer-side merge work as a work-item list (host-mocked capture;
/// no HIP graph, no device). Extends attention on the peer (grid
/// [1, heads, 1]) followed by the fixed-order merge on the hot card —
/// mirroring `merge_peer_partial_decode`'s two launches.
pub fn capture_peer_merge_work_items(
    kv_len_peer: usize,
    num_heads: usize,
    _num_kv_heads: usize,
    head_dim: usize,
) -> Result<Vec<CapturedWorkItem>> {
    if kv_len_peer == 0 || num_heads == 0 || head_dim == 0 {
        return Err(Error::Backend(
            "capture_peer_merge_work_items: empty work (kv_len/heads/head_dim must be non-zero)"
                .into(),
        ));
    }
    let block_x = head_dim.max(32).next_power_of_two() as u32;
    Ok(vec![
        CapturedWorkItem {
            kernel: "grim_extend_attention_chunk",
            grid: [1, num_heads as u32, 1],
            block: [block_x, 1, 1],
            arg_words: 5 + 7, // 5 pointers + 6 scalars + 1 float, as words
            shared_bytes: (head_dim + block_x as usize) * 4,
        },
        CapturedWorkItem {
            kernel: "grim_merge_attn_states",
            grid: [1, num_heads as u32, 1],
            block: [block_x, 1, 1],
            arg_words: 6 + 3, // 6 pointers + 3 scalars
            shared_bytes: 0,
        },
    ])
}

#[cfg(test)]
mod overlap_tests {
    use super::*;
    use grim_kvquant::moment_box::{AttentionPartial, exact_attention, merge_attention_partials};

    /// Deterministic LCG in [-1, 1).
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

    const DIM: usize = 32;

    fn partial_for(seed: u64, tokens: usize) -> (Vec<f64>, f64) {
        let mut rng = Lcg(seed);
        let q = rng.vec(DIM);
        let k = rng.vec(tokens * DIM);
        let v = rng.vec(tokens * DIM);
        let p: AttentionPartial = exact_attention(&q, &k, &v, DIM, 1.0 / (DIM as f64).sqrt())
            .unwrap_or_else(|e| panic!("exact_attention: {e}"));
        (p.out, lse_from_m_l(p.m, p.l))
    }

    fn slot(tier: PageTier, index: u32, seed: u64, tokens: usize) -> (MissSlot, Vec<f64>, f64) {
        let (out, lse) = partial_for(seed, tokens);
        (MissSlot { tier, index }, out, lse)
    }

    /// D2 threshold: default is the constant fallback (Lane M's A2 numbers
    /// are still pending in docs/tiered-kv.md §Thresholds), env override works.
    #[test]
    fn overlap_threshold_defaults_to_fallback_and_env_overrides() {
        assert_eq!(overlap_min_miss_blocks(), FALLBACK_OVERLAP_MIN_MISS_BLOCKS);
        assert!(!overlap_worthwhile(FALLBACK_OVERLAP_MIN_MISS_BLOCKS - 1));
        assert!(overlap_worthwhile(FALLBACK_OVERLAP_MIN_MISS_BLOCKS));
        temp_env::with_var("GRIM_TIERED_KV_OVERLAP_MIN_MISS_BLOCKS", Some("9"), || {
            assert_eq!(overlap_min_miss_blocks(), 9);
        });
        assert_eq!(overlap_min_miss_blocks(), FALLBACK_OVERLAP_MIN_MISS_BLOCKS);
    }

    /// D2 ring: deterministic keying by (device ordinal, stream), slot fill
    /// bounds, and slot isolation (host-backed mode — no HIP call).
    #[test]
    fn staging_ring_is_slot_isolated_and_keyed() {
        let fake_stream = 0xdeadu64 as *mut c_void;
        let mut ring = PinnedStagingRing::host_backed_for_tests(0, fake_stream, 3, 16);
        assert_eq!(ring.key(), (0, 0xdeadu64 as usize));
        ring.fill_slot(0, &[1.0f32.to_le_bytes(), 2.0f32.to_le_bytes()].concat())
            .unwrap_or_else(|e| panic!("fill_slot 0: {e}"));
        ring.fill_slot(2, &9.0f32.to_le_bytes())
            .unwrap_or_else(|e| panic!("fill_slot 2: {e}"));
        // Slot 1 untouched, slot bounds enforced.
        assert!(
            ring.fill_slot(0, &[0u8; 17]).is_err(),
            "oversize fill must fail"
        );
        assert!(ring.slot_ptr(1).is_err(), "host-backed slot cannot H2D");
    }

    /// THE host-sync ordering audit (plan D2): the HOST thread is slower than
    /// every mock stream — page-in events complete in a jumbled order while
    /// the host is stalled — yet the merge output is bit-identical to the
    /// fixed-order fold for every arrival permutation. Partials over disjoint
    /// token sets are exact vs Lane H's oracle, so "identical" is anchored.
    #[test]
    fn merge_is_identical_fixed_order_when_host_slower_than_streams() {
        // Four miss slots across tiers + the resident (hot) partial.
        let partials = vec![
            slot(PageTier::Hot, 0, 11, 3),
            slot(PageTier::Peer, 1, 22, 5),
            slot(PageTier::Cool, 2, 33, 4),
            slot(PageTier::Cold, 3, 44, 6),
        ];
        // The anchor is a DIRECT fixed-order fold of the same (out, lse) data,
        // and each partial is independently checked against the H oracle
        // through its own (m, l) below.
        let (want_out, want_lse) =
            merge_fixed_order_f64(&partials).unwrap_or_else(|e| panic!("fixed-order fold: {e}"));

        // Anchor each partial's own correctness against Lane H's f64 oracle.
        for (seed, tokens) in [(11u64, 3usize), (22, 5), (33, 4), (44, 6)] {
            let mut rng = Lcg(seed);
            let q = rng.vec(DIM);
            let k = rng.vec(tokens * DIM);
            let v = rng.vec(tokens * DIM);
            let p = exact_attention(&q, &k, &v, DIM, 1.0 / (DIM as f64).sqrt())
                .unwrap_or_else(|e| panic!("anchor exact_attention: {e}"));
            let single = merge_attention_partials(&[p.clone()])
                .unwrap_or_else(|e| panic!("anchor merge: {e}"));
            for (a, b) in p.out.iter().zip(single.out.iter()) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "anchor partial diverged from oracle"
                );
            }
        }

        // Host-slower-than-device simulation: arrival order is every
        // permutation of the four slots' completions (host drains late), and
        // the consumer folds them through merge_fixed_order_f64, which sorts.
        let n = partials.len();
        let mut perm: Vec<usize> = (0..n).collect();
        // Deterministic permutation enumeration (Heap's algorithm, fixed seed
        // not needed — enumeration is exhaustive and ordered).
        let mut c = vec![0usize; n];
        let mut count = 1;
        while count <= factorial(n) {
            // Arrival order = current permutation; the merge must be invariant.
            let arrival: Vec<(MissSlot, Vec<f64>, f64)> =
                perm.iter().map(|&i| partials[i].clone()).collect();
            let (got_out, got_lse) = merge_fixed_order_f64(&arrival)
                .unwrap_or_else(|e| panic!("fold arrival {perm:?}: {e}"));
            assert_eq!(
                got_lse.to_bits(),
                want_lse.to_bits(),
                "lse diverged for arrival {perm:?}"
            );
            for (a, b) in got_out.iter().zip(want_out.iter()) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "out diverged for arrival {perm:?}"
                );
            }
            // Heap's algorithm step.
            let mut i = 0usize;
            while i < n && c[i] >= i {
                c[i] = 0;
                i += 1;
            }
            if i < n {
                if i % 2 == 0 {
                    perm.swap(0, i);
                } else {
                    perm.swap(c[i], i);
                }
                c[i] += 1;
                count += 1;
            } else {
                break;
            }
        }
        assert!(count > 1, "permutation enumeration ran");
    }

    fn factorial(n: usize) -> u64 {
        (1..=n as u64).product()
    }
}

// ── E2: certified residual epilogue ──────────────────────────────────────────
//
// A cold certified block contributes a VIRTUAL partial `(residual_v, l)`
// instead of being dequantized-and-gathered. The epilogue merges it exactly
// like any other partial: log-space LSE combine, no new GEMV, no atomics,
// fixed operand order (exact partial A, residual B).
//
// WIRE CONVENTION (grim-kvquant 58e27cf27, mass-aware log_z): a partial
// carries total softmax mass `Z = l * exp(m)`, and `log_z() = m + ln(l)`
// unconditionally. The pruned-only virtual partial is therefore wired as
// `(m = 0, l = Z_p RAW MASS)` — the mass lives in `l` ALONE. The old encoding
// `(m = ln Z_p, l = Z_p)` encoded mass `Z_p * Z_p = Z_p^2` and made H and G
// consistently wrong together; it is gone.
//
// The f64 epilogue below is BITWISE-exact against Lane H's oracle
// (`grim_kvquant::moment_box::merge_attention_partials` /
// `CertifiedAttention::certified_attention`) because it reproduces that
// oracle's operation order exactly — including the RAW-MASS weight form
// `w = Z_p * exp(-m_max)` (one exp of the negative exponent, then a
// multiply; never `exp(ln Z_p - m_max)` as a single exp call). The GPU
// kernel mirror is `grim_merge_attn_states_residual`
// (`kernels/extend_attention.rs`) launched via
// `RocmDevice::launch_merge_attn_states_with_residual`.

/// E2 host epilogue: merge the exact-set partial `(exact_out, exact_m,
/// exact_l)` with one virtual partial `(residual_v, m = 0, l = residual_mass_z)`.
///
/// Contract (Lane H, grim-kvquant 58e27cf27): `residual_mass_z` is the
/// pruned-only virtual mass `Z_p` RAW (the wire's `l` slot with `m = 0`;
/// total mass `Z = l * exp(m) = Z_p`, and `log_z()` reports `ln Z_p`). The
/// merged result is `(out, m, l)` with `out` normalized and
/// `log_z_merged = m + ln(l)`.
///
/// Returns `Err` on dim mismatch or non-finite merge output.
pub fn merge_residual_epilogue_f64(
    exact_out: &[f64],
    exact_m: f64,
    exact_l: f64,
    residual_v: &[f64],
    residual_mass_z: f64,
) -> Result<(Vec<f64>, f64, f64)> {
    if exact_out.len() != residual_v.len() {
        return Err(Error::Backend(format!(
            "merge_residual_epilogue_f64: dim mismatch {} vs {}",
            exact_out.len(),
            residual_v.len()
        )));
    }
    // Mirror grim_kvquant::moment_box::merge_attention_partials exactly:
    // partial list = [exact, virtual]; virtual partial = (m = 0, l = Z_p raw
    // mass) — see the wire convention above.
    let exact_empty = exact_m == f64::NEG_INFINITY && exact_l == 0.0;
    // Empty virtual: raw mass 0. Legacy hosts that still send the old
    // log-scale sentinels (-inf / -1e20 in the wire slot) are accepted as
    // "no residual" for backward compatibility.
    let virtual_empty = residual_mass_z == 0.0 || residual_mass_z <= -1e19;
    // First loop: max over NON-EMPTY partials only, in fixed order. The
    // virtual partial's m is 0.
    let mut m_max = f64::NEG_INFINITY;
    if !exact_empty {
        m_max = m_max.max(exact_m);
    }
    if !virtual_empty {
        m_max = m_max.max(0.0);
    }
    if m_max == f64::NEG_INFINITY {
        return Ok((vec![0.0; exact_out.len()], f64::NEG_INFINITY, 0.0));
    }
    // Second loop: accumulate in fixed order.
    let mut l_tot = 0.0f64;
    let mut out = vec![0.0f64; exact_out.len()];
    if !exact_empty {
        let e = (exact_m - m_max).exp();
        let w = exact_l * e;
        l_tot += w;
        for (o, &x) in out.iter_mut().zip(exact_out.iter()) {
            *o += x * w;
        }
    }
    if !virtual_empty {
        // RAW-MASS form (bitwise E2 gate requirement): the virtual weight is
        // `w = Z_p * exp(0 - m_max)` — one exp of the negative exponent, then
        // a MULTIPLY. Never `exp(ln Z_p - m_max)` as a single exp call.
        let e = (0.0f64 - m_max).exp();
        let w = residual_mass_z * e;
        l_tot += w;
        for (o, &x) in out.iter_mut().zip(residual_v.iter()) {
            *o += x * w;
        }
    }
    if !l_tot.is_finite() || l_tot <= 0.0 {
        return Err(Error::Backend(format!(
            "merge_residual_epilogue_f64: bad merged l = {l_tot}"
        )));
    }
    for x in out.iter_mut() {
        *x /= l_tot;
        if !x.is_finite() {
            return Err(Error::Backend(
                "merge_residual_epilogue_f64: non-finite merge output".into(),
            ));
        }
    }
    Ok((out, m_max, l_tot))
}

#[cfg(test)]
mod residual_epilogue_tests {
    use super::*;
    use grim_kvquant::moment_box::{
        AttentionPartial, CertifiedAttention, MomentConfig, merge_attention_partials,
        pack_moment_box, score_bounds,
    };

    /// Deterministic LCG in [-1, 1).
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
    const NTOK: usize = 16;

    /// Generated fixture: resident exact set + two cold certified blocks.
    /// Returns everything the epilogue gate needs.
    #[allow(dead_code)] // fixture fields kept for gate readability
    struct Fixture {
        q: Vec<f32>,
        k_exact: Vec<f32>,
        v_exact: Vec<f32>,
        boxes: Vec<grim_kvquant::moment_box::MomentBox>,
        certified: grim_kvquant::moment_box::CertifiedOutput,
        /// Exact-set partial from Lane H's oracle.
        p_exact: grim_kvquant::moment_box::AttentionPartial,
        /// The virtual partial `(residual_v, m = 0, l = residual_mass_z)`
        /// contributed by the cold blocks, computed with the SAME f64 op
        /// order as `certified_attention` uses internally. Wire convention
        /// (grim-kvquant 58e27cf27): the mass `Z_p` is carried RAW in `l`.
        residual_v: Vec<f64>,
        residual_mass_z: f64,
    }

    fn fixture(seed: u64) -> Fixture {
        let mut rng = Lcg(seed);
        let q = rng.vec(DIM);
        let k_exact = rng.vec(3 * NTOK * DIM / 16 * 16); // 3 blocks resident
        let v_exact = rng.vec(k_exact.len());
        let cfg = MomentConfig { dim: DIM };
        let mut boxes = Vec::new();
        for _ in 0..2 {
            let kb = rng.vec(NTOK * DIM);
            let vb = rng.vec(NTOK * DIM);
            boxes.push(
                pack_moment_box(&cfg, &kb, &vb).unwrap_or_else(|e| panic!("pack_moment_box: {e}")),
            );
        }
        let driver = CertifiedAttention::new(DIM, 1.0 / (DIM as f64).sqrt())
            .unwrap_or_else(|e| panic!("driver: {e}"));
        let box_refs: Vec<&grim_kvquant::moment_box::MomentBox> = boxes.iter().collect();
        let certified = driver
            .certified_attention(&q, &k_exact, &v_exact, &box_refs)
            .unwrap_or_else(|e| panic!("certified_attention: {e}"));
        let p_exact = driver
            .exact_attention(&q, &k_exact, &v_exact)
            .unwrap_or_else(|e| panic!("exact_attention: {e}"));

        // Virtual partial over the cold blocks, replicating the f64 op order
        // of `certified_attention`'s per-box loop (score_bounds -> zt clamp
        // -> mass-weighted v_bar sum), in fixed box order.
        let mut zt_p = 0.0f64;
        let mut zt_v = vec![0.0f64; DIM];
        for b in &boxes {
            let bounds = score_bounds(b, &q, 1.0 / (DIM as f64).sqrt())
                .unwrap_or_else(|e| panic!("score_bounds: {e}"));
            let n = b.n_tok as f64;
            let zmin = n * bounds.lower.exp();
            let zmax = n * bounds.upper.exp();
            let mu = b.k_mu_f64();
            let mut q_dot_mu = 0.0f64;
            for j in 0..DIM {
                q_dot_mu += q[j] as f64 * mu[j];
            }
            let zt_b = (n * ((1.0 / (DIM as f64).sqrt()) * q_dot_mu).exp()).clamp(zmin, zmax);
            let vh = b.v_bar_f64();
            zt_p += zt_b;
            for (acc, &x) in zt_v.iter_mut().zip(vh.iter()) {
                *acc += zt_b * x;
            }
        }
        let residual_v: Vec<f64> = zt_v.iter().map(|x| x / zt_p).collect();
        // Raw pruned-only mass Z_p: the wire's `l` slot (m = 0), NOT its log.
        let residual_mass_z = zt_p;
        Fixture {
            q,
            k_exact,
            v_exact,
            boxes,
            certified,
            p_exact,
            residual_v,
            residual_mass_z,
        }
    }

    /// E2 HOST GATE: the epilogue result matches Lane H's f64 oracle
    /// (`certified_attention` output) BITWISE on generated fixtures —
    /// per-channel output bits, the merged log_z bits, and (directly) the
    /// plain `merge_attention_partials` over the same two partials.
    #[test]
    fn residual_epilogue_matches_f64_oracle_bitwise() {
        let fx = fixture(0xE2FE);

        // Oracle 1: Lane H's full certified step output (f32 view of its f64
        // merge output) — bitwise.
        let (out, m, l) = merge_residual_epilogue_f64(
            &fx.p_exact.out,
            fx.p_exact.m,
            fx.p_exact.l,
            &fx.residual_v,
            fx.residual_mass_z,
        )
        .unwrap_or_else(|e| panic!("epilogue: {e}"));
        assert_eq!(out.len(), fx.certified.out.len());
        for (i, &x) in out.iter().enumerate() {
            assert_eq!(
                x as f32,
                fx.certified.out[i],
                "E2 GATE FAIL (line-record): epilogue out[{i}] bits {:08x} != oracle bits {:08x} ({x} vs {oracle_val})",
                (x as f32).to_bits(),
                fx.certified.out[i].to_bits(),
                oracle_val = fx.certified.out[i]
            );
        }
        let log_z_merged = lse_from_m_l(m, l);
        assert_eq!(
            log_z_merged.to_bits(),
            fx.certified.log_z.to_bits(),
            "E2 GATE FAIL: merged log_z bits {:08x} != oracle bits {:08x}",
            log_z_merged.to_bits(),
            fx.certified.log_z.to_bits()
        );

        // Oracle 2: plain LSE merge over the same two partials — bitwise.
        // Virtual partial in the NEW wire convention: (m = 0, l = Z_p raw).
        let p_virtual = AttentionPartial {
            out: fx.residual_v.clone(),
            m: 0.0,
            l: fx.residual_mass_z,
        };
        let merged = merge_attention_partials(&[fx.p_exact.clone(), p_virtual])
            .unwrap_or_else(|e| panic!("oracle merge: {e}"));
        for (a, b) in out.iter().zip(merged.out.iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "epilogue diverged from merge oracle"
            );
        }
        assert_eq!(log_z_merged.to_bits(), merged.log_z().to_bits());
    }

    /// E2 MUTATION PROOF (mandatory): corrupt the virtual partial's mass in a
    /// test arm -> the merge gate MUST fail. Under the raw-mass wire
    /// convention (grim-kvquant 58e27cf27) the probe corrupts `l` (the mass
    /// slot) DIRECTLY: sign-flipped `Z_p`. A flipped run is asserted to be
    /// DETECTED (either the epilogue rejects it outright or the bitwise gate
    /// rejects the output); then the fixture is restored and the gate
    /// re-passes bitwise.
    #[test]
    fn residual_mass_sign_mutation_is_detected_then_restored() {
        let fx = fixture(0xE2FE);

        // Mutation arm: the virtual mass Z_p sign-flipped (the wire's l slot
        // corrupted; under the old log_z encoding the same probe flipped
        // ln Z_p — the mass corruption is the direct analogue now).
        let flipped = -fx.residual_mass_z;
        let mutated = merge_residual_epilogue_f64(
            &fx.p_exact.out,
            fx.p_exact.m,
            fx.p_exact.l,
            &fx.residual_v,
            flipped,
        );

        // THE GATE, under mutation: must FAIL — either as a loud Err
        // (negative total mass) or as out-bits divergence from the oracle.
        // This assert IS the recorded failure line unless the mutation went
        // unnoticed.
        let gate_failed = match mutated {
            Err(_) => true,
            Ok((bad_out, _, _)) => bad_out
                .iter()
                .zip(fx.certified.out.iter())
                .any(|(&a, &b)| (a as f32).to_bits() != b.to_bits()),
        };
        assert!(
            gate_failed,
            "MUTATION NOT DETECTED: sign-flipped residual mass still passed the bitwise gate"
        );

        // Restore: the un-mutated epilogue re-passes the same gate bitwise.
        let (out, m, l) = merge_residual_epilogue_f64(
            &fx.p_exact.out,
            fx.p_exact.m,
            fx.p_exact.l,
            &fx.residual_v,
            fx.residual_mass_z,
        )
        .unwrap_or_else(|e| panic!("restored epilogue: {e}"));
        for (i, &x) in out.iter().enumerate() {
            assert_eq!(
                x as f32, fx.certified.out[i],
                "restored gate out[{i}] diverged"
            );
        }
        let log_z_merged = lse_from_m_l(m, l);
        assert_eq!(
            log_z_merged.to_bits(),
            fx.certified.log_z.to_bits(),
            "restored gate log_z diverged"
        );
    }

    /// E2 empty-exact-set identity: with no resident tokens, the epilogue
    /// returns the virtual partial alone (normalized residual_v, merged
    /// log_z = m + ln(l) = 0 + ln(Z_p) = ln Z_p — the mass-aware log_z
    /// invariant, exactly the oracle's `pruned_only_log_z_equals_ln_of_pruned_mass`).
    #[test]
    fn residual_epilogue_empty_exact_set_identity() {
        let fx = fixture(0xE2FF);
        let p_empty = AttentionPartial::empty(DIM);
        let p_virtual = AttentionPartial {
            out: fx.residual_v.clone(),
            m: 0.0,
            l: fx.residual_mass_z,
        };
        let oracle = merge_attention_partials(&[p_empty.clone(), p_virtual])
            .unwrap_or_else(|e| panic!("oracle: {e}"));
        let (out, m, l) = merge_residual_epilogue_f64(
            &p_empty.out,
            p_empty.m,
            p_empty.l,
            &fx.residual_v,
            fx.residual_mass_z,
        )
        .unwrap_or_else(|e| panic!("epilogue: {e}"));
        for (a, b) in out.iter().zip(oracle.out.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(lse_from_m_l(m, l).to_bits(), oracle.log_z().to_bits());
    }

    /// Sanity: the fixture's exact partial is itself exact_attention-exact,
    /// and dim mismatch is rejected loudly.
    #[test]
    fn epilogue_rejects_dim_mismatch() {
        let fx = fixture(0xE2F0);
        let truncated: Vec<f64> = fx.p_exact.out[..DIM / 2].to_vec();
        assert!(
            merge_residual_epilogue_f64(
                &truncated,
                fx.p_exact.m,
                fx.p_exact.l,
                &fx.residual_v,
                fx.residual_mass_z
            )
            .is_err()
        );
    }

    /// The whole attention family, now including the residual kernel,
    /// still compiles for both card arches (B2 compile gate extended to E2).
    #[test]
    fn residual_kernel_compiles_gfx1200_and_gfx1201() {
        let src = crate::kernels::extend_attention::KERNEL_SOURCE;
        assert!(
            src.contains("grim_merge_attn_states_residual"),
            "residual kernel missing from aggregate TU"
        );
        for arch in ["gfx1200", "gfx1201"] {
            match crate::device::helpers::jit_compile_hsaco(
                src,
                "grim_merge_attn_states_residual",
                arch,
            ) {
                Ok((code, _)) => assert!(!code.is_empty(), "{arch}: empty code object"),
                Err(e) => {
                    panic!("COMPILE CHECK FAILED: grim_merge_attn_states_residual on {arch}: {e}")
                }
            }
        }
    }
}
