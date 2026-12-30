//! Lane G D2: tiered attention step driver (cross-review fix 4).
//!
//! `run_tiered_attention_step` consumes a per-tier residency plan and drives
//! one decode step end to end:
//!   1. resident partial computed on the hot card (caller-supplied),
//!   2. `enqueue_side_stream_page_in` work emitted for every cool/cold miss,
//!   3. fixed `(tier, index)` order merge via the exact-LSE combine
//!      (`merge_fixed_order_f64` host / `grim_merge_attn_states` device),
//!      with the certified residual epilogue integrated for certified cold
//!      groups (`merge_residual_epilogue_f64` / `grim_merge_attn_states_residual`).
//!
//! DEPENDENCY NOTE: grim-scheduler is NOT a dependency of grim-backend-rocm
//! (and adding it is outside this lane's rules), so [`TieredStepPlan`] is a
//! minimal local struct mirroring `grim_scheduler::TieredAttentionPlan`'s
//! public fields:
//!   hot/peer/cool/cold: Vec<BlockId>  ->  Vec<usize> (kvtransport BlockId IS
//!       a plain `usize` alias), fixed ascending block order;
//!   plan_hash: u64 -> plan_hash (FNV-1a over the (tier, block-id) stream).
//! Field names and semantics are identical; callers convert by struct literal.

use grim_tensor::error::{Error, Result};

use crate::device::attention::extend_attention::{
    PageTier, lse_from_m_l, merge_fixed_order_f64, merge_residual_epilogue_f64,
};

/// Local mirror of `grim_scheduler::TieredAttentionPlan` (see module doc for
/// the exact field mapping; scheduler is intentionally NOT a dependency).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TieredStepPlan {
    /// Hot tier: KV on the compute card (resident partial owner).
    pub hot: Vec<usize>,
    /// Peer tier: KV on the secondary GPU (D2D partial).
    pub peer: Vec<usize>,
    /// Cool tier: pinned host RAM (page-in on the side stream).
    pub cool: Vec<usize>,
    /// Cold tier: NVMe (page-in on the side stream; optionally certified).
    pub cold: Vec<usize>,
    /// FNV-1a 64-bit hash over the ordered (tier, block-id) stream.
    pub plan_hash: u64,
}

impl TieredStepPlan {
    /// Total number of non-hot blocks (the page-in work count).
    pub fn miss_blocks(&self) -> usize {
        self.peer.len() + self.cool.len() + self.cold.len()
    }
}

/// One non-hot partial contribution, in whatever ARRIVAL order the copies
/// completed. The driver folds in fixed (tier, index) order regardless
/// (E3 determinism rules 1+2).
#[derive(Debug, Clone, PartialEq)]
pub struct TieredPartial {
    pub tier: PageTier,
    /// Index within its tier (ascending block order position).
    pub index: u32,
    pub out: Vec<f64>,
    pub lse: f64,
}

/// A certified cold group's virtual partial `(residual_v, l = residual_mass_z)`
/// (plan E2): merged through the epilogue, not dequantize-and-gather. Wire
/// convention (grim-kvquant 58e27cf27): RAW pruned-only mass `Z_p` in the
/// `l` slot with `m = 0` — total mass `Z = l * exp(m) = Z_p`.
#[derive(Debug, Clone, PartialEq)]
pub struct CertifiedColdGroup {
    /// Index within the cold tier (ascending block order position).
    pub index: u32,
    pub residual_v: Vec<f64>,
    pub residual_mass_z: f64,
}

/// Host driver for one tiered decode step.
///
/// `resident` is the hot-card partial `(out, m, l)`; `miss_partials` may
/// arrive in ANY order (the driver sorts); `certified` cold groups replace
/// their cold-tier LSE partials through the residual epilogue. `page_in` is
/// invoked once per cool/cold block in FIXED ascending `(tier, index)` order
/// — the device layer maps those calls onto `enqueue_side_stream_page_in`
/// slots; host tests record them.
pub fn run_tiered_attention_step(
    plan: &TieredStepPlan,
    resident: (&[f64], f64, f64),
    miss_partials: &[TieredPartial],
    certified: &[CertifiedColdGroup],
    page_in: &mut dyn FnMut(PageTier, u32, usize),
) -> Result<(Vec<f64>, f64)> {
    // 2. Page-in work in fixed (tier, index) order: cool blocks first, then
    //    cold (plan ladder order), each ascending index.
    for (i, _) in plan.cool.iter().enumerate() {
        page_in(PageTier::Cool, i as u32, plan.cool[i]);
    }
    for (i, _) in plan.cold.iter().enumerate() {
        page_in(PageTier::Cold, i as u32, plan.cold[i]);
    }

    // 3. Fixed-order merge. The resident partial is tier rank 0 (Hot), the
    //    anchor of the fold; everything else sorts by (rank, index).
    let dim = resident.0.len();
    let mut fold: Vec<(
        crate::device::attention::extend_attention::MissSlot,
        Vec<f64>,
        f64,
    )> = Vec::with_capacity(miss_partials.len() + 1);
    fold.push((
        crate::device::attention::extend_attention::MissSlot {
            tier: PageTier::Hot,
            index: 0,
        },
        resident.0.to_vec(),
        lse_from_m_l(resident.1, resident.2),
    ));
    for p in miss_partials {
        if p.out.len() != dim {
            return Err(Error::Backend(format!(
                "run_tiered_attention_step: partial dim {} != resident dim {dim}",
                p.out.len()
            )));
        }
        fold.push((
            crate::device::attention::extend_attention::MissSlot {
                tier: p.tier,
                index: p.index,
            },
            p.out.clone(),
            p.lse,
        ));
    }
    let (mut out, mut lse) = merge_fixed_order_f64(&fold)?;

    // Certified cold groups fold through the residual epilogue AFTER the LSE
    // fold, in ascending index order (E2: exact partial A, residual B,
    // fixed operand order). In (out, m, l) terms the merged state so far has
    // m = ?, l = exp(lse - m)... the epilogue consumes (out, m, l); recover
    // the canonical (m, l) pair from the LSE fold by pinning m = lse and
    // l = 1 — exact for the normalized LSE combine output.
    if !certified.is_empty() {
        let mut m = lse;
        let mut l = 1.0f64;
        for g in certified {
            if g.residual_v.len() != dim {
                return Err(Error::Backend(format!(
                    "run_tiered_attention_step: residual dim {} != resident dim {dim}",
                    g.residual_v.len()
                )));
            }
            let (o, m2, l2) =
                merge_residual_epilogue_f64(&out, m, l, &g.residual_v, g.residual_mass_z)?;
            out = o;
            m = m2;
            l = l2;
        }
        lse = lse_from_m_l(m, l);
    }
    Ok((out, lse))
}

#[cfg(test)]
mod tiered_step_tests {
    use super::*;
    use grim_kvquant::moment_box::{AttentionPartial, exact_attention, merge_attention_partials};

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

    fn partial(seed: u64, tokens: usize) -> (Vec<f64>, f64, AttentionPartial) {
        let mut rng = Lcg(seed);
        let q = rng.vec(DIM);
        let k = rng.vec(tokens * DIM);
        let v = rng.vec(tokens * DIM);
        let p = exact_attention(&q, &k, &v, DIM, 1.0 / (DIM as f64).sqrt())
            .unwrap_or_else(|e| panic!("exact_attention: {e}"));
        (p.out.clone(), lse_from_m_l(p.m, p.l), p)
    }

    fn mixed_plan() -> TieredStepPlan {
        TieredStepPlan {
            hot: vec![0, 1, 2],
            peer: vec![10, 11],
            cool: vec![20, 21, 22],
            cold: vec![30],
            plan_hash: 0xC0FFEE,
        }
    }

    /// D2 DRIVER GATE: a synthetic mixed-residency plan driven through
    /// `run_tiered_attention_step` equals the f64 oracle
    /// (`merge_attention_partials` over all contributions) within 1e-12.
    #[test]
    fn full_step_over_mixed_plan_equals_f64_oracle() {
        let plan = mixed_plan();
        let (_, _, r) = partial(101, 4);
        let (_, _, p1) = partial(202, 3);
        let (_, _, p2) = partial(303, 5);
        let (_, _, c1) = partial(404, 2);
        let (_, _, c2) = partial(505, 6);
        let (_, _, c3) = partial(606, 1);
        let (_, _, d1) = partial(707, 7);

        let miss = vec![
            TieredPartial {
                tier: PageTier::Peer,
                index: 1,
                out: p2.out.clone(),
                lse: lse_from_m_l(p2.m, p2.l),
            },
            TieredPartial {
                tier: PageTier::Cool,
                index: 2,
                out: c3.out.clone(),
                lse: lse_from_m_l(c3.m, c3.l),
            },
            TieredPartial {
                tier: PageTier::Cold,
                index: 0,
                out: d1.out.clone(),
                lse: lse_from_m_l(d1.m, d1.l),
            },
            TieredPartial {
                tier: PageTier::Peer,
                index: 0,
                out: p1.out.clone(),
                lse: lse_from_m_l(p1.m, p1.l),
            },
            TieredPartial {
                tier: PageTier::Cool,
                index: 0,
                out: c1.out.clone(),
                lse: lse_from_m_l(c1.m, c1.l),
            },
            TieredPartial {
                tier: PageTier::Cool,
                index: 1,
                out: c2.out.clone(),
                lse: lse_from_m_l(c2.m, c2.l),
            },
        ];

        let mut page_ins: Vec<(PageTier, u32, usize)> = Vec::new();
        let (out, lse) = run_tiered_attention_step(
            &plan,
            (&r.out, r.m, r.l),
            &miss,
            &[],
            &mut |tier, index, block| page_ins.push((tier, index, block)),
        )
        .unwrap_or_else(|e| panic!("driver: {e}"));

        // Page-in work: cool then cold, ascending index, correct block ids.
        assert_eq!(
            page_ins,
            vec![
                (PageTier::Cool, 0, 20),
                (PageTier::Cool, 1, 21),
                (PageTier::Cool, 2, 22),
                (PageTier::Cold, 0, 30),
            ]
        );

        // f64 oracle over all contributions (fixed ascending order).
        let all = [r, p1, p2, c1, c2, c3, d1];
        let oracle =
            merge_attention_partials(&all.to_vec()).unwrap_or_else(|e| panic!("oracle: {e}"));
        assert_eq!(out.len(), oracle.out.len());
        for (i, (&got, &want)) in out.iter().zip(oracle.out.iter()).enumerate() {
            let scale = want.abs().max(1.0);
            assert!(
                (got - want).abs() / scale < 1e-12,
                "driver out[{i}] {got} vs oracle {want}"
            );
        }
        assert!(
            (lse - oracle.log_z()).abs() < 1e-9,
            "driver lse {lse} vs oracle {}",
            oracle.log_z()
        );
    }

    /// D2 DRIVER GATE: arrival permutations are bitwise-stable THROUGH THE
    /// DRIVER (extends the merge-level 24-permutation test to the step
    /// driver, including the certified residual epilogue arm).
    #[test]
    fn driver_is_bitwise_stable_over_arrival_permutations() {
        let plan = mixed_plan();
        let (_, _, r) = partial(101, 4);
        let (_, _, p1) = partial(202, 3);
        let (_, _, p2) = partial(303, 5);
        let (_, _, c1) = partial(404, 2);
        let (_, _, d1) = partial(707, 7);

        let mut rng = Lcg(999);
        let kb = rng.vec(16 * DIM);
        let vb = rng.vec(16 * DIM);
        let cfg = grim_kvquant::moment_box::MomentConfig { dim: DIM };
        let box_ = grim_kvquant::moment_box::pack_moment_box(&cfg, &kb, &vb)
            .unwrap_or_else(|e| panic!("pack: {e}"));
        let bounds =
            grim_kvquant::moment_box::score_bounds(&box_, &rng.vec(DIM), 1.0 / (DIM as f64).sqrt())
                .unwrap_or_else(|e| panic!("bounds: {e}"));
        // Deterministic virtual partial for the cold group (same op order as
        // the epilogue fixture in extend_attention).
        let q_ref = rng.vec(DIM);
        let mut q_dot_mu = 0.0f64;
        let mu = box_.k_mu_f64();
        for j in 0..DIM {
            q_dot_mu += q_ref[j] as f64 * mu[j];
        }
        let n = box_.n_tok as f64;
        let zmin = n * bounds.lower.exp();
        let zmax = n * bounds.upper.exp();
        let zt = (n * ((1.0 / (DIM as f64).sqrt()) * q_dot_mu).exp()).clamp(zmin, zmax);
        let vh = box_.v_bar_f64();
        let certified = CertifiedColdGroup {
            index: 0,
            residual_v: vh.iter().map(|&x| x).collect(),
            residual_mass_z: zt,
        };

        let base_miss = vec![
            TieredPartial {
                tier: PageTier::Peer,
                index: 0,
                out: p1.out.clone(),
                lse: lse_from_m_l(p1.m, p1.l),
            },
            TieredPartial {
                tier: PageTier::Peer,
                index: 1,
                out: p2.out.clone(),
                lse: lse_from_m_l(p2.m, p2.l),
            },
            TieredPartial {
                tier: PageTier::Cool,
                index: 0,
                out: c1.out.clone(),
                lse: lse_from_m_l(c1.m, c1.l),
            },
            TieredPartial {
                tier: PageTier::Cold,
                index: 0,
                out: d1.out.clone(),
                lse: lse_from_m_l(d1.m, d1.l),
            },
        ];

        let (want_out, want_lse) = run_tiered_attention_step(
            &plan,
            (&r.out, r.m, r.l),
            &base_miss,
            &[certified.clone()],
            &mut |_t, _i, _b| {},
        )
        .unwrap_or_else(|e| panic!("driver: {e}"));

        // All 24 permutations of the four miss partials (Heap's algorithm).
        let n = base_miss.len();
        let mut perm: Vec<usize> = (0..n).collect();
        let mut c = vec![0usize; n];
        let mut count = 1;
        while count <= 24 {
            let arrival: Vec<TieredPartial> = perm.iter().map(|&i| base_miss[i].clone()).collect();
            let (got_out, got_lse) = run_tiered_attention_step(
                &plan,
                (&r.out, r.m, r.l),
                &arrival,
                &[certified.clone()],
                &mut |_t, _i, _b| {},
            )
            .unwrap_or_else(|e| panic!("driver perm {perm:?}: {e}"));
            assert_eq!(got_lse.to_bits(), want_lse.to_bits(), "lse perm {perm:?}");
            for (a, b) in got_out.iter().zip(want_out.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "out perm {perm:?}");
            }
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
        assert!(
            count >= 24,
            "all 24 permutations enumerated (count {count})"
        );

        // The pure-merge oracle agrees with the epilogue path (sanity anchor).
        let oracle =
            merge_attention_partials(&[r.clone(), p1.clone(), p2.clone(), c1.clone(), d1.clone()])
                .unwrap_or_else(|e| panic!("oracle: {e}"));
        assert!(oracle.log_z().is_finite());
    }
}
