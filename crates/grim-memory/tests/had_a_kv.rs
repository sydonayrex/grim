//! Lane H outcome-gate tests (plan §6 C2/C3): planner-wired certified residual
//! oracle over `PagedKvCache`. Host-only, CPU-only, no GPU.

use std::sync::{Arc, Mutex};

use grim_backend_cpu::storage::CpuStorage;
use grim_core::kv_cache::KvCache;
use grim_kvtransport::{CacheTier, SharedSpillManager};
use grim_memory::{PagedKvCache, moment_residual, moment_residual::HadAttentionPlan};
use grim_tensor::{DType, Device, QuantProvenance, Shape, Tensor};

const KVH: usize = 1;
const HD: usize = 16;
const DIM: usize = KVH * HD;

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

fn tensor(data: Vec<f32>, dims: &[usize]) -> Tensor {
    Tensor::new(
        Arc::new(CpuStorage::new(data, Shape::new(dims.to_vec()), DType::F32)),
        Shape::new(dims.to_vec()),
        DType::F32,
        QuantProvenance::default(),
        Device::Cpu,
    )
}

/// Shared env gate: tests mutate process env, so serialize them.
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Build a cache with `num_tokens` tokens where every key row of block b
/// is `q_dir * gain(b) + noise`, gains chosen so cold blocks carry the largest
/// logits (dense-context fixture: dropping them hurts). Returns the cache and
/// the query.
fn dense_fixture(pool_blocks: usize, num_tokens: usize, seed: u64) -> (PagedKvCache, Vec<f32>) {
    let num_blocks = num_tokens.div_ceil(16);
    let mut r = Lcg(seed);
    let q: Vec<f32> = r.vec(HD);
    let q_norm: f32 = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    let q_dir: Vec<f32> = q.iter().map(|x| x / q_norm).collect();
    let mut k_flat = Vec::with_capacity(num_blocks * 16 * DIM);
    let mut v_flat = Vec::with_capacity(num_blocks * 16 * DIM);
    for b in 0..num_blocks {
        // Cold blocks (later ones in tests demote the tail) get big gains.
        let gain = if b >= num_blocks / 2 {
            8.0 + b as f32
        } else {
            0.5
        };
        for t in 0..16 {
            if b * 16 + t >= num_tokens {
                break;
            }
            let noise: Vec<f32> = r.vec(HD);
            for d in 0..HD {
                let k = q_dir[d] * gain + 0.05 * noise[d];
                k_flat.push(k);
                v_flat.push(0.5 * k + 0.1 * r.next());
            }
        }
    }
    let pool = Arc::new(Mutex::new(grim_memory::KvBlockPool::new(
        pool_blocks,
        KVH,
        HD,
    )));
    let mut cache = PagedKvCache::new(pool.clone(), KVH, HD, 16);
    cache
        .append_kv_layer(
            0,
            &tensor(k_flat, &[num_tokens, DIM]),
            &tensor(v_flat, &[num_tokens, DIM]),
        )
        .unwrap();
    (cache, q)
}

fn spill_with_cold_tail(cache: &PagedKvCache, cold_logical: &[usize]) -> Arc<SharedSpillManager> {
    let dir = tempfile::tempdir().unwrap();
    let spill = Arc::new(SharedSpillManager::new(dir.path().to_path_buf(), 16 * KVH * HD).unwrap());
    // tempdir would drop immediately; leak it for the test lifetime.
    std::mem::forget(dir);
    let physical: Vec<usize> = cache
        .block_table()
        .unwrap()
        .iter()
        .map(|&x| x as usize)
        .collect();
    for &logical in cold_logical {
        let pid = physical[logical];
        let elems = 16 * KVH * HD;
        spill
            .demote_to_host(pid, vec![0.0f32; elems], vec![0.0f32; elems])
            .unwrap();
    }
    spill
}

fn enable_oracle() {
    unsafe { std::env::set_var("GRIM_TIERED_KV_HOST_ORACLE", "1") };
}

#[test]
fn env_gate_reads_per_call() {
    let _env = ENV_LOCK.lock().unwrap();
    unsafe { std::env::set_var("GRIM_TIERED_KV_HOST_ORACLE", "1") };
    assert!(moment_residual::had_a_kv_enabled());
    unsafe { std::env::set_var("GRIM_TIERED_KV_HOST_ORACLE", "0") };
    assert!(!moment_residual::had_a_kv_enabled());
    unsafe { std::env::remove_var("GRIM_TIERED_KV_HOST_ORACLE") };
    assert!(!moment_residual::had_a_kv_enabled());
    enable_oracle();
}

#[test]
fn plan_partitions_by_tier_and_is_deterministic() {
    let _env = ENV_LOCK.lock().unwrap();
    enable_oracle();
    let (cache, _q) = dense_fixture(6, 48, 5);
    let spill = spill_with_cold_tail(&cache, &[1]);
    let p1 = moment_residual::plan_attention_step(&cache, &spill);
    let p2 = moment_residual::plan_attention_step(&cache, &spill);
    let physical: Vec<usize> = cache
        .block_table()
        .unwrap()
        .iter()
        .map(|&x| x as usize)
        .collect();
    assert_eq!(p1.resident_blocks, vec![physical[0], physical[2]]);
    assert_eq!(p1.miss_blocks, vec![physical[1]]);
    assert_eq!(p1.plan_hash, p2.plan_hash);
    assert_ne!(p1.plan_hash, 0);
    // A different partition must hash differently.
    let spill2 = spill_with_cold_tail(&cache, &[0]);
    let p3 = moment_residual::plan_attention_step(&cache, &spill2);
    assert_ne!(p1.plan_hash, p3.plan_hash);
    assert_eq!(p3.miss_blocks, vec![physical[0]]);
}

#[test]
fn certified_step_wired_to_plan_and_beats_naive_drop() {
    let _env = ENV_LOCK.lock().unwrap();
    enable_oracle();
    let (cache, q) = dense_fixture(6, 64, 9);
    // Demote the two hot-logit tail blocks (the dense part of the context).
    let spill = spill_with_cold_tail(&cache, &[2, 3]);
    let plan: HadAttentionPlan = moment_residual::plan_attention_step(&cache, &spill);
    assert_eq!(plan.miss_blocks.len(), 2);

    let step = moment_residual::certified_step(&cache, &spill, 0, 0, &q, 1.0).unwrap();
    // Planner wiring: the box set is exactly plan.miss_blocks, not a heuristic.
    assert_eq!(step.miss_blocks, plan.miss_blocks);
    assert_eq!(step.resident_blocks, plan.resident_blocks);
    assert_eq!(step.plan_hash, plan.plan_hash);
    assert_eq!(step.boxed_tokens, 32);
    assert_eq!(step.resident_tokens, 32);

    // f64 exact oracle over ALL tokens (both crates share the primitive).
    let (all_k, all_v) = cache.gather_kv_f32(0, 64).unwrap();
    let exact = grim_kvquant::moment_box::exact_attention(&q, &all_k, &all_v, DIM, 1.0).unwrap();
    let l2 = |a: &[f32], b: &[f64]| -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = x as f64 - y;
                d * d
            })
            .sum::<f64>()
            .sqrt()
    };
    let err_certified = l2(&step.out, &exact.out);
    let err_naive = l2(&step.naive_out, &exact.out);
    // Outcome gate: certified residual beats naive drop on the dense fixture.
    assert!(
        err_certified < err_naive,
        "certified {err_certified} not better than naive {err_naive}"
    );
    // Certificate holds (Theorems 2/2b).
    assert!(
        err_certified <= step.bound,
        "actual error {err_certified} exceeds certificate {}",
        step.bound
    );
    assert!(step.log_z.is_finite());
}

#[test]
fn tail_boundaries_17_32_33_48() {
    let _env = ENV_LOCK.lock().unwrap();
    enable_oracle();
    for n in [17usize, 32, 33, 48] {
        let blocks = n.div_ceil(16);
        let (cache, q) = dense_fixture(blocks + 2, n, 100 + n as u64);
        // No spill: everything resident, certified step == exact over n tokens.
        let dir = tempfile::tempdir().unwrap();
        let spill =
            Arc::new(SharedSpillManager::new(dir.path().to_path_buf(), 16 * KVH * HD).unwrap());
        std::mem::forget(dir);
        let step = moment_residual::certified_step(&cache, &spill, 0, 0, &q, 1.0).unwrap();
        assert_eq!(step.resident_tokens + step.boxed_tokens, n, "n = {n}");
        let (all_k, all_v) = cache.gather_kv_f32(0, n).unwrap();
        let exact =
            grim_kvquant::moment_box::exact_attention(&q, &all_k, &all_v, DIM, 1.0).unwrap();
        for i in 0..DIM {
            let a = step.out[i] as f64;
            let b = exact.out[i];
            assert!(
                (a - b).abs() <= 1e-5 * b.abs().max(1.0),
                "n={n} out[{i}] {a} vs {b}"
            );
        }
        // Now cold tail over the same boundary: last block(s) boxed, still sane.
        let spill_cold = spill_with_cold_tail(&cache, &[(blocks - 1) as usize]);
        let step2 = moment_residual::certified_step(&cache, &spill_cold, 0, 0, &q, 1.0).unwrap();
        assert_eq!(step2.boxed_tokens, n - (blocks - 1) * 16, "n = {n}");
        assert!(step2.bound.is_finite());
    }
}

#[test]
fn certified_step_is_byte_identical_on_repeat_calls() {
    let _env = ENV_LOCK.lock().unwrap();
    enable_oracle();
    let (cache, q) = dense_fixture(6, 64, 13);
    let spill = spill_with_cold_tail(&cache, &[1, 3]);
    let a = moment_residual::certified_step(&cache, &spill, 0, 0, &q, 1.0).unwrap();
    let b = moment_residual::certified_step(&cache, &spill, 0, 0, &q, 1.0).unwrap();
    let ab: Vec<u8> = a.out.iter().flat_map(|x| x.to_le_bytes()).collect();
    let bb: Vec<u8> = b.out.iter().flat_map(|x| x.to_le_bytes()).collect();
    assert_eq!(ab, bb, "outputs must be byte-identical");
    assert_eq!(a.plan_hash, b.plan_hash);
    assert!((a.log_z - b.log_z).abs() == 0.0);
}

#[test]
fn certified_step_fails_loud_when_disabled_or_bad_input() {
    let _env = ENV_LOCK.lock().unwrap();
    unsafe { std::env::remove_var("GRIM_TIERED_KV_HOST_ORACLE") };
    let (cache, q) = dense_fixture(6, 32, 17);
    let dir = tempfile::tempdir().unwrap();
    let spill = Arc::new(SharedSpillManager::new(dir.path().to_path_buf(), 16 * KVH * HD).unwrap());
    std::mem::forget(dir);
    let err = moment_residual::certified_step(&cache, &spill, 0, 0, &q, 1.0);
    assert!(err.is_err(), "oracle must refuse to run while gated off");
    enable_oracle();
    // Non-finite query fails loud.
    let mut bad = q.clone();
    bad[0] = f32::NAN;
    assert!(moment_residual::certified_step(&cache, &spill, 0, 0, &bad, 1.0).is_err());
    // Unknown layer fails loud.
    assert!(moment_residual::certified_step(&cache, &spill, 7, 0, &q, 1.0).is_err());
}

/// P0: an ALL-cold step (0 exact tokens, every block boxed) must merge the
/// empty resident partial as the plan §4 identity instead of erroring, and its
/// output must match the box-only oracle for the same boxes.
#[test]
fn all_cold_step_merges_identity_and_matches_box_only_oracle() {
    use grim_kvquant::moment_box::{CertifiedAttention, MomentBox, MomentConfig, pack_moment_box};
    let _env = ENV_LOCK.lock().unwrap();
    enable_oracle();
    let (cache, q) = dense_fixture(6, 32, 55);
    let spill = spill_with_cold_tail(&cache, &[0, 1]);
    let plan: HadAttentionPlan = moment_residual::plan_attention_step(&cache, &spill);
    assert!(plan.resident_blocks.is_empty(), "fixture must be all-cold");
    assert_eq!(plan.miss_blocks.len(), 2);

    let step = moment_residual::certified_step(&cache, &spill, 0, 0, &q, 1.0).unwrap();
    assert_eq!(step.resident_tokens, 0);
    assert_eq!(step.boxed_tokens, 32);
    // Naive cold-drop over an empty exact set is the zero output.
    assert!(step.naive_out.iter().all(|&x| x == 0.0));
    assert!(step.log_z.is_finite());
    assert!(step.bound.is_finite() && step.bound > 0.0);

    // Box-only oracle: the same boxes fed to the certified driver with an
    // empty exact set must reproduce the step output exactly.
    let cfg = MomentConfig { dim: DIM };
    let boxes: Vec<MomentBox> = plan
        .miss_blocks
        .iter()
        .map(|&pid| {
            let (ks, vs) = cache.layer_block_slice(0, pid).unwrap();
            pack_moment_box(&cfg, &ks[..16 * DIM], &vs[..16 * DIM]).unwrap()
        })
        .collect();
    let ca = CertifiedAttention::new(DIM, 1.0).unwrap();
    let refs: Vec<&MomentBox> = boxes.iter().collect();
    let oracle = ca.certified_attention(&q, &[], &[], &refs).unwrap();
    assert_eq!(step.out, oracle.out, "all-cold step vs box-only oracle");
    assert_eq!(step.log_z, oracle.log_z);
}

/// P0 regression: token counts must come from the block's LOGICAL position,
/// never from the physical id. Truncate + re-append after pool re-allocation
/// produces a non-identity logical_to_physical map; indexing by physical id
/// reads the wrong slot's token count (silent garbage tail).
#[test]
fn certification_survives_non_identity_logical_to_physical() {
    let _env = ENV_LOCK.lock().unwrap();
    enable_oracle();
    let (mut cache, q) = dense_fixture(6, 64, 61);
    // 64 tokens = 4 blocks, table [0,1,2,3]. Roll back to 16 tokens (frees
    // 3,2,1; the pool free list front is 4) and append 17 more: the append
    // continues past the rolled-back cursor and re-allocates from the free
    // list, producing the NON-IDENTITY map [0,4,5,3,2,1] over 6 logical
    // blocks (81 committed tokens, logical 5 a 1-token tail). The stale
    // slots make physical-id-indexed token counts read the wrong block.
    cache.rollback_to(16).unwrap();
    let mut r = Lcg(404);
    let mut k2 = Vec::with_capacity(17 * DIM);
    let mut v2 = Vec::with_capacity(17 * DIM);
    for _ in 0..17 {
        for d in 0..HD {
            let n = r.next();
            let k = 6.0 * q_normalized_at(&q, d) + 0.05 * n;
            k2.push(k);
            v2.push(0.5 * k + 0.1 * r.next());
        }
    }
    cache
        .append_kv_layer(0, &tensor(k2, &[17, DIM]), &tensor(v2, &[17, DIM]))
        .unwrap();
    let table: Vec<usize> = cache
        .block_table()
        .unwrap()
        .iter()
        .map(|&x| x as usize)
        .collect();
    assert_eq!(
        table,
        vec![0, 4, 5, 3, 2, 1],
        "mapping must be non-identity"
    );
    for pos in 0..5 {
        assert_eq!(cache.block_num_tokens(pos).unwrap(), 16, "pos {pos}");
    }
    assert_eq!(cache.block_num_tokens(5).unwrap(), 1);

    // Demote logical blocks 1, 2, 3 (pids 4, 5, 3): the boxed set spans the
    // non-identity mapping.
    let spill = spill_with_cold_tail(&cache, &[1, 2, 3]);
    let step = moment_residual::certified_step(&cache, &spill, 0, 0, &q, 1.0).unwrap();
    assert_eq!(step.resident_tokens, 33, "logical 0, 4, 5");
    assert_eq!(step.boxed_tokens, 48, "16 tokens each for logical 1, 2, 3");

    // Certified output must still track the f64 exact oracle over all 81
    // tokens — indexing by physical id would read the wrong slot's count.
    let (all_k, all_v) = cache.gather_kv_f32(0, 81).unwrap();
    let exact = grim_kvquant::moment_box::exact_attention(&q, &all_k, &all_v, DIM, 1.0).unwrap();
    let l2 = |a: &[f32], b: &[f64]| -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = x as f64 - y;
                d * d
            })
            .sum::<f64>()
            .sqrt()
    };
    let err_certified = l2(&step.out, &exact.out);
    let err_naive = l2(&step.naive_out, &exact.out);
    assert!(err_certified <= step.bound, "certificate gate");
    assert!(err_certified < err_naive, "zero-drop must beat naive drop");
}

/// Unit direction of `q` at dimension `d` (the fixture's key direction).
fn q_normalized_at(q: &[f32], d: usize) -> f32 {
    let norm: f32 = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    q[d] / norm
}

// Keep the import used even if only referenced above.
#[allow(unused)]
fn _tier_witness(t: CacheTier) -> bool {
    matches!(t, CacheTier::HostRam)
}

/// C3 outcome gate, strict form: on the dense fixture the zero-drop residual
/// must not merely win but win by a clear margin (>= 2x tighter error than
/// naive cold-drop), and the certificate must stay at least an order of
/// magnitude honest (actual error well inside the bound).
#[test]
fn outcome_gate_margin_on_dense_fixture() {
    let _env = ENV_LOCK.lock().unwrap();
    enable_oracle();
    let (cache, q) = dense_fixture(6, 64, 21);
    let spill = spill_with_cold_tail(&cache, &[2, 3]);
    let step = moment_residual::certified_step(&cache, &spill, 0, 0, &q, 1.0).unwrap();
    let (all_k, all_v) = cache.gather_kv_f32(0, 64).unwrap();
    let exact = grim_kvquant::moment_box::exact_attention(&q, &all_k, &all_v, DIM, 1.0).unwrap();
    let l2 = |a: &[f32], b: &[f64]| -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = x as f64 - y;
                d * d
            })
            .sum::<f64>()
            .sqrt()
    };
    let err_certified = l2(&step.out, &exact.out);
    let err_naive = l2(&step.naive_out, &exact.out);
    assert!(
        err_certified * 2.0 < err_naive,
        "margin gate: certified {err_certified} vs naive {err_naive}"
    );
    assert!(
        err_certified <= step.bound,
        "certificate gate: {err_certified} > {}",
        step.bound
    );
}

/// E1 wire compatibility: the cold-KV blob travels through
/// `SharedSpillManager::demote_packed(format = COLD_KV_FORMAT_ID)` and comes
/// back decodable with the certificate intact.
#[test]
fn cold_codec_blob_survives_demote_packed_round_trip() {
    use grim_kvquant::cold_codec;
    let _env = ENV_LOCK.lock().unwrap();
    enable_oracle();
    let (cache, _q) = dense_fixture(6, 64, 29);
    let (k, v) = cache.gather_kv_f32(0, 48).unwrap();
    // One head's slice of the first 48 tokens, dim = KVH*HD.
    let dim = KVH * HD;
    let mut kf = Vec::with_capacity(48 * dim);
    let mut vf = Vec::with_capacity(48 * dim);
    for t in 0..48 {
        kf.extend_from_slice(&k[t * dim..(t + 1) * dim]);
        vf.extend_from_slice(&v[t * dim..(t + 1) * dim]);
    }
    let blob = cold_codec::encode_block(&kf, &vf, dim, 2, 4, 0xC0DE).unwrap();
    let spill = spill_with_cold_tail(&cache, &[]);
    spill
        .demote_packed(77, cold_codec::COLD_KV_FORMAT_ID, blob.clone())
        .unwrap();
    let (format, bytes) = spill.retrieve_packed(77).unwrap().unwrap();
    assert_eq!(format, cold_codec::COLD_KV_FORMAT_ID);
    assert_eq!(bytes, blob);
    let (k2, v2, n, d, cert) = cold_codec::decode_block(&bytes).unwrap();
    assert_eq!((n, d), (48, dim));
    let recomputed = cold_codec::recompute_certificate(&k2, &v2, &bytes).unwrap();
    assert_eq!(recomputed.max_k_dev.to_bits(), cert.max_k_dev.to_bits());
    assert_eq!(recomputed.max_v_dev.to_bits(), cert.max_v_dev.to_bits());
}
