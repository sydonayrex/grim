//! Task 5 of PLAN-competitor-axe: the dormant dense fusions.
//!
//! What landed:
//!
//! * `fused_add_rms_norm` is wired into the block forward behind
//!   `GRIM_FUSED_ADD_NORM` (default ON), bit-identical to `add` + `rms_norm`.
//! * `fused_qkv_proj` is wired into the PREFILL path behind `GRIM_FUSED_QKV`,
//!   over a separate F32 weight slot (`wqkv_f32_fused`). The decode path keeps
//!   its Q8_0 blob (`wqkv_q80_fused`): the two slots never share storage
//!   because the decode graph reads the Q8_0 one as raw bytes. The fused GEMM
//!   is only built for F32 Q/K/V weights, because a dequantised F32 weight is
//!   not bit-identical to a quantized dot product.
//!
//! What did not land, with the exact reason:
//!
//! * `fused_attn_o_proj` is not bit-identical to attention followed by the
//!   O-projection GEMM: its epilogue accumulates across heads with
//!   `atomicAdd`. The tripwire test below records the measured mismatch.
//!
//! Device-free tests run everywhere. The parity tests need a ROCm device:
//!
//! ```text
//! GRIM_RUN_GPU_TEST=1 cargo test -p grim-models-transformer \
//!     --test fused_dense_wiring -- --ignored --nocapture
//! ```

#![cfg(target_os = "linux")]

use std::sync::Arc;

use grim_backend_rocm::RocmDevice;
use grim_models_transformer::LlamaConfig;
use grim_models_transformer::block::{
    FUSED_QKV_PREFILL_BIT_IDENTICAL, LlamaBlock, fused_add_norm_bit_identical,
    fused_add_norm_enabled, fused_attn_o_enabled, fused_qkv_gemm_enabled,
    fused_qkv_prefill_enabled,
};
use grim_nn::WeightSource;
use grim_tensor::dtype::{DType, QuantProvenance};
use grim_tensor::{CoreTensorOps, Device, RawTensor, Shape, Tensor, TensorMeta, TensorProvider};

const HIDDEN: usize = 64;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 16;
const INTERMEDIATE: usize = 128;

fn shared_device() -> Option<Arc<RocmDevice>> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    // Probe first so a GPU-less box skips instead of constructing a device.
    grim_backend_rocm::require_gpu_device()?;
    Some(RocmDevice::shared(0))
}

fn fill(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| (seed + i as f32 * 0.37).sin() * 0.25 - 0.05)
        .collect()
}

fn bit_mismatches(want: &[f32], got: &[f32]) -> usize {
    want.iter()
        .zip(got)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count()
}

fn assert_bit_identical(label: &str, want: &Tensor, got: &Tensor) {
    let a = want.to_vec_f32().unwrap();
    let b = got.to_vec_f32().unwrap();
    assert_eq!(a.len(), b.len(), "{label}: length");
    for i in 0..a.len() {
        assert_eq!(
            a[i].to_bits(),
            b[i].to_bits(),
            "{label}: bit mismatch at {i}: unfused {} vs fused {}",
            a[i],
            b[i]
        );
    }
}

// ---------------------------------------------------------------------------
// Device-free oracles
// ---------------------------------------------------------------------------

/// The concatenated QKV weight is exactly Q rows then K rows then V rows, and
/// it is NOT any single projection's weight (the M-FUSE-01 layout oracle).
#[test]
fn concat_qkv_weight_layout_is_q_then_k_then_v() {
    let hidden = 4;
    let q = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let k = vec![9.0f32, 10.0, 11.0, 12.0];
    let v = vec![13.0f32, 14.0, 15.0, 16.0];
    let fused = grim_backend_rocm::concat_qkv_weights(&q, &k, &v, hidden)
        .expect("matching row counts concatenate");
    assert_eq!(fused, [q.clone(), k.clone(), v.clone()].concat());
    let mutated = grim_backend_rocm::concat_qkv_weights(&q, &k, &k, hidden).unwrap();
    assert_ne!(
        fused, mutated,
        "a duplicated projection must not match the concatenation"
    );
}

/// Each escape defaults ON and `=0` restores the unfused path.
#[test]
fn fusion_escapes_default_on_and_zero_disables() {
    temp_env::with_var("GRIM_FUSED_QKV", None::<&str>, || {
        assert!(fused_qkv_gemm_enabled(), "QKV fusion must default ON")
    });
    temp_env::with_var("GRIM_FUSED_QKV", Some("0"), || {
        assert!(!fused_qkv_gemm_enabled(), "GRIM_FUSED_QKV=0 must disable")
    });
    temp_env::with_var("GRIM_FUSED_ATTN_O", None::<&str>, || {
        assert!(fused_attn_o_enabled(), "attn-o fusion must default ON")
    });
    temp_env::with_var("GRIM_FUSED_ATTN_O", Some("0"), || {
        assert!(!fused_attn_o_enabled(), "GRIM_FUSED_ATTN_O=0 must disable")
    });
    temp_env::with_var("GRIM_FUSED_ADD_NORM", None::<&str>, || {
        assert!(fused_add_norm_enabled(), "add-norm fusion must default ON")
    });
    temp_env::with_var("GRIM_FUSED_ADD_NORM", Some("0"), || {
        assert!(
            !fused_add_norm_enabled(),
            "GRIM_FUSED_ADD_NORM=0 must disable"
        )
    });
}

/// Boundary of the add+norm shape gate: at `row_len >= 1024` the reference
/// takes its decode RMSNorm for every row count, while the fused kernel takes
/// its decode kernel only up to 16 rows, so 17 is the first non-bit-identical
/// row count.
#[test]
fn add_norm_fusion_boundary_is_rows_16() {
    assert!(fused_add_norm_bit_identical(1, 1024));
    assert!(fused_add_norm_bit_identical(16, 1024));
    assert!(!fused_add_norm_bit_identical(17, 1024));
    // Below the decode threshold both sides use the warp kernel.
    assert!(fused_add_norm_bit_identical(17, 1023));
    assert!(fused_add_norm_bit_identical(4096, 1023));
    // With the reference decode kernel disabled, both sides are warp kernels.
    temp_env::with_var("GRIM_RMS_NORM_DECODE", Some("0"), || {
        assert!(fused_add_norm_bit_identical(17, 1024));
        assert!(fused_add_norm_bit_identical(4096, 4096));
    });
}

/// The prefill fused-QKV GEMM has its own default, derived from the measured
/// parity result, while the decode Q8_0 blob keeps its default-ON gate.
#[test]
fn prefill_qkv_gate_defaults_to_the_measured_parity_result() {
    temp_env::with_var("GRIM_FUSED_QKV", None::<&str>, || {
        assert_eq!(
            fused_qkv_prefill_enabled(),
            FUSED_QKV_PREFILL_BIT_IDENTICAL,
            "unset must follow the measured prefill parity result"
        );
        assert!(
            fused_qkv_gemm_enabled(),
            "the decode Q8_0 blob stays default ON"
        );
    });
    temp_env::with_var("GRIM_FUSED_QKV", Some("1"), || {
        assert!(fused_qkv_prefill_enabled(), "=1 forces the prefill GEMM");
    });
    temp_env::with_var("GRIM_FUSED_QKV", Some("0"), || {
        assert!(!fused_qkv_prefill_enabled(), "=0 disables the prefill GEMM");
        assert!(!fused_qkv_gemm_enabled(), "=0 also disables the decode blob");
    });
}

// ---------------------------------------------------------------------------
// Block fixture
// ---------------------------------------------------------------------------

fn cfg() -> LlamaConfig {
    LlamaConfig {
        vocab_size: 64,
        hidden_size: HIDDEN,
        num_heads: HEADS,
        num_kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        num_layers: 1,
        intermediate_size: INTERMEDIATE,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        max_seq_len: 64,
        partial_rotary_factor: 1.0,
        yarn: None,
        ..Default::default()
    }
}

/// Deterministic F32 weights, shaped from the tensor name.
struct StubProvider {
    cfg: LlamaConfig,
}

impl TensorProvider for StubProvider {
    fn get(&self, name: &str) -> grim_tensor::error::Result<RawTensor> {
        let c = &self.cfg;
        let (rows, cols) = if name.contains("attn_q_norm") || name.contains("attn_k_norm") {
            (c.head_dim, 1)
        } else if name.contains("attn_norm") || name.contains("ffn_norm") {
            (c.hidden_size, 1)
        } else if name.contains("w_gate") || name.contains("w_up") {
            (c.intermediate_size, c.hidden_size)
        } else if name.contains("w_down") {
            (c.hidden_size, c.intermediate_size)
        } else if name.contains("wq") {
            (c.num_heads * c.head_dim, c.hidden_size)
        } else if name.contains("wo") {
            (c.hidden_size, c.num_heads * c.head_dim)
        } else if name.contains("wk") || name.contains("wv") {
            (c.num_kv_heads * c.head_dim, c.hidden_size)
        } else if name.contains("tok_embeddings") || name.contains("output") {
            (c.vocab_size, c.hidden_size)
        } else {
            (c.hidden_size, 1)
        };
        let shape = if cols == 1 {
            vec![rows]
        } else {
            vec![rows, cols]
        };
        Ok(raw_from_shape(shape, name))
    }

    fn meta(&self, _name: &str) -> grim_tensor::error::Result<TensorMeta> {
        Ok(TensorMeta {
            dtype: DType::F32,
            provenance: QuantProvenance::GrimNative,
            shape: vec![],
            fusion_mask: 0,
        })
    }
}

/// No `*_bias` tensors: the fused add+norm needs a bias-free RMSNorm.
struct NoBiasProvider {
    cfg: LlamaConfig,
}

impl TensorProvider for NoBiasProvider {
    fn get(&self, name: &str) -> grim_tensor::error::Result<RawTensor> {
        if name.ends_with("bias") {
            return Err(grim_tensor::error::Error::Backend(format!(
                "tensor '{name}' not found"
            )));
        }
        StubProvider {
            cfg: self.cfg.clone(),
        }
        .get(name)
    }

    fn meta(&self, name: &str) -> grim_tensor::error::Result<TensorMeta> {
        StubProvider {
            cfg: self.cfg.clone(),
        }
        .meta(name)
    }
}

fn raw_from_shape(shape: Vec<usize>, name: &str) -> RawTensor {
    let n: usize = shape.iter().product();
    // Distinct per tensor name: Q, K and V must not be the same values, or a
    // weight-layout mutation (K in V's slot) would be invisible. Mixed signs,
    // non-zero, so a sign-dropping mutation is visible too.
    let seed = name
        .bytes()
        .fold(0u32, |h, b| h.wrapping_mul(31).wrapping_add(b as u32));
    let off = seed as f32 * 0.017;
    let bytes: Vec<u8> = (0..n)
        .flat_map(|i| (((i as f32 * 0.37 + off).sin()) * 0.25 - 0.05).to_le_bytes())
        .collect();
    RawTensor {
        bytes,
        shape,
        dtype: DType::F32,
        provenance: QuantProvenance::GrimNative,
    }
}

fn load_block() -> LlamaBlock {
    let c = cfg();
    let provider = NoBiasProvider { cfg: c.clone() };
    let ws = WeightSource::root(&provider, Device::Rocm(0));
    LlamaBlock::load_tp(&ws, &c, Default::default()).expect("block loads")
}

fn input(dev: &RocmDevice, seq: usize, seed: f32) -> Tensor {
    let data = fill(seq * HIDDEN, seed);
    let shape = Shape::new(vec![seq, HIDDEN]);
    let storage = dev.from_cpu(&data, &shape, DType::F32).unwrap();
    Tensor::new(
        Arc::from(storage),
        shape,
        DType::F32,
        QuantProvenance::GrimNative,
        Device::Rocm(0),
    )
}

// ---------------------------------------------------------------------------
// GPU parity
// ---------------------------------------------------------------------------

/// The fused QKV GEMM is bit-identical to the three separate GEMMs and issues
/// one launch instead of three. This is the op-level proof; the block-level
/// wiring is proven by `fused_qkv_prefill_matches_unfused_block`.
#[test]
#[ignore]
fn fused_qkv_proj_matches_three_separate_projections() {
    let Some(dev) = shared_device() else {
        eprintln!("skipping: GPU test gate off");
        return;
    };
    let _gpu = grim_backend_rocm::device::util::gpu_test_lock();

    let block = load_block();
    let x = input(&dev, 1, 1.7);
    let x_norm = block.attn_norm.forward(&x).unwrap();
    let q_w = block.wq.weight().to_vec_f32().unwrap();
    let k_w = block.wk.weight().to_vec_f32().unwrap();
    let v_w = block.wv.weight().to_vec_f32().unwrap();
    // Rows of the concatenated [out, hidden] weight.
    let qkv_dim = (q_w.len() + k_w.len() + v_w.len()) / HIDDEN;

    dev.reset_launch_count();
    let q = block.wq.forward(&x_norm).unwrap().to_vec_f32().unwrap();
    let k = block.wk.forward(&x_norm).unwrap().to_vec_f32().unwrap();
    let v = block.wv.forward(&x_norm).unwrap().to_vec_f32().unwrap();
    let plain_launches = dev.launch_count();

    let fused_w = grim_backend_rocm::concat_qkv_weights(&q_w, &k_w, &v_w, HIDDEN).unwrap();
    let fw = dev
        .from_cpu(&fused_w, &Shape::new(vec![qkv_dim, HIDDEN]), DType::F32)
        .unwrap();
    dev.reset_launch_count();
    let (out, h) = dev
        .fused_qkv_proj(
            x_norm.storage().as_ref(),
            fw.as_ref(),
            &Shape::new(vec![1, qkv_dim]),
        )
        .unwrap();
    h.synchronize().unwrap();
    let fused_launches = dev.launch_count();
    let fused_vec = out.to_cpu_vec_f32().unwrap();

    let mut want = q;
    want.extend_from_slice(&k);
    want.extend_from_slice(&v);
    assert_eq!(
        bit_mismatches(&want, &fused_vec),
        0,
        "fused QKV GEMM is not bit-identical to the three separate GEMMs"
    );
    assert_eq!(fused_launches, 1, "fused QKV is one GEMM launch");
    assert_eq!(plain_launches, 3, "unfused QKV is three GEMM launches");
    eprintln!("QKV launches: unfused {plain_launches} -> fused {fused_launches}, 0 bit mismatches");
}

/// One warmed block forward inside a forced `GRIM_FUSED_QKV` value. Returns
/// the output, the steady-state launch count and whether the F32 prefill slot
/// was built at load.
fn run_block(dev: &RocmDevice, seq: usize, fused: bool) -> (Tensor, usize, bool) {
    temp_env::with_var(
        "GRIM_FUSED_QKV",
        Some(if fused { "1" } else { "0" }),
        || {
            let block = load_block();
            let has_slot = block.wqkv_f32_fused.is_some();
            let x = input(dev, seq, 0.9);
            let positions: Vec<u32> = (0..seq as u32).collect();
            // Warm-up: lazy kernel module loads must not pollute the count.
            block.forward_with_kv(&x, &positions).unwrap();
            dev.reset_launch_count();
            let (out, _, _) = block.forward_with_kv(&x, &positions).unwrap();
            (out, dev.launch_count(), has_slot)
        },
    )
}

/// The prefill block forward runs the fused QKV GEMM when the F32 slot exists
/// and `GRIM_FUSED_QKV=1`, and its output is bit-identical to the three
/// separate projections. The fused path is 1 GEMM + 3 column copies, so it is
/// exactly one launch more than the 3 GEMMs it replaces.
///
/// M-FUSE-02: swapping the K and V split ranges in
/// `LlamaBlock::fused_qkv_prefill_project` makes this fail at seq=2 with 128
/// mismatching mantissas; reverting makes it pass.
#[test]
#[ignore]
fn fused_qkv_prefill_matches_unfused_block() {
    let Some(dev) = shared_device() else {
        eprintln!("skipping: GPU test gate off");
        return;
    };
    let _gpu = grim_backend_rocm::device::util::gpu_test_lock();

    // seq <= 32 takes the custom F32 tile kernel; seq > 32 takes rocBLAS.
    // Both dispatch regimes must agree bit for bit.
    for seq in [2usize, 4, 16, 64] {
        let (want, plain_launches, _) = run_block(&dev, seq, false);
        let (got, fused_launches, has_slot) = run_block(&dev, seq, true);
        assert!(has_slot, "F32 weights must build the fused prefill slot");
        let want = want.to_vec_f32().unwrap();
        let got = got.to_vec_f32().unwrap();
        let mismatches = bit_mismatches(&want, &got);
        eprintln!(
            "prefill seq={seq}: launches {plain_launches} -> {fused_launches}, bit mismatches {mismatches}"
        );
        assert_eq!(
            mismatches, 0,
            "fused prefill QKV is not bit-identical to the three projections at seq={seq}"
        );
        assert_eq!(
            fused_launches,
            plain_launches + 1,
            "1 GEMM + 3 column copies must replace 3 GEMMs at seq={seq}"
        );
    }
}

/// The prefill gate must not touch decode: at seq=1 the block still issues the
/// same launches and the same bits with the F32 slot present.
#[test]
#[ignore]
fn fused_qkv_prefill_gate_leaves_decode_unchanged() {
    let Some(dev) = shared_device() else {
        eprintln!("skipping: GPU test gate off");
        return;
    };
    let _gpu = grim_backend_rocm::device::util::gpu_test_lock();

    let (want, plain_launches, _) = run_block(&dev, 1, false);
    let (got, fused_launches, has_slot) = run_block(&dev, 1, true);
    assert!(has_slot, "F32 weights must build the fused prefill slot");
    assert_bit_identical("decode with the prefill slot present", &want, &got);
    assert_eq!(
        fused_launches, plain_launches,
        "decode must not take the prefill fused path"
    );
}

/// `fused_add_rms_norm` in the block is bit-identical to add + RMSNorm and
/// saves one launch. seq 1 is the decode shape; seq 4 exercises the multi-row
/// warp kernel.
#[test]
#[ignore]
fn fused_add_rms_norm_matches_add_then_norm() {
    let Some(dev) = shared_device() else {
        eprintln!("skipping: GPU test gate off");
        return;
    };
    let _gpu = grim_backend_rocm::device::util::gpu_test_lock();

    for seq in [1usize, 4] {
        let positions: Vec<u32> = (0..seq as u32).collect();
        let (fused_out, fused_launches) = temp_env::with_vars(
            [
                ("GRIM_FUSED_QKV", Some("0")),
                ("GRIM_FUSED_ADD_NORM", None::<&str>),
            ],
            || {
                let block = load_block();
                let x = input(&dev, seq, 0.9);
                dev.reset_launch_count();
                let (o, _, _) = block.forward_with_kv(&x, &positions).unwrap();
                (o, dev.launch_count())
            },
        );

        let (plain_out, plain_launches) = temp_env::with_vars(
            [
                ("GRIM_FUSED_QKV", Some("0")),
                ("GRIM_FUSED_ADD_NORM", Some("0")),
            ],
            || {
                let block = load_block();
                let x = input(&dev, seq, 0.9);
                dev.reset_launch_count();
                let (o, _, _) = block.forward_with_kv(&x, &positions).unwrap();
                (o, dev.launch_count())
            },
        );

        assert_bit_identical(&format!("add+norm out seq={seq}"), &plain_out, &fused_out);
        assert!(
            fused_launches < plain_launches,
            "fused add+norm must launch fewer kernels at seq={seq}: fused {fused_launches}, unfused {plain_launches}"
        );
        eprintln!(
            "add+norm seq={seq} launches: unfused {plain_launches} -> fused {fused_launches} ({} fewer)",
            plain_launches - fused_launches
        );
    }
}

/// The O-projection epilogue accumulates with `atomicAdd` across heads, so
/// `fused_attn_o_proj` is not bit-identical to attention followed by the
/// O-projection GEMM. This is the recorded reason the block does not call it:
/// the plan's invariant is bit-identity, not a tolerance.
///
/// Tripwire: if the epilogue ever becomes bit-identical, this fails and the
/// fusion should be wired.
#[test]
#[ignore]
fn fused_attn_o_is_not_bit_identical_so_the_block_stays_unfused() {
    let Some(dev) = shared_device() else {
        eprintln!("skipping: GPU test gate off");
        return;
    };
    use grim_tensor::AttentionOps;

    let seq_len = 5;
    let num_heads = HEADS;
    let num_kv_heads = KV_HEADS;
    let head_dim = HEAD_DIM;
    let kv_len = 7;
    let o_dim = HEADS * HEAD_DIM;

    let q = dev
        .from_cpu(
            &fill(seq_len * num_heads * head_dim, 0.3),
            &Shape::from_slice(&[seq_len, num_heads, head_dim]),
            DType::F32,
        )
        .unwrap();
    let k = dev
        .from_cpu(
            &fill(kv_len * num_kv_heads * head_dim, 0.5),
            &Shape::from_slice(&[kv_len, num_kv_heads, head_dim]),
            DType::F32,
        )
        .unwrap();
    let v = dev
        .from_cpu(
            &fill(kv_len * num_kv_heads * head_dim, 0.9),
            &Shape::from_slice(&[kv_len, num_kv_heads, head_dim]),
            DType::F32,
        )
        .unwrap();
    let o = dev
        .from_cpu(
            &fill(o_dim * o_dim, 0.2),
            &Shape::from_slice(&[o_dim, o_dim]),
            DType::F32,
        )
        .unwrap();

    let attn_shape = Shape::from_slice(&[seq_len, num_heads, head_dim]);
    let (attn, h) = dev
        .qkv_attention(
            q.as_ref(),
            k.as_ref(),
            v.as_ref(),
            num_kv_heads,
            kv_len,
            0,
            None,
            &attn_shape,
            None,
            None,
        )
        .unwrap();
    h.synchronize().unwrap();
    let attn_flat = attn.to_cpu_vec_f32().unwrap();
    let attn2d = dev
        .from_cpu(
            &attn_flat,
            &Shape::from_slice(&[seq_len, o_dim]),
            DType::F32,
        )
        .unwrap();
    let (proj, h) = CoreTensorOps::matmul(
        &dev,
        attn2d.as_ref(),
        o.as_ref(),
        &Shape::from_slice(&[seq_len, o_dim]),
    )
    .unwrap();
    h.synchronize().unwrap();
    let want = proj.to_cpu_vec_f32().unwrap();

    let (fused, h) = dev
        .fused_attn_o_proj(
            q.as_ref(),
            k.as_ref(),
            v.as_ref(),
            o.as_ref(),
            num_kv_heads,
            kv_len,
            0,
            &Shape::from_slice(&[seq_len, o_dim]),
        )
        .expect("fused_attn_o_proj launches");
    h.synchronize().unwrap();
    let got = fused.to_cpu_vec_f32().unwrap();

    let mismatches = bit_mismatches(&want, &got);
    let mut worst = 0.0f32;
    for i in 0..want.len() {
        let denom = want[i].abs().max(got[i].abs()).max(1e-6);
        worst = worst.max(((got[i] - want[i]) / denom).abs());
    }
    eprintln!(
        "attn-o bit mismatches: {mismatches} / {} (worst rel err {worst:.3e})",
        want.len()
    );
    assert!(
        worst <= 2e-3,
        "fused attn-o disagrees with attention+projection beyond the kernel contract"
    );
    assert!(
        mismatches > 0,
        "fused_attn_o_proj is now bit-identical: wire it into the block and delete this tripwire"
    );
}
