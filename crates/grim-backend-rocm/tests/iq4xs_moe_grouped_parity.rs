//! IQ4_XS grouped MoE GEMV (`grim_dot4_iq4xs_q81_moe_grouped`, fmt 7): the
//! four-layer parity gate and the paired grouped-vs-generic bench.
//!
//! The format never reached the fused MoE path before this kernel, so every
//! layer compares against something that predates it:
//!
//! 1. BIT-EXACT vs the per-pair IQ4_XS GEMV (`grim_dot4_iq4xs_q81_gemv_sub_v8`),
//!    run once per routed pair against that expert's slice. Same lane walk,
//!    same arithmetic order - the grouped kernel only adds the expert
//!    indirection and the 4-superblock slot walk, so the outputs must agree
//!    bit for bit.
//! 2. INDEPENDENT ORACLE: `grim_quant::dequant_iq4xs` of the expert bytes
//!    dotted with the dequantized Q8_1 activation codes (rel <= 2e-2), plus a
//!    non-vacuous-output check (finite and not all zero).
//! 3. END-TO-END MoE (gate -> up -> silu*up -> q8_1 -> down -> weighted
//!    reduce) against a host oracle. The full-chain comparison uses the
//!    exact activation bytes the down projection consumed; the silu stage is
//!    checked separately against the f32 gate/up outputs (which the gate/up
//!    oracle already certified). Tolerance: the `max_rel` helper from
//!    `crates/grim-models/transformer/tests/qwen4exp_moe_device.rs`
//!    (|a-b| / max(|b|, 1e-2 * max|b|)), bound 1e-3.
//! 4. MULTI-ROW grouped vs single-row launches (maxd <= 1e-5) and row
//!    independence (mutating one token's activation leaves the other rows
//!    bit-identical), for both the shared-A gate walk and the per-pair down
//!    walk.
//!
//! Every test is GPU-gated (`GRIM_GPU_TEST=1`); the bench is also `#[ignore]`d.
//! Runs are serialized on the card with an external flock:
//!
//! ```sh
//! flock /tmp/grim-gpu.lock env GRIM_GPU_TEST=1 HIP_VISIBLE_DEVICES=0 \
//!   cargo test --release -p grim-backend-rocm --test iq4xs_moe_grouped_parity \
//!   -- --nocapture --test-threads=1
//! ```
//!
//! and the bench with `-- --ignored --nocapture --test-threads=1`.

use grim_backend_rocm::device::util::{
    gpu_test_enabled, require_gpu_device, take_gpu_test_lock_logged,
};
use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_core::error::Result as GrimResult;
use grim_tensor::Shape;
use grim_tensor::dtype::{ArithType, DType, KQuantScheme, Storage};

// ─── gating ────────────────────────────────────────────────────────────────

fn gpu_device() -> Option<RocmDevice> {
    if !gpu_test_enabled() {
        return None;
    }
    require_gpu_device()
}

// ─── dtypes / upload / readback ─────────────────────────────────────────────

fn iq4xs_dtype() -> DType {
    DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::IQ4XS),
    }
}

fn u8_dtype() -> DType {
    DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    }
}

fn u32_dtype() -> DType {
    DType {
        arith: ArithType::U32,
        storage: Storage::Native,
    }
}

fn upload_f32(dev: &RocmDevice, v: &[f32], shape: Vec<usize>) -> RocmStorage {
    RocmStorage::copy_from_host(
        v,
        &Shape::new(shape),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )
    .expect("upload f32")
}

fn upload_u8(dev: &RocmDevice, v: &[u8]) -> RocmStorage {
    RocmStorage::copy_from_host_raw_bytes(
        v,
        &Shape::new(vec![v.len()]),
        u8_dtype(),
        &dev.allocator_handle(),
        0,
    )
    .expect("upload u8")
}

fn upload_u32(dev: &RocmDevice, v: &[u32]) -> RocmStorage {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    RocmStorage::copy_from_host_raw_bytes(
        &bytes,
        &Shape::new(vec![v.len()]),
        u32_dtype(),
        &dev.allocator_handle(),
        0,
    )
    .expect("upload u32")
}

fn zeros_f32(dev: &RocmDevice, len: usize) -> RocmStorage {
    upload_f32(dev, &vec![0.0f32; len], vec![len])
}

fn zeros_u8(dev: &RocmDevice, len: usize) -> RocmStorage {
    upload_u8(dev, &vec![0u8; len])
}

fn read_bytes(s: &RocmStorage) -> Vec<u8> {
    s.copy_to_host().expect("copy_to_host")
}

fn read_f32(s: &RocmStorage) -> Vec<f32> {
    read_bytes(s)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// ─── host helpers ──────────────────────────────────────────────────────────

struct Lcg(u64);

impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0
    }
}

fn lcg_vec(seed: u64, n: usize) -> Vec<f32> {
    let mut rng = Lcg(seed);
    (0..n).map(|_| rng.next_f32() * 0.1).collect()
}

/// Decode the packed Q8_1 activation layout: per 32-value block, an f16
/// scale, an f16 sum, then 32 i8 codes. (Mirrors the helper in
/// tests/dot4_kquant_grouped_parity.rs.)
fn dequant_q81(packed: &[u8], len: usize) -> Vec<f32> {
    let f16 = |b: &[u8]| {
        let h = (b[0] as u16) | ((b[1] as u16) << 8);
        let s = if h & 0x8000 != 0 { -1.0f32 } else { 1.0f32 };
        let e = ((h >> 10) & 0x1f) as i32;
        let m = (h & 0x3ff) as f32;
        s * if e == 0 {
            m / 1024.0 * 2f32.powi(-14)
        } else {
            (1.0 + m / 1024.0) * 2f32.powi(e - 15)
        }
    };
    let mut out = vec![0f32; len];
    for (bi, chunk) in out.chunks_mut(32).enumerate() {
        let base = bi * 36;
        let scale = f16(&packed[base..base + 2]);
        for (i, o) in chunk.iter_mut().enumerate() {
            *o = scale * (packed[base + 4 + i] as i8 as f32);
        }
    }
    out
}

/// `max |a - b| / max(|b|, 1e-2 * max|b|)` - the tolerance helper from
/// `crates/grim-models/transformer/tests/qwen4exp_moe_device.rs`. A pure
/// relative bound is meaningless on MoE outputs: rows cancel down to ~1e-4 of
/// the tensor scale, where f32 reordering alone moves an element by ~1e-5 of
/// the scale. The floor is 1% of the tensor's max magnitude.
fn max_rel(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let floor = 1e-2 * scale;
    let mut worst = (0.0f32, 0usize, 0.0f32, 0.0f32);
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        let rel = (a - b).abs() / b.abs().max(floor);
        if rel > worst.0 {
            worst = (rel, i, *a, *b);
        }
    }
    eprintln!(
        "[tol] scale={scale:.3e} worst rel={:.3e} at [{}] got={} want={} abs={:.3e}",
        worst.0,
        worst.1,
        worst.2,
        worst.3,
        (worst.2 - worst.3).abs()
    );
    worst.0
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

// ─── expert banks ─────────────────────────────────────────────────────────

/// Per-expert IQ4_XS banks: the packed bytes, their device storages and the
/// u64 address table the grouped kernel routes through.
struct Bank {
    bytes: Vec<Vec<u8>>,
    st: Vec<RocmStorage>,
    ptrs: RocmStorage,
}

fn ptr_table(dev: &RocmDevice, sts: &[RocmStorage]) -> RocmStorage {
    let mut words: Vec<u32> = Vec::with_capacity(sts.len() * 2);
    for s in sts {
        let p = s.device_ptr_u64().expect("expert storage has a device ptr");
        words.push(p as u32);
        words.push((p >> 32) as u32);
    }
    upload_u32(dev, &words)
}

impl Bank {
    /// Real IQ4_XS bytes from grim-quant's own encoder.
    fn quantized(dev: &RocmDevice, n_exp: usize, cols: usize, k: usize, seed: u64) -> Self {
        assert_eq!(k % 256, 0);
        let mut bytes = Vec::with_capacity(n_exp);
        let mut st = Vec::with_capacity(n_exp);
        for e in 0..n_exp {
            let w = lcg_vec(seed + e as u64, cols * k);
            let b = grim_quant::quant_iq4xs(&w).expect("quant_iq4xs");
            assert_eq!(b.len(), cols * k / 256 * 136);
            st.push(
                RocmStorage::copy_from_host_raw_bytes(
                    &b,
                    &Shape::new(vec![cols, k]),
                    iq4xs_dtype(),
                    &dev.allocator_handle(),
                    0,
                )
                .expect("upload iq4xs"),
            );
            bytes.push(b);
        }
        let ptrs = ptr_table(dev, &st);
        Self { bytes, st, ptrs }
    }

    /// Timing-only bytes: a valid f16 `d`, random scales/quants. Same 136-byte
    /// block layout, no host quantizer cost.
    fn synth(dev: &RocmDevice, n_exp: usize, cols: usize, k: usize, seed: u64) -> Self {
        assert_eq!(k % 256, 0);
        let row_bytes = (k / 256) * 136;
        let mut rng = Lcg(seed);
        let mut bytes = Vec::with_capacity(n_exp);
        let mut st = Vec::with_capacity(n_exp);
        for _ in 0..n_exp {
            let mut b = vec![0u8; cols * row_bytes];
            for blk in b.chunks_mut(136) {
                blk[0..2].copy_from_slice(&0x2100u16.to_le_bytes()); // d = 0.5
                for v in blk[2..].iter_mut() {
                    *v = (rng.next_f32().abs() * 255.0) as u8;
                }
            }
            st.push(
                RocmStorage::copy_from_host_raw_bytes(
                    &b,
                    &Shape::new(vec![cols, k]),
                    iq4xs_dtype(),
                    &dev.allocator_handle(),
                    0,
                )
                .expect("upload synth iq4xs"),
            );
            bytes.push(b);
        }
        let ptrs = ptr_table(dev, &st);
        Self { bytes, st, ptrs }
    }
}

/// Quantize `rows` f32 activation rows to Q8_1 and return (device, host bytes).
fn quantize_rows(
    dev: &RocmDevice,
    x_host: &[f32],
    rows: usize,
    k: usize,
) -> (RocmStorage, Vec<u8>) {
    assert_eq!(k % 32, 0);
    let x = upload_f32(dev, x_host, vec![rows, k]);
    let q = zeros_u8(dev, rows * (k / 32) * 36);
    dev.launch_quantize_q8_1(&x, &q, rows, k)
        .expect("quantize q8_1");
    dev.synchronize();
    let host = read_bytes(&q);
    (q, host)
}

// ─── layer 1: bit-exact vs the per-pair IQ4_XS GEMV ─────────────────────────

/// One routed pair at a time: the grouped output for pair `p` must equal
/// `grim_dot4_iq4xs_q81_gemv_sub_v8` run against that pair's expert slice and
/// activation row, bit for bit. Partial column tiles (N % 4 != 0) included.
#[test]
fn grouped_matches_per_pair_iq4xs_gemv_bit_exact() -> GrimResult<()> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, n_exp, top_k, rows) = (512usize, 4usize, 2usize, 3usize);
    let pairs = rows * top_k;
    let x_host = lcg_vec(5, rows * hidden);
    let (x_q81, q81_host) = quantize_rows(&dev, &x_host, rows, hidden);
    let a_row_bytes = (hidden / 32) * 36;
    let exps: Vec<u32> = (0..pairs).map(|p| ((p * 3 + 1) % n_exp) as u32).collect();
    let exp_r = upload_u32(&dev, &exps);

    // n is the output width; 256 exercises the full 4-column tile, 250 the
    // partial tail (active_cols = 2 on the last CTA).
    for inter in [256usize, 250] {
        let bank = Bank::quantized(&dev, n_exp, inter, hidden, 100 + inter as u64);
        let out = zeros_f32(&dev, pairs * inter);
        dev.launch_dot4_moe_grouped_batched(
            7, &x_q81, &bank.ptrs, &exp_r, &out, rows, top_k, inter, hidden, true,
        )?;
        dev.synchronize();
        let got = read_f32(&out);

        let mut compared = 0usize;
        for p in 0..pairs {
            let t = p / top_k;
            let a_p = upload_u8(&dev, &q81_host[t * a_row_bytes..(t + 1) * a_row_bytes]);
            let o_p = zeros_f32(&dev, inter);
            dev.launch_dot4_iq4xs_q81_gemv_v8_for_ab(
                &a_p,
                &bank.st[exps[p] as usize],
                &o_p,
                1,
                inter,
                hidden,
            )?;
            dev.synchronize();
            let want = read_f32(&o_p);
            for j in 0..inter {
                assert_eq!(
                    got[p * inter + j].to_bits(),
                    want[j].to_bits(),
                    "n={inter} pair {p} col {j}: grouped {} vs per-pair {}",
                    got[p * inter + j],
                    want[j]
                );
                compared += 1;
            }
        }
        eprintln!("[layer1] n={inter} k={hidden} pairs={pairs}: {compared} values bit-exact");
    }
    Ok(())
}

// ─── layer 2: independent dequant oracle ──────────────────────────────────

/// `grim_quant::dequant_iq4xs` dotted with the dequantized Q8_1 codes: an
/// oracle that shares no code with the kernel. Rel <= 2e-2 and the output must
/// be finite and not all zero (a kernel that read zeros would pass a bare
/// relative check against a zero oracle).
#[test]
fn grouped_matches_dequant_oracle() -> GrimResult<()> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, inter, n_exp, top_k, rows) = (512usize, 256usize, 4usize, 2usize, 3usize);
    let pairs = rows * top_k;
    let bank = Bank::quantized(&dev, n_exp, inter, hidden, 200);
    let x_host = lcg_vec(13, rows * hidden);
    let (x_q81, q81_host) = quantize_rows(&dev, &x_host, rows, hidden);
    let a_row_bytes = (hidden / 32) * 36;
    let exps: Vec<u32> = (0..pairs).map(|p| ((p * 5 + 2) % n_exp) as u32).collect();
    let exp_r = upload_u32(&dev, &exps);
    let out = zeros_f32(&dev, pairs * inter);
    dev.launch_dot4_moe_grouped_batched(
        7, &x_q81, &bank.ptrs, &exp_r, &out, rows, top_k, inter, hidden, true,
    )?;
    dev.synchronize();
    let got = read_f32(&out);

    // Non-vacuous: finite everywhere and not identically zero.
    assert!(
        got.iter().all(|v| v.is_finite()),
        "grouped output has non-finite values"
    );
    assert!(
        got.iter().any(|v| v.abs() > 1e-6),
        "grouped output is all zero - the kernel read nothing"
    );

    // Independent oracle per pair.
    let w_cache: Vec<Vec<f32>> = (0..n_exp)
        .map(|e| grim_quant::dequant_iq4xs(&bank.bytes[e], inter * hidden).expect("dequant"))
        .collect();
    let mut worst = 0.0f32;
    for p in 0..pairs {
        let t = p / top_k;
        let e = exps[p] as usize;
        let x_dq = dequant_q81(&q81_host[t * a_row_bytes..(t + 1) * a_row_bytes], hidden);
        let mut want = vec![0f32; inter];
        for c in 0..inter {
            let mut acc = 0f32;
            for kk in 0..hidden {
                acc += w_cache[e][c * hidden + kk] * x_dq[kk];
            }
            want[c] = acc;
        }
        let rel = max_rel(&got[p * inter..(p + 1) * inter], &want);
        worst = worst.max(rel);
    }
    eprintln!("[layer2] n={inter} k={hidden} pairs={pairs}: worst rel={worst:.3e}");
    assert!(worst <= 2e-2, "dequant oracle: worst rel {worst}");
    Ok(())
}

// ─── layer 3: end-to-end MoE vs host oracle ───────────────────────────────

/// Full grouped MoE chain (gate, up, silu*up quantized, down, weighted reduce)
/// against a host oracle built from the dequantized IQ4_XS banks. The gate/up
/// and down stages are scored on the exact Q8_1 activation bytes the kernels
/// consumed; silu is scored separately on the f32 gate/up outputs.
#[test]
fn end_to_end_moe_matches_host_oracle() -> GrimResult<()> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, inter, n_exp, top_k, rows) = (512usize, 256usize, 4usize, 2usize, 3usize);
    let pairs = rows * top_k;
    let gb = Bank::quantized(&dev, n_exp, inter, hidden, 300);
    let ub = Bank::quantized(&dev, n_exp, inter, hidden, 400);
    let db = Bank::quantized(&dev, n_exp, hidden, inter, 500);

    let x_host = lcg_vec(17, rows * hidden);
    let (x_q81, x81_host) = quantize_rows(&dev, &x_host, rows, hidden);
    let exps: Vec<u32> = (0..pairs).map(|p| ((p * 3 + 1) % n_exp) as u32).collect();
    let exp_r = upload_u32(&dev, &exps);
    let wts: Vec<f32> = (0..pairs).map(|p| 0.25 + 0.1 * p as f32).collect();
    let w_r = upload_f32(&dev, &wts, vec![pairs]);

    let gate = zeros_f32(&dev, pairs * inter);
    let up = zeros_f32(&dev, pairs * inter);
    dev.launch_dot4_moe_grouped_batched(
        7, &x_q81, &gb.ptrs, &exp_r, &gate, rows, top_k, inter, hidden, true,
    )?;
    dev.launch_dot4_moe_grouped_batched(
        7, &x_q81, &ub.ptrs, &exp_r, &up, rows, top_k, inter, hidden, true,
    )?;
    let act_q81 = zeros_u8(&dev, pairs * (inter / 32) * 36);
    dev.launch_silu_mul_quantize_q8_1(&gate, &up, &act_q81, pairs, inter)?;
    let part = zeros_f32(&dev, pairs * hidden);
    dev.launch_dot4_moe_grouped_batched(
        7, &act_q81, &db.ptrs, &exp_r, &part, rows, top_k, hidden, inter, false,
    )?;
    let out = zeros_f32(&dev, rows * hidden);
    dev.launch_dot4_moe_rows_reduce_w_batched(&part, &w_r, &out, rows, hidden, top_k, -1.0)?;
    dev.synchronize();

    let gate_h = read_f32(&gate);
    let up_h = read_f32(&up);
    let act81_h = read_bytes(&act_q81);
    let part_h = read_f32(&part);
    let got = read_f32(&out);

    let wg: Vec<Vec<f32>> = (0..n_exp)
        .map(|e| grim_quant::dequant_iq4xs(&gb.bytes[e], inter * hidden).expect("g"))
        .collect();
    let wu: Vec<Vec<f32>> = (0..n_exp)
        .map(|e| grim_quant::dequant_iq4xs(&ub.bytes[e], inter * hidden).expect("u"))
        .collect();
    let wd: Vec<Vec<f32>> = (0..n_exp)
        .map(|e| grim_quant::dequant_iq4xs(&db.bytes[e], hidden * inter).expect("d"))
        .collect();

    let x_dq = dequant_q81(&x81_host, rows * hidden);
    let act_dq = dequant_q81(&act81_h, pairs * inter);

    let mut want_gate = vec![0f32; pairs * inter];
    let mut want_up = vec![0f32; pairs * inter];
    let mut want_act = vec![0f32; pairs * inter];
    let mut want_part = vec![0f32; pairs * hidden];
    let mut want_out = vec![0f32; rows * hidden];
    for t in 0..rows {
        for slot in 0..top_k {
            let p = t * top_k + slot;
            let e = exps[p] as usize;
            for j in 0..inter {
                let g: f32 = (0..hidden)
                    .map(|kk| wg[e][j * hidden + kk] * x_dq[t * hidden + kk])
                    .sum();
                let u: f32 = (0..hidden)
                    .map(|kk| wu[e][j * hidden + kk] * x_dq[t * hidden + kk])
                    .sum();
                want_gate[p * inter + j] = g;
                want_up[p * inter + j] = u;
                want_act[p * inter + j] = (g / (1.0 + (-g).exp())) * u;
            }
            for h in 0..hidden {
                let d: f32 = (0..inter)
                    .map(|j| wd[e][h * inter + j] * act_dq[p * inter + j])
                    .sum();
                want_part[p * hidden + h] = d;
                want_out[t * hidden + h] += wts[p] * d;
            }
        }
    }

    let rel_gate = max_rel(&gate_h, &want_gate);
    let rel_up = max_rel(&up_h, &want_up);
    let rel_act = max_rel(&act_dq, &want_act); // Q8_1 rounding, hence the 2e-2 bound
    let rel_part = max_rel(&part_h, &want_part);
    let rel_out = max_rel(&got, &want_out);
    eprintln!(
        "[layer3] gate={rel_gate:.3e} up={rel_up:.3e} silu(q8_1)={rel_act:.3e} down={rel_part:.3e} out={rel_out:.3e}"
    );
    assert!(rel_gate < 1e-3, "gate vs oracle: {rel_gate}");
    assert!(rel_up < 1e-3, "up vs oracle: {rel_up}");
    assert!(rel_act <= 2e-2, "silu*up vs q8_1 bytes: {rel_act}");
    assert!(rel_part < 1e-3, "down vs oracle: {rel_part}");
    assert!(rel_out < 1e-3, "end-to-end MoE vs host oracle: {rel_out}");
    Ok(())
}

// ─── layer 4: multi-row vs single-row, row independence ──────────────────

/// The batched launch must equal per-token single launches (maxd <= 1e-5) and
/// must not let one token's activation leak into another token's rows.
/// Covered for both walks: gate (shared A, `shared_a = true`) and down
/// (per-pair A, `shared_a = false`).
#[test]
fn multi_row_matches_single_row_and_rows_are_independent() -> GrimResult<()> {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return Ok(());
    };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, inter, n_exp, top_k, rows) = (512usize, 256usize, 4usize, 2usize, 4usize);
    let pairs = rows * top_k;
    let exps: Vec<u32> = (0..pairs).map(|p| ((p * 5 + 2) % n_exp) as u32).collect();
    let exp_r = upload_u32(&dev, &exps);

    // ── gate: shared A. One activation row per token; a single-row launch
    //    passes shared_a = true with rows = 1, which reads A row 0.
    {
        let n = inter;
        let k = hidden;
        let bank = Bank::quantized(&dev, n_exp, n, k, 600);
        let x_host = lcg_vec(19, rows * k);
        let (x_q81, q81_host) = quantize_rows(&dev, &x_host, rows, k);
        let rb = (k / 32) * 36;
        let multi = zeros_f32(&dev, pairs * n);
        dev.launch_dot4_moe_grouped_batched(
            7, &x_q81, &bank.ptrs, &exp_r, &multi, rows, top_k, n, k, true,
        )?;
        dev.synchronize();
        let multi_h = read_f32(&multi);
        for t in 0..rows {
            let a_t = upload_u8(&dev, &q81_host[t * rb..(t + 1) * rb]);
            let e_t = upload_u32(&dev, &exps[t * top_k..(t + 1) * top_k]);
            let o_t = zeros_f32(&dev, top_k * n);
            dev.launch_dot4_moe_grouped(7, &a_t, &bank.ptrs, &e_t, &o_t, top_k, n, k, true)?;
            dev.synchronize();
            let want = read_f32(&o_t);
            let got = &multi_h[t * top_k * n..(t + 1) * top_k * n];
            let maxd = max_abs_diff(got, &want);
            eprintln!("[layer4] gate rows={rows} token={t}: multi vs single maxd={maxd:.3e}");
            assert!(maxd <= 1e-5, "gate token {t}: multi vs single {maxd}");
        }
        // Row independence: perturb ONLY token 1's activation.
        let mut x2 = x_host.clone();
        for v in x2[k..2 * k].iter_mut() {
            *v += 3.0;
        }
        let x2_st = upload_f32(&dev, &x2, vec![rows, k]);
        let q2 = zeros_u8(&dev, rows * rb);
        dev.launch_quantize_q8_1(&x2_st, &q2, rows, k)?;
        let multi2 = zeros_f32(&dev, pairs * n);
        dev.launch_dot4_moe_grouped_batched(
            7, &q2, &bank.ptrs, &exp_r, &multi2, rows, top_k, n, k, true,
        )?;
        dev.synchronize();
        let multi2_h = read_f32(&multi2);
        for t in 0..rows {
            let got = &multi2_h[t * top_k * n..(t + 1) * top_k * n];
            let base = &multi_h[t * top_k * n..(t + 1) * top_k * n];
            let same = got
                .iter()
                .zip(base)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            if t == 1 {
                assert!(!same, "gate row 1 must change when its activation changes");
            } else {
                assert!(
                    same,
                    "gate row {t} changed although only row 1 was perturbed"
                );
            }
        }
    }

    // ── down: per-pair A (shared_a = false).
    {
        let n = hidden;
        let k = inter;
        let bank = Bank::quantized(&dev, n_exp, n, k, 700);
        let a_host = lcg_vec(23, pairs * k);
        let (a_q81, a81_host) = quantize_rows(&dev, &a_host, pairs, k);
        let rb = (k / 32) * 36;
        let multi = zeros_f32(&dev, pairs * n);
        dev.launch_dot4_moe_grouped_batched(
            7, &a_q81, &bank.ptrs, &exp_r, &multi, rows, top_k, n, k, false,
        )?;
        dev.synchronize();
        let multi_h = read_f32(&multi);
        for t in 0..rows {
            let a_t = upload_u8(&dev, &a81_host[t * top_k * rb..(t + 1) * top_k * rb]);
            let e_t = upload_u32(&dev, &exps[t * top_k..(t + 1) * top_k]);
            let o_t = zeros_f32(&dev, top_k * n);
            dev.launch_dot4_moe_grouped(7, &a_t, &bank.ptrs, &e_t, &o_t, top_k, n, k, false)?;
            dev.synchronize();
            let want = read_f32(&o_t);
            let got = &multi_h[t * top_k * n..(t + 1) * top_k * n];
            let maxd = max_abs_diff(got, &want);
            eprintln!("[layer4] down rows={rows} token={t}: multi vs single maxd={maxd:.3e}");
            assert!(maxd <= 1e-5, "down token {t}: multi vs single {maxd}");
        }
        // Row independence on the per-pair walk.
        let mut a2 = a_host.clone();
        for v in a2[top_k * k..2 * top_k * k].iter_mut() {
            *v += 3.0;
        }
        let a2_st = upload_f32(&dev, &a2, vec![pairs, k]);
        let q2 = zeros_u8(&dev, pairs * rb);
        dev.launch_quantize_q8_1(&a2_st, &q2, pairs, k)?;
        let multi2 = zeros_f32(&dev, pairs * n);
        dev.launch_dot4_moe_grouped_batched(
            7, &q2, &bank.ptrs, &exp_r, &multi2, rows, top_k, n, k, false,
        )?;
        dev.synchronize();
        let multi2_h = read_f32(&multi2);
        for t in 0..rows {
            let got = &multi2_h[t * top_k * n..(t + 1) * top_k * n];
            let base = &multi_h[t * top_k * n..(t + 1) * top_k * n];
            let same = got
                .iter()
                .zip(base)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            if t == 1 {
                assert!(!same, "down row 1 must change when its activation changes");
            } else {
                assert!(
                    same,
                    "down row {t} changed although only row 1 was perturbed"
                );
            }
        }
    }
    Ok(())
}

// ─── paired bench: grouped vs the generic per-pair path ──────────────────

fn median(xs: &[f64]) -> f64 {
    let mut v: Vec<f64> = xs.iter().copied().filter(|x| x.is_finite()).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v[v.len() / 2]
}

struct BenchCfg {
    name: &'static str,
    hidden: usize,
    inter: usize,
    n_exp: usize,
    top_k: usize,
    rows: usize,
}

/// Time `f` as one sample (sync, wall time over `iters` launches, sync) and
/// return us/launch.
fn sample_us(dev: &RocmDevice, iters: usize, mut f: impl FnMut()) -> f64 {
    dev.synchronize();
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        f();
    }
    dev.synchronize();
    t0.elapsed().as_secs_f64() * 1e6 / iters as f64
}

/// Paired, interleaved, min-of-medians: every round times BOTH arms adjacent
/// in time, each pass's median is taken per arm, and the reported figure is
/// the best median over passes. The alternation cancels drift on the shared
/// card; the min rejects a pass disturbed by another tenant.
fn bench_one(dev: &RocmDevice, cfg: &BenchCfg) {
    let pairs = cfg.rows * cfg.top_k;
    let bank = Bank::synth(
        dev,
        cfg.n_exp,
        cfg.inter,
        cfg.hidden,
        0xB0 + cfg.rows as u64,
    );
    let x_host = lcg_vec(31, cfg.rows * cfg.hidden);
    let (x_q81, q81_host) = quantize_rows(dev, &x_host, cfg.rows, cfg.hidden);
    let rb = (cfg.hidden / 32) * 36;
    let exps: Vec<u32> = (0..pairs).map(|p| (p % cfg.n_exp) as u32).collect();
    let exp_r = upload_u32(dev, &exps);

    // Generic path: one IQ4_XS GEMV per routed pair, exactly what the
    // non-fused expert arm runs.
    let a_rows: Vec<RocmStorage> = (0..pairs)
        .map(|p| {
            upload_u8(
                dev,
                &q81_host[(p / cfg.top_k) * rb..(p / cfg.top_k + 1) * rb],
            )
        })
        .collect();
    let gen_out = zeros_f32(dev, cfg.inter);

    let grouped_out = zeros_f32(dev, pairs * cfg.inter);
    let mut launch_grouped = || {
        dev.launch_dot4_moe_grouped_batched(
            7,
            &x_q81,
            &bank.ptrs,
            &exp_r,
            &grouped_out,
            cfg.rows,
            cfg.top_k,
            cfg.inter,
            cfg.hidden,
            true,
        )
        .expect("grouped launch");
    };
    let mut launch_generic = || {
        for p in 0..pairs {
            dev.launch_dot4_iq4xs_q81_gemv_v8_for_ab(
                &a_rows[p],
                &bank.st[exps[p] as usize],
                &gen_out,
                1,
                cfg.inter,
                cfg.hidden,
            )
            .expect("generic launch");
        }
    };

    // Calibrate the iteration count so one sample is ~2 ms.
    for _ in 0..3 {
        launch_grouped();
        launch_generic();
    }
    dev.synchronize();
    let t_cal = sample_us(dev, 1, &mut launch_generic).max(1.0);
    let iters = ((2000.0 / t_cal) as usize).clamp(1, 200);

    const PASSES: usize = 3;
    const ROUNDS: usize = 7;
    let mut best_g = f64::INFINITY;
    let mut best_p = f64::INFINITY;
    for _ in 0..PASSES {
        let mut g = Vec::with_capacity(ROUNDS);
        let mut p = Vec::with_capacity(ROUNDS);
        for r in 0..ROUNDS {
            // Alternate order every round so neither arm always runs second.
            if r % 2 == 0 {
                g.push(sample_us(dev, iters, &mut launch_grouped));
                p.push(sample_us(dev, iters, &mut launch_generic));
            } else {
                p.push(sample_us(dev, iters, &mut launch_generic));
                g.push(sample_us(dev, iters, &mut launch_grouped));
            }
        }
        best_g = best_g.min(median(&g));
        best_p = best_p.min(median(&p));
    }
    eprintln!(
        "[bench] {:<28} rows={:<4} experts={:<4} top_k={} pairs={:<5} iters={:<4} grouped={:9.2} us  generic={:9.2} us  speedup={:.2}x",
        cfg.name,
        cfg.rows,
        cfg.n_exp,
        cfg.top_k,
        pairs,
        iters,
        best_g,
        best_p,
        best_p / best_g
    );
}

#[ignore = "GPU: paired grouped-vs-generic IQ4_XS MoE bench"]
#[test]
fn iq4xs_moe_grouped_bench() {
    let Some(dev) = gpu_device() else {
        eprintln!("SKIP: GRIM_GPU_TEST unset");
        return;
    };
    let _lock = take_gpu_test_lock_logged();
    let cfgs = [
        BenchCfg {
            name: "4096x4096 e8 top2",
            hidden: 4096,
            inter: 4096,
            n_exp: 8,
            top_k: 2,
            rows: 1,
        },
        BenchCfg {
            name: "4096x4096 e8 top2",
            hidden: 4096,
            inter: 4096,
            n_exp: 8,
            top_k: 2,
            rows: 8,
        },
        BenchCfg {
            name: "512x256 e2 top2",
            hidden: 512,
            inter: 256,
            n_exp: 2,
            top_k: 2,
            rows: 3,
        },
        BenchCfg {
            name: "2048x512 e256 top8 skew",
            hidden: 2048,
            inter: 512,
            n_exp: 256,
            top_k: 8,
            rows: 256,
        },
    ];
    for cfg in &cfgs {
        bench_one(&dev, cfg);
    }
}
