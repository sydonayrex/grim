//! GreyRook exactness gate: W = IQ3_XXS, A = FP8 through the FP8 WMMA.
//!
//! The oracle is independent of the kernel: it dequantizes the same IQ3_XXS
//! bytes with `grim_quant::dequant_iq3xxs` (the reference decoder) and folds
//! them against the same E4M3-rounded activation in FP64. The one deliberate
//! deviation models the format itself: a weight can only be stored as an E4M3
//! code, so a grid byte that is not E4M3-representable (62 is the only one in
//! IQ3_XXS) enters the oracle at its E4M3 value, exactly as the kernel sees
//! it. Only the f32 association of the WMMA accumulation may then differ.
//!
//! RUN (GPU):
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 \
//!   cargo test --release -p grim-backend-rocm --test grey_rook_parity -- --nocapture

use grim_backend_rocm::device::util::gpu_test_lock;
use grim_backend_rocm::{BackendStorage, MemoryOps, RocmDevice, as_rocm};
use grim_tensor::Shape;
use grim_tensor::dtype::{ArithType, DType, Storage as DTypeStorage};

fn upload(
    dev: &RocmDevice,
    bytes: &[u8],
    arith: ArithType,
    shape: Shape,
) -> Box<dyn BackendStorage> {
    dev.from_cpu_bytes(
        bytes,
        &shape,
        DType {
            arith,
            storage: DTypeStorage::Native,
        },
    )
    .expect("upload")
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

/// The kernel's E4M3 encode, mirrored on the host (grim's canonical
/// round-to-nearest-even rule, the one `grim_wr_f32_to_fp8` implements).
fn e4m3_encode(v: f32) -> u8 {
    grim_quant::f32_to_fp8_e4m3(v)
}

/// E4M3 code -> f32 (exact: the code is an fp8 value).
fn e4m3_decode(code: u8) -> f32 {
    let sign = if code & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
    let e = ((code >> 3) & 0xF) as i32;
    let m = (code & 0x7) as f32;
    if e == 0 {
        sign * (m / 8.0) * 2f32.powi(-6)
    } else {
        sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

/// The grid byte the kernel decodes for weight element `k` of `col`.
fn grid_byte_at(blob: &[u8], col: usize, k: usize, k_total: usize, fmt: u32) -> u8 {
    let bbytes = if fmt == 1 { 110 } else { 98 };
    let row_bytes = k_total / 256 * bbytes;
    let blk = &blob[col * row_bytes + (k / 256) * bbytes..];
    let ib32 = (k % 256) / 32;
    let within = k % 32;
    let l = within / 8;
    let j = within % 8;
    if fmt == 1 {
        let idx = blk[2 + ib32 * 8 + 2 * l + if j >= 4 { 1 } else { 0 }] as usize
            | ((((blk[66 + ib32] >> (2 * l + if j >= 4 { 1 } else { 0 })) & 1) as usize) << 8);
        grim_quant::iq_tables::IQ3S_GRID[idx].to_le_bytes()[j % 4]
    } else {
        let qi = blk[2 + ib32 * 8 + 2 * l + if j >= 4 { 1 } else { 0 }];
        let gv = grim_quant::iq_tables::IQ3XXS_GRID[qi as usize];
        ((gv >> (8 * (j % 4))) & 0xFF) as u8
    }
}

struct Lcg(u64);

impl Lcg {
    fn f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

/// Quantize one [n][k] f32 matrix to format `fmt` and return (bytes, dequant).
fn iq_matrix(rng: &mut Lcg, n: usize, k: usize, fmt: u32) -> (Vec<u8>, Vec<f32>) {
    let w: Vec<f32> = (0..n * k).map(|_| rng.f32()).collect();
    if fmt == 1 {
        let bytes = grim_quant::quant_iq3s(&w).expect("iq3s encode");
        let dq = grim_quant::dequant_iq3s(&bytes, n * k).expect("iq3s decode");
        (bytes, dq)
    } else {
        let bytes = grim_quant::quant_iq3xxs(&w).expect("iq3xxs encode");
        let dq = grim_quant::dequant_iq3xxs(&bytes, n * k).expect("iq3xxs decode");
        (bytes, dq)
    }
}

#[test]
fn grey_rook_matches_the_exact_expression() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    }
    let _lock = gpu_test_lock();
    let dev = RocmDevice::shared(0);
    let n_exp = 4usize;

    for fmt in [0u32, 1] {
        for &(rows, top_k, hidden, inter) in &[
            (1usize, 1usize, 256usize, 256usize),
            (1, 2, 256, 256),
            (2, 4, 256, 256),
            (3, 2, 512, 256),
            (1, 8, 2048, 512),
        ] {
            let pairs = rows * top_k;
            let mut gate_blob = Vec::new();
            let mut up_blob = Vec::new();
            let mut down_blob = Vec::new();
            let mut w_gate = Vec::new(); // [n_exp][inter][hidden]
            let mut w_up = Vec::new();
            let mut w_down = Vec::new(); // [n_exp][hidden][inter]
            let mut rng = Lcg(0x1234_5678_9ABC_DEF0u64 ^ (hidden as u64));
            for _ in 0..n_exp {
                let (b, dq) = iq_matrix(&mut rng, inter, hidden, fmt);
                gate_blob.extend_from_slice(&b);
                w_gate.extend_from_slice(&dq);
                let (b, dq) = iq_matrix(&mut rng, inter, hidden, fmt);
                up_blob.extend_from_slice(&b);
                w_up.extend_from_slice(&dq);
                let (b, dq) = iq_matrix(&mut rng, hidden, inter, fmt);
                down_blob.extend_from_slice(&b);
                w_down.extend_from_slice(&dq);
            }
            // Per-expert strides: n*k/256 blocks of 98 B.
            let gate_stride = (inter * hidden / 256) * if fmt == 1 { 110 } else { 98 };
            let down_stride = (hidden * inter / 256) * if fmt == 1 { 110 } else { 98 };
            assert_eq!(gate_blob.len(), gate_stride * n_exp);
            assert_eq!(down_blob.len(), down_stride * n_exp);

            let act: Vec<f32> = (0..rows * hidden)
                .map(|i| ((i % 37) as f32 - 18.0) * 0.027)
                .collect();
            let toks: Vec<u32> = (0..pairs).map(|i| (i % rows) as u32).collect();
            let exps: Vec<u32> = (0..pairs).map(|i| (i % n_exp) as u32).collect();
            let wts: Vec<f32> = vec![1.0; pairs];

            let act_r = upload(
                &dev,
                &f32_bytes(&act),
                ArithType::F32,
                Shape::new(vec![rows, hidden]),
            );
            let gate = upload(
                &dev,
                &gate_blob,
                ArithType::U8,
                Shape::new(vec![gate_blob.len()]),
            );
            let up = upload(
                &dev,
                &up_blob,
                ArithType::U8,
                Shape::new(vec![up_blob.len()]),
            );
            let down = upload(
                &dev,
                &down_blob,
                ArithType::U8,
                Shape::new(vec![down_blob.len()]),
            );
            let tok = upload(
                &dev,
                &u32_bytes(&toks),
                ArithType::U32,
                Shape::new(vec![pairs]),
            );
            let exp = upload(
                &dev,
                &u32_bytes(&exps),
                ArithType::U32,
                Shape::new(vec![pairs]),
            );
            let w = upload(
                &dev,
                &f32_bytes(&wts),
                ArithType::F32,
                Shape::new(vec![pairs]),
            );
            let out = upload(
                &dev,
                &f32_bytes(&vec![0.0; pairs * hidden]),
                ArithType::F32,
                Shape::new(vec![pairs, hidden]),
            );

            let launch = |gate_s: &dyn BackendStorage| {
                dev.launch_grey_rook_moe_dispatch(
                    as_rocm(act_r.as_ref()).expect("rocm"),
                    as_rocm(gate_s).expect("rocm"),
                    as_rocm(up.as_ref()).expect("rocm"),
                    as_rocm(down.as_ref()).expect("rocm"),
                    as_rocm(tok.as_ref()).expect("rocm"),
                    as_rocm(exp.as_ref()).expect("rocm"),
                    as_rocm(w.as_ref()).expect("rocm"),
                    pairs,
                    as_rocm(out.as_ref()).expect("rocm"),
                    hidden,
                    inter,
                    gate_stride as u64,
                    down_stride as u64,
                    fmt,
                )
                .expect("grey rook");
                dev.synchronize();
            };
            let read_out = || -> Vec<f32> {
                as_rocm(out.as_ref())
                    .expect("rocm")
                    .copy_to_host()
                    .expect("out")
                    .chunks_exact(4)
                    .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            };
            launch(gate.as_ref());
            let got = read_out();

            // Composed FP64 reference: gate/up -> SiLU in f32 -> E4M3 -> down.
            // Weights enter at their E4M3 value (the only thing the kernel can
            // store), so the format's own weight rounding is not scored as error.
            let mut rels: Vec<f64> = Vec::new();
            let (mut num2, mut den2) = (0f64, 0f64);
            for p in 0..pairs {
                let tok_i = toks[p] as usize;
                let e = exps[p] as usize;
                let a_row = &act[tok_i * hidden..(tok_i + 1) * hidden];
                let act_mid: Vec<f32> = (0..inter)
                    .map(|j| {
                        let mut gv = 0f64;
                        let mut uv = 0f64;
                        for kk in 0..hidden {
                            let a8 = e4m3_decode(e4m3_encode(a_row[kk])) as f64;
                            let g = grid_byte_at(&gate_blob, e * inter + j, kk, hidden, fmt) as f32;
                            let u = grid_byte_at(&up_blob, e * inter + j, kk, hidden, fmt) as f32;
                            let wg = w_gate[e * inter * hidden + j * hidden + kk] as f64
                                * (e4m3_decode(e4m3_encode(g)) as f64 / g as f64);
                            let wu = w_up[e * inter * hidden + j * hidden + kk] as f64
                                * (e4m3_decode(e4m3_encode(u)) as f64 / u as f64);
                            gv += a8 * wg;
                            uv += a8 * wu;
                        }
                        let g32 = gv as f32;
                        (g32 / (1.0f32 + (-g32).exp())) * (uv as f32)
                    })
                    .collect();
                for c in 0..hidden {
                    let mut want = 0f64;
                    for kk in 0..inter {
                        let a8 = e4m3_decode(e4m3_encode(act_mid[kk])) as f64;
                        let d = grid_byte_at(&down_blob, e * hidden + c, kk, inter, fmt) as f32;
                        let wd = w_down[e * hidden * inter + c * inter + kk] as f64
                            * (e4m3_decode(e4m3_encode(d)) as f64 / d as f64);
                        want += a8 * wd;
                    }
                    let g = got[p * hidden + c] as f64;
                    num2 += (g - want) * (g - want);
                    den2 += want * want;
                    if want.abs() > 1.0 {
                        rels.push((g - want).abs() / want.abs());
                    }
                }
            }
            rels.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median_rel = if rels.is_empty() {
                0.0
            } else {
                rels[rels.len() / 2]
            };
            let rel_l2 = (num2 / den2).sqrt();
            eprintln!(
                "[grey-rook] fmt={fmt} hidden={hidden} inter={inter} rel_l2={rel_l2:.2e} median_rel={median_rel:.2e}"
            );
            assert!(
                median_rel <= 1e-5,
                "GreyRook median rel {median_rel:e} at hidden={hidden} inter={inter}"
            );
            assert!(
                rel_l2 <= 1e-5,
                "GreyRook rel-L2 {rel_l2:e} at hidden={hidden} inter={inter}"
            );

            // Mutation proof: corrupting expert 0's first weight block must move
            // the output (the oracle keeps the original bytes). Several bytes
            // across the block, because a single grid index or scale bit can be a
            // no-op (two grid entries may round to the same E4M3 codes; a block
            // scale may be zero).
            let mut mutated = gate_blob.clone();
            let span = gate_stride.min(8192);
            for i in (0..span).step_by(7) {
                mutated[i] ^= 0x5A;
            }
            let gate_m = upload(
                &dev,
                &mutated,
                ArithType::U8,
                Shape::new(vec![mutated.len()]),
            );
            launch(gate_m.as_ref());
            let got_m = read_out();
            let mut max_delta = 0f32;
            for (a, b) in got_m.iter().zip(&got) {
                max_delta = max_delta.max((a - b).abs());
            }
            eprintln!(
                "[grey-rook] fmt={fmt} hidden={hidden} mutation max_delta={max_delta:e} got0={} gotm0={}",
                got[0], got_m[0]
            );
            assert!(
                max_delta > 1e-3,
                "a scale mutation must move the output (delta {max_delta:e})"
            );
        }
    }
}

/// Fragment-ABI probe: one FP8 MMA with known operands, full C tile checked
/// against the host. Pins the A/B/C element mapping the kernel relies on.
#[test]
fn grey_probe_maps_the_fp8_fragment_abi() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    }
    let _lock = gpu_test_lock();
    let dev = RocmDevice::shared(0);
    let a: Vec<f32> = (0..256)
        .map(|i| (((i / 16) * 3 + (i % 16) * 5) % 7) as f32 - 3.0)
        .collect();
    let bt: Vec<f32> = (0..256)
        .map(|i| (((i / 16) + 2 * (i % 16)) % 5) as f32 - 2.0)
        .collect();
    let a8: Vec<u8> = a.iter().map(|&v| e4m3_encode(v)).collect();
    let b8: Vec<u8> = bt.iter().map(|&v| e4m3_encode(v)).collect();
    let a_dev = upload(&dev, &a8, ArithType::U8, Shape::new(vec![16, 16]));
    let b_dev = upload(&dev, &b8, ArithType::U8, Shape::new(vec![16, 16]));
    let c_dev = upload(
        &dev,
        &f32_bytes(&vec![0.0; 256]),
        ArithType::F32,
        Shape::new(vec![16, 16]),
    );
    dev.launch_grey_probe(
        as_rocm(a_dev.as_ref()).unwrap(),
        as_rocm(b_dev.as_ref()).unwrap(),
        as_rocm(c_dev.as_ref()).unwrap(),
    )
    .unwrap();
    dev.synchronize();
    let got: Vec<f32> = as_rocm(c_dev.as_ref())
        .unwrap()
        .copy_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut worst = 0f64;
    for m in 0..16 {
        for n in 0..16 {
            let mut want = 0f64;
            for k in 0..16 {
                want += e4m3_decode(e4m3_encode(a[m * 16 + k])) as f64
                    * e4m3_decode(e4m3_encode(bt[n * 16 + k])) as f64;
            }
            let g = got[m * 16 + n] as f64;
            worst = worst.max((g - want).abs() / want.abs().max(1e-3));
        }
    }
    eprintln!("[grey-probe] worst_rel={worst:.3e}");
    assert!(
        worst <= 1e-3,
        "FP8 fragment ABI mapping drifted: worst_rel {worst:e}"
    );
}
