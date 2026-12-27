//! IceRaven parity: the persistent, pair-count-adaptive dispatch must produce
//! bitwise the same `pair_out` as the WhiteRaven MoE kernel it forks, for every
//! pair count and for both adaptive wave choices.
//!
//! RUN (GPU):
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 \
//!   cargo test --release -p grim-backend-rocm --test ice_raven_parity -- --nocapture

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

/// Deterministic pseudo-random bytes that stay finite E4M3 codes (exp != 0xF).
fn e4m3_codes(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 16) as u8) & 0x7E
        })
        .collect()
}

#[test]
fn ice_raven_is_bitwise_equal_to_whiteraven_moe() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    }
    let _lock = gpu_test_lock();
    let dev = RocmDevice::shared(0);
    let n_exp = 4usize;
    // (rows, top_k, hidden, inter): the two wave-count bands, odd K-step counts
    // (hidden=80 -> hb=5, inter=48 -> ib=3), partial N groups on both phases,
    // exact multiples with no tail, and the production shape.
    for &(rows, k, hidden, inter) in &[
        (3usize, 2usize, 64usize, 32usize),
        (64, 8, 64, 32),
        (5, 3, 80, 48),
        (4, 4, 128, 128),
        (2, 4, 2048, 512),
        (1, 8, 2048, 512),
    ] {
        // gate/up blob per expert: [inter/16][hidden/16] tiles of 256 B.
        let gu_stride = (inter / 16) * (hidden / 16) * 256;
        // down blob per expert: [hidden/16][inter/16] tiles.
        let d_stride = (hidden / 16) * (inter / 16) * 256;
        let gate = upload(
            &dev,
            &e4m3_codes(gu_stride * n_exp, 7),
            ArithType::U8,
            Shape::new(vec![gu_stride * n_exp]),
        );
        let up = upload(
            &dev,
            &e4m3_codes(gu_stride * n_exp, 11),
            ArithType::U8,
            Shape::new(vec![gu_stride * n_exp]),
        );
        let down = upload(
            &dev,
            &e4m3_codes(d_stride * n_exp, 13),
            ArithType::U8,
            Shape::new(vec![d_stride * n_exp]),
        );

        let pairs = rows * k;
        let act: Vec<f32> = (0..rows * hidden)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.031)
            .collect();
        let act = upload(
            &dev,
            &f32_bytes(&act),
            ArithType::F32,
            Shape::new(vec![rows, hidden]),
        );
        let toks: Vec<u32> = (0..pairs).map(|i| (i % rows) as u32).collect();
        let exps: Vec<u32> = (0..pairs).map(|i| (i % n_exp) as u32).collect();
        let wts: Vec<f32> = (0..pairs).map(|i| 0.5 + 0.01 * i as f32).collect();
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
        let base = upload(
            &dev,
            &f32_bytes(&vec![0.0; pairs * hidden]),
            ArithType::F32,
            Shape::new(vec![pairs, hidden]),
        );
        let ice = upload(
            &dev,
            &f32_bytes(&vec![0.0; pairs * hidden]),
            ArithType::F32,
            Shape::new(vec![pairs, hidden]),
        );

        dev.moe_fused_dispatch_whiteraven_into(
            as_rocm(act.as_ref()).expect("rocm"),
            as_rocm(gate.as_ref()).expect("rocm"),
            as_rocm(up.as_ref()).expect("rocm"),
            as_rocm(down.as_ref()).expect("rocm"),
            as_rocm(tok.as_ref()).expect("rocm"),
            as_rocm(exp.as_ref()).expect("rocm"),
            as_rocm(w.as_ref()).expect("rocm"),
            pairs,
            as_rocm(base.as_ref()).expect("rocm"),
            hidden,
            inter,
            gu_stride as u64,
            d_stride as u64,
        )
        .expect("whiteraven moe");
        dev.launch_ice_raven_moe_dispatch(
            as_rocm(act.as_ref()).expect("rocm"),
            as_rocm(gate.as_ref()).expect("rocm"),
            as_rocm(up.as_ref()).expect("rocm"),
            as_rocm(down.as_ref()).expect("rocm"),
            as_rocm(tok.as_ref()).expect("rocm"),
            as_rocm(exp.as_ref()).expect("rocm"),
            as_rocm(w.as_ref()).expect("rocm"),
            pairs,
            as_rocm(ice.as_ref()).expect("rocm"),
            hidden,
            inter,
            gu_stride as u64,
            d_stride as u64,
        )
        .expect("ice raven moe");
        dev.synchronize();

        let b = as_rocm(base.as_ref())
            .expect("rocm")
            .copy_to_host()
            .expect("base out");
        let i = as_rocm(ice.as_ref())
            .expect("rocm")
            .copy_to_host()
            .expect("ice out");
        let b: Vec<f32> = b
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let i: Vec<f32> = i
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(b.len(), pairs * hidden);
        let mut mism = 0usize;
        for (x, y) in b.iter().zip(i.iter()) {
            if x.to_bits() != y.to_bits() {
                mism += 1;
            }
        }
        let waves = grim_backend_rocm::kernels::ice_raven::ice_raven_waves(pairs);
        eprintln!(
            "[ice-raven] pairs={pairs} hidden={hidden} inter={inter} waves={waves} mismatches={mism}"
        );
        assert_eq!(
            mism, 0,
            "IceRaven must be bitwise equal to WhiteRaven MoE at {pairs} pairs, hidden={hidden} inter={inter}"
        );
    }
}

/// Pair-count sweep: the persistent/adaptive kernel against the per-pair base it
/// forks. Same blobs, same routing, warm launches, min of the timed samples.
///
/// RUN (GPU): GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 \
///   cargo test --release -p grim-backend-rocm --test ice_raven_parity -- --ignored --nocapture
#[test]
#[ignore]
fn ice_raven_vs_whiteraven_pair_count_bench() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    }
    let _lock = gpu_test_lock();
    let dev = RocmDevice::shared(0);
    let (hidden, inter, n_exp, k) = (2048usize, 512usize, 256usize, 8usize);
    let gu_stride = (inter / 16) * (hidden / 16) * 256;
    let d_stride = (hidden / 16) * (inter / 16) * 256;
    let gate = upload(
        &dev,
        &e4m3_codes(gu_stride * n_exp, 7),
        ArithType::U8,
        Shape::new(vec![gu_stride * n_exp]),
    );
    let up = upload(
        &dev,
        &e4m3_codes(gu_stride * n_exp, 11),
        ArithType::U8,
        Shape::new(vec![gu_stride * n_exp]),
    );
    let down = upload(
        &dev,
        &e4m3_codes(d_stride * n_exp, 13),
        ArithType::U8,
        Shape::new(vec![d_stride * n_exp]),
    );
    for &pairs in &[8usize, 64, 512, 2048, 8192] {
        let rows = pairs / k;
        let act: Vec<f32> = (0..rows * hidden)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.031)
            .collect();
        let act = upload(
            &dev,
            &f32_bytes(&act),
            ArithType::F32,
            Shape::new(vec![rows, hidden]),
        );
        let toks: Vec<u32> = (0..pairs).map(|i| (i / k) as u32).collect();
        let exps: Vec<u32> = (0..pairs).map(|i| ((i / k) * 7 % n_exp) as u32).collect();
        let wts: Vec<f32> = vec![1.0; pairs];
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
        let run_base = || {
            dev.moe_fused_dispatch_whiteraven_into(
                as_rocm(act.as_ref()).expect("rocm"),
                as_rocm(gate.as_ref()).expect("rocm"),
                as_rocm(up.as_ref()).expect("rocm"),
                as_rocm(down.as_ref()).expect("rocm"),
                as_rocm(tok.as_ref()).expect("rocm"),
                as_rocm(exp.as_ref()).expect("rocm"),
                as_rocm(w.as_ref()).expect("rocm"),
                pairs,
                as_rocm(out.as_ref()).expect("rocm"),
                hidden,
                inter,
                gu_stride as u64,
                d_stride as u64,
            )
            .expect("base");
        };
        let run_ice = || {
            dev.launch_ice_raven_moe_dispatch(
                as_rocm(act.as_ref()).expect("rocm"),
                as_rocm(gate.as_ref()).expect("rocm"),
                as_rocm(up.as_ref()).expect("rocm"),
                as_rocm(down.as_ref()).expect("rocm"),
                as_rocm(tok.as_ref()).expect("rocm"),
                as_rocm(exp.as_ref()).expect("rocm"),
                as_rocm(w.as_ref()).expect("rocm"),
                pairs,
                as_rocm(out.as_ref()).expect("rocm"),
                hidden,
                inter,
                gu_stride as u64,
                d_stride as u64,
            )
            .expect("ice");
        };
        let iters = if pairs > 2048 { 5 } else { 20 };

        // Two arms, same process, alternating samples: the per-pair base and
        // IceRaven at its adaptive wave count.
        let time_arm = |run: &dyn Fn()| -> f64 {
            run();
            dev.synchronize();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                for _ in 0..iters {
                    run();
                }
                dev.synchronize();
                best = best.min(t.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }
            best
        };
        let t_base = time_arm(&run_base);
        let t_ice = time_arm(&run_ice);
        let waves = grim_backend_rocm::kernels::ice_raven::ice_raven_waves(pairs);
        eprintln!(
            "[ice-bench] pairs={pairs:<5} waves={waves} base={t_base:9.1} us ice={t_ice:9.1} us ({:.3}x)",
            t_base / t_ice
        );
    }
}

// ─── IceRaven IU4: exact-expression gate ────────────────────────────────────

/// The u4 activation quantizer, mirrored from the kernel (and from
/// grim_quantize_u4_group128): amax over the 128-group, d = amax/7 with the
/// 1e-9 guard, round-half-away clamp(-8, 7), LSB-first packing, integer sum.
fn quant_u4_group(v: &[f32]) -> (Vec<u32>, f32, i32) {
    let amax = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let d = amax / 7.0;
    let inv = if amax > 1e-9 { 7.0 / amax } else { 0.0 };
    let mut codes = vec![0u32; 16];
    let mut s = 0i32;
    for w in 0..16 {
        let mut word = 0u32;
        for e in 0..8 {
            let q = (v[w * 8 + e] * inv).round().clamp(-8.0, 7.0) as i32;
            s += q;
            word |= ((q as u32) & 0xF) << (4 * e);
        }
        codes[w] = word;
    }
    (codes, d, s)
}

/// Per-expert u4 weight triple for one projection: `rows` columns (outputs),
/// `cols` K elements.
struct U4W {
    qw: Vec<u32>,
    sc: Vec<u16>,
    zr: Vec<u8>,
}

fn build_u4(rows: usize, cols: usize, seed: u64) -> U4W {
    let ng = cols / 128;
    let wpc = cols / 8;
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let mut w = U4W {
        qw: vec![0u32; rows * wpc],
        sc: vec![0u16; rows * ng],
        zr: vec![0u8; rows * ng],
    };
    for c in 0..rows {
        for wi in 0..wpc {
            let mut word = 0u32;
            for e in 0..8 {
                word |= (next() & 0xF) << (4 * e);
            }
            w.qw[c * wpc + wi] = word;
        }
        for g in 0..ng {
            let scf = 0.01 + ((next() >> 8) as f32 / (1u32 << 24) as f32) * 0.25;
            w.sc[c * ng + g] = (scf.to_bits() >> 16) as u16;
            w.zr[c * ng + g] = (next() % 16) as u8;
        }
    }
    w
}

/// Frame one expert's triple as `[u64][qw][u64][sc][u64][zr]`.
fn frame_u4(w: &U4W, out: &mut Vec<u8>) {
    out.extend_from_slice(&((w.qw.len() * 4) as u64).to_le_bytes());
    for x in &w.qw {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.extend_from_slice(&((w.sc.len() * 2) as u64).to_le_bytes());
    for x in &w.sc {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.extend_from_slice(&(w.zr.len() as u64).to_le_bytes());
    out.extend_from_slice(&w.zr);
}

/// Unpack the 16 code words of one group to 128 signed codes.
fn unpack_group(words: &[u32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(128);
    for &w in words {
        for e in 0..8 {
            let q = ((w >> (4 * e)) & 0xF) as i32;
            out.push(if q >= 8 { q - 16 } else { q });
        }
    }
    out
}

fn u4_dot(acodes: &[u32], bw: &[u32], g: usize) -> i64 {
    // Activations are signed two's-complement nibbles; weights are unsigned
    // 0..15 with the affine zero applied by the correction term.
    let a = unpack_group(&acodes[g * 16..g * 16 + 16]);
    let mut b = Vec::with_capacity(128);
    for &w in &bw[g * 16..g * 16 + 16] {
        for e in 0..8 {
            b.push(((w >> (4 * e)) & 0xF) as i64);
        }
    }
    a.iter().zip(&b).map(|(x, y)| *x as i64 * y).sum()
}

fn bf16_f64(v: u16) -> f64 {
    f32::from_bits((v as u32) << 16) as f64
}

/// FP64 host reference for the IU4 IceRaven expression: the activation is
/// quantized exactly as the kernel does, gate/up are corrected per group, the
/// SiLU product is rounded back to f32 (the kernel stores it in f32), then the
/// down projection repeats the corrected group sum.
fn oracle_iu4(act: &[f32], hidden: usize, inter: usize, gw: &U4W, uw: &U4W, dw: &U4W) -> Vec<f64> {
    let hg = hidden / 128;
    let ig = inter / 128;
    let mut acodes = Vec::with_capacity(hg * 16);
    let mut ascale = Vec::with_capacity(hg);
    let mut asum = Vec::with_capacity(hg);
    for g in 0..hg {
        let (c, d, s) = quant_u4_group(&act[g * 128..(g + 1) * 128]);
        acodes.extend_from_slice(&c);
        ascale.push(d);
        asum.push(s);
    }
    let mut act_mid = vec![0f32; inter];
    for j in 0..inter {
        let mut gv = 0f64;
        let mut uv = 0f64;
        for g in 0..hg {
            let da = ascale[g] as f64;
            let sa = asum[g] as f64;
            let dg = bf16_f64(gw.sc[j * hg + g]);
            let zg = gw.zr[j * hg + g] as f64;
            gv += da * dg * (u4_dot(&acodes, &gw.qw[j * hg * 16..], g) as f64 - zg * sa);
            let du = bf16_f64(uw.sc[j * hg + g]);
            let zu = uw.zr[j * hg + g] as f64;
            uv += da * du * (u4_dot(&acodes, &uw.qw[j * hg * 16..], g) as f64 - zu * sa);
        }
        let g32 = gv as f32;
        act_mid[j] = (g32 / (1.0f32 + (-g32).exp())) * (uv as f32);
    }
    let mut bscale = Vec::with_capacity(ig);
    let mut bsum = Vec::with_capacity(ig);
    let mut bcodes = Vec::with_capacity(ig * 16);
    for g in 0..ig {
        let (c, d, s) = quant_u4_group(&act_mid[g * 128..(g + 1) * 128]);
        bcodes.extend_from_slice(&c);
        bscale.push(d);
        bsum.push(s);
    }
    (0..hidden)
        .map(|c| {
            let mut acc = 0f64;
            for g in 0..ig {
                let da = bscale[g] as f64;
                let sa = bsum[g] as f64;
                let dd = bf16_f64(dw.sc[c * ig + g]);
                let zd = dw.zr[c * ig + g] as f64;
                acc += da * dd * (u4_dot(&bcodes, &dw.qw[c * ig * 16..], g) as f64 - zd * sa);
            }
            acc
        })
        .collect()
}

#[test]
fn ice_raven_iu4_matches_the_exact_expression() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    }
    let _lock = gpu_test_lock();
    let dev = RocmDevice::shared(0);
    let n_exp = 4usize;

    for &(rows, k, hidden, inter) in &[
        (2usize, 4usize, 128usize, 128usize),
        (3, 2, 256, 128),
        (1, 8, 2048, 512),
    ] {
        let pairs = rows * k;
        let mut gate_blob = Vec::new();
        let mut up_blob = Vec::new();
        let mut down_blob = Vec::new();
        let mut gate_w = Vec::new();
        let mut up_w = Vec::new();
        let mut down_w = Vec::new();
        for e in 0..n_exp {
            let gw = build_u4(inter, hidden, 0x61 ^ e as u64);
            let uw = build_u4(inter, hidden, 0x62 ^ e as u64);
            let dw = build_u4(hidden, inter, 0x63 ^ e as u64);
            frame_u4(&gw, &mut gate_blob);
            frame_u4(&uw, &mut up_blob);
            frame_u4(&dw, &mut down_blob);
            gate_w.push(gw);
            up_w.push(uw);
            down_w.push(dw);
        }
        let gate_stride = gate_blob.len() / n_exp;
        let down_stride = down_blob.len() / n_exp;
        // The kernel derives scale/zero offsets from the qw length, so every
        // expert segment must be exactly its share of the blob.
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

        let run = |out_holder: &Box<dyn BackendStorage>| {
            dev.launch_ice_raven_iu4_moe_dispatch(
                as_rocm(act_r.as_ref()).expect("rocm"),
                as_rocm(gate.as_ref()).expect("rocm"),
                as_rocm(up.as_ref()).expect("rocm"),
                as_rocm(down.as_ref()).expect("rocm"),
                as_rocm(tok.as_ref()).expect("rocm"),
                as_rocm(exp.as_ref()).expect("rocm"),
                as_rocm(w.as_ref()).expect("rocm"),
                pairs,
                as_rocm(out_holder.as_ref()).expect("rocm"),
                hidden,
                inter,
                gate_stride as u64,
                down_stride as u64,
            )
            .expect("ice raven iu4");
            dev.synchronize();
        };
        run(&out);
        let got: Vec<f32> = as_rocm(out.as_ref())
            .expect("rocm")
            .copy_to_host()
            .expect("out")
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let mut worst_rel = 0f64;
        let (mut num2, mut den2) = (0f64, 0f64);
        for p in 0..pairs {
            let tok_i = toks[p] as usize;
            let e = exps[p] as usize;
            let want = oracle_iu4(
                &act[tok_i * hidden..(tok_i + 1) * hidden],
                hidden,
                inter,
                &gate_w[e],
                &up_w[e],
                &down_w[e],
            );
            for (c, wv) in want.iter().enumerate() {
                let g = got[p * hidden + c] as f64;
                num2 += (g - wv) * (g - wv);
                den2 += wv * wv;
                if wv.abs() > 0.1 {
                    worst_rel = worst_rel.max((g - wv).abs() / wv.abs());
                }
            }
        }
        let rel_l2 = (num2 / den2).sqrt();
        eprintln!(
            "[ice-iu4] rows={rows} k={k} hidden={hidden} inter={inter} rel_l2={rel_l2:.2e} worst_rel={worst_rel:.2e}"
        );
        assert!(
            rel_l2 <= 1e-4,
            "IU4 rel-L2 {rel_l2:e} at hidden={hidden} inter={inter}"
        );
        assert!(
            worst_rel <= 1e-2,
            "IU4 worst element rel {worst_rel:e} at hidden={hidden} inter={inter}"
        );

        // Mutation proof: one flipped bf16 scale exponent bit in the device
        // blob must break the gate (the oracle still sees the original). A
        // single nibble flip can be a no-op when its activation code is zero,
        // a scale cannot.
        let mut mutated = gate_blob.clone();
        let qw_bytes = (inter * (hidden / 8) * 4) as usize;
        mutated[8 + qw_bytes + 8 + 1] ^= 0x40;
        let gate_m = upload(
            &dev,
            &mutated,
            ArithType::U8,
            Shape::new(vec![mutated.len()]),
        );
        dev.launch_ice_raven_iu4_moe_dispatch(
            as_rocm(act_r.as_ref()).expect("rocm"),
            as_rocm(gate_m.as_ref()).expect("rocm"),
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
        )
        .expect("ice raven iu4 mutated");
        dev.synchronize();
        let got_m: Vec<f32> = as_rocm(out.as_ref())
            .expect("rocm")
            .copy_to_host()
            .expect("out")
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut max_delta = 0f32;
        for (a, b) in got_m.iter().zip(&got) {
            max_delta = max_delta.max((a - b).abs());
        }
        eprintln!("[ice-iu4] mutation max delta {max_delta:e}");
        assert!(
            max_delta > 1e-3,
            "one nibble flip must move the output (delta {max_delta:e})"
        );
    }
}
