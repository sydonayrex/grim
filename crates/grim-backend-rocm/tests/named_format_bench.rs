//! Throughput of the named grim quant formats through their production
//! `quantized_matmul` routes, on the same shapes as the 19-format GGML sweep
//! so the effective weight-stream bandwidth is directly comparable.
//!
//! Formats with no host packer in this harness (Rook MXFP4, Magpie MXFP8) are
//! reported by geometry only. Gated on `GRIM_GPU_TEST=1`.

use grim_backend_rocm::RocmDevice;
use grim_tensor::{ArithType, DType, MemoryOps, QuantFormat, QuantOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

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

fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = Lcg(seed);
    (0..n).map(|_| s.next_f32()).collect()
}

fn time_ms(dev: &RocmDevice, reps: usize, mut f: impl FnMut()) -> f64 {
    dev.synchronize();
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        f();
    }
    dev.synchronize();
    t0.elapsed().as_secs_f64() * 1000.0 / reps as f64
}

/// Length-prefixed framing used by the block/int formats:
/// `[u64 codes_len][codes][u64 scales_len][scales]`.
fn frame(codes: &[u8], scales: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + codes.len() + scales.len());
    out.extend_from_slice(&(codes.len() as u64).to_le_bytes());
    out.extend_from_slice(codes);
    out.extend_from_slice(&(scales.len() as u64).to_le_bytes());
    out.extend_from_slice(scales);
    out
}

fn run(
    dev: &RocmDevice,
    name: &str,
    qf: QuantFormat,
    storage: Storage,
    blob: Vec<u8>,
    bpw: f64,
    n: usize,
    k: usize,
) {
    let w_st = match MemoryOps::from_cpu_bytes(
        dev,
        &blob,
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage,
        },
    ) {
        Ok(s) => s,
        Err(e) => {
            println!("[named] {name:<11}: upload failed: {e}");
            return;
        }
    };
    for m in [1usize, 4, 8, 64] {
        let a = rand_vec(m * k, 0x77 ^ m as u64);
        let a_st = match MemoryOps::from_cpu_bytes(
            dev,
            unsafe { std::slice::from_raw_parts(a.as_ptr() as *const u8, a.len() * 4) },
            &Shape::new(vec![m, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        ) {
            Ok(s) => s,
            Err(e) => {
                println!("[named] {name:<11} m={m}: act upload failed: {e}");
                continue;
            }
        };
        let launch = |qf: QuantFormat| {
            dev.quantized_matmul(&*a_st, &*w_st, &[], qf, &Shape::new(vec![m, n]))
                .map(|(o, _h)| drop(o))
        };
        if let Err(e) = launch(qf) {
            println!("[named] {name:<11} m={m}: route failed: {e}");
            continue;
        }
        dev.synchronize();
        let ms = time_ms(dev, 3, || {
            launch(qf).expect("named matmul");
        });
        // Effective weight-stream bandwidth: one full weight read per M tile
        // (the 64-row tile is the production route for these formats), plus
        // activations and output.
        let mtiles = m.div_ceil(64);
        let wbytes = n as f64 * k as f64 * bpw / 8.0;
        let act = (m * k * 4 + m * (k / 32) * 36 + m * n * 4) as f64;
        let gbs = (mtiles as f64 * wbytes + act) / (ms * 1e-3) / 1e9;
        println!(
            "[named] {name:<11} m={m:<4} n={n} k={k}: {ms:>9.3} ms | {gbs:>7.1} GB/s | {:.1} TF",
            2.0 * (m * n * k) as f64 / (ms * 1e-3) / 1e12
        );
    }
}

#[test]
fn named_formats_throughput() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let (n, k) = (4096usize, 4096usize);
    let w = rand_vec(n * k, 0x2222);

    // PQ2_0: 2.125 bpw, 128 values per 34-byte block, codebook (q-1)*d.
    // No host packer exists, so the blocks are synthesized with a small finite
    // fp16 scale (the engine's correctness on such bytes is oracle-covered).
    {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut pq = Vec::with_capacity((n * k / 128) * 34);
        for _ in 0..(n * k / 128) {
            let mut b = [0u8; 34];
            for x in b.iter_mut() {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *x = (rng >> 33) as u8;
            }
            b[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
            pq.extend_from_slice(&b);
        }
        run(
            &dev,
            "pq2_0",
            QuantFormat::Q8_0,
            Storage::Block(grim_tensor::BlockDtype::Pq2_0),
            pq,
            2.125,
            n,
            k,
        );
    }

    // TreePie: 5.0 bpw, 32 values per 20-byte group.
    let tp = grim_quant::tree_pie::pack_tree_pie_bytes(&w);
    run(
        &dev,
        "treepie",
        QuantFormat::TreePie,
        Storage::FloatPack(grim_tensor::FloatPackScheme::TreePie),
        tp,
        5.0,
        n,
        k,
    );

    // GreyRaven: FP8 E4M3 2:4 sparse, 4.75 bpw.
    match grim_quant::grey_raven::sparsify_2_4_flat(&w) {
        Ok(sp) => {
            let blob = grim_quant::grey_raven::pack_grey_raven(&sp);
            run(
                &dev,
                "greyraven",
                QuantFormat::Fp8Sparse24,
                Storage::Block(grim_tensor::BlockDtype::Fp8Sparse24),
                blob,
                4.75,
                n,
                k,
            );
        }
        Err(e) => println!("[named] greyraven: sparsify failed: {e}"),
    }

    // WhiteCrow: W4A4 OSTQuant u4 x u4, group 128 (4.5 bpw). `quant_whitecrow`
    // emits interleaved 67-byte groups; the device blob is the three planes
    // with u64 length prefixes: [qw][scales][zeros].
    match grim_quant::quant_whitecrow(&w) {
        Ok(blob) => {
            let mut qw = Vec::new();
            let mut sc = Vec::new();
            let mut zr = Vec::new();
            for g in blob.chunks(67) {
                qw.extend_from_slice(&g[0..64]);
                sc.extend_from_slice(&g[64..66]);
                zr.push(g[66]);
            }
            let mut framed = Vec::new();
            framed.extend_from_slice(&(qw.len() as u64).to_le_bytes());
            framed.extend_from_slice(&qw);
            framed.extend_from_slice(&(sc.len() as u64).to_le_bytes());
            framed.extend_from_slice(&sc);
            framed.extend_from_slice(&(zr.len() as u64).to_le_bytes());
            framed.extend_from_slice(&zr);
            run(
                &dev,
                "whitecrow",
                QuantFormat::W4A4OstQuant,
                Storage::W4A4OstQuant(grim_tensor::dtype::OstQuantConfig { group_size: 128 }),
                framed,
                4.5,
                n,
                k,
            );
        }
        Err(e) => println!("[named] whitecrow: pack failed: {e}"),
    }

    // ForestRaven: per-row absmax int8 (8 bpw + per-row fp32 scales).
    match grim_quant::quant_forest_per_channel(&w, n, k) {
        Ok((codes, scales)) => run(
            &dev,
            "forestraven",
            QuantFormat::Int8PerChannel,
            Storage::Block(grim_tensor::BlockDtype::Int8PerChannel),
            frame(&codes, &scales),
            8.0,
            n,
            k,
        ),
        Err(e) => println!("[named] forestraven: pack failed: {e}"),
    }

    // Geometry-only entries: no host packer in this harness.
    println!("[named] rook        (MXFP4): 4.25 bpw - no host packer in this harness, not measured");
    println!("[named] magpie      (MXFP8): 8.125 bpw - no host packer in this harness, not measured");
    Ok(())
}
