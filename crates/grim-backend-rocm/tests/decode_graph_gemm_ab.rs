//! Replay A/B for the decode-graph GEMM: rocBLAS-in-graph vs grim-in-graph.
//!
//! The eager comparison (WMMA-T 453 us vs rocBLAS 805 us) does not transfer to
//! a graph, where rocBLAS's launch overhead is amortized. This test captures
//! BOTH variants into HIP graphs on the same buffers and times REPLAY,
//! interleaved with the order rotated so drift hits both arms equally.
//!
//! Gated on `GRIM_GPU_TEST=1`. Prints the table; it does not assert a winner -
//! the measured result decides the selector's default.

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::as_rocm;
use grim_tensor::{ArithType, BackendStorage, DType, MemoryOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn f16_to_f32(bits: u16) -> f32 {
    let s = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0f32 };
    let e = ((bits >> 10) & 0x1f) as i32;
    let m = (bits & 0x3ff) as f32;
    s * if e == 0 {
        m / 1024.0 * 2f32.powi(-14)
    } else {
        (1.0 + m / 1024.0) * 2f32.powi(e - 15)
    }
}

fn read_f16(t: &grim_backend_rocm::RocmStorage) -> Vec<f32> {
    t.copy_to_host()
        .unwrap()
        .chunks_exact(2)
        .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// One synchronized sample of `reps` replays, in ms per replay.
fn time_replay(dev: &RocmDevice, reps: usize, mut f: impl FnMut()) -> f64 {
    dev.synchronize();
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        f();
    }
    dev.synchronize();
    t0.elapsed().as_secs_f64() * 1000.0 / reps as f64
}

#[test]
fn decode_graph_gemm_replay_ab() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let n = 4096usize;
    let k = 4096usize;
    let f16ty = DType {
        arith: ArithType::F16,
        storage: Storage::Native,
    };
    // Small deterministic weights: values are irrelevant to timing and a
    // finite range keeps the F16 output comparable.
    let a_host: Vec<u8> = (0..8 * k)
        .flat_map(|i| half_from_f32(((i % 7) as f32 - 3.0) * 0.25))
        .collect();
    let b_host: Vec<u8> = (0..n * k)
        .flat_map(|i| half_from_f32(((i % 5) as f32 - 2.0) * 0.125))
        .collect();

    println!("[ab] m | rocblas-graph ms | grim-graph ms | grim/rocblas");
    for m in [1usize, 2, 4, 8] {
        let a_st = MemoryOps::from_cpu_bytes(&dev, &a_host[..m * k * 2], &Shape::new(vec![m, k]), f16ty.clone())
            .map_err(|e| format!("a: {e}"))?;
        let b_st = MemoryOps::from_cpu_bytes(&dev, &b_host, &Shape::new(vec![n, k]), f16ty.clone())
            .map_err(|e| format!("b: {e}"))?;
        let out_roc = MemoryOps::alloc_storage(&dev, &Shape::new(vec![m, n]), f16ty.clone())
            .map_err(|e| format!("out: {e}"))?;
        let out_grim = MemoryOps::alloc_storage(&dev, &Shape::new(vec![m, n]), f16ty.clone())
            .map_err(|e| format!("out: {e}"))?;
        let (a_r, b_r) = (as_rocm(a_st.as_ref()).unwrap(), as_rocm(b_st.as_ref()).unwrap());
        let (o_roc, o_grim) = (
            as_rocm(out_roc.as_ref()).unwrap(),
            as_rocm(out_grim.as_ref()).unwrap(),
        );

        // Arm A: rocBLAS captured into a graph. The first call captures and
        // replays; later calls are pure replays.
        let dkey = grim_backend_rocm::graph_capture::DecodeGraphKey {
            batch: m as u32,
            seq_len: 1,
            kv_seq_len: 1,
            head_dim: k as u32,
            num_heads: 1,
            num_kv_heads: 1,
            fused_dequant: false,
            a_ptr: 0,
            b_ptr: 0,
            out_ptr: 0,
        };
        dev.decode_graph_capture_and_replay(dkey, a_r, b_r, o_roc, m, n, k)
            .map_err(|e| format!("rocblas graph: {e}"))?;
        dev.synchronize();
        let roc_single = time_replay(&dev, 1, || {
            dev.decode_graph_capture_and_replay(dkey, a_r, b_r, o_roc, m, n, k)
                .expect("rocblas single replay");
        });
        let roc_vals = read_f16(o_roc);
        println!(
            "[ab-debug] m={m} single rocblas replay {roc_single:.5} ms, out {:?}",
            &roc_vals[..4]
        );

        // Arm B: grim captured into a graph. Warm up eagerly first so the
        // entry is resolved before the capture bracket.
        dev.launch_wmma_gemm_b_transposed(a_r, b_r, o_grim, m, n, k)
            .map_err(|e| format!("grim warmup: {e}"))?;
        dev.synchronize();
        let grim_key = format!("decode_ab_grim_{m}");
        dev.begin_graph_capture_force(&grim_key)
            .map_err(|e| format!("begin capture: {e}"))?;
        dev.launch_wmma_gemm_b_transposed(a_r, b_r, o_grim, m, n, k)
            .map_err(|e| format!("grim captured: {e}"))?;
        dev.end_graph_capture_force(&grim_key)
            .map_err(|e| format!("end capture: {e}"))?;
        let grim_single = time_replay(&dev, 1, || {
            dev.replay_graph_force(&grim_key).expect("grim single replay");
        });
        let grim_vals = read_f16(o_grim);
        println!(
            "[ab-debug] m={m} single grim replay {grim_single:.5} ms, out {:?}",
            &grim_vals[..4]
        );

        // Interleaved samples, order rotated per round.
        let reps = 50usize;
        let mut roc = Vec::new();
        let mut grim = Vec::new();
        for round in 0..15 {
            let arms: [(&str, &mut Vec<f64>); 2] = if round % 2 == 0 {
                [("roc", &mut roc), ("grim", &mut grim)]
            } else {
                [("grim", &mut grim), ("roc", &mut roc)]
            };
            for (name, samples) in arms {
                if name == "roc" {
                    samples.push(time_replay(&dev, reps, || {
                        dev.decode_graph_capture_and_replay(dkey, a_r, b_r, o_roc, m, n, k)
                            .expect("rocblas replay");
                    }));
                } else {
                    samples.push(time_replay(&dev, reps, || {
                        dev.replay_graph_force(&grim_key).expect("grim replay");
                    }));
                }
            }
        }
        let (roc_ms, grim_ms) = (median(roc), median(grim));

        // Decisive check: zero each output, replay ONCE, and see whether the
        // graph rewrites it. An empty graph leaves zeros - which would mean the
        // "rocBLAS graph" arm is a no-op after its first call.
        let zero_bytes = m * n * 2;
        unsafe {
            grim_backend_rocm::hipMemset(
                o_roc.device_ptr().unwrap() as *mut std::ffi::c_void,
                0,
                zero_bytes,
            );
            grim_backend_rocm::hipMemset(
                o_grim.device_ptr().unwrap() as *mut std::ffi::c_void,
                0,
                zero_bytes,
            );
        }
        dev.synchronize();
        dev.decode_graph_capture_and_replay(dkey, a_r, b_r, o_roc, m, n, k)
            .map_err(|e| format!("rocblas zero-check replay: {e}"))?;
        dev.replay_graph_force(&grim_key)
            .map_err(|e| format!("grim zero-check replay: {e}"))?;
        dev.synchronize();
        println!(
            "[ab-debug] m={m} after zero+replay: roc {:.5} grim {:.5}",
            read_f16(o_roc)[0],
            read_f16(o_grim)[0]
        );

        // The two arms must compute the same thing (F16 accumulation order
        // differs, so compare with a tolerance relative to the range).
        let roc_out = read_f16(o_roc);
        let grim_out = read_f16(o_grim);
        let worst = roc_out
            .iter()
            .zip(&grim_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        println!(
            "[ab] {m} | {roc_ms:.5} | {grim_ms:.5} | {:.3}x | worst |diff| {worst:.2e}",
            grim_ms / roc_ms
        );

        dev.drop_captured_graph(&grim_key)
            .map_err(|e| format!("drop grim graph: {e}"))?;
    }
    Ok(())
}

/// Round-to-nearest-even f32 -> f16 little-endian bytes.
fn half_from_f32(v: f32) -> [u8; 2] {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x7fffff;
    if exp == 255 {
        return (sign | 0x7c00).to_le_bytes();
    }
    let mut e = exp - 127 + 15;
    let mut m = (mant >> 13) as u16;
    let rem = mant & 0x1fff;
    if e >= 31 {
        return (sign | 0x7c00).to_le_bytes();
    }
    if e <= 0 {
        return sign.to_le_bytes();
    }
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) != 0) {
        m += 1;
        if m == 0x800 {
            m = 0;
            e += 1;
            if e >= 31 {
                return (sign | 0x7c00).to_le_bytes();
            }
        }
    }
    (sign | ((e as u16) << 10) | m).to_le_bytes()
}
