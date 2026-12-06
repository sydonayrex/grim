//! Row-reuse A/B for IQ2_XS: rows_r2 (one wave, 2 rows) vs rows_r4 (two
//! waves, 4 rows - each warp runs the same row-pair body). GPU-gated; prints
//! the table. The winner is adopted only outside the tie band.

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::as_rocm;
use grim_backend_rocm::device::compute::bench::{AbConfig, preflight_f32, time_interleaved};
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

#[test]
fn iq2xs_rows_r2_vs_r4() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let (n, k) = (4096usize, 4096usize);
    let mut rng = 0x1234_5678u64;
    let mut next = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (rng >> 33) as u8
    };
    let mut w = vec![0u8; n * (k / 256) * 74];
    for blk in w.chunks_mut(74) {
        for b in blk.iter_mut() {
            *b = next();
        }
        blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes()); // finite scale
    }
    let w_st = MemoryOps::from_cpu_bytes(
        &dev,
        &w,
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(grim_tensor::KQuantScheme::IQ2XS),
        },
    )
    .map_err(|e| format!("w: {e}"))?;

    println!("[rows-ab] m | rows_r2 ms | rows_r4 ms | r4/r2 | stable");
    for m in [4usize, 8, 16] {
        let a_st = MemoryOps::from_cpu_bytes(
            &dev,
            &vec![0u8; m * (k / 32) * 36],
            &Shape::new(vec![m, k]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )
        .map_err(|e| format!("a: {e}"))?;
        let out_st = MemoryOps::alloc_storage(
            &dev,
            &Shape::new(vec![m, n]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )
        .map_err(|e| format!("out: {e}"))?;
        let (a_r, w_r, o_r) = (
            as_rocm(a_st.as_ref()).unwrap(),
            as_rocm(w_st.as_ref()).unwrap(),
            as_rocm(out_st.as_ref()).unwrap(),
        );
        // Both candidates must launch AND write finite output.
        preflight_f32(&dev, o_r, || {
            dev.launch_dot4_iq2xs_q81_gemv_rows_r2_for_ab(a_r, w_r, o_r, m, n, k)
                .map(|_| ())
        })
        .map_err(|e| format!("m={m} rows_r2 preflight: {e}"))?;
        preflight_f32(&dev, o_r, || {
            dev.launch_dot4_iq2xs_q81_gemv_rows_r4_for_ab(a_r, w_r, o_r, m, n, k)
                .map(|_| ())
        })
        .map_err(|e| format!("m={m} rows_r4 preflight: {e}"))?;

        let mut arms: Vec<(&str, Box<dyn FnMut() + '_>)> = vec![
            (
                "r2",
                Box::new(|| {
                    dev.launch_dot4_iq2xs_q81_gemv_rows_r2_for_ab(a_r, w_r, o_r, m, n, k)
                        .expect("r2");
                }),
            ),
            (
                "r4",
                Box::new(|| {
                    dev.launch_dot4_iq2xs_q81_gemv_rows_r4_for_ab(a_r, w_r, o_r, m, n, k)
                        .expect("r4");
                }),
            ),
        ];
        let outcome =
            time_interleaved(&dev, &mut arms, &AbConfig::default()).map_err(|e| e.to_string())?;
        println!(
            "[rows-ab] {m:<3} | {:.5} | {:.5} | {:.3}x | {}",
            outcome.stats[0].p50_ms,
            outcome.stats[1].p50_ms,
            outcome.stats[1].p50_ms / outcome.stats[0].p50_ms,
            outcome.stable
        );
    }
    Ok(())
}
