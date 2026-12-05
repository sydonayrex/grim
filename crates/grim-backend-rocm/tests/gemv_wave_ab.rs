//! Wave-count A/B for the Q8_0 f32-activation matvec - the most frequent
//! decode op. The 4-wave variant (`grim_dot4_q80_f32act_gemv_v2_4w`, 128
//! threads, one column per 16 threads) is currently env-selected
//! (`GRIM_DOT4_WAVES=4`); this measures 1-wave vs 4-wave at decode shapes with
//! the shared event-based interleaved timer.
//!
//! Gated on `GRIM_GPU_TEST=1`. Prints the table; the result decides whether the
//! wave count becomes a book axis (Stage 1.1) or stays a recorded negative.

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

struct Lcg(u64);
impl Lcg {
    fn next_u8(&mut self) -> u8 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u8
    }
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0
    }
}

#[test]
fn q80_matvec_wave_count_ab() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let (n, k) = (4096usize, 4096usize);
    let mut rng = Lcg(0x9E);
    // Q8_0 blocks: fp16 scale at offset 0 (forced finite), 32 int8 codes.
    let mut w = vec![0u8; n * (k / 32) * 34];
    for blk in w.chunks_mut(34) {
        for b in blk.iter_mut() {
            *b = rng.next_u8();
        }
        blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes()); // 2^-6
    }

    for m in [1usize, 2] {
        let act: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let a_st = MemoryOps::from_cpu_bytes(
            &dev,
            unsafe { std::slice::from_raw_parts(act.as_ptr() as *const u8, act.len() * 4) },
            &Shape::new(vec![m, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )
        .map_err(|e| format!("act: {e}"))?;
        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &w,
            &Shape::new(vec![n, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(grim_tensor::KQuantScheme::Q80),
            },
        )
        .map_err(|e| format!("w: {e}"))?;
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

        // Each arm pins the env for its own launch (read per call, not cached).
        let one = || {
            unsafe { std::env::remove_var("GRIM_DOT4_WAVES") };
            dev.launch_dot4_q80_f32act_gemv(a_r, w_r, o_r, m, n, k)
                .expect("q80 gemv 1w");
        };
        let four = || {
            unsafe { std::env::set_var("GRIM_DOT4_WAVES", "4") };
            dev.launch_dot4_q80_f32act_gemv(a_r, w_r, o_r, m, n, k)
                .expect("q80 gemv 4w");
        };
        // Preflight both before comparing.
        preflight_f32(&dev, o_r, || {
            one();
            Ok(())
        })
        .map_err(|e| format!("m={m} 1-wave preflight: {e}"))?;
        let one_out = preflight_f32(&dev, o_r, || {
            one();
            Ok(())
        })
        .map_err(|e| format!("m={m} 1-wave: {e}"))?;
        let four_out = preflight_f32(&dev, o_r, || {
            four();
            Ok(())
        })
        .map_err(|e| format!("m={m} 4-wave: {e}"))?;
        let worst = one_out
            .iter()
            .zip(&four_out)
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);

        let mut arms: Vec<(&str, Box<dyn FnMut() + '_>)> =
            vec![("1w", Box::new(one)), ("4w", Box::new(four))];
        let outcome = time_interleaved(&dev, &mut arms, &AbConfig::default())
            .map_err(|e| format!("timing: {e}"))?;
        unsafe { std::env::remove_var("GRIM_DOT4_WAVES") };
        println!(
            "[waves] m={m} n={n} k={k}: 1w {:.5} ms | 4w {:.5} ms | 4w/1w {:.3}x | stable {} | worst rel {worst:.2e}",
            outcome.stats[0].p50_ms,
            outcome.stats[1].p50_ms,
            outcome.stats[1].p50_ms / outcome.stats[0].p50_ms,
            outcome.stable
        );
    }
    Ok(())
}
