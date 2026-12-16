//! Hardware JIT kernel tuning and autotune persistence command.
//! Evaluates empirical FCP tile selection and JIT compilation across canonical GEMM workload shapes on the.

use grim_tensor::error::Result;
use std::path::PathBuf;

/// Run hardware-tuned JIT compilation and empirical FCP tile search for canonical shapes.
/// Sweeps inference GEMM shapes on the selected ROCm device and saves the resulting autotune configs.
pub fn cmd_tune(device_ordinal: usize, output_dir: Option<String>, small_m: bool) -> Result<()> {
    if small_m {
        return cmd_tune_small_m(device_ordinal);
    }
    println!("=== Grim Hardware-Adaptive Kernel Tuner ===");
    println!("Targeting GPU device ordinal: {}", device_ordinal);

    let hsaco_dir = match output_dir {
        Some(d) => PathBuf::from(d),
        None => std::env::var("GRIM_HSACO_CACHE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                let mut p = dirs_next().unwrap_or_else(std::env::temp_dir);
                p.push("grim_hsaco_cache");
                p
            }),
    };

    println!("Output cache directory: {}", hsaco_dir.display());

    #[cfg(feature = "rocm")]
    {
        println!("[grim-tune] Initializing ROCm device {}...", device_ordinal);
        let device = match grim_backend_rocm::RocmDevice::try_new(device_ordinal) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[grim-tune] ERROR: Failed to initialize ROCm device: {}", e);
                eprintln!("[grim-tune] Skipping tuning. Grim will fallback to runtime JIT.");
                return Ok(());
            }
        };

        let spec = device.hardware_spec();
        println!("[grim-tune] Detected GPU Architecture: {}", spec.gcn_arch);
        println!("[grim-tune] Wavefront Size: {}", spec.wavefront_size);
        println!("[grim-tune] Compute Units: {}", spec.cu_count);
        println!(
            "[grim-tune] LDS per CU: {} bytes",
            spec.max_shared_mem_per_block
        );
        println!(
            "[grim-tune] Max Threads per Block: {}",
            spec.max_threads_per_block
        );
        println!(
            "[grim-tune] Memory Bandwidth: {:.1} GB/s",
            spec.mem_bandwidth_gb_s
        );
        println!();
        println!(
            "[grim-tune] Running empirical FCP search and JIT compilation on canonical shapes..."
        );

        let tuned_count = grim_backend_rocm::run_install_tune(&device, &hsaco_dir)?;

        println!();
        println!(
            "[grim-tune] Successfully tuned and compiled {} workload shapes!",
            tuned_count
        );
        println!(
            "[grim-tune] Persisted autotune cache: {}/{}.json",
            hsaco_dir.display(),
            spec.gcn_arch
        );
        println!("=== Kernel Tuning Complete ===");
        Ok(())
    }

    #[cfg(not(feature = "rocm"))]
    {
        println!("[grim-tune] ROCm feature is not enabled in this build. Skipping GPU JIT tuning.");
        Ok(())
    }
}

fn dirs_next() -> Option<PathBuf> {
    std::env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join(".cache").join("grim").join("hsaco"))
}

/// Child-process marker for one arm of the small-M sweep.
const CHILD_ENV: &str = "GRIM_SMALL_M_CHILD";

#[cfg(feature = "rocm")]
const SWEEP_N: usize = 4096;
#[cfg(feature = "rocm")]
const SWEEP_K: usize = 4096;
/// The MMQ-engine consumer (`try_mmq_prefill`) only runs at m >= 64.
#[cfg(feature = "rocm")]
const SWEEP_MS: [usize; 3] = [64, 128, 256];
/// Repeated alternating pairs per (format, m): the two-sided sign test needs >= 6.
const SWEEP_PAIRS: usize = 6;

/// `(label, scheme, block_elems, block_bytes, MmqFormat)` for the formats with
/// an MMQ-engine entry in `mmq_auto_preferred`.
#[cfg(feature = "rocm")]
type SweepFormat = (
    &'static str,
    grim_tensor::dtype::KQuantScheme,
    usize,
    usize,
    grim_backend_rocm::kernels::mmq_rdna::MmqFormat,
);

#[cfg(feature = "rocm")]
fn sweep_formats() -> Vec<SweepFormat> {
    use grim_backend_rocm::kernels::mmq_rdna::MmqFormat as F;
    use grim_tensor::dtype::KQuantScheme as S;
    vec![
        ("q4k", S::Q4K, 256, 144, F::Q4K),
        ("q5k", S::Q5K, 256, 176, F::Q5K),
        ("q6k", S::Q6K, 256, 210, F::Q6K),
        ("q8_0", S::Q80, 32, 34, F::Q8_0),
        ("iq4xs", S::IQ4XS, 256, 136, F::IQ4XS),
        ("iq3s", S::IQ3S, 256, 110, F::IQ3S),
        ("iq2xxs", S::IQ2XXS, 256, 66, F::IQ2XXS),
    ]
}

/// Sweep the MMQ-engine crossover at m >= 64 and persist it.
///
/// The arms are selected by `OnceLock`-latched env flags, so the parent runs
/// two child processes (one per arm) and merges their timings into the
/// measured `M_cut` table. A sample is kept only when the two arms actually
/// took different kernels.
fn cmd_tune_small_m(device_ordinal: usize) -> Result<()> {
    #[cfg(not(feature = "rocm"))]
    {
        let _ = device_ordinal;
        println!("[small-m-sweep] ROCm feature is not enabled in this build.");
        Ok(())
    }

    #[cfg(feature = "rocm")]
    {
        use std::collections::HashMap;

        if let Ok(arm) = std::env::var(CHILD_ENV) {
            let device = grim_backend_rocm::RocmDevice::try_new(device_ordinal)
                .map_err(|e| grim_tensor::error::Error::Backend(format!("tune: device: {e}")))?;
            for (label, scheme, be, bb, _fmt) in sweep_formats() {
                for m in SWEEP_MS {
                    match grim_backend_rocm::device::compute::mcut_sweep::time_matmul(
                        &device, scheme, be, bb, SWEEP_N, SWEEP_K, m, 5,
                    ) {
                        Ok((us, route)) => println!(
                            "[small-m-sweep] fmt={label} arm={arm} m={m} us={us:.1} route={route}"
                        ),
                        Err(e) => {
                            eprintln!("[small-m-sweep] fmt={label} arm={arm} m={m} failed: {e}")
                        }
                    }
                }
            }
            return Ok(());
        }

        let exe = std::env::current_exe()
            .map_err(|e| grim_tensor::error::Error::Backend(format!("tune: current_exe: {e}")))?;
        // per arm -> per format -> per m -> [(us, route)] over repeated pairs
        let mut samples: HashMap<String, HashMap<String, HashMap<usize, Vec<(f64, String)>>>> =
            HashMap::new();
        for pair in 0..SWEEP_PAIRS {
            for (arm, prefill) in [("default", "0"), ("mmq", "1")] {
                println!(
                    "[small-m-sweep] pair {pair}/{} arm {arm} (GRIM_IQ_MMQ_PREFILL={prefill}) in a child process...",
                    SWEEP_PAIRS
                );
                let out = std::process::Command::new(&exe)
                    .args(["tune", "--device", &device_ordinal.to_string(), "--small-m"])
                    .env(CHILD_ENV, arm)
                    .env("GRIM_IQ_MMQ_PREFILL", prefill)
                    .output()
                    .map_err(|e| {
                        grim_tensor::error::Error::Backend(format!("tune: spawn {arm}: {e}"))
                    })?;
                for line in String::from_utf8_lossy(&out.stdout).lines() {
                    let Some(rest) = line.strip_prefix("[small-m-sweep] ") else {
                        continue;
                    };
                    let (mut fmt, mut m, mut us, mut route) = (None, None, None, String::new());
                    for field in rest.split_whitespace() {
                        if let Some(v) = field.strip_prefix("fmt=") {
                            fmt = Some(v.to_string());
                        }
                        if let Some(v) = field.strip_prefix("m=") {
                            m = v.parse::<usize>().ok();
                        }
                        if let Some(v) = field.strip_prefix("us=") {
                            us = v.parse::<f64>().ok();
                        }
                        if let Some(v) = field.strip_prefix("route=") {
                            route = v.to_string();
                        }
                    }
                    if let (Some(f), Some(m), Some(us)) = (fmt, m, us) {
                        samples
                            .entry(arm.to_string())
                            .or_default()
                            .entry(f)
                            .or_default()
                            .entry(m)
                            .or_default()
                            .push((us, route));
                    }
                }
                if !out.status.success() {
                    eprintln!(
                        "[small-m-sweep] arm {arm} child exited {}: {}",
                        out.status,
                        String::from_utf8_lossy(&out.stderr)
                    );
                }
            }
        }

        let device = grim_backend_rocm::RocmDevice::try_new(device_ordinal)
            .map_err(|e| grim_tensor::error::Error::Backend(format!("tune: device: {e}")))?;
        let arch = device.gpu_target_str();
        let median = |v: &[f64]| {
            let mut s = v.to_vec();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            s[s.len() / 2]
        };
        for (label, _scheme, _be, _bb, fmt) in sweep_formats() {
            let empty = HashMap::new();
            let gemv = samples.get("default").and_then(|t| t.get(label)).unwrap_or(&empty);
            let mmq = samples.get("mmq").and_then(|t| t.get(label)).unwrap_or(&empty);
            let mut kept: Vec<(usize, f64, f64)> = Vec::new();
            for m in SWEEP_MS {
                let (Some(gs), Some(us)) = (gemv.get(&m), mmq.get(&m)) else {
                    continue;
                };
                let mut g_pair: Vec<f64> = Vec::new();
                let mut u_pair: Vec<f64> = Vec::new();
                for ((g, gr), (u, ur)) in gs.iter().zip(us.iter()) {
                    if gr == ur {
                        println!("[small-m-sweep] {label} m={m}: both arms took {gr} - pair skipped");
                        continue;
                    }
                    g_pair.push(*g);
                    u_pair.push(*u);
                }
                if g_pair.len() < 6 {
                    println!(
                        "[small-m-sweep] {label} m={m}: only {} distinct-route pairs (need >= 6)",
                        g_pair.len()
                    );
                    continue;
                }
                // Two independent rules: the 3% median judge and the sign
                // test + bootstrap CI. Record only when they agree.
                let judge = grim_core::small_m::judge_seed_change(&g_pair, &u_pair, true);
                let independent = grim_core::small_m::paired_seed_verdict(&g_pair, &u_pair, true);
                println!(
                    "[small-m-sweep] {label} m={m}: default={:.1}us mmq={:.1}us judge={judge:?} independent={independent:?}",
                    median(&g_pair),
                    median(&u_pair)
                );
                if judge != independent {
                    println!("[small-m-sweep] {label} m={m}: verdicts disagree - not recorded");
                    continue;
                }
                if judge == grim_core::small_m::SeedVerdict::Accept {
                    kept.push((m, median(&g_pair), median(&u_pair)));
                }
            }
            if kept.is_empty() {
                println!("[small-m-sweep] {label}: no accepted width - keeping the static window");
                continue;
            }
            let cut = grim_backend_rocm::kernels::mmq_rdna::record_m_cut_from_samples(
                arch, fmt, SWEEP_N, SWEEP_K, &kept,
            );
            println!("[small-m-sweep] {label}: recorded m_cut={cut:?} for n={SWEEP_N} k={SWEEP_K} on {arch}");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dirs_next_returns_path_or_none() {
        let _ = dirs_next();
    }
}
