//! Lane J (J1), Lane L (L3): per-row cost of the MTP verify attention window.
//!
//! Measures the M-row FlashDecoding launch (`launch_flash_decode_mrows_for_ab`)
//! at M=1..5 over one shared KV tile, with and without the per-row KV length
//! arm (`GRIM_MTP_MROW_ATTN_KVLEN`). The campaign gate is M3/M2 <= 1.35: a
//! third verify row must not cost more than 1.35x the second.
//!
//! This is a cost measurement of the attention stage that `qwen35.rs` runs for
//! every verify window, driven through the public device entry (no kernel
//! edits).
//!
//! ARTIFACT: every run writes the full table as JSON to
//! `GRIM_MTP_ROW_COST_OUT`, or `<tempdir>/mtp_verify_row_cost.json`, so a gate
//! can read the numbers instead of scraping stderr:
//!
//!   {"schema":"mtp-verify-row-cost/v1","gate":{"metric":"M3/M2","bound":1.35},
//!    "shapes":[{"heads":..,"kv_heads":..,"dim":..,"kv":..,
//!               "arms":[{"per_row":false,"m_ms":[...M1..M5],
//!                        "m3_over_m2":..,"m4_over_m3":..,"m5_over_m4":..,
//!                        "gate_pass":..}, ...]}]}
//!
//! GATE: with `GRIM_MTP_ROW_COST_GATE=1` the test also ASSERTS the measured
//! campaign facts instead of only printing them - short context passes, long
//! context fails:
//!   - kv = 512: M3/M2 <= 1.35 and M4/M3 <= 1.35 (the depth-1 regime);
//!   - kv = 16384 and 32768: M3/M2 > 1.35 (the reason `explore_max_marginal_cost`
//!     defaults to 1.35; if this ever goes green, revisit the cap).
//! Without the env var the test still reports every number (a failing arm
//! must not hide the rest of the table).
//!
//! RUN (serialized under the campaign GPU lock):
//!   flock /tmp/grim-gpu.lock env GRIM_GPU_TEST=1 GRIM_MTP_ROW_COST_GATE=1 \
//!     GRIM_MTP_ROW_COST_OUT=/tmp/mtp_verify_row_cost.json \
//!     cargo test --release -p grim-models-transformer --test mtp_verify_row_cost \
//!     -- --ignored --nocapture

use std::time::Instant;

use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_backend_rocm::RocmDevice;
use grim_tensor::{CoreTensorOps, DType, Shape};

const MAX_M: usize = 5;
const GATE_BOUND: f64 = 1.35;

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1 to run");
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn rand_f32(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (((*seed >> 33) as u32) as f32 / u32::MAX as f32) * 2.0 - 1.0
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Median launch time (ms) over `iters` launches of one M-row window.
#[allow(clippy::too_many_arguments)]
fn time_mrows(
    dev: &RocmDevice,
    q: &dyn grim_tensor::backend::BackendStorage,
    k: &dyn grim_tensor::backend::BackendStorage,
    v: &dyn grim_tensor::backend::BackendStorage,
    out: &dyn grim_tensor::backend::BackendStorage,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    kv: usize,
    rows: usize,
    per_row: bool,
) -> f64 {
    let q_s = grim_backend_rocm::device::util::as_rocm(q).expect("q rocm");
    let k_s = grim_backend_rocm::device::util::as_rocm(k).expect("k rocm");
    let v_s = grim_backend_rocm::device::util::as_rocm(v).expect("v rocm");
    let o_s = grim_backend_rocm::device::util::as_rocm(out).expect("o rocm");
    for _ in 0..5 {
        dev.launch_flash_decode_mrows_for_ab(
            q_s, k_s, v_s, o_s, heads, kv_heads, dim, kv, rows, per_row,
        )
        .expect("warmup m-row launch");
    }
    dev.synchronize();
    let iters = 40;
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        dev.launch_flash_decode_mrows_for_ab(
            q_s, k_s, v_s, o_s, heads, kv_heads, dim, kv, rows, per_row,
        )
        .expect("timed m-row launch");
        dev.synchronize();
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    median(samples)
}

#[test]
#[ignore = "ROCm M-row attention cost sweep (GRIM_GPU_TEST=1)"]
fn mtp_attn_row_cost_m1_to_m4() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        return;
    };

    let gate_mode = std::env::var("GRIM_MTP_ROW_COST_GATE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    // 27B-class GQA attention: 40 query heads over 8 KV heads at head_dim 128,
    // plus the 48/16 KDA-value geometry as a second window shape.
    let mut seed = 0xABCD_1234u64;
    let mut shapes_json: Vec<serde_json::Value> = Vec::new();
    for (heads, kv_heads, dim) in [(24usize, 4usize, 256usize), (40, 8, 128), (48, 16, 128)] {
        for kv in [512usize, 4096, 8192, 16384, 32768] {
            // One KV tile shared by every row and every arm of this sweep.
            let k_data: Vec<f32> = (0..kv * kv_heads * dim)
                .map(|_| rand_f32(&mut seed))
                .collect();
            let v_data: Vec<f32> = (0..kv * kv_heads * dim)
                .map(|_| rand_f32(&mut seed))
                .collect();
            let k = CoreTensorOps::from_cpu(
                &dev,
                &k_data,
                &Shape::new(vec![kv, kv_heads, dim]),
                DType::F32,
            )
            .expect("upload k");
            let v = CoreTensorOps::from_cpu(
                &dev,
                &v_data,
                &Shape::new(vec![kv, kv_heads, dim]),
                DType::F32,
            )
            .expect("upload v");

            let mut ms = [[0.0f64; MAX_M]; 2]; // [per_row arm][rows]
            for (arm, per_row) in [false, true].into_iter().enumerate() {
                for rows in 1..=MAX_M {
                    let q_data: Vec<f32> = (0..rows * heads * dim)
                        .map(|_| rand_f32(&mut seed))
                        .collect();
                    let q = CoreTensorOps::from_cpu(
                        &dev,
                        &q_data,
                        &Shape::new(vec![rows, heads, dim]),
                        DType::F32,
                    )
                    .expect("upload q");
                    let out =
                        CoreTensorOps::zeros(&dev, &Shape::new(vec![rows, heads, dim]), DType::F32)
                            .expect("out zeros");
                    ms[arm][rows - 1] = time_mrows(
                        &dev,
                        q.as_ref(),
                        k.as_ref(),
                        v.as_ref(),
                        out.as_ref(),
                        heads,
                        kv_heads,
                        dim,
                        kv,
                        rows,
                        per_row,
                    );
                }
            }

            let mut arms_json: Vec<serde_json::Value> = Vec::new();
            for (arm, per_row) in [false, true].into_iter().enumerate() {
                let m = &ms[arm];
                assert!(
                    m.iter().all(|x| x.is_finite() && *x > 0.0),
                    "non-finite M-row time: {m:?}"
                );
                let r32 = m[2] / m[1];
                let r43 = m[3] / m[2];
                let r54 = m[4] / m[3];
                eprintln!(
                    "[j1] kv={kv} per_row={per_row} ms: M1={:.4} M2={:.4} M3={:.4} M4={:.4} M5={:.4}  \
                     M3/M2={:.3} M4/M3={:.3} M5/M4={:.3} M5/M1={:.3}",
                    m[0], m[1], m[2], m[3], m[4], r32, r43, r54, m[4] / m[0]
                );
                arms_json.push(serde_json::json!({
                    "per_row": per_row,
                    "m_ms": m,
                    "m3_over_m2": r32,
                    "m4_over_m3": r43,
                    "m5_over_m4": r54,
                    "gate_pass": r32 <= GATE_BOUND,
                }));
            }
            let gate_plain = ms[0][2] / ms[0][1];
            let gate_row = ms[1][2] / ms[1][1];
            eprintln!(
                "[j1] kv={kv} GATE M3/M2<={GATE_BOUND}: shared-kv arm {:.3} ({})  per-row-kv arm {:.3} ({})",
                gate_plain,
                if gate_plain <= GATE_BOUND { "PASS" } else { "FAIL" },
                gate_row,
                if gate_row <= GATE_BOUND { "PASS" } else { "FAIL" },
            );

            // GATE assertions (env opt-in): short context must pass, long
            // context must fail. The numbers are printed either way.
            if gate_mode {
                if kv == 512 {
                    for (arm, per_row) in [false, true].into_iter().enumerate() {
                        let m = &ms[arm];
                        assert!(
                            m[2] / m[1] <= GATE_BOUND,
                            "kv=512 per_row={per_row}: M3/M2={:.3} must stay <= {GATE_BOUND}",
                            m[2] / m[1]
                        );
                        assert!(
                            m[3] / m[2] <= GATE_BOUND,
                            "kv=512 per_row={per_row}: M4/M3={:.3} must stay <= {GATE_BOUND}",
                            m[3] / m[2]
                        );
                    }
                } else if kv >= 16384 {
                    for (arm, per_row) in [false, true].into_iter().enumerate() {
                        let m = &ms[arm];
                        assert!(
                            m[2] / m[1] > GATE_BOUND,
                            "kv={kv} per_row={per_row}: M3/M2={:.3} fell to <= {GATE_BOUND}: \
                             the long-context row cost changed - revisit explore_max_marginal_cost",
                            m[2] / m[1]
                        );
                    }
                }
            }

            shapes_json.push(serde_json::json!({
                "heads": heads,
                "kv_heads": kv_heads,
                "dim": dim,
                "kv": kv,
                "arms": arms_json,
            }));
        }
    }

    let report = serde_json::json!({
        "schema": "mtp-verify-row-cost/v1",
        "gate": {"metric": "M3/M2", "bound": GATE_BOUND},
        "shapes": shapes_json,
    });
    let out = std::env::var("GRIM_MTP_ROW_COST_OUT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("mtp_verify_row_cost.json"));
    std::fs::write(
        &out,
        serde_json::to_string_pretty(&report).expect("serialize report"),
    )
    .expect("write row-cost report");
    eprintln!("[j1] report written to {}", out.display());
}
