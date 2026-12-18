//! Shared helpers for `grim-backend-rocm` integration tests.
//!
//! Benches reuse this file with `#[path = "../tests/common/mod.rs"] mod common;`.
#![allow(dead_code)]

use std::time::Instant;

/// Default untimed launches before any sample.
pub const WARMUP: usize = 5;
/// Default timed samples; the minimum is reported.
pub const SAMPLES: usize = 5;
/// Default iterations per sample.
pub const ITERS: usize = 200;

/// Time `launch` and return the **minimum** microseconds per launch.
///
/// Protocol (docs/benchmarks.md): [`WARMUP`] untimed launches, then
/// [`SAMPLES`] samples of [`ITERS`] launches each; `sync` runs after every
/// sample and the minimum sample is reported. The long sample keeps the card
/// under sustained load so it holds boost, and the minimum rejects residual
/// downclocked samples - single short samples were measured to swing
/// 1.12x-2.0x on the same kernel pair on the same card.
pub fn time_min_us(
    mut launch: impl FnMut(),
    mut sync: impl FnMut(),
    warmup: usize,
    samples: usize,
    iters: usize,
) -> f64 {
    for _ in 0..warmup {
        launch();
    }
    sync();
    let mut best = f64::INFINITY;
    for _ in 0..samples {
        let t0 = Instant::now();
        for _ in 0..iters {
            launch();
        }
        sync();
        best = best.min(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
    }
    best
}

/// [`time_min_us`] with the default protocol.
pub fn time_min_us_default(launch: impl FnMut(), sync: impl FnMut()) -> f64 {
    time_min_us(launch, sync, WARMUP, SAMPLES, ITERS)
}
