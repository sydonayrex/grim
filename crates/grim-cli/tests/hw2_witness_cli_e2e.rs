//! HW-2 E2E test: `grim-cli bench` emits a valid 3-class `WitnessReport` JSON
//! when `GRIM_WITNESS_OUT` is set.

use grim_backend_tests::logprob_diag::DivergenceVerdict;
use grim_backend_tests::witness::WitnessReport;

#[test]
fn hw2_bench_emits_witness_report_json() {
    let tmp = std::env::temp_dir().join(format!(
        "grim_hw2_witness_{}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&tmp);

    let bin = env!("CARGO_BIN_EXE_grim-cli");
    let status = std::process::Command::new(bin)
        .args(["bench", "--tokens", "8", "--concurrency", "1"])
        .env("GRIM_DEVICE", "cpu")
        .env("GRIM_WITNESS_OUT", tmp.to_str().unwrap())
        .status()
        .expect("spawn grim-cli bench");
    assert!(status.success(), "grim-cli bench failed: {status}");

    let raw = std::fs::read_to_string(&tmp).expect("witness JSON file written");
    let report: WitnessReport = serde_json::from_str(&raw).expect("valid WitnessReport JSON");
    assert!(!report.witness_id.is_empty());
    assert_eq!(report.numerical.verdict, DivergenceVerdict::Identical);
    assert_eq!(report.numerical.tokens_compared, 8);
    assert!(!report.compiler.backend.is_empty());
    assert!(report.physical.median_ratio > 0.0);
    assert!(report.physical.ci95_lo <= report.physical.median_ratio);
    assert!(report.physical.median_ratio <= report.physical.ci95_hi);

    let _ = std::fs::remove_file(&tmp);
}
