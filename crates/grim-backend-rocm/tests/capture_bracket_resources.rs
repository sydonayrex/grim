//! Capture-bracket resource gate: recording a decode-shaped launch into a HIP
//! graph must not JIT/module-load a kernel or run throughput probing.
//!
//! A silent failure here shows up as a capture error or a hang, so this test
//! makes it a clean assertion instead. Gated on `GRIM_GPU_TEST=1`.

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::as_rocm;
use grim_backend_rocm::device::capability_profiler::measure_capability_call_count;
use grim_backend_rocm::kernels::mmq_rdna::MmqFormat;
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

#[test]
fn capture_bracket_does_not_jit_or_probe() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let (m, n, k) = (8usize, 128usize, 512usize);
    let fmt = MmqFormat::Q4_0;

    // The activation side is a packed Q8_1 buffer; zeros are numerically
    // meaningless but exercise the exact launch. Correctness is the oracle's.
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
    let b_st = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; n * (k / fmt.block_elems()) * fmt.block_bytes()],
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: fmt.storage(),
        },
    )
    .map_err(|e| format!("b: {e}"))?;
    let out_st = MemoryOps::alloc_storage(
        &dev,
        &Shape::new(vec![m, n]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .map_err(|e| format!("out: {e}"))?;
    let (a_r, b_r, o_r) = (
        as_rocm(a_st.as_ref()).unwrap(),
        as_rocm(b_st.as_ref()).unwrap(),
        as_rocm(out_st.as_ref()).unwrap(),
    );

    // Warm-up: the JIT compile and module load happen HERE, outside capture.
    dev.launch_mmq_rdna(fmt, a_r, b_r, o_r, m, n, k)
        .map_err(|e| format!("warmup launch: {e}"))?;
    dev.synchronize();
    let loads_before = dev.module_load_stats();
    let probes_before = measure_capability_call_count();

    const KEY: &str = "capture_bracket_resources";
    dev.begin_graph_capture_force(KEY)
        .map_err(|e| format!("begin capture: {e}"))?;
    dev.launch_mmq_rdna(fmt, a_r, b_r, o_r, m, n, k)
        .map_err(|e| format!("captured launch: {e}"))?;
    dev.end_graph_capture_force(KEY)
        .map_err(|e| format!("end capture: {e}"))?;
    let replayed = dev
        .replay_graph_force(KEY)
        .map_err(|e| format!("replay: {e}"))?;
    dev.synchronize();
    assert!(replayed, "graph replay must hit after a successful capture");

    assert_eq!(
        dev.module_load_stats(),
        loads_before,
        "a kernel was JIT-compiled or module-loaded inside the capture bracket"
    );
    assert_eq!(
        measure_capability_call_count(),
        probes_before,
        "the capability profiler ran inside the capture bracket"
    );

    dev.drop_captured_graph(KEY)
        .map_err(|e| format!("drop graph: {e}"))?;
    Ok(())
}
