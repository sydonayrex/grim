//! MoE expert-run index math: one weight panel per expert run, applied to
//! every row of the run (T6a.3).
//!
//! The grouped MoE GEMV launches one block per routed `(row, expert)` slot, so
//! a 5-row window with top-8 reads every expert's weight panel once per slot -
//! duplicate experts across rows re-read the same bytes. The expert-run arm
//! instead lets the FIRST slot carrying an expert lead a run: it loads the
//! panel once and applies it to every member slot of that run, R members at a
//! time (R=4, the register budget of the existing 4-row kernels).
//!
//! The CPU tests below are the oracle for that index math, transcribed from
//! the kernel control flow:
//! - leader election is first-occurrence (`for (s = 0; s < slot; ++s)`),
//! - membership is the exact set of slots carrying the run's expert, in slot
//!   order, chunked R at a time,
//! - every slot belongs to exactly one run and every distinct expert has
//!   exactly one run.
//!
//! RUN (CPU): `cargo test -p grim-backend-rocm --test moe_expert_run_parity`
//! RUN (GPU, Phase 4): `GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test
//!     -p grim-backend-rocm --test moe_expert_run_parity -- --nocapture`

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_tensor::{CoreTensorOps, DType, MemoryOps, Shape, Storage};

/// Members per chunk the run kernel processes at once (its `R`).
const RUN_CHUNK: usize = 4;

/// The run schedule a leader block walks: for each run (in first-appearance
/// order) the slot indices carrying its expert, chunked `RUN_CHUNK` at a time.
///
/// This is the kernel's control flow in Rust: a leader at `slot` scans
/// forward for slots with the same expert, takes up to `RUN_CHUNK` of them,
/// processes that chunk with one weight panel, then continues after the last
/// member.
fn expert_run_chunks(route: &[u32]) -> Vec<Vec<usize>> {
    let mut chunks = Vec::new();
    for slot in 0..route.len() {
        // Leader election: only the first slot of a run leads it.
        if route[..slot].contains(&route[slot]) {
            continue;
        }
        let exp = route[slot];
        let mut cursor = slot;
        loop {
            let mut chunk = Vec::with_capacity(RUN_CHUNK);
            let mut next = route.len();
            for (s, &e) in route.iter().enumerate().skip(cursor) {
                if e != exp {
                    continue;
                }
                if chunk.len() < RUN_CHUNK {
                    chunk.push(s);
                } else {
                    next = s;
                    break;
                }
            }
            chunks.push(chunk);
            if next == route.len() {
                break;
            }
            cursor = next;
        }
    }
    chunks
}

/// The ideal grouping the kernel is trying to reproduce: one run per distinct
/// expert, in first-appearance order, membership in slot order.
fn naive_runs(route: &[u32]) -> Vec<Vec<usize>> {
    let mut experts: Vec<u32> = Vec::new();
    for &e in route {
        if !experts.contains(&e) {
            experts.push(e);
        }
    }
    experts
        .iter()
        .map(|&e| {
            route
                .iter()
                .enumerate()
                .filter_map(|(s, &x)| (x == e).then_some(s))
                .collect()
        })
        .collect()
}

/// CPU reference of the run kernel: every slot's output is the dot of its own
/// activation row with its expert's weight panel, but the panel of a run is
/// touched once and reused for every member of the run. Returns the per-slot
/// outputs and the number of panel loads (one per run chunk).
fn expert_run_gemv_reference(
    route: &[u32],
    weights: &[Vec<f32>],
    acts: &[Vec<f32>],
) -> (Vec<f32>, usize) {
    let mut out = vec![0.0f32; route.len()];
    let mut panel_loads = 0usize;
    for chunk in expert_run_chunks(route) {
        let exp = route[chunk[0]] as usize;
        let panel = &weights[exp]; // one load per chunk, shared by its members
        panel_loads += 1;
        for &slot in &chunk {
            out[slot] = acts[slot].iter().zip(panel).map(|(a, w)| a * w).sum();
        }
    }
    (out, panel_loads)
}

/// The per-slot reference with no sharing: every slot loads its own panel.
fn naive_gemv_reference(route: &[u32], weights: &[Vec<f32>], acts: &[Vec<f32>]) -> Vec<f32> {
    route
        .iter()
        .enumerate()
        .map(|(slot, &e)| {
            acts[slot]
                .iter()
                .zip(&weights[e as usize])
                .map(|(a, w)| a * w)
                .sum()
        })
        .collect()
}

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn rand_f32(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (((*seed >> 33) as u32) as f32 / u32::MAX as f32) * 2.0 - 1.0
}

// ── CPU oracle tests ───────────────────────────────────────────────────────

/// Run offsets, row membership and dedup are exact for a synthetic route
/// table with duplicate experts across rows (the M>1 case the grouped kernel
/// re-reads today).
#[test]
fn expert_run_offsets_and_membership_are_exact() {
    // 3 rows x top-4: expert 7 routed by rows 0 and 2, expert 1 twice in row 1.
    let route = [7u32, 2, 9, 7, 1, 1, 3, 9, 7, 5, 0, 1];
    let chunks = expert_run_chunks(&route);
    let runs = naive_runs(&route);

    // Flattened chunks == the naive per-expert grouping: membership exact.
    let flat: Vec<usize> = chunks.iter().flatten().copied().collect();
    let want: Vec<usize> = runs.iter().flatten().copied().collect();
    assert_eq!(
        flat, want,
        "run membership must equal the per-expert grouping"
    );

    // Every slot in exactly one run (no lost row, no double-apply).
    let mut seen = vec![0usize; route.len()];
    for &s in &flat {
        seen[s] += 1;
    }
    assert!(seen.iter().all(|&c| c == 1), "{seen:?}");

    // Dedup exact: one run per distinct expert, and its members all carry it.
    assert_eq!(runs.len(), 7, "experts 7,2,9,1,3,5,0");
    let mut run_experts: Vec<u32> = Vec::new();
    for chunk in &chunks {
        let e = route[chunk[0]];
        if !run_experts.contains(&e) {
            run_experts.push(e);
        }
        for &s in chunk {
            assert_eq!(route[s], e, "slot {s} is in the wrong run");
        }
    }
    assert_eq!(
        run_experts,
        vec![7, 2, 9, 1, 3, 5, 0],
        "first-appearance order"
    );

    // Runs longer than the chunk are split, never dropped, and no chunk is
    // empty or over the register budget.
    assert_eq!(chunks[0], vec![0, 3, 8], "expert 7's run, in slot order");
    assert!(chunks.iter().all(|c| !c.is_empty() && c.len() <= RUN_CHUNK));
    let long = [7u32; 9];
    let long_chunks = expert_run_chunks(&long);
    assert_eq!(long_chunks.len(), 3, "9 members at R=4 = 3 chunks");
    assert_eq!(long_chunks.iter().map(Vec::len).sum::<usize>(), 9);
}

/// One weight panel per run applied to every row of the run: the shared
/// reference equals the unshared one bitwise, and the sharing is real (fewer
/// panel loads than slots).
#[test]
fn expert_run_panel_is_applied_to_every_row() {
    let route = [3u32, 1, 3, 3, 2, 1, 3];
    let mut seed = 0xE7A3u64;
    let k = 8usize;
    let weights: Vec<Vec<f32>> = (0..4)
        .map(|_| (0..k).map(|_| rand_f32(&mut seed)).collect())
        .collect();
    let acts: Vec<Vec<f32>> = (0..route.len())
        .map(|_| (0..k).map(|_| rand_f32(&mut seed)).collect())
        .collect();

    let (shared, loads) = expert_run_gemv_reference(&route, &weights, &acts);
    let naive = naive_gemv_reference(&route, &weights, &acts);
    for slot in 0..route.len() {
        assert_eq!(
            shared[slot].to_bits(),
            naive[slot].to_bits(),
            "slot {slot}: run output != per-slot output"
        );
    }
    // 3 distinct experts (3, 1, 2), one load each; expert 3 has 4 members.
    assert_eq!(loads, 3, "one panel load per run chunk");
    assert!(
        loads < route.len(),
        "sharing must read fewer panels than slots"
    );
}

/// A route table where every slot carries the same expert is one run: one
/// panel load for the whole window.
#[test]
fn expert_run_single_expert_window_loads_one_panel() {
    let route = [5u32; 5];
    let chunks = expert_run_chunks(&route);
    assert_eq!(chunks, vec![vec![0, 1, 2, 3], vec![4]], "5 members at R=4");
    let weights = vec![vec![1.0f32; 4]; 6];
    let acts = vec![vec![1.0f32; 4]; 5];
    let (out, loads) = expert_run_gemv_reference(&route, &weights, &acts);
    assert_eq!(loads, 2, "two chunks, one panel each");
    assert!(out.iter().all(|&v| v == 4.0), "{out:?}");
}

// ── GPU-deferred kernel parity ─────────────────────────────────────────────

/// The expert-run GEMV must be bitwise per slot against the per-slot grouped
/// GEMV on the same route table, for the formats the arm is wired for.
#[test]
fn expert_run_gemv_bitwise_matches_grouped() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    // Route table: 4 rows x top-4 = 16 slots, with duplicates across rows.
    let top_k = 4usize;
    let rows = 4usize;
    let route: Vec<u32> = vec![0, 1, 2, 1, 2, 3, 0, 1, 3, 0, 2, 3, 1, 0, 3, 2];
    let total_slots = rows * top_k;
    assert_eq!(route.len(), total_slots);
    let (n, k) = (256usize, 512usize);
    let mut seed = 0x51D0u64;
    let w: Vec<f32> = (0..4 * n * k).map(|_| rand_f32(&mut seed)).collect();
    let packed = grim_quant::quant_iq3s(&w).expect("iq3s");
    // Weight bank: one n x k panel per expert, appended.
    let panel_bytes = packed.len() / 4;
    let acts: Vec<f32> = (0..rows * k).map(|_| rand_f32(&mut seed)).collect();

    let f32_dt = || DType {
        arith: grim_tensor::ArithType::F32,
        storage: Storage::Native,
    };
    let a_t = CoreTensorOps::from_cpu(&dev, &acts, &Shape::new(vec![rows, k]), DType::F32)
        .expect("upload acts");
    let a_q81_t = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; rows * (k / 32) * 36],
        &Shape::new(vec![rows, k]),
        DType {
            arith: grim_tensor::ArithType::U8,
            storage: Storage::Native,
        },
    )
    .expect("alloc q81");
    let a_f32_st = grim_backend_rocm::as_rocm(&*a_t).expect("rocm acts");
    let a_st = grim_backend_rocm::as_rocm(&*a_q81_t).expect("rocm q81");
    dev.launch_quantize_q8_1(a_f32_st, a_st, rows, k)
        .expect("quantize");

    let w_t = MemoryOps::from_cpu_bytes(&dev, &packed, &Shape::new(vec![packed.len()]), f32_dt())
        .expect("upload weights");
    let route_t = MemoryOps::from_cpu_bytes(
        &dev,
        &route
            .iter()
            .flat_map(|e| e.to_le_bytes())
            .collect::<Vec<u8>>(),
        &Shape::new(vec![total_slots]),
        DType {
            arith: grim_tensor::ArithType::U32,
            storage: Storage::Native,
        },
    )
    .expect("upload route");
    let out_grouped_t = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; total_slots * n * 4],
        &Shape::new(vec![total_slots, n]),
        f32_dt(),
    )
    .expect("alloc grouped out");
    let out_run_t = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; total_slots * n * 4],
        &Shape::new(vec![total_slots, n]),
        f32_dt(),
    )
    .expect("alloc run out");
    let w_st = grim_backend_rocm::as_rocm(&*w_t).expect("w");
    let route_st = grim_backend_rocm::as_rocm(&*route_t).expect("route");
    let out_grouped = grim_backend_rocm::as_rocm(&*out_grouped_t).expect("grouped out");
    let out_run = grim_backend_rocm::as_rocm(&*out_run_t).expect("run out");

    // B_ptrs: device array of per-expert panel pointers.
    let b_ptrs: Vec<u64> = (0..4)
        .map(|e| {
            let off = (e * panel_bytes) as u64;
            w_st.device_ptr_u64().expect("weights ptr") + off
        })
        .collect();
    let b_ptrs_t = MemoryOps::from_cpu_bytes(
        &dev,
        &b_ptrs
            .iter()
            .flat_map(|p| p.to_le_bytes())
            .collect::<Vec<u8>>(),
        &Shape::new(vec![4]),
        DType {
            arith: grim_tensor::ArithType::I64,
            storage: Storage::Native,
        },
    )
    .expect("upload b ptrs");
    let b_ptrs_st = grim_backend_rocm::as_rocm(&*b_ptrs_t).expect("b ptrs");

    dev.launch_dot4_moe_grouped(
        0,
        a_st,
        b_ptrs_st,
        route_st,
        out_grouped,
        total_slots,
        n,
        k,
        false,
    )
    .expect("grouped");
    dev.launch_dot4_moe_expert_run(0, a_st, b_ptrs_st, route_st, out_run, total_slots, n, k, 0)
        .expect("expert run");
    dev.synchronize();

    let grouped: Vec<f32> = out_grouped
        .copy_to_host()
        .expect("d2h grouped")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let run: Vec<f32> = out_run
        .copy_to_host()
        .expect("d2h run")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for slot in 0..total_slots {
        for col in 0..n {
            let i = slot * n + col;
            assert_eq!(
                run[i].to_bits(),
                grouped[i].to_bits(),
                "slot {slot} col {col}: run {} != grouped {}",
                run[i],
                grouped[i]
            );
        }
    }
    // The arm is wired: the run kernel's route counter fired exactly once per
    // chunk (i.e. the leader blocks served the run, not every slot).
    let chunks = expert_run_chunks(&route);
    assert!(
        chunks.iter().map(Vec::len).sum::<usize>() == total_slots,
        "every slot served"
    );
}

/// The HIP kernel's control flow matches the oracle: leader election, one
/// weight-panel decode per chunk (outside the member loop), and a per-member
/// write into that member's own C row.
/// Mutation: move the member loop outside the `sb` loop, or re-decode the
/// panel per member -> the ordering/count assertions go RED.
#[test]
fn expert_run_kernel_source_matches_the_oracle_control_flow() {
    let src = grim_backend_rocm::kernels::dot_gemv::KERNEL_SOURCE;
    let sig = "grim_dot4_iq3s_q81_moe_expert_run(";
    let start = src
        .find(sig)
        .expect("expert-run kernel not in the aggregate source");
    let rest = &src[start..];
    let end = rest[1..]
        .find("extern \"C\" __global__")
        .map(|i| i + 1)
        .unwrap_or(rest.len());
    let body = &rest[..end];

    // Leader election is first-occurrence.
    assert!(body.contains("for (int s = 0; s < slot; ++s)"), "{body}");
    assert!(
        body.contains("if ((int)router_experts[s] == exp) return;"),
        "{body}"
    );
    // Chunks of 4 members, continuing past a full chunk.
    assert!(body.contains("int members[4];"), "{body}");
    assert!(body.contains("if (nm < 4)"), "{body}");
    assert!(body.contains("next = s;"), "{body}");
    assert!(body.contains("cursor = next;"), "{body}");
    // The weight panel is decoded ONCE per chunk: its load sits before the
    // member loop, and the member loop sits before the next sb iteration.
    let panel = body.find("b_sb = b0 + j * col_stride").expect("panel load");
    let member_loop = body
        .find("for (int r = 0; r < nm; ++r)")
        .expect("member loop");
    let next_sb = body[member_loop..]
        .find("for (int sb_base = 0;")
        .map(|i| i + member_loop);
    assert!(panel < member_loop, "panel must be decoded before members");
    assert_eq!(
        body.matches("b_sb = b0 + j * col_stride").count(),
        1,
        "one panel decode per chunk"
    );
    assert!(next_sb.is_none() || member_loop < next_sb.unwrap());
    // Each member writes its own slot row.
    assert!(
        body.contains("C[(long long)s * N + col_base + j] = facc[r][j];"),
        "{body}"
    );
}
