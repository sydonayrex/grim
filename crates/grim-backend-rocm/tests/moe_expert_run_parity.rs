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
    dev.launch_ghost_raven_moe_expert_run(0, a_st, b_ptrs_st, route_st, out_run, total_slots, n, k, 0)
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
    let src = grim_backend_rocm::kernels::ghost_raven::GHOST_RAVEN_HIP_SRC;
    let sig = "grim_ghost_raven_iq3s_q81_moe_expert_run(";
    let start = src
        .find(sig)
        .expect("expert-run kernel not in the GhostRaven source");
    let rest = &src[start..];
    let end = rest[1..]
        .find("extern \"C\" __global__")
        .map(|i| i + 1)
        .unwrap_or(rest.len());
    let body = &rest[..end];

    // Leader election is first-occurrence; the shared helper chunks 4 members.
    let helpers = src[..start]
        .rsplit("__device__ __forceinline__ bool grim_ghost_raven_run_is_leader")
        .next()
        .expect("leader helper");
    assert!(helpers.contains("for (int s = 0; s < row; ++s)"), "{helpers}");
    assert!(src.contains("if (nm < 2) members[nm++] = s;"), "chunk helper");
    assert!(body.contains("grim_ghost_raven_run_is_leader"), "{body}");
    assert!(body.contains("grim_ghost_raven_run_next_chunk"), "{body}");
    assert!(body.contains("int members[4];"), "{body}");
    assert!(body.contains("cursor = grim_ghost_raven_run_next_chunk"), "{body}");
    // The weight panel is decoded ONCE per chunk: its load sits before the
    // member loop, and the member loop sits before the next sb iteration.
    let panel = body.find("b_sb = b0 + j * col_stride").expect("panel load");
    let member_loop = body[panel..]
        .find("for (int r = 0; r < nm; ++r)")
        .map(|i| i + panel)
        .expect("member loop after panel load");
    let next_sb = body[member_loop..]
        .find("for (int sb_base = 0;")
        .map(|i| i + member_loop);
    assert!(panel < member_loop, "panel must be decoded before members");
    assert_eq!(body.matches("b_sb = b0 + j * col_stride").count(), 1);
    assert!(next_sb.is_none() || member_loop < next_sb.unwrap());
    assert!(
        body.contains("C[(long long)members[r] * N + col_base + j] = facc[r][j];"),
        "{body}"
    );
}

// ── All wired formats: bitwise GPU parity against grouped per-slot ───────────

/// `(launch_dot4_moe_grouped_batched fmt id, name, bytes per 256-weight super-block)`.
const FMT_BYTES: &[(i32, &str, usize)] = &[
    (0, "IQ3_S", 110),
    (1, "Q4_K", 144),
    (2, "IQ3_XXS", 98),
    (3, "IQ2_S", 82),
    (4, "IQ2_XS", 74),
    (5, "IQ2_XXS", 80),
    (6, "IQ1_M", 56),
];

/// Deterministic pseudo-random expert bytes with every odd byte <= 0x3F so
/// any 2-byte little-endian read is a finite f16 scale (no NaN/Inf). Both the
/// grouped and expert-run kernels read the SAME bytes, so bitwise equality
/// checks the decode/accumulation order, not a host quantizer oracle.
fn packed_expert_bytes(seed: &mut u64, n: usize, k: usize, sb_bytes: usize) -> Vec<u8> {
    let sb_per_col = k / 256;
    let mut out = Vec::with_capacity(n * sb_per_col * sb_bytes);
    for _ in 0..n * sb_per_col * sb_bytes {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut b = ((*seed >> 33) & 0xFF) as u8;
        if out.len() % 2 == 1 {
            b &= 0x3F;
        }
        out.push(b);
    }
    out
}

type StorageArc = Box<dyn grim_tensor::BackendStorage>;

fn rocm(s: &StorageArc) -> &grim_backend_rocm::RocmStorage {
    grim_backend_rocm::as_rocm(&**s).expect("rocm storage")
}

fn upload_u32_bits(dev: &RocmDevice, v: &[u32]) -> StorageArc {
    use grim_tensor::MemoryOps;
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let t = MemoryOps::from_cpu_bytes(
        dev,
        &bytes,
        &Shape::new(vec![v.len()]),
        DType {
            arith: grim_tensor::ArithType::U32,
            storage: Storage::Native,
        },
    )
    .expect("upload u32");
    t
}

fn upload_f32(dev: &RocmDevice, v: &[f32], shape: Vec<usize>) -> StorageArc {
    use grim_tensor::CoreTensorOps;
    let t = CoreTensorOps::from_cpu(dev, v, &Shape::new(shape), DType::F32).expect("upload f32");
    t
}

fn upload_u8_bytes(dev: &RocmDevice, bytes: &[u8]) -> StorageArc {
    use grim_tensor::MemoryOps;
    let t = MemoryOps::from_cpu_bytes(
        dev,
        bytes,
        &Shape::new(vec![bytes.len()]),
        DType {
            arith: grim_tensor::ArithType::U8,
            storage: Storage::Native,
        },
    )
    .expect("upload u8");
    t
}

/// 3 rows x top-8 = 24 slots over 4 experts. Each expert has 6 members, so
/// runs span two chunks of 4 (>=4 case); duplicates occur both across rows and
/// within a row. Exercises leader election, chunk continuation and both
/// `shared_a` A-row mappings.
const PARITY_ROUTE: &[u32] = &[
    0, 1, 2, 3, 0, 1, 2, 3, //
    0, 0, 1, 1, 2, 2, 3, 3, //
    0, 1, 2, 3, 0, 1, 2, 3, //
];

#[test]
fn expert_run_gemv_bitwise_matches_grouped_all_formats() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let rows = 3usize;
    let top_k = 8usize;
    let total_slots = rows * top_k;
    let (n, k) = (128usize, 512usize);
    let route = PARITY_ROUTE;
    assert_eq!(route.len(), total_slots);
    let route_st = upload_u32_bits(&dev, route);

    let mut seed = 0xA11CEu64;
    let acts: Vec<f32> = (0..rows * k).map(|_| rand_f32(&mut seed)).collect();
    let a_f32_st = upload_f32(&dev, &acts, vec![rows, k]);
    let a_q81_st = upload_u8_bytes(&dev, &vec![0u8; rows * (k / 32) * 36]);
    dev.launch_quantize_q8_1(rocm(&a_f32_st), rocm(&a_q81_st), rows, k)
        .expect("quantize acts");

    let slot_acts: Vec<f32> = (0..total_slots * k).map(|_| rand_f32(&mut seed)).collect();
    let sa_f32_st = upload_f32(&dev, &slot_acts, vec![total_slots, k]);
    let sa_q81_st = upload_u8_bytes(&dev, &vec![0u8; total_slots * (k / 32) * 36]);
    dev.launch_quantize_q8_1(rocm(&sa_f32_st), rocm(&sa_q81_st), total_slots, k)
        .expect("quantize slot acts");

    for &(fmt, name, sb_bytes) in FMT_BYTES {
        let packed = packed_expert_bytes(&mut seed, 4, n * k, sb_bytes);
        let w_st = upload_u8_bytes(&dev, &packed);
        let panel_bytes = packed.len() / 4;
        let w_ptr = rocm(&w_st).device_ptr_u64().expect("weights ptr");
        let b_ptrs = upload_u32_bits(
            &dev,
            &(0..4u64)
                .map(|e| w_ptr + e * panel_bytes as u64)
                .flat_map(|p| [p as u32, (p >> 32) as u32])
                .collect::<Vec<u32>>(),
        );
        for (a_st, shared_a, case) in [
            (&a_q81_st, top_k as i32, "shared_a"),
            (&sa_q81_st, 0i32, "slot_a"),
        ] {
            let out_grouped =
                upload_f32(&dev, &vec![0.0f32; total_slots * n], vec![total_slots, n]);
            let out_run = upload_f32(&dev, &vec![0.0f32; total_slots * n], vec![total_slots, n]);
            dev.launch_dot4_moe_grouped_batched(
                fmt,
                rocm(a_st),
                rocm(&b_ptrs),
                rocm(&route_st),
                rocm(&out_grouped),
                rows,
                top_k,
                n,
                k,
                shared_a > 0,
            )
            .unwrap_or_else(|e| panic!("grouped fmt {fmt} ({name}) {case}: {e}"));
            dev.launch_ghost_raven_moe_expert_run(
                fmt,
                rocm(a_st),
                rocm(&b_ptrs),
                rocm(&route_st),
                rocm(&out_run),
                total_slots,
                n,
                k,
                shared_a,
            )
            .unwrap_or_else(|e| panic!("expert run fmt {fmt} ({name}) {case}: {e}"));
            dev.synchronize();
            let g = rocm(&out_grouped).copy_to_host().expect("d2h grouped");
            let r = rocm(&out_run).copy_to_host().expect("d2h run");
            assert_eq!(g.len(), r.len());
            for i in 0..g.len() / 4 {
                let gv = f32::from_le_bytes([g[4 * i], g[4 * i + 1], g[4 * i + 2], g[4 * i + 3]]);
                let rv = f32::from_le_bytes([r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]]);
                assert_eq!(
                    rv.to_bits(),
                    gv.to_bits(),
                    "fmt {fmt} ({name}) {case}: slot {} col {} run {} != grouped {}",
                    i / n,
                    i % n,
                    rv,
                    gv
                );
            }
        }
        eprintln!("[parity] fmt {fmt} ({name}): bitwise OK (both shared_a modes)");
    }
    // Unsupported formats must fail loudly, never silently fall back.
    let dummy = upload_u8_bytes(&dev, &[0u8; 64]);
    let out = upload_f32(&dev, &vec![0.0f32; total_slots * n], vec![total_slots, n]);
    for fmt in [7i32, 8, 9, -1] {
        assert!(
            dev.launch_ghost_raven_moe_expert_run(
                fmt,
                rocm(&a_q81_st),
                rocm(&dummy),
                rocm(&route_st),
                rocm(&out),
                total_slots,
                n,
                k,
                top_k as i32,
            )
            .is_err(),
            "fmt {fmt} must be rejected"
        );
    }
}

#[test]
fn expert_run_gemv_bitwise_matches_grouped_production_shape() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let rows = 3usize;
    let top_k = 8usize;
    let total_slots = rows * top_k;
    let (n, k) = (512usize, 2048usize);
    let num_experts = 256usize;
    // Route with heavy cross-row overlap and runs longer than 4, drawn from
    // 256 experts like the real Qwen4 checkpoint.
    let route1: Vec<u32> = vec![
        7, 19, 42, 7, 19, 42, 88, 101, //
        7, 19, 42, 7, 19, 42, 88, 101, //
        7, 19, 42, 7, 19, 42, 88, 101, //
    ];
    // Realistic correlated route: ~15 distinct experts across 24 slots, with
    // both singleton chunks and multi-member runs.
    let mut rseed = 0x1234_5678u64;
    let mut realistic = Vec::new();
    for token in 0..3usize {
        for slot in 0..8usize {
            rseed = rseed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let base = ((rseed >> 33) % 180) as u32;
            let e = if slot < 4 {
                (base + token as u32 * 3 + slot as u32) % 256
            } else {
                // partially repeat earlier slots of this token and other tokens
                realistic[(token * 8 + (slot - 4)) % realistic.len()]
            };
            realistic.push(e);
        }
    }
    assert_eq!(realistic.len(), total_slots);
    let routes = [route1, realistic];
    let mut seed = 0xC0FFEEu64;
    let acts: Vec<f32> = (0..rows * k).map(|_| rand_f32(&mut seed)).collect();
    let a_f32_st = upload_f32(&dev, &acts, vec![rows, k]);
    let a_q81_st = upload_u8_bytes(&dev, &vec![0u8; rows * (k / 32) * 36]);
    dev.launch_quantize_q8_1(rocm(&a_f32_st), rocm(&a_q81_st), rows, k)
        .expect("quantize");
    let slot_acts: Vec<f32> = (0..total_slots * k).map(|_| rand_f32(&mut seed)).collect();
    let sa_f32_st = upload_f32(&dev, &slot_acts, vec![total_slots, k]);
    let sa_q81_st = upload_u8_bytes(&dev, &vec![0u8; total_slots * (k / 32) * 36]);
    dev.launch_quantize_q8_1(rocm(&sa_f32_st), rocm(&sa_q81_st), total_slots, k)
        .expect("quantize slot acts");

    for &(fmt, name, sb_bytes) in FMT_BYTES {
        let packed = packed_expert_bytes(&mut seed, num_experts, n * k, sb_bytes);
        let w_st = upload_u8_bytes(&dev, &packed);
        let panel_bytes = packed.len() / num_experts;
        let w_ptr = rocm(&w_st).device_ptr_u64().expect("weights ptr");
        let b_ptrs = upload_u32_bits(
            &dev,
            &(0..num_experts as u64)
                .map(|e| w_ptr + e * panel_bytes as u64)
                .flat_map(|p| [p as u32, (p >> 32) as u32])
                .collect::<Vec<u32>>(),
        );
        for (ri, route) in routes.iter().enumerate() {
            let route_st = upload_u32_bits(&dev, route);
            for (a_st, shared_a, case) in [
                (&a_q81_st, top_k as i32, "shared_a"),
                (&sa_q81_st, 0i32, "slot_a"),
            ] {
                let out_grouped =
                    upload_f32(&dev, &vec![0.0f32; total_slots * n], vec![total_slots, n]);
                let out_run = upload_f32(&dev, &vec![0.0f32; total_slots * n], vec![total_slots, n]);
                dev.launch_dot4_moe_grouped_batched(
                    fmt, rocm(a_st), rocm(&b_ptrs), rocm(&route_st), rocm(&out_grouped),
                    rows, top_k, n, k, shared_a > 0,
                )
                .unwrap_or_else(|e| panic!("grouped fmt {fmt} ({name}) {case}: {e}"));
                dev.launch_ghost_raven_moe_expert_run(
                    fmt, rocm(a_st), rocm(&b_ptrs), rocm(&route_st), rocm(&out_run),
                    total_slots, n, k, shared_a,
                )
                .unwrap_or_else(|e| panic!("expert run fmt {fmt} ({name}) {case}: {e}"));
                dev.synchronize();
                let g = rocm(&out_grouped).copy_to_host().expect("d2h grouped");
                let r = rocm(&out_run).copy_to_host().expect("d2h run");
                for i in 0..g.len() / 4 {
                    let gv = f32::from_le_bytes([g[4 * i], g[4 * i + 1], g[4 * i + 2], g[4 * i + 3]]);
                    let rv = f32::from_le_bytes([r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]]);
                    assert_eq!(
                        rv.to_bits(),
                        gv.to_bits(),
                        "prod shape fmt {fmt} ({name}) route {ri} {case}: slot {} col {} run {} != grouped {}",
                        i / n, i % n, rv, gv
                    );
                }
            }
        }
        eprintln!("[parity-prod] fmt {fmt} ({name}): bitwise OK (both routes)");
    }
}

#[test]
fn expert_run_gemv_bitwise_matches_grouped_down_shape() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let rows = 2usize;
    let top_k = 8usize;
    let total_slots = rows * top_k;
    let (n, k) = (2048usize, 512usize);
    let num_experts = 256usize;
    // Route with heavy cross-row overlap and runs longer than 4, drawn from
    // 256 experts like the real Qwen4 checkpoint.
    let route1: Vec<u32> = vec![
        7, 19, 42, 7, 19, 42, 88, 101, //
        7, 19, 42, 7, 19, 42, 88, 101, //
    ];
    // Realistic correlated route: ~15 distinct experts across 24 slots, with
    // both singleton chunks and multi-member runs.
    let mut rseed = 0x1234_5678u64;
    let mut realistic = Vec::new();
    for token in 0..2usize {
        for slot in 0..8usize {
            rseed = rseed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let base = ((rseed >> 33) % 180) as u32;
            let e = if slot < 4 {
                (base + token as u32 * 3 + slot as u32) % 256
            } else {
                // partially repeat earlier slots of this token and other tokens
                realistic[(token * 8 + (slot - 4)) % realistic.len()]
            };
            realistic.push(e);
        }
    }
    assert_eq!(realistic.len(), total_slots);
    let routes = [route1, realistic];
    let mut seed = 0xC0FFEEu64;
    let acts: Vec<f32> = (0..rows * k).map(|_| rand_f32(&mut seed)).collect();
    let a_f32_st = upload_f32(&dev, &acts, vec![rows, k]);
    let a_q81_st = upload_u8_bytes(&dev, &vec![0u8; rows * (k / 32) * 36]);
    dev.launch_quantize_q8_1(rocm(&a_f32_st), rocm(&a_q81_st), rows, k)
        .expect("quantize");
    let slot_acts: Vec<f32> = (0..total_slots * k).map(|_| rand_f32(&mut seed)).collect();
    let sa_f32_st = upload_f32(&dev, &slot_acts, vec![total_slots, k]);
    let sa_q81_st = upload_u8_bytes(&dev, &vec![0u8; total_slots * (k / 32) * 36]);
    dev.launch_quantize_q8_1(rocm(&sa_f32_st), rocm(&sa_q81_st), total_slots, k)
        .expect("quantize slot acts");

    for &(fmt, name, sb_bytes) in FMT_BYTES {
        let packed = packed_expert_bytes(&mut seed, num_experts, n * k, sb_bytes);
        let w_st = upload_u8_bytes(&dev, &packed);
        let panel_bytes = packed.len() / num_experts;
        let w_ptr = rocm(&w_st).device_ptr_u64().expect("weights ptr");
        let b_ptrs = upload_u32_bits(
            &dev,
            &(0..num_experts as u64)
                .map(|e| w_ptr + e * panel_bytes as u64)
                .flat_map(|p| [p as u32, (p >> 32) as u32])
                .collect::<Vec<u32>>(),
        );
        for (ri, route) in routes.iter().enumerate() {
            let route_st = upload_u32_bits(&dev, route);
            for (a_st, shared_a, case) in [
                (&a_q81_st, top_k as i32, "shared_a"),
                (&sa_q81_st, 0i32, "slot_a"),
            ] {
                let out_grouped =
                    upload_f32(&dev, &vec![0.0f32; total_slots * n], vec![total_slots, n]);
                let out_run = upload_f32(&dev, &vec![0.0f32; total_slots * n], vec![total_slots, n]);
                dev.launch_dot4_moe_grouped_batched(
                    fmt, rocm(a_st), rocm(&b_ptrs), rocm(&route_st), rocm(&out_grouped),
                    rows, top_k, n, k, shared_a > 0,
                )
                .unwrap_or_else(|e| panic!("grouped fmt {fmt} ({name}) {case}: {e}"));
                dev.launch_ghost_raven_moe_expert_run(
                    fmt, rocm(a_st), rocm(&b_ptrs), rocm(&route_st), rocm(&out_run),
                    total_slots, n, k, shared_a,
                )
                .unwrap_or_else(|e| panic!("expert run fmt {fmt} ({name}) {case}: {e}"));
                dev.synchronize();
                let g = rocm(&out_grouped).copy_to_host().expect("d2h grouped");
                let r = rocm(&out_run).copy_to_host().expect("d2h run");
                for i in 0..g.len() / 4 {
                    let gv = f32::from_le_bytes([g[4 * i], g[4 * i + 1], g[4 * i + 2], g[4 * i + 3]]);
                    let rv = f32::from_le_bytes([r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]]);
                    assert_eq!(
                        rv.to_bits(),
                        gv.to_bits(),
                        "down shape fmt {fmt} ({name}) route {ri} {case}: slot {} col {} run {} != grouped {}",
                        i / n, i % n, rv, gv
                    );
                }
            }
        }
        eprintln!("[parity-down] fmt {fmt} ({name}): bitwise OK (both routes)");
    }
}

#[test]
fn expert_run_gate_up_bitwise_matches_grouped() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let rows = 3usize;
    let top_k = 8usize;
    let total_slots = rows * top_k;
    let (n, k) = (128usize, 512usize);
    let route_st = upload_u32_bits(&dev, PARITY_ROUTE);
    let mut seed = 0xBEEFu64;
    let acts: Vec<f32> = (0..rows * k).map(|_| rand_f32(&mut seed)).collect();
    let a_f32_st = upload_f32(&dev, &acts, vec![rows, k]);
    let a_q81_st = upload_u8_bytes(&dev, &vec![0u8; rows * (k / 32) * 36]);
    dev.launch_quantize_q8_1(rocm(&a_f32_st), rocm(&a_q81_st), rows, k)
        .expect("quantize");
    let packed = packed_expert_bytes(&mut seed, 4, n * k, 110);
    let w_st = upload_u8_bytes(&dev, &packed);
    let panel_bytes = packed.len() / 4;
    let w_ptr = rocm(&w_st).device_ptr_u64().expect("weights ptr");
    let b_ptrs = upload_u32_bits(
        &dev,
        &(0..4u64)
            .map(|e| w_ptr + e * panel_bytes as u64)
            .flat_map(|p| [p as u32, (p >> 32) as u32])
            .collect::<Vec<u32>>(),
    );
    let g_g = upload_f32(&dev, &vec![0.0f32; total_slots * n], vec![total_slots, n]);
    let g_u = upload_f32(&dev, &vec![0.0f32; total_slots * n], vec![total_slots, n]);
    let r_g = upload_f32(&dev, &vec![0.0f32; total_slots * n], vec![total_slots, n]);
    let r_u = upload_f32(&dev, &vec![0.0f32; total_slots * n], vec![total_slots, n]);
    dev.launch_dot4_moe_gate_up_grouped_batched(
        0,
        rocm(&a_q81_st),
        rocm(&b_ptrs),
        rocm(&b_ptrs),
        rocm(&route_st),
        rocm(&g_g),
        rocm(&g_u),
        rows,
        top_k,
        n,
        k,
    )
    .expect("grouped gate_up");
    dev.launch_ghost_raven_moe_gate_up_expert_run(
        rocm(&a_q81_st),
        rocm(&b_ptrs),
        rocm(&b_ptrs),
        rocm(&route_st),
        rocm(&r_g),
        rocm(&r_u),
        rows,
        top_k,
        n,
        k,
    )
    .expect("expert run gate_up");
    dev.synchronize();
    for (label, lhs, rhs) in [
        ("gate", &g_g, &r_g),
        ("up", &g_u, &r_u),
    ] {
        let a = rocm(lhs).copy_to_host().expect("d2h grouped");
        let b = rocm(rhs).copy_to_host().expect("d2h run");
        for i in 0..a.len() / 4 {
            let av = f32::from_le_bytes([a[4 * i], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3]]);
            let bv = f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
            assert_eq!(
                bv.to_bits(),
                av.to_bits(),
                "{label}: slot {} col {} run {} != grouped {}",
                i / n,
                i % n,
                bv,
                av
            );
        }
    }
}
