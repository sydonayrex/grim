# Plan (Revised): Top 5 Qwen3.8 Performance Upgrades (2× RDNA4 `gfx1201` + `gfx1200`)

Status: REVISED 2026-12-06 — Phase 0/1 re-scoped to the WMMA-chunk64 delta; Phase 5 FP4 re-scoped to dense-arena parity; 3-lane Q8_1 split-K fix is a prerequisite.

## Goal Description

Execute the 5 highest-ROI optimizations from **Strata**, **Tandem.cpp**, **Basalt**, and **Ninfer (`r9700`)** for `Qwen3.8-27B` (dense + looped) and `Qwen3.8-Flash-Next` (180B MoE + low-rank `hc=4`), grounded in the delivery tree `/drive/bigfast/grim` (branch `backup/zero-rocblas-kernels`, HEAD `1cf6b023`) and live GPU state (**15.25 GiB free on GPU0 gfx1201**, **15.87 GiB free on GPU1 gfx1200** — sufficient for live `hiprtc` compilation and single-layer / kernel-level GPU parity tests right now).

**Delta audit (grep-verified 2026-12-06 against HEAD `1cf6b023`) — the two "new work" items are mostly already present:**

Genuine deltas (absent in D, drafted in the `grim_loops_crate_feasibility` worktree W, uncommitted):
- `v5_chunk64` kernel family: `grim_gdn_chunk64_prep_cumsum` / `_kkt` / `_kkt_wmma12` / `_fwd` / `_fwd_wmma12` (W `compute_kernels.rs:3261/3299/3404/3523/3653`).
- Dense-arena `KvArenaFormat::Fp4` (E2M1, group-32, 0.625 B/elem) with append/attend kernels (W `qkv_attention.rs:13282`).
- `grim_gdn_commit_n`; Phase 2 fused HC kernels; `ExpertFrequencyProfile`; tests `gdn_chunk64_parity` / `moe_coexec_parity` / `gdn_commit_parity`.

Pre-existing in D (reuse targets, never rebuild):
- gfx12 WMMA builtins `__builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32_gfx12` (5 files; `v4_wy32` scan at `compute_kernels.rs:3387`, CH=32, 61,824 B LDS).
- `grim_kda_lds_barrier()` = `s_waitcnt lgkmcnt(0)` + `__builtin_amdgcn_s_barrier()` (`compute_kernels.rs:2839`; +15% on v3, commit `c88eb412`).
- Paged FP4: NVFP4/MXFP4/Nutcracker device dequant arms (`qkv_attention.rs:2126-2184`) + host packers (`qwen35.rs:8131-8182`) — eager-only, not graph-capturable.
- Dense arena formats Kv4/Kv5/Kv6 Lloyd-Max+FWHT-D (`qkv_attention.rs:158-162`).
- i4-lane split-K fix pattern (commit `1fc2d495`).
- Older chunk-64 lineage: `gdn_wy_chunk_64_kernel` (`gla_kernels.rs:199`) + f64 Rust oracle `gated_delta_rule_wy_chunk_64` (`qwen4exp_gdn.rs:248`) + `tests/gdn_wy_chunk_oracle.rs`. [The HIP stub was removed 2026-12-09; the host oracle and its test remain, and the GPU chunked path is v5_chunk64 (`grim_gdn_chunk64_fwd`).]
- Test `graph_i8_append_and_attend_match_eager_f32` (`crates/grim-backend-rocm/tests/qkv_attention.rs:2483` — tiny geometry only).

Live bug (confirmed in D): the int8/q81/whitecrow attention launchers contain a **default-on Q8_1 split-K branch** that runs a 36-byte-block Q8_1 kernel over non-Q8_1 arenas with **no scale sidecars** (see Phase 5a).

```mermaid
flowchart TD
    P0["Phase 0: rebase + land v5_chunk64 onto D; fix E0061; parity gate"] --> P1["Phase 1: measure WMMA12 chunk64 (drafted); v4 barrier rider; CH=64 resident tile DECLINED"]
    P2["Phase 2: Qwen38HC low-rank fusion + pre-alloc router (Tandem)"] --> P4["Phase 4: hot-expert VRAM pinning + AVX2 CPU/GPU MoE co-exec (Basalt + Tandem)"]
    P1 --> P3["Phase 3: Looped HIP DecodeGraph in decode_graph_loop.rs (Ninfer)"]
    P3 --> P5["Phase 5a: 3-lane Q8_1 split-K fix (int8/q81/whitecrow)"]
    P5 --> P5b["Phase 5b: dense-arena Fp4 rebase + byte-account; grim_gdn_commit_n"]
```

---

## Landing: W → D (read before any code edit)

Implementation is drafted in worktree W (`/home/nelson/.gemini/antigravity/worktrees/grim/grim_loops_crate_feasibility`, base `18e1ed40`, ~49 commits behind D). **Rebase W's edits onto D, never the reverse:**

- W's `compute_kernels.rs` fork **drops** `grim_kda_lds_barrier()` (+15% v3, `c88eb412`) and uses full `__syncthreads()` — land W's v5 family onto **D's** file; append new kernels at the **END** of the shared `KERNEL_SOURCE` (mid-string inserts flip Gate D token 31 → 31/32).
- W's `qkv_attention.rs` fork **predates** the Kv4/Kv5/Kv6 arena line — re-express `KvArenaFormat::Fp4` on D's enum + parser + `graph_kernel_pair()` (`qkv_attention.rs:120-237`); a file-level overwrite regresses KV4/5/6.
- W's `device_recurrent.rs` changes `kda_scan_choice` 6-arg → 3-arg, breaking `tests/kda_scan_chunked_parity.rs:85,524` (E0061, reproduced) and stranding `GRIM_KDA_SCAN_CHUNKED` toggles in `tests/long_ctx_bench.rs:721,741` — restore D's 6-arg signature, add v5 as an extra branch.
- W's root `Cargo.toml` re-adds the `grim-cl-hip` cubecl fork that D **deleted** in `ac7522d9` — must not land.
- W-side perf numbers predate `dfc85c55` (zero-rocBLAS engine), `4533df59` (few-row WMMA tile + split-K), `1cf6b023` (GDN gate fusion −11% TTFT) — re-baseline every measurement against D.

**27B live-bench hygiene:** set `GRIM_KV_CACHE_LEN=8192` (dynamic-KV sizing ignores it — open ~1.79 GiB OOM), `GRIM_HSACO_CACHE_DIR=$HOME/.cache/grim/hsaco_cache` (the resolved "hang" was grim's 11 GB hsaco cache filling `/tmp` tmpfs), verify the prompt's **actual token count** from the CLI's own TTFT line (`word####` filler ≈ 6.7 tok/word — a 49 KB "4k prompt" was 27,522 tokens), and re-run `grim-cli tune` before trusting any perf number (the purged `.autotune_cache/gfx1201.json` explains the 421-vs-960 tok/s regression). Persist tune snapshots to `plans/autotune_cache_backup/`.

---

### Phase 0 — Rebase + Land `v5_chunk64` (FP32) with Parity Gate

#### [LAND onto D] `crates/grim-backend-rocm/src/kernels/compute_kernels.rs`
- Land the v5 3-stage FP32 family (`grim_gdn_chunk64_prep_cumsum`, `_kkt`, `_fwd`) from W onto D's file, preserving `grim_kda_lds_barrier()`. Append at END of `KERNEL_SOURCE`.
- **LDS budget assertion (blocking):** W's `chunk64_kkt` declares 66,688 B static LDS — over the repo's 64 KiB design assumption (`occupancy.rs:285`, `tile_picker.rs:78`). Shrink the tile (overlap/relocate `s_red`/`g_sh`/`b_sh` or `ks`/`qs` staging) **or** land behind an explicit opt-in that documents the occupancy cliff. A kernel silently exceeding the budget is rejected.
- Replace any plain `__syncthreads()` in the landed kernels with `grim_kda_lds_barrier()` where the ordering is LDS-only.

#### [MODIFY] `crates/grim-backend-rocm/src/device/device_recurrent.rs`
- Keep D's 6-arg `kda_scan_choice(head_dim, seq_len, num_value_heads, gpu_target, chunked_requested, reg_disabled)` (`:50`); add `v5_chunk64` as an **env+arch-gated branch** (gfx1200/1201, default OFF), not W's 3-arg auto-select. This fixes the E0061 break.

#### [MODIFY] tests
- `tests/kda_scan_chunked_parity.rs:85,524` — keep the 6-arg calls (compiles again).
- `tests/long_ctx_bench.rs:721,741` — `GRIM_KDA_SCAN_CHUNKED` arms work again once the env read is restored.

#### [NEW] `crates/grim-backend-rocm/tests/gdn_chunk64_parity.rs`
- House bootstrap: `gpu_test_enabled()` + `gpu_test_lock()` + `RocmDevice::try_new(0)` (NOT `shared(0)`).
- Oracle: the f64 CPU oracle `gated_delta_rule_wy_chunk_64` (`crates/grim-models/transformer/src/qwen4exp_gdn.rs:248`) — already exists, do not rebuild.
- Metric (house): **rel_L2 ≤ 1e-3 on `out`, final-state cosine ≥ 0.99999** (`kda_scan_chunked_parity.rs:412-415,439`); T=2048 out ≤ 1e-3 / state ≤ 6e-4. The draft's `max_abs_diff < 1e-4` is not the house metric.
- `seq_len ∈ {64, 128, 192, 513, 2048}`, `head_dim = 128`, `nv = 48, nk = 16`.

### Phase 1 — Measure the WMMA12 Chunk64 Port (already drafted; do NOT extend)

#### [LAND onto D] `compute_kernels.rs` WMMA variants
- `_kkt_wmma12` / `_fwd_wmma12` exist in W. Exact builtin spelling: `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12` / `..._bf16_w32_gfx12` (D `wmma_gemm.rs:1121`). Barrier = `grim_kda_lds_barrier()`; raw `s_barrier` asm is rejected by the gfx1201 assembler; `s_wait_dscnt` is not a barrier.
- **CH=64 resident WMMA tile DECLINED** — v4-shaped layout at C=64 needs ≥ 98.8 KiB LDS. Strata's gfx12 ground truth is **CH=16** (`GW_CK=16`, `gdn_wmma12.inc:197-207`, 31,360 B staging); strata's "64" is a min-prompt-length gate, not a chunk size. If a WMMA win is ever justified, CH=64 exists only as an **outer logical loop over resident 16/32 microchunks**.
- **Rider (cheap, in-file):** swap `v4_wy32`'s plain `__syncthreads()` (`:3476,:3483,:3495,:3517`) → `grim_kda_lds_barrier()` — v4 never received the +15% barrier treatment v3 got.

#### [MODIFY] `device_recurrent.rs`
- WMMA12 auto-select on gfx1200/1201 **within the v5 branch only**; escape `GRIM_GDN_DEBUG=force_v3` (A/B needs 2 processes — `OnceLock` is process-scoped).

#### Perf-gate honesty
- Measured evidence: v3 ≈ v4_wy32 **tie at seq ≥ 512**, v4 +1.18× only at 128; tie re-confirmed on a real 27B trace (scan ≈ 19% of TTFT). Any v5/WMMA claim requires a **same-session** forced-arm A/B on `tests/kda_scan_variant_bench.rs` (force arms explicitly — under a default-on policy the "v3" arm silently picks v4). No absolute tok/s across sessions.

### Phase 2 — `Qwen38HyperConnection` Low-Rank Fusion + Pre-Allocated Router (Tandem)

#### [MODIFY] `compute_kernels.rs` + `layer_elementwise.rs`
- Add `grim_scale_silu_f32` (fuses `mul_scalar(1/hc_count)` + silu) and `grim_sigmoid_weighted_stream_reduce_f32` (fuses sigmoid + 4-stream weighted reduce). Absent in D — genuine new kernels; append at END of `KERNEL_SOURCE`; golden-oracle + mutation-proof each.

#### [MODIFY] `qwen4exp_moe_device.rs` / `qwen4exp_flash_next.rs`
- `moe_device_router_enabled()` is env-gated today (`qwen4exp_moe_device.rs:152`, `GRIM_MOE_DEVICE_ROUTER`). Making it always-on **breaks** `tests/moe_device_router_test.rs:44-58` (asserts `!enabled()` when env unset) — update the test in the same commit.
- Replace the 3 `dev.zeros` per router call (`qwen4exp_moe_device.rs:199-201`) with one pre-allocated packed scratch; 1 D2H readback of `(ids, weights)`.

### Phase 3 — Looped HIP DecodeGraph (`decode_graph_loop.rs`, Ninfer pattern)

- Code already drafted in W (backend `decode_graph_loop.rs` + transformer loop plumbing + `qwen35_looped.rs` / `qwen38_flash_next_looped.rs` tests, both compiled). Land onto D unchanged except:
- **Clear the capture refusal:** W's `decode_graph.rs:8163-8167` refuses capture when `loop_adapter.is_some()` — Phase 3 must lift this behind a parity-passed flag, verified against eager `Qwen35::forward` on a tiny synthetic GPU0 model before enabling.
- Slot counts: `N+(T-1)*core_len` (`grim-loops/src/config.rs:406`) — 80 @ T=2, 96 @ T=3 is one topology, not a formula inverse.

### Phase 4 — Hot-Expert VRAM Pinning + AVX2 CPU/GPU MoE Co-Execution (Basalt + Tandem)

- `ExpertFrequencyProfile` + `.prof`/JSON sidecar loader: drafted in W's `grim-nn/src/expert_offload.rs`, absent in D — land onto D.
- AVX2 GEMV fns exist but are `pub(crate)` (`crates/grim-quant/src/packed_gemm.rs:60,118,183,256,391`): promote to `pub` for the co-exec partitioner (VRAM-resident experts on ROCm stream, RAM-resident via Rayon + AVX2, 1 H2D reduce + `axpy_on_device`).

### Phase 5a — PREREQUISITE: 3-Lane Q8_1 Split-K Fix (int8 / q81 / whitecrow)

Confirmed live in D. The branch runs a 36-byte-block Q8_1 kernel over non-Q8_1 arenas **with no scale sidecars**, and the scratch pool prewarm sizes 8 splits while allocation sizes 64 — so graph capture takes the wrong kernel depending on process history ("sometimes garbage, eager correct").

- Affected launchers: int8 `launch_qkv_attention_dev_batch_i8` branch `qkv_attention.rs:13050`; **q81 `:13837`; whitecrow `:14110`** (i4 lane is clean — fixed by `1fc2d495`; copy that fix pattern, do not invent a new one).
- Companion defects: split-K partial layout `grim_qkv_attention_splitk_combine` (`:5199-5220`) vs writer (`:5167-5183`, missing slot offset); `out_max` layout divergence (`:5013-5014` vs i8 `:4577`) vs the `[batch*num_heads]` buffer (`decode_graph_buffers.rs:182-183`); scratch pool `get_or_alloc_splitk_scratch` (`:15594`, `SPLIT_K=64` `:15599`) vs prewarm 8.
- **Discriminator first:** `GRIM_Q81_ATTN_SPLITK=0` ⇒ 27B-geometry replay must match eager f32. Then mutation-proof: re-enable the branch and confirm the gate goes RED before removing/fixing it.
- After green: lift the int8 graph refusal `decode_graph.rs:8144-8168` (currently needs `GRIM_ALLOW_INT8_GRAPH=1`).

### Phase 5b — Dense-Arena FP4 (rebase + byte-account) + `grim_gdn_commit_n`

- The arena format + append/attend kernels already exist in W (`KvArenaFormat::Fp4`, E2M1 group-32, 0.625 B/elem, W `qkv_attention.rs:13282`). Delta = re-express on D's enum + parser + `graph_kernel_pair()` (`:120-237`).
- **Byte-account gate (blocking):** Fp4 must win on bytes at equal-or-better quality against **WhiteCrow (67 B/128), Kv4/Kv5/Kv6, NVFP4 (9 B/16), MXFP4 (17 B/32)** — no promotion without a demonstrated byte win. Quality harness: `kv_quant_quality.rs` pattern (top-1 + KL vs f32-KV ref).
- Host wiring: extents `qwen35.rs:8990-9010`, packed-width match `decode_graph.rs:4016-4077`; parity tests mirroring `tests/i8_kv_arena_parity.rs` at 27B geometry (hd=256, nkv=4, heads=24, seeded arena, graph replay vs eager f32).
- Device FP4 helpers to reuse: `mxfp4_gemm.rs` (`nvfp4_block_scale` :27, `nvfp4_decode_code` :31, `mxfp4_e2m1x4_valu` :59, `mxfp4_byte_to_f16x2_valu` :71); `shared_device_fns.rs` (`mxfp4_to_float_hip` :82, `nutcracker_to_float_hip` :127); host `grim-quant/src/lib.rs` (`quant_nvfp4` :3528, `dequant_nvfp4` :3481).
- `grim_gdn_commit_n` (ported from Basalt `gdn_commit.cuh`): wiring target is `commit_graph_spec_state` — **M=2 KDA-only** (`decode_graph.rs:6060-6110`); partial accept = `rollback_graph_to_accepted` (`:6723-6832`). Not a generic multi-token commit as first drafted.

---

## Verification Plan

House test bootstrap everywhere: `gpu_test_enabled()` + `gpu_test_lock()` + `RocmDevice::try_new(0)` (`tests/kda_scan_chunked_parity.rs:42-53`).

```bash
# Build health (currently FAILS with E0061 in W — must pass after Phase 0)
cargo check -p grim-backend-rocm --tests
cargo check --workspace

# Phase 0: v5 FP32 vs v3 + f64 oracle; rel_L2 <= 1e-3, state cos >= 0.99999
cargo test -p grim-backend-rocm --test gdn_chunk64_parity

# Phase 0/1: forced-arm A/B bench (same-session ratios only)
cargo test -p grim-backend-rocm --test kda_scan_variant_bench -- --nocapture

# Phase 2/3: looped-graph tests
cargo test -p grim-models-transformer --test qwen35_looped --test qwen38_flash_next_looped

# Phase 4: co-exec parity (new test — name it moe_coexec_parity so this command is real)
cargo test -p grim-models-transformer --test moe_coexec_parity

# Phase 5a: 27B-geometry 3-lane regression (new; the existing
# graph_i8_append_and_attend_match_eager_f32 in grim-backend-rocm is tiny-geometry only)
GRIM_Q81_ATTN_SPLITK=0 cargo test -p grim-backend-rocm --test qkv_attention graph_i8_append_and_attend_match_eager_f32

# Phase 5b: Fp4 arena parity (new) + commit kernel (new — name it gdn_commit_parity)
cargo test -p grim-backend-rocm --test fp4_kv_arena_parity
cargo test -p grim-backend-rocm --test gdn_commit_parity
```

Rules:
- Every command's filter must match **≥ 1 real test** — no filter-form green-on-zero-tests.
- Each new gate must be shown to **fail** (mutation proof) before it counts.
- Gate D parity re-runs after ANY `KERNEL_SOURCE` edit (HIPRTC); new kernels appended at END only.
- 27B e2e only after 5a/5b gates: `GRIM_KV_CACHE_LEN=8192`, `GRIM_HSACO_CACHE_DIR=$HOME/.cache/grim/hsaco_cache`, autotune cache restored, token count verified from the TTFT line; exit 0 + coherent output.
