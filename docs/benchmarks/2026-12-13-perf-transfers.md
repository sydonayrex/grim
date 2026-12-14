# Parallel Performance Transfers (rev 4) — Integration Report (2026-12-13)

- **Base commit**: `1f8097e2b` (`origin/main`)
- **Merged tip**: `3ca0a085e` (merge order **A → B → C → D**, zero conflicts)
- **Hardware**:
  - `GPU[0]`: AMD Radeon RX 9070 XT (`gfx1201`, PCI `0000:03:00.0`)
  - `GPU[1]`: AMD Radeon RX 9060 XT (`gfx1200`, PCI `0000:0A:00.0`)
- **Contention**: Idle GPU (`rocm-smi --showpids`: `No KFD PIDs currently running`), all GPU gates serialized via `flock /tmp/grim-gpu.lock`.

---

## Summary Table

| Task | Lane | Verdict | Key Metric / Gate Result | Kernels / Files Touched |
|---|---|---|---|---|
| **C1** | C | **WIRED (default)** | Modes 0–3 tie & edge pins (`+0.0`/`-0.0`, `NaN`, `±Inf`, `top_k == E`, `E = 128/256/512`), mutation proof RED→GREEN on both cards | `moe_d2d_routing_gpu.rs` |
| **C2** | C | **WIRED (default)** | Packed 64-bit key wave-parallel top-k: **3.77x–4.47x** on RX 9070 XT (`4.74 ms → 1.26 ms` / 48L `seq=1`), **3.14x** at `seq=512` on RX 9060 XT; bitwise parity + mutation proof | `charon.rs` (`charon_pack_score_key`, `charon_wave_argmax_topk`) |
| **D1** | D | **WIRED (default)** | Non-serializing per-device event pool (256→4096) + deferred drain; async vs serialized diff **1.42%** (within 5%), 0 leaked events across 1,000 launches, capture-safe | `kernel_infra.rs`, `roc_device.rs` |
| **B1** | B | **FLAG (`GRIM_SUB_ROWS=1` at `m=1`) / KILL (`m>=2`)** | `sub_v3` vs `4row_u4` at `m=1`: **+16.3%** on RX 9070 XT (`58.5 vs 69.9 µs`), **+18.7%** on RX 9060 XT (`121.8 vs 149.8 µs`) at `14336x4096`; loses at `m>=2`; `rel_L2 <= 8.36e-3` + mutation proof | `device/compute/dot_gemv.rs`, `b1_q4k_arm_ladder.rs`, `docs/benchmarks/b1_q4k_baseline_2026-12-13.md` |
| **A1a** | A | **WIRED (default)** | Shared `logits_to_probs_with_params`, `SessionT` sampler accessors, `run.rs` single-residual emission, `grim-engine` greedy derivation; 5-sigma binomial + seeded scalar + T=1 mutation gates PASS | `sampler.rs`, `session.rs`, `speculative_wrapper.rs`, `run.rs`, `requests.rs` |
| **A1b** | A | **WIRED (default)** | `point_mass: true` unconditional for argmax proposals (Qwen3.5 & Qwen4 MTP), chained `M=2` `q != p` fixed; 200k-draw release marginal + mutation gate PASS | `qwen35_mtp_adapter.rs`, `mtp_provider_adapter.rs`, `speculative_wrapper.rs`, `hooks/verify.rs`, `point_mass_verify.rs` |
| **A2** | A | **FLAG (`GRIM_PLANE_M3_EXPERIMENT=1`, default `m=2`)** | `gdn_commit_parity` & `conv_commit_parity` PASS; Qwen3.5-27B-MTP-Q4_K_M (`GRIM_KV_ARENA=k8v4`) **8/8 clean (0 divergences, 0 near-ties, 0 hard)** at every width `m = 3..8` | No code changes needed; default kept at `m=2` |

---

## Per-Task Gate Commands & Per-Card Numbers

### Lane C (C1 + C2)
- **Commands**:
  ```bash
  flock /tmp/grim-gpu.lock env GRIM_RUN_GPU_TESTS=1 ROCR_VISIBLE_DEVICES=0 cargo test -p grim-backend-rocm --test moe_d2d_routing_gpu -- c1_ route_topk_flash_next_512 --nocapture
  flock /tmp/grim-gpu.lock env GRIM_RUN_GPU_TESTS=1 ROCR_VISIBLE_DEVICES=1 cargo test -p grim-backend-rocm --test moe_d2d_routing_gpu -- c1_ route_topk_flash_next_512 --nocapture
  flock /tmp/grim-gpu.lock env GRIM_RUN_GPU_TESTS=1 ROCR_VISIBLE_DEVICES=0 cargo test -p grim-backend-rocm --test moe_d2d_routing_gpu -- --ignored bench_c2_router_cost_gate --nocapture
  flock /tmp/grim-gpu.lock env GRIM_RUN_GPU_TESTS=1 ROCR_VISIBLE_DEVICES=1 cargo test -p grim-backend-rocm --test moe_d2d_routing_gpu -- --ignored bench_c2_router_cost_gate --nocapture
  ```
- **Per-card medians (512 experts, top-8, mode 0, 100 launches)**:
  - **RX 9070 XT (`gfx1201`)**: Serial `98.84 µs` (`seq=1`) / `191.76 µs` (`seq=512`) → Packed-key `26.20 µs` (**3.77x**) / `42.92 µs` (**4.47x**).
  - **RX 9060 XT (`gfx1200`)**: Serial `107.68 µs` (`seq=1`) / `256.16 µs` (`seq=512`) → Packed-key `56.00 µs` median (`36.20 µs` min) / `81.48 µs` (**3.14x**).

### Lane D (D1)
- **Commands**:
  ```bash
  cargo test -p grim-backend-rocm --lib kernel_time_tests -- --nocapture
  flock /tmp/grim-gpu.lock env GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --lib d1_gpu_non_serializing_timing_accuracy_leak_and_capture -- --nocapture
  ```
- **Result**:
  - Accuracy/leak/capture GPU gate: `serialized=5371us async=5295us diff=1.42%` (<= 5%), 0 leaked events across 1,000 launches, 0 events recorded while `is_capturing()`.
  - Idle-GPU warm wall-time (`Qwen3.5-9B-Q4_K_M`, 64 tok): `OFF = 5258 ms`, `ON = 6207 ms` (includes model load, prefill, 64-tok decode, and report print).

### Lane B (B1)
- **Commands**:
  ```bash
  flock /tmp/grim-gpu.lock env GRIM_B1_GPU=0 cargo test -p grim-backend-rocm --features rocm --test b1_q4k_arm_ladder -- --nocapture --test-threads=1
  flock /tmp/grim-gpu.lock env GRIM_B1_GPU=1 cargo test -p grim-backend-rocm --features rocm --test b1_q4k_arm_ladder -- --nocapture --test-threads=1
  ```
- **Post-merge Integration re-run (idle GPU)**:
  - **RX 9070 XT (`gfx1201`)**: `m=1` `sub_v3` `88.7 µs` vs `4row_u4` `105.0 µs` (**+15.5%**) at `14336x4096`; 3/3 PASS.
  - **RX 9060 XT (`gfx1200`)**: `m=1` `sub_v3` `101.6 µs` vs `4row_u4` `121.1 µs` (**+16.1%**) at `14336x4096` (`+20.9%` at `4096x4096`); 3/3 PASS.
- **Full tables**: See [b1_q4k_baseline_2026-12-13.md](file:///drive/bigfast/grim/docs/benchmarks/b1_q4k_baseline_2026-12-13.md).

### Lane A (A1a + A1b + A2)
- **Commands**:
  ```bash
  cargo test -p grim-core --lib
  cargo test -p grim-engine --lib enqueue_request_with_sampling_derives_greedy_from_temperature
  cargo test -p grim-cli --bin grim-cli a1a_ -- --nocapture
  cargo test --release -p grim-speculative --test point_mass_verify
  cargo test --release -p grim-speculative --test tree_verify_exactness
  cargo test -p grim-speculative --lib
  flock /tmp/grim-gpu.lock env GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test gdn_commit_parity -- --test-threads=1
  flock /tmp/grim-gpu.lock env GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --test conv_commit_parity -- --test-threads=1
  ```
- **Integration Soaks (`Qwen3.5-27B-MTP-Q4_K_M`, `GRIM_KV_ARENA=k8v4`, idle GPU)**:
  - **Greedy parity soak (default `m=2`)**: `runs=4 divergences=0 near_tie=0 hard=0` — **PASS**.
  - **Sampled soak (`GRIM_MTP_SAMPLED=1`, `temp=0.7`, `seed=42`)**: **PASS** (`decode-graph: active`).
  - **A2 `N=3` 16-run soak (`GRIM_PLANE_M3_EXPERIMENT=1`, `GRIM_MTP_DEPTH=2`)**: `runs=16 divergences=0 near_tie=0 hard=0` — **PASS (16/16)** (plus 8/8 PASS at `m = 3..8`).
  - **Qwen4 e2e smoke**: N/A — no Qwen4 GGUF checkpoint present in `/home/nelson/.grim/models/`.
  - **Pre-existing unrelated unit test failures in `grim-backend-rocm --lib`**: 2/638 (`wmma_routing::block_size_tests::tiled_quant_block_sizes_match_llama_cpp` on `iq2xxs` and `jit_cache::tests::hsaco_kernel_cache_insert_and_get`); `grim-models-transformer --lib` 373/373 PASS.
