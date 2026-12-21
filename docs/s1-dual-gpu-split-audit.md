# S1: Dual-GPU Layer Split Audit

Date: 2026-12-21 (read-only audit; no source changes).
Scope: `multi_gpu_launch.rs`, `p2p_route.rs`, `peer_access.rs`, `scythe2_placement.rs` (`grim-backend-rocm`), `disagg_placement.rs`, `memory_certificate.rs` (`grim-core`).

1. **Layer assignment:**
   - `crates/grim-backend-rocm/src/scythe2_placement.rs:173-349` (`C2plrController::decide`/`decide_miss`): single-rank placement per `(layer_id, shape_bucket, capability_epoch)` via 2-layer MLP + latency budget check (`2*M*N*K / (tflops_fp16 * 1e12)`).
   - `crates/grim-core/src/disagg_placement.rs:33-143`: whole-model roofline verdict (`CoLocated` vs `Disaggregated`), does not assign layers.
   - `crates/grim-backend-rocm/src/multi_gpu_launch.rs:16-91`: splits single kernel's `M` dimension uniformly across `n` GPUs.
2. **KV cache, output head, MTP block location:**
   - None of the 6 files decide or track per-card placement of KV cache, `lm_head`, or MTP block.
   - `crates/grim-core/src/memory_certificate.rs:215,351,359,400-524`: single-card/aggregate preflight ledger only (`AttentionKv`, `Mtp`, `kv_cache_reservation_bytes`).
3. **Hidden-state transfers between cards:**
   - `crates/grim-backend-rocm/src/p2p_route.rs:31-46,146-228`: `copy_route` (`PeerDirect` via `p2p_memcpy_async` with fallback to `HostStagingBuffer`, or `HostBounce` D2H+H2D).
   - `crates/grim-backend-rocm/src/peer_access.rs:107-227`: `GRIM_P2P_HOST_BOUNCE` defaults **`true`** (pinned staging D2H -> event -> H2D); `ring_handoff_enabled()` (`:89-100`) defaults **ON** using `BoundaryHandoff` (`:467-680`) spinning on peer-written producer `tail_ptr`.
4. **CU count / measured bandwidth awareness:**
   - **CU count:** NO in all 6 files.
   - **Bandwidth:** `scythe2_placement.rs:263` feeds `GpuCapability.dram_bandwidth_gbps` to the MLP (ignores it in WaveTune latency `:231-240`); `peer_access.rs:295-300,405-407` infers `P2P` vs `Pcie` from `gfx9*` arch name rather than measured GB/s.
5. **Per-card memory accounting (idle vs long prefill):**
   - None per card in these 6 files. `memory_certificate.rs:766-819` certifies aggregate worst-case `target_seq_len`; `:533-746` probes *other* processes' VRAM via `/proc/<pid>/fdinfo`.
   - Real layer placement lives outside these 6 files: model loaders in `grim-models-transformer`, `grim-engine::scythe2`, `grim-cli`, and `CapabilityProfiler`.
