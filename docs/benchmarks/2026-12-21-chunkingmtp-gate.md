# Chunking & MTP Gate Ledger — 2026-12-21

Shared ledger for the chunking/MTP adoption plan and sibling plans.
Every number cites its provenance. Unmeasured cells are marked `NOT MEASURED`.

## B1. Per-GPU Measured Ceilings (Dual-GPU RDNA4 Box)

Hardware (`rocminfo` / `rocm-smi`, 2026-12-21):
- GPU 0: AMD Radeon RX 9070 XT (`gfx1201`), 64 CU (32 WGP), 17,095,983,104 B (~16 GiB) VRAM, Infinity Cache 64 MiB.
- GPU 1: AMD Radeon RX 9060 XT (`gfx1200`), 32 CU (16 WGP), 17,095,983,104 B (~16 GiB) VRAM, Infinity Cache 32 MiB.
- Driver/ROCm: ROCm 10.2 / 7.17 (`rocm-smi` warns deprecation as of 10.1).

Baseline vector figures (from committed `rdna4_compute_vectors` runs recorded in `docs/benchmarks/` & `grim-kernel`, 2026-12-18/19):

| Metric | gfx1201 (64 CU, GPU 0) | gfx1200 (32 CU, GPU 1) | Provenance |
|---|---|---|---|
| HBM read ceiling | 624 GB/s | 314 GB/s | `rdna4_compute_vectors` (2026-12-18) |
| HBM write ceiling | 580 GB/s | 294 GB/s | `rdna4_compute_vectors` (2026-12-18) |
| L2 / Infinity Cache read | 1,772 GB/s | 981 GB/s | `rdna4_compute_vectors` (2026-12-18) |
| Infinity Cache knee | 64 → 96 MiB | 32 MiB (hw spec) | `rdna4_compute_vectors` (2026-12-18) |
| Load latency (L1 / L2 / HBM) | 42 / 103 / 280 ns | — / — / 324 ns | `rdna4_compute_vectors` (2026-12-18) |
| Empty launch (eager) | 17.6 us | NOT MEASURED (this session) | `rdna4_compute_vectors` (2026-12-18) |
| HIP graph replay | 2.20 us | 2.81 us | `rdna4_compute_vectors.rs:122` (2026-12-18) |
| WMMA f16 / bf16 / i8 / fp8 / i4 | 122 / 146 / 174 / 379 / 449 TF/s | 58 / 68 / 81 / 179 / 212 TF/s | `rdna4_compute_vectors` (2026-12-18) |

*(Fresh same-session `rdna4_compute_vectors` re-run: queued as live check under `flock /tmp/grim-gpu.lock`.)*

## B2. Per-Model Decode Ceilings & Baselines

Promotion order: Qwen4 MoE → Inkling-2-Mini → dense Qwen3.5/3.8 27B.

| Model | Active Bytes/tok (weights) | KV Format | BW Ceiling (gfx1201, 624 GB/s) | Grim Measured (plain / MTP) | Ollama Measured | Notes / Provenance |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B (GSQ-RCO IQ3_XXS) | ~15–21 GiB shard total (MoE active ~3B) | K8V4 default | NOT MEASURED (needs active-expert byte count @ 4K/32K) | `def binary_search` 64-tok (commit `f5e65b9df`): plain `26.7/33.1 tok/s` (1.00 tok/step, TTFT `699/581 ms`); `mtp_d1` `36.4/36.3 tok/s` (1.88 tok/step, `27.5 ms/tok`); `mtp_d1+v64k` (`C0b`) `35.9/37.5 tok/s` (1.88 tok/step, `27.9/26.7 ms/tok`); **`mtp_d2` `44.6/44.3 tok/s` (3.00 tok/step, `22.4/22.6 ms/tok`, `692.5 GB/s`)** | NOT MEASURED | This session (`task-499`), `flock /tmp/grim-gpu.lock` |
| Inkling-2-Mini (GSQ-RCO) | fits 1 card (16 GB) | F32 capture / K8V4 eager | NOT MEASURED (exact active bytes pending) | 1-card: 42.069 tok/s (23.7 ms p50); 2-card: 31.648 → 35.040 tok/s (+10.77% w/ I2a tier plan) | NOT MEASURED | `campaign-moe-mtp-2026-12-20.md` |
| Qwen3.5/3.8-27B (Q4_K_M / IQ3_S) | ~16–17 GB dense | K8V4 default (MTP) / F16 | ~36–39 tok/s ideal (16 GB @ 624 GB/s, 1-card; lower on 2-card gfx1200 split) | 2k ctx: plain 9.7 tok/s, exact MTP d1 9.0 tok/s; 512 ctx: d1 23.073 tok/s vs d2 20.650 / d3 19.466 / d4 16.800 | `qwen38-exact:latest` (16 GB, 64 tok): **16.81 tok/s**, TTFT **632.96 ms**; `qwen35-9b:latest` (5.7 GB, 64 tok): **49.04 tok/s**, TTFT **104.66 ms** | `campaign-moe-mtp-2026-12-20.md`, `ab-k8v4-fold-2026-12-20.md`, Ollama API (this session) |

## K1. KV Format Gate Summary

See `docs/benchmarks/ab-k8v4-fold-2026-12-20.md` for full L4 data and `plans/Grim_KV_Parking_Lot.md` for scale-omission corrections (~0.84 B/elem real K8V4 incl. scales).

| Model | K8V4 Status | Mean KL vs Q8_1 / F32 | Top-1 | Gate / Notes |
|---|---|---|---|---|
| Qwen3.5-9B-Q4_K_M | Default (MTP) + pinned `v_sink0` | `8.118e-4` (vs Q8_1 @ 2.5k, was `3.659e-2`), `4.580e-4` (vs F32 @ short, was `5.843e-2`) | **8/8** (vs Q8_1), **5/5** (vs F32), 0 confident flips | **PASS** after 3-layer `v_sink0` fix (`pos=0` KL vs F32: `2.887e-1 → 2.436e-6`) |
| Qwen4-35B-A3B (`Qwen38FlashNext`) | Default (`head_dim == 256` unless `GRIM_QSA_KV_F32=1`) | NOT MEASURED (this session) | NOT MEASURED | `GRIM_KV_K8V4` defaults `false` for generic paged KV |
| Inkling-2-Mini | Eager default; graph capture opt-in (`GRIM_INKLING2_K8V4_CAPTURE=1`) | NOT MEASURED (this session) | Match F32 on 5-tok prompt (`...? Paris, France. It`) | Dec-20 release binary did NOT fault at 5-tok (TTFT 157.01 ms, decode 76.78 ms/tok, KV 56 MB/card vs F32 168.79 ms / 77.86 ms/tok / 256 MB/card) or 2051-tok (`kv_cap=4107`, TTFT 31.08 s, decode 140.04 ms/tok, `decode-graph: active`). Keep opt-in until branch-built binary + KL gate run. |

## P1a. Prefill Chunk Sweep (Shared Ladder `prefill_chunk_cap.rs`)

Single VRAM → chunk ladder: floor `512`, `gfx12` ceiling `32768`, headroom `512 MiB`.

| GPU Class | Free VRAM Bucket | Cap (tokens) | TTFT Sweep (Qwen4, 1704 tok) | Status |
|---|---|---|---|---|
| gfx1201 (16 GB) | >= 2560 MiB | 32768 (CLI caps at 4096 pre-KV) | `4096`: **5580.31 ms** (-21.2% vs 512, decode 75.84 ms/tok) | Live measured (`task-510`) |
| gfx1200 (16 GB) | 1200–2559 MiB | 2048 | `2048`: **5772.22 ms** (-18.5% vs 512, decode 78.94 ms/tok) | Live measured (`task-510`) |
| gfx12xx low | 640–1199 MiB | 1024 | `1024`: **6232.89 ms** (-12.0% vs 512, decode 77.80 ms/tok) | Live measured (`task-510`) |
| any critical | < 640 MiB | 512 (floor) | `512`: **7078.85 ms** (baseline, decode 83.92 ms/tok) | Live measured (`task-510`) |
