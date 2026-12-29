# Debug & Tuning Environment Variables

Full reference for every `GRIM_*` environment variable actually read
somewhere under `crates/` (192 variables as of 2026-12-27; includes the Qwen4
device-first defaults and kill switches).
`docs/configuration.md` covers the 27 core runtime knobs plus
`grim.toml` precedence; this document is the complete debug/tuning
surface: name, polarity (which values turn it on/off), default, and
owning crate(s).

Provenance: `env_vars.json` (read-site inventory grouped by crate),
`env_sites.txt` (exact `std::env::var` call sites), `env_contexts.txt`
(default/polarity source contexts). Polarity strings below quote the
match arms at those call sites.

How to read the tables:

- **Polarity** describes the exact check in source, e.g. `== "1"`
  (only the literal `1` enables), `!= "0"` (anything except `0`
  enables, so the flag is on by default), `set` (mere presence
  enables, even empty), `1/true/on` (case-insensitive true spellings).
- **Default** is the behavior when the variable is unset or
  unparseable (unparseable almost always falls back to the default).
- **Owner(s)** lists every crate with a read site; the variable is
  grouped under the first (primary) owner.

The no-dead-docs test `crates/grim-cli/tests/debug_vars_docs.rs`
fails if any variable documented here stops being read in `crates/`.

## grim-backend-rocm

Build-time discovery (`ROCM_PATH`, `HIP_PATH`) is honored by BOTH `grim-backend-rocm/build.rs` and the `grim-hip-sys` bindings build script (static arm); the `dynamic` feature of `grim-hip-sys` instead searches `ROCM_PATH`/`HIP_PATH` at runtime. `GRIM_TEST_GPU` selects the device ordinal for `grim-hip-sys`'s GPU-gated e2e test.

| Variable | Polarity | Default | Owner(s) |
|---|---|---|---|
| `GRIM_ALLOC_NO_POOL` | `set` disables the caching pool (every free is a synchronized real release) | pool enabled | grim-backend-rocm |
| `GRIM_ALLOC_POOL_CAP_BYTES` | bytes integer | `total_VRAM / 6` | grim-backend-rocm |
| `GRIM_ALLOC_TRACE` | `set` enables `[ctx-trace]` / `[jit-trace]` / `[launch-done]` / `[alloc-trace]` lines | off | grim-backend-rocm |
| `GRIM_AQL_SUBMIT` | set and not `0` / `false` / `off` enables native KFD/AQL submission (latched once per process); any failure is counted, logged once and the caller falls back to HIP explicitly | off (HIP path) | grim-backend-rocm |
| `GRIM_ATTENTION_AUTOTUNE` | `1` / `true` enables flash-decode tile autotuning | off | grim-backend-rocm |
| `GRIM_AUTOTUNE_CACHE_DIR` | path; tuner JSON persisted per arch | unset (memory only) | grim-backend-rocm |
| `GRIM_CAPTURE_GRAPH` | backend device flag: `1` / `true` enables; engine scheduler: on unless `0` / `false` / `off` | backend off; scheduler on | grim-backend-rocm, grim-engine |
| `GRIM_COPY_LEDGER` | `0` / `false` / `off` disables the host copy/sync ledger (latched once per process) | on | grim-backend-rocm |
| `GRIM_DISABLE_CALIBRATION` | `set` skips the capability micro-benchmark | calibration on | grim-backend-rocm |
| `GRIM_DOT_GEMV` | on unless `0` / `false` / `off` | on | grim-backend-rocm, grim-models |
| `GRIM_DOT_GEMV_LEGACY` | `1` / `true` / `on` enables the legacy path | off | grim-backend-rocm |
| `GRIM_IQ_MMQ_PREFILL` | opt-out since 2026-12-23: unset = AUTO (the measured static m-windows in `mmq_auto_preferred` decide per format/shape); `0` / `false` / `off` = kill switch (dequant+WMMA route; also drops the MMQ source from the JIT TU); `1` = legacy spelling, the shape table still decides. IQ4_NL is statically rejected by the auto table | AUTO | grim-backend-rocm |
| `GRIM_Q4K_FUSED_GATEUP` | any value except `0` / `false` / `off` opts the PREFILL (rows > 1) fused Q4_K gate/up arm in (`launch_fused_gate_up_q4k_rows`); decode rows == 1 is always fused and unaffected. No A/B record yet | off | grim-models (qwen35), grim-backend-rocm |
| `GRIM_F16_KV` | any value except `0` / `false` / `off` enables f16 KV arenas (global alloc hint, default off); Qwen35 dense arenas default to f16 unless explicitly `0`/`false`/`off` (validated eager+graph); launchers derive f16-ness from arena storage, never env | off (Qwen35: on) | grim-backend-rocm, grim-models |
| `GRIM_KV_ARENA` | `f32` / `f16` / `int8` / `int4` / `int2v4` — dense ROCm KV-arena representation (int8/int4 = u8 codes + f32 per-(row,kv_head) scales; **eager path only** — decode-graph capture refuses quantized arenas and falls back to eager); wins over `GRIM_F16_KV`; launchers read the arena dtype, not this var. `int2v4` (asymmetric 2-bit K / 4-bit V) is implemented: 2-bit keys pack four codes per byte (3 used levels, so it is deliberately coarse), values stay 4-bit, and each side carries its own per-(row,kv_head) f32 scale. Requires `head_dim % 4 == 0`; eager path only (the decode graph refuses quantized arenas). `int8v4` is accepted as the strata alias of the first-class `k8v4` packed arena (`q8v4` is the other spelling; q8_0 keys + q4_1 values), a packed layout rather than the dense representation this row describes. | per-model (`GRIM_F16_KV`, Qwen35: f16) | grim-backend-rocm, grim-models |
| `GRIM_KV_ARENA_ROWS` | integer token-row capacity for the KV-eviction ring. Set => the arena stops growing at that many rows: the first `GRIM_KV_SINKS` tokens are pinned as attention sinks and the newest `rows - sinks` live in a ring that overwrites in place, so the KV footprint is decoupled from `GRIM_CONTEXT`. Accepts a comma-separated **per-layer** list (`8192,4096,2048`); layers past the list reuse the last entry, and a `0` entry leaves that layer uncapped. A non-uniform list is not graph-safe (the graph captures one ring) and falls back to eager. Unset / `0` = no eviction (grow with context, the default) | unset (no eviction) | grim-models (qwen35), grim-backend-rocm |
| `GRIM_KV_SINKS` | integer token rows pinned as attention sinks under `GRIM_KV_ARENA_ROWS`; clamped to `rows - 1` so sinks can never consume the whole ring. Setting it alone does NOT enable eviction | `4` | grim-models (qwen35) |
| `GRIM_KV_EVICT_MODE` | `curdkv` / `cur_dkv` / `leverage` selects value-guided (leverage-score) survivor selection under `GRIM_KV_ARENA_ROWS`: at the eviction boundary the layer's dense K/V arenas are compacted to the survivor set (pinned sinks + the newest `GRIM_KV_RESIDUAL` tokens + the highest-leverage rows), gathered to the front, and `current_pos` is reset to the retained count. Anything else (or unset) keeps the positional ring. F32/F16 arenas only, and not graph-safe (falls back to eager) | unset (positional) | grim-models (qwen35) |
| `GRIM_KV_RESIDUAL` | newest token rows the `curdkv` pass never evicts; defaults to `cap/8` (at least 1), clamped below the cap. The residual window is what keeps the newest row — the context the current query was just computed against — in the arena | `cap/8` | grim-models (qwen35) |
| `GRIM_F32_GEMV` | on unless `0` / `false` / `off` | on | grim-backend-rocm |
| `GRIM_FLASH_DECODE_MIN_KV` | integer KV length threshold | `256` (RDNA3/4) / `512` (other) | grim-backend-rocm |
| `GRIM_FP16_ACT` | `== "1"` enables on-device FP32-to-FP16 pre-quantize path | off | grim-backend-rocm |
| `GRIM_FP16_VERIFY` | `== "1"` enables quantize/dequantize round-trip verify | off | grim-backend-rocm |
| `GRIM_GHOST_RAVEN` | default-on runtime gate for the GhostRaven W4 BF16-dot arm; `0` / `false` / `off` disables it in favor of the earlier path | on | grim-backend-rocm |
| `GRIM_GLA_FUSED` | any value except `0` / `false` enables the fused state-update/output path | on | grim-backend-rocm |
| `GRIM_GLA_STATE_FP8` | any value except `0` / `false` enables FP8 GLA state | off | grim-backend-rocm |
| `GRIM_GPUS` | comma-separated ordinals, one per TP rank | all visible | grim-backend-rocm, grim-cli, grim-core, grim-engine |
| `GRIM_GPU_TARGET` | arch string (`gfx1030`, `gfx1100`, `gfx1200`, `gfx90a`, `gfx942`, ...) | `gfx900` | grim-backend-rocm |
| `GRIM_GPU_TEST` | `== "1"` enables GPU test bodies (aliases `GRIM_RUN_GPU_TESTS`, `GRIM_RUN_GPU_TEST`) | off | grim-backend-rocm, grim-engine, grim-nn |
| `GRIM_GRAPH_MAX_RETRIES` | integer | `3` | grim-backend-rocm |
| `GRIM_GRAPH_RETRY_INTERVAL` | integer eager steps between recapture attempts | `32` | grim-backend-rocm |
| `GRIM_HIP_TRACE` | `set` enables `[hipMemcpy-trace]` / `[hipDeviceSync-trace]` backtraces | off | grim-backend-rocm |
| `GRIM_HSACO_CACHE_DIR` | path to JIT HSACO disk cache | temp `grim_hsaco_cache` | grim-backend-rocm, grim-cli |
| `GRIM_JIT_CACHE_DIR` | path to compiled HSA code-object cache | `~/.cache/grim/rocm_code_objects` | grim-backend-rocm |
| `GRIM_KV_QUANT_FORMAT` | `q4khalf` / `q4k` / `q8_0` / `legacy` (also `1` / `2` / `3`) | derived from `quant_bits` | grim-backend-rocm |
| `GRIM_MOE_EXPERT_RUN` | `1` / `true` / `on` enables GhostRaven row-shared expert-run MoE kernels for MTP verify (`rows` 2..=4; K-quant fmt 0..=6, one weight panel per up-to-2-member run chunk); unsupported formats fail loudly | off | grim-backend-rocm |
| `GRIM_QWEN4_PARALLEL_CONF` | default-on parallel two-stage online-softmax `(argmax_id, top1_prob)` for Qwen4 MTP draft confidence (Inkling-2-Mini pattern, 256x256 stage1 + 1x256 stage2, persistent buffers, one 8-byte D2H); `0` / `false` / `off` restores the legacy single-CTA `grim_ghost_raven_argmax_top1_conf_f32` | on | grim-backend-rocm |
| `GRIM_SPEC_ACCEPT_PARALLEL` | default-on parallel GhostRaven repeat-penalized greedy accept for verify windows (`k <= 8` rows, 64 CTAs per row, persistent bitmap/partial scratch); `0` / `false` / `off` restores the legacy `k x 32` `grim_spec_greedy_accept_penalized` | on | grim-backend-rocm |
| `GRIM_QWEN4_BLOCK_GRAPH_EARLY` | `1` / `true` / `on` counts MTP `seq_len=2..=8` forwards toward `decode_steps_seen` so Qwen4 block-graph capture starts at step 0 instead of waiting for a plain `seq_len=1` step; lossless but paired M=3 gain −1.8% is inside 3×MAD, so default off | off | grim-models-transformer |
| `GRIM_SPEC_WIDTH_SHORT_CAP` | verify-width cap for short contexts (`context_len <= 64`), integer `1..=8` or `unclamped` (`=max_k`); default `3` (was `1`), set `1` to restore the short-context no-speculation gate | 3 | grim-speculative |
| `GRIM_QWEN4_M3_BLOCK_GRAPH` | `1` / `true` / `on` attempts block-graph capture for M=3 verify windows; measured lossless but slower (98.4 vs 75.8 ms/step), default off | off | grim-models-transformer |
| `GRIM_MXFP4_FUSED_GEMM` | `1` / `true` forces on; `0` / `false` / `off` / `no` forces off | arch-confirmed (RDNA4 gfx12x, UDNA gfx13x, CDNA4 gfx95x) | grim-backend-rocm |
| `GRIM_Q4K_REPRO` | `set` (`=1`) enables Q4K repro diag tests | off | grim-backend-rocm |
| `GRIM_QSA_DEVICE_GATHER` | default-on device-side QSA gather-attend; `0` / `false` / `off` / `no` (trimmed, case-insensitive) forces the host QSA indexer/masked-softmax path and propagates to the full host fallback | on | grim-models-transformer, grim-core |
| `GRIM_QSA_DEVICE_POOL` | default-on T8 device QSA indexer pool (keeps raw indexer keys on device); `0` / `false` / `off` / `no` disables it (still refused under capture and on host fallback/bounds-check/wide prefill chunks) | on | grim-models-transformer |
| `GRIM_QSA_DEVICE_SELECT` | default-on device-side QSA top-k selection; `0` / `false` / `off` / `no` forces host-side selection (and restores the old `indexer_top_k` graph-capture limit) | on | grim-backend-rocm, grim-models-transformer |
| `GRIM_Q4K_TILED` | `1` / `true` / `on` enables the tiled Q4K path | off | grim-backend-rocm |
| `GRIM_RCCL_TOPOLOGY` | `symmetric` / `asymmetric` (test assertion selector) | unset (no assertion) | grim-backend-rocm |
| `GRIM_ROCM_MANAGED_ALLOCATIONS` | `1` / `true` / `always` forces managed memory; `auto` uses VRAM checks | unset (off) | grim-backend-rocm |
| `GRIM_ROCM_ORDINAL_OVERRIDE` | ordinal integer (probe + enumerate) | unset (HIP enumerate) | grim-backend-rocm |
| `GRIM_ROCM_VRAM_BUDGET_BYTES` | bytes integer | 90% of total VRAM | grim-backend-rocm, grim-nn |
| `GRIM_ROUTE_COUNTERS` | `0` / `false` / `off` disables the per-entry kernel route counter (latched once per process) | on | grim-backend-rocm |
| `GRIM_ROWS4_MIN_N` | integer N gate for the 4-col-per-thread Q8_0 path; `0` disables | `0` (disabled) | grim-backend-rocm |
| `GRIM_RUN_GPU_TEST` | `== "1"` enables GPU test bodies | off | grim-backend-rocm, grim-nn |
| `GRIM_RUN_GPU_TESTS` | `== "1"` (or merely set, in older tests) enables GPU test bodies | off | grim-backend-rocm, grim-backend-tests, grim-backend-vulkan |
| `GRIM_TP_RANK` | integer rank | `0` | grim-backend-rocm, grim-cli, grim-nn |
| `GRIM_TP_SIZE` | integer world size; `> 1` enables tensor-parallel | `0` (off) | grim-backend-rocm, grim-cli, grim-core, grim-engine, grim-nn |
| `GRIM_TRIANGLE_ATTENTION` | `1` / `true` / `on` enables triangle attention (per-position sink+window mask in prefill attention kernels) | off | grim-backend-rocm, grim-models |
| `GRIM_TRIANGLE_SINK` | integer sink positions kept by the triangle mask | `4` | grim-backend-rocm |
| `GRIM_TRIANGLE_WINDOW` | integer recent-window width kept by the triangle mask | `256` | grim-backend-rocm |
| `GRIM_TRACE_FUSED_QKV` | `set` enables fused-QKV trace lines | off | grim-backend-rocm |
| `GRIM_WAVEFRONT_SIZE` | `32` / `64` | arch-detected | grim-backend-rocm |
| `GRIM_WMM_MAX_M` | integer | `16384` | grim-backend-rocm |

## grim-engine

| Variable | Polarity | Default | Owner(s) |
|---|---|---|---|
| `GRIM_AVAILABLE_VRAM` | bytes integer override for speculative registration | unset (device probe) | grim-engine |
| `GRIM_GRAVE` | `1` / `true` / `TRUE` selects GDL attention mode | off (softmax) | grim-engine |
| `GRIM_GRAVE_SIDECAR` | path to GRAVE gate-triple sidecar (fail-closed: set-but-unreadable is an error) | unset | grim-engine |
| `GRIM_HOST_ALLOWANCE_GB` | integer GB | `8` | grim-engine |
| `GRIM_KV_KEEP_TAIL_BLOCKS` | integer blocks kept hot on watermark demotion | `2` | grim-engine |
| `GRIM_KV_QUANT` | **spill/demote** compressor profile: `int8` / `int4` / `off`, or a KV-OMNI modality profile (`text-shallow`\|`k8v4`, `text-deep`\|`k4v2`, `audio`\|`k2v2`, `visual`\|`k8v16`). Chooses how a paged KV block is packed before it leaves VRAM; it does **not** choose the decode arena (that is `GRIM_KV_ARENA`) | unset (off) | grim-engine |
| `GRIM_KV_SPILL` | `1` / `true` / `on` attaches the shared spill manager | off | grim-engine |
| `GRIM_KV_SPILL_DIR` | scratch path for spilled KV blocks | temp `grim_kv_spill_<pid>` | grim-engine |
| `GRIM_KV_WATERMARK_BLOCKS` | integer blocks; demotion only beyond the watermark | unset (no watermark demotion) | grim-engine |
| `GRIM_LFM2_ATTENTION_MODE` | `gdl` / `grave` selects GDL mode | softmax | grim-engine |
| `GRIM_LFM2_ATTENTION_MODE_LAYERS` | per-layer mode list | unset (uniform mode) | grim-engine |
| `GRIM_LFM2_MXFP4_QKV` | on unless `0` / `false` / `off` | on | grim-engine |
| `GRIM_MAX_LOADED_MODELS` | integer idle-model eviction cap (read once at engine construction) | `4` | grim-engine |
| `GRIM_MEMORY_RESERVE_GB` | integer GB | `2` | grim-engine |
| `GRIM_MTP_VERIFY_GRAPH` | `GraphEnv::mtp_verify` is opt-out (`0` / `false` / `off` / `no` disables the generic M2 verify graph); for Qwen4's fixed-shape `M=2`/`M=3` MTP verify graph with device rollback it is opt-in (`1` / `true` / `on`, trimmed, case-insensitive) and fails closed when host QSA is active | off for Qwen4 fixed-shape verify graph (generic M2: on) | grim-core, grim-models-transformer, grim-speculative |
| `GRIM_RADIX` | on unless `0` / `false` / `off` | on | grim-engine, grim-server |
| `GRIM_SCYTHE_INFERENCE` | `1` / `true` / `on` enables multi-GPU capability profiling | off | grim-engine |
| `GRIM_SCYTHE_RING_RESIDENT` | `== "1"` enables the resident-ring experiment (test) | off | grim-engine |
| `GRIM_SCYTHE_SPREAD` | on unless `== "0"` | on | grim-engine |
| `GRIM_SESSION_GRAPH_SLOTS` | integer `>= 1` | `2` | grim-engine |
| `GRIM_SESSION_PIN_SECS` | integer seconds of session block pinning | `300` | grim-engine |
| `GRIM_SNAPSHOT_CHUNK_CADENCE` | integer prefill chunks between recurrent-state snapshots, at least 1 (read once at engine construction) | `4` | grim-engine |
| `GRIM_SPEC_ACCEPT_LEGACY` | `1` / `true` / `on` keeps the legacy two-read accept path (`al` + `at` D2H) instead of the packed one-D2H accept ABI; kept for GPU A/B only | off (packed ABI) | grim-engine |
| `GRIM_STEP_TRACE` | `set` enables per-step timing | off | grim-engine |
| `GRIM_TEST_FREE_DEVICE_BYTES` | bytes integer mock for free-device-memory probes | unset (real probe) | grim-engine |
| `GRIM_WEIGHT_STREAMING` | `set` marks weight streaming active | off | grim-engine |

Read-once note (WS3): `GRIM_WEIGHT_STREAMING`, `GRIM_AVAILABLE_VRAM`,
`GRIM_MAX_LOADED_MODELS`, `GRIM_SCYTHE_SPREAD`,
`GRIM_SNAPSHOT_CHUNK_CADENCE`, `GRIM_KV_WATERMARK_BLOCKS`,
`GRIM_KV_KEEP_TAIL_BLOCKS` and `GRIM_STEP_TRACE` are resolved exactly once
into `EngineSettings` when `EngineConfig` is constructed
(`grim-engine/src/lib.rs`); hot paths consume the resolved values and never
re-read the process environment.

## grim-cli

| Variable | Polarity | Default | Owner(s) |
|---|---|---|---|
| `GRIM_BACKEND` | backend string (`rocm`, `cuda`, `vulkan`, `metal`, `cpu`, `auto`); `GRIM_FORCE_DEVICE` is a legacy alias | `auto` | grim-cli, grim-core, grim-engine, grim-server |
| `GRIM_CPU_SAMPLER` | CLI: `set` forces the CPU sampler; server: `1` / `true` forces it | off (GPU sampler eligible) | grim-cli, grim-server |
| `GRIM_CTX_TOKENS` | integer prompt-pad target for the long-context harness | unset | grim-cli |
| `GRIM_DEBUG_LOGITS_PATH` | path; final-step logits dumped as raw f32 bytes | unset | grim-cli |
| `GRIM_DUMP_TOP2` | path; per-step emitted tokens + top1/top2 logits (`sN:tok,top1,top2;...`) for E1 near-tie forensics | unset | grim-cli |
| `GRIM_DEFAULT_MODEL` | model name string | `default` | grim-cli |
| `GRIM_DOCTOR_METRICS_URL` | URL for the `/metrics` GPU-verdict probe | `http://127.0.0.1:11434/metrics` | grim-cli |
| `GRIM_EVAL_MAX_WINDOWS` | integer deterministic prefix cap (recorded in metrics JSON) | unset (uncapped) | grim-cli |
| `GRIM_FORCE_DEVICE` | legacy alias of `GRIM_BACKEND` (`rocm:0`, ...) | unset | grim-cli, grim-engine |
| `GRIM_GRAVE_GATES` | per-layer `d,e,w` triples separated by `;` | unset (block defaults) | grim-cli, grim-models |
| `GRIM_GRAVE_TC_INIT` | `1` / `true` seeds distill gates from depth-scaled TC gates | off | grim-cli |
| `GRIM_KV_CACHE_LEN` | integer KV positions | `4096` | grim-cli, grim-models |
| `GRIM_LAUNCH_REPORT` | path; writes one JSON launch report for this run (overwrites) | unset (off) | grim-cli |
| `GRIM_LAUNCH_REPORT_JSONL` | path; appends one JSON line per run - the 5-repeat input to `scripts/gate.py` | unset (off) | grim-cli |
| `GRIM_MOUSE` | `== "1"` enables TUI mouse capture (disables terminal text selection) | off | grim-cli |
| `GRIM_PHASE_TRACE` | `set` enables the `[phase-trace]` breakdown and adds the `phases` field (tokenize/queue/prefill/first sample/decode) to the launch report | off | grim-cli |
| `GRIM_REPORT_ARM` | arm label written into the launch report (`baseline`, `final`, `plain`, ...) | `plain` / `mtp-<mode>` | grim-cli |
| `GRIM_SCORE_CHUNK_LEN` | integer `64..=32768` | `1024` | grim-cli |
| `GRIM_SCORE_FILE` | path to text scored for aggregate perplexity | unset | grim-cli |
| `GRIM_TUI_LOG` | path for the stderr-redirected TUI log | `/tmp/grim-tui.log` | grim-cli |

## grim-core

| Variable | Polarity | Default | Owner(s) |
|---|---|---|---|
| `GRIM_CONFIG` | explicit `grim.toml` path | unset (`./grim.toml` search) | grim-core |
| `GRIM_CONFIG_DIR` | config directory override | `~/.grim` or `/etc/grim` | grim-core |
| `GRIM_CONTEXT` | integer context tokens | model default | grim-core |
| `GRIM_FALLBACK_LOG` | `1` / `json` / `true` emits one machine-readable JSON line per fallback to stderr | off | grim-core |
| `GRIM_FASTPATH_LOG` | on unless `== "0"`; emits one `[fastpath]` summary line per request at completion | on | grim-engine |
| `GRIM_STRICT_FASTPATH` | `1` / `true` / `on` returns an error when any fast path reports `OFF(reason)` | off | grim-core, grim-engine |
| `GRIM_HOST` | bind IP | `127.0.0.1` | grim-cli, grim-core |
| `GRIM_INSECURE_TLS` | `1` / `true`; debug builds only (release always verifies) | off | grim-core |
| `GRIM_KERNEL_TIMEOUT` | integer seconds | `300` | grim-core |
| `GRIM_LOG_DIR` | log directory | `/var/log/grim` | grim-core |
| `GRIM_MEM_BUDGET_MIB` | integer MiB GPU budget | unlimited | grim-core |
| `GRIM_MODELS_DIR` | model storage path | `~/.grim/models` (see `grim_models_dir`) | grim-core, grim-garage |
| `GRIM_PARALLEL` | `yes` / `true` / `1` enables; `no` / `false` / `0` disables | model-dependent | grim-core |
| `GRIM_PLUGINS_DIR` | plugin directory | `~/.grim/plugins` or `/var/lib/grim/plugins` | grim-core, grim-engine |
| `GRIM_PORT` | integer port | `11434` | grim-cli, grim-core |

## grim-server

| Variable | Polarity | Default | Owner(s) |
|---|---|---|---|
| `GRIM_ALLOW_PUBLIC_METRICS` | `1` / `true` / `yes` exposes `/metrics` on public interfaces | off (loopback only) | grim-server |
| `GRIM_API_KEY` | single API key string | unset | grim-server |
| `GRIM_API_KEYS` | comma-separated API key list | unset | grim-server |
| `GRIM_COMPRESS_PROMPT` | `== "1"` enables extractive prompt compression | off | grim-server |
| `GRIM_CONFIG_PATH` | config-file path for model defaults and TLS | `grim.toml` search | grim-server |
| `GRIM_DEBUG_PROMPT` | `== "1"` logs prompt tokens and text to stderr | off | grim-server |
| `GRIM_MAX_QUEUE` | integer max active requests before HTTP 429 admission shed | `64` | grim-server |
| `GRIM_REQUEST_TIMEOUT_SECS` | integer seconds before HTTP 504 deadline abort | `300` | grim-server |
| `GRIM_SAMPLE_SEED` | integer base seed | `0x9E3779B97F4A7C15` | grim-server |
| `GRIM_SAMPLE_TEMPERATURE` | float | `0.7` | grim-server |
| `GRIM_SAMPLE_TOP_K` | integer | `0` | grim-server |
| `GRIM_SAMPLE_TOP_P` | float | `1.0` | grim-server |
| `GRIM_SPEC` | `off` / `0` / `false` / `disable` / `disabled` disables speculative decoding | on | grim-server |
| `GRIM_TOKEN_PACING_MS` | integer milliseconds of fixed per-token sleep | `0` | grim-server |

## grim-models

| Variable | Polarity | Default | Owner(s) |
|---|---|---|---|
| `GRIM_DBRX_REAL_ROUTING` | `== "1"` enables real softmax top-k routing (ROCm only) | off (fixed ensemble) | grim-models |
| `GRIM_DECODE_GRAPH` | on unless `0` / `false` / `off` (`no` too, via `GraphEnv`); folded into `GraphPolicy` (`grim_core::graph_policy`) - warns once, kept one phase | on | grim-models |
| `GRIM_DECODE_GRAPH_M2` | on unless `0` / `false` / `off` / `no`; multi-row verify graph; folded into `GraphPolicy` - warns once, kept one phase | on | grim-core, grim-models, grim-speculative |
| `GRIM_DELTANET_GDL` | `1` / `true` / `on` opts the DeltaNet base into GDL | off | grim-models |
| `GRIM_FLASH_DECODE_GRAPH` | `1` / `true` enables the inner GDN fast-decode arm (a sub-arm of block capture, no policy bit of its own); folded into `GraphEnv` - warns once, kept one phase | off | grim-models |
| `GRIM_FLASH_MTP` | default-on kill switch for the Qwen4 MTP draft provider (`qwen4_mtp::flash_mtp_gate`): `0` / `false` / `off` (trimmed, case-insensitive) disables it. Depth is decided at load (`GRIM_MTP_DEPTH` / `GRIM_MTP_DRAFT_ITERS`, else 2, clamped to `MTP_MAX_DRAFT_DEPTH = 4`). Note: the older `native_mtp::flash_mtp_enabled()` head-load probe keeps its historical `1` / `true` (or `GRIM_MTP=1` / `true` / `on`) polarity | on | grim-models-transformer, grim-engine |
| `GRIM_FUSED_FFN` | on unless `== "0"` (ROCm Q8_0 gate/up fusion) | on | grim-models |
| `GRIM_FUSED_QKV` | on unless `== "0"` | on | grim-models |
| `GRIM_INKLING2_CAPTURE_PLACEMENT` | `GraphPolicy::placement`; default-on since 2026-12-23 (owner decision after the two-card parity audit), `0` / `false` / `off` / `no` opts out | on | grim-models, grim-core |
| `GRIM_INKLING2_EXPERT_PTRS` | `1` / `true` / `on` opts the Radiance/Strata-style pointer-table indirection (hot-plug expert banks) in | off | grim-models-transformer |
| `GRIM_INKLING2_FUSED_RMSNORM_Q81` | on unless `== "0"` (fused RMSNorm+Q8_1 prequantize in the Inkling2 loop, source of the Qwen4 `GRIM_QWEN4_FUSED_NORM` transfer) | on | grim-models-transformer |
| `GRIM_LFM2_F32_HEAD` | `== "1"` forces the f32 head table | off (packed Q8_0 path) | grim-models |
| `GRIM_MOE_CARD_FLOOR_BYTES` | bytes integer; minimum free bytes kept on a card when the usage-weighted tier plan checks each tier against its device | `536870912` (512 MiB) | grim-models |
| `GRIM_MOE_CACHE_CAP` | integer max resident experts for heat-ranked promotion in offloaded MoE banks; clamped `4..=256` | `8` | grim-nn, grim-models-transformer |
| `GRIM_MOE_CHARON` | on unless `== "0"` (per-expert loop reference when off) | on | grim-models |
| `GRIM_MOE_HEAT_PROFILE` | path to a `HeatProfile` v1 JSON artifact; consumed only with `GRIM_MOE_TIER_PLAN=1`; missing, invalid or dimension-mismatched profiles keep the slot-count placement | unset | grim-models |
| `GRIM_MOE_TIER_PLAN` | `== "1"` enables the usage-weighted, size-aware expert tier plan from `GRIM_MOE_HEAT_PROFILE` (ignored under capture placement) | off | grim-models |
| `GRIM_EXFOLD_CALIBRATE` | `1` / `true` / `on` runs load-time ExFold projector calibration | off | grim-models |
| `GRIM_PREFILL_DEPTH` | integer; during prefill only the first N layers write the shared KV cache (decode always writes all) | unset (all) | grim-models |
| `GRIM_PREFILL_LAYERS` | integer; during prefill only the first N layers run (POP) | unset (all) | grim-models |
| `GRIM_MTP_DEPTH` | integer draft depth, clamped `1..=4` (`MTP_MAX_DRAFT_DEPTH`); `GRIM_MTP_DRAFT_ITERS` is the fallback alias. Read at Qwen4 MTP load, not on the hot path | `2` (with `GRIM_FLASH_MTP` on) | grim-models-transformer, grim-models, grim-cli |
| `GRIM_MTP_MIN_CONF` | float confidence cutoff for Qwen4 MTP: the first draft row is always emitted, subsequent rows require `>= GRIM_MTP_MIN_CONF` | `0.65` | grim-models-transformer, grim-models |
| `GRIM_MTP_VOCAB_TIERS` | `1` / `true` / `on` enables adaptive draft-vocab tiering (explicit `GRIM_MTP_DRAFT_VOCAB` always wins) | off | grim-speculative, grim-models |
| `GRIM_WIDE_SUFFIX_VERIFY` | `1` / `true` / `on` enables bucketed wide suffix verify with AIMD length control | off | grim-speculative |
| `GRIM_MXFP4_PARITY_DEBUG` | `set` enables the plain-F32 harness-isolation leg | off | grim-models |
| `GRIM_QSA_BOUNDS_CHECK` | `set` enables host-mirror QSA bounds assertions; disables the T8 device indexer pool and makes the Qwen4 MTP verify graph fail closed (no silent host fallback) | off | grim-models-transformer |
| `GRIM_QSA_HOST_FALLBACK` | `1` / `true` / `on` forces the host QSA indexer/selection path (disables the device pool and makes the Qwen4 MTP verify graph fail closed) | off (device-first) | grim-models-transformer |
| `GRIM_QSA_KV_F32` | `1` / `true` / `on` forces the dense f32 KV arena at head_dim 256 (debug override) | off | grim-models |
| `GRIM_QSA_STAGE_TIMES` | `set` emits per-sub-stage QSA host timings (including the configured host-fallback line) | off | grim-models-transformer |
| `GRIM_QWEN38_QSA` | on unless `0` / `false` / `off` / `no`; enables sparse QSA attention | on | grim-models-transformer |
| `GRIM_QWEN4_DECODE_GRAPH` | on unless `0` / `false` / `off` / `no`; Qwen4 per-layer block graph; folded into `GraphPolicy` - warns once, kept one phase | on | grim-models |
| `GRIM_QWEN4_FUSED_NORM` | `1` / `true` / `on` opts the single-launch `grim_ghost_raven_rmsnorm_q8_1` dual-output kernel at Qwen4 block norms for `rows <= 8`; default `0` preserves bitwise parity of F32 consumers | off | grim-models-transformer, grim-backend-rocm |
| `GRIM_QWEN4_GHOST_RAVEN` | default-on Qwen4 GhostRaven `{IQ4_NL, Q3_K}` grouped MoE arm; `0` / `false` / `off` (also uppercase `FALSE` / `OFF`) falls back to the dot4 mirror arm of `launch_dot4_moe_grouped_batched` | on | grim-models-transformer, grim-backend-rocm |
| `GRIM_QWEN4_HEAT` | default-on decaying route-heat recording and online hot-expert promotion for offloaded MoE banks; `0` / `false` / `off` / `no` (trimmed, case-insensitive) disables both | on | grim-nn, grim-models-transformer |
| `GRIM_QWEN4_HEAT_PROMOTE_EVERY` | integer route interval between hot-expert promotion checks (clamped `>= 1`), bounded by `GRIM_MOE_CACHE_CAP` | `32` | grim-nn |
| `GRIM_QWEN4_PAIR` | `== "1"` enables the GhostCrow fused `gate+up` grouped MoE GEMV arm (`M <= 8`) | off | grim-models-transformer, grim-backend-rocm |
| `GRIM_QWEN4_ROUTER_PER_ROW` | on unless `0` / `false` / `off` / `no`; default keeps the legacy per-row router A/B control, opt-out enables the batched 4-wave FP32 GEMV on verify windows (`2..=8`) | on (legacy router) | grim-models-transformer |
| `GRIM_RMSNORM_ROPE` | on unless `== "0"` | on | grim-models |
| `GRIM_ROPE_DEV_BASE` | on unless `== "0"` (device-side RoPE base table) | on | grim-models |

## grim-memory

| Variable | Polarity | Default | Owner(s) |
|---|---|---|---|
| `GRIM_MOE_LAYER_QUOTA` | `== "1"` enables the per-layer quota + adaptive LRU/LFU + ForesightSwap expert cache (alias of `GRIM_STRATA_MOE_QUOTA`; either spelling enables) | off | grim-memory |
| `GRIM_MOE_PIN_TOP` | integer F > 0: pin each layer's top F experts on the primary card (raises the tier plan's hard per-layer floor to F); unset, empty, `0` or non-numeric leaves it off | off | grim-memory |
| `GRIM_STRATA_MOE_QUOTA` | `== "1"` enables the per-layer quota + adaptive LRU/LFU + ForesightSwap expert cache (strata spelling; alias `GRIM_MOE_LAYER_QUOTA`) | off | grim-memory |

## grim-kvquant

| Variable | Polarity | Default | Owner(s) |
|---|---|---|---|
| `GRIM_KV_K8V4` | `1` / `true` (case-insensitive `true`) enables the asymmetric K8/V4 path; alias of `GRIM_STRATA_K8V4` | off | grim-kvquant |
| `GRIM_STRATA_K8V4` | `1` / `true` enables the asymmetric K8/V4 path (strata spelling; alias `GRIM_KV_K8V4`) | off | grim-kvquant |

## grim-nn

| Variable | Polarity | Default | Owner(s) |
|---|---|---|---|
| `GRIM_EP_RANK` | integer expert-parallel rank | `0` | grim-nn |
| `GRIM_EP_SIZE` | integer world size; `> 1` enables expert-parallel | `1` (off) | grim-nn |
| `GRIM_PLE_CACHE_MB` | integer MiB of DRAM row cache for the offloaded PLE table, clamped `1..=512` and further capped by the host RAM budget | `64` | grim-nn |
| `GRIM_ROCM_MANAGED_WEIGHTS` | `1` / `true` / `always` forces managed weights; `auto` uses VRAM checks | unset (device memory) | grim-nn |

## grim-garage

| Variable | Polarity | Default | Owner(s) |
|---|---|---|---|
| `GRIM_DATASETS_DIR` | dataset search path | `~/.grim/datasets` | grim-garage |
| `GRIM_COLLECTIVE` | `peer` forces the in-process 2-rank peer collective (HIP peer memory) instead of RCCL; anything else keeps RCCL when available, with the peer path at 2 ranks when no RCCL handle exists. Peer mode requires exactly 2 ranks and peer access between them | unset (RCCL) | grim-garage |
| `GRIM_FUSED_CE` | on unless `== "0"` / `false` | on (ROCm) / off (CPU) | grim-garage |
| `GRIM_MAX_CONCURRENT_JOBS` | integer | `4` | grim-garage |
| `GRIM_MAX_RETAINED_JOBS` | integer; terminal jobs kept in memory (oldest evicted first, live jobs never evicted) | `100` | grim-garage |
| `GRIM_PEER_COLLECTIVE_TIMEOUT_MS` | integer; deadline for one peer-collective rendezvous before it errors instead of waiting forever | `60000` | grim-garage |
| `GRIM_ROCM_DEVICE_NAME` | device display-name override for garage probes | `AMD ROCm Accelerator #<ordinal>` | grim-garage |
| `GRIM_ROCM_GCN_NAME` | GCN arch override for garage probes | `gfx1030` | grim-garage |

## grim-backend-cuda

| Variable | Polarity | Default | Owner(s) |
|---|---|---|---|
| `GRIM_CUDA_ORDINAL_OVERRIDE` | ordinal integer (probe) | unset (CUDA enumerate) | grim-backend-cuda |

## grim-kvtransport

| Variable | Polarity | Default | Owner(s) |
|---|---|---|---|
| `GRIM_SHM_DIR` | shared-memory KV inbox root | `/dev/shm/grim-kv` (else OS temp) | grim-kvtransport |

## grim-quant

| Variable | Polarity | Default | Owner(s) |
|---|---|---|---|
| `GRIM_Q4K_MODEL` | model path for the Q4K reference test | `models/MiniCPM5-1B-Q4_K_M.gguf` | grim-quant |

## Related `.grim` conversion flags

These are CLI flags, not `GRIM_*` environment variables, but they select the
runtime expert formats used by the Qwen4 device-first path:

- `--qwen4-expert-format <q3k|iq4nl>` on `grim convert` and `grim oxidizer convert`
  (default unset): adds `GrimQuantOverride` entries pinning every present
  `blk.<0..=40>.ffn_{gate,up,down}_exps.weight` tensor (including `blk.40` MTP
  experts) to `GgufDType::Q3_K` or `GgufDType::IQ4_NL`, the two formats served
  by `GRIM_QWEN4_GHOST_RAVEN`. Other values are rejected by clap's
  `value_parser = ["q3k", "iq4nl"]` before the conversion pipeline runs. Output `.grim`
  metadata is unchanged, so `Qwen38FlashNextConfig::from_qwen4exp_metadata` is
  unaffected. Use it without `--format q3k` / `--format iq4nl` (those `--format`
  names are not in `pack_tensors`'s supported format set).
