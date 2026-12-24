# kindi review (2026-12-19)

**Repo:** `ahtx/kindi` @ `3c0d3b0` "Kindi 1.1.6", cloned to `old/repo/kindi` (442 files, 13 MB, ~131k lines of
Python / C / CUDA / HIP / OpenCL / GLSL). **License:** AGPL-3.0 with a commercial option. This review extracts
contracts and mechanisms only. No kindi code was copied, and none should be: grim remains the sole implementation
source.

**Method:** eight read-only lanes over disjoint file slices (engine/scheduler/KV, server/API/sampling, kernels/quant,
backends/portability, model families A and B, MTP/spec/DSpine/LoRA, CLI/agent/ops/benchmarks), each cross-checking
against the matching grim crates, followed by an audit pass that re-read the code behind every consequential claim.
Citations are `file:line`; kindi paths are relative to the clone, grim paths to the workspace.

**Framing:** kindi is a from-scratch engine that started on a 1 GB Kepler Quadro K420 and grew into a multi-model,
multi-backend stack. Its value to grim is in contracts and exactness discipline, not in scale. grim is substantially
ahead in serving infrastructure; kindi is ahead in a few narrow, concrete places listed below.

---

## 1. Bottom line

- **Highest-value adoptions** (details in §2): accept-count-driven state publication for verify (grim's deferred D1),
  the exact-sampler verify distribution, repairing grim's disk-prefix tier, usage-weighted expert tier planning plus
  a heat-profile artifact, per-model VRAM ledgers, independent reference oracles, and the OpenAI/Anthropic/Responses
  compatibility details.
- **Real grim defects found** (re-verified in code, §3): the disk-prefix restore discards the KV it loaded yet seeds
  a prefill skip; a checkpoint whose payload is f32 is labeled F16; `response_format: json_schema` rejects the
  standard OpenAI wrapper; constrained masks are padded with `true` and fall back to unconstrained; several
  OpenAI fields are accepted and ignored; `min_p` is parsed and dropped; the Vulkan build can emit empty SPIR-V; the
  Qwen3.5/3.6-MoE dispatch silently drops hybrid layers and the shared expert; support tiers and quant caps default
  to "supported".
- **Where grim is already ahead:** scheduler (priority admission, preemption, chunked prefill), KV (paging, radix
  sharing, tiers, nine quant formats, disagg), explicit tentative/commit/rollback KV contract, spec policy surface,
  native HIP/ROCm stack, Vulkan kernel breadth, and the CLI/training surface.

---

## 2. Adopt (ranked by expected value)

| # | Contract | kindi evidence | grim target |
|---|---|---|---|
| A1 | **Publish accepted rows instead of mutate-then-rollback.** Verify rows run with write-back off, then a commit graph replays only the accepted rows from recorded per-row inputs. | `kindi/spec.py:1017` (`wb = 0 if head and T > 1`), `:996-1007`; `kindi/spec.cu:76,141` | grim-speculative / grim-graph: currently snapshot + M=1 replay on partial accept (`speculative_wrapper.rs:3545-3605,3863-3955`); device commit plane is m=2 only because m=3 measured wrong (`:2536-2548`) |
| A2 | **Verify against the sampler's exact truncated distribution**, not raw softmax: same top-k/top-p/min-p/temperature chain and per-row repeat-penalty history as plain decode. | `kindi/sampling.py:119-177`; `kindi/qwen4exp_gen.py:93-127` | grim-speculative: GPU verifier only under an identity transform (`speculative_wrapper.rs:1018-1043`) |
| A3 | **Repair the disk-prefix tier.** Restore the KV/recurrent bytes that were saved; store content-addressed blocks keyed by cumulative prefix hash (not one exact-hash blob); write on a background thread; byte-budget the host checkpoint cache; fingerprint the engine/model/env for real. | `kindi/cache.py:227-272,353-378,409-458,527-549,564-655,818-830,894-940` | grim-memory `prefix_store.rs`, grim-engine `scheduler.rs` (§3 D1) |
| A4 | **Usage-weighted, size-aware expert tier planning** with a min-card guarantee (`min_card = n_used` so one token's top-k always fits), plus a **versioned heat-profile artifact** (order + counts + provenance) and a **size-classed cache with async staging / admit-after-landing** over the existing VMM slab. | `kindi/moe.py:49-101,118-199`; `kindi/inkling2.py:290-298,1143-1149`; `kindi/qwen4exp_cache.py:99-271,438-575` | grim-memory `moe_budget.rs:1186-1237,1261-1302`, `expert_offload.rs:45-136,254-384`; `grim-backend-rocm/src/memory/vmm_slab.rs` (unused here) |
| A5 | **Per-model VRAM ledger**: component formulas (attn K/V, indexer, scores, GDN state, MTP, prompt stream), deterministic shrink to the largest 1024 multiple, log the numbers and the exact env var, refuse below a floor with both totals named. Plus a preflight that lists the process holding VRAM. | `kindi/qwen4exp_gpu.py:1306-1357`; `kindi/inkling2_gpu.py:379-423,641-654`; `kindi/vramguard.py:22-66` | grim-engine placement (`inkling2_loop.rs:2616-2629`); `docs/inkling2-memory-brief-2026-12-16.md` ranks this #1 |
| A6 | **Independent reference oracles.** A fp32 reference forward per family and checked-in reference top-2 logprobs (greedy tokens, gap evidence, alternate run), gated with an explicit per-family near-tie rule and a fp32 witness; identify files by sha256, never by name. | `kindi/verify.py:1-30,44,64-78,106-126`; `kindi/qwen4exp_ref.py:1-78`; `kindi/families.json`, `catalog_id.py:1-45` | grim-models tests: today mostly grim-vs-grim parity plus tiny HF fixtures |
| A7 | **API-compat pack**: `usage` on responses and streams; unwrap `{"json_schema":{name,schema}}`; Anthropic `/v1/messages` + `count_tokens` adapter over one chat path; stateless Responses adapter that refuses unsupported fields by name; honour-or-400 naming the parameter; `param` in the error envelope; context fields on `/v1/models`; `/v1/tokenize` accepting `messages` and returning `fits`; stream chunks with `id`/`index`/role chunk; `parallel_tool_calls`; `min_p`. | `kindi/server.py:42-56,1202-1235,1295-1369,1530-1638`; `kindi/oai.py:1-33`; `kindi/anthropic.py:69-291`; `kindi/responses.py:18-27`; `kindi/sampling.py:136-139` | grim-server/grim-constrain/grim-nn sampler (§3 D2-D6) |
| A8 | **GBNF as a third constraint**, compiled to a forward-complete automaton, with the loud-failure contract: raise when the allowed set is empty, when the grammar rejects a token it allowed, or when the backend cannot filter. | `kindi/gbnf.py:1-35,512-663`; `kindi/sampling.py:98-99`; `kindi/server.py:283,808-813,1271-1273` | grim-constrain (JSON-only today) |
| A9 | **Text-match prefix cache**: align a re-tokenized prompt to cached ids by decoded bytes at token boundaries, so a reply sent back as text still hits the cache. Pays most on hybrid/recurrent models where re-reading is expensive. | `kindi/textmatch.py:109-158`; `kindi/server.py:727-728` | grim-memory radix cache (id-only matching) |
| A10 | **Ternary kernels**: 5-trit byte decoded through a 243-entry LDS LUT into int8 digits, exact integer dot via `dp4a`/`sdot4`, group sum subtracted, fp32 scale per group; **HP residual rows** (hi + lo int8 rows, ~14-bit activations for the same weight traffic and MMA count); route BitNet W1.58A8 through the int8 MMQ instead of the scalar tile loop. | `kindi/tc_hip.cu:1-17,26-38,86-133`; `kindi/tc.cu:85-92`; `kindi/chunk1mma.cu:1-7,30-34` | grim-quant `PTQ1_0` (host dequant only, `lib.rs:11695`); grim-backend-rocm `bitnet_gemm.rs` (scalar 16x16) |
| A11 | **Agent-config integration**: `connect AGENT` probes the server, merges only the keys that point at it, keeps everything else, masks secrets in the diff, writes a timestamped backup, supports `--dry-run` and `--undo`. Plus release benchmark tables that pin card/model/context/baseline commit and state a correctness gate per table. | `kindi/connect.py:106-131,686-1014`; `docs/AGENTS.md:24-80`; `docs/BENCHMARKS.md:13-15,80,97-101` | grim-cli `start.rs` (execs with `--model` only); `scripts/parity-vs-ollama.sh` (no correctness gate) |
| A12 | **MTP head content pin** (base sha256 checked at load) and **LoRA rotation fold** (fold A through the activation rotation once at load so adapters trained on unrotated weights work on folded activations). | `kindi/mtp.py:172-173`, `mtp_heads.json`; `kindi/lora.py:1-7,175-184` | grim-format `graft_mtp.rs` (shape checks only); grim-loops lora |
| A13 | **Pre-tokenizer dispatch on the declared `tokenizer.ggml.pre`** with exact GPT-4o/o200k and pixtral patterns. | `kindi/inkling2_tokenizer.py:94-154`; `kindi/lightning_tokenizer.py:1-15` | grim-format `tokenizer.rs:922-931` (Qwen2 or GPT-2 only) |
| A14 | **CPU core selection**: one thread per physical core, P-core/big.LITTLE aware, cgroup quota, affinity; cgroup v1 RAM in the host probe. | `kindi/cores.py:1-12,154-205,291-310`; `kindi/hostram.py:20-88` | grim-backend-cpu `topology.rs:89-105`; grim-core `memory_certificate.rs:108-140` |
| A15 | **Ops packaging**: gate each backend install on reference tokens; container images per backend; a Windows story; Vulkan busy-card avoidance and explicit hang timeouts. | `tools/install_arc.sh`, `tools/install_vulkan.sh`; `docker/Dockerfile*`; `install.ps1`; `kindi/vk/vkc.py:20-67` | grim dist/install.sh, scripts/build-release.sh, grim-backend-vulkan `context.rs:101-113` |

### Smaller adoptions

- **Stream/admission contracts:** configurable request body cap; queue cap with `Retry-After` (`kindi/admission.py:61-133`).
- **Health identity:** instance uuid + host + short machine hash in `/health` so a monitor groups several addresses of one server (`kindi/identity.py:15-53`).
- **Hot output-head switch:** `kindi head exact|fast` via a state file; the next request uses it, no restart (`kindi/__main__.py:350-357`).
- **Machine-readable hardware probes:** `cards|caps|io|info --json` (`kindi/__main__.py:255-269,339-347`).
- **Keyed KV save/restore API:** `/v1/kv/save|restore|list|delete` with fingerprint-mismatch 409 and parking the active conversation (`kindi/kvsave.py`).

---

## 3. grim-side defects found during the audit

Re-verified directly in code. Ordered by severity.

| # | Defect | Evidence |
|---|---|---|
| D1 | **Disk-prefix restore seeds a skip without KV.** Load uses only `meta.prefix_len`; `kv_bytes`/`recurrent_bytes` are discarded, then `prefill_progress` is seeded for non-hybrid models. The store is exact-token-hash keyed, so a longer continuation never hits, and a restart cannot resume. The save path also writes an f32 LE blob while the header says `F16`, passes a constant env fingerprint (`None`, `F16`, `0`, `false`, `""`), hashes only the model-id string, and always writes empty `recurrent_bytes`. | `crates/grim-engine/src/engine/scheduler.rs:314-352,651-702`; `crates/grim-memory/src/prefix_store.rs:195-198,237-245` |
| D2 | **Standard OpenAI `json_schema` request is a 400.** The server unwraps one level, then the compiler rejects the `name`/`schema` keys. | `crates/grim-server/src/lib.rs:1277`; `crates/grim-constrain/src/schema.rs:43-76` |
| D3 | **No usage accounting** in non-stream chat responses or stream chunks. | `crates/grim-server/src/lib.rs:2471-2479,2738-2745` |
| D4 | **Accepted-but-ignored fields** (`n`, `logprobs`, `top_logprobs`, `presence_penalty`, `frequency_penalty`, `user`); `seed` is honoured by the device sampler but the host sampler hashes wall-clock. | `crates/grim-server/src/lib.rs:1559-1565,567,661-669,1746-1752` |
| D5 | **Constrained mask padded with `true`** when lengths differ, and an unconstrained `vec![true; vocab]` returned with no vocab (only a warn). | `crates/grim-constrain/src/sampler.rs:140-180` |
| D6 | **`min_p` parsed then dropped**: `GenSampling` carries it but `onto()` never transfers it; `SamplingParams` has no field. | `crates/grim-nn/src/sampler.rs:76-104,998-1033` |
| D7 | **Vulkan build emits empty SPIR-V** when `glslangValidator` is missing or fails (runtime failure deferred); the engine loader has no Vulkan path at all, so a Vulkan build cannot serve. | `crates/grim-backend-vulkan/build.rs:355-369`; `crates/grim-engine/src/model_loader.rs:6165-6175` |
| D8 | **Qwen3.5/3.6 MoE dispatch drops architecture**: `qwen3_5_moe*` maps to `Qwen35Moe`, built with `layer_types: vec![]` and `shared_expert_intermediate_size: None`; `qwen35moe.rs` has zero GDN references while `qwen35.rs` has 81. Either route to the hybrid model or reject. | `crates/grim-core/src/architecture.rs:212-214`; `crates/grim-engine/src/model_loader.rs:2011-2040` |
| D9 | **Silent "supported" defaults**: any arch containing `qwen`/`lfm` is tier Green; CUDA caps answer `true` for unknown quant formats. | `crates/grim-engine/src/model_loader.rs:199-203`; `crates/grim-backend-cuda/src/caps.rs:160-172` |
| D10 | **Pre-tokenizer dispatch is Qwen2-or-GPT-2 only** (by arch substring), so other families get wrong byte splits silently. | `crates/grim-format/src/tokenizer.rs:922-931` |
| D11 | **Parity harness has no correctness gate** (throughput, latency, ITL only). | `scripts/parity-vs-ollama.sh:1-10` |

---

## 4. Per-lane notes

### 4.1 Engine core, scheduler, KV, memory, placement
- kindi: fixed slots with no preemption or fairness; batch size = highest writing slot + 1; a prompt chunk holds the engine lock (`kindi/slots.py:43-159,167-235`). Dense contiguous fp16 or q8_0 KV, fully preallocated per slot, no paging (`kindi/engine.py:272-278`; `kindi/tp.py:593-618`).
- kindi's prompt cache is the interesting part: three levels (checkpoints, parked conversations, saved openings), content-addressed 1024-token K/V blocks, refcount-aware eviction, byte-budgeted cadence (A3).
- Intra-layer TP split from the free-VRAM difference, clamped 0.1-0.9, 1024-unit splits (`kindi/tp.py:909-1016`) - WATCH; grim balances at layer granularity already.
- Shortlist output head: k-means over head rows, score top centroids then expand (`kindi/cluster.py:31-83`; `kindi/engine.py:595-627`, ~15% claimed at 99.4% top-1) - WATCH, needs an exactness gate.
- Blocking-sync context knob with driver exceptions (`kindi/sched.py:37-95`) - WATCH; grim hardcodes `hipDeviceScheduleSpin`.
- DROP: kindi's batcher, KV layout/paging/quant/tiers, context clamping, capability detection, router/placement/session conveniences. grim's corresponding crates are ahead.

### 4.2 Server, API, sampling, constrained decoding, tokenizers
- OpenAI, Anthropic Messages and Responses APIs from one chat path; explicit refusals for unsupported Responses fields; honour-or-400; structured error envelope with `param`; usage accounting (A7).
- GPU-side top-k threshold search: one 1024-thread block binary-searches the threshold over a band, then collects candidates; only survivors are copied unless penalties/grammar need full logits (`kindi/kindi.cu:754-789`; `kindi/sampling.py:54-111`). grim's ROCm sampler already does count-bisection top-k, mass-bisection top-p and a Gumbel draw (`device_sampler.rs:105-211`) - DROP, except the CPU/Vulkan gap.
- Sampling order is explicit and switchable (llama.cpp order by default; `KINDI_SAMPLER_ORDER=hf`), unlike grim's incidental temperature-first order - WATCH as a documented compatibility switch.
- GBNF automaton with shared vocab index, trie pruning and per-state mask cache (`kindi/gbnf.py`, `token_classes.py:101-291`) - A8; the token-mask caching is WATCH (perf).
- kindi hazards: penalty/grammar forces a full-logits D2H copy (`sampling.py:7-8,105-111`); grammar state advances on the incrementally decoded piece, not token text (`server.py:806-813`); the Gemma call grammar falls back to plain argmax (`server.py:381-393`); `KINDI_RESPONSE_FORMAT=ignore` silently drops the field (`server.py:91-93`).

### 4.3 Kernels, quantization, formats
- kindi's kernel work is Kepler-first but the ternary contracts transfer to RDNA4: 5-trit LUT decode with exact integer dots, per-lane LUT bank mapping (`kindi/kindi.cu:2144-2165`), IQ3_XXS codebook replicated 32x for conflict-free lookups (`kindi/nbq.cu:184-186`), KV tile layout for position-per-lane score kernels (`nbq.cu:536-540`), Hadamard folded into producers (`tcf.cu:45-60,205-310`).
- HP residual rows (A10) are the cheapest accuracy lever: same weight traffic, same MMA count, ~14 bits of activation precision.
- grim is ahead or equal on: deterministic split sums (stream-K no-atomic fixup), magic int-to-float accumulators, fused multi-matrix launches, fp16 prompt paths, KV quant formats (grim has nine; kindi has q8_0), and WMMA prefill.
- Hazards: `NBQ_TC=0` compiles tensor-core kernels to `__trap()` and relies on the caller not launching them (`nbq.cu:41-56`); attention past the causal end assumes a 256-multiple zero-padded KV allocation (`nbq.cu:647`; `nbq_q8kv.cu:128`); packed NUG flags can silently change token mapping and precision (`tc.cu:81-90`); decode and verify split sums differ (`nbq_tcv.cu:11`).

### 4.4 Backends and portability
- Five device layers: CUDA/NVRTC, HIP/hipRTC, CPU C, Intel Arc (Level Zero + ocloc-compiled OpenCL C), Vulkan (GLSL to SPIR-V); engines registered by pack-manifest string (`kindi/server.py:201-229`).
- Intel iGPU/NPU are probe-only; `KINDI_DEVICE=intel` refuses explicitly (`kindi/engine.py:671-675`). Without CuPy the engine falls back to CPU with one log line (`:688-695`) - a hazard.
- Vulkan backend (kindi/vk) is minimal: serial prompt read, descriptor pool recycled at 4000 sets (`vkc.py:377-379`), but good device chooser (skips software, CUDA-backed NVIDIA, busy cards), explicit hang timeouts and 64 MB upload chunks to dodge amdgpu job timeouts (`vkc.py:17-67,266-271`).
- Arc path caches ocloc binaries by source+options+device+compiler version and uses in-order immediate lists as graphs (`kindi/arc/ze.py:127-194,287-437`) - WATCH; hardware-specific, plugin-shaped if ever.
- CPU: six ISA tiers, runtime CPUID pick, AVX2/FMA emulation from AVX+SSE4.1 (`avx2_compat.h:1-10`), OpenMP per-token region, clang/libomp on Windows/macOS (`cpu.py:8-17,54-63,143-170`). grim's single binary with runtime feature detection is the stronger model; `avx2_compat` only matters for pre-2013 CPUs (WATCH).
- NPU (RK3588) dlopens a user-provided runtime with guessed struct ABIs - DROP (board-specific, ABI-fragile).
- HIP: `gpudrv.py` maps CUDA driver names onto HIP (`gpudrv.py:1-112`); `tc_hip.cu` keeps `tc.cu`'s kernel names/args on a dp4a-friendly layout with an exact-integer contract (`tc_hip.cu:1-21`). AMD notes worth folding into grim's troubleshooting docs: `amdgpu.cwsr_enable=0` for long-prompt resets, per-process THP disable (`docs/AMD.md:32-55`).

### 4.5 Model families A (Inkling 2, Lightning, Qwen 3.5/3.8/4)
- Family checklist per model: engine + fp32 reference + GPU engine + server backend + CLI + tokenizer + chat + expert JSON + checked-in reference (A6). grim's split-file layout is right; what it lacks is the fixed checklist.
- Qwen4-family VRAM ledger (A5) is the concrete form of the memory brief's #1 item.
- QSA is implemented twice from different sources: kindi follows HF transformers (block key = mean of raw keys, RMS norm, RoPE at block start, per-head relu, top budget/ratio cells plus tail, causal; `qwen4exp_ref.py:31-78`), grim transcribed llama.cpp (`qwen4exp_qsa.rs:1-55`). Cross-checking grim's mask against the HF-derived reference settles the blocks-vs-cells and per-head-relu questions - WATCH/cheap.
- Lightning keeps least-used experts in pinned host memory with per-choice pointer tables (`lightning.py:1-8`; `lightning.cu:1245-1301`); grim's `nemotron_hmoe.rs:478-510` materialises every expert - ADOPT the tiered path (A4 machinery).
- Hazards: silent CPU fallback (`inkling2.py:426-444`); synthetic expert usage when the profile is missing (`:370-381`); `assert` shape guards vanish under `-O` (`:257-262`; `lightning.py:92-96`); process-global family state (`qwen35dense.py:94-97`); near-tie gates aggregate PASS+TIE with fixed thresholds (`test_inkling2_engine.py:44-57,71-74`); quant presets hardcode loop range `6 <= l < 18` (`inkling2_quant.py:1178-1242`).

### 4.6 Model families B (DeepSeek V4.1, Gemma 4, LFM3, Nanbeige, Loop 9B)
- DeepSeek V4.1: engram (hashed 4-gram memory, MXFP8 table gated into hyper-connection streams, `dsv41_cpu.c:1674-1768`); MXFP4 tensor-core contract with exact int32 block sums then per-block rescale (`dsv41_mx_mma.cuh:32-80`; `dsv41_mxb.cuh:1-9`) - ADOPT the bit-equal TC/scalar recipe; per-card CUDA runtime state (one `.so` per card, CtxGuard) is a real multi-backend constraint - WATCH.
- Bit-exactness discipline: `-fmad=false`, `-ffp-contract=off`, includes in the build cache key, documented ulp exceptions (`dsv41.py:45-58,154-172`; `dsv41_gpu_fwd.cuh:1-8`) - ADOPT as an enforced contract.
- Reference oracles and the near-tie rule (A6); Gemma 4 uses a minimum shared prefix of 12 tokens because int8 activation quantization reorders sums (`verify.py:44,64-78`) - ADOPT the explicit per-family tolerance rule.
- Catalog: content-hash identity and expected tensor templates as a conversion guard (`catalog.py:15-56,82-214`; `families.json`; `catalog_id.py:1-45`) - ADOPT the identity guard, DROP the hardcoded VRAM-fit table. Hazard: catalog and families.json duplicate sha256/size and can drift.
- Gemma 4 chat renders the GGUF's Jinja template with a full `Environment`, not a sandbox (`gemma4_chat.py:19-30`) - a malicious GGUF can run template code; do not copy.
- Loop 9B: execution plan 4 + 28x4 + 2 = 56 executions of 32 shared layers with one cache per execution, two-stream mHC (Sinkhorn 20 iters), YaRN 2x at 262144, MTP block last (`loop9b_ref.py:1-24`; `loop9b_gpu.py:1-20`). The "plan + per-execution cache" contract is worth adopting for looped models; grim-loops loops via adapters and `xing40.rs` has Sinkhorn MHC but no sensenova_loop model. Hazard: the GPU engine instantiates the fp32 reference Model just for metadata (`loop9b_gpu.py:33`, verified).
- LFM3 subclasses the Nanbeige engine and appends its `.cu` to the `nbq.cu` module (`lfm3.py:20-26`; `nanbeige.py:53`) - WATCH; grim has LFM2 (GDL) but no LFM3.

### 4.7 MTP, speculative decoding, DSpine, DSpark, LoRA
- A1 and A2 above are this lane's main output.
- KV handling: kindi writes verify rows at absolute positions and overwrites rejected rows, relying on an unasserted monotone-position invariant (`spec.py:879-882`). grim's explicit tentative/commit/rollback (`grim-core/src/kv_cache.rs:9-30`) is strictly stronger - keep grim's.
- MTP runtime: head reuses main embedding/output head, one decoder layer, own sliding-window K/V fed only accepted rows, drafts k chained tokens (`mtp.py:162-311`); grim's `Qwen4MtpHead` and `NativeMtp` trait already cover this - parity. kindi silently forces MTP off for sampled requests (`spec.py:1376-1386`) while grim routes deterministic drafts to exact sampled verification (`hooks/verify.rs:24-70`) - grim is better.
- DSpine is a 5-layer block drafter conditioned on target hidden states, K/V ring over 8192 positions, block-8 draft in one pass, ring slots carry position tags with an explicit truncate on rewind (`dspine.py:1-18,396-400`; `dspine.cu:197-283,603-606`) - WATCH; same family as grim's DFlare head (`inkling2_loop.rs:8304-8374`), and the ring position-tag/truncate contract is the transferable part.
- DSpark/DFlash2 are per-model importers: DSv4 DSpark repacks FP4 to MXFP4 with an exact check and FP8 to Q8 lossily (`dsv41_dspark.py:67-99,144-168`); Inkling DSpark is a JIT-compiled CPU C drafter (`inkling2_dspark.py:12-15,102-219`); DFlash2 fills a ctypes spec for a 5-layer GPU block drafter (`inkling2_df2.py:63-115`). grim has only traits for the DSpark bundle (`draft_backbone.rs:9-42`). WATCH (weights-specific); ADOPT the contract that drafter weights may be aggressively quantized because the target verifies every token.
- LoRA: rotation fold at convert time (A12); per-request multi-adapter switching with fixed-address slots so captured graphs stay valid (`lora_qx.py:10-16,193-220`) - WATCH.
- Hazards: MTP head double-normalises (`spec.py:619,730-733`; `mtp.py:237,268-269`) - costs acceptance at worst; the `qdists` branch truncates q without renormalising and has no caller (`sampling.py:155-175`) - dead, untested; verify depth driven by wall clock and MTP history silently reset on mismatch (`spec.py:1131-1232,1263-1267`; `mtp.py:300-302`); `qwen4exp_mtp.py:99-121` clones state per pass with no property test for the graph drafter's prompt reuse.

### 4.8 CLI, agent integration, TUI, installers, benchmarks, docs
- A11 above: agent config integration is the biggest gap. grim only execs the agent with `--model` (`grim-cli/src/start.rs:16-23`); no config writing, probe, dry-run or undo.
- Benchmark rigor: kindi's BENCHMARKS.md fixes card, model, context and baseline commit, gives the exact baseline command line, states the verify result per table, and discloses when the random prompt inflates a result (`docs/BENCHMARKS.md:13-15,80,97-101`). grim's microbench protocol is stricter (warmup, samples, minimum, working-set statement; `docs/benchmarks.md:19-31`) but it has no published engine-vs-baseline table with a correctness gate.
- Benchmark artifacts: agent-serving JSON defines every metric and separates engine-reported read time from effective TTFT (`docs/benchmarks/1.1-agent-serving.json:4-27`); stock-parity stores token ids, pins the stock commit, hashes packs and lists limits (`docs/benchmarks/stock-parity-v0.8.0/RESULTS.md`). Hazard: that page has no recorded results yet ("Result: None recorded yet") - do not cite it as evidence.
- CLI: engine-specific CLIs composed behind one router; config precedence defaults < file < env < flags (`__main__.py:440-473,588-593`; `config.py:156-191`). grim-cli is much broader. Two commands grim lacks: the hot head switch and machine-readable probes.
- Installer: `install.sh` detects the machine, picks a card, plans models, handles docker/podman, downloads and checks, converts and verifies, installs a systemd unit, optionally serves the LAN with a generated key, and supports `--dry-run`, `--auto`, `--config`, `--place` (`install.sh:110-197`); `install.ps1` bootstraps WSL2 and reuses it (`install.ps1:1-21,230-523`). ADOPT narrowly: `--dry-run`, collision checks and a printed fit plan; DROP the container/WSL orchestration until grim ships prebuilt artifacts.
- Windows tray monitor and embeddable-Python launcher - DROP (platform maintenance); Bridge TUI's scheduled prompts/agent queue - WATCH.
- CHANGELOG trajectory: kernels and card bring-up first, then hardware breadth, then agent-workflow fit (0.7.0 slots/placement, 1.0.0 Arc/AMD, 1.1.0 connect/Responses fields/Vulkan). The next competitive surface is per-agent protocol compatibility, not another engine.

---

## 5. Watch list (unproven or not now)

1. Intra-layer TP split from the free-VRAM delta (`tp.py:964-1016`).
2. Shortlist output head (`cluster.py:31-83`; `engine.py:595-627`) - needs an eval gate before it can be considered.
3. Blocking-sync context knob (`sched.py:37-95`) - driver/hardware-specific; measure on grim's targets.
4. Admission rate limit and configurable body cap (`admission.py:61-133`).
5. Keyed KV HTTP API (`kvsave.py`) - session tags may already cover it.
6. Intel Arc/Level Zero backend (`arc/ze.py`), RK3588 NPU (`kcpu_npu.c`), `avx2_compat.h`.
7. Kepler/RDNA kernel tricks: fragment-resident weight layout (`tc.cu:4-21,95-137`), per-lane LUT bank mapping, KV K-tile layout, Hadamard folded into producers (`tcf.cu`), gfx11/12 WMMA fragment maps with transposed S^T product (`pf_core.cu:416-470`).
8. Decode/verify bit-invariance as a stated contract and test (`tc.cu:1-3`; `nbq_mvn.cu:1-3`) - note kindi itself breaks it across paths (`nbq_tcv.cu:11`).
9. Parked conversations and the assistant-header checkpoint heuristic (`inkling2_gen.py:386-436`).
10. QSA HF-derived reference cross-check (§4.5).
11. Bridge TUI scheduled prompts / agent queue.

## 6. Drop (grim is ahead or it is irrelevant)

kindi's batcher (no preemption/fairness, slot-index-driven batch, prompt lock); dense contiguous KV, no paging/quant/tiers; context clamping; capability detection; router/placement-plan/session-store conveniences; deterministic split sums; magic int-to-float; fused multi-matrix launches; fp16 prompt path; Kepler/Volta-specific kernels; Vulkan serial prompt path; NPU ABI path; Windows tray monitor and embeddable launcher; two-card host-exchange TP; per-family tokenizer reimplementations (keep the parity-test posture, not the code).

## 7. kindi hazards worth knowing (do not repeat)

Silent CPU fallback; unsandboxed Jinja from GGUF; `assert` guards that vanish under `-O`; `__trap()` kernels behind a caller contract; KV zero-padding assumptions; MTP silently off for sampled requests; non-renormalized dead `qdists` branch; wall-clock verify depth and silent MTP history reset; checkpoint marked lost while parked conversations reference it (`cache.py:871-880` vs refcount-aware eviction `:907-940`); batch size inflated by a high idle slot and engine lock held during prompt chunks (`slots.py`); session store without a cross-process lock (`sessions.py:277-284`); router ignoring backend health and refusing chunked bodies (`route.py:55-72,120-121`); near-tie gates aggregating PASS+TIE with fixed thresholds; hardcoded loop ranges in quant presets; HIP path disabled whenever libcuda exists and THP disabled process-wide (`inkling2_hip.py:58-96`); synthetic expert usage when the profile is missing.

## 8. Where grim is ahead (keep)

- Scheduler: priority admission, TTFT/ITL-aware control, preemption to swapped, chunked prefill, decode-first arbitration (`grim-scheduler/src/lib.rs:96-165,388-609`).
- Memory: 16-token paged blocks, radix sharing, GPU/host/NVMe spill, nine KV quant formats, compressors, disaggregated transport (`grim-memory`, `grim-kvquant`, `grim-kvtransport`, `grim-disagg`).
- Speculation: explicit tentative/commit/rollback KV, depth tuner, confidence scheduler, width controller, tree drafting (`grim-speculative`).
- Backends: explicit-error dispatch (never silently re-routes), native HIP/ROCm stack, 93 Vulkan GLSL kernels, plugin sandbox (`grim-backend-*`, `grim-plugin`).
- Serving surface: far larger CLI/training surface (`grim-cli`, `grim-autograd`, `grim-agent`).
