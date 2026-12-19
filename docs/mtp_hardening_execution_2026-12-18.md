# MTP hardening execution record - 2026-12-18

Plan: [plans/PLAN-mtp-hardening-speed.md](../plans/PLAN-mtp-hardening-speed.md) (owner-approved v8).
Base: `main` at `af178f20b`. All work in `/drive/bigfast/grim`. Read-only analysis otherwise.

Method note: speed numbers below are SINGLE samples per arm (4 default decode prompts, 12 new tokens,
f32 KV, release `grim-cli` built this session with the documented link flags, model
`Qwen3.5-27B-MTP-Q4_K_M.gguf`). They are not 3-median figures; treat arm-to-arm deltas under ~10% as noise.

## Lanes (subagents, parallel, no compile per lane)

| Lane | Scope | Outcome |
|---|---|---|
| A | wrapper state machine, host cost, rp arm, seed defer, bounded refactor | 10 tasks implemented; compile fixes needed afterwards |
| B | `decode_graph.rs`: contract stubs, sync 4-byte H2D at both sites, event-synced chained read, checked rollback, SAFETY, warmup logging | all landed; checked-rollback unit tests added |
| C | adapters + model heads: Inkling committed rows, Llama fake logits, depth caps (Qwen35/Qwen4), tree fail-closed, per-call confidence, Qwen4 error handling, dead code | all landed; Qwen4 support matrix produced |
| D | opt-in M-row GEMV and per-row-KV flash-decode arms | kernel arms landed; model-level G1 arm and production D2 wiring BLOCKED (ownership), recorded |

## E1 - compile phase (the only one)

- `cargo check --workspace`: **green** after fixes. Errors found and fixed:
  - Lane A: `Result<TensorError>` vs `Result<grim_core::Error>` at two return sites, one unused import,
    two dead initializers (`speculative_wrapper.rs`).
  - Lane D test: unbound `w_s`, two unused imports (`mtp_row_bitwise_kernels.rs`).
  - Lane C test: unused import (`inkling2_mtp_committed_rows.rs`).
  - PRE-EXISTING API drift in four tests (unrelated to MTP): `Qwen35Block.ffn_peer`, `Qwen35.loop_adapter`,
    `Qwen4MtpHead::draft_step` dev_kv arg, `Qwen38GdnSession` new fields. Committed separately.
- `cargo test -p grim-cli --lib --no-run` (link): **green**.
- `cargo build --release -p grim-cli` with `-C link-arg=-l:libcrypto.so.4 -C link-arg=-l:libssl.so.4`: **green** (2m06s).
- clippy: **red from pre-existing debt** - 27 in `grim-speculative`, 187 in `grim-backend-rocm`, 23 in `grim-quant`.
  No clean baseline exists to separate new from old lints; not fixed in this pass. The enforced rustc gate
  (`cargo check` with `-D warnings`) is green.

## E2 - CPU unit tests

| Crate | Result |
|---|---|
| `grim-speculative --lib` | 87 passed, 0 failed |
| `grim-models-transformer --lib` | 381 passed, 0 failed, 16 ignored |
| `grim-backend-rocm --lib` | **terminated (SIGTERM, 143)**: the suite runs real GPU tests even without `GRIM_GPU_TEST`, thrashing both cards in parallel. Deferred to a serialized (`--test-threads=1`, under lock) run; NOT completed in this session. |

## E3 - GPU matrix (serialized, `flock /tmp/grim-gpu.lock`, cards idle-checked)

Strict gate: `qwen35_m_row_parity::qwen35_verify_row_bitwise_equals_decode_row` (the file's only `#[ignore]`, `:159-160`).

| Arm | Config | Result |
|---|---|---|
| G0 | default KV | **RED**, expected. All 8 boundary positions, both rows: ndiff 35-54/64, max_abs 3.7e-9..7.5e-9 |
| G1 | `GRIM_MTP_MROW_GEMV=1` | **RED**; failure rows byte-identical to G0 (the arm cannot move this gate on the all-f32 tiny model) |
| G2 | `GRIM_KV_ARENA=f32 GRIM_MTP_MROW_GEMV=1 GRIM_MTP_MROW_ATTN_KVLEN=1` | **RED**, 16 rows |

Inkling M=n graph parity: 12 tests, all `#[ignore]`d (real checkpoint + `GRIM_INKLING2_GRAPH=1`) - not run.
D1/D2 verdict: refuted as gate closers on this harness; the kernel-level bitwise tests remain green by design,
the opt-in switches stay default 0.

## E4 - paired speed arms (single samples)

| Arm | Config | mean tok/s | vs arm1 | TTFT |
|---|---|---:|---:|---|
| arm1 | MTP off | 15.13 | 1.00x | 190-458 ms |
| arm2 | MTP on, M2 graph, plane inert | **18.59** | **1.23x** | 205-513 ms |
| arm3 | arm2 + nextn graph | 13.25 | 0.88x | 205-513 ms |
| arm4 | MTP on, M2 graph OFF (plane armed) | 14.23 | 0.94x | 204-509 ms |
| arm6 | arm2 + `GRIM_MTP_BASE_ROW_FULL=1` | ~18.6 | ~1.00x of arm2 | - |
| arm9 | arm2 + `GRIM_MTP_SEED_DEFER=1` | 17.34 | 0.93x of arm2 | **-10..-17 ms on all four prompts** |

- Output SHA-256 identical to arm1 in every arm (lossless at these short prompts).
- arm3 is refuted: acceptance collapses (0.3/0.375/0.5/1.0 vs 1.4/0.57/1.2/2.0).
- arm6 shows no delta: A4 is a no-op on today's call graph (the tensor is already one row at that site);
  a 4k-context arm was not run.
- arm9 lowers TTFT consistently but lowers decode throughput on these samples: the plan's criterion
  (TTFT down AND throughput not down beyond noise) is NOT met, so no default flip.
- arm7/arm8 were skipped because G1/G2 are red.

## E5 - soak against a 10-run MTP-off reference (24 tokens, f32 KV)

| Arm | Result |
|---|---|
| graph-ON default (`GRIM_MTP=on`) | `runs=10 divergences=3 near_tie=0 hard=3` - all at pos 35, token_index 18, ref top-2 margin 0.57, accepted_last=3 |
| plane arm (`GRIM_DECODE_GRAPH_M2=0 GRIM_SPEC_COMMIT_PLANE=1`) | `runs=10 divergences=3 near_tie=3 hard=0` - pos 38, margin 0.018 |

Runs 1/5/9 are the same prompt repeated (deterministic repeats are one sample), so each arm has ONE unique
diverging prompt, not three. `0/10` bounds the true rate at ~26% (95%); the owner sets the final count.
Reading: the default M=2 graph arm is the state-class (HARD) arm; the plane arm shows only numeric near-tie
variance.

## Deviations, gaps and follow-ups

- E3 Inkling, E5 rp!=1 / EOS arms, Inkling committed-row soak, the 25-run counts, the `grim-backend-rocm`
  serialized lib suite and the Qwen4 draft-slot rollback gap (Lane C finding) remain NOT RUN in this session.
- Arm-summary telemetry printed the requested plane (`plane=true` next to `graph=true`); fixed after the
  measurements to report the effective arm.
- Default MTP arm decision is the owner's: graph arm measured HARD-divergent (1 unique prompt of 10),
  plane arm clean of HARD; documented fallback = graph OFF + plane ON.
- `GRIM_MTP_SEED_DEFER`, nextn graph and M-row arms stay opt-in (defaults 0) pending multi-median runs.
