# Decode performance record check - 2026-12-10

Question asked: "previous Qwen3.8-27B runs achieved 40 tok/s; we are nowhere near".
Answer: **no 40 tok/s record exists for the 27B.** The `38.4 vs target 40`
line is in `.100x/STATE.md`, and that run state belongs to the Inkling2 decode
session (its commits and open items are Inkling2), a different, smaller model.

## Verified 27B records (commit notes + docs)

| source | number |
|---|---|
| `3afabc09` perf(mtp) | **28.2 tok/s** on Qwen3.8-27B, depth 2, 2.68 tok/step, 463.7 GB/s (4row_u4_multi + M>=2 spec commit) |
| `5159081a` docs | matched llama.cpp 4k: grim **17.1 tok/s** (58.38 ms/tok) vs llama.cpp **18.5**; prefill ~400 vs 960 t/s |
| `45c36677` docs | llama.cpp ROCm llama-bench: 21.36 tok/s vs grim 13.4 / 17.2 |
| `docs/benchmarks.md` Phase 5 | 27B dual-GPU graph wall **96.4 ms/token** (~10.4 tok/s) in the TP experiments |

## Measured today (same binary as this commit)

- **Production path (`grim run`, decode graph ACTIVE): plain 18.4 tok/s**
  (54.30 ms/token, 315.0 GB/s GEMV, 66 tokens) at ctx 4096. This matches the
  best recorded plain numbers - the plain decode path has not regressed.
- Eager bench (`grim bench --mode decode`, what the MTP speed rows use):
  plain 14.4-14.9 tok/s; MTP+plane 16.4-17.3 tok/s (**1.14x** ctx 512,
  1.175x ctx 4096, 1.71x ctx 32k on K8V4).

## Where the remaining gap to 28.2 is

`3afabc09` ran MTP depth 2 with the fast multi-row arms. Depth 2 is now slower
than depth 1 (the ledger: 3.73 vs 4.86 tok/s) because the third verify row costs
sequential GDN/attention work, and the Q8_1 M-row attention residual keeps the
2-row window on per-row attention launches. That is the documented verify cost
wall (`docs/mtp_step_ledger_2026-12-09.md`), not a regression in plain decode.

## Correction: >30 tok/s WAS reached (prior session, verified)

The owner was right. Session "Qwen3.8-27B MTP Performance Optimization Review"
(2026-11-20, `sess_9e142a53`) records, on `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp`:

- persistent nextn KV cache: decode 29.7 -> **30.7-30.9 tok/s**
  (33.63 -> 32.36-32.52 ms/tok, acceptance 44.1% -> 49.0%)
- kernel fusions (dual RMSNorm+Q8_1, silu_mul_quant, KDA norm+gate, split-2D):
  **30.4-30.8 tok/s**
- snapshot table: MTP depth 1, M=2, 20-token prompt: TTFT 956 ms,
  **29.3-29.6 tok/s**, 33.82-34.19 ms/tok
- a later session's note: depth 2 at 3.9k = **32.3 tok/s**

## Today vs that record (same run path, same box)

| | prior (Nov) | today |
|---|---|---|
| model | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Qwen3.5-27B-MTP-Q4_K_M |
| tok/s | 29.3-30.9 (32.3 at D2) | **17.4-17.9** |
| ms/step | ~50 | **94** |
| tok/step | 1.49 | 1.63-1.68 |

Controls run today: ctx is not the variable (short prompt 17.9 vs 4k 17.4),
and today's row-wise defaults are not either (`GRIM_KDA_ROWWISE_ATTN=0
GRIM_KDA_ROWWISE_OUT_PROJ=0` = 17.3 tok/s, identical).

So the verify step costs ~1.9x what it did in November for the same
2-row window. Part is the checkpoint (Q4_K_M ~4.5 bpw vs IQ3_S ~3.5 bpw,
~1.3x weight bytes); the rest is a real per-step regression that has to be
bisected across the commits since 2026-11-20 (graph path, verify kernels,
wrapper bookkeeping). That bisect is the next task, not something this
record can conclude.

## Layer-split sweep (2026-12-11, ctx 505, 64 tokens, current binary)

The auto planner puts 32/32 (equal layers). Time-weighted, the fast card should carry
far more: the sweep is monotone up to the VRAM edge.

| split (rocm:0, rocm:1) | tok/s | ms/step |
|---|---|---|
| 32,32 (auto) | 16.12 | 98.4 |
| 36,28 | 16.39 | 96.8 |
| 40,24 | 16.63 | 94.8 |
| 44,20 | 16.99 | 92.8 |
| 48,16 | 17.40 | 90.7 |
| 52,12 | 17.80 | 88.5 |
| 56,8 | 18.23 | 86.3 |
| **60,4** | **18.77** | **83.9** |
| 62,2 | OOM (10 MB denied on rocm:0) | - |
| 64,0 | OOM (1.04 GB denied) | - |

So the auto 32/32 split leaves ~16% on the table at short context. It is NOT changed
as the default: at 60/4 the fast card has no VRAM left, and a long context (32k KV
arena on the 15 attention layers there) would OOM. `GRIM_SPLIT_LAYERS=56,8` is the
measured recommendation for short-context runs; the planner needs a context-aware
time model before this can be a default.

Verified 2026-12-11 at ctx 4096 (4099-token prompt): `GRIM_SPLIT_LAYERS=56,8` and
`60,4` both OOM; only the auto split runs (12.44 tok/s, 142.6 ms/step). So the
sweep's optimum is a short-context setting only, and the auto planner stays the
default until it gets a context-aware time model.

Clock lever (2026-12-11): both cards sit at `power_dpm_force_performance_level=auto`
and `rocm-smi --setperflevel high` needs sudo (password prompt, unavailable here).
Under load the driver should boost, but nothing in userspace can pin it - so the
earlier audit's "untuned clocks" finding cannot be acted on from a normal user
shell and is recorded, not fixed.

## Per-op attribution inside the M=2 branch (2026-12-11)

Instrumented at ctx 505 via the TTFT-detail marks (committed):

| component | M=1 | M=2 | verdict |
|---|---|---|---|
| output projection | 0.07-0.14 ms | 0.07-0.13 ms | M-invariant |
| MLP | - | 0.80-1.03x | free (shared GEMV) |
| GDN chain (conv + scan + norm/gate), rocm:0 | 0.41 ms | 0.59 ms | 1.44x |
| GDN chain, rocm:1 | 0.38 ms | **0.71 ms** | **1.87x** |

So the worst op is the GDN chain's second row on the slower card. Its redesign target is
keeping the delta-rule state tile resident across the two tokens (one read, two updates,
one write) instead of a full state pass per token - a kernel project, not a switch.

## Collective norm+gate variant (2026-12-11) - measured, not adopted

`grim_kda_step_window_v2` (GRIM_KDA_STEP_WINDOW_COLLECTIVE=1) replaces the
single-thread-per-head norm+gate with a collective reduction across the head's
threads. Measured at ctx 505: step 95.23 -> 94.70 ms (0.5 ms, ~0.5%) with
acceptance 0.83 -> 0.80, and the 8-run K8V4 soak gives 1 HARD divergence
(run 5, margin 0.074). Under the owner rule (speed first, gate quality) the
0.5 ms does not justify a quality-gate failure, so the bitwise serial default
stays and the collective kernel stays opt-in.

## Why "resident state tile" cannot fix the GDN second row (analysis, 2026-12-11)

The delta-rule state is 3.1 MB/layer. Keeping it resident across the 2-token
window saves at most one global read + one write = 6.2 MB/layer; at rocm:1's
~300 GB/s that is ~20 us/layer, ~1 ms over 48 layers. The measured second-row
GDN cost is ~0.33 ms/layer (16 ms). So the resident-state redesign has a ~1 ms
ceiling - it is NOT the lever.

What the 16 ms actually is: per token the kernel runs a full
pred -> delta -> update pass over the row (two dependent 128-element loops per
thread), and the second token depends on the first's state - sequential
serialization, not memory traffic.

The promising form instead is the CHUNKED delta rule at T=2 (grim already has
grim_gdn_chunk64_fwd for prefill): a 2x2 triangular solve computes both rows
against one state pass (read once, write once) with different-but-exact
rounding. Next concrete step: allow the chunked kernel at T=2 in the verify
window and gate it (bitwise not required; soak is the quality gate).

## Chunked delta rule at T=2 (2026-12-11) - implemented, measured, declined

Wired the 2-row window to `kda_gated_delta_rule_scan` (v5_chunk64, guard lowered to
admit T=2) so the window runs one chunk with a 2x2 solve against one state pass:
`[kda-scan] variant=v5_chunk64 kernel=grim_gdn_chunk64_fwd T=2` confirmed it ran.
Measured: 105.63 ms/step, acceptance 0.69, 12.25 tok/s - worse than the default
95.2 ms / 16.29 tok/s (and it pays the 17 ms snapshot, since the chunked stages do
not record the commit-plane rows). The three-stage pipeline's launches and the
different rounding cost more than the second rank-1 update. Reverted; the guard
stays at seq_len >= 64 for prefill.

## Depth 2 with a confidence gate (2026-12-11) - no gain, and an m=3 wiring gap found

With GRIM_MTP_DRAFT_ITERS=2 the window is m=3. Attempts to make it pay:
- GRIM_MTP_MIN_CONF=0.5/0.8 (only keep the second draft when it is confident):
  the run at m=3 FAILS with "commit plane armed but no layer committed" - the
  m=3 window does not record the commit plane's rows (n_committed = 0), a real
  m>=3 wiring gap.
- With GRIM_SPEC_COMMIT_PLANE=0 (so m=3 runs) and min_conf 0.8 at split 60,4:
  108.79 ms/step, acceptance 0.83, 12.69 tok/s - worse than depth 1's 16.29.

So depth 2 does not pay even with a confidence gate, and the commit plane is
m=2-only today. Fixing the plane at m=3 is the prerequisite for any future
depth-2 work.

### m=3 commit plane: located (2026-12-11)

`[plane-skip] layer=0 nk=false v=false decay=false beta=false qkv=false` and
`GRIM_TRACE_LAYERS` shows ZERO `kda-step-window` lines at seq_len 3: the 3-row
trunk GDN is served by the older scan entry (`kda_gated_delta_rule_scan`,
`[kda-scan] variant=v2 T=3`), which never records the plane's window rows. That
is why the plane commits nothing at m=3.

Economics of fixing it: with the plane off, depth 2 measures 108.8 ms/step
(12.69 tok/s). The plane would recover ~17 ms -> ~92 ms -> ~17 tok/s, i.e. at
best parity with depth 1 (16.29). So the fix is recorded as a prerequisite for
any future depth-2 work, but it cannot reach the 35 tok/s target either.

## m=3 plane rows recorded - fast but WRONG (2026-12-11)

Threaded the commit-plane rows through the scan entry (`kda_gated_delta_rule_scan_win`
+ v2 kernel row writes + model-side buffer allocation) so the 3-row window could
commit. Result:
- with the plane: 97.8 ms/step, acceptance 1.95/2, **24.2 tok/s** - but the 8-run
  K8V4 soak is **6/8 HARD** (first at token 2-3, margin up to 14.5). The
  committed state at 3 rows is wrong.
- without the plane (snapshot path): 119.6 ms/step, acceptance 1.17/2,
  **11.8 tok/s**, and the soak is **0/8 clean**.

So the m=3 drafting is correct, the plane's 3-row commit is not, and the
plane-off path is slower than depth 1 (16.29). The plane is now restricted to
`verify_len == 1` (m=2) so the wider window keeps the correct snapshot path.
Fixing the 3-row commit is the lead: it is worth 24.2 vs 16.29 tok/s if it can
be made exact.

### Lead for the 3-row commit bug

The commit loop derives the conv geometry from the BUFFER size, not the window:
`channels = qb.elem_count() / win_rows` and `n_k = nkb.elem_count() / (win_rows*hd)`.
The win buffers are allocated on FIRST USE with `fits()` = `elem_count >= need`, so
the 505-row prefill (or a 257-row warmup) sizes them far larger than a 3-row window;
at win_rows=3 the derived `channels`/`n_k` then do not equal `conv_dim`/`num_k`.
At m=2 the same derivation happens to stay exact only if the buffers were sized by
an m=2 forward first. First check for the fix: derive both from `seq_len` and the
model geometry (conv_dim, num_k, head_dim) instead of from the buffers, or slice
the win views to exactly `seq_len` rows before the commit.
