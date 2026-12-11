# lm-head kernel paths, second set - 2026-12-10

Companion to `docs/mtp_head_kernel_paths_2026-12-10.md` (first set: strata,
basalt, radiance, paiton). This one covers hrx, project maya, ninfer r9700,
avalon and FlyDSL, defines one grim path per engine, then a best-of-5 and a
best-of-9 composite. Entries are selected by `GRIM_Q6K_HEAD_PATH` and admitted
only by the parity suite (`crates/grim-backend-rocm/tests/mtp_window_kernel_parity.rs`).

## Survey

| project | what it is | head-relevant implementation | stance on bitwise rows |
|---|---|---|---|
| hrx | Loom kernel compiler (C) + libhrx/libamdf runtimes; no inference kernels | contract -> target projection (MFMA/WMMA/SWMMAC), fragment layouts as data, occupancy next-cliff, LDS bank-service model, deterministic scheduler, decision programs | determinism is a compiler invariant: stable ordinals, order-independent patching, nondeterministic ops cannot be reordered |
| project maya | native CUDA/HIP engine (GLM trunk + MTP) | exact multi-column MMVQ sharing the weight decode; `mv_nt` up to 16 activations; fused head prologue (stream mean + RMS norm + Q8_1); vocab-split head with split argmax join; draft-vocabulary head; skip gating | explicit contract: "every column is BITWISE equal to a single-column call", exact mode on by default, approximate MMA path marked not-bitwise |
| ninfer r9700 | single-GPU RDNA4 (gfx1201) engine | shape ladder over one resident W8N16K16 head image: exact GEMV T<=3, row-per-CTA T=4, LDS-shared-weight wave kernels T=5..16, int8 WMMA 16x16 tile above a measured crossover; deterministic split-K merge; poison-status NaN protocol | no row invariance claimed across widths; exact-W8 head qualified byte-exact vs the row-split kernel |
| avalon | llama.cpp/ggml fork | head is a plain MUL_MAT; MMVQ with `ncols_dst` 1..8 sharing weight blocks; vocab split as a first-class tensor axis; sampler chain as graph ops (greedy argmax drops logits) | none claimed; docs warn sampling can differ across implementations |
| FlyDSL | Python DSL + MLIR stack for AMD kernels; no head kernel | layout algebra (`!fly.layout`), swizzle descriptors, TiledCopy/TiledMma retiling, explicit pipeline staging + scheduling hints, cooperative reduction policies declared per algorithm, autotune artifacts | reduction policies explicit (ordered vs commutative vs nondeterministic); no row-invariance claim |

## The five paths

Named by principle; no external project names appear in grim source.

### 1. `decision` - facts-driven form selection (hrx)

hrx selects variants with ranked immutable predicates over SSA facts. grim's
`Q6kHeadPath` table is the same idea in miniature: the form is a function of
(quant, n band, k, M band, arch), never of the data. Status: **LANDED** as the
default form table (`ac67ca73`); the table is the extension point.

### 2. `prologue` - fused head prologue + shortlist vocab (maya)

maya fuses the final norm and activation quantization into the head's prologue
and can run the draft head over a row subset. grim: draft-vocab head exists
(`GRIM_MTP_DRAFT_VOCAB`), measured at ctx 9/64 tokens: 17.27 vs 17.10 tok/s
(+1%), acceptance unchanged (0.97), output hash identical - the shortlist held
the draft argmax on that prompt, but without a token-id remap it can never
draft an id >= the cutoff. A norm+Q8_1 fused prologue is designed (one launch
saved, ~5 us). Status: **MEASURED** (draft-vocab), prologue **DESIGNED**.

### 3. `ladder` - one weight image, shape-specialized entries (ninfer)

ninfer keeps one resident weight layout and switches execution shape by token
count with a measured crossover. grim already has the ladder for Q6_K: per-row
GEMV at m<=5, WMMA 64x128 at m=6..8, 64x64 at m=33+, 128x64 at m=128+; only the
m<=8 GEMV band is bitwise, which is why the MTP window stays there. Status:
**EXISTS**, formalized by the form table; the LDS-shared token tile (ninfer's
T=5..16 kernel) is **DESIGNED** - it trades registers for LDS at m>8, outside
MTP's depth, so it is not implemented.

### 4. `sampler` - selection as device ops after the head (avalon)

avalon emits argmax/top-k as graph ops and drops the logits when only the token
is needed. grim: the head emission chain (`22520a56`) returns per-row argmax ids
without a vocab-wide D2H, and the device greedy verifier exists
(`GRIM_SPEC_GREEDY_DEVICE`). Status: **LANDED**.

### 5. `swizzle` - layout algebra and explicit reduction policy (FlyDSL)

FlyDSL makes LDS layout, swizzle and reduction order explicit, declarable data.
grim's head-side staging (`s_val[8][4]` in the argmax kernel) is too small for
bank conflicts to matter; the technique's real target is the attention
`s_acc[8][260]` staging. Status: **DESIGNED** (attention-side, not head-side).

## Composites

### `best5` - best of the second set

`decision` table -> `ladder` admission -> shared bitwise multi-row read ->
`sampler` emission chain -> `prologue` shortlist. As a grim artifact this is
the current default configuration: `GRIM_Q6K_HEAD_PATH=table` (shared Q6_K
form) + `launch_q6k_head_argmax_for_ab` for ids + `GRIM_MTP_DRAFT_VOCAB` for
the draft shortlist. Status: **COMPOSABLE TODAY** (all parts exist; the
prologue fusion is the only designed piece).

### `best9` - best of both sets

Everything in `best5` plus the first set's winners and its exact primitive:
- measured admission with byte-identity as the only test (radiance),
- the bitwise multi-column contract with per-row reductions (strata),
- fixed grid independent of window width (basalt),
- fused top-k with exact rerank against pristine weights (paiton) - the
  rerank kernel `launch_q6k_rerank_candidates_for_ab` is landed and bitwise,
- the emission chain and form table (C, A).

The one part of `best9` that remains unbuilt is a monotone-bound first stage
(the first set's D): the qh-plane screen was measured at 1/3 top-1 recall, so
the composite uses the exact shared read as its first stage instead of a
screen. Status: **COMPOSABLE**; documented default = `table` + chain.

## Bottom line

Ten engines, one converging design: a single launch over all verify rows, the
weight read shared, each row's reduction its own, and selection fused
downstream. grim now has every bitwise-safe piece of that (shared Q6_K read,
emission chain, form table, exact rerank) and has measured-and-declined the
pieces that did not pay (heuristic screen, monotone bound, LDS token tile at
MTP depth). The one structural gap left is a Q8_1 M-row attention kernel that
is exact at near ties; under the K8V4 default the soak is clean.
