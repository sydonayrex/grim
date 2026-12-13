# lm-head kernel paths for the MTP window - 2026-12-10

The Q6_K lm head is the largest weight in the 27B (`248320 x 5120`, 1.04 GB)
and the verify window runs it every step. At m=1 it is the best kernel in the
model (~630 GB/s, at the roofline); at m=2 it used to be exactly 2x because the
window ran the m=1 kernel once per row. This document records the reference
survey, the five path designs, and what is landed.

## Survey of the reference engines

| engine | multi-row head form | bitwise stance |
|---|---|---|
| strata | one launch per head chunk for the whole window; multi-column MMVQ loads each weight block once and applies it to every column; T>=3 and n>=1024 take a tensor-core i8 kernel; Q6_K T>=4 uses a bit-plane argmax head | documented: "every column of a multi-column pass is bitwise the single-column result", "a row's result does not depend on its neighbour" |
| basalt | two-stage `q6k_vhead`: 2-bit proxy over all rows, exact rescoring of rows within a delta of the 64th best; templated over 1..8 columns with one weight read; separate top-1/top-k fused heads | "Row invariance is the contract every kernel in a window keeps": a column's logits do not depend on the other columns; grid size fixed so thresholds do not depend on window width |
| radiance | dedicated `logits_gemm` op issued once over all sampled rows; GGML multi-row form is admitted only when byte-identical to the stock GEMV and >=3% faster | "a row's outputs are the same bits whatever else is in the pass"; the kernel choice must not depend on M |
| paiton | one launch for all M rows; weight tile reused across rows via one `tl.dot`; M padded to a power-of-two tile; fused block-max/argmax; exact top-k rerank against pristine weights | no bitwise claim: argmax-support exactness, validated empirically |

Common shape of the answer in all four: one launch for every verify row, the
weight read shared across rows, and per-row arithmetic that is either proven
bitwise or explicitly qualified.

## The five grim paths

Selected by `GRIM_Q6K_HEAD_PATH` (legacy `GRIM_MTP_WINDOW_MULTI` /
`GRIM_MTP_WINDOW_SHARED` still work). The exactness oracle everywhere is the
m=1 kernel's expression: `sum += d_a*d_b*(sc0*dot0 + sc1*dot1)` with the same
per-row reduction.

### C - measured form table (LANDED, default)

`Q6kHeadPath::Table` admits the shared-read form (`grim_dot4_q6k_q81_gemv_4row_u4_multi`)
where the parity suite attests it. The shared kernel reads each Q6_K
super-block once and keeps a per-row accumulator and reduction.

Gate: `window_shared_head_q81_rows_bitwise_equal_m1` (n=65536, k=5120, m=2,
Q8_1 activations through the real dispatch entry) and
`window_shared_rows_bitwise_equal_m1` (n=256, k=512, m=2,3,4,8).

Bakeoff at the 27B head shape (median of 3, real Q8_1 entry):

| m | per-row | shared | ratio |
|---|---|---|---|
| 1 | 1651.3 us | 1651.3 us | 1.000 |
| 2 | 3287.5 us | 1663.2 us | 1.990 -> **1.007** |
| 4 | 6561.6 us | 1705.6 us | 3.972 -> **1.033** |
| 8 | 13105.1 us | 2630.6 us | 7.933 -> **1.593** |

Mutation check: `GRIM_Q6K_HEAD_PATH=rowwise` restores 1.99, so the gate can
fail. Whole-corpus byte-weighted m2/m1 over the dense GEMV weights: 1.354 ->
1.290.

### A - head emission chain (LANDED)

`grim_q6k_head_shared_argmax` = the shared kernel plus a per-(row, CTA) best
(value, token) staged through LDS, and `grim_head_argmax_merge` reduces the
per-CTA candidates to one (value, token) per row. Entry
`launch_q6k_head_argmax_for_ab`; ties keep the lower token id, matching the
host argmax.

Gate: `head_argmax_chain_matches_host_argmax` (n=4096, k=5120, m=3) - ids and
values must equal the host argmax of the same rows. This is what lets a caller
skip the vocabulary-wide D2H.

### D - bit-plane monotone-bound argmax (DESIGNED, screen measured too weak)

The bound is strictly weaker than B's proxy score, and B's proxy recall was
1/3, so the same shortlist explosion applies with a lower ceiling. The design
is kept for the record:

Stage 1 scores every (row, token) from the qh plane only and keeps a
MONOTONE LOWER BOUND: with `w = 4*qh + wl`, `wl in [0,3]` and a signed int8
activation, `dot >= 4*dot_h + 3*min(0, sum_neg_a)` (and the matching upper
bound); the per-block term is bounded with the sign of `d_a*d_b*sc` folded in.
Stage 2 runs the exact m=1 expression only on tokens whose upper bound beats
the k-th best lower bound. Because the bound is monotone the argmax list has
zero false negatives - the property basalt's heuristic proxy lacks and the
reason this one is admissible for the target verify. Reuses A's candidate
buffer and merge kernel.

### B - coarse screen + exact rerank (MEASURED, screen does not pay)

Stage 1 = `grim_q6k_head_proxy` (qh plane only: 82 of 210 B per super-block,
same per-row expression), stage 2 = `grim_q6k_rerank_candidates` (one warp per
(row, candidate), the m=1 lane mapping and expression).

Measured at n=4096, k=5120, m=3 (`head_proxy_and_exact_rerank`):
- exact rerank: **bitwise** the m=1 GEMV value on every candidate tested (the
  exact argmax plus two random tokens per row) - the stage-2 kernel is exact
  by construction and stays as the reusable list-driven primitive;
- qh-plane proxy **top-1 recall 1/3** - the screen is a weak ranker, so a
  shortlist large enough to be safe would erase the saving. Not wired as a
  speed path. (Real non-random head weights could rank better, but there is
  no evidence here to build on.)

### E - unified (LANDED AS C + A; screen component declined by measurement)

The composition the survey supports: shared weight read with per-row
independent reductions (C), fused candidate emission (A), a monotone-bound
screen before exact rerank (D), and the measured admission table recording
each band's ratio. Today `GRIM_Q6K_HEAD_PATH=unified` runs C's shared form; the
argmax chain is available through its own entry; the bound screen is the part
still missing.

## Closed out

The shared-read form (C) and the emission chain (A) landed with their gates;
the two-stage screens (B, D) were built far enough to measure - exact rerank
proven bitwise, proxy recall measured at 1/3 - and declined on that evidence
rather than shipped as a slower path. E is the C + A composition; its screen
component is the declined part.
