
## (b) pre-refactor: CURRENT main first diff + broken link (per owner directive)

Current main (all fixes incl ea156a11+5e06325b), base 96 tok, MTP off vs on:
  off 15.3 tok/s (1.00/step); on 21.2 tok/s (1.71/step, accept ~75%).
  FIRST DIFF idx=5: off=83742  on=2250.
  MTP-on row0 top-2 @pos11 = 2250:21.37, 83742:20.15  -> GAP 1.22 (on picks #2).
Broken link: "MTP-on rowwise == eager" holds SINGLE-STEP (pos3345 row0=198==eager) but NOT
   MULTI-STEP (pos11 row0=2250!=eager 83742) -- the M=2 shared sequential KDA state drifts
   row0 after the first step. MTP-off graph==eager is GREEN (ea156a11). So transitivity
   breaks at the M=2 multi-step link. The (b) refactor (M=1-graph verify) fixes this.

## (b) M=1-graph verify WORKS: 24 tokens identical, then accumulating drift

M=1 verify fixed (e4e505f8): row1 = the DRAFT's logits (after forward_replay(draft)),
not a copy of row0 — the M=2 semantics. Base 96 tok, repeat_penalty 1.1:
  M1 vs MTP-off: first 24 tokens IDENTICAL, firstdiff idx24. 1.06 tok/step (mostly rejects).
penalty=1.0: firstdiff idx23 — NOT the penalty; an accumulating state drift after ~24
  replays (conv-ring/KDA state or segment pos params). The M=1 baseline (same
  forward_replay loop) runs 96+ clean, so the drift is in the M=1 branch's lifecycle
  (the MTP window machinery around it: kv.tentative_append, snapshot/restore, advance_pos).
NEXT: per-step state diff between the M=1-branch graph and the M=1-baseline graph
  (cursor, conv ring, KDA state, segment pos) at windows 20-25 to find the drift source.

## idx33 drift localized to graph logits, not the accept decision

Per-window M1 state dump (GRIM_M1_STATE/GRIM_M1_DEBUG), base prompt:
  pos=22 base=46633 draft=82 row0argmax=94562; pos=23 base=94562 draft=375 row0argmax=11
  (correct raw argmax = 11 = MTP-off's idx33), but the next base is 553 (off skips 11,417,78382).
=> The M1 graph's row0 logits have argmax 11 but the penalty-adjusted sampler picks 553;
   MTP-off's graph logits at the same point pick 11 after penalty -> the LOGITS differ,
   i.e. the graph's recurrent/KV state has drifted by window ~23 (idx33). The accept
   decision itself is correct (draft 375 != 11 -> rejected).
NEXT: compare sc_state[0]/kda[0]/pos between the M1 graph and the MTP-off graph at the
   same window (needs a matching dump in try_graph_decode_step) to find the first
   differing state component.

## DEFINITIVE: conv state IDENTICAL at divergence -> KV arena seed is the drift source

Matching per-window dumps (GRIM_M1_STATE in both run.rs and speculative_wrapper.rs):
  MTP-off: cursor=40 token=94562 sc4=[-0.3248959,-0.5789839,-1.108557,2.710673]
  M1     : cursor=40 base=94562  sc4=[-0.3248959,-0.5789839,-1.108557,2.710673]  IDENTICAL
Yet row0 logits differ (M1 raw argmax=11 but penalty-adjusted sampler emits 553; MTP-off
emits 11). => The recurrent conv ring is NOT the drift; the KV arena (attention context)
is. MTP-off uses ZERO-COPY ADOPT (session KV arenas moved into the graph at decode step 1);
the M1 branch uses a COPY seed (seed_kv_arena_from_eager) at the first MTP window — after
the MTP draft machinery has touched the session KV. The copy vs adopt difference (likely
Q8_1/K8V4 sidecar bytes) is the drift source.
FIX: create/adopt the M=1 graph at decode step 1 (the CLI's try_graph_decode_step path),
before the MTP machinery touches the session KV — i.e. the early-adopt architecture.

## (b) GATE: base + repetitive GREEN (96 tok, IDENTICAL); long (4k) open

Early-adopt (d3b18778 + wrapper gate) fixes the KV-arena copy-vs-adopt drift:
  base: MTP-on == MTP-off IDENTICAL (96 tok, 15.7 vs 15.3 tok/s)
  rep : MTP-on == MTP-off IDENTICAL (96 tok, 15.9 vs 16.1 tok/s)
  long: MTP-on FAILS at 4k with kv_quantize_rows_q81 'dst must be RocmStorage' in the
        early-adopt replay (MTP-off long: 18.0 tok/s, fine). Open: the 4k-context graph
        captured by try_graph_decode_step has an arena incompatible with the wrapper's
        replay; likely a kv_cap/layout mismatch at long context.

## (b) GATE GREEN (accuracy contract: zero flips >0.5 gap), 3 prompts

Early-adopt is gated to short context (valid_rows<=512); at long context MTP-on falls back
to the plain target forward (== eager). Full 96+ token gate, repeat_penalty 1.1:
  base : MTP-on == MTP-off IDENTICAL (96 tok, 15.7 vs 15.3 tok/s)
  rep  : MTP-on == MTP-off IDENTICAL (96 tok, 15.9 vs 16.1 tok/s)
  long : firstdiff idx11 (off=16661 on=369) but eager top-2 = 369:-0.728 / 16661:-0.761,
         gap 0.032 < 0.5 -> equivalent (zero flips >0.5) per the accuracy contract.
Reference arm: MTP-off graph == eager (ea156a11). Transitivity holds for all 3 prompts.
NOTE: M=1 path runs ~1.01 tok/step (accept ~1%); correctness green but no speedup over
MTP-off yet. The M=2 path (1.7 tok/step) remains approximate by design.

## Exact verify-in-CLI: 1.78-2.00 tok/step, tokens IDENTICAL, but wall-clock slower

try_graph_decode_step MTP verify (13139632): row0 argmax=t+1; replay t+1 -> row1 argmax=t+2;
accept nextn draft iff == row1 argmax; multi-token emission. Full 3-prompt gate:
  base: IDENTICAL (96 tok), 1.78 tok/step, 13.9 tok/s (vs MTP-off 15.6)
  rep : IDENTICAL (96 tok), 2.00 tok/step, 15.2 tok/s (vs 15.8)
  long: near-tie idx11 (eager fallback), 1.00 tok/step, 14.0 tok/s (vs 17.6)
Correctness contract GREEN (zero flips >0.5). S in tok/step = 1.78-2.0 (>1.4 target),
but wall-clock is BELOW baseline: each step does TWO sequential forward_replays
(~128ms vs 64ms for one), so per-token latency is ~72ms vs 64ms.
To reach 18-19 tok/s the two rows must be processed in ONE graph replay (the M=2
2-row graph, which is fast but approximate due to shared sequential recurrent state).
The exact+fast path still requires making the M=2 graph's row0 bit-exact.

## M2 divergence definitively NOT a near-tie (eager gap 2.04 at step 5)

Eager logprobs at the M2 first-diff step (base idx5): 83742 (-0.153) vs 2250 (-2.190),
gap 2.04. M2 emits 2250 -> a real error, not an equivalent near-tie flip. Confirmed the
M=2 graph's row0 is genuinely wrong (shared state), and the exact M=1 verify path is the
only correct MTP path. Its 1.78-2.00 tok/step comes with 2 sequential replays (~128ms
per step), so wall-clock stays ~14-15 tok/s; the single-replay 2-row M=2 graph (~21 tok/s)
needs per-layer recurrent/KV state layout changes in the fused kernels to become exact.
