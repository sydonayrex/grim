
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
