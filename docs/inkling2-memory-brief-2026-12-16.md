# Memory brief: expert spill on Inkling 2 mini (2026-12-16)

## Measured on this box (release binary, `.grim` checkpoint, K8V4 KV)
- 2x 16 GB RDNA4 (gfx1201 + gfx1200), 64 GB host.
- Startup banner (`GRIM_VRAM_LAYER_TRACE=1`): free VRAM at config time
  **9216 MB (dev0) + 7936 MB (dev1)** of 16304 MB each -> **~15.6 GB already
  committed across the pair**, i.e. the weights are the dominant resident.
- KV at 4096 tokens: **56.0 MB per card (112 MB total)**, K8V4. The dynamic-KV
  probe found **14,986 MB** min free (safety floor 512 MB); split 32/32 layers.
- Eager decode of the same model: 58-60 ms/token (~17 tok/s, ~211 GB/s GEMV).
- The **graph verify path** then failed at load: "expert bank upload FAILED -
  128 experts host-resident" on every layer, and the multi-row eager forward
  panicked. So graph-path allocations push the expert banks out of VRAM even
  though plain decode fits.

## What grim does today (verified in code)
- No heat ledger, no pinned expert host pool, no KV <-> expert lending (an
  `ElasticSlabPool` exists but nothing lends KV to experts).
- Inkling experts live in plain host `RawTensor` bytes; the only pinned pool is
  P2P staging. `GRIM_MOE_CACHE_CAP` belongs to the generic `ExpertOffload`,
  which Inkling never constructs.
- What exists is `TieredExpertConfig` slot counts plus a global managed-memory
  budget, and the graph path's own capture arena/pool on top.

## M0 first measurement (2-row graph verify run, both cards sampled at 200 ms)
- After load (graph pre-alloc line): GPU0 7219 MiB free, GPU1 9765 MiB free
  -> ~15.6 GB used of 32.6 GB.
- Peak during capture/replay: GPU0 10,393 MiB used, GPU1 7,227 MiB used
  -> ~17.6 GB used, ~15 GB still free.
- Graph-path delta over post-load: ~+2.0 GB (GPU0 +1.3 GB, GPU1 +0.7 GB).
- No expert-upload failure in this run: the earlier "128 experts host-resident"
  storm was VRAM contention from another process, not the graph pool.
- Same run, decision parity: last row exact (rel 0.0, argmax equal); anchor row
  rel 2.14e-1 with an argmax FLIP (graph 149884 vs eager 13, margin 0.64).

## What the three engines do (file:line in their checkouts)
**strata**
- precheck + shrink-retry instead of failing the upload (`expert_cache.cpp:625-638`,
  `generate.cpp:10996-11058`)
- LFU-decay swap policy with min-gain, victim pinning, small-cache damping
  (`generate.cpp:17416-17425`, `low_vram_rules.hpp:7-11`)
- explicit pinned host mirror with a RAM/commit budget clamp (`expert_source.cpp:4105-4189`)
- release the page cache of VRAM-resident experts (`expert_source.cpp:3027-3096`)
- elastic segmented cache: 44 -> 33 tok/s when 4.3 GiB is given back (`docs/VRAM_ELASTIC.md:11`)

**basalt**
- one VRAM/RAM ledger with a hard overcommit refusal that names free MiB
  (`expert_tier.cpp:2363-2379`)
- non-evicting, double-buffered staging scratch sized from post-slot headroom
  (`expert_tier.cpp:750-807`)
- pin-tracking overhead counted in the budget (`ram_load.hpp:88-92`)
- VMM segmented arena: stable addresses while VRAM backing moves (`vmm.hpp:1-5`,
  `expert_cache.cpp:148-181`); elastic KV borrows expert slots (`kv_pool.hpp:17-23`)

**radiance**
- explicit tier-vs-execution-site separation; the planner assigns expert tiers
  (`planner.cpp:730-909`)
- statics off the top, then ONE explicit expert-vs-KV trade (`vram_budget.cpp:256-317`)
- mapped+pinned host pool owned by the mover (`mover.h:8-10`, `pools.cpp:222-227`)
- LFU heat with hysteresis (`heat.h:40-92`), move budget 64 swaps/step (`planner.h:160-187`)
- `starved_slab` vs `starved_pool` counters distinguish "no VRAM slot" from "no host
  slot" (`mover.cpp:1591-1612`); KV streaming with a host-authoritative mirror
  (`docs/KV-STREAMING.md:271-304`)

## Common thread
None of them infers placement from instantaneous free VRAM. Each keeps an explicit
ledger, reserves statics first, makes ONE explicit trade (experts vs KV), and either
refuses or shrinks deterministically; each keeps a mapped-pinned host pool and an
eviction policy with a min-gain rule.

## Proposed grim work (ranked)
1. **One explicit VRAM ledger** (statics, graph/capture pool, KV, expert slots, scratch)
   with an overcommit refusal that names the numbers. This is what would have named the
   graph-path overflow instead of a per-layer warning.
2. **Precheck + shrink-retry** for the expert upload, especially on the graph path
   (the path that actually fails).
3. **Charge the graph capture buffers explicitly** and make them elastic or reuse the
   decode pool.
4. **Mapped-pinned host pool** with a budget clamp and pin-overhead accounting.
5. **Eviction policy**: keep the heat ledger but align it with LFU-decay + min-gain +
   pinning.
6. **KV <-> expert lending** already exists (elastic slab); extend it to the graph path.

## Open questions to verify in code
- What does the graph capture pool reserve per card on the verify path? (The ledger
  answers this.)
- How does the expert cache cap (default 8) interact with the 128-expert-per-layer banks?
