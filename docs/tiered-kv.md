# Tiered KV measurements (Lane M)

Lane M probe results for plans/tiered-kv-split-merge-plan.md. Lane H appends
`## Correctness`; Lane P appends its own section; do not edit those here.

Machine: dual-GPU ROCm box, GPU0 = gfx1200 (bench device), GPU1 = gfx1201
(peer-copy destination ONLY in the A2 probe). RCCL collectives are broken on
this box; peer movement is HIP peer copy only.

All GPU commands serialized under `flock /tmp/grim-gpu.lock` with a timeout;
no bench left running unattended.

Environment at probe time (2026-12-29 ~13:35 CST): owner's `cargo build
--release --bin grim-cli` (LTO rustc, no GPU use) running; both GPUs idle per
`amd-smi list` before the probe; box has 5 recent gpucore dumps in the repo
root from 2026-12-27/28 (three within 3 minutes on 12-28), indicating prior
GPU instability on this machine.

## Baseline (A1: dynamic-KV OOM ignoring GRIM_KV_CACHE_LEN)

NOT MEASURED. Blocked by the GPU wedge incident recorded under `## Thresholds`
below; A1 requires GPU0 decode runs, which are impossible while the KFD/amdgpu
stack is unresponsive (`amd-smi` and `ps` hang enumerating D-state processes).

Method intended (unchanged, re-run after GPU recovery): use the production
entry point `grim-cli run models/Qwen4MoE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-*.gguf
<prompt> --raw --max-tokens N` under `flock /tmp/grim-gpu.lock`, sweep ctx
length upward WITHOUT `GRIM_KV_CACHE_LEN` set, and record peak VRAM
(`amd-smi`) per ctx until OOM. Expected shape: monotonic growth with no cap
hand-off, since the dynamic-KV path never hands pressure to a spill tier.

KV-byte context for the bench model (from models/Qwen4MoE/config.json
text_config): 40 layers, only 10 full-attention layers (`layer_types` every
4th), full-attn KV = 2 kv heads x head_dim 256; linear-attn layers do not use
the paged KV. At f32 storage: 10 x 2 x 256 x 2 (K+V) x 4 B = 40,960 B/token
= 640 KiB per 16-token KV block (`PagedKvCache::BLOCK_SIZE=16`).

## Thresholds (A2: peer BW, page-in latency, minimum-miss threshold)

NOT MEASURED — measurement FAILED mid-probe; no numbers are published. Per
the plan's failure protocol (record the failure, do not fake numbers), the
numbers G needs for D1 defaults are UNAVAILABLE and D1 must fall back to a
constant until A2 is re-run.

Probe: standalone HIP probe at /tmp/lane_m_probe.cpp (source kept out of the
repo), measuring hipMemcpyPeerAsync gfx1200->gfx1201 both directions at
16-KV-block granularity (16 blk = 10 MiB, 160 blk = 100 MiB, 1600 blk = 1 GiB,
3200 blk = 2 GiB), direct-peer vs host-staged fallback, plus pinned/pageable
H2D at 16 blk and an NVMe read+H2D page-in arm. It compiled clean with
hipcc and was launched under `flock /tmp/grim-gpu.lock timeout 300`.

Incident timeline (2026-12-29):
- 13:39 probe started; produced NO output (hipMemcpyPeerAsync at the first
  warmup or earlier never returned).
- 13:48 the probe process (PID 3382215) was still holding /tmp/grim-gpu.lock
  and was killed with SIGKILL; it had been stuck ~9 minutes.
- 13:48 onward `amd-smi list` hangs (no output within 60 s), `ps`/`uptime`
  show load average climbing 18 -> 24.5 on 16 cores, /proc enumeration
  stalls on D-state processes — the amdgpu/KFD stack is wedged. No GPU
  reset was attempted (owner's call).
- Prior art: gpucore.2920405/2921205/2921629 dumps in the repo root dated
  2026-12-28 17:44-17:47 show this box has wedged GPUs before today.

Suspects in the probe to remove before re-run (do NOT re-run as-is):
1. `hipDeviceEnablePeerAccess` then later `hipDeviceDisablePeerAccess(1)`
   mid-process (disable while copies may be in flight is the likely wedge);
2. 2 GiB allocations on both devices up front;
3. output was block-buffered through flock, hiding progress — re-run with
   stderr-unbuffered logging per stage.
Recovery actions required before A2 re-run (owner): check `dmesg` for amdgpu
ring/GC timeouts, kill any D-state processes holding /dev/kfd, or reset the
cards; verify `amd-smi list` responds before anything else touches the GPUs.

Computed minimum-miss threshold default: PENDING A2 (formula:
threshold_miss_bytes = partial_partial_ms_budget x peer_or_host_BW; decision
rule = page in early when miss_bytes / BW < expected partial-attention ms of
the resident arm, else merge later).

## Resident baseline (A3: per-step decode ms, all resident)

NOT MEASURED. Same GPU wedge blocks it. Standard invocation recorded for the
re-run (from scripts/qwen4_ablation_matrix.sh, the production bench harness):

    flock /tmp/grim-gpu.lock env GRIM_MTP=off \
      target/release/grim-cli run \
      models/Qwen4MoE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
      "def binary_search(arr, target):" \
      --raw --max-tokens 64 --temperature 0 --repeat-penalty 1.0 --seed 42

Parsing: "N tokens/sec", "Decode: N ms/token", "N ms/step", "TTFT): N ms"
from the stderr log (same regexes as the ablation script). Target context for
A3: a realistic mid-length ctx (2-4k tokens) with `GRIM_KV_CACHE_LEN` set so
everything stays resident; KV cap provenance = explicit env value recorded in
the re-run ledger line.

Ledger provenance to record on re-run: commit hash, arm (GRIM_MTP=off plain
decode), model path + sha256, ctx, KV cap env, GPU0 serial from amd-smi.

## Correctness (Lane H, C3 outcome gate)

Host-only CPU gates over `grim-memory` / `grim-kvquant`; run via
`cargo test -p grim-memory --test had_a_kv` (10 tests, all green at this
commit). No GPU. Provenance: Lane H fix commits on top of
`77a92ec2c` (scheduler promote actions) / `d3fa9a7bb` (this file's A1-A3).

- Tail boundaries (`tail_boundaries_17_32_33_48`): n = 17, 32, 33, 48 —
  resident + boxed token counts sum to n, no-resident-error certified step
  matches the f64 exact oracle (<= 1e-5 rel per dim), cold tail boxes carry
  exactly the remainder tokens and stay inside a finite certificate.
- Determinism (`certified_step_is_byte_identical_on_repeat_calls`): repeated
  certified steps are byte-identical (f32 LE bytes compared) and plan hashes
  match.
- Certificate-vs-naive-drop (`certified_step_wired_to_plan_and_beats_naive_drop`,
  `outcome_gate_margin_on_dense_fixture`): on the dense fixture (cold tail
  blocks carry the largest logits), zero-drop error beats naive cold-drop with
  a >= 2x margin, and the actual error sits inside the shipped certificate
  `min(E_lin, E_sn)` — assert fires "actual error {err} exceeds certificate
  {bound}" / "margin gate: certified {err} vs naive {naive}" on violation.
- Mutation proof (`mutation_breaks_enclosure_loudly` in grim-kvquant): shrinking
  either outward scale 1000x post-pack trips the invariant checker with
  `MomentError::BoundsViolation` ("moment box: certified enclosure violated");
  `from_bytes` rejects zero-token records (would certify bound = 0 silently)
  and corrupt magic/length/truncation fail loud (`DimMismatch`).
- All-cold steps (`all_cold_step_merges_identity_and_matches_box_only_oracle`,
  `all_cold_step_merges_empty_exact_partial_as_identity`): 0 exact tokens + N
  boxes merges the empty resident partial as the plan §4 identity; output
  equals the box-only oracle exactly and the certificate stays finite and
  positive. Naive cold-drop of everything returns the zero output.
- Non-identity page mapping
  (`certification_survives_non_identity_logical_to_physical`): after
  truncate + pool re-alloc the table is `[0,4,5,3,2,1]`; token counts keyed by
  logical position certify the correct 48 boxed tokens (physical-id indexing
  reads the wrong slot and fails the `boxed_tokens == 48` gate), and the
  certified output still beats naive drop inside the certificate.

## Lane G (fix round: B2 capture gate, D2D-primary peer hops, arena bridge, D2 driver)

- B2 capture gate (`capture_gate_zero_output_replay_is_nonempty_and_deterministic` in
  `device/attention/extend_attention.rs`): the plan clause is "verify captured work is non-empty
  (zero output, replay once) via the host-mocked peer". Real `hipGraph` capture/replay CANNOT be
  exercised host-mocked (graph capture requires a live device context), so this gate covers:
  (a) the captured merge WORK-ITEM LIST is non-empty and deterministic across captures
  (`capture_peer_merge_work_items`: kernel names, grids, blocks, arg words), empty work is refused;
  (b) replay into a ZEROED output through the host f64 merge mirror is non-empty, correct vs Lane
  H's f64 oracle (out <= 1e-6 rel, lse <= 1e-5), and bitwise-identical across replays.
  NOT covered here (deferred to the Phase F ladder, rung F2): real hipGraph capture, stream-level
  replay determinism on device, and live D2D partial bytes.
- D2D-primary default: all three boundary hops in `merge_peer_partial_decode` now go through
  `peer_hop_boundary` (device/attention/peer_arena_bridge.rs): direct `hipMemcpyPeerAsync` D2D by
  default; host bounce only under `GRIM_TIERED_KV_PEER_HOST_BOUNCE=1`. NOTE for follow-up:
  `peer_access::copy_boundary_ordered`'s own default remains `force_host_bounce = true` for its
  other callers, and its `BOUNDARY_PINNED` staging buffer is process-global rather than keyed by
  (ordinal, stream) — keying it is a peer_access.rs follow-up; Lane G's peer hot path no longer
  touches it except in the explicit bounce fallback.
- Arena bridge: `peer_kv_storage_view` builds a non-owning RocmStorage view from a COMMITTED peer
  slot's (device_ptr, ordinal, byte_size); uncommitted receipts are a hard error
  (CommitSlotState must precede use). The `dyn PeerKvArena` adapter is cfg(test) until
  grim-kvtransport becomes a real backend dependency.
- D2 driver: `tiered_step.rs` `run_tiered_attention_step` — resident partial, fixed (tier, index)
  page-in work emission, fixed-order LSE merge, certified residual epilogue for cold groups.
  `TieredStepPlan` locally mirrors grim-scheduler's `TieredAttentionPlan` (scheduler is NOT a
  backend dependency by lane rule; field mapping documented in the module).
- P2 cleanups: `pack_peer_partial` returns Result; side stream cached per (ordinal, consumer
  stream); peer-partial per-call temporaries pooled per device ordinal; mutation gate simplified
  to the out-bits comparison. The scythe lane's test-name note (test is `#[ignore]`, not failing)
  is acknowledged — no code change.
- Wire-convention alignment (grim-kvquant 58e27cf27 follow-up): the certified
  residual epilogue now consumes the virtual partial in the mass-aware
  encoding — wire `(m = 0, l = Z_p RAW MASS)`, total mass `Z = l·exp(m)`,
  `log_z() = m + ln(l)` unconditionally. Host mirror
  `merge_residual_epilogue_f64` computes the virtual weight as
  `w = Z_p * exp(-m_max)` (one exp of the negative exponent, then a multiply —
  the bitwise E2 gate requires the multiplication form). GPU kernel
  `grim_merge_attn_states_residual` mirrors it (`w2 = l * expf(-max)`); the
  empty-virtual sentinel is `l == 0`, with the legacy log-scale sentinels
  (`-inf` / `-1e20` / `<= -1e19`) still accepted as "no residual" for
  backward host compatibility (documented in the kernel source). Mutation
  probe adapted: the probe now corrupts the raw mass slot `l` directly
  (sign flip) and the bitwise gate still detects it.
