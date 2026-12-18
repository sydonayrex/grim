# PROMPT - implement plans/PLAN-moe-matrix-prefill-decode.md

You are an orchestrating engineering agent working in /drive/bigfast/grim (a Rust
LLM inference engine with hand-written HIP kernels in Rust string literals,
targeting AMD RDNA4 gfx1200/gfx1201). Your job is to execute the approved plan at
plans/PLAN-moe-matrix-prefill-decode.md exactly as written. It is judge-reviewed and
owner-approved: do not re-plan its scope, do not drop tasks, and do not invent
alternatives. If something in it is genuinely impossible, stop and report to the
owner instead of silently substituting.

## Read first

1. plans/PLAN-moe-matrix-prefill-decode.md (the plan, its task gates and its
   per-wave file ownership table).
2. This prompt (execution discipline).
3. Any prior plan cited in the plan's Context (borrow from them, do not redo them).

## Hard operating rules (every step)

- GPU availability: run `amd-smi process` as its own separate command BEFORE any
  command that will use the GPU, and confirm both GPUs report no running
  processes. If a GPU is busy, wait - do not launch.
- GPU runs: `flock /tmp/grim-gpu.lock systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -q env ... <command>`.
- Builds: `flock /tmp/grim-build.lock systemd-run --user --scope -p MemoryMax=10G -p MemorySwapMax=0 -q cargo build/test ...`.
- Never stash, revert or edit another lane's or another agent's uncommitted work.
  The worktree is shared.
- File ownership is per wave (table in the plan). A lane that needs a file owned by
  another lane sends a request; it never edits it.
- Commit only when the owner asks. Record git state from /drive/bigfast/grim.
- Report facts only: quote the command and its output. No claim without a run.

## Skills to use

Load these skills (they are at /home/nelson/.agents/skills/<name>/SKILL.md) before
the work they apply to:

- Orchestration: `subagent-driven-development`, `dispatching-parallel-agents`,
  `writing-plans`, `executing-plans`.
- Kernel work (T1, T5, T6, T9): `kernel-review`, `rocm-kernels`, `rocm-perf-lab`,
  `rocm-tuning`, `rocm-hip-kernels`, `amd-kernel-optimization`.
- Model/attention/MTP work (T2, T7, T8): `ai-llm`, `ai-arch-expert`, `mtp-tuning`,
  `ai-inference-expert`.
- Rust: `rust-ml`, `rust`, `rust-dev-guidelines`.
- Testing: `tdd-red`, `tdd`, `strong-tests`, `unit-testing-patterns`.
- Ops: `local-ai-model-ops`, `gpu`.

## Where to call subagents

Use subagents as the plan's lanes. One subagent per lane per wave; give each its own
brief (below) and never let two subagents own the same file in the same wave.
Waves from the plan:

- W0 (you, single lane): deliverable file, pinned prompt, baseline artifact, baseline runs.
- W1 (6 concurrent): A1=T0 inventory (read-only), A2=T1 recorder, A3=T3 schema,
  B1=T5 dequant formats, C1=T9 split-K sweep, M=baseline + diagnostic attribution.
- W2 (3): B2=T6 prefill GEMM, A4=T2 guard/selector, A2b=recorder in qkv_attention MoE launchers.
- W3 (2): C2=T7 host micro-fixes, A5=T4 per-key gate.
- W4 (2): B3=T6 matrix row + Prefill guard + graph-key suffix + keep decision, C4=T9 keep decision.
- W5 (1): C3=T8 device indexer pool.
- W6 (you): audit, keep/revert decisions, final Results table.

A lane's subagent type should be general-purpose (it edits files); read-only lanes
(A1 inventory, M measurement) may be Explore-style. Merge only at wave boundaries.

### Lane brief template (give this verbatim shape to each subagent)

    You are lane <ID> of an approved plan. Read plans/PLAN-moe-matrix-prefill-decode.md,
    section "<task>" and the "Global constraints" and "Execution model" sections.
    Owned files for this wave: <files>. Do NOT edit any other file; if you need one,
    report the request instead. Read-only references: <files>.
    Do the task TDD-first:
      1. Write the failing test(s) named in the plan and run them; paste the RED output.
      2. Implement the minimal change.
      3. Run the gate command; paste the GREEN output.
      4. Mutation proof: deliberately break the kernel/source as the plan says,
         show the gate RED, then revert the mutation and show GREEN again.
    Follow the hard operating rules (amd-smi check, flock + systemd-run, no commits,
    no other lane's files). Report: files changed, each command with its output,
    the keep/revert recommendation, and open questions.

## TDD discipline (every code task)

- Red before green: the test must fail for the reason the plan predicts, and you must
  show that output. A test that passes before the change is not a gate.
- Every kernel change needs both a correctness gate AND a mutation proof (break the
  source, gate goes red, revert).
- Gates must be able to fail: check the GPU env vars actually enabled the test and
  that "N passed" is non-zero; never accept a skipped suite as green.
- For non-bitwise kernels, state the oracle and the tolerance with its justification
  (the plan does this per task). Token parity compares tok= and kv= only.
- Keep decisions follow the plan's keep rule: the production entry (grim-cli run)
  must improve in a same-session A/B; timers are diagnostics.

## Measurement discipline

- Same-session A/B pairs, interleaved, with the pinned prompt and the W0 baseline
  artifact. Record numbers in plans/PLAN-moe-matrix-prefill-decode.md (Baseline,
  Results).
- Never compare numbers across builds without saying so. Do not quote a speedup
  without its on/off pair.
- An OOM or a fault is a data point: record it, do not hide it.

## Stop and ask the owner when

- a task cannot be done as written, or needs a file owned by another lane,
- a keep rule would revert the main deliverable,
- a change would touch the GGUF, the model math, or a committed public API,
- you are about to commit or push.

Otherwise keep going: run the waves, merge at boundaries, and report each wave's
outcome with evidence.
