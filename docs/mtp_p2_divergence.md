# MTP p2 divergence (Lane A)

Owner: Lane A. Lane B appends row-parity findings.

Status: OPEN. The MTP-on vs MTP-off greedy comparison has not been run yet.

## Why it is blocked on this machine

1. **Model missing.** The plan's 27B Qwen3.5 GGUF is not on this machine.
   Searched `/drive`, `/home/nelson/.grim/models` and the usual model dirs:
   only `Qwen3.5-9B-Q4_K_M.gguf` and `Qwen3.8-27B-Q4_K_M.gguf` exist. Neither is
   the plan's 27B Qwen3.5 checkpoint, so substituting one would make the
   baseline non-comparable.
2. **`grim-cli` binary does not link in this environment** (pre-existing at the
   base commit, independent of MTP): `undefined symbol: ERR_get_error_all`
   because the linker resolves `-lcrypto` to `/usr/lib/aws-lc/libcrypto.so`,
   which shadows the system OpenSSL. `cargo test -p grim-cli --lib` links and
   runs; the binary and integration-test targets are blocked by the same error.
   Do not "fix" this with Cargo.toml/linker changes in this lane.

## Task 1 baseline capture (BLOCKED)

Required: fixed corpus (8 coding prompts + 4 agentic tool-call transcripts),
ctx buckets 512 / 4096 / 32768, greedy, 256 new tokens, 3 repeats, GPU box,
`flock /tmp/grim-gpu.lock`.

Exact commands to run later:

```bash
GRIM_MTP=off grim bench --mode decode --model <27B-qwen3.5.gguf> --tokens 256 \
  --prompt <p1> ... --prompt <p12> \
  --output benches/baseline/decode_2026-12-09/mtp_off.json
GRIM_MTP=on  grim bench --mode decode --model <27B-qwen3.5.gguf> --tokens 256 \
  --prompt <p1> ... --prompt <p12> \
  --output benches/baseline/decode_2026-12-09/mtp_on.json
```

Expected: speedup S in the owner-measured 1.16-1.31x range and identical
`output_sha256` for off vs on. If the hashes differ, that is the p2 divergence -
carry the record into Task 2.

## Task 2 soak verdict (BLOCKED)

`GRIM_MTP` is read at model load, so the soak is two processes (the harness
cannot load two MTP modes in one process without changing another lane's file).

Exact commands to run later on the GPU box, with the same corpus used for the
Task 1 baseline (add `--eos <id>` for the EOS-in-window prompt, `--repeat-penalty
<rp>` for the penalty case, and a 32k-context `--prompt`):

```bash
# 1) reference arm
GRIM_MTP=off grim parity-soak --model <27B-qwen3.5.gguf> --runs 100 --tokens 256 \
  --prompt <p1> ... --prompt <p12> --write-reference /tmp/ref_soak.jsonl
# 2) candidate arm (same prompts come from the reference file)
GRIM_MTP=on grim parity-soak --model <27B-qwen3.5.gguf> --reference /tmp/ref_soak.jsonl \
  --out soak_divergences.jsonl
```

Summary line: `runs=... divergences=... near_tie=... hard=...`; each mismatch is
one JSON line in `soak_divergences.jsonl`.

## Verdict

PENDING. Reading rule once a soak run exists: `NearTie` -> numeric row variance,
go Task 3/4; `Hard` -> state/rollback bug, bisect with Task 3 step 4.
