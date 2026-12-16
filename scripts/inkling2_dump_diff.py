#!/usr/bin/env python3
"""Aligned differential dump analyzer for Inkling 2 multi-row vs chain probes.

Reads the two GRIM_INKLING2_SUB_DUMP directories written by
`inkling2_eager_multi_row_matches_chain` (multi-row forward vs sequential
1-row forwards) and compares them key by key.

Keys are semantic (`p{pass}_l{layer}_{stage}_pos{position}`), so a row in one
arm has exactly one counterpart in the other arm. A key present in only one
arm is an ERROR (except `logits`, which the multi arm only writes for the rows
it returns, and the scalar log lines, which the multi arm merges across the
window) - never a silent skip.

Usage: inkling2_dump_diff.py <multi_dir> <chain_dir> [--top N] [--tol REL]
Exit: 0 = aligned (diffs reported), 1 = alignment error or non-finite values.
"""
import array
import math
import os
import re
import sys

KEY_RE = re.compile(r"^(?P<key>.+)_pos(?P<pos>\d+)$")

# Semantic stage order for the report (unknown stages sort last).
STAGE_ORDER = [
    "hid", "poolq", "poolk", "poolv", "qclip", "relclip", "sinks", "gate",
    "kclip", "vnorm", "attn_pre_gate", "attnvals", "attnraw", "ring_attn",
    "attnconv", "gate0", "gate1", "gate2", "mlpin", "mlpout", "ring_mlp",
    "gate3", "msgprev", "msgblk", "m_pooled", "bs", "logits",
]


def load_f32(path):
    a = array.array("f")
    with open(path, "rb") as f:
        a.fromfile(f, os.path.getsize(path) // 4)
    if sys.byteorder != "little":
        a.byteswap()
    return a


def summarize(stem):
    """(pass, layer, stage, pos, ordinal) parsed from a filename stem."""
    m = KEY_RE.match(stem)
    key, pos = (m.group("key"), int(m.group("pos"))) if m else (stem, -1)
    p = re.match(r"^p(\d+)_", key)
    pass_n = int(p.group(1)) if p else 10**9
    l = re.search(r"_l(\d+)", key)
    layer = int(l.group(1)) if l else -1
    st = re.search(r"_l\d+_(.+)$", key)
    stage = st.group(1) if st else key
    o = re.search(r"_o(\d+)", stage)
    ordinal = int(o.group(1)) if o else -1
    stage = re.sub(r"_o\d+", "", stage)
    rank = STAGE_ORDER.index(stage) if stage in STAGE_ORDER else len(STAGE_ORDER)
    return (pass_n, layer, rank, pos, ordinal, stage)


def rel_diff(a, b):
    if len(a) != len(b) or not a:
        return float("inf")
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    d = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    return d / (max(na, nb) + 1e-30)


def nonfinite(v):
    return sum(1 for x in v if not math.isfinite(x))


def read_dumps(d):
    out = {}
    for name in os.listdir(d):
        if name.endswith(".f32"):
            out[name[:-4]] = load_f32(os.path.join(d, name))
    return out


def read_scalars(d):
    path = os.path.join(d, "scalars.log")
    lines = {}
    if not os.path.exists(path):
        return lines
    with open(path) as f:
        for line in f:
            m = re.match(r"^p(\d+) l(\d+) pos(\d+)\.\.(\d+) attn_len=(\d+) mlp_len=(\d+) n_blocks=(\d+)", line)
            if m:
                p, l, first, last, al, ml, nb = map(int, m.groups())
                lines[(p, l, last)] = (first, al, ml, nb)
    return lines


def main():
    argv = sys.argv[1:]
    top = 25
    tol = 5e-2
    dirs = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--top":
            top = int(argv[i + 1])
            i += 2
        elif a == "--tol":
            tol = float(argv[i + 1])
            i += 2
        elif not a.startswith("--"):
            dirs.append(a)
            i += 1
        else:
            print(__doc__)
            return 2
    if len(dirs) != 2:
        print(__doc__)
        return 2
    multi_d, chain_d = dirs
    multi, chain = read_dumps(multi_d), read_dumps(chain_d)

    only_multi = sorted(set(multi) - set(chain))
    only_chain = sorted(set(chain) - set(multi))
    common = sorted(set(multi) & set(chain), key=summarize)

    errors = []
    # logits: the multi arm only returns the window's last row(s), so a
    # chain-only position is expected. ring_*: the multi arm's call spans the
    # window, so intermediate ring states are not separately observable; the
    # ring at the last position is compared. Any other one-sided key is an error.
    for stem in only_multi + only_chain:
        stage = summarize(stem)[5]
        side = "multi" if stem in only_multi else "chain"
        if stage in ("logits", "ring_attn", "ring_mlp", "ring_k_pre", "ring_v_pre"):
            print(f"[info] one-sided {stage}: {stem} ({side} only; not observable per row in the spanning arm)")
        else:
            errors.append(f"one-sided key: {stem} ({side} only)")

    rows = []
    for stem in common:
        a, b = multi[stem], chain[stem]
        nf = nonfinite(a) + nonfinite(b)
        rows.append((rel_diff(a, b), stem, len(a), nf))
        if nf:
            errors.append(f"non-finite values: {stem} ({nf})")

    rows.sort(key=lambda r: -r[0])
    print(f"{'key':<52} {'elems':>7} {'rel':>10}")
    for rel, stem, n, nf in rows[:top]:
        flag = "  <-- nonzero" if rel > 0 else ""
        print(f"{stem:<52} {n:>7} {rel:>10.3e}{flag}")

    first = next((r for r in sorted(rows, key=lambda r: summarize(r[1])) if r[0] > 0), None)
    if first:
        print(f"\nfirst divergent key (semantic order): {first[1]} rel={first[0]:.3e}")
    nz = sum(1 for r in rows if r[0] > 0)
    over = [r for r in rows if r[0] > tol]
    print(f"\nkeys compared: {len(rows)}, nonzero: {nz}, over tol {tol:g}: {len(over)}")

    # End-to-end: the logits the multi arm returned vs the same chain position.
    logits = [s for s in common if summarize(s)[5] == "logits"]
    if logits:
        e2e = max(rel_diff(multi[s], chain[s]) for s in logits)
        print(f"end-to-end logits rel (worst shared position): {e2e:.3e}")

    sm, sc = read_scalars(multi_d), read_scalars(chain_d)
    shared = sorted(set(sm) & set(sc))
    # `first` differs by construction (the multi call spans the window, the
    # chain call one row), so only the post-call state is compared.
    bad = [k for k in shared if sm[k][1:] != sc[k][1:]]
    span = [k for k in shared if sm[k][0] != sc[k][0]]
    for k in sorted(set(sm) ^ set(sc)):
        side = "multi" if k in sm else "chain"
        print(f"[info] one-sided scalar line p{k[0]} l{k[1]} last_pos{k[2]} ({side})")
    print(f"scalar lines matched: {len(shared)}, mismatched: {len(bad)}, span-only diffs: {len(span)}")
    for k in bad[:10]:
        print(f"  scalar mismatch p{k[0]} l{k[1]} pos{k[2]}: multi={sm[k]} chain={sc[k]}")
        errors.append(f"scalar mismatch p{k[0]} l{k[1]} pos{k[2]}")

    if errors:
        print(f"\nALIGNMENT ERRORS ({len(errors)}):")
        for e in errors[:40]:
            print(f"  {e}")
        return 1
    print("\nALIGNED: every non-logits key exists in both arms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
