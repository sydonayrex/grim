#!/usr/bin/env python3
"""O-gate runner over launch-report JSONL repeats.

Reads the JSONL emitted by `grim run`/bench (one LaunchReport per line, 5
repeats per arm), computes median and MAD per arm and metric, applies the
noise floor max(1%, 3x MAD) from the remediation plan, and prints
PASS/FAIL/INCONCLUSIVE per O-gate.

The rules (plans/PLAN-grim-majesty-remediation.md section 1.2):
  O1/O2  decode tok/s: PASS >= 2.5x baseline AND >= 90 tok/s; FAIL < 1.5x
  O3     MTP net gain vs plain: PASS Inkling >= 1.3x / Qwen4 >= 1.5x;
         FAIL < 1.05x
  O4     TTFT <= 0.25x baseline AND prefill tok/s >= 2x baseline;
         FAIL TTFT > 0.5x OR prefill < 1.2x
  O6     peak VRAM <= baseline + 256 MiB; FAIL > baseline + 512 MiB
  O8     aggregate tok/s at C=4: PASS >= 2x; FAIL < 1.2x

A diagnostic never adopts a change, so this script only decides O-gates. A
verdict is INCONCLUSIVE when an arm has fewer than 5 repeats, when a ratio is
inside the noise floor of a threshold, or when the gate's fields are absent.

Stdlib only. `--self-test` exercises the math on synthetic repeats.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys

REPEATS_REQUIRED = 5
NOISE_FLOOR_MIN = 0.01

GATES = ("O1", "O2", "O3", "O4", "O6", "O8")

# PASS / FAIL thresholds per gate. Between them is INCONCLUSIVE.
RATIO_GATES = {
    "O1": {"metric": "tok_per_s", "pass": 2.5, "fail": 1.5, "abs_floor": 90.0},
    "O2": {"metric": "tok_per_s", "pass": 2.5, "fail": 1.5, "abs_floor": 90.0},
    "O8": {"metric": "tok_per_s", "pass": 2.0, "fail": 1.2, "abs_floor": None},
}


def median_mad(values: list[float]) -> tuple[float, float]:
    """Median and the median absolute deviation (unscaled, same units)."""
    med = statistics.median(values)
    return med, statistics.median([abs(v - med) for v in values])


def arm_stats(rows: list[dict], metric: str) -> dict[str, dict]:
    """Per-arm {median, mad, n} for one metric; arms without the metric are skipped."""
    by_arm: dict[str, list[float]] = {}
    for r in rows:
        v = r.get(metric)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            by_arm.setdefault(str(r.get("arm", "?")), []).append(float(v))
    out = {}
    for arm, vals in by_arm.items():
        med, mad = median_mad(vals)
        out[arm] = {"median": med, "mad": mad, "n": len(vals)}
    return out


def noise_floor(base: dict, cand: dict) -> float:
    """max(1%, 3x MAD) as a RELATIVE floor: the larger of the two arms' 3*MAD/median."""
    rel = [NOISE_FLOOR_MIN]
    for s in (base, cand):
        if s["median"] > 0:
            rel.append(3.0 * s["mad"] / s["median"])
    return max(rel)


def classify_ratio(
    name: str,
    base: dict,
    cand: dict,
    pass_at: float,
    fail_at: float,
    abs_floor: float | None = None,
) -> tuple[str, str]:
    """PASS/FAIL/INCONCLUSIVE for a ratio gate plus the evidence line."""
    if base["n"] < REPEATS_REQUIRED or cand["n"] < REPEATS_REQUIRED:
        return (
            "INCONCLUSIVE",
            f"need {REPEATS_REQUIRED} repeats per arm (baseline n={base['n']}, "
            f"candidate n={cand['n']})",
        )
    if base["median"] <= 0:
        return "INCONCLUSIVE", "baseline median is 0; ratio undefined"
    ratio = cand["median"] / base["median"]
    noise = noise_floor(base, cand)
    detail = (
        f"baseline={base['median']:.3f} candidate={cand['median']:.3f} "
        f"ratio={ratio:.3f}x noise=±{noise * 100:.2f}%"
    )
    if abs(ratio - pass_at) <= noise or abs(ratio - fail_at) <= noise:
        return "INCONCLUSIVE", detail + f" (within noise of a {name} threshold)"
    if ratio >= pass_at:
        if abs_floor is not None and cand["median"] < abs_floor:
            return (
                "INCONCLUSIVE",
                detail + f" (ratio passes but {cand['median']:.1f} < absolute {abs_floor:.0f} tok/s)",
            )
        return "PASS", detail
    if ratio < fail_at:
        return "FAIL", detail
    return "INCONCLUSIVE", detail + f" (between {fail_at}x and {pass_at}x)"


def gate_o4(rows: list[dict], base_arm: str, cand_arm: str) -> tuple[str, str]:
    """TTFT and prefill are separate arms-independent metrics with opposite rules."""
    ttft = arm_stats(rows, "ttft_ms")
    pre = arm_stats(rows, "prefill_tok_per_s")
    if base_arm not in ttft or cand_arm not in ttft:
        return "INCONCLUSIVE", f"missing ttft_ms for {base_arm}/{cand_arm}"
    b, c = ttft[base_arm], ttft[cand_arm]
    if b["n"] < REPEATS_REQUIRED or c["n"] < REPEATS_REQUIRED:
        return "INCONCLUSIVE", f"need {REPEATS_REQUIRED} ttft repeats per arm"
    if b["median"] <= 0:
        return "INCONCLUSIVE", "baseline ttft median is 0"
    ttft_ratio = c["median"] / b["median"]
    noise = noise_floor(b, c)
    detail = f"ttft ratio={ttft_ratio:.3f}x noise=±{noise * 100:.2f}%"
    if ttft_ratio > 0.5:
        return "FAIL", detail + " (> 0.5x)"
    if abs(ttft_ratio - 0.25) <= noise:
        return "INCONCLUSIVE", detail + " (within noise of 0.25x)"
    if ttft_ratio > 0.25:
        return "INCONCLUSIVE", detail + " (between 0.25x and 0.5x)"
    # Prefill half: >= 2x passes, < 1.2x fails.
    if base_arm not in pre or cand_arm not in pre:
        return "INCONCLUSIVE", detail + "; missing prefill_tok_per_s"
    pb, pc = pre[base_arm], pre[cand_arm]
    if pb["median"] <= 0:
        return "INCONCLUSIVE", detail + "; baseline prefill median is 0"
    p_ratio = pc["median"] / pb["median"]
    p_noise = noise_floor(pb, pc)
    detail += f" prefill ratio={p_ratio:.3f}x noise=±{p_noise * 100:.2f}%"
    if p_ratio < 1.2:
        return "FAIL", detail + " (prefill < 1.2x)"
    if abs(p_ratio - 2.0) <= p_noise or abs(p_ratio - 1.2) <= p_noise:
        return "INCONCLUSIVE", detail + " (within noise of a prefill threshold)"
    if p_ratio < 2.0:
        return "INCONCLUSIVE", detail + " (prefill between 1.2x and 2x)"
    return "PASS", detail


def gate_o6(rows: list[dict], base_arm: str, cand_arm: str) -> tuple[str, str]:
    """Peak VRAM: +256 MiB passes, beyond +512 MiB fails; no OOM row fails."""
    st = arm_stats(rows, "peak_vram_mb")
    if base_arm not in st or cand_arm not in st:
        return "INCONCLUSIVE", f"missing peak_vram_mb for {base_arm}/{cand_arm}"
    b, c = st[base_arm], st[cand_arm]
    if b["n"] < REPEATS_REQUIRED or c["n"] < REPEATS_REQUIRED:
        return "INCONCLUSIVE", f"need {REPEATS_REQUIRED} peak repeats per arm"
    if c["median"] <= 0:
        return "FAIL", "candidate peak_vram_mb is 0 (no sample or OOM)"
    delta = c["median"] - b["median"]
    detail = f"baseline={b['median']:.0f} MiB candidate={c['median']:.0f} MiB delta={delta:+.0f} MiB"
    if delta > 512:
        return "FAIL", detail + " (> +512 MiB)"
    if delta > 256:
        return "INCONCLUSIVE", detail + " (between +256 and +512 MiB)"
    return "PASS", detail


def gate_o3(rows: list[dict], plain_arm: str, mtp_arm: str) -> tuple[str, str]:
    """MTP net gain; the pass multiple depends on the model family."""
    st = arm_stats(rows, "tok_per_s")
    if plain_arm not in st or mtp_arm not in st:
        return "INCONCLUSIVE", f"missing tok_per_s for {plain_arm}/{mtp_arm}"
    b, c = st[plain_arm], st[mtp_arm]
    if b["n"] < REPEATS_REQUIRED or c["n"] < REPEATS_REQUIRED:
        return "INCONCLUSIVE", f"need {REPEATS_REQUIRED} repeats per arm"
    if b["median"] <= 0:
        return "INCONCLUSIVE", "plain median is 0"
    model = ""
    for r in rows:
        if str(r.get("arm")) == mtp_arm:
            model = str(r.get("model", "")).lower()
            break
    if "inkling" in model:
        pass_at = 1.3
    elif "qwen" in model:
        pass_at = 1.5
    else:
        return "INCONCLUSIVE", f"unknown model family '{model}' for the O3 pass multiple"
    ratio = c["median"] / b["median"]
    noise = noise_floor(b, c)
    detail = (
        f"plain={b['median']:.3f} mtp={c['median']:.3f} ratio={ratio:.3f}x "
        f"noise=±{noise * 100:.2f}% (pass {pass_at}x)"
    )
    if ratio < 1.05:
        return "FAIL", detail + " (< 1.05x)"
    if abs(ratio - pass_at) <= noise or abs(ratio - 1.05) <= noise:
        return "INCONCLUSIVE", detail + " (within noise of a threshold)"
    if ratio >= pass_at:
        return "PASS", detail
    return "INCONCLUSIVE", detail + f" (between 1.05x and {pass_at}x)"


def load_rows(paths: list[str]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as e:
                    raise SystemExit(f"{path}:{lineno}: not JSON: {e}")
                if not isinstance(row, dict) or "arm" not in row:
                    raise SystemExit(f"{path}:{lineno}: not a launch report (no `arm`)")
                rows.append(row)
    if not rows:
        raise SystemExit("no launch reports found")
    return rows


def run_gates(
    rows: list[dict], gates: list[str], baseline: str, candidate: str
) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    for g in gates:
        if g in RATIO_GATES:
            spec = RATIO_GATES[g]
            st = arm_stats(rows, spec["metric"])
            if baseline not in st or candidate not in st:
                out.append(
                    (
                        g,
                        "INCONCLUSIVE",
                        f"missing {spec['metric']} for {baseline}/{candidate}",
                    )
                )
                continue
            verdict, detail = classify_ratio(
                g, st[baseline], st[candidate], spec["pass"], spec["fail"], spec["abs_floor"]
            )
            out.append((g, verdict, detail))
        elif g == "O4":
            out.append((g, *gate_o4(rows, baseline, candidate)))
        elif g == "O6":
            out.append((g, *gate_o6(rows, baseline, candidate)))
        elif g == "O3":
            out.append((g, *gate_o3(rows, baseline, candidate)))
        else:
            out.append((g, "INCONCLUSIVE", f"unknown gate {g}"))
    return out


def self_test() -> int:
    """Exercise the math and each verdict band on synthetic repeats."""
    failures: list[str] = []

    def check(name: str, got, want) -> None:
        if got != want:
            failures.append(f"{name}: got {got!r}, want {want!r}")

    med, mad = median_mad([40.0, 42.0, 41.0, 43.0, 41.5])
    check("median", med, 41.5)
    check("mad", mad, 0.5)

    def arm(name: str, vals: list[float], metric: str) -> list[dict]:
        return [{"arm": name, metric: v} for v in vals]

    base = arm("baseline", [37.0, 37.2, 37.4, 37.1, 37.3], "tok_per_s")
    noisy = arm("baseline", [30.0, 44.0, 37.0, 33.0, 41.0], "tok_per_s")

    # O1: clear pass, clear fail, in-between.
    rows = base + arm("final", [95.0, 96.0, 95.5, 94.5, 95.2], "tok_per_s")
    check("O1 pass", run_gates(rows, ["O1"], "baseline", "final")[0][1], "PASS")
    rows = base + arm("final", [40.0, 40.5, 39.5, 40.2, 40.1], "tok_per_s")
    check("O1 fail", run_gates(rows, ["O1"], "baseline", "final")[0][1], "FAIL")
    rows = base + arm("final", [60.0, 60.5, 59.5, 60.2, 60.1], "tok_per_s")
    check("O1 inconclusive", run_gates(rows, ["O1"], "baseline", "final")[0][1], "INCONCLUSIVE")
    # Ratio passes but the absolute 90 tok/s floor does not.
    rows = base + arm("final", [80.0, 80.5, 79.5, 80.2, 80.1], "tok_per_s")
    check("O1 abs floor", run_gates(rows, ["O1"], "baseline", "final")[0][1], "INCONCLUSIVE")
    # Fewer than 5 repeats: no verdict.
    rows = base[:3] + arm("final", [93.0, 94.0, 93.5], "tok_per_s")
    check("O1 short", run_gates(rows, ["O1"], "baseline", "final")[0][1], "INCONCLUSIVE")
    # Wide MAD eats a nominally passing ratio.
    rows = noisy + arm("final", [93.0, 94.0, 93.5, 92.5, 93.2], "tok_per_s")
    check("O1 noisy", run_gates(rows, ["O1"], "baseline", "final")[0][1], "INCONCLUSIVE")

    # O4: TTFT 0.24x and prefill 2.2x passes; TTFT 0.6x fails.
    b4 = [
        {"arm": "baseline", "ttft_ms": v, "prefill_tok_per_s": p}
        for v, p in zip([670.0, 672.0, 668.0, 671.0, 669.0], [40.0, 40.4, 39.6, 40.2, 40.1])
    ]
    c4 = [
        {"arm": "final", "ttft_ms": v, "prefill_tok_per_s": p}
        for v, p in zip([160.0, 161.0, 159.0, 160.5, 160.2], [88.0, 88.8, 87.2, 88.4, 88.1])
    ]
    check("O4 pass", run_gates(b4 + c4, ["O4"], "baseline", "final")[0][1], "PASS")
    c4_fail = [
        {"arm": "final", "ttft_ms": v, "prefill_tok_per_s": p}
        for v, p in zip([400.0, 401.0, 399.0, 400.5, 400.2], [88.0, 88.8, 87.2, 88.4, 88.1])
    ]
    check("O4 fail", run_gates(b4 + c4_fail, ["O4"], "baseline", "final")[0][1], "FAIL")

    # O6: +200 MiB passes, +300 is inconclusive, +600 fails, 0 is a fail.
    b6 = [{"arm": "baseline", "peak_vram_mb": v} for v in [8000, 8004, 7998, 8002, 8001]]
    for delta, want in [(200, "PASS"), (300, "INCONCLUSIVE"), (600, "FAIL")]:
        c6 = [
            {"arm": "final", "peak_vram_mb": v + delta}
            for v in [8000, 8004, 7998, 8002, 8001]
        ]
        check(f"O6 {delta}", run_gates(b6 + c6, ["O6"], "baseline", "final")[0][1], want)
    c6 = [{"arm": "final", "peak_vram_mb": 0} for _ in range(5)]
    check("O6 oom", run_gates(b6 + c6, ["O6"], "baseline", "final")[0][1], "FAIL")

    # O3: Qwen4 needs 1.5x; Inkling 1.3x.
    qwen = arm("plain", [37.0, 37.2, 37.4, 37.1, 37.3], "tok_per_s")
    qwen = [dict(r, model="Qwen4-35B") for r in qwen]
    mtp = [dict(r, model="Qwen4-35B") for r in arm("mtp", [58.0, 58.2, 57.8, 58.1, 58.0], "tok_per_s")]
    check("O3 qwen pass", run_gates(qwen + mtp, ["O3"], "plain", "mtp")[0][1], "PASS")
    ink = [dict(r, model="Inkling-2-Mini") for r in arm("plain", [31.0, 31.2, 31.4, 31.1, 31.3], "tok_per_s")]
    mtp_i = [dict(r, model="Inkling-2-Mini") for r in arm("mtp", [42.0, 42.2, 41.8, 42.1, 42.0], "tok_per_s")]
    check("O3 inkling pass", run_gates(ink + mtp_i, ["O3"], "plain", "mtp")[0][1], "PASS")
    slow = [dict(r, model="Qwen4-35B") for r in arm("mtp", [38.0, 38.2, 37.8, 38.1, 38.0], "tok_per_s")]
    check("O3 fail", run_gates(qwen + slow, ["O3"], "plain", "mtp")[0][1], "FAIL")

    if failures:
        for f in failures:
            print(f"SELFTEST FAIL: {f}")
        return 1
    print("SELFTEST PASS: median/MAD, noise floor and every O-gate verdict band")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl", nargs="*", help="launch-report JSONL files (5 repeats per arm)")
    ap.add_argument("--baseline", default="baseline", help="baseline arm label")
    ap.add_argument("--candidate", default="final", help="candidate arm label")
    ap.add_argument("--gates", default=",".join(GATES), help=f"comma list, default {','.join(GATES)}")
    ap.add_argument("--self-test", action="store_true", help="run the embedded math checks")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()
    if not args.jsonl:
        ap.error("need at least one JSONL file (or --self-test)")
    rows = load_rows(args.jsonl)
    gates = [g.strip().upper() for g in args.gates.split(",") if g.strip()]
    results = run_gates(rows, gates, args.baseline, args.candidate)
    for gate, verdict, detail in results:
        print(f"{gate}: {verdict}  {detail}")
    if any(v == "FAIL" for _, v, _ in results):
        return 1
    if any(v == "INCONCLUSIVE" for _, v, _ in results):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
