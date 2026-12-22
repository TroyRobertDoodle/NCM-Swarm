"""Compare arms of one run directory. Usage: python -m apcr.analyze runs/apcr/<name> [--ref LABEL]

Reports per arm: accuracy (Wilson CI), abstentions, incorrect accepts, mean tokens / calls / model time / wall time;
paired exact McNemar tests against a reference arm (abstention counts as not correct); and the accuracy-vs-mean-tokens
Pareto front. Nothing is hidden: every arm and every pair is printed. Exploratory unless a frozen protocol says otherwise.
"""
import argparse
import json
import math
from pathlib import Path

from .run import summarize


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(d: Path) -> dict:
    out = {}
    for arm in sorted(p for p in d.iterdir() if (p / "raw.jsonl").exists()):
        out[arm.name] = {json.loads(l)["id"]: json.loads(l) for l in (arm / "raw.jsonl").read_text("utf-8").splitlines() if l.strip()}
    return out


def pareto(summ: dict) -> list[str]:
    pts = sorted(summ.items(), key=lambda kv: (kv[1]["mean_tokens"], -kv[1]["accuracy"]))
    front, best = [], -1.0
    for k, s in pts:
        if s["accuracy"] > best:
            front.append(k)
            best = s["accuracy"]
    return front


def report(d: Path, ref: str | None = None) -> dict:
    runs = load(d)
    common = set.intersection(*(set(v) for v in runs.values())) if runs else set()
    summ = {k: summarize([v[i] for i in sorted(common)]) for k, v in runs.items()}
    ref = ref or next(iter(runs), None)
    pairs = {}
    for k, v in runs.items():
        if k == ref:
            continue
        b = sum(1 for i in common if v[i]["correct"] and not runs[ref][i]["correct"])
        c = sum(1 for i in common if runs[ref][i]["correct"] and not v[i]["correct"])
        pairs[f"{k} vs {ref}"] = dict(n=len(common), only_arm=b, only_ref=c, diff_points=100 * (b - c) / len(common) if common else None, mcnemar_p=mcnemar(b, c))
    return dict(n_common=len(common), ref=ref, arms=summ, pairs=pairs, pareto_by_mean_tokens=pareto(summ) if summ else [])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--ref")
    a = ap.parse_args(argv)
    r = report(Path(a.dir), a.ref)
    print(f"tasks in common: {r['n_common']}; reference arm: {r['ref']}")
    print(f"{'arm':28}{'acc':>7}{'ci95':>16}{'abst':>6}{'wrong':>6}{'tok':>8}{'calls':>7}{'model s':>9}{'wall ms':>9}{'p95':>9}")
    for k, s in r["arms"].items():
        ci = f"{100 * s['accuracy_ci95'][0]:.1f}-{100 * s['accuracy_ci95'][1]:.1f}"
        print(f"{k:28}{100 * s['accuracy']:>6.1f}%{ci:>16}{s['abstain']:>6}{s['incorrect_accepts']:>6}{s['mean_tokens']:>8.0f}{s['mean_calls']:>7.2f}"
              f"{s['total_model_s']:>9.1f}{s['mean_wall_ms']:>9.0f}{s['p95_wall_ms']:>9.0f}")
    for k, p in r["pairs"].items():
        print(f"{k}: {p['only_arm']} vs {p['only_ref']} discordant, diff {p['diff_points']:+.1f} pts, McNemar p={p['mcnemar_p']:.3g}")
    print("Pareto front (accuracy vs mean tokens):", " < ".join(r["pareto_by_mean_tokens"]))
    (Path(a.dir) / "analysis.json").write_text(json.dumps(r, indent=1), "utf-8")


if __name__ == "__main__":
    main()
