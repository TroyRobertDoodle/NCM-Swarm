"""Coordination diagnostics for one run directory. Usage: python -m apcr.coordination_analysis runs/apcr/<name>

Reads the scored raw.jsonl rows written by apcr.run (gold is used here, after the strategies finished; never inside one).
  equal_budget       where each arm's mean tokens fall on the self-consistency (SC) cost curve: the SC n of equal
                     cost and the interpolated SC accuracy there (arms are only comparable at equal cost)
  error_correlation  phi correlation of initial-round worker errors across tasks (correlated errors limit voting)
  minority_override  tasks where a correct answer was proposed in the initial round but was not its plurality answer,
                     and how often the final answer was nevertheless wrong (overridden) or right (rescued)
  marginal_workers   plurality accuracy of the first k initial-round workers, k = 1..K, and each added worker's gain
"Initial round" = candidates labelled '*.r0' (apcr.multi_agent), else APCR's first-round width, else all candidates.
Exploratory diagnostics, not significance tests. Writes coordination.json next to the arms.
"""
import json
import math
import re
import sys
from pathlib import Path

from .analyze import load
from .safe_math import parse_number

_ROUND = re.compile(r"\.r(\d+)$")


def norm(x):
    """Comparable form of a stored answer: an exact number when it parses as one, else the stripped string."""
    if x is None:
        return None
    v = parse_number(str(x))
    return v if v is not None else str(x).strip()


def plurality(answers):
    """Most frequent non-None answer; ties go to the earliest first appearance (as strategies._vote)."""
    tally, order = {}, {}
    for i, a in enumerate(answers):
        if a is not None:
            tally[a] = tally.get(a, 0) + 1
            order.setdefault(a, i)
    return min(tally, key=lambda a: (-tally[a], order[a])) if tally else None


def initial(row) -> list[dict]:
    cands = row.get("candidates") or []
    tagged = [c for c in cands if _ROUND.search(c.get("worker", ""))]
    if tagged:
        return [c for c in tagged if _ROUND.search(c["worker"]).group(1) == "0"]
    dec = row.get("decisions") or []
    if dec and isinstance(dec[0], dict) and "workers" in dec[0]:
        return cands[:dec[0]["workers"]]
    return cands


def _hit(answers, gold) -> bool:
    return gold is not None and plurality(answers) == gold


def minority_override(rows) -> dict:
    n_min, over_ids = 0, []
    for r in rows:
        g, answers = norm(r["gold"]), [norm(c.get("answer")) for c in initial(r)]
        if g is None or g not in answers or plurality(answers) == g:
            continue
        n_min += 1
        if not r["correct"]:
            over_ids.append(r["id"])
    return dict(tasks=len(rows), correct_minority=n_min, overridden=len(over_ids), rescued=n_min - len(over_ids),
                override_rate=len(over_ids) / n_min if n_min else None, overridden_ids=over_ids)


def phi(xs, ys):
    n11 = sum(x and y for x, y in zip(xs, ys))
    n10 = sum(x and not y for x, y in zip(xs, ys))
    n01 = sum(y and not x for x, y in zip(xs, ys))
    n00 = len(xs) - n11 - n10 - n01
    den = math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    return (n11 * n00 - n10 * n01) / den if den else None


def error_correlation(rows) -> dict:
    """Error = initial-round answer != gold (no answer counts as an error). Slots are worker labels minus the round tag."""
    slots = {}
    for r in rows:
        g = norm(r["gold"])
        for c in initial(r):
            slots.setdefault(_ROUND.sub("", c.get("worker", "")), {})[r["id"]] = norm(c.get("answer")) != g
    names, pairs = sorted(slots), {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ids = sorted(slots[a].keys() & slots[b].keys())
            pairs[f"{a}~{b}"] = dict(n=len(ids), phi=phi([slots[a][t] for t in ids], [slots[b][t] for t in ids]))
    vals = [p["phi"] for p in pairs.values() if p["phi"] is not None]
    return dict(error_rate={k: sum(v.values()) / len(v) for k, v in slots.items()}, pairs=pairs,
                mean_phi=sum(vals) / len(vals) if vals else None)


def marginal_workers(rows) -> list[dict]:
    """Uses only tasks with the full initial width K, so every k is measured on the same tasks.
    shortcut: prefixes in stored (seed) order, not averaged over subsets; average over permutations if the curve looks order-sensitive."""
    pools = [(norm(r["gold"]), [norm(c.get("answer")) for c in initial(r)]) for r in rows]
    K = max((len(p) for _, p in pools), default=0)
    full = [(g, p) for g, p in pools if len(p) == K]
    out = []
    for k in range(1, K + 1):
        acc = sum(_hit(p[:k], g) for g, p in full) / len(full)
        out.append(dict(k=k, n=len(full), accuracy=acc, marginal=None if k == 1 else acc - out[-1]["accuracy"]))
    return out


def sc_points(rows) -> list[dict]:
    """SC cost curve from one independent-sampling arm by prefixes: for k = 1..n, the plurality accuracy of the first k
    samples and the mean tokens of the first k calls (events are in call order; with concurrency > 1 that is completion
    order, so per-k tokens are approximate)."""
    n = min((len(r["candidates"]) for r in rows), default=0)
    pts = []
    for k in range(1, n + 1):
        acc = sum(_hit([norm(c.get("answer")) for c in r["candidates"][:k]], norm(r["gold"])) for r in rows) / len(rows)
        tok = sum(sum(e["prompt_tokens"] + e["completion_tokens"] for e in r["events"][:k]) for r in rows) / len(rows)
        pts.append(dict(n=k, mean_tokens=tok, accuracy=acc))
    return pts


def match_one(t: float, pts: list[dict], tol: float = 0.10) -> dict:
    """Approximate mean-token matching rule (stated in APCR-L1, applied in this order):
    1. curve points within `tol` (relative) of t, end points included: the nearest one (ties -> smaller n);
    2. else, t strictly between two curve points: linear interpolation in mean tokens between the bracketing points;
    3. else unmatched (never extrapolated)."""
    pts = sorted(pts, key=lambda p: p["mean_tokens"])
    near = [p for p in pts if abs(p["mean_tokens"] - t) <= tol * t]
    if near:
        p = min(near, key=lambda p: (abs(p["mean_tokens"] - t), p["n"]))
        return dict(rule="within_tolerance", sc_n=p["n"], sc_accuracy=p["accuracy"])
    for a, b in zip(pts, pts[1:]):
        if a["mean_tokens"] < t < b["mean_tokens"]:
            f = (t - a["mean_tokens"]) / (b["mean_tokens"] - a["mean_tokens"])
            return dict(rule="interpolated", sc_n=a["n"] + f * (b["n"] - a["n"]), sc_accuracy=a["accuracy"] + f * (b["accuracy"] - a["accuracy"]))
    return dict(rule="unmatched", sc_n=None, sc_accuracy=None)


def match_equal_budget(arms: dict, sc: list[dict], tol: float = 0.10) -> dict:
    """arms: {label: {mean_tokens, accuracy}}; sc: [{n, mean_tokens, accuracy}] (fixed-n SC points only)."""
    out = {}
    for label, s in arms.items():
        t = s["mean_tokens"]
        m = match_one(t, sc, tol) if sc else dict(rule="unmatched", sc_n=None, sc_accuracy=None)
        res = dict(mean_tokens=t, accuracy=s.get("accuracy"), in_range=m["rule"] != "unmatched", **m,
                   nearest_sc_n=min(sc, key=lambda p: abs(p["mean_tokens"] - t))["n"] if sc else None)
        res["delta_vs_sc"] = res["accuracy"] - m["sc_accuracy"] if m["sc_accuracy"] is not None and res["accuracy"] is not None else None
        out[label] = res
    return out


def bootstrap_vs_sc(arm_rows: list, sc_rows: list, reps: int = 2000, seed: int = 20261216, tol: float = 0.10) -> dict:
    """Paired bootstrap over tasks of (arm accuracy - matched SC accuracy). Arm and SC rows must cover the same task ids.
    Every resample rebuilds the SC prefix curve and re-applies the matching rule, so interpolation uncertainty is included.
    Resamples where the arm is unmatched are counted and excluded from the interval."""
    import random
    by = {r["id"]: r for r in sc_rows}
    pairs = [(r, by[r["id"]]) for r in arm_rows if r["id"] in by]
    rng = random.Random(seed)
    deltas, unmatched = [], 0
    for _ in range(reps):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        a = [x for x, _ in sample]
        t = sum(r["cost"]["tokens"] for r in a) / len(a)
        m = match_one(t, sc_points([y for _, y in sample]), tol)
        if m["sc_accuracy"] is None:
            unmatched += 1
            continue
        deltas.append(sum(r["correct"] for r in a) / len(a) - m["sc_accuracy"])
    deltas.sort()
    q = lambda p: deltas[min(len(deltas) - 1, int(p * len(deltas)))] if deltas else None  # noqa: E731
    return dict(reps=reps, unmatched_resamples=unmatched, delta_ci95=[q(0.025), q(0.975)], delta_median=q(0.5))


def _protocol_arm(d: Path, label: str) -> dict:
    pf = d / label / "protocol.json"
    return json.loads(pf.read_text("utf-8"))["arm"] if pf.exists() else {}


def report(d: Path) -> dict:
    runs = load(Path(d))
    common = sorted(set.intersection(*(set(v) for v in runs.values()))) if runs else []
    rows = {k: [v[i] for i in common] for k, v in runs.items()}
    sc_arms = [k for k in rows if _protocol_arm(Path(d), k).get("strategy") == "independent_sampling" and rows[k]]
    sc_ref = max(sc_arms, key=lambda k: min(len(r["candidates"]) for r in rows[k]), default=None)
    sc = sc_points(rows[sc_ref]) if sc_ref else []
    arms = {k: dict(mean_tokens=sum(r["cost"]["tokens"] for r in v) / len(v), accuracy=sum(r["correct"] for r in v) / len(v))
            for k, v in rows.items() if v}
    return dict(n_common=len(common), sc_reference_arm=sc_ref, sc_curve=sc, equal_budget=match_equal_budget(arms, sc),
                per_arm={k: dict(error_correlation=error_correlation(v), minority_override=minority_override(v),
                                 marginal_workers=marginal_workers(v)) for k, v in rows.items() if v})


def main(argv=None):
    d = Path((argv or sys.argv[1:])[0])
    r = report(d)
    (d / "coordination.json").write_text(json.dumps(r, indent=1, default=str), "utf-8")
    print(f"tasks in common: {r['n_common']}; SC curve from: {r['sc_reference_arm']}")
    for k, e in r["equal_budget"].items():
        sc = "outside SC range" if not e["in_range"] else f"SC n~{e['sc_n']:.2f} acc {100 * e['sc_accuracy']:.1f}% delta {100 * e['delta_vs_sc']:+.1f} pts"
        m = r["per_arm"][k]
        print(f"{k:24} tok {e['mean_tokens']:8.0f} acc {100 * e['accuracy']:5.1f}%  {sc};  mean phi {m['error_correlation']['mean_phi']}; "
              f"minority overridden {m['minority_override']['overridden']}/{m['minority_override']['correct_minority']}")


if __name__ == "__main__":
    main()
