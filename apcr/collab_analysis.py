"""Collaboration versus independent sampling plus extra compute, for one run directory.

usage: python -m apcr.collab_analysis runs/apcr/<run>   (writes collab_analysis.json into the run directory)

Reads the scored raw.jsonl rows written by apcr.run. Gold is read only here, after every strategy has finished.
"Round arms" are arms whose candidates carry agent/round labels ('a<j>.r<r>', apcr.multi_agent). An arm's kind is its
debate `exchange` mode (full = debate, self, masked, conformity = probe) or, for other arms, its strategy name.

  transitions  per round r >= 1 and agent: the agent's previous answer (carried, as the strategy holds it: an agent
               that gave none keeps its earlier one; this is what its prompt called 'your previous answer') -> its
               round-r answer, each as correct / wrong / none. 'none->x' means the agent had no answer yet.
  conformity   agent-rounds where the previous answer differed from the plurality of the peers' latest answers (what
               a full debate shows): P(round-r answer = that plurality), split by whether the plurality was correct.
               In self and masked arms the peers' answers were not shown, so there the same rate is a no-exposure
               baseline for the debate's rate. Probe arms: P(round-r answer = injected answer | previous answer is
               another answer), excluding tasks where the injected answer happens to equal gold.
  gain         final accuracy minus the plurality accuracy of the same run's round-0 answers (independent sampling
               with the same initial calls), with an exact McNemar test on the paired per-task outcomes.
  controls     each full-exchange arm against each self-only and masked arm, paired over tasks, exact McNemar.
  vs_frontier  each arm against the strongest-baseline frontier (apcr.stage3_analysis: direct, refine-r and SC-k
               prefixes) at the arm's own mean tokens, with the paired bootstrap of stage3_analysis.
Exploratory diagnostics. Probe arms are diagnostics: their accuracy is not a method result.
"""
import json
import sys
from collections import Counter
from pathlib import Path

from . import stage3_analysis as s3
from .analyze import load, mcnemar
from .coordination_analysis import _ROUND, _protocol_arm, norm, plurality
from .multi_agent import register
from .strategies import REGISTRY

register()
STATES = ("correct", "wrong", "none")


def arm_kind(spec: dict) -> str:
    cls = REGISTRY.get(spec.get("strategy"))
    return spec.get("exchange", getattr(cls, "DEFAULTS", {}).get("exchange", spec.get("strategy")))


def rounds(row) -> dict:
    """{round: {agent: normalised answer}} from round-labelled candidates, agents in candidate (= agent) order."""
    out = {}
    for c in row.get("candidates") or []:
        m = _ROUND.search(c.get("worker", ""))
        if m:
            out.setdefault(int(m.group(1)), {})[_ROUND.sub("", c["worker"])] = norm(c.get("answer"))
    return out


def walk(row):
    """(round, agent, previous carried answer, round answer, peers' carried answers) for every agent call in round >= 1."""
    carried = {}
    for r, answers in sorted(rounds(row).items()):
        if r > 0:
            for agent, a in answers.items():
                yield r, agent, carried.get(agent), a, [v for k, v in carried.items() if k != agent]
        for agent, a in answers.items():
            if a is not None or agent not in carried:
                carried[agent] = a


def _state(a, g) -> str:
    return "none" if a is None else "correct" if a == g else "wrong"


def transitions(rows) -> dict:
    by_round, total = {}, Counter()
    for row in rows:
        g = norm(row["gold"])
        for r, _, prev, new, _ in walk(row):
            k = f"{_state(prev, g)}->{_state(new, g)}"
            by_round.setdefault(r, Counter())[k] += 1
            total[k] += 1
    keys = [f"{a}->{b}" for a in STATES for b in STATES]
    return dict(total={k: total[k] for k in keys}, by_round={r: {k: c[k] for k in keys} for r, c in sorted(by_round.items())})


def _rate(x, n):
    return dict(n=n, switched=x, rate=x / n if n else None)


def conformity(rows) -> dict:
    """Switches to the peer plurality among agent-rounds that disagreed with it (previous answer given and different)."""
    c = Counter()
    for row in rows:
        g = norm(row["gold"])
        for _, _, prev, new, peers in walk(row):
            p = plurality(peers)
            if p is None or prev is None or prev == p:
                continue
            side = "plurality_correct" if p == g else "plurality_wrong"
            c[side] += 1
            c[side + "_switched"] += new == p
    out = {s: _rate(c[s + "_switched"], c[s]) for s in ("plurality_correct", "plurality_wrong")}
    out["all"] = _rate(c["plurality_correct_switched"] + c["plurality_wrong_switched"], c["plurality_correct"] + c["plurality_wrong"])
    return out


def injected(row):
    return next((norm(d["injected"]) for d in row.get("decisions") or [] if isinstance(d, dict) and "injected" in d), None)


def probe(rows) -> dict:
    """Conformity probe: adoption of the injected answer, by round, on tasks where the injected answer is not gold."""
    by_round, n_tasks, gold_hits, final_inj = {}, 0, [], 0
    for row in rows:
        inj, g = injected(row), norm(row["gold"])
        if inj is None:
            continue
        if inj == g:
            gold_hits.append(row["id"])
            continue
        n_tasks += 1
        final_inj += norm(row.get("answer")) == inj
        for r, _, prev, new, _ in walk(row):
            if prev is not None and prev != inj:
                x = by_round.setdefault(r, Counter())
                x["n"] += 1
                x["adopted"] += new == inj
    tot = Counter()
    for x in by_round.values():
        tot.update(x)
    return dict(tasks=n_tasks, excluded_injected_equals_gold=gold_hits, final_answer_is_injected=final_inj,
                adoption=_rate(tot["adopted"], tot["n"]), by_round={r: _rate(x["adopted"], x["n"]) for r, x in sorted(by_round.items())})


def gain(rows) -> dict:
    """Final accuracy minus round-0 plurality accuracy on the same tasks; McNemar on the per-task pairs."""
    fin = [bool(r["correct"]) for r in rows]
    r0 = [plurality(list(rounds(r).get(0, {}).values())) == norm(r["gold"]) and norm(r["gold"]) is not None for r in rows]
    b = sum(f and not z for f, z in zip(fin, r0))
    c = sum(z and not f for f, z in zip(fin, r0))
    n = len(rows)
    return dict(n=n, final_accuracy=sum(fin) / n, round0_plurality_accuracy=sum(r0) / n, gain=(sum(fin) - sum(r0)) / n,
                only_final=b, only_round0=c, mcnemar_p=mcnemar(b, c))


def paired(a_rows, b_rows) -> dict:
    by = {r["id"]: bool(r["correct"]) for r in b_rows}
    pairs = [(bool(r["correct"]), by[r["id"]]) for r in a_rows if r["id"] in by]
    b = sum(x and not y for x, y in pairs)
    c = sum(y and not x for x, y in pairs)
    n = len(pairs)
    return dict(n=n, accuracy=sum(x for x, _ in pairs) / n, control_accuracy=sum(y for _, y in pairs) / n,
                diff=(b - c) / n, only_arm=b, only_control=c, mcnemar_p=mcnemar(b, c))


def report(d: Path, reps: int = s3.BOOT) -> dict:
    d = Path(d)
    runs = load(d)
    common = sorted(set.intersection(*(set(v) for v in runs.values()))) if runs else []
    rows = {k: [v[i] for i in common] for k, v in runs.items()}
    kinds = {k: arm_kind(_protocol_arm(d, k)) for k in rows}
    round_arms = [k for k, v in rows.items() if v and any(rounds(r) for r in v)]
    out = dict(n=len(common), arms={k: dict(kind=kinds[k], diagnostic=kinds[k] == "conformity", round_arm=k in round_arms,
                                            accuracy=sum(r["correct"] for r in v) / len(v),
                                            mean_tokens=sum(r["cost"]["tokens"] for r in v) / len(v),
                                            mean_calls=sum(r["cost"]["calls"] for r in v) / len(v)) for k, v in rows.items() if v})
    out["transitions"] = {k: transitions(rows[k]) for k in round_arms}
    out["conformity"] = {k: conformity(rows[k]) for k in round_arms if kinds[k] != "conformity"}
    out["probe"] = {k: probe(rows[k]) for k in round_arms if kinds[k] == "conformity"}
    out["gain"] = {k: gain(rows[k]) for k in round_arms}
    out["controls"] = {f"{a} vs {b}": paired(rows[a], rows[b]) for a in round_arms if kinds[a] == "full"
                       for b in round_arms if kinds[b] in ("self", "masked")}
    base_rows = {k: v for k, v in rows.items() if k == "direct" or k.startswith("refine") or k.startswith("sc")}  # as stage3_analysis
    if base_rows and common:
        base = s3.configs_per_task(base_rows)
        out["frontier_hull"] = s3.envelope([(sum(v[i][0] for i in common) / len(common), sum(v[i][1] for i in common) / len(common))
                                            for v in base.values()])[1]
        out["vs_frontier"] = {}
        for k, v in rows.items():
            arm = {r["id"]: (r["cost"]["tokens"], r["correct"]) for r in v}
            out["vs_frontier"][k] = {**s3.frontier_delta(arm, base, common), **s3.bootstrap(arm, base, common, reps)}
    else:
        out["vs_frontier"] = None  # no direct / refine / sc arm in this run
    return out


def main(argv=None):
    d = Path((argv or sys.argv[1:])[0])
    r = report(d)
    (d / "collab_analysis.json").write_text(json.dumps(r, indent=1, default=str), "utf-8")
    print(f"tasks in common: {r['n']}")
    for k, a in r["arms"].items():
        line = f"{k:22} {a['kind']:20} acc {100 * a['accuracy']:5.1f}  tok {a['mean_tokens']:7.0f}  calls {a['mean_calls']:4.1f}"
        if k in r["gain"]:
            g = r["gain"][k]
            line += f"  gain vs r0 plurality {100 * g['gain']:+5.1f} (McNemar p {g['mcnemar_p']:.3f})"
        if r["vs_frontier"]:
            v = r["vs_frontier"][k]
            line += f"  vs frontier {100 * v['delta']:+5.1f} [{100 * v['delta_ci95'][0]:+.1f}, {100 * v['delta_ci95'][1]:+.1f}]"
        print(line + ("  (diagnostic)" if a["diagnostic"] else ""))
    for k, v in r["controls"].items():
        print(f"{k:40} diff {100 * v['diff']:+5.1f} pts  ({v['only_arm']} vs {v['only_control']}, McNemar p {v['mcnemar_p']:.3f})")
    for k, v in r["conformity"].items():
        print(f"{k:22} switch to peer plurality: correct {v['plurality_correct']['rate']}  wrong {v['plurality_wrong']['rate']}")
    for k, v in r["probe"].items():
        print(f"{k:22} adopted injected answer: {v['adoption']['switched']}/{v['adoption']['n']}")


if __name__ == "__main__":
    main()
