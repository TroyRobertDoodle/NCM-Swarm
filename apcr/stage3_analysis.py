"""Stage 3 analysis: strongest-baseline frontier, verifier policies, risk-coverage, and token-limit simulation.

usage: python -m apcr.stage3_analysis runs/apcr/<run>   (writes stage3_analysis.json into the run directory)

Gold answers are read only here, after every strategy has finished.

Strongest baseline at equal compute. Every fixed configuration measured in the run gives a point (mean tokens,
accuracy):
  * direct;
  * sequential refinement after r = 0..R rounds (prefixes of the refine arm: the answer after round r is the last
    extracted answer up to r, as SequentialRefine keeps the previous answer when a round yields none);
  * self-consistency with k = 1..K samples (prefixes of the SC arm).
Randomising per task between two configurations achieves any cost in between at the interpolated accuracy, so the
strongest baseline achievable at mean cost <= t is the upper concave envelope of these points (plus the free
'answer nothing' point (0, 0)), held flat beyond the most expensive point. An arm is compared with that frontier at its
own mean tokens; a paired bootstrap over tasks re-derives every point, the envelope and the arm each resample.

Verifier policies and risk-coverage use the pool arm (independent structured samples with recorded verification), whose
candidates are re-verified offline under each policy from the stored notes.
"""
import json
import random
import sys
from fractions import Fraction
from pathlib import Path

from .analyze import load
from .coordination_analysis import norm, plurality
from .domains.math import verify_provenance
from .safe_math import parse_number

BOOT, SEED = 2000, 20261217


def _tok(events):
    return sum(e["prompt_tokens"] + e["completion_tokens"] for e in events)


def configs_per_task(rows: dict) -> dict:
    """{config label: {task id: (tokens, correct)}} for every fixed baseline configuration in the run."""
    out = {}
    for label, rs in rows.items():
        arm = label.split("#")[0]
        for r in rs:
            g, cands, ev = norm(r["gold"]), r["candidates"], r["events"]
            if arm == "direct":
                a = norm(cands[0]["answer"]) if cands else None  # from the call itself, so token-limit simulation applies
                out.setdefault("direct", {})[r["id"]] = (_tok(ev), a is not None and a == g)
            elif arm.startswith("refine"):
                R = int(arm[6:] or 2)
                for k in range(R + 1):
                    ans = None
                    for c in cands[:k + 1]:
                        ans = norm(c["answer"]) if c["answer"] is not None else ans
                    out.setdefault(f"refine-r{k}", {})[r["id"]] = (_tok(ev[:k + 1]), ans is not None and ans == g)
            elif arm.startswith("sc"):
                for k in range(1, len(cands) + 1):
                    out.setdefault(f"sc-k{k}", {})[r["id"]] = (_tok(ev[:k]), plurality([norm(c["answer"]) for c in cands[:k]]) == g)
    return out


def pal_configs(rows: dict) -> dict:
    """PAL baseline points (program-aided answering: the answer is the derivation's exact value).
    pal-greedy: an explicit 'pal' arm if present, else the first (greedy, structured) call of the escalate arm, which
    is the identical call; pal-sc-k: plurality over program answers of the first k samples of the pool arm."""
    from .domains.math import derivation_value
    out = {}

    def prog(c):
        v = derivation_value(c.get("note") or {})
        return v if v is not None else (parse_number(c["answer"]) if c["answer"] is not None else None)
    if "pal" in rows:
        out["pal-greedy"] = {r["id"]: (r["cost"]["tokens"], r["correct"]) for r in rows["pal"]}
    elif "escalate" in rows:
        out["pal-greedy"] = {r["id"]: (_tok(r["events"][:1]), prog(r["candidates"][0]) == parse_number(r["gold"])) for r in rows["escalate"]}
    pool = next((v for k, v in rows.items() if k.startswith("pool") and k != "pool4v1"), None)
    if pool:
        for r in pool:
            g, answers = parse_number(r["gold"]), [prog(c) for c in r["candidates"]]
            for k in range(1, len(answers) + 1):
                out.setdefault(f"pal-sc-k{k}", {})[r["id"]] = (_tok(r["events"][:k]), plurality(answers[:k]) == g)
    return out


def quorum_table(rows, q=2) -> dict:
    """SC-k with a quorum: abstain unless the plurality answer has >= q votes. Reports the accuracy / incorrect-accept
    trade-off; quorum variants are not frontier points (abstaining can only lower accuracy)."""
    out = {}
    for label, rs in rows.items():
        if not label.startswith("sc"):
            continue
        n = min(len(r["candidates"]) for r in rs)
        for k in range(1, n + 1):
            acc = wrong = 0
            for r in rs:
                ans = [norm(c["answer"]) for c in r["candidates"][:k]]
                best = plurality(ans)
                if best is None or ans.count(best) < q:
                    continue
                acc += best == norm(r["gold"])
                wrong += best != norm(r["gold"])
            out[f"sc-k{k}@q{q}"] = dict(accuracy=acc / len(rs), incorrect_accepts=wrong, answered=(acc + wrong) / len(rs))
    return out


def accounting(d: Path, rows: dict) -> dict:
    """Per arm: tokens (prompt, completion), calls, backend compute s, verification overhead, wall p50/p95; GPU memory."""
    from .run import pct
    out = {}
    for k, rs in rows.items():
        n = len(rs)
        wall = [r["cost"]["wall_ms"] for r in rs]
        out[k] = dict(mean_prompt_tokens=sum(r["cost"]["prompt_tokens"] for r in rs) / n,
                      mean_completion_tokens=sum(r["cost"]["completion_tokens"] for r in rs) / n,
                      mean_calls=sum(r["cost"]["calls"] for r in rs) / n, mean_model_s=sum(r["cost"]["model_ms"] for r in rs) / n / 1000,
                      mean_verify_ms=sum(r["cost"].get("verify_ms") or sum(c.get("verify_ms") or 0 for c in r["candidates"]) for r in rs) / n,
                      p50_wall_s=pct(wall, 50) / 1000, p95_wall_s=pct(wall, 95) / 1000,
                      truncated_calls=sum(e["completion_tokens"] >= 2047 for r in rs for e in r["events"]))
    res = d / "resources.jsonl"
    if res.exists():
        recs = [json.loads(l) for l in res.read_text("utf-8").splitlines() if l.strip()]
        mem = [x["gpu_mem_used_mib"] for x in recs if "gpu_mem_used_mib" in x]
        out["_gpu"] = dict(samples=len(mem), max_mem_used_mib=max(mem) if mem else None,
                           mean_util_pct=sum(x["gpu_util_pct"] for x in recs if "gpu_util_pct" in x) / len(mem) if mem else None)
    return out


def envelope(points):
    """Upper concave envelope through (0, 0) of (tokens, acc) points; returns f(t) = best mixed accuracy at mean cost <= t."""
    pts = sorted({(0.0, 0.0), *points})
    hull = []
    for p in pts:
        while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1]) >= (p[0] - hull[-2][0]) * (hull[-1][1] - hull[-2][1]):
            hull.pop()
        hull.append(p)
    top = max(range(len(hull)), key=lambda i: hull[i][1])
    hull = hull[:top + 1]  # beyond the best point, spending more cannot help: hold flat

    def f(t):
        if t >= hull[-1][0]:
            return hull[-1][1], "flat_beyond_best"
        for a, b in zip(hull, hull[1:]):
            if a[0] <= t <= b[0]:
                return a[1] + (t - a[0]) / (b[0] - a[0]) * (b[1] - a[1]), f"mix {a[0]:.0f}-{b[0]:.0f}"
        return hull[0][1], "start"
    return f, hull


def frontier_delta(arm: dict, base: dict, ids: list):
    """arm: {id: (tokens, correct)}; base: {config: {id: (tokens, correct)}} -> (arm acc, arm tok, frontier acc, delta)."""
    n = len(ids)
    at = sum(arm[i][0] for i in ids) / n
    aa = sum(arm[i][1] for i in ids) / n
    pts = [(sum(c[i][0] for i in ids) / n, sum(c[i][1] for i in ids) / n) for c in base.values()]
    f, _ = envelope(pts)
    fa, rule = f(at)
    return dict(accuracy=aa, mean_tokens=at, frontier_accuracy=fa, frontier_rule=rule, delta=aa - fa)


def bootstrap(arm, base, ids, reps=BOOT, seed=SEED):
    rng, ds = random.Random(seed), []
    for _ in range(reps):
        s = [ids[rng.randrange(len(ids))] for _ in ids]
        ds.append(frontier_delta(arm, base, s)["delta"])
    ds.sort()
    return dict(reps=reps, delta_ci95=[ds[int(0.025 * reps)], ds[int(0.975 * reps) - 1]], p_delta_le_0=sum(d <= 0 for d in ds) / reps)


def strata(rows_by_id: dict) -> dict:
    out = {}
    for i, r in rows_by_id.items():
        out.setdefault(str(r["meta"].get("stratum", r["meta"].get("level", "-"))), []).append(i)
    return out


# ---------- verifier policies on the pool ----------

POLICIES = {"v2.0-strict(no-dependence)": dict(max_asserted=0, require_dependence=False),
            "v2-used>=0.5": dict(max_asserted=0, min_used_fraction=0.5),
            "v2-strict": dict(max_asserted=0), "v2-asserted<=1": dict(max_asserted=1), "v2-asserted<=2": dict(max_asserted=2),
            "v2-any-asserted": dict(max_asserted=10 ** 6)}


def reverify(prompt, cand, policy, repair=False):
    """(answer, verified) for one stored candidate under a policy. repair: take the derivation's exact value as the answer
    when the derivation verifies apart from the stated-answer mismatch (program-aided answering, cf. PAL, Gao et al. 2022)."""
    ans = parse_number(cand["answer"]) if cand["answer"] is not None else None
    note = cand.get("note") or {}
    ok, detail, _ = verify_provenance(prompt, note, ans, **policy)
    if repair and not ok and detail.startswith("derivation gives"):
        val = parse_number(detail.split("derivation gives ")[1].split(",")[0])
        ok2, _, _ = verify_provenance(prompt, note, val, **policy)
        if ok2:
            return val, True
    return ans, ok


def verifier_table(pool_rows, prompts, repair=False):
    out = {}
    for name, pol in POLICIES.items():
        n_ans = n_ver = ver_ok = wrong = wrong_pass = tasks_cov = 0
        for r in pool_rows:
            g, any_ver = parse_number(r["gold"]), False
            for c in r["candidates"]:
                a, v = reverify(prompts[r["id"]], c, pol, repair)
                if a is None:
                    continue
                n_ans += 1
                right = g is not None and a == g
                wrong += not right
                if v:
                    n_ver += 1
                    ver_ok += right
                    wrong_pass += not right
                    any_ver = True
            tasks_cov += any_ver
        out[name + ("+repair" if repair else "")] = dict(
            candidates_with_answer=n_ans, verified=n_ver, coverage=n_ver / n_ans if n_ans else None,
            precision=ver_ok / n_ver if n_ver else None, false_accepts=wrong_pass,
            wrong_candidates_passing=wrong_pass / wrong if wrong else None, task_coverage=tasks_cov / len(pool_rows))
    return out


def replay_controller(pool_rows, prompts, policy, agree=1, repair=False):
    """Non-exchange controller replayed on the pool: take samples in order, stop when `agree` verified candidates share an
    answer; else plurality of all samples. Exact for this policy because pool samples are independent of verification."""
    res = {}
    for r in pool_rows:
        g, seen, ver = parse_number(r["gold"]), [], []
        stop = len(r["candidates"])
        for k, c in enumerate(r["candidates"]):
            a, v = reverify(prompts[r["id"]], c, policy, repair)
            seen.append(a)
            if v:
                ver.append(a)
                if max(ver.count(x) for x in ver) >= agree:
                    stop = k + 1
                    break
        if ver and max(ver.count(x) for x in ver) >= agree:
            ans, how = plurality(ver), "verified"
        else:
            ans, how = plurality(seen), "fallback"
        res[r["id"]] = dict(tokens=_tok(r["events"][:stop]), correct=ans is not None and ans == g, how=how,
                            answered=ans is not None)
    return res


def replay_escalate(esc_rows, pool_by_id, prompts, policy, repair=False, agree=1, use_refine=True):
    """Escalation under another verifier policy, replayed from stored calls. Exact when the policy accepts everything the
    live (strict) policy accepted, because then every call the replay needs was made live or in the pool: stage 1 and
    the refine round come from the escalate row; parallel sample i is pool sample i (same prompt, seed and temperature;
    `determinism` reports how often the live parallel answers equal the pool's). Returns {id: dict(tokens, correct, stop)}."""
    res, same, compared = {}, 0, 0
    for r in esc_rows:
        g, cands, ev = parse_number(r["gold"]), r["candidates"], r["events"]
        pool = pool_by_id[r["id"]]
        live_par = [c for c in cands if c["worker"].startswith("p")]
        for a, b in zip(live_par, pool["candidates"]):
            compared += 1
            same += a["answer"] == b["answer"]
        seq = [(cands[0], ev[0])]
        if use_refine and len(cands) > 1 and cands[1]["worker"] == "refine1":
            seq.append((cands[1], ev[1]))
        seq += [(c, e) for c, e in zip(pool["candidates"], pool["events"])]
        seen, ver, tok, stop = [], [], 0, "parallel_exhausted"
        for k, (c, e) in enumerate(seq):
            a, v = reverify(prompts[r["id"]], c, policy, repair)
            tok += e["prompt_tokens"] + e["completion_tokens"]
            seen.append(a)
            if v:
                ver.append(a)
            stage = "direct" if k == 0 else "refine" if (use_refine and k == 1 and len(seq) > len(pool["candidates"]) + 1) else "parallel"
            need = 1 if stage != "parallel" else agree
            if ver and max(ver.count(x) for x in ver) >= need:
                stop = f"{stage}_verified"
                break
            if k - (len(seq) - len(pool["candidates"])) + 1 >= 6:  # parallel_max = 6, as live
                break
        ans = plurality(ver) if ver else plurality(seen)
        res[r["id"]] = dict(tokens=tok, correct=ans is not None and ans == g, stop=stop)
    return res, dict(compared=compared, identical_answers=same)


def risk_coverage(replay: dict) -> dict:
    """Q-C: verification as a selective stop signal. Accepting only verified decisions gives (coverage, selective accuracy)."""
    v = [x for x in replay.values() if x["how"] == "verified"]
    return dict(coverage=len(v) / len(replay), selective_accuracy=sum(x["correct"] for x in v) / len(v) if v else None,
                fallback_accuracy=(lambda f: sum(x["correct"] for x in f) / len(f) if f else None)([x for x in replay.values() if x["how"] == "fallback"]))


# ---------- Q-B: token-limit simulation for single-call arms ----------

def truncate_sim(rows, limit):
    """A call whose completion exceeded `limit` would have stopped at `limit` tokens before its final answer line:
    answer None, cost prompt + limit. Calls within the limit are identical (same seed and prefix)."""
    out = []
    for r in rows:
        r2 = json.loads(json.dumps(r))
        for c, e in zip(r2["candidates"], r2["events"]):
            if e["completion_tokens"] > limit:
                c["answer"], e["completion_tokens"] = None, limit
        out.append(r2)
    return out


def report(d: Path) -> dict:
    runs = load(d)
    common = sorted(set.intersection(*(set(v) for v in runs.values())))
    rows = {k: [v[i] for i in common] for k, v in runs.items()}
    cfg = json.loads((d / next(iter(runs)) / "protocol.json").read_text("utf-8"))["config"]
    from .run import load_tasks
    prompts = {t.id: t.prompt for t in load_tasks(cfg["tasks"])}
    base_rows = {k: v for k, v in rows.items() if k == "direct" or k.startswith("refine") or k.startswith("sc")}
    base = {**configs_per_task(base_rows), **pal_configs(rows)}
    by_id = {r["id"]: r for r in rows[next(iter(rows))]}
    recorded = {}  # verification as recorded live (any pool arm, e.g. a v1-format pool): candidate coverage / precision
    for k, v in rows.items():
        cs = [(c, parse_number(r["gold"])) for r in v for c in r["candidates"] if c["answer"] is not None and c.get("verified") is not None]
        if k.startswith("pool") and cs:
            ver = [(c, g) for c, g in cs if c["verified"]]
            ok = sum(parse_number(c["answer"]) == g for c, g in ver)
            recorded[k] = dict(candidates_with_answer=len(cs), verified=len(ver), coverage=len(ver) / len(cs),
                               precision=ok / len(ver) if ver else None, false_accepts=len(ver) - ok)
    out = dict(n=len(common), recorded_verification=recorded, baseline_points={k: dict(mean_tokens=sum(v[i][0] for i in common) / len(common),
                                                        accuracy=sum(v[i][1] for i in common) / len(common)) for k, v in base.items()})
    _, hull = envelope([(p["mean_tokens"], p["accuracy"]) for p in out["baseline_points"].values()])
    out["frontier_hull"] = hull
    arms = {k: {r["id"]: (r["cost"]["tokens"], r["correct"]) for r in v} for k, v in rows.items()}
    pool = rows.get("pool8")
    if pool:
        out["verifier_policies"] = {**verifier_table(pool, prompts), **verifier_table(pool, prompts, repair=True)}
        for name in ("v2-strict", "v2-asserted<=1", "v2-any-asserted"):
            for agree in (1, 2):
                for rep in (False, True):
                    rp = replay_controller(pool, prompts, POLICIES[name], agree, rep)
                    lab = f"replay[{name},agree={agree}{',repair' if rep else ''}]"
                    arms[lab] = {i: (x["tokens"], x["correct"]) for i, x in rp.items()}
                    out.setdefault("risk_coverage", {})[lab] = risk_coverage(rp)
    if pool and "escalate" in rows:
        pool_by_id = {r["id"]: r for r in pool}
        for name in ("v2-strict", "v2-asserted<=1", "v2-any-asserted"):
            for rep in (False, True):
                for use_refine in (True, False):
                    rp, det = replay_escalate(rows["escalate"], pool_by_id, prompts, POLICIES[name], rep, 1, use_refine)
                    lab = f"esc-replay[{name}{',repair' if rep else ''}{'' if use_refine else ',no-refine'}]"
                    arms[lab] = {i: (x["tokens"], x["correct"]) for i, x in rp.items()}
        out["escalate_determinism"] = det  # live parallel answers vs pool answers with the same seeds
    out["vs_frontier"] = {}
    for k, a in arms.items():
        out["vs_frontier"][k] = {**frontier_delta(a, base, common), **bootstrap(a, base, common)}
        out["vs_frontier"][k]["by_stratum"] = {s: frontier_delta(a, base, ids) for s, ids in strata(by_id).items()}
    if "escalate" in rows:
        st = {}
        for r in rows["escalate"]:
            x = st.setdefault(r["stop_reason"], dict(n=0, correct=0, tokens=0))
            x["n"] += 1
            x["correct"] += r["correct"]
            x["tokens"] += r["cost"]["tokens"]
        out["escalate_stops"] = {k: dict(n=v["n"], accuracy=v["correct"] / v["n"], mean_tokens=v["tokens"] / v["n"]) for k, v in st.items()}
    qb = {}
    for k in ("direct", "sc8"):
        if k in rows:
            for lim in (900, 2048):
                sim = truncate_sim(rows[k], lim) if lim < 2048 else rows[k]
                c = configs_per_task({k: sim})
                qb[f"{k}@{lim}"] = {cfg_: dict(mean_tokens=sum(v[i][0] for i in common) / len(common),
                                               accuracy=sum(v[i][1] for i in common) / len(common)) for cfg_, v in c.items()}
    out["token_limit_sim"] = qb
    out["quorum"] = quorum_table(rows)
    out["accounting"] = accounting(d, rows)
    return out


VERIFIED_STOPS = ("direct_verified", "refine_verified", "parallel_verified")


def wilson(k, n, z=1.959964):
    if not n:
        return [None, None]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [c - h, c + h]


def holm(ps: dict, alpha=0.05) -> dict:
    """Holm step-down: {name: p} -> {name: rejected}."""
    order, out, stop = sorted(ps, key=ps.get), {}, False
    for i, k in enumerate(order):
        stop = stop or ps[k] >= alpha / (len(ps) - i)
        out[k] = not stop
    return out


def confirmatory(rows: dict, base: dict, ids: list, pool_label="pool", reps=10_000, seed=20261218) -> dict:
    """H1-H3 of docs/APCR_STAGE3_PROTOCOL.md section 5 (recorded live verification; no offline policy changes)."""
    esc = {r["id"]: r for r in rows["escalate"]}
    arm = {i: (esc[i]["cost"]["tokens"], esc[i]["correct"]) for i in ids}
    h1 = {**frontier_delta(arm, base, ids), **bootstrap(arm, base, ids, reps, seed)}
    h1["p_one_sided"] = h1.pop("p_delta_le_0")

    def h2_stat(s):
        v = [esc[i]["correct"] for i in s if esc[i]["stop_reason"] in VERIFIED_STOPS]
        u = [esc[i]["correct"] for i in s if esc[i]["stop_reason"] not in VERIFIED_STOPS]
        return (sum(v) / len(v) - sum(u) / len(u)) if v and u else None
    rng, ds = random.Random(seed), []
    for _ in range(reps):
        d = h2_stat([ids[rng.randrange(len(ids))] for _ in ids])
        if d is not None:
            ds.append(d)
    ds.sort()
    h2 = dict(estimate=h2_stat(ids), resamples=len(ds), ci95=[ds[int(0.025 * len(ds))], ds[int(0.975 * len(ds)) - 1]] if ds else None,
              p_one_sided=sum(d <= 0 for d in ds) / len(ds) if ds else 1.0)
    cs = [(c, parse_number(r["gold"])) for r in rows[pool_label] if r["id"] in set(ids) for c in r["candidates"]
          if c["answer"] is not None and c.get("verified") is not None]
    ver = [(c, g) for c, g in cs if c["verified"]]
    ok = sum(parse_number(c["answer"]) == g for c, g in ver)
    h3 = dict(verified=len(ver), correct=ok, precision=ok / len(ver) if ver else None, wilson95=wilson(ok, len(ver)),
              coverage=len(ver) / len(cs) if cs else None)
    rej = holm({"H1": h1["p_one_sided"], "H2": h2["p_one_sided"]})
    h1["supported"] = rej["H1"] and h1["delta_ci95"][0] > 0
    h2["supported"] = rej["H2"] and h2["ci95"] is not None and h2["ci95"][0] > 0
    h3["supported"] = h3["wilson95"][0] is not None and h3["wilson95"][0] >= 0.95
    return dict(H1=h1, H2=h2, H3=h3, holm=rej)


def main(argv=None):
    d = Path((argv or sys.argv[1:])[0])
    r = report(d)
    (d / "stage3_analysis.json").write_text(json.dumps(r, indent=1, default=str), "utf-8")
    print(f"tasks: {r['n']}; frontier hull: {[(round(t), round(100 * a, 1)) for t, a in r['frontier_hull']]}")
    for k, v in sorted(r["vs_frontier"].items(), key=lambda kv: kv[1]["mean_tokens"]):
        print(f"{k:42} tok {v['mean_tokens']:7.0f} acc {100 * v['accuracy']:5.1f}  frontier {100 * v['frontier_accuracy']:5.1f}  "
              f"delta {100 * v['delta']:+5.1f} [{100 * v['delta_ci95'][0]:+.1f}, {100 * v['delta_ci95'][1]:+.1f}]")
    for k, v in r.get("verifier_policies", {}).items():
        print(f"{k:28} coverage {v['coverage']}  precision {v['precision']}  false accepts {v['false_accepts']}  task coverage {v['task_coverage']:.2f}")


if __name__ == "__main__":
    main()
