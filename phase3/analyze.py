"""Phase 3 statistical analysis plan (frozen). Usage: python phase3/analyze.py --results DIR --frozen DIR --out DIR
Everything is computed from raw.jsonl files. Seeds are fixed. No threshold or test is chosen after seeing results."""
import argparse, json, math
from pathlib import Path
import numpy as np

SEED = 20261217
BOOT = 10000
T_MS = (1, 10, 100, 1000, 10000)


def wilson(k, n, z=1.959964):
    if n == 0: return (float('nan'),) * 2
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def load(d):
    rows = [json.loads(l) for l in (d / 'raw.jsonl').read_text().splitlines() if l.strip()]
    return rows


def runs(results):
    out = {}
    for d in sorted(results.glob('*/*__*')):
        if d.name.endswith(tuple(f'.failed-{i}' for i in range(1, 20))) or not (d / 'summary.json').exists(): continue
        s, arm = d.name.split('__', 1)
        out[(d.parent.name, s, arm)] = load(d)
    return out


def boot_ci(x, fn, rng, reps=2000):
    x = np.asarray(x); n = len(x)
    v = [fn(x[rng.integers(0, n, n)]) for _ in range(reps)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def metrics(rows, rng):
    n = len(rows); k = sum(r['exact'] for r in rows); ms = np.array([r['ms'] for r in rows])
    lo, hi = wilson(k, n)
    d = dict(n=n, exact=k, rate=k / n, rate_ci95=[lo, hi], abstain=sum(not r['solved'] for r in rows), abstain_rate=sum(not r['solved'] for r in rows) / n,
             incorrect_accepts=sum(r['solved'] and not r['exact'] for r in rows), mean_candidates=float(np.mean([r['candidates'] for r in rows])),
             total_compute_s=float(ms.sum() / 1000), mean_ms=float(ms.mean()), p50_ms=float(np.percentile(ms, 50)), p95_ms=float(np.percentile(ms, 95)),
             p99_ms=float(np.percentile(ms, 99)), max_ms=float(ms.max()),
             mean_ms_ci95=boot_ci(ms, np.mean, rng), p95_ms_ci95=boot_ci(ms, lambda v: np.percentile(v, 95), rng))
    d['solved_within_ms'] = {str(t): float(np.mean([r['exact'] and r['ms'] <= t for r in rows])) for t in T_MS}
    by = {}
    for s in sorted({r['stratum'] for r in rows}):
        sub = [r for r in rows if r['stratum'] == s]; kk = sum(r['exact'] for r in sub); a, b = wilson(kk, len(sub))
        by[str(s)] = dict(n=len(sub), exact=kk, rate=kk / len(sub), rate_ci95=[a, b], abstain=sum(not r['solved'] for r in sub),
                          mean_ms=float(np.mean([r['ms'] for r in sub])))
    d['by_stratum'] = by
    return d


def paired(ra, rb, rng, reps=BOOT):
    ia = {r['id']: r for r in ra}; ib = {r['id']: r for r in rb}
    assert set(ia) == set(ib), 'different boards'
    ids = sorted(ia); x = np.array([ia[i]['exact'] for i in ids], int); y = np.array([ib[i]['exact'] for i in ids], int)
    b = int(((x == 1) & (y == 0)).sum()); c = int(((x == 0) & (y == 1)).sum()); n = len(ids)
    diff = (x - y); boots = [diff[rng.integers(0, n, n)].mean() for _ in range(reps)]
    return dict(n=n, a_only=b, b_only=c, both=int(((x == 1) & (y == 1)).sum()), neither=int(((x == 0) & (y == 0)).sum()),
                diff_points=float(100 * diff.mean()), diff_ci95_points=[float(100 * np.percentile(boots, 2.5)), float(100 * np.percentile(boots, 97.5))],
                discordant_odds_ratio=float((b + 0.5) / (c + 0.5)), mcnemar_p=mcnemar(b, c),
                a_only_ids=[i for i in ids if ia[i]['exact'] and not ib[i]['exact']], b_only_ids=[i for i in ids if ib[i]['exact'] and not ia[i]['exact']])


def decision_diff(ra, rb):
    ia = {r['id']: r for r in ra}; ib = {r['id']: r for r in rb}
    sig = lambda r: (r['solved'], r['answer'], r['candidates'], r['method'], tuple(s.get('verified') for s in r['stages']))
    return [i for i in sorted(ia) if i in ib and sig(ia[i]) != sig(ib[i])]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--results', required=True); ap.add_argument('--frozen', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); rng = np.random.default_rng(SEED)
    R = runs(Path(a.results)); out = dict(seed=SEED, bootstrap_reps=BOOT, runs={}, criteria={}, comparisons={}, diagnostics={})
    CPU = 'cpu-fp32'
    for (dev, s, arm), rows in R.items(): out['runs'][f'{dev}/{s}/{arm}'] = metrics(rows, rng)
    g = lambda dev, s, arm: R.get((dev, s, arm))
    # failed/partial runs also count for incorrect accepts (criterion C3 covers every attempted run)
    wrong = 0; tot = 0
    for d in Path(a.results).glob('*/*__*'):
        f = d / 'raw.jsonl'
        if f.exists():
            for l in f.read_text().splitlines():
                if l.strip():
                    r = json.loads(l); tot += 1; wrong += int(r['solved'] and not r['exact'])
    out['criteria']['C3'] = dict(incorrect_accepts=wrong, board_decisions_checked=tot, passed=(wrong == 0))
    n33, c256, n1 = g(CPU, 'A', 'N33'), g(CPU, 'A', 'C256'), g(CPU, 'A', 'N1')
    if n33:
        k = sum(r['exact'] for r in n33); lo, hi = wilson(k, len(n33))
        out['criteria']['C1'] = dict(rate=k / len(n33), wilson_ci95=[lo, hi], rule='lower bound >= 0.95', passed=lo >= 0.95)
    ps = []
    if n33 and c256: out['comparisons']['C2_N33_vs_C256_A'] = paired(n33, c256, rng); ps.append('C2_N33_vs_C256_A')
    if n33 and n1: out['comparisons']['C4_N33_vs_N1_A'] = paired(n33, n1, rng); ps.append('C4_N33_vs_N1_A')
    if ps:
        adj = holm([out['comparisons'][k]['mcnemar_p'] for k in ps])
        for k, p in zip(ps, adj): out['comparisons'][k]['holm_adjusted_p'] = p
        if 'C2_N33_vs_C256_A' in out['comparisons']:
            c = out['comparisons']['C2_N33_vs_C256_A']
            out['criteria']['C2'] = dict(rule='holm p < 0.05 and CI lower bound > 0 and N33 solves more', holm_p=c['holm_adjusted_p'], diff_points=c['diff_points'],
                                         ci95_points=c['diff_ci95_points'], passed=c['holm_adjusted_p'] < 0.05 and c['diff_ci95_points'][0] > 0 and c['diff_points'] > 0,
                                         interpretation_if_failed='no demonstrated advantage over the classical baseline (inconclusive, not equivalence)')
        if 'C4_N33_vs_N1_A' in out['comparisons']:
            c = out['comparisons']['C4_N33_vs_N1_A']
            out['criteria']['C4'] = dict(rule='holm p < 0.05 and N33 solves more', holm_p=c['holm_adjusted_p'], diff_points=c['diff_points'],
                                         passed=c['holm_adjusted_p'] < 0.05 and c['diff_points'] > 0)
    # descriptive paired comparisons
    for s in ('A', 'B'):
        for x, y in (('N33', 'C256'), ('N33', 'N1'), ('N33', 'Cfull'), ('H129', 'N33'), ('N129', 'N33')):
            if g(CPU, s, x) and g(CPU, s, y): out['comparisons'][f'desc_{x}_vs_{y}_{s}'] = paired(g(CPU, s, x), g(CPU, s, y), rng)
    if n33 and c256:
        ia = {r['id']: r['ms'] for r in c256}; d = np.array([r['ms'] - ia[r['id']] for r in n33]); pos = int((d > 0).sum()); neg = int((d < 0).sum())
        out['comparisons']['latency_N33_minus_C256_A'] = dict(n_slower=pos, n_faster=neg, sign_test_p=mcnemar(pos, neg), median_diff_ms=float(np.median(d)),
                                                              median_diff_ci95_ms=boot_ci(d, np.median, rng))
    # diagnostics
    if g(CPU, 'A', 'N33') and g(CPU, 'A', 'N33-repeat'):
        out['diagnostics']['determinism_A_N33_repeat'] = dict(boards_with_different_decisions=decision_diff(g(CPU, 'A', 'N33'), g(CPU, 'A', 'N33-repeat')))
    if g(CPU, 'C', 'N33') and g(CPU, 'O', 'N33'):
        pr = paired(g(CPU, 'O', 'N33'), g(CPU, 'C', 'N33'), rng)
        out['diagnostics']['Q5_isomorph_probe'] = dict(original_exact=pr['a_only'] + pr['both'], paired=pr,
                                                       drop_points=pr['diff_points'], flagged=(pr['diff_points'] > 2.0 or pr['mcnemar_p'] < 0.05))
    for s in ('A', 'B'):
        for arm in ('N33', 'N1'):
            for dev in ('cuda-fp32', 'cuda-bf16'):
                if g(CPU, s, arm) and g(dev, s, arm):
                    out['diagnostics'][f'{dev}_vs_cpu_fp32_{s}_{arm}'] = dict(differing_boards=decision_diff(g(CPU, s, arm), g(dev, s, arm)),
                                                                              paired=paired(g(CPU, s, arm), g(dev, s, arm), rng))
    outd = Path(a.out); outd.mkdir(parents=True, exist_ok=True)
    (outd / 'ANALYSIS.json').write_text(json.dumps(out, indent=1))
    L = ['# Phase 3 analysis (generated by phase3/analyze.py)', '', '## Confirmatory criteria', '']
    for k in ('C1', 'C2', 'C3', 'C4'):
        L.append(f'- **{k}**: ' + (json.dumps(out['criteria'][k]) if k in out['criteria'] else 'not computed (missing runs)'))
    L += ['', '## Runs', '', '| run | n | exact | rate (95% CI) | abstain | incorrect | mean cand | mean ms | p50 | p95 | p99 | max | total s |', '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k, m in out['runs'].items():
        L.append(f"| {k} | {m['n']} | {m['exact']} | {100*m['rate']:.2f}% ({100*m['rate_ci95'][0]:.2f}, {100*m['rate_ci95'][1]:.2f}) | {m['abstain']} | {m['incorrect_accepts']} | {m['mean_candidates']:.2f} | {m['mean_ms']:.1f} | {m['p50_ms']:.1f} | {m['p95_ms']:.1f} | {m['p99_ms']:.1f} | {m['max_ms']:.1f} | {m['total_compute_s']:.1f} |")
    L += ['', '## Paired comparisons', '', '| comparison | n | a only | b only | diff (pts) | 95% CI (pts) | odds ratio | McNemar p | Holm p |', '|---|---:|---:|---:|---:|---|---:|---:|---:|']
    for k, c in out['comparisons'].items():
        if 'mcnemar_p' in c:
            L.append(f"| {k} | {c['n']} | {c['a_only']} | {c['b_only']} | {c['diff_points']:.2f} | ({c['diff_ci95_points'][0]:.2f}, {c['diff_ci95_points'][1]:.2f}) | {c['discordant_odds_ratio']:.2f} | {c['mcnemar_p']:.4g} | {c.get('holm_adjusted_p', '')} |")
    L += ['', '## Solve rate if abandoned after T ms', '', '| run | ' + ' | '.join(f'{t} ms' for t in T_MS) + ' |', '|---|' + '---:|' * len(T_MS)]
    for k, m in out['runs'].items(): L.append(f'| {k} | ' + ' | '.join(f"{100*m['solved_within_ms'][str(t)]:.1f}%" for t in T_MS) + ' |')
    L += ['', '## By difficulty stratum (exact-solve rate)', '']
    for k, m in out['runs'].items():
        L.append(f'- {k}: ' + '; '.join(f"S{s}: {v['exact']}/{v['n']} ({100*v['rate_ci95'][0]:.1f}-{100*v['rate_ci95'][1]:.1f}%)" for s, v in m['by_stratum'].items()))
    (outd / 'ANALYSIS.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L[:12]))


if __name__ == '__main__':
    main()
