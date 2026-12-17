"""Phase 2 analysis: metrics per run and per-board decision differences between run pairs.

Usage: python phase2/analyze.py <out.json> <label=runfolder> ... -- <labelA:labelB> ...
Reads protocol.json, raw.jsonl, summary.json and memory.json from each folder. Unlike compare.py it
never aborts on an incorrect accept: it lists them. A pair comparison reports, per board, any
difference in solved/abstain, accepted answer, candidate count, method, or per-stage verified
counts, plus the latency ratio. Nothing is filtered: every differing board ID is listed.
"""
import json, sys
from pathlib import Path
import numpy as np

args = sys.argv[1:]
out = Path(args[0]); sep = args.index('--') if '--' in args else len(args)
runs = {a.split('=', 1)[0]: Path(a.split('=', 1)[1]) for a in args[1:sep]}
pairs = [p.split(':') for p in args[sep + 1:]]


def load(d):
    rows = [json.loads(l) for l in (d / 'raw.jsonl').read_text().splitlines()]
    s = json.loads((d / 'summary.json').read_text())
    m = json.loads((d / 'memory.json').read_text()) if (d / 'memory.json').exists() else {}
    return rows, s, m


def metrics(rows, s, m):
    ms = np.array([r['ms'] for r in rows])
    wrong = [r['index'] for r in rows if r['solved'] and not r['exact']]
    row = dict(n=len(rows), exact=int(sum(r['exact'] for r in rows)), incorrect_accepts=len(wrong), incorrect_ids=wrong,
               abstain=int(sum(not r['solved'] for r in rows)), abstain_ids=[r['index'] for r in rows if not r['solved']],
               mean_ms=float(ms.mean()), p50_ms=float(np.percentile(ms, 50)), p95_ms=float(np.percentile(ms, 95)),
               p99_ms=float(np.percentile(ms, 99)), max_ms=float(ms.max()), mean_candidates=float(np.mean([r['candidates'] for r in rows])))
    hw = s.get('hardware', {})
    row.update(device=hw.get('device'), precision=hw.get('precision'), torch=hw.get('torch'), mode=s.get('mode'), cap=s.get('cap'))
    if m.get('peak_working_set_bytes'): row['peak_rss_mib'] = round(m['peak_working_set_bytes'] / 2**20)
    if 'cuda_peak_allocated_bytes' in m:
        row['cuda_peak_alloc_mib'] = round(m['cuda_peak_allocated_bytes'] / 2**20, 1)
        row['cuda_peak_reserved_mib'] = round(m['cuda_peak_reserved_bytes'] / 2**20, 1)
    elif s.get('peak_allocated_bytes'): row['cuda_peak_alloc_mib'] = round(s['peak_allocated_bytes'] / 2**20, 1)
    return row


def sig(r):
    return (r['solved'], r['answer'], r['candidates'], r['method'], tuple(s.get('verified') for s in r['stages']))


data = {k: load(d) for k, d in runs.items()}
result = dict(runs={k: metrics(*v) for k, v in data.items()}, pairs={})
for a, b in pairs:
    ra, rb = data[a][0], data[b][0]
    assert [r['index'] for r in ra] == [r['index'] for r in rb], 'different boards'
    diff = [dict(board=x['index'], a=dict(solved=x['solved'], cand=x['candidates'], method=x['method'], verified=[s.get('verified') for s in x['stages']]),
                 b=dict(solved=y['solved'], cand=y['candidates'], method=y['method'], verified=[s.get('verified') for s in y['stages']]),
                 same_answer=x['answer'] == y['answer'])
            for x, y in zip(ra, rb) if sig(x) != sig(y)]
    result['pairs'][f'{a} vs {b}'] = dict(boards_compared=len(ra), boards_differing=len(diff),
        lost=[x['index'] for x, y in zip(ra, rb) if x['exact'] and not y['exact']], gained=[x['index'] for x, y in zip(ra, rb) if not x['exact'] and y['exact']],
        mean_ms_ratio_a_over_b=float(np.mean([r['ms'] for r in ra]) / np.mean([r['ms'] for r in rb])), differing=diff)
out.write_text(json.dumps(result, indent=1))
print(f"{'run':34}{'n':>4}{'exact':>6}{'wrong':>6}{'abst':>5}{'mean':>9}{'p50':>8}{'p95':>8}{'p99':>9}{'max':>9}{'cand':>6}{'rssMiB':>7}{'cudaA':>7}{'cudaR':>7}")
for k, r in result['runs'].items():
    print(f"{k:34}{r['n']:>4}{r['exact']:>6}{r['incorrect_accepts']:>6}{r['abstain']:>5}{r['mean_ms']:>9.1f}{r['p50_ms']:>8.1f}{r['p95_ms']:>8.1f}{r['p99_ms']:>9.1f}{r['max_ms']:>9.1f}{r['mean_candidates']:>6.2f}"
          f"{r.get('peak_rss_mib', ''):>7}{r.get('cuda_peak_alloc_mib', ''):>7}{r.get('cuda_peak_reserved_mib', ''):>7}")
print()
for k, p in result['pairs'].items():
    print(f"{k}: differing boards {p['boards_differing']}/{p['boards_compared']}, lost {p['lost']}, gained {p['gained']}, mean-latency ratio {p['mean_ms_ratio_a_over_b']:.2f}")
