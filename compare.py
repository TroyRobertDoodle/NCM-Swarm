import json,sys,statistics
from pathlib import Path
def read(folder):
    p=Path(folder)
    protocol=json.loads((p/'protocol.json').read_text())
    rows=[json.loads(line) for line in (p/'raw.jsonl').read_text().splitlines()]
    if not rows or [r['index'] for r in rows]!=protocol['ids'] or len(rows)!=len(set(protocol['ids'])):raise ValueError('Incomplete run or duplicate IDs')
    if any(r['exact']!=r['solved'] for r in rows):raise ValueError('Verifier and reference disagree')
    return protocol,rows
if len(sys.argv)!=3:raise SystemExit('Usage: python compare.py <baseline_dir> <trial_dir>')
a,x=read(sys.argv[1])
b,y=read(sys.argv[2])
for key in ('ids','checkpoint_manifest','seed_base'):
    if a[key]!=b[key]:raise ValueError(f'Mismatched {key}')
for r,s in zip(x,y):
    if r['seed']!=s['seed']:raise ValueError('Seed mismatch')
def metrics(rows):
    ms=[r['ms'] for r in rows]
    return dict(exact=sum(r['exact'] for r in rows),mean_ms=statistics.mean(ms),p50_ms=statistics.median(ms),max_ms=max(ms))
m,n=metrics(x),metrics(y)
print(json.dumps(dict(n=len(x),baseline=m,trial=n,baseline_over_trial_mean_ms=m['mean_ms']/n['mean_ms'],
                      recovered=[r['index'] for r,s in zip(x,y) if not r['exact'] and s['exact']],
                      lost=[r['index'] for r,s in zip(x,y) if r['exact'] and not s['exact']],
                      changes=[r['index'] for r,s in zip(x,y) if r['answer']!=s['answer'] or r['candidates']!=s['candidates']]),indent=2))
