"""Live replay of the cap-97/129 extended policies against the archived extension stages.

Usage: python review/replay_extended.py runs/<new-folder>
Replays the four pooled boards unresolved at cap 33 (and cap 65) with the shipped
neural policy at cap 129, then compares every stage's verified count and every
accepted answer with history/NCM_Maximum_Accuracy_Experiment.zip.
"""
import json, sys, zipfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab.assets import dataset
from lab.policy import solve
from lab.sudoku import CELLS, string
from lab.bench import hardware

dest = Path(sys.argv[1])
dest.mkdir(parents=True, exist_ok=False)
z = zipfile.ZipFile(ROOT / 'history/NCM_Maximum_Accuracy_Experiment.zip')
archived = {}
for name in ('v3_results/extension.jsonl', 'v3_confirmation/extension.jsonl'):
    for line in z.read(name).splitlines():
        r = json.loads(line)
        archived[r['index']] = r
from lab.engine import Engine
engine = Engine('cpu')
puzzles, refs = dataset()
rows, problems = [], []
for i in sorted(archived):
    board = string(np.array(puzzles[i])[1 + CELLS])
    r = solve(engine, board, 'neural', 129, 81729 + i)
    r.update(index=i, exact=r['answer'] == string(np.array(refs[i])[CELLS]))
    rows.append(r)
    live = [(s['strategy'], s['width'], s['verified']) for s in r['stages']]
    old = [s for s in archived[i]['stages'] if max(s['ids']) < 129]
    old_verified = [sum(s['valid']) for s in old]
    live_ext = [v for _, w, v in live[6:]]  # stages after cap 65
    if live_ext != old_verified[:len(live_ext)]:
        problems.append(f'{i}: live extended verified {live_ext} vs archived {old_verified}')
    if r['solved']:
        stage = next(s for s in old if any(s['valid']))
        out = next(o for o, v in zip(stage['outputs'], stage['valid']) if v)
        expect = ''.join(str(d) for k, d in enumerate(out) if k % 10 != 9)
        if r['answer'] != expect:
            problems.append(f'{i}: accepted answer differs from archived first valid output')
    elif any(any(s['valid']) for s in old):
        problems.append(f'{i}: archive solved within cap 129, live abstained')
with (dest / 'raw.jsonl').open('x') as f:
    for r in rows:
        print(json.dumps(r), file=f)
summary = dict(hardware=hardware(engine), cap=129, ids=sorted(archived), exact=sum(r['exact'] for r in rows),
               abstain=sum(not r['solved'] for r in rows),
               incorrect_accepts=sum(r['solved'] and not r['exact'] for r in rows),
               candidates={r['index']: r['candidates'] for r in rows},
               ms={r['index']: r['ms'] for r in rows}, problems=problems)
(dest / 'summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
sys.exit(1 if problems else 0)
