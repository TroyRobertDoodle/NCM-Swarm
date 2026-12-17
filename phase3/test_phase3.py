"""Self-checks for the Phase 3 tooling. Run: python phase3/test_phase3.py  (no model needed)"""
import json, random, sys, tempfile, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'phase3'))
import numpy as np
import sudokulib as S
import analyze

rng = random.Random(3)
dm = dict(zip('0123456789', ['0'] + random.Random(2).sample('123456789', 9)))
p, full = S.make_puzzle(rng)
assert sum(c != '0' for c in p) == 30 and S.solve(p, 2)[0] == [full]
assert S.solve('1' + p[1:], 2)[0] != [full] or p[0] == '1'
# a relabeled/permuted copy is recognised as the same class; an unrelated grid is not
perm = [9 * r + c for r in (3, 5, 4, 6, 7, 8, 0, 2, 1) for c in range(9)]
iso = ''.join(dm[full[i]] for i in perm)
assert S.grids_equivalent(full, iso) and S.grid_signature(iso) == S.grid_signature(full)
assert not S.grids_equivalent(full, S.random_grid(random.Random(9)))
# stats helpers
assert abs(analyze.mcnemar(5, 3) - 0.7265625) < 1e-9 and analyze.mcnemar(0, 0) == 1.0
assert analyze.holm([0.01, 0.04]) == [0.02, 0.04]
lo, hi = analyze.wilson(316, 320); assert 0.96 < lo < 0.97 < 0.99 < hi < 1
# end-to-end analysis on a synthetic results tree
with tempfile.TemporaryDirectory() as t:
    t = Path(t); r = np.random.default_rng(0)
    for dev, s, arm, p_ok in (('cpu-fp32', 'A', 'N33', .98), ('cpu-fp32', 'A', 'C256', .97), ('cpu-fp32', 'A', 'N1', .90), ('cpu-fp32', 'A', 'N33-repeat', .98)):
        d = t / 'results' / dev / f'{s}__{arm}'; d.mkdir(parents=True)
        rows = []
        for i in range(400):
            ok = bool(np.random.default_rng(i).random() < p_ok) if arm != 'N33-repeat' else rows_n33[i]['exact']
            rows.append(dict(id=f'A{i:04d}', stratum=1 + i % 4, solved=ok, exact=ok, answer='x' if ok else None, candidates=1, method='m', stages=[{}], ms=float(r.random() * 100)))
        if arm == 'N33': rows_n33 = rows
        (d / 'raw.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in rows)); (d / 'summary.json').write_text('{}')
    subprocess.run([sys.executable, str(ROOT / 'phase3/analyze.py'), '--results', str(t / 'results'), '--frozen', '.', '--out', str(t / 'out')], check=True, capture_output=True)
    a = json.loads((t / 'out/ANALYSIS.json').read_text())
    assert a['criteria']['C3']['passed'] and 'C1' in a['criteria'] and 'C2' in a['criteria'] and 'C4' in a['criteria']
    assert a['diagnostics']['determinism_A_N33_repeat']['boards_with_different_decisions'] == []
print('phase3 self-checks passed')
