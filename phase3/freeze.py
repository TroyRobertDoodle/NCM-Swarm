"""Generates the frozen Phase 3 sets and the FREEZE.json record. Run ONCE, before any scoring, from the repo root.
Usage: python phase3/freeze.py   (needs data/ from `python -m lab fetch`). Refuses to run if phase3/frozen already has sets."""
import hashlib, json, random, subprocess, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'phase3'))
import sudokulib as S
from lab.assets import dataset
from lab.sudoku import CELLS, transform
import prereg_check

def W(path, text):  # LF bytes on every OS: frozen files are hashed
    Path(path).write_bytes(text.replace('\r\n', '\n').encode())


GEN_SEED = 20261217
SEED_A, SEED_B, SEED_ORIG = 52300000, 81729, 81729
ISO_SEED, ISO_CID = 7000000, 1000
QUOTA = 500                       # per stratum, 4 strata -> 2000
OUT = ROOT / 'phase3/frozen'
if (OUT / 'setA.jsonl').exists(): sys.exit('already frozen')
OUT.mkdir(parents=True, exist_ok=True)
puz, sol = dataset()
tp = lambda x: ''.join(map(str, np.array(x)[1 + CELLS])); ts = lambda x: ''.join(map(str, np.array(x)[CELLS]))
VP = [tp(p) for p in puz]; VS = [ts(s) for s in sol]
splits = json.loads((ROOT / 'history/splits.json').read_text())
used = sorted(set().union(*splits.values())); unused = sorted(set(range(2000)) - set(used))
assert len(used) == 640 and len(unused) == 1360
extra = lambda p: S.solve(p, 2)[1] - (81 - sum(c != '0' for c in p))      # wasted search nodes; 0 = solved by pure propagation/forced choices
# strata edges from Set P only (already-used boards)
chk = []
for i in range(2000):
    s, n, d = S.solve(VP[i], 2); chk.append((len(s) == 1 and s[0] == VS[i], n - 51, d))
vendor_unique = all(c[0] for c in chk)
ext_P = np.array([chk[i][1] for i in used]); edges = [int(np.percentile(ext_P, q, method='lower')) for q in (25, 50, 75)]
stratum = lambda e: int(sum(1 for x in edges if x < e)) + 1          # 1..4
# ---- contamination reference tables over all 2000 shipped boards
vpuz = set(VP); vgs = {}
for i in range(2000): vgs.setdefault(S.grid_signature(VS[i]), []).append(i)
vcs = {}
for i in range(2000): vcs.setdefault(S.clue_signature(VP[i]), []).append(i)
rej = dict(exact_puzzle=0, grid_class_vendor=0, grid_class_within_A=0, clue_signature_prefilter_hits=0, quota_full=0)
rng = random.Random(GEN_SEED); A = []; counts = {1: 0, 2: 0, 3: 0, 4: 0}; seen_grids = {}
t0 = time.time(); generated = 0
while len(A) < 4 * QUOTA:
    p, full = S.make_puzzle(rng); generated += 1
    e = extra(p); st = stratum(e)
    if counts[st] >= QUOTA: rej['quota_full'] += 1; continue
    if p in vpuz: rej['exact_puzzle'] += 1; continue
    if S.clue_signature(p) in vcs: rej['clue_signature_prefilter_hits'] += 1       # informational; removal is decided by the exact grid test below
    gs = S.grid_signature(full)
    if any(S.grids_equivalent(full, VS[j]) for j in vgs.get(gs, [])): rej['grid_class_vendor'] += 1; continue
    if any(S.grids_equivalent(full, g) for g in seen_grids.get(gs, [])): rej['grid_class_within_A'] += 1; continue
    seen_grids.setdefault(gs, []).append(full); counts[st] += 1
    A.append(dict(puzzle=p, solution=full, extra=e, stratum=st))
rng2 = random.Random(GEN_SEED + 1); rng2.shuffle(A)               # order is fixed by the seed, not by difficulty
for i, b in enumerate(A): b.update(id=f'A{i:04d}', seed=SEED_A + i)
B = [dict(id=f'B{i:04d}', puzzle=VP[i], solution=VS[i], extra=chk[i][1], stratum=stratum(chk[i][1]), seed=SEED_B + i, vendor_index=i) for i in unused]
O = [dict(id=f'O{i:04d}', puzzle=VP[i], solution=VS[i], extra=chk[i][1], stratum=stratum(chk[i][1]), seed=SEED_ORIG + i, vendor_index=i) for i in splits['pooled']]
C = []
for i in splits['pooled']:
    x, (perm, inv) = transform(np.array(puz[i]), ISO_CID, ISO_SEED + i)
    digits = np.argsort(inv); q = tp(x); s2 = ''.join(map(str, digits[np.array([int(c) for c in VS[i]])[perm]]))
    assert S.solve(q, 2)[0] == [s2], 'transformed board must keep a unique solution'
    assert S.grid_signature(s2) == S.grid_signature(VS[i])
    C.append(dict(id=f'C{i:04d}', puzzle=q, solution=s2, extra=chk[i][1], stratum=stratum(chk[i][1]), seed=SEED_ORIG + i, vendor_index=i))
for name, rows in (('A', A), ('B', B), ('C', C), ('O', O)):
    W(OUT / f'set{name}.jsonl', ''.join(json.dumps(r) + '\n' for r in rows))
# every frozen board: unique solution, solution matches, no blank-free or invalid puzzle
for rows in (A, B, C, O):
    for r in rows:
        s = S.solve(r['puzzle'], 2)[0]
        assert s == [r['solution']], r['id']
contam = dict(generated_candidates=generated, rejections=rej, vendor_boards_unique_and_match_reference=vendor_unique,
              strata_edges_extra_nodes=edges, strata_edges_rule='stratum = 1 + number of edges strictly below extra; edges are the 25/50/75th percentiles (lower) of extra on Set P (640 used boards)',
              set_sizes=dict(A=len(A), B=len(B), C=len(C), O=len(O)),
              strata_counts={n: {str(k): sum(1 for r in rows if r['stratum'] == k) for k in (1, 2, 3, 4)} for n, rows in (('P', [dict(stratum=stratum(chk[i][1])) for i in used]), ('A', A), ('B', B), ('C', C))},
              extra_nodes_median={n: float(np.median([r['extra'] for r in rows])) for n, rows in (('A', A), ('B', B), ('C', C))},
              exact_duplicates_vendor_puzzles=2000 - len(vpuz),
              vendor_set_grid_class_duplicates='checked by signature prefilter + exact equivalence on all 2000 shipped grids: ' + str(sum(1 for v in vgs.values() for a in range(len(v)) for b in range(a + 1, len(v)) if S.grids_equivalent(VS[v[a]], VS[v[b]]))) + ' equivalent pairs',
              training_split='UNRESOLVED: hazyresearch/ncm-datasets publishes only held-out sudoku boards (puzzles.pickle, solutions.pickle per difficulty); vendor repo has no training data or generator. Contamination of the vendor boards (B, C, O) by the training split cannot be excluded; Set A is protected only against the shipped test boards.',
              seconds=round(time.time() - t0, 1))
W(OUT / 'contamination.json', json.dumps(contam, indent=1))
CPU = lambda s, arm: dict(set=s, arm=arm, device='cpu', precision='fp32')
arms_cpu = ['N33', 'N1', 'C256', 'N5', 'N9', 'N17', 'N65', 'N97', 'N129', 'H129', 'C16', 'C64', 'C1024', 'C4096', 'Cfull']
matrix_cpu = [CPU('C', 'N33'), CPU('O', 'N33')] + [CPU(s, a) for s in ('A', 'B') for a in arms_cpu] + [CPU('A', 'N33-repeat')]
matrix_gpu = [dict(set=s, arm=a, device='cuda', precision='fp32') for s in ('A', 'B') for a in ('N33', 'N1')] + [dict(set='A', arm='N33', device='cuda', precision='bf16')]
fz = dict(protocol='docs/PHASE3_PROTOCOL.md', version='v2-frozen', frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
          seeds=dict(generation=GEN_SEED, setA_policy_base=SEED_A, setB_policy_base=SEED_B, isomorph_transform=ISO_SEED, isomorph_cid=ISO_CID, orig_policy_base=SEED_ORIG, analysis=20261217),
          thresholds=dict(C1='Wilson 95% lower bound >= 0.95 on Set A, N33 cpu fp32', C2='Holm p<0.05 (family C2,C4) and paired bootstrap CI lower bound > 0 and N33 solves more',
                          C3='0 incorrect accepts across every attempted run', C4='Holm p<0.05 and N33 solves more than N1', Q5_flag='isomorph drop > 2.0 points or McNemar p < 0.05'),
          sizes=dict(A=len(A), B=len(B), C=len(C), O=len(O)), budgets_ms_for_curve=[1, 10, 100, 1000, 10000],
          matrix=dict(cpu=matrix_cpu, gpu=matrix_gpu), caps=dict(neural=[1, 5, 9, 17, 33, 65, 97, 129], classical_assignments=[16, 64, 256, 1024, 4096], full='unbounded'),
          reference_precision='fp32', threads=4, strata_edges=edges,
          weights=dict(l.split()[::-1] for l in (ROOT / 'checksums.txt').read_text().splitlines()),
          code_hashes={p: prereg_check.sha(p) for p in prereg_check.CODE if (ROOT / p).exists()},
          vendor_training_split='unresolved')
W(OUT / 'FREEZE.json', json.dumps(fz, indent=1))
W(OUT / 'SHA256SUMS', ''.join(f"{prereg_check.sha('phase3/frozen/' + n)}  {n}\n" for n in ('setA.jsonl', 'setB.jsonl', 'setC.jsonl', 'setO.jsonl', 'contamination.json', 'power.json', 'FREEZE.json')))
print(json.dumps(contam, indent=1))
