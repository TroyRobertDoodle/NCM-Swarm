"""Phase 3 runner. Usage: python phase3/run.py <set> <arm> [--device cpu|cuda] [--precision fp32|bf16] [--threads 4]
Runs one arm on one frozen set. Refuses to run unless the preregistration checks pass (prereg_check.py).
Never overwrites: an existing complete run is skipped, an incomplete one is renamed *.failed-N and kept."""
import argparse, json, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'phase3'))
import prereg_check

NEURAL = {f'N{c}': ('neural', c) for c in (1, 5, 9, 17, 33, 65, 97, 129)}
ARMS = dict(NEURAL, H129=('hybrid', 129), C256=('classical', 256),
            C16=('classical', 16), C64=('classical', 64), C1024=('classical', 1024), C4096=('classical', 4096), Cfull=('full', 0))


def load(setname):
    f = ROOT / 'phase3/frozen' / f'set{setname}.jsonl'
    return [json.loads(l) for l in f.read_text().splitlines()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('set'); ap.add_argument('arm')
    ap.add_argument('--device', default='cpu'); ap.add_argument('--precision', default='fp32'); ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    freeze = prereg_check.check()  # raises if anything differs from the frozen state
    if a.arm not in ARMS and not a.arm.endswith('-repeat'): sys.exit('unknown arm')
    base = a.arm.replace('-repeat', '')
    kind, param = ARMS[base]
    dest = ROOT / 'phase3/results' / f'{a.device}-{a.precision}' / f'{a.set}__{a.arm}{a.tag}'
    if (dest / 'summary.json').exists():
        print('already complete, skipping', dest); return
    if dest.exists():
        n = 1
        while dest.with_name(dest.name + f'.failed-{n}').exists(): n += 1
        dest.rename(dest.with_name(dest.name + f'.failed-{n}'))
    boards = load(a.set)
    import numpy as np
    from lab.sudoku import parse, CELLS, valid, string, bounded_solver
    from lab.policy import solve as lab_solve, schedule
    import sudokulib
    engine = None
    if kind in ('neural', 'hybrid'):
        from lab.engine import Engine
        from lab.assets import dataset
        engine = Engine(a.device, a.precision, a.threads)
        puzzles, _ = dataset()
        sp = json.loads((ROOT / 'history/splits.json').read_text())
        for group, scheme in schedule(param):
            engine.batch(puzzles[sp['pilot'][0]], 81729, scheme, group, guidance=kind == 'hybrid' and group.start == 0)
        engine.sync()
        import torch
        if engine.device.type == 'cuda': torch.cuda.reset_peak_memory_stats()
    from lab.bench import hardware
    from lab.assets import digest
    dest.mkdir(parents=True)
    meta = dict(set=a.set, arm=a.arm, kind=kind, param=param, hardware=hardware(engine), set_sha256=digest(ROOT / 'phase3/frozen' / f'set{a.set}.jsonl'),
                freeze_commit=freeze['commit'], code=freeze['code_hashes'], start_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), n=len(boards))
    (dest / 'protocol.json').write_text(json.dumps(meta, indent=2))
    rows = []
    with (dest / 'raw.jsonl').open('x') as out:
        for b in boards:
            if kind in ('neural', 'hybrid'):
                r = lab_solve(engine, b['puzzle'], kind, param, b['seed'])
            elif kind == 'classical' and param == 256:
                r = lab_solve(None, b['puzzle'], 'classical', 33, b['seed'])
            elif kind == 'classical':
                t = time.perf_counter(); p = parse(b['puzzle']); clues = p[1 + CELLS]
                res = bounded_solver(clues, None, param)
                ok = res['board'] is not None
                if ok and not valid(res['board'], clues): raise RuntimeError('Verification failure')
                ans = string(np.asarray(res['board'])[CELLS]) if ok else None
                r = dict(mode='classical', cap=0, seed=b['seed'], solved=ans is not None, method='classical' if ans else 'abstain', answer=ans,
                         candidates=0, stages=[dict(strategy='classical', nodes=res['nodes'], verified=int(ok))], ms=1000 * (time.perf_counter() - t))
            else:  # complete reference solver, independent implementation
                t = time.perf_counter(); sols, nodes, depth = sudokulib.solve(b['puzzle'], 1)
                r = dict(mode='full', cap=0, seed=b['seed'], solved=bool(sols), method='full' if sols else 'abstain', answer=sols[0] if sols else None,
                         candidates=0, stages=[dict(strategy='full', nodes=nodes)], ms=1000 * (time.perf_counter() - t))
            r.update(id=b['id'], stratum=b['stratum'], exact=r['answer'] == b['solution'])
            rows.append(r); print(json.dumps(r), file=out, flush=True)
            if len(rows) % 100 == 0: print(f'{a.set} {a.arm} {len(rows)}/{len(boards)}', file=sys.stderr, flush=True)
    ms = [r['ms'] for r in rows]
    s = dict(set=a.set, arm=a.arm, n=len(rows), exact=sum(r['exact'] for r in rows), incorrect_accepts=sum(r['solved'] and not r['exact'] for r in rows),
             abstain=sum(not r['solved'] for r in rows), mean_ms=float(np.mean(ms)), mean_candidates=float(np.mean([r['candidates'] for r in rows])))
    s.update({f'p{q}_ms': float(np.percentile(ms, q)) for q in (50, 95, 99)}); s['max_ms'] = max(ms)
    if engine is not None and engine.device.type == 'cuda': s['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
    (dest / 'summary.json').write_text(json.dumps(s, indent=2))
    print(json.dumps(s))
    # An incorrect accept is a hard stop for the driver, not for the record: results are kept either way.


if __name__ == '__main__':
    main()
