"""Preregistration checks. check() raises SystemExit unless the repo state equals the frozen state:
frozen data hashes, code hashes, model/dataset checksums, protocol hash, and no changes to watched paths since the freeze tag."""
import hashlib, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
TAG = 'phase3-freeze-v1'
CODE = ['lab/__init__.py', 'lab/__main__.py', 'lab/assets.py', 'lab/bench.py', 'lab/engine.py', 'lab/policy.py', 'lab/server.py', 'lab/sudoku.py',
        'phase3/sudokulib.py', 'phase3/power.py', 'phase3/freeze.py', 'phase3/run.py', 'phase3/drive.py', 'phase3/analyze.py',
        'phase3/prereg_check.py', 'history/splits.json', 'checksums.txt', 'docs/PHASE3_PROTOCOL.md']


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()  # LF-normalised so Windows checkouts compare equal


def git(*a):
    return subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def problems(require_tag=True):
    bad = []
    fz = ROOT / 'phase3/frozen/FREEZE.json'
    if not fz.exists():
        return ['phase3/frozen/FREEZE.json missing'], None
    freeze = json.loads(fz.read_text())
    for p, h in freeze['code_hashes'].items():
        if sha(p) != h: bad.append(f'code/protocol hash differs: {p}')
    for line in (ROOT / 'phase3/frozen/SHA256SUMS').read_text().splitlines():
        h, name = line.split('  ', 1)
        if sha('phase3/frozen/' + name) != h: bad.append(f'frozen file differs: {name}')
    for line in (ROOT / 'checksums.txt').read_text().splitlines():
        h, name = line.split()
        if not (ROOT / name).is_file() or hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != h: bad.append(f'weights/data differ or missing: {name}')  # binary: raw bytes
    if require_tag:
        commit = git('rev-parse', f'{TAG}^{{commit}}')
        if not commit: bad.append(f'tag {TAG} missing')
        else:
            freeze['commit'] = commit
            if git('diff', '--stat', TAG, '--', 'lab', 'phase3/frozen', 'phase3/sudokulib.py', 'phase3/run.py', 'phase3/analyze.py',
                   'phase3/drive.py', 'phase3/prereg_check.py', 'docs/PHASE3_PROTOCOL.md', 'checksums.txt'): bad.append('watched files changed since freeze tag')
            if git('status', '--porcelain', '--', 'lab', 'phase3/frozen', 'phase3/*.py', 'docs/PHASE3_PROTOCOL.md'): bad.append('uncommitted changes in watched paths')
    return bad, freeze


def check():
    bad, freeze = problems()
    if bad:
        print('PREREGISTRATION CHECK FAILED:\n  ' + '\n  '.join(bad), file=sys.stderr); sys.exit(2)
    return freeze


if __name__ == '__main__':
    bad, _ = problems(require_tag='--no-tag' not in sys.argv)
    print('PASS' if not bad else 'FAIL\n  ' + '\n  '.join(bad)); sys.exit(1 if bad else 0)
