"""Runs the whole frozen matrix in the order recorded in FREEZE.json. Usage: python phase3/drive.py <cpu|gpu>"""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
freeze = json.loads((ROOT / 'phase3/frozen/FREEZE.json').read_text())
which = sys.argv[1]
for entry in freeze['matrix'][which]:
    cmd = [sys.executable, str(ROOT / 'phase3/run.py'), entry['set'], entry['arm'], '--device', entry['device'], '--precision', entry['precision']]
    print(' '.join(cmd[2:]), flush=True)
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    if rc: print('FAILED rc', rc, entry, flush=True)  # keep going; failed runs are preserved as *.failed-N and reported
