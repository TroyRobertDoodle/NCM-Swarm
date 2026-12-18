"""Checkpointing and resumability for long experiments.

- One row per (task, arm) is appended to raw.jsonl, flushed and fsynced: a row on disk survives a crash right after.
- A trailing line that is not valid JSON (crash during a write) is moved to raw.jsonl.truncated-<n> as evidence and
  removed, so that task is re-run on resume. A malformed line anywhere else is corruption and stops the run.
- One runner per output directory (run.lock with the pid); a lock left by a dead process is taken over and logged.
- events.jsonl records start, resume, stop (with the reason), takeovers and quarantined lines, with the code commit.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def event(d: Path, kind: str, **kw) -> None:
    d.mkdir(parents=True, exist_ok=True)
    with (d / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(t_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), event=kind, **kw)) + "\n")


def read_rows(raw: Path) -> list[dict]:
    if not raw.exists():
        return []
    lines = raw.read_text("utf-8").splitlines()
    rows = []
    for k, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if k != len(lines) - 1:
                sys.exit(f"{raw}: malformed line {k + 1} before the end; refusing to resume")
            n = 1
            while raw.with_name(f"{raw.name}.truncated-{n}").exists():
                n += 1
            raw.with_name(f"{raw.name}.truncated-{n}").write_text(line, "utf-8")
            raw.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
            event(raw.parent, "truncated_line_quarantined", file=f"{raw.name}.truncated-{n}")
    return rows


def append_row(raw: Path, row: dict) -> None:
    with raw.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def git_commit(where: Path) -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, cwd=where)
        if r.returncode != 0:
            return None
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], capture_output=True, text=True, timeout=10, cwd=where).stdout.strip()
        return r.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:  # provenance is best effort; its absence is recorded as None
        return None


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, timeout=10)
        return str(pid) in r.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def lock(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    lf = out / "run.lock"
    if lf.exists():
        try:
            pid = int(lf.read_text().strip() or 0)
        except ValueError:
            pid = 0
        if pid != os.getpid() and _alive(pid):
            sys.exit(f"{out} is locked by running process {pid}")
        event(out, "stale_lock_taken_over", old_pid=pid)
    lf.write_text(str(os.getpid()))
    return lf
