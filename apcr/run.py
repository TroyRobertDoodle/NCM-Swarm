"""Experiment runner. Usage: python -m apcr.run <config.json> [--limit N] [--out DIR]

A config names a model, a domain, a task source and a list of strategy arms. Tasks run task-major (every arm on
task 1, then task 2 ...), so slow drift of the machine affects all arms alike. Per arm the runner writes
protocol.json, raw.jsonl (one row per task, appended and flushed) and summary.json. An interrupted run resumes:
tasks already in raw.jsonl are skipped. A changed config cannot resume into an old directory (hash check).
Gold answers are only read by Domain.score after the strategy returns.
"""
import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

from . import __version__
from . import checkpoint as ckpt
from .domain import Task
from .models import Model, from_config
from .safe_math import fmt
from .strategies import build
from .multi_agent import register as _register_multi_agent; _register_multi_agent()  # adds multi-agent arms to REGISTRY


def load_domain(name: str, options: dict | None = None):
    """`options` (config key "domain_options") are passed to the domain, e.g. {"abstention_verified": true} for documents."""
    options = options or {}
    if name == "math":
        from .domains.math import MathDomain
        return MathDomain(**options)
    if name == "documents":
        from .domains.documents import DocumentDomain
        return DocumentDomain(**options)
    if name == "code":
        from .domains.code import CodeDomain
        return CodeDomain(**options)
    raise ValueError(f"unknown domain {name}")


def load_tasks(src: dict) -> list[Task]:
    if src["source"] == "generate":
        from .domains.math.generator import generate
        from .domains.math import load_tasks as lt
        return lt(generate(src["per_cell"], src["seed"], src.get("families"), tuple(src.get("levels", (1, 2, 3, 4)))))
    if src["source"] == "documents":
        from .domains.documents import load_tasks as lt
        return lt(src)
    if src["source"] == "jsonl":
        from .domains.math import load_tasks as lt
        return lt([json.loads(l) for l in Path(src["path"]).expanduser().read_text("utf-8").splitlines() if l.strip()])
    if src["source"] in ("code_jsonl", "evalplus_jsonl"):
        from .domains.code import load_evalplus, load_tasks as lt
        rows = [json.loads(l) for l in Path(src["path"]).read_text("utf-8").splitlines() if l.strip()]
        return (lt if src["source"] == "code_jsonl" else load_evalplus)(rows)
    raise ValueError(f"unknown task source {src['source']}")


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs) - 1) * q / 100
    lo, hi = math.floor(i), math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    wall = [r["cost"]["wall_ms"] for r in rows]
    s = dict(n=n, correct=k, accuracy=k / n if n else None, accuracy_ci95=wilson(k, n), abstain=sum(r["abstained"] for r in rows),
             incorrect_accepts=sum((not r["abstained"]) and (not r["correct"]) for r in rows),
             mean_tokens=sum(r["cost"]["tokens"] for r in rows) / n if n else None,
             mean_completion_tokens=sum(r["cost"]["completion_tokens"] for r in rows) / n if n else None,
             mean_calls=sum(r["cost"]["calls"] for r in rows) / n if n else None,
             mean_model_ms=sum(r["cost"]["model_ms"] for r in rows) / n if n else None,
             total_model_s=sum(r["cost"]["model_ms"] for r in rows) / 1000,
             mean_wall_ms=sum(wall) / n if n else None, p50_wall_ms=pct(wall, 50), p95_wall_ms=pct(wall, 95), p99_wall_ms=pct(wall, 99),
             max_wall_ms=max(wall) if wall else None)
    s["selective_accuracy"] = k / (n - s["abstain"]) if n - s["abstain"] else None
    by = {}
    for r in rows:
        by.setdefault(str(r["meta"].get("level", "-")), []).append(r)
    s["by_level"] = {lv: dict(n=len(v), correct=sum(x["correct"] for x in v), abstain=sum(x["abstained"] for x in v),
                              mean_tokens=sum(x["cost"]["tokens"] for x in v) / len(v)) for lv, v in sorted(by.items())}
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    execute(json.loads(Path(a.config).read_text("utf-8")), out=a.out, limit=a.limit)


def _resources(out: Path, stop, every: float = 15.0):
    """Sample GPU memory/utilisation (nvidia-smi) into resources.jsonl until `stop` is set. Best effort: a machine
    without nvidia-smi records one 'unavailable' line. shortcut: no host-process RSS (psutil is not a dependency)."""
    import subprocess
    import threading
    f = out / "resources.jsonl"

    def loop():
        while True:
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
                used, total, util = (int(x) for x in r.stdout.strip().splitlines()[0].split(","))
                rec = dict(t_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), gpu_mem_used_mib=used,
                           gpu_mem_total_mib=total, gpu_util_pct=util)
            except Exception as e:  # noqa: BLE001 - monitoring must never stop a run
                rec = dict(t_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), unavailable=type(e).__name__)
            with f.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            if "unavailable" in rec or stop.wait(every):
                return
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return t


def _ollama_ps(model) -> dict:
    host = getattr(model, "host", None)
    if not host:
        return {}
    try:
        import urllib.request
        with urllib.request.urlopen(f"{host}/api/ps", timeout=5) as r:
            return {m["name"]: dict(size=m.get("size"), size_vram=m.get("size_vram")) for m in json.load(r).get("models", [])}
    except Exception as e:  # noqa: BLE001
        return dict(error=type(e).__name__)


def execute(cfg: dict, model: Model | None = None, out=None, limit: int | None = None) -> dict:
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    model = model or from_config(cfg["model"])
    domain = load_domain(cfg["domain"], cfg.get("domain_options"))
    tasks = load_tasks(cfg["tasks"])
    if limit:
        tasks = tasks[:limit]
    out = Path(out or Path("runs/apcr") / cfg["name"])
    lockfile = ckpt.lock(out)
    commit = ckpt.git_commit(Path(__file__).parent)
    arms = []
    for arm in cfg["arms"]:
        d = out / arm["label"]
        d.mkdir(parents=True, exist_ok=True)
        proto = dict(config=cfg, config_sha256=cfg_hash, arm=arm, apcr_version=__version__, model=model.describe(),
                     python=platform.python_version(), system=platform.platform(), n_tasks=len(tasks),
                     task_ids_sha256=hashlib.sha256("\n".join(t.id for t in tasks).encode()).hexdigest(),
                     code_commit=commit, start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        pf = d / "protocol.json"
        if pf.exists():
            old = json.loads(pf.read_text("utf-8"))
            if old["config_sha256"] != cfg_hash or old["arm"] != arm:
                sys.exit(f"{d} holds a run with a different config; use a new --out")
        else:
            pf.write_text(json.dumps(proto, indent=1), "utf-8")
        raw = d / "raw.jsonl"
        done = {r["id"] for r in ckpt.read_rows(raw)}
        spec = {k: v for k, v in arm.items() if k != "label"}
        arms.append((arm["label"], spec, raw, done))
    seed_base = cfg.get("seed_base", 0)
    already = sum(len(a[3]) for a in arms)
    ckpt.event(out, "resume" if already else "start", code_commit=commit, rows_already_done=already, n_tasks=len(tasks))
    import threading
    stop = threading.Event()
    sampler = _resources(out, stop) if cfg.get("monitor_resources", True) else None
    try:
        _loop(tasks, arms, seed_base, model, domain)
        warm = _ollama_ps(model)  # loaded model and its VRAM, read while still warm
    except BaseException as e:  # rows written so far stay valid for resume; record why the run stopped
        ckpt.event(out, "stopped", reason=type(e).__name__, detail=str(e)[:300])
        lockfile.unlink(missing_ok=True)
        raise
    finally:
        stop.set()
    ckpt.event(out, "complete", ollama_ps=warm)
    lockfile.unlink(missing_ok=True)
    result = {}
    for label, spec, raw, _ in arms:
        s = summarize(ckpt.read_rows(raw))
        (raw.parent / "summary.json").write_text(json.dumps(s, indent=1), "utf-8")
        result[label] = s
        print(label, json.dumps({k: s[k] for k in ("n", "correct", "abstain", "incorrect_accepts", "mean_tokens", "mean_calls", "mean_wall_ms")}))
    return result


def _loop(tasks, arms, seed_base, model, domain):
    for i, task in enumerate(tasks):
        for label, spec, raw, done in arms:
            if task.id in done:
                continue
            strat = build({**spec, "seed": seed_base + i}, model, domain)
            o = strat.run(task.public())
            correct = domain.score(task, o.answer)
            row = dict(id=task.id, meta=task.meta, answer=fmt(o.answer) if hasattr(o.answer, "denominator") else o.answer,
                       gold=task.gold, correct=bool(correct), abstained=o.abstained, stop_reason=o.stop_reason, cost=o.cost,
                       decisions=o.decisions, candidates=o.candidates, events=o.events)
            ckpt.append_row(raw, row)
        print(f"{i + 1}/{len(tasks)} {task.id}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
