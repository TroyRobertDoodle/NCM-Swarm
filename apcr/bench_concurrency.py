"""Can logical agents share ONE loaded model efficiently on an 8 GB GPU? Measures a single Ollama model instance under
1, 2, 4 and 8 concurrent requests: aggregate completion tokens/s, per-request latency, GPU memory, and how the
backend-reported per-call compute time relates to wall time (under concurrency, summed per-call durations overlap,
so they overstate real compute; this measures by how much).

Usage: python -m apcr.bench_concurrency --model qwen-local --out runs/apcr/concurrency [--requests 16]
Exploratory measurement; the server's OLLAMA_NUM_PARALLEL setting is recorded as reported, not changed.
"""
import argparse
import json
import os
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .domains.math.generator import generate
from .domains.math import MathDomain, load_tasks
from .models import OllamaModel


def gpu_mem_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def ollama_ps(host: str) -> list:
    import urllib.request
    try:
        return json.loads(urllib.request.urlopen(f"{host}/api/ps", timeout=10).read()).get("models", [])
    except Exception as e:
        return [dict(error=repr(e))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen-local")
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--out", default="runs/apcr/concurrency")
    ap.add_argument("--requests", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--levels", default="1,2,4,8")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    m = OllamaModel(a.model, a.host, think=False)
    dom = MathDomain()
    tasks = load_tasks(generate(1, 4242))[: a.requests]
    msgs = [dom.solve_messages(t.public(), False) for t in tasks]
    meta = dict(model=m.describe(), env_OLLAMA_NUM_PARALLEL=os.environ.get("OLLAMA_NUM_PARALLEL"), gpu_idle_mib=gpu_mem_mib(),
                requests=a.requests, max_tokens=a.max_tokens, start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    m.chat(msgs[0], max_tokens=16)  # load + warm
    meta["gpu_loaded_mib"], meta["ollama_ps"] = gpu_mem_mib(), ollama_ps(a.host)
    results = []
    for c in map(int, a.levels.split(",")):
        peak = [0]

        def call(i):
            r = m.chat(msgs[i], temperature=0.0, seed=i, max_tokens=a.max_tokens)
            g = gpu_mem_mib()
            peak[0] = max(peak[0], g or 0)
            return r
        t = time.perf_counter()
        with ThreadPoolExecutor(c) as ex:
            rs = list(ex.map(call, range(a.requests)))
        wall = time.perf_counter() - t
        comp = sum(r.completion_tokens for r in rs)
        row = dict(concurrency=c, wall_s=round(wall, 3), completion_tokens=comp, prompt_tokens=sum(r.prompt_tokens for r in rs),
                   aggregate_completion_tok_per_s=round(comp / wall, 2), mean_latency_ms=round(statistics.mean(r.latency_ms for r in rs), 1),
                   p95_latency_ms=round(sorted(r.latency_ms for r in rs)[int(0.95 * (len(rs) - 1))], 1),
                   sum_reported_model_s=round(sum(r.model_ms for r in rs) / 1000, 3),
                   reported_over_wall=round(sum(r.model_ms for r in rs) / 1000 / wall, 3), peak_gpu_mib=peak[0],
                   identical_outputs_vs_serial=None, texts=[r.text for r in rs])
        results.append(row)
        print({k: v for k, v in row.items() if k != "texts"}, flush=True)
    base = results[0]["texts"]
    for r in results:
        r["identical_outputs_vs_serial"] = sum(x == y for x, y in zip(base, r["texts"]))
    (out / "concurrency.json").write_text(json.dumps(dict(meta=meta, results=results), indent=1), "utf-8")


if __name__ == "__main__":
    main()
