"""Offline measurement of the code verifier on stored candidates (no model calls).

Usage: python -m apcr.domains.code.verifier_eval <raw.jsonl> [...] --tasks <tasks.jsonl> [--reverify] [--self-tests]

Input: rows of the runner's raw.jsonl (one row per task, `candidates` as written by the strategies). For every candidate,
`verified` is the stored value when there is one (arms that verify, e.g. apcr); otherwise, or with --reverify, it is
recomputed with CodeDomain.verify (public examples only). `correct` is CodeDomain.score on the task's hidden tests,
read from the tasks file. Both run candidate code in the sandbox only. A candidate without code counts as unverified
and incorrect; verify() returning None (task without public examples) counts as unverified.

Reported per file, overall and per difficulty level (meta.level):
  candidate_coverage      verified candidates / candidates
  task_coverage           tasks with at least one verified candidate / tasks
  precision               correct verified candidates / verified candidates
  false_acceptance_rate   verified incorrect candidates / incorrect candidates
  recall                  verified correct candidates / correct candidates
A ratio with an empty denominator is None.
"""
import argparse
import json
from pathlib import Path

from ... import checkpoint as ckpt
from ...domain import Candidate
from . import CodeDomain, load_tasks


def _ratio(a, b):
    return a / b if b else None


def _metrics(recs: list[tuple]) -> dict:
    """recs: (task_id, level, verified, correct) per candidate."""
    ver = [r for r in recs if r[2]]
    tp = sum(1 for r in ver if r[3])
    correct = sum(1 for r in recs if r[3])
    wrong = len(recs) - correct
    tasks = {r[0] for r in recs}
    tasks_ver = {r[0] for r in ver}
    return dict(candidates=len(recs), verified=len(ver), correct=correct, verified_correct=tp, false_acceptances=len(ver) - tp,
                tasks=len(tasks), tasks_with_verified=len(tasks_ver),
                candidate_coverage=_ratio(len(ver), len(recs)), task_coverage=_ratio(len(tasks_ver), len(tasks)),
                precision=_ratio(tp, len(ver)), false_acceptance_rate=_ratio(len(ver) - tp, wrong), recall=_ratio(tp, correct))


def measure(rows: list[dict], tasks: list, domain: CodeDomain | None = None, reverify: bool = False) -> dict:
    domain = domain or CodeDomain()
    by_id = {t.id: t for t in tasks}
    score_cache, recs = {}, []
    for row in rows:
        t = by_id[row["id"]]
        level = str(t.meta.get("level", "-"))
        for c in row.get("candidates") or []:
            code = c.get("answer")
            if not isinstance(code, str):
                recs.append((t.id, level, False, False))
                continue
            v = c.get("verified")
            if reverify or v is None:
                v = domain.verify(t.public(), Candidate(code, c.get("text") or "", c.get("note") or {}))[0]
            k = (t.id, domain.key(code))  # score depends only on the code, so syntactic duplicates are scored once
            if k not in score_cache:
                score_cache[k] = bool(domain.score(t, code))
            recs.append((t.id, level, bool(v), score_cache[k]))
    levels = sorted({r[1] for r in recs})
    return dict(overall=_metrics(recs), by_level={lv: _metrics([r for r in recs if r[1] == lv]) for lv in levels})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="+", help="raw.jsonl files written by apcr.run")
    ap.add_argument("--tasks", required=True, help="the code_jsonl task file the run used")
    ap.add_argument("--reverify", action="store_true", help="recompute verify() even where a stored result exists")
    ap.add_argument("--self-tests", action="store_true", help="recompute with the self_tests domain option (only where verify() is recomputed; combine with --reverify)")
    a = ap.parse_args(argv)
    tasks = load_tasks([json.loads(l) for l in Path(a.tasks).read_text("utf-8").splitlines() if l.strip()])
    domain = CodeDomain(self_tests=a.self_tests)
    out = {}
    for p in a.raw:
        out[p] = measure(ckpt.read_rows(Path(p)), tasks, domain, a.reverify)
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
