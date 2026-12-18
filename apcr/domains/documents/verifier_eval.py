"""Offline measurement of the ground-truth-free verifier over stored candidates (no model, no network).

Run: python -m apcr.domains.documents.verifier_eval RAW.jsonl [RAW.jsonl ...] [--config CONFIG.json [--verification MODE]]

Input: rows of the runner's raw.jsonl (apcr.run). Every logged candidate is judged against the row's gold with the
domain's scorer. By default the logged `verified` flag is used (None where the strategy did not verify: Direct,
refinement and sampling never do). With --config, the tasks are rebuilt from the config and every candidate is
re-verified from its stored answer and JSON note under --verification (default: the domain default), so one set of
stored outputs can be measured under either rule.

Per stratum (meta['stratum'], or generator.STRATUM of the gold type for rows written before strata existed) and 'all':
  answers            candidates with an extracted answer that is not an abstention
  coverage           verified answers / answers
  precision          correct verified answers / verified answers (None if none verified)
  false_accepts      verified answers that are wrong; false_acceptance = false_accepts / wrong answers
  not_checked        answers whose verified flag is None (verification not run)
  abstentions        explicit abstentions among candidates with an answer; abstention_rate = abstentions / (answers +
                     abstentions); correct_abstentions = abstentions on unanswerable items (on the 'unanswerable'
                     stratum abstention_rate is the abstention correctness)
  final_abstention_rate  share of rows whose final (strategy) answer is an explicit abstention
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from ...domain import Candidate
from . import ABSTAIN, DocumentDomain, _matches, load_tasks
from .generator import STRATUM


def _ratio(a, b):
    return round(a / b, 4) if b else None


def evaluate(rows: list[dict], domain: DocumentDomain | None = None, tasks: dict | None = None) -> dict:
    """rows: raw.jsonl rows. With `domain` and `tasks` ({task id: Task}), candidates are re-verified with
    domain.verify(task.public(), ...) instead of using the logged flag."""
    acc = {}
    for row in rows:
        gold = row["gold"]
        stratum = row["meta"].get("stratum") or STRATUM[gold["type"]]
        final = (row.get("answer") or {}).get("text")
        for c in row["candidates"]:
            a = c.get("answer")
            if not a:
                continue
            verified = c.get("verified")
            if domain is not None:
                verified = domain.verify(tasks[row["id"]].public(), Candidate(a, c.get("text", ""), c.get("note") or {}))[0]
            correct = _matches(a["text"], gold["answer"])
            for s in (stratum, "all"):
                n = acc.setdefault(s, Counter())
                if a["text"] == ABSTAIN:
                    n["abstentions"] += 1
                    n["correct_abstentions"] += correct
                    continue
                n["answers"] += 1
                n["wrong"] += not correct
                n["verified"] += verified is True
                n["verified_correct"] += verified is True and correct
                n["not_checked"] += verified is None
        for s in (stratum, "all"):
            n = acc.setdefault(s, Counter())
            n["rows"] += 1
            n["final_abstentions"] += final == ABSTAIN
    out = {}
    for s, n in sorted(acc.items()):
        fa = n["verified"] - n["verified_correct"]
        out[s] = dict(rows=n["rows"], answers=n["answers"], coverage=_ratio(n["verified"], n["answers"]),
                      precision=_ratio(n["verified_correct"], n["verified"]), false_accepts=fa, false_acceptance=_ratio(fa, n["wrong"]),
                      not_checked=n["not_checked"], abstentions=n["abstentions"],
                      abstention_rate=_ratio(n["abstentions"], n["answers"] + n["abstentions"]),
                      correct_abstentions=n["correct_abstentions"], final_abstention_rate=_ratio(n["final_abstentions"], n["rows"]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="+")
    ap.add_argument("--config", help="rebuild tasks from this run config and re-verify every candidate")
    ap.add_argument("--verification", choices=DocumentDomain.MODES)
    a = ap.parse_args(argv)
    rows = [json.loads(l) for p in a.raw for l in Path(p).read_text("utf-8").splitlines() if l.strip()]
    domain = tasks = None
    if a.config:
        cfg = json.loads(Path(a.config).read_text("utf-8"))
        opts = dict(cfg.get("domain_options") or {}, **({"verification": a.verification} if a.verification else {}))
        domain, tasks = DocumentDomain(**opts), {t.id: t for t in load_tasks(cfg["tasks"])}
    print(json.dumps(evaluate(rows, domain, tasks), indent=1))


if __name__ == "__main__":
    main()
