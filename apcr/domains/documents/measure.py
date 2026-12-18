"""Offline gold-evidence recall of the context builders (retrieval only: no model, no network).

Run: python -m apcr.domains.documents.measure  -> writes retrieval_recall.json next to this file.
For every answerable question it records which share of the gold evidence ids appear in the context ('recall') and
whether all of them do ('complete'). 'full' is the whole document and only counts where it fits the budget; 'bm25' and
'twohop' are forced (used even when the full document would fit) so all documents compare like for like.
"""
import json
import time
from pathlib import Path

from .generator import generate
from .retrieval import BM25, context_tokens, estimate_tokens, iterative_context, topk_context

PILOT = [{"words": 2000, "n_docs": 1, "count": 2}, {"words": 2000, "n_docs": 3, "count": 2}, {"words": 8000, "n_docs": 1, "count": 2}]


STRESS = [{"words": 32000, "n_docs": 1, "count": 1}, {"words": 32000, "n_docs": 3, "count": 1}]
SEEDS = (9101, 9102, 9103, 9104, 9105)


def measure(seeds=SEEDS, specs=PILOT, budgets=(5500, 1500), per_type=1, k=None) -> dict:
    acc = {}  # (budget, method, type) -> [recalls], [completes], [tokens]
    fits = {b: [0, 0] for b in budgets}
    for seed in seeds:
        for doc in generate(seed, specs, per_type):
            sents = doc["sentences"]
            idx = BM25([s.text for s in sents])
            doc_tokens = context_tokens(sents)
            for b in budgets:
                fits[b][0] += doc_tokens <= b
                fits[b][1] += 1
                for q in doc["questions"]:
                    if not q["evidence"]:
                        continue
                    ctxs = dict(bm25=topk_context(sents, q["question"], b, k, index=idx),
                                twohop=iterative_context(sents, q["question"], b, k, index=idx))
                    if doc_tokens <= b:
                        ctxs["full"] = None
                    for m, ctx in ctxs.items():
                        hit = sum(ctx is None or f"[{i}]" in ctx for i in q["evidence"]) / len(q["evidence"])
                        for t in (q["type"], "all"):
                            r = acc.setdefault((b, m, t), ([], [], []))
                            r[0].append(hit)
                            r[1].append(hit == 1)
                            r[2].append(doc_tokens if ctx is None else estimate_tokens(ctx))
    out = dict(seeds=list(seeds), specs=specs, per_type=per_type, top_k=k,
               note="gold-evidence recall of the context only (no model); unanswerable questions have no evidence and are excluded",
               budgets={})
    for (b, m, t), (rec, comp, tok) in sorted(acc.items(), key=lambda kv: str(kv[0])):
        out["budgets"].setdefault(str(b), dict(full_fits=f"{fits[b][0]}/{fits[b][1]} documents", methods={}))
        out["budgets"][str(b)]["methods"].setdefault(m, {})[t] = dict(
            n=len(rec), recall=round(sum(rec) / len(rec), 3), complete=round(sum(comp) / len(comp), 3), mean_tokens=round(sum(tok) / len(tok)))
    return out


if __name__ == "__main__":
    t0 = time.time()
    res = dict(pilot=measure(), pilot_top3=measure(k=3), stress_32k=measure(specs=STRESS, per_type=3))
    res["seconds"] = round(time.time() - t0, 1)
    path = Path(__file__).with_name("retrieval_recall.json")
    path.write_text(json.dumps(res, indent=1) + "\n", "utf-8")
    for name, r in res.items():
        if name == "seconds":
            continue
        for b, v in r["budgets"].items():
            print(name, b, v["full_fits"])
            for m, types in v["methods"].items():
                print(f"  {m:7}", "  ".join(f"{t}={d['recall']:.2f}/{d['complete']:.2f}/{d['mean_tokens']}" for t, d in types.items()))
    print(f"{res['seconds']}s -> {path}")
