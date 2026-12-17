"""Long-document question answering domain: answers must cite sentence ids from the document.

Answer object: dict(text=<answer string>, evidence=[sentence ids]). Voting key: the normalized answer only.

Verification (ground-truth-free; uses only the document, which is public): every cited id must exist; every quote a
structured answer attaches to an id must be a normalized substring (>= 3 words) of that sentence; and the answer must
be supported by the cited sentences: every number in it occurs in a cited sentence, or (aggregation) it equals a sum
taking one number from each cited sentence; a non-numeric answer must be a normalized substring of the cited text.

Abstentions: absence cannot be checked by string match, so by default an explicit abstention ('NOT IN DOCUMENT')
verifies as None ("not checkable"), not True: it never counts as verified support, and an APCR controller cannot
settle on two agreeing (possibly wrong) abstentions. Strategies may still return one: Direct, refine and sampling do
not verify, and APCR with abstain != 'strict' falls back to a plain plurality when nothing verified. Trade-off for
unanswerable questions: under APCR strict + verify they end in a strategy-level abstention (answer None, scored
wrong, since scoring needs the explicit text), or worse in a verified wrong answer when a worker cites a near-duplicate
sentence that contains the number it gives. DocumentDomain(abstention_verified=True) restores the old behaviour
(abstentions verified: unanswerable questions can be won, at the price of settling on wrong abstentions).

Scoring (gold): normalized exact match. Numeric golds compare the set of numbers in the answer to {gold}; contradiction
golds 'CONFLICT: a vs b' need the word 'conflict' and exactly {a, b}; unanswerable golds need an explicit abstention
(a parse failure or a strategy-level abstention, answer None, is scored wrong). score() also records evidence
recall/precision and whether the answer used the superseded value as task.gold['score'] (a new gold dict is bound,
the old one is not mutated). The answer is left untouched: strategies return the same dict object that sits in their
candidate list, so writing into it would make one candidate look gold-scored. The runner logs task.gold after
scoring, so the entry lands in raw.jsonl as row['gold']['score'].

Context: load_tasks builds it per question (src 'context': full | bm25 | twohop | auto | auto-twohop, see
retrieval.build_context). Strategies can retrieve more with DocumentDomain.retrieve(task, query, budget, follow_up=...),
e.g. with a model-written follow-up query (iterative retrieval); the default is model-free.
"""
import itertools
import json
import re
from fractions import Fraction

from ...domain import Candidate, Domain, PublicTask, Task
from .generator import ABSTAIN, generate
from .retrieval import Sent, build_context, context_tokens, estimate_tokens, iterative_context

SYSTEM = "You answer questions about long documents using only the document text, and you cite the sentences you used."
FORMAT = ("Each document line starts with a sentence id in square brackets. Answer as briefly as possible (a number, a name, or the "
          "requested phrase; no units). End with exactly two lines:\nFinal answer: <answer>\nEvidence: <comma-separated ids of the "
          f"sentences that support the answer>\nIf the document does not contain the answer, write 'Final answer: {ABSTAIN}' and "
          "'Evidence: none'.")
STRUCT = ('Then output one line of JSON: {"answer": "<same answer>", "evidence": [{"id": "<sentence id>", "quote": "<words copied '
          'exactly from that sentence>"}]}')
_FINAL = re.compile(r"final answer\s*[:=]\s*(.+)", re.I)
_EVID = re.compile(r"evidence\s*[:=]\s*(.+)", re.I)
_ID = re.compile(r"\b(?:D\d+\.)?S\d+\.\d+\b", re.I)
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_ABST = re.compile(r"not in (?:the )?documents?|not (?:stated|mentioned|specified|given|provided)|cannot be determined|unanswerable|"
                   r"no information", re.I)
_ARTICLES = re.compile(r"\b(?:a|an|the)\b")


def norm(s: str) -> str:
    return " ".join(_ARTICLES.sub(" ", re.sub(r"[^a-z0-9]+", " ", str(s).lower())).split())


def numbers(s: str) -> list[Fraction]:
    out = []
    for m in _NUM.findall(str(s)):
        try:
            out.append(Fraction(m.replace(",", "")))
        except ValueError:
            pass
    return out


def supported(answer: str, cited: list[str]) -> tuple[bool, str]:
    nums = numbers(answer)
    if nums:
        cited_nums = [numbers(c) for c in cited]
        pool = {n for ns in cited_nums for n in ns}
        if all(n in pool for n in nums):
            return True, "numbers found in cited sentences"
        if len(nums) == 1 and len(cited) >= 2:
            # shortcut: at most 10000 combinations are tried; fine for <= ~6 cited sentences with a few numbers each
            for combo in itertools.islice(itertools.product(*[ns or [0] for ns in cited_nums]), 10000):
                if sum(combo) == nums[0]:
                    return True, "sum of one number per cited sentence"
        return False, "answer number not supported by cited sentences"
    a = norm(answer)
    return (bool(a) and a in norm(" ".join(cited))), "answer text in cited sentences" if a else "empty answer"


def _matches(text, gold: str) -> bool:
    if text is None:
        return False
    if gold == ABSTAIN or text == ABSTAIN:
        return text == gold
    conflict = "conflict" in text.lower()
    if gold.startswith("CONFLICT"):
        return conflict and set(numbers(text)) == set(numbers(gold))
    if re.fullmatch(r"\d+", gold):
        return not conflict and set(numbers(text)) == {Fraction(gold)}
    return norm(text) == norm(gold)


class DocumentDomain(Domain):
    name = "documents"

    def __init__(self, abstention_verified: bool = False):
        self.abstention_verified = abstention_verified

    def retrieve(self, task, query: str, budget: int, follow_up=None, hops: int = 2, k: int | None = None) -> str:
        """Iterative-retrieval hook for strategies: a context for `query` from the public sentence table.
        follow_up(question, texts) -> next query (str or list); None uses the model-free salient-term follow-up."""
        sents = [Sent(i, i.rsplit(".", 1)[0], "", t, i.split(".")[0] if i.startswith("D") else "")
                 for i, t in task.public_data["sentences"].items()]
        return iterative_context(sents, query, budget, k, follow_up, hops)

    def solve_messages(self, task, structured):
        user = f"{task.prompt}\n\n{FORMAT}" + (f"\n{STRUCT}" if structured else "")
        return [dict(role="system", content=SYSTEM), dict(role="user", content=user)]

    def refine_messages(self, task, previous):
        user = (f"{task.prompt}\n\nA previous answer:\n---\n{previous.text[-2000:]}\n---\nCheck it against the cited sentences and the "
                f"rest of the document (later statements may supersede earlier ones). Correct it if needed; otherwise confirm it. {FORMAT}")
        return [dict(role="system", content=SYSTEM), dict(role="user", content=user)]

    def exchange_messages(self, task, digest):
        user = (f"{task.prompt}\n\nOther readers proposed these candidate answers. Any of them may be wrong, and a single dissenting "
                f"answer may be the correct one:\n{digest}\n\nAnswer the question yourself from the document, using the candidates only "
                f"to look for possible mistakes. {FORMAT}\n{STRUCT}")
        return [dict(role="system", content=SYSTEM), dict(role="user", content=user)]

    def extract(self, text, structured):
        note, ans, ev = {}, None, []
        if structured:
            for line in reversed(text.strip().splitlines()):
                line = line.strip().strip("`")
                if line.startswith("{") and line.endswith("}"):
                    try:
                        note = json.loads(line)
                    except json.JSONDecodeError:
                        note = {}
                    break
            if isinstance(note, dict) and str(note.get("answer", "")).strip():
                ans = str(note["answer"]).strip()
                ev = [str(e.get("id", "")) if isinstance(e, dict) else str(e) for e in note.get("evidence") or []]
        note = note if isinstance(note, dict) else {}
        if ans is None:
            m = _FINAL.findall(text)
            ans = m[-1].strip().strip("*").strip().strip("\"'").strip() if m else None
        if not ev:
            m = _EVID.findall(text)
            ev = _ID.findall(m[-1]) if m else []
        if not ans:
            return Candidate(None, text, note)
        ev = list(dict.fromkeys(e.strip().upper() for e in ev if e.strip()))
        if _ABST.search(ans):
            ans, ev = ABSTAIN, []
        return Candidate(dict(text=ans, evidence=ev), text, note)

    def key(self, answer):
        t = answer["text"]
        if t == ABSTAIN:
            return ABSTAIN
        nums = numbers(t)
        return ("conflict" in t.lower(), tuple(sorted(set(nums)))) if nums else norm(t)

    def verify(self, task, cand):
        a = cand.answer
        if a is None:
            return None, "no answer"
        if a["text"] == ABSTAIN:
            if self.abstention_verified:
                return True, "explicit abstention (accepted by configuration; absence is not string-checkable)"
            return None, "explicit abstention: absence is not string-checkable, so it is not verified"
        sents = task.public_data.get("sentences", {})
        if not a["evidence"]:
            return False, "no evidence cited"
        missing = [i for i in a["evidence"] if i not in sents]
        if missing:
            return False, f"unknown sentence ids {missing[:5]}"
        for e in cand.note.get("evidence") or []:
            if isinstance(e, dict) and e.get("quote"):
                sid, q = str(e.get("id", "")).strip().upper(), norm(e["quote"])
                if sid not in sents or len(q.split()) < 3 or q not in norm(sents[sid]):
                    return False, f"quote not found in {sid}"
        return supported(a["text"], [sents[i] for i in a["evidence"]])

    def score_detail(self, task: Task, answer) -> dict:
        g = task.gold
        text = answer["text"] if answer else None
        cited, gold_ev = set(answer["evidence"]) if answer else set(), set(g["evidence"])
        hit = len(cited & gold_ev)
        return dict(type=g["type"], correct=_matches(text, g["answer"]), explicit_abstention=text == ABSTAIN,
                    evidence_recall=hit / len(gold_ev) if gold_ev else None, evidence_precision=hit / len(cited) if cited else None,
                    used_superseded=bool(text and g.get("superseded") and Fraction(g["superseded"]) in numbers(text)))

    def score(self, task: Task, answer):
        d = self.score_detail(task, answer)
        task.gold = {**task.gold, "score": d}  # rebind, never mutate: the answer dict is shared with the candidate list
        return d["correct"]


def load_tasks(src: dict) -> list[Task]:
    """src: {"source": "documents", "seed", "documents": [{"words", "n_docs", "count"}], "per_type",
    "context": auto|auto-twohop|full|bm25|twohop, "token_budget", "top_k"}. Context is built per question (BM25 uses the question as the query)."""
    tasks = []
    for doc in generate(src["seed"], src["documents"], src.get("per_type", 1)):
        sents = doc["sentences"]
        table = {s.id: s.text for s in sents}
        for q in doc["questions"]:
            ctx, mode = build_context(sents, q["question"], src.get("token_budget", 5000), src.get("context", "auto"), src.get("top_k"))
            prompt = f"{ctx}\n\nQuestion: {q['question']}"
            gold = {k: q[k] for k in ("type", "answer", "evidence", "superseded", "span_sections")}
            meta = dict(level=f"{doc['target_words']}w-{doc['n_docs']}d", doc=doc["id"], words=doc["words"], n_docs=doc["n_docs"],
                        context=mode, context_tokens=estimate_tokens(ctx), doc_tokens=context_tokens(sents))
            tasks.append(Task(f"{doc['id']}-{q['id']}", prompt, gold, meta, dict(sentences=table)))
    return tasks
