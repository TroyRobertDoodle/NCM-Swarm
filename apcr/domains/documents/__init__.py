"""Long-document question answering domain: answers must cite sentence ids from the document.

Answer object: dict(text=<answer string>, evidence=[sentence ids]). Voting key: the normalized answer only.

Verification (ground-truth-free; reads only the public task: prompt and sentence table, never gold or meta). Two
modes, chosen by DocumentDomain(verification=...):

'provenance' (default): the candidate's JSON line must quote its evidence, and it is verified only if
  1. every evidence entry has an id shown in the prompt (the provided passages) and a quote of >= 3 words that occurs
     verbatim, after whitespace normalisation (case-sensitive), in that sentence;
  2. the quotes contain the answer: a non-numeric answer is a normalized substring of one quote; every number of a
     numeric answer occurs in some quote, or a single-number answer equals a sum taking one number from each quote
     (aggregation);
  3. the quotes are anchored to the question: at least one quote comes from an anchored sentence, i.e. one that
     contains every question term (retrieval.tokenize) that the question's top BM25 sentence contains; every other
     quote shares a bridge term (a capitalized non-initial word or a multi-digit
     number, retrieval.salient_terms) with an anchored quote. For a two-hop question the answer sentence shares no
     words with the question, so it is accepted only together with a quote of the anchored hop that names the same
     bridge entity (e.g. the division): each hop needs a supporting quote, and the bridge appears in both.
  In this mode every prompt asks for the quoted JSON line and extract() always parses it, whatever `structured` is,
  because Direct, refinement and sampling call the domain with structured=False.
'legacy' (the previous behaviour): every cited id must exist; every quote a structured answer attaches to an id must
  be a normalized substring (>= 3 words) of that sentence; and the answer must be supported by the cited sentences:
  every number in it occurs in a cited sentence, or (aggregation) it equals a sum taking one number from each cited
  sentence; a non-numeric answer must be a normalized substring of the cited text.
String rules cannot tell 'deputy head' from 'head', an older value from the current one, or a near-duplicate entity
from the asked one when both are anchored; verifier_eval.py measures the resulting false acceptances per stratum.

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

Strata: task.meta['stratum'] (generator.STRATUM) is logged in raw.jsonl but removed from task.public(), since it
would tell a strategy that a question is unanswerable.
"""
import itertools
import json
import re
from fractions import Fraction

from ...domain import Candidate, Domain, PublicTask, Task
from .generator import ABSTAIN, STRATUM, generate
from .retrieval import BM25, Sent, build_context, context_tokens, estimate_tokens, iterative_context, salient_terms, tokenize

SYSTEM = "You answer questions about long documents using only the document text, and you cite the sentences you used."
FORMAT = ("Each document line starts with a sentence id in square brackets. Answer as briefly as possible (a number, a name, or the "
          "requested phrase; no units). End with exactly two lines:\nFinal answer: <answer>\nEvidence: <comma-separated ids of the "
          f"sentences that support the answer>\nIf the document does not contain the answer, write 'Final answer: {ABSTAIN}' and "
          "'Evidence: none'.")
STRUCT = ('Then output one line of JSON: {"answer": "<same answer>", "evidence": [{"id": "<sentence id>", "quote": "<words copied '
          'exactly from that sentence>"}]}')
QUOTE = ('Then output one line of JSON: {"answer": "<same answer>", "evidence": [{"id": "<sentence id>", "quote": "<words copied '
         'exactly from that sentence>"}]}. Give one entry for every sentence you used, and make the quotes contain the answer. If the '
         'answer depends on a linking fact (for example a rule that names a division and a sentence that names its head), quote both '
         'sentences, each including the linking name.')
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


def _ws(s) -> str:
    return " ".join(str(s).split())


def _bridges(text: str) -> set[str]:
    return {w.lower() for w in salient_terms([text])}


def provenance(task: PublicTask, answer: dict, note: dict) -> tuple[bool, str]:
    """The 'provenance' rule (module docstring). Reads task.prompt and task.public_data only."""
    sents = task.public_data.get("sentences", {})
    ev = note.get("evidence") if isinstance(note, dict) else None
    if not ev:
        return False, "no quoted evidence"
    quotes = []
    for e in ev:
        if not (isinstance(e, dict) and _ws(e.get("quote", ""))):
            return False, "evidence entry without a quote"
        sid, q = str(e.get("id", "")).strip().strip("[]").upper(), _ws(e["quote"])
        if sid not in sents or f"[{sid}]" not in task.prompt:
            return False, f"{sid or '(no id)'} is not among the provided passages"
        if len(q.split()) < 3 or q not in _ws(sents[sid]):
            return False, f"quote not found verbatim in {sid}"
        quotes.append((sid, q))
    qs = [q for _, q in quotes]
    if numbers(answer["text"]):
        ok, why = supported(answer["text"], qs)
        if not ok:
            return False, "answer number not in the quotes"
    elif not (norm(answer["text"]) and any(f" {norm(answer['text'])} " in f" {norm(q)} " for q in qs)):
        return False, "answer text not in any quote"
    ids, question = list(sents), task.prompt.rsplit("Question:", 1)[-1]
    # shortcut: BM25 index rebuilt per call (~ms for 2k-word documents); cache per task id if verification gets hot
    top = BM25([sents[i] for i in ids]).top(question, 1)
    need = set(tokenize(question)) & set(tokenize(sents[ids[top[0]]])) if top else None
    top = {sid for sid, _ in quotes if need and need <= set(tokenize(sents[sid]))}
    anchored = [q for sid, q in quotes if sid in top]
    if not anchored:
        return False, "no quote from a sentence matching the question as fully as its best BM25 match"
    linked = set().union(*map(_bridges, anchored))
    loose = [sid for sid, q in quotes if sid not in top and not _bridges(q) & linked]
    if loose:
        return False, f"quote from {loose[0]} shares no bridge term with a question-anchored quote"
    return True, f"{len(quotes)} verbatim quote(s), answer contained, anchored" + (" via a bridge" if len(anchored) < len(quotes) else "")


class DocumentDomain(Domain):
    name = "documents"
    MODES = ("provenance", "legacy")

    def __init__(self, abstention_verified: bool = False, verification: str = "legacy"):  # legacy default keeps earlier configs reproducible
        if verification not in self.MODES:
            raise ValueError(f"verification must be one of {self.MODES}")
        self.abstention_verified, self.verification = abstention_verified, verification

    def _struct(self, structured: bool) -> str:
        return f"\n{QUOTE}" if self.verification == "provenance" else f"\n{STRUCT}" if structured else ""

    def retrieve(self, task, query: str, budget: int, follow_up=None, hops: int = 2, k: int | None = None) -> str:
        """Iterative-retrieval hook for strategies: a context for `query` from the public sentence table.
        follow_up(question, texts) -> next query (str or list); None uses the model-free salient-term follow-up."""
        sents = [Sent(i, i.rsplit(".", 1)[0], "", t, i.split(".")[0] if i.startswith("D") else "")
                 for i, t in task.public_data["sentences"].items()]
        return iterative_context(sents, query, budget, k, follow_up, hops)

    def solve_messages(self, task, structured):
        user = f"{task.prompt}\n\n{FORMAT}" + self._struct(structured)
        return [dict(role="system", content=SYSTEM), dict(role="user", content=user)]

    def refine_messages(self, task, previous):
        user = (f"{task.prompt}\n\nA previous answer:\n---\n{previous.text[-2000:]}\n---\nCheck it against the cited sentences and the "
                f"rest of the document (later statements may supersede earlier ones). Correct it if needed; otherwise confirm it. {FORMAT}"
                + self._struct(False))
        return [dict(role="system", content=SYSTEM), dict(role="user", content=user)]

    def exchange_messages(self, task, digest):
        user = (f"{task.prompt}\n\nOther readers proposed these candidate answers. Any of them may be wrong, and a single dissenting "
                f"answer may be the correct one:\n{digest}\n\nAnswer the question yourself from the document, using the candidates only "
                f"to look for possible mistakes. {FORMAT}" + self._struct(True))
        return [dict(role="system", content=SYSTEM), dict(role="user", content=user)]

    def extract(self, text, structured):
        note, ans, ev = {}, None, []
        if structured or self.verification == "provenance":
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
        if self.verification == "provenance":
            return provenance(task, a, cand.note)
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


class DocTask(Task):
    """A Task whose public view drops the stratum label (it reveals unanswerable questions)."""

    def public(self) -> PublicTask:
        p = super().public()
        p.meta.pop("stratum", None)
        return p


def load_tasks(src: dict) -> list[Task]:
    """src: {"source": "documents", "seed", "documents": [{"words", "n_docs", "count", "distractors"}], "per_type",
    "context": auto|auto-twohop|full|bm25|twohop, "token_budget", "top_k", "strata": [optional subset of STRATUM values]}.
    Context is built per question (BM25 uses the question as the query)."""
    tasks, keep = [], set(src.get("strata") or STRATUM.values())
    if keep - set(STRATUM.values()):
        raise ValueError(f"unknown strata {sorted(keep - set(STRATUM.values()))}")
    for doc in generate(src["seed"], src["documents"], src.get("per_type", 1)):
        sents = doc["sentences"]
        table = {s.id: s.text for s in sents}
        for q in doc["questions"]:
            if STRATUM[q["type"]] not in keep:
                continue
            ctx, mode = build_context(sents, q["question"], src.get("token_budget", 5000), src.get("context", "auto"), src.get("top_k"))
            prompt = f"{ctx}\n\nQuestion: {q['question']}"
            gold = {k: q[k] for k in ("type", "answer", "evidence", "superseded", "span_sections")}
            dx = f"-{doc['distractors']}x" if doc["distractors"] != 1 else ""
            meta = dict(level=f"{doc['target_words']}w-{doc['n_docs']}d{dx}", doc=doc["id"], words=doc["words"], n_docs=doc["n_docs"],
                        distractors=doc["distractors"], stratum=STRATUM[q["type"]], context=mode, context_tokens=estimate_tokens(ctx),
                        doc_tokens=context_tokens(sents))
            tasks.append(DocTask(f"{doc['id']}-{q['id']}", prompt, gold, meta, dict(sentences=table)))
    return tasks
