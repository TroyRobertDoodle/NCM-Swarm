"""Standard-library retrieval utilities for long documents: segmentation with stable sentence ids, a BM25 retriever,
a token estimate, and context builders (full, top-k retrieval, two-hop / iterative retrieval, map-reduce chunks).

Top-k BM25 misses bridging facts that share no words with the question (multi-hop: the person -> division sentence).
Two-hop retrieval re-queries with the salient terms (names, numbers) of the first hop's best sentences; see
measure.py and retrieval_recall.json for its offline gold-evidence recall.

Document text format: a line '# <title>' names a document, a line '## <heading>' starts a section, every other
non-empty line is prose. Sentence ids are '<prefix>S<section>.<n>' (1-based, n restarts per section), e.g. 'S12.4'
or, with prefix 'D2.', 'D2.S12.4'. The same text always yields the same ids.

Token estimate: ceil(max(words * 4/3, chars / 4)), i.e. the usual ~0.75 words/token and ~4 chars/token rules for
English BPE tokenizers, taking the larger. It is an approximation, not the model's tokenizer; sentence-id tags make
real counts run higher, so leave headroom when choosing budgets.
"""
import math
import re
from collections import Counter
from itertools import zip_longest
from typing import NamedTuple

SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
WORD = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to in on at by for and or is are was were be been it its this that with as from which who what "
           "how many much does do did according document documents give answer".split())


class Sent(NamedTuple):
    id: str
    section: str   # section id, e.g. 'S12' or 'D2.S12'
    heading: str
    text: str
    doc: str       # document title ('' if none)


def estimate_tokens(text: str) -> int:
    return math.ceil(max(len(text.split()) * 4 / 3, len(text) / 4))


def segment(text: str, prefix: str = "") -> list[Sent]:
    out, doc, sec, heading, n = [], "", 0, "", 0
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("# "):
            doc = line[2:].strip()
            continue
        if line.startswith("## "):
            sec, heading, n = sec + 1, line[3:].strip(), 0
            continue
        if sec == 0:  # prose before the first heading gets an untitled section
            sec = 1
        for s in SPLIT.split(line):
            n += 1
            out.append(Sent(f"{prefix}S{sec}.{n}", f"{prefix}S{sec}", heading, s, doc))
    return out


def tokenize(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOP]


class BM25:
    """Okapi BM25 over a list of texts (k1=1.5, b=0.75, idf = ln(1 + (N - df + 0.5) / (df + 0.5)))."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.tf = [Counter(tokenize(t)) for t in texts]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / len(self.len) if self.len else 0
        df = Counter(w for c in self.tf for w in c)
        n = len(texts)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> list[float]:
        q = [w for w in tokenize(query) if w in self.idf]
        out = []
        for tf, n in zip(self.tf, self.len):
            norm = self.k1 * (1 - self.b + self.b * n / self.avg) if self.avg else self.k1
            out.append(sum(self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in q if w in tf))
        return out

    def top(self, query: str, k: int) -> list[int]:
        """Indices of the k best-scoring texts (score > 0), best first; ties keep document order."""
        s = self.scores(query)
        return [i for i in sorted(range(len(s)), key=lambda i: (-s[i], i)) if s[i] > 0][:k]


def _lines(sents: list[Sent]) -> list[str]:
    lines, doc, sec = [], None, None
    for s in sents:
        if s.doc != doc:
            doc, sec = s.doc, None
            if s.doc:
                lines.append(f"# {s.doc}")
        if s.section != sec:
            sec = s.section
            lines.append(f"## {s.section} {s.heading}".rstrip())
        lines.append(f"[{s.id}] {s.text}")
    return lines


def render(sents: list[Sent]) -> str:
    return "\n".join(_lines(sents))


def context_tokens(sents: list[Sent]) -> int:
    """Per-line sum of estimates; never below estimate_tokens(render(sents)), so budget checks are conservative."""
    return sum(estimate_tokens(l + "\n") for l in _lines(sents))


def full_context(sents: list[Sent], budget: int) -> str | None:
    """The whole document, or None if it does not fit the token budget."""
    return render(sents) if context_tokens(sents) <= budget else None


def _fill(sents: list[Sent], order: list[int], budget: int) -> list[Sent]:
    """Take sentences in priority `order` (duplicates skipped) until the next one would exceed the budget; return them in
    document order. Costs are counted incrementally (line + first doc/section heading) and equal context_tokens()."""
    chosen, used, docs, secs = set(), 0, set(), set()
    for i in order:
        if i in chosen:
            continue
        s = sents[i]
        cost = estimate_tokens(f"[{s.id}] {s.text}\n")
        if s.doc and s.doc not in docs:
            cost += estimate_tokens(f"# {s.doc}\n")
        if s.section not in secs:
            cost += estimate_tokens(f"## {s.section} {s.heading}".rstrip() + "\n")
        if used + cost > budget:
            break
        used += cost
        chosen.add(i)
        docs.add(s.doc)
        secs.add(s.section)
    return [sents[j] for j in sorted(chosen)]


def topk_context(sents: list[Sent], query: str, budget: int, k: int | None = None, index: BM25 | None = None) -> str:
    """BM25 top-k sentences (all that fit if k is None), shown in document order under their headings."""
    index = index or BM25([s.text for s in sents])
    return render(_fill(sents, index.top(query, k or len(sents)), budget))


TERM = re.compile(r"\b[A-Z][a-z]+\b|\b\d[\d-]*\d\b")  # capitalized names and numbers/dates of >= 2 digits


def salient_terms(texts: list[str], query: str = "") -> list[str]:
    """Bridging terms for a follow-up query: capitalized words (not sentence-initial) and multi-digit numbers/dates from
    the texts that are not already in the query, in first-seen order. Model-free and deterministic."""
    seen, out = set(tokenize(query)), []
    for t in texts:
        for m in TERM.finditer(t):
            w = m.group()
            if m.start() and w.lower() not in seen and w.lower() not in STOP:
                seen.add(w.lower())
                out.append(w)
    return out


def default_follow_up(question: str, texts: list[str]) -> list[str]:
    """One query per seed sentence (its salient terms): a pooled query lets short distractors that share one seed's
    name (e.g. 'deputy head of the X division') outrank the bridging fact under a tight top-k."""
    return [" ".join(salient_terms([t], question)) for t in texts]


def iterative_context(sents: list[Sent], query: str, budget: int, k: int | None = None, follow_up=None, hops: int = 2,
                      seed_k: int = 5, index: BM25 | None = None) -> str:
    """Multi-hop retrieval. Hop 1 ranks sentences for the question; each later hop ranks them for the follow-up
    query (or queries) returned by follow_up(question, texts of the previous hop's top seed_k sentences): a string or a
    list of strings, whose top-k rankings are interleaved; an empty result stops. The default follow_up is model-free
    (salient_terms); a strategy may pass one that asks a model for the next query. Priority when filling the budget:
    hop-1 top seed_k, then every later hop, then the rest of hop 1."""
    index = index or BM25([s.text for s in sents])
    follow_up = follow_up or default_follow_up
    ranks = [index.top(query, k or len(sents))]
    for _ in range(hops - 1):
        qs = follow_up(query, [sents[i].text for i in ranks[-1][:seed_k]])
        qs = [q for q in ([qs] if isinstance(qs, str) else qs or []) if q]
        if not qs:
            break
        tiers = zip_longest(*[index.top(q, k or len(sents)) for q in qs])
        ranks.append(list(dict.fromkeys(i for tier in tiers for i in tier if i is not None)))
    order = ranks[0][:seed_k] + [i for r in ranks[1:] for i in r] + ranks[0][seed_k:]
    return render(_fill(sents, order, budget))


def chunks(sents: list[Sent], budget: int) -> list[list[Sent]]:
    """Map-reduce helper: contiguous chunks in document order, each within the token budget."""
    out, cur = [], []
    for s in sents:
        if cur and context_tokens(cur + [s]) > budget:
            out.append(cur)
            cur = []
        cur.append(s)
    if cur:
        out.append(cur)
    return out


def chunk_contexts(sents: list[Sent], budget: int) -> list[str]:
    return [render(c) for c in chunks(sents, budget)]


def build_context(sents: list[Sent], query: str, budget: int, mode: str = "auto", k: int | None = None) -> tuple[str, str]:
    """mode 'full' (error if it does not fit), 'bm25' (top-k), 'twohop' (model-free two-hop retrieval), 'auto' (full if
    it fits, else bm25) or 'auto-twohop' (full if it fits, else twohop). Returns (context, mode used)."""
    if mode in ("full", "auto", "auto-twohop"):
        text = full_context(sents, budget)
        if text is not None:
            return text, "full"
        if mode == "full":
            raise ValueError(f"document ({context_tokens(sents)} est. tokens) exceeds budget {budget}")
        mode = "bm25" if mode == "auto" else "twohop"
    if mode == "bm25":
        return topk_context(sents, query, budget, k), "bm25"
    if mode == "twohop":
        return iterative_context(sents, query, budget, k), "twohop"
    raise ValueError(f"unknown context mode {mode}")
