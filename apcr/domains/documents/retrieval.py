"""Standard-library retrieval utilities for long documents: segmentation with stable sentence ids, a BM25 retriever,
a token estimate, and context builders (full, top-k retrieval, map-reduce chunks).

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


def topk_context(sents: list[Sent], query: str, budget: int, k: int | None = None, index: BM25 | None = None) -> str:
    """BM25 top-k sentences (all that fit if k is None), shown in document order under their headings."""
    index = index or BM25([s.text for s in sents])
    chosen = []
    for i in index.top(query, k or len(sents)):
        trial = sorted(chosen + [i])
        if context_tokens([sents[j] for j in trial]) > budget:
            break
        chosen = trial
    return render([sents[j] for j in chosen])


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
    """mode 'full' (error if it does not fit), 'bm25' (top-k), or 'auto' (full if it fits, else bm25).
    Returns (context, mode used)."""
    if mode in ("full", "auto"):
        text = full_context(sents, budget)
        if text is not None:
            return text, "full"
        if mode == "full":
            raise ValueError(f"document ({context_tokens(sents)} est. tokens) exceeds budget {budget}")
    elif mode != "bm25":
        raise ValueError(f"unknown context mode {mode}")
    return topk_context(sents, query, budget, k), "bm25"
