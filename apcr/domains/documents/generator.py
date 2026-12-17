"""Seeded generator of controlled long documents about fictional organisations (annual reports, operations manuals,
meeting minutes, service contracts). All names are built from random syllables, so the text is synthetic: no
copyright issues and no answer can be memorised.

Planted content, with exact gold answers and gold evidence sentence ids:
  single_hop       one attribute sentence; a near-duplicate entity ('<X> East depot') carries a different value
  multi_hop        a person -> division fact placed in the first quarter of the sections and an approval rule
                   naming only the division in the last quarter (span >= (sections-1)//2, asserted); a deputy-head
                   sentence for the same division and a decoy division/rule act as distractors
  temporal         an earlier dated value and a later dated superseding value in opposite halves of the document
                   (sometimes the newer statement comes first in reading order); the old value is recorded as
                   `superseded`
  contradiction    two undated statements of one attribute in opposite halves; they conflict (gold
                   'CONFLICT: a vs b') or agree (gold is the single value), at random
  aggregation      3-4 quarterly counts spread evenly over the sections; gold is the sum; a decoy site has counts too
  unanswerable     asks for an attribute of an entity variant (or an approval item) that never appears; gold
                   'NOT IN DOCUMENT', no evidence
Filler sentences use a separate vocabulary (no planted keywords, numbers 2-9 only; planted values are >= 10 and
unique within a document).

Multi-document variant: n_docs > 1 splits the sections into consecutive documents of different genres with ids
'D<k>.S<s>.<n>'; distant-dependency questions then cross documents.

Difficulty knobs: `words` (document length) and `distractors` (distractor density; the default 1 leaves ids, texts,
sentences and questions exactly as before). distractors = d > 1 adds d - 1 more near-duplicates per planted fact where a type has them: depot
variants with other directions (single_hop, at most 3 extra; unanswerable depot form, at most 2 extra), former-head
sentences for the gold division (multi_hop), decoy-plant quarterly counts (aggregation, at most 4 in all).
STRATUM maps each question type to its difficulty stratum (see README.md for the rubric).
"""
import random

from .retrieval import segment

GENRES = {
    "annual report": ["Overview", "Financial summary", "Facilities", "Staffing", "Outlook", "Risk review", "Community", "Sustainability"],
    "operations manual": ["Scope", "Procedures", "Equipment", "Safety", "Maintenance", "Escalation", "Records", "Training"],
    "meeting minutes": ["Attendance", "Previous actions", "Discussion", "Decisions", "Open items", "Any other business"],
    "service contract": ["Definitions", "Services", "Obligations", "Payment terms", "Term and termination", "Liability", "Notices", "Schedules"],
}
SYL = ["ka", "vel", "dor", "mi", "ren", "tas", "lo", "bra", "quin", "sef", "ar", "nol", "tri", "vo", "hal", "den", "mor",
       "ith", "cal", "zen", "pel", "ru", "gan", "sor", "bel", "tor", "wyn", "esk"]
DIRS = ["North", "East", "South", "West"]
ITEMS = ["replacement forklifts", "external translation services", "laboratory reagents", "conference travel", "software licences",
         "temporary staffing", "vehicle leasing", "catering contracts", "office furniture", "legal advice", "security audits", "courier services"]
POLICIES = ["per-trip travel allowance", "single-invoice signing limit", "monthly fuel allowance", "annual training budget per employee",
            "petty cash ceiling", "equipment rental cap"]
KINDS = ["pump", "scanner", "generator", "router", "drill", "compressor"]
QUARTERS = ["first", "second", "third", "fourth"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]

SUBJ = ["The steering group", "The audit team", "The facilities office", "The records unit", "The planning committee",
        "The training coordinator", "The quality panel", "The regional liaison", "The procurement desk", "The editorial board",
        "The night shift", "The safety officer"]
VERB = ["reviewed", "discussed", "summarised", "postponed", "endorsed", "revisited", "documented", "clarified", "circulated", "examined"]
OBJ = ["the draft schedule", "the visitor guidelines", "the archive index", "the signage plan", "the onboarding checklist",
       "the cleaning rota", "the parking arrangements", "the newsletter format", "the printer contract", "the meeting calendar",
       "the inventory labels", "the feedback survey", "the room booking system", "the filing conventions"]
TAIL = ["without objection", "in some detail", "at the request of several members", "ahead of the next cycle", "after a short delay",
        "with minor amendments", "for the second time", "as a routine matter"]
ADJ = ["updated", "finalised", "reviewed", "replaced", "simplified", "reorganised"]
STATE = ["unchanged", "under review", "optional", "on hold", "a priority"]
PERIOD = ["month", "season", "review period", "planning cycle"]
QUAL = ["positive", "mixed", "limited", "encouraging", "neutral"]
FILLER = [
    lambda r: f"{r.choice(SUBJ)} {r.choice(VERB)} {r.choice(OBJ)} {r.choice(TAIL)}.",
    lambda r: f"It was noted that {r.choice(OBJ)} would be {r.choice(ADJ)} by the end of the {r.choice(PERIOD)}.",
    lambda r: f"{r.choice(SUBJ)} reported {r.randint(2, 9)} open questions about {r.choice(OBJ)}.",
    lambda r: f"No further action was required regarding {r.choice(OBJ)}.",
    lambda r: f"Members agreed that {r.choice(OBJ)} should remain {r.choice(STATE)} for now.",
    lambda r: f"{r.choice(SUBJ)} confirmed that {r.choice(OBJ)} had been {r.choice(ADJ)}.",
    lambda r: f"Feedback on {r.choice(OBJ)} was {r.choice(QUAL)} overall, according to {r.choice(SUBJ).lower()}.",
    lambda r: f"A short note on {r.choice(OBJ)} was {r.choice(VERB)} to all teams {r.choice(TAIL)}.",
]
ABSTAIN = "NOT IN DOCUMENT"
# stratum = how the gold answer is supported: one sentence, a bridge-entity chain of two, several independent
# sentences combined, or nothing (abstention is correct)
STRATUM = dict(single_hop="single-hop", temporal="single-hop", multi_hop="two-hop", contradiction="multi-evidence",
               aggregation="multi-evidence", unanswerable="unanswerable")


class _Gen:
    def __init__(self, rng, n_sections):
        self.rng, self.n, self.names, self.used, self.plants = rng, n_sections, set(), set(), []

    def name(self, syl=2):
        while True:
            s = "".join(self.rng.choice(SYL) for _ in range(syl)).capitalize()
            if s not in self.names:
                self.names.add(s)
                return s

    def num(self, lo, hi):
        while True:
            v = self.rng.randint(lo, hi)
            if v not in self.used:
                self.used.add(v)
                return v

    def date(self, year):
        return f"{year}-{self.rng.randint(1, 12):02d}-{self.rng.randint(1, 28):02d}"

    def early(self):
        return self.rng.randint(0, self.n // 4)

    def late(self):
        return self.rng.randint(self.n - 1 - self.n // 4, self.n - 1)

    def first_half(self):
        return self.rng.randint(0, (self.n - 1) // 2)

    def second_half(self):
        return self.rng.randint(self.n // 2 + (self.n % 2), self.n - 1) if self.n > 1 else 0

    def put(self, sec, text):
        self.plants.append((sec, text))
        return text


def _plant(g: _Gen, per_type: int, distractors: int = 1) -> list[dict]:
    extra = distractors - 1  # 0 by default: no extra rng draws, so the default output is unchanged
    rng, qs = g.rng, []
    items, policies, kinds = rng.sample(ITEMS, len(ITEMS)), rng.sample(POLICIES, len(POLICIES)), rng.sample(KINDS, len(KINDS))
    # decoy approval chain shared by the document
    dv = g.name()
    g.put(rng.randrange(g.n), f"{g.name()} {g.name(3)} was appointed head of the {dv} division in {rng.choice(MONTHS)} {rng.randint(2015, 2022)}.")
    g.put(rng.randrange(g.n), f"Requests for {items.pop()} must be approved by the head of the {dv} division.")
    for i in range(per_type):
        x = g.name()
        dirs = rng.sample(DIRS, 2)
        v = g.num(100, 990)
        ev = [g.put(rng.randrange(g.n), f"The {x} depot has a storage capacity of {v} pallets.")]
        g.put(rng.randrange(g.n), f"The {x} {dirs[0]} depot has a storage capacity of {g.num(100, 990)} pallets.")
        for d in [d for d in DIRS if d != dirs[0]][:extra]:
            g.put(rng.randrange(g.n), f"The {x} {d} depot has a storage capacity of {g.num(100, 990)} pallets.")
        qs.append(dict(type="single_hop", question=f"What is the storage capacity, in pallets, of the {x} depot?", answer=str(v), evidence=ev))

        person, deputy, dv, item = f"{g.name()} {g.name(3)}", f"{g.name()} {g.name(3)}", g.name(), items.pop()
        fact = g.put(g.early(), f"{person} was appointed head of the {dv} division in {rng.choice(MONTHS)} {rng.randint(2015, 2022)}.")
        g.put(rng.randrange(g.n), f"{deputy} serves as deputy head of the {dv} division.")
        for _ in range(extra):  # earlier than every appointment year (2015-2022), so the gold stays unambiguous
            g.put(rng.randrange(g.n), f"{g.name()} {g.name(3)} was head of the {dv} division until {rng.randint(2005, 2014)}.")
        rule = g.put(g.late(), f"Requests for {item} must be approved by the head of the {dv} division.")
        qs.append(dict(type="multi_hop", question=f"According to the document, which person must approve requests for {item}? Give the person's full name.",
                       answer=person, evidence=[fact, rule]))

        pol, d1, d2 = policies.pop(), g.date(rng.randint(2019, 2021)), g.date(rng.randint(2022, 2024))
        old, new = g.num(10, 990), g.num(10, 990)
        newer_first = rng.random() < 0.5
        s_old, s_new = (g.second_half(), g.first_half()) if newer_first else (g.first_half(), g.second_half())
        g.put(s_old, f"As of {d1}, the {pol} is {old} credits.")
        ev = g.put(s_new, f"Effective {d2}, the {pol} is {new} credits, replacing the amount set on {d1}.")
        qs.append(dict(type="temporal", question=f"What is the {pol}, in credits, currently in effect according to the document?",
                       answer=str(new), evidence=[ev], superseded=str(old), newer_first=newer_first))

        prod = f"{g.name()} {kinds.pop()}"
        a = g.num(12, 60)
        conflict = rng.random() < 0.5
        b = g.num(12, 60) if conflict else a
        ev = [g.put(g.first_half(), f"The {prod} carries a warranty of {a} months."),
              g.put(g.second_half(), f"The {prod} is covered by a warranty of {b} months.")]
        qs.append(dict(type="contradiction", question=(
            f"Is the warranty period of the {prod} stated consistently in the document? If the statements conflict, answer "
            f"'CONFLICT: <value> vs <value>' in months; if they agree, answer with the single number of months."),
            answer=f"CONFLICT: {a} vs {b}" if conflict else str(a), evidence=ev))

        z, k = g.name(), rng.choice([3, 4])
        counts = [g.num(10, 60) for _ in range(k)]
        secs = [round(j * (g.n - 1) / (k - 1)) for j in range(k)]
        ev = [g.put(s, f"During the {QUARTERS[j]} quarter, the {z} plant logged {c} safety incidents.") for j, (s, c) in enumerate(zip(secs, counts))]
        decoy = g.name()
        for j in range(min(4, 2 + extra)):
            g.put(rng.randrange(g.n), f"During the {QUARTERS[j]} quarter, the {decoy} plant logged {g.num(10, 60)} safety incidents.")
        qs.append(dict(type="aggregation", question=f"What is the total number of safety incidents logged at the {z} plant across all quarters reported in the document?",
                       answer=str(sum(counts)), evidence=ev))

        if rng.random() < 0.5:
            y = g.name()
            g.put(rng.randrange(g.n), f"The {y} depot has a storage capacity of {g.num(100, 990)} pallets.")
            g.put(rng.randrange(g.n), f"The {y} {dirs[0]} depot has a storage capacity of {g.num(100, 990)} pallets.")
            for d in [d for d in DIRS if d not in dirs][:extra]:
                g.put(rng.randrange(g.n), f"The {y} {d} depot has a storage capacity of {g.num(100, 990)} pallets.")
            q = f"What is the storage capacity, in pallets, of the {y} {dirs[1]} depot?"
        else:
            q = f"According to the document, which person must approve requests for {items.pop()}? Give the person's full name."
        qs.append(dict(type="unanswerable", question=q, answer=ABSTAIN, evidence=[]))
    return qs


def generate_document(seed: int, words: int, n_docs: int = 1, per_type: int = 1, distractors: int = 1) -> dict:
    """One document (or a set of n_docs documents) of about `words` words with per_type questions of each type.
    Returns dict(id, words, n_docs, n_sections, distractors, texts, sentences (list of Sent), questions)."""
    if distractors < 1:
        raise ValueError("distractors must be >= 1")
    rng = random.Random(f"documents-{seed}-{words}-{n_docs}-{per_type}")
    n = max(6, words // 170, 2 * n_docs)
    g = _Gen(rng, n)
    qs = _plant(g, per_type, distractors)
    planted_words = sum(len(t.split()) for _, t in g.plants)
    quota = max(30, (words - planted_words) // n)
    sections = []
    for _ in range(n):
        body, w = [], 0
        while w < quota:
            s = rng.choice(FILLER)(rng)
            body.append(s)
            w += len(s.split())
        sections.append(body)
    for sec, text in g.plants:
        sections[sec].insert(rng.randint(0, len(sections[sec])), text)

    org = f"{g.name()} {rng.choice(['Logistics', 'Holdings', 'Cooperative', 'Industries', 'Trust'])}"
    genres = list(GENRES) if n_docs > 1 else [rng.choice(list(GENRES))]
    texts, sents, sec_of = [], [], {}
    for d in range(n_docs):
        genre = genres[d % len(genres)]
        own = [s for s in range(n) if s * n_docs // n == d]
        lines = [f"# {org} {genre.title()}" + (f" (document {d + 1} of {n_docs})" if n_docs > 1 else "")]
        for k, s in enumerate(own):
            titles = GENRES[genre]
            lines.append(f"## {k + 1}. {titles[k % len(titles)]}")
            body = sections[s]
            lines += [" ".join(body[i:i + 5]) for i in range(0, len(body), 5)]
        text = "\n".join(lines)
        texts.append(text)
        prefix = f"D{d + 1}." if n_docs > 1 else ""
        sec_of.update({f"{prefix}S{k + 1}": s for k, s in enumerate(own)})
        sents += segment(text, prefix)

    ids = {}
    for s in sents:
        ids.setdefault(s.text, []).append(s.id)
    for _, t in g.plants:
        assert len(ids[t]) == 1, f"planted sentence not unique or split: {t}"
    for i, q in enumerate(qs):
        q["evidence"] = [ids[t][0] for t in q["evidence"]]
        secs = [sec_of[x.rsplit(".", 1)[0]] for x in q["evidence"]]
        q["span_sections"] = max(secs) - min(secs) if secs else 0
        if q["type"] == "multi_hop":  # the distant-dependency guarantee
            assert q["span_sections"] >= (n - 1) // 2, (q, n)
        q["id"] = f"{q['type']}-{i // 6}"
        q.setdefault("superseded", None)
    dx = f"-{distractors}x" if distractors != 1 else ""
    return dict(id=f"doc{seed}-{words}w-{n_docs}d{dx}", target_words=words, words=sum(len(s.text.split()) for s in sents), n_docs=n_docs,
                n_sections=n, distractors=distractors, texts=texts, sentences=sents, questions=qs)


def generate(seed: int, specs: list[dict], per_type: int = 1) -> list[dict]:
    """specs: [{"words": 2000, "n_docs": 1, "count": 1, "distractors": 1}, ...]; each spec yields `count` documents."""
    out = []
    for j, sp in enumerate(specs):
        for c in range(sp.get("count", 1)):
            out.append(generate_document(seed * 1000 + j * 100 + c, sp["words"], sp.get("n_docs", 1), per_type, sp.get("distractors", 1)))
    return out
