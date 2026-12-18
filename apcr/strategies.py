"""Inference strategies. Baselines (mandatory): Direct, SequentialRefine, IndependentSampling (with majority vote).
Experimental: APCR, an adaptive controller over parallel workers with optional structured exchange and
ground-truth-free verification. Every component of APCR can be switched off for ablations.

All strategies share one model object (one loaded model; logical agents are just calls) and one Ledger per task,
so aggregate cost (tokens, calls, backend compute time) is recorded alongside wall-clock time.
Token limits are checked before each call; calls already in flight may overshoot by at most
(concurrency x max_tokens). Reported spend is always the actual spend.
"""
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .budget import Budget, BudgetExceeded, Ledger
from .domain import Candidate, Domain, PublicTask
from .models import Model


@dataclass
class Gen:
    temperature: float = 0.0
    max_tokens: int = 512


@dataclass
class Outcome:
    answer: object
    abstained: bool
    stop_reason: str
    candidates: list = field(default_factory=list)
    decisions: list = field(default_factory=list)
    cost: dict = field(default_factory=dict)
    events: list = field(default_factory=list)


def _call(model: Model, ledger: Ledger, role: str, messages, gen: Gen, seed: int):
    ledger.check()
    c = model.chat(messages, temperature=gen.temperature, seed=seed, max_tokens=gen.max_tokens)
    ledger.record(role, c)
    return c


def _verify(domain: Domain, task, c: Candidate) -> Candidate:
    """Ground-truth-free verification with its CPU/sandbox overhead recorded (c.verify_ms; summed into cost)."""
    import time
    t0 = time.perf_counter()
    c.verified, c.verify_detail = domain.verify(task, c)
    c.verify_ms = (time.perf_counter() - t0) * 1000
    return c


def _cand_dict(c: Candidate, domain: Domain) -> dict:
    from .safe_math import fmt
    ans = c.answer
    try:
        ans = fmt(ans) if ans is not None and hasattr(ans, "denominator") else ans
    except Exception:
        pass
    return dict(worker=c.worker, answer=ans, verified=c.verified, verify_detail=c.verify_detail[:200],
                verify_ms=getattr(c, "verify_ms", None), note=c.note, text=c.text[-1500:])


def _vote(cands: list[Candidate], domain: Domain, weight=None):
    """Plurality over canonical keys; ties broken by earliest first appearance (deterministic)."""
    order, tally = {}, Counter()
    for i, c in enumerate(cands):
        if c.answer is None:
            continue
        k = domain.key(c.answer)
        order.setdefault(k, i)
        tally[k] += weight(c) if weight else 1
    if not tally:
        return None, 0, 0
    best = sorted(tally, key=lambda k: (-tally[k], order[k]))[0]
    second = max([v for k, v in tally.items() if k != best], default=0)
    return best, tally[best], second


class Strategy:
    name = "abstract"

    def __init__(self, model: Model, domain: Domain, budget: Budget | None = None, gen: Gen | None = None, concurrency: int = 1,
                 seed: int = 0, **params):
        self.model, self.domain, self.budget, self.gen, self.concurrency, self.seed = model, domain, budget or Budget(), gen or Gen(), concurrency, seed
        self.params = params

    def config(self) -> dict:
        return dict(strategy=self.name, gen=vars(self.gen), budget=vars(self.budget), concurrency=self.concurrency, **self.params)

    def run(self, task: PublicTask) -> Outcome:
        ledger = Ledger(self.budget)
        try:
            out = self._run(task, ledger)
        except BudgetExceeded as e:  # strategies normally handle this themselves; this is the backstop
            out = Outcome(None, True, f"budget: {e}")
        out.cost, out.events = ledger.summary(), ledger.events
        out.cost["verify_ms"] = sum(c.get("verify_ms") or 0 for c in out.candidates)
        return out

    def _solve(self, task, ledger, worker: str, seed: int, structured: bool, messages=None, gen=None) -> Candidate:
        msgs = messages or self.domain.solve_messages(task, structured)
        c = _call(self.model, ledger, worker, msgs, gen or self.gen, seed)
        cand = self.domain.extract(c.text, structured)
        cand.worker = worker
        return cand

    def _map(self, fn, args: list):
        """Ordered map over calls (parallel if concurrency > 1); fn handles budget refusals itself."""
        if self.concurrency <= 1 or len(args) <= 1:
            return [fn(*a) for a in args]
        with ThreadPoolExecutor(self.concurrency) as ex:
            return list(ex.map(lambda a: fn(*a), args))

    def _parallel(self, fn, args: list):
        """Run calls (in parallel if concurrency > 1). A call refused by the budget yields None; results already paid
        for are kept. Returns (results without the refused ones, whether the budget refused any call)."""
        def one(a):
            try:
                return fn(*a)
            except BudgetExceeded:
                return None
        if self.concurrency <= 1 or len(args) <= 1:
            out = []
            for a in args:
                r = one(a)
                out.append(r)
                if r is None:
                    break  # serial: later calls would be refused too
        else:
            with ThreadPoolExecutor(self.concurrency) as ex:
                out = list(ex.map(one, args))
        kept = [r for r in out if r is not None]
        return kept, len(kept) < len(args)


class Direct(Strategy):
    name = "direct"

    def _run(self, task, ledger):
        c = self._solve(task, ledger, "w0", self.seed, structured=False, gen=Gen(0.0, self.gen.max_tokens))
        return Outcome(c.answer, c.answer is None, "single", [_cand_dict(c, self.domain)])


class SequentialRefine(Strategy):
    """Draft, then up to `rounds` self-review/revise steps. Stops early when the answer is unchanged twice in a row."""
    name = "sequential_refine"

    def _run(self, task, ledger):
        rounds = self.params.get("rounds", 2)
        cur = self._solve(task, ledger, "draft", self.seed, structured=False)
        cands, same, reason = [cur], 0, "rounds"
        for r in range(rounds):
            try:
                c = _call(self.model, ledger, f"refine{r + 1}", self.domain.refine_messages(task, cur), self.gen, self.seed + r + 1)
            except BudgetExceeded:
                reason = "budget"
                break
            nxt = self.domain.extract(c.text, False)
            nxt.worker = f"refine{r + 1}"
            cands.append(nxt)
            if nxt.answer is None:
                continue  # keep the previous answer
            same = same + 1 if cur.answer is not None and self.domain.key(nxt.answer) == self.domain.key(cur.answer) else 0
            cur = nxt
            if self.params.get("early_stop", True) and same >= 1:
                reason = "converged"
                break
        return Outcome(cur.answer, cur.answer is None, reason, [_cand_dict(c, self.domain) for c in cands])


class IndependentSampling(Strategy):
    """n independent samples, plurality vote (self-consistency). With n=1 and temperature 0 this is Direct.
    `structured` + `record_verify`: ask for the structured note and record ground-truth-free verification on every
    sample WITHOUT using it in the vote (a sample pool for offline replay of verifier and stopping policies)."""
    name = "independent_sampling"

    def _run(self, task, ledger):
        n, structured = self.params.get("n", 5), self.params.get("structured", False)
        args = [(task, ledger, f"w{i}", self.seed * 1000 + i, structured) for i in range(n)]
        cands, exhausted = self._parallel(self._solve, args)
        if self.params.get("record_verify", False):
            for c in cands:
                if c.answer is not None:
                    _verify(self.domain, task, c)
        reason = "budget" if exhausted else "all_samples"
        best, top, second = _vote(cands, self.domain)
        abstain = (best is None or (self.params.get("abstain_on_tie", False) and top == second)
                   or top < self.params.get("min_support", 1))  # quorum: too few valid votes for a majority decision
        answer = None if abstain else next(c.answer for c in cands if c.answer is not None and self.domain.key(c.answer) == best)
        return Outcome(answer, abstain, reason, [_cand_dict(c, self.domain) for c in cands],
                       [dict(vote_top=top, vote_second=second, n=len(cands))])


class APCR(Strategy):
    """Adaptive controller over parallel workers.

    Round 0: `initial` workers solve independently (structured output if `structured`).
    After each round: verify every new candidate (ground-truth-free, if `verify`), then stop when `agree` candidates
    share one answer (counting only verified candidates if `verify`), the `early_stop` rule.
    Otherwise add `step` workers. With `exchange`, the new workers see a digest of ALL distinct candidate answers so far
    (minority answers are never dropped; counts are hidden unless `show_counts`, to limit conformity).
    Stops at `max_workers` or when the budget is exhausted. Final decision: the answer with the most verified support
    (or most votes if verification is off); `abstain` = 'strict' abstains unless that support reaches `agree`.
    With `adaptive` off, all `max_workers` run at once (fixed-width ablation).
    """
    name = "apcr"
    DEFAULTS = dict(initial=2, step=2, max_workers=8, agree=2, verify=True, exchange=True, structured=True, adaptive=True,
                    early_stop=True, abstain="strict", show_counts=False)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.params = {**self.DEFAULTS, **self.params}

    def _check(self, task, c: Candidate) -> Candidate:
        if self.params["verify"] and c.answer is not None:
            _verify(self.domain, task, c)
        return c

    def _support(self, cands):
        p = self.params
        pool = [c for c in cands if c.answer is not None and (not p["verify"] or c.verified)]
        best, top, _ = _vote(pool, self.domain)
        return best, top

    def _digest(self, cands, rng) -> str:
        groups = {}
        for c in cands:
            if c.answer is None:
                continue
            g = groups.setdefault(self.domain.key(c.answer), dict(answer=c.answer, n=0, verified=0, notes=[]))
            g["n"] += 1
            g["verified"] += bool(c.verified)
            if c.note and len(g["notes"]) < 2:
                g["notes"].append(c.note)
        items = list(groups.values())
        rng.shuffle(items)  # no ordering cue toward the majority
        lines = []
        for i, g in enumerate(items):
            from .safe_math import fmt
            a = fmt(g["answer"]) if hasattr(g["answer"], "denominator") else g["answer"]
            extra = f" (proposed {g['n']}x)" if self.params["show_counts"] else ""
            chk = "passed its self-check" if g["verified"] else "did not pass its self-check" if self.params["verify"] else ""
            lines.append(f"Candidate {chr(65 + i)}: answer {a}{extra}; {chk}; notes: {g['notes'][:2]}")
        return "\n".join(lines)

    def _run(self, task, ledger):
        p, rng = self.params, random.Random(self.seed)
        cands, decisions, reason, wid = [], [], "max_workers", 0
        width = p["max_workers"] if not p["adaptive"] else p["initial"]
        while True:
            width = min(width, p["max_workers"] - wid)
            if width <= 0:
                break
            msgs = None
            if p["exchange"] and cands:
                msgs = self.domain.exchange_messages(task, self._digest(cands, rng))
            args = [(task, ledger, f"w{wid + i}", self.seed * 1000 + wid + i, p["structured"], msgs) for i in range(width)]
            wid += width
            new, exhausted = self._parallel(self._solve, args)
            cands += [self._check(task, c) for c in new]
            best, support = self._support(cands)
            decisions.append(dict(workers=wid, best=str(best), support=support, distinct=len({self.domain.key(c.answer) for c in cands if c.answer is not None})))
            if p["early_stop"] and best is not None and support >= p["agree"]:
                reason = "agreement"
                break
            if exhausted:
                reason = "budget"
                break
            if not p["adaptive"]:
                break
            width = p["step"]
        best, support = self._support(cands)
        if best is None and p["verify"] and p["abstain"] != "strict":  # nothing verified: fall back to plain plurality
            best, support, _ = _vote(cands, self.domain)
        abstain = best is None or (p["abstain"] == "strict" and support < p["agree"])
        answer = None if abstain else next(c.answer for c in cands if c.answer is not None and self.domain.key(c.answer) == best)
        return Outcome(answer, abstain, reason, [_cand_dict(c, self.domain) for c in cands], decisions)


def _refine_messages(domain, task, previous, structured):
    import inspect
    if structured and "structured" in inspect.signature(domain.refine_messages).parameters:
        return domain.refine_messages(task, previous, structured=True)
    return domain.refine_messages(task, previous)


class Escalate(Strategy):
    """Adaptive escalation: spend more only when a ground-truth-free check fails.

    Stage 1: one greedy (temperature 0) structured solution; stop if it verifies.
    Stage 2: up to `refine_rounds` self-review rounds (temperature 0, structured); stop as soon as one verifies
             (or, with `accept_converged`, when the answer is unchanged by a review, as the refinement baseline does).
    Stage 3: independent structured samples at the configured temperature, `step` at a time, up to `parallel_max`;
             stop once `parallel_agree` verified candidates (all stages) share one answer.
    Decision: the answer with the most verified support; if nothing verified, plain plurality over every candidate
    (`fallback`), or abstain with fallback='abstain'. Without a verifying domain this degenerates to refine + vote.
    """
    name = "escalate"
    DEFAULTS = dict(refine_rounds=1, parallel_max=6, step=2, parallel_agree=1, accept_converged=False, fallback="plurality",
                    min_support=1)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.params = {**self.DEFAULTS, **self.params}

    def _verify(self, task, c):
        return _verify(self.domain, task, c) if c.answer is not None else c

    def _run(self, task, ledger):
        p, greedy = self.params, Gen(0.0, self.gen.max_tokens)
        cands, stages = [], []

        def done(reason):
            pool = [c for c in cands if c.verified]
            best, support, _ = _vote(pool, self.domain)
            if best is None and p["fallback"] == "plurality":
                best, support, _ = _vote(cands, self.domain)
                if support < p["min_support"]:  # quorum for an unverified majority decision
                    best = None
            answer = None if best is None else next(c.answer for c in cands if c.answer is not None and self.domain.key(c.answer) == best)
            return Outcome(answer, answer is None, reason, [_cand_dict(c, self.domain) for c in cands], stages)

        try:
            cur = self._verify(task, self._solve(task, ledger, "direct", self.seed, True, gen=greedy))
        except BudgetExceeded:
            return done("budget")
        cands.append(cur)
        stages.append(dict(stage="direct", verified=bool(cur.verified)))
        if cur.verified:
            return done("direct_verified")
        for r in range(p["refine_rounds"]):
            try:
                nxt = self._verify(task, self._solve(task, ledger, f"refine{r + 1}", self.seed + r + 1, True,
                                                     messages=_refine_messages(self.domain, task, cur, True), gen=greedy))
            except BudgetExceeded:
                return done("budget")
            cands.append(nxt)
            same = nxt.answer is not None and cur.answer is not None and self.domain.key(nxt.answer) == self.domain.key(cur.answer)
            stages.append(dict(stage=f"refine{r + 1}", verified=bool(nxt.verified), unchanged=same))
            if nxt.verified:
                return done("refine_verified")
            if p["accept_converged"] and same:
                return done("refine_converged")
            if nxt.answer is not None:
                cur = nxt
        wid = 0
        while wid < p["parallel_max"]:
            width = min(p["step"], p["parallel_max"] - wid)
            args = [(task, ledger, f"p{wid + i}", self.seed * 1000 + wid + i, True) for i in range(width)]
            wid += width
            new, exhausted = self._parallel(self._solve, args)
            cands += [self._verify(task, c) for c in new]
            best, support, _ = _vote([c for c in cands if c.verified], self.domain)
            stages.append(dict(stage="parallel", workers=wid, best=str(best), verified_support=support))
            if best is not None and support >= p["parallel_agree"]:
                return done("parallel_verified")
            if exhausted:
                return done("budget")
        return done("parallel_exhausted")


class PAL(Strategy):
    """Program-aided answering (cf. PAL, Gao et al. 2022), restricted to the math domain's exact step language: the
    model writes a derivation; the answer is the derivation's exact value, computed by the evaluator, not the model's
    stated answer. n = 1: one greedy call. n > 1: n samples at the configured temperature, plurality over program
    answers (with quorum `min_support`). If a derivation does not evaluate, the stated answer is used when
    `fallback_stated` (recorded per candidate), else that sample has no answer. No verification is used."""
    name = "pal"

    def _run(self, task, ledger):
        n = self.params.get("n", 1)
        gen = Gen(0.0, self.gen.max_tokens) if n == 1 else self.gen
        args = [(task, ledger, f"w{i}", self.seed * 1000 + i, True, None, gen) for i in range(n)]
        cands, exhausted = self._parallel(self._solve, args)
        for c in cands:
            prog = self.domain.program_answer(c)
            c.verify_detail = "program" if prog is not None else "stated" if self.params.get("fallback_stated", True) else "none"
            c.answer = prog if prog is not None else c.answer if self.params.get("fallback_stated", True) else None
        best, top, _ = _vote(cands, self.domain)
        abstain = best is None or top < self.params.get("min_support", 1)
        answer = None if abstain else next(c.answer for c in cands if c.answer is not None and self.domain.key(c.answer) == best)
        return Outcome(answer, abstain, "budget" if exhausted else "all_samples", [_cand_dict(c, self.domain) for c in cands],
                       [dict(vote_top=top, n=len(cands))])


REGISTRY = {s.name: s for s in (Direct, SequentialRefine, IndependentSampling, APCR, Escalate, PAL)}


def build(cfg: dict, model: Model, domain: Domain) -> Strategy:
    cfg = dict(cfg)
    cls = REGISTRY[cfg.pop("strategy")]
    budget = Budget(**cfg.pop("budget", {}))
    gen = Gen(**cfg.pop("gen", {}))
    return cls(model, domain, budget, gen, cfg.pop("concurrency", 1), cfg.pop("seed", 0), **cfg)
