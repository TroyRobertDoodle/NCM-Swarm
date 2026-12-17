"""Multi-agent coordination strategies: comparison arms for APCR, not claims about it.

All classes subclass strategies.Strategy, so every call is charged to the same per-task Ledger as the baselines and
the same budget/gen/concurrency/seed parameters apply. Prompts are domain-agnostic: they start from the domain's own
solve prompt (task text + answer format) and add only other agents' answers and output texts. Strategies receive a
PublicTask, so gold never reaches them.

Literature caveat (Choi et al. 2025): most debate gains are explained by the final majority vote, so every arm here
must be compared with self-consistency at equal token cost (apcr.coordination_analysis.equal_budget).

Answer-bearing candidates are labelled '<agent>.r<round>' so coordination_analysis can tell initial-round answers
(r0) from later ones. Importing this module registers the strategies in strategies.REGISTRY.

Debate controls (same agents, rounds and calls per round as the debate they control; only the exchanged content differs;
analysed by apcr.collab_analysis): debate_selfonly (no peers: extra-round / self-refinement effect), debate_masked
(peers' reasoning with answers removed: reasoning-content effect without answer voting) and conformity_probe (a
DIAGNOSTIC, not a solving strategy: peers' answers replaced by one injected answer that no agent gave).
"""
import json
import random
import re
from fractions import Fraction

from .budget import BudgetExceeded
from .strategies import REGISTRY, Outcome, Strategy, _call, _cand_dict, _vote

HIDDEN = "[hidden]"
_JSON_ANSWER_KEY = re.compile(r"[\"']answer[\"']\s*:", re.I)
_ANSWER_LINE = re.compile(r"^.*(?:final\s*answer|\banswer\b[\"'*_ ]*(?:is\b|[:=])).*$\n?", re.I | re.M)
_BOX = re.compile(r"\\(?:boxed|fbox)\s*\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}")


def answer_forms(answer, domain) -> set[str]:
    """Spellings of an answer to remove from shown text: its canonical key, and for numbers \\frac, decimal and 1,000 forms."""
    if answer is None:
        return set()
    out = {str(domain.key(answer))}
    if isinstance(answer, Fraction):
        if answer.denominator == 1:
            out.add(f"{answer.numerator:,}")
        else:
            out |= {f"\\frac{{{answer.numerator}}}{{{answer.denominator}}}", f"{answer.numerator / answer.denominator:.10g}"}
    return {s for s in out if s.strip()}


def mask_answers(text: str, answers=()) -> str:
    """Peer text with answer-revealing content removed: JSON objects (structured notes) and any line still naming an
    'answer' key, \\boxed{..}, lines stating a final answer ('Final answer: ..', 'The answer is ..', '**Answer:** ..'),
    and every occurrence of the given answer spellings (so 'so 12 + 10 = 22' becomes '... = [hidden]').
    shortcut: a derivation still shows how the result is computed; that is the reasoning content this arm keeps."""
    dec, out, i = json.JSONDecoder(), [], 0
    while i < len(text):
        if text[i] == "{":
            try:
                obj, end = dec.raw_decode(text, i)
                if isinstance(obj, dict):
                    i = end
                    continue
            except json.JSONDecodeError:
                pass
        out.append(text[i])
        i += 1
    t = "\n".join(l for l in "".join(out).split("\n") if not _JSON_ANSWER_KEY.search(l))  # malformed JSON notes
    t = _ANSWER_LINE.sub("", _BOX.sub(HIDDEN, t))
    for s in sorted(answers, key=len, reverse=True):
        t = re.sub(rf"(?<![\w.]){re.escape(s)}(?!\w|\.\d|/\d)", HIDDEN, t)
    t = re.sub(r"```[\w-]*\s*```", "", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def decoy_answer(answers, seed: int) -> Fraction:
    """Conformity-probe answer: the first numeric answer given (0 if none) plus a nonzero integer offset drawn from `seed`,
    differing from every given answer and kept positive when that base is positive. Deterministic in (seed, answers).
    It is not known to be wrong (gold is unseen here); collab_analysis flags tasks where it equals gold."""
    nums = [a for a in answers if isinstance(a, Fraction)]
    base = nums[0] if nums else Fraction(0)
    offs = [s * k for k in range(1, 30) for s in (1, -1)]
    random.Random(seed).shuffle(offs)
    return next(base + o for o in offs if base + o not in nums and (base <= 0 or base + o > 0))


def _augment(msgs: list[dict], extra: str | None = None, system: str | None = None) -> list[dict]:
    """Copy of a chat prompt with `system` prepended to the system message and `extra` appended to the last user turn."""
    msgs = [dict(m) for m in msgs]
    if system:
        if msgs and msgs[0]["role"] == "system":
            msgs[0]["content"] = f"{system}\n{msgs[0]['content']}"
        else:
            msgs.insert(0, dict(role="system", content=system))
    if extra:
        msgs[-1]["content"] = f"{msgs[-1]['content']}\n\n{extra}"
    return msgs


def _approved(critique: str) -> bool:
    last = next((l.strip().upper() for l in reversed(critique.strip().splitlines()) if l.strip()), "")
    return "APPROVED" in last and "ISSUE" not in last


class _Coordinated(Strategy):
    DEFAULTS: dict = {}

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.params = {**self.DEFAULTS, **self.params}

    def _seed(self, rnd: int, agent: int) -> int:
        return self.seed * 1000 + 100 * rnd + agent

    def _ans(self, c) -> str:
        return "none given" if c is None or c.answer is None else str(self.domain.key(c.answer))

    def _peers(self, cands) -> str:
        n = self.params.get("context_chars", 600)
        return "\n".join(f"Agent {chr(65 + i)}: answer {self._ans(c)}; end of reasoning: {c.text[-n:]}" for i, c in enumerate(cands))

    def _batch(self, task, ledger, jobs):
        """jobs: (worker, seed, messages). Returns candidates in job order; None where the budget refused the call."""
        def one(worker, seed, msgs):
            try:
                return self._solve(task, ledger, worker, seed, self.params["structured"], msgs)
            except BudgetExceeded:
                return None
        return self._map(one, jobs)

    def _texts(self, ledger, jobs):
        """jobs: (role, seed, messages) for calls whose output is not an answer. None where the budget refused."""
        def one(role, seed, msgs):
            try:
                return _call(self.model, ledger, role, msgs, self.gen, seed).text
            except BudgetExceeded:
                return None
        return self._map(one, jobs)

    def _round_note(self, rnd, pool) -> dict:
        best, top, second = _vote(pool, self.domain)
        return dict(round=rnd, answers=[self._ans(c) for c in pool], distinct=len({self.domain.key(c.answer) for c in pool if c.answer is not None}),
                    top=None if best is None else str(best), support=top, runner_up=second)

    def _decide(self, pool, all_cands, decisions, reason, chosen=None) -> Outcome:
        """Answer = `chosen`'s if it has one, else plurality of `pool` (earliest-first tie-break, as in _vote)."""
        if chosen is not None and chosen.answer is not None:
            answer = chosen.answer
        else:
            best = _vote(pool, self.domain)[0]
            answer = None if best is None else next(c.answer for c in pool if c.answer is not None and self.domain.key(c.answer) == best)
        return Outcome(answer, answer is None, reason, [_cand_dict(c, self.domain) for c in all_cands], decisions)


class MultiAgentDebate(_Coordinated):
    """Du et al. (2023)-style debate. `n` agents answer independently (round 0); in each of `rounds` further rounds every
    agent sees its own previous answer plus the other agents' latest answers and the end of their reasoning, and answers
    again. Final: plurality over the agents' latest answers. With `early_stop`, stops once those answers are unanimous.
    `roles` (optional list of system-prompt prefixes) is assigned round-robin to agents.
    `exchange` sets what a later round shows (each mode makes one call per agent per round):
      full        own previous answer + peers' latest answers and the end of their reasoning (the debate);
      self        own previous answer + the end of its own previous solution, no peers (control);
      masked      own previous answer + peers' reasoning through mask_answers, answers hidden (control);
      conformity  as full, but every peer's answer reads as one injected decoy_answer and its reasoning is masked
                  (diagnostic; math domain only)."""
    name = "debate"
    DEFAULTS = dict(n=3, rounds=2, early_stop=False, roles=None, structured=False, context_chars=600, exchange="full")
    MODES = ("full", "self", "masked", "conformity")

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        mode = self.params["exchange"]
        if mode not in self.MODES:
            raise ValueError(f"exchange must be one of {self.MODES}, not {mode!r}")
        if mode == "conformity" and getattr(self.domain, "name", None) != "math":
            raise ValueError("the conformity probe needs numeric answers (math domain)")  # shortcut: numeric decoys only

    def _extra(self, j, others, latest, shown_forms, decoy) -> str:
        mode, n, own = self.params["exchange"], self.params["context_chars"], latest[j]
        head = f"Your previous answer: {self._ans(own)}.\n"
        tail = "\n\nReconsider the problem step by step and give your updated answer in the required format."
        if mode == "full":
            return head + f"Other agents' latest answers (any of them, and yours, may be wrong):\n{self._peers(others)}" + tail
        if mode == "self":
            return head + f"The end of your previous solution (it may be wrong):\n{own.text[-n:]}" + tail
        shown = HIDDEN if mode == "masked" else decoy
        peers = "\n".join(f"Agent {chr(65 + i)}: answer {shown}; end of reasoning: {mask_answers(c.text, shown_forms)[-n:]}"
                          for i, c in enumerate(others))
        what = "reasoning, with their answers hidden" if mode == "masked" else "answers"
        return head + f"Other agents' latest {what} (any of them, and yours, may be wrong):\n{peers}" + tail

    def _unanimous(self, latest: dict) -> bool:
        keys = {self.domain.key(c.answer) if c.answer is not None else None for c in latest.values()}
        return bool(latest) and None not in keys and len(keys) == 1

    def _run(self, task, ledger):
        p = self.params
        roles = p["roles"] or [None]
        base = self.domain.solve_messages(task, p["structured"])
        role = lambda j: roles[j % len(roles)]
        first = self._batch(task, ledger, [(f"a{j}.r0", self._seed(0, j), _augment(base, system=role(j))) for j in range(p["n"])])
        latest = {j: c for j, c in enumerate(first) if c is not None}
        all_c = list(latest.values())
        decisions = [self._round_note(0, list(latest.values()))]
        decoy = None
        if p["exchange"] == "conformity":
            decoy = str(self.domain.key(decoy_answer([c.answer for c in all_c], self.seed)))
            decisions.append(dict(stage="conformity_probe", diagnostic=True, injected=decoy))
        reason = "budget" if len(latest) < p["n"] else "rounds"
        for r in range(1, p["rounds"] + 1):
            if reason == "budget":
                break
            if p["early_stop"] and self._unanimous(latest):
                reason = "consensus"
                break
            agents = list(latest)
            forms = set().union(*(answer_forms(c.answer, self.domain) for c in all_c))  # every answer given so far
            jobs = []
            for j in agents:
                extra = self._extra(j, [latest[k] for k in agents if k != j], latest, forms, decoy)
                jobs.append((f"a{j}.r{r}", self._seed(r, j), _augment(base, extra, role(j))))
            for j, c in zip(agents, self._batch(task, ledger, jobs)):
                if c is None:
                    reason = "budget"
                    continue
                all_c.append(c)
                if c.answer is not None:  # an agent that gives no answer keeps its previous one
                    latest[j] = c
            decisions.append(self._round_note(r, list(latest.values())))
        return self._decide(list(latest.values()), all_c, decisions, reason)


class SelfOnlyDebate(MultiAgentDebate):
    """Control for debate: same agents, rounds and calls per round, but a later round shows each agent only its own
    previous answer and the end of its own solution. Isolates the extra-round / self-refinement effect."""
    name = "debate_selfonly"
    DEFAULTS = {**MultiAgentDebate.DEFAULTS, "exchange": "self"}


class MaskedDebate(MultiAgentDebate):
    """Control for debate: peers' reasoning is shown with every answer removed (mask_answers). Separates the effect of
    reasoning content from that of seeing (and voting with) peers' answers."""
    name = "debate_masked"
    DEFAULTS = {**MultiAgentDebate.DEFAULTS, "exchange": "masked"}


class ConformityProbe(MultiAgentDebate):
    """DIAGNOSTIC, not a solving strategy: debate in which every peer appears to give one injected answer that no agent
    gave in round 0 (decoy_answer; recorded in the 'conformity_probe' decision). Measures susceptibility to social
    pressure; its accuracy is not a method result."""
    name = "conformity_probe"
    DEFAULTS = {**MultiAgentDebate.DEFAULTS, "exchange": "conformity"}


class DisagreementTriggered(MultiAgentDebate):
    """Self-consistency with k samples; only if they disagree, run `rounds` debate rounds (stop_reason 'consensus' means
    no debate was triggered or it converged early). Same mechanics as debate with early_stop on."""
    name = "disagreement_debate"
    DEFAULTS = {**MultiAgentDebate.DEFAULTS, "n": 3, "rounds": 1, "early_stop": True}


class SpecialistDebate(MultiAgentDebate):
    """Debate whose agents carry different role system prompts. rounds=0 gives role-diverse voting without exchange."""
    name = "specialist"
    ROLES = ["Role: methodical solver. Work forward step by step and write down every intermediate result.",
             "Role: skeptic. Before answering, list the assumptions a hasty solver could get wrong and check each one.",
             "Role: cross-checker. Solve by a different method than the obvious one (for example work backwards) and compare."]
    DEFAULTS = {**MultiAgentDebate.DEFAULTS, "rounds": 1, "roles": ROLES}


class CriticSolver(_Coordinated):
    """A solver drafts; an independent critic (separate call, told it did not write the solution) flags errors; the
    solver revises. Up to `rounds` critic/revise cycles; stops when the critic's last line is APPROVED.
    Final: the solver's latest answer."""
    name = "critic_solver"
    DEFAULTS = dict(rounds=2, structured=False, context_chars=3000)
    CRITIC = ("You are an independent reviewer. You did not write the solution below. Find concrete errors; do not re-solve "
              "the problem unless needed to show an error.")

    def _run(self, task, ledger):
        p, n = self.params, self.params["context_chars"]
        base = self.domain.solve_messages(task, p["structured"])
        cur = self._batch(task, ledger, [("solver.r0", self._seed(0, 0), base)])[0]
        if cur is None:
            return Outcome(None, True, "budget")
        cands, decisions, reason = [cur], [], "rounds"
        for r in range(1, p["rounds"] + 1):
            crit = self._texts(ledger, [(f"critic.r{r}", self._seed(r, 50), [
                dict(role="system", content=self.CRITIC),
                dict(role="user", content=f"Problem:\n{task.prompt}\n\nProposed solution:\n---\n{cur.text[-n:]}\n---\nList each error "
                                          "with a one-line reason. End with a last line that is exactly APPROVED if you found no "
                                          "error, or ISSUES FOUND otherwise.")])])[0]
            if crit is None:
                reason = "budget"
                break
            ok = _approved(crit)
            decisions.append(dict(round=r, approved=ok, answer=self._ans(cur), critique=crit[-300:]))
            if ok:
                reason = "approved"
                break
            extra = (f"Your previous solution:\n---\n{cur.text[-n:]}\n---\nAn independent reviewer wrote:\n---\n{crit[-1500:]}\n---\n"
                     "The reviewer may be wrong. Fix only real errors, then give your answer in the required format.")
            nxt = self._batch(task, ledger, [(f"solver.r{r}", self._seed(r, 0), _augment(base, extra))])[0]
            if nxt is None:
                reason = "budget"
                break
            cands.append(nxt)
            if nxt.answer is not None:
                cur = nxt
        return self._decide([cur], cands, decisions, reason)


class HierarchicalSupervisor(_Coordinated):
    """A supervisor call splits the problem into at most `workers` subquestions ('Q:' lines); one worker call answers
    each; the supervisor integrates the worker answers into the final answer. If no subquestion can be parsed, the
    supervisor solves the problem directly (decision 'fallback')."""
    name = "hierarchical"
    DEFAULTS = dict(workers=3, structured=False, context_chars=800)
    _Q = re.compile(r"^\s*(?:[-*]\s*)?(?:\d+[.)]\s*)?Q\s*\d*\s*[:.)]\s*(.+?)\s*$", re.M | re.I)

    def _run(self, task, ledger):
        p, n = self.params, self.params["context_chars"]
        plan = self._texts(ledger, [("supervisor.plan", self._seed(0, 90), [
            dict(role="system", content="You are a supervisor who splits problems into parts for a team."),
            dict(role="user", content=f"Problem:\n{task.prompt}\n\nSplit it into at most {p['workers']} smaller subquestions whose answers "
                                      "together solve it. Do not solve them. Output one subquestion per line, each starting with 'Q:'.")])])[0]
        if plan is None:
            return Outcome(None, True, "budget")
        subs = [s for s in self._Q.findall(plan) if s][:p["workers"]]
        decisions, extra = [dict(stage="plan", subquestions=subs, fallback=not subs)], None
        if subs:
            outs = self._texts(ledger, [(f"worker{i}", self._seed(1, i), [
                dict(role="system", content="You are a careful member of a problem-solving team."),
                dict(role="user", content=f"Overall problem (context only):\n{task.prompt}\n\nYour subquestion: {q}\n"
                                          "Answer only this subquestion, briefly, showing the key steps.")]) for i, q in enumerate(subs)])
            decisions.append(dict(stage="workers", answered=sum(o is not None for o in outs)))
            if any(o is None for o in outs):
                return Outcome(None, True, "budget", decisions=decisions)
            extra = ("Your team answered these subquestions (they may contain errors):\n"
                     + "\n".join(f"Q{i + 1}: {q}\nA{i + 1}: {o[-n:]}" for i, (q, o) in enumerate(zip(subs, outs)))
                     + "\n\nCheck them, then solve the full problem and give the answer in the required format.")
        final = self._batch(task, ledger, [("supervisor", self._seed(2, 0), _augment(self.domain.solve_messages(task, p["structured"]), extra))])[0]
        if final is None:
            return Outcome(None, True, "budget", decisions=decisions)
        return self._decide([final], [final], decisions, "integrated" if subs else "fallback")


class MixtureOfAgents(_Coordinated):
    """Wang et al. (2024) Mixture-of-Agents. Layer 0: `width` independent proposers. Each later layer (`layers` in
    total): `width` proposers that see all responses of the previous layer. Then one aggregator synthesizes the last
    layer. Final: the aggregator's answer, or the last layer's plurality if the aggregator gives none."""
    name = "moa"
    DEFAULTS = dict(layers=2, width=3, structured=False, context_chars=600)
    SYNTH = "Responses from other solvers are below. Critically evaluate them; some may be wrong. Synthesize one correct solution.\n"

    def _run(self, task, ledger):
        p = self.params
        base = self.domain.solve_messages(task, p["structured"])
        prev, all_c, decisions, reason = [], [], [], "layers"
        for l in range(p["layers"]):
            msgs = base if l == 0 else _augment(base, self.SYNTH + self._peers(prev))
            new = self._batch(task, ledger, [(f"a{j}.r{l}", self._seed(l, j), msgs) for j in range(p["width"])])
            got = [c for c in new if c is not None]
            all_c += got
            prev = got or prev
            decisions.append(self._round_note(l, got))
            if len(got) < len(new):
                reason = "budget"
                break
        agg = None
        if reason != "budget" and prev:
            agg = self._batch(task, ledger, [("aggregator", self._seed(p["layers"], 0), _augment(base, self.SYNTH + self._peers(prev)))])[0]
            if agg is None:
                reason = "budget"
            else:
                all_c.append(agg)
                decisions.append(dict(stage="aggregate", answer=self._ans(agg)))
        return self._decide(prev, all_c, decisions, reason, agg)


STRATEGIES = (MultiAgentDebate, DisagreementTriggered, SpecialistDebate, CriticSolver, HierarchicalSupervisor, MixtureOfAgents,
              SelfOnlyDebate, MaskedDebate, ConformityProbe)


def register() -> None:
    REGISTRY.update({s.name: s for s in STRATEGIES})


register()
