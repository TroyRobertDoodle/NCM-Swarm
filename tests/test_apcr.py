"""Offline regression tests for the APCR framework (no model, no network, no torch). Run with the repo's suite:
python -m unittest discover -s tests"""
import json
import re
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from apcr.budget import Budget, BudgetExceeded, Ledger
from apcr.domain import Task
from apcr.domains.math import MathDomain
from apcr.domains.math.generator import FAMILIES, generate
from apcr.models import ScriptedModel
from apcr.safe_math import UnsafeExpression, evaluate, parse_number
from apcr.strategies import APCR, Direct, IndependentSampling, SequentialRefine, build
from apcr import run as runner

Q = "A shop sells 3 pens at $4 each and 2 mugs at $5 each. How many dollars is the final amount?"


def reply(answer, check=None, facts=()):
    s = f"Reasoning...\nFinal answer: {answer}"
    if check is not None:
        s += "\n" + json.dumps(dict(answer=str(answer), check=check, facts=list(facts)))
    return s


class SafeMath(unittest.TestCase):
    def test_exact_arithmetic(self):
        self.assertEqual(evaluate("3*4 + 2*5"), 22)
        self.assertEqual(evaluate("(1/3 + 1/6)"), Fraction(1, 2))
        self.assertEqual(evaluate("comb(7,3) - comb(4,3)"), 31)
        self.assertEqual(evaluate("2^10"), 1024)
        # added after the first pilot, where the model wrote these forms for modular and integer-division checks
        self.assertEqual(evaluate("pow(8, 9, 11)"), pow(8, 9, 11))
        self.assertEqual(evaluate("9**46 + 9**20 - 19*floor((9**46 + 9**20)/19)"), (9 ** 46 + 9 ** 20) % 19)
        self.assertEqual(evaluate("2**55 % 9 + 0**114 % 9"), 2 ** 55 % 9)
        self.assertEqual(evaluate("ceil(7/2)"), 4)

    def test_refuses_unsafe(self):
        for bad in ("__import__('os')", "a+1", "(lambda: 1)()", "2**100000", "().__class__", "open('x')", "9**9**9", "1/0",
                    "factorial(10**7)", "x" * 2000, "pow(2, 10**13, 7)", "pow(2.5, 3, 7)", "2**300"):
            with self.assertRaises(UnsafeExpression, msg=bad):
                evaluate(bad)

    def test_parse_number(self):
        for s, v in [("42", 42), ("-3.5", Fraction(-7, 2)), ("7/2", Fraction(7, 2)), ("\\frac{7}{2}", Fraction(7, 2)), ("$1,200", 1200),
                     ("\\boxed{12}", 12), ("12%", 12), ("12.", 12)]:
            self.assertEqual(parse_number(s), v, s)
        for s in ("seven", "", None, "1/0", "x=3"):
            self.assertIsNone(parse_number(s), s)


class Generator(unittest.TestCase):
    def test_deterministic_complete_and_parseable(self):
        a, b = generate(3, 7), generate(3, 7)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 3 * 4 * len(FAMILIES))
        self.assertEqual(len({r["id"] for r in a}), len(a))
        self.assertEqual(len({r["question"] for r in a}), len(a))
        for r in a:
            self.assertIsNotNone(parse_number(r["answer"]), r)
        self.assertNotEqual(generate(3, 8), a)

    def test_many_seeds_pass_internal_cross_checks(self):
        for seed in range(25):  # each family asserts formula == brute force / convolution
            generate(1, seed)


class MathDomainTests(unittest.TestCase):
    def setUp(self):
        self.d = MathDomain()
        self.t = Task("t1", Q, "22").public()

    def test_extract(self):
        self.assertEqual(self.d.extract("blah\nFinal answer: 22", False).answer, 22)
        self.assertEqual(self.d.extract("Final answer: **7/2**", False).answer, Fraction(7, 2))
        # forms seen in the first pilot that the extractor missed
        self.assertEqual(self.d.extract("**Final answer: $ \\frac{123}{31} $**", False).answer, Fraction(123, 31))
        self.assertEqual(self.d.extract("Final answer: $\\frac{5}{36}$", False).answer, Fraction(5, 36))
        self.assertEqual(self.d.extract("Final answer: 6 \\text{ hours}", False).answer, 6)
        self.assertEqual(self.d.extract("### Final Answer:\n\n**Final answer: $ \\frac{123}{31} $**", False).answer, Fraction(123, 31))
        self.assertEqual(self.d.extract("### Final Answer:\n\nFinal answer: $\\frac{5}{36}$", False).answer, Fraction(5, 36))
        self.assertEqual(self.d.extract("so \\boxed{\\frac{1}{3}}", False).answer, Fraction(1, 3))
        self.assertEqual(self.d.extract("Final answer: x = 5", False).answer, 5)
        self.assertIsNone(self.d.extract("I think it is 22 or 23", False).answer)
        c = self.d.extract(reply(22, "3*4+2*5", ["pens 12"]), True)
        self.assertEqual((c.answer, c.note["check"]), (22, "3*4+2*5"))

    def test_verify(self):
        ok = self.d.extract(reply(22, "3*4+2*5"), True)
        self.assertEqual(self.d.verify(self.t, ok)[0], True)
        wrong = self.d.extract(reply(23, "3*4+2*5"), True)
        self.assertEqual(self.d.verify(self.t, wrong)[0], False)
        trivial = self.d.extract(reply(22, "22"), True)
        self.assertEqual(self.d.verify(self.t, trivial)[0], False)
        invented = self.d.extract(reply(22, "11*2"), True)  # numbers not from the problem
        self.assertEqual(self.d.verify(self.t, invented)[0], False)
        none = self.d.extract(reply(22), True)
        self.assertEqual(self.d.verify(self.t, none)[0], False)

    def test_score_uses_gold_only(self):
        task = Task("t1", Q, "22")
        self.assertTrue(self.d.score(task, Fraction(22)))
        self.assertFalse(self.d.score(task, None))
        self.assertFalse(hasattr(task.public(), "gold"))


class BudgetTests(unittest.TestCase):
    def test_hard_call_limit(self):
        m = ScriptedModel(lambda msgs, t, s: reply(22))
        s = IndependentSampling(m, MathDomain(), Budget(max_calls=3), n=5)
        o = s.run(Task("t", Q, "22").public())
        self.assertEqual(o.cost["calls"], 3)
        self.assertEqual(m.calls, 3)
        self.assertEqual(o.stop_reason, "budget")
        self.assertEqual(o.answer, 22)  # the three paid-for answers are kept and voted

    def test_ledger_sums(self):
        led = Ledger(Budget(max_tokens=10))
        m = ScriptedModel(lambda msgs, t, s: "a b c")
        c = m.chat([dict(role="user", content="x y")])
        led.record("w", c)
        self.assertEqual((led.calls, led.prompt_tokens, led.completion_tokens), (1, 2, 3))
        led.check()  # 5 of 10 tokens used: allowed
        led.record("w", c)
        with self.assertRaises(BudgetExceeded):  # 10 of 10 used: the next call may not start
            led.check()


def seeded_answers(answers):
    """Worker i (seed ends in i) answers answers[i % len]; correct check only for 22."""
    def fn(msgs, temp, seed):
        a = answers[seed % 1000 % len(answers)]
        return reply(a, "3*4+2*5" if a == 22 else "3*4+2*6")
    return fn


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.d, self.t = MathDomain(), Task("t", Q, "22").public()

    def test_direct(self):
        o = Direct(ScriptedModel(lambda m, t, s: reply(22)), self.d).run(self.t)
        self.assertEqual((o.answer, o.abstained, o.cost["calls"]), (22, False, 1))

    def test_majority_vote_and_tie_break(self):
        o = IndependentSampling(ScriptedModel(seeded_answers([23, 22, 22, 23, 22])), self.d, n=5).run(self.t)
        self.assertEqual(o.answer, 22)
        o = IndependentSampling(ScriptedModel(seeded_answers([23, 22])), self.d, n=2).run(self.t)
        self.assertEqual(o.answer, 23)  # tie -> earliest first appearance
        o = IndependentSampling(ScriptedModel(seeded_answers([23, 22])), self.d, n=2, abstain_on_tie=True).run(self.t)
        self.assertTrue(o.abstained)

    def test_refine_converges(self):
        o = SequentialRefine(ScriptedModel(lambda m, t, s: reply(22)), self.d, rounds=3).run(self.t)
        self.assertEqual((o.answer, o.stop_reason, o.cost["calls"]), (22, "converged", 2))

    def test_apcr_early_stop_on_verified_agreement(self):
        m = ScriptedModel(seeded_answers([22]))
        o = APCR(m, self.d, initial=2, step=2, max_workers=8).run(self.t)
        self.assertEqual((o.answer, o.stop_reason, o.cost["calls"]), (22, "agreement", 2))

    def test_apcr_escalates_and_verification_beats_wrong_majority(self):
        # unverifiable wrong answer 23 is the majority; verified 22 is the minority
        m = ScriptedModel(seeded_answers([23, 23, 23, 22, 23, 22, 23, 23]))
        o = APCR(m, self.d, initial=2, step=2, max_workers=8).run(self.t)
        self.assertEqual(o.answer, 22)
        self.assertEqual(o.cost["calls"], 6)  # stops once two verified candidates agree
        noverify = APCR(ScriptedModel(seeded_answers([23, 23, 23, 22, 23, 22, 23, 23])), self.d, initial=2, step=2, max_workers=8,
                        verify=False).run(self.t)
        self.assertEqual(noverify.answer, 23)

    def test_apcr_abstains_without_verified_agreement(self):
        o = APCR(ScriptedModel(seeded_answers([23])), self.d, initial=2, step=2, max_workers=4).run(self.t)
        self.assertTrue(o.abstained)
        self.assertEqual(o.cost["calls"], 4)

    def test_exchange_digest_keeps_minority(self):
        seen = []

        def fn(msgs, temp, seed):
            seen.append(msgs[-1]["content"])
            return reply([23, 23, 24, 22][seed % 1000 % 4], "3*4+2*6")
        APCR(ScriptedModel(fn), self.d, initial=3, step=1, max_workers=4, verify=False, agree=4).run(self.t)
        last = seen[-1]
        self.assertIn("answer 23", last)
        self.assertIn("answer 24", last)          # the single dissenting answer is shown
        self.assertNotIn("(proposed", last)      # counts hidden by default

    def test_fixed_width_ablation(self):
        m = ScriptedModel(seeded_answers([22]))
        o = APCR(m, self.d, max_workers=6, adaptive=False).run(self.t)
        self.assertEqual(o.cost["calls"], 6)

    def test_parallel_matches_serial(self):
        mk = lambda: ScriptedModel(seeded_answers([23, 22, 22, 23, 22, 24]))
        a = IndependentSampling(mk(), self.d, n=6, concurrency=1).run(self.t)
        b = IndependentSampling(mk(), self.d, n=6, concurrency=4).run(self.t)
        self.assertEqual((a.answer, a.cost["tokens"]), (b.answer, b.cost["tokens"]))

    def test_strategies_never_see_gold(self):
        def fn(msgs, temp, seed):
            self.assertNotIn("SECRET", json.dumps(msgs))
            return reply(1)
        task = Task("t", Q, "SECRET")
        for s in (Direct, SequentialRefine, IndependentSampling, APCR):
            s(ScriptedModel(fn), self.d).run(task.public())


class RunnerTests(unittest.TestCase):
    def test_end_to_end_and_resume(self):
        cfg = dict(name="t", model=dict(backend="ollama", name="unused"), domain="math",
                   tasks=dict(source="generate", per_cell=1, seed=1, families=["modpow", "count"], levels=[1, 2]),
                   seed_base=5, arms=[dict(label="direct", strategy="direct"), dict(label="sc3", strategy="independent_sampling", n=3),
                                      dict(label="apcr", strategy="apcr", max_workers=4)])
        m = ScriptedModel(lambda msgs, t, s: reply(3, "2+1"))
        with tempfile.TemporaryDirectory() as d:
            r = runner.execute(cfg, model=m, out=d)
            self.assertEqual(set(r), {"direct", "sc3", "apcr"})
            self.assertEqual(r["direct"]["n"], 4)
            calls = m.calls
            runner.execute(cfg, model=m, out=d)       # resume: nothing left to do
            self.assertEqual(m.calls, calls)
            with self.assertRaises(SystemExit):
                runner.execute({**cfg, "seed_base": 6}, model=m, out=d)
            rows = [json.loads(l) for l in (Path(d) / "apcr" / "raw.jsonl").read_text().splitlines()]
            self.assertTrue(all("cost" in x and x["cost"]["calls"] >= 1 for x in rows))

    def test_build_from_config(self):
        s = build(dict(strategy="apcr", max_workers=3, budget=dict(max_calls=9), gen=dict(temperature=0.7), concurrency=2),
                  ScriptedModel(lambda m, t, s: reply(1)), MathDomain())
        self.assertEqual((s.params["max_workers"], s.budget.max_calls, s.gen.temperature, s.concurrency), (3, 9, 0.7, 2))


if __name__ == "__main__":
    unittest.main()
