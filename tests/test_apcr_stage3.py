"""Offline tests for the provenance verifier (v2), the escalation strategy and recorded verification in sampling."""
import json
import unittest
from fractions import Fraction as F

from apcr.domain import Task
from apcr.domains.math import MathDomain, problem_numbers, verify_provenance
from apcr.models import ScriptedModel
from apcr.safe_math import UnsafeExpression, evaluate
from apcr.strategies import Escalate, Gen, IndependentSampling

COUNT = "A club has 5 women and 3 men. In how many ways can a committee of 2 people be chosen?"
LINEAR = "Solve the system: -4x + 6y + z = 97; -4y - z = -57; -3x - 2y + 5z = 33. What is the value of x + y + z?"
DICE = "Four fair six-sided dice are rolled. What is the probability that the sum is at least 18 and no die shows a 1?"


def note(steps, result=None, answer="0"):
    return dict(answer=answer, steps=steps, **({"result": result} if result else {}))


class Provenance(unittest.TestCase):
    def test_env_names(self):
        self.assertEqual(evaluate("a * b + 1", {"a": F(2), "b": F(3)}), 7)
        with self.assertRaises(UnsafeExpression):
            evaluate("a + 1")  # unknown names are still refused

    def test_problem_numbers_words_and_separators(self):
        p = problem_numbers("Two fair six-sided dice cost $1,200 and half of 3.5")
        self.assertTrue({F(2), F(6), F(1200), F("3.5")} <= p)

    def test_derived_quantity_verifies(self):  # pilot 2 rejected comb(8, 2): 8 is not printed in the problem
        ok, detail, st = verify_provenance(COUNT, note(["people = 5 + 3", "ways = comb(people, 2)"], "ways"), F(28))
        self.assertTrue(ok, detail)
        self.assertEqual(st["asserted"], 0)

    def test_consistent_arithmetic_slip_is_caught(self):  # pilot 2, linear-3-000: 57*47 written as 2619
        steps = ["x = -188/47", "y = 2*x + 20", "z = -4*y + 57", "s = x + y + z"]
        ok, detail, _ = verify_provenance(LINEAR, note(steps, "s"), F(739, 47))
        self.assertFalse(ok)
        self.assertIn("derivation gives 17", detail)

    def test_restated_answer_does_not_verify(self):
        self.assertFalse(verify_provenance(COUNT, note(["ways = 28"]), F(28))[0])
        self.assertFalse(verify_provenance(COUNT, note(["ways = 28 * 1"]), F(28))[0])  # 28 is asserted, not from the problem

    def test_asserted_constants_limit(self):
        n = note(["total = 6**4", "fav = 95 * 2", "p = fav / total"], "p")
        self.assertFalse(verify_provenance(DICE, n, F(95, 648))[0])
        self.assertTrue(verify_provenance(DICE, n, F(95, 648), max_asserted=1)[0])

    def test_probability_range(self):
        n = note(["total = 6**4", "fav = 6**4 + 1", "p = fav / total"], "p")
        ok, detail, _ = verify_provenance(DICE, n, F(1297, 1296))
        self.assertFalse(ok)
        self.assertIn("probability", detail)

    def test_literal_equal_to_derived_step(self):  # 'comb(10, 2)' after 'people = 4 + 6' is derived, not asserted
        p = "A club has 4 women and 6 men. How many committees of 2 contain at least one woman?"
        ok, detail, st = verify_provenance(p, note(["people = 4 + 6", "all = comb(10, 2)", "men = comb(6, 2)", "x = all - men"], "x"), F(30))
        self.assertTrue(ok, detail)
        self.assertEqual((st["derived"], st["asserted"]), (1, 0))
        ok, _, st = verify_provenance(p, note(["people = 10", "all = comb(10, 2)", "men = comb(6, 2)", "x = all - men"], "x"), F(30))
        self.assertFalse(ok)  # 10 typed without derivation stays asserted, also where it is reused
        self.assertEqual(st["asserted"], 2)

    def test_multiline_json_is_extracted(self):
        text = 'Final answer: 28\n```json\n{\n  "answer": "28",\n  "steps": ["p = 5 + 3", "w = comb(p, 2)"]\n}\n```'
        c = MathDomain(verifier="provenance").extract(text, True)
        self.assertEqual(c.note["steps"], ["p = 5 + 3", "w = comb(p, 2)"])

    def test_malformed(self):
        for bad in (None, {}, note([]), note(["no equals sign"]), note(["a = b + 1"]), note([1, 2])):
            self.assertFalse(verify_provenance(COUNT, bad, F(28))[0])
        self.assertFalse(verify_provenance(COUNT, note(["w = 5 + 3"]), None)[0])

    def test_domain_option_and_prompt(self):
        d = MathDomain(verifier="provenance")
        t = Task("t", COUNT, "28").public()
        self.assertIn('"steps"', d.solve_messages(t, True)[1]["content"])
        self.assertIn('"steps"', d.refine_messages(t, d.extract("Final answer: 28", False), structured=True)[1]["content"])
        self.assertNotIn('"steps"', d.refine_messages(t, d.extract("Final answer: 28", False))[1]["content"])
        with self.assertRaises(ValueError):
            MathDomain(verifier="nope")


def reply(ans, steps=None):
    s = f"Work.\nFinal answer: {ans}"
    if steps is not None:
        s += "\n" + json.dumps(dict(answer=str(ans), steps=steps))
    return s


GOOD = ["people = 5 + 3", "ways = comb(people, 2)"]


class EscalateTests(unittest.TestCase):
    def setUp(self):
        self.d, self.t = MathDomain(verifier="provenance"), Task("t", COUNT, "28").public()

    def test_stops_after_direct_when_verified(self):
        m = ScriptedModel(lambda msgs, t, s: reply(28, GOOD))
        o = Escalate(m, self.d).run(self.t)
        self.assertEqual((o.answer, o.stop_reason, m.calls), (28, "direct_verified", 1))

    def test_refine_then_parallel(self):
        def fn(msgs, t, s):
            if t == 0.0:
                return reply(30, ["w = 30"])  # greedy calls never verify
            return reply(28, GOOD)
        m = ScriptedModel(fn)
        o = Escalate(m, self.d, gen=Gen(0.7, 512), refine_rounds=1, parallel_max=4, step=2).run(self.t)
        self.assertEqual((o.answer, o.stop_reason, m.calls), (28, "parallel_verified", 4))

    def test_fallback_and_abstain(self):
        m = ScriptedModel(lambda msgs, t, s: reply(30, ["w = 30"]))
        o = Escalate(m, self.d, parallel_max=2).run(self.t)
        self.assertEqual((o.answer, o.abstained, o.stop_reason), (30, False, "parallel_exhausted"))
        o = Escalate(ScriptedModel(lambda msgs, t, s: reply(30, ["w = 30"])), self.d, parallel_max=2, fallback="abstain").run(self.t)
        self.assertTrue(o.abstained)

    def test_accept_converged(self):
        m = ScriptedModel(lambda msgs, t, s: reply(30, ["w = 30"]))
        o = Escalate(m, self.d, accept_converged=True).run(self.t)
        self.assertEqual((o.stop_reason, m.calls), ("refine_converged", 2))


class RecordedVerification(unittest.TestCase):
    def test_recorded_but_not_used_in_vote(self):
        d, t = MathDomain(verifier="provenance"), Task("t", COUNT, "28").public()
        answers = {0: (30, ["w = 30"]), 1: (30, ["w = 30"]), 2: (28, GOOD)}
        m = ScriptedModel(lambda msgs, temp, s: reply(*answers[s % 1000]))
        o = IndependentSampling(m, d, n=3, structured=True, record_verify=True).run(t)
        self.assertEqual(o.answer, 30)  # plurality, verification ignored
        self.assertEqual([c["verified"] for c in o.candidates], [False, False, True])


class FrontierTests(unittest.TestCase):
    def test_envelope(self):
        from apcr.stage3_analysis import envelope
        f, hull = envelope([(100, 0.5), (150, 0.6), (200, 0.9), (300, 0.8)])
        self.assertNotIn((150, 0.6), hull)  # under the chord 100-200: dominated by mixing
        self.assertAlmostEqual(f(150)[0], 0.7)
        self.assertAlmostEqual(f(50)[0], 0.25)  # mix of 'answer nothing' (0, 0) and (100, 0.5)
        self.assertEqual(f(400)[0], 0.9)  # flat beyond the best point; never extrapolated upward

    def test_truncation_sim_and_refine_prefix(self):
        from apcr.stage3_analysis import configs_per_task, truncate_sim
        ev = lambda c: dict(prompt_tokens=10, completion_tokens=c)  # noqa: E731
        sc = dict(id="a", gold="5", candidates=[dict(answer="5"), dict(answer="5"), dict(answer="7")], events=[ev(100), ev(1000), ev(50)])
        c = configs_per_task({"sc3": truncate_sim([sc], 900)})
        self.assertEqual(c["sc-k2"]["a"], (20 + 100 + 900, True))  # second call truncated: no answer, 900 tokens
        self.assertEqual(c["sc-k3"]["a"], (20 + 100 + 900 + 10 + 50, True))  # 5 vs 7, a 1-1 tie: earliest answer (5) wins
        ref = dict(id="a", gold="5", candidates=[dict(answer="7"), dict(answer=None), dict(answer="5")], events=[ev(1), ev(1), ev(1)])
        c = configs_per_task({"refine2": [ref]})
        self.assertEqual([c[f"refine-r{k}"]["a"][1] for k in range(3)], [False, False, True])


if __name__ == "__main__":
    unittest.main()


class ConfirmatoryTests(unittest.TestCase):
    def test_holm(self):
        from apcr.stage3_analysis import holm
        self.assertEqual(holm({"a": 0.01, "b": 0.04}), {"a": True, "b": True})
        self.assertEqual(holm({"a": 0.03, "b": 0.04}), {"a": False, "b": False})
        self.assertEqual(holm({"a": 0.001, "b": 0.2}), {"a": True, "b": False})

    def test_confirmatory_runs_on_toy_rows(self):
        from apcr.stage3_analysis import configs_per_task, confirmatory
        ev = dict(prompt_tokens=10, completion_tokens=90)
        ids = [f"t{i}" for i in range(20)]
        direct = [dict(id=i, gold="1", candidates=[dict(answer="1" if k % 2 else "2")], events=[ev]) for k, i in enumerate(ids)]
        esc = [dict(id=i, gold="1", correct=k % 4 != 0, stop_reason="direct_verified" if k % 4 else "parallel_exhausted",
                    cost=dict(tokens=150)) for k, i in enumerate(ids)]
        pool = [dict(id=i, gold="1", candidates=[dict(answer="1", verified=True), dict(answer="2", verified=False)]) for i in ids]
        out = confirmatory(dict(escalate=esc, pool=pool), configs_per_task(dict(direct=direct)), ids, reps=200)
        self.assertAlmostEqual(out["H1"]["accuracy"], 0.75)
        self.assertEqual(out["H2"]["estimate"], 1.0)
        self.assertEqual((out["H3"]["verified"], out["H3"]["precision"]), (20, 1.0))


class PalQuorumAccounting(unittest.TestCase):
    def setUp(self):
        self.d, self.t = MathDomain(verifier="provenance"), Task("t", COUNT, "28").public()

    def test_pal_uses_the_derivation_value_not_the_stated_answer(self):
        from apcr.strategies import PAL
        o = PAL(ScriptedModel(lambda m, t, s: reply(30, GOOD)), self.d).run(self.t)  # states 30, derivation gives 28
        self.assertEqual((o.answer, o.candidates[0]["verify_detail"]), (28, "program"))
        o = PAL(ScriptedModel(lambda m, t, s: reply(30, ["x = comb(5)"])), self.d).run(self.t)
        self.assertEqual((o.answer, o.candidates[0]["verify_detail"]), (30, "stated"))
        o = PAL(ScriptedModel(lambda m, t, s: reply(30, ["x = comb(5)"])), self.d, fallback_stated=False).run(self.t)
        self.assertTrue(o.abstained)

    def test_pal_sampling_votes_over_program_answers(self):
        from apcr.strategies import PAL
        ans = {0: (30, GOOD), 1: (28, GOOD), 2: (30, ["w = 30 + 5 - 5"])}
        o = PAL(ScriptedModel(lambda m, t, s: reply(*ans[s % 1000])), self.d, gen=Gen(0.7, 512), n=3).run(self.t)
        self.assertEqual(o.answer, 28)  # program answers 28, 28, (30 is asserted? no: PAL ignores provenance) 30

    def test_quorum(self):
        seeded = {0: 30, 1: 28, 2: 27}
        m = ScriptedModel(lambda msgs, t, s: reply(seeded[s % 1000]))
        o = IndependentSampling(m, self.d, n=3, min_support=2).run(self.t)
        self.assertTrue(o.abstained)  # three different answers: no answer has 2 votes
        m = ScriptedModel(lambda msgs, t, s: reply(30, ["w = 30"]))
        o = Escalate(m, self.d, gen=Gen(0.7, 512), parallel_max=2, min_support=5).run(self.t)
        self.assertTrue(o.abstained)  # 4 unverified votes for 30 < quorum 5

    def test_verification_overhead_is_recorded(self):
        o = Escalate(ScriptedModel(lambda m, t, s: reply(28, GOOD)), self.d).run(self.t)
        self.assertIsNotNone(o.candidates[0]["verify_ms"])
        self.assertGreaterEqual(o.cost["verify_ms"], 0)
