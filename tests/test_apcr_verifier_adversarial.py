"""Adversarial cases for the provenance verifier (v2.1). Each case states what the verifier does with it:
CAUGHT = not verified (correctly), KNOWN_FALSE_ACCEPT = a wrong answer that verifies, by construction.
The known false accepts are pinned on purpose: if a change ever 'fixes' one, the test and docs must be updated together.
"""
import unittest
from fractions import Fraction as F

from apcr.domains.math import derivation_value, verify_provenance
from apcr.safe_math import UnsafeExpression, evaluate

COMMITTEE = "A club has 5 women and 3 men. In how many ways can a committee of 2 people be chosen?"  # gold 28
AT_LEAST = "A club has 4 women and 6 men. How many committees of 2 people contain at least one woman?"  # gold 30
APPLES = "Tom has 12 apples. He gives 5 to Ann and then buys 7 more. How many apples does he have now?"  # gold 14
DICE = "Two fair six-sided dice are rolled. What is the probability that the sum equals 10?"  # gold 1/12
URN = "An urn has 3 red and 2 blue balls. Two balls are drawn without replacement. What is the probability that both are red?"  # gold 3/10


def v(prompt, steps, answer, **kw):
    return verify_provenance(prompt, dict(answer=str(answer), steps=steps), F(answer), **kw)


class SemanticallyWrongButConsistent(unittest.TestCase):
    def test_wrong_setup_known_false_accept(self):  # ignores 'at least one woman': counts all committees
        ok, _, _ = v(AT_LEAST, ["people = 4 + 6", "x = comb(people, 2)"], 45)
        self.assertTrue(ok)  # KNOWN_FALSE_ACCEPT (gold 30)

    def test_wrong_operation_known_false_accept(self):  # adds the apples he gave away
        self.assertTrue(v(APPLES, ["a = 12 + 5", "b = a + 7"], 24)[0])  # KNOWN_FALSE_ACCEPT (gold 14)

    def test_misread_number_caught(self):  # 15 is not in the problem
        ok, detail, st = v(APPLES, ["a = 15 - 5", "b = a + 7"], 17)
        self.assertFalse(ok)
        self.assertEqual(st["asserted"], 1)

    def test_correct_derivation(self):
        self.assertTrue(v(APPLES, ["a = 12 - 5", "b = a + 7"], 14)[0])


class Circular(unittest.TestCase):
    def test_answer_typed_as_literal(self):
        self.assertFalse(v(COMMITTEE, ["x = 28"], 28)[0])

    def test_answer_smuggled_into_arithmetic(self):
        self.assertFalse(v(COMMITTEE, ["x = 5 + 3 - 8 + 28"], 28)[0])  # 28 is asserted

    def test_self_reference(self):
        self.assertFalse(v(COMMITTEE, ["x = x + 1"], 28)[0])

    def test_redefinition_laundering(self):
        self.assertFalse(v(COMMITTEE, ["x = 28", "x = x * 1"], 28)[0])

    def test_degenerate_dependence_caught(self):  # uses problem numbers only nominally: the result is the constant 2
        ok, detail, _ = v(APPLES, ["z = (12 - 5) * 0", "x = z + 2"], 2)  # 2 is only a basic constant here
        self.assertFalse(ok)
        self.assertIn("does not change", detail)
        self.assertTrue(v(APPLES, ["z = (12 - 5) * 0", "x = z + 2"], 2, require_dependence=False)[0])  # v2 accepted it

    def test_cancelling_ratio_caught(self):  # 5/5 restates the constant 1
        self.assertFalse(v(COMMITTEE, ["x = 5 / 5"], 1)[0])

    def test_restating_a_problem_number_passes(self):  # depends on 12 genuinely; correct only if the answer is 12
        ok, _, st = v(APPLES, ["a = 12 + 5 - 5"], 12)
        self.assertTrue(ok)  # KNOWN_FALSE_ACCEPT if the answer is wrong (gold 14)
        self.assertEqual(st["problem_values_used"], 1)


class Irrelevant(unittest.TestCase):
    def test_irrelevant_with_asserted_constant_caught(self):
        self.assertFalse(v(COMMITTEE, ["x = 5 * 3 + 13"], 28)[0])

    def test_irrelevant_from_problem_numbers_known_false_accept(self):
        ok, _, st = v(COMMITTEE, ["x = 5 * 3"], 15)
        self.assertTrue(ok)  # KNOWN_FALSE_ACCEPT (gold 28)
        self.assertEqual((st["problem_values_used"], st["problem_values"]), (2, 2))

    def test_optional_used_fraction_policy(self):  # the committee size 2 is unused by '5 * 3'
        self.assertFalse(v(COMMITTEE, ["x = 5 * 3"], 15, min_used_fraction=1.0)[0])
        self.assertTrue(v(COMMITTEE, ["p = 5 + 3", "x = comb(p, 2)"], 28, min_used_fraction=1.0)[0])


class WrongAssumptions(unittest.TestCase):
    def test_enumerated_count_wrong_caught_only_when_strict(self):  # assumes 4 outcomes sum to 10 (there are 3)
        steps = ["total = 6 * 6", "fav = 4", "p = fav / total"]
        self.assertFalse(v(DICE, steps, F(1, 9))[0])  # 4 is asserted: caught under the strict policy
        self.assertTrue(v(DICE, steps, F(1, 9), max_asserted=1)[0])  # KNOWN_FALSE_ACCEPT under a looser policy

    def test_wrong_count_coinciding_with_a_problem_number_known_false_accept(self):
        # 'fav = 2' (wrong: there are 3 outcomes) is classed as a problem number because the problem says "Two dice"
        ok, _, st = v(DICE, ["total = 6 * 6", "fav = 2", "p = fav / total"], F(1, 18))
        self.assertTrue(ok)  # KNOWN_FALSE_ACCEPT (gold 1/12)
        self.assertEqual(st["asserted"], 0)

    def test_with_replacement_assumption_known_false_accept(self):
        self.assertTrue(v(URN, ["n = 3 + 2", "p = (3 / n) * (3 / n)"], F(9, 25))[0])  # KNOWN_FALSE_ACCEPT (gold 3/10)

    def test_correct_without_replacement(self):
        self.assertTrue(v(URN, ["n = 3 + 2", "p = (3 / n) * ((3 - 1) / (n - 1))"], F(3, 10))[0])


class Robustness(unittest.TestCase):
    def test_evaluator_errors_do_not_raise(self):
        for e in ("comb(5)", "factorial(-1)", "pow(2, 3, 0)", "min()", "floor(1, 2)", "comb(-1, 2)"):
            with self.assertRaises(UnsafeExpression):
                evaluate(e)
        self.assertFalse(v(COMMITTEE, ["x = comb(5)"], 28)[0])

    def test_derivation_value_for_pal(self):
        self.assertEqual(derivation_value(dict(steps=["p = 5 + 3", "x = comb(p, 2)"])), 28)
        self.assertIsNone(derivation_value(dict(steps=["x = comb(5)"])))
        self.assertIsNone(derivation_value({}))


if __name__ == "__main__":
    unittest.main()
