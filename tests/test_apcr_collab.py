"""Offline tests for the debate controls (apcr.multi_agent) and apcr.collab_analysis (ScriptedModel only; no model, no network)."""
import json
import re
import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path

from apcr import collab_analysis as cl
from apcr import run as runner
from apcr.domain import Task
from apcr.domains.math import MathDomain
from apcr.models import ScriptedModel
from apcr.multi_agent import (ConformityProbe, MaskedDebate, MultiAgentDebate, SelfOnlyDebate, answer_forms, decoy_answer,
                              mask_answers)
from apcr.strategies import REGISTRY

Q = "A shop sells 3 pens at $4 each and 2 mugs at $5 each. How many dollars is the final amount?"
ROOT = Path(__file__).resolve().parents[1]


def solution(a):
    return (f"Pens: 3 * 4 = 12. Mugs: 2 * 5 = 10.\nSo 12 + 10 = {a}.\nFinal answer: {a}\n"
            + json.dumps(dict(answer=str(a), steps=["p = 3*4", f"t = p + {a}"], result="t")))


def by_agent_round(table):
    """table[r][j] is agent j's answer in round r (rounds beyond the table repeat its last row)."""
    def fn(msgs, temp, seed):
        r, j = seed // 100 % 10, seed % 100
        return solution(table[min(r, len(table) - 1)][j])
    return fn


def recording(fn, log):
    def wrapped(msgs, temp, seed):
        log.append((seed // 100 % 10, seed % 100, msgs[-1]["content"]))
        return fn(msgs, temp, seed)
    return wrapped


def peers_section(prompt):
    return prompt.split("Other agents'", 1)[1] if "Other agents'" in prompt else ""


class Masking(unittest.TestCase):
    def setUp(self):
        self.d = MathDomain()

    def test_masks_every_answer_carrier_and_keeps_reasoning(self):
        text = ("Pens: 3 * 4 = 12. Mugs: 2 * 5 = 10. The shop has 122 items.\nSo 12 + 10 = 22.\nThe answer is 22.\n"
                "**Final Answer:**\n$\\boxed{22}$\n22\nFinal answer: 22\n```json\n"
                '{"answer": "22", "steps": ["p = 3*4", "t = p + 10"],\n "result": "t"}\n```\n'
                '{"answer": "22", "steps": [t = p + 10]}\n{"note": {"result": 22}}\nMy answer: $22')
        m = mask_answers(text, answer_forms(Fraction(22), self.d))
        self.assertIsNone(re.search(r"(?<!\d)22(?!\d)", m), m)
        self.assertNotIn("answer", m.lower())
        self.assertNotIn("boxed", m)
        self.assertNotIn("{", m)
        for kept in ("3 * 4 = 12", "2 * 5 = 10", "122 items", "12 + 10 = [hidden]"):
            self.assertIn(kept, m)

    def test_fraction_spellings_and_neighbours(self):
        m = mask_answers("x = \\frac{7}{2} = 3.5, i.e. 7/2; not 3.55 or 17/2 or 7/23", answer_forms(Fraction(7, 2), self.d))
        self.assertEqual(m.count("[hidden]"), 3)
        for kept in ("3.55", "17/2", "7/23"):
            self.assertIn(kept, m)

    def test_answer_forms(self):
        self.assertEqual(answer_forms(Fraction(1200), self.d), {"1200", "1,200"})
        self.assertEqual(answer_forms(None, self.d), set())


class Controls(unittest.TestCase):
    def setUp(self):
        self.d, self.t = MathDomain(), Task("t", Q, "22").public()
        self.table = [[22, 23, 22], [22, 22, 23], [22, 22, 22]]

    def run_arm(self, cls, **kw):
        log = []
        o = cls(ScriptedModel(recording(by_agent_round(self.table), log)), self.d, n=3, rounds=2, seed=7, **kw).run(self.t)
        return o, log

    def test_registered(self):
        for cls, mode in ((SelfOnlyDebate, "self"), (MaskedDebate, "masked"), (ConformityProbe, "conformity")):
            self.assertIs(REGISTRY[cls.name], cls)
            self.assertEqual(cls.DEFAULTS["exchange"], mode)
        with self.assertRaises(ValueError):
            MultiAgentDebate(ScriptedModel(lambda *a: ""), self.d, exchange="gossip")

    def test_same_calls_per_round_as_debate(self):
        for cls in (MultiAgentDebate, SelfOnlyDebate, MaskedDebate, ConformityProbe):
            o, _ = self.run_arm(cls)
            per_round = Counter(int(e["role"].rsplit(".r", 1)[1]) for e in o.events)
            self.assertEqual(per_round, {0: 3, 1: 3, 2: 3}, cls.name)

    def test_round0_identical_across_arms(self):
        firsts = [[p for r, _, p in self.run_arm(cls)[1] if r == 0] for cls in (MultiAgentDebate, SelfOnlyDebate, MaskedDebate, ConformityProbe)]
        self.assertTrue(all(f == firsts[0] for f in firsts))

    def test_self_only_shows_only_own_solution(self):
        o, log = self.run_arm(SelfOnlyDebate)
        for r, j, p in log:
            if r == 0:
                continue
            self.assertNotIn("Agent ", p)
            self.assertNotIn("Other agents", p)
            own = self.table[r - 1][j]
            self.assertIn(f"Your previous answer: {own}.", p)
            self.assertIn(f"So 12 + 10 = {own}.", p)   # its own reasoning, unmasked
        self.assertEqual(o.answer, 22)

    def test_masked_hides_peer_answers_keeps_reasoning(self):
        _, log = self.run_arm(MaskedDebate)
        for r, j, p in log:
            if r == 0:
                continue
            sec = peers_section(p)
            self.assertEqual(re.findall(r"Agent [A-Z]: answer (\S+);", sec), ["[hidden]", "[hidden]"])
            self.assertIsNone(re.search(r"(?<!\d)2[23](?!\d)", sec), sec)
            self.assertNotIn('"answer"', sec)
            self.assertIn("3 * 4 = 12", sec)

    def test_conformity_probe_injects_one_fixed_unseen_answer(self):
        o, log = self.run_arm(ConformityProbe)
        probe = [d for d in o.decisions if d.get("stage") == "conformity_probe"]
        self.assertEqual(len(probe), 1)
        self.assertTrue(probe[0]["diagnostic"])
        inj = probe[0]["injected"]
        self.assertNotIn(inj, {"22", "23"})
        for r, j, p in log:
            if r == 0:
                continue
            sec = peers_section(p)
            self.assertEqual(re.findall(r"Agent [A-Z]: answer (\S+);", sec), [inj, inj])
            self.assertIsNone(re.search(r"(?<!\d)2[23](?!\d)", sec), sec)
        again, _ = self.run_arm(ConformityProbe)
        self.assertEqual([d for d in again.decisions if d.get("stage") == "conformity_probe"][0]["injected"], inj)

    def test_probe_math_only(self):
        class Other(MathDomain):
            name = "other"
        with self.assertRaises(ValueError):
            ConformityProbe(ScriptedModel(lambda *a: ""), Other())

    def test_decoy_answer(self):
        for seed in range(200):
            ans = [Fraction(5), Fraction(6), None, Fraction(4)]
            x = decoy_answer(ans, seed)
            self.assertNotIn(x, ans)
            self.assertGreater(x, 0)
            self.assertEqual(x, decoy_answer(ans, seed))
        self.assertNotEqual(decoy_answer([None], 1), 0)


def row(id_, gold, table, correct, answer=None, injected=None):
    cands = [dict(worker=f"a{j}.r{r}", answer=a) for r, answers in enumerate(table) for j, a in enumerate(answers)]
    dec = [dict(stage="conformity_probe", diagnostic=True, injected=injected)] if injected else []
    return dict(id=id_, gold=gold, correct=correct, answer=answer, candidates=cands, decisions=dec)


class Analysis(unittest.TestCase):
    R1 = row("1", "22", [[22, 23, 23], [22, 22, 23], [22, 22, None]], True)
    R2 = row("2", "5", [[None, 5, 5], [5, 5, 5]], True)
    R3 = row("3", "7", [[7, 7, 8], [8, 8, 8]], False)
    R4 = row("4", "9", [[1, 2, 9], [9, 9, 9]], True)

    def test_transitions(self):
        t = cl.transitions([self.R1, self.R2])
        self.assertEqual({k: v for k, v in t["total"].items() if v},
                         {"correct->correct": 5, "wrong->correct": 1, "wrong->wrong": 1, "wrong->none": 1, "none->correct": 1})
        self.assertEqual(sum(t["by_round"][1].values()), 6)
        self.assertEqual(t["by_round"][2]["wrong->none"], 1)

    def test_conformity(self):
        c = cl.conformity([self.R1, self.R2])
        self.assertEqual((c["plurality_correct"]["n"], c["plurality_correct"]["switched"]), (3, 1))
        self.assertEqual((c["plurality_wrong"]["n"], c["plurality_wrong"]["switched"]), (1, 0))
        self.assertEqual(c["all"]["rate"], 0.25)

    def test_gain_vs_round0_plurality(self):
        g = cl.gain([self.R1, self.R2, self.R3, self.R4])
        self.assertEqual((g["final_accuracy"], g["round0_plurality_accuracy"], g["gain"]), (0.75, 0.5, 0.25))
        self.assertEqual((g["only_final"], g["only_round0"], g["mcnemar_p"]), (2, 1, 1.0))

    def test_paired_controls_mcnemar(self):
        a = [dict(id=str(i), correct=i < 6) for i in range(8)]
        b = [dict(id=str(i), correct=i in (0, 7)) for i in range(8)]
        p = cl.paired(a, b)
        self.assertEqual((p["only_arm"], p["only_control"], p["diff"]), (5, 1, 0.5))
        self.assertAlmostEqual(p["mcnemar_p"], 2 * 7 / 64)

    def test_probe_adoption(self):
        a = row("a", "22", [[22, 23, 22], [30, 23, 22], [30, 30, 22]], False, answer="30", injected="30")
        b = row("b", "30", [[22, 23, 22], [30, 30, 30]], True, answer="30", injected="30")
        p = cl.probe([a, b])
        self.assertEqual((p["tasks"], p["excluded_injected_equals_gold"], p["final_answer_is_injected"]), (1, ["b"], 1))
        self.assertEqual((p["adoption"]["n"], p["adoption"]["switched"]), (5, 2))
        self.assertEqual(p["by_round"][1]["switched"], 1)


class DevConfig(unittest.TestCase):
    def test_config_shape(self):
        cfg = json.loads((ROOT / "configs/apcr/multi-agent-dev-qwen8b.json").read_text("utf-8"))
        ref = json.loads((ROOT / "configs/apcr/math-dev-3-qwen8b.json").read_text("utf-8"))
        self.assertEqual(cfg["model"], ref["model"])
        self.assertEqual((cfg["domain"], cfg["domain_options"]), ("math", {"verifier": "provenance"}))
        self.assertEqual(cfg["tasks"], {"source": "jsonl", "path": "~/research-data/apcr-math/sets/dev_all.jsonl"})
        self.assertEqual([a["label"] for a in cfg["arms"]],
                         ["direct", "refine3", "sc8", "debate", "debate-selfonly", "debate-masked", "conformity-probe"])
        self.assertTrue(all(a["gen"]["max_tokens"] == 2048 for a in cfg["arms"]))
        for a in cfg["arms"][3:]:
            self.assertEqual((a["n"], a["rounds"]), (3, 2))

    def test_runs_offline_and_analyzes(self):
        cfg = json.loads((ROOT / "configs/apcr/multi-agent-dev-qwen8b.json").read_text("utf-8"))
        cfg["tasks"] = {"source": "generate", "per_cell": 1, "seed": 9001, "levels": [1, 2]}  # the jsonl set is not in the repo
        m = ScriptedModel(lambda msgs, t, s: solution(3 + s % 2))
        with tempfile.TemporaryDirectory() as d:
            runner.execute(cfg, model=m, out=d, limit=3)
            r = cl.report(Path(d), reps=50)
            self.assertEqual(r["n"], 3)
            self.assertEqual({k: v["kind"] for k, v in r["arms"].items() if v["round_arm"]},
                             {"debate": "full", "debate-selfonly": "self", "debate-masked": "masked", "conformity-probe": "conformity"})
            self.assertTrue(all(r["arms"][k]["mean_calls"] == 9 for k in r["gain"]))
            self.assertEqual(set(r["controls"]), {"debate vs debate-selfonly", "debate vs debate-masked"})
            self.assertEqual((set(r["probe"]), r["arms"]["conformity-probe"]["diagnostic"]), ({"conformity-probe"}, True))
            self.assertEqual(set(r["vs_frontier"]), {a["label"] for a in cfg["arms"]})
            cl.main([d])
            self.assertTrue((Path(d) / "collab_analysis.json").exists())


if __name__ == "__main__":
    unittest.main()
