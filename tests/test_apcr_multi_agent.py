"""Offline tests for apcr.multi_agent and apcr.coordination_analysis (ScriptedModel only; no model, no network)."""
import json
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from apcr import coordination_analysis as ca
from apcr import run as runner
from apcr.budget import Budget
from apcr.domain import Task
from apcr.domains.math import MathDomain
from apcr.models import ScriptedModel
from apcr.multi_agent import (STRATEGIES, CriticSolver, DisagreementTriggered, HierarchicalSupervisor, MixtureOfAgents,
                              MultiAgentDebate, SpecialistDebate)
from apcr.strategies import REGISTRY, build

Q = "A shop sells 3 pens at $4 each and 2 mugs at $5 each. How many dollars is the final amount?"
ROOT = Path(__file__).resolve().parents[1]


def reply(answer):
    return f"Reasoning...\nFinal answer: {answer}"


def conformist(first):
    """Round 0: agent j answers first[j]. Later rounds: adopt the most common peer answer shown (earliest on ties)."""
    def fn(msgs, temp, seed):
        peers = re.findall(r"Agent [A-Z]: answer (\S+);", msgs[-1]["content"])
        return reply(Counter(peers).most_common(1)[0][0] if peers else first[seed % 100 % len(first)])
    return fn


class Registration(unittest.TestCase):
    def test_registered_and_buildable(self):
        for s in STRATEGIES:
            self.assertIs(REGISTRY[s.name], s)
        b = build(dict(strategy="debate", n=4, rounds=1, budget=dict(max_calls=7), gen=dict(temperature=0.7), concurrency=2),
                  ScriptedModel(lambda m, t, s: reply(1)), MathDomain())
        self.assertEqual((b.params["n"], b.params["early_stop"], b.budget.max_calls, b.gen.temperature, b.concurrency), (4, False, 7, 0.7, 2))


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.d, self.t = MathDomain(), Task("t", Q, "22").public()

    def test_debate_converges_on_scripted_inputs(self):
        m = ScriptedModel(conformist([22, 22, 23]))
        o = MultiAgentDebate(m, self.d, n=3, rounds=2).run(self.t)
        self.assertEqual((o.answer, o.stop_reason, o.cost["calls"]), (22, "rounds", 9))
        self.assertEqual([d["distinct"] for d in o.decisions], [2, 1, 1])
        self.assertEqual({c["worker"] for c in o.candidates}, {f"a{j}.r{r}" for j in range(3) for r in range(3)})

    def test_debate_shows_own_and_peer_answers(self):
        seen = []

        def fn(msgs, temp, seed):
            seen.append(msgs[-1]["content"])
            return reply([22, 22, 23][seed % 100])
        MultiAgentDebate(ScriptedModel(fn), self.d, n=3, rounds=1).run(self.t)
        agent2 = seen[-1]  # round 1, agent 2
        self.assertIn("Your previous answer: 23", agent2)
        self.assertEqual(re.findall(r"Agent [A-Z]: answer (\S+);", agent2), ["22", "22"])

    def test_disagreement_trigger(self):
        o = DisagreementTriggered(ScriptedModel(conformist([22])), self.d, n=3).run(self.t)
        self.assertEqual((o.answer, o.stop_reason, o.cost["calls"]), (22, "consensus", 3))   # agreement: no debate
        o = DisagreementTriggered(ScriptedModel(conformist([22, 23, 22])), self.d, n=3).run(self.t)
        self.assertEqual((o.answer, o.stop_reason, o.cost["calls"]), (22, "rounds", 6))      # disagreement: one round

    def test_specialist_roles_reach_system_prompt(self):
        systems = []

        def fn(msgs, temp, seed):
            systems.append(msgs[0]["content"])
            return reply(22)
        SpecialistDebate(ScriptedModel(fn), self.d, rounds=0).run(self.t)
        for role, sys_ in zip(SpecialistDebate.ROLES, systems):
            self.assertTrue(sys_.startswith(role))

    def test_critic_solver_revises_then_stops_on_approval(self):
        def fn(msgs, temp, seed):
            c = msgs[-1]["content"]
            if "independent reviewer" in msgs[0]["content"]:
                return "Step 2 is wrong.\nISSUES FOUND" if "Final answer: 23" in c else "No errors.\nAPPROVED"
            return reply(22 if "reviewer wrote" in c else 23)
        o = CriticSolver(ScriptedModel(fn), self.d, rounds=3).run(self.t)
        self.assertEqual((o.answer, o.stop_reason, o.cost["calls"]), (22, "approved", 4))
        self.assertEqual([d["approved"] for d in o.decisions], [False, True])

    def test_hierarchical_decomposes_and_integrates(self):
        def fn(msgs, temp, seed):
            c = msgs[-1]["content"]
            if "supervisor" in msgs[0]["content"]:
                return "Q: total for pens?\n2. Q: total for mugs?"
            if "Your subquestion" in c:
                return "12" if "pens?" in c.split("Your subquestion")[1] else "10"
            return reply(22 if "A1: 12" in c and "A2: 10" in c else 0)
        o = HierarchicalSupervisor(ScriptedModel(fn), self.d).run(self.t)
        self.assertEqual((o.answer, o.stop_reason, o.cost["calls"]), (22, "integrated", 4))
        self.assertEqual(o.decisions[0]["subquestions"], ["total for pens?", "total for mugs?"])
        o = HierarchicalSupervisor(ScriptedModel(lambda m, t, s: reply(22)), self.d).run(self.t)
        self.assertEqual((o.answer, o.stop_reason, o.cost["calls"]), (22, "fallback", 2))

    def test_moa_layers_and_aggregator(self):
        def fn(msgs, temp, seed):
            return reply(22 if "Responses from other solvers" in msgs[-1]["content"] else [22, 23, 23][seed % 100])
        o = MixtureOfAgents(ScriptedModel(fn), self.d, layers=2, width=3).run(self.t)
        self.assertEqual((o.answer, o.stop_reason, o.cost["calls"]), (22, "layers", 7))
        self.assertEqual(o.candidates[-1]["worker"], "aggregator")

    def test_budgets_respected(self):
        for cls in STRATEGIES:
            for cap in (1, 2, 4):
                m = ScriptedModel(conformist([22, 23, 22]))
                o = cls(m, self.d, Budget(max_calls=cap)).run(self.t)
                self.assertLessEqual(o.cost["calls"], cap, cls.name)
                self.assertEqual(m.calls, o.cost["calls"], cls.name)
        m = ScriptedModel(conformist([22, 22, 23]))
        o = MultiAgentDebate(m, self.d, Budget(max_calls=4), n=3, rounds=2).run(self.t)
        self.assertEqual((o.stop_reason, o.cost["calls"], o.answer), ("budget", 4, 22))  # round-0 vote survives the cut
        o = MixtureOfAgents(ScriptedModel(lambda m, t, s: reply(5)), self.d, Budget(max_tokens=60), layers=3, width=3).run(self.t)
        self.assertEqual(o.stop_reason, "budget")
        self.assertLess(o.cost["calls"], 10)

    def test_parallel_matches_serial(self):
        a = MultiAgentDebate(ScriptedModel(conformist([22, 23, 23, 22])), self.d, n=4, rounds=2, concurrency=1).run(self.t)
        b = MultiAgentDebate(ScriptedModel(conformist([22, 23, 23, 22])), self.d, n=4, rounds=2, concurrency=4).run(self.t)
        self.assertEqual((a.answer, a.cost["tokens"], a.decisions), (b.answer, b.cost["tokens"], b.decisions))

    def test_strategies_never_see_gold(self):
        def fn(msgs, temp, seed):
            self.assertNotIn("SECRET", json.dumps(msgs))
            return "Q: part one?\nQ: part two?\n" + reply(1)
        task = Task("t", Q, "SECRET")
        for cls in STRATEGIES:
            cls(ScriptedModel(fn), self.d).run(task.public())


def row(id_, gold, initial_answers, correct, later=()):
    cands = [dict(worker=f"a{j}.r0", answer=a) for j, a in enumerate(initial_answers)]
    cands += [dict(worker=f"a{j}.r1", answer=a) for j, a in enumerate(later)]
    return dict(id=id_, gold=gold, correct=correct, candidates=cands, decisions=[])


class AnalysisTests(unittest.TestCase):
    def test_minority_override_hand_made(self):
        rows = [row("1", "22", [23, 23, 22], False),   # correct minority, overridden
                row("2", "22", [23, 22, 23], True),    # correct minority, rescued
                row("3", "22", [22, 22, 23], True),    # correct majority: not counted
                row("4", "7/2", ["3.5", 4, 4], False),  # equivalent forms are the same answer
                row("5", "22", [23, 23, 23], False)]   # no correct candidate: not counted
        r = ca.minority_override(rows)
        self.assertEqual((r["correct_minority"], r["overridden"], r["rescued"]), (3, 2, 1))
        self.assertAlmostEqual(r["override_rate"], 2 / 3)
        self.assertEqual(r["overridden_ids"], ["1", "4"])

    def test_minority_override_from_a_real_debate(self):
        o = MultiAgentDebate(ScriptedModel(conformist([23, 23, 22])), MathDomain(), n=3, rounds=1).run(Task("t", Q, "22").public())
        r = ca.minority_override([dict(id="t", gold="22", correct=o.answer == 22, candidates=o.candidates, decisions=o.decisions)])
        self.assertEqual((o.answer, r["correct_minority"], r["overridden"]), (23, 1, 1))

    def test_initial_round_for_apcr_rows(self):
        r = dict(candidates=[dict(worker=f"w{i}", answer=i) for i in range(6)], decisions=[dict(workers=2), dict(workers=4)])
        self.assertEqual([c["answer"] for c in ca.initial(r)], [0, 1])

    def test_error_correlation(self):
        rows = [row("1", "1", [1, 1, 2], True), row("2", "1", [2, 2, 1], False), row("3", "1", [1, 1, 1], True), row("4", "1", [2, 2, 2], False)]
        r = ca.error_correlation(rows)
        self.assertAlmostEqual(r["pairs"]["a0~a1"]["phi"], 1.0)
        self.assertAlmostEqual(r["pairs"]["a0~a2"]["phi"], 0.0)
        self.assertEqual(r["error_rate"]["a0"], 0.5)

    def test_marginal_workers(self):
        rows = [row("1", "1", [2, 1, 1], True), row("2", "1", [1, 2, 2], False)]
        m = ca.marginal_workers(rows)
        self.assertEqual([x["accuracy"] for x in m], [0.5, 0.5, 0.5])
        self.assertEqual([x["marginal"] for x in m], [None, 0.0, 0.0])
        rows = [row("1", "1", [2, 1, 1], True), row("2", "1", [2, 1, 1], True)]
        self.assertEqual([x["marginal"] for x in ca.marginal_workers(rows)], [None, 0.0, 1.0])

    def test_equal_budget_matcher_on_synthetic_summaries(self):
        sc = [dict(n=k, mean_tokens=100 * k, accuracy=a) for k, a in zip(range(1, 6), (0.5, 0.6, 0.65, 0.7, 0.72))]
        r = ca.match_equal_budget(dict(debate=dict(mean_tokens=250, accuracy=0.7), cheap=dict(mean_tokens=100, accuracy=0.4),
                                       pricey=dict(mean_tokens=640, accuracy=0.9)), sc)
        self.assertAlmostEqual(r["debate"]["sc_n"], 2.5)
        self.assertAlmostEqual(r["debate"]["sc_accuracy"], 0.625)
        self.assertAlmostEqual(r["debate"]["delta_vs_sc"], 0.075)
        self.assertEqual((r["cheap"]["sc_n"], r["cheap"]["in_range"]), (1, True))
        self.assertEqual((r["pricey"]["in_range"], r["pricey"]["sc_accuracy"], r["pricey"]["nearest_sc_n"]), (False, None, 5))
        r = ca.match_equal_budget(dict(edge=dict(mean_tokens=540, accuracy=0.8), near=dict(mean_tokens=290, accuracy=0.7)), sc)
        self.assertEqual((r["edge"]["rule"], r["edge"]["sc_n"]), ("within_tolerance", 5))   # end point within 10%
        self.assertEqual((r["near"]["rule"], r["near"]["sc_n"]), ("within_tolerance", 3))   # nearest point beats interpolation
        self.assertEqual(r["near"]["sc_accuracy"], 0.65)

    def test_bootstrap_vs_sc(self):
        ev = dict(prompt_tokens=50, completion_tokens=50)
        sc_rows = [dict(id=str(i), gold="1", candidates=[dict(answer=1), dict(answer=1)], events=[ev, ev], correct=True,
                        cost=dict(tokens=200)) for i in range(20)]
        arm = [dict(id=str(i), correct=i % 2 == 0, cost=dict(tokens=200)) for i in range(20)]
        b = ca.bootstrap_vs_sc(arm, sc_rows, reps=200)
        self.assertEqual(b["unmatched_resamples"], 0)
        self.assertLess(b["delta_ci95"][1], 0)  # arm 50% vs SC 100%

    def test_sc_points_from_prefixes(self):
        ev = dict(prompt_tokens=10, completion_tokens=5)
        rows = [dict(id="1", gold="1", candidates=[dict(answer=a) for a in (2, 1, 1)], events=[ev] * 3),
                dict(id="2", gold="1", candidates=[dict(answer=a) for a in (1, 1, 2)], events=[ev] * 3)]
        self.assertEqual(ca.sc_points(rows), [dict(n=1, mean_tokens=15, accuracy=0.5), dict(n=2, mean_tokens=30, accuracy=0.5),
                                              dict(n=3, mean_tokens=45, accuracy=1.0)])


class PilotConfigTests(unittest.TestCase):
    def test_pilot_config_runs_offline_and_analyzes(self):
        cfg = json.loads((ROOT / "configs/apcr/multi-agent-pilot-qwen8b.json").read_text("utf-8"))
        labels = {a["label"] for a in cfg["arms"]}
        self.assertTrue({"sc5", "apcr", "debate3x1", "critic-solver2", "moa4+agg", "disagree3"} <= labels)
        m = ScriptedModel(lambda msgs, t, s: reply(3) + "\n" + json.dumps(dict(answer="3", check="2+1")) + "\nAPPROVED")
        with tempfile.TemporaryDirectory() as d:
            r = runner.execute(cfg, model=m, out=d, limit=2)
            self.assertEqual(set(r), labels)
            rep = ca.report(Path(d))
            self.assertEqual((rep["n_common"], rep["sc_reference_arm"], len(rep["sc_curve"])), (2, "sc8", 8))
            self.assertEqual(set(rep["equal_budget"]), labels)
            ca.main([d])
            self.assertTrue((Path(d) / "coordination.json").exists())


if __name__ == "__main__":
    unittest.main()
