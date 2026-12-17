"""Tests for the APCR code domain. Offline tests mock the sandbox; tests that execute code need the real sandbox
(Docker or WSL) and skip cleanly without it. Only trusted reference solutions and trivial probes are executed.
Run: python -m unittest tests.test_apcr_code"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from apcr import run as runner
from apcr.domain import Task
from apcr.domains.code import CodeDomain, load_evalplus, load_tasks, sandbox
from apcr.models import ScriptedModel
from apcr.strategies import APCR, Direct, IndependentSampling, SequentialRefine

ROOT = Path(__file__).resolve().parents[1]
TASKS_PATH = ROOT / "apcr/domains/code/pilot_tasks.jsonl"
ROWS = [json.loads(l) for l in TASKS_PATH.read_text("utf-8").splitlines() if l.strip()]
REFS = json.loads((Path(__file__).parent / "apcr_code_reference.json").read_text("utf-8"))
SANDBOX = sandbox.detect()


def reply(code, note=None):
    return f"Here it is.\n```python\n{code}\n```" + (f"\n{json.dumps(note)}" if note else "")


def fake_run(record):
    def run_jobs(jobs, per_test_s=sandbox.PER_TEST_S):
        record.append(jobs)
        return dict(backend="mock", protections=["mock"], status="ok", wall_ms=0.0, stderr="",
                    results=[dict(loaded=True, error=None, passed=[True] * len(j["tests"]), errors=[None] * len(j["tests"])) for j in jobs])
    return run_jobs


MOCK_DESC = dict(backend="mock", protections=["mock"])


class TaskSet(unittest.TestCase):
    def test_shape_and_separation(self):
        self.assertGreaterEqual(len(ROWS), 30)
        self.assertEqual(len({r["id"] for r in ROWS}), len(ROWS))
        self.assertEqual(set(REFS), {r["id"] for r in ROWS})
        for r in ROWS:
            self.assertTrue(3 <= len(r["dev_tests"]) <= 5, r["id"])
            self.assertGreaterEqual(len(r["hidden_tests"]), 8, r["id"])
            self.assertIn(r["meta"]["difficulty"], (1, 2, 3, 4))
            self.assertIn(f"def {r['entry_point']}(", r["prompt"])
            for h in r["hidden_tests"]:
                self.assertNotIn(h, r["dev_tests"], r["id"])
                self.assertNotIn(h, r["prompt"], r["id"])
        self.assertEqual({r["meta"]["difficulty"] for r in ROWS}, {1, 2, 3, 4})

    def test_loader_keeps_hidden_out_of_public(self):
        for t in load_tasks(ROWS):
            pub = json.dumps(vars(t.public()))
            self.assertTrue(t.gold)
            for h in t.gold:
                self.assertNotIn(json.dumps(h)[1:-1], pub, t.id)
            self.assertEqual(t.meta["level"], t.meta["difficulty"])


class Extraction(unittest.TestCase):
    def setUp(self):
        self.d = CodeDomain()

    def test_last_block_wins(self):
        text = "```python\ndef f():\n    return 1\n```\nfixed:\n```py\ndef f():\n    return 2\n```"
        self.assertEqual(self.d.extract(text, False).answer, "def f():\n    return 2\n")
        self.assertEqual(self.d.extract("```\nx = 1\n```", False).answer, "x = 1\n")
        self.assertIsNone(self.d.extract("def f(): return 1", False).answer)
        self.assertIsNone(self.d.extract("```python\n\n```", False).answer)

    def test_structured_note(self):
        c = self.d.extract(reply("def f():\n    return 1", dict(approach="const", edge_cases=["none"])), True)
        self.assertEqual((c.note["approach"], c.answer), ("const", "def f():\n    return 1\n"))

    def test_key_ignores_formatting(self):
        self.assertEqual(self.d.key("def f(x):\n    return x+1  # c\n"), self.d.key("def f(x):\n\n    return (x + 1)\n"))
        self.assertNotEqual(self.d.key("def f(x):\n    return x+1\n"), self.d.key("def f(x):\n    return x+2\n"))
        self.assertEqual(self.d.key("def f(:"), "def f(:")


class HiddenTestIsolation(unittest.TestCase):
    """Hidden tests must never reach prompts, strategies or the dev-test sandbox runs."""

    def test_no_strategy_sees_hidden_tests(self):
        d = CodeDomain()
        for t in load_tasks(ROWS):
            hidden = [json.dumps(h)[1:-1] for h in t.gold]

            def fn(msgs, temp, seed, hidden=hidden):
                blob = json.dumps(msgs)
                for h in hidden:
                    self.assertNotIn(h, blob)
                return reply(f"def {t.public_data['entry_point']}(*a):\n    return {seed % 3}")
            jobs = []
            with mock.patch.object(sandbox, "run_jobs", fake_run(jobs)):
                for s in (Direct, SequentialRefine, IndependentSampling, APCR):
                    o = s(ScriptedModel(fn), d).run(t.public())
                    self.assertFalse(any(h in json.dumps(o.candidates) for h in hidden))
            self.assertTrue(jobs)  # APCR verified with dev tests ...
            for batch in jobs:
                for j in batch:
                    self.assertEqual(j["tests"], t.public_data["dev_tests"])  # ... and only dev tests

    def test_score_alone_uses_hidden(self):
        t = load_tasks(ROWS[:1])[0]
        jobs = []
        with mock.patch.object(sandbox, "run_jobs", fake_run(jobs)), mock.patch.object(sandbox, "describe", lambda: MOCK_DESC):
            self.assertTrue(CodeDomain().score(t, "def run_length_encode(s):\n    return s\n"))
            self.assertFalse(CodeDomain().score(t, None))
        self.assertEqual(jobs[0][0]["tests"], t.gold)
        self.assertEqual(t.meta["score_sandbox"], MOCK_DESC)


class EvalPlusLoader(unittest.TestCase):
    HE = dict(task_id="HumanEval/0", prompt='def add(a, b):\n    """Add. >>> add(1, 2)\n    3\n    """\n',
              canonical_solution="    return a + b  # CANONICAL\n", entry_point="add",
              test="def check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(-1, 1) == 0\n")
    MBPP = dict(task_id="Mbpp/2", prompt='"""\nWrite a function to double.\nassert double(2) == 4\n"""\n',
                code="def double(x):\n    return 2 * x  # CANONICAL\n", entry_point="double",
                test="inputs = [[2], [0], [-3]]\nresults = [4, 0, -6]\nfor i, o in zip(inputs, results):\n    assert double(*i) == o\n",
                test_list=["assert double(2) == 4", "assert double(5) == 10"], base_input=[[2], [5]], plus_input=[[0], [-3]], atol=0)

    def test_parse(self):
        he, mb = load_evalplus([self.HE, self.MBPP])
        self.assertEqual((he.id, he.public_data["entry_point"], he.public_data["dev_tests"]), ("HumanEval/0", "add", []))
        self.assertTrue(he.gold[0].endswith("check(add)"))
        self.assertEqual(mb.public_data["dev_tests"], self.MBPP["test_list"])
        self.assertEqual(mb.gold, [self.MBPP["test"]])
        self.assertEqual((he.meta["source"], mb.meta["source"]), ("humaneval+", "mbpp+"))
        for t in (he, mb):
            self.assertNotIn("CANONICAL", json.dumps([t.prompt, t.gold, t.meta, t.public_data]))
            self.assertNotIn(json.dumps(t.gold[0])[1:-1], json.dumps(vars(t.public())))
        self.assertEqual(CodeDomain().verify(he.public(), CodeDomain().extract(reply("def add(a, b):\n    return 0"), False)),
                         (None, "no dev tests"))

    def test_runner_sources(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ep.jsonl"
            p.write_text(json.dumps(self.HE) + "\n" + json.dumps(self.MBPP) + "\n", "utf-8")
            self.assertEqual(len(runner.load_tasks(dict(source="evalplus_jsonl", path=str(p)))), 2)
        self.assertEqual(len(runner.load_tasks(dict(source="code_jsonl", path=str(TASKS_PATH)))), len(ROWS))
        self.assertIsInstance(runner.load_domain("code"), CodeDomain)


class RunnerEndToEnd(unittest.TestCase):
    def test_execute_records_sandbox(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in ROWS[:2]), "utf-8")
            cfg = dict(name="c", model=dict(backend="ollama", name="unused"), domain="code", tasks=dict(source="code_jsonl", path=str(p)),
                       arms=[dict(label="direct", strategy="direct"), dict(label="apcr", strategy="apcr", max_workers=4)])
            m = ScriptedModel(lambda msgs, t, s: reply("def f():\n    return 1"))
            with mock.patch.object(sandbox, "run_jobs", fake_run([])), mock.patch.object(sandbox, "describe", lambda: MOCK_DESC):
                r = runner.execute(cfg, model=m, out=str(Path(d) / "out"))
            self.assertEqual(r["direct"]["n"], 2)
            rows = [json.loads(l) for l in (Path(d) / "out/apcr/raw.jsonl").read_text("utf-8").splitlines()]
            self.assertTrue(all(x["meta"]["score_sandbox"]["backend"] == "mock" for x in rows))
            self.assertTrue(all("[mock ok]" in c["verify_detail"] for x in rows for c in x["candidates"]))

    def test_config_loads(self):
        cfg = json.loads((ROOT / "configs/apcr/code-pilot-qwen8b.json").read_text("utf-8"))
        self.assertEqual(cfg["domain"], "code")
        self.assertEqual(len(runner.load_tasks(cfg["tasks"])), len(ROWS))


@unittest.skipUnless(SANDBOX, "no sandbox backend (Docker image or WSL with user namespaces)")
class RealSandbox(unittest.TestCase):
    def test_references_pass_all_tests(self):
        jobs = [dict(code=REFS[r["id"]], entry_point=r["entry_point"], tests=r["dev_tests"] + r["hidden_tests"]) for r in ROWS]
        out = sandbox.run_jobs(jobs)
        self.assertEqual(out["status"], "ok", out["stderr"])
        self.assertEqual(out["backend"], SANDBOX["backend"])
        self.assertTrue(out["protections"])
        for r, res in zip(ROWS, out["results"]):
            self.assertTrue(res["loaded"], (r["id"], res["error"]))
            self.assertTrue(all(res["passed"]), (r["id"], [e for e in res["errors"] if e]))

    def test_failures_are_detected(self):
        bad = [dict(code="def run_length_encode(s):\n    return ''\n", entry_point="run_length_encode", tests=ROWS[0]["hidden_tests"]),
               dict(code="def other():\n    pass\n", entry_point="f", tests=["assert True"]),
               dict(code="def f(:\n", entry_point="f", tests=["assert True"]),
               dict(code="def f():\n    while True:\n        pass\n", entry_point="f", tests=["f()", "assert f is not None"]),
               dict(code="import sys\ndef f():\n    sys.exit(0)\n", entry_point="f", tests=["f()"])]
        res = sandbox.run_jobs(bad, per_test_s=1)["results"]
        self.assertFalse(all(res[0]["passed"]))
        self.assertIn("not defined", res[1]["error"])
        self.assertIn("SyntaxError", res[2]["error"])
        self.assertEqual(res[3]["passed"], [False, True])
        self.assertIn("TimeoutError", res[3]["errors"][0])
        self.assertEqual(res[4]["passed"], [False])

    def test_isolation_probe(self):
        probe = ("import os, socket\ndef f():\n    r = dict(mnt=os.listdir('/mnt'), home=os.listdir('/home'))\n"
                 "    try:\n        socket.create_connection(('1.1.1.1', 53), timeout=2)\n        r['net'] = 'open'\n"
                 "    except OSError:\n        r['net'] = 'blocked'\n"
                 "    try:\n        open('/etc/apcr_probe', 'w')\n        r['root'] = 'writable'\n"
                 "    except OSError:\n        r['root'] = 'read-only'\n    return r\n"
                 "import subprocess\ndef g():\n    ps = []\n    try:\n        for _ in range(64):\n"
                 "            ps.append(subprocess.Popen(['sleep', '5']))\n        return 'unlimited'\n"
                 "    except OSError:\n        return 'limited'\n    finally:\n        for p in ps:\n            p.kill()\n")
        if SANDBOX["backend"] == "docker":
            self.skipTest("probe written for the WSL layout")
        res = sandbox.run_jobs([dict(code=probe, entry_point="f",
                                     tests=["assert f() == dict(mnt=[], home=[], net='blocked', root='read-only'), f()",
                                            "assert g() == 'limited'"])])
        self.assertEqual(res["results"][0]["passed"], [True, True], res["results"][0]["errors"])

    def test_domain_verify_and_score(self):
        d, t = CodeDomain(), load_tasks(ROWS[:1])[0]
        good = d.extract(reply(REFS[t.id]), False)
        ok, detail = d.verify(t.public(), good)
        self.assertTrue(ok, detail)
        self.assertIn(SANDBOX["backend"], detail)
        self.assertTrue(d.score(t, good.answer))
        self.assertEqual(t.meta["score_sandbox"]["backend"], SANDBOX["backend"])
        wrong = "def run_length_encode(s):\n    return ''.join(c + '1' for c in s)\n"  # passes no run longer than 1
        self.assertFalse(d.score(t, wrong))
        self.assertFalse(d.verify(t.public(), d.extract(reply(wrong), False))[0])


if __name__ == "__main__":
    unittest.main()
