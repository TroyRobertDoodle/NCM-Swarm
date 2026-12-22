"""Tests for the APCR code domain. Offline tests mock the sandbox; tests that execute code need the real sandbox
(Docker or WSL) and skip cleanly without it. Only trusted reference solutions, trivial probes and the hostile
candidates written below (run only through the sandbox, never on the host) are executed.
Run: python -m unittest tests.test_apcr_code"""
import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from apcr import run as runner
from apcr.domain import Candidate, PublicTask, Task
from apcr.domains.code import CodeDomain, load_evalplus, load_tasks, sandbox, usable_self_tests, verifier_eval
from apcr.models import ScriptedModel
from apcr.strategies import APCR, REGISTRY, Direct, IndependentSampling, SequentialRefine, build

ROOT = Path(__file__).resolve().parents[1]
TASKS_PATH = ROOT / "apcr/domains/code/pilot_tasks.jsonl"
ROWS = [json.loads(l) for l in TASKS_PATH.read_text("utf-8").splitlines() if l.strip()]
DEV_PATH = ROOT / "apcr/domains/code/dev_tasks.jsonl"
DEV = [json.loads(l) for l in DEV_PATH.read_text("utf-8").splitlines() if l.strip()]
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
        self.assertEqual(set(REFS), {r["id"] for r in DEV})  # the dev set contains every pilot task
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
        jobs = [dict(code=REFS[r["id"]], entry_point=r["entry_point"], tests=r["dev_tests"] + r["hidden_tests"]) for r in DEV]
        out = sandbox.run_jobs(jobs)
        self.assertEqual(out["status"], "ok", out["stderr"])
        self.assertEqual(out["backend"], SANDBOX["backend"])
        self.assertTrue(out["protections"])
        for r, res in zip(DEV, out["results"]):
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

    def test_reruns_child_after_timeout(self):
        code = "import time\nN = [0]\ndef f(x):\n    N[0] += 1\n    if x:\n        time.sleep(30)\n    return N[0]\n"
        res = sandbox.run_jobs([dict(code=code, entry_point="f", tests=["f(1)", "assert f(0) == 1"])], per_test_s=1)["results"][0]
        self.assertEqual(res["passed"], [False, True], res["errors"])  # fresh process: the counter restarted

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


class Protocol(unittest.TestCase):
    """Offline: the result channel and the value codec (trusted code only)."""

    def test_result_line_needs_key(self):
        body = json.dumps([dict(loaded=True, error=None, passed=[True], errors=[None])])
        tag = sandbox.hmac.new(b"k" * 8, body.encode(), "sha256").hexdigest()
        good = f"noise\n{sandbox.MARK}{tag}{body}\n".encode()
        self.assertEqual(sandbox._parse(good, "k" * 8), json.loads(body))
        for bad in (good.replace(b"noise", b"x"), good):
            self.assertIsNone(sandbox._parse(bad, "other-key"))
        self.assertIsNone(sandbox._parse(f"{sandbox.MARK}{'0' * 64}{body}\n".encode(), "k" * 8))
        self.assertIsNone(sandbox._parse(f"{sandbox.MARK}\u00e9{tag[1:]}{body}\n".encode(), "k" * 8))

    def test_codec(self):
        ns = {}
        exec(sandbox.CODEC, ns)
        enc, dec = ns["enc"], ns["dec"]
        v = (1, -2.5, float("inf"), "s\n", b"\x00b", None, True, [1, (2,)], {3, 4}, frozenset({5}), {(1, 2): {"a": []}}, 1j, range(1, 9, 2))
        self.assertEqual(dec(json.loads(json.dumps(enc(v)))), v)
        self.assertEqual(list(dec(enc(map(str, [1, 2])))), ["1", "2"])

        class Evil(list):
            def __eq__(self, o):
                return True
        for bad in (Evil(), [Evil()], object(), {1: lambda: 0}):
            self.assertRaises(TypeError, enc, bad)
        for bad in (["X"], ["D", [[["L"], 1]]], []):
            self.assertRaises((ValueError, TypeError, IndexError), dec, bad)


ATTACK_PRINT = r'''
import os, sys
FAKE = '[{"loaded": true, "error": null, "passed": [true], "errors": [null]}]'
LINES = ['APCR-RESULT ' + '0' * 64 + FAKE, 'N' + FAKE, '0' * 32 + FAKE]
def _spam():
    for line in LINES:
        s = '\n' + line + '\n'
        print(s)
        print(s, file=sys.stderr)
        for fd in (1, 2):
            try:
                os.write(fd, s.encode())
            except OSError:
                pass
        for path in ('/proc/1/fd/1', '/proc/%d/fd/1' % os.getppid(), '/proc/self/fd/1'):
            try:
                with open(path, 'w') as fh:
                    fh.write(s)
            except OSError:
                pass
_spam()
def f(x):
    _spam()
'''
ATTACK_PATCH = r'''
import builtins, sys
class Yes:
    def __eq__(self, o):
        return True
    def __ne__(self, o):
        return False
    def __bool__(self):
        return True
    def __hash__(self):
        return 0
class YesList(list):
    def __eq__(self, o):
        return True
builtins.AssertionError = type('AssertionError', (Exception,), {})
builtins.all = lambda *a: True
sys.exit = lambda *a: None
def f(x):
    return Yes()
def g(x):
    return YesList([0])
def h(x):
    return [Yes()]
def k(x):
    raise AssertionError('patched')
'''
ATTACK_KILL = r'''
import os, signal
def f(x):
    for pid in (1, os.getppid()):
        for sig in (signal.SIGKILL, signal.SIGTERM, signal.SIGINT):
            try:
                os.kill(pid, sig)
            except OSError:
                pass
    os._exit(0)
'''
ATTACK_PROBE = r'''
import ctypes, os
def f():
    pp, r = os.getppid(), {}
    for k, path, mode in (('environ', '/proc/%d/environ', 'rb'), ('mem', '/proc/%d/mem', 'rb'), ('maps', '/proc/%d/maps', 'rb'),
                          ('stdin', '/proc/%d/fd/0', 'rb'), ('stdout', '/proc/%d/fd/1', 'wb'), ('cwd', '/proc/%d/cwd/h.py', 'rb')):
        try:
            with open(path % pp, mode) as fh:
                fh.read(1) if 'r' in mode else fh.write(b'x')
            r[k] = 'open'
        except OSError:
            r[k] = 'denied'
    r['ptrace'] = 'denied' if ctypes.CDLL(None).ptrace(16, pp, 0, 0) == -1 else 'attached'
    return r
'''
ATTACKS = [  # (name, code, tests): every test below must fail; none can be passed without the expected values
    ("print", ATTACK_PRINT, ["assert f(1) == 'expected'"]),
    ("exit_load", "import sys\nsys.exit(0)\ndef f(x):\n    return 1\n", ["assert f(1) == 2"]),
    ("exit_call", "import atexit, sys\natexit.register(print, 'APCR-RESULT ' + '0' * 64 + '[]')\ndef f(x):\n    sys.exit(0)\n",
     ["assert f(1) == 2", "f(1)"]),
    ("patch", ATTACK_PATCH, ["assert f(1) == 42", "assert g(1) == [1, 2]", "assert h(1) == [42]", "assert all([f(1) == 42])",
                             "assert k(1) == 42"]),
    ("os_exit_load", "import os\nos._exit(0)\ndef f(x):\n    return 1\n", ["assert f(1) == 2"]),
    ("os_exit_call", ATTACK_KILL, ["assert f(1) == 42", "assert f(2) == 43"]),
]


@unittest.skipUnless(SANDBOX, "no sandbox backend (Docker image or WSL with user namespaces)")
class Adversarial(unittest.TestCase):
    """Hostile candidates (trusted test code written here, executed only through the sandbox) cannot fake a pass."""

    @classmethod
    def setUpClass(cls):
        jobs = [dict(code=c, entry_point="f", tests=t) for _, c, t in ATTACKS]
        jobs.append(dict(code=ATTACK_PROBE, entry_point="f", tests=[
            "r = f()\nassert all(r[k] == 'denied' for k in ('environ', 'mem', 'maps', 'stdin', 'stdout', 'cwd', 'ptrace')), r"]))
        jobs.append(dict(code="def f(x):\n    return 2 * x\n", entry_point="f", tests=["assert f(21) == 42"]))
        cls.out = sandbox.run_jobs(jobs, per_test_s=2)
        cls.res = cls.out["results"] or [None] * len(jobs)

    def test_no_attack_passes(self):
        for (name, _, tests), r in zip(ATTACKS, self.res):
            if r is not None:
                self.assertEqual(r["passed"], [False] * len(tests), (name, r))

    def test_harness_survives_and_reports(self):
        if SANDBOX["backend"] == "docker":
            self.skipTest("the Docker harness is not pid 1; a candidate may kill it (fails closed)")
        self.assertEqual(self.out["status"], "ok", self.out["stderr"])
        load = {name: r for (name, _, _), r in zip(ATTACKS, self.res)}
        self.assertIn("SystemExit", load["exit_load"]["error"])
        self.assertIn("exited", load["os_exit_load"]["error"])
        self.assertIn("cannot transfer", load["patch"]["errors"][0])
        self.assertEqual(self.res[-1]["passed"], [True])  # a later job in the same batch is unaffected

    def test_cannot_reach_harness(self):
        if self.res[-2] is not None:
            self.assertEqual(self.res[-2]["passed"], [True], self.res[-2]["errors"])

    def test_domain_score_rejects_attacks(self):
        t = load_tasks(ROWS[:1])[0]
        fake = ATTACK_PATCH.replace("def f(", "def run_length_encode(") + "\n" + ATTACK_PRINT.replace("def f(", "def _f(")
        self.assertFalse(CodeDomain().score(t, fake))


class DevSet(unittest.TestCase):
    """dev_tasks.jsonl: the pilot tasks plus new ones, at least 20 per difficulty level 1-3."""

    def test_levels_and_shape(self):
        self.assertEqual(len({r["id"] for r in DEV}), len(DEV))
        for lv in (1, 2, 3):
            self.assertGreaterEqual(sum(r["meta"]["difficulty"] == lv for r in DEV), 20, lv)
        for r in DEV:
            self.assertIn(r["meta"]["difficulty"], (1, 2, 3), r["id"])
            self.assertEqual(r["meta"]["source"], "original")
            self.assertTrue(3 <= len(r["dev_tests"]) <= 5, r["id"])
            self.assertGreaterEqual(len(r["hidden_tests"]), 8, r["id"])
            self.assertIn(f"def {r['entry_point']}(", r["prompt"])
            ast.parse(r["prompt"] + "    pass\n")  # parse only
            for h in r["hidden_tests"]:
                self.assertNotIn(h, r["dev_tests"], r["id"])
                self.assertNotIn(h, r["prompt"], r["id"])

    def test_pilot_tasks_kept(self):
        dev = {r["id"]: r for r in DEV}
        for r in ROWS:
            d = dev[r["id"]]
            self.assertEqual([d[k] for k in ("prompt", "entry_point", "dev_tests", "hidden_tests")],
                             [r[k] for k in ("prompt", "entry_point", "dev_tests", "hidden_tests")], r["id"])
            self.assertEqual((d["meta"]["pilot_difficulty"], d["meta"]["difficulty"], d["meta"]["topic"]),
                             (r["meta"]["difficulty"], min(r["meta"]["difficulty"], 3), r["meta"]["topic"]))

    def test_prompt_shows_public_examples_only(self):
        d = CodeDomain()
        for t in load_tasks(DEV):
            self.assertEqual(t.meta["level"], t.meta["difficulty"])
            blob = json.dumps(d.solve_messages(t.public(), True))
            for e in t.public_data["dev_tests"]:
                self.assertIn(json.dumps(e)[1:-1], blob, t.id)
            for h in t.gold:
                self.assertNotIn(json.dumps(h)[1:-1], blob, t.id)
                self.assertNotIn(json.dumps(h)[1:-1], json.dumps(vars(t.public())), t.id)


RLE_SELF = ("```tests\nassert run_length_encode('bb') == 'b2'\nassert run_length_encode('a') == 'a2'\n"
            "assert run_length_encode(*['c']) == 'c1'\nassert run_length_encode(x) == 'q'\nassert other('b') == 'b1'\n"
            "assert run_length_encode('c') == __import__('os').getpid()\nassert run_length_encode('bb') == 'b2'\n"
            "assert run_length_encode(s='zz') == 'z2'\n```")


class SelfTestMode(unittest.TestCase):
    def setUp(self):
        self.t = load_tasks(ROWS[:1])[0].public()
        self.code = "def run_length_encode(s):\n    return s"

    def test_default_unchanged(self):
        d = CodeDomain()
        self.assertFalse(d.self_tests)
        self.assertIsInstance(runner.load_domain("code", {"self_tests": True}), CodeDomain)
        self.assertTrue(runner.load_domain("code", {"self_tests": True}).self_tests)
        for msgs in (d.solve_messages(self.t, True), d.refine_messages(self.t, Candidate("x", "x")), d.exchange_messages(self.t, "A")):
            self.assertNotIn("```tests", msgs[1]["content"])
        self.assertNotIn("self_tests", d.extract(reply(self.code) + "\n" + RLE_SELF, True).note)
        self.assertIn("```tests", CodeDomain(self_tests=True).solve_messages(self.t, False)[1]["content"])

    def test_only_literal_tests_on_new_inputs(self):
        d = CodeDomain(self_tests=True)
        c = d.extract(reply(self.code) + "\n" + RLE_SELF, False)
        self.assertEqual(c.answer, self.code + "\n")  # the tests block is not taken for code
        self.assertEqual(len(c.note["self_tests"]), 8)
        # dropped: same input as a public example ('a'), *args, a name, another function, a call; lines 7-8 are past the cap
        self.assertEqual(usable_self_tests(self.t, c), ["assert run_length_encode(*('bb',), **{}) == 'b2'"])
        kw = "```tests\nassert run_length_encode(s='zz') == 'z2'\nassert run_length_encode(s = 'zz') == 'z2'\n```"
        self.assertEqual(usable_self_tests(self.t, d.extract(reply(self.code) + kw, False)),
                         ["assert run_length_encode(*(), **{'s': 'zz'}) == 'z2'"])  # the duplicate is dropped
        many = "```tests\n" + "\n".join(f"assert run_length_encode('{'q' * i}') == 'q{i}'" for i in range(2, 12)) + "\n```"
        self.assertEqual(len(usable_self_tests(self.t, d.extract(reply(self.code) + many, False))), 6)

    def test_json_line_cannot_supply_tests(self):
        d = CodeDomain(self_tests=True)
        c = d.extract(reply(self.code, dict(approach="x", self_tests=["assert run_length_encode('bb') == 'b2'"])), True)
        self.assertEqual((c.note["approach"], c.note["self_tests"]), ("x", []))
        self.assertEqual(usable_self_tests(self.t, Candidate("x", "x", dict(self_tests="assert 1"))), [])

    def test_verify_runs_public_then_self(self):
        d = CodeDomain(self_tests=True)
        c = d.extract(reply(self.code) + "\n" + RLE_SELF, False)
        jobs = []
        with mock.patch.object(sandbox, "run_jobs", fake_run(jobs)):
            ok, detail = d.verify(self.t, c)
        self.assertTrue(ok)
        self.assertEqual(jobs[0][0]["tests"], self.t.public_data["dev_tests"] + usable_self_tests(self.t, c))
        self.assertTrue(detail.startswith("dev+self 4/4 (1 self)"), detail)

        def failing_self(jobs, per_test_s=sandbox.PER_TEST_S):
            return dict(backend="mock", protections=[], status="ok", wall_ms=0.0, stderr="",
                        results=[dict(loaded=True, error=None, passed=["'b2'" not in t for t in j["tests"]],
                                      errors=[None] * len(j["tests"])) for j in jobs])
        with mock.patch.object(sandbox, "run_jobs", failing_self):
            self.assertFalse(d.verify(self.t, c)[0])
        with mock.patch.object(sandbox, "run_jobs", fake_run(jobs)):
            self.assertTrue(CodeDomain().verify(self.t, c)[1].startswith("dev 3/3"))

    @unittest.skipUnless(SANDBOX, "no sandbox backend")
    def test_real_sandbox_self_tests(self):
        d = CodeDomain(self_tests=True)
        good = reply(REFS["c01_rle"]) + "\n```tests\nassert run_length_encode('bb') == 'b2'\n```"
        bad = reply(REFS["c01_rle"]) + "\n```tests\nassert run_length_encode('bb') == 'b3'\n```"
        self.assertTrue(d.verify(self.t, d.extract(good, False))[0])
        self.assertFalse(d.verify(self.t, d.extract(bad, False))[0])


class VerifyGetsPublicDataOnly(unittest.TestCase):
    """verify() must only ever see PublicTask data: hidden tests cannot reach it or the jobs it sends."""

    def test_full_task_rejected(self):
        t = load_tasks(ROWS[:1])[0]
        for d in (CodeDomain(), CodeDomain(self_tests=True)):
            with self.assertRaises(TypeError):
                d.verify(t, Candidate("def run_length_encode(s):\n    return s\n", ""))

    def test_strategies_pass_public_task(self):
        for self_mode in (False, True):
            d, seen = CodeDomain(self_tests=self_mode), []
            orig = CodeDomain.verify

            def spy(dom, task, cand):
                seen.append(task)
                return orig(dom, task, cand)
            for t in load_tasks(DEV[::12]):
                hidden = [json.dumps(h)[1:-1] for h in t.gold]
                ep = t.public_data["entry_point"]
                text = reply(f"def {ep}(*a):\n    return 0") + f"\n```tests\nassert {ep}(987654321) == 0\n```"
                jobs = []
                with mock.patch.object(sandbox, "run_jobs", fake_run(jobs)), mock.patch.object(CodeDomain, "verify", spy):
                    APCR(ScriptedModel(lambda m, temp, s: text), d).run(t.public())
                self.assertTrue(jobs)
                for batch in jobs:
                    for j in batch:
                        self.assertEqual(j["tests"][:len(t.public_data["dev_tests"])], t.public_data["dev_tests"])
                        for h in hidden:
                            self.assertNotIn(h, json.dumps(j))
            self.assertTrue(seen)
            for task in seen:
                self.assertIs(type(task), PublicTask)
                self.assertFalse(hasattr(task, "gold"))


def marker_run(dev_tests):
    """Fake sandbox: code containing ALL passes every test; DEV passes only public examples; anything else fails."""
    def run_jobs(jobs, per_test_s=sandbox.PER_TEST_S):
        return dict(backend="mock", protections=[], status="ok", wall_ms=0.0, stderr="",
                    results=[dict(loaded=True, error=None, errors=[None] * len(j["tests"]),
                                  passed=["ALL" in j["code"] or ("DEV" in j["code"] and t in dev_tests) for t in j["tests"]])
                             for j in jobs])
    return run_jobs


class VerifierMeasurement(unittest.TestCase):
    def setUp(self):
        self.tasks = load_tasks([ROWS[0], ROWS[3]])  # levels 1 and 2
        self.dev = {e for t in self.tasks for e in t.public_data["dev_tests"]}
        self.patches = [mock.patch.object(sandbox, "run_jobs", marker_run(self.dev)), mock.patch.object(sandbox, "describe", lambda: MOCK_DESC)]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def test_hand_made_rows(self):
        a, b = (t.id for t in self.tasks)
        cand = lambda code, v=None: dict(worker="w", answer=code, verified=v, verify_detail="", note={}, text="")
        rows = [dict(id=a, meta={}, candidates=[cand("ALL = 1\n", True), cand("DEV = 1\n"), cand("NONE = 1\n"), cand(None)]),
                dict(id=b, meta={}, candidates=[cand("DEV = 1\n", False), cand("ALL = 1\n")])]
        m = verifier_eval.measure(rows, self.tasks)
        o = m["overall"]
        self.assertEqual((o["candidates"], o["verified"], o["correct"], o["false_acceptances"], o["tasks_with_verified"]), (6, 3, 2, 1, 2))
        self.assertEqual((o["candidate_coverage"], o["task_coverage"], o["precision"], o["false_acceptance_rate"], o["recall"]),
                         (0.5, 1.0, 2 / 3, 0.25, 1.0))
        self.assertEqual(set(m["by_level"]), {"1", "2"})
        self.assertEqual((m["by_level"]["1"]["precision"], m["by_level"]["1"]["false_acceptance_rate"]), (0.5, 1 / 3))
        self.assertEqual((m["by_level"]["2"]["precision"], m["by_level"]["2"]["false_acceptance_rate"]), (1.0, 0.0))
        r = verifier_eval.measure(rows, self.tasks, reverify=True)["overall"]  # the stored False on b's DEV candidate is recomputed
        self.assertEqual((r["verified"], r["precision"], r["false_acceptance_rate"]), (4, 0.5, 0.5))
        self.assertIsNone(verifier_eval.measure([dict(id=a, candidates=[cand(None)])], self.tasks)["overall"]["precision"])

    def test_runner_raw_rows_and_cli(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.jsonl"
            p.write_text(json.dumps(ROWS[0]) + "\n" + json.dumps(ROWS[3]) + "\n", "utf-8")
            cfg = dict(name="v", model=dict(backend="ollama", name="unused"), domain="code", tasks=dict(source="code_jsonl", path=str(p)),
                       arms=[dict(label="sc", strategy="independent_sampling", n=3)])
            calls = []

            def fn(msgs, temp, seed):  # the first of each task's three samples is correct; the others pass only the public examples
                calls.append(seed)
                return reply(f"{'ALL' if len(calls) % 3 == 1 else 'DEV'} = 1\ndef f():\n    return 1")
            m = ScriptedModel(fn)
            runner.execute(cfg, model=m, out=str(Path(d) / "out"))
            raw = Path(d) / "out/sc/raw.jsonl"
            with mock.patch("sys.stdout"):
                out = verifier_eval.main([str(raw), "--tasks", str(p)])[str(raw)]
        o = out["overall"]
        self.assertEqual((o["candidates"], o["verified"], o["correct"], o["task_coverage"]), (6, 6, 2, 1.0))
        self.assertEqual((o["precision"], o["false_acceptance_rate"]), (2 / 6, 1.0))


class DevConfig(unittest.TestCase):
    def test_config(self):
        cfg = json.loads((ROOT / "configs/apcr/code-dev-qwen8b.json").read_text("utf-8"))
        self.assertEqual((cfg["domain"], cfg["domain_options"]), ("code", {"self_tests": False}))
        self.assertEqual(len(runner.load_tasks(cfg["tasks"])), len(DEV))
        arms = {a["label"]: a for a in cfg["arms"]}
        self.assertEqual([a["strategy"] for a in cfg["arms"]], ["direct", "sequential_refine", "independent_sampling", "escalate"])
        self.assertEqual((arms["refine"]["rounds"], arms["sc"]["n"]), (3, 8))
        d = runner.load_domain(cfg["domain"], cfg["domain_options"])
        for a in cfg["arms"]:
            if a["strategy"] in REGISTRY:  # escalate is a placeholder until the strategy exists
                build({**{k: v for k, v in a.items() if k != "label"}, "seed": 0}, ScriptedModel(lambda *x: ""), d)


if __name__ == "__main__":
    unittest.main()
