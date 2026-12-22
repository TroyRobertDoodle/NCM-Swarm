"""Code domain: Python function synthesis.

Task format (JSONL, one object per line): id, prompt (signature + docstring spec), entry_point, dev_tests (assert
statements: the public examples, shown in every prompt and visible to strategies through Task.public_data),
hidden_tests (gold: stored in Task.gold, read only by score), meta (difficulty, topic). Candidate code is only ever
executed by the sandbox (sandbox.py), never on the host: verify() runs the dev tests, score() the hidden tests. Every
result records the sandbox backend and protections (verify: in verify_detail; score: in task.meta["score_sandbox"],
which the runner writes into each raw row).

Task files: pilot_tasks.jsonl (33 tasks, difficulty 1-4, used by the code pilot config; unchanged) and dev_tasks.jsonl
(the same 33 tasks plus 27 more, all written for this project, 20 per level, difficulty 1-3 by the rubric below; the
pilot label is kept as meta.pilot_difficulty, mapped 1->1, 2->2, 3 and 4 -> 3). Labels were assigned by the task author
against the rubric; they are not calibrated against model accuracy.
  1 easy:   one pass or one standard idea, builtin containers only, at most two notable edge cases (empty input,
            single element).
  2 medium: two or three algorithmic steps or one classic technique (sort then sweep, BFS, a DP table, prefix sums with
            a hash map), three or four edge cases.
  3 hard:   a parser, state machine, graph search with cycle handling or DP with search, or a multi-rule specification
            with five or more interacting edge cases or error conditions.

Verification (ground-truth-free): a candidate is verified only if it passes every public example, run in the sandbox.
Option self_tests=True (domain_options) also asks the model for a ```tests block of extra asserts. A self-test counts
only if it has the form `assert <entry_point>(<literal args>) == <literal>` and its arguments differ from those of every
public example (so it cannot contradict one); it is re-rendered from the parsed values, so no model-written source runs
in the trusted harness. Self-tests are not checked against any reference: they add the model's own expectations.
"""
import ast
import json
import re

from ...domain import Candidate, Domain, PublicTask, Task
from . import sandbox

SYSTEM = "You are a careful Python programmer. Write correct, self-contained Python 3 using only the standard library."
FORMAT = ("Return the complete function (with any imports and helpers it needs) in one ```python code block at the end "
          "of your answer. Do not read input or print; do not include tests.")
SELF_FORMAT = ("Return the complete function (with any imports and helpers it needs) in one ```python code block. Do not "
               "read input or print. After the code block, add a ```tests block with up to {n} extra test lines for inputs "
               "the given tests do not cover, each exactly of the form: assert {ep}(<literal arguments>) == <literal "
               "expected value>")
STRUCT = ('After the code block, output one line of JSON: {"approach": "<one sentence>", "edge_cases": ["<edge case you '
          'handled>", "..."]}')
MAX_SELF_TESTS = 6
_BLOCK = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)```", re.S | re.I)
_TESTS = re.compile(r"```[ \t]*tests[ \t]*\n(.*?)```", re.S | re.I)


def _with_dev(task: PublicTask) -> str:
    dev = task.public_data.get("dev_tests") or []
    return task.prompt + ("\n\nYour function must pass these tests:\n" + "\n".join(dev) if dev else "")


def _brief(r: dict | None, n: int) -> tuple[int, str]:
    if r is None:
        return 0, "sandbox gave no result"
    k = sum(r["passed"])
    first = next((e for e in r["errors"] if e), r["error"])
    return k, f"{k}/{n}" + (f"; first failure: {first}" if first else "")


def _call_assert(src, ep):
    """`assert ep(<literals>) == <literal>` -> (args, kwargs, expected); anything else -> None. Parsed, never executed."""
    if not isinstance(src, str) or len(src) > 2000:
        return None
    try:
        body = ast.parse(src.strip()).body
        if len(body) != 1 or not isinstance(body[0], ast.Assert):
            return None
        t = body[0].test
        if not (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)):
            return None
        call = t.left
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == ep):
            return None
        if any(k.arg is None for k in call.keywords):
            return None
        return (tuple(ast.literal_eval(a) for a in call.args), {k.arg: ast.literal_eval(k.value) for k in call.keywords},
                ast.literal_eval(t.comparators[0]))
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        return None


def usable_self_tests(task: PublicTask, cand: Candidate) -> list[str]:
    """The candidate's usable self-tests, re-rendered from literal values (see the module docstring)."""
    ep = task.public_data["entry_point"]
    public = [p for p in (_call_assert(s, ep) for s in task.public_data.get("dev_tests") or []) if p]
    out, seen = [], []
    raw = cand.note.get("self_tests") if isinstance(cand.note, dict) else None
    for src in (raw if isinstance(raw, list) else [])[:MAX_SELF_TESTS]:
        p = _call_assert(src, ep)
        # same arguments as a public example: either a duplicate or a contradiction, so it adds nothing usable
        if p is None or any(p[0] == q[0] and p[1] == q[1] for q in public) or p in seen:
            continue
        seen.append(p)
        out.append(f"assert {ep}(*{p[0]!r}, **{p[1]!r}) == {p[2]!r}")
    return out


class CodeDomain(Domain):
    name = "code"

    def __init__(self, self_tests: bool = False):
        self.self_tests = self_tests

    def _format(self, task):
        return SELF_FORMAT.format(n=MAX_SELF_TESTS, ep=task.public_data["entry_point"]) if self.self_tests else FORMAT

    def solve_messages(self, task, structured):
        user = f"{_with_dev(task)}\n\n{self._format(task)}" + (f"\n{STRUCT}" if structured else "")
        return [dict(role="system", content=SYSTEM), dict(role="user", content=user)]

    def refine_messages(self, task, previous):
        prev = previous.answer if previous.answer else previous.text[-3000:]
        fb = f"\nResult of running the given tests on it: {previous.verify_detail}\n" if previous.verify_detail else ""
        user = (f"Task:\n{_with_dev(task)}\n\nA previous solution:\n---\n{prev}\n---\n{fb}Check it against the specification, "
                f"including edge cases. Fix any error; otherwise return it unchanged. {self._format(task)}")
        return [dict(role="system", content=SYSTEM), dict(role="user", content=user)]

    def exchange_messages(self, task, digest):
        user = (f"{_with_dev(task)}\n\nOther programmers proposed these candidate solutions. Any of them may be wrong, and a single "
                f"dissenting solution may be the correct one:\n{digest}\n\nWrite your own solution, using the candidates only to "
                f"look for possible mistakes and missed edge cases. {self._format(task)}\n{STRUCT}")
        return [dict(role="system", content=SYSTEM), dict(role="user", content=user)]

    def extract(self, text, structured):
        blocks = _BLOCK.findall(text)
        code = blocks[-1].strip() + "\n" if blocks and blocks[-1].strip() else None
        note = {}
        if structured:
            for line in reversed(text.strip().splitlines()):
                line = line.strip().strip("`")
                if line.startswith("{") and line.endswith("}"):
                    try:
                        note = json.loads(line)
                    except json.JSONDecodeError:
                        pass
                    break
        note = note if isinstance(note, dict) else {}
        if self.self_tests:  # always set, so a "self_tests" key in the JSON line cannot stand in for the tests block
            tb = _TESTS.findall(text)
            note["self_tests"] = [l.strip() for l in tb[-1].splitlines() if l.strip().startswith("assert")] if tb else []
        return Candidate(code, text, note)

    def key(self, answer):
        # syntactic identity only (ignores formatting and comments); ast.parse does not execute anything
        try:
            return ast.dump(ast.parse(answer))
        except (SyntaxError, ValueError, TypeError):
            return answer

    def verify(self, task, cand):
        if not isinstance(task, PublicTask):  # a full Task carries the hidden tests in gold
            raise TypeError("verify() takes a PublicTask (Task.public()), never a Task")
        dev = task.public_data.get("dev_tests") or []
        if not dev:
            return None, "no dev tests"
        if cand.answer is None:
            return False, "no code block"
        extra = usable_self_tests(task, cand) if self.self_tests else []
        tests = list(dev) + extra
        r = sandbox.run_jobs([dict(code=cand.answer, entry_point=task.public_data["entry_point"], tests=tests)])
        k, detail = _brief(r["results"][0] if r["results"] else None, len(tests))
        tag = f"dev+self {detail} ({len(extra)} self)" if self.self_tests else f"dev {detail}"
        return k == len(tests), f"{tag} [{r['backend']} {r['status']}]"

    def score(self, task: Task, answer):
        hidden = task.gold or []
        task.meta["score_sandbox"] = dict(sandbox.describe())  # backend record only, never results (meta stays public)
        if answer is None or not hidden:
            return False
        r = sandbox.run_jobs([dict(code=answer, entry_point=task.public_data["entry_point"], tests=hidden)])
        res = r["results"][0] if r["results"] else None
        return res is not None and len(res["passed"]) == len(hidden) and all(res["passed"])


def _task(id_, prompt, entry_point, dev, hidden, meta) -> Task:
    meta = dict(meta)
    meta.setdefault("level", meta.get("difficulty", "-"))  # the runner's by_level summary keys on "level"
    return Task(id_, prompt, list(hidden), meta, dict(entry_point=entry_point, dev_tests=list(dev)))


def load_tasks(rows: list[dict]) -> list[Task]:
    return [_task(r["id"], r["prompt"], r["entry_point"], r["dev_tests"], r["hidden_tests"], r.get("meta", {})) for r in rows]


def load_evalplus(rows: list[dict]) -> list[Task]:
    """EvalPlus HumanEval+ / MBPP+ JSONL rows -> Tasks. canonical_solution / code are dropped (never stored).
    HumanEval+: no dev tests (examples are in the docstring); hidden = the `test` program + check(entry_point).
    MBPP+: dev = the base `test_list` asserts (shown in MBPP prompts); hidden = the `test` program (base + plus inputs)."""
    out = []
    for r in rows:
        ep = r["entry_point"]
        if "test_list" in r:  # MBPP+
            dev = list(r["test_list"])
            hidden = [r["test"] if "def check(" not in r["test"] else f"{r['test']}\ncheck({ep})"]
            meta = dict(source="mbpp+")
        else:
            dev, hidden, meta = [], [f"{r['test']}\ncheck({ep})"], dict(source="humaneval+")
        out.append(_task(r["task_id"], r["prompt"], ep, dev, hidden, meta))
    return out
