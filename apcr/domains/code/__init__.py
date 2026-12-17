"""Code domain: Python function synthesis.

Task format (JSONL, one object per line): id, prompt (signature + docstring spec), entry_point, dev_tests (assert
statements, visible to strategies through Task.public_data), hidden_tests (gold: stored in Task.gold, read only by
score), meta (difficulty 1-4, topic). Candidate code is only ever executed by the sandbox (sandbox.py), never on the
host: verify() runs the dev tests, score() the hidden tests. Every result records the sandbox backend and protections
(verify: in verify_detail; score: in task.meta["score_sandbox"], which the runner writes into each raw row).
"""
import ast
import json
import re

from ...domain import Candidate, Domain, PublicTask, Task
from . import sandbox

SYSTEM = "You are a careful Python programmer. Write correct, self-contained Python 3 using only the standard library."
FORMAT = ("Return the complete function (with any imports and helpers it needs) in one ```python code block at the end "
          "of your answer. Do not read input or print; do not include tests.")
STRUCT = ('After the code block, output one line of JSON: {"approach": "<one sentence>", "edge_cases": ["<edge case you '
          'handled>", "..."]}')
_BLOCK = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)```", re.S | re.I)


def _with_dev(task: PublicTask) -> str:
    dev = task.public_data.get("dev_tests") or []
    return task.prompt + ("\n\nYour function must pass these tests:\n" + "\n".join(dev) if dev else "")


def _brief(r: dict | None, n: int) -> tuple[int, str]:
    if r is None:
        return 0, "sandbox gave no result"
    k = sum(r["passed"])
    first = next((e for e in r["errors"] if e), r["error"])
    return k, f"{k}/{n}" + (f"; first failure: {first}" if first else "")


class CodeDomain(Domain):
    name = "code"

    def solve_messages(self, task, structured):
        user = f"{_with_dev(task)}\n\n{FORMAT}" + (f"\n{STRUCT}" if structured else "")
        return [dict(role="system", content=SYSTEM), dict(role="user", content=user)]

    def refine_messages(self, task, previous):
        prev = previous.answer if previous.answer else previous.text[-3000:]
        fb = f"\nResult of running the given tests on it: {previous.verify_detail}\n" if previous.verify_detail else ""
        user = (f"Task:\n{_with_dev(task)}\n\nA previous solution:\n---\n{prev}\n---\n{fb}Check it against the specification, "
                f"including edge cases. Fix any error; otherwise return it unchanged. {FORMAT}")
        return [dict(role="system", content=SYSTEM), dict(role="user", content=user)]

    def exchange_messages(self, task, digest):
        user = (f"{_with_dev(task)}\n\nOther programmers proposed these candidate solutions. Any of them may be wrong, and a single "
                f"dissenting solution may be the correct one:\n{digest}\n\nWrite your own solution, using the candidates only to "
                f"look for possible mistakes and missed edge cases. {FORMAT}\n{STRUCT}")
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
        return Candidate(code, text, note if isinstance(note, dict) else {})

    def key(self, answer):
        # syntactic identity only (ignores formatting and comments); ast.parse does not execute anything
        try:
            return ast.dump(ast.parse(answer))
        except (SyntaxError, ValueError, TypeError):
            return answer

    def verify(self, task, cand):
        dev = task.public_data.get("dev_tests") or []
        if not dev:
            return None, "no dev tests"
        if cand.answer is None:
            return False, "no code block"
        r = sandbox.run_jobs([dict(code=cand.answer, entry_point=task.public_data["entry_point"], tests=dev)])
        k, detail = _brief(r["results"][0] if r["results"] else None, len(dev))
        return k == len(dev), f"dev {detail} [{r['backend']} {r['status']}]"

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
