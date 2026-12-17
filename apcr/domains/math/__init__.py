"""Mathematics domain: prompts, strict answer extraction, exact equivalence, and a ground-truth-free check.

Verification (no gold involved): a structured answer carries a `check` expression that should compute the answer
from the problem's numbers. It is evaluated exactly by apcr.safe_math (no eval). A candidate is verified only if the
expression is non-trivial (an operator and at least two numbers that occur in the problem) and equals the answer.
This catches arithmetic slips and answer/derivation mismatches; it cannot catch a wrong setup that is computed
consistently. Its value is an empirical question for the ablations.
"""
import json
import re
from fractions import Fraction

from ...domain import Candidate, Domain, PublicTask, Task
from ...safe_math import UnsafeExpression, evaluate, fmt, parse_number

SYSTEM = "You are a careful mathematician. Solve the problem exactly."
FORMAT = "Finish with a line of the form 'Final answer: <answer>' where <answer> is an integer or a reduced fraction a/b, with no units."
STRUCT = ('After the final answer line, output one line of JSON: {"answer": "<same answer>", "check": "<one arithmetic expression using only '
          'numbers from the problem, + - * / ** ( ) and comb(), perm(), factorial(), gcd(), lcm(), that evaluates to the answer>", '
          '"facts": ["<key intermediate result>", "..."]}')
_FINAL = re.compile(r"final answer[ \t]*[:=][ \t]*\**[ \t]*(.+)", re.I)  # same line only: a heading 'Final Answer:' must not swallow the next line
_BOXED = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")


class MathDomain(Domain):
    name = "math"

    def solve_messages(self, task, structured):
        user = f"{task.prompt}\n\n{FORMAT}" + (f"\n{STRUCT}" if structured else "")
        return [dict(role="system", content=SYSTEM), dict(role="user", content=user)]

    def refine_messages(self, task, previous):
        user = (f"Problem: {task.prompt}\n\nA previous solution:\n---\n{previous.text[-3000:]}\n---\n"
                f"Check every step for errors. If you find one, correct it; otherwise confirm the answer. {FORMAT}")
        return [dict(role="system", content=SYSTEM), dict(role="user", content=user)]

    def exchange_messages(self, task, digest):
        user = (f"{task.prompt}\n\nOther solvers proposed these candidate answers. Any of them may be wrong, and a single "
                f"dissenting answer may be the correct one:\n{digest}\n\nSolve the problem yourself, step by step, using the "
                f"candidates only to look for possible mistakes. {FORMAT}\n{STRUCT}")
        return [dict(role="system", content=SYSTEM), dict(role="user", content=user)]

    def extract(self, text, structured):
        note, ans = {}, None
        if structured:
            for line in reversed(text.strip().splitlines()):
                line = line.strip().strip("`")
                if line.startswith("{") and line.endswith("}"):
                    try:
                        note = json.loads(line)
                    except json.JSONDecodeError:
                        note = {}
                    break
            if isinstance(note, dict) and "answer" in note:
                ans = parse_number(note.get("answer"))
        if ans is None:
            m = list(_FINAL.finditer(text))
            if m:
                tail = m[-1].group(1).strip().split("\n")[0]
                b = _BOXED.search(tail)
                clean = re.sub(r"\\text\{[^}]*\}", "", tail.replace("**", "")).strip()
                ans = parse_number(b.group(1)) if b else None
                if ans is None:  # e.g. 'Final answer: $ \frac{123}{31} $' (math delimiters with spaces)
                    ans = parse_number(clean)
                if ans is None and clean.split():
                    ans = parse_number(clean.split()[0])
                if ans is None:  # e.g. 'Final answer: x = 7/2'
                    nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", tail)
                    ans = parse_number(nums[-1]) if len(nums) >= 1 and len(set(nums)) == 1 else None
        if ans is None:
            b = _BOXED.findall(text)
            ans = parse_number(b[-1]) if b else None
        return Candidate(ans, text, note if isinstance(note, dict) else {})

    def key(self, answer):
        return fmt(answer) if isinstance(answer, Fraction) else answer

    def verify(self, task, cand):
        expr = cand.note.get("check") if isinstance(cand.note, dict) else None
        if not expr or not isinstance(expr, str):
            return False, "no check expression"
        problem_nums = set(_NUM.findall(task.prompt))
        used = [n for n in _NUM.findall(expr) if n in problem_nums]
        if len(set(used)) < 2 or not re.search(r"[-+*/%]|comb|perm|factorial|gcd|lcm|pow|floor|ceil", expr):
            return False, "trivial check (needs an operator and two numbers from the problem)"
        try:
            v = evaluate(expr)
        except UnsafeExpression as e:
            return False, f"check not evaluable: {e}"
        return (v == cand.answer), f"check={fmt(v)}"

    def score(self, task: Task, answer):
        gold = parse_number(task.gold)
        return answer is not None and gold is not None and Fraction(answer) == gold


def load_tasks(rows: list[dict]) -> list[Task]:
    return [Task(r["id"], r["question"], r["answer"], {k: v for k, v in r.items() if k not in ("id", "question", "answer")}) for r in rows]
