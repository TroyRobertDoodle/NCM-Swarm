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
STRUCT_V2 = ('After the final answer line, output one line of JSON: {"answer": "<same answer>", "steps": ["<name> = <expression>", '
             '"..."], "result": "<name of the step whose value is the answer>"}. Each step defines one new name. An expression may '
             'use numbers, names defined in earlier steps, + - * / ** % ( ) and comb(), perm(), factorial(), gcd(), lcm(), pow(), '
             'floor(), ceil(), abs(), min(), max(). Start from the numbers given in the problem; the steps must compute the answer exactly. '
             'Do not type a number that is not in the problem: compute it in an earlier step and use its name.')
_FINAL = re.compile(r"final answer[ \t]*[:=][ \t]*\**[ \t]*(.+)", re.I)  # same line only: a heading 'Final Answer:' must not swallow the next line
_BOXED = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")


class MathDomain(Domain):
    """verifier: 'literal' (v1, pilots 1-2: one check expression with >= 2 numbers printed in the problem) or
    'provenance' (v2: a step-by-step derivation, each step re-computed exactly; see verify_provenance)."""
    name = "math"

    def __init__(self, verifier: str = "literal", basic=(0, 1, 2), max_asserted: int = 0, require_dependence: bool = True):
        if verifier not in ("literal", "provenance"):
            raise ValueError(f"unknown verifier {verifier}")
        self.verifier, self.basic, self.max_asserted = verifier, tuple(basic), max_asserted
        self.require_dependence = require_dependence

    def _struct(self):
        return STRUCT_V2 if self.verifier == "provenance" else STRUCT

    def solve_messages(self, task, structured):
        user = f"{task.prompt}\n\n{FORMAT}" + (f"\n{self._struct()}" if structured else "")
        return [dict(role="system", content=SYSTEM), dict(role="user", content=user)]

    def refine_messages(self, task, previous, structured=False):
        user = (f"Problem: {task.prompt}\n\nA previous solution:\n---\n{previous.text[-3000:]}\n---\n"
                f"Check every step for errors. If you find one, correct it; otherwise confirm the answer. {FORMAT}"
                + (f"\n{self._struct()}" if structured else ""))
        return [dict(role="system", content=SYSTEM), dict(role="user", content=user)]

    def exchange_messages(self, task, digest):
        user = (f"{task.prompt}\n\nOther solvers proposed these candidate answers. Any of them may be wrong, and a single "
                f"dissenting answer may be the correct one:\n{digest}\n\nSolve the problem yourself, step by step, using the "
                f"candidates only to look for possible mistakes. {FORMAT}\n{self._struct()}")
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
            if not (isinstance(note, dict) and "answer" in note):  # JSON spread over several lines (fenced or not)
                note = _last_json(text) or note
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

    def program_answer(self, cand):
        return derivation_value(cand.note)

    def key(self, answer):
        return fmt(answer) if isinstance(answer, Fraction) else answer

    def verify(self, task, cand):
        if self.verifier == "provenance":
            ok, detail, _ = verify_provenance(task.prompt, cand.note, cand.answer, self.basic, self.max_asserted,
                                             self.require_dependence)
            return ok, detail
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


_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                                     "fifteen sixteen seventeen eighteen nineteen twenty".split())}
_WORDS.update(thirty=30, forty=40, fifty=50, sixty=60, seventy=70, eighty=80, ninety=90, hundred=100, thousand=1000,
              dozen=12, half=2, twice=2, double=2, triple=3, thrice=3, quarter=4, third=3, fourth=4, fifth=5)
_PNUM = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?![\d])|(?<![\w.])\d+(?:\.\d+)?")
_STEP = re.compile(r"^\s*([A-Za-z_]\w*)\s*=\s*(.+?)\s*$")


def _last_json(text: str):
    """The last JSON object in the text that has an "answer" key, possibly spanning lines; None if there is none."""
    dec = json.JSONDecoder()
    starts = [i for i, ch in enumerate(text) if ch == "{"][-30:]
    for i in reversed(starts):
        try:
            obj, _ = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "answer" in obj:
            return obj
    return None


def problem_numbers(prompt: str) -> set:
    """Exact values printed in the problem: digit strings (with thousands separators), and common number words."""
    vals = {Fraction(m.replace(",", "")) for m in _PNUM.findall(prompt)}
    vals |= {Fraction(v) for w, v in _WORDS.items() if re.search(rf"\b{w}\b", prompt, re.I)}
    return vals


VERIFIER_VERSION = "v2.1"  # v2 (dev run math-dev-3) + functional-dependence check + evaluator errors no longer raise


def _parse_derivation(note):
    """[(name, expr, tree)] from note['steps'] and the result name, or (None, reason)."""
    import ast
    steps = note.get("steps") if isinstance(note, dict) else None
    if not isinstance(steps, list) or not steps or len(steps) > 40 or not all(isinstance(s, str) for s in steps):
        return None, "no derivation steps"
    out = []
    for i, s in enumerate(steps):
        m = _STEP.match(s.replace("^", "**").replace("×", "*").replace("÷", "/"))
        if not m:
            return None, f"step {i + 1} is not 'name = expression'"
        try:
            out.append((m.group(1), m.group(2), ast.parse(m.group(2), mode="eval")))
        except SyntaxError as e:
            return None, f"step {i + 1} not evaluable: syntax: {e.msg}"
    res = note.get("result")
    return (out, res if isinstance(res, str) and res in {n for n, _, _ in out} else out[-1][0]), ""


def derivation_value(note):
    """Exact value of the derivation's result step (program-aided answering), or None if it does not evaluate."""
    parsed, _ = _parse_derivation(note)
    if parsed is None:
        return None
    steps, res = parsed
    env = {}
    try:
        for name, expr, _ in steps:
            env[name] = evaluate(expr, env)
    except UnsafeExpression:
        return None
    return env[res]


def _rerun(steps, res, subst):
    """Re-evaluate the derivation with literal nodes rewritten by subst(value, step_index) -> ast node or None."""
    import ast

    class T(ast.NodeTransformer):
        def __init__(self, i):
            self.i = i

        def visit_Constant(self, n):
            if type(n.value) in (int, float):
                r = subst(Fraction(str(n.value)), self.i)
                if r is not None:
                    return r
            return n
    env = {}
    for i, (name, _, tree) in enumerate(steps):
        t = T(i).visit(ast.parse(ast.unparse(tree), mode="eval"))
        env[name] = evaluate(ast.unparse(ast.fix_missing_locations(t)), env)
    return env[res]


def _num_node(v: Fraction):
    import ast
    if v.denominator == 1:
        return ast.Constant(int(v))
    return ast.BinOp(ast.Constant(v.numerator), ast.Div(), ast.Constant(v.denominator))


def verify_provenance(prompt: str, note, answer, basic=(0, 1, 2), max_asserted: int = 0, require_dependence: bool = True,
                      min_used_fraction: float = 0.0):
    """Provenance-aware check (v2.1). The candidate's structured note holds a derivation: steps 'name = expression',
    each over numbers and earlier names, and the name of the result step. Verified iff
      1. every step parses and is re-computed exactly (the model's own arithmetic is never trusted),
      2. the result step's exact value equals the extracted answer,
      3. the derivation contains at least one operation, and the result FUNCTIONALLY depends on at least one number
         printed in the problem: shifting that number (every occurrence, and every typed copy of a value derived from it)
         changes the re-computed result. '(5 - 3) * 0 + 2' or 'x - x + 28' do not depend on the problem.
      4. at most `max_asserted` numeric literals are neither printed in the problem, nor equal to an earlier
         problem-derived step ('derived'), nor in `basic` ("asserted" constants),
      5. if the problem asks for a probability, 0 <= answer <= 1,
      6. (optional, off by default) the result depends on at least `min_used_fraction` of the distinct numbers printed
         in the problem (a guard against irrelevant arithmetic; it also rejects problems with distractor numbers).
    Known blind spot (by construction): a consistent derivation of the WRONG quantity from the right numbers (a wrong
    setup, a misread condition, an incorrect assumption) verifies. Uses only the prompt and the candidate, never gold.
    Returns (ok, detail, stats)."""
    import ast
    stats = dict(version=VERIFIER_VERSION, steps=0, problem=0, derived=0, basic=0, asserted=0,
                 problem_values=0, problem_values_used=None)
    if answer is None:
        return False, "no answer", stats
    parsed, why = _parse_derivation(note)
    if parsed is None:
        return False, why, stats
    steps, res = parsed
    pnums, basic = problem_numbers(prompt), {Fraction(b) for b in basic}
    env, ops, derived, derived_at = {}, 0, {}, []  # derived: value -> earliest problem-derived step name
    deps = {}
    for i, (name, expr, tree) in enumerate(steps):
        try:
            env[name] = evaluate(expr, env)
        except UnsafeExpression as e:
            return False, f"step {i + 1} not evaluable: {str(e)[:80]}", stats
        derived_at.append(dict(derived))
        d = False
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and type(n.value) in (int, float):
                v = Fraction(str(n.value))
                kind = "problem" if v in pnums else "derived" if v in derived else "basic" if v in basic else "asserted"
                stats[kind] += 1
                d |= kind in ("problem", "derived")
            elif isinstance(n, ast.Name) and n.id in deps:
                d |= deps[n.id]
            elif isinstance(n, (ast.BinOp, ast.Call)):
                ops += 1
        deps[name] = d
        if d:
            derived.setdefault(env[name], name)
    stats["steps"] = len(steps)
    if env[res] != answer:
        return False, f"derivation gives {fmt(env[res])}, answer is {fmt(answer)}", stats
    if not deps[res] or ops == 0:
        return False, "derivation does not use the problem's numbers", stats
    if require_dependence:
        used_vals = sorted({Fraction(str(n.value)) for _, _, t in steps for n in ast.walk(t)
                            if isinstance(n, ast.Constant) and type(n.value) in (int, float) and Fraction(str(n.value)) in pnums})
        stats["problem_values"], used, inconclusive = len(used_vals), 0, False
        for k, target in enumerate(used_vals):
            for shift in (k + 1, Fraction(1, k + 3)):  # an integer shift keeps comb/gcd/pow arguments integral

                def subst(v, i, target=target, shift=shift):
                    if v == target:
                        return _num_node(v + shift)
                    if v not in pnums and v in derived_at[i]:  # a typed copy of a derived value: use the step's name
                        return ast.Name(derived_at[i][v], ast.Load())
                    return None
                try:
                    if _rerun(steps, res, subst) != env[res]:
                        used += 1
                        break
                except UnsafeExpression:
                    inconclusive = True
                    break
        stats["problem_values_used"], stats["dependence_inconclusive"] = used, inconclusive
        if used == 0 and not inconclusive:
            return False, "result does not change when the problem's numbers change", stats
        if pnums and used / len(pnums) < min_used_fraction:
            return False, f"result uses {used} of {len(pnums)} problem numbers", stats
    if stats["asserted"] > max_asserted:
        return False, f"{stats['asserted']} asserted constant(s) (limit {max_asserted})", stats
    if "probability" in prompt.lower() and not (0 <= answer <= 1):
        return False, "probability outside [0, 1]", stats
    return True, f"derivation={fmt(env[res])} steps={stats['steps']} asserted={stats['asserted']} used={stats['problem_values_used']}", stats


def load_tasks(rows: list[dict]) -> list[Task]:
    return [Task(r["id"], r["question"], r["answer"], {k: v for k, v in r.items() if k not in ("id", "question", "answer")}) for r in rows]
