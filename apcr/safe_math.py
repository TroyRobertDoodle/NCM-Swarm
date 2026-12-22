"""Safe exact evaluation of arithmetic expressions written by a model, and numeric answer parsing.

No eval/exec and no sympy.parse_expr (which calls eval): expressions are parsed with `ast` and only a fixed set
of node types and functions is allowed. Arithmetic is exact (Fraction). Size limits stop resource exhaustion.
"""
import ast
import math
import re
from fractions import Fraction

MAX_NODES = 200
MAX_POW = 256  # with MAX_INT_BITS this bounds every intermediate value
MAX_INT_BITS = 4096
FUNCS = {
    "comb": lambda n, k: Fraction(math.comb(_int(n), _int(k))),
    "perm": lambda n, k: Fraction(math.perm(_int(n), _int(k))),
    "factorial": lambda n: Fraction(math.factorial(_int(n, 300))),
    "gcd": lambda a, b: Fraction(math.gcd(_int(a), _int(b))),
    "lcm": lambda a, b: Fraction(math.lcm(_int(a), _int(b))),
    "pow": lambda a, b, m=None: _pow(a, b, m),
    "floor": lambda a: Fraction(math.floor(a)),
    "ceil": lambda a: Fraction(math.ceil(a)),
    "abs": lambda a: abs(a),
    "min": lambda *a: min(a),
    "max": lambda *a: max(a),
}


class UnsafeExpression(ValueError):
    pass


def _int(x, limit: int = 10 ** 6) -> int:
    if x.denominator != 1 or abs(x) > limit:
        raise UnsafeExpression(f"integer argument expected (|x| <= {limit}), got {x}")
    return int(x)


def _pow(a: Fraction, b: Fraction, m: Fraction | None) -> Fraction:
    if m is None:
        if b.denominator != 1 or abs(b) > MAX_POW:
            raise UnsafeExpression(f"exponent must be an integer with |e| <= {MAX_POW}")
        return _check(a ** int(b))
    # three-argument modular power: integers only; cost is logarithmic in the exponent
    return Fraction(pow(_int(a, 10 ** 12), _int(b, 10 ** 12), _int(m, 10 ** 12)))


def _check(v: Fraction) -> Fraction:
    if v.numerator.bit_length() > MAX_INT_BITS or v.denominator.bit_length() > MAX_INT_BITS:
        raise UnsafeExpression("value too large")
    return v


def evaluate(expr: str, env: dict | None = None) -> Fraction:
    """`env` maps names (earlier derivation steps) to exact values; any other name is refused."""
    env = env or {}
    expr = expr.strip().replace("^", "**").replace("×", "*").replace("÷", "/")  # commas are argument separators, never stripped
    if len(expr) > 1000:
        raise UnsafeExpression("expression too long")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise UnsafeExpression(f"syntax: {e.msg}") from None
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise UnsafeExpression("expression too complex")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return _check(Fraction(str(n.value)) if isinstance(n.value, float) else Fraction(n.value))
        if isinstance(n, ast.Name) and n.id in env:
            return env[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add): return _check(a + b)
            if isinstance(n.op, ast.Sub): return _check(a - b)
            if isinstance(n.op, ast.Mult): return _check(a * b)
            if isinstance(n.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                if b == 0: raise UnsafeExpression("division by zero")
                if isinstance(n.op, ast.Div): return _check(a / b)
                if isinstance(n.op, ast.FloorDiv): return Fraction(a // b)
                return _check(a % b)
            if isinstance(n.op, ast.Pow):
                if b.denominator != 1 or abs(b) > MAX_POW: raise UnsafeExpression(f"exponent must be an integer with |e| <= {MAX_POW}")
                if a == 0 and b < 0: raise UnsafeExpression("division by zero")
                return _check(a ** int(b))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUNCS and not n.keywords and len(n.args) <= 8:
            args = [ev(a) for a in n.args]
            try:
                return _check(FUNCS[n.func.id](*args))
            except (TypeError, ValueError, ZeroDivisionError, OverflowError) as e:  # wrong arity, comb(-1, 2), pow(2, 3, 0) ...
                raise UnsafeExpression(f"{n.func.id}: {e}") from None
        raise UnsafeExpression(f"disallowed syntax: {type(n).__name__}")

    return ev(tree)


_FRAC = re.compile(r"^\\[dt]?frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}$")


def parse_number(s) -> Fraction | None:
    """Parse a final answer like '42', '-3.5', '7/2', '\\frac{7}{2}', '$1,200', '12%' (percent kept as the number 12)."""
    if s is None:
        return None
    t = str(s).strip().strip(".").replace(",", "").replace("$", "").replace(" ", "")
    t = re.sub(r"\\boxed\{(.*)\}$", r"\1", t)
    t = t.replace("\\%", "").rstrip("%").replace("\\left", "").replace("\\right", "").strip("()")
    m = _FRAC.match(t)
    if m:
        t = f"{m.group(1)}/{m.group(2)}"
    if re.fullmatch(r"-?\d+(\.\d+)?(/-?\d+(\.\d+)?)?", t):
        try:
            if "/" in t:
                a, b = t.split("/")
                return Fraction(a) / Fraction(b) if Fraction(b) != 0 else None
            return Fraction(t)
        except (ValueError, ZeroDivisionError):
            return None
    return None


def fmt(x: Fraction | None) -> str | None:
    if x is None:
        return None
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"
