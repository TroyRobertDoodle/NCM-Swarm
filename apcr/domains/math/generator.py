"""Fresh, seeded math problems with exact answers computed two independent ways where feasible (formula and brute
force). Newly generated text cannot be in any model's training data; the problem *types* certainly are, so this
reduces, but does not remove, contamination (the model may know the method, which is fine; it cannot know the answer).

Families (difficulty 1-4 scales the number of steps or the size of the search):
  shop    multi-step purchase arithmetic with discounts and sharing
  rate    combined work rates (fractions)
  modpow  modular exponentiation
  count   constrained counting (committees), brute-force checked
  linear  integer linear systems (2 or 3 unknowns)
  prob    dice-sum probabilities as reduced fractions, brute-force checked
"""
import itertools
import math
import random
from fractions import Fraction

NAMES = ["Ava", "Ben", "Chen", "Dara", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun", "Kai", "Lea", "Mo", "Noor", "Oli", "Pia"]
ITEMS = [("notebook", 3, 9), ("pen", 1, 4), ("backpack", 18, 45), ("lamp", 12, 30), ("mug", 4, 11), ("towel", 5, 14),
         ("puzzle", 7, 19), ("plant", 6, 22), ("cable", 2, 8), ("candle", 3, 10)]


def shop(rng, d):
    k = 1 + d
    picks = rng.sample(ITEMS, k)
    lines, total = [], 0
    for name, lo, hi in picks:
        q, p = rng.randint(2, 4 + d), rng.randint(lo, hi)
        lines.append(f"{q} {name}s at ${p} each")
        total += q * p
    who = rng.choice(NAMES)
    text = f"{who} buys " + ", ".join(lines[:-1]) + f" and {lines[-1]}."
    value = Fraction(total)
    if d >= 2:
        pct = rng.choice([10, 15, 20, 25])
        text += f" The store gives a {pct}% discount on the whole bill."
        value = value * (100 - pct) / 100
    if d >= 3:
        fee = rng.randint(3, 9)
        text += f" A delivery fee of ${fee} is added after the discount."
        value += fee
    if d >= 4:
        friends = rng.choice([2, 3, 4, 5])
        text += f" The final amount is split equally among {friends} people."
        value /= friends
    text += " How many dollars is " + ("each person's share?" if d >= 4 else "the final amount?")
    return text, value


def rate(rng, d):
    n = 2 if d <= 2 else 3
    hours = rng.sample([2, 3, 4, 5, 6, 8, 9, 10, 12, 15], n)
    names = rng.sample(NAMES, n)
    parts = [f"{a} can paint the fence alone in {h} hours" for a, h in zip(names, hours)]
    text = "; ".join(parts) + "."
    r = sum(Fraction(1, h) for h in hours)
    if d in (2, 4):
        head = rng.randint(1, min(hours) - 1) if min(hours) > 1 else 1
        text += f" {names[0]} works alone for the first {head} hour{'s' if head > 1 else ''}, then everyone works together."
        remaining = 1 - Fraction(head, hours[0])
        value = head + remaining / r
    else:
        text += " Working together, they start at the same time."
        value = 1 / r
    text += " How many hours does painting the whole fence take in total? Give an exact fraction if needed."
    return text, Fraction(value)


def modpow(rng, d):
    a, b, m = rng.randint(2, 9 + 10 * d), rng.randint(10 * d, 60 * d), rng.choice([7, 9, 11, 13, 17, 19, 23, 97, 101, 1000][: 4 + 2 * d])
    if d >= 3:
        c, e = rng.randint(2, 30), rng.randint(5, 40 * d)
        text = f"What is the remainder when {a}^{b} + {c}^{e} is divided by {m}?"
        v = (pow(a, b, m) + pow(c, e, m)) % m
        assert v == (a ** b + c ** e) % m
    else:
        text = f"What is the remainder when {a}^{b} is divided by {m}?"
        v = pow(a, b, m)
        assert v == a ** b % m
    return text, Fraction(v)


def count(rng, d):
    women, men = rng.randint(3, 4 + d), rng.randint(3, 4 + d)
    size = rng.randint(2, 2 + d)
    size = min(size, women + men - 1)
    people = [("W", i) for i in range(women)] + [("M", i) for i in range(men)]
    if d == 1:
        cond, ok = "", lambda s: True
    elif d == 2:
        cond, ok = " with at least one woman", lambda s: any(p[0] == "W" for p in s)
    elif d == 3:
        cond, ok = " with at least one woman and at least one man", lambda s: any(p[0] == "W" for p in s) and any(p[0] == "M" for p in s)
    else:
        cond = " with more women than men, where two particular men refuse to serve together"
        ok = lambda s: sum(p[0] == "W" for p in s) > sum(p[0] == "M" for p in s) and not (("M", 0) in s and ("M", 1) in s)
    brute = sum(1 for s in itertools.combinations(people, size) if ok(s))
    formula = {1: math.comb(women + men, size), 2: math.comb(women + men, size) - math.comb(men, size),
               3: math.comb(women + men, size) - math.comb(men, size) - math.comb(women, size)}.get(d, brute)
    assert brute == formula, (d, brute, formula)
    text = f"A club has {women} women and {men} men. In how many ways can a committee of {size} people be chosen{cond}?"
    return text, Fraction(brute)


def linear(rng, d):
    n = 2 if d <= 2 else 3
    while True:
        sol = [rng.randint(-9, 12) for _ in range(n)]
        A = [[rng.randint(-5, 6) for _ in range(n)] for _ in range(n)]
        det = A[0][0] * A[1][1] - A[0][1] * A[1][0] if n == 2 else (
            A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]))
        if det != 0 and all(any(r) for r in A):
            break
    v = "xyz"[:n]
    rhs = [sum(a * s for a, s in zip(row, sol)) for row in A]

    def term(c, x, first):
        if c == 0: return ""
        s = ("-" if c < 0 else ("" if first else "+")) + ("" if abs(c) == 1 else str(abs(c))) + x
        return s if first else " " + s[0] + " " + s[1:]

    eqs = []
    for row, r in zip(A, rhs):
        s, first = "", True
        for c, x in zip(row, v):
            t = term(c, x, first)
            if t: s, first = s + t, False
        eqs.append(f"{s} = {r}")
    if d == 1: target = (v[0], sol[0])
    elif d == 2: target = (f"{v[0]} * {v[1]}", sol[0] * sol[1])
    elif d == 3: target = (f"{v[0]} + {v[1]} + {v[2]}", sum(sol))
    else: target = (f"{v[0]} * {v[1]} - {v[2]}", sol[0] * sol[1] - sol[2])
    # independent check: brute force over the integer box
    hits = [s for s in itertools.product(range(-9, 13), repeat=n) if all(sum(a * x for a, x in zip(row, s)) == r for row, r in zip(A, rhs))]
    assert hits == [tuple(sol)]
    text = "Solve the system: " + "; ".join(eqs) + f". What is the value of {target[0]}?"
    return text, Fraction(target[1])


def prob(rng, d):
    k = 1 + d if d < 4 else 4
    sides = 6
    lo, hi = k, k * sides
    s = rng.randint(lo + 1, hi - 1)
    outcomes = list(itertools.product(range(1, sides + 1), repeat=k))
    if d == 4:
        s = rng.randint(12, 20)  # below 8 the condition 'no 1s' would make the sum bound vacuous
        text = f"Four fair six-sided dice are rolled. What is the probability that the sum is at least {s} and no die shows a 1? Answer as a reduced fraction."
        fav = sum(1 for o in outcomes if sum(o) >= s and 1 not in o)
    else:
        text = f"{['One', 'Two', 'Three', 'Four'][k - 1]} fair six-sided {'die is' if k == 1 else 'dice are'} rolled. What is the probability that the sum equals {s}? Answer as a reduced fraction."
        fav = sum(1 for o in outcomes if sum(o) == s)
        # independent check by convolution
        dist = {0: 1}
        for _ in range(k):
            nd = {}
            for t, c in dist.items():
                for f in range(1, sides + 1):
                    nd[t + f] = nd.get(t + f, 0) + c
            dist = nd
        assert dist.get(s, 0) == fav
    return text, Fraction(fav, len(outcomes))


FAMILIES = dict(shop=shop, rate=rate, modpow=modpow, count=count, linear=linear, prob=prob)


def generate(per_cell: int, seed: int, families=None, levels=(1, 2, 3, 4)):
    """per_cell problems for every (family, level); deterministic in `seed`. Returns dicts with id, question, answer
    (as 'a' or 'a/b'), family, level."""
    out = []
    for fam in families or FAMILIES:
        for d in levels:
            rng = random.Random(f"{seed}-{fam}-{d}")
            seen = set()
            while len([o for o in out if o["family"] == fam and o["level"] == d]) < per_cell:
                q, a = FAMILIES[fam](rng, d)
                if q in seen:
                    continue
                seen.add(q)
                idx = len(seen) - 1
                out.append(dict(id=f"{fam}-{d}-{idx:03d}", question=q, answer=str(a.numerator) if a.denominator == 1 else f"{a.numerator}/{a.denominator}",
                                family=fam, level=d))
    return out
