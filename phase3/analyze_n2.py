"""Deviation N-2 wrapper around the frozen phase3/analyze.py (which is NOT modified).

Defect in the frozen script: the Q5 isomorph diagnostic pairs Set O (ids 'O<vendor index>') with Set C
(ids 'C<vendor index>') by exact id, so the id sets never match and the script stops at an assertion before writing
any output. This wrapper replaces only `paired`, and only when the two id sets differ: it then pairs rows by vendor
index (the id without its one-letter set prefix), and refuses if that does not give identical sets. For every other call
(C2, C4, the descriptive and hardware comparisons) the id sets already match and the frozen function runs unchanged, in
the same order, with the same random generator, so all confirmatory numbers are exactly those the frozen script computes.
Usage: python phase3/analyze_n2.py --results DIR --frozen DIR --out DIR
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze  # noqa: E402  (the frozen script, imported as a module)

_frozen_paired = analyze.paired


def paired(ra, rb, rng, reps=analyze.BOOT):
    if {r["id"] for r in ra} == {r["id"] for r in rb}:
        return _frozen_paired(ra, rb, rng, reps)
    strip = lambda rows: [dict(r, id=r["id"][1:]) for r in rows]  # noqa: E731
    a, b = strip(ra), strip(rb)
    if {r["id"] for r in a} != {r["id"] for r in b}:
        raise AssertionError("different boards even after removing the set prefix")
    out = _frozen_paired(a, b, rng, reps)
    out["n2_note"] = "paired by vendor index (set prefix removed), deviation N-2"
    return out


analyze.paired = paired

if __name__ == "__main__":
    analyze.main()
