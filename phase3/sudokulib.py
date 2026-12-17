"""Independent Sudoku utilities for Phase 3: complete solver, generator, symmetry fingerprints.
Written without reference to lab/policy.py so it can serve as an independent reference solver.
Boards are 81-char strings, '0' = blank.
"""
import random
from collections import Counter

ROW = [i // 9 for i in range(81)]
COL = [i % 9 for i in range(81)]
BOX = [(i // 27) * 3 + (i % 9) // 3 for i in range(81)]
PEERS = [[j for j in range(81) if j != i and (ROW[j] == ROW[i] or COL[j] == COL[i] or BOX[j] == BOX[i])] for i in range(81)]


def solve(board, limit=2):
    """Complete MRV backtracking. Returns (solutions, nodes, max_depth). nodes = branching decisions tried."""
    a = [int(c) for c in board]
    rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9
    for i, v in enumerate(a):
        if v:
            m = 1 << v
            if (rows[ROW[i]] | cols[COL[i]] | boxes[BOX[i]]) & m:
                return [], 0, 0
            rows[ROW[i]] |= m; cols[COL[i]] |= m; boxes[BOX[i]] |= m
    sols, st = [], dict(nodes=0, depth=0)

    def rec(depth):
        best, bm, bk = -1, 0, 10
        for i in range(81):
            if a[i]:
                continue
            m = 0x3FE & ~(rows[ROW[i]] | cols[COL[i]] | boxes[BOX[i]])
            k = m.bit_count()
            if k == 0:
                return
            if k < bk:
                best, bm, bk = i, m, k
                if k == 1:
                    break
        if best < 0:
            sols.append(''.join(map(str, a)))
            return
        r, c, b = ROW[best], COL[best], BOX[best]
        if bk > 1:
            st['depth'] = max(st['depth'], depth + 1)
        while bm and len(sols) < limit:
            low = bm & -bm; bm ^= low; v = low.bit_length() - 1
            st['nodes'] += 1
            a[best] = v; rows[r] |= low; cols[c] |= low; boxes[b] |= low
            rec(depth + (bk > 1))
            a[best] = 0; rows[r] &= ~low; cols[c] &= ~low; boxes[b] &= ~low

    rec(0)
    return sols, st['nodes'], st['depth']


def random_grid(rng):
    return solve_random('0' * 81, rng)


def solve_random(board, rng):
    a = [int(c) for c in board]
    rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9

    def rec(i):
        if i == 81:
            return True
        r, c, b = ROW[i], COL[i], BOX[i]
        vals = [v for v in range(1, 10) if not ((rows[r] | cols[c] | boxes[b]) >> v) & 1]
        rng.shuffle(vals)
        for v in vals:
            m = 1 << v
            a[i] = v; rows[r] |= m; cols[c] |= m; boxes[b] |= m
            if rec(i + 1):
                return True
            a[i] = 0; rows[r] &= ~m; cols[c] &= ~m; boxes[b] &= ~m
        return False

    assert rec(0)
    return ''.join(map(str, a))


def make_puzzle(rng, clues=30):
    """Random removal from a random grid until `clues` remain, keeping a unique solution."""
    while True:
        full = random_grid(rng)
        p = list(full)
        order = list(range(81)); rng.shuffle(order)
        left = 81
        for i in order:
            if left == clues:
                break
            keep = p[i]; p[i] = '0'
            if len(solve(''.join(p), 2)[0]) == 1:
                left -= 1
            else:
                p[i] = keep
        if left == clues:
            return ''.join(p), full


def clue_signature(puzzle):
    """Symmetry-invariant fingerprint of a puzzle (digit relabel, row/col perms within bands and of bands, transpose).
    Conservative: equal fingerprints are treated as possible duplicates; different fingerprints are never duplicates."""
    g = [int(c) for c in puzzle]
    rc = Counter(ROW[i] for i in range(81) if g[i]); cc = Counter(COL[i] for i in range(81) if g[i])
    bc = Counter(BOX[i] for i in range(81) if g[i]); dc = Counter(v for v in g if v)
    cell = sorted((min(rc[ROW[i]], cc[COL[i]]), max(rc[ROW[i]], cc[COL[i]]), bc[BOX[i]], dc[g[i]]) for i in range(81) if g[i])
    return tuple(cell)


def grid_signature(grid):
    """Symmetry-invariant fingerprint of a complete grid: for each of the 3 bands and 3 stacks, the multiset of
    |cols(d) & cols(e)| (resp. rows) over digit pairs. Invariant under relabel, permutations and transpose."""
    g = [int(c) for c in grid]
    mats = []
    for b in range(3):
        cols = {d: frozenset(COL[i] for i in range(27 * b, 27 * b + 27) if g[i] == d) for d in range(1, 10)}
        mats.append(tuple(sorted([len(cols[d] & cols[e]) for d in range(1, 10) for e in range(d + 1, 10)] +
                                 [10 + len(cols[d] & cols[e] & cols[f]) for d in range(1, 10) for e in range(d + 1, 10) for f in range(e + 1, 10)])))
        rows = {d: frozenset(ROW[i] for i in range(81) if COL[i] // 3 == b and g[i] == d) for d in range(1, 10)}
        mats.append(tuple(sorted([len(rows[d] & rows[e]) for d in range(1, 10) for e in range(d + 1, 10)] +
                                 [10 + len(rows[d] & rows[e] & rows[f]) for d in range(1, 10) for e in range(d + 1, 10) for f in range(e + 1, 10)])))
    return tuple(sorted(mats))


def _perms3():
    import itertools
    return list(itertools.permutations(range(3)))


def grids_equivalent(g1, g2):
    """Exact test: are two complete grids equal up to digit relabel, row/col perms within bands/stacks,
    band/stack perms, and transpose?"""
    import itertools
    A = [[int(g1[9 * r + c]) for c in range(9)] for r in range(9)]
    P3 = _perms3()
    for tr in (0, 1):
        B0 = [[int(g2[9 * (c if tr else r) + (r if tr else c)]) for c in range(9)] for r in range(9)]
        for bp in itertools.permutations(range(3)):
            for rp in itertools.product(P3, repeat=3):
                rows = [3 * bp[b] + rp[b][k] for b in range(3) for k in range(3)]
                B = [B0[r] for r in rows]
                cols_B = [tuple(B[r][c] for r in range(9)) for c in range(9)]
                col_set = {c: i for i, c in enumerate(cols_B)}
                cols_A = [tuple(A[r][c] for r in range(9)) for c in range(9)]
                for j in range(9):
                    pi = {a: b for a, b in zip(cols_A[0], cols_B[j])}
                    sigma, ok = [], True
                    for c in range(9):
                        m = tuple(pi[x] for x in cols_A[c])
                        if m not in col_set:
                            ok = False; break
                        sigma.append(col_set[m])
                    if ok and len(set(sigma)) == 9 and all(len({s // 3 for s in sigma[3 * k:3 * k + 3]}) == 1 for k in range(3)):
                        return True
    return False
