"""Independent review tests (Claude Code, assignment 01).

The verifier, solution counter and symmetry checks below are written from the Sudoku
rules, without lab.sudoku.valid, lab.sudoku.bounded_solver or lab.sudoku.invert, so
they can disagree with the shipped code. Groups:
  * pure tests: no assets needed;
  * data tests: need `python -m lab fetch` (dataset only);
  * integration tests: need NCM_INTEGRATION=1 and the fetched checkpoint.
"""
import inspect, json, os, random, unittest, zipfile
from pathlib import Path
import numpy as np
from lab.assets import ROOT
from lab import policy, sudoku
from lab.sudoku import parse, valid, transform, invert, bounded_solver
from lab.policy import solve, schedule, CAPS

EXAMPLE = json.loads((ROOT / 'web/examples.json').read_text())[0]
ANSWER = '165438792842957316973216458517824639428369571396175284681743925234591867759682143'
HAVE_DATA = all((ROOT / 'data/sudoku/hard' / f).is_file() for f in ('puzzles.pickle', 'solutions.pickle'))
INTEGRATION = os.getenv('NCM_INTEGRATION') == '1'


# ---------------------------------------------------------------- independent helpers
def cell_pos(k):
    """89-token output index of cell k (0..80): one separator after every 9 cells."""
    return k + k // 9


def grid_of(tokens):
    """Return the 81 cell values from an 89-token output, or None if the layout is wrong."""
    t = [int(x) for x in tokens]
    if len(t) != 89 or any(t[cell_pos(9 * r + 8) + 1] != 10 for r in range(8)):
        return None
    return [t[cell_pos(k)] for k in range(81)]


def groups():
    rows = [[9 * r + c for c in range(9)] for r in range(9)]
    cols = [[9 * r + c for r in range(9)] for c in range(9)]
    boxes = [[9 * (3 * br + i) + 3 * bc + j for i in range(3) for j in range(3)] for br in range(3) for bc in range(3)]
    return rows, cols, boxes


ROWS, COLS, BOXES = groups()
DIGITS = set(range(1, 10))


def is_solution(cells, clues):
    """Independent rule check: 81 digits, every row/column/box holds 1-9 once, clues kept."""
    if cells is None or len(cells) != 81:
        return False
    if any(c != 0 and v != c for v, c in zip(cells, clues)):
        return False
    return all({cells[i] for i in g} == DIGITS for g in ROWS + COLS + BOXES)


PEERS = [sorted({j for g in ROWS + COLS + BOXES if i in g for j in g} - {i}) for i in range(81)]


def count_solutions(clues, limit=2):
    g = list(clues)
    best = None
    for i in range(81):
        if g[i] == 0:
            opts = DIGITS - {g[j] for j in PEERS[i]}
            if not opts:
                return 0
            if best is None or len(opts) < len(best[1]):
                best = (i, opts)
                if len(opts) == 1:
                    break
    if best is None:
        return 1
    i, opts = best
    n = 0
    for d in sorted(opts):
        g[i] = d
        n += count_solutions(g, limit - n)
        if n >= limit:
            break
    g[i] = 0
    return n


def clues_of(board_string):
    return [int(ch) for ch in board_string]


def to_tokens(cells):
    out = []
    for r in range(9):
        out += cells[9 * r:9 * r + 9]
        if r < 8:
            out.append(10)
    return np.array(out, dtype=np.int64)


class Scripted:
    """Fake engine returning a fixed 89-token prediction for every candidate."""
    def __init__(self, prediction):
        self.prediction = np.asarray(prediction)
        self.calls = []
    def sync(self):
        pass
    def batch(self, p, seed, scheme, ids, guidance):
        self.calls.append((list(ids), scheme, guidance))
        return [self.prediction.copy() for _ in ids], (np.full((81, 10), .1) if guidance else None)


# ---------------------------------------------------------------- pure tests
class Acceptance(unittest.TestCase):
    clues = clues_of(EXAMPLE['board'])
    solved = to_tokens(clues_of(ANSWER))

    def test_helpers_agree_on_reference(self):
        self.assertTrue(is_solution(grid_of(self.solved), self.clues))
        self.assertTrue(valid(self.solved, parse(EXAMPLE['board'])[1 + sudoku.CELLS]))

    def test_fuzz_valid_matches_independent_verifier(self):
        rng = random.Random(7)
        lab_clues = parse(EXAMPLE['board'])[1 + sudoku.CELLS]
        base = clues_of(ANSWER)
        for trial in range(3000):
            cells = list(base)
            kind = trial % 5
            if kind == 0:  # swap two cells
                a, b = rng.sample(range(81), 2); cells[a], cells[b] = cells[b], cells[a]
            elif kind == 1:  # global relabel: valid Sudoku, usually breaks clues
                perm = rng.sample(range(1, 10), 9); cells = [perm[v - 1] for v in cells]
            elif kind == 2:  # random digit or special token in one cell
                cells[rng.randrange(81)] = rng.choice([0, 10, 11, rng.randint(1, 9)])
            elif kind == 3:  # swap two rows inside a band: valid grid, may break clues
                band = rng.randrange(3); r1, r2 = rng.sample(range(3), 2)
                a, b = 3 * band + r1, 3 * band + r2
                cells[9 * a:9 * a + 9], cells[9 * b:9 * b + 9] = cells[9 * b:9 * b + 9], cells[9 * a:9 * a + 9]
            tokens = to_tokens(cells)
            if kind == 4:  # corrupt one separator
                tokens[cell_pos(9 * rng.randrange(8) + 8) + 1] = rng.choice([0, 5, 11])
            expect = is_solution(grid_of(tokens), self.clues)
            self.assertEqual(valid(tokens, lab_clues), expect, (trial, kind))

    def test_valid_rejects_layout_and_dtype_errors(self):
        lab_clues = parse(EXAMPLE['board'])[1 + sudoku.CELLS]
        self.assertFalse(valid(self.solved.astype(float), lab_clues))
        self.assertFalse(valid(np.r_[self.solved, 10], lab_clues))
        self.assertFalse(valid(self.solved.reshape(1, 89), lab_clues))

    def test_clue_violating_valid_grid_is_never_accepted(self):
        relabel = [(v % 9) + 1 for v in clues_of(ANSWER)]  # complete valid Sudoku, wrong clues
        self.assertTrue(is_solution(relabel, [0] * 81))
        for mode in ('neural', 'hybrid'):
            fake = Scripted(to_tokens(relabel))
            r = solve(fake, EXAMPLE['board'], mode, cap=33)
            if mode == 'neural':
                self.assertIsNone(r['answer']); self.assertEqual(r['method'], 'abstain')
            else:  # hybrid repair may solve it symbolically, never with the relabelled grid
                self.assertEqual(r['answer'], ANSWER); self.assertIn(r['method'], ('guided_repair', 'unguided_repair'))

    def test_first_valid_candidate_is_returned(self):
        class Mixed(Scripted):
            def batch(self, p, seed, scheme, ids, guidance):
                out = [p[1:-1].copy() for _ in ids]
                if 1 in ids:
                    out[list(ids).index(1)] = to_tokens(clues_of(ANSWER))
                return out, None
        r = solve(Mixed(None), EXAMPLE['board'], cap=5)
        self.assertEqual((r['answer'], r['candidates'], r['method']), (ANSWER, 5, 'neural_retry'))


class Symmetries(unittest.TestCase):
    def test_permutations_preserve_sudoku_structure(self):
        """Every candidate view maps rows, columns and boxes onto rows, columns and boxes,
        and relabels digits 1-9 while fixing blanks."""
        p = parse(EXAMPLE['board'])
        unit_sets = {frozenset(g) for g in ROWS + COLS + BOXES}
        for seed in (0, 81729, 2**32 - 1):
            for cid in range(1, 129):
                x, (perm, inv) = transform(p, cid, seed)
                self.assertEqual(sorted(perm.tolist()), list(range(81)))
                for g in ROWS + COLS + BOXES:  # new unit g reads old cells perm[g]
                    self.assertIn(frozenset(perm[g].tolist()), unit_sets)
                self.assertEqual(inv[0], 0)
                self.assertEqual(sorted(inv.tolist()), list(range(10)))
                self.assertTrue(np.array_equal(x[[0, 90]], [11, 11]))
                self.assertTrue(np.all(x[1 + sudoku.SEPS] == 10))

    def test_invert_round_trips_arbitrary_outputs(self):
        """Not only solutions: any output, including blanks and special tokens, must map
        back cell by cell, with non-digit tokens left non-digit."""
        rng = np.random.default_rng(3)
        p = parse(EXAMPLE['board'])
        for cid in range(129):
            x, m = transform(p, cid, 99)
            perm, inv = m
            fwd = np.argsort(inv)  # old digit -> new digit
            orig = rng.integers(0, 12, 89); orig[sudoku.SEPS] = 10
            seen = orig.copy()  # what the model "outputs" in the transformed frame
            for j in range(81):
                v = orig[sudoku.CELLS[perm[j]]]
                seen[sudoku.CELLS[j]] = fwd[v] if v <= 9 else v
            back = invert(seen[None], [m])[0]
            self.assertTrue(np.array_equal(back, orig), cid)

    def test_views_are_distinct(self):
        p = parse(EXAMPLE['board'])
        views = {transform(p, cid, 81729)[0].tobytes() for cid in range(129)}
        self.assertEqual(len(views), 129)


class Schedule(unittest.TestCase):
    def test_widths_and_schemes(self):
        got = [(len(r), s) for r, s in schedule(129)]
        self.assertEqual(got, [(1, 'symmetry'), (4, 'symmetry'), (4, 'symmetry'), (8, 'symmetry'), (16, 'symmetry'),
                               (32, 'symmetry'), (32, 'varied_soft'), (32, 'soft_hard')])
        for cap in CAPS:
            fake = Scripted(parse(EXAMPLE['board'])[1:-1])
            r = solve(fake, EXAMPLE['board'], cap=cap)
            self.assertEqual(r['candidates'], cap)
            self.assertEqual(sum(len(ids) for ids, _, _ in fake.calls), cap)
            self.assertLess(max(i for ids, _, _ in fake.calls for i in ids), cap)

    def test_only_identity_guides_and_repair_budget(self):
        fake = Scripted(parse(EXAMPLE['board'])[1:-1])
        r = solve(fake, '0' * 81, 'hybrid', cap=9)  # empty board needs 81 > 64 assignments
        self.assertEqual([g for _, _, g in fake.calls], [True, False, False])
        self.assertEqual(r['method'], 'abstain')
        self.assertEqual([s['nodes'] for s in r['stages'] if 'nodes' in s], [64, 64])
        self.assertLessEqual(max(s.get('nodes', 0) for s in r['stages']), 64)
        for cap in (1, 5, 33):
            self.assertLessEqual(bounded_solver(parse(EXAMPLE['board'])[1 + sudoku.CELLS], cap=cap)['nodes'], cap)

    def test_no_reference_in_decision_path(self):
        self.assertEqual(list(inspect.signature(solve).parameters), ['engine', 'board', 'mode', 'cap', 'seed'])
        for module in ('policy.py', 'sudoku.py', 'engine.py', 'server.py'):
            src = (ROOT / 'lab' / module).read_text()
            for word in ('solutions', 'dataset(', 'refs', 'reference'):
                self.assertNotIn(word, src, f'{module} mentions {word}')


# ---------------------------------------------------------------- data tests
def archived_runs():
    folders = [ROOT / 'evidence' / n for n in ('pooled33', 'hybrid129', 'classical')]
    folders += sorted(p for p in (ROOT / 'runs').glob('review-*') if (p / 'raw.jsonl').is_file())
    return folders


@unittest.skipUnless(HAVE_DATA, 'Run python -m lab fetch')
class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from lab.assets import dataset
        pz, refs = dataset()
        cls.clues = {i: [pz[i][1 + cell_pos(k)] for k in range(81)] for i in range(len(pz))}
        cls.refs = {i: [refs[i][cell_pos(k)] for k in range(81)] for i in range(len(refs))}

    def test_split_boards_have_unique_solutions(self):
        splits = json.loads((ROOT / 'history/splits.json').read_text())
        for i in sorted(set(sum(splits.values(), []))):
            self.assertEqual(count_solutions(self.clues[i]), 1, i)
            self.assertTrue(is_solution(self.refs[i], self.clues[i]), i)

    def test_accepted_answers_in_runs(self):
        for folder in archived_runs():
            n = 0
            for line in (folder / 'raw.jsonl').read_text().splitlines():
                r = json.loads(line); i = r['index']
                if r['solved']:
                    cells = [int(ch) for ch in r['answer']]
                    self.assertTrue(is_solution(cells, self.clues[i]), (folder.name, i))
                    self.assertEqual(cells, self.refs[i], (folder.name, i))
                    self.assertTrue(r['exact'])
                    n += 1
                else:
                    self.assertIsNone(r['answer']); self.assertFalse(r['exact'])
            self.assertGreater(n, 0, folder.name)

    def test_history_valid_flags_agree_with_independent_verifier(self):
        """Every archived candidate output (all stages, accepted or not) must have been flagged
        valid exactly when the independent verifier accepts it; accepted ones must be exact."""
        z = zipfile.ZipFile(ROOT / 'history/NCM_Maximum_Accuracy_Experiment.zip')
        checked = accepted = 0
        for name in ('v3_results/test.jsonl', 'v3_confirmation/test.jsonl',
                     'v3_results/extension.jsonl', 'v3_confirmation/extension.jsonl',
                     'v3_results/development.jsonl'):
            for line in z.read(name).splitlines():
                r = json.loads(line); i = r['index']
                stages = r['stages'] if 'stages' in r else [s for v in r['schemes'].values() for s in v]
                for s in stages:
                    for out, flag in zip(s.get('outputs', []), s['valid']):
                        ok = is_solution(grid_of(out), self.clues[i])
                        self.assertEqual(ok, bool(flag), (name, i, s['ids']))
                        if ok:
                            self.assertEqual(grid_of(out), self.refs[i]); accepted += 1
                        checked += 1
        for line in z.read('v3_hybrid_live/live.jsonl').splitlines():
            r = json.loads(line)
            if r['solved']:
                self.assertEqual(grid_of(r['answer']), self.refs[r['index']]); accepted += 1
        self.assertGreater(checked, 1000)
        self.assertGreater(accepted, 300)


# ---------------------------------------------------------------- integration tests
@unittest.skipUnless(INTEGRATION, 'Set NCM_INTEGRATION=1 after fetch')
class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from lab.engine import Engine as E
        cls.torch = torch
        cls.e = E('cpu')
        cls.p = torch.as_tensor(parse(EXAMPLE['board'])[None], dtype=torch.long)

    def latents(self, bf16):
        """Extended sampler at neutral settings (candidate 0: T=3.75, no noise, soft) and the
        vendor generator; records the dtype of every soft code embedding."""
        torch, e = self.torch, self.e
        seen = {'engine': set(), 'vendor': set()}
        orig = e.vq.get_next_autoregressive_input
        who = ['engine']
        def spy(k, z, emb):
            seen[who[0]].add(emb.dtype); return orig(k, z, emb)
        e.vq.get_next_autoregressive_input = spy
        e.r._use_bf16 = bf16  # CPU autocast emulates the CUDA BF16 code path
        try:
            with torch.inference_mode(), e.r.autocast():
                a = e.extended(self.p, 5, 'varied_soft', [0])
                who[0] = 'vendor'
                _, b = e.m.generate(None, self.p, **e.r.sampling)
        finally:
            e.vq.get_next_autoregressive_input = orig
            e.r._use_bf16 = False
        return a.float(), b.float(), seen

    def test_extended_matches_vendor_fp32(self):
        a, b, seen = self.latents(False)
        self.assertLess((a - b).abs().max().item(), 1e-4)
        self.assertEqual(seen['engine'], seen['vendor'])

    def test_vendor_soft_embedding_is_fp32_under_bf16(self):
        _, _, seen = self.latents(True)
        self.assertEqual(seen['vendor'], {self.torch.float32})

    @unittest.expectedFailure  # Finding M1. patches/0001-extended-fp32-soft-embedding.patch fixes it.
    def test_extended_soft_embedding_is_fp32_under_bf16(self):
        a, b, seen = self.latents(True)
        self.assertEqual(seen['engine'], {self.torch.float32})
        self.assertLess((a - b).abs().max().item(), 1e-4)

    def test_candidate_views_are_deterministic(self):
        from lab.policy import solve as s
        r1 = s(self.e, EXAMPLE['board'], cap=5, seed=EXAMPLE['seed'])
        r2 = s(self.e, EXAMPLE['board'], cap=5, seed=EXAMPLE['seed'])
        self.assertEqual([(x['strategy'], x['verified']) for x in r1['stages']],
                         [(x['strategy'], x['verified']) for x in r2['stages']])
        self.assertEqual(r1['answer'], r2['answer'])


if __name__ == '__main__':
    unittest.main()
