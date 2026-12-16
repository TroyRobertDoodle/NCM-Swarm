# Claude Code review 01 · independent reproduction and GPU audit

Reviewed: git `981a3a0` (TroyRobertDoodle/NCM-Swarm, the NCM-Lab ZIP as delivered). `lab/*.py` is byte-identical to the archived evidence: all six files hashed in `evidence/pooled33/protocol.json` match. That protocol predates `__main__.py` and `server.py`, so those two are not in it. No file under `history/`, `evidence/`, `vendor/` or `lab/` was changed, and the original seeds (base 81729 + board index) were kept.

## Summary

- **Every result reproduced exactly on CPU.** pooled33 (316/320), hybrid129 (127/128) and classical (314/320) were replayed live. None of the 768 boards changed answer, candidate count, method or per-stage verified count. There were 0 incorrect accepts.
- **The extended policies (caps 97 and 129) were replayed live against the archive.** On the 4 boards still unresolved at cap 65, every stage's verified count matched the archive. Board 174 was recovered by `soft_hard` with the archived answer.
- **I found no acceptance error, transformation mistake, off-by-one cap or reference leakage.** An independent verifier agrees with `valid()` on 3,000 fuzzed outputs and with every archived per-candidate `valid` flag in history (all stages, accepted or not).
- **One medium engine finding (M1), in BF16 only.** `Engine.extended` computes the soft code embedding in BF16 under autocast. The vendor generator computes it in FP32. The fix is in a separate patch with a regression test.
- **GPU is blocked: this machine has no CUDA device.** No GPU numbers were produced or estimated.

## Machine and environment

| Item | Value |
|---|---|
| OS | Linux-6.18.44-fc-v2641-x86_64-with-glibc2.39 (cloud container) |
| CPU | Intel Xeon (model not exposed), 4 vCPU, 1 thread/core, 15 GiB RAM |
| Python | 3.12.3 (fresh `.venv` per README; system default 3.13 not used) |
| torch | 2.16.0+cpu (from download.pytorch.org/whl/cpu). `torch.version.cuda` None |
| numpy / omegaconf / hydra-core / transformers | 2.5.5 / 2.3.1 / 1.3.8 / 4.57.6 |
| GPU | none. `nvidia-smi` absent, `torch.cuda.is_available()` False |
| Archive machine (for contrast) | Python 3.12.16, torch 2.15.0+cpu, Linux-6.18.64, 4 threads |

Assets: `python -m lab fetch` downloaded the pinned checkpoint and dataset, and `python -m lab check` passed (all SHA-256 values in `checksums.txt`). Fetching needed huggingface.co and its CDN hosts. A personal cloud environment `ncm-swarm` was created that allows only those hosts and the PyTorch CPU wheel host.

## Commands run

```sh
python3 audit.py                                         # before any install: both sets matched
python3.12 -m venv .venv && P=.venv/bin/python
$P -m pip install torch --index-url https://download.pytorch.org/whl/cpu
$P -m pip install -r requirements.txt
$P -m lab fetch && $P -m lab check
NCM_INTEGRATION=1 $P -m unittest discover -s tests -v   # baseline: 8/8 OK
$P -m lab solve                                          # demo board: neural_retry, 5 candidates, 515 ms
$P gpu_check.py --quick                                  # exits: CUDA unavailable (no CPU fallback)
$P -m lab bench --device cpu --cap 33 --out runs/review-cpu33
$P compare.py evidence/pooled33 runs/review-cpu33
$P -m lab bench --device cpu --cap 33 --out runs/review-cpu33-repeat      # run under resource.getrusage for RSS
$P -m lab bench --device cpu --mode hybrid --cap 129 --split hybrid --out runs/review-hybrid129
$P -m lab bench --mode classical --out runs/review-classical
$P compare.py evidence/hybrid129 runs/review-hybrid129
$P compare.py evidence/classical runs/review-classical
$P review/replay_extended.py runs/review-extended129    # live cap 129 vs archived extension stages
NCM_INTEGRATION=1 $P -m unittest discover -s tests -v   # with review tests: 26 run, OK, 1 expected failure (M1)
```

## Results

All runs are single-request CPU FP32, 4 torch threads, measured one request at a time. Latency in ms. "Incorrect" means accepted but not equal to the reference (`mismatches`).

| Run | n | Exact | Incorrect | Abstain | Mean | p50 | p95 | p99 | Max | Mean cand. | Memory |
|---|---|---|---|---|---|---|---|---|---|---|---|
| evidence/pooled33 (archive) | 320 | 316 | 0 | 4 | 339.7 | 206.4 | 748.2 | 3818.5 | 4016.7 | 2.06 | not recorded |
| runs/review-cpu33 | 320 | 316 | 0 | 4 | 207.7 | 136.7 | 448.8 | 2115.0 | 2253.6 | 2.06 | not recorded |
| runs/review-cpu33-repeat | 320 | 316 | 0 | 4 | 217.2 | 147.2 | 484.4 | 2192.5 | 2284.7 | 2.06 | peak RSS 788 MiB (whole process) |
| evidence/hybrid129 (archive) | 128 | 127 | 0 | 1 | 505.3 | 223.0 | 1091.5 | 7822.9 | 13395.0 | 3.5 | not recorded |
| runs/review-hybrid129 | 128 | 127 | 0 | 1 | 272.3 | 130.9 | 423.5 | 3799.8 | 6838.5 | 3.5 | not recorded |
| evidence/classical (archive) | 320 | 314 | 0 | 6 | 0.5 | 0.4 | 1.0 | 1.3 | 4.1 | 0 | n/a |
| runs/review-classical | 320 | 314 | 0 | 6 | 0.4 | 0.3 | 0.8 | 1.0 | 2.6 | 0 | n/a |
| runs/review-extended129 (4 boards) | 4 | 1 | 0 | 3 | about 7,400 each (129 candidates) | | | | | 129 | not recorded |

**Per-board decisions.** `compare.py` reports `recovered: []`, `lost: []` and `changes: []` for each pair: archive vs review, review vs repeat, hybrid and classical. I also checked `method` and the per-stage `verified` list for every board, and they are identical. Abstentions:
- pooled33: 28, 1736, 952, 174
- hybrid129: 805
- classical: 1418, 1809, 1025, 406, 135, 174

**Cap 129 on the four pooled abstentions.** Board 174 was solved by the `soft_hard` batch (IDs 97–128), with the same answer as the archived first valid output. Boards 28, 952 and 1736 abstained, with 0 verified in both extended batches, as in the archive. This exercises `Engine.extended` live. The archive's pooled numbers are cap 65 = 316 and cap 129 = 317, which this confirms board by board.

**These are hardware and environment comparisons, not policy ones.** The archive and this review ran the same policy, cap and seeds. The 1.56–1.64× lower mean latency here comes from a different CPU and torch 2.16 vs 2.15. It says nothing about the policy. Two runs on this machine differed by 4.5% in mean latency with identical decisions, so treat latency differences below about 5% as noise.

## Findings by severity

### High

None found.

### Medium

**M1. `Engine.extended` computes the soft code embedding in BF16 under autocast (lab/engine.py:97-101).** The vendor's `_soft_code_embedding` (vendor/ncm/models/next_concept.py) wraps the softmax and `probs @ E_k` in `torch.autocast(enabled=False)`, so it stays FP32. `extended` runs the same matmul inside `self.r.autocast()`, so with `--precision bf16` the embedding is BF16.
- **Measured on CPU with BF16 autocast emulated.** The vendor's embeddings are `float32` and the engine's are `bfloat16`. At neutral settings (candidate 0: T=3.75, no noise, soft), the final latent differs from the vendor's by up to 0.49 (max abs). With the fix the difference is exactly 0.
- **FP32 is unaffected.** Without BF16, `extended` matches the vendor to 4e-6, and the patched engine gives identical decisions on the 4 cap-129 boards.
- **Impact.** Only BF16 runs at cap 97 and 129 (the `varied_soft` and `soft_hard` batches). `gpu_check.py --bf16` without `--quick` runs cap 129, so an FP32/BF16 comparison there would mix a precision change with an implementation divergence.
- **Fix.** `patches/0001-extended-fp32-soft-embedding.patch` disables autocast around those five lines and turns the regression test into a normal test. Confirmed: the test fails with only the test half of the patch applied and passes with the whole patch. Apply this before any BF16 measurement.

### Low

- **L1. `compare.py` aborts on the first incorrect accept instead of listing it.** It raises `Verifier and reference disagree`, so a BF16 run with even one incorrect accept would produce no comparison. It also does not report abstentions, p95, p99 or memory, and does not check that `mode`, `cap` and `precision` match. Use the `summary.json` files for those.
- **L2. `bench.py` treats any accepted answer that differs from the reference as an error.** It counts it as a mismatch and raises after writing the summary. That is correct here because I verified that all 640 split boards have exactly one solution. On a new external distribution with non-unique puzzles, a correct alternative solution would be counted as an error. Run a uniqueness check (`count_solutions` in `tests/test_review.py`) before using any new dataset.
- **L3. Memory is measured only on CUDA (`peak_allocated_bytes`), and only as allocated.** Add reserved bytes on CUDA and process RSS on CPU if memory is a comparison metric.

### Informational

- **I1. Warmup board.** Board 0, which the notes say was used for earlier warmups, is in the `pooled` split. The current bench warms up on `pilot[0]` (board 13, not in pooled). Decisions are identical across both warmups, so there is no state carryover into results. Still, keep future warmups off every test split.
- **I2. Same code, more files hashed.** `protocol.json` now hashes 8 files instead of 6 (`__main__.py` and `server.py` were added). The shared hashes are identical.
- **I3. Classical is not the same thing as hybrid repair.** The classical control solved 314/320 in under 3 ms per board. This is a fixed-order 256-node search, a different policy from hybrid repair. Report it separately, as the brief already does.

## What was checked and found correct

- **Acceptance (`valid`).** Separators, shape, integer dtype, clue preservation, rows, columns and boxes all behave correctly. An independent verifier (written from the rules) agrees on 3,000 fuzzed outputs. It also agrees with every archived per-candidate `valid` flag in the v3 test, confirmation, extension and development stages, and every accepted output equals the reference. Two cases are rejected: a complete valid Sudoku that violates the clues, and corrupted separators.
- **Transformations.** For candidates 1–128 and three seeds, every view maps rows, columns and boxes onto rows, columns and boxes. Digits are permuted with blanks fixed, and all 129 views are distinct. `invert` round-trips arbitrary outputs, not only solutions. Non-digit tokens (10, 11) never become digits, so a malformed cell can't be relabelled into validity.
- **Caps.** Batches are 1, 4, 4, 8, 16, 32 symmetry, then 32 `varied_soft` and 32 `soft_hard`. Exactly `cap` candidates are used and no ID reaches `cap`. Only the identity candidate guides repair. Each repair uses at most 64 assignments, and `bounded_solver` never exceeds its cap.
- **Reference leakage.** `solve` has no reference parameter. `policy.py`, `sudoku.py`, `engine.py` and `server.py` never touch `solutions` or `dataset()`. The reference is compared only in `bench.py`, after `solve` returns.
- **Device, dtype and sync.** Masks, positions, temperatures and noise are created on or moved to the engine device. Perturbation noise comes from a seeded CPU generator, so it is identical across devices. `policy.solve` synchronizes before starting and before stopping the clock, and each batch forces a device-to-host copy. On CUDA, stage times therefore include transfer and verification, which is intended.

## Blocked

- **GPU (assignment step 3).** No CUDA device in this container. `gpu_check.py --quick` exits with `CUDA unavailable`. FP32 and BF16 GPU runs, lost or gained board IDs, GPU memory and the CPU-vs-GPU decision match all remain to be done on a CUDA machine. Nothing was estimated.
- **Windows launcher (`start_cpu.bat`).** Not exercisable here.

## Raw result paths

- `runs/review-cpu33/` and `runs/review-cpu33-compare.json`
- `runs/review-cpu33-repeat/` (with `memory.json`), `runs/review-cpu33-repeat-compare.json` and `runs/review-cpu33-repeat-vs-evidence.json`
- `runs/review-hybrid129/` and `runs/review-hybrid129-compare.json`
- `runs/review-classical/` and `runs/review-classical-compare.json`
- `runs/review-extended129/` and `runs/review-extended129-patched/` (the latter is the same replay with patch 0001 applied)
- `runs/review-solve-demo.json`, `runs/review-tests-baseline.txt` and `runs/review-tests.txt`

## Recommended next patch

1. **Apply `patches/0001-extended-fp32-soft-embedding.patch`, on a separate branch as `HANDOFF` asks.** Then run `NCM_INTEGRATION=1 python -m unittest discover -s tests -v`; the M1 test should pass as a normal test.
2. **On a CUDA machine, run `python gpu_check.py --quick`, then `python gpu_check.py --bf16`.** BF16 at cap 129 is only meaningful with step 1 applied. FP32 needs no patch.
3. **Make `compare.py` list incorrect accepts, abstentions, p95/p99 and a mode/cap/precision mismatch, instead of raising (L1).** Do this before the BF16 comparison, so a single BF16 incorrect accept is reported rather than ending the run.
