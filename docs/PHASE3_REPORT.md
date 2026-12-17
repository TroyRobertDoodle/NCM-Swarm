# Phase 3 report: preregistered held-out evaluation (Sudoku)

Protocol: `docs/PHASE3_PROTOCOL.md` (v2), frozen under tag `phase3-freeze-v1` before any board was scored. Analysis: the frozen `phase3/analyze.py`, run through `phase3/analyze_n2.py` (deviation N-2 below). Raw results, analysis output and hashes are in `phase3/results/` and `phase3/analysis/` (`phase3/RESULTS_SHA256SUMS`). Machine: Intel Core i5-12400, 4 torch threads, FP32 CPU reference; RTX 3060 Ti for the secondary CUDA runs. Everything reported below is reported whatever it showed.

## Confirmatory criteria (Set A: 2,000 freshly generated boards, CPU FP32)

| Criterion | Rule (frozen) | Result | Outcome |
|---|---|---|---|
| C1: neural cap 33 generalizes | Wilson 95% lower bound >= 95.0% | 1972/2000 = 98.60% (97.98-99.03) | **pass** |
| C2: neural 33 beats classical 256 | Holm p < 0.05, paired CI lower bound > 0, more solved | +1.90 pts (95% CI 1.05-2.80); 59 vs 21 discordant; Holm p = 2.5e-5 | **pass** |
| C3: no incorrect accepts | 0 across every attempted run | 0 of 61,760 board decisions | **pass** |
| C4: retry beats one pass | Holm p < 0.05, more solved | cap 33 vs cap 1: +8.65 pts; 173 vs 0 discordant; Holm p = 3.3e-52 | **pass** |

All four preregistered criteria pass. C2 was powered only for gaps of about 1 point or more (protocol, section 14B). The observed gap was 1.9 points.

## What the passing criteria do not mean (read before citing C2)

- **Classical search is not beaten.** The protocol included a complete classical solver (`Cfull`) as a ceiling.
  - `Cfull` and the 4,096-assignment search both solved **2000/2000** on Set A and **1360/1360** on Set B.
  - Neural cap 33 solved 28 fewer boards than `Cfull` on Set A (paired, p = 7e-9).
  - Neural cap 33 was slower than the 256-assignment search on **every** board: median paired difference +219 ms, 2000 of 2000 boards slower.
  - C2 shows that cap-33 neural beats one *bounded* classical budget (256 assignments). It does not show that neural beats classical search.
- **Where the C2 gap comes from.** The gap is concentrated in the hardest stratum.
  - Stratum 4: neural 477/500, classical 256 434/500.
  - Strata 1-3: classical 256 solved 1500/1500, neural 1495/1500.
- **More compute buys a little more.**
  - Hybrid 129: 1992/2000 (+1.0 pt over cap 33, 20 vs 0 discordant).
  - Neural 129: 1988/2000 (+0.8 pt).
  - Both cost more time: hybrid mean 363 ms with a long tail (p99 3.7 s); neural 129 mean 557 ms, p99 11 s.

## Secondary and descriptive results

| Run (CPU FP32 unless noted) | Set A (n = 2000) | Set B (n = 1360) | Mean ms (A) | p95 ms (A) |
|---|---|---|---|---|
| Neural cap 1 | 1799 (89.95%) | 1231 (90.51%) | 228 | 292 |
| Neural cap 17 | 1958 (97.90%) | 1339 (98.46%) | 374 | 1004 |
| **Neural cap 33** | **1972 (98.60%)** | **1344 (98.82%)** | 358 | 845 |
| Neural cap 129 | 1988 (99.40%) | 1350 (99.26%) | 557 | 928 |
| Hybrid 129 | 1992 (99.60%) | 1350 (99.26%) | 363 | 342 |
| Classical 256 | 1934 (96.70%) | 1307 (96.10%) | 0.5 | 1.1 |
| Classical 4096 | 2000 (100%) | 1360 (100%) | 0.5 | 1.1 |
| Classical complete | 2000 (100%) | 1360 (100%) | 0.3 | 0.6 |
| CUDA FP32, cap 33 | 1972 (98.60%) | 1344 (98.82%) | 90 | 165 |
| CUDA BF16, cap 33 (exploratory) | 1974 (98.70%) | - | 116 | 201 |

- **Incorrect accepts:** 0 in every run.
- **Abstentions:** equal to the unsolved count for every neural and hybrid run. Classical 256 abstained on 66 boards in A and 53 in B.
- **Determinism:** the repeat of cap 33 on Set A gave identical decisions on all 2,000 boards. Latency differed by about 14% between the two runs (358 vs 307 ms mean), so CPU timings are indicative.
- **Hardware:**
  - CUDA FP32 matched the CPU solve counts exactly. Decisions differed on 5 boards in A and 6 in B, with the same final answers.
  - BF16 differed from CPU FP32 on 47 boards: 2 solved only on CPU, 4 only in BF16. It was slower than CUDA FP32.
- **Set B, exploratory sensitivity (deviation note N-1):** 96 of Set B's boards had earlier been scored by NCM Studio. Excluding them (n = 1264) gives:
  - neural cap 33: 1248 (98.73%), against 98.82% with them;
  - classical 256: 96.04%;
  - neural cap 1: 90.74%.
  The conclusions do not change.
- **Training-set contamination of Sets B, C and O is unresolved**, because the vendor publishes no training split. Set A is fresh and protected only against the shipped test boards.

## Q5: memorization probe (diagnostic)

- Originals (Set O): 316/320.
- Symmetry-transformed copies (Set C): 318/320. The "drop" is -0.6 points, an improvement, with exact McNemar p = 0.5.
- Not flagged. There is no sign that solving relies on memorized board forms. With n = 320 this probe has low power, and it does not address training-set contamination.

## Deviations

- **N-1** (logged before results existed): Studio's 96 boards are inside Set B. Handled by the exploratory sensitivity analysis above.
- **N-2** (logged after the frozen analysis crashed; no criterion is affected): the frozen `analyze.py` paired Set O (ids `O<index>`) with Set C (ids `C<index>`) by exact id. It stopped at an assertion before writing any output. `phase3/analyze_n2.py` wraps the frozen module without modifying it:
  - It replaces only the pairing function, and only when the two id sets differ.
  - In that case it pairs by vendor index instead.
  - Every other comparison, including C2 and C4, runs the frozen code unchanged, in the same order and with the same random generator.
  - The Q5 diagnostic is the only output this changes.

## Conclusion

On 2,000 freshly generated 30-clue boards, adaptive neural cap 33 (FP32) met all four preregistered criteria:
- it generalized at 98.6%;
- it made no incorrect accepts;
- retrying helped by 8.65 points;
- it solved 1.9 points more than the 256-assignment classical baseline.

The same evaluation shows that complete classical search solves every board (mean 0.3 ms, maximum 2.2 ms on Set A), and that the 256-assignment search was faster than neural cap 33 on every board. The result supports the narrow claim that the NCM retry policy generalizes on this task and beats one bounded classical budget. It does not support a claim that the neural approach is better or more efficient than classical Sudoku solving. It says nothing about other tasks.
