# Phase 2 report: M1 validation, Windows, CPU and GPU reproduction

Branch `phase2/validation` (experimental, unmerged). Date of runs: 2026-12-16/17. Status: **regression and numerical-equivalence testing only. No new scientific claim is made or supported by this report.**

## What kind of evidence this is

| Kind | What it can show | Used here |
|---|---|---|
| **Regression test** | The code still gives the same decisions on boards it has already been scored on. | CPU and GPU replays of `pooled` (320) and `hybrid` (128) boards; unit tests. |
| **Numerical equivalence** | Two implementations or precisions agree to a stated tolerance. | M1 vs original engine; FP32 vs BF16; CPU vs CUDA. |
| **Scientific validation** | The method works on data it was not tuned on, against a fair baseline. | **Not done.** No held-out set, no external distribution, no LLM comparison. |

Every board here was scored in earlier studies, so none of these runs is held-out evidence. Reproducing archived decisions shows the software is stable. It does not show that the approach generalizes.

## Summary

1. **M1 is real and the patch is correct but immaterial in practice.** On real CUDA BF16 the unpatched engine computes the soft code embedding in BF16 (the vendor computes it in FP32). The patch removes that. Isolated, the error is up to 0.44 per element (about 0.7% of the embedding scale, mean 4e-4). End to end that is far below the other BF16 noise in the transformer. Across all 320 boards and 16 runs, **M1 changed no decision** (0 boards differ), in FP32 or BF16.
2. **Windows install works from the real source ZIP** (`start_cpu.bat`), and the server solved the demo board with the same method and candidate count as the Linux review.
3. **Archived decisions reproduce exactly on Windows CPU:** 316/320, 127/128, 314/320, 0 incorrect accepts, 0 boards lost, gained or changed against `evidence/`.
4. **GPU works** (RTX 3060 Ti, torch 2.11.0+cu128). FP32 on CUDA matches CPU on 319/320 boards. One board (826) differs in its first pass. Totals are equal.
5. **BF16 is not equivalent to FP32 at board level** (2 to 6 of 320 boards change decisions per cap, in both directions) and **is slower on this GPU** (mean +22% at cap 1, +32% at cap 33). There were 0 incorrect accepts in any run.
6. **Open defects found:** CRLF checkouts break `compare.py` and the protocol hashes on Windows (D1). Nothing here changes Phase 1 documentation, D1 is now fixed (see addendum).

## Hardware and software

| Item | Value |
|---|---|
| CPU | 12th Gen Intel Core i5-12400, 6 cores / 12 threads. All benchmarks use the default 4 torch threads. |
| RAM | 31.8 GB |
| GPU | NVIDIA GeForce RTX 3060 Ti, 8 GiB, driver 610.88, CUDA 13.3 driver (see `results/environment/nvidia-smi.txt`). The GPU also drove the display (about 1.1 GiB in use before runs). |
| OS | Windows 11 Home 10.0.26300 |
| CPU environment | Python 3.12.10, torch 2.16.0+cpu, numpy 2.5.5, transformers 4.57.6, omegaconf 2.3.1, hydra-core 1.3.8. Built by `start_cpu.bat` from the downloaded ZIP. Full list: `results/environment/pip-freeze-cpu-torch2.16.txt`. |
| GPU environment | Python 3.12.10, torch 2.11.0+cu128 (CUDA 12.8), same other packages. `results/environment/pip-freeze-gpu-torch2.11-cu128.txt`. Separate venv, so the CPU environment was not replaced. |
| Source under test | `main` at `0a2ba04` (checkout "base") and `phase2/validation` at `a9d6205` ("M1": main plus the M1 patch). Both checked out with LF endings. |
| Inputs | `checksums.txt` sha256 `b820a0f7fda1c85c…` (matches the repo blob). `lab check` verified checkpoint and dataset hashes. `lab/engine.py` sha256: base `7dc8cec42a4bb3c4…`, M1 `8fb4d23e13737a7d…`. |
| Seeds | Unchanged: base 81729 plus board index. Board splits from `history/splits.json`. |
| Machine state | Not exclusive. Other background processes were running. Repeat runs agree within 1% mean latency (below), so this did not visibly affect results. |

## Commands

All benchmark output went to new folders; nothing under `evidence/`, `history/` or `vendor/` was written. Wrapper `phase2/membench.py` runs `python -m lab ...` in-process and adds peak memory.

```sh
# Windows install, as the README describes: download ZIP, extract, run launcher
curl -L -o src.zip https://github.com/TroyRobertDoodle/NCM-Swarm/archive/refs/heads/main.zip
start_cpu.bat                                   # then GET /api/info, POST /api/solve, stop server

# CPU reproduction (CPU env), from the "base" checkout
python phase2/membench.py <base> bench --device cpu --mode neural    --cap 33  --split pooled --out runs/p2-cpu-fp32-neural33
python phase2/membench.py <base> bench --device cpu --mode hybrid    --cap 129 --split hybrid --out runs/p2-cpu-fp32-hybrid129
python phase2/membench.py <base> bench --device cpu --mode classical          --split pooled --out runs/p2-cpu-classical
python phase2/membench.py <base|m1> bench --device cpu --mode neural --cap 129 --split pooled --out runs/p2-cpu-fp32-neural129-<base|m1>
python review/replay_extended.py runs/p2-cpu-extended129-<base|m1>
NCM_INTEGRATION=1 python -m unittest discover -s tests -v          # base and M1

# GPU matrix (GPU env), base and M1: caps 1, 9, 33, 129 x fp32, bf16
python phase2/membench.py <base|m1> bench --device cuda --precision <fp32|bf16> --cap <N> --out runs/p2-gpu-<prec>-cap<N>-<base|m1>
python gpu_check.py --quick --bf16                                  # project harness, passes
# controls
python phase2/membench.py <base> bench --device cpu --cap 33 --out runs/p2-cpu-fp32-neural33-torch2.11    # GPU env, CPU device
# repeats of cpu33 (CPU env) and of gpu cap 33 fp32 and bf16
# numerics
python phase2/numerics.py <base|m1> cuda bf16 results/numerics-cuda-bf16-<base|m1>.json
python phase2/isolated_embedding.py <base> <cuda|cpu> results/isolated-embedding-<...>.json
python phase2/analyze.py <out.json> <label=run> ... -- <labelA:labelB> ...
```

`compare.py` was kept for the archive comparisons (`results/compare/`). For everything else I used `phase2/analyze.py`, which lists incorrect accepts, abstentions and per-stage differences instead of aborting (finding L1 in the earlier review).

## Results

All runs: single request at a time, 320 boards (128 for hybrid), **0 incorrect accepts**. Latency in ms. "RSS" is peak process working set. "CUDA alloc / reserved" is torch's peak allocator figures in MiB. Raw data: `results/raw-runs/`.

### CPU, FP32 (Windows, torch 2.16.0+cpu)

| Run | Exact | Abstain | Mean | p50 | p95 | p99 | Max | RSS MiB | vs archive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Archive pooled33 (Linux) | 316 | 4 | 339.7 | 206.4 | 748.2 | 3818.5 | 4016.7 | n/a | |
| Neural cap 33 | 316 | 4 | 366.9 | 222.2 | 807.6 | 4515.9 | 4537.2 | 624 | 0 lost / gained / changed |
| Neural cap 33, repeat | 316 | 4 | 366.6 | 222.3 | 795.9 | 4546.3 | 4591.3 | 625 | identical to first |
| Neural cap 33, torch 2.11 CPU | 316 | 4 | 366.5 | 224.4 | 792.6 | 4518.1 | 4573.1 | 874 | identical to first |
| Archive hybrid129 (128 boards) | 127 | 1 | 505.3 | 223.0 | 1091.5 | 7822.9 | 13395.0 | n/a | |
| Hybrid cap 129 | 127 | 1 | 570.4 | 223.0 | 802.6 | 9227.1 | 18467.1 | 772 | 0 / 0 / 0 |
| Archive classical | 314 | 6 | 0.53 | 0.4 | 1.0 | 1.3 | 4.1 | n/a | |
| Classical 256 | 314 | 6 | 0.5 | 0.4 | 1.1 | 1.4 | 2.1 | 46 | 0 / 0 / 0 |
| Neural cap 129, base | 317 | 3 | 592.0 | 243.8 | 865.8 | 16597.5 | 20263.6 | 769 | |
| Neural cap 129, M1 | 317 | 3 | 560.7 | 229.1 | 851.5 | 15936.0 | 20023.1 | 769 | 0 / 0 / 0 vs base |

The classical row is the control that matters most: it matches neural within two boards at under a millisecond. Hybrid runs a different 128-board set and is not comparable with neural. The archive's latencies are from a different machine and are context only.

### GPU, RTX 3060 Ti, torch 2.11.0+cu128 (base checkout)

| Precision | Cap | Exact | Abstain | Mean | p50 | p95 | p99 | Max | CUDA alloc | CUDA reserved | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 1 | 289 | 31 | 80.4 | 78.1 | 100.6 | 106.2 | 124.7 | 218.2 | 252 | 1264 |
| FP32 | 9 | 312 | 8 | 87.1 | 76.1 | 162.3 | 236.7 | 265.3 | 237.5 | 286 | 1265 |
| FP32 | 33 | 316 | 4 | 89.2 | 74.8 | 157.1 | 394.4 | 432.9 | 318.9 | 382 | 1273 |
| FP32 | 129 | 317 | 3 | 96.2 | 74.5 | 151.2 | 796.3 | 937.5 | 443.9 | 538 | 1284 |
| BF16 | 1 | 287 | 33 | 98.3 | 96.1 | 120.0 | 130.4 | 142.9 | 196.0 | 214 | 1486 |
| BF16 | 9 | 311 | 9 | 113.5 | 98.6 | 206.9 | 312.9 | 320.2 | 210.3 | 238 | 1489 |
| BF16 | 33 | 316 | 4 | 117.4 | 97.3 | 214.4 | 503.2 | 563.8 | 279.5 | 334 | 1491 |
| BF16 | 129 | 318 | 2 | 122.0 | 98.3 | 204.0 | 598.9 | 886.9 | 385.5 | 462 | 1506 |

M1-checkout GPU runs have identical decisions to these in every cell (`results/gpu-matrix.json`); latency and memory differ by noise (tens of ms at the max, same allocator peaks).

- **Hardware, not torch version, explains CPU vs GPU speed.** CPU under torch 2.11 equals CPU under 2.16 (mean 366.5 vs 366.9). At cap 33 the GPU is 4.1x faster on mean, 5.1x on p95 and 11.4x on p99. At cap 129 the mean ratio is 6.2x. These are one-request-at-a-time numbers on one consumer GPU. They say nothing about throughput or other hardware.
- **Run-to-run noise:** CPU repeat 0.1% on mean; GPU FP32 repeat 0.4%; GPU BF16 repeat 0.3%. Decisions identical across repeats.

### Numerical deviation

| Measurement | Result |
|---|---|
| M1 in isolation, CUDA BF16: same logits, embedding inside autocast vs outside, 16 boards x 2 stages x 12 levels | Unpatched dtype is bfloat16. Max abs difference 0.44 (varied_soft) and 0.40 (soft_hard); mean abs about 4e-4; worst level 0.77% of the embedding scale. |
| Same, CPU BF16 emulation (the earlier review's method) | Max 0.49 and 0.42; mean about 4e-4. Agrees with CUDA and with the review's 0.49. |
| End-to-end BF16 vs FP32 latent, extended stages, CUDA, base checkout | Mean abs 0.0175 (varied_soft), 0.0220 (soft_hard); max abs 8.2 and 9.0; about 0.6% to 0.8% of decoded tokens differ. |
| Same with M1 | Mean abs 0.0170 and 0.0199 (3% and 9% lower); max abs 8.2 and 9.2 (not lower); 0.65% and 0.68% token difference (mixed). |

Reading: M1 removes a real divergence from the vendor code, but its size (mean 4e-4) is roughly 40x to 60x smaller than the BF16 noise already present in the transformer (mean 0.017 to 0.022). With 16 boards the end-to-end differences between base and M1 are within noise in both directions. M1 is therefore a correctness-to-vendor fix, not a measured accuracy or stability improvement.

### Decision differences

| Comparison | Boards differing | Lost / gained | Notes |
|---|---:|---|---|
| Archive vs Windows CPU, all three policies | 0 | none | |
| Repeat vs repeat (CPU, GPU FP32, GPU BF16) | 0 | none | Deterministic. |
| M1 vs base, cap 129 CPU FP32 | 0 | none | |
| M1 vs base, GPU FP32 and BF16, caps 1/33/129 | 0 | none | |
| CPU vs CUDA FP32, cap 33 and cap 129 | 1 (board 826) | none | See D5. |
| FP32 vs BF16, CUDA, cap 1 | 2 | lost 1541, 776 | |
| FP32 vs BF16, CUDA, cap 9 | 4 | lost 1376 | |
| FP32 vs BF16, CUDA, cap 33 | 4 | none | Totals equal (316). |
| FP32 vs BF16, CUDA, cap 129 | 6 | gained 1736 | 1736 solved in BF16's last stage; 174 solved at 65 candidates instead of 129. |

BF16 "gained" board 1736 is a numerical divergence, not an improvement. Its accepted answer passed the verifier and matches the reference, but nothing here supports that BF16 solves more problems.

## Discrepancies and investigation

| ID | What | Finding | Severity |
|---|---|---|---|
| D1 | `compare.py` aborted with `Mismatched checkpoint_manifest` on my first Windows run. | Cause: a normal Git for Windows checkout (`core.autocrlf=true`) rewrites `checksums.txt` and `lab/*.py` to CRLF, so their hashes differ from the archive protocol. The ZIP route is byte-identical and unaffected. I re-ran everything from LF checkouts. The CRLF runs are kept in `results/runs-crlf-checkout/` and have the same decisions. **Fixed by the `.gitattributes` commit on this branch** (see addendum). | Medium, resolved |
| D2 | `cmd /c start_cpu.bat` printed "not recognized". | This machine sets `NoDefaultCurrentDirectoryInExePath=1`. Double-click (full path) works and was what I tested. README is correct for double-click. | Low, environment-specific |
| D3 | One board (826) fails its first pass on CPU and passes on CUDA FP32. | Reproduced under the same torch version (2.11) on both devices, so it is a CPU vs CUDA FP32 numeric difference, not a library version. Final answer identical. | Informational |
| D4 | BF16 changes decisions on 2 to 6 boards and is **slower** than FP32. | Decisions differ in both directions (above). Slower likely because the model is small and BF16 autocast adds casts; not profiled, so unconfirmed. | Informational; do not use BF16 for this model without a reason |
| D5 | Windows CPU latency is 8% above the archive; the Linux review run was 39% below it. | Different CPU, OS and torch. Not a policy effect. | Informational |
| D6 | M1 produced no decision change anywhere. | Consistent with its isolated size (0.4 max abs, 4e-4 mean). Unit tests: base 25 pass + 1 expected failure; M1 26 pass (Windows, torch 2.16.0+cpu). | Informational |
| D7 | My own tooling failed twice. | `membench.py` called `.exists()` on a string; fixed, affected runs redone from scratch. A first CUDA pip download was interrupted and redone. Neither touched results. | None |
| D8 | CPU RSS is process-wide and includes Python and torch. | The torch 2.11 CPU run used 874 MiB vs 624 MiB on 2.16 for the same work. Memory is therefore only comparable within one environment. | Informational |

## Limitations

- No held-out data, no external distribution, no LLM or other baseline comparison. Nothing here is scientific validation.
- One machine, one consumer GPU, one request at a time. No throughput or batching tests, no `torch.compile` or CUDA graphs.
- Default 4 threads on a 12-thread CPU; the machine was not isolated.
- Windows CPU and GPU use different torch versions (2.16 and 2.11). The CPU control shows this does not change results or CPU speed here, but I could not run CUDA under 2.16: the cu128 wheel index offered 2.11.0 at most.
- BF16 numerics were measured on 16 boards for the extended stages. The M1 end-to-end comparison is underpowered; I make no claim about it beyond "no measured effect".
- The full `gpu_check.py` was not run as shipped; its default matrix (caps 1/9/33/129, FP32 and BF16) was run through `lab bench`, with `gpu_check.py --quick --bf16` run as shipped and passing. `compare.py` limitation L1 was avoided, not fixed.

## Recommendations (nothing applied)

1. Do not merge M1 on accuracy grounds. It is a faithful-to-vendor fix with no measured effect. Merge it only if semantic fidelity to upstream is the goal. Record that decision.
2. (Done, separate commit on this branch) `.gitattributes` LF rules for D1.
3. Before any scientific claim: freeze a protocol, build a truly held-out set from the 1,360 unused boards or an external distribution, and run neural, hybrid and classical on it with the same budgets.
4. Treat BF16 as unsupported for this model until profiled.

## Artifact index

All under `phase2/`. Integrity: `phase2/SHA256SUMS`.

| Path | Contents |
|---|---|
| `membench.py`, `analyze.py`, `numerics.py`, `isolated_embedding.py` | Measurement scripts (additions only; no project code changed on this branch except the M1 commit) |
| `results/raw-runs/` | `protocol.json`, `raw.jsonl`, `summary.json`, `memory.json` for every run named above, plus `gpu_check_quick_bf16/` |
| `results/runs-crlf-checkout/` | The first CPU runs from CRLF checkouts (D1) |
| `results/compare/` | `compare.py` output against the archive and M1 vs base |
| `results/gpu-matrix.json`, `controls.json` | `analyze.py` output with every differing board listed |
| `results/numerics-*.json`, `isolated-embedding-*.json` | Numerical deviation data |
| `results/environment/`, `results/logs/` | pip freezes, hardware, `nvidia-smi`, test logs, harness log |

## Addendum: Phase 2 finalization (shipped GPU checks, D1 fix, BF16 position)

Environment: same machine; torch 2.11.0+cu128; checkout `phase2/validation` with `.gitattributes` fix, cloned with `core.autocrlf=true`.

**D1 resolved (separate `.gitattributes`-only commit on this branch).** In a fresh `autocrlf=true` clone the working tree is LF (only `history/v3_pooled_curves.csv` stays CRLF, byte-exact as archived). `MANIFEST.sha256`, `phase2/SHA256SUMS` and `checksums.txt` verify. `compare.py` now works there: a fresh CPU neural-33 run matched `evidence/pooled33` with no lost, recovered or changed boards (`results/shipped-gpu-check/cpu33-crlf-default-clone/`). No tracked blob changed.

**Tests and launch.** 26 tests pass with `NCM_INTEGRATION=1` in both the CPU (torch 2.16.0+cpu) and CUDA (torch 2.11.0+cu128) environments; `audit.py` matches 320 and 128 boards; the server started from the clone and answered `/api/info` and `/api/solve`. The `start_cpu.bat` installer was tested earlier via the ZIP (see above); it was not re-run.

**Shipped GPU checks, run unmodified.** `gpu_check.py --quick` (12 boards, FP32) completed with no lost or changed boards. `gpu_check.py --bf16` (FP32 and BF16, caps 1, 9, 33, 129, 320 boards each, with every compare step) completed without aborting. Raw runs: `results/shipped-gpu-check/`; tables: `analysis.txt`, `analysis.json`.

| Run | Exact | Incorrect accepts | Abstain | Mean ms | p50 | p95 | p99 | Max | Peak CUDA alloc MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32 cap 1 | 289 | 0 | 31 | 76.8 | 74.5 | 97.0 | 101.4 | 103.8 | 218.2 |
| fp32 cap 9 | 312 | 0 | 8 | 90.0 | 78.6 | 160.5 | 244.0 | 293.2 | 237.5 |
| fp32 cap 33 | 316 | 0 | 4 | 92.7 | 77.1 | 156.7 | 416.0 | 427.3 | 318.9 |
| fp32 cap 129 | 317 | 0 | 3 | 101.4 | 79.4 | 169.8 | 790.5 | 959.1 | 443.9 |
| bf16 cap 1 | 287 | 0 | 33 | 96.7 | 94.1 | 119.7 | 130.4 | 140.9 | 196.0 |
| bf16 cap 9 | 311 | 0 | 9 | 109.0 | 94.4 | 208.5 | 283.9 | 333.4 | 210.3 |
| bf16 cap 33 | 316 | 0 | 4 | 114.4 | 93.9 | 212.1 | 458.4 | 493.2 | 279.5 |
| bf16 cap 129 | 318 | 0 | 2 | 117.7 | 93.7 | 199.2 | 623.8 | 878.5 | 385.5 |

- **FP32 vs archive (cap 33):** 316/320, no lost or recovered boards; one changed board (826), the same CPU-vs-CUDA first-pass difference as D3. This is a hardware comparison, not a policy comparison.
- **BF16 decision divergence vs FP32 on the same caps (board IDs, nothing filtered):** cap 1: 1541, 776 (both lost); cap 9: 1376 lost, plus 1541, 406, 776 changed; cap 33: 1376, 1541, 406, 776 changed with equal totals (316 vs 316); cap 129: 1736 gained, plus 1376, 406, 1541, 776, 174 changed. Divergence appears at every cap, in both directions; equal totals hide it.
- **BF16 performance degradation:** mean latency 1.16x to 1.27x of FP32 at every cap (cap 1: 96.7 vs 76.8 ms; cap 33: 114.4 vs 92.7 ms; cap 129: 117.7 vs 101.4 ms). Peak CUDA memory was slightly lower in BF16 (for example 279.5 vs 318.9 MiB at cap 33). The cause of the slowdown is not profiled.
- **Incorrect accepts: 0 in all eight runs.**

**Precision position.** FP32 remains the default and the reference precision (`--precision` defaults to `fp32`; no code change needed). BF16 is not board-level equivalent, is slower on this GPU, and is exploratory only. The README already makes no BF16 claim.

**Not done.** BF16 was not profiled. This is still regression and numerical validation, not scientific validation. M1 remains unmerged and experimental. Phase 3 is proposed in `docs/PHASE3_PROTOCOL.md` and not started.

**Redaction note.** In the stored result files the local Windows account name inside path strings (for example `C:\Users\USER\AppData\Local\Temp\...`) was replaced with `USER` before publication. Nothing else in those files was edited, and `phase2/SHA256SUMS` covers the redacted bytes.
