# NCM Lab

A standalone research build for parallel candidate generation and adaptive stopping. The first working task is hard Sudoku. Run one NCM prediction, verify it, then batch reversible transformations only for unresolved inputs. Stop at the first verified batch or abstain. No paid API or inference service is needed.

![Local dashboard](docs/dashboard.png)

## Start on Windows

Install 64-bit Python 3.12. Extract the entire ZIP to a short path such as C:\ncm. Double-click `start_cpu.bat`. When the server prints its address, open http://127.0.0.1:8765. The first run downloads PyTorch, Python dependencies and about 162 MB of pinned assets. Stop with Ctrl+C. The launcher installs into a local .venv-cpu folder. It never replaces your GPU environment.

## Manual setup

Use a fresh Python 3.12 virtual environment. On Windows PowerShell use the following commands. On Linux use python3 and replace the path to the interpreter with .venv/bin/python.

```powershell
python -m venv .venv
$P = ".\.venv\Scripts\python.exe"
& $P -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $P -m pip install -r requirements.txt
& $P -m lab fetch
& $P -m lab serve --device cpu
```

For NVIDIA GPU work, install a CUDA-enabled torch wheel in place of the CPU wheel using [PyTorch's selector](https://pytorch.org/get-started/locally/). Run its pip install arguments with `& $P -m pip`. Use `--device cuda` to require CUDA. The examples below use python from the selected environment. In PowerShell substitute `& $P` for python if needed.

## Commands

```sh
python -m lab check
python -m unittest discover -s tests -v
python audit.py
python -m lab solve
python -m lab solve --mode hybrid --cap 129
python -m lab solve --mode classical
python -m lab bench --device cpu --cap 33 --out runs/cpu33
python compare.py evidence/pooled33 runs/cpu33
python gpu_check.py --quick
python gpu_check.py --bf16
```

- Add one 81-character board argument to solve. Use dots or zeros for blanks. The default example is board 1716 with seed 83445. The neural model misses its first pass on our CPU and recovers in the next batch.
- Use `--cap 1` for a single pass. Default 33 balances accuracy and effort. Use 129 for the larger search. Hybrid runs two bounded repairs on failure before escalating. Classical uses 256 assignments without loading a neural model.
- Set NCM_INTEGRATION=1 to enable the real CPU checkpoint test after fetch. For optional browser checks, install Playwright and its Chromium browser, start the CPU server, then run `python tests/browser_smoke.py` from this directory.
- Each benchmark needs a new output directory. Outputs include configuration, hardware, per-board answers, stage timing, mean, median, p95, p99, max, abstentions and peak CUDA allocations when applicable. The GPU quick pass uses 12 existing boards. The full command runs 320 boards per cap. Remove --bf16 for FP32 only.
- Timings cover parsing through final verification with CUDA synchronization. Loading, warmups, external scoring, logging, HTTP and queuing are excluded. Neural batches run within a single process. Local server accepts one active inference and returns 429 when occupied. It binds only to loopback.
- The API supports GET /api/info and POST /api/solve with application/json. Example payload follows.

```json
{"board":"000000702840050300973200450007800000000009570000005084001000000230000007709082140","mode":"neural","cap":33,"seed":83445}
```

## Reproduced on CPU

| Policy | Reference matches | Abstentions | Mean | p95 |
|---|---:|---:|---:|---:|
| Adaptive neural 33 | 316/320 | 4 | 339.7 ms | 748.2 ms |
| Classical 256 | 314/320 | 6 | 0.53 ms | 1.05 ms |
| Hybrid 129 on separate boards | 127/128 | 1 | 505.3 ms | 1091.5 ms |

All three runs had zero incorrect accepted answers. These are regression replays of previously scored boards. The hybrid set differs and cannot establish an advantage over neural 33. CPU timings are indicative on a shared four-thread environment with some concurrent test activity. The GPU harness has only been checked for refusal to run without CUDA. Windows installation and GPU performance remain unverified.

## Project map

- `CLAUDE.md` assigns the first independent review. `docs/RESEARCH.md` preserves the rationale, history and future experiments. `docs/HANDOFF.md` is the shared work log.
- `lab/` contains the model adapter, policy, benchmark, server, task verifier and asset fetcher. `web/` contains the dashboard. `tests/` contains unit, integration and optional browser tests.
- `evidence/` contains raw CPU replays. `history/` contains all three original experiment archives, split IDs, earlier CPU curve and report. `audit.py` compares bundled evidence against the original results without model downloads.
- `vendor/ncm/` contains an unmodified source snapshot of [HazyResearch/ncm](https://github.com/HazyResearch/ncm/tree/d1acbf2acbac25a790b6c178a9aad1a7e32580a4) under its included MIT license. The pinned [checkpoint](https://huggingface.co/hazyresearch/ncm-checkpoints/tree/171e156fdf51d73e5013087e8eb45eb68c31fd39) and [data](https://huggingface.co/datasets/hazyresearch/ncm-datasets/tree/6580ba41a4b0a976dde876fbe84d25327617b0e6) are fetched separately and checked against checksums.txt. This repository is public on GitHub (TroyRobertDoodle/NCM-Swarm) as an experimental research build. It has no tagged release and no peer-reviewed publication, and its results are preliminary.
