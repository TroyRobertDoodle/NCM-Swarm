# NCM-Swarm

**An experimental research build, not a validated result.** NCM-Swarm investigates whether several diverse, verified candidate answers from a small model, produced adaptively and only when needed, can beat a single fixed-budget pass. The only task tested so far is hard Sudoku. Please read [What this does not show](#what-this-does-not-show) before citing anything here.

- Source code download (ZIP): <https://github.com/TroyRobertDoodle/NCM-Swarm/archive/refs/heads/main.zip>
- Technical reference (commands, API, benchmark details): [NCM_LAB.md](NCM_LAB.md)
- Research brief and history: [docs/RESEARCH.md](docs/RESEARCH.md)
- Independent CPU reproduction review: [docs/CLAUDE_REVIEW.md](docs/CLAUDE_REVIEW.md)
- Shared work log: [docs/HANDOFF.md](docs/HANDOFF.md)

## Motivation

I started this to ask whether smaller models could do computationally demanding work more efficiently than large, resource-heavy language models. The first idea was to split a long document into 512-token segments, run them in parallel across small [NCM](https://github.com/HazyResearch/ncm) workers, and have a small language model write the combined result. That document use case has **not** been built or tested in this repository. The released Sudoku checkpoint cannot summarize text.

What is tested is the narrower question underneath it: does adaptive compute, with independent verification, improve accuracy at a useful latency? Sudoku is the first environment because its answers can be checked exactly, so any accepted answer is known to be right or wrong.

## APCR: a proposed name, not an established architecture

**Adaptive Parallel Concept Reasoning (APCR)** is my working name for the approach implemented here. It is a proposal. Nothing in this repository shows that APCR is new or better than existing methods. Test-time augmentation, parallel sampling and early stopping are established ideas, and the research brief says the specific allocation strategy needs controlled ablations before any novelty claim. The word APCR is used in this README only. The code, protocol and evidence use the labels below.

## Method

1. Check the input, then run one full-depth NCM prediction.
2. Verify it against the rules (separators, clues, rows, columns, boxes). The reference answer is never used for generation, verification or selection.
3. If it fails, retry in growing batches of reversible views (digit relabeling, row/column/band/stack permutations, transposition). Each view is undone before verification. The total number of candidates is limited by a `cap`.
4. Accept the first verified answer. If none passes within the cap, return no answer and report an **abstention**.

Three policies are measured and kept separate:

| Label | What it is |
|---|---|
| **Adaptive neural** | The NCM procedure above. No symbolic search. |
| **Hybrid** | Neural attempts plus two bounded symbolic repairs (64 assignments each) on failure. |
| **Classical** | Fixed-order bounded search (256 assignments). No neural model. |

An **incorrect accept** is an answer that passed verification but differs from the reference. There were none in any run.

## Results so far

These are regression replays of boards that were scored in earlier studies, on CPU. They are not a fresh evaluation.

| Policy | Boards | Reference matches | Abstentions | Incorrect accepts | Mean | p95 |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive neural, cap 33 | 320 | 316 (98.75%) | 4 | 0 | 339.7 ms | 748.2 ms |
| Classical, 256 assignments | 320 | 314 (98.1%) | 6 | 0 | 0.53 ms | 1.05 ms |
| Hybrid, cap 129 | 128 | 127 | 1 | 0 | 505.3 ms | 1091.5 ms |

- **Read the classical row first.** A simple bounded search solves nearly the same boards in under a millisecond. On this task the neural model buys two more boards at a very large latency cost, so these numbers alone do not support a neural-efficiency claim.
- The hybrid set is a different 128-board set. It cannot be compared with the neural row.
- Latency is hardware dependent. A second Linux CPU container reproduced every decision exactly ([review](docs/CLAUDE_REVIEW.md)) and ran about 1.6x faster. That gap is hardware and library version, not policy.
- Raw evidence is in [evidence/](evidence/), the original three studies are in [history/](history/), and `python audit.py` checks the bundled evidence without downloading a model.

## What this does not show

- **No held-out evaluation.** Every board comes from one public dataset and was scored in earlier studies. The earlier warmups used board 0, which is inside the pooled split. A new external distribution is untested.
- **No GPU validation.** The CUDA path exists but has never been run on a GPU. Earlier GPU speed figures were extrapolations and should be ignored.
- **No Windows validation.** `start_cpu.bat` has never been run on Windows. Results were produced on Linux.
- **No LLM comparison.** There is no measured comparison with a general-purpose language model, with or without a verifier.
- **No evidence of general reasoning.** One narrow, exactly verifiable task says nothing about open-ended reasoning, document summarization or real-world use.
- **Known open issue (M1).** In BF16 runs at caps 97 and 129 the soft code embedding is computed in BF16, while upstream computes it in FP32. The decisions reported above use FP32 on CPU and are unaffected. A candidate fix is on the unmerged branch `exp/m1-fp32-soft-embedding`. Do not treat any BF16 result as valid before that is resolved and re-checked.
- Other limitations from the review: `compare.py` stops at the first incorrect accept, CPU memory is not recorded, and `bench` assumes unique solutions (checked for the 640 boards used).

## Install and run

Download the source ZIP above and extract all of it, ideally to a short path. Needs 64-bit Python 3.12. The first run downloads PyTorch, Python packages and about 162 MB of pinned model and dataset files, checked against [checksums.txt](checksums.txt).

**Windows (unverified):** double-click `start_cpu.bat`, then open <http://127.0.0.1:8765> once the server prints its address.

**Manual (any OS):**

```powershell
python -m venv .venv
$P = ".\.venv\Scripts\python.exe"        # Linux: .venv/bin/python
& $P -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $P -m pip install -r requirements.txt
& $P -m lab fetch
& $P -m lab serve --device cpu
```

**Reproduce the CPU evidence:**

```sh
python -m lab check
NCM_INTEGRATION=1 python -m unittest discover -s tests -v
python audit.py
python -m lab bench --device cpu --cap 33 --out runs/cpu33
python compare.py evidence/pooled33 runs/cpu33
```

Each benchmark needs a new output directory. See [NCM_LAB.md](NCM_LAB.md) for every command, the hybrid and classical modes, the API and the GPU scripts.

## Repository layout

`lab/` engine, policy, verifier, benchmark and server. `web/` dashboard. `tests/` unit, integration and review tests. `evidence/` raw CPU replays. `history/` the three original studies and split IDs. `vendor/ncm/` an unmodified snapshot of upstream NCM. `patches/` proposed fixes, not applied here. `docs/` research brief, review and work log.

## Attribution and licensing

NCM is the work of its original researchers. This project builds on [HazyResearch/ncm](https://github.com/HazyResearch/ncm) (snapshot in `vendor/ncm/`, MIT license, copyright 2025 hermann kumbong, included unchanged). The pinned [checkpoint](https://huggingface.co/hazyresearch/ncm-checkpoints) and [dataset](https://huggingface.co/datasets/hazyresearch/ncm-datasets) are downloaded separately and are also listed as MIT on Hugging Face. See the [NCM paper](https://arxiv.org/abs/2610.14162).

The code and documents in this repository outside `vendor/` are released under the MIT License, copyright (c) 2026 TroyRobertDoodle (see [LICENSE](LICENSE)). `vendor/ncm/` keeps its own upstream MIT license and copyright notice, and the downloaded checkpoint and dataset keep theirs.

## Status

Experimental and under active development. The central hypothesis is unproven. Results should not be read as evidence of general-purpose reasoning superiority.

Author: TroyRobertDoodle
